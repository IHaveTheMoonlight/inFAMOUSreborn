/*
 * ps3recomp - Filesystem syscalls (implementation)
 */

#include "sys_fs.h"
#include "../../libs/filesystem/edat.h"
#include "../memory/vm.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <sys/types.h>
#include <sys/stat.h>

#ifdef _WIN32
  #include <direct.h>
  #include <io.h>
  #define stat _stat64
  #define S_ISDIR(m) (((m) & _S_IFDIR) != 0)
  #define S_ISREG(m) (((m) & _S_IFREG) != 0)
#else
  #include <unistd.h>
  #include <dirent.h>
  #include <time.h>     /* nanosleep: the delay in the open-retry loop */
#endif

/* ---------------------------------------------------------------------------
 * Globals
 * -----------------------------------------------------------------------*/
sys_fs_fd_info  g_sys_fs_fds[SYS_FS_FD_MAX];
sys_fs_dir_info g_sys_fs_dirs[SYS_FS_DIR_MAX];
char            g_sys_fs_root[512] = ".";

#if defined(_MSC_VER)
#  include <intrin.h>
#  define FS_LIKELY(x)   (x)
#  define FS_UNLIKELY(x) (x)
#  define FS_COLD        __declspec(noinline)
#  define FS_BSWAP32(x)  _byteswap_ulong((unsigned long)(x))
#  define FS_BSWAP64(x)  _byteswap_uint64((unsigned long long)(x))
#  define FS_LOAD_RLX32(p)     (*(const volatile int32_t*)(p))
#  define FS_STORE_RLX32(p, v) (*(volatile int32_t*)(p) = (int32_t)(v))
static __forceinline int32_t fs_load_acq32(const volatile int32_t* p) { int32_t v = *p; _ReadBarrier(); return v; }
static __forceinline void fs_store_rel32(volatile int32_t* p, int32_t v) { _WriteBarrier(); *p = v; }
static __forceinline int fs_cas32(volatile int32_t* p, int32_t exp, int32_t des) {
    return InterlockedCompareExchange((volatile LONG*)p, (LONG)des, (LONG)exp) == (LONG)exp;
}
#  define FS_LOAD_ACQ32(p)     fs_load_acq32((const volatile int32_t*)(p))
#  define FS_STORE_REL32(p, v) fs_store_rel32((volatile int32_t*)(p), (int32_t)(v))
#  define FS_CAS32(p, e, d)    fs_cas32((volatile int32_t*)(p), (e), (d))
#  define FS_FADD_I32(p, v)    ((int32_t)InterlockedExchangeAdd((volatile LONG*)(p), (LONG)(v)))
#else
#  define FS_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define FS_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define FS_COLD        __attribute__((noinline, cold))
#  define FS_BSWAP32(x)  __builtin_bswap32((uint32_t)(x))
#  define FS_BSWAP64(x)  __builtin_bswap64((uint64_t)(x))
#  define FS_LOAD_RLX32(p)     __atomic_load_n((p), __ATOMIC_RELAXED)
#  define FS_STORE_RLX32(p, v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  define FS_LOAD_ACQ32(p)     __atomic_load_n((p), __ATOMIC_ACQUIRE)
#  define FS_STORE_REL32(p, v) __atomic_store_n((p), (v), __ATOMIC_RELEASE)
static inline int fs_cas32(int* p, int exp, int des) {
    return __atomic_compare_exchange_n(p, &exp, des, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
}
#  define FS_CAS32(p, e, d)    fs_cas32((p), (e), (d))
#  define FS_FADD_I32(p, v)    __atomic_fetch_add((p), (v), __ATOMIC_RELAXED)
#endif

static int s_fd_alloc_hint  = 0;
static int s_dir_alloc_hint = 0;

/* ---- one-time filesystem configuration ---------------------------------
 * Environment switches were previously looked up per open/read/path through
 * several independent lazy statics. Parse all of them once into one bitmask
 * plus their values; publication is release/acquire on s_fs_cfg. */
enum {
    FS_CFG_READY       = 1u << 0,
    FS_CFG_HDD0_ROOT   = 1u << 1,
    FS_CFG_DEV_FLASH   = 1u << 2,
    FS_CFG_USRDIR_BASE = 1u << 3,
    FS_CFG_FSTRACE     = 1u << 4,
    FS_CFG_FSDBG       = 1u << 5,
    FS_CFG_TITLEOPEN   = 1u << 6,
    FS_CFG_TITLEFIX    = 1u << 7,
};

static int         s_fs_cfg       = 0;
static int         s_fs_cfg_lock  = 0;
static const char* s_hdd0_root    = NULL;
static const char* s_dev_flash    = NULL;
static const char* s_usr_dir_base = NULL;
static int         s_ftrace_every = 0;

static FS_COLD int fs_cfg_init(void)
{
    while (!FS_CAS32(&s_fs_cfg_lock, 0, 1)) {
        /* Another thread is populating the one-time cache. */
    }

    int cfg = FS_LOAD_ACQ32(&s_fs_cfg);
    if (cfg == 0) {
        cfg = FS_CFG_READY;
        const char* e;

        e = getenv("PS3_HDD0_ROOT");
        s_hdd0_root = e;
        if (e) cfg |= FS_CFG_HDD0_ROOT;

        e = getenv("PS3_DEV_FLASH");
        s_dev_flash = e;
        if (e && *e) cfg |= FS_CFG_DEV_FLASH;

        e = getenv("PS3_USRDIR_BASE");
        s_usr_dir_base = e;
        if (e && *e) cfg |= FS_CFG_USRDIR_BASE;

        e = getenv("PS3_FSTRACE");
        if (e) {
            int v = atoi(e);
            s_ftrace_every = (v > 0) ? v : 200;
            cfg |= FS_CFG_FSTRACE;
        }
        if (getenv("FLOW_FSDBG"))    cfg |= FS_CFG_FSDBG;
        if (getenv("FLOW_TITLEOPEN")) cfg |= FS_CFG_TITLEOPEN;
        if (getenv("FLOW_TITLEFIX"))  cfg |= FS_CFG_TITLEFIX;

        FS_STORE_REL32(&s_fs_cfg, cfg);
    }

    FS_STORE_REL32(&s_fs_cfg_lock, 0);
    return cfg;
}

static inline int fs_cfg_get(void)
{
    int cfg = FS_LOAD_ACQ32(&s_fs_cfg);
    if (FS_UNLIKELY(cfg == 0))
        cfg = fs_cfg_init();
    return cfg;
}

/* Direct, bounds-checked fd-table lookup. Slot publication and retirement use
 * release stores on active, so the acquire load keeps the existing ordering. */
static inline sys_fs_fd_info* fs_fd_active(int32_t fd)
{
    uint32_t slot = (uint32_t)fd - 3u;
    if (FS_UNLIKELY(slot >= (uint32_t)SYS_FS_FD_MAX))
        return NULL;
    sys_fs_fd_info* f = &g_sys_fs_fds[slot];
    if (FS_UNLIKELY(FS_LOAD_ACQ32(&f->active) != 1))
        return NULL;
    return f;
}

static inline sys_fs_fd_info* fs_fd_open(int32_t fd)
{
    sys_fs_fd_info* f = fs_fd_active(fd);
    if (FS_UNLIKELY(!f || !f->fp))
        return NULL;
    return f;
}

static inline void fs_join_path(char* out, size_t cap, const char* a, const char* b)
{
    if (cap == 0) return;
    size_t la = strlen(a);
    if (la >= cap - 1) la = cap - 1;
    memcpy(out, a, la);
    if (la < cap - 1) {
        out[la++] = '/';
        size_t lb = strlen(b);
        if (lb > cap - 1 - la) lb = cap - 1 - la;
        memcpy(out + la, b, lb);
        la += lb;
    }
    out[la] = '\0';
}

static inline void write_be32(uint32_t addr, uint32_t val)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    val = FS_BSWAP32(val);
#endif
    memcpy(vm_to_host(addr), &val, 4);
}

static inline void write_be64(uint32_t addr, uint64_t val)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    val = FS_BSWAP64(val);
#endif
    memcpy(vm_to_host(addr), &val, 8);
}

/* ---------------------------------------------------------------------------
 * Path translation
 *
 * Maps PS3 virtual paths to host filesystem paths:
 *   /dev_hdd0/...  -> <root>/dev_hdd0/...
 *   /dev_bdvd/...  -> <root>/dev_bdvd/...
 *   /dev_flash/... -> <root>/dev_flash/...
 *   /app_home/...  -> <root>/app_home/...
 *   /dev_usb000/.. -> <root>/dev_usb000/...
 *   Others         -> <root>/<path>
 * -----------------------------------------------------------------------*/
static void fs_normalize_sep(char* p) {
#ifdef _WIN32
    for (char* c = p; *c; c++) if (*c == '/') *c = '\\';
#else
    (void)p;
#endif
}

/* Extracted game trees come in two shapes: the disc layout (<root>/PS3_GAME/
 * USRDIR/...) and a flattened one (<root>/USRDIR/...). cellGame hands the title
 * disc-style paths either way -- cellGameContentPermit reports
 * /dev_bdvd/PS3_GAME/USRDIR -- so on a flattened tree every path that came from
 * cellGame misses. flOw opendir'd /dev_bdvd/PS3_GAME/USRDIR, got ENOENT, and
 * read that as "no disc".
 *
 * Additive and last-resort: if the translated path does not exist but dropping
 * a PS3_GAME component yields one that does, use that. When neither exists the
 * original is kept, so failure messages still name the path the guest asked for.
 *
 * All three path translators call this -- sys_fs, cellFs and ppu_fs each do
 * their own translation (see docs), and a guest path can arrive at any of them. */
void ps3_vfs_ps3game_fallback(char* path, size_t cap)
{
    struct stat st;
    if (!path || !*path || stat(path, &st) == 0)
        return;
    char* p = strstr(path, "/PS3_GAME/");
    if (!p) {
        /* The reverse: sys_fs flattens any "USRDIR/" path to <root>/USRDIR/...,
         * which misses on a disc-layout tree. GH3's Bink movies (ATVI, INTRO --
         * the attract loop) opened as <root>/USRDIR/DATA/MOVIES and failed. */
        char* u = strstr(path, "/USRDIR/");
        if (!u) u = strstr(path, "\\USRDIR\\");
        if (!u) return;
        char alt[1024];
        size_t head = (size_t)(u - path);
        if (head + 10 + strlen(u) >= sizeof alt) return;
        memcpy(alt, path, head);
        snprintf(alt + head, sizeof alt - head, "/PS3_GAME%s", u);
        fs_normalize_sep(alt);
        if (stat(alt, &st) == 0) snprintf(path, cap, "%s", alt);
        return;
    }
    char alt[1024];
    size_t head = (size_t)(p - path);
    if (head + 1 >= sizeof alt)
        return;
    memcpy(alt, path, head);
    snprintf(alt + head, sizeof alt - head, "/%s", p + 10);
    if (stat(alt, &st) != 0)
        return;
    snprintf(path, cap, "%s", alt);
}

static void sys_fs_translate_path_internal(const char* ps3_path, char* host_path,
                                           int host_path_size, struct stat* out_st, int* out_exists)
{
    if (out_exists) *out_exists = 0;

    int cfg = fs_cfg_get();

    /* Lazily adopt PS3_VFS_ROOT if the root is still the default ".", so this
     * sys_fs layer points at the same place as the cellFs layer (ppu_vfs_root). */
    static int s_root_checked = 0;
    if (FS_UNLIKELY(FS_LOAD_RLX32(&s_root_checked) == 0) &&
        g_sys_fs_root[0] == '.' && g_sys_fs_root[1] == '\0') {
        const char* env = getenv("PS3_VFS_ROOT");
        if (env && *env) {
            strncpy(g_sys_fs_root, env, sizeof(g_sys_fs_root) - 1);
            g_sys_fs_root[sizeof(g_sys_fs_root) - 1] = 0;
        }
        FS_STORE_RLX32(&s_root_checked, 1);
    }

    if (FS_UNLIKELY((cfg & FS_CFG_HDD0_ROOT) && strncmp(ps3_path, "/dev_hdd0/", 10) == 0)) {
        fs_join_path(host_path, (size_t)host_path_size, s_hdd0_root, ps3_path + 10);
        fs_normalize_sep(host_path);
        if (out_st && out_exists) *out_exists = (stat(host_path, out_st) == 0);
        return;
    }

    if (FS_UNLIKELY((cfg & FS_CFG_DEV_FLASH) && strncmp(ps3_path, "/dev_flash/", 11) == 0)) {
        fs_join_path(host_path, (size_t)host_path_size, s_dev_flash, ps3_path + 11);
        fs_normalize_sep(host_path);
        if (out_st && out_exists) *out_exists = (stat(host_path, out_st) == 0);
        return;
    }

    const char* rel = ps3_path;
    const char* usrp = strstr(ps3_path, "USRDIR/");
    if (usrp) {
        if (FS_UNLIKELY(cfg & FS_CFG_USRDIR_BASE)) {
            fs_join_path(host_path, (size_t)host_path_size, s_usr_dir_base, usrp);
            fs_normalize_sep(host_path);
            if (out_st && out_exists) *out_exists = (stat(host_path, out_st) == 0);
            return;
        }
        rel = usrp;
    } else if (ps3_path[0] == '/') {
        if (strncmp(ps3_path, "/dev_bdvd/", 10) == 0)       rel = ps3_path + 10;
        else if (strncmp(ps3_path, "/app_home/", 10) == 0)  rel = ps3_path + 10;
        else if (strncmp(ps3_path, "/dev_hdd0/", 10) == 0)  rel = ps3_path + 10;
        else if (strncmp(ps3_path, "/dev_hdd1/", 10) == 0)  rel = ps3_path + 10;
        else if (strncmp(ps3_path, "/dev_flash/", 11) == 0) rel = ps3_path + 11;
        else if (strncmp(ps3_path, "/host_root/", 11) == 0) rel = ps3_path + 11;
        else if (strncmp(ps3_path, "/dev_usb000/", 12) == 0) rel = ps3_path + 12;
        else if (strncmp(ps3_path, "/dev_usb/", 9) == 0)    rel = ps3_path + 9;
        else rel++;
    } else {
        const char* ah = strstr(ps3_path, "app_home/");
        if (ah) rel = ah + 9;
    }

    fs_join_path(host_path, (size_t)host_path_size, g_sys_fs_root, rel);
    fs_normalize_sep(host_path);

    /* Single stat() on the hot hit path (eliminates 2 redundant stat() syscalls
     * per existing file vs. the old translate + alt2 + ps3game_fallback flow). */
    struct stat local_st;
    struct stat* stp = out_st ? out_st : &local_st;
    int found = (stat(host_path, stp) == 0);
    if (FS_LIKELY(found)) {
        if (out_exists) *out_exists = 1;
        return;
    }

    const char* usr = strstr(ps3_path, "/USRDIR/");
    if (usr) {
        char alt[1024];
        snprintf(alt, sizeof(alt), "%s/extracted/USRDIR/%s", g_sys_fs_root, usr + 8);
        fs_normalize_sep(alt);
        if (stat(alt, stp) == 0) {
            snprintf(host_path, (size_t)host_path_size, "%s", alt);
            if (out_exists) *out_exists = 1;
            return;
        }
    }

    {
        char alt2[1024];
        snprintf(alt2, sizeof(alt2), "%s/USRDIR/%s", g_sys_fs_root, rel);
        fs_normalize_sep(alt2);
        if (stat(alt2, stp) == 0) {
            snprintf(host_path, (size_t)host_path_size, "%s", alt2);
            if (out_exists) *out_exists = 1;
            return;
        }
    }

    ps3_vfs_ps3game_fallback(host_path, (size_t)host_path_size);
    if (out_st && out_exists) {
        *out_exists = (stat(host_path, out_st) == 0);
    }
}

void sys_fs_translate_path(const char* ps3_path, char* host_path, int host_path_size)
{
    sys_fs_translate_path_internal(ps3_path, host_path, host_path_size, NULL, NULL);
}

/* ---------------------------------------------------------------------------
 * Cold diagnostics and open-failure helpers
 * -----------------------------------------------------------------------*/
static FS_COLD void fs_diag_titleopen(const char* ps3_path, const ppu_context* ctx)
{
    size_t _l = strlen(ps3_path);
    fprintf(stderr, "[TITLEOPEN] path='%s' (len=%zu, ends_slash=%d) guest_lr=0x%08X\n",
            ps3_path, _l, (_l && ps3_path[_l-1]=='/')?1:0, (uint32_t)ctx->lr);
    fflush(stderr);
#ifdef _WIN32
    { char* mb=(char*)GetModuleHandleA(0); void* bt[30]; unsigned short fr=RtlCaptureStackBackTrace(0,30,bt,0);
      char ln[820]; int p=snprintf(ln,sizeof ln,"[TITLEOPEN-bt] rva:");
      for(unsigned short i=0;i<fr;i++) p+=snprintf(ln+p,sizeof(ln)-p," %llX",(unsigned long long)((char*)bt[i]-mb));
      fprintf(stderr,"%s\n",ln); fflush(stderr); }
#endif
}

static FS_COLD void fs_diag_titlefix(char* host_path, size_t cap)
{
    size_t hl = strlen(host_path);
    if (hl >= 8 && (strcmp(host_path + hl - 8, "Titles\\") == 0 || strcmp(host_path + hl - 8, "Titles/") == 0
                    || strcmp(host_path + hl - 7, "Titles\\") == 0 || strcmp(host_path + hl - 7, "Titles/") == 0)) {
        if (hl + 20 < cap) {
            strcat(host_path, "Titles_English.xml");
            fprintf(stderr, "[TITLEFIX] redirected empty-filename title open -> %s\n", host_path);
            fflush(stderr);
        }
    }
}

static FS_COLD FILE* fs_open_retry(const char* host_path, const char* mode)
{
    FILE* fp = NULL;
    for (int _r = 0; !fp && _r < 3000; _r++) {
#ifdef _WIN32
        Sleep(1);
#else
        { struct timespec _d = { 0, 1000 * 1000 }; nanosleep(&_d, NULL); }
#endif
        fp = fopen(host_path, mode);
    }
    if (fp)
        fprintf(stderr, "[sys_fs] open recovered after retry: %s\n", host_path);
    return fp;
}

static FS_COLD int fs_open_is_directory(const char* host_path)
{
    struct stat _sd;
    if (stat(host_path, &_sd) == 0 && (_sd.st_mode & S_IFMT) == S_IFDIR) {
        fprintf(stderr, "[sys_fs] open -> EISDIR (directory): %s\n", host_path);
        return 1;
    }
    return 0;
}

static FS_COLD void fs_log_open_failed(const char* host_path, const char* ps3_path, int32_t flags)
{
    struct stat _s2;
    int _ex = (stat(host_path, &_s2) == 0);
    fprintf(stderr, "[sys_fs] open FAILED: %s [guest '%s' flags=0x%X] (errno=%d %s, exists=%d, size=%lld)\n",
            host_path, ps3_path ? ps3_path : "", (unsigned)flags, errno, strerror(errno), _ex,
            _ex ? (long long)_s2.st_size : -1LL);
}

static FS_COLD void fs_log_open_ok(const char* host_path)
{
    fprintf(stderr, "[sys_fs] open OK: %s\n", host_path);
}

static FS_COLD void fs_trace_read(int32_t fd, long pos_before, uint64_t size,
                                  size_t nread, int ft)
{
    static int fn = 0;
    int idx = FS_FADD_I32(&fn, 1) + 1;
    if ((idx % ft) == 0)
        fprintf(stderr, "[fs] n=%d fd=%d off=%ld size=%llu -> %llu\n",
                idx, fd, pos_before, (unsigned long long)size,
                (unsigned long long)nread);
}

static FS_COLD void fs_debug_read(int32_t fd, const sys_fs_fd_info* f,
                                  long pos_before, uint64_t size, size_t nread,
                                  const void* buf, const ppu_context* ctx)
{
    const unsigned char* b = (const unsigned char*)buf;
    fprintf(stderr, "[FSDBG] read fd=%d '%s' pos=%ld want=%llu got=%zu"
                    " head=%02X%02X%02X%02X lr=0x%08X\n",
            fd, f->path, pos_before, (unsigned long long)size, nread,
            nread > 0 ? b[0] : 0, nread > 1 ? b[1] : 0,
            nread > 2 ? b[2] : 0, nread > 3 ? b[3] : 0,
            (uint32_t)ctx->lr);
}

/* ---------------------------------------------------------------------------
 * sys_fs_open
 *
 * r3 = path (guest string pointer)
 * r4 = flags
 * r5 = pointer to receive fd (s32*)
 * r6 = mode (permissions, ignored on Windows)
 * r7 = arg (unused)
 * -----------------------------------------------------------------------*/
int64_t sys_fs_open(ppu_context* ctx)
{
    uint32_t path_addr  = LV2_ARG_PTR(ctx, 0);
    int32_t  flags      = LV2_ARG_S32(ctx, 1);
    uint32_t fd_out     = LV2_ARG_PTR(ctx, 2);
    /* uint32_t mode    = LV2_ARG_U32(ctx, 3); */

    if (path_addr == 0 || fd_out == 0)
        return (int64_t)(int32_t)CELL_EINVAL;

    const char* ps3_path = (const char*)vm_to_host(path_addr);
    char host_path[1024];
    sys_fs_translate_path(ps3_path, host_path, sizeof(host_path));

    int cfg = fs_cfg_get();
    if (FS_UNLIKELY((cfg & FS_CFG_TITLEOPEN) && ps3_path && strstr(ps3_path, "Titles")))
        fs_diag_titleopen(ps3_path, ctx);
    if (FS_UNLIKELY(cfg & FS_CFG_TITLEFIX))
        fs_diag_titlefix(host_path, sizeof(host_path));

    /* NPDRM: a file that begins "NPD\0" is an EDAT, and on hardware the guest never
     * sees its ciphertext -- sceNpDrmIsAvailable primes the kernel and cellFsOpen
     * returns plaintext. Decrypt once into a cache file and open that instead, so
     * every read/seek/stat path below stays unchanged. (libs/filesystem/edat.c) */
    { char dec_path[1200];
      const char* use = edat_resolve(host_path, dec_path, sizeof dec_path);
      if (use != host_path) snprintf(host_path, sizeof host_path, "%s", use); }

    /* Atomically claim a free fd slot (0 -> 2 reserved -> 1 active on success). */
    int slot = -1;
    int start = FS_LOAD_RLX32(&s_fd_alloc_hint);
    for (int n = 0; n < SYS_FS_FD_MAX; n++) {
        int i = (start + n) & (SYS_FS_FD_MAX - 1);
        if (FS_LOAD_ACQ32(&g_sys_fs_fds[i].active) == 0 && FS_CAS32(&g_sys_fs_fds[i].active, 0, 2)) {
            slot = i;
            break;
        }
    }
    if (slot < 0)
        return (int64_t)(int32_t)CELL_ENOMEM;
    FS_STORE_RLX32(&s_fd_alloc_hint, (slot + 1) & (SYS_FS_FD_MAX - 1));

    /* Determine fopen mode from PS3 flags */
    const char* mode;
    int access = flags & CELL_FS_O_ACCMODE;

    if (flags & CELL_FS_O_CREAT) {
        if (flags & CELL_FS_O_TRUNC) {
            if (access == CELL_FS_O_RDWR)
                mode = "w+b";
            else
                mode = "wb";
        } else if (flags & CELL_FS_O_APPEND) {
            if (access == CELL_FS_O_RDWR)
                mode = "a+b";
            else
                mode = "ab";
        } else {
            /* Create but don't truncate: open for read/write, create if not exist */
            if (access == CELL_FS_O_RDWR)
                mode = "r+b";
            else if (access == CELL_FS_O_WRONLY)
                mode = "r+b";
            else
                mode = "rb";
        }
    } else if (flags & CELL_FS_O_TRUNC) {
        if (access == CELL_FS_O_RDWR)
            mode = "w+b";
        else
            mode = "wb";
    } else if (flags & CELL_FS_O_APPEND) {
        if (access == CELL_FS_O_RDWR)
            mode = "a+b";
        else
            mode = "ab";
    } else {
        if (access == CELL_FS_O_RDWR)
            mode = "r+b";
        else if (access == CELL_FS_O_WRONLY)
            mode = "r+b";
        else
            mode = "rb";
    }

    FILE* fp = fopen(host_path, mode);

    /* Transient open failures: on Windows an existing, correctly-pathed file can
     * intermittently fail to open (AV/indexer holding a share lock, or momentary
     * handle pressure) -- which surfaced as a NONDETERMINISTIC "Cg shader file
     * could not be read" abort. Retry a few times with a brief backoff for a
     * read-only open of a file that exists; deterministic and cheap. */
    /* ...but ONLY when the failure could plausibly be transient. ENOENT is not:
     * the path does not exist and never will within this open. Retrying it cost
     * 3000 x Sleep(1) = tens of seconds of dead wall-clock PER probe, which is
     * what made the Rubber Ducky demo look wedged at "Loading cviewer scene" --
     * libxml2 probes /etc/xml/catalog there, and that file is absent by design.
     * A share-lock/handle-pressure failure (the case this retry exists for)
     * reports EACCES/EBUSY, not ENOENT, so the recovery still works. */
    if (FS_UNLIKELY(!fp && errno != ENOENT &&
        !(flags & (CELL_FS_O_CREAT | CELL_FS_O_WRONLY | CELL_FS_O_TRUNC)))) {
        /* The delay is the retry. 3000 iterations is meant to be about
         * three seconds of waiting for a transient share lock or handle
         * pressure to clear; without it the loop spends microseconds
         * calling fopen 3000 times on a condition that has not changed,
         * and the recovery this exists for never happens. */
        fp = fs_open_retry(host_path, mode);
    }

    /* If CREAT flag set and file doesn't exist, try creating it */
    if (FS_UNLIKELY(!fp && (flags & CELL_FS_O_CREAT))) {
        fp = fopen(host_path, "w+b");
    }

    /* A DIRECTORY open is not a failure. fopen() cannot open one on Windows,
     * but real cellFsOpen answers CELL_EISDIR and titles branch on it -- flOw
     * opens Data/Titles/ (its localisation XML dir) and a generic ENOENT tells
     * it the content is missing rather than "that is a directory".
     * libs/filesystem/cellFs.c and runtime/ppu/ppu_fs.cpp already answer this
     * correctly; sys_fs is the third filesystem path and never got it. */
    if (FS_UNLIKELY(!fp) && fs_open_is_directory(host_path)) {
        FS_STORE_REL32(&g_sys_fs_fds[slot].active, 0);
        return (int64_t)(int32_t)CELL_EISDIR;
    }

    if (FS_UNLIKELY(!fp)) {
        fs_log_open_failed(host_path, ps3_path, flags);
        FS_STORE_REL32(&g_sys_fs_fds[slot].active, 0);
        return (int64_t)(int32_t)CELL_ENOENT;
    }

    fs_log_open_ok(host_path);

    sys_fs_fd_info* f = &g_sys_fs_fds[slot];
    f->fp     = fp;
    f->flags  = flags;
    strncpy(f->path, host_path, sizeof(f->path) - 1);
    f->path[sizeof(f->path) - 1] = '\0';
    FS_STORE_REL32(&f->active, 1);

    /* FD is slot + 3 (reserve 0=stdin, 1=stdout, 2=stderr) */
    int32_t fd = slot + 3;
    write_be32(fd_out, (uint32_t)fd);

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_fs_read
 *
 * r3 = fd
 * r4 = buffer (guest pointer)
 * r5 = size
 * r6 = pointer to receive bytes read (u64*)
 * -----------------------------------------------------------------------*/
int64_t sys_fs_read(ppu_context* ctx)
{
    int32_t  fd         = LV2_ARG_S32(ctx, 0);
    uint32_t buf_addr   = LV2_ARG_PTR(ctx, 1);
    uint64_t size       = LV2_ARG_U64(ctx, 2);
    uint32_t nread_addr = LV2_ARG_PTR(ctx, 3);

    sys_fs_fd_info* f = fs_fd_open(fd);
    if (FS_UNLIKELY(!f))
        return (int64_t)(int32_t)CELL_EBADF;

    int cfg = fs_cfg_get();
    int ft = (cfg & FS_CFG_FSTRACE) ? s_ftrace_every : 0;
    int fsdbg = (cfg & FS_CFG_FSDBG) ? 1 : 0;

    void* buf = vm_to_host(buf_addr);
    /* Avoid expensive ftell() FILE lock / lseek syscall unless tracing is on. */
    long pos_before = FS_UNLIKELY(ft || fsdbg) ? ftell(f->fp) : 0;
    if (size) vm_commit(buf_addr, (uint32_t)size);
    size_t nread = fread(buf, 1, (size_t)size, f->fp);

    if (FS_UNLIKELY(ft))
        fs_trace_read(fd, pos_before, size, nread, ft);

    if (nread_addr != 0) {
        write_be64(nread_addr, (uint64_t)nread);
    }

    if (FS_UNLIKELY(fsdbg))
        fs_debug_read(fd, f, pos_before, size, nread, buf, ctx);

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_fs_write
 *
 * r3 = fd
 * r4 = buffer (guest pointer)
 * r5 = size
 * r6 = pointer to receive bytes written (u64*)
 * -----------------------------------------------------------------------*/
int64_t sys_fs_write(ppu_context* ctx)
{
    int32_t  fd           = LV2_ARG_S32(ctx, 0);
    uint32_t buf_addr     = LV2_ARG_PTR(ctx, 1);
    uint64_t size         = LV2_ARG_U64(ctx, 2);
    uint32_t nwritten_addr = LV2_ARG_PTR(ctx, 3);

    sys_fs_fd_info* f = fs_fd_open(fd);
    if (FS_UNLIKELY(!f)) {
        /* Invalid fd — pretend write succeeded (CRT stdio uses corrupted fds) */
        if (nwritten_addr != 0)
            write_be64(nwritten_addr, size);
        return CELL_OK;
    }

    const void* buf = vm_to_host(buf_addr);
    size_t nwritten = fwrite(buf, 1, (size_t)size, f->fp);
    fflush(f->fp);

    if (nwritten_addr != 0) {
        write_be64(nwritten_addr, (uint64_t)nwritten);
    }

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_fs_close
 *
 * r3 = fd
 * -----------------------------------------------------------------------*/
int64_t sys_fs_close(ppu_context* ctx)
{
    int32_t fd = LV2_ARG_S32(ctx, 0);

    sys_fs_fd_info* f = fs_fd_active(fd);
    if (FS_UNLIKELY(!f))
        return (int64_t)(int32_t)CELL_EBADF;

    if (f->fp) {
        fclose(f->fp);
        f->fp = NULL;
    }
    FS_STORE_REL32(&f->active, 0);

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_fs_lseek
 *
 * r3 = fd
 * r4 = offset (s64)
 * r5 = whence
 * r6 = pointer to receive new position (u64*)
 * -----------------------------------------------------------------------*/
int64_t sys_fs_lseek(ppu_context* ctx)
{
    int32_t  fd        = LV2_ARG_S32(ctx, 0);
    int64_t  offset    = LV2_ARG_S64(ctx, 1);
    int32_t  whence    = LV2_ARG_S32(ctx, 2);
    uint32_t pos_addr  = LV2_ARG_PTR(ctx, 3);

    sys_fs_fd_info* f = fs_fd_open(fd);
    if (FS_UNLIKELY(!f)) {
        /* Invalid fd — return position 0 instead of EBADF.
         * The CRT may call lseek on uninitialized FILE structures. */
        if (pos_addr)
            write_be64(pos_addr, 0);
        return 0;
    }

    int origin;
    switch (whence) {
        case CELL_FS_SEEK_SET: origin = SEEK_SET; break;
        case CELL_FS_SEEK_CUR: origin = SEEK_CUR; break;
        case CELL_FS_SEEK_END: origin = SEEK_END; break;
        default: return (int64_t)(int32_t)CELL_EINVAL;
    }

#ifdef _WIN32
    _fseeki64(f->fp, offset, origin);
    int64_t pos = _ftelli64(f->fp);
#else
    fseeko(f->fp, (off_t)offset, origin);
    int64_t pos = (int64_t)ftello(f->fp);
#endif

    if (pos_addr != 0) {
        write_be64(pos_addr, (uint64_t)pos);
    }

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Helper: fill CellFsStat from host stat
 * -----------------------------------------------------------------------*/
static void fill_cell_stat(uint32_t stat_addr, struct stat* st)
{
    uint32_t mode = CELL_FS_S_IRUSR | CELL_FS_S_IRGRP | CELL_FS_S_IROTH;
    if (S_ISDIR(st->st_mode)) {
        mode |= CELL_FS_S_IFDIR | CELL_FS_S_IXUSR;
    } else {
        mode |= CELL_FS_S_IFREG;
    }
#ifndef _WIN32
    if (st->st_mode & S_IWUSR) mode |= CELL_FS_S_IWUSR;
    if (st->st_mode & S_IXUSR) mode |= CELL_FS_S_IXUSR;
#else
    mode |= CELL_FS_S_IWUSR; /* assume writable on Windows */
#endif

    /* CellFsStat is 0x34 (52) bytes, 4-byte aligned: the s64/u64 members are
     * be_t<...,4> so there is NO pad after gid (RPCS3: CHECK_SIZE_ALIGN(...,52,4)).
     * mode@0 uid@4 gid@8 atime@0x0C mtime@0x14 ctime@0x1C size@0x24 blksize@0x2C.
     * The old 8-byte-aligned 0x38 layout overran the struct by 4 bytes and, for
     * a stat embedded inside a larger object, clobbered the field after it. */
    write_be32(stat_addr + 0x00, mode);
    write_be32(stat_addr + 0x04, 0);  /* uid */
    write_be32(stat_addr + 0x08, 0);  /* gid */
    write_be64(stat_addr + 0x0C, (uint64_t)st->st_atime);
    write_be64(stat_addr + 0x14, (uint64_t)st->st_mtime);
    write_be64(stat_addr + 0x1C, (uint64_t)st->st_ctime);
    write_be64(stat_addr + 0x24, (uint64_t)st->st_size);
    write_be64(stat_addr + 0x2C, 4096ULL);  /* blksize */
}

/* ---------------------------------------------------------------------------
 * sys_fs_stat
 *
 * r3 = path (guest pointer)
 * r4 = pointer to CellFsStat
 * -----------------------------------------------------------------------*/
int64_t sys_fs_stat(ppu_context* ctx)
{
    uint32_t path_addr = LV2_ARG_PTR(ctx, 0);
    uint32_t stat_addr = LV2_ARG_PTR(ctx, 1);

    if (FS_UNLIKELY(path_addr == 0 || stat_addr == 0))
        return (int64_t)(int32_t)CELL_EINVAL;

    const char* ps3_path = (const char*)vm_to_host(path_addr);
    char host_path[1024];
    struct stat st;
    int exists = 0;
    sys_fs_translate_path_internal(ps3_path, host_path, sizeof(host_path), &st, &exists);
    if (FS_UNLIKELY(!exists))
        return (int64_t)(int32_t)CELL_ENOENT;

    fill_cell_stat(stat_addr, &st);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_fs_fstat
 *
 * r3 = fd
 * r4 = pointer to CellFsStat
 * -----------------------------------------------------------------------*/
int64_t sys_fs_fstat(ppu_context* ctx)
{
    int32_t  fd        = LV2_ARG_S32(ctx, 0);
    uint32_t stat_addr = LV2_ARG_PTR(ctx, 1);

    sys_fs_fd_info* f = fs_fd_open(fd);
    if (FS_UNLIKELY(!f))
        return (int64_t)(int32_t)CELL_EBADF;

    struct stat st;
#ifdef _WIN32
    int fno = _fileno(f->fp);
    if (_fstat64(fno, (struct _stat64*)&st) != 0)
#else
    int fno = fileno(f->fp);
    if (fstat(fno, &st) != 0)
#endif
    {
        return (int64_t)(int32_t)CELL_EBADF;
    }

    fill_cell_stat(stat_addr, &st);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_fs_opendir
 *
 * r3 = path (guest pointer)
 * r4 = pointer to receive dir fd (s32*)
 * -----------------------------------------------------------------------*/
int64_t sys_fs_opendir(ppu_context* ctx)
{
    uint32_t path_addr = LV2_ARG_PTR(ctx, 0);
    uint32_t fd_out    = LV2_ARG_PTR(ctx, 1);

    if (path_addr == 0 || fd_out == 0)
        return (int64_t)(int32_t)CELL_EINVAL;

    const char* ps3_path = (const char*)vm_to_host(path_addr);
    char host_path[1024];
    sys_fs_translate_path(ps3_path, host_path, sizeof(host_path));

    int slot = -1;
    int start = FS_LOAD_RLX32(&s_dir_alloc_hint);
    for (int n = 0; n < SYS_FS_DIR_MAX; n++) {
        int i = (start + n) & (SYS_FS_DIR_MAX - 1);
        if (FS_LOAD_ACQ32(&g_sys_fs_dirs[i].active) == 0 && FS_CAS32(&g_sys_fs_dirs[i].active, 0, 2)) {
            slot = i;
            break;
        }
    }
    if (slot < 0)
        return (int64_t)(int32_t)CELL_ENOMEM;
    FS_STORE_RLX32(&s_dir_alloc_hint, (slot + 1) & (SYS_FS_DIR_MAX - 1));

    sys_fs_dir_info* d = &g_sys_fs_dirs[slot];
    d->path[0] = '\0';

#ifdef _WIN32
    char search_path[1024];
    snprintf(search_path, sizeof(search_path), "%s\\*", host_path);
    d->find_handle = FindFirstFileA(search_path, &d->find_data);
    if (d->find_handle == INVALID_HANDLE_VALUE) {
        FS_STORE_REL32(&d->active, 0);
        return (int64_t)(int32_t)CELL_ENOENT;
    }
    d->first_read = 1;
#else
    d->dp = opendir(host_path);
    if (!d->dp) {
        FS_STORE_REL32(&d->active, 0);
        return (int64_t)(int32_t)CELL_ENOENT;
    }
#endif

    strncpy(d->path, host_path, sizeof(d->path) - 1);
    d->path[sizeof(d->path) - 1] = '\0';
    FS_STORE_REL32(&d->active, 1);

    int32_t dir_fd = slot + 1;
    write_be32(fd_out, (uint32_t)dir_fd);

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_fs_readdir
 *
 * r3 = dir_fd
 * r4 = pointer to CellFsDirent (guest memory)
 *      struct { u8 d_type; u8 d_namlen; char d_name[256]; }
 * r5 = pointer to receive bytes read (u64*), 0 = end
 * -----------------------------------------------------------------------*/
int64_t sys_fs_readdir(ppu_context* ctx)
{
    int32_t  dir_fd     = LV2_ARG_S32(ctx, 0);
    uint32_t dirent_addr = LV2_ARG_PTR(ctx, 1);
    uint32_t nread_addr  = LV2_ARG_PTR(ctx, 2);

    if (dir_fd <= 0 || dir_fd > SYS_FS_DIR_MAX)
        return (int64_t)(int32_t)CELL_EBADF;

    sys_fs_dir_info* d = &g_sys_fs_dirs[dir_fd - 1];
    if (FS_UNLIKELY(FS_LOAD_ACQ32(&d->active) != 1))
        return (int64_t)(int32_t)CELL_EBADF;

    const char* name = NULL;
    int is_dir = 0;

#ifdef _WIN32
    if (d->first_read) {
        d->first_read = 0;
        name = d->find_data.cFileName;
        is_dir = (d->find_data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ? 1 : 0;
    } else {
        if (!FindNextFileA(d->find_handle, &d->find_data)) {
            /* End of directory */
            if (nread_addr != 0) write_be64(nread_addr, 0);
            return CELL_OK;
        }
        name = d->find_data.cFileName;
        is_dir = (d->find_data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ? 1 : 0;
    }
#else
    struct dirent* entry = readdir(d->dp);
    if (!entry) {
        if (nread_addr != 0) write_be64(nread_addr, 0);
        return CELL_OK;
    }
    name = entry->d_name;
    is_dir = (entry->d_type == DT_DIR) ? 1 : 0;
#endif

    size_t nlen = name ? strlen(name) : 0;
    if (dirent_addr != 0 && name != NULL) {
        uint8_t* out = (uint8_t*)vm_to_host(dirent_addr);
        uint8_t namlen = nlen > 255 ? 255 : (uint8_t)nlen;

        out[0] = is_dir ? 1 : 2;  /* d_type: 1=dir, 2=regular */
        out[1] = namlen;
        memcpy(out + 2, name, namlen);
        out[2 + namlen] = '\0';
    }

    if (nread_addr != 0) {
        /* Non-zero means success */
        write_be64(nread_addr, (uint64_t)(name ? nlen + 2 : 0));
    }

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_fs_closedir
 *
 * r3 = dir_fd
 * -----------------------------------------------------------------------*/
int64_t sys_fs_closedir(ppu_context* ctx)
{
    int32_t dir_fd = LV2_ARG_S32(ctx, 0);

    if (dir_fd <= 0 || dir_fd > SYS_FS_DIR_MAX)
        return (int64_t)(int32_t)CELL_EBADF;

    sys_fs_dir_info* d = &g_sys_fs_dirs[dir_fd - 1];
    if (FS_UNLIKELY(FS_LOAD_ACQ32(&d->active) != 1))
        return (int64_t)(int32_t)CELL_EBADF;

#ifdef _WIN32
    if (d->find_handle != INVALID_HANDLE_VALUE)
        FindClose(d->find_handle);
#else
    if (d->dp) closedir(d->dp);
#endif

    FS_STORE_REL32(&d->active, 0);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_fs_mkdir
 *
 * r3 = path (guest pointer)
 * r4 = mode
 * -----------------------------------------------------------------------*/
int64_t sys_fs_mkdir(ppu_context* ctx)
{
    uint32_t path_addr = LV2_ARG_PTR(ctx, 0);
    /* uint32_t mode   = LV2_ARG_U32(ctx, 1); */

    if (path_addr == 0)
        return (int64_t)(int32_t)CELL_EINVAL;

    const char* ps3_path = (const char*)vm_to_host(path_addr);
    char host_path[1024];
    sys_fs_translate_path(ps3_path, host_path, sizeof(host_path));

#ifdef _WIN32
    int rc = _mkdir(host_path);
#else
    int rc = mkdir(host_path, 0755);
#endif

    if (rc != 0) {
        /* Check if it already exists */
        struct stat st;
#ifdef _WIN32
        if (_stat64(host_path, (struct _stat64*)&st) == 0 && S_ISDIR(st.st_mode))
#else
        if (stat(host_path, &st) == 0 && S_ISDIR(st.st_mode))
#endif
            return (int64_t)(int32_t)CELL_EEXIST;
        return (int64_t)(int32_t)CELL_ENOENT;
    }

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_fs_rename
 *
 * r3 = old path (guest pointer)
 * r4 = new path (guest pointer)
 * -----------------------------------------------------------------------*/
int64_t sys_fs_rename(ppu_context* ctx)
{
    uint32_t old_addr = LV2_ARG_PTR(ctx, 0);
    uint32_t new_addr = LV2_ARG_PTR(ctx, 1);

    if (old_addr == 0 || new_addr == 0)
        return (int64_t)(int32_t)CELL_EINVAL;

    const char* old_ps3 = (const char*)vm_to_host(old_addr);
    const char* new_ps3 = (const char*)vm_to_host(new_addr);

    char old_host[1024], new_host[1024];
    sys_fs_translate_path(old_ps3, old_host, sizeof(old_host));
    sys_fs_translate_path(new_ps3, new_host, sizeof(new_host));

    if (rename(old_host, new_host) != 0)
        return (int64_t)(int32_t)CELL_ENOENT;

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_fs_unlink
 *
 * r3 = path (guest pointer)
 * -----------------------------------------------------------------------*/
int64_t sys_fs_unlink(ppu_context* ctx)
{
    uint32_t path_addr = LV2_ARG_PTR(ctx, 0);

    if (path_addr == 0)
        return (int64_t)(int32_t)CELL_EINVAL;

    const char* ps3_path = (const char*)vm_to_host(path_addr);
    char host_path[1024];
    sys_fs_translate_path(ps3_path, host_path, sizeof(host_path));

#ifdef _WIN32
    if (_unlink(host_path) != 0)
#else
    if (unlink(host_path) != 0)
#endif
        return (int64_t)(int32_t)CELL_ENOENT;

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_fs_rmdir
 *
 * r3 = path (guest pointer)
 * -----------------------------------------------------------------------*/
int64_t sys_fs_rmdir(ppu_context* ctx)
{
    uint32_t path_addr = LV2_ARG_PTR(ctx, 0);

    if (path_addr == 0)
        return (int64_t)(int32_t)CELL_EINVAL;

    const char* ps3_path = (const char*)vm_to_host(path_addr);
    char host_path[1024];
    sys_fs_translate_path(ps3_path, host_path, sizeof(host_path));

#ifdef _WIN32
    if (_rmdir(host_path) != 0)
#else
    if (rmdir(host_path) != 0)
#endif
        return (int64_t)(int32_t)CELL_ENOENT;

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_fs_ftruncate
 *
 * r3 = fd
 * r4 = size
 * -----------------------------------------------------------------------*/
int64_t sys_fs_ftruncate(ppu_context* ctx)
{
    int32_t  fd   = LV2_ARG_S32(ctx, 0);
    uint64_t size = LV2_ARG_U64(ctx, 1);

    sys_fs_fd_info* f = fs_fd_open(fd);
    if (FS_UNLIKELY(!f))
        return (int64_t)(int32_t)CELL_EBADF;

    fflush(f->fp);

#ifdef _WIN32
    int fno = _fileno(f->fp);
    if (_chsize_s(fno, (long long)size) != 0)
        return (int64_t)(int32_t)CELL_EINVAL;
#else
    int fno = fileno(f->fp);
    if (ftruncate(fno, (off_t)size) != 0)
        return (int64_t)(int32_t)CELL_EINVAL;
#endif

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Registration
 * -----------------------------------------------------------------------*/
void sys_fs_init(lv2_syscall_table* tbl)
{
    memset(g_sys_fs_fds,  0, sizeof(g_sys_fs_fds));
    memset(g_sys_fs_dirs, 0, sizeof(g_sys_fs_dirs));
    s_fd_alloc_hint  = 0;
    s_dir_alloc_hint = 0;

    lv2_syscall_register(tbl, SYS_FS_OPEN,      sys_fs_open);
    lv2_syscall_register(tbl, SYS_FS_READ,       sys_fs_read);
    lv2_syscall_register(tbl, SYS_FS_WRITE,      sys_fs_write);
    lv2_syscall_register(tbl, SYS_FS_CLOSE,      sys_fs_close);
    lv2_syscall_register(tbl, SYS_FS_OPENDIR,    sys_fs_opendir);
    lv2_syscall_register(tbl, SYS_FS_READDIR,    sys_fs_readdir);
    lv2_syscall_register(tbl, SYS_FS_CLOSEDIR,   sys_fs_closedir);
    lv2_syscall_register(tbl, SYS_FS_STAT,       sys_fs_stat);
    lv2_syscall_register(tbl, SYS_FS_FSTAT,      sys_fs_fstat);
    lv2_syscall_register(tbl, SYS_FS_MKDIR,      sys_fs_mkdir);
    lv2_syscall_register(tbl, SYS_FS_RENAME,     sys_fs_rename);
    lv2_syscall_register(tbl, SYS_FS_RMDIR,      sys_fs_rmdir);
    lv2_syscall_register(tbl, SYS_FS_UNLINK,     sys_fs_unlink);
    lv2_syscall_register(tbl, SYS_FS_LSEEK,      sys_fs_lseek);
    lv2_syscall_register(tbl, SYS_FS_FTRUNCATE,  sys_fs_ftruncate);
}
