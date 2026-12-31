/*
 * ps3recomp - cellGame HLE implementation
 *
 * Game utility module: boot check, content access, PARAM.SFO access.
 */

#include "cellGame.h"
#include "../../runtime/ppu/ppu_memory.h"   /* vm_base, vm_write32 (guest mem) */
#include "../../runtime/ps3_log.h"
#include "ps3emu/guest_call.h"              /* g_ps3_guest_caller (funcStat dispatch) */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <errno.h>
#include <sys/stat.h>

#if defined(_MSC_VER)
#  include <intrin.h>
#  define GAME_NOINLINE __declspec(noinline)
#  define GAME_COLD     __declspec(noinline)
#  define GAME_ALIGN64 __declspec(align(64))
#  define GAME_LIKELY(x)   (x)
#  define GAME_UNLIKELY(x) (x)
#  define GAME_LOAD_RLX32(p)    (*(const volatile int32_t*)(p))
#  define GAME_STORE_RLX32(p,v) (*(volatile int32_t*)(p) = (int32_t)(v))
static __forceinline int32_t game_load_acq32(const volatile int32_t* p) {
    int32_t v = *p;
    _ReadBarrier();
    return v;
}
static __forceinline void game_store_rel32(volatile int32_t* p, int32_t v) {
    _WriteBarrier();
    *p = v;
}
#  define GAME_LOAD_ACQ32(p)    game_load_acq32((const volatile int32_t*)(p))
#  define GAME_STORE_REL32(p,v) game_store_rel32((volatile int32_t*)(p), (int32_t)(v))
#else
#  define GAME_NOINLINE __attribute__((noinline))
#  define GAME_COLD     __attribute__((noinline, cold))
#  define GAME_ALIGN64 __attribute__((aligned(64)))
#  define GAME_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define GAME_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define GAME_LOAD_RLX32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#  define GAME_STORE_RLX32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  define GAME_LOAD_ACQ32(p)    __atomic_load_n((p), __ATOMIC_ACQUIRE)
#  define GAME_STORE_REL32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#endif

static GAME_ALIGN64 int32_t s_game_verbose = -1;
static GAME_COLD int game_log_verbose_init(void)
{
    const char* e = getenv("PS3_VERBOSE");
    int v;
    if (e) v = (e[0] && e[0] != '0') ? 1 : 0;
    else   v = !PS3_ISATTY_STDERR();
    GAME_STORE_RLX32(&s_game_verbose, v);
    return v;
}
static inline int game_log_verbose(void)
{
    int32_t v = GAME_LOAD_RLX32(&s_game_verbose);
    if (GAME_UNLIKELY(v < 0)) v = game_log_verbose_init();
    return v;
}

/* Path assembly is setup/boot work, never a per-frame path.  Keep one
 * out-of-line implementation so the entry points stay small; memcpy lets the
 * compiler lower each bounded segment to the best copy sequence for the
 * target (SSE2/AVX/NEON/portable scalar) instead of three byte loops. */
static GAME_NOINLINE size_t game_copy_path(char* dst, size_t cap,
                                           const char* p0, size_t l0,
                                           const char* p1, size_t l1,
                                           const char* p2, size_t l2)
{
    if (!cap) return 0;
    size_t pos = 0;
    size_t rem = cap - 1;
    if (l0 > rem) l0 = rem;
    if (l0) { memcpy(dst, p0, l0); pos = l0; rem -= l0; }
    if (l1 > rem) l1 = rem;
    if (l1) { memcpy(dst + pos, p1, l1); pos += l1; rem -= l1; }
    if (l2 > rem) l2 = rem;
    if (l2) { memcpy(dst + pos, p2, l2); pos += l2; }
    dst[pos] = '\0';
    return pos;
}

/* String copies are short host/guest field copies; keep the common path
 * out-of-line so every caller does not grow its own byte-copy loop and
 * use the C library's portable strnlen/memcpy lowering. */
static GAME_NOINLINE size_t game_copy_str(char* dst, size_t cap, const char* src)
{
    if (!cap) return 0;
    const size_t max = cap - 1;
    const size_t n = strnlen(src, max);
    if (n) memcpy(dst, src, n);
    dst[n] = '\0';
    return n;
}

/* Marshals the three big-endian fields of CellGameContentSize into guest
 * memory with a single watch/coherence gate check on the common all-clear
 * path.  The slow path still routes each field through vm_write32_slow_ so
 * watch, SPU lock-line and reservation semantics match three vm_write32
 * calls exactly. */
static inline int game_guest_store_needs_slow(uint32_t ea)
{
    return (g_ww_hi | (u32)g_resv_store_active) != 0u ||
           ppu_mem_coh_maybe_(ea);
}

static inline void game_guest_store32_fast_base(uint8_t* base, uint32_t ea, u32 val)
{
    const u32 raw = ps3_bswap32(val);
    memcpy(base + ea, &raw, 4);
}

static inline void game_guest_store32_fast(uint32_t ea, u32 val)
{
    game_guest_store32_fast_base(vm_base, ea, val);
}

/* Marshals a group of fields that share one gate snapshot (used by the
 * scratch-struct callbacks); every field still takes the coherence gate so
 * watch/SPU reservation semantics match individual vm_write32 calls. */
static inline void game_guest_store32_gated(uint8_t* base, u32 gate,
                                            uint32_t ea, u32 val)
{
    if (GAME_UNLIKELY(gate != 0u || ppu_mem_coh_maybe_(ea)))
        vm_write32_slow_(ea, val);
    else
        game_guest_store32_fast_base(base, ea, val);
}

static inline void game_write_size_ea(uint32_t ea, u32 free_kb)
{
    const u32 notcalc = (u32)CELL_GAME_SIZEKB_NOTCALC;
    if (GAME_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                      ppu_mem_coh_maybe_(ea) ||
                      ppu_mem_coh_maybe_(ea + 8u))) {
        vm_write32_slow_(ea + 0u, free_kb);
        vm_write32_slow_(ea + 4u, notcalc);
        vm_write32_slow_(ea + 8u, 0u);
        return;
    }
    uint8_t* const base = vm_base;
    const u32 w0 = ps3_bswap32(free_kb);
    const u32 w1 = ps3_bswap32(notcalc);
    const u32 w2 = 0u;
    memcpy(base + ea + 0u, &w0, 4);
    memcpy(base + ea + 4u, &w1, 4);
    memcpy(base + ea + 8u, &w2, 4);
}

#ifdef _WIN32
#  include <windows.h>
#  include <direct.h>
#  define HOST_MKDIR(p) _mkdir(p)
#  define HOST_STAT     _stat64
#  define HOST_STAT_T   struct __stat64
#else
#  include <unistd.h>
#  include <sys/types.h>
#  include <sys/statvfs.h>
#  define HOST_MKDIR(p) mkdir(p, 0755)
#  define HOST_STAT     stat
#  define HOST_STAT_T   struct stat
#endif

static inline int game_cas32(int32_t* p, int32_t expected, int32_t desired)
{
#ifdef _MSC_VER
    return InterlockedCompareExchange((volatile LONG*)p, (LONG)desired,
                                      (LONG)expected) == (LONG)expected;
#else
    return __atomic_compare_exchange_n(p, &expected, desired, 0,
                                       __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
#endif
}

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

static char s_title_id[64]  = "BLES00000";
static size_t s_title_id_len = sizeof("BLES00000") - 1;
static char s_title[256]    = "Unknown Title";
static char s_version[16]   = "01.00";
static char s_system_ver[16] = "00.0000";
static char s_app_ver[16]   = "01.00";

/* Compact ID -> static string slot map: slot 0 is the localized TITLE range
 * (all land in s_title), 1..4 are TITLE_ID/VERSION/PS3_SYSTEM_VER/APP_VER.
 * IDs 102..104 are int-only params and map to 0xFF (unknown string). */
static const unsigned char s_param_string_slots[7] = {
    1, 2, 0xFF, 0xFF, 0xFF, 3, 4
};
static char* const s_param_string_bufs[5] = {
    s_title, s_title_id, s_version, s_system_ver, s_app_ver
};
static const size_t s_param_string_caps[5] = {
    sizeof s_title, sizeof s_title_id, sizeof s_version,
    sizeof s_system_ver, sizeof s_app_ver
};
static inline unsigned game_param_string_slot(s32 id)
{
    if ((u32)id <= (u32)CELL_GAME_PARAMID_TITLE_TURKISH) return 0u;
    const u32 off = (u32)id - (u32)CELL_GAME_PARAMID_TITLE_ID;
    if (off <= 6u) return (unsigned)s_param_string_slots[off];
    return 0xFFu;
}
static inline const char* game_param_string_src(s32 id)
{
    const unsigned slot = game_param_string_slot(id);
    return slot < 5u ? s_param_string_bufs[slot] : NULL;
}

/* Content info / usrdir paths.
 *
 * This is the HOST directory the guest path /dev_hdd0/game maps to, and it has
 * to be the SAME directory ppu_fs.cpp resolves that mount to. cellGame creates
 * the game-data dir and hands the title a guest path; the title then opens files
 * under that path through cellFs. If the two disagree the title writes its game
 * data into one directory and reads it back from another, finds nothing, and
 * reports the data as CORRUPT rather than as missing.
 *
 * LBP does exactly that: cellGameDataCheck saw ./gamedata/.../NPEA00241 -- left
 * over from an earlier run's cellGameCreateGameData, and empty -- answered
 * CELL_OK ("installed"), and the title then read /dev_hdd0/game/NPEA00241/USRDIR,
 * which ppu_fs maps under the VFS root, got nothing, and put up
 * cellGameContentErrorDialog(BROKEN_EXIT_GAMEDATA) and exited.
 *
 * The literal below is only the fallback for a host with no VFS configured;
 * content_root() resolves the real one on first use. */
static char s_content_path[CELL_GAME_PATH_MAX] = "./gamedata/dev_hdd0/game";
static size_t s_content_path_len = sizeof("./gamedata/dev_hdd0/game") - 1;
/* 0 = unresolved, 1 = resolving (one thread claims it), 2 = ready. */
static GAME_ALIGN64 int32_t s_content_path_state = 0;

/* Resolved the same way ppu_fs.cpp resolves the /dev_hdd0 mount: $PS3_HDD0_ROOT
 * if set, else the VFS root -- in both cases with the "/dev_hdd0/" prefix
 * stripped, which is what ppu_fs does to the guest path. */
extern const char* ppu_vfs_root;

static GAME_COLD void game_log_content_root(const char* root)
{
    printf("[cellGame] content root (host /dev_hdd0/game): %s\n", root);
}

static GAME_NOINLINE void content_root_init_slow(void)
{
    if (!game_cas32(&s_content_path_state, 0, 1)) {
        while (GAME_LOAD_ACQ32(&s_content_path_state) != 2) { }
        return;
    }
    const char* hdd0 = getenv("PS3_HDD0_ROOT");
    if (hdd0 && *hdd0)
        game_copy_path(s_content_path, sizeof s_content_path,
                       hdd0, strlen(hdd0), "/game", 5, NULL, 0);
    else if (ppu_vfs_root && *ppu_vfs_root && strcmp(ppu_vfs_root, ".") != 0)
        /* NB: <root>/game, not <root>/dev_hdd0/game. ppu_fs STRIPS the mount
         * prefix -- guest /dev_hdd0/game/<id> resolves to <root>/game/<id>.
         * Spelling the device out here just recreates the same split one
         * directory over, with each side quietly making its own tree. */
        game_copy_path(s_content_path, sizeof s_content_path,
                       ppu_vfs_root, strlen(ppu_vfs_root), "/game", 5, NULL, 0);
    char* q = s_content_path;
    for (; *q; q++) if (*q == 0x5C) *q = 0x2F;
    s_content_path_len = (size_t)(q - s_content_path);
    GAME_STORE_REL32(&s_content_path_state, 2);
    game_log_content_root(s_content_path);
}

static inline const char* content_root(void)
{
    if (GAME_UNLIKELY(GAME_LOAD_ACQ32(&s_content_path_state) != 2))
        content_root_init_slow();
    return s_content_path;
}
static char s_content_info_path[CELL_GAME_PATH_MAX] = "";
static char s_usrdir_path[CELL_GAME_PATH_MAX] = "";
static char s_tmp_path[CELL_GAME_PATH_MAX] = "";

static int  s_boot_checked = 0;
static u32  s_game_type = CELL_GAME_GAMETYPE_DISC;

/* Current content-check session. BootCheck/DataCheck open a session naming
 * some content; ContentPermit reports THAT content's paths and closes it.
 * Disc sessions must yield /dev_bdvd/PS3_GAME -- always returning the
 * game-data dir sent LBP hunting for data.farc on /dev_hdd0 (ENOENT), so
 * every resource load failed and the loader stalled polling its completion
 * semaphore forever. */
static int  s_check_is_disc = 1;
static char s_check_dir[64] = "";
static size_t s_check_dir_len = 0;

static int dir_exists(const char* path);

static GAME_NOINLINE void ensure_dirs_create(const char* path)
{
    char tmp[CELL_GAME_PATH_MAX];
    game_copy_str(tmp, sizeof tmp, path);

    for (char* p = tmp + 1; *p; p++) {
        if (*p == '/' || *p == '\\') {
            char saved = *p;
            *p = '\0';
            HOST_MKDIR(tmp);
            *p = saved;
        }
    }
    HOST_MKDIR(tmp);
}

static inline void ensure_dirs(const char* path)
{
    /* Fast path: avoid building a stack copy and walking parent mkdir()
     * syscalls when the directory already exists. */
    if (dir_exists(path)) return;
    ensure_dirs_create(path);
}

static int dir_exists(const char* path)
{
    HOST_STAT_T st;
    if (HOST_STAT(path, &st) != 0)
        return 0;
#ifdef _WIN32
    return (st.st_mode & _S_IFDIR) != 0;
#else
    return S_ISDIR(st.st_mode);
#endif
}

/* Content may not exist on first boot. Query its nearest existing ancestor
 * so installation checks use the destination volume, without creating data. */
static s32 content_free_kb(void)
{
    char path[CELL_GAME_PATH_MAX];
    const char* base = s_content_path[0] ? s_content_path : ".";
    size_t len = game_copy_str(path, sizeof path, base);
    for (;;) {
#ifdef _WIN32
        ULARGE_INTEGER available;
        if (GetDiskFreeSpaceExA(path, &available, NULL, NULL)) {
            u64 kb = available.QuadPart / 1024;
            return kb > INT32_MAX ? INT32_MAX : (s32)kb;
        }
        DWORD error = GetLastError();
        if (error != ERROR_PATH_NOT_FOUND && error != ERROR_FILE_NOT_FOUND) break;
#else
        struct statvfs info;
        if (statvfs(path, &info) == 0) {
            u64 block = info.f_frsize ? info.f_frsize : info.f_bsize;
            u64 count = info.f_bavail;
            if (!block) return 0;
            if (count > ((u64)INT32_MAX * 1024) / block) return INT32_MAX;
            return (s32)((count * block) / 1024);
        }
        if (errno != ENOENT && errno != ENOTDIR) break;
#endif
#ifdef _WIN32
        if (len == 3 && path[1] == ':' && (path[2] == '/' || path[2] == '\\')) break;
#endif
        while (len > 1 && (path[len - 1] == '/' || path[len - 1] == '\\'))
            path[--len] = 0;
        char* slash = NULL;
        for (size_t i = len; i > 0; --i) {
            const char c = path[i - 1];
#ifdef _WIN32
            if (c == '/' || c == '\\') { slash = path + (i - 1); break; }
#else
            if (c == '/') { slash = path + (i - 1); break; }
#endif
        }
#ifdef _WIN32
        if (slash == path + 2 && path[1] == ':') {
            if (!slash[1]) break;
            slash[1] = 0;
            len = (size_t)(slash - path) + 1;
            continue;
        }
#endif
        if (!slash) {
            if (len == 1 && path[0] == '.') break;
            path[0] = '.';
            path[1] = '\0';
            len = 1;
        } else if (slash == path) {
            if (len == 1) break;
            slash[1] = '\0';
            len = 1;
        } else {
            *slash = '\0';
            len = (size_t)(slash - path);
        }
    }
    return 0;
}

/* ---------------------------------------------------------------------------
 * Configuration
 * -----------------------------------------------------------------------*/

void cellGame_set_title_id(const char* title_id)
{
    if (!title_id) return;
    s_title_id_len = game_copy_str(s_title_id, sizeof(s_title_id), title_id);
}

void cellGame_set_title(const char* title)
{
    if (!title) return;
    game_copy_str(s_title, sizeof(s_title), title);
}

/* The game's display name, straight from PARAM.SFO's TITLE. The boot harness
 * uses this for the window caption -- it used to hardcode another title's name,
 * which is confusing the moment you run two ports side by side. */
const char* cellGame_get_title(void)
{
    return s_title;
}

void cellGame_set_content_path(const char* path)
{
    if (!path) return;
    s_content_path_len = game_copy_str(s_content_path, sizeof s_content_path, path);
    GAME_STORE_REL32(&s_content_path_state, 2);   /* explicit override beats content_root() init */
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

/* ---------------------------------------------------------------------------
 * PARAM.SFO -> title id (2026-06-21): the ROBUST fix for title-id paths.
 *
 * Root cause of the /dev_hdd0/game/BLES00000 bug: s_title_id was a hardcoded
 * placeholder and cellGame_set_title_id() was never called, so EVERY title-id
 * path (cellGameContentPermit/BootCheck/DataCheck/web + cellDiscGameGetBootDiscInfo)
 * used the wrong id. Fix: read the real id from the game's PARAM.SFO once at boot
 * (main.cpp -> cellGame_init_from_paramsfo) so it's correct for ANY title.
 *
 * SFO format is LITTLE-ENDIAN: header @0 (magic "\0PSF", key_table@0x08,
 * data_table@0x0C, entries@0x10), then entries[0x10 each]: key_off(u16)@0,
 * fmt(u16)@2, data_len(u32)@4, data_max(u32)@8, data_off(u32)@0xC.
 * -----------------------------------------------------------------------*/
typedef struct SfoKeyOut {
    const char* key;
    size_t      key_len;
    char*       out;
    size_t      out_cap;
} SfoKeyOut;

/* Single-pass PARAM.SFO loader: reads the file once (stack buffer for typical
 * <= 4 KiB SFOs, malloc fallback up to 1 MiB) and extracts all requested keys. */
static unsigned sfo_read_multi(const char* sfo_path, const SfoKeyOut* reqs, unsigned nreqs)
{
    FILE* fp = fopen(sfo_path, "rb");
    if (!fp) return 0;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz < 0x14 || sz > (1 << 20)) { fclose(fp); return 0; }

    unsigned char stack_buf[4096];
    unsigned char* d = stack_buf;
    int heap = 0;
    if ((size_t)sz > sizeof(stack_buf)) {
        d = (unsigned char*)malloc((size_t)sz);
        if (!d) { fclose(fp); return 0; }
        heap = 1;
    }
    int ok = (fread(d, 1, (size_t)sz, fp) == (size_t)sz);
    fclose(fp);
    if (!ok) { if (heap) free(d); return 0; }

    unsigned found_mask = 0;
    const unsigned all_mask = (nreqs >= 32u) ? ~0u : ((1u << nreqs) - 1u);
    if (d[0] == 0x00 && d[1] == 0x50 && d[2] == 0x53 && d[3] == 0x46) {  /* "\0PSF" */
        #define SFO_RD32(o) ((u32)d[o] | ((u32)d[(o)+1]<<8) | ((u32)d[(o)+2]<<16) | ((u32)d[(o)+3]<<24))
        #define SFO_RD16(o) ((u16)d[o] | ((u16)d[(o)+1]<<8))
        u32 key_tab  = SFO_RD32(0x08);
        u32 data_tab = SFO_RD32(0x0C);
        u32 n        = SFO_RD32(0x10);
        for (u32 i = 0; i < n && found_mask != all_mask; i++) {
            u32 e = 0x14 + i * 0x10;
            if (e + 0x10 > (u32)sz) break;
            u32 key_off  = SFO_RD16(e + 0x00);
            u32 data_len = SFO_RD32(e + 0x04);
            u32 data_off = SFO_RD32(e + 0x0C);
            if (key_tab > (u32)sz || key_off >= (u32)sz - key_tab) continue;
            u32 kpos = key_tab + key_off;
            const char* kstr = (const char*)(d + kpos);
            const char* knul = (const char*)memchr(kstr, '\0', (size_t)((u32)sz - kpos));
            if (!knul) continue;
            size_t klen = (size_t)(knul - kstr);
            for (unsigned r = 0; r < nreqs; r++) {
                if (found_mask & (1u << r)) continue;
                if (klen != reqs[r].key_len || memcmp(kstr, reqs[r].key, klen) != 0) continue;
                if (data_tab > (u32)sz || data_off >= (u32)sz - data_tab) break;
                u32 src = data_tab + data_off;
                size_t copy = (size_t)data_len;
                size_t avail = (size_t)((u32)sz - src);
                if (copy > avail) copy = avail;
                if (copy >= reqs[r].out_cap) copy = reqs[r].out_cap - 1;
                memcpy(reqs[r].out, d + src, copy);
                reqs[r].out[copy] = '\0';
                found_mask |= (1u << r);
                break;
            }
        }
        #undef SFO_RD32
        #undef SFO_RD16
    }
    if (heap) free(d);
    return found_mask;
}

static GAME_COLD void game_log_sfo_title(const char* path, const char* title_id)
{
    printf("[cellGame] title id from PARAM.SFO ('%s'): '%s'\n", path, title_id);
}

static GAME_COLD void game_log_sfo_missing(const char* path, const char* title_id)
{
    printf("[cellGame] PARAM.SFO not read ('%s'); keeping title id '%s'\n",
           path, title_id);
}

/* Read title/version fields from the game's PARAM.SFO at boot. Call once
 * from main.cpp before the guest runs. Falls back to the defaults if the SFO
 * can't be read (keeps the game working without it). */
void cellGame_init_from_paramsfo(const char* sfo_path)
{
    char tid[256], title[256], ver[64], sysver[64], appver[64];
    const SfoKeyOut reqs[5] = {
        { "TITLE_ID",       sizeof("TITLE_ID") - 1,       tid,    sizeof(tid)    },
        { "TITLE",          sizeof("TITLE") - 1,          title,  sizeof(title)  },
        { "VERSION",        sizeof("VERSION") - 1,        ver,    sizeof(ver)    },
        { "PS3_SYSTEM_VER", sizeof("PS3_SYSTEM_VER") - 1, sysver, sizeof(sysver) },
        { "APP_VER",        sizeof("APP_VER") - 1,        appver, sizeof(appver) },
    };
    unsigned mask = sfo_read_multi(sfo_path, reqs, 5u);
    if ((mask & (1u << 0)) && tid[0]) {
        s_title_id_len = game_copy_str(s_title_id, sizeof(s_title_id), tid);
        game_log_sfo_title(sfo_path, s_title_id);
    } else {
        game_log_sfo_missing(sfo_path, s_title_id);
    }
    if ((mask & (1u << 1)) && title[0])
        game_copy_str(s_title, sizeof(s_title), title);
    if ((mask & (1u << 2)) && ver[0])
        game_copy_str(s_version, sizeof(s_version), ver);
    if ((mask & (1u << 3)) && sysver[0])
        game_copy_str(s_system_ver, sizeof(s_system_ver), sysver);
    if ((mask & (1u << 4)) && appver[0])
        game_copy_str(s_app_ver, sizeof(s_app_ver), appver);
}

/* Central title-id accessor so other modules (cellSysutil etc.) don't hardcode it. */
const char* cellGame_get_title_id(void) { return s_title_id; }

static GAME_COLD void game_log_boot_check(void)
{
    printf("[cellGame] BootCheck()\n");
}

static GAME_COLD void game_log_boot_check_result(u32 type, const char* title_id)
{
    printf("[cellGame] BootCheck: type=%u, titleId='%s'\n", type, title_id);
}

s32 cellGameBootCheck(u32* type, u32* attributes, CellGameContentSize* size,
                       char* dirName)
{
    if (GAME_UNLIKELY(game_log_verbose()))
        game_log_boot_check();

    /* Build paths based on title ID */
    const char* root = content_root();
    size_t rlen = s_content_path_len;
    size_t tlen = s_title_id_len;
    size_t base_len = game_copy_path(s_content_info_path, sizeof(s_content_info_path),
                                     root, rlen, "/", 1, s_title_id, tlen);
    game_copy_path(s_usrdir_path, sizeof(s_usrdir_path),
                   s_content_info_path, base_len, "/USRDIR", 7, NULL, 0);
    game_copy_path(s_tmp_path, sizeof(s_tmp_path),
                   s_content_info_path, base_len, "_TMP", 4, NULL, 0);

#ifdef _WIN32
    for (char* p = s_content_info_path; *p; p++) if (*p == '/') *p = '\\';
    for (char* p = s_usrdir_path; *p; p++) if (*p == '/') *p = '\\';
    for (char* p = s_tmp_path; *p; p++) if (*p == '/') *p = '\\';
#endif

    /* The HLE bridge passes the GUEST addresses of these out-params (the PPC
     * r3-r6 values), not host pointers. Translate through vm_base and write
     * big-endian via vm_write32 -- dereferencing them directly would fault on
     * the guest stack address (e.g. 0x0FEFFB60). */
    uint32_t type_ea = (uint32_t)(uintptr_t)type;
    uint32_t attr_ea = (uint32_t)(uintptr_t)attributes;
    uint32_t size_ea = (uint32_t)(uintptr_t)size;
    uint32_t dir_ea  = (uint32_t)(uintptr_t)dirName;
    uint8_t* const base = vm_base;

    if (type_ea || attr_ea) {
        const u32 gate = g_ww_hi | (u32)g_resv_store_active;
        if (type_ea)
            game_guest_store32_gated(base, gate, type_ea, (uint32_t)s_game_type);
        if (attr_ea)
            game_guest_store32_gated(base, gate, attr_ea, 0);
    }

    if (size_ea)
        game_write_size_ea(size_ea, (u32)content_free_kb());

    if (dir_ea) {
        size_t len = tlen;
        if (len > CELL_GAME_DIRNAME_SIZE - 1) len = CELL_GAME_DIRNAME_SIZE - 1;
        game_copy_str((char*)(base + dir_ea), len + 1, s_title_id);
    }

    s_boot_checked = 1;
    /* Open a check session for the BOOT content (disc titles boot from
     * /dev_bdvd, not from the game-data dir). */
    s_check_is_disc = (s_game_type == CELL_GAME_GAMETYPE_DISC);
    s_check_dir_len = game_copy_str(s_check_dir, sizeof(s_check_dir), s_title_id);
    game_log_boot_check_result(s_game_type, s_title_id);
    return CELL_OK;
}

static GAME_COLD void game_log_content_permit(int is_disc)
{
    printf("[cellGame] ContentPermit() -> %s\n",
           is_disc ? "/dev_bdvd/PS3_GAME" : "game-data dir");
}

/* Out-of-line host directory setup for ContentPermit's game-data branch;
 * keeps the large path scratch buffer and syscall path off the disc permit
 * path's frame. */
static GAME_NOINLINE void content_permit_make_host_dirs(size_t clen)
{
    /* Ensure directories exist. IMPORTANT: also create them at the SAME host
     * location the VFS (ppu_fs.cpp host_path) maps /dev_hdd0/game/<title>/ to,
     * i.e. $ppu_vfs_root/game/<title>/. cellGame historically only created
     * ./gamedata/dev_hdd0/game/... which cellFs never looks at, so a game that
     * polls cellFsStat for its game-data USRDIR (LBP's boot bringup stage) stalls
     * forever and exits. Create it where cellFs will actually find it. */
    ensure_dirs(s_content_info_path);
    ensure_dirs(s_usrdir_path);
    {
        const char* vroot = ppu_vfs_root ? ppu_vfs_root : ".";
        char vpath[CELL_GAME_PATH_MAX];
        size_t vlen = game_copy_path(vpath, sizeof vpath,
                                     vroot, strlen(vroot),
                                     "/game/", 6,
                                     s_check_dir, clen);
        game_copy_path(vpath + vlen, sizeof(vpath) - vlen,
                       "/USRDIR", 7, NULL, 0, NULL, 0);
        ensure_dirs(vpath);
    }
}

/* Non-disc permit: ensure host directories and write the game-data guest
 * paths.  Out-of-line so the disc permit path (two fixed strings, no syscalls)
 * stays a leaf with no frame. */
static GAME_NOINLINE s32 content_permit_nondisc(uint32_t cip_ea, uint32_t usr_ea,
                                                 size_t clen)
{
    content_permit_make_host_dirs(clen);
    if (cip_ea) {
        game_copy_path((char*)(vm_base + cip_ea), CELL_GAME_PATH_MAX,
                       "/dev_hdd0/game/", 15, s_check_dir, clen, NULL, 0);
    }
    if (usr_ea) {
        game_copy_path((char*)(vm_base + usr_ea), CELL_GAME_PATH_MAX,
                       "/dev_hdd0/game/", 15, s_check_dir, clen, "/USRDIR", 7);
    }
    return CELL_OK;
}

static inline void content_permit_write_disc(uint32_t cip_ea, uint32_t usr_ea)
{
    /* Both paths are GUEST addresses; write directly through vm_base.
     * The paths must match the content the current session checked: the disc
     * for BootCheck/DataCheck(DISC), the game-data dir otherwise. */
    if (cip_ea) {
        static const char k_disc_cip[] = "/dev_bdvd/PS3_GAME";
        memcpy(vm_base + cip_ea, k_disc_cip, sizeof(k_disc_cip));
    }
    if (usr_ea) {
        static const char k_disc_usr[] = "/dev_bdvd/PS3_GAME/USRDIR";
        memcpy(vm_base + usr_ea, k_disc_usr, sizeof(k_disc_usr));
    }
}

static GAME_COLD s32 content_permit_slow(uint32_t cip_ea, uint32_t usr_ea)
{
    if (game_log_verbose())
        game_log_content_permit(s_check_is_disc);
    if (s_check_is_disc) {
        content_permit_write_disc(cip_ea, usr_ea);
        return CELL_OK;
    }
    return content_permit_nondisc(cip_ea, usr_ea, s_check_dir_len);
}

s32 cellGameContentPermit(char* contentInfoPath, char* usrdirPath)
{
    uint32_t cip_ea = (uint32_t)(uintptr_t)contentInfoPath;
    uint32_t usr_ea = (uint32_t)(uintptr_t)usrdirPath;
    if (GAME_UNLIKELY(GAME_LOAD_RLX32(&s_game_verbose) != 0 ||
                      !s_check_is_disc))
        return content_permit_slow(cip_ea, usr_ea);
    content_permit_write_disc(cip_ea, usr_ea);
    return CELL_OK;
}

static GAME_COLD void game_log_data_check(u32 type, const char* dir)
{
    printf("[cellGame] DataCheck(type=%u, dir='%s')\n", type, dir);
}

/* Non-disc DataCheck path: host directory probe/write.  Out-of-line so a
 * disc DataCheck returns without allocating a path scratch buffer. */
static GAME_NOINLINE s32 datacheck_nondisc(uint32_t size_ea, size_t dlen)
{
    if (size_ea)
        game_write_size_ea(size_ea, (u32)content_free_kb());
    const char* root = content_root();
    char path[CELL_GAME_PATH_MAX];
    game_copy_path(path, sizeof(path), root, s_content_path_len, "/", 1, s_check_dir, dlen);

    if (dir_exists(path))
        return CELL_OK;

    /* Missing game-data dir is NOT an error: firmware (and RPCS3) return
     * CELL_GAME_RET_NONE (2) so the title knows to cellGameCreateGameData.
     * Returning ERROR_NOTFOUND here made LBP treat first boot as fatal and
     * exit(0) politely. sizeKB must read 0 (not NOTCALC) for the no-data case. */
    if (size_ea)
        vm_write32(size_ea + 4, 0);   /* sizeKB = 0 (no data yet) */
    return CELL_GAME_RET_NONE;
}

static GAME_NOINLINE s32 datacheck_slow(u32 type, const char* check_dir,
                                        uint32_t size_ea)
{
    if (game_log_verbose())
        game_log_data_check(type, check_dir);

    /* Open a check session for this content; the next ContentPermit reports
     * its paths (disc -> /dev_bdvd/PS3_GAME, else the game-data dir). */
    const int is_disc = (type == CELL_GAME_GAMETYPE_DISC);
    s_check_is_disc = is_disc;
    s_check_dir_len = game_copy_str(s_check_dir, sizeof(s_check_dir), check_dir);

    /* Disc-content check (type 1 = CELL_GAME_GAMETYPE_DISC): the disc is
     * inherently present (mounted via the VFS root); a NOTFOUND here makes
     * disc titles bail out of boot. */
    if (is_disc) {
        if (size_ea)
            game_write_size_ea(size_ea, (u32)content_free_kb());
        return CELL_OK;
    }
    return datacheck_nondisc(size_ea, s_check_dir_len);
}

s32 cellGameDataCheck(u32 type, const char* dirName, CellGameContentSize* size)
{
    /* dirName is a GUEST address -- translate BEFORE any use. The old code
     * printf'd the raw EA as a host char* and crashed (LBP: read fault at
     * 0x94AEA0 = the guest EA of its dir string). */
    uint32_t dir_ea = (uint32_t)(uintptr_t)dirName;   /* guest addr */
    const char* check_dir = dir_ea ? (const char*)(vm_base + dir_ea) : s_title_id;
    uint32_t size_ea = (uint32_t)(uintptr_t)size;
    if (GAME_UNLIKELY(GAME_LOAD_RLX32(&s_game_verbose) != 0 ||
                      type != CELL_GAME_GAMETYPE_DISC || size_ea != 0))
        return datacheck_slow(type, check_dir, size_ea);

    s_check_is_disc = 1;
    s_check_dir_len = game_copy_str(s_check_dir, sizeof(s_check_dir), check_dir);
    return CELL_OK;
}

/* cellGameDataCheckCreate2 (NID 0xC9645C41) -- check/prepare game data, invoking the
 * title's funcStat callback (CellGameDataStatCallback) exactly like firmware so the
 * save/boot state machine advances. Struct layout + behavior cross-referenced against
 * RPCS3 cellGame.cpp. Demon's Souls's DsSaveLoadMan thread calls this; without the
 * callback firing, its game-data check never completes, the sema/SLSession chain
 * stalls, and the cellSaveDataAutoLoad2 (auto-save notice) dialog never appears.
 *
 * funcStat(cbResult, get, set): the title reads `get` (isNewData, free space, params)
 * and writes cbResult->result. We report existing data (isNewData=0) + ample space;
 * DeS's callback returns CELL_GAMEDATA_CBRESULT_OK_CANCEL (check-only) -> CELL_OK. */
#define GAMEDATA_CB_BASE   0x02520000u   /* guest scratch (distinct from savedata's) */
#define CELL_GAMEDATA_CBRESULT_OK_CANCEL  1
#define CELL_GAMEDATA_CBRESULT_OK         0

/* Shared body for the two firmware entry points that hand a title a
 * (CBResult, StatGet, StatSet) triple and run its funcStat callback:
 * cellGameDataCheckCreate2 and cellHddGameCheck. RPCS3 defines
 * CellHddGameStatGet / StatSet / CBResult as plain aliases of the CellGameData
 * ones, so the single layout below is correct for both entry points; only the
 * log tag, the isNewData we report, and the error mapping on a failed callback
 * differ, and those stay with the callers.
 *
 * Returns the callback's cbResult->result (0 when there is no guest caller to
 * run, which both callers treat as success). */
static GAME_COLD void game_log_gamedata_stat(const char* tag, u32 version,
                                                 const char* dir, uint32_t func_opd)
{
    printf("[cellGame] %s(version=%u dir='%s' funcStat=0x%08X)\n",
           tag, version, dir, func_opd);
}

static GAME_COLD void game_log_gamedata_result(const char* tag, s32 result)
{
    printf("[cellGame] %s: funcStat returned result=%d\n", tag, result);
}

static s32 gamedata_stat_callback(const char* tag, u32 version, uint32_t dir_ea,
                                  uint32_t func_opd, uint32_t is_new_data)
{
    const char* dir = dir_ea ? (const char*)(vm_base + dir_ea) : "";
    game_log_gamedata_stat(tag, version, dir, func_opd);

    if (!g_ps3_guest_caller)
        return CELL_GAMEDATA_CBRESULT_OK;

    /* Guest scratch for the 3 callback structs: CBResult(0x18)/StatGet(0xBE8)/StatSet(0x0C). */
    uint8_t* const base = vm_base;
    const u32 gate = g_ww_hi | (u32)g_resv_store_active;
    uint32_t cb  = GAMEDATA_CB_BASE;
    uint32_t get = cb + 0x20;
    uint32_t set = get + 0xC00;
    memset(base + cb, 0, (set + 0x20) - cb);

    /* CellGameDataStatGet (offsets per SDK, RPCS3-verified). */
    game_guest_store32_gated(base, gate, get + 0x000, (u32)content_free_kb());
    game_guest_store32_gated(base, gate, get + 0x004, is_new_data);       /* isNewData = 0 (data exists) */
    size_t dlen = strlen(dir);
    game_copy_path((char*)(base + get + 0x008), 96,
                   "/dev_hdd0/game/", 15, dir, dlen, NULL, 0);          /* contentInfoPath */
    game_copy_path((char*)(base + get + 0x427), 96,
                   "/dev_hdd0/game/", 15, dir, dlen, "/USRDIR", 7);    /* gameDataPath */
    game_guest_store32_gated(base, gate, get + 0xB9C, 0xFFFFFFFFu);     /* sizeKB = NOTCALC (-1) */
    game_guest_store32_gated(base, gate, get + 0xBA0, 0);               /* sysSizeKB */
    /* getParam (CellGameDataSystemFileParam @0x860): title / titleId / dataVersion / attribute. */
    uint32_t gp = get + 0x860;
    game_copy_str((char*)(base + gp + 0x000), 128, s_title);
    game_copy_str((char*)(base + gp + 0xA80), 10,  dir);            /* titleId = dir (e.g. BLUS30443) */
    game_copy_str((char*)(base + gp + 0xA8C), 6,   s_app_ver);      /* dataVersion */
    game_guest_store32_gated(base, gate, gp + 0xA98, 0);            /* attribute = CELL_GAMEDATA_ATTR_NORMAL */

    /* StatSet left zeroed (setParam = NULL: callback chooses whether to modify). */

    g_ps3_guest_caller(func_opd, cb, get, set, 0, 0, 0, 0, 0);

    s32 result = (s32)vm_read32(cb + 0x000);
    game_log_gamedata_result(tag, result);
    return result;
}

s32 cellGameDataCheckCreate2(u32 version, const char* dirName, u32 errDialog,
                             void* funcStat, u32 container)
{
    (void)errDialog; (void)container;
    uint32_t dir_ea   = (uint32_t)(uintptr_t)dirName;
    uint32_t func_opd = (uint32_t)(uintptr_t)funcStat;

    if (version != 0 || !dir_ea || !func_opd)
        return CELL_GAME_ERROR_PARAM;

    /* We report existing data (isNewData=0) + ample space; DeS's callback
     * returns CELL_GAMEDATA_CBRESULT_OK_CANCEL (check-only) -> CELL_OK. */
    s32 result = gamedata_stat_callback("DataCheckCreate2", version, dir_ea,
                                        func_opd, 0);
    if (result < 0)
        return CELL_GAME_ERROR_PARAM;   /* callback reported an error */
    /* OK / OK_CANCEL: succeed (our HLE doesn't create/modify the on-disk data). */
    return CELL_OK;
}

/* cellGameDataCheckCreate -- the pre-3.00 entry point. Same arguments and same
 * behaviour as Create2 (RPCS3 forwards it the same way); the only difference is
 * the size of CellGameDataStatGet in older SDKs, and a title that asks for the
 * smaller one simply ignores the tail of ours.
 *
 * Registering only Create2 meant a title on the older API got the unresolved-NID
 * default, its funcStat callback never fired, and its game-data check never
 * completed. Virtua Fighter 5 calls this once during its load and stops there. */
static GAME_COLD void game_log_datacheck_create_legacy(void)
{
    printf("[cellGame] DataCheckCreate -> Create2%c", 10);
}

s32 cellGameDataCheckCreate(u32 version, const char* dirName, u32 errDialog,
                            void* funcStat, u32 container)
{
    game_log_datacheck_create_legacy();
    return cellGameDataCheckCreate2(version, dirName, errDialog, funcStat, container);
}

/* cellHddGameCheck (exported from cellSysutil, not cellGame) -- the HDD-game
 * counterpart of cellGameDataCheckCreate2. Same five arguments, and RPCS3
 * aliases all three callback structs to the CellGameData ones, so it shares
 * gamedata_stat_callback above verbatim; only the return/error codes are the
 * cellHddGame set.
 *
 * This is asynchronous from the title's point of view: firmware runs funcStat
 * and the boot state machine waits on it. An unregistered NID here returns the
 * fake CELL_OK default WITHOUT ever running the callback, so the title waits
 * forever. Rampage World Tour calls this once, loads its entire front-end, then
 * spins in its wait loop polling cellSysutilGetSystemParamInt. */
s32 cellHddGameCheck(u32 version, const char* dirName, u32 errDialog,
                     void* funcStat, u32 container)
{
    (void)errDialog; (void)container;
    uint32_t dir_ea   = (uint32_t)(uintptr_t)dirName;
    uint32_t func_opd = (uint32_t)(uintptr_t)funcStat;

    /* Deliberately not rejecting version != 0 the way Create2 does: the HDD-game
     * API predates that check and launch-window titles pass their own value. */
    if (!dir_ea || !func_opd)
        return CELL_HDDGAME_ERROR_PARAM;

    s32 result = gamedata_stat_callback("HddGameCheck", version, dir_ea,
                                        func_opd, CELL_HDDGAME_ISNEWDATA_EXIST);
    if (result < 0)
        return CELL_HDDGAME_ERROR_CBRESULT;
    return CELL_HDDGAME_RET_OK;
}

/* The write side of GetParamString: a title that has just created its game data
 * fills PARAM.SFO in before writing it out. Twisted Metal only reaches this at
 * all once cellGameCreateGameData works, which is why the NID sat unresolved
 * until sage's cellGame work landed -- the regression gate caught it as
 * UNRESOLVED 0xDAA5CD20 the first time the two were built together.
 *
 * Stores into the same statics GetParamString reads, so Create -> Set -> Get
 * returns what the title wrote. ponytail: in memory only, not persisted to a
 * PARAM.SFO on disk. Add that when a title is found that writes the data, exits,
 * and expects to read it back on the next run. */
static GAME_COLD void game_log_set_param_unknown(s32 id)
{
    printf("[cellGame] SetParamString: unknown param id %d (ignored)\n", id);
}

static GAME_COLD void game_log_set_param(s32 id, const char* value)
{
    printf("[cellGame] SetParamString(id=%d) = \"%s\"\n", id, value);
}

s32 cellGameSetParamString(s32 id, const char* buf)
{
    /* `buf` is a GUEST address (raw r4), like GetParamString's -- a host
     * dereference here faults. See [[guest-pointer-abi]]. */
    uint32_t buf_ea = (uint32_t)(uintptr_t)buf;
    if (!buf_ea)
        return CELL_GAME_ERROR_PARAM;
    const char* src = (const char*)(vm_base + buf_ea);

    const unsigned slot = game_param_string_slot(id);
    if (slot >= 5u) {
        game_log_set_param_unknown(id);
        return CELL_OK;
    }
    char* const dst = s_param_string_bufs[slot];
    size_t n = game_copy_str(dst, s_param_string_caps[slot], src);
    if (slot == 1u)
        s_title_id_len = n;
    game_log_set_param(id, dst);
    return CELL_OK;
}

static GAME_COLD void game_log_get_param_int(s32 id)
{
    printf("[cellGame] GetParamInt(id=%d)\n", id);
}

static GAME_COLD void game_log_unknown_param_int(s32 id)
{
    printf("[cellGame] WARNING: unknown param int id %d\n", id);
}

static inline int game_param_int_known(s32 id)
{
    return ((u32)id - (u32)CELL_GAME_PARAMID_PARENTAL_LEVEL) <=
           (u32)(CELL_GAME_PARAMID_SOUND_FORMAT - CELL_GAME_PARAMID_PARENTAL_LEVEL);
}

static GAME_NOINLINE s32 get_param_int_slow(s32 id, uint32_t value_ea)
{
    if (game_log_verbose())
        game_log_get_param_int(id);

    /* `value` is a GUEST address; write big-endian via vm_write32. */
    if (!value_ea)
        return CELL_GAME_ERROR_PARAM;

    if (!game_param_int_known(id)) {
        game_log_unknown_param_int(id);
        vm_write32(value_ea, 0);
        return CELL_OK;
    }
    if (game_guest_store_needs_slow(value_ea))
        vm_write32_slow_(value_ea, 0);
    else
        game_guest_store32_fast(value_ea, 0);
    return CELL_OK;
}

s32 cellGameGetParamInt(s32 id, s32* value)
{
    uint32_t value_ea = (uint32_t)(uintptr_t)value;
    if (GAME_UNLIKELY(GAME_LOAD_RLX32(&s_game_verbose) != 0 ||
                      !value_ea || !game_param_int_known(id) ||
                      game_guest_store_needs_slow(value_ea)))
        return get_param_int_slow(id, value_ea);

    game_guest_store32_fast(value_ea, 0);
    return CELL_OK;
}

static GAME_COLD void game_log_get_param_string(s32 id, u32 bufsize)
{
    printf("[cellGame] GetParamString(id=%d, bufsize=%u)\n", id, bufsize);
}

static GAME_COLD void game_log_unknown_param_string(s32 id)
{
    printf("[cellGame] WARNING: unknown param string id %d\n", id);
}

static GAME_NOINLINE s32 get_param_string_slow(s32 id, uint32_t buf_ea, u32 bufsize)
{
    if (game_log_verbose())
        game_log_get_param_string(id, bufsize);

    /* `buf` is a GUEST address (raw r4); translate through vm_base. Strings are
     * byte data, so no byte-swap -- just write into the guest buffer. A raw
     * strncpy(buf, ...) faulted on the guest stack address. */
    if (!buf_ea || bufsize == 0)
        return CELL_GAME_ERROR_PARAM;
    char* hbuf = (char*)(vm_base + buf_ea);

    const char* src = game_param_string_src(id);
    if (!src) {
        game_log_unknown_param_string(id);
        hbuf[0] = '\0';
        return CELL_OK;
    }
    game_copy_str(hbuf, (size_t)bufsize, src);
    return CELL_OK;
}

s32 cellGameGetParamString(s32 id, char* buf, u32 bufsize)
{
    uint32_t buf_ea = (uint32_t)(uintptr_t)buf;
    if (GAME_UNLIKELY(GAME_LOAD_RLX32(&s_game_verbose) != 0 ||
                      !buf_ea || bufsize == 0))
        return get_param_string_slow(id, buf_ea, bufsize);

    const char* src = game_param_string_src(id);
    if (GAME_UNLIKELY(!src))
        return get_param_string_slow(id, buf_ea, bufsize);

    game_copy_str((char*)(vm_base + buf_ea), (size_t)bufsize, src);
    return CELL_OK;
}

static GAME_COLD void game_log_create_game_data(void)
{
    printf("[cellGame] CreateGameData()\n");
}

s32 cellGameCreateGameData(CellGameSetInitParams* init, char* tmp_contentInfoPath,
                            char* tmp_usrdirPath)
{
    if (GAME_UNLIKELY(game_log_verbose()))
        game_log_create_game_data();

    uint32_t init_ea = (uint32_t)(uintptr_t)init;   /* guest addrs */
    if (!init_ea)
        return CELL_GAME_ERROR_PARAM;

    /* Create the directory the title ASKED for, not s_title_id.
     *
     * The install handshake is: cellGameDataCheck(type=GAMEDATA, dirName) ->
     * CELL_GAME_RET_NONE ("no data yet") -> the title calls
     * cellGameCreateGameData -> it checks again and expects to find it. This
     * created <content>/s_title_id instead, and s_title_id is the placeholder
     * "BLES00000" unless a PARAM.SFO set it -- so DataCheck kept looking for
     * <content>/NPUA80523, never found it, and Tokyo Jungle's installer span
     * DataCheck/CreateGameData forever.
     *
     * s_check_dir is the dirName from the check session that immediately
     * precedes this call, which is exactly what firmware creates. */
    const char* create_dir = s_check_dir[0] ? s_check_dir : s_title_id;
    size_t dlen = s_check_dir[0] ? s_check_dir_len : s_title_id_len;
    const char* root = content_root();

    char path[CELL_GAME_PATH_MAX];
    size_t plen = game_copy_path(path, sizeof(path), root, s_content_path_len,
                                 "/", 1, create_dir, dlen);
    ensure_dirs(path);

    /* Also create USRDIR; append in-place to avoid a second path scratch
     * buffer with identical truncation behaviour. */
    game_copy_path(path + plen, sizeof(path) - plen, "/USRDIR", 7, NULL, 0, NULL, 0);
    ensure_dirs(path);

    /* Host paths are only for host filesystem access. Guest code feeds these
     * results back to cellFs, which resolves PS3 virtual paths through VFS. */
    uint32_t cip_ea = (uint32_t)(uintptr_t)tmp_contentInfoPath;
    uint32_t usr_ea = (uint32_t)(uintptr_t)tmp_usrdirPath;
    if (cip_ea) {
        game_copy_path((char*)(vm_base + cip_ea), CELL_GAME_PATH_MAX,
                       "/dev_hdd0/game/", 15, create_dir, dlen, NULL, 0);
    }
    if (usr_ea) {
        game_copy_path((char*)(vm_base + usr_ea), CELL_GAME_PATH_MAX,
                       "/dev_hdd0/game/", 15, create_dir, dlen, "/USRDIR", 7);
    }

    return CELL_OK;
}

static GAME_COLD void game_log_delete_game_data(const char* dir)
{
    printf("[cellGame] DeleteGameData(dir='%s')\n", dir ? dir : "<null>");
}

static GAME_COLD void game_log_delete_game_data_safety(void)
{
    printf("[cellGame] WARNING: DeleteGameData not performing recursive delete for safety\n");
}

s32 cellGameDeleteGameData(const char* dirName)
{
    /* dirName is a GUEST address, like DataCheck/ContentErrorDialog's. */
    uint32_t dir_ea = (uint32_t)(uintptr_t)dirName;
    const char* dir = (dir_ea && vm_base) ? (const char*)(vm_base + dir_ea) : "<null>";
    game_log_delete_game_data(dir);

    if (!dir_ea || !vm_base)
        return CELL_GAME_ERROR_PARAM;

    /* We won't recursively delete host directories for safety.
       Just report success. The game should handle this gracefully. */
    game_log_delete_game_data_safety();
    return CELL_OK;
}

/* cellGameSetExitParam is implemented in cellGameExec.c with the correct
 * PS3 SDK signature (CellGameExecBootParam*). Not duplicated here. */

static GAME_COLD void game_log_get_size_kb(void)
{
    printf("[cellGame] GetSizeKB()\n");
}

s32 cellGameGetSizeKB(s32* sizeKB)
{
    game_log_get_size_kb();

    uint32_t sizeKB_ea = (uint32_t)(uintptr_t)sizeKB;
    if (!sizeKB_ea)
        return CELL_GAME_ERROR_PARAM;

    /* Report the content directory's size (guest addr; 0 for now). */
    vm_write32(sizeKB_ea, 0);
    return CELL_OK;
}

static GAME_COLD void game_log_get_local_web_path(void)
{
    printf("[cellGame] GetLocalWebContentPath()\n");
}

s32 cellGameGetLocalWebContentPath(char* path)
{
    game_log_get_local_web_path();

    if (!path)
        return CELL_GAME_ERROR_PARAM;

    uint32_t path_ea = (uint32_t)(uintptr_t)path;
    if (!vm_base)
        return CELL_GAME_ERROR_PARAM;
    game_copy_path((char*)(vm_base + path_ea), CELL_GAME_PATH_MAX,
                   "/dev_hdd0/game/", 15, s_title_id, s_title_id_len,
                   "/USRDIR/web", 11);

    return CELL_OK;
}

/* cellGameContentErrorDialog -- firmware puts a system error message on screen
 * ("the game data is corrupted", "not enough space", ...) and, for the 1xx
 * types, the title exits as soon as it returns.
 *
 * It has to exist even as a stub, and it has to SAY what it was asked to show.
 * LBP calls this as the very last thing its "bringup" thread does before
 * sys_ppu_thread_exit(0): the thread's result feeds main's startup gate, main
 * sees a false, runs its teardown and calls exit(0). Unimplemented, the whole
 * sequence reads as a clean voluntary shutdown with no cause anywhere in the
 * log -- the title looks like it simply finished. The dialog type and dirName
 * are the only place the actual complaint is named, so print them.
 *
 * Returning CELL_OK is correct: firmware returns success for "the dialog was
 * shown". It does not mean the underlying content problem went away. */
static GAME_COLD void game_log_content_error(s32 type, const char* what,
                                                 const char* dir, s32 errNeedSizeKB)
{
    printf("[cellGame] *** ContentErrorDialog: %s (type=%d) dir='%s' needSizeKB=%d\n",
           what, type, dir, errNeedSizeKB);
    if (type >= 100)
        printf("[cellGame] *** this is an EXIT dialog -- the title quits after this\n");
    fflush(stdout);
}

s32 cellGameContentErrorDialog(s32 type, s32 errNeedSizeKB, const char* dirName)
{
    /* dirName is a GUEST address; translate before use (same as DataCheck). */
    uint32_t dir_ea = (uint32_t)(uintptr_t)dirName;
    const char* dir = (dir_ea && vm_base) ? (const char*)(vm_base + dir_ea) : "<null>";

    const char* what;
    switch (type) {
        case 0:   what = "BROKEN_GAMEDATA";           break;
        case 1:   what = "BROKEN_HDDGAME";            break;
        case 2:   what = "NOSPACE";                   break;
        case 100: what = "BROKEN_EXIT_GAMEDATA";      break;
        case 101: what = "BROKEN_EXIT_HDDGAME";       break;
        case 102: what = "NOSPACE_EXIT";              break;
        default:  what = "<unknown type>";            break;
    }

    game_log_content_error(type, what, dir, errNeedSizeKB);

    return CELL_OK;
}
