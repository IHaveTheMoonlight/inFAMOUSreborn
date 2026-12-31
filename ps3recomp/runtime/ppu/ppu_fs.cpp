/*
 * ps3recomp - cellFs VFS (sys_fs HLE)
 *
 * Backs the game's file I/O with the real host filesystem so it can load its
 * data/config/assets. Guest PS3 paths (/dev_bdvd/..., /app_home/..., /dev_hdd0,
 * etc.) are translated to a host root (the game directory that contains
 * PS3_GAME), set by the boot harness from the EBOOT path (or $PS3_VFS_ROOT).
 *
 * Only the calls the boot actually imports are implemented:
 *   cellFsOpen/Close/Read/Write/Lseek/Stat/Fstat/Opendir/Readdir/Closedir/
 *   Mkdir/Rmdir/Unlink/Fsync.
 *
 * Context-aware HLE: guest pointers (path, buffers, out params) are read/written
 * through vm_base in big-endian.
 */
#include "ppu_recomp.h"      /* ppu_context */
#include "../../libs/filesystem/edat.h"
#include "ps3emu/endian.h"   /* ps3_bswap32 / ps3_bswap64 */
#include "ps3emu/nid.h"      /* ps3_compute_nid */
#include "ps3emu/guest_call.h" /* ps3_invoke_guest: AIO completion is a guest OPD */
#include "sdata_decrypt.h"   /* SDATA/EDAT (NPD) decryption for cellFsSdataOpen */
#include "ps3emu/hz_stats.h"   /* v225A hitch attribution: guest file-read time */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <thread>   /* v114 */
#include <chrono>
#include "../platform/win32_dirent.h"   /* <dirent.h>, or a Win32 stand-in */

/* Guest-resolving host backtrace (ppu_loader.cpp). Must be declared at file scope:
 * `extern "C"` inside a function body is ill-formed in C++. */
extern "C" void ydkj_host_bt(const char* tag);
#include <errno.h>
#include <fcntl.h>
#ifdef _WIN32
#include <io.h>          /* open/close on MinGW */
#else
#include <unistd.h>
#endif
#ifndef O_BINARY
#define O_BINARY 0       /* POSIX has no text/binary distinction */
#endif

extern "C" uint8_t* vm_base;
extern "C" void ppu_guest_caller(char* out, size_t n);
extern "C" uint32_t ppu_vm_size;
extern "C" void     ps3_hle_register_ctx(uint32_t nid, const char* name, void (*fn)(ppu_context*));
extern "C" void     vm_write32(uint64_t a, uint32_t v);
extern "C" void     vm_write64(uint64_t a, uint64_t v);
#include "../platform/win32_backtrace.h"   /* RtlCaptureStackBackTrace / GetModuleHandleA on POSIX */

/* Host root that the PS3 mount points map into (dir containing PS3_GAME). */
extern "C" { const char* ppu_vfs_root = "."; }

#if defined(__GNUC__) || defined(__clang__)
#  define FS_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define FS_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define FS_NOINLINE    __attribute__((noinline))
#  define FS_ALWAYS_INLINE inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#  define FS_LIKELY(x)   (x)
#  define FS_UNLIKELY(x) (x)
#  define FS_NOINLINE    __declspec(noinline)
#  define FS_ALWAYS_INLINE __forceinline
#else
#  define FS_LIKELY(x)   (x)
#  define FS_UNLIKELY(x) (x)
#  define FS_NOINLINE
#  define FS_ALWAYS_INLINE inline
#endif

/* Hardware-agnostic SIMD capability gates for the hot length-known path
 * compare/copy helpers: x86-64 SSE2/SSE4.1/AVX2, ARM64 NEON, or portable C++.
 * MSVC's ARM64 intrinsics live in arm64_neon.h; clang-cl uses arm_neon.h. */
#if defined(__AVX2__)
#  define FS_SIMD_AVX2 1
#endif
#if defined(__SSE4_1__)
#  define FS_SIMD_SSE41 1
#endif
#if defined(__SSE2__) || (defined(_MSC_VER) && (defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)))
#  define FS_SIMD_SSE2 1
#endif
#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)) && \
    (defined(FS_SIMD_AVX2) || defined(FS_SIMD_SSE2))
#  include <immintrin.h>
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
#  if defined(__ARM_NEON) || defined(_M_ARM64)
#    if defined(_MSC_VER) && !defined(__clang__)
#      include <arm64_neon.h>
#    else
#      include <arm_neon.h>
#    endif
#    define FS_SIMD_NEON 1
#  endif
#endif

/* SPU lock-line coherence check; consumers that link without the SPU runtime
 * leave the weak symbol null and the bulk stat store uses the plain path. */
#ifdef _WIN32
extern "C" int spu_coh_is_reserved(uint32_t addr);
#else
extern "C" __attribute__((weak)) int spu_coh_is_reserved(uint32_t addr);
#endif

/* Write-watch gate and PPU reservation-break flag shared with ppu_memory.h;
 * the bulk stat store checks them just like vm_write32/64 so diagnostic and
 * reservation modes still see every guest field store. */
extern "C" uint32_t g_ww_hi;
extern "C" int g_resv_store_active;

/* Inline SPU reservation probe for the bulk stat writer, mirroring the one in
 * ppu_memory.h: one armed-gate load + bitmap bits instead of a cross-TU call
 * per cache line on every cellFsStat/cellFsFstat. Handles the weak sentinel
 * (-1) exactly as ppu_memory.h does so a standalone test that only stubs
 * spu_coh_is_reserved never dereferences an absent bitmap.
 *
 * Cold probe used when the weak coherence gate is absent or holds that -1
 * sentinel; kept out of line so the hot stat store stays small. */
static FS_NOINLINE int fs_coh_stat_reserved_fallback_(uint32_t l0, uint32_t l1)
{
    return spu_coh_is_reserved ? (spu_coh_is_reserved(l0) ||
            (l1 != l0 && spu_coh_is_reserved(l1))) : 0;
}

#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
extern "C" {
extern unsigned char s_coh_bitmap[] __attribute__((weak));
extern volatile int s_coh_armed __attribute__((weak));
}
static inline int fs_coh_stat_reserved(uint32_t sb)
{
    const uint32_t l0 = sb & ~127u;
    const uint32_t l1 = (sb + 51u) & ~127u;
    if (FS_UNLIKELY((uintptr_t)(const void*)&s_coh_armed == 0))
        return fs_coh_stat_reserved_fallback_(l0, l1);
    const int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (FS_UNLIKELY(armed <= 0)) {
        if (FS_UNLIKELY(armed < 0))
            return fs_coh_stat_reserved_fallback_(l0, l1);
        return 0;
    }
    const uint32_t line0 = l0 >> 7;
    if (((__atomic_load_n(&s_coh_bitmap[line0 >> 3], __ATOMIC_RELAXED)
          >> (line0 & 7u)) & 1u) != 0)
        return 1;
    if (l1 != l0) {
        const uint32_t line1 = l1 >> 7;
        if (((__atomic_load_n(&s_coh_bitmap[line1 >> 3], __ATOMIC_RELAXED)
              >> (line1 & 7u)) & 1u) != 0)
            return 1;
    }
    return 0;
}
#else
static inline int fs_coh_stat_reserved(uint32_t sb)
{
    const uint32_t l0 = sb & ~127u;
    const uint32_t l1 = (sb + 51u) & ~127u;
    return fs_coh_stat_reserved_fallback_(l0, l1);
}
#endif

/* CELL_FS return / mode / flag constants. */
#define CELL_OK              0
#define CELL_FS_ENOENT       (-2147418106)   /* 0x80010006 -- was -2147418090, which is 0x80010016 = CELL_ENOTCONN, not ENOENT */
#define CELL_FS_EISDIR       (-2147418094)   /* 0x80010012 */
#define CELL_FS_EIO          (-2147418111)
#define CELL_FS_S_IFDIR      0x4000u
#define CELL_FS_S_IFREG      0x8000u
#define CELL_FS_O_RDONLY     0
#define CELL_FS_O_WRONLY     1
#define CELL_FS_O_RDWR       2
#define CELL_FS_O_CREAT      0x0200
#define CELL_FS_O_TRUNC      0x0400
#define CELL_FS_O_APPEND     0x0100
#define CELL_FS_SEEK_SET     0
#define CELL_FS_SEEK_CUR     1
#define CELL_FS_SEEK_END     2
#define CELL_FS_TYPE_DIR     1
#define CELL_FS_TYPE_REG     2

/* ---- cached diagnostic & mount environment vars (zero getenv on hot path) ---- */
/* All cold tracing knobs collapse into one bitmask so the hot read/write/stat
 * paths test a single value instead of a chain of per-flag loads/branches. */
enum {
    FS_DIAG_LOG        = 1u << 0,  /* PS3_FSLOG: [FSDBG]/open/stat/read tracing */
    FS_DIAG_CALLER     = 1u << 1,  /* FS_CALLER: guest caller on open/close/lseek/fstat */
    FS_DIAG_LOG_BT     = 1u << 2,  /* PS3_FSLOG_BT: open backtraces + write config chain */
    FS_DIAG_READ_ALL   = 1u << 3,  /* FS_READ_ALL: log every read */
    FS_DIAG_READ_PATH  = 1u << 4,  /* FS_READ_PATH: print guest path on reads */
    FS_DIAG_LOG_TOC    = 1u << 5,  /* PS3_FSLOG_TOC: data.toc read stack scan */
    FS_DIAG_READ_DELAY = 1u << 6,  /* FS_READ_DELAY_MS > 0 */
    FS_DIAG_EOF        = 1u << 7,  /* PS3_FSLOG_EOF=<fd>,<lim> */
    FS_DIAG_READS_ANY  = 1u << 8,  /* PS3_FSLOG_READS set: USM read tracing */
    FS_DIAG_READS_FD   = 1u << 9,  /* PS3_FSLOG_READS=<fd>: per-fd read log */
    FS_DIAG_FSTAT_CAP  = 1u << 10, /* FS_FSTAT_CAP=<bytes> */
    FS_DIAG_FPOS       = FS_DIAG_LOG | FS_DIAG_EOF | FS_DIAG_READS_FD,
    FS_DIAG_NEEDS_FDPATH = FS_DIAG_READ_PATH | FS_DIAG_FSTAT_CAP,
};

struct FsEnvCfg {
    const char* hdd0_root;
    const char* dev_flash_root;
    const char* fs_stack;
    const char* fstat_cap_path;
    size_t      hdd0_root_len;
    size_t      dev_flash_root_len;
    long        fstat_cap;
    long        read_delay_ms;
    int         eof_fd;
    long        eof_lim;
    int         log_reads_fd;
    uint32_t    diag;
    uint64_t    block_size;
};

static FsEnvCfg g_fs_env;
static int g_fs_env_state = 0; /* 0 = uninit, 1 = initializing, 2 = ready */

static inline int fs_env_cas_state_(int* p, int exp, int val)
{
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_compare_exchange_n(p, &exp, val, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
#elif defined(_MSC_VER)
    return _InterlockedCompareExchange((volatile long*)p, (long)val, (long)exp) == (long)exp;
#else
    if (*p != exp) return 0;
    *p = val;
    return 1;
#endif
}

static inline int fs_env_load_state_(void)
{
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(&g_fs_env_state, __ATOMIC_ACQUIRE);
#else
    return *(volatile int*)&g_fs_env_state;
#endif
}

static inline void fs_env_store_state_(int val)
{
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&g_fs_env_state, val, __ATOMIC_RELEASE);
#else
    *(volatile int*)&g_fs_env_state = val;
#endif
}

static FS_NOINLINE const FsEnvCfg* fs_env_init_slow_(void)
{
    while (!fs_env_cas_state_(&g_fs_env_state, 0, 1)) {
        if (fs_env_load_state_() == 2) return &g_fs_env;
    }
    FsEnvCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.hdd0_root = getenv("PS3_HDD0_ROOT");
    const char* fw = getenv("PS3_DEV_FLASH");
    cfg.dev_flash_root = (fw && *fw) ? fw : "D:/recomp/tools/rpcs3/dev_flash";
    cfg.hdd0_root_len = cfg.hdd0_root ? strlen(cfg.hdd0_root) : 0;
    cfg.dev_flash_root_len = strlen(cfg.dev_flash_root);
    cfg.fs_stack = getenv("FS_STACK");
    const char* cap = getenv("FS_FSTAT_CAP");
    cfg.fstat_cap = cap ? strtol(cap, 0, 0) : 0;
    if (cfg.fstat_cap > 0) cfg.diag |= FS_DIAG_FSTAT_CAP;
    cfg.fstat_cap_path = getenv("FS_FSTAT_CAP_PATH");
    const char* dly = getenv("FS_READ_DELAY_MS");
    cfg.read_delay_ms = dly ? atol(dly) : 0;
    if (cfg.read_delay_ms < 0) cfg.read_delay_ms = 0;
    if (cfg.read_delay_ms) {
        cfg.diag |= FS_DIAG_READ_DELAY;
        fprintf(stderr, "[fs] v114 CAUSAL TEST: +%ld ms after every 64 KB read (FS_READ_DELAY_MS)\n", cfg.read_delay_ms);
    }
    const char* eof_e = getenv("PS3_FSLOG_EOF");
    if (eof_e) {
        cfg.eof_fd = atoi(eof_e);
        const char* c = strchr(eof_e, ',');
        cfg.eof_lim = c ? atol(c + 1) : 0;
    } else {
        cfg.eof_fd = -1;
    }
    if (cfg.eof_fd >= 0) cfg.diag |= FS_DIAG_EOF;
    const char* lr = getenv("PS3_FSLOG_READS");
    if (lr) cfg.diag |= FS_DIAG_READS_ANY;
    cfg.log_reads_fd = lr ? atoi(lr) : -1;
    if (cfg.log_reads_fd >= 0) cfg.diag |= FS_DIAG_READS_FD;
    if (getenv("PS3_FSLOG") != nullptr)      cfg.diag |= FS_DIAG_LOG;
    if (getenv("FS_CALLER") != nullptr)      cfg.diag |= FS_DIAG_CALLER;
    if (getenv("PS3_FSLOG_BT") != nullptr)   cfg.diag |= FS_DIAG_LOG_BT;
    if (getenv("FS_READ_ALL") != nullptr)    cfg.diag |= FS_DIAG_READ_ALL;
    if (getenv("FS_READ_PATH") != nullptr)   cfg.diag |= FS_DIAG_READ_PATH;
    if (getenv("PS3_FSLOG_TOC") != nullptr)  cfg.diag |= FS_DIAG_LOG_TOC;
    const char* bs_e = getenv("PS3_FS_BLOCK_SIZE");
    uint64_t bs = (bs_e && *bs_e) ? (uint64_t)strtoull(bs_e, nullptr, 0) : 4096ull;
    cfg.block_size = bs ? bs : 4096ull;
    g_fs_env = cfg;
    fs_env_store_state_(2);
    return &g_fs_env;
}

static inline const FsEnvCfg* fs_env(void)
{
#if defined(__GNUC__) || defined(__clang__)
    if (__builtin_expect(fs_env_load_state_() == 2, 1)) return &g_fs_env;
#else
    if (fs_env_load_state_() == 2) return &g_fs_env;
#endif
    return fs_env_init_slow_();
}

/* ---- guest memory string helpers ---- */
static size_t guest_strcpy(char* dst, uint32_t gaddr, size_t cap)
{
    if (!cap) return 0;
    size_t max_len = cap - 1;
    if (ppu_vm_size) {
        if (gaddr >= ppu_vm_size) { dst[0] = 0; return 0; }
        size_t avail = (size_t)(ppu_vm_size - gaddr);
        if (avail < max_len) max_len = avail;
    }
    const char* src = (const char*)(vm_base + gaddr);
    const char* nul = (const char*)memchr(src, 0, max_len);
    size_t len = nul ? (size_t)(nul - src) : max_len;
    if (len) memcpy(dst, src, len);
    dst[len] = 0;
    return len;
}

/* View a guest NUL-terminated path without copying it out of guest memory.
 * Returns NULL only for an out-of-range/zero-capacity address, in which case
 * *out_len is 0 (the same empty path guest_strcpy() produces). */
static inline const char* guest_str_view(uint32_t gaddr, size_t cap, size_t* out_len)
{
    if (!cap) { *out_len = 0; return nullptr; }
    size_t max_len = cap - 1;
    if (ppu_vm_size) {
        if (gaddr >= ppu_vm_size) { *out_len = 0; return nullptr; }
        size_t avail = (size_t)(ppu_vm_size - gaddr);
        if (avail < max_len) max_len = avail;
    }
    const char* src = (const char*)(vm_base + gaddr);
    const char* nul = (const char*)memchr(src, 0, max_len);
    *out_len = nul ? (size_t)(nul - src) : max_len;
    return src;
}

static inline void fs_copy_norm_len_(char* dst, size_t* pos, size_t cap,
                                     const char* src, size_t len)
{
    size_t i = *pos;
    size_t limit = cap ? cap - 1 : 0;
    if (i >= limit) return;
    size_t avail = limit - i;
    if (len > avail) len = avail;
    if (len) {
        memcpy(dst + i, src, len);
        char* bs = (char*)memchr(dst + i, '\\', len);
        while (bs) {
            *bs = '/';
            size_t rem = len - (size_t)(bs - (dst + i)) - 1;
            bs = rem ? (char*)memchr(bs + 1, '\\', rem) : nullptr;
        }
    }
    *pos = i + len;
}

static inline size_t fs_join_norm_len_(char* out, size_t cap,
                                       const char* root, size_t root_len,
                                       const char* rel, size_t rel_len)
{
    if (!cap) return 0;
    size_t pos = 0;
    fs_copy_norm_len_(out, &pos, cap, root, root_len);
    if (pos < cap - 1) out[pos++] = '/';
    fs_copy_norm_len_(out, &pos, cap, rel, rel_len);
    out[pos] = 0;
    return pos;
}

static inline size_t fs_copy_trunc_(char* dst, size_t cap, const char* src)
{
    if (!cap) return 0;
    size_t len = strlen(src);
    if (len >= cap) len = cap - 1;
    if (len) memcpy(dst, src, len);
    dst[len] = 0;
    return len;
}

/* Defined in runtime/syscalls/sys_fs.c -- shared by all three path
 * translators. (extern "C" is ill-formed at block scope.) */
extern "C" void ps3_vfs_ps3game_fallback(char* path, size_t cap);

/* NPDRM: an EDAT is decrypted once into a <path>.dec cache file and that is
 * opened in its place. Kept out-of-line so the common non-EDAT open path does
 * not reserve a 1.2 KB dec_path stack buffer. */
static FS_NOINLINE void fs_edat_resolve_path_(char* hpath, size_t cap)
{
    char dec_path[1200];
    const char* use = edat_resolve(hpath, dec_path, sizeof dec_path);
    if (use != hpath) fs_copy_trunc_(hpath, cap, use);
}

/* Read the first four bytes without disturbing the fd's file offset. */
static inline int fs_read_magic4(int fd, unsigned char magic[4])
{
#ifdef _WIN32
    int n = _read(fd, magic, 4);
    _lseek(fd, 0, SEEK_SET);
    return n;
#else
    return (int)pread(fd, magic, 4, 0);
#endif
}

static FS_NOINLINE void fs_open_log_(const FsEnvCfg* env, const char* gpath, int fd, uint32_t diag)
{
    if (diag & FS_DIAG_CALLER) {
        char who[64] = "?";
        ppu_guest_caller(who, sizeof who);
        fprintf(stderr, "[fs] open '%s' -> fd %d  (opened by %s)\n", gpath, fd, who);
        /* FS_STACK=<substr>: every open funnels through one guest wrapper, so
         * one caller level says nothing about WHICH subsystem wanted the file.
         * Dump the guest call chain for the opens that matter. */
        if (env->fs_stack && *env->fs_stack && strstr(gpath, env->fs_stack)) ydkj_host_bt("fs-open");
    } else if (diag & (FS_DIAG_LOG | FS_DIAG_LOG_BT)) {
        fprintf(stderr, "[fs] open '%s' -> fd %d\n", gpath, fd);
    }
    if ((diag & FS_DIAG_LOG_BT) && strstr(gpath, ".usm")) {
        /* Resolve to GUEST functions (raw host RVAs are useless here): this tells us
         * which criMv/criFs function opened the movie, so the reader-attach path
         * (stream+0x10, never wired => movie opened but never read) can be found. */
        fprintf(stderr,"[USMBT] open '%s' -> fd %d\n", gpath, fd); fflush(stderr);
        ydkj_host_bt("usm-open");
    }
}

static FS_NOINLINE void fs_open_fail_(const char* gpath, const char* hpath,
                                      ppu_context* ctx)
{
    fprintf(stderr, "[fs] open FAIL '%s' -> '%s'\n", gpath, hpath);
    ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_ENOENT;
}

/* ps3_vfs_ps3game_fallback() only does work for paths containing /PS3_GAME/
 * or /USRDIR/. Host paths are slash-normalized, so a single scan skips the
 * fallback's stat() on every ordinary path. */
static inline int fs_path_needs_fallback(const char* path)
{
    for (const char* p = path; *p; p++) {
        if (*p != '/') continue;
        if (p[1] == 'P' && strncmp(p, "/PS3_GAME/", 10) == 0) return 1;
        if (p[1] == 'U' && strncmp(p, "/USRDIR/", 8) == 0) return 1;
    }
    return 0;
}

/* ---- thread-local base-path cache (pure mapping math; no host I/O) ---- */
#define FS_PATH_CACHE_SLOTS 4
struct FsPathCacheEntry {
    const char* hdd0_root;
    const char* dev_flash_root;
    uint64_t    hash;
    uint16_t    root_len;
    uint16_t    guest_len;
    uint16_t    host_len;
    uint8_t     valid;
    char        root_path[1024];
    char        guest_path[1024];
    char        host_path[1100];
};
static thread_local FsPathCacheEntry s_tls_path_cache[FS_PATH_CACHE_SLOTS];

static inline uint64_t fs_hash_path(const char* s, size_t len)
{
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (uint64_t)len;
    const unsigned char* p = (const unsigned char*)s;
    size_t rem = len;
    while (rem >= 8) {
        uint64_t w;
        memcpy(&w, p, 8);
        h = (h ^ w) * 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27;
        p += 8;
        rem -= 8;
    }
    if (rem > 0) {
        /* One overlapping final word for len >= 8: every byte stays inside
         * [s, s+len), so the byte-at-a-time tail switch disappears. */
        uint64_t tail = 0;
        if (len >= 8) {
            memcpy(&tail, (const unsigned char*)s + (len - 8), 8);
        } else {
            for (size_t i = 0; i < rem; i++)
                tail |= (uint64_t)p[i] << (i * 8);
        }
        h = (h ^ tail) * 0x94D049BB133111EBULL;
    }
    h ^= h >> 31;
    h *= 0xD6E8FEB86659FD93ULL;
    h ^= h >> 32;
    return h;
}

/* Length-known inline compare/copy: the cache hot paths validate and copy
 * paths whose length is already part of the key, so avoiding libc calls
 * removes argument spills and stack frames without any over-read. Wide
 * loads/stores are overlapped inside [0, n), so every byte touched stays
 * within the exact path length even when the destination has no slack. */
#if defined(FS_SIMD_AVX2)
static inline int fs_eq32_(const unsigned char* x, const unsigned char* y)
{
    const __m256i a = _mm256_loadu_si256((const __m256i*)(const void*)x);
    const __m256i b = _mm256_loadu_si256((const __m256i*)(const void*)y);
    return _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)) == -1;
}
static inline void fs_copy32_(char* d, const char* s)
{
    _mm256_storeu_si256((__m256i*)(void*)d,
                        _mm256_loadu_si256((const __m256i*)(const void*)s));
}
#endif
#if defined(FS_SIMD_SSE2)
static inline int fs_eq16_(const unsigned char* x, const unsigned char* y)
{
    const __m128i a = _mm_loadu_si128((const __m128i*)(const void*)x);
    const __m128i b = _mm_loadu_si128((const __m128i*)(const void*)y);
    const __m128i eq = _mm_cmpeq_epi8(a, b);
#if defined(FS_SIMD_SSE41)
    return _mm_testc_si128(eq, _mm_set1_epi8(-1)) != 0;
#else
    return _mm_movemask_epi8(eq) == 0xFFFF;
#endif
}
static inline void fs_copy16_(char* d, const char* s)
{
    _mm_storeu_si128((__m128i*)(void*)d,
                     _mm_loadu_si128((const __m128i*)(const void*)s));
}
#endif
#if defined(FS_SIMD_NEON)
static inline int fs_neon_eq16_(const unsigned char* x, const unsigned char* y)
{
    const uint8x16_t a = vld1q_u8((const uint8_t*)(const void*)x);
    const uint8x16_t b = vld1q_u8((const uint8_t*)(const void*)y);
    return vminvq_u8(vceqq_u8(a, b)) != 0;
}
static inline void fs_neon_copy16_(char* d, const char* s)
{
    vst1q_u8((uint8_t*)(void*)d, vld1q_u8((const uint8_t*)(const void*)s));
}
#endif

static inline int fs_memeq_(const void* a, const void* b, size_t n)
{
    const unsigned char* x = (const unsigned char*)a;
    const unsigned char* y = (const unsigned char*)b;
    size_t i = 0;
#if defined(FS_SIMD_AVX2)
    if (n >= 32) {
        for (; i + 32 <= n; i += 32)
            if (!fs_eq32_(x + i, y + i)) return 0;
        if (i < n) return fs_eq32_(x + n - 32, y + n - 32);
        return 1;
    }
#endif
#if defined(FS_SIMD_SSE2)
    if (n >= 16) {
        for (; i + 16 <= n; i += 16)
            if (!fs_eq16_(x + i, y + i)) return 0;
        if (i < n) return fs_eq16_(x + n - 16, y + n - 16);
        return 1;
    }
#elif defined(FS_SIMD_NEON)
    if (n >= 16) {
        for (; i + 16 <= n; i += 16)
            if (!fs_neon_eq16_(x + i, y + i)) return 0;
        if (i < n) return fs_neon_eq16_(x + n - 16, y + n - 16);
        return 1;
    }
#endif
#if defined(FS_SIMD_AVX2) || defined(FS_SIMD_SSE2) || defined(FS_SIMD_NEON)
    if (n >= 8) {
        uint64_t u, v;
        memcpy(&u, x, 8);
        memcpy(&v, y, 8);
        if (u != v) return 0;
        if (n == 8) return 1;
        memcpy(&u, x + n - 8, 8);
        memcpy(&v, y + n - 8, 8);
        return u == v;
    }
#else
    if (n >= 8) {
        for (; i + 8 <= n; i += 8) {
            uint64_t u, v;
            memcpy(&u, x + i, 8);
            memcpy(&v, y + i, 8);
            if (u != v) return 0;
        }
        if (i < n) {
            uint64_t u, v;
            memcpy(&u, x + n - 8, 8);
            memcpy(&v, y + n - 8, 8);
            return u == v;
        }
        return 1;
    }
#endif
    for (; i < n; i++)
        if (x[i] != y[i]) return 0;
    return 1;
}

static inline void fs_path_copy_(char* dst, const char* src, size_t n)
{
    size_t i = 0;
#if defined(FS_SIMD_AVX2)
    if (n >= 32) {
        for (; i + 32 <= n; i += 32) fs_copy32_(dst + i, src + i);
        if (i < n) fs_copy32_(dst + n - 32, src + n - 32);
        return;
    }
#endif
#if defined(FS_SIMD_SSE2)
    if (n >= 16) {
        for (; i + 16 <= n; i += 16) fs_copy16_(dst + i, src + i);
        if (i < n) fs_copy16_(dst + n - 16, src + n - 16);
        return;
    }
#elif defined(FS_SIMD_NEON)
    if (n >= 16) {
        for (; i + 16 <= n; i += 16) fs_neon_copy16_(dst + i, src + i);
        if (i < n) fs_neon_copy16_(dst + n - 16, src + n - 16);
        return;
    }
#endif
#if defined(FS_SIMD_AVX2) || defined(FS_SIMD_SSE2) || defined(FS_SIMD_NEON)
    if (n >= 8) {
        uint64_t w;
        memcpy(&w, src, 8);
        memcpy(dst, &w, 8);
        if (n == 8) return;
        memcpy(&w, src + n - 8, 8);
        memcpy(dst + n - 8, &w, 8);
        return;
    }
#else
    if (n >= 8) {
        for (; i + 8 <= n; i += 8) {
            uint64_t w;
            memcpy(&w, src + i, 8);
            memcpy(dst + i, &w, 8);
        }
        if (i < n) {
            uint64_t w;
            memcpy(&w, src + n - 8, 8);
            memcpy(dst + n - 8, &w, 8);
        }
        return;
    }
#endif
    for (; i < n; i++) dst[i] = src[i];
}

/* ---- thread-local positive stat cache (invalidated by mutations) ---- */
#define FS_STAT_CACHE_SLOTS 4
struct FsStatCacheEntry {
    uint64_t    hash;
    uint32_t    gen;
    const char* root;
    const char* hdd0_root;
    const char* dev_flash_root;
    uint16_t    guest_len;
    uint8_t     valid;
    uint32_t    mode;
    uint64_t    size;
    char        guest_path[1024];
};
static thread_local FsStatCacheEntry s_tls_stat_cache[FS_STAT_CACHE_SLOTS];
static uint32_t g_fs_stat_gen = 0;

static inline uint32_t fs_stat_gen_load_(void)
{
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(&g_fs_stat_gen, __ATOMIC_ACQUIRE);
#elif defined(_MSC_VER)
    return (uint32_t)_InterlockedCompareExchange((volatile long*)&g_fs_stat_gen, 0, 0);
#else
    return *(volatile uint32_t*)&g_fs_stat_gen;
#endif
}

static inline void fs_stat_gen_bump_(void)
{
#if defined(__GNUC__) || defined(__clang__)
    __atomic_add_fetch(&g_fs_stat_gen, 1, __ATOMIC_ACQ_REL);
#elif defined(_MSC_VER)
    _InterlockedIncrement((volatile long*)&g_fs_stat_gen);
#else
    (*((volatile uint32_t*)&g_fs_stat_gen))++;
#endif
}

/* Translate a guest path to a host path under ppu_vfs_root (no fallback
 * probe; callers apply ps3_vfs_ps3game_fallback only on a miss or when they
 * are about to create a file). Callers that already hold the cached env pass
 * it directly to avoid a second acquire load per path translation. */
/* h_valid says the caller already hashed this exact (guest, glen) path (the
 * stat cache does), so a stat-cache miss does not hash the path twice. */
static FS_NOINLINE void host_path_base_env_slow_(char* out, size_t cap,
                                                 const char* guest, size_t glen,
                                                 const FsEnvCfg* env, uint64_t h,
                                                 int cacheable)
{
    const char* root = ppu_vfs_root;
    size_t rlen = strlen(root);
    cacheable = cacheable && rlen < sizeof(s_tls_path_cache[0].root_path);
    FsPathCacheEntry* ce = cacheable
        ? &s_tls_path_cache[h & (FS_PATH_CACHE_SLOTS - 1)] : nullptr;

    const char* rel = guest;
    size_t rel_len = glen;
    int mapped = 0;
    size_t hlen = 0;
    /* /dev_hdd0 overlays the installed game-update dir (a disc title patched to
     * e.g. v1.30 runs the update's EBOOT and reads its patchN.farc from
     * /dev_hdd0/game/<title>/), mirroring the PS3/RPCS3 layout: base data on
     * /dev_bdvd (disc), update data on /dev_hdd0. Set PS3_HDD0_ROOT to the host
     * dir that /dev_hdd0 maps into (the one containing game/<title>/).
     *
     * /dev_flash is FIRMWARE, not game data -- serve it from its own tree
     * ($PS3_DEV_FLASH, else RPCS3's). Both overrides and the mount-prefix
     * match are folded into one table pass. */
    if (guest[0] == '/') {
        static const struct { const char* p; uint8_t n; uint8_t kind; } mounts[] = {
            { "/dev_hdd0/",   10, 1 }, { "/dev_bdvd/",   10, 0 },
            { "/dev_flash/",  11, 2 }, { "/app_home/",   10, 0 },
            { "/dev_hdd1/",   10, 0 }, { "/host_root/",  11, 0 },
            { "/dev_usb000/", 12, 0 }, { "/dev_usb/",     9, 0 }
        };
        const unsigned char c1 = (unsigned char)guest[1];
        if (c1 == 'd' || c1 == 'a' || c1 == 'h') {
            for (size_t i = 0; i < sizeof(mounts)/sizeof(mounts[0]); i++) {
                const size_t n = mounts[i].n;
                if ((unsigned char)mounts[i].p[1] != c1) continue;
                if (glen < n - 1 || memcmp(guest, mounts[i].p, n - 1) != 0) continue;
                const char term = (glen > n - 1) ? guest[n - 1] : '\0';
                if (term == '/') {
                    if (mounts[i].kind == 1 && env->hdd0_root) {
                        hlen = fs_join_norm_len_(out, cap, env->hdd0_root,
                                                 env->hdd0_root_len,
                                                 guest + n, glen - n);
                        mapped = 1;
                        break;
                    }
                    if (mounts[i].kind == 2) {
                        hlen = fs_join_norm_len_(out, cap, env->dev_flash_root,
                                                 env->dev_flash_root_len,
                                                 guest + n, glen - n);
                        mapped = 1;
                        break;
                    }
                    rel = guest + n; rel_len = glen - n; break;
                }
                if (term == '\0') {
                    rel = guest + n - 1; rel_len = glen - (n - 1); break;
                }
            }
        }
        if (!mapped && rel == guest) {   /* strip leading '/' */
            rel = guest + 1;
            rel_len = glen ? glen - 1 : 0;
        }
    }
    if (!mapped)
        hlen = fs_join_norm_len_(out, cap, root, rlen, rel, rel_len);

    if (cacheable) {
        if (hlen < sizeof(ce->host_path)) {
            ce->root_len = (uint16_t)rlen;
            ce->hdd0_root = env->hdd0_root;
            ce->dev_flash_root = env->dev_flash_root;
            ce->hash = h;
            ce->guest_len = (uint16_t)glen;
            ce->host_len = (uint16_t)hlen;
            ce->valid = 1;
            memcpy(ce->root_path, root, rlen + 1);
            memcpy(ce->guest_path, guest, glen + 1);
            memcpy(ce->host_path, out, hlen + 1);
        }
    }
}

static inline void host_path_base_env_h(char* out, size_t cap, const char* guest,
                                        size_t glen, const FsEnvCfg* env,
                                        uint64_t h, int h_valid)
{
    if (glen < sizeof(s_tls_path_cache[0].guest_path)) {
        if (!h_valid) h = fs_hash_path(guest, glen);
        const FsPathCacheEntry* ce =
            &s_tls_path_cache[h & (FS_PATH_CACHE_SLOTS - 1)];
        if (FS_LIKELY(ce->valid && ce->hash == h &&
            ce->guest_len == (uint16_t)glen &&
            ce->hdd0_root == env->hdd0_root &&
            ce->dev_flash_root == env->dev_flash_root &&
            (size_t)ce->host_len + 1 <= cap &&
            fs_memeq_(ce->guest_path, guest, glen + 1))) {
            const char* root = ppu_vfs_root;
            if (FS_LIKELY(ce->root_len < sizeof(ce->root_path) &&
                          strcmp(ce->root_path, root) == 0)) {
                fs_path_copy_(out, ce->host_path, (size_t)ce->host_len + 1);
                return;
            }
        }
        host_path_base_env_slow_(out, cap, guest, glen, env, h, 1);
        return;
    }
    host_path_base_env_slow_(out, cap, guest, glen, env, h, 0);
}

static inline void host_path_base_env(char* out, size_t cap, const char* guest,
                                      size_t glen, const FsEnvCfg* env)
{
    host_path_base_env_h(out, cap, guest, glen, env, 0, 0);
}

/* Eager translation (kept for create/rename paths where a fallback target
 * must be chosen before the host operation). */
static inline void host_path_env(char* out, size_t cap, const char* guest,
                                 size_t glen, const FsEnvCfg* env)
{
    host_path_base_env(out, cap, guest, glen, env);
    if (fs_path_needs_fallback(out))
        ps3_vfs_ps3game_fallback(out, cap);
}

/* ---- fd / dir handle tables ---- */
#define FS_MAX 256
#define FD_FLAG_RDONLY   0x01
#define FD_FLAG_USM      0x02
#define FD_FLAG_CUT      0x04
#define FD_FLAG_INTRO    0x08
#define FD_FLAG_POSVALID 0x10
#define FD_FLAG_DIRTY    0x20
#define FD_FLAG_SIZEVALID 0x40
/* One cache line per descriptor keeps the FILE/DIR pointers, offset, cached
 * read-only size and flags together and prevents false sharing between
 * concurrent I/O threads. */
struct alignas(64) FsFdSlot {
    FILE*    f;
    DIR*     d;
    int64_t  pos;        /* logical offset, tracked for read-only fds */
    uint64_t cached_size;/* fstat size for read-only fds when SIZEVALID */
    uint32_t size_gen;   /* stat generation cached_size was observed at */
    uint8_t  flags;
};
static FsFdSlot g_fds[FS_MAX];
/* Story-cutscene movies currently open (inFamous: movies/cutscene/<name>.bik other than the startup splash/logo
 * videos). The file stays open for exactly as long as the movie plays; rsx_ui_overlay.c hides the pause
 * watermark while this is non-zero, so it shows in menus and startup videos but not in cutscenes. */
extern "C" { volatile int g_fs_cutscene_open = 0;
              volatile int g_fs_intro_fmv_open = 0; }
/* 0 = none, 1 = story cutscene, 2 = intro/splash FMV. Single scan of the path;
 * keeps the two counters' classification exactly complementary. */
static int fs_classify_movie(const char* gpath)
{
    const char* d = strstr(gpath, "/movies/cutscene/");
    if (!d) return 0;
    const char* name = d + 17;
    if (!strstr(name, ".bik")) return 0;
    if (strncmp(name, "splash_", 7) == 0 || strncmp(name, "infamous_logo", 13) == 0)
        return 2;
    return 1;
}
static char    g_fd_path[FS_MAX][192];   /* guest path per fd (diagnostics) */
static char    g_dir_path[FS_MAX][1024]; /* host path per open dir (for readdir stat) */
static uint16_t g_dir_len[FS_MAX];       /* strlen(g_dir_path[fd]) */
static int     g_fd_hint = 3;

static inline FsFdSlot* fs_file_slot(int fd)
{
    if (FS_UNLIKELY((unsigned)fd >= (unsigned)FS_MAX)) return nullptr;
    return FS_LIKELY(g_fds[fd].f != nullptr) ? &g_fds[fd] : nullptr;
}
static inline FsFdSlot* fs_dir_slot(int fd)
{
    if (FS_UNLIKELY((unsigned)fd >= (unsigned)FS_MAX)) return nullptr;
    return FS_LIKELY(g_fds[fd].d != nullptr) ? &g_fds[fd] : nullptr;
}

static int fd_alloc_file(FILE* f)
{
    int start = g_fd_hint;
    if (start < 3 || start >= FS_MAX) start = 3;
    for (int i = start; i < FS_MAX; i++) {
        if (!g_fds[i].f && !g_fds[i].d) {
            g_fds[i].f = f;
            g_fd_hint = (i + 1 < FS_MAX) ? i + 1 : 3;
            return i;
        }
    }
    for (int i = 3; i < start; i++) {
        if (!g_fds[i].f && !g_fds[i].d) {
            g_fds[i].f = f;
            g_fd_hint = (i + 1 < FS_MAX) ? i + 1 : 3;
            return i;
        }
    }
    return -1;
}
static int fd_alloc_dir(DIR* d)
{
    int start = g_fd_hint;
    if (start < 3 || start >= FS_MAX) start = 3;
    for (int i = start; i < FS_MAX; i++) {
        if (!g_fds[i].f && !g_fds[i].d) {
            g_fds[i].d = d;
            g_fd_hint = (i + 1 < FS_MAX) ? i + 1 : 3;
            return i;
        }
    }
    for (int i = 3; i < start; i++) {
        if (!g_fds[i].f && !g_fds[i].d) {
            g_fds[i].d = d;
            g_fd_hint = (i + 1 < FS_MAX) ? i + 1 : 3;
            return i;
        }
    }
    return -1;
}

/* ---- handlers ---- */
/* Per-thread open scratch: the open handler never nests into itself, so its
 * 2 KB path buffers and stat/magic probes can live in TLS instead of forcing
 * a 2.3 KB stack frame and stack canary on every open. */
struct FsOpenScratch {
    char gpath[1024];
    char hpath[1100];
    unsigned char magic[4];
#ifdef _WIN32
    struct __stat64 st64;
#endif
    struct stat st;
};
static thread_local FsOpenScratch s_open_scratch;

static void cellFsOpen(ppu_context* ctx)
{
    char* const gpath = s_open_scratch.gpath;
    char* const hpath = s_open_scratch.hpath;
    size_t glen = guest_strcpy(gpath, (uint32_t)ctx->gpr[3], sizeof s_open_scratch.gpath);
    const uint32_t open_flags = (uint32_t)ctx->gpr[4];
    const FsEnvCfg* env = fs_env();
    const uint32_t diag = env->diag;

    /* fopen() mode strings can't express the PS3/POSIX open semantics (e.g.
     * O_WRONLY without create+truncate, or O_CREAT without O_TRUNC), so build
     * real open() flags from the access mode (low 2 bits) + the modifiers, then
     * wrap the fd in a FILE* with fdopen() (which neither creates nor truncates
     * -- that was already decided by open()). */
    const int open_acc = open_flags & 0x3;
    int oflags = (open_acc == CELL_FS_O_RDWR)   ? O_RDWR
               : (open_acc == CELL_FS_O_WRONLY) ? O_WRONLY : O_RDONLY;
    if (open_flags & CELL_FS_O_CREAT)  oflags |= O_CREAT;
    if (open_flags & CELL_FS_O_TRUNC)  oflags |= O_TRUNC;
    if (open_flags & CELL_FS_O_APPEND) oflags |= O_APPEND;

    int hfd;
    uint64_t open_size = 0;
    uint32_t open_size_gen = 0;
    int have_open_size = 0;
    if (oflags == O_RDONLY) {
        /* Common read-only open: translate without an eager fallback stat;
         * only probe the fallback if the direct path fails. Then detect NPD
         * from the fd we just opened instead of edat_is_npd's extra
         * fopen/fread/fclose pair. */
        host_path_base_env(hpath, sizeof s_open_scratch.hpath, gpath, glen, env);
        hfd = open(hpath, oflags | O_BINARY, 0666);
        if (hfd < 0 && fs_path_needs_fallback(hpath)) {
            ps3_vfs_ps3game_fallback(hpath, sizeof s_open_scratch.hpath);
            hfd = open(hpath, oflags | O_BINARY, 0666);
        }
        if (hfd < 0) {
            if (errno == EISDIR) {
                ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EISDIR;
                return;
            }
#ifdef _WIN32
            {
                struct stat* const _dst = &s_open_scratch.st;
                if (stat(hpath, _dst) == 0 && (_dst->st_mode & S_IFMT) == S_IFDIR) {
                    ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EISDIR;
                    return;
                }
            }
#endif
            fs_open_fail_(gpath, hpath, ctx); return;
        }
        unsigned char* const magic = s_open_scratch.magic;
        int got = fs_read_magic4(hfd, magic);
        if (got == 4 && magic[0]=='N' && magic[1]=='P' && magic[2]=='D' && magic[3]==0) {
            close(hfd);
            fs_edat_resolve_path_(hpath, sizeof s_open_scratch.hpath);
            fs_stat_gen_bump_();
            hfd = open(hpath, oflags | O_BINARY, 0666);
            if (hfd < 0) {
                if (errno == EISDIR) {
                    ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EISDIR;
                    return;
                }
#ifdef _WIN32
                {
                    struct stat* const _dst = &s_open_scratch.st;
                    if (stat(hpath, _dst) == 0 && (_dst->st_mode & S_IFMT) == S_IFDIR) {
                        ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EISDIR;
                        return;
                    }
                }
#endif
                fs_open_fail_(gpath, hpath, ctx); return;
            }
        }
        /* A directory opens successfully with open(O_RDONLY) on POSIX (and
         * must be rejected with EISDIR); one fstat on the open fd answers it
         * without a second path lookup. Its size seeds the per-fd fstat cache
         * so the common open -> fstat -> read flow needs no second syscall. */
        const uint32_t fstat_gen = fs_stat_gen_load_();
#ifdef _WIN32
        {
            struct __stat64* const _dst = &s_open_scratch.st64;
            if (_fstat64(hfd, _dst) == 0) {
                if ((_dst->st_mode & S_IFMT) == S_IFDIR) {
                    close(hfd);
                    ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EISDIR;
                    return;
                }
                if (fs_stat_gen_load_() == fstat_gen) {
                    open_size = (uint64_t)_dst->st_size;
                    open_size_gen = fstat_gen;
                    have_open_size = 1;
                }
            }
        }
#else
        {
            struct stat* const _dst = &s_open_scratch.st;
            if (fstat(hfd, _dst) == 0) {
                if ((_dst->st_mode & S_IFMT) == S_IFDIR) {
                    close(hfd);
                    ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EISDIR;
                    return;
                }
                if (fs_stat_gen_load_() == fstat_gen) {
                    open_size = (uint64_t)_dst->st_size;
                    open_size_gen = fstat_gen;
                    have_open_size = 1;
                }
            }
        }
#endif
    } else {
        /* Mutating/create paths keep the eager fallback so CREAT cannot create a
         * shadow file when the PS3_GAME/USRDIR alternate already exists. */
        host_path_env(hpath, sizeof s_open_scratch.hpath, gpath, glen, env);
        fs_edat_resolve_path_(hpath, sizeof s_open_scratch.hpath);
        /* A bare device root ("/dev_bdvd") resolves to a DIRECTORY, and open() on a
         * directory fails on Windows. Real cellFsOpen answers EISDIR there, and a
         * title reads that as "the medium is mounted" -- YDKJ probes the disc this
         * way before loading its Scaleform UI and FMOD banks, so the ENOENT it got
         * instead read as "no disc" and it drew nothing but a clear colour.
         * S_IFMT/S_IFDIR rather than S_ISDIR: MSVC's CRT does not define the macro.
         * On POSIX, avoid a second path lookup by checking errno/fstat on the open fd. */
#ifdef _WIN32
        {
            struct stat* const _dst = &s_open_scratch.st;
            if (stat(hpath, _dst) == 0 && (_dst->st_mode & S_IFMT) == S_IFDIR) {
                ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EISDIR;
                return;
            }
        }
        hfd = open(hpath, oflags | O_BINARY, 0666);
        if (hfd < 0) {
            fs_open_fail_(gpath, hpath, ctx); return;
        }
#else
        hfd = open(hpath, oflags | O_BINARY, 0666);
        if (hfd < 0) {
            if (errno == EISDIR) {
                ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EISDIR;
                return;
            }
            fs_open_fail_(gpath, hpath, ctx); return;
        }
        {
            struct stat* const _dst = &s_open_scratch.st;
            if (fstat(hfd, _dst) == 0 && (_dst->st_mode & S_IFMT) == S_IFDIR) {
                close(hfd);
                ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EISDIR;
                return;
            }
        }
#endif
    }
    /* Reload the guest arguments from the handler context instead of keeping
     * them live across the host open/pread/fstat calls; ctx itself survives in
     * a callee-saved register, and none of those calls touch ctx->gpr. */
    const uint32_t flags = (uint32_t)ctx->gpr[4];
    const int acc = flags & 0x3;
    const char* fmode = (acc == CELL_FS_O_RDWR)
                        ? ((flags & CELL_FS_O_APPEND) ? "ab+" : "rb+")
                        : (acc == CELL_FS_O_WRONLY)
                          ? ((flags & CELL_FS_O_APPEND) ? "ab" : "wb")
                          : "rb";
    FILE* f = fdopen(hfd, fmode);
    if (!f) {
        close(hfd);
        ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EIO; return;
    }
    int fd = fd_alloc_file(f);
    if (fd < 0) { fclose(f); ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EIO; return; }
    const uint32_t fd_ptr = (uint32_t)ctx->gpr[5];
    if (fd_ptr) vm_write32(fd_ptr, (uint32_t)fd);
    uint8_t fflags = 0;
    if (acc == CELL_FS_O_RDONLY) fflags |= (uint8_t)(FD_FLAG_RDONLY | FD_FLAG_POSVALID);
    if ((diag & FS_DIAG_READS_ANY) && strstr(gpath, ".usm") != nullptr)
        fflags |= FD_FLAG_USM;
    int movie = fs_classify_movie(gpath);
    if (movie == 1) { fflags |= FD_FLAG_CUT; g_fs_cutscene_open = g_fs_cutscene_open + 1; }
    else if (movie == 2) { fflags |= FD_FLAG_INTRO; g_fs_intro_fmv_open = g_fs_intro_fmv_open + 1; }
    if (have_open_size) {
        fflags |= FD_FLAG_SIZEVALID;
        g_fds[fd].cached_size = open_size;
        g_fds[fd].size_gen = open_size_gen;
    }
    g_fds[fd].flags = fflags;
    g_fds[fd].pos = 0;
    /* Only diagnostics that print the path need the per-fd guest path copy. */
    if (FS_UNLIKELY((diag & FS_DIAG_NEEDS_FDPATH) != 0))
        fs_copy_trunc_(g_fd_path[fd], sizeof g_fd_path[fd], gpath);
    if (FS_UNLIKELY((diag & (FS_DIAG_CALLER | FS_DIAG_LOG | FS_DIAG_LOG_BT)) != 0))
        fs_open_log_(env, gpath, fd, diag);
    if (acc != CELL_FS_O_RDONLY ||
        (flags & (CELL_FS_O_CREAT | CELL_FS_O_TRUNC | CELL_FS_O_APPEND)) != 0)
        fs_stat_gen_bump_();
    ctx->gpr[3] = CELL_OK;
}

/* cellFsSdataOpen(path, flags, fd*, arg*, size): opens a PS3 SDATA/EDAT
 * encrypted-data file and returns an fd whose reads yield the DECRYPTED
 * plaintext. LBP 1.30 stores its SPU job code modules inside patch.sdat (an
 * FSHb container, zlib-compressed C0DEC0DE modules) and opens it via this call;
 * leaving it faked (default CELL_OK, no handle) meant the container was never
 * read -> zero job modules loaded -> every SPU physics job dispatched into an
 * empty code buffer -> the loading freeze.
 *
 * Our run env's PS3_HDD0_ROOT (RPCS3 dev_hdd0) already holds patch.sdat in
 * DECRYPTED form (magic "FSHb", not "NPD"), so we just open it read-only --
 * no EDAT decryption needed. (A title supplying a still-encrypted NPD .sdat
 * would need the SDATA block cipher; not required here.) The license `arg`
 * (gpr[6]) and its size (gpr[7]) are ignored. */
static void cellFsSdataOpen(ppu_context* ctx)
{
    char* const gpath = s_open_scratch.gpath;
    char* const hpath = s_open_scratch.hpath;
    unsigned char* const magic = s_open_scratch.magic;
    size_t glen = guest_strcpy(gpath, (uint32_t)ctx->gpr[3], sizeof s_open_scratch.gpath);
    uint32_t fd_ptr = (uint32_t)ctx->gpr[5];
    const FsEnvCfg* env = fs_env();
    const uint32_t diag = env->diag;
    host_path_base_env(hpath, sizeof s_open_scratch.hpath, gpath, glen, env);

    int hfd = open(hpath, O_RDONLY | O_BINARY, 0666);
    if (hfd < 0 && fs_path_needs_fallback(hpath)) {
        ps3_vfs_ps3game_fallback(hpath, sizeof s_open_scratch.hpath);
        hfd = open(hpath, O_RDONLY | O_BINARY, 0666);
    }
    if (hfd < 0) {
        fprintf(stderr, "[fs] SdataOpen FAIL '%s' -> '%s'\n", gpath, hpath);
        ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_ENOENT; return;
    }
    /* Same NPDRM step cellFsOpen does: an encrypted container is decrypted once
     * into a cache file and that is opened in its place. Probe the magic on the
     * fd we already opened; only NPD files pay for edat_resolve and a reopen. */
    magic[0] = magic[1] = magic[2] = magic[3] = 0;
    int got = fs_read_magic4(hfd, magic);
    if (got == 4 && magic[0]=='N' && magic[1]=='P' && magic[2]=='D' && magic[3]==0) {
        close(hfd);
        fs_edat_resolve_path_(hpath, sizeof s_open_scratch.hpath);
        fs_stat_gen_bump_();
        hfd = open(hpath, O_RDONLY | O_BINARY, 0666);
        if (hfd < 0) {
            fprintf(stderr, "[fs] SdataOpen FAIL '%s' -> '%s'\n", gpath, hpath);
            ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_ENOENT; return;
        }
        got = fs_read_magic4(hfd, magic);
    }
    FILE* f = fdopen(hfd, "rb");
    if (!f) { close(hfd); ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EIO; return; }
    /* If the file IS still NPD-encrypted, we can't serve it plaintext here --
     * warn loudly rather than hand back ciphertext the title will choke on.
     * Use portable fread/fseek (POSIX read()/ssize_t aren't available under the
     * exe's compiler). */
    if (got == 4 && magic[0]=='N' && magic[1]=='P' && magic[2]=='D') {
        /* NPD-encrypted SDATA: decrypt it in full and serve the plaintext from
         * an anonymous tmpfile so the title's reads see the real container. */
        fseek(f, 0, SEEK_END); long enc_sz = ftell(f); fseek(f, 0, SEEK_SET);
        uint8_t* enc = (enc_sz > 0) ? (uint8_t*)malloc((size_t)enc_sz) : nullptr;
        size_t rd = enc ? fread(enc, 1, (size_t)enc_sz, f) : 0;
        fclose(f);
        size_t dec_sz = 0;
        uint8_t* dec = (enc && rd == (size_t)enc_sz) ? sdata_decrypt(enc, rd, &dec_sz) : nullptr;
        free(enc);
        if (!dec) {
            fprintf(stderr, "[fs] SdataOpen '%s' NPD decrypt FAILED (unsupported "
                    "EDAT/needs license); returning success without a handle\n", gpath);
            ctx->gpr[3] = CELL_OK; return;   /* don't feed the title ciphertext */
        }
        char dmagic[4] = {0};
        if (dec_sz >= 4) memcpy(dmagic, dec, 4);
        FILE* tf = tmpfile();
        if (!tf || fwrite(dec, 1, dec_sz, tf) != dec_sz) {
            if (tf) fclose(tf);
            free(dec);
            ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EIO; return;
        }
        free(dec);
        rewind(tf);
        int fd = fd_alloc_file(tf);
        if (fd < 0) { fclose(tf); ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EIO; return; }
        g_fds[fd].flags = (uint8_t)(FD_FLAG_RDONLY | FD_FLAG_POSVALID);
        g_fds[fd].pos = 0;
        if (fd_ptr) vm_write32(fd_ptr, (uint32_t)fd);
        if (FS_UNLIKELY(diag & FS_DIAG_LOG))
            fprintf(stderr, "[fs] SdataOpen '%s' -> fd %d (NPD decrypted, 0x%zX bytes, magic '%c%c%c%c')\n",
                    gpath, fd, dec_sz,
                    dmagic[0]?dmagic[0]:'?', dmagic[1]?dmagic[1]:'?',
                    dmagic[2]?dmagic[2]:'?', dmagic[3]?dmagic[3]:'?');
        ctx->gpr[3] = CELL_OK;
        return;
    }
    /* fs_read_magic4 leaves the fd offset at 0, so no rewind is needed. */
    int fd = fd_alloc_file(f);
    if (fd < 0) { fclose(f); ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EIO; return; }
    g_fds[fd].flags = (uint8_t)(FD_FLAG_RDONLY | FD_FLAG_POSVALID);
    g_fds[fd].pos = 0;
    if (fd_ptr) vm_write32(fd_ptr, (uint32_t)fd);
    if (FS_UNLIKELY(diag & FS_DIAG_LOG))
        fprintf(stderr, "[fs] SdataOpen '%s' -> fd %d (magic %c%c%c%c)\n", gpath, fd,
                magic[0]?magic[0]:'?', magic[1]?magic[1]:'?', magic[2]?magic[2]:'?', magic[3]?magic[3]:'?');
    ctx->gpr[3] = CELL_OK;
}

static FS_NOINLINE void fs_close_diag_caller_(int fd)
{
    char w[64] = "?";
    ppu_guest_caller(w, sizeof w);
    fprintf(stderr, "[fs] close fd=%d  (by %s)\n", fd, w);
}

static FS_NOINLINE void fs_close_usm_diag_(int fd)
{
    fprintf(stderr, "[USMRD] CLOSE usm fd=%d\n", fd);
}

static void cellFsClose(ppu_context* ctx)
{
    int fd = (int)(uint32_t)ctx->gpr[3];
    const FsEnvCfg* env = fs_env();
    const uint32_t diag = env->diag;
    if (FS_UNLIKELY(diag & FS_DIAG_CALLER)) fs_close_diag_caller_(fd);
    FsFdSlot* slot = fs_file_slot(fd);
    if (slot) {
        const uint8_t fflags = slot->flags;
        if (FS_UNLIKELY((diag & FS_DIAG_READS_ANY) && (fflags & FD_FLAG_USM)))
            fs_close_usm_diag_(fd);
        fclose(slot->f); slot->f = nullptr; slot->flags = 0;
        if (fflags & FD_FLAG_DIRTY) fs_stat_gen_bump_();
        if (fflags & FD_FLAG_CUT)   { if (g_fs_cutscene_open > 0) g_fs_cutscene_open = g_fs_cutscene_open - 1; }
        if (fflags & FD_FLAG_INTRO) { if (g_fs_intro_fmv_open > 0) g_fs_intro_fmv_open = g_fs_intro_fmv_open - 1; }
        if (fd < g_fd_hint) g_fd_hint = fd;
    }
    ctx->gpr[3] = CELL_OK;
}

/* Pre-fault a guest range so the kernel can write into it.
 *
 * The flat VM is MEM_RESERVEd and each page is committed on FIRST ACCESS by a
 * vectored exception handler. That covers CPU access from lifted code, but
 * fread/fwrite move data through the kernel, and a kernel write to a reserved
 * page does not raise a user-mode exception -- the I/O just fails, returning 0
 * with ferror set. Twisted Metal hit this on every read whose destination the
 * guest had not touched yet: read 1 of a file succeeded, read 2 into a fresh
 * page came back n=0 eof=0 err=1, and the title logged its own
 * "Short read ... Possible reasons include disc eject" and gave up.
 *
 * Touch each page read-then-write so the fault happens here, in user mode,
 * where the handler can commit it. Read-then-write rather than a plain store so
 * nothing already in the buffer is disturbed. */
static inline void fs_prefault(uint32_t buf, uint64_t len)
{
#ifdef _WIN32
    if (!vm_base || !len) return;
    volatile uint8_t* p = (volatile uint8_t*)(vm_base + buf);
    /* The VM's demand-commit handler commits a whole 64 KB chunk per fault,
     * so one read-modify-write per 64 KB chunk is enough to bring every page
     * the kernel will touch into the working set. */
    p[0] = p[0];
    uint64_t off = 0x10000u - ((uint64_t)buf & 0xFFFFu);
    for (; off < len; off += 0x10000u) p[off] = p[off];
#else
    /* POSIX maps the whole guest arena read/write (MAP_NORESERVE); the kernel
     * faults fresh pages in itself during fread/fwrite. */
    (void)buf; (void)len;
#endif
}

/* All cold read diagnostics live out of line behind one diag bitmask check.
 * Fetching env here (instead of passing it from cellFsRead) keeps that pointer
 * out of the hot read path's live set across fread(). */
static FS_NOINLINE size_t fs_read_diag_slow_(int fd, uint64_t raw_nbytes,
                                              uint64_t nbytes, uint32_t buf, size_t n,
                                              long fpos_before, uint8_t fflags, ppu_context* ctx)
{
    const FsEnvCfg* env = fs_env();
    const uint32_t diag = env->diag;
    /* v114 FS_READ_DELAY_MS=<ms> (default 0 = off): CAUSAL TEST, not a fix. */
    if ((diag & FS_DIAG_READ_DELAY) && nbytes == 65536)
        std::this_thread::sleep_for(std::chrono::milliseconds(env->read_delay_ms));
    /* PS3_FSLOG_EOF=<fd>,<bytes>: report end-of-file past <bytes> on one descriptor. */
    if ((diag & FS_DIAG_EOF) && fd == env->eof_fd && env->eof_lim > 0 && fpos_before >= env->eof_lim) {
        static int once = 0;
        if (!once++) fprintf(stderr, "[fs] PS3_FSLOG_EOF: fd=%d truncated at %ld bytes\n", fd, env->eof_lim);
        n = 0;
    }
    if ((diag & FS_DIAG_READS_ANY) && (fflags & FD_FLAG_USM))
        fprintf(stderr, "[USMRD] READ usm fd=%d nbytes=%llu -> %zu magic=%02X%02X%02X%02X pos=%ld lr=0x%08X\n",
                fd, (unsigned long long)nbytes, n, vm_base[buf], vm_base[buf+1], vm_base[buf+2], vm_base[buf+3],
                fpos_before, (uint32_t)ctx->lr);
    if ((diag & FS_DIAG_READS_FD) && env->log_reads_fd >= 0 && fd == env->log_reads_fd)
        fprintf(stderr, "[fsread] fd=%d want=%llu got=%zu pos=%ld\n",
                fd, (unsigned long long)nbytes, n, fpos_before);
    if (diag & FS_DIAG_LOG) {
        static int _fd=0;
        if((_fd < 20 && _fd++ < 20)) fprintf(stderr,"[FSDBG] fd=%d raw_nbytes=0x%llX clamped=0x%llX buf=0x%08X fpos_before=%ld n=%zu eof=%d err=%d\n", fd,(unsigned long long)raw_nbytes,(unsigned long long)nbytes,buf,fpos_before,n,feof(g_fds[fd].f),ferror(g_fds[fd].f));
    }
#ifdef _WIN32
    if ((diag & FS_DIAG_LOG) && buf==0 && raw_nbytes>0x10000) { static int _b=0; if((_b < 2 && _b++ < 2)){ void* fr[30]; unsigned short nn=RtlCaptureStackBackTrace(0,30,fr,0); uintptr_t mb=(uintptr_t)GetModuleHandleA(0); fprintf(stderr,"[FSBT] null-buf read caller rvas:"); for(unsigned short i=0;i<nn&&i<16;i++) fprintf(stderr," %llX",(unsigned long long)((uintptr_t)fr[i]-mb)); fprintf(stderr,"\n"); } }
#endif
    /* Per-fd totals, not just the first 50 lines. */
    { static uint64_t tot=0; static int _n=0;
      static uint64_t per_fd[64]; static uint32_t cnt_fd[64];
      tot+=n;
      if (fd>=0 && fd<64) { per_fd[fd]+=n; cnt_fd[fd]++; }
      int first_for_fd = (fd>=0 && fd<64 && cnt_fd[fd]==1);
      if((_n < 50 && _n++ < 50) || first_for_fd || (diag & FS_DIAG_READ_ALL))
        fprintf(stderr,"[fs] read fd=%d nbytes=%llu -> %zu (magic=%02X%02X%02X%02X, total=%llu)%s\n",
                fd,(unsigned long long)nbytes,n,vm_base[buf],vm_base[buf+1],vm_base[buf+2],vm_base[buf+3],
                (unsigned long long)tot, first_for_fd?"  <= FIRST READ ON THIS FD":"");
      if ((diag & FS_DIAG_READ_PATH) && fd>=0 && fd<64 && g_fd_path[fd][0])
          fprintf(stderr, "        from %s\n", g_fd_path[fd]);
      if ((_n % 2000)==0) { fprintf(stderr,"[fs] read summary after %d reads:",_n);
          for (int i=0;i<64;i++) if (cnt_fd[i]) fprintf(stderr," fd%d=%ux/%lluB",i,cnt_fd[i],(unsigned long long)per_fd[i]);
          fprintf(stderr,"\n"); } }
    if ((diag & FS_DIAG_LOG_TOC) && nbytes >= 50000) {  /* data.toc read -> who parses it? */
        fprintf(stderr, "[TOC] data.toc read into buf=0x%08X n=%zu; lr=0x%08llX; guest-stack RAs:\n", buf, n, (unsigned long long)ctx->lr);
        uint32_t sp = (uint32_t)ctx->gpr[1];
        for (uint32_t i = 0; i < 128 && sp + i*4 + 4 <= ppu_vm_size; i++) {
            uint32_t a = sp + i*4; uint32_t w; memcpy(&w, vm_base + a, 4); w = ps3_bswap32(w);
            if (w >= 0x10000u && w < 0x600000u) fprintf(stderr, "[TOC]   ra 0x%08X (@sp+0x%X)\n", w, i*4);
        }
    }
    return n;
}

static void cellFsRead(ppu_context* ctx)
{
    int fd          = (int)(uint32_t)ctx->gpr[3];
    uint32_t buf    = (uint32_t)ctx->gpr[4];
    uint64_t nbytes = ctx->gpr[5];
    FsFdSlot* slot = fs_file_slot(fd);
    if (!slot) { ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EIO; return; }
    FILE* f = slot->f;
    const uint32_t diag = fs_env()->diag;
    const uint8_t fflags = slot->flags;
    long fpos_before = 0;
    if (FS_UNLIKELY(diag != 0 && ((diag & FS_DIAG_FPOS) ||
                                  ((diag & FS_DIAG_READS_ANY) && (fflags & FD_FLAG_USM)))))
        fpos_before = ftell(f);
    if (FS_UNLIKELY(ppu_vm_size != 0)) {
        uint64_t avail = ((uint64_t)buf < ppu_vm_size) ? (uint64_t)(ppu_vm_size - buf) : 0;
        if (nbytes > avail) nbytes = avail;
    }
    fs_prefault(buf, nbytes);
    const unsigned long long _hz0 = hz_tsc();   /* v225A */
    size_t n = fread(vm_base + buf, 1, (size_t)nbytes, f);   /* raw bytes, no swap */
    { const long long _hzd = (long long)(hz_tsc() - _hz0); hz_add(HZ_FS_TSC, _hzd); hz_add(HZ_FS_N, 1); hz_add(HZ_FS_BYTES, (long long)n);
      if (ps3_hz_is_main()) { hz_add(HZ_FS_MAIN_TSC, _hzd); hz_add(HZ_FS_MAIN_N, 1); } }
    if (fflags & FD_FLAG_RDONLY) slot->pos += (int64_t)n;
    if (FS_UNLIKELY(diag != 0))
        n = fs_read_diag_slow_((int)(uint32_t)ctx->gpr[3], ctx->gpr[5], nbytes,
                               (uint32_t)ctx->gpr[4], n, fpos_before, fflags, ctx);
    const uint32_t nread_ptr = (uint32_t)ctx->gpr[6];
    if (nread_ptr) vm_write64(nread_ptr, n);
    ctx->gpr[3] = CELL_OK;
}

/* DIAGNOSTIC (PS3_FSLOG_BT=1): dump the guest back-chain when the game logs the
 * render-config failure, to locate setScreenRenderTargetInternal & the config obj. */
static FS_NOINLINE void fs_write_cfgbt_diag_(ppu_context* ctx, uint32_t buf, uint64_t nbytes)
{
    if (!buf || nbytes == 0 || nbytes >= 4096 || !vm_base) return;
    char tmp[256]; uint32_t nn = (uint32_t)(nbytes < 255 ? nbytes : 255);
    memcpy(tmp, vm_base + buf, nn); tmp[nn] = 0;
    if (strstr(tmp,"config") || strstr(tmp,"Config") || strstr(tmp,"Mystery") ||
        strstr(tmp,"downsample") || strstr(tmp,"RenderTarget")) {
        uint32_t sp = (uint32_t)ctx->gpr[1];
        fprintf(stderr, "[cfgbt] write \"%.60s\" lr=0x%08X sp=0x%08X\n", tmp, (uint32_t)ctx->lr, sp);
        for (int i = 0; i < 24 && sp && sp < 0x10000000u; i++) {
            uint32_t nsp; memcpy(&nsp, vm_base + sp, 4);
            nsp = ps3_bswap32(nsp);
            if (nsp <= sp || nsp >= 0x10000000u) break;
            uint32_t lr; memcpy(&lr, vm_base + nsp + 0x10, 4);
            lr = ps3_bswap32(lr);
            fprintf(stderr, "[cfgbt]   #%d lr=0x%08X\n", i, lr);
            sp = nsp;
        }
        fflush(stderr);
    }
}

static void cellFsWrite(ppu_context* ctx)
{
    int fd          = (int)(uint32_t)ctx->gpr[3];
    uint32_t buf    = (uint32_t)ctx->gpr[4];
    uint64_t nbytes = ctx->gpr[5];
    FsFdSlot* slot = fs_file_slot(fd);
    if (!slot) { ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EIO; return; }
    fs_prefault(buf, nbytes);   /* kernel READS the buffer; same reserved-page trap */
    size_t n = fwrite(vm_base + buf, 1, (size_t)nbytes, slot->f);
    if (n) {
        slot->flags |= FD_FLAG_DIRTY;
        fs_stat_gen_bump_();
    }
    if (FS_UNLIKELY(fs_env()->diag & FS_DIAG_LOG_BT))
        fs_write_cfgbt_diag_(ctx, (uint32_t)ctx->gpr[4], ctx->gpr[5]);
    const uint32_t nwr_ptr = (uint32_t)ctx->gpr[6];
    if (nwr_ptr) vm_write64(nwr_ptr, n);
    ctx->gpr[3] = CELL_OK;
}

/* cellFsFGetBlockSize(int fd, u64* sector_size, u64* block_size)
 * cellFsGetBlockSize(const char* path, u64* sector_size, u64* block_size)
 *
 * Titles ask the filesystem what granularity it wants and then size and ALIGN
 * their reads to the answer. Left unregistered, the call fell through to the
 * unresolved-NID path: the out-params were never written, so the title read
 * whatever was already in them.
 *
 * The Orange Box's chooser does exactly this. With no answer it re-seeks to
 * offset 0 and re-reads the same 64 KB of APP_CHOOSER.GRP forever -- 241,997
 * reads and 15.86 GB of I/O against a 4 MB file in one run -- because the
 * offset arithmetic it derives from the block size collapses to zero.
 *
 * Both out-params are u64 and big-endian, so they go through vm_write64.
 * PS3_FS_BLOCK_SIZE overrides the value for a title that wants a different
 * granularity. */
static void fs_report_block_size(ppu_context* ctx, uint32_t sec_ptr, uint32_t blk_ptr)
{
    uint64_t bs = fs_env()->block_size;
    if (sec_ptr) vm_write64(sec_ptr, bs);
    if (blk_ptr) vm_write64(blk_ptr, bs);
    ctx->gpr[3] = CELL_OK;
}

static void cellFsFGetBlockSize(ppu_context* ctx)
{
    int fd = (int)(uint32_t)ctx->gpr[3];
    if (!fs_file_slot(fd)) {
        ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EIO;
        return;
    }
    fs_report_block_size(ctx, (uint32_t)ctx->gpr[4], (uint32_t)ctx->gpr[5]);
}

static void cellFsGetBlockSize(ppu_context* ctx)
{
    /* Path variant: the answer does not depend on the file, only the device,
     * and every mount we serve is backed by the same host filesystem. */
    fs_report_block_size(ctx, (uint32_t)ctx->gpr[4], (uint32_t)ctx->gpr[5]);
}

static FS_NOINLINE void fs_lseek_diag_caller_(int fd, int64_t off, uint32_t wh)
{
    char w[64] = "?";
    ppu_guest_caller(w, sizeof w);
    fprintf(stderr, "[fs] lseek fd=%d off=%lld whence=%u  (by %s)\n",
            fd, (long long)off, wh, w);
}

#ifdef _WIN32
static inline int fs_fseek64(FILE* f, int64_t off, int wh) { return _fseeki64(f, off, wh); }
static inline int64_t fs_ftell64(FILE* f) { return _ftelli64(f); }
#else
static inline int fs_fseek64(FILE* f, int64_t off, int wh) { return fseeko(f, (off_t)off, wh); }
static inline int64_t fs_ftell64(FILE* f) { return (int64_t)ftello(f); }
#endif

static void cellFsLseek(ppu_context* ctx)
{
    int fd        = (int)(uint32_t)ctx->gpr[3];
    int64_t off   = (int64_t)ctx->gpr[4];
    uint32_t wh   = (uint32_t)ctx->gpr[5];
    uint32_t pos_ptr = (uint32_t)ctx->gpr[6];
    FsFdSlot* slot = fs_file_slot(fd);
    if (!slot) { ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EIO; return; }
    FILE* f = slot->f;
    const FsEnvCfg* env = fs_env();
    if (FS_UNLIKELY(env->diag & FS_DIAG_CALLER)) fs_lseek_diag_caller_(fd, off, wh);
    const uint8_t fflags = slot->flags;
    if (fflags & FD_FLAG_RDONLY) {
        int have_target = 0;
        int64_t target = 0;
        if (wh == CELL_FS_SEEK_SET) { target = off; have_target = 1; }
        else if (wh == CELL_FS_SEEK_CUR && (fflags & FD_FLAG_POSVALID)) {
            target = slot->pos + off;
            have_target = 1;
        }
        if (have_target) {
            /* Read-only handles: tracked logical position lets absolute seeks be
             * resolved without ftell(), and a seek to the current offset does
             * not touch the stdio stream at all. */
            if ((fflags & FD_FLAG_POSVALID) && target == slot->pos) {
                if (pos_ptr) vm_write64(pos_ptr, (uint64_t)target);
                ctx->gpr[3] = CELL_OK;
                return;
            }
            if (fs_fseek64(f, target, SEEK_SET) == 0) {
                slot->pos = target;
                slot->flags = (uint8_t)(fflags | FD_FLAG_POSVALID);
                if (pos_ptr) vm_write64(pos_ptr, (uint64_t)target);
                ctx->gpr[3] = CELL_OK;
                return;
            }
            int64_t p = fs_ftell64(f);
            slot->flags = (uint8_t)(fflags & ~FD_FLAG_POSVALID);
            if (pos_ptr) vm_write64(pos_ptr, (uint64_t)p);
            ctx->gpr[3] = CELL_OK;
            return;
        }
    }
    int worigin = (wh == CELL_FS_SEEK_END) ? SEEK_END : (wh == CELL_FS_SEEK_CUR) ? SEEK_CUR : SEEK_SET;
    int rc = fs_fseek64(f, off, worigin);
    int64_t p = 0;
    if (fflags & FD_FLAG_RDONLY) {
        p = fs_ftell64(f);
        if (p >= 0) { slot->pos = p; slot->flags = (uint8_t)(fflags | FD_FLAG_POSVALID); }
        else slot->flags = (uint8_t)(fflags & ~FD_FLAG_POSVALID);
    } else if (pos_ptr) {
        if (rc == 0 && wh == CELL_FS_SEEK_SET) p = off;
        else p = fs_ftell64(f);
    }
    if (pos_ptr) vm_write64(pos_ptr, (uint64_t)p);
    ctx->gpr[3] = CELL_OK;
}

/* CellFsStat is 0x34 (52) bytes, 4-byte aligned -- the s64/u64 members are
 * be_t<...,4> so there is NO 4-byte pad after gid (verified vs RPCS3:
 * CHECK_SIZE_ALIGN(CellFsStat, 52, 4)). Laying it out 8-byte-aligned (0x38,
 * pad@0x0C) shifts size/blksize +4 and overruns the struct by 4 bytes -- games
 * that embed a CellFsStat inside a larger object (e.g. Dantelion's
 * DLFileDeviceStream, stat@obj+0xD8) then have the trailing blksize clobber the
 * field right after the stat (the fd at obj+0x10c), which later fails lseek.
 * Layout: mode@0 uid@4 gid@8 atime@0x0C mtime@0x14 ctime@0x1C size@0x24 blksize@0x2C. */
static FS_NOINLINE void write_stat_slow_(uint32_t sb, uint32_t mode, uint64_t size)
{
    vm_write32(sb + 0x00, mode);
    vm_write32(sb + 0x04, 0);            /* uid */
    vm_write32(sb + 0x08, 0);            /* gid */
    vm_write64(sb + 0x0C, 0);            /* atime */
    vm_write64(sb + 0x14, 0);            /* mtime */
    vm_write64(sb + 0x1C, 0);            /* ctime */
    vm_write64(sb + 0x24, size);         /* size */
    vm_write64(sb + 0x2C, 0x200);        /* blksize */
}

static FS_ALWAYS_INLINE void write_stat(uint32_t sb, uint32_t mode, uint64_t size)
{
    /* Bulk guest stores instead of eight out-of-line vm_write calls, without
     * a local 52-byte array (which forced a stack frame + canary in callers).
     * Fall back to the field-wise path when out of range, on the null page,
     * while write-watch/reservation diagnostics are active, or when an SPU
     * reservation covers either cache line so coherence stays exact. */
    if (FS_UNLIKELY(!vm_base || sb < 0x1000u ||
                    (ppu_vm_size != 0 && (uint64_t)sb + 52u > ppu_vm_size) ||
                    (g_ww_hi | (uint32_t)g_resv_store_active) != 0u ||
                    fs_coh_stat_reserved(sb))) {
        write_stat_slow_(sb, mode, size);
        return;
    }
    uint8_t* dst = vm_base + sb;
    uint32_t m  = ps3_bswap32(mode);
    uint64_t s  = ps3_bswap64(size);
    uint64_t bs = ps3_bswap64(0x200);
    uint64_t z  = 0;
    memcpy(dst + 0x00, &m,  sizeof(m));   /* mode */
    memcpy(dst + 0x04, &z,  4);           /* uid */
    memcpy(dst + 0x08, &z,  4);           /* gid */
    memcpy(dst + 0x0C, &z,  sizeof(z));   /* atime */
    memcpy(dst + 0x14, &z,  sizeof(z));   /* mtime */
    memcpy(dst + 0x1C, &z,  sizeof(z));   /* ctime */
    memcpy(dst + 0x24, &s,  sizeof(s));   /* size */
    memcpy(dst + 0x2C, &bs, sizeof(bs));  /* blksize */
}

static FS_NOINLINE void fs_stat_diag_(const FsEnvCfg* env, const char* gpath, const struct stat* st)
{
    if (!(env->diag & FS_DIAG_LOG)) return;
    if (!st) {
        fprintf(stderr, "[fs] stat '%s' -> ENOENT\n", gpath);
        return;
    }
    fprintf(stderr, "[fs] stat '%s' -> OK (size=%lld)\n", gpath, (long long)st->st_size);
    if (strstr(gpath, ".toc"))
        fprintf(stderr, "[FSDBG] cellFsStat('%s') -> size=0x%llX\n", gpath, (unsigned long long)st->st_size);
}

/* Cold stat path: host path translation, host stat and fallback, cache fill.
 * Out of line so the TLS hit path does not carry the 2 KB path buffers, the
 * stack canary and the fallback scan; the path scratch itself is TLS so the
 * slow path has no stack canary or large frame either. */
static FS_NOINLINE void fs_stat_slow_(ppu_context* ctx, uint32_t sb,
                                      const char* gsrc, size_t glen,
                                      uint64_t h, int cacheable,
                                      const FsEnvCfg* env, uint32_t stat_gen,
                                      const char* root)
{
    char* const gpath = s_open_scratch.gpath;
    char* const hpath = s_open_scratch.hpath;
    if (glen) memcpy(gpath, gsrc, glen);
    gpath[glen] = 0;

    host_path_base_env_h(hpath, sizeof s_open_scratch.hpath, gpath, glen, env, h, cacheable);
    struct stat* const st = &s_open_scratch.st;
    int rc = stat(hpath, st);
    if (rc != 0 && fs_path_needs_fallback(hpath)) {
        ps3_vfs_ps3game_fallback(hpath, sizeof s_open_scratch.hpath);
        rc = stat(hpath, st);
    }
    if (FS_UNLIKELY(env->diag != 0))
        fs_stat_diag_(env, gpath, rc == 0 ? st : nullptr);
    if (rc != 0) {
        ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_ENOENT; return;
    }
    uint32_t mode = (st->st_mode & S_IFDIR) ? (CELL_FS_S_IFDIR | 0x1FF)
                                            : (CELL_FS_S_IFREG | 0x1B6);
    uint64_t size = (uint64_t)st->st_size;
    if (sb) write_stat(sb, mode, size);
    if (cacheable && fs_stat_gen_load_() == stat_gen) {
        FsStatCacheEntry* sc = &s_tls_stat_cache[h & (FS_STAT_CACHE_SLOTS - 1)];
        sc->hash           = h;
        sc->gen            = stat_gen;
        sc->root           = root;
        sc->hdd0_root      = env->hdd0_root;
        sc->dev_flash_root = env->dev_flash_root;
        sc->guest_len      = (uint16_t)glen;
        sc->valid          = 1;
        sc->mode           = mode;
        sc->size           = size;
        memcpy(sc->guest_path, gpath, glen + 1);
    }
    ctx->gpr[3] = CELL_OK;
}

static void cellFsStat(ppu_context* ctx)
{
    const uint32_t sb = (uint32_t)ctx->gpr[4];
    size_t glen = 0;
    const char* gsrc = guest_str_view((uint32_t)ctx->gpr[3], 1024, &glen);
    const FsEnvCfg* env = fs_env();
    const uint32_t stat_gen = fs_stat_gen_load_();
    const char* root = ppu_vfs_root;
    const int cacheable = glen < sizeof(s_tls_stat_cache[0].guest_path);
    uint64_t h = 0;
    if (cacheable) {
        const char* gs = gsrc ? gsrc : "";
        h = fs_hash_path(gs, glen);
        FsStatCacheEntry* sc = &s_tls_stat_cache[h & (FS_STAT_CACHE_SLOTS - 1)];
        if (FS_LIKELY(sc->valid && sc->gen == stat_gen &&
            sc->root == root &&
            sc->hdd0_root == env->hdd0_root &&
            sc->dev_flash_root == env->dev_flash_root &&
            sc->hash == h && sc->guest_len == (uint16_t)glen &&
            fs_memeq_(sc->guest_path, gs, glen))) {
            if (sb) write_stat(sb, sc->mode, sc->size);
            ctx->gpr[3] = CELL_OK;
            return;
        }
    }
    fs_stat_slow_(ctx, sb, gsrc, glen, h, cacheable, env, stat_gen, root);
}

static FS_NOINLINE uint64_t fs_fstat_diag_(const FsEnvCfg* env, int fd, uint64_t sz)
{
    const uint32_t diag = env->diag;
    if (diag & FS_DIAG_CALLER) {
        char w[64] = "?";
        ppu_guest_caller(w, sizeof w);
        fprintf(stderr, "[fs] fstat fd=%d  (by %s)\n", fd, w);
    }
    /* FS_FSTAT_CAP=<bytes>: DIAGNOSTIC. */
    if ((diag & FS_DIAG_FSTAT_CAP) && env->fstat_cap > 0 && sz > (uint64_t)env->fstat_cap) {
        if (!env->fstat_cap_path || !*env->fstat_cap_path ||
            (g_fd_path[fd][0] && strstr(g_fd_path[fd], env->fstat_cap_path))) {
            fprintf(stderr, "[fs] fstat fd=%d size %llu -> capped %ld (FS_FSTAT_CAP)\n",
                    fd, (unsigned long long)sz, env->fstat_cap);
            sz = (uint64_t)env->fstat_cap;
        }
    }
    if (diag & FS_DIAG_LOG) {
        static int _n=0;
        if((_n < 12 && _n++ < 12)) fprintf(stderr,"[FSDBG] cellFsFstat(fd=%d) -> size=0x%llX\n",fd,(unsigned long long)sz);
    }
    return sz;
}

/* Cold fstat path: flush, host fstat / seek fallback, read-only cache fill
 * and diagnostics. Kept out of line so the cached read-only hit needs neither
 * the host stat buffer nor its stack frame. */
static FS_NOINLINE void fs_fstat_slow_(ppu_context* ctx, int fd, FsFdSlot* slot,
                                       uint32_t sb, const FsEnvCfg* env,
                                       uint8_t fflags)
{
    FILE* f = slot->f;
    uint64_t sz = 0;
    const int rdonly = (fflags & FD_FLAG_RDONLY) != 0;
    if (!rdonly) {
        fflush(f);   /* pending stdio writes must be visible to fstat */
        if (fflags & FD_FLAG_DIRTY) {
            slot->flags = (uint8_t)(fflags & ~FD_FLAG_DIRTY);
            fs_stat_gen_bump_();
        }
    }
    int have_sz = 0;
    uint32_t fstat_gen = 0;
    if (rdonly) {
        fstat_gen = fs_stat_gen_load_();
        if ((fflags & FD_FLAG_SIZEVALID) && slot->size_gen == fstat_gen) {
            sz = slot->cached_size;
            have_sz = 1;
        }
    }
    if (!have_sz) {
#ifdef _WIN32
        struct _stat64* const st = &s_open_scratch.st64;
        if (_fstat64(_fileno(f), st) == 0 && st->st_size >= 0) {
            sz = (uint64_t)st->st_size;
            have_sz = 1;
        }
#else
        struct stat* const st = &s_open_scratch.st;
        if (fstat(fileno(f), st) == 0 && st->st_size >= 0) {
            sz = (uint64_t)st->st_size;
            have_sz = 1;
        }
#endif
        if (have_sz && rdonly && fs_stat_gen_load_() == fstat_gen) {
            slot->cached_size = sz;
            slot->size_gen = fstat_gen;
            slot->flags = (uint8_t)(fflags | FD_FLAG_SIZEVALID);
        }
        if (!have_sz && !rdonly) {
            int64_t cur = fs_ftell64(f);
            fs_fseek64(f, 0, SEEK_END);
            int64_t end = fs_ftell64(f);
            fs_fseek64(f, cur, SEEK_SET);
            sz = (end > 0) ? (uint64_t)end : 0;
        }
    }
    if (FS_UNLIKELY(env->diag != 0))
        sz = fs_fstat_diag_(env, fd, sz);
    if (sb) write_stat(sb, CELL_FS_S_IFREG | 0x1B6, sz);
    ctx->gpr[3] = CELL_OK;
}

static void cellFsFstat(ppu_context* ctx)
{
    int fd      = (int)(uint32_t)ctx->gpr[3];
    uint32_t sb = (uint32_t)ctx->gpr[4];
    FsFdSlot* slot = fs_file_slot(fd);
    if (!slot) { ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EIO; return; }
    const FsEnvCfg* env = fs_env();
    const uint8_t fflags = slot->flags;
    if ((fflags & (FD_FLAG_RDONLY | FD_FLAG_SIZEVALID)) ==
            (FD_FLAG_RDONLY | FD_FLAG_SIZEVALID)) {
        const uint32_t fstat_gen = fs_stat_gen_load_();
        if (slot->size_gen == fstat_gen) {
            uint64_t sz = slot->cached_size;
            if (FS_UNLIKELY(env->diag != 0))
                sz = fs_fstat_diag_(env, fd, sz);
            if (sb) write_stat(sb, CELL_FS_S_IFREG | 0x1B6, sz);
            ctx->gpr[3] = CELL_OK;
            return;
        }
    }
    fs_fstat_slow_(ctx, fd, slot, sb, env, fflags);
}

static FS_NOINLINE void fs_opendir_diag_(const char* gpath, const char* result)
{
    fprintf(stderr, "[fs] opendir '%s' -> %s\n", gpath, result);
}

static void cellFsOpendir(ppu_context* ctx)
{
    char* const gpath = s_open_scratch.gpath;
    char* const hpath = s_open_scratch.hpath;
    size_t glen = guest_strcpy(gpath, (uint32_t)ctx->gpr[3], sizeof s_open_scratch.gpath);
    uint32_t fd_ptr = (uint32_t)ctx->gpr[4];
    const FsEnvCfg* env = fs_env();
    host_path_base_env(hpath, sizeof s_open_scratch.hpath, gpath, glen, env);
    DIR* d = opendir(hpath);
    if (!d && fs_path_needs_fallback(hpath)) {
        ps3_vfs_ps3game_fallback(hpath, sizeof s_open_scratch.hpath);
        d = opendir(hpath);
    }
    if (FS_UNLIKELY(env->diag & FS_DIAG_LOG))
        fs_opendir_diag_(gpath, d ? "OK" : "ENOENT");
    if (!d) { ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_ENOENT; return; }
    int fd = fd_alloc_dir(d);
    if (fd < 0) { closedir(d); ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EIO; return; }
    g_dir_len[fd] = (uint16_t)fs_copy_trunc_(g_dir_path[fd],
                                             sizeof g_dir_path[fd], hpath);
    if (fd_ptr) vm_write32(fd_ptr, (uint32_t)fd);
    ctx->gpr[3] = CELL_OK;
}

/* Cold readdir type probe for filesystems whose dirent d_type is unknown.
 * Out of line so the common DT_DIR/DT_REG path does not reserve the 1300-byte
 * path stack buffer or its stack canary. */
static FS_NOINLINE uint8_t fs_dirent_type_stat_(int fd, const char* name, size_t nl)
{
    char full[1300]; struct stat st;
    size_t pos = 0;
    fs_copy_norm_len_(full, &pos, sizeof full, g_dir_path[fd], g_dir_len[fd]);
    if (pos < sizeof full - 1) full[pos++] = '/';
    fs_copy_norm_len_(full, &pos, sizeof full, name, nl);
    full[pos] = 0;
    return (stat(full, &st) == 0 && (st.st_mode & S_IFDIR))
           ? CELL_FS_TYPE_DIR : CELL_FS_TYPE_REG;
}

/* d_type and d_namlen are adjacent bytes at offset 0 of the packed ABI
 * struct; one 16-bit store updates both without assuming host endianness. */
static inline void fs_store_dirent_hdr(uint8_t* dst, uint8_t type, uint8_t namelen)
{
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    uint16_t hdr = (uint16_t)(((uint16_t)type << 8) | namelen);
#else
    uint16_t hdr = (uint16_t)(type | ((uint16_t)namelen << 8));
#endif
    memcpy(dst, &hdr, sizeof hdr);
}

/* CellFsDirent: d_type(1) d_namlen(1) d_name[256]; total 0x102. */
static void cellFsReaddir(ppu_context* ctx)
{
    int fd          = (int)(uint32_t)ctx->gpr[3];
    uint32_t dirent = (uint32_t)ctx->gpr[4];
    uint32_t nread_ptr = (uint32_t)ctx->gpr[5];
    FsFdSlot* slot = fs_dir_slot(fd);
    if (!slot) { ctx->gpr[3] = (uint64_t)(int64_t)CELL_FS_EIO; return; }
    struct dirent* e = readdir(slot->d);
    if (!e) { if (nread_ptr) vm_write64(nread_ptr, 0); ctx->gpr[3] = CELL_OK; return; }
    uint8_t type = CELL_FS_TYPE_REG;
    int need_stat = 1;
#ifdef DT_DIR
    if (e->d_type == DT_DIR) { type = CELL_FS_TYPE_DIR; need_stat = 0; }
    else if (e->d_type == DT_REG) { type = CELL_FS_TYPE_REG; need_stat = 0; }
#endif
    size_t nl = strlen(e->d_name);
    if (FS_UNLIKELY(need_stat))
        type = fs_dirent_type_stat_(fd, e->d_name, nl);
    uint8_t* const vb = vm_base;
    if (FS_LIKELY(nl < 256)) {
        fs_store_dirent_hdr(vb + dirent, type, (uint8_t)nl);
        /* Source NUL is inside the 256-byte name array: copy it in the same
         * move as the name bytes instead of a separate terminator store. */
        memcpy(vb + dirent + 2, e->d_name, nl + 1);
    } else {
        fs_store_dirent_hdr(vb + dirent, type, 255);
        memcpy(vb + dirent + 2, e->d_name, 255);
        vb[dirent + 2 + 255] = 0;
    }
    if (nread_ptr) vm_write64(nread_ptr, 0x102);
    ctx->gpr[3] = CELL_OK;
}

static void cellFsClosedir(ppu_context* ctx)
{
    int fd = (int)(uint32_t)ctx->gpr[3];
    FsFdSlot* slot = fs_dir_slot(fd);
    if (slot) {
        closedir(slot->d); slot->d = nullptr;
        if (fd < g_fd_hint) g_fd_hint = fd;
    }
    ctx->gpr[3] = CELL_OK;
}

#ifdef _WIN32
#include <direct.h>
#define HOST_MKDIR(p) _mkdir(p)
#else
#define HOST_MKDIR(p) mkdir((p), 0777)
#endif

/* Create `path` and any missing parent dirs on the host. Returns 0 on
 * success or if the directory already exists. Operates in place on the
 * thread-local path buffer (restoring every separator) so the caller needs
 * no second 1 KB stack copy or snprintf. */
static int host_mkdir_p(char* path)
{
    size_t len = strlen(path);
    if (len == 0) return HOST_MKDIR(path);
    while (len > 1 && (path[len-1] == '/' || path[len-1] == '\\')) len--;
    const char saved = path[len];
    path[len] = 0;
    for (char* p = path + 1; *p; p++) {
        if (*p == '/' || *p == '\\') { char c = *p; *p = 0; HOST_MKDIR(path); *p = c; }
    }
    int r = HOST_MKDIR(path);
    if (r != 0) {
        struct stat* const st = &s_open_scratch.st;
        if (stat(path, st) == 0 && (st->st_mode & S_IFDIR)) r = 0;
    }
    path[len] = saved;
    return r;
}

/* cellFsMkdir(path, mode): create the guest directory on the host. A no-op stub
 * here silently breaks games that create then poll a dir (e.g. LBP's boot waits
 * for /dev_hdd0/game/<title>/USRDIR to appear). Create parents too. */
static FS_NOINLINE void fs_mkdir_diag_(const char* gpath, const char* hpath, int r)
{
    fprintf(stderr, "[fs] mkdir '%s' -> '%s' (%s)\n", gpath, hpath, r == 0 ? "OK" : "FAIL");
}

static void cellFsMkdir(ppu_context* ctx)
{
    char* const gpath = s_open_scratch.gpath;
    char* const hpath = s_open_scratch.hpath;
    size_t glen = guest_strcpy(gpath, (uint32_t)ctx->gpr[3], sizeof s_open_scratch.gpath);
    const FsEnvCfg* env = fs_env();
    host_path_env(hpath, sizeof s_open_scratch.hpath, gpath, glen, env);
    int r = host_mkdir_p(hpath);
    if (r == 0) fs_stat_gen_bump_();
    if (FS_UNLIKELY(env->diag & FS_DIAG_LOG))
        fs_mkdir_diag_(gpath, hpath, r);
    ctx->gpr[3] = CELL_OK;   /* existing dir is benign for boot */
}
static void cellFsRmdir(ppu_context* ctx)  { ctx->gpr[3] = CELL_OK; }
static void cellFsUnlink(ppu_context* ctx) { ctx->gpr[3] = CELL_OK; }
static void cellFsFsync(ppu_context* ctx)
{
    int fd = (int)(uint32_t)ctx->gpr[3];
    FsFdSlot* slot = fs_file_slot(fd);
    if (slot) {
        fflush(slot->f);
        if (slot->flags & FD_FLAG_DIRTY) {
            slot->flags = (uint8_t)(slot->flags & ~FD_FLAG_DIRTY);
            fs_stat_gen_bump_();
        }
    }
    ctx->gpr[3] = CELL_OK;
}
/* File-area preallocation (LBP cache warm-up spams this): host filesystems
 * grow files on write, so accepting is correct -- no preallocation needed. */
static void cellFsAllocateFileAreaWithoutZeroFill(ppu_context* ctx) { ctx->gpr[3] = CELL_OK; }

/* ---- cellFs AIO -----------------------------------------------------------
 *
 * Scott Pilgrim loads everything through cellFsAioRead: it opens gamedata.fat
 * with cellFsOpen and then never calls cellFsRead again. With the AIO NIDs
 * unresolved, its loader thread submitted requests that nothing ever completed
 * and the whole boot parked -- one open, no reads, and the main thread spinning.
 *
 * CellFsAio, big-endian, 0x28 bytes:
 *   0x00 u32 fd    0x08 u64 offset    0x10 u32 buf    0x18 u64 size    0x20 u64 user_data
 *
 * The completion callback is (CellFsAio* aio, s32 error, s32 id, u64 size).
 *
 * ponytail: the read runs synchronously and the callback fires before the
 * submit call returns. A title that submits, THEN arms the thing the callback
 * signals, would miss it -- move completion to a worker thread if one shows up.
 */
static uint32_t guest_be32(uint32_t a)
{
    if (FS_UNLIKELY(ppu_vm_size != 0 && (uint64_t)a + 4 > ppu_vm_size)) return 0;
    uint32_t v;
    memcpy(&v, vm_base + a, 4);
    return ps3_bswap32(v);
}
static uint64_t guest_be64(uint32_t a)
{
    if (FS_UNLIKELY(ppu_vm_size != 0 && (uint64_t)a + 8 > ppu_vm_size)) return 0;
    uint64_t v;
    memcpy(&v, vm_base + a, 8);
    return ps3_bswap64(v);
}

static void cellFsAioInit(ppu_context* ctx)   { ctx->gpr[3] = CELL_OK; }
static void cellFsAioFinish(ppu_context* ctx) { ctx->gpr[3] = CELL_OK; }
/* Nothing is ever outstanding, so a cancel has nothing to find. Real cellFs
 * answers CELL_FS_ENOENT for an unknown id and callers treat that as "already
 * done", which is exactly true here. */
static void cellFsAioCancel(ppu_context* ctx) { ctx->gpr[3] = CELL_OK; }

static FS_NOINLINE void fs_aio_read_diag_(int32_t id, int fd, uint64_t offset,
                                          uint64_t size, size_t n)
{
    fprintf(stderr, "[fs] aio read id=%d fd=%d off=%llu size=%llu -> %zu\n",
            id, fd, (unsigned long long)offset, (unsigned long long)size, n);
}

static void cellFsAioRead(ppu_context* ctx)
{
    uint32_t aio    = (uint32_t)ctx->gpr[3];
    uint32_t id_ptr = (uint32_t)ctx->gpr[4];
    uint32_t cb_opd = (uint32_t)ctx->gpr[5];

    int      fd;
    uint64_t offset;
    uint32_t buf;
    uint64_t size;
    if (FS_LIKELY(ppu_vm_size == 0 || (uint64_t)aio + 0x20u <= ppu_vm_size)) {
        uint32_t raw_fd, raw_buf;
        uint64_t raw_off, raw_size;
        const uint32_t a0  = aio;
        const uint32_t a8  = aio + 0x08u;
        const uint32_t a16 = aio + 0x10u;
        const uint32_t a24 = aio + 0x18u;
        memcpy(&raw_fd,   vm_base + a0,  4);
        memcpy(&raw_off,  vm_base + a8,  8);
        memcpy(&raw_buf,  vm_base + a16, 4);
        memcpy(&raw_size, vm_base + a24, 8);
        fd     = (int)ps3_bswap32(raw_fd);
        offset = ps3_bswap64(raw_off);
        buf    = ps3_bswap32(raw_buf);
        size   = ps3_bswap64(raw_size);
    } else {
        fd     = (int)guest_be32(aio + 0x00);
        offset = guest_be64(aio + 0x08);
        buf    = guest_be32(aio + 0x10);
        size   = guest_be64(aio + 0x18);
    }

    static int32_t s_next_id = 1;
    int32_t id = s_next_id++;
    if (id_ptr) vm_write32(id_ptr, (uint32_t)id);

    size_t n = 0;
    int32_t err = CELL_FS_ENOENT;
    FsFdSlot* slot = fs_file_slot(fd);
    if (slot) {
        FILE* f = slot->f;
        if (FS_UNLIKELY(ppu_vm_size != 0)) {
            uint64_t avail = ((uint64_t)buf < ppu_vm_size) ? (uint64_t)(ppu_vm_size - buf) : 0;
            if (size > avail) size = avail;
        }
        fs_prefault(buf, size);
        /* AIO reads are absolute -- they do not disturb the fd's own file
         * position, and the guest interleaves them freely across threads. */
        const uint8_t fflags = slot->flags;
        const unsigned long long _hz0 = hz_tsc();   /* v225A */
        /* Sequential AIO reads on a tracked read-only fd already sit at the
         * requested offset; skip the stdio seek/buffer discard. */
        int seek_ok;
        if ((fflags & (FD_FLAG_RDONLY | FD_FLAG_POSVALID)) ==
                (FD_FLAG_RDONLY | FD_FLAG_POSVALID) &&
            slot->pos == (int64_t)offset) {
            seek_ok = 1;
        } else {
            seek_ok = (fs_fseek64(f, (int64_t)offset, SEEK_SET) == 0);
        }
        if (seek_ok)
            n = fread(vm_base + buf, 1, (size_t)size, f);
        if (fflags & FD_FLAG_RDONLY) {
            if (seek_ok) {
                slot->pos = (int64_t)offset + (int64_t)n;
                slot->flags = (uint8_t)(fflags | FD_FLAG_POSVALID);
            } else {
                slot->flags = (uint8_t)(fflags & ~FD_FLAG_POSVALID);
            }
        }
        { const long long _hzd = (long long)(hz_tsc() - _hz0); hz_add(HZ_FS_TSC, _hzd); hz_add(HZ_FS_N, 1); hz_add(HZ_FS_BYTES, (long long)n);
          if (ps3_hz_is_main()) { hz_add(HZ_FS_MAIN_TSC, _hzd); hz_add(HZ_FS_MAIN_N, 1); } }
        err = CELL_OK;
    }
    if (FS_UNLIKELY(fs_env()->diag & FS_DIAG_LOG))
        fs_aio_read_diag_(id, fd, offset, size, n);

    ctx->gpr[3] = CELL_OK;
    if (cb_opd) ps3_invoke_guest(cb_opd, aio, (uint64_t)(int64_t)err,
                                 (uint64_t)(int64_t)id, (uint64_t)n, 0, 0, 0, 0);
}

extern "C" void ppu_fs_register(void)
{
    ps3_hle_register_ctx(ps3_compute_nid("cellFsOpen"),     "cellFsOpen",     cellFsOpen);
    /* Register by the literal import NID: LBP imports 0xB1840B53 for
     * cellFsSdataOpen, which ps3_compute_nid("cellFsSdataOpen") does NOT match
     * (the real exported symbol name differs from the friendly name). */
    ps3_hle_register_ctx(0xB1840B53u, "cellFsSdataOpen", cellFsSdataOpen);
    ps3_hle_register_ctx(ps3_compute_nid("cellFsClose"),    "cellFsClose",    cellFsClose);
    ps3_hle_register_ctx(ps3_compute_nid("cellFsRead"),     "cellFsRead",     cellFsRead);
    ps3_hle_register_ctx(ps3_compute_nid("cellFsWrite"),    "cellFsWrite",    cellFsWrite);
    ps3_hle_register_ctx(ps3_compute_nid("cellFsLseek"),    "cellFsLseek",    cellFsLseek);
    ps3_hle_register_ctx(ps3_compute_nid("cellFsFGetBlockSize"), "cellFsFGetBlockSize", cellFsFGetBlockSize);
    ps3_hle_register_ctx(ps3_compute_nid("cellFsGetBlockSize"),  "cellFsGetBlockSize",  cellFsGetBlockSize);
    ps3_hle_register_ctx(ps3_compute_nid("cellFsStat"),     "cellFsStat",     cellFsStat);
    ps3_hle_register_ctx(ps3_compute_nid("cellFsFstat"),    "cellFsFstat",    cellFsFstat);
    ps3_hle_register_ctx(ps3_compute_nid("cellFsOpendir"),  "cellFsOpendir",  cellFsOpendir);
    ps3_hle_register_ctx(ps3_compute_nid("cellFsReaddir"),  "cellFsReaddir",  cellFsReaddir);
    ps3_hle_register_ctx(ps3_compute_nid("cellFsClosedir"), "cellFsClosedir", cellFsClosedir);
    ps3_hle_register_ctx(ps3_compute_nid("cellFsMkdir"),    "cellFsMkdir",    cellFsMkdir);
    ps3_hle_register_ctx(ps3_compute_nid("cellFsRmdir"),    "cellFsRmdir",    cellFsRmdir);
    ps3_hle_register_ctx(ps3_compute_nid("cellFsUnlink"),   "cellFsUnlink",   cellFsUnlink);
    ps3_hle_register_ctx(ps3_compute_nid("cellFsFsync"),    "cellFsFsync",    cellFsFsync);
    ps3_hle_register_ctx(ps3_compute_nid("cellFsAllocateFileAreaWithoutZeroFill"),
                         "cellFsAllocateFileAreaWithoutZeroFill", cellFsAllocateFileAreaWithoutZeroFill);
    /* AIO by literal import NID -- ps3_compute_nid() of the friendly name does
     * not match the exported symbols. */
    ps3_hle_register_ctx(0xDB869F20u, "cellFsAioInit",   cellFsAioInit);
    ps3_hle_register_ctx(0x9F951810u, "cellFsAioFinish", cellFsAioFinish);
    ps3_hle_register_ctx(0xC1C507E7u, "cellFsAioRead",   cellFsAioRead);
    ps3_hle_register_ctx(0x7F13FC8Cu, "cellFsAioCancel", cellFsAioCancel);
}
