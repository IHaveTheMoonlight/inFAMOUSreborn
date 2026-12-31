/*
 * ps3recomp - cellFs HLE implementation
 *
 * Maps PS3 virtual filesystem paths (/dev_hdd0/, /dev_bdvd/, /app_home/, etc.)
 * to host filesystem paths and performs real I/O.
 */

#include "cellFs.h"
#include "../../runtime/platform/win32_backtrace.h"   /* RtlCaptureStackBackTrace / GetModuleHandleA on POSIX */
#include "ps3emu/endian.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <errno.h>
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_write*: guest EA -> host */

/* glibc's <sys/stat.h> exposes st_atime/st_mtime/st_ctime as macros that expand
 * to st_atim.tv_sec etc.  They collide with the identically named members of the
 * PS3 CellFsStat struct, so undefine them here; host times are read via the
 * explicit timespec fields in the POSIX branch of the conversion below. */
#ifdef st_atime
#  undef st_atime
#endif
#ifdef st_mtime
#  undef st_mtime
#endif
#ifdef st_ctime
#  undef st_ctime
#endif

#ifdef _WIN32
#  include <windows.h>
#  include <io.h>
#  include <direct.h>
#  ifdef _MSC_VER
#    include <intrin.h>
#  endif
#  define HOST_MKDIR(p)   _mkdir(p)
#  define HOST_STAT       _stat64
#  define HOST_STAT_T     struct __stat64
#  define HOST_FSTAT      _fstat64
#else
#  include <pthread.h>
#  include <unistd.h>
#  include <dirent.h>
#  include <sys/types.h>
#  define HOST_MKDIR(p)   mkdir(p, 0755)
#  define HOST_STAT       stat
#  define HOST_STAT_T     struct stat
#  define HOST_FSTAT      fstat
#endif

#if defined(_MSC_VER)
#  define CFS_THREAD_LOCAL __declspec(thread)
#elif defined(__GNUC__) || defined(__clang__)
#  define CFS_THREAD_LOCAL _Thread_local
#else
#  define CFS_THREAD_LOCAL
#endif

#if defined(_MSC_VER)
#  define CFS_ALIGN64     __declspec(align(64))
#elif defined(__GNUC__) || defined(__clang__)
#  define CFS_ALIGN64     __attribute__((aligned(64)))
#else
#  define CFS_ALIGN64
#endif

#if defined(__GNUC__) || defined(__clang__)
#  define CFS_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define CFS_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define CFS_NOINLINE    __attribute__((noinline))
#  define CFS_LOAD_RLX32(p)   __atomic_load_n((p), __ATOMIC_RELAXED)
#  define CFS_STORE_RLX32(p, v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  define CFS_LOAD_ACQ32(p)   __atomic_load_n((p), __ATOMIC_ACQUIRE)
#  define CFS_STORE_REL32(p, v) __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#elif defined(_MSC_VER)
#  define CFS_LIKELY(x)   (x)
#  define CFS_UNLIKELY(x) (x)
#  define CFS_NOINLINE    __declspec(noinline)
static inline int  cfs_load_rlx32(const int* p) { return *(const volatile int*)p; }
static inline void cfs_store_rlx32(int* p, int v) { *(volatile int*)p = v; }
static inline u32  cfs_load_acq32(const u32* p) { u32 v = *(const volatile u32*)p; _ReadBarrier(); return v; }
static inline void cfs_store_rel32(u32* p, u32 v) { _WriteBarrier(); *(volatile u32*)p = v; }
#  define CFS_LOAD_RLX32(p)   cfs_load_rlx32((const int*)(p))
#  define CFS_STORE_RLX32(p, v) cfs_store_rlx32((int*)(p), (int)(v))
#  define CFS_LOAD_ACQ32(p)   cfs_load_acq32((const u32*)(p))
#  define CFS_STORE_REL32(p, v) cfs_store_rel32((u32*)(p), (u32)(v))
#else
#  define CFS_LIKELY(x)   (x)
#  define CFS_UNLIKELY(x) (x)
#  define CFS_NOINLINE
#  define CFS_LOAD_RLX32(p)   (*(const volatile int*)(p))
#  define CFS_STORE_RLX32(p, v) (*(volatile int*)(p) = (int)(v))
#  define CFS_LOAD_ACQ32(p)   (*(const volatile u32*)(p))
#  define CFS_STORE_REL32(p, v) (*(volatile u32*)(p) = (u32)(v))
#endif

/* Hardware-agnostic SIMD capability gates for the hot length-known path
 * compare/copy helpers: x86-64 SSE2/SSE4.1/AVX2, ARM64 NEON, or portable C.
 * MSVC's ARM64 intrinsics live in arm64_neon.h; clang-cl uses arm_neon.h. */
#if defined(__AVX2__)
#  define CFS_SIMD_AVX2 1
#endif
#if defined(__SSE4_1__)
#  define CFS_SIMD_SSE41 1
#endif
#if defined(__SSE2__) || (defined(_MSC_VER) && (defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)))
#  define CFS_SIMD_SSE2 1
#endif
#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)) && \
    (defined(CFS_SIMD_AVX2) || defined(CFS_SIMD_SSE2))
#  include <immintrin.h>
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
#  if defined(__ARM_NEON) || defined(_M_ARM64)
#    if defined(_MSC_VER) && !defined(__clang__)
#      include <arm64_neon.h>
#    else
#      include <arm_neon.h>
#    endif
#    define CFS_SIMD_NEON 1
#  endif
#endif

/* All cellFs per-call tracing (and the open backtrace) collapses into one
 * cached bitmask so hot paths only pay a single load-and-test. Set
 * PS3_FSLOG, CELLFS_LOG or PS3_FSLOG_BT to re-enable the chatty traces. */
enum {
    CFS_DIAG_LOG = 1u << 0,
    CFS_DIAG_BT  = 1u << 1,
};
static int s_cellfs_diag_cache = -1;

static CFS_NOINLINE u32 cellfs_diag_init_(void)
{
    u32 m = 0;
    if (getenv("PS3_FSLOG") != NULL || getenv("CELLFS_LOG") != NULL)
        m |= CFS_DIAG_LOG;
    {
        const char* e = getenv("PS3_FSLOG_BT");
        if (e && *e && *e != '0') m |= CFS_DIAG_BT | CFS_DIAG_LOG;
    }
    CFS_STORE_RLX32(&s_cellfs_diag_cache, (int)m);
    return m;
}

static inline u32 cellfs_diag(void)
{
    int v = CFS_LOAD_RLX32(&s_cellfs_diag_cache);
    if (CFS_UNLIKELY(v < 0))
        return cellfs_diag_init_();
    return (u32)v;
}

/* Guest EA -> host alias. Kept inline so hot fd I/O paths do not pay a call. */
static inline void* gptr(const void* guest)
{
    uint32_t ea = (uint32_t)(uintptr_t)guest;
    return (ea && vm_base) ? (void*)(vm_base + ea) : (void*)0;
}

static inline const char* gpath(const char* guest)
{
    uint32_t ea = (uint32_t)(uintptr_t)guest;
    return (ea && vm_base) ? (const char*)(vm_base + ea) : (const char*)0;
}

/* Cold cellFs diagnostics live out of line so the hot open/read/stat paths do
 * not reserve their stack frames or spill arguments on the common diag==0 path. */

static CFS_NOINLINE void cellfs_open_diag_slow_(const char* gp, s32 flags, u32 diag)
{
    if (diag & CFS_DIAG_LOG)
        printf("[cellFs] Open(path='%s', flags=0x%X)\n", gp ? gp : "<null>", flags);
    if (diag & CFS_DIAG_BT) {
        extern unsigned int ppu_prof_resolve_host(void*);
        void* fr[24]; unsigned short n = RtlCaptureStackBackTrace(0,24,fr,0);
        char ln[600]; int p = snprintf(ln,sizeof ln,"[FSBT]"); unsigned int prev = 0;
        for(unsigned short i=0;i<n;i++){
            unsigned int g = ppu_prof_resolve_host(fr[i]);
            if(g && g != prev){ prev = g; p += snprintf(ln+p,sizeof(ln)-p," %08X",g); }
        }
        fprintf(stderr,"%s%c",ln,10);
    }
}

static CFS_NOINLINE void cellfs_open_nomap_diag_(const char* gp)
{
    printf("[cellFs] Open: no path mapping for '%s'\n", gp);
}

static CFS_NOINLINE void cellfs_open_fail_diag_(const char* host_path, const char* mode, int err)
{
    printf("[cellFs] Open: fopen('%s', '%s') failed: %s\n", host_path, mode, strerror(err));
}

static CFS_NOINLINE void cellfs_open_ok_diag_(CellFsFd slot, const char* host_path)
{
    printf("[cellFs] Open: fd=%d -> '%s'\n", slot, host_path);
}

static CFS_NOINLINE void cellfs_read_diag_slow_(CellFsFd fd, const void* buf,
                                                u64 nbytes, u64 bytes_read)
{
    static int _n = 0;
    if ((_n < 32 && _n++ < 32)) {
        printf("[cellFs] Read(fd=%d, buf=0x%08X, %llu bytes) -> %llu", fd,
               (uint32_t)(uintptr_t)buf,
               (unsigned long long)nbytes, (unsigned long long)bytes_read);
        /* First bytes as they landed in GUEST memory. Confirms the data
         * really arrived where the title will parse it, which is not the
         * same question as whether fread returned the right count. */
        const unsigned char* g = (const unsigned char*)gptr(buf);
        if (g && bytes_read) {
            printf("  guest[0..15]:");
            for (int k = 0; k < 16 && (u64)k < bytes_read; k++)
                printf(" %02X", g[k]);
        }
        printf("\n");
    }
}

static CFS_NOINLINE void cellfs_fstat_diag_log_(CellFsFd fd)
{
    printf("[cellFs] Fstat(fd=%d)\n", fd);
}

static CFS_NOINLINE void cellfs_stat_diag_log_(const char* gp)
{
    printf("[cellFs] Stat(path='%s')\n", gp ? gp : "<null>");
}

static CFS_NOINLINE void cellfs_stat_fail_diag_(const char* host_path, int err)
{
    printf("[cellFs] Stat: host stat('%s') failed: %s\n", host_path, strerror(err));
}

static CFS_NOINLINE void cellfs_close_diag_(CellFsFd fd)
{
    printf("[cellFs] Close(fd=%d)\n", fd);
}

static CFS_NOINLINE void cellfs_truncate_diag_(const char* gp, u64 size)
{
    printf("[cellFs] Truncate(path='%s', size=%llu)\n", gp ? gp : "<null>",
           (unsigned long long)size);
}

static CFS_NOINLINE void cellfs_ftruncate_diag_(CellFsFd fd, u64 size)
{
    printf("[cellFs] Ftruncate(fd=%d, size=%llu)\n", fd, (unsigned long long)size);
}

static CFS_NOINLINE void cellfs_getblocksize_diag_(const char* gp)
{
    printf("[cellFs] GetBlockSize(path='%s')\n", gp ? gp : "<null>");
}

static CFS_NOINLINE void cellfs_getfreesize_diag_(const char* gp)
{
    printf("[cellFs] GetFreeSize(path='%s')\n", gp ? gp : "<null>");
}

static CFS_NOINLINE void cellfs_chmod_diag_(const char* gp, s32 mode)
{
    printf("[cellFs] Chmod(path='%s', mode=0%o)\n", gp ? gp : "<null>", mode);
}

static CFS_NOINLINE void cellfs_opendir_diag_(const char* gp)
{
    printf("[cellFs] Opendir(path='%s')\n", gp ? gp : "<null>");
}

static CFS_NOINLINE void cellfs_opendir_ok_diag_(CellFsDir slot, const char* host_path)
{
    printf("[cellFs] Opendir: dir_fd=%d -> '%s'\n", slot, host_path);
}

#ifdef _WIN32
static CFS_NOINLINE void cellfs_opendir_fail_diag_(const char* search_path)
{
    printf("[cellFs] Opendir: FindFirstFile('%s') failed\n", search_path);
}
#else
static CFS_NOINLINE void cellfs_opendir_fail_diag_(const char* host_path, int err)
{
    printf("[cellFs] Opendir: opendir('%s') failed: %s\n", host_path, strerror(err));
}
#endif

static CFS_NOINLINE void cellfs_closedir_diag_(CellFsDir fd)
{
    printf("[cellFs] Closedir(fd=%d)\n", fd);
}

static CFS_NOINLINE void cellfs_mkdir_diag_(const char* gp, s32 mode)
{
    printf("[cellFs] Mkdir(path='%s', mode=0%o)\n", gp ? gp : "<null>", mode);
}

static CFS_NOINLINE void cellfs_mkdir_fail_diag_(const char* host_path, int err)
{
    printf("[cellFs] Mkdir: mkdir('%s') failed: %s\n", host_path, strerror(err));
}

static CFS_NOINLINE void cellfs_rename_diag_(const char* from, const char* to)
{
    printf("[cellFs] Rename(from='%s', to='%s')\n",
           from ? from : "<null>", to ? to : "<null>");
}

static CFS_NOINLINE void cellfs_rename_fail_diag_(const char* from, const char* to, int err)
{
    printf("[cellFs] Rename: rename('%s', '%s') failed: %s\n",
           from, to, strerror(err));
}

static CFS_NOINLINE void cellfs_unlink_diag_(const char* gp)
{
    printf("[cellFs] Unlink(path='%s')\n", gp ? gp : "<null>");
}

static CFS_NOINLINE void cellfs_unlink_fail_diag_(const char* host_path, int err)
{
    printf("[cellFs] Unlink: remove('%s') failed: %s\n", host_path, strerror(err));
}

/* ---------------------------------------------------------------------------
 * Lightweight cache/mapping lock (never held across host I/O syscalls)
 * -----------------------------------------------------------------------*/

#ifdef _WIN32
static INIT_ONCE        s_fs_lock_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION s_fs_lock;

static BOOL CALLBACK fs_lock_init_cb(PINIT_ONCE once, PVOID param, PVOID* ctx)
{
    (void)once; (void)param; (void)ctx;
    InitializeCriticalSection(&s_fs_lock);
    return TRUE;
}

static inline void fs_lock(void)
{
    InitOnceExecuteOnce(&s_fs_lock_once, fs_lock_init_cb, NULL, NULL);
    EnterCriticalSection(&s_fs_lock);
}

static inline void fs_unlock(void)
{
    LeaveCriticalSection(&s_fs_lock);
}
#else
static pthread_mutex_t s_fs_lock = PTHREAD_MUTEX_INITIALIZER;

static inline void fs_lock(void)   { pthread_mutex_lock(&s_fs_lock); }
static inline void fs_unlock(void) { pthread_mutex_unlock(&s_fs_lock); }
#endif

/* ---------------------------------------------------------------------------
 * Path translation & safe VFS translation / read-only stat caches
 * -----------------------------------------------------------------------*/

#define MAX_PATH_MAPPINGS 16
#define FS_PATH_CACHE_SIZE 128
#define FS_STAT_CACHE_SIZE 256
#define FS_TLS_PATH_SLOTS 4
#define FS_TLS_STAT_SLOTS 4

typedef struct {
    size_t ps3_prefix_len;
    size_t host_path_len;
    int    is_readonly;
    int    in_use;
    char   ps3_prefix[128];
    char   host_path[CELL_FS_MAX_FS_PATH_LENGTH];
} PathMapping;

typedef struct {
    u64  hash;
    u32  cfg_gen;
    u32  fb_gen;
    u16  ps3_len;
    u16  host_len;
    u8   valid;
    u8   needs_fallback;
    u8   fb_resolved;
    u8   is_readonly;
    char ps3_path[CELL_FS_MAX_FS_PATH_LENGTH];
    char host_path[CELL_FS_MAX_FS_PATH_LENGTH];
} FsPathCacheEntry;

typedef struct {
    u64        hash;
    u32        cfg_gen;
    u32        stat_gen;
    u16        ps3_len;
    u8         valid;
    CellFsStat stat;
    char       ps3_path[CELL_FS_MAX_FS_PATH_LENGTH];
} FsStatCacheEntry;

static PathMapping      s_path_mappings[MAX_PATH_MAPPINGS];
static char             s_root_path[CELL_FS_MAX_FS_PATH_LENGTH] = ".";
static size_t           s_root_len = 1;
static int              s_mappings_initialized = 0;
static u32              s_cfg_gen  = 1;   /* bumped on root/mapping changes */
static FsPathCacheEntry s_path_cache[FS_PATH_CACHE_SIZE];
static FsStatCacheEntry s_stat_cache[FS_STAT_CACHE_SIZE];
/* Lock-free generations for the thread-local hot caches. Config/mapping
 * changes stay under fs_lock; the stat generation is a standalone atomic
 * counter so every mutating FS call invalidates without taking the mapping
 * lock (writes used to pay a global mutex lock/unlock per fwrite). */
static u32              s_cfg_gen_pub  = 1;
static u32              s_stat_gen_pub = 1;
static CFS_THREAD_LOCAL FsPathCacheEntry s_tls_path_cache[FS_TLS_PATH_SLOTS];
static CFS_THREAD_LOCAL FsStatCacheEntry s_tls_stat_cache[FS_TLS_STAT_SLOTS];

static inline void fs_publish_cfg_gen_locked(void)
{
    CFS_STORE_REL32(&s_cfg_gen_pub, s_cfg_gen);
}

/* Fast portable length-known 8-byte word hash (avoids byte-by-byte FNV multiply chain). */
static inline u64 fs_hash_path(const char* s, size_t* out_len)
{
    const size_t len = strlen(s);
    if (out_len) *out_len = len;
    u64 h = 0x9E3779B97F4A7C15ULL ^ (u64)len;
    const unsigned char* p = (const unsigned char*)s;
    size_t rem = len;
    while (rem >= 8) {
        u64 w;
        memcpy(&w, p, 8);
        h = (h ^ w) * 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27;
        p += 8;
        rem -= 8;
    }
    if (rem > 0) {
        /* One overlapping final word for len >= 8: every byte stays inside
         * [s, s+len), so the byte-at-a-time tail switch disappears. */
        u64 tail = 0;
        if (len >= 8) {
            memcpy(&tail, (const unsigned char*)s + (len - 8), 8);
        } else {
            for (size_t i = 0; i < rem; i++)
                tail |= (u64)p[i] << (i * 8);
        }
        h = (h ^ tail) * 0x94D049BB133111EBULL;
    }
    h ^= h >> 31;
    h *= 0xD6E8FEB86659FD93ULL;
    h ^= h >> 32;
    return h;
}

/* Length-known inline compare/copy: cache keys already carry the path length,
 * so validating/copying a hit needs no libc call and no argument spills.
 * Wide loads/stores are overlapped within [0, n) so every access stays inside
 * the exact path length, even when the caller's buffer has no slack. */
#if defined(CFS_SIMD_AVX2)
static inline int cfs_eq32_(const unsigned char* x, const unsigned char* y)
{
    const __m256i a = _mm256_loadu_si256((const __m256i*)(const void*)x);
    const __m256i b = _mm256_loadu_si256((const __m256i*)(const void*)y);
    return _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)) == -1;
}
static inline void cfs_copy32_(char* d, const char* s)
{
    _mm256_storeu_si256((__m256i*)(void*)d,
                        _mm256_loadu_si256((const __m256i*)(const void*)s));
}
#endif
#if defined(CFS_SIMD_SSE2)
static inline int cfs_eq16_(const unsigned char* x, const unsigned char* y)
{
    const __m128i a = _mm_loadu_si128((const __m128i*)(const void*)x);
    const __m128i b = _mm_loadu_si128((const __m128i*)(const void*)y);
    const __m128i eq = _mm_cmpeq_epi8(a, b);
#if defined(CFS_SIMD_SSE41)
    return _mm_testc_si128(eq, _mm_set1_epi8(-1)) != 0;
#else
    return _mm_movemask_epi8(eq) == 0xFFFF;
#endif
}
static inline void cfs_copy16_(char* d, const char* s)
{
    _mm_storeu_si128((__m128i*)(void*)d,
                     _mm_loadu_si128((const __m128i*)(const void*)s));
}
#endif
#if defined(CFS_SIMD_NEON)
static inline int cfs_neon_eq16_(const unsigned char* x, const unsigned char* y)
{
    const uint8x16_t a = vld1q_u8((const uint8_t*)(const void*)x);
    const uint8x16_t b = vld1q_u8((const uint8_t*)(const void*)y);
    return vminvq_u8(vceqq_u8(a, b)) != 0;
}
static inline void cfs_neon_copy16_(char* d, const char* s)
{
    vst1q_u8((uint8_t*)(void*)d, vld1q_u8((const uint8_t*)(const void*)s));
}
#endif

static inline int cfs_memeq_(const void* a, const void* b, size_t n)
{
    const unsigned char* x = (const unsigned char*)a;
    const unsigned char* y = (const unsigned char*)b;
    size_t i = 0;
#if defined(CFS_SIMD_AVX2)
    if (n >= 32) {
        for (; i + 32 <= n; i += 32)
            if (!cfs_eq32_(x + i, y + i)) return 0;
        if (i < n) return cfs_eq32_(x + n - 32, y + n - 32);
        return 1;
    }
#endif
#if defined(CFS_SIMD_SSE2)
    if (n >= 16) {
        for (; i + 16 <= n; i += 16)
            if (!cfs_eq16_(x + i, y + i)) return 0;
        if (i < n) return cfs_eq16_(x + n - 16, y + n - 16);
        return 1;
    }
#elif defined(CFS_SIMD_NEON)
    if (n >= 16) {
        for (; i + 16 <= n; i += 16)
            if (!cfs_neon_eq16_(x + i, y + i)) return 0;
        if (i < n) return cfs_neon_eq16_(x + n - 16, y + n - 16);
        return 1;
    }
#endif
#if defined(CFS_SIMD_AVX2) || defined(CFS_SIMD_SSE2) || defined(CFS_SIMD_NEON)
    if (n >= 8) {
        u64 u, v;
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
            u64 u, v;
            memcpy(&u, x + i, 8);
            memcpy(&v, y + i, 8);
            if (u != v) return 0;
        }
        if (i < n) {
            u64 u, v;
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

static inline void cfs_path_copy_(char* dst, const char* src, size_t n)
{
    size_t i = 0;
#if defined(CFS_SIMD_AVX2)
    if (n >= 32) {
        for (; i + 32 <= n; i += 32) cfs_copy32_(dst + i, src + i);
        if (i < n) cfs_copy32_(dst + n - 32, src + n - 32);
        return;
    }
#endif
#if defined(CFS_SIMD_SSE2)
    if (n >= 16) {
        for (; i + 16 <= n; i += 16) cfs_copy16_(dst + i, src + i);
        if (i < n) cfs_copy16_(dst + n - 16, src + n - 16);
        return;
    }
#elif defined(CFS_SIMD_NEON)
    if (n >= 16) {
        for (; i + 16 <= n; i += 16) cfs_neon_copy16_(dst + i, src + i);
        if (i < n) cfs_neon_copy16_(dst + n - 16, src + n - 16);
        return;
    }
#endif
#if defined(CFS_SIMD_AVX2) || defined(CFS_SIMD_SSE2) || defined(CFS_SIMD_NEON)
    if (n >= 8) {
        u64 w;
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
            u64 w;
            memcpy(&w, src + i, 8);
            memcpy(dst + i, &w, 8);
        }
        if (i < n) {
            u64 w;
            memcpy(&w, src + n - 8, 8);
            memcpy(dst + n - 8, &w, 8);
        }
        return;
    }
#endif
    for (; i < n; i++) dst[i] = src[i];
}

static inline int fs_prefix_is_readonly(const char* ps3_prefix)
{
    return strcmp(ps3_prefix, "/dev_bdvd/") == 0 ||
           strcmp(ps3_prefix, "/dev_flash/") == 0;
}

/* Positive stats are cached only for the two read-only mount prefixes above.
 * Checking the guest path first lets writable mounts skip the shared
 * stat-cache mutex entirely on every TLS miss. Length-aware so the common
 * non-/dev path pays one or two inline byte compares, never a strncmp call. */
static inline int fs_ps3_path_could_be_readonly(const char* p, size_t plen)
{
    if (plen < 9 || p[0] != '/' || p[1] != 'd') return 0;
    if (memcmp(p, "/dev_bdvd", 9) == 0) return 1;
    return plen >= 10 && memcmp(p, "/dev_flash", 10) == 0;
}

/* ps3_vfs_ps3game_fallback() only inspects paths containing PS3_GAME/ or
 * USRDIR/; skipping it otherwise avoids 1-2 wasted host stat() calls. */
static int fs_host_path_needs_fallback(const char* path)
{
    for (const char* p = path; *p; p++) {
        if (*p == '/' || *p == '\\') {
            if (p[1] == 'P' && (strncmp(p, "/PS3_GAME/", 10) == 0 || strncmp(p, "\\PS3_GAME\\", 10) == 0))
                return 1;
            if (p[1] == 'U' && (strncmp(p, "/USRDIR/", 8) == 0 || strncmp(p, "\\USRDIR\\", 8) == 0))
                return 1;
        }
    }
    return 0;
}

static inline void fs_bump_stat_gen(void)
{
#if defined(__GNUC__) || defined(__clang__)
    __atomic_add_fetch(&s_stat_gen_pub, 1u, __ATOMIC_ACQ_REL);
#elif defined(_MSC_VER)
    _InterlockedIncrement((volatile long*)&s_stat_gen_pub);
#else
    s_stat_gen_pub++;
#endif
}

static void add_path_mapping_locked(const char* ps3_prefix, const char* host_path)
{
    const size_t plen = strlen(ps3_prefix);
    const int is_ro = fs_prefix_is_readonly(ps3_prefix);

    /* Try to find existing mapping for this prefix */
    for (int i = 0; i < MAX_PATH_MAPPINGS; i++) {
        if (s_path_mappings[i].in_use &&
            s_path_mappings[i].ps3_prefix_len == plen &&
            strcmp(s_path_mappings[i].ps3_prefix, ps3_prefix) == 0) {
            strncpy(s_path_mappings[i].host_path, host_path, sizeof(s_path_mappings[i].host_path) - 1);
            s_path_mappings[i].host_path[sizeof(s_path_mappings[i].host_path) - 1] = '\0';
            s_path_mappings[i].host_path_len = strlen(s_path_mappings[i].host_path);
            s_path_mappings[i].is_readonly = is_ro;
            s_cfg_gen++;
            fs_bump_stat_gen();
            fs_publish_cfg_gen_locked();
            return;
        }
    }

    /* Add new mapping */
    for (int i = 0; i < MAX_PATH_MAPPINGS; i++) {
        if (!s_path_mappings[i].in_use) {
            s_path_mappings[i].in_use = 1;
            strncpy(s_path_mappings[i].ps3_prefix, ps3_prefix, sizeof(s_path_mappings[i].ps3_prefix) - 1);
            s_path_mappings[i].ps3_prefix[sizeof(s_path_mappings[i].ps3_prefix) - 1] = '\0';
            s_path_mappings[i].ps3_prefix_len = strlen(s_path_mappings[i].ps3_prefix);
            strncpy(s_path_mappings[i].host_path, host_path, sizeof(s_path_mappings[i].host_path) - 1);
            s_path_mappings[i].host_path[sizeof(s_path_mappings[i].host_path) - 1] = '\0';
            s_path_mappings[i].host_path_len = strlen(s_path_mappings[i].host_path);
            s_path_mappings[i].is_readonly = is_ro;
            s_cfg_gen++;
            fs_bump_stat_gen();
            fs_publish_cfg_gen_locked();
            return;
        }
    }
}

static void init_default_mappings_locked(void)
{
    if (s_mappings_initialized)
        return;
    s_mappings_initialized = 1;

    add_path_mapping_locked("/dev_hdd0/",   "gamedata/dev_hdd0/");
    add_path_mapping_locked("/dev_bdvd/",   "gamedata/dev_bdvd/");
    add_path_mapping_locked("/dev_flash/",  "gamedata/dev_flash/");
    add_path_mapping_locked("/app_home/",   "gamedata/app_home/");
    add_path_mapping_locked("/dev_usb000/", "gamedata/dev_usb/");
}

void cellfs_set_root_path(const char* root)
{
    if (!root) return;
    fs_lock();
    strncpy(s_root_path, root, sizeof(s_root_path) - 1);
    s_root_path[sizeof(s_root_path) - 1] = '\0';
    s_root_len = strlen(s_root_path);
    s_cfg_gen++;
    fs_bump_stat_gen();
    fs_publish_cfg_gen_locked();
    fs_unlock();
}

void cellfs_add_path_mapping(const char* ps3_prefix, const char* host_path)
{
    if (!ps3_prefix || !host_path) return;
    /* Establish the defaults FIRST. They were installed lazily on the first
     * translate_path, i.e. AFTER a port had registered its own mappings -- and
     * since adding an existing prefix overwrites it, the defaults silently
     * replaced the port's configuration for all five device roots. Tokyo
     * Jungle's /dev_hdd0 and /app_home mappings were both being discarded this
     * way. Seeding them here means an explicit mapping always wins. */
    fs_lock();
    init_default_mappings_locked();
    add_path_mapping_locked(ps3_prefix, host_path);
    fs_unlock();
}

/* Translate a PS3 path to a host path. Returns 0 on success, -1 if no mapping found.
 * Also exposed publicly as cellfs_translate_path() for use by other modules.
 *
 * Caching strategy:
 *   - Non-fallback paths (no /PS3_GAME/ or /USRDIR/): normalized join is pure
 *     string math and cached across all mounts (invalidated on root/mapping change).
 *   - Read-only mounts (/dev_bdvd/, /dev_flash/) with fallback: resolved path is
 *     cached when fallback runs, invalidated on root/mapping change or any mutating
 *     cellFs call.
 *   - Writable mounts with fallback: base normalized join is cached, while the
 *     existence probe runs fresh so newly created/patched files are never stale. */
static CFS_NOINLINE int translate_path_slow(const char* ps3_path, char* host_buf, size_t buf_size,
                                             u64 h, size_t plen, int* out_is_ro, int* out_needs_fb,
                                             int skip_fallback)
{
    const int cacheable = (plen < CELL_FS_MAX_FS_PATH_LENGTH);
    size_t best_len = 0;
    int is_ro = 0;
    u32 cfg_gen = 0;
    u32 stat_gen = 0;

    fs_lock();
    init_default_mappings_locked();
    cfg_gen = s_cfg_gen;
    stat_gen = CFS_LOAD_ACQ32(&s_stat_gen_pub);

    if (cacheable) {
        FsPathCacheEntry* e = &s_path_cache[h & (FS_PATH_CACHE_SIZE - 1)];
        if (e->valid && e->cfg_gen == cfg_gen && e->hash == h &&
            e->ps3_len == (u16)plen && cfs_memeq_(e->ps3_path, ps3_path, plen + 1)) {
            if (!e->fb_resolved || e->fb_gen == stat_gen) {
                if ((size_t)e->host_len + 1 <= buf_size) {
                    const u16 hlen = e->host_len;
                    memcpy(host_buf, e->host_path, (size_t)hlen + 1);
                    is_ro = e->is_readonly;
                    const int needs_fb = e->needs_fallback;
                    /* Seed a thread-local hot slot from the shared entry. Only
                     * fallback-resolved paths depend on stat_gen; base-path
                     * entries survive unrelated mutating cellFs calls. */
                    FsPathCacheEntry* t = &s_tls_path_cache[h & (FS_TLS_PATH_SLOTS - 1)];
                    t->hash           = h;
                    t->cfg_gen        = cfg_gen;
                    t->fb_gen         = e->fb_resolved ? stat_gen : 0;
                    t->ps3_len        = (u16)plen;
                    t->host_len       = hlen;
                    t->valid          = 1;
                    t->needs_fallback = (u8)needs_fb;
                    t->fb_resolved    = e->fb_resolved;
                    t->is_readonly    = (u8)is_ro;
                    memcpy(t->ps3_path, ps3_path, plen + 1);
                    memcpy(t->host_path, host_buf, (size_t)hlen + 1);
                    fs_unlock();
                    if (needs_fb && !skip_fallback) {
                        extern void ps3_vfs_ps3game_fallback(char* path, size_t cap);
                        ps3_vfs_ps3game_fallback(host_buf, buf_size);
                    }
                    if (out_is_ro) *out_is_ro = is_ro;
                    if (out_needs_fb) *out_needs_fb = needs_fb;
                    return 0;
                }
            }
        }
    }

    /* Find longest matching prefix using precomputed lengths */
    int best = -1;
    for (int i = 0; i < MAX_PATH_MAPPINGS; i++) {
        if (!s_path_mappings[i].in_use)
            continue;
        size_t mlen = s_path_mappings[i].ps3_prefix_len;
        if (mlen > best_len && plen >= mlen &&
            memcmp(ps3_path, s_path_mappings[i].ps3_prefix, mlen) == 0) {
            best = i;
            best_len = mlen;
            continue;
        }
        /* Every mapping prefix ends in '/', so a bare device root never matched
         * its own mapping: "/dev_hdd0" is not a prefix-match for "/dev_hdd0/".
         * Accept the prefix with its trailing slash removed. */
        if (mlen > 1 && s_path_mappings[i].ps3_prefix[mlen - 1] == '/' &&
            mlen - 1 > best_len && plen == mlen - 1 &&
            memcmp(ps3_path, s_path_mappings[i].ps3_prefix, mlen - 1) == 0) {
            best = i;
            best_len = mlen - 1;
        }
    }

    if (best < 0) {
        fs_unlock();
        return -1;
    }

    is_ro = s_path_mappings[best].is_readonly;
    const size_t root_len   = s_root_len;
    const size_t mapped_len = s_path_mappings[best].host_path_len;
#ifdef _WIN32
    const char sep = '\\';
#else
    const char sep = '/';
#endif
    /* Direct length-checked join: same byte-for-byte result as the Blood
     * canonicalizer (copy root + mapped + remainder, fold separators, trim
     * trailing separators), without the per-miss cross-module dispatch and
     * three extra strlen calls. Copy root+mapped straight into host_buf under
     * the lock (same work as the old stack snapshots) so the 2 KB snapshot
     * buffers and stack canary disappear; the remainder is appended after
     * unlock because guest_path is immutable caller memory. */
    size_t pos = 0;
    const size_t cap = buf_size - 1;
    size_t n = root_len < cap ? root_len : cap;
    memcpy(host_buf, s_root_path, n); pos += n;
    if (pos < cap) host_buf[pos++] = sep;
    n = mapped_len < (cap - pos) ? mapped_len : (cap - pos);
    memcpy(host_buf + pos, s_path_mappings[best].host_path, n); pos += n;
    fs_unlock();

    const char* remainder = ps3_path + best_len;
    const size_t rem_len  = plen - best_len;
    n = rem_len < (cap - pos) ? rem_len : (cap - pos);
    memcpy(host_buf + pos, remainder, n); pos += n;
    host_buf[pos] = '\0';

    /* A mapped path with an empty remainder ends in a separator ("…/dev_hdd0/"),
     * and stat() rejects that on Windows -- trim it. */
    while (pos > 1 && (host_buf[pos - 1] == '/' || host_buf[pos - 1] == '\\')) {
        host_buf[--pos] = '\0';
    }
    size_t hlen = pos;

    /* Normalize slashes (memchr skips the common already-normalized case). */
#ifdef _WIN32
    for (char* q = memchr(host_buf, '/', hlen); q; ) {
        *q = '\\';
        size_t rem = (size_t)(host_buf + hlen - q) - 1;
        q = rem ? memchr(q + 1, '/', rem) : NULL;
    }
#else
    for (char* q = memchr(host_buf, '\\', hlen); q; ) {
        *q = '/';
        size_t rem = (size_t)(host_buf + hlen - q) - 1;
        q = rem ? memchr(q + 1, '\\', rem) : NULL;
    }
#endif

    const int needs_fb = fs_host_path_needs_fallback(host_buf);
    int fb_resolved = 0;

    if (needs_fb && !skip_fallback) {
        extern void ps3_vfs_ps3game_fallback(char* path, size_t cap);
        ps3_vfs_ps3game_fallback(host_buf, buf_size);
        hlen = strlen(host_buf);
        if (is_ro) {
            /* Cache the fallback result only if the resolved target exists. */
            HOST_STAT_T hst;
            if (HOST_STAT(host_buf, &hst) == 0)
                fb_resolved = 1;
        }
    }
    if (cacheable && hlen < CELL_FS_MAX_FS_PATH_LENGTH && (!needs_fb || fb_resolved || !is_ro)) {
        const u8 needs_store = (u8)(fb_resolved ? 0 : needs_fb);
        fs_lock();
        if (s_cfg_gen == cfg_gen) {
            FsPathCacheEntry* e = &s_path_cache[h & (FS_PATH_CACHE_SIZE - 1)];
            e->hash           = h;
            e->cfg_gen        = cfg_gen;
            e->fb_gen         = stat_gen;
            e->ps3_len        = (u16)plen;
            e->host_len       = (u16)hlen;
            e->valid          = 1;
            e->needs_fallback = needs_store;
            e->fb_resolved    = (u8)fb_resolved;
            e->is_readonly    = (u8)is_ro;
            memcpy(e->ps3_path, ps3_path, plen + 1);
            memcpy(e->host_path, host_buf, hlen + 1);
        }
        fs_unlock();
        FsPathCacheEntry* t = &s_tls_path_cache[h & (FS_TLS_PATH_SLOTS - 1)];
        t->hash           = h;
        t->cfg_gen        = cfg_gen;
        t->fb_gen         = fb_resolved ? stat_gen : 0;
        t->ps3_len        = (u16)plen;
        t->host_len       = (u16)hlen;
        t->valid          = 1;
        t->needs_fallback = needs_store;
        t->fb_resolved    = (u8)fb_resolved;
        t->is_readonly    = (u8)is_ro;
        memcpy(t->ps3_path, ps3_path, plen + 1);
        memcpy(t->host_path, host_buf, hlen + 1);
    }

    if (out_is_ro) *out_is_ro = is_ro;
    if (out_needs_fb) *out_needs_fb = fb_resolved ? 0 : needs_fb;
    return 0;
}

/* Cold continuation for a cached hit that still needs the PS3_GAME/USRDIR
 * fallback probe. Kept out of line so the common hit has no call at all. */
static CFS_NOINLINE int cfs_translate_hit_fallback_(char* host_buf, size_t buf_size,
                                                     int* out_is_ro, int* out_needs_fb,
                                                     int is_ro, int needs_fb)
{
    extern void ps3_vfs_ps3game_fallback(char* path, size_t cap);
    ps3_vfs_ps3game_fallback(host_buf, buf_size);
    if (out_is_ro) *out_is_ro = is_ro;
    if (out_needs_fb) *out_needs_fb = needs_fb;
    return 0;
}

static int translate_path_ex_h(const char* ps3_path, char* host_buf, size_t buf_size,
                               int* out_is_ro, int* out_needs_fb, int skip_fallback,
                               u64 h, size_t plen)
{
    if (plen < CELL_FS_MAX_FS_PATH_LENGTH) {
        const u32 cfg_now = CFS_LOAD_ACQ32(&s_cfg_gen_pub);
        FsPathCacheEntry* t = &s_tls_path_cache[h & (FS_TLS_PATH_SLOTS - 1)];
        if (t->valid && t->cfg_gen == cfg_now &&
            t->hash == h && t->ps3_len == (u16)plen &&
            cfs_memeq_(t->ps3_path, ps3_path, plen + 1) &&
            (size_t)t->host_len + 1 <= buf_size &&
            (t->fb_gen == 0 || t->fb_gen == CFS_LOAD_ACQ32(&s_stat_gen_pub))) {
            cfs_path_copy_(host_buf, t->host_path, (size_t)t->host_len + 1);
            const int needs_fb = t->needs_fallback;
            const int is_ro = t->is_readonly;
            if (CFS_UNLIKELY(needs_fb && !skip_fallback))
                return cfs_translate_hit_fallback_(host_buf, buf_size,
                                                   out_is_ro, out_needs_fb,
                                                   is_ro, needs_fb);
            if (out_is_ro) *out_is_ro = is_ro;
            if (out_needs_fb) *out_needs_fb = needs_fb;
            return 0;
        }
    }
    return translate_path_slow(ps3_path, host_buf, buf_size, h, plen,
                               out_is_ro, out_needs_fb, skip_fallback);
}

static CFS_NOINLINE int translate_path_ex(const char* ps3_path, char* host_buf, size_t buf_size,
                             int* out_is_ro, int* out_needs_fb, int skip_fallback)
{
    if (!ps3_path || !host_buf || buf_size == 0)
        return -1;

    size_t plen = 0;
    const u64 h = fs_hash_path(ps3_path, &plen);
    return translate_path_ex_h(ps3_path, host_buf, buf_size,
                               out_is_ro, out_needs_fb, skip_fallback, h, plen);
}

static int translate_path(const char* ps3_path, char* host_buf, size_t buf_size)
{
    return translate_path_ex(ps3_path, host_buf, buf_size, NULL, NULL, 0);
}

/* Public wrapper for translate_path, usable by other modules (e.g. codec libs). */
/* Pointer parameters that come from the guest are GUEST addresses: the HLE ABI
 * adapter passes them straight through. Dereferencing one as a host char*
 * faults on whatever host address happens to share the number. cellFsOpen and
 * friends did exactly that -- it went unnoticed because titles that reach the
 * filesystem through the sys_fs SYSCALLS (which do translate) never exercise
 * these entry points. Tokyo Jungle's installer calls cellFsOpendir directly.
 *
 * cellfs_translate_path below stays a host-string API: other modules call it
 * with paths they built themselves. */
int cellfs_translate_path(const char* ps3_path, char* host_buf, size_t buf_size)
{
    return translate_path(ps3_path, host_buf, buf_size);
}

/* ---------------------------------------------------------------------------
 * Host stat -> CellFsStat conversion
 * -----------------------------------------------------------------------*/

/* CellFsStat is written into guest (big-endian) memory; byte-swap every
 * multi-byte field in place. The game reads st_size etc. via lwz/ld which
 * byte-swap, so a host-endian struct yields garbage (e.g. a 0x...00 size that
 * fails asset parsing). Call after filling the struct natively. */
static void cellfs_stat_to_be(CellFsStat* sb)
{
    sb->st_mode    = (s32)ps3_bswap32((u32)sb->st_mode);
    sb->st_uid     = (s32)ps3_bswap32((u32)sb->st_uid);
    sb->st_gid     = (s32)ps3_bswap32((u32)sb->st_gid);
    sb->st_atime   = (s64)ps3_bswap64((u64)sb->st_atime);
    sb->st_mtime   = (s64)ps3_bswap64((u64)sb->st_mtime);
    sb->st_ctime   = (s64)ps3_bswap64((u64)sb->st_ctime);
    sb->st_size    = ps3_bswap64(sb->st_size);
    sb->st_blksize = ps3_bswap64(sb->st_blksize);
}

static void fill_cellfs_stat(CellFsStat* sb, const HOST_STAT_T* hst)
{
    /* Every CellFsStat field is assigned below; the packed struct has no padding. */
#ifdef _WIN32
    if (hst->st_mode & _S_IFDIR)
        sb->st_mode = CELL_FS_S_IFDIR;
    else
        sb->st_mode = CELL_FS_S_IFREG;

    if (hst->st_mode & _S_IREAD)
        sb->st_mode |= CELL_FS_S_IRUSR | CELL_FS_S_IRGRP | CELL_FS_S_IROTH;
    if (hst->st_mode & _S_IWRITE)
        sb->st_mode |= CELL_FS_S_IWUSR | CELL_FS_S_IWGRP | CELL_FS_S_IWOTH;
    if (hst->st_mode & _S_IEXEC)
        sb->st_mode |= CELL_FS_S_IXUSR | CELL_FS_S_IXGRP | CELL_FS_S_IXOTH;
#else
    if (S_ISDIR(hst->st_mode))
        sb->st_mode = CELL_FS_S_IFDIR;
    else if (S_ISLNK(hst->st_mode))
        sb->st_mode = CELL_FS_S_IFLNK;
    else
        sb->st_mode = CELL_FS_S_IFREG;

    /* POSIX permission bits and the CellFsStat S_I* constants are the same
     * octal values (0400/0200/0100 ...), so all nine set/clear tests fold
     * into one mask instead of nine branches. */
    sb->st_mode |= (s32)((u32)hst->st_mode & 0777u);
#endif

    sb->st_uid   = 0;
    sb->st_gid   = 0;
#ifdef _WIN32
    sb->st_atime = (s64)hst->st_atime;
    sb->st_mtime = (s64)hst->st_mtime;
    sb->st_ctime = (s64)hst->st_ctime;
#elif defined(__APPLE__)
/* Darwin names the sub-second stat fields st_*timespec, not glibc's st_*tim. */
    sb->st_atime = (s64)hst->st_atimespec.tv_sec;
    sb->st_mtime = (s64)hst->st_mtimespec.tv_sec;
    sb->st_ctime = (s64)hst->st_ctimespec.tv_sec;
#else
    sb->st_atime = (s64)hst->st_atim.tv_sec;
    sb->st_mtime = (s64)hst->st_mtim.tv_sec;
    sb->st_ctime = (s64)hst->st_ctim.tv_sec;
#endif
    sb->st_size  = (u64)hst->st_size;
    sb->st_blksize = 4096;

    cellfs_stat_to_be(sb);
}

/* ---------------------------------------------------------------------------
 * Internal file/dir state
 * -----------------------------------------------------------------------*/

#define MAX_OPEN_FILES 256
#define MAX_OPEN_DIRS  64

enum {
    CFS_SLOT_INUSE  = 1u << 0,
    CFS_MOUNT_RO    = 1u << 1,   /* mount is read-only (stat-cache invalidation) */
    CFS_FD_RO       = 1u << 2,   /* opened with CELL_FS_O_RDONLY */
    CFS_POS_VALID   = 1u << 3,   /* pos is trustworthy for seek elision */
    CFS_STAT_VALID  = 1u << 4,   /* fstat_cache[slot] matches cached_gen */
};

/* One cache line per descriptor keeps the FILE*, tracked offset and flags in
 * a single line and avoids false sharing between concurrent I/O threads. */
typedef CFS_ALIGN64 union {
    struct {
        FILE*  host_fp;
        s64    pos;        /* logical stream offset, tracked for read-only fds */
        u32    cached_gen; /* stat generation of fstat_cache[fd] */
        u8     flags;
    };
    unsigned char _cfs_pad[64];
} FsFileSlot;

/* Full big-endian fstat result cached only for read-only descriptors.
 * fstat_cache is a separate array so the hot read/write slot stays one line. */
typedef struct {
    CellFsStat stat;
} FsFstatCacheEntry;
static FsFstatCacheEntry s_fstat_cache[MAX_OPEN_FILES];

typedef struct {
    int  in_use;
    size_t host_path_len;
    char host_path[CELL_FS_MAX_FS_PATH_LENGTH];
#ifdef _WIN32
    HANDLE           find_handle;
    WIN32_FIND_DATAA find_data;
    int              first_read;
    int              done;
#else
    DIR* host_dir;
#endif
} FsDirSlot;

static FsFileSlot s_files[MAX_OPEN_FILES];
static FsDirSlot  s_dirs[MAX_OPEN_DIRS];
static int        s_fd_alloc_hint = 3;

static inline FsFileSlot* cfs_file_slot(CellFsFd fd)
{
    if (CFS_UNLIKELY((u32)fd >= (u32)MAX_OPEN_FILES))
        return NULL;
    FsFileSlot* sf = &s_files[fd];
    return CFS_LIKELY(sf->flags & CFS_SLOT_INUSE) ? sf : NULL;
}

static CellFsFd alloc_fd(void)
{
    /* Skip 0,1,2 = stdin/out/err; start at the last-freed slot. */
    int start = s_fd_alloc_hint;
    if (start < 3 || start >= MAX_OPEN_FILES)
        start = 3;
    for (int i = start; i < MAX_OPEN_FILES; i++) {
        if (!(s_files[i].flags & CFS_SLOT_INUSE)) {
            s_files[i].flags = CFS_SLOT_INUSE;
            s_fd_alloc_hint = (i + 1 < MAX_OPEN_FILES) ? i + 1 : 3;
            return i;
        }
    }
    for (int i = 3; i < start; i++) {
        if (!(s_files[i].flags & CFS_SLOT_INUSE)) {
            s_files[i].flags = CFS_SLOT_INUSE;
            s_fd_alloc_hint = (i + 1 < MAX_OPEN_FILES) ? i + 1 : 3;
            return i;
        }
    }
    return -1;
}

static CellFsDir alloc_dir(void)
{
    for (int i = 0; i < MAX_OPEN_DIRS; i++) {
        if (!s_dirs[i].in_use) {
            memset(&s_dirs[i], 0, sizeof(FsDirSlot));
            s_dirs[i].in_use = 1;
            return i;
        }
    }
    return -1;
}

/* Build fopen mode string from PS3 flags */
static const char* flags_to_mode(s32 flags)
{
    int access  = flags & CELL_FS_O_ACCMODE;
    int create  = flags & CELL_FS_O_CREAT;
    int trunc   = flags & CELL_FS_O_TRUNC;
    int append  = flags & CELL_FS_O_APPEND;

    if (access == CELL_FS_O_RDONLY) {
        return "rb";
    } else if (access == CELL_FS_O_WRONLY) {
        if (append)       return "ab";
        if (create && trunc) return "wb";
        if (create)       return "wb";
        if (trunc)        return "wb";
        return "r+b";  /* write-only to existing file */
    } else { /* RDWR */
        if (append)       return "a+b";
        if (create && trunc) return "w+b";
        if (create)       return "a+b";  /* create if needed, don't truncate */
        if (trunc)        return "w+b";
        return "r+b";
    }
}

/* NID: 0x718BF5F8 */
typedef struct {
    char host_path[CELL_FS_MAX_FS_PATH_LENGTH];
    char host_path2[CELL_FS_MAX_FS_PATH_LENGTH];  /* rename destination */
#ifdef _WIN32
    char search_path[CELL_FS_MAX_FS_PATH_LENGTH];
#endif
    HOST_STAT_T host_st;   /* keeps stat/fstat off the stack (no canary) */
    int  is_ro;
} FsOpenScratch;
static CFS_THREAD_LOCAL FsOpenScratch s_open_scratch;

/* Recursively create directories for a path (like mkdir -p). Works in place
 * on the caller's thread-local path scratch and restores every byte, so no
 * 1 KB temporary (and no stack canary) is needed. */
static void ensure_parent_dirs(char* path)
{
    const size_t path_len = strlen(path);
    if (path_len == 0) return;

    /* Find last separator without a second full scan or strncpy zero-fill. */
    size_t i = path_len;
    while (i > 0 && path[i - 1] != '/' && path[i - 1] != '\\')
        i--;
    if (i == 0) return;
    const char sep_saved = path[i - 1];
    path[i - 1] = '\0';

    /* Fast path: parent directory already exists (1 stat instead of N mkdirs). */
    if (path[0] != '\0') {
        HOST_STAT_T* const st = &s_open_scratch.host_st;
        if (HOST_STAT(path, st) != 0) {
            /* Create each component */
            for (char* p = path; *p; p++) {
                if (*p == '/' || *p == '\\') {
                    if (p == path) continue;
                    char saved = *p;
                    *p = '\0';
                    HOST_MKDIR(path);
                    *p = saved;
                }
            }
            HOST_MKDIR(path);
        }
    }
    path[i - 1] = sep_saved;
}

/* ---------------------------------------------------------------------------
 * File operations
 * -----------------------------------------------------------------------*/

#ifdef _MSC_VER
static inline int cfs_fseek64(FILE* f, s64 off, int wh) { return _fseeki64(f, off, wh); }
static inline s64 cfs_ftell64(FILE* f) { return _ftelli64(f); }
#else
static inline int cfs_fseek64(FILE* f, s64 off, int wh) { return fseeko(f, (off_t)off, wh); }
static inline s64 cfs_ftell64(FILE* f) { return (s64)ftello(f); }
#endif

s32 cellFsOpen(const char* path, s32 flags, CellFsFd* fd, const void* arg, u64 size)
{
    (void)arg; (void)size;
    const char* gp = gpath(path);
    const u32 diag = cellfs_diag();
    if (CFS_UNLIKELY(diag != 0))
        cellfs_open_diag_slow_(gp, flags, diag);

    if (!path || !fd || !gp)
        return CELL_EFAULT;

    /* Per-thread scratch: open does not nest, so the 1 KB path buffer and
     * the is_ro out-param need not sit on the stack or arm a stack canary. */
    char* const host_path = s_open_scratch.host_path;
    s_open_scratch.is_ro = 0;
    if (translate_path_ex(gp, host_path, sizeof s_open_scratch.host_path,
                          &s_open_scratch.is_ro, NULL, 0) != 0) {
        /* gpath(), not the raw parameter: `path` is a GUEST address, and
         * printing it as a host string faults. */
        if (CFS_UNLIKELY(diag & CFS_DIAG_LOG))
            cellfs_open_nomap_diag_(gp);
        return (s32)CELL_ENOENT;
    }
    const int is_ro = s_open_scratch.is_ro;

    const int may_mutate = (flags & (CELL_FS_O_CREAT | CELL_FS_O_TRUNC)) != 0 ||
                           (flags & CELL_FS_O_ACCMODE) != CELL_FS_O_RDONLY;

    /* If creating, ensure parent directories exist */
    if (flags & CELL_FS_O_CREAT) {
        ensure_parent_dirs(host_path);
    }

    const char* mode = flags_to_mode(flags);
    FILE* fp = fopen(host_path, mode);

    /* If open for read failed and CREAT is set, try creating */
    if (!fp && (flags & CELL_FS_O_CREAT)) {
        fp = fopen(host_path, "w+b");
    }

    if (!fp) {
        int err = errno;
        if (CFS_UNLIKELY(diag & CFS_DIAG_LOG))
            cellfs_open_fail_diag_(host_path, mode, err);
        if (err == ENOENT) return (s32)CELL_ENOENT;
        if (err == EACCES) return (s32)CELL_EPERM;
        return (s32)CELL_ENOENT;
    }

    if (may_mutate && (is_ro || (flags & CELL_FS_O_TRUNC)))
        fs_bump_stat_gen();

    CellFsFd slot = alloc_fd();
    if (slot < 0) {
        fclose(fp);
        return CELL_FS_ERROR_EMFILE;
    }

    FsFileSlot* sf = &s_files[slot];
    const int fd_ro = (flags & CELL_FS_O_ACCMODE) == CELL_FS_O_RDONLY;
    u8 slot_flags = CFS_SLOT_INUSE;
    if (fd_ro) slot_flags |= (u8)(CFS_FD_RO | CFS_POS_VALID);
    if (is_ro) slot_flags |= CFS_MOUNT_RO;
    sf->host_fp    = fp;
    sf->pos        = 0;
    sf->cached_gen = 0;
    sf->flags      = slot_flags;

    *(CellFsFd*)gptr(fd) = (CellFsFd)ps3_bswap32((u32)slot);   /* guest reads the fd big-endian */
    if (CFS_UNLIKELY(diag & CFS_DIAG_LOG))
        cellfs_open_ok_diag_(slot, host_path);
    return CELL_OK;
}

/* NID: 0x4D5FF8E2 */
s32 cellFsClose(CellFsFd fd)
{
    if (CFS_UNLIKELY(cellfs_diag() != 0))
        cellfs_close_diag_(fd);

    FsFileSlot* sf = cfs_file_slot(fd);
    if (!sf)
        return CELL_FS_ERROR_EBADF;

    if (sf->host_fp) {
        fclose(sf->host_fp);
        sf->host_fp = NULL;
    }
    sf->flags = 0;
    if (fd < s_fd_alloc_hint) s_fd_alloc_hint = fd;

    return CELL_OK;
}

/* NID: 0xBABF9143 */
s32 cellFsRead(CellFsFd fd, void* buf, u64 nbytes, u64* nread)
{
    FsFileSlot* sf = cfs_file_slot(fd);
    if (!sf)
        return CELL_FS_ERROR_EBADF;

    if (!buf)
        return CELL_EFAULT;

    u64 bytes_read = 0;
    void* hbuf = gptr(buf);

    if (CFS_LIKELY(sf->host_fp)) {
        /* gptr(buf): the DATA buffer is a guest address like every other
         * pointer parameter. The nread out-param below was already translated,
         * which made this look handled -- but the file contents were being read
         * to a raw guest address interpreted as a host one, so nothing the
         * title loaded ever landed in guest memory. */
        bytes_read = (u64)fread(hbuf, 1, (size_t)nbytes, sf->host_fp);
        if (bytes_read > 0) {
            extern void rsx_watch_on_write(uint32_t, uint32_t);
            rsx_watch_on_write((uint32_t)(uintptr_t)buf, (uint32_t)bytes_read);
        }
        if (sf->flags & CFS_FD_RO)
            sf->pos += (s64)bytes_read;
    }

    if (CFS_UNLIKELY(cellfs_diag() & CFS_DIAG_LOG))
        cellfs_read_diag_slow_(fd, buf, nbytes, bytes_read);

    if (nread)
        *(u64*)gptr(nread) = ps3_bswap64(bytes_read);

    return CELL_OK;
}

/* NID: 0x1E9B6714 */
s32 cellFsWrite(CellFsFd fd, const void* buf, u64 nbytes, u64* nwrite)
{
    FsFileSlot* sf = cfs_file_slot(fd);
    if (!sf)
        return CELL_FS_ERROR_EBADF;

    if (!buf)
        return CELL_EFAULT;

    u64 bytes_written = 0;
    void* hbuf = gptr((void*)buf);

    if (CFS_LIKELY(sf->host_fp)) {
        bytes_written = (u64)fwrite(hbuf, 1, (size_t)nbytes, sf->host_fp);
        fflush(sf->host_fp);
        const u8 flags = sf->flags;
        if (flags & CFS_FD_RO)
            sf->pos += (s64)bytes_written;
        if (bytes_written > 0)
            fs_bump_stat_gen();
    }

    if (nwrite)
        *(u64*)gptr(nwrite) = ps3_bswap64(bytes_written);

    return CELL_OK;
}

/* NID: 0xA397D042 */
s32 cellFsLseek(CellFsFd fd, s64 offset, s32 whence, u64* pos)
{
    FsFileSlot* sf = cfs_file_slot(fd);
    if (!sf)
        return CELL_FS_ERROR_EBADF;

    if (CFS_LIKELY(sf->host_fp)) {
        const u8 flags = sf->flags;
        const int fd_ro = (flags & CFS_FD_RO) != 0;
        int pos_valid = (flags & CFS_POS_VALID) != 0;
        s64 cur = 0;
        if (fd_ro) {
            int have_abs = 0;
            s64 abs_off = 0;
            if (whence == CELL_FS_SEEK_SET) {
                abs_off = offset;
                have_abs = 1;
            } else if (whence == CELL_FS_SEEK_CUR && pos_valid) {
                abs_off = sf->pos + offset;
                have_abs = 1;
            }
            if (have_abs) {
                if (pos_valid && abs_off == sf->pos) {
                    cur = abs_off;
                    if (pos) *(u64*)gptr(pos) = ps3_bswap64((u64)cur);
                    return CELL_OK;
                }
                if (cfs_fseek64(sf->host_fp, abs_off, SEEK_SET) == 0) {
                    sf->pos = abs_off;
                    sf->flags = (u8)(flags | CFS_POS_VALID);
                    cur = abs_off;
                } else {
                    cur = cfs_ftell64(sf->host_fp);
                    sf->flags = (u8)(flags & ~CFS_POS_VALID);
                }
                if (pos) *(u64*)gptr(pos) = ps3_bswap64((u64)cur);
                return CELL_OK;
            }
        }
        int host_whence = SEEK_SET;
        if (whence == CELL_FS_SEEK_CUR) host_whence = SEEK_CUR;
        if (whence == CELL_FS_SEEK_END) host_whence = SEEK_END;
        int rc = cfs_fseek64(sf->host_fp, offset, host_whence);
        if (fd_ro) {
            cur = cfs_ftell64(sf->host_fp);
            if (cur >= 0) { sf->pos = cur; sf->flags = (u8)(flags | CFS_POS_VALID); }
            else sf->flags = (u8)(flags & ~CFS_POS_VALID);
        } else if (pos) {
            if (rc == 0 && whence == CELL_FS_SEEK_SET) cur = offset;
            else cur = cfs_ftell64(sf->host_fp);
        }
        if (pos)
            *(u64*)gptr(pos) = ps3_bswap64((u64)cur);
    } else {
        if (pos)
            *(u64*)gptr(pos) = 0;
    }

    return CELL_OK;
}

/* Cold fstat path: host syscall, stat conversion, read-only cache fill and
 * fallback. Kept out of line so the cached read-only hit has no HOST_STAT_T
 * stack frame or stack canary. */
static CFS_NOINLINE s32 cellfs_fstat_slow_(CellFsFd fd, FsFileSlot* sf,
                                           CellFsStat* sbh, u8 flags)
{
    const int fd_ro = (flags & CFS_FD_RO) != 0;
    const u32 gen_now = fd_ro ? CFS_LOAD_ACQ32(&s_stat_gen_pub) : 0;
    HOST_STAT_T* const hst = &s_open_scratch.host_st;
#ifdef _WIN32
    int file_no = _fileno(sf->host_fp);
    if (HOST_FSTAT(file_no, hst) == 0) {
        CellFsStat tmp;
        fill_cellfs_stat(&tmp, hst);
        memcpy(sbh, &tmp, sizeof(tmp));
        if (fd_ro && CFS_LOAD_ACQ32(&s_stat_gen_pub) == gen_now) {
            s_fstat_cache[fd].stat = tmp;
            sf->cached_gen = gen_now;
            sf->flags = (u8)(flags | CFS_STAT_VALID);
        }
        return CELL_OK;
    }
#else
    int file_no = fileno(sf->host_fp);
    if (HOST_FSTAT(file_no, hst) == 0) {
        CellFsStat tmp;
        fill_cellfs_stat(&tmp, hst);
        memcpy(sbh, &tmp, sizeof(tmp));
        if (fd_ro && CFS_LOAD_ACQ32(&s_stat_gen_pub) == gen_now) {
            s_fstat_cache[fd].stat = tmp;
            sf->cached_gen = gen_now;
            sf->flags = (u8)(flags | CFS_STAT_VALID);
        }
        return CELL_OK;
    }
#endif
    memset(sbh, 0, sizeof(CellFsStat));
    sbh->st_mode = CELL_FS_S_IFREG | CELL_FS_S_IRUSR | CELL_FS_S_IWUSR;
    sbh->st_blksize = 4096;
    cellfs_stat_to_be(sbh);
    return CELL_OK;
}

/* NID: 0xEF3BBD5A */
s32 cellFsFstat(CellFsFd fd, CellFsStat* sb)
{
    if (CFS_UNLIKELY(cellfs_diag() & CFS_DIAG_LOG))
        cellfs_fstat_diag_log_(fd);

    FsFileSlot* sf = cfs_file_slot(fd);
    if (!sf)
        return CELL_FS_ERROR_EBADF;
    if (!sb)
        return CELL_EFAULT;

    /* `sb` is a guest address; work through the host alias. */
    CellFsStat* sbh = (CellFsStat*)gptr(sb);
    if (!sbh) return CELL_EFAULT;

    if (CFS_LIKELY(sf->host_fp)) {
        const u8 flags = sf->flags;
        if ((flags & (CFS_FD_RO | CFS_STAT_VALID)) == (CFS_FD_RO | CFS_STAT_VALID)) {
            const u32 gen_now = CFS_LOAD_ACQ32(&s_stat_gen_pub);
            if (sf->cached_gen == gen_now) {
                memcpy(sbh, &s_fstat_cache[fd].stat, sizeof(CellFsStat));
                return CELL_OK;
            }
        }
        return cellfs_fstat_slow_(fd, sf, sbh, flags);
    }

    /* Fallback */
    memset(sbh, 0, sizeof(CellFsStat));
    sbh->st_mode = CELL_FS_S_IFREG | CELL_FS_S_IRUSR | CELL_FS_S_IWUSR;
    sbh->st_blksize = 4096;
    cellfs_stat_to_be(sbh);
    return CELL_OK;
}

/* Cold stat path: shared read-only cache lookup, guest path translation,
 * host stat, fallback and cache fill. Out of line so the TLS cache hit does
 * not reserve a 1 KB host-path frame or its stack canary. */
static CFS_NOINLINE s32 cellfs_stat_slow_(const char* gp, CellFsStat* dst,
                                          size_t plen, u64 h, int cacheable)
{
    u32 cfg_gen = 0, stat_gen = 0;
    if (cacheable) {
        /* Positive stats are only ever stored for the read-only mounts, so
         * writable mounts skip the shared cache lock on every TLS miss. */
        if (fs_ps3_path_could_be_readonly(gp, plen)) {
            fs_lock();
            init_default_mappings_locked();
            cfg_gen  = s_cfg_gen;
            stat_gen = CFS_LOAD_ACQ32(&s_stat_gen_pub);
            FsStatCacheEntry* se = &s_stat_cache[h & (FS_STAT_CACHE_SIZE - 1)];
            if (se->valid && se->cfg_gen == cfg_gen && se->stat_gen == stat_gen &&
                se->hash == h && se->ps3_len == (u16)plen &&
                cfs_memeq_(se->ps3_path, gp, plen + 1)) {
                memcpy(dst, &se->stat, sizeof(CellFsStat));
                FsStatCacheEntry* ts = &s_tls_stat_cache[h & (FS_TLS_STAT_SLOTS - 1)];
                ts->hash     = h;
                ts->cfg_gen  = cfg_gen;
                ts->stat_gen = stat_gen;
                ts->ps3_len  = (u16)plen;
                ts->valid    = 1;
                ts->stat     = se->stat;
                memcpy(ts->ps3_path, gp, plen + 1);
                fs_unlock();
                return CELL_OK;
            }
            fs_unlock();
        }
    }

    char* const host_path = s_open_scratch.host_path;
    int is_ro = 0, needs_fb = 0;
    if (translate_path_ex_h(gp, host_path, sizeof s_open_scratch.host_path, &is_ro, &needs_fb, 1,
                            h, plen) != 0)
        return (s32)CELL_ENOENT;

    HOST_STAT_T* const hst = &s_open_scratch.host_st;
    if (HOST_STAT(host_path, hst) != 0) {
        if (needs_fb) {
            extern void ps3_vfs_ps3game_fallback(char* path, size_t cap);
            ps3_vfs_ps3game_fallback(host_path, sizeof s_open_scratch.host_path);
        }
        if (!needs_fb || HOST_STAT(host_path, hst) != 0) {
            if (CFS_UNLIKELY(cellfs_diag() & CFS_DIAG_LOG))
                cellfs_stat_fail_diag_(host_path, errno);
            return (s32)CELL_ENOENT;
        }
    }

    /* Fill a host-local struct, then copy into guest memory: `sb` is a guest
     * address, so fill_cellfs_stat writing through it directly faults. */
    CellFsStat tmp;
    fill_cellfs_stat(&tmp, hst);
    memcpy(dst, &tmp, sizeof(tmp));

    /* Cache positive stats strictly for read-only mounts (/dev_bdvd/, /dev_flash/). */
    if (cacheable && is_ro) {
        fs_lock();
        if (s_cfg_gen == cfg_gen &&
            CFS_LOAD_ACQ32(&s_stat_gen_pub) == stat_gen) {
            FsStatCacheEntry* se = &s_stat_cache[h & (FS_STAT_CACHE_SIZE - 1)];
            se->hash     = h;
            se->cfg_gen  = cfg_gen;
            se->stat_gen = stat_gen;
            se->ps3_len  = (u16)plen;
            se->valid    = 1;
            se->stat     = tmp;
            memcpy(se->ps3_path, gp, plen + 1);
        }
        fs_unlock();
        FsStatCacheEntry* ts = &s_tls_stat_cache[h & (FS_TLS_STAT_SLOTS - 1)];
        ts->hash     = h;
        ts->cfg_gen  = cfg_gen;
        ts->stat_gen = stat_gen;
        ts->ps3_len  = (u16)plen;
        ts->valid    = 1;
        ts->stat     = tmp;
        memcpy(ts->ps3_path, gp, plen + 1);
    }
    return CELL_OK;
}

/* NID: 0x2CB51F0D */
s32 cellFsStat(const char* path, CellFsStat* sb)
{
    const char* gp = gpath(path);
    if (CFS_UNLIKELY(cellfs_diag() & CFS_DIAG_LOG))
        cellfs_stat_diag_log_(gp);

    CellFsStat* dst = (CellFsStat*)gptr(sb);
    if (!path || !sb || !gp || !dst)
        return CELL_EFAULT;

    size_t plen = 0;
    const u64 h = fs_hash_path(gp, &plen);
    const int cacheable = (plen < CELL_FS_MAX_FS_PATH_LENGTH);

    if (cacheable) {
        const u32 cfg_now = CFS_LOAD_ACQ32(&s_cfg_gen_pub);
        const u32 stat_now = CFS_LOAD_ACQ32(&s_stat_gen_pub);
        FsStatCacheEntry* ts = &s_tls_stat_cache[h & (FS_TLS_STAT_SLOTS - 1)];
        if (CFS_LIKELY(ts->valid && ts->cfg_gen == cfg_now && ts->stat_gen == stat_now &&
            ts->hash == h && ts->ps3_len == (u16)plen &&
            cfs_memeq_(ts->ps3_path, gp, plen + 1))) {
            memcpy(dst, &ts->stat, sizeof(CellFsStat));
            return CELL_OK;
        }
    }

    return cellfs_stat_slow_(gp, dst, plen, h, cacheable);
}

/* NID: 0x6D3BB15B */
s32 cellFsTruncate(const char* path, u64 size)
{
    const char* gp = gpath(path);
    if (CFS_UNLIKELY(cellfs_diag() & CFS_DIAG_LOG))
        cellfs_truncate_diag_(gp, size);

    if (!path)
        return CELL_EFAULT;

    char* const host_path = s_open_scratch.host_path;
    if (translate_path(gp, host_path, sizeof s_open_scratch.host_path) != 0)
        return (s32)CELL_ENOENT;

#ifdef _WIN32
    HANDLE hFile = CreateFileA(host_path, GENERIC_WRITE, 0, NULL,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFile == INVALID_HANDLE_VALUE)
        return (s32)CELL_ENOENT;

    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)size;
    SetFilePointerEx(hFile, li, NULL, FILE_BEGIN);
    SetEndOfFile(hFile);
    CloseHandle(hFile);
#else
    if (truncate(host_path, (off_t)size) != 0)
        return (s32)CELL_ENOENT;
#endif

    fs_bump_stat_gen();
    return CELL_OK;
}

/* NID: 0x82D3AB53 */
s32 cellFsFtruncate(CellFsFd fd, u64 size)
{
    if (CFS_UNLIKELY(cellfs_diag() & CFS_DIAG_LOG))
        cellfs_ftruncate_diag_(fd, size);

    FsFileSlot* sf = cfs_file_slot(fd);
    if (!sf)
        return CELL_FS_ERROR_EBADF;

    if (sf->host_fp) {
        fflush(sf->host_fp);
#ifdef _WIN32
        int file_no = _fileno(sf->host_fp);
        _chsize_s(file_no, (long long)size);
#else
        int file_no = fileno(sf->host_fp);
        if (ftruncate(file_no, (off_t)size) != 0) {
            /* Best-effort, matching the historical behaviour. */
        }
#endif
        fs_bump_stat_gen();
    }

    return CELL_OK;
}

/* NID: 0xC1C507E7 */
s32 cellFsGetBlockSize(const char* path, u64* sector_size, u64* block_size)
{
    if (CFS_UNLIKELY(cellfs_diag() & CFS_DIAG_LOG))
        cellfs_getblocksize_diag_(gpath(path));

    if (!path)
        return CELL_EFAULT;

    if (sector_size) vm_write64((u32)(uintptr_t)sector_size, 512);
    if (block_size)  vm_write64((u32)(uintptr_t)block_size, 4096);

    return CELL_OK;
}

/* NID: 0x2C2C5F71 */
s32 cellFsGetFreeSize(const char* path, u32* block_size, u64* free_block_count)
{
    const char* gp = gpath(path);
    if (CFS_UNLIKELY(cellfs_diag() & CFS_DIAG_LOG))
        cellfs_getfreesize_diag_(gp);

    if (!path)
        return CELL_EFAULT;

    if (block_size) vm_write32((u32)(uintptr_t)block_size, 4096);

    /* Report ~1GB free by default */
    u64 free_blocks = (u64)(1024ULL * 1024 * 1024 / 4096);

#ifdef _WIN32
    {
        char host_path[CELL_FS_MAX_FS_PATH_LENGTH];
        if (translate_path(gp, host_path, sizeof(host_path)) == 0) {
            ULARGE_INTEGER free_bytes;
            if (GetDiskFreeSpaceExA(host_path, &free_bytes, NULL, NULL)) {
                free_blocks = (u64)(free_bytes.QuadPart / 4096);
            }
        }
    }
#endif

    if (free_block_count) vm_write64((u32)(uintptr_t)free_block_count, free_blocks);

    return CELL_OK;
}

/* NID: 0x3F61245C */
s32 cellFsChmod(const char* path, s32 mode)
{
    if (CFS_UNLIKELY(cellfs_diag() & CFS_DIAG_LOG))
        cellfs_chmod_diag_(gpath(path), mode);

    if (!path)
        return CELL_EFAULT;

    /* On host we mostly ignore PS3 permission bits; just succeed */
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Directory operations
 * -----------------------------------------------------------------------*/

/* NID: 0x5C74903D */
s32 cellFsOpendir(const char* path, CellFsDir* fd)
{
    const char* gp = gpath(path);
    const u32 diag = cellfs_diag();
    if (CFS_UNLIKELY(diag & CFS_DIAG_LOG))
        cellfs_opendir_diag_(gp);

    if (!path || !fd)
        return CELL_EFAULT;

    /* Per-thread open scratch: opendir does not nest into open, and the
     * host path is copied into s_dirs[slot] before this call returns, so the
     * 1 KB path need not sit on the stack or arm a stack canary. */
    char* const host_path = s_open_scratch.host_path;
    if (translate_path(gp, host_path, sizeof s_open_scratch.host_path) != 0)
        return (s32)CELL_ENOENT;

    CellFsDir slot = alloc_dir();
    if (slot < 0)
        return CELL_FS_ERROR_EMFILE;

    {
        size_t hplen = strlen(host_path);
        if (hplen >= CELL_FS_MAX_FS_PATH_LENGTH) hplen = CELL_FS_MAX_FS_PATH_LENGTH - 1;
        memcpy(s_dirs[slot].host_path, host_path, hplen);
        s_dirs[slot].host_path[hplen] = '\0';
        s_dirs[slot].host_path_len = hplen;
    }

#ifdef _WIN32
    {
        char* const search_path = s_open_scratch.search_path;
        snprintf(search_path, CELL_FS_MAX_FS_PATH_LENGTH, "%s\\*", host_path);
        s_dirs[slot].find_handle = FindFirstFileA(search_path, &s_dirs[slot].find_data);
        if (s_dirs[slot].find_handle == INVALID_HANDLE_VALUE) {
            s_dirs[slot].in_use = 0;
            if (CFS_UNLIKELY(diag & CFS_DIAG_LOG))
                cellfs_opendir_fail_diag_(search_path);
            return (s32)CELL_ENOENT;
        }
        s_dirs[slot].first_read = 1;
        s_dirs[slot].done = 0;
    }
#else
    s_dirs[slot].host_dir = opendir(host_path);
    if (!s_dirs[slot].host_dir) {
        const int err = errno;
        s_dirs[slot].in_use = 0;
        if (CFS_UNLIKELY(diag & CFS_DIAG_LOG))
            cellfs_opendir_fail_diag_(host_path, err);
        return (s32)CELL_ENOENT;
    }
#endif

    *(CellFsDir*)gptr(fd) = (CellFsDir)ps3_bswap32((u32)slot);   /* guest reads the dir fd big-endian */
    if (CFS_UNLIKELY(diag & CFS_DIAG_LOG))
        cellfs_opendir_ok_diag_(slot, host_path);
    return CELL_OK;
}

#ifndef _WIN32
/* Cold dirent type probe for filesystems that report DT_UNKNOWN. Kept out of
 * line so the common DT_DIR/DT_REG readdir path reserves no 1 KB path buffer
 * or stack canary. */
static CFS_NOINLINE u8 cellfs_dirent_type_stat_(CellFsDir fd, const char* name,
                                                size_t name_len)
{
    char full_path[CELL_FS_MAX_FS_PATH_LENGTH];
    size_t hp_len = s_dirs[fd].host_path_len;
    if (hp_len > sizeof(full_path) - 2) hp_len = sizeof(full_path) - 2;
    memcpy(full_path, s_dirs[fd].host_path, hp_len);
    size_t fp_len = hp_len;
    full_path[fp_len++] = '/';
    size_t copy = name_len;
    if (copy > sizeof(full_path) - 1 - fp_len) copy = sizeof(full_path) - 1 - fp_len;
    memcpy(full_path + fp_len, name, copy);
    full_path[fp_len + copy] = '\0';
    HOST_STAT_T hst;
    if (HOST_STAT(full_path, &hst) == 0 && (hst.st_mode & S_IFDIR))
        return CELL_FS_TYPE_DIRECTORY;
    return CELL_FS_TYPE_REGULAR;
}
#endif

/* d_type and d_namlen are adjacent bytes at offset 0 of the packed ABI
 * struct; one 16-bit store updates both without assuming host endianness. */
static inline void cellfs_store_dirent_hdr(CellFsDirent* ent, u8 type, u8 namelen)
{
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    u16 hdr = (u16)(((u16)type << 8) | namelen);
#else
    u16 hdr = (u16)(type | ((u16)namelen << 8));
#endif
    memcpy(ent, &hdr, sizeof hdr);
}

/* NID: 0x9F951810 */
s32 cellFsReaddir(CellFsDir fd, CellFsDirent* entry, u64* nread)
{
    if ((u32)fd >= (u32)MAX_OPEN_DIRS || !s_dirs[fd].in_use)
        return CELL_FS_ERROR_EBADF;

    if (!entry || !nread)
        return CELL_EFAULT;

    /* Guest struct pointer: write the fields through the host alias. */
    CellFsDirent* ent = (CellFsDirent*)gptr(entry);
    if (!ent) return CELL_EFAULT;

#ifdef _WIN32
    if (s_dirs[fd].done) {
        *(u64*)gptr(nread) = 0;
        return CELL_OK;
    }

    if (!s_dirs[fd].first_read) {
        if (!FindNextFileA(s_dirs[fd].find_handle, &s_dirs[fd].find_data)) {
            s_dirs[fd].done = 1;
            *(u64*)gptr(nread) = 0;
            return CELL_OK;
        }
    }
    s_dirs[fd].first_read = 0;

    {
        const u8 dtype = (s_dirs[fd].find_data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
            ? CELL_FS_TYPE_DIRECTORY : CELL_FS_TYPE_REGULAR;
        size_t nl = strlen(s_dirs[fd].find_data.cFileName);
        if (nl > CELL_FS_MAX_FS_FILE_NAME_LENGTH - 1)
            nl = CELL_FS_MAX_FS_FILE_NAME_LENGTH - 1;
        memcpy(ent->d_name, s_dirs[fd].find_data.cFileName, nl);
        memset(ent->d_name + nl, 0, CELL_FS_MAX_FS_FILE_NAME_LENGTH - nl);
        cellfs_store_dirent_hdr(ent, dtype, (u8)nl);
    }

    *(u64*)gptr(nread) = ps3_bswap64(sizeof(CellFsDirent));
#else
    struct dirent* de = readdir(s_dirs[fd].host_dir);
    if (!de) {
        *(u64*)gptr(nread) = 0;
        return CELL_OK;
    }

    size_t nl = strlen(de->d_name);
    const size_t name_len = nl;
    u8 dtype;
#if defined(DT_DIR) && defined(DT_REG)
    if (de->d_type == DT_DIR) {
        dtype = CELL_FS_TYPE_DIRECTORY;
    } else if (de->d_type == DT_REG) {
        dtype = CELL_FS_TYPE_REGULAR;
    } else
#endif
    {
        dtype = cellfs_dirent_type_stat_(fd, de->d_name, name_len);
    }
    {
        if (nl > CELL_FS_MAX_FS_FILE_NAME_LENGTH - 1)
            nl = CELL_FS_MAX_FS_FILE_NAME_LENGTH - 1;
        memcpy(ent->d_name, de->d_name, nl);
        memset(ent->d_name + nl, 0, CELL_FS_MAX_FS_FILE_NAME_LENGTH - nl);
        cellfs_store_dirent_hdr(ent, dtype, (u8)nl);
    }

    *(u64*)gptr(nread) = ps3_bswap64(sizeof(CellFsDirent));
#endif

    return CELL_OK;
}

/* NID: 0xFF42DCC3 */
s32 cellFsClosedir(CellFsDir fd)
{
    if (CFS_UNLIKELY(cellfs_diag() & CFS_DIAG_LOG))
        cellfs_closedir_diag_(fd);

    if (fd < 0 || fd >= MAX_OPEN_DIRS || !s_dirs[fd].in_use)
        return CELL_FS_ERROR_EBADF;

#ifdef _WIN32
    if (s_dirs[fd].find_handle != INVALID_HANDLE_VALUE) {
        FindClose(s_dirs[fd].find_handle);
        s_dirs[fd].find_handle = INVALID_HANDLE_VALUE;
    }
#else
    if (s_dirs[fd].host_dir) {
        closedir(s_dirs[fd].host_dir);
        s_dirs[fd].host_dir = NULL;
    }
#endif

    s_dirs[fd].in_use = 0;
    return CELL_OK;
}

/* NID: 0x7C1B2FCC */
s32 cellFsMkdir(const char* path, s32 mode)
{
    const char* gp = gpath(path);
    const u32 diag = cellfs_diag();
    if (CFS_UNLIKELY(diag & CFS_DIAG_LOG))
        cellfs_mkdir_diag_(gp, mode);

    if (!path)
        return CELL_EFAULT;

    char* const host_path = s_open_scratch.host_path;
    if (translate_path(gp, host_path, sizeof s_open_scratch.host_path) != 0)
        return (s32)CELL_ENOENT;

    ensure_parent_dirs(host_path);

    int ret = HOST_MKDIR(host_path);
    if (ret != 0 && errno != EEXIST) {
        const int err = errno;
        if (CFS_UNLIKELY(diag & CFS_DIAG_LOG))
            cellfs_mkdir_fail_diag_(host_path, err);
        return (s32)CELL_ENOENT;
    }
    if (ret != 0 && errno == EEXIST) {
        return (s32)CELL_EEXIST;
    }

    fs_bump_stat_gen();
    return CELL_OK;
}

/* NID: 0xE3F6F665 */
s32 cellFsRename(const char* from, const char* to)
{
    const char* gfrom = gpath(from);
    const char* gto   = gpath(to);
    const u32 diag = cellfs_diag();
    if (CFS_UNLIKELY(diag & CFS_DIAG_LOG))
        cellfs_rename_diag_(gfrom, gto);

    if (!from || !to || !gfrom || !gto)
        return CELL_EFAULT;

    char* const host_from = s_open_scratch.host_path;
    char* const host_to   = s_open_scratch.host_path2;

    if (translate_path(gfrom, host_from, sizeof s_open_scratch.host_path) != 0)
        return (s32)CELL_ENOENT;
    if (translate_path(gto, host_to, sizeof s_open_scratch.host_path2) != 0)
        return (s32)CELL_ENOENT;

    ensure_parent_dirs(host_to);

    if (rename(host_from, host_to) != 0) {
        const int err = errno;
        if (CFS_UNLIKELY(diag & CFS_DIAG_LOG))
            cellfs_rename_fail_diag_(host_from, host_to, err);
        return (s32)CELL_ENOENT;
    }

    fs_bump_stat_gen();
    return CELL_OK;
}

/* NID: 0x196CE171 */
s32 cellFsUnlink(const char* path)
{
    const char* gp = gpath(path);
    const u32 diag = cellfs_diag();
    if (CFS_UNLIKELY(diag & CFS_DIAG_LOG))
        cellfs_unlink_diag_(gp);

    if (!path || !gp)
        return CELL_EFAULT;

    char* const host_path = s_open_scratch.host_path;
    if (translate_path(gp, host_path, sizeof s_open_scratch.host_path) != 0)
        return (s32)CELL_ENOENT;

    if (remove(host_path) != 0) {
        const int err = errno;
        if (CFS_UNLIKELY(diag & CFS_DIAG_LOG))
            cellfs_unlink_fail_diag_(host_path, err);
        return (s32)CELL_ENOENT;
    }

    fs_bump_stat_gen();
    return CELL_OK;
}
