/* spu_workload.c — SPU workload / task dispatch registry (see spu_workload.h).
 *
 * Maps a registered SPU image (by FNV-1a-64 content fingerprint) to its
 * pre-lifted native entry, loads the image into a 256 KB local store, and runs
 * it with the SPURS task ABI. cellSpurs's AddWorkload/CreateTask call
 * spu_workload_dispatch(); the registry is populated by the title's lifted set.
 */
#include "../../libs/video/rsx_getenv_cache.h"   /* cached getenv(): SPU hot paths called getenv per PM run (2026-10-04) */
#include "spu_workload.h"
#include "spu_lifted_job.h"   /* spu_run_lifted_job */
#include "../ps3_log.h"      /* ps3_log_verbose */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#define SPU_WL_PAUSE() YieldProcessor()
#else
#include <pthread.h>
#include <errno.h>
#include "../platform/win32_compat.h"   /* LONG, InterlockedExchange, Sleep */
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#define SPU_WL_PAUSE() __asm__ __volatile__("pause" ::: "memory")
#else
#define SPU_WL_PAUSE() ((void)0)
#endif
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define SPU_WL_ALIGN __declspec(align(128))
static inline uint64_t spu_wl_bswap64(uint64_t x) { return _byteswap_uint64(x); }
static inline int spu_wl_clz64(uint64_t x) {
    unsigned long idx;
    if (!x) return 64;
    _BitScanReverse64(&idx, x);
    return 63 - (int)idx;
}
static inline int spu_wl_ctz64(uint64_t x) {
    unsigned long idx;
    _BitScanForward64(&idx, x);
    return (int)idx;
}
static inline int spu_wl_ctz32(uint32_t x) {
    unsigned long idx;
    _BitScanForward(&idx, x);
    return (int)idx;
}
static inline int spu_wl_load_int(const int* p) { return *(const volatile int*)p; }
static inline int spu_wl_load_int_acq(const int* p) { int v = *(const volatile int*)p; _ReadWriteBarrier(); return v; }
static inline void spu_wl_store_int_rel(int* p, int v) { _ReadWriteBarrier(); *(volatile int*)p = v; }
static inline void spu_wl_spin_lock(volatile LONG* lk) {
    unsigned spins = 0;
    for (;;) {
        if (*lk == 0 && _InterlockedExchange(lk, 1) == 0) return;
        if (++spins < 64u) SPU_WL_PAUSE();
        else { Sleep(0); spins = 0; }
    }
}
static inline void spu_wl_spin_unlock(volatile LONG* lk) { _ReadWriteBarrier(); *lk = 0; }
#else
#define SPU_WL_ALIGN __attribute__((aligned(128)))
static inline uint64_t spu_wl_bswap64(uint64_t x) { return __builtin_bswap64(x); }
static inline int spu_wl_clz64(uint64_t x) { return x ? __builtin_clzll(x) : 64; }
static inline int spu_wl_ctz64(uint64_t x) { return __builtin_ctzll(x); }
static inline int spu_wl_ctz32(uint32_t x) { return __builtin_ctz(x); }
static inline int spu_wl_load_int(const int* p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
static inline int spu_wl_load_int_acq(const int* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static inline void spu_wl_store_int_rel(int* p, int v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
static inline void spu_wl_spin_lock(volatile LONG* lk) {
    unsigned spins = 0;
    for (;;) {
        if (__atomic_load_n(lk, __ATOMIC_RELAXED) == 0 &&
            __atomic_exchange_n(lk, 1, __ATOMIC_ACQUIRE) == 0) return;
        if (++spins < 64u) SPU_WL_PAUSE();
        else { Sleep(0); spins = 0; }
    }
}
static inline void spu_wl_spin_unlock(volatile LONG* lk) { __atomic_store_n(lk, 0, __ATOMIC_RELEASE); }
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#define SPU_WL_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define SPU_WL_NOINLINE __attribute__((noinline))
#else
#define SPU_WL_NOINLINE
#endif

/* Cache-line separation for contended sync words and lock-free fast-path
 * flags.  Aligning a struct MEMBER raises the containing struct's alignment
 * and rounds its size up to 128, so each object below owns a whole cache line
 * on both 64B x86-64 and 128B ARM64/Apple hosts.  (Aligning a bare variable
 * only aligns its start: the next field would still share the line, putting
 * the lock and the data it protects on one line.) */
typedef struct { SPU_WL_ALIGN volatile LONG v; } spu_wl_cl_lock;
typedef struct { SPU_WL_ALIGN int v; } spu_wl_cl_int;
typedef struct { SPU_WL_ALIGN volatile unsigned long hits; volatile unsigned long sets; } spu_wl_cl_latch_stats;
#ifdef _WIN32
typedef struct { SPU_WL_ALIGN SRWLOCK v; } spu_wl_cl_mutex;
#define SPU_WL_CL_MUTEX_INIT { SRWLOCK_INIT }
#else
typedef struct { SPU_WL_ALIGN pthread_mutex_t v; } spu_wl_cl_mutex;
#define SPU_WL_CL_MUTEX_INIT { PTHREAD_MUTEX_INITIALIZER }
#endif
static SPU_WL_NOINLINE void spu_dump_miss_image(const char* tag, uint64_t fp,
                                                const uint8_t* image, uint32_t image_size);

/* ---- cached workload / diagnostic configuration -------------------------
 * These switches are env-derived and immutable for the life of the process.
 * The async task path, signal/wait loops and job dispatch used to keep a
 * separate lazy static per flag (and called those helpers per task / per poll).
 * Parse every flag once into one bitmask plus its parsed values; publication is
 * release/acquire so a reader that sees the ready word also sees those fields.
 * ----------------------------------------------------------------------- */
enum {
    SPU_WL_CFG_READY        = 1u << 0,
    SPU_WL_CFG_PERSIST_LS   = 1u << 1,   /* LBP_PERSIST_LS set */
    SPU_WL_CFG_SERIAL       = 1u << 2,   /* LBP_SPU_SERIAL set */
    SPU_WL_CFG_FAST_RUNTIME = 1u << 3,   /* PS3_FAST_RUNTIME truthy */
    SPU_WL_CFG_SIG_SHADOW   = 1u << 4,   /* SPU_SIG_SHADOW != "0" (default on) */
    SPU_WL_CFG_TASK_STATS   = 1u << 5,   /* SPU_TASK_STATS == "1" */
    SPU_WL_CFG_SIG_STATS    = 1u << 6,   /* SPU_SIG_STATS set */
    SPU_WL_CFG_LFQ_AUTOWAKE = 1u << 7,   /* SPU_LFQ_AUTOWAKE != "0" (default on) */
    SPU_WL_CFG_SYNC_ACK     = 1u << 8,   /* LBP_SYNC_ACK set */
    SPU_WL_CFG_CRI_TASKSET  = 1u << 9,   /* YDKJ_CRI_TASKSET set */
    SPU_WL_CFG_CRI_CTX      = 1u << 10,  /* YDKJ_NO_CRI_CTX unset */
    SPU_WL_CFG_REAL_CTX     = 1u << 11,  /* YDKJ_MINIMAL_CTX unset */
    SPU_WL_CFG_G1_LSPAT     = 1u << 12,  /* YDKJ_G1_LSPAT set */
    SPU_WL_CFG_G1_CTX       = 1u << 13,  /* YDKJ_G1_CTX set */
    SPU_WL_CFG_REAL_POLICY  = 1u << 14,  /* LBP_REAL_POLICY set */
    SPU_WL_CFG_POLICY_CTX   = 1u << 15,  /* LBP_POLICY_CTX set */
    SPU_WL_CFG_CRI_RESUME   = 1u << 16,  /* YDKJ_CRI_RESUME set */
    SPU_WL_CFG_CRI_WAKE     = 1u << 17,  /* YDKJ_CRI_WAKE set */
    SPU_WL_CFG_TASK_PCORE   = 1u << 18,  /* SPU_TASK_PCORE != "0" (default on) */
    SPU_WL_CFG_LS_DUMP      = 1u << 19,  /* SPU_LS_DUMP set */
    SPU_WL_CFG_DUMP_MISS    = 1u << 20,  /* SPU_DUMP_MISS non-empty */
    SPU_WL_CFG_NO_TASKSET   = 1u << 21,  /* LBP_NO_TASKSET set */
};
static SPU_WL_ALIGN int s_wl_cfg;
static spu_wl_cl_lock s_wl_cfg_lk;
static int         s_wl_task_delay_s;    /* LBP_TASK_DELAY */
static int         s_wl_ws_drain_s;      /* LBP_WS_DRAIN */
static uint32_t    s_wl_g1_lspat;        /* YDKJ_G1_LSPAT */
static uint32_t    s_wl_g1_ctx;          /* YDKJ_G1_CTX */
static const char* s_wl_ls_dump_pfx;     /* SPU_LS_DUMP */
static const char* s_wl_dump_miss_dir;   /* SPU_DUMP_MISS */

static SPU_WL_NOINLINE int spu_wl_cfg_init(void)
{
    spu_wl_spin_lock(&s_wl_cfg_lk.v);
    int cfg = spu_wl_load_int(&s_wl_cfg);
    if (__builtin_expect(cfg != 0, 1)) {
        spu_wl_spin_unlock(&s_wl_cfg_lk.v);
        return cfg;
    }

    cfg = SPU_WL_CFG_READY;
    const char* e;
    if (getenv("LBP_PERSIST_LS"))       cfg |= SPU_WL_CFG_PERSIST_LS;
    if (getenv("LBP_SPU_SERIAL"))       cfg |= SPU_WL_CFG_SERIAL;
    e = getenv("PS3_FAST_RUNTIME");
    if (e && *e && *e != '0')           cfg |= SPU_WL_CFG_FAST_RUNTIME;
    e = getenv("SPU_SIG_SHADOW");
    if (!(e && *e == '0'))              cfg |= SPU_WL_CFG_SIG_SHADOW;
    e = getenv("SPU_TASK_STATS");
    if (e && *e == '1')                 cfg |= SPU_WL_CFG_TASK_STATS;
    if (getenv("SPU_SIG_STATS"))        cfg |= SPU_WL_CFG_SIG_STATS;
    e = getenv("SPU_LFQ_AUTOWAKE");
    if (!(e && *e == '0'))              cfg |= SPU_WL_CFG_LFQ_AUTOWAKE;
    if (getenv("LBP_SYNC_ACK"))         cfg |= SPU_WL_CFG_SYNC_ACK;
    if (getenv("YDKJ_CRI_TASKSET"))     cfg |= SPU_WL_CFG_CRI_TASKSET;
    if (!getenv("YDKJ_NO_CRI_CTX"))     cfg |= SPU_WL_CFG_CRI_CTX;
    if (!getenv("YDKJ_MINIMAL_CTX"))    cfg |= SPU_WL_CFG_REAL_CTX;
    if ((e = getenv("YDKJ_G1_LSPAT"))) {
        cfg |= SPU_WL_CFG_G1_LSPAT;
        s_wl_g1_lspat = (uint32_t)strtoul(e, 0, 0);
    }
    if ((e = getenv("YDKJ_G1_CTX"))) {
        cfg |= SPU_WL_CFG_G1_CTX;
        s_wl_g1_ctx = (uint32_t)strtoul(e, 0, 0);
    }
    if (getenv("LBP_REAL_POLICY"))      cfg |= SPU_WL_CFG_REAL_POLICY;
    if (getenv("LBP_POLICY_CTX"))       cfg |= SPU_WL_CFG_POLICY_CTX;
    if (getenv("YDKJ_CRI_RESUME"))      cfg |= SPU_WL_CFG_CRI_RESUME;
    if (getenv("YDKJ_CRI_WAKE"))        cfg |= SPU_WL_CFG_CRI_WAKE;
    e = getenv("SPU_TASK_PCORE");
    if (!(e && *e == '0'))              cfg |= SPU_WL_CFG_TASK_PCORE;
    if ((e = getenv("SPU_LS_DUMP"))) {
        cfg |= SPU_WL_CFG_LS_DUMP;
        s_wl_ls_dump_pfx = e;
    }
    if ((e = getenv("SPU_DUMP_MISS")) && *e) {
        cfg |= SPU_WL_CFG_DUMP_MISS;
        s_wl_dump_miss_dir = e;
    }
    if (getenv("LBP_NO_TASKSET"))       cfg |= SPU_WL_CFG_NO_TASKSET;
    e = getenv("LBP_TASK_DELAY");
    s_wl_task_delay_s = (e && *e) ? atoi(e) : 0;
    e = getenv("LBP_WS_DRAIN");
    if (e) {
        int d = atoi(e);
        s_wl_ws_drain_s = d > 0 ? d : 1;
    } else {
        s_wl_ws_drain_s = 0;
    }

    spu_wl_store_int_rel(&s_wl_cfg, cfg);
    spu_wl_spin_unlock(&s_wl_cfg_lk.v);
    return cfg;
}

static inline int spu_wl_cfg_get(void)
{
    int cfg = spu_wl_load_int_acq(&s_wl_cfg);
    if (__builtin_expect(cfg == 0, 0)) cfg = spu_wl_cfg_init();
    return cfg;
}

static inline int spu_wl_fast_runtime(int cfg)
{
    return (cfg & SPU_WL_CFG_FAST_RUNTIME) != 0;
}

/* Set by the MFC DMA engine (spu_dma.h) when the cri task (image 22) issues a
 * real video-payload GET (>256B from a non-context EA) = it actually decoded,
 * as opposed to the 64-byte context handshake DMAs. The dispatcher's
 * YDKJ_CRI_RESUME poll-loop watches this to know real work arrived. */
int g_cri_video_dma = 0;

/* ---- fingerprint ------------------------------------------------------- */

uint64_t spu_workload_fingerprint(const void* data, size_t n)
{
    const uint8_t* p = (const uint8_t*)data;
    const uint64_t prime = 1099511628211ULL;       /* FNV prime */
    uint64_t h = 1469598103934665603ULL;           /* FNV offset basis */
    size_t i = 0;
    /* Unroll 4x (same serial FNV-1a sequence): cuts loop-control uops on
     * compilers that do not unroll the byte loop at -O2. */
#if defined(_MSC_VER) && !defined(__clang__)
    for (; i + 4u <= n; i += 4u) {
        h = (h ^ p[i])      * prime;
        h = (h ^ p[i + 1u]) * prime;
        h = (h ^ p[i + 2u]) * prime;
        h = (h ^ p[i + 3u]) * prime;
    }
#elif defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
    for (; i < n; i++)
        h = (h ^ p[i]) * prime;
    return h;
}

/* ---- registry ---------------------------------------------------------- */

#ifndef SPU_WORKLOAD_MAX
#define SPU_WORKLOAD_MAX 256
#endif

typedef struct {
    uint64_t            fp;
    spu_lifted_entry_fn fn;
    int                 image_id;
    const char*         name;
} spu_workload_entry;

static spu_workload_entry s_registry[SPU_WORKLOAD_MAX];
static unsigned           s_registry_count = 0;

/* Open-addressed fingerprint -> registry index+1 (0 = empty). Lookups used to
 * linearly scan up to 256 entries from the async/sync dispatch and snapshot
 * paths; keeps registration order and idempotent-update semantics intact. */
#define SPU_WORKLOAD_HASH_N 512
static uint32_t s_registry_hash[SPU_WORKLOAD_HASH_N];

static inline uint32_t wl_hash_slot(uint64_t fp)
{
    fp ^= fp >> 33;
    fp *= 0xff51afd7ed558ccdULL;
    fp ^= fp >> 33;
    return (uint32_t)fp & (SPU_WORKLOAD_HASH_N - 1u);
}

/* One-entry per-thread hit cache in front of the hash: jobchains dispatch the
 * same image thousands of times per second, and registry entries are static
 * storage that is updated in place (never moved/removed), so a cached entry
 * pointer stays valid across idempotent re-registration. Misses are not cached
 * so a late registration is observed immediately. */
#if defined(_MSC_VER)
static __declspec(thread) spu_workload_entry* s_wl_last_hit;
static __declspec(thread) uint64_t             s_wl_last_fp;
#else
static __thread spu_workload_entry*            s_wl_last_hit;
static __thread uint64_t                       s_wl_last_fp;
#endif

static inline spu_workload_entry* wl_find(uint64_t fingerprint)
{
    spu_workload_entry* hit = s_wl_last_hit;
    if (__builtin_expect(hit && s_wl_last_fp == fingerprint, 1)) return hit;

    uint32_t k = wl_hash_slot(fingerprint);
    for (uint32_t n = 0; n < SPU_WORKLOAD_HASH_N; n++) {
        uint32_t v = __atomic_load_n(&s_registry_hash[k], __ATOMIC_ACQUIRE);
        if (!v) return NULL;
        spu_workload_entry* e = &s_registry[v - 1u];
        if (e->fp == fingerprint) {
            s_wl_last_hit = e;
            s_wl_last_fp  = fingerprint;
            return e;
        }
        k = (k + 1u) & (SPU_WORKLOAD_HASH_N - 1u);
    }
    return NULL;
}

static void wl_hash_publish(uint64_t fingerprint, uint32_t idx)
{
    uint32_t k = wl_hash_slot(fingerprint);
    for (;;) {
        uint32_t cur = __atomic_load_n(&s_registry_hash[k], __ATOMIC_RELAXED);
        if (!cur) {
            uint32_t want = idx + 1u;
            if (__atomic_compare_exchange_n(&s_registry_hash[k], &cur, want, 0,
                                            __ATOMIC_RELEASE, __ATOMIC_RELAXED))
                return;
            if (cur == 0) continue;
        }
        k = (k + 1u) & (SPU_WORKLOAD_HASH_N - 1u);
    }
}

void spu_workload_register_img(uint64_t fingerprint, spu_lifted_entry_fn fn,
                               int image_id, const char* name)
{
    if (!fn) return;
    spu_workload_entry* e = wl_find(fingerprint);
    if (e) {     /* idempotent on fingerprint */
        e->fn       = fn;
        e->image_id = image_id;
        e->name     = name;
        return;
    }
    if (s_registry_count >= SPU_WORKLOAD_MAX) {
        fprintf(stderr, "[spu_workload] registry full (%u); dropping '%s'\n",
                SPU_WORKLOAD_MAX, name ? name : "?");
        return;
    }
    unsigned idx = s_registry_count;
    s_registry[idx].fp       = fingerprint;
    s_registry[idx].fn       = fn;
    s_registry[idx].image_id = image_id;
    s_registry[idx].name     = name;
    s_registry_count = idx + 1u;
    wl_hash_publish(fingerprint, idx);
}

void spu_workload_register(uint64_t fingerprint, spu_lifted_entry_fn fn,
                           const char* name)
{
    spu_workload_register_img(fingerprint, fn, 0, name);
}

spu_lifted_entry_fn spu_workload_find(uint64_t fingerprint)
{
    spu_workload_entry* e = wl_find(fingerprint);
    return e ? e->fn : NULL;
}

spu_lifted_entry_fn spu_workload_find_img(uint64_t fingerprint, int* image_id_out)
{
    spu_workload_entry* e = wl_find(fingerprint);
    if (e) {
        if (image_id_out) *image_id_out = e->image_id;
        return e->fn;
    }
    if (image_id_out) *image_id_out = 0;
    return NULL;
}

unsigned spu_workload_count(void) { return s_registry_count; }

/* ---- SPU ELF loader (32-bit big-endian) -------------------------------- */

static uint16_t rd_be16(const uint8_t* p) { return (uint16_t)((p[0] << 8) | p[1]); }
static uint32_t rd_be32(const uint8_t* p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8)  |  (uint32_t)p[3];
}

int spu_elf_load_to_ls(const uint8_t* image, size_t image_size, uint8_t* ls, uint32_t* entry_out)
{
    if (!image || !ls || image_size < 0x34) return 0;

    /* ELF ident: 0x7F 'E' 'L' 'F', ELFCLASS32 (1), ELFDATA2MSB (2). */
    if (!(image[0] == 0x7F && image[1] == 'E' && image[2] == 'L' && image[3] == 'F'))
        return 0;
    if (image[4] != 1 /*ELFCLASS32*/ || image[5] != 2 /*ELFDATA2MSB*/)
        return 0;

    uint32_t e_entry     = rd_be32(image + 0x18);
    uint32_t e_phoff     = rd_be32(image + 0x1C);
    uint16_t e_phentsize = rd_be16(image + 0x2A);
    uint16_t e_phnum     = rd_be16(image + 0x2C);
    if (e_phentsize < 0x20) e_phentsize = 0x20;

    for (uint16_t i = 0; i < e_phnum; i++) {
        size_t po = (size_t)e_phoff + (size_t)i * e_phentsize;
        if (po + 0x20 > image_size) break;
        const uint8_t* ph = image + po;

        uint32_t p_type   = rd_be32(ph + 0x00);
        if (p_type != 1 /*PT_LOAD*/) continue;
        uint32_t p_offset = rd_be32(ph + 0x04);
        uint32_t p_vaddr  = rd_be32(ph + 0x08);
        uint32_t p_filesz = rd_be32(ph + 0x10);
        uint32_t p_memsz  = rd_be32(ph + 0x14);

        /* bounds: segment must fit in local store and in the image */
        if ((uint64_t)p_vaddr + p_memsz > SPU_LS_SIZE)            return 0;
        if ((uint64_t)p_offset + p_filesz > image_size)          return 0;

        if (p_filesz) memcpy(ls + p_vaddr, image + p_offset, p_filesz);
        if (p_memsz > p_filesz)
            memset(ls + p_vaddr + p_filesz, 0, p_memsz - p_filesz);
    }
    if (entry_out) *entry_out = e_entry;
    return 1;
}

size_t spu_elf_image_size(const uint8_t* image, size_t max_avail)
{
    if (!image || max_avail < 0x34) return 0;
    if (!(image[0] == 0x7F && image[1] == 'E' && image[2] == 'L' && image[3] == 'F'))
        return 0;
    if (image[4] != 1 || image[5] != 2) return 0;     /* ELFCLASS32, ELFDATA2MSB */

    uint32_t e_phoff     = rd_be32(image + 0x1C);
    uint32_t e_shoff     = rd_be32(image + 0x20);
    uint16_t e_phentsize = rd_be16(image + 0x2A);
    uint16_t e_phnum     = rd_be16(image + 0x2C);
    uint16_t e_shentsize = rd_be16(image + 0x2E);
    uint16_t e_shnum     = rd_be16(image + 0x30);

    uint64_t end = (uint64_t)e_shoff + (uint64_t)e_shnum * e_shentsize;

    for (uint16_t k = 0; k < e_phnum; k++) {           /* program headers */
        size_t po = (size_t)e_phoff + (size_t)k * e_phentsize;
        if (po + 0x14 > max_avail) break;
        uint32_t p_offset = rd_be32(image + po + 0x04);
        uint32_t p_filesz = rd_be32(image + po + 0x10);
        uint64_t e = (uint64_t)p_offset + p_filesz;
        if (e > end) end = e;
    }
    for (uint16_t k = 0; k < e_shnum; k++) {           /* section headers */
        size_t so = (size_t)e_shoff + (size_t)k * e_shentsize;
        if (so + 0x18 > max_avail) break;
        uint32_t sh_type   = rd_be32(image + so + 0x04);
        uint32_t sh_offset = rd_be32(image + so + 0x10);
        uint32_t sh_size   = rd_be32(image + so + 0x14);
        if (sh_type != 8 /*SHT_NOBITS*/) {
            uint64_t e = (uint64_t)sh_offset + sh_size;
            if (e > end) end = e;
        }
    }
    if (end > max_avail) end = max_avail;
    return (size_t)end;
}

/* ---- dispatch ---------------------------------------------------------- */

int spu_workload_dispatch(const uint8_t* image, uint32_t image_size,
                          uint32_t args_ea)
{
    if (!image || image_size == 0) return 0;

    uint64_t fp = spu_workload_fingerprint(image, image_size);
    spu_workload_entry* e = wl_find(fp);
    spu_lifted_entry_fn fn = e ? e->fn : NULL;
    int image_id = e ? e->image_id : 0;
    if (!fn) {
        fprintf(stderr,
            "[spu_workload] dispatch MISS fp=0x%016llX size=%u "
            "(no lifted SPU binary registered for this image)\n",
            (unsigned long long)fp, image_size);
        return 0;
    }

    /* Load the SPU ELF into a fresh local store, then run the lifted entry with
     * the task arg in r3. 256 KB is heap-allocated (too large for the stack,
     * and spu_run_lifted_job already builds a full spu_context on its stack). */
    uint8_t* ls = (uint8_t*)calloc(1, SPU_LS_SIZE);
    if (!ls) return 0;

    uint32_t entry = 0;
    if (!spu_elf_load_to_ls(image, image_size, ls, &entry)) {
        fprintf(stderr, "[spu_workload] dispatch fp=0x%016llX: not a valid SPU ELF\n", (unsigned long long)fp);
        free(ls);
        return 0;
    }

    fprintf(stderr,
        "[spu_workload] dispatch HIT fp=0x%016llX entry=0x%05X args=0x%08X image=%d -> running\n",
        (unsigned long long)fp, entry, args_ea, image_id);

    spu_run_lifted_job_img(fn, ls, args_ea, image_id);

    free(ls);
    return 1;
}

/* Async dispatch: run the SPU job on its OWN host thread so the PPU caller is
 * not blocked. SPURS service/worker tasks are persistent — they loop waiting on
 * PPU-side signals (DMA, event flags, event queues), so running them inline (as
 * spu_workload_dispatch does) deadlocks: the PPU can never deliver the signal
 * the SPU is waiting for because it is stuck inside the dispatch. Real SPUs run
 * concurrently with the PPU; a detached host thread models that. The image bytes
 * and args live in the shared guest arena (vm_base), so they stay valid. */
typedef struct {
    const uint8_t*      image;
    uint32_t            image_size;
    uint32_t            args_ea;
    spu_lifted_entry_fn fn;
    int                 image_id;
    uint32_t            r3[4];        /* captured race-free at dispatch time */
    int                 have_r3;
    uint32_t            taskset_ea;   /* captured race-free at dispatch (globals get clobbered) */
    uint32_t            taskid;
} spu_async_job;

/* ---- Persistent per-taskset local store (LBP_PERSIST_LS) ------------------
 * Real SPURS time-multiplexes a taskset's tasks onto SPUs, saving/restoring a
 * shared taskset context in LS. Our default model runs each task ONCE on a
 * fresh calloc'd LS, so state one task establishes (e.g. FMOD's SPU DSP handler
 * table at LS 0x39Dxx, built by the init task) is invisible to the next task of
 * the same taskset, which reads the uninitialised image sentinel and
 * branch-to-0's. Give each taskset a PERSISTENT LS reused across its task
 * dispatches (image loaded once, state retained) and SERIALIZE its tasks (one
 * at a time) so they observe each other's setup without racing the shared
 * store -- a cooperative approximation of the kernel's context save/restore.
 * With LBP_WS_DRAIN (a task parked in WAIT_SIGNAL resumes + releases the
 * taskset, letting the next task run), the FMOD init + DSP tasks share one LS
 * and the handler table is populated when the DSP dispatch reads it. Opt-in;
 * default keeps per-dispatch fresh LS. */
typedef struct {
    SPU_WL_ALIGN uint32_t taskset_ea;   /* 0 = free slot; align128 => one slot
                                           * per 128B cache line (per-task locks
                                           * and LS flags must not false-share) */
    uint32_t taskid;       /* slot key is (taskset, task): on real SPURS each
                            * task has a PRIVATE LS context (the kernel saves/
                            * restores per task); one shared slot per TASKSET
                            * serialized siblings behind one lock, and FMOD's
                            * persistent mixer (task 0, never returns) starved
                            * its producer (task 1) forever -- the mixer then
                            * DMA-polled a NULL control EA for the whole run. */
    uint8_t* ls;           /* persistent LS (NULL until first task loads it) */
    int      loaded;       /* image loaded into ls */
#ifdef _WIN32
    SRWLOCK  lock;         /* serializes re-dispatches of this ONE task */
#else
    pthread_mutex_t lock;
#endif
} spu_ts_ls_slot;

#define SPU_TS_LS_MAX 24
static spu_ts_ls_slot s_ts_ls[SPU_TS_LS_MAX];
#ifdef _WIN32
static SRWLOCK s_ts_ls_dir = SRWLOCK_INIT;
#else
static pthread_mutex_t s_ts_ls_dir = PTHREAD_MUTEX_INITIALIZER;
#endif

/* ---- Global SPU execution serialization (LBP_SPU_SERIAL) ------------------
 * Default runs each SPU task on its own detached host thread, so N tasks race:
 * timing jitter sends each boot down a different path to a different dead end
 * (one run hangs on the FMOD DSP null, the next on an unrelated PPU init spin),
 * which makes any single failure impossible to reproduce and debug. Serialize:
 * only ONE SPU task executes at a time (global lock), so the SPU stage becomes
 * a fixed, repeatable sequence. A task that parks in WAIT_SIGNAL RELEASES the
 * lock so another task can run (and possibly signal it) -- cooperative, mirrors
 * a single SPU's task scheduling; with LBP_WS_DRAIN a genuinely unsignalled
 * task drains and releases. Opt-in; default keeps concurrent per-thread SPU. */
#ifdef _WIN32
static SRWLOCK s_spu_serial = SRWLOCK_INIT;
static inline void spu_serial_lock_raw(void)   { AcquireSRWLockExclusive(&s_spu_serial); }
static inline void spu_serial_unlock_raw(void) { ReleaseSRWLockExclusive(&s_spu_serial); }
#else
static pthread_mutex_t s_spu_serial = PTHREAD_MUTEX_INITIALIZER;
static inline void spu_serial_lock_raw(void)   { pthread_mutex_lock(&s_spu_serial); }
static inline void spu_serial_unlock_raw(void) { pthread_mutex_unlock(&s_spu_serial); }
#endif
void spu_serial_acquire(void){ if (spu_wl_cfg_get() & SPU_WL_CFG_SERIAL) spu_serial_lock_raw(); }
void spu_serial_release(void){ if (spu_wl_cfg_get() & SPU_WL_CFG_SERIAL) spu_serial_unlock_raw(); }

/* Find-or-create the slot for a (taskset, task) pair (directory lock held
 * briefly). Per-task keying is load-bearing: see spu_ts_ls_slot.taskid. */
#if defined(_MSC_VER)
static __declspec(thread) spu_ts_ls_slot* s_ts_ls_last;
#else
static __thread spu_ts_ls_slot*          s_ts_ls_last;
#endif
static spu_wl_cl_int s_persist_log_n;
static inline spu_ts_ls_slot* ts_ls_get(uint32_t taskset_ea, uint32_t taskid)
{
    /* Slots are never freed and their keys never change once created, so the
     * last slot found on this thread can skip the directory lock on redispatch. */
    spu_ts_ls_slot* slot = s_ts_ls_last;
    if (slot && slot->taskset_ea == taskset_ea && slot->taskid == taskid)
        return slot;
    slot = NULL;
#ifdef _WIN32
    AcquireSRWLockExclusive(&s_ts_ls_dir);
#else
    pthread_mutex_lock(&s_ts_ls_dir);
#endif
    int free_i = -1;
    for (int i = 0; i < SPU_TS_LS_MAX; i++) {
        if (s_ts_ls[i].taskset_ea == taskset_ea && s_ts_ls[i].taskid == taskid) {
            slot = &s_ts_ls[i];
            break;
        }
        if (free_i < 0 && s_ts_ls[i].taskset_ea == 0) free_i = i;
    }
    if (!slot && free_i >= 0) {
        slot = &s_ts_ls[free_i];
        slot->taskset_ea = taskset_ea;
        slot->taskid = taskid;
#ifdef _WIN32
        InitializeSRWLock(&slot->lock);
#else
        pthread_mutex_init(&slot->lock, NULL);
#endif
    }
#ifdef _WIN32
    ReleaseSRWLockExclusive(&s_ts_ls_dir);
#else
    pthread_mutex_unlock(&s_ts_ls_dir);
#endif
    if (slot) s_ts_ls_last = slot;
    return slot;
}

/* Minimal taskset scheduling for tasks the PPU never created.
 *
 * SPU code can create tasks itself, or mark existing ones ready, and rely on
 * the taskset policy module to schedule them. Tasks created from the PPU are
 * dispatched by our cellSpursCreateTask, but nothing looked at the taskset
 * afterwards, so SPU-scheduled work never ran. Guitar Hero III's Havok task
 * hands the rest of each physics step to other tasks and EXITs, and the step
 * then waits forever.
 *
 * Runs when a task of the taskset returns (our runner returns on the EXIT
 * syscall; waiting tasks park instead). The returning task's ready, pending
 * and enabled bits are cleared, as the real policy does on exit, and every
 * other enabled task that is pending or ready and not already running here is
 * started from its ELF.
 *
 * Taskset layout: bitsets of 16 bytes at +0x10 ready, +0x20 pending,
 * +0x30 enabled (task 0 = MSB of byte 0); task_info[t] at +0x80 + 0x30*t with
 * the ELF EA at +0x14 and the context save EA at +0x1C. */
#define TS_TRACK 8
static struct { uint32_t ea; uint8_t running[16]; } s_ts_run[TS_TRACK];
static spu_wl_cl_lock s_ts_lock;
static uint8_t* ts_running(uint32_t taskset_ea)
{
    int free_i = -1;
    for (int i = 0; i < TS_TRACK; i++) {
        if (s_ts_run[i].ea == taskset_ea) return s_ts_run[i].running;
        if (free_i < 0 && !s_ts_run[i].ea) free_i = i;
    }
    if (free_i >= 0) { s_ts_run[free_i].ea = taskset_ea; return s_ts_run[free_i].running; }
    return NULL;
}
static void ts_lock(void) { spu_wl_spin_lock(&s_ts_lock.v); }
static void ts_unlock(void) { spu_wl_spin_unlock(&s_ts_lock.v); }

static void spu_taskset_mark(uint32_t taskset_ea, uint32_t t, int on)
{
    if (!taskset_ea || t >= 128) return;
    ts_lock();
    uint8_t* r = ts_running(taskset_ea);
    uint8_t m = (uint8_t)(0x80u >> (t & 7));
    if (r) { if (on) r[t / 8] |= m; else r[t / 8] &= (uint8_t)~m; }
    ts_unlock();
}

static void spu_taskset_task_exited(uint32_t taskset_ea, uint32_t done_task)
{
    extern uint8_t* vm_base;
    extern uint32_t g_ydkj_real_taskset_ea, g_ydkj_real_taskid;
    ts_lock();
    uint8_t* ts = vm_base + taskset_ea;
    uint8_t* run = ts_running(taskset_ea);
    if (done_task < 128) {
        uint8_t m = (uint8_t)(0x80u >> (done_task & 7));
        ts[0x10 + done_task / 8] &= (uint8_t)~m;
        ts[0x20 + done_task / 8] &= (uint8_t)~m;
        ts[0x30 + done_task / 8] &= (uint8_t)~m;
        if (run) run[done_task / 8] &= (uint8_t)~m;
    }
    /* Scan all 128 tasks as two 64-bit big-endian bitmasks (task 0 = MSB of byte 0).
     * Check enabled-and-not-running first: a taskset whose only task just exited
     * skips the ready/pending loads entirely. */
    for (int half = 0; half < 2 && run; half++) {
        const size_t off = (size_t)half * 8u;
        uint64_t en, rn;
        memcpy(&en, ts + 0x30 + off, 8);
        memcpy(&rn, run + off, 8);
        const uint64_t avail = en & ~rn;
        if (!avail) continue;
        uint64_t rdy, pnd;
        memcpy(&rdy, ts + 0x10 + off, 8);
        memcpy(&pnd, ts + 0x20 + off, 8);
        uint64_t todo = spu_wl_bswap64(avail & (rdy | pnd));
        while (todo) {
            int bit = spu_wl_clz64(todo);
            uint32_t t = (uint32_t)(half * 64 + bit);
            todo &= ~(1ULL << (63 - bit));
            uint8_t m = (uint8_t)(0x80u >> (t & 7));
            const uint8_t* ti = ts + 0x80 + 0x30 * t;
            uint32_t elf = ((uint32_t)ti[0x14] << 24) | ((uint32_t)ti[0x15] << 16) |
                           ((uint32_t)ti[0x16] << 8) | ti[0x17];
            uint32_t ctx = ((uint32_t)ti[0x1C] << 24) | ((uint32_t)ti[0x1D] << 16) |
                           ((uint32_t)ti[0x1E] << 8) | ti[0x1F];
            if (!elf) continue;
            size_t sz = spu_elf_image_size(vm_base + elf, 2u * 1024 * 1024);
            if (!sz) continue;
            ts[0x20 + t / 8] &= (uint8_t)~m;                 /* pending -> started */
            run[t / 8] |= m;
            if (ps3_log_verbose())
                fprintf(stderr, "[taskset] start task %u of taskset 0x%08X elf=0x%08X "
                                "(after task %u exited)\n", t, taskset_ea, elf, done_task);
            g_ydkj_real_taskset_ea = taskset_ea; g_ydkj_real_taskid = t;
            spu_workload_dispatch_async(vm_base + elf, (uint32_t)sz, ctx);
        }
    }
    ts_unlock();
}

static void spu_async_run(spu_async_job* j)
{
    const int wl_cfg = spu_wl_cfg_get();
    /* Copy the job descriptor into locals: external calls below (ELF load,
     * policy probe, lifted run) force reloads of j-> fields otherwise. */
    const uint8_t* const image = j->image;
    const uint32_t image_size = j->image_size;
    const uint32_t args_ea = j->args_ea;
    const spu_lifted_entry_fn fn = j->fn;
    const int image_id = j->image_id;
    const int is_cri = (image_id == 22);
    const uint32_t taskset_ea = j->taskset_ea;
    const uint32_t taskid = j->taskid;
    const uint32_t* const r3 = j->have_r3 ? j->r3 : 0;
    spu_taskset_mark(taskset_ea, taskid, 1);
    /* Persistent per-taskset LS: acquire (+serialize) the taskset's LS, or fall
     * back to a fresh per-dispatch LS when disabled / no taskset. */
    spu_ts_ls_slot* ts_slot = NULL;
    if ((wl_cfg & SPU_WL_CFG_PERSIST_LS) && taskset_ea && !is_cri)
        ts_slot = ts_ls_get(taskset_ea, taskid);
    uint8_t* ls;
    if (ts_slot) {
#ifdef _WIN32
        AcquireSRWLockExclusive(&ts_slot->lock);   /* serialize this taskset */
#else
        pthread_mutex_lock(&ts_slot->lock);
#endif
        if (__builtin_expect(!ts_slot->ls, 0))
            ts_slot->ls = (uint8_t*)calloc(1, SPU_LS_SIZE);
        ls = ts_slot->ls;
        if (spu_wl_load_int(&s_persist_log_n.v) < 24 &&
            __atomic_add_fetch(&s_persist_log_n.v, 1, __ATOMIC_RELAXED) <= 24) {
            fprintf(stderr, "[persist-ls] taskset=0x%08X task=%u image=%d %s\n",
                    taskset_ea, taskid, image_id,
                    ts_slot->loaded ? "REUSE (state retained)" : "first load");
            fflush(stderr);
        }
    } else {
        ls = (uint8_t*)calloc(1, SPU_LS_SIZE);
    }
    if (ls) {
        uint32_t entry = 0;
        /* Load the image only on a taskset's FIRST task (or every dispatch when
         * not persisting) -- reusing preserves the prior task's LS state. */
        int loaded;
        if (ts_slot && ts_slot->loaded) {
            loaded = 1;
        } else {
            loaded = spu_elf_load_to_ls(image, image_size, ls, &entry);
            if (ts_slot && loaded) ts_slot->loaded = 1;
        }
        if (!loaded)
            fprintf(stderr, "[spu_workload] async image=%d ELF LOAD FAILED\n",
                    image_id), fflush(stderr);
        if (loaded) {
            /* YDKJ_CRI_POLICY (cri build experiment): the cri SPU task
             * (image 22) calls the SPURS task-API via a jump table at LS 0x2700
             * and reads its task descriptor at LS 0x2FB0 — both POLICY-provided,
             * not in the task ELF (so it branch-to-0's at func_00026DE0). Preload
             * the policy module (libsre @0x30021480 -> LS 0xA00) and write the
             * task descriptor {0xFFFFFFFF, 0x400, 0x2700, 0x3000} at 0x2FB0, then
             * run the cri task, to see how much further it gets. Diagnostic only. */
            if (is_cri && (wl_cfg & SPU_WL_CFG_CRI_TASKSET)) {
                /* cri build: load the TASKSET POLICY module (libsre 0x23680 ->
                 * LS 0xA00) alongside the cri task (already at 0x3000), then RUN
                 * THE POLICY ENTRY (tsp_spu_func_00000A00) under image 23. The
                 * policy builds the 0x2700 task-API table + dispatches the cri
                 * task. Needs the SpursKernelContext at LS[0x1C0] (instance ptr)
                 * + r80=0x100 context base, mirroring the kernel->policy handoff. */
                extern uint8_t* vm_base;
                extern void tsp_spu_func_00000A00(spu_context*);
                if (vm_base) memcpy(ls + 0xA00, vm_base + 0x30023680, 0x2200);
                /* Build the REAL SpursTasksetContext at LS 0x2700 (taskset ptr @0x27B8,
                 * TaskInfo @0x2780, syscallAddr @0x27C4) from the actual game taskset,
                 * so the policy's DMAs read valid data instead of garbage. The instance
                 * ptr (LS[0x1C0]) was a hardcoded 0x40009D00 that mismatched the game's
                 * real 0x40009F00 -> policy DMA'd garbage -> null branches. */
                extern uint64_t spurs_pm_build_context(uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t);
                extern uint32_t g_ydkj_real_spurs_ea, g_ydkj_real_taskset_ea, g_ydkj_real_taskid;
                if (g_ydkj_real_taskset_ea)
                    spurs_pm_build_context(ls, g_ydkj_real_taskset_ea, g_ydkj_real_taskid, 0, 0);
                uint32_t inst = g_ydkj_real_spurs_ea ? g_ydkj_real_spurs_ea : 0x40009D00u;
                uint8_t* p = ls + 0x1C0;
                p[0]=0; p[1]=0; p[2]=0; p[3]=0;                 /* hi32 of u64 */
                p[4]=(uint8_t)(inst>>24); p[5]=(uint8_t)(inst>>16);
                p[6]=(uint8_t)(inst>>8);  p[7]=(uint8_t)inst;   /* lo32 */
                fprintf(stderr, "[cri] YDKJ_CRI_TASKSET: loaded taskset policy@0xA00, LS[0x1C0]=inst, running policy entry (img23)\n");
                fflush(stderr);
                /* Run the taskset policy entry instead of the cri task entry.
                 * (Declared by spu_lifted_job.h -- a local extern re-declaration
                 * here conflicts with the header's static inline under clang.) */
                int32_t prc = spu_run_lifted_job_abi(tsp_spu_func_00000A00, ls,
                                                     args_ea, 23, 1, r3, 0);
                fprintf(stderr, "[cri] taskset policy RETURNED rc=%d\n", prc);
                fflush(stderr);
                free(ls); free(j); return;
            }
            /* YDKJ HLE cri-task path (image 22, cri_mpvps3spurs.elf): the real
             * SPURS kernel/policy would build the task's SpursTasksetContext (LS
             * 0x2700) before dispatch. In the HLE-cellSpurs path we dispatch the
             * task ELF directly, so LS 0x2700 is empty and the task branch-to-0's:
             * cri func_00026DE0 reads syscallAddr@0x27C4 (=0) and branches there.
             * Plant a minimal context so the task-API call lands on the HLE syscall
             * trampoline (LS 0xA70, intercepted in spu_channels.c) + the task
             * descriptor @0x2FB0. Adopted from JonathanDC64/ps3recomp (aaea4158).
             * Gate: default on for image 22 unless YDKJ_NO_CRI_CTX. */
            if (is_cri && (wl_cfg & SPU_WL_CFG_CRI_CTX)) {
                extern uint64_t spurs_pm_build_context(uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t);
                extern uint32_t g_ydkj_real_taskset_ea, g_ydkj_real_taskid;
                #define LSBE32(o,v) do{uint32_t _v=(v);ls[(o)+0]=(uint8_t)(_v>>24);ls[(o)+1]=(uint8_t)(_v>>16);ls[(o)+2]=(uint8_t)(_v>>8);ls[(o)+3]=(uint8_t)_v;}while(0)
                if (g_ydkj_real_taskset_ea && (wl_cfg & SPU_WL_CFG_REAL_CTX)) {
                    /* REAL taskset context: build the SpursTasksetContext at LS 0x2700
                     * from the actual BE CellSpursTaskset (spurs ptr, args, TaskInfo)
                     * so the cri leaf reads valid data instead of my planted guesses. */
                    uint64_t elf = spurs_pm_build_context(ls, g_ydkj_real_taskset_ea, g_ydkj_real_taskid, 0, 0);
                    /* --- Golden-reference context fields for the CRI task, recovered from a
                     * WORKING RPCS3 SPU-LS snapshot via caner's rpcs3-guest-memory-dumper fork
                     * (github.com/canersaka/rpcs3-guest-memory-dumper): YDKJ BLUS30569, SPU0
                     * "CellSpursKernel0" mid-cri-decode. These are what the cri task's context
                     * validator (func_00026E80/F18/FC4) reads; our values differed and tripped
                     * its 0x80410911 error path. CRI-SCOPED (image 22 only) -- overriding these
                     * in the shared build_context breaks the audio SPURS task. */
                    LSBE32(0x2840, 0x53505552u); LSBE32(0x2844, 0x53544153u); /* moduleId "SPURSTASK MODULE" */
                    LSBE32(0x2848, 0x4B204D4Fu); LSBE32(0x284C, 0x44554C45u);
                    /* TI_LS_PATTERN = full-coverage (all-ones). The prior "golden fix"
                     * set this to 0 from the decode-time RPCS3 LS dump, but that region
                     * is post-validation (also zero) so it wasn't authoritative. Runtime
                     * probe YDKJ_CRI_GATE1TRACE proved 0 makes the validator func_00026E80
                     * return 0x8041090F (busy-spin poll); all-ones makes it return 0 -- the
                     * task then passes and reaches the taskset-state getllar (func_00027028).
                     * Verified by direct r3 read (YDKJ_G1_LSPAT=0xFFFFFFFF -> r3=0). */
                    LSBE32(0x27A0, 0xFFFFFFFFu); LSBE32(0x27A4, 0xFFFFFFFFu);
                    LSBE32(0x27A8, 0xFFFFFFFFu); LSBE32(0x27AC, 0xFFFFFFFFu);
                    LSBE32(0x27D0, 0x1F);                       /* dmaTagId = 0x1F (build_context wrote 0) */
                    /* still plant the cri-specific task descriptor @0x2FB0 that build_context
                     * doesn't cover (cri func_00026DE0 reads it). */
                    LSBE32(0x2FB0, 0xFFFFFFFFu); LSBE32(0x2FB4, 0x400);
                    LSBE32(0x2FB8, 0x2700);      LSBE32(0x2FBC, 0x3000);
                    /* GATE1 SWEEP (YDKJ_G1_*): the validator func_00026E80 reads the
                     * TI_CONTEXT(0x2798)/TI_LS_PATTERN(0x27A0) region; YDKJ_CRI_GATE1TRACE
                     * proved r16=rotqby(LS[0x2798],8)=0 forces its 0x8041090F return. The
                     * decode-time RPCS3 dump has this region zero (post-validation), so it
                     * can't be diffed -- sweep candidate values here and read the probe's
                     * r3. Overrides the plants above so one build tests many values. */
                    if (wl_cfg & SPU_WL_CFG_G1_LSPAT) { uint32_t v = s_wl_g1_lspat;
                        LSBE32(0x27A0,v); LSBE32(0x27A4,v); LSBE32(0x27A8,v); LSBE32(0x27AC,v); }
                    if (wl_cfg & SPU_WL_CFG_G1_CTX)   { uint32_t v = s_wl_g1_ctx;
                        LSBE32(0x2798,v); LSBE32(0x279C,v); }
                    fprintf(stderr, "[cri] REAL SpursTasksetContext built from taskset 0x%08X task %u (elf=0x%llX)\n",
                            g_ydkj_real_taskset_ea, g_ydkj_real_taskid, (unsigned long long)elf);
                } else {
                    LSBE32(0x27C0, 0x100);     /* kernelMgmtAddr -> SPURS kernel ctx @LS 0x100 */
                    LSBE32(0x27C4, 0xA70);     /* syscallAddr -> HLE PM syscall trampoline (0xA70) */
                    LSBE32(0x2FB0, 0xFFFFFFFFu); LSBE32(0x2FB4, 0x400);
                    LSBE32(0x2FB8, 0x2700);      LSBE32(0x2FBC, 0x3000);
                    fprintf(stderr, "[cri] HLE cri-task ctx (minimal plant): syscallAddr@0x27C4=0xA70\n");
                }
                #undef LSBE32
                fflush(stderr);
            }
            /* Dump the 64-byte decode context the cri task will DMA from eaContext
             * (r3.word1 = args_ea). This is the job the game's cri_mpv PPU layer is
             * supposed to populate (video-data EA, output buffer). If it's zero/garbage
             * the PPU layer never wrote a real job -> the task decodes nothing. */
            if (is_cri && args_ea) {
                extern uint8_t* vm_base;
                const uint8_t* c = vm_base + (args_ea & 0x0FFFFFFFu);
                fprintf(stderr, "[cri] eaContext=0x%08X 64B decode-context:", args_ea);
                for (int i = 0; i < 64; i++) { if ((i&15)==0) fprintf(stderr,"\n     +%02X:", i); fprintf(stderr, " %02X", c[i]); }
                fprintf(stderr, "\n"); fflush(stderr);
            }
            /* Async dispatch is the SPURS-task path: the entry expects the SPURS
             * task kernel ABI in r3 ({0x40 marker, eaContext, queue EA, ...}),
             * captured at dispatch time (j->r3) so it doesn't race the PPU
             * overwriting the stack-allocated context. */
            /* Generic SPURS taskset task (LBP's audio SPEEX/MultiStream tasks,
             * image 6/7 — anything but the cri image 22 handled above): the real
             * kernel runs the task UNDER the taskset policy, which plants a
             * SpursTasksetContext at LS 0x2700 (taskset header, TaskInfo, and
             * syscallAddr=0xA70) and enters it with r3 = task args, r4 = {spurs,
             * taskset args}. We dispatch the task ELF directly, so without this it
             * runs with r3=r4=0 and no context and SPINS FOREVER (observed: image
             * 6/7 ENTER + RUN, never RETURN, 0 DMA, PPU blocks on EventFlag 0x0100).
             * Build the context here from the real taskset CreateTask recorded;
             * spu_run_lifted_job_abi then sets r3/r4 off the 0xA70 sentinel.
             * Env-gated while bringing this up — default leaves every path as-is. */
            /* Timing probe: a real SPURS task is dispatched when work is signaled.
             * We dispatch immediately at CreateTask. If LBP fills the task's work
             * buffer slightly LATER, delaying the run lets it see real data (=>
             * timing bug, fix = defer/re-dispatch on signal); if it still loops on
             * a null base, the buffer is never filled (=> an audio HLE gap). */
            if (!is_cri) {
                int dsec = s_wl_task_delay_s;
                if (dsec > 0) {
#ifdef _WIN32
                    Sleep((unsigned)(dsec * 1000));
#endif
                }
            }
            /* A generic SPURS taskset task (image != cri 22) MUST get its
             * SpursTasksetContext planted at LS 0x2700 -- the real kernel builds
             * it from the taskset before entry, and the task reads its args and
             * every DMA base pointer out of it. Without it the task runs with a
             * null base and DMAs EVERYTHING from EA 0 (observed on LBP's FMOD
             * mixer: 105k GETs from ea=0x0, degenerate handler targets ->
             * branch-to-0, and the PPU pump blocks forever on EventFlag 0x0100).
             * Planting it makes the mixer read the real FMOD control block
             * (0x0094F5xx) and the EventFlag handshake completes. Default ON;
             * LBP_NO_TASKSET restores the old direct-dispatch for comparison. */
            if (!is_cri && !(wl_cfg & SPU_WL_CFG_NO_TASKSET)) {
                extern uint64_t spurs_pm_build_context(uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t);
                /* Use the taskset+taskid captured for THIS job at dispatch (not the
                 * globals, which the next CreateTask clobbers -- the race that made
                 * both audio tasks run task 1's descriptor). */
                if (taskset_ea) {
                    spurs_pm_build_context(ls, taskset_ea, taskid, 0, 0);
                    if (__builtin_expect(ps3_log_verbose(), 0)) {
                        fprintf(stderr, "[taskset] built SpursTasksetContext image=%d "
                                "taskset=0x%08X task=%u\n", image_id,
                                taskset_ea, taskid);
                        fflush(stderr);
                    }
                }
            }
            /* ---- Bink-layer probe + real-policy A/B (image 3 = binkspu) ----
             * (1) dump binkspu's Bink work-descriptor at its arg EA so we can see
             *     the output-plane EAs and the plane+0x50 "needs-decode" gate that
             *     gates the frame-output PUT (all prior PUTs went to the 0x927E80
             *     control block, never a plane). This tells us whether the missing
             *     output EA is a Bink/PPU-layer field (this descriptor) or a SPURS
             *     taskset-context field (LS 0x2700, below).
             * (2) LBP_REAL_POLICY: run the REAL lifted taskset policy to build its
             *     SpursTasksetContext and diff it against the C reimpl build_context
             *     planted in `ls` -- shows exactly which fields differ. */
            if (__builtin_expect(image_id == 3, 0)) {
                extern uint8_t* vm_base;
                uint32_t arg = args_ea;
                /* SPU DMA maps EAs as vm_base + (uint32_t)ea with NO masking
                 * (spu_dma.h:186); vm_base spans the full 4GB so VRAM 0xC0000000+
                 * is directly addressable. (The earlier &0x0FFFFFFF mask read main
                 * code at 0x10B88 instead of the real VRAM descriptor.) */
                #define RDBE32(base, off) (((uint32_t)(base)[(off)]<<24)|((uint32_t)(base)[(off)+1]<<16)| \
                                           ((uint32_t)(base)[(off)+2]<<8)|(base)[(off)+3])
                if (vm_base && arg >= 0x10000) {
                    const uint8_t* d = vm_base + arg;         /* FULL EA, no mask */
                    fprintf(stderr, "[bink-desc] arg=0x%08X 256B work-descriptor:", arg);
                    uint32_t words[64];
                    for (int i = 0; i < 256; i += 16) {
                        fprintf(stderr, "\n   +%03X:", i);
                        for (int k = 0; k < 16; k += 4) {
                            uint32_t w = RDBE32(d, i+k); words[(i+k)/4] = w;
                            fprintf(stderr, " %08X", w);
                        }
                    }
                    fprintf(stderr, "\n");
                    /* Follow each plausible pointer one level: dump +0x00..+0x60 so
                     * the output-plane EA + the plane+0x50 "needs-decode" gate show. */
                    for (int wi = 0; wi < 64; wi++) {
                        uint32_t p = words[wi];
                        if (p < 0x10000 || (p >= 0x50000000u && p < 0xC0000000u)) continue;
                        const uint8_t* q = vm_base + p;
                        fprintf(stderr, "  [desc+%02X]=0x%08X -> +00:%08X +40:%08X +50:%08X(gate) +54:%08X\n",
                                wi*4, p, RDBE32(q,0), RDBE32(q,0x40), RDBE32(q,0x50), RDBE32(q,0x54));
                    }
                    fflush(stderr);
                }
                if ((wl_cfg & SPU_WL_CFG_REAL_POLICY) && taskset_ea) {
                    extern int spurs_run_taskset_policy_probe(uint32_t,uint32_t,uint32_t,
                                                              uint64_t,uint32_t,uint8_t*,uint32_t);
                    /* spurs EA from the taskset header lo32 @ +0x64 (be64 @0x60). */
                    uint32_t ts = taskset_ea;
                    uint32_t spurs_ea = 0;
                    if (vm_base) { const uint8_t* t = vm_base + ts;
                        spurs_ea = RDBE32(t, 0x64);
                        /* Why did the policy exit without dispatching? Dump the task
                         * bitsets it reads (task N = bit 127-N; task 2 = bit 125). */
                        fprintf(stderr, "[taskset-bits] RUNNING=%08X%08X READY=%08X%08X ENABLED=%08X%08X SIGNALLED=%08X%08X WAITING=%08X%08X\n",
                                RDBE32(t,0x00),RDBE32(t,0x04), RDBE32(t,0x10),RDBE32(t,0x14),
                                RDBE32(t,0x30),RDBE32(t,0x34), RDBE32(t,0x40),RDBE32(t,0x44),
                                RDBE32(t,0x50),RDBE32(t,0x54)); }
                    uint8_t real2700[0x180];
                    int st = spurs_run_taskset_policy_probe(ts, taskid, spurs_ea,
                                                            (uint64_t)ts, 3, real2700, sizeof real2700);
                    fprintf(stderr, "[real-pm] status=0x%X -- LS 0x2700 diff (build_context vs real policy):\n", st);
                    for (uint32_t o = 0; o < sizeof real2700; o += 4) {
                        uint32_t bc = ((uint32_t)ls[0x2700+o]<<24)|((uint32_t)ls[0x2700+o+1]<<16)|
                                      ((uint32_t)ls[0x2700+o+2]<<8)|ls[0x2700+o+3];
                        uint32_t rp = ((uint32_t)real2700[o]<<24)|((uint32_t)real2700[o+1]<<16)|
                                      ((uint32_t)real2700[o+2]<<8)|real2700[o+3];
                        if (bc != rp)
                            fprintf(stderr, "   0x%04X: build=%08X real=%08X\n", 0x2700+o, bc, rp);
                    }
                    /* EMPIRICAL TEST (LBP_POLICY_CTX): overlay the REAL policy's
                     * SpursTasksetContext onto binkspu's LS 0x2700, replacing the C
                     * reimpl, then let binkspu run with it. If the movie plane fills
                     * (not green) the policy's fuller ctx is the fix (H1); if still
                     * green, the frame-output gate is Bink-layer (H2). Keeps the
                     * build_context 0x100 kernel ctx (moduleId "TK") intact. */
                    if (wl_cfg & SPU_WL_CFG_POLICY_CTX) {
                        memcpy(ls + 0x2700, real2700, sizeof real2700);
                        fprintf(stderr, "[real-pm] OVERLAID policy ctx onto binkspu LS 0x2700 (LBP_POLICY_CTX)\n");
                    }
                    fflush(stderr);
                }
                #undef RDBE32
            }
            if (wl_cfg & SPU_WL_CFG_SERIAL) spu_serial_lock_raw();   /* one SPU task runs at a time (LBP_SPU_SERIAL) */
            int32_t rc = spu_run_lifted_job_abi(fn, ls, args_ea, image_id,
                                                1, r3, 0);
            /* YDKJ_CRI_RESUME: a real SPURS task is PERSISTENT -- on yield (num=0)
             * the kernel re-enters it when work is signaled. Our HLE runs it once,
             * so it polls the (concurrently PPU-updated) eaContext, finds no work,
             * yields and exits before the PPU marks work-ready. Approximate the
             * resume by re-running the task (fresh context re-read from eaContext)
             * in a bounded loop until it actually DECODES (a >256B video GET sets
             * g_cri_video_dma) or we time out. This does NOT fake data: the task
             * only decodes if the PPU genuinely populated real work meanwhile. */
            if (is_cri && (wl_cfg & SPU_WL_CFG_CRI_RESUME) && !g_cri_video_dma) {
                for (int attempt = 0; attempt < 400 && !g_cri_video_dma; attempt++) {
#ifdef _WIN32
                    Sleep(3);
#else
                    /* The pause is the point: it is the window in which the
                     * PPU marks work ready. Without it the 400 attempts are
                     * spent before the producer runs at all. */
                    { struct timespec _d = { 0, 3 * 1000 * 1000 }; nanosleep(&_d, NULL); }
#endif
                    memset(ls, 0, SPU_LS_SIZE);
                    uint32_t e2 = 0;
                    if (!spu_elf_load_to_ls(image, image_size, ls, &e2)) break;
                    rc = spu_run_lifted_job_abi(fn, ls, args_ea, image_id,
                                                1, r3, 0);
                    if (g_cri_video_dma) {
                        fprintf(stderr, "[cri] RESUME: cri task DECODED real video (attempt %d)\n", attempt);
                        break;
                    }
                }
                if (!g_cri_video_dma)
                    fprintf(stderr, "[cri] RESUME: no work-ready after 400 polls (PPU never marked work)\n");
                fflush(stderr);
            }
            /* YDKJ_CRI_WAKE probe: on cri task (image 22) completion, wake any PPU
             * completion-waiter (the SPU->PPU cellSpursEventFlag completion isn't
             * propagated yet). Tests whether the game then advances to draw content. */
            if (is_cri && (wl_cfg & SPU_WL_CFG_CRI_WAKE)) {
                extern void ydkj_wake_all_event_flags(void);
                ydkj_wake_all_event_flags();
                fprintf(stderr, "[cri] YDKJ_CRI_WAKE: woke all event-flag waiters on cri completion\n");
            }
            /* SPU_LS_DUMP=<prefix>: write this job's whole local store when it
             * ends. A reference dump from real hardware is a full local store,
             * so the only way to ask "what ELSE is different" -- rather than
             * checking one guessed word at a time -- is to diff all 256 KB. */
            if (wl_cfg & SPU_WL_CFG_LS_DUMP) {
                const char* pfx = s_wl_ls_dump_pfx;
                char path[512];
                snprintf(path, sizeof path, "%s_img%d.bin", pfx, image_id);
                FILE* f = fopen(path, "wb");
                if (f) { fwrite(ls, 1, SPU_LS_SIZE, f); fclose(f);
                    fprintf(stderr, "[spu_workload] wrote local store -> %s\n", path); }
            }
            fprintf(stderr, "[spu_workload] async image=%d RETURNED rc=%d "
                    "(job ran to completion, did not loop)\n", image_id, rc);
            if (wl_cfg & SPU_WL_CFG_SERIAL) spu_serial_unlock_raw();
            if (taskset_ea) spu_taskset_task_exited(taskset_ea, taskid);
        }
        /* Persistent LS is retained in its taskset slot for the next task; a
         * per-dispatch LS is freed. */
        if (!ts_slot) free(ls);
    }
    if (ts_slot) {
#ifdef _WIN32
        ReleaseSRWLockExclusive(&ts_slot->lock);
#else
        pthread_mutex_unlock(&ts_slot->lock);
#endif
    }
    free(j);
}

/* v110: 1 on the async SPU task thread (inFamous: the FIOS streaming task). spu_channels.c's GETLLAR
 * spin backoff then waits on the context's channel CV (woken by the PPU's store to the reserved
 * queue line) instead of SwitchToThread-yielding for thousands of polls. */
#if defined(_MSC_VER)
__declspec(thread) int g_spu_async_task_tls = 0;
#else
__thread int g_spu_async_task_tls = 0;
#endif
#ifdef _WIN32
static DWORD WINAPI spu_async_thread(LPVOID p) {
    g_spu_async_task_tls = 1;
    /* Reserve handler headroom so a stack overflow in lifted SPU code (e.g. a
     * runaway brsl recursion) can actually reach the STACKOVERFLOW reporter
     * instead of killing the process silently with 0x80000001. */
    { ULONG g = 256 * 1024; SetThreadStackGuarantee(&g); }
    /* v108 SPU_TASK_PCORE (default 1; 0 = off): the async SPU task thread -- in inFamous the ONE
     * such thread is the FIOS streaming task (img 2) -- ran unpinned at NORMAL priority while ~20
     * main/FIFO/SPURS threads are pinned to the 16 P-core CPUs at ABOVE_NORMAL/HIGHEST, so Windows
     * kept it on E-cores. Its ~1.5-2.7 ms per request round trip is the whole streaming throughput
     * (play107 trace: the 3 fios mediathreads hold lwmutex 0x48D00130 back to back, 94% of each
     * hold in cellSpursEventFlagWait on this task) -> ~105 chunks/s -> ~1 s world-movement hitches
     * on read bursts. Same treatment as the SPURS lanes: P-cores, ABOVE_NORMAL. */
    { if (spu_wl_cfg_get() & SPU_WL_CFG_TASK_PCORE) {
        extern void ps3_thread_prefer_pcores(const char*, int);
        ps3_thread_prefer_pcores("SPU async task", THREAD_PRIORITY_ABOVE_NORMAL); } }
    { extern void ps3_prof_register_task_thread(void); ps3_prof_register_task_thread(); }   /* v109 */
    spu_async_run((spu_async_job*)p);
    /* Nothing on this stack may stay in the lock-line reserver set. */
    { ULONG_PTR lo, hi; GetCurrentThreadStackLimits(&lo, &hi);
      extern void spu_coh_forget_range(uintptr_t, uintptr_t);
      spu_coh_forget_range((uintptr_t)lo, (uintptr_t)hi); }
    return 0;
}
#else
static void* spu_async_thread(void* p) { g_spu_async_task_tls = 1; spu_async_run((spu_async_job*)p); return NULL; }
#endif

/* Cold: capped miss logging + optional image dump, out of the job dispatch path. */
static SPU_WL_NOINLINE void spu_job_miss_slow(uint64_t fp, uint32_t image_size,
                                              uint32_t job_ea, const uint8_t* image)
{
    /* Capped: an unlifted job a title dispatches every frame (Tornado
     * Outbreak's Wwise audio jobs) wrote 2 GB of these in three minutes,
     * and the logging itself distorts guest timing. */
    static unsigned long long miss_n = 0;
    if (++miss_n <= 32 || miss_n % 100000 == 0)
        fprintf(stderr, "[spurs-job] dispatch MISS fp=0x%016llX size=%u job=0x%08X (#%llu)\n",
                (unsigned long long)fp, image_size, job_ea, miss_n);
    /* SPU_DUMP_MISS=<dir>: write the unrecognised image out so it can be
     * lifted and registered. SPURS job binaries are raw code+data blobs
     * the title loads from its own data files -- unlike sys_spu_image
     * programs they are NOT embedded ELFs in the EBOOT, so
     * tools/extract_spu_images.py cannot find them and this is the only
     * place the bytes exist. One file per fingerprint. */
    if (spu_wl_cfg_get() & SPU_WL_CFG_DUMP_MISS)
        spu_dump_miss_image("[spurs-job] dumped ->", fp, image, image_size);
}

static SPU_WL_NOINLINE int spu_job_dispatch_verbose(spu_lifted_entry_fn fn, int image_id,
                                                    uint32_t job_ea, uint32_t job_desc_size,
                                                    uint64_t fp)
{
    fprintf(stderr, "[spurs-job] dispatch HIT fp=0x%016llX image=%d job=0x%08X\n",
            (unsigned long long)fp, image_id, job_ea);
    fflush(stderr);
    const int rc = spu_run_spurs_job(fn, image_id, job_ea, job_desc_size);
    fprintf(stderr, "[spurs-job] job 0x%08X RETURNED rc=%d\n", job_ea, rc);
    fflush(stderr);
    return 1;
}
int spu_workload_dispatch_job(const uint8_t* image, uint32_t image_size,
                              uint32_t job_ea, uint32_t job_desc_size)
{
    if (!image || image_size == 0) return 0;

    uint64_t fp = spu_workload_fingerprint(image, image_size);
    spu_workload_entry* e = wl_find(fp);
    spu_lifted_entry_fn fn = e ? e->fn : NULL;
    int image_id = e ? e->image_id : 0;
    if (!fn) { spu_job_miss_slow(fp, image_size, job_ea, image); return 0; }
    /* Two lines plus two explicit flushes PER JOB. A title running its audio
     * chain does ~1500 jobs/s, so this alone was ~6k writes/s through one FILE
     * lock, and it starved the guest threads competing for that lock badly
     * enough to change what the title does (see ps3_log.h). Milestones stay;
     * the per-job pair is verbose-only. */
    if (__builtin_expect(ps3_log_verbose(), 0))
        return spu_job_dispatch_verbose(fn, image_id, job_ea, job_desc_size, fp);
    (void)spu_run_spurs_job(fn, image_id, job_ea, job_desc_size);
    return 1;
}

/* ---- SPURS task signal channel (real WAIT_SIGNAL semantics) --------------
 *
 * Mirrors the kernel/RPCS3 contract (spursTasksetProcessSyscall):
 *   - _cellSpursSendSignal / cellSpursEventFlagSet mark the task's bit in the
 *     taskset's `signalled` bitset (BE, in the GUEST CellSpursTaskset) and
 *     wake it if sleeping.
 *   - The WAIT_SIGNAL taskset syscall consumes a pending signal, or sleeps
 *     the task until one arrives (POLL_SIGNAL-then-wait, no lost wakeups:
 *     the guest bit is set under the same lock the waiter checks it).
 * The bitset is guest state (SPU-visible); the host lock/condvar exist only
 * to block and wake the task's host thread. */
#include "../../libs/spurs/spurs_taskset.h"

#ifdef _WIN32
static spu_wl_cl_mutex s_sig_lock = SPU_WL_CL_MUTEX_INIT;
static CONDITION_VARIABLE s_sig_cv;   /* zero-init == CONDITION_VARIABLE_INIT */
#else
static spu_wl_cl_mutex s_sig_lock = SPU_WL_CL_MUTEX_INIT;
static pthread_cond_t  s_sig_cv   = PTHREAD_COND_INITIALIZER;
#endif
static int s_sig_waiters = 0;         /* threads inside the wait loop; s_sig_lock */

/* Which (taskset, task) pairs are currently parked in WAIT_SIGNAL.
 *
 * A PPU->SPU event-flag Set must be able to reach a task that parked WITHOUT
 * registering a wait slot in the flag: our Set path only signalled tasks listed
 * in the flag`s `used` bitmask, so such a task slept forever while the producer`s
 * memory looked perfectly intact. Same failure class canersaka documented for
 * SPURS queues in Yakuza Dead Souls ("the HLE previously woke only its host
 * condvar, which lifted SPU consumer tasks never wait on").
 *
 * ponytail: deliberately lock-free and racy. A missed entry costs one 1s poll
 * timeout in the waiter; a stale entry costs one spurious signal, which is safe
 * because signals are LATCHED in guest state (CSTS_SIGNALLED) and every wait
 * loop re-checks its own predicate. Add a lock only if this ever needs to be
 * authoritative rather than a hint. */
void spu_taskset_signal_task(uint32_t taskset_ea, uint32_t taskId);  /* defined below */

#define SPU_PARKED_MAX 64
static uint64_t s_parked[SPU_PARKED_MAX];   /* (taskset<<32)|(taskId+1), 0 = free */
static uint32_t s_parked_obj[SPU_PARKED_MAX];  /* LS[0x2FD0] wait object, 0 = unknown */
static uint64_t s_parked_mask = 0;             /* occupied bits in s_parked[0..63] */
/* Per-thread last parked slot (index+1, 0 = none): a task parks and unparks
 * its own entry in sequence, so the unpark validates-and-hits without scanning
 * the parked mask. Recycled/short entries fall back to the full scan. */
#if defined(_MSC_VER)
static __declspec(thread) uint32_t s_parked_hint1;
#else
static __thread uint32_t s_parked_hint1;
#endif

/* Object-addressed queue wakeups may race the task's transition into PARKED.
 * Keep a one-shot object latch, analogous to s_wake_latch below but usable by
 * producers which know the LFQueue wait slot rather than its taskset. */
#define SPU_OBJ_WAKE_MAX 16
static SPU_WL_ALIGN uint32_t s_obj_wake[SPU_OBJ_WAKE_MAX];
static SPU_WL_ALIGN uint32_t s_obj_wake_count[SPU_OBJ_WAKE_MAX];
static uint32_t s_obj_wake_mask = 0;           /* occupied bits in s_obj_wake[0..15] */
static SPU_WL_ALIGN volatile unsigned long s_sig_sent[128];
static SPU_WL_ALIGN volatile unsigned long s_sig_consumed[128];
static spu_wl_cl_latch_stats s_obj_latch;

static inline int spu_workload_fast_runtime(void)
{
    return spu_wl_fast_runtime(spu_wl_cfg_get());
}

/* 2026-10-03: the parked list + object latch are now guarded by one lock. The
 * lock-free version lost wakeups (inFamous FIOS task, Windows): parked_add
 * checked the latch (empty) -> the PPU LFQueuePush published the latch and
 * scanned the parked list (empty, parked_matches=0) -> parked_add inserted and
 * the task slept in WAIT_SIGNAL forever with the latch still set. Taking the
 * lock makes "check latch + insert" and "publish latch + scan" atomic w.r.t.
 * each other. Wakers collect the keys under s_park_lock, release it, and only
 * then call spu_taskset_signal_task (s_sig_lock), so the two locks are never
 * held nested and guest-memory/condvar work cannot stall park/unpark. */
#ifdef _WIN32
static spu_wl_cl_mutex s_park_lock = SPU_WL_CL_MUTEX_INIT;
#define PARK_LOCK()   AcquireSRWLockExclusive(&s_park_lock.v)
#define PARK_UNLOCK() ReleaseSRWLockExclusive(&s_park_lock.v)
#else
static spu_wl_cl_mutex s_park_lock = SPU_WL_CL_MUTEX_INIT;
#define PARK_LOCK()   pthread_mutex_lock(&s_park_lock.v)
#define PARK_UNLOCK() pthread_mutex_unlock(&s_park_lock.v)
#endif

void spu_taskset_parked_add(uint32_t taskset_ea, uint32_t taskId, uint32_t wait_obj)
{
    uint64_t key = ((uint64_t)taskset_ea << 32) | (uint64_t)(taskId + 1);
    const int wl_cfg = spu_wl_cfg_get();
    if (__builtin_expect(!spu_wl_fast_runtime(wl_cfg), 0)) {
        static spu_wl_cl_int s_log_n;
        if (spu_wl_load_int(&s_log_n.v) < 24 &&
            __atomic_add_fetch(&s_log_n.v, 1, __ATOMIC_RELAXED) <= 24)
            fprintf(stderr, "[spu_workload] parked_add taskset=0x%08X task=%u obj=0x%08X\n",
                    taskset_ea, taskId, wait_obj);
    }
    PARK_LOCK();
    if (wait_obj && s_obj_wake_mask != 0) {
        uint32_t wm = s_obj_wake_mask;
        while (wm) {
            int i = spu_wl_ctz32(wm);
            wm &= wm - 1u;
            if (s_obj_wake[i] == wait_obj) {
                if (s_obj_wake_count[i]) s_obj_wake_count[i]--;
                if (!s_obj_wake_count[i]) { s_obj_wake[i] = 0; s_obj_wake_mask &= ~(1u << i); }
                s_obj_latch.hits++;   /* under PARK_LOCK */
                PARK_UNLOCK();
                /* Signal outside PARK_LOCK: s_sig_lock / guest-memory
                 * coherence and diagnostics must not block parked_add/del. */
                if (!spu_wl_fast_runtime(wl_cfg))
                    fprintf(stderr, "[spu_workload] consumed object wake obj=0x%08X\n", wait_obj);
                s_parked_hint1 = 0;
                spu_taskset_signal_task(taskset_ea, taskId);
                return;
            }
        }
    }
    uint64_t free_m = ~s_parked_mask;
    if (__builtin_expect(free_m != 0, 1)) {
        int i = spu_wl_ctz64(free_m);
        s_parked_obj[i] = wait_obj;
        s_parked[i] = key;
        s_parked_mask |= (1ULL << i);
        s_parked_hint1 = (uint32_t)i + 1u;
    } else {
        s_parked_hint1 = 0;
    }
    PARK_UNLOCK();
}

void spu_taskset_parked_del(uint32_t taskset_ea, uint32_t taskId)
{
    uint64_t key = ((uint64_t)taskset_ea << 32) | (uint64_t)(taskId + 1);
    PARK_LOCK();
    const uint32_t hint = s_parked_hint1;
    if (__builtin_expect(hint != 0 && hint <= SPU_PARKED_MAX, 1)) {
        const int i = (int)hint - 1;
        if (s_parked[i] == key) {
            s_parked[i] = 0;
            s_parked_mask &= ~(1ULL << i);
            s_parked_hint1 = 0;
            PARK_UNLOCK();
            return;
        }
    }
    uint64_t pm = s_parked_mask;
    while (pm) {
        int i = spu_wl_ctz64(pm);
        pm &= pm - 1ULL;
        if (s_parked[i] == key) {
            s_parked[i] = 0;
            s_parked_mask &= ~(1ULL << i);
            break;
        }
    }
    s_parked_hint1 = 0;
    PARK_UNLOCK();
}

/* Event bits owed to a task, keyed by the OBJECT it waits on (flag - 0x80).
 *
 * Writing the bits at Set time loses a race: the guest reads them from
 * object+0x30 immediately on resuming, and a task that took the latched-wake
 * path was never parked for the Set to target. So the Set only RECORDS what is
 * owed, and the WAIT_SIGNAL handler writes it into guest memory just before it
 * hands control back -- at which point the guest cannot yet have read it. */
#define SPU_EFBITS_MAX 16
/* One 64-bit atomic word per slot: (u32 obj << 32) | u16 owed bits, 0 = free.
 * Lock-free CAS post/take (each slot on its own cache line) keeps the PPU/SPU
 * EventFlag Set path off the spinlock and avoids contending different objects
 * (the old packed arrays put all 16 entries on one line). */
typedef struct { SPU_WL_ALIGN volatile uint64_t w; } spu_efbits_slot;
static spu_efbits_slot s_efbits[SPU_EFBITS_MAX];
static spu_wl_cl_int s_efbits_n;        /* lock-free fast-path gate */
/* Per-thread last-hit slot hint: a task/flag repeatedly posts to or takes
 * from the same object, so validate-and-hit avoids hashing and probing the
 * rest of the table; every hit re-checks the stored owner so a recycled slot
 * falls back to the full lookup. */
#if defined(_MSC_VER)
static __declspec(thread) uint32_t s_efbits_hint_obj;
static __declspec(thread) unsigned s_efbits_hint_idx;
#else
static __thread uint32_t s_efbits_hint_obj;
static __thread unsigned s_efbits_hint_idx;
#endif

/* Hash the object EA to a probe start so several live wait objects do not all
 * probe slot 0..N in lockstep (each slot is its own cache line). */
static inline unsigned efbits_home(uint32_t obj)
{
    return (unsigned)((obj * 2654435761u) >> 28) & (SPU_EFBITS_MAX - 1u);
}

static SPU_WL_NOINLINE void spu_ef_bits_post_slow(uint32_t obj, uint16_t bits)
{
    const uint64_t want_new = ((uint64_t)obj << 32) | (uint32_t)bits;
    const unsigned start = efbits_home(obj);
    for (unsigned n = 0; n < SPU_EFBITS_MAX; n++) {
        const unsigned i = (start + n) & (SPU_EFBITS_MAX - 1u);
        /* Initial probe load is relaxed: the CAS below carries acquire/release
         * when the slot is claimed or merged. */
        uint64_t w = __atomic_load_n(&s_efbits[i].w, __ATOMIC_RELAXED);
        for (;;) {
            const uint32_t owner = (uint32_t)(w >> 32);
            if (owner == obj) {
                if (((uint16_t)(w & 0xFFFFu) & bits) == bits) {
                    s_efbits_hint_obj = obj; s_efbits_hint_idx = i;
                    return;   /* already owed */
                }
                if (__atomic_compare_exchange_n(&s_efbits[i].w, &w, w | (uint64_t)bits,
                                                0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                    s_efbits_hint_obj = obj; s_efbits_hint_idx = i;
                    return;
                }
                continue;   /* word changed; re-evaluate this slot */
            }
            if (w == 0) {
                if (__atomic_compare_exchange_n(&s_efbits[i].w, &w, want_new,
                                                0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                    __atomic_add_fetch(&s_efbits_n.v, 1, __ATOMIC_RELEASE);
                    s_efbits_hint_obj = obj; s_efbits_hint_idx = i;
                    return;
                }
                continue;
            }
            break;   /* occupied by another object -> next probe slot */
        }
    }
}

void spu_ef_bits_post(uint32_t obj, uint16_t bits)
{
    if (!obj || !bits) return;
    if (__builtin_expect(obj == s_efbits_hint_obj, 1)) {
        const unsigned i = s_efbits_hint_idx & (SPU_EFBITS_MAX - 1u);
        uint64_t w = __atomic_load_n(&s_efbits[i].w, __ATOMIC_RELAXED);
        if ((uint32_t)(w >> 32) == obj) {
            for (;;) {
                if (((uint16_t)(w & 0xFFFFu) & bits) == bits) return;   /* already owed */
                if (__atomic_compare_exchange_n(&s_efbits[i].w, &w, w | (uint64_t)bits,
                                                0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
                    return;
                if ((uint32_t)(w >> 32) != obj) break;   /* recycled: full lookup */
            }
        } else if (w == 0) {
            const uint64_t want_new = ((uint64_t)obj << 32) | (uint32_t)bits;
            if (__atomic_compare_exchange_n(&s_efbits[i].w, &w, want_new,
                                            0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                __atomic_add_fetch(&s_efbits_n.v, 1, __ATOMIC_RELEASE);
                return;
            }
        }
    }
    spu_ef_bits_post_slow(obj, bits);
}

/* Take (and clear) whatever is owed to `obj`. 0 = nothing pending. */
uint16_t spu_ef_bits_take(uint32_t obj)
{
    if (!obj || __builtin_expect(spu_wl_load_int_acq(&s_efbits_n.v) == 0, 1)) return 0;
    if (__builtin_expect(obj == s_efbits_hint_obj, 1)) {
        const unsigned i = s_efbits_hint_idx & (SPU_EFBITS_MAX - 1u);
        uint64_t w = __atomic_load_n(&s_efbits[i].w, __ATOMIC_RELAXED);
        while (w) {
            if ((uint32_t)(w >> 32) != obj) break;
            if (__atomic_compare_exchange_n(&s_efbits[i].w, &w, 0ull,
                                            0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                __atomic_sub_fetch(&s_efbits_n.v, 1, __ATOMIC_RELEASE);
                return (uint16_t)(w & 0xFFFFu);
            }
            /* changed (e.g. post merged more bits): retry with new value */
        }
    }
    const unsigned start = efbits_home(obj);
    for (unsigned n = 0; n < SPU_EFBITS_MAX; n++) {
        const unsigned i = (start + n) & (SPU_EFBITS_MAX - 1u);
        uint64_t w = __atomic_load_n(&s_efbits[i].w, __ATOMIC_RELAXED);
        while (w) {
            if ((uint32_t)(w >> 32) != obj) break;
            if (__atomic_compare_exchange_n(&s_efbits[i].w, &w, 0ull,
                                            0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                __atomic_sub_fetch(&s_efbits_n.v, 1, __ATOMIC_RELEASE);
                s_efbits_hint_obj = obj; s_efbits_hint_idx = i;
                return (uint16_t)(w & 0xFFFFu);
            }
            /* changed (e.g. post merged more bits): retry with new value */
        }
    }
    return 0;
}

/* A direction-2 Set that finds NOBODY parked yet is a lost wakeup: the task
 * parks a moment later and sleeps through the signal it was meant to get. Latch
 * one pending wake per taskset; the next task to park consumes it instead of
 * sleeping. One bit, not a counter -- SPURS signals are latched, not queued, so
 * two Sets before a park must not buy two passes through the wait. */
#define SPU_WAKE_LATCH_MAX 16
static spu_wl_cl_lock s_wake_lk;
static SPU_WL_ALIGN uint32_t s_wake_latch[SPU_WAKE_LATCH_MAX];   /* taskset EA, 0 = free */
static uint32_t s_wake_latch_mask = 0;  /* occupied bits in s_wake_latch */
static spu_wl_cl_int s_wake_latch_n;    /* lock-free fast-path gate */
#define WAKE_LOCK()   spu_wl_spin_lock(&s_wake_lk.v)
#define WAKE_UNLOCK() spu_wl_spin_unlock(&s_wake_lk.v)

void spu_taskset_latch_wake(uint32_t taskset_ea)
{
    if (!taskset_ea) return;
    WAKE_LOCK();
    uint32_t wm = s_wake_latch_mask;
    while (wm) {
        int i = spu_wl_ctz32(wm);
        wm &= wm - 1u;
        if (s_wake_latch[i] == taskset_ea) { WAKE_UNLOCK(); return; } /* already latched */
    }
    uint32_t free_m = (~s_wake_latch_mask) & ((1u << SPU_WAKE_LATCH_MAX) - 1u);
    if (free_m) {
        int i = spu_wl_ctz32(free_m);
        s_wake_latch[i] = taskset_ea;
        s_wake_latch_mask |= (1u << i);
        spu_wl_store_int_rel(&s_wake_latch_n.v, spu_wl_load_int(&s_wake_latch_n.v) + 1);
    }
    WAKE_UNLOCK();
}

/* Consume a latched wake for this taskset. Returns 1 if one was pending. */
int spu_taskset_consume_wake(uint32_t taskset_ea)
{
    if (!taskset_ea || __builtin_expect(spu_wl_load_int_acq(&s_wake_latch_n.v) == 0, 1)) return 0;
    WAKE_LOCK();
    int hit = 0;
    uint32_t wm = s_wake_latch_mask;
    while (wm) {
        int i = spu_wl_ctz32(wm);
        wm &= wm - 1u;
        if (s_wake_latch[i] == taskset_ea) {
            s_wake_latch[i] = 0;
            s_wake_latch_mask &= ~(1u << i);
            spu_wl_store_int_rel(&s_wake_latch_n.v, spu_wl_load_int(&s_wake_latch_n.v) - 1);
            hit = 1;
            break;
        }
    }
    WAKE_UNLOCK();
    return hit;
}

/* Signal every task of `taskset_ea` currently parked. Returns how many. */
/* Wake only the task parked on `wait_obj` (0 = any task of the taskset).
 * The guest names its wait object in the WAIT_SIGNAL argument, and for YDKJ`s
 * CRI tasks the flag the PPU sets is exactly wait_obj + 0x80 -- so a Set can
 * address the one task that was waiting for it instead of every parked task. */
static SPU_WL_NOINLINE int spu_taskset_signal_parked_obj_locked(uint32_t taskset_ea, uint32_t wait_obj)
{
    uint64_t sig[SPU_PARKED_MAX];
    int n = 0;
    uint64_t pm = s_parked_mask;
    while (pm) {
        int i = spu_wl_ctz64(pm);
        pm &= pm - 1ULL;
        uint64_t k = s_parked[i];
        if ((uint32_t)(k >> 32) != taskset_ea) continue;
        if (wait_obj && s_parked_obj[i] && s_parked_obj[i] != wait_obj) continue;
        sig[n++] = k;
    }
    PARK_UNLOCK();
    for (int j = 0; j < n; j++)
        spu_taskset_signal_task(taskset_ea, (uint32_t)(sig[j] & 0xFFFFFFFFu) - 1u);
    return n;
}

int spu_taskset_signal_parked_obj(uint32_t taskset_ea, uint32_t wait_obj)
{
    if (!taskset_ea) return 0;
    PARK_LOCK();
    if (__builtin_expect(s_parked_mask == 0, 0)) { PARK_UNLOCK(); return 0; }
    return spu_taskset_signal_parked_obj_locked(taskset_ea, wait_obj);
}

/* Queue producers know the guest wait-object address but not necessarily the
 * owning taskset (CellSpursLFQueue stores a CellSpurs owner at +0x70). Locate
 * the parked task by that object across tasksets and deliver the normal latched
 * task signal. This keeps the queue HLE independent of title-specific taskset
 * addresses. */
static SPU_WL_NOINLINE int spu_taskset_signal_parked_any_locked(uint32_t wait_obj)
{
    uint64_t sig[SPU_PARKED_MAX];
    int n = 0;
    uint64_t pm = s_parked_mask;
    while (pm) {
        int i = spu_wl_ctz64(pm);
        pm &= pm - 1ULL;
        uint64_t k = s_parked[i];
        if (wait_obj && s_parked_obj[i] != wait_obj) continue;
        sig[n++] = k;
    }
    if (!n && wait_obj) s_obj_latch.sets++;   /* under PARK_LOCK */
    if (n && wait_obj) {
        uint32_t wm = s_obj_wake_mask;
        while (wm) {
            int i = spu_wl_ctz32(wm);
            wm &= wm - 1u;
            if (s_obj_wake[i] == wait_obj) {
                uint32_t take = (uint32_t)n;
                if (take > s_obj_wake_count[i]) take = s_obj_wake_count[i];
                s_obj_wake_count[i] -= take;
                if (!s_obj_wake_count[i]) { s_obj_wake[i] = 0; s_obj_wake_mask &= ~(1u << i); }
                break;
            }
        }
    }
    PARK_UNLOCK();
    /* Signal outside PARK_LOCK (see spu_taskset_signal_parked_obj). */
    for (int j = 0; j < n; j++)
        spu_taskset_signal_task((uint32_t)(sig[j] >> 32),
                                (uint32_t)(sig[j] & 0xFFFFFFFFu) - 1u);
    return n;
}

static spu_wl_cl_int s_parked_any_log_n;
static SPU_WL_NOINLINE void signal_parked_any_log(uint32_t wait_obj, int n)
{
    if (spu_wl_load_int(&s_parked_any_log_n.v) < 24 &&
        __atomic_add_fetch(&s_parked_any_log_n.v, 1, __ATOMIC_RELAXED) <= 24)
        fprintf(stderr, "[spu_workload] object wake obj=0x%08X parked_matches=%d\n",
                wait_obj, n);
}

int spu_taskset_signal_parked_any(uint32_t wait_obj)
{
    /* Publish first so a task entering parked state concurrently cannot fall
     * through the gap between our scan and its registration. */
    PARK_LOCK();
    if (wait_obj) {
        int stored = 0;
        uint32_t wm = s_obj_wake_mask;
        while (wm) {
            int i = spu_wl_ctz32(wm);
            wm &= wm - 1u;
            if (s_obj_wake[i] == wait_obj) {
                if (s_obj_wake_count[i] != UINT32_MAX) s_obj_wake_count[i]++;
                stored = 1;
                break;
            }
        }
        if (!stored) {
            uint32_t free_w = (~s_obj_wake_mask) & ((1u << SPU_OBJ_WAKE_MAX) - 1u);
            if (free_w) {
                int i = spu_wl_ctz32(free_w);
                s_obj_wake_count[i] = 1;
                s_obj_wake[i] = wait_obj;
                s_obj_wake_mask |= (1u << i);
            }
        }
    }
    int n;
    if (__builtin_expect(s_parked_mask == 0, 0)) {
        if (wait_obj) s_obj_latch.sets++;   /* under PARK_LOCK */
        PARK_UNLOCK();
        n = 0;
    } else {
        n = spu_taskset_signal_parked_any_locked(wait_obj);
    }
    if (__builtin_expect(!spu_workload_fast_runtime(), 0) &&
        __builtin_expect(spu_wl_load_int(&s_parked_any_log_n.v) < 24, 0))
        signal_parked_any_log(wait_obj, n);
    return n;
}

/* Deliver a signal to a task (callable from any PPU/host thread). */
/* Lost-wakeup diagnostics: signals delivered vs. consumed per task (task id
 * low 7 bits; tasksets are not distinguished -- this title has one that waits).
 * Printed when a WAIT_SIGNAL has slept for a while: sent > consumed means a
 * delivered signal bit was wiped by someone else's store; sent == consumed
 * means nobody signalled. */
/* Host-side shadow of CSTS_SIGNALLED (2026-10-03). The guest bit lives in the
 * taskset's first cache line, which guest code also rewrites as a whole (a
 * stale whole-line store): inFamous' FIOS task slept forever with the queue
 * non-empty and "signals sent=21 consumed=19" -- two delivered signal bits
 * were wiped. The shadow cannot be overwritten by the guest, and WAIT_SIGNAL
 * accepts either. Accessed only under s_sig_lock. SPU_SIG_SHADOW=0 disables. */
#define SPU_SIG_SHADOW_MAX 64
#define SPU_SIG_SHADOW_HASH 128
static uint32_t s_shadow_ts[SPU_SIG_SHADOW_MAX];
static uint8_t  s_shadow_task[SPU_SIG_SHADOW_MAX];
static uint8_t  s_shadow_pend[SPU_SIG_SHADOW_MAX];
static uint8_t  s_shadow_hash[SPU_SIG_SHADOW_HASH];   /* slot + 1, 0 = empty */
static int      s_shadow_n = 0;
/* Per-thread last-hit shadow slot (index+1, 0 = none). Entries are never
 * removed and their (ts, task) key never changes once created, so validating
 * the key skips the hash/probe on repeated signals and waits. */
#if defined(_MSC_VER)
static __declspec(thread) uint32_t s_shadow_hint_slot1;
#else
static __thread uint32_t s_shadow_hint_slot1;
#endif
static inline unsigned spu_sig_shadow_home(uint32_t ts, uint32_t task)
{
    uint32_t x = ts ^ (task * 2654435761u);
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x & (SPU_SIG_SHADOW_HASH - 1u);
}
static SPU_WL_NOINLINE int spu_sig_shadow_slot(uint32_t ts, uint32_t task, int create)
{
    /* Open-addressed lookup (no entries are ever removed): O(1) probes
     * instead of a linear scan of every shadowed task on each signal/wait. */
    const uint32_t hint1 = s_shadow_hint_slot1;
    if (__builtin_expect(hint1 != 0, 1)) {
        const int hi = (int)hint1 - 1;
        if (s_shadow_ts[hi] == ts && s_shadow_task[hi] == (uint8_t)task)
            return hi;
    }
    const unsigned h = spu_sig_shadow_home(ts, task);
    for (unsigned n = 0; n < SPU_SIG_SHADOW_HASH; n++) {
        const unsigned p = (h + n) & (SPU_SIG_SHADOW_HASH - 1u);
        const unsigned v = s_shadow_hash[p];
        if (!v) {
            if (!create || s_shadow_n >= SPU_SIG_SHADOW_MAX) return -1;
            const int i = s_shadow_n++;
            s_shadow_ts[i] = ts;
            s_shadow_task[i] = (uint8_t)task;
            s_shadow_pend[i] = 0;
            s_shadow_hash[p] = (uint8_t)(i + 1);
            s_shadow_hint_slot1 = (uint32_t)i + 1u;
            return i;
        }
        const int i = (int)v - 1;
        if (s_shadow_ts[i] == ts && s_shadow_task[i] == (uint8_t)task) {
            s_shadow_hint_slot1 = (uint32_t)i + 1u;
            return i;
        }
    }
    return -1;
}
/* Caller holds s_sig_lock and checks SPU_WL_CFG_SIG_SHADOW. */
static void spu_sig_shadow_set(uint32_t ts, uint32_t task)
{
    const uint32_t hint1 = s_shadow_hint_slot1;
    if (__builtin_expect(hint1 != 0, 1)) {
        const int hi = (int)hint1 - 1;
        if (s_shadow_ts[hi] == ts && s_shadow_task[hi] == (uint8_t)task) {
            s_shadow_pend[hi] = 1;
            return;
        }
    }
    int i = spu_sig_shadow_slot(ts, task, 1);
    if (i >= 0) {
        s_shadow_pend[i] = 1;
        s_shadow_hint_slot1 = (uint32_t)i + 1u;
    }
}

/* ---- v106 SPU_TASK_STATS=1: SPURS task timing per 1 s window -------------
 * Per (taskset, task): rounds of work (wait-exit -> next wait-entry = busy time)
 * and wake latency (the later of signal / wait-entry -> resume). For the FIOS
 * streaming task (taskset 0x405C2E00 task 0) this separates "slow at its work"
 * from "slow to be woken" during the read bursts that coincide with the
 * world-movement hitches. Printed only for windows with activity. */
typedef struct {
    uint32_t ts, task; long long sig_us;
    long long runs, act_us, act_max, wakes, lat_us, lat_max, aw;
} TaskStat;
static TaskStat s_tstat[8];
static spu_wl_cl_lock s_tstat_lk;
static long long s_tstat_win;
static long long tstat_us(void)
{
#ifdef _WIN32
    LARGE_INTEGER c, f; QueryPerformanceCounter(&c); QueryPerformanceFrequency(&f);
    return (long long)(c.QuadPart / f.QuadPart) * 1000000LL
         + (long long)((c.QuadPart % f.QuadPart) * 1000000LL / f.QuadPart);
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000000LL + t.tv_nsec / 1000;
#endif
}
static void tstat_lock(void) { spu_wl_spin_lock(&s_tstat_lk.v); }
static void tstat_unlock(void) { spu_wl_spin_unlock(&s_tstat_lk.v); }
static TaskStat* tstat_slot(uint32_t ts, uint32_t task)   /* under the lock */
{
    for (int i = 0; i < 8; i++) {
        if (s_tstat[i].ts == ts && s_tstat[i].task == task) return &s_tstat[i];
        if (!s_tstat[i].ts) { s_tstat[i].ts = ts; s_tstat[i].task = task; return &s_tstat[i]; }
    }
    return NULL;
}
static void tstat_flush(long long now)                     /* under the lock */
{
    extern double ps3_fz_t(void);
    if (!s_tstat_win) { s_tstat_win = now; return; }
    if (now - s_tstat_win < 1000000) return;
    const double w = (now - s_tstat_win) / 1e6;
    for (int i = 0; i < 8 && s_tstat[i].ts; i++) {
        TaskStat* s = &s_tstat[i];
        if (s->runs || s->wakes)
            fprintf(stderr, "[TASK-STATS] t=%.1fs taskset=0x%08X task=%u last %.1fs: %lld rounds, busy %.0f ms "
                            "(%.0f%%, max round %.1f ms) | wake latency mean %.0f us max %.1f ms (%lld signalled wakes, "
                            "%lld unsignalled)\n",
                    ps3_fz_t(), s->ts, s->task, w, s->runs, s->act_us / 1000.0, s->act_us / (w * 10000.0),
                    s->act_max / 1000.0, s->wakes ? (double)s->lat_us / s->wakes : 0.0, s->lat_max / 1000.0,
                    s->wakes, s->aw);
        s->runs = s->act_us = s->act_max = s->wakes = s->lat_us = s->lat_max = s->aw = 0;
    }
    s_tstat_win = now;
}
static SPU_WL_NOINLINE void tstat_signal(uint32_t ts, uint32_t task)
{
    long long now = tstat_us();
    tstat_lock();
    TaskStat* s = tstat_slot(ts, task);
    if (s && !s->sig_us) s->sig_us = now;
    tstat_flush(now);
    tstat_unlock();
}

static spu_wl_cl_int s_sig_log_n;
static SPU_WL_NOINLINE void spu_sig_log_slow(uint32_t taskset_ea, uint32_t taskId)
{
    if (spu_wl_load_int(&s_sig_log_n.v) < 24 &&
        __atomic_add_fetch(&s_sig_log_n.v, 1, __ATOMIC_RELAXED) <= 24)
        fprintf(stderr, "[spu_workload] signal task %u (taskset 0x%08X)\n",
                taskId, taskset_ea);
}

/* SPU_SIG_STATS=1: signals per second per (taskset, task, caller). */
static SPU_WL_NOINLINE void spu_sig_stats_slow(uint32_t taskset_ea, uint32_t taskId, uintptr_t c)
{
    static uint32_t ts[32], tk[32]; static uintptr_t ca[32]; static unsigned cnt[32];
    static unsigned long long t0;
    extern unsigned long long ps3_ms_now(void);
    for (int i = 0; i < 32; i++) {
        if (cnt[i] && ts[i] == taskset_ea && tk[i] == taskId && ca[i] == c) { cnt[i]++; break; }
        if (!cnt[i] && !ts[i]) { ts[i] = taskset_ea; tk[i] = taskId; ca[i] = c; cnt[i] = 1; break; }
    }
    unsigned long long now = ps3_ms_now();
    if (!t0) t0 = now;
    if (now - t0 >= 5000) {
        for (int i = 0; i < 32 && ts[i]; i++) {
            fprintf(stderr, "[sig-stats] taskset=0x%08X task=%u caller=%p %.1f/s\n",
                    ts[i], tk[i], (void*)ca[i], cnt[i] * 1000.0 / (now - t0));
            cnt[i] = 0; ts[i] = 0;
        }
        t0 = now;
    }
}

void spu_taskset_signal_task(uint32_t taskset_ea, uint32_t taskId)
{
    if (!taskset_ea || taskId >= 128) return;
    const int wl_cfg = spu_wl_cfg_get();
    if (__builtin_expect(wl_cfg & SPU_WL_CFG_TASK_STATS, 0)) tstat_signal(taskset_ea, taskId);
#ifdef _WIN32
    AcquireSRWLockExclusive(&s_sig_lock.v);
    s_sig_sent[taskId]++;
    spurs_bitset_set(taskset_ea + CSTS_SIGNALLED, taskId);
    if (wl_cfg & SPU_WL_CFG_SIG_SHADOW) spu_sig_shadow_set(taskset_ea, taskId);
    if (s_sig_waiters > 0) WakeAllConditionVariable(&s_sig_cv);
    ReleaseSRWLockExclusive(&s_sig_lock.v);
#else
    pthread_mutex_lock(&s_sig_lock.v);
    s_sig_sent[taskId]++;
    spurs_bitset_set(taskset_ea + CSTS_SIGNALLED, taskId);
    if (wl_cfg & SPU_WL_CFG_SIG_SHADOW) spu_sig_shadow_set(taskset_ea, taskId);
    if (s_sig_waiters > 0) pthread_cond_broadcast(&s_sig_cv);
    pthread_mutex_unlock(&s_sig_lock.v);
#endif
    /* Fast runtime without signal stats is the production case: one combined
     * test skips both cold diagnostics (was two separate tests per signal). */
    if (__builtin_expect((wl_cfg & (SPU_WL_CFG_SIG_STATS | SPU_WL_CFG_FAST_RUNTIME)) !=
                         SPU_WL_CFG_FAST_RUNTIME, 0)) {
        if (!spu_wl_fast_runtime(wl_cfg) &&
            __builtin_expect(spu_wl_load_int(&s_sig_log_n.v) < 24, 0))
            spu_sig_log_slow(taskset_ea, taskId);
        if (wl_cfg & SPU_WL_CFG_SIG_STATS)
            spu_sig_stats_slow(taskset_ea, taskId, (uintptr_t)__builtin_return_address(0));
    }
}

/* WAIT_SIGNAL from the task side (runs ON the task's host thread, called by
 * the 0xA70 taskset-syscall intercept). Consumes a pending signal or blocks
 * until one is delivered. Returns 0 (the syscall's success rc). */
/* The wait object the current WAIT_SIGNAL names (set by the 0xA70 syscall
 * intercept in spu_channels.c just before it calls us; 0 = unknown). */
#if defined(_MSC_VER)
__declspec(thread) uint32_t g_spu_wait_obj_tls = 0;
#else
__thread uint32_t g_spu_wait_obj_tls = 0;
#endif

/* LFQueue safety net (2026-10-03, inFamous FIOS). A task waiting on a
 * CellSpursLFQueue while that queue holds items it was never woken for is a
 * lost wakeup: two PPU pushes that land while the task is parked collapse into
 * ONE latched signal, the task pops one item and parks again with the second
 * still queued, and its PPU partner (EventFlagWait 0x0002 on 0x405C4700) waits
 * forever -- the 1-in-10 black-screen boot hang. Wake it, at most once per
 * distinct queue state so a task that chooses not to pop cannot spin.
 * SPU_LFQ_AUTOWAKE=0 disables. Layout (CellSyncLFQueue): pop1.m_h1 @+0x00,
 * push1.m_h5 @+0x08, size @+0x10, depth @+0x14, buffer @+0x18. */
static int spu_lfq_looks_valid(uint32_t q)
{
    extern uint8_t* vm_base;
    if (!q || !vm_base || (q & 0x7F)) return 0;
    uint32_t size  = vm_read32(q + 0x10), depth = vm_read32(q + 0x14);
    uint32_t buf   = (uint32_t)vm_read64(q + 0x18) & ~1u;
    return size && size <= 0x4000 && depth && depth <= 0x8000 && buf;
}
static int spu_lfq_should_autowake(uint32_t q, int wl_cfg)
{
    if (!(wl_cfg & SPU_WL_CFG_LFQ_AUTOWAKE) || !spu_lfq_looks_valid(q)) return 0;
    uint16_t pop  = vm_read16(q + 0x00);
    uint16_t push = vm_read16(q + 0x08);
    if (pop == push) return 0;                       /* empty: a real wait */
    static uint32_t last_q[8]; static uint32_t last_state[8];
    uint32_t st = ((uint32_t)push << 16) | pop;
    for (int i = 0; i < 8; i++)
        if (last_q[i] == q) {
            if (last_state[i] == st) return 0;      /* already woke for this state */
            last_state[i] = st; return 1;
        }
    for (int i = 0; i < 8; i++)
        if (!last_q[i]) { last_q[i] = q; last_state[i] = st; return 1; }
    return 0;
}

/* Cold wait diagnostics, kept out of the park/wake fast path. */
static SPU_WL_NOINLINE void wait_signal_entry_log(int n, uint32_t taskId, uint32_t taskset_ea,
                                                  unsigned long long ran_ms)
{
    fprintf(stderr, "[spu_workload] WAIT_SIGNAL#%d enter task=%u taskset=0x%08X ran=%llums\n",
            n, taskId, taskset_ea, ran_ms);
}
static SPU_WL_NOINLINE void wait_signal_lfq_wake_log(uint32_t taskId, uint32_t lfq)
{
    static int _a = 0;
    if (_a < 16 && _a++ < 16)
        fprintf(stderr, "[spu_workload] task %u LFQueue 0x%08X holds unsignalled items "
                        "-> waking (lost-wakeup safety net)\n", taskId, lfq);
}
static SPU_WL_NOINLINE void wait_signal_sleep_log(uint32_t taskId, uint32_t taskset_ea, unsigned secs)
{
    static int _n = 0;
    if (_n >= 16) return;
    _n++;
    fprintf(stderr, "[spu_workload] task %u (taskset 0x%08X) sleeping "
                    "%us in WAIT_SIGNAL (signals sent=%lu consumed=%lu, obj latch sets=%lu hits=%lu)\n",
            taskId, taskset_ea, secs, s_sig_sent[taskId], s_sig_consumed[taskId],
            s_obj_latch.sets, s_obj_latch.hits);
    fflush(stderr);
}
static SPU_WL_NOINLINE void wait_signal_drain_log(uint32_t taskId, uint32_t taskset_ea, unsigned secs)
{
    static int _d = 0;
    if (_d < 24 && _d++ < 24) {
        fprintf(stderr, "[spu_workload] task %u (taskset 0x%08X) WS_DRAIN resume "
                        "after %us (no signal)\n", taskId, taskset_ea, secs);
        fflush(stderr);
    }
}

/* ran= is the wall time this task spent OUT of the wait (decode/mix work per
 * round) -- decisive for "is the Bink decode CPU-bound". TLS: each task runs
 * on its own host thread. */
static _Thread_local unsigned long long s_wait_exit_ms;
static _Thread_local long long s_tst_exit_us, s_tst_entry_us;

static SPU_WL_NOINLINE void wait_signal_entry_diag(uint32_t taskset_ea, uint32_t taskId)
{
    static spu_wl_cl_int s_wait_n;
    int n = __atomic_add_fetch(&s_wait_n.v, 1, __ATOMIC_RELAXED);
    if (n < 200 || (n % 500) == 0) {
        extern unsigned long long ps3_ms_now(void);
        unsigned long long _now = ps3_ms_now();
        wait_signal_entry_log(n, taskId, taskset_ea,
                              s_wait_exit_ms ? (_now - s_wait_exit_ms) : 0ull);
    }
}

/* LBP_SYNC_ACK: taskset sync-lane bookkeeping. On real SPURS the taskset
 * POLICY MODULE advances the per-SPU progress lanes (sync+0x40+16*row:
 * ticket u16 @+0, consumer lanes @+2..) as tasks are processed; our HLE runs
 * the task on a dedicated thread and re-runs the PM ~never, so the lanes froze
 * and the skip path's min-of-lanes barrier (sub_4D3730) hung forever. A task
 * ENTERING WAIT_SIGNAL has by definition drained all work dispatched to it, so
 * advancing the active lanes to the published ticket here is semantically the
 * PM's bookkeeping, batched. Validation gate. */
static SPU_WL_NOINLINE void wait_signal_sync_ack(void)
{
    extern uint32_t g_barrier_sync_watch;
    uint32_t b = g_barrier_sync_watch;
    if (b) {
        for (int row = 0; row < 4; row++) {
            uint32_t p = b + 0x40 + 16u * (uint32_t)row;
            extern uint8_t* vm_base;
            uint16_t ticket = (uint16_t)((vm_base[p] << 8) | vm_base[p+1]);
            for (int lane = 0; lane < 7; lane++) {
                uint32_t la = p + 2 + 2u * (uint32_t)lane;
                uint16_t cur = (uint16_t)((vm_base[la] << 8) | vm_base[la+1]);
                if (cur != 0xFFFF && cur < ticket) {
                    vm_base[la]   = (uint8_t)(ticket >> 8);
                    vm_base[la+1] = (uint8_t)ticket;
                }
            }
        }
        { static int _a = 0; if ((_a < 8 && _a++ < 8))
            fprintf(stderr, "[sync-ack] lanes advanced to tickets (sync=0x%08X)\n", b); }
    }
}

static SPU_WL_NOINLINE void wait_signal_tstat_entry(uint32_t taskset_ea, uint32_t taskId)
{
    long long now = tstat_us();
    tstat_lock();
    TaskStat* s = tstat_slot(taskset_ea, taskId);
    if (s && s_tst_exit_us) {
        long long a = now - s_tst_exit_us;
        s->runs++; s->act_us += a; if (a > s->act_max) s->act_max = a;
    }
    tstat_flush(now);
    tstat_unlock();
    s_tst_entry_us = now;
}

static SPU_WL_NOINLINE void wait_signal_tstat_exit(uint32_t taskset_ea, uint32_t taskId)
{
    long long now = tstat_us();
    tstat_lock();
    TaskStat* s = tstat_slot(taskset_ea, taskId);
    if (s) {
        if (s->sig_us) {
            long long from = s->sig_us > s_tst_entry_us ? s->sig_us : s_tst_entry_us;
            long long l = now - from;
            s->wakes++; s->lat_us += l; if (l > s->lat_max) s->lat_max = l;
            s->sig_us = 0;
        } else s->aw++;
    }
    tstat_unlock();
    s_tst_exit_us = now;
}

/* Cold park/sleep loop for WAIT_SIGNAL (s_sig_lock held on entry and return).
 * Consumes the delivered signal (guest bit, shadow, counter) unless WS_DRAIN
 * resumed the task without one. Returns bit31 = drained, low bits = seconds. */
static SPU_WL_NOINLINE uint32_t wait_signal_park_slow(uint32_t taskset_ea, uint32_t taskId,
                                                      int wl_cfg, int shadow_on, unsigned drain,
                                                      int sh_slot)
{
    int waiting = 0;
    int drained = 0;
    unsigned secs = 0;
#ifdef _WIN32
    /* LFQueue layout / wait-object read is only needed once we actually have
     * to sleep: the common resume path has a pending signal already and skips
     * both guest-memory probes. */
    uint32_t lfq = 0;
    DWORD per_ms = 1000u;
    int lfq_ready = 0;
    unsigned waited_ms = 0;
    for (;;) {
        if (spurs_bitset_test(taskset_ea + CSTS_SIGNALLED, taskId)) break;
        if (shadow_on) {
            if (sh_slot < 0) sh_slot = spu_sig_shadow_slot(taskset_ea, taskId, 0);
            if (sh_slot >= 0 && s_shadow_pend[sh_slot]) break;
        }
        if (!waiting) { s_sig_waiters++; waiting = 1; }
        if (!lfq_ready) {
            lfq = spu_lfq_looks_valid(g_spu_wait_obj_tls) ? g_spu_wait_obj_tls : 0;
            per_ms = lfq ? 10u : 1000u;
            lfq_ready = 1;
        }
        if (!SleepConditionVariableSRW(&s_sig_cv, &s_sig_lock.v, per_ms, 0)) {
            if (lfq && spu_lfq_should_autowake(lfq, wl_cfg)) {
                wait_signal_lfq_wake_log(taskId, lfq);
                break;
            }
            waited_ms += per_ms;
            if (waited_ms < 1000u) continue;
            waited_ms = 0;
            ++secs;
            wait_signal_sleep_log(taskId, taskset_ea, secs);
            if (drain && secs >= drain) { drained = 1; break; }
        }
    }
#else
    /* LFQueue layout / wait-object read is only needed once we actually have
     * to sleep: the common resume path has a pending signal already and skips
     * both guest-memory probes. */
    uint32_t lfq = 0;
    unsigned per_ms = 1000u;
    int lfq_ready = 0;
    unsigned waited_ms = 0;
    for (;;) {
        if (spurs_bitset_test(taskset_ea + CSTS_SIGNALLED, taskId)) break;
        if (shadow_on) {
            if (sh_slot < 0) sh_slot = spu_sig_shadow_slot(taskset_ea, taskId, 0);
            if (sh_slot >= 0 && s_shadow_pend[sh_slot]) break;
        }
        if (!waiting) { s_sig_waiters++; waiting = 1; }
        if (!lfq_ready) {
            lfq = spu_lfq_looks_valid(g_spu_wait_obj_tls) ? g_spu_wait_obj_tls : 0;
            per_ms = lfq ? 10u : 1000u;
            lfq_ready = 1;
        }
        struct timespec ts; clock_gettime(CLOCK_REALTIME_COARSE, &ts);
        ts.tv_nsec += (long)(per_ms + 1u) * 1000000L;
        while (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
        if (pthread_cond_timedwait(&s_sig_cv, &s_sig_lock.v, &ts) != 0) {
            if (lfq && spu_lfq_should_autowake(lfq, wl_cfg)) {
                wait_signal_lfq_wake_log(taskId, lfq);
                break;
            }
            waited_ms += per_ms;
            if (waited_ms < 1000u) continue;
            waited_ms = 0;
            ++secs;
            wait_signal_sleep_log(taskId, taskset_ea, secs);
            if (drain && secs >= drain) { drained = 1; break; }
        }
    }
#endif
    if (waiting) s_sig_waiters--;
    if (!drained) {
        spurs_bitset_clear(taskset_ea + CSTS_SIGNALLED, taskId);
        if (shadow_on) {
            if (sh_slot < 0) sh_slot = spu_sig_shadow_slot(taskset_ea, taskId, 0);
            if (sh_slot >= 0) s_shadow_pend[sh_slot] = 0;
        }
        s_sig_consumed[taskId]++;
    }
    return (drained ? 0x80000000u : 0u) | (secs & 0x7FFFFFFFu);
}

int spu_taskset_wait_signal(uint32_t taskset_ea, uint32_t taskId)
{
    if (!taskset_ea || taskId >= 128) return 0;
    const int wl_cfg = spu_wl_cfg_get();
    { extern void ps3_ftl(int, uint32_t, uint32_t); extern volatile uint32_t g_ftl_line;
      if (__builtin_expect(g_ftl_line != 0u, 0)) ps3_ftl(6, taskset_ea, taskId); }   /* v115 */
    if (__builtin_expect((wl_cfg & (SPU_WL_CFG_TASK_STATS | SPU_WL_CFG_SYNC_ACK |
                                    SPU_WL_CFG_FAST_RUNTIME)) != SPU_WL_CFG_FAST_RUNTIME, 0)) {
        if (wl_cfg & SPU_WL_CFG_TASK_STATS) wait_signal_tstat_entry(taskset_ea, taskId);
        if (!spu_wl_fast_runtime(wl_cfg))
            wait_signal_entry_diag(taskset_ea, taskId);
        if (wl_cfg & SPU_WL_CFG_SYNC_ACK)
            wait_signal_sync_ack();
    }
    /* LBP_WS_DRAIN=<secs>: EXPERIMENT (general work-drained approximation).
     * A task ENTERING WAIT_SIGNAL has drained the work dispatched to it. In our
     * one-shot SPU model the producer task ran to completion already, so the
     * signal never arrives and the consumer blocks forever (movie/audio/loading
     * deadlock). If set, after <secs> of no real signal we RETURN rc=0 as if the
     * kernel resumed the task with "no pending work" -- lets it run its post-wait
     * path (complete its loop / set completion flags) instead of hanging. 0/unset
     * keeps the block-forever behaviour. Reversible, opt-in. */
    unsigned drain = (unsigned)s_wl_ws_drain_s;
    const int shadow_on = (wl_cfg & SPU_WL_CFG_SIG_SHADOW) != 0;
    /* Release the global SPU-serial lock while parked so another SPU task can
     * run (and possibly signal us); re-acquired before returning to resume. */
    if (wl_cfg & SPU_WL_CFG_SERIAL) spu_serial_unlock_raw();
    unsigned secs = 0;
    int drained = 0;
#ifdef _WIN32
    AcquireSRWLockExclusive(&s_sig_lock.v);
#else
    pthread_mutex_lock(&s_sig_lock.v);
#endif
    {
        int satisfied = spurs_bitset_test(taskset_ea + CSTS_SIGNALLED, taskId);
        int sh_slot = -1;
        if (!satisfied && shadow_on) {
            sh_slot = spu_sig_shadow_slot(taskset_ea, taskId, 0);
            if (sh_slot >= 0 && s_shadow_pend[sh_slot]) satisfied = 1;
        }
        if (__builtin_expect(satisfied, 1)) {
            spurs_bitset_clear(taskset_ea + CSTS_SIGNALLED, taskId);
            if (shadow_on) {
                if (sh_slot < 0) sh_slot = spu_sig_shadow_slot(taskset_ea, taskId, 0);
                if (sh_slot >= 0) s_shadow_pend[sh_slot] = 0;
            }
            s_sig_consumed[taskId]++;
        } else {
            const uint32_t r = wait_signal_park_slow(taskset_ea, taskId, wl_cfg, shadow_on, drain, sh_slot);
            drained = (int)(r >> 31);
            secs = r & 0x7FFFFFFFu;
        }
    }
#ifdef _WIN32
    ReleaseSRWLockExclusive(&s_sig_lock.v);
#else
    pthread_mutex_unlock(&s_sig_lock.v);
#endif
    if (drained) wait_signal_drain_log(taskId, taskset_ea, secs);
    if (wl_cfg & SPU_WL_CFG_SERIAL) spu_serial_lock_raw();   /* resume: re-take the serial lock */
    { extern void ps3_ftl(int, uint32_t, uint32_t); extern volatile uint32_t g_ftl_line;
      if (__builtin_expect(g_ftl_line != 0u, 0)) ps3_ftl(7, taskset_ea, taskId); }   /* v115 */
    if (__builtin_expect((wl_cfg & (SPU_WL_CFG_TASK_STATS | SPU_WL_CFG_FAST_RUNTIME)) !=
                         SPU_WL_CFG_FAST_RUNTIME, 0)) {
        if (!spu_wl_fast_runtime(wl_cfg)) {
            extern unsigned long long ps3_ms_now(void);
            s_wait_exit_ms = ps3_ms_now();   /* stamp for the next entry's ran= */
        }
        if (wl_cfg & SPU_WL_CFG_TASK_STATS) wait_signal_tstat_exit(taskset_ea, taskId);
    }
    return 0;
}

/* Cold: dump an unrecognised SPU image once per fingerprint (SPU_DUMP_MISS). */
static SPU_WL_NOINLINE void spu_dump_miss_image(const char* tag, uint64_t fp,
                                                const uint8_t* image, uint32_t image_size)
{
    const char* dir = s_wl_dump_miss_dir;
    static uint64_t seen[64];
    static unsigned nseen = 0;
    unsigned k = 0;
    for (; k < nseen; k++) if (seen[k] == fp) break;
    if (k == nseen && nseen < 64) {
        char path[512];
        seen[nseen++] = fp;
        snprintf(path, sizeof(path), "%s/spujob_%016llX_%u.bin",
                 dir, (unsigned long long)fp, image_size);
        FILE* f = fopen(path, "wb");
        if (f) {
            fwrite(image, 1, image_size, f);
            fclose(f);
            fprintf(stderr, "%s %s\n", tag, path);
        }
    }
}

/* Cold one-shot descriptor-context dump (kept out of the async dispatch path). */
static int s_ctx_dump_done;
static SPU_WL_NOINLINE void spu_async_dump_ctx_slow(const uint8_t* c)
{
    uint32_t cand[5];
    cand[0]=((uint32_t)c[0x14]<<24)|((uint32_t)c[0x15]<<16)|((uint32_t)c[0x16]<<8)|c[0x17];
    cand[1]=((uint32_t)c[0x1C]<<24)|((uint32_t)c[0x1D]<<16)|((uint32_t)c[0x1E]<<8)|c[0x1F];
    cand[2]=((uint32_t)c[0x98]<<24)|((uint32_t)c[0x99]<<16)|((uint32_t)c[0x9A]<<8)|c[0x9B];
    cand[3]=((uint32_t)c[0xB8]<<24)|((uint32_t)c[0xB9]<<16)|((uint32_t)c[0xBA]<<8)|c[0xBB];
    cand[4]=((uint32_t)c[0x16C]<<24)|((uint32_t)c[0x16D]<<16)|((uint32_t)c[0x16E]<<8)|c[0x16F];
    for (int ci=0; ci<5; ci++) {
        uint32_t ea=cand[ci]; if (!ea || ea>=0x10000000) continue;
        const uint8_t* b = vm_base + ea + 0xCC0;
        fprintf(stderr, "[ctxbuf cand 0x%08X +0xCC0]:", ea);
        for (int k=0;k<0x20;k+=4) {
            uint32_t w=((uint32_t)b[k]<<24)|((uint32_t)b[k+1]<<16)|((uint32_t)b[k+2]<<8)|b[k+3];
            fprintf(stderr, " %08X%s", w, (w>0&&w<0x40000)?"<LS":"");
        }
        fprintf(stderr, "\n");
    }
}

/* Cold: async miss diagnostics (dump + log), out of the dispatch path. */
static SPU_WL_NOINLINE void spu_async_miss_slow(uint64_t fp, uint32_t image_size,
                                                const uint8_t* image)
{
    /* SPU_DUMP_MISS also applies here. The sync path has written the
     * unrecognised image out for a while and the async path did not, so a
     * workload policy module -- which is always dispatched async, being a
     * persistent worker -- could only ever report a fingerprint you had no
     * way to resolve. These blobs are not ELFs in the EBOOT, so this dump
     * is the only place their bytes exist. */
    if (spu_wl_cfg_get() & SPU_WL_CFG_DUMP_MISS)
        spu_dump_miss_image("[spu_workload] wrote", fp, image, image_size);
    fprintf(stderr, "[spu_workload] async dispatch MISS fp=0x%016llX size=%u\n",
            (unsigned long long)fp, image_size);
}

int spu_workload_dispatch_async(const uint8_t* image, uint32_t image_size,
                                uint32_t args_ea)
{
    if (!image || image_size == 0) return 0;

    uint64_t fp = spu_workload_fingerprint(image, image_size);
    spu_workload_entry* e = wl_find(fp);
    spu_lifted_entry_fn fn = e ? e->fn : NULL;
    int image_id = e ? e->image_id : 0;
    if (!fn) { spu_async_miss_slow(fp, image_size, image); return 0; }

    spu_async_job* j = (spu_async_job*)malloc(sizeof(*j));
    if (!j) return 0;
    j->image = image; j->image_size = image_size; j->args_ea = args_ea;
    j->fn = fn; j->image_id = image_id;
    /* Capture the taskset+taskid NOW (PPU thread, right after cellSpursCreateTask
     * set the globals for THIS task). Reading them later in the async thread races
     * the next CreateTask overwriting the single-slot globals -- with two audio
     * tasks that made both run task 1's descriptor. */
    { extern uint32_t g_ydkj_real_taskset_ea, g_ydkj_real_taskid;
      j->taskset_ea = g_ydkj_real_taskset_ea; j->taskid = g_ydkj_real_taskid; }
    /* Capture the SPURS task r3 NOW (PPU thread, synchronous) from the game's
     * descriptor at eaContext+0x10 = {0x40-marker handle, workload EAs}; the
     * async SPU thread reading it later would race the PPU stack. word1 is
     * overridden to args_ea (eaContext) in spu_run_lifted_job_abi. */
    j->have_r3 = 0;
    if (args_ea) {
        extern uint8_t* vm_base;
        const uint8_t* c = vm_base + args_ea + 0x10;
        for (int k = 0; k < 4; k++)
            j->r3[k] = ((uint32_t)c[k*4]<<24)|((uint32_t)c[k*4+1]<<16)|
                       ((uint32_t)c[k*4+2]<<8)|c[k*4+3];
        if ((j->r3[0] >> 16) == 0x40) j->have_r3 = 1;   /* valid marker */
    }

    if (__builtin_expect(ps3_log_verbose(), 0))
        fprintf(stderr,
            "[spu_workload] dispatch HIT (async) fp=0x%016llX args=0x%08X image=%d -> spawning thread\n",
            (unsigned long long)fp, args_ea, image_id);
    if (args_ea && __builtin_expect(!s_ctx_dump_done, 0)) {
        extern uint8_t* vm_base;
        s_ctx_dump_done = 1;
        spu_async_dump_ctx_slow(vm_base + args_ea);
    }

#ifdef _WIN32
    /* 256MB RESERVE (not commit): the Bink SPU decoder's per-macroblock brsl
     * chains are deep host call chains with fat lifted frames -- a 1MB stack
     * blew the guard page (STATUS_GUARD_PAGE_VIOLATION 0x80000001, silent
     * process death) the moment the real decode path first executed. */
    HANDLE th = CreateThread(NULL, 256u << 20, spu_async_thread, j,
                             STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
    if (!th) { free(j); return 0; }
    CloseHandle(th);   /* detached */
#else
    /* Same 256 MB reservation, for the same reason: pthread stacks are
     * mmap'd and committed on touch, so this reserves address space rather
     * than memory. The default is 512 KB on Darwin, half the 1 MB that blew
     * the guard page above. */
    pthread_t th;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    int prc = EINVAL;
    if (pthread_attr_setstacksize(&attr, 256u << 20) == 0)
        prc = pthread_create(&th, &attr, spu_async_thread, j);
    pthread_attr_destroy(&attr);
    /* A host that will not reserve that much still gets the thread, on the
     * default stack: a shallow SPU job runs there, and a deep one dying
     * beats never dispatching at all. */
    if (prc != 0)
        prc = pthread_create(&th, NULL, spu_async_thread, j);
    if (prc != 0) { free(j); return 0; }
    pthread_detach(th);
#endif
    return 1;
}
