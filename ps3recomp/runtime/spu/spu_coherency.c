/*
 * ps3recomp - PPU <-> SPU lock-line coherence
 *
 * See spu_coherency.h for what this is for. The state here is deliberately
 * plain: a bit per 128-byte line, a small table of the SPU contexts that have
 * ever reserved one, and the lock-line spinlock. Everything that WRITES it runs
 * with the lock-line lock held (the SPU's GETLLAR, the PPU's coherent store),
 * so the read-modify-write on a shared bitmap byte is serialized. Only
 * spu_coh_is_reserved reads without the lock, which is the entire point: it is
 * on every PPU store.
 */

#include "../../libs/video/rsx_getenv_cache.h"   /* cached getenv(): SPU hot paths called getenv per PM run (2026-10-04) */
#include <stdlib.h>
#include "spu_coherency.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#if defined(__AVX2__) || defined(__AVX__)
#  include <immintrin.h>
#elif defined(__SSE4_1__)
#  include <smmintrin.h>
#endif
#if defined(__aarch64__) && !defined(__AARCH64EB__) && \
    (defined(__ARM_NEON) || defined(__ARM_NEON__))
#  include <arm_neon.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Size of the reserving-context registry (matches SPU_MAX_CONTEXTS in spu_channels.c). */
#define SPU_COH_MAX_CTX    256
#define SPU_COH_MASK_WORDS (SPU_COH_MAX_CTX / 64)

/* ===========================================================================
 * The lock-line lock
 *
 * Moved here from spu_channels.c, where it was a file-static and so could
 * serialize SPU against SPU but not SPU against PPU -- which left the PPU free
 * to write a line in the middle of a PUTLLC's compare-and-commit. Same
 * spinlock, same semantics, now shared. _InterlockedExchange is a clang-cl/MSVC
 * intrinsic (no runtime library symbol needed); elsewhere use the C11
 * equivalent, which lowers to the same LL/SC or lock-xchg on every target.
 * ===========================================================================*/
/* v32d: STRIPED (64 cache-line-aligned stripes keyed by the 128-byte line).
 * Per-line operations take only their line's stripe (spu_lockline_lock_ea),
 * and the whole-lock API takes ALL stripes in order.
 *
 * Wave 31:
 *  - True TTAS on initial entry (relaxed load before LOCK XCHG) + bounded
 *    per-tid jittered pause backoff on lost release races + out-of-line slow
 *    path (keeps spu_lockline_lock_ea a tiny leaf function with zero RFO
 *    ping-pong when spinning on a contended SPURS job-queue stripe).
 *  - Per-stripe resv_mask[4] packed into the same 128-byte LLStripe line:
 *    replaces the global cross-stripe s_coh_active[0] cache line that every
 *    GETLLAR/PUTLLC across all 11+ SPU workers bounced with LOCK OR / LOCK AND.
 *    Only holders of stripe S touch g_ll[S].resv_mask, so plain RMW suffices
 *    (zero extra LOCK ops).
 *  - 128-byte-align LLStripe, g_ll, g_ll_cfg, s_coh_armed, s_v243a_mirror,
 *    s_coh_hi, s_coh_ctxs, g_spu_lr_raise, and per-slot s_coh_rline[] so
 *    128-byte cache-line hosts (Apple ARM64) also avoid false sharing. */
#define LL_STRIPES 64
/* 64-bit word-at-a-time clean-range scan for the 4 MiB line bitmap. Guarded
 * for 32-bit targets where an 8-byte atomic may not be lock-free. */
#if (defined(__SIZEOF_POINTER__) && __SIZEOF_POINTER__ == 8) || defined(_WIN64)
#  define SPU_COH_WORD_ATOMICS 1
#else
#  define SPU_COH_WORD_ATOMICS 0
#endif
typedef struct {
    _Alignas(128) int inited;
    int count;
    unsigned mask;
} LLCfg;
static LLCfg g_ll_cfg = { 0, -1, LL_STRIPES - 1 };

static __attribute__((noinline)) void ll_init_slow(void)
{
    if (__atomic_load_n(&g_ll_cfg.inited, __ATOMIC_ACQUIRE)) return;
    const char* e = getenv("SPU_LOCKLINE_STRIPES");
    int n = (e && *e == '0') ? 1 : LL_STRIPES;
    __atomic_store_n(&g_ll_cfg.count, n, __ATOMIC_RELAXED);
    __atomic_store_n(&g_ll_cfg.mask, (n == 1) ? 0u : (LL_STRIPES - 1), __ATOMIC_RELAXED);
    __atomic_store_n(&g_ll_cfg.inited, 1, __ATOMIC_RELEASE);
}
static inline void ll_init_once(void)
{
    if (__builtin_expect(!__atomic_load_n(&g_ll_cfg.inited, __ATOMIC_ACQUIRE), 0))
        ll_init_slow();
}
static inline int ll_count(void) { ll_init_once(); return __atomic_load_n(&g_ll_cfg.count, __ATOMIC_RELAXED); }
static inline int ll_count_locked(void) { return __atomic_load_n(&g_ll_cfg.count, __ATOMIC_RELAXED); }
/* Callers of the lock-line lock have already run ll_init_slow() before taking a
 * stripe, so the hot reserve/notify paths can read the configured mask directly.
 * The same holds for unlock, which always pairs with a completed lock. */
static inline unsigned ll_idx_locked(uint32_t ea) { return (ea >> 7) & __atomic_load_n(&g_ll_cfg.mask, __ATOMIC_RELAXED); }

#if defined(_MSC_VER)
#include <intrin.h>
#include <windows.h>   /* SwitchToThread, GetCurrentThreadId */
typedef struct {
    _Alignas(64) volatile long v;
    volatile unsigned long owner;
    uint64_t resv_mask[SPU_COH_MASK_WORDS];
    char pad[128 - sizeof(volatile long) - sizeof(volatile unsigned long) -
             sizeof(uint64_t) * SPU_COH_MASK_WORDS];
} LLStripe;
_Static_assert(sizeof(LLStripe) == 128, "LLStripe must be one 128-byte cache line pair");
_Static_assert(offsetof(LLStripe, v) == 0, "LLStripe.v must be at offset 0");
static _Alignas(128) LLStripe g_ll[LL_STRIPES];

/* Cache GetCurrentThreadId() once per host thread to avoid an IAT call on every
 * lock-line acquire (only used for the >50 ms [LL-WAIT] diagnostic report). */
static SPU_THREAD_LOCAL unsigned long t_ll_tid = 0;
static inline unsigned long ll_self_tid_fast(void) { return t_ll_tid; }
static __attribute__((noinline)) unsigned long ll_tid_init(void)
{
    unsigned long tid = (unsigned long)GetCurrentThreadId();
    if (!tid) tid = 1ul;
    t_ll_tid = tid;
    return tid;
}
static inline unsigned long ll_self_tid(void)
{
    unsigned long tid = t_ll_tid;
    return __builtin_expect(tid != 0, 1) ? tid : ll_tid_init();
}

/* v100 slow path (only after 4096 pauses on a held stripe -- never on the fast path). */
static long long ll_qpc(void) { LARGE_INTEGER q; QueryPerformanceCounter(&q); return q.QuadPart; }
static long long ll_qpf(void) { static long long f; if (!f) { LARGE_INTEGER q; QueryPerformanceFrequency(&q); f = q.QuadPart; } return f; }
static int ll_sleep_ms(void) { static int v = -1; if (v < 0) { const char* e = getenv("SPU_LL_SLEEP_MS"); v = e ? atoi(e) : 4; if (v < 0) v = 0; } return v; }
static void ll_slow_round(volatile long* l, long long* t0, unsigned* rounds, int* reported)
{
    long long now = ll_qpc();
    if (!*t0) { *t0 = now; SwitchToThread(); return; }
    long long f = ll_qpf();
    long long us = (now - *t0) * 1000000LL / f;
    int sl = ll_sleep_ms();
    ++*rounds;
    if (sl > 0 && us >= (long long)sl * 1000LL && (*rounds & 3u) == 0) Sleep(1);
    else SwitchToThread();
    /* report at 50 ms, 250 ms and 1 s of waiting (levels 1..3), never while holding this stripe */
    { int lvl = us >= 1000000 ? 3 : us >= 250000 ? 2 : us >= 50000 ? 1 : 0;
      if (lvl > *reported) {
        static volatile long s_n = 0;
        *reported = lvl;
        long n = _InterlockedIncrement(&s_n);
        if (n <= 60 || (n % 100) == 0) {
            const LLStripe* st = (const LLStripe*)(const void*)l;
            fprintf(stderr, "[LL-WAIT] #%ld stripe %d held >= %lld ms: waiter host tid %lu, holder host tid %lu (v100)\n",
                    n, (int)(st - g_ll), us / 1000, (unsigned long)GetCurrentThreadId(),
                    (unsigned long)__atomic_load_n(&st->owner, __ATOMIC_RELAXED));
        }
      } }
}
static __attribute__((noinline)) void ll_acq_slow(LLStripe* st)
{
    volatile long* l = &st->v;
    unsigned spins = 0, rounds = 0; long long t0 = 0; int reported = 0;
    unsigned backoff = 1u;
    const unsigned jitter = (unsigned)(ll_self_tid() & 3u);
    for (;;) {
        while (__atomic_load_n(l, __ATOMIC_RELAXED) != 0) {
            _mm_pause();
            if (++spins >= 4096) { spins = 0; ll_slow_round(l, &t0, &rounds, &reported); }
        }
        if (_InterlockedExchange(l, 1) == 0) {
            __atomic_store_n(&st->owner, ll_self_tid(), __ATOMIC_RELAXED);
            return;
        }
        /* Lost the release race: stagger retry so contending lanes do not slam
         * the line with LOCK XCHG on the same cycle. */
        unsigned wait = backoff + jitter;
        for (unsigned p = 0; p < wait; p++) {
            _mm_pause();
            if (++spins >= 4096) { spins = 0; ll_slow_round(l, &t0, &rounds, &reported); }
        }
        if (backoff < 16u) backoff <<= 1;
    }
}
static __attribute__((noinline)) void ll_owner_init_and_store(LLStripe* st)
{
    __atomic_store_n(&st->owner, ll_self_tid(), __ATOMIC_RELAXED);
}
/* True TTAS, 0-prologue leaf fast path: tail-calls cold helpers on contention,
 * first-ever thread tid lookup, or first-ever process init. */
static inline void ll_acq(LLStripe* st)
{
    volatile long* l = &st->v;
    if (__builtin_expect(__atomic_load_n(l, __ATOMIC_RELAXED) != 0 ||
                         _InterlockedExchange(l, 1) != 0, 0)) {
        ll_acq_slow(st);
        return;
    }
    __atomic_store_n(&st->owner, ll_self_tid(), __ATOMIC_RELAXED);
}
/* Plain release store on x86-64 TSO (~1 cycle vs ~25-cycle LOCK XCHG in _InterlockedExchange). */
static inline void ll_rel(volatile long* l) { __atomic_store_n(l, 0, __ATOMIC_RELEASE); }
static __attribute__((noinline)) void ll_init_and_lock_ea(uint32_t ea)
{
    ll_init_slow();
    ll_acq(&g_ll[(ea >> 7) & __atomic_load_n(&g_ll_cfg.mask, __ATOMIC_RELAXED)]);
}
void spu_lockline_lock_ea(uint32_t ea)
{
    if (__builtin_expect(!__atomic_load_n(&g_ll_cfg.inited, __ATOMIC_ACQUIRE), 0)) {
        ll_init_and_lock_ea(ea);
        return;
    }
    LLStripe* st = &g_ll[(ea >> 7) & __atomic_load_n(&g_ll_cfg.mask, __ATOMIC_RELAXED)];
    volatile long* l = &st->v;
    if (__builtin_expect(__atomic_load_n(l, __ATOMIC_RELAXED) != 0 ||
                         _InterlockedExchange(l, 1) != 0, 0)) {
        ll_acq_slow(st);
        return;
    }
    unsigned long tid = ll_self_tid_fast();
    if (__builtin_expect(tid == 0, 0)) {
        ll_owner_init_and_store(st);
        return;
    }
    __atomic_store_n(&st->owner, tid, __ATOMIC_RELAXED);
}
#else
#if defined(__x86_64__) || defined(__i386__)
#  define ll_cpu_pause() __builtin_ia32_pause()
#else
#  define ll_cpu_pause() __asm__ __volatile__("" ::: "memory")
#endif
typedef struct {
    _Alignas(64) volatile long v;
    uint64_t resv_mask[SPU_COH_MASK_WORDS];
    char pad[128 - sizeof(volatile long) - sizeof(uint64_t) * SPU_COH_MASK_WORDS];
} LLStripe;
_Static_assert(sizeof(LLStripe) == 128, "LLStripe must be one 128-byte cache line pair");
static _Alignas(128) LLStripe g_ll[LL_STRIPES];
static __attribute__((noinline)) void ll_acq_slow(LLStripe* st)
{
    volatile long* l = &st->v;
    unsigned backoff = 1u;
    const unsigned jitter = (unsigned)(((uintptr_t)&backoff >> 4) & 3u);
    for (;;) {
        while (__atomic_load_n(l, __ATOMIC_RELAXED) != 0)
            ll_cpu_pause();
        if (__atomic_exchange_n(l, 1, __ATOMIC_ACQUIRE) == 0) return;
        const unsigned wait = backoff + jitter;
        for (unsigned p = 0; p < wait; p++)
            ll_cpu_pause();
        if (backoff < 16u) backoff <<= 1;
    }
}
static inline void ll_acq(LLStripe* st)
{
    volatile long* l = &st->v;
    if (__builtin_expect(__atomic_load_n(l, __ATOMIC_RELAXED) != 0 ||
                         __atomic_exchange_n(l, 1, __ATOMIC_ACQUIRE) != 0, 0)) {
        ll_acq_slow(st);
    }
}
static inline void ll_rel(volatile long* l) { __atomic_store_n(l, 0, __ATOMIC_RELEASE); }
static __attribute__((noinline)) void ll_init_and_lock_ea(uint32_t ea)
{
    ll_init_slow();
    ll_acq(&g_ll[(ea >> 7) & __atomic_load_n(&g_ll_cfg.mask, __ATOMIC_RELAXED)]);
}
void spu_lockline_lock_ea(uint32_t ea)
{
    if (__builtin_expect(!__atomic_load_n(&g_ll_cfg.inited, __ATOMIC_ACQUIRE), 0)) {
        ll_init_and_lock_ea(ea);
        return;
    }
    ll_acq(&g_ll[(ea >> 7) & __atomic_load_n(&g_ll_cfg.mask, __ATOMIC_RELAXED)]);
}
#endif
void spu_lockline_unlock_ea(uint32_t ea) { ll_rel(&g_ll[ll_idx_locked(ea)].v); }
void spu_lockline_lock(void)   { int n = ll_count(); for (int i = 0; i < n; i++) ll_acq(&g_ll[i]); }
void spu_lockline_unlock(void) { int n = ll_count_locked(); for (int i = n - 1; i >= 0; i--) ll_rel(&g_ll[i].v); }

/* ===========================================================================
 * The reserved-line bitmap
 *
 * One bit per 128-byte line over the whole 32-bit guest address space: 4 MiB of
 * zero-initialized BSS, of which only the pages around addresses an SPU has
 * actually reserved are ever touched. The reference implementation scopes its
 * bitmap to the one window a single title's SPURS structures live in; this
 * runtime hands out guest memory from several disjoint regions (the ELF image,
 * the sys_memory window at 0x40000000, the raw-SPU local-store windows), and a
 * line outside a hardcoded window would be silently non-coherent, which is the
 * failure this whole file exists to remove.
 * ===========================================================================*/
#define SPU_COH_LINE_SHIFT  7                                  /* 128-byte lines */
#define SPU_COH_LINES       (1u << (32 - SPU_COH_LINE_SHIFT))   /* 2^25 lines */
#define SPU_COH_BITMAP_SZ   (SPU_COH_LINES / 8)                 /* 4 MiB */

_Alignas(128) unsigned char s_coh_bitmap[SPU_COH_BITMAP_SZ];   /* non-static: inlined by ppu_loader.cpp VM_WRITE_COH (v28); 128B aligned for word scans */

/* Zero until the first GETLLAR anywhere. Keeps the PPU fast path off the
 * bitmap entirely for a title that runs no SPU code, and keeps every existing
 * test that stores through vm_write* paying one compare against a hot global.
 * Written once, under the lock; read unlocked, where a stale zero costs at most
 * one missed event on the very first reservation of the run. */
_Alignas(128) volatile int s_coh_armed;   /* non-static: see s_coh_bitmap; isolated from hot writes */

/* The SPU contexts that have reserved a line. Sized to match the MFC engine
 * registry in spu_channels.c, which is the ceiling on live SPU contexts. */
static _Alignas(128) spu_context* s_coh_ctxs[SPU_COH_MAX_CTX];
/* High-water mark: used by spu_coh_release's cross-thread fallback. */
static _Alignas(128) volatile int s_coh_hi = 0;

/* Policy contexts are reset with memset between runs, so a slot cannot live in
 * spu_context itself.  Cache recent ctx->slot mappings per host worker instead;
 * the pointer is validated against the registry to make reuse/unregister safe.
 * Every entry written by coh_cache_slot_mru carries a slot in
 * [0, SPU_COH_MAX_CTX), so the hot lookups need only the registry identity
 * check, not a redundant range check. */
typedef struct { spu_context* ctx; int slot; } CohTlsEnt;
static SPU_THREAD_LOCAL CohTlsEnt t_coh_slots[16];
static SPU_THREAD_LOCAL unsigned t_coh_slot_next;

_Alignas(128) unsigned long g_spu_lr_raise = 0;

/* v221A V221A_COH (ABX 0x200000 SET or V221A_COH=0 = old).
 * s_coh_rline[slot].v = (reserved line index + 1) of the slot's latest
 * spu_coh_reserve, or 0 after spu_coh_release. Padded to one 128-byte cache line
 * per slot so concurrent SPU workers never false-share their reservation line. */
typedef struct {
    _Alignas(64) volatile uint32_t v;
    uint32_t pad0;
    uint64_t stripes;   /* bit(s) of lock stripes this slot has ever set in resv_mask */
    char pad[112];
} CohRline;
_Static_assert(sizeof(CohRline) == 128, "CohRline must be one 128-byte cache line pair");
static _Alignas(128) CohRline s_coh_rline[SPU_COH_MAX_CTX];
static int s_coh221 = -1;
static __attribute__((noinline, cold)) int coh221_init(void)
{
    const char* s = getenv("V221A_COH");
    int v = (s && *s == '0') ? 0 : 1;
    fprintf(stderr, "[spu-coh] v221A V221A_COH=%d (write-once bitmap/armed + notify line filter; ABX 0x200000 = old)\n", v);
    __atomic_store_n(&s_coh221, v, __ATOMIC_RELAXED);
    return v;
}
static inline int coh221_on(void)
{
    extern volatile int g_abx;
    int v = __atomic_load_n(&s_coh221, __ATOMIC_RELAXED);
    if (__builtin_expect(v < 0, 0)) v = coh221_init();
    return v && !(g_abx & 0x200000);
}

/* v243A: per-line store-flag table of the lean lifted-code accessors (ppu_memory_v243.h); see the block at the end. */
_Alignas(128) unsigned char g_v243a_stflag[1u << 25];   /* one byte per 128-byte guest line, 32 MiB BSS, touched lazily; 128B aligned for bulk init/scans */
static _Alignas(128) volatile int s_v243a_mirror = 0;   /* 1 = spu_coh_reserve mirrors reserved lines into bit0 */
static inline void v243a_mirror(uint32_t line)
{
    if (__builtin_expect(__atomic_load_n(&s_v243a_mirror, __ATOMIC_ACQUIRE) != 0, 1) &&
        !(__atomic_load_n(&g_v243a_stflag[line], __ATOMIC_RELAXED) & 1u))
        __atomic_fetch_or(&g_v243a_stflag[line], (unsigned char)1u, __ATOMIC_SEQ_CST);
}

static __attribute__((noinline)) int coh_find_slot_tls_miss(spu_context* ctx)
{
    for (int k = 1; k < 16; k++) {
        if (t_coh_slots[k].ctx == ctx) {
            int s = t_coh_slots[k].slot;
            if (__atomic_load_n(&s_coh_ctxs[s], __ATOMIC_ACQUIRE) == ctx) {
                /* Promote to MRU slot 0 */
                CohTlsEnt tmp = t_coh_slots[0];
                t_coh_slots[0] = t_coh_slots[k];
                t_coh_slots[k] = tmp;
                return s;
            }
            t_coh_slots[k].ctx = NULL;
        }
    }
    return -1;
}

static inline int coh_find_slot_tls(spu_context* ctx)
{
    if (__builtin_expect(t_coh_slots[0].ctx == ctx, 1)) {
        int s = t_coh_slots[0].slot;
        if (__builtin_expect(__atomic_load_n(&s_coh_ctxs[s], __ATOMIC_ACQUIRE) == ctx, 1))
            return s;
        t_coh_slots[0].ctx = NULL;
    }
    return coh_find_slot_tls_miss(ctx);
}

static __attribute__((noinline)) void coh_cache_slot_mru(spu_context* ctx, int slot)
{
    if (t_coh_slots[0].ctx != NULL && t_coh_slots[0].ctx != ctx) {
        unsigned dst = t_coh_slot_next + 1u;
        if (dst >= 16u) dst = 1u;
        t_coh_slot_next = dst;
        t_coh_slots[dst] = t_coh_slots[0];
    }
    t_coh_slots[0].ctx = ctx;
    t_coh_slots[0].slot = slot;
}

static __attribute__((noinline, cold)) int coh_claim_slot_slow(spu_context* ctx, int* fresh_out)
{
    for (int i = 0; i < SPU_COH_MAX_CTX; i++) {
        spu_context* cur = __atomic_load_n(&s_coh_ctxs[i], __ATOMIC_ACQUIRE);
        if (cur == ctx) return i;
        if (cur == NULL) {
            spu_context* nil = NULL;
            if (__atomic_compare_exchange_n(&s_coh_ctxs[i], &nil, ctx, 0,
                                            __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                int hi = __atomic_load_n(&s_coh_hi, __ATOMIC_RELAXED);
                while (hi < i + 1 && !__atomic_compare_exchange_n(&s_coh_hi, &hi, i + 1, 0,
                                                                   __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) { }
                *fresh_out = 1;
                return i;
            }
            if (nil == ctx) return i;
        }
    }
    return -1;
}

static __attribute__((noinline, cold)) void coh_warn_overflow(spu_context* ctx)
{
    /* More live SPU contexts than the registry holds. The ones already in it
     * still get their events; this one would silently never wake, so say so. */
    static int warned = 0;
    if (__atomic_exchange_n(&warned, 1, __ATOMIC_RELAXED) == 0) {
        fprintf(stderr, "[spu-coh] more than %d reserving SPU contexts -- "
                        "spu=0x%X will not receive lock-line events\n",
                SPU_COH_MAX_CTX, ctx->spu_id);
        fflush(stderr);
    }
}

static inline __attribute__((always_inline)) void coh_reserve_slot_update(
    spu_context* ctx, uint32_t line, int slot, int cached, int fresh)
{
    const unsigned s = line & __atomic_load_n(&g_ll_cfg.mask, __ATOMIC_RELAXED);
    const uint32_t lv = line + 1u;
    CohRline* const rline = &s_coh_rline[slot];
    if (__atomic_load_n(&rline->v, __ATOMIC_RELAXED) != lv)
        __atomic_store_n(&rline->v, lv, __ATOMIC_RELEASE);
    /* Record this slot in the line's own stripe mask (already locked by the
     * caller). rmask bit set implies stripes bit set, so a repeating stripe
     * skips the stripes history load entirely. Compute the stripe bit only
     * when that history actually has to be updated. */
    const uint64_t mask = 1ull << (slot & 63);
    uint64_t* const rm = &g_ll[s].resv_mask[slot >> 6];
    const int need_rm = !(*rm & mask);
    if (fresh)
        __atomic_store_n(&rline->stripes, 1ull << s, __ATOMIC_RELAXED);
    else if (need_rm) {
        const uint64_t sbit = 1ull << s;
        if (!(__atomic_load_n(&rline->stripes, __ATOMIC_RELAXED) & sbit))
            __atomic_fetch_or(&rline->stripes, sbit, __ATOMIC_RELAXED);
    }
    if (!cached)
        coh_cache_slot_mru(ctx, slot);
    if (need_rm) *rm |= mask;
}

static __attribute__((noinline, cold)) void coh_reserve_init_slow(spu_context* ctx, uint32_t ea)
{
    coh221_init();
    spu_coh_reserve(ctx, ea);
}

static __attribute__((noinline, cold)) void coh_reserve_slot_slow(spu_context* ctx, uint32_t line)
{
    int slot = coh_find_slot_tls(ctx);
    const int cached = (slot >= 0);
    int fresh = 0;
    if (slot < 0) slot = coh_claim_slot_slow(ctx, &fresh);
    if (slot < 0) {
        coh_warn_overflow(ctx);
        return;
    }
    coh_reserve_slot_update(ctx, line, slot, cached, fresh);
}

void spu_coh_reserve(spu_context* ctx, uint32_t ea)
{
    const uint32_t line = ea >> SPU_COH_LINE_SHIFT;
    extern volatile int g_abx;
    const int c221 = __atomic_load_n(&s_coh221, __ATOMIC_RELAXED);
    if (__builtin_expect(c221 < 0, 0)) {
        coh_reserve_init_slow(ctx, ea);
        return;
    }
    if (c221 && !(g_abx & 0x200000)) {   /* v221A: no store when nothing changes */
        const unsigned char bit = (unsigned char)(1u << (line & 7));
        if (!(__atomic_load_n(&s_coh_bitmap[line >> 3], __ATOMIC_RELAXED) & bit)) {
            __atomic_fetch_or(&s_coh_bitmap[line >> 3], bit, __ATOMIC_SEQ_CST);
            /* Mirror bit0 only when the line's reservation bit is new: bit0 is
             * never cleared and v243a_lean_try's enable scan copies every bit set
             * before the mirror flag turns on (Dekker covers a concurrent first
             * reserve), so an existing reservation bit already has bit0 set. */
            v243a_mirror(line);
        }
        if (!__atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED))
            __atomic_store_n(&s_coh_armed, 1, __ATOMIC_RELEASE);
    } else {
        /* SEQ_CST RMW is already a full barrier (bitmap store before the
         * mirror-flag load below, Dekker), so no extra thread fence is needed. */
        __atomic_fetch_or(&s_coh_bitmap[line >> 3], (unsigned char)(1u << (line & 7)), __ATOMIC_SEQ_CST);
        if (!__atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED))
            __atomic_store_n(&s_coh_armed, 1, __ATOMIC_RELEASE);
        v243a_mirror(line);
    }

    if (__builtin_expect(!ctx, 0)) return;
    if (__builtin_expect(t_coh_slots[0].ctx == ctx, 1)) {
        const int s0 = t_coh_slots[0].slot;
        if (__builtin_expect(__atomic_load_n(&s_coh_ctxs[s0], __ATOMIC_ACQUIRE) == ctx, 1)) {
            coh_reserve_slot_update(ctx, line, s0, 1, 0);
            return;
        }
    }
    coh_reserve_slot_slow(ctx, line);
}

static __attribute__((noinline, cold)) void coh_release_slow(spu_context* ctx)
{
    int s = coh_find_slot_tls(ctx);
    if (s < 0) {
        /* Rare fallback (release on a different host thread than registration). */
        for (int i = 0, hi = __atomic_load_n(&s_coh_hi, __ATOMIC_ACQUIRE); i < hi; i++)
            if (__atomic_load_n(&s_coh_ctxs[i], __ATOMIC_ACQUIRE) == ctx) {
                s = i;
                coh_cache_slot_mru(ctx, s);
                break;
            }
    }
    if (s >= 0 && __atomic_load_n(&s_coh_rline[s].v, __ATOMIC_RELAXED) != 0u)
        __atomic_store_n(&s_coh_rline[s].v, 0u, __ATOMIC_RELEASE);
}

void spu_coh_release(spu_context* ctx)
{
    if (!ctx) return;
    if (__builtin_expect(t_coh_slots[0].ctx == ctx, 1)) {
        const int s = t_coh_slots[0].slot;
        if (__builtin_expect(__atomic_load_n(&s_coh_ctxs[s], __ATOMIC_ACQUIRE) == ctx, 1)) {
            /* Clear only this slot's private 128B line; notify_write on the stripe lazily
             * clears the stripe bit under its own lock. Zero LOCK ops, zero lock contention
             * (safe even when called without the stripe lock, e.g. spu_ch_check_resv). */
            if (__atomic_load_n(&s_coh_rline[s].v, __ATOMIC_RELAXED) != 0u)
                __atomic_store_n(&s_coh_rline[s].v, 0u, __ATOMIC_RELEASE);
            return;
        }
    }
    coh_release_slow(ctx);
}

/* Slow half of spu_coh_release_locked: ctx was not in the TLS MRU slot (a
 * different host thread or rotated cache), so find its slot and still drop
 * both its private rline and its bit in ea's stripe mask. Without the mask
 * clear the next notify on this stripe would rescan a stale bit. */
static __attribute__((noinline)) void coh_release_locked_slow(spu_context* ctx, uint32_t ea)
{
    int s = coh_find_slot_tls(ctx);
    if (s < 0) {
        int hi = __atomic_load_n(&s_coh_hi, __ATOMIC_ACQUIRE);
        if (hi > SPU_COH_MAX_CTX) hi = SPU_COH_MAX_CTX;
        for (int i = 0; i < hi; i++)
            if (__atomic_load_n(&s_coh_ctxs[i], __ATOMIC_ACQUIRE) == ctx) {
                s = i;
                coh_cache_slot_mru(ctx, s);
                break;
            }
    }
    if (s < 0) return;
    CohRline* const rline = &s_coh_rline[s];
    if (__atomic_load_n(&rline->v, __ATOMIC_RELAXED) != 0u)
        __atomic_store_n(&rline->v, 0u, __ATOMIC_RELEASE);
    const unsigned st = (ea >> SPU_COH_LINE_SHIFT) &
                        __atomic_load_n(&g_ll_cfg.mask, __ATOMIC_RELAXED);
    const uint64_t bit = 1ull << (s & 63);
    g_ll[st].resv_mask[s >> 6] &= ~bit;
}

/* Internal variant for PUTLLC/PUTLLUC, which call it while holding `ea`'s
 * stripe lock. In addition to clearing the slot's private rline it drops the
 * slot's bit from that stripe's resv_mask immediately, so the following
 * spu_coh_notify_write usually sees an empty mask and skips the full scan. */
static inline __attribute__((always_inline)) int coh_release_slot_fast(
    spu_context* ctx, int* s_out)
{
    if (__builtin_expect(t_coh_slots[0].ctx == ctx, 1)) {
        const int s = t_coh_slots[0].slot;
        if (__builtin_expect(__atomic_load_n(&s_coh_ctxs[s], __ATOMIC_ACQUIRE) == ctx, 1)) {
            CohRline* const rline = &s_coh_rline[s];
            if (__atomic_load_n(&rline->v, __ATOMIC_RELAXED) != 0u)
                __atomic_store_n(&rline->v, 0u, __ATOMIC_RELEASE);
            *s_out = s;
            return 1;
        }
    }
    return 0;
}
static inline __attribute__((always_inline)) int coh_release_locked_fast(
    spu_context* ctx, unsigned st)
{
    int s;
    if (!coh_release_slot_fast(ctx, &s)) return 0;
    g_ll[st].resv_mask[s >> 6] &= ~(1ull << (s & 63));
    return 1;
}
/* PUTLLUC already holds the stripe pointer for its empty-mask test; reuse it
 * for the bit clear/unlock instead of recomputing &g_ll[st] three times. */
static inline __attribute__((always_inline)) int coh_release_locked_fast_stripe(
    spu_context* ctx, LLStripe* stripe)
{
    int s;
    if (!coh_release_slot_fast(ctx, &s)) return 0;
    stripe->resv_mask[s >> 6] &= ~(1ull << (s & 63));
    return 1;
}
void spu_coh_release_locked(spu_context* ctx, uint32_t ea)
{
    if (!ctx) return;
    const unsigned st = ll_idx_locked(ea);
    if (__builtin_expect(!coh_release_locked_fast(ctx, st), 0))
        coh_release_locked_slow(ctx, ea);
}

/* Drop a context from the reserving set.
 *
 * There was no way to do this, and the contexts that most need it are
 * TRANSIENT: spu_run_lifted_job_abi runs each job on a STACK-LOCAL
 * spu_context, which registered itself here on its first reservation and then
 * returned. The entry outlived the object, so spu_coh_notify_write walked a
 * dangling pointer -- reading resv_valid, writing event_status and calling
 * spu_ch_wake on reclaimed stack. Undefined behaviour, and observable: Guitar
 * Hero III showed THREE live-looking contexts for one dispatch, stealing each
 * other`s reservations, with every PUTLLC failing "no reservation". */
static inline void coh_tls_forget(spu_context* ctx)
{
    for (int k = 0; k < 16; k++)
        if (t_coh_slots[k].ctx == ctx) t_coh_slots[k].ctx = NULL;
}

static inline void coh_clear_slot_locked(int i, int nstripes)
{
    const int w = i >> 6;
    const uint64_t clr = ~(1ull << (i & 63));
    __atomic_store_n(&s_coh_rline[i].v, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&s_coh_rline[i].stripes, 0ull, __ATOMIC_RELAXED);
    __atomic_store_n(&s_coh_ctxs[i], (spu_context*)NULL, __ATOMIC_RELEASE);
    for (int st = 0; st < nstripes; st++)
        g_ll[st].resv_mask[w] &= clr;
}

void spu_coh_unregister(spu_context* ctx)
{
    if (!ctx) return;
    int s = coh_find_slot_tls(ctx);
    if (s < 0) {
        /* Lock-free pre-scan: most transient job contexts never issued a
         * GETLLAR and were never inserted in the registry at all. */
        int hi = __atomic_load_n(&s_coh_hi, __ATOMIC_ACQUIRE);
        if (hi > SPU_COH_MAX_CTX) hi = SPU_COH_MAX_CTX;
        for (int i = 0; i < hi; i++)
            if (__atomic_load_n(&s_coh_ctxs[i], __ATOMIC_ACQUIRE) == ctx) { s = i; break; }
        if (s < 0) {
            coh_tls_forget(ctx);
            return;
        }
    }
    ll_init_once();
    if (coh221_on()) {
        /* Default line-filter mode: only notifies on a stripe in this slot's
         * history can dereference ctx. Lock just those stripes (ascending, same
         * order as spu_lockline_lock) instead of draining all 64. */
        const unsigned lmask = __atomic_load_n(&g_ll_cfg.mask, __ATOMIC_RELAXED);
        const int n = __atomic_load_n(&g_ll_cfg.count, __ATOMIC_RELAXED);
        uint64_t sm = __atomic_load_n(&s_coh_rline[s].stripes, __ATOMIC_ACQUIRE);
        const uint32_t rl = __atomic_load_n(&s_coh_rline[s].v, __ATOMIC_ACQUIRE);
        if (rl) sm |= 1ull << ((rl - 1u) & lmask);
        if (sm) {
            for (int st = 0; st < n; st++)
                if (sm & (1ull << (unsigned)st)) ll_acq(&g_ll[st]);
            const int w = s >> 6;
            const uint64_t clr = ~(1ull << (s & 63));
            __atomic_store_n(&s_coh_rline[s].v, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&s_coh_rline[s].stripes, 0ull, __ATOMIC_RELAXED);
            __atomic_store_n(&s_coh_ctxs[s], (spu_context*)NULL, __ATOMIC_RELEASE);
            for (int st = 0; st < n; st++)
                if (sm & (1ull << (unsigned)st)) g_ll[st].resv_mask[w] &= clr;
            for (int st = n - 1; st >= 0; st--)
                if (sm & (1ull << (unsigned)st)) ll_rel(&g_ll[st].v);
            coh_tls_forget(ctx);
            return;
        }
    }
    /* Old/AB filter-off mode or a slot with no recorded stripe: all stripes. */
    spu_lockline_lock();
    const int n = __atomic_load_n(&g_ll_cfg.count, __ATOMIC_RELAXED);
    int hi = __atomic_load_n(&s_coh_hi, __ATOMIC_ACQUIRE);
    if (hi > SPU_COH_MAX_CTX) hi = SPU_COH_MAX_CTX;
    for (int i = 0; i < hi; i++)
        if (__atomic_load_n(&s_coh_ctxs[i], __ATOMIC_ACQUIRE) == ctx) {
            coh_clear_slot_locked(i, n);
            break;
        }
    coh_tls_forget(ctx);
    spu_lockline_unlock();
}

/* Drop every registered context that lies in [lo, hi) -- a host thread's
 * stack, called as that thread exits. */
void spu_coh_forget_range(uintptr_t lo, uintptr_t hi)
{
    spu_lockline_lock();
    const int n = __atomic_load_n(&g_ll_cfg.count, __ATOMIC_RELAXED);
    const uintptr_t end = hi;
    int limit = __atomic_load_n(&s_coh_hi, __ATOMIC_ACQUIRE);
    if (limit > SPU_COH_MAX_CTX) limit = SPU_COH_MAX_CTX;
    for (int i = 0; i < limit; i++) {
        spu_context* cc = __atomic_load_n(&s_coh_ctxs[i], __ATOMIC_ACQUIRE);
        uintptr_t c = (uintptr_t)cc;
        if (c >= lo && c < end) {
            static int _n = 0;
            if (__atomic_add_fetch(&_n, 1, __ATOMIC_RELAXED) <= 16)
                fprintf(stderr, "[spu-coh] leaked ctx %p (img=%d) dropped at thread exit\n",
                        (void*)c, cc->image_id);
            coh_clear_slot_locked(i, n);
        }
    }
    spu_lockline_unlock();
}

int spu_coh_is_reserved(uint32_t addr)
{
    if (__builtin_expect(!__atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED), 0)) return 0;
    uint32_t line = addr >> SPU_COH_LINE_SHIFT;
    return __builtin_expect((__atomic_load_n(&s_coh_bitmap[line >> 3], __ATOMIC_RELAXED) >> (line & 7)) & 1u, 0);
}

static int s_putllc_why = -1;
static __attribute__((noinline, cold)) void coh_putllc_why_report(
    const spu_context* c, uint32_t line)
{
    static unsigned long long n;
    unsigned long long cnt = __atomic_add_fetch(&n, 1ull, __ATOMIC_RELAXED);
    if ((cnt % 200000ull) == 1ull)
        fprintf(stderr, "[resv-lost] %llu: line 0x%08X taken from img=%d ctx=%p\n",
                cnt, line, c->image_id, (const void*)c);
}

static inline void coh_putllc_why_maybe(const spu_context* c, uint32_t line)
{
    int why = __atomic_load_n(&s_putllc_why, __ATOMIC_RELAXED);
    if (__builtin_expect(why < 0, 0)) {
        why = getenv("SPU_PUTLLC_WHY") ? 1 : 0;
        __atomic_store_n(&s_putllc_why, why, __ATOMIC_RELAXED);
    }
    if (__builtin_expect(why != 0, 0))
        coh_putllc_why_report(c, line);
}

static __attribute__((noinline)) void coh_notify_write_slow(
    uint32_t ea, const void* self, int log_why)
{
    const unsigned lmask = __atomic_load_n(&g_ll_cfg.mask, __ATOMIC_RELAXED);
    const unsigned s = (ea >> SPU_COH_LINE_SHIFT) & lmask;
    uint64_t* const rmask = g_ll[s].resv_mask;
    const uint32_t line = ea & ~127u;
    const int filt = coh221_on();
    const uint32_t lv = (ea >> SPU_COH_LINE_SHIFT) + 1u;
    for (int w = 0; w < SPU_COH_MASK_WORDS; w++) {
        uint64_t bits = rmask[w];
        if (!bits) continue;
        uint64_t clr = 0u;
        while (bits) {
            int b = __builtin_ctzll(bits), i = w * 64 + b;
            bits &= bits - 1;
            const uint64_t bit = 1ull << b;
            if (filt) {
                uint32_t rl = __atomic_load_n(&s_coh_rline[i].v, __ATOMIC_ACQUIRE);
                if (rl != lv) {
                    /* Released (0) or moved to a different stripe: drop stale bit under stripe lock. */
                    if (rl == 0u || ((rl - 1u) & lmask) != s)
                        clr |= bit;
                    continue;
                }
            }
            spu_context* c = __atomic_load_n(&s_coh_ctxs[i], __ATOMIC_ACQUIRE);
            if (!c) { clr |= bit; continue; }
            if (self && (const void*)c == self) continue;
            if (!__atomic_load_n(&c->resv_valid, __ATOMIC_ACQUIRE)) continue;
            if ((c->resv_ea & ~127u) == line) {
                __atomic_fetch_or(&c->event_status, SPU_EVENT_LR, __ATOMIC_SEQ_CST);
                __atomic_store_n(&c->resv_valid, 0, __ATOMIC_RELEASE);
                clr |= bit;
                if (log_why) coh_putllc_why_maybe(c, line);
                {
                    /* Batch global diagnostic counter per thread (flushing on first event
                     * and every 64th) to avoid a LOCK XADD + cache-line bounce per LR event. */
                    static SPU_THREAD_LOCAL unsigned long t_lr_pend = 0;
                    static SPU_THREAD_LOCAL unsigned long t_lr_seen = 0;
                    t_lr_pend++;
                    if (__builtin_expect(!t_lr_seen || t_lr_pend >= 64ul, 0)) {
                        t_lr_seen = 1ul;
                        __atomic_fetch_add(&g_spu_lr_raise, t_lr_pend, __ATOMIC_RELAXED);
                        t_lr_pend = 0ul;
                    }
                }
                /* event_status store is SEQ_CST before waking the waiter. */
                spu_ch_wake(c);
            }
        }
        if (clr) rmask[w] &= ~clr;
    }
}

static inline __attribute__((always_inline)) void coh_notify_write_entry(
    uint32_t ea, const void* self, int log_why)
{
    const unsigned s = (ea >> SPU_COH_LINE_SHIFT) & __atomic_load_n(&g_ll_cfg.mask, __ATOMIC_RELAXED);
    const uint64_t* const rm = g_ll[s].resv_mask;
    if (__builtin_expect((rm[0] | rm[1] | rm[2] | rm[3]) == 0ull, 1)) return;
    coh_notify_write_slow(ea, self, log_why);
}

void spu_coh_notify_write_except(uint32_t ea, const void* self)
{
    coh_notify_write_entry(ea, self, 0);
}

void spu_coh_notify_write(uint32_t ea)
{
    coh_notify_write_entry(ea, NULL, 1);
}

/* Pass-7: combined PUTLLC/PUTLLUC unlock tails. Each does the same release ->
 * notify -> unlock sequence as the three exported calls it replaces, but in
 * one TU so the stripe mask/`ea >> 7` math and resv_mask empty check stay in
 * one leaf frame instead of three cross-TU calls. Exact order is preserved:
 * PUTLLC clears resv_valid, releases its own slot/mask bit, notifies only on
 * commit, then unlocks; PUTLLUC notifies while its own reservation is still
 * visible, clears it, then releases/unlocks. */
static inline __attribute__((always_inline)) int coh_stripe_reserved(const LLStripe* stripe)
{
    /* Called with the stripe lock held, so the 4-word mask is quiescent:
     * an xmm pair of loads (ptest, SSE4.1+/AVX) or NEON test avoids the 4-load
     * chain without pulling YMM/vzeroupper into the leaf unlock tails. Plain
     * SSE2 uses the scalar path: its zero-test needs more ops than 4 ORs. */
#if defined(__SSE4_1__) || defined(__AVX__) || defined(__AVX2__)
    const uint64_t* const rm = stripe->resv_mask;
    const __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(rm + 0));
    const __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(rm + 2));
    const __m128i m = _mm_or_si128(a, b);
    return !_mm_testz_si128(m, m);
#elif defined(__aarch64__) && !defined(__AARCH64EB__) && \
      (defined(__ARM_NEON) || defined(__ARM_NEON__))
    const uint64_t* const rm = stripe->resv_mask;
    const uint64x2_t m = vorrq_u64(vld1q_u64(rm + 0), vld1q_u64(rm + 2));
    return (vgetq_lane_u64(m, 0) | vgetq_lane_u64(m, 1)) != 0ull;
#else
    const volatile uint64_t* const rm = stripe->resv_mask;
    /* Volatile sequential OR: keeps this 4-word test scalar on targets without
     * 128-bit SIMD and uses one accumulator. */
    uint64_t m = rm[0];
    m |= rm[1];
    m |= rm[2];
    m |= rm[3];
    return m != 0ull;
#endif
}

static __attribute__((noinline, cold)) void coh_putllc_unlock_release_slow(
    spu_context* ctx, uint32_t ea, int ok, unsigned st)
{
    coh_release_locked_slow(ctx, ea);
    if (ok && coh_stripe_reserved(&g_ll[st]))
        coh_notify_write_slow(ea, NULL, 1);
    ctx->atomic_stat = ok ? 0 : 1;
    ll_rel(&g_ll[st].v);
}

static __attribute__((noinline, cold)) void coh_putllc_unlock_notify_slow(
    spu_context* ctx, uint32_t ea, int ok, unsigned st)
{
    coh_notify_write_slow(ea, NULL, 1);
    ctx->atomic_stat = ok ? 0 : 1;
    ll_rel(&g_ll[st].v);
}

void spu_coh_putllc_unlock(spu_context* ctx, uint32_t ea, int ok)
{
    const unsigned st = ll_idx_locked(ea);
    __atomic_store_n(&ctx->resv_valid, 0, __ATOMIC_RELEASE);
    if (__builtin_expect(!coh_release_locked_fast(ctx, st), 0))
        return coh_putllc_unlock_release_slow(ctx, ea, ok, st);
    LLStripe* const stripe = &g_ll[st];
    if (ok && __builtin_expect(coh_stripe_reserved(stripe), 0))
        return coh_putllc_unlock_notify_slow(ctx, ea, ok, st);
    ctx->atomic_stat = ok ? 0 : 1;
    ll_rel(&stripe->v);
}

static __attribute__((noinline, cold)) void coh_putlluc_unlock_notify_slow(
    spu_context* ctx, uint32_t ea, unsigned st)
{
    coh_notify_write_slow(ea, NULL, 1);
    __atomic_store_n(&ctx->resv_valid, 0, __ATOMIC_RELEASE);
    ctx->atomic_stat = 2;
    if (!coh_release_locked_fast_stripe(ctx, &g_ll[st]))
        coh_release_locked_slow(ctx, ea);
    ll_rel(&g_ll[st].v);
}

static __attribute__((noinline, cold)) void coh_putlluc_unlock_release_slow(
    spu_context* ctx, uint32_t ea, unsigned st)
{
    coh_release_locked_slow(ctx, ea);
    ll_rel(&g_ll[st].v);
}

void spu_coh_putlluc_unlock(spu_context* ctx, uint32_t ea)
{
    const unsigned st = ll_idx_locked(ea);
    LLStripe* const stripe = &g_ll[st];
    if (__builtin_expect(coh_stripe_reserved(stripe), 0))
        return coh_putlluc_unlock_notify_slow(ctx, ea, st);
    /* The stripe mask is known empty here, so only release the slot's private
     * rline; skip the redundant resv_mask RMW on this unconditional path. */
    __atomic_store_n(&ctx->resv_valid, 0, __ATOMIC_RELEASE);
    ctx->atomic_stat = 2;
    int s;
    if (__builtin_expect(!coh_release_slot_fast(ctx, &s), 0))
        return coh_putlluc_unlock_release_slow(ctx, ea, st);
    ll_rel(&stripe->v);
}


/* ===========================================================================
 * v243A (2026-10-20): lean guest accessors for the lifted PPU code -- runtime side.
 *
 * ps3recomp/tools/ppu_memacc_v243.py (CMake PORT_PPU_MEMLEAN=AB) gives listed lifted functions a twin whose guest
 * loads/stores use the helpers of ps3recomp/runtime/ppu/ppu_memory_v243.h: no bounds compare on 8/16/64-bit loads,
 * immediate compares on 32-bit loads, and ONE byte test per store (g_v243a_stflag[x >> 7]) instead of the bounds
 * compare + reservation-bitmap bit extraction (+ the 32-bit special-word compare). Those helpers equal the v96b/v156
 * inline gates only in the runtime's STANDARD fast mode, so the dispatchers run them only after this function has
 * seen exactly the standard limit values (they then never change: ppu_vm_gate_update() inputs are fixed without
 * PS3_NULL_SWEEP / SPU_ATOM_EA / DEP_TRACE / the VM_SLOW-style diagnostic envs, all of which make a limit differ).
 * g_v243a_sel: -1 = undecided (old code; the dispatchers call here), 0 = old code for good,
 *              1 / 2 = lean code only in even / odd PS3_AB phases (V243A_MEM_PHASE=0 / 1), 3 = lean always (default).
 * V243A_MEM=0 forces 0. Without the AB build nothing calls this and nothing reads the table (the mirror stays off).
 * Table bits: bit0 = an SPU reserved the line (set together with s_coh_bitmap: the enable scan copies the bits set so
 * far, spu_coh_reserve mirrors every later one before the reservation is observable -- Dekker on s_v243a_mirror);
 * bit1 = every store width goes out of line (null page lines 0..31, the last line: x > 0xFFFFFFF8 wraps);
 * bit2 = 32-bit stores go out of line (lines >= 0xE0000000, the line of 0xDFFFFFFC, the GCM FIFO-put line).
 * Any address the old gate sends out of line has its line flagged; the other addresses of a flagged line also go out
 * of line now, where vm_write* in VM_FAST mode performs the identical plain store. NOTE for future code: anything that
 * sets s_coh_bitmap bits after start-up outside spu_coh_reserve must also OR bit0 here (infamous_clock_probe.h marks
 * its lines at ps3_load_prx_modules time, before guest code runs -> covered by the enable scan).
 * ===========================================================================*/
volatile int g_v243a_sel = -1;
static volatile int s_v243a_once = 0;
extern int      g_vm_fast_inline;                               /* ppu_loader.cpp */
extern uint64_t g_ppu_ld_lim, g_ppu_st_lim2, g_ppu_vst_lim2, g_ppu_ld32_lim, g_ppu_st32_lim2;
extern uint32_t ppu_vm_size, ppu_hle_inject_base;
void v243a_lean_try(void)
{
    if (__atomic_load_n(&g_v243a_sel, __ATOMIC_ACQUIRE) >= 0) return;
    /* vm_fast_init() sets g_vm_fast_inline first and the limits right after: wait until both are visible */
    if (!__atomic_load_n(&g_vm_fast_inline, __ATOMIC_ACQUIRE) || !__atomic_load_n(&g_ppu_ld_lim, __ATOMIC_ACQUIRE)) return;
    if (__atomic_exchange_n(&s_v243a_once, 1, __ATOMIC_ACQ_REL)) return;   /* another thread decides; old code meanwhile */
    const int std = g_ppu_ld_lim == ~0ull && g_ppu_ld32_lim == 0xE0000000ull && g_ppu_st_lim2 == 0xFFFFF000ull &&
                    g_ppu_vst_lim2 == 0xFFFFF000ull && g_ppu_st32_lim2 == 0xDFFFF000ull && ppu_vm_size == 0 &&
                    !getenv("PS3_NULL_SWEEP");
    const char* e = getenv("V243A_MEM");
    const char* ph = getenv("V243A_MEM_PHASE");
    const int want = (e && *e == '0') ? 0 : (ph && (*ph == '0' || *ph == '1')) ? 1 + (*ph - '0') : 3;
    if (!std || !want) {
        fprintf(stderr, "[v243A] lean guest accessors OFF (%s): ld %llx ld32 %llx st %llx vst %llx st32 %llx vm_size %x\n",
                !want ? "V243A_MEM=0" : "runtime not in the standard fast mode",
                (unsigned long long)g_ppu_ld_lim, (unsigned long long)g_ppu_ld32_lim, (unsigned long long)g_ppu_st_lim2,
                (unsigned long long)g_ppu_vst_lim2, (unsigned long long)g_ppu_st32_lim2, (unsigned)ppu_vm_size);
        fflush(stderr);
        __atomic_store_n(&g_v243a_sel, 0, __ATOMIC_RELEASE);
        return;
    }
    const uint32_t NL = 1u << 25;
    for (uint32_t l = 0; l < (0x1000u >> 7); l++) __atomic_fetch_or(&g_v243a_stflag[l], (unsigned char)2u, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_v243a_stflag[0xDFFFFFFCu >> 7], (unsigned char)4u, __ATOMIC_RELAXED);
    /* Lines >= 0xE0000000 (4 MiB of BSS) are outside the RSX watch-armed page
     * range and no reservation has mirrored into them while s_v243a_mirror is
     * still 0 (see the store below), so the zero range can be filled directly
     * instead of 4.19M atomic byte RMWs. */
    memset(&g_v243a_stflag[0xE0000000u >> 7], 4,
           (size_t)(NL - (0xE0000000u >> 7)));
    __atomic_fetch_or(&g_v243a_stflag[NL - 1u], (unsigned char)2u, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_v243a_stflag[(ppu_hle_inject_base + 0x2000u) >> 7], (unsigned char)4u, __ATOMIC_RELAXED);
    /* Publish the mirror flag before scanning s_coh_bitmap (Dekker): a
     * concurrent reserve either had its bitmap bit copied by the scan below or
     * sees this flag and sets bit0 itself. The scan order is unchanged. */
    __atomic_store_n(&s_v243a_mirror, 1, __ATOMIC_SEQ_CST);
    unsigned long copied = 0;
#if SPU_COH_WORD_ATOMICS
    {
        /* Word-scan the (almost always clean) 4 MiB reservation bitmap: skip
         * 64 lines per zero qword, then ctz-iterate only dirty words. Little-
         * and big-endian loads normalize to bit (line & 63). */
        typedef uint64_t coh_bm64 __attribute__((__may_alias__));
        const coh_bm64* const bm64 = (const coh_bm64*)(const void*)s_coh_bitmap;
        const uint32_t nq = SPU_COH_BITMAP_SZ / 8u;
        for (uint32_t q = 0; q < nq; q++) {
            uint64_t w = __atomic_load_n(&bm64[q], __ATOMIC_SEQ_CST);
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
            w = __builtin_bswap64(w);
#endif
            while (w) {
                unsigned k = (unsigned)__builtin_ctzll(w);
                w &= w - 1ull;
                const uint32_t l = q * 64u + k;
                if (!(__atomic_load_n(&g_v243a_stflag[l], __ATOMIC_RELAXED) & 1u))
                    __atomic_fetch_or(&g_v243a_stflag[l], (unsigned char)1u, __ATOMIC_SEQ_CST);
                copied++;
            }
        }
    }
#else
    for (uint32_t i = 0; i < SPU_COH_BITMAP_SZ; i++) {
        unsigned b = __atomic_load_n(&s_coh_bitmap[i], __ATOMIC_SEQ_CST);
        while (b) { unsigned k = (unsigned)__builtin_ctz(b); b &= b - 1u;
            __atomic_fetch_or(&g_v243a_stflag[i * 8u + k], (unsigned char)1u, __ATOMIC_SEQ_CST); copied++; }
    }
#endif
    __atomic_store_n(&g_v243a_sel, want, __ATOMIC_RELEASE);
    fprintf(stderr, "[v243A] lean guest accessors ON (sel %d: %s), %lu reserved lines copied from s_coh_bitmap\n",
            want, want == 3 ? "always" : want == 1 ? "even PS3_AB phases" : "odd PS3_AB phases", copied);
    fflush(stderr);
}

/* v245 PORT_PPU_MEMLEAN=ALL startup gate. Direct lean bodies deliberately have
 * no old-code twin and no per-call selector, so validate the model once before
 * dispatching the first guest instruction. Fail closed instead of executing a
 * direct body with an uninitialised flag table. AB builds retain V243A_MEM=0. */
int v243a_lean_require(void)
{
    v243a_lean_try();
    const int sel = __atomic_load_n(&g_v243a_sel, __ATOMIC_ACQUIRE);
    if (sel == 3) return 1;
    fprintf(stderr, "[v245] PORT_PPU_MEMLEAN=ALL requires the standard fast memory mode; "
                    "use an AB/OFF build for V243A_MEM=0 or memory diagnostics (selector %d)\n", sel);
    fflush(stderr);
    return 0;
}

#ifdef __cplusplus
}
#endif
