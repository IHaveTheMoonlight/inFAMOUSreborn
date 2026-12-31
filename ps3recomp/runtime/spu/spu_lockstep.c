/*
 * SPU lockstep gate implementation (faithful-adopt, from canersaka's fork).
 *
 * One global run token (spu_context* s_holder) shared by every registered SPU
 * host thread, protected by a single mutex+condvar. Members live in a fixed
 * ring (registration order; tombstoned, never compacted, on unregister). At
 * quantum expiry (yz_lockstep_tick) the holder hands the token to the next
 * RUNNABLE member (skipping members mid-block in a channel wait) and blocks
 * until granted the token again -- cooperative round robin, not a scheduler.
 *
 * Adapted for this tree: timestamps use a local monotonic-ns clock (our RdDec
 * uses dec_base_ns, not the guest timebase, so the decrementer-freeze anchor is
 * kept on the unused dec_start_tb field -- a refinement for a later pass).
 */
#include "../../libs/video/rsx_getenv_cache.h"   /* cached getenv(): SPU hot paths called getenv per PM run (2026-10-04) */
#include "spu_lockstep.h"
#include "spu_context.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#  include <intrin.h>
#  define LS_RELAX() _mm_pause()
static SRWLOCK            s_ls_lock = SRWLOCK_INIT;
static CONDITION_VARIABLE s_ls_cv   = CONDITION_VARIABLE_INIT;
#  define LS_LOCK()       AcquireSRWLockExclusive(&s_ls_lock)
#  define LS_UNLOCK()     ReleaseSRWLockExclusive(&s_ls_lock)
#  define LS_WAIT()       SleepConditionVariableSRW(&s_ls_cv, &s_ls_lock, INFINITE, 0)
#  define LS_BROADCAST()  WakeAllConditionVariable(&s_ls_cv)
static uint64_t ls_now_ns(void)
{
    static LARGE_INTEGER freq; if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER c; QueryPerformanceCounter(&c);
    return (uint64_t)((c.QuadPart * 1000000000ull) / (uint64_t)freq.QuadPart);
}
#else
#  include <pthread.h>
#  include <time.h>
#  if defined(__x86_64__) || defined(__i386__)
#    define LS_RELAX() __builtin_ia32_pause()
#  elif defined(__aarch64__)
#    define LS_RELAX() __asm__ __volatile__("yield" ::: "memory")
#  else
#    define LS_RELAX() ((void)0)
#  endif
static pthread_mutex_t s_ls_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  s_ls_cv   = PTHREAD_COND_INITIALIZER;
#  define LS_LOCK()       pthread_mutex_lock(&s_ls_lock)
#  define LS_UNLOCK()     pthread_mutex_unlock(&s_ls_lock)
#  define LS_WAIT()       pthread_cond_wait(&s_ls_cv, &s_ls_lock)
#  define LS_BROADCAST()  pthread_cond_broadcast(&s_ls_cv)
static uint64_t ls_now_ns(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
#endif

volatile int g_yz_lockstep_on = -1;

#define YZ_LOCKSTEP_MAX_SPUS         32
#define YZ_LOCKSTEP_DEFAULT_QUANTUM  65536ull
#define YZ_LOCKSTEP_STARVE_PRINTS    10
#define YZ_LOCKSTEP_STARVE_NS        (5ull * 1000000000ull)   /* 5s wall */

typedef struct {
    spu_context* ctx;
    int active;     /* 0 = free/tombstoned slot */
    int runnable;   /* 0 = mid channel wait (not eligible to receive the token) */
} yz_ls_slot;

static yz_ls_slot          s_ring[YZ_LOCKSTEP_MAX_SPUS];
static int                 s_ring_count = 0;
/* Pass 9: ring masks mirror slot active/runnable flags so token handoff and
 * starvation checks are O(1) bit scans (ctz) instead of 32-slot walks.
 * s_runnable_mask only ever contains active slots. All access holds s_ls_lock. */
static uint32_t            s_active_mask = 0;
static uint32_t            s_runnable_mask = 0;
static spu_context*        s_holder = 0;
static uint64_t            s_holder_acquired_ns = 0;
static uint64_t            s_quantum = YZ_LOCKSTEP_DEFAULT_QUANTUM;
static unsigned long long  s_pass_count = 0;
static int                 s_watchdog_prints = 0;

static atomic_flag  s_init_claimed = ATOMIC_FLAG_INIT;
static int          s_init_complete = 0;

static __attribute__((noinline, cold)) void ls_warn_armed(uint64_t q)
{
    fprintf(stderr, "[lockstep] ARMED quantum=%llu (SPU_LOCKSTEP=1; unset to disable)\n",
            (unsigned long long)q);
    fflush(stderr);
}

static __attribute__((noinline, cold)) void ls_arm_now(void)
{
    const char* e = getenv("SPU_LOCKSTEP");
    int on = (e && *e && *e != '0') ? 1 : 0;
    if (on) {
        const char* qs = getenv("SPU_LOCKSTEP_QUANTUM");
        uint64_t q = (qs && *qs) ? strtoull(qs, NULL, 10) : YZ_LOCKSTEP_DEFAULT_QUANTUM;
        if (q < 1) q = 1;
        s_quantum = q;
        ls_warn_armed(q);
    }
    __atomic_store_n(&g_yz_lockstep_on, on, __ATOMIC_RELEASE);
    spu_xfer_fast_refresh();
}

int yz_lockstep_enabled(void)
{
    if (__builtin_expect(__atomic_load_n(&s_init_complete, __ATOMIC_ACQUIRE) != 0, 1))
        return __atomic_load_n(&g_yz_lockstep_on, __ATOMIC_RELAXED);
    if (!atomic_flag_test_and_set_explicit(&s_init_claimed, memory_order_acq_rel)) {
        ls_arm_now();
        __atomic_store_n(&s_init_complete, 1, __ATOMIC_RELEASE);
    } else {
        while (!__atomic_load_n(&s_init_complete, __ATOMIC_ACQUIRE)) LS_RELAX();
    }
    return __atomic_load_n(&g_yz_lockstep_on, __ATOMIC_RELAXED);
}

/* Disabled lockstep is the default: one relaxed atomic load and a predicted
 * branch, with no second volatile re-read or out-of-line call. Pass 7 keeps
 * the tick/block entry points frameless leaves by tail-calling the enabled,
 * first-use and quantum-expiry bodies out of line. */

static __attribute__((noinline, cold)) void ls_warn_starvation(spu_context* ctx)
{
    s_watchdog_prints++;
    fprintf(stderr, "[lockstep] STARVATION token held >5s by spu=%X pc=0x%05X (pass #%llu)\n",
            ctx->spu_id, ctx->pc & SPU_LS_MASK, (unsigned long long)s_pass_count);
    fflush(stderr);
}

static __attribute__((noinline, cold)) void ls_warn_ring_full(spu_context* ctx)
{
    static int wn = 0;
    if (wn < 4) {
        wn++;
        fprintf(stderr, "[lockstep] WARNING ring full -- spu=%X runs UNGATED\n", ctx->spu_id);
        fflush(stderr);
    }
}

/* --- ring helpers; all callers hold s_ls_lock --- */
static SPU_THREAD_LOCAL int s_slot_hint = -1;
static int ls_find_slot(spu_context* ctx)
{
    const int h = s_slot_hint;
    if (__builtin_expect(h >= 0 && h < s_ring_count &&
                         s_ring[h].active && s_ring[h].ctx == ctx, 1))
        return h;
    const int count = s_ring_count;
    for (int i = 0; i < count; i++)
        if (s_ring[i].active && s_ring[i].ctx == ctx) { s_slot_hint = i; return i; }
    return -1;
}

static inline __attribute__((always_inline)) int ls_ctz32(uint32_t v)
{
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long bit = 0;
    _BitScanForward(&bit, (unsigned long)v);
    return (int)bit;
#else
    return __builtin_ctz(v);
#endif
}

static spu_context* ls_next_runnable_after(int after)
{
    if (after < 0 || after >= s_ring_count || after >= YZ_LOCKSTEP_MAX_SPUS) return 0;
    const uint32_t m = s_runnable_mask & ~(1u << after);
    if (!m) return 0;
    const uint32_t higher = (after < YZ_LOCKSTEP_MAX_SPUS - 1)
                          ? (m & (~0u << (after + 1))) : 0u;
    const int i = ls_ctz32(higher ? higher : m);
    return s_ring[i].ctx;
}

static int ls_any_other_active(int after)
{
    const uint32_t m = (after >= 0 && after < YZ_LOCKSTEP_MAX_SPUS)
                     ? ~(1u << after) : ~0u;
    return (s_active_mask & m) != 0u;
}

static void ls_acquire_locked(spu_context* ctx)
{
    uint64_t now = ls_now_ns();
    ctx->dec_start_tb += (now - ctx->lockstep_release_tb);  /* freeze anchor */
    s_holder = ctx;
    s_holder_acquired_ns = now;
}

static int ls_release_locked(spu_context* ctx, int keep_runnable)
{
    int idx = ls_find_slot(ctx);
    uint64_t now = ls_now_ns();

    if (s_holder == ctx && idx >= 0) {
        const uint64_t held = now - s_holder_acquired_ns;
        if (__builtin_expect(held > YZ_LOCKSTEP_STARVE_NS &&
                             s_watchdog_prints < YZ_LOCKSTEP_STARVE_PRINTS, 0) &&
            ls_any_other_active(idx))
            ls_warn_starvation(ctx);
    }

    if (idx >= 0) {
        s_ring[idx].runnable = keep_runnable;
        const uint32_t bit = 1u << idx;
        if (keep_runnable) s_runnable_mask |= bit;
        else               s_runnable_mask &= ~bit;
    }
    ctx->lockstep_release_tb = now;

    if (s_holder != ctx) return 0;

    spu_context* next = (idx >= 0) ? ls_next_runnable_after(idx) : 0;
    s_holder = next;
    if (next) {
        s_pass_count++;
        LS_BROADCAST();
        return 1;
    }
    return 0;
}

/* --- public API --- */
void yz_lockstep_register(spu_context* ctx)
{
    if (!yz_lockstep_enabled()) return;

    LS_LOCK();
    ctx->lockstep_quantum_ctr = 0;
    ctx->lockstep_release_tb = ls_now_ns();

    /* Pass 10: the active mask already mirrors every occupied slot, so the
     * lowest free slot is its lowest zero bit (ctz) instead of a linear walk.
     * Bits at/above s_ring_count are free too, covering first-time growth. */
    const uint32_t free_mask = ~s_active_mask;
    if (__builtin_expect(free_mask == 0u, 0)) {
        ls_warn_ring_full(ctx);
        LS_UNLOCK();
        return;   /* fail-open */
    }
    const int idx = ls_ctz32(free_mask);
    if (idx >= s_ring_count) s_ring_count = idx + 1;
    s_slot_hint = idx;   /* ctx is thread-pinned: first lookup is O(1) */
    s_ring[idx].ctx = ctx; s_ring[idx].active = 1; s_ring[idx].runnable = 1;
    s_active_mask |= 1u << idx;
    s_runnable_mask |= 1u << idx;

    if (s_holder == 0) {
        ls_acquire_locked(ctx);
    } else if (s_holder != ctx) {
        while (s_holder != ctx) LS_WAIT();
        ls_acquire_locked(ctx);
    }
    LS_UNLOCK();
}

void yz_lockstep_unregister(spu_context* ctx)
{
    if (__atomic_load_n(&g_yz_lockstep_on, __ATOMIC_RELAXED) != 1) return;
    LS_LOCK();
    int idx = ls_find_slot(ctx);
    if (idx >= 0) {
        const uint32_t bit = 1u << idx;
        const int was_holder = (s_holder == ctx);
        s_ring[idx].active = 0;
        s_active_mask &= ~bit;
        s_runnable_mask &= ~bit;
        if (s_slot_hint == idx) s_slot_hint = -1;
        if (was_holder) {
            spu_context* next = ls_next_runnable_after(idx);
            s_holder = next;
            if (next) { s_holder_acquired_ns = ls_now_ns(); LS_BROADCAST(); }
        }
    }
    LS_UNLOCK();
}

static __attribute__((noinline, cold)) void yz_lockstep_tick_expire(spu_context* ctx)
{
    ctx->lockstep_quantum_ctr = 0;

    LS_LOCK();
    if (ls_release_locked(ctx, /*keep_runnable=*/1)) {
        while (s_holder != ctx) LS_WAIT();
    }
    ls_acquire_locked(ctx);
    LS_UNLOCK();
}

static __attribute__((noinline, cold)) void yz_lockstep_tick_init(spu_context* ctx)
{
    if (!yz_lockstep_enabled()) return;
    if (__builtin_expect(++ctx->lockstep_quantum_ctr < s_quantum, 1)) return;
    yz_lockstep_tick_expire(ctx);
}

void yz_lockstep_tick(spu_context* ctx)
{
    const int on = __atomic_load_n(&g_yz_lockstep_on, __ATOMIC_RELAXED);
    if (__builtin_expect(on == 0, 1)) return;
    if (__builtin_expect(on < 0, 0)) {
        yz_lockstep_tick_init(ctx);
        return;
    }
    if (__builtin_expect(++ctx->lockstep_quantum_ctr < s_quantum, 1)) return;
    yz_lockstep_tick_expire(ctx);
}

static __attribute__((noinline, cold)) void yz_lockstep_block_begin_slow(spu_context* ctx)
{
    LS_LOCK();
    ls_release_locked(ctx, /*keep_runnable=*/0);
    LS_UNLOCK();
}

static __attribute__((noinline, cold)) void yz_lockstep_block_begin_init(spu_context* ctx)
{
    if (yz_lockstep_enabled()) yz_lockstep_block_begin_slow(ctx);
}

void yz_lockstep_block_begin(spu_context* ctx)
{
    const int on = __atomic_load_n(&g_yz_lockstep_on, __ATOMIC_RELAXED);
    if (__builtin_expect(on == 0, 1)) return;
    if (__builtin_expect(on < 0, 0)) {
        yz_lockstep_block_begin_init(ctx);
        return;
    }
    yz_lockstep_block_begin_slow(ctx);
}

static __attribute__((noinline, cold)) void yz_lockstep_block_end_slow(spu_context* ctx)
{
    LS_LOCK();
    int idx = ls_find_slot(ctx);
    if (idx >= 0) { s_ring[idx].runnable = 1; s_runnable_mask |= 1u << idx; }
    if (s_holder != 0 && s_holder != ctx) {
        while (s_holder != ctx) LS_WAIT();
    }
    ls_acquire_locked(ctx);
    LS_UNLOCK();
}

static __attribute__((noinline, cold)) void yz_lockstep_block_end_init(spu_context* ctx)
{
    if (yz_lockstep_enabled()) yz_lockstep_block_end_slow(ctx);
}

void yz_lockstep_block_end(spu_context* ctx)
{
    const int on = __atomic_load_n(&g_yz_lockstep_on, __ATOMIC_RELAXED);
    if (__builtin_expect(on == 0, 1)) return;
    if (__builtin_expect(on < 0, 0)) {
        yz_lockstep_block_end_init(ctx);
        return;
    }
    yz_lockstep_block_end_slow(ctx);
}
