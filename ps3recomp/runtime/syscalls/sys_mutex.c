/*
 * ps3recomp - Kernel mutex syscalls (implementation)
 *
 * Zen 2 / ARM64 fast path:
 * - 128-byte-aligned sidecar slots with a 512-byte (power-of-two) stride
 *   eliminate false sharing across the 80 B public g_sys_mutexes[] array on
 *   both 64 B (x86-64) and 128 B (ARM64/Apple Silicon) cache lines, and turn
 *   slot indexing into a single shift instead of a 3x64 multiply sequence.
 * - Uncontended non-recursive and recursive lock/unlock run in a single
 *   atomic CAS on the slot's 0/1/2 Drepper state word with zero libc mutex
 *   call overhead and full TSan-clean acquire/release happens-before edges.
 * - Contended slow path spins briefly (read-only pause loop) before parking
 *   on a persistent per-slot lock+condvar that survives slot recycling.
 * - O(1) amortized slot allocation cursor replaces linear scans over 8192 slots.
 * - Cross-thread ownership and deadlock checks strictly track ctx->thread_id
 *   for 100% LV2 semantics.
 */

#include "sys_mutex.h"
#include "../platform/darwin_compat.h"
#include "sys_timer.h"   /* lv2_usec_deadline: sub-ms timed waits */
#include "../memory/vm.h"
#include <string.h>
#include <stdio.h>

#if defined(_MSC_VER)
#  include <intrin.h>
#  define MTX_ALIGN128 __declspec(align(128))
#  define MTX_LIKELY(x)   (x)
#  define MTX_UNLIKELY(x) (x)
#  define MTX_PAUSE()     YieldProcessor()
#  define MTX_BSWAP32(x)  _byteswap_ulong((unsigned long)(x))
static __forceinline int32_t mtx_load_rlx32(const volatile int32_t* p) { return *p; }
static __forceinline void mtx_store_rlx32(volatile int32_t* p, int32_t v) { *p = v; }
static __forceinline int32_t mtx_load_acq32(const volatile int32_t* p) { int32_t v = *p; _ReadBarrier(); return v; }
static __forceinline void mtx_store_rel32(volatile int32_t* p, int32_t v) { _WriteBarrier(); *p = v; }
/* Aligned 64-bit loads/stores are atomic on Windows x64; using Interlocked*
 * here would turn every fast-path owner_tid read/write into a locked RMW
 * that bounces the mutex cache line (and diverges from the GCC fast path). */
static __forceinline uint64_t mtx_load_rlx64(const volatile uint64_t* p) { return *p; }
static __forceinline void mtx_store_rlx64(volatile uint64_t* p, uint64_t v) { *p = v; }
static __forceinline void mtx_store_rel64(volatile uint64_t* p, uint64_t v) { _WriteBarrier(); *p = v; }
static __forceinline int mtx_cas_acq32(volatile int32_t* p, int32_t* exp, int32_t des) {
    int32_t prev = (int32_t)InterlockedCompareExchange((volatile LONG*)p, (LONG)des, (LONG)*exp);
    if (prev == *exp) return 1;
    *exp = prev;
    return 0;
}
static __forceinline int mtx_cas_rel32(volatile int32_t* p, int32_t* exp, int32_t des) {
    int32_t prev = (int32_t)InterlockedCompareExchange((volatile LONG*)p, (LONG)des, (LONG)*exp);
    if (prev == *exp) return 1;
    *exp = prev;
    return 0;
}
static __forceinline int32_t mtx_xchg_acq32(volatile int32_t* p, int32_t v) {
    return (int32_t)InterlockedExchange((volatile LONG*)p, (LONG)v);
}
#  define MTX_LOAD_RLX32(p)     mtx_load_rlx32((const volatile int32_t*)(p))
#  define MTX_STORE_RLX32(p, v) mtx_store_rlx32((volatile int32_t*)(p), (int32_t)(v))
#  define MTX_LOAD_ACQ32(p)     mtx_load_acq32((const volatile int32_t*)(p))
#  define MTX_STORE_REL32(p, v) mtx_store_rel32((volatile int32_t*)(p), (int32_t)(v))
#  define MTX_LOAD_RLX64(p)     mtx_load_rlx64((const volatile uint64_t*)(p))
#  define MTX_STORE_RLX64(p, v) mtx_store_rlx64((volatile uint64_t*)(p), (uint64_t)(v))
#  define MTX_STORE_REL64(p, v) mtx_store_rel64((volatile uint64_t*)(p), (uint64_t)(v))
#  define MTX_CAS_ACQ32(p, e, d) mtx_cas_acq32((volatile int32_t*)(p), (e), (d))
#  define MTX_CAS_REL32(p, e, d) mtx_cas_rel32((volatile int32_t*)(p), (e), (d))
#  define MTX_XCHG_ACQ32(p, v)   mtx_xchg_acq32((volatile int32_t*)(p), (int32_t)(v))
#  define MTX_XCHG_REL32(p, v)   mtx_xchg_acq32((volatile int32_t*)(p), (int32_t)(v))
#else
#  if defined(__x86_64__) || defined(__i386__)
#    define MTX_PAUSE() __builtin_ia32_pause()
#  elif defined(__aarch64__) || defined(__arm__)
#    define MTX_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#  else
#    define MTX_PAUSE() ((void)0)
#  endif
#  define MTX_ALIGN128 __attribute__((aligned(128)))
#  define MTX_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define MTX_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define MTX_BSWAP32(x)  __builtin_bswap32((uint32_t)(x))
#  define MTX_LOAD_RLX32(p)      __atomic_load_n((p), __ATOMIC_RELAXED)
#  define MTX_STORE_RLX32(p, v)  __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  define MTX_LOAD_ACQ32(p)      __atomic_load_n((p), __ATOMIC_ACQUIRE)
#  define MTX_STORE_REL32(p, v)  __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#  define MTX_LOAD_RLX64(p)      __atomic_load_n((p), __ATOMIC_RELAXED)
#  define MTX_STORE_RLX64(p, v)  __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  define MTX_STORE_REL64(p, v)  __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#  define MTX_CAS_ACQ32(p, e, d) __atomic_compare_exchange_n((p), (e), (d), 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)
#  define MTX_CAS_REL32(p, e, d) __atomic_compare_exchange_n((p), (e), (d), 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED)
#  define MTX_XCHG_ACQ32(p, v)   __atomic_exchange_n((p), (v), __ATOMIC_ACQUIRE)
#  define MTX_XCHG_REL32(p, v)   __atomic_exchange_n((p), (v), __ATOMIC_RELEASE)
#endif

#if defined(_MSC_VER)
#  define MTX_COLD_NOINLINE __declspec(noinline)
#  define MTX_NOINLINE      __declspec(noinline)
#  define MTX_NOIPA
#else
#  define MTX_COLD_NOINLINE __attribute__((cold, noinline))
#  define MTX_NOINLINE      __attribute__((noinline))
#  if defined(__GNUC__) && !defined(__clang__)
#    define MTX_NOIPA       __attribute__((noipa))
#  else
#    define MTX_NOIPA
#  endif
#endif

/* Keep cold helper returns opaque to IPO so tail-called cold paths stay
 * tail jumps instead of forcing stack frames into the hot syscall entry. */
static volatile int64_t s_mtx_cold_zero = 0;
static inline int64_t mtx_cold_rc(int64_t rc)
{
    return rc + s_mtx_cold_zero;
}

/* ---------------------------------------------------------------------------
 * Globals & 128B-aligned sidecar
 * -----------------------------------------------------------------------*/
MTX_ALIGN128 sys_mutex_info g_sys_mutexes[SYS_MUTEX_MAX];

/* Drepper 3-state mutex word:
 *   0 = unlocked
 *   1 = locked, no waiters
 *   2 = locked, possibly waiters parked on wait_cv
 *  -1 = destroyed/inactive (defunct slot; distinguishes ESRCH from EBUSY/EPERM
 *       without a separate acquire load of `active` on the uncontended path)
 * Line 0 (128 B) holds all hot fields accessed on the fast path. Each native
 * primitive gets its own 128 B line so it never straddles or shares a cache
 * line on either x86-64 (64 B + adjacent prefetch) or ARM64 (128 B). A final
 * 128 B pad keeps the slot stride at a power-of-two 512 B for shift indexing. */
#ifdef _WIN32
typedef union mtx_native_line {
    SRWLOCK            lock;
    CONDITION_VARIABLE cv;
    uint8_t            pad[128];
} mtx_native_line;
#else
typedef union mtx_native_line {
    pthread_mutex_t    lock;
    pthread_cond_t     cv;
    uint8_t            pad[128];
} mtx_native_line;
#endif

typedef struct mtx_fast_slot {
    int32_t  state;
    int32_t  active;
    uint64_t owner_tid;
    int32_t  lock_count;
    int32_t  recursive;
    int32_t  waiters;
    int32_t  initialized;
    uint8_t  pad0[128 - 32];
    mtx_native_line wait_lock_line;
    mtx_native_line wait_cv_line;
    uint8_t  pad1[128];
} mtx_fast_slot;

static MTX_ALIGN128 mtx_fast_slot s_mtx_fast[SYS_MUTEX_MAX];
static int s_mtx_alloc_hint = 0;

#ifdef _WIN32
static SRWLOCK s_mtx_table_lock = SRWLOCK_INIT;
static void mtx_table_lock(void)   { AcquireSRWLockExclusive(&s_mtx_table_lock); }
static void mtx_table_unlock(void) { ReleaseSRWLockExclusive(&s_mtx_table_lock); }
#else
static pthread_mutex_t s_mtx_table_lock = PTHREAD_MUTEX_INITIALIZER;
static void mtx_table_lock(void)   { pthread_mutex_lock(&s_mtx_table_lock); }
static void mtx_table_unlock(void) { pthread_mutex_unlock(&s_mtx_table_lock); }
#endif

static int mtx_find_free(void)
{
    int start = s_mtx_alloc_hint;
    if (start < 0 || start >= SYS_MUTEX_MAX) start = 0;
    for (int k = 0; k < SYS_MUTEX_MAX; k++) {
        int i = start + k;
        if (i >= SYS_MUTEX_MAX) i -= SYS_MUTEX_MAX;
        if (!MTX_LOAD_RLX32(&s_mtx_fast[i].active)) {
            s_mtx_alloc_hint = (i + 1 < SYS_MUTEX_MAX) ? (i + 1) : 0;
            return i;
        }
    }
    return -1;
}

static inline uint32_t read_be32_raw(const uint8_t* p)
{
    uint32_t val;
    memcpy(&val, p, sizeof(val));
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    val = MTX_BSWAP32(val);
#endif
    return val;
}

/* Byteswap helper for writing u32 to guest memory */
static inline void write_be32(uint32_t addr, uint32_t val)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    val = MTX_BSWAP32(val);
#endif
    memcpy(vm_to_host(addr), &val, sizeof(val));
}

static MTX_COLD_NOINLINE void mtx_init_slot_sync(mtx_fast_slot* s)
{
    if (s->initialized) return;
#ifdef _WIN32
    InitializeSRWLock(&s->wait_lock_line.lock);
    InitializeConditionVariable(&s->wait_cv_line.cv);
#else
    pthread_mutex_init(&s->wait_lock_line.lock, NULL);
#if !defined(__APPLE__) && defined(CLOCK_MONOTONIC)
    pthread_condattr_t cattr;
    pthread_condattr_init(&cattr);
    pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
    pthread_cond_init(&s->wait_cv_line.cv, &cattr);
    pthread_condattr_destroy(&cattr);
#else
    pthread_cond_init(&s->wait_cv_line.cv, NULL);
#endif
#endif
    MTX_STORE_REL32(&s->initialized, 1);
}

/* State was already released with XCHG (0/1/2 -> 0). Wake one parked waiter
 * only after acquiring wait_lock so a waiter cannot miss the transition
 * between its XCHG(state,2) and cond_wait. */
static MTX_COLD_NOINLINE MTX_NOIPA int64_t mtx_wake_waiters(mtx_fast_slot* s)
{
#ifdef _WIN32
    AcquireSRWLockExclusive(&s->wait_lock_line.lock);
    int wake = (s->waiters > 0);
    ReleaseSRWLockExclusive(&s->wait_lock_line.lock);
    if (wake) WakeConditionVariable(&s->wait_cv_line.cv);
#else
    pthread_mutex_lock(&s->wait_lock_line.lock);
    int wake = (s->waiters > 0);
    pthread_mutex_unlock(&s->wait_lock_line.lock);
    if (wake) pthread_cond_signal(&s->wait_cv_line.cv);
#endif
    return mtx_cold_rc(CELL_OK);
}

static MTX_COLD_NOINLINE MTX_NOIPA int mtx_cond_prepare_wake(mtx_fast_slot* s)
{
    (void)mtx_wake_waiters(s);
    return (int)mtx_cold_rc(CELL_OK);
}

/* Non-owner unlock is cold; keep its active/EPERM/ESRCH selection out of
 * sys_mutex_unlock's uncontended path and preserve a tail call. */
static MTX_COLD_NOINLINE MTX_NOIPA int64_t mtx_unlock_bad_owner(mtx_fast_slot* s)
{
    if (!MTX_LOAD_ACQ32(&s->active))
        return mtx_cold_rc((int64_t)(int32_t)CELL_ESRCH);
    return mtx_cold_rc((int64_t)(int32_t)CELL_EPERM);
}

static MTX_NOINLINE MTX_NOIPA int64_t mtx_lock_slow(mtx_fast_slot* s, uint64_t caller_tid, uint64_t timeout_us)
{
    if (MTX_UNLIKELY(!MTX_LOAD_ACQ32(&s->active)))
        return (int64_t)(int32_t)CELL_ESRCH;

    /* Bounded read-only spin on Zen 2 before sleeping: avoids OS park/wake
     * for short critical sections without hammering RFO traffic. */
    for (int spin = 0; spin < 32; spin++) {
        int32_t st = MTX_LOAD_RLX32(&s->state);
        if (st == 0) {
            int32_t exp = 0;
            if (MTX_CAS_ACQ32(&s->state, &exp, 1)) {
                MTX_STORE_RLX64(&s->owner_tid, caller_tid);
                MTX_STORE_RLX32(&s->lock_count, 1);
                return CELL_OK;
            }
        } else if (MTX_UNLIKELY(st < 0)) {
            return (int64_t)(int32_t)CELL_ESRCH;
        }
        MTX_PAUSE();
    }

#ifdef _WIN32
    int64_t deadline = (timeout_us > 0) ? lv2_usec_deadline(timeout_us) : 0;
    AcquireSRWLockExclusive(&s->wait_lock_line.lock);
    s->waiters++;
    for (;;) {
        int32_t old = MTX_XCHG_ACQ32(&s->state, 2);
        if (old == 0) break;
        if (MTX_UNLIKELY(old < 0)) {
            MTX_STORE_REL32(&s->state, -1);
            s->waiters--;
            ReleaseSRWLockExclusive(&s->wait_lock_line.lock);
            return (int64_t)(int32_t)CELL_ESRCH;
        }
        if (timeout_us == 0) {
            SleepConditionVariableSRW(&s->wait_cv_line.cv, &s->wait_lock_line.lock, INFINITE, 0);
        } else {
            if (lv2_deadline_passed(deadline)) {
                s->waiters--;
                ReleaseSRWLockExclusive(&s->wait_lock_line.lock);
                return (int64_t)(int32_t)CELL_ETIMEDOUT;
            }
            if (timeout_us < 1000) {
                ReleaseSRWLockExclusive(&s->wait_lock_line.lock);
                SwitchToThread();
                AcquireSRWLockExclusive(&s->wait_lock_line.lock);
            } else {
                DWORD ms = (timeout_us >= 1000000ULL) ? 1000 : (DWORD)((timeout_us + 999) / 1000);
                SleepConditionVariableSRW(&s->wait_cv_line.cv, &s->wait_lock_line.lock, ms, 0);
            }
        }
    }
    s->waiters--;
    if (s->waiters == 0) MTX_STORE_RLX32(&s->state, 1);
    ReleaseSRWLockExclusive(&s->wait_lock_line.lock);
#else
    struct timespec deadline;
    if (timeout_us > 0) {
#if !defined(__APPLE__) && defined(CLOCK_MONOTONIC)
        clock_gettime(CLOCK_MONOTONIC, &deadline);
#else
        clock_gettime(CLOCK_REALTIME, &deadline);
#endif
        deadline.tv_sec  += (time_t)(timeout_us / 1000000ULL);
        deadline.tv_nsec += (long)((timeout_us % 1000000ULL) * 1000ULL);
        if (deadline.tv_nsec >= 1000000000L) {
            deadline.tv_sec++;
            deadline.tv_nsec -= 1000000000L;
        }
    }
    pthread_mutex_lock(&s->wait_lock_line.lock);
    s->waiters++;
    for (;;) {
        int32_t old = MTX_XCHG_ACQ32(&s->state, 2);
        if (old == 0) break;
        if (MTX_UNLIKELY(old < 0)) {
            MTX_STORE_REL32(&s->state, -1);
            s->waiters--;
            pthread_mutex_unlock(&s->wait_lock_line.lock);
            return (int64_t)(int32_t)CELL_ESRCH;
        }
        if (timeout_us == 0) {
            pthread_cond_wait(&s->wait_cv_line.cv, &s->wait_lock_line.lock);
        } else {
            int rc = pthread_cond_timedwait(&s->wait_cv_line.cv, &s->wait_lock_line.lock, &deadline);
            if (rc == ETIMEDOUT) {
                /* One final acquisition attempt before declaring timeout. */
                int32_t old2 = MTX_XCHG_ACQ32(&s->state, 2);
                if (old2 == 0) break;
                if (MTX_UNLIKELY(old2 < 0)) {
                    MTX_STORE_REL32(&s->state, -1);
                    s->waiters--;
                    pthread_mutex_unlock(&s->wait_lock_line.lock);
                    return (int64_t)(int32_t)CELL_ESRCH;
                }
                s->waiters--;
                pthread_mutex_unlock(&s->wait_lock_line.lock);
                return (int64_t)(int32_t)CELL_ETIMEDOUT;
            }
        }
    }
    s->waiters--;
    if (s->waiters == 0) MTX_STORE_RLX32(&s->state, 1);
    pthread_mutex_unlock(&s->wait_lock_line.lock);
#endif

    MTX_STORE_RLX64(&s->owner_tid, caller_tid);
    MTX_STORE_RLX32(&s->lock_count, 1);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Internal helpers for sys_cond.c (same TU family, no header change needed)
 * -----------------------------------------------------------------------*/
int sys_mutex_fast_is_active(uint32_t mutex_id)
{
    if (mutex_id == 0 || mutex_id > SYS_MUTEX_MAX) return 0;
    return MTX_LOAD_ACQ32(&s_mtx_fast[mutex_id - 1].active);
}

int sys_mutex_fast_cond_prepare(uint32_t mutex_id, uint64_t caller_tid, int* out_depth)
{
    if (mutex_id == 0 || mutex_id > SYS_MUTEX_MAX)
        return (int32_t)CELL_ESRCH;
    mtx_fast_slot* s = &s_mtx_fast[mutex_id - 1];
    if (MTX_UNLIKELY(!MTX_LOAD_ACQ32(&s->active)))
        return (int32_t)CELL_ESRCH;
    if (MTX_UNLIKELY(MTX_LOAD_RLX64(&s->owner_tid) != caller_tid))
        return (int32_t)CELL_EPERM;
    int32_t depth = MTX_LOAD_RLX32(&s->lock_count);
    if (MTX_UNLIKELY(depth <= 0))
        return (int32_t)CELL_EPERM;
    *out_depth = (int)depth;
    /* Mirror cleared owner/count for diagnostic readers / semantic tests */
    sys_mutex_info* m = &g_sys_mutexes[mutex_id - 1];
    MTX_STORE_RLX64(&m->owner_tid, 0);
    MTX_STORE_RLX32(&m->lock_count, 0);
    MTX_STORE_RLX32(&s->lock_count, 0);
    /* State release below publishes owner_tid=0 to the next owner. */
    MTX_STORE_RLX64(&s->owner_tid, 0);
    int32_t prev = MTX_XCHG_REL32(&s->state, 0);
    if (MTX_UNLIKELY(prev == 2))
        return mtx_cond_prepare_wake(s);
    return CELL_OK;
}

static MTX_NOINLINE MTX_NOIPA void mtx_cond_reacquire_slow(mtx_fast_slot* s,
                                                           uint32_t mutex_id,
                                                           uint64_t caller_tid,
                                                           int depth)
{
    mtx_lock_slow(s, caller_tid, 0);
    MTX_STORE_RLX32(&s->lock_count, depth);
    sys_mutex_info* m = &g_sys_mutexes[mutex_id - 1];
    MTX_STORE_RLX64(&m->owner_tid, caller_tid);
    MTX_STORE_RLX32(&m->lock_count, depth);
}

void sys_mutex_fast_cond_reacquire(uint32_t mutex_id, uint64_t caller_tid, int depth)
{
    mtx_fast_slot* s = &s_mtx_fast[mutex_id - 1];
    int32_t exp = 0;
    if (MTX_LIKELY(MTX_CAS_ACQ32(&s->state, &exp, 1))) {
        MTX_STORE_RLX64(&s->owner_tid, caller_tid);
        MTX_STORE_RLX32(&s->lock_count, depth);
        /* Mirror owner/count so test_cond_semantics.c and watchdog dumps match. */
        sys_mutex_info* m = &g_sys_mutexes[mutex_id - 1];
        MTX_STORE_RLX64(&m->owner_tid, caller_tid);
        MTX_STORE_RLX32(&m->lock_count, depth);
        return;
    }
    mtx_cond_reacquire_slow(s, mutex_id, caller_tid, depth);
}

/* ---------------------------------------------------------------------------
 * sys_mutex_create
 *
 * r3 = pointer to receive mutex ID (u32*)
 * r4 = pointer to attribute struct
 * -----------------------------------------------------------------------*/
int64_t sys_mutex_create(ppu_context* ctx)
{
    uint32_t id_out_addr = LV2_ARG_PTR(ctx, 0);
    uint32_t attr_addr   = LV2_ARG_PTR(ctx, 1);

    /* Parse guest attributes before taking the global table lock. */
    uint32_t proto = 0;
    int32_t  rec   = 0;
    uint64_t name64 = 0;
    if (attr_addr != 0) {
        const uint8_t* attr_raw = (const uint8_t*)vm_to_host(attr_addr);
        proto = read_be32_raw(attr_raw + 0);
        rec   = (read_be32_raw(attr_raw + 4) == SYS_SYNC_RECURSIVE) ? 1 : 0;
        memcpy(&name64, attr_raw + 24, 8);
    }

    mtx_table_lock();

    int slot = mtx_find_free();
    if (slot < 0) {
        mtx_table_unlock();
        return (int64_t)(int32_t)CELL_EAGAIN;
    }

    sys_mutex_info* m = &g_sys_mutexes[slot];
    mtx_fast_slot*  s = &s_mtx_fast[slot];

    if (!s->initialized) mtx_init_slot_sync(s);

    m->protocol = proto;
    m->recursive = rec;
    memcpy(m->name, &name64, 8);
    MTX_STORE_RLX64(&m->owner_tid, 0);
    MTX_STORE_RLX32(&m->lock_count, 0);
    MTX_STORE_REL32(&m->active, 1);

    MTX_STORE_RLX32(&s->state, 0);
    MTX_STORE_RLX64(&s->owner_tid, 0);
    MTX_STORE_RLX32(&s->lock_count, 0);
    MTX_STORE_RLX32(&s->recursive, rec);
    MTX_STORE_REL32(&s->active, 1);

    uint32_t mutex_id = (uint32_t)(slot + 1);
    mtx_table_unlock();

    /* Guest-visible output write is not needed to order table mutation. */
    if (id_out_addr != 0) {
        write_be32(id_out_addr, mutex_id);
    }
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_mutex_destroy
 *
 * r3 = mutex_id
 * -----------------------------------------------------------------------*/
int64_t sys_mutex_destroy(ppu_context* ctx)
{
    uint32_t mutex_id = LV2_ARG_U32(ctx, 0);

    if (MTX_UNLIKELY(mutex_id == 0 || mutex_id > SYS_MUTEX_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

    int slot = (int)(mutex_id - 1);
    mtx_table_lock();

    mtx_fast_slot* s = &s_mtx_fast[slot];
    if (MTX_UNLIKELY(!MTX_LOAD_RLX32(&s->active))) {
        mtx_table_unlock();
        return (int64_t)(int32_t)CELL_ESRCH;
    }
    if (MTX_UNLIKELY(MTX_LOAD_ACQ32(&s->state) != 0)) {
        mtx_table_unlock();
        return (int64_t)(int32_t)CELL_EBUSY;
    }

    /* Native wait_lock/wait_cv stay initialized across slot recycling so a
     * racing caller can never touch a destroyed host primitive. */
    MTX_STORE_RLX64(&s->owner_tid, 0);
    MTX_STORE_REL32(&s->state, -1);
    MTX_STORE_REL32(&s->active, 0);
    MTX_STORE_REL32(&g_sys_mutexes[slot].active, 0);
    if (slot < s_mtx_alloc_hint) s_mtx_alloc_hint = slot;

    mtx_table_unlock();
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_mutex_lock
 *
 * r3 = mutex_id
 * r4 = timeout_usec (0 = infinite)
 * -----------------------------------------------------------------------*/
int64_t sys_mutex_lock(ppu_context* ctx)
{
    uint32_t mutex_id   = LV2_ARG_U32(ctx, 0);
    uint64_t timeout_us = LV2_ARG_U64(ctx, 1);

    if (MTX_UNLIKELY(mutex_id == 0 || mutex_id > SYS_MUTEX_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

    mtx_fast_slot* s = &s_mtx_fast[mutex_id - 1];
    uint64_t caller_tid = ctx->thread_id;

    /* Test-and-test-and-set before the acquire CAS: a blocked lock call
     * only reads the shared state line instead of bouncing it with an RMW
     * before entering the bounded slow-path spin.  The -1 destroyed sentinel
     * folds the active check into this single state load. */
    int32_t st = MTX_LOAD_RLX32(&s->state);
    if (MTX_LIKELY(st == 0)) {
        int32_t exp = 0;
        if (MTX_LIKELY(MTX_CAS_ACQ32(&s->state, &exp, 1))) {
            MTX_STORE_RLX64(&s->owner_tid, caller_tid);
            MTX_STORE_RLX32(&s->lock_count, 1);
            return CELL_OK;
        }
        st = exp;
    }
    if (MTX_UNLIKELY(st < 0))
        return (int64_t)(int32_t)CELL_ESRCH;

    /* Already owned by this guest thread? */
    if (MTX_LOAD_RLX64(&s->owner_tid) == caller_tid) {
        if (!MTX_LOAD_RLX32(&s->recursive))
            return (int64_t)(int32_t)CELL_EDEADLK;
        MTX_STORE_RLX32(&s->lock_count, MTX_LOAD_RLX32(&s->lock_count) + 1);
        return CELL_OK;
    }

    return mtx_lock_slow(s, caller_tid, timeout_us);
}

/* ---------------------------------------------------------------------------
 * sys_mutex_trylock
 *
 * r3 = mutex_id
 * -----------------------------------------------------------------------*/
int64_t sys_mutex_trylock(ppu_context* ctx)
{
    uint32_t mutex_id = LV2_ARG_U32(ctx, 0);

    if (MTX_UNLIKELY(mutex_id == 0 || mutex_id > SYS_MUTEX_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

    mtx_fast_slot* s = &s_mtx_fast[mutex_id - 1];
    uint64_t caller_tid = ctx->thread_id;

    /* Test-and-test-and-set: a polling trylock on a busy mutex only reads the
     * shared state line instead of issuing a locked RMW that bounces it. */
    int32_t st = MTX_LOAD_RLX32(&s->state);
    if (MTX_LIKELY(st == 0)) {
        int32_t exp = 0;
        if (MTX_LIKELY(MTX_CAS_ACQ32(&s->state, &exp, 1))) {
            MTX_STORE_RLX64(&s->owner_tid, caller_tid);
            MTX_STORE_RLX32(&s->lock_count, 1);
            return CELL_OK;
        }
        st = exp;
    }
    if (MTX_UNLIKELY(st < 0))
        return (int64_t)(int32_t)CELL_ESRCH;

    if (MTX_UNLIKELY(MTX_LOAD_RLX64(&s->owner_tid) == caller_tid) &&
        MTX_LOAD_RLX32(&s->recursive)) {
        MTX_STORE_RLX32(&s->lock_count, MTX_LOAD_RLX32(&s->lock_count) + 1);
        return CELL_OK;
    }

    return (int64_t)(int32_t)CELL_EBUSY;
}

/* ---------------------------------------------------------------------------
 * sys_mutex_unlock
 *
 * r3 = mutex_id
 * -----------------------------------------------------------------------*/
int64_t sys_mutex_unlock(ppu_context* ctx)
{
    uint32_t mutex_id = LV2_ARG_U32(ctx, 0);

    if (MTX_UNLIKELY(mutex_id == 0 || mutex_id > SYS_MUTEX_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

    mtx_fast_slot* s = &s_mtx_fast[mutex_id - 1];
    uint64_t caller_tid = ctx->thread_id;

    if (MTX_UNLIKELY(MTX_LOAD_RLX64(&s->owner_tid) != caller_tid))
        return mtx_unlock_bad_owner(s);

    int32_t cnt = MTX_LOAD_RLX32(&s->lock_count);
    if (MTX_UNLIKELY(cnt > 1)) {
        MTX_STORE_RLX32(&s->lock_count, cnt - 1);
        return CELL_OK;
    }

    MTX_STORE_RLX32(&s->lock_count, 0);
    /* Ordered by the state release exchange immediately below. */
    MTX_STORE_RLX64(&s->owner_tid, 0);

    /* Single RMW replaces CAS+store slow path; old==2 means waiters parked or
     * about to park, so wake one after releasing the word. */
    int32_t prev = MTX_XCHG_REL32(&s->state, 0);
    if (MTX_UNLIKELY(prev == 2))
        return mtx_wake_waiters(s);

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Registration
 * -----------------------------------------------------------------------*/
void sys_mutex_init(lv2_syscall_table* tbl)
{
    /* Static storage starts zeroed. Avoid clobbering initialized native locks
     * if registration runs more than once in tests. */
    s_mtx_alloc_hint = 0;

    lv2_syscall_register(tbl, SYS_MUTEX_CREATE,  sys_mutex_create);
    lv2_syscall_register(tbl, SYS_MUTEX_DESTROY, sys_mutex_destroy);
    lv2_syscall_register(tbl, SYS_MUTEX_LOCK,    sys_mutex_lock);
    lv2_syscall_register(tbl, SYS_MUTEX_TRYLOCK, sys_mutex_trylock);
    lv2_syscall_register(tbl, SYS_MUTEX_UNLOCK,  sys_mutex_unlock);
}
