/*
 * ps3recomp - Reader-writer lock syscalls (implementation)
 *
 * Zen 2 fast path:
 * - 64-byte-aligned sidecar slots eliminate false sharing across the 80 B
 *   public g_sys_rwlocks[] array.
 * - On POSIX/Linux, each rwlock uses a BR-lock (8 cache-line-padded reader
 *   stripes + single writer_flag word with writer-preference bit): concurrent
 *   readers on 4 Zen 2 cores never bounce a shared cache line!
 * - On Windows, keeps SRWLOCK while dropping the redundant Interlocked reader
 *   counter (never read anywhere) and fixing writer_tid/active atomics.
 * - Serializes create/destroy with a table lock + O(1) alloc hint cursor.
 * - Persistent native wait primitives survive slot recycling (TSan-clean).
 */

#include "sys_rwlock.h"
#include "../memory/vm.h"
#include <string.h>

#if defined(_MSC_VER)
#  include <intrin.h>
#  define RWL_ALIGN64 __declspec(align(64))
#  define RWL_ALIGN128 __declspec(align(128))
#  define RWL_LIKELY(x)   (x)
#  define RWL_UNLIKELY(x) (x)
#  define RWL_BSWAP32(x)  _byteswap_ulong((unsigned long)(x))
static __forceinline int32_t rwl_load_acq32(const volatile int32_t* p) { int32_t v = *p; _ReadBarrier(); return v; }
static __forceinline void rwl_store_rel32(volatile int32_t* p, int32_t v) { _WriteBarrier(); *p = v; }
static __forceinline uint64_t rwl_load_acq64(const volatile uint64_t* p) { return (uint64_t)InterlockedCompareExchange64((volatile LONG64*)p, 0, 0); }
static __forceinline void rwl_store_rel64(volatile uint64_t* p, uint64_t v) { _WriteBarrier(); InterlockedExchange64((volatile LONG64*)p, (LONG64)v); }
/* Ownership diagnostics need only an aligned atomic word load/store; avoid a
 * locked InterlockedCompareExchange on every wlock/trywlock/wunlock check. */
static __forceinline uint64_t rwl_load_rlx64(const volatile uint64_t* p) { return (uint64_t)*p; }
static __forceinline void rwl_store_rlx64(volatile uint64_t* p, uint64_t v) { *p = v; }
#  define RWL_LOAD_ACQ32(p)     rwl_load_acq32((const volatile int32_t*)(p))
#  define RWL_STORE_REL32(p, v) rwl_store_rel32((volatile int32_t*)(p), (int32_t)(v))
#  define RWL_LOAD_ACQ64(p)     rwl_load_acq64((const volatile uint64_t*)(p))
#  define RWL_STORE_REL64(p, v) rwl_store_rel64((volatile uint64_t*)(p), (uint64_t)(v))
#  define RWL_LOAD_RLX64(p)     rwl_load_rlx64((const volatile uint64_t*)(p))
#  define RWL_STORE_RLX64(p, v) rwl_store_rlx64((volatile uint64_t*)(p), (uint64_t)(v))
#else
#  define RWL_ALIGN64 __attribute__((aligned(64)))
#  define RWL_ALIGN128 __attribute__((aligned(128)))
#  define RWL_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define RWL_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define RWL_BSWAP32(x)  __builtin_bswap32((uint32_t)(x))
#  define RWL_LOAD_RLX32(p)       __atomic_load_n((p), __ATOMIC_RELAXED)
#  define RWL_STORE_RLX32(p, v)   __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  define RWL_LOAD_ACQ32(p)       __atomic_load_n((p), __ATOMIC_ACQUIRE)
#  define RWL_STORE_REL32(p, v)   __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#  define RWL_LOAD_SC32(p)        __atomic_load_n((p), __ATOMIC_SEQ_CST)
#  define RWL_LOAD_RLX64(p)       __atomic_load_n((p), __ATOMIC_RELAXED)
#  define RWL_STORE_RLX64(p, v)   __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  define RWL_LOAD_ACQ64(p)       __atomic_load_n((p), __ATOMIC_ACQUIRE)
#  define RWL_STORE_REL64(p, v)   __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#  define RWL_CAS_ACQ32(p, e, d)  __atomic_compare_exchange_n((p), (e), (d), 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)
#  define RWL_CAS_SC32(p, e, d)   __atomic_compare_exchange_n((p), (e), (d), 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)
#  define RWL_ADD_SC32(p, v)      __atomic_add_fetch((p), (v), __ATOMIC_SEQ_CST)
#  define RWL_FSUB_SC32(p, v)     __atomic_fetch_sub((p), (v), __ATOMIC_SEQ_CST)
#  define RWL_FOR_REL32(p, v)     __atomic_fetch_or((p), (v), __ATOMIC_RELEASE)
#  define RWL_FAND_REL32(p, v)    __atomic_fetch_and((p), (v), __ATOMIC_RELEASE)
#  define RWL_FAND_AR32(p, v)     __atomic_fetch_and((p), (v), __ATOMIC_ACQ_REL)
#  define RWL_FAND_RLX32(p, v)    __atomic_fetch_and((p), (v), __ATOMIC_RELAXED)
#endif

#if defined(_MSC_VER)
#  define RWL_COLD_NOINLINE __declspec(noinline)
#  define RWL_NOINLINE      __declspec(noinline)
#  define RWL_NOIPA
#else
#  define RWL_COLD_NOINLINE __attribute__((cold, noinline))
#  define RWL_NOINLINE      __attribute__((noinline))
#  if defined(__GNUC__) && !defined(__clang__)
#    define RWL_NOIPA       __attribute__((noipa))
#  else
#    define RWL_NOIPA
#  endif
#endif

/* ---------------------------------------------------------------------------
 * Globals
 * -----------------------------------------------------------------------*/
RWL_ALIGN64 sys_rwlock_info g_sys_rwlocks[SYS_RWLOCK_MAX];
static int s_rwl_alloc_hint = 0;

/* Keep cold helper return values opaque to IPO so clang keeps cold branches
 * as tail jumps instead of emitting call/return frames in hot syscalls. */
static volatile int64_t s_rwl_cold_zero = 0;
static inline int64_t rwl_cold_rc(int64_t rc)
{
    return rc + s_rwl_cold_zero;
}

#ifdef _WIN32
static SRWLOCK s_rwl_table_lock = SRWLOCK_INIT;
static void rwl_table_lock(void)   { AcquireSRWLockExclusive(&s_rwl_table_lock); }
static void rwl_table_unlock(void) { ReleaseSRWLockExclusive(&s_rwl_table_lock); }

/* 128-byte-strided Windows hot slots keep adjacent rwlocks' SRWLOCK/owner
 * words off each other's 64B cache lines and 128B prefetch pairs. */
typedef struct rwl_win_fast_slot {
    uint64_t writer_tid;
    SRWLOCK  srw;
    int32_t  active;
    uint8_t  pad[128 - ((sizeof(uint64_t) + sizeof(SRWLOCK) + sizeof(int32_t)) & 127)];
} rwl_win_fast_slot;
static RWL_ALIGN128 rwl_win_fast_slot s_rwl_win_fast[SYS_RWLOCK_MAX];
#else
static pthread_mutex_t s_rwl_table_lock = PTHREAD_MUTEX_INITIALIZER;
static void rwl_table_lock(void)   { pthread_mutex_lock(&s_rwl_table_lock); }
static void rwl_table_unlock(void) { pthread_mutex_unlock(&s_rwl_table_lock); }

#define RWL_STRIPES      4u
#define RWL_STRIPE_MASK  (RWL_STRIPES - 1u)
#define RWL_WRITER_HELD  1u
#define RWL_WRITER_WAIT  2u
#define RWL_READER_WAIT  4u

/* 128-byte stripe stride matches Zen 2's adjacent-line spatial prefetcher
 * sector (2 x 64B lines) so 4 cores hammering shared readers never trigger
 * cross-core RFO interference. Same 512B/rwlock budget as 8 x 64B. */
typedef struct rwl_stripe {
    int32_t count;
    uint8_t pad[124];
} rwl_stripe;

#define RWL_WAIT_BYTES (sizeof(pthread_mutex_t) + 2 * sizeof(pthread_cond_t) + 3 * sizeof(int32_t))

/* Each slot starts 128B-aligned, has a 128B-multiple layout, and its reader
 * stripes begin on a 128B boundary:
 *   line 0: active + writer_flag + writer_tid (all hot wlock/rlock state on
 *           one cache line, matching Windows' ws->writer_tid/srw/active slot,
 *           so an uncontended writer touches one line instead of two)
 *   line 1: unused gap preserving the cold-region offset
 *   then the wait_lock/cond/counters, then 128B reader stripes, then tail pad
 *   so adjacent slots never share a cache line or a Zen2 spatial prefetch
 *   pair. On common POSIX ABIs the total slot size is 1024B (power-of-two
 *   stride -> shift indexing instead of a multiply in every rwlock syscall). */
typedef struct rwl_fast_slot {
    int32_t  active;
    uint32_t writer_flag;
    uint64_t writer_tid;
    uint8_t  pad_hot[48];
    uint8_t  pad_line[64];
    pthread_mutex_t wait_lock;
    pthread_cond_t  writer_cv;
    pthread_cond_t  reader_cv;
    int32_t  writer_waiters;
    int32_t  reader_waiters;
    int32_t  initialized;
    uint8_t  pad_cold[128 - (RWL_WAIT_BYTES & 127)];
    rwl_stripe stripes[RWL_STRIPES];
    uint8_t  pad_tail[128];
} rwl_fast_slot;

static RWL_ALIGN128 rwl_fast_slot s_rwl_fast[SYS_RWLOCK_MAX];

static inline uint32_t rwl_stripe_idx(uint64_t tid)
{
    return (uint32_t)(tid & RWL_STRIPE_MASK);
}

static inline int rwl_has_readers(const rwl_fast_slot* s)
{
    /* Called after the writer's SEQ_CST CAS (or under wait_lock), so relaxed
     * stripe loads are ordered; a branchless OR keeps the four loads
     * independent instead of a short-circuit branch chain. Striped counts
     * never go negative, so OR is zero iff every stripe is empty. */
    int32_t any = RWL_LOAD_RLX32(&s->stripes[0].count) |
                  RWL_LOAD_RLX32(&s->stripes[1].count) |
                  RWL_LOAD_RLX32(&s->stripes[2].count) |
                  RWL_LOAD_RLX32(&s->stripes[3].count);
    return any > 0;
}

static RWL_COLD_NOINLINE RWL_NOIPA int64_t rwl_notify_writer(rwl_fast_slot* s)
{
    pthread_mutex_lock(&s->wait_lock);
    /* Broadcast (not signal): both a draining writer and queued writers share
     * writer_cv; signaling a queued writer would leave the drainer asleep. */
    if (s->writer_waiters > 0) pthread_cond_broadcast(&s->writer_cv);
    pthread_mutex_unlock(&s->wait_lock);
    return rwl_cold_rc(CELL_OK);
}

static RWL_COLD_NOINLINE RWL_NOIPA int64_t rwl_wake_waiters(rwl_fast_slot* s)
{
    pthread_mutex_lock(&s->wait_lock);
    if (s->writer_waiters > 0)      pthread_cond_signal(&s->writer_cv);
    else if (s->reader_waiters > 0) pthread_cond_broadcast(&s->reader_cv);
    pthread_mutex_unlock(&s->wait_lock);
    return rwl_cold_rc(CELL_OK);
}

static RWL_COLD_NOINLINE RWL_NOIPA int64_t rwl_trywlock_readers_fail(rwl_fast_slot* s)
{
    uint32_t prev = RWL_FAND_REL32(&s->writer_flag, ~RWL_WRITER_HELD);
    if (prev & (RWL_WRITER_WAIT | RWL_READER_WAIT)) (void)rwl_wake_waiters(s);
    return rwl_cold_rc((int64_t)(int32_t)CELL_EBUSY);
}

static RWL_COLD_NOINLINE int64_t rwl_rlock_slow(rwl_fast_slot* s, uint32_t stripe)
{
    for (;;) {
        pthread_mutex_lock(&s->wait_lock);
        s->reader_waiters++;
        /* Set under wait_lock; release is enough to publish the waiting bit. */
        RWL_FOR_REL32(&s->writer_flag, RWL_READER_WAIT);
        while (RWL_LOAD_ACQ32(&s->writer_flag) & (RWL_WRITER_HELD | RWL_WRITER_WAIT)) {
            pthread_cond_wait(&s->reader_cv, &s->wait_lock);
        }
        s->reader_waiters--;
        if (s->reader_waiters == 0) RWL_FAND_RLX32(&s->writer_flag, ~RWL_READER_WAIT);
        pthread_mutex_unlock(&s->wait_lock);

        RWL_ADD_SC32(&s->stripes[stripe].count, 1);
        if (RWL_LIKELY(!(RWL_LOAD_SC32(&s->writer_flag) & (RWL_WRITER_HELD | RWL_WRITER_WAIT)))) {
            return rwl_cold_rc(CELL_OK);
        }
        if (RWL_FSUB_SC32(&s->stripes[stripe].count, 1) == 1 &&
            (RWL_LOAD_SC32(&s->writer_flag) & RWL_WRITER_HELD)) {
            (void)rwl_notify_writer(s);
        }
    }
}

/* Out-of-line rollback for a reader that raced a writer: keeps the common
 * rlock/tryrlock paths free of callee-saved prologues. */
static RWL_COLD_NOINLINE RWL_NOIPA int64_t rwl_rlock_slowpath(rwl_fast_slot* s, uint32_t stripe,
                                                              int undo)
{
    if (undo) {
        if (RWL_FSUB_SC32(&s->stripes[stripe].count, 1) == 1 &&
            (RWL_LOAD_SC32(&s->writer_flag) & RWL_WRITER_HELD)) {
            (void)rwl_notify_writer(s);
        }
    }
    return rwl_rlock_slow(s, stripe);
}

static RWL_COLD_NOINLINE RWL_NOIPA int64_t rwl_tryrlock_rollback(rwl_fast_slot* s, uint32_t stripe)
{
    if (RWL_FSUB_SC32(&s->stripes[stripe].count, 1) == 1 &&
        (RWL_LOAD_SC32(&s->writer_flag) & RWL_WRITER_HELD)) {
        (void)rwl_notify_writer(s);
    }
    return rwl_cold_rc((int64_t)(int32_t)CELL_EBUSY);
}

static RWL_COLD_NOINLINE RWL_NOIPA int64_t rwl_wlock_drain(rwl_fast_slot* s, uint64_t caller_tid)
{
    pthread_mutex_lock(&s->wait_lock);
    s->writer_waiters++;
    while (rwl_has_readers(s)) {
        pthread_cond_wait(&s->writer_cv, &s->wait_lock);
    }
    s->writer_waiters--;
    if (s->writer_waiters == 0) RWL_FAND_RLX32(&s->writer_flag, ~RWL_WRITER_WAIT);
    pthread_mutex_unlock(&s->wait_lock);
    RWL_STORE_RLX64(&s->writer_tid, caller_tid);
    return rwl_cold_rc(CELL_OK);
}

static RWL_COLD_NOINLINE int64_t rwl_wlock_slow(rwl_fast_slot* s, uint64_t caller_tid)
{
    pthread_mutex_lock(&s->wait_lock);
    s->writer_waiters++;
    RWL_FOR_REL32(&s->writer_flag, RWL_WRITER_WAIT);
    for (;;) {
        uint32_t wf = RWL_LOAD_ACQ32(&s->writer_flag);
        if (!(wf & RWL_WRITER_HELD)) {
            uint32_t exp = wf;
            if (RWL_CAS_SC32(&s->writer_flag, &exp, wf | RWL_WRITER_HELD)) {
                break;
            }
            continue;
        }
        pthread_cond_wait(&s->writer_cv, &s->wait_lock);
    }
    while (rwl_has_readers(s)) {
        pthread_cond_wait(&s->writer_cv, &s->wait_lock);
    }
    s->writer_waiters--;
    if (s->writer_waiters == 0) RWL_FAND_RLX32(&s->writer_flag, ~RWL_WRITER_WAIT);
    pthread_mutex_unlock(&s->wait_lock);
    RWL_STORE_RLX64(&s->writer_tid, caller_tid);
    return rwl_cold_rc(CELL_OK);
}

static RWL_COLD_NOINLINE int64_t rwl_wlock_slowpath(rwl_fast_slot* s, uint64_t caller_tid)
{
    if (RWL_UNLIKELY(RWL_LOAD_RLX64(&s->writer_tid) == caller_tid))
        return (int64_t)(int32_t)CELL_EDEADLK;
    return rwl_wlock_slow(s, caller_tid);
}

/* One-time pthread primitive setup kept out of sys_rwlock_create so the common
 * slot-recycle path has no inline init calls or spills around the cold block. */
static RWL_COLD_NOINLINE void rwl_init_slot_primitives(rwl_fast_slot* s)
{
    pthread_mutex_init(&s->wait_lock, NULL);
    pthread_cond_init(&s->writer_cv, NULL);
    pthread_cond_init(&s->reader_cv, NULL);
    s->initialized = 1;
}
#endif

static inline uint32_t read_be32_raw(const uint8_t* p)
{
    uint32_t val;
    memcpy(&val, p, sizeof(val));
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    val = RWL_BSWAP32(val);
#endif
    return val;
}

static inline void write_be32(uint32_t addr, uint32_t val)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    val = RWL_BSWAP32(val);
#endif
    memcpy(vm_to_host(addr), &val, sizeof(val));
}

/* ---------------------------------------------------------------------------
 * sys_rwlock_create
 *
 * r3 = pointer to receive rwlock ID (u32*)
 * r4 = pointer to attribute struct
 * -----------------------------------------------------------------------*/
int64_t sys_rwlock_create(ppu_context* ctx)
{
    uint32_t id_out_addr = LV2_ARG_PTR(ctx, 0);
    uint32_t attr_addr   = LV2_ARG_PTR(ctx, 1);

    /* Guest attribute reads happen outside the global table lock. */
    uint32_t proto = 0;
    char name[8] = {0};
    if (attr_addr != 0) {
        const uint8_t* attr_raw = (const uint8_t*)vm_to_host(attr_addr);
        proto = read_be32_raw(attr_raw);
        memcpy(name, attr_raw + 8, 8);
    }

    rwl_table_lock();

    int slot = -1;
    int start = s_rwl_alloc_hint;
    if (start < 0 || start >= SYS_RWLOCK_MAX) start = 0;
    /* SYS_RWLOCK_MAX is a power of two (256): mask the wrapped scan index
     * instead of a compare/conditional subtract per slot. */
    for (int k = 0; k < SYS_RWLOCK_MAX; k++) {
        int i = (start + k) & (SYS_RWLOCK_MAX - 1);
#ifdef _WIN32
        if (!RWL_LOAD_ACQ32(&s_rwl_win_fast[i].active)) { slot = i; break; }
#else
        if (!RWL_LOAD_RLX32(&s_rwl_fast[i].active)) { slot = i; break; }
#endif
    }
    if (slot < 0) {
        rwl_table_unlock();
        return (int64_t)(int32_t)CELL_EAGAIN;
    }
    s_rwl_alloc_hint = (slot + 1) & (SYS_RWLOCK_MAX - 1);

    sys_rwlock_info* r = &g_sys_rwlocks[slot];
    r->protocol = proto;
    memcpy(r->name, name, 8);

#ifdef _WIN32
    rwl_win_fast_slot* ws = &s_rwl_win_fast[slot];
    InitializeSRWLock(&ws->srw);
    RWL_STORE_REL64(&ws->writer_tid, 0);
    RWL_STORE_REL32(&ws->active, 1);
    InitializeSRWLock(&r->srw);
    r->readers = 0;
    r->writer  = 0;
    RWL_STORE_REL64(&r->writer_tid, 0);
    RWL_STORE_REL32(&r->active, 1);
#else
    rwl_fast_slot* s = &s_rwl_fast[slot];
    if (RWL_UNLIKELY(!s->initialized))
        rwl_init_slot_primitives(s);
    RWL_STORE_RLX32(&s->writer_flag, 0);
    RWL_STORE_RLX64(&s->writer_tid, 0);
    s->writer_waiters = 0;
    s->reader_waiters = 0;
    /* Fixed 4 stripes: unroll so GCC emits four direct stores instead of a
     * counted loop with a stride-128 induction variable on every create. */
    RWL_STORE_RLX32(&s->stripes[0].count, 0);
    RWL_STORE_RLX32(&s->stripes[1].count, 0);
    RWL_STORE_RLX32(&s->stripes[2].count, 0);
    RWL_STORE_RLX32(&s->stripes[3].count, 0);
    RWL_STORE_REL32(&s->active, 1);
    RWL_STORE_REL64(&r->writer_tid, 0);
    RWL_STORE_REL32(&r->active, 1);
#endif

    uint32_t rwlock_id = (uint32_t)(slot + 1);
    rwl_table_unlock();

    if (id_out_addr != 0) {
        write_be32(id_out_addr, rwlock_id);
    }

    return CELL_OK;
}

int64_t sys_rwlock_destroy(ppu_context* ctx)
{
    uint32_t rwlock_id = LV2_ARG_U32(ctx, 0);

    if (RWL_UNLIKELY(rwlock_id == 0 || rwlock_id > SYS_RWLOCK_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

    int slot = (int)(rwlock_id - 1);
    rwl_table_lock();

    sys_rwlock_info* r = &g_sys_rwlocks[slot];
#ifdef _WIN32
    rwl_win_fast_slot* ws = &s_rwl_win_fast[slot];
    if (RWL_UNLIKELY(!RWL_LOAD_ACQ32(&ws->active))) {
        rwl_table_unlock();
        return (int64_t)(int32_t)CELL_ESRCH;
    }
    RWL_STORE_REL32(&ws->active, 0);
    RWL_STORE_REL32(&r->active, 0);
#else
    rwl_fast_slot* s = &s_rwl_fast[slot];
    if (RWL_UNLIKELY(!RWL_LOAD_RLX32(&s->active))) {
        rwl_table_unlock();
        return (int64_t)(int32_t)CELL_ESRCH;
    }
    /* Native wait primitives survive slot recycling. */
    RWL_STORE_REL32(&s->active, 0);
    RWL_STORE_REL32(&r->active, 0);
#endif
    if (slot < s_rwl_alloc_hint) s_rwl_alloc_hint = slot;

    rwl_table_unlock();
    return CELL_OK;
}

int64_t sys_rwlock_rlock(ppu_context* ctx)
{
    uint32_t rwlock_id = LV2_ARG_U32(ctx, 0);

    if (RWL_UNLIKELY(rwlock_id == 0 || rwlock_id > SYS_RWLOCK_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

#ifdef _WIN32
    rwl_win_fast_slot* s = &s_rwl_win_fast[rwlock_id - 1];
    if (RWL_UNLIKELY(!RWL_LOAD_ACQ32(&s->active)))
        return (int64_t)(int32_t)CELL_ESRCH;
    AcquireSRWLockShared(&s->srw);
    return CELL_OK;
#else
    rwl_fast_slot* s = &s_rwl_fast[rwlock_id - 1];
    if (RWL_UNLIKELY(!RWL_LOAD_ACQ32(&s->active)))
        return (int64_t)(int32_t)CELL_ESRCH;
    uint32_t stripe = rwl_stripe_idx(ctx->thread_id);
    /* Only HELD/WRITER_WAIT block readers; a stale READER_WAIT bit left
     * while other readers are waking must not push us through the slowpath. */
    if (RWL_UNLIKELY(RWL_LOAD_RLX32(&s->writer_flag) &
                     (RWL_WRITER_HELD | RWL_WRITER_WAIT)))
        return rwl_rlock_slowpath(s, stripe, 0);
    RWL_ADD_SC32(&s->stripes[stripe].count, 1);
    if (RWL_UNLIKELY(RWL_LOAD_SC32(&s->writer_flag) & RWL_WRITER_HELD))
        return rwl_rlock_slowpath(s, stripe, 1);
    return CELL_OK;
#endif
}

int64_t sys_rwlock_tryrlock(ppu_context* ctx)
{
    uint32_t rwlock_id = LV2_ARG_U32(ctx, 0);

    if (RWL_UNLIKELY(rwlock_id == 0 || rwlock_id > SYS_RWLOCK_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

#ifdef _WIN32
    rwl_win_fast_slot* s = &s_rwl_win_fast[rwlock_id - 1];
    if (RWL_UNLIKELY(!RWL_LOAD_ACQ32(&s->active)))
        return (int64_t)(int32_t)CELL_ESRCH;
    if (!TryAcquireSRWLockShared(&s->srw))
        return (int64_t)(int32_t)CELL_EBUSY;
    return CELL_OK;
#else
    rwl_fast_slot* s = &s_rwl_fast[rwlock_id - 1];
    if (RWL_UNLIKELY(!RWL_LOAD_ACQ32(&s->active)))
        return (int64_t)(int32_t)CELL_ESRCH;
    uint32_t stripe = rwl_stripe_idx(ctx->thread_id);
    if (RWL_UNLIKELY(RWL_LOAD_RLX32(&s->writer_flag) & RWL_WRITER_HELD))
        return (int64_t)(int32_t)CELL_EBUSY;
    RWL_ADD_SC32(&s->stripes[stripe].count, 1);
    if (RWL_UNLIKELY(RWL_LOAD_SC32(&s->writer_flag) & RWL_WRITER_HELD))
        return rwl_tryrlock_rollback(s, stripe);
    return CELL_OK;
#endif
}

int64_t sys_rwlock_runlock(ppu_context* ctx)
{
    uint32_t rwlock_id = LV2_ARG_U32(ctx, 0);

    if (RWL_UNLIKELY(rwlock_id == 0 || rwlock_id > SYS_RWLOCK_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

#ifdef _WIN32
    rwl_win_fast_slot* s = &s_rwl_win_fast[rwlock_id - 1];
    if (RWL_UNLIKELY(!RWL_LOAD_ACQ32(&s->active)))
        return (int64_t)(int32_t)CELL_ESRCH;
    ReleaseSRWLockShared(&s->srw);
    return CELL_OK;
#else
    rwl_fast_slot* s = &s_rwl_fast[rwlock_id - 1];
    if (RWL_UNLIKELY(!RWL_LOAD_ACQ32(&s->active)))
        return (int64_t)(int32_t)CELL_ESRCH;
    uint32_t stripe = rwl_stripe_idx(ctx->thread_id);
    int32_t prev = RWL_FSUB_SC32(&s->stripes[stripe].count, 1);
    if (RWL_UNLIKELY(prev == 1 && (RWL_LOAD_SC32(&s->writer_flag) & RWL_WRITER_HELD))) {
        return rwl_notify_writer(s);
    }
    return CELL_OK;
#endif
}

int64_t sys_rwlock_wlock(ppu_context* ctx)
{
    uint32_t rwlock_id = LV2_ARG_U32(ctx, 0);

    if (RWL_UNLIKELY(rwlock_id == 0 || rwlock_id > SYS_RWLOCK_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

#ifdef _WIN32
    rwl_win_fast_slot* s = &s_rwl_win_fast[rwlock_id - 1];
    if (RWL_UNLIKELY(!RWL_LOAD_ACQ32(&s->active)))
        return (int64_t)(int32_t)CELL_ESRCH;
    if (RWL_LOAD_RLX64(&s->writer_tid) == ctx->thread_id)
        return (int64_t)(int32_t)CELL_EDEADLK;
    AcquireSRWLockExclusive(&s->srw);
    RWL_STORE_RLX64(&s->writer_tid, ctx->thread_id);
    return CELL_OK;
#else
    rwl_fast_slot* s = &s_rwl_fast[rwlock_id - 1];
    if (RWL_UNLIKELY(!RWL_LOAD_ACQ32(&s->active)))
        return (int64_t)(int32_t)CELL_ESRCH;
    uint64_t caller_tid = ctx->thread_id;
    /* Uncontended fast path: skip the owner load unless the CAS fails. A
     * successful CAS proves ownership was free, so the caller cannot already
     * be the writer; the failure path checks EDEADLK before blocking. */
    uint32_t exp = 0;
    if (RWL_LIKELY(RWL_CAS_SC32(&s->writer_flag, &exp, RWL_WRITER_HELD))) {
        if (RWL_UNLIKELY(rwl_has_readers(s))) {
            return rwl_wlock_drain(s, caller_tid);
        }
        RWL_STORE_RLX64(&s->writer_tid, caller_tid);
        return CELL_OK;
    }
    return rwl_wlock_slowpath(s, caller_tid);
#endif
}

int64_t sys_rwlock_trywlock(ppu_context* ctx)
{
    uint32_t rwlock_id = LV2_ARG_U32(ctx, 0);

    if (RWL_UNLIKELY(rwlock_id == 0 || rwlock_id > SYS_RWLOCK_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

#ifdef _WIN32
    rwl_win_fast_slot* s = &s_rwl_win_fast[rwlock_id - 1];
    if (RWL_UNLIKELY(!RWL_LOAD_ACQ32(&s->active)))
        return (int64_t)(int32_t)CELL_ESRCH;
    if (RWL_LOAD_RLX64(&s->writer_tid) == ctx->thread_id)
        return (int64_t)(int32_t)CELL_EDEADLK;
    if (!TryAcquireSRWLockExclusive(&s->srw))
        return (int64_t)(int32_t)CELL_EBUSY;
    RWL_STORE_RLX64(&s->writer_tid, ctx->thread_id);
    return CELL_OK;
#else
    rwl_fast_slot* s = &s_rwl_fast[rwlock_id - 1];
    if (RWL_UNLIKELY(!RWL_LOAD_ACQ32(&s->active)))
        return (int64_t)(int32_t)CELL_ESRCH;
    uint64_t caller_tid = ctx->thread_id;
    uint32_t exp = 0;
    if (RWL_UNLIKELY(!RWL_CAS_SC32(&s->writer_flag, &exp, RWL_WRITER_HELD))) {
        if (RWL_UNLIKELY(RWL_LOAD_RLX64(&s->writer_tid) == caller_tid))
            return (int64_t)(int32_t)CELL_EDEADLK;
        return (int64_t)(int32_t)CELL_EBUSY;
    }
    if (RWL_UNLIKELY(rwl_has_readers(s)))
        return rwl_trywlock_readers_fail(s);
    RWL_STORE_RLX64(&s->writer_tid, caller_tid);
    return CELL_OK;
#endif
}

int64_t sys_rwlock_wunlock(ppu_context* ctx)
{
    uint32_t rwlock_id = LV2_ARG_U32(ctx, 0);

    if (RWL_UNLIKELY(rwlock_id == 0 || rwlock_id > SYS_RWLOCK_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

#ifdef _WIN32
    rwl_win_fast_slot* s = &s_rwl_win_fast[rwlock_id - 1];
    if (RWL_UNLIKELY(!RWL_LOAD_ACQ32(&s->active)))
        return (int64_t)(int32_t)CELL_ESRCH;
    if (RWL_LOAD_RLX64(&s->writer_tid) != ctx->thread_id)
        return (int64_t)(int32_t)CELL_EPERM;
    RWL_STORE_RLX64(&s->writer_tid, 0);
    ReleaseSRWLockExclusive(&s->srw);
    return CELL_OK;
#else
    rwl_fast_slot* s = &s_rwl_fast[rwlock_id - 1];
    if (RWL_UNLIKELY(!RWL_LOAD_ACQ32(&s->active)))
        return (int64_t)(int32_t)CELL_ESRCH;
    if (RWL_UNLIKELY(RWL_LOAD_RLX64(&s->writer_tid) != ctx->thread_id))
        return (int64_t)(int32_t)CELL_EPERM;
    RWL_STORE_RLX64(&s->writer_tid, 0);
    /* Clear HELD without consuming the old word (x86 lock-and instead of a
     * CAS retry loop); the acquire RMW orders the waiter-bit load below. */
    (void)RWL_FAND_AR32(&s->writer_flag, ~RWL_WRITER_HELD);
    if (RWL_UNLIKELY(RWL_LOAD_RLX32(&s->writer_flag) & (RWL_WRITER_WAIT | RWL_READER_WAIT))) {
        return rwl_wake_waiters(s);
    }
    return CELL_OK;
#endif
}

/* ---------------------------------------------------------------------------
 * Registration
 * -----------------------------------------------------------------------*/
void sys_rwlock_init(lv2_syscall_table* tbl)
{
    s_rwl_alloc_hint = 0;

    lv2_syscall_register(tbl, SYS_RWLOCK_CREATE,   sys_rwlock_create);
    lv2_syscall_register(tbl, SYS_RWLOCK_DESTROY,  sys_rwlock_destroy);
    lv2_syscall_register(tbl, SYS_RWLOCK_RLOCK,    sys_rwlock_rlock);
    lv2_syscall_register(tbl, SYS_RWLOCK_TRYRLOCK, sys_rwlock_tryrlock);
    lv2_syscall_register(tbl, SYS_RWLOCK_RUNLOCK,  sys_rwlock_runlock);
    lv2_syscall_register(tbl, SYS_RWLOCK_WLOCK,    sys_rwlock_wlock);
    lv2_syscall_register(tbl, SYS_RWLOCK_TRYWLOCK, sys_rwlock_trywlock);
    lv2_syscall_register(tbl, SYS_RWLOCK_WUNLOCK,  sys_rwlock_wunlock);
}
