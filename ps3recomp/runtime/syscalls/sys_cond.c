/* ps3recomp - Kernel condition variables.
 *
 * The kernel commits a waiter before releasing its guest mutex. A host CV
 * alone does not retain a signal delivered between syscall entry and parking.
 * Keep explicit wait records under a separate lock; signals never need the
 * guest mutex, and a later waiter cannot steal an earlier waiter's wakeup.
 *
 * Zen 2 / ARM64 fast paths:
 * - 128-byte-aligned sidecar slots with a 512-byte power-of-two stride hold
 *   active/mutex_id/waiters/initialized/tail so adjacent condvars never
 *   false-share 64 B or 128 B cache lines and slot indexing is a single shift.
 * - sys_cond_signal / signal_all / signal_to skip the global table lock,
 *   per-cond signal_lock, and condvar broadcast syscall completely when
 *   waiters == 1 (encoded live count + 1; 0 = inactive) and dispatcher is leaf.
 * - acquire_cond bypasses the global s_table_lock once a slot's persistent
 *   native lock+condvar are initialized.
 * - All diagnostic getenv() calls are folded into once-initialized atomics.
 * - O(1) FIFO waiter enqueue via cached tail pointer; O(1) amortized slot
 *   allocation cursor; CLOCK_MONOTONIC timed waits on Linux.
 */
#include "sys_cond.h"
#include "../memory/vm.h"
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

#if defined(_MSC_VER)
#  include <intrin.h>
#  define COND_ALIGN128 __declspec(align(128))
#  define COND_LIKELY(x)   (x)
#  define COND_UNLIKELY(x) (x)
static __forceinline int32_t cond_load_rlx32(const volatile int32_t* p) { return *p; }
static __forceinline void cond_store_rlx32(volatile int32_t* p, int32_t v) { *p = v; }
static __forceinline int32_t cond_load_acq32(const volatile int32_t* p) { int32_t v = *p; _ReadBarrier(); return v; }
static __forceinline void cond_store_rel32(volatile int32_t* p, int32_t v) { _WriteBarrier(); *p = v; }
/* x64 seq_cst loads are plain loads plus compiler barriers; a locked cmpxchg
 * here would bounce the cond line on every zero-waiter signal (Wine/Win32). */
static __forceinline int32_t cond_load_sc32(const volatile int32_t* p) {
    int32_t v = *p;
    _ReadBarrier();
    _WriteBarrier();
    return v;
}
static __forceinline int32_t cond_add_sc32(volatile int32_t* p, int32_t v) { return (int32_t)InterlockedExchangeAdd((volatile LONG*)p, (LONG)v) + v; }
#  define COND_LOAD_RLX32(p)     cond_load_rlx32((const volatile int32_t*)(p))
#  define COND_STORE_RLX32(p, v) cond_store_rlx32((volatile int32_t*)(p), (int32_t)(v))
#  define COND_LOAD_ACQ32(p)     cond_load_acq32((const volatile int32_t*)(p))
#  define COND_STORE_REL32(p, v) cond_store_rel32((volatile int32_t*)(p), (int32_t)(v))
#  define COND_LOAD_SC32(p)      cond_load_sc32((const volatile int32_t*)(p))
#  define COND_ADD_SC32(p, v)    cond_add_sc32((volatile int32_t*)(p), (int32_t)(v))
#  define COND_ADD_RLX32(p, v)   cond_add_sc32((volatile int32_t*)(p), (int32_t)(v))
#else
#  define COND_ALIGN128 __attribute__((aligned(128)))
#  define COND_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define COND_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define COND_LOAD_RLX32(p)     __atomic_load_n((p), __ATOMIC_RELAXED)
#  define COND_STORE_RLX32(p, v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  define COND_LOAD_ACQ32(p)     __atomic_load_n((p), __ATOMIC_ACQUIRE)
#  define COND_STORE_REL32(p, v) __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#  define COND_LOAD_SC32(p)      __atomic_load_n((p), __ATOMIC_SEQ_CST)
#  define COND_ADD_SC32(p, v)    __atomic_add_fetch((p), (v), __ATOMIC_SEQ_CST)
#  define COND_ADD_RLX32(p, v)   __atomic_add_fetch((p), (v), __ATOMIC_RELAXED)
#endif

#if defined(_MSC_VER)
#  define COND_NOINLINE __declspec(noinline)
#  define COND_COLD     __declspec(noinline)
#  define COND_NOIPA
#else
#  define COND_NOINLINE __attribute__((noinline))
#  define COND_COLD     __attribute__((noinline, cold))
#  if defined(__GNUC__) && !defined(__clang__)
#    define COND_NOIPA  __attribute__((noipa))
#  else
#    define COND_NOIPA
#  endif
#endif

/* Keep cold helper returns opaque to IPO so tail-called cold paths stay
 * tail jumps instead of forcing stack frames into the hot syscall entry. */
static volatile int64_t s_cond_cold_zero = 0;
static inline int64_t cond_cold_rc(int64_t rc)
{
    return rc + s_cond_cold_zero;
}

/* Keep `next` as the first field (sys_ppu_thread.c diagnostic walker casts
 * nodes to `struct sys_cond_waiter**`). */
struct sys_cond_waiter {
    struct sys_cond_waiter* next;
    struct sys_cond_waiter* prev;
    int signalled;
};

COND_ALIGN128 sys_cond_info g_sys_conds[SYS_COND_MAX];
uint32_t g_cond_id_addr[SYS_COND_MAX + 1];

/* 128-byte-aligned sidecar per condition variable: line 0 holds all hot
 * metadata/counters (separate from the 120B public sys_cond_info layout whose
 * native primitives false-share across slots), the persistent native signal
 * mutex and condvar each occupy their own 128B line, and a trailing 128B pad
 * keeps the slot stride at a power-of-two 512B for shift indexing. */
#ifdef _WIN32
typedef union cond_native_line {
    CRITICAL_SECTION   lock;
    CONDITION_VARIABLE cv;
    uint8_t            pad[128];
} cond_native_line;
#else
typedef union cond_native_line {
    pthread_mutex_t    lock;
    pthread_cond_t     cv;
    uint8_t            pad[128];
} cond_native_line;
#endif

typedef struct cond_fast_slot {
    int32_t                 active;
    uint32_t                mutex_id;
    int32_t                 waiters;      /* live waiter count + 1; 0 = inactive/destroyed */
    int32_t                 initialized;
    struct sys_cond_waiter* tail;         /* protected by the sidecar signal lock */
    uint8_t                 pad0[128 - 16 - sizeof(void*)];
    cond_native_line        lock_line;
    cond_native_line        cv_line;
    uint8_t                 pad1[128];
} cond_fast_slot;

static COND_ALIGN128 cond_fast_slot s_cond_fast[SYS_COND_MAX];
static int s_cond_alloc_hint = 0;

static inline void cond_enqueue_waiter(sys_cond_info* c, cond_fast_slot* fs,
                                       struct sys_cond_waiter* w)
{
    w->next = NULL;
    w->signalled = 0;
    if (c->waiters) {
        w->prev = fs->tail;
        fs->tail->next = w;
    } else {
        w->prev = NULL;
        c->waiters = w;
    }
    fs->tail = w;
}

static inline void cond_unlink_waiter(sys_cond_info* c, cond_fast_slot* fs,
                                      struct sys_cond_waiter* w)
{
    if (w->prev) w->prev->next = w->next;
    else         c->waiters = w->next;
    if (w->next) w->next->prev = w->prev;
    else         fs->tail = w->prev;
    /* Waiter nodes are stack-local and unreachable once unlinked. */
}

/* Fast mutex hooks from sys_mutex.c */
extern int  sys_mutex_fast_is_active(uint32_t mutex_id);
extern int  sys_mutex_fast_cond_prepare(uint32_t mutex_id, uint64_t caller_tid, int* out_depth);
extern void sys_mutex_fast_cond_reacquire(uint32_t mutex_id, uint64_t caller_tid, int depth);

/* Once-initialized diagnostic env var cache. s_cond_wait_fast is 1 once
 * init ran and no per-wait diagnostic/shim is armed, so sys_cond_wait's leaf
 * dispatcher needs a single acquire load. */
static int      s_cond_env_init = 0;
static int      s_cond_wait_fast = 0;
static int      s_cond_synclog = 0;
static uint32_t s_cond_peek_ea = 0;
static uint64_t s_cond_spurious_us = 0;

static COND_COLD void cond_init_env_impl(void)
{
    s_cond_synclog = (getenv("PS3_SYNCLOG") || getenv("YDKJ_SYNCLOG")) ? 1 : 0;
    const char* peek = getenv("PS3_COND_PEEK");
    s_cond_peek_ea = peek ? (uint32_t)strtoul(peek, NULL, 16) : 0;
#ifdef _WIN32
    const char* spurious = getenv("PS3_COND_SPURIOUS_MS");
    long probe_ms = spurious ? atol(spurious) : 0;
    s_cond_spurious_us = (probe_ms > 0) ? ((uint64_t)probe_ms * 1000ULL) : 0;
#else
    s_cond_spurious_us = 0;
#endif
#ifdef _WIN32
    int wait_fast = (s_cond_peek_ea == 0 && s_cond_spurious_us == 0);
#else
    int wait_fast = (s_cond_peek_ea == 0);
#endif
    COND_STORE_REL32(&s_cond_wait_fast, wait_fast);
    COND_STORE_REL32(&s_cond_env_init, 1);
}

/* Cold wait diagnostics kept out of sys_cond_wait's hot path. */
static COND_COLD void cond_peek_log(uint32_t cond_id)
{
    const uint8_t* p = vm_to_host(s_cond_peek_ea);
    uint32_t value = ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
                     ((uint32_t)p[2] << 8) | p[3];
    fprintf(stderr, "[PEEK] [0x%08X]=%u (0x%08X) at cond_wait(cond=%u)\n",
            s_cond_peek_ea, value, value, cond_id);
}

static COND_COLD void cond_create_synclog(uint32_t id, uint64_t name64,
                                               uint32_t mid, uint32_t out,
                                               uint32_t lr)
{
    char name[9];
    memcpy(name, &name64, 8);
    name[8] = 0;
    fprintf(stderr, "[SYNC] cond_create id=%u name='%s' mutex=%u id_at=0x%08X lr=0x%08X\n",
            id, name, mid, out, lr);
}

#ifdef _WIN32
static INIT_ONCE s_cond_env_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK cond_env_once_cb(PINIT_ONCE o, PVOID p, PVOID* c)
{
    (void)o; (void)p; (void)c;
    cond_init_env_impl();
    return TRUE;
}
static inline void cond_ensure_env(void)
{
    if (COND_UNLIKELY(!COND_LOAD_ACQ32(&s_cond_env_init)))
        InitOnceExecuteOnce(&s_cond_env_once, cond_env_once_cb, NULL, NULL);
}
static SRWLOCK s_table_lock = SRWLOCK_INIT;
static void table_lock(void) { AcquireSRWLockExclusive(&s_table_lock); }
static void table_unlock(void) { ReleaseSRWLockExclusive(&s_table_lock); }
static void cond_lock(cond_fast_slot* fs) { EnterCriticalSection(&fs->lock_line.lock); }
static void cond_unlock(cond_fast_slot* fs) { LeaveCriticalSection(&fs->lock_line.lock); }
static void cond_wake(cond_fast_slot* fs) { WakeAllConditionVariable(&fs->cv_line.cv); }
static void cond_wake_one(cond_fast_slot* fs) { WakeConditionVariable(&fs->cv_line.cv); }
#else
static pthread_once_t s_cond_env_once = PTHREAD_ONCE_INIT;
static inline void cond_ensure_env(void)
{
    if (COND_UNLIKELY(!COND_LOAD_ACQ32(&s_cond_env_init)))
        pthread_once(&s_cond_env_once, cond_init_env_impl);
}
static pthread_mutex_t s_table_lock = PTHREAD_MUTEX_INITIALIZER;
static void table_lock(void) { pthread_mutex_lock(&s_table_lock); }
static void table_unlock(void) { pthread_mutex_unlock(&s_table_lock); }
static void cond_lock(cond_fast_slot* fs) { pthread_mutex_lock(&fs->lock_line.lock); }
static void cond_unlock(cond_fast_slot* fs) { pthread_mutex_unlock(&fs->lock_line.lock); }
static void cond_wake(cond_fast_slot* fs) { pthread_cond_broadcast(&fs->cv_line.cv); }
static void cond_wake_one(cond_fast_slot* fs) { pthread_cond_signal(&fs->cv_line.cv); }
#endif

static COND_COLD int cond_init_native(cond_fast_slot* fs)
{
#ifdef _WIN32
    InitializeCriticalSection(&fs->lock_line.lock);
    InitializeConditionVariable(&fs->cv_line.cv);
    return 0;
#else
    int rc = pthread_mutex_init(&fs->lock_line.lock, NULL);
    if (rc) return rc;
#if !defined(__APPLE__) && defined(CLOCK_MONOTONIC)
    pthread_condattr_t cattr;
    pthread_condattr_init(&cattr);
    pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
    rc = pthread_cond_init(&fs->cv_line.cv, &cattr);
    pthread_condattr_destroy(&cattr);
#else
    rc = pthread_cond_init(&fs->cv_line.cv, NULL);
#endif
    if (rc) pthread_mutex_destroy(&fs->lock_line.lock);
    return rc;
#endif
}

/* Native locks survive slot recycling, so once initialized we can lock the
 * per-cond signal_lock directly without touching the global s_table_lock. */
static sys_cond_info* acquire_cond(uint32_t id, cond_fast_slot** out_fs)
{
    if (COND_UNLIKELY(!id || id > SYS_COND_MAX)) return NULL;
    cond_fast_slot* fs = &s_cond_fast[id - 1];
    /* active is published release only after the persistent native primitives
     * and fields are initialized, so an acquire load of active alone suffices
     * on the hot path. */
    if (COND_UNLIKELY(!COND_LOAD_ACQ32(&fs->active)))
        return NULL;
    sys_cond_info* c = &g_sys_conds[id - 1];
    cond_lock(fs);
    if (COND_UNLIKELY(!COND_LOAD_RLX32(&fs->active))) {
        cond_unlock(fs);
        return NULL;
    }
    if (out_fs) *out_fs = fs;
    return c;
}

int64_t sys_cond_create(ppu_context* ctx)
{
    uint32_t out = LV2_ARG_PTR(ctx, 0);
    uint32_t mid = LV2_ARG_U32(ctx, 1);
    uint32_t attr = LV2_ARG_PTR(ctx, 2);
    uint64_t name64 = 0;
    if (attr) memcpy(&name64, (const uint8_t*)vm_to_host(attr) + 8, 8);
    if (!sys_mutex_fast_is_active(mid))
        return (int32_t)CELL_ESRCH;
    cond_ensure_env();
    table_lock();
    int start = s_cond_alloc_hint;
    if (start < 0 || start >= SYS_COND_MAX) start = 0;
    for (int k = 0; k < SYS_COND_MAX; ++k) {
        unsigned i = (unsigned)(start + k);
        if (i >= SYS_COND_MAX) i -= SYS_COND_MAX;
        cond_fast_slot* fs = &s_cond_fast[i];
        if (COND_LOAD_RLX32(&fs->active)) continue;
        sys_cond_info* c = &g_sys_conds[i];
        if (!COND_LOAD_RLX32(&fs->initialized)) {
#ifdef _WIN32
            InitializeCriticalSection(&c->signal_lock);
            InitializeConditionVariable(&c->cv);
#else
            int rc = pthread_mutex_init(&c->signal_lock, NULL);
            if (rc) { table_unlock(); return (int32_t)CELL_EAGAIN; }
#if !defined(__APPLE__) && defined(CLOCK_MONOTONIC)
            pthread_condattr_t cattr;
            pthread_condattr_init(&cattr);
            pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
            rc = pthread_cond_init(&c->cv, &cattr);
            pthread_condattr_destroy(&cattr);
#else
            rc = pthread_cond_init(&c->cv, NULL);
#endif
            if (rc) {
                pthread_mutex_destroy(&c->signal_lock);
                table_unlock(); return (int32_t)CELL_EAGAIN;
            }
#endif
            if (cond_init_native(fs)) {
#ifndef _WIN32
                pthread_cond_destroy(&c->cv);
                pthread_mutex_destroy(&c->signal_lock);
#endif
                table_unlock(); return (int32_t)CELL_EAGAIN;
            }
            c->initialized = 1;
            COND_STORE_REL32(&fs->initialized, 1);
        }
        cond_lock(fs);
        c->mutex_id = mid;
        c->waiters = NULL;
        fs->mutex_id = mid;
        fs->tail = NULL;
        COND_STORE_REL32(&fs->waiters, 1);
        memcpy(c->name, &name64, 8);
        c->active = 1;
        COND_STORE_REL32(&fs->active, 1);
        cond_unlock(fs);

        uint32_t id = (uint32_t)(i + 1);
        g_cond_id_addr[id] = out;
        s_cond_alloc_hint = ((int)i + 1 < SYS_COND_MAX) ? ((int)i + 1) : 0;
        table_unlock();
        if (out) {
            uint8_t* p = vm_to_host(out);
            p[0] = (uint8_t)(id >> 24); p[1] = (uint8_t)(id >> 16);
            p[2] = (uint8_t)(id >> 8); p[3] = (uint8_t)id;
        }
        if (COND_UNLIKELY(s_cond_synclog))
            cond_create_synclog(id, name64, mid, out, (uint32_t)ctx->lr);
        return CELL_OK;
    }
    table_unlock();
    return (int32_t)CELL_EAGAIN;
}

int64_t sys_cond_destroy(ppu_context* ctx)
{
    uint32_t id = LV2_ARG_U32(ctx, 0);
    if (COND_UNLIKELY(!id || id > SYS_COND_MAX)) return (int32_t)CELL_ESRCH;
    int slot = (int)(id - 1);
    cond_fast_slot* fs = &s_cond_fast[slot];
    table_lock();
    if (COND_UNLIKELY(!COND_LOAD_RLX32(&fs->active))) { table_unlock(); return (int32_t)CELL_ESRCH; }
    sys_cond_info* c = &g_sys_conds[slot];
    cond_lock(fs);
    int32_t result = CELL_OK;
    if (c->waiters) result = (int32_t)CELL_EBUSY;
    else {
        COND_STORE_REL32(&fs->active, 0);
        COND_STORE_REL32(&fs->waiters, 0);
        c->active = 0;
        g_cond_id_addr[id] = 0;
        if (slot < s_cond_alloc_hint) s_cond_alloc_hint = slot;
    }
    cond_unlock(fs);
    table_unlock();
    return result;
}

static COND_NOINLINE COND_NOIPA int64_t cond_wait_impl(ppu_context* ctx,
                                                        uint32_t cond_id,
                                                        uint64_t timeout);

/* One-time env setup and opt-in wait diagnostics kept out of the steady-state
 * wait entry; invoked only on the first wait or when PS3_COND_PEEK is set. */
static COND_COLD COND_NOIPA int64_t cond_wait_prelude(ppu_context* ctx)
{
    uint32_t cond_id = LV2_ARG_U32(ctx, 0);
    uint64_t timeout = LV2_ARG_U64(ctx, 1);
    cond_ensure_env();
    if (COND_UNLIKELY(s_cond_peek_ea != 0))
        cond_peek_log(cond_id);
#ifdef _WIN32
    if (COND_UNLIKELY(s_cond_spurious_us > 0 && !timeout)) timeout = s_cond_spurious_us;
#endif
    return cond_wait_impl(ctx, cond_id, timeout);
}

int64_t sys_cond_wait(ppu_context* ctx)
{
    if (COND_UNLIKELY(COND_LOAD_ACQ32(&s_cond_wait_fast) == 0))
        return cond_wait_prelude(ctx);
    return cond_wait_impl(ctx, LV2_ARG_U32(ctx, 0), LV2_ARG_U64(ctx, 1));
}

static COND_NOINLINE COND_NOIPA int64_t cond_wait_impl(ppu_context* ctx,
                                                        uint32_t cond_id,
                                                        uint64_t timeout)
{
    if (timeout > ((1ull << 48) - 1)) timeout = (1ull << 48) - 1;

    cond_fast_slot* fs = NULL;
    sys_cond_info* c = acquire_cond(cond_id, &fs);
    if (COND_UNLIKELY(!c)) return (int32_t)CELL_ESRCH;

    /* Register waiter & publish fs->waiters (SEQ_CST) BEFORE releasing the
     * guest mutex so a lock-free signal_cond() running right after the mutex
     * unlock is guaranteed to see fs->waiters >= 1 and take signal_lock. */
    struct sys_cond_waiter waiter;
    cond_enqueue_waiter(c, fs, &waiter);
    COND_ADD_SC32(&fs->waiters, 1);

    uint32_t mid = fs->mutex_id;
    int depth = 0;
    int prep_rc = sys_mutex_fast_cond_prepare(mid, ctx->thread_id, &depth);
    if (COND_UNLIKELY(prep_rc != CELL_OK)) {
        cond_unlink_waiter(c, fs, &waiter);
        /* Mutations are serialized by fs->lock; a plain relaxed store avoids a
         * locked RMW on the slow/exit path while staying atomic for the
         * lock-free zero-waiter signal check. */
        COND_STORE_RLX32(&fs->waiters, COND_LOAD_RLX32(&fs->waiters) - 1);
        cond_unlock(fs);
        return prep_rc;
    }

    int32_t result = CELL_OK;
#ifdef _WIN32
    ULONGLONG start = GetTickCount64();
    uint64_t duration = (timeout + 999) / 1000;
    while (!waiter.signalled) {
        DWORD ms = INFINITE;
        if (timeout) {
            uint64_t elapsed = GetTickCount64() - start;
            if (elapsed >= duration) { result = (int32_t)CELL_ETIMEDOUT; break; }
            uint64_t remaining = duration - elapsed;
            ms = remaining >= INFINITE ? INFINITE - 1 : (DWORD)remaining;
        }
        BOOL ok = SleepConditionVariableCS(&fs->cv_line.cv, &fs->lock_line.lock, ms);
        if (!ok && GetLastError() != ERROR_TIMEOUT && !waiter.signalled) {
            result = (int32_t)CELL_EFAULT; break;
        }
    }
#else
    struct timespec deadline;
    if (timeout) {
#if !defined(__APPLE__) && defined(CLOCK_MONOTONIC)
        clock_gettime(CLOCK_MONOTONIC, &deadline);
#else
        clock_gettime(CLOCK_REALTIME, &deadline);
#endif
        deadline.tv_sec += (time_t)(timeout / 1000000);
        deadline.tv_nsec += (long)((timeout % 1000000) * 1000);
        if (deadline.tv_nsec >= 1000000000L) {
            deadline.tv_sec++; deadline.tv_nsec -= 1000000000L;
        }
    }
    while (!waiter.signalled) {
        int rc = timeout ? pthread_cond_timedwait(&fs->cv_line.cv, &fs->lock_line.lock, &deadline)
                         : pthread_cond_wait(&fs->cv_line.cv, &fs->lock_line.lock);
        if (rc && !waiter.signalled) {
            result = (int32_t)(rc == ETIMEDOUT ? CELL_ETIMEDOUT : CELL_EFAULT);
            break;
        }
    }
#endif
    cond_unlink_waiter(c, fs, &waiter);
    /* Decrement is protected by fs->lock; a stale >0 only sends a signaller
     * down the locked path, which is safe. Increment stays seq_cst. */
    COND_STORE_RLX32(&fs->waiters, COND_LOAD_RLX32(&fs->waiters) - 1);
    cond_unlock(fs);

    sys_mutex_fast_cond_reacquire(mid, ctx->thread_id, depth);
    return result;
}

static COND_COLD COND_NOIPA int64_t signal_cond_slow(ppu_context* ctx,
                                                      cond_fast_slot* fs, int all)
{
    uint32_t id = LV2_ARG_U32(ctx, 0);
    sys_cond_info* c = &g_sys_conds[id - 1];
    cond_lock(fs);
    if (COND_UNLIKELY(!COND_LOAD_RLX32(&fs->active))) {
        cond_unlock(fs);
        return cond_cold_rc((int32_t)CELL_ESRCH);
    }
    int selected = 0;
    for (struct sys_cond_waiter* w = c->waiters; w; w = w->next) {
        if (w->signalled) continue;
        w->signalled = 1;
        selected = 1;
        if (!all) break;
    }
    /* A single registered waiter can take a targeted signal. With more than
     * one waiter the shared host CV must broadcast because only selected
     * records return to the guest; waking an arbitrary host waiter could
     * leave the selected one asleep. Wake after releasing the signal lock so
     * the woken waiter does not immediately block on it. */
    int wake_all = selected && COND_LOAD_RLX32(&fs->waiters) > 2;
    cond_unlock(fs);
    if (selected) {
        if (wake_all) cond_wake(fs);
        else cond_wake_one(fs);
    }
    return cond_cold_rc(CELL_OK);
}

static inline int64_t signal_cond(ppu_context* ctx, int all)
{
    uint32_t id = LV2_ARG_U32(ctx, 0);
    if (COND_UNLIKELY(!id || id > SYS_COND_MAX)) return (int32_t)CELL_ESRCH;
    cond_fast_slot* fs = &s_cond_fast[id - 1];
    /* Lock-free fast path: waiters is live count + 1, with 0 meaning an
     * inactive/destroyed slot and 1 meaning no parked waiters. Folding active
     * into waiters skips a second acquire load on every zero-waiter signal
     * while keeping the seq_cst race edge with cond_wait's waiter publish. */
    int32_t w = COND_LOAD_SC32(&fs->waiters);
    if (COND_UNLIKELY(w == 0)) return (int32_t)CELL_ESRCH;
    if (COND_LIKELY(w == 1)) return CELL_OK;
    return signal_cond_slow(ctx, fs, all);
}

int64_t sys_cond_signal(ppu_context* ctx) { return signal_cond(ctx, 0); }
int64_t sys_cond_signal_all(ppu_context* ctx) { return signal_cond(ctx, 1); }

/* Preserve upstream's current broadcast fallback for signal_to. */
int64_t sys_cond_signal_to(ppu_context* ctx) { return signal_cond(ctx, 1); }

void sys_cond_init(lv2_syscall_table* tbl)
{
    /* Static storage starts empty (waiters == 0 == inactive). Registration
     * must not memset live locks. */
    s_cond_alloc_hint = 0;
    lv2_syscall_register(tbl, SYS_COND_CREATE, sys_cond_create);
    lv2_syscall_register(tbl, SYS_COND_DESTROY, sys_cond_destroy);
    lv2_syscall_register(tbl, SYS_COND_WAIT, sys_cond_wait);
    lv2_syscall_register(tbl, SYS_COND_SIGNAL, sys_cond_signal);
    lv2_syscall_register(tbl, SYS_COND_SIGNAL_ALL, sys_cond_signal_all);
    lv2_syscall_register(tbl, SYS_COND_SIGNAL_TO, sys_cond_signal_to);
}
