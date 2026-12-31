/*
 * ps3recomp - cellSync2 HLE implementation
 *
 * Extended sync primitives using host OS primitives.
 * Windows: CRITICAL_SECTION, CONDITION_VARIABLE, Semaphore
 * Unix: pthread_mutex, pthread_cond, ps3_sem_t (runtime/platform/posix_sem.h)
 */

#include "cellSync2.h"
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_write*: guest EA -> host pointer */
#include "../../runtime/platform/darwin_compat.h"
#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#include "../../runtime/platform/posix_sem.h"   /* sem_init is ENOSYS on Darwin */
#include <errno.h>
#include <time.h>
#endif

#if defined(__clang__) || defined(__GNUC__)
#  define SYNC2_LIKELY(x)    __builtin_expect(!!(x), 1)
#  define SYNC2_UNLIKELY(x)  __builtin_expect(!!(x), 0)
#  if defined(__clang__)
#    define SYNC2_NOINLINE   __attribute__((noinline))
#  elif __GNUC__ >= 8
#    define SYNC2_NOINLINE   __attribute__((noinline, noipa))
#  else
#    define SYNC2_NOINLINE   __attribute__((noinline))
#  endif
#  define SYNC2_LOAD_ACQ(p)  __atomic_load_n((p), __ATOMIC_ACQUIRE)
#  define SYNC2_LOAD_REL(p)  __atomic_load_n((p), __ATOMIC_RELAXED)
#  define SYNC2_STORE_REL(p, v) __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#else
#  define SYNC2_LIKELY(x)    (x)
#  define SYNC2_UNLIKELY(x)  (x)
#  if defined(_MSC_VER)
#    define SYNC2_NOINLINE __declspec(noinline)
#  else
#    define SYNC2_NOINLINE
#  endif
static inline u32 SYNC2_LOAD_ACQ(const volatile u32* p)
{
    u32 v = *p;
#  ifdef _WIN32
    MemoryBarrier();
#  endif
    return v;
}
static inline u32 SYNC2_LOAD_REL(const volatile u32* p) { return *p; }
static inline void SYNC2_STORE_REL(volatile u32* p, u32 v)
{
#  ifdef _WIN32
    InterlockedExchange((volatile LONG*)p, (LONG)v);
#  else
    *p = v;
#  endif
}
#endif

/* Keep noinline helper return values opaque so compilers still tail-call
 * them instead of folding a constant success/failure return. */
static inline s32 sync2_ret_opaque(s32 v)
{
#if (defined(__clang__) || defined(__GNUC__)) && !defined(_MSC_VER)
    __asm__ __volatile__("" : "+r"(v));
#endif
    return v;
}

/* GCC shares one zero register between the ring-wrap cmov and the CELL_OK
 * return, then spills it across pthread_mutex_unlock; materializing the
 * return after the call (GCC only) removes that spill. Clang already
 * rematerializes the zero and keeps the call frame clean. */
static inline s32 sync2_ok_after_call(void)
{
#if defined(__GNUC__) && !defined(__clang__) && !defined(_MSC_VER)
    s32 v = CELL_OK;
    __asm__ __volatile__("" : "+r"(v));
    return v;
#else
    return CELL_OK;
#endif
}

/* Integer-add translation keeps the guest NULL check without a redundant
 * vm_base == NULL branch on every translated argument. */
static inline void* sync2_guest_ptr(uint32_t ea)
{
    if (!ea)
        return (void*)0;
    void* p = (void*)((uintptr_t)vm_base + ea);
#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    __asm__("" : "+r"(p));
#endif
    return p;
}

#ifndef _WIN32
static inline struct timespec sync2_deadline_usec(clockid_t clk, u64 timeoutUsec)
{
    struct timespec ts;
    clock_gettime(clk, &ts);
    ts.tv_sec  += (time_t)(timeoutUsec / 1000000ull);
    ts.tv_nsec += (long)((timeoutUsec % 1000000ull) * 1000ull);
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec++;
        ts.tv_nsec -= 1000000000L;
    }
    return ts;
}

/* Out of line: the condattr/mutexattr locals otherwise force a stack canary
 * and duplicate init sequences into every caller. */
static SYNC2_NOINLINE void sync2_cond_init(pthread_cond_t* cv)
{
#if defined(__linux__)
    pthread_condattr_t cattr;
    pthread_condattr_init(&cattr);
    pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
    pthread_cond_init(cv, &cattr);
    pthread_condattr_destroy(&cattr);
#else
    pthread_cond_init(cv, NULL);
#endif
}

static SYNC2_NOINLINE void sync2_mutex_init_recursive(pthread_mutex_t* mtx)
{
    pthread_mutexattr_t mattr;
    pthread_mutexattr_init(&mattr);
    pthread_mutexattr_settype(&mattr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(mtx, &mattr);
    pthread_mutexattr_destroy(&mattr);
}

#if defined(__linux__)
#  define SYNC2_COND_CLOCK CLOCK_MONOTONIC
#else
#  define SYNC2_COND_CLOCK CLOCK_REALTIME
#endif
#endif /* !_WIN32 */

/* ---------------------------------------------------------------------------
 * Internal layout overlaid on opaque buffers
 * -----------------------------------------------------------------------*/

typedef struct Sync2MutexInternal {
    u32 initialized;
    u32 recursive;
    u32 lockCount;    /* for recursive */
    u32 ownerThread;  /* simplified - not truly thread-safe ID */
#ifdef _WIN32
    CRITICAL_SECTION cs;
#else
    pthread_mutex_t mtx;
#endif
} Sync2MutexInternal;

typedef struct Sync2CondInternal {
    u32 initialized;
    Sync2MutexInternal* mutex;
#ifdef _WIN32
    CONDITION_VARIABLE cv;
#else
    pthread_cond_t cv;
#endif
} Sync2CondInternal;

typedef struct Sync2SemInternal {
    u32 initialized;
    s32 value;
    s32 maxValue;
#ifdef _WIN32
    HANDLE sem;
#else
    ps3_sem_t sem;
#endif
} Sync2SemInternal;

typedef struct Sync2QueueInternal {
    u32 initialized;
    u32 head;
    u32 tail;
    u32 count;
    u32 depth;
    u32 elemSize;
    u32 pushWaiters;  /* guarded by mtx/cs: skips wake when 0 */
    u32 popWaiters;   /* guarded by mtx/cs: skips wake when 0 */
    u8* buffer;
#ifdef _WIN32
    CRITICAL_SECTION cs;
    CONDITION_VARIABLE notFull;
    CONDITION_VARIABLE notEmpty;
#else
    pthread_mutex_t mtx;
    pthread_cond_t notFull;
    pthread_cond_t notEmpty;
#endif
} Sync2QueueInternal;

/* Compile-time size checks */
_Static_assert(sizeof(Sync2MutexInternal) <= CELL_SYNC2_MUTEX_SIZE,
               "Sync2MutexInternal too large");
_Static_assert(sizeof(Sync2CondInternal) <= CELL_SYNC2_COND_SIZE,
               "Sync2CondInternal too large");
_Static_assert(sizeof(Sync2SemInternal) <= CELL_SYNC2_SEMAPHORE_SIZE,
               "Sync2SemInternal too large");
_Static_assert(sizeof(Sync2QueueInternal) <= CELL_SYNC2_QUEUE_SIZE,
               "Sync2QueueInternal too large");

/* =========================================================================
 * Mutex
 * =====================================================================*/

s32 cellSync2MutexAttributeInitialize(CellSync2MutexAttribute* attr)
{
    uint32_t ea = (uint32_t)(uintptr_t)attr;
    if (!ea) return CELL_SYNC2_ERROR_NULL_POINTER;
    attr = (CellSync2MutexAttribute*)sync2_guest_ptr(ea);
    attr->maxWaiters = 32;
    attr->recursive = 0;
    return CELL_OK;
}

s32 cellSync2MutexInit(CellSync2Mutex* mutex, const CellSync2MutexAttribute* attr)
{
    uint32_t attr_ea = (uint32_t)(uintptr_t)attr;
    if (!mutex) return CELL_SYNC2_ERROR_NULL_POINTER;

    Sync2MutexInternal* m = (Sync2MutexInternal*)mutex;
    m->initialized = 0u;
    m->lockCount = 0u;
    m->ownerThread = 0u;
    m->recursive = attr_ea
        ? ((const CellSync2MutexAttribute*)sync2_guest_ptr(attr_ea))->recursive
        : 0;

#ifdef _WIN32
    InitializeCriticalSection(&m->cs);
#else
    if (m->recursive)
        sync2_mutex_init_recursive(&m->mtx);
    else
        pthread_mutex_init(&m->mtx, NULL);
#endif
    SYNC2_STORE_REL(&m->initialized, 1u);

    return CELL_OK;
}

#ifdef _WIN32
static SYNC2_NOINLINE s32 sync2_mutex_timedlock_slow(Sync2MutexInternal* m,
                                                     u64 timeoutUsec)
{
    ULONGLONG start = GetTickCount64();
    ULONGLONG deadline_ms = timeoutUsec / 1000;
    while (!TryEnterCriticalSection(&m->cs)) {
        if (GetTickCount64() - start >= deadline_ms)
            return CELL_SYNC2_ERROR_BUSY;
        SwitchToThread();
    }
    return sync2_ret_opaque(CELL_OK);
}
#else
static SYNC2_NOINLINE s32 sync2_mutex_timedlock_slow(Sync2MutexInternal* m,
                                                     u64 timeoutUsec)
{
    struct timespec ts = sync2_deadline_usec(CLOCK_REALTIME, timeoutUsec);
    if (pthread_mutex_timedlock(&m->mtx, &ts) != 0)
        return CELL_SYNC2_ERROR_BUSY;
    return sync2_ret_opaque(CELL_OK);
}
#endif

s32 cellSync2MutexLock(CellSync2Mutex* mutex, u64 timeoutUsec)
{
    if (!mutex) return CELL_SYNC2_ERROR_NULL_POINTER;
    Sync2MutexInternal* m = (Sync2MutexInternal*)mutex;
    if (SYNC2_UNLIKELY(!SYNC2_LOAD_ACQ(&m->initialized)))
        return CELL_SYNC2_ERROR_NOT_INITIALIZED;

    if (timeoutUsec == (u64)-1) {
        /* Infinite wait */
#ifdef _WIN32
        EnterCriticalSection(&m->cs);
#else
        pthread_mutex_lock(&m->mtx);
#endif
        return CELL_OK;
    }
    if (timeoutUsec == 0) {
        /* Non-blocking: try once */
#ifdef _WIN32
        if (!TryEnterCriticalSection(&m->cs))
            return CELL_SYNC2_ERROR_BUSY;
#else
        if (pthread_mutex_trylock(&m->mtx) != 0)
            return CELL_SYNC2_ERROR_BUSY;
#endif
        return CELL_OK;
    }
    /* Fast trylock skips clock_gettime / GetTickCount64 when uncontended. */
#ifdef _WIN32
    if (SYNC2_LIKELY(TryEnterCriticalSection(&m->cs)))
        return CELL_OK;
#else
    if (SYNC2_LIKELY(pthread_mutex_trylock(&m->mtx) == 0))
        return CELL_OK;
#endif
    return sync2_mutex_timedlock_slow(m, timeoutUsec);
}

s32 cellSync2MutexTryLock(CellSync2Mutex* mutex)
{
    if (!mutex) return CELL_SYNC2_ERROR_NULL_POINTER;
    Sync2MutexInternal* m = (Sync2MutexInternal*)mutex;
    if (SYNC2_UNLIKELY(!SYNC2_LOAD_ACQ(&m->initialized)))
        return CELL_SYNC2_ERROR_NOT_INITIALIZED;

#ifdef _WIN32
    if (!TryEnterCriticalSection(&m->cs))
        return CELL_SYNC2_ERROR_BUSY;
#else
    if (pthread_mutex_trylock(&m->mtx) != 0)
        return CELL_SYNC2_ERROR_BUSY;
#endif

    return CELL_OK;
}

s32 cellSync2MutexUnlock(CellSync2Mutex* mutex)
{
    if (!mutex) return CELL_SYNC2_ERROR_NULL_POINTER;
    Sync2MutexInternal* m = (Sync2MutexInternal*)mutex;
    if (SYNC2_UNLIKELY(!SYNC2_LOAD_ACQ(&m->initialized)))
        return CELL_SYNC2_ERROR_NOT_INITIALIZED;

#ifdef _WIN32
    LeaveCriticalSection(&m->cs);
#else
    pthread_mutex_unlock(&m->mtx);
#endif

    return CELL_OK;
}

/* =========================================================================
 * Condition Variable
 * =====================================================================*/

s32 cellSync2CondAttributeInitialize(CellSync2CondAttribute* attr)
{
    uint32_t ea = (uint32_t)(uintptr_t)attr;
    if (!ea) return CELL_SYNC2_ERROR_NULL_POINTER;
    attr = (CellSync2CondAttribute*)sync2_guest_ptr(ea);
    attr->maxWaiters = 32;
    return CELL_OK;
}

s32 cellSync2CondInit(CellSync2Cond* cond, CellSync2Mutex* mutex,
                      const CellSync2CondAttribute* attr)
{
    (void)attr;

    if (!cond || !mutex) return CELL_SYNC2_ERROR_NULL_POINTER;

    Sync2CondInternal* c = (Sync2CondInternal*)cond;
    c->initialized = 0u;
    c->mutex = (Sync2MutexInternal*)mutex;

#ifdef _WIN32
    InitializeConditionVariable(&c->cv);
#else
    sync2_cond_init(&c->cv);
#endif
    SYNC2_STORE_REL(&c->initialized, 1u);

    return CELL_OK;
}

#ifdef _WIN32
static SYNC2_NOINLINE s32 sync2_cond_timedwait_slow(Sync2CondInternal* c,
                                                    u64 timeoutUsec)
{
    DWORD ms = (DWORD)(timeoutUsec / 1000);
    if (!SleepConditionVariableCS(&c->cv, &c->mutex->cs, ms))
        return (GetLastError() == ERROR_TIMEOUT)
               ? CELL_SYNC2_ERROR_TIMEDOUT
               : CELL_SYNC2_ERROR_STAT;
    return sync2_ret_opaque(CELL_OK);
}
#else
static SYNC2_NOINLINE s32 sync2_cond_timedwait_slow(Sync2CondInternal* c,
                                                    u64 timeoutUsec)
{
    struct timespec ts = sync2_deadline_usec(SYNC2_COND_CLOCK, timeoutUsec);
    int rc = pthread_cond_timedwait(&c->cv, &c->mutex->mtx, &ts);
    if (rc == ETIMEDOUT)
        return CELL_SYNC2_ERROR_TIMEDOUT;
    return sync2_ret_opaque(CELL_OK);
}
#endif

s32 cellSync2CondWait(CellSync2Cond* cond, u64 timeoutUsec)
{
    if (!cond) return CELL_SYNC2_ERROR_NULL_POINTER;
    Sync2CondInternal* c = (Sync2CondInternal*)cond;
    if (SYNC2_UNLIKELY(!SYNC2_LOAD_ACQ(&c->initialized)))
        return CELL_SYNC2_ERROR_NOT_INITIALIZED;

    if (timeoutUsec == 0) {
#ifdef _WIN32
        if (!SleepConditionVariableCS(&c->cv, &c->mutex->cs, INFINITE))
            return (GetLastError() == ERROR_TIMEOUT)
                   ? CELL_SYNC2_ERROR_TIMEDOUT
                   : CELL_SYNC2_ERROR_STAT;
#else
        pthread_cond_wait(&c->cv, &c->mutex->mtx);
#endif
        return CELL_OK;
    }
    return sync2_cond_timedwait_slow(c, timeoutUsec);
}

s32 cellSync2CondSignal(CellSync2Cond* cond)
{
    if (!cond) return CELL_SYNC2_ERROR_NULL_POINTER;
    Sync2CondInternal* c = (Sync2CondInternal*)cond;
    if (SYNC2_UNLIKELY(!SYNC2_LOAD_ACQ(&c->initialized)))
        return CELL_SYNC2_ERROR_NOT_INITIALIZED;

#ifdef _WIN32
    WakeConditionVariable(&c->cv);
#else
    pthread_cond_signal(&c->cv);
#endif

    return CELL_OK;
}

s32 cellSync2CondSignalAll(CellSync2Cond* cond)
{
    if (!cond) return CELL_SYNC2_ERROR_NULL_POINTER;
    Sync2CondInternal* c = (Sync2CondInternal*)cond;
    if (SYNC2_UNLIKELY(!SYNC2_LOAD_ACQ(&c->initialized)))
        return CELL_SYNC2_ERROR_NOT_INITIALIZED;

#ifdef _WIN32
    WakeAllConditionVariable(&c->cv);
#else
    pthread_cond_broadcast(&c->cv);
#endif

    return CELL_OK;
}

/* =========================================================================
 * Semaphore
 * =====================================================================*/

s32 cellSync2SemaphoreAttributeInitialize(CellSync2SemaphoreAttribute* attr)
{
    uint32_t ea = (uint32_t)(uintptr_t)attr;
    if (!ea) return CELL_SYNC2_ERROR_NULL_POINTER;
    attr = (CellSync2SemaphoreAttribute*)sync2_guest_ptr(ea);
    attr->maxWaiters = 32;
    attr->maxValue = 0x7FFFFFFF;
    return CELL_OK;
}

s32 cellSync2SemaphoreInit(CellSync2Semaphore* sem, s32 initialValue,
                           const CellSync2SemaphoreAttribute* attr)
{
    uint32_t attr_ea = (uint32_t)(uintptr_t)attr;
    if (!sem) return CELL_SYNC2_ERROR_NULL_POINTER;

    Sync2SemInternal* s = (Sync2SemInternal*)sem;
    memset(s, 0, sizeof(Sync2SemInternal));
    s->value = initialValue;
    s->maxValue = attr_ea
        ? ((const CellSync2SemaphoreAttribute*)sync2_guest_ptr(attr_ea))->maxValue
        : 0x7FFFFFFF;

#ifdef _WIN32
    s->sem = CreateSemaphoreW(NULL, initialValue, s->maxValue, NULL);
    if (!s->sem) return CELL_SYNC2_ERROR_STAT;
#else
    if (ps3_sem_init(&s->sem, (unsigned)initialValue) != 0)
        return CELL_SYNC2_ERROR_STAT;
#endif
    SYNC2_STORE_REL(&s->initialized, 1u);

    return CELL_OK;
}

#ifdef _WIN32
static SYNC2_NOINLINE s32 sync2_sem_timedwait_one_win(HANDLE sem, u64 timeoutUsec)
{
    DWORD ms = (DWORD)(timeoutUsec / 1000);
    DWORD rc = WaitForSingleObject(sem, ms);
    if (rc == WAIT_OBJECT_0) return sync2_ret_opaque(CELL_OK);
    if (rc == WAIT_TIMEOUT) return CELL_SYNC2_ERROR_TIMEDOUT;
    return CELL_SYNC2_ERROR_STAT;
}
static SYNC2_NOINLINE s32 sync2_sem_acquire_many(HANDLE sem, u32 count, DWORD ms)
{
    for (u32 i = 0; i < count; i++) {
        DWORD rc = WaitForSingleObject(sem, ms);
        if (rc == WAIT_TIMEOUT) return CELL_SYNC2_ERROR_TIMEDOUT;
        if (rc != WAIT_OBJECT_0) return CELL_SYNC2_ERROR_STAT;
    }
    return sync2_ret_opaque(CELL_OK);
}
#else
static SYNC2_NOINLINE s32 sync2_sem_trywait_busy(void)
{
    errno = EAGAIN;
    return sync2_ret_opaque(CELL_SYNC2_ERROR_BUSY);
}
static SYNC2_NOINLINE s32 sync2_sem_timedwait_one(ps3_sem_t* sem, u64 timeoutUsec)
{
    /* Keep the failed ps3_sem_trywait probe's errno side effect. */
    errno = EAGAIN;
    struct timespec ts = sync2_deadline_usec(CLOCK_REALTIME, timeoutUsec);
    if (ps3_sem_timedwait(sem, &ts) != 0) {
        if (errno == ETIMEDOUT) return CELL_SYNC2_ERROR_TIMEDOUT;
        return CELL_SYNC2_ERROR_STAT;
    }
    return sync2_ret_opaque(CELL_OK);
}
static SYNC2_NOINLINE s32 sync2_sem_acquire_many(ps3_sem_t* sem, u32 count,
                                                 u64 timeoutUsec)
{
    if (timeoutUsec == 0) {
        for (u32 i = 0; i < count; i++)
            ps3_sem_wait(sem);
        return sync2_ret_opaque(CELL_OK);
    }
    int have_dl = 0;
    struct timespec ts;
    for (u32 i = 0; i < count; i++) {
        if (ps3_sem_trywait(sem) == 0)
            continue;
        if (!have_dl) {
            ts = sync2_deadline_usec(CLOCK_REALTIME, timeoutUsec);
            have_dl = 1;
        }
        if (ps3_sem_timedwait(sem, &ts) != 0) {
            if (errno == ETIMEDOUT) return CELL_SYNC2_ERROR_TIMEDOUT;
            return CELL_SYNC2_ERROR_STAT;
        }
    }
    return sync2_ret_opaque(CELL_OK);
}
static SYNC2_NOINLINE s32 sync2_sem_post_slow_ok(ps3_sem_impl* p)
{
    ps3_sem_post_slow(p);
    return sync2_ret_opaque(CELL_OK);
}
static SYNC2_NOINLINE s32 sync2_sem_wait_slow_ok(ps3_sem_impl* p)
{
    ps3_sem_wait_slow(p);
    return sync2_ret_opaque(CELL_OK);
}
static SYNC2_NOINLINE s32 sync2_sem_release_many(ps3_sem_t* sem, u32 count)
{
    for (u32 i = 0; i < count; i++)
        ps3_sem_post(sem);
    return sync2_ret_opaque(CELL_OK);
}
#endif

s32 cellSync2SemaphoreAcquire(CellSync2Semaphore* sem, u32 count,
                              u64 timeoutUsec)
{
    if (!sem) return CELL_SYNC2_ERROR_NULL_POINTER;
    Sync2SemInternal* s = (Sync2SemInternal*)sem;
    if (SYNC2_UNLIKELY(!SYNC2_LOAD_ACQ(&s->initialized)))
        return CELL_SYNC2_ERROR_NOT_INITIALIZED;
    if (count == 0u) return CELL_OK;

#ifdef _WIN32
    if (SYNC2_LIKELY(count == 1u)) {
        if (timeoutUsec == 0) {
            DWORD rc = WaitForSingleObject(s->sem, INFINITE);
            if (rc == WAIT_OBJECT_0) return CELL_OK;
            if (rc == WAIT_TIMEOUT) return CELL_SYNC2_ERROR_TIMEDOUT;
            return CELL_SYNC2_ERROR_STAT;
        }
        /* Zero-time probe avoids timeout conversion when uncontended. */
        DWORD rc = WaitForSingleObject(s->sem, 0);
        if (rc == WAIT_OBJECT_0) return CELL_OK;
        if (rc == WAIT_TIMEOUT)
            return sync2_sem_timedwait_one_win(s->sem, timeoutUsec);
        return CELL_SYNC2_ERROR_STAT;
    }
    DWORD ms = (timeoutUsec == 0) ? INFINITE : (DWORD)(timeoutUsec / 1000);
    return sync2_sem_acquire_many(s->sem, count, ms);
#else
    if (SYNC2_LIKELY(count == 1u)) {
        if (SYNC2_LIKELY(ps3_sem_try_dec(s->sem.p)))
            return CELL_OK;
        if (timeoutUsec == 0)
            return sync2_sem_wait_slow_ok(s->sem.p);
        return sync2_sem_timedwait_one(&s->sem, timeoutUsec);
    }
    return sync2_sem_acquire_many(&s->sem, count, timeoutUsec);
#endif
}

#ifdef _WIN32
static SYNC2_NOINLINE s32 sync2_sem_try_acquire_many(HANDLE sem, u32 count)
{
    for (u32 i = 0; i < count; i++) {
        DWORD rc = WaitForSingleObject(sem, 0);
        if (rc == WAIT_TIMEOUT) {
            if (i > 0u) ReleaseSemaphore(sem, (LONG)i, NULL);
            return CELL_SYNC2_ERROR_BUSY;
        }
        if (rc != WAIT_OBJECT_0) {
            if (i > 0u) ReleaseSemaphore(sem, (LONG)i, NULL);
            return CELL_SYNC2_ERROR_STAT;
        }
    }
    return sync2_ret_opaque(CELL_OK);
}
#else
static SYNC2_NOINLINE s32 sync2_sem_try_acquire_many(ps3_sem_t* sem, u32 count)
{
    for (u32 i = 0; i < count; i++) {
        if (ps3_sem_trywait(sem) != 0) {
            int err = errno;
            for (u32 j = 0; j < i; j++)
                ps3_sem_post(sem);
            if (err == EAGAIN) return CELL_SYNC2_ERROR_BUSY;
            return CELL_SYNC2_ERROR_STAT;
        }
    }
    return sync2_ret_opaque(CELL_OK);
}
#endif

s32 cellSync2SemaphoreTryAcquire(CellSync2Semaphore* sem, u32 count)
{
    if (!sem) return CELL_SYNC2_ERROR_NULL_POINTER;
    Sync2SemInternal* s = (Sync2SemInternal*)sem;
    if (SYNC2_UNLIKELY(!SYNC2_LOAD_ACQ(&s->initialized)))
        return CELL_SYNC2_ERROR_NOT_INITIALIZED;
    if (count == 0u) return CELL_OK;

    if (SYNC2_LIKELY(count == 1u)) {
#ifdef _WIN32
        DWORD rc = WaitForSingleObject(s->sem, 0);
        if (rc == WAIT_OBJECT_0) return CELL_OK;
        return (rc == WAIT_TIMEOUT) ? CELL_SYNC2_ERROR_BUSY
                                    : CELL_SYNC2_ERROR_STAT;
#else
        if (SYNC2_LIKELY(ps3_sem_try_dec(s->sem.p))) return CELL_OK;
        return sync2_sem_trywait_busy();
#endif
    }

#ifdef _WIN32
    return sync2_sem_try_acquire_many(s->sem, count);
#else
    return sync2_sem_try_acquire_many(&s->sem, count);
#endif
}

s32 cellSync2SemaphoreRelease(CellSync2Semaphore* sem, u32 count)
{
    if (!sem) return CELL_SYNC2_ERROR_NULL_POINTER;
    Sync2SemInternal* s = (Sync2SemInternal*)sem;
    if (SYNC2_UNLIKELY(!SYNC2_LOAD_ACQ(&s->initialized)))
        return CELL_SYNC2_ERROR_NOT_INITIALIZED;

#ifdef _WIN32
    if (count > 0)
        ReleaseSemaphore(s->sem, (LONG)count, NULL);
#else
    if (SYNC2_LIKELY(count == 1u)) {
        ps3_sem_impl* p = s->sem.p;
        __atomic_fetch_add(&p->count, 1u, __ATOMIC_SEQ_CST);
        if (SYNC2_LIKELY(__atomic_load_n(&p->waiters, __ATOMIC_SEQ_CST) == 0u))
            return CELL_OK;
        return sync2_sem_post_slow_ok(p);
    }
    if (count > 1u)
        return sync2_sem_release_many(&s->sem, count);
#endif

    return CELL_OK;
}

s32 cellSync2SemaphoreGetValue(const CellSync2Semaphore* sem, s32* value)
{
    if (!sem || !value) return CELL_SYNC2_ERROR_NULL_POINTER;
    const Sync2SemInternal* s = (const Sync2SemInternal*)sem;
    if (SYNC2_UNLIKELY(!SYNC2_LOAD_ACQ(&s->initialized)))
        return CELL_SYNC2_ERROR_NOT_INITIALIZED;

#ifdef _WIN32
    /* Windows doesn't have a direct "get value" for semaphores.
     * Use a 0-timeout wait + release trick, or track internally. */
    vm_write32((u32)(uintptr_t)value, (u32)s->value); /* approximate */
#else
    int v;
    ps3_sem_getvalue((ps3_sem_t*)&s->sem, &v);
    vm_write32((u32)(uintptr_t)value, (u32)v);
#endif

    return CELL_OK;
}

/* =========================================================================
 * Queue
 * =====================================================================*/

s32 cellSync2QueueAttributeInitialize(CellSync2QueueAttribute* attr)
{
    uint32_t ea = (uint32_t)(uintptr_t)attr;
    if (!ea) return CELL_SYNC2_ERROR_NULL_POINTER;
    attr = (CellSync2QueueAttribute*)sync2_guest_ptr(ea);
    /* ponytail: writes the correct 128-byte ABI layout, but like the rest of this
     * module it does NOT translate the guest EA (GUEST_PTR) or byte-swap to
     * big-endian -- cellSync2QueueInit ignores attr, so nothing consumes these bytes
     * yet. Add GUEST_PTR + be_t writes here (and module-wide) if a title starts
     * reading the attribute back. */
    memset(attr, 0, sizeof(*attr));
    attr->maxPushWaiters = 32;
    attr->maxPopWaiters  = 32;
    return CELL_OK;
}

s32 cellSync2QueueInit(CellSync2Queue* queue, void* buffer,
                       u32 elemSize, u32 depth,
                       const CellSync2QueueAttribute* attr)
{
    uint32_t buf_ea = (uint32_t)(uintptr_t)buffer;
    (void)attr;

    if (!queue || !buf_ea) return CELL_SYNC2_ERROR_NULL_POINTER;
    buffer = sync2_guest_ptr(buf_ea);
    if (elemSize == 0 || depth == 0) return CELL_SYNC2_ERROR_INVAL;

    Sync2QueueInternal* q = (Sync2QueueInternal*)queue;
    q->initialized = 0u;
    q->head = 0u;
    q->tail = 0u;
    q->count = 0u;
    q->depth = depth;
    q->elemSize = elemSize;
    q->pushWaiters = 0u;
    q->popWaiters = 0u;
    q->buffer = (u8*)buffer;

    memset(buffer, 0, (size_t)elemSize * depth);

#ifdef _WIN32
    InitializeCriticalSection(&q->cs);
    InitializeConditionVariable(&q->notFull);
    InitializeConditionVariable(&q->notEmpty);
#else
    pthread_mutex_init(&q->mtx, NULL);
    sync2_cond_init(&q->notFull);
    sync2_cond_init(&q->notEmpty);
#endif
    SYNC2_STORE_REL(&q->initialized, 1u);

    return CELL_OK;
}

#ifdef _WIN32
static SYNC2_NOINLINE s32 sync2_queue_wait_not_full(Sync2QueueInternal* q,
                                                    u64 timeoutUsec)
{
    DWORD ms = INFINITE;
    if (timeoutUsec != 0)
        ms = (DWORD)(timeoutUsec / 1000);
    for (;;) {
        q->pushWaiters++;
        BOOL ok = SleepConditionVariableCS(&q->notFull, &q->cs, ms);
        q->pushWaiters--;
        if (!ok) {
            LeaveCriticalSection(&q->cs);
            return CELL_SYNC2_ERROR_TIMEDOUT;
        }
        if (SYNC2_LOAD_REL(&q->count) < q->depth)
            return sync2_ret_opaque(CELL_OK);
    }
}
static SYNC2_NOINLINE s32 sync2_queue_wait_not_empty(Sync2QueueInternal* q,
                                                     u64 timeoutUsec)
{
    DWORD ms = INFINITE;
    if (timeoutUsec != 0)
        ms = (DWORD)(timeoutUsec / 1000);
    for (;;) {
        q->popWaiters++;
        BOOL ok = SleepConditionVariableCS(&q->notEmpty, &q->cs, ms);
        q->popWaiters--;
        if (!ok) {
            LeaveCriticalSection(&q->cs);
            return CELL_SYNC2_ERROR_TIMEDOUT;
        }
        if (SYNC2_LOAD_REL(&q->count) != 0u)
            return sync2_ret_opaque(CELL_OK);
    }
}
static SYNC2_NOINLINE s32 sync2_queue_wake_pop_unlock(Sync2QueueInternal* q)
{
    WakeConditionVariable(&q->notEmpty);
    LeaveCriticalSection(&q->cs);
    return sync2_ret_opaque(CELL_OK);
}
static SYNC2_NOINLINE s32 sync2_queue_wake_push_unlock(Sync2QueueInternal* q)
{
    WakeConditionVariable(&q->notFull);
    LeaveCriticalSection(&q->cs);
    return sync2_ret_opaque(CELL_OK);
}
#else
static SYNC2_NOINLINE s32 sync2_queue_wait_not_full(Sync2QueueInternal* q,
                                                    u64 timeoutUsec)
{
    int have_dl = 0;
    struct timespec ts;
    for (;;) {
        q->pushWaiters++;
        int rc;
        if (timeoutUsec == 0) {
            rc = pthread_cond_wait(&q->notFull, &q->mtx);
        } else {
            if (!have_dl) {
                ts = sync2_deadline_usec(SYNC2_COND_CLOCK, timeoutUsec);
                have_dl = 1;
            }
            rc = pthread_cond_timedwait(&q->notFull, &q->mtx, &ts);
        }
        q->pushWaiters--;
        if (rc == ETIMEDOUT) {
            pthread_mutex_unlock(&q->mtx);
            return CELL_SYNC2_ERROR_TIMEDOUT;
        }
        if (SYNC2_LOAD_REL(&q->count) < q->depth)
            return sync2_ret_opaque(CELL_OK);
    }
}
static SYNC2_NOINLINE s32 sync2_queue_wait_not_empty(Sync2QueueInternal* q,
                                                     u64 timeoutUsec)
{
    int have_dl = 0;
    struct timespec ts;
    for (;;) {
        q->popWaiters++;
        int rc;
        if (timeoutUsec == 0) {
            rc = pthread_cond_wait(&q->notEmpty, &q->mtx);
        } else {
            if (!have_dl) {
                ts = sync2_deadline_usec(SYNC2_COND_CLOCK, timeoutUsec);
                have_dl = 1;
            }
            rc = pthread_cond_timedwait(&q->notEmpty, &q->mtx, &ts);
        }
        q->popWaiters--;
        if (rc == ETIMEDOUT) {
            pthread_mutex_unlock(&q->mtx);
            return CELL_SYNC2_ERROR_TIMEDOUT;
        }
        if (SYNC2_LOAD_REL(&q->count) != 0u)
            return sync2_ret_opaque(CELL_OK);
    }
}
static SYNC2_NOINLINE s32 sync2_queue_wake_pop_unlock(Sync2QueueInternal* q)
{
    pthread_cond_signal(&q->notEmpty);
    pthread_mutex_unlock(&q->mtx);
    return sync2_ret_opaque(CELL_OK);
}
static SYNC2_NOINLINE s32 sync2_queue_wake_push_unlock(Sync2QueueInternal* q)
{
    pthread_cond_signal(&q->notFull);
    pthread_mutex_unlock(&q->mtx);
    return sync2_ret_opaque(CELL_OK);
}
#endif

#ifdef _WIN32
static SYNC2_NOINLINE s32 sync2_queue_push_var_unlock(Sync2QueueInternal* q,
                                                      const void* data,
                                                      u32 c, u32 tail, u32 depth)
{
    const u32 elemSize = q->elemSize;
    memcpy(q->buffer + (size_t)tail * elemSize, data, elemSize);
    if (++tail >= depth) tail = 0u;
    q->tail = tail;
    SYNC2_STORE_REL(&q->count, c + 1u);
    if (SYNC2_UNLIKELY(q->popWaiters))
        return sync2_queue_wake_pop_unlock(q);
    LeaveCriticalSection(&q->cs);
    return sync2_ret_opaque(CELL_OK);
}
static SYNC2_NOINLINE s32 sync2_queue_pop_var_unlock(Sync2QueueInternal* q,
                                                     void* data,
                                                     u32 c, u32 head, u32 depth)
{
    const u32 elemSize = q->elemSize;
    memcpy(data, q->buffer + (size_t)head * elemSize, elemSize);
    if (++head >= depth) head = 0u;
    q->head = head;
    SYNC2_STORE_REL(&q->count, c - 1u);
    if (SYNC2_UNLIKELY(q->pushWaiters))
        return sync2_queue_wake_push_unlock(q);
    LeaveCriticalSection(&q->cs);
    return sync2_ret_opaque(CELL_OK);
}
#else
static SYNC2_NOINLINE s32 sync2_queue_push_var_unlock(Sync2QueueInternal* q,
                                                      const void* data,
                                                      u32 c, u32 tail, u32 depth)
{
    const u32 elemSize = q->elemSize;
    memcpy(q->buffer + (size_t)tail * elemSize, data, elemSize);
    if (++tail >= depth) tail = 0u;
    q->tail = tail;
    SYNC2_STORE_REL(&q->count, c + 1u);
    if (SYNC2_UNLIKELY(q->popWaiters))
        return sync2_queue_wake_pop_unlock(q);
    pthread_mutex_unlock(&q->mtx);
    return sync2_ret_opaque(CELL_OK);
}
static SYNC2_NOINLINE s32 sync2_queue_pop_var_unlock(Sync2QueueInternal* q,
                                                     void* data,
                                                     u32 c, u32 head, u32 depth)
{
    const u32 elemSize = q->elemSize;
    memcpy(data, q->buffer + (size_t)head * elemSize, elemSize);
    if (++head >= depth) head = 0u;
    q->head = head;
    SYNC2_STORE_REL(&q->count, c - 1u);
    if (SYNC2_UNLIKELY(q->pushWaiters))
        return sync2_queue_wake_push_unlock(q);
    pthread_mutex_unlock(&q->mtx);
    return sync2_ret_opaque(CELL_OK);
}
#endif

s32 cellSync2QueuePush(CellSync2Queue* queue, const void* data,
                       u64 timeoutUsec)
{
    uint32_t d_ea = (uint32_t)(uintptr_t)data;
    if (!queue || !d_ea) return CELL_SYNC2_ERROR_NULL_POINTER;
    data = sync2_guest_ptr(d_ea);
    Sync2QueueInternal* q = (Sync2QueueInternal*)queue;
    if (SYNC2_UNLIKELY(!SYNC2_LOAD_ACQ(&q->initialized)))
        return CELL_SYNC2_ERROR_NOT_INITIALIZED;

#ifdef _WIN32
    EnterCriticalSection(&q->cs);
    u32 c = SYNC2_LOAD_REL(&q->count);
    if (SYNC2_UNLIKELY(c >= q->depth)) {
        s32 rc = sync2_queue_wait_not_full(q, timeoutUsec);
        if (SYNC2_UNLIKELY(rc != CELL_OK)) return rc;
        c = SYNC2_LOAD_REL(&q->count);
    }

    const u32 depth    = q->depth;
    const u32 elemSize = q->elemSize;
    u32 tail = q->tail;
    if (SYNC2_UNLIKELY(elemSize != 16u))
        return sync2_queue_push_var_unlock(q, data, c, tail, depth);
    memcpy(q->buffer + (size_t)tail * 16u, data, 16u);
    if (++tail >= depth) tail = 0u;
    q->tail = tail;
    SYNC2_STORE_REL(&q->count, c + 1u);

    if (SYNC2_UNLIKELY(q->popWaiters))
        return sync2_queue_wake_pop_unlock(q);
    LeaveCriticalSection(&q->cs);
#else
    pthread_mutex_lock(&q->mtx);
    u32 c = SYNC2_LOAD_REL(&q->count);
    if (SYNC2_UNLIKELY(c >= q->depth)) {
        s32 rc = sync2_queue_wait_not_full(q, timeoutUsec);
        if (SYNC2_UNLIKELY(rc != CELL_OK)) return rc;
        c = SYNC2_LOAD_REL(&q->count);
    }

    const u32 depth    = q->depth;
    const u32 elemSize = q->elemSize;
    u32 tail = q->tail;
    if (SYNC2_UNLIKELY(elemSize != 16u))
        return sync2_queue_push_var_unlock(q, data, c, tail, depth);
    memcpy(q->buffer + (size_t)tail * 16u, data, 16u);
    if (++tail >= depth) tail = 0u;
    q->tail = tail;
    SYNC2_STORE_REL(&q->count, c + 1u);

    if (SYNC2_UNLIKELY(q->popWaiters))
        return sync2_queue_wake_pop_unlock(q);
    pthread_mutex_unlock(&q->mtx);
#endif

    return CELL_OK;
}

s32 cellSync2QueueTryPush(CellSync2Queue* queue, const void* data)
{
    uint32_t d_ea = (uint32_t)(uintptr_t)data;
    if (!queue || !d_ea) return CELL_SYNC2_ERROR_NULL_POINTER;
    data = sync2_guest_ptr(d_ea);
    Sync2QueueInternal* q = (Sync2QueueInternal*)queue;
    if (SYNC2_UNLIKELY(!SYNC2_LOAD_ACQ(&q->initialized)))
        return CELL_SYNC2_ERROR_NOT_INITIALIZED;

    if (SYNC2_UNLIKELY(SYNC2_LOAD_REL(&q->count) >= q->depth))
        return CELL_SYNC2_ERROR_OVERFLOW;

#ifdef _WIN32
    if (SYNC2_UNLIKELY(!TryEnterCriticalSection(&q->cs)))
        return CELL_SYNC2_ERROR_BUSY;

    u32 c = SYNC2_LOAD_REL(&q->count);
    const u32 depth = q->depth;
    if (SYNC2_UNLIKELY(c >= depth)) {
        LeaveCriticalSection(&q->cs);
        return CELL_SYNC2_ERROR_OVERFLOW;
    }

    u32 tail = q->tail;
    if (SYNC2_UNLIKELY(q->elemSize != 16u))
        return sync2_queue_push_var_unlock(q, data, c, tail, depth);
    memcpy(q->buffer + (size_t)tail * 16u, data, 16u);
    if (SYNC2_UNLIKELY(++tail >= depth)) tail = 0u;
    q->tail = tail;
    SYNC2_STORE_REL(&q->count, c + 1u);

    if (SYNC2_UNLIKELY(q->popWaiters))
        return sync2_queue_wake_pop_unlock(q);
    LeaveCriticalSection(&q->cs);
#else
    if (SYNC2_UNLIKELY(pthread_mutex_trylock(&q->mtx) != 0))
        return CELL_SYNC2_ERROR_BUSY;

    u32 c = SYNC2_LOAD_REL(&q->count);
    const u32 depth = q->depth;
    if (SYNC2_UNLIKELY(c >= depth)) {
        pthread_mutex_unlock(&q->mtx);
        return CELL_SYNC2_ERROR_OVERFLOW;
    }

    u32 tail = q->tail;
    if (SYNC2_UNLIKELY(q->elemSize != 16u))
        return sync2_queue_push_var_unlock(q, data, c, tail, depth);
    memcpy(q->buffer + (size_t)tail * 16u, data, 16u);
    if (SYNC2_UNLIKELY(++tail >= depth)) tail = 0u;
    q->tail = tail;
    SYNC2_STORE_REL(&q->count, c + 1u);

    if (SYNC2_UNLIKELY(q->popWaiters))
        return sync2_queue_wake_pop_unlock(q);
    pthread_mutex_unlock(&q->mtx);
#endif

    return sync2_ok_after_call();
}

s32 cellSync2QueuePop(CellSync2Queue* queue, void* data,
                      u64 timeoutUsec)
{
    uint32_t d_ea = (uint32_t)(uintptr_t)data;
    if (!queue || !d_ea) return CELL_SYNC2_ERROR_NULL_POINTER;
    data = sync2_guest_ptr(d_ea);
    Sync2QueueInternal* q = (Sync2QueueInternal*)queue;
    if (SYNC2_UNLIKELY(!SYNC2_LOAD_ACQ(&q->initialized)))
        return CELL_SYNC2_ERROR_NOT_INITIALIZED;

#ifdef _WIN32
    EnterCriticalSection(&q->cs);
    u32 c = SYNC2_LOAD_REL(&q->count);
    if (SYNC2_UNLIKELY(c == 0u)) {
        s32 rc = sync2_queue_wait_not_empty(q, timeoutUsec);
        if (SYNC2_UNLIKELY(rc != CELL_OK)) return rc;
        c = SYNC2_LOAD_REL(&q->count);
    }

    const u32 depth    = q->depth;
    const u32 elemSize = q->elemSize;
    u32 head = q->head;
    if (SYNC2_UNLIKELY(elemSize != 16u))
        return sync2_queue_pop_var_unlock(q, data, c, head, depth);
    memcpy(data, q->buffer + (size_t)head * 16u, 16u);
    if (++head >= depth) head = 0u;
    q->head = head;
    SYNC2_STORE_REL(&q->count, c - 1u);

    if (SYNC2_UNLIKELY(q->pushWaiters))
        return sync2_queue_wake_push_unlock(q);
    LeaveCriticalSection(&q->cs);
#else
    pthread_mutex_lock(&q->mtx);
    u32 c = SYNC2_LOAD_REL(&q->count);
    if (SYNC2_UNLIKELY(c == 0u)) {
        s32 rc = sync2_queue_wait_not_empty(q, timeoutUsec);
        if (SYNC2_UNLIKELY(rc != CELL_OK)) return rc;
        c = SYNC2_LOAD_REL(&q->count);
    }

    const u32 depth    = q->depth;
    const u32 elemSize = q->elemSize;
    u32 head = q->head;
    if (SYNC2_UNLIKELY(elemSize != 16u))
        return sync2_queue_pop_var_unlock(q, data, c, head, depth);
    memcpy(data, q->buffer + (size_t)head * 16u, 16u);
    if (++head >= depth) head = 0u;
    q->head = head;
    SYNC2_STORE_REL(&q->count, c - 1u);

    if (SYNC2_UNLIKELY(q->pushWaiters))
        return sync2_queue_wake_push_unlock(q);
    pthread_mutex_unlock(&q->mtx);
#endif

    return CELL_OK;
}

s32 cellSync2QueueTryPop(CellSync2Queue* queue, void* data)
{
    uint32_t d_ea = (uint32_t)(uintptr_t)data;
    if (!queue || !d_ea) return CELL_SYNC2_ERROR_NULL_POINTER;
    data = sync2_guest_ptr(d_ea);
    Sync2QueueInternal* q = (Sync2QueueInternal*)queue;
    if (SYNC2_UNLIKELY(!SYNC2_LOAD_ACQ(&q->initialized)))
        return CELL_SYNC2_ERROR_NOT_INITIALIZED;

    if (SYNC2_UNLIKELY(SYNC2_LOAD_REL(&q->count) == 0u))
        return CELL_SYNC2_ERROR_EMPTY;

#ifdef _WIN32
    if (SYNC2_UNLIKELY(!TryEnterCriticalSection(&q->cs)))
        return CELL_SYNC2_ERROR_BUSY;

    u32 c = SYNC2_LOAD_REL(&q->count);
    if (SYNC2_UNLIKELY(c == 0u)) {
        LeaveCriticalSection(&q->cs);
        return CELL_SYNC2_ERROR_EMPTY;
    }

    const u32 depth = q->depth;
    u32 head = q->head;
    if (SYNC2_UNLIKELY(q->elemSize != 16u))
        return sync2_queue_pop_var_unlock(q, data, c, head, depth);
    memcpy(data, q->buffer + (size_t)head * 16u, 16u);
    if (SYNC2_UNLIKELY(++head >= depth)) head = 0u;
    q->head = head;
    SYNC2_STORE_REL(&q->count, c - 1u);

    if (SYNC2_UNLIKELY(q->pushWaiters))
        return sync2_queue_wake_push_unlock(q);
    LeaveCriticalSection(&q->cs);
#else
    if (SYNC2_UNLIKELY(pthread_mutex_trylock(&q->mtx) != 0))
        return CELL_SYNC2_ERROR_BUSY;

    u32 c = SYNC2_LOAD_REL(&q->count);
    if (SYNC2_UNLIKELY(c == 0u)) {
        pthread_mutex_unlock(&q->mtx);
        return CELL_SYNC2_ERROR_EMPTY;
    }

    const u32 depth = q->depth;
    u32 head = q->head;
    if (SYNC2_UNLIKELY(q->elemSize != 16u))
        return sync2_queue_pop_var_unlock(q, data, c, head, depth);
    memcpy(data, q->buffer + (size_t)head * 16u, 16u);
    if (SYNC2_UNLIKELY(++head >= depth)) head = 0u;
    q->head = head;
    SYNC2_STORE_REL(&q->count, c - 1u);

    if (SYNC2_UNLIKELY(q->pushWaiters))
        return sync2_queue_wake_push_unlock(q);
    pthread_mutex_unlock(&q->mtx);
#endif

    return sync2_ok_after_call();
}

s32 cellSync2QueueSize(const CellSync2Queue* queue, u32* size)
{
    if (!queue || !size) return CELL_SYNC2_ERROR_NULL_POINTER;
    const Sync2QueueInternal* q = (const Sync2QueueInternal*)queue;
    if (SYNC2_UNLIKELY(!SYNC2_LOAD_ACQ(&q->initialized)))
        return CELL_SYNC2_ERROR_NOT_INITIALIZED;

    vm_write32((u32)(uintptr_t)size, SYNC2_LOAD_ACQ(&q->count));
    return CELL_OK;
}
