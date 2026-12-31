/*
 * ps3recomp - cellSync HLE implementation
 *
 * SPU-safe synchronization primitives using C11 atomics.
 * On real PS3, these fit within SPU local store (128-byte aligned).
 * Here we use host atomics which are functionally equivalent.
 */

#include "cellSync.h"
#include <stdint.h>
#include "../../runtime/ppu/ppu_memory.h"   /* vm_base (guest mem) */
/* HLE args arrive as guest effective addresses (ps3_hle_call passes raw
 * guest register values); translate to host before dereferencing. */
#ifndef GUEST_PTR
#define GUEST_PTR(p, T) ((T)((p) ? (void*)(vm_base + (uint32_t)(uintptr_t)(p)) : (void*)0))
#endif
#include <stdio.h>
#include <stdlib.h>   /* getenv -- sync_trace(); pulled in transitively by windows.h, absent on POSIX */
#include <string.h>

/* Yield and CPU pause hints for spin-wait loops */
#ifdef _WIN32
#include <windows.h>
#define SYNC_YIELD() SwitchToThread()
#else
#include <sched.h>
#define SYNC_YIELD() sched_yield()
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#  include <intrin.h>
#  define SYNC_PAUSE()        _mm_pause()
#  define SYNC_LIKELY(x)      (x)
#  define SYNC_UNLIKELY(x)    (x)
#  define SYNC_NOINLINE       __declspec(noinline)
#  define sync_bswap32(v)     _byteswap_ulong((unsigned long)(v))
#  define sync_bswap64(v)     _byteswap_uint64((unsigned long long)(v))
#else
#  if defined(__x86_64__) || defined(__i386__)
#    define SYNC_PAUSE()      __builtin_ia32_pause()
#  elif defined(__aarch64__) || defined(__arm__)
#    define SYNC_PAUSE()      __asm__ __volatile__("yield" ::: "memory")
#  else
#    define SYNC_PAUSE()      ((void)0)
#  endif
#  define SYNC_LIKELY(x)      __builtin_expect(!!(x), 1)
#  define SYNC_UNLIKELY(x)    __builtin_expect(!!(x), 0)
#  define SYNC_NOINLINE       __attribute__((noinline))
static inline uint32_t sync_bswap32(uint32_t v)
{
    return __builtin_bswap32(v);
}
static inline uint64_t sync_bswap64(uint64_t v)
{
    return __builtin_bswap64(v);
}
#endif

/* Bounded exponential PAUSE backoff (Zen 2 SMT-friendly) before yielding. */
static inline void sync_backoff(unsigned* pause_cnt, unsigned* rounds)
{
    unsigned n = *pause_cnt;
    for (unsigned i = 0; i < n; i++)
        SYNC_PAUSE();
    if (n < 16u)
        *pause_cnt = n << 1;
    if (++(*rounds) >= 64u) {
        SYNC_YIELD();
        *rounds = 0u;
    }
}

/* =========================================================================
 * Mutex
 * =====================================================================*/

/* CellSyncMutex is a TICKET lock, not a 0/1 flag, and it lives in guest memory
 * that SPU code manipulates directly. Its 32-bit word is big-endian:
 *
 *     u16 m_freed;   // high half: tickets released
 *     u16 m_order;   // low  half: next ticket to hand out
 *
 * free  <=> m_freed == m_order.  Treating the word as a host-endian flag and
 * CAS-ing it from 0 means a mutex the SPU left at m_freed==m_order==1 reads as
 * 0x01000100 -- never zero -- and TryLock spins forever. Swap to interpret. */

/* ponytail: the sibling primitives below (barrier / rwlock) still assume
 * host-endian words. Same treatment when a title actually exercises them;
 * not fixed blind here. */

static atomic_int s_sync_trace = -1;
static SYNC_NOINLINE int sync_trace_init(void)
{
    const char* e = getenv("SYNC_TRACE");
    int val = e ? 1 : 0;
    atomic_store_explicit(&s_sync_trace, val, memory_order_relaxed);
    return val;
}
static inline int sync_trace(void)
{
    int v = atomic_load_explicit(&s_sync_trace, memory_order_relaxed);
    return SYNC_UNLIKELY(v < 0) ? sync_trace_init() : v;
}

#ifdef _WIN32
#define SYNC_TID() ((unsigned long)GetCurrentThreadId())
#else
#define SYNC_TID() ((unsigned long)0)
#endif

/* SYNC_WATCH=<hex ea>: log every HLE operation on that one mutex with its word
 * before the op, so a PPU re-initialise under an SPU waiter is visible. */
static atomic_int_fast64_t s_sync_watch = -2;
static SYNC_NOINLINE uint32_t sync_watch_init(void)
{
    const char* e = getenv("SYNC_WATCH");
    int64_t val = e ? (int64_t)strtoul(e, 0, 16) : -1;
    atomic_store_explicit(&s_sync_watch, val, memory_order_relaxed);
    return val < 0 ? 0u : (uint32_t)val;
}
static inline uint32_t sync_watch(void)
{
    int64_t v = atomic_load_explicit(&s_sync_watch, memory_order_relaxed);
    if (SYNC_UNLIKELY(v == -2))
        return sync_watch_init();
    return v < 0 ? 0u : (uint32_t)v;
}
static SYNC_NOINLINE void sync_watch_log(const char* op, uint32_t ea,
                                         CellSyncMutex* m)
{
    static atomic_int count = 0;
    if (atomic_fetch_add_explicit(&count, 1, memory_order_relaxed) < 400)
        fprintf(stderr, "[SYNCW] %s ea=0x%08X word=%08X tid=%lu\n", op, ea,
                sync_bswap32(atomic_load_explicit(&m->lock, memory_order_relaxed)),
                SYNC_TID());
}
#define SYNC_WATCH_LOG(op, ea, m) do { \
    uint32_t _w = sync_watch(); \
    if (SYNC_UNLIKELY((ea) && (ea) == _w)) \
        sync_watch_log((op), (ea), (m)); \
    } while (0)

/* Cold diagnostic helpers: keep the formatting/stdio code out of the hot
 * lock/unlock paths. */
static SYNC_NOINLINE void sync_trace_lock_log(uint32_t ea, unsigned ticket)
{
    fprintf(stderr, "[SYNC] LOCK    ea=0x%08X tid=%lu ticket=%u\n",
            ea, SYNC_TID(), ticket);
}
static SYNC_NOINLINE void sync_trace_trylock_log(uint32_t ea)
{
    fprintf(stderr, "[SYNC] TRYLOCK ea=0x%08X tid=%lu OK\n", ea, SYNC_TID());
}
static SYNC_NOINLINE void sync_trace_unlock_log(uint32_t ea)
{
    fprintf(stderr, "[SYNC] UNLOCK  ea=0x%08X tid=%lu\n", ea, SYNC_TID());
}

/* The mutex word is shared with SPU code that takes it with GETLLAR/PUTLLC.
 * A PUTLLC compares its snapshot and then copies the whole 128-byte line,
 * under the lock-line lock; a host CAS outside that lock can land between
 * the two and be overwritten -- a PPU unlock lost that way leaves m_freed one
 * short and the next SPU waiter spins forever (GH3: Havok's integrate task
 * on 0x110C1540, mid intro movie). Change the word the way ppu_stwcx32 does:
 * under this line's stripe lock, then tell any reserving SPU its line moved. */
extern void spu_lockline_lock_ea(uint32_t ea);
extern void spu_lockline_unlock_ea(uint32_t ea);
extern int  spu_coh_is_reserved(uint32_t ea);
extern void spu_coh_notify_write(uint32_t ea);

/* The stripe lock only has to serialize against an SPU PUTLLC on the line.
 * ppu_mem_coh_is_() is the inline bitmap probe the PPU store fast paths use:
 * a line no SPU ever reserved cannot be the target of a PUTLLC, so PPU-only
 * mutexes do a plain atomic CAS with no cross-TU lock/unlock calls. */
static SYNC_NOINLINE int sync_cas_coh_slow(CellSyncMutex* m, uint32_t ea,
                                           uint32_t* expected, uint32_t desired,
                                           int release_only)
{
    spu_lockline_lock_ea(ea);
    int ok = release_only
        ? atomic_compare_exchange_strong_explicit(
              &m->lock, expected, desired,
              memory_order_release, memory_order_relaxed)
        : atomic_compare_exchange_strong_explicit(
              &m->lock, expected, desired,
              memory_order_acq_rel, memory_order_relaxed);
    if (SYNC_UNLIKELY(ok && ppu_mem_coh_is_(ea)))
        spu_coh_notify_write(ea);
    spu_lockline_unlock_ea(ea);
    return ok;
}

static inline int sync_cas(CellSyncMutex* m, uint32_t ea, uint32_t* expected, uint32_t desired)
{
    if (SYNC_LIKELY(!ppu_mem_coh_is_(ea)))
        return atomic_compare_exchange_strong_explicit(
            &m->lock, expected, desired,
            memory_order_acq_rel, memory_order_relaxed);
    return sync_cas_coh_slow(m, ea, expected, desired, 0);
}

/* Unlock only needs release ordering; a failed CAS does not read protected data. */
static inline int sync_cas_release(CellSyncMutex* m, uint32_t ea,
                                   uint32_t* expected, uint32_t desired)
{
    if (SYNC_LIKELY(!ppu_mem_coh_is_(ea)))
        return atomic_compare_exchange_strong_explicit(
            &m->lock, expected, desired,
            memory_order_release, memory_order_relaxed);
    return sync_cas_coh_slow(m, ea, expected, desired, 1);
}

s32 cellSyncMutexInitialize(CellSyncMutex* mutex)
{
    unsigned int _ea = (unsigned int)(uintptr_t)mutex;
    mutex = GUEST_PTR(mutex, CellSyncMutex*);
    if (!mutex)
        return CELL_SYNC_ERROR_NULL_POINTER;

    SYNC_WATCH_LOG("INIT", _ea, mutex);
    if (SYNC_LIKELY(!ppu_mem_coh_is_(_ea))) {
        atomic_store_explicit(&mutex->lock, 0u, memory_order_release);   /* m_freed = m_order = 0 -> free */
        return CELL_OK;
    }
    spu_lockline_lock_ea(_ea);
    atomic_store_explicit(&mutex->lock, 0u, memory_order_release);
    if (SYNC_UNLIKELY(ppu_mem_coh_is_(_ea)))
        spu_coh_notify_write(_ea);
    spu_lockline_unlock_ea(_ea);
    return CELL_OK;
}

s32 cellSyncMutexLock(CellSyncMutex* mutex)
{
    unsigned int _ea = (unsigned int)(uintptr_t)mutex;
    mutex = GUEST_PTR(mutex, CellSyncMutex*);
    if (!mutex)
        return CELL_SYNC_ERROR_NULL_POINTER;
    SYNC_WATCH_LOG("LOCK", _ea, mutex);

    /* Take a ticket. */
    uint32_t raw = atomic_load_explicit(&mutex->lock, memory_order_relaxed);
    uint16_t ticket, freed;
    unsigned pause_cnt = 1u, rounds = 0u;
    for (;;) {
        uint32_t g = sync_bswap32(raw);
        ticket = (uint16_t)g;                       /* m_order */
        freed  = (uint16_t)(g >> 16);               /* m_freed */
        uint32_t ng = (g & 0xFFFF0000u) | (uint16_t)(ticket + 1u);
        if (SYNC_LIKELY(sync_cas(mutex, _ea, &raw, sync_bswap32(ng))))
            break;
        /* Failed CAS already wrote the observed word back into raw. */
        sync_backoff(&pause_cnt, &rounds);
    }
    /* Fast path: mutex was free when our acq_rel CAS took the ticket. */
    if (SYNC_LIKELY(freed == ticket)) {
        if (SYNC_UNLIKELY(sync_trace()))
            sync_trace_lock_log(_ea, ticket);
        return CELL_OK;
    }
    /* Wait until our ticket is served (relaxed spin; acquire once served).
     * Compare the raw word's freed half directly: byteswapping the ticket
     * once keeps bswap out of the spin loop. */
    pause_cnt = 1u;
    rounds = 0u;
    const uint16_t ticket_be = (uint16_t)(sync_bswap32((uint32_t)ticket) >> 16);
    for (;;) {
        uint32_t raw_w = atomic_load_explicit(&mutex->lock, memory_order_relaxed);
        if ((uint16_t)raw_w == ticket_be) {
            atomic_thread_fence(memory_order_acquire);
            if (SYNC_UNLIKELY(sync_trace()))
                sync_trace_lock_log(_ea, ticket);
            return CELL_OK;
        }
        sync_backoff(&pause_cnt, &rounds);
    }
}

s32 cellSyncMutexTryLock(CellSyncMutex* mutex)
{
    unsigned int _ea = (unsigned int)(uintptr_t)mutex;
    mutex = GUEST_PTR(mutex, CellSyncMutex*);
    if (!mutex)
        return CELL_SYNC_ERROR_NULL_POINTER;
    SYNC_WATCH_LOG("TRYLOCK", _ea, mutex);

    uint32_t raw = atomic_load_explicit(&mutex->lock, memory_order_relaxed);
    /* freed/order are the two halves of the guest word, so bswap32 preserves
     * their equality; reject a held mutex before swapping. */
    if ((uint16_t)(raw >> 16) != (uint16_t)raw)      /* someone holds it */
        return CELL_SYNC_ERROR_BUSY;

    uint32_t g  = sync_bswap32(raw);
    uint32_t ng = (g & 0xFFFF0000u) | (uint16_t)(g + 1u);
    if (sync_cas(mutex, _ea, &raw, sync_bswap32(ng))) {
        if (SYNC_UNLIKELY(sync_trace()))
            sync_trace_trylock_log(_ea);
        return CELL_OK;
    }
    return CELL_SYNC_ERROR_BUSY;                    /* lost the race */
}

s32 cellSyncMutexUnlock(CellSyncMutex* mutex)
{
    unsigned int _ea = (unsigned int)(uintptr_t)mutex;
    mutex = GUEST_PTR(mutex, CellSyncMutex*);
    if (!mutex)
        return CELL_SYNC_ERROR_NULL_POINTER;
    SYNC_WATCH_LOG("UNLOCK", _ea, mutex);

    if (SYNC_UNLIKELY(sync_trace()))
        sync_trace_unlock_log(_ea);

    uint32_t raw = atomic_load_explicit(&mutex->lock, memory_order_relaxed);
    unsigned pause_cnt = 1u, rounds = 0u;
    for (;;) {                                      /* m_freed++ */
        uint32_t g  = sync_bswap32(raw);
        uint32_t ng = ((uint32_t)(uint16_t)((g >> 16) + 1u) << 16) | (uint16_t)g;
        if (SYNC_LIKELY(sync_cas_release(mutex, _ea, &raw, sync_bswap32(ng))))
            return CELL_OK;
        /* Failed CAS already wrote the observed word back into raw. */
        sync_backoff(&pause_cnt, &rounds);
    }
}

/* =========================================================================
 * Barrier
 * =====================================================================*/

s32 cellSyncBarrierInitialize(CellSyncBarrier* barrier, u16 totalCount)
{
    barrier = GUEST_PTR(barrier, CellSyncBarrier*);
    if (!barrier)
        return CELL_SYNC_ERROR_NULL_POINTER;

    if (totalCount == 0)
        return CELL_SYNC_ERROR_INVAL;

    atomic_store_explicit(&barrier->arrived, 0u, memory_order_relaxed);
    barrier->total = totalCount;
    atomic_store_explicit(&barrier->phase, 0u, memory_order_release);

    return CELL_OK;
}

s32 cellSyncBarrierNotify(CellSyncBarrier* barrier)
{
    barrier = GUEST_PTR(barrier, CellSyncBarrier*);
    if (!barrier)
        return CELL_SYNC_ERROR_NULL_POINTER;

    const u32 total = barrier->total;
    /* A one-participant barrier never has an arrival to record: phase++
     * alone releases and resets it (arrived is already 0). */
    if (SYNC_UNLIKELY(total == 1u)) {
        atomic_fetch_add_explicit(&barrier->phase, 1u, memory_order_acq_rel);
        return CELL_OK;
    }

    unsigned int old_arrived = atomic_fetch_add_explicit(&barrier->arrived, 1u, memory_order_acq_rel);

    /* If we're the last to arrive, reset and advance the phase */
    if (SYNC_UNLIKELY(old_arrived + 1u >= total)) {
        atomic_store_explicit(&barrier->arrived, 0u, memory_order_release);
        atomic_fetch_add_explicit(&barrier->phase, 1u, memory_order_acq_rel);
    }

    return CELL_OK;
}

s32 cellSyncBarrierTryNotify(CellSyncBarrier* barrier)
{
    /* Same as notify for this implementation. Forward the GUEST pointer as it
     * arrived -- cellSyncBarrierNotify translates it, and translating here too
     * added vm_base twice. */
    return cellSyncBarrierNotify(barrier);
}

s32 cellSyncBarrierWait(CellSyncBarrier* barrier)
{
    barrier = GUEST_PTR(barrier, CellSyncBarrier*);
    if (!barrier)
        return CELL_SYNC_ERROR_NULL_POINTER;

    unsigned int phase = atomic_load_explicit(&barrier->phase, memory_order_acquire);
    unsigned pause_cnt = 1u, rounds = 0u;

    /* Wait until the phase changes (all have arrived); acquire once it does. */
    while (atomic_load_explicit(&barrier->phase, memory_order_relaxed) == phase)
        sync_backoff(&pause_cnt, &rounds);
    atomic_thread_fence(memory_order_acquire);

    return CELL_OK;
}

s32 cellSyncBarrierTryWait(CellSyncBarrier* barrier)
{
    barrier = GUEST_PTR(barrier, CellSyncBarrier*);
    if (!barrier)
        return CELL_SYNC_ERROR_NULL_POINTER;

    /* Check if all have arrived (count == 0 means reset happened) */
    if (atomic_load_explicit(&barrier->arrived, memory_order_acquire) != 0u)
        return CELL_SYNC_ERROR_BUSY;

    return CELL_OK;
}

/* =========================================================================
 * Reader-Writer Memory
 * =====================================================================*/

s32 cellSyncRwmInitialize(CellSyncRwm* rwm, void* buffer, u32 size)
{
    rwm = GUEST_PTR(rwm, CellSyncRwm*);
    buffer = GUEST_PTR(buffer, void*);
    if (!rwm || !buffer)
        return CELL_SYNC_ERROR_NULL_POINTER;

    if (size == 0)
        return CELL_SYNC_ERROR_INVAL;

    atomic_store_explicit(&rwm->readers, 0, memory_order_relaxed);
    rwm->size = size;
    rwm->buffer = buffer;
    atomic_store_explicit(&rwm->writer, 0u, memory_order_release);

    return CELL_OK;
}

s32 cellSyncRwmRead(CellSyncRwm* rwm, void* dst)
{
    rwm = GUEST_PTR(rwm, CellSyncRwm*);
    dst = GUEST_PTR(dst, void*);
    if (!rwm || !dst)
        return CELL_SYNC_ERROR_NULL_POINTER;

    unsigned pause_cnt = 1u, rounds = 0u;

    /* Wait until no writer is active (relaxed spin, no RFO traffic) */
    while (SYNC_UNLIKELY(atomic_load_explicit(&rwm->writer, memory_order_relaxed) != 0u))
        sync_backoff(&pause_cnt, &rounds);

    /* Dekker entry pair: seq_cst readers++ vs seq_cst writer load. */
    atomic_fetch_add_explicit(&rwm->readers, 1, memory_order_seq_cst);

    while (SYNC_UNLIKELY(atomic_load_explicit(&rwm->writer, memory_order_seq_cst) != 0u)) {
        atomic_fetch_sub_explicit(&rwm->readers, 1, memory_order_release);
        while (atomic_load_explicit(&rwm->writer, memory_order_relaxed) != 0u)
            sync_backoff(&pause_cnt, &rounds);
        atomic_fetch_add_explicit(&rwm->readers, 1, memory_order_seq_cst);
    }

    const u32 sz = rwm->size;
    memcpy(dst, rwm->buffer, sz);
    atomic_fetch_sub_explicit(&rwm->readers, 1, memory_order_release);

    return CELL_OK;
}

s32 cellSyncRwmTryRead(CellSyncRwm* rwm, void* dst)
{
    rwm = GUEST_PTR(rwm, CellSyncRwm*);
    dst = GUEST_PTR(dst, void*);
    if (!rwm || !dst)
        return CELL_SYNC_ERROR_NULL_POINTER;

    if (SYNC_UNLIKELY(atomic_load_explicit(&rwm->writer, memory_order_relaxed) != 0u))
        return CELL_SYNC_ERROR_BUSY;

    atomic_fetch_add_explicit(&rwm->readers, 1, memory_order_seq_cst);

    if (SYNC_UNLIKELY(atomic_load_explicit(&rwm->writer, memory_order_seq_cst) != 0u)) {
        atomic_fetch_sub_explicit(&rwm->readers, 1, memory_order_release);
        return CELL_SYNC_ERROR_BUSY;
    }

    const u32 sz = rwm->size;
    memcpy(dst, rwm->buffer, sz);
    atomic_fetch_sub_explicit(&rwm->readers, 1, memory_order_release);

    return CELL_OK;
}

s32 cellSyncRwmWrite(CellSyncRwm* rwm, const void* src)
{
    rwm = GUEST_PTR(rwm, CellSyncRwm*);
    src = GUEST_PTR(src, const void*);
    if (!rwm || !src)
        return CELL_SYNC_ERROR_NULL_POINTER;

    unsigned pause_cnt = 1u, rounds = 0u;

    /* Acquire write lock (TTAS + Dekker seq_cst CAS) */
    for (;;) {
        if (SYNC_LIKELY(atomic_load_explicit(&rwm->writer, memory_order_relaxed) == 0u)) {
            unsigned int expected = 0u;
            if (SYNC_LIKELY(atomic_compare_exchange_weak_explicit(
                    &rwm->writer, &expected, 1u,
                    memory_order_seq_cst, memory_order_relaxed)))
                break;
        }
        sync_backoff(&pause_cnt, &rounds);
    }

    /* Wait for all readers to finish.  The first seq_cst check completes the
     * Dekker pair with RwmRead; the spin is relaxed and acquires once the
     * reader count reaches zero. */
    if (SYNC_UNLIKELY(atomic_load_explicit(&rwm->readers, memory_order_seq_cst) > 0)) {
        pause_cnt = 1u;
        rounds = 0u;
        while (atomic_load_explicit(&rwm->readers, memory_order_relaxed) > 0)
            sync_backoff(&pause_cnt, &rounds);
        atomic_thread_fence(memory_order_acquire);
    }

    const u32 sz = rwm->size;
    memcpy(rwm->buffer, src, sz);
    atomic_store_explicit(&rwm->writer, 0u, memory_order_release);

    return CELL_OK;
}

s32 cellSyncRwmTryWrite(CellSyncRwm* rwm, const void* src)
{
    rwm = GUEST_PTR(rwm, CellSyncRwm*);
    src = GUEST_PTR(src, const void*);
    if (!rwm || !src)
        return CELL_SYNC_ERROR_NULL_POINTER;

    if (SYNC_UNLIKELY(atomic_load_explicit(&rwm->writer, memory_order_relaxed) != 0u))
        return CELL_SYNC_ERROR_BUSY;

    unsigned int expected = 0u;
    if (!atomic_compare_exchange_strong_explicit(
            &rwm->writer, &expected, 1u,
            memory_order_seq_cst, memory_order_relaxed))
        return CELL_SYNC_ERROR_BUSY;

    if (atomic_load_explicit(&rwm->readers, memory_order_seq_cst) > 0) {
        atomic_store_explicit(&rwm->writer, 0u, memory_order_release);
        return CELL_SYNC_ERROR_BUSY;
    }

    const u32 sz = rwm->size;
    memcpy(rwm->buffer, src, sz);
    atomic_store_explicit(&rwm->writer, 0u, memory_order_release);

    return CELL_OK;
}

/* =========================================================================
 * Bounded Queue
 *
 * CellSyncQueue lives in guest memory and SPU code (Sony's SPU-side libsync)
 * pushes into it with GETLLAR/PUTLLC on the same words, so the HLE has to use
 * the real big-endian layout -- an invented host struct means the SPU reads
 * size=0 and a garbage buffer pointer, and its pushes never reach the PPU.
 * GH3's job completions arrive exactly this way. Layout (32 bytes, 32-byte aligned):
 *
 *   +0x00 u32  _pop:8  | next:24     next = slot the next push writes
 *   +0x04 u32  _push:8 | count:24    _pop/_push = op-in-progress flags
 *   +0x08 u32  size                  element size in bytes
 *   +0x0C u32  depth
 *   +0x10 u64  buffer                guest EA
 *
 * Since q is 32-byte aligned, the entire struct sits in one 128-byte lock line,
 * so ctrl updates run under spu_lockline_lock_ea(q) and notify only that line.
 * =====================================================================*/

static inline void queue_spinlock_acquire(atomic_uint* lock)
{
    if (SYNC_LIKELY(atomic_load_explicit(lock, memory_order_relaxed) == 0u)) {
        unsigned int expected = 0u;
        if (SYNC_LIKELY(atomic_compare_exchange_weak_explicit(
                lock, &expected, 1u,
                memory_order_acquire, memory_order_relaxed)))
            return;
    }
    unsigned pause_cnt = 1u, rounds = 0u;
    for (;;) {
        while (atomic_load_explicit(lock, memory_order_relaxed) != 0u)
            sync_backoff(&pause_cnt, &rounds);
        unsigned int expected = 0u;
        if (SYNC_LIKELY(atomic_compare_exchange_weak_explicit(
                lock, &expected, 1u,
                memory_order_acquire, memory_order_relaxed)))
            return;
        sync_backoff(&pause_cnt, &rounds);
    }
}

static inline void queue_spinlock_release(atomic_uint* lock)
{
    atomic_store_explicit(lock, 0u, memory_order_release);
}

static inline int queue_spinlock_try_acquire(atomic_uint* lock)
{
    if (SYNC_UNLIKELY(atomic_load_explicit(lock, memory_order_relaxed) != 0u))
        return 0;
    unsigned int expected = 0u;
    return atomic_compare_exchange_strong_explicit(
        lock, &expected, 1u, memory_order_acquire, memory_order_relaxed);
}

static atomic_int s_sq_trace = -1;
static SYNC_NOINLINE int sq_trace_init(void)
{
    int val = getenv("SYNC_QTRACE") ? 1 : 0;
    atomic_store_explicit(&s_sq_trace, val, memory_order_relaxed);
    return val;
}
static inline int sq_trace(void)
{
    int v = atomic_load_explicit(&s_sq_trace, memory_order_relaxed);
    return SYNC_UNLIKELY(v < 0) ? sq_trace_init() : v;
}

/* The two control words are adjacent in one guest line; load/store them as
 * one big-endian u64: (x0 << 32) | x4. Saves a load, a bswap and (for the
 * write side) a store on every queue operation. */
static inline uint64_t sq_load_be64(uint32_t ea, memory_order ord)
{
    return sync_bswap64(atomic_load_explicit((_Atomic(uint64_t)*)vm_ptr64(ea), ord));
}

static inline void sq_store_be64(uint32_t ea, uint64_t val, memory_order ord)
{
    atomic_store_explicit((_Atomic(uint64_t)*)vm_ptr64(ea), sync_bswap64(val), ord);
}

/* Apply op to ctrl atomically; op returns 0 to leave ctrl untouched. */
typedef int (*sq_op)(uint32_t* x0, uint32_t* x4, uint32_t depth, uint32_t* pos);

static inline int sq_can_push(uint32_t q, uint32_t depth)
{
    uint64_t ctrl = sq_load_be64(q, memory_order_relaxed);
    uint32_t x0 = (uint32_t)(ctrl >> 32), x4 = (uint32_t)ctrl;
    uint32_t pop = x0 >> 24, count = x4 & 0xFFFFFFu, push = x4 >> 24;
    return !(push || count + pop >= depth);
}

static inline int sq_can_pop(uint32_t q)
{
    uint64_t ctrl = sq_load_be64(q, memory_order_relaxed);
    uint32_t x0 = (uint32_t)(ctrl >> 32), x4 = (uint32_t)ctrl;
    uint32_t pop = x0 >> 24, count = x4 & 0xFFFFFFu, push = x4 >> 24;
    return !(pop || count <= push);
}

static inline int sq_can_clear(uint32_t q)
{
    uint64_t ctrl = sq_load_be64(q, memory_order_relaxed);
    uint32_t x0 = (uint32_t)(ctrl >> 32), x4 = (uint32_t)ctrl;
    return !((x0 >> 24) || (x4 >> 24));
}

static SYNC_NOINLINE void sq_trace_init_log(uint32_t q, uint32_t b,
                                            u32 size, u32 depth)
{
    fprintf(stderr, "[SYNCQ] init q=0x%08X buf=0x%08X size=%u depth=%u\n",
            q, b, size, depth);
}
static SYNC_NOINLINE void sq_trace_push_log(uint32_t q, uint32_t pos)
{
    fprintf(stderr, "[SYNCQ] push q=0x%08X pos=%u\n", q, pos);
}
static SYNC_NOINLINE void sq_trace_take_log(const char* op, uint32_t q, uint32_t pos)
{
    fprintf(stderr, "[SYNCQ] %s q=0x%08X pos=%u\n", op, q, pos);
}

static inline int sq_apply_depth(uint32_t q, uint32_t depth, sq_op op, uint32_t* pos)
{
    /* PPU-only queue control line: an atomic 64-bit CAS is enough; the
     * stripe lock is only needed to serialize against an SPU PUTLLC. */
    if (SYNC_LIKELY(!ppu_mem_coh_is_(q))) {
        _Atomic(uint64_t)* ctrlp = (_Atomic(uint64_t)*)vm_ptr64(q);
        uint64_t raw = atomic_load_explicit(ctrlp, memory_order_acquire);
        for (;;) {
            uint64_t ctrl = sync_bswap64(raw);
            uint32_t x0 = (uint32_t)(ctrl >> 32), x4 = (uint32_t)ctrl;
            if (!op(&x0, &x4, depth, pos))
                return 0;
            uint64_t nraw = sync_bswap64(((uint64_t)x0 << 32) | x4);
            if (SYNC_LIKELY(atomic_compare_exchange_weak_explicit(
                    ctrlp, &raw, nraw,
                    memory_order_acq_rel, memory_order_acquire)))
                return 1;
            SYNC_PAUSE();
        }
    }
    spu_lockline_lock_ea(q);
    uint64_t ctrl = sq_load_be64(q, memory_order_acquire);
    uint32_t x0 = (uint32_t)(ctrl >> 32), x4 = (uint32_t)ctrl;
    int ok = op(&x0, &x4, depth, pos);
    if (ok) {
        sq_store_be64(q, ((uint64_t)x0 << 32) | x4, memory_order_release);
        if (SYNC_UNLIKELY(ppu_mem_coh_is_(q)))
            spu_coh_notify_write(q);
    }
    spu_lockline_unlock_ea(q);
    return ok;
}

/* Clear _push (off=4) or _pop (off=0) flag word. The guest flag is the high
 * byte of its big-endian u32, i.e. the low byte of the host word, so no
 * byteswap is needed. PPU-only lines clear it with one 64-bit RMW that cannot
 * race the 64-bit CAS above. */
static inline void sq_clear_flag_word(uint32_t q, uint32_t off)
{
    if (SYNC_LIKELY(!ppu_mem_coh_is_(q))) {
        uint64_t mask = (off == 0u) ? 0xFFFFFFFFFFFFFF00ull
                                    : 0xFFFFFF00FFFFFFFFull;
        atomic_fetch_and_explicit((_Atomic(uint64_t)*)vm_ptr64(q), mask,
                                  memory_order_release);
        return;
    }
    spu_lockline_lock_ea(q);
    _Atomic(uint32_t)* p = (_Atomic(uint32_t)*)vm_ptr32(q + off);
    uint32_t w = atomic_load_explicit(p, memory_order_relaxed);
    atomic_store_explicit(p, w & 0xFFFFFF00u, memory_order_release);
    if (SYNC_UNLIKELY(ppu_mem_coh_is_(q)))
        spu_coh_notify_write(q);
    spu_lockline_unlock_ea(q);
}

static inline void sq_clear_both(uint32_t q)
{
    if (SYNC_LIKELY(!ppu_mem_coh_is_(q))) {
        atomic_store_explicit((_Atomic(uint64_t)*)vm_ptr64(q), 0ull,
                              memory_order_release);
        return;
    }
    spu_lockline_lock_ea(q);
    sq_store_be64(q, 0ull, memory_order_release);
    if (SYNC_UNLIKELY(ppu_mem_coh_is_(q)))
        spu_coh_notify_write(q);
    spu_lockline_unlock_ea(q);
}

static inline uint32_t sq_wrap_sub(uint32_t next, uint32_t depth, uint32_t count)
{
    uint32_t idx = next + depth - count;
    if (idx >= depth)
        idx = SYNC_LIKELY(idx < (depth << 1)) ? (idx - depth) : (idx % depth);
    return idx;
}

static inline int sq_push_begin(uint32_t* x0, uint32_t* x4, uint32_t depth, uint32_t* pos)
{
    uint32_t next = *x0 & 0xFFFFFFu, pop = *x0 >> 24;
    uint32_t count = *x4 & 0xFFFFFFu, push = *x4 >> 24;
    if (push || count + pop >= depth) return 0;
    *pos = next;
    next = (next + 1u != depth) ? (next + 1u) : 0u;
    *x0 = (pop << 24) | next;
    *x4 = (1u << 24) | (count + 1u);
    return 1;
}

static inline int sq_pop_begin(uint32_t* x0, uint32_t* x4, uint32_t depth, uint32_t* pos)
{
    uint32_t next = *x0 & 0xFFFFFFu, pop = *x0 >> 24;
    uint32_t count = *x4 & 0xFFFFFFu, push = *x4 >> 24;
    if (pop || count <= push) return 0;
    *pos = sq_wrap_sub(next, depth, count);
    *x0 = (1u << 24) | next;
    *x4 = (push << 24) | (count - 1u);
    return 1;
}

static inline int sq_peek_begin(uint32_t* x0, uint32_t* x4, uint32_t depth, uint32_t* pos)
{
    uint32_t next = *x0 & 0xFFFFFFu, pop = *x0 >> 24;
    uint32_t count = *x4 & 0xFFFFFFu, push = *x4 >> 24;
    if (pop || count <= push) return 0;
    *pos = sq_wrap_sub(next, depth, count);
    *x0 = (1u << 24) | next;
    return 1;
}

/* One-pass clear: wait until neither a push nor a pop is in progress, then
 * zero both control words together (same final state as the old three-lock
 * _pop flag / _push flag / both-clear sequence). */
static inline int sq_clear_all(uint32_t* x0, uint32_t* x4, uint32_t d, uint32_t* p)
{
    (void)d; (void)p;
    if (((*x0) >> 24) || ((*x4) >> 24)) return 0;
    *x0 = 0u;
    *x4 = 0u;
    return 1;
}

static inline void sq_copy_elem_to_vm(uint32_t dst_ea, const uint8_t* src, uint32_t n)
{
    if (SYNC_LIKELY(n == 16u))
        vm_memcpy_to(dst_ea, src, 16u);
    else
        vm_memcpy_to(dst_ea, src, n);
}

s32 cellSyncQueueInitialize(CellSyncQueue* queue, void* buffer,
                            u32 size, u32 depth)
{
    uint32_t q = (uint32_t)(uintptr_t)queue, b = (uint32_t)(uintptr_t)buffer;
    if (!q) return CELL_SYNC_ERROR_NULL_POINTER;
    if (size && !b) return CELL_SYNC_ERROR_NULL_POINTER;
    if (!depth || size % 16) return CELL_SYNC_ERROR_INVAL;
    if (q % 32 || b % 16) return CELL_SYNC_ERROR_ALIGN;

    vm_write32(q + 0x08, size);
    vm_write32(q + 0x0C, depth);
    vm_write64(q + 0x10, b);
    vm_write64(q + 0x18, 0);
    sq_clear_both(q);
    if (SYNC_UNLIKELY(sq_trace()))
        sq_trace_init_log(q, b, size, depth);
    return CELL_OK;
}

s32 cellSyncQueueTryPush(CellSyncQueue* queue, const void* data)
{
    uint32_t q = (uint32_t)(uintptr_t)queue, d = (uint32_t)(uintptr_t)data;
    if (!q || !d) return CELL_SYNC_ERROR_NULL_POINTER;
    uint32_t depth = vm_read32(q + 0x0C);
    if (!sq_can_push(q, depth)) return CELL_SYNC_ERROR_BUSY;
    uint32_t pos;
    if (!sq_apply_depth(q, depth, sq_push_begin, &pos)) return CELL_SYNC_ERROR_BUSY;
    uint32_t n = vm_read32(q + 0x08);
    uint32_t buf_ea = (uint32_t)vm_read64(q + 0x10);
    sq_copy_elem_to_vm(buf_ea + pos * n, vm_ptr8(d), n);
    sq_clear_flag_word(q, 4u);                      /* clear _push */
    if (SYNC_UNLIKELY(sq_trace()))
        sq_trace_push_log(q, pos);
    return CELL_OK;
}

s32 cellSyncQueuePush(CellSyncQueue* queue, const void* data)
{
    uint32_t q = (uint32_t)(uintptr_t)queue, d = (uint32_t)(uintptr_t)data;
    if (!q || !d) return CELL_SYNC_ERROR_NULL_POINTER;
    uint32_t depth = vm_read32(q + 0x0C);
    unsigned pause_cnt = 1u, rounds = 0u;
    for (;;) {
        uint32_t pos;
        if (SYNC_LIKELY(sq_apply_depth(q, depth, sq_push_begin, &pos))) {
            uint32_t n = vm_read32(q + 0x08);
            uint32_t buf_ea = (uint32_t)vm_read64(q + 0x10);
            sq_copy_elem_to_vm(buf_ea + pos * n, vm_ptr8(d), n);
            sq_clear_flag_word(q, 4u);              /* clear _push */
            if (SYNC_UNLIKELY(sq_trace()))
                sq_trace_push_log(q, pos);
            return CELL_OK;
        }
        /* Full or a slot is busy: poll the lock-free precheck before taking
         * the stripe lock again. */
        do {
            sync_backoff(&pause_cnt, &rounds);
        } while (!sq_can_push(q, depth));
    }
}

static inline s32 sq_take(CellSyncQueue* queue, void* data, sq_op op)
{
    uint32_t q = (uint32_t)(uintptr_t)queue, d = (uint32_t)(uintptr_t)data;
    if (!q || !d) return CELL_SYNC_ERROR_NULL_POINTER;
    if (!sq_can_pop(q)) return CELL_SYNC_ERROR_BUSY;
    uint32_t depth = vm_read32(q + 0x0C);
    uint32_t pos;
    if (!sq_apply_depth(q, depth, op, &pos)) return CELL_SYNC_ERROR_BUSY;
    uint32_t n = vm_read32(q + 0x08);
    uint32_t buf_ea = (uint32_t)vm_read64(q + 0x10);
    sq_copy_elem_to_vm(d, vm_ptr8(buf_ea + pos * n), n);
    sq_clear_flag_word(q, 0u);                      /* clear _pop */
    if (SYNC_UNLIKELY(sq_trace()))
        sq_trace_take_log(op == sq_pop_begin ? "pop " : "peek", q, pos);
    return CELL_OK;
}

static inline s32 sq_take_blocking(CellSyncQueue* queue, void* data, sq_op op)
{
    uint32_t q = (uint32_t)(uintptr_t)queue, d = (uint32_t)(uintptr_t)data;
    if (!q || !d) return CELL_SYNC_ERROR_NULL_POINTER;
    uint32_t depth = vm_read32(q + 0x0C);
    unsigned pause_cnt = 1u, rounds = 0u;
    for (;;) {
        uint32_t pos;
        if (SYNC_LIKELY(sq_apply_depth(q, depth, op, &pos))) {
            uint32_t n = vm_read32(q + 0x08);
            uint32_t buf_ea = (uint32_t)vm_read64(q + 0x10);
            sq_copy_elem_to_vm(d, vm_ptr8(buf_ea + pos * n), n);
            sq_clear_flag_word(q, 0u);              /* clear _pop */
            if (SYNC_UNLIKELY(sq_trace()))
                sq_trace_take_log(op == sq_pop_begin ? "pop " : "peek", q, pos);
            return CELL_OK;
        }
        /* Empty or a slot is busy: poll the lock-free precheck before taking
         * the stripe lock again. */
        do {
            sync_backoff(&pause_cnt, &rounds);
        } while (!sq_can_pop(q));
    }
}

s32 cellSyncQueueTryPop(CellSyncQueue* queue, void* data) { return sq_take(queue, data, sq_pop_begin); }

s32 cellSyncQueuePop(CellSyncQueue* queue, void* data) { return sq_take_blocking(queue, data, sq_pop_begin); }

s32 cellSyncQueuePeek(CellSyncQueue* queue, void* data) { return sq_take_blocking(queue, data, sq_peek_begin); }

s32 cellSyncQueueSize(CellSyncQueue* queue, u32* size)
{
    uint32_t q = (uint32_t)(uintptr_t)queue;
    size = GUEST_PTR(size, u32*);
    if (!q || !size) return CELL_SYNC_ERROR_NULL_POINTER;
    /* The count is the low 24 bits of the guest BE ctrl word (+4). Masking
     * the raw host word's _push byte leaves its count bytes already in BE
     * order, which is exactly what storing through the guest u32* needs. */
    uint32_t raw = atomic_load_explicit((_Atomic(uint32_t)*)vm_ptr32(q + 4u),
                                        memory_order_acquire);
    *size = raw & 0xFFFFFF00u;
    return CELL_OK;
}

s32 cellSyncQueueClear(CellSyncQueue* queue)
{
    uint32_t q = (uint32_t)(uintptr_t)queue, p;
    if (!q) return CELL_SYNC_ERROR_NULL_POINTER;
    unsigned pause_cnt = 1u, rounds = 0u;
    for (;;) {
        if (SYNC_LIKELY(sq_apply_depth(q, 0u, sq_clear_all, &p)))
            return CELL_OK;
        do {
            sync_backoff(&pause_cnt, &rounds);
        } while (!sq_can_clear(q));
    }
}

/* =========================================================================
 * Lock-Free Queue
 *
 * Uses queue->lock to preserve exact MPMC + Clear ABI semantics with
 * CellSyncLFQueue layout in cellSync.h, while avoiding redundant atomic RMWs
 * (count stored with release under lock), divisions, and recursive calls.
 * =====================================================================*/

static SYNC_NOINLINE void sync_trace_lfq_init_log(u32 size, u32 depth, u32 direction)
{
    printf("[cellSync] LFQueueInitialize(size=%u, depth=%u, dir=%u)\n",
           size, depth, direction);
}

s32 cellSyncLFQueueInitialize(CellSyncLFQueue* queue, void* buffer,
                               u32 size, u32 depth, u32 direction,
                               void* eaSignal)
{
    queue = GUEST_PTR(queue, CellSyncLFQueue*);
    buffer = GUEST_PTR(buffer, void*);
    eaSignal = GUEST_PTR(eaSignal, void*);
    (void)eaSignal;

    if (!queue || !buffer)
        return CELL_SYNC_ERROR_NULL_POINTER;

    if (size == 0 || depth == 0)
        return CELL_SYNC_ERROR_INVAL;

    atomic_store_explicit(&queue->head, 0u, memory_order_relaxed);
    atomic_store_explicit(&queue->tail, 0u, memory_order_relaxed);
    atomic_store_explicit(&queue->count, 0u, memory_order_relaxed);
    queue->depth = depth;
    queue->elemSize = size;
    queue->buffer = (u8*)buffer;
    queue->direction = direction;
    atomic_store_explicit(&queue->lock, 0u, memory_order_release);

    memset(buffer, 0, (size_t)size * depth);

    if (SYNC_UNLIKELY(sync_trace()))
        sync_trace_lfq_init_log(size, depth, direction);
    return CELL_OK;
}

s32 cellSyncLFQueuePush(CellSyncLFQueue* queue, const void* data)
{
    queue = GUEST_PTR(queue, CellSyncLFQueue*);
    data = GUEST_PTR(data, const void*);
    if (!queue || !data)
        return CELL_SYNC_ERROR_NULL_POINTER;

    const u32 depth    = queue->depth;
    const u32 elemSize = queue->elemSize;
    u8* const buf      = queue->buffer;
    unsigned pause_cnt = 1u, rounds = 0u;

    for (;;) {
        queue_spinlock_acquire(&queue->lock);
        u32 c = atomic_load_explicit(&queue->count, memory_order_relaxed);
        if (SYNC_LIKELY(c < depth)) {
            u32 tail = atomic_load_explicit(&queue->tail, memory_order_relaxed);
            u8* dst = buf + (size_t)tail * elemSize;
            if (SYNC_LIKELY(elemSize == 16u))
                memcpy(dst, data, 16u);
            else
                memcpy(dst, data, elemSize);
            if (++tail >= depth) tail = 0u;
            atomic_store_explicit(&queue->tail, tail, memory_order_relaxed);
            atomic_store_explicit(&queue->count, c + 1u, memory_order_release);
            queue_spinlock_release(&queue->lock);
            return CELL_OK;
        }
        queue_spinlock_release(&queue->lock);
        /* Full: poll the lock-free count before taking the spinlock again. */
        do {
            sync_backoff(&pause_cnt, &rounds);
        } while (atomic_load_explicit(&queue->count, memory_order_relaxed) >= depth);
    }
}

s32 cellSyncLFQueueTryPush(CellSyncLFQueue* queue, const void* data)
{
    queue = GUEST_PTR(queue, CellSyncLFQueue*);
    data = GUEST_PTR(data, const void*);
    if (!queue || !data)
        return CELL_SYNC_ERROR_NULL_POINTER;

    const u32 depth = queue->depth;
    if (atomic_load_explicit(&queue->count, memory_order_relaxed) >= depth)
        return CELL_SYNC_ERROR_OVERFLOW;

    if (SYNC_UNLIKELY(!queue_spinlock_try_acquire(&queue->lock)))
        return CELL_SYNC_ERROR_BUSY;

    u32 c = atomic_load_explicit(&queue->count, memory_order_relaxed);
    if (SYNC_UNLIKELY(c >= depth)) {
        queue_spinlock_release(&queue->lock);
        return CELL_SYNC_ERROR_OVERFLOW;
    }

    const u32 elemSize = queue->elemSize;
    u32 tail = atomic_load_explicit(&queue->tail, memory_order_relaxed);
    u8* dst = queue->buffer + (size_t)tail * elemSize;
    if (SYNC_LIKELY(elemSize == 16u))
        memcpy(dst, data, 16u);
    else
        memcpy(dst, data, elemSize);
    if (++tail >= depth) tail = 0u;
    atomic_store_explicit(&queue->tail, tail, memory_order_relaxed);
    atomic_store_explicit(&queue->count, c + 1u, memory_order_release);

    queue_spinlock_release(&queue->lock);
    return CELL_OK;
}

s32 cellSyncLFQueuePop(CellSyncLFQueue* queue, void* data)
{
    queue = GUEST_PTR(queue, CellSyncLFQueue*);
    data = GUEST_PTR(data, void*);
    if (!queue || !data)
        return CELL_SYNC_ERROR_NULL_POINTER;

    const u32 depth    = queue->depth;
    const u32 elemSize = queue->elemSize;
    u8* const buf      = queue->buffer;
    unsigned pause_cnt = 1u, rounds = 0u;

    for (;;) {
        queue_spinlock_acquire(&queue->lock);
        u32 c = atomic_load_explicit(&queue->count, memory_order_relaxed);
        if (SYNC_LIKELY(c != 0u)) {
            u32 head = atomic_load_explicit(&queue->head, memory_order_relaxed);
            const u8* src = buf + (size_t)head * elemSize;
            if (SYNC_LIKELY(elemSize == 16u))
                memcpy(data, src, 16u);
            else
                memcpy(data, src, elemSize);
            if (++head >= depth) head = 0u;
            atomic_store_explicit(&queue->head, head, memory_order_relaxed);
            atomic_store_explicit(&queue->count, c - 1u, memory_order_release);
            queue_spinlock_release(&queue->lock);
            return CELL_OK;
        }
        queue_spinlock_release(&queue->lock);
        /* Empty: poll the lock-free count before taking the spinlock again. */
        do {
            sync_backoff(&pause_cnt, &rounds);
        } while (atomic_load_explicit(&queue->count, memory_order_relaxed) == 0u);
    }
}

s32 cellSyncLFQueueTryPop(CellSyncLFQueue* queue, void* data)
{
    queue = GUEST_PTR(queue, CellSyncLFQueue*);
    data = GUEST_PTR(data, void*);
    if (!queue || !data)
        return CELL_SYNC_ERROR_NULL_POINTER;

    if (atomic_load_explicit(&queue->count, memory_order_relaxed) == 0u)
        return CELL_SYNC_ERROR_EMPTY;

    if (SYNC_UNLIKELY(!queue_spinlock_try_acquire(&queue->lock)))
        return CELL_SYNC_ERROR_BUSY;

    u32 c = atomic_load_explicit(&queue->count, memory_order_relaxed);
    if (SYNC_UNLIKELY(c == 0u)) {
        queue_spinlock_release(&queue->lock);
        return CELL_SYNC_ERROR_EMPTY;
    }

    const u32 depth    = queue->depth;
    const u32 elemSize = queue->elemSize;
    u32 head = atomic_load_explicit(&queue->head, memory_order_relaxed);
    const u8* src = queue->buffer + (size_t)head * elemSize;
    if (SYNC_LIKELY(elemSize == 16u))
        memcpy(data, src, 16u);
    else
        memcpy(data, src, elemSize);
    if (++head >= depth) head = 0u;
    atomic_store_explicit(&queue->head, head, memory_order_relaxed);
    atomic_store_explicit(&queue->count, c - 1u, memory_order_release);

    queue_spinlock_release(&queue->lock);
    return CELL_OK;
}

s32 cellSyncLFQueueGetDirection(const CellSyncLFQueue* queue, u32* dir)
{
    queue = GUEST_PTR(queue, const CellSyncLFQueue*);
    dir = GUEST_PTR(dir, u32*);
    if (!queue || !dir)
        return CELL_SYNC_ERROR_NULL_POINTER;

    *dir = queue->direction;
    return CELL_OK;
}

s32 cellSyncLFQueueDepth(const CellSyncLFQueue* queue, u32* depth)
{
    queue = GUEST_PTR(queue, const CellSyncLFQueue*);
    depth = GUEST_PTR(depth, u32*);
    if (!queue || !depth)
        return CELL_SYNC_ERROR_NULL_POINTER;

    *depth = queue->depth;
    return CELL_OK;
}

s32 cellSyncLFQueueSize(CellSyncLFQueue* queue, u32* size)
{
    queue = GUEST_PTR(queue, CellSyncLFQueue*);
    size = GUEST_PTR(size, u32*);
    if (!queue || !size)
        return CELL_SYNC_ERROR_NULL_POINTER;

    *size = atomic_load_explicit(&queue->count, memory_order_acquire);
    return CELL_OK;
}

s32 cellSyncLFQueueClear(CellSyncLFQueue* queue)
{
    queue = GUEST_PTR(queue, CellSyncLFQueue*);
    if (!queue)
        return CELL_SYNC_ERROR_NULL_POINTER;

    queue_spinlock_acquire(&queue->lock);
    atomic_store_explicit(&queue->head, 0u, memory_order_relaxed);
    atomic_store_explicit(&queue->tail, 0u, memory_order_relaxed);
    atomic_store_explicit(&queue->count, 0u, memory_order_release);
    queue_spinlock_release(&queue->lock);

    return CELL_OK;
}
