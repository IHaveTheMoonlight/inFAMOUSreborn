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
/* Integer-add translation keeps the guest NULL check without a redundant
 * vm_base == NULL test (and without deriving a pointer from possibly-NULL
 * vm_base, which lets compilers fold an extra null check into every entry). */
static inline void* sync_guest_ptr(uint32_t ea)
{
    if (!ea)
        return (void*)0;
    void* p = (void*)((uintptr_t)vm_base + ea);
#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    /* Keep the translated pointer materialized so separate use sites do not
     * keep both the guest EA and vm_base live across calls. */
    __asm__("" : "+r"(p));
#endif
    return p;
}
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
#  if defined(__clang__)
#    define SYNC_NOINLINE     __attribute__((noinline))
#  elif defined(__GNUC__) && __GNUC__ >= 8
#    define SYNC_NOINLINE     __attribute__((noinline, noipa))
#  elif defined(__GNUC__)
#    define SYNC_NOINLINE     __attribute__((noinline))
#  else
#    define SYNC_NOINLINE
#  endif
static inline uint32_t sync_bswap32(uint32_t v)
{
    return __builtin_bswap32(v);
}
static inline uint64_t sync_bswap64(uint64_t v)
{
    return __builtin_bswap64(v);
}
#endif

/* Keep noinline helper return values opaque so compilers still tail-call
 * them instead of folding a constant success/failure return. */
static inline s32 sync_ret_opaque(s32 v)
{
#if (defined(__clang__) || defined(__GNUC__)) && !defined(_MSC_VER)
    __asm__ __volatile__("" : "+r"(v));
#endif
    return v;
}

/* Bounded exponential PAUSE backoff (Zen 2 SMT-friendly) before yielding.
 * State packs the pause count in the low byte and the yield round count above
 * it and is passed/returned by value, so blocking loops keep it in a register
 * instead of spilling address-taken locals. */
static inline uint32_t sync_backoff(uint32_t state)
{
    unsigned n = state & 0xFFu;
    unsigned rounds = state >> 8;
    for (unsigned i = 0; i < n; i++)
        SYNC_PAUSE();
    if (n < 16u)
        n <<= 1;
    if (++rounds >= 64u) {
        SYNC_YIELD();
        rounds = 0u;
    }
    return n | (rounds << 8);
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
/* Non-calling check: true while tracing may need lazy init or logging. */
static inline int sync_trace_pending(void)
{
    return atomic_load_explicit(&s_sync_trace, memory_order_relaxed) != 0;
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
/* Non-calling watch gate: true on lazy init or when ea matches the watch EA. */
static inline int sync_watch_wanted(uint32_t ea)
{
    int64_t v = atomic_load_explicit(&s_sync_watch, memory_order_relaxed);
    if (SYNC_UNLIKELY(v >= 0))
        return ea && (uint32_t)v == ea;
    return v == -2;
}
static SYNC_NOINLINE void sync_watch_checked_log(const char* op, uint32_t ea,
                                                 CellSyncMutex* m)
{
    uint32_t w = sync_watch();
    if (ea && ea == w)
        sync_watch_log(op, ea, m);
}
#define SYNC_WATCH_LOG(op, ea, m) do { \
    if (SYNC_UNLIKELY(sync_watch_wanted(ea))) \
        sync_watch_checked_log((op), (ea), (m)); \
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
/* Tail-callable trace wrappers keep the no-call fast path free of a stack
 * frame on compilers that do not shrink-wrap cold calls. */
static SYNC_NOINLINE s32 sync_trace_lock_ok(uint32_t ea, unsigned ticket)
{
    if (sync_trace())
        sync_trace_lock_log(ea, ticket);
    return sync_ret_opaque(CELL_OK);
}
static SYNC_NOINLINE s32 sync_trace_trylock_ok(uint32_t ea)
{
    if (sync_trace())
        sync_trace_trylock_log(ea);
    return sync_ret_opaque(CELL_OK);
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

/* Inline reservation probe with the weak-symbol fallback kept whole-function:
 * armed < 0 is the stand-alone-test sentinel (no spu_coherency linked) and
 * reports "reserved" so the operation takes the exact slow path, which calls
 * ppu_mem_coh_is_ -> spu_coh_is_reserved. No cross-TU call appears on the
 * ordinary PPU-only fast path. */
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
static inline int sync_coh_line_bit_(uint32_t line)
{
    return (int)((__atomic_load_n(&s_coh_bitmap[line >> 3], __ATOMIC_RELAXED)
                  >> (line & 7u)) & 1u);
}
static inline int sync_coh_is_(uint32_t ea)
{
    int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (SYNC_UNLIKELY(armed <= 0))
        return armed < 0;
    return sync_coh_line_bit_(ea >> 7);
}
/* Fixed 16-byte element probe: the range spans a second 128-byte line only
 * when the first line offset exceeds 112, so the common 16-byte-aligned queue
 * slot needs one bitmap bit test and no loop. */
static inline int sync_coh_is16_(uint32_t ea)
{
    int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (SYNC_UNLIKELY(armed <= 0))
        return armed < 0;
    uint32_t line = ea >> 7;
    if (SYNC_UNLIKELY(sync_coh_line_bit_(line)))
        return 1;
    if (SYNC_UNLIKELY((ea & 127u) > 112u))
        return sync_coh_line_bit_(line + 1u);
    return 0;
}
#else
static inline int sync_coh_is_(uint32_t ea)
{
    return ppu_mem_coh_is_(ea);
}
static inline int sync_coh_is16_(uint32_t ea)
{
    if (ppu_mem_coh_is_(ea))
        return 1;
    if (SYNC_UNLIKELY((ea & 127u) > 112u))
        return ppu_mem_coh_is_(ea + 15u);
    return 0;
}
#endif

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

static SYNC_NOINLINE s32 sync_mutex_init_coh(CellSyncMutex* mutex, uint32_t ea)
{
    spu_lockline_lock_ea(ea);
    atomic_store_explicit(&mutex->lock, 0u, memory_order_release);
    if (SYNC_UNLIKELY(ppu_mem_coh_is_(ea)))
        spu_coh_notify_write(ea);
    spu_lockline_unlock_ea(ea);
    return sync_ret_opaque(CELL_OK);
}

static inline s32 sync_mutex_init_body(CellSyncMutex* mutex, uint32_t ea)
{
    if (SYNC_UNLIKELY(sync_coh_is_(ea)))
        return sync_mutex_init_coh(mutex, ea);
    atomic_store_explicit(&mutex->lock, 0u, memory_order_release);   /* m_freed = m_order = 0 -> free */
    return CELL_OK;
}

static SYNC_NOINLINE s32 sync_mutex_init_watched(CellSyncMutex* mutex, uint32_t ea)
{
    sync_watch_checked_log("INIT", ea, mutex);
    return sync_mutex_init_body(mutex, ea);
}

s32 cellSyncMutexInitialize(CellSyncMutex* mutex)
{
    unsigned int _ea = (unsigned int)(uintptr_t)mutex;
    if (!_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    mutex = (CellSyncMutex*)sync_guest_ptr(_ea);
    if (SYNC_UNLIKELY(sync_watch_wanted(_ea)))
        return sync_mutex_init_watched(mutex, _ea);
    return sync_mutex_init_body(mutex, _ea);
}

static SYNC_NOINLINE s32 sync_mutex_wait_ticket(CellSyncMutex* mutex, uint32_t ea,
                                                uint16_t ticket)
{
    uint32_t state = 1u;
    const uint16_t ticket_be = (uint16_t)(sync_bswap32((uint32_t)ticket) >> 16);
    for (;;) {
        uint32_t raw_w = atomic_load_explicit(&mutex->lock, memory_order_relaxed);
        if ((uint16_t)raw_w == ticket_be) {
            atomic_thread_fence(memory_order_acquire);
            if (SYNC_UNLIKELY(sync_trace_pending()))
                return sync_trace_lock_ok(ea, ticket);
            return sync_ret_opaque(CELL_OK);
        }
        state = sync_backoff(state);
    }
}

static SYNC_NOINLINE s32 sync_mutex_lock_coh(CellSyncMutex* mutex, uint32_t ea,
                                             uint32_t raw)
{
    uint32_t state = 1u;
    uint16_t ticket = 0u, freed = 0u;
    for (;;) {
        uint32_t g = sync_bswap32(raw);
        ticket = (uint16_t)g;                       /* m_order */
        freed  = (uint16_t)(g >> 16);               /* m_freed */
        uint32_t ng = (g & 0xFFFF0000u) | (uint16_t)(ticket + 1u);
        uint32_t expected = raw;
        if (SYNC_LIKELY(sync_cas_coh_slow(mutex, ea, &expected,
                                          sync_bswap32(ng), 0)))
            break;
        raw = expected;
        state = sync_backoff(state);
    }
    if (freed == ticket) {
        if (SYNC_UNLIKELY(sync_trace_pending()))
            return sync_trace_lock_ok(ea, ticket);
        return sync_ret_opaque(CELL_OK);
    }
    return sync_mutex_wait_ticket(mutex, ea, ticket);
}

static SYNC_NOINLINE s32 sync_mutex_lock_retry(CellSyncMutex* mutex, uint32_t ea,
                                               uint32_t raw)
{
    uint32_t state = 1u;
    for (;;) {
        state = sync_backoff(state);
        if (SYNC_UNLIKELY(sync_coh_is_(ea)))
            return sync_mutex_lock_coh(mutex, ea, raw);
        uint32_t g = sync_bswap32(raw);
        uint16_t ticket = (uint16_t)g;
        uint16_t freed  = (uint16_t)(g >> 16);
        uint32_t ng = (g & 0xFFFF0000u) | (uint16_t)(ticket + 1u);
        uint32_t expected = raw;
        if (atomic_compare_exchange_strong_explicit(
                &mutex->lock, &expected, sync_bswap32(ng),
                memory_order_acq_rel, memory_order_relaxed)) {
            if (freed == ticket) {
                if (SYNC_UNLIKELY(sync_trace_pending()))
                    return sync_trace_lock_ok(ea, ticket);
                return sync_ret_opaque(CELL_OK);
            }
            return sync_mutex_wait_ticket(mutex, ea, ticket);
        }
        raw = expected;
    }
}

static inline s32 sync_mutex_lock_body(CellSyncMutex* mutex, uint32_t ea)
{
    uint32_t raw = atomic_load_explicit(&mutex->lock, memory_order_relaxed);
    uint32_t g = sync_bswap32(raw);
    uint16_t ticket = (uint16_t)g;                  /* m_order */
    uint16_t freed  = (uint16_t)(g >> 16);          /* m_freed */
    uint32_t ng = (g & 0xFFFF0000u) | (uint16_t)(ticket + 1u);
    uint32_t desired = sync_bswap32(ng);
    if (SYNC_UNLIKELY(sync_coh_is_(ea)))
        return sync_mutex_lock_coh(mutex, ea, raw);
    uint32_t expected = raw;
    if (SYNC_LIKELY(atomic_compare_exchange_strong_explicit(
            &mutex->lock, &expected, desired,
            memory_order_acq_rel, memory_order_relaxed))) {
        if (SYNC_LIKELY(freed == ticket)) {
            if (SYNC_UNLIKELY(sync_trace_pending()))
                return sync_trace_lock_ok(ea, ticket);
            return CELL_OK;
        }
        return sync_mutex_wait_ticket(mutex, ea, ticket);
    }
    return sync_mutex_lock_retry(mutex, ea, expected);
}

static SYNC_NOINLINE s32 sync_mutex_lock_watched(CellSyncMutex* mutex, uint32_t ea)
{
    sync_watch_checked_log("LOCK", ea, mutex);
    return sync_mutex_lock_body(mutex, ea);
}

s32 cellSyncMutexLock(CellSyncMutex* mutex)
{
    unsigned int _ea = (unsigned int)(uintptr_t)mutex;
    if (!_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    mutex = (CellSyncMutex*)sync_guest_ptr(_ea);
    if (SYNC_UNLIKELY(sync_watch_wanted(_ea)))
        return sync_mutex_lock_watched(mutex, _ea);
    return sync_mutex_lock_body(mutex, _ea);
}

static SYNC_NOINLINE s32 sync_mutex_trylock_coh(CellSyncMutex* mutex, uint32_t ea,
                                                uint32_t raw)
{
    uint32_t g  = sync_bswap32(raw);
    uint32_t ng = (g & 0xFFFF0000u) | (uint16_t)(g + 1u);
    uint32_t expected = raw;
    if (sync_cas_coh_slow(mutex, ea, &expected, sync_bswap32(ng), 0)) {
        if (SYNC_UNLIKELY(sync_trace_pending()))
            return sync_trace_trylock_ok(ea);
        return sync_ret_opaque(CELL_OK);
    }
    return CELL_SYNC_ERROR_BUSY;
}

static inline s32 sync_mutex_trylock_body(CellSyncMutex* mutex, uint32_t ea)
{
    uint32_t raw = atomic_load_explicit(&mutex->lock, memory_order_relaxed);
    /* freed/order are the two halves of the guest word, so bswap32 preserves
     * their equality; reject a held mutex before swapping. */
    if ((uint16_t)(raw >> 16) != (uint16_t)raw)      /* someone holds it */
        return CELL_SYNC_ERROR_BUSY;
    uint32_t g  = sync_bswap32(raw);
    uint32_t ng = (g & 0xFFFF0000u) | (uint16_t)(g + 1u);
    uint32_t desired = sync_bswap32(ng);
    if (SYNC_UNLIKELY(sync_coh_is_(ea)))
        return sync_mutex_trylock_coh(mutex, ea, raw);
    uint32_t expected = raw;
    if (atomic_compare_exchange_strong_explicit(
            &mutex->lock, &expected, desired,
            memory_order_acq_rel, memory_order_relaxed)) {
        if (SYNC_UNLIKELY(sync_trace_pending()))
            return sync_trace_trylock_ok(ea);
        return CELL_OK;
    }
    return CELL_SYNC_ERROR_BUSY;                    /* lost the race */
}

static SYNC_NOINLINE s32 sync_mutex_trylock_watched(CellSyncMutex* mutex, uint32_t ea)
{
    sync_watch_checked_log("TRYLOCK", ea, mutex);
    return sync_mutex_trylock_body(mutex, ea);
}

s32 cellSyncMutexTryLock(CellSyncMutex* mutex)
{
    unsigned int _ea = (unsigned int)(uintptr_t)mutex;
    if (!_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    mutex = (CellSyncMutex*)sync_guest_ptr(_ea);
    if (SYNC_UNLIKELY(sync_watch_wanted(_ea)))
        return sync_mutex_trylock_watched(mutex, _ea);
    return sync_mutex_trylock_body(mutex, _ea);
}

static SYNC_NOINLINE s32 sync_mutex_unlock_coh(CellSyncMutex* mutex, uint32_t ea,
                                               uint32_t raw)
{
    uint32_t state = 1u;
    for (;;) {
        uint32_t g  = sync_bswap32(raw);
        uint32_t ng = g + 0x00010000u;   /* m_freed++ (16-bit wrap) */
        uint32_t expected = raw;
        if (SYNC_LIKELY(sync_cas_coh_slow(mutex, ea, &expected,
                                          sync_bswap32(ng), 1)))
            return sync_ret_opaque(CELL_OK);
        raw = expected;
        state = sync_backoff(state);
    }
}

static SYNC_NOINLINE s32 sync_mutex_unlock_retry(CellSyncMutex* mutex, uint32_t ea,
                                                 uint32_t raw)
{
    uint32_t state = 1u;
    for (;;) {
        state = sync_backoff(state);
        if (SYNC_UNLIKELY(sync_coh_is_(ea)))
            return sync_mutex_unlock_coh(mutex, ea, raw);
        uint32_t g  = sync_bswap32(raw);
        uint32_t ng = g + 0x00010000u;   /* m_freed++ (16-bit wrap) */
        uint32_t expected = raw;
        if (atomic_compare_exchange_strong_explicit(
                &mutex->lock, &expected, sync_bswap32(ng),
                memory_order_release, memory_order_relaxed))
            return sync_ret_opaque(CELL_OK);
        raw = expected;
    }
}

static inline s32 sync_mutex_unlock_body(CellSyncMutex* mutex, uint32_t ea)
{
    uint32_t raw = atomic_load_explicit(&mutex->lock, memory_order_relaxed);
    uint32_t g  = sync_bswap32(raw);
    uint32_t ng = g + 0x00010000u;   /* m_freed++ (16-bit wrap) */
    uint32_t desired = sync_bswap32(ng);
    if (SYNC_UNLIKELY(sync_coh_is_(ea)))
        return sync_mutex_unlock_coh(mutex, ea, raw);
    uint32_t expected = raw;
    if (SYNC_LIKELY(atomic_compare_exchange_strong_explicit(
            &mutex->lock, &expected, desired,
            memory_order_release, memory_order_relaxed)))
        return CELL_OK;
    return sync_mutex_unlock_retry(mutex, ea, expected);
}

static SYNC_NOINLINE s32 sync_mutex_unlock_traced(CellSyncMutex* mutex, uint32_t ea)
{
    if (sync_trace())
        sync_trace_unlock_log(ea);
    return sync_mutex_unlock_body(mutex, ea);
}

static SYNC_NOINLINE s32 sync_mutex_unlock_watched(CellSyncMutex* mutex, uint32_t ea)
{
    sync_watch_checked_log("UNLOCK", ea, mutex);
    if (SYNC_UNLIKELY(sync_trace_pending()))
        return sync_mutex_unlock_traced(mutex, ea);
    return sync_mutex_unlock_body(mutex, ea);
}

s32 cellSyncMutexUnlock(CellSyncMutex* mutex)
{
    unsigned int _ea = (unsigned int)(uintptr_t)mutex;
    if (!_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    mutex = (CellSyncMutex*)sync_guest_ptr(_ea);
    if (SYNC_UNLIKELY(sync_watch_wanted(_ea)))
        return sync_mutex_unlock_watched(mutex, _ea);
    if (SYNC_UNLIKELY(sync_trace_pending()))
        return sync_mutex_unlock_traced(mutex, _ea);
    return sync_mutex_unlock_body(mutex, _ea);
}

/* =========================================================================
 * Barrier
 * =====================================================================*/

s32 cellSyncBarrierInitialize(CellSyncBarrier* barrier, u16 totalCount)
{
    uint32_t ea = (uint32_t)(uintptr_t)barrier;
    if (!ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    barrier = (CellSyncBarrier*)sync_guest_ptr(ea);

    if (totalCount == 0)
        return CELL_SYNC_ERROR_INVAL;

    atomic_store_explicit(&barrier->arrived, 0u, memory_order_relaxed);
    barrier->total = totalCount;
    atomic_store_explicit(&barrier->phase, 0u, memory_order_release);

    return CELL_OK;
}

s32 cellSyncBarrierNotify(CellSyncBarrier* barrier)
{
    uint32_t ea = (uint32_t)(uintptr_t)barrier;
    if (!ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    barrier = (CellSyncBarrier*)sync_guest_ptr(ea);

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

static SYNC_NOINLINE s32 sync_barrier_wait_slow(CellSyncBarrier* barrier,
                                                unsigned int phase)
{
    uint32_t state = 1u;
    do {
        state = sync_backoff(state);
    } while (atomic_load_explicit(&barrier->phase, memory_order_relaxed) == phase);
    atomic_thread_fence(memory_order_acquire);
    return sync_ret_opaque(CELL_OK);
}

s32 cellSyncBarrierWait(CellSyncBarrier* barrier)
{
    uint32_t ea = (uint32_t)(uintptr_t)barrier;
    if (!ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    barrier = (CellSyncBarrier*)sync_guest_ptr(ea);

    unsigned int phase = atomic_load_explicit(&barrier->phase, memory_order_relaxed);
    if (SYNC_UNLIKELY(atomic_load_explicit(&barrier->phase, memory_order_acquire) == phase))
        return sync_barrier_wait_slow(barrier, phase);
    return CELL_OK;
}

s32 cellSyncBarrierTryWait(CellSyncBarrier* barrier)
{
    uint32_t ea = (uint32_t)(uintptr_t)barrier;
    if (!ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    barrier = (CellSyncBarrier*)sync_guest_ptr(ea);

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
    uint32_t rwm_ea = (uint32_t)(uintptr_t)rwm;
    uint32_t buf_ea = (uint32_t)(uintptr_t)buffer;
    if (!rwm_ea || !buf_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    rwm = (CellSyncRwm*)sync_guest_ptr(rwm_ea);
    buffer = sync_guest_ptr(buf_ea);

    if (size == 0)
        return CELL_SYNC_ERROR_INVAL;

    atomic_store_explicit(&rwm->readers, 0, memory_order_relaxed);
    rwm->size = size;
    rwm->buffer = buffer;
    atomic_store_explicit(&rwm->writer, 0u, memory_order_release);

    return CELL_OK;
}

static SYNC_NOINLINE s32 sync_rwm_read_slow(CellSyncRwm* rwm, void* dst)
{
    uint32_t state = 1u;
    /* Wait until no writer is active (relaxed spin, no RFO traffic) */
    while (atomic_load_explicit(&rwm->writer, memory_order_relaxed) != 0u)
        state = sync_backoff(state);

    /* Dekker entry pair: seq_cst readers++ vs seq_cst writer load. */
    atomic_fetch_add_explicit(&rwm->readers, 1, memory_order_seq_cst);

    for (;;) {
        if (atomic_load_explicit(&rwm->writer, memory_order_seq_cst) == 0u)
            break;
        atomic_fetch_sub_explicit(&rwm->readers, 1, memory_order_release);
        while (atomic_load_explicit(&rwm->writer, memory_order_relaxed) != 0u)
            state = sync_backoff(state);
        atomic_fetch_add_explicit(&rwm->readers, 1, memory_order_seq_cst);
    }

    const u32 sz = rwm->size;
    memcpy(dst, rwm->buffer, sz);
    atomic_fetch_sub_explicit(&rwm->readers, 1, memory_order_release);
    return sync_ret_opaque(CELL_OK);
}

s32 cellSyncRwmRead(CellSyncRwm* rwm, void* dst)
{
    uint32_t rwm_ea = (uint32_t)(uintptr_t)rwm;
    uint32_t dst_ea = (uint32_t)(uintptr_t)dst;
    if (!rwm_ea || !dst_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    rwm = (CellSyncRwm*)sync_guest_ptr(rwm_ea);
    dst = sync_guest_ptr(dst_ea);

    if (SYNC_UNLIKELY(atomic_load_explicit(&rwm->writer, memory_order_relaxed) != 0u))
        return sync_rwm_read_slow(rwm, dst);

    atomic_fetch_add_explicit(&rwm->readers, 1, memory_order_seq_cst);
    if (SYNC_UNLIKELY(atomic_load_explicit(&rwm->writer, memory_order_seq_cst) != 0u)) {
        atomic_fetch_sub_explicit(&rwm->readers, 1, memory_order_release);
        return sync_rwm_read_slow(rwm, dst);
    }

    const u32 sz = rwm->size;
    memcpy(dst, rwm->buffer, sz);
    atomic_fetch_sub_explicit(&rwm->readers, 1, memory_order_release);

    return CELL_OK;
}

s32 cellSyncRwmTryRead(CellSyncRwm* rwm, void* dst)
{
    uint32_t rwm_ea = (uint32_t)(uintptr_t)rwm;
    uint32_t dst_ea = (uint32_t)(uintptr_t)dst;
    if (!rwm_ea || !dst_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    rwm = (CellSyncRwm*)sync_guest_ptr(rwm_ea);
    dst = sync_guest_ptr(dst_ea);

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

static SYNC_NOINLINE s32 sync_rwm_write_wait_copy_slow(CellSyncRwm* rwm,
                                                       const void* src)
{
    uint32_t state = 1u;
    while (atomic_load_explicit(&rwm->readers, memory_order_relaxed) > 0)
        state = sync_backoff(state);
    atomic_thread_fence(memory_order_acquire);
    const u32 sz = rwm->size;
    memcpy(rwm->buffer, src, sz);
    atomic_store_explicit(&rwm->writer, 0u, memory_order_release);
    return sync_ret_opaque(CELL_OK);
}

static SYNC_NOINLINE s32 sync_rwm_write_slow(CellSyncRwm* rwm, const void* src)
{
    /* Acquire write lock (TTAS + Dekker seq_cst CAS) */
    uint32_t state = 1u;
    for (;;) {
        state = sync_backoff(state);
        if (atomic_load_explicit(&rwm->writer, memory_order_relaxed) == 0u) {
            unsigned int expected = 0u;
            if (atomic_compare_exchange_weak_explicit(
                    &rwm->writer, &expected, 1u,
                    memory_order_seq_cst, memory_order_relaxed))
                break;
        }
    }

    /* Wait for all readers to finish.  The first seq_cst check completes the
     * Dekker pair with RwmRead; the spin is relaxed and acquires once the
     * reader count reaches zero. */
    if (atomic_load_explicit(&rwm->readers, memory_order_seq_cst) > 0) {
        state = 1u;
        while (atomic_load_explicit(&rwm->readers, memory_order_relaxed) > 0)
            state = sync_backoff(state);
        atomic_thread_fence(memory_order_acquire);
    }

    const u32 sz = rwm->size;
    memcpy(rwm->buffer, src, sz);
    atomic_store_explicit(&rwm->writer, 0u, memory_order_release);
    return sync_ret_opaque(CELL_OK);
}

s32 cellSyncRwmWrite(CellSyncRwm* rwm, const void* src)
{
    uint32_t rwm_ea = (uint32_t)(uintptr_t)rwm;
    uint32_t src_ea = (uint32_t)(uintptr_t)src;
    if (!rwm_ea || !src_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    rwm = (CellSyncRwm*)sync_guest_ptr(rwm_ea);
    src = sync_guest_ptr(src_ea);

    /* Acquire write lock (TTAS + Dekker seq_cst CAS) */
    int locked = 0;
    if (SYNC_LIKELY(atomic_load_explicit(&rwm->writer, memory_order_relaxed) == 0u)) {
        unsigned int expected = 0u;
        if (SYNC_LIKELY(atomic_compare_exchange_weak_explicit(
                &rwm->writer, &expected, 1u,
                memory_order_seq_cst, memory_order_relaxed)))
            locked = 1;
    }
    if (SYNC_UNLIKELY(!locked))
        return sync_rwm_write_slow(rwm, src);

    /* Wait for all readers to finish.  The first seq_cst check completes the
     * Dekker pair with RwmRead; the spin is relaxed and acquires once the
     * reader count reaches zero. */
    if (SYNC_UNLIKELY(atomic_load_explicit(&rwm->readers, memory_order_seq_cst) > 0))
        return sync_rwm_write_wait_copy_slow(rwm, src);

    const u32 sz = rwm->size;
    memcpy(rwm->buffer, src, sz);
    atomic_store_explicit(&rwm->writer, 0u, memory_order_release);

    return CELL_OK;
}

s32 cellSyncRwmTryWrite(CellSyncRwm* rwm, const void* src)
{
    uint32_t rwm_ea = (uint32_t)(uintptr_t)rwm;
    uint32_t src_ea = (uint32_t)(uintptr_t)src;
    if (!rwm_ea || !src_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    rwm = (CellSyncRwm*)sync_guest_ptr(rwm_ea);
    src = sync_guest_ptr(src_ea);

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

static SYNC_NOINLINE void queue_spinlock_acquire_slow(atomic_uint* lock)
{
    uint32_t state = 1u;
    for (;;) {
        while (atomic_load_explicit(lock, memory_order_relaxed) != 0u)
            state = sync_backoff(state);
        unsigned int expected = 0u;
        if (SYNC_LIKELY(atomic_compare_exchange_weak_explicit(
                lock, &expected, 1u,
                memory_order_acquire, memory_order_relaxed)))
            return;
        state = sync_backoff(state);
    }
}

static inline void queue_spinlock_acquire(atomic_uint* lock)
{
    if (SYNC_LIKELY(atomic_load_explicit(lock, memory_order_relaxed) == 0u)) {
        unsigned int expected = 0u;
        if (SYNC_LIKELY(atomic_compare_exchange_weak_explicit(
                lock, &expected, 1u,
                memory_order_acquire, memory_order_relaxed)))
            return;
    }
    queue_spinlock_acquire_slow(lock);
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
static inline int sq_trace_pending(void)
{
    return atomic_load_explicit(&s_sq_trace, memory_order_relaxed) != 0;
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

/* q+0x08 size and q+0x0C depth are adjacent guest big-endian u32s; one
 * 64-bit load/decode yields (size << 32) | depth. */
static inline uint64_t sq_load_size_depth(uint32_t q)
{
    return vm_read64(q + 0x08);
}

/* Apply an operation to the control pair atomically. Returns the old
 * big-endian-decoded control word on success so callers can recover `pos`
 * without an out-parameter escaping to the stack. */
enum { SQ_OP_PUSH = 0, SQ_OP_POP = 1, SQ_OP_PEEK = 2, SQ_OP_CLEAR = 3 };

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

typedef struct {
    uint64_t ctrl;
    int ok;
} sq_upd;

typedef struct {
    uint64_t old_ctrl;
    int ok;
} sq_res;

static inline sq_upd sq_update(uint64_t ctrl, uint32_t depth, int op)
{
    uint32_t x0 = (uint32_t)(ctrl >> 32), x4 = (uint32_t)ctrl;
    uint32_t next = x0 & 0xFFFFFFu, pop = x0 >> 24;
    uint32_t count = x4 & 0xFFFFFFu, push = x4 >> 24;
    switch (op) {
    case SQ_OP_PUSH:
        if (push || count + pop >= depth) return (sq_upd){0ull, 0};
        next = (next + 1u != depth) ? (next + 1u) : 0u;
        x0 = (pop << 24) | next;
        x4 += 0x01000001u;      /* push = 1, count++ */
        break;
    case SQ_OP_POP:
        if (pop || count <= push) return (sq_upd){0ull, 0};
        x0 |= 1u << 24;         /* pop = 1, next unchanged */
        x4 -= 1u;               /* count--, preserves push */
        break;
    case SQ_OP_PEEK:
        if (pop || count <= push) return (sq_upd){0ull, 0};
        x0 |= 1u << 24;
        break;
    default: /* SQ_OP_CLEAR */
        if (pop || push) return (sq_upd){0ull, 0};
        x0 = 0u;
        x4 = 0u;
        break;
    }
    return (sq_upd){((uint64_t)x0 << 32) | x4, 1};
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
static SYNC_NOINLINE s32 sq_trace_init_ok(uint32_t q, uint32_t b, u32 size, u32 depth)
{
    if (sq_trace())
        sq_trace_init_log(q, b, size, depth);
    return sync_ret_opaque(CELL_OK);
}
static SYNC_NOINLINE s32 sq_trace_push_ok(uint32_t q, uint32_t pos)
{
    if (sq_trace())
        sq_trace_push_log(q, pos);
    return sync_ret_opaque(CELL_OK);
}
static SYNC_NOINLINE s32 sq_trace_take_ok(const char* op, uint32_t q, uint32_t pos)
{
    if (sq_trace())
        sq_trace_take_log(op, q, pos);
    return sync_ret_opaque(CELL_OK);
}

static SYNC_NOINLINE sq_res sq_apply_depth_coh(uint32_t q, uint32_t depth, int op)
{
    spu_lockline_lock_ea(q);
    uint64_t ctrl = sq_load_be64(q, memory_order_acquire);
    sq_upd u = sq_update(ctrl, depth, op);
    if (u.ok) {
        sq_store_be64(q, u.ctrl, memory_order_release);
        if (SYNC_UNLIKELY(ppu_mem_coh_is_(q)))
            spu_coh_notify_write(q);
    }
    spu_lockline_unlock_ea(q);
    return (sq_res){u.ok ? ctrl : 0ull, u.ok};
}

static inline sq_res sq_apply_depth_fast(uint32_t q, uint32_t depth, int op)
{
    _Atomic(uint64_t)* ctrlp = (_Atomic(uint64_t)*)vm_ptr64(q);
    uint64_t raw = atomic_load_explicit(ctrlp, memory_order_relaxed);
    for (;;) {
        uint64_t ctrl = sync_bswap64(raw);
        sq_upd u = sq_update(ctrl, depth, op);
        if (!u.ok)
            return (sq_res){0ull, 0};
        uint64_t nraw = sync_bswap64(u.ctrl);
        if (SYNC_LIKELY(atomic_compare_exchange_weak_explicit(
                ctrlp, &raw, nraw,
                memory_order_acq_rel, memory_order_relaxed)))
            return (sq_res){ctrl, 1};
        SYNC_PAUSE();
    }
}

static inline sq_res sq_apply_depth(uint32_t q, uint32_t depth, int op)
{
    /* PPU-only queue control line: an atomic 64-bit CAS is enough; the
     * stripe lock is only needed to serialize against an SPU PUTLLC. */
    if (SYNC_LIKELY(!sync_coh_is_(q)))
        return sq_apply_depth_fast(q, depth, op);
    return sq_apply_depth_coh(q, depth, op);
}

/* Clear _push (off=4) or _pop (off=0) flag word. The guest flag is the high
 * byte of its big-endian u32, i.e. the low byte of the host word, so no
 * byteswap is needed. PPU-only lines clear it with one 64-bit RMW that cannot
 * race the 64-bit CAS above. */
static SYNC_NOINLINE void sq_clear_flag_coh(uint32_t q, uint32_t off)
{
    spu_lockline_lock_ea(q);
    _Atomic(uint32_t)* p = (_Atomic(uint32_t)*)vm_ptr32(q + off);
    uint32_t w = atomic_load_explicit(p, memory_order_relaxed);
    atomic_store_explicit(p, w & 0xFFFFFF00u, memory_order_release);
    if (SYNC_UNLIKELY(ppu_mem_coh_is_(q)))
        spu_coh_notify_write(q);
    spu_lockline_unlock_ea(q);
}

static inline void sq_clear_flag_fast(uint32_t q, uint32_t off)
{
    uint64_t mask = (off == 0u) ? 0xFFFFFFFFFFFFFF00ull
                                : 0xFFFFFF00FFFFFFFFull;
    atomic_fetch_and_explicit((_Atomic(uint64_t)*)vm_ptr64(q), mask,
                              memory_order_release);
}

static inline void sq_clear_flag_word(uint32_t q, uint32_t off)
{
    if (SYNC_LIKELY(!sync_coh_is_(q))) {
        sq_clear_flag_fast(q, off);
        return;
    }
    sq_clear_flag_coh(q, off);
}

static SYNC_NOINLINE s32 sq_clear_push_ok(uint32_t q, uint32_t pos)
{
    sq_clear_flag_coh(q, 4u);
    if (SYNC_UNLIKELY(sq_trace_pending()))
        sq_trace_push_ok(q, pos);
    return sync_ret_opaque(CELL_OK);
}

static SYNC_NOINLINE s32 sq_clear_take_ok(uint32_t q, uint32_t pos, int op)
{
    sq_clear_flag_coh(q, 0u);
    if (SYNC_UNLIKELY(sq_trace_pending()))
        sq_trace_take_ok(op == SQ_OP_POP ? "pop " : "peek", q, pos);
    return sync_ret_opaque(CELL_OK);
}

static SYNC_NOINLINE void sq_clear_both_coh(uint32_t q)
{
    spu_lockline_lock_ea(q);
    sq_store_be64(q, 0ull, memory_order_release);
    if (SYNC_UNLIKELY(ppu_mem_coh_is_(q)))
        spu_coh_notify_write(q);
    spu_lockline_unlock_ea(q);
}

static inline void sq_clear_both(uint32_t q)
{
    if (SYNC_LIKELY(!sync_coh_is_(q))) {
        atomic_store_explicit((_Atomic(uint64_t)*)vm_ptr64(q), 0ull,
                              memory_order_release);
        return;
    }
    sq_clear_both_coh(q);
}

static inline uint32_t sq_wrap_sub(uint32_t next, uint32_t depth, uint32_t count)
{
    /* next < depth and count <= depth (24-bit ctrl fields), so one subtract
     * covers the wrap and no modulo fallback is reachable. */
    uint32_t idx = next + depth - count;
    return idx >= depth ? idx - depth : idx;
}

/* Cold finish for variable-size elements or a reserved data-buffer line: use
 * the general coherence path and then release the in-progress flag. */
static SYNC_NOINLINE s32 sq_push_finish_copy(uint32_t q, uint32_t pos, uint32_t n,
                                             uint32_t buf_ea, uint32_t d)
{
    vm_memcpy_to(buf_ea + pos * n, vm_ptr8(d), n);
    sq_clear_flag_word(q, 4u);
    if (SYNC_UNLIKELY(sq_trace_pending()))
        sq_trace_push_ok(q, pos);
    return sync_ret_opaque(CELL_OK);
}

static SYNC_NOINLINE s32 sq_take_finish_copy(uint32_t q, uint32_t pos, uint32_t n,
                                             uint32_t buf_ea, uint32_t d, int op)
{
    vm_memcpy_to(d, vm_ptr8(buf_ea + pos * n), n);
    sq_clear_flag_word(q, 0u);
    if (SYNC_UNLIKELY(sq_trace_pending()))
        sq_trace_take_ok(op == SQ_OP_POP ? "pop " : "peek", q, pos);
    return sync_ret_opaque(CELL_OK);
}

/* Fully coherent one-shot operations: the control line has an SPU
 * reservation, so every control update runs under its stripe lock. */
static SYNC_NOINLINE s32 sq_try_push_coh(uint32_t q, uint32_t d, uint32_t depth)
{
    sq_res r = sq_apply_depth_coh(q, depth, SQ_OP_PUSH);
    if (!r.ok) return CELL_SYNC_ERROR_BUSY;
    uint32_t pos = (uint32_t)(r.old_ctrl >> 32) & 0xFFFFFFu;
    uint32_t n = vm_read32(q + 0x08);
    uint32_t buf_ea = vm_read32(q + 0x14);   /* low 32 bits of guest u64 */
    vm_memcpy_to(buf_ea + pos * n, vm_ptr8(d), n);
    sq_clear_flag_coh(q, 4u);
    if (SYNC_UNLIKELY(sq_trace_pending()))
        sq_trace_push_ok(q, pos);
    return sync_ret_opaque(CELL_OK);
}

static SYNC_NOINLINE s32 sq_try_take_coh(uint32_t q, uint32_t d, uint32_t depth, int op)
{
    sq_res r = sq_apply_depth_coh(q, depth, op);
    if (!r.ok) return CELL_SYNC_ERROR_BUSY;
    uint32_t x0 = (uint32_t)(r.old_ctrl >> 32), x4 = (uint32_t)r.old_ctrl;
    uint32_t pos = sq_wrap_sub(x0 & 0xFFFFFFu, depth, x4 & 0xFFFFFFu);
    uint32_t n = vm_read32(q + 0x08);
    uint32_t buf_ea = vm_read32(q + 0x14);   /* low 32 bits of guest u64 */
    vm_memcpy_to(d, vm_ptr8(buf_ea + pos * n), n);
    sq_clear_flag_coh(q, 0u);
    if (SYNC_UNLIKELY(sq_trace_pending()))
        sq_trace_take_ok(op == SQ_OP_POP ? "pop " : "peek", q, pos);
    return sync_ret_opaque(CELL_OK);
}

/* Cold blocking loops. */
static SYNC_NOINLINE s32 sq_push_block_slow(uint32_t q, uint32_t d, uint32_t depth)
{
    uint32_t state = 1u;
    for (;;) {
        sq_res r = sq_apply_depth(q, depth, SQ_OP_PUSH);
        if (r.ok) {
            uint32_t pos = (uint32_t)(r.old_ctrl >> 32) & 0xFFFFFFu;
            uint32_t n = vm_read32(q + 0x08);
            uint32_t buf_ea = vm_read32(q + 0x14);   /* low 32 bits of guest u64 */
            vm_memcpy_to(buf_ea + pos * n, vm_ptr8(d), n);
            sq_clear_flag_word(q, 4u);
            if (SYNC_UNLIKELY(sq_trace_pending()))
                return sq_trace_push_ok(q, pos);
            return sync_ret_opaque(CELL_OK);
        }
        do {
            state = sync_backoff(state);
        } while (!sq_can_push(q, depth));
    }
}

static SYNC_NOINLINE s32 sq_take_block_slow(uint32_t q, uint32_t d, uint32_t depth,
                                            int op)
{
    uint32_t state = 1u;
    for (;;) {
        sq_res r = sq_apply_depth(q, depth, op);
        if (r.ok) {
            uint32_t x0 = (uint32_t)(r.old_ctrl >> 32), x4 = (uint32_t)r.old_ctrl;
            uint32_t pos = sq_wrap_sub(x0 & 0xFFFFFFu, depth, x4 & 0xFFFFFFu);
            uint32_t n = vm_read32(q + 0x08);
            uint32_t buf_ea = vm_read32(q + 0x14);   /* low 32 bits of guest u64 */
            vm_memcpy_to(d, vm_ptr8(buf_ea + pos * n), n);
            sq_clear_flag_word(q, 0u);
            if (SYNC_UNLIKELY(sq_trace_pending()))
                return sq_trace_take_ok(op == SQ_OP_POP ? "pop " : "peek", q, pos);
            return sync_ret_opaque(CELL_OK);
        }
        do {
            state = sync_backoff(state);
        } while (!sq_can_pop(q));
    }
}

static SYNC_NOINLINE s32 sq_clear_block_slow(uint32_t q)
{
    uint32_t state = 1u;
    for (;;) {
        if (SYNC_LIKELY(sq_apply_depth(q, 0u, SQ_OP_CLEAR).ok))
            return sync_ret_opaque(CELL_OK);
        do {
            state = sync_backoff(state);
        } while (!sq_can_clear(q));
    }
}

/* Watch/reservation/SPU-coherence fallback for queue init: keep those rare
 * per-store gates out of the common PPU-only setup path. */
static SYNC_NOINLINE s32 sq_init_slow(uint32_t q, uint32_t b,
                                      u32 size, u32 depth)
{
    vm_write64(q + 0x08, ((uint64_t)size << 32) | depth);
    vm_write64(q + 0x10, b);
    vm_write64(q + 0x18, 0);
    sq_clear_both(q);
    return CELL_OK;
}

s32 cellSyncQueueInitialize(CellSyncQueue* queue, void* buffer,
                            u32 size, u32 depth)
{
    uint32_t q = (uint32_t)(uintptr_t)queue, b = (uint32_t)(uintptr_t)buffer;
    if (!q) return CELL_SYNC_ERROR_NULL_POINTER;
    if (size && !b) return CELL_SYNC_ERROR_NULL_POINTER;
    if (!depth || size % 16) return CELL_SYNC_ERROR_INVAL;
    if (q % 32 || b % 16) return CELL_SYNC_ERROR_ALIGN;

    /* All 32 queue bytes sit in one 128-byte line because q is 32-byte
     * aligned.  The ordinary PPU-only path needs one coherence gate for all
     * fields; the slow path preserves write-watch, reservation-break and
     * SPU lock-line semantics. */
    if (SYNC_UNLIKELY(g_ww_hi != 0u || g_resv_store_active != 0u ||
                      sync_coh_is_(q)))
        return sq_init_slow(q, b, size, depth);

    u8* p = vm_ptr8(q);
    uint64_t raw_sd = sync_bswap64(((uint64_t)size << 32) | depth);
    uint64_t raw_b = sync_bswap64((uint64_t)b);
    uint64_t zero = 0ull;
    memcpy(p + 0x08, &raw_sd, sizeof(raw_sd));
    memcpy(p + 0x10, &raw_b, sizeof(raw_b));
    memcpy(p + 0x18, &zero, sizeof(zero));
    atomic_store_explicit((_Atomic(uint64_t)*)p, 0ull, memory_order_release);

    if (SYNC_UNLIKELY(sq_trace_pending()))
        return sq_trace_init_ok(q, b, size, depth);
    return CELL_OK;
}

s32 cellSyncQueueTryPush(CellSyncQueue* queue, const void* data)
{
    uint32_t q = (uint32_t)(uintptr_t)queue, d = (uint32_t)(uintptr_t)data;
    if (!q || !d) return CELL_SYNC_ERROR_NULL_POINTER;
    uint64_t sd = sq_load_size_depth(q);
    uint32_t depth = (uint32_t)sd;
    if (SYNC_UNLIKELY(sync_coh_is_(q)))
        return sq_try_push_coh(q, d, depth);
    sq_res r = sq_apply_depth_fast(q, depth, SQ_OP_PUSH);
    if (!r.ok) return CELL_SYNC_ERROR_BUSY;
    uint32_t pos = (uint32_t)(r.old_ctrl >> 32) & 0xFFFFFFu;
    uint32_t n = (uint32_t)(sd >> 32);
    uint32_t buf_ea = vm_read32(q + 0x14);   /* low 32 bits of guest u64 */
    if (SYNC_LIKELY(n == 16u)) {
        uint32_t dst_ea = buf_ea + (pos << 4);
        if (SYNC_LIKELY(!sync_coh_is16_(dst_ea))) {
            memcpy(vm_ptr8(dst_ea), vm_ptr8(d), 16u);
            if (SYNC_UNLIKELY(sync_coh_is_(q)))
                return sq_clear_push_ok(q, pos);
            sq_clear_flag_fast(q, 4u);              /* clear _push */
            if (SYNC_UNLIKELY(sq_trace_pending()))
                return sq_trace_push_ok(q, pos);
            return CELL_OK;
        }
    }
    return sq_push_finish_copy(q, pos, n, buf_ea, d);
}

s32 cellSyncQueuePush(CellSyncQueue* queue, const void* data)
{
    uint32_t q = (uint32_t)(uintptr_t)queue, d = (uint32_t)(uintptr_t)data;
    if (!q || !d) return CELL_SYNC_ERROR_NULL_POINTER;
    uint64_t sd = sq_load_size_depth(q);
    uint32_t depth = (uint32_t)sd;
    if (SYNC_UNLIKELY(sync_coh_is_(q)))
        return sq_push_block_slow(q, d, depth);
    sq_res r = sq_apply_depth_fast(q, depth, SQ_OP_PUSH);
    if (SYNC_UNLIKELY(!r.ok))
        return sq_push_block_slow(q, d, depth);
    uint32_t pos = (uint32_t)(r.old_ctrl >> 32) & 0xFFFFFFu;
    uint32_t n = (uint32_t)(sd >> 32);
    uint32_t buf_ea = vm_read32(q + 0x14);   /* low 32 bits of guest u64 */
    if (SYNC_LIKELY(n == 16u)) {
        uint32_t dst_ea = buf_ea + (pos << 4);
        if (SYNC_LIKELY(!sync_coh_is16_(dst_ea))) {
            memcpy(vm_ptr8(dst_ea), vm_ptr8(d), 16u);
            if (SYNC_UNLIKELY(sync_coh_is_(q)))
                return sq_clear_push_ok(q, pos);
            sq_clear_flag_fast(q, 4u);              /* clear _push */
            if (SYNC_UNLIKELY(sq_trace_pending()))
                return sq_trace_push_ok(q, pos);
            return CELL_OK;
        }
    }
    return sq_push_finish_copy(q, pos, n, buf_ea, d);
}

static inline s32 sq_take(CellSyncQueue* queue, void* data, int op)
{
    uint32_t q = (uint32_t)(uintptr_t)queue, d = (uint32_t)(uintptr_t)data;
    if (!q || !d) return CELL_SYNC_ERROR_NULL_POINTER;
    uint64_t sd = sq_load_size_depth(q);
    uint32_t depth = (uint32_t)sd;
    if (SYNC_UNLIKELY(sync_coh_is_(q)))
        return sq_try_take_coh(q, d, depth, op);
    sq_res r = sq_apply_depth_fast(q, depth, op);
    if (!r.ok) return CELL_SYNC_ERROR_BUSY;
    uint32_t x0 = (uint32_t)(r.old_ctrl >> 32), x4 = (uint32_t)r.old_ctrl;
    uint32_t pos = sq_wrap_sub(x0 & 0xFFFFFFu, depth, x4 & 0xFFFFFFu);
    uint32_t n = (uint32_t)(sd >> 32);
    uint32_t buf_ea = vm_read32(q + 0x14);   /* low 32 bits of guest u64 */
    if (SYNC_LIKELY(n == 16u)) {
        uint32_t src_ea = buf_ea + (pos << 4);
        if (SYNC_LIKELY(!sync_coh_is16_(src_ea))) {
            memcpy(vm_ptr8(d), vm_ptr8(src_ea), 16u);
            if (SYNC_UNLIKELY(sync_coh_is_(q)))
                return sq_clear_take_ok(q, pos, op);
            sq_clear_flag_fast(q, 0u);              /* clear _pop */
            if (SYNC_UNLIKELY(sq_trace_pending()))
                return sq_trace_take_ok(op == SQ_OP_POP ? "pop " : "peek", q, pos);
            return CELL_OK;
        }
    }
    return sq_take_finish_copy(q, pos, n, buf_ea, d, op);
}

static inline s32 sq_take_blocking(CellSyncQueue* queue, void* data, int op)
{
    uint32_t q = (uint32_t)(uintptr_t)queue, d = (uint32_t)(uintptr_t)data;
    if (!q || !d) return CELL_SYNC_ERROR_NULL_POINTER;
    uint64_t sd = sq_load_size_depth(q);
    uint32_t depth = (uint32_t)sd;
    if (SYNC_UNLIKELY(sync_coh_is_(q)))
        return sq_take_block_slow(q, d, depth, op);
    sq_res r = sq_apply_depth_fast(q, depth, op);
    if (SYNC_UNLIKELY(!r.ok))
        return sq_take_block_slow(q, d, depth, op);
    uint32_t x0 = (uint32_t)(r.old_ctrl >> 32), x4 = (uint32_t)r.old_ctrl;
    uint32_t pos = sq_wrap_sub(x0 & 0xFFFFFFu, depth, x4 & 0xFFFFFFu);
    uint32_t n = (uint32_t)(sd >> 32);
    uint32_t buf_ea = vm_read32(q + 0x14);   /* low 32 bits of guest u64 */
    if (SYNC_LIKELY(n == 16u)) {
        uint32_t src_ea = buf_ea + (pos << 4);
        if (SYNC_LIKELY(!sync_coh_is16_(src_ea))) {
            memcpy(vm_ptr8(d), vm_ptr8(src_ea), 16u);
            if (SYNC_UNLIKELY(sync_coh_is_(q)))
                return sq_clear_take_ok(q, pos, op);
            sq_clear_flag_fast(q, 0u);              /* clear _pop */
            if (SYNC_UNLIKELY(sq_trace_pending()))
                return sq_trace_take_ok(op == SQ_OP_POP ? "pop " : "peek", q, pos);
            return CELL_OK;
        }
    }
    return sq_take_finish_copy(q, pos, n, buf_ea, d, op);
}

s32 cellSyncQueueTryPop(CellSyncQueue* queue, void* data) { return sq_take(queue, data, SQ_OP_POP); }

s32 cellSyncQueuePop(CellSyncQueue* queue, void* data) { return sq_take_blocking(queue, data, SQ_OP_POP); }

s32 cellSyncQueuePeek(CellSyncQueue* queue, void* data) { return sq_take_blocking(queue, data, SQ_OP_PEEK); }

s32 cellSyncQueueSize(CellSyncQueue* queue, u32* size)
{
    uint32_t q = (uint32_t)(uintptr_t)queue;
    uint32_t size_ea = (uint32_t)(uintptr_t)size;
    if (!q || !size_ea) return CELL_SYNC_ERROR_NULL_POINTER;
    size = (u32*)sync_guest_ptr(size_ea);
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
    uint32_t q = (uint32_t)(uintptr_t)queue;
    if (!q) return CELL_SYNC_ERROR_NULL_POINTER;
    if (SYNC_UNLIKELY(sync_coh_is_(q)))
        return sq_clear_block_slow(q);
    if (SYNC_LIKELY(sq_apply_depth_fast(q, 0u, SQ_OP_CLEAR).ok))
        return CELL_OK;
    return sq_clear_block_slow(q);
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
    uint32_t q_ea = (uint32_t)(uintptr_t)queue;
    uint32_t buf_ea = (uint32_t)(uintptr_t)buffer;
    (void)eaSignal;

    if (!q_ea || !buf_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    queue = (CellSyncLFQueue*)sync_guest_ptr(q_ea);
    buffer = sync_guest_ptr(buf_ea);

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

static SYNC_NOINLINE s32 sync_lfq_push_var_locked(CellSyncLFQueue* queue,
                                                  const void* data,
                                                  u32 c, u32 tail, u32 depth)
{
    const u32 elemSize = queue->elemSize;
    u8* dst = queue->buffer + (size_t)tail * elemSize;
    memcpy(dst, data, elemSize);
    if (++tail >= depth) tail = 0u;
    atomic_store_explicit(&queue->tail, tail, memory_order_relaxed);
    atomic_store_explicit(&queue->count, c + 1u, memory_order_release);
    queue_spinlock_release(&queue->lock);
    return sync_ret_opaque(CELL_OK);
}

static SYNC_NOINLINE s32 sync_lfq_push_slow(CellSyncLFQueue* queue, const void* data)
{
    const u32 depth    = queue->depth;
    const u32 elemSize = queue->elemSize;
    u8* const buf      = queue->buffer;
    uint32_t state     = 1u;

    for (;;) {
        /* Full: poll the lock-free count before taking the spinlock again. */
        while (atomic_load_explicit(&queue->count, memory_order_relaxed) >= depth)
            state = sync_backoff(state);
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
            return sync_ret_opaque(CELL_OK);
        }
        queue_spinlock_release(&queue->lock);
    }
}

s32 cellSyncLFQueuePush(CellSyncLFQueue* queue, const void* data)
{
    uint32_t q_ea = (uint32_t)(uintptr_t)queue;
    uint32_t d_ea = (uint32_t)(uintptr_t)data;
    if (!q_ea || !d_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    queue = (CellSyncLFQueue*)sync_guest_ptr(q_ea);
    data = sync_guest_ptr(d_ea);

    if (SYNC_LIKELY(atomic_load_explicit(&queue->lock, memory_order_relaxed) == 0u)) {
        unsigned int expected = 0u;
        if (SYNC_LIKELY(atomic_compare_exchange_weak_explicit(
                &queue->lock, &expected, 1u,
                memory_order_acquire, memory_order_relaxed))) {
            const u32 depth = queue->depth;
            u32 c = atomic_load_explicit(&queue->count, memory_order_relaxed);
            if (SYNC_LIKELY(c < depth)) {
                u32 tail = atomic_load_explicit(&queue->tail, memory_order_relaxed);
                if (SYNC_UNLIKELY(queue->elemSize != 16u))
                    return sync_lfq_push_var_locked(queue, data, c, tail, depth);
                u8* dst = queue->buffer + (size_t)tail * 16u;
                memcpy(dst, data, 16u);
                if (++tail >= depth) tail = 0u;
                atomic_store_explicit(&queue->tail, tail, memory_order_relaxed);
                atomic_store_explicit(&queue->count, c + 1u, memory_order_release);
                queue_spinlock_release(&queue->lock);
                return CELL_OK;
            }
            queue_spinlock_release(&queue->lock);
        }
    }
    return sync_lfq_push_slow(queue, data);
}

s32 cellSyncLFQueueTryPush(CellSyncLFQueue* queue, const void* data)
{
    uint32_t q_ea = (uint32_t)(uintptr_t)queue;
    uint32_t d_ea = (uint32_t)(uintptr_t)data;
    if (!q_ea || !d_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    queue = (CellSyncLFQueue*)sync_guest_ptr(q_ea);
    data = sync_guest_ptr(d_ea);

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

    u32 tail = atomic_load_explicit(&queue->tail, memory_order_relaxed);
    if (SYNC_UNLIKELY(queue->elemSize != 16u))
        return sync_lfq_push_var_locked(queue, data, c, tail, depth);
    u8* dst = queue->buffer + (size_t)tail * 16u;
    memcpy(dst, data, 16u);
    if (++tail >= depth) tail = 0u;
    atomic_store_explicit(&queue->tail, tail, memory_order_relaxed);
    atomic_store_explicit(&queue->count, c + 1u, memory_order_release);

    queue_spinlock_release(&queue->lock);
    return CELL_OK;
}

static SYNC_NOINLINE s32 sync_lfq_pop_var_locked(CellSyncLFQueue* queue,
                                                 void* data,
                                                 u32 c, u32 head, u32 depth)
{
    const u32 elemSize = queue->elemSize;
    const u8* src = queue->buffer + (size_t)head * elemSize;
    memcpy(data, src, elemSize);
    if (++head >= depth) head = 0u;
    atomic_store_explicit(&queue->head, head, memory_order_relaxed);
    atomic_store_explicit(&queue->count, c - 1u, memory_order_release);
    queue_spinlock_release(&queue->lock);
    return sync_ret_opaque(CELL_OK);
}

static SYNC_NOINLINE s32 sync_lfq_pop_slow(CellSyncLFQueue* queue, void* data)
{
    const u32 depth    = queue->depth;
    const u32 elemSize = queue->elemSize;
    u8* const buf      = queue->buffer;
    uint32_t state     = 1u;

    for (;;) {
        /* Empty: poll the lock-free count before taking the spinlock again. */
        while (atomic_load_explicit(&queue->count, memory_order_relaxed) == 0u)
            state = sync_backoff(state);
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
            return sync_ret_opaque(CELL_OK);
        }
        queue_spinlock_release(&queue->lock);
    }
}

s32 cellSyncLFQueuePop(CellSyncLFQueue* queue, void* data)
{
    uint32_t q_ea = (uint32_t)(uintptr_t)queue;
    uint32_t d_ea = (uint32_t)(uintptr_t)data;
    if (!q_ea || !d_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    queue = (CellSyncLFQueue*)sync_guest_ptr(q_ea);
    data = sync_guest_ptr(d_ea);

    if (SYNC_LIKELY(atomic_load_explicit(&queue->lock, memory_order_relaxed) == 0u)) {
        unsigned int expected = 0u;
        if (SYNC_LIKELY(atomic_compare_exchange_weak_explicit(
                &queue->lock, &expected, 1u,
                memory_order_acquire, memory_order_relaxed))) {
            const u32 depth = queue->depth;
            u32 c = atomic_load_explicit(&queue->count, memory_order_relaxed);
            if (SYNC_LIKELY(c != 0u)) {
                u32 head = atomic_load_explicit(&queue->head, memory_order_relaxed);
                if (SYNC_UNLIKELY(queue->elemSize != 16u))
                    return sync_lfq_pop_var_locked(queue, data, c, head, depth);
                const u8* src = queue->buffer + (size_t)head * 16u;
                memcpy(data, src, 16u);
                if (++head >= depth) head = 0u;
                atomic_store_explicit(&queue->head, head, memory_order_relaxed);
                atomic_store_explicit(&queue->count, c - 1u, memory_order_release);
                queue_spinlock_release(&queue->lock);
                return CELL_OK;
            }
            queue_spinlock_release(&queue->lock);
        }
    }
    return sync_lfq_pop_slow(queue, data);
}

s32 cellSyncLFQueueTryPop(CellSyncLFQueue* queue, void* data)
{
    uint32_t q_ea = (uint32_t)(uintptr_t)queue;
    uint32_t d_ea = (uint32_t)(uintptr_t)data;
    if (!q_ea || !d_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    queue = (CellSyncLFQueue*)sync_guest_ptr(q_ea);
    data = sync_guest_ptr(d_ea);

    if (atomic_load_explicit(&queue->count, memory_order_relaxed) == 0u)
        return CELL_SYNC_ERROR_EMPTY;

    if (SYNC_UNLIKELY(!queue_spinlock_try_acquire(&queue->lock)))
        return CELL_SYNC_ERROR_BUSY;

    u32 c = atomic_load_explicit(&queue->count, memory_order_relaxed);
    if (SYNC_UNLIKELY(c == 0u)) {
        queue_spinlock_release(&queue->lock);
        return CELL_SYNC_ERROR_EMPTY;
    }

    const u32 depth = queue->depth;
    u32 head = atomic_load_explicit(&queue->head, memory_order_relaxed);
    if (SYNC_UNLIKELY(queue->elemSize != 16u))
        return sync_lfq_pop_var_locked(queue, data, c, head, depth);
    const u8* src = queue->buffer + (size_t)head * 16u;
    memcpy(data, src, 16u);
    if (++head >= depth) head = 0u;
    atomic_store_explicit(&queue->head, head, memory_order_relaxed);
    atomic_store_explicit(&queue->count, c - 1u, memory_order_release);

    queue_spinlock_release(&queue->lock);
    return CELL_OK;
}

s32 cellSyncLFQueueGetDirection(const CellSyncLFQueue* queue, u32* dir)
{
    uint32_t q_ea = (uint32_t)(uintptr_t)queue;
    uint32_t dir_ea = (uint32_t)(uintptr_t)dir;
    if (!q_ea || !dir_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    queue = (const CellSyncLFQueue*)sync_guest_ptr(q_ea);
    dir = (u32*)sync_guest_ptr(dir_ea);

    *dir = queue->direction;
    return CELL_OK;
}

s32 cellSyncLFQueueDepth(const CellSyncLFQueue* queue, u32* depth)
{
    uint32_t q_ea = (uint32_t)(uintptr_t)queue;
    uint32_t depth_ea = (uint32_t)(uintptr_t)depth;
    if (!q_ea || !depth_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    queue = (const CellSyncLFQueue*)sync_guest_ptr(q_ea);
    depth = (u32*)sync_guest_ptr(depth_ea);

    *depth = queue->depth;
    return CELL_OK;
}

s32 cellSyncLFQueueSize(CellSyncLFQueue* queue, u32* size)
{
    uint32_t q_ea = (uint32_t)(uintptr_t)queue;
    uint32_t size_ea = (uint32_t)(uintptr_t)size;
    if (!q_ea || !size_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    queue = (CellSyncLFQueue*)sync_guest_ptr(q_ea);
    size = (u32*)sync_guest_ptr(size_ea);

    *size = atomic_load_explicit(&queue->count, memory_order_acquire);
    return CELL_OK;
}

static SYNC_NOINLINE s32 sync_lfq_clear_slow(CellSyncLFQueue* queue)
{
    queue_spinlock_acquire(&queue->lock);
    atomic_store_explicit(&queue->head, 0u, memory_order_relaxed);
    atomic_store_explicit(&queue->tail, 0u, memory_order_relaxed);
    atomic_store_explicit(&queue->count, 0u, memory_order_release);
    queue_spinlock_release(&queue->lock);
    return sync_ret_opaque(CELL_OK);
}

s32 cellSyncLFQueueClear(CellSyncLFQueue* queue)
{
    uint32_t q_ea = (uint32_t)(uintptr_t)queue;
    if (!q_ea)
        return CELL_SYNC_ERROR_NULL_POINTER;
    queue = (CellSyncLFQueue*)sync_guest_ptr(q_ea);

    if (SYNC_LIKELY(atomic_load_explicit(&queue->lock, memory_order_relaxed) == 0u)) {
        unsigned int expected = 0u;
        if (SYNC_LIKELY(atomic_compare_exchange_weak_explicit(
                &queue->lock, &expected, 1u,
                memory_order_acquire, memory_order_relaxed))) {
            atomic_store_explicit(&queue->head, 0u, memory_order_relaxed);
            atomic_store_explicit(&queue->tail, 0u, memory_order_relaxed);
            atomic_store_explicit(&queue->count, 0u, memory_order_release);
            queue_spinlock_release(&queue->lock);
            return CELL_OK;
        }
    }
    return sync_lfq_clear_slow(queue);
}
