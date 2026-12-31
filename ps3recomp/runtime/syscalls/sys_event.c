/*
 * ps3recomp - Event queue and event flag syscalls (implementation)
 */

#include "sys_event.h"
#include "ps3emu/blood_hybrid.h"
#include "../ps3_log.h"
#include "sys_timer.h"             /* lv2_usec_deadline: sub-ms timed waits */
#include "../memory/vm.h"
#include "../spu/spu_workload.h"   /* spu_elf_image_size, spu_workload_dispatch_async */
#include <string.h>
#include <stdlib.h>               /* getenv */

#if defined(_MSC_VER)
#  include <intrin.h>
#  define EVT_ALIGN128 __declspec(align(128))
#  define EVT_LIKELY(x)   (x)
#  define EVT_UNLIKELY(x) (x)
#  define EVT_BSWAP32(x)  _byteswap_ulong((unsigned long)(x))
#  define EVT_BSWAP64(x)  _byteswap_uint64((unsigned long long)(x))
#  define EVT_LOAD_RLX32(p)        (*(const volatile int32_t*)(p))
#  define EVT_STORE_RLX32(p, v)    (*(volatile int32_t*)(p) = (int32_t)(v))
#  define EVT_LOAD_RLX64(p)        (*(const volatile uint64_t*)(p))
static __forceinline int32_t evt_load_acq32(const volatile int32_t* p) { int32_t v = *p; _ReadBarrier(); return v; }
static __forceinline void evt_store_rel32(volatile int32_t* p, int32_t v) { _WriteBarrier(); *p = v; }
static __forceinline uint64_t evt_load_acq64(const volatile uint64_t* p) { uint64_t v = *p; _ReadBarrier(); return v; }
static __forceinline void evt_store_rel64(volatile uint64_t* p, uint64_t v) { _WriteBarrier(); *p = v; }
#  define EVT_LOAD_ACQ32(p)        evt_load_acq32((const volatile int32_t*)(p))
#  define EVT_STORE_REL32(p, v)    evt_store_rel32((volatile int32_t*)(p), (int32_t)(v))
#  define EVT_LOAD_ACQ64(p)        evt_load_acq64((const volatile uint64_t*)(p))
#  define EVT_STORE_REL64(p, v)    evt_store_rel64((volatile uint64_t*)(p), (uint64_t)(v))
#  define EVT_FADD_I32(p, v)       ((int32_t)InterlockedExchangeAdd((volatile LONG*)(p), (LONG)(v)))
/* x64 seq_cst loads are plain loads plus compiler barriers; a locked cmpxchg
 * here would bounce the flag sidecar on every zero-waiter set. */
static __forceinline int32_t evt_load_sc32(const volatile int32_t* p) {
    int32_t v = *p;
    _ReadBarrier();
    _WriteBarrier();
    return v;
}
static __forceinline int32_t evt_fadd_sc32(volatile int32_t* p, int32_t v) {
    return (int32_t)InterlockedExchangeAdd((volatile LONG*)p, (LONG)v);
}
static __forceinline int evt_cas64(volatile uint64_t* p, uint64_t* exp, uint64_t des) {
    uint64_t prev = (uint64_t)InterlockedCompareExchange64((volatile LONG64*)p, (LONG64)des, (LONG64)*exp);
    if (prev == *exp) return 1;
    *exp = prev;
    return 0;
}
static __forceinline uint64_t evt_fand64(volatile uint64_t* p, uint64_t v) {
    return (uint64_t)InterlockedAnd64((volatile LONG64*)p, (LONG64)v);
}
#  define EVT_LOAD_SC32(p)         evt_load_sc32((const volatile int32_t*)(p))
#  define EVT_FADD_SC32(p, v)      evt_fadd_sc32((volatile int32_t*)(p), (int32_t)(v))
#  define EVT_CAS64(p, e, d)       evt_cas64((volatile uint64_t*)(p), (e), (uint64_t)(d))
#  define EVT_FAND64(p, v)         evt_fand64((volatile uint64_t*)(p), (uint64_t)(v))
#else
#  define EVT_ALIGN128 __attribute__((aligned(128)))
#  define EVT_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define EVT_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define EVT_BSWAP32(x)  __builtin_bswap32((uint32_t)(x))
#  define EVT_BSWAP64(x)  __builtin_bswap64((uint64_t)(x))
#  define EVT_LOAD_RLX32(p)        __atomic_load_n((p), __ATOMIC_RELAXED)
#  define EVT_STORE_RLX32(p, v)    __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  define EVT_LOAD_RLX64(p)        __atomic_load_n((p), __ATOMIC_RELAXED)
#  define EVT_LOAD_ACQ32(p)        __atomic_load_n((p), __ATOMIC_ACQUIRE)
#  define EVT_STORE_REL32(p, v)    __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#  define EVT_LOAD_ACQ64(p)        __atomic_load_n((p), __ATOMIC_ACQUIRE)
#  define EVT_STORE_REL64(p, v)    __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#  define EVT_FADD_I32(p, v)       __atomic_fetch_add((p), (v), __ATOMIC_RELAXED)
#  define EVT_LOAD_SC32(p)         __atomic_load_n((p), __ATOMIC_SEQ_CST)
#  define EVT_FADD_SC32(p, v)      __atomic_fetch_add((p), (v), __ATOMIC_SEQ_CST)
#  define EVT_CAS64(p, e, d)       __atomic_compare_exchange_n((p), (e), (d), 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED)
#  define EVT_FAND64(p, v)         __atomic_fetch_and((p), (v), __ATOMIC_RELEASE)
#endif

#if defined(_MSC_VER)
#  define EVT_NOINLINE __declspec(noinline)
#  define EVT_COLD     __declspec(noinline)
#  define EVT_NOIPA
#else
#  define EVT_NOINLINE __attribute__((noinline))
#  define EVT_COLD     __attribute__((noinline, cold))
#  if defined(__GNUC__) && !defined(__clang__)
#    define EVT_NOIPA  __attribute__((noipa))
#  else
#    define EVT_NOIPA
#  endif
#endif

/* Keep cold helper returns opaque to IPO so tail-called cold paths stay
 * tail jumps instead of forcing stack frames into the hot syscall entry. */
static volatile int64_t s_evt_cold_zero = 0;
static inline int64_t evt_cold_rc(int64_t rc)
{
    return rc + s_evt_cold_zero;
}

static inline uint64_t evt_atomic_or64(uint64_t* p, uint64_t v)
{
    uint64_t old = EVT_LOAD_RLX64(p);
    for (;;) {
        uint64_t nw = old | v;
        if (nw == old) return old;
        if (EVT_CAS64(p, &old, nw)) return old;
    }
}

static inline uint64_t evt_atomic_and64(uint64_t* p, uint64_t v)
{
#ifdef EVT_FAND64
    return EVT_FAND64(p, v);
#else
    uint64_t old = EVT_LOAD_RLX64(p);
    for (;;) {
        uint64_t nw = old & v;
        if (EVT_CAS64(p, &old, nw)) return old;
    }
#endif
}

/* All diagnostic getenv() checks are folded into one cached bitmask so the
 * hot receive/send paths pay a single relaxed atomic load instead of one
 * per diagnostic lever. */
enum {
    EVT_ENV_READY                = 0x80000000u,
    EVT_ENV_VERBOSE              = 1u << 0,
    EVT_ENV_PS3_WAITBT           = 1u << 1,
    EVT_ENV_YDKJ_SPUTASK         = 1u << 2,
    EVT_ENV_YDKJ_SPURS_READY     = 1u << 3,
    EVT_ENV_YDKJ_FAKECOMPLETE    = 1u << 4,
    EVT_ENV_YDKJ_HLE_DRAW        = 1u << 5,
    EVT_ENV_YDKJ_Q23STACK        = 1u << 6,
    EVT_ENV_PS3_EVT_RECV_TRACE   = 1u << 7,
    EVT_ENV_PS3_EVT_SEND_STACK   = 1u << 8,
    EVT_ENV_YDKJ_NO_PORTROUTE    = 1u << 9,
    EVT_ENV_PS3_EVF_OK_IF_MISSING= 1u << 10,
    EVT_ENV_PS3_EVF_FORCE        = 1u << 11,
    EVT_ENV_YDKJ_EVT_LENIENT     = 1u << 12,
    EVT_ENV_PS3_EVQSTAT          = 1u << 13,
    EVT_ENV_RECV_DIAG            = EVT_ENV_VERBOSE | EVT_ENV_PS3_WAITBT |
                                   EVT_ENV_YDKJ_SPUTASK | EVT_ENV_YDKJ_SPURS_READY |
                                   EVT_ENV_YDKJ_FAKECOMPLETE | EVT_ENV_YDKJ_HLE_DRAW |
                                   EVT_ENV_YDKJ_Q23STACK
};

static uint32_t s_evt_env_mask = 0;
static int      s_ps3_evqstat = 0;
static int      s_ps3_evt_recv_sel = 0;

static EVT_COLD void evt_env_init_slow(void)
{
    uint32_t m = 0;
    if (getenv("PS3_WAITBT"))             m |= EVT_ENV_PS3_WAITBT;
    if (getenv("YDKJ_SPUTASK"))           m |= EVT_ENV_YDKJ_SPUTASK;
    if (getenv("YDKJ_SPURS_READY"))       m |= EVT_ENV_YDKJ_SPURS_READY;
    if (getenv("YDKJ_FAKECOMPLETE"))      m |= EVT_ENV_YDKJ_FAKECOMPLETE;
    if (getenv("YDKJ_HLE_DRAW"))          m |= EVT_ENV_YDKJ_HLE_DRAW;
    if (getenv("YDKJ_Q23STACK"))          m |= EVT_ENV_YDKJ_Q23STACK;
    if (getenv("PS3_EVT_RECV_TRACE"))     m |= EVT_ENV_PS3_EVT_RECV_TRACE;
    if (getenv("PS3_EVT_SEND_STACK"))     m |= EVT_ENV_PS3_EVT_SEND_STACK;
    if (getenv("YDKJ_NO_PORTROUTE"))      m |= EVT_ENV_YDKJ_NO_PORTROUTE;
    if (getenv("PS3_EVF_OK_IF_MISSING"))  m |= EVT_ENV_PS3_EVF_OK_IF_MISSING;
    if (getenv("PS3_EVF_FORCE"))          m |= EVT_ENV_PS3_EVF_FORCE;
    if (getenv("YDKJ_EVT_LENIENT"))       m |= EVT_ENV_YDKJ_EVT_LENIENT;
    const char* e = getenv("PS3_EVQSTAT");
    if (e) {
        int v = atoi(e);
        s_ps3_evqstat = (v > 0) ? v : 2000;
        m |= EVT_ENV_PS3_EVQSTAT;
    } else {
        s_ps3_evqstat = 0;
    }
    e = getenv("PS3_EVT_RECV");
    s_ps3_evt_recv_sel = !e ? 1 : (strcmp(e, "all") == 0 ? -1 : atoi(e));
    const char* ve = getenv("PS3_VERBOSE");
    int verbose = ve ? (ve[0] && ve[0] != '0') : !PS3_ISATTY_STDERR();
    if (verbose) m |= EVT_ENV_VERBOSE;
    EVT_STORE_REL32((int32_t*)&s_evt_env_mask, (int32_t)(m | EVT_ENV_READY));
}

#ifdef _WIN32
static INIT_ONCE s_evt_env_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK evt_env_once_cb(PINIT_ONCE o, PVOID p, PVOID* c)
{
    (void)o; (void)p; (void)c;
    evt_env_init_slow();
    return TRUE;
}
static inline void evt_env_init_once(void)
{
    InitOnceExecuteOnce(&s_evt_env_once, evt_env_once_cb, NULL, NULL);
}
#else
static pthread_once_t s_evt_env_once = PTHREAD_ONCE_INIT;
static inline void evt_env_init_once(void)
{
    pthread_once(&s_evt_env_once, evt_env_init_slow);
}
#endif

static inline uint32_t evt_env_mask(void)
{
    uint32_t v = (uint32_t)EVT_LOAD_ACQ32((int32_t*)&s_evt_env_mask);
    if (EVT_UNLIKELY((v & EVT_ENV_READY) == 0)) {
        evt_env_init_once();
        v = (uint32_t)EVT_LOAD_RLX32((int32_t*)&s_evt_env_mask);
    }
    return v;
}

static EVT_COLD EVT_NOIPA int64_t evt_port_send_init_dispatch(ppu_context* ctx)
{
    evt_env_init_once();
    return sys_event_port_send(ctx);
}

/* Recorded by sys_spu_thread_initialize (lv2_register.c): the SPURS kernel
 * context EA the title's SPU task runtime is dispatched against. */
uint32_t g_ydkj_spurs_ctx_ea = 0;
/* Optional title-set hook to run the real lifted SPURS kernel on an SPU thread. */
void (*g_spurs_kernel_hook)(uint32_t) = 0;

/* ---------------------------------------------------------------------------
 * Globals
 * -----------------------------------------------------------------------*/
EVT_ALIGN128 sys_event_queue_info g_sys_event_queues[SYS_EVENT_QUEUE_MAX];
EVT_ALIGN128 sys_event_port_info  g_sys_event_ports[SYS_EVENT_PORT_MAX];
EVT_ALIGN128 sys_event_flag_info  g_sys_event_flags[SYS_EVENT_FLAG_MAX];

/* 128-byte-aligned sidecar with a 512-byte power-of-two stride: line 0 holds
 * one slot's waiter count + persistent-init flag, and its native mutex and
 * native condvar each occupy their own 128B line. This eliminates false
 * sharing across 64B (x86-64) and 128B (ARM64/Apple) cache lines, turns slot
 * indexing into a single shift, lets event_queue_push / event_flag_set skip
 * futex/condvar wake syscalls when no threads are parked, and keeps native
 * primitives initialized once per slot across queue/flag recycling, just like
 * sys_mutex.c/sys_cond.c. */
#ifdef _WIN32
typedef CRITICAL_SECTION   evt_lock_t;
typedef CONDITION_VARIABLE evt_cond_t;
#else
typedef pthread_mutex_t    evt_lock_t;
typedef pthread_cond_t     evt_cond_t;
#endif

typedef union evt_native_line {
    evt_lock_t lock;
    evt_cond_t cv;
    uint8_t    pad[128];
} evt_native_line;

typedef struct evt_fast_slot {
    int32_t         waiters;
    int32_t         initialized;
    uint8_t         pad0[128 - 8];
    evt_native_line lock_line;
    evt_native_line cv_line;
    uint8_t         pad1[128];
} evt_fast_slot;

static EVT_ALIGN128 evt_fast_slot s_queue_fast[SYS_EVENT_QUEUE_MAX];
static EVT_ALIGN128 evt_fast_slot s_flag_fast[SYS_EVENT_FLAG_MAX];

static inline evt_lock_t* evt_lock(evt_fast_slot* s) { return &s->lock_line.lock; }
static inline evt_cond_t* evt_cond(evt_fast_slot* s) { return &s->cv_line.cv; }

/* O(1) ipc_key -> queue_id hash map (256 slots, 4 KiB total, fits in L1d). */
#define EVT_KEY_MAP_SIZE 256u
#define EVT_KEY_MAP_MASK (EVT_KEY_MAP_SIZE - 1u)
typedef struct evt_key_entry {
    uint64_t key;
    uint32_t qid;      /* 0 = empty, 0xFFFFFFFF = tombstone, else 1..MAX */
    uint32_t pad;
} evt_key_entry;
static EVT_ALIGN128 evt_key_entry s_queue_key_map[EVT_KEY_MAP_SIZE];
static int s_queue_alloc_hint = 0;
static int s_port_alloc_hint  = 0;
static int s_flag_alloc_hint  = 0;

static inline uint32_t evt_hash_key(uint64_t key)
{
    key ^= key >> 30;
    key *= 0xbf58476d1ce4e5b9ULL;
    key ^= key >> 27;
    key *= 0x94d049bb133111ebULL;
    key ^= key >> 31;
    return (uint32_t)key & EVT_KEY_MAP_MASK;
}

static void evt_key_map_insert(uint64_t key, uint32_t qid)
{
    if (key == 0) return;
    uint32_t h = evt_hash_key(key);
    int first_tomb = -1;
    for (uint32_t i = 0; i < EVT_KEY_MAP_SIZE; i++) {
        uint32_t s = (h + i) & EVT_KEY_MAP_MASK;
        uint32_t cur = s_queue_key_map[s].qid;
        if (cur == 0) {
            uint32_t dst = (first_tomb >= 0) ? (uint32_t)first_tomb : s;
            s_queue_key_map[dst].key = key;
            EVT_STORE_REL32(&s_queue_key_map[dst].qid, (int32_t)qid);
            return;
        }
        if (cur == 0xFFFFFFFFu) {
            if (first_tomb < 0) first_tomb = (int)s;
        } else if (s_queue_key_map[s].key == key) {
            EVT_STORE_REL32(&s_queue_key_map[s].qid, (int32_t)qid);
            return;
        }
    }
    if (first_tomb >= 0) {
        s_queue_key_map[first_tomb].key = key;
        EVT_STORE_REL32(&s_queue_key_map[first_tomb].qid, (int32_t)qid);
    }
}

static void evt_key_map_remove(uint64_t key, uint32_t qid)
{
    if (key == 0) return;
    uint32_t h = evt_hash_key(key);
    for (uint32_t i = 0; i < EVT_KEY_MAP_SIZE; i++) {
        uint32_t s = (h + i) & EVT_KEY_MAP_MASK;
        uint32_t cur = s_queue_key_map[s].qid;
        if (cur == 0) return;
        if (cur == qid && s_queue_key_map[s].key == key) {
            EVT_STORE_REL32(&s_queue_key_map[s].qid, (int32_t)0xFFFFFFFFu);
            return;
        }
    }
}

static inline int evt_ring_next(int idx, int cap)
{
    int next = idx + 1;
    return (next >= cap) ? 0 : next;
}

/* Table lock for allocation */
#ifdef _WIN32
static CRITICAL_SECTION s_evt_table_lock;
static int              s_evt_table_lock_init = 0;
#else
static pthread_mutex_t  s_evt_table_lock = PTHREAD_MUTEX_INITIALIZER;
#endif

static void evt_table_lock(void)
{
#ifdef _WIN32
    if (!s_evt_table_lock_init) {
        InitializeCriticalSection(&s_evt_table_lock);
        s_evt_table_lock_init = 1;
    }
    EnterCriticalSection(&s_evt_table_lock);
#else
    pthread_mutex_lock(&s_evt_table_lock);
#endif
}

static void evt_table_unlock(void)
{
#ifdef _WIN32
    LeaveCriticalSection(&s_evt_table_lock);
#else
    pthread_mutex_unlock(&s_evt_table_lock);
#endif
}

static inline void write_be32(uint32_t addr, uint32_t val)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    val = EVT_BSWAP32(val);
#endif
    memcpy(vm_to_host(addr), &val, 4);
}

static inline uint32_t evt_read_be32_raw(const uint8_t* p)
{
    uint32_t v;
    memcpy(&v, p, 4);
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    v = EVT_BSWAP32(v);
#endif
    return v;
}

static inline void evt_write_be64_ptr(uint8_t* p, uint64_t v)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    v = EVT_BSWAP64(v);
#endif
    memcpy(p, &v, 8);
}

/* Store one 32-byte big-endian event from guest queue storage to host memory.
 * Little-endian x86 gets SSSE3/AVX2 byte-shuffle copies where the compiler is
 * targeting them, AArch64 uses baseline NEON vrev64, and every other target
 * (including MSVC without AVX2 and big-endian hosts) uses the scalar path. */
#if (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32))
#  define EVT_HOST_NEEDS_BSWAP 1
#endif
#if defined(EVT_HOST_NEEDS_BSWAP) && \
    (defined(__AVX2__) || (defined(_MSC_VER) && defined(_M_AVX2)) || \
     defined(__SSSE3__) || (defined(__aarch64__) || defined(_M_ARM64)))
#  define EVT_STORE_EVENT_SIMD 1
#  if defined(__aarch64__) || defined(_M_ARM64)
#    include <arm_neon.h>
#  else
#    include <immintrin.h>
#  endif
#endif

#ifdef EVT_STORE_EVENT_SIMD
static inline void evt_store_event_be(uint8_t* dst, const uint8_t* src)
{
#if defined(__AVX2__) || (defined(_MSC_VER) && defined(_M_AVX2))
    const __m256i mask = _mm256_setr_epi8(
        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8,
        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);
    __m256i v = _mm256_loadu_si256((const __m256i*)src);
    _mm256_storeu_si256((__m256i*)dst, _mm256_shuffle_epi8(v, mask));
#elif defined(__SSSE3__)
    const __m128i mask = _mm_setr_epi8(
        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);
    __m128i lo = _mm_loadu_si128((const __m128i*)src);
    __m128i hi = _mm_loadu_si128((const __m128i*)(src + 16));
    _mm_storeu_si128((__m128i*)dst, _mm_shuffle_epi8(lo, mask));
    _mm_storeu_si128((__m128i*)(dst + 16), _mm_shuffle_epi8(hi, mask));
#elif defined(__aarch64__) || defined(_M_ARM64)
    uint8x16_t lo = vld1q_u8(src);
    uint8x16_t hi = vld1q_u8(src + 16);
    vst1q_u8(dst, vrev64q_u8(lo));
    vst1q_u8(dst + 16, vrev64q_u8(hi));
#endif
}
#endif

#ifndef _WIN32
/* Queue/flag condition variables use CLOCK_MONOTONIC where available. */
static inline void evt_deadline_from_usec(uint64_t usec, struct timespec* ts)
{
#if !defined(__APPLE__) && defined(CLOCK_MONOTONIC)
    clock_gettime(CLOCK_MONOTONIC, ts);
#else
    clock_gettime(CLOCK_REALTIME, ts);
#endif
    ts->tv_sec  += (time_t)(usec / 1000000ULL);
    ts->tv_nsec += (long)((usec % 1000000ULL) * 1000ULL);
    if (ts->tv_nsec >= 1000000000L) {
        ts->tv_sec++;
        ts->tv_nsec -= 1000000000L;
    }
}
#endif

static EVT_COLD void evt_init_queue_locks(evt_fast_slot* ws)
{
#ifdef _WIN32
    InitializeCriticalSection(evt_lock(ws));
    InitializeConditionVariable(evt_cond(ws));
#else
    pthread_mutex_init(evt_lock(ws), NULL);
#if !defined(__APPLE__) && defined(CLOCK_MONOTONIC)
    pthread_condattr_t cattr;
    pthread_condattr_init(&cattr);
    pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
    pthread_cond_init(evt_cond(ws), &cattr);
    pthread_condattr_destroy(&cattr);
#else
    pthread_cond_init(evt_cond(ws), NULL);
#endif
#endif
}

static EVT_COLD void evt_init_flag_locks(evt_fast_slot* ws)
{
#ifdef _WIN32
    InitializeCriticalSection(evt_lock(ws));
    InitializeConditionVariable(evt_cond(ws));
#else
    pthread_mutex_init(evt_lock(ws), NULL);
#if !defined(__APPLE__) && defined(CLOCK_MONOTONIC)
    pthread_condattr_t cattr;
    pthread_condattr_init(&cattr);
    pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
    pthread_cond_init(evt_cond(ws), &cattr);
    pthread_condattr_destroy(&cattr);
#else
    pthread_cond_init(evt_cond(ws), NULL);
#endif
#endif
}

/* =========================================================================
 * EVENT QUEUES
 * ========================================================================= */

/* ---------------------------------------------------------------------------
 * sys_event_queue_create
 *
 * r3 = pointer to receive queue ID (u32*)
 * r4 = pointer to attribute struct
 * r5 = key (u64)
 * r6 = size (s32)
 * -----------------------------------------------------------------------*/
/* Create a queue directly, without a guest ppu_context.
 *
 * HLE libraries sometimes have to CREATE a queue rather than merely find one:
 * cellAudioCreateNotifyEventQueue hands the game back a queue id + key that the
 * game then blocks on. Without this the game receives on an id nothing ever
 * created and gets ESRCH forever -- YDKJ printed 1.7 MILLION "LIBAUDIO DROPOUT"
 * lines a run that way. Returns the queue id, or 0 if the table is full. */
uint32_t sys_event_queue_create_direct(uint64_t key, int32_t size)
{
    if (size <= 0 || size > SYS_EVENT_QUEUE_BUF_MAX)
        size = SYS_EVENT_QUEUE_BUF_MAX;

    evt_table_lock();
    int slot = -1;
    int start = s_queue_alloc_hint;
    for (int n = 0; n < SYS_EVENT_QUEUE_MAX; n++) {
        int i = (start + n) & (SYS_EVENT_QUEUE_MAX - 1);
        if (!g_sys_event_queues[i].active) { slot = i; break; }
    }
    if (slot < 0) { evt_table_unlock(); return 0; }
    s_queue_alloc_hint = (slot + 1) & (SYS_EVENT_QUEUE_MAX - 1);

    sys_event_queue_info* q = &g_sys_event_queues[slot];
    evt_fast_slot* ws = &s_queue_fast[slot];
    if (!ws->initialized) {
        evt_init_queue_locks(ws);
        ws->initialized = 1;
    }

    /* Only the small metadata area is reset; the 4 KiB event ring and the
     * persistent host lock/condvar are deliberately left untouched. */
#ifdef _WIN32
    EnterCriticalSection(evt_lock(ws));
#else
    pthread_mutex_lock(evt_lock(ws));
#endif
    ws->waiters = 0;
    q->protocol = 0;
    q->type     = SYS_PPU_QUEUE;
    memset(q->name, 0, sizeof(q->name));
    q->key      = key;
    q->capacity = size;
    q->head     = 0;
    q->tail     = 0;
    EVT_STORE_RLX32(&q->count, 0);
    q->cancelled = 0;
    EVT_STORE_REL32(&q->active, 1);
#ifdef _WIN32
    LeaveCriticalSection(evt_lock(ws));
#else
    pthread_mutex_unlock(evt_lock(ws));
#endif

    evt_key_map_insert(key, (uint32_t)(slot + 1));
    evt_table_unlock();

    fprintf(stderr, "[evt] queue_create_direct -> id=%d key=0x%llX size=%d\n",
            slot + 1, (unsigned long long)key, size);
    return (uint32_t)(slot + 1);
}

int64_t sys_event_queue_create(ppu_context* ctx)
{
    uint32_t id_out_addr = LV2_ARG_PTR(ctx, 0);
    uint32_t attr_addr   = LV2_ARG_PTR(ctx, 1);
    uint64_t key         = LV2_ARG_U64(ctx, 2);
    int32_t  size        = LV2_ARG_S32(ctx, 3);

    if (size <= 0 || size > SYS_EVENT_QUEUE_BUF_MAX)
        size = SYS_EVENT_QUEUE_BUF_MAX;

    uint32_t proto = 0;
    int32_t  qtype = SYS_PPU_QUEUE;
    char     name[8] = {0};
    if (attr_addr != 0) {
        const uint8_t* attr_raw = (const uint8_t*)vm_to_host(attr_addr);
        proto = evt_read_be32_raw(attr_raw);
        qtype = (int32_t)evt_read_be32_raw(attr_raw + 4);
        memcpy(name, attr_raw + 8, 8);
    }

    evt_table_lock();

    int slot = -1;
    int start = s_queue_alloc_hint;
    for (int n = 0; n < SYS_EVENT_QUEUE_MAX; n++) {
        int i = (start + n) & (SYS_EVENT_QUEUE_MAX - 1);
        if (!g_sys_event_queues[i].active) { slot = i; break; }
    }
    if (slot < 0) {
        evt_table_unlock();
        return (int64_t)(int32_t)CELL_EAGAIN;
    }
    s_queue_alloc_hint = (slot + 1) & (SYS_EVENT_QUEUE_MAX - 1);

    sys_event_queue_info* q = &g_sys_event_queues[slot];
    evt_fast_slot* ws = &s_queue_fast[slot];
    if (!ws->initialized) {
        evt_init_queue_locks(ws);
        ws->initialized = 1;
    }

#ifdef _WIN32
    EnterCriticalSection(evt_lock(ws));
#else
    pthread_mutex_lock(evt_lock(ws));
#endif
    ws->waiters = 0;
    q->protocol = proto;
    q->type     = qtype;
    memcpy(q->name, name, 8);
    q->key      = key;
    q->capacity = size;
    q->head     = 0;
    q->tail     = 0;
    EVT_STORE_RLX32(&q->count, 0);
    q->cancelled = 0;
    EVT_STORE_REL32(&q->active, 1);
#ifdef _WIN32
    LeaveCriticalSection(evt_lock(ws));
#else
    pthread_mutex_unlock(evt_lock(ws));
#endif

    uint32_t queue_id = (uint32_t)(slot + 1);
    evt_key_map_insert(key, queue_id);
    evt_table_unlock();

    if (id_out_addr != 0) {
        write_be32(id_out_addr, queue_id);
    }
    fprintf(stderr, "[evt] queue_create -> id=%d key=0x%llX size=%d\n",
            (int)queue_id, (unsigned long long)key, size);
    return CELL_OK;
}

int64_t sys_event_queue_destroy(ppu_context* ctx)
{
    uint32_t queue_id = LV2_ARG_U32(ctx, 0);

    if (queue_id == 0 || queue_id > SYS_EVENT_QUEUE_MAX)
        return (evt_env_mask() & EVT_ENV_YDKJ_EVT_LENIENT) ? CELL_OK : (int64_t)(int32_t)CELL_ESRCH;

    evt_table_lock();

    sys_event_queue_info* q = &g_sys_event_queues[queue_id - 1];
    evt_fast_slot* ws = &s_queue_fast[queue_id - 1];
    if (!EVT_LOAD_ACQ32(&q->active)) {
        evt_table_unlock();
        return (evt_env_mask() & EVT_ENV_YDKJ_EVT_LENIENT) ? CELL_OK : (int64_t)(int32_t)CELL_ESRCH;
    }

#ifdef _WIN32
    EnterCriticalSection(evt_lock(ws));
#else
    pthread_mutex_lock(evt_lock(ws));
#endif
    if (EVT_UNLIKELY(ws->waiters > 0)) {
#ifdef _WIN32
        LeaveCriticalSection(evt_lock(ws));
#else
        pthread_mutex_unlock(evt_lock(ws));
#endif
        evt_table_unlock();
        return (int64_t)(int32_t)CELL_EBUSY;
    }
    uint64_t old_key = q->key;
    EVT_STORE_REL32(&q->active, 0);
#ifdef _WIN32
    LeaveCriticalSection(evt_lock(ws));
#else
    pthread_mutex_unlock(evt_lock(ws));
#endif
    evt_key_map_remove(old_key, queue_id);

    evt_table_unlock();
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_event_queue_receive
 *
 * r3 = queue_id
 * r4 = pointer to sys_event_t in guest memory
 * r5 = timeout_usec (0 = infinite)
 * -----------------------------------------------------------------------*/
/* A queue has a producer again (SPURS re-attach after a finalize). Without this
 * the cancel is permanent: the flag survives, every later receive fails, and a
 * title that tears its audio down and brings it back never runs again. */
void sys_event_queue_uncancel_by_id(uint32_t queue_id)
{
    if (queue_id == 0 || queue_id > SYS_EVENT_QUEUE_MAX) return;
    sys_event_queue_info* q = &g_sys_event_queues[queue_id - 1];
    evt_fast_slot* ws = &s_queue_fast[queue_id - 1];
    if (!EVT_LOAD_ACQ32(&q->active) || !q->cancelled) return;
#ifdef _WIN32
    EnterCriticalSection(evt_lock(ws));
#else
    pthread_mutex_lock(evt_lock(ws));
#endif
    if (!EVT_LOAD_RLX32(&q->active)) {
#ifdef _WIN32
        LeaveCriticalSection(evt_lock(ws));
#else
        pthread_mutex_unlock(evt_lock(ws));
#endif
        return;
    }
    q->cancelled = 0;
#ifdef _WIN32
    LeaveCriticalSection(evt_lock(ws));
#else
    pthread_mutex_unlock(evt_lock(ws));
#endif
    fprintf(stderr, "[evt] queue %u un-cancelled (producer attached again)\n", queue_id);
}

void sys_event_queue_cancel_by_id(uint32_t queue_id)
{
    if (queue_id == 0 || queue_id > SYS_EVENT_QUEUE_MAX) return;
    sys_event_queue_info* q = &g_sys_event_queues[queue_id - 1];
    evt_fast_slot* ws = &s_queue_fast[queue_id - 1];
    if (!EVT_LOAD_ACQ32(&q->active)) return;

#ifdef _WIN32
    EnterCriticalSection(evt_lock(ws));
#else
    pthread_mutex_lock(evt_lock(ws));
#endif
    if (!EVT_LOAD_RLX32(&q->active)) {
#ifdef _WIN32
        LeaveCriticalSection(evt_lock(ws));
#else
        pthread_mutex_unlock(evt_lock(ws));
#endif
        return;
    }
    q->cancelled = 1;
    int wake = (ws->waiters > 0);
#ifdef _WIN32
    LeaveCriticalSection(evt_lock(ws));
    if (wake) WakeAllConditionVariable(evt_cond(ws));   /* every waiter, not one */
#else
    pthread_mutex_unlock(evt_lock(ws));
    if (wake) pthread_cond_broadcast(evt_cond(ws));
#endif
    fprintf(stderr, "[evt] queue %u cancelled (producer gone) -- waiters released\n",
            queue_id);
}

static EVT_COLD void evt_queue_recv_diag(ppu_context* ctx)
{
    uint32_t queue_id = LV2_ARG_U32(ctx, 0);
    uint64_t timeout_us = LV2_ARG_U64(ctx, 2);
    uint32_t env = (uint32_t)EVT_LOAD_RLX32((int32_t*)&s_evt_env_mask);
    if (EVT_UNLIKELY(env & EVT_ENV_VERBOSE))
        fprintf(stderr, "[WAIT] event_queue_receive(q=%u timeout=%llu) tid=%llu cia=0x%08X lr=0x%08X\n",
                queue_id, (unsigned long long)timeout_us,
                (unsigned long long)ctx->thread_id, (uint32_t)ctx->cia, (uint32_t)ctx->lr);

    /* PS3_WAITBT: one-shot guest-stack dump per (tid,queue) so we can name the
     * exact game function the main thread is stuck polling in the flip loop. */
    if (EVT_UNLIKELY(env & EVT_ENV_PS3_WAITBT)) {
        static unsigned char seen[8][8] = {{0}};
        unsigned t = (unsigned)ctx->thread_id & 7, qk = queue_id & 7;
        if (!seen[t][qk]) {
            seen[t][qk] = 1;
            extern void ppu_dump_guest_stack(ppu_context*, const char*);
            char tag[48]; snprintf(tag, sizeof tag, "waitbt tid=%u q=%u", t, queue_id);
            ppu_dump_guest_stack(ctx, tag);
        }
    }
}

static EVT_COLD void evt_queue_invalid_id_yield(ppu_context* ctx)
{
    uint32_t queue_id = LV2_ARG_U32(ctx, 0);
#ifdef _WIN32
    SwitchToThread();
#else
    sched_yield();
#endif
    /* WAITBT_EVERY=<n>: the same dump, but every nth wait per (tid,queue)
     * instead of once. The one-shot above names where a thread FIRST parks,
     * which is a boot-time answer; when a title runs for a while and then stops
     * doing something, the question is where it is parked at the END, and the
     * last dump in the log answers that. */
    static int every = -1;
    if (every < 0) { const char* e = getenv("WAITBT_EVERY"); every = e ? atoi(e) : 0; }
    if (every > 0) {
        static unsigned n[8][8] = {{0}};
        unsigned t = (unsigned)ctx->thread_id & 7, qk = queue_id & 7;
        if ((n[t][qk]++ % (unsigned)every) == 0) {
            extern void ppu_dump_guest_stack(ppu_context*, const char*);
            char tag[64];
            snprintf(tag, sizeof tag, "wait#%u tid=%u q=%u",
                     n[t][qk] - 1u, t, queue_id);
            ppu_dump_guest_stack(ctx, tag);
        }
    }
}

static EVT_COLD int evt_queue_recv_ydkj_shim(ppu_context* ctx)
{
    uint32_t queue_id   = LV2_ARG_U32(ctx, 0);
    uint32_t event_addr = LV2_ARG_PTR(ctx, 1);
    uint64_t timeout_us = LV2_ARG_U64(ctx, 2);
    uint32_t env = (uint32_t)EVT_LOAD_RLX32((int32_t*)&s_evt_env_mask);
    sys_event_queue_info* q = &g_sys_event_queues[queue_id - 1];
    if (!EVT_LOAD_ACQ32(&q->active)) return 0;
    if (EVT_UNLIKELY(env & EVT_ENV_YDKJ_SPUTASK) && timeout_us == 0 && g_ydkj_spurs_ctx_ea) {
        static int s_fired = 0;
        if (!s_fired) {
            s_fired = 1;
            extern uint8_t* vm_base;
            extern int spu_workload_dispatch_async(const uint8_t*, uint32_t, uint32_t);
            const uint8_t* elf = vm_base + 0x004F5F80u;
            size_t sz = spu_elf_image_size(elf, 2u * 1024 * 1024);
            fprintf(stderr, "[ydkj] block on q=%u -> dispatch real SPU task runtime "
                    "(img@0x4F5F80 sz=%zu ctx=0x%08X)\n", queue_id, sz, g_ydkj_spurs_ctx_ea);
            if (sz) spu_workload_dispatch_async(elf, (uint32_t)sz, g_ydkj_spurs_ctx_ea);
        }
    }

    if (EVT_UNLIKELY(env & EVT_ENV_YDKJ_SPURS_READY) && (queue_id == 1 || queue_id == 4)
            && timeout_us == 0 && EVT_LOAD_RLX32(&q->count) == 0) {
        static int s_fire[8] = {0};
        if (s_fire[queue_id] < 64) {
            s_fire[queue_id]++;
            if (event_addr != 0) {
                uint8_t* out = (uint8_t*)vm_to_host(event_addr);
                const char* d2s = getenv("YDKJ_RDY_D2");
                uint64_t d2 = d2s ? (uint64_t)strtoull(d2s, 0, 0) : 1ULL;
                evt_write_be64_ptr(out + 0,  0);
                evt_write_be64_ptr(out + 8,  0);
                evt_write_be64_ptr(out + 16, d2);
                evt_write_be64_ptr(out + 24, 0);
            }
            fprintf(stderr, "[ydkj] SPURS_READY: synthesized ready event on q=%u (#%d)\n",
                    queue_id, s_fire[queue_id]);
            return 1;
        }
    }

    if (EVT_UNLIKELY(env & EVT_ENV_YDKJ_FAKECOMPLETE) && (queue_id == 2 || queue_id == 3) && EVT_LOAD_RLX32(&q->count) == 0) {
        if (event_addr != 0) {
            memset(vm_to_host(event_addr), 0, 32);
        }
        return 1;
    }
    if (EVT_UNLIKELY(env & EVT_ENV_YDKJ_HLE_DRAW) && queue_id == 1 && timeout_us == 0 && EVT_LOAD_RLX32(&q->count) == 0) {
        static int s_n1 = 0;
        if (s_n1 < 256) { s_n1++;
            if (event_addr != 0) {
                memset(vm_to_host(event_addr), 0, 32);
            }
            return 1;
        }
    }
    if (EVT_UNLIKELY((env & EVT_ENV_YDKJ_Q23STACK) && (queue_id == 2 || queue_id == 3))) {
#ifdef _WIN32
        static int _gs23 = 0; if ((_gs23 < 4 && _gs23++ < 4)) {
            void* fr[48]; unsigned short n=RtlCaptureStackBackTrace(0,48,fr,0);
            char* base=(char*)GetModuleHandleA(0);
            char ln[1000]; int p=snprintf(ln,sizeof ln,"[Q23STACK q=%u] host RVAs:",queue_id);
            for(unsigned short i=0;i<n && p<920;i++) p+=snprintf(ln+p,sizeof(ln)-p," %llX",(unsigned long long)((char*)fr[i]-base));
            fprintf(stderr,"%s\n",ln);
        }
#endif
    }
    return 0;
}

static EVT_COLD void evt_queue_recv_trace(uint32_t queue_id,
                                           uint64_t source, uint64_t data1,
                                           uint64_t data2)
{
    static int _r = 0;
    if (EVT_LOAD_RLX32(&_r) < 60 && EVT_FADD_I32(&_r, 1) < 60)
        fprintf(stderr,
            "[RECV] q=%u source=0x%llX data1=0x%llX data2=0x%llX\n", queue_id,
            (unsigned long long)source, (unsigned long long)data1,
            (unsigned long long)data2);
}

static EVT_COLD void evt_queue_recv_sel_trace(ppu_context* ctx, uint32_t queue_id,
                                               int32_t q_count_after)
{
    static int _r = 0;
    if (EVT_LOAD_RLX32(&_r) < 64) {
        int prev = EVT_FADD_I32(&_r, 1);
        if (prev < 64)
            fprintf(stderr, "[evt] q=%u receive RETURNED to tid=%llu: src=0x%llX d1=0x%llX d2=0x%llX d3=0x%llX (qcount now %u)\n",
                    queue_id,
                    (unsigned long long)ctx->thread_id,
                    (unsigned long long)ctx->gpr[4], (unsigned long long)ctx->gpr[5],
                    (unsigned long long)ctx->gpr[6], (unsigned long long)ctx->gpr[7],
                    (unsigned)q_count_after);
        if (prev >= 63) EVT_STORE_RLX32(&s_ps3_evt_recv_sel, 0);
    }
}

/* Store the dequeued event into the guest frame while still holding the
 * queue lock: the payload never has to survive the unlock call, shrinking
 * the blocking receive hot path's frame and spill traffic.  Copying the
 * contiguous sys_event_t keeps both the guest frame update and the SIMD
 * endian-swapped guest write reading each source word once. */
static inline void evt_queue_recv_store(ppu_context* ctx, uint32_t event_addr,
                                        const sys_event_t* ev)
{
#if defined(EVT_HOST_NEEDS_BSWAP) && \
    (defined(__AVX2__) || (defined(_MSC_VER) && defined(_M_AVX2)))
    __m256i v = _mm256_loadu_si256((const __m256i*)ev);
    _mm256_storeu_si256((__m256i*)&ctx->gpr[4], v);
    if (event_addr != 0) {
        const __m256i mask = _mm256_setr_epi8(
            7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8,
            7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);
        _mm256_storeu_si256((__m256i*)vm_to_host(event_addr),
                            _mm256_shuffle_epi8(v, mask));
    }
#elif defined(EVT_HOST_NEEDS_BSWAP) && defined(__SSSE3__)
    const __m128i mask = _mm_setr_epi8(
        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);
    __m128i lo = _mm_loadu_si128((const __m128i*)ev);
    __m128i hi = _mm_loadu_si128((const __m128i*)((const uint8_t*)ev + 16));
    _mm_storeu_si128((__m128i*)&ctx->gpr[4], lo);
    _mm_storeu_si128((__m128i*)&ctx->gpr[6], hi);
    if (event_addr != 0) {
        uint8_t* out = (uint8_t*)vm_to_host(event_addr);
        _mm_storeu_si128((__m128i*)out, _mm_shuffle_epi8(lo, mask));
        _mm_storeu_si128((__m128i*)(out + 16), _mm_shuffle_epi8(hi, mask));
    }
#elif defined(EVT_HOST_NEEDS_BSWAP) && \
      (defined(__aarch64__) || defined(_M_ARM64))
    const uint8_t* src = (const uint8_t*)ev;
    uint8x16_t lo = vld1q_u8(src);
    uint8x16_t hi = vld1q_u8(src + 16);
    vst1q_u8((uint8_t*)&ctx->gpr[4], lo);
    vst1q_u8((uint8_t*)&ctx->gpr[6], hi);
    if (event_addr != 0) {
        uint8_t* out = (uint8_t*)vm_to_host(event_addr);
        vst1q_u8(out, vrev64q_u8(lo));
        vst1q_u8(out + 16, vrev64q_u8(hi));
    }
#else
    uint64_t source = ev->source;
    uint64_t data1  = ev->data1;
    uint64_t data2  = ev->data2;
    uint64_t data3  = ev->data3;
    ctx->gpr[4] = source;
    ctx->gpr[5] = data1;
    ctx->gpr[6] = data2;
    ctx->gpr[7] = data3;
    if (event_addr != 0) {
        uint8_t* out = (uint8_t*)vm_to_host(event_addr);
        evt_write_be64_ptr(out + 0,  source);
        evt_write_be64_ptr(out + 8,  data1);
        evt_write_be64_ptr(out + 16, data2);
        evt_write_be64_ptr(out + 24, data3);
    }
#endif
}

static EVT_COLD EVT_NOIPA void evt_queue_recv_trace_after(ppu_context* ctx,
                                                          uint32_t queue_id,
                                                          uint32_t env,
                                                          int32_t q_count_after)
{
    if (EVT_UNLIKELY(env & EVT_ENV_PS3_EVT_RECV_TRACE))
        evt_queue_recv_trace(queue_id, ctx->gpr[4], ctx->gpr[5], ctx->gpr[6]);
    int sel = EVT_LOAD_RLX32(&s_ps3_evt_recv_sel);
    if (EVT_UNLIKELY(sel == -1 || (int)queue_id == sel))
        evt_queue_recv_sel_trace(ctx, queue_id, q_count_after);
}

static inline void evt_queue_recv_trace_check(ppu_context* ctx, uint32_t queue_id,
                                               uint32_t env, int32_t q_count_after)
{
    int sel = EVT_LOAD_RLX32(&s_ps3_evt_recv_sel);
    if (EVT_UNLIKELY((env & EVT_ENV_PS3_EVT_RECV_TRACE) || sel == -1 ||
                     (int)queue_id == sel))
        evt_queue_recv_trace_after(ctx, queue_id, env, q_count_after);
}

static EVT_COLD EVT_NOIPA int64_t evt_queue_receive_init_dispatch(ppu_context* ctx)
{
    evt_env_init_once();
    return sys_event_queue_receive(ctx);
}

/* Blocking/waiting receive path, kept out of the queue-nonempty fast path so
 * queued receives do not carry the timespec/wait-loop frame. flags bit0 runs
 * the pre-wait hooks; bit1 means the caller already holds ws's queue lock. */
static EVT_NOINLINE EVT_NOIPA int64_t evt_queue_receive_slow(ppu_context* ctx,
                                                             sys_event_queue_info* q,
                                                             evt_fast_slot* ws,
                                                             int flags)
{
    uint32_t queue_id   = LV2_ARG_U32(ctx, 0);
    uint32_t event_addr = LV2_ARG_PTR(ctx, 1);
    uint64_t timeout_us = LV2_ARG_U64(ctx, 2);

    if (flags & 1) {
        extern void ydkj_release_pending_threads(void);
        ydkj_release_pending_threads();
        if (timeout_us == 0) {
            extern int spu_dispatch_frame_by_queue(uint32_t, uint32_t);
            spu_dispatch_frame_by_queue(queue_id, 0);
        }
    }

    if (!(flags & 2)) {
#ifdef _WIN32
        EnterCriticalSection(evt_lock(ws));
#else
        pthread_mutex_lock(evt_lock(ws));
#endif
    }

    int32_t q_count_after = 0;
#ifdef _WIN32
    if (timeout_us == 0) {
        if (q->count == 0 && q->active && !q->cancelled) {
            ws->waiters++;
            while (q->count == 0 && q->active && !q->cancelled) {
                SleepConditionVariableCS(evt_cond(ws), evt_lock(ws), INFINITE);
            }
            ws->waiters--;
        }
        if (q->count == 0 && q->cancelled) {
            LeaveCriticalSection(evt_lock(ws));
            return evt_cold_rc((int64_t)(int32_t)CELL_ECANCELED);
        }
    } else if (timeout_us < 1000) {
        if (q->count == 0 || !q->active) {
            LeaveCriticalSection(evt_lock(ws));
            return evt_cold_rc((int64_t)(int32_t)CELL_ETIMEDOUT);
        }
    } else {
        DWORD ms = (DWORD)(timeout_us / 1000);
        if (q->count == 0 && q->active && !q->cancelled) {
            ws->waiters++;
            while (q->count == 0 && q->active && !q->cancelled) {
                if (!SleepConditionVariableCS(evt_cond(ws), evt_lock(ws), ms)) {
                    if (GetLastError() == ERROR_TIMEOUT) {
                        ws->waiters--;
                        LeaveCriticalSection(evt_lock(ws));
                        return evt_cold_rc((int64_t)(int32_t)CELL_ETIMEDOUT);
                    }
                }
            }
            ws->waiters--;
        }
    }

    if (q->count == 0 && q->cancelled) {
        LeaveCriticalSection(evt_lock(ws));
        return evt_cold_rc((int64_t)(int32_t)CELL_ECANCELED);
    }
    if (!q->active || q->count == 0) {
        LeaveCriticalSection(evt_lock(ws));
        return evt_cold_rc((int64_t)(int32_t)CELL_ESRCH);
    }

    int32_t head = q->head;
    const sys_event_t* ev = &q->buffer[head];
    q->head = evt_ring_next(head, q->capacity);
    q_count_after = q->count - 1;
    EVT_STORE_RLX32(&q->count, q_count_after);
    evt_queue_recv_store(ctx, event_addr, ev);
    LeaveCriticalSection(evt_lock(ws));
#else
    if (timeout_us == 0) {
        if (q->count == 0 && q->active && !q->cancelled) {
            ws->waiters++;
            while (q->count == 0 && q->active && !q->cancelled) {
                pthread_cond_wait(evt_cond(ws), evt_lock(ws));
            }
            ws->waiters--;
        }
    } else {
        if (q->count == 0 && q->active && !q->cancelled) {
            struct timespec ts;
            evt_deadline_from_usec(timeout_us, &ts);
            ws->waiters++;
            while (q->count == 0 && q->active && !q->cancelled) {
                int rc = pthread_cond_timedwait(evt_cond(ws), evt_lock(ws), &ts);
                if (rc == ETIMEDOUT) {
                    ws->waiters--;
                    pthread_mutex_unlock(evt_lock(ws));
                    return evt_cold_rc((int64_t)(int32_t)CELL_ETIMEDOUT);
                }
            }
            ws->waiters--;
        }
    }

    if (q->count == 0 && q->cancelled) {
        pthread_mutex_unlock(evt_lock(ws));
        return evt_cold_rc((int64_t)(int32_t)CELL_ECANCELED);
    }
    if (!q->active || q->count == 0) {
        pthread_mutex_unlock(evt_lock(ws));
        return evt_cold_rc((int64_t)(int32_t)CELL_ESRCH);
    }

    int32_t head = q->head;
    const sys_event_t* ev = &q->buffer[head];
    q->head = evt_ring_next(head, q->capacity);
    q_count_after = q->count - 1;
    EVT_STORE_RLX32(&q->count, q_count_after);
    evt_queue_recv_store(ctx, event_addr, ev);
    pthread_mutex_unlock(evt_lock(ws));
#endif

    evt_queue_recv_trace_check(ctx, queue_id,
                               (uint32_t)EVT_LOAD_RLX32((int32_t*)&s_evt_env_mask),
                               q_count_after);
    return evt_cold_rc(CELL_OK);
}

/* Rare race: the queue emptied between the unlocked count check and taking
 * the queue lock. Recompute the queue/sidecar pointers here so the hot receive
 * path does not have to spill them across pthread_mutex_lock. */
static EVT_COLD EVT_NOIPA int64_t evt_queue_receive_locked_dispatch(ppu_context* ctx)
{
    uint32_t queue_id = LV2_ARG_U32(ctx, 0);
    return evt_queue_receive_slow(ctx, &g_sys_event_queues[queue_id - 1],
                                  &s_queue_fast[queue_id - 1], 2);
}

int64_t sys_event_queue_receive(ppu_context* ctx)
{
    uint32_t env = (uint32_t)EVT_LOAD_ACQ32((int32_t*)&s_evt_env_mask);
    if (EVT_UNLIKELY((env & EVT_ENV_READY) == 0))
        return evt_queue_receive_init_dispatch(ctx);

#ifndef _WIN32
    if (EVT_UNLIKELY(env & EVT_ENV_RECV_DIAG))
        evt_queue_recv_diag(ctx);
#endif
    uint32_t queue_id = LV2_ARG_U32(ctx, 0);
    /* v59 audio: the thread that waits on a cellAudio notify queue is the game's audio loop
     * (it refills the block just ahead of the read index every 5.33 ms). At normal host
     * priority it woke late whenever the frame was busy -> missed blocks = stutter. Boost it
     * once to HIGHEST (it sleeps between events, so it cannot starve anything). AUDIO_BOOST=0 off. */
#ifdef _WIN32
    { static __declspec(thread) int t_boosted = 0;
      if (!t_boosted && queue_id >= 1 && queue_id <= SYS_EVENT_QUEUE_MAX) {
          extern int cellAudio_is_notify_key(uint64_t key);
          static int on = -1; if (on < 0) { const char* e = getenv("AUDIO_BOOST"); on = (e && *e == '0') ? 0 : 1; }
          if (on && g_sys_event_queues[queue_id - 1].active && cellAudio_is_notify_key(g_sys_event_queues[queue_id - 1].key)) {
              t_boosted = 1;
              SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
              fprintf(stderr, "[cellAudio] audio loop thread (guest tid %llu, queue %u) boosted to HIGHEST\n",
                      (unsigned long long)ctx->thread_id, queue_id);
          } } }
    if (EVT_UNLIKELY(env & EVT_ENV_RECV_DIAG))
        evt_queue_recv_diag(ctx);
#endif

    /* A guest that receives on a queue id it never initialised gets ESRCH
     * straight back and, if it does not check, spins on it. That is the
     * guest's bug, but returning instantly makes it ours: GT5P's Job Manager
     * handler hit this and issued 2,323,673 receives in a 45-second boot,
     * pinning a core and starving the very threads that would have made
     * progress. Yield before answering -- it costs a mis-behaving caller
     * nothing it was entitled to, and stops one bad loop deciding how much
     * CPU every other thread gets. */
    if (EVT_UNLIKELY(queue_id == 0 || queue_id > SYS_EVENT_QUEUE_MAX)) {
        evt_queue_invalid_id_yield(ctx);
        return (int64_t)(int32_t)CELL_ESRCH;
    }

    if (EVT_UNLIKELY(env & (EVT_ENV_YDKJ_SPUTASK | EVT_ENV_YDKJ_SPURS_READY |
                            EVT_ENV_YDKJ_FAKECOMPLETE | EVT_ENV_YDKJ_HLE_DRAW |
                            EVT_ENV_YDKJ_Q23STACK))) {
        /* Shim rechecks q->active internally so the hot path can run this
         * cold branch before materializing the queue pointer. */
        if (evt_queue_recv_ydkj_shim(ctx))
            return CELL_OK;
        queue_id = LV2_ARG_U32(ctx, 0);
    }

    if (EVT_UNLIKELY(!EVT_LOAD_ACQ32(&g_sys_event_queues[queue_id - 1].active))) {
#ifdef _WIN32
        SwitchToThread();
#else
        sched_yield();
#endif
        return (int64_t)(int32_t)CELL_ESRCH;
    }

    sys_event_queue_info* q = &g_sys_event_queues[queue_id - 1];
    evt_fast_slot* ws = &s_queue_fast[queue_id - 1];
    if (EVT_UNLIKELY(EVT_LOAD_RLX32(&q->count) == 0))
        return evt_queue_receive_slow(ctx, q, ws, 1);

    /* Windows uses the same nonblocking fast path as POSIX here: if the
     * queue empties before the lock is taken, flag 2 hands a locked queue to
     * the slow path, which already implements the sub-ms Windows timeout. */
#ifdef _WIN32
    EnterCriticalSection(evt_lock(ws));
#else
    pthread_mutex_lock(evt_lock(ws));
#endif
    int32_t count = EVT_LOAD_RLX32(&q->count);
    if (EVT_UNLIKELY(count == 0))
        return evt_queue_receive_locked_dispatch(ctx);
    if (EVT_UNLIKELY(!q->active)) {
#ifdef _WIN32
        LeaveCriticalSection(evt_lock(ws));
#else
        pthread_mutex_unlock(evt_lock(ws));
#endif
        return (int64_t)(int32_t)CELL_ESRCH;
    }

    int32_t head = q->head;
    const sys_event_t* ev = &q->buffer[head];
    q->head = evt_ring_next(head, q->capacity);
    int32_t q_count_after = count - 1;
    EVT_STORE_RLX32(&q->count, q_count_after);
    evt_queue_recv_store(ctx, LV2_ARG_PTR(ctx, 1), ev);

#ifdef _WIN32
    LeaveCriticalSection(evt_lock(ws));
#else
    pthread_mutex_unlock(evt_lock(ws));
#endif

    /* Reload trace-only context after unlocking so queue_id/env do not occupy
     * callee-saved registers across the lock calls. */
    evt_queue_recv_trace_check(ctx, LV2_ARG_U32(ctx, 0),
                               (uint32_t)EVT_LOAD_RLX32((int32_t*)&s_evt_env_mask),
                               q_count_after);
    return CELL_OK;
}

#define EVT_TRYRECV_CHUNK 16
static EVT_NOINLINE EVT_NOIPA int64_t evt_queue_tryreceive_slow(sys_event_queue_info* q,
                                                                 evt_fast_slot* ws,
                                                                 uint32_t event_addr,
                                                                 int32_t max_count,
                                                                 uint32_t count_addr)
{
    /* Pop in small chunks to bound lock hold time while writing guest memory
     * directly under the lock (matching the blocking receive fast path). This
     * avoids the 512 B stack staging array, its stack-probe/canary frame, and
     * the second copy pass. Common calls (max_count <= 16) stay one lock. */
    int32_t total = 0;
    uint8_t* out = (event_addr != 0) ? (uint8_t*)vm_to_host(event_addr) : NULL;

    while (total < max_count) {
        int32_t req = max_count - total;
        if (req > EVT_TRYRECV_CHUNK) req = EVT_TRYRECV_CHUNK;

#ifdef _WIN32
        EnterCriticalSection(evt_lock(ws));
#else
        pthread_mutex_lock(evt_lock(ws));
#endif

        int32_t avail = q->count;
        int32_t want = (avail < req) ? avail : req;
        if (want > 0) {
            int32_t head = q->head;
            int32_t cap  = q->capacity;
            if (out) {
                /* Emit the at-most-two contiguous ring segments without a
                 * per-element wrap branch. */
                int32_t first = cap - head;
                if (first > want) first = want;
#ifdef EVT_STORE_EVENT_SIMD
#ifdef __clang__
#pragma clang loop unroll(disable)
#endif
                for (int32_t i = 0; i < first; i++) {
                    const sys_event_t* ev = &q->buffer[head + i];
                    uint8_t* dst = out + (uint32_t)((total + i) * 32);
                    evt_store_event_be(dst, (const uint8_t*)ev);
                }
#ifdef __clang__
#pragma clang loop unroll(disable)
#endif
                for (int32_t i = first; i < want; i++) {
                    const sys_event_t* ev = &q->buffer[i - first];
                    uint8_t* dst = out + (uint32_t)((total + i) * 32);
                    evt_store_event_be(dst, (const uint8_t*)ev);
                }
#else
                for (int32_t i = 0; i < first; i++) {
                    const sys_event_t* ev = &q->buffer[head + i];
                    uint8_t* dst = out + (uint32_t)((total + i) * 32);
                    evt_write_be64_ptr(dst + 0,  ev->source);
                    evt_write_be64_ptr(dst + 8,  ev->data1);
                    evt_write_be64_ptr(dst + 16, ev->data2);
                    evt_write_be64_ptr(dst + 24, ev->data3);
                }
                for (int32_t i = first; i < want; i++) {
                    const sys_event_t* ev = &q->buffer[i - first];
                    uint8_t* dst = out + (uint32_t)((total + i) * 32);
                    evt_write_be64_ptr(dst + 0,  ev->source);
                    evt_write_be64_ptr(dst + 8,  ev->data1);
                    evt_write_be64_ptr(dst + 16, ev->data2);
                    evt_write_be64_ptr(dst + 24, ev->data3);
                }
#endif
            }
            int32_t next = head + want;
            if (next >= cap) next -= cap;
            q->head = next;
            EVT_STORE_RLX32(&q->count, avail - want);
        }

#ifdef _WIN32
        LeaveCriticalSection(evt_lock(ws));
#else
        pthread_mutex_unlock(evt_lock(ws));
#endif

        if (want == 0) break;
        total += want;
        /* A short batch drained the queue snapshot: stop like the original
         * single-lock walk instead of re-locking to catch concurrent pushes. */
        if (want < req) break;
    }

    if (count_addr != 0) {
        write_be32(count_addr, (uint32_t)total);
    }
    return evt_cold_rc(CELL_OK);
}

int64_t sys_event_queue_tryreceive(ppu_context* ctx)
{
    uint32_t queue_id   = LV2_ARG_U32(ctx, 0);
    uint32_t event_addr = LV2_ARG_PTR(ctx, 1);
    int32_t  max_count  = LV2_ARG_S32(ctx, 2);
    uint32_t count_addr = LV2_ARG_PTR(ctx, 3);

    if (queue_id == 0 || queue_id > SYS_EVENT_QUEUE_MAX)
        return (int64_t)(int32_t)CELL_ESRCH;

    sys_event_queue_info* q = &g_sys_event_queues[queue_id - 1];
    if (!EVT_LOAD_ACQ32(&q->active))
        return (int64_t)(int32_t)CELL_ESRCH;

    /* Lock-free empty fast path: a polling consumer never contends on the
     * queue lock when there is nothing to pop. Relaxed is enough here: a
     * concurrent push may linearize after this load, and any non-empty path
     * re-checks under the queue mutex. */
    if (EVT_LOAD_RLX32(&q->count) == 0) {
        if (count_addr != 0) write_be32(count_addr, 0);
        return CELL_OK;
    }

    if (max_count <= 0) max_count = 1;
    if (max_count > SYS_EVENT_QUEUE_BUF_MAX) max_count = SYS_EVENT_QUEUE_BUF_MAX;

    return evt_queue_tryreceive_slow(q, &s_queue_fast[queue_id - 1],
                                     event_addr, max_count, count_addr);
}

int64_t sys_event_queue_drain(ppu_context* ctx)
{
    uint32_t queue_id = LV2_ARG_U32(ctx, 0);

    if (queue_id == 0 || queue_id > SYS_EVENT_QUEUE_MAX)
        return (int64_t)(int32_t)CELL_ESRCH;

    sys_event_queue_info* q = &g_sys_event_queues[queue_id - 1];
    evt_fast_slot* ws = &s_queue_fast[queue_id - 1];
    if (!EVT_LOAD_ACQ32(&q->active))
        return (int64_t)(int32_t)CELL_ESRCH;

#ifdef _WIN32
    EnterCriticalSection(evt_lock(ws));
    q->head = 0;
    q->tail = 0;
    EVT_STORE_RLX32(&q->count, 0);
    LeaveCriticalSection(evt_lock(ws));
#else
    pthread_mutex_lock(evt_lock(ws));
    q->head = 0;
    q->tail = 0;
    EVT_STORE_RLX32(&q->count, 0);
    pthread_mutex_unlock(evt_lock(ws));
#endif

    return CELL_OK;
}

/* =========================================================================
 * EVENT PORTS
 * ========================================================================= */

static EVT_COLD void evt_queue_push_stat(uint32_t qi)
{
    int es = s_ps3_evqstat;
    if (EVT_UNLIKELY(es <= 0)) es = 1;
    static unsigned long long np[SYS_EVENT_QUEUE_MAX + 1], n;
    if (qi + 1u <= SYS_EVENT_QUEUE_MAX) np[qi + 1u]++;
    if ((++n % (unsigned long long)es) == 0) {
        fprintf(stderr, "[evqstat] %llu pushes;", n);
        for (unsigned k = 1; k <= SYS_EVENT_QUEUE_MAX; k++)
            if (np[k] || EVT_LOAD_RLX32(&g_sys_event_queues[k - 1].count))
                fprintf(stderr, " q%u[pushed=%llu pending=%u]", k, np[k],
                        (unsigned)EVT_LOAD_RLX32(&g_sys_event_queues[k - 1].count));
        fprintf(stderr, "\n"); fflush(stderr);
    }
}

/* Helper to enqueue an event into a queue. Takes the slot index directly so
 * the hot path never divides a pointer difference by sizeof(sys_event_queue_info),
 * and takes the payload in registers so callers need no stack event struct. */
static EVT_NOINLINE int event_queue_push(unsigned qi, uint64_t source,
                                         uint64_t data1, uint64_t data2,
                                         uint64_t data3)
{
    evt_fast_slot* ws = &s_queue_fast[qi];
#ifdef _WIN32
    EnterCriticalSection(evt_lock(ws));
#else
    pthread_mutex_lock(evt_lock(ws));
#endif

    sys_event_queue_info* q = &g_sys_event_queues[qi];
    int32_t cap = q->capacity;
    int32_t count = q->count;
    if (EVT_UNLIKELY(count >= cap)) {
#ifdef _WIN32
        LeaveCriticalSection(evt_lock(ws));
#else
        pthread_mutex_unlock(evt_lock(ws));
#endif
        return -1; /* full */
    }

    int32_t tail = q->tail;
    sys_event_t* slot = &q->buffer[tail];
    slot->source = source;
    slot->data1  = data1;
    slot->data2  = data2;
    slot->data3  = data3;
    int32_t next = tail + 1;
    q->tail = (next >= cap) ? 0 : next;
    EVT_STORE_RLX32(&q->count, count + 1);
    int wake = (ws->waiters > 0);

    /* Release the queue lock before waking so the woken receiver can acquire
     * it without contending on us; the count update is published by unlock. */
#ifdef _WIN32
    LeaveCriticalSection(evt_lock(ws));
    if (wake) WakeConditionVariable(evt_cond(ws));
#else
    pthread_mutex_unlock(evt_lock(ws));
    if (wake) pthread_cond_signal(evt_cond(ws));
#endif

    return 0;
}

/* Keep EVQSTAT logging out of event_queue_push's hot path/frame. */
static EVT_COLD EVT_NOIPA int event_queue_push_stat_wrap(unsigned qi, uint64_t source,
                                                         uint64_t data1, uint64_t data2,
                                                         uint64_t data3)
{
    evt_queue_push_stat(qi);
    return event_queue_push(qi, source, data1, data2, data3);
}

static EVT_NOINLINE int event_queue_push_env(unsigned qi, uint64_t source,
                                             uint64_t data1, uint64_t data2,
                                             uint64_t data3, uint32_t env)
{
    if (EVT_UNLIKELY(env & EVT_ENV_PS3_EVQSTAT))
        return event_queue_push_stat_wrap(qi, source, data1, data2, data3);
    return event_queue_push(qi, source, data1, data2, data3);
}

/* Host-side blocking receive (no ppu_context): used by lv2's real
 * sys_spu_thread_receive_event for lifted SPU threads. Waits up to timeout_ms
 * (0 = forever) for an event. Returns 0 and fills *out, 1 on timeout, -1 if the
 * queue is gone/cancelled. */
int sys_event_queue_receive_host(uint32_t queue_id, sys_event_t* out, uint32_t timeout_ms)
{
    if (queue_id == 0 || queue_id > SYS_EVENT_QUEUE_MAX || !out) return -1;
    sys_event_queue_info* q = &g_sys_event_queues[queue_id - 1];
    if (!EVT_LOAD_ACQ32(&q->active)) return -1;
    evt_fast_slot* ws = &s_queue_fast[queue_id - 1];
#ifdef _WIN32
    EnterCriticalSection(evt_lock(ws));
    if (q->count == 0 && q->active && !q->cancelled) {
        ws->waiters++;
        while (q->count == 0 && q->active && !q->cancelled) {
            if (!SleepConditionVariableCS(evt_cond(ws), evt_lock(ws),
                                          timeout_ms ? timeout_ms : INFINITE)) {
                if (GetLastError() == ERROR_TIMEOUT) { ws->waiters--; LeaveCriticalSection(evt_lock(ws)); return 1; }
            }
        }
        ws->waiters--;
    }
    if (q->count == 0 || !q->active) { LeaveCriticalSection(evt_lock(ws)); return -1; }
    *out = q->buffer[q->head];
    q->head = evt_ring_next(q->head, q->capacity);
    EVT_STORE_RLX32(&q->count, q->count - 1);
    LeaveCriticalSection(evt_lock(ws));
#else
    pthread_mutex_lock(evt_lock(ws));
    if (q->count == 0 && q->active && !q->cancelled) {
        struct timespec ts;
        if (timeout_ms) evt_deadline_from_usec((uint64_t)timeout_ms * 1000ULL, &ts);
        ws->waiters++;
        while (q->count == 0 && q->active && !q->cancelled) {
            if (timeout_ms) {
                if (pthread_cond_timedwait(evt_cond(ws), evt_lock(ws), &ts) == ETIMEDOUT) {
                    ws->waiters--; pthread_mutex_unlock(evt_lock(ws)); return 1; }
            } else {
                pthread_cond_wait(evt_cond(ws), evt_lock(ws));
            }
        }
        ws->waiters--;
    }
    if (q->count == 0 || !q->active) { pthread_mutex_unlock(evt_lock(ws)); return -1; }
    *out = q->buffer[q->head];
    q->head = evt_ring_next(q->head, q->capacity);
    EVT_STORE_RLX32(&q->count, q->count - 1);
    pthread_mutex_unlock(evt_lock(ws));
#endif
    return 0;
}

/* EXPERIMENT: inject an event into a queue by id, to probe whether unblocking
 * the SPURS completion queue (q=1) lets the PPU reach its render loop. */
int sys_event_queue_inject(uint32_t qid, uint64_t source,
                           uint64_t d1, uint64_t d2, uint64_t d3)
{
    if (qid == 0 || qid > SYS_EVENT_QUEUE_MAX) return -1;
    sys_event_queue_info* q = &g_sys_event_queues[qid - 1];
    if (!EVT_LOAD_ACQ32(&q->active)) return -1;
    return event_queue_push_env(qid - 1, source, d1, d2, d3, evt_env_mask());
}

int64_t sys_event_port_create(ppu_context* ctx)
{
    uint32_t id_out_addr = LV2_ARG_PTR(ctx, 0);
    int32_t  port_type   = LV2_ARG_S32(ctx, 1);
    uint64_t name        = LV2_ARG_U64(ctx, 2);

    evt_table_lock();

    int slot = -1;
    int start = s_port_alloc_hint;
    for (int n = 0; n < SYS_EVENT_PORT_MAX; n++) {
        int i = (start + n) & (SYS_EVENT_PORT_MAX - 1);
        if (!g_sys_event_ports[i].active) { slot = i; break; }
    }
    if (slot < 0) {
        evt_table_unlock();
        return (int64_t)(int32_t)CELL_EAGAIN;
    }
    s_port_alloc_hint = (slot + 1) & (SYS_EVENT_PORT_MAX - 1);

    sys_event_port_info* p = &g_sys_event_ports[slot];
    p->type   = port_type;
    p->name   = name;
    p->connected_queue = 0;
    EVT_STORE_REL32(&p->active, 1);

    uint32_t port_id = (uint32_t)(slot + 1);
    evt_table_unlock();
    if (id_out_addr != 0) {
        write_be32(id_out_addr, port_id);
    }
    fprintf(stderr, "[evt] port_create -> id=%u type=%d name=0x%llX\n",
            port_id, (int)port_type, (unsigned long long)name);
    return CELL_OK;
}

int64_t sys_event_port_destroy(ppu_context* ctx)
{
    uint32_t port_id = LV2_ARG_U32(ctx, 0);

    if (port_id == 0 || port_id > SYS_EVENT_PORT_MAX)
        return (evt_env_mask() & EVT_ENV_YDKJ_EVT_LENIENT) ? CELL_OK : (int64_t)(int32_t)CELL_ESRCH;  /* idempotent teardown */

    evt_table_lock();

    sys_event_port_info* p = &g_sys_event_ports[port_id - 1];
    if (!EVT_LOAD_ACQ32(&p->active)) {
        evt_table_unlock();
        return (evt_env_mask() & EVT_ENV_YDKJ_EVT_LENIENT) ? CELL_OK : (int64_t)(int32_t)CELL_ESRCH;  /* idempotent teardown */
    }

    EVT_STORE_REL32(&p->active, 0);
    evt_table_unlock();
    return CELL_OK;
}

int64_t sys_event_port_connect_local(ppu_context* ctx)
{
    uint32_t port_id  = LV2_ARG_U32(ctx, 0);
    uint32_t queue_id = LV2_ARG_U32(ctx, 1);

    if (port_id == 0 || port_id > SYS_EVENT_PORT_MAX)
        return (int64_t)(int32_t)CELL_ESRCH;
    if (queue_id == 0 || queue_id > SYS_EVENT_QUEUE_MAX)
        return (int64_t)(int32_t)CELL_ESRCH;
    fprintf(stderr, "[evt] port_connect(port=%u -> queue=%u)\n", port_id, queue_id);

    evt_table_lock();

    sys_event_port_info* p = &g_sys_event_ports[port_id - 1];
    if (!EVT_LOAD_ACQ32(&p->active)) {
        evt_table_unlock();
        return (int64_t)(int32_t)CELL_ESRCH;
    }

    if (!EVT_LOAD_ACQ32(&g_sys_event_queues[queue_id - 1].active)) {
        evt_table_unlock();
        return (int64_t)(int32_t)CELL_ESRCH;
    }

    if (EVT_LOAD_RLX32(&p->connected_queue) != 0) {
        evt_table_unlock();
        return (int64_t)(int32_t)CELL_EISCONN;
    }

    EVT_STORE_RLX32(&p->connected_queue, (int32_t)queue_id);
    evt_table_unlock();
    /* Port->queue wiring was invisible: create and connect logged nothing, so a
     * queue nobody is wired to reads exactly like one that is. GT5P's PDI queue
     * takes 1,901 receives and delivers zero events; knowing whether any port
     * points at it is the difference between "no sender ran" and "no sender
     * exists". */
    fprintf(stderr, "[evt] port_connect_local(port=%u -> q=%u)\n", port_id, queue_id);
    return CELL_OK;
}

int64_t sys_event_port_disconnect(ppu_context* ctx)
{
    uint32_t port_id = LV2_ARG_U32(ctx, 0);

    if (port_id == 0 || port_id > SYS_EVENT_PORT_MAX)
        return (evt_env_mask() & EVT_ENV_YDKJ_EVT_LENIENT) ? CELL_OK : (int64_t)(int32_t)CELL_ESRCH;  /* idempotent teardown */

    evt_table_lock();

    sys_event_port_info* p = &g_sys_event_ports[port_id - 1];
    if (!EVT_LOAD_ACQ32(&p->active)) {
        evt_table_unlock();
        /* YDKJ: libsre (cellSpursInitialize) disconnects a port it already
         * destroyed (our small reused port-ids make its second teardown hit an
         * inactive slot) -> lv2 ESRCH -> "SPURS is aborted" assertion in
         * event_helper.c. Idempotent teardown (return OK when already gone)
         * removes the spurious abort without fabricating anything game-visible. */
        return (evt_env_mask() & EVT_ENV_YDKJ_EVT_LENIENT) ? CELL_OK : (int64_t)(int32_t)CELL_ESRCH;
    }

    if (EVT_LOAD_RLX32(&p->connected_queue) == 0) {
        evt_table_unlock();
        return (evt_env_mask() & EVT_ENV_YDKJ_EVT_LENIENT) ? CELL_OK : (int64_t)(int32_t)CELL_ENOTCONN;
    }

    EVT_STORE_RLX32(&p->connected_queue, 0);
    evt_table_unlock();
    return CELL_OK;
}

/* Public helper for non-syscall callers: push an event into a queue by
 * ID. Returns 0 on success, -1 if the queue is unknown/inactive or full. */
int sys_event_queue_push_by_id(uint32_t queue_id,
                               uint64_t source, uint64_t data1,
                               uint64_t data2,  uint64_t data3)
{
    if (queue_id == 0 || queue_id > SYS_EVENT_QUEUE_MAX) return -1;
    sys_event_queue_info* q = &g_sys_event_queues[queue_id - 1];
    if (!EVT_LOAD_ACQ32(&q->active)) return -1;
    return event_queue_push_env(queue_id - 1, source, data1, data2, data3, evt_env_mask());
}

/* Public helper: resolve an event queue by its ipc_key (as registered at
 * sys_event_queue_create). Returns the queue_id (1-based) or 0 if none. Used by
 * cellAudio to route the audio-period notify event to the game's queue. */
uint32_t sys_event_find_queue_by_key(uint64_t key)
{
    if (EVT_UNLIKELY(key == 0)) return 0;
    uint32_t h = evt_hash_key(key);
    for (uint32_t i = 0; i < EVT_KEY_MAP_SIZE; i++) {
        uint32_t s = (h + i) & EVT_KEY_MAP_MASK;
        uint32_t qid = (uint32_t)EVT_LOAD_ACQ32(&s_queue_key_map[s].qid);
        if (qid == 0) return 0;
        if (qid != 0xFFFFFFFFu && s_queue_key_map[s].key == key) {
            if (qid <= SYS_EVENT_QUEUE_MAX && EVT_LOAD_ACQ32(&g_sys_event_queues[qid - 1].active) &&
                g_sys_event_queues[qid - 1].key == key)
                return qid;
        }
    }
    return 0;
}

static EVT_COLD void evt_port_send_diag(ppu_context* ctx, uint32_t port_id,
                                         uint64_t data1, uint64_t data2,
                                         uint64_t data3, uint32_t env)
{
    if (EVT_UNLIKELY(env & EVT_ENV_PS3_EVT_SEND_STACK)) {
        static unsigned char seen[8]={0}; unsigned pk=port_id&7;
        if(!seen[pk]){ seen[pk]=1; extern void ppu_dump_guest_stack(ppu_context*,const char*);
            char tag[40]; snprintf(tag,sizeof tag,"port_send producer port=%u",port_id); ppu_dump_guest_stack(ctx,tag); }
    }
    if (EVT_UNLIKELY(env & EVT_ENV_VERBOSE))
        fprintf(stderr, "[evt] port_send(port=%u data=0x%llX/0x%llX/0x%llX)\n",
                port_id, (unsigned long long)data1, (unsigned long long)data2, (unsigned long long)data3);
}

static EVT_COLD void evt_port_send_connected_log(uint32_t port_id, int32_t qidx,
                                                  uint64_t name)
{
    fprintf(stderr, "[evt] port_send(port=%u) -> queue id=%d (source=0x%llX)\n",
            port_id, qidx, (unsigned long long)name);
}

static EVT_COLD void evt_port_send_not_active_log(uint32_t port_id)
{
    fprintf(stderr, "[evt] port_send(port=%u): port NOT ACTIVE\n", port_id);
}

static EVT_COLD void evt_port_send_not_connected_log(uint32_t port_id)
{
    fprintf(stderr, "[evt] port_send(port=%u): NOT CONNECTED to any queue\n", port_id);
}

static EVT_COLD void evt_port_send_full_log(uint32_t port_id, int32_t qidx)
{
    fprintf(stderr, "[evt] port_send(port=%u): queue %d FULL -> EBUSY%c",
            port_id, qidx, 10);
}

static EVT_COLD void evt_port_send_routed_log(uint32_t port_id, uint64_t data1,
                                               uint64_t data2, uint64_t data3,
                                               int rc)
{
    fprintf(stderr, "[evt] port_send(port=%u): port inactive -> ROUTED real event to queue id=%u (data=0x%llX/0x%llX/0x%llX) rc=%d\n",
            port_id, port_id, (unsigned long long)data1, (unsigned long long)data2,
            (unsigned long long)data3, rc);
}

int64_t sys_event_port_send(ppu_context* ctx)
{
    uint32_t env = (uint32_t)EVT_LOAD_ACQ32((int32_t*)&s_evt_env_mask);
    if (EVT_UNLIKELY((env & EVT_ENV_READY) == 0))
        return evt_port_send_init_dispatch(ctx);

    uint32_t port_id = LV2_ARG_U32(ctx, 0);
    uint64_t data1   = LV2_ARG_U64(ctx, 1);
    uint64_t data2   = LV2_ARG_U64(ctx, 2);
    uint64_t data3   = LV2_ARG_U64(ctx, 3);
    if (EVT_UNLIKELY(env & (EVT_ENV_PS3_EVT_SEND_STACK | EVT_ENV_VERBOSE)))
        evt_port_send_diag(ctx, port_id, data1, data2, data3, env);

    if (EVT_UNLIKELY(port_id == 0 || port_id > SYS_EVENT_PORT_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

    sys_event_port_info* p = &g_sys_event_ports[port_id - 1];
    if (EVT_UNLIKELY(!EVT_LOAD_ACQ32(&p->active))) {
        if (port_id <= SYS_EVENT_QUEUE_MAX && EVT_LOAD_ACQ32(&g_sys_event_queues[port_id - 1].active)
                && !(env & EVT_ENV_YDKJ_NO_PORTROUTE)) {
            int rc = event_queue_push_env(port_id - 1, 0, data1, data2, data3, env);
            evt_port_send_routed_log(port_id, data1, data2, data3, rc);
            return (rc < 0) ? (int64_t)(int32_t)CELL_EBUSY : CELL_OK;
        }
        evt_port_send_not_active_log(port_id);
        return (int64_t)(int32_t)CELL_ESRCH;
    }

    int32_t qidx = EVT_LOAD_RLX32(&p->connected_queue);
    if (EVT_UNLIKELY(qidx == 0)) {
        evt_port_send_not_connected_log(port_id);
        return (int64_t)(int32_t)CELL_ENOTCONN;
    }
    uint64_t source = p->name;
    if (EVT_UNLIKELY(env & EVT_ENV_VERBOSE))
        evt_port_send_connected_log(port_id, qidx, source);

    if (EVT_UNLIKELY(qidx < 0 || qidx > SYS_EVENT_QUEUE_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

    sys_event_queue_info* q = &g_sys_event_queues[qidx - 1];
    if (EVT_UNLIKELY(!EVT_LOAD_ACQ32(&q->active)))
        return (int64_t)(int32_t)CELL_ESRCH;

    { extern int spu_dispatch_frame_by_queue(uint32_t, uint32_t);
      extern void spu_interp_set_pending_event(uint32_t, uint32_t, uint32_t);
      extern void spu_interp_clear_pending_event(void);
      spu_interp_set_pending_event((uint32_t)data1, (uint32_t)data2,
                                   (uint32_t)data3);
      if (EVT_UNLIKELY(spu_dispatch_frame_by_queue((uint32_t)qidx + 1, (uint32_t)data1)))
          return CELL_OK;
      spu_interp_clear_pending_event(); }

    if (EVT_UNLIKELY(event_queue_push_env((unsigned)(qidx - 1), source,
                                          data1, data2, data3, env) < 0)) {
        evt_port_send_full_log(port_id, qidx);
        return (int64_t)(int32_t)CELL_EBUSY;
    }

    return CELL_OK;
}

/* =========================================================================
 * EVENT FLAGS
 * ========================================================================= */

int64_t sys_event_flag_create(ppu_context* ctx)
{
    uint32_t id_out_addr = LV2_ARG_PTR(ctx, 0);
    uint32_t attr_addr   = LV2_ARG_PTR(ctx, 1);
    uint64_t init_pattern = LV2_ARG_U64(ctx, 2);

    uint32_t proto = 0;
    uint32_t type  = 0;
    uint64_t name64 = 0;
    if (attr_addr != 0) {
        const uint8_t* attr_raw = (const uint8_t*)vm_to_host(attr_addr);
        proto = evt_read_be32_raw(attr_raw);
        type  = evt_read_be32_raw(attr_raw + 4);
        memcpy(&name64, attr_raw + 8, 8);
    }

    evt_table_lock();

    int slot = -1;
    int start = s_flag_alloc_hint;
    for (int n = 0; n < SYS_EVENT_FLAG_MAX; n++) {
        int i = (start + n) & (SYS_EVENT_FLAG_MAX - 1);
        if (!EVT_LOAD_RLX32(&g_sys_event_flags[i].active)) { slot = i; break; }
    }
    if (slot < 0) {
        evt_table_unlock();
        return (int64_t)(int32_t)CELL_EAGAIN;
    }
    s_flag_alloc_hint = (slot + 1) & (SYS_EVENT_FLAG_MAX - 1);

    sys_event_flag_info* f = &g_sys_event_flags[slot];
    evt_fast_slot* ws = &s_flag_fast[slot];
    if (!ws->initialized) {
        evt_init_flag_locks(ws);
        ws->initialized = 1;
    }
    EVT_STORE_RLX32(&ws->waiters, 0);
    f->protocol = proto;
    f->type     = type;
    memcpy(f->name, &name64, 8);
    EVT_STORE_REL64(&f->pattern, init_pattern);
    EVT_STORE_REL32(&f->active, 1);

    uint32_t flag_id = (uint32_t)(slot + 1);
    evt_table_unlock();

    if (id_out_addr != 0) {
        write_be32(id_out_addr, flag_id);
    }
    { char nm[9]; memcpy(nm, &name64, 8); nm[8]=0;
      if (name64) for(int i=0;i<8;i++) if(nm[i] && (nm[i]<32||nm[i]>126)) nm[i]='.';
      fprintf(stderr, "[evt] flag_create id=%u name=\"%s\" init=0x%llX type=%u\n",
              flag_id, nm, (unsigned long long)init_pattern, type); }
    return CELL_OK;
}

int64_t sys_event_flag_destroy(ppu_context* ctx)
{
    uint32_t flag_id = LV2_ARG_U32(ctx, 0);

    if (flag_id == 0 || flag_id > SYS_EVENT_FLAG_MAX)
        return (int64_t)(int32_t)CELL_ESRCH;

    evt_table_lock();

    sys_event_flag_info* f = &g_sys_event_flags[flag_id - 1];
    evt_fast_slot* ws = &s_flag_fast[flag_id - 1];
    if (!EVT_LOAD_ACQ32(&f->active)) {
        evt_table_unlock();
        return (int64_t)(int32_t)CELL_ESRCH;
    }
#ifdef _WIN32
    EnterCriticalSection(evt_lock(ws));
#else
    pthread_mutex_lock(evt_lock(ws));
#endif
    if (EVT_UNLIKELY(ws->waiters > 0)) {
#ifdef _WIN32
        LeaveCriticalSection(evt_lock(ws));
#else
        pthread_mutex_unlock(evt_lock(ws));
#endif
        evt_table_unlock();
        return (int64_t)(int32_t)CELL_EBUSY;
    }
    EVT_STORE_REL32(&f->active, 0);
#ifdef _WIN32
    LeaveCriticalSection(evt_lock(ws));
#else
    pthread_mutex_unlock(evt_lock(ws));
#endif

    evt_table_unlock();
    return CELL_OK;
}

/* Check if wait condition is met (inline bitwise check; avoids per-poll cross-DLL FFI) */
static inline int flag_check(uint64_t pattern, uint64_t bitpat, uint32_t mode)
{
    if (mode & SYS_EVENT_FLAG_WAIT_AND) {
        return (pattern & bitpat) == bitpat;
    } else {
        /* OR mode */
        return (pattern & bitpat) != 0;
    }
}

static EVT_COLD EVT_NOIPA int64_t evt_flag_wake_slow(evt_fast_slot* ws)
{
    int wake = 0;
    int wake_one = 0;
    /* Taking the flag lock closes the race with a waiter that is about to
     * sleep; releasing it before signalling avoids waking into contention. */
#ifdef _WIN32
    EnterCriticalSection(evt_lock(ws));
    int32_t waiters = EVT_LOAD_RLX32(&ws->waiters);
    if (waiters > 0) { wake = 1; wake_one = (waiters == 1); }
    LeaveCriticalSection(evt_lock(ws));
    if (wake) {
        if (wake_one) WakeConditionVariable(evt_cond(ws));
        else WakeAllConditionVariable(evt_cond(ws));
    }
#else
    pthread_mutex_lock(evt_lock(ws));
    int32_t waiters = EVT_LOAD_RLX32(&ws->waiters);
    if (waiters > 0) { wake = 1; wake_one = (waiters == 1); }
    pthread_mutex_unlock(evt_lock(ws));
    if (wake) {
        if (wake_one) pthread_cond_signal(evt_cond(ws));
        else pthread_cond_broadcast(evt_cond(ws));
    }
#endif
    return evt_cold_rc(CELL_OK);
}

/* Cold event-flag diagnostics kept out of the wait/set fast paths. */
static int s_flag_wait_trace_head = 0;
static int s_flag_wait_trace_bits = 0;
static int s_flag_wait_trace_armed = 1;
static int s_flag_wait_trace_zero = 0;
static int s_flag_wait_trace_range = 0;
static int s_flag_wait_trace_missing = 0;
static int s_flag_wait_trace_notactive = 0;
static int s_flag_wait_trace_active = 0;
static int s_flag_wait_trace_force = 0;
static int s_flag_set_trace = 0;
/* Single acquire gate for sys_event_flag_wait's steady-state leaf path:
 * 1 once env setup is done, no force/missing lever is armed, and the
 * one-shot wait diagnostics have drained. */
static int s_flag_wait_fast = 0;

static void evt_flag_wait_update_fast(void)
{
    const uint32_t env = (uint32_t)EVT_LOAD_ACQ32((int32_t*)&s_evt_env_mask);
    const int fast = (env & EVT_ENV_READY) != 0 &&
                     (env & (EVT_ENV_PS3_EVF_OK_IF_MISSING | EVT_ENV_PS3_EVF_FORCE)) == 0 &&
                     EVT_LOAD_RLX32(&s_flag_wait_trace_armed) == 0 &&
                     EVT_LOAD_RLX32(&s_flag_wait_trace_active) >= 8;
    EVT_STORE_REL32((int32_t*)&s_flag_wait_fast, fast);
}

static EVT_COLD void evt_flag_wait_trace(uint32_t flag_id, uint64_t bitpat,
                                          uint32_t mode, uint64_t timeout_us)
{
    if (EVT_LOAD_RLX32(&s_flag_wait_trace_head) < 30 &&
        EVT_FADD_I32(&s_flag_wait_trace_head, 1) < 30)
        fprintf(stderr, "[WAIT] event_flag_wait(flag=%u pat=0x%llX mode=%u)\n",
                flag_id, (unsigned long long)bitpat, mode);
    if (EVT_LOAD_RLX32(&s_flag_wait_trace_bits) < 40 &&
        EVT_FADD_I32(&s_flag_wait_trace_bits, 1) < 40)
        fprintf(stderr, "[WAIT] event_flag_wait(flag=%u bits=0x%llX timeout=%llu)\n",
                flag_id, (unsigned long long)bitpat, (unsigned long long)timeout_us);
    if (EVT_LOAD_RLX32(&s_flag_wait_trace_head) >= 30 &&
        EVT_LOAD_RLX32(&s_flag_wait_trace_bits) >= 40)
        EVT_STORE_REL32(&s_flag_wait_trace_armed, 0);
}

static EVT_COLD void evt_flag_zero_bitpat_shim(ppu_context* ctx, uint32_t flag_id)
{
    uint32_t obj = (uint32_t)ctx->gpr[29];
    uint8_t* tgt = (uint8_t*)vm_to_host(obj);
    uint8_t* cur = (uint8_t*)vm_to_host(obj + 0x24);
    if (EVT_LOAD_RLX32(&s_flag_wait_trace_zero) < 12 &&
        EVT_FADD_I32(&s_flag_wait_trace_zero, 1) < 12)
        fprintf(stderr, "[evt] SPU-completion shim: flag=%u r29=0x%08X target=%02X%02X%02X%02X cur=%02X%02X%02X%02X -> satisfied\n",
                flag_id, obj, tgt[0],tgt[1],tgt[2],tgt[3], cur[0],cur[1],cur[2],cur[3]);
    cur[0]=tgt[0]; cur[1]=tgt[1]; cur[2]=tgt[2]; cur[3]=tgt[3];
}

static EVT_COLD void evt_flag_wait_range_log(uint32_t flag_id)
{
    if (EVT_LOAD_RLX32(&s_flag_wait_trace_range) < 8 &&
        EVT_FADD_I32(&s_flag_wait_trace_range, 1) < 8)
        fprintf(stderr, "[evt] flag_wait flag=%u OUT-OF-RANGE (max=%d) -> ESRCH\n",
                flag_id, SYS_EVENT_FLAG_MAX);
}

static EVT_COLD void evt_flag_wait_missing_log(uint32_t flag_id)
{
    if (EVT_LOAD_RLX32(&s_flag_wait_trace_missing) < 4 &&
        EVT_FADD_I32(&s_flag_wait_trace_missing, 1) < 4)
        fprintf(stderr, "[evt] PS3_EVF_OK_IF_MISSING: flag=%u -> return CELL_OK (break spin)\n", flag_id);
}

static EVT_COLD void evt_flag_wait_notactive_dump(ppu_context* ctx, uint32_t flag_id)
{
    if (EVT_LOAD_RLX32(&s_flag_wait_trace_notactive) < 8 &&
        EVT_FADD_I32(&s_flag_wait_trace_notactive, 1) < 8) {
        uint32_t r29=(uint32_t)ctx->gpr[29], r30=(uint32_t)ctx->gpr[30], r31=(uint32_t)ctx->gpr[31], r3g=(uint32_t)ctx->gpr[3];
        fprintf(stderr,"[evt] flag_wait flag=%u NOT ACTIVE -> ESRCH; r3=0x%08X r29=0x%08X r30=0x%08X r31=0x%08X\n", flag_id, r3g, r29, r30, r31);
        /* dump the loop's likely counter object (r29-relative, like the flag=1000 shim's *(r29) / *(r29+0x24)) */
        if (r29 && r29 < 0x10000000u) { uint8_t* p=(uint8_t*)vm_to_host(r29);
          fprintf(stderr,"     [r29+0x00..0x30]:"); for(int i=0;i<0x34;i+=4) fprintf(stderr," %02X%02X%02X%02X",p[i],p[i+1],p[i+2],p[i+3]); fprintf(stderr,"\n"); }
    }
}

static EVT_COLD void evt_flag_wait_active_log(uint32_t flag_id, uint64_t pattern, uint64_t bitpat)
{
    if (EVT_FADD_I32(&s_flag_wait_trace_active, 1) < 8)
        fprintf(stderr, "[evt] flag_wait flag=%u ACTIVE, pattern=0x%llX awaiting bits=0x%llX -> BLOCK\n",
                flag_id, (unsigned long long)pattern, (unsigned long long)bitpat);
}

static EVT_COLD void evt_flag_force_satisfy(sys_event_flag_info* f, uint32_t flag_id,
                                            uint64_t bitpat, uint32_t mode)
{
    if (EVT_LOAD_ACQ32(&f->active) && !flag_check(EVT_LOAD_ACQ64(&f->pattern), bitpat, mode)) {
        if (EVT_LOAD_RLX32(&s_flag_wait_trace_force) < 20 &&
            EVT_FADD_I32(&s_flag_wait_trace_force, 1) < 20)
            fprintf(stderr, "[evt] PS3_EVF_FORCE: force-satisfy flag=%u bits=0x%llX mode=%u\n",
                    flag_id, (unsigned long long)bitpat, mode);
        evt_atomic_or64(&f->pattern, bitpat);
    }
}

static EVT_COLD void evt_flag_set_trace_log(uint32_t flag_id, uint64_t bitpat)
{
    if (EVT_FADD_I32(&s_flag_set_trace, 1) < 200)
        fprintf(stderr, "[evt] flag_set(flag=%u bits=0x%llX)\n",
                flag_id, (unsigned long long)bitpat);
}

/* ---------------------------------------------------------------------------
 * sys_event_flag_wait
 *
 * r3 = flag_id
 * r4 = bitpattern (u64)
 * r5 = mode (AND/OR + clear flags)
 * r6 = pointer to receive result pattern (u64*)
 * r7 = timeout_usec (0 = infinite)
 * -----------------------------------------------------------------------*/
/* Full event-flag wait worker: diagnostics, env-dependent behavior, and the
 * blocking path all live here so the steady-state fast path is a leaf. */
static EVT_COLD EVT_NOIPA int64_t evt_flag_wait_slowpath(ppu_context* ctx)
{
    uint32_t flag_id    = LV2_ARG_U32(ctx, 0);
    uint64_t bitpat     = LV2_ARG_U64(ctx, 1);
    uint32_t mode       = LV2_ARG_U32(ctx, 2);
    uint32_t result_addr = LV2_ARG_PTR(ctx, 3);
    uint64_t timeout_us = LV2_ARG_U64(ctx, 4);
    if (EVT_UNLIKELY(EVT_LOAD_RLX32(&s_flag_wait_trace_armed) != 0))
        evt_flag_wait_trace(flag_id, bitpat, mode, timeout_us);
    if (EVT_UNLIKELY(bitpat == 0)) {
        evt_flag_zero_bitpat_shim(ctx, flag_id);
        return evt_cold_rc(CELL_OK);
    }

    if (EVT_UNLIKELY(flag_id == 0 || flag_id > SYS_EVENT_FLAG_MAX)) {
        evt_flag_wait_range_log(flag_id);
        return evt_cold_rc((int64_t)(int32_t)CELL_ESRCH);
    }

    uint32_t env = evt_env_mask();
    if (EVT_UNLIKELY((env & EVT_ENV_PS3_EVF_OK_IF_MISSING) && !EVT_LOAD_ACQ32(&g_sys_event_flags[flag_id - 1].active))) {
        evt_flag_wait_missing_log(flag_id);
        if (result_addr != 0) { evt_write_be64_ptr((uint8_t*)vm_to_host(result_addr), bitpat); }
        return evt_cold_rc(CELL_OK);
    }
    sys_event_flag_info* f = &g_sys_event_flags[flag_id - 1];
    if (EVT_UNLIKELY(!EVT_LOAD_ACQ32(&f->active))) {
        evt_flag_wait_notactive_dump(ctx, flag_id);
#ifdef _WIN32
        SwitchToThread();
#else
        sched_yield();
#endif
        return evt_cold_rc((int64_t)(int32_t)CELL_ESRCH);
    }
    if (EVT_UNLIKELY(EVT_LOAD_RLX32(&s_flag_wait_trace_active) < 8))
        evt_flag_wait_active_log(flag_id, EVT_LOAD_ACQ64(&f->pattern), bitpat);

    if (EVT_UNLIKELY(env & EVT_ENV_PS3_EVF_FORCE))
        evt_flag_force_satisfy(f, flag_id, bitpat, mode);

    const uint32_t clear_mode = mode & (SYS_EVENT_FLAG_WAIT_CLEAR | SYS_EVENT_FLAG_WAIT_CLEAR_ALL);

    /* Lock-free fast path when the requested bits are already present. */
    for (;;) {
        uint64_t snap = EVT_LOAD_ACQ64(&f->pattern);
        if (!flag_check(snap, bitpat, mode)) break;
        if (clear_mode == 0) {
            if (result_addr != 0)
                evt_write_be64_ptr((uint8_t*)vm_to_host(result_addr), snap);
            return evt_cold_rc(CELL_OK);
        }
        uint64_t nw = (mode & SYS_EVENT_FLAG_WAIT_CLEAR) ? (snap & ~bitpat) : 0ULL;
        if (EVT_CAS64(&f->pattern, &snap, nw)) {
            if (result_addr != 0)
                evt_write_be64_ptr((uint8_t*)vm_to_host(result_addr), snap);
            return evt_cold_rc(CELL_OK);
        }
    }

    evt_fast_slot* ws = &s_flag_fast[flag_id - 1];
    uint64_t result = 0;
    int32_t ret = CELL_OK;
    int counted = 0;
#ifdef _WIN32
    int64_t deadline = timeout_us ? lv2_usec_deadline(timeout_us) : 0;
    EnterCriticalSection(evt_lock(ws));
#else
    struct timespec deadline;
    if (timeout_us) evt_deadline_from_usec(timeout_us, &deadline);
    pthread_mutex_lock(evt_lock(ws));
#endif

    for (;;) {
        uint64_t p = EVT_LOAD_ACQ64(&f->pattern);
        if (flag_check(p, bitpat, mode)) {
            if (clear_mode) {
                uint64_t nw = (mode & SYS_EVENT_FLAG_WAIT_CLEAR) ? (p & ~bitpat) : 0ULL;
                if (!EVT_CAS64(&f->pattern, &p, nw)) continue;
            }
            result = p;
            ret = CELL_OK;
            break;
        }
        if (!EVT_LOAD_ACQ32(&f->active)) {
            result = p;
            ret = CELL_OK;
            break;
        }
        if (!counted) {
            /* Publish waitership with a full barrier before rechecking the
             * pattern so a lock-free setter either sees us or we see its bits. */
            EVT_FADD_SC32(&ws->waiters, 1);
            counted = 1;
            continue;
        }
        if (timeout_us) {
#ifdef _WIN32
            if (lv2_deadline_passed(deadline)) {
                result = p;
                ret = (int32_t)CELL_ETIMEDOUT;
                break;
            }
            if (timeout_us < 1000) {
                LeaveCriticalSection(evt_lock(ws));
                SwitchToThread();
                EnterCriticalSection(evt_lock(ws));
                continue;
            }
            DWORD ms = (timeout_us >= 1000000ULL) ? 1000 : (DWORD)((timeout_us + 999) / 1000);
            SleepConditionVariableCS(evt_cond(ws), evt_lock(ws), ms);
#else
            int rc = pthread_cond_timedwait(evt_cond(ws), evt_lock(ws), &deadline);
            if (rc == ETIMEDOUT) {
                uint64_t p2 = EVT_LOAD_ACQ64(&f->pattern);
                if (!flag_check(p2, bitpat, mode) && EVT_LOAD_ACQ32(&f->active)) {
                    result = p2;
                    ret = (int32_t)CELL_ETIMEDOUT;
                    break;
                }
            }
#endif
        } else {
#ifdef _WIN32
            SleepConditionVariableCS(evt_cond(ws), evt_lock(ws), INFINITE);
#else
            pthread_cond_wait(evt_cond(ws), evt_lock(ws));
#endif
        }
    }

    if (counted) {
        /* Protected by ws's lock; a stale >0 only sends a setter down the
         * slow wake path, which is safe. Increment stays seq_cst. */
        int32_t w = EVT_LOAD_RLX32(&ws->waiters);
        EVT_STORE_RLX32(&ws->waiters, w - 1);
    }
#ifdef _WIN32
    LeaveCriticalSection(evt_lock(ws));
#else
    pthread_mutex_unlock(evt_lock(ws));
#endif

    if (result_addr != 0)
        evt_write_be64_ptr((uint8_t*)vm_to_host(result_addr), result);
    return evt_cold_rc((int64_t)ret);
}

static EVT_COLD EVT_NOIPA int64_t evt_flag_wait_slow_dispatch(ppu_context* ctx)
{
    int64_t rc = evt_flag_wait_slowpath(ctx);
    evt_flag_wait_update_fast();
    return rc;
}

/* ---------------------------------------------------------------------------
 * sys_event_flag_wait
 *
 * r3 = flag_id
 * r4 = bitpattern (u64)
 * r5 = mode (AND/OR + clear flags)
 * r6 = pointer to receive result pattern (u64*)
 * r7 = timeout_usec (0 = infinite)
 * -----------------------------------------------------------------------*/
int64_t sys_event_flag_wait(ppu_context* ctx)
{
    if (EVT_UNLIKELY(EVT_LOAD_ACQ32((int32_t*)&s_flag_wait_fast) == 0))
        return evt_flag_wait_slow_dispatch(ctx);

    uint32_t flag_id    = LV2_ARG_U32(ctx, 0);
    uint64_t bitpat     = LV2_ARG_U64(ctx, 1);
    uint32_t mode       = LV2_ARG_U32(ctx, 2);
    uint32_t result_addr = LV2_ARG_PTR(ctx, 3);
    if (EVT_UNLIKELY(bitpat == 0 || flag_id == 0 || flag_id > SYS_EVENT_FLAG_MAX))
        return evt_flag_wait_slowpath(ctx);

    sys_event_flag_info* f = &g_sys_event_flags[flag_id - 1];
    if (EVT_UNLIKELY(!EVT_LOAD_ACQ32(&f->active)))
        return evt_flag_wait_slowpath(ctx);

    const uint32_t clear_mode = mode & (SYS_EVENT_FLAG_WAIT_CLEAR | SYS_EVENT_FLAG_WAIT_CLEAR_ALL);
    if (clear_mode == 0) {
        uint64_t snap = EVT_LOAD_ACQ64(&f->pattern);
        int ok = (mode & SYS_EVENT_FLAG_WAIT_AND) ? ((snap & bitpat) == bitpat)
                                                  : ((snap & bitpat) != 0);
        if (!ok)
            return evt_flag_wait_slowpath(ctx);
        if (result_addr != 0)
            evt_write_be64_ptr((uint8_t*)vm_to_host(result_addr), snap);
        return CELL_OK;
    }

    const uint64_t clear_mask = (mode & SYS_EVENT_FLAG_WAIT_CLEAR) ? ~bitpat : 0ULL;
    if (mode & SYS_EVENT_FLAG_WAIT_AND) {
        for (;;) {
            uint64_t snap = EVT_LOAD_ACQ64(&f->pattern);
            if ((snap & bitpat) != bitpat)
                return evt_flag_wait_slowpath(ctx);
            uint64_t nw = snap & clear_mask;
            if (EVT_CAS64(&f->pattern, &snap, nw)) {
                if (result_addr != 0)
                    evt_write_be64_ptr((uint8_t*)vm_to_host(result_addr), snap);
                return CELL_OK;
            }
        }
    } else {
        for (;;) {
            uint64_t snap = EVT_LOAD_ACQ64(&f->pattern);
            if ((snap & bitpat) == 0)
                return evt_flag_wait_slowpath(ctx);
            uint64_t nw = snap & clear_mask;
            if (EVT_CAS64(&f->pattern, &snap, nw)) {
                if (result_addr != 0)
                    evt_write_be64_ptr((uint8_t*)vm_to_host(result_addr), snap);
                return CELL_OK;
            }
        }
    }
}

int64_t sys_event_flag_trywait(ppu_context* ctx)
{
    uint32_t flag_id     = LV2_ARG_U32(ctx, 0);
    uint64_t bitpat      = LV2_ARG_U64(ctx, 1);
    uint32_t mode        = LV2_ARG_U32(ctx, 2);
    uint32_t result_addr = LV2_ARG_PTR(ctx, 3);

    if (EVT_UNLIKELY(flag_id == 0 || flag_id > SYS_EVENT_FLAG_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

    sys_event_flag_info* f = &g_sys_event_flags[flag_id - 1];
    if (EVT_UNLIKELY(!EVT_LOAD_ACQ32(&f->active)))
        return (int64_t)(int32_t)CELL_ESRCH;

    /* Fully lock-free: pattern updates are atomic CAS loops, and a miss is
     * linearizable at the acquire load. Split AND/OR loops keep the common
     * path branch-free per retry and leaf on both GCC and Clang. */
    const uint32_t clear_mode = mode & (SYS_EVENT_FLAG_WAIT_CLEAR | SYS_EVENT_FLAG_WAIT_CLEAR_ALL);
    const uint64_t clear_mask = (mode & SYS_EVENT_FLAG_WAIT_CLEAR) ? ~bitpat : 0ULL;
    if (mode & SYS_EVENT_FLAG_WAIT_AND) {
        for (;;) {
            uint64_t snap = EVT_LOAD_ACQ64(&f->pattern);
            if ((snap & bitpat) != bitpat) {
                if (result_addr != 0)
                    evt_write_be64_ptr((uint8_t*)vm_to_host(result_addr), snap);
                return (int64_t)(int32_t)CELL_EBUSY;
            }
            if (clear_mode == 0) {
                if (result_addr != 0)
                    evt_write_be64_ptr((uint8_t*)vm_to_host(result_addr), snap);
                return CELL_OK;
            }
            uint64_t nw = snap & clear_mask;
            if (EVT_CAS64(&f->pattern, &snap, nw)) {
                if (result_addr != 0)
                    evt_write_be64_ptr((uint8_t*)vm_to_host(result_addr), snap);
                return CELL_OK;
            }
        }
    } else {
        for (;;) {
            uint64_t snap = EVT_LOAD_ACQ64(&f->pattern);
            if ((snap & bitpat) == 0) {
                if (result_addr != 0)
                    evt_write_be64_ptr((uint8_t*)vm_to_host(result_addr), snap);
                return (int64_t)(int32_t)CELL_EBUSY;
            }
            if (clear_mode == 0) {
                if (result_addr != 0)
                    evt_write_be64_ptr((uint8_t*)vm_to_host(result_addr), snap);
                return CELL_OK;
            }
            uint64_t nw = snap & clear_mask;
            if (EVT_CAS64(&f->pattern, &snap, nw)) {
                if (result_addr != 0)
                    evt_write_be64_ptr((uint8_t*)vm_to_host(result_addr), snap);
                return CELL_OK;
            }
        }
    }
}

static inline int64_t evt_flag_set_impl(uint32_t flag_id, uint64_t bitpat)
{
    if (EVT_UNLIKELY(flag_id == 0 || flag_id > SYS_EVENT_FLAG_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

    sys_event_flag_info* f = &g_sys_event_flags[flag_id - 1];
    if (EVT_UNLIKELY(!EVT_LOAD_ACQ32(&f->active)))
        return (int64_t)(int32_t)CELL_ESRCH;

    /* Lock-free fast path: if every requested bit is already set, return
     * immediately without touching the pattern or the sidecar. */
    uint64_t snap = EVT_LOAD_RLX64(&f->pattern);
    for (;;) {
        uint64_t nw = snap | bitpat;
        if (nw == snap) return CELL_OK;
        if (EVT_CAS64(&f->pattern, &snap, nw)) break;
    }

    /* Atomic OR publishes the bits before the seq_cst waiters load below:
     * waiters add themselves with a seq_cst RMW before rechecking pattern, so
     * either they see the new bits or we see waiters > 0 and wake them. */
    evt_fast_slot* ws = &s_flag_fast[flag_id - 1];
    if (EVT_UNLIKELY(EVT_LOAD_SC32(&ws->waiters) > 0))
        return evt_flag_wake_slow(ws);

    return CELL_OK;
}

static EVT_COLD EVT_NOIPA int64_t evt_flag_set_traced(uint32_t flag_id, uint64_t bitpat)
{
    evt_flag_set_trace_log(flag_id, bitpat);
    return evt_cold_rc(evt_flag_set_impl(flag_id, bitpat));
}

int64_t sys_event_flag_set(ppu_context* ctx)
{
    uint32_t flag_id = LV2_ARG_U32(ctx, 0);
    uint64_t bitpat  = LV2_ARG_U64(ctx, 1);

    if (EVT_UNLIKELY(EVT_LOAD_RLX32(&s_flag_set_trace) < 200))
        return evt_flag_set_traced(flag_id, bitpat);
    return evt_flag_set_impl(flag_id, bitpat);
}

void ydkj_wake_all_event_flags(void)
{
    for (int i = 0; i < SYS_EVENT_FLAG_MAX; i++) {
        sys_event_flag_info* f = &g_sys_event_flags[i];
        if (!EVT_LOAD_ACQ32(&f->active)) continue;
        evt_atomic_or64(&f->pattern, 0xFFFFFFFFFFFFFFFFull);
        evt_fast_slot* ws = &s_flag_fast[i];
        if (EVT_LOAD_SC32(&ws->waiters) > 0)
            (void)evt_flag_wake_slow(ws);
    }
}

int64_t sys_event_flag_clear(ppu_context* ctx)
{
    uint32_t flag_id = LV2_ARG_U32(ctx, 0);
    uint64_t bitpat  = LV2_ARG_U64(ctx, 1);

    if (EVT_UNLIKELY(flag_id == 0 || flag_id > SYS_EVENT_FLAG_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

    sys_event_flag_info* f = &g_sys_event_flags[flag_id - 1];
    if (EVT_UNLIKELY(!EVT_LOAD_ACQ32(&f->active)))
        return (int64_t)(int32_t)CELL_ESRCH;

    /* PS3 LV2 sys_event_flag_clear(id, bitptn) performs pattern &= bitptn
     * (bits that are 0 in bitptn are cleared; callers pass ~mask). */
    uint64_t snap = EVT_LOAD_RLX64(&f->pattern);
    if ((snap & bitpat) == snap) return CELL_OK;
    (void)evt_atomic_and64(&f->pattern, bitpat);
    return CELL_OK;
}

int64_t sys_event_flag_get(ppu_context* ctx)
{
    uint32_t flag_id  = LV2_ARG_U32(ctx, 0);
    uint32_t out_addr = LV2_ARG_PTR(ctx, 1);

    if (EVT_UNLIKELY(flag_id == 0 || flag_id > SYS_EVENT_FLAG_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

    sys_event_flag_info* f = &g_sys_event_flags[flag_id - 1];
    if (EVT_UNLIKELY(!EVT_LOAD_ACQ32(&f->active)))
        return (int64_t)(int32_t)CELL_ESRCH;

    uint64_t pattern = EVT_LOAD_ACQ64(&f->pattern);
    if (out_addr != 0)
        evt_write_be64_ptr((uint8_t*)vm_to_host(out_addr), pattern);

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Registration
 * -----------------------------------------------------------------------*/
void sys_event_init(lv2_syscall_table* tbl)
{
    /* Reset metadata without clobbering already-initialized persistent locks
     * (registration may run more than once in unit tests). */
    for (int i = 0; i < SYS_EVENT_QUEUE_MAX; i++) {
        sys_event_queue_info* q = &g_sys_event_queues[i];
        q->active = 0;
        q->protocol = 0;
        q->type = 0;
        memset(q->name, 0, sizeof(q->name));
        q->key = 0;
        q->capacity = 0;
        q->head = 0;
        q->tail = 0;
        EVT_STORE_RLX32(&q->count, 0);
        q->cancelled = 0;
        s_queue_fast[i].waiters = 0;
    }
    memset(g_sys_event_ports, 0, sizeof(g_sys_event_ports));
    for (int i = 0; i < SYS_EVENT_FLAG_MAX; i++) {
        sys_event_flag_info* f = &g_sys_event_flags[i];
        f->active = 0;
        f->protocol = 0;
        f->type = 0;
        memset(f->name, 0, sizeof(f->name));
        EVT_STORE_REL32(&f->pattern, 0);
        EVT_STORE_RLX32(&s_flag_fast[i].waiters, 0);
    }
    memset(s_queue_key_map, 0, sizeof(s_queue_key_map));
    s_queue_alloc_hint = 0;
    s_port_alloc_hint  = 0;
    s_flag_alloc_hint  = 0;

#ifdef _WIN32
    if (!s_evt_table_lock_init) {
        InitializeCriticalSection(&s_evt_table_lock);
        s_evt_table_lock_init = 1;
    }
#endif

    /* Event queues */
    lv2_syscall_register(tbl, SYS_EVENT_QUEUE_CREATE,      sys_event_queue_create);
    lv2_syscall_register(tbl, SYS_EVENT_QUEUE_DESTROY,     sys_event_queue_destroy);
    lv2_syscall_register(tbl, SYS_EVENT_QUEUE_RECEIVE,     sys_event_queue_receive);
    lv2_syscall_register(tbl, SYS_EVENT_QUEUE_TRYRECEIVE,  sys_event_queue_tryreceive);
    lv2_syscall_register(tbl, SYS_EVENT_QUEUE_DRAIN,       sys_event_queue_drain);

    /* Event ports */
    lv2_syscall_register(tbl, SYS_EVENT_PORT_CREATE,        sys_event_port_create);
    lv2_syscall_register(tbl, SYS_EVENT_PORT_DESTROY,       sys_event_port_destroy);
    lv2_syscall_register(tbl, SYS_EVENT_PORT_CONNECT_LOCAL, sys_event_port_connect_local);
    lv2_syscall_register(tbl, SYS_EVENT_PORT_DISCONNECT,    sys_event_port_disconnect);
    lv2_syscall_register(tbl, SYS_EVENT_PORT_SEND,          sys_event_port_send);

    /* Event flags */
    lv2_syscall_register(tbl, SYS_EVENT_FLAG_CREATE,   sys_event_flag_create);
    lv2_syscall_register(tbl, SYS_EVENT_FLAG_DESTROY,  sys_event_flag_destroy);
    lv2_syscall_register(tbl, SYS_EVENT_FLAG_WAIT,     sys_event_flag_wait);
    lv2_syscall_register(tbl, SYS_EVENT_FLAG_TRYWAIT,  sys_event_flag_trywait);
    lv2_syscall_register(tbl, SYS_EVENT_FLAG_SET,      sys_event_flag_set);
    lv2_syscall_register(tbl, SYS_EVENT_FLAG_CLEAR,    sys_event_flag_clear);
    lv2_syscall_register(tbl, SYS_EVENT_FLAG_GET,      sys_event_flag_get);
}
