/*
 * ps3recomp - Semaphore syscalls (implementation)
 */

#include "sys_semaphore.h"
#include "../ps3_log.h"
#include "sys_timer.h"   /* lv2_usec_deadline: sub-ms timed waits */
#include "../memory/vm.h"
#include <string.h>
#include <stdlib.h>      /* getenv (else the pointer return is truncated to int) */

#if defined(_MSC_VER)
#  include <intrin.h>
#  define SEM_PAUSE() YieldProcessor()
#  define SEM_ALIGN64 __declspec(align(64))
#  define SEM_ALIGN128 __declspec(align(128))
#  define SEM_LIKELY(x)   (x)
#  define SEM_UNLIKELY(x) (x)
#  define SEM_BSWAP32(x)  _byteswap_ulong((unsigned long)(x))
#  define SEM_LOAD_RLX32(p)     (*(const volatile int32_t*)(p))
#  define SEM_STORE_RLX32(p, v) (*(volatile int32_t*)(p) = (int32_t)(v))
static __forceinline int32_t sem_load_acq32(const volatile int32_t* p) { int32_t v = *p; _ReadBarrier(); return v; }
static __forceinline void sem_store_rel32(volatile int32_t* p, int32_t v) { _WriteBarrier(); *p = v; }
static __forceinline int32_t sem_load_sc32(const volatile int32_t* p) { return (int32_t)InterlockedCompareExchange((volatile LONG*)p, 0, 0); }
static __forceinline int sem_cas_sc32(volatile int32_t* p, int32_t* exp, int32_t des) {
    int32_t prev = (int32_t)InterlockedCompareExchange((volatile LONG*)p, (LONG)des, (LONG)*exp);
    if (prev == *exp) return 1;
    *exp = prev;
    return 0;
}
#  define SEM_LOAD_ACQ32(p)       sem_load_acq32((const volatile int32_t*)(p))
#  define SEM_STORE_REL32(p, v)   sem_store_rel32((volatile int32_t*)(p), (int32_t)(v))
#  define SEM_LOAD_SC32(p)        sem_load_sc32((const volatile int32_t*)(p))
#  define SEM_CAS_SC32(p, e, d)   sem_cas_sc32((volatile int32_t*)(p), (e), (d))
#  define SEM_CAS_AR32(p, e, d)   sem_cas_sc32((volatile int32_t*)(p), (e), (d))
#  define SEM_CAS_ACQ32(p, e, d)  sem_cas_sc32((volatile int32_t*)(p), (e), (d))
#  define SEM_ADD_SC32(p, v)      ((int32_t)InterlockedExchangeAdd((volatile LONG*)(p), (LONG)(v)) + (int32_t)(v))
#  define SEM_SUB_REL32(p, v)     ((int32_t)InterlockedExchangeAdd((volatile LONG*)(p), -(LONG)(v)) - (int32_t)(v))
#  define SEM_FADD_RLX32(p, v)    ((int32_t)InterlockedExchangeAdd((volatile LONG*)(p), (LONG)(v)))
#  define SEM_FAND_RLX32(p, v)    ((int32_t)InterlockedAnd((volatile LONG*)(p), (LONG)(v)))
#else
#  if defined(__x86_64__) || defined(__i386__)
#    define SEM_PAUSE() __builtin_ia32_pause()
#  elif defined(__aarch64__) || defined(__arm__)
#    define SEM_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#  else
#    define SEM_PAUSE() ((void)0)
#  endif
#  define SEM_ALIGN64 __attribute__((aligned(64)))
#  define SEM_ALIGN128 __attribute__((aligned(128)))
#  define SEM_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define SEM_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define SEM_BSWAP32(x)  __builtin_bswap32((uint32_t)(x))
#  define SEM_LOAD_RLX32(p)       __atomic_load_n((p), __ATOMIC_RELAXED)
#  define SEM_STORE_RLX32(p, v)   __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  define SEM_LOAD_ACQ32(p)       __atomic_load_n((p), __ATOMIC_ACQUIRE)
#  define SEM_STORE_REL32(p, v)   __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#  define SEM_LOAD_SC32(p)        __atomic_load_n((p), __ATOMIC_SEQ_CST)
#  define SEM_CAS_SC32(p, e, d)   __atomic_compare_exchange_n((p), (e), (d), 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)
#  define SEM_CAS_AR32(p, e, d)   __atomic_compare_exchange_n((p), (e), (d), 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)
#  define SEM_CAS_ACQ32(p, e, d)  __atomic_compare_exchange_n((p), (e), (d), 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)
#  define SEM_ADD_SC32(p, v)      __atomic_add_fetch((p), (v), __ATOMIC_SEQ_CST)
#  define SEM_SUB_REL32(p, v)     __atomic_sub_fetch((p), (v), __ATOMIC_RELEASE)
#  define SEM_FADD_RLX32(p, v)    __atomic_fetch_add((p), (v), __ATOMIC_RELAXED)
#  define SEM_FAND_RLX32(p, v)    __atomic_fetch_and((p), (v), __ATOMIC_RELAXED)
#endif

#if defined(_MSC_VER)
#  define SEM_COLD_NOINLINE __declspec(noinline)
#  define SEM_NOINLINE      __declspec(noinline)
#  define SEM_NOIPA
#else
#  define SEM_COLD_NOINLINE __attribute__((cold, noinline))
#  define SEM_NOINLINE      __attribute__((noinline))
#  if defined(__GNUC__) && !defined(__clang__)
#    define SEM_NOIPA       __attribute__((noipa))
#  else
#    define SEM_NOIPA
#  endif
#endif

/* All diagnostic environment checks are resolved once into a single bitmask:
 * steady-state wait/post/trywait paths only touch one cached word (and the
 * POST_LOG bit even self-clears after its first-40 / 60000 line budget). */
enum {
    SEM_FLAG_INIT     = 1u << 0,
    SEM_FLAG_ERRDBG   = 1u << 1,
    SEM_FLAG_WAITDBG  = 1u << 2,
    SEM_FLAG_TID      = 1u << 3,
    SEM_FLAG_CHAIN    = 1u << 4,
    SEM_FLAG_BC       = 1u << 5,
    SEM_FLAG_TRACE    = 1u << 6,
    SEM_FLAG_VERBOSE  = 1u << 7,
    SEM_FLAG_BADID    = 1u << 8,
    SEM_FLAG_POST_LOG = 1u << 9
};

/* Keep the hot flags word on its own 128B line: create/destroy touch the
 * alloc hint and the post diagnostic counter nearby on cold paths. */
typedef struct sem_flags_line {
    int32_t value;
    uint8_t pad[124];
} sem_flags_line;
static SEM_ALIGN128 sem_flags_line s_sem_flags = {0};
static int32_t s_sem_post_log_n = 0;
static int s_sem_alloc_hint = 0;

/* Keep cold helper return values opaque to IPO so clang does not rewrite a
 * constant-returning slowpath to void and force a hot-path stack frame. */
static volatile int64_t s_sem_cold_zero = 0;
static inline int64_t sem_cold_rc(int64_t rc)
{
    return rc + s_sem_cold_zero;
}

static SEM_COLD_NOINLINE void sem_init_flags_impl(void)
{
    int32_t f = SEM_FLAG_INIT | SEM_FLAG_POST_LOG;
    if (getenv("SEM_ERRDBG"))      f |= SEM_FLAG_ERRDBG;
    if (getenv("SEM_WAITDBG"))     f |= SEM_FLAG_WAITDBG;
    if (getenv("SEMTID"))          f |= SEM_FLAG_TID;
    if (getenv("SEMCHAIN"))        f |= SEM_FLAG_CHAIN;
    if (getenv("PS3_BREADCRUMB"))  f |= SEM_FLAG_BC;
    if (getenv("PS3_SEMTRACE"))    f |= SEM_FLAG_TRACE;
    if (getenv("SEM_BADID"))       f |= SEM_FLAG_BADID;

    /* TSan-clean cached mirror of ps3_log_verbose() (avoids modifying ps3_log.h). */
    const char* e = getenv("PS3_VERBOSE");
    int verbose;
    if (e) verbose = (e[0] && e[0] != '0') ? 1 : 0;
    else   verbose = !PS3_ISATTY_STDERR();
    if (verbose) f |= SEM_FLAG_VERBOSE;

    SEM_STORE_REL32(&s_sem_flags.value, f);
}

#ifdef _WIN32
static INIT_ONCE s_sem_flags_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK sem_init_flags_once_cb(PINIT_ONCE once, PVOID param, PVOID* ctx)
{
    (void)once; (void)param; (void)ctx;
    sem_init_flags_impl();
    return TRUE;
}
static SEM_COLD_NOINLINE int32_t sem_init_flags_once(void)
{
    InitOnceExecuteOnce(&s_sem_flags_once, sem_init_flags_once_cb, NULL, NULL);
    return SEM_LOAD_ACQ32(&s_sem_flags.value);
}
#else
static pthread_once_t s_sem_flags_once = PTHREAD_ONCE_INIT;
static SEM_COLD_NOINLINE int32_t sem_init_flags_once(void)
{
    pthread_once(&s_sem_flags_once, sem_init_flags_impl);
    return SEM_LOAD_ACQ32(&s_sem_flags.value);
}
#endif

static inline int32_t sem_get_flags(void)
{
    int32_t f = SEM_LOAD_ACQ32(&s_sem_flags.value);
    if (SEM_UNLIKELY(!(f & SEM_FLAG_INIT)))
        f = sem_init_flags_once();
    return f;
}

/* 128-byte-aligned hot semaphore slots: the canonical count/limits and the
 * Dekker waiter word live in the cache-line-padded sidecar, so adjacent
 * semaphores never bounce the public g_sys_semaphores[] metadata lines on
 * the lock-free wait/post/trywait/get_value fast paths. The 128B stride also
 * keeps neighbouring semaphores out of one 128B adjacent-line prefetch pair
 * (Zen 2 / Apple Silicon) as well as off each other's 64B cache lines.
 * g_sys_semaphores[].value is kept only as a diagnostic mirror (updated on
 * create and contention); the hot get_value syscall no longer dirties that
 * unpadded public table line. */
typedef struct sem_fast_slot {
    int32_t value;
    int32_t active;
    int32_t max_value;
    int32_t waiters;
    uint8_t pad[112];
} sem_fast_slot;
static SEM_ALIGN128 sem_fast_slot s_sem_fast[SYS_SEMAPHORE_MAX];

/* ---------------------------------------------------------------------------
 * Globals
 * -----------------------------------------------------------------------*/
sys_semaphore_info g_sys_semaphores[SYS_SEMAPHORE_MAX];

#ifdef _WIN32
static SRWLOCK s_sem_table_lock = SRWLOCK_INIT;
static void sem_table_lock(void)   { AcquireSRWLockExclusive(&s_sem_table_lock); }
static void sem_table_unlock(void) { ReleaseSRWLockExclusive(&s_sem_table_lock); }
#else
static pthread_mutex_t  s_sem_table_lock = PTHREAD_MUTEX_INITIALIZER;
static void sem_table_lock(void)   { pthread_mutex_lock(&s_sem_table_lock); }
static void sem_table_unlock(void) { pthread_mutex_unlock(&s_sem_table_lock); }
#endif

static inline void write_be32(uint32_t addr, uint32_t val)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    val = SEM_BSWAP32(val);
#endif
    memcpy(vm_to_host(addr), &val, 4);
}

static inline uint32_t read_be32(uint32_t addr)
{
    uint32_t v;
    memcpy(&v, vm_to_host(addr), 4);
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    v = SEM_BSWAP32(v);
#endif
    return v;
}

/* ---------------------------------------------------------------------------
 * lbp_hang_census (diagnostic; called from the hang watchdog)
 *
 * Reads the LBP resource-manager's three work-queue depths straight out of
 * guest memory and cross-references each queue's semaphore runtime value. The
 * manager pointer lives at guest [TOC(0x93BCC0)-25864] = 0x009357B8; each queue
 * struct has +0=base, +4=count, +8=capacity, +0x30=sem_id, +0x34=done flag.
 *
 * Reading:  count>0 with sem.value==0  => item enqueued but no post reached the
 *           consumer (lost wakeup / producer bug), OR the consumer left (done!=0)
 *           without draining. count>0 with sem.value>0 => a post is pending and
 *           unconsumed (the consumer has exited). all counts 0 => queues drained,
 *           the stall is in completion signalling, not the pump.
 * -----------------------------------------------------------------------*/
void lbp_hang_census(void)
{
    uint32_t mgr = read_be32(0x009357B8);
    fprintf(stderr, "\n[HANGCENSUS] resource-manager mgr=0x%08X\n", mgr);
    const uint32_t qoff[3] = { 0x3C, 0x40, 0x44 };
    int poke = getenv("POKESEM") ? 1 : 0;
    (void)poke;
    for (int i = 0; i < 3; i++) {
        uint32_t q    = read_be32(mgr + qoff[i]);
        uint32_t base = read_be32(q + 0x00);
        uint32_t cnt  = read_be32(q + 0x04);
        uint32_t cap  = read_be32(q + 0x08);
        uint32_t sem  = read_be32(q + 0x30);
        /* the guest done flag is the BYTE at address q+0x34 = big-endian high byte */
        uint32_t done = (read_be32(q + 0x34) >> 24) & 0xFF;
        fprintf(stderr, "[HANGCENSUS] q[%d]@mgr+0x%02X ptr=0x%08X count=%u cap=%u sem=%u done=%u base=0x%08X\n",
                i, qoff[i], q, cnt, cap, sem, done, base);
        fprintf(stderr, "[HANGCENSUS]   raw:");
        for (uint32_t o = 0; o <= 0x34; o += 4) fprintf(stderr, " +%02X=%08X", o, read_be32(q + o));
        fprintf(stderr, "\n");
        if (sem >= 1 && sem <= SYS_SEMAPHORE_MAX) {
            sem_fast_slot* qf = &s_sem_fast[sem - 1];
            int32_t qv = SEM_LOAD_RLX32(&qf->value);
            fprintf(stderr, "[HANGCENSUS]   sem=%u runtime: active=%d value=%d max=%d\n",
                    sem, SEM_LOAD_RLX32(&qf->active), qv, SEM_LOAD_RLX32(&qf->max_value));
#ifdef _WIN32
            sys_semaphore_info* qs = &g_sys_semaphores[sem - 1];
            /* POKESEM experiment: if the guest queue holds more items than the
             * semaphore has been posted for, the wakeup was lost -- post the
             * deficit and see whether the consumer drains it and the load proceeds. */
            if (poke && SEM_LOAD_RLX32(&qf->active) && (int)cnt > qv) {
                int deficit = (int)cnt - qv;
                EnterCriticalSection(&qs->value_lock);
                qv = SEM_LOAD_SC32(&qf->value) + deficit;
                SEM_STORE_REL32(&qf->value, qv);
                SEM_STORE_REL32(&qs->value, qv);
                LeaveCriticalSection(&qs->value_lock);
                ReleaseSemaphore(qs->sem_handle, deficit, NULL);
                fprintf(stderr, "[HANGCENSUS]   *** POKED sem=%u by %d (count=%u > value) ***\n",
                        sem, deficit, cnt);
            }
#endif
        }
    }
#ifdef _WIN32
    /* POKE7=<id>: one-shot force-post of an arbitrary semaphore, to test whether a
     * starved gate (e.g. the completion sem tid0 polls) is merely a lost wakeup --
     * if the load then proceeds, the state was ready and only the signal was lost. */
    { const char* pk = getenv("POKE7");
      if (pk && *pk) {
        static int done_pk = 0;
        if (!done_pk) { done_pk = 1;
          int id = atoi(pk);
          if (id >= 1 && id <= SYS_SEMAPHORE_MAX && SEM_LOAD_RLX32(&s_sem_fast[id-1].active)) {
            sem_fast_slot* pf = &s_sem_fast[id-1];
            sys_semaphore_info* ps = &g_sys_semaphores[id-1];
            EnterCriticalSection(&ps->value_lock);
            int32_t nv = SEM_LOAD_SC32(&pf->value) + 1;
            SEM_STORE_REL32(&pf->value, nv);
            SEM_STORE_REL32(&ps->value, nv);
            LeaveCriticalSection(&ps->value_lock);
            ReleaseSemaphore(ps->sem_handle, 1, NULL);
            fprintf(stderr, "[HANGCENSUS] *** FORCE-POSTED sem=%d by 1 (POKE7 test) ***\n", id);
          }
        }
      }
    }
#endif
    fflush(stderr);
}

/* ---------------------------------------------------------------------------
 * lbp_unstick_once (diagnostic; called on a timer when UNSTICK is set)
 *
 * Tests the lost-wakeup hypothesis: the loader is a producer/consumer pipeline
 * whose "an item is ready / work is done" nudge posts are intermittently lost
 * (the hang is nondeterministic). Each tick:
 *   - for each of the 3 resource-manager queues, if the guest item count exceeds
 *     the semaphore value, post the deficit (a lost enqueue-post) so the consumer
 *     drains it and advances the resource one load-step;
 *   - nudge the top-level completion sem (id 7) so tid0 re-checks its predicate.
 * If the title then reaches the loading screen, the deadlock IS lost wakeups and
 * the real fix is to make the guest producer/consumer handshake race-free.
 * -----------------------------------------------------------------------*/
void lbp_unstick_once(void)
{
#ifdef _WIN32
    uint32_t mgr = read_be32(0x009357B8);
    if (!mgr) return;
    const uint32_t qoff[3] = { 0x3C, 0x40, 0x44 };
    for (int i = 0; i < 3; i++) {
        uint32_t q   = read_be32(mgr + qoff[i]);
        uint32_t cnt = read_be32(q + 0x04);
        uint32_t sem = read_be32(q + 0x30);
        if (sem >= 1 && sem <= SYS_SEMAPHORE_MAX && SEM_LOAD_RLX32(&s_sem_fast[sem-1].active)) {
            sem_fast_slot* pf = &s_sem_fast[sem-1];
            sys_semaphore_info* ps = &g_sys_semaphores[sem-1];
            int32_t pv = SEM_LOAD_RLX32(&pf->value);
            if ((int)cnt > pv) {
                int d = (int)cnt - pv;
                EnterCriticalSection(&ps->value_lock);
                pv = SEM_LOAD_SC32(&pf->value) + d;
                SEM_STORE_REL32(&pf->value, pv);
                SEM_STORE_REL32(&ps->value, pv);
                LeaveCriticalSection(&ps->value_lock);
                ReleaseSemaphore(ps->sem_handle, d, NULL);
            }
        }
    }
    /* nudge the completion sem (id 7) so tid0 re-evaluates the load predicate */
    if (SEM_LOAD_RLX32(&s_sem_fast[7-1].active)) {
        sem_fast_slot* pf = &s_sem_fast[7-1];
        sys_semaphore_info* ps = &g_sys_semaphores[7-1];
        if (SEM_LOAD_RLX32(&pf->value) < 2) {
            EnterCriticalSection(&ps->value_lock);
            int32_t nv = SEM_LOAD_SC32(&pf->value) + 1;
            SEM_STORE_REL32(&pf->value, nv);
            SEM_STORE_REL32(&ps->value, nv);
            LeaveCriticalSection(&ps->value_lock);
            ReleaseSemaphore(ps->sem_handle, 1, NULL);
        }
    }
#endif
}

/* ---------------------------------------------------------------------------
 * sys_semaphore_create
 *
 * r3 = pointer to receive semaphore ID (u32*)
 * r4 = pointer to attribute struct
 * r5 = initial value
 * r6 = max value
 * -----------------------------------------------------------------------*/
/* Keep the birth diagnostic (first 48 creates) out of the create syscall so
 * its format strings and atomic counter stay in the cold section. */
static SEM_COLD_NOINLINE void sem_diag_create(uint32_t sem_id, const char* name,
                                              int32_t initial, int32_t max_val,
                                              uint32_t id_out_addr, ppu_context* ctx)
{
    static int _n = 0;
    if (SEM_LOAD_RLX32(&_n) < 48 && SEM_FADD_RLX32(&_n, 1) < 48)
        fprintf(stderr, "[sem] create id=%u name='%.8s' init=%d max=%d id_out=0x%08X lr=0x%08X\n",
                sem_id, name, initial, max_val, id_out_addr, (uint32_t)ctx->lr);
}

/* Diagnostic for an operation on a semaphore id that was never created. The id
 * itself says nothing; what matters is where the guest READ it from, so dump the
 * caller and every register that looks like a guest pointer. Deduped by (id, lr)
 * because such a caller is invariably spinning. */
static SEM_COLD_NOINLINE void sem_report_bad_id(ppu_context* ctx, uint32_t sem_id, const char* op, int32_t flags)
{
    if (!(flags & SEM_FLAG_BADID)) return;
    static uint64_t seen[32]; static int nseen = 0;
    uint64_t key = ((uint64_t)sem_id << 32) | (uint32_t)ctx->lr;
    for (int i = 0; i < nseen; i++) if (seen[i] == key) return;
    if (nseen < 32) seen[nseen++] = key;
    fprintf(stderr, "[sem-badid] %s id=%u lr=0x%08X tid=%u regs:", op, sem_id,
            (uint32_t)ctx->lr, (unsigned)ctx->thread_id);
    for (int r = 3; r < 32; r++) {
        uint32_t v = (uint32_t)ctx->gpr[r];
        if (v >= 0x10000 && v < 0x20000000u) fprintf(stderr, " r%d=0x%08X", r, v);
    }
    fprintf(stderr, "%c", 10);
    fflush(stderr);
}

static SEM_COLD_NOINLINE int64_t sem_bad_id_rc(ppu_context* ctx, uint32_t sem_id,
                                               const char* op, int32_t flags)
{
    sem_report_bad_id(ctx, sem_id, op, flags);
    return sem_cold_rc((int64_t)(int32_t)CELL_ESRCH);
}

int64_t sys_semaphore_create(ppu_context* ctx)
{
    uint32_t id_out_addr  = LV2_ARG_PTR(ctx, 0);
    uint32_t attr_addr    = LV2_ARG_PTR(ctx, 1);
    int32_t  initial      = LV2_ARG_S32(ctx, 2);
    int32_t  max_val      = LV2_ARG_S32(ctx, 3);

    if (max_val <= 0 || initial < 0 || initial > max_val)
        return (int64_t)(int32_t)CELL_EINVAL;

    /* Guest attribute reads happen outside the global table lock. */
    uint32_t protocol = 0;
    char name[9] = {0};
    if (attr_addr != 0) {
        const uint8_t* attr_raw = (const uint8_t*)vm_to_host(attr_addr);
        memcpy(&protocol, attr_raw, 4);
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
        protocol = SEM_BSWAP32(protocol);
#endif
        memcpy(name, attr_raw + 8, 8); /* name at offset 8 */
    }

    sem_table_lock();

    int slot = -1;
    int start = s_sem_alloc_hint;
    for (int n = 0; n < SYS_SEMAPHORE_MAX; n++) {
        int i = (start + n) & (SYS_SEMAPHORE_MAX - 1);
        if (!SEM_LOAD_RLX32(&s_sem_fast[i].active)) { slot = i; break; }
    }
    if (slot < 0) {
        sem_table_unlock();
        return (int64_t)(int32_t)CELL_EAGAIN;
    }
    s_sem_alloc_hint = (slot + 1) & (SYS_SEMAPHORE_MAX - 1);

    sys_semaphore_info* s = &g_sys_semaphores[slot];
    sem_fast_slot* fs = &s_sem_fast[slot];
    memset(s, 0, sizeof(*s));
    SEM_STORE_RLX32(&fs->active, 0);
    SEM_STORE_RLX32(&fs->waiters, 0);
    SEM_STORE_RLX32(&fs->max_value, max_val);
    SEM_STORE_RLX32(&fs->value, initial);
    SEM_STORE_RLX32(&s->value, initial);
    s->max_value = max_val;
    s->protocol = protocol;
    memcpy(s->name, name, 8);

#ifdef _WIN32
    /* The kernel semaphore is a wake channel, not a second count. */
    s->sem_handle = CreateSemaphoreA(NULL, 0, 0x7FFFFFFF, NULL);
    InitializeCriticalSection(&s->value_lock);
    if (s->sem_handle == NULL) {
        sem_table_unlock();
        return (int64_t)(int32_t)CELL_EAGAIN;
    }
#else
    pthread_mutex_init(&s->mtx, NULL);
    pthread_cond_init(&s->cv, NULL);
#endif
    SEM_STORE_REL32(&fs->active, 1);
    SEM_STORE_REL32(&s->active, 1);

    uint32_t sem_id = (uint32_t)(slot + 1);
    sem_table_unlock();

    /* Guest write and diagnostic I/O stay outside the table lock. */
    if (id_out_addr != 0) {
        write_be32(id_out_addr, sem_id);
    }

    /* Identify every semaphore at birth: name + creator's guest LR. The
     * LBP movie stall was a 2369-waits/0-posts semaphore whose OWNER took
     * grep archaeology to guess -- the name would have said it instantly. */
    sem_diag_create(sem_id, name, initial, max_val, id_out_addr, ctx);

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_semaphore_destroy
 *
 * r3 = sem_id
 * -----------------------------------------------------------------------*/
int64_t sys_semaphore_destroy(ppu_context* ctx)
{
    uint32_t sem_id = LV2_ARG_U32(ctx, 0);

    if (sem_id == 0 || sem_id > SYS_SEMAPHORE_MAX)
        return (int64_t)(int32_t)CELL_ESRCH;

    sem_table_lock();

    int slot = (int)(sem_id - 1);
    sys_semaphore_info* s = &g_sys_semaphores[slot];
    sem_fast_slot* fs = &s_sem_fast[slot];
    if (!SEM_LOAD_RLX32(&fs->active)) {
        sem_table_unlock();
        return (int64_t)(int32_t)CELL_ESRCH;
    }

    SEM_STORE_REL32(&fs->active, 0);
    SEM_STORE_REL32(&s->active, 0);
    if (slot < s_sem_alloc_hint) s_sem_alloc_hint = slot;
#ifdef _WIN32
    CloseHandle(s->sem_handle);
    DeleteCriticalSection(&s->value_lock);
#else
    pthread_cond_destroy(&s->cv);
    pthread_mutex_destroy(&s->mtx);
#endif

    sem_table_unlock();
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_semaphore_wait
 *
 * r3 = sem_id
 * r4 = timeout_usec (0 = infinite)
 * -----------------------------------------------------------------------*/
static SEM_COLD_NOINLINE void sem_diag_wait_err(ppu_context* ctx, int64_t r)
{
    static int n = 0;
    if (SEM_LOAD_RLX32(&n) < 12 && SEM_FADD_RLX32(&n, 1) < 12)
        fprintf(stderr, "[sem] wait(sem=%u) -> %lld%c",
                (unsigned)ctx->gpr[3], (long long)r, 10);
}

static SEM_COLD_NOINLINE void sem_diag_waitdbg(ppu_context* ctx)
{
    static int _n = 0;
    if (SEM_LOAD_RLX32(&_n) < 20 && SEM_FADD_RLX32(&_n, 1) < 20)
        fprintf(stderr, "[sem] wait(id=%u) tid=%llu%c", (unsigned)ctx->gpr[3],
                (unsigned long long)ctx->thread_id, 10);
}

static SEM_COLD_NOINLINE void sem_diag_wait_enter(ppu_context* ctx, uint32_t sem_id,
                                                  uint64_t timeout_us, int32_t flags)
{
    if (flags & SEM_FLAG_TID) {
        static int _n = 0;
        if (SEM_LOAD_RLX32(&_n) < 60000 && SEM_FADD_RLX32(&_n, 1) < 60000)
            fprintf(stderr, "[WAIT tid=%llu] semaphore_wait(sem=%u timeout=%llu cia=0x%08X lr=0x%08X)\n",
                    (unsigned long long)ctx->thread_id, sem_id, (unsigned long long)timeout_us,
                    (unsigned)ctx->cia, (unsigned)ctx->lr);
    } else if (flags & SEM_FLAG_VERBOSE) {
        fprintf(stderr, "[WAIT] semaphore_wait(sem=%u timeout=%llu)\n", sem_id, (unsigned long long)timeout_us);
    }
    if (flags & SEM_FLAG_BC) {
        static int w = 0;
        if ((SEM_FADD_RLX32(&w, 1) + 1) % 500 == 0) {
            extern void lbp_breadcrumb_dump(const char*);
            lbp_breadcrumb_dump("semwait");
        }
    }
    if (sem_id == 7 && ctx->thread_id == 0 && (flags & SEM_FLAG_CHAIN)) {
        static int _c = 0;
        if (SEM_LOAD_RLX32(&_c) < 2 && SEM_FADD_RLX32(&_c, 1) < 2) {
            extern void ppu_log_host_chain(const char*);
            ppu_log_host_chain("sem7-wait-tid0");
        }
    }
}

static SEM_COLD_NOINLINE int64_t sem_diag_trywait_inactive(uint32_t sem_id,
                                                           const sem_fast_slot* fs)
{
    static int _n = 0;
    if (SEM_LOAD_RLX32(&_n) < 6 && SEM_FADD_RLX32(&_n, 1) < 6)
        fprintf(stderr, "[sem] post(id=%u) -> ESRCH: slot inactive"
                        " (value=%d max=%d)%c",
                sem_id, SEM_LOAD_RLX32(&fs->value),
                SEM_LOAD_RLX32(&fs->max_value), 10);
    return sem_cold_rc((int64_t)(int32_t)CELL_ESRCH);
}

static SEM_COLD_NOINLINE void sem_diag_wait_all(ppu_context* ctx, uint32_t sem_id,
                                                uint64_t timeout_us, int32_t flags)
{
    if (flags & SEM_FLAG_WAITDBG)
        sem_diag_waitdbg(ctx);
    if (flags & (SEM_FLAG_TID | SEM_FLAG_VERBOSE | SEM_FLAG_BC | SEM_FLAG_CHAIN))
        sem_diag_wait_enter(ctx, sem_id, timeout_us, flags);
}

static SEM_COLD_NOINLINE void sem_diag_post(ppu_context* ctx, uint32_t sem_id,
                                            int32_t count, int32_t flags)
{
    if (flags & SEM_FLAG_POST_LOG) {
        const int tid_on = (flags & SEM_FLAG_TID) != 0;
        const int limit  = tid_on ? 60000 : 40;
        int idx = SEM_FADD_RLX32(&s_sem_post_log_n, 1);
        if (SEM_LIKELY(idx < limit)) {
            if (tid_on)
                fprintf(stderr, "[WAKE tid=%llu] semaphore_post(sem=%u count=%d)\n",
                        (unsigned long long)ctx->thread_id, sem_id, count);
            else
                fprintf(stderr, "[WAKE] semaphore_post(sem=%u count=%d)\n", sem_id, count);
        } else {
            SEM_FAND_RLX32(&s_sem_flags.value, ~(int32_t)SEM_FLAG_POST_LOG);
        }
    }
    if (sem_id == 3 && (flags & SEM_FLAG_CHAIN)) {
        static int _c = 0;
        if (SEM_LOAD_RLX32(&_c) < 3 && SEM_FADD_RLX32(&_c, 1) < 3) {
            extern void ppu_log_host_chain(const char*);
            fprintf(stderr, "[SEMCHAIN] sem=3 post by tid=%llu\n", (unsigned long long)ctx->thread_id);
            ppu_log_host_chain("sem3-post");
        }
    }
}

static SEM_COLD_NOINLINE void sem_diag_overflow(uint32_t sem_id, int32_t v,
                                                int32_t count, int32_t max_v)
{
    static int _n = 0;
    if (SEM_LOAD_RLX32(&_n) < 6 && SEM_FADD_RLX32(&_n, 1) < 6)
        fprintf(stderr, "[SEMTRACE] post OVERFLOW id=%u value=%d+%d > max=%d\n",
                sem_id, v, count, max_v);
}

static SEM_COLD_NOINLINE int64_t sem_wait_bad_id(ppu_context* ctx, uint32_t sem_id, int32_t flags)
{
    sem_report_bad_id(ctx, sem_id, "wait", flags);
    if (flags & SEM_FLAG_ERRDBG)
        sem_diag_wait_err(ctx, (int64_t)(int32_t)CELL_ESRCH);
    return sem_cold_rc((int64_t)(int32_t)CELL_ESRCH);
}

static SEM_COLD_NOINLINE int64_t sem_wait_inactive(ppu_context* ctx, int32_t flags)
{
    int64_t r = (int64_t)(int32_t)CELL_ESRCH;
    if (flags & SEM_FLAG_ERRDBG)
        sem_diag_wait_err(ctx, r);
    return sem_cold_rc(r);
}

/* Lock-free token acquire: single CAS when a token is available, else a brief
 * read-only pause spin to catch active cross-core producers without paying a
 * futex_wait/futex_wake roundtrip (~1.2 us on Zen 2). */
static inline int sem_wait_try_fast(sem_fast_slot* fs)
{
    int32_t v = SEM_LOAD_RLX32(&fs->value);
    while (v > 0) {
        if (SEM_CAS_ACQ32(&fs->value, &v, v - 1))
            return 1;
    }
    for (int sp = 0; sp < 32; sp++) {
        SEM_PAUSE();
        v = SEM_LOAD_RLX32(&fs->value);
        if (v > 0 && SEM_CAS_ACQ32(&fs->value, &v, v - 1))
            return 1;
    }
    return 0;
}

/* Blocking path kept out of sys_semaphore_wait so the uncontended token
 * acquisition avoids the block path's stack canary/large frame. */
static SEM_NOINLINE int64_t sem_wait_block(uint32_t sem_id, uint64_t timeout_us, sem_fast_slot* fs)
{
    /* Let a port complete pending SPU jobs and refresh the public diagnostic
     * mirror only when the lock-free attempt failed. */
    { extern void ps3_spu_job_complete_pending(void); ps3_spu_job_complete_pending(); }
    /* The completion hook may have posted a token: retry lock-free before
     * taking the mutex/cv and parking. */
    {
        int32_t v = SEM_LOAD_RLX32(&fs->value);
        while (v > 0) {
            if (SEM_CAS_ACQ32(&fs->value, &v, v - 1))
                return CELL_OK;
        }
    }
    sys_semaphore_info* s = &g_sys_semaphores[sem_id - 1];
    SEM_STORE_RLX32(&s->value, SEM_LOAD_RLX32(&fs->value));
#ifdef _WIN32
    int64_t deadline = (timeout_us > 0) ? lv2_usec_deadline(timeout_us) : 0;
    for (;;) {
        EnterCriticalSection(&s->value_lock);
        SEM_ADD_SC32(&fs->waiters, 1);
        int32_t v = SEM_LOAD_RLX32(&fs->value);
        while (v > 0) {
            if (SEM_CAS_ACQ32(&fs->value, &v, v - 1)) {
                SEM_SUB_REL32(&fs->waiters, 1);
                SEM_STORE_RLX32(&s->value, SEM_LOAD_RLX32(&fs->value));
                LeaveCriticalSection(&s->value_lock);
                return CELL_OK;
            }
        }
        if (timeout_us > 0 && lv2_deadline_passed(deadline)) {
            SEM_SUB_REL32(&fs->waiters, 1);
            SEM_STORE_RLX32(&s->value, SEM_LOAD_RLX32(&fs->value));
            LeaveCriticalSection(&s->value_lock);
            return (int64_t)(int32_t)CELL_ETIMEDOUT;
        }
        s->waiters++;
        LeaveCriticalSection(&s->value_lock);

        if (timeout_us != 0 && timeout_us < 1000) {
            /* Sub-ms timed waits: zero-timeout drain of any wake token, then
             * yield, matching the mutex/event sub-ms deadline polling path. */
            if (WaitForSingleObject(s->sem_handle, 0) != WAIT_OBJECT_0)
                SwitchToThread();
        } else {
            DWORD ms = (timeout_us == 0) ? INFINITE : 1;
            WaitForSingleObject(s->sem_handle, ms);
        }

        EnterCriticalSection(&s->value_lock);
        if (s->waiters > 0) s->waiters--;
        SEM_SUB_REL32(&fs->waiters, 1);
        LeaveCriticalSection(&s->value_lock);
    }
#else
    pthread_mutex_lock(&s->mtx);
    SEM_ADD_SC32(&fs->waiters, 1);
    s->waiters++;

    if (timeout_us == 0) {
        for (;;) {
            int32_t v = SEM_LOAD_RLX32(&fs->value);
            if (v > 0) {
                if (SEM_CAS_ACQ32(&fs->value, &v, v - 1))
                    break;
                continue;
            }
            pthread_cond_wait(&s->cv, &s->mtx);
        }
    } else {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec  += (time_t)(timeout_us / 1000000);
        ts.tv_nsec += (long)((timeout_us % 1000000) * 1000);
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec++;
            ts.tv_nsec -= 1000000000L;
        }
        for (;;) {
            int32_t v = SEM_LOAD_RLX32(&fs->value);
            if (v > 0) {
                if (SEM_CAS_ACQ32(&fs->value, &v, v - 1))
                    break;
                continue;
            }
            int rc = pthread_cond_timedwait(&s->cv, &s->mtx, &ts);
            if (rc == ETIMEDOUT) {
                s->waiters--;
                SEM_SUB_REL32(&fs->waiters, 1);
                SEM_STORE_RLX32(&s->value, SEM_LOAD_RLX32(&fs->value));
                pthread_mutex_unlock(&s->mtx);
                return (int64_t)(int32_t)CELL_ETIMEDOUT;
            }
        }
    }

    s->waiters--;
    SEM_SUB_REL32(&fs->waiters, 1);
    SEM_STORE_RLX32(&s->value, SEM_LOAD_RLX32(&fs->value));
    pthread_mutex_unlock(&s->mtx);
#endif

    return CELL_OK;
}

static SEM_NOINLINE int64_t sem_wait_slow(ppu_context* ctx, uint32_t sem_id,
                                          uint64_t timeout_us, int32_t flags, sem_fast_slot* fs)
{
    int64_t r = sem_wait_block(sem_id, timeout_us, fs);
    if (SEM_UNLIKELY((flags & SEM_FLAG_ERRDBG) && r))
        sem_diag_wait_err(ctx, r);
    return r;
}

#define SEM_DIAG_WAIT_MASK (SEM_FLAG_WAITDBG | SEM_FLAG_TID | SEM_FLAG_VERBOSE | \
                            SEM_FLAG_BC | SEM_FLAG_CHAIN)

/* Contended wait entry: the hot path already validated flags/id/active, so
 * skip the slowpath's rescan and go straight to the timeout load + park. */
static SEM_COLD_NOINLINE int64_t sem_wait_contended(ppu_context* ctx, uint32_t sem_id,
                                                    int32_t flags, sem_fast_slot* fs)
{
    uint64_t timeout_us = LV2_ARG_U64(ctx, 1);
    return sem_wait_slow(ctx, sem_id, timeout_us, flags, fs);
}

/* Everything outside the uncontended token acquisition lives here so the hot
 * syscall stays a leaf: cold calls are tail jumps and the 64-bit timeout load
 * is skipped unless we actually need to block/diagnose. */
static SEM_COLD_NOINLINE int64_t sem_wait_slowpath(ppu_context* ctx, int32_t flags)
{
    uint32_t sem_id     = LV2_ARG_U32(ctx, 0);
    uint64_t timeout_us = LV2_ARG_U64(ctx, 1);

    if (SEM_UNLIKELY(!(flags & SEM_FLAG_INIT)))
        flags = sem_init_flags_once();
    if (SEM_UNLIKELY(flags & SEM_DIAG_WAIT_MASK))
        sem_diag_wait_all(ctx, sem_id, timeout_us, flags);

    if (SEM_UNLIKELY(sem_id == 0 || sem_id > SYS_SEMAPHORE_MAX))
        return sem_wait_bad_id(ctx, sem_id, flags);

    sem_fast_slot* fs = &s_sem_fast[sem_id - 1];
    if (SEM_UNLIKELY(!SEM_LOAD_ACQ32(&fs->active)))
        return sem_wait_inactive(ctx, flags);
    if (sem_wait_try_fast(fs))
        return CELL_OK;

    return sem_wait_slow(ctx, sem_id, timeout_us, flags, fs);
}

int64_t sys_semaphore_wait(ppu_context* ctx)
{
    /* flags is a single immutable post-once word on the steady-state path;
     * acquire is only needed when taking the cold/diagnostic slowpath. */
    const int32_t flags = SEM_LOAD_RLX32(&s_sem_flags.value);
    if (SEM_UNLIKELY((flags & (SEM_FLAG_INIT | SEM_DIAG_WAIT_MASK)) != SEM_FLAG_INIT)) {
        const int32_t sflags = (flags & SEM_FLAG_INIT) ? SEM_LOAD_ACQ32(&s_sem_flags.value) : flags;
        return sem_wait_slowpath(ctx, sflags);
    }

    uint32_t sem_id = LV2_ARG_U32(ctx, 0);
    if (SEM_UNLIKELY(sem_id == 0 || sem_id > SYS_SEMAPHORE_MAX))
        return sem_wait_bad_id(ctx, sem_id, flags);

    sem_fast_slot* fs = &s_sem_fast[sem_id - 1];
    if (SEM_UNLIKELY(!SEM_LOAD_ACQ32(&fs->active)))
        return sem_wait_inactive(ctx, flags);

    if (SEM_LIKELY(sem_wait_try_fast(fs)))
        return CELL_OK;
    return sem_wait_contended(ctx, sem_id, flags, fs);
}

/* ---------------------------------------------------------------------------
 * sys_semaphore_trywait
 *
 * r3 = sem_id
 * -----------------------------------------------------------------------*/
static SEM_COLD_NOINLINE int64_t sem_trywait_bad_id(ppu_context* ctx, uint32_t sem_id)
{
    return sem_bad_id_rc(ctx, sem_id, "trywait", sem_get_flags());
}

static SEM_NOINLINE int64_t sem_trywait_miss(void)
{
    /* Failed poll: let a port complete pending SPU jobs; the success path
     * stays a leaf with no external hook call. */
    extern void ps3_spu_job_complete_pending(void);
    ps3_spu_job_complete_pending();
    return sem_cold_rc((int64_t)(int32_t)CELL_EBUSY);
}

int64_t sys_semaphore_trywait(ppu_context* ctx)
{
    uint32_t sem_id = LV2_ARG_U32(ctx, 0);

    if (SEM_UNLIKELY(sem_id == 0 || sem_id > SYS_SEMAPHORE_MAX))
        return sem_trywait_bad_id(ctx, sem_id);

    sem_fast_slot* fs = &s_sem_fast[sem_id - 1];
    if (SEM_UNLIKELY(!SEM_LOAD_ACQ32(&fs->active)))
        return sem_diag_trywait_inactive(sem_id, fs);

    /* Fully lock-free trywait: single CAS when token available, zero lock on empty. */
    int32_t v = SEM_LOAD_RLX32(&fs->value);
    while (v > 0) {
        if (SEM_CAS_ACQ32(&fs->value, &v, v - 1))
            return CELL_OK;
    }
    return sem_trywait_miss();
}

/* ---------------------------------------------------------------------------
 * sys_semaphore_post
 *
 * r3 = sem_id
 * r4 = count (number to post)
 * -----------------------------------------------------------------------*/
static SEM_COLD_NOINLINE SEM_NOIPA int64_t sem_post_wake(uint32_t sem_id, int32_t count, sem_fast_slot* fs)
{
    sys_semaphore_info* s = &g_sys_semaphores[sem_id - 1];
    /* Contention only: refresh the public diagnostic mirror. */
    SEM_STORE_RLX32(&s->value, SEM_LOAD_RLX32(&fs->value));
#ifdef _WIN32
    EnterCriticalSection(&s->value_lock);
    int wake = (count < s->waiters) ? count : s->waiters;
    LeaveCriticalSection(&s->value_lock);
    if (wake > 0)
        ReleaseSemaphore(s->sem_handle, wake, NULL);
#else
    pthread_mutex_lock(&s->mtx);
    int parked = s->waiters;
    int wake = (count < parked) ? count : parked;
    if (wake > 0) {
        if (wake == parked) pthread_cond_broadcast(&s->cv);
        else for (int i = 0; i < wake; i++) pthread_cond_signal(&s->cv);
    }
    pthread_mutex_unlock(&s->mtx);
#endif
    return sem_cold_rc(CELL_OK);
}

#define SEM_DIAG_POST_MASK (SEM_FLAG_POST_LOG | SEM_FLAG_CHAIN)

static SEM_COLD_NOINLINE int64_t sem_post_overflow(uint32_t sem_id, int32_t v,
                                                   int32_t count, int32_t max_v,
                                                   int32_t flags)
{
    if (flags & SEM_FLAG_TRACE)
        sem_diag_overflow(sem_id, v, count, max_v);
    return sem_cold_rc((int64_t)(int32_t)CELL_EBUSY);
}

/* Cold/diagnostic/error/overflow path for post; keeps the hot post a leaf so
 * the common CAS + waiter load never pays a stack frame. */
static SEM_COLD_NOINLINE int64_t sem_post_slowpath(ppu_context* ctx, int32_t flags)
{
    uint32_t sem_id = LV2_ARG_U32(ctx, 0);
    int32_t  count  = LV2_ARG_S32(ctx, 1);

    if (SEM_UNLIKELY(!(flags & SEM_FLAG_INIT)))
        flags = sem_init_flags_once();
    if (SEM_UNLIKELY(flags & SEM_DIAG_POST_MASK))
        sem_diag_post(ctx, sem_id, count, flags);

    if (SEM_UNLIKELY(sem_id == 0 || sem_id > SYS_SEMAPHORE_MAX))
        return sem_bad_id_rc(ctx, sem_id, "post", flags);

    if (SEM_UNLIKELY(count <= 0))
        return (int64_t)(int32_t)CELL_EINVAL;

    sem_fast_slot* fs = &s_sem_fast[sem_id - 1];
    if (SEM_UNLIKELY(!SEM_LOAD_ACQ32(&fs->active)))
        return (int64_t)(int32_t)CELL_ESRCH;

    int32_t max_v = SEM_LOAD_RLX32(&fs->max_value);
    int32_t v = SEM_LOAD_RLX32(&fs->value);
    for (;;) {
        if (SEM_UNLIKELY(v > max_v - count))
            return sem_post_overflow(sem_id, v, count, max_v, flags);
        if (SEM_CAS_SC32(&fs->value, &v, v + count))
            break;
    }

    if (SEM_UNLIKELY(SEM_LOAD_SC32(&fs->waiters) > 0))
        return sem_post_wake(sem_id, count, fs);
    return CELL_OK;
}

int64_t sys_semaphore_post(ppu_context* ctx)
{
    const int32_t flags = SEM_LOAD_RLX32(&s_sem_flags.value);
    if (SEM_UNLIKELY((flags & (SEM_FLAG_INIT | SEM_DIAG_POST_MASK)) != SEM_FLAG_INIT)) {
        const int32_t sflags = (flags & SEM_FLAG_INIT) ? SEM_LOAD_ACQ32(&s_sem_flags.value) : flags;
        return sem_post_slowpath(ctx, sflags);
    }

    uint32_t sem_id = LV2_ARG_U32(ctx, 0);
    int32_t  count  = LV2_ARG_S32(ctx, 1);
    if (SEM_UNLIKELY(sem_id == 0 || sem_id > SYS_SEMAPHORE_MAX))
        return sem_bad_id_rc(ctx, sem_id, "post", flags);
    if (SEM_UNLIKELY(count <= 0))
        return (int64_t)(int32_t)CELL_EINVAL;

    sem_fast_slot* fs = &s_sem_fast[sem_id - 1];
    if (SEM_UNLIKELY(!SEM_LOAD_ACQ32(&fs->active)))
        return (int64_t)(int32_t)CELL_ESRCH;

    /* Lock-free Dekker-ordered post: CAS value with SEQ_CST, then check
     * sidecar waiter count with SEQ_CST. Mutex is only entered if waiters > 0. */
    int32_t max_v = SEM_LOAD_RLX32(&fs->max_value);
    int32_t v = SEM_LOAD_RLX32(&fs->value);
    for (;;) {
        if (SEM_UNLIKELY(v > max_v - count))
            return sem_post_overflow(sem_id, v, count, max_v, flags);
        if (SEM_CAS_SC32(&fs->value, &v, v + count))
            break;
    }

    if (SEM_UNLIKELY(SEM_LOAD_SC32(&fs->waiters) > 0))
        return sem_post_wake(sem_id, count, fs);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_semaphore_get_value
 *
 * r3 = sem_id
 * r4 = pointer to receive value (s32*)
 * -----------------------------------------------------------------------*/
int64_t sys_semaphore_get_value(ppu_context* ctx)
{
    uint32_t sem_id   = LV2_ARG_U32(ctx, 0);
    uint32_t out_addr = LV2_ARG_PTR(ctx, 1);

    if (SEM_UNLIKELY(sem_id == 0 || sem_id > SYS_SEMAPHORE_MAX))
        return (int64_t)(int32_t)CELL_ESRCH;

    sem_fast_slot* fs = &s_sem_fast[sem_id - 1];
    if (SEM_UNLIKELY(!SEM_LOAD_ACQ32(&fs->active)))
        return (int64_t)(int32_t)CELL_ESRCH;

    /* get_value only reports the atomic count; it does not publish data
     * protected by the semaphore, so a relaxed load is sufficient. */
    int32_t val = SEM_LOAD_RLX32(&fs->value);
    if (out_addr != 0)
        write_be32(out_addr, (uint32_t)val);

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Registration
 * -----------------------------------------------------------------------*/
void sys_semaphore_init(lv2_syscall_table* tbl)
{
    memset(g_sys_semaphores, 0, sizeof(g_sys_semaphores));
    memset(s_sem_fast,       0, sizeof(s_sem_fast));
    s_sem_alloc_hint = 0;

    lv2_syscall_register(tbl, SYS_SEMAPHORE_CREATE,    sys_semaphore_create);
    lv2_syscall_register(tbl, SYS_SEMAPHORE_DESTROY,   sys_semaphore_destroy);
    lv2_syscall_register(tbl, SYS_SEMAPHORE_WAIT,      sys_semaphore_wait);
    lv2_syscall_register(tbl, SYS_SEMAPHORE_TRYWAIT,   sys_semaphore_trywait);
    lv2_syscall_register(tbl, SYS_SEMAPHORE_POST,      sys_semaphore_post);
    lv2_syscall_register(tbl, SYS_SEMAPHORE_GET_VALUE, sys_semaphore_get_value);
}
