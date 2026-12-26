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
#  define SEM_ADD_SC32(p, v)      ((int32_t)InterlockedExchangeAdd((volatile LONG*)(p), (LONG)(v)) + (int32_t)(v))
#  define SEM_SUB_REL32(p, v)     ((int32_t)InterlockedExchangeAdd((volatile LONG*)(p), -(LONG)(v)) - (int32_t)(v))
#  define SEM_FADD_RLX32(p, v)    ((int32_t)InterlockedExchangeAdd((volatile LONG*)(p), (LONG)(v)))
#else
#  if defined(__x86_64__) || defined(__i386__)
#    define SEM_PAUSE() __builtin_ia32_pause()
#  elif defined(__aarch64__) || defined(__arm__)
#    define SEM_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#  else
#    define SEM_PAUSE() ((void)0)
#  endif
#  define SEM_ALIGN64 __attribute__((aligned(64)))
#  define SEM_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define SEM_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define SEM_BSWAP32(x)  __builtin_bswap32((uint32_t)(x))
#  define SEM_LOAD_RLX32(p)       __atomic_load_n((p), __ATOMIC_RELAXED)
#  define SEM_STORE_RLX32(p, v)   __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  define SEM_LOAD_ACQ32(p)       __atomic_load_n((p), __ATOMIC_ACQUIRE)
#  define SEM_STORE_REL32(p, v)   __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#  define SEM_LOAD_SC32(p)        __atomic_load_n((p), __ATOMIC_SEQ_CST)
#  define SEM_CAS_SC32(p, e, d)   __atomic_compare_exchange_n((p), (e), (d), 0, __ATOMIC_SEQ_CST, __ATOMIC_ACQUIRE)
#  define SEM_CAS_AR32(p, e, d)   __atomic_compare_exchange_n((p), (e), (d), 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)
#  define SEM_ADD_SC32(p, v)      __atomic_add_fetch((p), (v), __ATOMIC_SEQ_CST)
#  define SEM_SUB_REL32(p, v)     __atomic_sub_fetch((p), (v), __ATOMIC_RELEASE)
#  define SEM_FADD_RLX32(p, v)    __atomic_fetch_add((p), (v), __ATOMIC_RELAXED)
#endif

static inline int sem_env_cached(int* cache, const char* name)
{
    int v = SEM_LOAD_RLX32(cache);
    if (SEM_UNLIKELY(v < 0)) {
        v = getenv(name) ? 1 : 0;
        SEM_STORE_RLX32(cache, v);
    }
    return v;
}

static int s_sem_errdbg = -1, s_sem_waitdbg = -1, s_sem_tid = -1;
static int s_sem_chain = -1, s_sem_bc = -1, s_sem_trace = -1;
static int s_sem_verbose = -1;
static int s_sem_alloc_hint = 0;

/* TSan-clean cached mirror of ps3_log_verbose() (avoids modifying ps3_log.h). */
static inline int sem_log_verbose(void)
{
    int v = SEM_LOAD_RLX32(&s_sem_verbose);
    if (SEM_UNLIKELY(v < 0)) {
        const char* e = getenv("PS3_VERBOSE");
        if (e) v = (e[0] && e[0] != '0') ? 1 : 0;
        else   v = !PS3_ISATTY_STDERR();
        SEM_STORE_RLX32(&s_sem_verbose, v);
    }
    return v;
}

/* 64-byte-aligned waiter counts for lock-free fast-path semaphores:
 * zero Zen 2 false sharing and zero mutex/futex traffic when uncontended. */
typedef struct sem_fast_slot {
    int32_t waiters;
    uint8_t pad[60];
} sem_fast_slot;
static SEM_ALIGN64 sem_fast_slot s_sem_fast[SYS_SEMAPHORE_MAX];

/* ---------------------------------------------------------------------------
 * Globals
 * -----------------------------------------------------------------------*/
sys_semaphore_info g_sys_semaphores[SYS_SEMAPHORE_MAX];

#ifdef _WIN32
static CRITICAL_SECTION s_sem_table_lock;
static int              s_sem_table_lock_init = 0;
#else
static pthread_mutex_t  s_sem_table_lock = PTHREAD_MUTEX_INITIALIZER;
#endif

static void sem_table_lock(void)
{
#ifdef _WIN32
    if (!s_sem_table_lock_init) {
        InitializeCriticalSection(&s_sem_table_lock);
        s_sem_table_lock_init = 1;
    }
    EnterCriticalSection(&s_sem_table_lock);
#else
    pthread_mutex_lock(&s_sem_table_lock);
#endif
}

static void sem_table_unlock(void)
{
#ifdef _WIN32
    LeaveCriticalSection(&s_sem_table_lock);
#else
    pthread_mutex_unlock(&s_sem_table_lock);
#endif
}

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
            sys_semaphore_info* qs = &g_sys_semaphores[sem - 1];
            fprintf(stderr, "[HANGCENSUS]   sem=%u runtime: active=%d value=%d max=%d\n",
                    sem, qs->active, qs->value, qs->max_value);
#ifdef _WIN32
            /* POKESEM experiment: if the guest queue holds more items than the
             * semaphore has been posted for, the wakeup was lost -- post the
             * deficit and see whether the consumer drains it and the load proceeds. */
            if (poke && qs->active && (int)cnt > qs->value) {
                int deficit = (int)cnt - qs->value;
                EnterCriticalSection(&qs->value_lock);
                qs->value += deficit;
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
          if (id >= 1 && id <= SYS_SEMAPHORE_MAX && g_sys_semaphores[id-1].active) {
            sys_semaphore_info* ps = &g_sys_semaphores[id-1];
            EnterCriticalSection(&ps->value_lock); ps->value += 1; LeaveCriticalSection(&ps->value_lock);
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
        if (sem >= 1 && sem <= SYS_SEMAPHORE_MAX && g_sys_semaphores[sem-1].active) {
            sys_semaphore_info* ps = &g_sys_semaphores[sem-1];
            if ((int)cnt > ps->value) {
                int d = (int)cnt - ps->value;
                EnterCriticalSection(&ps->value_lock); ps->value += d; LeaveCriticalSection(&ps->value_lock);
                ReleaseSemaphore(ps->sem_handle, d, NULL);
            }
        }
    }
    /* nudge the completion sem (id 7) so tid0 re-evaluates the load predicate */
    if (g_sys_semaphores[7-1].active) {
        sys_semaphore_info* ps = &g_sys_semaphores[7-1];
        if (ps->value < 2) {
            EnterCriticalSection(&ps->value_lock); ps->value += 1; LeaveCriticalSection(&ps->value_lock);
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
/* Diagnostic for an operation on a semaphore id that was never created. The id
 * itself says nothing; what matters is where the guest READ it from, so dump the
 * caller and every register that looks like a guest pointer. Deduped by (id, lr)
 * because such a caller is invariably spinning. */
static void sem_report_bad_id(ppu_context* ctx, uint32_t sem_id, const char* op)
{
    static int on = -1;
    if (on < 0) on = getenv("SEM_BADID") ? 1 : 0;
    if (!on) return;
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

int64_t sys_semaphore_create(ppu_context* ctx)
{
    uint32_t id_out_addr  = LV2_ARG_PTR(ctx, 0);
    uint32_t attr_addr    = LV2_ARG_PTR(ctx, 1);
    int32_t  initial      = LV2_ARG_S32(ctx, 2);
    int32_t  max_val      = LV2_ARG_S32(ctx, 3);

    if (max_val <= 0 || initial < 0 || initial > max_val)
        return (int64_t)(int32_t)CELL_EINVAL;

    sem_table_lock();

    int slot = -1;
    int start = s_sem_alloc_hint;
    for (int n = 0; n < SYS_SEMAPHORE_MAX; n++) {
        int i = (start + n) & (SYS_SEMAPHORE_MAX - 1);
        if (!g_sys_semaphores[i].active) { slot = i; break; }
    }
    if (slot < 0) {
        sem_table_unlock();
        return (int64_t)(int32_t)CELL_EAGAIN;
    }
    s_sem_alloc_hint = (slot + 1) & (SYS_SEMAPHORE_MAX - 1);

    sys_semaphore_info* s = &g_sys_semaphores[slot];
    memset(s, 0, sizeof(*s));
    SEM_STORE_REL32(&s_sem_fast[slot].waiters, 0);
    SEM_STORE_REL32(&s->value, initial);
    s->max_value = max_val;

    if (attr_addr != 0) {
        const uint8_t* attr_raw = (const uint8_t*)vm_to_host(attr_addr);
        uint32_t proto_be;
        memcpy(&proto_be, attr_raw, 4);
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
        proto_be = SEM_BSWAP32(proto_be);
#endif
        s->protocol = proto_be;
        /* name at offset 8 */
        memcpy(s->name, attr_raw + 8, 8);
    }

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
    SEM_STORE_REL32(&s->active, 1);

    uint32_t sem_id = (uint32_t)(slot + 1);
    if (id_out_addr != 0) {
        write_be32(id_out_addr, sem_id);
    }

    /* Identify every semaphore at birth: name + creator's guest LR. The
     * LBP movie stall was a 2369-waits/0-posts semaphore whose OWNER took
     * grep archaeology to guess -- the name would have said it instantly. */
    { static int _n = 0;
      if ((_n < 48 && _n++ < 48))
          fprintf(stderr, "[sem] create id=%u name='%.8s' init=%d max=%d id_out=0x%08X lr=0x%08X\n",
                  sem_id, s->name, initial, max_val, id_out_addr, (uint32_t)ctx->lr); }

    sem_table_unlock();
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

    sys_semaphore_info* s = &g_sys_semaphores[sem_id - 1];
    if (!s->active) {
        sem_table_unlock();
        return (int64_t)(int32_t)CELL_ESRCH;
    }

    SEM_STORE_REL32(&s->active, 0);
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
static int64_t sys_semaphore_wait_impl(ppu_context* ctx);
int64_t sys_semaphore_wait(ppu_context* ctx)
{
    int64_t r = sys_semaphore_wait_impl(ctx);
    if (SEM_UNLIKELY(sem_env_cached(&s_sem_errdbg, "SEM_ERRDBG") && r)) {
        static int n = 0;
        if (SEM_LOAD_RLX32(&n) < 12 && SEM_FADD_RLX32(&n, 1) < 12)
            fprintf(stderr, "[sem] wait(sem=%u) -> %lld%c",
                    (unsigned)ctx->gpr[3], (long long)r, 10);
    }
    return r;
}
static int64_t sys_semaphore_wait_impl(ppu_context* ctx)
{
    if (SEM_UNLIKELY(sem_env_cached(&s_sem_waitdbg, "SEM_WAITDBG"))) {
        static int _n = 0;
        if (SEM_LOAD_RLX32(&_n) < 20 && SEM_FADD_RLX32(&_n, 1) < 20)
            fprintf(stderr, "[sem] wait(id=%u) tid=%llu%c", (unsigned)ctx->gpr[3],
                    (unsigned long long)ctx->thread_id, 10);
    }
    uint32_t sem_id     = LV2_ARG_U32(ctx, 0);
    uint64_t timeout_us = LV2_ARG_U64(ctx, 1);
    { extern void ps3_spu_job_complete_pending(void); ps3_spu_job_complete_pending(); }
    if (SEM_UNLIKELY(sem_env_cached(&s_sem_tid, "SEMTID"))) {
        static int _n = 0;
        if (SEM_LOAD_RLX32(&_n) < 60000 && SEM_FADD_RLX32(&_n, 1) < 60000)
            fprintf(stderr, "[WAIT tid=%llu] semaphore_wait(sem=%u timeout=%llu cia=0x%08X lr=0x%08X)\n",
                    (unsigned long long)ctx->thread_id, sem_id, (unsigned long long)timeout_us,
                    (unsigned)ctx->cia, (unsigned)ctx->lr);
    } else if (SEM_UNLIKELY(sem_log_verbose())) {
        fprintf(stderr, "[WAIT] semaphore_wait(sem=%u timeout=%llu)\n", sem_id, (unsigned long long)timeout_us);
    }
    if (SEM_UNLIKELY(sem_env_cached(&s_sem_bc, "PS3_BREADCRUMB"))) {
        static int w = 0;
        if ((SEM_FADD_RLX32(&w, 1) + 1) % 500 == 0) {
            extern void lbp_breadcrumb_dump(const char*);
            lbp_breadcrumb_dump("semwait");
        }
    }
    if (SEM_UNLIKELY(sem_id == 7 && ctx->thread_id == 0 && sem_env_cached(&s_sem_chain, "SEMCHAIN"))) {
        static int _c = 0;
        if (SEM_LOAD_RLX32(&_c) < 2 && SEM_FADD_RLX32(&_c, 1) < 2) {
            extern void ppu_log_host_chain(const char*);
            ppu_log_host_chain("sem7-wait-tid0");
        }
    }
    if (SEM_UNLIKELY(sem_id == 0 || sem_id > SYS_SEMAPHORE_MAX)) {
        sem_report_bad_id(ctx, sem_id, "wait");
        return (int64_t)(int32_t)CELL_ESRCH;
    }

    sys_semaphore_info* s = &g_sys_semaphores[sem_id - 1];
    if (SEM_UNLIKELY(!SEM_LOAD_ACQ32(&s->active)))
        return (int64_t)(int32_t)CELL_ESRCH;

    /* Lock-free fast path: acquire a token directly without touching mtx/cv. */
    {
        int32_t v = SEM_LOAD_ACQ32(&s->value);
        while (v > 0) {
            if (SEM_CAS_AR32(&s->value, &v, v - 1))
                return CELL_OK;
        }
        /* Brief read-only pause spin catches active cross-core producers without
         * paying a futex_wait/futex_wake roundtrip (~1.2 us on Zen 2). */
        for (int sp = 0; sp < 32; sp++) {
            SEM_PAUSE();
            v = SEM_LOAD_RLX32(&s->value);
            if (v > 0 && SEM_CAS_AR32(&s->value, &v, v - 1))
                return CELL_OK;
        }
    }

    sem_fast_slot* fs = &s_sem_fast[sem_id - 1];
#ifdef _WIN32
    int64_t deadline = (timeout_us > 0) ? lv2_usec_deadline(timeout_us) : 0;
    for (;;) {
        EnterCriticalSection(&s->value_lock);
        SEM_ADD_SC32(&fs->waiters, 1);
        int32_t v = SEM_LOAD_SC32(&s->value);
        while (v > 0) {
            if (SEM_CAS_AR32(&s->value, &v, v - 1)) {
                SEM_SUB_REL32(&fs->waiters, 1);
                LeaveCriticalSection(&s->value_lock);
                return CELL_OK;
            }
        }
        if (timeout_us > 0 && lv2_deadline_passed(deadline)) {
            SEM_SUB_REL32(&fs->waiters, 1);
            LeaveCriticalSection(&s->value_lock);
            return (int64_t)(int32_t)CELL_ETIMEDOUT;
        }
        s->waiters++;
        LeaveCriticalSection(&s->value_lock);

        DWORD ms = (timeout_us == 0) ? INFINITE : 1;
        WaitForSingleObject(s->sem_handle, ms);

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
            int32_t v = SEM_LOAD_SC32(&s->value);
            if (v > 0) {
                if (SEM_CAS_AR32(&s->value, &v, v - 1))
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
            int32_t v = SEM_LOAD_SC32(&s->value);
            if (v > 0) {
                if (SEM_CAS_AR32(&s->value, &v, v - 1))
                    break;
                continue;
            }
            int rc = pthread_cond_timedwait(&s->cv, &s->mtx, &ts);
            if (rc == ETIMEDOUT) {
                s->waiters--;
                SEM_SUB_REL32(&fs->waiters, 1);
                pthread_mutex_unlock(&s->mtx);
                return (int64_t)(int32_t)CELL_ETIMEDOUT;
            }
        }
    }

    s->waiters--;
    SEM_SUB_REL32(&fs->waiters, 1);
    pthread_mutex_unlock(&s->mtx);
#endif

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_semaphore_trywait
 *
 * r3 = sem_id
 * -----------------------------------------------------------------------*/
int64_t sys_semaphore_trywait(ppu_context* ctx)
{
    uint32_t sem_id = LV2_ARG_U32(ctx, 0);
    { extern void ps3_spu_job_complete_pending(void); ps3_spu_job_complete_pending(); }

    if (SEM_UNLIKELY(sem_id == 0 || sem_id > SYS_SEMAPHORE_MAX)) {
        sem_report_bad_id(ctx, sem_id, "trywait");
        return (int64_t)(int32_t)CELL_ESRCH;
    }

    sys_semaphore_info* s = &g_sys_semaphores[sem_id - 1];
    if (SEM_UNLIKELY(!SEM_LOAD_ACQ32(&s->active))) {
        static int _n = 0;
        if (SEM_LOAD_RLX32(&_n) < 6 && SEM_FADD_RLX32(&_n, 1) < 6)
            fprintf(stderr, "[sem] post(id=%u) -> ESRCH: slot inactive"
                            " (value=%d max=%d)%c",
                    sem_id, SEM_LOAD_RLX32(&s->value), s->max_value, 10);
        return (int64_t)(int32_t)CELL_ESRCH;
    }

    /* Fully lock-free trywait: single CAS when token available, zero lock on empty. */
    int32_t v = SEM_LOAD_ACQ32(&s->value);
    while (v > 0) {
        if (SEM_CAS_AR32(&s->value, &v, v - 1))
            return CELL_OK;
    }
    return (int64_t)(int32_t)CELL_EBUSY;
}

/* ---------------------------------------------------------------------------
 * sys_semaphore_post
 *
 * r3 = sem_id
 * r4 = count (number to post)
 * -----------------------------------------------------------------------*/
int64_t sys_semaphore_post(ppu_context* ctx)
{
    uint32_t sem_id = LV2_ARG_U32(ctx, 0);
    int32_t  count  = LV2_ARG_S32(ctx, 1);

    {
        static int _n = 0;
        int cur = SEM_LOAD_RLX32(&_n);
        if (SEM_UNLIKELY(cur < 60000)) {
            int tid_on = sem_env_cached(&s_sem_tid, "SEMTID");
            if (SEM_UNLIKELY(tid_on || cur < 40)) {
                int idx = SEM_FADD_RLX32(&_n, 1);
                if (tid_on && idx < 60000)
                    fprintf(stderr, "[WAKE tid=%llu] semaphore_post(sem=%u count=%d)\n",
                            (unsigned long long)ctx->thread_id, sem_id, count);
                else if (!tid_on && idx < 40)
                    fprintf(stderr, "[WAKE] semaphore_post(sem=%u count=%d)\n", sem_id, count);
            }
        }
    }
    if (SEM_UNLIKELY(sem_id == 3 && sem_env_cached(&s_sem_chain, "SEMCHAIN"))) {
        static int _c = 0;
        if (SEM_LOAD_RLX32(&_c) < 3 && SEM_FADD_RLX32(&_c, 1) < 3) {
            extern void ppu_log_host_chain(const char*);
            fprintf(stderr, "[SEMCHAIN] sem=3 post by tid=%llu\n", (unsigned long long)ctx->thread_id);
            ppu_log_host_chain("sem3-post");
        }
    }

    if (SEM_UNLIKELY(sem_id == 0 || sem_id > SYS_SEMAPHORE_MAX)) {
        sem_report_bad_id(ctx, sem_id, "post");
        return (int64_t)(int32_t)CELL_ESRCH;
    }

    if (SEM_UNLIKELY(count <= 0))
        return (int64_t)(int32_t)CELL_EINVAL;

    sys_semaphore_info* s = &g_sys_semaphores[sem_id - 1];
    if (SEM_UNLIKELY(!SEM_LOAD_ACQ32(&s->active)))
        return (int64_t)(int32_t)CELL_ESRCH;

    /* Lock-free Dekker-ordered post: CAS value with SEQ_CST, then check
     * sidecar waiter count with SEQ_CST. Mutex is only entered if waiters > 0. */
    int32_t max_v = s->max_value;
    int32_t v = SEM_LOAD_ACQ32(&s->value);
    for (;;) {
        if (SEM_UNLIKELY(v > max_v - count)) {
            if (SEM_UNLIKELY(sem_env_cached(&s_sem_trace, "PS3_SEMTRACE"))) {
                static int _n = 0;
                if (SEM_LOAD_RLX32(&_n) < 6 && SEM_FADD_RLX32(&_n, 1) < 6)
                    fprintf(stderr, "[SEMTRACE] post OVERFLOW id=%u value=%d+%d > max=%d\n",
                            sem_id, v, count, max_v);
            }
            return (int64_t)(int32_t)CELL_EBUSY;
        }
        if (SEM_CAS_SC32(&s->value, &v, v + count))
            break;
    }

    int32_t w = SEM_LOAD_SC32(&s_sem_fast[sem_id - 1].waiters);
    if (SEM_UNLIKELY(w > 0)) {
#ifdef _WIN32
        EnterCriticalSection(&s->value_lock);
        int wake = (count < s->waiters) ? count : s->waiters;
        LeaveCriticalSection(&s->value_lock);
        if (wake > 0)
            ReleaseSemaphore(s->sem_handle, wake, NULL);
#else
        pthread_mutex_lock(&s->mtx);
        int wake = (count < s->waiters) ? count : s->waiters;
        for (int i = 0; i < wake; i++) pthread_cond_signal(&s->cv);
        pthread_mutex_unlock(&s->mtx);
#endif
    }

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

    sys_semaphore_info* s = &g_sys_semaphores[sem_id - 1];
    if (SEM_UNLIKELY(!SEM_LOAD_ACQ32(&s->active)))
        return (int64_t)(int32_t)CELL_ESRCH;

    int32_t val = SEM_LOAD_ACQ32(&s->value);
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

#ifdef _WIN32
    if (!s_sem_table_lock_init) {
        InitializeCriticalSection(&s_sem_table_lock);
        s_sem_table_lock_init = 1;
    }
#endif

    lv2_syscall_register(tbl, SYS_SEMAPHORE_CREATE,    sys_semaphore_create);
    lv2_syscall_register(tbl, SYS_SEMAPHORE_DESTROY,   sys_semaphore_destroy);
    lv2_syscall_register(tbl, SYS_SEMAPHORE_WAIT,      sys_semaphore_wait);
    lv2_syscall_register(tbl, SYS_SEMAPHORE_TRYWAIT,   sys_semaphore_trywait);
    lv2_syscall_register(tbl, SYS_SEMAPHORE_POST,      sys_semaphore_post);
    lv2_syscall_register(tbl, SYS_SEMAPHORE_GET_VALUE, sys_semaphore_get_value);
}
