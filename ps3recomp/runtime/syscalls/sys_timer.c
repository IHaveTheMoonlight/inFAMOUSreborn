/*
 * ps3recomp - Timer and time syscalls (implementation)
 */

#include "sys_timer.h"
#include "sys_event.h"
#include "ps3emu/blood_hybrid.h"
#include "../memory/vm.h"
#include <stdlib.h>   /* getenv -- an implicit decl returns int, truncating the pointer */
#include <string.h>
#ifdef _WIN32
#include <intrin.h>
#endif

/* ---------------------------------------------------------------------------
 * Globals
 * -----------------------------------------------------------------------*/
sys_timer_info g_sys_timers[SYS_TIMER_MAX];

#ifdef _WIN32
static LARGE_INTEGER s_qpc_freq;
static int           s_qpc_init = 0;
static uint64_t      s_tsc_per_us = 0;

static void ensure_qpc_init(void)
{
    if (__builtin_expect(!__atomic_load_n(&s_qpc_init, __ATOMIC_ACQUIRE), 0)) {
        QueryPerformanceFrequency(&s_qpc_freq);
        __atomic_store_n(&s_qpc_init, 1, __ATOMIC_RELEASE);
    }
}

static uint64_t ensure_tsc_per_us(void)
{
    uint64_t tpu = __atomic_load_n(&s_tsc_per_us, __ATOMIC_ACQUIRE);
    if (__builtin_expect(tpu != 0, 1)) return tpu;
    ensure_qpc_init();
    LARGE_INTEGER q0, q1;
    QueryPerformanceCounter(&q0);
    unsigned long long c0 = __rdtsc();
    Sleep(2);
    unsigned long long c1 = __rdtsc();
    QueryPerformanceCounter(&q1);
    double us = (double)(q1.QuadPart - q0.QuadPart) * 1e6 / (double)s_qpc_freq.QuadPart;
    tpu = (us > 100.0 && c1 > c0) ? (uint64_t)((double)(c1 - c0) / us + 0.5) : 3000ULL;
    if (tpu < 500ULL) tpu = 3000ULL;
    __atomic_store_n(&s_tsc_per_us, tpu, __ATOMIC_RELEASE);
    return tpu;
}

int64_t lv2_usec_deadline(uint64_t usec)
{
    LARGE_INTEGER now;
    ensure_qpc_init();
    QueryPerformanceCounter(&now);
    return now.QuadPart +
        (int64_t)((usec * (uint64_t)s_qpc_freq.QuadPart) / 1000000ULL);
}

int lv2_deadline_passed(int64_t deadline)
{
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return now.QuadPart >= deadline;
}
#endif

/* ---------------------------------------------------------------------------
 * PPU timebase (mftb/mftbu) -- THE guest clock.
 *
 * One global monotonic counter scaled to the PS3 timebase (79.8 MHz),
 * anchored at first use. The old lifter emission was a per-call-site
 * static that advanced 16667 ticks PER READ -- not a clock at all: every
 * guest timing loop (media pacers, throttles, profilers) computed garbage
 * from it, and each call site had a PRIVATE counter that only moved when
 * polled. Overflow-safe split multiply (rem < qpf, so
 * rem * 79.8e6 < ~8e14 << 2^63).
 * -----------------------------------------------------------------------*/
/* microseconds -> PS3 timebase ticks (79.8 MHz = 798/10 ticks per usec),
 * routed through Pure-Blood LV2 syscalls (Module #15) when available. */
static inline uint64_t us_to_ticks(uint64_t usec)
{
    uint64_t ticks = 0u;
    if (blood_hybrid_lv2_us_to_ticks(usec, &ticks))
        return ticks;
    return (usec * 798ULL) / 10ULL;
}

uint64_t ppu_timebase_now(void)
{
#ifdef _WIN32
    static LONGLONG t0 = 0;
    ensure_qpc_init();
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    if (!t0) t0 = now.QuadPart;   /* benign race: same anchor either way */
    uint64_t d = (uint64_t)(now.QuadPart - t0);
    uint64_t q = (uint64_t)s_qpc_freq.QuadPart;
    if (__builtin_expect(q == 10000000ULL, 1)) {
        uint64_t usec = d / 10ULL;
        uint64_t rem = d % 10ULL;
        uint64_t t = us_to_ticks(usec);
        uint64_t r = ((usec % 10ULL) * 798ULL) % 10ULL;
        return t + (r * 10ULL + rem * 798ULL) / 100ULL;
    }
    return (d / q) * PS3_TIMEBASE_FREQ + (d % q) * PS3_TIMEBASE_FREQ / q;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    uint64_t sec = (uint64_t)ts.tv_sec;
    uint64_t nsec = (uint64_t)ts.tv_nsec;
    uint64_t usec = sec * 1000000ULL + nsec / 1000ULL;
    uint64_t rem_ns = nsec % 1000ULL;
    uint64_t t = us_to_ticks(usec);
    uint64_t r = ((usec % 10ULL) * 798ULL) % 10ULL;
    return t + (r * 1000ULL + rem_ns * 798ULL) / 10000ULL;
#endif
}

static void write_be32(uint32_t addr, uint32_t val)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
#if defined(__GNUC__) || defined(__clang__)
    val = __builtin_bswap32(val);
#else
    val = ((val >> 24) & 0xFF) | ((val >> 8) & 0xFF00) |
          ((val <<  8) & 0xFF0000) | ((val << 24) & 0xFF000000u);
#endif
#endif
    memcpy(vm_to_host(addr), &val, sizeof(val));
}

static void write_be64(uint32_t addr, uint64_t val)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
#if defined(__GNUC__) || defined(__clang__)
    val = __builtin_bswap64(val);
#else
    val = ((val >> 56) & 0xFFULL) |
          ((val >> 40) & 0xFF00ULL) |
          ((val >> 24) & 0xFF0000ULL) |
          ((val >>  8) & 0xFF000000ULL) |
          ((val <<  8) & 0xFF00000000ULL) |
          ((val << 24) & 0xFF0000000000ULL) |
          ((val << 40) & 0xFF000000000000ULL) |
          ((val << 56) & 0xFF00000000000000ULL);
#endif
#endif
    memcpy(vm_to_host(addr), &val, sizeof(val));
}

/* ---------------------------------------------------------------------------
 * sys_timer_usleep
 *
 * r3 = microseconds
 *
 * All diagnostic/tuning env vars are folded into a single once-initialized
 * bitmask (s_usleep_flags) so the steady-state hot path checks one word instead
 * of seven independent static-init guards and tables.
 * -----------------------------------------------------------------------*/
enum {
    USLEEP_FLAG_INIT       = 1u << 0,
    USLEEP_FLAG_U1_FAST    = 1u << 1,
    USLEEP_FLAG_LOG60      = 1u << 2,
    USLEEP_FLAG_POLLTOP    = 1u << 3,
    USLEEP_FLAG_WAIT_OBJ   = 1u << 4,
    USLEEP_FLAG_POLLSITE   = 1u << 5,
    USLEEP_FLAG_SPURS_KICK = 1u << 6,
    USLEEP_FLAG_CAP        = 1u << 7,
    USLEEP_FLAG_SHORT_SPIN = 1u << 8
};

#define USLEEP_DIAG_MASK (USLEEP_FLAG_LOG60 | USLEEP_FLAG_POLLTOP | \
                          USLEEP_FLAG_WAIT_OBJ | USLEEP_FLAG_POLLSITE | \
                          USLEEP_FLAG_SPURS_KICK | USLEEP_FLAG_CAP)

enum { USLEEP_CAP_MAX = 8 };

static uint32_t s_usleep_flags = 0;
static long     s_usleep_pt = 0;
static long     s_usleep_wo = 0;
static int      s_usleep_ps_left = 0;
static int      s_usleep_kus = -1;
static int      s_usleep_cap_n = 0;
static uint32_t s_usleep_cap_lr[USLEEP_CAP_MAX];
static uint32_t s_usleep_cap_us[USLEEP_CAP_MAX];

static void usleep_init_flags_impl(void)
{
    uint32_t f = USLEEP_FLAG_INIT | USLEEP_FLAG_LOG60;

    const char* e_pt = getenv("PS3_POLLTOP");
    long pt = e_pt ? (long)strtoul(e_pt, 0, 10) : 0;
    if (pt > 0) { s_usleep_pt = pt; f |= USLEEP_FLAG_POLLTOP; }

    const char* e_wo = getenv("PS3_WAIT_OBJ");
    long wo = e_wo ? (long)strtoul(e_wo, 0, 16) : 0;
    if (wo) { s_usleep_wo = wo; f |= USLEEP_FLAG_WAIT_OBJ; }

    if (getenv("POLLSITE")) { s_usleep_ps_left = 12; f |= USLEEP_FLAG_POLLSITE; }

    extern int ps3_spurs_kick_us(void);
    int kus = ps3_spurs_kick_us();
    s_usleep_kus = kus;
    if (kus >= 0) f |= USLEEP_FLAG_SPURS_KICK;

    const char* e_cap = getenv("PS3_USLEEP_CAP");
    int cap_n = 0;
    while (e_cap && *e_cap && cap_n < USLEEP_CAP_MAX) {
        char* end;
        unsigned long lr = strtoul(e_cap, &end, 16);
        if (*end != ':') break;
        unsigned long us = strtoul(end + 1, &end, 10);
        if (lr && us) { s_usleep_cap_lr[cap_n] = (uint32_t)lr; s_usleep_cap_us[cap_n] = (uint32_t)us; cap_n++; }
        e_cap = (*end == ',') ? end + 1 : end;
    }
    s_usleep_cap_n = cap_n;
    if (cap_n > 0) {
        f |= USLEEP_FLAG_CAP;
        fprintf(stderr, "[timer] v183 PS3_USLEEP_CAP: %d poll site(s), first lr 0x%08X -> %u us\n",
                cap_n, s_usleep_cap_lr[0], s_usleep_cap_us[0]);
    }

    const int has_diag = (f & (USLEEP_FLAG_POLLTOP | USLEEP_FLAG_WAIT_OBJ |
                               USLEEP_FLAG_POLLSITE | USLEEP_FLAG_CAP)) != 0;
    const char* e_u1 = getenv("PS3_USLEEP1_FAST");
    if ((!e_u1 || *e_u1 != '0') && !has_diag && kus < 0)
        f |= USLEEP_FLAG_U1_FAST;
    fprintf(stderr, "[timer] usleep(1..10) fast poll yield: %s (PS3_USLEEP1_FAST)\n",
            (f & USLEEP_FLAG_U1_FAST) ? "ON (4x PAUSE)" : "off (RDTSC/OS wait)");

#ifdef _WIN32
    const char* e_ss = getenv("PS3_SHORT_SLEEP_SPIN");
    if (!e_ss || *e_ss != '0') f |= USLEEP_FLAG_SHORT_SPIN;
    fprintf(stderr, "[timer] <=50us sleeps use %s (PS3_SHORT_SLEEP_SPIN)\n",
            (f & USLEEP_FLAG_SHORT_SPIN) ? "RDTSC+PAUSE" : "QPC+SwitchToThread (v53)");
#endif

    __atomic_store_n(&s_usleep_flags, f, __ATOMIC_RELEASE);
}

#ifdef _WIN32
static INIT_ONCE s_usleep_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK usleep_init_once_cb(PINIT_ONCE once, PVOID param, PVOID* ctx)
{
    (void)once; (void)param; (void)ctx;
    usleep_init_flags_impl();
    return TRUE;
}
static inline uint32_t usleep_get_flags(void)
{
    uint32_t f = __atomic_load_n(&s_usleep_flags, __ATOMIC_ACQUIRE);
    if (__builtin_expect(!(f & USLEEP_FLAG_INIT), 0)) {
        InitOnceExecuteOnce(&s_usleep_once, usleep_init_once_cb, NULL, NULL);
        f = __atomic_load_n(&s_usleep_flags, __ATOMIC_ACQUIRE);
    }
    return f;
}
#else
static pthread_once_t s_usleep_once = PTHREAD_ONCE_INIT;
static inline uint32_t usleep_get_flags(void)
{
    uint32_t f = __atomic_load_n(&s_usleep_flags, __ATOMIC_ACQUIRE);
    if (__builtin_expect(!(f & USLEEP_FLAG_INIT), 0)) {
        pthread_once(&s_usleep_once, usleep_init_flags_impl);
        f = __atomic_load_n(&s_usleep_flags, __ATOMIC_ACQUIRE);
    }
    return f;
}
#endif

static inline void usleep_pause_yield(void)
{
#ifdef _WIN32
    YieldProcessor(); YieldProcessor(); YieldProcessor(); YieldProcessor();
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause; pause; pause; pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield; yield; yield; yield" ::: "memory");
#else
    sched_yield();
#endif
}

int64_t sys_timer_usleep(ppu_context* ctx)
{
    uint64_t usec = LV2_ARG_U64(ctx, 0);
    const uint32_t flags = usleep_get_flags();

    /* Ultra-fast cooperative poll yield for usleep(1..10) (e.g. CTaskMgr job wait at lr 0x002D0054).
     * Issue 4 SMT-friendly PAUSE instructions (~100 ns) and return immediately so completed SPU jobs
     * are noticed up to 10x sooner. PS3_USLEEP1_FAST=0 restores the OS/RDTSC wait. */
    if (__builtin_expect(usec <= 10u && (flags & USLEEP_FLAG_U1_FAST), 0)) {
        if (usec != 0) usleep_pause_yield();
        return CELL_OK;
    }

    int capped = 0;
    if (__builtin_expect((flags & USLEEP_DIAG_MASK) != 0, 0)) {
        if (flags & USLEEP_FLAG_LOG60) {
            extern unsigned long long ps3_qpc_us(void);
            static int n = 0;
            int idx = __atomic_fetch_add(&n, 1, __ATOMIC_RELAXED);
            if (idx < 60) {
                fprintf(stderr, "[WAIT] t=%lluus timer_usleep(%llu us) lr=0x%08llX cia=0x%08llX\n",
                        ps3_qpc_us(), (unsigned long long)usec,
                        (unsigned long long)ctx->lr, (unsigned long long)ctx->cia);
            } else {
                __atomic_fetch_and(&s_usleep_flags, ~(uint32_t)USLEEP_FLAG_LOG60, __ATOMIC_RELAXED);
            }
        }

        /* PS3_POLLTOP=<seconds>: name the usleep poll sites. */
        if (flags & USLEEP_FLAG_POLLTOP) {
            enum { PT_MAX = 128 };
            static uint32_t pt_lr[PT_MAX]; static uint32_t pt_n[PT_MAX];
            static uint64_t pt_us[PT_MAX]; static int pt_used = 0;
            static uint32_t pt_tid[PT_MAX];
            static unsigned long long pt_win = 0;
            uint32_t lr = (uint32_t)ctx->lr;
            int i = 0;
            for (; i < pt_used; i++) if (pt_lr[i] == lr) break;
            if (i == pt_used && pt_used < PT_MAX) {
                pt_lr[pt_used] = lr;
                pt_tid[pt_used] = (uint32_t)ctx->thread_id;
                pt_used++;
            }
            if (i < PT_MAX) { pt_n[i]++; pt_us[i] += usec; }
            { extern unsigned long long ps3_qpc_us(void);
              unsigned long long now = ps3_qpc_us();
              if (!pt_win) pt_win = now;
              else if (now - pt_win >= (unsigned long long)s_usleep_pt * 1000000ull) {
                fprintf(stderr, "--- usleep poll sites (last %lds) ---\n", s_usleep_pt);
                for (int k = 0; k < 8; k++) {
                  int best = -1;
                  for (int j = 0; j < pt_used; j++)
                    if (pt_n[j] && (best < 0 || pt_n[j] > pt_n[best])) best = j;
                  if (best < 0) break;
                  fprintf(stderr, "  %8u calls  %6llums slept  tid=%-3u lr=0x%08X\n",
                          pt_n[best], (unsigned long long)(pt_us[best] / 1000),
                          pt_tid[best], pt_lr[best]);
                  pt_n[best] = 0;
                }
                fflush(stderr);
                for (int j = 0; j < pt_used; j++) { pt_n[j] = 0; pt_us[j] = 0; }
                pt_win = now;
              } }
        }

        /* PS3_WAIT_OBJ=<lr-hex>: dump registers and pointed-at object at poll site. */
        if ((flags & USLEEP_FLAG_WAIT_OBJ) && (uint32_t)ctx->lr == (uint32_t)s_usleep_wo) {
            static int _n = 0;
            if ((_n < 8 && _n++ < 8)) {
              fprintf(stderr, "[wait-obj] lr=0x%08X sleep=%lluus", (uint32_t)ctx->lr,
                      (unsigned long long)usec);
              static const int regs[] = { 28, 29, 30, 31, 3 };
              for (unsigned ri = 0; ri < sizeof regs / sizeof regs[0]; ri++) {
                const int r = regs[ri];
                const uint32_t o = (uint32_t)ctx->gpr[r];
                fprintf(stderr, "  r%d=0x%08X", r, o);
                if (vm_base && o >= 0x10000u) {
                  fprintf(stderr, "[");
                  for (int w = 0; w < 4; w++) {
                    const uint8_t* q = vm_base + o + (unsigned)w * 4u;
                    uint32_t v = ((uint32_t)q[0] << 24) | ((uint32_t)q[1] << 16) |
                                 ((uint32_t)q[2] << 8)  | (uint32_t)q[3];
                    fprintf(stderr, "%s%08X", w ? " " : "", v);
                  }
                  fprintf(stderr, "]");
                }
              }
              fprintf(stderr, "\n"); fflush(stderr);
            }
        }

        /* POLLSITE: resolve the host chain of the 1ms poller (LBP bringup). */
        if ((flags & USLEEP_FLAG_POLLSITE) && usec == 1000) {
            if (s_usleep_ps_left > 0) {
                s_usleep_ps_left--;
                extern void ppu_log_host_chain(const char*);
                ppu_log_host_chain("usleep1ms");
                if (s_usleep_ps_left <= 0)
                    __atomic_fetch_and(&s_usleep_flags, ~(uint32_t)USLEEP_FLAG_POLLSITE, __ATOMIC_RELAXED);
            }
        }

        /* v82 SPURS_KICK: wake SPURS kernel threads parked in idle wait. */
        if ((flags & USLEEP_FLAG_SPURS_KICK) && usec <= (uint64_t)s_usleep_kus) {
            extern void ps3_spurs_kick(void);
            ps3_spurs_kick();
        }

        /* v183 PS3_USLEEP_CAP=<lr-hex>:<us>[,...]: shorten the sleep of a known poll site. */
        if (flags & USLEEP_FLAG_CAP) {
            for (int i = 0; i < s_usleep_cap_n; i++) {
                if ((uint32_t)ctx->lr == s_usleep_cap_lr[i] && usec > s_usleep_cap_us[i]) {
                    usec = s_usleep_cap_us[i];
                    capped = 1;
                    break;
                }
            }
        }
    }
    if (__builtin_expect(usec == 0, 0))
        return CELL_OK;
    (void)capped;

#ifdef _WIN32
    /* Use high-resolution sleep via waitable timer for better precision */
    if (usec >= 1000 || capped) {
        /* v59: one HIGH-RESOLUTION waitable timer per thread (Win10 1803+), created once. */
        static __declspec(thread) HANDLE t_timer = NULL;
        static __declspec(thread) int t_timer_tried = 0;
        if (!t_timer_tried) {
            t_timer_tried = 1;
            t_timer = CreateWaitableTimerExW(NULL, NULL, 0x00000002 /*CREATE_WAITABLE_TIMER_HIGH_RESOLUTION*/,
                                             0x1F0003 /*TIMER_ALL_ACCESS*/);
            if (!t_timer) t_timer = CreateWaitableTimerW(NULL, TRUE, NULL);
        }
        if (t_timer) {
            LARGE_INTEGER due;
            due.QuadPart = -((LONGLONG)usec * 10); /* 100ns units, negative = relative */
            SetWaitableTimer(t_timer, &due, 0, NULL, NULL, FALSE);
            WaitForSingleObject(t_timer, INFINITE);
        } else {
            Sleep((DWORD)(usec / 1000));
        }
    } else {
        extern volatile int g_ab_mask;   /* v66 PS3_AB bit0 flips PS3_SHORT_SLEEP_SPIN */
        const int short_spin = (flags & USLEEP_FLAG_SHORT_SPIN) ? 1 : 0;
        if ((short_spin ^ ((g_ab_mask >> 4) & 1)) && usec <= 50) {   /* v67: bit4 (unused in the v67 cycle) */
            /* Pure RDTSC+PAUSE: zero QueryPerformanceCounter/ntdll overhead on hot <=50us polls. */
            const uint64_t tpu = ensure_tsc_per_us();
            const unsigned long long deadline = __rdtsc() + usec * tpu;
            do {
                YieldProcessor();
            } while (__rdtsc() < deadline);
        } else {
            ensure_qpc_init();
            LARGE_INTEGER qpc_start, qpc_now;
            QueryPerformanceCounter(&qpc_start);
            const int64_t qpc_deadline = qpc_start.QuadPart +
                (int64_t)((usec * (uint64_t)s_qpc_freq.QuadPart) / 1000000ULL);
            do {
                SwitchToThread();
                QueryPerformanceCounter(&qpc_now);
            } while (qpc_now.QuadPart < qpc_deadline);
        }
    }
#else
    {
        struct timespec ts;
        ts.tv_sec  = (time_t)(usec / 1000000);
        ts.tv_nsec = (long)((usec % 1000000) * 1000);
        nanosleep(&ts, NULL);
    }
#endif

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_timer_sleep
 *
 * r3 = seconds
 * -----------------------------------------------------------------------*/
int64_t sys_timer_sleep(ppu_context* ctx)
{
    uint32_t sec = LV2_ARG_U32(ctx, 0);

#ifdef _WIN32
    Sleep(sec * 1000);
#else
    sleep(sec);
#endif

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_time_get_current_time
 *
 * r3 = pointer to receive seconds (u64*)
 * r4 = pointer to receive nanoseconds (u64*)
 * -----------------------------------------------------------------------*/
int64_t sys_time_get_current_time(ppu_context* ctx)
{
    uint32_t sec_addr  = LV2_ARG_PTR(ctx, 0);
    uint32_t nsec_addr = LV2_ARG_PTR(ctx, 1);

    uint64_t sec, nsec;

#ifdef _WIN32
    ensure_qpc_init();
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);

    /* Convert QPC to seconds + nanoseconds (fast path for standard 10 MHz QPC) */
    uint64_t q = (uint64_t)s_qpc_freq.QuadPart;
    uint64_t ticks = (uint64_t)now.QuadPart;
    if (__builtin_expect(q == 10000000ULL, 1)) {
        sec  = ticks / 10000000ULL;
        nsec = (ticks % 10000000ULL) * 100ULL;
    } else {
        sec  = ticks / q;
        uint64_t remainder = ticks % q;
        nsec = (remainder * 1000000000ULL) / q;
    }
#else
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    sec  = (uint64_t)ts.tv_sec;
    nsec = (uint64_t)ts.tv_nsec;
#endif

    if (sec_addr != 0) {
        write_be64(sec_addr, sec);
    }
    if (nsec_addr != 0) {
        write_be64(nsec_addr, nsec);
    }

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_time_get_timebase_frequency
 *
 * Returns the PS3 timebase frequency in r3.
 * -----------------------------------------------------------------------*/
int64_t sys_time_get_timebase_frequency(ppu_context* ctx)
{
    (void)ctx;
    return (int64_t)PS3_TIMEBASE_FREQ;
}

/* ---------------------------------------------------------------------------
 * Periodic timer thread
 * -----------------------------------------------------------------------*/

/* Forward declaration */
static void timer_send_event(sys_timer_info* t);

#ifdef _WIN32
static DWORD WINAPI timer_thread_proc(LPVOID param)
{
    sys_timer_info* t = (sys_timer_info*)param;

    while (t->running) {
        DWORD ms = (DWORD)(t->period_usec / 1000);
        if (ms == 0) ms = 1;

        DWORD result = WaitForSingleObject(t->stop_event, ms);
        if (result == WAIT_OBJECT_0) {
            break; /* stop signaled */
        }

        if (t->running) {
            timer_send_event(t);
        }
    }

    return 0;
}
#else
static void* timer_thread_proc(void* param)
{
    sys_timer_info* t = (sys_timer_info*)param;

    pthread_mutex_lock(&t->mtx);
    while (!t->stop_flag) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec  += (time_t)(t->period_usec / 1000000);
        ts.tv_nsec += (long)((t->period_usec % 1000000) * 1000);
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec++;
            ts.tv_nsec -= 1000000000L;
        }

        int rc = pthread_cond_timedwait(&t->cv, &t->mtx, &ts);
        if (t->stop_flag) break;

        if (rc == ETIMEDOUT) {
            pthread_mutex_unlock(&t->mtx);
            timer_send_event(t);
            pthread_mutex_lock(&t->mtx);
        }
    }
    pthread_mutex_unlock(&t->mtx);

    return NULL;
}
#endif

static void timer_send_event(sys_timer_info* t)
{
    if (t->event_queue_id <= 0 || t->event_queue_id > SYS_EVENT_QUEUE_MAX)
        return;

    sys_event_queue_info* q = &g_sys_event_queues[t->event_queue_id - 1];
    if (!q->active)
        return;

    sys_event_t evt;
    evt.source = t->source;
    evt.data1  = t->data1;
    evt.data2  = 0;
    evt.data3  = 0;

    /* Push event (ignore if queue full) */
#ifdef _WIN32
    EnterCriticalSection(&q->lock);
#else
    pthread_mutex_lock(&q->lock);
#endif

    if (q->count < q->capacity) {
        q->buffer[q->tail] = evt;
        q->tail = (q->tail + 1) % q->capacity;
        q->count++;
#ifdef _WIN32
        WakeConditionVariable(&q->not_empty);
#else
        pthread_cond_signal(&q->not_empty);
#endif
    }

#ifdef _WIN32
    LeaveCriticalSection(&q->lock);
#else
    pthread_mutex_unlock(&q->lock);
#endif
}

/* ---------------------------------------------------------------------------
 * sys_timer_create
 *
 * r3 = pointer to receive timer ID (u32*)
 * -----------------------------------------------------------------------*/
int64_t sys_timer_create(ppu_context* ctx)
{
    uint32_t id_out_addr = LV2_ARG_PTR(ctx, 0);

    int slot = -1;
    for (int i = 0; i < SYS_TIMER_MAX; i++) {
        if (!g_sys_timers[i].active) { slot = i; break; }
    }
    if (slot < 0)
        return (int64_t)(int32_t)CELL_EAGAIN;

    sys_timer_info* t = &g_sys_timers[slot];
    memset(t, 0, sizeof(*t));
    t->active  = 1;
    t->running = 0;
    t->event_queue_id = 0;

#ifdef _WIN32
    t->stop_event    = NULL;
    t->thread_handle = NULL;
    t->timer_handle  = NULL;
#else
    pthread_mutex_init(&t->mtx, NULL);
    pthread_cond_init(&t->cv, NULL);
    t->stop_flag = 0;
#endif

    uint32_t timer_id = (uint32_t)(slot + 1);
    if (id_out_addr != 0) {
        write_be32(id_out_addr, timer_id);
    }

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_timer_destroy
 *
 * r3 = timer_id
 * -----------------------------------------------------------------------*/
int64_t sys_timer_destroy(ppu_context* ctx)
{
    uint32_t timer_id = LV2_ARG_U32(ctx, 0);

    if (timer_id == 0 || timer_id > SYS_TIMER_MAX)
        return (int64_t)(int32_t)CELL_ESRCH;

    sys_timer_info* t = &g_sys_timers[timer_id - 1];
    if (!t->active)
        return (int64_t)(int32_t)CELL_ESRCH;

    /* Stop if running */
    if (t->running) {
        t->running = 0;
#ifdef _WIN32
        if (t->stop_event) SetEvent(t->stop_event);
        if (t->thread_handle) {
            WaitForSingleObject(t->thread_handle, 3000);
            CloseHandle(t->thread_handle);
        }
        if (t->stop_event) CloseHandle(t->stop_event);
#else
        pthread_mutex_lock(&t->mtx);
        t->stop_flag = 1;
        pthread_cond_signal(&t->cv);
        pthread_mutex_unlock(&t->mtx);
        pthread_join(t->thread, NULL);
        pthread_mutex_destroy(&t->mtx);
        pthread_cond_destroy(&t->cv);
#endif
    }

    t->active = 0;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_timer_connect_event_queue
 *
 * r3 = timer_id
 * r4 = queue_id
 * r5 = source
 * r6 = data1
 * -----------------------------------------------------------------------*/
int64_t sys_timer_connect_event_queue(ppu_context* ctx)
{
    uint32_t timer_id = LV2_ARG_U32(ctx, 0);
    uint32_t queue_id = LV2_ARG_U32(ctx, 1);
    uint64_t source   = LV2_ARG_U64(ctx, 2);
    uint64_t data1    = LV2_ARG_U64(ctx, 3);

    if (timer_id == 0 || timer_id > SYS_TIMER_MAX)
        return (int64_t)(int32_t)CELL_ESRCH;

    sys_timer_info* t = &g_sys_timers[timer_id - 1];
    if (!t->active)
        return (int64_t)(int32_t)CELL_ESRCH;

    if (queue_id == 0 || queue_id > SYS_EVENT_QUEUE_MAX)
        return (int64_t)(int32_t)CELL_ESRCH;

    t->event_queue_id = (int32_t)queue_id;
    t->source         = source;
    t->data1          = data1;

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_timer_disconnect_event_queue
 *
 * r3 = timer_id
 * -----------------------------------------------------------------------*/
int64_t sys_timer_disconnect_event_queue(ppu_context* ctx)
{
    uint32_t timer_id = LV2_ARG_U32(ctx, 0);

    if (timer_id == 0 || timer_id > SYS_TIMER_MAX)
        return (int64_t)(int32_t)CELL_ESRCH;

    sys_timer_info* t = &g_sys_timers[timer_id - 1];
    if (!t->active)
        return (int64_t)(int32_t)CELL_ESRCH;

    t->event_queue_id = 0;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_timer_start
 *
 * r3 = timer_id
 * r4 = base_time (absolute start time, 0 = now)
 * r5 = period_usec
 * -----------------------------------------------------------------------*/
int64_t sys_timer_start(ppu_context* ctx)
{
    uint32_t timer_id    = LV2_ARG_U32(ctx, 0);
    /* uint64_t base_time = LV2_ARG_U64(ctx, 1); -- ignored for now */
    uint64_t period      = LV2_ARG_U64(ctx, 2);

    if (timer_id == 0 || timer_id > SYS_TIMER_MAX)
        return (int64_t)(int32_t)CELL_ESRCH;

    sys_timer_info* t = &g_sys_timers[timer_id - 1];
    if (!t->active)
        return (int64_t)(int32_t)CELL_ESRCH;

    if (t->running)
        return (int64_t)(int32_t)CELL_EBUSY;

    if (period == 0)
        return (int64_t)(int32_t)CELL_EINVAL;

    t->period_usec = period;
    t->running     = 1;

#ifdef _WIN32
    t->stop_event    = CreateEventA(NULL, TRUE, FALSE, NULL);
    t->thread_handle = CreateThread(NULL, 0, timer_thread_proc, t, 0, NULL);
#else
    t->stop_flag = 0;
    pthread_create(&t->thread, NULL, timer_thread_proc, t);
#endif

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_timer_stop
 *
 * r3 = timer_id
 * -----------------------------------------------------------------------*/
int64_t sys_timer_stop(ppu_context* ctx)
{
    uint32_t timer_id = LV2_ARG_U32(ctx, 0);

    if (timer_id == 0 || timer_id > SYS_TIMER_MAX)
        return (int64_t)(int32_t)CELL_ESRCH;

    sys_timer_info* t = &g_sys_timers[timer_id - 1];
    if (!t->active)
        return (int64_t)(int32_t)CELL_ESRCH;

    if (!t->running)
        return CELL_OK;

    t->running = 0;

#ifdef _WIN32
    if (t->stop_event) SetEvent(t->stop_event);
    if (t->thread_handle) {
        WaitForSingleObject(t->thread_handle, 3000);
        CloseHandle(t->thread_handle);
        t->thread_handle = NULL;
    }
    if (t->stop_event) {
        CloseHandle(t->stop_event);
        t->stop_event = NULL;
    }
#else
    pthread_mutex_lock(&t->mtx);
    t->stop_flag = 1;
    pthread_cond_signal(&t->cv);
    pthread_mutex_unlock(&t->mtx);
    pthread_join(t->thread, NULL);
#endif

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Registration
 *
 * NOTE: There are syscall number collisions in the existing table:
 *   SYS_TIMER_USLEEP (141) == SYS_EVENT_FLAG_WAIT (141)
 *   SYS_TIMER_SLEEP  (142) == SYS_EVENT_FLAG_TRYWAIT (142)
 *   SYS_TIME_GET_CURRENT_TIME (145) == SYS_EVENT_FLAG_CANCEL (145)
 * The event flag handlers are registered separately and will win.
 * Timer sleep/time functions should be called via wrapper functions
 * or fixed syscall numbers should be assigned.
 * For now, we register the timer-specific syscalls that don't collide.
 * -----------------------------------------------------------------------*/
void sys_timer_init(lv2_syscall_table* tbl)
{
    memset(g_sys_timers, 0, sizeof(g_sys_timers));

#ifdef _WIN32
    ensure_qpc_init();
#endif

    lv2_syscall_register(tbl, SYS_TIMER_CREATE,                   sys_timer_create);
    lv2_syscall_register(tbl, SYS_TIMER_DESTROY,                  sys_timer_destroy);
    lv2_syscall_register(tbl, SYS_TIMER_START,                    sys_timer_start);
    lv2_syscall_register(tbl, SYS_TIMER_STOP,                     sys_timer_stop);
    lv2_syscall_register(tbl, SYS_TIMER_CONNECT_EVENT_QUEUE,      sys_timer_connect_event_queue);
    lv2_syscall_register(tbl, SYS_TIMER_DISCONNECT_EVENT_QUEUE,   sys_timer_disconnect_event_queue);

    /* These have conflicting numbers with event flag syscalls.
     * Register them here -- last registration wins. If events are
     * registered after timers, the event handlers will override.
     * The runtime should dispatch timer_usleep/sleep/get_current_time
     * via direct function calls instead. */
    lv2_syscall_register(tbl, SYS_TIME_GET_TIMEBASE_FREQUENCY, sys_time_get_timebase_frequency);

    /* Register these but be aware of collisions */
    lv2_syscall_register(tbl, SYS_TIMER_USLEEP,            sys_timer_usleep);
    lv2_syscall_register(tbl, SYS_TIMER_SLEEP,             sys_timer_sleep);
    lv2_syscall_register(tbl, SYS_TIME_GET_CURRENT_TIME,   sys_time_get_current_time);
}
