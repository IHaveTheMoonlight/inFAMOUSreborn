/*
 * ps3recomp - Timer and time syscalls (implementation)
 */

#include "sys_timer.h"
#include "sys_event.h"
#include "ps3emu/blood_hybrid.h"
#include "../memory/vm.h"
#include <errno.h>
#include <stddef.h>
#include <stdlib.h>   /* getenv -- an implicit decl returns int, truncating the pointer */
#include <string.h>
#ifdef _WIN32
#include <intrin.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#include <x86intrin.h>
#endif

#if defined(_MSC_VER)
#  define TMR_ALIGN64 __declspec(align(64))
#  define TMR_ALIGN128 __declspec(align(128))
#  define TMR_LIKELY(x)   (x)
#  define TMR_UNLIKELY(x) (x)
#  define TMR_BSWAP32(x)  _byteswap_ulong((unsigned long)(x))
#  define TMR_BSWAP64(x)  _byteswap_uint64((unsigned __int64)(x))
#else
#  define TMR_ALIGN64 __attribute__((aligned(64)))
#  define TMR_ALIGN128 __attribute__((aligned(128)))
#  define TMR_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define TMR_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  if defined(__GNUC__) || defined(__clang__)
#    define TMR_BSWAP32(x) __builtin_bswap32((uint32_t)(x))
#    define TMR_BSWAP64(x) __builtin_bswap64((uint64_t)(x))
#  else
#    define TMR_BSWAP32(x) ((((uint32_t)(x) >> 24) & 0xFFu) | \
                            (((uint32_t)(x) >> 8) & 0xFF00u) | \
                            (((uint32_t)(x) << 8) & 0xFF0000u) | \
                            (((uint32_t)(x) << 24) & 0xFF000000u))
#    define TMR_BSWAP64(x) ((((uint64_t)(x) >> 56) & 0xFFULL) | \
                            (((uint64_t)(x) >> 40) & 0xFF00ULL) | \
                            (((uint64_t)(x) >> 24) & 0xFF0000ULL) | \
                            (((uint64_t)(x) >> 8) & 0xFF000000ULL) | \
                            (((uint64_t)(x) << 8) & 0xFF00000000ULL) | \
                            (((uint64_t)(x) << 24) & 0xFF0000000000ULL) | \
                            (((uint64_t)(x) << 40) & 0xFF000000000000ULL) | \
                            (((uint64_t)(x) << 56) & 0xFF00000000000000ULL))
#  endif
#endif

#if defined(_MSC_VER)
#  define TMR_COLD_NOINLINE __declspec(noinline)
#  define TMR_NOINLINE      __declspec(noinline)
#  define TMR_NOIPA
#else
#  define TMR_COLD_NOINLINE __attribute__((cold, noinline))
#  define TMR_NOINLINE      __attribute__((noinline))
#  if defined(__GNUC__) && !defined(__clang__)
#    define TMR_NOIPA       __attribute__((noipa))
#  else
#    define TMR_NOIPA
#  endif
#endif

#ifndef _WIN32
static inline uint64_t timer_ns_to_tb(uint64_t ns)
{
    uint64_t sec = ns / 1000000000ULL;
    uint64_t rem = ns - sec * 1000000000ULL;
    /* Exact: 79800000 / 1000000000 == 399 / 5000 (rem * 399 < 2^39). */
    return sec * PS3_TIMEBASE_FREQ + (rem * 399ULL) / 5000ULL;
}
#endif

/* Keep cold helper return values opaque to IPO. Clang otherwise proves a
 * helper always returns CELL_OK, rewrites it to void, and turns the hot
 * syscall's tail jump into a call that forces a stack-frame prologue. */
static volatile int64_t s_timer_cold_zero = 0;
static inline int64_t timer_cold_rc(int64_t rc)
{
    return rc + s_timer_cold_zero;
}

/* ---------------------------------------------------------------------------
 * Globals
 * -----------------------------------------------------------------------*/
TMR_ALIGN64 sys_timer_info g_sys_timers[SYS_TIMER_MAX];
static int s_timer_alloc_hint = 0;

/* 128-byte-aligned timer hot slots: active/running/period/queue binding live
 * in per-slot padded lines spaced by a 128B prefetch pair, so periodic timer
 * threads and control syscalls on adjacent timer ids never false-share
 * g_sys_timers[] metadata lines or each other's cache/prefetch lines. */
typedef struct timer_fast_slot {
    int32_t  active;
    int32_t  running;
    int32_t  event_queue_id;
    int32_t  stop_flag;
    uint64_t period_usec;
    uint64_t source;
    uint64_t data1;
    uint8_t  pad[88];
} timer_fast_slot;
static TMR_ALIGN128 timer_fast_slot s_timer_fast[SYS_TIMER_MAX];

#ifdef _WIN32
static SRWLOCK s_timer_table_lock = SRWLOCK_INIT;
static void timer_table_lock(void)   { AcquireSRWLockExclusive(&s_timer_table_lock); }
static void timer_table_unlock(void) { ReleaseSRWLockExclusive(&s_timer_table_lock); }
#else
static pthread_mutex_t s_timer_table_lock = PTHREAD_MUTEX_INITIALIZER;
static void timer_table_lock(void)   { pthread_mutex_lock(&s_timer_table_lock); }
static void timer_table_unlock(void) { pthread_mutex_unlock(&s_timer_table_lock); }
static uint8_t s_timer_initialized[SYS_TIMER_MAX];
#endif

#ifdef _WIN32
static uint64_t      s_qpc_freq_u64 = 0;
static uint64_t      s_tsc_per_us = 0;

static inline uint64_t ensure_qpc_freq(void)
{
    /* The cached frequency is an independent scalar; a relaxed load avoids an
     * ldar on ARM64 Windows, and a racing cold miss only rewrites the same QPF. */
    uint64_t q = __atomic_load_n(&s_qpc_freq_u64, __ATOMIC_RELAXED);
    if (__builtin_expect(q == 0, 0)) {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        q = (uint64_t)f.QuadPart;
        __atomic_store_n(&s_qpc_freq_u64, q, __ATOMIC_RELEASE);
    }
    return q;
}

static uint64_t ensure_tsc_per_us(void)
{
    /* Independent cached scalar: relaxed load avoids an ARM64 ldar on the
     * short-sleep spin path; a racing cold miss only rewrites the same
     * calibrated scalar after fully computing it. */
    uint64_t tpu = __atomic_load_n(&s_tsc_per_us, __ATOMIC_RELAXED);
    if (__builtin_expect(tpu != 0, 1)) return tpu;
    uint64_t q = ensure_qpc_freq();
    LARGE_INTEGER q0, q1;
    QueryPerformanceCounter(&q0);
    unsigned long long c0 = __rdtsc();
    Sleep(2);
    unsigned long long c1 = __rdtsc();
    QueryPerformanceCounter(&q1);
    double us = (double)(q1.QuadPart - q0.QuadPart) * 1e6 / (double)q;
    tpu = (us > 100.0 && c1 > c0) ? (uint64_t)((double)(c1 - c0) / us + 0.5) : 3000ULL;
    if (tpu < 500ULL) tpu = 3000ULL;
    __atomic_store_n(&s_tsc_per_us, tpu, __ATOMIC_RELEASE);
    return tpu;
}

int64_t lv2_usec_deadline(uint64_t usec)
{
    LARGE_INTEGER now;
    uint64_t q = ensure_qpc_freq();
    QueryPerformanceCounter(&now);
    if (__builtin_expect(q == 10000000ULL, 1))
        return now.QuadPart + (int64_t)(usec * 10ULL);
    return now.QuadPart + (int64_t)((usec * q) / 1000000ULL);
}

int lv2_deadline_passed(int64_t deadline)
{
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return now.QuadPart >= deadline;
}
#elif defined(__x86_64__) || defined(_M_X64)
/* Fast clock for POSIX x86-64 systems where Linux falls back to slow HPET
 * (~1200 ns/call). If the kernel clocksource is already "tsc", vDSO
 * clock_gettime is fast and skew-corrected by the kernel, so we use it
 * directly. When HPET/acpi_pm is active and the CPU has Invariant TSC +
 * RDTSCP, we calibrate TSC frequency once (requiring start/end on the same
 * CPU) and anchor each logical CPU's own TSC offset against CLOCK_MONOTONIC
 * and CLOCK_REALTIME so even laptops with per-core TSC offset skew agree
 * across all cores. */
#include <stdio.h>
typedef struct timer_cpu_anchor {
    int32_t  inited;
    uint32_t pad;
    uint64_t tsc0;
    uint64_t mono0_ns;
    uint64_t rt0_ns;
    uint64_t tb0;          /* PS3 timebase at the anchor instant */
    uint8_t  pad_line[24];
} timer_cpu_anchor;

#define TIMER_CPU_ANCHOR_MAX 256u
static TMR_ALIGN64 timer_cpu_anchor s_cpu_anchors[TIMER_CPU_ANCHOR_MAX];
/* Mode + both scales share one isolated 128B line: every clock read touches
 * the mode and one scale, and keeping them together avoids a second line. */
typedef struct timer_tsc_state {
    int32_t  mode;          /* 0 = uninit, 1 = active, -1 = fallback */
    uint32_t pad0;
    uint64_t to_ns_q32;     /* (1000000000 << 32) / tsc_hz */
    uint64_t to_tb_q64;     /* (PS3_TIMEBASE_FREQ << 64) / tsc_hz */
    uint8_t  pad[104];
} timer_tsc_state;
static TMR_ALIGN128 timer_tsc_state s_tsc_state = {0};
static pthread_once_t s_tsc_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t s_cpu_anchor_lock = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local uint64_t t_last_tb = 0;

typedef struct timer_tsc_sample {
    const timer_cpu_anchor* anchor;
    uint64_t dtsc;
} timer_tsc_sample;

/* Unsigned saturating delta: avoids a branch for the (never observed after
 * anchor init) TSC < tsc0 wrap case and folds to cmov/conditional-select. */
static inline uint64_t timer_tsc_delta(uint64_t now, uint64_t base)
{
    uint64_t d = now - base;
    return (d <= now) ? d : 0;
}

/* RDTSCP with the aux CPU id returned in a register: avoids the address-taken
 * stack local (and stack-protector frame) and the dead TLS store the compiler
 * keeps for __rdtscp(&tls_var). */
static inline uint64_t timer_rdtscp(unsigned int* aux_out)
{
    unsigned int lo, hi, aux;
    __asm__ __volatile__("rdtscp" : "=a"(lo), "=d"(hi), "=c"(aux) :: "memory");
    *aux_out = aux;
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static int timer_clocksource_is_fast(void)
{
    FILE* f = fopen("/sys/devices/system/clocksource/clocksource0/current_clocksource", "r");
    if (!f) return 0;
    char buf[32] = {0};
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    return (n >= 3 && buf[0] == 't' && buf[1] == 's' && buf[2] == 'c' &&
            (buf[3] == '\n' || buf[3] == '\0' || buf[3] == ' '));
}

static TMR_COLD_NOINLINE void timer_tsc_calibrate_impl(void)
{
    if (timer_clocksource_is_fast()) {
        __atomic_store_n(&s_tsc_state.mode, -1, __ATOMIC_RELEASE);
        return;
    }
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0x80000000u, &eax, &ebx, &ecx, &edx) || eax < 0x80000007u) {
        __atomic_store_n(&s_tsc_state.mode, -1, __ATOMIC_RELEASE);
        return;
    }
    /* Require Invariant TSC (EDX bit 8) and RDTSCP (EDX bit 27) in leaf 0x80000001. */
    if (!__get_cpuid(0x80000007u, &eax, &ebx, &ecx, &edx) || !(edx & (1u << 8))) {
        __atomic_store_n(&s_tsc_state.mode, -1, __ATOMIC_RELEASE);
        return;
    }
    if (!__get_cpuid(0x80000001u, &eax, &ebx, &ecx, &edx) || !(edx & (1u << 27))) {
        __atomic_store_n(&s_tsc_state.mode, -1, __ATOMIC_RELEASE);
        return;
    }

    int ok = 0;
    double tsc_hz = 0.0;
    for (int attempt = 0; attempt < 8 && !ok; attempt++) {
        struct timespec m0, m1, req;
        unsigned int aux0 = 0, aux1 = 0;
        clock_gettime(CLOCK_MONOTONIC, &m0);
        unsigned long long c0 = __rdtscp(&aux0);
        req.tv_sec = 0;
        req.tv_nsec = 3000000L; /* 3 ms one-shot calibration */
        nanosleep(&req, NULL);
        unsigned long long c1 = __rdtscp(&aux1);
        clock_gettime(CLOCK_MONOTONIC, &m1);

        if ((aux0 & 0xFFu) != (aux1 & 0xFFu) || c1 <= c0) continue;
        uint64_t dt_ns = (uint64_t)(m1.tv_sec - m0.tv_sec) * 1000000000ULL +
                         (uint64_t)(m1.tv_nsec - m0.tv_nsec);
        if (dt_ns < 1000000ULL) continue;
        double hz = (double)(c1 - c0) * 1e9 / (double)dt_ns;
        if (hz >= 500000000.0 && hz <= 10000000000.0) {
            tsc_hz = hz;
            ok = 1;
        }
    }
    if (!ok) {
        __atomic_store_n(&s_tsc_state.mode, -1, __ATOMIC_RELEASE);
        return;
    }
    s_tsc_state.to_ns_q32 = (uint64_t)(1000000000.0 * 4294967296.0 / tsc_hz + 0.5);
    s_tsc_state.to_tb_q64 = (uint64_t)((double)PS3_TIMEBASE_FREQ * 18446744073709551616.0 / tsc_hz + 0.5);
    __atomic_store_n(&s_tsc_state.mode, 1, __ATOMIC_RELEASE);
}

static TMR_COLD_NOINLINE int timer_tsc_init_mode(void)
{
    pthread_once(&s_tsc_once, timer_tsc_calibrate_impl);
    return __atomic_load_n(&s_tsc_state.mode, __ATOMIC_ACQUIRE);
}

static inline int timer_tsc_ready(void)
{
    int m = __atomic_load_n(&s_tsc_state.mode, __ATOMIC_ACQUIRE);
    if (TMR_UNLIKELY(m == 0))
        m = timer_tsc_init_mode();
    return m > 0;
}

static TMR_COLD_NOINLINE timer_tsc_sample timer_anchor_init_cpu(unsigned int cpu_slot)
{
    timer_cpu_anchor* a = &s_cpu_anchors[cpu_slot];
    uint64_t c;
    pthread_mutex_lock(&s_cpu_anchor_lock);
    if (!__atomic_load_n(&a->inited, __ATOMIC_RELAXED)) {
        struct timespec m, r;
        unsigned int aux0 = 0, aux1 = 0;
        unsigned long long tsc = 0;
        for (int tries = 0; tries < 16; tries++) {
            tsc = __rdtscp(&aux0);
            clock_gettime(CLOCK_MONOTONIC, &m);
            clock_gettime(CLOCK_REALTIME, &r);
            (void)__rdtscp(&aux1);
            if ((aux0 & (TIMER_CPU_ANCHOR_MAX - 1u)) == cpu_slot &&
                (aux1 & (TIMER_CPU_ANCHOR_MAX - 1u)) == cpu_slot) {
                break;
            }
        }
        unsigned int actual = aux0 & (TIMER_CPU_ANCHOR_MAX - 1u);
        timer_cpu_anchor* target = &s_cpu_anchors[actual];
        if (!__atomic_load_n(&target->inited, __ATOMIC_RELAXED)) {
            target->tsc0     = (uint64_t)tsc;
            target->mono0_ns = (uint64_t)m.tv_sec * 1000000000ULL + (uint64_t)m.tv_nsec;
            target->rt0_ns   = (uint64_t)r.tv_sec * 1000000000ULL + (uint64_t)r.tv_nsec;
            target->tb0      = timer_ns_to_tb(target->mono0_ns);
            __atomic_store_n(&target->inited, 1, __ATOMIC_RELEASE);
        }
        a = target;
        c = (uint64_t)tsc;
    } else {
        unsigned int aux = 0;
        c = (uint64_t)__rdtscp(&aux);
    }
    pthread_mutex_unlock(&s_cpu_anchor_lock);
    timer_tsc_sample out;
    out.anchor = a;
    out.dtsc = timer_tsc_delta(c, a->tsc0);
    return out;
}

static inline timer_tsc_sample timer_tsc_sample_dt(void)
{
    unsigned int aux = 0;
    uint64_t now_tsc = timer_rdtscp(&aux);
    unsigned int cpu = aux & (TIMER_CPU_ANCHOR_MAX - 1u);
    const timer_cpu_anchor* a = &s_cpu_anchors[cpu];
    if (TMR_UNLIKELY(!__atomic_load_n(&a->inited, __ATOMIC_ACQUIRE)))
        return timer_anchor_init_cpu(cpu);
    timer_tsc_sample out;
    out.anchor = a;
    out.dtsc = timer_tsc_delta(now_tsc, a->tsc0);
    return out;
}
#endif

#ifndef _WIN32
static TMR_NOINLINE uint64_t timer_timebase_now_clock(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    uint64_t ns = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
    return timer_ns_to_tb(ns);
}

#if defined(__x86_64__) || defined(_M_X64)
static TMR_COLD_NOINLINE uint64_t ppu_timebase_now_cold(void)
{
    if (timer_tsc_ready()) {
        timer_tsc_sample smp = timer_tsc_sample_dt();
        const timer_cpu_anchor* a = smp.anchor;
        uint64_t tb = a->tb0 + (uint64_t)(((__uint128_t)smp.dtsc * s_tsc_state.to_tb_q64) >> 64);
        if (TMR_UNLIKELY(tb < t_last_tb)) return t_last_tb;
        t_last_tb = tb;
        return tb;
    }
    return timer_timebase_now_clock();
}
#endif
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
 *
 * Routed through Pure-Blood LV2 syscalls (Module #15) when available.
 * -----------------------------------------------------------------------*/
uint64_t ppu_timebase_now(void)
{
#ifdef _WIN32
    static LONGLONG s_t0 = 0;
    uint64_t q = ensure_qpc_freq();
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    LONGLONG t0 = __atomic_load_n(&s_t0, __ATOMIC_RELAXED);
    if (TMR_UNLIKELY(t0 == 0)) {
        t0 = now.QuadPart;
        __atomic_store_n(&s_t0, t0, __ATOMIC_RELAXED);
    }
    uint64_t d = (uint64_t)(now.QuadPart - t0);
    if (__builtin_expect(q == 10000000ULL, 1)) {
        uint64_t sec = d / 10000000ULL;
        uint64_t rticks = d - sec * 10000000ULL;
        return sec * PS3_TIMEBASE_FREQ + (rticks * 399ULL) / 50ULL;
    }
    return (d / q) * PS3_TIMEBASE_FREQ + (d % q) * PS3_TIMEBASE_FREQ / q;
#else
#if defined(__x86_64__) || defined(_M_X64)
    const int m = __atomic_load_n(&s_tsc_state.mode, __ATOMIC_ACQUIRE);
    if (TMR_LIKELY(m > 0)) {
        unsigned int aux = 0;
        uint64_t now_tsc = timer_rdtscp(&aux);
        const timer_cpu_anchor* a = &s_cpu_anchors[aux & (TIMER_CPU_ANCHOR_MAX - 1u)];
        if (TMR_UNLIKELY(!__atomic_load_n(&a->inited, __ATOMIC_ACQUIRE)))
            return ppu_timebase_now_cold();
        uint64_t dtsc = timer_tsc_delta(now_tsc, a->tsc0);
        /* Direct TSC -> PS3 timebase scaling avoids the intermediate ns
         * conversion (and its two divide-by-constants) on every mftb. */
        uint64_t tb = a->tb0 + (uint64_t)(((__uint128_t)dtsc * s_tsc_state.to_tb_q64) >> 64);
        /* Guarantee strict per-thread monotonicity across CPU migrations. */
        if (TMR_UNLIKELY(tb < t_last_tb)) return t_last_tb;
        t_last_tb = tb;
        return tb;
    }
    if (m == 0)
        return ppu_timebase_now_cold();
#endif
    return timer_timebase_now_clock();
#endif
}

static inline void write_be32(uint32_t addr, uint32_t val)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    val = TMR_BSWAP32(val);
#endif
    memcpy(vm_to_host(addr), &val, sizeof(val));
}

static inline void write_be64_base(uint8_t* base, uint32_t addr, uint64_t val)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    val = TMR_BSWAP64(val);
#endif
    memcpy(base + addr, &val, sizeof(val));
}

static inline void write_be64(uint32_t addr, uint64_t val)
{
    write_be64_base(vm_base, addr, val);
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

/* Hot usleep flags word isolated on its own 128B line from the cold tunables. */
typedef struct usleep_flags_line {
    uint32_t value;
    uint8_t  pad[124];
} usleep_flags_line;
static TMR_ALIGN128 usleep_flags_line s_usleep_flags = {0};
static long     s_usleep_pt = 0;
static long     s_usleep_wo = 0;
static int      s_usleep_ps_left = 0;
static int      s_usleep_kus = -1;
static int      s_usleep_cap_n = 0;
static uint32_t s_usleep_cap_lr[USLEEP_CAP_MAX];
static uint32_t s_usleep_cap_us[USLEEP_CAP_MAX];

static TMR_COLD_NOINLINE void usleep_init_flags_impl(void)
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

    __atomic_store_n(&s_usleep_flags.value, f, __ATOMIC_RELEASE);
}

#ifdef _WIN32
static INIT_ONCE s_usleep_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK usleep_init_once_cb(PINIT_ONCE once, PVOID param, PVOID* ctx)
{
    (void)once; (void)param; (void)ctx;
    usleep_init_flags_impl();
    return TRUE;
}
static TMR_COLD_NOINLINE uint32_t usleep_init_flags_once(void)
{
    InitOnceExecuteOnce(&s_usleep_once, usleep_init_once_cb, NULL, NULL);
    return __atomic_load_n(&s_usleep_flags.value, __ATOMIC_ACQUIRE);
}
#else
static pthread_once_t s_usleep_once = PTHREAD_ONCE_INIT;
static TMR_COLD_NOINLINE uint32_t usleep_init_flags_once(void)
{
    pthread_once(&s_usleep_once, usleep_init_flags_impl);
    return __atomic_load_n(&s_usleep_flags.value, __ATOMIC_ACQUIRE);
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

static TMR_COLD_NOINLINE uint64_t usleep_diag_slow(ppu_context* ctx, uint64_t usec,
                                                   uint32_t flags, int* out_capped)
{
    int capped = 0;

    if (flags & USLEEP_FLAG_LOG60) {
        extern unsigned long long ps3_qpc_us(void);
        static int n = 0;
        int idx = __atomic_fetch_add(&n, 1, __ATOMIC_RELAXED);
        if (idx < 60) {
            fprintf(stderr, "[WAIT] t=%lluus timer_usleep(%llu us) lr=0x%08llX cia=0x%08llX\n",
                    ps3_qpc_us(), (unsigned long long)usec,
                    (unsigned long long)ctx->lr, (unsigned long long)ctx->cia);
        } else {
            __atomic_fetch_and(&s_usleep_flags.value, ~(uint32_t)USLEEP_FLAG_LOG60, __ATOMIC_RELAXED);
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
        int rem = __atomic_sub_fetch(&s_usleep_ps_left, 1, __ATOMIC_RELAXED);
        if (rem >= 0) {
            extern void ppu_log_host_chain(const char*);
            ppu_log_host_chain("usleep1ms");
            if (rem <= 0)
                __atomic_fetch_and(&s_usleep_flags.value, ~(uint32_t)USLEEP_FLAG_POLLSITE, __ATOMIC_RELAXED);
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
    *out_capped = capped;
    return usec;
}

/* Out-of-line general sleep path: keeps sys_timer_usleep's cooperative
 * 1..10us polling fast path free of the sleeping path's canary/timespec frame. */
static TMR_NOINLINE TMR_NOIPA int64_t usleep_slow(ppu_context* ctx, uint64_t usec, uint32_t flags)
{
    int capped = 0;
    if (TMR_UNLIKELY((flags & USLEEP_DIAG_MASK) != 0))
        usec = usleep_diag_slow(ctx, usec, flags, &capped);
    if (TMR_UNLIKELY(usec == 0))
        return timer_cold_rc(CELL_OK);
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
            uint64_t q = ensure_qpc_freq();
            LARGE_INTEGER qpc_start, qpc_now;
            QueryPerformanceCounter(&qpc_start);
            const int64_t qpc_deadline = qpc_start.QuadPart +
                (int64_t)((usec * q) / 1000000ULL);
            do {
                SwitchToThread();
                QueryPerformanceCounter(&qpc_now);
            } while (qpc_now.QuadPart < qpc_deadline);
        }
    }
#else
    {
        struct timespec ts, rem;
        ts.tv_sec  = (time_t)(usec / 1000000);
        ts.tv_nsec = (long)((usec % 1000000) * 1000);
        while (nanosleep(&ts, &rem) != 0) {
            if (errno != EINTR) break;
            ts = rem;
        }
    }
#endif

    return timer_cold_rc(CELL_OK);
}

/* First callable entry: resolve the env-var bitmask once, then preserve the
 * cooperative yield fast path before falling through to the sleeping path. */
static TMR_COLD_NOINLINE TMR_NOIPA int64_t usleep_init_dispatch(ppu_context* ctx, uint64_t usec)
{
    uint32_t flags = usleep_init_flags_once();
    if (usec <= 10u && (flags & USLEEP_FLAG_U1_FAST)) {
        if (usec != 0) usleep_pause_yield();
        return timer_cold_rc(CELL_OK);
    }
    return usleep_slow(ctx, usec, flags);
}

int64_t sys_timer_usleep(ppu_context* ctx)
{
    uint64_t usec = LV2_ARG_U64(ctx, 0);
    const uint32_t flags = __atomic_load_n(&s_usleep_flags.value, __ATOMIC_RELAXED);
    const uint32_t fast_bits = USLEEP_FLAG_INIT | USLEEP_FLAG_U1_FAST;

    /* Ultra-fast cooperative poll yield for usleep(1..10) (e.g. CTaskMgr job wait at lr 0x002D0054).
     * Issue 4 SMT-friendly PAUSE instructions (~100 ns) and return immediately so completed SPU jobs
     * are noticed up to 10x sooner. PS3_USLEEP1_FAST=0 restores the OS/RDTSC wait. The fast path
     * consumes only the immutable flags word itself; the slow/diagnostic path acquires to observe
     * env-derived state initialized before the release store. */
    if (TMR_LIKELY(usec <= 10u)) {
        if (TMR_LIKELY((flags & fast_bits) == fast_bits)) {
            if (TMR_LIKELY(usec != 0)) usleep_pause_yield();
            return CELL_OK;
        }
    }
    if (TMR_UNLIKELY(!(flags & USLEEP_FLAG_INIT)))
        return usleep_init_dispatch(ctx, usec);
    return usleep_slow(ctx, usec, __atomic_load_n(&s_usleep_flags.value, __ATOMIC_ACQUIRE));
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
    unsigned int rem = sec;
    while (rem != 0) rem = sleep(rem);
#endif

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_time_get_current_time
 *
 * r3 = pointer to receive seconds (u64*)
 * r4 = pointer to receive nanoseconds (u64*)
 * -----------------------------------------------------------------------*/
#ifndef _WIN32
static TMR_NOINLINE TMR_NOIPA int64_t timer_current_time_wallclock(uint32_t sec_addr, uint32_t nsec_addr)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    if (sec_addr != 0) write_be64(sec_addr, (uint64_t)ts.tv_sec);
    if (nsec_addr != 0) write_be64(nsec_addr, (uint64_t)ts.tv_nsec);
    return timer_cold_rc(CELL_OK);
}

#if defined(__x86_64__) || defined(_M_X64)
static TMR_COLD_NOINLINE TMR_NOIPA int64_t timer_current_time_slow(uint32_t sec_addr, uint32_t nsec_addr)
{
    if (timer_tsc_ready()) {
        timer_tsc_sample smp = timer_tsc_sample_dt();
        const timer_cpu_anchor* a = smp.anchor;
        uint64_t dns = (uint64_t)(((__uint128_t)smp.dtsc * s_tsc_state.to_ns_q32) >> 32);
        uint64_t total_ns = a->rt0_ns + dns;
        uint64_t sec  = total_ns / 1000000000ULL;
        uint64_t nsec = total_ns - sec * 1000000000ULL;
        if (sec_addr != 0) write_be64(sec_addr, sec);
        if (nsec_addr != 0) write_be64(nsec_addr, nsec);
        return timer_cold_rc(CELL_OK);
    }
    return timer_current_time_wallclock(sec_addr, nsec_addr);
}
#endif
#endif

int64_t sys_time_get_current_time(ppu_context* ctx)
{
    uint32_t sec_addr  = LV2_ARG_PTR(ctx, 0);
    uint32_t nsec_addr = LV2_ARG_PTR(ctx, 1);

#ifdef _WIN32
    uint64_t q = ensure_qpc_freq();
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);

    /* Convert QPC to seconds + nanoseconds (fast path for standard 10 MHz QPC) */
    uint64_t ticks = (uint64_t)now.QuadPart;
    uint64_t sec, nsec;
    if (__builtin_expect(q == 10000000ULL, 1)) {
        sec  = ticks / 10000000ULL;
        nsec = (ticks - sec * 10000000ULL) * 100ULL;
    } else {
        sec  = ticks / q;
        uint64_t remainder = ticks - sec * q;
        nsec = (remainder * 1000000000ULL) / q;
    }
    if (sec_addr != 0) {
        write_be64(sec_addr, sec);
    }
    if (nsec_addr != 0) {
        write_be64(nsec_addr, nsec);
    }
    return CELL_OK;
#else
#if defined(__x86_64__) || defined(_M_X64)
    const int m = __atomic_load_n(&s_tsc_state.mode, __ATOMIC_ACQUIRE);
    if (TMR_LIKELY(m > 0)) {
        unsigned int aux = 0;
        uint64_t now_tsc = timer_rdtscp(&aux);
        const timer_cpu_anchor* a = &s_cpu_anchors[aux & (TIMER_CPU_ANCHOR_MAX - 1u)];
        if (TMR_UNLIKELY(!__atomic_load_n(&a->inited, __ATOMIC_ACQUIRE)))
            return timer_current_time_slow(sec_addr, nsec_addr);
        uint64_t dtsc = timer_tsc_delta(now_tsc, a->tsc0);
        uint64_t dns = (uint64_t)(((__uint128_t)dtsc * s_tsc_state.to_ns_q32) >> 32);
        uint64_t total_ns = a->rt0_ns + dns;
        uint64_t sec  = total_ns / 1000000000ULL;
        uint64_t nsec = total_ns - sec * 1000000000ULL;
#if defined(__GNUC__) || defined(__clang__)
        /* Keep the quotient shared across both stores; GCC otherwise sinks
         * and duplicates the magic-multiply division into each write branch. */
        __asm__ __volatile__("" : "+r"(sec), "+r"(nsec));
#endif
        /* Guest memory cannot alias vm_base itself, so cache the base once
         * across both stores instead of reloading the global per write. */
        uint8_t* const base = vm_base;
        if (sec_addr != 0) write_be64_base(base, sec_addr, sec);
        if (nsec_addr != 0) write_be64_base(base, nsec_addr, nsec);
        return CELL_OK;
    }
    if (m == 0)
        return timer_current_time_slow(sec_addr, nsec_addr);
#endif
    return timer_current_time_wallclock(sec_addr, nsec_addr);
#endif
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
static inline void timer_send_event(timer_fast_slot* fs);

#ifdef _WIN32
static DWORD WINAPI timer_thread_proc(LPVOID param)
{
    sys_timer_info* t = (sys_timer_info*)param;
    int slot = (int)(t - g_sys_timers);
    timer_fast_slot* fs = &s_timer_fast[slot];
    const uint64_t period = __atomic_load_n(&fs->period_usec, __ATOMIC_RELAXED);

    while (__atomic_load_n(&fs->running, __ATOMIC_RELAXED)) {
        DWORD ms = (DWORD)(period / 1000);
        if (ms == 0) ms = 1;

        DWORD result = WaitForSingleObject(t->stop_event, ms);
        if (result == WAIT_OBJECT_0) {
            break; /* stop signaled */
        }

        if (__atomic_load_n(&fs->running, __ATOMIC_RELAXED)) {
            timer_send_event(fs);
        }
    }

    return 0;
}
#else
static void* timer_thread_proc(void* param)
{
    sys_timer_info* t = (sys_timer_info*)param;
    int slot = (int)(t - g_sys_timers);
    timer_fast_slot* fs = &s_timer_fast[slot];

    pthread_mutex_lock(&t->mtx);
    const uint64_t period = __atomic_load_n(&fs->period_usec, __ATOMIC_RELAXED);
    while (!fs->stop_flag) {
        struct timespec ts;
#if !defined(__APPLE__) && defined(CLOCK_MONOTONIC)
        clock_gettime(CLOCK_MONOTONIC, &ts);
#else
        clock_gettime(CLOCK_REALTIME, &ts);
#endif
        ts.tv_sec  += (time_t)(period / 1000000);
        ts.tv_nsec += (long)((period % 1000000) * 1000);
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec++;
            ts.tv_nsec -= 1000000000L;
        }

        int rc = pthread_cond_timedwait(&t->cv, &t->mtx, &ts);
        if (fs->stop_flag) break;

        if (rc == ETIMEDOUT) {
            pthread_mutex_unlock(&t->mtx);
            timer_send_event(fs);
            pthread_mutex_lock(&t->mtx);
        }
    }
    pthread_mutex_unlock(&t->mtx);

    return NULL;
}
#endif

static inline void timer_send_event(timer_fast_slot* fs)
{
    int32_t qid = __atomic_load_n(&fs->event_queue_id, __ATOMIC_ACQUIRE);
    if (qid <= 0 || qid > SYS_EVENT_QUEUE_MAX)
        return;
    uint64_t src = __atomic_load_n(&fs->source, __ATOMIC_RELAXED);
    uint64_t d1  = __atomic_load_n(&fs->data1, __ATOMIC_RELAXED);
    /* Reuse Wave 41A's waiter-count skip and branchless ring wrap. */
    (void)sys_event_queue_push_by_id((uint32_t)qid, src, d1, 0, 0);
}

/* Timer thread spawn/join kept out of the control syscalls so start/stop's
 * validation arms stay leaf tail-jumps instead of carrying call frames. */
static TMR_NOINLINE TMR_NOIPA int64_t timer_start_thread(sys_timer_info* t,
                                                         timer_fast_slot* fs,
                                                         uint64_t period)
{
    __atomic_store_n(&fs->period_usec, period, __ATOMIC_RELAXED);
    t->period_usec = period;
    __atomic_store_n(&fs->running, 1, __ATOMIC_RELEASE);
    __atomic_store_n(&t->running, 1, __ATOMIC_RELEASE);

#ifdef _WIN32
    t->stop_event    = CreateEventA(NULL, TRUE, FALSE, NULL);
    t->thread_handle = CreateThread(NULL, 0, timer_thread_proc, t, 0, NULL);
#else
    fs->stop_flag = 0;
    t->stop_flag = 0;
    pthread_create(&t->thread, NULL, timer_thread_proc, t);
#endif
    return timer_cold_rc(CELL_OK);
}

static TMR_NOINLINE TMR_NOIPA int64_t timer_stop_thread(sys_timer_info* t,
                                                        timer_fast_slot* fs)
{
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
    fs->stop_flag = 1;
    t->stop_flag = 1;
    pthread_cond_signal(&t->cv);
    pthread_mutex_unlock(&t->mtx);
    pthread_join(t->thread, NULL);
#endif
    return timer_cold_rc(CELL_OK);
}

#ifndef _WIN32
/* One-time pthread primitive setup kept out of sys_timer_create so the common
 * recycle path stays free of the condattr temporary and its stack frame. */
static TMR_COLD_NOINLINE void timer_init_slot_primitives(int slot)
{
    sys_timer_info* t = &g_sys_timers[slot];
    pthread_mutex_init(&t->mtx, NULL);
#if !defined(__APPLE__) && defined(CLOCK_MONOTONIC)
    pthread_condattr_t cattr;
    pthread_condattr_init(&cattr);
    pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
    pthread_cond_init(&t->cv, &cattr);
    pthread_condattr_destroy(&cattr);
#else
    pthread_cond_init(&t->cv, NULL);
#endif
    s_timer_initialized[slot] = 1;
}
#endif

/* ---------------------------------------------------------------------------
 * sys_timer_create
 *
 * r3 = pointer to receive timer ID (u32*)
 * -----------------------------------------------------------------------*/
int64_t sys_timer_create(ppu_context* ctx)
{
    uint32_t id_out_addr = LV2_ARG_PTR(ctx, 0);

    timer_table_lock();
    int slot = -1;
    int start = s_timer_alloc_hint;
    if (start < 0 || start >= SYS_TIMER_MAX) start = 0;
    /* SYS_TIMER_MAX is 64 (power of two): mask the wrapped scan index instead
     * of the per-slot compare + conditional subtract. */
    for (int k = 0; k < SYS_TIMER_MAX; k++) {
        int i = (start + k) & (SYS_TIMER_MAX - 1);
        if (!__atomic_load_n(&s_timer_fast[i].active, __ATOMIC_RELAXED)) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        timer_table_unlock();
        return (int64_t)(int32_t)CELL_EAGAIN;
    }
    s_timer_alloc_hint = (slot + 1) & (SYS_TIMER_MAX - 1);

    sys_timer_info* t = &g_sys_timers[slot];
    timer_fast_slot* fs = &s_timer_fast[slot];
    /* Zero the hot scalar fields as contiguous runs so the compiler can emit
     * wide stores instead of one store per field; pad bytes are harmless. */
    memset(fs, 0, offsetof(timer_fast_slot, pad));
    memset((uint8_t*)t + offsetof(sys_timer_info, running), 0,
           offsetof(sys_timer_info, data1) + sizeof(t->data1) -
           offsetof(sys_timer_info, running));

#ifdef _WIN32
    t->stop_event    = NULL;
    t->thread_handle = NULL;
    t->timer_handle  = NULL;
#else
    if (TMR_UNLIKELY(!s_timer_initialized[slot]))
        timer_init_slot_primitives(slot);
    t->stop_flag = 0;
#endif
    __atomic_store_n(&fs->active, 1, __ATOMIC_RELEASE);
    __atomic_store_n(&t->active, 1, __ATOMIC_RELEASE);
    timer_table_unlock();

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

    int slot = (int)(timer_id - 1);
    sys_timer_info* t = &g_sys_timers[slot];
    timer_fast_slot* fs = &s_timer_fast[slot];
    if (!__atomic_load_n(&fs->active, __ATOMIC_ACQUIRE))
        return (int64_t)(int32_t)CELL_ESRCH;

    /* Stop if running */
    if (__atomic_load_n(&fs->running, __ATOMIC_ACQUIRE)) {
        __atomic_store_n(&fs->running, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&t->running, 0, __ATOMIC_RELEASE);
        (void)timer_stop_thread(t, fs);
    }

    timer_table_lock();
    __atomic_store_n(&fs->active, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&t->active, 0, __ATOMIC_RELEASE);
    if (slot < s_timer_alloc_hint) s_timer_alloc_hint = slot;
    timer_table_unlock();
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
    timer_fast_slot* fs = &s_timer_fast[timer_id - 1];
    if (!__atomic_load_n(&fs->active, __ATOMIC_ACQUIRE))
        return (int64_t)(int32_t)CELL_ESRCH;

    if (queue_id == 0 || queue_id > SYS_EVENT_QUEUE_MAX)
        return (int64_t)(int32_t)CELL_ESRCH;

    __atomic_store_n(&fs->source, source, __ATOMIC_RELAXED);
    __atomic_store_n(&fs->data1, data1, __ATOMIC_RELAXED);
    __atomic_store_n(&fs->event_queue_id, (int32_t)queue_id, __ATOMIC_RELEASE);
    __atomic_store_n(&t->source, source, __ATOMIC_RELAXED);
    __atomic_store_n(&t->data1, data1, __ATOMIC_RELAXED);
    __atomic_store_n(&t->event_queue_id, (int32_t)queue_id, __ATOMIC_RELEASE);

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
    timer_fast_slot* fs = &s_timer_fast[timer_id - 1];
    if (!__atomic_load_n(&fs->active, __ATOMIC_ACQUIRE))
        return (int64_t)(int32_t)CELL_ESRCH;

    __atomic_store_n(&fs->event_queue_id, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&t->event_queue_id, 0, __ATOMIC_RELEASE);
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
    uint32_t timer_id = LV2_ARG_U32(ctx, 0);
    /* uint64_t base_time = LV2_ARG_U64(ctx, 1); -- ignored for now */

    if (timer_id == 0 || timer_id > SYS_TIMER_MAX)
        return (int64_t)(int32_t)CELL_ESRCH;

    sys_timer_info* t = &g_sys_timers[timer_id - 1];
    timer_fast_slot* fs = &s_timer_fast[timer_id - 1];
    if (!__atomic_load_n(&fs->active, __ATOMIC_ACQUIRE))
        return (int64_t)(int32_t)CELL_ESRCH;

    if (__atomic_load_n(&fs->running, __ATOMIC_ACQUIRE))
        return (int64_t)(int32_t)CELL_EBUSY;

    uint64_t period = LV2_ARG_U64(ctx, 2);
    if (period == 0)
        return (int64_t)(int32_t)CELL_EINVAL;

    return timer_start_thread(t, fs, period);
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
    timer_fast_slot* fs = &s_timer_fast[timer_id - 1];
    if (!__atomic_load_n(&fs->active, __ATOMIC_ACQUIRE))
        return (int64_t)(int32_t)CELL_ESRCH;

    if (!__atomic_load_n(&fs->running, __ATOMIC_ACQUIRE))
        return CELL_OK;

    __atomic_store_n(&fs->running, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&t->running, 0, __ATOMIC_RELEASE);

    return timer_stop_thread(t, fs);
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
    s_timer_alloc_hint = 0;

#ifdef _WIN32
    ensure_qpc_freq();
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
