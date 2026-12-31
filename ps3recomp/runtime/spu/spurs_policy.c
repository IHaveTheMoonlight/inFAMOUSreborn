/* spurs_policy.c — run a SPURS workload's policy module on a lifted SPU.
 *
 * The real SPURS kernel dispatches a workload by loading its policy module
 * (a raw SPU binary) at LS 0xA00 and entering it with the ABI of
 * cellSpursModuleEntry(uintptr_t context, uint64_t ea):
 *
 *   r0 = return-to-kernel address     r3 = kernel context LS address (0x100)
 *   r1 = stack (the PM re-loads its   r4 = the workload's u64 data (preferred
 *        own initial stack)                doubleword) — e.g. a joblist EA
 *                                     r5 = poll status
 *
 * The SpursKernelContext fields this fills, per the layout RPCS3 documents
 * (Emu/Cell/Modules/cellSpurs.h, struct SpursKernelContext) and the lifted
 * wwsjob PM verifiably reads. NOTE both pointers are 64-BIT:
 *   0x1C0 be u64 spurs EA           0x1D8 be u32 wklCurrentUniqueId
 *   0x1C8 be u32 spuNum             0x1DC be u32 wklCurrentId
 *   0x1CC be u32 dmaTagId           0x1E0 be u32 exitToKernelAddr
 *   0x1D0 be u64 wklCurrentAddr     0x1E4 be u32 selectWorkloadAddr
 *        (PM base 0xA00, in the LOW word at 0x1D4)
 *
 * exitToKernel/selectWorkload point at two reserved LS addresses below the PM
 * base; spu_indirect_branch intercepts them (ctx->policy_mode) and HLEs the
 * kernel side: select = "no contention, keep running", exit = end of run.
 */
#include "../../libs/video/rsx_getenv_cache.h"   /* cached getenv(): SPU hot paths called getenv per PM run (2026-10-04) */
#include "spu_context.h"
#include "spu_workload.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "spu_laneprof.h"   /* v96a [LANEPROF] */
unsigned long long w6tl_qpc(void);   /* v246 W6TL */
#include <time.h>

/* ---------------------------------------------------------------------------
 * v96a [LANEPROF] (LANEPROF=0 off): per-workload breakdown of SPURS lane time.
 * Every policy-module run (kernel-thread lane or lane-pool worker) is timed with
 * rdtsc; the runtime helpers it calls (spu_laneprof.h) are timed inside it. Each
 * thread folds its runs into thread-local per-wid sums and publishes them about
 * every 50 ms; the first thread past the 10 s mark prints one line per workload.
 * cellSpurs.c adds the lane-pool wake latency and the kernel's join wait.
 * -------------------------------------------------------------------------*/
enum { LPA_TOT = LP_NCAT, LPA_BUSYT, LPA_RUNS, LPA_BUSY, LPA_TW, LPA_LLAR, LPA_LLREP, LPA_N };
enum { LPA_OVL_N = 33 }; /* 0..31 = resident_ovl 200..231, 32 = other/none */
typedef struct {
    _Alignas(64) volatile long long a[LPA_N];
    volatile long long n[LP_NCAT];
    volatile unsigned  ipc;
    volatile int       iovl;
} LpWidStats;
typedef struct { _Alignas(64) volatile long long ovl[LPA_OVL_N]; } LpWidOvl;
static LpWidStats s_lp_wid[16];
static LpWidOvl   s_lp_ovl[16];
_Alignas(64) volatile long long g_lp_pool[16][8];   /* stride 64B (1 wid/line): wake ticks, wakes, join-wait ticks, joins (cellSpurs.c) */
static SPU_THREAD_LOCAL long long t_lpa[16][LPA_N];
static SPU_THREAD_LOCAL long long t_lpa_n[16][LP_NCAT];
static SPU_THREAD_LOCAL long long t_lpa_ovl[16][LPA_OVL_N];
static SPU_THREAD_LOCAL unsigned long long t_lpa_next;
static SPU_THREAD_LOCAL int t_lpa_dirty;
static volatile unsigned long long s_lp_next_chk;
static volatile long s_lp_rep_busy;
static unsigned long long s_lp_win_tsc, s_lp_win_ns;
static inline unsigned sp_ctz32(uint32_t x)
{
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned)__builtin_ctz(x);
#elif defined(_MSC_VER)
    unsigned long idx = 0; _BitScanForward(&idx, x); return (unsigned)idx;
#else
    unsigned n = 0;
    while ((x & 1u) == 0u) { x >>= 1; n++; }
    return n;
#endif
}
/* Big-endian 64-bit local-store store: folds a paired kernel-context field
 * write into one host word store (and one byte swap). */
static inline __attribute__((always_inline)) void ls_wr_be64(uint8_t* p, uint64_t v)
{
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    memcpy(p, &v, 8);
#elif defined(__GNUC__) || defined(__clang__)
    v = __builtin_bswap64(v);
    memcpy(p, &v, 8);
#elif defined(_MSC_VER)
    v = _byteswap_uint64(v);
    memcpy(p, &v, 8);
#else
    spu__ls_wr32(p,     (uint32_t)(v >> 32));
    spu__ls_wr32(p + 4, (uint32_t)v);
#endif
}
/* Environment / diagnostic switches for the policy-module dispatcher, resolved
 * once into a single bitmask. The hot dispatch reads one cached word instead of
 * retesting separate statics (and the env cache) per run; the parser and every
 * trace/log formatter are out-of-line cold code. */
enum {
    PM_CFG_FRESH     = 1u << 0,    /* SPURS_PM_FRESH      */
    PM_CFG_STACK     = 1u << 1,    /* SPURS_PM_STACK=0 off */
    PM_CFG_R4_LEGACY = 1u << 2,    /* SPURS_PM_R4_LEGACY=1 */
    PM_CFG_TRACE     = 1u << 3,    /* SPURS_PM_TRACE      */
    PM_CFG_FLOW      = 1u << 4,    /* SPURS_PM_FLOW       */
    PM_CFG_FLOW_ALL  = 1u << 5,    /* SPURS_PM_FLOW_ALL   */
    PM_CFG_PIPE      = 1u << 6,    /* SPURS_PM_PIPE       */
    PM_CFG_CLAIMLOG  = 1u << 7,    /* SPURS_PM_CLAIMLOG   */
    PM_CFG_LATE      = 1u << 8,    /* WWS_LATE            */
    PM_CFG_CTX_LOG   = 1u << 9,    /* SPU_CTX_LOG         */
    PM_CFG_LANEPROF  = 1u << 10,   /* LANEPROF=1          */
    PM_CFG_RUNWATCH  = 1u << 11,   /* WWS_RUNWATCH>0      */
    PM_CFG_DIAG_MASK = PM_CFG_TRACE | PM_CFG_FLOW | PM_CFG_PIPE |
                       PM_CFG_CLAIMLOG | PM_CFG_LATE,
};
static uint32_t s_pm_cfg = 0xFFFFFFFFu;
static unsigned s_pm_cfg_state;
static long long s_late = -1;
static int s_late_wid = -1;
static unsigned long long s_late_t0 = 0;
static __attribute__((noinline, cold)) uint32_t pm_cfg_init_slow(void)
{
    unsigned expected = 0;
    if (!__atomic_compare_exchange_n(&s_pm_cfg_state, &expected, 1u, 0,
                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        while (__atomic_load_n(&s_pm_cfg_state, __ATOMIC_ACQUIRE) != 2u) { }
        return __atomic_load_n(&s_pm_cfg, __ATOMIC_ACQUIRE);
    }
    extern unsigned long long ps3_ms_now(void);
    uint32_t f = 0;
    const char* e;
    if (getenv("SPURS_PM_FRESH")) f |= PM_CFG_FRESH;
    e = getenv("SPURS_PM_STACK"); if (!(e && *e == '0')) f |= PM_CFG_STACK;
    e = getenv("SPURS_PM_R4_LEGACY");
    if (e && *e == '1') f |= PM_CFG_R4_LEGACY;
    fprintf(stderr, "[spurs-pm] r4 layout: %s\n",
            (f & PM_CFG_R4_LEGACY) ? "LEGACY {lo,lo,hi,hi}" : "real {hi,lo} (u64 in preferred dword)");
    if (getenv("SPURS_PM_TRACE")) f |= PM_CFG_TRACE;
    if (getenv("SPURS_PM_FLOW")) f |= PM_CFG_FLOW;
    if (getenv("SPURS_PM_FLOW_ALL")) f |= PM_CFG_FLOW_ALL;
    if (getenv("SPURS_PM_PIPE")) f |= PM_CFG_PIPE;
    if (getenv("SPURS_PM_CLAIMLOG")) f |= PM_CFG_CLAIMLOG;
    if (getenv("SPU_CTX_LOG")) f |= PM_CFG_CTX_LOG;
    e = getenv("LANEPROF");
    if (e && *e == '1') f |= PM_CFG_LANEPROF;
    fprintf(stderr, "[LANEPROF] v96a lane-time profiler %s (LANEPROF=1 on)\n",
            (f & PM_CFG_LANEPROF) ? "ON" : "off");
    e = getenv("WWS_RUNWATCH");
    if (e && strtoull(e, 0, 0) != 0) f |= PM_CFG_RUNWATCH;
    e = getenv("WWS_LATE");
    if (e) {
        s_late = atoll(e);
        if (s_late >= 0) {
            f |= PM_CFG_LATE;
            if (strchr(e, ':')) s_late_wid = atoi(strchr(e, ':') + 1);
            s_late_t0 = ps3_ms_now();
        }
    }
    __atomic_store_n(&s_pm_cfg, f, __ATOMIC_RELEASE);
    __atomic_store_n(&s_pm_cfg_state, 2u, __ATOMIC_RELEASE);
    return f;
}
static inline uint32_t pm_cfg_get(void)
{
    uint32_t f = __atomic_load_n(&s_pm_cfg, __ATOMIC_ACQUIRE);
    if (__builtin_expect(f == 0xFFFFFFFFu, 0)) f = pm_cfg_init_slow();
    return f;
}
int spu_laneprof_on(void)
{
    return (pm_cfg_get() & PM_CFG_LANEPROF) != 0;
}
static unsigned long long lp_now_ns(void)
{
    struct timespec ts; timespec_get(&ts, TIME_UTC);   /* C11; precise on UCRT and glibc */
    return (unsigned long long)ts.tv_sec * 1000000000ull + (unsigned long long)ts.tv_nsec;
}
static __attribute__((noinline)) void lp_flush(void)
{
    if (!t_lpa_dirty) return;
    for (int w = 0; w < 16; w++) {
        if (!t_lpa[w][LPA_RUNS]) continue;
        for (int c = 0; c < LPA_N; c++) if (t_lpa[w][c]) { __atomic_add_fetch(&s_lp_wid[w].a[c], t_lpa[w][c], __ATOMIC_RELAXED); t_lpa[w][c] = 0; }
        for (int c = 0; c < LP_NCAT; c++) if (t_lpa_n[w][c]) { __atomic_add_fetch(&s_lp_wid[w].n[c], t_lpa_n[w][c], __ATOMIC_RELAXED); t_lpa_n[w][c] = 0; }
        for (int o = 0; o < LPA_OVL_N; o++) if (t_lpa_ovl[w][o]) { __atomic_add_fetch(&s_lp_ovl[w].ovl[o], t_lpa_ovl[w][o], __ATOMIC_RELAXED); t_lpa_ovl[w][o] = 0; }
    }
    t_lpa_dirty = 0;
}
/* v147 [LANECONC] (on with LANEPROF, LANECONC=0 off): how many lanes of each workload are inside a
 * policy-module run at the same time, sampled every ~1 ms by a helper thread, split by "the PPU is waiting on this
 * workload" (g_tw_wid_n, cellSpurs.c; hidden w16 waits count for TASKWAIT_W16_WID) vs not. Answers whether a waited
 * list (w2 BatchJobList = the hidden w16 wait) runs serially on one lane, in parallel, or not at all while the main
 * thread waits for it -- i.e. whether the next lever is lane speed or scheduling. Printed after [LANEPROF]. */
static volatile long s_lc_on = -1;   /* -1 uninit, 0 off (LANECONC=0), 1 on */
static volatile long long s_lc_hist[16][2][8];
static volatile long s_lc_seen;
static void lc_start(void);
static void lc_report(void);
/* v221A [LANECPU] (LANECPU=1, with LANEPROF; default off): for 1 in 16 policy-module runs per thread, the thread's own
 * cycle count (QueryThreadCycleTime) vs the run's wall rdtsc, and whether the run started on an E-core (CPU-set
 * EfficiencyClass) or moved CPUs. Busy runs only. "on-CPU" < 100 % = the lane was preempted / waiting for a CPU
 * inside its run; "E-core" = the job ran on the slow cores. Decides between "lanes need better cores" and code speed. */
static int lcpu_on(void);
static void lcpu_begin(unsigned long long* c0, unsigned long long* t0, int* cpu0);
static void lcpu_end(uint32_t wid, int busy, unsigned long long c0, unsigned long long t0, int cpu0);
static void lcpu_report(void);
/* v147 PS3_PROF_WID (ppu_loader.cpp): the profiler sets this hook; every PM run tells it which wid this thread runs. */
void (*volatile g_prof_spu_wid_hook)(int wid) = 0;
static __attribute__((noinline)) void lp_report(unsigned long long tsc)
{
    if (__atomic_exchange_n(&s_lp_rep_busy, 1, __ATOMIC_ACQUIRE)) return;
    unsigned long long ns = lp_now_ns();
    if (!s_lp_win_ns) { s_lp_win_ns = ns; s_lp_win_tsc = tsc; }
    else if (ns - s_lp_win_ns >= 10000000000ull) {
        const double win_s = (double)(ns - s_lp_win_ns) * 1e-9;
        const double tps = (double)(tsc - s_lp_win_tsc) / win_s;   /* rdtsc ticks per second */
        extern volatile int g_ab_mask;
        static const char* nm[LP_NCAT] = { "dma", "atom", "rdch", "wrch", "interp", "backoff", "halt" };
        for (int w = 0; w < 16; w++) {
            long long v[LPA_N], n[LP_NCAT];
            for (int c = 0; c < LPA_N; c++) v[c] = __atomic_exchange_n(&s_lp_wid[w].a[c], 0, __ATOMIC_RELAXED);
            for (int c = 0; c < LP_NCAT; c++) n[c] = __atomic_exchange_n(&s_lp_wid[w].n[c], 0, __ATOMIC_RELAXED);
            long long pw = __atomic_exchange_n(&g_lp_pool[w][0], 0, __ATOMIC_RELAXED), pwn = __atomic_exchange_n(&g_lp_pool[w][1], 0, __ATOMIC_RELAXED);
            long long pj = __atomic_exchange_n(&g_lp_pool[w][2], 0, __ATOMIC_RELAXED), pjn = __atomic_exchange_n(&g_lp_pool[w][3], 0, __ATOMIC_RELAXED);
            if (!v[LPA_RUNS] || v[LPA_TOT] <= 0) continue;
            const double tot = (double)v[LPA_TOT];
            double helpers = 0;
            char buf[1024]; int p = 0;
            p += snprintf(buf + p, sizeof buf - p, "[LANEPROF] w%d: %lld runs (%lld busy), lane time %.0f ms (busy runs %.0f ms, %.0f us/busy run) |",
                          w, v[LPA_RUNS], v[LPA_BUSY], 1000.0 * tot / tps, 1000.0 * v[LPA_BUSYT] / tps,
                          v[LPA_BUSY] ? 1e6 * v[LPA_BUSYT] / tps / (double)v[LPA_BUSY] : 0.0);
            for (int c = 0; c < LP_NCAT; c++) {
                if (c != LP_BACKOFF) helpers += (double)v[c];   /* backoff runs inside atom */
                p += snprintf(buf + p, sizeof buf - p, " %s %.1f%%/%lldk", nm[c], 100.0 * v[c] / tot, n[c] / 1000);
            }
            p += snprintf(buf + p, sizeof buf - p, " | lifted+dispatch %.1f%% | during PPU taskwait %.0f ms | getllar %lldk (%.0f%% re-polls of an unchanged line)",
                          100.0 * (tot - helpers) / tot, 1000.0 * v[LPA_TW] / tps, v[LPA_LLAR] / 1000,
                          v[LPA_LLAR] ? 100.0 * v[LPA_LLREP] / (double)v[LPA_LLAR] : 0.0);
            if (pwn) p += snprintf(buf + p, sizeof buf - p, " | pool wake %.1f us x%lld", 1e6 * pw / tps / (double)pwn, pwn);
            if (pjn) p += snprintf(buf + p, sizeof buf - p, ", join wait %.1f us x%lld", 1e6 * pj / tps / (double)pjn, pjn);
            long long ov[LPA_OVL_N]; long long ov_sum = 0;
            for (int o = 0; o < LPA_OVL_N; o++) { ov[o] = __atomic_exchange_n(&s_lp_ovl[w].ovl[o], 0, __ATOMIC_RELAXED); ov_sum += ov[o]; }
            if (ov_sum > 0) {
                p += snprintf(buf + p, sizeof buf - p, " | ovls:");
                for (int k = 0; k < 4; k++) {
                    int bi = -1; long long bv = 0;
                    for (int o = 0; o < LPA_OVL_N; o++) if (ov[o] > bv) { bv = ov[o]; bi = o; }
                    if (bi < 0 || bv * 100 < ov_sum) break;
                    if (bi < 32) p += snprintf(buf + p, sizeof buf - p, " %d=%.0f%%", 200 + bi, 100.0 * (double)bv / (double)ov_sum);
                    else         p += snprintf(buf + p, sizeof buf - p, " none=%.0f%%", 100.0 * (double)bv / (double)ov_sum);
                    ov[bi] = 0;
                }
            }
            unsigned ipc = __atomic_exchange_n(&s_lp_wid[w].ipc, 0, __ATOMIC_RELAXED);
            int iovl = __atomic_exchange_n(&s_lp_wid[w].iovl, 0, __ATOMIC_RELAXED);
            if (ipc) p += snprintf(buf + p, sizeof buf - p, " | ipc=ovl%d:0x%05X", iovl, ipc);
            fprintf(stderr, "%s (ab %d)\n", buf, g_ab_mask);
        }
        lc_report();   /* v147 */
        lcpu_report(); /* v221A */
        s_lp_win_ns = ns; s_lp_win_tsc = tsc;
    }
    __atomic_store_n(&s_lp_rep_busy, 0, __ATOMIC_RELEASE);
}
/* v98f: the per-helper timing (two rdtsc around every channel op / DMA / atomic / interpreter
 * call, plus the GETLLAR re-poll compare) cost ~8% of a w6/w10 lane run at 30-50M helper calls per
 * 10 s. Run totals (runs, busy, lane time, taskwait share) stay exact on every run; the helper
 * breakdown is taken on 1 run in LANEPROF_SAMPLE (default 8, per thread) and scaled by that factor.
 * LANEPROF_SAMPLE=1 = every run (v96a behaviour, also forced in PS3_AB phase 1). The re-poll %
 * then compares against the lane's previous SAMPLED GETLLAR of a line. */
static SPU_THREAD_LOCAL unsigned t_lp_ctr;
static SPU_THREAD_LOCAL long long t_lp_w;   /* weight of the current run's helper sums (0 = not sampled) */
static __attribute__((noinline)) int spu_lp_detail_this_run(void)
{
    static int k = -1;
    if (k < 0) { const char* e = getenv("LANEPROF_SAMPLE"); int v = e ? atoi(e) : 8; if (v < 1) v = 1; if (v > 1024) v = 1024;
        k = v; fprintf(stderr, "[LANEPROF] v98f helper timing on 1 of %d runs per thread (LANEPROF_SAMPLE; PS3_AB phase 1 = every run)\n", k); }
    extern volatile int g_ab_mask;
    int kk = (g_ab_mask & 1) ? 1 : k;
    if (kk == 1) return 1;
    if ((kk & (kk - 1)) == 0) return ((++t_lp_ctr & (unsigned)(kk - 1)) == 0) ? kk : 0;
    if ((++t_lp_ctr % (unsigned)kk) == 0) return kk;
    return 0;
}
/* Fold one finished policy-module run (ticks t0..now) into this thread's sums. */
static __attribute__((noinline)) void lp_run_done(uint32_t wid, unsigned long long t0, int busy, int tw, int res_ovl)
{
    (void)res_ovl;
    unsigned long long now = __rdtsc(), d = now - t0;
    const uint32_t wi = wid & 15;
    long long* a = t_lpa[wi];
    a[LPA_TOT] += (long long)d; a[LPA_RUNS]++;
    if (tw) a[LPA_TW] += (long long)d;
    const long long w = t_lp_w;   /* v98f sampling weight */
    if (w) {
        a[LPA_LLAR] += (long long)g_spu_lp.llar * w;
        a[LPA_LLREP] += (long long)g_spu_lp.llar_rep * w;
        for (int c = 0; c < LP_NCAT; c++) {
            a[c] += (long long)g_spu_lp.t[c] * w;
            t_lpa_n[wi][c] += (long long)g_spu_lp.n[c] * w;
        }
    }
    if (busy) {
        a[LPA_BUSYT] += (long long)d; a[LPA_BUSY]++;
        if (w) {
            if (g_spu_lp.ovl_t0) {
                int slot = (g_spu_lp.ovl_cur >= 200 && g_spu_lp.ovl_cur < 232) ? (g_spu_lp.ovl_cur - 200) : 32;
                g_spu_lp.ovl_t[slot] += now - g_spu_lp.ovl_t0;
            }
            for (int o = 0; o < LPA_OVL_N; o++) if (g_spu_lp.ovl_t[o]) t_lpa_ovl[wi][o] += (long long)g_spu_lp.ovl_t[o] * w;
        }
    }
    if (g_spu_lp.last_interp_pc) {
        __atomic_store_n(&s_lp_wid[wi].ipc, g_spu_lp.last_interp_pc, __ATOMIC_RELAXED);
        __atomic_store_n(&s_lp_wid[wi].iovl, g_spu_lp.last_interp_ovl, __ATOMIC_RELAXED);
    }
    t_lpa_dirty = 1;
    if (now >= t_lpa_next) {
        t_lpa_next = now + 100000000ull;   /* ~25-50 ms at 2-4 GHz */
        lp_flush();
        if (now >= s_lp_next_chk) { s_lp_next_chk = now + 400000000ull; lp_report(now); }
    }
}

extern int spu_run_with_halt(void (*)(spu_context*), spu_context*);

/* Counters the intercepts in spu_channels.c maintain for the CURRENT run
 * (single writer per run; reads are diagnostic). */
/* Thread-local since 2026-10-04: several SPURS kernel threads per instance
 * (SPURS_WKL_THREADS) run policy modules concurrently; each reads its own run's
 * counts right after the run. */
#ifndef SPU_PM_TLS
#ifdef _MSC_VER
#define SPU_PM_TLS __declspec(thread)
#else
#define SPU_PM_TLS _Thread_local
#endif
#endif
SPU_PM_TLS volatile unsigned g_spurs_pm_polls = 0;   /* selectWorkload calls this run */
SPU_PM_TLS volatile unsigned g_spurs_pm_exited = 0;  /* set when exitToKernel was taken */
/* v31: one-shot hook called on the FIRST selectWorkload poll of a run (= the module
 * found work). cellSpurs.c arms it for rotate-mode runs of SPURS_PAR_LANES workloads so
 * the other lanes start helping while this lane drains the batch. */
SPU_PM_TLS void (*g_spurs_pm_poll_hook)(void) = 0;
volatile unsigned g_wws_batch_gets = 0;   /* loadCommands (LS 0xC00) fetch count, spu_dma.h */

/* v31d stall breaker: per (wid, lane) "start fresh on the next run" requests from the
 * SPURS kernel (cellSpurs.c). A fresh context = the same reset a workload-data change
 * does (zeroed LS, PM image reloaded, full attach->claim cycle; SPURS_PM_FRESH=1 ran
 * every dispatch that way). */
/* Cache-line isolated per (wid, lane) persistent PM slot: eliminates cross-lane and
 * cross-workload false sharing and avoids dirtying the line on steady-state re-entry.
 * Eight slots per workload (six valid lanes) make the per-dispatch slot lookup a
 * shift/mask instead of a multiply by 6. */
typedef struct {
    _Alignas(64) spu_context* volatile ctx;
    volatile uint64_t data;
    volatile unsigned char force_fresh;
    volatile unsigned char lc_active;   /* LANECONC per-lane flag (plain byte store, zero LOCK XADD) */
    uint32_t stack_slot;      /* cached lqa $1,<slot> from PM prologue (0xFFFFFFFF = none) */
    uint32_t stack_prologue;
    /* Register-cached twin of the PM entry, keyed by source fn and the rc A/B
     * bit (g_ab_mask & 1). The PM entry is fixed for a lane, so this avoids a
     * spu_rc_select call + hash probe on every dispatch. */
    spu_lifted_entry_fn rc_entry_src;
    spu_lifted_entry_fn rc_entry_sel;
    int rc_entry_bit;
} SpursPmLaneSlot;
static SpursPmLaneSlot s_pm_lanes[16][8];

void spurs_pm_force_fresh(uint32_t wid)
{
    if (wid < 16) for (int i = 0; i < 6; i++) __atomic_store_n(&s_pm_lanes[wid][i].force_fresh, 1, __ATOMIC_RELEASE);
}

/* v31h: hang-dump view of every lane's persistent PM context of one workload. */
void spurs_pm_dump_lanes(uint32_t wid)
{
    if (wid >= 16) return;
    for (int l = 0; l < 6; l++) {
        spu_context* c = __atomic_load_n(&s_pm_lanes[wid][l].ctx, __ATOMIC_ACQUIRE);
        if (!c) continue;
        fprintf(stderr, "[lanes] w%u lane %d ctx=%p data=0x%llX pc=0x%05X status=0x%X\n", wid, l, (void*)c,
                (unsigned long long)s_pm_lanes[wid][l].data, (unsigned)c->pc, (unsigned)c->status);
        for (uint32_t o = 0x1260; o < 0x1300; o += 32) {
            fprintf(stderr, "[lanes]   LS %05X:", o);
            for (int w = 0; w < 8; w++) {
                const uint8_t* p = c->ls + o + w * 4;
                fprintf(stderr, " %02X%02X%02X%02X", p[0], p[1], p[2], p[3]);
            }
            fprintf(stderr, "\n");
        }
        { const uint8_t* p = c->ls + 0x14B0;
          fprintf(stderr, "[lanes]   LS 014B0:");
          for (int w = 0; w < 8; w++) fprintf(stderr, " %02X%02X%02X%02X", p[w*4], p[w*4+1], p[w*4+2], p[w*4+3]);
          fprintf(stderr, "\n"); }
    }
}

/* v103B [FREEZE-SPURS]: one compact entry per lane of a workload for the F8 dump: pc, status, the data the
 * context was last run with, and the WWS job pipeline words (LS 0x12A0 loadJobState / 0x12C0 nextLoad /
 * 0x12D0 load / 0x12E0 run / 0x12F0 store, first word of each quad) + the cached queue line head (0x14B0). */
void spurs_pm_lane_brief(uint32_t wid, char* b, int cap)
{
    int p = 0;
    if (!b || cap < 2) return;
    b[0] = 0;
    if (wid >= 16) return;
    for (int l = 0; l < 6 && p < cap - 160; l++) {
        spu_context* c = __atomic_load_n(&s_pm_lanes[wid][l].ctx, __ATOMIC_ACQUIRE);
        if (!c) continue;
        const uint8_t* ls = *(const uint8_t* volatile*)&c->ls;
        if (!ls) continue;   /* lane being reset right now (memset + init) */
        #define LW(o) ((unsigned)ls[(o)] << 24 | (unsigned)ls[(o)+1] << 16 | (unsigned)ls[(o)+2] << 8 | (unsigned)ls[(o)+3])
        p += snprintf(b + p, (size_t)(cap - p), " | l%d pc %05X st %X data %llX ff %u pipe %08X %08X %08X %08X %08X q %08X %08X",
                      l, (unsigned)c->pc, (unsigned)c->status, (unsigned long long)s_pm_lanes[wid][l].data,
                      (unsigned)s_pm_lanes[wid][l].force_fresh, LW(0x12A0), LW(0x12C0), LW(0x12D0), LW(0x12E0), LW(0x12F0), LW(0x14B0), LW(0x14B4));
        #undef LW
    }
}

extern uint8_t* vm_base;
extern unsigned long long ps3_ms_now(void);
extern volatile unsigned g_spu_putllc_sync_hit;
extern uint32_t g_barrier_sync_watch;
extern uint32_t g_pm_flow_buf[];
extern volatile unsigned g_pm_flow_n;
extern void* volatile g_pm_flow_ctx;
extern void spurs_pm_flow_watchdog_start(void);
extern int spurs_runwatch_begin(void* ctx, unsigned wid, unsigned sn);
extern void spurs_runwatch_end(void* ctx);
extern unsigned spu_recent_pcs(uint32_t*, unsigned);
extern int w6tl_wid;
extern void w6tl_run(int lane, unsigned long long t0, int busy);

static __attribute__((noinline, cold)) void pm_log_new_policy_ctx(const void* ctx,
                                                                  uint32_t wid,
                                                                  uint32_t spu_num)
{
    fprintf(stderr, "[spu-ctx] new POLICY context %p wid=%u spu_num=%u\n",
            ctx, wid, spu_num);
}

static __attribute__((noinline, cold)) void pm_log_data_change(uint32_t wid,
                                                               uint32_t spu_num,
                                                               uint64_t old_data,
                                                               uint64_t new_data)
{
    static int _n = 0;
    if ((_n < 400 && _n++ < 400))
        fprintf(stderr, "[spurs-pm] wid=%u spu=%u workload data changed "
                "0x%llX -> 0x%llX: fresh PM context\n", wid, spu_num,
                (unsigned long long)old_data, (unsigned long long)new_data);
}

static __attribute__((noinline, cold)) void pm_log_stack(uint32_t slot, uint32_t sp,
                                                         uint32_t r1, uint32_t prologue)
{
    fprintf(stderr, "[spurs-pm] PM stack from LS 0x%05X: r1=0x%05X (reg %08X) "
            "(prologue at 0x%05X)\n", slot, sp, r1, prologue);
}

static __attribute__((noinline, cold)) void pm_log_run(unsigned long runno,
                                                       uint32_t wid,
                                                       uint64_t wkl_data,
                                                       uint32_t spurs_ea,
                                                       int image_id,
                                                       uint32_t pm_size)
{
    fprintf(stderr, "[spurs-pm] RUN#%lu wid=%u data=0x%llX spurs=0x%08X image=%d "
            "entry=0xA00 size=%u\n", runno, wid, (unsigned long long)wkl_data,
            spurs_ea, image_id, pm_size);
    fflush(stderr);
}

static __attribute__((noinline, cold)) void pm_flow_arm(spu_context* ctx,
                                                        uint32_t wid, uint32_t spu_num)
{
    g_pm_flow_n = 0; g_pm_flow_ctx = ctx;
    (void)ps3_ms_now();
    { static int _a = 0; if ((_a < 8 && _a++ < 8)) {
        fprintf(stderr, "[pm-flow] ARM wid=%u spu=%u (watch=0x%08X)\n",
                wid, spu_num, g_barrier_sync_watch); fflush(stderr); } }
    /* Watchdog: the traced run has been observed to HANG the jobmanager
     * kernel thread (the claim run never returns -> no later dispatch can
     * report). A detached thread dumps the partial trail after 5s; the
     * trail's LAST pc names the looping lifted function. */
    { static int s_wd_started = 0;
      if (!s_wd_started) { s_wd_started = 1;
        spurs_pm_flow_watchdog_start(); } }
}

static __attribute__((noinline, cold)) uint32_t pm_pipe_before(const spu_context* ctx)
{
    const uint8_t* L = ctx->ls;
    return ((uint32_t)L[0x12A2] << 8) | (uint32_t)L[0x12A3];
}

static __attribute__((noinline, cold)) int pm_late_begin(uint32_t wid,
                                                         uint64_t wkl_data,
                                                         uint8_t row[32])
{
    if (s_late_wid < 0 || (int)wid == s_late_wid) {
        if (ps3_ms_now() - s_late_t0 >= (unsigned long long)s_late * 1000ull) {
            memcpy(row, vm_base + (uint32_t)wkl_data + 0x40, 32);
            return 1;
        }
    }
    return 0;
}

static __attribute__((noinline, cold)) void pm_late_post(const spu_context* ctx,
                                                         uint64_t wkl_data,
                                                         const uint8_t row_before[32],
                                                         int first, int pm_halted,
                                                         uint32_t wid, uint32_t spu_num,
                                                         uint32_t claim_before,
                                                         uint32_t batch_before)
{
    const uint8_t* a = vm_base + (uint32_t)wkl_data + 0x40;
    const uint8_t* b = row_before;
    const uint8_t* L = ctx->ls;
    /* Only log INTERESTING runs (row changed, row non-idle, pipeline busy,
     * claimed/staged something, or didn't exit to kernel) + a heartbeat
     * every 4096 idle runs; cap 300 lines. */
    static const uint8_t idle_row[16] = {0,0,0,0,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF};
    static volatile long s_late_idle, s_late_log;
    int interesting = memcmp(a, b, 32) != 0 || (first && memcmp(a, idle_row, 16) != 0) ||
        L[0x12E0] != 0xFF || L[0x12D0] != 0xFF || L[0x12F0] != 0xFF ||
        g_spu_putllc_sync_hit != claim_before || g_wws_batch_gets != batch_before ||
        ((uint32_t)ctx->pc & SPU_LS_MASK) != SPURS_PM_EXIT_TO_KERNEL_LS || ctx->list_stall_stat;
    if (!interesting && (__atomic_add_fetch(&s_late_idle, 1, __ATOMIC_RELAXED) & 4095) != 1)
        return;
    if (__atomic_add_fetch(&s_late_log, 1, __ATOMIC_RELAXED) > 300)
        return;
    #define W(p,o) (((uint32_t)(p)[(o)]<<24)|((uint32_t)(p)[(o)+1]<<16)|((uint32_t)(p)[(o)+2]<<8)|(p)[(o)+3])
    fprintf(stderr, "[wws-late] t=%llu wid=%u spu=%u first=%d halted=%d pc=0x%05X status=0x%X ev=0x%X/0x%X ie=%d "
            "stallmask=0x%X stallstat=0x%X | row0 %08X %08X %08X %08X -> %08X %08X %08X %08X"
            " | row1 %08X %08X -> %08X %08X | loadState=%08X nextLoad=%08X loadJob=%08X runJob=%08X storeJob=%08X\n",
            (unsigned long long)(ps3_ms_now() - s_late_t0), wid, spu_num, first, pm_halted, (uint32_t)ctx->pc & SPU_LS_MASK, ctx->status,
            ctx->event_status, ctx->event_mask, ctx->int_enable,
            ctx->list_stall_mask, ctx->list_stall_stat,
            W(b,0), W(b,4), W(b,8), W(b,12), W(a,0), W(a,4), W(a,8), W(a,12),
            W(b,16), W(b,20), W(a,16), W(a,20),
            W(L,0x12A0), W(L,0x12C0), W(L,0x12D0), W(L,0x12E0), W(L,0x12F0));
    #undef W
    fflush(stderr);
}

static __attribute__((noinline, cold)) void pm_diag_bad_end(const spu_context* ctx,
                                                            int pm_halted,
                                                            uint32_t spu_num)
{
    uint32_t r[32]; unsigned n = spu_recent_pcs(r, 32);
    static volatile long s_pe;
    if (__atomic_add_fetch(&s_pe, 1, __ATOMIC_RELAXED) <= 64) {
        fprintf(stderr, "[pm-end] lane %u ctx=%p halted=%d status=0x%X pc=0x%05X lr=0x%05X r3=0x%08X depth=%u recent:",
                spu_num, (const void*)ctx, pm_halted, ctx->status, (uint32_t)ctx->pc & SPU_LS_MASK,
                ctx->gpr[0]._u32[0] & SPU_LS_MASK, ctx->gpr[3]._u32[0], ctx->host_depth);
        for (unsigned k = 0; k < n; k++) fprintf(stderr, " %05X", r[k]);
        fprintf(stderr, "\n"); fflush(stderr);
    }
}

static __attribute__((noinline, cold)) void pm_log_claim(const spu_context* ctx,
                                                         uint32_t wid, uint32_t spu_num,
                                                         int first, uint32_t claim_before,
                                                         uint32_t batch_before)
{
    unsigned claims = g_spu_putllc_sync_hit - claim_before;
    unsigned stages = g_wws_batch_gets - batch_before;
    if (!(claims || stages)) return;
    static unsigned s_cl = 0;
    if (!(s_cl < 64 && s_cl++ < 64)) return;
    const uint8_t* L = ctx->ls;
    #define W(o)  ((L[(o)]<<24)|(L[(o)+1]<<16)|(L[(o)+2]<<8)|L[(o)+3])
    fprintf(stderr, "[pm-claim] wid=%u spu=%u first=%d claims=%u stages=%u%s halt_pc=0x%05X "
            "nextLoad=0x%X loadJob=0x%X runJob=0x%X storeJob=0x%X q13F0=%08X q14E0=%08X\n",
            wid, spu_num, first, claims, stages,
            (claims && !stages) ? " <-- CLAIM EATEN" : "",
            ctx->pc & SPU_LS_MASK,
            W(0x12C0), W(0x12D0), W(0x12E0), W(0x12F0),
            W(0x13F0), W(0x14E0));
    fflush(stderr);
    #undef W
}

static __attribute__((noinline, cold)) void pm_log_pipe(const spu_context* ctx,
                                                        uint32_t wid, int first,
                                                        uint32_t st_before)
{
    /* PER-WID cap: a shared cap gets exhausted by idle wid=0/1 before the
     * jobmanager (wid=12) ever runs in a long/good run. Give each wid its
     * own budget so wid=12's pipeline is always captured. */
    static unsigned long s_pn_wid[16] = {0};
    unsigned long s_pn = ++s_pn_wid[wid & 15];
    if (s_pn >= 300) return;
    const uint8_t* L = ctx->ls;
    #define HW(o) ((L[(o)+2]<<8)|L[(o)+3])
    #define W(o)  ((L[(o)]<<24)|(L[(o)+1]<<16)|(L[(o)+2]<<8)|L[(o)+3])
    fprintf(stderr, "[pm-pipe] wid=%u run#%lu first=%d halt_pc=0x%05X "
            "loadState=%u->%u nextLoad=0x%X loadJob=0x%X runJob=0x%X storeJob=0x%X "
            "lastStore=0x%X\n",
            wid, s_pn, first, ctx->pc & SPU_LS_MASK,
            st_before, HW(0x12A0), W(0x12C0), W(0x12D0), W(0x12E0),
            W(0x12F0), W(0x1300));
    /* WHY-NO-JOB1 probe: AllocateJob (via TryChangeFreeToLoadJob) stores
     * its result at g_WwsJob_jobHeader(0x1420) + g_WwsJob_jobIndex(0x1410).
     * jobHeader low-hword: 0=none(PPU hasn't published)/1=exists/3=nop.
     * Also dump the joblist header in RAM (eaWorkLoad@0x13F0) to see the
     * PPU-published numJobs + claimed jobIndex -- decides whether the PM
     * stops because the header is unpublished (PPU-side) or because our
     * load path bails after claiming. */
    {
        uint32_t eaWL = W(0x13F0);
        fprintf(stderr, "         jobIndex=0x%X jobHeader=0x%08X(cmd=%u) eaWL=0x%08X\n",
                W(0x1410), W(0x1420), HW(0x1420), eaWL);
        /* Dump the joblist header region eaWL+0x00..0x9F so we can see the
         * ticket/counter rows AND where the PPU actually wrote the job
         * headers (ref AllocateJob reads eaWL+0x20; oracle layout puts
         * jobHeaders at +0x80). If +0x20 is 0 but +0x80 has 0x00xx0001
         * entries, our AllocateJob reads the WRONG offset. */
        if (vm_base && eaWL) {
            for (uint32_t o = 0; o < 0xA0; o += 0x10) {
                const uint8_t* r = vm_base + eaWL + o;
                #define RW(i) ((r[i]<<24)|(r[i+1]<<16)|(r[i+2]<<8)|r[i+3])
                fprintf(stderr, "         jl+%02X: %08X %08X %08X %08X\n",
                        o, RW(0), RW(4), RW(8), RW(12));
                #undef RW
            }
        }
    }
    fflush(stderr);
    #undef HW
    #undef W
}

static __attribute__((noinline, cold)) void pm_flow_dump(const spu_context* ctx,
                                                         uint32_t wid,
                                                         unsigned putllc_before)
{
    g_pm_flow_ctx = 0;
    static int s_dumps = 0;
    /* Only dump once the PPU is actually spinning on a job barrier
     * (g_barrier_sync_watch armed by the barrier probe): boot-time idle
     * runs also PUTLLC (queue-check protocol) and would burn the cap. */
    /* Only dump runs that actually had a JOB STAGED. A boot-time idle run
     * has empty loadCommands(0xC00)/bufferSetArray(0xDF0) and its trail says
     * nothing about the Load->Run gate -- with SPURS_PM_FLOW_ALL tracing
     * every run, the dump budget was being spent entirely on idle runs. */
    int has_job = 0;
    for (uint32_t _i = 0xDF0; _i < 0xE10 && !has_job; _i++)
        if (ctx->ls[_i]) has_job = 1;
    for (uint32_t _i = 0xC00; _i < 0xC60 && !has_job; _i++)
        if (ctx->ls[_i]) has_job = 1;
    if (!has_job || s_dumps >= 6) return;
    s_dumps++;
    unsigned n = g_pm_flow_n; if (n > 8192) n = 8192;
    fprintf(stderr, "[pm-flow] dump#%d wid=%u %u transfers (sync-PUTLLC delta %u):",
            s_dumps, wid, n, g_spu_putllc_sync_hit - putllc_before);
    uint32_t last = 0xFFFFFFFFu; unsigned rep = 0;
    for (unsigned i = 0; i < n; i++) {
        uint32_t pc = g_pm_flow_buf[i] & SPU_LS_MASK;
        if (pc == last) { rep++; continue; }
        if (rep) { fprintf(stderr, "*%u", rep + 1); rep = 0; }
        fprintf(stderr, "%s%05X", (i % 16) ? " " : "\n  ", pc);
        last = pc;
    }
    if (rep) fprintf(stderr, "*%u", rep + 1);
    fprintf(stderr, "\n");
    /* Pipeline LS state right after this traced run: same regions the
     * hung-run watchdog dumps -- shows what the 5 type-1 passes built
     * (records/ring) and why the type-2 loads never dispatch. */
    { static const struct { uint32_t a, len; const char* tag; } R[] = {
          { 0xC00, 0x60, "cmds" }, { 0xDF0, 0x40, "rec" },
          { 0xEB0, 0x60, "ring" }, { 0x11B0, 0x20, "mark" },
          { 0x1270, 0x20, "busy" }, { 0x12A0, 0x10, "st12A0" },
          { 0x12C0, 0x40, "state" } };
      for (unsigned r = 0; r < sizeof R / sizeof R[0]; r++) {
          fprintf(stderr, "[pm-ls] %-6s 0x%04X:", R[r].tag, R[r].a);
          for (uint32_t o = 0; o < R[r].len; o += 4) {
              if (o && (o & 15) == 0) fprintf(stderr, " |");
              fprintf(stderr, " %02X%02X%02X%02X",
                      ctx->ls[R[r].a+o], ctx->ls[R[r].a+o+1],
                      ctx->ls[R[r].a+o+2], ctx->ls[R[r].a+o+3]);
          }
          fprintf(stderr, "\n");
      } }
    fflush(stderr);
}

static __attribute__((noinline, cold)) void pm_log_end(const spu_context* ctx, uint32_t wid)
{
    fprintf(stderr, "[spurs-pm] END wid=%u status=0x%X pc=0x%05X polls=%u exited=%u\n",
            wid, ctx->status, ctx->pc, g_spurs_pm_polls, g_spurs_pm_exited);
    fflush(stderr);
}

/* Per-run diagnostic state lives in one small block filled/consumed by cold
 * out-of-line helpers, so a normal dispatch never carries the trace variables
 * in registers or inline the SPURS_PM_* probe logic. */
typedef struct {
    int      log_this, tracing, pipe_this, late_this, runwatched;
    uint32_t putllc_before, batch_before, claim_before, st_before;
    uint8_t  late_row_before[32];
} PmDiagState;

static __attribute__((noinline, cold)) void pm_diag_begin(
    PmDiagState* d, uint32_t pm_cfg, spu_context* ctx, uint32_t wid,
    uint64_t wkl_data, uint32_t spurs_ea, int image_id, uint32_t pm_size,
    uint32_t spu_num)
{
    d->log_this = d->tracing = d->pipe_this = d->late_this = d->runwatched = 0;
    d->putllc_before = d->st_before = 0;
    /* RUN/END tracing: thousands of policy dispatches per second made these
     * unconditional fprintf+fflush pairs a real fraction of movie playback.
     * Default off; SPURS_PM_TRACE=1 restores them (first 64 + every 4096th
     * so an enabled trace can't flood either). */
    static unsigned long s_runs = 0;
    if ((pm_cfg & PM_CFG_TRACE) != 0) {
        const unsigned long runno = ++s_runs;
        d->log_this = (runno <= 64 || (runno & 0xFFF) == 0);
        if (d->log_this)
            pm_log_run(runno, wid, wkl_data, spurs_ea, image_id, pm_size);
    }

    /* SPURS_PM_FLOW=1: capture this run's cross-function transfer trail
     * (drain hook in spu_drain.c) and dump it IF the run performed a PUTLLC
     * (= a queue claim). Only spu_num 0 is traced (concurrent lanes would
     * interleave the buffer). Trace ONLY the stalled queue's own runs:
     * wkl_data == the sync EA the PPU barrier/ticket probes armed, unless
     * SPURS_PM_FLOW_ALL=1 traces every spu_num-0 run unconditionally. */
    const int s_flow = (pm_cfg & PM_CFG_FLOW) != 0;
    if (s_flow) d->putllc_before = g_spu_putllc_sync_hit;
    const int s_flow_all = (pm_cfg & PM_CFG_FLOW_ALL) != 0;
    d->tracing = (s_flow && spu_num == 0 && g_pm_flow_ctx == 0 &&
                  (s_flow_all ||
                   (g_barrier_sync_watch &&
                    (uint32_t)wkl_data == g_barrier_sync_watch)));
    if (d->tracing)
        pm_flow_arm(ctx, wid, spu_num);

    /* SPURS_PM_PIPE=1: trace how the WWS job PIPELINE state evolves across
     * kernel dispatches (jobmanager is wid=12). */
    const int s_pipe = (pm_cfg & PM_CFG_PIPE) != 0;
    d->pipe_this = s_pipe && spu_num == 0;
    if (d->pipe_this)
        d->st_before = pm_pipe_before(ctx);

    /* SPURS_PM_CLAIMLOG=1: per-run claim-vs-stage summary for BOTH lanes. */
    d->batch_before = g_wws_batch_gets;
    d->claim_before = g_spu_putllc_sync_hit;

    /* WWS_LATE=<sec>[:<wid>]: after <sec> seconds, log interesting runs
     * with the workload's job-list sync row before/after and LS pipeline
     * state. For hangs that only start late (inFamous ~30 s in). */
    if ((pm_cfg & PM_CFG_LATE) != 0)
        d->late_this = pm_late_begin(wid, wkl_data, d->late_row_before);

    /* WWS_RUNWATCH=<ms>: sample a PM run that has not returned. */
    if ((pm_cfg & PM_CFG_RUNWATCH) != 0)
        d->runwatched = spurs_runwatch_begin(ctx, wid, spu_num);
}

static __attribute__((noinline, cold)) void pm_diag_after_run(
    const PmDiagState* d, spu_context* ctx, uint32_t wid, uint32_t spu_num,
    int first, int pm_halted, uint64_t wkl_data)
{
    if (d->runwatched) spurs_runwatch_end(ctx);
    if (d->late_this)
        pm_late_post(ctx, wkl_data, d->late_row_before, first, pm_halted, wid, spu_num,
                     d->claim_before, d->batch_before);
}

static __attribute__((noinline, cold)) void pm_diag_finish(
    const PmDiagState* d, uint32_t pm_cfg, const spu_context* ctx, uint32_t wid,
    uint32_t spu_num, int first)
{
    if ((pm_cfg & PM_CFG_CLAIMLOG) != 0)
        pm_log_claim(ctx, wid, spu_num, first, d->claim_before, d->batch_before);
    if (d->pipe_this)
        pm_log_pipe(ctx, wid, first, d->st_before);
    if (d->tracing)
        pm_flow_dump(ctx, wid, d->putllc_before);
    if (d->log_this)
        pm_log_end(ctx, wid);
}

/* LANEPROF/LANECONC/LANECPU per-run bookkeeping state and cold helpers.
 * The opt-in profiler is off by default; keeping its TLS save slot in one
 * block and all setup/teardown out of line leaves the normal dispatch lean. */
typedef struct {
    spu_laneprof_tls   saved;
    unsigned long long t0;
    unsigned long long lcpu_c0, lcpu_t0;
    int                lcpu_cpu0;
    int                w;
    int                nested;
    int                tw;
    int                lc_tracked;
    unsigned char      lc_prev;
} PmProfState;

static __attribute__((noinline, cold)) void pm_prof_begin(
    PmProfState* st, const spu_context* ctx, uint32_t wid, SpursPmLaneSlot* pms)
{
    extern volatile long g_spurs_ppu_tw;   /* cellSpurs.c: > 0 while the PPU spins in a CTaskMgr wait */
    st->tw = g_spurs_ppu_tw > 0;
    st->lcpu_c0 = 0; st->lcpu_t0 = 0; st->lcpu_cpu0 = -1;
    st->lc_prev = 0; st->lc_tracked = 0;
    st->nested = g_spu_lp.on != 0;
    if (__builtin_expect(st->nested, 0)) st->saved = g_spu_lp;
    st->w = spu_lp_detail_this_run();
    if (st->w) {
        memset(&g_spu_lp, 0, sizeof g_spu_lp);
        g_spu_lp.on = 1;
        st->t0 = __rdtsc();
        g_spu_lp.ovl_cur = ctx->resident_ovl;
        g_spu_lp.ovl_t0 = st->t0;
    } else {
        g_spu_lp.on = 0;
        g_spu_lp.last_interp_pc = 0;
        st->t0 = __rdtsc();
    }
    lc_start();
    if (__builtin_expect(__atomic_load_n(&s_lc_on, __ATOMIC_RELAXED) == 1, 1)) {
        const long wbit = 1L << (wid & 15);
        if (__builtin_expect(!(__atomic_load_n(&s_lc_seen, __ATOMIC_RELAXED) & wbit), 0))
            __atomic_fetch_or(&s_lc_seen, wbit, __ATOMIC_RELAXED);
        st->lc_prev = pms->lc_active;
        __atomic_store_n(&pms->lc_active, (unsigned char)1u, __ATOMIC_RELAXED);
        st->lc_tracked = 1;
    }
}

static __attribute__((noinline, cold)) void pm_prof_lcpu_begin(PmProfState* st)
{
    if (lcpu_on()) lcpu_begin(&st->lcpu_c0, &st->lcpu_t0, &st->lcpu_cpu0);
}

static __attribute__((noinline, cold)) void pm_prof_lcpu_end(PmProfState* st, uint32_t wid)
{
    if (st->lcpu_t0)
        lcpu_end(wid, g_spurs_pm_polls != 0, st->lcpu_c0, st->lcpu_t0, st->lcpu_cpu0);
}

static __attribute__((noinline, cold)) void pm_prof_end(
    PmProfState* st, spu_context* ctx, uint32_t wid, SpursPmLaneSlot* pms)
{
    if (st->lc_tracked) __atomic_store_n(&pms->lc_active, st->lc_prev, __ATOMIC_RELAXED);
    g_spu_lp.on = 0;
    t_lp_w = st->w;
    lp_run_done(wid, st->t0, g_spurs_pm_polls != 0, st->tw, ctx->resident_ovl);
    if (__builtin_expect(st->nested, 0)) g_spu_lp = st->saved;
}

int spu_run_policy_module(spu_lifted_entry_fn entry, int image_id,
                          const uint8_t* pm_host, uint32_t pm_size,
                          uint64_t wkl_data, uint32_t wid, uint32_t spurs_ea,
                          uint32_t spu_num)
{
    if (!entry || !pm_host || !pm_size || pm_size > SPU_LS_SIZE - 0xA00)
        return -1;

    /* PERSISTENT context per (workload, virtual SPU): a real policy module
     * stays RESIDENT on its SPU -- its LS carries continuation state between
     * scheduling quanta (the wwsjob PM caches the last-seen queue line at LS
     * 0x14B0 and its staging rings at 0x12xx; a freshly zeroed context every
     * dispatch made it treat every re-entry as first contact and it could
     * never progress its claim/stage pipeline). Image + context init happen
     * once; re-entries keep LS and only refresh the entry registers and the
     * (possibly game-updated) kernel-context fields. */
    enum { SPURS_PM_MAX_WKL = 16 };
    if (wid >= SPURS_PM_MAX_WKL || spu_num >= 6) return -1;
    SpursPmLaneSlot* pms = &s_pm_lanes[wid][spu_num];
    spu_context* ctx = pms->ctx;
    int first = 0;
    const uint32_t pm_cfg = pm_cfg_get();
    const int s_fresh = (pm_cfg & PM_CFG_FRESH) != 0;
    if (__builtin_expect(!ctx, 0)) {
        ctx = (spu_context*)malloc(sizeof(spu_context));
        if (!ctx) return -1;
        first = 1;
        __atomic_store_n(&pms->force_fresh, 0, __ATOMIC_RELEASE);   /* v102: a brand-new context is fresh; a pending request (AddWorkload) must not reset it again on the next run */
        if (__builtin_expect((pm_cfg & PM_CFG_CTX_LOG) != 0, 0))
            pm_log_new_policy_ctx(ctx, wid, spu_num);
        spu_context_init(ctx, 0);
        __atomic_store_n(&pms->ctx, ctx, __ATOMIC_RELEASE);
        if (pms->data != wkl_data) pms->data = wkl_data;
    } else {
        const uint64_t old_data = pms->data;
        const int data_changed = old_data != wkl_data;
        if (__builtin_expect(__atomic_load_n(&pms->force_fresh, __ATOMIC_ACQUIRE) != 0, 0)) {
            __atomic_store_n(&pms->force_fresh, 0, __ATOMIC_RELEASE);
            first = 1;
            spu_context_init(ctx, 0);
        } else if (__builtin_expect(s_fresh || data_changed, 0)) {
            if (!s_fresh)
                pm_log_data_change(wid, spu_num, old_data, wkl_data);
            first = 1;
            spu_context_init(ctx, 0);
        }
        if (__builtin_expect(data_changed, 0)) pms->data = wkl_data;
    }
    ctx->image_id    = image_id;
    ctx->policy_mode = 1;

    /* PM image at its load base (first entry only -- LS persists). */
    uint8_t* const ls = ctx->ls;
    if (__builtin_expect(first, 0)) {
        memcpy(ls + 0xA00, pm_host, pm_size);
        /* Cache the entry prologue's `lqa $1, <slot>` stack slot once per PM load. */
        uint32_t slot = 0xFFFFFFFFu, prologue = 0;
        for (uint32_t a = 0xA00; a < 0xA20; a += 4) {
            uint32_t w = spu__ls_rd32(ls + a);
            if ((w >> 23) == 0x061 && (w & 0x7F) == 1) {   /* lqa $1, i16<<2 */
                slot = (((w >> 7) & 0xFFFF) << 2) & 0x3FFF0;
                prologue = a;
                break;
            }
        }
        pms->stack_slot = slot;
        pms->stack_prologue = prologue;
    }

    /* SpursKernelContext at LS 0x100 (fields big-endian, like all guest data). */
    /* wklCurrentAddr is a 64-BIT pointer (vm::bcptr<void,u64>), so it occupies
     * 0x1D0..0x1D7 and everything after it sits 4 bytes higher than a u32 would
     * put it. Writing it as a u32 shifted the whole tail of the struct:
     * exitToKernelAddr landed on selectWorkloadAddr's slot and selectWorkloadAddr
     * fell off into moduleId, leaving 0x1E4 zero. The wwsjob PM reads both --
     * `lqa $2,0x1e0; bisl $0,$2` at LS 0x3588 calls exitToKernel, and
     * `lqa $7,0x1e0; rotqbyi $6,$7,4; bisl $0,$6` at LS 0x35A0 calls
     * selectWorkload -- so it called our exit intercept for every poll and
     * branched to 0 for every select. It also tests wklCurrentId (0x1DC) against
     * 1, which only reads sensibly at the correct offset. */
    /* The ten fields are contiguous (0x1C0..0x1E7): write them straight to
     * LS as five big-endian 64-bit words (one byte swap + store each). */
    { uint8_t* const kc = ls + 0x1C0;
      ls_wr_be64(kc + 0x00, spurs_ea);          /* spurs EA u64 ptr        */
      ls_wr_be64(kc + 0x08, ((uint64_t)spu_num << 32) | 8u);  /* spuNum | dmaTagId */
      ls_wr_be64(kc + 0x10, 0xA00u);            /* wklCurrentAddr hi=0, lo=0xA00 */
      ls_wr_be64(kc + 0x18, ((uint64_t)wid << 32) | wid);     /* wklCurrentUniqueId | Id */
      ls_wr_be64(kc + 0x20, ((uint64_t)SPURS_PM_EXIT_TO_KERNEL_LS << 32) |
                            (uint64_t)SPURS_PM_SELECT_WORKLOAD_LS);
    }

    /* Entry registers per cellSpursModuleEntry. */
    ctx->gpr[0]._u32[0] = SPURS_PM_EXIT_TO_KERNEL_LS;  /* return-to-kernel link */
    /* ...the PM prologue normally establishes r1, not the kernel. Its real
     * entry is LS 0xA00, whose prologue is `lqa $1,<stack slot>; ai $2,$1,32;
     * il $5,0; stqd $2,0($1); stqd $5,0x10($1); stqd $5,0x20($1); br <main>`.
     * The lifted entry is <main> (0x2BF0), so that prologue never ran and the
     * PM -- and every job it calls -- ran on 0x3FFB0, i.e. INSIDE the interrupt
     * handler's register save area (0x3FA00..0x3FFF0: stub at 0x3FEC0, r76-r79
     * at 0x3FE80). Each stall-notify interrupt taken while a job ran overwrote
     * the job's stack frames (inFamous BatchJobList: garbage buffer pointers,
     * output written over its own command stream, `stop 0` trap). Emulate the
     * prologue: find `lqa $1,X` in the first 8 words of the PM and take its
     * stack from LS X (inFamous: 0x1540 -> 0x3F990). SPURS_PM_STACK=0 restores
     * 0x3FFB0. */
    {   const uint32_t slot = pms->stack_slot;
        const uint32_t prologue = pms->stack_prologue;
        int have_stack = 0;
        if ((pm_cfg & PM_CFG_STACK) && slot != 0xFFFFFFFFu) {
            const u128 quad = spu_ls_read128(ctx, slot);
            const uint32_t sp = quad._u32[0] & 0x3FFF0u;
            if (sp >= 0x10000u && sp < 0x3FFF0u) {
                have_stack = 1;
                ctx->gpr[1] = quad;                     /* BE LS quad -> host register layout */
                /* The prologue's three stqd stores: backchain quad at sp
                 * (each word + 32), then two zero quads. Write them straight
                 * to LS instead of through a stack staging buffer; the
                 * backchain goes out as one big-endian quad store. */
                uint8_t* const sp_ls = ls + sp;
                u128 bk = quad;
                bk._u32[0] += 32u;
                bk._u32[1] += 32u;
                bk._u32[2] += 32u;
                bk._u32[3] += 32u;
                spu__ls_st128(sp_ls, bk);
                memset(sp_ls + 16, 0, 32);
                static int s_stack_log_n = 0;
                if (__builtin_expect(s_stack_log_n < 2, 0) && s_stack_log_n++ < 2)
                    pm_log_stack(slot, sp, ctx->gpr[1]._u32[0], prologue);
            }
        }
        if (!have_stack)
            ctx->gpr[1]._u32[0] = 0x3FFB0;              /* stack (PM reloads its own) */
    }
    ctx->gpr[3]._u32[0] = 0x100;                       /* context */
    /* r4 layout is LO-WORD-IN-PREFERRED, not a big-endian u64: verified
     * against the authentic wwsjob PM bytes (entry 0x2BF0 `stqa r4,0x14E0`,
     * attach 0x2720 `brz r4`/`wrch MFC_EAL, r4` -- it treats r4's PREFERRED
     * WORD as the 32-bit queue EA, and `shlqbyi r4,4`'s next word as the aux
     * half). Passing {hi,lo} put 0 in the preferred slot, so the queue attach
     * early-returned on every run: tickets got claimed via the shifted copy
     * but the job-list header never DMA'd in, and the PM wedged forever in
     * its staged-job wait (LBP's post-intro loading freeze). */
    /* ...and the CLAIM path reads the EA from the shlqbyi(r4,4) copy (LS
     * 0x13F0, via func_3038 -> 2418), i.e. r4's SECOND word. Both word 0
     * (attach) and word 1 (claim) must carry the 32-bit EA; the hi half
     * rides in words 2-3. */
    /* 2026-10-04 (inFamous): the REAL kernel passes the 64-bit workload arg in
     * r4's preferred DOUBLEWORD (RPCS3 spursKernelDispatchWorkload:
     * gpr[4]._u64[1] = arg), i.e. word0 = arg>>32, word1 = arg & 0xFFFFFFFF.
     * The wwsjob PM's word-0 path (0x2C38 -> 0x2720) is an OPTIONAL per-SPU
     * audit/stat attach: it is skipped (`biz r4`) when the hi word is 0, which
     * it is for every 32-bit EA. With the EA in word 0 the PM treated the job
     * list header as an audit header and on EVERY PM entry PUT two quads to
     * hdr + 0x40 + 16*(spuNum + hdr[0x20]) -- for BatchJobList (hdr[0x20]=0xF)
     * that is 0x48C001B0..0x48C001FF, i.e. INSIDE job list 1. The PM then
     * walked list 1 past its end (row1 = 22) and list 2 never completed:
     * the ~30 s loading-screen/black-screen stall. The claim path reads
     * word 1 (shlqbyi r4,4 -> LS 0x13F0) and is unaffected.
     * SPURS_PM_R4_LEGACY=1 restores the old {lo,lo,hi,hi} layout (it was
     * introduced for LBP; re-test LBP with the real layout before relying on it).
     * Both layouts share word1 == lo; word0/2/3 are selected branchlessly so the
     * disabled (default) path has no unpredictable cold branch. */
    {   const int legacy = (pm_cfg & PM_CFG_R4_LEGACY) != 0;
        const uint32_t lo = (uint32_t)wkl_data;
        const uint32_t hi = (uint32_t)(wkl_data >> 32);
        const uint32_t w03 = legacy ? hi : 0u;
        ctx->gpr[4]._u32[0] = legacy ? lo : hi;        /* attach reads word0  */
        ctx->gpr[4]._u32[1] = lo;                      /* claim reads word1   */
        ctx->gpr[4]._u32[2] = w03;
        ctx->gpr[4]._u32[3] = w03;
    }
    ctx->gpr[5]._u32[0] = 0;                           /* poll status */

    g_spurs_pm_polls  = 0;
    g_spurs_pm_exited = 0;

    /* Every env-driven run probe (trace, flow, pipe, claimlog, late, runwatch)
     * is cold. One gate keeps a normal dispatch down to a single not-taken
     * branch; the probe setup/teardown lives in out-of-line helpers. */
    const int s_any_diag =
        (pm_cfg & (PM_CFG_DIAG_MASK | PM_CFG_RUNWATCH)) != 0;
    PmDiagState diag;
    if (__builtin_expect(s_any_diag, 0))
        pm_diag_begin(&diag, pm_cfg, ctx, wid, wkl_data, spurs_ea, image_id,
                      pm_size, spu_num);
    { extern spu_lifted_entry_fn spu_rc_select(spu_lifted_entry_fn f);   /* v95: register-cached twin */
      extern volatile int g_ab_mask;
      const int rc_bit = g_ab_mask & 1;
      if (pms->rc_entry_src != entry || pms->rc_entry_bit != rc_bit) {
          pms->rc_entry_sel = spu_rc_select(entry);
          pms->rc_entry_src = entry;
          pms->rc_entry_bit = rc_bit;
      }
      entry = pms->rc_entry_sel; }
    /* v96a [LANEPROF]: time this run and the helpers inside it (nest-safe).
     * Only save/restore the ~432B TLS struct when nested, and only zero it on sampled runs. */
    PmProfState lp_state;
    const int lp_on = (pm_cfg & PM_CFG_LANEPROF) != 0;
    if (__builtin_expect(lp_on, 0))
        pm_prof_begin(&lp_state, ctx, wid, pms);
    void (*const prof_ph)(int) = g_prof_spu_wid_hook;                               /* v147 PS3_PROF_WID: loaded once per run */
    if (prof_ph) prof_ph((int)wid);
    if (__builtin_expect(lp_on, 0))
        pm_prof_lcpu_begin(&lp_state);
    /* v246 W6TL diagnostic */
    const unsigned long long w6tl_t0 = ((int)wid == w6tl_wid) ? w6tl_qpc() : 0;
    const int pm_halted = spu_run_with_halt(entry, ctx);
    if (w6tl_t0) w6tl_run((int)spu_num, w6tl_t0, g_spurs_pm_polls != 0);
    if (__builtin_expect(lp_on, 0))
        pm_prof_lcpu_end(&lp_state, wid);
    if (prof_ph) prof_ph(-1);
    if (__builtin_expect(lp_on, 0))
        pm_prof_end(&lp_state, ctx, wid, pms);
    if (__builtin_expect(s_any_diag, 0))
        pm_diag_after_run(&diag, ctx, wid, spu_num, first, pm_halted, wkl_data);
    /* A lane's run should only end through exitToKernel. Anything else strands
     * the jobs it had claimed (GH3's once-per-~10-songs freeze): say how. */
    if (__builtin_expect(((uint32_t)ctx->pc & SPU_LS_MASK) != SPURS_PM_EXIT_TO_KERNEL_LS, 0))
        pm_diag_bad_end(ctx, pm_halted, spu_num);
    if (__builtin_expect(s_any_diag, 0))
        pm_diag_finish(&diag, pm_cfg, ctx, wid, spu_num, first);

    return g_spurs_pm_exited ? 0 : -2;
}

/* ---------------------------------------------------------------------------
 * Real taskset-policy probe (Option 2, A/B vs spurs_pm_build_context).
 *
 * Runs the REAL lifted SPURS taskset policy (tsp_spu_func_00000A00, extracted
 * from libsre vaddr 0x23680) far enough to build the SpursTasksetContext at LS
 * 0x2700, then copies that region out for comparison against the C reimpl. The
 * policy's raw bytes (its data tables at LS 0x27B0-0x2840, read via lqr) come
 * from the embedded array so there is no dependency on libsre's guest load
 * address. The policy will eventually `bi` to the selected task's entry (an
 * address in the task image's LS range, unregistered under image id 100) and
 * halt as branch-to-0 -- by then LS 0x2700 holds the authentic context.
 *
 * image_id 100 is reserved for the policy's own indirect-branch table (the
 * lifted policy registers its 130 funcs there via tsp_spu_recomp_register()
 * under spu_begin_image(100)).  Returns the SPU status at halt.
 * ------------------------------------------------------------------------- */
extern const unsigned char g_taskset_policy_bytes[];
extern const unsigned g_taskset_policy_size;
extern void tsp_spu_func_00000A00(spu_context*);

/* pm-flow hang watchdog: dump the traced run's partial transfer trail + live
 * ctx state 5s after arm if the run hasn't returned (g_pm_flow_ctx still set).
 * Reads of the running ctx are racy by design -- diagnostic only. */
#ifdef _WIN32
#include <windows.h>
static DWORD WINAPI spurs_pm_flow_watchdog(LPVOID p)
{
    (void)p;
    extern uint32_t g_pm_flow_buf[]; extern volatile unsigned g_pm_flow_n;
    extern void* volatile g_pm_flow_ctx;
    Sleep(5000);
    spu_context* ctx = (spu_context*)g_pm_flow_ctx;
    if (!ctx) { fprintf(stderr, "[pm-flow] watchdog: run returned (no hang)\n"); return 0; }
    unsigned n = g_pm_flow_n; if (n > 8192) n = 8192;
    fprintf(stderr, "[pm-flow] HUNG-RUN PARTIAL: %u transfers, live pc=0x%05X "
            "LS12A0=%02X%02X LS12C0=%02X%02X LS12F0=%02X%02X%02X%02X LS1300=%02X%02X:",
            n, ctx->pc & SPU_LS_MASK,
            ctx->ls[0x12A0], ctx->ls[0x12A1],
            ctx->ls[0x12C0], ctx->ls[0x12C1],
            ctx->ls[0x12F0], ctx->ls[0x12F1], ctx->ls[0x12F2], ctx->ls[0x12F3],
            ctx->ls[0x1300], ctx->ls[0x1301]);
    /* Pipeline-state hex dump: batch commands (0xC00), per-slot records (0xDF0),
     * staging ring (0xEB0), FFFF markers (0x11B0), scheduler vars (0x1270-0x1340),
     * queue caches (0x13B0-0x1520). One shot -- everything the state-2 cycle's
     * stage decision reads, so the divergent condition can be hand-simulated. */
    { static const struct { uint32_t a, len; const char* tag; } R[] = {
          { 0xC00, 0x60, "cmds" }, { 0xDF0, 0x40, "rec" }, { 0xEB0, 0x40, "ring" },
          { 0x11B0, 0x20, "mark" }, { 0x1270, 0x40, "sched" }, { 0x12C0, 0x50, "state" },
          { 0x13B0, 0x30, "qvar" }, { 0x14A0, 0x30, "qcache" }, { 0x1440, 0x40, "batchrec" } };
      for (unsigned r = 0; r < sizeof R / sizeof R[0]; r++) {
          fprintf(stderr, "\n[pm-ls] %-8s 0x%04X:", R[r].tag, R[r].a);
          for (uint32_t o = 0; o < R[r].len; o += 4) {
              if (o && (o & 15) == 0) fprintf(stderr, " |");
              fprintf(stderr, " %02X%02X%02X%02X",
                      ctx->ls[R[r].a+o], ctx->ls[R[r].a+o+1],
                      ctx->ls[R[r].a+o+2], ctx->ls[R[r].a+o+3]);
          }
      }
      fprintf(stderr, "\n"); }
    uint32_t last = 0xFFFFFFFFu; unsigned rep = 0; unsigned col = 0;
    for (unsigned i = 0; i < n; i++) {
        uint32_t pc = g_pm_flow_buf[i] & SPU_LS_MASK;
        if (pc == last) { rep++; continue; }
        if (rep) { fprintf(stderr, "*%u", rep + 1); rep = 0; }
        fprintf(stderr, "%s%05X", (col++ % 16) ? " " : "\n  ", pc);
        last = pc;
    }
    if (rep) fprintf(stderr, "*%u", rep + 1);
    fprintf(stderr, "\n"); fflush(stderr);
    return 0;
}
void spurs_pm_flow_watchdog_start(void)
{
    HANDLE h = CreateThread(NULL, 0, spurs_pm_flow_watchdog, NULL, 0, NULL);
    if (h) CloseHandle(h);
}
#else
void spurs_pm_flow_watchdog_start(void) {}
#endif

int spurs_run_taskset_policy_probe(uint32_t taskset_ea, uint32_t taskid,
                                   uint32_t spurs_ea, uint64_t wkl_data,
                                   uint32_t wid, uint8_t* out_2700, uint32_t out_len)
{
    /* spu_context_init() memsets the whole context, so malloc avoids a
     * redundant full-size zero before the init. */
    spu_context* ctx = (spu_context*)malloc(sizeof(spu_context));
    if (!ctx) return -1;
    spu_context_init(ctx, 0);
    ctx->image_id    = 100;      /* policy's own indirect-branch table */
    ctx->policy_mode = 1;

    /* Policy module image at its load base LS 0xA00 (code + data tables). */
    /* size 0 = this port linked the default stub blob (spurs_policy_blob_weak.c),
     * i.e. it has no lifted taskset policy image -- don't run an empty LS. */
    if (!g_taskset_policy_size ||
        g_taskset_policy_size > SPU_LS_SIZE - 0xA00) { free(ctx); return -1; }
    memcpy(ctx->ls + 0xA00, g_taskset_policy_bytes, g_taskset_policy_size);

    /* SpursKernelContext at LS 0x100 (same layout as spu_run_policy_module). */
    uint8_t* ls = ctx->ls;
    { uint8_t* const kc = ls + 0x1C0;
      ls_wr_be64(kc + 0x00, spurs_ea);          /* spurs EA u64 ptr        */
      ls_wr_be64(kc + 0x08, 8u);                /* spuNum=0 | dmaTagId=8   */
      ls_wr_be64(kc + 0x10, 0xA00u);            /* wklCurrentAddr hi=0, lo=0xA00 */
      ls_wr_be64(kc + 0x18, ((uint64_t)wid << 32) | wid);     /* wklCurrentUniqueId | Id */
      ls_wr_be64(kc + 0x20, ((uint64_t)SPURS_PM_EXIT_TO_KERNEL_LS << 32) |
                            (uint64_t)SPURS_PM_SELECT_WORKLOAD_LS);
    }
    /* taskset EA also planted at the SpursKernelContext taskset slot the policy
     * reads for its taskset DMA (mirrors the cri-r4 injection at LS 0x27B8). */

    ctx->gpr[0]._u32[0] = SPURS_PM_EXIT_TO_KERNEL_LS;
    ctx->gpr[1]._u32[0] = 0x3FFB0;
    ctx->gpr[3]._u32[0] = 0x100;
    ctx->gpr[4]._u32[0] = (uint32_t)(wkl_data >> 32);
    ctx->gpr[4]._u32[1] = (uint32_t)wkl_data;
    ctx->gpr[5]._u32[0] = 0;

    g_spurs_pm_polls = 0; g_spurs_pm_exited = 0;
    { extern volatile int g_abx; extern SPU_THREAD_LOCAL int g_spu_bo_reset; if (g_abx & 0x80) g_spu_bo_reset = 1; }   /* v132 */

    fprintf(stderr, "[real-pm] RUN taskset=0x%08X task=%u spurs=0x%08X wkl=0x%llX wid=%u\n",
            taskset_ea, taskid, spurs_ea, (unsigned long long)wkl_data, wid);
    fflush(stderr);

    spu_run_with_halt(tsp_spu_func_00000A00, ctx);

    fprintf(stderr, "[real-pm] END status=0x%X pc=0x%05X polls=%u exited=%u\n",
            ctx->status, ctx->pc, g_spurs_pm_polls, g_spurs_pm_exited);
    fflush(stderr);

    if (out_2700 && out_len) {
        uint32_t n = out_len;
        if ((uint32_t)0x2700 + n > SPU_LS_SIZE) n = SPU_LS_SIZE - 0x2700;
        memcpy(out_2700, ctx->ls + 0x2700, n);
    }
    int st = (int)ctx->status;
    { extern void spu_coh_unregister(spu_context*); spu_coh_unregister(ctx); }
    free(ctx);
    return st;
}


/* ---- WWS_RUNWATCH: stuck policy-module run sampler ---- */
#ifdef _WIN32
#include <windows.h>
#else
#include "../platform/win32_compat.h"
#endif
#define RUNWATCH_N 16
static struct { void* volatile ctx; unsigned wid, sn; unsigned long long t0; int samples; } s_rw[RUNWATCH_N];
static unsigned long long s_rw_ms = 0;
static DWORD WINAPI spurs_runwatch_thread(LPVOID p)
{
    (void)p;
    extern unsigned long long ps3_ms_now(void);
    for (;;) {
        Sleep(1000);
        unsigned long long now = ps3_ms_now();
        for (int i = 0; i < RUNWATCH_N; i++) {
            spu_context* c = (spu_context*)s_rw[i].ctx;
            if (!c || now - s_rw[i].t0 < s_rw_ms || s_rw[i].samples >= 30) continue;
            s_rw[i].samples++;
            const uint8_t* L = c->ls;
            #define W(o) (((uint32_t)L[(o)]<<24)|((uint32_t)L[(o)+1]<<16)|((uint32_t)L[(o)+2]<<8)|L[(o)+3])
            fprintf(stderr, "[runwatch] wid=%u spu=%u stuck %llums: pc=0x%05X r0=0x%05X r3=%08X depth=%u status=0x%X "
                    "ev=0x%X/0x%X ie=%d srr0=0x%05X stallmask=0x%X stallstat=0x%X | loadState=%08X nextLoad=%08X "
                    "load=%08X run=%08X store=%08X LS0=%08X\n",
                    s_rw[i].wid, s_rw[i].sn, now - s_rw[i].t0, (uint32_t)c->pc & SPU_LS_MASK,
                    c->gpr[0]._u32[0] & SPU_LS_MASK, c->gpr[3]._u32[0], c->host_depth, c->status,
                    c->event_status, c->event_mask, c->int_enable, c->srr0 & SPU_LS_MASK,
                    c->list_stall_mask, c->list_stall_stat,
                    W(0x12A0), W(0x12C0), W(0x12D0), W(0x12E0), W(0x12F0), W(0));
            #undef W
            fflush(stderr);
        }
    }
    return 0;
}
int spurs_runwatch_begin(void* ctx, unsigned wid, unsigned sn)
{
    static int s_on = -1;
    if (s_on < 0) {
        const char* e = getenv("WWS_RUNWATCH");
        s_rw_ms = e ? strtoull(e, 0, 0) : 0;
        s_on = s_rw_ms ? 1 : 0;
        if (s_on) { HANDLE h = CreateThread(NULL, 0, spurs_runwatch_thread, NULL, 0, NULL); if (h) CloseHandle(h); }
    }
    if (!s_on) return 0;
    extern unsigned long long ps3_ms_now(void);
    for (int i = 0; i < RUNWATCH_N; i++)
        if (!s_rw[i].ctx) { s_rw[i].wid = wid; s_rw[i].sn = sn; s_rw[i].t0 = ps3_ms_now(); s_rw[i].samples = 0;
                            s_rw[i].ctx = ctx; return 1; }
    return 0;
}
void spurs_runwatch_end(void* ctx)
{
    for (int i = 0; i < RUNWATCH_N; i++) if (s_rw[i].ctx == ctx) { s_rw[i].ctx = 0; return; }
}

/* ---- v147 [LANECONC] sampler (see the declarations above lp_report) ---- */
extern volatile long g_tw_wid_n[17];   /* cellSpurs.c: open PPU task waits per waited wid ([16] = not attributed) */
static DWORD WINAPI lc_thread(LPVOID p)
{
    (void)p;
    int w16 = -1; { const char* e = getenv("TASKWAIT_W16_WID"); if (e && *e) w16 = atoi(e); }
    for (;;) {
        Sleep(1);
        const uint32_t seen = (uint32_t)__atomic_load_n(&s_lc_seen, __ATOMIC_RELAXED) & 0xFFFFu;
        for (uint32_t rem = seen; rem; ) {
            unsigned w = sp_ctz32(rem);
            rem &= rem - 1;
            long a = 0;
            for (int l = 0; l < 6; l++)
                a += __atomic_load_n(&s_pm_lanes[w][l].lc_active, __ATOMIC_RELAXED);
            if (a > 7) a = 7;
            const int waited = g_tw_wid_n[w] > 0 || ((int)w == w16 && g_tw_wid_n[16] > 0);
            __atomic_add_fetch(&s_lc_hist[w][waited][a], 1, __ATOMIC_RELAXED);
        }
    }
    return 0;
}
static __attribute__((noinline, cold)) void lc_start_slow(void)
{
    static volatile long s_once = 0;
    if (__atomic_exchange_n(&s_once, 1, __ATOMIC_ACQ_REL)) return;
    const char* e = getenv("LANECONC");
    if (e && *e == '0') { __atomic_store_n(&s_lc_on, 0, __ATOMIC_RELEASE); return; }
    HANDLE h = CreateThread(NULL, 0, lc_thread, NULL, 0, NULL);
    if (h) CloseHandle(h);
    __atomic_store_n(&s_lc_on, 1, __ATOMIC_RELEASE);
    fprintf(stderr, "[LANECONC] v147 lane concurrency sampler on (1 ms; LANECONC=0 off)\n");
}
static void lc_start(void)
{
    if (__builtin_expect(__atomic_load_n(&s_lc_on, __ATOMIC_ACQUIRE) >= 0, 1)) return;
    lc_start_slow();
}
static void lc_report(void)
{
    extern volatile int g_ab_mask; extern volatile int g_abx;
    for (int w = 0; w < 16; w++) {
        long long h[2][8], t[2] = { 0, 0 };
        for (int k = 0; k < 2; k++) for (int a = 0; a < 8; a++) { h[k][a] = __atomic_exchange_n(&s_lc_hist[w][k][a], 0, __ATOMIC_RELAXED); t[k] += h[k][a]; }
        if (t[0] + t[1] == 0) continue;
        char buf[512]; int p = 0;
        p += snprintf(buf + p, sizeof buf - p, "[LANECONC] w%d: PPU waits on it in %.1f%% of %lld samples -> lanes in a run", w,
                      100.0 * t[1] / (double)(t[0] + t[1]), t[0] + t[1]);
        for (int k = 1; k >= 0; k--) {
            if (k == 0) p += snprintf(buf + p, sizeof buf - p, " | not waited ->");
            if (!t[k]) { p += snprintf(buf + p, sizeof buf - p, " -"); continue; }
            double avg = 0; for (int a = 0; a < 8; a++) avg += (double)a * h[k][a];
            for (int a = 0; a < 6; a++) {
                long long v = h[k][a]; if (a == 5) for (int b = 6; b < 8; b++) v += h[k][b];
                p += snprintf(buf + p, sizeof buf - p, " %d%s:%.0f%%", a, a == 5 ? "+" : "", 100.0 * v / (double)t[k]);
            }
            p += snprintf(buf + p, sizeof buf - p, " (avg %.2f)", avg / (double)t[k]);
        }
        fprintf(stderr, "%s (ab %d abx 0x%02X)\n", buf, g_ab_mask, g_abx);
    }
}

/* ---- v221A [LANECPU] (see the declarations above lp_report) ---- */
static struct { _Alignas(64) volatile long long v[6]; } s_lcpu[16];   /* sampled busy runs, wall ticks, own cycles, runs started on an E-core, their wall, migrated */
#ifdef _WIN32
static unsigned char s_lcpu_cls[1024];     /* EfficiencyClass per (group * 64 + logical index) */
static unsigned char s_lcpu_pcls;          /* the P-core class (max); 0 everywhere on a non-hybrid CPU */
static SPU_THREAD_LOCAL unsigned t_lcpu_ctr;
#endif
static int lcpu_on(void)
{
#ifdef _WIN32
    static volatile long s_on = -1;
    if (__builtin_expect(s_on >= 0, 1)) return (int)s_on;
    const char* e = getenv("LANECPU");
    int on = (e && *e == '1') ? 1 : 0;
    if (on) {
        typedef BOOL (WINAPI *GSCSI)(PSYSTEM_CPU_SET_INFORMATION, ULONG, PULONG, HANDLE, ULONG);
        HMODULE k = GetModuleHandleA("kernel32.dll");
        GSCSI gs = k ? (GSCSI)GetProcAddress(k, "GetSystemCpuSetInformation") : NULL;
        ULONG len = 0;
        if (gs) gs(NULL, 0, &len, GetCurrentProcess(), 0);
        unsigned char* buf = (unsigned char*)malloc(len ? len : 1);
        if (gs && buf && gs((PSYSTEM_CPU_SET_INFORMATION)buf, len, &len, GetCurrentProcess(), 0)) {
            for (ULONG o = 0; o < len; ) {
                PSYSTEM_CPU_SET_INFORMATION c = (PSYSTEM_CPU_SET_INFORMATION)(buf + o);
                if (c->Type == CpuSetInformation) {
                    const unsigned idx = (unsigned)c->CpuSet.Group * 64u + c->CpuSet.LogicalProcessorIndex;
                    if (idx < 1024) s_lcpu_cls[idx] = c->CpuSet.EfficiencyClass;
                    if (c->CpuSet.EfficiencyClass > s_lcpu_pcls) s_lcpu_pcls = c->CpuSet.EfficiencyClass;
                }
                o += c->Size;
            }
        }
        free(buf);
    }
    if (__atomic_exchange_n(&s_on, on, __ATOMIC_ACQ_REL) < 0 && on)
        fprintf(stderr, "[LANECPU] v221A lane CPU placement sampler ON (1 of 16 runs; P-core efficiency class %u)\n", s_lcpu_pcls);
    return on;
#else
    return 0;
#endif
}
static void lcpu_begin(unsigned long long* c0, unsigned long long* t0, int* cpu0)
{
#ifdef _WIN32
    if ((++t_lcpu_ctr & 15u) != 0) return;
    ULONG64 c = 0; QueryThreadCycleTime(GetCurrentThread(), &c);
    PROCESSOR_NUMBER pn; GetCurrentProcessorNumberEx(&pn);
    *cpu0 = (int)((unsigned)pn.Group * 64u + pn.Number);
    *c0 = c; *t0 = __rdtsc();
#else
    (void)c0; (void)t0; (void)cpu0;
#endif
}
static void lcpu_end(uint32_t wid, int busy, unsigned long long c0, unsigned long long t0, int cpu0)
{
#ifdef _WIN32
    if (!busy) return;
    const unsigned long long t1 = __rdtsc();
    ULONG64 c1 = 0; QueryThreadCycleTime(GetCurrentThread(), &c1);
    PROCESSOR_NUMBER pn; GetCurrentProcessorNumberEx(&pn);
    const int cpu1 = (int)((unsigned)pn.Group * 64u + pn.Number);
    const long long wall = (long long)(t1 - t0), own = (long long)(c1 - c0);
    const int ecore = s_lcpu_pcls && cpu0 >= 0 && cpu0 < 1024 && s_lcpu_cls[cpu0] != s_lcpu_pcls;
    volatile long long* a = s_lcpu[wid & 15].v;
    __atomic_add_fetch(&a[0], 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&a[1], wall, __ATOMIC_RELAXED);
    __atomic_add_fetch(&a[2], own, __ATOMIC_RELAXED);
    if (ecore) { __atomic_add_fetch(&a[3], 1, __ATOMIC_RELAXED); __atomic_add_fetch(&a[4], wall, __ATOMIC_RELAXED); }
    if (cpu1 != cpu0) __atomic_add_fetch(&a[5], 1, __ATOMIC_RELAXED);
#else
    (void)wid; (void)busy; (void)c0; (void)t0; (void)cpu0;
#endif
}
static void lcpu_report(void)
{
    if (!lcpu_on()) return;
    extern volatile int g_abx;
    for (int w = 0; w < 16; w++) {
        long long v[6];
        for (int k = 0; k < 6; k++) v[k] = __atomic_exchange_n(&s_lcpu[w].v[k], 0, __ATOMIC_RELAXED);
        if (!v[0] || v[1] <= 0) continue;
        fprintf(stderr, "[LANECPU] w%d: %lld sampled busy runs, on-CPU %.1f%% of their wall time, started on an E-core %.1f%% (%.1f%% of the wall), moved CPU %.1f%% (abx 0x%X)\n",
                w, v[0], 100.0 * (double)v[2] / (double)v[1], 100.0 * (double)v[3] / (double)v[0],
                100.0 * (double)v[4] / (double)v[1], 100.0 * (double)v[5] / (double)v[0], (unsigned)g_abx);
    }
}

/* ---- v246 W6TL=<wid> (diagnostic, default off): timeline of the PPU's waits on ONE workload (meant for w6 = world
 * cull, ~15 % of the main thread idle in b1014). Records every policy-module run of that wid (lane, QPC start/end,
 * busy = it polled work) and every PPU task wait attributed to it (cellSpurs.c ps3_taskwait_end -> w6tl_wait). Every
 * 10 s prints [W6TL]: per wait third (early / middle / late) the share of wait time with 0..6 busy lanes, the delay from
 * wait start to the first busy run, the gap from the last busy run's end to the wait end, run lengths, plus a few
 * example timelines. Observation only: nothing about scheduling changes. */
#ifdef _WIN32
#include <windows.h>
#endif
int w6tl_wid = -2;   /* -2 = not initialised (first wait reads W6TL), -1 = off */
static double s_w6tl_us_per_tick = 0;
unsigned long long w6tl_qpc(void) { LARGE_INTEGER t; QueryPerformanceCounter(&t); return (unsigned long long)t.QuadPart; }
#define W6TL_RN 262144
#define W6TL_WN 8192
struct w6tl_run_ev { unsigned long long t0, t1; int lane, busy; };
static struct w6tl_run_ev s_w6tl_r[W6TL_RN];
static unsigned long long s_w6tl_w[W6TL_WN][2];
static volatile long s_w6tl_ri = 0, s_w6tl_wi = 0;
void w6tl_run(int lane, unsigned long long t0, int busy)
{
    const long i = __atomic_fetch_add(&s_w6tl_ri, 1, __ATOMIC_RELAXED) & (W6TL_RN - 1);
    s_w6tl_r[i].t1 = w6tl_qpc(); s_w6tl_r[i].lane = lane; s_w6tl_r[i].busy = busy; s_w6tl_r[i].t0 = t0;
}
static void w6tl_report(void)
{
    static long r_done = 0, w_done = 0;
    long r1 = s_w6tl_ri, w1 = s_w6tl_wi, r0 = r_done, w0 = w_done;
    if (r1 - r0 > W6TL_RN - 1024) r0 = r1 - (W6TL_RN - 1024);
    if (w1 - w0 > W6TL_WN - 16) w0 = w1 - (W6TL_WN - 16);
    r_done = r1; w_done = w1;
    if (r1 <= r0 || w1 <= w0) return;
    const double k = s_w6tl_us_per_tick; const unsigned long long m = (unsigned long long)(20000.0 / k);   /* runs are logged at their END: scan 20 ms past the wait */
    double third[3][8] = {{0}}, tot_us = 0, first_sum = 0, tail_sum = 0, busy_us = 0; long nw = 0, nfirst = 0, nbusy = 0, nlong = 0;
    long hist[6] = {0}; static const double lim[5] = {300, 1000, 2000, 4000, 8000};
    int shown = 0;
    /* runs are roughly time-ordered in the ring; for each wait scan a window of runs around it */
    long rs = r0;
    for (long wi = w0; wi < w1; wi++) {
        const unsigned long long a = s_w6tl_w[wi & (W6TL_WN - 1)][0], b = s_w6tl_w[wi & (W6TL_WN - 1)][1];
        if (b <= a) continue;
        const double wus = (double)(b - a) * k;
        int hb = 0; while (hb < 5 && wus >= lim[hb]) hb++; hist[hb]++;
        if (wus < 100.0) continue;
        nw++; tot_us += wus; if (wus >= 1000.0) nlong++;
        /* advance rs to the first run that could overlap (runs end after a - 20 ms) */
        while (rs < r1 && s_w6tl_r[rs & (W6TL_RN - 1)].t1 + (unsigned long long)(20000.0 / k) < a) rs++;
        /* sweep: sample the wait at 64 points per third, count busy lanes at each point */
        unsigned long long fb = 0, lb = 0;
        for (int t = 0; t < 3; t++) for (int s = 0; s < 64; s++) {
            const unsigned long long x = a + (unsigned long long)(((double)(b - a)) * ((t * 64 + s) + 0.5) / 192.0);
            int busy = 0; unsigned lanes = 0;
            for (long i = rs; i < r1; i++) { const struct w6tl_run_ev* e = &s_w6tl_r[i & (W6TL_RN - 1)];
                if (e->t0 > b + m) break;
                if (e->t0 > b) continue;
                if (e->busy && e->t0 <= x && e->t1 >= x && !((lanes >> (e->lane & 31)) & 1)) { lanes |= 1u << (e->lane & 31); busy++; } }
            if (busy > 7) busy = 7;
            third[t][busy] += wus / 192.0;
        }
        for (long i = rs; i < r1; i++) { const struct w6tl_run_ev* e = &s_w6tl_r[i & (W6TL_RN - 1)];
            if (e->t0 > b + m) break;
            if (e->t0 > b) continue;
            if (!e->busy || e->t1 < a) continue;
            if (!fb || e->t0 < fb) fb = e->t0;
            if (e->t1 > lb) lb = e->t1;
            busy_us += (double)(e->t1 - e->t0) * k; nbusy++; }
        if (fb) { first_sum += fb > a ? (double)(fb - a) * k : 0; tail_sum += b > lb ? (double)(b - lb) * k : 0; nfirst++; }
        if (shown < 3 && wus >= 1500.0) {
            char line[2048]; int lp = snprintf(line, sizeof line, "[W6TL] example wait %.0f us:", wus);
            for (long i = rs; i < r1 && lp < (int)sizeof line - 48; i++) { const struct w6tl_run_ev* e = &s_w6tl_r[i & (W6TL_RN - 1)];
                if (e->t0 > b + m) break;
                if (e->t0 > b) continue;
                if (!e->busy || e->t1 < a) continue;
                lp += snprintf(line + lp, sizeof line - lp, " L%d %.0f..%.0f", e->lane, ((double)e->t0 - (double)a) * k, ((double)e->t1 - (double)a) * k); }
            fprintf(stderr, "%s\n", line); shown++;
        }
    }
    if (!nw) return;
    fprintf(stderr, "[W6TL] w%d 10s: %ld waits >= 100 us = %.0f ms (%ld >= 1 ms; all waits <0.3/<1/<2/<4/<8/>=8 ms: %ld/%ld/%ld/%ld/%ld/%ld) | "
            "first busy run starts %.0f us after the wait starts, last busy run ends %.0f us before the wait ends (avg) | "
            "busy runs %ld, avg %.0f us\n", w6tl_wid, nw, tot_us / 1000.0, nlong, hist[0], hist[1], hist[2], hist[3], hist[4], hist[5],
            nfirst ? first_sum / nfirst : 0.0, nfirst ? tail_sum / nfirst : 0.0, nbusy, nbusy ? busy_us / nbusy : 0.0);
    static const char* nm[3] = { "early", "middle", "late" };
    for (int t = 0; t < 3; t++) { double s3 = 0; for (int b2 = 0; b2 < 8; b2++) s3 += third[t][b2]; if (s3 <= 0) continue;
        fprintf(stderr, "[W6TL]   %-6s third of the waits (%.0f ms): busy lanes 0:%.0f%% 1:%.0f%% 2:%.0f%% 3:%.0f%% 4:%.0f%% 5:%.0f%% 6+:%.0f%%\n",
                nm[t], s3 / 1000.0, 100 * third[t][0] / s3, 100 * third[t][1] / s3, 100 * third[t][2] / s3, 100 * third[t][3] / s3,
                100 * third[t][4] / s3, 100 * third[t][5] / s3, 100 * (third[t][6] + third[t][7]) / s3); }
}
void w6tl_wait(int wid, long long dur_us)
{
    if (__builtin_expect(w6tl_wid == -2, 0)) {
        LARGE_INTEGER f; QueryPerformanceFrequency(&f); s_w6tl_us_per_tick = 1e6 / (double)f.QuadPart;
        const char* e = getenv("W6TL"); w6tl_wid = (e && *e) ? atoi(e) : -1;
        if (w6tl_wid >= 0) fprintf(stderr, "[W6TL] v246 wait timeline for wid %d on (diagnostic)\n", w6tl_wid);
    }
    if (w6tl_wid < 0) return;
    static unsigned long long s_last = 0;
    const unsigned long long now = w6tl_qpc();
    if (wid == w6tl_wid && dur_us > 0) {
        const long i = __atomic_fetch_add(&s_w6tl_wi, 1, __ATOMIC_RELAXED) & (W6TL_WN - 1);
        s_w6tl_w[i][0] = now - (unsigned long long)((double)dur_us / s_w6tl_us_per_tick); s_w6tl_w[i][1] = now;
    }
    if (!s_last) s_last = now;
    else if ((double)(now - s_last) * s_w6tl_us_per_tick >= 10e6) { s_last = now; w6tl_report(); }
}
