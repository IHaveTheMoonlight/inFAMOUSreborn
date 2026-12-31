/* SPU_DRAIN trampoline model -- runtime state + stub hooks (faithful-adopt).
 *
 * Milestone 1 lands the execution-model plumbing; the per-transfer hooks
 * (lockstep gate, flight recorder, SPURS task-launch) are inert stubs here and
 * gain real bodies in their own milestones. Keeping them as real out-of-line
 * functions (not macros) means the SPU_DRAIN/SPU_RET call sites are already in
 * place -- later milestones only replace the bodies. */
#include "../../libs/video/rsx_getenv_cache.h"   /* cached getenv(): SPU hot paths called getenv per PM run (2026-10-04) */
#define SPU_DRAIN_IMPL 1   /* v176: no inline spu_drain_call macro in its own TU */
#include "spu_context.h"
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include "spu_fastjmp.h"   /* v157 non-unwinding jump pair (defined in spu_channels.c) */

/* Pass 10: explicit vector GPR save/restore copy (2048 B = 128 x u128).
 * clang emitted a libc memcpy call for the save in spu_take_interrupt and the
 * restore in spu_irq_regs_restore_slow; gcc emitted a 256-iteration rep movsq.
 * A fixed-size vector block copy avoids the call and keeps both directions
 * on the same hardware-agnostic SIMD path (AVX2, baseline SSE2/x86-64,
 * ARM64 NEON, portable memcpy fallback). */
#if defined(__AVX2__)
#  include <immintrin.h>
#elif defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86)
#  include <emmintrin.h>
#endif
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#  include <arm_neon.h>
#  define SPU_DRAIN_NEON 1
#else
#  define SPU_DRAIN_NEON 0
#endif

#define SPU_DRAIN_GPR_BYTES (128u * 16u)
#if defined(__clang__)
#  define SPU_DRAIN_NO_UNROLL _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
#  define SPU_DRAIN_NO_UNROLL _Pragma("GCC unroll 1")
#else
#  define SPU_DRAIN_NO_UNROLL
#endif
static inline __attribute__((always_inline)) void spu_drain_copy_gpr(
    void* __restrict dst, const void* __restrict src)
{
    uint8_t* d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
#if defined(__AVX2__)
    SPU_DRAIN_NO_UNROLL
    for (uint32_t off = 0u; off < SPU_DRAIN_GPR_BYTES; off += 256u) {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(const void*)(s + off +   0u));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(const void*)(s + off +  32u));
        __m256i v2 = _mm256_loadu_si256((const __m256i*)(const void*)(s + off +  64u));
        __m256i v3 = _mm256_loadu_si256((const __m256i*)(const void*)(s + off +  96u));
        __m256i v4 = _mm256_loadu_si256((const __m256i*)(const void*)(s + off + 128u));
        __m256i v5 = _mm256_loadu_si256((const __m256i*)(const void*)(s + off + 160u));
        __m256i v6 = _mm256_loadu_si256((const __m256i*)(const void*)(s + off + 192u));
        __m256i v7 = _mm256_loadu_si256((const __m256i*)(const void*)(s + off + 224u));
        _mm256_storeu_si256((__m256i*)(void*)(d + off +   0u), v0);
        _mm256_storeu_si256((__m256i*)(void*)(d + off +  32u), v1);
        _mm256_storeu_si256((__m256i*)(void*)(d + off +  64u), v2);
        _mm256_storeu_si256((__m256i*)(void*)(d + off +  96u), v3);
        _mm256_storeu_si256((__m256i*)(void*)(d + off + 128u), v4);
        _mm256_storeu_si256((__m256i*)(void*)(d + off + 160u), v5);
        _mm256_storeu_si256((__m256i*)(void*)(d + off + 192u), v6);
        _mm256_storeu_si256((__m256i*)(void*)(d + off + 224u), v7);
    }
#elif SPU_DRAIN_NEON
    SPU_DRAIN_NO_UNROLL
    for (uint32_t off = 0u; off < SPU_DRAIN_GPR_BYTES; off += 128u) {
        uint8x16_t v0 = vld1q_u8(s + off +   0u);
        uint8x16_t v1 = vld1q_u8(s + off +  16u);
        uint8x16_t v2 = vld1q_u8(s + off +  32u);
        uint8x16_t v3 = vld1q_u8(s + off +  48u);
        uint8x16_t v4 = vld1q_u8(s + off +  64u);
        uint8x16_t v5 = vld1q_u8(s + off +  80u);
        uint8x16_t v6 = vld1q_u8(s + off +  96u);
        uint8x16_t v7 = vld1q_u8(s + off + 112u);
        vst1q_u8(d + off +   0u, v0);
        vst1q_u8(d + off +  16u, v1);
        vst1q_u8(d + off +  32u, v2);
        vst1q_u8(d + off +  48u, v3);
        vst1q_u8(d + off +  64u, v4);
        vst1q_u8(d + off +  80u, v5);
        vst1q_u8(d + off +  96u, v6);
        vst1q_u8(d + off + 112u, v7);
    }
#elif defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86)
    SPU_DRAIN_NO_UNROLL
    for (uint32_t off = 0u; off < SPU_DRAIN_GPR_BYTES; off += 128u) {
        __m128i v0 = _mm_loadu_si128((const __m128i*)(const void*)(s + off +   0u));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(const void*)(s + off +  16u));
        __m128i v2 = _mm_loadu_si128((const __m128i*)(const void*)(s + off +  32u));
        __m128i v3 = _mm_loadu_si128((const __m128i*)(const void*)(s + off +  48u));
        __m128i v4 = _mm_loadu_si128((const __m128i*)(const void*)(s + off +  64u));
        __m128i v5 = _mm_loadu_si128((const __m128i*)(const void*)(s + off +  80u));
        __m128i v6 = _mm_loadu_si128((const __m128i*)(const void*)(s + off +  96u));
        __m128i v7 = _mm_loadu_si128((const __m128i*)(const void*)(s + off + 112u));
        _mm_storeu_si128((__m128i*)(void*)(d + off +   0u), v0);
        _mm_storeu_si128((__m128i*)(void*)(d + off +  16u), v1);
        _mm_storeu_si128((__m128i*)(void*)(d + off +  32u), v2);
        _mm_storeu_si128((__m128i*)(void*)(d + off +  48u), v3);
        _mm_storeu_si128((__m128i*)(void*)(d + off +  64u), v4);
        _mm_storeu_si128((__m128i*)(void*)(d + off +  80u), v5);
        _mm_storeu_si128((__m128i*)(void*)(d + off +  96u), v6);
        _mm_storeu_si128((__m128i*)(void*)(d + off + 112u), v7);
    }
#else
    memcpy(dst, src, SPU_DRAIN_GPR_BYTES);
#endif
}

/* v157 SPU_FAST_IRQJMP (default 1; 0 = CRT setjmp/longjmp): an iret that completes deeper than the frame
 * that took the interrupt longjmps back to that frame. The CRT longjmp on clang-cl/Win64 is an SEH unwind
 * (RtlUnwindEx over every host frame in between); nothing there needs unwinding (same reasoning as the
 * halt pad, spu_channels.c). Uses spu_fj_set/spu_fj_jump instead. Mode is fixed per armed frame. */
extern int spu_fastjmp_ok(void);
#if SPU_HAVE_FASTJMP
static int s_fast_irqjmp = -1;
static __attribute__((noinline, cold)) void spu_log_fast_irqjmp(int v)
{
    fprintf(stderr, "[spu] v157 fast irq-frame jump (no SEH unwind per deep iret): %s (SPU_FAST_IRQJMP=0 off)\n",
            v ? "ON" : "off");
}
static int spu_fast_irqjmp(void)
{
    int v = __atomic_load_n(&s_fast_irqjmp, __ATOMIC_RELAXED);
    if (__builtin_expect(v >= 0, 1)) return v;
    const char* e = getenv("SPU_FAST_IRQJMP");
    v = (e && *e == '0') ? 0 : 1;
    if (v && !spu_fastjmp_ok()) v = 0;
    spu_log_fast_irqjmp(v);
    __atomic_store_n(&s_fast_irqjmp, v, __ATOMIC_RELAXED);
    return v;
}
#endif

/* Shared cached SPU_IRQTRACE gate (three cold diagnostic sites used to keep
 * separate non-atomic one-time statics). */
static int s_irqtrace = -1;
static inline int spu_irqtrace_on(void)
{
    int v = __atomic_load_n(&s_irqtrace, __ATOMIC_RELAXED);
    if (__builtin_expect(v < 0, 0)) {
        v = getenv("SPU_IRQTRACE") ? 1 : 0;
        __atomic_store_n(&s_irqtrace, v, __ATOMIC_RELAXED);
    }
    return v;
}

/* See spu_context.h `irq_frame`. */
typedef struct spu_irq_frame {
    union { jmp_buf env; spu_fjbuf fj; };   /* v157: fj when `fast` (same 256 bytes on Win64) */
    int                   fast;
    struct spu_irq_frame* prev;
    uint32_t              depth;
    int                   image_id;
} spu_irq_frame;

/* Live-frame registry (per host thread). An armed spu_irq_frame lives on the
 * stack of the spu_drain_call loop that armed it; when that loop is left by a
 * longjmp (halt, stack-reset restart, an outer iret unwind) no code runs to
 * disarm it, and ctx->irq_frame can be left pointing at dead stack. A later
 * iret then longjmp'd into that stale jmp_buf -- random host-stack corruption
 * (inFamous: the MFC claim lock left write-locked with no owner, both SPURS
 * kernel threads deadlocked, intro froze ~1 run in 4). Every armed frame is
 * registered here; longjmp landing sites truncate the registry; an iret only
 * unwinds to a frame that is still registered. */
enum { SPU_IRQ_LIVE_MAX = 64 };
static SPU_THREAD_LOCAL spu_irq_frame* g_irq_live[SPU_IRQ_LIVE_MAX];
SPU_THREAD_LOCAL int g_irq_live_n;   /* v176: read by the inline drain fast path (spu_context.h) */
static int spu_irq_live_find(const spu_irq_frame* f)
{
    for (int i = g_irq_live_n - 1; i >= 0; i--) if (g_irq_live[i] == f) return i;
    return -1;
}
int  spu_irq_live_mark(void)       { return g_irq_live_n; }
void spu_irq_live_reset(int n)     { if (n >= 0 && n < g_irq_live_n) g_irq_live_n = n; }
static void spu_irq_live_push(spu_irq_frame* f)
{
    /* Re-arming the same drain-loop frame is the common case: O(1). */
    if (__builtin_expect(g_irq_live_n > 0 && g_irq_live[g_irq_live_n - 1] == f, 1)) return;
    if (spu_irq_live_find(f) >= 0) return;
    if (g_irq_live_n < SPU_IRQ_LIVE_MAX) g_irq_live[g_irq_live_n++] = f;
}
static void spu_irq_live_drop(spu_irq_frame* f)     /* f and everything newer */
{
    int i = spu_irq_live_find(f);
    if (i >= 0) g_irq_live_n = i;
}
static __attribute__((noinline, cold)) void spu_irq_log_stale_frame(void* f, const spu_context* ctx)
{
    static int _n = 0;
    if ((_n < 16 && _n++ < 16))
        fprintf(stderr, "[irq] STALE irq_frame %p dropped (img=%d depth=%u) -- its drain loop was left by longjmp\n",
                f, ctx->image_id, ctx->host_depth);
}

/* Strip dead frames off the head of ctx->irq_frame. */
static spu_irq_frame* spu_irq_frame_live_head(spu_context* ctx)
{
    spu_irq_frame* f = (spu_irq_frame*)ctx->irq_frame;
    if (f && spu_irq_live_find(f) < 0) {
        spu_irq_log_stale_frame((void*)f, ctx);
        ctx->irq_frame = 0;
        f = 0;
    }
    return f;
}

/* Pending cross-function transfer target for this host thread's SPU context. */
SPU_THREAD_LOCAL void (*g_spu_trampoline_fn)(spu_context*) = 0;
SPU_THREAD_LOCAL uint32_t g_spu_pch[8];
SPU_THREAD_LOCAL unsigned g_spu_pch_n;

/* yz_lockstep_tick now has its real body in spu_lockstep.c (milestone 2). */

/* SPURS task-launch interception at a trampoline hop (milestone: SPURS kernel).
 * No-op until then. */

/* PM flow trace (SPURS_PM_FLOW=1): record every cross-function transfer of ONE
 * policy-module run (the ctx spurs_policy.c arms) so the post-claim decision
 * path can be reconstructed offline. Written by the drain-loop hook below;
 * armed/dumped by spu_run_policy_module. */
uint32_t          g_pm_flow_buf[8192];
volatile unsigned g_pm_flow_n = 0;
void* volatile    g_pm_flow_ctx = 0;

#include <stdlib.h>
#include <stdio.h>

/* Sync-model ring-drain: the wwsjob PM's job ring drains only when jobs mark
 * their record's "done" bit (0x8000 in the record's first halfword @LS 0xDF0).
 * On hardware the async load-completion INTERRUPT sets it; our loads complete
 * synchronously, so a job whose code never got a ring slot stays "pending"
 * forever and the ring deadlocks (scan re-bails at LS 0x2318). When we observe
 * that bail spin, the in-flight loads HAVE in fact completed in our model, so
 * set the done bit on the pending records -- the faithful sync equivalent of
 * the completion interrupt. Env SPU_JOBDRAIN (default off while validating). */
extern void spu_halt(spu_context*);
/* Last 32 drain steps on this host thread (pc), for post-mortems of a run that
 * ended where it should not have (spurs_policy.c, [pm-end]). */
SPU_THREAD_LOCAL uint32_t g_spu_recent[32];   /* v30: shared with the inline spu_tlc */
SPU_THREAD_LOCAL uint32_t g_spu_recent_n;
#define t_recent   g_spu_recent
#define t_recent_n g_spu_recent_n
unsigned spu_recent_pcs(uint32_t* out, unsigned max)
{
    unsigned n = t_recent_n < 32 ? t_recent_n : 32, k = n < max ? n : max;
    for (unsigned i = 0; i < k; i++) out[i] = t_recent[(t_recent_n - k + i) & 31];
    return k;
}

static inline __attribute__((always_inline)) int spu_ls0_job_end_log_gate(void)
{
    static int _n = 0;
    if (__builtin_expect(_n >= 8, 1)) return 0;
    _n++;
    return 1;
}

static __attribute__((noinline, cold)) void spu_ls0_job_end_log(const spu_context* ctx)
{
    fprintf(stderr, "[spurs-job] img=%d branched to LS 0 -- job complete\n",
            ctx->image_id);
}

/* v30: the inline spu_tlc's LS-0 branch (same message + halt as below). */
void spu_ls0_job_end(spu_context* ctx)
{
    if (__builtin_expect(spu_ls0_job_end_log_gate(), 0))
        spu_ls0_job_end_log(ctx);
    spu_halt(ctx);
}

/* v182: out-of-line part of the inline spu_tlc (spu_context.h). Called only when g_spu_tlc_slow != 0 (diagnostic
 * slow hook, or -1 = not initialised yet: spu_task_launch_check initialises it and does the whole hop's work) or
 * when stack-reset entries are registered (the old inline code's spu_check_stack_reset branch). */
int spu_tlc_cold(spu_context* ctx, void* fn)
{
    if (g_spu_tlc_slow != 0) { spu_task_launch_check(ctx, fn); return 1; }
    t_recent[t_recent_n++ & 31] = (uint32_t)ctx->pc & SPU_LS_MASK;
    if (ctx->host_depth && g_spu_stack_reset_n && !ctx->policy_mode)
        spu_check_stack_reset(ctx, (void (*)(spu_context*))fn);
    return 0;
}

static __attribute__((noinline, cold)) void spu_log_drain_hook(int slow)
{
    fprintf(stderr, "[spu] drain hook: %s\n", slow ? "full (diagnostic env set)" : "inline fast path (v30)");
}

static __attribute__((noinline, cold)) void spu_log_direct_tail(int on)
{
    fprintf(stderr, "[spu] v153 direct tail transfers: %s\n", on ? "ON" : "off");
}

__attribute__((noinline, cold))
void spu_task_launch_check(spu_context* ctx, void* fn)
{
    /* v30: decide once whether the inline fast hook (spu_tlc) may be used: only
     * when none of the env-driven extras below is on. */
    if (__builtin_expect(g_spu_tlc_slow < 0, 0)) {
        g_spu_tlc_slow = (getenv("SPU_DRAIN_SLOW") || getenv("SPU_NO_LS0_END") ||
                          getenv("SPU_EXITTRACE") || getenv("SPU_STEPTRACE") ||
                          getenv("SPU_JOBDRAIN") || getenv("SPURS_PM_FLOW")) ? 1 : 0;
        spu_log_drain_hook(g_spu_tlc_slow);
        { const char* e = getenv("SPU_DIRECT_TAIL");
          int on = e ? (e[0] == 0x31) : 1;
          if (on && spu_tailret_enabled()) on = 0;   /* SPU_TAILRET needs every hop in the drain */
          g_spu_dtail = on;
          spu_log_direct_tail(on); }
        spu_xfer_fast_refresh();
    }
    t_recent[t_recent_n++ & 31] = (uint32_t)ctx->pc & SPU_LS_MASK;
    extern void spu_check_stack_reset(spu_context*, void (*)(spu_context*));
    spu_check_stack_reset(ctx, (void (*)(spu_context*))fn);
    /* A SPURS job returning to LS 0 is finished -- its crt tail-jumps to the
     * resident job manager, and with the job loaded at 0 that lands on its own
     * entry. Planting a return address in r0 catches the jobs that get there
     * via `bi $r0`, but some branch to 0 DIRECTLY, which the lifter turns into
     * a plain trampoline that never reaches spu_indirect_branch. The drain sees
     * every step, so catch it here too. Step 0 is the real entry. */
    static int s_no_ls0 = -1;
    int no_ls0 = __atomic_load_n(&s_no_ls0, __ATOMIC_RELAXED);
    if (__builtin_expect(no_ls0 < 0, 0)) {
        no_ls0 = getenv("SPU_NO_LS0_END") ? 1 : 0;
        __atomic_store_n(&s_no_ls0, no_ls0, __ATOMIC_RELAXED);
    }
    /* SPU_EXITTRACE=<img>: remember the last PCs this image executed and dump
     * them when the job ends. "Why did it exit here" is a question about the
     * path taken, and a forward trace from the entry never reaches far enough
     * to show it. */
    static int64_t s_et = -2;
    int64_t et = __atomic_load_n(&s_et, __ATOMIC_RELAXED);
    if (__builtin_expect(et == -2, 0)) {
        const char* e = getenv("SPU_EXITTRACE");
        et = e ? strtol(e, 0, 0) : -1;
        __atomic_store_n(&s_et, et, __ATOMIC_RELAXED);
    }
    static uint32_t s_ring[64]; static uint32_t s_ri;
    if (et >= 0 && ctx->image_id == et)
        s_ring[s_ri++ & 63] = (uint32_t)ctx->pc & SPU_LS_MASK;

    if (!no_ls0 && ctx->steps++ && (ctx->pc & SPU_LS_MASK) == 0 &&
        !ctx->policy_mode && ctx->image_id > 0) {
        static int _n = 0;
        if ((_n < 8 && _n++ < 8))
            fprintf(stderr, "[spurs-job] img=%d branched to LS 0 -- job complete\n",
                    ctx->image_id);
        if (et >= 0 && ctx->image_id == et) {
            fprintf(stderr, "[spu-exit] img=%d last PCs:", ctx->image_id);
            for (int i = 32; i >= 1; i--)
                fprintf(stderr, " %05X", s_ring[(s_ri - i) & 63]);
            fputc(10, stderr); fflush(stderr);
        }
        spu_halt(ctx);
        return;
    }
    /* SPU_STEPTRACE=<img>: pc and the argument registers at every trampoline
     * step. This runs on each drain iteration, so it is the finest-grained
     * view of a register file changing under a running job. */
    { static int64_t s_t = -2;
      int64_t st = __atomic_load_n(&s_t, __ATOMIC_RELAXED);
      if (__builtin_expect(st == -2, 0)) {
          const char* e = getenv("SPU_STEPTRACE");
          st = e ? strtol(e,0,0) : -1;
          __atomic_store_n(&s_t, st, __ATOMIC_RELAXED);
      }
      static int64_t s_from = -2;
      int64_t sfrom = __atomic_load_n(&s_from, __ATOMIC_RELAXED);
      if (__builtin_expect(sfrom == -2, 0)) {
          const char* e = getenv("SPU_STEPTRACE_FROM");
          sfrom = e ? strtol(e,0,16) : -1;
          __atomic_store_n(&s_from, sfrom, __ATOMIC_RELAXED);
      }
      static int s_armed = 0;
      if (st >= 0 && ctx->image_id == st) {
          int armed = __atomic_load_n(&s_armed, __ATOMIC_RELAXED);
          if (sfrom >= 0 && !armed &&
              ((uint32_t)ctx->pc & SPU_LS_MASK) == (uint32_t)sfrom) {
              armed = 1;
              __atomic_store_n(&s_armed, 1, __ATOMIC_RELAXED);
          }
          static int n = 0;
          if ((sfrom < 0 || armed) && (__atomic_load_n(&n, __ATOMIC_RELAXED) < 40) &&
              __atomic_fetch_add(&n, 1, __ATOMIC_RELAXED) < 40) {
              fprintf(stderr, "[step] pc=0x%05X r1=0x%05X r2=0x%08X r3=0x%08X r4=0x%08X\n",
                      (uint32_t)ctx->pc & SPU_LS_MASK, ctx->gpr[1]._u32[0],
                      ctx->gpr[2]._u32[0], ctx->gpr[3]._u32[0], ctx->gpr[4]._u32[0]);
              fflush(stderr);
          }
      } }
    if (g_pm_flow_ctx == (void*)ctx && g_pm_flow_n < 8192)
        g_pm_flow_buf[g_pm_flow_n++] = ctx->pc;

    static int s_on = -1;
    int jobdrain = __atomic_load_n(&s_on, __ATOMIC_RELAXED);
    if (__builtin_expect(jobdrain < 0, 0)) {
        jobdrain = getenv("SPU_JOBDRAIN") ? 1 : 0;
        __atomic_store_n(&s_on, jobdrain, __ATOMIC_RELAXED);
    }
    if (!jobdrain || ctx->image_id != 2 || !ctx->policy_mode) return;

    /* 0x2318 = the type-2 load's ring-full bail (resets scan, retries). */
    if ((ctx->pc & 0x3FFFF) != 0x2318) return;

    static unsigned s_bail = 0;
    if (__atomic_add_fetch(&s_bail, 1u, __ATOMIC_RELAXED) < 4096) return;   /* only after a real spin, not one pass */
    __atomic_store_n(&s_bail, 0u, __ATOMIC_RELAXED);

    /* Set bit 31 (the 0x8000 first-halfword done flag) on each pending record
     * the release sweep scans (16 slots, 4-byte stride at LS 0xDF0), for any
     * record that is non-empty and not already done. */
    int marked = 0;
    for (int i = 0; i < 16; i++) {
        uint8_t* r = &ctx->ls[0xDF0 + i * 4];
        uint32_t w = ((uint32_t)r[0] << 24) | ((uint32_t)r[1] << 16) |
                     ((uint32_t)r[2] << 8) | r[3];
        if (w == 0 || (w & 0x80000000u)) continue;
        w |= 0x80000000u;
        r[0] = (uint8_t)(w >> 24); r[1] = (uint8_t)(w >> 16);
        r[2] = (uint8_t)(w >> 8);  r[3] = (uint8_t)w;
        marked++;
    }
    static int _n = 0;
    if (marked && (_n < 12 && _n++ < 12))
        fprintf(stderr, "[pm-jobdrain] ring-full spin: marked %d pending records done\n", marked);
}

/* spu_img_restore is now static inline in spu_context.h (410M+ calls/min). */

/* spu_ch_wake now has its real body in spu_channels.c (milestone 3). */

/* --- SPU interrupt dispatch (drain-loop hook) ------------------------------
 * Called when int_enable && (event_status & event_mask): architectural SPU
 * interrupt. srr0 <- the interrupted continuation (ctx->pc already holds the
 * pending transfer target), interrupts disable, and control vectors through
 * the guest-planted branch instruction at LS 0 (the WWS jobmanager's entry
 * writes `bra 0xA2C` there; its handler drives the DMA-list job pipeline and
 * returns via iret). If LS 0 holds no br/bra, the interrupt is NOT taken --
 * we log once and resume normal flow rather than jump into zeros. */
#include <stdio.h>
#include <stdlib.h>

/* ---- Deferred DMA-list stall-and-notify delivery --------------------------
 * Real MFC hardware processes a queued list command (the WWS job manager's
 * barriered null list, MFC_GETLB) ASYNCHRONOUSLY: the stall-and-notify -- and
 * the interrupt it raises -- land after the SPU has run on past the code that
 * armed it. We execute the list synchronously inside `wrch MFC_Cmd`, so the
 * interrupt was delivered before the job manager had stored
 * g_WwsJob_loadJobState = kReadCommands (LS 0x12A0).
 *
 * Its interrupt handler gates the Load->Run advance on BOTH the ch25 stall mask
 * carrying tag 0 (kLoadJob_readCommands) AND loadJobState == kReadCommands. With
 * the state still kNone it correctly declined to advance -- and because
 * MFC_RdListStallStat is "accumulative, clear on read" that single stall was
 * consumed, so no later interrupt could ever advance it: the job never ran and
 * LBP's loading thread deadlocked on a completion that never came.
 *
 * Holding the interrupt off for N drain ticks was tried and DISPROVEN: a probe
 * at the stall site shows loadJobState is ALREADY 0 when the GETLB is issued, so
 * the arming store never ran on this path at all -- it is not an interrupt-timing
 * race. (The pm takes trychangefreetoloadjob's early-exit `ceqhi jobHeader,1 /
 * brhz cond1,Exit` to LS 0x2D30, skipping the Load setup.) Default OFF; kept
 * env-gated for experiments: SPU_SN_DEFER=<n> ticks (0 = immediate, faithful
 * to the current synchronous list execution). */
void* volatile   g_sn_defer_ctx = 0;
volatile unsigned g_sn_defer     = 0;

static __attribute__((noinline, cold)) int spu_sn_defer_init(void)
{
    const char* e = getenv("SPU_SN_DEFER");
    int n = e ? atoi(e) : 0;
    if (n < 0) n = 0;
    return n;
}

unsigned spu_sn_defer_ticks(void)
{
    static int s_n = -1;
    int n = __atomic_load_n(&s_n, __ATOMIC_RELAXED);
    if (__builtin_expect(n < 0, 0)) {
        n = spu_sn_defer_init();
        __atomic_store_n(&s_n, n, __ATOMIC_RELAXED);
    }
    return (unsigned)n;
}

/* ---- Interrupt register preservation --------------------------------------
 * Hardware contract: an SPU interrupt handler preserves every register (the
 * WWS jobmanager guarantees it with a save/restore shim it installs at the
 * TOP of LS, ~0x3FEC0 -- interrupthandlerasm.spu.s). That shim lies OUTSIDE
 * the PM image our lifter processed, so the lifted handler runs WITHOUT the
 * save/restore and eats the interrupted code's live registers. Measured
 * mid-GetBufferTag: the fsmbi mask registers (r13/r15) arrived zeroed at the
 * packing selbs, the BufferTag's lanes collapsed, the job saw a NULL buffer
 * and bailed -- LBP's loading freeze.
 *
 * Enforce the contract host-side: snapshot the full GPR file when the
 * interrupt is taken, restore it when the handler irets (detected in
 * spu_indirect_branch: pc == saved srr0 with interrupts re-enabled -- during
 * the handler int_enable stays 0, so the first enabled dispatch at srr0 IS
 * the irete). State the handler legitimately publishes lives in LS/channels
 * and is untouched. Per-ctx slots; no nesting (interrupts stay disabled
 * until iret). */
static void spu_irq_regs_save(spu_context* ctx)
{
    ctx->irq_saved = 1;
    ctx->irq_resume_pc = ctx->srr0;
    spu_drain_copy_gpr(ctx->irq_gpr, ctx->gpr);
}

/* Drop any saved register file belonging to this context. The save slots are
 * keyed by RAW POINTER, and an spu_context is typically a stack local -- so a
 * later, unrelated run lands on the same address and inherits the earlier
 * context's registers wholesale. A fresh run must never do that. */
void spu_irq_regs_forget(spu_context* ctx)
{
    ctx->irq_saved = 0;
}

static __attribute__((noinline, cold)) void spu_irq_log_iret_frame(const spu_context* ctx, uint32_t fdepth)
{
    static int _n = 0;
    if ((_n < 200 && _n++ < 200))
        fprintf(stderr, "[irq] IRET at depth %u unwinds to taking frame depth %u (srr0=0x%05X)\n",
                ctx->host_depth, fdepth, ctx->pc & SPU_LS_MASK);
}

static __attribute__((noinline, cold)) void spu_irq_log_iret_driver(const spu_context* ctx)
{
    static int _n = 0;
    if ((_n < 200 && _n++ < 200))
        fprintf(stderr, "[irq] IRET at depth %u unwinds to the driver (srr0=0x%05X)\n",
                ctx->host_depth, ctx->pc & SPU_LS_MASK);
}

/* Pass 7: called from spu_indirect_branch on every dispatch, so keep the
 * irq_saved == 0 fast path a frameless leaf and tail-call the actual restore
 * work out of line. Returns 1 if a restore happened (diagnostic). */
static __attribute__((noinline, cold)) int spu_irq_regs_restore_slow(spu_context* ctx)
{
    spu_drain_copy_gpr(ctx->gpr, ctx->irq_gpr);
    ctx->irq_saved = 0;
    /* The iret completed below the frame that took the interrupt:
     * abandon the handler's host frames and resume there. */
    spu_irq_frame* f = spu_irq_frame_live_head(ctx);
    if (__builtin_expect(f != 0, 1)) {
        if (ctx->host_depth <= f->depth) {
            ctx->irq_frame = f->prev;      /* returned to its loop the ordinary way */
        } else {
            if (spu_irqtrace_on()) spu_irq_log_iret_frame(ctx, f->depth);
#if SPU_HAVE_FASTJMP
            if (f->fast) spu_fj_jump(&f->fj, 1);   /* v157 */
#endif
            longjmp(f->env, 1);
        }
    } else if (ctx->host_depth > 0) {
        /* Taken by the top-level driver loop (depth 0), which
         * keeps no frame: the driver's own restart re-enters at
         * srr0 with the host stack empty, which is that frame. */
        if (spu_irqtrace_on()) spu_irq_log_iret_driver(ctx);
        extern void spu_restart_dispatch(spu_context*);
        spu_restart_dispatch(ctx);
    }
    return 1;
}

int spu_irq_regs_maybe_restore(spu_context* ctx)
{
    if (__builtin_expect(!ctx->irq_saved, 1))
        return 0;
    if ((ctx->pc & SPU_LS_MASK) != (ctx->irq_resume_pc & SPU_LS_MASK) ||
        !ctx->int_enable)
        return 0;
    return spu_irq_regs_restore_slow(ctx);
}

static inline __attribute__((always_inline)) int spu_irq_not_taken_log_gate(void)
{
    static int _w = 0;
    if (__builtin_expect(_w >= 4, 1)) return 0;
    _w++;
    return 1;
}

static __attribute__((noinline, cold)) void spu_irq_log_not_taken(const spu_context* ctx, uint32_t w)
{
    fprintf(stderr, "[spu-int] pending (st=0x%X mask=0x%X) but LS0 word "
            "0x%08X is no branch -- not taken\n",
            ctx->event_status, ctx->event_mask, w);
}

static int s_irq_log_take_n = 0;
static __attribute__((noinline, cold)) void spu_irq_log_take(const spu_context* ctx)
{
    s_irq_log_take_n++;
    fprintf(stderr, "[irq] TAKE srr0=0x%05X depth=%d r13=%08X r15=%08X\n",
            ctx->srr0 & SPU_LS_MASK, ctx->host_depth,
            ctx->gpr[13]._u32[0], ctx->gpr[15]._u32[0]);
}

static int s_irq_take_diag_n = 0;
static __attribute__((noinline, cold)) void spu_irq_take_diag(const spu_context* ctx)
{
    s_irq_take_diag_n++;
    /* WWS Load->Run diagnosis: the job-manager interrupt handler advances
     * g_WwsJob_loadJobState kReadCommands(1)->kExecuteCommands(2) only if
     * (a) the ch25 stall mask has tag 0 (kLoadJob_readCommands) AND
     * (b) loadJobState's HALFWORDS compare equal to 1 (ceqhi).
     * Log both at interrupt entry so we can see which test fails. */
    const uint8_t* js = ctx->ls + 0x12A0;   /* g_WwsJob_loadJobState quadword */
    fprintf(stderr, "[spu-int] TAKEN img=%d events=0x%X&0x%X vector->0x%05X "
            "(srr0=0x%05X) stallstat=0x%X parked=0x%X loadJobState@12A0=%02X%02X%02X%02X "
            "%02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X\n", ctx->image_id,
            ctx->event_status, ctx->event_mask, ctx->pc, ctx->srr0,
            ctx->list_stall_stat, ctx->list_stall_mask,
            js[0],js[1],js[2],js[3], js[4],js[5],js[6],js[7],
            js[8],js[9],js[10],js[11], js[12],js[13],js[14],js[15]);
}

void (*spu_take_interrupt(spu_context* ctx,
                          void (*tf)(spu_context*)))(spu_context*)
{
    /* Stall-and-notify still settling: let the SPU run on (see above). */
    if (__builtin_expect(g_sn_defer != 0 && g_sn_defer_ctx == (void*)ctx, 0)) {
        if (--g_sn_defer == 0) g_sn_defer_ctx = 0;
        return tf;
    }
    const uint8_t* v = ctx->ls;      /* vector word at LS 0, big-endian */
    uint32_t raw;
    memcpy(&raw, v, 4);
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    uint32_t w = raw;
#else
    uint32_t w = SPU_BSWAP32(raw);
#endif
    /* Pass 9: bra i16 (opcode 0x060) and br i16 (0x064) decode to the same
     * 18-bit target (it already fits SPU_LS_MASK, so the br mask is a no-op).
     * One masked opcode test replaces both opcode branches on every target
     * architecture. */
    if (__builtin_expect((w & 0xFD800000u) != 0x30000000u, 0)) {
        if (__builtin_expect(spu_irq_not_taken_log_gate(), 0))
            spu_irq_log_not_taken(ctx, w);
        return tf;
    }
    const uint32_t target = ((w >> 7) & 0xFFFFu) << 2;
    ctx->srr0 = ctx->pc;             /* resume point for iret */
    ctx->int_enable = 0;
    spu_irq_regs_save(ctx);          /* hardware contract: handler preserves regs */
    /* Check the saturated diagnostic counter first so a capped trace skips
     * the cached env gate load entirely. */
    if (__builtin_expect(s_irq_log_take_n < 200 && spu_irqtrace_on(), 0))
        spu_irq_log_take(ctx);
    ctx->pc = target;
    if (__builtin_expect(s_irq_take_diag_n < 200, 0)) spu_irq_take_diag(ctx);
    return spu_indirect_branch;
}

/* Pass 10: report the last 24 sites but store in a 32-slot power-of-two ring.
 * The old 24-slot ring needed a second TLS field (idx), a wrap compare/cmov and
 * a modulo on report; masking the monotonic count replaces all of that with one
 * AND + one TLS counter increment per near-limit step. */
enum { SPU_DEPTH_RING = 24, SPU_DEPTH_SLOTS = 32 };

static __attribute__((noinline, cold)) void spu_depth_guard_report(
    const spu_context* ctx, const uint32_t* ring, uint32_t n)
{
    static int s_reported = 0;
    /* one report: five SPU threads all trip together */
    int report = __atomic_load_n(&s_reported, __ATOMIC_RELAXED) < 1 &&
                 __atomic_exchange_n(&s_reported, 1, __ATOMIC_RELAXED) == 0;
    if (!report) return;
    fprintf(stderr, "[spu-depth] img=%d pc=0x%05X lr=0x%05X host_depth=%u"
                    " -- lifted call recursion, halting the SPU\n",
            ctx->image_id, (uint32_t)ctx->pc & SPU_LS_MASK,
            ctx->gpr[0]._u32[0] & SPU_LS_MASK, ctx->host_depth);
    fprintf(stderr, "[spu-depth] recent drain sites (oldest first):");
    uint32_t start = (n > SPU_DEPTH_RING) ? (n - SPU_DEPTH_RING) : 0;
    for (uint32_t k = start; k < n; k++)
        fprintf(stderr, " %05X", ring[k & (SPU_DEPTH_SLOTS - 1u)]);
    fprintf(stderr, "\n");
    fflush(stderr);
}

/* See the declaration in spu_context.h. */
void spu_depth_guard(spu_context* ctx)
{
    static uint32_t s_max = 0;
    uint32_t max = __atomic_load_n(&s_max, __ATOMIC_RELAXED);
    if (__builtin_expect(max == 0, 0)) {
        const char* e = getenv("SPU_HOST_DEPTH_MAX");
        max = e ? (uint32_t)strtoul(e, 0, 0) : 2000u;
        __atomic_store_n(&s_max, max, __ATOMIC_RELAXED);
    }

    /* Ring of recent drain sites. When the depth trips, the useful question is
     * not "where are we" but "what cycle got us here" -- one pc names a point,
     * a ring names the loop. */
    /* 2026-10-04 (FPS): the ring was a plain static written on EVERY drain step
     * by every SPU host thread -- one cache line ping-ponging between 5+ cores
     * (spu_depth_guard was 3-6% of each SPU thread in the profile). Thread-local
     * now, and only filled once the depth is within 64 of the limit (the report
     * only needs the steps leading into the trip). */
    static _Thread_local struct {
        uint32_t ring[SPU_DEPTH_SLOTS];
        uint32_t n;
    } s_ring;
    if (__builtin_expect(g_spu_depth_lim == 0, 0)) g_spu_depth_lim = max;   /* v30: arms the inline gate */
    if (ctx->host_depth + 64 < max) return;
    uint32_t n = s_ring.n;
    s_ring.ring[n & (SPU_DEPTH_SLOTS - 1u)] = ((uint32_t)ctx->pc & SPU_LS_MASK);
    s_ring.n = n + 1u;

    if (ctx->host_depth < max) return;
    spu_depth_guard_report(ctx, s_ring.ring, s_ring.n);
    { extern void spu_halt(spu_context*); spu_halt(ctx); }
}

/* See spu_context.h. Env-gated: SPU_TAILRET=1. */
int spu_tailret_enabled(void)
{
    static int s_on = -1;
    int on = __atomic_load_n(&s_on, __ATOMIC_RELAXED);
    if (__builtin_expect(on < 0, 0)) {
        const char* e = getenv("SPU_TAILRET");
        on = (e && e[0] == 0x31) ? 1 : 0;
        __atomic_store_n(&s_on, on, __ATOMIC_RELAXED);
    }
    g_spu_tailret = on;   /* v30: inline gate */
    return on;
}

/* A return may use any register, not only r0. Running that branch target
 * inside this drain executes the caller's continuation twice (once here,
 * once when its real host frame resumes), including its stack adjustment.
 *
 * One kind of "wrong" pc is safe to run here, and must be: a lifted ENTRY
 * that has no host frame of its own. Every WWS job module starts with
 *
 *     ila $r0, entry+0xAC ; a $r0, $r0, $r126 ; br body
 *
 * so the body ends `bi $r0` at a point the entry function tail-jumped to and
 * whose host frame is therefore gone: the continuation exists only as the
 * lifted function seeded at that address. Unwinding instead (the restart
 * below) leaves the manager unable to resume at ITS return point, which is a
 * plain r0 drain with no entry, and the job ends on a garbage r0. So when the
 * callee comes back on a lifted entry, run it in this drain until the pc
 * reaches return_pc; only a pc with no lifted code behind it is unwound. */
typedef void (*spu_drain_fn)(spu_context*);
extern spu_drain_fn spu_lookup(uint32_t addr, int image_id);

/* v156 SPU_DRAIN_FASTRET (default 1; 0 = old): every lifted call bracket (brsl/bisl) calls spu_drain_call after
 * the callee returns. In the common case the callee came back through SPU_RET with a live host frame: nothing is
 * pending and pc == return_pc, and the loop below only arms an irq frame, finds nothing, unwinds it again and
 * clears drain_ret_pc. With no irq frame armed on the context and none registered on this thread
 * (spu_irq_live_drop would find nothing) that is exactly: clear drain_ret_pc and return. */
static int s_drain_fastret = -1;
static __attribute__((noinline, cold)) void spu_log_drain_fastret(int on)
{
    fprintf(stderr, "[spu] v156 drain fast return: %s (SPU_DRAIN_FASTRET=0 off)\n", on ? "ON" : "off");
}
static __attribute__((noinline, cold)) int spu_drain_fastret_init(void)
{
    const char* e = getenv("SPU_DRAIN_FASTRET");
    int on = (e && *e == '0') ? 0 : 1;
    spu_log_drain_fastret(on);
    __atomic_store_n(&s_drain_fastret, on, __ATOMIC_RELEASE);
    __atomic_store_n(&g_spu_drain_fastret_pub, on, __ATOMIC_RELAXED);   /* v176 */
    return on;
}

static int s_drain_resume_diag_direct_n = 0;
static int s_drain_resume_diag_lookup_n = 0;

static __attribute__((noinline, cold)) void spu_drain_resume_diag_direct(
    const spu_context* ctx, uint32_t ret_pc, uint32_t pc)
{
    s_drain_resume_diag_direct_n++;
    fprintf(stderr, "[spu] drain-resume return_pc=0x%05X at lifted entry 0x%05X img=%d depth=%d ovl=%d (v184 direct)\n",
            (unsigned)ret_pc, pc, ctx->image_id, ctx->host_depth,
            (int)ctx->resident_ovl);
}

static __attribute__((noinline, cold)) void spu_drain_resume_diag_lookup(
    const spu_context* ctx, uint32_t ret_pc, uint32_t pc)
{
    s_drain_resume_diag_lookup_n++;
    fprintf(stderr, "[spu] drain-resume return_pc=0x%05X at lifted entry 0x%05X img=%d depth=%d ovl=%d\n",
            (unsigned)ret_pc, pc, ctx->image_id, ctx->host_depth,
            (int)ctx->resident_ovl);
}

static __attribute__((noinline, cold)) spu_drain_fn spu_drain_resume_lookup_slow(
    spu_context* ctx, uint32_t ret_pc, uint32_t pc)
{
    { extern void spu_wws_job_refresh_ovl(spu_context*, uint32_t);
      if (pc >= 0x4000) spu_wws_job_refresh_ovl(ctx, pc); }
    spu_drain_fn rfn = ctx->resident_ovl ? spu_lookup(pc, ctx->resident_ovl) : 0;
    if (!rfn) rfn = spu_lookup(pc, ctx->image_id);
    if (rfn && __builtin_expect(s_drain_resume_diag_lookup_n < 8, 0))
        spu_drain_resume_diag_lookup(ctx, ret_pc, pc);
    return rfn;
}

static __attribute__((noinline, cold)) void spu_drain_call_slow(spu_context* ctx, uint32_t ret_pc, void (*fn)(spu_context*))
{
    /* The frame an interrupt taken in THIS loop returns to. Lazily initialized
     * and registered only if an interrupt is actually taken here, avoiding
     * g_irq_live scans on ordinary exits even inside an outer interrupt. */
    spu_irq_frame f;
    int f_armed = 0;
#define SPU_DRAIN_POP_IRQ() do { \
    if (__builtin_expect(f_armed, 0)) { \
        if (ctx->irq_frame == &f) ctx->irq_frame = f.prev; \
        spu_irq_live_drop(&f); \
        f_armed = 0; \
    } \
    ctx->drain_ret_pc = 0; \
} while (0)
    for (;;) {
        while (__builtin_expect(fn != 0, 1)) {
            if (__builtin_expect(fn == spu_indirect_branch, 0) &&
                ((ctx->pc ^ ret_pc) & SPU_LS_MASK) == 0) {
                g_spu_trampoline_fn = 0;
                SPU_DRAIN_POP_IRQ();
                return;
            }
            g_spu_trampoline_fn = 0;
run_fn:
            ctx->drain_ret_pc = ret_pc;   /* re-set: a nested drain changed it */
            if (__builtin_expect(__atomic_load_n(&g_yz_lockstep_on, __ATOMIC_RELAXED) != 0, 0))
                yz_lockstep_tick(ctx);
            spu_tlc(ctx, (void*)fn);
            if (__builtin_expect(ctx->int_enable && (ctx->event_status & ctx->event_mask), 0)) {
                void (*vf)(spu_context*) = spu_take_interrupt(ctx, fn);
                if (!ctx->int_enable) {   /* taken (a take clears the enable; a deferral leaves it) */
                    /* Interrupt taken here: this loop is the frame the iret
                     * comes back to, however deep the handler leaves from. */
                    if (!f_armed || ctx->irq_frame != &f) {
                        f.prev = (spu_irq_frame*)ctx->irq_frame;
                        f.depth = ctx->host_depth;
                        f.image_id = ctx->image_id;
                        ctx->irq_frame = &f;
                        f_armed = 1;
                    }
                    spu_irq_live_push(&f);
                    int sj;
#if SPU_HAVE_FASTJMP
                    f.fast = spu_fast_irqjmp();             /* v157 */
                    if (f.fast) sj = spu_fj_set(&f.fj); else
#else
                    f.fast = 0;
#endif
                    sj = setjmp(f.env);
                    if (sj == 0) {
                        vf(ctx);
                    } else {
                        /* iret fired deeper: registers restored, pc = srr0.
                         * Every frame armed below this one is now dead. */
                        { int i = spu_irq_live_find(&f); if (i >= 0) spu_irq_live_reset(i + 1); }
                        ctx->host_depth = f.depth;
                        ctx->image_id = f.image_id;
                        g_spu_trampoline_fn = spu_indirect_branch;
                        SPU_DRAIN_POP_IRQ();
                    }
                    fn = g_spu_trampoline_fn;
                    continue;
                }
            }
            fn(ctx);
            fn = g_spu_trampoline_fn;
        }
        if (__builtin_expect(((ctx->pc ^ ret_pc) & SPU_LS_MASK) == 0, 1)) {
            SPU_DRAIN_POP_IRQ();
            return;
        }
        {
            uint32_t pc = ctx->pc & SPU_LS_MASK;
#if !defined(SPU_RESUME_OLD)
            /* v184: resolve once with the lean resolver and run the target directly
             * (skipping TLS round-trip through g_spu_trampoline_fn and redundant ret_pc check). */
            { extern spu_drain_fn spu_ib_lean_resolve(spu_context*);
              spu_drain_fn lf = spu_ib_lean_resolve(ctx);
              if (__builtin_expect(lf != 0, 1)) {
                  if (__builtin_expect(s_drain_resume_diag_direct_n < 8, 0))
                      spu_drain_resume_diag_direct(ctx, ret_pc, pc);
                  fn = lf;
                  goto run_fn;
              } }
#endif
            spu_drain_fn rfn = spu_drain_resume_lookup_slow(ctx, ret_pc, pc);
            if (rfn) {
                fn = spu_indirect_branch;
                g_spu_trampoline_fn = fn;
                continue;
            }
        }
        {
            extern void spu_restart_dispatch(spu_context*);
            SPU_DRAIN_POP_IRQ();
            spu_restart_dispatch(ctx);
            return;
        }
    }
#undef SPU_DRAIN_POP_IRQ
}
/* Pass 7: split the rare depth-guard, first-use fastret-init and full drain
 * cases into cold helpers reached by tail calls, so the common return path is
 * a frameless leaf (no stack setup / register saves on every lifted call). */
static inline __attribute__((always_inline)) void spu_drain_call_fast_body(
    spu_context* ctx, uint32_t return_pc);

static __attribute__((noinline, cold)) void spu_drain_call_fastret_init_slow(
    spu_context* ctx)
{
    /* Both SPU_DRAIN_FASTRET outcomes return at a matching pc with no pending
     * trampoline: fastret on/off only decides future call routing, and the
     * slow loop with fn == 0 is exactly a drain_ret_pc clear. */
    spu_drain_fastret_init();
    ctx->drain_ret_pc = 0;
}

static inline __attribute__((always_inline)) void spu_drain_call_fast_body(
    spu_context* ctx, uint32_t return_pc)
{
    void (*fn)(spu_context*) = g_spu_trampoline_fn;
    if (__builtin_expect(((ctx->pc ^ return_pc) & SPU_LS_MASK) == 0u, 1)) {
        if (__builtin_expect(!fn, 1)) {
            const int fr = __atomic_load_n(&s_drain_fastret, __ATOMIC_RELAXED);
            if (__builtin_expect(fr < 0, 0)) {
                spu_drain_call_fastret_init_slow(ctx);
                return;
            }
            /* fr > 0 is the fastret no-op; fr == 0 also ends at a matching pc
             * with fn == 0, which the slow loop reduces to this same clear. */
            ctx->drain_ret_pc = 0;
            return;
        }
        if (__builtin_expect(fn == spu_indirect_branch, 1)) {
            /* Fast exit when SPU_RET returned at depth 0 straight to return_pc (0-frame leaf). */
            g_spu_trampoline_fn = 0;
            ctx->drain_ret_pc = 0;
            return;
        }
    }
    spu_drain_call_slow(ctx, return_pc & SPU_LS_MASK, fn);
}

static __attribute__((noinline, cold)) void spu_drain_call_depth_slow(
    spu_context* ctx, uint32_t return_pc)
{
    spu_depth_guard(ctx);
    spu_drain_call_fast_body(ctx, return_pc);
}

void spu_drain_call(spu_context* ctx, uint32_t return_pc)
{
    if (__builtin_expect(ctx->host_depth + 64u >= g_spu_depth_lim, 0)) {
        spu_drain_call_depth_slow(ctx, return_pc);
        return;
    }
    spu_drain_call_fast_body(ctx, return_pc);
}
