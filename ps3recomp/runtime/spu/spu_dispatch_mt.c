/* Clang-compiled musttail fast path for SPU indirect-branch dispatch.
 *
 * The full resolver (spu_indirect_branch, runtime/spu/spu_channels.c) lives in
 * the MSVC-built ps3recomp_runtime.lib, where __attribute__((musttail)) is
 * unavailable -- its `fn(ctx)` is a plain call, so a guest loop that iterates
 * through an indirect branch (the Bink decoder's per-command dispatch) leaks
 * one ~650-byte resolver frame per iteration and blows the thread stack a few
 * thousand iterations into the first really-decoding movie frame (observed as
 * a silent STATUS_GUARD_PAGE_VIOLATION death).
 *
 * This TU is compiled by clang inside the game build: on a registry hit the
 * dispatch is a GUARANTEED tail call -- zero stack growth. Anything unusual
 * (policy-module service addresses, the taskset PM syscall at LS 0xA70, the
 * image-23 cri hack, lookup miss diagnostics) falls back to the full resolver.
 */
#include "spu_context.h"
#include <stdio.h>
#include <stdlib.h>

typedef void (*spu_dispatch_fn)(spu_context*);
spu_dispatch_fn spu_ib_lean_resolve(spu_context* ctx);  /* spu_channels.c: inline ovl + t_ib + t_ib_plug */
void spu_indirect_branch(spu_context* ctx);               /* full resolver in the lib */

/* Diagnostic trace switch: lazily cached env check, kept out of the hot path.
 * Volatile keeps the hot test a single memory-compare instruction while the
 * cold lazy initialisation is visible to every lane. */
static volatile int s_pcwatch = -1;
static __attribute__((noinline, cold)) void spu_pcwatch_note(const spu_context* ctx, uint32_t pc)
{
    int pcw = s_pcwatch;
    if (pcw < 0) {
        pcw = getenv("PS3_SPU_PCWATCH") ? 1 : 0;
        s_pcwatch = pcw;
        if (!pcw) return;
    }
    static _Thread_local unsigned long long n;
    static _Thread_local uint32_t ring[8];
    ring[n & 7] = pc;
    if ((++n & 0x3FFFFFu) == 0)
        fprintf(stderr, "[spu-pcwatch] image=%d %lluM dispatches; recent pc:"
                " %05X %05X %05X %05X %05X %05X %05X %05X\n",
                ctx->image_id, n >> 20, ring[0], ring[1], ring[2], ring[3],
                ring[4], ring[5], ring[6], ring[7]);
}

/* Rare stack-reset hook runs as its own tail-called frame so the common path
 * never makes a non-tail call (and stays free of a prologue/epilogue). musttail
 * requires matching signatures, so the resolved fn rides a thread-local slot
 * written only on this cold branch. */
static _Thread_local spu_dispatch_fn s_ib_tail_fn;
static __attribute__((noinline, cold)) void spu_ib_stack_reset_tail(spu_context* ctx)
{
    spu_dispatch_fn fn = s_ib_tail_fn;
    s_ib_tail_fn = 0;
    spu_check_stack_reset(ctx, fn);
    __attribute__((musttail)) return fn(ctx);
}

static inline __attribute__((always_inline)) void spu_ib_dispatch_core(spu_context* ctx)
{
    /* Route through spu_ib_lean_resolve (spu_channels.c, ThinLTO-inlinable):
     * uses the inline overlay header fast-check, per-thread t_ib[1024] cache,
     * and WWS plugin 32B+32B cache instead of 3 cross-TU calls per branch,
     * while also honoring irq_saved, resident_task/code, and all special PCs. */
    spu_dispatch_fn fn = spu_ib_lean_resolve(ctx);
    if (__builtin_expect(fn == 0, 0))
        __attribute__((musttail)) return spu_indirect_branch(ctx);
    if (__builtin_expect(g_spu_stack_reset_n != 0 && ctx->host_depth && !ctx->policy_mode, 0)) {
        s_ib_tail_fn = fn;
        __attribute__((musttail)) return spu_ib_stack_reset_tail(ctx);
    }
    __attribute__((musttail)) return fn(ctx);
}

/* PS3_SPU_PCWATCH is off by default: once the cached flag is 0 this path is
 * never entered and the hot frame is just resolve + one indirect tail jump. */
static __attribute__((noinline, cold)) void spu_ib_pcwatch_path(spu_context* ctx)
{
    spu_pcwatch_note(ctx, ctx->pc & SPU_LS_MASK);
    spu_ib_dispatch_core(ctx);
}

void spu_indirect_branch_mt(spu_context* ctx)
{
    if (__builtin_expect(s_pcwatch != 0, 0))
        __attribute__((musttail)) return spu_ib_pcwatch_path(ctx);
    spu_ib_dispatch_core(ctx);
}
