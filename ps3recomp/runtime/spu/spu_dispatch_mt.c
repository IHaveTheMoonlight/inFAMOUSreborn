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

static int s_pcwatch = -1;
static __attribute__((noinline)) void spu_pcwatch_note(const spu_context* ctx, uint32_t pc)
{
    if (s_pcwatch < 0) {
        s_pcwatch = getenv("PS3_SPU_PCWATCH") ? 1 : 0;
        if (!s_pcwatch) return;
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

void spu_indirect_branch_mt(spu_context* ctx)
{
    /* PS3_SPU_PCWATCH kept completely out of the hot frame / icache. */
    if (__builtin_expect(s_pcwatch != 0, 0))
        spu_pcwatch_note(ctx, ctx->pc & SPU_LS_MASK);

    /* Route through spu_ib_lean_resolve (spu_channels.c, ThinLTO-inlinable):
     * uses the inline overlay header fast-check, per-thread t_ib[1024] cache,
     * and WWS plugin 32B+32B cache instead of 3 cross-TU calls per branch,
     * while also honoring irq_saved, resident_task/code, and all special PCs. */
    spu_dispatch_fn fn = spu_ib_lean_resolve(ctx);
    if (__builtin_expect(fn != 0, 1)) {
        if (__builtin_expect(g_spu_stack_reset_n != 0 && ctx->host_depth && !ctx->policy_mode, 0))
            spu_check_stack_reset(ctx, fn);
        __attribute__((musttail)) return fn(ctx);
    }
    /* slow / special path: full resolver (diagnostics, intercepts, miss log) */
    __attribute__((musttail)) return spu_indirect_branch(ctx);
}
