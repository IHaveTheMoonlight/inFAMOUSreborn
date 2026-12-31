/* spu_lifted_thread.c -- see spu_lifted_thread.h for what this is for. */

#include "spu_lifted_thread.h"
#include "spu_context.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern uint8_t* vm_base;

/* The lifted-code registry, the dispatcher and the per-context MFC engine
 * table, all in spu_channels.c. */
int  spu_have_function(uint32_t addr);
int  spu_image_of_function(uint32_t addr);
void spu_indirect_branch(struct spu_context* ctx);
int  spu_run_with_halt(void (*entry)(struct spu_context*), struct spu_context* ctx);
void spu_mfc_release(struct spu_context* ctx);

/* Guest memory is big-endian and this file reads descriptors out of it. lv2 has
 * its own copy of this helper; duplicating four lines is cheaper than exporting
 * one from a translation unit full of syscall handlers. */
static inline uint32_t rd_be32_at(const uint8_t* p)
{
    uint32_t v;
    memcpy(&v, p, 4);
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    return v;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap32(v);
#elif defined(_MSC_VER)
    return _byteswap_ulong(v);
#else
    return (v >> 24) | ((v >> 8) & 0xFF00u) | ((v << 8) & 0xFF0000u) | (v << 24);
#endif
}
static inline uint64_t rd_be64_at(const uint8_t* p)
{
    uint64_t v;
    memcpy(&v, p, 8);
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    return v;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap64(v);
#elif defined(_MSC_VER)
    return _byteswap_uint64(v);
#else
    return ((uint64_t)rd_be32_at(p) << 32) | (uint64_t)rd_be32_at(p + 4);
#endif
}

/* Lay a sys_spu_image's segments into a local store.
 *
 *   sys_spu_image   { u32 type; u32 entry_point; sys_spu_segment* segs; s32 nsegs; }
 *   sys_spu_segment { s32 type; u32 ls_start; s32 size; u64 src; }   (0x18 bytes)
 *
 * COPY (type 1) reads from the segment's source EA; FILL (type 2) writes the
 * value in the same field, which the SDK counts as a segment of its own for an
 * ELF's bss tail. INFO (type 4) is metadata and is not loaded.
 *
 * _sys_spu_image_import writes the source EA at both +0x10 and +0x14 (the
 * comment there explains why: readers disagree about whether the field is a u32
 * or the low half of a big-endian u64). Reading +0x10 first and falling back
 * keeps this working for images built by either convention. */
static void spu_deploy_image(spu_context* ctx, uint32_t img_ea)
{
    const uint8_t* const vm = vm_base;
    if (!img_ea || !vm) return;
    uint32_t segs_ea = rd_be32_at(vm + img_ea + 0x08);
    int32_t  nsegs   = (int32_t)rd_be32_at(vm + img_ea + 0x0C);
    if (!segs_ea) return;

    uint8_t* const ls = ctx->ls;
    const uint8_t* sp = vm + segs_ea;
    for (int32_t i = 0; i < nsegs; i++, sp += 0x18u) {
        const uint64_t th = rd_be64_at(sp + 0x00);   /* type | ls_start */
        const uint32_t type = (uint32_t)(th >> 32);
        if (type != 1 && type != 2) continue;   /* INFO and unknown are metadata */
        uint32_t ls_off = (uint32_t)th & SPU_LS_MASK;
        uint32_t size   = rd_be32_at(sp + 0x08);
        const uint64_t s64 = rd_be64_at(sp + 0x10);
        uint32_t src    = (uint32_t)(s64 >> 32);
        if (!src) src = (uint32_t)s64;
        if (size > SPU_LS_SIZE - ls_off) size = SPU_LS_SIZE - ls_off;
        if (!size) continue;
        if (type == 1) {
            if (src) memcpy(ls + ls_off, vm + src, size);
        } else {
            memset(ls + ls_off, (int)(src & 0xFFu), size);
        }
    }
}

/* Opt-in direct tail calls between lifted blocks (infamous-recomp
 * tools/spu_fasttail.py). Thread-local and set only while a lifted raw SPU
 * thread runs: SPURS jobs/policies keep the trampoline and its hooks. */
#if defined(_MSC_VER)
__declspec(thread) int g_spu_fast_tail = 0;
#else
__thread int g_spu_fast_tail = 0;
#endif

/* Diagnostic / A-B env switches, resolved once into one bitmask. The start and
 * stop loggers are out-of-line and only called when the trace bit is set, so a
 * normal lifted thread start/stop is just one cached load and no stdio lock. */
enum {
    LIFTED_CFG_FAST_TAIL = 1u << 0,
    LIFTED_CFG_TRACE     = 1u << 1,
    LIFTED_CFG_INITED    = 1u << 31,
};
static unsigned s_lifted_cfg;
static __attribute__((noinline, cold)) unsigned spu_lifted_cfg_init(void)
{
    unsigned f = LIFTED_CFG_INITED;
    const char* e = getenv("SPU_FAST_TAIL");
    if (e && *e && *e != '0') f |= LIFTED_CFG_FAST_TAIL;
    if (getenv("SPU_LIFTED_TRACE") || getenv("SPU_CTX_LOG") || getenv("SPU_TRACE"))
        f |= LIFTED_CFG_TRACE;
    __atomic_store_n(&s_lifted_cfg, f, __ATOMIC_RELEASE);
    return f;
}
static inline unsigned spu_lifted_cfg(void)
{
    unsigned f = __atomic_load_n(&s_lifted_cfg, __ATOMIC_ACQUIRE);
    if (__builtin_expect(!(f & LIFTED_CFG_INITED), 0))
        f = spu_lifted_cfg_init();
    return f;
}

static __attribute__((noinline, cold)) void spu_lifted_log_start(const spu_context* ctx)
{
    fprintf(stderr, "[SPU] tid=0x%X RUNNING lifted image entry=0x%05X (image %d)\n",
            ctx->spu_id, ctx->pc, ctx->image_id);
    fflush(stderr);
}

static __attribute__((noinline, cold)) void spu_lifted_log_stop(const spu_context* ctx,
                                                                 int32_t exit_status,
                                                                 int group_exit,
                                                                 int faulted)
{
    fprintf(stderr, "[SPU] tid=0x%X stopped (status=0x%X pc=0x%05X code=0x%X) "
            "-> status=%d%s%s\n",
            ctx->spu_id, ctx->status, ctx->pc, ctx->stop_code, exit_status,
            group_exit ? " group-exit" : "", faulted ? " FAULT" : "");
    fflush(stderr);
}

int spu_lifted_thread_available(uint32_t entry)
{
    return spu_have_function(entry & SPU_LS_MASK);
}

void spu_lifted_thread_setup(spu_context* ctx, const spu_lifted_thread_desc* d)
{
    if (!ctx || !d) return;

    spu_context_init(ctx, d->tid);
    ctx->spu_id       = d->tid;   /* pair with group_id as one 64-bit store */
    ctx->spu_group_id = d->group_id;
    ctx->pc           = d->entry & SPU_LS_MASK;

    /* Start the thread in the image its entry point belongs to, rather than in
     * image 0. Zero is the registry's wildcard, so a context that keeps it will
     * happily resolve a later branch into whatever other image registered that
     * LS address -- SPURS loads its kernel, policy modules and job binaries at
     * overlapping addresses, so that is not a rare collision but the normal
     * case. Asking the registry which image owns the entry point gets the same
     * answer the title's own registration order implies, without the lv2 layer
     * having to know any image ids. */
    { int img = spu_image_of_function(ctx->pc);
      ctx->image_id = (img >= 0) ? img : 0; }

    if (d->img_ea) spu_deploy_image(ctx, d->img_ea);

    /* sys_spu_thread_argument is four u64s and lv2 puts each in the preferred
     * doubleword of r3..r6 (RPCS3 sys_spu.cpp: gpr[3+i] = from64(0, arg[i])).
     * Lane 0 is the preferred word here, so the u64 occupies lanes 0 and 1 and
     * the rest of the register is zero, which memset already did. Unrolled:
     * pack each lane pair into one host doubleword store. */
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    ctx->gpr[3]._u64[0] = d->args[0];
    ctx->gpr[4]._u64[0] = d->args[1];
    ctx->gpr[5]._u64[0] = d->args[2];
    ctx->gpr[6]._u64[0] = d->args[3];
#else
    const uint64_t a0 = d->args[0], a1 = d->args[1];
    const uint64_t a2 = d->args[2], a3 = d->args[3];
    ctx->gpr[3]._u64[0] = (a0 >> 32) | (a0 << 32);
    ctx->gpr[4]._u64[0] = (a1 >> 32) | (a1 << 32);
    ctx->gpr[5]._u64[0] = (a2 >> 32) | (a2 << 32);
    ctx->gpr[6]._u64[0] = (a3 >> 32) | (a3 << 32);
#endif

    /* r1 is deliberately left at 0: an SPU image's own crt sets its stack up,
     * and lv2 does not. The job helpers in spu_lifted_job.h do seed it, because
     * they enter a lifted function directly rather than starting a thread. */
}

void spu_lifted_thread_run(spu_context* ctx, spu_lifted_thread_result* out)
{
    if (!ctx) {
        if (out) {
            spu_lifted_thread_result z = { 0, 0, 0, 0 };
            *out = z;
        }
        return;
    }

    const unsigned cfg = spu_lifted_cfg();
    if (__builtin_expect((cfg & LIFTED_CFG_TRACE) != 0, 0))
        spu_lifted_log_start(ctx);

    __atomic_store_n(&ctx->status, SPU_STATUS_RUNNING, __ATOMIC_RELEASE);
    /* The dispatcher resolves ctx->pc in ctx->image_id and runs it; the halt
     * landing pad catches an SPU that stops from inside a nested call, and
     * drains the tail-transfer chain when it returns normally. */
    { extern
#ifdef _MSC_VER
      __declspec(thread)
#else
      _Thread_local
#endif
      int g_spu_in_lifted_raw_thread;
      g_spu_in_lifted_raw_thread = 1;
      g_spu_fast_tail = (cfg & LIFTED_CFG_FAST_TAIL) ? 1 : 0;
      spu_run_with_halt(spu_indirect_branch, ctx);
      g_spu_fast_tail = 0;
      g_spu_in_lifted_raw_thread = 0; }

    /* What the SPU meant by stopping. The SPU-side sys_spu_thread_exit ABI
     * writes the status to SPU_WrOutMbox and then executes stop 0x102; lv2 pops
     * that mailbox value as the thread's exit status. The 14-bit stop code is
     * the selector, not the status (CBEA p97, SPU_Status.StopCode): 0x102
     * THREAD_EXIT carries this thread's status, 0x101 GROUP_EXIT the group's. */
    int32_t exit_status = 0;
    int     group_exit = 0;
    int32_t group_status = 0;
    int     faulted = 1;
    { const uint32_t status = ctx->status, stop_code = ctx->stop_code;
      if (status == SPU_STATUS_STOPPED_BY_STOP &&
          (stop_code == 0x102u || stop_code == 0x101u)) {
          const uint32_t mbox_n = ctx->ch_out_mbox.count;
          if (mbox_n) {
              const uint32_t mbox = ctx->ch_out_mbox.value;
              if (stop_code == 0x102u) {
                  exit_status = (int32_t)mbox;
              } else {
                  group_exit   = 1;
                  group_status = (int32_t)mbox;
              }
              ctx->ch_out_mbox.count = 0;
              faulted = 0;
          }
      }
      /* Anything else -- a halt from the dispatcher's unresolved-branch
       * unwind, or a stop code outside the exit protocol -- is a fault. The
       * thread still exits with 0, as it does on the fallback path, but the
       * caller is told so it can report or raise an exception event. */
    }

    if (__builtin_expect((cfg & LIFTED_CFG_TRACE) != 0, 0))
        spu_lifted_log_stop(ctx, exit_status, group_exit, faulted);

    /* The SPU has stopped, so its MFC engine is idle and the slot it holds in
     * the per-context table can go back. There are eight of those and they used
     * to be claimed for good, which a title only notices once it has started
     * its ninth SPU thread: from there on every thread shares one engine with
     * every other, tags and queue included. This is the natural place to give
     * one back -- the context may be started again (the group is destroyed
     * later, and lv2 keeps the context until then), and a fresh run claims a
     * freshly initialized engine, which is what a fresh SPU thread should get.
     *
     * The fallback and interpreter paths are unchanged: neither runs a context
     * through here, so both keep the engine they had for as long as they had
     * it. */
    spu_mfc_release(ctx);

    if (out) {
        spu_lifted_thread_result r = { exit_status, group_exit, group_status, faulted };
        *out = r;
    }
}
