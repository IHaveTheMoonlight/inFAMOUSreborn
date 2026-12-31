/* spurs_job.c — stage and enter a SPURS jobchain job the way Sony's jm2 does.
 *
 * A job binary is not an SPU ELF and not a policy module: it is a raw image
 * built by the SDK's job_elf-to-bin, linked against Sony's job_start_w_crt.o.
 * That CRT is what every job entry actually runs first — it saves r3/r4, runs
 * the ctors, and calls
 *
 *     void cellSpursJobMain2(CellSpursJobContext2 *jobContext,   // r3
 *                            CellSpursJob256      *job);         // r4
 *
 * (target/spu/include/cell/spurs/job_chain.h). Both are LOCAL STORE pointers,
 * so the manager must have laid the whole working set out in LS before entry.
 * Entering a job without that context is what left LBP's job parked with zero
 * DMA traffic: it reads its ioBuffer pointer out of a zeroed context and stalls.
 *
 * The layout is pinned by _cellSpursCheckJob() in
 * target/common/include/cell/spurs/job_descriptor.h, which sums the exact LS a
 * job consumes. For a jobchain it runs with align = 1024, isScratchStackUnified
 * = 1, maxUsableMemorySize = CELL_SPURS_MAX_SIZE_JOB_MEMORY (234 KB):
 *
 *     align1024(sizeBinary<<4)                                   binary + bss
 *   + align1024(sizeInOrInOut)                                   ioBuffer
 *   + align1024(sizeOut)                                         oBuffer
 *   + align1024((sizeScratch<<4) + (sizeStack ? sizeStack<<4 : 8192))
 *                                                                scratch + stack
 *   + per cache entry: align1024(size)                           cacheBuffer[0..3]
 *
 * We reproduce that arithmetic rather than invent a layout, so a job that
 * range-checks its own buffers sees what it would on hardware.
 *
 * Load address: the job binary is position-independent (job_start_w_crt derives
 * its load delta with a brsl-to-next / subtract-link-time-address idiom), so jm2
 * may place it anywhere. We place it at LS 0 — the lifted C is keyed to
 * link-time addresses, which makes the delta zero and the lifted branch targets
 * exact.
 */

#include "spu_coherency.h"
#include "spu_workload.h"
#include "spu_context.h"

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern uint8_t* vm_base;
extern int spu_run_with_halt(void (*)(spu_context*), spu_context*);

/* ---- guest reads (big-endian, word-wide) -------------------------------- */
static inline uint32_t rd_be32p(const uint8_t* p)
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
static inline uint64_t rd_be64p(const uint8_t* p)
{
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
#elif defined(__GNUC__) || defined(__clang__)
    uint64_t v;
    memcpy(&v, p, 8);
    return __builtin_bswap64(v);
#elif defined(_MSC_VER)
    uint64_t v;
    memcpy(&v, p, 8);
    return _byteswap_uint64(v);
#else
    return ((uint64_t)rd_be32p(p) << 32) | (uint64_t)rd_be32p(p + 4);
#endif
}
static inline uint64_t va64(const uint8_t* vm, uint32_t ea) { return rd_be64p(vm + ea); }

static uint32_t g32(uint32_t ea)
{
    return rd_be32p(vm_base + ea);
}

/* ---- local-store writes (big-endian) ----------------------------------- */
static inline void wr_be32p(uint8_t* p, uint32_t v)
{
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    memcpy(p, &v, 4);
#else
    uint32_t be;
#if defined(__GNUC__) || defined(__clang__)
    be = __builtin_bswap32(v);
#elif defined(_MSC_VER)
    be = _byteswap_ulong(v);
#else
    be = (v >> 24) | ((v >> 8) & 0xFF00u) | ((v << 8) & 0xFF0000u) | (v << 24);
#endif
    memcpy(p, &be, 4);
#endif
}
static inline void wr_be16p(uint8_t* p, uint16_t v)
{
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    memcpy(p, &v, 2);
#else
    uint16_t be;
#if defined(__GNUC__) || defined(__clang__)
    be = __builtin_bswap16(v);
#elif defined(_MSC_VER)
    be = _byteswap_ushort(v);
#else
    be = (uint16_t)((v >> 8) | (v << 8));
#endif
    memcpy(p, &be, 2);
#endif
}
static inline void ls32(uint8_t* ls, uint32_t o, uint32_t v) { wr_be32p(ls + o, v); }
static inline void ls16(uint8_t* ls, uint32_t o, uint16_t v) { wr_be16p(ls + o, v); }

/* CellSpursJobHeader, 48 B — job_descriptor.h */
enum {
    JH_EA_BINARY           = 0x00,   /* be u64; low bit = CACHE_INHIBIT flag */
    JH_SIZE_BINARY         = 0x08,   /* be u16; bytes >> 4                   */
    JH_SIZE_DMA_LIST       = 0x0A,   /* be u16; input list size in BYTES     */
    JH_EA_HIGH_INPUT       = 0x0C,
    JH_USE_INOUT_BUFFER    = 0x10,
    JH_SIZE_IN_OR_INOUT    = 0x14,
    JH_SIZE_OUT            = 0x18,
    JH_SIZE_STACK          = 0x1C,   /* be u16; quadwords */
    JH_SIZE_SCRATCH        = 0x1E,   /* be u16; quadwords */
    JH_EA_HIGH_CACHE       = 0x20,
    JH_SIZE_CACHE_DMA_LIST = 0x24,   /* be u32; bytes */
    JH_JOB_TYPE            = 0x2C,
    JH_SIZE                = 0x30,
};

/* CellSpursJobContext2, 48 B — job_context_types.h. SPU pointers are 32-bit LS
 * offsets and the struct lives in local store, so every field is big-endian. */
enum {
    JC_IO_BUFFER          = 0x00,
    JC_CACHE_BUFFER       = 0x04,   /* void *cacheBuffer[4] */
    JC_SIZE_JOB_DESC      = 0x14,   /* sizeJobDescriptor:4 + pad:28 */
    JC_NUM_IO_BUFFER      = 0x18,
    JC_NUM_CACHE_BUFFER   = 0x1A,
    JC_O_BUFFER           = 0x1C,
    JC_S_BUFFER           = 0x20,
    JC_DMA_TAG            = 0x24,
    JC_EA_JOB_DESCRIPTOR  = 0x28,   /* be u64 */
    JC_SIZE               = 0x30,
};

#define ALIGN1024(x)  (((x) + 1023u) & ~1023u)
#define JOB_DMA_TAG   20u          /* "one of: {20,21}" — job_context_types.h */
#define JOB_STACK_DEFAULT 8192u    /* _cellSpursCheckJob's sizeStack==0 default */

/* Local store of the most recent job, kept alive past the run.
 *
 * A title can poll the SPU that runs a job chain with sys_spu_thread_read_LS,
 * identifying it by the CHAIN HANDLE rather than an lv2 thread id -- Tokyo
 * Jungle reads its bus counts that way, 45k polls of offset 0 in a 45 s run.
 * The job context is a stack local, so by the time the PPU looks there is
 * nothing to read and every poll fails. Retain the store and let the syscall
 * resolve a chain handle to it. */
static _Alignas(64) uint8_t s_job_ls[SPU_LS_SIZE];
static int      s_job_ls_valid;
uint32_t        g_spurs_job_ls_handle;   /* set by the chain walker */

const uint8_t* spurs_job_ls_for_handle(uint32_t handle)
{
    if (!s_job_ls_valid || !handle || handle != g_spurs_job_ls_handle) return 0;
    return s_job_ls;
}

/* Last outbound mailbox posted by a finished job (see below). */
/* THREAD-LOCAL. A job's answer is read back by the completion event that
 * follows it, and jc_execute signals immediately after each job -- but the walk
 * runs on whichever guest thread drives the chain, and more than one can be in
 * flight. As plain globals these were clobbered between a job finishing and its
 * own completion being pushed, so a query could be answered with an unrelated
 * job's mailbox. Per-thread keeps each job paired with its own answer. */
#ifdef _WIN32
#  define SPURS_JOB_TLS __declspec(thread)
#else
#  define SPURS_JOB_TLS __thread
#endif
SPURS_JOB_TLS uint32_t g_spurs_job_mbox, g_spurs_job_mbox_intr;
/* The command this job ran, read from its own command block. Only a query
 * expects an answer back through the completion event. */
SPURS_JOB_TLS uint32_t g_spurs_job_cmd;
SPURS_JOB_TLS int g_spurs_job_mbox_valid;

/* Diagnostic / trace flags, resolved once into one bitmask. */
enum {
    JOB_CFG_DESCDUMP  = 1u << 0,   /* SPURS_JOB_DESCDUMP=true */
    JOB_CFG_DESCDUMP2 = 1u << 1,   /* SPURS_JOB_DESCDUMP>=2   */
    JOB_CFG_DUMP      = 1u << 2,   /* SPURS_JOB_DUMP          */
    JOB_CFG_MBOX      = 1u << 3,   /* SPURS_JOB_MBOX          */
    JOB_CFG_INITED    = 1u << 31,
};
static unsigned s_job_cfg;
static __attribute__((noinline, cold)) unsigned job_cfg_init(void)
{
    unsigned f = JOB_CFG_INITED;
    const char* e = getenv("SPURS_JOB_DESCDUMP");
    if (e) {
        f |= JOB_CFG_DESCDUMP;
        if (atoi(e) >= 2) f |= JOB_CFG_DESCDUMP2;
    }
    if (getenv("SPURS_JOB_DUMP")) f |= JOB_CFG_DUMP;
    if (getenv("SPURS_JOB_MBOX")) f |= JOB_CFG_MBOX;
    __atomic_store_n(&s_job_cfg, f, __ATOMIC_RELEASE);
    return f;
}
static inline unsigned job_cfg(void)
{
    unsigned f = __atomic_load_n(&s_job_cfg, __ATOMIC_ACQUIRE);
    if (__builtin_expect(!(f & JOB_CFG_INITED), 0)) f = job_cfg_init();
    return f;
}

static __attribute__((noinline, cold)) void job_log_bad_binary(uint32_t job_ea, uint32_t size_bin)
{
    fprintf(stderr, "[spurs-job] job 0x%08X: bad sizeBinary=%u -- not run\n",
            job_ea, size_bin);
}
static __attribute__((noinline, cold)) void job_log_regions_warn(uint32_t job_ea,
                                                                 uint32_t p, uint32_t ctx_ls)
{
    fprintf(stderr, "[spurs-job] job 0x%08X: WARNING regions reach 0x%X, "
                    "past the context at 0x%X\n", job_ea, p, ctx_ls);
}
static __attribute__((noinline, cold)) void job_log_layout(
    uint32_t job_ea, uint32_t ea_bin, uint32_t size_bin,
    uint32_t io_ls, uint32_t size_io, uint32_t n_dma, uint32_t io_used,
    uint32_t out_ls, uint32_t size_out, uint32_t s_ls, uint32_t size_scr,
    uint32_t stack_top, uint32_t size_stk, uint32_t n_cache,
    uint32_t ctx_ls, uint32_t desc_ls, uint32_t dsz)
{
    fprintf(stderr,
        "[spurs-job] job 0x%08X: bin 0x%08X+%u -> LS 0 | io=0x%05X(%u, %u dma, %u used)"
        " out=0x%05X(%u) scratch=0x%05X(%u) stack_top=0x%05X(%u) cache=%u"
        " ctx=0x%05X desc=0x%05X(%u)\n",
        job_ea, ea_bin, size_bin, io_ls, size_io, n_dma, io_used,
        out_ls, size_out, s_ls, size_scr, stack_top, size_stk, n_cache,
        ctx_ls, desc_ls, dsz);
}
static __attribute__((noinline, cold)) void job_log_enter(const spu_context* ctx, int image_id)
{
    fprintf(stderr, "[spurs-job] ENTER r3=%08X r4=%08X r1=%08X entry-fn image=%d\n",
            ctx->gpr[3]._u32[0], ctx->gpr[4]._u32[0], ctx->gpr[1]._u32[0],
            image_id);
}

/* SPURS_JOB_DESCDUMP: hexdump the guest job descriptor (level 2 also follows
 * plausible guest EAs in the user data). Cold and out of line. */
static __attribute__((noinline, cold)) void job_dump_descriptor(uint32_t job_ea,
                                                                uint32_t dsz,
                                                                unsigned cfg)
{
    static int _d = 0;
    if (!(_d < 4 && _d++ < 4)) return;
    const uint8_t* const vm = vm_base;
    fprintf(stderr, "[spurs-job] desc @0x%08X (%u bytes):", job_ea, dsz);
    for (uint32_t o = 0; o < dsz && o < 128; o += 4) {
        if ((o & 31) == 0) fprintf(stderr, "\n    +%02X:", o);
        fprintf(stderr, " %08X", g32(job_ea + o));
    }
    fprintf(stderr, "\n");
    if (cfg & JOB_CFG_DESCDUMP2) {
        for (uint32_t o = JH_SIZE; o < dsz && o < 128; o += 4) {
            uint32_t v = g32(job_ea + o);
            if (v < 0x10000u || v >= 0xD0000000u) continue;
            fprintf(stderr, "[spurs-job]   user+0x%02X -> 0x%08X:", o, v);
            for (uint32_t q = 0; q < 8; q++)
                fprintf(stderr, " %08X", rd_be32p(vm + (uint32_t)(v + q * 4)));
            fprintf(stderr, "\n");
        }
    }
}

/* SPURS_JOB_DUMP pre-run probe: user data and the command block/worktable.
 * Returns the command-block EA if one was dumped, for the post-run diff. */
static __attribute__((noinline, cold)) uint32_t job_dump_pre(uint32_t job_ea)
{
    const uint8_t* const vm = vm_base;
    uint64_t ud  = va64(vm, job_ea + JH_SIZE);          /* desc+0x30 */
    uint32_t cmd = (uint32_t)ud;                        /* low word = EA */
    fprintf(stderr, "[spurs-job] job 0x%08X userdata: %016llX %016llX %016llX %016llX\n",
            job_ea, (unsigned long long)ud,
            (unsigned long long)va64(vm, job_ea + JH_SIZE + 8),
            (unsigned long long)va64(vm, job_ea + JH_SIZE + 16),
            (unsigned long long)va64(vm, job_ea + JH_SIZE + 24));
    uint32_t dump_cmd = 0;
    if (cmd && cmd < 0x50000000u) {
        dump_cmd = cmd;
        fprintf(stderr, "[spurs-job]   cmdblock @0x%08X:", cmd);
        for (int o = 0; o < 64; o += 4) {
            if ((o & 15) == 0) fprintf(stderr, "\n      +%02X:", o);
            fprintf(stderr, " %08X", g32(cmd + (uint32_t)o));
        }
        fprintf(stderr, "\n");
        uint32_t tbl = g32(cmd + 0x1C);
        if (tbl && tbl < 0x50000000u) {
            fprintf(stderr, "[spurs-job]   worktable @0x%08X (n=%u):", tbl, g32(cmd + 0x24));
            for (int o = 0; o < 96; o += 4) {
                if ((o & 15) == 0) fprintf(stderr, "\n      +%02X:", o);
                fprintf(stderr, " %08X", g32(tbl + (uint32_t)o));
            }
            fprintf(stderr, "\n");
        }
    }
    fflush(stderr);
    return dump_cmd;
}

static __attribute__((noinline, cold)) void job_log_mbox(uint32_t job_ea)
{
    static int n = 0;
    if ((n < 16 && n++ < 16) && g_spurs_job_mbox_valid)
        fprintf(stderr, "[spurs-job] job 0x%08X posted mbox=0x%08X intr=0x%08X\n",
                job_ea, g_spurs_job_mbox, g_spurs_job_mbox_intr);
}

static __attribute__((noinline, cold)) void job_dump_exit(uint32_t job_ea,
                                                          const spu_context* ctx,
                                                          uint32_t dump_cmd)
{
    fprintf(stderr, "[spurs-job] job 0x%08X exit: status=0x%X stop=0x%X pc=0x%05X\n",
            job_ea, ctx->status, ctx->stop_code, ctx->pc);
    if (dump_cmd) {
        fprintf(stderr, "[spurs-job]   cmdblock @0x%08X AFTER:", dump_cmd);
        for (int o = 0; o < 64; o += 4) {
            if ((o & 15) == 0) fprintf(stderr, "\n      +%02X:", o);
            fprintf(stderr, " %08X", g32(dump_cmd + (uint32_t)o));
        }
        fprintf(stderr, "\n");
    }
    fflush(stderr);
}

int spu_run_spurs_job(spu_lifted_entry_fn entry, int image_id,
                      uint32_t job_ea, uint32_t job_desc_size)
{
    if (!entry || !job_ea || !vm_base) return -1;

    const uint8_t* const vm = vm_base;
    const unsigned cfg = job_cfg();

    /* ---- descriptor ---------------------------------------------------- */
    /* One base pointer for every header field; adjacent be32 fields whose
     * values are both needed are read as one be64 pair. */
    const uint8_t* const jd = vm + job_ea;
    uint32_t ea_bin   = (uint32_t)(rd_be64p(jd + JH_EA_BINARY) & ~1ull);
    /* sizeBinary/sizeDmaList (and stack/scratch) are adjacent be16 pairs:
     * one be32 read each instead of two be16 reads. */
    uint32_t bin_dma  = rd_be32p(jd + JH_SIZE_BINARY);
    uint32_t size_bin = (bin_dma >> 16) << 4;
    uint32_t n_dma    = (bin_dma & 0xFFFFu) >> 3;
    uint64_t io_pair  = rd_be64p(jd + JH_USE_INOUT_BUFFER);
    uint32_t use_io   = (uint32_t)(io_pair >> 32);
    uint32_t size_io  = (uint32_t)io_pair;
    uint64_t out_ss   = rd_be64p(jd + JH_SIZE_OUT);
    uint32_t size_out = (uint32_t)(out_ss >> 32);
    uint32_t stk_scr  = (uint32_t)out_ss;
    uint32_t size_stk = (stk_scr >> 16) << 4;
    uint32_t size_scr = (stk_scr & 0xFFFFu) << 4;
    uint32_t n_cache  = rd_be32p(jd + JH_SIZE_CACHE_DMA_LIST) >> 3;

    if (n_cache > 4) n_cache = 4;                    /* jm2 caps at 4 */
    if (!size_stk) size_stk = JOB_STACK_DEFAULT;
    if (!size_bin || size_bin > SPU_LS_SIZE) {
        job_log_bad_binary(job_ea, size_bin);
        return -1;
    }

    /* Build the job directly in its execution context's local store: the
     * non-LS context fields are zeroed, the LS tail beyond the binary is
     * zero-filled once, then regions are staged in place. The binary bytes
     * themselves are copied over, so don't clear that prefix first. This
     * replaces the old calloc'd staging buffer (a second full LS clear, a
     * 256 KB copy into ctx and a free) without changing any final LS byte. */
    spu_context ctx;
    const size_t ls_off = offsetof(spu_context, ls_store);
    memset(&ctx, 0, ls_off);
    memset((uint8_t*)&ctx + ls_off + SPU_LS_SIZE, 0,
           sizeof(ctx) - ls_off - SPU_LS_SIZE);
    ctx.ls = ctx.ls_store;
    uint8_t* const ls = ctx.ls;
    /* One first-4 gate for both capped logs below (layout + enter), taken
     * here so io_used can skip its steady-state accumulation: it is only
     * ever read by the layout log. */
    static int s_first4;
    const int first4 = s_first4 < 4;
    if (first4) s_first4++;

    /* ---- binary at LS 0 (PIC, so delta 0 keeps the lifted addresses) ---- */
    memcpy(ls, vm + ea_bin, size_bin);
    memset(ls + size_bin, 0, SPU_LS_SIZE - size_bin);

    /* ---- regions, following _cellSpursCheckJob's own arithmetic --------- */
    uint32_t p         = ALIGN1024(size_bin);
    /* Same rule as the scratch pointer: these are REGION BASES and stay valid
     * when the region is empty. NULL invites the job to dereference 0 -- and
     * since the job binary loads at LS 0, reading through a null base returns
     * the job's OWN INSTRUCTION WORDS. That is exactly what Tokyo Jungle's
     * wedged jobs were doing: each spun DMAing to the word at offset 0x64 of
     * its own image, which is why the addresses were misaligned and looked
     * like floats -- they were opcodes. */
    uint32_t io_ls     = p;                p += ALIGN1024(size_io);
    uint32_t out_ls    = p;                p += ALIGN1024(size_out);
    if (use_io && !out_ls) out_ls = io_ls;    /* in-out: output shares ioBuffer */
    uint32_t ss_size   = ALIGN1024(size_scr + size_stk);
    /* The scratch pointer is the BASE OF THE SCRATCH+STACK BLOCK, and it is
     * valid even when sizeScratch is 0 -- a zero-length buffer still has an
     * address. Handing the job a NULL here meant it dereferenced 0 and read
     * ITS OWN CODE as data: every wedged job in Tokyo Jungle was loading a
     * word from LS 0x64 and using that SPU instruction word as a DMA address,
     * which is why the addresses looked like misaligned floats. */
    uint32_t s_ls      = p;
    uint32_t stack_top = p + ss_size;
    p += ss_size;

    /* ---- cache-hinted read-only inputs ---------------------------------- */
    uint32_t dma_base   = job_ea + JH_SIZE;          /* input list ... */
    uint32_t cache_base = dma_base + n_dma * 8u;     /* ... then cache list */
    uint32_t cache_ls[4] = { 0, 0, 0, 0 };
    const uint8_t* cep = vm + cache_base;
    for (uint32_t i = 0; i < n_cache; i++, cep += 8) {
        uint64_t e   = rd_be64p(cep);
        uint32_t sz  = (uint32_t)(e >> 32);
        uint32_t eal = (uint32_t)e;
        if (!sz || !eal) continue;
        if (p > SPU_LS_SIZE || sz > SPU_LS_SIZE - p) break;
        cache_ls[i] = p;
        memcpy(ls + p, vm + eal, sz);
        p += ALIGN1024(sz);
    }

    /* ---- input DMA list -> ioBuffer, each entry 16-byte aligned ---------- */
    uint32_t io_cur = io_ls, io_used = 0;
    const uint8_t* dep = vm + dma_base;
    for (uint32_t i = 0; i < n_dma; i++, dep += 8) {
        uint64_t e   = rd_be64p(dep);
        uint32_t sz  = (uint32_t)((e >> 32) & 0x7FFFu);
        uint32_t eal = (uint32_t)e;
        if (!sz || !eal) continue;
        /* io_ls is ALIGN1024(size_bin) with size_bin != 0, so it is never 0. */
        if (io_cur > SPU_LS_SIZE || sz > SPU_LS_SIZE - io_cur) break;
        memcpy(ls + io_cur, vm + eal, sz);
        const uint32_t al = (sz + 15u) & ~15u;
        io_cur  += al;
        if (first4) io_used += al;
    }

    /* ---- context + descriptor, parked above the job's memory region ------
     * jm2 keeps these in its own bss (outside job memory); we load the job at
     * LS 0, so the top of LS is the equivalent free space. */
    uint32_t desc_ls = SPU_LS_SIZE - 0x400;     /* descriptors are <= 1024 B */
    uint32_t ctx_ls  = desc_ls - 0x40;          /* CellSpursJobContext2, 48 B */
    uint32_t dsz     = job_desc_size ? job_desc_size : 256u;
    if (dsz > 0x400) dsz = 0x400;
    if (__builtin_expect(p > ctx_ls, 0))
        job_log_regions_warn(job_ea, p, ctx_ls);
    memcpy(ls + desc_ls, jd, dsz);

    /* CellSpursJobContext2's fields tile the full 48 B (0x00..0x2F) with no
     * gaps and every byte is written below, so write it straight into LS
     * instead of staging a stack block and copying it in. */
    { uint8_t* const jc = ls + ctx_ls;
      ls32(jc, JC_IO_BUFFER, io_ls);
      for (int i = 0; i < 4; i++)
          ls32(jc, JC_CACHE_BUFFER + (uint32_t)i * 4u, cache_ls[i]);
      /* sizeJobDescriptor:4 is the first bitfield of a big-endian u32, so it
       * occupies the TOP 4 bits. 0 means 64 bytes, otherwise n*128. */
      ls32(jc, JC_SIZE_JOB_DESC,
           (dsz == 64 ? 0u : (dsz / 128u) & 0xFu) << 28);
      ls16(jc, JC_NUM_IO_BUFFER,    (uint16_t)n_dma);
      ls16(jc, JC_NUM_CACHE_BUFFER, (uint16_t)n_cache);
      ls32(jc, JC_O_BUFFER, out_ls);
      ls32(jc, JC_S_BUFFER, s_ls);
      ls32(jc, JC_DMA_TAG,  JOB_DMA_TAG);
      ls32(jc, JC_EA_JOB_DESCRIPTOR,     0);
      ls32(jc, JC_EA_JOB_DESCRIPTOR + 4, job_ea);
    }

    /* ---- enter the job -------------------------------------------------- */
    ctx.image_id = image_id;
    ctx.gpr[1]._u32[0] = (stack_top - 16u) & ~15u;   /* SPU stack grows down */
    /* Link register: where the job returns when it is done. The job manager
     * would pass an address inside itself; 0 makes the job re-enter its own
     * entry at LS 0 and run a bogus second lap. */
    ctx.gpr[0]._u32[0] = 0x3FF00u;                   /* SPU_JOB_RETURN_LS */
    ctx.gpr[3]._u32[0] = ctx_ls;                     /* CellSpursJobContext2* */
    ctx.gpr[4]._u32[0] = desc_ls;                    /* CellSpursJob256*      */

    /* All pre-run logging/probes share one cold branch. */
    uint32_t dump_cmd = 0;
    if (__builtin_expect(first4 || (cfg & (JOB_CFG_DESCDUMP | JOB_CFG_DUMP)) != 0, 0)) {
        if (first4)
            job_log_layout(job_ea, ea_bin, size_bin, io_ls, size_io, n_dma, io_used,
                           out_ls, size_out, s_ls, size_scr, stack_top, size_stk,
                           n_cache, ctx_ls, desc_ls, dsz);
        if ((cfg & JOB_CFG_DESCDUMP) != 0)
            job_dump_descriptor(job_ea, dsz, cfg);
        /* LBP job protocol probe (SPURS_JOB_DUMP): the game's one shared job
         * binary ("JOBCRT Ver13" crt + main @0x1570) reads a be u64 EA out of
         * the descriptor's USER DATA at +0x30, GETs a 128-byte command block
         * from it, then jump-tables on the command TYPE (word1 of the block,
         * cases 0..5). Dump the user data + command block so the bail path is
         * attributable. */
        if ((cfg & JOB_CFG_DUMP) != 0)
            dump_cmd = job_dump_pre(job_ea);
        if (first4)
            job_log_enter(&ctx, image_id);
    }
    /* NOTE: after its work the job's runtime jumps to LS 0 ("return to the
     * jm2 kernel" -- real layout has the kernel at 0, jobs above; we load the
     * job at 0). That second lap re-enters the job's crt with dead registers
     * and trips its parameter guard, which HALTS -- ending the run. So the
     * HALT-ASSERT heqi 0x1650 seen once per jm2 job is NORMAL COMPLETION
     * noise, not a failure: the job's real work finished before the jump. */
    spu_run_with_halt(entry, &ctx);

    /* Capture the job's outbound mailbox. These are LS POINTERS TO STRINGS for
     * the SPU printf service, NOT query results -- value 0x83C0 from the sound
     * job points at " compressor, 1/n..." inside its own image. An earlier
     * comment here claimed they carried the title's bus counts; they do not,
     * and feeding them into the completion event turned 0x40000000 into a 1 GB
     * allocation request. Kept because the printf service needs them. */
    memcpy(s_job_ls, ctx.ls_store, SPU_LS_SIZE);   /* keep the store readable */
    s_job_ls_valid = 1;

    g_spurs_job_mbox      = spu_channel_has_data(&ctx.ch_out_mbox)
                          ? ctx.ch_out_mbox.value : 0;
    g_spurs_job_mbox_intr = spu_channel_has_data(&ctx.ch_out_intr_mbox)
                          ? ctx.ch_out_intr_mbox.value : 0;
    g_spurs_job_mbox_valid = g_spurs_job_mbox || g_spurs_job_mbox_intr;
    { uint32_t _cb = rd_be32p(jd + 0x4C);
      g_spurs_job_cmd = _cb ? (rd_be32p(vm + _cb) >> 16) : 0; }
    if (__builtin_expect((cfg & (JOB_CFG_MBOX | JOB_CFG_DUMP)) != 0, 0)) {
        if ((cfg & JOB_CFG_MBOX) != 0)
            job_log_mbox(job_ea);
        if ((cfg & JOB_CFG_DUMP) != 0)
            job_dump_exit(job_ea, &ctx, dump_cmd);
    }

    spu_coh_unregister(&ctx);   /* stack local: out of the reserver set */
    return 0;
}
