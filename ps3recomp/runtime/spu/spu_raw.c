/*
 * ps3recomp - raw SPU: the 0xE0000000 MMIO window and the sys_raw_spu_* syscalls.
 *
 * See spu_raw.h for the memory map. The short version: lv2 hands the process a
 * physical SPU, maps its local store and problem-state registers into the address
 * space, and then gets out of the way. Everything after sys_raw_spu_create is
 * ordinary loads and stores by the PPU:
 *
 *      *(u32*)(base + 0x44034) = start_pc;      // SPU_NPC
 *      *(u32*)(base + 0x4401C) = 1;             // SPU_RunCntl  -> the SPU starts
 *      while (!(*(u32*)(base + 0x44014) & 0xFF))  ;  // poll SPU_MBox_Status
 *      u32 reply = *(u32*)(base + 0x44004);     // SPU_Out_MBox
 *
 * which is why this cannot live in the SPURS workload layer: there is no dispatch
 * call to intercept. The only interception points are the loads and stores
 * themselves, so vm_write32/vm_read32 call in here for addresses in the window's
 * PROBLEM STATE (local store stays on the plain memory fast path -- it is the bulk
 * of the traffic and needs no side effects).
 *
 * Which lifted image runs: the guest imports its SPU ELF with
 * _sys_spu_image_import before starting the SPU, so spu_raw_note_image()
 * fingerprints that ELF the same way the offline extractor does (FNV-1a-64 over
 * the exact file bytes) and looks it up in the shared workload registry. The port
 * registers its lifted entries there as usual -- see a title's src/spu_images.c.
 * That keeps raw SPUs on exactly the same registration mechanism as SPURS jobs
 * instead of inventing a second one.
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE)
#  define _POSIX_C_SOURCE 200809L   /* nanosleep in spu_intr.inc under strict -std=c11 */
#endif

#include "spu_raw.h"
#include "spu_context.h"
#include "spu_workload.h"
#include "spu_lifted_job.h"
#include "../syscalls/lv2_syscall_table.h"
#include "../../include/ps3emu/error_codes.h"
#include "ps3emu/nid.h"      /* ps3_compute_nid */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>      /* nanosleep, in the POSIX half of spu_intr.inc */

#ifdef _WIN32
#include <windows.h>
#endif

extern uint8_t* vm_base;
extern int g_spu_force_ch_block;              /* spu_channels.c */
extern int spu_run_with_halt(void (*)(spu_context*), spu_context*);
/* For attributing an MMIO store to the guest code that made it. */
#include "../ppu/ppu_context.h"
/* Match ppu_tls.h's native TLS model instead of ppu_context.h's plain __thread:
 * under -fPIC a plain __thread access to the per-thread spin counter below
 * emits a general-dynamic __tls_get_addr call on every mailbox-status poll. */
#if defined(_MSC_VER) || (defined(_WIN32) && defined(__clang__))
#  define RAW_TLS __declspec(thread)
#elif defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
#  define RAW_TLS __thread __attribute__((tls_model("initial-exec")))
#else
#  define RAW_TLS __thread
#endif
/* A file-local TLS variable needs no GOT/TPOFF indirection in our static/PIE
 * output: local-exec turns each poll's spin-counter access into one direct
 * %fs/%tpidr offset on GCC too. Keep initial-exec for shared-PIC builds where
 * local-exec is not linkable. */
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__PIE__) || !defined(__PIC__))
#  define RAW_TLS_LOCAL __thread __attribute__((tls_model("local-exec")))
#else
#  define RAW_TLS_LOCAL RAW_TLS
#endif
extern RAW_TLS ppu_context* g_active_ctx;
extern void ps3_hle_register_ctx(uint32_t nid, const char* name,
                                 void (*fn)(ppu_context*));

/* Run-control values written to SPU_RunCntl. */
#define RUNCNTL_STOP  0x0u
#define RUNCNTL_RUN   0x1u

/* SPU_MBox_Status field layout: [7:0] out count, [15:8] in free slots,
 * [23:16] out-interrupt count.
 *
 * Hardware's PPU->SPU mailbox is four deep and the guest polls the free-slot
 * field before every write. This once advertised ONE, because spu_channel held
 * a single value. It now advertises the hardware four, while the queue behind
 * it buffers far more (SPU_CHANNEL_CAP) -- because an MMIO store cannot be
 * refused, so anything that does not fit is lost rather than stalled. */
#if defined(__GNUC__) || defined(__clang__)
#  define RAW_NOINLINE static __attribute__((noinline))
#  define RAW_COLD     static __attribute__((noinline, cold))
#  define RAW_INLINE   static inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#  define RAW_NOINLINE static __declspec(noinline)
#  define RAW_COLD     static __declspec(noinline)
#  define RAW_INLINE   static __forceinline
#else
#  define RAW_NOINLINE static
#  define RAW_COLD     static
#  define RAW_INLINE   static inline
#endif

/* Defined in spu_intr.inc, included below; used by the mailbox hook above it.
 * Keep the tag-table scan out of the mailbox hook so the common path stays
 * small even when the interrupt mask has a matching status bit. */
#if defined(__GNUC__) || defined(__clang__)
static __attribute__((noinline)) void ps3_intr_raise(uint32_t tag);
#else
static void ps3_intr_raise(uint32_t tag);
#endif

#define SPU_RAW_IN_MBOX_DEPTH  SPU_IN_MBOX_HW_DEPTH
/* Advertise the HARDWARE free-slot count, not the buffer's. The queue is
 * deliberately deeper than hardware (see SPU_CHANNEL_CAP) because an MMIO store
 * cannot be refused, so `count` can exceed the hardware depth; clamp rather
 * than underflow the subtraction into a huge "free" value. Arithmetic mask
 * form: one load of `n`, no branch. */
RAW_INLINE uint32_t spu_in_mbox_free(uint32_t n)
{
    return (SPU_RAW_IN_MBOX_DEPTH - n) &
           (uint32_t)-(int32_t)(n < SPU_RAW_IN_MBOX_DEPTH);
}
#define SPU_IN_MBOX_FREE(n)     spu_in_mbox_free(n)
/* in_free is always 0..SPU_RAW_IN_MBOX_DEPTH (<= 4), so it is already an
 * 8-bit field; nesting it with the masked interrupt count avoids a redundant
 * byte mask in the mailbox-status construction on every poll. */
#define MBOX_STATUS(out_n, in_free, intr_n) \
    (((uint32_t)(out_n) & 0xFFu) | \
     ((((uint32_t)(in_free) | (((uint32_t)(intr_n) & 0xFFu) << 8))) << 8))

typedef struct raw_spu {
    _Alignas(64) int used;
    uint32_t     base;          /* guest EA of the 1 MB window */
    spu_context* ctx;
    spu_lifted_entry_fn entry;  /* lifted code for the image loaded into this SPU */
    uint32_t     intrtag;
    uint32_t     int_mask;
    uint32_t     int_stat;
    volatile long started;      /* the host thread is live */
    /* Contiguous LS runs filled by proxy GETs since the last start: a program
     * streamed in this way is resolved by fingerprinting a run (raw_spu_start). */
    uint32_t     get_lo[8], get_hi[8];
    int          get_runs;
#ifdef _WIN32
    HANDLE       thread;
#endif
} raw_spu;

/* 128-byte stride isolation keeps each SPU record on its own line on hosts
 * with 128-byte cache lines (Apple ARM64) as well as x86's 64-byte lines. */
static _Alignas(128) raw_spu s_spu[SPU_RAW_COUNT];

/* One relaxed load per call once resolved; the getenv() work lives in the
 * cold noinline branch only. All diagnostic env flags are cached the same way
 * so a hot MMIO path never calls getenv()/atoi() and never carries their stack
 * frames. */
RAW_COLD int raw_env_flag_slow(int* slot, const char* name)
{
    int cur = getenv(name) ? 1 : 0;
    __atomic_store_n(slot, cur, __ATOMIC_RELAXED);
    return cur;
}

RAW_INLINE int raw_env_flag_once(int* slot, const char* name)
{
    int cur = __atomic_load_n(slot, __ATOMIC_RELAXED);
    if (__builtin_expect(cur < 0, 0)) return raw_env_flag_slow(slot, name);
    return cur;
}

static int s_raw_dbg = -1;
RAW_INLINE int dbg(void)
{
    return raw_env_flag_once(&s_raw_dbg, "SPU_RAW_DBG");
}

RAW_INLINE int raw_dbg_mbox(void)
{
    static int v = -1;
    return raw_env_flag_once(&v, "SPU_DBG_MBOX");
}

/* File-scope cached counters: the hot paths test `!= 0` (resolved-disabled is
 * exactly 0; -1 means "resolve once" or "enabled") with no lazy-init call in
 * the hot function body, then tail-call a cold resolver+worker on first use
 * or when the diagnostic is on. */
static int s_mbox_chain_cap = -1;
static int s_sigstat_n = -1;

RAW_COLD int raw_mbox_chain_cap_slow(int* slot)
{
    const char* e = getenv("SPU_MBOX_CHAIN");
    int cur = e ? atoi(e) : 0;
    __atomic_store_n(slot, cur, __ATOMIC_RELAXED);
    return cur;
}

RAW_INLINE int raw_mbox_chain_cap(void)
{
    int cur = __atomic_load_n(&s_mbox_chain_cap, __ATOMIC_RELAXED);
    if (__builtin_expect(cur < 0, 0)) return raw_mbox_chain_cap_slow(&s_mbox_chain_cap);
    return cur;
}

RAW_COLD int raw_sigstat_n_slow(int* slot)
{
    const char* e = getenv("SPU_SIGSTAT");
    int cur = 0;
    if (e) {
        int v = atoi(e);
        cur = v > 0 ? v : 256;
    }
    __atomic_store_n(slot, cur, __ATOMIC_RELAXED);
    return cur;
}

RAW_INLINE int raw_sigstat_n(void)
{
    int cur = __atomic_load_n(&s_sigstat_n, __ATOMIC_RELAXED);
    if (__builtin_expect(cur < 0, 0)) return raw_sigstat_n_slow(&s_sigstat_n);
    return cur;
}

RAW_INLINE int raw_dump_enabled(void)
{
    static int v = -1;
    return raw_env_flag_once(&v, "SPU_RAW_DUMP");
}

/* ---------------------------------------------------------------------------
 * Register access.
 *
 * The registers ARE guest memory, so they are read and written here directly
 * rather than through vm_read32/vm_write32 -- those are the functions that call
 * into this file, and routing back through them would recurse.
 * -----------------------------------------------------------------------*/
static inline uint32_t raw_bswap32(uint32_t v)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap32(v);
#elif defined(_MSC_VER)
    return _byteswap_ulong(v);
#else
    return (v >> 24) | ((v >> 8) & 0xFF00u) | ((v << 8) & 0xFF0000u) | (v << 24);
#endif
}

RAW_INLINE uint32_t be32_load_p(const uint8_t* base, uint32_t ea)
{
    uint32_t b;
    memcpy(&b, base + ea, 4);
    return raw_bswap32(b);
}

RAW_INLINE void be32_store_p(uint8_t* base, uint32_t ea, uint32_t v)
{
    uint32_t b = raw_bswap32(v);
    memcpy(base + ea, &b, 4);
}

RAW_INLINE uint32_t be32_load(uint32_t ea)
{
    return be32_load_p(vm_base, ea);
}

RAW_INLINE void be32_store(uint32_t ea, uint32_t v)
{
    be32_store_p(vm_base, ea, v);
}

RAW_COLD void raw_trace_store(unsigned spu, uint32_t off, uint32_t val, int width)
{
    fprintf(stderr, "[spu-raw] W spu%u +0x%05X = 0x%08X (w%d) from lr=0x%08X\n",
            spu, (unsigned)off, (unsigned)val, width,
            g_active_ctx ? (uint32_t)g_active_ctx->lr : 0);
}

RAW_COLD void raw_trace_out_mbox(uint32_t spu, int is_intr, uint32_t v)
{
    fprintf(stderr, "[spu-raw] spu%u out%s mbox = 0x%08X\n",
            spu, is_intr ? "-intr" : "", (unsigned)v);
}

RAW_COLD void raw_trace_out_read(unsigned spu, uint32_t v)
{
    fprintf(stderr, "[spu-raw] R spu%u OUT_MBOX -> 0x%08X\n",
            spu, (unsigned)v);
}

RAW_COLD void raw_trace_proxy_cmd(unsigned spu, uint32_t cmd, uint32_t lsa,
                                  uint32_t ea, uint32_t size)
{
    fprintf(stderr, "[spu-raw] spu%u proxy cmd=0x%02X lsa=0x%05X ea=0x%08X size=0x%X\n",
            spu, (unsigned)cmd, (unsigned)lsa, (unsigned)ea, (unsigned)size);
}

RAW_COLD void raw_trace_mbox_spin(raw_spu* s, spu_context* c)
{
    fprintf(stderr, "[spu-raw] PPU spinning on spu%u Mbox_Stat: spu pc=0x%05X "
                    "status=0x%X steps=%llu out=%u in=%u lr=0x%08X\n",
            (unsigned)(s - s_spu), (unsigned)(c->pc & SPU_LS_MASK),
            __atomic_load_n(&c->status, __ATOMIC_RELAXED), (unsigned long long)c->steps,
            (unsigned)__atomic_load_n(&c->ch_out_mbox.count, __ATOMIC_RELAXED),
            (unsigned)__atomic_load_n(&c->ch_in_mbox.count, __ATOMIC_RELAXED),
            g_active_ctx ? (uint32_t)g_active_ctx->lr : 0);
}

/* SPU_MBOX_CHAIN=<n>: the guest call chain behind each of the first n inbound
 * mailbox writes, per SPU. The back-chain LR slots are 0 under the fragment
 * model, so scan the stack for words in the lifted code range, the same idiom
 * [LWM-CONVOY] uses; compare the chain of the last write against an earlier
 * one to find the frame that stopped asking. Kept out of line so its 1200-byte
 * formatting buffer never inflates spu_raw_reg_store's frame. */
RAW_COLD void raw_trace_mbox_chain(raw_spu* s, uint32_t val)
{
    static int seen[SPU_RAW_COUNT];
    const int cap = raw_mbox_chain_cap();
    const uint32_t si = (uint32_t)(s - s_spu);
    if (!cap || si >= SPU_RAW_COUNT || seen[si] >= cap || !g_active_ctx) return;
    seen[si]++;
    uint32_t sp = (uint32_t)g_active_ctx->gpr[1];
    char b[1200];
    int p = snprintf(b, sizeof b,
                     "[mbox-chain] spu%u #%d val=0x%08X lr=0x%08X sp=0x%08X:",
                     si, seen[si], val, (uint32_t)g_active_ctx->lr, sp);
    uint32_t prev = 0;
    int found = 0;
    for (uint32_t a = sp; a < sp + 0x2000 && found < 32; a += 4) {
        uint32_t v = be32_load(a);
        if (v >= 0x00010000u && v < 0x00900000u && v != prev) {
            p += snprintf(b + p, sizeof(b) - p, " %08X", v);
            prev = v;
            found++;
        }
    }
    fprintf(stderr, "%s\n", b);
    fflush(stderr);
}

/* SPU_SIGSTAT=<n>: every n signal writes, print the per-SPU tally and last
 * value. Diagnoses the "PPU writes signals but the SPU sees none" class of
 * deadlock; out of line so the hot signal-write path only tests a cached int. */
RAW_COLD void raw_trace_sigstat(raw_spu* s, int wh, uint32_t val)
{
    static unsigned long long c[8][2];
    static unsigned long long n;
    static uint32_t last[8][2];
    const int ss = raw_sigstat_n();
    if (!ss) return;
    const unsigned sp = (unsigned)(s - s_spu) & 7u;
    c[sp][wh]++;
    last[sp][wh] = val;
    if ((++n % (unsigned long long)ss) == 0) {
        fprintf(stderr, "[sigstat] %llu writes;", n);
        for (unsigned q = 0; q < 8; q++)
            for (int k = 0; k < 2; k++)
                if (c[q][k])
                    fprintf(stderr, " spu%u.sig%d=%llu(last=0x%08X)",
                            q, k + 1, c[q][k], last[q][k]);
        fprintf(stderr, "\n");
        fflush(stderr);
    }
}

/* Publish into an already-based problem-state window pointer. Keeping the
 * window base as one pointer lets every register store use a constant
 * displacement instead of recomputing vm + base + offset per field. */
RAW_INLINE void publish_c_win(spu_context* c, uint8_t* win)
{
    if (!c) return;
    /* Snapshot the fields once: the guest-window stores may alias anything as
     * far as the compiler knows, so a second read of a channel field would
     * reload it from memory. The mailbox word is assembled before the stores
     * so the individual counts die early. */
    const uint32_t status = c->status;
    const uint32_t out_n  = c->ch_out_mbox.count;
    const uint32_t in_n   = c->ch_in_mbox.count;
    const uint32_t intr_n = c->ch_out_intr_mbox.count;
    const uint32_t mbox   = MBOX_STATUS(out_n, SPU_IN_MBOX_FREE(in_n), intr_n);
    be32_store_p(win, SPU_RAW_STATUS, status);
    be32_store_p(win, SPU_RAW_MBOX_STATUS, mbox);
    if (out_n)
        be32_store_p(win, SPU_RAW_OUT_MBOX, c->ch_out_mbox.value);
}

RAW_INLINE void publish_c(raw_spu* s, spu_context* c)
{
    if (!c) return;
    publish_c_win(c, vm_base + s->base);
}

RAW_INLINE void publish(raw_spu* s)
{
    publish_c(s, s->ctx);
}

/* ---------------------------------------------------------------------------
 * Outbound mailbox: the SPU wrote, the PPU is polling.
 *
 * spu_channels.c already calls g_spu_out_mbox_hook on every WrOutMbox /
 * WrOutIntrMbox, which is the only place a raw SPU's write can be seen without
 * touching the channel code. Chain whatever was there so a port that installs its
 * own delivery hook keeps working.
 * -----------------------------------------------------------------------*/
extern void (*g_spu_out_mbox_hook)(uint32_t group_id, uint32_t spu_id,
                                   int is_intr, uint32_t value);
static void (*s_prev_out_hook)(uint32_t, uint32_t, int, uint32_t);

/* Class-2 status bits, per CBEA: 0x1 is the SPU *interrupt* mailbox
 * (SPU_WrOutIntrMbox) and 0x10 is the plain outbound mailbox threshold.
 * ps1_netemu unmasks 0x3 -- interrupt mailbox plus stop-and-signal -- so
 * a plain WrOutMbox deliberately does NOT interrupt, and briefly mapping
 * it onto 0x1 made the handler run and then call read_puint_mb for a
 * message that was never in the privileged mailbox. */

static void raw_out_mbox_hook(uint32_t group, uint32_t spu_id, int is_intr, uint32_t v);

/* Cold debug path for raw_out_mbox_hook: doing the whole operation here keeps
 * spu_id/is_intr/v off the hot hook's live set and guarantees a single trace. */
RAW_COLD void raw_out_mbox_traced(uint32_t group, uint32_t spu_id, int is_intr, uint32_t v)
{
    if (spu_id < SPU_RAW_COUNT) {
        raw_spu* const s = &s_spu[spu_id];
        spu_context* const c = s->ctx;
        if (s->used && c) {
            uint8_t* const win = vm_base + s->base;
            be32_store_p(win, SPU_RAW_OUT_MBOX, v);
            const uint32_t bit = is_intr ? 0x1u : 0x10u;
            uint32_t st = __atomic_fetch_or(&s->int_stat, bit, __ATOMIC_RELEASE) | bit;
            if (__builtin_expect((st & __atomic_load_n(&s->int_mask, __ATOMIC_ACQUIRE)) != 0u, 0))
                ps3_intr_raise(s->intrtag);
            publish_c_win(c, win);
            raw_trace_out_mbox(spu_id, is_intr, v);
            return;
        }
    }
    if (s_prev_out_hook) s_prev_out_hook(group, spu_id, is_intr, v);
}

/* Slow env-resolution half: called only while s_raw_dbg is -1 (once) or when
 * the trace is enabled, so the hot hook tail-calls it without preserving
 * arguments across a lazy getenv() call in its own frame. */
RAW_COLD void raw_out_mbox_hook_slow(uint32_t group, uint32_t spu_id, int is_intr, uint32_t v)
{
    int d = __atomic_load_n(&s_raw_dbg, __ATOMIC_RELAXED);
    if (d < 0) d = raw_env_flag_slow(&s_raw_dbg, "SPU_RAW_DBG");
    if (d != 0) raw_out_mbox_traced(group, spu_id, is_intr, v);
    else        raw_out_mbox_hook(group, spu_id, is_intr, v);
}

/* Interrupt-raising half of raw_out_mbox_hook, outlined so the common
 * non-interrupt path keeps a zero-prologue frame and only tail-calls. */
RAW_NOINLINE void raw_out_mbox_with_intr(raw_spu* s, spu_context* c)
{
    ps3_intr_raise(s->intrtag);
    publish_c(s, c);
}

static void raw_out_mbox_hook(uint32_t group, uint32_t spu_id, int is_intr, uint32_t v)
{
    if (__builtin_expect(__atomic_load_n(&s_raw_dbg, __ATOMIC_RELAXED) != 0, 0)) {
        raw_out_mbox_hook_slow(group, spu_id, is_intr, v);
        return;
    }
    if (spu_id < SPU_RAW_COUNT) {
        raw_spu* const s = &s_spu[spu_id];
        /* Test used before loading ctx: an uncreated slot's context pointer is
         * dead, and this keeps the non-raw/unused path to one branch+load. */
        if (s->used) {
            spu_context* const c = s->ctx;
            if (c) {
                uint8_t* const win = vm_base + s->base;
                be32_store_p(win, SPU_RAW_OUT_MBOX, v);
                const uint32_t bit = is_intr ? 0x1u : 0x10u;
                uint32_t st = __atomic_fetch_or(&s->int_stat, bit, __ATOMIC_RELEASE) | bit;
                if (__builtin_expect((st & __atomic_load_n(&s->int_mask, __ATOMIC_ACQUIRE)) != 0u, 0)) {
                    raw_out_mbox_with_intr(s, c);
                    return;
                }
                publish_c_win(c, win);
                return;
            }
        }
    }
    if (s_prev_out_hook) s_prev_out_hook(group, spu_id, is_intr, v);
}

/* ---------------------------------------------------------------------------
 * The image the guest most recently imported.
 *
 * Called from the _sys_spu_image_import handler. The fingerprint is FNV-1a-64
 * over the exact ELF file bytes -- identical to what tools/extract_spu_images.py
 * hashes and what a port's registration passes to spu_workload_register_img -- so
 * a raw SPU resolves through the same registry as everything else. The file
 * length is derived from the section-header table end, which is where an SPU ELF
 * emitted by the SDK ends.
 * -----------------------------------------------------------------------*/
static spu_lifted_entry_fn s_pending_entry;
static int                 s_pending_image_id;
static uint32_t            s_pending_elf_entry;

void spu_raw_note_image(uint32_t src_ea, uint32_t entry)
{
    if (!vm_base) return;
    const uint8_t* e = vm_base + src_ea;
    uint32_t shoff = ((uint32_t)e[0x20] << 24) | ((uint32_t)e[0x21] << 16) |
                     ((uint32_t)e[0x22] << 8)  |  (uint32_t)e[0x23];
    uint32_t shentsz = ((uint32_t)e[0x2E] << 8) | e[0x2F];
    uint32_t shnum   = ((uint32_t)e[0x30] << 8) | e[0x31];
    uint32_t len = shoff + shentsz * shnum;
    if (!len || len > 0x100000u) return;          /* not a plausible SPU ELF */

    /* SPU_RAW_DUMP=<path>: write the image exactly as the guest presents it, so a
     * fingerprint that does not match the registered one can be diffed against the
     * file the offline extractor produced. */
    if (__builtin_expect(raw_dump_enabled() != 0, 0)) {
        const char* dp = getenv("SPU_RAW_DUMP");
        if (dp) { FILE* f = fopen(dp, "wb"); if (f) { fwrite(e, 1, len, f); fclose(f);
                  fprintf(stderr, "[spu-raw] dumped %u bytes to %s%c", len, dp, 10); } }
    }
    uint64_t fp = spu_workload_fingerprint(e, len);
    int image_id = 0;
    spu_lifted_entry_fn fn = spu_workload_find_img(fp, &image_id);
    s_pending_entry     = fn;
    s_pending_image_id  = image_id;
    s_pending_elf_entry = entry;

    fprintf(stderr, "[spu-raw] image_import src=0x%08X len=%u entry=0x%05X "
                    "fp=0x%016llX -> %s\n",
            src_ea, len, entry, (unsigned long long)fp,
            fn ? "lifted entry registered" : "NO LIFTED IMAGE (SPU will not run)");
    fflush(stderr);
}

/* ---------------------------------------------------------------------------
 * The SPU host thread
 * -----------------------------------------------------------------------*/
#ifdef _WIN32
static DWORD WINAPI raw_spu_thread(LPVOID arg)
{
    raw_spu* s = (raw_spu*)arg;
    spu_context* c = s->ctx;

    c->status = SPU_STATUS_RUNNING;
    publish(s);

    int halted = spu_run_with_halt(s->entry, c);

    /* A raw SPU that returns has executed `stop`. Report it the way hardware
     * does -- run bit clear, stop bit set, stop code in the high half -- so the
     * PPU's status poll sees a real termination instead of a stuck 'running'. */
    c->status = SPU_STATUS_STOPPED_BY_STOP | (c->stop_code << 16);
    /* Stop-and-signal is an INTERRUPT, not just a status change. This is how a
     * raw SPU asks the PPU for something: `stop <code>`, the PPU takes the
     * class-2 interrupt (status bit 0x2), reads the code, services it and
     * restarts the SPU. ps1_netemu unmasks exactly this bit, and without it the
     * GPU core stopping with code 0x2000 looked like a clean exit that nobody
     * was ever told about -- so nobody restarted it. */
    uint32_t st = __atomic_fetch_or(&s->int_stat, 0x2u, __ATOMIC_RELEASE) | 0x2u;
    if (st & __atomic_load_n(&s->int_mask, __ATOMIC_ACQUIRE)) ps3_intr_raise(s->intrtag);
    publish(s);
    InterlockedExchange(&s->started, 0);

    fprintf(stderr, "[spu-raw] spu%u stopped: halted=%d pc=0x%05X lr=0x%05X "
                    "steps=%llu stop_code=0x%X outmbox(n=%u v=0x%08X) "
                    "outintr(n=%u v=0x%08X) inmbox(n=%u)\n",
            (unsigned)(s - s_spu), halted, (unsigned)(c->pc & SPU_LS_MASK),
            (unsigned)(c->gpr[0]._u32[0] & SPU_LS_MASK),
            (unsigned long long)c->steps, c->stop_code,
            (unsigned)c->ch_out_mbox.count, c->ch_out_mbox.value,
            (unsigned)c->ch_out_intr_mbox.count, c->ch_out_intr_mbox.value,
            (unsigned)c->ch_in_mbox.count);
    fflush(stderr);
    return 0;
}
#endif

RAW_NOINLINE void raw_spu_start(raw_spu* s)
{
    uint32_t n = (uint32_t)(s - s_spu);
    /* No image was imported: the PPU streamed the program in by proxy DMA.
     * Ports register each image's executable segment too (build_spu_workloads
     * .text fingerprint), so one of the GET runs matches it. */
    for (int r = 0; !s_pending_entry && r < s->get_runs; r++) {
        uint64_t fp = spu_workload_fingerprint(vm_base + s->base + s->get_lo[r],
                                               s->get_hi[r] - s->get_lo[r]);
        s_pending_entry = spu_workload_find_img(fp, &s_pending_image_id);
        fprintf(stderr, "[spu-raw] spu%u proxy-loaded LS 0x%05X..0x%05X fp=0x%016llX -> %s\n",
                n, s->get_lo[r], s->get_hi[r], (unsigned long long)fp,
                s_pending_entry ? "lifted entry registered" : "no match");
    }
    s->get_runs = 0;
    if (!s_pending_entry) {
        fprintf(stderr, "[spu-raw] spu%u run requested but no lifted image is "
                        "registered -- the SPU cannot run. Lift the image and "
                        "register it (see a port's src/spu_images.c).\n", n);
        fflush(stderr);
        return;
    }
#ifdef _WIN32
    if (InterlockedCompareExchange(&s->started, 1, 0) != 0) return;  /* already up */
#endif

    if (!s->ctx) {
        s->ctx = (spu_context*)malloc(sizeof(spu_context));
        if (!s->ctx) return;
    }
    spu_context_init(s->ctx, n);

    /* THE point of this whole file: local store is the guest window, not a copy.
     * The PPU keeps writing command buffers into it while the SPU runs. */
    s->ctx->ls       = vm_base + s->base;
    s->ctx->image_id = s_pending_image_id;
    s->entry         = s_pending_entry;
    s->ctx->gpr[1]._u32[0] = SPU_LS_SIZE - 0x10;      /* SPU ABI stack top */

    uint32_t npc = be32_load(s->base + SPU_RAW_NPC) & ~3u;
    s->ctx->pc = npc ? npc : s_pending_elf_entry;

    g_spu_force_ch_block = 1;   /* an empty RdInMbox must park, not fabricate 0 */

    /* Local store content at the start of the run. An all-zero LS means nobody
     * loaded the image -- the SPU would branch straight into zeros and halt at
     * pc 0, which is indistinguishable from a lifting bug unless it is reported
     * here. The word at the entry is the first instruction it will execute. */
    { const uint8_t* l = s->ctx->ls;
      uint32_t nz = 0, pc = s->ctx->pc & SPU_LS_MASK;
      for (uint32_t i = 0; i < SPU_LS_SIZE; i += 64) if (l[i]) nz++;
      fprintf(stderr, "[spu-raw] spu%u START pc=0x%05X ls=guest:0x%08X image=%d  "
                      "LS[0..7]=%02X%02X%02X%02X%02X%02X%02X%02X  "
                      "entry=%02X%02X%02X%02X  nonzero lines=%u/4096\n",
              n, pc, s->base, s->ctx->image_id,
              l[0],l[1],l[2],l[3],l[4],l[5],l[6],l[7],
              l[pc],l[pc+1],l[pc+2],l[pc+3], nz); }
    fflush(stderr);

#ifdef _WIN32
    s->thread = CreateThread(NULL, 1u << 20, raw_spu_thread, s, 0, NULL);
    if (!s->thread) InterlockedExchange(&s->started, 0);
#endif
}

/* ---------------------------------------------------------------------------
 * MMIO
 * -----------------------------------------------------------------------*/
/* Split GET/PUT bodies: each keeps only the state it needs live across the
 * memcpy (GET: spu, lsa, size, status; PUT: status), instead of one shared
 * frame that held every DMA argument in callee-saved registers. */
RAW_NOINLINE void raw_store_mfc_get(raw_spu* s, uint8_t* ls, const uint8_t* src,
                                    uint32_t size, uint32_t lsa, uint8_t* status)
{
    memcpy(ls, src, size);
    int r = 0;
    while (r < s->get_runs && s->get_hi[r] != lsa) r++;
    if (r < s->get_runs)   s->get_hi[r] += size;
    else if (r < 8)      { s->get_lo[r] = lsa; s->get_hi[r] = lsa + size; s->get_runs++; }
    be32_store_p(status, 0, 0);
}

RAW_NOINLINE void raw_store_mfc_put(uint8_t* dst, const uint8_t* ls, uint32_t size,
                                    uint8_t* status)
{
    memcpy(dst, ls, size);
    be32_store_p(status, 0, 0);
}

RAW_INLINE void raw_store_mfc_cmd_do(raw_spu* s, uint8_t* vm, uint8_t* win,
                                     uint32_t lsa, uint32_t dma_ea,
                                     uint32_t size, uint32_t cmd)
{
    if (cmd & 0x40u)                                        /* GET: EA -> LS */
        raw_store_mfc_get(s, win + lsa, vm + dma_ea, size, lsa,
                          win + SPU_RAW_MFC_CLASS_CMD);
    else if (cmd & 0x20u)                                   /* PUT: LS -> EA */
        raw_store_mfc_put(vm + dma_ea, win + lsa, size,
                          win + SPU_RAW_MFC_CLASS_CMD);
    else
        be32_store_p(win, SPU_RAW_MFC_CLASS_CMD, 0);          /* CMDStatus: success */
}

/* Cold SPU_RAW_DBG path for proxy commands: resolves the flag once, traces
 * when enabled, then runs the exact same body. Kept out of raw_store_mfc_cmd
 * so the hot function has no lazy getenv() call or merged call/return shape
 * that forces the DMA arguments into callee-saved registers. */
RAW_COLD void raw_store_mfc_cmd_slow(raw_spu* s, uint8_t* vm, uint8_t* win,
                                     uint32_t lsa, uint32_t dma_ea,
                                     uint32_t size, uint32_t cmd)
{
    int d = __atomic_load_n(&s_raw_dbg, __ATOMIC_RELAXED);
    if (d < 0) d = raw_env_flag_slow(&s_raw_dbg, "SPU_RAW_DBG");
    if (d != 0)
        raw_trace_proxy_cmd((unsigned)(s - s_spu), cmd, lsa, dma_ea, size);
    raw_store_mfc_cmd_do(s, vm, win, lsa, dma_ea, size, cmd);
}

RAW_NOINLINE void raw_store_mfc_cmd(raw_spu* s, uint32_t val)
{
    /* MFC proxy command: the PPU DMAs to/from this SPU's local store. The
     * guest writes LSA, EAH, EAL, Size_Tag, then Class_CMD, and reads
     * Class_CMD back as MFC_CMDStatus until it is 0 (enqueued). Performed
     * synchronously -- local store IS the window -- so the command is also
     * already complete for any tag-status query that follows. Tornado
     * Outbreak streams its raw-SPU program in 16 KB GETs this way, and
     * spun forever on the echoed command word. */
    uint8_t* const vm = vm_base;
    uint8_t* const win = vm + s->base;
    uint32_t lsa  = be32_load_p(win, SPU_RAW_MFC_LSA) & (SPU_LS_SIZE - 1);
    uint32_t dma_ea = be32_load_p(win, SPU_RAW_MFC_EAL);
    uint32_t size = be32_load_p(win, SPU_RAW_MFC_SIZE_TAG) >> 16;
    uint32_t cmd  = val & 0xFFFFu;
    const uint32_t rem = SPU_LS_SIZE - lsa;
    if (size > rem) size = rem;
    if (__builtin_expect(__atomic_load_n(&s_raw_dbg, __ATOMIC_RELAXED) != 0, 0)) {
        raw_store_mfc_cmd_slow(s, vm, win, lsa, dma_ea, size, cmd);
        return;
    }
    raw_store_mfc_cmd_do(s, vm, win, lsa, dma_ea, size, cmd);
}

RAW_NOINLINE void raw_store_in_mbox_woken(raw_spu* s, spu_context* c);

/* Common mailbox write body; hot path is call-free when no SPU thread is
 * parked on the wait CV (the usual case), so raw_store_in_mbox needs no frame. */
RAW_INLINE void raw_store_in_mbox_impl(raw_spu* s, uint32_t val)
{
    spu_context* const c = s->ctx;
    if (!c) return;
    spu_channel_write(&c->ch_in_mbox, val);
    if (__builtin_expect(__atomic_load_n(&c->ch_wait_cv, __ATOMIC_ACQUIRE) != NULL, 0)) {
        /* Rare blocking-mode path: wake then publish (tail-called helper keeps
         * the hot path free of a callee-saved frame). */
        raw_store_in_mbox_woken(s, c);
        return;
    }
    publish_c(s, c);
}

RAW_NOINLINE void raw_store_in_mbox_woken(raw_spu* s, spu_context* c)
{
    spu_ch_wake(c);
    publish_c(s, c);
}

RAW_COLD void raw_store_in_mbox_slow(raw_spu* s, uint32_t val)
{
    int cap = __atomic_load_n(&s_mbox_chain_cap, __ATOMIC_RELAXED);
    if (cap < 0) cap = raw_mbox_chain_cap_slow(&s_mbox_chain_cap);
    if (cap != 0 && s->ctx) raw_trace_mbox_chain(s, val);
    raw_store_in_mbox_impl(s, val);
}

RAW_NOINLINE void raw_store_in_mbox(raw_spu* s, uint32_t val)
{
    /* SPU_MBOX_CHAIN=<n>: the guest call chain behind the first n inbound
     * mailbox writes, per SPU (cold diagnostic, outlined so its 1200-byte
     * buffer stays off the MMIO dispatch frame). */
    if (__builtin_expect(__atomic_load_n(&s_mbox_chain_cap, __ATOMIC_RELAXED) != 0, 0)) {
        raw_store_in_mbox_slow(s, val);
        return;
    }
    raw_store_in_mbox_impl(s, val);
}

RAW_INLINE void raw_store_sig_notify_impl(raw_spu* s, int i, uint32_t val)
{
    spu_context* const c = s->ctx;
    if (!c) return;
    /* Fixed-slot callers make i a constant; binding the channel once lets the
     * inlined channel write use one base offset instead of recomputing the
     * 280-byte stride per field. */
    spu_channel* const ch = &c->ch_sig_notify[i];
    spu_channel_write(ch, val);
    if (__builtin_expect(__atomic_load_n(&c->ch_wait_cv, __ATOMIC_ACQUIRE) != NULL, 0))
        spu_ch_wake(c);
}

RAW_COLD void raw_store_sig_notify_slow(raw_spu* s, int i, uint32_t val)
{
    int n = __atomic_load_n(&s_sigstat_n, __ATOMIC_RELAXED);
    if (n < 0) n = raw_sigstat_n_slow(&s_sigstat_n);
    /* SPU_SIGSTAT=<n>: every n signal writes, tally per SPU and last value
     * written; enabled path stays entirely out of line. */
    if (n != 0) raw_trace_sigstat(s, i, val);
    raw_store_sig_notify_impl(s, i, val);
}

/* Two fixed-slot entries so the channel index is a compile-time constant: the
 * generic variable-index form made GCC rematerialise the 280-byte struct
 * stride (three imuls) on every signal write. */
RAW_NOINLINE void raw_store_sig_notify0(raw_spu* s, uint32_t val)
{
    if (__builtin_expect(__atomic_load_n(&s_sigstat_n, __ATOMIC_RELAXED) != 0, 0)) {
        raw_store_sig_notify_slow(s, 0, val);
        return;
    }
    raw_store_sig_notify_impl(s, 0, val);
}

RAW_NOINLINE void raw_store_sig_notify1(raw_spu* s, uint32_t val)
{
    if (__builtin_expect(__atomic_load_n(&s_sigstat_n, __ATOMIC_RELAXED) != 0, 0)) {
        raw_store_sig_notify_slow(s, 1, val);
        return;
    }
    raw_store_sig_notify_impl(s, 1, val);
}

/* Dispatch a problem-state store. Takes the SPU index rather than a raw_spu*
 * so no-op proxy config writes (LSA/EAH/EAL/Size_Tag/NPC share page 0x43 with
 * only Class_CMD) never compute or touch the per-SPU record. A page-first test
 * also beats the sparse switch: every side-effect register lives in one of
 * four 4 KB pages, and proxy config writes take one page compare + one offset
 * compare. */
RAW_INLINE void raw_store_exec(uint32_t n, uint32_t off, uint32_t val)
{
    const uint32_t page = off & 0xFF000u;
    if (__builtin_expect(page == 0x43000u, 1)) {
        if (off == SPU_RAW_MFC_CLASS_CMD)
            raw_store_mfc_cmd(&s_spu[n], val);
        return;
    }
    if (page == 0x44000u) {
        if (off == SPU_RAW_IN_MBOX) {
            raw_store_in_mbox(&s_spu[n], val);
        } else if (off == SPU_RAW_RUNCNTL) {
            raw_spu* const s = &s_spu[n];
            if (val == RUNCNTL_RUN) raw_spu_start(s);
            else if (s->ctx)        s->ctx->status = SPU_STATUS_STOPPED;
        }
        return;
    }
    if (page == 0x54000u) {
        if (off == SPU_RAW_SIG_NOTIFY1)
            raw_store_sig_notify0(&s_spu[n], val);
        return;
    }
    if (page == 0x5C000u && off == SPU_RAW_SIG_NOTIFY2)
        raw_store_sig_notify1(&s_spu[n], val);
}

/* SPU_RAW_DBG trace path, including lazy env parsing: kept completely out of
 * raw_store_exec's inlined switch so the common disabled case carries no call
 * and no callee-saved prologue. */
RAW_COLD void raw_store_traced(uint32_t ea, uint32_t val, int width)
{
    /* Takes the public (ea, val, width) argument order so the hot caller can
     * tail-call it without register shuffles before the common path splits off;
     * recomputing off/n here is free on the cold diagnostic path. */
    const uint32_t span_off = ea - SPU_RAW_BASE;
    const uint32_t off = span_off & (SPU_RAW_STRIDE - 1u);
    const uint32_t n   = span_off >> 20;
    int d = __atomic_load_n(&s_raw_dbg, __ATOMIC_RELAXED);
    if (d < 0) d = raw_env_flag_slow(&s_raw_dbg, "SPU_RAW_DBG");
    if (d != 0) raw_trace_store(n, off, val, width);
    raw_store_exec(n, off, val);
}

void spu_raw_reg_store(uint32_t ea, uint32_t val, int width)
{
    const uint32_t span_off = ea - SPU_RAW_BASE;
    if (__builtin_expect(span_off >= SPU_RAW_SPAN, 0)) return;
    const uint32_t off = span_off & (SPU_RAW_STRIDE - 1u);
    const uint32_t n   = span_off >> 20;

    if (__builtin_expect(__atomic_load_n(&s_raw_dbg, __ATOMIC_RELAXED) != 0, 0)) {
        raw_store_traced(ea, val, width);
        return;
    }
    raw_store_exec(n, off, val);
}

/* Cold debug tail for the OUT_MBOX read: resolves SPU_RAW_DBG once, traces
 * when enabled, still stores the value and returns 1 (tail call keeps
 * raw_reg_load_other call-free on the common path). */
RAW_COLD int raw_reg_load_out_traced(raw_spu* s, uint32_t* out, uint32_t v)
{
    int d = __atomic_load_n(&s_raw_dbg, __ATOMIC_RELAXED);
    if (d < 0) d = raw_env_flag_slow(&s_raw_dbg, "SPU_RAW_DBG");
    if (d != 0) raw_trace_out_read((unsigned)(s - s_spu), v);
    *out = v;
    return 1;
}

/* OUT_MBOX read pops a channel and republishes the window, so it is kept
 * separate from the plain register cases: QSTATUS/TAGSTATUS/STATUS stay a
 * leaf with no callee-saved frame in either compiler. */
RAW_NOINLINE int raw_reg_load_out_mbox(raw_spu* s, spu_context* c, uint32_t* out)
{
    uint32_t v = spu_channel_read(&c->ch_out_mbox);
    publish_c(s, c);
    if (__builtin_expect(__atomic_load_n(&s_raw_dbg, __ATOMIC_RELAXED) != 0, 0))
        return raw_reg_load_out_traced(s, out, v);
    *out = v;
    return 1;
}

/* Out-of-line register cases: keeping QSTATUS/TAGSTATUS/STATUS/OUT_MBOX off
 * the mailbox-status poll frame leaves spu_raw_reg_load's hot path tiny. */
RAW_NOINLINE int raw_reg_load_other(uint32_t off, uint32_t* out, uint32_t n)
{
    raw_spu* const s = &s_spu[n];
    switch (off) {
    case SPU_RAW_MFC_QSTATUS:
        *out = 0x80000010u;
        return 1;
    case SPU_RAW_PRXY_TAGSTATUS:
        *out = be32_load(s->base + SPU_RAW_PRXY_QUERYMASK);
        return 1;
    case SPU_RAW_STATUS: {
        spu_context* const c = __atomic_load_n(&s->ctx, __ATOMIC_ACQUIRE);
        if (__builtin_expect(!c, 0)) return 0;
        *out = __atomic_load_n(&c->status, __ATOMIC_ACQUIRE);
        return 1;
    }
    case SPU_RAW_OUT_MBOX: {
        spu_context* const c = __atomic_load_n(&s->ctx, __ATOMIC_ACQUIRE);
        if (__builtin_expect(!c, 0)) return 0;
        return raw_reg_load_out_mbox(s, c, out);
    }
    default:
        return 0;
    }
}

int spu_raw_reg_load(uint32_t ea, uint32_t* out)
{
    const uint32_t span_off = ea - SPU_RAW_BASE;
    if (__builtin_expect(span_off >= SPU_RAW_SPAN, 0)) return 0;
    const uint32_t off = span_off & (SPU_RAW_STRIDE - 1u);
    const uint32_t n   = span_off >> 20;

    /* PPU mailbox-status polling is by far the hottest raw-SPU load (the
     * guest spins on this field waiting for the SPU); test it before any
     * multi-way register switch. Passing n (not a precomputed raw_spu*) to the
     * other-register tail call keeps the poll path to one indexed ctx load. */
    if (__builtin_expect(off == SPU_RAW_MBOX_STATUS, 1)) {
        raw_spu* const s = &s_spu[n];
        spu_context* const c = __atomic_load_n(&s->ctx, __ATOMIC_ACQUIRE);
        if (__builtin_expect(!c, 0)) return 0;
        *out = MBOX_STATUS(__atomic_load_n(&c->ch_out_mbox.count, __ATOMIC_ACQUIRE),
                           SPU_IN_MBOX_FREE(__atomic_load_n(&c->ch_in_mbox.count, __ATOMIC_ACQUIRE)),
                           __atomic_load_n(&c->ch_out_intr_mbox.count, __ATOMIC_ACQUIRE));
        { static RAW_TLS_LOCAL unsigned n;
          if (__builtin_expect((++n & 0x00FFFFFFu) == 0u, 0))
              raw_trace_mbox_spin(s, c); }
        return 1;
    }

    return raw_reg_load_other(off, out, n);
}

/* ---------------------------------------------------------------------------
 * Syscalls
 * -----------------------------------------------------------------------*/
/* 160: sys_raw_spu_create(u32* id, void* attr) */
static int64_t sc_raw_spu_create(ppu_context* ctx)
{
    uint32_t id_ea = (uint32_t)ctx->gpr[3];
    for (uint32_t n = 0; n < SPU_RAW_COUNT; n++) {
        if (s_spu[n].used) continue;
        s_spu[n].used = 1;
        s_spu[n].base = SPU_RAW_BASE + n * SPU_RAW_STRIDE;

        /* Zero the problem state. Local store is left alone: the guest may have
         * already staged code there, and hardware does not clear it either. */
        memset(vm_base + s_spu[n].base + SPU_RAW_PROB_OFF, 0,
               SPU_RAW_STRIDE - SPU_RAW_PROB_OFF);
        be32_store(s_spu[n].base + SPU_RAW_MBOX_STATUS,
                   MBOX_STATUS(0, SPU_MBOX_DEPTH, 0));

        if (s_prev_out_hook == NULL && g_spu_out_mbox_hook != raw_out_mbox_hook) {
            s_prev_out_hook   = g_spu_out_mbox_hook;
            g_spu_out_mbox_hook = raw_out_mbox_hook;
        }
        if (id_ea) be32_store(id_ea, n);
        fprintf(stderr, "[spu-raw] create -> raw spu %u, window 0x%08X\n",
                n, s_spu[n].base);
        fflush(stderr);
        return CELL_OK;
    }
    return CELL_ENOMEM;
}

/* 161: sys_raw_spu_destroy(u32 id) */
static int64_t sc_raw_spu_destroy(ppu_context* ctx)
{
    uint32_t n = (uint32_t)ctx->gpr[3];
    if (n < SPU_RAW_COUNT) s_spu[n].used = 0;
    return CELL_OK;
}

#include "spu_intr.inc"

/* 150: sys_raw_spu_create_interrupt_tag(u32 id, u32 class_id, u32 hwthread,
 *                                       u32* intrtag) */
static int64_t sc_raw_spu_create_interrupt_tag(ppu_context* ctx)
{
    uint32_t n      = (uint32_t)ctx->gpr[3];
    uint32_t class_ = (uint32_t)ctx->gpr[4];
    uint32_t out_ea = (uint32_t)ctx->gpr[6];
    if (n >= SPU_RAW_COUNT) return CELL_EINVAL;
    s_spu[n].intrtag = 0x52000000u | (n << 8) | (class_ & 0xFF);
    if (out_ea) be32_store(out_ea, s_spu[n].intrtag);
    return CELL_OK;
}

/* 151: sys_raw_spu_set_int_mask(u32 id, u32 class_id, u64 mask) */
static int64_t sc_raw_spu_set_int_mask(ppu_context* ctx)
{
    uint32_t n = (uint32_t)ctx->gpr[3];
    if (n < SPU_RAW_COUNT) __atomic_store_n(&s_spu[n].int_mask, (uint32_t)ctx->gpr[5], __ATOMIC_RELEASE);
    /* SPU_DBG_MBOX=1: the mask the guest actually enables, plus each SPU's
     * outbound-mailbox depth on a timer. The image-1 SPUs signal the PPU with
     * a PLAIN `wrch SPU_WrOutMbox` (LS 0x11D4), which sets int_stat bit 0x10 --
     * so if the guest only enables 0x1|0x2 that write raises nothing and the PPU
     * has to poll. If it stopped polling, the message sits unread and the SPUs
     * spin. This prints enough to tell those apart. */
    if (__builtin_expect(raw_dbg_mbox() != 0, 0))
        fprintf(stderr, "[spu-mask] spu%u class=%llu mask=0x%llX\n",
                n, (unsigned long long)ctx->gpr[4], (unsigned long long)ctx->gpr[5]);
    return CELL_OK;
}

/* 152: sys_raw_spu_get_int_mask(u32 id, u32 class_id, u64* mask) */
static int64_t sc_raw_spu_get_int_mask(ppu_context* ctx)
{
    uint32_t n = (uint32_t)ctx->gpr[3];
    uint32_t out_ea = (uint32_t)ctx->gpr[5];
    if (n < SPU_RAW_COUNT && out_ea) {
        be32_store(out_ea + 0, 0);
        be32_store(out_ea + 4, __atomic_load_n(&s_spu[n].int_mask, __ATOMIC_ACQUIRE));
    }
    return CELL_OK;
}

/* 153: sys_raw_spu_set_int_stat(u32 id, u32 class_id, u64 stat) -- write-1-to-clear */
static int64_t sc_raw_spu_set_int_stat(ppu_context* ctx)
{
    uint32_t n = (uint32_t)ctx->gpr[3];
    if (n < SPU_RAW_COUNT) __atomic_fetch_and(&s_spu[n].int_stat, ~(uint32_t)ctx->gpr[5], __ATOMIC_ACQ_REL);
    return CELL_OK;
}

/* 154: sys_raw_spu_get_int_stat(u32 id, u32 class_id, u64* stat) */
static int64_t sc_raw_spu_get_int_stat(ppu_context* ctx)
{
    uint32_t n = (uint32_t)ctx->gpr[3];
    uint32_t out_ea = (uint32_t)ctx->gpr[5];
    if (n < SPU_RAW_COUNT && out_ea) {
        be32_store(out_ea + 0, 0);
        be32_store(out_ea + 4, __atomic_load_n(&s_spu[n].int_stat, __ATOMIC_ACQUIRE) &
                               __atomic_load_n(&s_spu[n].int_mask, __ATOMIC_ACQUIRE));
    }
    return CELL_OK;
}

/* 163: sys_raw_spu_read_puint_mb(u32 id, u32* value)
 *
 * Pops the SPU's outbound INTERRUPT mailbox. The image's interrupt thread does
 *   get_int_stat(id, 2, &st); if (st & 1) { read_puint_mb(id, &v);
 *                                           set_int_stat(id, 2, 1); }
 * so this is the read half of the class-2 mailbox interrupt. */
static int64_t sc_raw_spu_read_puint_mb(ppu_context* ctx)
{
    uint32_t n = (uint32_t)ctx->gpr[3];
    uint32_t out_ea = (uint32_t)ctx->gpr[4];
    if (n >= SPU_RAW_COUNT || !s_spu[n].ctx) return CELL_EINVAL;
    uint32_t v = spu_channel_read(&s_spu[n].ctx->ch_out_intr_mbox);
    if (out_ea) be32_store(out_ea, v);
    publish(&s_spu[n]);
    if (dbg())
        fprintf(stderr, "[spu-raw] read_puint_mb spu%u -> 0x%08X\n", n, v);
    return CELL_OK;
}

/* sys_raw_spu_image_load(int id, sys_spu_image_t* img)  -- NID 0xB995662E
 *
 * THE step that was missing. It is not a syscall: libsysutil exports it, so a
 * stub NID left local store full of zeros and the SPU "ran" straight into them,
 * halting at pc 0 -- which looks exactly like a lifting bug and is not one.
 *
 * The descriptor is the one hle_sys_spu_image_import built:
 *   +0x00 type  +0x04 entry  +0x08 segment array EA  +0x0C segment count
 * and each 0x18-byte segment is
 *   +0x00 type (1 = COPY, 2 = FILL)  +0x04 LS address  +0x08 size
 *   +0x10/+0x14 source EA as a u64.
 * Copying is a plain host memcpy: local store IS guest memory for a raw SPU, and
 * both sides are big-endian, so nothing is byte-swapped on the way in. */
static void hle_raw_spu_image_load(ppu_context* ctx)
{
    uint32_t n      = (uint32_t)ctx->gpr[3];
    uint32_t img_ea = (uint32_t)ctx->gpr[4];
    if (n >= SPU_RAW_COUNT || !img_ea || !vm_base) {
        ctx->gpr[3] = (uint64_t)(int64_t)CELL_EINVAL;
        return;
    }
    uint32_t base  = SPU_RAW_BASE + n * SPU_RAW_STRIDE;
    uint32_t entry = be32_load(img_ea + 0x04);
    uint32_t segs  = be32_load(img_ea + 0x08);
    uint32_t nsegs = be32_load(img_ea + 0x0C);

    uint32_t copied = 0;
    for (uint32_t i = 0; i < nsegs && i < 32; i++) {
        uint32_t sg   = segs + i * 0x18;
        uint32_t type = be32_load(sg + 0x00);
        uint32_t lsa  = be32_load(sg + 0x04) & SPU_LS_MASK;
        uint32_t size = be32_load(sg + 0x08);
        uint32_t src  = be32_load(sg + 0x14);
        if (size > SPU_LS_SIZE - lsa) size = SPU_LS_SIZE - lsa;
        if (type == 1 && src) { memcpy(vm_base + base + lsa, vm_base + src, size); copied += size; }
        else if (type == 2)   { memset(vm_base + base + lsa, 0, size); }
    }
    be32_store(base + SPU_RAW_NPC, entry);

    fprintf(stderr, "[spu-raw] image_load spu%u: %u segments, %u bytes into LS, "
                    "NPC=0x%05X\n", n, nsegs, copied, entry);
    fflush(stderr);
    ctx->gpr[3] = CELL_OK;
}

/* sys_spu_image_close(sys_spu_image_t*) -- NID 0xE0DA8EFD. The descriptor lives
 * in a runtime bump arena that is never reclaimed, so there is nothing to free;
 * it exists so the guest's own error checking passes. */
static void hle_spu_image_close(ppu_context* ctx) { ctx->gpr[3] = CELL_OK; }

void sys_raw_spu_init(lv2_syscall_table* tbl)
{
    lv2_syscall_register(tbl, 84, sc_interrupt_thread_establish);
    lv2_syscall_register(tbl, 88, sc_interrupt_thread_eoi);
    lv2_syscall_register(tbl, 89, sc_interrupt_thread_disestablish);
    lv2_syscall_register(tbl, 150, sc_raw_spu_create_interrupt_tag);
    lv2_syscall_register(tbl, 151, sc_raw_spu_set_int_mask);
    lv2_syscall_register(tbl, 152, sc_raw_spu_get_int_mask);
    lv2_syscall_register(tbl, 153, sc_raw_spu_set_int_stat);
    lv2_syscall_register(tbl, 154, sc_raw_spu_get_int_stat);
    lv2_syscall_register(tbl, 160, sc_raw_spu_create);
    lv2_syscall_register(tbl, 161, sc_raw_spu_destroy);
    lv2_syscall_register(tbl, 163, sc_raw_spu_read_puint_mb);

    /* Exported by libsysutil, not syscalls -- and sys_raw_spu_image_load is the
     * one that puts the SPU's code in local store, so a stub here is the
     * difference between an SPU that runs and one that executes 256 KB of
     * zeros. */
    ps3_hle_register_ctx(ps3_compute_nid("sys_raw_spu_image_load"),
                         "sys_raw_spu_image_load", hle_raw_spu_image_load);
    ps3_hle_register_ctx(ps3_compute_nid("sys_spu_image_close"),
                         "sys_spu_image_close", hle_spu_image_close);
}
