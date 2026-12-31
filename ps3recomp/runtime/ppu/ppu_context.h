/*
 * ps3recomp - PPU (PowerPC Processing Unit) execution context
 *
 * Models the full architectural state of a Cell PPU thread: 32 GPRs, 32 FPRs,
 * 32 VRs, condition register, link register, count register, XER, FPSCR, VSCR,
 * and the current instruction address (CIA).
 */

#ifndef PPU_CONTEXT_H
#define PPU_CONTEXT_H

#include "../../include/ps3emu/ps3types.h"
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Thread-local storage qualifier. Defined identically in the lifter's
 * HEADER_PREAMBLE (tools/ppu_lifter.py), which this header is already kept
 * in sync with -- code reaches one or the other depending on whether it
 * built against a generated ppu_recomp.h. The #ifndef makes including both
 * harmless. */
#ifndef PPU_THREAD_LOCAL
#  if defined(_MSC_VER) && defined(__clang__) && defined(__cplusplus)
     /* v181: clang-cl (MSVC >= 19.25 compat) puts an on-demand TLS-init guard (__tls_guard test + call) in front of
      * EVERY access to an extern thread-local -- ~200k sites in the lifted PPU code (the g_trampoline_fn drain after
      * each call). require_constant_initialization tells it the object needs no dynamic init (clang ENFORCES that
      * at every definition: a non-constant initializer is a compile error), so the guard goes. C ignores it. */
#    define PPU_THREAD_LOCAL __attribute__((require_constant_initialization)) __declspec(thread)
#  elif defined(_MSC_VER)
#    define PPU_THREAD_LOCAL __declspec(thread)
#  else
#    define PPU_THREAD_LOCAL __thread
#  endif
#endif

/* Force-inline the tiny per-instruction helpers below and in ppu_ops.h.
 * Lifted PPU TUs are huge; generic inline cost models can decline to inline
 * these, leaving constant CR field shifts and rotate/mask immediates
 * un-folded. Always-inlining keeps those compile-time constants visible. */
#ifndef PPU_FORCEINLINE
#  if defined(_MSC_VER)
#    define PPU_FORCEINLINE __forceinline
#  elif defined(__GNUC__) || defined(__clang__)
#    define PPU_FORCEINLINE inline __attribute__((always_inline))
#  else
#    define PPU_FORCEINLINE inline
#  endif
#endif

/* ---------------------------------------------------------------------------
 * Condition Register field -- 4 bits: LT, GT, EQ, SO
 * -----------------------------------------------------------------------*/
#define PPU_CR_LT  0x8
#define PPU_CR_GT  0x4
#define PPU_CR_EQ  0x2
#define PPU_CR_SO  0x1

/* XER bit positions */
#define PPU_XER_SO  (1u << 31)
#define PPU_XER_OV  (1u << 30)
#define PPU_XER_CA  (1u << 29)

/* VSCR bits */
#define PPU_VSCR_NJ  (1u << 16)  /* Non-Java mode */
#define PPU_VSCR_SAT (1u << 0)   /* Saturation */

/* ---------------------------------------------------------------------------
 * PPU thread context
 * -----------------------------------------------------------------------*/
typedef struct ppu_context {
    /* General-purpose registers (r0-r31) */
    uint64_t gpr[32];

    /* Floating-point registers (f0-f31) */
    double   fpr[32];

    /* Vector registers (vr0-vr31) for VMX/AltiVec
     * Each is 128 bits, aligned to 16 bytes. */
#ifdef _MSC_VER
    __declspec(align(16)) u128 vr[32];
#else
    u128     vr[32] __attribute__((aligned(16)));
#endif

    /* Condition register -- 8 x 4-bit fields packed into 32 bits.
     * CR0 is bits 31:28, CR1 is 27:24, ..., CR7 is 3:0. */
    uint32_t cr;

    /* Link register -- return address */
    uint64_t lr;

    /* Count register -- used by bdnz-style branches */
    uint64_t ctr;

    /* Fixed-point exception register */
    uint32_t xer;

    /* Floating-point status and control register */
    uint32_t fpscr;

    /* Vector status and control register */
    uint32_t vscr;

    /* Current instruction address (program counter) */
    uint64_t cia;

    /* Thread identification */
    uint64_t thread_id;

    /* Reserve address for lwarx/stwcx (load-linked / store-conditional) */
    uint64_t reserve_addr;
    uint64_t reserve_value;
    int      reserve_valid;

} ppu_context;

/* ---------------------------------------------------------------------------
 * Initialization
 * -----------------------------------------------------------------------*/
static PPU_FORCEINLINE void ppu_context_init(ppu_context* ctx)
{
    memset((void*)ctx, 0, sizeof(*ctx));
    /* r1 (stack pointer) gets set during thread creation.
     * r2 (TOC) gets set from the ELF entry descriptor.
     * r13 (SDA base) gets set from the module loader. */
}

/* ---------------------------------------------------------------------------
 * Condition Register helpers
 * -----------------------------------------------------------------------*/

/* Get a 4-bit CR field (0-7). */
static PPU_FORCEINLINE uint8_t ppu_cr_get(const ppu_context* ctx, int field)
{
    /* 7 - field == field ^ 7 for field 0..7; XOR avoids the subtract. */
    return (uint8_t)((ctx->cr >> ((field ^ 7) << 2)) & 0xF);
}

/* Set a 4-bit CR field (0-7). */
static PPU_FORCEINLINE void ppu_cr_set(ppu_context* ctx, int field, uint8_t value)
{
    uint32_t shift = (uint32_t)(field ^ 7) << 2;
    ctx->cr = (ctx->cr & ~(0xFu << shift)) | ((uint32_t)(value & 0xF) << shift);
}

/* Branchless 3-way compare encoding:
 *   LT (a < b) -> 0b1000, GT (a > b) -> 0b0100, EQ -> 0b0010, plus SO.
 * The arithmetic mapping (2 + 2*(gt + 3*lt)) stays branchless on GCC/Clang
 * (a nested if/else on unsigned turns into an unpredictable branch in GCC)
 * and avoids sign-extending 32-bit compares on LP64 targets.  lt/gt are
 * mutually exclusive so val is already in 0..9: skip ppu_cr_set's 0xF mask
 * and splice it into CR directly (one less AND per compare instruction). */
static PPU_FORCEINLINE void ppu_cr_set_cmp_(ppu_context* ctx, int field,
                                            uint32_t lt, uint32_t gt)
{
    uint32_t d = gt + 3u * lt;
    uint32_t val = (d << 1) + 2u + (ctx->xer >> 31);
    uint32_t shift = (uint32_t)(field ^ 7) << 2;
    ctx->cr = (ctx->cr & ~(0xFu << shift)) | (val << shift);
}

/* Set a CR field from a signed 64-bit comparison result. */
static PPU_FORCEINLINE void ppu_cr_set_s64(ppu_context* ctx, int field, int64_t a, int64_t b)
{
    ppu_cr_set_cmp_(ctx, field, (uint32_t)(a < b), (uint32_t)(a > b));
}

/* Set a CR field from an unsigned 64-bit comparison result. */
static PPU_FORCEINLINE void ppu_cr_set_u64(ppu_context* ctx, int field, uint64_t a, uint64_t b)
{
    ppu_cr_set_cmp_(ctx, field, (uint32_t)(a < b), (uint32_t)(a > b));
}

/* Set a CR field from a signed/unsigned 32-bit comparison. */
static PPU_FORCEINLINE void ppu_cr_set_s32(ppu_context* ctx, int field, int32_t a, int32_t b)
{
    ppu_cr_set_cmp_(ctx, field, (uint32_t)(a < b), (uint32_t)(a > b));
}

static PPU_FORCEINLINE void ppu_cr_set_u32(ppu_context* ctx, int field, uint32_t a, uint32_t b)
{
    ppu_cr_set_cmp_(ctx, field, (uint32_t)(a < b), (uint32_t)(a > b));
}

/* ---------------------------------------------------------------------------
 * XER helpers
 * -----------------------------------------------------------------------*/
/* Shift/mask form yields a 0/1 int directly (one shift vs test+setcc+zext). */
static PPU_FORCEINLINE int ppu_xer_get_so(const ppu_context* ctx) { return (int)(ctx->xer >> 31); }
static PPU_FORCEINLINE int ppu_xer_get_ov(const ppu_context* ctx) { return (int)((ctx->xer >> 30) & 1u); }
static PPU_FORCEINLINE int ppu_xer_get_ca(const ppu_context* ctx) { return (int)((ctx->xer >> 29) & 1u); }

static PPU_FORCEINLINE void ppu_xer_set_ca(ppu_context* ctx, int ca)
{
    /* Bit-select: xor the CA bit with a full mask built from the predicate.
     * GCC emits neg/sbb/xor/and/xor (no separate test/setne/shift/or). */
    uint32_t m = (uint32_t)0u - (uint32_t)(ca != 0);
    ctx->xer ^= (ctx->xer ^ m) & PPU_XER_CA;
}

static PPU_FORCEINLINE void ppu_xer_set_ov(ppu_context* ctx, int ov)
{
    /* Branchless cmov on Clang/GCC: set OV+SO when ov, else clear OV only
     * (SO is sticky when clearing OV). */
    uint32_t x = ctx->xer;
    uint32_t set = x | (PPU_XER_OV | PPU_XER_SO);
    uint32_t clr = x & ~PPU_XER_OV;
    ctx->xer = ov ? set : clr;
}

/* XER[24:31] byte count field for lswx/stswx */
static PPU_FORCEINLINE uint8_t ppu_xer_get_byte_count(const ppu_context* ctx)
{
    return (uint8_t)(ctx->xer & 0x7F);
}

/* ---------------------------------------------------------------------------
 * Stack pointer management
 *
 * PS3/PPC64 ABI: r1 = stack pointer, stack grows downward,
 * 16-byte aligned, with a back-chain word at r1+0.
 * -----------------------------------------------------------------------*/
static PPU_FORCEINLINE void ppu_set_stack(ppu_context* ctx, uint64_t stack_top, uint64_t stack_size)
{
    /* Place SP at the top of the allocated region, aligned down to 16 bytes,
     * leaving room for the minimum stack frame (48 bytes on PPC64). */
    uint64_t sp = (stack_top + stack_size - 48) & ~(uint64_t)0xF;
    ctx->gpr[1] = sp;
}

/* Get current stack pointer. */
static PPU_FORCEINLINE uint64_t ppu_get_sp(const ppu_context* ctx)
{
    return ctx->gpr[1];
}

/* ---------------------------------------------------------------------------
 * Register accessors by ABI name
 * -----------------------------------------------------------------------*/
#define PPU_SP(ctx)   ((ctx)->gpr[1])
#define PPU_TOC(ctx)  ((ctx)->gpr[2])
#define PPU_ARG0(ctx) ((ctx)->gpr[3])
#define PPU_ARG1(ctx) ((ctx)->gpr[4])
#define PPU_ARG2(ctx) ((ctx)->gpr[5])
#define PPU_ARG3(ctx) ((ctx)->gpr[6])
#define PPU_ARG4(ctx) ((ctx)->gpr[7])
#define PPU_ARG5(ctx) ((ctx)->gpr[8])
#define PPU_ARG6(ctx) ((ctx)->gpr[9])
#define PPU_ARG7(ctx) ((ctx)->gpr[10])
#define PPU_RET(ctx)  ((ctx)->gpr[3])

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* PPU_CONTEXT_H */
