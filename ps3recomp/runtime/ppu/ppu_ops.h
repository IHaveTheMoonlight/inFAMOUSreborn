/*
 * ps3recomp - PPU operation macros for recompiled code
 *
 * These macros translate PowerPC 64-bit (PPU) instructions into C operations
 * on a ppu_context*.  The recompiler emits calls to these macros in place of
 * the original instructions.
 *
 * Naming convention:
 *   PPU_<mnemonic>(ctx, ...)
 *
 * All macros take `ctx` as the first argument (pointer to ppu_context).
 */

#ifndef PPU_OPS_H
#define PPU_OPS_H

#include "ppu_context.h"
#include "ppu_memory.h"
#include <math.h>
#include <string.h>

/* Feature detection for portable SIMD / bit-manipulation fast paths.
 * Keep intrinsic headers outside extern "C" for C++ compatibility. */
#if defined(__SSE2__) || (defined(_MSC_VER) && (defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)))
#  define PPU_OPS_SSE2 1
#else
#  define PPU_OPS_SSE2 0
#endif

#if defined(__SSSE3__) || defined(__SSE4_1__) || defined(__AVX__) || defined(__AVX2__)
#  define PPU_OPS_SSSE3 1
#else
#  define PPU_OPS_SSSE3 0
#endif

#if defined(__SSE4_1__) || defined(__AVX__) || defined(__AVX2__)
#  define PPU_OPS_SSE41 1
#else
#  define PPU_OPS_SSE41 0
#endif

#if defined(__BMI2__)
#  define PPU_OPS_BMI2 1
#else
#  define PPU_OPS_BMI2 0
#endif

#if defined(__LZCNT__)
#  define PPU_OPS_LZCNT 1
#else
#  define PPU_OPS_LZCNT 0
#endif

#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#  define PPU_OPS_NEON 1
#else
#  define PPU_OPS_NEON 0
#endif

#if defined(__clang__) || defined(__GNUC__)
#  define PPU_OPS_UNUSED __attribute__((unused))
#else
#  define PPU_OPS_UNUSED
#endif

/* GCC's SLP reduction vectorizer folds a scalar binary operation on two
 * adjacent GPR slots into a packed movdqa/psrldq/paddq sequence (3 extra ops
 * and a cross-domain move per instruction).  __builtin_assoc_barrier (GCC 10+)
 * keeps the scalar form without emitting any code; Clang already stays scalar
 * and does not provide the builtin. */
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 10)
#  define PPU_OPS_ASSOC_(x) __builtin_assoc_barrier(x)
#else
#  define PPU_OPS_ASSOC_(x) (x)
#endif

/* Carry/borrow helpers for the add/sub-with-carry instructions.  The overflow
 * builtins let GCC/Clang emit a single add/adc or sub/sbb pair and reuse its
 * flags instead of a vector reduction or a second compare. */
#if defined(__clang__) || (defined(__GNUC__) && (__GNUC__ >= 5))
#  define PPU_OPS_ADD_OV_(a, b, out) ((uint32_t)__builtin_add_overflow((a), (b), (out)))
#  define PPU_OPS_SUB_OV_(a, b, out) ((uint32_t)__builtin_sub_overflow((a), (b), (out)))
#else
#  define PPU_OPS_ADD_OV_(a, b, out)                                        \
    ((void)(*(out) = (uint64_t)(a) + (uint64_t)(b)),                       \
     (uint32_t)(*(out) < (uint64_t)(a)))
#  define PPU_OPS_SUB_OV_(a, b, out)                                        \
    ((void)(*(out) = (uint64_t)(a) - (uint64_t)(b)),                       \
     (uint32_t)((uint64_t)(a) < (uint64_t)(b)))
#endif

#if PPU_OPS_NEON
#  include <arm_neon.h>
#endif
#if PPU_OPS_SSE2 || PPU_OPS_SSSE3 || PPU_OPS_SSE41 || PPU_OPS_BMI2 || PPU_OPS_LZCNT
#  include <immintrin.h>
#elif defined(_MSC_VER) && !defined(__clang__) && !defined(__GNUC__)
#  include <intrin.h>
#endif

/* Aligned broadcast constants for VPERM.  The volatile lvalue keeps GCC from
 * folding the load back into an immediate splat (movd+pshufd), so it uses a
 * single memory operand instead. */
#if PPU_OPS_SSE41
#  if defined(_MSC_VER)
static __declspec(align(16)) const unsigned char ppu_ops_vperm_0f[16] = {
    0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,
    0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F };
#  else
static volatile const unsigned char ppu_ops_vperm_0f[16] __attribute__((aligned(16), unused)) = {
    0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,
    0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F };
#  endif
#elif PPU_OPS_SSSE3
#  if defined(_MSC_VER)
static __declspec(align(16)) const unsigned char ppu_ops_vperm_1f[16] = {
    0x1F,0x1F,0x1F,0x1F,0x1F,0x1F,0x1F,0x1F,
    0x1F,0x1F,0x1F,0x1F,0x1F,0x1F,0x1F,0x1F };
static __declspec(align(16)) const unsigned char ppu_ops_vperm_70[16] = {
    0x70,0x70,0x70,0x70,0x70,0x70,0x70,0x70,
    0x70,0x70,0x70,0x70,0x70,0x70,0x70,0x70 };
static __declspec(align(16)) const unsigned char ppu_ops_vperm_f0[16] = {
    0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,
    0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0 };
#  else
static volatile const unsigned char ppu_ops_vperm_1f[16] __attribute__((aligned(16), unused)) = {
    0x1F,0x1F,0x1F,0x1F,0x1F,0x1F,0x1F,0x1F,
    0x1F,0x1F,0x1F,0x1F,0x1F,0x1F,0x1F,0x1F };
static volatile const unsigned char ppu_ops_vperm_70[16] __attribute__((aligned(16), unused)) = {
    0x70,0x70,0x70,0x70,0x70,0x70,0x70,0x70,
    0x70,0x70,0x70,0x70,0x70,0x70,0x70,0x70 };
static volatile const unsigned char ppu_ops_vperm_f0[16] __attribute__((aligned(16), unused)) = {
    0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,
    0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0,0xF0 };
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Internal branchless helpers (preserve exact PPC64 / IEEE-754 semantics)
 * =====================================================================*/

static PPU_FORCEINLINE void ppu_ops_set_ca_(ppu_context* ctx, uint32_t ca)
{
    /* Bit-select (same as ppu_xer_set_ca): fewer ALU ops on GCC when the
     * carry comes from an addition (GCC folds sbb into the mask directly). */
    uint32_t m = (uint32_t)0u - (uint32_t)(ca != 0u);
    ctx->xer ^= (ctx->xer ^ m) & PPU_XER_CA;
}

/* Shift-form CA update for helpers whose carry is already a 0/1 result
 * (variable/immediate shifts): GCC emits setcc+shl+and+or instead of
 * neg/xor/and/xor, saving one instruction on GCC with no change on Clang. */
static PPU_FORCEINLINE void ppu_ops_set_ca_shift_(ppu_context* ctx, uint32_t ca)
{
    ctx->xer = (ctx->xer & ~PPU_XER_CA) | (ca << 29);
}

static PPU_FORCEINLINE uint32_t ppu_ops_rotl32_(uint32_t v, uint32_t sh)
{
    sh &= 31u;
    return (v << sh) | (v >> ((32u - sh) & 31u));
}

static PPU_FORCEINLINE uint64_t ppu_ops_rotl64_(uint64_t v, uint32_t sh)
{
    sh &= 63u;
    return (v << sh) | (v >> ((64u - sh) & 63u));
}

/* PPC big-endian bit numbering: mask covers the wrapped inclusive range
 * mb..me. It is a contiguous run of ((me - mb) & 31) + 1 one-bits placed
 * with a single variable shift and a rotate -- no compare/cmov select.
 * Verified exhaustively for all 32x32 (mb, me) pairs. */
static PPU_FORCEINLINE uint32_t ppu_ops_mask32_(uint32_t mb, uint32_t me)
{
    mb &= 31u;
    me &= 31u;
    uint32_t run = 0xFFFFFFFFu >> (31u - ((me - mb) & 31u));
    return ppu_ops_rotl32_(run, 31u - me);
}

static PPU_FORCEINLINE uint32_t ppu_ops_cntlzw_(uint32_t v)
{
#if PPU_OPS_LZCNT
    return _lzcnt_u32(v);
#elif defined(_MSC_VER) && !defined(__clang__) && !defined(__GNUC__)
    unsigned long idx;
    return _BitScanReverse(&idx, v) ? (uint32_t)(31ul - idx) : 32u;
#else
    return v ? (uint32_t)__builtin_clz(v) : 32u;
#endif
}

static PPU_FORCEINLINE uint64_t ppu_ops_cntlzd_(uint64_t v)
{
#if PPU_OPS_LZCNT && (defined(__x86_64__) || defined(_M_X64))
    return (uint64_t)_lzcnt_u64(v);
#elif defined(_MSC_VER) && !defined(__clang__) && !defined(__GNUC__) && defined(_M_X64)
    unsigned long idx;
    return _BitScanReverse64(&idx, v) ? (uint64_t)(63ul - idx) : 64ull;
#else
    return v ? (uint64_t)__builtin_clzll(v) : 64ull;
#endif
}

/* PPC sraw shifts a 32-bit sign-extended value arithmetically.  Shifting the
 * sign-extended 64-bit value gives both the result (all-sign for counts >=32)
 * and the shifted-out-bit test directly for every count <=63; no min/hi mask
 * arithmetic is needed.  Saturating out-of-range counts preserves the old
 * behaviour for callers that do not mask to the PPC 6-bit count. */
static PPU_FORCEINLINE int32_t ppu_ops_sraw_(ppu_context* ctx, int32_t s, uint32_t n)
{
    uint32_t sh = n > 63u ? 63u : n;
    uint64_t w = (uint64_t)(int64_t)s;
    int64_t r = (int64_t)w >> sh;
    uint32_t ca = ((uint32_t)s >> 31) & (uint32_t)(w != ((uint64_t)r << sh));
    ppu_ops_set_ca_shift_(ctx, ca);
    return (int32_t)r;
}

static PPU_FORCEINLINE int64_t ppu_ops_srad_(ppu_context* ctx, int64_t s, uint32_t n)
{
    uint64_t u = (uint64_t)s;
    uint32_t hi = (uint32_t)(n >= 64u);   /* 0/1: shift count >= 64 */
    /* eff = n for n < 64, else 63; branchless and defined for every n. */
    uint32_t eff = n < 64u ? n : 63u;
    int64_t r = s >> eff;
    /* A left shift by eff reconstructs u with the shifted-out bits cleared. */
    uint32_t lost = hi | (uint32_t)(u != ((uint64_t)r << eff));
    uint32_t ca = (uint32_t)(u >> 63) & lost;
    ppu_ops_set_ca_shift_(ctx, ca);
    return r;
}

#if PPU_OPS_SSSE3
static PPU_FORCEINLINE __m128i ppu_ops_bswap64_x2_(__m128i v)
{
    const __m128i mask = _mm_set_epi8(8,9,10,11,12,13,14,15, 0,1,2,3,4,5,6,7);
    return _mm_shuffle_epi8(v, mask);
}
#endif

static PPU_MEM_NOINLINE PPU_OPS_UNUSED void ppu_ops_stvx_slow_(uint32_t ea, uint64_t lo, uint64_t hi)
{
    PS3_WW_CHECK(ea, lo, 8);
    PS3_WW_CHECK(ea + 8u, hi, 8);
    uint64_t raw[2];
    raw[0] = ps3_bswap64(lo);
    raw[1] = ps3_bswap64(hi);
    if (PPU_MEM_UNLIKELY(ppu_mem_coh_is_(ea))) {
        spu_lockline_lock();
        memcpy(vm_ptr8(ea), raw, 16);
        spu_coh_notify_write(ea);
        spu_lockline_unlock();
    } else {
        memcpy(vm_ptr8(ea), raw, 16);
    }
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        ppu_resv_break_store(ea);
        ppu_resv_break_store(ea + 8u);
    }
}

/* =========================================================================
 * Integer Arithmetic
 * =====================================================================*/

/* 64-bit add / sub */
#define PPU_ADD(ctx, rd, ra, rb) \
    (ctx)->gpr[rd] = PPU_OPS_ASSOC_((ctx)->gpr[ra]) + (ctx)->gpr[rb]

#define PPU_ADDI(ctx, rd, ra, simm) \
    (ctx)->gpr[rd] = ((ra) ? (ctx)->gpr[ra] : 0) + (int64_t)(int16_t)(simm)

#define PPU_ADDIS(ctx, rd, ra, simm) \
    (ctx)->gpr[rd] = ((ra) ? (ctx)->gpr[ra] : 0) + ((uint64_t)(int64_t)(int16_t)(simm) << 16)

#define PPU_ADDIC(ctx, rd, ra, simm) do {                           \
    uint64_t _a = (ctx)->gpr[ra];                                   \
    uint64_t _b = (uint64_t)(int64_t)(int16_t)(simm);               \
    uint64_t _r;                                                    \
    uint32_t _c = PPU_OPS_ADD_OV_(_a, _b, &_r);                     \
    (ctx)->gpr[rd] = _r;                                            \
    ppu_ops_set_ca_(ctx, _c);                                       \
} while(0)

#define PPU_ADDC(ctx, rd, ra, rb) do {                              \
    uint64_t _a = (ctx)->gpr[ra];                                   \
    uint64_t _r;                                                    \
    uint32_t _c = PPU_OPS_ADD_OV_(_a, (ctx)->gpr[rb], &_r);         \
    (ctx)->gpr[rd] = _r;                                            \
    ppu_ops_set_ca_(ctx, _c);                                       \
} while(0)

#define PPU_ADDE(ctx, rd, ra, rb) do {                              \
    uint64_t _a = (ctx)->gpr[ra];                                   \
    uint64_t _b = (ctx)->gpr[rb];                                   \
    uint32_t _xer = (ctx)->xer;                                     \
    uint64_t _ca = (uint64_t)((_xer >> 29) & 1u);                   \
    uint64_t _s;                                                    \
    uint32_t _c1 = PPU_OPS_ADD_OV_(_a, _b, &_s);                    \
    uint64_t _r;                                                    \
    uint32_t _c2 = PPU_OPS_ADD_OV_(_s, _ca, &_r);                   \
    (ctx)->gpr[rd] = _r;                                            \
    ppu_ops_set_ca_(ctx, _c1 | _c2);                                \
} while(0)

#define PPU_ADDZE(ctx, rd, ra) do {                                 \
    uint64_t _a = (ctx)->gpr[ra];                                   \
    uint32_t _xer = (ctx)->xer;                                     \
    uint64_t _ca = (uint64_t)((_xer >> 29) & 1u);                   \
    uint64_t _r = _a + _ca;                                         \
    (ctx)->xer = (_xer & ~PPU_XER_CA) | ((_r < _a) ? PPU_XER_CA : 0u); \
    (ctx)->gpr[rd] = _r;                                            \
} while(0)

#define PPU_SUBF(ctx, rd, ra, rb) \
    (ctx)->gpr[rd] = PPU_OPS_ASSOC_((ctx)->gpr[rb]) - (ctx)->gpr[ra]

/* Carry (no-borrow) for b - a is exactly (b-a) <= b in unsigned wrap
 * arithmetic; computing it from the result lets GCC reuse the subtract's own
 * flags instead of emitting a second compare. */
#define PPU_SUBFC(ctx, rd, ra, rb) do {                             \
    uint64_t _a = (ctx)->gpr[ra];                                   \
    uint64_t _b = (ctx)->gpr[rb];                                   \
    uint64_t _r = _b - _a;                                          \
    (ctx)->gpr[rd] = _r;                                            \
    ppu_ops_set_ca_(ctx, (uint32_t)(_r <= _b));                     \
} while(0)

#define PPU_SUBFIC(ctx, rd, ra, simm) do {                          \
    uint64_t _a = (ctx)->gpr[ra];                                   \
    uint64_t _b = (uint64_t)(int64_t)(int16_t)(simm);               \
    uint64_t _r;                                                    \
    uint32_t _borrow = PPU_OPS_SUB_OV_(_b, _a, &_r);                \
    (ctx)->gpr[rd] = _r;                                            \
    (ctx)->xer = ((ctx)->xer & ~PPU_XER_CA) |                       \
                 ((uint32_t)(!_borrow) << 29);                      \
} while(0)

#define PPU_SUBFE(ctx, rd, ra, rb) do {                             \
    uint64_t _na = ~(ctx)->gpr[ra];                                 \
    uint64_t _b = (ctx)->gpr[rb];                                   \
    uint32_t _xer = (ctx)->xer;                                     \
    uint64_t _ca = (uint64_t)((_xer >> 29) & 1u);                   \
    uint64_t _s;                                                    \
    uint32_t _c1 = PPU_OPS_ADD_OV_(_na, _b, &_s);                   \
    uint64_t _r;                                                    \
    uint32_t _c2 = PPU_OPS_ADD_OV_(_s, _ca, &_r);                   \
    (ctx)->gpr[rd] = _r;                                            \
    ppu_ops_set_ca_(ctx, _c1 | _c2);                                \
} while(0)

#define PPU_NEG(ctx, rd, ra) \
    (ctx)->gpr[rd] = 0ULL - PPU_OPS_ASSOC_((ctx)->gpr[ra])

/* 32-bit multiply / divide (PPC32 carry-over, results truncated to 32 bits) */
#define PPU_MULLW(ctx, rd, ra, rb) \
    (ctx)->gpr[rd] = (uint64_t)(int64_t)(int32_t)((uint32_t)(ctx)->gpr[ra] * (uint32_t)(ctx)->gpr[rb])

#define PPU_MULHW(ctx, rd, ra, rb) \
    (ctx)->gpr[rd] = (uint64_t)(int64_t)(int32_t) \
        (((int64_t)(int32_t)(ctx)->gpr[ra] * (int64_t)(int32_t)(ctx)->gpr[rb]) >> 32)

#define PPU_MULHWU(ctx, rd, ra, rb) \
    (ctx)->gpr[rd] = (uint64_t)(uint32_t) \
        (((uint64_t)(uint32_t)(ctx)->gpr[ra] * (uint64_t)(uint32_t)(ctx)->gpr[rb]) >> 32)

#define PPU_MULLD(ctx, rd, ra, rb) \
    (ctx)->gpr[rd] = PPU_OPS_ASSOC_((ctx)->gpr[ra]) * (ctx)->gpr[rb]

/* One hot-path branch for both divide-by-zero and INT_MIN/-1: the only bad
 * divisors are 0 and -1, detected at the operand width by (unsigned)b + 1 <= 1. */
#define PPU_DIVW(ctx, rd, ra, rb) do {                              \
    int32_t _a = (int32_t)(ctx)->gpr[ra];                           \
    int32_t _b = (int32_t)(ctx)->gpr[rb];                           \
    int64_t _q = 0;                                                 \
    if (PPU_MEM_UNLIKELY(((uint32_t)_b + 1u) <= 1u)) {              \
        if (_b != 0 && !(_a == INT32_MIN && _b == -1))              \
            _q = (int64_t)(_a / _b);                                \
    } else {                                                        \
        _q = (int64_t)(_a / _b);                                    \
    }                                                               \
    (ctx)->gpr[rd] = (uint64_t)_q;                                  \
} while(0)

#define PPU_DIVWU(ctx, rd, ra, rb) do {                             \
    uint32_t _a = (uint32_t)(ctx)->gpr[ra];                         \
    uint32_t _b = (uint32_t)(ctx)->gpr[rb];                         \
    (ctx)->gpr[rd] = _b ? (uint64_t)(_a / _b) : 0;                 \
} while(0)

#define PPU_DIVD(ctx, rd, ra, rb) do {                              \
    int64_t _a = (int64_t)(ctx)->gpr[ra];                           \
    int64_t _b = (int64_t)(ctx)->gpr[rb];                           \
    int64_t _q = 0;                                                 \
    if (PPU_MEM_UNLIKELY(((uint64_t)_b + 1ull) <= 1ull)) {          \
        if (_b != 0 && !(_a == INT64_MIN && _b == -1))              \
            _q = _a / _b;                                           \
    } else {                                                        \
        _q = _a / _b;                                               \
    }                                                               \
    (ctx)->gpr[rd] = (uint64_t)_q;                                  \
} while(0)

#define PPU_DIVDU(ctx, rd, ra, rb) do {                             \
    uint64_t _a = (ctx)->gpr[ra];                                   \
    uint64_t _b = (ctx)->gpr[rb];                                   \
    (ctx)->gpr[rd] = _b ? _a / _b : 0;                             \
} while(0)

#define PPU_MULLI(ctx, rd, ra, simm) \
    (ctx)->gpr[rd] = (ctx)->gpr[ra] * (uint64_t)(int64_t)(int16_t)(simm)

/* sign/zero extensions */
#define PPU_EXTSB(ctx, rd, rs) \
    (ctx)->gpr[rd] = (uint64_t)(int64_t)(int8_t)(ctx)->gpr[rs]

#define PPU_EXTSH(ctx, rd, rs) \
    (ctx)->gpr[rd] = (uint64_t)(int64_t)(int16_t)(ctx)->gpr[rs]

#define PPU_EXTSW(ctx, rd, rs) \
    (ctx)->gpr[rd] = (uint64_t)(int64_t)(int32_t)(ctx)->gpr[rs]

/* count leading zeros */
#define PPU_CNTLZW(ctx, rd, rs) \
    (ctx)->gpr[rd] = (uint64_t)ppu_ops_cntlzw_((uint32_t)(ctx)->gpr[rs])

#define PPU_CNTLZD(ctx, rd, rs) \
    (ctx)->gpr[rd] = ppu_ops_cntlzd_((ctx)->gpr[rs])

/* =========================================================================
 * Logical
 * =====================================================================*/

#define PPU_AND(ctx, rd, rs, rb)    (ctx)->gpr[rd] = PPU_OPS_ASSOC_((ctx)->gpr[rs]) & (ctx)->gpr[rb]
#define PPU_ANDI(ctx, rd, rs, imm)  (ctx)->gpr[rd] = (ctx)->gpr[rs] & (uint64_t)(uint16_t)(imm)
#define PPU_ANDIS(ctx, rd, rs, imm) (ctx)->gpr[rd] = (ctx)->gpr[rs] & ((uint64_t)(uint16_t)(imm) << 16)
#define PPU_OR(ctx, rd, rs, rb)     (ctx)->gpr[rd] = PPU_OPS_ASSOC_((ctx)->gpr[rs]) | (ctx)->gpr[rb]
#define PPU_ORI(ctx, rd, rs, imm)   (ctx)->gpr[rd] = (ctx)->gpr[rs] | (uint64_t)(uint16_t)(imm)
#define PPU_ORIS(ctx, rd, rs, imm)  (ctx)->gpr[rd] = (ctx)->gpr[rs] | ((uint64_t)(uint16_t)(imm) << 16)
#define PPU_XOR(ctx, rd, rs, rb)    (ctx)->gpr[rd] = PPU_OPS_ASSOC_((ctx)->gpr[rs]) ^ (ctx)->gpr[rb]
#define PPU_XORI(ctx, rd, rs, imm)  (ctx)->gpr[rd] = (ctx)->gpr[rs] ^ (uint64_t)(uint16_t)(imm)
#define PPU_XORIS(ctx, rd, rs, imm) (ctx)->gpr[rd] = (ctx)->gpr[rs] ^ ((uint64_t)(uint16_t)(imm) << 16)
#define PPU_NAND(ctx, rd, rs, rb)   (ctx)->gpr[rd] = ~(PPU_OPS_ASSOC_((ctx)->gpr[rs]) & (ctx)->gpr[rb])
#define PPU_NOR(ctx, rd, rs, rb)    (ctx)->gpr[rd] = ~(PPU_OPS_ASSOC_((ctx)->gpr[rs]) | (ctx)->gpr[rb])
#define PPU_EQV(ctx, rd, rs, rb)    (ctx)->gpr[rd] = ~(PPU_OPS_ASSOC_((ctx)->gpr[rs]) ^ (ctx)->gpr[rb])
#define PPU_ANDC(ctx, rd, rs, rb)   (ctx)->gpr[rd] = (ctx)->gpr[rs] & ~(ctx)->gpr[rb]
#define PPU_ORC(ctx, rd, rs, rb)    (ctx)->gpr[rd] = (ctx)->gpr[rs] | ~(ctx)->gpr[rb]

/* =========================================================================
 * Shift / Rotate
 * =====================================================================*/

/* 32-bit shifts (zero-extended to 64 bits for SLW/SRW).
 * Shift in 64 bits and truncate low 32: because the 64-bit shift count is
 * masked to 0..63, a count >= 32 produces an all-zero low word with no
 * compare/cmov/branch. Upper bits of rS cannot reach bits 0..31 of SLW. */
#define PPU_SLW(ctx, rd, rs, rb) do {                               \
    uint32_t _n = (uint32_t)(ctx)->gpr[rb] & 0x3Fu;                 \
    (ctx)->gpr[rd] = (uint64_t)(uint32_t)((ctx)->gpr[rs] << _n);    \
} while(0)

#define PPU_SRW(ctx, rd, rs, rb) do {                               \
    uint32_t _n = (uint32_t)(ctx)->gpr[rb] & 0x3Fu;                 \
    uint64_t _v = (uint32_t)(ctx)->gpr[rs];                         \
    (ctx)->gpr[rd] = _v >> _n;                                      \
} while(0)

#define PPU_SRAW(ctx, rd, rs, rb) \
    (ctx)->gpr[rd] = (uint64_t)(int64_t)ppu_ops_sraw_(ctx, (int32_t)(ctx)->gpr[rs], (uint32_t)(ctx)->gpr[rb] & 0x3Fu)

#define PPU_SRAWI(ctx, rd, rs, sh) do {                             \
    int32_t  _s = (int32_t)(ctx)->gpr[rs];                          \
    uint32_t _u = (uint32_t)_s;                                     \
    uint32_t _sh = (uint32_t)(sh) & 0x1Fu;                          \
    int32_t  _r = _s >> _sh;                                        \
    uint32_t _ca = (_u >> 31) & (uint32_t)((_u & ((1u << _sh) - 1u)) != 0u); \
    ppu_ops_set_ca_shift_(ctx, _ca);                                \
    (ctx)->gpr[rd] = (uint64_t)(int64_t)_r;                         \
} while(0)

/* 64-bit shifts.
 * Bit 6 of the PPC 7-bit count selects "shift count >= 64" -> result 0.
 * The low 6 bits drive the shift; selecting zero directly with a conditional
 * lets GCC emit a test/branch (usually not taken) and Clang a test/cmov
 * without materialising the all-ones mask. */
#define PPU_SLD(ctx, rd, rs, rb) do {                               \
    uint64_t _c = (ctx)->gpr[rb];                                   \
    uint64_t _r = (ctx)->gpr[rs] << (_c & 0x3Fu);                   \
    (ctx)->gpr[rd] = (_c & 0x40u) ? 0ULL : _r;                      \
} while(0)

#define PPU_SRD(ctx, rd, rs, rb) do {                               \
    uint64_t _c = (ctx)->gpr[rb];                                   \
    uint64_t _r = (ctx)->gpr[rs] >> (_c & 0x3Fu);                   \
    (ctx)->gpr[rd] = (_c & 0x40u) ? 0ULL : _r;                      \
} while(0)

#define PPU_SRAD(ctx, rd, rs, rb) \
    (ctx)->gpr[rd] = (uint64_t)ppu_ops_srad_(ctx, (int64_t)(ctx)->gpr[rs], (uint32_t)(ctx)->gpr[rb] & 0x7Fu)

#define PPU_SRADI(ctx, rd, rs, sh) do {                             \
    int64_t  _s = (int64_t)(ctx)->gpr[rs];                          \
    uint64_t _u = (uint64_t)_s;                                     \
    uint32_t _sh = (uint32_t)(sh) & 0x3Fu;                          \
    int64_t  _r = _s >> _sh;                                        \
    uint32_t _ca = (uint32_t)(_u >> 63) & (uint32_t)((_u & ((1ULL << _sh) - 1ULL)) != 0ULL); \
    ppu_ops_set_ca_shift_(ctx, _ca);                                \
    (ctx)->gpr[rd] = (uint64_t)_r;                                  \
} while(0)

/* Rotate left word immediate then AND with mask */
#define PPU_RLWINM(ctx, rd, rs, sh, mb, me) do {                   \
    uint32_t _r = ppu_ops_rotl32_((uint32_t)(ctx)->gpr[rs], (uint32_t)(sh)); \
    (ctx)->gpr[rd] = (uint64_t)(_r & ppu_ops_mask32_((uint32_t)(mb), (uint32_t)(me))); \
} while(0)

/* Rotate left word immediate then mask insert */
#define PPU_RLWIMI(ctx, rd, rs, sh, mb, me) do {                   \
    uint32_t _r = ppu_ops_rotl32_((uint32_t)(ctx)->gpr[rs], (uint32_t)(sh)); \
    uint32_t _mask = ppu_ops_mask32_((uint32_t)(mb), (uint32_t)(me)); \
    (ctx)->gpr[rd] = (uint64_t)((_r & _mask) | ((uint32_t)(ctx)->gpr[rd] & ~_mask)); \
} while(0)

/* Rotate left word then AND with mask (register shift) */
#define PPU_RLWNM(ctx, rd, rs, rb, mb, me) do {                   \
    uint32_t _r = ppu_ops_rotl32_((uint32_t)(ctx)->gpr[rs], (uint32_t)(ctx)->gpr[rb]); \
    (ctx)->gpr[rd] = (uint64_t)(_r & ppu_ops_mask32_((uint32_t)(mb), (uint32_t)(me))); \
} while(0)

/* Rotate left doubleword immediate then clear left */
#define PPU_RLDICL(ctx, rd, rs, sh, mb) do {                       \
    uint64_t _r = ppu_ops_rotl64_((ctx)->gpr[rs], (uint32_t)(sh));  \
    uint64_t _mask = 0xFFFFFFFFFFFFFFFFull >> ((uint32_t)(mb) & 63u); \
    (ctx)->gpr[rd] = _r & _mask;                                    \
} while(0)

/* Rotate left doubleword immediate then clear right */
#define PPU_RLDICR(ctx, rd, rs, sh, me) do {                       \
    uint64_t _r = ppu_ops_rotl64_((ctx)->gpr[rs], (uint32_t)(sh));  \
    uint64_t _mask = 0xFFFFFFFFFFFFFFFFull << (63u - ((uint32_t)(me) & 63u)); \
    (ctx)->gpr[rd] = _r & _mask;                                    \
} while(0)

/* =========================================================================
 * Comparison (sets CR fields)
 * Note: ppu_cr_set_s64/u64 from ppu_context.h compile to optimal 4-op
 * cmp/setg/lea/cmovl sequences on Clang/GCC without extra setcc/or bloat.
 * =====================================================================*/

#define PPU_CMPW(ctx, bf, ra, rb) \
    ppu_cr_set_s32(ctx, bf, (int32_t)(ctx)->gpr[ra], (int32_t)(ctx)->gpr[rb])

#define PPU_CMPLW(ctx, bf, ra, rb) \
    ppu_cr_set_u32(ctx, bf, (uint32_t)(ctx)->gpr[ra], (uint32_t)(ctx)->gpr[rb])

#define PPU_CMPWI(ctx, bf, ra, simm) \
    ppu_cr_set_s32(ctx, bf, (int32_t)(ctx)->gpr[ra], (int32_t)(int16_t)(simm))

#define PPU_CMPLWI(ctx, bf, ra, uimm) \
    ppu_cr_set_u32(ctx, bf, (uint32_t)(ctx)->gpr[ra], (uint32_t)(uint16_t)(uimm))

#define PPU_CMPD(ctx, bf, ra, rb) \
    ppu_cr_set_s64(ctx, bf, (int64_t)(ctx)->gpr[ra], (int64_t)(ctx)->gpr[rb])

#define PPU_CMPLD(ctx, bf, ra, rb) \
    ppu_cr_set_u64(ctx, bf, (ctx)->gpr[ra], (ctx)->gpr[rb])

#define PPU_CMPDI(ctx, bf, ra, simm) \
    ppu_cr_set_s64(ctx, bf, (int64_t)(ctx)->gpr[ra], (int64_t)(int16_t)(simm))

#define PPU_CMPLDI(ctx, bf, ra, uimm) \
    ppu_cr_set_u64(ctx, bf, (ctx)->gpr[ra], (uint64_t)(uint16_t)(uimm))

/* Record forms: set CR0 from result */
#define PPU_RC_S32(ctx, rd) \
    ppu_cr_set_s32(ctx, 0, (int32_t)(ctx)->gpr[rd], 0)

#define PPU_RC_S64(ctx, rd) \
    ppu_cr_set_s64(ctx, 0, (int64_t)(ctx)->gpr[rd], 0)

/* =========================================================================
 * Load / Store (big-endian memory)
 * =====================================================================*/

#define PPU_LBZ(ctx, rd, ra, offset) \
    (ctx)->gpr[rd] = (uint64_t)vm_read8((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (int16_t)(offset)))

#define PPU_LHZ(ctx, rd, ra, offset) \
    (ctx)->gpr[rd] = (uint64_t)vm_read16((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (int16_t)(offset)))

#define PPU_LHA(ctx, rd, ra, offset) \
    (ctx)->gpr[rd] = (uint64_t)(int64_t)(int16_t)vm_read16((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (int16_t)(offset)))

#define PPU_LWZ(ctx, rd, ra, offset) \
    (ctx)->gpr[rd] = (uint64_t)vm_read32((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (int16_t)(offset)))

#define PPU_LWA(ctx, rd, ra, offset) \
    (ctx)->gpr[rd] = (uint64_t)(int64_t)(int32_t)vm_read32((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (int16_t)(offset)))

#define PPU_LD(ctx, rd, ra, offset) \
    (ctx)->gpr[rd] = vm_read64((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (int16_t)(offset)))

#define PPU_LFS(ctx, fd, ra, offset) \
    (ctx)->fpr[fd] = (double)vm_read_f32((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (int16_t)(offset)))

#define PPU_LFD(ctx, fd, ra, offset) \
    (ctx)->fpr[fd] = vm_read_f64((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (int16_t)(offset)))

/* Update forms: EA is written back to rA */
#define PPU_LBZU(ctx, rd, ra, offset) do {                          \
    uint32_t _ea = (uint32_t)((ctx)->gpr[ra] + (int16_t)(offset));  \
    (ctx)->gpr[rd] = (uint64_t)vm_read8(_ea);                       \
    (ctx)->gpr[ra] = _ea;                                            \
} while(0)

#define PPU_LWZU(ctx, rd, ra, offset) do {                          \
    uint32_t _ea = (uint32_t)((ctx)->gpr[ra] + (int16_t)(offset));  \
    (ctx)->gpr[rd] = (uint64_t)vm_read32(_ea);                      \
    (ctx)->gpr[ra] = _ea;                                            \
} while(0)

/* Stores */
#define PPU_STB(ctx, rs, ra, offset) \
    vm_write8((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (int16_t)(offset)), (uint8_t)(ctx)->gpr[rs])

#define PPU_STH(ctx, rs, ra, offset) \
    vm_write16((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (int16_t)(offset)), (uint16_t)(ctx)->gpr[rs])

#define PPU_STW(ctx, rs, ra, offset) \
    vm_write32((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (int16_t)(offset)), (uint32_t)(ctx)->gpr[rs])

#define PPU_STD(ctx, rs, ra, offset) \
    vm_write64((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (int16_t)(offset)), (ctx)->gpr[rs])

#define PPU_STFS(ctx, fs, ra, offset) \
    vm_write_f32((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (int16_t)(offset)), (float)(ctx)->fpr[fs])

#define PPU_STFD(ctx, fs, ra, offset) \
    vm_write_f64((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (int16_t)(offset)), (ctx)->fpr[fs])

/* Update store forms */
#define PPU_STWU(ctx, rs, ra, offset) do {                          \
    uint32_t _ea = (uint32_t)((ctx)->gpr[ra] + (int16_t)(offset));  \
    vm_write32(_ea, (uint32_t)(ctx)->gpr[rs]);                       \
    (ctx)->gpr[ra] = _ea;                                            \
} while(0)

#define PPU_STDU(ctx, rs, ra, offset) do {                          \
    uint32_t _ea = (uint32_t)((ctx)->gpr[ra] + (int16_t)(offset));  \
    vm_write64(_ea, (ctx)->gpr[rs]);                                 \
    (ctx)->gpr[ra] = _ea;                                            \
} while(0)

/* Indexed forms */
#define PPU_LBZX(ctx, rd, ra, rb) \
    (ctx)->gpr[rd] = (uint64_t)vm_read8((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (ctx)->gpr[rb]))

#define PPU_LHZX(ctx, rd, ra, rb) \
    (ctx)->gpr[rd] = (uint64_t)vm_read16((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (ctx)->gpr[rb]))

#define PPU_LWZX(ctx, rd, ra, rb) \
    (ctx)->gpr[rd] = (uint64_t)vm_read32((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (ctx)->gpr[rb]))

#define PPU_LDX(ctx, rd, ra, rb) \
    (ctx)->gpr[rd] = vm_read64((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (ctx)->gpr[rb]))

#define PPU_STBX(ctx, rs, ra, rb) \
    vm_write8((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (ctx)->gpr[rb]), (uint8_t)(ctx)->gpr[rs])

#define PPU_STHX(ctx, rs, ra, rb) \
    vm_write16((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (ctx)->gpr[rb]), (uint16_t)(ctx)->gpr[rs])

#define PPU_STWX(ctx, rs, ra, rb) \
    vm_write32((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (ctx)->gpr[rb]), (uint32_t)(ctx)->gpr[rs])

#define PPU_STDX(ctx, rs, ra, rb) \
    vm_write64((uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (ctx)->gpr[rb]), (ctx)->gpr[rs])

/* =========================================================================
 * Branch helpers
 * =====================================================================*/

/* Save return address in LR, jump to target (used by recompiler for bl) */
#define PPU_CALL_FUNC(ctx, target_func, return_addr) do {           \
    (ctx)->lr = (return_addr);                                       \
    target_func(ctx);                                                \
} while(0)

/* Indirect call via function pointer table */
typedef void (*ppu_recompiled_fn)(ppu_context*);

#define PPU_LOOKUP_FUNC(table, addr) \
    ((ppu_recompiled_fn)(table)[(addr) >> 2])

/* Branch condition testing */
#define PPU_CR_BIT(ctx, bit) \
    (((ctx)->cr >> ((bit) ^ 31)) & 1)

/* LR / CTR management */
#define PPU_MTLR(ctx, rs)  (ctx)->lr  = (ctx)->gpr[rs]
#define PPU_MFLR(ctx, rd)  (ctx)->gpr[rd] = (ctx)->lr
#define PPU_MTCTR(ctx, rs) (ctx)->ctr = (ctx)->gpr[rs]
#define PPU_MFCTR(ctx, rd) (ctx)->gpr[rd] = (ctx)->ctr

/* SPR access */
#define PPU_MFXER(ctx, rd) (ctx)->gpr[rd] = (uint64_t)(ctx)->xer
#define PPU_MTXER(ctx, rs) (ctx)->xer = (uint32_t)(ctx)->gpr[rs]

/* =========================================================================
 * VMX / AltiVec vector operations (selected subset)
 *
 * Vector register lanes are indexed in big-endian order:
 *   element 0 = most significant bytes.
 * =====================================================================*/

/* Load/store vector from/to memory */
#if PPU_OPS_SSSE3
#define PPU_LVX(ctx, vd, ra, rb) do {                               \
    uint32_t _ea = (uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (ctx)->gpr[rb]); \
    _ea &= ~0xFu;  /* 16-byte aligned */                            \
    __m128i _v = _mm_loadu_si128((const __m128i*)vm_ptr8(_ea));     \
    _mm_store_si128((__m128i*)&(ctx)->vr[vd], ppu_ops_bswap64_x2_(_v)); \
} while(0)

#define PPU_STVX(ctx, vs, ra, rb) do {                              \
    uint32_t _ea = (uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (ctx)->gpr[rb]); \
    _ea &= ~0xFu;                                                   \
    if (PPU_MEM_UNLIKELY(ppu_mem_store_slow_(g_ww_hi | (uint32_t)g_resv_store_active, _ea))) { \
        const u128* _src = &(ctx)->vr[vs];                          \
        ppu_ops_stvx_slow_(_ea, _src->_u64[0], _src->_u64[1]);      \
    } else {                                                        \
        __m128i _v = ppu_ops_bswap64_x2_(_mm_load_si128((const __m128i*)&(ctx)->vr[vs])); \
        _mm_storeu_si128((__m128i*)vm_ptr8(_ea), _v);               \
    }                                                               \
} while(0)
#elif PPU_OPS_NEON
/* ARM64: vrev64q_u8 swaps the 8 bytes inside each 64-bit lane, matching the
 * big-endian 64-bit vector elements. */
#define PPU_LVX(ctx, vd, ra, rb) do {                               \
    uint32_t _ea = (uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (ctx)->gpr[rb]); \
    _ea &= ~0xFu;  /* 16-byte aligned */                            \
    uint8x16_t _v = vld1q_u8(vm_ptr8(_ea));                         \
    vst1q_u8((uint8_t*)&(ctx)->vr[vd], vrev64q_u8(_v));             \
} while(0)

#define PPU_STVX(ctx, vs, ra, rb) do {                              \
    uint32_t _ea = (uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (ctx)->gpr[rb]); \
    _ea &= ~0xFu;                                                   \
    if (PPU_MEM_UNLIKELY(ppu_mem_store_slow_(g_ww_hi | (uint32_t)g_resv_store_active, _ea))) { \
        const u128* _src = &(ctx)->vr[vs];                          \
        ppu_ops_stvx_slow_(_ea, _src->_u64[0], _src->_u64[1]);      \
    } else {                                                        \
        uint8x16_t _v = vrev64q_u8(vld1q_u8((const uint8_t*)&(ctx)->vr[vs])); \
        vst1q_u8(vm_ptr8(_ea), _v);                                 \
    }                                                               \
} while(0)
#else
#define PPU_LVX(ctx, vd, ra, rb) do {                               \
    uint32_t _ea = (uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (ctx)->gpr[rb]); \
    _ea &= ~0xFu;  /* 16-byte aligned */                            \
    u128* _dst = &(ctx)->vr[vd];                                    \
    _dst->_u64[0] = vm_read64(_ea);                                  \
    _dst->_u64[1] = vm_read64(_ea + 8);                              \
} while(0)

#define PPU_STVX(ctx, vs, ra, rb) do {                              \
    uint32_t _ea = (uint32_t)(((ra) ? (ctx)->gpr[ra] : 0) + (ctx)->gpr[rb]); \
    _ea &= ~0xFu;                                                   \
    if (PPU_MEM_UNLIKELY(ppu_mem_store_slow_(g_ww_hi | (uint32_t)g_resv_store_active, _ea))) { \
        const u128* _src = &(ctx)->vr[vs];                          \
        ppu_ops_stvx_slow_(_ea, _src->_u64[0], _src->_u64[1]);      \
    } else {                                                        \
        uint64_t _raw[2];                                           \
        _raw[0] = ps3_bswap64((ctx)->vr[vs]._u64[0]);               \
        _raw[1] = ps3_bswap64((ctx)->vr[vs]._u64[1]);               \
        memcpy(vm_ptr8(_ea), _raw, 16);                             \
    }                                                               \
} while(0)
#endif

/* Vector add word */
#if PPU_OPS_SSE2
#define PPU_VADDUWM(ctx, vd, va, vb)                                \
    _mm_store_si128((__m128i*)&(ctx)->vr[vd],                       \
        _mm_add_epi32(_mm_load_si128((const __m128i*)&(ctx)->vr[va]), \
                      _mm_load_si128((const __m128i*)&(ctx)->vr[vb])))

/* Vector subtract word */
#define PPU_VSUBUWM(ctx, vd, va, vb)                                \
    _mm_store_si128((__m128i*)&(ctx)->vr[vd],                       \
        _mm_sub_epi32(_mm_load_si128((const __m128i*)&(ctx)->vr[va]), \
                      _mm_load_si128((const __m128i*)&(ctx)->vr[vb])))

/* Vector AND / OR / XOR */
#define PPU_VAND(ctx, vd, va, vb)                                   \
    _mm_store_si128((__m128i*)&(ctx)->vr[vd],                       \
        _mm_and_si128(_mm_load_si128((const __m128i*)&(ctx)->vr[va]), \
                      _mm_load_si128((const __m128i*)&(ctx)->vr[vb])))

#define PPU_VOR(ctx, vd, va, vb)                                    \
    _mm_store_si128((__m128i*)&(ctx)->vr[vd],                       \
        _mm_or_si128(_mm_load_si128((const __m128i*)&(ctx)->vr[va]), \
                     _mm_load_si128((const __m128i*)&(ctx)->vr[vb])))

#define PPU_VXOR(ctx, vd, va, vb)                                   \
    _mm_store_si128((__m128i*)&(ctx)->vr[vd],                       \
        _mm_xor_si128(_mm_load_si128((const __m128i*)&(ctx)->vr[va]), \
                      _mm_load_si128((const __m128i*)&(ctx)->vr[vb])))

/* Vector splat immediate signed word */
#define PPU_VSPLTISW(ctx, vd, simm) do {                            \
    int32_t _val = ((int32_t)((simm) & 0x1F) ^ 0x10) - 0x10;        \
    _mm_store_si128((__m128i*)&(ctx)->vr[vd], _mm_set1_epi32(_val)); \
} while(0)

/* Vector splat word */
#define PPU_VSPLTW(ctx, vd, vb, uimm) do {                          \
    __m128i _b = _mm_load_si128((const __m128i*)&(ctx)->vr[vb]);    \
    __m128i _r;                                                     \
    switch ((uimm) & 3) {                                           \
    case 0:  _r = _mm_shuffle_epi32(_b, _MM_SHUFFLE(0,0,0,0)); break; \
    case 1:  _r = _mm_shuffle_epi32(_b, _MM_SHUFFLE(1,1,1,1)); break; \
    case 2:  _r = _mm_shuffle_epi32(_b, _MM_SHUFFLE(2,2,2,2)); break; \
    default: _r = _mm_shuffle_epi32(_b, _MM_SHUFFLE(3,3,3,3)); break; \
    }                                                               \
    _mm_store_si128((__m128i*)&(ctx)->vr[vd], _r);                  \
} while(0)

/* Vector float add / sub / mul */
#define PPU_VADDFP(ctx, vd, va, vb)                                 \
    _mm_store_ps((float*)&(ctx)->vr[vd],                            \
        _mm_add_ps(_mm_load_ps((const float*)&(ctx)->vr[va]),       \
                   _mm_load_ps((const float*)&(ctx)->vr[vb])))

#define PPU_VSUBFP(ctx, vd, va, vb)                                 \
    _mm_store_ps((float*)&(ctx)->vr[vd],                            \
        _mm_sub_ps(_mm_load_ps((const float*)&(ctx)->vr[va]),       \
                   _mm_load_ps((const float*)&(ctx)->vr[vb])))

#define PPU_VMADDFP(ctx, vd, va, vc, vb)                            \
    _mm_store_ps((float*)&(ctx)->vr[vd],                            \
        _mm_add_ps(_mm_mul_ps(_mm_load_ps((const float*)&(ctx)->vr[va]), \
                              _mm_load_ps((const float*)&(ctx)->vr[vc])), \
                   _mm_load_ps((const float*)&(ctx)->vr[vb])))

/* Vector compare equal word */
#define PPU_VCMPEQUW(ctx, vd, va, vb)                               \
    _mm_store_si128((__m128i*)&(ctx)->vr[vd],                       \
        _mm_cmpeq_epi32(_mm_load_si128((const __m128i*)&(ctx)->vr[va]), \
                        _mm_load_si128((const __m128i*)&(ctx)->vr[vb])))

/* Vector merge high/low word */
#define PPU_VMRGHW(ctx, vd, va, vb)                                 \
    _mm_store_si128((__m128i*)&(ctx)->vr[vd],                       \
        _mm_unpacklo_epi32(_mm_load_si128((const __m128i*)&(ctx)->vr[va]), \
                           _mm_load_si128((const __m128i*)&(ctx)->vr[vb])))

#define PPU_VMRGLW(ctx, vd, va, vb)                                 \
    _mm_store_si128((__m128i*)&(ctx)->vr[vd],                       \
        _mm_unpackhi_epi32(_mm_load_si128((const __m128i*)&(ctx)->vr[va]), \
                           _mm_load_si128((const __m128i*)&(ctx)->vr[vb])))
#elif PPU_OPS_NEON
/* ARM64 NEON equivalents of the SSE2 VMX ops above.  Lanes are loaded and
 * stored with the same memory byte layout as the x86 intrinsics (the caller's
 * register representation), so every op is bit-identical across targets. */
#define PPU_VADDUWM(ctx, vd, va, vb) do {                           \
    uint32x4_t _a = vld1q_u32((const uint32_t*)&(ctx)->vr[va]);     \
    uint32x4_t _b = vld1q_u32((const uint32_t*)&(ctx)->vr[vb]);     \
    vst1q_u32((uint32_t*)&(ctx)->vr[vd], vaddq_u32(_a, _b));        \
} while(0)

#define PPU_VSUBUWM(ctx, vd, va, vb) do {                           \
    uint32x4_t _a = vld1q_u32((const uint32_t*)&(ctx)->vr[va]);     \
    uint32x4_t _b = vld1q_u32((const uint32_t*)&(ctx)->vr[vb]);     \
    vst1q_u32((uint32_t*)&(ctx)->vr[vd], vsubq_u32(_a, _b));        \
} while(0)

#define PPU_VAND(ctx, vd, va, vb) do {                              \
    uint8x16_t _a = vld1q_u8((const uint8_t*)&(ctx)->vr[va]);       \
    uint8x16_t _b = vld1q_u8((const uint8_t*)&(ctx)->vr[vb]);       \
    vst1q_u8((uint8_t*)&(ctx)->vr[vd], vandq_u8(_a, _b));           \
} while(0)

#define PPU_VOR(ctx, vd, va, vb) do {                               \
    uint8x16_t _a = vld1q_u8((const uint8_t*)&(ctx)->vr[va]);       \
    uint8x16_t _b = vld1q_u8((const uint8_t*)&(ctx)->vr[vb]);       \
    vst1q_u8((uint8_t*)&(ctx)->vr[vd], vorrq_u8(_a, _b));           \
} while(0)

#define PPU_VXOR(ctx, vd, va, vb) do {                              \
    uint8x16_t _a = vld1q_u8((const uint8_t*)&(ctx)->vr[va]);       \
    uint8x16_t _b = vld1q_u8((const uint8_t*)&(ctx)->vr[vb]);       \
    vst1q_u8((uint8_t*)&(ctx)->vr[vd], veorq_u8(_a, _b));           \
} while(0)

#define PPU_VSPLTISW(ctx, vd, simm) do {                            \
    int32_t _val = ((int32_t)((simm) & 0x1F) ^ 0x10) - 0x10;        \
    vst1q_s32((int32_t*)&(ctx)->vr[vd], vdupq_n_s32(_val));         \
} while(0)

#define PPU_VSPLTW(ctx, vd, vb, uimm) do {                          \
    uint32x4_t _b = vld1q_u32((const uint32_t*)&(ctx)->vr[vb]);     \
    uint32x4_t _r;                                                  \
    switch ((uimm) & 3) {                                           \
    case 0:  _r = vdupq_laneq_u32(_b, 0); break;                    \
    case 1:  _r = vdupq_laneq_u32(_b, 1); break;                    \
    case 2:  _r = vdupq_laneq_u32(_b, 2); break;                    \
    default: _r = vdupq_laneq_u32(_b, 3); break;                    \
    }                                                               \
    vst1q_u32((uint32_t*)&(ctx)->vr[vd], _r);                       \
} while(0)

#define PPU_VADDFP(ctx, vd, va, vb) do {                            \
    float32x4_t _a = vld1q_f32((const float*)&(ctx)->vr[va]);       \
    float32x4_t _b = vld1q_f32((const float*)&(ctx)->vr[vb]);       \
    vst1q_f32((float*)&(ctx)->vr[vd], vaddq_f32(_a, _b));           \
} while(0)

#define PPU_VSUBFP(ctx, vd, va, vb) do {                            \
    float32x4_t _a = vld1q_f32((const float*)&(ctx)->vr[va]);       \
    float32x4_t _b = vld1q_f32((const float*)&(ctx)->vr[vb]);       \
    vst1q_f32((float*)&(ctx)->vr[vd], vsubq_f32(_a, _b));           \
} while(0)

#define PPU_VMADDFP(ctx, vd, va, vc, vb) do {                       \
    float32x4_t _a = vld1q_f32((const float*)&(ctx)->vr[va]);       \
    float32x4_t _c = vld1q_f32((const float*)&(ctx)->vr[vc]);       \
    float32x4_t _b = vld1q_f32((const float*)&(ctx)->vr[vb]);       \
    vst1q_f32((float*)&(ctx)->vr[vd], vaddq_f32(vmulq_f32(_a, _c), _b)); \
} while(0)

#define PPU_VCMPEQUW(ctx, vd, va, vb) do {                          \
    uint32x4_t _a = vld1q_u32((const uint32_t*)&(ctx)->vr[va]);     \
    uint32x4_t _b = vld1q_u32((const uint32_t*)&(ctx)->vr[vb]);     \
    vst1q_u32((uint32_t*)&(ctx)->vr[vd], vceqq_u32(_a, _b));        \
} while(0)

#define PPU_VMRGHW(ctx, vd, va, vb) do {                            \
    uint32x4_t _a = vld1q_u32((const uint32_t*)&(ctx)->vr[va]);     \
    uint32x4_t _b = vld1q_u32((const uint32_t*)&(ctx)->vr[vb]);     \
    vst1q_u32((uint32_t*)&(ctx)->vr[vd], vzip1q_u32(_a, _b));       \
} while(0)

#define PPU_VMRGLW(ctx, vd, va, vb) do {                            \
    uint32x4_t _a = vld1q_u32((const uint32_t*)&(ctx)->vr[va]);     \
    uint32x4_t _b = vld1q_u32((const uint32_t*)&(ctx)->vr[vb]);     \
    vst1q_u32((uint32_t*)&(ctx)->vr[vd], vzip2q_u32(_a, _b));       \
} while(0)
#else
#define PPU_VADDUWM(ctx, vd, va, vb) do {                          \
    for (int _i = 0; _i < 4; _i++)                                 \
        (ctx)->vr[vd]._u32[_i] = (ctx)->vr[va]._u32[_i] + (ctx)->vr[vb]._u32[_i]; \
} while(0)

#define PPU_VSUBUWM(ctx, vd, va, vb) do {                          \
    for (int _i = 0; _i < 4; _i++)                                 \
        (ctx)->vr[vd]._u32[_i] = (ctx)->vr[va]._u32[_i] - (ctx)->vr[vb]._u32[_i]; \
} while(0)

#define PPU_VAND(ctx, vd, va, vb) do {                             \
    (ctx)->vr[vd]._u64[0] = (ctx)->vr[va]._u64[0] & (ctx)->vr[vb]._u64[0]; \
    (ctx)->vr[vd]._u64[1] = (ctx)->vr[va]._u64[1] & (ctx)->vr[vb]._u64[1]; \
} while(0)

#define PPU_VOR(ctx, vd, va, vb) do {                              \
    (ctx)->vr[vd]._u64[0] = (ctx)->vr[va]._u64[0] | (ctx)->vr[vb]._u64[0]; \
    (ctx)->vr[vd]._u64[1] = (ctx)->vr[va]._u64[1] | (ctx)->vr[vb]._u64[1]; \
} while(0)

#define PPU_VXOR(ctx, vd, va, vb) do {                             \
    (ctx)->vr[vd]._u64[0] = (ctx)->vr[va]._u64[0] ^ (ctx)->vr[vb]._u64[0]; \
    (ctx)->vr[vd]._u64[1] = (ctx)->vr[va]._u64[1] ^ (ctx)->vr[vb]._u64[1]; \
} while(0)

#define PPU_VSPLTISW(ctx, vd, simm) do {                           \
    int32_t _val = ((int32_t)((simm) & 0x1F) ^ 0x10) - 0x10;       \
    for (int _i = 0; _i < 4; _i++)                                 \
        (ctx)->vr[vd]._s32[_i] = _val;                              \
} while(0)

#define PPU_VSPLTW(ctx, vd, vb, uimm) do {                        \
    uint32_t _val = (ctx)->vr[vb]._u32[(uimm) & 3];                \
    for (int _i = 0; _i < 4; _i++)                                 \
        (ctx)->vr[vd]._u32[_i] = _val;                              \
} while(0)

#define PPU_VADDFP(ctx, vd, va, vb) do {                           \
    for (int _i = 0; _i < 4; _i++)                                 \
        (ctx)->vr[vd]._f32[_i] = (ctx)->vr[va]._f32[_i] + (ctx)->vr[vb]._f32[_i]; \
} while(0)

#define PPU_VSUBFP(ctx, vd, va, vb) do {                           \
    for (int _i = 0; _i < 4; _i++)                                 \
        (ctx)->vr[vd]._f32[_i] = (ctx)->vr[va]._f32[_i] - (ctx)->vr[vb]._f32[_i]; \
} while(0)

#define PPU_VMADDFP(ctx, vd, va, vc, vb) do {                     \
    for (int _i = 0; _i < 4; _i++)                                 \
        (ctx)->vr[vd]._f32[_i] = (ctx)->vr[va]._f32[_i] * (ctx)->vr[vc]._f32[_i] + (ctx)->vr[vb]._f32[_i]; \
} while(0)

#define PPU_VCMPEQUW(ctx, vd, va, vb) do {                         \
    for (int _i = 0; _i < 4; _i++)                                 \
        (ctx)->vr[vd]._u32[_i] = ((ctx)->vr[va]._u32[_i] == (ctx)->vr[vb]._u32[_i]) \
            ? 0xFFFFFFFFu : 0;                                      \
} while(0)

#define PPU_VMRGHW(ctx, vd, va, vb) do {                           \
    u128 _tmp;                                                      \
    _tmp._u32[0] = (ctx)->vr[va]._u32[0];                          \
    _tmp._u32[1] = (ctx)->vr[vb]._u32[0];                          \
    _tmp._u32[2] = (ctx)->vr[va]._u32[1];                          \
    _tmp._u32[3] = (ctx)->vr[vb]._u32[1];                          \
    (ctx)->vr[vd] = _tmp;                                           \
} while(0)

#define PPU_VMRGLW(ctx, vd, va, vb) do {                           \
    u128 _tmp;                                                      \
    _tmp._u32[0] = (ctx)->vr[va]._u32[2];                          \
    _tmp._u32[1] = (ctx)->vr[vb]._u32[2];                          \
    _tmp._u32[2] = (ctx)->vr[va]._u32[3];                          \
    _tmp._u32[3] = (ctx)->vr[vb]._u32[3];                          \
    (ctx)->vr[vd] = _tmp;                                           \
} while(0)
#endif

/* Vector permute (SSSE3: 6 ops, zero stack spill, zero blendv/cmpgt).
 * On SSE4.1/AVX2 the blend form uses two splat masks instead of three: the
 * low 4 control bits index both tables and bit 4 selects the table.  The
 * 16-bit shift moves each byte's bit 4 to its bit 7, which blendv reads;
 * the mask discards the shifted cross-byte bits. */
#if PPU_OPS_SSE41
#define PPU_VPERM(ctx, vd, va, vb, vc) do {                        \
    __m128i _a   = _mm_load_si128((const __m128i*)&(ctx)->vr[va]); \
    __m128i _b   = _mm_load_si128((const __m128i*)&(ctx)->vr[vb]); \
    __m128i _c   = _mm_load_si128((const __m128i*)&(ctx)->vr[vc]); \
    __m128i _idx = _mm_and_si128(_c, _mm_load_si128((const __m128i*)ppu_ops_vperm_0f)); \
    __m128i _pa  = _mm_shuffle_epi8(_a, _idx);                     \
    __m128i _pb  = _mm_shuffle_epi8(_b, _idx);                     \
    /* blendv reads only bit 7 of each byte; the 16-bit shift puts control \
     * bit 4 there (cross-byte bits land in bits 0..2 and are ignored), so \
     * no mask AND is needed. */ \
    __m128i _sel = _mm_slli_epi16(_c, 3);                           \
    _mm_store_si128((__m128i*)&(ctx)->vr[vd], _mm_blendv_epi8(_pa, _pb, _sel)); \
} while(0)
#elif PPU_OPS_SSSE3
#define PPU_VPERM(ctx, vd, va, vb, vc) do {                        \
    __m128i _a   = _mm_load_si128((const __m128i*)&(ctx)->vr[va]); \
    __m128i _b   = _mm_load_si128((const __m128i*)&(ctx)->vr[vb]); \
    __m128i _m   = _mm_and_si128(_mm_load_si128((const __m128i*)&(ctx)->vr[vc]), \
                                 _mm_load_si128((const __m128i*)ppu_ops_vperm_1f)); \
    __m128i _pa  = _mm_shuffle_epi8(_a, _mm_add_epi8(_m, \
                                 _mm_load_si128((const __m128i*)ppu_ops_vperm_70))); \
    __m128i _pb  = _mm_shuffle_epi8(_b, _mm_add_epi8(_m, \
                                 _mm_load_si128((const __m128i*)ppu_ops_vperm_f0))); \
    _mm_store_si128((__m128i*)&(ctx)->vr[vd], _mm_or_si128(_pa, _pb)); \
} while(0)
#elif PPU_OPS_NEON
/* ARM64: TBL over the 32-byte {va, vb} table is the native byte permute;
 * masking the control to 5 bits gives the same [0,31] modulo as PPC vperm. */
#define PPU_VPERM(ctx, vd, va, vb, vc) do {                        \
    uint8x16x2_t _tab;                                              \
    _tab.val[0] = vld1q_u8((const uint8_t*)&(ctx)->vr[va]);         \
    _tab.val[1] = vld1q_u8((const uint8_t*)&(ctx)->vr[vb]);         \
    uint8x16_t _m = vandq_u8(vld1q_u8((const uint8_t*)&(ctx)->vr[vc]), \
                             vdupq_n_u8(0x1F));                     \
    vst1q_u8((uint8_t*)&(ctx)->vr[vd], vqtbl2q_u8(_tab, _m));       \
} while(0)
#else
/* Portable fallback: copy the 32-byte source table into a contiguous u128
 * pair and permute bytes with a compact indexed loop.  Keep it out of line:
 * inlining the 16-iteration gather at every VMX site bloats lifted TUs and
 * makes GCC allocate a stack frame + stack-protector canary around it.  The
 * attribute keeps the function frame canary-free where supported. */
#if defined(_MSC_VER)
#  define PPU_OPS_VPERM_ATTR static PPU_OPS_UNUSED __declspec(noinline)
#elif defined(__clang__) || (defined(__GNUC__) && (__GNUC__ >= 11))
#  define PPU_OPS_VPERM_ATTR static PPU_OPS_UNUSED __attribute__((noinline, no_stack_protector))
#elif defined(__GNUC__)
#  define PPU_OPS_VPERM_ATTR static PPU_OPS_UNUSED __attribute__((noinline))
#else
#  define PPU_OPS_VPERM_ATTR static PPU_OPS_UNUSED
#endif
PPU_OPS_VPERM_ATTR void ppu_ops_vperm_(ppu_context* ctx, int vd, int va,
                                       int vb, int vc)
{
    u128 _ab[2];
    _ab[0] = ctx->vr[va];
    _ab[1] = ctx->vr[vb];
    const u128* _ctrl = &ctx->vr[vc];
    const uint8_t* _table = (const uint8_t*)_ab;
    u128 _tmp;
    /* Keep this byte gather as a compact loop: fully unrolling it makes Clang
     * materialize 16 live byte results plus the table on the stack (six
     * callee-saved pushes and per-byte spills) for no gain on the cold
     * fallback path. */
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__) && (__GNUC__ >= 8)
#pragma GCC unroll 1
#endif
    for (int _i = 0; _i < 16; _i++)
        _tmp._u8[_i] = _table[_ctrl->_u8[_i] & 0x1Fu];
    ctx->vr[vd] = _tmp;
}
#undef PPU_OPS_VPERM_ATTR
#define PPU_VPERM(ctx, vd, va, vb, vc) \
    ppu_ops_vperm_((ctx), (vd), (va), (vb), (vc))
#endif

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* PPU_OPS_H */
