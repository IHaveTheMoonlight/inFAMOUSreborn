/*
 * ps3recomp - RSX Fragment Program (NV40 ISA) → HLSL decompiler
 *
 * See rsx_fp_decompiler.h and docs/RSX_FRAGMENT_PROGRAM.md.
 *
 * The encoding (4 words / 16 bytes per instruction; CONST sources carry an
 * inline 16-byte constant in the following slot) is taken verbatim from
 * Mesa/nouveau nvfx_shader.h. Bit positions are spelled out as named macros
 * below so this file is self-documenting.
 */

#include <stdlib.h>
#include "rsx_fp_decompiler.h"
#include "ps3emu/blood_hybrid.h"
#include <stdio.h>
#include <string.h>

#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || \
     defined(_M_IX86)) && defined(__AVX2__)
#define FP_HAVE_AVX2 1
#define FP_HAVE_SSE2 1
#include <immintrin.h>
#elif defined(__SSE2__) || \
    (defined(_MSC_VER) && (defined(_M_X64) || \
        (defined(_M_IX86_FP) && _M_IX86_FP >= 2)))
#define FP_HAVE_SSE2 1
#include <emmintrin.h>
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64)
#define FP_HAVE_NEON 1
#include <arm_neon.h>
#endif

#if defined(_MSC_VER)
#define FP_COLD_NOINLINE __declspec(noinline)
#define FP_NOINLINE __declspec(noinline)
#define FP_FORCEINLINE static __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define FP_COLD_NOINLINE __attribute__((noinline, cold))
#define FP_NOINLINE __attribute__((noinline))
#define FP_FORCEINLINE static inline __attribute__((always_inline))
#else
#define FP_COLD_NOINLINE
#define FP_NOINLINE
#define FP_FORCEINLINE static inline
#endif

#if defined(__GNUC__) || defined(__clang__)
#define FP_LIKELY(x)   __builtin_expect(!!(x), 1)
#define FP_UNLIKELY(x) __builtin_expect(!!(x), 0)
/* Bypasses the fortified memcpy wrapper for known-constant small copies so
 * the compiler always expands them to inline register moves. */
#define FP_MEMCPY_SMALL __builtin_memcpy
#else
#define FP_LIKELY(x)   (x)
#define FP_UNLIKELY(x) (x)
#define FP_MEMCPY_SMALL memcpy
#endif

/* ---- DWORD 0 (OPDEST) --------------------------------------------------- */
#define FP_END              (1u << 0)
#define FP_OUT_REG_SHIFT    1
#define FP_OUT_REG_MASK     (63u << 1)
#define FP_OUT_HALF         (1u << 7)
#define FP_COND_WRITE       (1u << 8)
#define FP_OUT_MASK_SHIFT   9          /* X@9 Y@10 Z@11 W@12 */
#define FP_INPUT_SRC_SHIFT  13
#define FP_INPUT_SRC_MASK   (15u << 13)
#define FP_TEX_UNIT_SHIFT   17
#define FP_TEX_UNIT_MASK    (15u << 17)
#define FP_OPCODE_SHIFT     24
#define FP_OPCODE_MASK      (0x3Fu << 24)
#define FP_OUT_NONE         (1u << 30)
#define FP_OUT_SAT          (1u << 31)

/* ---- DWORD 1/2/3 (SRC0/1/2) --------------------------------------------- */
#define FP_REG_TYPE_SHIFT   0
#define FP_REG_TYPE_MASK    (3u << 0)
#define   FP_REG_TYPE_TEMP  0
#define   FP_REG_TYPE_INPUT 1
#define   FP_REG_TYPE_CONST 2
#define FP_SRC_REG_SHIFT    2
#define FP_SRC_REG_MASK     (63u << 2)
#define FP_SRC_HALF         (1u << 8)
#define FP_SRC_SWZ_SHIFT    9          /* X@9 Y@11 Z@13 W@15, 2 bits each */
#define FP_SRC_NEGATE       (1u << 17)
#define FP_SRC0_ABS         (1u << 29) /* in DWORD1 */
#define FP_SRC1_ABS         (1u << 18) /* in DWORD2 */
#define FP_BRANCH           (1u << 31) /* DWORD2 bit31: instruction is a branch */

/* ---- Execution-condition / condition-code fields (SRC0 = DWORD1) ---------
 * The NV40 fragment ISA predicates each instruction on a condition register
 * (CC0/CC1). Layout verified against RPCS3's RSXFragmentProgram.h SRC0 union
 * (exec_if_lt@18, exec_if_eq@19, exec_if_gr@20, cond_swizzle@21..28,
 * cond_mod_reg_index@30, cond_reg_index@31) and OPDEST.set_cond@8. All three
 * exec bits set (0b111) == unconditional (the default); none set == never.
 * Dropped entirely until now: MEASURED present in 4 of this capture's 43
 * fragment programs (scratch/a010_reports/fragment/, cond_detail_out.txt) —
 * genuine SET_CC→exec_if producer/consumer pairs (incl. conditional TEX). */
#define FP_EXEC_IF_LT       (1u << 18)
#define FP_EXEC_IF_EQ       (1u << 19)
#define FP_EXEC_IF_GR       (1u << 20)
#define FP_COND_SWZ_SHIFT   21          /* X@21 Y@23 Z@25 W@27, 2 bits each */
#define FP_COND_MOD_REG     (1u << 30)  /* set_cond WRITE target: cc0/cc1     */
#define FP_COND_REG         (1u << 31)  /* exec_if READ source:   cc0/cc1     */

/* ---- Opcodes ------------------------------------------------------------ */
enum {
    OP_NOP=0x00, OP_MOV=0x01, OP_MUL=0x02, OP_ADD=0x03, OP_MAD=0x04,
    OP_DP3=0x05, OP_DP4=0x06, OP_DST=0x07, OP_MIN=0x08, OP_MAX=0x09,
    OP_SLT=0x0A, OP_SGE=0x0B, OP_SLE=0x0C, OP_SGT=0x0D, OP_SNE=0x0E,
    OP_SEQ=0x0F, OP_FRC=0x10, OP_FLR=0x11, OP_KIL=0x12, OP_PK4B=0x13,
    OP_UP4B=0x14, OP_DDX=0x15, OP_DDY=0x16, OP_TEX=0x17, OP_TXP=0x18,
    OP_TXD=0x19, OP_RCP=0x1A, OP_RSQ=0x1B, OP_EX2=0x1C, OP_LG2=0x1D,
    OP_LIT=0x1E, OP_LRP=0x1F, OP_STR=0x20, OP_SFL=0x21, OP_COS=0x22,
    OP_SIN=0x23, OP_PK2H=0x24, OP_UP2H=0x25, OP_POW=0x26, OP_PK4UB=0x27,
    OP_UP4UB=0x28, OP_PK2US=0x29, OP_UP2US=0x2A, OP_DP2A=0x2E, OP_TXL=0x2F,
    OP_TXB=0x31, OP_RFL=0x36, OP_DP2=0x38, OP_NRM=0x39, OP_DIV=0x3A,
    OP_DIVSQ=0x3B, OP_LIF=0x3C, OP_FENCT=0x3D, OP_FENCB=0x3E
};

const char* rsx_fp_opcode_name(u32 op)
{
    switch (op) {
    case OP_NOP: return "NOP"; case OP_MOV: return "MOV"; case OP_MUL: return "MUL";
    case OP_ADD: return "ADD"; case OP_MAD: return "MAD"; case OP_DP3: return "DP3";
    case OP_DP4: return "DP4"; case OP_DST: return "DST"; case OP_MIN: return "MIN";
    case OP_MAX: return "MAX"; case OP_SLT: return "SLT"; case OP_SGE: return "SGE";
    case OP_SLE: return "SLE"; case OP_SGT: return "SGT"; case OP_SNE: return "SNE";
    case OP_SEQ: return "SEQ"; case OP_FRC: return "FRC"; case OP_FLR: return "FLR";
    case OP_KIL: return "KIL"; case OP_DDX: return "DDX"; case OP_DDY: return "DDY";
    case OP_TEX: return "TEX"; case OP_TXP: return "TXP"; case OP_TXD: return "TXD";
    case OP_RCP: return "RCP"; case OP_RSQ: return "RSQ"; case OP_EX2: return "EX2";
    case OP_LG2: return "LG2"; case OP_LIT: return "LIT"; case OP_LRP: return "LRP";
    case OP_STR: return "STR"; case OP_SFL: return "SFL"; case OP_COS: return "COS";
    case OP_SIN: return "SIN"; case OP_POW: return "POW"; case OP_DP2A: return "DP2A";
    case OP_TXL: return "TXL"; case OP_TXB: return "TXB"; case OP_RFL: return "RFL";
    case OP_DIV: return "DIV"; case OP_DP2: return "DP2"; case OP_NRM: return "NRM";
    case OP_DIVSQ: return "DIVSQ"; case OP_LIF: return "LIF";
    case OP_FENCT: return "FENCT"; case OP_FENCB: return "FENCB";
    default:     return "?";
    }
}

/* Mnemonic lengths mirroring rsx_fp_opcode_name (unknown opcode -> "?"). */
static const u8 fp_opcode_name_len_tab[64] = {
    [OP_NOP] = 3, [OP_MOV] = 3, [OP_MUL] = 3, [OP_ADD] = 3, [OP_MAD] = 3,
    [OP_DP3] = 3, [OP_DP4] = 3, [OP_DST] = 3, [OP_MIN] = 3, [OP_MAX] = 3,
    [OP_SLT] = 3, [OP_SGE] = 3, [OP_SLE] = 3, [OP_SGT] = 3, [OP_SNE] = 3,
    [OP_SEQ] = 3, [OP_FRC] = 3, [OP_FLR] = 3, [OP_KIL] = 3,
    [OP_DDX] = 3, [OP_DDY] = 3, [OP_TEX] = 3, [OP_TXP] = 3,
    [OP_TXD] = 3, [OP_RCP] = 3, [OP_RSQ] = 3, [OP_EX2] = 3, [OP_LG2] = 3,
    [OP_LIT] = 3, [OP_LRP] = 3, [OP_STR] = 3, [OP_SFL] = 3, [OP_COS] = 3,
    [OP_SIN] = 3, [OP_POW] = 3, [OP_DP2A] = 4,
    [OP_TXL] = 3, [OP_TXB] = 3, [OP_RFL] = 3, [OP_DP2] = 3, [OP_NRM] = 3,
    [OP_DIV] = 3, [OP_DIVSQ] = 5, [OP_LIF] = 3, [OP_FENCT] = 5, [OP_FENCB] = 5
};

static inline u32 fp_opcode_name_len(u32 op)
{
    if (op >= 64u) return 1u;
    const u8 n = fp_opcode_name_len_tab[op];
    return n ? (u32)n : 1u;
}

/* ------------------------------------------------------------------------- */

/* Fast internal word reader: the public rsx_fp_read_word is a separate
 * translation-unit entry point, while every scanning loop in this file wants
 * the big-endian load + 16-bit half-word swap inlined. */
FP_FORCEINLINE u32 fp_read_word_fast(const u8* p)
{
    u32 be;
    memcpy(&be, p, 4);
#if defined(__clang__) || defined(__GNUC__)
    be = __builtin_bswap32(be);
#elif defined(_MSC_VER)
    be = _byteswap_ulong(be);
#else
    be = ((be >> 24) & 0xFFu) | ((be >> 8) & 0xFF00u) |
         ((be << 8) & 0xFF0000u) | ((be << 24) & 0xFF000000u);
#endif
    return (be << 16) | (be >> 16);   /* 16-bit half-word swap */
}

u32 rsx_fp_read_word(const u8* p)
{
    return fp_read_word_fast(p);
}

/* Four consecutive guest instruction/constant words in one 16-byte chunk.
 * The word transform is just a byte swap inside each 16-bit lane, so on SSE2
 * hosts one vector load plus two shifts handles all four words. */
typedef struct { u32 w0, w1, w2, w3; } fp_words16;

#if defined(FP_HAVE_SSE2)
FP_FORCEINLINE __m128i fp_guest_words16_sse(const u8* p)
{
    const __m128i v = _mm_loadu_si128((const __m128i*)p);
    return _mm_or_si128(_mm_slli_epi16(v, 8), _mm_srli_epi16(v, 8));
}

FP_FORCEINLINE int fp_words16_sse_finite(__m128i v)
{
    const __m128i m = _mm_and_si128(v, _mm_set1_epi32(0x7FFFFFFF));
    const __m128i gt = _mm_cmpgt_epi32(m, _mm_set1_epi32(0x7F61B1E6));
    return _mm_movemask_epi8(gt) == 0;
}

FP_FORCEINLINE fp_words16 fp_words16_from_sse128(__m128i v)
{
    fp_words16 r;
    r.w0 = (u32)_mm_cvtsi128_si32(v);
    r.w1 = (u32)_mm_cvtsi128_si32(_mm_srli_si128(v, 4));
    r.w2 = (u32)_mm_cvtsi128_si32(_mm_srli_si128(v, 8));
    r.w3 = (u32)_mm_cvtsi128_si32(_mm_srli_si128(v, 12));
    return r;
}
#endif

#if defined(FP_HAVE_NEON)
FP_FORCEINLINE uint32x4_t fp_guest_words16_neon(const u8* p)
{
    const uint8x16_t b = vld1q_u8(p);
    return vreinterpretq_u32_u8(vrev16q_u8(b));
}

FP_FORCEINLINE int fp_words16_neon_finite(uint32x4_t v)
{
    const uint32x4_t m = vandq_u32(v, vdupq_n_u32(0x7FFFFFFFu));
    const uint32x4_t gt = vcgtq_u32(m, vdupq_n_u32(0x7F61B1E6u));
    return (vgetq_lane_u32(gt, 0) | vgetq_lane_u32(gt, 1) |
            vgetq_lane_u32(gt, 2) | vgetq_lane_u32(gt, 3)) == 0;
}

FP_FORCEINLINE fp_words16 fp_words16_from_neon(uint32x4_t v)
{
    fp_words16 r;
    r.w0 = (u32)vgetq_lane_u32(v, 0);
    r.w1 = (u32)vgetq_lane_u32(v, 1);
    r.w2 = (u32)vgetq_lane_u32(v, 2);
    r.w3 = (u32)vgetq_lane_u32(v, 3);
    return r;
}
#endif

FP_FORCEINLINE fp_words16 fp_read_words16_fast(const u8* p)
{
    fp_words16 r;
#if defined(FP_HAVE_SSE2)
    r = fp_words16_from_sse128(fp_guest_words16_sse(p));
#elif defined(FP_HAVE_NEON)
    r = fp_words16_from_neon(fp_guest_words16_neon(p));
#else
    r.w0 = fp_read_word_fast(p + 0);
    r.w1 = fp_read_word_fast(p + 4);
    r.w2 = fp_read_word_fast(p + 8);
    r.w3 = fp_read_word_fast(p + 12);
#endif
    return r;
}

/* Load four/eight consecutive bytes as one little-endian word on any host. */
FP_FORCEINLINE u32 fp_load_le32(const u8* p)
{
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    u32 w;
    memcpy(&w, p, 4u);
    return w;
#elif defined(_MSC_VER) || defined(_WIN32)
    u32 w;
    memcpy(&w, p, 4u);
    return w;
#else
    return (u32)p[0] | ((u32)p[1] << 8) |
           ((u32)p[2] << 16) | ((u32)p[3] << 24);
#endif
}

FP_FORCEINLINE u64 fp_load_le64(const u8* p)
{
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    u64 w;
    memcpy(&w, p, 8u);
    return w;
#elif defined(_MSC_VER) || defined(_WIN32)
    u64 w;
    memcpy(&w, p, 8u);
    return w;
#else
    return (u64)fp_load_le32(p) | ((u64)fp_load_le32(p + 4) << 32);
#endif
}

/* Raw 16-byte instruction slot: two little-endian 64-bit halves, no word
 * byte-swapping. The scanner loops only test a handful of fields; taking them
 * straight from the raw bytes avoids decoding all four words. Because word 0
 * of the decoded instruction is raw bytes (p1,p0,p3,p2), e.g. END is raw bit
 * 8, opcode raw bits 16..21, tex unit raw bits 25..28, and the source
 * register type of word 1/2/3 sits at raw bits 40..41 of the low half and bits
 * 8..9 / 40..41 of the high half. */
typedef struct { u64 lo, hi; } fp_raw16;

FP_FORCEINLINE fp_raw16 fp_read_raw16(const u8* p)
{
    fp_raw16 r;
    r.lo = fp_load_le64(p);
    r.hi = fp_load_le64(p + 8);
    return r;
}

#define FP_RAW_END(lo)       ((u32)((lo) >> 8) & 1u)
#define FP_RAW_OPCODE(lo)    ((u32)((lo) >> 16) & 0x3Fu)
#define FP_RAW_TEXUNIT(lo)   ((u32)((lo) >> 25) & 0xFu)
#define FP_RAW_W1_CONST(lo)  ((((lo) >> 40) & 3u) == FP_REG_TYPE_CONST)
#define FP_RAW_W2_CONST(hi)  ((((hi) >> 8) & 3u) == FP_REG_TYPE_CONST)
#define FP_RAW_W3_CONST(hi)  ((((hi) >> 40) & 3u) == FP_REG_TYPE_CONST)
#define FP_RAW_W2_BRANCH(hi) ((u32)((hi) >> 23) & 1u)
#define FP_RAW_HAS_CONST(r)  (FP_RAW_W1_CONST((r).lo) || \
                              FP_RAW_W2_CONST((r).hi) || \
                              FP_RAW_W3_CONST((r).hi))

FP_FORCEINLINE u64 fp_swap16_lanes64(u64 v)
{
    return ((v & 0x00FF00FF00FF00FFull) << 8) |
           ((v >> 8) & 0x00FF00FF00FF00FFull);
}

FP_FORCEINLINE fp_words16 fp_words16_from_raw(const fp_raw16* r)
{
    const u64 lo = fp_swap16_lanes64(r->lo);
    const u64 hi = fp_swap16_lanes64(r->hi);
    fp_words16 w;
    w.w0 = (u32)lo;
    w.w1 = (u32)(lo >> 32);
    w.w2 = (u32)hi;
    w.w3 = (u32)(hi >> 32);
    return w;
}

FP_FORCEINLINE int fp_word_is_tex_op(u32 op)
{
    const u64 mask =
        (1ull << OP_TEX) | (1ull << OP_TXP) | (1ull << OP_TXD) |
        (1ull << OP_TXL) | (1ull << OP_TXB);
    return (int)((mask >> op) & 1ull);
}

u32 rsx_fp_texture_mask(const u8* ucode, u32 max_bytes)
{
    if (!ucode) return 0xFFFFu;
    u32 mask = 0;
    u32 off = 0;
    while (off + 32u <= max_bytes) {
        const fp_raw16 a = fp_read_raw16(ucode + off);
        const fp_raw16 b = fp_read_raw16(ucode + off + 16);
        off += 16u;
        {
            const u32 op = FP_RAW_OPCODE(a.lo);
            if (FP_RAW_W2_BRANCH(a.hi)) return 0xFFFFu;
            if (fp_word_is_tex_op(op))
                mask |= 1u << FP_RAW_TEXUNIT(a.lo);
            if (FP_RAW_HAS_CONST(a)) {
                off += 16u;   /* the second half of the pair is the payload */
                if (FP_RAW_END(a.lo)) return mask;
                continue;
            }
            if (FP_RAW_END(a.lo)) return mask;
        }
        {
            const u32 op = FP_RAW_OPCODE(b.lo);
            if (FP_RAW_W2_BRANCH(b.hi)) return 0xFFFFu;
            if (fp_word_is_tex_op(op))
                mask |= 1u << FP_RAW_TEXUNIT(b.lo);
            off += 16u;
            if (FP_RAW_HAS_CONST(b)) {
                if (off + 16u > max_bytes) return 0xFFFFu;
                off += 16u;
            }
            if (FP_RAW_END(b.lo)) return mask;
        }
    }
    while (off + 16u <= max_bytes) {
        const fp_raw16 iw = fp_read_raw16(ucode + off);
        const u32 op = FP_RAW_OPCODE(iw.lo);
        /* Branch destinations may extend past the first END instruction.
         * Keep all bindings for flow-control programs until CFG analysis exists. */
        if (FP_RAW_W2_BRANCH(iw.hi)) return 0xFFFFu;
        if (fp_word_is_tex_op(op))
            mask |= 1u << FP_RAW_TEXUNIT(iw.lo);
        off += 16u;
        if (FP_RAW_HAS_CONST(iw)) {
            if (off + 16u > max_bytes) return 0xFFFFu;
            off += 16u;
        }
        if (FP_RAW_END(iw.lo)) return mask;
    }
    return 0xFFFFu;
}

u32 rsx_fp_program_size(const u8* ucode, u32 max_bytes)
{
    if (!ucode) return 0;
    u32 off = 0;
    while (off + 32u <= max_bytes) {
        const fp_raw16 a = fp_read_raw16(ucode + off);
        const fp_raw16 b = fp_read_raw16(ucode + off + 16);
        off += 16u;
        if (FP_RAW_HAS_CONST(a)) {
            off += 16u;
            if (FP_RAW_END(a.lo)) return off;
            continue;
        }
        if (FP_RAW_END(a.lo)) return off;
        off += 16u;
        if (FP_RAW_HAS_CONST(b)) {
            if (off + 16u <= max_bytes) off += 16u;
        }
        if (FP_RAW_END(b.lo)) return off;
    }
    while (off + 16u <= max_bytes) {
        const fp_raw16 iw = fp_read_raw16(ucode + off);
        off += 16u;
        /* A CONST source pulls an inline 16-byte constant slot. */
        if (FP_RAW_HAS_CONST(iw)) {
            if (off + 16u <= max_bytes) off += 16u;
        }
        if (FP_RAW_END(iw.lo)) return off;
    }
    return 0;
}

unsigned long long g_rsx_fp_nonfinite_constants = 0;

/* An inline fragment constant is never legitimately non-finite.  A NaN one
 * poisons every pixel the program touches, which on an FP16 HDR target shows
 * up as a saturated white fill rather than as an obviously broken draw.
 * Substitute zero and count it so the underlying bad read stays visible. */
FP_FORCEINLINE u32 fp_sanitize_constant_word(u32 w)
{
    /* Exact integer magnitude check for |f| <= 3.0e38f (bits 0x7F61B1E6u):
     * rejects NaN (> 0x7F800000), +-Inf (== 0x7F800000), and |f| > 3.0e38f
     * in a single integer compare with zero FP/XMM domain crossing. */
    if (FP_LIKELY((w & 0x7FFFFFFFu) <= 0x7F61B1E6u))
        return w;
    g_rsx_fp_nonfinite_constants++;
    return 0;
}

u32 rsx_fp_sanitize_constant_word(u32 w)
{
    return fp_sanitize_constant_word(w);
}

FP_FORCEINLINE fp_words16 fp_sanitize_words16(fp_words16 w)
{
    const u32 m = 0x7FFFFFFFu;
    if (FP_LIKELY(((w.w0 & m) <= 0x7F61B1E6u) &&
                  ((w.w1 & m) <= 0x7F61B1E6u) &&
                  ((w.w2 & m) <= 0x7F61B1E6u) &&
                  ((w.w3 & m) <= 0x7F61B1E6u)))
        return w;
    w.w0 = fp_sanitize_constant_word(w.w0);
    w.w1 = fp_sanitize_constant_word(w.w1);
    w.w2 = fp_sanitize_constant_word(w.w2);
    w.w3 = fp_sanitize_constant_word(w.w3);
    return w;
}

#if !defined(FP_HAVE_SSE2) && !defined(FP_HAVE_NEON)
/* Read an inline constant directly from guest memory, sanitizing all four
 * lanes. */
FP_FORCEINLINE fp_words16 fp_read_sanitized_words16(const u8* p)
{
    return fp_sanitize_words16(fp_read_words16_fast(p));
}
#endif

FP_FORCEINLINE void fp_read_sanitized_float4(const u8* p, float* k)
{
#if defined(FP_HAVE_SSE2)
    const __m128i v = fp_guest_words16_sse(p);
    if (FP_LIKELY(fp_words16_sse_finite(v))) {
        _mm_storeu_ps(k, _mm_castsi128_ps(v));
        return;
    }
    const fp_words16 w = fp_sanitize_words16(fp_words16_from_sse128(v));
#elif defined(FP_HAVE_NEON)
    const uint32x4_t v = fp_guest_words16_neon(p);
    if (FP_LIKELY(fp_words16_neon_finite(v))) {
        vst1q_f32(k, vreinterpretq_f32_u32(v));
        return;
    }
    const fp_words16 w = fp_sanitize_words16(fp_words16_from_neon(v));
#else
    const fp_words16 w = fp_read_sanitized_words16(p);
#endif
    memcpy(&k[0], &w.w0, 4u);
    memcpy(&k[1], &w.w1, 4u);
    memcpy(&k[2], &w.w2, 4u);
    memcpy(&k[3], &w.w3, 4u);
}

int rsx_fp_collect_constants(
    const u8* ucode, u32 max_bytes, rsx_fp_constant_block* out)
{
    if (!ucode || !out)
        return -1;
    /* Only the populated slots are meaningful; zeroing the whole 32 KiB
     * block on every draw was a large per-draw memset that no caller reads. */
    u32 count = 0;
    out->count = 0;

    u32 off = 0;
    while (off + 32u <= max_bytes) {
        const fp_raw16 a = fp_read_raw16(ucode + off);
        const fp_raw16 b = fp_read_raw16(ucode + off + 16);
        off += 16u;
        if (FP_RAW_HAS_CONST(a)) {
            if (count >= RSX_FP_MAX_INLINE_CONSTANTS) {
                out->count = count;
                return -1;
            }
            const fp_words16 cw = fp_sanitize_words16(fp_words16_from_raw(&b));
            u32* dst = out->values[count];
            dst[0] = cw.w0;
            dst[1] = cw.w1;
            dst[2] = cw.w2;
            dst[3] = cw.w3;
            count++;
            off += 16u;
            if (FP_RAW_END(a.lo)) {
                out->count = count;
                return (int)count;
            }
            continue;
        }
        if (FP_RAW_END(a.lo)) {
            out->count = count;
            return (int)count;
        }
        off += 16u;
        if (FP_RAW_HAS_CONST(b)) {
            if (off + 16u > max_bytes ||
                count >= RSX_FP_MAX_INLINE_CONSTANTS) {
                out->count = count;
                return -1;
            }
            const fp_raw16 c = fp_read_raw16(ucode + off);
            const fp_words16 cw = fp_sanitize_words16(fp_words16_from_raw(&c));
            u32* dst = out->values[count];
            dst[0] = cw.w0;
            dst[1] = cw.w1;
            dst[2] = cw.w2;
            dst[3] = cw.w3;
            count++;
            off += 16u;
        }
        if (FP_RAW_END(b.lo)) {
            out->count = count;
            return (int)count;
        }
    }
    while (off + 16u <= max_bytes) {
        const fp_raw16 iw = fp_read_raw16(ucode + off);
        off += 16u;
        if (FP_RAW_HAS_CONST(iw)) {
            if (off + 16u > max_bytes ||
                count >= RSX_FP_MAX_INLINE_CONSTANTS) {
                out->count = count;
                return -1;
            }
            const fp_raw16 c = fp_read_raw16(ucode + off);
            const fp_words16 cw = fp_sanitize_words16(fp_words16_from_raw(&c));
            u32* dst = out->values[count];
            dst[0] = cw.w0;
            dst[1] = cw.w1;
            dst[2] = cw.w2;
            dst[3] = cw.w3;
            count++;
            off += 16u;
        }
        if (FP_RAW_END(iw.lo)) {
            out->count = count;
            return (int)count;
        }
    }
    out->count = count;
    return -1;
}

FP_FORCEINLINE u64 fp_hash_byte(u64 hash, u8 b)
{
    return (hash ^ (u64)b) * 1099511628211ull;
}

/* Word-wide FNV-1a steps: exact same byte sequence as fp_hash_byte calls.
 * Pointer forms read each byte straight from memory (one load per step on
 * x86-64) instead of loading a word and shifting it down byte by byte. */
FP_FORCEINLINE u64 fp_hash_u32_le(u64 hash, u32 w)
{
    hash = fp_hash_byte(hash, (u8)(w & 0xFFu));
    hash = fp_hash_byte(hash, (u8)((w >> 8) & 0xFFu));
    hash = fp_hash_byte(hash, (u8)((w >> 16) & 0xFFu));
    hash = fp_hash_byte(hash, (u8)(w >> 24));
    return hash;
}

FP_FORCEINLINE u64 fp_hash_ptr8(u64 hash, const u8* p)
{
    hash = fp_hash_byte(hash, p[0]);
    hash = fp_hash_byte(hash, p[1]);
    hash = fp_hash_byte(hash, p[2]);
    hash = fp_hash_byte(hash, p[3]);
    hash = fp_hash_byte(hash, p[4]);
    hash = fp_hash_byte(hash, p[5]);
    hash = fp_hash_byte(hash, p[6]);
    hash = fp_hash_byte(hash, p[7]);
    return hash;
}

FP_FORCEINLINE u32 fp_hash32_ptr16(u32 h, const u8* p)
{
    h = (h ^ (u32)p[0])  * 16777619u;
    h = (h ^ (u32)p[1])  * 16777619u;
    h = (h ^ (u32)p[2])  * 16777619u;
    h = (h ^ (u32)p[3])  * 16777619u;
    h = (h ^ (u32)p[4])  * 16777619u;
    h = (h ^ (u32)p[5])  * 16777619u;
    h = (h ^ (u32)p[6])  * 16777619u;
    h = (h ^ (u32)p[7])  * 16777619u;
    h = (h ^ (u32)p[8])  * 16777619u;
    h = (h ^ (u32)p[9])  * 16777619u;
    h = (h ^ (u32)p[10]) * 16777619u;
    h = (h ^ (u32)p[11]) * 16777619u;
    h = (h ^ (u32)p[12]) * 16777619u;
    h = (h ^ (u32)p[13]) * 16777619u;
    h = (h ^ (u32)p[14]) * 16777619u;
    h = (h ^ (u32)p[15]) * 16777619u;
    return h;
}

FP_FORCEINLINE u64 fp_hash16_ptr(const u8* p, u64 h)
{
    h = fp_hash_ptr8(h, p);
    h = fp_hash_ptr8(h, p + 8);
    return h;
}

static u64 fp_hash_bytes(const void* data, u32 size, u64 hash)
{
    const u8* bytes = (const u8*)data;
    u32 i = 0;
    for (; i + 32u <= size; i += 32u) {
        hash = fp_hash_ptr8(hash, bytes + i + 0u);
        hash = fp_hash_ptr8(hash, bytes + i + 8u);
        hash = fp_hash_ptr8(hash, bytes + i + 16u);
        hash = fp_hash_ptr8(hash, bytes + i + 24u);
    }
    for (; i + 16u <= size; i += 16u)
        hash = fp_hash16_ptr(bytes + i, hash);
    for (; i + 8u <= size; i += 8u)
        hash = fp_hash_ptr8(hash, bytes + i);
    for (; i + 4u <= size; i += 4u)
        hash = fp_hash_u32_le(hash, fp_load_le32(bytes + i));
    for (; i < size; ++i)
        hash = fp_hash_byte(hash, bytes[i]);
    return hash;
}

/* Two decimal digits per byte pair, for branch-light small integer output. */
static const char fp_dig2[201] =
    "00010203040506070809"
    "10111213141516171819"
    "20212223242526272829"
    "30313233343536373839"
    "40414243444546474849"
    "50515253545556575859"
    "60616263646566676869"
    "70717273747576777879"
    "80818283848586878889"
    "90919293949596979899";

/* Copy a short string of at most 16 bytes without a libc memcpy call. Used
 * where the compiler can prove the length bound, so no wider loop is needed. */
FP_FORCEINLINE void fp_copy_tiny(char* d, const char* s, u32 n)
{
    if (FP_UNLIKELY(n > 16u)) n = 16u;
    if (n >= 8u) {
        FP_MEMCPY_SMALL(d, s, 8u);
        if (n != 8u) FP_MEMCPY_SMALL(d + n - 8u, s + n - 8u, 8u);
    } else if (n >= 4u) {
        FP_MEMCPY_SMALL(d, s, 4u);
        FP_MEMCPY_SMALL(d + n - 4u, s + n - 4u, 4u);
    } else if (n >= 2u) {
        FP_MEMCPY_SMALL(d, s, 2u);
        FP_MEMCPY_SMALL(d + n - 2u, s + n - 2u, 2u);
    } else if (n) {
        d[0] = s[0];
    }
}

/* Append a decimal u32 to a caller-sized cursor buffer. */
FP_FORCEINLINE char* fp_append_u32(char* d, u32 v)
{
    if (v < 10u) {
        *d++ = (char)('0' + v);
        return d;
    }
    if (v < 100u) {
        const char* s = fp_dig2 + (v << 1);
        d[0] = s[0]; d[1] = s[1];
        return d + 2;
    }
    if (v < 10000u) {
        const u32 q = v / 100u;
        const u32 r = v - q * 100u;
        const char* ls = fp_dig2 + (r << 1);
        if (q < 10u) {
            d[0] = (char)('0' + q);
            d[1] = ls[0]; d[2] = ls[1];
            return d + 3;
        }
        const char* hs = fp_dig2 + (q << 1);
        d[0] = hs[0]; d[1] = hs[1]; d[2] = ls[0]; d[3] = ls[1];
        return d + 4;
    }
    char tmp[10];
    u32 n = 0;
    do {
        tmp[n++] = (char)('0' + (v % 10u));
        v /= 10u;
    } while (v);
    do { *d++ = tmp[--n]; } while (n);
    return d;
}

/* Append n '0' characters without a libc memset call. Frac-digit runs are
 * short (precision <= 9) but the general fixed emitter can pad a few dozen
 * zeros for tiny values. */
FP_FORCEINLINE char* fp_fill_zeros(char* d, u32 n)
{
    while (n >= 8u) {
        FP_MEMCPY_SMALL(d, "00000000", 8u);
        d += 8u;
        n -= 8u;
    }
    if (n >= 4u) { FP_MEMCPY_SMALL(d, "0000", 4u); d += 4u; n -= 4u; }
    if (n >= 2u) { FP_MEMCPY_SMALL(d, "00", 2u); d += 2u; n -= 2u; }
    if (n) *d++ = '0';
    return d;
}

/* Emit value / 10^frac_digits (value < 10^precision, no trailing zeros),
 * returning NULL when %g would switch to scientific notation (exponent < -4).
 * Callers only produce values with nd <= precision <= 9 digits. */
FP_FORCEINLINE char* fp_emit_scaled_decimal(char* d, u32 value, u32 frac_digits)
{
    char digs[12];
    u32 nd = 0;
    u32 v = value;
    while (v) {
        digs[nd++] = (char)('0' + (v % 10u));
        v /= 10u;
    }
    if ((int)nd - 1 - (int)frac_digits < -4)
        return NULL;
    if (nd <= frac_digits) {
        *d++ = '0';
        *d++ = '.';
        d = fp_fill_zeros(d, frac_digits - nd);
        for (u32 i = nd; i > 0u; i--) *d++ = digs[i - 1u];
    } else {
        for (u32 i = nd; i > frac_digits; i--) *d++ = digs[i - 1u];
        *d++ = '.';
        for (u32 i = frac_digits; i > 0u; i--) *d++ = digs[i - 1u];
    }
    return d;
}

/* Copy a short runtime-length string inline (no libc memcpy call in the hot
 * operand path). The caller's 200-byte scratch buffers always have slack past
 * the logical end; the loop copies 16 bytes at a time with an overlapping
 * tail so only bytes [0,n) are written. */
FP_FORCEINLINE void fp_copy_inline(char* d, const char* s, u32 n)
{
    if (n >= 16u) {
        u32 off = 0;
        do {
            FP_MEMCPY_SMALL(d + off, s + off, 16u);
            off += 16u;
        } while (off + 16u <= n);
        if (off != n)
            FP_MEMCPY_SMALL(d + n - 16u, s + n - 16u, 16u);
    } else if (n >= 8u) {
        FP_MEMCPY_SMALL(d, s, 8u);
        FP_MEMCPY_SMALL(d + n - 8u, s + n - 8u, 8u);
    } else if (n >= 4u) {
        FP_MEMCPY_SMALL(d, s, 4u);
        FP_MEMCPY_SMALL(d + n - 4u, s + n - 4u, 4u);
    } else if (n >= 2u) {
        FP_MEMCPY_SMALL(d, s, 2u);
        FP_MEMCPY_SMALL(d + n - 2u, s + n - 2u, 2u);
    } else if (n) {
        d[0] = s[0];
    }
}

/* Fast finite float -> %g (precision 6 or 9) for values whose exact decimal
 * expansion needs at most `precision` significant digits and prints in fixed
 * notation: zero, integral values below 10^precision, and short dyadics such
 * as 0.5/0.25/0.125. Returns -1 for everything else so the caller can use the
 * exact general formatter below. Writes no NUL. */
FP_FORCEINLINE int fp_fmt_f32_g_dyadic(char* dst, float v, u32 precision)
{
    if (precision != 6u && precision != 9u)
        return -1;
    u32 bits;
    memcpy(&bits, &v, 4u);
    const u32 sign = bits >> 31;
    const u32 exp_bits = (bits >> 23) & 0xFFu;
    const u32 mant = bits & 0x7FFFFFu;
    if (exp_bits == 0xFFu)
        return -1;
    char* d = dst;
    if (exp_bits == 0u) {
        if (mant == 0u) {
            if (sign) *d++ = '-';
            *d++ = '0';
            return (int)(d - dst);
        }
        return -1; /* subnormal: exponent always scientific */
    }
    u32 sig = mant | 0x800000u;
    const int shift = (int)exp_bits - 150;
    const u64 limit = precision == 6u ? 1000000ull : 1000000000ull;
    u64 value;
    u32 frac_digits = 0u;
    if (shift >= 0) {
        if (shift > 32)
            return -1;
        value = (u64)sig << shift;
        if (value >= limit)
            return -1;
    } else {
        frac_digits = (u32)(-shift);
#if defined(__GNUC__) || defined(__clang__)
        {
            u32 tz = (u32)__builtin_ctz((unsigned)sig);
            if (tz > frac_digits) tz = frac_digits;
            sig >>= tz;
            frac_digits -= tz;
        }
#else
        while (frac_digits > 0u && (sig & 1u) == 0u) {
            sig >>= 1;
            frac_digits--;
        }
#endif
        value = sig;
        if (frac_digits > 0u) {
            for (u32 i = 0; i < frac_digits; i++) {
                value *= 5u;
                if (value >= limit)
                    return -1;
            }
        } else if (value >= limit) {
            return -1;
        }
    }
    if (sign) *d++ = '-';
    if (frac_digits == 0u) {
        char* e = fp_append_u32(d, (u32)value);
        return (int)(e - dst);
    }
    char* e = fp_emit_scaled_decimal(d, (u32)value, frac_digits);
    if (!e)
        return -1;
    return (int)(e - dst);
}

/* ---- Exact general %g formatter ---------------------------------------- */
/* `%.6g`/`%.9g` of a finite float promoted to double, with the exact
 * round-half-even digit rounding glibc performs, implemented with a small
 * portable 160-bit accumulator and integer arithmetic. This handles the
 * arbitrary game constants that need decimal rounding (0.1, 3.14, ...) that
 * the dyadic fast path above rejects. Writes no NUL. */

typedef struct { u32 w[5]; } fp_u160;   /* little-endian 5 x 32-bit limbs */

static inline u32 fp_bitlen_u64(u64 v)
{
#if defined(__GNUC__) || defined(__clang__)
    return v ? (u32)(64 - __builtin_clzll(v)) : 0u;
#else
    u32 n = 0;
    while (v) { n++; v >>= 1; }
    return n;
#endif
}

static const u64 fp_pow10_u64[10] = {
    1ull, 10ull, 100ull, 1000ull, 10000ull,
    100000ull, 1000000ull, 10000000ull, 100000000ull, 1000000000ull
};

static const u64 fp_pow5_u64[18] = {
    1ull, 5ull, 25ull, 125ull, 625ull, 3125ull, 15625ull, 78125ull,
    390625ull, 1953125ull, 9765625ull, 48828125ull, 244140625ull,
    1220703125ull, 6103515625ull, 30517578125ull, 152587890625ull,
    762939453125ull
};

/* floor(log10(value)) estimate from floor(log2(value)); accurate to within
 * one and only used to seed the exact digit loop, which corrects it. */
FP_FORCEINLINE int fp_log10_floor_approx(int p2)
{
    const double d = (double)p2 * 0.30102999566398119521;
    int e = (int)d;
    if (d < (double)e) e--;
    return e;
}

FP_FORCEINLINE void fp_u160_set(fp_u160* x, u64 v)
{
    x->w[0] = (u32)v;
    x->w[1] = (u32)(v >> 32);
    x->w[2] = x->w[3] = x->w[4] = 0u;
}

FP_FORCEINLINE void fp_u160_mul5(fp_u160* x)
{
    u64 carry = 0;
    for (u32 i = 0; i < 5u; i++) {
        const u64 cur = (u64)x->w[i] * 5u + carry;
        x->w[i] = (u32)cur;
        carry = cur >> 32;
    }
}

FP_FORCEINLINE u64 fp_u160_get_bits64(const fp_u160* x, u32 pos)
{
    const u32 idx = pos >> 5;
    const u32 off = pos & 31u;
    if (idx >= 5u) return 0u;
    u64 v = (u64)x->w[idx] >> off;
    if (off && idx + 1u < 5u)
        v |= (u64)x->w[idx + 1u] << (32u - off);
    else if (!off && idx + 1u < 5u)
        v |= (u64)x->w[idx + 1u] << 32;
    if (off && idx + 2u < 5u)
        v |= (u64)x->w[idx + 2u] << (64u - off);
    return v;
}

FP_FORCEINLINE u32 fp_u160_bit(const fp_u160* x, u32 pos)
{
    const u32 idx = pos >> 5;
    if (idx >= 5u) return 0u;
    return (x->w[idx] >> (pos & 31u)) & 1u;
}

FP_FORCEINLINE u32 fp_u160_any_below(const fp_u160* x, u32 nbits)
{
    const u32 full = nbits >> 5;
    const u32 rem = nbits & 31u;
    for (u32 i = 0; i < full && i < 5u; i++)
        if (x->w[i]) return 1u;
    if (rem && full < 5u && (x->w[full] & ((1u << rem) - 1u)))
        return 1u;
    return 0u;
}

/* Wide fallback for fp_round_scaled_u64 when m * 5^k no longer fits in 64
 * bits (only tiny subnormal magnitudes reach this; ordinary shader constants
 * stay on the u64 path). */
FP_COLD_NOINLINE static int fp_round_scaled_u64_wide(u64 m, int e, int k,
                                                     u64* out)
{
    fp_u160 n;
    fp_u160_set(&n, m);
    for (u32 i = 0; i < (u32)k; i++)
        fp_u160_mul5(&n);
    const int shift = e + k;
    if (shift >= 0) {
        if (shift > 30) return -1;
        if (n.w[2] | n.w[3] | n.w[4]) return -1;
        *out = (n.w[0] | ((u64)n.w[1] << 32)) << (u32)shift;
        return 0;
    }
    const u32 s = (u32)(-shift);
    if (s == 0u || s > 159u) return -1;
    u64 q = fp_u160_get_bits64(&n, s);
    const u32 guard = fp_u160_bit(&n, s - 1u);
    const u32 sticky = fp_u160_any_below(&n, s - 1u);
    if (guard && (sticky || (q & 1u)))
        q++;
    *out = q;
    return 0;
}

/* round_half_even(m * 2^e * 10^k) as a u64. Returns -1 if unsupported. */
static int fp_round_scaled_u64(u64 m, int e, int k, u64* out)
{
    if (k >= 0) {
        const int shift = e + k;
        if (shift >= 0) {
            /* The old 160-bit path rejects scale results above 64 bits. */
            if (shift > 30) return -1;
            u64 v = m;
            for (u32 i = 0; i < (u32)k; i++) {
                if (v > 0x3333333333333333ull) return -1;
                v *= 5u;
            }
            *out = v << (u32)shift;
            return 0;
        }
        const u32 s = (u32)(-shift);
        if (s == 0u || s > 159u) return -1;
        /* Fast u64 multiply for 24-bit float mantissas: typical constants
         * need k <= 12 and stay far below 64 bits. 5^17 * 0xFFFFFF still
         * fits in u64, so the common range needs no overflow loop. */
        int have64 = 0;
        u64 v = 0;
        if (m <= 0xFFFFFFull) {
            if ((u32)k <= 17u) {
                v = m * fp_pow5_u64[k];
                have64 = 1;
            } else {
                u64 t = m;
                int overflow = 0;
                for (u32 i = 0; i < (u32)k; i++) {
                    if (t > 0x3333333333333333ull) { overflow = 1; break; }
                    t *= 5u;
                }
                if (!overflow) { v = t; have64 = 1; }
            }
        }
#if defined(__SIZEOF_INT128__)
        if (!have64) {
            /* 53-bit double mantissas (reciprocal scales) and tiny floats
             * fit a 128-bit intermediate; convert to the same 160-bit limbs
             * the wide path produces so rounding is bit-identical. */
            __uint128_t w = m;
            const __uint128_t lim = (~(__uint128_t)0) / 5u;
            int overflow = 0;
            for (u32 i = 0; i < (u32)k; i++) {
                if (w > lim) { overflow = 1; break; }
                w *= 5u;
            }
            if (FP_LIKELY(!overflow)) {
                fp_u160 n;
                n.w[0] = (u32)w;
                n.w[1] = (u32)(w >> 32);
                n.w[2] = (u32)(w >> 64);
                n.w[3] = (u32)(w >> 96);
                n.w[4] = 0u;
                u64 q = fp_u160_get_bits64(&n, s);
                const u32 guard = fp_u160_bit(&n, s - 1u);
                const u32 sticky = fp_u160_any_below(&n, s - 1u);
                if (guard && (sticky || (q & 1u)))
                    q++;
                *out = q;
                return 0;
            }
        }
#endif
        if (!have64)
            return fp_round_scaled_u64_wide(m, e, k, out);
        u64 q = 0;
        u32 guard = 0;
        u32 sticky = 0;
        if (s < 64u) {
            q = v >> s;
            guard = (u32)((v >> (s - 1u)) & 1u);
            if (s > 1u)
                sticky = (v & ((1ull << (s - 1u)) - 1ull)) != 0u;
        } else if (s == 64u) {
            guard = (u32)((v >> 63) & 1u);
            sticky = (v & ((1ull << 63) - 1ull)) != 0u;
        } else {
            sticky = v != 0u;
        }
        if (guard && (sticky || (q & 1u)))
            q++;
        *out = q;
        return 0;
    }
    /* k < 0: scaled = m * 2^(e+k) / 5^(-k) */
#if defined(__SIZEOF_INT128__)
    const u32 kk = (u32)(-k);
    __uint128_t five = 1;
    for (u32 i = 0; i < kk; i++) {
        five *= 5u;
        if (five > ((__uint128_t)1u << 120))
            return -1;
    }
    __uint128_t num = (__uint128_t)m;
    __uint128_t den = five;
    const int ee = e - (int)kk;
    if (ee > 0) {
        if (ee > 100) return -1;
        num <<= (u32)ee;
    } else if (ee < 0) {
        if (-ee > 100) return -1;
        den <<= (u32)(-ee);
    }
    if (den == 0) return -1;
    u64 q = (u64)(num / den);
    const __uint128_t rem = num - (__uint128_t)q * den;
    const __uint128_t twice = rem << 1;
    if (twice > den || (twice == den && (q & 1u)))
        q++;
    *out = q;
    return 0;
#else
    (void)m; (void)e; (void)out;
    return -1;
#endif
}

static int fp_emit_g_from_q(char* dst, u64 q, u32 p, int E, int neg)
{
    if (p == 0u || p > 9u)
        return -1;
    char* d = dst;
    if (neg) *d++ = '-';
    char dig[32];
    u64 t = q;
    for (u32 i = p; i-- > 0u; ) {
        dig[i] = (char)('0' + (u32)(t % 10u));
        t /= 10u;
    }
    if (E < -4 || E >= (int)p) {
        u32 end = p;
        while (end > 1u && dig[end - 1u] == '0') end--;
        *d++ = dig[0];
        if (end > 1u) {
            *d++ = '.';
            const u32 k = end - 1u;
            fp_copy_tiny(d, dig + 1u, k);
            d += k;
        }
        *d++ = 'e';
        int ex = E;
        if (ex < 0) { *d++ = '-'; ex = -ex; }
        else        { *d++ = '+'; }
        if (ex >= 100) {
            *d++ = (char)('0' + ex / 100);
            ex %= 100;
        }
        *d++ = (char)('0' + ex / 10);
        *d++ = (char)('0' + ex % 10);
    } else if (E >= 0) {
        const u32 int_digits = (u32)E + 1u;
        fp_copy_tiny(d, dig, int_digits);
        d += int_digits;
        u32 end = p;
        while (end > int_digits && dig[end - 1u] == '0') end--;
        if (end > int_digits) {
            *d++ = '.';
            const u32 k = end - int_digits;
            fp_copy_tiny(d, dig + int_digits, k);
            d += k;
        }
    } else {
        *d++ = '0'; *d++ = '.';
        d = fp_fill_zeros(d, (u32)(-E - 1));
        u32 end = p;
        while (end > 0u && dig[end - 1u] == '0') end--;
        fp_copy_tiny(d, dig, end);
        d += end;
    }
    return (int)(d - dst);
}

static int fp_fmt_f32_g_general(char* dst, float v, u32 precision)
{
    if (precision != 6u && precision != 9u)
        return -1;
    u32 bits;
    memcpy(&bits, &v, 4u);
    const int neg = (int)(bits >> 31);
    const u32 exp_bits = (bits >> 23) & 0xFFu;
    const u32 mant = bits & 0x7FFFFFu;
    if (exp_bits == 0xFFu)
        return -1;
    u64 m;
    int e;
    if (exp_bits == 0u) {
        if (mant == 0u) {
            char* d = dst;
            if (neg) *d++ = '-';
            *d++ = '0';
            return (int)(d - dst);
        }
        m = mant;
        e = -149;
    } else {
        m = (u64)(mant | 0x800000u);
        e = (int)exp_bits - 150;
    }
    const u32 p = precision;
    const int p2 = e + (int)fp_bitlen_u64(m) - 1;
    int E = fp_log10_floor_approx(p2);
    u64 q = 0;
    int ok = 0;
    for (int iter = 0; iter < 4; iter++) {
        const int k = (int)p - 1 - E;
        u64 qq;
        if (fp_round_scaled_u64(m, e, k, &qq) != 0)
            return -1;
        if (qq >= fp_pow10_u64[p]) { E++; continue; }
        if (qq < fp_pow10_u64[p - 1u]) { E--; continue; }
        q = qq;
        ok = 1;
        break;
    }
    if (!ok)
        return -1;
    return fp_emit_g_from_q(dst, q, p, E, neg);
}

FP_FORCEINLINE int fp_fmt_f32_g_fast(char* dst, float v, u32 precision)
{
    const int n = fp_fmt_f32_g_dyadic(dst, v, precision);
    if (FP_LIKELY(n >= 0))
        return n;
    return fp_fmt_f32_g_general(dst, v, precision);
}

FP_COLD_NOINLINE static int fp_fmt_float_g_slow(char* dst, size_t cap,
                                                float v, u32 precision)
{
    if (precision == 6u)
        return snprintf(dst, cap, "%g", (double)v);
    if (precision == 9u)
        return snprintf(dst, cap, "%.9g", (double)v);
    return snprintf(dst, cap, "%.*g", (int)precision, (double)v);
}

/* snprintf-compatible scalar %g formatter (NUL-terminates when cap > 0). */
static inline int fp_fmt_float_g(char* dst, size_t cap, float v, u32 precision)
{
    const int n = fp_fmt_f32_g_fast(dst, v, precision);
    if (n >= 0 && (size_t)n < cap) {
        dst[n] = '\0';
        return n;
    }
    return fp_fmt_float_g_slow(dst, cap, v, precision);
}

FP_COLD_NOINLINE static int fp_format_float4_slow(char* dst, size_t cap,
                                                  const float* k)
{
    return snprintf(dst, cap, "float4(%g,%g,%g,%g)",
                    (double)k[0], (double)k[1], (double)k[2], (double)k[3]);
}

/* snprintf-compatible "float4(%g,%g,%g,%g)" builder. Outlined: only
 * instructions with inline constants reach it, and one shared copy keeps the
 * 42 KB decode loop's instruction footprint smaller. */
FP_NOINLINE static int fp_format_float4_literal(char* dst, size_t cap,
                                                const float* k)
{
    /* The longest unchanged %.6g of a sanitized finite float is 12 chars
     * ("-1.23457e+38"); four of them plus the wrapper and three commas is
     * 58 bytes, so a 64-byte buffer covers the fast path with NUL slack. */
    if (cap < 64u)
        return fp_format_float4_slow(dst, cap, k);
    char* d = dst;
    memcpy(d, "float4(", 7u);
    d += 7u;
    for (u32 i = 0; i < 4u; i++) {
        if (i) *d++ = ',';
        const int n = fp_fmt_f32_g_fast(d, k[i], 6u);
        if (FP_UNLIKELY(n < 0))
            return fp_format_float4_slow(dst, cap, k);
        d += (size_t)n;
    }
    *d++ = ')';
    *d = '\0';
    return (int)(d - dst);
}

/* Small cache of inline constants filled during the structural hash scan.
 * Programs with more constants than fit here fall back to a rescan in
 * rsx_fp_literal_source_hash, so the public entry never puts the full 32 KiB
 * rsx_fp_constant_block on the stack. */
enum { FP_HASH_CONST_CACHE = 32 };
typedef struct {
    u32 values[FP_HASH_CONST_CACHE][4];
    u32 count;
    int overflow;
} fp_hash_const_cache;

/* One pass over the program computes the structural hash and optionally fills
 * the small constant cache. */
static u64 fp_structural_hash_scan(const u8* ucode, u32 max_bytes, u64 seed,
                                   fp_hash_const_cache* cache)
{
    if (!ucode)
        return 0;
    static const u32 structural_tag = 0x31535046u; /* "FPS1" */
    u64 hash = fp_hash_bytes(&structural_tag, sizeof(structural_tag), seed);
    u32 off = 0;
    u32 instruction_count = 0;
    u32 constant_count = 0;
    while (off + 32u <= max_bytes) {
        const fp_raw16 a = fp_read_raw16(ucode + off);
        hash = fp_hash16_ptr(ucode + off, hash);
        instruction_count++;
        if (FP_RAW_HAS_CONST(a)) {
            if (constant_count >= RSX_FP_MAX_INLINE_CONSTANTS)
                return 0;
            if (cache) {
                if (cache->count < FP_HASH_CONST_CACHE) {
                    const fp_raw16 p = fp_read_raw16(ucode + off + 16);
                    const fp_words16 cw = fp_words16_from_raw(&p);
                    u32* dst = cache->values[cache->count++];
                    dst[0] = cw.w0; dst[1] = cw.w1;
                    dst[2] = cw.w2; dst[3] = cw.w3;
                } else {
                    cache->overflow = 1;
                }
            }
            constant_count++;
            off += 32u;
            if (FP_RAW_END(a.lo)) goto fp_struct_done;
            continue;
        }
        if (FP_RAW_END(a.lo)) goto fp_struct_done;
        off += 16u;
        const fp_raw16 b = fp_read_raw16(ucode + off);
        hash = fp_hash16_ptr(ucode + off, hash);
        instruction_count++;
        off += 16u;
        if (FP_RAW_HAS_CONST(b)) {
            if (off + 16u > max_bytes ||
                constant_count >= RSX_FP_MAX_INLINE_CONSTANTS)
                return 0;
            if (cache) {
                if (cache->count < FP_HASH_CONST_CACHE) {
                    const fp_raw16 p = fp_read_raw16(ucode + off);
                    const fp_words16 cw = fp_words16_from_raw(&p);
                    u32* dst = cache->values[cache->count++];
                    dst[0] = cw.w0; dst[1] = cw.w1;
                    dst[2] = cw.w2; dst[3] = cw.w3;
                } else {
                    cache->overflow = 1;
                }
            }
            constant_count++;
            off += 16u;
        }
        if (FP_RAW_END(b.lo)) goto fp_struct_done;
    }
    while (off + 16u <= max_bytes) {
        const fp_raw16 iw = fp_read_raw16(ucode + off);
        hash = fp_hash16_ptr(ucode + off, hash);
        instruction_count++;
        off += 16u;
        if (FP_RAW_HAS_CONST(iw)) {
            if (off + 16u > max_bytes ||
                constant_count >= RSX_FP_MAX_INLINE_CONSTANTS)
                return 0;
            if (cache) {
                if (cache->count < FP_HASH_CONST_CACHE) {
                    const fp_raw16 p = fp_read_raw16(ucode + off);
                    const fp_words16 cw = fp_words16_from_raw(&p);
                    u32* dst = cache->values[cache->count++];
                    dst[0] = cw.w0; dst[1] = cw.w1;
                    dst[2] = cw.w2; dst[3] = cw.w3;
                } else {
                    cache->overflow = 1;
                }
            }
            constant_count++;
            off += 16u;
        }
        if (FP_RAW_END(iw.lo)) goto fp_struct_done;
    }
    return 0;
fp_struct_done:
    hash = fp_hash_bytes(&instruction_count, sizeof(instruction_count), hash);
    hash = fp_hash_bytes(&constant_count, sizeof(constant_count), hash);
    return hash;
}

u64 rsx_fp_structural_hash(const u8* ucode, u32 max_bytes, u64 seed)
{
    return fp_structural_hash_scan(ucode, max_bytes, seed, NULL);
}

/* Format and hash one inline constant literal (sanitizing it in place first,
 * in program order, so g_rsx_fp_nonfinite_constants counts exactly as the
 * decompiler does). */
static int fp_hash_literal_cw(fp_words16 cw, u64* hash)
{
    cw = fp_sanitize_words16(cw);
    float value[4];
    memcpy(&value[0], &cw.w0, 4);
    memcpy(&value[1], &cw.w1, 4);
    memcpy(&value[2], &cw.w2, 4);
    memcpy(&value[3], &cw.w3, 4);
    char literal[64];
    const int length = fp_format_float4_literal(
        literal, sizeof(literal), value);
    if (length < 0 || (u32)length >= sizeof(literal))
        return -1;
    *hash = fp_hash_bytes(literal, (u32)length, *hash);
    return 0;
}

static int fp_hash_literal_const(const fp_raw16* raw, u64* hash)
{
    return fp_hash_literal_cw(fp_words16_from_raw(raw), hash);
}

/* Fallback pass over a structurally valid program when the inline-constant
 * cache overflowed: format and hash each constant literal in order. */
static int fp_hash_inline_literals(const u8* ucode, u32 max_bytes, u64 seed,
                                   u64* out_hash)
{
    u64 hash = seed;
    u32 off = 0;
    u32 constant_count = 0;
    while (off + 32u <= max_bytes) {
        const fp_raw16 a = fp_read_raw16(ucode + off);
        const fp_raw16 b = fp_read_raw16(ucode + off + 16);
        off += 16u;
        if (FP_RAW_HAS_CONST(a)) {
            if (constant_count >= RSX_FP_MAX_INLINE_CONSTANTS ||
                fp_hash_literal_const(&b, &hash) != 0)
                return -1;
            constant_count++;
            off += 16u;
            if (FP_RAW_END(a.lo)) { *out_hash = hash; return 0; }
            continue;
        }
        if (FP_RAW_END(a.lo)) { *out_hash = hash; return 0; }
        off += 16u;
        if (FP_RAW_HAS_CONST(b)) {
            if (off + 16u > max_bytes ||
                constant_count >= RSX_FP_MAX_INLINE_CONSTANTS)
                return -1;
            const fp_raw16 c = fp_read_raw16(ucode + off);
            if (fp_hash_literal_const(&c, &hash) != 0)
                return -1;
            constant_count++;
            off += 16u;
        }
        if (FP_RAW_END(b.lo)) { *out_hash = hash; return 0; }
    }
    while (off + 16u <= max_bytes) {
        const fp_raw16 iw = fp_read_raw16(ucode + off);
        off += 16u;
        if (FP_RAW_HAS_CONST(iw)) {
            if (off + 16u > max_bytes ||
                constant_count >= RSX_FP_MAX_INLINE_CONSTANTS)
                return -1;
            const fp_raw16 c = fp_read_raw16(ucode + off);
            if (fp_hash_literal_const(&c, &hash) != 0)
                return -1;
            constant_count++;
            off += 16u;
        }
        if (FP_RAW_END(iw.lo)) { *out_hash = hash; return 0; }
    }
    return -1;
}

u64 rsx_fp_literal_source_hash(
    const u8* ucode, u32 max_bytes, u64 seed)
{
    fp_hash_const_cache cache;
    cache.count = 0;
    cache.overflow = 0;
    const u64 structural =
        fp_structural_hash_scan(ucode, max_bytes, seed, &cache);
    if (!structural)
        return 0;
    u64 hash = structural;
    if (!cache.overflow) {
        for (u32 i = 0; i < cache.count; ++i) {
            fp_words16 cw;
            cw.w0 = cache.values[i][0];
            cw.w1 = cache.values[i][1];
            cw.w2 = cache.values[i][2];
            cw.w3 = cache.values[i][3];
            if (fp_hash_literal_cw(cw, &hash) != 0)
                return 0;
        }
        return hash;
    }
    if (fp_hash_inline_literals(ucode, max_bytes, structural, &hash) != 0)
        return 0;
    return hash;
}

int rsx_fp_constant_ring_plan(
    u32 used, u32 capacity, u32 data_bytes,
    u32* out_offset, u32* out_allocation_bytes)
{
    if (!out_offset || !out_allocation_bytes || data_bytes == 0)
        return -1;
    if (data_bytes > 0xFFFFFF00u)
        return -1;
    const u32 allocation = (data_bytes + 255u) & ~255u;
    if (allocation > capacity)
        return -1;
    if (used > capacity || allocation > capacity - used)
        return 0;
    *out_offset = used;
    *out_allocation_bytes = allocation;
    return 1;
}

int rsx_vertex_constant_ring_plan(
    u32 used, u32 capacity, u32 block_bytes, u32* out_offset)
{
    if (!out_offset || block_bytes == 0 || (block_bytes & 255u) != 0 ||
        block_bytes > capacity)
        return -1;
    if (used > capacity || block_bytes > capacity - used)
        return 0;
    *out_offset = used;
    return 1;
}

/* Bounded string appender. Callers terminate once at the end via
 * out_terminate(); per-append NUL stores in the instruction loop were pure
 * overhead. */
typedef struct { char* p; u32 cap; u32 len; int ok; } Out;

/* Short copies inline to fixed-width moves; only long fragments call memcpy. */
FP_FORCEINLINE void fp_copy_small(char* d, const char* s, u32 n)
{
    if (n >= 16u) {
        memcpy(d, s, 16); d += 16; s += 16; n -= 16u;
        if (n >= 16u) {
            memcpy(d, s, 16); d += 16; s += 16; n -= 16u;
            if (n >= 16u) {
                memcpy(d, s, 16); d += 16; s += 16; n -= 16u;
            }
        }
    }
    if (n >= 8u) { memcpy(d, s, 8); d += 8; s += 8; n -= 8u; }
    if (n >= 4u) { memcpy(d, s, 4); d += 4; s += 4; n -= 4u; }
    if (n >= 2u) { memcpy(d, s, 2); d += 2; s += 2; n -= 2u; }
    if (n) d[0] = s[0];
}

/* Once an append overflows, len is latched to cap so every later append fails
 * its existing bounds check without a separate ok-guard branch on hot paths. */
FP_COLD_NOINLINE static void out_bytes_long(Out* o, const char* s, u32 n)
{
    const u32 len = o->len;
    memcpy(o->p + len, s, n);
    o->len = len + n;
}

FP_FORCEINLINE void out_bytes(Out* o, const char* s, u32 n)
{
    const u32 len = o->len;
    if (FP_UNLIKELY(len + n + 1u > o->cap)) { o->ok = 0; o->len = o->cap; return; }
    if (FP_UNLIKELY(n > 63u)) { out_bytes_long(o, s, n); return; }
    fp_copy_small(o->p + len, s, n);
    o->len = len + n;
}

/* Append one formatted source/operand expression from a fixed 96-byte
 * scratch buffer. Head/tail overlapping copies handle short lengths with one
 * or two unaligned moves and never read or write past the logical length, so
 * partial output on buffer overflow stays byte-identical as well. Outlined so
 * every opcode emission site shares one compact copy instead of duplicating
 * the copy ladder across the hot decode loop. */
FP_NOINLINE static void out_expr(Out* o, const char* s, u32 n)
{
    const u32 len = o->len;
    if (FP_UNLIKELY(len + n + 1u > o->cap)) {
        o->ok = 0; o->len = o->cap; return;
    }
    char* d = o->p + len;
    if (n >= 16u) {
        u32 off = 0;
        do {
            memcpy(d + off, s + off, 16u);
            off += 16u;
        } while (off + 16u <= n);
        if (off != n)
            memcpy(d + n - 16u, s + n - 16u, 16u);
    } else if (n >= 8u) {
        memcpy(d, s, 8u);
        memcpy(d + n - 8u, s + n - 8u, 8u);
    } else if (n >= 4u) {
        memcpy(d, s, 4u);
        memcpy(d + n - 4u, s + n - 4u, 4u);
    } else if (n >= 2u) {
        memcpy(d, s, 2u);
        memcpy(d + n - 2u, s + n - 2u, 2u);
    } else if (n) {
        d[0] = s[0];
    }
    o->len = len + n;
}

#define out_lit(o, lit) out_bytes((o), "" lit "", (u32)(sizeof("" lit "") - 1u))

FP_FORCEINLINE void out_ch(Out* o, char ch)
{
    const u32 len = o->len;
    if (FP_UNLIKELY(len + 2u > o->cap)) { o->ok = 0; o->len = o->cap; return; }
    o->p[len] = ch;
    o->len = len + 1u;
}

static inline void out_terminate(Out* o)
{
    if (o->cap && o->len < o->cap) o->p[o->len] = '\0';
}

FP_COLD_NOINLINE static int fp_decompile_error(Out* o, int terminate)
{
    if (terminate && o) out_terminate(o);
    return -1;
}

FP_COLD_NOINLINE static void fp_diag_loop(const char* kind, u32 init,
                                          u32 end_n, u32 inc, int depth)
{
    static int n = 0;
    if (n < 16) {
        fprintf(stderr, "[FP] %s loop init=%u end=%u inc=%u depth=%d\n",
                kind, init, end_n, inc, depth);
        n++;
    }
}

static int s_fp_kdbg = -1;
static int s_fp_face_mode = -1;
static int s_fp_nrm_zero = -1;
static int s_fp_lerp_select = -1;

FP_COLD_NOINLINE static int fp_env_kdbg(void)
{
    const char* e = getenv("FP_KDBG");
    return e ? atoi(e) : 0;
}

FP_COLD_NOINLINE static int fp_env_one_unless_zero(const char* name)
{
    const char* e = getenv(name);
    return (e && *e == '0') ? 0 : 1;
}

FP_COLD_NOINLINE static int fp_env_face_mode(void)
{
    const char* e = getenv("FP_FACE");
    const char* f = getenv("FP_FACE_FLIP");
    return (e && *e == '0') ? 0 : ((f && *f == '1') ? 2 : 1);
}

FP_COLD_NOINLINE static void fp_diag_extract_consts(int n, const float* out)
{
    static int m = 0;
    if (m < 3) {
        m++;
        fprintf(stderr, "[FPK] %d consts%c", n, 10);
        for (int q = 0; q < n; q++)
            fprintf(stderr, "   k[%2d] = (%g %g %g %g)%c", q, out[q * 4 + 0],
                    out[q * 4 + 1], out[q * 4 + 2], out[q * 4 + 3], 10);
    }
}

FP_COLD_NOINLINE static void out_u32_long(Out* o, u32 v)
{
    char tmp[10];
    u32 n = 0;
    while (v) {
        tmp[n++] = (char)('0' + (v % 10u));
        v /= 10u;
    }
    const u32 len = o->len;
    if (FP_UNLIKELY(len + n + 1u > o->cap)) { o->ok = 0; o->len = o->cap; return; }
    char* d = o->p + len;
    do { *d++ = tmp[--n]; } while (n);
    o->len = (u32)(d - o->p);
}

FP_FORCEINLINE void out_u32(Out* o, u32 v)
{
    if (v < 10u) {
        const u32 len = o->len;
        if (FP_UNLIKELY(len + 2u > o->cap)) { o->ok = 0; o->len = o->cap; return; }
        o->p[len] = (char)('0' + v);
        o->len = len + 1u;
        return;
    }
    if (v < 100u) {
        const u32 len = o->len;
        if (FP_UNLIKELY(len + 3u > o->cap)) { o->ok = 0; o->len = o->cap; return; }
        const char* s = fp_dig2 + (v << 1);
        char* d = o->p + len;
        d[0] = s[0]; d[1] = s[1];
        o->len = len + 2u;
        return;
    }
    if (v < 10000u) {
        const u32 q = v / 100u;
        const u32 r = v - q * 100u;
        const char* ls = fp_dig2 + (r << 1);
        if (q < 10u) {
            const u32 len = o->len;
            if (FP_UNLIKELY(len + 4u > o->cap)) { o->ok = 0; o->len = o->cap; return; }
            char* d = o->p + len;
            d[0] = (char)('0' + q);
            d[1] = ls[0]; d[2] = ls[1];
            o->len = len + 3u;
            return;
        }
        const u32 len = o->len;
        if (FP_UNLIKELY(len + 5u > o->cap)) { o->ok = 0; o->len = o->cap; return; }
        const char* hs = fp_dig2 + (q << 1);
        char* d = o->p + len;
        d[0] = hs[0]; d[1] = hs[1]; d[2] = ls[0]; d[3] = ls[1];
        o->len = len + 4u;
        return;
    }
    out_u32_long(o, v);
}

FP_FORCEINLINE void out_i32(Out* o, int v)
{
    if (v < 0) { out_ch(o, '-'); out_u32(o, (u32)(-(long long)v)); }
    else       { out_u32(o, (u32)v); }
}

/* Write a packed 1..4 byte register mask with one fixed 4-byte move. Every
 * hot-path mask has at least four logical bytes after it (the " = _v." or
 * "; }\n" tail), so the padding bytes are overwritten immediately and the
 * logical length stays identical. */
FP_FORCEINLINE void fp_copy_mask(char* d, const char* s)
{
    memcpy(d, s, 4u);
}

/* Emit " reg[idx].mask = _v.mask; }\n" for the common unconditional store.
 * The common path formats the whole store through one capacity check; a
 * near-full buffer falls back to the piecewise appends to keep exact overflow
 * behaviour. */
FP_COLD_NOINLINE static void fp_store_uncond_slow(Out* o, char reg_c,
                                                  u32 idx, const char* mstr,
                                                  u32 mlen)
{
    out_ch(o, ' ');
    out_ch(o, reg_c);
    out_ch(o, '[');
    out_u32(o, idx);
    out_lit(o, "].");
    out_bytes(o, mstr, mlen);
    out_lit(o, " = _v.");
    out_bytes(o, mstr, mlen);
    out_lit(o, "; }\n");
}

FP_FORCEINLINE void fp_store_uncond(Out* o, char reg_c, u32 idx,
                                    const char* mstr, u32 mlen)
{
    const u32 idx_len = idx < 10u ? 1u : 2u;
    const u32 total = 3u + idx_len + 2u + mlen + 6u + mlen + 4u;
    const u32 len = o->len;
    if (FP_UNLIKELY(len + total + 1u > o->cap)) {
        fp_store_uncond_slow(o, reg_c, idx, mstr, mlen);
        return;
    }
    char* d = o->p + len;
    *d++ = ' ';
    *d++ = reg_c;
    *d++ = '[';
    if (idx_len == 1u) *d++ = (char)('0' + idx);
    else {
        const char* ds = fp_dig2 + (idx << 1);
        d[0] = ds[0]; d[1] = ds[1]; d += 2;
    }
    d[0] = ']'; d[1] = '.'; d += 2;
    fp_copy_mask(d, mstr); d += mlen;
    memcpy(d, " = _v.", 6u); d += 6;
    fp_copy_mask(d, mstr); d += mlen;
    d[0] = ';'; d[1] = ' '; d[2] = '}'; d[3] = '\n';
    o->len = len + total;
}

static const char* const fp_scale_txt[8] = { "", " * 2.0", " * 4.0",
                                              " * 8.0", "", " / 2.0",
                                              " / 4.0", " / 8.0" };
static const u8 fp_scale_len[8] = { 0, 6, 6, 6, 0, 6, 6, 6 };

FP_COLD_NOINLINE static void fp_finish_uncond_slow(Out* o, u32 res_scale,
                                                   int sat, char reg_c,
                                                   u32 dst_idx, const char* mstr,
                                                   u32 mlen)
{
    out_ch(o, ')');
    if (fp_scale_len[res_scale])
        out_bytes(o, fp_scale_txt[res_scale], fp_scale_len[res_scale]);
    out_ch(o, ';');
    if (sat) out_lit(o, " _v = saturate(_v);");
    fp_store_uncond(o, reg_c, dst_idx, mstr, mlen);
}

/* Finish the common unconditional instruction: ')', optional result scale,
 * ';', optional saturate and the destination store, all through one capacity
 * check. Near-full buffers use the piecewise cold path above. */
FP_FORCEINLINE void fp_finish_uncond(Out* o, u32 res_scale, int sat,
                                     char reg_c, u32 dst_idx,
                                     const char* mstr, u32 mlen)
{
    static const char sat_txt[] = " _v = saturate(_v);";
    const u32 slen = fp_scale_len[res_scale];
    const u32 satlen = sat ? (u32)(sizeof(sat_txt) - 1u) : 0u;
    const u32 idx_len = dst_idx < 10u ? 1u : 2u;
    const u32 total = 1u + slen + 1u + satlen + 3u + idx_len + 2u + mlen +
                      6u + mlen + 4u;
    const u32 len = o->len;
    if (FP_UNLIKELY(len + total + 1u > o->cap)) {
        fp_finish_uncond_slow(o, res_scale, sat, reg_c, dst_idx, mstr, mlen);
        return;
    }
    char* d = o->p + len;
    *d++ = ')';
    if (slen) { memcpy(d, fp_scale_txt[res_scale], 6u); d += 6u; }
    *d++ = ';';
    if (sat) { memcpy(d, sat_txt, sizeof(sat_txt) - 1u); d += sizeof(sat_txt) - 1u; }
    *d++ = ' ';
    *d++ = reg_c;
    *d++ = '[';
    if (idx_len == 1u) *d++ = (char)('0' + dst_idx);
    else {
        const char* ds = fp_dig2 + (dst_idx << 1);
        d[0] = ds[0]; d[1] = ds[1]; d += 2;
    }
    d[0] = ']'; d[1] = '.'; d += 2;
    fp_copy_mask(d, mstr); d += mlen;
    memcpy(d, " = _v.", 6u); d += 6;
    fp_copy_mask(d, mstr); d += mlen;
    d[0] = ';'; d[1] = ' '; d[2] = '}'; d[3] = '\n';
    o->len = len + total;
}

/* Decoded view of one source word. */
typedef struct {
    u32 type;       /* FP_REG_TYPE_* */
    u32 index;
    u8 half;
    u8 negate;
    u8 abs;
    u8 swz_idx;     /* index into fp_swz_tab */
} Src;

/* Four-character swizzle strings indexed by SRC swizzle bits 9..16. */
static const char fp_swz_tab[256][5] = {
    "xxxx", "yxxx", "zxxx", "wxxx", "xyxx", "yyxx", "zyxx", "wyxx",
    "xzxx", "yzxx", "zzxx", "wzxx", "xwxx", "ywxx", "zwxx", "wwxx",
    "xxyx", "yxyx", "zxyx", "wxyx", "xyyx", "yyyx", "zyyx", "wyyx",
    "xzyx", "yzyx", "zzyx", "wzyx", "xwyx", "ywyx", "zwyx", "wwyx",
    "xxzx", "yxzx", "zxzx", "wxzx", "xyzx", "yyzx", "zyzx", "wyzx",
    "xzzx", "yzzx", "zzzx", "wzzx", "xwzx", "ywzx", "zwzx", "wwzx",
    "xxwx", "yxwx", "zxwx", "wxwx", "xywx", "yywx", "zywx", "wywx",
    "xzwx", "yzwx", "zzwx", "wzwx", "xwwx", "ywwx", "zwwx", "wwwx",
    "xxxy", "yxxy", "zxxy", "wxxy", "xyxy", "yyxy", "zyxy", "wyxy",
    "xzxy", "yzxy", "zzxy", "wzxy", "xwxy", "ywxy", "zwxy", "wwxy",
    "xxyy", "yxyy", "zxyy", "wxyy", "xyyy", "yyyy", "zyyy", "wyyy",
    "xzyy", "yzyy", "zzyy", "wzyy", "xwyy", "ywyy", "zwyy", "wwyy",
    "xxzy", "yxzy", "zxzy", "wxzy", "xyzy", "yyzy", "zyzy", "wyzy",
    "xzzy", "yzzy", "zzzy", "wzzy", "xwzy", "ywzy", "zwzy", "wwzy",
    "xxwy", "yxwy", "zxwy", "wxwy", "xywy", "yywy", "zywy", "wywy",
    "xzwy", "yzwy", "zzwy", "wzwy", "xwwy", "ywwy", "zwwy", "wwwy",
    "xxxz", "yxxz", "zxxz", "wxxz", "xyxz", "yyxz", "zyxz", "wyxz",
    "xzxz", "yzxz", "zzxz", "wzxz", "xwxz", "ywxz", "zwxz", "wwxz",
    "xxyz", "yxyz", "zxyz", "wxyz", "xyyz", "yyyz", "zyyz", "wyyz",
    "xzyz", "yzyz", "zzyz", "wzyz", "xwyz", "ywyz", "zwyz", "wwyz",
    "xxzz", "yxzz", "zxzz", "wxzz", "xyzz", "yyzz", "zyzz", "wyzz",
    "xzzz", "yzzz", "zzzz", "wzzz", "xwzz", "ywzz", "zwzz", "wwzz",
    "xxwz", "yxwz", "zxwz", "wxwz", "xywz", "yywz", "zywz", "wywz",
    "xzwz", "yzwz", "zzwz", "wzwz", "xwwz", "ywwz", "zwwz", "wwwz",
    "xxxw", "yxxw", "zxxw", "wxxw", "xyxw", "yyxw", "zyxw", "wyxw",
    "xzxw", "yzxw", "zzxw", "wzxw", "xwxw", "ywxw", "zwxw", "wwxw",
    "xxyw", "yxyw", "zxyw", "wxyw", "xyyw", "yyyw", "zyyw", "wyyw",
    "xzyw", "yzyw", "zzyw", "wzyw", "xwyw", "ywyw", "zwyw", "wwyw",
    "xxzw", "yxzw", "zxzw", "wxzw", "xyzw", "yyzw", "zyzw", "wyzw",
    "xzzw", "yzzw", "zzzw", "wzzw", "xwzw", "ywzw", "zwzw", "wwzw",
    "xxww", "yxww", "zxww", "wxww", "xyww", "yyww", "zyww", "wyww",
    "xzww", "yzww", "zzww", "wzww", "xwww", "ywww", "zwww", "wwww",
};

FP_FORCEINLINE void decode_src(u32 w, u32 abs_bit, Src* s)
{
    s->type    = w & FP_REG_TYPE_MASK;
    s->index   = (w & FP_SRC_REG_MASK)  >> FP_SRC_REG_SHIFT;
    s->half    = (w & FP_SRC_HALF) ? 1u : 0u;
    s->negate  = (w & FP_SRC_NEGATE) ? 1u : 0u;
    s->abs     = abs_bit ? 1u : 0u;
    s->swz_idx = (u8)((w >> FP_SRC_SWZ_SHIFT) & 0xFFu);
}

#define FP_RETURN_INPUT_LITERAL(lit) \
    do { *out_len = (u32)(sizeof(lit) - 1u); return lit; } while (0)

/* HLSL expression for the interpolated input selected by OPDEST.INPUT_SRC,
 * also returning its length so the emitter does not strlen every operand.
 * The backend's passthrough VS forwards COL0/COL1/FOG/TEXCOORD0..7; WPOS maps
 * to SV_POSITION (screen-space — an approximation of the RSX window coord). */
static const char* input_expr_len(u32 input_src, u32* out_len)
{
    static const char* const tc[8] = {
        "input.tc0", "input.tc1", "input.tc2", "input.tc3",
        "input.tc4", "input.tc5", "input.tc6", "input.tc7" };
    switch (input_src) {
    case 0x0: FP_RETURN_INPUT_LITERAL("input.position"); /* WPOS */
    case 0x1: FP_RETURN_INPUT_LITERAL("input.col0");     /* COL0 */
    case 0x2: FP_RETURN_INPUT_LITERAL("input.col1");     /* COL1 */
    case 0x3: FP_RETURN_INPUT_LITERAL("input.fog");      /* FOGC */
    default:
        if (input_src >= 0x4 && input_src <= 0xB) {
            *out_len = 9u; /* "input.tcN" */
            return tc[input_src - 0x4]; /* TC0..7 */
        }
        /* v47: 0xE = FACING (+1 front, -1 back). inFamous' character shaders do
         * `MUL h0.xyz, r2, FACING` (two-sided normal) and NRM it; reading 0 here zeroed the
         * normal -> NaN -> black (v46 made NRM(0)=0 -> wrong, noisy normals = "flicker").
         * FP_FACE=0 -> old constant 0; FP_FACE_FLIP=1 -> inverted sign. */
        if (input_src == 0xE) {
            if (FP_UNLIKELY(s_fp_face_mode < 0))
                s_fp_face_mode = fp_env_face_mode();
            if (s_fp_face_mode == 1) FP_RETURN_INPUT_LITERAL("(input.rsx_face ? float4(1,1,1,1) : float4(-1,-1,-1,-1))");
            if (s_fp_face_mode == 2) FP_RETURN_INPUT_LITERAL("(input.rsx_face ? float4(-1,-1,-1,-1) : float4(1,1,1,1))");
        }
        FP_RETURN_INPUT_LITERAL("float4(0,0,0,0)"); /* TC8/TC9 not plumbed */
    }
}
#undef FP_RETURN_INPUT_LITERAL

/* Build the swizzled/negated/abs'd HLSL for one source directly into `buf`.
 * The longest expansion (a float4 literal or the FACING expression plus the
 * negate/abs wrappers) is 76 bytes, well below the 96-byte scratch buffers
 * callers provide. Returns byte length written. */
FP_FORCEINLINE u32 fmt_src_fast(const Src* s, const char* input_text, u32 input_len,
                               const char* const_text, u32 const_len, char* buf)
{
    char* d = buf;
    if (s->negate) { *d++ = '-'; *d++ = '('; }
    if (s->abs) {
        *d++ = 'a'; *d++ = 'b'; *d++ = 's'; *d++ = '(';
    }
    *d++ = '(';
    if (s->type == FP_REG_TYPE_TEMP) {
        *d++ = s->half ? 'h' : 'r';
        *d++ = '[';
        const u32 index = s->index & 0x3Fu;
        if (index >= 10u) {
            const char* ds = fp_dig2 + (index << 1);
            *d++ = ds[0];
            *d++ = ds[1];
        } else {
            *d++ = (char)('0' + index);
        }
        *d++ = ']';
    } else if (s->type == FP_REG_TYPE_INPUT) {
        fp_copy_inline(d, input_text, input_len);
        d += input_len;
    } else { /* CONST */
        if (const_text) {
            fp_copy_inline(d, const_text, const_len);
            d += const_len;
        } else {
            memcpy(d, "float4(0,0,0,0)", 15u);
            d += 15u;
        }
    }
    *d++ = ')';
    *d++ = '.';
    {
        FP_MEMCPY_SMALL(d, fp_swz_tab[s->swz_idx], 4u);
        d += 4;
    }
    if (s->abs)    *d++ = ')';
    if (s->negate) *d++ = ')';
    return (u32)(d - buf);
}

/* Dest write-mask letters from OPDEST bits 9..12 (X..W), indexed by mask.
 * Rows are packed to 4 bytes (space padded) for the fixed-width hot-path
 * copy; only the first fp_dest_mask_len[m] bytes are ever logically emitted. */
static const char fp_dest_mask_str[16][4] = {
    {'x','y','z','w'}, {'x',' ',' ',' '}, {'y',' ',' ',' '}, {'x','y',' ',' '},
    {'z',' ',' ',' '}, {'x','z',' ',' '}, {'y','z',' ',' '}, {'x','y','z',' '},
    {'w',' ',' ',' '}, {'x','w',' ',' '}, {'y','w',' ',' '}, {'x','y','w',' '},
    {'z','w',' ',' '}, {'x','z','w',' '}, {'y','z','w',' '}, {'x','y','z','w'}
};
static const u8 fp_dest_mask_len[16] = {
    4, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
};

FP_FORCEINLINE const char* dest_mask(u32 op0, u32* out_len)
{
    const u32 m = (op0 >> FP_OUT_MASK_SHIFT) & 0xFu;
    *out_len = fp_dest_mask_len[m];
    return fp_dest_mask_str[m];
}

/* CELL_GCM_SHADER_CONTROL_32_BITS_EXPORTS: when set, fragment output is fp32
 * (color = r0); when clear, output is fp16 (color = h0). Matches RPCS3
 * FragmentProgramDecompiler::BuildCode (gcm_enums.h). */
#define FP_CTRL_32BIT_EXPORTS 0x40u
/* CELL_GCM_SHADER_CONTROL_DEPTH_EXPORT: any of these bits set => the program
 * writes the fragment depth, always from the fp32 register r1.z (RPCS3
 * GLFragmentProgram insertMainEnd; NV_fragment_program). r1.z starts as the
 * fragment's own depth. Only exported when the program touches r1 at all.
 * inFamous builds its half-res depth (0x0F340000) this way; without it the
 * smoke particles depth-test against garbage and vanish. */
#define FP_CTRL_DEPTH_EXPORT 0x0Eu

/* The four colour exports live at fixed register indices, one set per export
 * width: r0/r2/r3/r4 with 32-bit exports and h0/h4/h6/h8 with 16-bit ones
 * (rsx_commands.h, SHADER_CONTROL 0x40; RPCS3 FragmentProgramDecompiler's
 * BuildCode table). Everything else in the file is a plain temp. */
#define FP_MAX_COLOR_TARGETS 4
static const u32 fp_export_reg[2][FP_MAX_COLOR_TARGETS] = {
    { 0, 2, 3, 4 },   /* 32-bit exports: r */
    { 0, 4, 6, 8 },   /* 16-bit exports: h */
};

/* Which colour target a destination register is, or -1 for a plain temp. */
static const signed char fp_export_lut[2][9] = {
    { 0, -1, 1, 2, 3, -1, -1, -1, -1 },        /* r0, r2, r3, r4 */
    { 0, -1, -1, -1, 1, -1, 2, -1, 3 }         /* h0, h4, h6, h8 */
};

static inline int fp_export_target(u32 index, int half)
{
    if (index > 8u) return -1;
    return fp_export_lut[half][index];
}

/* HLSL comparison operator for the exec_if sign mask (matches the oracle's
 * SGE/SLE/SNE/SGT/SLT/SEQ selection in GetRawCond), indexed by the three
 * exec_if bits (gr<<2 | eq<<1 | lt). */
static const char* const fp_cmp_txt[8] = {
    "==", "<", "==", "<=", ">", "!=", ">=", ">="
};
static const u8 fp_cmp_len_tab[8] = { 2, 1, 2, 2, 1, 2, 2, 2 };

FP_FORCEINLINE void fp_cond_cmp(u32 w1, const char** op, u32* len)
{
    const u32 bits = (w1 >> 18) & 7u; /* FP_EXEC_IF_LT/EQ/GR */
    *op = fp_cmp_txt[bits];
    *len = fp_cmp_len_tab[bits];
}

FP_FORCEINLINE char fp_cond_swz0(u32 w1)
{
    static const char comp_c[4] = {'x','y','z','w'};
    return comp_c[(w1 >> FP_COND_SWZ_SHIFT) & 3u];
}

FP_FORCEINLINE void fp_cond_swizzle(u32 w1, char cswz[4])
{
    static const char comp_c[4] = {'x','y','z','w'};
    const u32 s = w1 >> FP_COND_SWZ_SHIFT;
    cswz[0] = comp_c[(s >> 0) & 3u];
    cswz[1] = comp_c[(s >> 2) & 3u];
    cswz[2] = comp_c[(s >> 4) & 3u];
    cswz[3] = comp_c[(s >> 6) & 3u];
}

/* Predicated / set_cond instruction completion. Outlined cold so the common
 * unconditional emit loop stays small and does not spill around this path. */
FP_COLD_NOINLINE static void fp_finish_cond(
    Out* o, u32 w1, u32 res_scale, int out_sat, int has_dest,
    int is_uncond, int is_never, int set_cond, char reg_c, u32 dst_idx,
    const char* mstr, u32 mlen, u32 cc_read, u32 cc_write)
{
    out_ch(o, ')');
    if (fp_scale_len[res_scale])
        out_bytes(o, fp_scale_txt[res_scale], fp_scale_len[res_scale]);
    out_ch(o, ';');
    if (out_sat) out_lit(o, " _v = saturate(_v);");
    out_ch(o, '\n');
    if (has_dest) {
        if (is_uncond) {
            out_lit(o, "      ");
            out_ch(o, reg_c);
            out_ch(o, '[');
            out_u32(o, dst_idx);
            out_lit(o, "].");
            out_bytes(o, mstr, mlen);
            out_lit(o, " = _v.");
            out_bytes(o, mstr, mlen);
            out_lit(o, ";\n");
        } else if (is_never) {
            out_lit(o, "      /* exec_if=none: write suppressed */\n");
        } else {
            if (FP_UNLIKELY(s_fp_lerp_select < 0))
                s_fp_lerp_select = fp_env_one_unless_zero("FP_LERP_SELECT");
            const int s_sel = s_fp_lerp_select;
            const char* cmp_op;
            u32 cmp_len;
            char cswz[4];
            fp_cond_cmp(w1, &cmp_op, &cmp_len);
            fp_cond_swizzle(w1, cswz);
            out_lit(o, "      float4 _p = (float4)((cc");
            out_ch(o, (char)('0' + cc_read));
            out_lit(o, ").");
            out_bytes(o, cswz, 4u);
            out_ch(o, ' ');
            out_bytes(o, cmp_op, cmp_len);
            out_lit(o, " (float4)0.0);\n      ");
            out_ch(o, reg_c);
            out_ch(o, '[');
            out_u32(o, dst_idx);
            out_lit(o, "].");
            out_bytes(o, mstr, mlen);
            if (s_sel) {
                out_lit(o, " = (_p.");
                out_bytes(o, mstr, mlen);
                out_lit(o, " != 0.0) ? _v.");
                out_bytes(o, mstr, mlen);
                out_lit(o, " : ");
                out_ch(o, reg_c);
                out_ch(o, '[');
                out_u32(o, dst_idx);
                out_lit(o, "].");
                out_bytes(o, mstr, mlen);
                out_lit(o, ";\n");
            } else {
                out_lit(o, " = lerp(");
                out_ch(o, reg_c);
                out_ch(o, '[');
                out_u32(o, dst_idx);
                out_lit(o, "].");
                out_bytes(o, mstr, mlen);
                out_lit(o, ", _v.");
                out_bytes(o, mstr, mlen);
                out_lit(o, ", _p.");
                out_bytes(o, mstr, mlen);
                out_lit(o, ");\n");
            }
        }
    }
    if (set_cond) {
        out_lit(o, "      cc");
        out_ch(o, (char)('0' + cc_write));
        out_ch(o, '.');
        out_bytes(o, mstr, mlen);
        out_lit(o, " = ");
        if (has_dest) {
            out_ch(o, reg_c);
            out_ch(o, '[');
            out_u32(o, dst_idx);
            out_lit(o, "].");
            out_bytes(o, mstr, mlen);
        } else {
            out_lit(o, "_v.");
            out_bytes(o, mstr, mlen);
        }
        out_lit(o, ";\n");
    }
    out_lit(o, "    }\n");
}

/* Emit the export epilogue, build the preamble in its own cold frame (keeps
 * the 2 KiB scratch buffer out of the per-instruction decompile loop), and
 * splice the preamble in front of the body. */
FP_COLD_NOINLINE static int fp_emit_tail_and_preamble(
    Out* o, u32 out_size, int buffered, u32 buffered_constant_count,
    u32 tex_cube_mask, u32 half_exports, u32 targets, int depth_out)
{
    const char export_c = half_exports ? 'h' : 'r';
    if (targets == 1 && !depth_out) {
        out_lit(o, "    float4 _o = ");
        out_ch(o, export_c);
        out_lit(o, "[0];\n    return (_o == _o) ? _o : (float4)0;\n}\n");
    } else {
        out_lit(o, "    PSOutput _out;\n");
        for (u32 t = 0; t < targets; t++) {
            out_lit(o, "    float4 _o");
            out_u32(o, t);
            out_lit(o, " = ");
            out_ch(o, export_c);
            out_ch(o, '[');
            out_u32(o, fp_export_reg[half_exports][t]);
            out_lit(o, "];\n    _out.t");
            out_u32(o, t);
            out_lit(o, " = (_o");
            out_u32(o, t);
            out_lit(o, " == _o");
            out_u32(o, t);
            out_lit(o, ") ? _o");
            out_u32(o, t);
            out_lit(o, " : (float4)0;\n");
        }
        if (depth_out)
            out_lit(o, "    float _dz = r[1].z;\n"
                       "    _out.depth = (_dz == _dz) ? saturate(_dz) : 1.0;\n");
        out_lit(o, "    return _out;\n}\n");
    }

    char preamble[2048];
    Out p = { preamble, sizeof(preamble), 0, 1 };
    preamble[0] = '\0';
    out_lit(&p,
        "struct PSInput {\n"
        "    float4 position : SV_POSITION; float4 col0 : COLOR0; float4 col1 : COLOR1;\n"
        "    float4 fog : FOG;\n"
        "    float4 tc0:TEXCOORD0; float4 tc1:TEXCOORD1; float4 tc2:TEXCOORD2; float4 tc3:TEXCOORD3;\n"
        "    float4 tc4:TEXCOORD4; float4 tc5:TEXCOORD5; float4 tc6:TEXCOORD6; float4 tc7:TEXCOORD7;\n"
        "    bool rsx_face : SV_IsFrontFace;\n"
        "};\n");
    if (tex_cube_mask == 0) {
        out_lit(&p, "Texture2D    rsx_tex[16] : register(t0);\n");
    } else {
        for (u32 u = 0; u < 16; u++) {
            if ((tex_cube_mask >> u) & 1u)
                out_lit(&p, "TextureCube rsx_tex");
            else
                out_lit(&p, "Texture2D   rsx_tex");
            out_u32(&p, u);
            out_lit(&p, " : register(t");
            out_u32(&p, u);
            out_lit(&p, ");\n");
        }
    }
    out_lit(&p, "SamplerState rsx_samp[16] : register(s0);\n");
    if (buffered) {
        out_lit(&p, "cbuffer PSConstants : register(b1) {\n"
                    "    float4 fp_constants[");
        out_u32(&p, buffered_constant_count ? buffered_constant_count : 1u);
        out_lit(&p, "];\n"
                    "    float4 fp_alpha;\n"
                    "};\n");
    }
    if (targets == 1 && !depth_out) {
        out_lit(&p, "float4 main(PSInput input) : SV_TARGET {\n");
    } else {
        out_lit(&p, "struct PSOutput {\n");
        for (u32 t = 0; t < targets; t++) {
            out_lit(&p, "    float4 t");
            out_u32(&p, t);
            out_lit(&p, " : SV_TARGET");
            out_u32(&p, t);
            out_lit(&p, ";\n");
        }
        if (depth_out)
            out_lit(&p, "    float depth : SV_Depth;\n");
        out_lit(&p, "};\n"
                    "PSOutput main(PSInput input) {\n");
    }

    out_terminate(o);
    if (!o->ok || !p.ok) return -1;
    if (o->len + p.len + 1 > out_size) return -1;
    memmove(o->p + p.len, o->p, o->len + 1);
    memcpy(o->p, preamble, p.len);
    return 0;
}

/* Flow-control branch conditions are rare; keep this scratch-buffer helper
 * out of the per-instruction decode frame and code stream. */
FP_COLD_NOINLINE static void out_cond_expr(Out* o, u32 w1, int is_uncond,
                                           int is_never, u32 cc_read)
{
    if (is_uncond) { out_lit(o, "true"); return; }
    if (is_never)  { out_lit(o, "false"); return; }
    const char* cmp_op;
    u32 cmp_len;
    fp_cond_cmp(w1, &cmp_op, &cmp_len);
    char line[64];
    line[0] = 'c'; line[1] = 'c';
    line[2] = (char)('0' + cc_read);
    line[3] = '.';
    line[4] = fp_cond_swz0(w1);
    line[5] = ' ';
    line[6] = cmp_op[0];
    if (cmp_len == 2u) line[7] = cmp_op[1];
    char* d = line + 6u + cmp_len;
    d[0] = ' '; d[1] = '0'; d[2] = '.'; d[3] = '0';
    out_bytes(o, line, 10u + cmp_len);
}

/* Bitmask of source operands actually consumed by each opcode (bit0 SRC0,
 * bit1 SRC1, bit2 SRC2). Unhandled opcodes consume none, so their source
 * buffers are never formatted. */
static const u8 fp_src_use_mask[64] = {
    [OP_MOV]  = 1u,
    [OP_MUL]  = 3u, [OP_ADD]  = 3u, [OP_MAD]  = 7u,
    [OP_DP3]  = 3u, [OP_DP4]  = 3u,
    [OP_MIN]  = 3u, [OP_MAX]  = 3u,
    [OP_SLT]  = 3u, [OP_SGE]  = 3u, [OP_SLE]  = 3u,
    [OP_SGT]  = 3u, [OP_SNE]  = 3u, [OP_SEQ]  = 3u,
    [OP_FRC]  = 1u, [OP_FLR]  = 1u,
    [OP_TEX]  = 1u, [OP_TXP]  = 1u,
    [OP_RCP]  = 1u, [OP_RSQ]  = 1u, [OP_EX2]  = 1u, [OP_LG2]  = 1u,
    [OP_LRP]  = 7u,
    [OP_COS]  = 1u, [OP_SIN]  = 1u, [OP_POW]  = 3u,
    [OP_TXL]  = 3u, [OP_TXB]  = 3u,
    [OP_DP2]  = 3u, [OP_NRM]  = 1u,
    [OP_DIV]  = 3u, [OP_DIVSQ]= 3u, [OP_LIF]  = 1u
};

/* Static literal fragment with its exact byte length, for shared emitters
 * that select a small text table by opcode. Each row is a complete original
 * append fragment so partial output on buffer overflow stays byte-identical. */
typedef struct { const char* s; u32 n; } fp_str;
#define FP_STR(s) { (s), (u32)(sizeof(s) - 1u) }

int rsx_fp_decompile(const u8* ucode, u32 max_bytes, u32 ctrl, char* out, u32 out_size)
{
    return rsx_fp_decompile_ex(ucode, max_bytes, ctrl, 0u, out, out_size);
}

static int rsx_fp_decompile_internal(
    const u8* ucode, u32 max_bytes, u32 ctrl, u32 tex_cube_mask,
    int buffered, char* out, u32 out_size, u32* out_constant_count)
{
    if (!ucode || !out || out_size == 0)
        return fp_decompile_error(NULL, 0);

    u32 buffered_constant_count = 0;
    if (out_constant_count)
        *out_constant_count = 0;

    /* The BODY is emitted first and the preamble is inserted in front of it
     * afterwards. main's signature names the return type, and the return type
     * is a struct as soon as the program turns out to write a second colour
     * export -- which is only known once every instruction has been decoded.
     * Emitting the preamble here would mean guessing it. */
    Out o = { out, out_size, 0, 1 };
    out[0] = '\0';
    out_lit(&o,
        "    float4 r[48]; float4 h[48];\n"
        /* Fully initialise both register files: RSX programs routinely read a
         * register lane before writing it (the hardware reads undefined), but
         * HLSL rejects use-before-init (error X4000). Zero everything. */
        "    [unroll] for (int _i = 0; _i < 48; _i++) { r[_i] = (float4)0; h[_i] = (float4)0; }\n"
        /* Condition-code registers for exec_if predication / set_cond. Reset
         * to 0 (NV40 CC power-up state). Dead in non-predicated programs. */
        "    float4 cc0 = (float4)0; float4 cc1 = (float4)0;\n");
    const int depth_ctrl = (ctrl != RSX_FP_CTRL_AUTO) && (ctrl & FP_CTRL_DEPTH_EXPORT);
    if (depth_ctrl)
        out_lit(&o, "    r[1].z = input.position.z;\n");
    const u32 body_start = o.len;
    (void)body_start;
    int touched_r1 = 0;
    int ended = 0;

    /* Bitmask of colour exports each register file received a write to,
     * indexed [half], bit N = target N. The whole file is tracked, not just
     * target 0, because the highest one written decides how many SV_TARGETs
     * come out. */
    u32 wrote_mask[2] = { 0u, 0u };
    int count = 0;
    u32 off = 0;
    u32 constant_slot = 0;

    /* Open IFE/LOOP/REP blocks: the byte offset each one's else branch starts
     * at (0 = none) and where it ends. See the branch case below. */
    enum { FP_MAX_BLOCKS = 32 };
    u32 blk_else[FP_MAX_BLOCKS], blk_end[FP_MAX_BLOCKS];
    u8 blk_loop[FP_MAX_BLOCKS];
    int n_blk = 0, n_loop = 0, loops_open = 0;

    while (off + 16 <= max_bytes) {
        /* Close blocks ending here, innermost first, then open an else. Ends
         * before elses, as RPCS3's FragmentProgramDecompiler::Decompile does. */
        if (n_blk > 0) {
            while (n_blk > 0 && blk_end[n_blk - 1] == off) {
                out_lit(&o, "    }\n");
                loops_open -= blk_loop[--n_blk];
            }
            if (n_blk > 0 && blk_else[n_blk - 1] == off) {
                out_lit(&o, "    } else {\n");
                blk_else[n_blk - 1] = 0;
            }
        }
        const fp_words16 iw = fp_read_words16_fast(ucode + off);
        const u32 w0 = iw.w0, w1 = iw.w1, w2 = iw.w2, w3 = iw.w3;
        off += 16;
        count++;

        const u32 opcode    = (w0 & FP_OPCODE_MASK) >> FP_OPCODE_SHIFT;
        const u32 input_src = (w0 & FP_INPUT_SRC_MASK) >> FP_INPUT_SRC_SHIFT;
        const u32 t0 = w1 & FP_REG_TYPE_MASK;
        const u32 t1 = w2 & FP_REG_TYPE_MASK;
        const u32 t2 = w3 & FP_REG_TYPE_MASK;
        const int has_k = (t0 == FP_REG_TYPE_CONST ||
                           t1 == FP_REG_TYPE_CONST ||
                           t2 == FP_REG_TYPE_CONST);

        /* Execution condition (exec_if) + condition-code write (set_cond).
         * Faithful to RPCS3 FragmentProgramDecompiler {GetRawCond, AddCodeCond,
         * SetDst}: all-set == unconditional, none-set == never, otherwise a
         * per-component select of the result vs the destination, gated by a
         * sign test of the cond-swizzled CC register. */
        const u32 exec_bits = (w1 >> 18) & 7u; /* FP_EXEC_IF_LT/EQ/GR */
        const int is_uncond = (exec_bits == 7u);
        const int is_never  = (exec_bits == 0u);
        const int set_cond  = (w0 & FP_COND_WRITE) ? 1 : 0;
        const u32 cc_read   = (w1 & FP_COND_REG)     ? 1u : 0u;
        const u32 cc_write  = (w1 & FP_COND_MOD_REG) ? 1u : 0u;

        /* Inline constant: any CONST source pulls the next 16 bytes as a
         * float4 literal and advances past it. */
        float k[4];
        if (has_k) {
            if (buffered) {
                if (off + 16 > max_bytes ||
                    constant_slot >= RSX_FP_MAX_INLINE_CONSTANTS)
                    return fp_decompile_error(&o, 1);
                off += 16;
                buffered_constant_count++;
            } else if (off + 16 <= max_bytes) {
                fp_read_sanitized_float4(ucode + off, k);
                off += 16;
            } else {
                k[0] = 0; k[1] = 0; k[2] = 0; k[3] = 0;
            }
        }
        const u32 this_slot = constant_slot;
        if (has_k) constant_slot++;

        /* Flow control: SRC1.branch set, and OPDEST's opcode field selects
         * BRK/CAL/IFE/LOOP/REP/RET (RPCS3 RSXFragmentProgram.h, 0x40..0x45). */
        if (w2 & FP_BRANCH) {
            const u32 end_at = (w3 & 0x7FFFFFFFu) << 2;
            switch (opcode) {
            case 0x02: /* IFE */
            case 0x03: /* LOOP */
            case 0x04: /* REP */
                if (n_blk == FP_MAX_BLOCKS || end_at <= off) {
                    out_lit(&o, "    /* TODO: malformed flow-control op skipped */\n");
                    break;
                }
                if (opcode == 0x02) {
                    const u32 else_at = (w2 & 0x7FFFFFFFu) << 2;
                    blk_else[n_blk] = else_at != end_at ? else_at : 0;
                    blk_loop[n_blk] = 0;
                    out_lit(&o, "    if (");
                    out_cond_expr(&o, w1, is_uncond, is_never, cc_read);
                    out_lit(&o, ") {\n");
                } else {
                    const u32 end_n = (w2 >> 2) & 0xFFu, init = (w2 >> 10) & 0xFFu;
                    const u32 inc = (w2 >> 19) & 0xFFu;
                    blk_else[n_blk] = 0;
                    blk_loop[n_blk] = 1;
                    out_lit(&o, "    if (");
                    out_cond_expr(&o, w1, is_uncond, is_never, cc_read);
                    out_lit(&o, ") [loop] for (int _l");
                    out_i32(&o, n_loop); out_lit(&o, " = "); out_u32(&o, init);
                    out_lit(&o, "; _l"); out_i32(&o, n_loop); out_lit(&o, " < "); out_u32(&o, end_n);
                    out_lit(&o, "; _l"); out_i32(&o, n_loop); out_lit(&o, " += "); out_u32(&o, inc ? inc : 1u);
                    out_lit(&o, ") {\n");
                    fp_diag_loop(opcode == 0x03 ? "LOOP" : "REP",
                                 init, end_n, inc, loops_open + 1);
                    n_loop++;
                    loops_open++;
                }
                blk_end[n_blk++] = end_at;
                break;
            case 0x00: /* BRK */
                if (loops_open) {
                    out_lit(&o, "    if (");
                    out_cond_expr(&o, w1, is_uncond, is_never, cc_read);
                    out_lit(&o, ") break;\n");
                }
                break;
            default:   /* CAL / RET: no subroutine support yet */
                out_lit(&o, "    /* TODO: CAL/RET flow-control op skipped */\n");
                break;
            }
            if (w0 & FP_END) { ended = 1; break; }
            continue;
        }

        if (opcode == OP_NOP || opcode == OP_FENCT || opcode == OP_FENCB) {
            if (w0 & FP_END) { ended = 1; break; }
            continue;
        }
        const int has_dest = !(w0 & FP_OUT_NONE);
        if (opcode == OP_KIL) {
            if (!is_never) {
                if (is_uncond) {
                    out_lit(&o, "    discard;\n");
                } else {
                    const char* cmp_op;
                    u32 cmp_len;
                    char cswz[4];
                    fp_cond_cmp(w1, &cmp_op, &cmp_len);
                    fp_cond_swizzle(w1, cswz);
                    out_lit(&o, "    if (any(cc");
                    out_ch(&o, (char)('0' + cc_read));
                    out_ch(&o, '.');
                    out_bytes(&o, cswz, 4u);
                    out_ch(&o, ' ');
                    out_bytes(&o, cmp_op, cmp_len);
                    out_lit(&o, " (float4)0)) discard;\n");
                }
            }
            if (w0 & FP_END) { ended = 1; break; }
            continue;
        }
        if (!(has_dest || set_cond)) {
            if (w0 & FP_END) { ended = 1; break; }
            continue;
        }

        const u32 src_mask = fp_src_use_mask[opcode];

        const char* input_text = NULL;
        u32 input_len = 0;
        if (((src_mask & 1u) && t0 == FP_REG_TYPE_INPUT) ||
            ((src_mask & 2u) && t1 == FP_REG_TYPE_INPUT) ||
            ((src_mask & 4u) && t2 == FP_REG_TYPE_INPUT))
            input_text = input_expr_len(input_src, &input_len);

        char k_buf[64];
        const char* const_text = NULL;
        u32 const_len = 0;
        if (has_k &&
            (((src_mask & 1u) && t0 >= FP_REG_TYPE_CONST) ||
             ((src_mask & 2u) && t1 >= FP_REG_TYPE_CONST) ||
             ((src_mask & 4u) && t2 >= FP_REG_TYPE_CONST))) {
            const_text = k_buf;
            if (buffered) {
                char* d = k_buf;
                memcpy(d, "fp_constants[", 13u);
                d += 13u;
                d = fp_append_u32(d, this_slot);
                *d++ = ']';
                const_len = (u32)(d - k_buf);
            } else {
                const int n = fp_format_float4_literal(
                    k_buf, sizeof(k_buf), k);
                if (n > 0)
                    const_len = (u32)n < sizeof(k_buf)
                        ? (u32)n : (u32)(sizeof(k_buf) - 1u);
            }
        }

        char a[80], b[80], c[80];
        u32 alen = 0, blen = 0, clen = 0;
        if (src_mask & 1u) {
            Src s;
            decode_src(w1, w1 & FP_SRC0_ABS, &s);
            alen = fmt_src_fast(&s, input_text, input_len,
                                const_text, const_len, a);
        }
        if (src_mask & 2u) {
            Src s;
            decode_src(w2, w2 & FP_SRC1_ABS, &s);
            blen = fmt_src_fast(&s, input_text, input_len,
                                const_text, const_len, b);
        }
        if (src_mask & 4u) {
            Src s;
            decode_src(w3, 0u, &s);
            clen = fmt_src_fast(&s, input_text, input_len,
                                const_text, const_len, c);
        }

        /* Detect an r[1] source read before the switch so the decoded sources
         * do not have to stay live across all of the emission code. */
#define FP_WORD_IS_R1_TEMP(w) \
            (((w) & FP_REG_TYPE_MASK) == FP_REG_TYPE_TEMP && \
             !((w) & FP_SRC_HALF) && \
             ((((w) & FP_SRC_REG_MASK) >> FP_SRC_REG_SHIFT) == 1u))
        const int src_touches_r1 =
            depth_ctrl &&
            (((src_mask & 1u) && FP_WORD_IS_R1_TEMP(w1)) ||
             ((src_mask & 2u) && FP_WORD_IS_R1_TEMP(w2)) ||
             ((src_mask & 4u) && FP_WORD_IS_R1_TEMP(w3)));
#undef FP_WORD_IS_R1_TEMP

        /* Build the RHS expression directly into the output buffer when handled. */
        int handled = 1;
        const u32 saved_len = o.len;
        out_lit(&o, "    { float4 _v = (float4)(");
        switch (opcode) {
        case OP_MOV: out_expr(&o, a, alen); break;
        case OP_MUL: case OP_ADD: case OP_DP3: case OP_DP4:
        case OP_MIN: case OP_MAX: case OP_POW: case OP_DIV: case OP_DP2:
        case OP_SLT: case OP_SGE: case OP_SLE:
        case OP_SGT: case OP_SNE: case OP_SEQ: {
            /* Every two-operand form shares one emitter. The literal fragments
             * stay whole per original append so partial output on overflow is
             * unchanged; only one copy of the expression copies remains. */
            static const fp_str pre[15] = {
                FP_STR("("), FP_STR("("), FP_STR("dot(("), FP_STR("dot(("),
                FP_STR("min(("), FP_STR("max(("), FP_STR("pow(("),
                FP_STR("("), FP_STR("dot(("), FP_STR("(float4)(("),
                FP_STR("(float4)(("), FP_STR("(float4)(("),
                FP_STR("(float4)(("), FP_STR("(float4)(("), FP_STR("(float4)((")
            };
            static const fp_str mid[15] = {
                FP_STR(") * ("), FP_STR(") + ("), FP_STR(").xyz, ("),
                FP_STR("), ("), FP_STR("), ("), FP_STR("), ("),
                FP_STR(").x, ("), FP_STR(") / ("), FP_STR(").xy, ("),
                FP_STR(") <  ("), FP_STR(") >= ("), FP_STR(") <= ("),
                FP_STR(") >  ("), FP_STR(") != ("), FP_STR(") == (")
            };
            static const fp_str suf[15] = {
                FP_STR(")"), FP_STR(")"), FP_STR(").xyz)"), FP_STR("))"),
                FP_STR("))"), FP_STR("))"), FP_STR(").x)"),
                FP_STR(").x"), FP_STR(").xy)"), FP_STR("))"),
                FP_STR("))"), FP_STR("))"), FP_STR("))"), FP_STR("))"),
                FP_STR("))")
            };
            static const u8 slot[64] = {
                [OP_MUL]=0, [OP_ADD]=1, [OP_DP3]=2, [OP_DP4]=3,
                [OP_MIN]=4, [OP_MAX]=5, [OP_POW]=6, [OP_DIV]=7,
                [OP_DP2]=8, [OP_SLT]=9, [OP_SGE]=10, [OP_SLE]=11,
                [OP_SGT]=12, [OP_SNE]=13, [OP_SEQ]=14
            };
            const u32 k = slot[opcode];
            out_bytes(&o, pre[k].s, pre[k].n);
            out_expr(&o, a, alen);
            out_bytes(&o, mid[k].s, mid[k].n);
            out_expr(&o, b, blen);
            out_bytes(&o, suf[k].s, suf[k].n);
            break;
        }
        case OP_MAD:
            out_ch(&o, '('); out_expr(&o, a, alen); out_lit(&o, ") * (");
            out_expr(&o, b, blen); out_lit(&o, ") + ("); out_expr(&o, c, clen); out_ch(&o, ')'); break;
        case OP_FRC: case OP_FLR: case OP_RCP: case OP_RSQ:
        case OP_EX2: case OP_LG2: case OP_COS: case OP_SIN: {
            static const char* const unary_pre[8] = {
                "frac(", "floor(", "(1.0 / (", "rsqrt(abs((",
                "exp2((", "log2((", "cos((", "sin(("
            };
            static const char* const unary_suf[8] = {
                ")", ")", ").x)", ").x))", ").x)", ").x)", ").x)", ").x)"
            };
            static const u8 unary_plen[8] = {5,6,8,11,6,6,5,5};
            static const u8 unary_slen[8] = {1,1,4,5,4,4,4,4};
            static const u8 unary_slot[64] = {
                [OP_FRC]=0, [OP_FLR]=1, [OP_RCP]=2, [OP_RSQ]=3,
                [OP_EX2]=4, [OP_LG2]=5, [OP_COS]=6, [OP_SIN]=7
            };
            const u32 k = unary_slot[opcode];
            out_bytes(&o, unary_pre[k], unary_plen[k]);
            out_expr(&o, a, alen);
            out_bytes(&o, unary_suf[k], unary_slen[k]); break;
        }
        case OP_DIVSQ:
            out_lit(&o, "(abs("); out_expr(&o, a, alen); out_lit(&o, ") > 0.0 ? (");
            out_expr(&o, a, alen); out_lit(&o, ") / sqrt(abs((");
            out_expr(&o, b, blen); out_lit(&o, ").x)) : (float4)0.0)"); break;
        case OP_NRM: {
            if (FP_UNLIKELY(s_fp_nrm_zero < 0))
                s_fp_nrm_zero = fp_env_one_unless_zero("FP_NRM_ZERO");
            if (s_fp_nrm_zero) {
                out_lit(&o, "float4((abs(("); out_expr(&o, a, alen);
                out_lit(&o, ").xyz) > 0.0 ? ("); out_expr(&o, a, alen);
                out_lit(&o, ").xyz * rsqrt(dot(("); out_expr(&o, a, alen);
                out_lit(&o, ").xyz, ("); out_expr(&o, a, alen);
                out_lit(&o, ").xyz)) : (float3)0.0), 1.0)");
            } else {
                out_lit(&o, "float4(normalize(("); out_expr(&o, a, alen);
                out_lit(&o, ").xyz), 1.0)");
            }
            break;
        }
        case OP_LRP:
            out_lit(&o, "lerp(("); out_expr(&o, c, clen); out_lit(&o, "), (");
            out_expr(&o, b, blen); out_lit(&o, "), ("); out_expr(&o, a, alen); out_lit(&o, "))"); break;
        case OP_LIF:
            out_lit(&o, "float4(1.0, ("); out_expr(&o, a, alen); out_lit(&o, ").y, (");
            out_expr(&o, a, alen); out_lit(&o, ").y > 0.0 ? exp2((");
            out_expr(&o, a, alen); out_lit(&o, ").w) : 0.0, 1.0)"); break;
        case OP_TEX: case OP_TXP: case OP_TXB: case OP_TXL: {
            const u32 tex_unit = (w0 & FP_TEX_UNIT_MASK) >> FP_TEX_UNIT_SHIFT;
            if (tex_cube_mask) {
                out_lit(&o, "rsx_tex"); out_u32(&o, tex_unit);
            } else {
                out_lit(&o, "rsx_tex["); out_u32(&o, tex_unit); out_ch(&o, ']');
            }
            if (opcode == OP_TEX || opcode == OP_TXP)
                out_lit(&o, ".Sample(rsx_samp[");
            else if (opcode == OP_TXB)
                out_lit(&o, ".SampleBias(rsx_samp[");
            else
                out_lit(&o, ".SampleLevel(rsx_samp[");
            out_u32(&o, tex_unit);
            out_lit(&o, "], ("); out_expr(&o, a, alen);
            if (opcode == OP_TEX) {
                if ((tex_cube_mask >> tex_unit) & 1u)
                    out_lit(&o, ").xyz)");
                else
                    out_lit(&o, ").xy)");
            } else if (opcode == OP_TXP) {
                if ((tex_cube_mask >> tex_unit) & 1u) {
                    out_lit(&o, ").xyz)");
                } else {
                    out_lit(&o, ").xy / ("); out_expr(&o, a, alen);
                    out_lit(&o, ").w)");
                }
            } else {
                if ((tex_cube_mask >> tex_unit) & 1u)
                    out_lit(&o, ").xyz, (");
                else
                    out_lit(&o, ").xy, (");
                out_expr(&o, b, blen); out_lit(&o, ").x)");
            }
            break;
        }
        default:
            o.len = saved_len;
            out_lit(&o, "    /* TODO: unhandled FP opcode ");
            out_bytes(&o, rsx_fp_opcode_name(opcode),
                      fp_opcode_name_len(opcode));
            out_lit(&o, " */\n");
            handled = 0;
            break;
        }

        if (handled) {
            /* Track whether r[1] was actually emitted as a source operand. */
            if (src_touches_r1 && !touched_r1)
                touched_r1 = 1;
            const u32 dst_idx = (w0 & FP_OUT_REG_MASK) >> FP_OUT_REG_SHIFT;
            const int dst_half = (w0 & FP_OUT_HALF) ? 1 : 0;
            const char reg_c = dst_half ? 'h' : 'r';
            u32 mlen;
            const char* mstr = dest_mask(w0, &mlen);

            if (depth_ctrl && has_dest && !dst_half && dst_idx == 1u)
                touched_r1 = 1;

            /* NV40 per-instruction result-scale modifier (SRC1 word bits
             * 28-30): 1/2/3 = *2, *4, *8; 5/6/7 = /2, /4, /8; applied to the
             * result BEFORE saturate (RPCS3 FragmentProgramDecompiler.cpp
             * SetDst, RSXFragmentProgram.h SRC1.scale:3). */
            const u32 res_scale = (w2 >> 28) & 0x7u;
            const int out_sat = (w0 & FP_OUT_SAT) ? 1 : 0;

            if (has_dest && is_uncond && !set_cond) {
                /* Common unconditional path — kept byte-identical. */
                fp_finish_uncond(&o, res_scale, out_sat, reg_c, dst_idx,
                                 mstr, mlen);
            } else {
                fp_finish_cond(&o, w1, res_scale, out_sat, has_dest,
                               is_uncond, is_never, set_cond, reg_c, dst_idx,
                               mstr, mlen, cc_read, cc_write);
            }

            if (has_dest) {
                const int target = fp_export_target(dst_idx, dst_half);
                if (target >= 0) wrote_mask[dst_half] |= 1u << target;
            }
        }

        if (w0 & FP_END) { ended = 1; break; }
    }
    if (buffered && !ended)
        return fp_decompile_error(&o, 1);
    if (out_constant_count)
        *out_constant_count = buffered_constant_count;
    /* A block whose end address is at or past END never saw it: close it. */
    while (n_blk-- > 0)
        out_lit(&o, "    }\n");

    int half_exports;
    if (ctrl == RSX_FP_CTRL_AUTO) {
        half_exports = ((wrote_mask[0] & 1u) || !(wrote_mask[1] & 1u)) ? 0 : 1;
    } else {
        half_exports = (ctrl & FP_CTRL_32BIT_EXPORTS) ? 0 : 1;
    }
    /* Highest written colour target: bits 1..3 of the mask map to 2..4. */
    static const u8 fp_targets_from_mask[8] = { 1, 2, 3, 3, 4, 4, 4, 4 };
    const u32 targets =
        fp_targets_from_mask[(wrote_mask[half_exports] >> 1) & 7u];

    /* Depth export: only when the body actually touches r1 (tracked during emit). */
    const int depth_out = depth_ctrl && o.ok && touched_r1;
    if (fp_emit_tail_and_preamble(&o, out_size, buffered,
                                  buffered_constant_count, tex_cube_mask,
                                  half_exports, targets, depth_out) != 0)
        return fp_decompile_error(NULL, 0);
    return count;
}

int rsx_fp_decompile_legacy_ex(const u8* ucode, u32 max_bytes, u32 ctrl,
                               u32 tex_cube_mask, char* out, u32 out_size)
{
    return rsx_fp_decompile_internal(
        ucode, max_bytes, ctrl, tex_cube_mask, 0, out, out_size, NULL);
}

int rsx_fp_decompile_buffered_legacy_ex(
    const u8* ucode, u32 max_bytes, u32 ctrl, u32 tex_cube_mask,
    char* out, u32 out_size, u32* out_constant_count)
{
    return rsx_fp_decompile_internal(
        ucode, max_bytes, ctrl, tex_cube_mask, 1, out, out_size,
        out_constant_count);
}

int rsx_fp_decompile_ex(const u8* ucode, u32 max_bytes, u32 ctrl,
                        u32 tex_cube_mask, char* out, u32 out_size)
{
    if (blood_hybrid_enabled(BLOOD_MOD_RSX_FP_SHADER)) {
        int b_n = blood_hybrid_fp_decompile(ucode, max_bytes, ctrl, tex_cube_mask, 0, out, out_size, NULL);
        if (b_n > 0) return b_n;
    }
    return rsx_fp_decompile_internal(
        ucode, max_bytes, ctrl, tex_cube_mask, 0, out, out_size, NULL);
}

int rsx_fp_decompile_buffered_ex(
    const u8* ucode, u32 max_bytes, u32 ctrl, u32 tex_cube_mask,
    char* out, u32 out_size, u32* out_constant_count)
{
    if (blood_hybrid_enabled(BLOOD_MOD_RSX_FP_SHADER)) {
        int b_n = blood_hybrid_fp_decompile(ucode, max_bytes, ctrl, tex_cube_mask, 1, out, out_size, out_constant_count);
        if (b_n > 0) return b_n;
    }
    return rsx_fp_decompile_internal(
        ucode, max_bytes, ctrl, tex_cube_mask, 1, out, out_size,
        out_constant_count);
}

static float fp_half_to_float(u16 h)
{
    const u32 sign = (u32)(h & 0x8000u) << 16;
    u32 exponent = (h >> 10) & 0x1Fu;
    u32 mantissa = h & 0x03FFu;
    u32 bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = 127u - 15u + 1u;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x03FFu;
            bits = sign | (exponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1Fu) {
        bits = sign | 0x7F800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + (127u - 15u)) << 23) | (mantissa << 13);
    }
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

float rsx_fp_alpha_ref(u32 raw, u32 surface_color_format)
{
    /* NV4097 surface color formats: 14=W16Z16Y16X16,
     * 15=W32Z32Y32X32, 16=X32. */
    if (surface_color_format == 14u)
        return fp_half_to_float((u16)(raw & 0xFFFFu));
    if (surface_color_format == 15u || surface_color_format == 16u) {
        float value;
        memcpy(&value, &raw, sizeof(value));
        return value;
    }
    return (float)(raw & 0xFFu) / 255.0f;
}

/* The comparison the alpha test has to pass. The alpha it tests is colour
 * target 0's, which for a single-target program is the returned value itself
 * and for an MRT one is the returned struct's first member -- the NV40 alpha
 * test has one input however many targets the program feeds. `cmp` is the
 * CELL_GCM function minus 0x200, with NEVER (0) spelled out and ALWAYS (7)
 * already handled by the caller. */
static const char* const fp_alpha_cmp_txt[8] =
    { NULL, "<", "==", "<=", ">", "!=", ">=", NULL };
static const u8 fp_alpha_cmp_len[8] = { 0, 1, 2, 2, 1, 2, 2, 0 };

/* Where that alpha lives, and what type the value being returned has. */
static int fp_returns_struct(const char* hlsl)
{
    return strstr(hlsl, "struct PSOutput") != NULL;
}

/* Reverse-search for the final "    return " marker (almost always in the last ~80 bytes). */
static char* fp_find_last_return(char* hlsl, size_t len)
{
    static const char needle[] = "    return ";
    const size_t nlen = sizeof(needle) - 1u;
    if (len < nlen) return NULL;
    for (size_t i = len - nlen + 1u; i-- > 0; ) {
        if (hlsl[i] == ' ' && memcmp(hlsl + i, needle, nlen) == 0)
            return hlsl + i;
    }
    return NULL;
}

int rsx_fp_apply_alpha_test(char* hlsl, u32 out_size, u32 func, float ref)
{
    if (!hlsl || out_size == 0)
        return -1;

    const u32 cmp = func >= 0x0200u && func <= 0x0207u ? func - 0x0200u : 7u;
    if (cmp == 7u)
        return 0;

    const size_t hlen = strlen(hlsl);
    char* marker = fp_find_last_return(hlsl, hlen);
    if (!marker)
        return -1;
    char* expression = marker + 11u;
    char* terminator = strstr(expression, ";\n}\n");
    if (!terminator || terminator == expression ||
        (size_t)(terminator - expression) >= 96)
        return -1;
    char output[96];
    const size_t expr_len = (size_t)(terminator - expression);
    memcpy(output, expression, expr_len);
    output[expr_len] = '\0';

    const int mrt = fp_returns_struct(hlsl);
    char suffix[512];
    Out so = { suffix, sizeof(suffix), 0u, 1 };
    if (mrt)
        out_lit(&so, "    PSOutput _rsx_out = ");
    else
        out_lit(&so, "    float4 _rsx_out = ");
    out_bytes(&so, output, (u32)expr_len);
    out_lit(&so, ";\n    const float _rsx_alpha_ref = ");
    char ref_text[32];
    const int ref_len = fp_fmt_float_g(ref_text, sizeof(ref_text), ref, 9u);
    if (ref_len < 0 || (u32)ref_len >= sizeof(ref_text))
        return -1;
    out_bytes(&so, ref_text, (u32)ref_len);
    out_lit(&so, ";\n    if (!(");
    if (cmp == 0 || cmp >= 7 || !fp_alpha_cmp_txt[cmp]) {
        out_lit(&so, "false");
    } else {
        if (mrt)
            out_lit(&so, "_rsx_out.t0.a ");
        else
            out_lit(&so, "_rsx_out.a ");
        out_bytes(&so, fp_alpha_cmp_txt[cmp], fp_alpha_cmp_len[cmp]);
        out_lit(&so, " _rsx_alpha_ref");
    }
    out_lit(&so, ")) discard;\n    return _rsx_out;\n}\n");
    out_terminate(&so);
    if (!so.ok)
        return -1;
    const size_t n = (size_t)so.len;
    const size_t prefix = (size_t)(marker - hlsl);
    if (prefix + n + 1 > out_size)
        return -1;
    memcpy(marker, suffix, n + 1);
    return 1;
}

int rsx_fp_apply_alpha_test_buffered(
    char* hlsl, u32 out_size, u32 func)
{
    if (!hlsl || out_size == 0)
        return -1;

    const u32 cmp =
        func >= 0x0200u && func <= 0x0207u ? func - 0x0200u : 7u;
    if (cmp == 7u)
        return 0;

    const size_t hlen = strlen(hlsl);
    char* marker = fp_find_last_return(hlsl, hlen);
    if (!marker)
        return -1;
    char* expression = marker + 11u;
    char* terminator = strstr(expression, ";\n}\n");
    if (!terminator || terminator == expression ||
        (size_t)(terminator - expression) >= 96)
        return -1;
    const size_t expr_len = (size_t)(terminator - expression);
    char output[96];
    memcpy(output, expression, expr_len);
    const int mrt = fp_returns_struct(hlsl);

    const size_t prefix = (size_t)(marker - hlsl);
    Out so = { marker, out_size - (u32)prefix, 0u, 1 };
    if (mrt)
        out_lit(&so, "    PSOutput _rsx_out = ");
    else
        out_lit(&so, "    float4 _rsx_out = ");
    out_bytes(&so, output, (u32)expr_len);
    out_lit(&so, ";\n    const float _rsx_alpha_ref = fp_alpha.x;\n    if (!(");
    if (cmp == 0 || cmp >= 7 || !fp_alpha_cmp_txt[cmp]) {
        out_lit(&so, "false");
    } else {
        if (mrt)
            out_lit(&so, "_rsx_out.t0.a ");
        else
            out_lit(&so, "_rsx_out.a ");
        out_bytes(&so, fp_alpha_cmp_txt[cmp], fp_alpha_cmp_len[cmp]);
        out_lit(&so, " _rsx_alpha_ref");
    }
    out_lit(&so, ")) discard;\n    return _rsx_out;\n}\n");
    out_terminate(&so);
    return so.ok ? 1 : -1;
}

/* --- kept from this tree when adopting the newer decompiler ---------------
 * rsx_d3d12_backend.c calls both of these: extract_consts feeds the per-draw
 * fp_k[] slots, code_hash keys the PSO cache on the ucode rather than the
 * constants. The live-draw engine does not need them, so they are absent
 * upstream in caner's fork. */

/* Walk a program the same way the decompiler does and copy out its inline
 * constants in the SAME order the decompiler assigns fp_k[] indices. The backend
 * calls this per draw, so re-patched constants take effect without recompiling. */
int rsx_fp_extract_consts(const u8* ucode, u32 max_bytes, float* out, int max_out)
{
    if (!ucode || !out) return 0;
    u32 off = 0; int n = 0;
    while (off + 32u <= max_bytes) {
        const fp_raw16 a = fp_read_raw16(ucode + off);
        const fp_raw16 b = fp_read_raw16(ucode + off + 16);
        off += 16u;
        const int is_branch_a = FP_RAW_W2_BRANCH(a.hi) != 0;
        const int has_k_a = !is_branch_a && FP_RAW_HAS_CONST(a);
        if (has_k_a) {
            const fp_words16 cw = fp_sanitize_words16(fp_words16_from_raw(&b));
            if (n < max_out) {
                float* dst = out + n * 4;
                memcpy(dst + 0, &cw.w0, 4);
                memcpy(dst + 1, &cw.w1, 4);
                memcpy(dst + 2, &cw.w2, 4);
                memcpy(dst + 3, &cw.w3, 4);
                n++;
            }
            off += 16u;
            if (FP_RAW_END(a.lo)) return n;
            continue;
        }
        if (FP_RAW_END(a.lo)) return n;
        off += 16u;
        const int is_branch_b = FP_RAW_W2_BRANCH(b.hi) != 0;
        const int has_k_b = !is_branch_b && FP_RAW_HAS_CONST(b);
        if (has_k_b) {
            if (off + 16u <= max_bytes) {
                const fp_raw16 c = fp_read_raw16(ucode + off);
                const fp_words16 cw = fp_sanitize_words16(fp_words16_from_raw(&c));
                if (n < max_out) {
                    float* dst = out + n * 4;
                    memcpy(dst + 0, &cw.w0, 4);
                    memcpy(dst + 1, &cw.w1, 4);
                    memcpy(dst + 2, &cw.w2, 4);
                    memcpy(dst + 3, &cw.w3, 4);
                }
                off += 16u;
            }
            if (n < max_out) n++;
        }
        if (FP_RAW_END(b.lo)) return n;
    }
    while (off + 16u <= max_bytes) {
        const fp_raw16 iw = fp_read_raw16(ucode + off);
        off += 16u;
        const int is_branch = FP_RAW_W2_BRANCH(iw.hi) != 0;
        const int has_k = !is_branch && FP_RAW_HAS_CONST(iw);
        if (has_k) {
            if (off + 16u <= max_bytes) {
                const fp_raw16 c = fp_read_raw16(ucode + off);
                const fp_words16 cw = fp_sanitize_words16(fp_words16_from_raw(&c));
                if (n < max_out) {
                    float* dst = out + n * 4;
                    memcpy(dst + 0, &cw.w0, 4);
                    memcpy(dst + 1, &cw.w1, 4);
                    memcpy(dst + 2, &cw.w2, 4);
                    memcpy(dst + 3, &cw.w3, 4);
                }
                off += 16u;
            }
            if (n < max_out) n++;
        }
        if (FP_RAW_END(iw.lo)) break;
    }
    if (FP_UNLIKELY(s_fp_kdbg < 0)) s_fp_kdbg = fp_env_kdbg();
    if (FP_UNLIKELY(s_fp_kdbg)) fp_diag_extract_consts(n, out);
    return n;
}

/* FNV-1a over a program's INSTRUCTION words only, skipping the inline constant
 * slots. With constants hoisted into fp_k[] the compiled shader does not depend
 * on their values, so including them in the pipeline key made it change every
 * time the title re-patched a constant -- which is exactly what thrashed the
 * cache. */
u32 rsx_fp_code_hash(const u8* ucode, u32 max_bytes)
{
    u32 h = 2166136261u;
    if (!ucode) return h;
    u32 off = 0;
    while (off + 32u <= max_bytes) {
        const fp_raw16 a = fp_read_raw16(ucode + off);
        const fp_raw16 b = fp_read_raw16(ucode + off + 16);
        h = fp_hash32_ptr16(h, ucode + off);
        off += 16u;
        const int ka = (FP_RAW_W2_BRANCH(a.hi) == 0u) && FP_RAW_HAS_CONST(a);
        if (ka) off += 16u;              /* skip the constant, do not hash it */
        if (FP_RAW_END(a.lo)) return h;
        if (ka) continue;
        h = fp_hash32_ptr16(h, ucode + off);
        off += 16u;
        const int kb = (FP_RAW_W2_BRANCH(b.hi) == 0u) && FP_RAW_HAS_CONST(b);
        if (kb) off += 16u;              /* skip the constant, do not hash it */
        if (FP_RAW_END(b.lo)) return h;
    }
    while (off + 16u <= max_bytes) {
        const fp_raw16 iw = fp_read_raw16(ucode + off);
        h = fp_hash32_ptr16(h, ucode + off);
        off += 16u;
        const int is_branch = FP_RAW_W2_BRANCH(iw.hi) != 0;
        const int has_k = !is_branch && FP_RAW_HAS_CONST(iw);
        if (has_k) off += 16u;           /* skip the constant, do not hash it */
        if (FP_RAW_END(iw.lo)) break;
    }
    return h;
}

/* Scale texel-space coordinates to the 0..1 range HLSL sampling expects.
 *
 * An RSX texture whose format carries RSX_TEX_FMT_UNNORM (0x40) is addressed in
 * TEXELS, not normalised units. ps1_netemu composites the PS1 framebuffer with
 * exactly that: format 0xE2 (A1R5G5B5 | UNNORM | LINEAR) over a 1024x512
 * texture, and a quad whose texture coordinates run 1..638 by 2..474 --
 *
 *     [uvdbg] unit=0 ps1fb 1024x512 pitch=2048 fmt=0xE2
 *     [uvdbg]   v0 pos(-1.0 -1.0) tc(1.0000 2.0000)
 *     [uvdbg]   v2 pos(0.8 0.8)   tc(638.0000 474.0000)
 *
 * The bit was only ever masked OUT of the base format so the decoder could
 * recognise A1R5G5B5, and never honoured for addressing. So the sampler was
 * handed coordinates hundreds of times out of range, which under clamp lands on
 * one edge texel for the whole quad -- a flat, uniform result. That is the
 * black screen: the PS1 renders, the composite pass runs, and it samples one
 * corner texel.
 *
 * D3D12 has no unnormalised addressing mode, so the division has to happen in
 * the shader. Doing it as a post-pass over the generated HLSL rather than
 * inside the emitter keeps it beside rsx_fp_apply_alpha_test, which already
 * works this way, and leaves every non-UNNORM program byte-identical.
 *
 * Cube units are skipped: their coordinate is a float3 direction, and
 * RSX_TEX_FMT_UNNORM has no meaning for one.
 */
/* Fast exact %.9g spelling of 1/2^k for power-of-two dimensions whose decimal
 * expansion fits in 9 significant digits in fixed notation; -1 otherwise. */
static inline int fp_fmt_inv_pow2_g9(char* dst, u32 d)
{
    if (d == 0u || (d & (d - 1u)) != 0u)
        return -1;
    u32 k = 0;
    for (u32 x = d; x > 1u; x >>= 1) k++;
    if (k == 0u) {
        dst[0] = '1';
        dst[1] = '\0';
        return 1;
    }
    u64 D = 1;
    for (u32 i = 0; i < k; i++) {
        D *= 5u;
        if (D >= 1000000000ull)
            return -1;
    }
    char* e = fp_emit_scaled_decimal(dst, (u32)D, k);
    if (!e)
        return -1;
    *e = '\0';
    return (int)(e - dst);
}

/* Exact %.9g of 1.0/(double)d for every non-zero u32 d, avoiding snprintf
 * in the per-draw unnorm-texture path. Uses the same exact rounding/emitter
 * helpers as the general finite-float formatter above. */
static int fp_fmt_recip_u32_g9(char* dst, u32 d)
{
    if (!d) return -1;
    const double v = 1.0 / (double)d;
    u64 bits;
    memcpy(&bits, &v, 8u);
    const u32 exp_bits = (u32)((bits >> 52) & 0x7FFu);
    const u64 mant = bits & ((1ull << 52) - 1ull);
    if (exp_bits == 0u || exp_bits == 0x7FFu)
        return -1;
    const u64 sig = mant | (1ull << 52);
    const int e = (int)exp_bits - 1075;
    const int p2 = e + (int)fp_bitlen_u64(sig) - 1;
    int E = fp_log10_floor_approx(p2);
    u64 q = 0;
    int ok = 0;
    for (int iter = 0; iter < 4; iter++) {
        u64 qq;
        if (fp_round_scaled_u64(sig, e, 8 - E, &qq) != 0)
            return -1;
        if (qq >= fp_pow10_u64[9]) { E++; continue; }
        if (qq < fp_pow10_u64[8]) { E--; continue; }
        q = qq;
        ok = 1;
        break;
    }
    if (!ok) return -1;
    return fp_emit_g_from_q(dst, q, 9u, E, 0);
}

FP_COLD_NOINLINE static u32 fp_format_unnorm_scale_slow(
    char* scale, u32 cap, u32 w, u32 h)
{
    const int n = snprintf(scale, cap, " * float2(%.9g, %.9g)",
                           1.0 / (double)w, 1.0 / (double)h);
    if (n <= 0) {
        scale[0] = '\0';
        return 0u;
    }
    return (u32)strlen(scale);
}

int rsx_fp_apply_unnorm_scale(char* hlsl, u32 hlsl_size, u32 unnorm_mask,
                              const u32 dim[][2], u32 cube_mask)
{
    if (!hlsl || !unnorm_mask) return 0;
    int patched = 0;
    u32 used = (u32)strlen(hlsl);

    for (u32 u = 0; u < 16; u++) {
        if (!((unnorm_mask >> u) & 1u)) continue;
        if ((cube_mask >> u) & 1u) continue;
        const u32 w = dim[u][0], h = dim[u][1];
        if (!w || !h) continue;

        /* Both spellings the emitter produces for a 2D unit, built directly
         * (unit numbers are 0..15) instead of through two snprintfs. */
        char needles[2][40];
        char* d = needles[0];
        memcpy(d, "rsx_tex[", 8u);
        d += 8u;
        d = fp_append_u32(d, u);
        memcpy(d, "].Sample(rsx_samp[", sizeof("].Sample(rsx_samp[") - 1u);
        d += sizeof("].Sample(rsx_samp[") - 1u;
        d = fp_append_u32(d, u);
        *d++ = ']';
        *d++ = ',';
        *d = '\0';
        const u32 nlen0 = (u32)(d - needles[0]);

        d = needles[1];
        memcpy(d, "rsx_tex", 7u);
        d += 7u;
        d = fp_append_u32(d, u);
        memcpy(d, ".Sample(rsx_samp[", sizeof(".Sample(rsx_samp[") - 1u);
        d += sizeof(".Sample(rsx_samp[") - 1u;
        d = fp_append_u32(d, u);
        *d++ = ']';
        *d++ = ',';
        *d = '\0';
        const u32 nlen1 = (u32)(d - needles[1]);

        const char* const needle_ptr[2] = { needles[0], needles[1] };
        const u32 needle_len[2] = { nlen0, nlen1 };

        /* The scale suffix is invariant for every sample site of this unit. */
        char scale[80];
        char sw[24], sh[24];
        int lw = fp_fmt_inv_pow2_g9(sw, w);
        int lh = fp_fmt_inv_pow2_g9(sh, h);
        if (FP_UNLIKELY(lw <= 0)) lw = fp_fmt_recip_u32_g9(sw, w);
        if (FP_UNLIKELY(lh <= 0)) lh = fp_fmt_recip_u32_g9(sh, h);
        u32 slen;
        if (lw > 0 && lh > 0) {
            char* s = scale;
            memcpy(s, " * float2(", 10u);
            s += 10u;
            fp_copy_inline(s, sw, (u32)lw);
            s += lw;
            *s++ = ',';
            *s++ = ' ';
            fp_copy_inline(s, sh, (u32)lh);
            s += lh;
            *s++ = ')';
            *s = '\0';
            slen = (u32)(s - scale);
        } else {
            slen = fp_format_unnorm_scale_slow(scale, sizeof(scale), w, h);
        }

        for (int nidx = 0; nidx < 2; nidx++) {
            const char* needle = needle_ptr[nidx];
            const u32 nlen = needle_len[nidx];
            /* Resume after each matched call prefix instead of marking and
             * rewriting the shader: the inserted scale lies past the closing
             * ')' and cannot create another copy of the needle. */
            const char* scan = hlsl;
            for (;;) {
                char* at = strstr((char*)scan, needle);
                if (!at) break;
                /* The '(' of Sample(, then its matching ')'. */
                char* open = at + nlen - 1;   /* the ',' ... step back to '(' */
                while (open > at && *open != '(') open--;
                if (*open != '(') break;
                int depth = 0;
                char* p = open;
                for (; *p; p++) {
                    if (*p == '(') depth++;
                    else if (*p == ')') { depth--; if (!depth) break; }
                }
                if (*p != ')') break;

                if (used + slen + 1 > hlsl_size) return -1;

                memmove(p + slen, p, used - (u32)(p - hlsl) + 1);
                memcpy(p, scale, slen);
                used += slen;
                patched++;
                scan = (const char*)(at + nlen);
            }
        }
    }
    return patched;
}
