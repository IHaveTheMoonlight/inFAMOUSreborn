/* spu_e4E10_vm.h -- Wave 18a / Opt-09: 100% cross-vendor portable bit-exact native kernels
 * for jobmod_0308a0f1346d_e4E10 (inFAMOUS ocean/water FFT wave & normal-map SPU job).
 *
 * Replaces the three hottest compute loops in e4E10:
 *   1. spu_nk_e4E10_4498: 64x32 wave dispersion + phase advance + sin/cos spectrum gen
 *      (vectorized 8-wide AVX2+FMA / 4-wide SSE4.1 with fast-path alias/bounds hoist)
 *   2. spu_nk_e4E10_4810: 64x64 Morton-swizzled normal-map packing
 *      (8-wide AVX2+FMA / 4-wide SSE4.1, 2x2 Morton 64-bit contiguous loads, in-register
 *      vectorized spu_fi with zero stack spills, pblendw + un-swapping byte-swap store)
 *   3. spu_nk_e4E10_8670: Ooura 64x64 2D Inverse Real FFT rdft2d
 *      (split SoA re/im layout, 8-wide AVX2 / 4-wide SSE4.1 batched column & row FFTs,
 *      fused bit-reversal & byte-swapped LS load/store, specialized radix-4/2 butterfly)
 *
 * 100.000% bit-exact under SPU MXCSR (FZ+DAZ+RTZ) for both AVX2+FMA and SSE4.1-only builds.
 */
#ifndef SPU_E4E10_VM_H
#define SPU_E4E10_VM_H

#include <stdint.h>
#include <string.h>
#include <math.h>
#include "spu_native_kernels.h"
#if defined(__AVX2__) || defined(__FMA__)
#include <immintrin.h>
#endif

#if defined(__SSE4_1__)
static inline __attribute__((always_inline)) float e4_rd_f32(const uint8_t* ls, uint32_t addr) {
    uint32_t v = spu_nk_rd32_be(ls, addr);
    float f; memcpy(&f, &v, 4);
    return f;
}

static inline __attribute__((always_inline)) void e4_wr_f32(uint8_t* ls, uint32_t addr, float f) {
    uint32_t v; memcpy(&v, &f, 4);
    v = __builtin_bswap32(v);
    memcpy(ls + (addr & (SPU_LS_MASK & ~3u)), &v, 4);
}

static inline __attribute__((always_inline)) u128 e4_pref_u32(uint32_t v) {
#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD
    return spu__vo(_mm_cvtsi32_si128((int)v));
#else
    return spu_make_preferred_u32(v);
#endif
}

static inline __attribute__((always_inline)) void e4_wr_u32(uint8_t* ls, uint32_t addr, uint32_t v) {
    v = __builtin_bswap32(v);
    memcpy(ls + (addr & (SPU_LS_MASK & ~3u)), &v, 4);
}

static inline __attribute__((always_inline)) float e4_fma(float a, float b, float c) {
#if defined(__FMA__)
    return __builtin_fmaf(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

static inline __attribute__((always_inline)) float e4_fms(float a, float b, float c) {
#if defined(__FMA__)
    return __builtin_fmaf(a, b, -c);
#else
    return fmaf(a, b, -c);
#endif
}

static inline __attribute__((always_inline)) float e4_fnms(float a, float b, float c) {
#if defined(__FMA__)
    return __builtin_fmaf(-a, b, c);
#else
    return fmaf(-a, b, c);
#endif
}

static inline __attribute__((always_inline)) float e4_fi_exact(uint32_t ra, uint32_t rb) {
#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD
    return spu_nk_fi_exact(ra, rb);
#else
    return spu_fi_scalar(ra, rb);
#endif
}

/* Exact 1-lane SPU sqrt(x) matching:
 *   mask = fcgt(x, 0x00800000)
 *   est = frsqest(x); y = fi(x, est)
 *   y1 = fma(fnms(x, y*y, 1.0f), y*0.5f, y)
 *   out = selb(0.0f, y1 * x, mask)
 */
static inline __attribute__((always_inline)) float e4_sqrt_exact(float x) {
    uint32_t xb; memcpy(&xb, &x, 4);
    uint32_t k_min = 0x00800000u;
    float f_min; memcpy(&f_min, &k_min, 4);
    if (__builtin_expect(!(x > f_min), 0)) return 0.0f;
    uint32_t exp = (xb >> 23) & 0xFFu;
    uint32_t rexp = (exp == 0u) ? 0xFFu : (190u - (exp + 1u) / 2u);
    uint32_t est_u = (rexp << 23) | (spu_frsqest_fraction_lut[(xb >> 18) & 0x3Fu] & 0x7FFFFFu);
    float y = e4_fi_exact(xb, est_u);
    float y2 = y * y;
    float half_y = y * 0.5f;
    float err = e4_fnms(x, y2, 1.0f);
    float y1 = e4_fma(err, half_y, y);
    return y1 * x;
}

/* Exact 1-lane SPU frest + fi + 1 NR step for 1.0f / a */
static inline __attribute__((always_inline)) float e4_rcp_exact(float a) {
    uint32_t bits; memcpy(&bits, &a, 4);
    uint32_t sign = bits & 0x80000000u;
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t est_u;
    if (__builtin_expect(exp == 0u, 0)) {
        est_u = sign | 0x7FFFFFFFu;
    } else {
        uint32_t rexp = (exp >= 253u) ? 0u : (253u - exp);
        est_u = sign | (rexp << 23) | (spu_frest_fraction_lut[(bits >> 18) & 0x1Fu] & 0x7FFFFFu);
    }
    float y0 = e4_fi_exact(bits, est_u);
    float err = e4_fnms(y0, a, 1.0f);
    return e4_fma(err, y0, y0);
}

#if defined(__SSE4_1__)
static inline __attribute__((always_inline)) __m128 e4_fma4(__m128 a, __m128 b, __m128 c) {
#if defined(__FMA__)
    return _mm_fmadd_ps(a, b, c);
#else
    float fa[4], fb[4], fc[4], fr[4];
    _mm_storeu_ps(fa, a); _mm_storeu_ps(fb, b); _mm_storeu_ps(fc, c);
    for (int i = 0; i < 4; i++) fr[i] = fmaf(fa[i], fb[i], fc[i]);
    return _mm_loadu_ps(fr);
#endif
}

static inline __attribute__((always_inline)) __m128 e4_fms4(__m128 a, __m128 b, __m128 c) {
#if defined(__FMA__)
    return _mm_fmsub_ps(a, b, c);
#else
    float fa[4], fb[4], fc[4], fr[4];
    _mm_storeu_ps(fa, a); _mm_storeu_ps(fb, b); _mm_storeu_ps(fc, c);
    for (int i = 0; i < 4; i++) fr[i] = fmaf(fa[i], fb[i], -fc[i]);
    return _mm_loadu_ps(fr);
#endif
}

static inline __attribute__((always_inline)) __m128 e4_fnms4(__m128 a, __m128 b, __m128 c) {
#if defined(__FMA__)
    return _mm_fnmadd_ps(a, b, c);
#else
    float fa[4], fb[4], fc[4], fr[4];
    _mm_storeu_ps(fa, a); _mm_storeu_ps(fb, b); _mm_storeu_ps(fc, c);
    for (int i = 0; i < 4; i++) fr[i] = fmaf(-fa[i], fb[i], fc[i]);
    return _mm_loadu_ps(fr);
#endif
}

/* Unchecked 4-lane spu_fi for guaranteed exp in [32, 244] (4810 fast path: len2 >= 1.0f). */
static inline __attribute__((always_inline)) __m128 e4_fi4_pos_unchecked(__m128i ra, __m128i rb, __m128i e) {
    const __m128 base = _mm_castsi128_ps(_mm_and_si128(rb, _mm_set1_epi32((int)0xFFFFFC00u)));
    const __m128 p2   = _mm_castsi128_ps(_mm_slli_epi32(_mm_sub_epi32(e, _mm_set1_epi32(32)), 23));
    const __m128 step = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(rb, _mm_set1_epi32(0x3FF))), p2);
    const __m128 y    = _mm_cvtepi32_ps(_mm_and_si128(ra, _mm_set1_epi32(0x7FFFF)));
    return _mm_sub_ps(base, _mm_mul_ps(step, y));
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
/* Exact branchless 8-lane LUT lookup for spu_frest_fraction_lut (32 entries, idx in 0..31)
 * using 4 vpermps + 3 vblendvps (zero GPR-XMM crossings, zero gather microcode penalty). */
static inline __attribute__((always_inline)) __m256i e4_frest_lut8(__m256i idx) {
    const __m256 t0 = _mm256_loadu_ps((const float*)(const void*)&spu_frest_fraction_lut[0]);
    const __m256 t1 = _mm256_loadu_ps((const float*)(const void*)&spu_frest_fraction_lut[8]);
    const __m256 t2 = _mm256_loadu_ps((const float*)(const void*)&spu_frest_fraction_lut[16]);
    const __m256 t3 = _mm256_loadu_ps((const float*)(const void*)&spu_frest_fraction_lut[24]);
    const __m256 r0 = _mm256_permutevar8x32_ps(t0, idx);
    const __m256 r1 = _mm256_permutevar8x32_ps(t1, idx);
    const __m256 r2 = _mm256_permutevar8x32_ps(t2, idx);
    const __m256 r3 = _mm256_permutevar8x32_ps(t3, idx);
    const __m256 b3 = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28));
    const __m256 b4 = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 27));
    return _mm256_castps_si256(_mm256_blendv_ps(
        _mm256_blendv_ps(r0, r1, b3),
        _mm256_blendv_ps(r2, r3, b3), b4));
}

/* Exact branchless 8-lane LUT lookup for spu_frsqest_fraction_lut (64 entries, idx in 0..63).
 * Clang's memory-folded broadcasts make the 4-table even-lookup + 3 deltas
 * cheaper; GCC rematerializes each scalar delta broadcast (3 uops each), so
 * the 8-table full lookup (7 blends, no corrections/constant broadcasts) is
 * faster there.  Both produce the identical 64-entry table. */
static inline __attribute__((always_inline)) __m256i e4_frsqest_lut8(__m256i idx) {
#if defined(__clang__)
    static const __attribute__((aligned(32))) uint32_t k_even[32] = {
        0x350160, 0x2F993D, 0x2AA523, 0x26190D, 0x21E4F9, 0x1E00E9, 0x1A5CD9, 0x16F8CB,
        0x13CCC0, 0x10CCB3, 0x0E00AA, 0x0B58A1, 0x08D498, 0x067491, 0x043089, 0x020C83,
        0x7FFDF4, 0x7859C8, 0x71559C, 0x6AE57C, 0x64F561, 0x5F7149, 0x5A4D33, 0x55811F,
        0x51050F, 0x4CC8FE, 0x48D0F0, 0x4510E4, 0x4180D7, 0x3E24CC, 0x3AF4C3, 0x37E8BA
    };
    const __m256i idx2 = _mm256_srli_epi32(idx, 1);
    const __m256 r0 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_even[0]),  idx2);
    const __m256 r1 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_even[8]),  idx2);
    const __m256 r2 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_even[16]), idx2);
    const __m256 r3 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_even[24]), idx2);
    const __m256 b3 = _mm256_castsi256_ps(_mm256_slli_epi32(idx2, 28));
    const __m256 b4 = _mm256_castsi256_ps(_mm256_slli_epi32(idx2, 27));
    __m256i res = _mm256_castps_si256(_mm256_blendv_ps(
        _mm256_blendv_ps(r0, r1, b3),
        _mm256_blendv_ps(r2, r3, b3), b4));
    /* Apply the 3 odd-index deltas (1, 33, 35) branchlessly (only fires when odd). */
    const __m256i m1  = _mm256_cmpeq_epi32(idx, _mm256_set1_epi32(1));
    const __m256i m33 = _mm256_cmpeq_epi32(idx, _mm256_set1_epi32(33));
    const __m256i m35 = _mm256_cmpeq_epi32(idx, _mm256_set1_epi32(35));
    res = _mm256_xor_si256(res, _mm256_and_si256(m1,  _mm256_set1_epi32(0x350160 ^ 0x34E954)));
    res = _mm256_xor_si256(res, _mm256_and_si256(m33, _mm256_set1_epi32(0x7FFDF4 ^ 0x7FD1DE)));
    res = _mm256_xor_si256(res, _mm256_and_si256(m35, _mm256_set1_epi32(0x7859C8 ^ 0x783DBA)));
    return res;
#else
    static const __attribute__((aligned(32))) uint32_t k_lut[64] = {
        0x350160, 0x34E954, 0x2F993D, 0x2F993D, 0x2AA523, 0x2AA523, 0x26190D, 0x26190D,
        0x21E4F9, 0x21E4F9, 0x1E00E9, 0x1E00E9, 0x1A5CD9, 0x1A5CD9, 0x16F8CB, 0x16F8CB,
        0x13CCC0, 0x13CCC0, 0x10CCB3, 0x10CCB3, 0x0E00AA, 0x0E00AA, 0x0B58A1, 0x0B58A1,
        0x08D498, 0x08D498, 0x067491, 0x067491, 0x043089, 0x043089, 0x020C83, 0x020C83,
        0x7FFDF4, 0x7FD1DE, 0x7859C8, 0x783DBA, 0x71559C, 0x71559C, 0x6AE57C, 0x6AE57C,
        0x64F561, 0x64F561, 0x5F7149, 0x5F7149, 0x5A4D33, 0x5A4D33, 0x55811F, 0x55811F,
        0x51050F, 0x51050F, 0x4CC8FE, 0x4CC8FE, 0x48D0F0, 0x48D0F0, 0x4510E4, 0x4510E4,
        0x4180D7, 0x4180D7, 0x3E24CC, 0x3E24CC, 0x3AF4C3, 0x3AF4C3, 0x37E8BA, 0x37E8BA
    };
    const __m256 r0 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[0]),  idx);
    const __m256 r1 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[8]),  idx);
    const __m256 r2 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[16]), idx);
    const __m256 r3 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[24]), idx);
    const __m256 r4 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[32]), idx);
    const __m256 r5 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[40]), idx);
    const __m256 r6 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[48]), idx);
    const __m256 r7 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[56]), idx);
    const __m256 m3 = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28));
    const __m256 m4 = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 27));
    const __m256 m5 = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 26));
    const __m256 a0 = _mm256_blendv_ps(r0, r1, m3);
    const __m256 a1 = _mm256_blendv_ps(r2, r3, m3);
    const __m256 a2 = _mm256_blendv_ps(r4, r5, m3);
    const __m256 a3 = _mm256_blendv_ps(r6, r7, m3);
    const __m256 b0 = _mm256_blendv_ps(a0, a1, m4);
    const __m256 b1 = _mm256_blendv_ps(a2, a3, m4);
    return _mm256_castps_si256(_mm256_blendv_ps(b0, b1, m5));
#endif
}

/* 4810 helper: load 32 contiguous bytes (four 8-byte = two-float chunks) from
 * each of four row pointers, byte-swap, and transpose the four 64-bit chunks
 * so out[k] holds the 8 consecutive pixels for y-offset 8*k across the 4 rows.
 * Equivalent to four per-chunk loadl/unpack/insert/bswap sequences, but uses
 * 4 YMM loads + 8 lane shuffles instead of 16 loads + 8 inserts. */
static inline __attribute__((always_inline)) void e4_4810_ld4x4(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const uint8_t* __restrict r2, const uint8_t* __restrict r3,
    uint32_t yoff, __m256i bsw, __m256* out0, __m256* out1, __m256* out2, __m256* out3)
{
    const __m256i a0 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(r0 + yoff)), bsw);
    const __m256i a1 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(r1 + yoff)), bsw);
    const __m256i a2 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(r2 + yoff)), bsw);
    const __m256i a3 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(r3 + yoff)), bsw);
    const __m256i t0 = _mm256_unpacklo_epi64(a0, a1);
    const __m256i t1 = _mm256_unpackhi_epi64(a0, a1);
    const __m256i t2 = _mm256_unpacklo_epi64(a2, a3);
    const __m256i t3 = _mm256_unpackhi_epi64(a2, a3);
    *out0 = _mm256_castsi256_ps(_mm256_permute2x128_si256(t0, t2, 0x20));
    *out1 = _mm256_castsi256_ps(_mm256_permute2x128_si256(t1, t3, 0x20));
    *out2 = _mm256_castsi256_ps(_mm256_permute2x128_si256(t0, t2, 0x31));
    *out3 = _mm256_castsi256_ps(_mm256_permute2x128_si256(t1, t3, 0x31));
}

/* Unchecked 8-lane spu_fi for guaranteed exp in [32, 244] (4810 fast path: len2 >= 1.0f). */
static inline __attribute__((always_inline)) __m256 e4_fi8_pos_unchecked(__m256i ra, __m256i rb, __m256i e) {
    const __m256 base = _mm256_castsi256_ps(_mm256_and_si256(rb, _mm256_set1_epi32((int)0xFFFFFC00u)));
    const __m256 p2   = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(32)), 23));
    const __m256 step = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(rb, _mm256_set1_epi32(0x3FF))), p2);
    const __m256 y    = _mm256_cvtepi32_ps(_mm256_and_si256(ra, _mm256_set1_epi32(0x7FFFF)));
    return _mm256_sub_ps(base, _mm256_mul_ps(step, y));
}
#endif

/* Cold exact angle wrap matching e4E10::00008C20 -> 00008B80 -> 00008C64.
 * Note: intentionally omit __attribute__((cold)) -- GCC 15 propagates coldness
 * into the caller's hot vector loop (2.3x regression on Zen 2). */
static __attribute__((noinline)) float e4_wrap_angle_8C20(float a) {
    u128 pi = spu_iohl(spu_ilhu(0x4049), 0x0FDA);
    u128 two_pi = spu_iohl(spu_ilhu(0x40C9), 0x0FDA);
    u128 in; in._f32[0] = a; in._f32[1] = a; in._f32[2] = a; in._f32[3] = a;
    u128 x = spu_fa(in, pi);
    u128 g12 = two_pi;
    u128 g38 = spu_ilhu(0x3F80);
    u128 g6  = spu_il(0);
    u128 g13 = spu_ilhu(0x8000);
    u128 g37 = spu_frest(g12);
    u128 g36 = spu_ori(g38, 1);
    u128 g5  = spu_il(0);
    u128 g17 = spu_andc(x, g13);
    u128 g23 = spu_andc(g12, g13);
    u128 g35 = spu_fi(g12, g37);
    u128 g34 = spu_ilhu(0x7F80);
    u128 g24 = spu_fa(g17, g17);
    u128 g31 = spu_ilhu(0x4980);
    u128 g29 = spu_fcmgt(g34, x);
    u128 g33 = spu_fm(x, g35);
    u128 g32 = spu_fnms(g12, g35, g36);
    u128 g8  = spu_fma(g32, g33, g33);
    u128 g30 = spu_andc(g8, g13);
    u128 g28 = spu_fcmgt(g31, g8);
    u128 g27 = spu_cflts(g30, 173);
    u128 g10 = spu_and(g28, g29);
    u128 g19 = spu_csflt(g27, 155);
    u128 g26 = spu_ai(g27, 1);
    u128 g25 = spu_ai(g27, -1);
    u128 g15 = spu_csflt(g26, 155);
    u128 g21 = spu_csflt(g25, 155);
    u128 g22 = spu_fnms(g19, g23, g24);
    u128 g18 = spu_fnms(g15, g23, g24);
    u128 g20 = spu_fcgt(g17, g22);
    u128 g16 = spu_selb(g19, g21, g20);
    u128 g14 = spu_fcgt(g17, g18);
    u128 g11 = spu_selb(g15, g16, g14);
    u128 g9  = spu_selb(g11, g8, g13);
    u128 g7  = spu_fnms(g9, g12, x);
    u128 r3  = spu_selb(g6, g7, g10);
    u128 r4  = spu_fa(r3, two_pi);
    u128 r2  = spu_fcgt(g5, r3);
    r3 = spu_selb(r3, r4, r2);
    u128 out = spu_fs(r3, pi);
    return out._f32[0];
}

/* ============================================================================
 * Kernel 1: e4E10::00004498 -> 000044B8 (64x32 wave dispersion + spectrum)
 * Invoked at entry of 000044B8 when r90 == 0 && r87 == 0.
 * Returns 1 on completion (caller jumps past the r90!=64 branch to post-loop),
 * or 0 to fall back to lifted code.
 * ============================================================================ */
static __attribute__((noinline)) int spu_nk_e4E10_4498(spu_context* ctx) {
    const uint32_t r90 = ctx->gpr[90]._u32[0];
    const uint32_t r87 = ctx->gpr[87]._u32[0];
    if (__builtin_expect((r90 | r87) != 0u, 0)) return 0;

    uint8_t* __restrict ls = ctx->ls;
    const uint32_t r94 = ctx->gpr[94]._u32[0] & SPU_LS_MASK;
    const uint32_t r88 = ctx->gpr[88]._u32[0] & SPU_LS_MASK;
    const float dt = ctx->gpr[91]._f32[0];

    if (__builtin_expect(((r94 | r88) & 3u) != 0u, 0)) return 0;
    if (__builtin_expect(r94 + 0x4000u > SPU_LS_SIZE || r88 + 0x200u > SPU_LS_SIZE, 0)) return 0;

    float k_scale, k_pi, k_npi, k_2_pi, k_pi_2_hi, k_pi_2_lo;
    float c_c3, c_c2, c_c1, c_s3, c_s2, c_s1;
    {
        uint32_t u_ks = 0x3BCDE32Cu, u_pi = 0x40490FDAu, u_npi = 0xC0490FDAu;
        uint32_t u_2p = 0x3F22F983u, u_ph = 0x3FC90FD9u, u_pl = 0x33A22168u;
        uint32_t u_c3 = 0xBAB24992u, u_c2 = 0x3D2AA035u, u_c1 = 0xBEFFFFDFu;
        uint32_t u_s3 = 0xB94C8C6Du, u_s2 = 0x3C088342u, u_s1 = 0xBE2AAAA1u;
        memcpy(&k_scale, &u_ks, 4); memcpy(&k_pi, &u_pi, 4); memcpy(&k_npi, &u_npi, 4);
        memcpy(&k_2_pi, &u_2p, 4); memcpy(&k_pi_2_hi, &u_ph, 4); memcpy(&k_pi_2_lo, &u_pl, 4);
        memcpy(&c_c3, &u_c3, 4); memcpy(&c_c2, &u_c2, 4); memcpy(&c_c1, &u_c1, 4);
        memcpy(&c_s3, &u_s3, 4); memcpy(&c_s2, &u_s2, 4); memcpy(&c_s1, &u_s1, 4);
    }

    static int s_e4_tab_init = 0;
    static __attribute__((aligned(32))) float s_e4_kx[32];
    static __attribute__((aligned(32))) float s_e4_ky[64];
    static __attribute__((aligned(32))) float s_e4_omega[64][32];
    if (__builtin_expect(__atomic_load_n(&s_e4_tab_init, __ATOMIC_ACQUIRE) == 0, 0)) {
        volatile float v_ks = k_scale;
        const float ks = v_ks;
        for (uint32_t col = 0; col < 32u; col++) {
            s_e4_kx[col] = (float)col * ks;
        }
        for (uint32_t row = 0; row < 64u; row++) {
            const float ky = (float)(row > 31u ? (int32_t)row - 64 : (int32_t)row) * ks;
            s_e4_ky[row] = ky;
            for (uint32_t col = 0; col < 32u; col++) {
                const float kx = s_e4_kx[col];
                const float kx2 = kx * kx;
                const float k2 = e4_fma(ky, ky, kx2);
                const float k = e4_sqrt_exact(k2);
                const float sqrt_k = e4_sqrt_exact(k);
                const float alt = (float)((row + col) & 1u) - 0.5f;
                s_e4_omega[row][col] = (sqrt_k * 50.0f) * alt;
            }
        }
        __atomic_store_n(&s_e4_tab_init, 1, __ATOMIC_RELEASE);
    }

#if defined(__AVX2__) && defined(__FMA__)
    const __m256 v_dt    = _mm256_set1_ps(dt);
    const __m256 v_pi    = _mm256_set1_ps(k_pi);
    const __m256 v_2_pi  = _mm256_set1_ps(k_2_pi);
    const __m256 v_half  = _mm256_set1_ps(0.5f);
    const __m256 v_nhalf = _mm256_set1_ps(-0.5f);
    const __m256 v_nph   = _mm256_set1_ps(-k_pi_2_hi);
    const __m256 v_npl   = _mm256_set1_ps(-k_pi_2_lo);
    const __m256 v_one   = _mm256_set1_ps(1.0f);
    const __m256 v_c3    = _mm256_set1_ps(c_c3);
    const __m256 v_c2    = _mm256_set1_ps(c_c2);
    const __m256 v_c1    = _mm256_set1_ps(c_c1);
    const __m256 v_s3    = _mm256_set1_ps(c_s3);
    const __m256 v_s2    = _mm256_set1_ps(c_s2);
    const __m256 v_s1    = _mm256_set1_ps(c_s1);
    const __m256 v_sign  = _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u));
    const __m256i v_bswap = _mm256_setr_epi8(
        3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
        3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
#elif defined(__SSE4_1__)
    const __m128 v_dt    = _mm_set1_ps(dt);
    const __m128 v_pi    = _mm_set1_ps(k_pi);
    const __m128 v_2_pi  = _mm_set1_ps(k_2_pi);
    const __m128 v_half  = _mm_set1_ps(0.5f);
    const __m128 v_nhalf = _mm_set1_ps(-0.5f);
    const __m128 v_nph   = _mm_set1_ps(-k_pi_2_hi);
    const __m128 v_npl   = _mm_set1_ps(-k_pi_2_lo);
    const __m128 v_one   = _mm_set1_ps(1.0f);
    const __m128 v_c3    = _mm_set1_ps(c_c3);
    const __m128 v_c2    = _mm_set1_ps(c_c2);
    const __m128 v_c1    = _mm_set1_ps(c_c1);
    const __m128 v_s3    = _mm_set1_ps(c_s3);
    const __m128 v_s2    = _mm_set1_ps(c_s2);
    const __m128 v_s1    = _mm_set1_ps(c_s1);
    const __m128 v_sign  = _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u));
    const __m128i v_bswap = spu_nk_bswap32_mask();
#endif

    for (uint32_t row = 0; row < 64u; row++) {
        const float ky = s_e4_ky[row];
        /* r88+0x200 <= SPU_LS_SIZE and r88 is 4-aligned, so both pointer
         * tables are in-bounds and 4-aligned: skip the LS mask on the read. */
        const uint32_t ptr_x = spu_nk_rd32_be_raw(ls, r88 + (row << 2)) & SPU_LS_MASK;
        const uint32_t ptr_y = spu_nk_rd32_be_raw(ls, r88 + 0x100u + (row << 2)) & SPU_LS_MASK;
        const uint32_t phase_row = r94 + (row << 7);
        const uint32_t amp_row   = phase_row + 0x2000u;

#if defined(__AVX2__) && defined(__FMA__)
        const int row_fast =
            ptr_x + 256u <= SPU_LS_SIZE && ptr_y + 256u <= SPU_LS_SIZE &&
            (ptr_x + 256u <= phase_row || ptr_x >= phase_row + 128u) &&
            (ptr_y + 256u <= phase_row || ptr_y >= phase_row + 128u) &&
            (ptr_x + 256u <= amp_row   || ptr_x >= amp_row + 128u) &&
            (ptr_y + 256u <= amp_row   || ptr_y >= amp_row + 128u) &&
            (ptr_x + 256u <= ptr_y     || ptr_y + 256u <= ptr_x);
        if (__builtin_expect(row_fast, 1)) {
            const __m256 v_ky = _mm256_set1_ps(ky);
            _mm_prefetch((const char*)(ls + ptr_x + 0u),   _MM_HINT_T0);
            _mm_prefetch((const char*)(ls + ptr_x + 64u),  _MM_HINT_T0);
            _mm_prefetch((const char*)(ls + ptr_x + 128u), _MM_HINT_T0);
            _mm_prefetch((const char*)(ls + ptr_x + 192u), _MM_HINT_T0);
            _mm_prefetch((const char*)(ls + ptr_y + 0u),   _MM_HINT_T0);
            _mm_prefetch((const char*)(ls + ptr_y + 64u),  _MM_HINT_T0);
            _mm_prefetch((const char*)(ls + ptr_y + 128u), _MM_HINT_T0);
            _mm_prefetch((const char*)(ls + ptr_y + 192u), _MM_HINT_T0);
            for (uint32_t col = 0; col < 32u; col += 8u) {
                const uint32_t p_off = phase_row + (col << 2);
                const uint32_t a_off = amp_row   + (col << 2);
                const __m256 v_om  = _mm256_load_ps(&s_e4_omega[row][col]);
                const __m256 v_kx  = _mm256_load_ps(&s_e4_kx[col]);
                const __m256 v_old = _mm256_castsi256_ps(_mm256_shuffle_epi8(
                    _mm256_loadu_si256((const __m256i*)(ls + p_off)), v_bswap));
                const __m256 v_amp = _mm256_castsi256_ps(_mm256_shuffle_epi8(
                    _mm256_loadu_si256((const __m256i*)(ls + a_off)), v_bswap));
                __m256 v_ph = _mm256_fmadd_ps(v_dt, v_om, v_old);
                /* |ph| > pi is exactly (ph < -pi || ph > pi) for every
                 * float pattern (NaN compares false in both forms). */
                const __m256 v_oob = _mm256_cmp_ps(
                    _mm256_andnot_ps(v_sign, v_ph), v_pi, _CMP_GT_OQ);
                const int oob_m = _mm256_movemask_ps(v_oob);
                if (__builtin_expect(oob_m != 0, 0)) {
                    float phs[8];
                    _mm256_storeu_ps(phs, v_ph);
                    for (int m = oob_m; m != 0; m &= m - 1) {
                        int k = __builtin_ctz((unsigned)m);
                        phs[k] = e4_wrap_angle_8C20(phs[k]);
                    }
                    v_ph = _mm256_loadu_ps(phs);
                }
                _mm256_storeu_si256((__m256i*)(ls + p_off),
                    _mm256_shuffle_epi8(_mm256_castps_si256(v_ph), v_bswap));

                const __m256 v_sc = _mm256_mul_ps(v_ph, v_2_pi);
                const __m256 v_bi = _mm256_add_ps(v_sc, _mm256_blendv_ps(v_half, v_nhalf, v_sc));
                const __m256i v_q = _mm256_cvttps_epi32(v_bi);
                const __m256 v_fq = _mm256_cvtepi32_ps(v_q);
                const __m256 v_x  = _mm256_fmadd_ps(v_fq, v_npl, _mm256_fmadd_ps(v_fq, v_nph, v_ph));
                const __m256 v_x2 = _mm256_mul_ps(v_x, v_x);
                const __m256 v_x3 = _mm256_mul_ps(v_x2, v_x);
                const __m256 v_pc = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(v_x2, v_c3, v_c2), v_x2, v_c1), v_x2, v_one);
                const __m256 v_ps = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(v_x2, v_s3, v_s2), v_x2, v_s1), v_x3, v_x);

                const __m256 v_ms = _mm256_castsi256_ps(_mm256_slli_epi32(v_q, 31));
                const __m256 v_ss = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(v_q, 30)), v_sign);
                const __m256 v_cs = _mm256_xor_ps(v_ss, v_ms);
                const __m256 v_s  = _mm256_xor_ps(_mm256_blendv_ps(v_ps, v_pc, v_ms), v_ss);
                const __m256 v_c  = _mm256_xor_ps(_mm256_blendv_ps(v_pc, v_ps, v_ms), v_cs);

                const __m256 v_as  = _mm256_mul_ps(v_amp, v_s);
                const __m256 v_nac = _mm256_xor_ps(_mm256_mul_ps(v_amp, v_c), v_sign);

                const __m256 xr = _mm256_mul_ps(v_as, v_ky);
                const __m256 xi = _mm256_mul_ps(v_ky, v_nac);
                const __m256 xlo = _mm256_unpacklo_ps(xr, xi);
                const __m256 xhi = _mm256_unpackhi_ps(xr, xi);
                const uint32_t off8 = col << 3;
                _mm256_storeu_si256((__m256i*)(ls + ptr_x + off8),
                    _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_permute2f128_ps(xlo, xhi, 0x20)), v_bswap));
                _mm256_storeu_si256((__m256i*)(ls + ptr_x + off8 + 32u),
                    _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_permute2f128_ps(xlo, xhi, 0x31)), v_bswap));

                const __m256 yr = _mm256_mul_ps(v_as, v_kx);
                const __m256 yi = _mm256_mul_ps(v_kx, v_nac);
                const __m256 ylo = _mm256_unpacklo_ps(yr, yi);
                const __m256 yhi = _mm256_unpackhi_ps(yr, yi);
                _mm256_storeu_si256((__m256i*)(ls + ptr_y + off8),
                    _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_permute2f128_ps(ylo, yhi, 0x20)), v_bswap));
                _mm256_storeu_si256((__m256i*)(ls + ptr_y + off8 + 32u),
                    _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_permute2f128_ps(ylo, yhi, 0x31)), v_bswap));
            }
            continue;
        }
#elif defined(__SSE4_1__)
        const int row_fast =
            ptr_x + 256u <= SPU_LS_SIZE && ptr_y + 256u <= SPU_LS_SIZE &&
            (ptr_x + 256u <= phase_row || ptr_x >= phase_row + 128u) &&
            (ptr_y + 256u <= phase_row || ptr_y >= phase_row + 128u) &&
            (ptr_x + 256u <= amp_row   || ptr_x >= amp_row + 128u) &&
            (ptr_y + 256u <= amp_row   || ptr_y >= amp_row + 128u) &&
            (ptr_x + 256u <= ptr_y     || ptr_y + 256u <= ptr_x);
        if (__builtin_expect(row_fast, 1)) {
            const __m128 v_ky = _mm_set1_ps(ky);
            for (uint32_t col = 0; col < 32u; col += 4u) {
                const uint32_t p_off = phase_row + (col << 2);
                const uint32_t a_off = amp_row   + (col << 2);
                const __m128 v_om  = _mm_load_ps(&s_e4_omega[row][col]);
                const __m128 v_kx  = _mm_load_ps(&s_e4_kx[col]);
                const __m128 v_old = _mm_castsi128_ps(_mm_shuffle_epi8(
                    _mm_loadu_si128((const __m128i*)(ls + p_off)), v_bswap));
                const __m128 v_amp = _mm_castsi128_ps(_mm_shuffle_epi8(
                    _mm_loadu_si128((const __m128i*)(ls + a_off)), v_bswap));
                __m128 v_ph = e4_fma4(v_dt, v_om, v_old);
                const __m128 v_oob = _mm_cmpgt_ps(
                    _mm_andnot_ps(v_sign, v_ph), v_pi);
                const int oob_m = _mm_movemask_ps(v_oob);
                if (__builtin_expect(oob_m != 0, 0)) {
                    float phs[4];
                    _mm_storeu_ps(phs, v_ph);
                    for (int m = oob_m; m != 0; m &= m - 1) {
                        int k = __builtin_ctz((unsigned)m);
                        phs[k] = e4_wrap_angle_8C20(phs[k]);
                    }
                    v_ph = _mm_loadu_ps(phs);
                }
                _mm_storeu_si128((__m128i*)(ls + p_off),
                    _mm_shuffle_epi8(_mm_castps_si128(v_ph), v_bswap));

                const __m128 v_sc = _mm_mul_ps(v_ph, v_2_pi);
                const __m128 v_bi = _mm_add_ps(v_sc, _mm_blendv_ps(v_half, v_nhalf, v_sc));
                const __m128i v_q = _mm_cvttps_epi32(v_bi);
                const __m128 v_fq = _mm_cvtepi32_ps(v_q);
                const __m128 v_x  = e4_fma4(v_fq, v_npl, e4_fma4(v_fq, v_nph, v_ph));
                const __m128 v_x2 = _mm_mul_ps(v_x, v_x);
                const __m128 v_x3 = _mm_mul_ps(v_x2, v_x);
                const __m128 v_pc = e4_fma4(e4_fma4(e4_fma4(v_x2, v_c3, v_c2), v_x2, v_c1), v_x2, v_one);
                const __m128 v_ps = e4_fma4(e4_fma4(e4_fma4(v_x2, v_s3, v_s2), v_x2, v_s1), v_x3, v_x);

                const __m128 v_ms = _mm_castsi128_ps(_mm_slli_epi32(v_q, 31));
                const __m128 v_ss = _mm_and_ps(_mm_castsi128_ps(_mm_slli_epi32(v_q, 30)), v_sign);
                const __m128 v_cs = _mm_xor_ps(v_ss, v_ms);
                const __m128 v_s  = _mm_xor_ps(_mm_blendv_ps(v_ps, v_pc, v_ms), v_ss);
                const __m128 v_c  = _mm_xor_ps(_mm_blendv_ps(v_pc, v_ps, v_ms), v_cs);

                const __m128 v_as  = _mm_mul_ps(v_amp, v_s);
                const __m128 v_nac = _mm_xor_ps(_mm_mul_ps(v_amp, v_c), v_sign);

                const __m128 xr = _mm_mul_ps(v_as, v_ky);
                const __m128 xi = _mm_mul_ps(v_ky, v_nac);
                const uint32_t off8 = col << 3;
                _mm_storeu_si128((__m128i*)(ls + ptr_x + off8),
                    _mm_shuffle_epi8(_mm_castps_si128(_mm_unpacklo_ps(xr, xi)), v_bswap));
                _mm_storeu_si128((__m128i*)(ls + ptr_x + off8 + 16u),
                    _mm_shuffle_epi8(_mm_castps_si128(_mm_unpackhi_ps(xr, xi)), v_bswap));

                const __m128 yr = _mm_mul_ps(v_as, v_kx);
                const __m128 yi = _mm_mul_ps(v_kx, v_nac);
                _mm_storeu_si128((__m128i*)(ls + ptr_y + off8),
                    _mm_shuffle_epi8(_mm_castps_si128(_mm_unpacklo_ps(yr, yi)), v_bswap));
                _mm_storeu_si128((__m128i*)(ls + ptr_y + off8 + 16u),
                    _mm_shuffle_epi8(_mm_castps_si128(_mm_unpackhi_ps(yr, yi)), v_bswap));
            }
            continue;
        }
#endif

        for (uint32_t col = 0; col < 32u; col++) {
            const float kx = s_e4_kx[col];
            const float omega = s_e4_omega[row][col];

            const uint32_t p_addr = phase_row + (col << 2);
            const float old_phase = e4_rd_f32(ls, p_addr);
            const float amp       = e4_rd_f32(ls, amp_row + (col << 2));
            float phase = e4_fma(dt, omega, old_phase);
            if (__builtin_expect(phase < k_npi || phase > k_pi, 0)) {
                phase = e4_wrap_angle_8C20(phase);
            }
            e4_wr_f32(ls, p_addr, phase);

            const float scaled = phase * k_2_pi;
            uint32_t sb; memcpy(&sb, &scaled, 4);
            const float biased = scaled + ((sb & 0x80000000u) ? -0.5f : 0.5f);
            const int32_t q = (int32_t)biased;
            const float fq = (float)q;
            const float x = e4_fma(-fq, k_pi_2_lo, e4_fma(-fq, k_pi_2_hi, phase));
            const float x2 = x * x;
            const float x3 = x2 * x;
            const float pc = e4_fma(e4_fma(e4_fma(x2, c_c3, c_c2), x2, c_c1), x2, 1.0f);
            const float ps = e4_fma(e4_fma(e4_fma(x2, c_s3, c_s2), x2, c_s1), x3, x);
            const uint32_t q0 = (uint32_t)q & 3u;
            const uint32_t q1 = (q0 + 1u) & 3u;
            float s = ((q0 & 1u) == 0u) ? ps : pc;
            if (q0 & 2u) s = -s;
            float c = ((q1 & 1u) == 0u) ? ps : pc;
            if (q1 & 2u) c = -c;

            const float a_s = amp * s;
            const float a_c = amp * c;
            uint32_t neg_ac_u; memcpy(&neg_ac_u, &a_c, 4); neg_ac_u ^= 0x80000000u;
            float neg_ac; memcpy(&neg_ac, &neg_ac_u, 4);

            const uint32_t off8 = col << 3;
            e4_wr_f32(ls, ptr_x + off8,      a_s * ky);
            e4_wr_f32(ls, ptr_x + off8 + 4u, ky * neg_ac);
            e4_wr_f32(ls, ptr_y + off8,      a_s * kx);
            e4_wr_f32(ls, ptr_y + off8 + 4u, kx * neg_ac);
        }
    }

    ctx->gpr[89] = spu_il(4);
    ctx->gpr[90] = spu_il(64);
    ctx->gpr[88] = e4_pref_u32(r88 + 256u);
    return 1;
}

/* Scalar fallback for 1 pixel in 4810 (used only on extreme overflow/NaN/wrap). */
static __attribute__((noinline, cold)) void e4_4810_scalar_px(
    uint8_t* __restrict ls, uint32_t p1_base, uint32_t p2_base,
    uint32_t off4, float dx, float dy) {
    const float k_32767 = 32767.0f;
    const float k_32768 = 32768.0f;
    const float t0 = e4_fma(dx, dx, 1.0f);
    const float len2 = e4_fma(dy, dy, t0);
    const float len = e4_sqrt_exact(len2);
    const float inv_len = e4_rcp_exact(len);
    uint32_t ndy_u; memcpy(&ndy_u, &dy, 4); ndy_u ^= 0x80000000u;
    uint32_t ndx_u; memcpy(&ndx_u, &dx, 4); ndx_u ^= 0x80000000u;
    float ndy, ndx; memcpy(&ndy, &ndy_u, 4); memcpy(&ndx, &ndx_u, 4);
    const float fx = e4_fma(inv_len * ndy, k_32767, k_32768);
    const float fy = e4_fma(inv_len * ndx, k_32767, k_32768);
    const uint32_t ux = !(fx > 0.0f) ? 0u : (fx >= 4294967296.0f ? 0xFFFFFFFFu : (uint32_t)fx);
    const uint32_t uy = !(fy > 0.0f) ? 0u : (fy >= 4294967296.0f ? 0xFFFFFFFFu : (uint32_t)fy);
    const uint32_t packed = ((ux & 0xFFFFu) << 16) | (uy & 0xFFFFu);
    e4_wr_u32(ls, p1_base + off4, packed);
    e4_wr_u32(ls, p2_base + off4, packed);
}

static __attribute__((noinline, cold)) void e4_4810_fallback_batch(
    uint8_t* __restrict ls, const uint32_t* ptr_dx, const uint32_t* ptr_dy,
    uint32_t p1_base, uint32_t p2_base, uint32_t idx, uint32_t xb, uint32_t yb4, uint32_t n) {
    static const uint8_t k_dx[8] = {0,1,0,1,2,3,2,3};
    static const uint8_t k_dy[8] = {0,0,1,1,0,0,1,1};
    for (uint32_t k = 0; k < n; k++) {
        const float dx = e4_rd_f32(ls, ptr_dx[xb + k_dx[k]] + yb4 + ((uint32_t)k_dy[k] << 2));
        const float dy = e4_rd_f32(ls, ptr_dy[xb + k_dx[k]] + yb4 + ((uint32_t)k_dy[k] << 2));
        e4_4810_scalar_px(ls, p1_base, p2_base, (idx + k) << 2, dx, dy);
    }
}

/* ============================================================================
 * Kernel 2: e4E10::00004810 -> 00004830 -> 00004844 (64x64 Morton normal map)
 * Invoked at entry of 00004844 when r25 == 0 && r23 == 0.
 * Returns 1 on completion (caller jumps past the r25!=4096 branch to post-loop),
 * or 0 to fall back to lifted code.
 * ============================================================================ */
static __attribute__((noinline)) int spu_nk_e4E10_4810(spu_context* ctx) {
    const uint32_t r25 = ctx->gpr[25]._u32[0];
    const uint32_t r23 = ctx->gpr[23]._u32[0];
    if (__builtin_expect((r25 | r23) != 0u, 0)) return 0;

    uint8_t* __restrict ls = ctx->ls;
    const uint32_t r92 = ctx->gpr[92]._u32[0] & SPU_LS_MASK;
    const uint32_t r24 = ctx->gpr[24]._u32[0] & SPU_LS_MASK;
    const uint32_t p1_base = (r92 + 0x82E8u) & SPU_LS_MASK;
    const uint32_t p2_base = r24;

    if (__builtin_expect(((r92 | r24) & 3u) != 0u, 0)) return 0;
    if (__builtin_expect(p1_base + 16384u > SPU_LS_SIZE || p2_base + 16384u > SPU_LS_SIZE, 0)) return 0;

    static const uint8_t k_m_even[64] = {
        0,1,0,1,2,3,2,3, 0,1,0,1,2,3,2,3, 4,5,4,5,6,7,6,7, 4,5,4,5,6,7,6,7,
        0,1,0,1,2,3,2,3, 0,1,0,1,2,3,2,3, 4,5,4,5,6,7,6,7, 4,5,4,5,6,7,6,7
    };
    static const uint8_t k_m_odd[64] = {
        0,0,1,1,0,0,1,1, 2,2,3,3,2,2,3,3, 0,0,1,1,0,0,1,1, 2,2,3,3,2,2,3,3,
        4,4,5,5,4,4,5,5, 6,6,7,7,6,6,7,7, 4,4,5,5,4,4,5,5, 6,6,7,7,6,6,7,7
    };

    /* Hoist the 64 row pointers and check bounds once (zero masking in hot loop).
     * The 512-byte pointer-table window is contiguous when r92+0x8200 does not
     * wrap LS, which lets the AVX2/SSE4.1 paths bswap+mask 4/8 rows at a time. */
    __attribute__((aligned(32))) uint32_t ptr_dx[64], ptr_dy[64];
    int ptrs_safe = 1;
    if (__builtin_expect(r92 + 0x8200u <= SPU_LS_SIZE, 1)) {
#if defined(__AVX2__) && defined(__FMA__)
        const __m256i bsw = _mm256_setr_epi8(
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m256i lsm = _mm256_set1_epi32((int)SPU_LS_MASK);
        const __m256i maxm = _mm256_set1_epi32((int)(SPU_LS_SIZE - 256u));
        __m256i bad = _mm256_setzero_si256();
        const uint8_t* px = ls + r92 + 0x8000u;
        const uint8_t* py = ls + r92 + 0x8100u;
        for (uint32_t i = 0; i < 64u; i += 8u) {
            const __m256i vx = _mm256_and_si256(_mm256_shuffle_epi8(
                _mm256_loadu_si256((const __m256i*)(px + i * 4u)), bsw), lsm);
            const __m256i vy = _mm256_and_si256(_mm256_shuffle_epi8(
                _mm256_loadu_si256((const __m256i*)(py + i * 4u)), bsw), lsm);
            _mm256_store_si256((__m256i*)&ptr_dx[i], vx);
            _mm256_store_si256((__m256i*)&ptr_dy[i], vy);
            bad = _mm256_or_si256(bad, _mm256_cmpgt_epi32(vx, maxm));
            bad = _mm256_or_si256(bad, _mm256_cmpgt_epi32(vy, maxm));
        }
        if (!_mm256_testz_si256(bad, bad)) ptrs_safe = 0;
#elif defined(__SSE4_1__)
        const __m128i bsw = spu_nk_bswap32_mask();
        const __m128i lsm = _mm_set1_epi32((int)SPU_LS_MASK);
        const __m128i maxm = _mm_set1_epi32((int)(SPU_LS_SIZE - 256u));
        __m128i bad = _mm_setzero_si128();
        const uint8_t* px = ls + r92 + 0x8000u;
        const uint8_t* py = ls + r92 + 0x8100u;
        for (uint32_t i = 0; i < 64u; i += 4u) {
            const __m128i vx = _mm_and_si128(_mm_shuffle_epi8(
                _mm_loadu_si128((const __m128i*)(px + i * 4u)), bsw), lsm);
            const __m128i vy = _mm_and_si128(_mm_shuffle_epi8(
                _mm_loadu_si128((const __m128i*)(py + i * 4u)), bsw), lsm);
            _mm_store_si128((__m128i*)&ptr_dx[i], vx);
            _mm_store_si128((__m128i*)&ptr_dy[i], vy);
            bad = _mm_or_si128(bad, _mm_cmpgt_epi32(vx, maxm));
            bad = _mm_or_si128(bad, _mm_cmpgt_epi32(vy, maxm));
        }
        if (!_mm_testz_si128(bad, bad)) ptrs_safe = 0;
#else
        for (uint32_t i = 0; i < 64u; i++) {
            ptr_dx[i] = spu_nk_rd32_be(ls, r92 + 0x8000u + (i << 2)) & SPU_LS_MASK;
            ptr_dy[i] = spu_nk_rd32_be(ls, r92 + 0x8100u + (i << 2)) & SPU_LS_MASK;
            if (ptr_dx[i] + 256u > SPU_LS_SIZE || ptr_dy[i] + 256u > SPU_LS_SIZE) ptrs_safe = 0;
        }
#endif
    } else {
        for (uint32_t i = 0; i < 64u; i++) {
            ptr_dx[i] = spu_nk_rd32_be(ls, r92 + 0x8000u + (i << 2)) & SPU_LS_MASK;
            ptr_dy[i] = spu_nk_rd32_be(ls, r92 + 0x8100u + (i << 2)) & SPU_LS_MASK;
            if (ptr_dx[i] + 256u > SPU_LS_SIZE || ptr_dy[i] + 256u > SPU_LS_SIZE) ptrs_safe = 0;
        }
    }

#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(ptrs_safe, 1)) {
        const __m256 v_one   = _mm256_set1_ps(1.0f);
        const __m256 v_half  = _mm256_set1_ps(0.5f);
        const __m256 v_sign  = _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u));
        const __m256 v_32767 = _mm256_set1_ps(32767.0f);
        const __m256 v_32768 = _mm256_set1_ps(32768.0f);
        const __m256 v_zero  = _mm256_setzero_ps();
        const __m256i v_bswap = _mm256_setr_epi8(
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        /* Un-swaps Morton [0,2,1,3 | 4,6,5,7] -> [0,1,2,3 | 4,5,6,7] AND byte-swaps to BE! */
        const __m256i v_pk_unswap = _mm256_setr_epi8(
            3,2,1,0, 11,10,9,8, 7,6,5,4, 15,14,13,12,
            3,2,1,0, 11,10,9,8, 7,6,5,4, 15,14,13,12);
        const __m256i v_ff = _mm256_set1_epi32(0xFF);

        /* One 2x2x2 Morton block (8 pixels) from pre-hoisted row bases.  The
         * four x rows and four y rows are shared by the four y-offsets of each
         * x-half, so hoisting them per hi row removes 75% of the pointer-table
         * loads that the per-8px pattern previously re-read every iteration. */
        #define E4_4810_AVX2_BLOCK(idx_, yb4_, vdx_, vdy_) do { \
            const uint32_t _idx = (idx_); \
            const uint32_t _yb4 = (yb4_); \
            const __m256 v_dx = (vdx_); \
            const __m256 v_dy = (vdy_); \
            const __m256 v_len2 = _mm256_fmadd_ps(v_dy, v_dy, _mm256_fmadd_ps(v_dx, v_dx, v_one)); \
            const __m256i v_l2i = _mm256_castps_si256(v_len2); \
            const __m256i v_l2e = _mm256_and_si256(_mm256_srli_epi32(v_l2i, 23), v_ff); \
            if (__builtin_expect(_mm256_movemask_ps(_mm256_castsi256_ps( \
                    _mm256_cmpeq_epi32(v_l2e, v_ff))) != 0, 0)) { \
                e4_4810_fallback_batch(ls, ptr_dx, ptr_dy, p1_base, p2_base, _idx, \
                    (uint32_t)k_m_even[_idx & 63u] | ((uint32_t)k_m_even[_idx >> 6] << 3), \
                    _yb4, 8u); \
            } else { \
                const __m256i v_rfr  = e4_frsqest_lut8(_mm256_and_si256( \
                    _mm256_srli_epi32(v_l2i, 18), _mm256_set1_epi32(0x3F))); \
                const __m256i v_rexp = _mm256_sub_epi32(_mm256_set1_epi32(190), \
                    _mm256_srli_epi32(_mm256_add_epi32(v_l2e, _mm256_set1_epi32(1)), 1)); \
                const __m256 v_yr   = e4_fi8_pos_unchecked(v_l2i, \
                    _mm256_or_si256(_mm256_slli_epi32(v_rexp, 23), v_rfr), v_rexp); \
                const __m256 v_yr2  = _mm256_mul_ps(v_yr, v_yr); \
                const __m256 v_hyr  = _mm256_mul_ps(v_yr, v_half); \
                const __m256 v_rerr = _mm256_fnmadd_ps(v_len2, v_yr2, v_one); \
                const __m256 v_yr1  = _mm256_fmadd_ps(v_rerr, v_hyr, v_yr); \
                const __m256 v_len  = _mm256_mul_ps(v_yr1, v_len2); \
                const __m256i v_li   = _mm256_castps_si256(v_len); \
                const __m256i v_le   = _mm256_and_si256(_mm256_srli_epi32(v_li, 23), v_ff); \
                const __m256i v_cfr  = e4_frest_lut8(_mm256_and_si256( \
                    _mm256_srli_epi32(v_li, 18), _mm256_set1_epi32(0x1F))); \
                const __m256i v_cexp = _mm256_sub_epi32(_mm256_set1_epi32(253), v_le); \
                const __m256 v_y0   = e4_fi8_pos_unchecked(v_li, \
                    _mm256_or_si256(_mm256_slli_epi32(v_cexp, 23), v_cfr), v_cexp); \
                const __m256 v_inv  = _mm256_fmadd_ps( \
                    _mm256_fnmadd_ps(v_y0, v_len, v_one), v_y0, v_y0); \
                const __m256 v_fx = _mm256_fmadd_ps( \
                    _mm256_mul_ps(v_inv, _mm256_xor_ps(v_dy, v_sign)), v_32767, v_32768); \
                const __m256 v_fy = _mm256_fmadd_ps( \
                    _mm256_mul_ps(v_inv, _mm256_xor_ps(v_dx, v_sign)), v_32767, v_32768); \
                const __m256i v_ux = _mm256_cvttps_epi32(_mm256_max_ps(v_fx, v_zero)); \
                const __m256i v_uy = _mm256_cvttps_epi32(_mm256_max_ps(v_fy, v_zero)); \
                const __m256i v_pk = _mm256_shuffle_epi8( \
                    _mm256_blend_epi16(v_uy, _mm256_slli_epi32(v_ux, 16), 0xAA), v_pk_unswap); \
                const uint32_t _off4 = _idx << 2; \
                _mm256_storeu_si256((__m256i*)(ls + p1_base + _off4), v_pk); \
                _mm256_storeu_si256((__m256i*)(ls + p2_base + _off4), v_pk); \
            } \
        } while (0)

        for (uint32_t hi = 0; hi < 64u; hi++) {
            const uint32_t bxo = (uint32_t)k_m_even[hi] << 3;
            const uint32_t by  = (uint32_t)k_m_odd[hi] << 3;
            const uint32_t idx0 = hi << 6;
            const uint32_t yoff = by << 2;
            const uint8_t* xa0 = ls + ptr_dx[bxo + 0u];
            const uint8_t* xa1 = ls + ptr_dx[bxo + 1u];
            const uint8_t* xa2 = ls + ptr_dx[bxo + 2u];
            const uint8_t* xa3 = ls + ptr_dx[bxo + 3u];
            const uint8_t* ya0 = ls + ptr_dy[bxo + 0u];
            const uint8_t* ya1 = ls + ptr_dy[bxo + 1u];
            const uint8_t* ya2 = ls + ptr_dy[bxo + 2u];
            const uint8_t* ya3 = ls + ptr_dy[bxo + 3u];
            __m256 xg0, xg1, xg2, xg3, yg0, yg1, yg2, yg3;
            e4_4810_ld4x4(xa0, xa1, xa2, xa3, yoff, v_bswap, &xg0, &xg1, &xg2, &xg3);
            e4_4810_ld4x4(ya0, ya1, ya2, ya3, yoff, v_bswap, &yg0, &yg1, &yg2, &yg3);
            E4_4810_AVX2_BLOCK(idx0 + 0u,  yoff + 0u,  xg0, yg0);
            E4_4810_AVX2_BLOCK(idx0 + 8u,  yoff + 8u,  xg1, yg1);
            E4_4810_AVX2_BLOCK(idx0 + 32u, yoff + 16u, xg2, yg2);
            E4_4810_AVX2_BLOCK(idx0 + 40u, yoff + 24u, xg3, yg3);
            const uint8_t* xb0 = ls + ptr_dx[bxo + 4u];
            const uint8_t* xb1 = ls + ptr_dx[bxo + 5u];
            const uint8_t* xb2 = ls + ptr_dx[bxo + 6u];
            const uint8_t* xb3 = ls + ptr_dx[bxo + 7u];
            const uint8_t* yb0 = ls + ptr_dy[bxo + 4u];
            const uint8_t* yb1 = ls + ptr_dy[bxo + 5u];
            const uint8_t* yb2 = ls + ptr_dy[bxo + 6u];
            const uint8_t* yb3 = ls + ptr_dy[bxo + 7u];
            e4_4810_ld4x4(xb0, xb1, xb2, xb3, yoff, v_bswap, &xg0, &xg1, &xg2, &xg3);
            e4_4810_ld4x4(yb0, yb1, yb2, yb3, yoff, v_bswap, &yg0, &yg1, &yg2, &yg3);
            E4_4810_AVX2_BLOCK(idx0 + 16u, yoff + 0u,  xg0, yg0);
            E4_4810_AVX2_BLOCK(idx0 + 24u, yoff + 8u,  xg1, yg1);
            E4_4810_AVX2_BLOCK(idx0 + 48u, yoff + 16u, xg2, yg2);
            E4_4810_AVX2_BLOCK(idx0 + 56u, yoff + 24u, xg3, yg3);
        }
        #undef E4_4810_AVX2_BLOCK
        ctx->gpr[25] = spu_il(4096);
        ctx->gpr[24] = e4_pref_u32(r24 + 16384u);
        return 1;
    }
#elif defined(__SSE4_1__)
    if (__builtin_expect(ptrs_safe, 1)) {
        const __m128 v_one   = _mm_set1_ps(1.0f);
        const __m128 v_half  = _mm_set1_ps(0.5f);
        const __m128 v_sign  = _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u));
        const __m128 v_32767 = _mm_set1_ps(32767.0f);
        const __m128 v_32768 = _mm_set1_ps(32768.0f);
        const __m128 v_zero  = _mm_setzero_ps();
        const __m128i v_bswap     = spu_nk_bswap32_mask();
        const __m128i v_pk_unswap = _mm_setr_epi8(3,2,1,0, 11,10,9,8, 7,6,5,4, 15,14,13,12);
        const __m128i v_ff = _mm_set1_epi32(0xFF);

        for (uint32_t idx = 0; idx < 4096u; idx += 4u) {
            const uint32_t hi  = idx >> 6;
            const uint32_t lo  = idx & 63u;
            const uint32_t xb  = (uint32_t)k_m_even[lo] | ((uint32_t)k_m_even[hi] << 3);
            const uint32_t yb4 = ((uint32_t)k_m_odd[lo] | ((uint32_t)k_m_odd[hi] << 3)) << 2;

            const __m128 v_dx = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_unpacklo_epi64(
                _mm_loadl_epi64((const __m128i*)(ls + ptr_dx[xb + 0u] + yb4)),
                _mm_loadl_epi64((const __m128i*)(ls + ptr_dx[xb + 1u] + yb4))), v_bswap));
            const __m128 v_dy = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_unpacklo_epi64(
                _mm_loadl_epi64((const __m128i*)(ls + ptr_dy[xb + 0u] + yb4)),
                _mm_loadl_epi64((const __m128i*)(ls + ptr_dy[xb + 1u] + yb4))), v_bswap));

            const __m128 v_len2 = e4_fma4(v_dy, v_dy, e4_fma4(v_dx, v_dx, v_one));
            const __m128i v_l2i = _mm_castps_si128(v_len2);
            const __m128i v_l2e = _mm_and_si128(_mm_srli_epi32(v_l2i, 23), v_ff);
            if (__builtin_expect(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v_l2e, v_ff))) != 0, 0)) {
                e4_4810_fallback_batch(ls, ptr_dx, ptr_dy, p1_base, p2_base, idx, xb, yb4, 4u);
                continue;
            }

            const __m128i v_ridx = _mm_and_si128(_mm_srli_epi32(v_l2i, 18), _mm_set1_epi32(0x3F));
            const __m128i v_rfr = _mm_setr_epi32(
                (int)spu_frsqest_fraction_lut[_mm_extract_epi32(v_ridx, 0)],
                (int)spu_frsqest_fraction_lut[_mm_extract_epi32(v_ridx, 1)],
                (int)spu_frsqest_fraction_lut[_mm_extract_epi32(v_ridx, 2)],
                (int)spu_frsqest_fraction_lut[_mm_extract_epi32(v_ridx, 3)]);
            const __m128i v_rexp = _mm_sub_epi32(_mm_set1_epi32(190),
                                                 _mm_srli_epi32(_mm_add_epi32(v_l2e, _mm_set1_epi32(1)), 1));
            const __m128 v_yr   = e4_fi4_pos_unchecked(v_l2i, _mm_or_si128(_mm_slli_epi32(v_rexp, 23), v_rfr), v_rexp);
            const __m128 v_yr2  = _mm_mul_ps(v_yr, v_yr);
            const __m128 v_hyr  = _mm_mul_ps(v_yr, v_half);
            const __m128 v_rerr = e4_fnms4(v_len2, v_yr2, v_one);
            const __m128 v_yr1  = e4_fma4(v_rerr, v_hyr, v_yr);
            const __m128 v_len  = _mm_mul_ps(v_yr1, v_len2);

            const __m128i v_li   = _mm_castps_si128(v_len);
            const __m128i v_le   = _mm_and_si128(_mm_srli_epi32(v_li, 23), v_ff);
            const __m128i v_cidx = _mm_and_si128(_mm_srli_epi32(v_li, 18), _mm_set1_epi32(0x1F));
            const __m128i v_cfr = _mm_setr_epi32(
                (int)spu_frest_fraction_lut[_mm_extract_epi32(v_cidx, 0)],
                (int)spu_frest_fraction_lut[_mm_extract_epi32(v_cidx, 1)],
                (int)spu_frest_fraction_lut[_mm_extract_epi32(v_cidx, 2)],
                (int)spu_frest_fraction_lut[_mm_extract_epi32(v_cidx, 3)]);
            const __m128i v_cexp = _mm_sub_epi32(_mm_set1_epi32(253), v_le);
            const __m128 v_y0  = e4_fi4_pos_unchecked(v_li, _mm_or_si128(_mm_slli_epi32(v_cexp, 23), v_cfr), v_cexp);
            const __m128 v_inv = e4_fma4(e4_fnms4(v_y0, v_len, v_one), v_y0, v_y0);

            const __m128 v_fx = e4_fma4(_mm_mul_ps(v_inv, _mm_xor_ps(v_dy, v_sign)), v_32767, v_32768);
            const __m128 v_fy = e4_fma4(_mm_mul_ps(v_inv, _mm_xor_ps(v_dx, v_sign)), v_32767, v_32768);
            const __m128i v_ux = _mm_cvttps_epi32(_mm_max_ps(v_fx, v_zero));
            const __m128i v_uy = _mm_cvttps_epi32(_mm_max_ps(v_fy, v_zero));
            const __m128i v_pk = _mm_shuffle_epi8(
                _mm_blend_epi16(v_uy, _mm_slli_epi32(v_ux, 16), 0xAA), v_pk_unswap);

            const uint32_t off4 = idx << 2;
            _mm_storeu_si128((__m128i*)(ls + p1_base + off4), v_pk);
            _mm_storeu_si128((__m128i*)(ls + p2_base + off4), v_pk);
        }
        ctx->gpr[25] = spu_il(4096);
        ctx->gpr[24] = e4_pref_u32(r24 + 16384u);
        return 1;
    }
#endif

    for (uint32_t idx = 0; idx < 4096u; idx++) {
        const uint32_t lo = idx & 63u;
        const uint32_t hi = idx >> 6;
        const uint32_t x = (uint32_t)k_m_even[lo] | ((uint32_t)k_m_even[hi] << 3);
        const uint32_t y = (uint32_t)k_m_odd[lo]  | ((uint32_t)k_m_odd[hi] << 3);
        const float dx = e4_rd_f32(ls, ptr_dx[x] + (y << 2));
        const float dy = e4_rd_f32(ls, ptr_dy[x] + (y << 2));
        e4_4810_scalar_px(ls, p1_base, p2_base, idx << 2, dx, dy);
    }

    ctx->gpr[25] = spu_il(4096);
    ctx->gpr[24] = e4_pref_u32(r24 + 16384u);
    return 1;
}

/* ============================================================================
 * Kernel 3 (Wave 27 / Opt-09): e4E10::00008670 (Ooura 64x64 2D Inverse Real FFT)
 * Split SoA layout (re[64][32], im[64][32]) + batched 8-wide AVX2+FMA (or 4-wide
 * SSE4.1) column AND row FFTs with fused bit-reversal & byte-swapped LS I/O.
 * ============================================================================ */
static const uint8_t e4_k_rev6[64] = {
    0,32,16,48, 8,40,24,56, 4,36,20,52,12,44,28,60,
    2,34,18,50,10,42,26,58, 6,38,22,54,14,46,30,62,
    1,33,17,49, 9,41,25,57, 5,37,21,53,13,45,29,61,
    3,35,19,51,11,43,27,59, 7,39,23,55,15,47,31,63
};
static const uint8_t e4_k_rev5[32] = {
    0,16, 8,24, 4,20,12,28, 2,18,10,26, 6,22,14,30,
    1,17, 9,25, 5,21,13,29, 3,19,11,27, 7,23,15,31
};

/* Per-k1 Ooura cftbsub twiddle constants.  They depend only on the w[]
 * table, so compute them once per kernel call instead of once per stage for
 * every one of the 4 column and 8 row FFT batches. */
typedef struct {
    float wk1r, wk1i, wk2r, wk2i, wk3r, wk3i;
} e4_cft_w;

static inline void e4_cft_make_w(e4_cft_w pw[16], const float* __restrict w) {
    for (int k1 = 0; k1 < 16; k1++) {
        const int is = (k1 & 1) ? -1 : 1;
        const float wk2r = (float)is * w[k1];
        const float wk2i = w[k1 + is];
        const float wk1r = w[2 * k1];
        const float wk1i = w[2 * k1 + 1];
        pw[k1].wk1r = wk1r;
        pw[k1].wk1i = wk1i;
        pw[k1].wk2r = wk2r;
        pw[k1].wk2i = wk2i;
        pw[k1].wk3r = e4_fma(wk1i, -2.0f * wk2i, wk1r);
        pw[k1].wk3i = e4_fms(wk2i, wk1r + wk1r, wk1i);
    }
}

#if defined(__AVX2__) && defined(__FMA__)
#define E4_TRANSPOSE8_AVX(r0, r1, r2, r3, r4, r5, r6, r7) do { \
    const __m256 _t0 = _mm256_unpacklo_ps((r0), (r1)); \
    const __m256 _t1 = _mm256_unpackhi_ps((r0), (r1)); \
    const __m256 _t2 = _mm256_unpacklo_ps((r2), (r3)); \
    const __m256 _t3 = _mm256_unpackhi_ps((r2), (r3)); \
    const __m256 _s0 = _mm256_shuffle_ps(_t0, _t2, _MM_SHUFFLE(1, 0, 1, 0)); \
    const __m256 _s1 = _mm256_shuffle_ps(_t0, _t2, _MM_SHUFFLE(3, 2, 3, 2)); \
    const __m256 _s2 = _mm256_shuffle_ps(_t1, _t3, _MM_SHUFFLE(1, 0, 1, 0)); \
    const __m256 _s3 = _mm256_shuffle_ps(_t1, _t3, _MM_SHUFFLE(3, 2, 3, 2)); \
    const __m256 _t4 = _mm256_unpacklo_ps((r4), (r5)); \
    const __m256 _t5 = _mm256_unpackhi_ps((r4), (r5)); \
    const __m256 _t6 = _mm256_unpacklo_ps((r6), (r7)); \
    const __m256 _t7 = _mm256_unpackhi_ps((r6), (r7)); \
    const __m256 _s4 = _mm256_shuffle_ps(_t4, _t6, _MM_SHUFFLE(1, 0, 1, 0)); \
    const __m256 _s5 = _mm256_shuffle_ps(_t4, _t6, _MM_SHUFFLE(3, 2, 3, 2)); \
    const __m256 _s6 = _mm256_shuffle_ps(_t5, _t7, _MM_SHUFFLE(1, 0, 1, 0)); \
    const __m256 _s7 = _mm256_shuffle_ps(_t5, _t7, _MM_SHUFFLE(3, 2, 3, 2)); \
    (r0) = _mm256_permute2f128_ps(_s0, _s4, 0x20); \
    (r1) = _mm256_permute2f128_ps(_s1, _s5, 0x20); \
    (r2) = _mm256_permute2f128_ps(_s2, _s6, 0x20); \
    (r3) = _mm256_permute2f128_ps(_s3, _s7, 0x20); \
    (r4) = _mm256_permute2f128_ps(_s0, _s4, 0x31); \
    (r5) = _mm256_permute2f128_ps(_s1, _s5, 0x31); \
    (r6) = _mm256_permute2f128_ps(_s2, _s6, 0x31); \
    (r7) = _mm256_permute2f128_ps(_s3, _s7, 0x31); \
} while (0)
static inline __attribute__((always_inline)) void e4_cftbsub_soa_avx(
    int ncplx, __m256* __restrict ar, __m256* __restrict ai,
    const e4_cft_w* __restrict pw) {
    const int n = ncplx << 1;
    int l = 1;
    while ((l << 1) < ncplx) {
        const int m = l << 2;
        if (l == 1) {
            /* First stage (l == 1, m == 4) has single-iteration j and k inner
             * loops; emit it straight-line so the two rcplx=64/32 calls do not
             * carry loop-control overhead for the 14/6 twiddle groups. */
            {
                const int j1 = 1, j2 = 2, j3 = 3;
                const __m256 x0r = _mm256_add_ps(ar[0], ar[j1]), x0i = _mm256_add_ps(ai[0], ai[j1]);
                const __m256 x1r = _mm256_sub_ps(ar[0], ar[j1]), x1i = _mm256_sub_ps(ai[0], ai[j1]);
                const __m256 x2r = _mm256_add_ps(ar[j2], ar[j3]), x2i = _mm256_add_ps(ai[j2], ai[j3]);
                const __m256 x3r = _mm256_sub_ps(ar[j2], ar[j3]), x3i = _mm256_sub_ps(ai[j2], ai[j3]);
                ar[0]  = _mm256_add_ps(x0r, x2r); ai[0]  = _mm256_add_ps(x0i, x2i);
                ar[j2] = _mm256_sub_ps(x0r, x2r); ai[j2] = _mm256_sub_ps(x0i, x2i);
                ar[j1] = _mm256_add_ps(x1r, x3i); ai[j1] = _mm256_sub_ps(x1i, x3r);
                ar[j3] = _mm256_sub_ps(x1r, x3i); ai[j3] = _mm256_add_ps(x1i, x3r);
            }
            const __m256 wk1r_v = _mm256_broadcast_ss(&pw[1].wk1r);
            {
                const int j = 4, j1 = 5, j2 = 6, j3 = 7;
                const __m256 x0r = _mm256_add_ps(ar[j], ar[j1]), x0i = _mm256_add_ps(ai[j], ai[j1]);
                const __m256 x1r = _mm256_sub_ps(ar[j], ar[j1]), x1i = _mm256_sub_ps(ai[j], ai[j1]);
                const __m256 x2r = _mm256_add_ps(ar[j2], ar[j3]), x2i = _mm256_add_ps(ai[j2], ai[j3]);
                const __m256 x3r = _mm256_sub_ps(ar[j2], ar[j3]), x3i = _mm256_sub_ps(ai[j2], ai[j3]);
                ar[j]  = _mm256_add_ps(x0r, x2r); ai[j]  = _mm256_add_ps(x0i, x2i);
                ar[j2] = _mm256_sub_ps(x0i, x2i); ai[j2] = _mm256_sub_ps(x2r, x0r);
                const __m256 r68 = _mm256_add_ps(x1r, x3i), r67 = _mm256_sub_ps(x1i, x3r);
                ar[j1] = _mm256_mul_ps(wk1r_v, _mm256_add_ps(r68, r67));
                ai[j1] = _mm256_mul_ps(wk1r_v, _mm256_sub_ps(r67, r68));
                const __m256 r62 = _mm256_sub_ps(x3i, x1r), r63 = _mm256_add_ps(x1i, x3r);
                ar[j3] = _mm256_mul_ps(wk1r_v, _mm256_add_ps(r62, r63));
                ai[j3] = _mm256_mul_ps(wk1r_v, _mm256_sub_ps(r62, r63));
            }
            int k1 = 1;
            for (int k = 8; k < ncplx; k += 4) {
                k1++;
                const e4_cft_w* g = &pw[k1];
                const __m256 v_wk1r = _mm256_broadcast_ss(&g->wk1r), v_wk1i = _mm256_broadcast_ss(&g->wk1i);
                const __m256 v_wk2r = _mm256_broadcast_ss(&g->wk2r), v_wk2i = _mm256_broadcast_ss(&g->wk2i);
                const __m256 v_wk3r = _mm256_broadcast_ss(&g->wk3r), v_wk3i = _mm256_broadcast_ss(&g->wk3i);
                {
                    const int j = k, j1 = k + 1, j2 = k + 2, j3 = k + 3;
                    const __m256 x0r = _mm256_add_ps(ar[j], ar[j1]), x0i = _mm256_add_ps(ai[j], ai[j1]);
                    const __m256 x1r = _mm256_sub_ps(ar[j], ar[j1]), x1i = _mm256_sub_ps(ai[j], ai[j1]);
                    const __m256 x2r = _mm256_add_ps(ar[j2], ar[j3]), x2i = _mm256_add_ps(ai[j2], ai[j3]);
                    const __m256 x3r = _mm256_sub_ps(ar[j2], ar[j3]), x3i = _mm256_sub_ps(ai[j2], ai[j3]);
                    ar[j] = _mm256_add_ps(x0r, x2r); ai[j] = _mm256_add_ps(x0i, x2i);
                    const __m256 d0r = _mm256_sub_ps(x0r, x2r), d0i = _mm256_sub_ps(x0i, x2i);
                    ar[j2] = _mm256_fmadd_ps(v_wk2r, d0r, _mm256_mul_ps(v_wk2i, d0i));
                    ai[j2] = _mm256_fmsub_ps(v_wk2r, d0i, _mm256_mul_ps(v_wk2i, d0r));
                    const __m256 u1r = _mm256_add_ps(x1r, x3i), u1i = _mm256_sub_ps(x1i, x3r);
                    ar[j1] = _mm256_fmadd_ps(v_wk1r, u1r, _mm256_mul_ps(v_wk1i, u1i));
                    ai[j1] = _mm256_fmsub_ps(v_wk1r, u1i, _mm256_mul_ps(v_wk1i, u1r));
                    const __m256 u3r = _mm256_sub_ps(x1r, x3i), u3i = _mm256_add_ps(x1i, x3r);
                    ar[j3] = _mm256_fmadd_ps(v_wk3r, u3r, _mm256_mul_ps(v_wk3i, u3i));
                    ai[j3] = _mm256_fmsub_ps(v_wk3r, u3i, _mm256_mul_ps(v_wk3i, u3r));
                }
            }
            l = 4;
            continue;
        }
        for (int j = 0; j < l; j++) {
            const int j1 = j + l, j2 = j1 + l, j3 = j2 + l;
            const __m256 x0r = _mm256_add_ps(ar[j], ar[j1]), x0i = _mm256_add_ps(ai[j], ai[j1]);
            const __m256 x1r = _mm256_sub_ps(ar[j], ar[j1]), x1i = _mm256_sub_ps(ai[j], ai[j1]);
            const __m256 x2r = _mm256_add_ps(ar[j2], ar[j3]), x2i = _mm256_add_ps(ai[j2], ai[j3]);
            const __m256 x3r = _mm256_sub_ps(ar[j2], ar[j3]), x3i = _mm256_sub_ps(ai[j2], ai[j3]);
            ar[j]  = _mm256_add_ps(x0r, x2r); ai[j]  = _mm256_add_ps(x0i, x2i);
            ar[j2] = _mm256_sub_ps(x0r, x2r); ai[j2] = _mm256_sub_ps(x0i, x2i);
            ar[j1] = _mm256_add_ps(x1r, x3i); ai[j1] = _mm256_sub_ps(x1i, x3r);
            ar[j3] = _mm256_sub_ps(x1r, x3i); ai[j3] = _mm256_add_ps(x1i, x3r);
        }
        if ((m << 1) < n) {
            const __m256 wk1r_v = _mm256_broadcast_ss(&pw[1].wk1r);
            for (int j = m; j < l + m; j++) {
                const int j1 = j + l, j2 = j1 + l, j3 = j2 + l;
                const __m256 x0r = _mm256_add_ps(ar[j], ar[j1]), x0i = _mm256_add_ps(ai[j], ai[j1]);
                const __m256 x1r = _mm256_sub_ps(ar[j], ar[j1]), x1i = _mm256_sub_ps(ai[j], ai[j1]);
                const __m256 x2r = _mm256_add_ps(ar[j2], ar[j3]), x2i = _mm256_add_ps(ai[j2], ai[j3]);
                const __m256 x3r = _mm256_sub_ps(ar[j2], ar[j3]), x3i = _mm256_sub_ps(ai[j2], ai[j3]);
                ar[j]  = _mm256_add_ps(x0r, x2r); ai[j]  = _mm256_add_ps(x0i, x2i);
                ar[j2] = _mm256_sub_ps(x0i, x2i); ai[j2] = _mm256_sub_ps(x2r, x0r);
                const __m256 r68 = _mm256_add_ps(x1r, x3i), r67 = _mm256_sub_ps(x1i, x3r);
                ar[j1] = _mm256_mul_ps(wk1r_v, _mm256_add_ps(r68, r67));
                ai[j1] = _mm256_mul_ps(wk1r_v, _mm256_sub_ps(r67, r68));
                const __m256 r62 = _mm256_sub_ps(x3i, x1r), r63 = _mm256_add_ps(x1i, x3r);
                ar[j3] = _mm256_mul_ps(wk1r_v, _mm256_add_ps(r62, r63));
                ai[j3] = _mm256_mul_ps(wk1r_v, _mm256_sub_ps(r62, r63));
            }
            int k1 = 1;
            for (int k = 2 * m; k < ncplx; k += m) {
                k1++;
                const e4_cft_w* g = &pw[k1];
                const __m256 v_wk1r = _mm256_broadcast_ss(&g->wk1r), v_wk1i = _mm256_broadcast_ss(&g->wk1i);
                const __m256 v_wk2r = _mm256_broadcast_ss(&g->wk2r), v_wk2i = _mm256_broadcast_ss(&g->wk2i);
                const __m256 v_wk3r = _mm256_broadcast_ss(&g->wk3r), v_wk3i = _mm256_broadcast_ss(&g->wk3i);
                for (int j = k; j < l + k; j++) {
                    const int j1 = j + l, j2 = j1 + l, j3 = j2 + l;
                    const __m256 x0r = _mm256_add_ps(ar[j], ar[j1]), x0i = _mm256_add_ps(ai[j], ai[j1]);
                    const __m256 x1r = _mm256_sub_ps(ar[j], ar[j1]), x1i = _mm256_sub_ps(ai[j], ai[j1]);
                    const __m256 x2r = _mm256_add_ps(ar[j2], ar[j3]), x2i = _mm256_add_ps(ai[j2], ai[j3]);
                    const __m256 x3r = _mm256_sub_ps(ar[j2], ar[j3]), x3i = _mm256_sub_ps(ai[j2], ai[j3]);
                    ar[j] = _mm256_add_ps(x0r, x2r); ai[j] = _mm256_add_ps(x0i, x2i);
                    const __m256 d0r = _mm256_sub_ps(x0r, x2r), d0i = _mm256_sub_ps(x0i, x2i);
                    ar[j2] = _mm256_fmadd_ps(v_wk2r, d0r, _mm256_mul_ps(v_wk2i, d0i));
                    ai[j2] = _mm256_fmsub_ps(v_wk2r, d0i, _mm256_mul_ps(v_wk2i, d0r));
                    const __m256 u1r = _mm256_add_ps(x1r, x3i), u1i = _mm256_sub_ps(x1i, x3r);
                    ar[j1] = _mm256_fmadd_ps(v_wk1r, u1r, _mm256_mul_ps(v_wk1i, u1i));
                    ai[j1] = _mm256_fmsub_ps(v_wk1r, u1i, _mm256_mul_ps(v_wk1i, u1r));
                    const __m256 u3r = _mm256_sub_ps(x1r, x3i), u3i = _mm256_add_ps(x1i, x3r);
                    ar[j3] = _mm256_fmadd_ps(v_wk3r, u3r, _mm256_mul_ps(v_wk3i, u3i));
                    ai[j3] = _mm256_fmsub_ps(v_wk3r, u3i, _mm256_mul_ps(v_wk3i, u3r));
                }
            }
        }
        l = m;
    }
    if (l < ncplx) {
        for (int j = 0; j < l; j++) {
            const int j1 = j + l;
            const __m256 x0r = _mm256_sub_ps(ar[j], ar[j1]), x0i = _mm256_sub_ps(ai[j], ai[j1]);
            ar[j] = _mm256_add_ps(ar[j], ar[j1]); ai[j] = _mm256_add_ps(ai[j], ai[j1]);
            ar[j1] = x0r; ai[j1] = x0i;
        }
    }
}
#elif defined(__SSE4_1__)
static inline __attribute__((always_inline)) void e4_cftbsub_soa_sse(
    int ncplx, __m128* __restrict ar, __m128* __restrict ai,
    const e4_cft_w* __restrict pw) {
    const int n = ncplx << 1;
    int l = 1;
    while ((l << 1) < ncplx) {
        const int m = l << 2;
        if (l == 1) {
            {
                const int j1 = 1, j2 = 2, j3 = 3;
                const __m128 x0r = _mm_add_ps(ar[0], ar[j1]), x0i = _mm_add_ps(ai[0], ai[j1]);
                const __m128 x1r = _mm_sub_ps(ar[0], ar[j1]), x1i = _mm_sub_ps(ai[0], ai[j1]);
                const __m128 x2r = _mm_add_ps(ar[j2], ar[j3]), x2i = _mm_add_ps(ai[j2], ai[j3]);
                const __m128 x3r = _mm_sub_ps(ar[j2], ar[j3]), x3i = _mm_sub_ps(ai[j2], ai[j3]);
                ar[0]  = _mm_add_ps(x0r, x2r); ai[0]  = _mm_add_ps(x0i, x2i);
                ar[j2] = _mm_sub_ps(x0r, x2r); ai[j2] = _mm_sub_ps(x0i, x2i);
                ar[j1] = _mm_add_ps(x1r, x3i); ai[j1] = _mm_sub_ps(x1i, x3r);
                ar[j3] = _mm_sub_ps(x1r, x3i); ai[j3] = _mm_add_ps(x1i, x3r);
            }
            const __m128 wk1r_v = _mm_set1_ps(pw[1].wk1r);
            {
                const int j = 4, j1 = 5, j2 = 6, j3 = 7;
                const __m128 x0r = _mm_add_ps(ar[j], ar[j1]), x0i = _mm_add_ps(ai[j], ai[j1]);
                const __m128 x1r = _mm_sub_ps(ar[j], ar[j1]), x1i = _mm_sub_ps(ai[j], ai[j1]);
                const __m128 x2r = _mm_add_ps(ar[j2], ar[j3]), x2i = _mm_add_ps(ai[j2], ai[j3]);
                const __m128 x3r = _mm_sub_ps(ar[j2], ar[j3]), x3i = _mm_sub_ps(ai[j2], ai[j3]);
                ar[j]  = _mm_add_ps(x0r, x2r); ai[j]  = _mm_add_ps(x0i, x2i);
                ar[j2] = _mm_sub_ps(x0i, x2i); ai[j2] = _mm_sub_ps(x2r, x0r);
                const __m128 r68 = _mm_add_ps(x1r, x3i), r67 = _mm_sub_ps(x1i, x3r);
                ar[j1] = _mm_mul_ps(wk1r_v, _mm_add_ps(r68, r67));
                ai[j1] = _mm_mul_ps(wk1r_v, _mm_sub_ps(r67, r68));
                const __m128 r62 = _mm_sub_ps(x3i, x1r), r63 = _mm_add_ps(x1i, x3r);
                ar[j3] = _mm_mul_ps(wk1r_v, _mm_add_ps(r62, r63));
                ai[j3] = _mm_mul_ps(wk1r_v, _mm_sub_ps(r62, r63));
            }
            int k1 = 1;
            for (int k = 8; k < ncplx; k += 4) {
                k1++;
                const e4_cft_w* g = &pw[k1];
                const __m128 v_wk1r = _mm_set1_ps(g->wk1r), v_wk1i = _mm_set1_ps(g->wk1i);
                const __m128 v_wk2r = _mm_set1_ps(g->wk2r), v_wk2i = _mm_set1_ps(g->wk2i);
                const __m128 v_wk3r = _mm_set1_ps(g->wk3r), v_wk3i = _mm_set1_ps(g->wk3i);
                {
                    const int j = k, j1 = k + 1, j2 = k + 2, j3 = k + 3;
                    const __m128 x0r = _mm_add_ps(ar[j], ar[j1]), x0i = _mm_add_ps(ai[j], ai[j1]);
                    const __m128 x1r = _mm_sub_ps(ar[j], ar[j1]), x1i = _mm_sub_ps(ai[j], ai[j1]);
                    const __m128 x2r = _mm_add_ps(ar[j2], ar[j3]), x2i = _mm_add_ps(ai[j2], ai[j3]);
                    const __m128 x3r = _mm_sub_ps(ar[j2], ar[j3]), x3i = _mm_sub_ps(ai[j2], ai[j3]);
                    ar[j] = _mm_add_ps(x0r, x2r); ai[j] = _mm_add_ps(x0i, x2i);
                    const __m128 d0r = _mm_sub_ps(x0r, x2r), d0i = _mm_sub_ps(x0i, x2i);
                    ar[j2] = e4_fma4(v_wk2r, d0r, _mm_mul_ps(v_wk2i, d0i));
                    ai[j2] = e4_fms4(v_wk2r, d0i, _mm_mul_ps(v_wk2i, d0r));
                    const __m128 u1r = _mm_add_ps(x1r, x3i), u1i = _mm_sub_ps(x1i, x3r);
                    ar[j1] = e4_fma4(v_wk1r, u1r, _mm_mul_ps(v_wk1i, u1i));
                    ai[j1] = e4_fms4(v_wk1r, u1i, _mm_mul_ps(v_wk1i, u1r));
                    const __m128 u3r = _mm_sub_ps(x1r, x3i), u3i = _mm_add_ps(x1i, x3r);
                    ar[j3] = e4_fma4(v_wk3r, u3r, _mm_mul_ps(v_wk3i, u3i));
                    ai[j3] = e4_fms4(v_wk3r, u3i, _mm_mul_ps(v_wk3i, u3r));
                }
            }
            l = 4;
            continue;
        }
        for (int j = 0; j < l; j++) {
            const int j1 = j + l, j2 = j1 + l, j3 = j2 + l;
            const __m128 x0r = _mm_add_ps(ar[j], ar[j1]), x0i = _mm_add_ps(ai[j], ai[j1]);
            const __m128 x1r = _mm_sub_ps(ar[j], ar[j1]), x1i = _mm_sub_ps(ai[j], ai[j1]);
            const __m128 x2r = _mm_add_ps(ar[j2], ar[j3]), x2i = _mm_add_ps(ai[j2], ai[j3]);
            const __m128 x3r = _mm_sub_ps(ar[j2], ar[j3]), x3i = _mm_sub_ps(ai[j2], ai[j3]);
            ar[j]  = _mm_add_ps(x0r, x2r); ai[j]  = _mm_add_ps(x0i, x2i);
            ar[j2] = _mm_sub_ps(x0r, x2r); ai[j2] = _mm_sub_ps(x0i, x2i);
            ar[j1] = _mm_add_ps(x1r, x3i); ai[j1] = _mm_sub_ps(x1i, x3r);
            ar[j3] = _mm_sub_ps(x1r, x3i); ai[j3] = _mm_add_ps(x1i, x3r);
        }
        if ((m << 1) < n) {
            const __m128 wk1r_v = _mm_set1_ps(pw[1].wk1r);
            for (int j = m; j < l + m; j++) {
                const int j1 = j + l, j2 = j1 + l, j3 = j2 + l;
                const __m128 x0r = _mm_add_ps(ar[j], ar[j1]), x0i = _mm_add_ps(ai[j], ai[j1]);
                const __m128 x1r = _mm_sub_ps(ar[j], ar[j1]), x1i = _mm_sub_ps(ai[j], ai[j1]);
                const __m128 x2r = _mm_add_ps(ar[j2], ar[j3]), x2i = _mm_add_ps(ai[j2], ai[j3]);
                const __m128 x3r = _mm_sub_ps(ar[j2], ar[j3]), x3i = _mm_sub_ps(ai[j2], ai[j3]);
                ar[j]  = _mm_add_ps(x0r, x2r); ai[j]  = _mm_add_ps(x0i, x2i);
                ar[j2] = _mm_sub_ps(x0i, x2i); ai[j2] = _mm_sub_ps(x2r, x0r);
                const __m128 r68 = _mm_add_ps(x1r, x3i), r67 = _mm_sub_ps(x1i, x3r);
                ar[j1] = _mm_mul_ps(wk1r_v, _mm_add_ps(r68, r67));
                ai[j1] = _mm_mul_ps(wk1r_v, _mm_sub_ps(r67, r68));
                const __m128 r62 = _mm_sub_ps(x3i, x1r), r63 = _mm_add_ps(x1i, x3r);
                ar[j3] = _mm_mul_ps(wk1r_v, _mm_add_ps(r62, r63));
                ai[j3] = _mm_mul_ps(wk1r_v, _mm_sub_ps(r62, r63));
            }
            int k1 = 1;
            for (int k = 2 * m; k < ncplx; k += m) {
                k1++;
                const e4_cft_w* g = &pw[k1];
                const __m128 v_wk1r = _mm_set1_ps(g->wk1r), v_wk1i = _mm_set1_ps(g->wk1i);
                const __m128 v_wk2r = _mm_set1_ps(g->wk2r), v_wk2i = _mm_set1_ps(g->wk2i);
                const __m128 v_wk3r = _mm_set1_ps(g->wk3r), v_wk3i = _mm_set1_ps(g->wk3i);
                for (int j = k; j < l + k; j++) {
                    const int j1 = j + l, j2 = j1 + l, j3 = j2 + l;
                    const __m128 x0r = _mm_add_ps(ar[j], ar[j1]), x0i = _mm_add_ps(ai[j], ai[j1]);
                    const __m128 x1r = _mm_sub_ps(ar[j], ar[j1]), x1i = _mm_sub_ps(ai[j], ai[j1]);
                    const __m128 x2r = _mm_add_ps(ar[j2], ar[j3]), x2i = _mm_add_ps(ai[j2], ai[j3]);
                    const __m128 x3r = _mm_sub_ps(ar[j2], ar[j3]), x3i = _mm_sub_ps(ai[j2], ai[j3]);
                    ar[j] = _mm_add_ps(x0r, x2r); ai[j] = _mm_add_ps(x0i, x2i);
                    const __m128 d0r = _mm_sub_ps(x0r, x2r), d0i = _mm_sub_ps(x0i, x2i);
                    ar[j2] = e4_fma4(v_wk2r, d0r, _mm_mul_ps(v_wk2i, d0i));
                    ai[j2] = e4_fms4(v_wk2r, d0i, _mm_mul_ps(v_wk2i, d0r));
                    const __m128 u1r = _mm_add_ps(x1r, x3i), u1i = _mm_sub_ps(x1i, x3r);
                    ar[j1] = e4_fma4(v_wk1r, u1r, _mm_mul_ps(v_wk1i, u1i));
                    ai[j1] = e4_fms4(v_wk1r, u1i, _mm_mul_ps(v_wk1i, u1r));
                    const __m128 u3r = _mm_sub_ps(x1r, x3i), u3i = _mm_add_ps(x1i, x3r);
                    ar[j3] = e4_fma4(v_wk3r, u3r, _mm_mul_ps(v_wk3i, u3i));
                    ai[j3] = e4_fms4(v_wk3r, u3i, _mm_mul_ps(v_wk3i, u3r));
                }
            }
        }
        l = m;
    }
    if (l < ncplx) {
        for (int j = 0; j < l; j++) {
            const int j1 = j + l;
            const __m128 x0r = _mm_sub_ps(ar[j], ar[j1]), x0i = _mm_sub_ps(ai[j], ai[j1]);
            ar[j] = _mm_add_ps(ar[j], ar[j1]); ai[j] = _mm_add_ps(ai[j], ai[j1]);
            ar[j1] = x0r; ai[j1] = x0i;
        }
    }
}
#endif

static inline void e4_bitrev_col64(float col[128]) {
    for (int i = 0; i < 64; i++) {
        int j = e4_k_rev6[i];
        if (i < j) {
            float tr = col[2*i], ti = col[2*i+1];
            col[2*i] = col[2*j]; col[2*i+1] = col[2*j+1];
            col[2*j] = tr; col[2*j+1] = ti;
        }
    }
}

static inline void e4_bitrev_row32(float row[64]) {
#define E4_BR32_F(i, j) do { \
    const int _i = (i), _j = (j); \
    const float tr = row[2*_i], ti = row[2*_i+1]; \
    row[2*_i] = row[2*_j]; row[2*_i+1] = row[2*_j+1]; \
    row[2*_j] = tr; row[2*_j+1] = ti; \
} while (0)
    E4_BR32_F(1,16); E4_BR32_F(2,8);  E4_BR32_F(3,24);
    E4_BR32_F(5,20); E4_BR32_F(6,12); E4_BR32_F(7,28);
    E4_BR32_F(9,18); E4_BR32_F(11,26); E4_BR32_F(13,22);
    E4_BR32_F(15,30); E4_BR32_F(19,25); E4_BR32_F(23,29);
#undef E4_BR32_F
}

static inline void e4_cftbsub(int n, float* __restrict a, const float* __restrict w) {
    int l = 2;
    while ((l << 1) < n) {
        int m = l << 2;
        for (int j = 0; j <= l - 2; j += 2) {
            int j1 = j + l, j2 = j1 + l, j3 = j2 + l;
            float x0r = a[j] + a[j1], x0i = a[j+1] + a[j1+1];
            float x1r = a[j] - a[j1], x1i = a[j+1] - a[j1+1];
            float x2r = a[j2] + a[j3], x2i = a[j2+1] + a[j3+1];
            float x3r = a[j2] - a[j3], x3i = a[j2+1] - a[j3+1];
            a[j]  = x0r + x2r; a[j+1]  = x0i + x2i;
            a[j2] = x0r - x2r; a[j2+1] = x0i - x2i;
            a[j1] = x1r + x3i; a[j1+1] = x1i - x3r;
            a[j3] = x1r - x3i; a[j3+1] = x1i + x3r;
        }
        if (m < n) {
            float wk1r = w[2];
            for (int j = m; j <= l + m - 2; j += 2) {
                int j1 = j + l, j2 = j1 + l, j3 = j2 + l;
                float x0r = a[j] + a[j1], x0i = a[j+1] + a[j1+1];
                float x1r = a[j] - a[j1], x1i = a[j+1] - a[j1+1];
                float x2r = a[j2] + a[j3], x2i = a[j2+1] + a[j3+1];
                float x3r = a[j2] - a[j3], x3i = a[j2+1] - a[j3+1];
                a[j]  = x0r + x2r; a[j+1]  = x0i + x2i;
                a[j2] = x0i - x2i; a[j2+1] = x2r - x0r;
                float r68 = x1r + x3i, r67 = x1i - x3r;
                a[j1] = wk1r * (r68 + r67); a[j1+1] = wk1r * (r67 - r68);
                float r62 = x3i - x1r, r63 = x1i + x3r;
                a[j3] = wk1r * (r62 + r63); a[j3+1] = wk1r * (r62 - r63);
            }
            int k1 = 1, is = -1;
            for (int k = 2 * m; k < n; k += m) {
                k1++;
                is = -is;
                float wk2r = (float)is * w[k1];
                float wk2i = w[k1 + is];
                float wk1r = w[2 * k1];
                float wk1i = w[2 * k1 + 1];
                float wk3r = e4_fma(wk1i, -2.0f * wk2i, wk1r);
                float wk3i = e4_fms(wk2i, wk1r + wk1r, wk1i);
                for (int j = k; j <= l + k - 2; j += 2) {
                    int j1 = j + l, j2 = j1 + l, j3 = j2 + l;
                    float x0r = a[j] + a[j1], x0i = a[j+1] + a[j1+1];
                    float x1r = a[j] - a[j1], x1i = a[j+1] - a[j1+1];
                    float x2r = a[j2] + a[j3], x2i = a[j2+1] + a[j3+1];
                    float x3r = a[j2] - a[j3], x3i = a[j2+1] - a[j3+1];
                    a[j] = x0r + x2r; a[j+1] = x0i + x2i;
                    float d0r = x0r - x2r, d0i = x0i - x2i;
                    a[j2]   = e4_fma(wk2r, d0r, wk2i * d0i);
                    a[j2+1] = e4_fms(wk2r, d0i, wk2i * d0r);
                    float u1r = x1r + x3i, u1i = x1i - x3r;
                    a[j1]   = e4_fma(wk1r, u1r, wk1i * u1i);
                    a[j1+1] = e4_fms(wk1r, u1i, wk1i * u1r);
                    float u3r = x1r - x3i, u3i = x1i + x3r;
                    a[j3]   = e4_fma(wk3r, u3r, wk3i * u3i);
                    a[j3+1] = e4_fms(wk3r, u3i, wk3i * u3r);
                }
            }
        }
        l = m;
    }
    if (l < n) {
        for (int j = 0; j <= l - 2; j += 2) {
            int j1 = j + l;
            float x0r = a[j] - a[j1], x0i = a[j+1] - a[j1+1];
            a[j] += a[j1]; a[j+1] += a[j1+1];
            a[j1] = x0r; a[j1+1] = x0i;
        }
    }
}

static inline void e4_rftbsub64(float* __restrict a, int nc, const float* __restrict c) {
    const int ks = (nc << 2) >> 6;
    int kk = 0;
    for (int j = 30; j >= 2; j -= 2) {
        const int k = 64 - j;
        kk += ks;
        const float wkr = 0.5f - c[kk];
        const float wki = c[nc - kk];
        const float xr = a[j] - a[k];
        const float xi = a[j + 1] + a[k + 1];
        const float yr = e4_fma(wkr, xr, wki * xi);
        const float yi = e4_fms(wkr, xi, wki * xr);
        a[j]     -= yr;
        a[j + 1] -= yi;
        a[k]     += yr;
        a[k + 1] -= yi;
    }
}

static __attribute__((noinline)) int spu_nk_e4E10_8670(spu_context* ctx) {
    const int32_t n1   = (int32_t)ctx->gpr[3]._u32[0];
    const int32_t n2   = (int32_t)ctx->gpr[4]._u32[0];
    const int32_t isgn = (int32_t)ctx->gpr[5]._u32[0];
    if (__builtin_expect(n1 != 64 || n2 != 64 || isgn >= 0, 0)) return 0;

    uint8_t* __restrict ls = ctx->ls;
    const uint32_t r_a  = ctx->gpr[6]._u32[0] & SPU_LS_MASK;
    const uint32_t r_ip = ctx->gpr[7]._u32[0] & SPU_LS_MASK;
    const uint32_t r_w  = ctx->gpr[8]._u32[0] & SPU_LS_MASK;
    if (__builtin_expect(((r_a | r_ip | r_w) & 3u) != 0u, 0)) return 0;
    if (__builtin_expect(r_a + 256u > SPU_LS_SIZE || r_ip + 8u > SPU_LS_SIZE, 0)) return 0;

    const int32_t nw = (int32_t)spu_nk_rd32_be(ls, r_ip);
    const int32_t nc = (int32_t)spu_nk_rd32_be(ls, r_ip + 4u);
    if (__builtin_expect(nw < 32 || nc < 16 || nw + nc > 256, 0)) return 0;
    if (__builtin_expect(r_w + (uint32_t)(nw + nc) * 4u > SPU_LS_SIZE, 0)) return 0;

    __attribute__((aligned(32))) float w[256];
    __attribute__((aligned(32))) uint32_t row_off[64];

    const int wn = nw + nc;
#if defined(__AVX2__) && defined(__FMA__)
    {
        const __m256i bsw = _mm256_setr_epi8(
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        int i = 0;
        for (; i + 8 <= wn; i += 8) {
            const __m256i v = _mm256_shuffle_epi8(
                _mm256_loadu_si256((const __m256i*)(ls + r_w + (uint32_t)i * 4u)), bsw);
            _mm256_store_ps(&w[i], _mm256_castsi256_ps(v));
        }
        for (; i + 4 <= wn; i += 4) {
            const __m128i v = _mm_shuffle_epi8(
                _mm_loadu_si128((const __m128i*)(ls + r_w + (uint32_t)i * 4u)),
                _mm256_castsi256_si128(bsw));
            _mm_store_ps(&w[i], _mm_castsi128_ps(v));
        }
        for (; i < wn; i++) w[i] = e4_rd_f32(ls, r_w + (uint32_t)i * 4u);
        const __m256i lsm = _mm256_set1_epi32((int)SPU_LS_MASK);
        const __m256i alignm = _mm256_set1_epi32(3);
        const __m256i maxm = _mm256_set1_epi32((int)(SPU_LS_SIZE - 256u));
        __m256i bad = _mm256_setzero_si256();
        for (int r = 0; r < 64; r += 8) {
            const __m256i v = _mm256_and_si256(_mm256_shuffle_epi8(
                _mm256_loadu_si256((const __m256i*)(ls + r_a + (uint32_t)r * 4u)), bsw), lsm);
            _mm256_store_si256((__m256i*)&row_off[r], v);
            bad = _mm256_or_si256(bad, _mm256_and_si256(v, alignm));
            bad = _mm256_or_si256(bad, _mm256_cmpgt_epi32(v, maxm));
        }
        if (__builtin_expect(!_mm256_testz_si256(bad, bad), 0)) return 0;
    }
#elif defined(__SSE4_1__)
    {
        const __m128i bsw = spu_nk_bswap32_mask();
        int i = 0;
        for (; i + 4 <= wn; i += 4) {
            const __m128i v = _mm_shuffle_epi8(
                _mm_loadu_si128((const __m128i*)(ls + r_w + (uint32_t)i * 4u)), bsw);
            _mm_store_ps(&w[i], _mm_castsi128_ps(v));
        }
        for (; i < wn; i++) w[i] = e4_rd_f32(ls, r_w + (uint32_t)i * 4u);
        const __m128i lsm = _mm_set1_epi32((int)SPU_LS_MASK);
        const __m128i alignm = _mm_set1_epi32(3);
        const __m128i maxm = _mm_set1_epi32((int)(SPU_LS_SIZE - 256u));
        __m128i bad = _mm_setzero_si128();
        for (int r = 0; r < 64; r += 4) {
            const __m128i v = _mm_and_si128(_mm_shuffle_epi8(
                _mm_loadu_si128((const __m128i*)(ls + r_a + (uint32_t)r * 4u)), bsw), lsm);
            _mm_store_si128((__m128i*)&row_off[r], v);
            bad = _mm_or_si128(bad, _mm_and_si128(v, alignm));
            bad = _mm_or_si128(bad, _mm_cmpgt_epi32(v, maxm));
        }
        if (__builtin_expect(!_mm_testz_si128(bad, bad), 0)) return 0;
    }
#else
    for (int i = 0; i < wn; i++) w[i] = e4_rd_f32(ls, r_w + (uint32_t)i * 4u);
    for (int r = 0; r < 64; r++) {
        const uint32_t ro = spu_nk_rd32_be(ls, r_a + (uint32_t)r * 4u) & SPU_LS_MASK;
        if (__builtin_expect((ro & 3u) != 0u || ro + 256u > SPU_LS_SIZE, 0)) return 0;
        row_off[r] = ro;
    }
#endif

#if defined(__AVX2__) && defined(__FMA__)
    /* Batched 8-column layout: bre[b][row]/bim[b][row] hold the 8 complex
     * bins 8*b..8*b+7 for one row, stored directly at the bit-reversed row
     * index during the LS load.  The column FFT then runs in place, so the
     * old re/im -> ar/ai copy pass and the separate bit-reversal scatter both
     * disappear.  The row stage reads bre[b][r+k] contiguously across k. */
    __attribute__((aligned(32))) __m256 bre[4][64];
    __attribute__((aligned(32))) __m256 bim[4][64];
    const __m256i bswap8 = _mm256_setr_epi8(
        3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
        3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);

    /* Load + byte-swap + deinterleave straight into bit-reversed column
     * batches.  Paired 128-bit half loads (0,32)/(16,48) avoid all vpermpd.
     * The fixed 4-step column loops are unrolled so the bre/bim batch index
     * and row offsets are immediates (constant row table / stack slots). */
#define E4_8670_LOAD_COL8(C, PTR, RB) do { \
        const uint8_t* _pc = (PTR) + (uint32_t)(C) * 8u; \
        const __m256i l256 = _mm256_loadu_si256((const __m256i*)(_pc + 0)); \
        const __m256i h256 = _mm256_loadu_si256((const __m256i*)(_pc + 32)); \
        const __m256i v0 = _mm256_shuffle_epi8( \
            _mm256_permute2x128_si256(l256, h256, 0x20), bswap8); \
        const __m256i v1 = _mm256_shuffle_epi8( \
            _mm256_permute2x128_si256(l256, h256, 0x31), bswap8); \
        bre[(C) >> 3][(RB)] = _mm256_shuffle_ps(_mm256_castsi256_ps(v0), _mm256_castsi256_ps(v1), _MM_SHUFFLE(2, 0, 2, 0)); \
        bim[(C) >> 3][(RB)] = _mm256_shuffle_ps(_mm256_castsi256_ps(v0), _mm256_castsi256_ps(v1), _MM_SHUFFLE(3, 1, 3, 1)); \
    } while (0)
    for (int r = 0; r < 64; r++) {
        if (r + 2 < 64) {
            const uint8_t* pf = ls + row_off[r + 2];
            _mm_prefetch((const char*)(pf + 0),   _MM_HINT_T0);
            _mm_prefetch((const char*)(pf + 64),  _MM_HINT_T0);
            _mm_prefetch((const char*)(pf + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(pf + 192), _MM_HINT_T0);
        }
        const uint8_t* p = ls + row_off[r];
        const int rb = e4_k_rev6[r];
        E4_8670_LOAD_COL8(0,  p, rb);
        E4_8670_LOAD_COL8(8,  p, rb);
        E4_8670_LOAD_COL8(16, p, rb);
        E4_8670_LOAD_COL8(24, p, rb);
    }
#undef E4_8670_LOAD_COL8

    /* 1. Conjugate-symmetry pre-pass on complex column 0 (lane 0 only). */
    for (int j = 1; j < 32; j++) {
        const int jr = 64 - j;
        const int ij = e4_k_rev6[j], ijr = e4_k_rev6[jr];
        float rej, rejr, imj, imjr;
        memcpy(&rej,  &bre[0][ij],  4);
        memcpy(&rejr, &bre[0][ijr], 4);
        memcpy(&imj,  &bim[0][ij],  4);
        memcpy(&imjr, &bim[0][ijr], 4);
        const float xr = rej + rejr, xi = rej - rejr;
        rej = xr; rejr = xi;
        memcpy(&bre[0][ij],  &rej,  4);
        memcpy(&bre[0][ijr], &rejr, 4);
        const float yr = imjr + imj, yi = imjr - imj;
        memcpy(&bim[0][ij],  &yr, 4);
        memcpy(&bim[0][ijr], &yi, 4);
    }

    /* 2. 32 column 64-pt complex FFTs in 4 batches of 8 (in place). */
    e4_cft_w cftw[16];
    e4_cft_make_w(cftw, w);
    for (int b = 0; b < 4; b++) {
        e4_cftbsub_soa_avx(64, bre[b], bim[b], cftw);
    }

    /* 3. Complex column 0 half-scale (lane 0 only). */
    for (int j = 0; j < 64; j++) {
        float rej, imj;
        memcpy(&rej, &bre[0][j], 4);
        memcpy(&imj, &bim[0][j], 4);
        const float xr = 0.5f * (rej - imj);
        rej -= xr;
        memcpy(&bre[0][j], &rej, 4);
        memcpy(&bim[0][j], &xr,  4);
    }

    /* 4. 64 row rftbsub + 32-pt complex FFTs in 8 batches of 8 + direct BE LS store */
    const float* wc = w + nw;
    const int ks = (nc << 2) >> 6;
    float row_wkr[16], row_wki[16];
    {
        int kk = 0;
        for (int jc = 15; jc >= 1; jc--) {
            kk += ks;
            row_wkr[jc] = 0.5f - wc[kk];
            row_wki[jc] = wc[nc - kk];
        }
    }
#define E4_8670_LOAD_TRANSPOSE(CB) do { \
        const int _b = (CB) >> 3; \
        __m256 tr0 = bre[_b][r + 0], tr1 = bre[_b][r + 1]; \
        __m256 tr2 = bre[_b][r + 2], tr3 = bre[_b][r + 3]; \
        __m256 tr4 = bre[_b][r + 4], tr5 = bre[_b][r + 5]; \
        __m256 tr6 = bre[_b][r + 6], tr7 = bre[_b][r + 7]; \
        E4_TRANSPOSE8_AVX(tr0, tr1, tr2, tr3, tr4, tr5, tr6, tr7); \
        /* Store directly in bit-reversed column order so the following \
         * rftbsub and 32-pt cftbsub avoid the separate bitrev swap pass. */ \
        rr[e4_k_rev5[(CB) + 0]] = tr0; rr[e4_k_rev5[(CB) + 1]] = tr1; \
        rr[e4_k_rev5[(CB) + 2]] = tr2; rr[e4_k_rev5[(CB) + 3]] = tr3; \
        rr[e4_k_rev5[(CB) + 4]] = tr4; rr[e4_k_rev5[(CB) + 5]] = tr5; \
        rr[e4_k_rev5[(CB) + 6]] = tr6; rr[e4_k_rev5[(CB) + 7]] = tr7; \
        __m256 ti0 = bim[_b][r + 0], ti1 = bim[_b][r + 1]; \
        __m256 ti2 = bim[_b][r + 2], ti3 = bim[_b][r + 3]; \
        __m256 ti4 = bim[_b][r + 4], ti5 = bim[_b][r + 5]; \
        __m256 ti6 = bim[_b][r + 6], ti7 = bim[_b][r + 7]; \
        E4_TRANSPOSE8_AVX(ti0, ti1, ti2, ti3, ti4, ti5, ti6, ti7); \
        ri[e4_k_rev5[(CB) + 0]] = ti0; ri[e4_k_rev5[(CB) + 1]] = ti1; \
        ri[e4_k_rev5[(CB) + 2]] = ti2; ri[e4_k_rev5[(CB) + 3]] = ti3; \
        ri[e4_k_rev5[(CB) + 4]] = ti4; ri[e4_k_rev5[(CB) + 5]] = ti5; \
        ri[e4_k_rev5[(CB) + 6]] = ti6; ri[e4_k_rev5[(CB) + 7]] = ti7; \
    } while (0)
#define E4_8670_STORE_ROW(K, TRV, TIV, CB) do { \
        const __m256i _b0 = _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_unpacklo_ps((TRV), (TIV))), bswap8); \
        const __m256i _b1 = _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_unpackhi_ps((TRV), (TIV))), bswap8); \
        uint8_t* _dst = ls + row_off[r + (K)] + (uint32_t)((CB) * 8); \
        _mm256_storeu_si256((__m256i*)(_dst + 0),  _mm256_permute2x128_si256(_b0, _b1, 0x20)); \
        _mm256_storeu_si256((__m256i*)(_dst + 32), _mm256_permute2x128_si256(_b0, _b1, 0x31)); \
    } while (0)
#define E4_8670_STORE_TRANSPOSE(CB) do { \
        __m256 tr0 = rr[(CB) + 0], tr1 = rr[(CB) + 1]; \
        __m256 tr2 = rr[(CB) + 2], tr3 = rr[(CB) + 3]; \
        __m256 tr4 = rr[(CB) + 4], tr5 = rr[(CB) + 5]; \
        __m256 tr6 = rr[(CB) + 6], tr7 = rr[(CB) + 7]; \
        E4_TRANSPOSE8_AVX(tr0, tr1, tr2, tr3, tr4, tr5, tr6, tr7); \
        __m256 ti0 = ri[(CB) + 0], ti1 = ri[(CB) + 1]; \
        __m256 ti2 = ri[(CB) + 2], ti3 = ri[(CB) + 3]; \
        __m256 ti4 = ri[(CB) + 4], ti5 = ri[(CB) + 5]; \
        __m256 ti6 = ri[(CB) + 6], ti7 = ri[(CB) + 7]; \
        E4_TRANSPOSE8_AVX(ti0, ti1, ti2, ti3, ti4, ti5, ti6, ti7); \
        E4_8670_STORE_ROW(0, tr0, ti0, (CB)); E4_8670_STORE_ROW(1, tr1, ti1, (CB)); \
        E4_8670_STORE_ROW(2, tr2, ti2, (CB)); E4_8670_STORE_ROW(3, tr3, ti3, (CB)); \
        E4_8670_STORE_ROW(4, tr4, ti4, (CB)); E4_8670_STORE_ROW(5, tr5, ti5, (CB)); \
        E4_8670_STORE_ROW(6, tr6, ti6, (CB)); E4_8670_STORE_ROW(7, tr7, ti7, (CB)); \
    } while (0)
    for (int r = 0; r < 64; r += 8) {
        __m256 rr[32], ri[32];
        E4_8670_LOAD_TRANSPOSE(0);
        E4_8670_LOAD_TRANSPOSE(8);
        E4_8670_LOAD_TRANSPOSE(16);
        E4_8670_LOAD_TRANSPOSE(24);
        for (int jc = 15; jc >= 1; jc--) {
            const int kc = 32 - jc;
            const int ij = e4_k_rev5[jc], ik = e4_k_rev5[kc];
            const __m256 wkr = _mm256_broadcast_ss(&row_wkr[jc]);
            const __m256 wki = _mm256_broadcast_ss(&row_wki[jc]);
            const __m256 xr = _mm256_sub_ps(rr[ij], rr[ik]);
            const __m256 xi = _mm256_add_ps(ri[ij], ri[ik]);
            const __m256 yr = _mm256_fmadd_ps(wkr, xr, _mm256_mul_ps(wki, xi));
            const __m256 yi = _mm256_fmsub_ps(wkr, xi, _mm256_mul_ps(wki, xr));
            rr[ij] = _mm256_sub_ps(rr[ij], yr);
            ri[ij] = _mm256_sub_ps(ri[ij], yi);
            rr[ik] = _mm256_add_ps(rr[ik], yr);
            ri[ik] = _mm256_sub_ps(ri[ik], yi);
        }
        e4_cftbsub_soa_avx(32, rr, ri, cftw);
        E4_8670_STORE_TRANSPOSE(0);
        E4_8670_STORE_TRANSPOSE(8);
        E4_8670_STORE_TRANSPOSE(16);
        E4_8670_STORE_TRANSPOSE(24);
    }
#undef E4_8670_LOAD_TRANSPOSE
#undef E4_8670_STORE_ROW
#undef E4_8670_STORE_TRANSPOSE
    return 1;
#elif defined(__SSE4_1__)
    /* Batched 4-column layout; same direct bit-reversed store + in-place
     * column FFT as the AVX2 path, with 4x4 transposes in the row stage. */
    __attribute__((aligned(16))) __m128 bre[8][64];
    __attribute__((aligned(16))) __m128 bim[8][64];
    const __m128i bswap4 = spu_nk_bswap32_mask();

#define E4_8670_LOAD_COL4(C, PTR, RB) do { \
        const uint8_t* _pc = (PTR) + (uint32_t)(C) * 8u; \
        const __m128 v0 = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(_pc)), bswap4)); \
        const __m128 v1 = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(_pc + 16)), bswap4)); \
        bre[(C) >> 2][(RB)] = _mm_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0)); \
        bim[(C) >> 2][(RB)] = _mm_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 1, 3, 1)); \
    } while (0)
    for (int r = 0; r < 64; r++) {
        if (r + 2 < 64) {
            const uint8_t* pf = ls + row_off[r + 2];
            _mm_prefetch((const char*)(pf + 0),   _MM_HINT_T0);
            _mm_prefetch((const char*)(pf + 64),  _MM_HINT_T0);
            _mm_prefetch((const char*)(pf + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(pf + 192), _MM_HINT_T0);
        }
        const uint8_t* p = ls + row_off[r];
        const int rb = e4_k_rev6[r];
        E4_8670_LOAD_COL4(0,  p, rb);
        E4_8670_LOAD_COL4(4,  p, rb);
        E4_8670_LOAD_COL4(8,  p, rb);
        E4_8670_LOAD_COL4(12, p, rb);
        E4_8670_LOAD_COL4(16, p, rb);
        E4_8670_LOAD_COL4(20, p, rb);
        E4_8670_LOAD_COL4(24, p, rb);
        E4_8670_LOAD_COL4(28, p, rb);
    }
#undef E4_8670_LOAD_COL4
    for (int j = 1; j < 32; j++) {
        const int jr = 64 - j;
        const int ij = e4_k_rev6[j], ijr = e4_k_rev6[jr];
        float rej, rejr, imj, imjr;
        memcpy(&rej,  &bre[0][ij],  4);
        memcpy(&rejr, &bre[0][ijr], 4);
        memcpy(&imj,  &bim[0][ij],  4);
        memcpy(&imjr, &bim[0][ijr], 4);
        const float xr = rej + rejr, xi = rej - rejr;
        rej = xr; rejr = xi;
        memcpy(&bre[0][ij],  &rej,  4);
        memcpy(&bre[0][ijr], &rejr, 4);
        const float yr = imjr + imj, yi = imjr - imj;
        memcpy(&bim[0][ij],  &yr, 4);
        memcpy(&bim[0][ijr], &yi, 4);
    }
    e4_cft_w cftw[16];
    e4_cft_make_w(cftw, w);
    for (int b = 0; b < 8; b++) {
        e4_cftbsub_soa_sse(64, bre[b], bim[b], cftw);
    }
    for (int j = 0; j < 64; j++) {
        float rej, imj;
        memcpy(&rej, &bre[0][j], 4);
        memcpy(&imj, &bim[0][j], 4);
        const float xr = 0.5f * (rej - imj);
        rej -= xr;
        memcpy(&bre[0][j], &rej, 4);
        memcpy(&bim[0][j], &xr,  4);
    }
    const float* wc = w + nw;
    const int ks = (nc << 2) >> 6;
    float row_wkr[16], row_wki[16];
    {
        int kk = 0;
        for (int jc = 15; jc >= 1; jc--) {
            kk += ks;
            row_wkr[jc] = 0.5f - wc[kk];
            row_wki[jc] = wc[nc - kk];
        }
    }
#define E4_8670_LOAD_TRANSPOSE4(CB) do { \
        const int _b = (CB) >> 2; \
        __m128 r0 = bre[_b][r + 0], r1 = bre[_b][r + 1]; \
        __m128 r2 = bre[_b][r + 2], r3 = bre[_b][r + 3]; \
        _MM_TRANSPOSE4_PS(r0, r1, r2, r3); \
        __m128 i0 = bim[_b][r + 0], i1 = bim[_b][r + 1]; \
        __m128 i2 = bim[_b][r + 2], i3 = bim[_b][r + 3]; \
        _MM_TRANSPOSE4_PS(i0, i1, i2, i3); \
        const int rb0 = e4_k_rev5[(CB) + 0], rb1 = e4_k_rev5[(CB) + 1]; \
        const int rb2 = e4_k_rev5[(CB) + 2], rb3 = e4_k_rev5[(CB) + 3]; \
        rr[rb0] = r0; rr[rb1] = r1; rr[rb2] = r2; rr[rb3] = r3; \
        ri[rb0] = i0; ri[rb1] = i1; ri[rb2] = i2; ri[rb3] = i3; \
    } while (0)
#define E4_8670_STORE_ROW4(K, TRV, TIV, CB) do { \
        uint8_t* dst = ls + row_off[r + (K)] + (uint32_t)((CB) * 8); \
        _mm_storeu_si128((__m128i*)(dst + 0),  _mm_shuffle_epi8(_mm_castps_si128(_mm_unpacklo_ps((TRV), (TIV))), bswap4)); \
        _mm_storeu_si128((__m128i*)(dst + 16), _mm_shuffle_epi8(_mm_castps_si128(_mm_unpackhi_ps((TRV), (TIV))), bswap4)); \
    } while (0)
#define E4_8670_STORE_TRANSPOSE4(CB) do { \
        __m128 r0 = rr[(CB) + 0], r1 = rr[(CB) + 1], r2 = rr[(CB) + 2], r3 = rr[(CB) + 3]; \
        _MM_TRANSPOSE4_PS(r0, r1, r2, r3); \
        __m128 i0 = ri[(CB) + 0], i1 = ri[(CB) + 1], i2 = ri[(CB) + 2], i3 = ri[(CB) + 3]; \
        _MM_TRANSPOSE4_PS(i0, i1, i2, i3); \
        E4_8670_STORE_ROW4(0, r0, i0, (CB)); \
        E4_8670_STORE_ROW4(1, r1, i1, (CB)); \
        E4_8670_STORE_ROW4(2, r2, i2, (CB)); \
        E4_8670_STORE_ROW4(3, r3, i3, (CB)); \
    } while (0)
    for (int r = 0; r < 64; r += 4) {
        __m128 rr[32], ri[32];
        E4_8670_LOAD_TRANSPOSE4(0);
        E4_8670_LOAD_TRANSPOSE4(4);
        E4_8670_LOAD_TRANSPOSE4(8);
        E4_8670_LOAD_TRANSPOSE4(12);
        E4_8670_LOAD_TRANSPOSE4(16);
        E4_8670_LOAD_TRANSPOSE4(20);
        E4_8670_LOAD_TRANSPOSE4(24);
        E4_8670_LOAD_TRANSPOSE4(28);
        for (int jc = 15; jc >= 1; jc--) {
            const int kc = 32 - jc;
            const int ij = e4_k_rev5[jc], ik = e4_k_rev5[kc];
            const __m128 wkr = _mm_set1_ps(row_wkr[jc]);
            const __m128 wki = _mm_set1_ps(row_wki[jc]);
            const __m128 xr = _mm_sub_ps(rr[ij], rr[ik]);
            const __m128 xi = _mm_add_ps(ri[ij], ri[ik]);
            const __m128 yr = e4_fma4(wkr, xr, _mm_mul_ps(wki, xi));
            const __m128 yi = e4_fms4(wkr, xi, _mm_mul_ps(wki, xr));
            rr[ij] = _mm_sub_ps(rr[ij], yr); ri[ij] = _mm_sub_ps(ri[ij], yi);
            rr[ik] = _mm_add_ps(rr[ik], yr); ri[ik] = _mm_sub_ps(ri[ik], yi);
        }
        e4_cftbsub_soa_sse(32, rr, ri, cftw);
        E4_8670_STORE_TRANSPOSE4(0);
        E4_8670_STORE_TRANSPOSE4(4);
        E4_8670_STORE_TRANSPOSE4(8);
        E4_8670_STORE_TRANSPOSE4(12);
        E4_8670_STORE_TRANSPOSE4(16);
        E4_8670_STORE_TRANSPOSE4(20);
        E4_8670_STORE_TRANSPOSE4(24);
        E4_8670_STORE_TRANSPOSE4(28);
    }
#undef E4_8670_LOAD_TRANSPOSE4
#undef E4_8670_STORE_ROW4
#undef E4_8670_STORE_TRANSPOSE4
    return 1;
#else
    __attribute__((aligned(32))) float a[64][64];
    for (int r = 0; r < 64; r++) {
        const uint32_t ro = row_off[r];
        for (int c = 0; c < 64; c++) a[r][c] = e4_rd_f32(ls, ro + (uint32_t)c * 4u);
    }
    for (int j = 1; j < 32; j++) {
        const int jr = 64 - j;
        float xr = a[j][0] + a[jr][0], xi = a[j][0] - a[jr][0];
        a[j][0] = xr; a[jr][0] = xi;
        xr = a[jr][1] + a[j][1]; xi = a[jr][1] - a[j][1];
        a[j][1] = xr; a[jr][1] = xi;
    }
    __attribute__((aligned(32))) float col[128];
    for (int i = 0; i < 64; i += 2) {
        for (int j = 0; j < 64; j++) { col[2*j] = a[j][i]; col[2*j + 1] = a[j][i + 1]; }
        e4_bitrev_col64(col);
        e4_cftbsub(128, col, w);
        for (int j = 0; j < 64; j++) { a[j][i] = col[2*j]; a[j][i + 1] = col[2*j + 1]; }
    }
    for (int j = 0; j < 64; j++) {
        const float xr = 0.5f * (a[j][0] - a[j][1]);
        a[j][0] -= xr; a[j][1] = xr;
    }
    const float* wc = w + nw;
    for (int r = 0; r < 64; r++) {
        e4_rftbsub64(a[r], nc, wc);
        e4_bitrev_row32(a[r]);
        e4_cftbsub(64, a[r], w);
        const uint32_t ro = row_off[r];
        for (int c = 0; c < 64; c++) e4_wr_f32(ls, ro + (uint32_t)c * 4u, a[r][c]);
    }
    return 1;
#endif
}
#else /* !__SSE4_1__ */
static inline int spu_nk_e4E10_4498(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e4E10_4810(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e4E10_8670(spu_context* ctx) { (void)ctx; return 0; }
#endif /* __SSE4_1__ */

#endif /* SPU_E4E10_VM_H */
