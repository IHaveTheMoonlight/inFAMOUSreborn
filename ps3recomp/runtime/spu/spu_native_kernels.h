/* spu_native_kernels.h -- Wave 12: 100% cross-vendor portable (SSE4.1/AVX2) bit-exact
 * native SIMD replacements for the hottest SPU geometry & FP16 leaf kernels in inFamous.
 *
 * Every kernel here is exhaustively / fuzz-verified bit-for-bit against the original lifted
 * SPU implementation (tests/test_spu_native_kernels.c). Uses only standard SSE4.1/FMA
 * intrinsics (runs fast on AMD, Intel, and NVIDIA hosts alike with zero vendor lock-in).
 */
#ifndef SPU_NATIVE_KERNELS_H
#define SPU_NATIVE_KERNELS_H

#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD
#include <stdint.h>
#include <string.h>
#include <smmintrin.h>
#if defined(__FMA__) || defined(__AVX2__)
#include <immintrin.h>
#endif

static inline __attribute__((always_inline)) __m128i spu_nk_bswap32_mask(void) {
    return _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
}

static inline __attribute__((always_inline)) uint32_t spu_nk_rd32_be(const uint8_t* ls, uint32_t addr) {
    uint32_t v;
    memcpy(&v, ls + (addr & (SPU_LS_MASK & ~3u)), 4);
    return __builtin_bswap32(v);
}

static inline __attribute__((always_inline)) uint32_t spu_nk_rd32_be_raw(const uint8_t* ls, uint32_t off) {
    uint32_t v;
    memcpy(&v, ls + off, 4);
    return __builtin_bswap32(v);
}

static inline __attribute__((always_inline)) __m128 spu_nk_ld_f4_raw(const uint8_t* ls, uint32_t off) {
    const __m128i x = _mm_loadu_si128((const __m128i*)(ls + off));
    return _mm_castsi128_ps(_mm_shuffle_epi8(x, spu_nk_bswap32_mask()));
}

static inline __attribute__((always_inline)) void spu_nk_st_f4_raw(uint8_t* ls, uint32_t off, __m128 v) {
    const __m128i b = _mm_shuffle_epi8(_mm_castps_si128(v), spu_nk_bswap32_mask());
    _mm_storeu_si128((__m128i*)(ls + off), b);
}

static inline __attribute__((always_inline)) __m128 spu_nk_ld_f4(const uint8_t* ls, uint32_t addr) {
    return spu_nk_ld_f4_raw(ls, addr & (SPU_LS_MASK & ~0xFu));
}

static inline __attribute__((always_inline)) void spu_nk_st_f4(uint8_t* ls, uint32_t addr, __m128 v) {
    spu_nk_st_f4_raw(ls, addr & (SPU_LS_MASK & ~0xFu), v);
}

static inline __attribute__((always_inline)) __m128 spu_nk_fma_ps(__m128 a, __m128 b, __m128 c) {
#if defined(__FMA__)
    return _mm_fmadd_ps(a, b, c);
#else
    float fa[4], fb[4], fc[4], fr[4];
    _mm_storeu_ps(fa, a); _mm_storeu_ps(fb, b); _mm_storeu_ps(fc, c);
    for (int i = 0; i < 4; i++) fr[i] = fmaf(fa[i], fb[i], fc[i]);
    return _mm_loadu_ps(fr);
#endif
}

static inline __attribute__((always_inline)) float spu_nk_fma1(float a, float b, float c) {
#if defined(__FMA__)
    return __builtin_fmaf(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

/* Call-free bit-exact scalar spu_fi (replaces spu_fi_scalar's ldexpf call which forces
 * compilers to spill all caller-saved XMM registers around hot SPU loops).
 * Folds pow2(exp-13) * (1/524288) -> pow2(exp-32) for exp in [33, 244] (zero rounding,
 * strictly normal exponent >= 1). Matches spu_fi_scalar bit-for-bit across all 256
 * exponents, 1024 step_fracs, and all 4 MXCSR modes. */
static inline __attribute__((always_inline)) float spu_nk_fi_exact(uint32_t ra, uint32_t rb) {
    const uint32_t exp = (rb >> 23) & 0xFFu;
    const uint32_t base_bits = rb & 0xFFFFFC00u;
    float base; memcpy(&base, &base_bits, 4);
    const float step_frac = (float)(rb & 0x3FFu);
    float step;
    float y;
    if (__builtin_expect(exp >= 33u && exp <= 244u, 1)) {
        const uint32_t sb = (exp - 32u) << 23;
        float scale; memcpy(&scale, &sb, 4);
        step = step_frac * scale;
        y = (float)(ra & 0x7FFFFu);
    } else {
        if (exp >= 14u) {
            const uint32_t sb = (exp - 13u) << 23;
            float scale; memcpy(&scale, &sb, 4);
            step = step_frac * scale;
        } else {
            const uint32_t sb = (exp + 113u) << 23;
            const uint32_t u2 = 0x00800000u;
            float s1, s2;
            memcpy(&s1, &sb, 4);
            memcpy(&s2, &u2, 4);
            step = (step_frac * s1) * s2;
        }
        y = (float)(ra & 0x7FFFFu) * (1.0f / 524288.0f);
    }
    if (base < 0.0f) step = -step;
    __m128 prod = _mm_mul_ss(_mm_set_ss(step), _mm_set_ss(y));
#if defined(__GNUC__)
    /* Keep the signed product opaque: prevents both FMA contraction and clang folding
     * the step sign-flip into vaddss (1-ULP diff under directed MXCSR modes). */
    __asm__("" : "+x"(prod));
#endif
    return _mm_cvtss_f32(_mm_sub_ss(_mm_set_ss(base), prod));
}

/* ============================================================================
 * 1. jobmod_50f371dc382d_e3D90 :: func_00007AE0 (440M calls in w0)
 *    Unpack 8-byte quantized AABB at ls[r4] -> write min at ls[r3+0], max at ls[r3+16].
 *    b[0] = shift_c (u8), b[1..3] = center (i8 x 3)
 *    b[4] = shift_e (u8), b[5..7] = extent (u8 x 3)
 *    Lane 3 duplicates lane 2 (z), matching the original lifted shufb chain.
 * ============================================================================ */
static inline __attribute__((always_inline)) void spu_nk_e3D90_7AE0(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t dst_m = ctx->gpr[3]._u32[0] & (SPU_LS_MASK & ~0xFu);
    const uint32_t src_m = ctx->gpr[4]._u32[0] & SPU_LS_MASK;
    uint32_t sh_c, sh_e;
    __m128i ic, ie;

    if (__builtin_expect(src_m <= SPU_LS_SIZE - 8u, 1)) {
        uint64_t q;
        memcpy(&q, ls + src_m, 8);
        sh_c = (uint32_t)(q & 0x3Fu);
        sh_e = (uint32_t)((q >> 32) & 0x3Fu);
        const __m128i raw = _mm_cvtsi64_si128((int64_t)q);
        const __m128i p   = _mm_shuffle_epi8(raw, _mm_setr_epi8(1,2,3,3, 5,6,7,7, -1,-1,-1,-1, -1,-1,-1,-1));
        ic = _mm_cvtepi8_epi32(p);
        ie = _mm_cvtepu8_epi32(_mm_srli_si128(p, 4));
    } else {
        sh_c = (uint32_t)ls[(src_m + 0u) & SPU_LS_MASK] & 0x3Fu;
        sh_e = (uint32_t)ls[(src_m + 4u) & SPU_LS_MASK] & 0x3Fu;
        int32_t cx = (int32_t)(int8_t)ls[(src_m + 1u) & SPU_LS_MASK];
        int32_t cy = (int32_t)(int8_t)ls[(src_m + 2u) & SPU_LS_MASK];
        int32_t cz = (int32_t)(int8_t)ls[(src_m + 3u) & SPU_LS_MASK];
        uint32_t ex = (uint32_t)ls[(src_m + 5u) & SPU_LS_MASK];
        uint32_t ey = (uint32_t)ls[(src_m + 6u) & SPU_LS_MASK];
        uint32_t ez = (uint32_t)ls[(src_m + 7u) & SPU_LS_MASK];
        ic = _mm_setr_epi32(cx, cy, cz, cz);
        ie = _mm_setr_epi32((int32_t)ex, (int32_t)ey, (int32_t)ez, (int32_t)ez);
    }

    ic = _mm_sll_epi32(ic, _mm_cvtsi32_si128((int)sh_c));
    ie = _mm_sll_epi32(ie, _mm_cvtsi32_si128((int)sh_e));

    const __m128 fc = _mm_cvtepi32_ps(ic);
    const __m128 fe = _mm_cvtepi32_ps(ie);
    /* cvtepi32_ps produces finite values for all 32-bit integers, so spu__xfq is a no-op */
    if (__builtin_expect(dst_m <= SPU_LS_SIZE - 32u, 1)) {
        spu_nk_st_f4_raw(ls, dst_m + 0x10u, _mm_add_ps(fc, fe));
        spu_nk_st_f4_raw(ls, dst_m + 0x00u, _mm_sub_ps(fc, fe));
    } else {
        spu_nk_st_f4(ls, dst_m + 0x10u, _mm_add_ps(fc, fe));
        spu_nk_st_f4(ls, dst_m + 0x00u, _mm_sub_ps(fc, fe));
    }
}

/* ============================================================================
 * 2. jobmod_50f371dc382d_e3D90 :: func_00007598 (485M calls in w0)
 *    Transform AABB at ls[r4] (min, max) by 4x4 matrix at ls[r5] -> ls[r3] (min, max).
 *    Preserves exact FMA contraction order & SPU xfloat semantics bit-for-bit.
 * ============================================================================ */
#if defined(__AVX2__)
/* Exact 256-bit twin of spu_helpers.h spu__xfq (two integer mins, bit-exact across all 2^32 patterns). */
static inline __attribute__((always_inline)) __m256 spu_nk_xfq256(__m256 v) {
#if defined(SPU_XFLOAT_RUNTIME)
    extern uint32_t g_spu_xflim[8];
    __m256i x = _mm256_castps_si256(v);
    x = _mm256_min_epu32(x, _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)&g_spu_xflim[0])));
    x = _mm256_min_epi32(x, _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)&g_spu_xflim[4])));
    return _mm256_castsi256_ps(x);
#else
    __m256i x = _mm256_castps_si256(v);
    x = _mm256_min_epu32(x, _mm256_set1_epi32((int)0xFF7FFFFFu));
    x = _mm256_min_epi32(x, _mm256_set1_epi32(0x7F7FFFFF));
    return _mm256_castsi256_ps(x);
#endif
}
#endif

static inline __attribute__((always_inline)) void spu_nk_e3D90_7598(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t dst_m = ctx->gpr[3]._u32[0] & (SPU_LS_MASK & ~0xFu);
    const uint32_t src_m = ctx->gpr[4]._u32[0] & (SPU_LS_MASK & ~0xFu);
    const uint32_t mat_m = ctx->gpr[5]._u32[0] & (SPU_LS_MASK & ~0xFu);

    __m128 bmin_raw, bmax_raw, m0, m1, m2, m3;
#if defined(__AVX2__)
    /* Full 256-bit paired load + bswap + xfq avoids per-vector shuffle/clamp overhead
     * (measured -22% clang / -12% gcc on Zen 2 vs 128-bit SSE). */
    if (__builtin_expect(src_m <= SPU_LS_SIZE - 32u && mat_m <= SPU_LS_SIZE - 64u, 1)) {
        const __m256i bsw256 = _mm256_broadcastsi128_si256(spu_nk_bswap32_mask());
        const __m256 bmm = spu_nk_xfq256(_mm256_castsi256_ps(_mm256_shuffle_epi8(
            _mm256_loadu_si256((const __m256i*)(const void*)(ls + src_m)), bsw256)));
        const __m256 m01 = spu_nk_xfq256(_mm256_castsi256_ps(_mm256_shuffle_epi8(
            _mm256_loadu_si256((const __m256i*)(const void*)(ls + mat_m + 0x00u)), bsw256)));
        const __m256 m23 = spu_nk_xfq256(_mm256_castsi256_ps(_mm256_shuffle_epi8(
            _mm256_loadu_si256((const __m256i*)(const void*)(ls + mat_m + 0x20u)), bsw256)));
        bmin_raw = _mm256_castps256_ps128(bmm);
        bmax_raw = _mm256_extractf128_ps(bmm, 1);
        m0 = _mm256_castps256_ps128(m01);
        m1 = _mm256_extractf128_ps(m01, 1);
        m2 = _mm256_castps256_ps128(m23);
        m3 = _mm256_extractf128_ps(m23, 1);
    } else
#else
    if (__builtin_expect(src_m <= SPU_LS_SIZE - 32u && mat_m <= SPU_LS_SIZE - 64u, 1)) {
        bmin_raw = spu__xfq(spu_nk_ld_f4_raw(ls, src_m + 0x00u));
        bmax_raw = spu__xfq(spu_nk_ld_f4_raw(ls, src_m + 0x10u));
        m0 = spu__xfq(spu_nk_ld_f4_raw(ls, mat_m + 0x00u));
        m1 = spu__xfq(spu_nk_ld_f4_raw(ls, mat_m + 0x10u));
        m2 = spu__xfq(spu_nk_ld_f4_raw(ls, mat_m + 0x20u));
        m3 = spu__xfq(spu_nk_ld_f4_raw(ls, mat_m + 0x30u));
    } else
#endif
    {
        bmin_raw = spu__xfq(spu_nk_ld_f4(ls, src_m + 0x00u));
        bmax_raw = spu__xfq(spu_nk_ld_f4(ls, src_m + 0x10u));
        m0 = spu__xfq(spu_nk_ld_f4(ls, mat_m + 0x00u));
        m1 = spu__xfq(spu_nk_ld_f4(ls, mat_m + 0x10u));
        m2 = spu__xfq(spu_nk_ld_f4(ls, mat_m + 0x20u));
        m3 = spu__xfq(spu_nk_ld_f4(ls, mat_m + 0x30u));
    }

    const __m128 abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    const __m128 am0 = _mm_and_ps(m0, abs_mask);
    const __m128 am1 = _mm_and_ps(m1, abs_mask);
    const __m128 am2 = _mm_and_ps(m2, abs_mask);

    /* Lanes 0..2 only (lane 3 of c and e is unused by tc/te). */
    const __m128 c = _mm_mul_ps(_mm_add_ps(bmin_raw, bmax_raw), _mm_set1_ps(0.5f));
    const __m128 e = _mm_sub_ps(bmax_raw, c);

    const __m128 cx = _mm_shuffle_ps(c, c, 0x00);
    const __m128 cy = _mm_shuffle_ps(c, c, 0x55);
    const __m128 cz = _mm_shuffle_ps(c, c, 0xAA);
    const __m128 ex = _mm_shuffle_ps(e, e, 0x00);
    const __m128 ey = _mm_shuffle_ps(e, e, 0x55);
    const __m128 ez = _mm_shuffle_ps(e, e, 0xAA);

    const __m128 tc = _mm_add_ps(spu_nk_fma_ps(m2, cz, spu_nk_fma_ps(m1, cy, _mm_mul_ps(m0, cx))), m3);
    const __m128 te = spu_nk_fma_ps(ez, am2, spu_nk_fma_ps(ex, am0, _mm_mul_ps(ey, am1)));
    if (__builtin_expect(dst_m <= SPU_LS_SIZE - 32u, 1)) {
#if defined(__AVX2__)
        const __m256i out256 = _mm256_castps_si256(_mm256_insertf128_ps(
            _mm256_castps128_ps256(_mm_sub_ps(tc, te)), _mm_add_ps(tc, te), 1));
        _mm256_storeu_si256((__m256i*)(void*)(ls + dst_m),
            _mm256_shuffle_epi8(out256, _mm256_broadcastsi128_si256(spu_nk_bswap32_mask())));
#else
        spu_nk_st_f4_raw(ls, dst_m + 0x10u, _mm_add_ps(tc, te));
        spu_nk_st_f4_raw(ls, dst_m + 0x00u, _mm_sub_ps(tc, te));
#endif
    } else {
        spu_nk_st_f4(ls, dst_m + 0x10u, _mm_add_ps(tc, te));
        spu_nk_st_f4(ls, dst_m + 0x00u, _mm_sub_ps(tc, te));
    }
}

/* ============================================================================
 * 3. jobmod_50f371dc382d_e3D90 :: func_00004030 (286M calls in w0)
 *    Transform Point3 r3 by 4x4 matrix at ls[r4] -> r3.
 * ============================================================================ */
static inline __attribute__((always_inline)) void spu_nk_e3D90_4030(spu_context* ctx) {
    const uint8_t* __restrict ls = ctx->ls;
    const uint32_t mat_m = ctx->gpr[4]._u32[0] & (SPU_LS_MASK & ~0xFu);
    const __m128 p = spu__xfq(spu__fld(ctx->gpr[3]));
    __m128 m0, m1, m2, m3;
    if (__builtin_expect(mat_m <= SPU_LS_SIZE - 64u, 1)) {
        m0 = spu__xfq(spu_nk_ld_f4_raw(ls, mat_m + 0x00u));
        m1 = spu__xfq(spu_nk_ld_f4_raw(ls, mat_m + 0x10u));
        m2 = spu__xfq(spu_nk_ld_f4_raw(ls, mat_m + 0x20u));
        m3 = spu__xfq(spu_nk_ld_f4_raw(ls, mat_m + 0x30u));
    } else {
        m0 = spu__xfq(spu_nk_ld_f4(ls, mat_m + 0x00u));
        m1 = spu__xfq(spu_nk_ld_f4(ls, mat_m + 0x10u));
        m2 = spu__xfq(spu_nk_ld_f4(ls, mat_m + 0x20u));
        m3 = spu__xfq(spu_nk_ld_f4(ls, mat_m + 0x30u));
    }

    const __m128 px = _mm_shuffle_ps(p, p, 0x00);
    const __m128 py = _mm_shuffle_ps(p, p, 0x55);
    const __m128 pz = _mm_shuffle_ps(p, p, 0xAA);
    const __m128 res = _mm_add_ps(spu_nk_fma_ps(m2, pz, spu_nk_fma_ps(m1, py, _mm_mul_ps(m0, px))), m3);
    ctx->gpr[3] = spu__fst(res);
}

/* ============================================================================
 * 4. jobmod_50f371dc382d_e3D90 :: func_00004778 (+ 4924 / 4960 / 4A3C / 491C)
 *    (#1 hottest function chain in the entire game: >1.1 BILLION executions in w0!)
 *    Tests AABB at ls[r4] (min, max) against:
 *      Phase 1: 4 frustum planes linked via node += (word1 << 5)
 *      Phase 2: Occlusion BSP tree walk with local stack
 *    Returns r3 = splat(1) if visible, splat(0) if culled.
 * ============================================================================ */
static inline __attribute__((always_inline)) void spu_nk_e3D90_4778(spu_context* ctx) {
    const uint8_t* __restrict ls = ctx->ls;
    uint32_t node = ctx->gpr[3]._u32[0];
    const uint32_t aabb = ctx->gpr[4]._u32[0];

    const __m128 bmin = spu__xfq(spu_nk_ld_f4(ls, aabb + 0x00u));
    const __m128 bmax = spu__xfq(spu_nk_ld_f4(ls, aabb + 0x10u));

    /* Phase 1: 4 frustum planes. Each rejects if d > ((hi.x + hi.y) + hi.z).
     * pl/bmin/bmax are finite after spu__xfq so products can never be NaN,
     * making maxps/minps exact (sign of +-0.0 cannot change > comparisons). */
    for (int i = 0; i < 4; i++) {
        const __m128 pl = spu__xfq(spu_nk_ld_f4(ls, node));
        const uint32_t step = spu_nk_rd32_be(ls, node + 0x14u);
        const __m128 pmin = _mm_mul_ps(pl, bmin);
        const __m128 pmax = _mm_mul_ps(pl, bmax);
        const __m128 hi = _mm_max_ps(pmin, pmax);
        const __m128 hy = _mm_shuffle_ps(hi, hi, 0x55);
        const __m128 hz = _mm_shuffle_ps(hi, hi, 0xAA);
        const __m128 pd = _mm_shuffle_ps(pl, pl, 0xFF);
        const float max_dot = _mm_cvtss_f32(_mm_add_ss(_mm_add_ss(hi, hy), hz));
        const float d = _mm_cvtss_f32(pd);
        if (d > max_dot) {
            ctx->gpr[3] = spu_il(0);
            return;
        }
        node += (step << 5);
    }

    /* Phase 2: Occlusion BSP tree traversal (replaces 4924 + 4960 + 4A3C + 491C). */
    uint32_t stk[256];
    uint32_t sp = 0;
    for (;;) {
        const __m128 pl = spu__xfq(spu_nk_ld_f4(ls, node));
        const __m128 pmin = _mm_mul_ps(pl, bmin);
        const __m128 pmax = _mm_mul_ps(pl, bmax);
        const __m128 lo = _mm_min_ps(pmin, pmax);

        const __m128 pd = _mm_shuffle_ps(pl, pl, 0xFF);
        const __m128 lo_sum = _mm_add_ss(_mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 0x55)), _mm_shuffle_ps(lo, lo, 0xAA));
        const float min_dot = _mm_cvtss_f32(_mm_sub_ss(lo_sum, pd));

        if (min_dot > 0.0f) {
            const uint32_t pos_off = spu_nk_rd32_be(ls, node + 0x14u);
            if (pos_off == 0u) {
                ctx->gpr[3] = spu_il(1);
                return;
            }
            node += (pos_off << 5);
        } else {
            const __m128 hi = _mm_max_ps(pmin, pmax);
            const __m128 hi_sum = _mm_add_ss(_mm_add_ss(hi, _mm_shuffle_ps(hi, hi, 0x55)), _mm_shuffle_ps(hi, hi, 0xAA));
            const float max_dot = _mm_cvtss_f32(_mm_sub_ss(hi_sum, pd));
            const uint32_t neg_off = spu_nk_rd32_be(ls, node + 0x10u);
            if (0.0f > max_dot) {
                if (neg_off != 0u) {
                    node += (neg_off << 5);
                } else if (sp == 0u) {
                    ctx->gpr[3] = spu_il(0);
                    return;
                } else {
                    node = stk[--sp];
                }
            } else {
                if (neg_off != 0u && sp < 256u) {
                    stk[sp++] = node + (neg_off << 5);
                }
                const uint32_t pos_off = spu_nk_rd32_be(ls, node + 0x14u);
                if (pos_off == 0u) {
                    ctx->gpr[3] = spu_il(1);
                    return;
                }
                node += (pos_off << 5);
            }
        }
    }
}

/* ============================================================================
 * 5. jobmod_d46637430ef9_e5BB8 :: func_00009390 (hundreds of millions of calls in w6/w10)
 *    Scalar FP16 (low 16 bits of r3._u32[0]) -> Float32 in r3._u32[0].
 *    Matches original lifted 9390 bit-for-bit across all 65,536 uint16 values.
 * ============================================================================ */
static inline __attribute__((always_inline)) void spu_nk_e5BB8_9390(spu_context* ctx) {
    const uint32_t h = ctx->gpr[3]._u32[0] & 0xFFFFu;
    const uint32_t s = (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = (h & 0x03FFu) << 13;
    const uint32_t out = s | (e ? ((e + 112u) << 23) : 0u) | m;
    ctx->gpr[3]._u32[0] = out;
}

static inline __attribute__((always_inline)) uint16_t spu_nk_rd16_be(const uint8_t* ls, uint32_t addr) {
    uint16_t v;
    memcpy(&v, ls + (addr & SPU_LS_MASK), 2);
    return __builtin_bswap16(v);
}

static inline __attribute__((always_inline)) void spu_nk_wr16_be(uint8_t* ls, uint32_t addr, uint16_t v) {
    uint16_t b = __builtin_bswap16(v);
    memcpy(ls + (addr & SPU_LS_MASK), &b, 2);
}

static inline __attribute__((always_inline)) uint32_t spu_nk_fp16_to_f32_u32(uint32_t h) {
    const uint32_t s = (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = (h & 0x03FFu) << 13;
    return s | (e ? ((e + 112u) << 23) : 0u) | m;
}

static inline __attribute__((always_inline)) uint16_t spu_nk_f32_to_fp16_u16(uint32_t u) {
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t r = (u >> 13) | (u << 19);
    const uint32_t exp = r & 0x3FC00u;
    const uint32_t mant = r & 0x03FFu;
    uint32_t e16 = 0u;
    if ((int32_t)exp > 0) {
        int32_t eb = (int32_t)(exp + 0xFFFE4000u);
        if (eb <= 0x0400) eb = 0x0400;
        if (eb > 0x7C00)  eb = 0x7C00;
        e16 = (uint32_t)eb;
    }
    return (uint16_t)(sign | e16 | mant);
}

/* ============================================================================
 * 6. jobmod_d46637430ef9_e5BB8 :: func_00009888 (199M calls in Wave 14 PGO)
 *    Unpack 3x big-endian FP16 at ls[r3..r3+5] -> vec3 float32 in r3 (w=0).
 *    Verified 50,000/50,000 100% bit-exact against lifted e5BB8::9888.
 * ============================================================================ */
static inline __attribute__((always_inline)) void spu_nk_e5BB8_9888(spu_context* ctx) {
    const uint8_t* __restrict ls = ctx->ls;
    const uint32_t addr = ctx->gpr[3]._u32[0] & SPU_LS_MASK;
    uint32_t h01;
    uint16_t h2;
    if (__builtin_expect(addr <= SPU_LS_SIZE - 6u, 1)) {
        memcpy(&h01, ls + addr, 4);
        memcpy(&h2, ls + addr + 4u, 2);
    } else {
        const uint8_t b0 = ls[addr];
        const uint8_t b1 = ls[(addr + 1u) & SPU_LS_MASK];
        const uint8_t b2 = ls[(addr + 2u) & SPU_LS_MASK];
        const uint8_t b3 = ls[(addr + 3u) & SPU_LS_MASK];
        const uint8_t b4 = ls[(addr + 4u) & SPU_LS_MASK];
        const uint8_t b5 = ls[(addr + 5u) & SPU_LS_MASK];
        h01 = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
        h2  = (uint16_t)((uint32_t)b4 | ((uint32_t)b5 << 8));
    }
    const __m128i raw = _mm_insert_epi16(_mm_cvtsi32_si128((int)h01), (int)h2, 2);
    const __m128i h = _mm_shuffle_epi8(raw, _mm_setr_epi8(
        1, 0, -1, -1,  3, 2, -1, -1,  5, 4, -1, -1,  -1, -1, -1, -1));
    const __m128i sign = _mm_slli_epi32(_mm_and_si128(h, _mm_set1_epi32(0x8000)), 16);
    const __m128i exp  = _mm_and_si128(_mm_srli_epi32(h, 10), _mm_set1_epi32(0x1F));
    const __m128i mant = _mm_slli_epi32(_mm_and_si128(h, _mm_set1_epi32(0x03FF)), 13);
    const __m128i nz   = _mm_cmpgt_epi32(exp, _mm_setzero_si128());
    const __m128i fexp = _mm_and_si128(nz, _mm_slli_epi32(_mm_add_epi32(exp, _mm_set1_epi32(112)), 23));
    const __m128i out  = _mm_or_si128(_mm_or_si128(sign, fexp), mant);
    _mm_store_si128((__m128i*)&ctx->gpr[3], out);
}

/* ============================================================================
 * 7. jobmod_d46637430ef9_e5BB8 :: func_00009640 (199M calls in Wave 14 PGO)
 *    Pack vec3 float32 r4 -> 3x big-endian FP16 at ls[r3..r3+5].
 *    Verified 50,000/50,000 100% bit-exact against lifted e5BB8::9640.
 * ============================================================================ */
static inline __attribute__((always_inline)) void spu_nk_e5BB8_9640(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t addr = ctx->gpr[3]._u32[0] & SPU_LS_MASK;
    const __m128i vu = _mm_load_si128((const __m128i*)&ctx->gpr[4]);
    const __m128i vsign = _mm_and_si128(_mm_srli_epi32(vu, 16), _mm_set1_epi32(0x8000));
    const __m128i vr    = _mm_or_si128(_mm_srli_epi32(vu, 13), _mm_slli_epi32(vu, 19));
    const __m128i vexp  = _mm_and_si128(vr, _mm_set1_epi32(0x3FC00));
    const __m128i vmant = _mm_and_si128(vr, _mm_set1_epi32(0x03FF));
    const __m128i vnz   = _mm_cmpgt_epi32(vexp, _mm_setzero_si128());
    const __m128i veb0  = _mm_add_epi32(vexp, _mm_set1_epi32((int)0xFFFE4000u));
    const __m128i veb   = _mm_min_epi32(_mm_max_epi32(veb0, _mm_set1_epi32(0x0400)), _mm_set1_epi32(0x7C00));
    const __m128i ve16  = _mm_and_si128(vnz, veb);
    const __m128i vres  = _mm_or_si128(_mm_or_si128(vsign, ve16), vmant);
    const __m128i vpk   = _mm_shuffle_epi8(vres, _mm_setr_epi8(1,0, 5,4, 9,8, -1,-1, -1,-1,-1,-1, -1,-1,-1,-1));
    const uint64_t pk64 = (uint64_t)_mm_cvtsi128_si64(vpk);
    const uint32_t p0   = (uint32_t)pk64;
    const uint16_t p1   = (uint16_t)(pk64 >> 32);
    if (__builtin_expect(addr <= SPU_LS_SIZE - 6u, 1)) {
        memcpy(ls + addr, &p0, 4);
        memcpy(ls + addr + 4u, &p1, 2);
    } else {
        for (uint32_t k = 0; k < 6u; k++) {
            ls[(addr + k) & SPU_LS_MASK] = (uint8_t)(pk64 >> (k * 8u));
        }
    }
}

/* ============================================================================
 * 8. jobmod_d46637430ef9_e5BB8 :: func_00008E30 (197M calls in Wave 14 PGO)
 *    Axis-angle (axis=r4, angle=r5.x) -> 4x4 rotation matrix at ls[r3..r3+63].
 *    Preserves exact SPU quadrant reduction & minimax sin/cos polynomial.
 *    Verified 50,000/50,000 100% bit-exact against lifted e5BB8::8E30.
 * ============================================================================ */
static inline __attribute__((always_inline)) void spu_nk_e5BB8_8E30(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t dst_m = ctx->gpr[3]._u32[0] & (SPU_LS_MASK & ~0xFu);
    const __m128 axis_raw = spu__xfq(spu__fld(ctx->gpr[4]));
    const __m128 axis = _mm_and_ps(axis_raw, _mm_castsi128_ps(_mm_setr_epi32(-1, -1, -1, 0)));
    const float ang = _mm_cvtss_f32(spu__xfq(_mm_set_ss(ctx->gpr[5]._f32[0])));

    const float k_2_pi    = 0.6366197466850281f;   /* 0x3F22F983 */
    const float k_pi_2_hi = 1.5707961320877075f;   /* 0x3FC90FD9 */
    const float k_pi_2_lo = 7.549789948768648e-8f; /* 0x33A22168 */
    const float scaled = ang * k_2_pi;
    uint32_t sb; memcpy(&sb, &scaled, 4);
    const float biased = scaled + ((sb & 0x80000000u) ? -0.5f : 0.5f);
    const int32_t q = (int32_t)biased;
    const float fq = (float)q;
    const float x = spu_nk_fma1(-fq, k_pi_2_lo, spu_nk_fma1(-fq, k_pi_2_hi, ang));
    const float x2 = x * x;
    const float x3 = x2 * x;
    float c_c3, c_c2, c_c1, c_s3, c_s2, c_s1;
    uint32_t u_c3 = 0xBAB24992u, u_c2 = 0x3D2AA035u, u_c1 = 0xBEFFFFDFu;
    uint32_t u_s3 = 0xB94C8C6Du, u_s2 = 0x3C088342u, u_s1 = 0xBE2AAAA1u;
    memcpy(&c_c3, &u_c3, 4); memcpy(&c_c2, &u_c2, 4); memcpy(&c_c1, &u_c1, 4);
    memcpy(&c_s3, &u_s3, 4); memcpy(&c_s2, &u_s2, 4); memcpy(&c_s1, &u_s1, 4);
    /* Scalar parallel Horner + 128-bit stores beat 2-lane SIMD / 256-bit stores
     * on Zen 2 (measured 11.69 ns/op vs 12.01-13.85 ns/op with randomized angles). */
    const float pc = spu_nk_fma1(spu_nk_fma1(spu_nk_fma1(x2, c_c3, c_c2), x2, c_c1), x2, 1.0f);
    const float ps = spu_nk_fma1(spu_nk_fma1(spu_nk_fma1(x2, c_s3, c_s2), x2, c_s1), x3, x);
    const uint32_t q0 = (uint32_t)q & 3u;
    const uint32_t q1 = (q0 + 1u) & 3u;
    float s = ((q0 & 1u) == 0u) ? ps : pc;
    if (q0 & 2u) s = -s;
    float c = ((q1 & 1u) == 0u) ? ps : pc;
    if (q1 & 2u) c = -c;

    const __m128 vs = _mm_set1_ps(s);
    const __m128 vc = _mm_set_ss(c);
    const __m128 omc = _mm_set1_ps(1.0f - c);
    const __m128 ax_s  = _mm_mul_ps(axis, vs);
    const __m128 nax_s = _mm_xor_ps(ax_s, _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u)));
    const __m128 ax_x = _mm_shuffle_ps(axis, axis, 0x00);
    const __m128 ax_y = _mm_shuffle_ps(axis, axis, 0x55);
    const __m128 ax_z = _mm_shuffle_ps(axis, axis, 0xAA);

    /* Build skew+diag basis purely in SIMD, zeroing lane 3 to exact +0.0f. */
    const __m128 b0 = _mm_insert_ps(_mm_shuffle_ps(ax_s,  nax_s, _MM_SHUFFLE(3, 1, 2, 0)), vc, 0x08); /* ( c,  sz, -sy, 0) */
    const __m128 b1 = _mm_insert_ps(_mm_shuffle_ps(nax_s, ax_s,  _MM_SHUFFLE(3, 0, 0, 2)), vc, 0x18); /* (-sz,  c,  sx, 0) */
    const __m128 b2 = _mm_insert_ps(_mm_insert_ps(_mm_shuffle_ps(nax_s, nax_s, 0x00), ax_s, 0x48), vc, 0x20); /* ( sy, -sx,  c, 0) */

    const __m128 r0 = spu_nk_fma_ps(_mm_mul_ps(axis, ax_x), omc, b0);
    const __m128 r1 = spu_nk_fma_ps(_mm_mul_ps(axis, ax_y), omc, b1);
    const __m128 r2 = spu_nk_fma_ps(_mm_mul_ps(axis, ax_z), omc, b2);
    const __m128i r3_be = _mm_setr_epi32(0, 0, 0, 0x0000803F); /* (0, 0, 0, 1.0f) in BE */
    if (__builtin_expect(dst_m <= SPU_LS_SIZE - 64u, 1)) {
        spu_nk_st_f4_raw(ls, dst_m + 0x00u, r0);
        spu_nk_st_f4_raw(ls, dst_m + 0x10u, r1);
        spu_nk_st_f4_raw(ls, dst_m + 0x20u, r2);
        _mm_storeu_si128((__m128i*)(ls + dst_m + 0x30u), r3_be);
    } else {
        spu_nk_st_f4(ls, dst_m + 0x00u, r0);
        spu_nk_st_f4(ls, dst_m + 0x10u, r1);
        spu_nk_st_f4(ls, dst_m + 0x20u, r2);
        _mm_storeu_si128((__m128i*)(ls + ((dst_m + 0x30u) & (SPU_LS_MASK & ~0xFu))), r3_be);
    }
}

#endif /* __SSE4_1__ && SPU__FSIMD */

/* ============================================================================
 * Wave 17a / Wave 30: Inline fast-path for pure MFC_GET / GETB / GETF DMA leaf
 * wrappers (e.g. eDF40::00011A80_leaf -- 75M GETs per 10s, 71% <= 128 bytes!).
 * Bypasses 5 cross-TU spu_wrch() calls + mfc_for() + mfc_submit() + tag RMW
 * AND replaces CRT memcpy with inline AVX2/SSE2 vector loads/stores when all
 * fast-path invariants hold. 100% cross-vendor portable (AMD/Intel/NVIDIA).
 * ============================================================================ */
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

static inline __attribute__((always_inline)) void spu_nk_dma_copy(
    uint8_t* d, const uint8_t* s, uint32_t n)
{
#if defined(__AVX2__)
    switch (n) {
    case 128u: {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(const void*)(s +  0u));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(const void*)(s + 32u));
        __m256i v2 = _mm256_loadu_si256((const __m256i*)(const void*)(s + 64u));
        __m256i v3 = _mm256_loadu_si256((const __m256i*)(const void*)(s + 96u));
        _mm256_storeu_si256((__m256i*)(void*)(d +  0u), v0);
        _mm256_storeu_si256((__m256i*)(void*)(d + 32u), v1);
        _mm256_storeu_si256((__m256i*)(void*)(d + 64u), v2);
        _mm256_storeu_si256((__m256i*)(void*)(d + 96u), v3);
        return;
    }
    case 112u: {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(const void*)(s +  0u));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(const void*)(s + 32u));
        __m256i v2 = _mm256_loadu_si256((const __m256i*)(const void*)(s + 64u));
        __m128i v3 = _mm_loadu_si128((const __m128i*)(const void*)(s + 96u));
        _mm256_storeu_si256((__m256i*)(void*)(d +  0u), v0);
        _mm256_storeu_si256((__m256i*)(void*)(d + 32u), v1);
        _mm256_storeu_si256((__m256i*)(void*)(d + 64u), v2);
        _mm_storeu_si128((__m128i*)(void*)(d + 96u), v3);
        return;
    }
    case 96u: {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(const void*)(s +  0u));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(const void*)(s + 32u));
        __m256i v2 = _mm256_loadu_si256((const __m256i*)(const void*)(s + 64u));
        _mm256_storeu_si256((__m256i*)(void*)(d +  0u), v0);
        _mm256_storeu_si256((__m256i*)(void*)(d + 32u), v1);
        _mm256_storeu_si256((__m256i*)(void*)(d + 64u), v2);
        return;
    }
    case 80u: {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(const void*)(s +  0u));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(const void*)(s + 32u));
        __m128i v2 = _mm_loadu_si128((const __m128i*)(const void*)(s + 64u));
        _mm256_storeu_si256((__m256i*)(void*)(d +  0u), v0);
        _mm256_storeu_si256((__m256i*)(void*)(d + 32u), v1);
        _mm_storeu_si128((__m128i*)(void*)(d + 64u), v2);
        return;
    }
    case 64u: {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(const void*)(s +  0u));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(const void*)(s + 32u));
        _mm256_storeu_si256((__m256i*)(void*)(d +  0u), v0);
        _mm256_storeu_si256((__m256i*)(void*)(d + 32u), v1);
        return;
    }
    case 48u: {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(const void*)(s +  0u));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(const void*)(s + 32u));
        _mm256_storeu_si256((__m256i*)(void*)(d +  0u), v0);
        _mm_storeu_si128((__m128i*)(void*)(d + 32u), v1);
        return;
    }
    case 32u: {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(const void*)(s +  0u));
        _mm256_storeu_si256((__m256i*)(void*)(d +  0u), v0);
        return;
    }
    case 16u: {
        __m128i v0 = _mm_loadu_si128((const __m128i*)(const void*)(s +  0u));
        _mm_storeu_si128((__m128i*)(void*)(d +  0u), v0);
        return;
    }
    case  8u: __builtin_memcpy(d, s, 8); return;
    case  4u: __builtin_memcpy(d, s, 4); return;
    case  2u: __builtin_memcpy(d, s, 2); return;
    case  1u: *d = *s; return;
    default: break;
    }
    if (__builtin_expect(n > 128u && (n & 15u) == 0u, 1)) {
        uint32_t off = 0u;
        for (; off + 128u <= n; off += 128u) {
            __m256i v0 = _mm256_loadu_si256((const __m256i*)(const void*)(s + off +  0u));
            __m256i v1 = _mm256_loadu_si256((const __m256i*)(const void*)(s + off + 32u));
            __m256i v2 = _mm256_loadu_si256((const __m256i*)(const void*)(s + off + 64u));
            __m256i v3 = _mm256_loadu_si256((const __m256i*)(const void*)(s + off + 96u));
            _mm256_storeu_si256((__m256i*)(void*)(d + off +  0u), v0);
            _mm256_storeu_si256((__m256i*)(void*)(d + off + 32u), v1);
            _mm256_storeu_si256((__m256i*)(void*)(d + off + 64u), v2);
            _mm256_storeu_si256((__m256i*)(void*)(d + off + 96u), v3);
        }
        for (; off + 32u <= n; off += 32u) {
            __m256i v0 = _mm256_loadu_si256((const __m256i*)(const void*)(s + off));
            _mm256_storeu_si256((__m256i*)(void*)(d + off), v0);
        }
        if (off < n) {
            __m128i v0 = _mm_loadu_si128((const __m128i*)(const void*)(s + off));
            _mm_storeu_si128((__m128i*)(void*)(d + off), v0);
        }
        return;
    }
#elif defined(__SSE2__)
    switch (n) {
    case 128u: {
        __m128i v0 = _mm_loadu_si128((const __m128i*)(const void*)(s +   0u));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(const void*)(s +  16u));
        __m128i v2 = _mm_loadu_si128((const __m128i*)(const void*)(s +  32u));
        __m128i v3 = _mm_loadu_si128((const __m128i*)(const void*)(s +  48u));
        __m128i v4 = _mm_loadu_si128((const __m128i*)(const void*)(s +  64u));
        __m128i v5 = _mm_loadu_si128((const __m128i*)(const void*)(s +  80u));
        __m128i v6 = _mm_loadu_si128((const __m128i*)(const void*)(s +  96u));
        __m128i v7 = _mm_loadu_si128((const __m128i*)(const void*)(s + 112u));
        _mm_storeu_si128((__m128i*)(void*)(d +   0u), v0);
        _mm_storeu_si128((__m128i*)(void*)(d +  16u), v1);
        _mm_storeu_si128((__m128i*)(void*)(d +  32u), v2);
        _mm_storeu_si128((__m128i*)(void*)(d +  48u), v3);
        _mm_storeu_si128((__m128i*)(void*)(d +  64u), v4);
        _mm_storeu_si128((__m128i*)(void*)(d +  80u), v5);
        _mm_storeu_si128((__m128i*)(void*)(d +  96u), v6);
        _mm_storeu_si128((__m128i*)(void*)(d + 112u), v7);
        return;
    }
    case 112u: {
        __m128i v0 = _mm_loadu_si128((const __m128i*)(const void*)(s +  0u));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(const void*)(s + 16u));
        __m128i v2 = _mm_loadu_si128((const __m128i*)(const void*)(s + 32u));
        __m128i v3 = _mm_loadu_si128((const __m128i*)(const void*)(s + 48u));
        __m128i v4 = _mm_loadu_si128((const __m128i*)(const void*)(s + 64u));
        __m128i v5 = _mm_loadu_si128((const __m128i*)(const void*)(s + 80u));
        __m128i v6 = _mm_loadu_si128((const __m128i*)(const void*)(s + 96u));
        _mm_storeu_si128((__m128i*)(void*)(d +  0u), v0);
        _mm_storeu_si128((__m128i*)(void*)(d + 16u), v1);
        _mm_storeu_si128((__m128i*)(void*)(d + 32u), v2);
        _mm_storeu_si128((__m128i*)(void*)(d + 48u), v3);
        _mm_storeu_si128((__m128i*)(void*)(d + 64u), v4);
        _mm_storeu_si128((__m128i*)(void*)(d + 80u), v5);
        _mm_storeu_si128((__m128i*)(void*)(d + 96u), v6);
        return;
    }
    case 96u: {
        __m128i v0 = _mm_loadu_si128((const __m128i*)(const void*)(s +  0u));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(const void*)(s + 16u));
        __m128i v2 = _mm_loadu_si128((const __m128i*)(const void*)(s + 32u));
        __m128i v3 = _mm_loadu_si128((const __m128i*)(const void*)(s + 48u));
        __m128i v4 = _mm_loadu_si128((const __m128i*)(const void*)(s + 64u));
        __m128i v5 = _mm_loadu_si128((const __m128i*)(const void*)(s + 80u));
        _mm_storeu_si128((__m128i*)(void*)(d +  0u), v0);
        _mm_storeu_si128((__m128i*)(void*)(d + 16u), v1);
        _mm_storeu_si128((__m128i*)(void*)(d + 32u), v2);
        _mm_storeu_si128((__m128i*)(void*)(d + 48u), v3);
        _mm_storeu_si128((__m128i*)(void*)(d + 64u), v4);
        _mm_storeu_si128((__m128i*)(void*)(d + 80u), v5);
        return;
    }
    case 80u: {
        __m128i v0 = _mm_loadu_si128((const __m128i*)(const void*)(s +  0u));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(const void*)(s + 16u));
        __m128i v2 = _mm_loadu_si128((const __m128i*)(const void*)(s + 32u));
        __m128i v3 = _mm_loadu_si128((const __m128i*)(const void*)(s + 48u));
        __m128i v4 = _mm_loadu_si128((const __m128i*)(const void*)(s + 64u));
        _mm_storeu_si128((__m128i*)(void*)(d +  0u), v0);
        _mm_storeu_si128((__m128i*)(void*)(d + 16u), v1);
        _mm_storeu_si128((__m128i*)(void*)(d + 32u), v2);
        _mm_storeu_si128((__m128i*)(void*)(d + 48u), v3);
        _mm_storeu_si128((__m128i*)(void*)(d + 64u), v4);
        return;
    }
    case 64u: {
        __m128i v0 = _mm_loadu_si128((const __m128i*)(const void*)(s +  0u));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(const void*)(s + 16u));
        __m128i v2 = _mm_loadu_si128((const __m128i*)(const void*)(s + 32u));
        __m128i v3 = _mm_loadu_si128((const __m128i*)(const void*)(s + 48u));
        _mm_storeu_si128((__m128i*)(void*)(d +  0u), v0);
        _mm_storeu_si128((__m128i*)(void*)(d + 16u), v1);
        _mm_storeu_si128((__m128i*)(void*)(d + 32u), v2);
        _mm_storeu_si128((__m128i*)(void*)(d + 48u), v3);
        return;
    }
    case 48u: {
        __m128i v0 = _mm_loadu_si128((const __m128i*)(const void*)(s +  0u));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(const void*)(s + 16u));
        __m128i v2 = _mm_loadu_si128((const __m128i*)(const void*)(s + 32u));
        _mm_storeu_si128((__m128i*)(void*)(d +  0u), v0);
        _mm_storeu_si128((__m128i*)(void*)(d + 16u), v1);
        _mm_storeu_si128((__m128i*)(void*)(d + 32u), v2);
        return;
    }
    case 32u: {
        __m128i v0 = _mm_loadu_si128((const __m128i*)(const void*)(s +  0u));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(const void*)(s + 16u));
        _mm_storeu_si128((__m128i*)(void*)(d +  0u), v0);
        _mm_storeu_si128((__m128i*)(void*)(d + 16u), v1);
        return;
    }
    case 16u: {
        __m128i v0 = _mm_loadu_si128((const __m128i*)(const void*)(s +  0u));
        _mm_storeu_si128((__m128i*)(void*)(d +  0u), v0);
        return;
    }
    case  8u: __builtin_memcpy(d, s, 8); return;
    case  4u: __builtin_memcpy(d, s, 4); return;
    case  2u: __builtin_memcpy(d, s, 2); return;
    case  1u: *d = *s; return;
    default: break;
    }
#endif
    memcpy(d, s, n);
}

static inline __attribute__((always_inline)) void spu_dma_get_inline(
    spu_context* ctx, uint32_t lsa, uint32_t ea, uint32_t size, uint32_t tag, uint32_t cmd)
{
    extern uint8_t* vm_base;
    extern uint8_t g_vm_page_bitmap[65536 / 8];
    extern int g_spu_dma_fast;
    extern int g_spu_ovl_fast_skip;
    extern volatile int g_occ_live;
    extern int g_spu_ls_watch_n;
    extern volatile int g_ab_mask;

    const uint32_t m_lsa = lsa & SPU_LS_MASK;
    if (__builtin_expect(
            (size - 1u) < 16384u &&
            (uint32_t)(ea - 0x10000u) <= (0xFFFF0000u - size) &&
            (ea >> 28) != 0xCu &&
            m_lsa + size <= SPU_LS_SIZE &&
            (size < 512u || m_lsa >= 0x8000u) &&
            (ctx->mfc_eah | ctx->list_stall_mask |
             (uint32_t)(ctx->resident_code[0].image_id | ctx->resident_code[1].image_id |
                        ctx->resident_code[2].image_id | ctx->resident_code[3].image_id)) == 0u &&
            !(ctx->image_id == 2 && m_lsa == 0xC00u) &&
            vm_base != NULL &&
            ((g_spu_dma_fast ^ 1) | (g_spu_ovl_fast_skip ^ 1) | g_occ_live | g_spu_ls_watch_n) == 0 &&
            !(g_ab_mask & 1), 1)) {
        const uint32_t pg0 = ea >> 16;
        const uint32_t pg1 = (ea + size - 1u) >> 16;
        uint32_t ok = (g_vm_page_bitmap[pg0 >> 3] >> (pg0 & 7u)) & 1u;
        if (__builtin_expect(pg1 != pg0, 0))
            ok &= (g_vm_page_bitmap[pg1 >> 3] >> (pg1 & 7u)) & 1u;
        if (__builtin_expect(ok != 0u, 1)) {
            ctx->mfc_lsa = lsa;
            ctx->mfc_eal = ea;
            ctx->mfc_size = size;
            ctx->mfc_tag = tag & 0x1Fu;
            spu_nk_dma_copy(ctx->ls + m_lsa, vm_base + ea, size);
            return;
        }
    }
    ctx->int_enable = 0;
    spu_wrch(ctx, MFC_LSA,   spu_make_preferred_u32(lsa));
    spu_wrch(ctx, MFC_EAL,   spu_make_preferred_u32(ea));
    spu_wrch(ctx, MFC_Size,  spu_make_preferred_u32(size));
    spu_wrch(ctx, MFC_TagID, spu_make_preferred_u32(tag));
    spu_wrch(ctx, MFC_Cmd,   spu_il((int32_t)cmd));
    ctx->int_enable = 1;
}

#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD
/* ============================================================================
 * eC2C0 :: func_0000F620 (local-store quadword fill loop)
 *   do { r2 = spu_ai(r2, -16); ls_write128(r5.w0, r8); r5 = spu_ai(r5, 16); }
 *   while (r2.w0 != 0);
 * Fast path when r2.w0 is a multiple of 16. Every iteration stores the same
 * r8, so at most one full pass over the 16384 16-byte LS slots is needed
 * (x == 0 wraps after 2^28 iterations and leaves r2/r5 unchanged, matching
 * x = 0 below). Non-multiples fall through to the lifted loop.
 * ============================================================================ */
static inline __attribute__((always_inline)) int spu_nk_eC2C0_F620(spu_context* ctx) {
    const u128 r2 = ctx->gpr[2];
    const u128 r5 = ctx->gpr[5];
    const uint32_t x = r2._u32[0];
    if (__builtin_expect((x & 15u) != 0u, 0)) return 0;
    uint32_t n = x >> 4;
    if (n == 0u || n > 16384u) n = 16384u;
    __m128i v;
    memcpy(&v, &ctx->gpr[8], 16);
    v = _mm_shuffle_epi8(v, spu_nk_bswap32_mask());
    uint8_t* ls = ctx->ls;
#if defined(PS3RECOMP_BLOOD_HYBRID_H)
    if (blood_hybrid_enabled(BLOOD_MOD_PPU_SPU_CPU)) {
        uint8_t pat16[16];
        _mm_storeu_si128((__m128i*)(void*)pat16, v);
        uint32_t out_st[2] = { 0u, 0u };
        if (blood_hybrid_spu_eC2C0_F620(ls, SPU_LS_SIZE, r5._u32[0], x, pat16, out_st)) {
            u128 nr2 = r2, nr5 = r5;
            for (int i = 0; i < 4; i++) {
                nr2._u32[i] -= x;
                nr5._u32[i] += x;
            }
            ctx->gpr[2] = nr2;
            ctx->gpr[5] = nr5;
            return 1;
        }
    }
#endif
    const uint32_t off = r5._u32[0] & (SPU_LS_MASK & ~0xFu);
    const uint32_t slots_to_end = (SPU_LS_SIZE - off) >> 4;
    if (__builtin_expect(n <= slots_to_end, 1)) {
        uint8_t* p = ls + off;
        uint32_t i = 0;
#if defined(__AVX2__)
        const __m256i v32 = _mm256_broadcastsi128_si256(v);
        for (; i + 7u < n; i += 8u) {
            uint8_t* q = p + (size_t)i * 16u;
            _mm256_storeu_si256((__m256i*)(void*)(q +  0u), v32);
            _mm256_storeu_si256((__m256i*)(void*)(q + 32u), v32);
            _mm256_storeu_si256((__m256i*)(void*)(q + 64u), v32);
            _mm256_storeu_si256((__m256i*)(void*)(q + 96u), v32);
        }
        for (; i + 1u < n; i += 2u)
            _mm256_storeu_si256((__m256i*)(void*)(p + (size_t)i * 16u), v32);
#endif
        for (; i < n; i++)
            _mm_storeu_si128((__m128i*)(void*)(p + (size_t)i * 16u), v);
    } else {
        uint32_t addr = off;
        for (uint32_t i = 0; i < n; i++) {
            _mm_storeu_si128((__m128i*)(void*)(ls + addr), v);
            addr = (addr + 16u) & (SPU_LS_MASK & ~0xFu);
        }
    }
    u128 nr2 = r2, nr5 = r5;
    for (int i = 0; i < 4; i++) {
        nr2._u32[i] -= x;
        nr5._u32[i] += x;
    }
    ctx->gpr[2] = nr2;
    ctx->gpr[5] = nr5;
    return 1;
}
#endif /* __SSE4_1__ && SPU__FSIMD */

#endif /* SPU_NATIVE_KERNELS_H */
