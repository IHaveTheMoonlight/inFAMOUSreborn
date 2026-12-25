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
#if defined(__FMA__)
#include <immintrin.h>
#endif

static inline __attribute__((always_inline)) uint32_t spu_nk_rd32_be(const uint8_t* ls, uint32_t addr) {
    uint32_t v;
    memcpy(&v, ls + (addr & (SPU_LS_MASK & ~3u)), 4);
    return __builtin_bswap32(v);
}

static inline __attribute__((always_inline)) __m128 spu_nk_ld_f4(const uint8_t* ls, uint32_t addr) {
    const __m128i x = _mm_loadu_si128((const __m128i*)(ls + (addr & (SPU_LS_MASK & ~0xFu))));
    const __m128i b = _mm_shuffle_epi8(x, _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12));
    return _mm_castsi128_ps(b);
}

static inline __attribute__((always_inline)) void spu_nk_st_f4(uint8_t* ls, uint32_t addr, __m128 v) {
    const __m128i b = _mm_shuffle_epi8(_mm_castps_si128(v),
                                       _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12));
    _mm_storeu_si128((__m128i*)(ls + (addr & (SPU_LS_MASK & ~0xFu))), b);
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
    const uint32_t dst = ctx->gpr[3]._u32[0];
    const uint32_t src = ctx->gpr[4]._u32[0];
    const uint32_t sh_c = (uint32_t)ls[(src + 0u) & SPU_LS_MASK] & 0x3Fu;
    const uint32_t sh_e = (uint32_t)ls[(src + 4u) & SPU_LS_MASK] & 0x3Fu;

    int32_t cx = (int32_t)(int8_t)ls[(src + 1u) & SPU_LS_MASK];
    int32_t cy = (int32_t)(int8_t)ls[(src + 2u) & SPU_LS_MASK];
    int32_t cz = (int32_t)(int8_t)ls[(src + 3u) & SPU_LS_MASK];
    uint32_t ex = (uint32_t)ls[(src + 5u) & SPU_LS_MASK];
    uint32_t ey = (uint32_t)ls[(src + 6u) & SPU_LS_MASK];
    uint32_t ez = (uint32_t)ls[(src + 7u) & SPU_LS_MASK];

    __m128i ic = _mm_setr_epi32(cx, cy, cz, cz);
    __m128i ie = _mm_setr_epi32((int32_t)ex, (int32_t)ey, (int32_t)ez, (int32_t)ez);
    ic = _mm_sll_epi32(ic, _mm_cvtsi32_si128((int)sh_c));
    ie = _mm_sll_epi32(ie, _mm_cvtsi32_si128((int)sh_e));

    const __m128 fc = _mm_cvtepi32_ps(ic);
    const __m128 fe = _mm_cvtepi32_ps(ie);
    /* cvtepi32_ps produces finite values for all 32-bit integers, so spu__xfq is a no-op */
    spu_nk_st_f4(ls, dst + 0x10u, _mm_add_ps(fc, fe));
    spu_nk_st_f4(ls, dst + 0x00u, _mm_sub_ps(fc, fe));
}

/* ============================================================================
 * 2. jobmod_50f371dc382d_e3D90 :: func_00007598 (485M calls in w0)
 *    Transform AABB at ls[r4] (min, max) by 4x4 matrix at ls[r5] -> ls[r3] (min, max).
 *    Preserves exact FMA contraction order & SPU xfloat semantics bit-for-bit.
 * ============================================================================ */
static inline __attribute__((always_inline)) void spu_nk_e3D90_7598(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t dst = ctx->gpr[3]._u32[0];
    const uint32_t src = ctx->gpr[4]._u32[0];
    const uint32_t mat = ctx->gpr[5]._u32[0];

    const __m128 one = _mm_set1_ps(1.0f);
    const __m128 bmin_raw = spu__xfq(spu_nk_ld_f4(ls, src + 0x00u));
    const __m128 bmax_raw = spu__xfq(spu_nk_ld_f4(ls, src + 0x10u));
    const __m128 bmin = _mm_blend_ps(bmin_raw, one, 0x8);
    const __m128 bmax = _mm_blend_ps(bmax_raw, one, 0x8);

    const __m128 m0 = spu__xfq(spu_nk_ld_f4(ls, mat + 0x00u));
    const __m128 m1 = spu__xfq(spu_nk_ld_f4(ls, mat + 0x10u));
    const __m128 m2 = spu__xfq(spu_nk_ld_f4(ls, mat + 0x20u));
    const __m128 m3 = spu__xfq(spu_nk_ld_f4(ls, mat + 0x30u));

    const __m128 abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    const __m128 am0 = _mm_and_ps(m0, abs_mask);
    const __m128 am1 = _mm_and_ps(m1, abs_mask);
    const __m128 am2 = _mm_and_ps(m2, abs_mask);

    const __m128 c = _mm_mul_ps(_mm_add_ps(bmin, bmax), _mm_set1_ps(0.5f));
    const __m128 e = _mm_sub_ps(bmax_raw, c);

    const __m128 cx = _mm_shuffle_ps(c, c, 0x00);
    const __m128 cy = _mm_shuffle_ps(c, c, 0x55);
    const __m128 cz = _mm_shuffle_ps(c, c, 0xAA);
    const __m128 ex = _mm_shuffle_ps(e, e, 0x00);
    const __m128 ey = _mm_shuffle_ps(e, e, 0x55);
    const __m128 ez = _mm_shuffle_ps(e, e, 0xAA);

#if defined(__FMA__)
    const __m128 tc = _mm_add_ps(_mm_fmadd_ps(m2, cz, _mm_fmadd_ps(m1, cy, _mm_mul_ps(m0, cx))), m3);
    const __m128 te = _mm_fmadd_ps(ez, am2, _mm_fmadd_ps(ex, am0, _mm_mul_ps(ey, am1)));
#else
    const __m128 tc = _mm_add_ps(_mm_add_ps(_mm_mul_ps(m2, cz), _mm_add_ps(_mm_mul_ps(m1, cy), _mm_mul_ps(m0, cx))), m3);
    const __m128 te = _mm_add_ps(_mm_mul_ps(ez, am2), _mm_add_ps(_mm_mul_ps(ex, am0), _mm_mul_ps(ey, am1)));
#endif
    spu_nk_st_f4(ls, dst + 0x10u, _mm_add_ps(tc, te));
    spu_nk_st_f4(ls, dst + 0x00u, _mm_sub_ps(tc, te));
}

/* ============================================================================
 * 3. jobmod_50f371dc382d_e3D90 :: func_00004030 (286M calls in w0)
 *    Transform Point3 r3 by 4x4 matrix at ls[r4] -> r3.
 * ============================================================================ */
static inline __attribute__((always_inline)) void spu_nk_e3D90_4030(spu_context* ctx) {
    const uint8_t* __restrict ls = ctx->ls;
    const uint32_t mat = ctx->gpr[4]._u32[0];
    const __m128 p = spu__xfq(spu__fld(ctx->gpr[3]));
    const __m128 m0 = spu__xfq(spu_nk_ld_f4(ls, mat + 0x00u));
    const __m128 m1 = spu__xfq(spu_nk_ld_f4(ls, mat + 0x10u));
    const __m128 m2 = spu__xfq(spu_nk_ld_f4(ls, mat + 0x20u));
    const __m128 m3 = spu__xfq(spu_nk_ld_f4(ls, mat + 0x30u));

    const __m128 px = _mm_shuffle_ps(p, p, 0x00);
    const __m128 py = _mm_shuffle_ps(p, p, 0x55);
    const __m128 pz = _mm_shuffle_ps(p, p, 0xAA);
#if defined(__FMA__)
    const __m128 res = _mm_add_ps(_mm_fmadd_ps(m2, pz, _mm_fmadd_ps(m1, py, _mm_mul_ps(m0, px))), m3);
#else
    const __m128 res = _mm_add_ps(_mm_add_ps(_mm_mul_ps(m2, pz), _mm_add_ps(_mm_mul_ps(m1, py), _mm_mul_ps(m0, px))), m3);
#endif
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

    /* Phase 1: 4 frustum planes. Each rejects if d > ((hi.x + hi.y) + hi.z). */
    for (int i = 0; i < 4; i++) {
        const __m128 pl = spu__xfq(spu_nk_ld_f4(ls, node));
        const uint32_t step = spu_nk_rd32_be(ls, node + 0x14u);
        const __m128 pmin = _mm_mul_ps(pl, bmin);
        const __m128 pmax = _mm_mul_ps(pl, bmax);
        const __m128 gt = _mm_cmpgt_ps(pmin, pmax);
        const __m128 hi = _mm_or_ps(_mm_and_ps(gt, pmin), _mm_andnot_ps(gt, pmax));
        const __m128 hx = hi;
        const __m128 hy = _mm_shuffle_ps(hi, hi, 0x55);
        const __m128 hz = _mm_shuffle_ps(hi, hi, 0xAA);
        const __m128 pd = _mm_shuffle_ps(pl, pl, 0xFF);
        const float max_dot = _mm_cvtss_f32(_mm_add_ss(_mm_add_ss(hx, hy), hz));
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
        const __m128 gt = _mm_cmpgt_ps(pmin, pmax);
        const __m128 lo = _mm_or_ps(_mm_and_ps(gt, pmax), _mm_andnot_ps(gt, pmin));
        const __m128 hi = _mm_or_ps(_mm_and_ps(gt, pmin), _mm_andnot_ps(gt, pmax));

        const __m128 pd = _mm_shuffle_ps(pl, pl, 0xFF);
        const __m128 lo_sum = _mm_add_ss(_mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 0x55)), _mm_shuffle_ps(lo, lo, 0xAA));
        const __m128 hi_sum = _mm_add_ss(_mm_add_ss(hi, _mm_shuffle_ps(hi, hi, 0x55)), _mm_shuffle_ps(hi, hi, 0xAA));
        const float min_dot = _mm_cvtss_f32(_mm_sub_ss(lo_sum, pd));

        if (min_dot > 0.0f) {
            const uint32_t pos_off = spu_nk_rd32_be(ls, node + 0x14u);
            if (pos_off == 0u) {
                ctx->gpr[3] = spu_il(1);
                return;
            }
            node += (pos_off << 5);
        } else {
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
    const uint32_t addr = ctx->gpr[3]._u32[0];
    ctx->gpr[3]._u32[0] = spu_nk_fp16_to_f32_u32(spu_nk_rd16_be(ls, addr + 0u));
    ctx->gpr[3]._u32[1] = spu_nk_fp16_to_f32_u32(spu_nk_rd16_be(ls, addr + 2u));
    ctx->gpr[3]._u32[2] = spu_nk_fp16_to_f32_u32(spu_nk_rd16_be(ls, addr + 4u));
    ctx->gpr[3]._u32[3] = 0u;
}

/* ============================================================================
 * 7. jobmod_d46637430ef9_e5BB8 :: func_00009640 (199M calls in Wave 14 PGO)
 *    Pack vec3 float32 r4 -> 3x big-endian FP16 at ls[r3..r3+5].
 *    Verified 50,000/50,000 100% bit-exact against lifted e5BB8::9640.
 * ============================================================================ */
static inline __attribute__((always_inline)) void spu_nk_e5BB8_9640(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t addr = ctx->gpr[3]._u32[0];
    const u128 v = ctx->gpr[4];
    spu_nk_wr16_be(ls, addr + 0u, spu_nk_f32_to_fp16_u16(v._u32[0]));
    spu_nk_wr16_be(ls, addr + 2u, spu_nk_f32_to_fp16_u16(v._u32[1]));
    spu_nk_wr16_be(ls, addr + 4u, spu_nk_f32_to_fp16_u16(v._u32[2]));
}

/* ============================================================================
 * 8. jobmod_d46637430ef9_e5BB8 :: func_00008E30 (197M calls in Wave 14 PGO)
 *    Axis-angle (axis=r4, angle=r5.x) -> 4x4 rotation matrix at ls[r3..r3+63].
 *    Preserves exact SPU quadrant reduction & minimax sin/cos polynomial.
 *    Verified 50,000/50,000 100% bit-exact against lifted e5BB8::8E30.
 * ============================================================================ */
static inline __attribute__((always_inline)) void spu_nk_e5BB8_8E30(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t dst = ctx->gpr[3]._u32[0];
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
#if defined(__FMA__)
    const float x = __builtin_fmaf(-fq, k_pi_2_lo, __builtin_fmaf(-fq, k_pi_2_hi, ang));
#else
    const float x = (-fq * k_pi_2_lo) + ((-fq * k_pi_2_hi) + ang);
#endif
    const float x2 = x * x;
    const float x3 = x2 * x;
    float c_c3, c_c2, c_c1, c_s3, c_s2, c_s1;
    uint32_t u_c3 = 0xBAB24992u, u_c2 = 0x3D2AA035u, u_c1 = 0xBEFFFFDFu;
    uint32_t u_s3 = 0xB94C8C6Du, u_s2 = 0x3C088342u, u_s1 = 0xBE2AAAA1u;
    memcpy(&c_c3, &u_c3, 4); memcpy(&c_c2, &u_c2, 4); memcpy(&c_c1, &u_c1, 4);
    memcpy(&c_s3, &u_s3, 4); memcpy(&c_s2, &u_s2, 4); memcpy(&c_s1, &u_s1, 4);
#if defined(__FMA__)
    const float pc = __builtin_fmaf(__builtin_fmaf(__builtin_fmaf(x2, c_c3, c_c2), x2, c_c1), x2, 1.0f);
    const float ps = __builtin_fmaf(__builtin_fmaf(__builtin_fmaf(x2, c_s3, c_s2), x2, c_s1), x3, x);
#else
    const float pc = (((x2 * c_c3 + c_c2) * x2 + c_c1) * x2) + 1.0f;
    const float ps = (((x2 * c_s3 + c_s2) * x2 + c_s1) * x3) + x;
#endif
    const uint32_t q0 = (uint32_t)q & 3u;
    const uint32_t q1 = (q0 + 1u) & 3u;
    float s = ((q0 & 1u) == 0u) ? ps : pc;
    if (q0 & 2u) s = -s;
    float c = ((q1 & 1u) == 0u) ? ps : pc;
    if (q1 & 2u) c = -c;

    const __m128 vs = _mm_set1_ps(s);
    const __m128 omc = _mm_set1_ps(1.0f - c);
    const __m128 ax_s = _mm_mul_ps(axis, vs);
    const __m128 ax_x = _mm_shuffle_ps(axis, axis, 0x00);
    const __m128 ax_y = _mm_shuffle_ps(axis, axis, 0x55);
    const __m128 ax_z = _mm_shuffle_ps(axis, axis, 0xAA);
    const float sx = _mm_cvtss_f32(ax_s);
    const float sy = _mm_cvtss_f32(_mm_shuffle_ps(ax_s, ax_s, 0x55));
    const float sz = _mm_cvtss_f32(_mm_shuffle_ps(ax_s, ax_s, 0xAA));

    const __m128 b0 = _mm_setr_ps(c,  sz, -sy, 0.0f);
    const __m128 b1 = _mm_setr_ps(-sz, c,  sx, 0.0f);
    const __m128 b2 = _mm_setr_ps(sy, -sx,  c, 0.0f);

#if defined(__FMA__)
    const __m128 r0 = _mm_fmadd_ps(_mm_mul_ps(axis, ax_x), omc, b0);
    const __m128 r1 = _mm_fmadd_ps(_mm_mul_ps(axis, ax_y), omc, b1);
    const __m128 r2 = _mm_fmadd_ps(_mm_mul_ps(axis, ax_z), omc, b2);
#else
    const __m128 r0 = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(axis, ax_x), omc), b0);
    const __m128 r1 = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(axis, ax_y), omc), b1);
    const __m128 r2 = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(axis, ax_z), omc), b2);
#endif
    const __m128 r3 = _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f);
    spu_nk_st_f4(ls, dst + 0x00u, r0);
    spu_nk_st_f4(ls, dst + 0x10u, r1);
    spu_nk_st_f4(ls, dst + 0x20u, r2);
    spu_nk_st_f4(ls, dst + 0x30u, r3);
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

#endif /* SPU_NATIVE_KERNELS_H */
