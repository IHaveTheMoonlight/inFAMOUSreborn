/* spu_eBAC8_vm.h -- Wave 30 / Opt-09: 100% cross-vendor portable (SSE4.1/AVX2/FMA3)
 * bit-exact native 2D polyline / arc-length geometry kernels for jobmod_c4539324c102_eBAC8 (ovl 213, 15% of w0).
 *
 * Accelerates:
 *   1. spu_nk_eBAC8_F650 (0000F650 -> F7C0 / F9E8): 2D polyline arc-length walk (forward & backward).
 *      Eliminates GPR<->XMM xfq stalls, splits iter 0 from steady-state frac=0/1 loops, hoists
 *      clamped prev vertex & bounds-checked pointer walk.
 *   2. spu_nk_eBAC8_F570 (0000F570): 2D polyline segment arc-length sum loop.
 *      Vectorized 8-wide AVX2+FMA / 4-wide SSE4.1 with pure-SIMD frsqest LUT + spu_fi and
 *      branchless exact sequential accumulation.
 *   3. spu_nk_eBAC8_EDA0 (0000EDA0): farthest vertex squared-distance scan on 2D polyline.
 *      Vectorized 8-wide AVX2 / 4-wide SSE4.1 with deinterleaved BE loads & exact overflow guard.
 *
 * 100.000% bit-exact under SPU MXCSR (FZ+DAZ+RTZ) for both AVX2+FMA and SSE4.1-only builds.
 */
#ifndef SPU_EBAC8_VM_H
#define SPU_EBAC8_VM_H

#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <smmintrin.h>
#if defined(__AVX2__) || defined(__FMA__)
#include <immintrin.h>
#endif

static inline __attribute__((always_inline)) float eB_rd_f32_raw(const uint8_t* p) {
    uint32_t v; memcpy(&v, p, 4);
    v = __builtin_bswap32(v);
    float f; memcpy(&f, &v, 4);
    return f;
}

/* Pure-XMM SSE4.1 xfloat clamp (zero GPR<->XMM domain-crossing stalls; bit-exact with spu__xfq). */
static inline __attribute__((always_inline)) float eB_xfq1(float f) {
    __m128i x = _mm_castps_si128(_mm_set_ss(f));
    x = _mm_min_epu32(x, _mm_set1_epi32((int)0xFF7FFFFFu));
    x = _mm_min_epi32(x, _mm_set1_epi32(0x7F7FFFFF));
    return _mm_cvtss_f32(_mm_castsi128_ps(x));
}

static inline __attribute__((always_inline)) float eB_fma1(float a, float b, float c) {
#if defined(__FMA__)
    return __builtin_fmaf(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

static inline __attribute__((always_inline)) float eB_fnms1(float a, float b, float c) {
#if defined(__FMA__)
    return __builtin_fmaf(-a, b, c);
#else
    return fmaf(-a, b, c);
#endif
}

static inline __attribute__((always_inline)) float eB_rcp_exact(float a) {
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
    float y = eB_xfq1(spu_nk_fi_exact(bits, est_u));
    float ax = eB_xfq1(a);
    float err = eB_fnms1(y, ax, 1.0f);
    return eB_fma1(err, y, y);
}

static inline __attribute__((always_inline)) float eB_sqrt_exact(float a) {
    uint32_t k_min = 0x00800000u;
    float f_min; memcpy(&f_min, &k_min, 4);
    float ax = eB_xfq1(a);
    if (__builtin_expect(!(ax > f_min), 0)) return 0.0f;
    uint32_t bits; memcpy(&bits, &ax, 4);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t rexp = (exp == 0u) ? 0xFFu : (190u - (exp + 1u) / 2u);
    uint32_t est_u = (rexp << 23) | (spu_frsqest_fraction_lut[(bits >> 18) & 0x3Fu] & 0x7FFFFFu);
    float y = eB_xfq1(spu_nk_fi_exact(bits, est_u));
    float y2 = y * y;
    float hy = y * 0.5f;
    float err = eB_fnms1(ax, y2, 1.0f);
    return eB_fma1(err, hy, y) * ax;
}

#if defined(__AVX2__)
static inline __attribute__((always_inline)) __m256 eB_xfq8(__m256 v) {
    __m256i x = _mm256_castps_si256(v);
    x = _mm256_min_epu32(x, _mm256_set1_epi32((int)0xFF7FFFFFu));
    x = _mm256_min_epi32(x, _mm256_set1_epi32(0x7F7FFFFF));
    return _mm256_castsi256_ps(x);
}
#endif

#if defined(__AVX2__) && defined(__FMA__)

static inline __attribute__((always_inline)) __m256i eB_frsqest_lut8(__m256i idx) {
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
    res = _mm256_xor_si256(res, _mm256_and_si256(_mm256_cmpeq_epi32(idx, _mm256_set1_epi32(1)),  _mm256_set1_epi32(0x350160 ^ 0x34E954)));
    res = _mm256_xor_si256(res, _mm256_and_si256(_mm256_cmpeq_epi32(idx, _mm256_set1_epi32(33)), _mm256_set1_epi32(0x7FFDF4 ^ 0x7FD1DE)));
    res = _mm256_xor_si256(res, _mm256_and_si256(_mm256_cmpeq_epi32(idx, _mm256_set1_epi32(35)), _mm256_set1_epi32(0x7859C8 ^ 0x783DBA)));
    return res;
}

/* Branchless 8-lane exact SPU sqrt(d2) matching eB_sqrt_exact for ALL float32 values. */
static inline __attribute__((always_inline)) __m256 eB_sqrt8_exact(__m256 d2) {
    const __m256 ax   = eB_xfq8(d2);
    const __m256 fmin = _mm256_castsi256_ps(_mm256_set1_epi32(0x00800000));
    const __m256 gt   = _mm256_cmp_ps(ax, fmin, _CMP_GT_OQ);
    const __m256i bits = _mm256_castps_si256(ax);
    const __m256i exp  = _mm256_and_si256(_mm256_srli_epi32(bits, 23), _mm256_set1_epi32(0xFF));
    const __m256i rexp = _mm256_sub_epi32(_mm256_set1_epi32(190),
                                          _mm256_srli_epi32(_mm256_add_epi32(exp, _mm256_set1_epi32(1)), 1));
    const __m256i rfr  = eB_frsqest_lut8(_mm256_and_si256(_mm256_srli_epi32(bits, 18), _mm256_set1_epi32(0x3F)));
    const __m256i est  = _mm256_or_si256(_mm256_slli_epi32(rexp, 23), rfr);
    /* For exp in [1, 254], rexp is strictly in [63, 189] (always inside spu_fi fast range [14, 244]). */
    const __m256 base = _mm256_castsi256_ps(_mm256_and_si256(est, _mm256_set1_epi32((int)0xFFFFFC00u)));
    const __m256 p2   = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(rexp, _mm256_set1_epi32(32)), 23));
    const __m256 step = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(est, _mm256_set1_epi32(0x3FF))), p2);
    const __m256 fy   = _mm256_cvtepi32_ps(_mm256_and_si256(bits, _mm256_set1_epi32(0x7FFFF)));
    const __m256 y    = eB_xfq8(_mm256_sub_ps(base, _mm256_mul_ps(step, fy)));
    const __m256 y2   = _mm256_mul_ps(y, y);
    const __m256 hy   = _mm256_mul_ps(y, _mm256_set1_ps(0.5f));
    const __m256 err  = _mm256_fnmadd_ps(ax, y2, _mm256_set1_ps(1.0f));
    const __m256 out  = _mm256_mul_ps(_mm256_fmadd_ps(err, hy, y), ax);
    return _mm256_and_ps(gt, out);
}
#endif

static inline __attribute__((always_inline)) __m128 eB_sqrt4_exact(__m128 d2) {
    const __m128 ax    = spu__xfq(d2);
    const __m128 fmin  = _mm_castsi128_ps(_mm_set1_epi32(0x00800000));
    const __m128 gt    = _mm_cmpgt_ps(ax, fmin);
    const __m128i bits = _mm_castps_si128(ax);
    const __m128i exp  = _mm_and_si128(_mm_srli_epi32(bits, 23), _mm_set1_epi32(0xFF));
    const __m128i rexp = _mm_sub_epi32(_mm_set1_epi32(190),
                                       _mm_srli_epi32(_mm_add_epi32(exp, _mm_set1_epi32(1)), 1));
    const __m128i ridx = _mm_and_si128(_mm_srli_epi32(bits, 18), _mm_set1_epi32(0x3F));
    const __m128i rfr  = _mm_setr_epi32(
        (int)spu_frsqest_fraction_lut[_mm_extract_epi32(ridx, 0)],
        (int)spu_frsqest_fraction_lut[_mm_extract_epi32(ridx, 1)],
        (int)spu_frsqest_fraction_lut[_mm_extract_epi32(ridx, 2)],
        (int)spu_frsqest_fraction_lut[_mm_extract_epi32(ridx, 3)]);
    const __m128i est  = _mm_or_si128(_mm_slli_epi32(rexp, 23), rfr);
    const __m128 base  = _mm_castsi128_ps(_mm_and_si128(est, _mm_set1_epi32((int)0xFFFFFC00u)));
    const __m128 p2    = _mm_castsi128_ps(_mm_slli_epi32(_mm_sub_epi32(rexp, _mm_set1_epi32(32)), 23));
    const __m128 step  = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(est, _mm_set1_epi32(0x3FF))), p2);
    const __m128 fy    = _mm_cvtepi32_ps(_mm_and_si128(bits, _mm_set1_epi32(0x7FFFF)));
    const __m128 y     = spu__xfq(_mm_sub_ps(base, _mm_mul_ps(step, fy)));
    const __m128 y2    = _mm_mul_ps(y, y);
    const __m128 hy    = _mm_mul_ps(y, _mm_set1_ps(0.5f));
#if defined(__FMA__)
    const __m128 err   = _mm_fnmadd_ps(ax, y2, _mm_set1_ps(1.0f));
    const __m128 out   = _mm_mul_ps(_mm_fmadd_ps(err, hy, y), ax);
#else
    float fax[4], fy2[4], fhy[4], fyv[4], fout[4];
    _mm_storeu_ps(fax, ax); _mm_storeu_ps(fy2, y2); _mm_storeu_ps(fhy, hy); _mm_storeu_ps(fyv, y);
    for (int k = 0; k < 4; k++) {
        float err = fmaf(-fax[k], fy2[k], 1.0f);
        fout[k] = fmaf(err, fhy[k], fyv[k]) * fax[k];
    }
    const __m128 out = _mm_loadu_ps(fout);
#endif
    return _mm_and_ps(gt, out);
}

static inline __attribute__((always_inline)) int32_t eB_cflts_i(float a) {
    double v = (double)eB_xfq1(a);
    if (v > 2147483647.0) v = 2147483647.0;
    if (v < -2147483648.0) v = -2147483648.0;
    return (int32_t)v;
}

static inline __attribute__((always_inline)) int32_t eB_floor_idx(float t, float* out_floor) {
    const float tx = eB_xfq1(t);
    const float k_2p23 = 8388608.0f; /* 0x4B000000 */
    const int f_big = (k_2p23 > fabsf(tx));
    const int32_t ti = eB_cflts_i(tx);
    const float c0 = (float)ti;
    const float c1 = (float)(int32_t)((uint32_t)ti - 1u);
    const float x0 = f_big ? c0 : tx;
    const float x1 = f_big ? c1 : tx;
    const float rf = (x0 > tx) ? x1 : x0;
    *out_floor = rf;
    return eB_cflts_i(rf);
}

/* Kernel 1: eBAC8::0000F650 (2D polyline arc-length walk, forward F7C0 & backward F9E8). */
static __attribute__((noinline)) int spu_nk_eBAC8_F650(spu_context* ctx) {
    const uint8_t* __restrict ls = ctx->ls;
    const uint32_t p_poly = ctx->gpr[3]._u32[0];
    const float t_start   = ctx->gpr[4]._f32[0];
    const float dist      = ctx->gpr[5]._f32[0];

    if (__builtin_expect((p_poly & 3u) != 0u || p_poly + 4u > SPU_LS_SIZE, 0)) return 0;

    const float t_sx = eB_xfq1(t_start);
    const float d_x  = eB_xfq1(dist);

    if (d_x == 0.0f) {
        ctx->gpr[3] = spu__fst(_mm_set1_ps(t_start));
        return 1;
    }

    const int32_t count = (int32_t)spu_nk_rd32_be_raw(ls, p_poly);
    if (__builtin_expect(count <= 0 || count > 8192 || p_poly + 4u + (uint32_t)count * 8u > SPU_LS_SIZE, 0)) {
        return 0;
    }
    const int32_t max_seg = count - 1;
    float floor_f = 0.0f;
    int32_t idx = eB_floor_idx(t_start, &floor_f);
    if (__builtin_expect(idx < -1 || idx > count, 0)) return 0;

    if (d_x > 0.0f) {
        /* Forward walk (F7C0) */
        if (idx >= max_seg) {
            ctx->gpr[3] = spu__fst(_mm_set1_ps((float)max_seg));
            return 1;
        }
        if (__builtin_expect(idx < 0, 0)) return 0;
        const uint8_t* p = ls + p_poly + 4u + (uint32_t)idx * 8u;
        float px_x = eB_xfq1(eB_rd_f32_raw(p));
        float py_x = eB_xfq1(eB_rd_f32_raw(p + 4u));
        p += 8u;

        /* Iteration 0 (may have non-zero frac). */
        float frac = t_sx - eB_xfq1(floor_f);
        float rem  = dist;
        {
            const float nx_x = eB_xfq1(eB_rd_f32_raw(p));
            const float ny_x = eB_xfq1(eB_rd_f32_raw(p + 4u));
            p += 8u;
            const float dx = eB_xfq1(px_x - nx_x);
            const float dy = eB_xfq1(py_x - ny_x);
            px_x = nx_x; py_x = ny_x;
            const float d2 = eB_xfq1(dx * dx) + eB_xfq1(dy * dy);
            const float seg_len = eB_xfq1(eB_sqrt_exact(d2));
            const float seg_left = eB_xfq1(1.0f - eB_xfq1(frac)) * seg_len;
            const float rem_old = eB_xfq1(rem);
            const float inv_len = eB_rcp_exact(seg_len);
            rem = rem_old - eB_xfq1(seg_left);
            const float pos = eB_fma1(eB_xfq1(inv_len), rem_old, eB_xfq1(frac));
            if (1.0f > eB_xfq1(pos)) {
                ctx->gpr[3] = spu__fst(_mm_set1_ps(eB_xfq1(pos) + (float)idx));
                return 1;
            }
            idx++;
        }
        /* Steady-state iterations (frac == 0.0f -> seg_left = seg_len). */
        for (; idx < max_seg; idx++, p += 8u) {
            const float nx_x = eB_xfq1(eB_rd_f32_raw(p));
            const float ny_x = eB_xfq1(eB_rd_f32_raw(p + 4u));
            const float dx = eB_xfq1(px_x - nx_x);
            const float dy = eB_xfq1(py_x - ny_x);
            px_x = nx_x; py_x = ny_x;
            const float d2 = eB_xfq1(dx * dx) + eB_xfq1(dy * dy);
            const float seg_len = eB_xfq1(eB_sqrt_exact(d2));
            const float rem_old = eB_xfq1(rem);
            const float inv_len = eB_rcp_exact(seg_len);
            rem = rem_old - seg_len;
            const float pos = eB_fma1(eB_xfq1(inv_len), rem_old, 0.0f);
            if (1.0f > eB_xfq1(pos)) {
                ctx->gpr[3] = spu__fst(_mm_set1_ps(eB_xfq1(pos) + (float)idx));
                return 1;
            }
        }
        ctx->gpr[3] = spu__fst(_mm_set1_ps((float)max_seg));
        return 1;
    } else {
        /* Backward walk (F9E8) */
        float frac;
        if (idx == max_seg) {
            idx = count - 2;
            frac = 1.0f;
        } else {
            frac = t_sx - eB_xfq1(floor_f);
        }
        if (idx < 0) {
            ctx->gpr[3] = spu_il(0);
            return 1;
        }
        if (__builtin_expect(idx >= max_seg, 0)) return 0;
        const uint8_t* p = ls + p_poly + 4u + (uint32_t)(idx + 1) * 8u;
        float px_x = eB_xfq1(eB_rd_f32_raw(p));
        float py_x = eB_xfq1(eB_rd_f32_raw(p + 4u));
        p -= 8u;
        float rem = dist;

        /* Iteration 0 (may have frac != 1.0f). */
        {
            const float nx_x = eB_xfq1(eB_rd_f32_raw(p));
            const float ny_x = eB_xfq1(eB_rd_f32_raw(p + 4u));
            p -= 8u;
            const float dx = eB_xfq1(px_x - nx_x);
            const float dy = eB_xfq1(py_x - ny_x);
            px_x = nx_x; py_x = ny_x;
            const float d2 = eB_xfq1(dx * dx) + eB_xfq1(dy * dy);
            const float seg_len = eB_xfq1(eB_sqrt_exact(d2));
            const float rem_old = eB_xfq1(rem);
            const float inv_len = eB_rcp_exact(seg_len);
            const float seg_used = eB_xfq1(frac) * seg_len;
            rem = rem_old - eB_xfq1(seg_used);
            const float pos = eB_fma1(eB_xfq1(inv_len), rem_old, eB_xfq1(frac));
            if (!(0.0f > eB_xfq1(pos))) {
                ctx->gpr[3] = spu__fst(_mm_set1_ps(eB_xfq1(pos) + (float)idx));
                return 1;
            }
            idx--;
        }
        /* Steady-state iterations (frac == 1.0f -> seg_used = seg_len). */
        for (; idx >= 0; idx--, p -= 8u) {
            const float nx_x = eB_xfq1(eB_rd_f32_raw(p));
            const float ny_x = eB_xfq1(eB_rd_f32_raw(p + 4u));
            const float dx = eB_xfq1(px_x - nx_x);
            const float dy = eB_xfq1(py_x - ny_x);
            px_x = nx_x; py_x = ny_x;
            const float d2 = eB_xfq1(dx * dx) + eB_xfq1(dy * dy);
            const float seg_len = eB_xfq1(eB_sqrt_exact(d2));
            const float rem_old = eB_xfq1(rem);
            const float inv_len = eB_rcp_exact(seg_len);
            rem = rem_old - seg_len;
            const float pos = eB_fma1(eB_xfq1(inv_len), rem_old, 1.0f);
            if (!(0.0f > eB_xfq1(pos))) {
                ctx->gpr[3] = spu__fst(_mm_set1_ps(eB_xfq1(pos) + (float)idx));
                return 1;
            }
        }
        ctx->gpr[3] = spu_il(0);
        return 1;
    }
}

/* Kernel 2: eBAC8::0000F570 (2D polyline segment arc-length sum loop). */
static __attribute__((noinline)) int spu_nk_eBAC8_F570(spu_context* ctx) {
    const uint8_t* __restrict ls = ctx->ls;
    uint32_t ptr          = ctx->gpr[8]._u32[0];
    int32_t  i            = (int32_t)ctx->gpr[9]._u32[0];
    float    px_x         = eB_xfq1(ctx->gpr[10]._f32[0]);
    float    py_x         = eB_xfq1(ctx->gpr[10]._f32[1]);
    float    acc          = ctx->gpr[11]._f32[0];
    const int32_t i_end   = (int32_t)ctx->gpr[12]._u32[0];
    const float   w_end_x = eB_xfq1(ctx->gpr[16]._f32[0]);
    const int32_t i_start = (int32_t)ctx->gpr[18]._u32[0];
    const float   w_sta_x = eB_xfq1(ctx->gpr[24]._f32[0]);

    if (__builtin_expect((ptr & 3u) != 0u || i_end < i, 0)) return 0;
    const uint32_t n = (uint32_t)(i_end - i) + 1u;
    if (__builtin_expect(n > 8192u || ptr + n * 8u > SPU_LS_SIZE, 0)) return 0;

    const uint8_t* p = ls + ptr;

#if defined(__AVX2__) && defined(__FMA__)
    const __m256i v_bswap = _mm256_setr_epi8(
        3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
        3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
    for (; i + 8 <= i_end + 1; i += 8, p += 64u) {
        /* Paired 128b half loads (0,32)/(16,48) eliminate 2 vpermpds; vpalignr replaces vpermps. */
        const __m256i v0 = _mm256_shuffle_epi8(
            _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(p + 0))),
                _mm_loadu_si128((const __m128i*)(p + 32)), 1), v_bswap);
        const __m256i v1 = _mm256_shuffle_epi8(
            _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(p + 16))),
                _mm_loadu_si128((const __m128i*)(p + 48)), 1), v_bswap);
        const __m256 v_nx = eB_xfq8(_mm256_shuffle_ps(_mm256_castsi256_ps(v0), _mm256_castsi256_ps(v1), _MM_SHUFFLE(2, 0, 2, 0)));
        const __m256 v_ny = eB_xfq8(_mm256_shuffle_ps(_mm256_castsi256_ps(v0), _mm256_castsi256_ps(v1), _MM_SHUFFLE(3, 1, 3, 1)));

        const __m256i v_nx_i = _mm256_castps_si256(v_nx);
        const __m256i v_ny_i = _mm256_castps_si256(v_ny);
        const __m256i v_px_hi = _mm256_permute2x128_si256(
            _mm256_castsi128_si256(_mm_slli_si128(_mm_castps_si128(_mm_set_ss(px_x)), 12)), v_nx_i, 0x20);
        const __m256i v_py_hi = _mm256_permute2x128_si256(
            _mm256_castsi128_si256(_mm_slli_si128(_mm_castps_si128(_mm_set_ss(py_x)), 12)), v_ny_i, 0x20);
        const __m256 v_px = _mm256_castsi256_ps(_mm256_alignr_epi8(v_nx_i, v_px_hi, 12));
        const __m256 v_py = _mm256_castsi256_ps(_mm256_alignr_epi8(v_ny_i, v_py_hi, 12));
        const __m256 dx   = eB_xfq8(_mm256_sub_ps(v_px, v_nx));
        const __m256 dy   = eB_xfq8(_mm256_sub_ps(v_py, v_ny));
        const __m256 d2   = _mm256_add_ps(eB_xfq8(_mm256_mul_ps(dx, dx)), eB_xfq8(_mm256_mul_ps(dy, dy)));
        const __m256 lens = eB_xfq8(eB_sqrt8_exact(d2));

        __attribute__((aligned(32))) float la[8];
        _mm256_store_ps(la, lens);
        if (__builtin_expect((i_start < i || i_start >= i + 8) && (i_end >= i + 8), 1)) {
            for (int k = 0; k < 8; k++) acc = eB_xfq1(acc) + la[k];
        } else {
            for (int k = 0; k < 8; k++) {
                const int32_t cur = i + k;
                const float acc_x = eB_xfq1(acc);
                if (cur == i_start)      acc = eB_fma1(la[k], w_sta_x, acc_x);
                else if (cur == i_end)   acc = eB_fma1(la[k], w_end_x, acc_x);
                else                     acc = acc_x + la[k];
            }
        }
        px_x = _mm_cvtss_f32(_mm_shuffle_ps(_mm256_extractf128_ps(v_nx, 1), _mm256_extractf128_ps(v_nx, 1), 0xFF));
        py_x = _mm_cvtss_f32(_mm_shuffle_ps(_mm256_extractf128_ps(v_ny, 1), _mm256_extractf128_ps(v_ny, 1), 0xFF));
    }
#else
    const __m128i v_bswap = spu_nk_bswap32_mask();
    for (; i + 4 <= i_end + 1; i += 4, p += 32u) {
        const __m128 v0 = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p + 0)), v_bswap));
        const __m128 v1 = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p + 16)), v_bswap));
        const __m128 v_nx = spu__xfq(_mm_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0)));
        const __m128 v_ny = spu__xfq(_mm_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 1, 3, 1)));
        const __m128 v_px = _mm_castsi128_ps(_mm_alignr_epi8(_mm_castps_si128(v_nx), _mm_castps_si128(_mm_set1_ps(px_x)), 12));
        const __m128 v_py = _mm_castsi128_ps(_mm_alignr_epi8(_mm_castps_si128(v_ny), _mm_castps_si128(_mm_set1_ps(py_x)), 12));
        const __m128 dx   = spu__xfq(_mm_sub_ps(v_px, v_nx));
        const __m128 dy   = spu__xfq(_mm_sub_ps(v_py, v_ny));
        const __m128 d2   = _mm_add_ps(spu__xfq(_mm_mul_ps(dx, dx)), spu__xfq(_mm_mul_ps(dy, dy)));
        const __m128 lens = spu__xfq(eB_sqrt4_exact(d2));

        float la[4];
        _mm_storeu_ps(la, lens);
        if (__builtin_expect((i_start < i || i_start >= i + 4) && (i_end >= i + 4), 1)) {
            for (int k = 0; k < 4; k++) acc = eB_xfq1(acc) + la[k];
        } else {
            for (int k = 0; k < 4; k++) {
                const int32_t cur = i + k;
                const float acc_x = eB_xfq1(acc);
                if (cur == i_start)      acc = eB_fma1(la[k], w_sta_x, acc_x);
                else if (cur == i_end)   acc = eB_fma1(la[k], w_end_x, acc_x);
                else                     acc = acc_x + la[k];
            }
        }
        px_x = _mm_cvtss_f32(_mm_shuffle_ps(v_nx, v_nx, 0xFF));
        py_x = _mm_cvtss_f32(_mm_shuffle_ps(v_ny, v_ny, 0xFF));
    }
#endif

    for (; i <= i_end; i++, p += 8u) {
        const float nx_x = eB_xfq1(eB_rd_f32_raw(p));
        const float ny_x = eB_xfq1(eB_rd_f32_raw(p + 4u));
        const float dx   = eB_xfq1(px_x - nx_x);
        const float dy   = eB_xfq1(py_x - ny_x);
        px_x = nx_x; py_x = ny_x;
        const float d2   = eB_xfq1(dx * dx) + eB_xfq1(dy * dy);
        const float len_x = eB_xfq1(eB_sqrt_exact(d2));
        const float acc_x = eB_xfq1(acc);
        if (i == i_start)    acc = eB_fma1(len_x, w_sta_x, acc_x);
        else if (i == i_end) acc = eB_fma1(len_x, w_end_x, acc_x);
        else                 acc = acc_x + len_x;
    }

    ctx->gpr[3] = spu__fst(_mm_set1_ps(acc));
    ctx->gpr[1] = spu_ai(ctx->gpr[1], 64);
    return 1;
}

/* Kernel 3: eBAC8::0000EDA0 (farthest vertex squared-distance scan on 2D polyline). */
static __attribute__((noinline)) int spu_nk_eBAC8_EDA0(spu_context* ctx) {
    const uint8_t* __restrict ls = ctx->ls;
    const uint32_t ptr0 = ctx->gpr[7]._u32[0];
    int32_t  i          = (int32_t)ctx->gpr[9]._u32[0];
    const int32_t cnt   = (int32_t)ctx->gpr[14]._u32[0];
    const float qx      = eB_xfq1(ctx->gpr[16]._f32[0]);
    const float qy      = eB_xfq1(ctx->gpr[16]._f32[1]);
    const float orig_best = ctx->gpr[80]._f32[0];
    const float orig_best_x = eB_xfq1(orig_best);

    if (__builtin_expect((ptr0 & 3u) != 0u || cnt <= i, 0)) return 0;
    const uint32_t rem_n = (uint32_t)(cnt - i);
    if (__builtin_expect(rem_n > 16384u || ptr0 + 4u + rem_n * 8u > SPU_LS_SIZE, 0)) return 0;

    const uint8_t* p = ls + ptr0 + 4u;
    float best = orig_best;
    int32_t i_start = i;

#if defined(__AVX2__)
    const __m256i v_bswap = _mm256_setr_epi8(
        3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
        3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
    const __m256 v_qx = _mm256_set1_ps(qx);
    const __m256 v_qy = _mm256_set1_ps(qy);
    __m256 v_bmax = _mm256_set1_ps(orig_best_x);
    __m256 v_ovf  = _mm256_setzero_ps();
    for (; i + 8 <= cnt; i += 8, p += 64u) {
        const __m256 v0 = _mm256_castsi256_ps(_mm256_shuffle_epi8(
            _mm256_loadu_si256((const __m256i*)(p + 0)), v_bswap));
        const __m256 v1 = _mm256_castsi256_ps(_mm256_shuffle_epi8(
            _mm256_loadu_si256((const __m256i*)(p + 32)), v_bswap));
        const __m256 v_px = eB_xfq8(_mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0)));
        const __m256 v_py = eB_xfq8(_mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 1, 3, 1)));
        const __m256 dx_x = eB_xfq8(_mm256_sub_ps(v_px, v_qx));
        const __m256 dy_x = eB_xfq8(_mm256_sub_ps(v_py, v_qy));
        const __m256 d2   = _mm256_add_ps(eB_xfq8(_mm256_mul_ps(dx_x, dx_x)), eB_xfq8(_mm256_mul_ps(dy_x, dy_x)));
        const __m256 d2_x = eB_xfq8(d2);
        v_ovf  = _mm256_or_ps(v_ovf, _mm256_cmp_ps(d2_x, d2, _CMP_NEQ_OQ));
        v_bmax = _mm256_max_ps(v_bmax, d2_x);
    }
    if (__builtin_expect(_mm256_movemask_ps(v_ovf) != 0, 0)) {
        p = ls + ptr0 + 4u;
        i = i_start;
    } else if (i > i_start) {
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(v_bmax), _mm256_extractf128_ps(v_bmax, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 0x55));
        const float hmax_x = _mm_cvtss_f32(h);
        if (hmax_x >= orig_best_x) best = hmax_x;
    }
#else
    const __m128i v_bswap = spu_nk_bswap32_mask();
    const __m128 v_qx = _mm_set1_ps(qx);
    const __m128 v_qy = _mm_set1_ps(qy);
    __m128 v_bmax = _mm_set1_ps(orig_best_x);
    __m128 v_ovf  = _mm_setzero_ps();
    for (; i + 4 <= cnt; i += 4, p += 32u) {
        const __m128 v0 = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p + 0)), v_bswap));
        const __m128 v1 = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p + 16)), v_bswap));
        const __m128 v_px = spu__xfq(_mm_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0)));
        const __m128 v_py = spu__xfq(_mm_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 1, 3, 1)));
        const __m128 dx_x = spu__xfq(_mm_sub_ps(v_px, v_qx));
        const __m128 dy_x = spu__xfq(_mm_sub_ps(v_py, v_qy));
        const __m128 d2   = _mm_add_ps(spu__xfq(_mm_mul_ps(dx_x, dx_x)), spu__xfq(_mm_mul_ps(dy_x, dy_x)));
        const __m128 d2_x = spu__xfq(d2);
        v_ovf  = _mm_or_ps(v_ovf, _mm_cmpneq_ps(d2_x, d2));
        v_bmax = _mm_max_ps(v_bmax, d2_x);
    }
    if (__builtin_expect(_mm_movemask_ps(v_ovf) != 0, 0)) {
        p = ls + ptr0 + 4u;
        i = i_start;
    } else if (i > i_start) {
        __m128 h = _mm_max_ps(v_bmax, _mm_movehl_ps(v_bmax, v_bmax));
        h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 0x55));
        const float hmax_x = _mm_cvtss_f32(h);
        if (hmax_x >= orig_best_x) best = hmax_x;
    }
#endif

    for (; i < cnt; i++, p += 8u) {
        const float px = eB_xfq1(eB_rd_f32_raw(p));
        const float py = eB_xfq1(eB_rd_f32_raw(p + 4u));
        const float dx = eB_xfq1(px - qx);
        const float dy = eB_xfq1(py - qy);
        const float d2 = eB_xfq1(dx * dx) + eB_xfq1(dy * dy);
        if (!(eB_xfq1(best) > eB_xfq1(d2))) best = d2;
    }

    ctx->gpr[80] = spu__fst(_mm_set1_ps(best));
    return 1;
}

#endif /* __SSE4_1__ && SPU__FSIMD */
#endif /* SPU_EBAC8_VM_H */
