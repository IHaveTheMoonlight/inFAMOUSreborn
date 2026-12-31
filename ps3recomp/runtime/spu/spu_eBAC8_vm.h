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

/* Low-lane scalar vector: clang keeps upper lanes undefined and skips the
 * zeroing blend that _mm_set_ss emits on every scalar op (low lane only is
 * ever consumed). GCC keeps _mm_set_ss. */
static inline __attribute__((always_inline)) __m128 eB_ss(float f) {
#if defined(__clang__)
    __m128 v;
    memcpy(&v, &f, 4);
    return v;
#elif defined(__GNUC__)
    __m128 v;
    __asm__("" : "=x"(v) : "0"(f));
    return v;
#else
    return _mm_set_ss(f);
#endif
}

/* Packed constant vectors share one 32B-aligned base instead of rematerializing
 * scalar broadcast constants in the vector loops. 8-lane fields also serve the
 * 128-bit paths through their naturally aligned low half. */
typedef struct __attribute__((aligned(32))) {
    uint32_t xfq_hi[8];
    uint32_t xfq_lo[8];
    uint32_t fmin[8];
    uint32_t c190[8];
    uint32_t c1[8];
    uint32_t c32[8];
    uint32_t c_ff[8];
    uint32_t mask_3f[8];
    uint32_t mask_fffffc00[8];
    uint32_t mask_3ff[8];
    uint32_t mask_7ffff[8];
    uint32_t flt_one[8];
    uint32_t flt_half[8];
    uint32_t c33[8];
    uint32_t c35[8];
    uint32_t fix1[8];
    uint32_t fix33[8];
    uint32_t fix35[8];
    uint32_t lut_even[32];
} eB_consts_t;
static const eB_consts_t eB_k = {
    { 0xFF7FFFFFu, 0xFF7FFFFFu, 0xFF7FFFFFu, 0xFF7FFFFFu,
      0xFF7FFFFFu, 0xFF7FFFFFu, 0xFF7FFFFFu, 0xFF7FFFFFu },
    { 0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu,
      0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu },
    { 0x00800000u, 0x00800000u, 0x00800000u, 0x00800000u,
      0x00800000u, 0x00800000u, 0x00800000u, 0x00800000u },
    { 190u, 190u, 190u, 190u, 190u, 190u, 190u, 190u },
    { 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u },
    { 32u, 32u, 32u, 32u, 32u, 32u, 32u, 32u },
    { 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu },
    { 0x3Fu, 0x3Fu, 0x3Fu, 0x3Fu, 0x3Fu, 0x3Fu, 0x3Fu, 0x3Fu },
    { 0xFFFFFC00u, 0xFFFFFC00u, 0xFFFFFC00u, 0xFFFFFC00u,
      0xFFFFFC00u, 0xFFFFFC00u, 0xFFFFFC00u, 0xFFFFFC00u },
    { 0x3FFu, 0x3FFu, 0x3FFu, 0x3FFu, 0x3FFu, 0x3FFu, 0x3FFu, 0x3FFu },
    { 0x7FFFFu, 0x7FFFFu, 0x7FFFFu, 0x7FFFFu,
      0x7FFFFu, 0x7FFFFu, 0x7FFFFu, 0x7FFFFu },
    { 0x3F800000u, 0x3F800000u, 0x3F800000u, 0x3F800000u,
      0x3F800000u, 0x3F800000u, 0x3F800000u, 0x3F800000u },
    { 0x3F000000u, 0x3F000000u, 0x3F000000u, 0x3F000000u,
      0x3F000000u, 0x3F000000u, 0x3F000000u, 0x3F000000u },
    { 33u, 33u, 33u, 33u, 33u, 33u, 33u, 33u },
    { 35u, 35u, 35u, 35u, 35u, 35u, 35u, 35u },
    { 0x350160u ^ 0x34E954u, 0x350160u ^ 0x34E954u, 0x350160u ^ 0x34E954u, 0x350160u ^ 0x34E954u,
      0x350160u ^ 0x34E954u, 0x350160u ^ 0x34E954u, 0x350160u ^ 0x34E954u, 0x350160u ^ 0x34E954u },
    { 0x7FFDF4u ^ 0x7FD1DEu, 0x7FFDF4u ^ 0x7FD1DEu, 0x7FFDF4u ^ 0x7FD1DEu, 0x7FFDF4u ^ 0x7FD1DEu,
      0x7FFDF4u ^ 0x7FD1DEu, 0x7FFDF4u ^ 0x7FD1DEu, 0x7FFDF4u ^ 0x7FD1DEu, 0x7FFDF4u ^ 0x7FD1DEu },
    { 0x7859C8u ^ 0x783DBAu, 0x7859C8u ^ 0x783DBAu, 0x7859C8u ^ 0x783DBAu, 0x7859C8u ^ 0x783DBAu,
      0x7859C8u ^ 0x783DBAu, 0x7859C8u ^ 0x783DBAu, 0x7859C8u ^ 0x783DBAu, 0x7859C8u ^ 0x783DBAu },
    {
        0x350160, 0x2F993D, 0x2AA523, 0x26190D, 0x21E4F9, 0x1E00E9, 0x1A5CD9, 0x16F8CB,
        0x13CCC0, 0x10CCB3, 0x0E00AA, 0x0B58A1, 0x08D498, 0x067491, 0x043089, 0x020C83,
        0x7FFDF4, 0x7859C8, 0x71559C, 0x6AE57C, 0x64F561, 0x5F7149, 0x5A4D33, 0x55811F,
        0x51050F, 0x4CC8FE, 0x48D0F0, 0x4510E4, 0x4180D7, 0x3E24CC, 0x3AF4C3, 0x37E8BA
    }
};

static inline __attribute__((always_inline)) const eB_consts_t* eB_kp(void) {
    const eB_consts_t* p = &eB_k;
    __asm__("" : "+r"(p));
    return p;
}

static inline __attribute__((always_inline)) float eB_rd_f32_raw(const uint8_t* p) {
    uint32_t v; memcpy(&v, p, 4);
    v = __builtin_bswap32(v);
    float f; memcpy(&f, &v, 4);
    return f;
}

/* Load two adjacent big-endian f32 (x,y vertex) with a single 64-bit bswap. */
static inline __attribute__((always_inline)) void eB_rd_f32x2_raw(
    const uint8_t* p, float* out0, float* out1) {
    uint64_t v; memcpy(&v, p, 8);
    v = __builtin_bswap64(v);
    const uint32_t hi = (uint32_t)(v >> 32);
    const uint32_t lo = (uint32_t)v;
    memcpy(out0, &hi, 4);
    memcpy(out1, &lo, 4);
}

static inline __attribute__((always_inline)) void eB_prefetch_ls(
    const uint8_t* ls, uint32_t off) {
    _mm_prefetch((const char*)(ls + (off & SPU_LS_MASK)), _MM_HINT_T0);
}

/* Pure-XMM SSE4.1 xfloat clamp (zero GPR<->XMM domain-crossing stalls; bit-exact with spu__xfq). */
static inline __attribute__((always_inline)) __m128 eB_xfq_v(__m128 v) {
    __m128i x = _mm_castps_si128(v);
#if defined(__AVX2__)
    /* AVX2 scalar loops keep the two masks in registers; the opaque base
     * pointer only pays off in the 128-bit vector loops and SSE4.1 code. */
    x = _mm_min_epu32(x, _mm_load_si128((const __m128i*)eB_k.xfq_hi));
    x = _mm_min_epi32(x, _mm_load_si128((const __m128i*)eB_k.xfq_lo));
#else
    const eB_consts_t* k = eB_kp();
    x = _mm_min_epu32(x, _mm_load_si128((const __m128i*)k->xfq_hi));
    x = _mm_min_epi32(x, _mm_load_si128((const __m128i*)k->xfq_lo));
#endif
    return _mm_castsi128_ps(x);
}

static inline __attribute__((always_inline)) float eB_xfq1(float f) {
    return _mm_cvtss_f32(eB_xfq_v(eB_ss(f)));
}

/* Positive-only xfloat clamp: squares and sums of squares are always
 * nonnegative finite/inf (never NaN), so xfq reduces to one signed-min. */
static inline __attribute__((always_inline)) float eB_xfq_pos1(float f) {
    const eB_consts_t* k = eB_kp();
    __m128i x = _mm_castps_si128(eB_ss(f));
    x = _mm_min_epi32(x, _mm_load_si128((const __m128i*)k->xfq_lo));
    return _mm_cvtss_f32(_mm_castsi128_ps(x));
}
static inline __attribute__((always_inline)) __m128 eB_xfq_pos4(__m128 v) {
    const eB_consts_t* k = eB_kp();
    __m128i x = _mm_castps_si128(v);
    x = _mm_min_epi32(x, _mm_load_si128((const __m128i*)k->xfq_lo));
    return _mm_castsi128_ps(x);
}

/* Exact packed max: GCC 15 lowers _mm_max_ps/_mm256_max_ps to cmp+blend;
 * force the single hardware max instruction (finite-d2 inputs, bit-identical). */
static inline __attribute__((always_inline)) __m128 eB_maxps(__m128 a, __m128 b) {
#if defined(__GNUC__) && !defined(__clang__)
#if defined(__AVX__)
    __asm__("vmaxps %1, %0, %0" : "+x"(a) : "x"(b));
#else
    __asm__("maxps %1, %0" : "+x"(a) : "x"(b));
#endif
    return a;
#else
    return _mm_max_ps(a, b);
#endif
}
#if defined(__AVX2__)
static inline __attribute__((always_inline)) __m256 eB_maxps256(__m256 a, __m256 b) {
#if defined(__GNUC__) && !defined(__clang__)
    __asm__("vmaxps %1, %0, %0" : "+x"(a) : "x"(b));
    return a;
#else
    return _mm256_max_ps(a, b);
#endif
}
#endif

/* Unfused scalar mul/sub used where the lifted SPU sequence does separate fm/fi ops. */
static inline __attribute__((always_inline)) float eB_mulsub_unfused(float a, float b, float c) {
    __m128 prod = _mm_mul_ss(eB_ss(a), eB_ss(b));
#if defined(__GNUC__)
    __asm__("" : "+x"(prod));
#endif
    return _mm_cvtss_f32(_mm_sub_ss(eB_ss(c), prod));
}

static inline __attribute__((always_inline)) __m128 eB_mulsubv_unfused(
    __m128 a, __m128 b, __m128 c) {
    __m128 prod = _mm_mul_ss(a, b);
#if defined(__GNUC__)
    __asm__("" : "+x"(prod));
#endif
    return _mm_sub_ss(c, prod);
}

/* Unfused d2 = dx*dx + dy*dy (each product rounded before the add). */
static inline __attribute__((always_inline)) float eB_d2_unfused(float dx, float dy) {
    __m128 x2 = _mm_mul_ss(eB_ss(dx), eB_ss(dx));
    __m128 y2 = _mm_mul_ss(eB_ss(dy), eB_ss(dy));
#if defined(__GNUC__)
    __asm__("" : "+x"(x2));
    __asm__("" : "+x"(y2));
#endif
    return _mm_cvtss_f32(_mm_add_ss(x2, y2));
}

/* Two-lane vertex helpers: load BE (x,y), clamp both, and compute the exact
 * independent-rounded d2. Upper lanes stay zero so scalar/packed ops agree. */
static inline __attribute__((always_inline)) __m128 eB_ld_xfq2_raw(const uint8_t* p) {
    const __m128i raw = _mm_loadl_epi64((const __m128i*)p);
    const __m128i sw  = _mm_shuffle_epi8(raw, spu_nk_bswap32_mask());
    return eB_xfq_v(_mm_castsi128_ps(sw));
}
static inline __attribute__((always_inline)) __m128 eB_pack_xfq2(float x, float y) {
    __m128 r = _mm_setzero_ps();
    r = _mm_move_ss(r, eB_ss(x));
    return _mm_insert_ps(r, eB_ss(y), 0x10);
}
static inline __attribute__((always_inline)) float eB_d2_xfq2(__m128 dxdy) {
    const __m128 p = _mm_mul_ps(dxdy, dxdy);
    return _mm_cvtss_f32(_mm_add_ss(p, _mm_shuffle_ps(p, p, 0x55)));
}

static inline __attribute__((always_inline)) __m128 eB_mul4_unfused(__m128 a, __m128 b) {
    __m128 r = _mm_mul_ps(a, b);
#if defined(__GNUC__)
    __asm__("" : "+x"(r));
#endif
    return r;
}

#if defined(__AVX2__)
static inline __attribute__((always_inline)) __m256 eB_mul8_unfused(__m256 a, __m256 b) {
    __m256 r = _mm256_mul_ps(a, b);
#if defined(__GNUC__)
    __asm__("" : "+x"(r));
#endif
    return r;
}
#endif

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

/* Outlined cold fi path (est exponent outside the [33,244] fast range). */
static __attribute__((noinline)) float eB_rcp_fi_slow(uint32_t bits, uint32_t est_u) {
    return eB_xfq1(spu_nk_fi_exact(bits, est_u));
}

/* Exact 1-lane SPU frest + fi + 1 NR step for 1.0f / a.
 * `bits` are the raw input bits used by frest/fi; `ax` is the xfq-clamped a. */
static inline __attribute__((always_inline)) float eB_rcp_core(uint32_t bits, float ax) {
    uint32_t sign = bits & 0x80000000u;
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t est_u;
    if (__builtin_expect(exp == 0u, 0)) {
        est_u = sign | 0x7FFFFFFFu;
    } else {
        uint32_t rexp = (exp >= 253u) ? 0u : (253u - exp);
        est_u = sign | (rexp << 23) | (spu_frest_fraction_lut[(bits >> 18) & 0x1Fu] & 0x7FFFFFu);
    }
    const uint32_t est_exp = (est_u >> 23) & 0xFFu;
    float y;
    if (__builtin_expect(est_exp >= 33u && est_exp <= 244u, 1)) {
        /* Exact fast-path spu_nk_fi_exact: base/step finite, y never needs xfq.
         * est_exp in [33,244] makes base finite/nonzero, so its sign bit is the
         * step sign (no compare/blend under directed MXCSR modes). */
        const uint32_t base_bits = est_u & 0xFFFFFC00u;
        float base; memcpy(&base, &base_bits, 4);
        const uint32_t sb = (est_exp - 32u) << 23;
        float scale; memcpy(&scale, &sb, 4);
        const __m128 base_v = eB_ss(base);
        const __m128 signmask = _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u));
        __m128 step_v = _mm_mul_ss(
            _mm_cvtsi32_ss(_mm_setzero_ps(), (int)(est_u & 0x3FFu)),
            eB_ss(scale));
        step_v = _mm_xor_ps(step_v, _mm_and_ps(base_v, signmask));
        const float fy = (float)(bits & 0x7FFFFu);
        y = _mm_cvtss_f32(eB_mulsubv_unfused(step_v, eB_ss(fy), base_v));
    } else {
        y = eB_rcp_fi_slow(bits, est_u);
    }
    float err = eB_fnms1(y, ax, 1.0f);
    return eB_fma1(err, y, y);
}

static inline __attribute__((always_inline)) float eB_rcp_exact(float a) {
    uint32_t bits; memcpy(&bits, &a, 4);
    return eB_rcp_core(bits, eB_xfq1(a));
}

/* Variant for callers whose input is already xfq-clamped (bits == clamped bits). */
static inline __attribute__((always_inline)) float eB_rcp_exact_clamped(float a) {
    uint32_t bits; memcpy(&bits, &a, 4);
    return eB_rcp_core(bits, a);
}

/* Outlined rare rcp path for degenerate/out-of-range segment lengths. */
static __attribute__((noinline)) float eB_rcp_len_slow(float a) {
    uint32_t bits; memcpy(&bits, &a, 4);
    return eB_xfq1(eB_rcp_core(bits, a));
}

/* Exact rcp for the segment lengths produced by eB_sqrt_d2_exact: either +0
 * (degenerate segment, rare fallback) or a positive normal in [~2^-63, ~2^64]
 * whose frest exponent is always inside the [33,244] fast range. */
static inline __attribute__((always_inline)) float eB_rcp_len_clamped(float a) {
    uint32_t bits; memcpy(&bits, &a, 4);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    /* Out-of-range (zero/degenerate or unexpected) path preserves raw rcp result
     * with the same xfq the callers applied before. */
    if (__builtin_expect(exp < 64u || exp > 191u, 0)) {
        return eB_rcp_len_slow(a);
    }
    const uint32_t rexp = 253u - exp;
    const uint32_t est_u = (rexp << 23) |
        (spu_frest_fraction_lut[(bits >> 18) & 0x1Fu] & 0x7FFFFFu);
    const uint32_t base_bits = est_u & 0xFFFFFC00u;
    float base; memcpy(&base, &base_bits, 4);
    const uint32_t sb = (rexp - 32u) << 23;
    float scale; memcpy(&scale, &sb, 4);
    const float step = (float)(est_u & 0x3FFu) * scale;
    const float fy = (float)(bits & 0x7FFFFu);
    const float y = eB_mulsub_unfused(step, fy, base);
    const float err = eB_fnms1(y, a, 1.0f);
    return eB_fma1(err, y, y);
}

/* Core exact sqrt for an already xfq-clamped input ax. */
static inline __attribute__((always_inline)) float eB_sqrt_ax(float ax) {
    uint32_t k_min = 0x00800000u;
    float f_min; memcpy(&f_min, &k_min, 4);
    if (__builtin_expect(!(ax > f_min), 0)) return 0.0f;
    uint32_t bits; memcpy(&bits, &ax, 4);
    /* ax > f_min guarantees a positive normal exponent in [1,254]. */
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t rexp = 190u - (exp + 1u) / 2u;
    uint32_t est_u = (rexp << 23) | (spu_frsqest_fraction_lut[(bits >> 18) & 0x3Fu] & 0x7FFFFFu);
    /* For 1 <= exp <= 254, rexp is in [63,189] so spu_nk_fi_exact always takes
     * its [33,244] fast path (no branch/slow path, y is finite, no xfq needed). */
    const uint32_t base_bits = est_u & 0xFFFFFC00u;
    float base; memcpy(&base, &base_bits, 4);
    const uint32_t sb = (rexp - 32u) << 23;
    float scale; memcpy(&scale, &sb, 4);
    const float step = (float)(est_u & 0x3FFu) * scale;
    const float fy = (float)(bits & 0x7FFFFu);
    float y = eB_mulsub_unfused(step, fy, base);
    float y2 = y * y;
    float hy = y * 0.5f;
    float err = eB_fnms1(ax, y2, 1.0f);
    return eB_fma1(err, hy, y) * ax;
}

static inline __attribute__((always_inline)) float eB_sqrt_exact(float a) {
    return eB_sqrt_ax(eB_xfq1(a));
}

/* For d2 = unfused dx*dx + dy*dy with clamped finite dx/dy: d2 is in
 * [+0, +inf] (never NaN), so clamping is a single signed min against FLT_MAX. */
static inline __attribute__((always_inline)) float eB_sqrt_d2_exact(float d2) {
    uint32_t k_max = 0x7F7FFFFFu;
    float fmax; memcpy(&fmax, &k_max, 4);
    const float ax = _mm_cvtss_f32(_mm_min_ss(eB_ss(d2), eB_ss(fmax)));
    return eB_sqrt_ax(ax);
}

#if defined(__AVX2__)
static inline __attribute__((always_inline)) __m256 eB_xfq8(__m256 v) {
    const eB_consts_t* k = eB_kp();
    __m256i x = _mm256_castps_si256(v);
    x = _mm256_min_epu32(x, _mm256_load_si256((const __m256i*)k->xfq_hi));
    x = _mm256_min_epi32(x, _mm256_load_si256((const __m256i*)k->xfq_lo));
    return _mm256_castsi256_ps(x);
}
#endif

#if defined(__AVX2__) && defined(__FMA__)

static inline __attribute__((always_inline)) __m256i eB_frsqest_lut8(__m256i idx) {
#if defined(__clang__)
    const eB_consts_t* k = eB_kp();
    const __m256i idx2 = _mm256_srli_epi32(idx, 1);
    const __m256 r0 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k->lut_even[0]),  idx2);
    const __m256 r1 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k->lut_even[8]),  idx2);
    const __m256 r2 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k->lut_even[16]), idx2);
    const __m256 r3 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k->lut_even[24]), idx2);
    const __m256 b3 = _mm256_castsi256_ps(_mm256_slli_epi32(idx2, 28));
    const __m256 b4 = _mm256_castsi256_ps(_mm256_slli_epi32(idx2, 27));
    __m256i res = _mm256_castps_si256(_mm256_blendv_ps(
        _mm256_blendv_ps(r0, r1, b3),
        _mm256_blendv_ps(r2, r3, b3), b4));
    res = _mm256_xor_si256(res, _mm256_and_si256(
        _mm256_cmpeq_epi32(idx, _mm256_load_si256((const __m256i*)k->c1)),
        _mm256_load_si256((const __m256i*)k->fix1)));
    res = _mm256_xor_si256(res, _mm256_and_si256(
        _mm256_cmpeq_epi32(idx, _mm256_load_si256((const __m256i*)k->c33)),
        _mm256_load_si256((const __m256i*)k->fix33)));
    res = _mm256_xor_si256(res, _mm256_and_si256(
        _mm256_cmpeq_epi32(idx, _mm256_load_si256((const __m256i*)k->c35)),
        _mm256_load_si256((const __m256i*)k->fix35)));
    return res;
#else
    /* GCC's 8-table lookup avoids the 4-table path's compare/mask/xor delta
     * chain; pair-folding keeps its live range small enough to avoid spills. */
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
    const __m256 m3 = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28));
    const __m256 m4 = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 27));
    const __m256 m5 = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 26));
    /* Fold each pair as soon as its two table permutes finish so GCC keeps
     * the fused loop's loop-carried scalars in registers instead of spilling. */
    const __m256 a0 = _mm256_blendv_ps(
        _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[0]), idx),
        _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[8]), idx), m3);
    const __m256 a1 = _mm256_blendv_ps(
        _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[16]), idx),
        _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[24]), idx), m3);
    const __m256 b0 = _mm256_blendv_ps(a0, a1, m4);
    const __m256 a2 = _mm256_blendv_ps(
        _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[32]), idx),
        _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[40]), idx), m3);
    const __m256 a3 = _mm256_blendv_ps(
        _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[48]), idx),
        _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[56]), idx), m3);
    const __m256 b1 = _mm256_blendv_ps(a2, a3, m4);
    return _mm256_castps_si256(_mm256_blendv_ps(b0, b1, m5));
#endif
}

/* Branchless 8-lane exact SPU sqrt(d2) matching eB_sqrt_exact for ALL float32 values. */
static inline __attribute__((always_inline)) __m256 eB_sqrt8_ax(__m256 ax) {
    const eB_consts_t* k = eB_kp();
    const __m256 fmin = _mm256_castsi256_ps(_mm256_load_si256((const __m256i*)k->fmin));
    const __m256 gt   = _mm256_cmp_ps(ax, fmin, _CMP_GT_OQ);
    const __m256i bits = _mm256_castps_si256(ax);
    const __m256i exp  = _mm256_and_si256(_mm256_srli_epi32(bits, 23), _mm256_load_si256((const __m256i*)k->c_ff));
    const __m256i rexp = _mm256_sub_epi32(_mm256_load_si256((const __m256i*)k->c190),
                                          _mm256_srli_epi32(_mm256_add_epi32(exp, _mm256_load_si256((const __m256i*)k->c1)), 1));
    const __m256i rfr  = eB_frsqest_lut8(_mm256_and_si256(_mm256_srli_epi32(bits, 18), _mm256_load_si256((const __m256i*)k->mask_3f)));
    const __m256i est  = _mm256_or_si256(_mm256_slli_epi32(rexp, 23), rfr);
    /* For exp in [1, 254], rexp is strictly in [63, 189] (always inside spu_fi fast range [14, 244]). */
    const __m256 base = _mm256_castsi256_ps(_mm256_and_si256(est, _mm256_load_si256((const __m256i*)k->mask_fffffc00)));
    const __m256 p2   = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(rexp, _mm256_load_si256((const __m256i*)k->c32)), 23));
    const __m256 step = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(est, _mm256_load_si256((const __m256i*)k->mask_3ff))), p2);
    const __m256 fy   = _mm256_cvtepi32_ps(_mm256_and_si256(bits, _mm256_load_si256((const __m256i*)k->mask_7ffff)));
    const __m256 y    = _mm256_sub_ps(base, _mm256_mul_ps(step, fy));
    const __m256 y2   = _mm256_mul_ps(y, y);
    const __m256 hy   = _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_load_si256((const __m256i*)k->flt_half)));
    const __m256 err  = _mm256_fnmadd_ps(ax, y2, _mm256_castsi256_ps(_mm256_load_si256((const __m256i*)k->flt_one)));
    const __m256 out  = _mm256_mul_ps(_mm256_fmadd_ps(err, hy, y), ax);
    return _mm256_and_ps(gt, out);
}
static inline __attribute__((always_inline)) __m256 eB_sqrt8_exact(__m256 d2) {
    return eB_sqrt8_ax(eB_xfq8(d2));
}
static inline __attribute__((always_inline)) __m256 eB_sqrt8_d2_exact(__m256 d2) {
    const eB_consts_t* k = eB_kp();
    const __m256 ax = _mm256_castsi256_ps(
        _mm256_min_epi32(_mm256_castps_si256(d2), _mm256_load_si256((const __m256i*)k->xfq_lo)));
    return eB_sqrt8_ax(ax);
}
#endif

static inline __attribute__((always_inline)) __m128 eB_sqrt4_ax(__m128 ax) {
    const eB_consts_t* k = eB_kp();
    const __m128 fmin  = _mm_castsi128_ps(_mm_load_si128((const __m128i*)k->fmin));
    const __m128 gt    = _mm_cmpgt_ps(ax, fmin);
    const __m128i bits = _mm_castps_si128(ax);
    const __m128i exp  = _mm_and_si128(_mm_srli_epi32(bits, 23), _mm_load_si128((const __m128i*)k->c_ff));
    const __m128i rexp = _mm_sub_epi32(_mm_load_si128((const __m128i*)k->c190),
                                       _mm_srli_epi32(_mm_add_epi32(exp, _mm_load_si128((const __m128i*)k->c1)), 1));
    const __m128i ridx = _mm_and_si128(_mm_srli_epi32(bits, 18), _mm_load_si128((const __m128i*)k->mask_3f));
    const __m128i rfr  = _mm_setr_epi32(
        (int)spu_frsqest_fraction_lut[_mm_extract_epi32(ridx, 0)],
        (int)spu_frsqest_fraction_lut[_mm_extract_epi32(ridx, 1)],
        (int)spu_frsqest_fraction_lut[_mm_extract_epi32(ridx, 2)],
        (int)spu_frsqest_fraction_lut[_mm_extract_epi32(ridx, 3)]);
    const __m128i est  = _mm_or_si128(_mm_slli_epi32(rexp, 23), rfr);
    const __m128 base  = _mm_castsi128_ps(_mm_and_si128(est, _mm_load_si128((const __m128i*)k->mask_fffffc00)));
    const __m128 p2    = _mm_castsi128_ps(_mm_slli_epi32(_mm_sub_epi32(rexp, _mm_load_si128((const __m128i*)k->c32)), 23));
    const __m128 step  = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(est, _mm_load_si128((const __m128i*)k->mask_3ff))), p2);
    const __m128 fy    = _mm_cvtepi32_ps(_mm_and_si128(bits, _mm_load_si128((const __m128i*)k->mask_7ffff)));
    const __m128 y     = _mm_sub_ps(base, _mm_mul_ps(step, fy));
    const __m128 y2    = _mm_mul_ps(y, y);
    const __m128 hy    = _mm_mul_ps(y, _mm_castsi128_ps(_mm_load_si128((const __m128i*)k->flt_half)));
#if defined(__FMA__)
    const __m128 err   = _mm_fnmadd_ps(ax, y2, _mm_castsi128_ps(_mm_load_si128((const __m128i*)k->flt_one)));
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
static inline __attribute__((always_inline)) __m128 eB_sqrt4_exact(__m128 d2) {
    return eB_sqrt4_ax(spu__xfq(d2));
}
static inline __attribute__((always_inline)) __m128 eB_sqrt4_d2_exact(__m128 d2) {
    const eB_consts_t* k = eB_kp();
    const __m128 ax = _mm_castsi128_ps(
        _mm_min_epi32(_mm_castps_si128(d2), _mm_load_si128((const __m128i*)k->xfq_lo)));
    return eB_sqrt4_ax(ax);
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
        uint32_t off = p_poly + 4u + (uint32_t)idx * 8u;
        __m128 prev_xy = eB_ld_xfq2_raw(ls + off);
        off += 8u;

        /* floor_f and frac are already finite in xfq range. */
        const float frac = t_sx - floor_f;
        const float frac_x = frac;
        float rem  = d_x;
        {
            const __m128 nx_xy = eB_ld_xfq2_raw(ls + off);
            off += 8u;
            /* Endpoints are xfq-clamped finite; a difference can only overflow to
             * +-inf, and the squared sum is clamped to FLT_MAX before sqrt anyway. */
            const __m128 dxdy = _mm_sub_ps(prev_xy, nx_xy);
            prev_xy = nx_xy;
            const float d2 = eB_d2_xfq2(dxdy);
            const float seg_len = eB_sqrt_d2_exact(d2);
            const float seg_left = (1.0f - frac_x) * seg_len;
            const float rem_old = d_x;
            const float inv_len = eB_rcp_len_clamped(seg_len);
            rem = rem_old - seg_left;
            const float pos = eB_fma1(inv_len, rem_old, frac_x);
            const float pos_x = eB_xfq1(pos);
            if (1.0f > pos_x) {
                ctx->gpr[3] = spu__fst(_mm_set1_ps(pos_x + (float)idx));
                return 1;
            }
            idx++;
        }
        /* Steady-state iterations (frac == 0.0f -> seg_left = seg_len). */
        for (; idx < max_seg; idx++, off += 8u) {
            eB_prefetch_ls(ls, off + 64u);
            const __m128 nx_xy = eB_ld_xfq2_raw(ls + off);
            /* Endpoints are xfq-clamped finite; a difference can only overflow to
             * +-inf, and the squared sum is clamped to FLT_MAX before sqrt anyway. */
            const __m128 dxdy = _mm_sub_ps(prev_xy, nx_xy);
            prev_xy = nx_xy;
            const float d2 = eB_d2_xfq2(dxdy);
            const float seg_len = eB_sqrt_d2_exact(d2);
            const float rem_old = eB_xfq1(rem);
            const float inv_len = eB_rcp_len_clamped(seg_len);
            rem = rem_old - seg_len;
            const float pos = eB_fma1(inv_len, rem_old, 0.0f);
            const float pos_x = eB_xfq1(pos);
            if (1.0f > pos_x) {
                ctx->gpr[3] = spu__fst(_mm_set1_ps(pos_x + (float)idx));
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
            frac = t_sx - floor_f;
        }
        if (idx < 0) {
            ctx->gpr[3] = spu_il(0);
            return 1;
        }
        if (__builtin_expect(idx >= max_seg, 0)) return 0;
        uint32_t off = p_poly + 4u + (uint32_t)(idx + 1) * 8u;
        __m128 prev_xy = eB_ld_xfq2_raw(ls + off);
        off -= 8u;
        float rem = d_x;

        /* Iteration 0 (may have frac != 1.0f); floor_f/frac are already finite in xfq range. */
        {
            const float frac_x = frac;
            const __m128 nx_xy = eB_ld_xfq2_raw(ls + off);
            off -= 8u;
            /* Endpoints are xfq-clamped finite; a difference can only overflow to
             * +-inf, and the squared sum is clamped to FLT_MAX before sqrt anyway. */
            const __m128 dxdy = _mm_sub_ps(prev_xy, nx_xy);
            prev_xy = nx_xy;
            const float d2 = eB_d2_xfq2(dxdy);
            const float seg_len = eB_sqrt_d2_exact(d2);
            const float rem_old = d_x;
            const float inv_len = eB_rcp_len_clamped(seg_len);
            const float seg_used = frac_x * seg_len;
            rem = rem_old - seg_used;
            const float pos = eB_fma1(inv_len, rem_old, frac_x);
            const float pos_x = eB_xfq1(pos);
            if (!(0.0f > pos_x)) {
                ctx->gpr[3] = spu__fst(_mm_set1_ps(pos_x + (float)idx));
                return 1;
            }
            idx--;
        }
        /* Steady-state iterations (frac == 1.0f -> seg_used = seg_len). */
        for (; idx >= 0; idx--, off -= 8u) {
            eB_prefetch_ls(ls, off - 64u);
            const __m128 nx_xy = eB_ld_xfq2_raw(ls + off);
            /* Endpoints are xfq-clamped finite; a difference can only overflow to
             * +-inf, and the squared sum is clamped to FLT_MAX before sqrt anyway. */
            const __m128 dxdy = _mm_sub_ps(prev_xy, nx_xy);
            prev_xy = nx_xy;
            const float d2 = eB_d2_xfq2(dxdy);
            const float seg_len = eB_sqrt_d2_exact(d2);
            const float rem_old = eB_xfq1(rem);
            const float inv_len = eB_rcp_len_clamped(seg_len);
            rem = rem_old - seg_len;
            const float pos = eB_fma1(inv_len, rem_old, 1.0f);
            const float pos_x = eB_xfq1(pos);
            if (!(0.0f > pos_x)) {
                ctx->gpr[3] = spu__fst(_mm_set1_ps(pos_x + (float)idx));
                return 1;
            }
        }
        ctx->gpr[3] = spu_il(0);
        return 1;
    }
}

/* Slow-path boundary-aware accumulation for the rare chunks containing i_start/i_end. */
static __attribute__((noinline)) float eB_accum_slow(
    float acc, const float* la, int n, int i, int i_start, int i_end,
    float w_sta_x, float w_end_x) {
    for (int k = 0; k < n; k++) {
        const int32_t cur = i + k;
        const float acc_x = eB_xfq1(acc);
        if (cur == i_start)      acc = eB_fma1(la[k], w_sta_x, acc_x);
        else if (cur == i_end)   acc = eB_fma1(la[k], w_end_x, acc_x);
        else                     acc = acc_x + la[k];
    }
    return acc;
}

static inline __attribute__((always_inline)) __m128 eB_acc_lane0(__m128 accv, __m128 lanes) {
    return _mm_add_ss(eB_xfq_v(accv), lanes);
}
static inline __attribute__((always_inline)) __m128 eB_acc_lane1(__m128 accv, __m128 lanes) {
    return _mm_add_ss(eB_xfq_v(accv), _mm_shuffle_ps(lanes, lanes, 0x55));
}
static inline __attribute__((always_inline)) __m128 eB_acc_lane2(__m128 accv, __m128 lanes) {
    return _mm_add_ss(eB_xfq_v(accv), _mm_shuffle_ps(lanes, lanes, 0xAA));
}
static inline __attribute__((always_inline)) __m128 eB_acc_lane3(__m128 accv, __m128 lanes) {
    return _mm_add_ss(eB_xfq_v(accv), _mm_shuffle_ps(lanes, lanes, 0xFF));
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
    /* Segment lengths are <= sqrt(FLT_MAX) < 2e19 and n <= 8192, so an initial
     * |acc| < 1e36 guarantees every intermediate |acc| < 1e37: xfq is the
     * identity throughout the loop. Hoist the guard out of the block loop. */
    const int fast_acc = fabsf(acc) < 1e36f;

#if defined(__AVX2__) && defined(__FMA__)
    const __m256i v_bswap = _mm256_setr_epi8(
        3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
        3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
    uint32_t pf_off = ptr + 128u;
    __m128 accv = eB_ss(acc);
    for (; i + 8 <= i_end + 1; i += 8, p += 64u, pf_off += 64u) {
        eB_prefetch_ls(ls, pf_off);
        /* Two 32B loads (0,32) feed vperm2i128 lane pairing (0,32)/(16,48)
         * before the bswap, replacing four 16B loads + inserts. */
        const __m256i a = _mm256_loadu_si256((const __m256i*)(p + 0));
        const __m256i b = _mm256_loadu_si256((const __m256i*)(p + 32));
        const __m256i v0 = _mm256_shuffle_epi8(
            _mm256_permute2x128_si256(a, b, 0x20), v_bswap);
        const __m256i v1 = _mm256_shuffle_epi8(
            _mm256_permute2x128_si256(a, b, 0x31), v_bswap);
        const __m256 v_nx = eB_xfq8(_mm256_shuffle_ps(_mm256_castsi256_ps(v0), _mm256_castsi256_ps(v1), _MM_SHUFFLE(2, 0, 2, 0)));
        const __m256 v_ny = eB_xfq8(_mm256_shuffle_ps(_mm256_castsi256_ps(v0), _mm256_castsi256_ps(v1), _MM_SHUFFLE(3, 1, 3, 1)));

        const __m256i v_nx_i = _mm256_castps_si256(v_nx);
        const __m256i v_ny_i = _mm256_castps_si256(v_ny);
        const __m256i v_px_hi = _mm256_permute2x128_si256(
            _mm256_castsi128_si256(_mm_slli_si128(_mm_castps_si128(eB_ss(px_x)), 12)), v_nx_i, 0x20);
        const __m256i v_py_hi = _mm256_permute2x128_si256(
            _mm256_castsi128_si256(_mm_slli_si128(_mm_castps_si128(eB_ss(py_x)), 12)), v_ny_i, 0x20);
        const __m256 v_px = _mm256_castsi256_ps(_mm256_alignr_epi8(v_nx_i, v_px_hi, 12));
        const __m256 v_py = _mm256_castsi256_ps(_mm256_alignr_epi8(v_ny_i, v_py_hi, 12));
        /* Clamped finite endpoints: overflow to +-inf is absorbed by the
         * FLT_MAX clamp in eB_sqrt8_d2_exact. */
        const __m256 dx   = _mm256_sub_ps(v_px, v_nx);
        const __m256 dy   = _mm256_sub_ps(v_py, v_ny);
        /* Retire v_nx/v_ny into the scalar tail vertex before the sqrt LUT block
         * to keep the loop's 32-byte temporaries from spilling. */
        const __m128 nx_hi = _mm256_extractf128_ps(v_nx, 1);
        const __m128 ny_hi = _mm256_extractf128_ps(v_ny, 1);
        px_x = _mm_cvtss_f32(_mm_shuffle_ps(nx_hi, nx_hi, 0xFF));
        py_x = _mm_cvtss_f32(_mm_shuffle_ps(ny_hi, ny_hi, 0xFF));
        /* Materialize the last-vertex scalars before the sqrt block so Clang
         * does not keep v_nx/v_ny live across it and spill two YMMs. */
#if defined(__clang__)
        __m128 pxv = eB_ss(px_x), pyv = eB_ss(py_x);
        __asm__("" : "+x"(pxv), "+x"(pyv));
        px_x = _mm_cvtss_f32(pxv); py_x = _mm_cvtss_f32(pyv);
#endif

        const __m256 d2   = _mm256_add_ps(eB_mul8_unfused(dx, dx), eB_mul8_unfused(dy, dy));
        const __m256 lens = eB_sqrt8_d2_exact(d2);

        if (__builtin_expect((i_start < i || i_start >= i + 8) && (i_end >= i + 8), 1)) {
            const __m128 lo = _mm256_castps256_ps128(lens);
            const __m128 hi = _mm256_extractf128_ps(lens, 1);
            /* Each segment length is <= sqrt(FLT_MAX) < 2e19, so when |acc| < 1e37
             * no intermediate sum can overflow and xfq is the identity: accumulate
             * in exact sequential order without the per-lane clamp chain. */
            if (__builtin_expect(fast_acc, 1)) {
                accv = _mm_add_ss(accv, lo);
                accv = _mm_add_ss(accv, _mm_shuffle_ps(lo, lo, 0x55));
                accv = _mm_add_ss(accv, _mm_shuffle_ps(lo, lo, 0xAA));
                accv = _mm_add_ss(accv, _mm_shuffle_ps(lo, lo, 0xFF));
                accv = _mm_add_ss(accv, hi);
                accv = _mm_add_ss(accv, _mm_shuffle_ps(hi, hi, 0x55));
                accv = _mm_add_ss(accv, _mm_shuffle_ps(hi, hi, 0xAA));
                accv = _mm_add_ss(accv, _mm_shuffle_ps(hi, hi, 0xFF));
            } else {
                accv = eB_acc_lane0(accv, lo);
                accv = eB_acc_lane1(accv, lo);
                accv = eB_acc_lane2(accv, lo);
                accv = eB_acc_lane3(accv, lo);
                accv = eB_acc_lane0(accv, hi);
                accv = eB_acc_lane1(accv, hi);
                accv = eB_acc_lane2(accv, hi);
                accv = eB_acc_lane3(accv, hi);
            }
        } else {
            __attribute__((aligned(32))) float la[8];
            _mm256_store_ps(la, lens);
            acc = eB_accum_slow(_mm_cvtss_f32(accv), la, 8, i, i_start, i_end, w_sta_x, w_end_x);
            accv = eB_ss(acc);
        }
    }
    acc = _mm_cvtss_f32(accv);
#else
    const __m128i v_bswap = spu_nk_bswap32_mask();
    uint32_t pf_off = ptr + 128u;
    __m128 accv = eB_ss(acc);
    for (; i + 4 <= i_end + 1; i += 4, p += 32u, pf_off += 32u) {
        eB_prefetch_ls(ls, pf_off);
        const __m128 v0 = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p + 0)), v_bswap));
        const __m128 v1 = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p + 16)), v_bswap));
        const __m128 v_nx = spu__xfq(_mm_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0)));
        const __m128 v_ny = spu__xfq(_mm_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 1, 3, 1)));
        const __m128 v_px = _mm_castsi128_ps(_mm_alignr_epi8(_mm_castps_si128(v_nx), _mm_castps_si128(_mm_set1_ps(px_x)), 12));
        const __m128 v_py = _mm_castsi128_ps(_mm_alignr_epi8(_mm_castps_si128(v_ny), _mm_castps_si128(_mm_set1_ps(py_x)), 12));
        const __m128 dx   = _mm_sub_ps(v_px, v_nx);
        const __m128 dy   = _mm_sub_ps(v_py, v_ny);
        px_x = _mm_cvtss_f32(_mm_shuffle_ps(v_nx, v_nx, 0xFF));
        py_x = _mm_cvtss_f32(_mm_shuffle_ps(v_ny, v_ny, 0xFF));
        const __m128 d2   = _mm_add_ps(eB_mul4_unfused(dx, dx), eB_mul4_unfused(dy, dy));
        const __m128 lens = eB_sqrt4_d2_exact(d2);

        if (__builtin_expect((i_start < i || i_start >= i + 4) && (i_end >= i + 4), 1)) {
            if (__builtin_expect(fast_acc, 1)) {
                accv = _mm_add_ss(accv, lens);
                accv = _mm_add_ss(accv, _mm_shuffle_ps(lens, lens, 0x55));
                accv = _mm_add_ss(accv, _mm_shuffle_ps(lens, lens, 0xAA));
                accv = _mm_add_ss(accv, _mm_shuffle_ps(lens, lens, 0xFF));
            } else {
                accv = eB_acc_lane0(accv, lens);
                accv = eB_acc_lane1(accv, lens);
                accv = eB_acc_lane2(accv, lens);
                accv = eB_acc_lane3(accv, lens);
            }
        } else {
            float la[4];
            _mm_storeu_ps(la, lens);
            acc = eB_accum_slow(_mm_cvtss_f32(accv), la, 4, i, i_start, i_end, w_sta_x, w_end_x);
            accv = eB_ss(acc);
        }
    }
    acc = _mm_cvtss_f32(accv);
#endif

    {
        uint32_t off = (uint32_t)(p - ls);
        __m128 prev_xy = eB_pack_xfq2(px_x, py_x);
        for (; i <= i_end; i++, off += 8u) {
            const __m128 nx_xy = eB_ld_xfq2_raw(ls + off);
            const __m128 dxdy  = _mm_sub_ps(prev_xy, nx_xy);
            prev_xy = nx_xy;
            const float d2    = eB_d2_xfq2(dxdy);
            const float len_x = eB_sqrt_d2_exact(d2);
            const float acc_x = eB_xfq1(acc);
            if (i == i_start)    acc = eB_fma1(len_x, w_sta_x, acc_x);
            else if (i == i_end) acc = eB_fma1(len_x, w_end_x, acc_x);
            else                 acc = acc_x + len_x;
        }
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
    const eB_consts_t* k = eB_kp();
    const __m256i xfq_lo = _mm256_load_si256((const __m256i*)k->xfq_lo);
    const __m256 v_qx = _mm256_set1_ps(qx);
    const __m256 v_qy = _mm256_set1_ps(qy);
    __m256 v_bmax = _mm256_set1_ps(orig_best_x);
    __m256 v_ovf  = _mm256_setzero_ps();
    uint32_t pf_off = ptr0 + 4u + 128u;
    for (; i + 8 <= cnt; i += 8, p += 64u, pf_off += 64u) {
        eB_prefetch_ls(ls, pf_off);
        const __m256 v0 = _mm256_castsi256_ps(_mm256_shuffle_epi8(
            _mm256_loadu_si256((const __m256i*)(p + 0)), v_bswap));
        const __m256 v1 = _mm256_castsi256_ps(_mm256_shuffle_epi8(
            _mm256_loadu_si256((const __m256i*)(p + 32)), v_bswap));
        const __m256 v_px = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0));
        const __m256 v_py = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 1, 3, 1));
        const __m256 dx_x = _mm256_sub_ps(v_px, v_qx);
        const __m256 dy_x = _mm256_sub_ps(v_py, v_qy);
        /* Every xfloat clamp in this scan is an identity on finite results;
         * any inf/NaN (overflow, exponent-255 input) makes d2 non-finite and
         * trips the unordered != overflow guard below, which reruns the exact
         * scalar tail (with its per-square clamps) from the original vertices. */
        const __m256 d2   = _mm256_add_ps(eB_mul8_unfused(dx_x, dx_x), eB_mul8_unfused(dy_x, dy_x));
        const __m256 d2_x = _mm256_castsi256_ps(_mm256_min_epi32(_mm256_castps_si256(d2), xfq_lo));
        v_ovf  = _mm256_or_ps(v_ovf, _mm256_cmp_ps(d2_x, d2, _CMP_NEQ_UQ));
        v_bmax = eB_maxps256(v_bmax, d2_x);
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
    uint32_t pf_off = ptr0 + 4u + 128u;
    for (; i + 4 <= cnt; i += 4, p += 32u, pf_off += 32u) {
        eB_prefetch_ls(ls, pf_off);
        const __m128 v0 = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p + 0)), v_bswap));
        const __m128 v1 = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p + 16)), v_bswap));
        const __m128 v_px = _mm_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0));
        const __m128 v_py = _mm_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 1, 3, 1));
        const __m128 dx_x = _mm_sub_ps(v_px, v_qx);
        const __m128 dy_x = _mm_sub_ps(v_py, v_qy);
        /* Same deferred-clamp contract as the AVX2 loop above: non-finite d2
         * trips _mm_cmpneq_ps (unordered) and reruns the exact scalar tail. */
        const __m128 d2   = _mm_add_ps(eB_mul4_unfused(dx_x, dx_x), eB_mul4_unfused(dy_x, dy_x));
        const __m128 d2_x = eB_xfq_pos4(d2);
        v_ovf  = _mm_or_ps(v_ovf, _mm_cmpneq_ps(d2_x, d2));
        v_bmax = eB_maxps(v_bmax, d2_x);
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

    {
        uint32_t off = (uint32_t)(p - ls);
        float best_x = eB_xfq1(best);
        const __m128 qxy = eB_pack_xfq2(qx, qy);
        for (; i < cnt; i++, off += 8u) {
            const __m128 vxy  = eB_ld_xfq2_raw(ls + off);
            /* Squares are xfq_pos-clamped below, absorbing any difference overflow. */
            const __m128 dxdy = _mm_sub_ps(vxy, qxy);
            const __m128 sq   = eB_xfq_pos4(_mm_mul_ps(dxdy, dxdy));
            const float d2 = _mm_cvtss_f32(_mm_add_ss(sq, _mm_shuffle_ps(sq, sq, 0x55)));
            const float d2_x = eB_xfq_pos1(d2);
            if (!(best_x > d2_x)) { best = d2; best_x = d2_x; }
        }
    }

    ctx->gpr[80] = spu__fst(_mm_set1_ps(best));
    return 1;
}

#endif /* __SSE4_1__ && SPU__FSIMD */
#endif /* SPU_EBAC8_VM_H */
