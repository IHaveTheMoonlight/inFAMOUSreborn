/* spu_e2128_vm.h -- Wave 30 / Opt-09: 100% cross-vendor portable (SSE4.1/AVX2/FMA3)
 * bit-exact native physics/crowd capsule solver for jobmod_54e4b59fdaf0_e2128 (ovl 207, 25% of w0).
 *
 * Accelerates:
 *   1. spu_nk_e2128_broadphase (00004ECC): Hoists body-i AABB, lazily loads IDs/flags/pos/vel,
 *      hoists LS bounds check out of the j loop, and inlines 00005128 + 00005C00 + 00005D0C.
 *   2. spu_nk_e2128_4E50 (00004E50): Fuses the entire 10-iteration solver loop with an aligned
 *      SoA AABB cache (updated in-place by phase 5040) scanned 8-wide in AVX2 (or 4-wide SSE4.1)
 *      with lazy Z-axis rejection, eliminating ~10*N^2 scattered 208B-strided loads/bswaps/xfq.
 *   3. spu_nk_e2128_50E8 (000050E8), spu_nk_e2128_5040 (00005040),
 *      and spu_nk_e2128_52A8 (000052A8/000052DC obstacle AABB scan) for the r101 > 0 path.
 *
 * 100.000% bit-exact under SPU MXCSR (FZ+DAZ+RTZ) for both AVX2+FMA and SSE4.1-only builds.
 */
#ifndef SPU_E2128_VM_H
#define SPU_E2128_VM_H

#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <smmintrin.h>
#if defined(__AVX2__) || defined(__FMA__)
#include <immintrin.h>
#endif

/* Low-lane scalar vector: clang skips the zeroing blend that _mm_set_ss emits
 * for every scalar op (only the low lane is consumed). GCC keeps _mm_set_ss. */
static inline __attribute__((always_inline)) __m128 e2_ss(float f) {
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

static inline __attribute__((always_inline)) float e2_rd_f32(const uint8_t* ls, uint32_t addr) {
    uint32_t v = spu_nk_rd32_be(ls, addr);
    float f; memcpy(&f, &v, 4);
    return f;
}

static inline __attribute__((always_inline)) float e2_rd_f32_raw(const uint8_t* ls, uint32_t off) {
    uint32_t v; memcpy(&v, ls + off, 4);
    v = __builtin_bswap32(v);
    float f; memcpy(&f, &v, 4);
    return f;
}

static inline __attribute__((always_inline)) u128 e2_pref_u32(uint32_t v) {
    return spu__vo(_mm_cvtsi32_si128((int)v));
}

static inline __attribute__((always_inline)) void e2_wr_f32(uint8_t* ls, uint32_t addr, float f) {
    uint32_t v; memcpy(&v, &f, 4);
    v = __builtin_bswap32(v);
    memcpy(ls + (addr & (SPU_LS_MASK & ~3u)), &v, 4);
}

static inline __attribute__((always_inline)) void e2_prefetch_ls(
    const uint8_t* ls, uint32_t off) {
    _mm_prefetch((const char*)(ls + (off & SPU_LS_MASK)), _MM_HINT_T0);
}

/* Shared aligned clamp-limit vectors for both the 128-bit and 256-bit xfloat clamps. */
typedef struct __attribute__((aligned(32))) {
    uint32_t hi[8];
    uint32_t lo[8];
} e2_xfq_consts_t;
static const e2_xfq_consts_t e2_xfq_k = {
    { 0xFF7FFFFFu, 0xFF7FFFFFu, 0xFF7FFFFFu, 0xFF7FFFFFu,
      0xFF7FFFFFu, 0xFF7FFFFFu, 0xFF7FFFFFu, 0xFF7FFFFFu },
    { 0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu,
      0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu },
};

/* Centralize the clamp-limit and BE byte-swap constants for the AVX2 32B
 * and 128-bit hot loops; on AVX2 the 128-bit view borrows the low lane of
 * the same broadcast mask, and all raw f4 loads/stores share these helpers. */
#if defined(__AVX2__)
static inline __attribute__((always_inline)) __m256i e2_bswap8(void) {
    return _mm256_broadcastsi128_si256(spu_nk_bswap32_mask());
}
static inline __attribute__((always_inline)) __m128i e2_bswap4(void) {
    return _mm256_castsi256_si128(e2_bswap8());
}
static inline __attribute__((always_inline)) __m256i e2_xfq_hi8(void) {
    return _mm256_load_si256((const __m256i*)e2_xfq_k.hi);
}
static inline __attribute__((always_inline)) __m256i e2_xfq_lo8(void) {
    return _mm256_load_si256((const __m256i*)e2_xfq_k.lo);
}
static inline __attribute__((always_inline)) __m128i e2_xfq_hi4(void) {
    return _mm256_castsi256_si128(e2_xfq_hi8());
}
static inline __attribute__((always_inline)) __m128i e2_xfq_lo4(void) {
    return _mm256_castsi256_si128(e2_xfq_lo8());
}
#else
static inline __attribute__((always_inline)) __m128i e2_bswap4(void) {
    return spu_nk_bswap32_mask();
}
static inline __attribute__((always_inline)) __m128i e2_xfq_hi4(void) {
    return _mm_load_si128((const __m128i*)e2_xfq_k.hi);
}
static inline __attribute__((always_inline)) __m128i e2_xfq_lo4(void) {
    return _mm_load_si128((const __m128i*)e2_xfq_k.lo);
}
#endif

static inline __attribute__((always_inline)) __m128 e2_ld_f4_raw(
    const uint8_t* ls, uint32_t off) {
    const __m128i x = _mm_loadu_si128((const __m128i*)(ls + off));
    return _mm_castsi128_ps(_mm_shuffle_epi8(x, e2_bswap4()));
}
static inline __attribute__((always_inline)) void e2_st_f4_raw(
    uint8_t* ls, uint32_t off, __m128 v) {
    _mm_storeu_si128((__m128i*)(ls + off),
                     _mm_shuffle_epi8(_mm_castps_si128(v), e2_bswap4()));
}

#if defined(__AVX2__)
static inline __attribute__((always_inline)) __m256 e2_xfq8(__m256 v) {
    __m256i x = _mm256_castps_si256(v);
    x = _mm256_min_epu32(x, e2_xfq_hi8());
    x = _mm256_min_epi32(x, e2_xfq_lo8());
    return _mm256_castsi256_ps(x);
}
#endif

/* Vector xfloat clamp; delegates to spu__xfq under the runtime-limit build so
 * SPU_XFLOAT=0 stays bit-identical, otherwise uses the shared aligned limits. */
static inline __attribute__((always_inline)) __m128 e2_xfq_v(__m128 v) {
#if defined(SPU_XFLOAT_RUNTIME)
    return spu__xfq(v);
#else
    __m128i x = _mm_castps_si128(v);
    x = _mm_min_epu32(x, e2_xfq_hi4());
    x = _mm_min_epi32(x, e2_xfq_lo4());
    return _mm_castsi128_ps(x);
#endif
}

/* Pure-XMM SSE4.1 xfloat clamp (zero GPR<->XMM domain-crossing stalls; bit-exact with spu__xfq). */
static inline __attribute__((always_inline)) float e2_xfq1(float f) {
    __m128i x = _mm_castps_si128(e2_ss(f));
    x = _mm_min_epu32(x, e2_xfq_hi4());
    x = _mm_min_epi32(x, e2_xfq_lo4());
    return _mm_cvtss_f32(_mm_castsi128_ps(x));
}

/* Exact packed max/min: GCC 15 lowers _mm_max_ps/_mm_min_ps to cmp+blend;
 * on AVX emit one 3-operand vmaxps/vminps pair (bit-identical for finite
 * xfq operands). Other targets keep the intrinsic. */
static inline __attribute__((always_inline)) __m128 e2_maxps(__m128 a, __m128 b) {
#if defined(__GNUC__) && !defined(__clang__) && defined(__AVX__)
    __m128 r;
    __asm__("vmaxps %2, %1, %0" : "=x"(r) : "x"(a), "x"(b));
    return r;
#else
    return _mm_max_ps(a, b);
#endif
}
static inline __attribute__((always_inline)) __m128 e2_minps(__m128 a, __m128 b) {
#if defined(__GNUC__) && !defined(__clang__) && defined(__AVX__)
    __m128 r;
    __asm__("vminps %2, %1, %0" : "=x"(r) : "x"(a), "x"(b));
    return r;
#else
    return _mm_min_ps(a, b);
#endif
}

static inline __attribute__((always_inline)) __m128 e2_fma(__m128 a, __m128 b, __m128 c) {
#if defined(__FMA__)
    return _mm_fmadd_ps(a, b, c);
#else
    float fa[4], fb[4], fc[4], fr[4];
    _mm_storeu_ps(fa, a); _mm_storeu_ps(fb, b); _mm_storeu_ps(fc, c);
    for (int i = 0; i < 4; i++) fr[i] = fmaf(fa[i], fb[i], fc[i]);
    return _mm_loadu_ps(fr);
#endif
}

static inline __attribute__((always_inline)) __m128 e2_fnms(__m128 a, __m128 b, __m128 c) {
#if defined(__FMA__)
    return _mm_fnmadd_ps(a, b, c);
#else
    float fa[4], fb[4], fc[4], fr[4];
    _mm_storeu_ps(fa, a); _mm_storeu_ps(fb, b); _mm_storeu_ps(fc, c);
    for (int i = 0; i < 4; i++) fr[i] = fmaf(-fa[i], fb[i], fc[i]);
    return _mm_loadu_ps(fr);
#endif
}

static inline __attribute__((always_inline)) float e2_fma1(float a, float b, float c) {
#if defined(__FMA__)
    return __builtin_fmaf(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

static inline __attribute__((always_inline)) float e2_fnms1(float a, float b, float c) {
#if defined(__FMA__)
    return __builtin_fmaf(-a, b, c);
#else
    return fmaf(-a, b, c);
#endif
}

/* Outlined cold fi path (estimate exponent outside the [33,244] fast range). */
static __attribute__((noinline)) float e2_fi_slow(uint32_t bits, uint32_t est_u) {
    return e2_xfq1(spu_nk_fi_exact(bits, est_u));
}

/* Exact fast-path spu_nk_fi_exact for est_u exponent in [33,244] (finite y, no xfq). */
static inline __attribute__((always_inline)) float e2_fi_fast(
    uint32_t bits, uint32_t est_u, uint32_t est_exp) {
    const uint32_t base_bits = est_u & 0xFFFFFC00u;
    float base; memcpy(&base, &base_bits, 4);
    const uint32_t sb = (est_exp - 32u) << 23;
    float scale; memcpy(&scale, &sb, 4);
    /* est_exp is in [33,244] here, so base is finite and nonzero: its sign bit
     * is the step sign (avoids compare+blend under directed MXCSR modes). */
    const __m128 base_v = e2_ss(base);
    const __m128 signmask = _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u));
    __m128 step_v = _mm_mul_ss(
        _mm_cvtsi32_ss(_mm_setzero_ps(), (int)(est_u & 0x3FFu)),
        e2_ss(scale));
    step_v = _mm_xor_ps(step_v, _mm_and_ps(base_v, signmask));
    const float fy = (float)(bits & 0x7FFFFu);
    __m128 prod = _mm_mul_ss(step_v, e2_ss(fy));
#if defined(__GNUC__)
    __asm__("" : "+x"(prod));
#endif
    return _mm_cvtss_f32(_mm_sub_ss(base_v, prod));
}

/* Fast/slow fi selection shared by rcp, rsqrt, and 5AE0. */
static inline __attribute__((always_inline)) float e2_fi_select(
    uint32_t bits, uint32_t est_u, uint32_t est_exp) {
    return __builtin_expect(est_exp >= 33u && est_exp <= 244u, 1)
        ? e2_fi_fast(bits, est_u, est_exp)
        : e2_fi_slow(bits, est_u);
}

/* Exact 1-lane SPU frest + fi + 1 NR step for 1.0f / a (zero 4-lane overhead).
 * Matches spu_frest -> spu_fi -> spu_fnms(y, a, 1.0f) -> spu_fma(err, y, y). */
static inline __attribute__((always_inline)) float e2_rcp_core(uint32_t bits, float ax) {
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
    const float y = e2_fi_select(bits, est_u, est_exp);
    float err = e2_fnms1(y, ax, 1.0f);
    return e2_fma1(err, y, y);
}

static inline __attribute__((always_inline)) float e2_rcp_exact(float a) {
    uint32_t bits; memcpy(&bits, &a, 4);
    return e2_rcp_core(bits, e2_xfq1(a));
}

static inline __attribute__((always_inline)) float e2_rcp_exact_clamped(float a) {
    uint32_t bits; memcpy(&bits, &a, 4);
    return e2_rcp_core(bits, a);
}

/* Opaque runtime values so 1.0f/2.0f reciprocals honor the active MXCSR mode
 * instead of being constant-folded under default round-to-nearest. */
static inline __attribute__((always_inline)) void e2_rcp_weight_consts(
    float* out_rcp1, float* out_rcp2) {
    __m128 v1 = _mm_castsi128_ps(_mm_set1_epi32(0x3F800000));
    __m128 v2 = _mm_castsi128_ps(_mm_set1_epi32(0x40000000));
#if defined(__GNUC__)
    __asm__("" : "+x"(v1));
    __asm__("" : "+x"(v2));
#endif
    *out_rcp1 = e2_rcp_exact_clamped(_mm_cvtss_f32(v1));
    *out_rcp2 = e2_rcp_exact_clamped(_mm_cvtss_f32(v2));
}

/* Exact 1-lane SPU frsqest + fi + 1 NR step for 1.0f / sqrt(a).
 * Matches spu_frsqest -> spu_fi -> fm(y,y) -> fm(y,0.5) -> fnms(a,y2,1) -> fma(err,hy,y). */
static inline __attribute__((always_inline)) float e2_rsqrt_core(uint32_t bits, float ax) {
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t rexp = (exp == 0u) ? 0xFFu : (190u - (exp + 1u) / 2u);
    uint32_t est_u = (rexp << 23) | (spu_frsqest_fraction_lut[(bits >> 18) & 0x3Fu] & 0x7FFFFFu);
    const float y = e2_fi_select(bits, est_u, rexp);
    float y2 = y * y;
    float hy = y * 0.5f;
    float err = e2_fnms1(ax, y2, 1.0f);
    return e2_fma1(err, hy, y);
}

static inline __attribute__((always_inline)) float e2_rsqrt_exact(float a) {
    uint32_t bits; memcpy(&bits, &a, 4);
    return e2_rsqrt_core(bits, e2_xfq1(a));
}

/* Exact SPU 5D0C sqrt(a): (a > 0x00800000_f) ? rsqrt_exact(a) * a : 0.0f. */
static inline __attribute__((always_inline)) float e2_sqrt_5D0C(float a) {
    uint32_t k_min = 0x00800000u;
    float f_min; memcpy(&f_min, &k_min, 4);
    float ax = e2_xfq1(a);
    if (__builtin_expect(!(ax > f_min), 0)) return 0.0f;
    uint32_t bits; memcpy(&bits, &a, 4);
    return e2_rsqrt_core(bits, ax) * ax;
}

static inline __attribute__((always_inline)) float e2_dot3_exact(__m128 a, __m128 b) {
    const __m128 p = _mm_mul_ps(a, b);
    const __m128 py = _mm_shuffle_ps(p, p, 0x55);
    const __m128 pz = _mm_shuffle_ps(p, p, 0xAA);
    return _mm_cvtss_f32(_mm_add_ss(_mm_add_ss(p, py), pz));
}

/* Outlined cold path for 5AE0 when velocity exceeds max_spd. Keeps the
 * rsqrt/fi/rcp sequence out of the phase-5040 loops' hot register allocation
 * and I-cache footprint. */
static __attribute__((noinline)) __m128 e2_5AE0_scale_slow(
    __m128 vx, float m0, float d2) {
    uint32_t bits; memcpy(&bits, &d2, 4);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t rexp = (exp == 0u) ? 0xFFu : (190u - (exp + 1u) / 2u);
    uint32_t est_u = (rexp << 23) | (spu_frsqest_fraction_lut[(bits >> 18) & 0x3Fu] & 0x7FFFFFu);
    float y = e2_fi_select(bits, est_u, rexp);
    uint32_t u_1p1 = 0x3F800001u;
    float f_1p1; memcpy(&f_1p1, &u_1p1, 4);
    float r16 = e2_xfq1(y * d2);
    float r15 = e2_xfq1(e2_fnms1(y, r16, f_1p1));
    float r17 = e2_xfq1(r16 * 0.5f);
    float len = e2_fma1(r15, r17, r16);
    float scale = e2_rcp_exact(len) * m0;
    return _mm_mul_ps(_mm_set1_ps(scale), vx);
}

/* Exact SPU 5AE0 vector length clamp: if dot3(v,v) > max_spd^2, scale v to max_spd.
 * Note 5AE0 uses 0x3F800001 (1.0f + 1 ulp) in its sqrt NR step!
 * v_max_x is the already-xfq-clamped body header; lane 0 is max_spd (shared
 * with the dt clamp in phase 5040 so each header is clamped only once). */
static inline __attribute__((always_inline)) __m128 e2_5AE0_clamp(
    __m128 v, __m128 v_max_x, __m128* out_xfq) {
    const __m128 vx = e2_xfq_v(v);
    const float d2 = e2_dot3_exact(vx, vx);
    const float m0 = _mm_cvtss_f32(v_max_x);
    const float m2 = m0 * m0;
    if (__builtin_expect(!(d2 > m2), 1)) {
        *out_xfq = vx;
        return vx;
    }

    const __m128 raw = e2_5AE0_scale_slow(vx, m0, d2);
    /* Fast path already returned clamped vx; the rare scaled path still needs
     * xfq before the integration FMA, while LS keeps the raw 5AE0 result. */
    *out_xfq = e2_xfq_v(raw);
    return raw;
}

static inline __attribute__((always_inline)) int e2_constants_ok(
    u128 r97, u128 r98, u128 r99, u128 r102, u128 r104, u128 r105) {
    return (r98._u32[0] == 0x04050607u &&
            r97._u32[0] == 0x08090A0Bu &&
            r99._u32[0] == 0x04050607u && r99._u32[1] == 0x08090A0Bu &&
            r99._u32[2] == 0x00010203u && r99._u32[3] == 0x00010203u &&
            r102._u32[0] == 0u && r102._u32[1] == 0u && r102._u32[2] == 0x3F800000u && r102._u32[3] == 0u &&
            r104._u32[0] == r102._u32[0] && r104._u32[1] == r102._u32[1] &&
            r104._u32[2] == r102._u32[2] && r104._u32[3] == r102._u32[3] &&
            r105._u32[0] == r102._u32[0] && r105._u32[1] == r102._u32[1] &&
            r105._u32[2] == r102._u32[2] && r105._u32[3] == r102._u32[3]);
}

/* Outlined narrowphase + impulse (5128 + 5C00 + 5D0C) shrinks 4E50 from ~16 KiB (half of Zen 2 L1i).
 * Intentionally omit __attribute__((cold)) to avoid GCC 15 cold propagation into caller loops. */
static __attribute__((noinline)) void e2_narrowphase_5128(
    uint8_t* __restrict ls, uint32_t r1, uint32_t r81, uint32_t r80,
    float r90_x, __m128 i_p0, __m128 i_v80, float i_h,
    float r94_f, float r110_f,
    __m128* out_r85, __m128* out_r86) {
    const __m128 mask_not_z = _mm_castsi128_ps(_mm_setr_epi32(-1, -1, 0, -1)); /* ~fsmbi(0xF0) */
    const __m128 v_zero     = _mm_setzero_ps();
    const __m128 v_y_up     = _mm_setr_ps(0.0f, 1.0f, 0.0f, 0.0f);
    const __m128 v_z_up     = _mm_setr_ps(0.0f, 0.0f, 1.0f, 0.0f);
    const __m128 v_sign     = _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u));

    const float j_h   = e2_xfq1(e2_rd_f32(ls, r80 + 24u));
    const float r83_f = (i_h > j_h) ? j_h : i_h; /* already xfq-clamped */
    const __m128 v_r83 = _mm_set1_ps(r83_f);

    const __m128 j_p0  = e2_xfq_v(spu_nk_ld_f4(ls, r80 + 0x30u));
    const __m128 j_v80 = e2_xfq_v(spu_nk_ld_f4(ls, r80 + 0x80u));

    const __m128 r87 = _mm_and_ps(_mm_sub_ps(j_p0, i_p0), mask_not_z);
    const __m128 r79 = e2_fma(i_v80, v_r83, i_p0);
    const __m128 r78 = e2_fma(j_v80, v_r83, j_p0);
    const __m128 r84 = _mm_and_ps(_mm_sub_ps(e2_xfq_v(r78), e2_xfq_v(r79)), mask_not_z);

    /* 5C00: 2D segment parameter s = clamp(dot3(-r87, r84-r87) / dot3(r84-r87, r84-r87), 0, 1) */
    const __m128 r65 = _mm_sub_ps(r84, r87);
    const __m128 r16 = _mm_and_ps(r65, mask_not_z);
    const __m128 r19 = _mm_and_ps(_mm_sub_ps(v_zero, r87), mask_not_z);
    const float den  = e2_dot3_exact(r16, r16);
    const float num  = e2_dot3_exact(r19, r16);
    uint32_t u_eps = 0x38D1B717u;
    float f_eps; memcpy(&f_eps, &u_eps, 4);
    float s = 0.0f;
    if (!(f_eps > den)) {
        const float t = e2_rcp_exact(den) * num;
        /* Branchless exact clamp matching: if (t > 1) t = 1; if (!(t > 0)) t = 0; */
        const __m128 ts = _mm_min_ss(_mm_max_ss(e2_ss(t), v_zero), e2_ss(1.0f));
        s = _mm_cvtss_f32(ts);
    }
    e2_wr_f32(ls, r1 + 48u, s);

    /* 5D0C: closest point in XY, distance sqrt(cx^2 + cy^2) written to ls[r1 + 32] */
    const __m128 cp   = e2_fma(r16, _mm_set1_ps(s), r87);
    const __m128 diff = _mm_sub_ps(v_zero, e2_xfq_v(cp));
    const __m128 dsq  = _mm_mul_ps(diff, diff);
    const float d2    = _mm_cvtss_f32(_mm_add_ss(dsq, _mm_shuffle_ps(dsq, dsq, 0x55)));
    const float dist  = e2_sqrt_5D0C(d2);
    e2_wr_f32(ls, r1 + 32u, dist);

    const float dist_x = e2_xfq1(dist);
    if (dist_x > r94_f) return;

    /* Penetration! Compute Z-up perpendicular separation vector (r65 x (0,0,1)) */
    const __m128 r63 = _mm_shuffle_ps(r65, r65, _MM_SHUFFLE(0, 0, 2, 1)); /* (y, z, x, x) */
    const __m128 r59 = e2_fnms(v_z_up, r63, _mm_mul_ps(r65, v_y_up));
    const __m128 r59x = e2_xfq_v(r59);
    const __m128 r42 = _mm_shuffle_ps(r59x, r59x, _MM_SHUFFLE(0, 0, 2, 1));
    const float p_d2 = e2_dot3_exact(r42, r42);
    const __m128 r25 = (p_d2 > r110_f) ? _mm_mul_ps(r42, _mm_set1_ps(e2_rsqrt_exact(p_d2))) : v_zero;
    const float dp   = e2_dot3_exact(r25, r87);
    const __m128 r24 = (dp > 0.0f) ? _mm_xor_ps(r25, v_sign) : r25;

    const float r23   = (r94_f - dist_x) * 0.5f;
    const __m128 r86  = _mm_mul_ps(_mm_set1_ps(r23), r24);
    const float inv_h = e2_rcp_exact_clamped(r83_f);
    const float r21   = inv_h * r90_x;
    const float r57   = 1.0f - r90_x;
    const float r19_s = inv_h * r57;

    const __m128 i_p90 = e2_xfq_v(spu_nk_ld_f4(ls, r81 + 0x90u));
    const __m128 j_p90 = e2_xfq_v(spu_nk_ld_f4(ls, r80 + 0x90u));
    const __m128 i_new = e2_fma(_mm_set1_ps(r21), r86, i_p90);
    const __m128 j_new = e2_fnms(_mm_set1_ps(r19_s), r86, j_p90);
    spu_nk_st_f4(ls, r81 + 0x90u, i_new);
    spu_nk_st_f4(ls, r80 + 0x90u, j_new);
    *out_r85 = j_new;
    *out_r86 = r86;
}

/* Inner pairwise broadphase + narrowphase + impulse loop for fixed body i (r81), j in [r82, r88). */
static inline __attribute__((always_inline)) int e2_broadphase_inner(
    uint8_t* __restrict ls, uint32_t r1, uint32_t r81, uint32_t r89,
    uint32_t* io_r80, int32_t* io_r82, int32_t r88,
    float r94_f, float r110_f, int consts_ok,
    float rcp1, float rcp2,
    int* out_collided, float* out_wa, float* out_ws,
    __m128* out_r85, __m128* out_r86) {
    uint32_t r80 = *io_r80;
    int32_t  r82 = *io_r82;

    const __m128 amin = e2_xfq_v(spu_nk_ld_f4(ls, r89 + 0x00u));
    const __m128 amax = e2_xfq_v(spu_nk_ld_f4(ls, r89 + 0x10u));

    /* Lazily load body-i metadata/pos/vel/h only on the first overlapping pair. */
    int i_meta = 0, i_loaded = 0;
    uint32_t i_id0 = 0, i_id8 = 0;
    uint8_t i_f12 = 0, i_f13 = 0;
    __m128 i_p0 = _mm_setzero_ps(), i_v80 = _mm_setzero_ps();
    float i_h = 0.0f;

    const int no_wrap = (r82 < r88 && r80 <= SPU_LS_SIZE &&
                         (uint64_t)(uint32_t)(r88 - r82) * 208ull <= (uint64_t)(SPU_LS_SIZE - r80));
    if (__builtin_expect(no_wrap, 1)) {
        const uint8_t* pb = ls + r80;
        uint32_t pf_off = r80 + 208u * 2u + 176u;
#if defined(__AVX2__)
        const __m256i bswap8 = e2_bswap8();
#endif
        for (; r82 < r88; r82++, r80 += 208u, pb += 208u, pf_off += 208u) {
            e2_prefetch_ls(ls, pf_off);
#if defined(__AVX2__)
            /* Adjacent bmin/bmax quadwords: one 32B BE load + clamp + lane extract. */
            const __m256 ab = e2_xfq8(_mm256_castsi256_ps(_mm256_shuffle_epi8(
                _mm256_loadu_si256((const __m256i*)(pb + 0xB0u)), bswap8)));
            const __m128 bmin = _mm256_castps256_ps128(ab);
            const __m128 bmax = _mm256_extractf128_ps(ab, 1);
#else
            const __m128 bmin = e2_xfq_v(e2_ld_f4_raw(pb, 0xB0u));
            const __m128 bmax = e2_xfq_v(e2_ld_f4_raw(pb, 0xC0u));
#endif
            const __m128 cmp  = _mm_and_ps(_mm_cmpgt_ps(bmax, amin), _mm_cmpgt_ps(amax, bmin));
            if (__builtin_expect((_mm_movemask_ps(cmp) & 7) == 7, 0)) {
                if (!i_meta) {
                    i_id0 = spu_nk_rd32_be(ls, r81 + 0x00u);
                    i_id8 = spu_nk_rd32_be(ls, r81 + 0x08u);
                    i_f12 = ls[(r81 + 12u) & SPU_LS_MASK];
                    i_f13 = ls[(r81 + 13u) & SPU_LS_MASK];
                    i_meta = 1;
                }
                const uint32_t j_id0 = spu_nk_rd32_be_raw(pb, 0x00u);
                const uint32_t j_id8 = spu_nk_rd32_be_raw(pb, 0x08u);
                if (i_id0 != j_id8 && i_id8 != j_id0) {
                    const uint8_t j_f12 = pb[12u];
                    const uint8_t j_f13 = pb[13u];
                    const int ba = (i_f12 != 0u && j_f13 != 0u);
                    const int bb = (j_f12 != 0u && i_f13 != 0u);
                    if (ba | bb) {
                        const float w_a = ba ? 1.0f : 0.0f;
                        const float w_s = (ba & bb) ? 2.0f : 1.0f;
                        if (__builtin_expect(!consts_ok, 0)) {
                            *io_r80 = r80; *io_r82 = r82;
                            *out_wa = w_a; *out_ws = w_s;
                            return 1;
                        }
                        if (!i_loaded) {
                            i_p0  = e2_xfq_v(spu_nk_ld_f4(ls, r81 + 0x30u));
                            i_v80 = e2_xfq_v(spu_nk_ld_f4(ls, r81 + 0x80u));
                            i_h   = e2_xfq1(e2_rd_f32(ls, r81 + 24u));
                            i_loaded = 1;
                        }
                        *out_collided = 1; *out_wa = w_a; *out_ws = w_s;
                        const float r90 = ba ? (bb ? rcp2 : rcp1) : 0.0f;
                        e2_narrowphase_5128(ls, r1, r81, r80, r90, i_p0, i_v80, i_h,
                                            r94_f, r110_f, out_r85, out_r86);
                    }
                }
            }
        }
        *io_r80 = r80; *io_r82 = r82;
        return 0;
    }

    for (;;) {
        e2_prefetch_ls(ls, r80 + 208u * 2u + 176u);
        const uint32_t p_aabb = (r80 + 176u) & SPU_LS_MASK;
        const __m128 bmin = e2_xfq_v(e2_ld_f4_raw(ls, p_aabb + 0x00u));
        const __m128 bmax = e2_xfq_v(e2_ld_f4_raw(ls, p_aabb + 0x10u));
        const __m128 cmp  = _mm_and_ps(_mm_cmpgt_ps(bmax, amin), _mm_cmpgt_ps(amax, bmin));
        if (__builtin_expect((_mm_movemask_ps(cmp) & 7) == 7, 0)) {
            if (!i_meta) {
                i_id0 = spu_nk_rd32_be(ls, r81 + 0x00u);
                i_id8 = spu_nk_rd32_be(ls, r81 + 0x08u);
                i_f12 = ls[(r81 + 12u) & SPU_LS_MASK];
                i_f13 = ls[(r81 + 13u) & SPU_LS_MASK];
                i_meta = 1;
            }
            const uint32_t j_id0 = spu_nk_rd32_be(ls, r80 + 0x00u);
            const uint32_t j_id8 = spu_nk_rd32_be(ls, r80 + 0x08u);
            if (i_id0 != j_id8 && i_id8 != j_id0) {
                const uint8_t j_f12 = ls[(r80 + 12u) & SPU_LS_MASK];
                const uint8_t j_f13 = ls[(r80 + 13u) & SPU_LS_MASK];
                const int ba = (i_f12 != 0u && j_f13 != 0u);
                const int bb = (j_f12 != 0u && i_f13 != 0u);
                if (ba | bb) {
                    const float w_a = ba ? 1.0f : 0.0f;
                    const float w_s = (ba & bb) ? 2.0f : 1.0f;
                    if (__builtin_expect(!consts_ok, 0)) {
                        *io_r80 = r80; *io_r82 = r82;
                        *out_wa = w_a; *out_ws = w_s;
                        return 1;
                    }
                    if (!i_loaded) {
                        i_p0  = e2_xfq_v(spu_nk_ld_f4(ls, r81 + 0x30u));
                        i_v80 = e2_xfq_v(spu_nk_ld_f4(ls, r81 + 0x80u));
                        i_h   = e2_xfq1(e2_rd_f32(ls, r81 + 24u));
                        i_loaded = 1;
                    }
                    *out_collided = 1; *out_wa = w_a; *out_ws = w_s;
                    const float r90 = ba ? (bb ? rcp2 : rcp1) : 0.0f;
                    e2_narrowphase_5128(ls, r1, r81, r80, r90, i_p0, i_v80, i_h,
                                        r94_f, r110_f, out_r85, out_r86);
                }
            }
        }
        r82++;
        r80 += 208u;
        if (r82 >= r88) {
            *io_r80 = r80; *io_r82 = r82;
            return 0;
        }
    }
}

/* Kernel 1: Entry hook at 00004ECC. */
static __attribute__((noinline)) int spu_nk_e2128_broadphase(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t r1  = ctx->gpr[1]._u32[0];
    const uint32_t r81 = ctx->gpr[81]._u32[0];
    const uint32_t r89 = ctx->gpr[89]._u32[0];
    uint32_t r80       = ctx->gpr[80]._u32[0];
    int32_t  r82       = (int32_t)ctx->gpr[82]._u32[0];
    const int32_t r88  = (int32_t)ctx->gpr[88]._u32[0];

    if (__builtin_expect(((r1 | r81 | r89 | r80) & 15u) != 0u, 0)) return -1;

    const float r94_f  = e2_xfq1(ctx->gpr[94]._f32[0]);
    const float r110_f = e2_xfq1(ctx->gpr[110]._f32[0]);
    const int consts_ok = e2_constants_ok(
        ctx->gpr[97], ctx->gpr[98], ctx->gpr[99],
        ctx->gpr[102], ctx->gpr[104], ctx->gpr[105]);

    float rcp1, rcp2;
    e2_rcp_weight_consts(&rcp1, &rcp2);
    int collided = 0;
    float last_wa = 0.0f, last_ws = 0.0f;
    __m128 last_r85 = _mm_setzero_ps(), last_r86 = _mm_setzero_ps();
    const int rc = e2_broadphase_inner(
        ls, r1, r81, r89, &r80, &r82, r88, r94_f, r110_f, consts_ok,
        rcp1, rcp2, &collided, &last_wa, &last_ws, &last_r85, &last_r86);

    ctx->gpr[80] = e2_pref_u32(r80);
    ctx->gpr[82] = e2_pref_u32((uint32_t)r82);
    if (rc == 1) {
        ctx->gpr[17] = spu__fst(_mm_set1_ps(last_wa));
        ctx->gpr[9]  = spu__fst(_mm_set1_ps(last_ws));
        ctx->gpr[85] = spu_il(0);
        ctx->gpr[86] = spu_ila(0x10203);
        return 1;
    }
    if (collided) {
        ctx->gpr[17] = spu__fst(_mm_set1_ps(last_wa));
        ctx->gpr[9]  = spu__fst(_mm_set1_ps(last_ws));
        ctx->gpr[85] = spu__fst(last_r85);
        ctx->gpr[86] = spu__fst(last_r86);
    }
    return 0;
}

/* Inline phase 50E8: for each body, acc = selb(p70 - v80, 0, fsmbi(0xF0)) * 0.1f */
static inline __attribute__((always_inline)) void e2_phase_50E8(
    uint8_t* __restrict ls, uint32_t r108, int32_t r88) {
    const __m128 mask_not_z = _mm_castsi128_ps(_mm_setr_epi32(-1, -1, 0, -1));
    uint32_t u_01 = 0x3DCCCCCCu;
    float f_01; memcpy(&f_01, &u_01, 4);
    const __m128 v_01 = _mm_set1_ps(f_01);
    if (__builtin_expect((uint64_t)(uint32_t)r88 * 208ull <= (uint64_t)(SPU_LS_SIZE - r108), 1)) {
        uint8_t* p = ls + r108;
        uint32_t pf_off = r108 + 208u * 2u + 0x70u;
#if defined(__AVX2__)
        const __m256i bswap8 = e2_bswap8();
        for (int32_t k = 0; k < r88; k++, p += 208u, pf_off += 208u) {
            e2_prefetch_ls(ls, pf_off);
            const __m256i raw = _mm256_loadu_si256((const __m256i*)(p + 0x70u));
            const __m256 x = e2_xfq8(_mm256_castsi256_ps(_mm256_shuffle_epi8(raw, bswap8)));
            const __m128 p70 = _mm256_castps256_ps128(x);
            const __m128 v80 = _mm256_extractf128_ps(x, 1);
            const __m128 d   = _mm_and_ps(_mm_sub_ps(p70, v80), mask_not_z);
            e2_st_f4_raw(p, 0x90u, _mm_mul_ps(d, v_01));
        }
#else
        for (int32_t k = 0; k < r88; k++, p += 208u, pf_off += 208u) {
            e2_prefetch_ls(ls, pf_off);
            const __m128 p70 = e2_xfq_v(e2_ld_f4_raw(p, 0x70u));
            const __m128 v80 = e2_xfq_v(e2_ld_f4_raw(p, 0x80u));
            const __m128 d   = _mm_and_ps(_mm_sub_ps(p70, v80), mask_not_z);
            e2_st_f4_raw(p, 0x90u, _mm_mul_ps(d, v_01));
        }
#endif
    } else {
        uint32_t b = r108;
        for (int32_t k = 0; k < r88; k++, b += 208u) {
            e2_prefetch_ls(ls, b + 208u * 2u + 0x70u);
            const __m128 p70 = e2_xfq_v(spu_nk_ld_f4(ls, b + 0x70u));
            const __m128 v80 = e2_xfq_v(spu_nk_ld_f4(ls, b + 0x80u));
            const __m128 d   = _mm_and_ps(_mm_sub_ps(p70, v80), mask_not_z);
            spu_nk_st_f4(ls, b + 0x90u, _mm_mul_ps(d, v_01));
        }
    }
}

/* Inline phase 5040: clamp velocity (5AE0), integrate pos, rebuild padded AABB (5848). */
static inline __attribute__((always_inline)) void e2_phase_5040(
    uint8_t* __restrict ls, uint32_t r108, int32_t r88, float r94_f) {
    const __m128 pad = _mm_setr_ps(r94_f, r94_f, 0.0f, r94_f);
    if (__builtin_expect((uint64_t)(uint32_t)r88 * 208ull <= (uint64_t)(SPU_LS_SIZE - r108), 1)) {
        uint8_t* p = ls + r108;
        uint32_t pf_off = r108 + 208u * 2u;
#if defined(__AVX2__)
        const __m256i bswap8 = e2_bswap8();
        for (int32_t k = 0; k < r88; k++, p += 208u, pf_off += 208u) {
            e2_prefetch_ls(ls, pf_off);
            const __m256i raw = _mm256_loadu_si256((const __m256i*)(p + 0x80u));
            const __m256 x = e2_xfq8(_mm256_castsi256_ps(_mm256_shuffle_epi8(raw, bswap8)));
            const __m128 v80  = _mm256_castps256_ps128(x);
            const __m128 v90  = _mm256_extractf128_ps(x, 1);
            /* One 32B BE load covers the header (max_spd/dt) and the z word. */
            const __m256 hz = _mm256_castsi256_ps(_mm256_shuffle_epi8(
                _mm256_loadu_si256((const __m256i*)(p + 0x10u)), bswap8));
            /* Clamp the header once: lane0 = max_spd, lane2 = dt (both shared). */
            const __m128 hdr_x = e2_xfq_v(_mm256_castps256_ps128(hz));
            const __m128 zval  = _mm256_extractf128_ps(hz, 1);
            __m128 clamped_x;
            const __m128 clamped = e2_5AE0_clamp(_mm_add_ps(v80, v90), hdr_x, &clamped_x);
            e2_st_f4_raw(p, 0x80u, clamped);

            const __m128 v_dt = _mm_shuffle_ps(hdr_x, hdr_x, 0xAA);
            const __m128 p0   = e2_xfq_v(e2_ld_f4_raw(p, 0x30u));
            const __m128 p1   = e2_fma(v_dt, clamped_x, p0);
            /* p0 and xfq-clamped r87x are finite: max/min match the strict blend. */
            const __m128 r87x = e2_xfq_v(_mm_insert_ps(p1, zval, 0x20));
            const __m128 bmax = e2_maxps(r87x, p0);
            const __m128 bmin = e2_minps(p0, r87x);
            const __m256 om = _mm256_castps128_ps256(_mm_sub_ps(bmin, pad));
            const __m256 omh = _mm256_insertf128_ps(om, _mm_add_ps(bmax, pad), 1);
            _mm256_storeu_si256((__m256i*)(p + 0xB0u),
                                _mm256_shuffle_epi8(_mm256_castps_si256(omh), bswap8));
        }
#else
        for (int32_t k = 0; k < r88; k++, p += 208u, pf_off += 208u) {
            e2_prefetch_ls(ls, pf_off);
            const __m128 v80  = e2_xfq_v(e2_ld_f4_raw(p, 0x80u));
            const __m128 v90  = e2_xfq_v(e2_ld_f4_raw(p, 0x90u));
            /* Clamp the header once: word0 = max_spd, word2 = dt (both shared). */
            const __m128 hdr_x = e2_xfq_v(e2_ld_f4_raw(p, 0x10u));
            __m128 clamped_x;
            const __m128 clamped = e2_5AE0_clamp(_mm_add_ps(v80, v90), hdr_x, &clamped_x);
            e2_st_f4_raw(p, 0x80u, clamped);

            const __m128 v_dt = _mm_shuffle_ps(hdr_x, hdr_x, 0xAA);
            const __m128 p0   = e2_xfq_v(e2_ld_f4_raw(p, 0x30u));
            const __m128 zval = e2_ss(e2_rd_f32_raw(p, 0x20u));
            const __m128 p1   = e2_fma(v_dt, clamped_x, p0);
            /* p0 and xfq-clamped r87x are finite: max/min match the strict blend. */
            const __m128 r87x = e2_xfq_v(_mm_insert_ps(p1, zval, 0x20));
            const __m128 bmax = e2_maxps(r87x, p0);
            const __m128 bmin = e2_minps(p0, r87x);
            e2_st_f4_raw(p, 0xB0u, _mm_sub_ps(bmin, pad));
            e2_st_f4_raw(p, 0xC0u, _mm_add_ps(bmax, pad));
        }
#endif
    } else {
        uint32_t b = r108;
        for (int32_t k = 0; k < r88; k++, b += 208u) {
            e2_prefetch_ls(ls, b + 208u * 2u);
            const __m128 v80 = e2_xfq_v(spu_nk_ld_f4(ls, b + 0x80u));
            const __m128 v90 = e2_xfq_v(spu_nk_ld_f4(ls, b + 0x90u));
            const __m128 sum = _mm_add_ps(v80, v90);
            const __m128 v_max = e2_xfq_v(e2_ss(e2_rd_f32(ls, b + 0x10u)));
            __m128 clamped_x;
            const __m128 clamped = e2_5AE0_clamp(sum, v_max, &clamped_x);
            spu_nk_st_f4(ls, b + 0x80u, clamped);

            const __m128 v_dt = _mm_set1_ps(e2_rd_f32(ls, b + 24u));
            const __m128 p0   = e2_xfq_v(spu_nk_ld_f4(ls, b + 0x30u));
            const __m128 zval = e2_ss(e2_rd_f32(ls, b + 0x20u));
            const __m128 p1   = e2_fma(e2_xfq_v(v_dt), clamped_x, p0);
            /* p0 and xfq-clamped r87x are finite: max/min match the strict blend. */
            const __m128 r87x = e2_xfq_v(_mm_insert_ps(p1, zval, 0x20));
            const __m128 bmax = e2_maxps(r87x, p0);
            const __m128 bmin = e2_minps(p0, r87x);
            spu_nk_st_f4(ls, b + 0xB0u, _mm_sub_ps(bmin, pad));
            spu_nk_st_f4(ls, b + 0xC0u, _mm_add_ps(bmax, pad));
        }
    }
}

/* Kernel 2: Whole 10-iteration solver at 00004E50 (when r101 <= 0 -> jumps to 0x55B0). */
static __attribute__((noinline)) int spu_nk_e2128_4E50(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t r1   = ctx->gpr[1]._u32[0];
    const uint32_t r108 = ctx->gpr[108]._u32[0];
    const int32_t  r88  = (int32_t)ctx->gpr[88]._u32[0];
    const int32_t  r101 = (int32_t)ctx->gpr[101]._u32[0];
    const uint32_t r111 = ctx->gpr[111]._u32[0];

    if (__builtin_expect(r101 > 0, 0)) return 0;
    if (__builtin_expect(((r1 | r108) & 15u) != 0u, 0)) return 0;
    if (__builtin_expect(r88 <= 0 || r111 == 0u, 0)) {
        ctx->gpr[107] = spu_il(10);
        return 1;
    }

    const u128 m_y = (spu_ls_read128)(ctx, 0x62A0);
    const u128 m_z = (spu_ls_read128)(ctx, 0x62B0);
    const u128 zup = (spu_ls_read128)(ctx, 0x62D0);
    const u128 ax  = spu_andbi((spu_ls_read128)(ctx, 0x6390), 31);
    if (__builtin_expect(!e2_constants_ok(m_z, m_y, ax, zup, zup, zup), 0)) return 0;

    uint32_t u_110 = 0x0DA2425Fu;
    float r110_f; memcpy(&r110_f, &u_110, 4);
    const float r94_f = e2_xfq1(ctx->gpr[94]._f32[0]);
    float rcp1, rcp2;
    e2_rcp_weight_consts(&rcp1, &rcp2);

    /* Fast path: aligned SoA AABB cache for up to 512 bodies (non-wrapping & disjoint from r1 scratch). */
    const uint32_t total_bytes = (uint32_t)r88 * 208u;
    if (__builtin_expect(r88 <= 512 &&
                         r108 <= SPU_LS_SIZE && (uint64_t)total_bytes <= (uint64_t)(SPU_LS_SIZE - r108) &&
                         r1 + 64u <= SPU_LS_SIZE &&
                         (r1 + 64u <= r108 || r1 >= r108 + total_bytes), 1)) {
        __attribute__((aligned(32))) float minx[512], miny[512], minz[512];
        __attribute__((aligned(32))) float maxx[512], maxy[512], maxz[512];
        const __m128 pad    = _mm_setr_ps(r94_f, r94_f, 0.0f, r94_f);

        /* Populate SoA AABBs once before iteration 0; pad tail to multiple of 8 with empty boxes. */
        {
            const uint8_t* pb = ls + r108;
            uint32_t pf_off = r108 + 208u * 2u + 0xB0u;
#if defined(__AVX2__)
            const __m256i bswap8 = e2_bswap8();
#endif
            for (int32_t k = 0; k < r88; k++, pb += 208u, pf_off += 208u) {
                e2_prefetch_ls(ls, pf_off);
#if defined(__AVX2__)
                /* Adjacent bmin/bmax quadwords: one 32B BE load + clamp. */
                const __m256 ab = e2_xfq8(_mm256_castsi256_ps(_mm256_shuffle_epi8(
                    _mm256_loadu_si256((const __m256i*)(pb + 0xB0u)), bswap8)));
                const __m128 amin = _mm256_castps256_ps128(ab);
                const __m128 amax = _mm256_extractf128_ps(ab, 1);
#else
                const __m128 amin = e2_xfq_v(e2_ld_f4_raw(pb, 0xB0u));
                const __m128 amax = e2_xfq_v(e2_ld_f4_raw(pb, 0xC0u));
#endif
                minx[k] = _mm_cvtss_f32(amin);
                miny[k] = _mm_cvtss_f32(_mm_shuffle_ps(amin, amin, 0x55));
                minz[k] = _mm_cvtss_f32(_mm_shuffle_ps(amin, amin, 0xAA));
                maxx[k] = _mm_cvtss_f32(amax);
                maxy[k] = _mm_cvtss_f32(_mm_shuffle_ps(amax, amax, 0x55));
                maxz[k] = _mm_cvtss_f32(_mm_shuffle_ps(amax, amax, 0xAA));
            }
        }
        const int32_t r88_pad = (r88 + 7) & ~7;
        for (int32_t k = r88; k < r88_pad; k++) {
            minx[k] = 3.402823466e+38f; miny[k] = 3.402823466e+38f; minz[k] = 3.402823466e+38f;
            maxx[k] = -3.402823466e+38f; maxy[k] = -3.402823466e+38f; maxz[k] = -3.402823466e+38f;
        }

        for (int iter = 0; iter < 10; iter++) {
            e2_phase_50E8(ls, r108, r88);

            for (int32_t i = 0; i < r88 - 1; i++) {
                const float aix0 = minx[i], aiy0 = miny[i], aiz0 = minz[i];
                const float aix1 = maxx[i], aiy1 = maxy[i], aiz1 = maxz[i];
                const uint32_t r81 = r108 + (uint32_t)i * 208u;

                int i_meta = 0, i_loaded = 0;
                uint32_t i_id0 = 0, i_id8 = 0;
                uint8_t i_f12 = 0, i_f13 = 0;
                __m128 i_p0 = _mm_setzero_ps(), i_v80 = _mm_setzero_ps();
                float i_h = 0.0f;

#if defined(__AVX2__)
                const __m256 v_aminx = _mm256_set1_ps(aix0);
                const __m256 v_aminy = _mm256_set1_ps(aiy0);
                const __m256 v_aminz = _mm256_set1_ps(aiz0);
                const __m256 v_amaxx = _mm256_set1_ps(aix1);
                const __m256 v_amaxy = _mm256_set1_ps(aiy1);
                const __m256 v_amaxz = _mm256_set1_ps(aiz1);
                int32_t j_base = (i + 1) & ~7;
                uint32_t lane_mask = (~0u) << ((uint32_t)(i + 1) & 7u);
                for (; j_base < r88; j_base += 8, lane_mask = 0xFFu) {
                    const __m256 mxv = _mm256_and_ps(
                        _mm256_cmp_ps(_mm256_load_ps(&maxx[j_base]), v_aminx, _CMP_GT_OQ),
                        _mm256_cmp_ps(v_amaxx, _mm256_load_ps(&minx[j_base]), _CMP_GT_OQ));
                    const __m256 myv = _mm256_and_ps(
                        _mm256_cmp_ps(_mm256_load_ps(&maxy[j_base]), v_aminy, _CMP_GT_OQ),
                        _mm256_cmp_ps(v_amaxy, _mm256_load_ps(&miny[j_base]), _CMP_GT_OQ));
                    const __m256 mzv = _mm256_and_ps(
                        _mm256_cmp_ps(_mm256_load_ps(&maxz[j_base]), v_aminz, _CMP_GT_OQ),
                        _mm256_cmp_ps(v_amaxz, _mm256_load_ps(&minz[j_base]), _CMP_GT_OQ));
                    uint32_t mask = (uint32_t)_mm256_movemask_ps(
                        _mm256_and_ps(_mm256_and_ps(mxv, myv), mzv)) & lane_mask;
                    while (__builtin_expect(mask != 0u, 0)) {
                        const int bit = __builtin_ctz(mask);
                        mask &= mask - 1u;
                        const int32_t j = j_base + bit;
                        const uint32_t r80 = r108 + (uint32_t)j * 208u;
                        if (!i_meta) {
                            i_id0 = spu_nk_rd32_be_raw(ls, r81 + 0x00u);
                            i_id8 = spu_nk_rd32_be_raw(ls, r81 + 0x08u);
                            i_f12 = ls[r81 + 12u];
                            i_f13 = ls[r81 + 13u];
                            i_meta = 1;
                        }
                        const uint32_t j_id0 = spu_nk_rd32_be_raw(ls, r80 + 0x00u);
                        const uint32_t j_id8 = spu_nk_rd32_be_raw(ls, r80 + 0x08u);
                        if (i_id0 != j_id8 && i_id8 != j_id0) {
                            const uint8_t j_f12 = ls[r80 + 12u];
                            const uint8_t j_f13 = ls[r80 + 13u];
                            const int ba = (i_f12 != 0u && j_f13 != 0u);
                            const int bb = (j_f12 != 0u && i_f13 != 0u);
                            if (ba | bb) {
                                if (!i_loaded) {
                                    i_p0  = e2_xfq_v(e2_ld_f4_raw(ls, r81 + 0x30u));
                                    i_v80 = e2_xfq_v(e2_ld_f4_raw(ls, r81 + 0x80u));
                                    i_h   = e2_xfq1(e2_rd_f32_raw(ls, r81 + 24u));
                                    i_loaded = 1;
                                }
                                __m128 l85, l86;
                                const float r90 = ba ? (bb ? rcp2 : rcp1) : 0.0f;
                                e2_narrowphase_5128(ls, r1, r81, r80, r90, i_p0, i_v80, i_h,
                                                    r94_f, r110_f, &l85, &l86);
                            }
                        }
                    }
                }
#else
                const __m128 v_aminx = _mm_set1_ps(aix0);
                const __m128 v_aminy = _mm_set1_ps(aiy0);
                const __m128 v_aminz = _mm_set1_ps(aiz0);
                const __m128 v_amaxx = _mm_set1_ps(aix1);
                const __m128 v_amaxy = _mm_set1_ps(aiy1);
                const __m128 v_amaxz = _mm_set1_ps(aiz1);
                int32_t j_base = (i + 1) & ~3;
                uint32_t lane_mask = (~0u) << ((uint32_t)(i + 1) & 3u);
                for (; j_base < r88; j_base += 4, lane_mask = 0xFu) {
                    const __m128 mxv = _mm_and_ps(
                        _mm_cmpgt_ps(_mm_load_ps(&maxx[j_base]), v_aminx),
                        _mm_cmpgt_ps(v_amaxx, _mm_load_ps(&minx[j_base])));
                    const __m128 myv = _mm_and_ps(
                        _mm_cmpgt_ps(_mm_load_ps(&maxy[j_base]), v_aminy),
                        _mm_cmpgt_ps(v_amaxy, _mm_load_ps(&miny[j_base])));
                    const __m128 mzv = _mm_and_ps(
                        _mm_cmpgt_ps(_mm_load_ps(&maxz[j_base]), v_aminz),
                        _mm_cmpgt_ps(v_amaxz, _mm_load_ps(&minz[j_base])));
                    uint32_t mask = (uint32_t)_mm_movemask_ps(_mm_and_ps(_mm_and_ps(mxv, myv), mzv)) & lane_mask;
                    while (__builtin_expect(mask != 0u, 0)) {
                        const int bit = __builtin_ctz(mask);
                        mask &= mask - 1u;
                        const int32_t j = j_base + bit;
                        const uint32_t r80 = r108 + (uint32_t)j * 208u;
                        if (!i_meta) {
                            i_id0 = spu_nk_rd32_be_raw(ls, r81 + 0x00u);
                            i_id8 = spu_nk_rd32_be_raw(ls, r81 + 0x08u);
                            i_f12 = ls[r81 + 12u];
                            i_f13 = ls[r81 + 13u];
                            i_meta = 1;
                        }
                        const uint32_t j_id0 = spu_nk_rd32_be_raw(ls, r80 + 0x00u);
                        const uint32_t j_id8 = spu_nk_rd32_be_raw(ls, r80 + 0x08u);
                        if (i_id0 != j_id8 && i_id8 != j_id0) {
                            const uint8_t j_f12 = ls[r80 + 12u];
                            const uint8_t j_f13 = ls[r80 + 13u];
                            const int ba = (i_f12 != 0u && j_f13 != 0u);
                            const int bb = (j_f12 != 0u && i_f13 != 0u);
                            if (ba | bb) {
                                if (!i_loaded) {
                                    i_p0  = e2_xfq_v(e2_ld_f4_raw(ls, r81 + 0x30u));
                                    i_v80 = e2_xfq_v(e2_ld_f4_raw(ls, r81 + 0x80u));
                                    i_h   = e2_xfq1(e2_rd_f32_raw(ls, r81 + 24u));
                                    i_loaded = 1;
                                }
                                __m128 l85, l86;
                                const float r90 = ba ? (bb ? rcp2 : rcp1) : 0.0f;
                                e2_narrowphase_5128(ls, r1, r81, r80, r90, i_p0, i_v80, i_h,
                                                    r94_f, r110_f, &l85, &l86);
                            }
                        }
                    }
                }
#endif
            }

            /* Phase 5040 fused with SoA AABB cache update. */
            uint8_t* p5040 = ls + r108;
            uint32_t pf_off = r108 + 208u * 2u;
#if defined(__AVX2__)
            const __m256i bswap8 = e2_bswap8();
#endif
            for (int32_t k = 0; k < r88; k++, p5040 += 208u, pf_off += 208u) {
                e2_prefetch_ls(ls, pf_off);
#if defined(__AVX2__)
                const __m256i raw = _mm256_loadu_si256((const __m256i*)(p5040 + 0x80u));
                const __m256 x = e2_xfq8(_mm256_castsi256_ps(_mm256_shuffle_epi8(raw, bswap8)));
                const __m128 v80  = _mm256_castps256_ps128(x);
                const __m128 v90  = _mm256_extractf128_ps(x, 1);
                const __m256 hz = _mm256_castsi256_ps(_mm256_shuffle_epi8(
                    _mm256_loadu_si256((const __m256i*)(p5040 + 0x10u)), bswap8));
                const __m128 hdr_x = e2_xfq_v(_mm256_castps256_ps128(hz));
                const __m128 zval  = _mm256_extractf128_ps(hz, 1);
#else
                const __m128 v80  = e2_xfq_v(e2_ld_f4_raw(p5040, 0x80u));
                const __m128 v90  = e2_xfq_v(e2_ld_f4_raw(p5040, 0x90u));
                const __m128 hdr_x = e2_xfq_v(e2_ld_f4_raw(p5040, 0x10u));
                const __m128 zval = e2_ss(e2_rd_f32_raw(p5040, 0x20u));
#endif
                __m128 clamped_x;
                const __m128 clamped = e2_5AE0_clamp(_mm_add_ps(v80, v90), hdr_x, &clamped_x);
                e2_st_f4_raw(p5040, 0x80u, clamped);

                const __m128 v_dt = _mm_shuffle_ps(hdr_x, hdr_x, 0xAA);
                const __m128 p0   = e2_xfq_v(e2_ld_f4_raw(p5040, 0x30u));
                const __m128 p1   = e2_fma(v_dt, clamped_x, p0);
                /* p0 and xfq-clamped r87x are finite: max/min match the strict blend. */
                const __m128 r87x = e2_xfq_v(_mm_insert_ps(p1, zval, 0x20));
                const __m128 bmax = e2_maxps(r87x, p0);
                const __m128 bmin = e2_minps(p0, r87x);
                const __m128 out_min = _mm_sub_ps(bmin, pad);
                const __m128 out_max = _mm_add_ps(bmax, pad);
#if defined(__AVX2__)
                const __m256 om = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(out_min), out_max, 1);
                _mm256_storeu_si256((__m256i*)(p5040 + 0xB0u),
                                    _mm256_shuffle_epi8(_mm256_castps_si256(om), bswap8));
#else
                e2_st_f4_raw(p5040, 0xB0u, out_min);
                e2_st_f4_raw(p5040, 0xC0u, out_max);
#endif

                /* Cache writes on the final iteration are dead (arrays leave
                 * scope); always updating removes the per-body iter<9 branch. */
                const __m128 cmn = e2_xfq_v(out_min);
                const __m128 cmx = e2_xfq_v(out_max);
                minx[k] = _mm_cvtss_f32(cmn);
                miny[k] = _mm_cvtss_f32(_mm_shuffle_ps(cmn, cmn, 0x55));
                minz[k] = _mm_cvtss_f32(_mm_shuffle_ps(cmn, cmn, 0xAA));
                maxx[k] = _mm_cvtss_f32(cmx);
                maxy[k] = _mm_cvtss_f32(_mm_shuffle_ps(cmx, cmx, 0x55));
                maxz[k] = _mm_cvtss_f32(_mm_shuffle_ps(cmx, cmx, 0xAA));
            }
        }
        ctx->gpr[107] = spu_il(10);
        return 1;
    }

    for (int iter = 0; iter < 10; iter++) {
        e2_phase_50E8(ls, r108, r88);
        for (int32_t i = 0; i < r88 - 1; i++) {
            const uint32_t r81 = r108 + (uint32_t)i * 208u;
            const uint32_t r89 = r81 + 176u;
            uint32_t r80 = r81 + 208u;
            int32_t  r82 = i + 1;
            int collided = 0;
            float wa = 0.0f, ws = 0.0f;
            __m128 l85, l86;
            e2_broadphase_inner(ls, r1, r81, r89, &r80, &r82, r88, r94_f, r110_f, 1,
                                rcp1, rcp2, &collided, &wa, &ws, &l85, &l86);
        }
        e2_phase_5040(ls, r108, r88, r94_f);
    }
    ctx->gpr[107] = spu_il(10);
    return 1;
}

/* Helpers for the r101 > 0 path (hooks at 000050E8, 00005040, 000052A8). */
static __attribute__((noinline)) int spu_nk_e2128_50E8(spu_context* ctx) {
    const uint32_t r108 = ctx->gpr[108]._u32[0];
    const int32_t  r88  = (int32_t)ctx->gpr[88]._u32[0];
    const int32_t  r6   = (int32_t)ctx->gpr[6]._u32[0];
    if (__builtin_expect(r6 != 0 || (r108 & 15u) != 0u || r88 <= 0, 0)) return 0;
    e2_phase_50E8(ctx->ls, r108, r88);
    return 1;
}

static __attribute__((noinline)) int spu_nk_e2128_5040(spu_context* ctx) {
    const uint32_t r108 = ctx->gpr[108]._u32[0];
    const int32_t  r88  = (int32_t)ctx->gpr[88]._u32[0];
    const int32_t  r82  = (int32_t)ctx->gpr[82]._u32[0];
    if (__builtin_expect(r82 != 0 || (r108 & 15u) != 0u || r88 <= 0, 0)) return 0;
    const float r94_f = e2_xfq1(ctx->gpr[94]._f32[0]);
    e2_phase_5040(ctx->ls, r108, r88, r94_f);
    ctx->gpr[80]  = e2_pref_u32(r108 + (uint32_t)r88 * 208u);
    ctx->gpr[82]  = e2_pref_u32((uint32_t)r88);
    ctx->gpr[107] = e2_pref_u32(ctx->gpr[107]._u32[0] + 1u);
    return 1;
}

/* Obstacle AABB scan (000052A8 / 000052DC): returns 0 -> 0x5018, 1 -> 0x5308, -1 -> fallback. */
static __attribute__((noinline)) int spu_nk_e2128_52A8(spu_context* ctx) {
    const uint8_t* __restrict ls = ctx->ls;
    const uint32_t r81  = ctx->gpr[81]._u32[0];
    const uint32_t r109 = ctx->gpr[109]._u32[0];
    const int32_t  r101 = (int32_t)ctx->gpr[101]._u32[0];
    const uint32_t r89  = r81 + 176u;
    if (__builtin_expect(((r81 | r109) & 15u) != 0u || r101 <= 0, 0)) return -1;

    const __m128 amin = e2_xfq_v(spu_nk_ld_f4(ls, r89 + 0x00u));
    const __m128 amax = e2_xfq_v(spu_nk_ld_f4(ls, r89 + 0x10u));
    uint32_t r83 = r109;
    if (__builtin_expect(r109 <= SPU_LS_SIZE && (uint64_t)(uint32_t)r101 * 48ull <= (uint64_t)(SPU_LS_SIZE - r109), 1)) {
        const uint8_t* po = ls + r109;
        uint32_t pf_off = r109 + 48u * 3u;
#if defined(__AVX2__)
        const __m256i bswap8 = e2_bswap8();
#endif
        for (int32_t r87 = 0; r87 < r101; r87++, r83 += 48u, po += 48u, pf_off += 48u) {
            e2_prefetch_ls(ls, pf_off);
#if defined(__AVX2__)
            const __m256 ab = e2_xfq8(_mm256_castsi256_ps(_mm256_shuffle_epi8(
                _mm256_loadu_si256((const __m256i*)(po + 0x00u)), bswap8)));
            const __m128 bmin = _mm256_castps256_ps128(ab);
            const __m128 bmax = _mm256_extractf128_ps(ab, 1);
#else
            const __m128 bmin = e2_xfq_v(e2_ld_f4_raw(po, 0x00u));
            const __m128 bmax = e2_xfq_v(e2_ld_f4_raw(po, 0x10u));
#endif
            const __m128 cmp  = _mm_and_ps(_mm_cmpgt_ps(bmax, amin), _mm_cmpgt_ps(amax, bmin));
            if (__builtin_expect((_mm_movemask_ps(cmp) & 7) == 7, 0)) {
                ctx->gpr[83] = e2_pref_u32(r83);
                ctx->gpr[87] = e2_pref_u32((uint32_t)r87);
                ctx->gpr[89] = e2_pref_u32(r89);
                ctx->gpr[96] = spu_ilhu(0x3F00);
                return 1;
            }
        }
    } else {
        for (int32_t r87 = 0; r87 < r101; r87++, r83 += 48u) {
            e2_prefetch_ls(ls, r83 + 48u * 3u);
            const __m128 bmin = e2_xfq_v(spu_nk_ld_f4(ls, r83 + 0x00u));
            const __m128 bmax = e2_xfq_v(spu_nk_ld_f4(ls, r83 + 0x10u));
            const __m128 cmp  = _mm_and_ps(_mm_cmpgt_ps(bmax, amin), _mm_cmpgt_ps(amax, bmin));
            if (__builtin_expect((_mm_movemask_ps(cmp) & 7) == 7, 0)) {
                ctx->gpr[83] = e2_pref_u32(r83);
                ctx->gpr[87] = e2_pref_u32((uint32_t)r87);
                ctx->gpr[89] = e2_pref_u32(r89);
                ctx->gpr[96] = spu_ilhu(0x3F00);
                return 1;
            }
        }
    }
    ctx->gpr[83] = e2_pref_u32(r83);
    ctx->gpr[87] = e2_pref_u32((uint32_t)r101);
    ctx->gpr[89] = e2_pref_u32(r89);
    ctx->gpr[96] = spu_ilhu(0x3F00);
    return 0;
}

#endif /* __SSE4_1__ && SPU__FSIMD */
#endif /* SPU_E2128_VM_H */
