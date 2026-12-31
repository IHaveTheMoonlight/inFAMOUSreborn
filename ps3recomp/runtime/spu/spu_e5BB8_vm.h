/* spu_e5BB8_vm.h -- Wave 16b / Opt-09: 100% cross-vendor portable (SSE4.1/FMA) bit-exact
 * native particle simulation & frustum-cull loop for jobmod_d46637430ef9_e5BB8.
 *
 * Replaces the hot particle loop (69F0 -> 6B10 -> 7480 -> 7548 -> 6C78 -> 6C90 -> 6CC8 -> 69DC)
 * which executes on single-threaded w0 (Wws_Job/CTaskMgr). Hoists loop-invariant emitter/frustum/
 * matrix/curve loads, sinks visible-only (~5%) rotation state out of the hot loop to eliminate
 * XMM register spills, coalesces q0/q1/vel/spin writes into one 16B store per quadword, and
 * uses exact fmaf() fallbacks when __FMA__ is absent so SSE4.1-only builds stay bit-identical.
 */
#ifndef SPU_E5BB8_VM_H
#define SPU_E5BB8_VM_H

#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <smmintrin.h>
#if defined(__FMA__)
#include <immintrin.h>
#endif

/* Low-lane scalar vector: clang skips the zeroing blend that _mm_set_ss emits
 * for every scalar op (only the low lane is consumed). GCC keeps _mm_set_ss. */
static inline __attribute__((always_inline)) __m128 e5_ss(float f) {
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

/* Packed constant vectors share one aligned base instead of rematerializing
 * movd/pshufd masks per fp16 pack/unpack in GCC's loop body. */
typedef struct __attribute__((aligned(16))) {
    uint32_t xfq_hi[4];
    uint32_t xfq_lo[4];
    uint32_t sign[4];
    uint32_t zero[4];
    uint32_t f16_abs[4];
    uint32_t f16_thr[4];
    uint32_t f16_bias[4];
    uint32_t v_sign[4];
    uint32_t v_exp[4];
    uint32_t v_mant[4];
    uint32_t v_bias[4];
    uint32_t v_min[4];
    uint32_t v_max[4];
    uint8_t  bswap4[16];
    uint8_t  vel_pk[16];
    uint8_t  f16_lo[16];
    uint8_t  f16_hi[16];
} e5_consts_t;
static const e5_consts_t e5_k = {
    { 0xFF7FFFFFu, 0xFF7FFFFFu, 0xFF7FFFFFu, 0xFF7FFFFFu },
    { 0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu },
    { 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u },
    { 0u, 0u, 0u, 0u },
    { 0x00007FFFu, 0x00007FFFu, 0x00007FFFu, 0x00007FFFu },
    { 0x000003FFu, 0x000003FFu, 0x000003FFu, 0x000003FFu },
    { 0x38000000u, 0x38000000u, 0x38000000u, 0x38000000u },
    { 0x00008000u, 0x00008000u, 0x00008000u, 0x00008000u },
    { 0x0003FC00u, 0x0003FC00u, 0x0003FC00u, 0x0003FC00u },
    { 0x000003FFu, 0x000003FFu, 0x000003FFu, 0x000003FFu },
    { 0xFFFE4000u, 0xFFFE4000u, 0xFFFE4000u, 0xFFFE4000u },
    { 0x00000400u, 0x00000400u, 0x00000400u, 0x00000400u },
    { 0x00007C00u, 0x00007C00u, 0x00007C00u, 0x00007C00u },
    { 3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12 },
    { 0xFF,0xFF, 1,0, 5,4, 9,8, 0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF },
    { 1,0,0xFF,0xFF, 3,2,0xFF,0xFF, 5,4,0xFF,0xFF, 7,6,0xFF,0xFF },
    { 9,8,0xFF,0xFF, 11,10,0xFF,0xFF, 13,12,0xFF,0xFF, 15,14,0xFF,0xFF },
};

static inline __attribute__((always_inline)) const e5_consts_t* e5_kp(void) {
    const e5_consts_t* p = &e5_k;
    __asm__("" : "+r"(p));
    return p;
}

static inline __attribute__((always_inline)) __m128 e5_xfq_v(__m128 v) {
#if defined(SPU_XFLOAT_RUNTIME)
    return spu__xfq(v);
#else
    const e5_consts_t* k = e5_kp();
    __m128i x = _mm_castps_si128(v);
    x = _mm_min_epu32(x, _mm_load_si128((const __m128i*)k->xfq_hi));
    x = _mm_min_epi32(x, _mm_load_si128((const __m128i*)k->xfq_lo));
    return _mm_castsi128_ps(x);
#endif
}

static inline __attribute__((always_inline)) float e5_rd_f32(const uint8_t* ls, uint32_t addr) {
    uint32_t v = spu_nk_rd32_be(ls, addr);
    float f; memcpy(&f, &v, 4);
    return f;
}

static inline __attribute__((always_inline)) int32_t e5_rd_i32(const uint8_t* ls, uint32_t addr) {
    return (int32_t)spu_nk_rd32_be(ls, addr);
}

static inline __attribute__((always_inline)) u128 e5_pref_u32(uint32_t v) {
    return spu__vo(_mm_cvtsi32_si128((int)v));
}

static inline __attribute__((always_inline)) void e5_wr_f32(uint8_t* ls, uint32_t addr, float f) {
    uint32_t v; memcpy(&v, &f, 4);
    v = __builtin_bswap32(v);
    memcpy(ls + (addr & (SPU_LS_MASK & ~3u)), &v, 4);
}

static inline __attribute__((always_inline)) float e5_fma1(float a, float b, float c) {
#if defined(__FMA__)
    return __builtin_fmaf(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

static inline __attribute__((always_inline)) float e5_fnms1(float a, float b, float c) {
#if defined(__FMA__)
    return __builtin_fmaf(-a, b, c);
#else
    return fmaf(-a, b, c);
#endif
}

static inline __attribute__((always_inline)) __m128 e5_fma4(__m128 a, __m128 b, __m128 c) {
#if defined(__FMA__)
    return _mm_fmadd_ps(a, b, c);
#else
    float fa[4], fb[4], fc[4], fr[4];
    _mm_storeu_ps(fa, a); _mm_storeu_ps(fb, b); _mm_storeu_ps(fc, c);
    for (int i = 0; i < 4; i++) fr[i] = fmaf(fa[i], fb[i], fc[i]);
    return _mm_loadu_ps(fr);
#endif
}

/* Vectorized 4x fp16 (numeric u16 in low half of each lane) -> 4x f32 (SSE4.1,
 * 100% bit-exact with spu_nk_fp16_to_f32_u32 / e5BB8::9888). */
static inline __attribute__((always_inline)) __m128 e5_fp16x4_h_to_f32(
    __m128i h, const e5_consts_t* k) {
    const __m128i sign = _mm_and_si128(_mm_slli_epi32(h, 16),
                                       _mm_load_si128((const __m128i*)k->sign));
    /* Clearing the fp16 sign bit before the <<13 shift leaves only exponent
     * and mantissa bits, and the non-zero-exponent bias test is just
     * (h & 0x7FFF) > 0x3FF. Denormals/zero keep the zero exponent. */
    const __m128i habs = _mm_and_si128(h, _mm_load_si128((const __m128i*)k->f16_abs));
    const __m128i base = _mm_slli_epi32(habs, 13);
    const __m128i nz   = _mm_cmpgt_epi32(habs, _mm_load_si128((const __m128i*)k->f16_thr));
    const __m128i bias = _mm_and_si128(nz, _mm_load_si128((const __m128i*)k->f16_bias));
    return _mm_castsi128_ps(_mm_or_si128(sign, _mm_add_epi32(base, bias)));
}

static inline __attribute__((always_inline)) __m128 e5_fp16x4_be_to_f32(
    __m128i q_raw, const e5_consts_t* k) {
    const __m128i h = _mm_shuffle_epi8(q_raw,
        _mm_load_si128((const __m128i*)k->f16_lo));
    return e5_fp16x4_h_to_f32(h, k);
}

static inline __attribute__((always_inline)) __m128 e5_fp16x4_be_hi_to_f32(
    __m128i q_raw, const e5_consts_t* k) {
    const __m128i h = _mm_shuffle_epi8(q_raw,
        _mm_load_si128((const __m128i*)k->f16_hi));
    return e5_fp16x4_h_to_f32(h, k);
}

static inline __attribute__((always_inline)) float e5_fp16_f32(uint16_t h) {
    uint32_t u = spu_nk_fp16_to_f32_u32(h);
    float f; memcpy(&f, &u, 4);
    return f;
}

static inline __attribute__((always_inline)) uint16_t e5_f32_fp16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    return spu_nk_f32_to_fp16_u16(u);
}

/* Exact SPU 92E8 (scalar f32 -> fp16 u16), branchless for all inputs. */
static inline __attribute__((always_inline)) uint16_t e5_92E8_u16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp8 = (u >> 23) & 0xFFu;
    const uint32_t mant = (u >> 13) & 0x03FFu;
    int32_t e = (int32_t)exp8 - 112;
    e = (e <= 0) ? 1 : e;
    e = (e > 31) ? 31 : e;
    const uint32_t nz_mask = 0u - (uint32_t)(exp8 != 0u);
    return (uint16_t)(sign | (((uint32_t)e << 10) & nz_mask) | mant);
}

/* Outlined cold fi path (est exponent outside the [33,244] fast range). */
static __attribute__((noinline)) float e5_rcp_fi_slow(uint32_t bits, uint32_t est_u) {
    return spu_nk_fi_exact(bits, est_u);
}

/* Exact 1-lane SPU frest + fi + 1 NR step for 1.0f / a. */
static inline __attribute__((always_inline)) float e5_rcp_exact(
    float a, const e5_consts_t* k) {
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
    const uint32_t est_exp = (est_u >> 23) & 0xFFu;
    float y0;
    if (__builtin_expect(est_exp >= 33u && est_exp <= 244u, 1)) {
        const uint32_t base_bits = est_u & 0xFFFFFC00u;
        float base; memcpy(&base, &base_bits, 4);
        const uint32_t sb = (est_exp - 32u) << 23;
        float scale; memcpy(&scale, &sb, 4);
        /* est_exp is in [33,244] here, so base is finite and nonzero: its sign
         * bit is the step sign (avoids compare+blend under directed MXCSR). */
        const __m128 base_v = e5_ss(base);
        const __m128 signmask = _mm_castsi128_ps(_mm_load_si128((const __m128i*)k->sign));
        __m128 step_v = _mm_mul_ss(
            _mm_cvtsi32_ss(_mm_setzero_ps(), (int)(est_u & 0x3FFu)),
            e5_ss(scale));
        step_v = _mm_xor_ps(step_v, _mm_and_ps(base_v, signmask));
        const float fy = (float)(bits & 0x7FFFFu);
        __m128 prod = _mm_mul_ss(step_v, e5_ss(fy));
#if defined(__GNUC__)
        __asm__("" : "+x"(prod));
#endif
        y0 = _mm_cvtss_f32(_mm_sub_ss(base_v, prod));
    } else {
        y0 = e5_rcp_fi_slow(bits, est_u);
    }
    float err = e5_fnms1(y0, a, 1.0f);
    return e5_fma1(err, y0, y0);
}

static inline __attribute__((always_inline)) u128 e5_splat_f32(float f) {
    return spu__fst(_mm_set1_ps(f));
}

/* Cold exact helper matching e5BB8::9538 + 961C (wrap angle to [-pi, +pi]). */
static __attribute__((noinline)) float e5_wrap_angle_cold(float a) {
    u128 pi = spu_iohl(spu_ilhu(0x4049), 0x0FDA);
    u128 two_pi = spu_iohl(spu_ilhu(0x40C9), 0x0FDA);
    u128 x = spu_fa(e5_splat_f32(a), pi);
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

/* Outlined visible-particle exit (~5% of particles) to eliminate hot-loop XMM spills.
 * Intentionally omit __attribute__((cold)) to avoid GCC 15 cold-propagation into caller loop. */
static __attribute__((noinline)) int e5_visible_exit(
    spu_context* ctx, uint8_t* __restrict ls, uint32_t r1, uint32_t r85,
    uint32_t r84, uint32_t r89, uint32_t r112, uint32_t r86,
    int do_7548, float ang0, float size_f, float t, float age_sec,
    __m128 v_newpos, __m128 v_vel, uint32_t sub_idx) {
    __m128 v_r109 = _mm_setzero_ps();
    if (do_7548) {
        const e5_consts_t* k = e5_kp();
        const __m128 mask_xyz   = _mm_castsi128_ps(_mm_setr_epi32(-1, -1, -1, 0));
        const __m128 v_r126     = e5_xfq_v(spu__fld(ctx->gpr[126]));
        const __m128 v_dot_ref  = e5_xfq_v(spu_nk_ld_f4(ls, r1 + 0x140u));
        const __m128 v_rot_axis = _mm_and_ps(e5_xfq_v(spu_nk_ld_f4(ls, r1 + 0x130u)), mask_xyz);
        const uint32_t flip_spin_flag = spu_nk_rd32_be(ls, r85 + 0x1D8u);

        float ang = ang0;
        if (flip_spin_flag == 0u) {
            const __m128 dprod = _mm_mul_ps(v_dot_ref, v_vel);
            const float dp = _mm_cvtss_f32(_mm_add_ss(_mm_add_ss(dprod, _mm_shuffle_ps(dprod, dprod, 0x55)),
                                                      _mm_shuffle_ps(dprod, dprod, 0xAA)));
            if (dp > 0.0f) ang = -ang0;
        }
        const float k_2_pi    = 0.6366197466850281f;
        const float k_pi_2_hi = 1.5707961320877075f;
        const float k_pi_2_lo = 7.549789948768648e-8f;
        float c_c3, c_c2, c_c1, c_s3, c_s2, c_s1;
        uint32_t u_c3 = 0xBAB24992u, u_c2 = 0x3D2AA035u, u_c1 = 0xBEFFFFDFu;
        uint32_t u_s3 = 0xB94C8C6Du, u_s2 = 0x3C088342u, u_s1 = 0xBE2AAAA1u;
        memcpy(&c_c3, &u_c3, 4); memcpy(&c_c2, &u_c2, 4); memcpy(&c_c1, &u_c1, 4);
        memcpy(&c_s3, &u_s3, 4); memcpy(&c_s2, &u_s2, 4); memcpy(&c_s1, &u_s1, 4);

        const float scaled = ang * k_2_pi;
        uint32_t sb; memcpy(&sb, &scaled, 4);
        const float biased = scaled + ((sb & 0x80000000u) ? -0.5f : 0.5f);
        const int32_t q = (int32_t)biased;
        const float fq = (float)q;
        const float x  = e5_fma1(-fq, k_pi_2_lo, e5_fma1(-fq, k_pi_2_hi, ang));
        const float x2 = x * x;
        const float x3 = x2 * x;
        const float pc = e5_fma1(e5_fma1(e5_fma1(x2, c_c3, c_c2), x2, c_c1), x2, 1.0f);
        const float ps = e5_fma1(e5_fma1(e5_fma1(x2, c_s3, c_s2), x2, c_s1), x3, x);
        const uint32_t q0 = (uint32_t)q & 3u;
        const uint32_t q1 = (q0 + 1u) & 3u;
        float s = ((q0 & 1u) == 0u) ? ps : pc;
        if (q0 & 2u) s = -s;
        float c = ((q1 & 1u) == 0u) ? ps : pc;
        if (q1 & 2u) c = -c;

        const __m128 vs    = _mm_set1_ps(s);
        const __m128 vc    = e5_ss(c);
        const __m128 omc   = _mm_set1_ps(1.0f - c);
        const __m128 ax_s  = _mm_mul_ps(v_rot_axis, vs);
        const __m128 nax_s = _mm_xor_ps(ax_s, _mm_castsi128_ps(_mm_load_si128((const __m128i*)k->sign)));
        const __m128 b0 = _mm_insert_ps(_mm_shuffle_ps(ax_s,  nax_s, _MM_SHUFFLE(3, 1, 2, 0)), vc, 0x08);
        const __m128 b1 = _mm_insert_ps(_mm_shuffle_ps(nax_s, ax_s,  _MM_SHUFFLE(3, 0, 0, 2)), vc, 0x18);
        const __m128 b2 = _mm_insert_ps(_mm_insert_ps(_mm_shuffle_ps(nax_s, nax_s, 0x00), ax_s, 0x48), vc, 0x20);

        const __m128 ax_x = _mm_shuffle_ps(v_rot_axis, v_rot_axis, 0x00);
        const __m128 ax_y = _mm_shuffle_ps(v_rot_axis, v_rot_axis, 0x55);
        const __m128 ax_z = _mm_shuffle_ps(v_rot_axis, v_rot_axis, 0xAA);
        const __m128 rot0 = e5_fma4(_mm_mul_ps(v_rot_axis, ax_x), omc, b0);
        const __m128 rot1 = e5_fma4(_mm_mul_ps(v_rot_axis, ax_y), omc, b1);
        const __m128 rot2 = e5_fma4(_mm_mul_ps(v_rot_axis, ax_z), omc, b2);

        const __m128 v_r83 = _mm_and_ps(_mm_mul_ps(_mm_set1_ps(size_f), v_r126), mask_xyz);
        const __m128 vx83 = _mm_shuffle_ps(v_r83, v_r83, 0x00);
        const __m128 vy83 = _mm_shuffle_ps(v_r83, v_r83, 0x55);
        const __m128 vz83 = _mm_shuffle_ps(v_r83, v_r83, 0xAA);
        v_r109 = e5_fma4(rot2, vz83, e5_fma4(rot1, vy83, _mm_mul_ps(rot0, vx83)));
    }
    const uint32_t r7_val = (r85 + (sub_idx << 5)) & SPU_LS_MASK;
    const uint32_t r8_val = sub_idx << 2;
    const float thresh = e5_rd_f32(ls, r7_val + 0x1E0u);

    const u128 r87 = spu__fst(v_newpos);
    const u128 r98 = e5_splat_f32(t);
    ctx->gpr[84]  = e5_pref_u32(r84);
    ctx->gpr[89]  = e5_pref_u32(r89);
    ctx->gpr[112] = e5_pref_u32(r112);
    ctx->gpr[86]  = e5_pref_u32(r86);
    ctx->gpr[87]  = r87;
    ctx->gpr[95]  = r87;
    ctx->gpr[98]  = r98;
    ctx->gpr[102] = r98;
    ctx->gpr[109] = spu__fst(v_r109);
    ctx->gpr[110] = e5_splat_f32(size_f);
    ctx->gpr[123] = e5_splat_f32(age_sec);
    ctx->gpr[80]  = do_7548 ? spu__fst(v_vel) : spu_il(0);
    ctx->gpr[7]   = e5_pref_u32(r7_val);
    ctx->gpr[8]   = e5_pref_u32(r8_val);
    spu_nk_st_f4(ls, r1 + 0xA0u, v_vel);

    return (thresh > t) ? 1 : 2;
}

#if defined(__AVX2__) && defined(__GNUC__) && !defined(__clang__)
/* Pack q0 (updated pos.xyz + birth_t lane3) at its store sites so the
 * deferred paired store does not extend q0/q_pos_raw register lifetimes. */
static inline __attribute__((always_inline)) __m128i e5_pack_q0(
    __m128 v_newpos, int32_t birth_t, __m128i bswap4) {
    return _mm_shuffle_epi8(
        _mm_insert_epi32(_mm_castps_si128(v_newpos), birth_t, 3), bswap4);
}

/* Store the updated q0/q1 quadwords for one particle: GCC AVX2 emits one
 * 32B store on the usual non-wrapping path, with the exact wrapped fallback. */
static inline __attribute__((always_inline)) void e5_st_q01(
    uint8_t* ls, uint32_t r86, uint32_t r86_1,
    __m128i q0_be, __m128i q1_out) {
    if (__builtin_expect(r86 <= SPU_LS_SIZE - 32u, 1)) {
        _mm256_storeu_si256((__m256i*)(ls + r86),
            _mm256_inserti128_si256(_mm256_castsi128_si256(q0_be), q1_out, 1));
        return;
    }
    _mm_storeu_si128((__m128i*)(ls + r86), q0_be);
    _mm_storeu_si128((__m128i*)(ls + r86_1), q1_out);
}
#endif

/* Native e5BB8 particle simulation + frustum cull loop (entry at 0x69F0).
 * Return codes:
 *   0 = finished all particles (r89 == r105) -> caller jumps to 0x72D8
 *   1 = visible particle needs 0x6D68 -> caller jumps to 0x6D68
 *   2 = visible particle needs 0x7860 -> caller jumps to 0x7860
 *  -1 = cold emitter configuration (force/non-mode2/unaligned) -> run lifted 0x69F0
 */
static __attribute__((noinline)) int spu_nk_e5BB8_loop(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;

    const uint32_t r85  = ctx->gpr[85]._u32[0];
    const uint32_t r88  = ctx->gpr[88]._u32[0];
    const uint32_t r108 = ctx->gpr[108]._u32[0];
    const uint32_t r1   = ctx->gpr[1]._u32[0];
    uint32_t r84        = ctx->gpr[84]._u32[0];
    uint32_t r89        = ctx->gpr[89]._u32[0];
    const uint32_t r105 = ctx->gpr[105]._u32[0];
    uint32_t r112       = ctx->gpr[112]._u32[0];

    if (__builtin_expect(((r84 | r88 | r85 | r108 | r1) & 15u) != 0u, 0)) return -1;
    if (__builtin_expect(ls[(r85 + 0x32Fu) & SPU_LS_MASK] != 0u, 0)) return -1;
    const uint32_t mode = spu_nk_rd32_be(ls, r85 + 0x264u);
    const int do_7548 = (mode == 2u);
    if (__builtin_expect(mode <= 4u && !do_7548, 0)) return -1;

    /* Hoist ONLY hot-loop-invariant constants (visible-only ~5% rotation state is loaded
     * inside the cold exit block so the hot loop fits cleanly in 16 XMM registers). */
    const int32_t cur_time  = e5_rd_i32(ls, r85 + 0x120u);
    const int32_t r108_time = e5_rd_i32(ls, r108);
    const float emitter_dt_spin = e5_rd_f32(ls, r85 + 0x124u);

    const __m128 m0 = e5_xfq_v(spu__fld(ctx->gpr[120]));
    const __m128 m1 = e5_xfq_v(spu__fld(ctx->gpr[119]));
    const __m128 m2 = e5_xfq_v(spu__fld(ctx->gpr[118]));
    const __m128 m3 = e5_xfq_v(spu__fld(ctx->gpr[117]));
    const __m128 v_dt = e5_xfq_v(spu__fld(ctx->gpr[111]));

    /* Size quadratic curve coeffs (already xfq-clamped scalars). */
    const float sc0 = _mm_cvtss_f32(e5_xfq_v(e5_ss(e5_rd_f32(ls, r85 + 0x164u))));
    const float sc1 = _mm_cvtss_f32(e5_xfq_v(e5_ss(e5_rd_f32(ls, r85 + 0x168u))));
    const float sc2 = _mm_cvtss_f32(e5_xfq_v(e5_ss(e5_rd_f32(ls, r85 + 0x16Cu))));

    const float spin_min = e5_rd_f32(ls, r85 + 0x1D0u);
    const float spin_max = e5_rd_f32(ls, r85 + 0x1D4u);
    const float spin_range = spin_max - spin_min;

    /* 6C78 / 7498 lazy-init for cull radius scale at 0xA450. */
    if (__builtin_expect(ls[0xA44Du] == 0u, 0)) {
        uint32_t k_inv_sqrt2 = 0x3F3504F3u;
        float kf; memcpy(&kf, &k_inv_sqrt2, 4);
        e5_wr_f32(ls, 0xA450u, kf);
        ls[0xA44Du] = 1u;
    }
    const float cull_rad_scale = e5_rd_f32(ls, 0xA450u);

    /* 4 frustum planes transposed to SoA (pl_x, pl_y, pl_z, pl_d). */
    __m128 pl_x = e5_xfq_v(spu_nk_ld_f4(ls, r85 + 0xA0u));
    __m128 pl_y = e5_xfq_v(spu_nk_ld_f4(ls, r85 + 0xB0u));
    __m128 pl_z = e5_xfq_v(spu_nk_ld_f4(ls, r85 + 0xC0u));
    __m128 pl_d = e5_xfq_v(spu_nk_ld_f4(ls, r85 + 0xD0u));
    _MM_TRANSPOSE4_PS(pl_x, pl_y, pl_z, pl_d);

    const float k_inv_1440 = 0.000694444403f; /* 0x3A360B60 */
    const float k_inv_255  = 0.00392156839f;  /* 0x3B808080 */
    const float k_pi       = 3.14159274f;     /* 0x40490FDA */
    const float k_npi      = -3.14159274f;    /* 0xC0490FDA */
    const __m128i bswap4   = _mm_load_si128((const __m128i*)e5_k.bswap4);
    const __m128i vel_pk_m = _mm_load_si128((const __m128i*)e5_k.vel_pk);
    /* Cache raw big-endian fp16 life halfword (the fp16->f32 map is injective,
     * so equality matches the converted f32 bits) and unpack velocity only for
     * live particles, keeping expired particles off the fp16x4 path. */
    uint32_t prev_life_h = 0x10000u; /* outside the 16-bit fp16 range */
    uint32_t prev_rcp_h  = 0x10000u;
    float prev_inv_life = 0.0f;
    int32_t prev_life_ticks = 0;
    uint32_t r86_off = (r88 + (r112 << 5)) & SPU_LS_MASK;
    const e5_consts_t* k = e5_kp();

    for (;;) {
        const uint32_t r84m = r84 & SPU_LS_MASK;
        _mm_prefetch((const char*)(ls + ((r84m + 64u) & SPU_LS_MASK)), _MM_HINT_T0);
#if defined(__AVX2__)
        __m128i q0_raw, q1_raw;
        if (__builtin_expect(r84m <= SPU_LS_SIZE - 32u, 1)) {
            __m256i q01 = _mm256_loadu_si256((const __m256i*)(ls + r84m));
#if defined(__clang__)
            __asm__("" : "+x"(q01));
#endif
            q0_raw = _mm256_castsi256_si128(q01);
            q1_raw = _mm256_extracti128_si256(q01, 1);
        } else {
            q1_raw = _mm_loadu_si128((const __m128i*)(ls + ((r84m + 16u) & SPU_LS_MASK)));
            q0_raw = _mm_loadu_si128((const __m128i*)(ls + r84m));
        }
#else
        const __m128i q1_raw = _mm_loadu_si128((const __m128i*)(ls + ((r84m + 16u) & SPU_LS_MASK)));
#endif
        const uint32_t life_h = (uint32_t)__builtin_bswap16(
            (uint16_t)_mm_extract_epi16(q1_raw, 0));
        if (__builtin_expect(life_h != prev_life_h, 0)) {
            prev_life_h = life_h;
            const float f_life = e5_fp16_f32((uint16_t)life_h);
            const float life_ticks_f = e5_fma1(f_life, 1440.0f, 0.5f);
            prev_life_ticks = (life_ticks_f >= 2147483648.0f) ? 0x7FFFFFFF :
                              (life_ticks_f < -2147483648.0f) ? (int32_t)0x80000000 : (int32_t)life_ticks_f;
        }
        const int32_t life_ticks = prev_life_ticks;
#if !defined(__AVX2__)
        const __m128i q0_raw = _mm_loadu_si128((const __m128i*)(ls + r84m));
#endif
        /* q_pos_raw has already byte-swapped lane 3, so its raw bits are birth_t. */
        const __m128 q_pos_raw = _mm_castsi128_ps(_mm_shuffle_epi8(q0_raw, bswap4));
        const int32_t birth_t = (int32_t)_mm_extract_epi32(_mm_castps_si128(q_pos_raw), 3);
        if ((int32_t)((uint32_t)life_ticks + (uint32_t)birth_t) <= cur_time) {
            goto next_particle;
        }
        const __m128 v_lv = e5_fp16x4_be_to_f32(q1_raw, k); /* (f_life, vx, vy, vz) */
        if (__builtin_expect(life_h != prev_rcp_h, 0)) {
            prev_rcp_h = life_h;
            prev_inv_life = e5_rcp_exact(_mm_cvtss_f32(v_lv), k);
        }

        const uint32_t r86   = r86_off;
        const uint32_t r86_1 = (r86_off + 16u) & SPU_LS_MASK;
        r86_off = (r86_off + 32u) & SPU_LS_MASK;
        r112++;

        /* Unpack pos (x,y,z,z) matching r96/r91/r92/r97 shuffle (lane 3 = z). */
        const __m128 v_pos = _mm_shuffle_ps(q_pos_raw, q_pos_raw, _MM_SHUFFLE(2, 2, 1, 0));

        /* Transform velocity by (m0, m1, m2, m3) and integrate position. */
        const __m128 svx = _mm_shuffle_ps(v_lv, v_lv, 0x55);
        const __m128 svy = _mm_shuffle_ps(v_lv, v_lv, 0xAA);
        const __m128 svz = _mm_shuffle_ps(v_lv, v_lv, 0xFF);
        const __m128 v_vel    = _mm_add_ps(e5_fma4(m2, svz, e5_fma4(m1, svy, _mm_mul_ps(m0, svx))), m3);
        const __m128 v_newpos = e5_fma4(v_vel, v_dt, v_pos);

#if defined(__AVX2__) && defined(__GNUC__) && !defined(__clang__)
        /* q0 is packed from v_newpos + birth_t at the paired store points below. */
#else
        /* q0 holds updated pos.xyz + original birth_t in lane 3. */
        const __m128 v_out_q0 = _mm_blend_ps(v_newpos, q_pos_raw, 0x8);
        const __m128i q0_be = _mm_shuffle_epi8(_mm_castps_si128(v_out_q0), bswap4);
        (void)q0_be;
        _mm_storeu_si128((__m128i*)(ls + r86), q0_be);
#endif

        /* Blend packed 3x BE fp16 velocity directly into q1_raw (no partial stores!). */
        __m128i q1_out;
        {
            const __m128i vu    = _mm_castps_si128(v_vel);
            const __m128i vsign = _mm_and_si128(_mm_srli_epi32(vu, 16),
                                                _mm_load_si128((const __m128i*)k->v_sign));
            /* (vu >> 13) | (vu << 19) folded to vu >> 13: the <<19 bits are >= bit 19,
             * above both masks below (max bit 17). */
            const __m128i vr    = _mm_srli_epi32(vu, 13);
            const __m128i vexp  = _mm_and_si128(vr, _mm_load_si128((const __m128i*)k->v_exp));
            const __m128i vmant = _mm_and_si128(vr, _mm_load_si128((const __m128i*)k->v_mant));
            const __m128i vnz   = _mm_cmpgt_epi32(vexp, _mm_load_si128((const __m128i*)k->zero));
            const __m128i veb0  = _mm_add_epi32(vexp, _mm_load_si128((const __m128i*)k->v_bias));
            const __m128i veb   = _mm_min_epi32(_mm_max_epi32(veb0, _mm_load_si128((const __m128i*)k->v_min)),
                                                _mm_load_si128((const __m128i*)k->v_max));
            const __m128i vres  = _mm_or_si128(_mm_or_si128(vsign, _mm_and_si128(vnz, veb)), vmant);
            q1_out = _mm_blend_epi16(q1_raw, _mm_shuffle_epi8(vres, vel_pk_m), 0x0E);
        }

        if (birth_t > r108_time) {
#if defined(__AVX2__) && defined(__GNUC__) && !defined(__clang__)
            const __m128i q0_be = e5_pack_q0(v_newpos, birth_t, bswap4);
            e5_st_q01(ls, r86, r86_1, q0_be, q1_out);
#else
            _mm_storeu_si128((__m128i*)(ls + r86_1), q1_out);
#endif
            goto next_particle;
        }

        /* Age & normalized t = (r108_time - birth_t) * k_inv_1440 * prev_inv_life.
         * Keep the scalar size/angle work off the culled hot path for non-7548 modes;
         * visible particles compute the exact same values before leaving. */
        float age_sec = 0.0f;
        float t = 0.0f;
        float size_f = 0.0f;
        float ang0 = 0.0f;
        float cull_size = 0.0f;
        if (do_7548) {
            const int32_t age_ticks = (int32_t)((uint32_t)r108_time - (uint32_t)birth_t);
            age_sec = (float)age_ticks * k_inv_1440;
            t  = prev_inv_life * age_sec;
            const float t2 = t * t;

            /* Quadratic size evaluation: exact non-contracted ((sc0 + t * sc1) + t2 * sc2) * base_size. */
            const __m128 v_sa = e5_fp16x4_be_hi_to_f32(q1_raw, k);
            const float base_size = _mm_cvtss_f32(v_sa);
            const __m128 s_sum = _mm_add_ss(
                _mm_add_ss(e5_ss(sc0), _mm_mul_ss(e5_ss(t), e5_ss(sc1))),
                _mm_mul_ss(e5_ss(t2), e5_ss(sc2)));
            size_f = base_size * _mm_cvtss_f32(s_sum);

            ang0 = _mm_cvtss_f32(_mm_shuffle_ps(v_sa, v_sa, 0x55));
            const uint32_t u8_spin = (uint32_t)(uint8_t)_mm_extract_epi8(q1_raw, 12);
            const float u8_norm    = (float)u8_spin * k_inv_255;
            const float spin_rate  = e5_fma1(u8_norm, spin_range, spin_min);
            float ang_new          = e5_fma1(spin_rate, emitter_dt_spin, ang0);
            if (__builtin_expect(ang_new < k_npi || ang_new > k_pi, 0)) {
                ang_new = e5_wrap_angle_cold(ang_new);
            }
            /* Insert updated BE fp16 spin angle straight into q1_out (single 16B store!). */
            q1_out = _mm_insert_epi16(q1_out, (int)__builtin_bswap16(e5_92E8_u16(ang_new)), 5);
            cull_size = size_f;
        }
#if defined(__AVX2__) && defined(__GNUC__) && !defined(__clang__)
        {
            const __m128i q0_be = e5_pack_q0(v_newpos, birth_t, bswap4);
            e5_st_q01(ls, r86, r86_1, q0_be, q1_out);
        }
#else
        _mm_storeu_si128((__m128i*)(ls + r86_1), q1_out);
#endif

        /* 6C90 + 6CC8: Branchless 4-plane SoA SIMD frustum sphere cull (exact IEEE-754 order). */
        const float rad = cull_size * cull_rad_scale;
        const __m128 px = _mm_shuffle_ps(v_newpos, v_newpos, 0x00);
        const __m128 py = _mm_shuffle_ps(v_newpos, v_newpos, 0x55);
        const __m128 pz = _mm_shuffle_ps(v_newpos, v_newpos, 0xAA);
        const __m128 s_xy  = _mm_add_ps(_mm_mul_ps(pl_x, px), _mm_mul_ps(pl_y, py));
        const __m128 s_xyz = _mm_add_ps(s_xy, _mm_mul_ps(pl_z, pz));
        const __m128 dist  = _mm_add_ps(_mm_sub_ps(s_xyz, pl_d), _mm_set1_ps(rad));
        const int culled   = (_mm_movemask_ps(_mm_cmplt_ps(dist, _mm_setzero_ps())) != 0);

        if (__builtin_expect(!culled, 0)) {
            if (!do_7548) {
                const int32_t age_ticks = (int32_t)((uint32_t)r108_time - (uint32_t)birth_t);
                age_sec = (float)age_ticks * k_inv_1440;
                t  = prev_inv_life * age_sec;
                const float t2 = t * t;
                const __m128 v_sa = e5_fp16x4_be_hi_to_f32(q1_raw, k);
                const float base_size = _mm_cvtss_f32(v_sa);
                const __m128 s_sum = _mm_add_ss(
                    _mm_add_ss(e5_ss(sc0), _mm_mul_ss(e5_ss(t), e5_ss(sc1))),
                    _mm_mul_ss(e5_ss(t2), e5_ss(sc2)));
                size_f = base_size * _mm_cvtss_f32(s_sum);
            }
            const uint32_t sub_idx = (uint32_t)(uint8_t)_mm_extract_epi8(q1_raw, 14);
            return e5_visible_exit(ctx, ls, r1, r85, r84, r89, r112, r86,
                                   do_7548, ang0, size_f, t, age_sec, v_newpos, v_vel, sub_idx);
        }

    next_particle:
        r89++;
        r84 += 32u;
        if (r89 == r105) {
            ctx->gpr[84]  = e5_pref_u32(r84);
            ctx->gpr[89]  = e5_pref_u32(r89);
            ctx->gpr[112] = e5_pref_u32(r112);
            return 0;
        }
    }
}

#endif /* __SSE4_1__ && SPU__FSIMD */
#endif /* SPU_E5BB8_VM_H */
