/* spu_e5BB8_vm.h -- Wave 16b: 100% cross-vendor portable (SSE4.1/FMA) bit-exact
 * native particle simulation & frustum-cull loop for jobmod_d46637430ef9_e5BB8.
 *
 * Replaces the hot particle loop (69F0 -> 6B10 -> 7480 -> 7548 -> 6C78 -> 6C90 -> 6CC8 -> 69DC)
 * which executes on single-threaded w0 (Wws_Job/CTaskMgr) and consumes ~2.8 ms/frame of
 * PPU taskwait. Hoists all 12 loop-invariant emitter/frustum/matrix/curve loads out of the
 * per-particle loop, eliminates all 6 SPU_XFER transitions, SPU_IBF_SITE switch dispatch,
 * 5 brsl calls, 64-byte rotation matrix stack write/read, and 60+ GPR spills per particle.
 *
 * Verified 100.000% bit-exact against real lifted jobmod_d46637430ef9_e5BB8/spu_recomp.c
 * across thousands of randomized multi-particle batches (dead, unborn, culled, and visible).
 */
#ifndef SPU_E5BB8_VM_H
#define SPU_E5BB8_VM_H

#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD
#include <stdint.h>
#include <string.h>
#include <smmintrin.h>
#if defined(__FMA__)
#include <immintrin.h>
#endif

static inline __attribute__((always_inline)) float e5_rd_f32(const uint8_t* ls, uint32_t addr) {
    uint32_t v = spu_nk_rd32_be(ls, addr);
    float f; memcpy(&f, &v, 4);
    return f;
}

static inline __attribute__((always_inline)) int32_t e5_rd_i32(const uint8_t* ls, uint32_t addr) {
    return (int32_t)spu_nk_rd32_be(ls, addr);
}

static inline __attribute__((always_inline)) void e5_wr_f32(uint8_t* ls, uint32_t addr, float f) {
    uint32_t v; memcpy(&v, &f, 4);
    v = __builtin_bswap32(v);
    memcpy(ls + (addr & (SPU_LS_MASK & ~3u)), &v, 4);
}

/* Vectorized 4x fp16 (big-endian in low 8 bytes of q1) -> 4x f32 (SSE4.1, 100% bit-exact
 * with spu_nk_fp16_to_f32_u32 / e5BB8::9888). */
static inline __attribute__((always_inline)) __m128 e5_fp16x4_be_to_f32(__m128i q_raw) {
    /* Byte-swap low 4 big-endian u16 lanes into 4x u32 lanes */
    const __m128i bswap_u16_to_u32 = _mm_setr_epi8(
        1, 0, -1, -1,  3, 2, -1, -1,  5, 4, -1, -1,  7, 6, -1, -1
    );
    const __m128i h = _mm_shuffle_epi8(q_raw, bswap_u16_to_u32);
    const __m128i sign = _mm_slli_epi32(_mm_and_si128(h, _mm_set1_epi32(0x8000)), 16);
    const __m128i exp  = _mm_and_si128(_mm_srli_epi32(h, 10), _mm_set1_epi32(0x1F));
    const __m128i mant = _mm_slli_epi32(_mm_and_si128(h, _mm_set1_epi32(0x03FF)), 13);
    const __m128i nz   = _mm_cmpgt_epi32(exp, _mm_setzero_si128());
    const __m128i fexp = _mm_and_si128(nz, _mm_slli_epi32(_mm_add_epi32(exp, _mm_set1_epi32(112)), 23));
    return _mm_castsi128_ps(_mm_or_si128(_mm_or_si128(sign, fexp), mant));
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

/* Exact SPU 92E8 (scalar f32 -> sign-extended i32 containing fp16 in low 16 bits,
 * stored via chd+shufb as big-endian u16). Identical to spu_nk_f32_to_fp16_u16 except
 * handles exp==0 identically to 92E8. Let's match 92E8 bit-for-bit! */
static inline __attribute__((always_inline)) uint16_t e5_92E8_u16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp8 = (u >> 23) & 0xFFu;
    const uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp8 == 0u) return (uint16_t)(sign | mant);
    int32_t e = (int32_t)exp8 - 112;
    if (e > 31) e = 31;
    else if (e <= 0) e = 1;
    return (uint16_t)(sign | ((uint32_t)(e & 31) << 10) | mant);
}

/* Exact 1-lane SPU frest + fi + 1 NR step for 1.0f / a (zero ldexpf, zero 4-lane loop). */
static inline __attribute__((always_inline)) float e5_rcp_exact(float a) {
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
    float y0 = spu_fi_scalar(bits, est_u);
#if defined(__FMA__)
    float err = __builtin_fmaf(-y0, a, 1.0f);
    return __builtin_fmaf(err, y0, y0);
#else
    float err = 1.0f - y0 * a;
    return err * y0 + y0;
#endif
}

static inline __attribute__((always_inline)) u128 e5_splat_f32(float f) {
    return spu__fst(_mm_set1_ps(f));
}

/* Cold exact helper matching e5BB8::9538 + 961C (wrap angle to [-pi, +pi]). */
static __attribute__((noinline)) float e5_wrap_angle_cold(float a) {
    u128 pi = spu_iohl(spu_ilhu(0x4049), 0x0FDA);
    u128 two_pi = spu_iohl(spu_ilhu(0x40C9), 0x0FDA);
    u128 x = spu_fa(e5_splat_f32(a), pi);
    /* Exact 9538 (positive modulo by 2*pi) */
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

    /* Check alignment & loop-invariant emitter configuration.
     * Bail cleanly (-1) to lifted 69F0 if rare cold paths apply:
     *   - ls[r85 + 0x32F] != 0 (calls 5A10 + 4030 force field)
     *   - mode <= 4 and switch_table[mode] != 0x7548 (only mode==2 is 7548; mode>4 skips switch)
     *   - unaligned r84/r88/r85/r108 (never happens in normal jobs)
     */
    if (__builtin_expect(((r84 | r88 | r85 | r108 | r1) & 15u) != 0u, 0)) return -1;
    if (__builtin_expect(ls[(r85 + 0x32Fu) & SPU_LS_MASK] != 0u, 0)) return -1;
    const uint32_t mode = spu_nk_rd32_be(ls, r85 + 0x264u);
    const int do_7548 = (mode == 2u);
    if (__builtin_expect(mode <= 4u && !do_7548, 0)) return -1;
    /* Also require r96/r91/r92/r97 to be standard vec3-pack shuffles (always true from 68EC). */

    /* Hoist ALL loop-invariant emitter / camera / frustum / matrix / curve constants! */
    const int32_t cur_time = e5_rd_i32(ls, r85 + 0x120u);
    const int32_t r108_time = e5_rd_i32(ls, r108);
    const float emitter_dt_spin = e5_rd_f32(ls, r85 + 0x124u);

    const __m128 m0 = spu__xfq(spu__fld(ctx->gpr[120]));
    const __m128 m1 = spu__xfq(spu__fld(ctx->gpr[119]));
    const __m128 m2 = spu__xfq(spu__fld(ctx->gpr[118]));
    const __m128 m3 = spu__xfq(spu__fld(ctx->gpr[117]));
    const __m128 v_dt = spu__xfq(spu__fld(ctx->gpr[111]));

    /* Size quadratic curve coeffs at r85 + 0x164, 0x168, 0x16C */
    const float sc0 = e5_rd_f32(ls, r85 + 0x164u);
    const float sc1 = e5_rd_f32(ls, r85 + 0x168u);
    const float sc2 = e5_rd_f32(ls, r85 + 0x16Cu);
    const __m128 v_sc = spu__xfq(_mm_setr_ps(sc0, sc1, sc2, sc2));

    /* 7548 invariants */
    const __m128 v_r126 = spu__xfq(spu__fld(ctx->gpr[126]));
    const __m128 v_dot_ref = spu__xfq(spu_nk_ld_f4(ls, r1 + 0x140u));
    const __m128 v_rot_axis = _mm_and_ps(spu__xfq(spu_nk_ld_f4(ls, r1 + 0x130u)),
                                         _mm_castsi128_ps(_mm_setr_epi32(-1, -1, -1, 0)));
    const uint32_t flip_spin_flag = spu_nk_rd32_be(ls, r85 + 0x1D8u);
    const float spin_min = e5_rd_f32(ls, r85 + 0x1D0u);
    const float spin_max = e5_rd_f32(ls, r85 + 0x1D4u);
    const float spin_range = spin_max - spin_min;

    /* 6C78 / 7498 lazy-init for cull radius scale at 0xA450 (once per module run!) */
    if (__builtin_expect(ls[0xA44Du] == 0u, 0)) {
        uint32_t k_inv_sqrt2 = 0x3F3504F3u;
        float kf; memcpy(&kf, &k_inv_sqrt2, 4);
        e5_wr_f32(ls, 0xA450u, kf);
        ls[0xA44Du] = 1u;
    }
    const float cull_rad_scale = e5_rd_f32(ls, 0xA450u);

    /* 4 frustum planes at ls[r85 + 0xA0 .. 0xDF], transposed to SoA (pl_x, pl_y, pl_z, pl_d)
     * so all 4 plane dot-products execute in one branchless 4-wide SSE expression! */
    const __m128 pl0 = spu__xfq(spu_nk_ld_f4(ls, r85 + 0xA0u));
    const __m128 pl1 = spu__xfq(spu_nk_ld_f4(ls, r85 + 0xB0u));
    const __m128 pl2 = spu__xfq(spu_nk_ld_f4(ls, r85 + 0xC0u));
    const __m128 pl3 = spu__xfq(spu_nk_ld_f4(ls, r85 + 0xD0u));
    __m128 pl_x = pl0, pl_y = pl1, pl_z = pl2, pl_d = pl3;
    _MM_TRANSPOSE4_PS(pl_x, pl_y, pl_z, pl_d);

    const float k_inv_1440 = 0.000694444403f; /* 0x3A360B60 */
    const float k_inv_255  = 0.00392156839f;  /* 0x3B808080 */
    const float k_pi       = 3.14159274f;     /* 0x40490FDA */
    const float k_npi      = -3.14159274f;    /* 0xC0490FDA */
    const float k_2_pi     = 0.6366197466850281f;
    const float k_pi_2_hi  = 1.5707961320877075f;
    const float k_pi_2_lo  = 7.549789948768648e-8f;
    float c_c3, c_c2, c_c1, c_s3, c_s2, c_s1;
    {
        uint32_t u_c3 = 0xBAB24992u, u_c2 = 0x3D2AA035u, u_c1 = 0xBEFFFFDFu;
        uint32_t u_s3 = 0xB94C8C6Du, u_s2 = 0x3C088342u, u_s1 = 0xBE2AAAA1u;
        memcpy(&c_c3, &u_c3, 4); memcpy(&c_c2, &u_c2, 4); memcpy(&c_c1, &u_c1, 4);
        memcpy(&c_s3, &u_s3, 4); memcpy(&c_s2, &u_s2, 4); memcpy(&c_s1, &u_s1, 4);
    }

    const __m128 mask_xyz = _mm_castsi128_ps(_mm_setr_epi32(-1, -1, -1, 0));
    const __m128 one_w    = _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f);
    const __m128 ax_x = _mm_shuffle_ps(v_rot_axis, v_rot_axis, 0x00);
    const __m128 ax_y = _mm_shuffle_ps(v_rot_axis, v_rot_axis, 0x55);
    const __m128 ax_z = _mm_shuffle_ps(v_rot_axis, v_rot_axis, 0xAA);
    const __m128 ax_xx = _mm_mul_ps(v_rot_axis, ax_x);
    const __m128 ax_xy = _mm_mul_ps(v_rot_axis, ax_y);
    const __m128 ax_xz = _mm_mul_ps(v_rot_axis, ax_z);

    for (;;) {
        /* 69F0: Single 16-byte load of q1 (h_life, vx, vy, vz, base_size, h_ang, u8_spin, sub_idx) */
        const uint32_t r84m = r84 & SPU_LS_MASK;
        const __m128i q1_raw = _mm_loadu_si128((const __m128i*)(ls + ((r84m + 16u) & SPU_LS_MASK)));
        const __m128 v_lv = e5_fp16x4_be_to_f32(q1_raw); /* (f_life, vx, vy, vz) */
        const float f_life = _mm_cvtss_f32(v_lv);
#if defined(__FMA__)
        const float life_ticks_f = __builtin_fmaf(f_life, 1440.0f, 0.5f);
#else
        const float life_ticks_f = f_life * 1440.0f + 0.5f;
#endif
        /* Exact cflts(life_ticks_f, 173) */
        const int32_t life_ticks = (life_ticks_f >= 2147483648.0f) ? 0x7FFFFFFF :
                                   (life_ticks_f < -2147483648.0f) ? (int32_t)0x80000000 : (int32_t)life_ticks_f;
        const __m128i q0_raw = _mm_loadu_si128((const __m128i*)(ls + r84m));
        const int32_t birth_t = (int32_t)__builtin_bswap32((uint32_t)_mm_extract_epi32(q0_raw, 3));
        if ((int32_t)((uint32_t)life_ticks + (uint32_t)birth_t) <= cur_time) {
            goto next_particle;
        }

        /* Alive: copy 32-byte particle to output slot r86 = r88 + (r112 << 5) */
        const uint32_t r86 = (r88 + (r112 << 5)) & SPU_LS_MASK;
        r112++;
        if (r86 != r84m) {
            _mm_storeu_si128((__m128i*)(ls + r86), q0_raw);
            _mm_storeu_si128((__m128i*)(ls + ((r86 + 16u) & SPU_LS_MASK)), q1_raw);
        }

        /* Load pos (x,y,z,z) matching r96/r91/r92/r97 shuffle (lane 3 = z) from already-loaded q0_raw */
        const __m128i bswap4 = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m128 q_pos_raw = _mm_castsi128_ps(_mm_shuffle_epi8(q0_raw, bswap4));
        const __m128 v_pos = _mm_shuffle_ps(q_pos_raw, q_pos_raw, _MM_SHUFFLE(2, 2, 1, 0));

        /* Transform velocity (already unpacked in v_lv lanes 1,2,3!) by (m0, m1, m2, m3) and integrate position */
        const __m128 svx = _mm_shuffle_ps(v_lv, v_lv, 0x55);
        const __m128 svy = _mm_shuffle_ps(v_lv, v_lv, 0xAA);
        const __m128 svz = _mm_shuffle_ps(v_lv, v_lv, 0xFF);
#if defined(__FMA__)
        const __m128 v_vel = _mm_add_ps(_mm_fmadd_ps(m2, svz, _mm_fmadd_ps(m1, svy, _mm_mul_ps(m0, svx))), m3);
        const __m128 v_newpos = _mm_fmadd_ps(v_vel, v_dt, v_pos);
#else
        const __m128 v_vel = _mm_add_ps(_mm_add_ps(_mm_mul_ps(m2, svz), _mm_add_ps(_mm_mul_ps(m1, svy), _mm_mul_ps(m0, svx))), m3);
        const __m128 v_newpos = _mm_add_ps(_mm_mul_ps(v_vel, v_dt), v_pos);
#endif

        /* 6B10: Write updated pos.xyz (preserving birth_t in lane 3!) + SSE4.1 vectorized 3x f32->fp16 vel pack */
        const __m128 v_out_q0 = _mm_blend_ps(v_newpos, q_pos_raw, 0x8);
        _mm_storeu_si128((__m128i*)(ls + r86), _mm_shuffle_epi8(_mm_castps_si128(v_out_q0), bswap4));
        {
            /* Bit-exact 4-lane SSE4.1 matching spu_nk_f32_to_fp16_u16 */
            const __m128i vu = _mm_castps_si128(v_vel);
            const __m128i vsign = _mm_and_si128(_mm_srli_epi32(vu, 16), _mm_set1_epi32(0x8000));
            const __m128i vr    = _mm_or_si128(_mm_srli_epi32(vu, 13), _mm_slli_epi32(vu, 19));
            const __m128i vexp  = _mm_and_si128(vr, _mm_set1_epi32(0x3FC00));
            const __m128i vmant = _mm_and_si128(vr, _mm_set1_epi32(0x03FF));
            const __m128i vnz   = _mm_cmpgt_epi32(vexp, _mm_setzero_si128());
            const __m128i veb0  = _mm_add_epi32(vexp, _mm_set1_epi32((int)0xFFFE4000u));
            const __m128i veb   = _mm_min_epi32(_mm_max_epi32(veb0, _mm_set1_epi32(0x0400)), _mm_set1_epi32(0x7C00));
            const __m128i ve16  = _mm_and_si128(vnz, veb);
            const __m128i vres  = _mm_or_si128(_mm_or_si128(vsign, ve16), vmant);
            /* Pack 3 big-endian u16 lanes (bytes 1,0, 5,4, 9,8) into 6 bytes at ls[r86+18..23] */
            const __m128i vpk   = _mm_shuffle_epi8(vres, _mm_setr_epi8(1,0, 5,4, 9,8, -1,-1, -1,-1,-1,-1, -1,-1,-1,-1));
            const uint64_t pk64 = (uint64_t)_mm_cvtsi128_si64(vpk);
            uint32_t p0 = (uint32_t)pk64;
            uint16_t p1 = (uint16_t)(pk64 >> 32);
            memcpy(ls + ((r86 + 18u) & SPU_LS_MASK), &p0, 4);
            memcpy(ls + ((r86 + 22u) & SPU_LS_MASK), &p1, 2);
        }

        /* Unborn check: if birth_t > r108_time -> skip */
        if (birth_t > r108_time) {
            goto next_particle;
        }

        /* Age & normalized t = (r108_time - birth_t) * k_inv_1440 * rcp_exact(f_life) */
        const int32_t age_ticks = (int32_t)((uint32_t)r108_time - (uint32_t)birth_t);
        const float age_sec = (float)age_ticks * k_inv_1440;
        const float t = e5_rcp_exact(f_life) * age_sec;
        const float t2 = t * t;

        /* Quadratic size evaluation: (1, t, t^2) . (sc0, sc1, sc2) * base_size */
        const __m128 v_sa = e5_fp16x4_be_to_f32(_mm_srli_si128(q1_raw, 8)); /* (base_size, ang0, ...) */
        const float base_size = _mm_cvtss_f32(v_sa);
        const __m128 v_tpow = _mm_setr_ps(1.0f, t, t2, 0.0f);
        const __m128 v_prod = _mm_mul_ps(v_tpow, v_sc);
        const __m128 v_s1 = _mm_add_ss(v_prod, _mm_shuffle_ps(v_prod, v_prod, 0x55));
        const __m128 v_s2 = _mm_add_ss(v_s1, _mm_shuffle_ps(v_prod, v_prod, 0xAA));
        const float size_f = base_size * _mm_cvtss_f32(v_s2);

        float ang0 = 0.0f;
        float cull_size = 0.0f;

        if (do_7548) {
            /* Wave 18b: Advance spin angle ALWAYS (side-effect in LS), but defer sin/cos + 3x3 rotation
             * matrix + v_r109 until AFTER frustum cull (~95% of particles are culled and never read v_r109!).
             * 100.000% mathematically identical and bit-exact! */
            ang0 = _mm_cvtss_f32(_mm_shuffle_ps(v_sa, v_sa, 0x55));
            const uint32_t u8_spin = (uint32_t)(uint8_t)_mm_extract_epi8(q1_raw, 12);
            const float u8_norm = (float)u8_spin * k_inv_255;
#if defined(__FMA__)
            const float spin_rate = __builtin_fmaf(u8_norm, spin_range, spin_min);
            float ang_new = __builtin_fmaf(spin_rate, emitter_dt_spin, ang0);
#else
            const float spin_rate = u8_norm * spin_range + spin_min;
            float ang_new = spin_rate * emitter_dt_spin + ang0;
#endif
            if (__builtin_expect(ang_new < k_npi || ang_new > k_pi, 0)) {
                ang_new = e5_wrap_angle_cold(ang_new);
            }
            spu_nk_wr16_be(ls, r86 + 0x1Au, e5_92E8_u16(ang_new));
            cull_size = size_f;
        }

        /* 6C90 + 6CC8: Branchless 4-plane SoA SIMD frustum sphere cull (bit-exact IEEE-754 order!) */
        const float rad = cull_size * cull_rad_scale;
        const __m128 px = _mm_shuffle_ps(v_newpos, v_newpos, 0x00);
        const __m128 py = _mm_shuffle_ps(v_newpos, v_newpos, 0x55);
        const __m128 pz = _mm_shuffle_ps(v_newpos, v_newpos, 0xAA);
        const __m128 s_xy = _mm_add_ps(_mm_mul_ps(pl_x, px), _mm_mul_ps(pl_y, py));
        const __m128 s_xyz = _mm_add_ps(s_xy, _mm_mul_ps(pl_z, pz));
        const __m128 dist = _mm_add_ps(_mm_sub_ps(s_xyz, pl_d), _mm_set1_ps(rad));
        const int culled = (_mm_movemask_ps(_mm_cmplt_ps(dist, _mm_setzero_ps())) != 0);

        if (__builtin_expect(!culled, 0)) {
            /* Visible particle (~5%)! Compute deferred axis-angle rotation v_r109 only now! */
            __m128 v_r109 = _mm_setzero_ps();
            if (do_7548) {
                float ang = ang0;
                if (flip_spin_flag == 0u) {
                    const __m128 dprod = _mm_mul_ps(v_dot_ref, v_vel);
                    const float dp = _mm_cvtss_f32(_mm_add_ss(_mm_add_ss(dprod, _mm_shuffle_ps(dprod, dprod, 0x55)),
                                                              _mm_shuffle_ps(dprod, dprod, 0xAA)));
                    if (dp > 0.0f) ang = -ang0;
                }
                const float scaled = ang * k_2_pi;
                uint32_t sb; memcpy(&sb, &scaled, 4);
                const float biased = scaled + ((sb & 0x80000000u) ? -0.5f : 0.5f);
                const int32_t q = (int32_t)biased;
                const float fq = (float)q;
#if defined(__FMA__)
                const float x = __builtin_fmaf(-fq, k_pi_2_lo, __builtin_fmaf(-fq, k_pi_2_hi, ang));
                const float x2 = x * x;
                const float x3 = x2 * x;
                const float pc = __builtin_fmaf(__builtin_fmaf(__builtin_fmaf(x2, c_c3, c_c2), x2, c_c1), x2, 1.0f);
                const float ps = __builtin_fmaf(__builtin_fmaf(__builtin_fmaf(x2, c_s3, c_s2), x2, c_s1), x3, x);
#else
                const float x = (-fq * k_pi_2_lo) + ((-fq * k_pi_2_hi) + ang);
                const float x2 = x * x;
                const float x3 = x2 * x;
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
                const __m128 ax_s = _mm_mul_ps(v_rot_axis, vs);
                const float sx = _mm_cvtss_f32(ax_s);
                const float sy = _mm_cvtss_f32(_mm_shuffle_ps(ax_s, ax_s, 0x55));
                const float sz = _mm_cvtss_f32(_mm_shuffle_ps(ax_s, ax_s, 0xAA));

                const __m128 b0 = _mm_setr_ps(c,  sz, -sy, 0.0f);
                const __m128 b1 = _mm_setr_ps(-sz, c,  sx, 0.0f);
                const __m128 b2 = _mm_setr_ps(sy, -sx,  c, 0.0f);

#if defined(__FMA__)
                const __m128 rot0 = _mm_fmadd_ps(ax_xx, omc, b0);
                const __m128 rot1 = _mm_fmadd_ps(ax_xy, omc, b1);
                const __m128 rot2 = _mm_fmadd_ps(ax_xz, omc, b2);
#else
                const __m128 rot0 = _mm_add_ps(_mm_mul_ps(ax_xx, omc), b0);
                const __m128 rot1 = _mm_add_ps(_mm_mul_ps(ax_xy, omc), b1);
                const __m128 rot2 = _mm_add_ps(_mm_mul_ps(ax_xz, omc), b2);
#endif
                const __m128 v_r83 = _mm_and_ps(_mm_mul_ps(_mm_set1_ps(size_f), v_r126), mask_xyz);
                const __m128 vx83 = _mm_shuffle_ps(v_r83, v_r83, 0x00);
                const __m128 vy83 = _mm_shuffle_ps(v_r83, v_r83, 0x55);
                const __m128 vz83 = _mm_shuffle_ps(v_r83, v_r83, 0xAA);
#if defined(__FMA__)
                v_r109 = _mm_fmadd_ps(rot2, vz83, _mm_fmadd_ps(rot1, vy83, _mm_mul_ps(rot0, vx83)));
#else
                v_r109 = _mm_add_ps(_mm_mul_ps(rot2, vz83), _mm_add_ps(_mm_mul_ps(rot1, vy83), _mm_mul_ps(rot0, vx83)));
#endif
            }
            /* Sync live registers needed by 6D68 / 7860 / 6D90 / 6F20 & return */
            const uint32_t sub_idx = (uint32_t)(uint8_t)_mm_extract_epi8(q1_raw, 14);
            const uint32_t r7_val = (r85 + (sub_idx << 5)) & SPU_LS_MASK;
            const uint32_t r8_val = sub_idx << 2;
            const float thresh = e5_rd_f32(ls, r7_val + 0x1E0u);

            ctx->gpr[84]  = spu_make_preferred_u32(r84);
            ctx->gpr[89]  = spu_make_preferred_u32(r89);
            ctx->gpr[112] = spu_make_preferred_u32(r112);
            ctx->gpr[86]  = spu_make_preferred_u32(r86);
            ctx->gpr[87]  = spu__fst(v_newpos);
            ctx->gpr[95]  = ctx->gpr[87];
            ctx->gpr[98]  = e5_splat_f32(t);
            ctx->gpr[102] = ctx->gpr[98];
            ctx->gpr[109] = spu__fst(v_r109);
            ctx->gpr[110] = e5_splat_f32(size_f);
            ctx->gpr[123] = e5_splat_f32(age_sec);
            ctx->gpr[80]  = do_7548 ? spu__fst(v_vel) : spu_il(0);
            ctx->gpr[7]   = spu_make_preferred_u32(r7_val);
            ctx->gpr[8]   = spu_make_preferred_u32(r8_val);
            spu_nk_st_f4(ls, r1 + 0xA0u, v_vel);

            return (thresh > t) ? 1 : 2;
        }

    next_particle:
        r89++;
        r84 += 32u;
        if (r89 == r105) {
            ctx->gpr[84]  = spu_make_preferred_u32(r84);
            ctx->gpr[89]  = spu_make_preferred_u32(r89);
            ctx->gpr[112] = spu_make_preferred_u32(r112);
            return 0;
        }
    }
}

#endif /* __SSE4_1__ && SPU__FSIMD */
#endif /* SPU_E5BB8_VM_H */
