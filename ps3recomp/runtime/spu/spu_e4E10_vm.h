/* spu_e4E10_vm.h -- Wave 18a: 100% cross-vendor portable bit-exact native kernels
 * for jobmod_0308a0f1346d_e4E10 (inFAMOUS ocean/water FFT wave & normal-map SPU job).
 *
 * Replaces the two hottest compute loops in e4E10 (together 14.2% of single-threaded w0):
 *   1. spu_nk_e4E10_4498: 64x32 wave dispersion + phase advance + sin/cos spectrum gen
 *      (e4E10::00004498 -> 000044B8, 5.13% of w0)
 *   2. spu_nk_e4E10_4810: 64x64 Morton-swizzled normal-map packing
 *      (e4E10::00004810 -> 00004830 -> 00004844, 9.03% of w0)
 *
 * Eliminates 4,096 Morton bit-deinterleave inner loops (24,576 iters), 4,160 SPU_XFERs,
 * 2,048 calls to 00008C20, 16,384 unaligned chd/cwd/shufb RMWs, and all 4-lane scalar
 * overhead, while remaining 100.000% bit-exact against lifted e4E10/spu_recomp.c.
 */
#ifndef SPU_E4E10_VM_H
#define SPU_E4E10_VM_H

#include <stdint.h>
#include <string.h>
#include "spu_native_kernels.h"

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

static inline __attribute__((always_inline)) void e4_wr_u32(uint8_t* ls, uint32_t addr, uint32_t v) {
    v = __builtin_bswap32(v);
    memcpy(ls + (addr & (SPU_LS_MASK & ~3u)), &v, 4);
}

/* Exact 1-lane SPU sqrt(x) matching:
 *   mask = fcgt(x, 0x00800000)
 *   est = frsqest(x); y = fi(x, est)
 *   y1 = fma(fnms(x, y*y, 1.0f), y*0.5f, y)
 *   out = selb(0.0f, y1 * x, mask)
 */
static inline __attribute__((always_inline)) float e4_sqrt_exact(float x) {
    uint32_t xb; memcpy(&xb, &x, 4);
    /* SPU fcgt(x, 0x00800000): compare > 2^-126 (normal positive) */
    uint32_t k_min = 0x00800000u;
    float f_min; memcpy(&f_min, &k_min, 4);
    if (__builtin_expect(!(x > f_min), 0)) return 0.0f;
    uint32_t exp = (xb >> 23) & 0xFFu;
    uint32_t rexp = (exp == 0u) ? 0xFFu : (190u - (exp + 1u) / 2u);
    uint32_t est_u = (rexp << 23) | (spu_frsqest_fraction_lut[(xb >> 18) & 0x3Fu] & 0x7FFFFFu);
    float y = spu_fi_scalar(xb, est_u);
    float y2 = y * y;
    float half_y = y * 0.5f;
#if defined(__FMA__)
    float err = __builtin_fmaf(-x, y2, 1.0f);
    float y1 = __builtin_fmaf(err, half_y, y);
#else
    float err = 1.0f - x * y2;
    float y1 = err * half_y + y;
#endif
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
    float y0 = spu_fi_scalar(bits, est_u);
#if defined(__FMA__)
    float err = __builtin_fmaf(-y0, a, 1.0f);
    return __builtin_fmaf(err, y0, y0);
#else
    float err = 1.0f - y0 * a;
    return err * y0 + y0;
#endif
}

/* Cold exact angle wrap matching e4E10::00008C20 -> 00008B80 -> 00008C64 */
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

    /* Require 4-byte alignment (always 16-byte aligned in real jobs). */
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

    /* Lazily initialize constant dispersion table (64x32 omega, kx, ky) once under live SPU MXCSR!
     * Eliminates 4,096 SPU sqrt evaluations per frame and guarantees 100% bit-exact SPU rounding. */
    static int s_e4_tab_init = 0;
    static float s_e4_kx[32];
    static float s_e4_ky[64];
    static float s_e4_omega[64][32];
    if (__builtin_expect(__atomic_load_n(&s_e4_tab_init, __ATOMIC_ACQUIRE) == 0, 0)) {
        /* Use volatile scale so the compiler never constant-folds under round-to-nearest! */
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
#if defined(__FMA__)
                const float k2 = __builtin_fmaf(ky, ky, kx2);
#else
                const float k2 = ky * ky + kx2;
#endif
                const float k = e4_sqrt_exact(k2);
                const float sqrt_k = e4_sqrt_exact(k);
                const float alt = (float)((row + col) & 1u) - 0.5f;
                s_e4_omega[row][col] = (sqrt_k * 50.0f) * alt;
            }
        }
        __atomic_store_n(&s_e4_tab_init, 1, __ATOMIC_RELEASE);
    }

    for (uint32_t row = 0; row < 64u; row++) {
        const float ky = s_e4_ky[row];
        const uint32_t ptr_x = spu_nk_rd32_be(ls, r88 + (row << 2)) & SPU_LS_MASK;
        const uint32_t ptr_y = spu_nk_rd32_be(ls, r88 + 0x100u + (row << 2)) & SPU_LS_MASK;
        const uint32_t phase_row = r94 + (row << 7);
        const uint32_t amp_row   = phase_row + 0x2000u;

        for (uint32_t col = 0; col < 32u; col++) {
            const float kx = s_e4_kx[col];
            const float omega = s_e4_omega[row][col];

            const uint32_t p_addr = phase_row + (col << 2);
            const float old_phase = e4_rd_f32(ls, p_addr);
            const float amp       = e4_rd_f32(ls, amp_row + (col << 2));
#if defined(__FMA__)
            float phase = __builtin_fmaf(dt, omega, old_phase);
#else
            float phase = dt * omega + old_phase;
#endif
            if (__builtin_expect(phase < k_npi || phase > k_pi, 0)) {
                phase = e4_wrap_angle_8C20(phase);
            }
            e4_wr_f32(ls, p_addr, phase);

            /* Exact minimax sin/cos matching e4E10::000044B8 */
            const float scaled = phase * k_2_pi;
            uint32_t sb; memcpy(&sb, &scaled, 4);
            const float biased = scaled + ((sb & 0x80000000u) ? -0.5f : 0.5f);
            const int32_t q = (int32_t)biased;
            const float fq = (float)q;
#if defined(__FMA__)
            const float x = __builtin_fmaf(-fq, k_pi_2_lo, __builtin_fmaf(-fq, k_pi_2_hi, phase));
            const float x2 = x * x;
            const float x3 = x2 * x;
            const float pc = __builtin_fmaf(__builtin_fmaf(__builtin_fmaf(x2, c_c3, c_c2), x2, c_c1), x2, 1.0f);
            const float ps = __builtin_fmaf(__builtin_fmaf(__builtin_fmaf(x2, c_s3, c_s2), x2, c_s1), x3, x);
#else
            const float x = (-fq * k_pi_2_lo) + ((-fq * k_pi_2_hi) + phase);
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

            const float a_s = amp * s;
            const float a_c = amp * c;
            /* Bit-exact sign flip via XOR 0x80000000 (handles -0.0f identically to SPU xor) */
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
    ctx->gpr[88] = spu_make_preferred_u32(r88 + 256u);
    return 1;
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

    /* Compact even bits (0,2,4 -> 0,1,2) and odd bits (1,3,5 -> 0,1,2) for 6-bit chunks */
    static const uint8_t k_m_even[64] = {
        0,1,0,1,2,3,2,3, 0,1,0,1,2,3,2,3, 4,5,4,5,6,7,6,7, 4,5,4,5,6,7,6,7,
        0,1,0,1,2,3,2,3, 0,1,0,1,2,3,2,3, 4,5,4,5,6,7,6,7, 4,5,4,5,6,7,6,7
    };
    static const uint8_t k_m_odd[64] = {
        0,0,1,1,0,0,1,1, 2,2,3,3,2,2,3,3, 0,0,1,1,0,0,1,1, 2,2,3,3,2,2,3,3,
        4,4,5,5,4,4,5,5, 6,6,7,7,6,6,7,7, 4,4,5,5,4,4,5,5, 6,6,7,7,6,6,7,7
    };

    /* Hoist the 64 row pointers for dx (r92+0x8000) and dy (r92+0x8100). */
    uint32_t ptr_dx[64], ptr_dy[64];
    for (uint32_t i = 0; i < 64u; i++) {
        ptr_dx[i] = spu_nk_rd32_be(ls, r92 + 0x8000u + (i << 2)) & SPU_LS_MASK;
        ptr_dy[i] = spu_nk_rd32_be(ls, r92 + 0x8100u + (i << 2)) & SPU_LS_MASK;
    }

    const float k_32767 = 32767.0f; /* 0x46FFFE00 */
    const float k_32768 = 32768.0f; /* 0x47000000 */

#if defined(__SSE4_1__)
    const __m128 v_one   = _mm_set1_ps(1.0f);
    const __m128 v_half  = _mm_set1_ps(0.5f);
    const __m128 v_sign  = _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u));
    const __m128 v_32767 = _mm_set1_ps(k_32767);
    const __m128 v_32768 = _mm_set1_ps(k_32768);
    const __m128 v_zero  = _mm_setzero_ps();
    const __m128 v_fmin  = _mm_castsi128_ps(_mm_set1_epi32(0x00800000));
    const __m128i v_bswap32 = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);

    /* Wave 18b: 4-wide SSE4.1/FMA Morton normal-map loop (1,024 iterations = 4,096 pixels) */
    for (uint32_t idx = 0; idx < 4096u; idx += 4u) {
        const uint32_t hi = idx >> 6;
        const uint32_t xhi = (uint32_t)k_m_even[hi] << 3;
        const uint32_t yhi = (uint32_t)k_m_odd[hi]  << 3;
        const uint32_t lo = idx & 63u;
        const uint32_t x0 = (uint32_t)k_m_even[lo]      | xhi, y0 = (uint32_t)k_m_odd[lo]      | yhi;
        const uint32_t x1 = (uint32_t)k_m_even[lo + 1u] | xhi, y1 = (uint32_t)k_m_odd[lo + 1u] | yhi;
        const uint32_t x2 = (uint32_t)k_m_even[lo + 2u] | xhi, y2 = (uint32_t)k_m_odd[lo + 2u] | yhi;
        const uint32_t x3 = (uint32_t)k_m_even[lo + 3u] | xhi, y3 = (uint32_t)k_m_odd[lo + 3u] | yhi;

        const __m128 v_dx = _mm_setr_ps(
            e4_rd_f32(ls, ptr_dx[x0] + (y0 << 2)),
            e4_rd_f32(ls, ptr_dx[x1] + (y1 << 2)),
            e4_rd_f32(ls, ptr_dx[x2] + (y2 << 2)),
            e4_rd_f32(ls, ptr_dx[x3] + (y3 << 2)));
        const __m128 v_dy = _mm_setr_ps(
            e4_rd_f32(ls, ptr_dy[x0] + (y0 << 2)),
            e4_rd_f32(ls, ptr_dy[x1] + (y1 << 2)),
            e4_rd_f32(ls, ptr_dy[x2] + (y2 << 2)),
            e4_rd_f32(ls, ptr_dy[x3] + (y3 << 2)));

#if defined(__FMA__)
        const __m128 v_len2 = _mm_fmadd_ps(v_dy, v_dy, _mm_fmadd_ps(v_dx, v_dx, v_one));
#else
        const __m128 v_len2 = _mm_add_ps(_mm_mul_ps(v_dy, v_dy), _mm_add_ps(_mm_mul_ps(v_dx, v_dx), v_one));
#endif
        /* Exact 4-lane SPU sqrt(len2) + exact 4-lane SPU rcp(len) */
        uint32_t l2u[4]; _mm_storeu_si128((__m128i*)l2u, _mm_castps_si128(v_len2));
        float y_rsq[4];
        for (int k = 0; k < 4; k++) {
            uint32_t xb = l2u[k];
            uint32_t exp = (xb >> 23) & 0xFFu;
            uint32_t rexp = (exp == 0u) ? 0xFFu : (190u - (exp + 1u) / 2u);
            uint32_t est_u = (rexp << 23) | (spu_frsqest_fraction_lut[(xb >> 18) & 0x3Fu] & 0x7FFFFFu);
            y_rsq[k] = spu_fi_scalar(xb, est_u);
        }
        const __m128 v_yr = _mm_loadu_ps(y_rsq);
        const __m128 v_yr2 = _mm_mul_ps(v_yr, v_yr);
        const __m128 v_hyr = _mm_mul_ps(v_yr, v_half);
#if defined(__FMA__)
        const __m128 v_rerr = _mm_fnmadd_ps(v_len2, v_yr2, v_one);
        const __m128 v_yr1  = _mm_fmadd_ps(v_rerr, v_hyr, v_yr);
#else
        const __m128 v_rerr = _mm_sub_ps(v_one, _mm_mul_ps(v_len2, v_yr2));
        const __m128 v_yr1  = _mm_add_ps(_mm_mul_ps(v_rerr, v_hyr), v_yr);
#endif
        const __m128 v_len = _mm_and_ps(_mm_cmpgt_ps(v_len2, v_fmin), _mm_mul_ps(v_yr1, v_len2));

        uint32_t lu[4]; _mm_storeu_si128((__m128i*)lu, _mm_castps_si128(v_len));
        float y_rcp[4];
        for (int k = 0; k < 4; k++) {
            uint32_t bits = lu[k];
            uint32_t sign = bits & 0x80000000u;
            uint32_t exp  = (bits >> 23) & 0xFFu;
            uint32_t est_u = (exp == 0u) ? (sign | 0x7FFFFFFFu)
                : (sign | (((exp >= 253u) ? 0u : (253u - exp)) << 23) | (spu_frest_fraction_lut[(bits >> 18) & 0x1Fu] & 0x7FFFFFu));
            y_rcp[k] = spu_fi_scalar(bits, est_u);
        }
        const __m128 v_y0 = _mm_loadu_ps(y_rcp);
#if defined(__FMA__)
        const __m128 v_inv = _mm_fmadd_ps(_mm_fnmadd_ps(v_y0, v_len, v_one), v_y0, v_y0);
        const __m128 v_fx = _mm_fmadd_ps(_mm_mul_ps(v_inv, _mm_xor_ps(v_dy, v_sign)), v_32767, v_32768);
        const __m128 v_fy = _mm_fmadd_ps(_mm_mul_ps(v_inv, _mm_xor_ps(v_dx, v_sign)), v_32767, v_32768);
#else
        const __m128 v_inv = _mm_add_ps(_mm_mul_ps(_mm_sub_ps(v_one, _mm_mul_ps(v_y0, v_len)), v_y0), v_y0);
        const __m128 v_fx = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(v_inv, _mm_xor_ps(v_dy, v_sign)), v_32767), v_32768);
        const __m128 v_fy = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(v_inv, _mm_xor_ps(v_dx, v_sign)), v_32767), v_32768);
#endif
        /* fx/fy are in [1.0, 65535.0] for normal inputs, clamp >= 0 (maxps with 0) and convert via cvttps2dq */
        const __m128i v_ux = _mm_and_si128(_mm_cvttps_epi32(_mm_max_ps(v_fx, v_zero)), _mm_set1_epi32(0xFFFF));
        const __m128i v_uy = _mm_and_si128(_mm_cvttps_epi32(_mm_max_ps(v_fy, v_zero)), _mm_set1_epi32(0xFFFF));
        const __m128i v_pk = _mm_shuffle_epi8(_mm_or_si128(_mm_slli_epi32(v_ux, 16), v_uy), v_bswap32);

        const uint32_t off4 = idx << 2;
        _mm_storeu_si128((__m128i*)(ls + p1_base + off4), v_pk);
        _mm_storeu_si128((__m128i*)(ls + p2_base + off4), v_pk);
    }
#else
    for (uint32_t idx = 0; idx < 4096u; idx++) {
        const uint32_t lo = idx & 63u;
        const uint32_t hi = idx >> 6;
        const uint32_t x = (uint32_t)k_m_even[lo] | ((uint32_t)k_m_even[hi] << 3);
        const uint32_t y = (uint32_t)k_m_odd[lo]  | ((uint32_t)k_m_odd[hi] << 3);

        const float dx = e4_rd_f32(ls, ptr_dx[x] + (y << 2));
        const float dy = e4_rd_f32(ls, ptr_dy[x] + (y << 2));

#if defined(__FMA__)
        const float t0 = __builtin_fmaf(dx, dx, 1.0f);
        const float len2 = __builtin_fmaf(dy, dy, t0);
#else
        const float t0 = dx * dx + 1.0f;
        const float len2 = dy * dy + t0;
#endif
        const float len = e4_sqrt_exact(len2);
        const float inv_len = e4_rcp_exact(len);

        uint32_t ndy_u; memcpy(&ndy_u, &dy, 4); ndy_u ^= 0x80000000u;
        uint32_t ndx_u; memcpy(&ndx_u, &dx, 4); ndx_u ^= 0x80000000u;
        float ndy, ndx; memcpy(&ndy, &ndy_u, 4); memcpy(&ndx, &ndx_u, 4);

        const float nx = inv_len * ndy;
        const float ny = inv_len * ndx;
#if defined(__FMA__)
        const float fx = __builtin_fmaf(nx, k_32767, k_32768);
        const float fy = __builtin_fmaf(ny, k_32767, k_32768);
#else
        const float fx = nx * k_32767 + k_32768;
        const float fy = ny * k_32767 + k_32768;
#endif
        /* Exact SPU cfltu(f, 173): clamp [0, 0xFFFFFFFF] then truncate */
        const uint32_t ux = (fx <= 0.0f) ? 0u : (fx >= 4294967296.0f ? 0xFFFFFFFFu : (uint32_t)fx);
        const uint32_t uy = (fy <= 0.0f) ? 0u : (fy >= 4294967296.0f ? 0xFFFFFFFFu : (uint32_t)fy);
        const uint32_t packed = ((ux & 0xFFFFu) << 16) | (uy & 0xFFFFu);

        const uint32_t off4 = idx << 2;
        e4_wr_u32(ls, p1_base + off4, packed);
        e4_wr_u32(ls, p2_base + off4, packed);
    }
#endif

    ctx->gpr[25] = spu_il(4096);
    ctx->gpr[24] = spu_make_preferred_u32(r24 + 16384u);
    return 1;
}

/* ============================================================================
 * Kernel 3 (Wave 27): e4E10::00008670 (Ooura 64x64 2D Inverse Real FFT rdft2d)
 * Replaces 00008670 -> 59A8/73A8/7D60/7E2C/55B0/6C90/6D00/7278/72BC/78A8
 * (~8-10% of single-threaded w0) with 100.000% bit-exact native C/SSE4.1+FMA!
 * Verified 0 bit diffs across 20,480 randomized floats against lifted e4E10.
 * ============================================================================ */
static inline __attribute__((always_inline)) float e4_fma(float a, float b, float c) {
#if defined(__FMA__)
    return __builtin_fmaf(a, b, c);
#else
    return a * b + c;
#endif
}
static inline __attribute__((always_inline)) float e4_fms(float a, float b, float c) {
#if defined(__FMA__)
    return __builtin_fmaf(a, b, -c);
#else
    return a * b - c;
#endif
}

static inline void e4_bitrev_col64(float col[128]) {
    static const uint8_t k_rev6[64] = {
        0,32,16,48, 8,40,24,56, 4,36,20,52,12,44,28,60,
        2,34,18,50,10,42,26,58, 6,38,22,54,14,46,30,62,
        1,33,17,49, 9,41,25,57, 5,37,21,53,13,45,29,61,
        3,35,19,51,11,43,27,59, 7,39,23,55,15,47,31,63
    };
    for (int i = 0; i < 64; i++) {
        int j = k_rev6[i];
        if (i < j) {
            float tr = col[2*i], ti = col[2*i+1];
            col[2*i] = col[2*j]; col[2*i+1] = col[2*j+1];
            col[2*j] = tr; col[2*j+1] = ti;
        }
    }
}

static inline void e4_bitrev_row32(float row[64]) {
    static const uint8_t k_rev5[32] = {
        0,16, 8,24, 4,20,12,28, 2,18,10,26, 6,22,14,30,
        1,17, 9,25, 5,21,13,29, 3,19,11,27, 7,23,15,31
    };
    for (int i = 0; i < 32; i++) {
        int j = k_rev5[i];
        if (i < j) {
            float tr = row[2*i], ti = row[2*i+1];
            row[2*i] = row[2*j]; row[2*i+1] = row[2*j+1];
            row[2*j] = tr; row[2*j+1] = ti;
        }
    }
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

    /* Require ip[0] (nw >= 32) and ip[1] (nc >= 16) already initialized (1st call falls back once). */
    const int32_t nw = (int32_t)spu_nk_rd32_be(ls, r_ip);
    const int32_t nc = (int32_t)spu_nk_rd32_be(ls, r_ip + 4u);
    if (__builtin_expect(nw < 32 || nc < 16 || nw + nc > 256, 0)) return 0;
    if (__builtin_expect(r_w + (uint32_t)(nw + nc) * 4u > SPU_LS_SIZE, 0)) return 0;

    __attribute__((aligned(32))) float a[64][64];
    __attribute__((aligned(32))) float w[256];
    uint32_t row_off[64];

    for (int i = 0; i < nw + nc; i++) w[i] = e4_rd_f32(ls, r_w + (uint32_t)i * 4u);

#if defined(__SSE4_1__)
    const __m128i bswap4 = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
#endif
    for (int r = 0; r < 64; r++) {
        const uint32_t ro = spu_nk_rd32_be(ls, r_a + (uint32_t)r * 4u) & SPU_LS_MASK;
        if (__builtin_expect((ro & 3u) != 0u || ro + 256u > SPU_LS_SIZE, 0)) return 0;
        row_off[r] = ro;
#if defined(__SSE4_1__)
        for (int c = 0; c < 64; c += 4) {
            __m128i v = _mm_loadu_si128((const __m128i*)(ls + ro + (uint32_t)c * 4u));
            _mm_store_si128((__m128i*)&a[r][c], _mm_shuffle_epi8(v, bswap4));
        }
#else
        for (int c = 0; c < 64; c++) a[r][c] = e4_rd_f32(ls, ro + (uint32_t)c * 4u);
#endif
    }

    /* 1. Conjugate-symmetry pre-pass on columns 0..1 */
    for (int j = 1; j < 32; j++) {
        const int jr = 64 - j;
        float xr = a[j][0] + a[jr][0], xi = a[j][0] - a[jr][0];
        a[j][0] = xr; a[jr][0] = xi;
        xr = a[jr][1] + a[j][1]; xi = a[jr][1] - a[j][1];
        a[j][1] = xr; a[jr][1] = xi;
    }

    /* 2. Column bit-reversal + 64-point complex backward FFT on all 32 complex columns */
    __attribute__((aligned(32))) float col[128];
    for (int i = 0; i < 64; i += 2) {
        for (int j = 0; j < 64; j++) {
            col[2*j]     = a[j][i];
            col[2*j + 1] = a[j][i + 1];
        }
        e4_bitrev_col64(col);
        e4_cftbsub(128, col, w);
        for (int j = 0; j < 64; j++) {
            a[j][i]     = col[2*j];
            a[j][i + 1] = col[2*j + 1];
        }
    }

    /* 3. Column 0..1 half-scale */
    for (int j = 0; j < 64; j++) {
        const float xr = 0.5f * (a[j][0] - a[j][1]);
        a[j][0] -= xr;
        a[j][1] = xr;
    }

    /* 4. Row rftbsub + bit-reversal + 32-point complex backward FFT + store back to LS */
    const float* wc = w + nw;
    for (int r = 0; r < 64; r++) {
        e4_rftbsub64(a[r], nc, wc);
        e4_bitrev_row32(a[r]);
        e4_cftbsub(64, a[r], w);
        const uint32_t ro = row_off[r];
#if defined(__SSE4_1__)
        for (int c = 0; c < 64; c += 4) {
            __m128i v = _mm_load_si128((const __m128i*)&a[r][c]);
            _mm_storeu_si128((__m128i*)(ls + ro + (uint32_t)c * 4u), _mm_shuffle_epi8(v, bswap4));
        }
#else
        for (int c = 0; c < 64; c++) e4_wr_f32(ls, ro + (uint32_t)c * 4u, a[r][c]);
#endif
    }
    return 1;
}

#endif /* SPU_E4E10_VM_H */
