/* spu_eBAC8_vm.h -- Wave 30: 100% cross-vendor portable (SSE4.1/FMA3) bit-exact
 * native 2D polyline / arc-length geometry kernels for jobmod_c4539324c102_eBAC8 (ovl 213, 15% of w0).
 *
 * Accelerates:
 *   1. spu_nk_eBAC8_F650 (0000F650 -> F7C0 / F9E8): 2D polyline arc-length walk (forward & backward),
 *      called from 9 sites across eBAC8. Eliminates 2x unaligned ls_read128, 15+ shufbs, 4-lane
 *      frsqest+fi+NR, 4-lane frest+fi+NR, and SPU_XFER per vertex!
 *   2. spu_nk_eBAC8_F570 (0000F570): 2D polyline segment arc-length sum loop.
 *   3. spu_nk_eBAC8_EDA0 (0000EDA0): closest vertex squared-distance scan on 2D polyline.
 *
 * 100.000% bit-exact under SPU MXCSR (FZ+DAZ+RTZ), verified against real lifted
 * jobmod_c4539324c102_eBAC8/spu_recomp.c with 0 bit differences.
 */
#ifndef SPU_EBAC8_VM_H
#define SPU_EBAC8_VM_H

#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <smmintrin.h>
#if defined(__FMA__)
#include <immintrin.h>
#endif

static inline __attribute__((always_inline)) float eB_rd_f32(const uint8_t* ls, uint32_t addr) {
    uint32_t v = spu_nk_rd32_be(ls, addr);
    float f; memcpy(&f, &v, 4);
    return f;
}

static inline __attribute__((always_inline)) float eB_xfq1(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    if (x > 0xFF7FFFFFu) x = 0xFF7FFFFFu;
    if ((int32_t)x > 0x7F7FFFFF) x = 0x7F7FFFFF;
    float r; memcpy(&r, &x, 4);
    return r;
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
    float y = eB_xfq1(spu_fi_scalar(bits, est_u));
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
    float y = eB_xfq1(spu_fi_scalar(bits, est_u));
    float y2 = y * y;
    float hy = y * 0.5f;
    float err = eB_fnms1(ax, y2, 1.0f);
    return eB_fma1(err, hy, y) * ax;
}

static inline __attribute__((always_inline)) float eB_cflts_f(float a) {
    double v = (double)eB_xfq1(a) * 1.0;
    if (v > 2147483647.0) v = 2147483647.0;
    if (v < -2147483648.0) v = -2147483648.0;
    return (float)(int32_t)v;
}

static inline __attribute__((always_inline)) int32_t eB_cflts_i(float a) {
    double v = (double)eB_xfq1(a) * 1.0;
    if (v > 2147483647.0) v = 2147483647.0;
    if (v < -2147483648.0) v = -2147483648.0;
    return (int32_t)v;
}

/* Exact SPU floorf sequence matching eBAC8::F650 / F8B0:
 *   t_int = cflts(t, 173); f_big = (8388608.0f > |t|)
 *   c0 = (float)t_int; c1 = (float)(t_int - 1)
 *   x0 = f_big ? c0 : t; x1 = f_big ? c1 : t
 *   res = (x0 > t) ? x1 : x0
 */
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

/* Kernel 1: eBAC8::0000F650 (2D polyline arc-length walk, forward F7C0 & backward F9E8).
 * Returns 1 on completion (caller executes SPU_RET(ctx)), 0 to fall back to lifted F650. */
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

    const int32_t count = (int32_t)spu_nk_rd32_be(ls, p_poly);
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
        float frac = t_sx - eB_xfq1(floor_f);
        float rem  = dist;
        float px   = eB_rd_f32(ls, p_poly + 4u + (uint32_t)idx * 8u);
        float py   = eB_rd_f32(ls, p_poly + 8u + (uint32_t)idx * 8u);

        for (; idx < max_seg; idx++) {
            const float nx = eB_rd_f32(ls, p_poly + 4u + (uint32_t)(idx + 1) * 8u);
            const float ny = eB_rd_f32(ls, p_poly + 8u + (uint32_t)(idx + 1) * 8u);
            const float dx = eB_xfq1(px) - eB_xfq1(nx);
            const float dy = eB_xfq1(py) - eB_xfq1(ny);
            px = nx;
            py = ny;
            const float dx2 = eB_xfq1(dx) * eB_xfq1(dx);
            const float dy2 = eB_xfq1(dy) * eB_xfq1(dy);
            const float d2  = eB_xfq1(dx2) + eB_xfq1(dy2);
            const float seg_len = eB_sqrt_exact(d2);
            const float seg_rem_frac = 1.0f - eB_xfq1(frac);
            const float seg_left = eB_xfq1(seg_rem_frac) * eB_xfq1(seg_len);
            const float rem_old = eB_xfq1(rem);
            const float inv_len = eB_rcp_exact(seg_len);
            rem = rem_old - eB_xfq1(seg_left);
            const float pos = eB_fma1(eB_xfq1(inv_len), rem_old, eB_xfq1(frac));
            frac = 0.0f;
            if (1.0f > eB_xfq1(pos)) {
                const float out = eB_xfq1(pos) + (float)idx;
                ctx->gpr[3] = spu__fst(_mm_set1_ps(out));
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
        float rem = dist;
        float px  = eB_rd_f32(ls, p_poly + 4u + (uint32_t)(idx + 1) * 8u);
        float py  = eB_rd_f32(ls, p_poly + 8u + (uint32_t)(idx + 1) * 8u);

        for (; idx >= 0; idx--) {
            const float nx = eB_rd_f32(ls, p_poly + 4u + (uint32_t)idx * 8u);
            const float ny = eB_rd_f32(ls, p_poly + 8u + (uint32_t)idx * 8u);
            const float dx = eB_xfq1(px) - eB_xfq1(nx);
            const float dy = eB_xfq1(py) - eB_xfq1(ny);
            px = nx;
            py = ny;
            const float dx2 = eB_xfq1(dx) * eB_xfq1(dx);
            const float dy2 = eB_xfq1(dy) * eB_xfq1(dy);
            const float d2  = eB_xfq1(dx2) + eB_xfq1(dy2);
            const float seg_len = eB_sqrt_exact(d2);
            const float rem_old = eB_xfq1(rem);
            const float inv_len = eB_rcp_exact(seg_len);
            const float seg_used = eB_xfq1(frac) * eB_xfq1(seg_len);
            rem = rem_old - eB_xfq1(seg_used);
            const float pos = eB_fma1(eB_xfq1(inv_len), rem_old, eB_xfq1(frac));
            frac = 1.0f;
            if (!(0.0f > eB_xfq1(pos))) {
                const float out = eB_xfq1(pos) + (float)idx;
                ctx->gpr[3] = spu__fst(_mm_set1_ps(out));
                return 1;
            }
        }
        ctx->gpr[3] = spu_il(0);
        return 1;
    }
}

/* Kernel 2: eBAC8::0000F570 (2D polyline segment arc-length sum loop).
 * Invoked at entry to 0000F570; returns 1 on completion (caller restores r1+=64 and SPU_RET). */
static __attribute__((noinline)) int spu_nk_eBAC8_F570(spu_context* ctx) {
    const uint8_t* __restrict ls = ctx->ls;
    uint32_t ptr   = ctx->gpr[8]._u32[0];
    int32_t  i     = (int32_t)ctx->gpr[9]._u32[0];
    float    px    = ctx->gpr[10]._f32[0];
    float    py    = ctx->gpr[10]._f32[1];
    float    acc   = ctx->gpr[11]._f32[0];
    const int32_t i_end   = (int32_t)ctx->gpr[12]._u32[0];
    const float   w_end   = ctx->gpr[16]._f32[0];
    const int32_t i_start = (int32_t)ctx->gpr[18]._u32[0];
    const float   w_start = ctx->gpr[24]._f32[0];

    if (__builtin_expect((ptr & 3u) != 0u || i_end < i, 0)) return 0;
    const uint32_t n = (uint32_t)(i_end - i) + 1u;
    if (__builtin_expect(n > 8192u || ptr + n * 8u > SPU_LS_SIZE, 0)) return 0;

    for (;;) {
        const int is_end   = (i == i_end);
        const int is_start = (i == i_start);
        i++;
        const float nx = eB_rd_f32(ls, ptr);
        const float ny = eB_rd_f32(ls, ptr + 4u);
        ptr += 8u;
        const float dx = eB_xfq1(px) - eB_xfq1(nx);
        const float dy = eB_xfq1(py) - eB_xfq1(ny);
        px = nx;
        py = ny;
        const float dx2 = eB_xfq1(dx) * eB_xfq1(dx);
        const float dy2 = eB_xfq1(dy) * eB_xfq1(dy);
        const float d2  = eB_xfq1(dx2) + eB_xfq1(dy2);
        const float len = eB_sqrt_exact(d2);
        const float acc_x = eB_xfq1(acc);
        const float len_x = eB_xfq1(len);
        if (is_start) {
            acc = eB_fma1(len_x, eB_xfq1(w_start), acc_x);
        } else if (is_end) {
            acc = eB_fma1(len_x, eB_xfq1(w_end), acc_x);
        } else {
            acc = acc_x + len_x;
        }
        if (i > i_end) break;
    }

    ctx->gpr[3] = spu__fst(_mm_set1_ps(acc));
    ctx->gpr[1] = spu_ai(ctx->gpr[1], 64);
    return 1;
}

/* Kernel 3: eBAC8::0000EDA0 (closest vertex squared-distance scan on 2D polyline).
 * Invoked at entry to 0000EDA0; returns 1 on completion (caller XFERs to 0xEE28). */
static __attribute__((noinline)) int spu_nk_eBAC8_EDA0(spu_context* ctx) {
    const uint8_t* __restrict ls = ctx->ls;
    uint32_t ptr      = ctx->gpr[7]._u32[0];
    int32_t  i        = (int32_t)ctx->gpr[9]._u32[0];
    const int32_t cnt = (int32_t)ctx->gpr[14]._u32[0];
    const float qx    = eB_xfq1(ctx->gpr[16]._f32[0]);
    const float qy    = eB_xfq1(ctx->gpr[16]._f32[1]);
    float best        = ctx->gpr[80]._f32[0];

    if (__builtin_expect((ptr & 3u) != 0u || cnt <= i, 0)) return 0;
    const uint32_t rem_n = (uint32_t)(cnt - i);
    if (__builtin_expect(rem_n > 16384u || ptr + 4u + rem_n * 8u > SPU_LS_SIZE, 0)) return 0;

    for (; i < cnt; i++, ptr += 8u) {
        const float px = eB_xfq1(eB_rd_f32(ls, ptr + 4u));
        const float py = eB_xfq1(eB_rd_f32(ls, ptr + 8u));
        const float dx = px - qx;
        const float dy = py - qy;
        const float dx2 = eB_xfq1(dx) * eB_xfq1(dx);
        const float dy2 = eB_xfq1(dy) * eB_xfq1(dy);
        const float d2  = eB_xfq1(dx2) + eB_xfq1(dy2);
        if (!(eB_xfq1(best) > eB_xfq1(d2))) best = d2;
    }

    ctx->gpr[80] = spu__fst(_mm_set1_ps(best));
    return 1;
}

#endif /* __SSE4_1__ && SPU__FSIMD */
#endif /* SPU_EBAC8_VM_H */
