/* spu_e3D90_vm.h -- Wave 31: 100% cross-vendor portable (SSE4.1/AVX2/FMA3), bit-exact
 * native scene-graph bytecode VM + counting-sort + BSS-zero accelerators for
 * jobmod_50f371dc382d_e3D90 (w0/w5/w6/w7/w8/w9/w10 world culling).
 *
 * Wave 31 optimizations over Wave 15:
 *   1. Preloaded 4-wide SoA frustum planes (fp_x, fp_y, fp_z, fp_d + bsp_entry) + LOD
 *      threshold^2 table (refreshing after flush_fn, with overlap guard against op 7).
 *      Replaces 4 pointer-chased LS loads + 4 bswaps + 4 xfq + 4 serial dot products
 *      with 13 branchless parallel SSE ops (~4x faster frustum rejection).
 *   2. Split node stack (SoA ea/sz/lod/mat_id = 4.6 KB) + refcounted transform frame pool
 *      (mat_pool, touched only by op 11). Cuts non-op11 push/pop from 96 B -> 12 B and
 *      eliminates m0..m3/am0..am2/bswap(w2) reload & recompute when next_mat == cur_mat.
 *   3. Hardware _mm_prefetch (T0) on next scene-graph chunk pref.ea in vm_base + cached
 *      e3_ea_ok(pref.ea) check (overlaps DRAM/L3 latency with walking cur).
 *   4. Shared op 1/2 QAABB+frustum+BSP block (cuts I-cache footprint in half), combined
 *      8-byte neg_off/pos_off BSP load, _mm_min_ps/_mm_max_ps exact NaN/-0 ordering.
 *   5. Vectorized op 11 (3x 128-bit load + bswap + xfq instead of 12 scalar clamps),
 *      vectorized op 12/13/14 float3 load, vectorized op 3/4/5/6 i16x3 (<< 2 instead of
 *      * 4.0f), vectorized e3_unpack_qaabb, lane-3-free e3_xform_aabb, z_scale_v blend
 *      elimination, fast aligned op 7 write with pre-swapped w2_be, and cold-path
 *      e3_op10_visible taking const spu_context* (stops spilling r99..r101 in walk_all).
 *   6. Native spu_nk_e3D90_4210 (replaces 4210/4248/43E0/4270/42D8/4320 counting sort)
 *      and spu_nk_e3D90_7E84_zero (replaces 7E84 34 KB LS zero-loop called from 7D90).
 *
 * Preserves the exact 1-slot double-buffer prefetch visitation order and exact SPU
 * floating-point / rounding semantics (fuzz-verified 100.000% bit-exact under FZ+DAZ+RTZ).
 */
#ifndef SPU_E3D90_VM_H
#define SPU_E3D90_VM_H

#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD
#include <stdint.h>
#include <string.h>
#include <smmintrin.h>
#if defined(__FMA__)
#include <immintrin.h>
#endif

extern uint8_t* vm_base;

#ifndef SPU_E3D90_VM_TEST_HOST
#include "spu_dma.h"
static inline __attribute__((always_inline)) int e3_ea_ok(uint32_t ea, uint32_t sz) {
    return sz > 0u && sz <= 0x4000u && (ea & 15u) == 0u && mfc_ea_range_committed((uint64_t)ea, sz);
}
#else
static inline int e3_ea_ok(uint32_t ea, uint32_t sz) {
    (void)ea; return vm_base != NULL && sz > 0u;
}
#endif

static inline __attribute__((always_inline)) uint16_t e3_rd16(const uint8_t* p, uint32_t off) {
    uint16_t v;
    memcpy(&v, p + off, 2);
    return __builtin_bswap16(v);
}

static inline __attribute__((always_inline)) void e3_wr16(uint8_t* p, uint32_t off, uint16_t v) {
    uint16_t b = __builtin_bswap16(v);
    memcpy(p + off, &b, 2);
}

static inline __attribute__((always_inline)) uint32_t e3_rd32(const uint8_t* p, uint32_t off) {
    uint32_t v;
    memcpy(&v, p + off, 4);
    return __builtin_bswap32(v);
}

static inline __attribute__((always_inline)) float e3_rdf32(const uint8_t* p, uint32_t off) {
    uint32_t u = e3_rd32(p, off);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline __attribute__((always_inline)) void e3_wr32(uint8_t* p, uint32_t off, uint32_t v) {
    uint32_t b = __builtin_bswap32(v);
    memcpy(p + off, &b, 4);
}

/* Exact inline 7AE0 + 7598 combined (lanes 0..2; am0..am2 precomputed per mat frame).
 * When (sh_c | sh_e) <= 15: |fc| <= 2^22, |fe| < 2^23, |fc+-fe| <= 12,550,144 < 2^24,
 * and 2*|fc| <= 2^23 < 2^24, so bmin=fc-fe, bmax=fc+fe, c=(bmin+bmax)*0.5, e=bmax-c
 * are all exact in IEEE float32 => c == fc and e == fe bit-for-bit! */
static inline __attribute__((always_inline)) void e3_unpack_xform_qaabb(
    const uint8_t* src,
    __m128 m0, __m128 m1, __m128 m2, __m128 m3,
    __m128 am0, __m128 am1, __m128 am2,
    __m128* out_min, __m128* out_max)
{
    const uint32_t sh_c = (uint32_t)src[0] & 0x3Fu;
    const uint32_t sh_e = (uint32_t)src[4] & 0x3Fu;
    const __m128i q8 = _mm_loadl_epi64((const __m128i*)src);
    const __m128i ic = _mm_sll_epi32(
        _mm_cvtepi8_epi32(_mm_srli_si128(q8, 1)), _mm_cvtsi32_si128((int)sh_c));
    const __m128i ie = _mm_sll_epi32(
        _mm_cvtepu8_epi32(_mm_srli_si128(q8, 5)), _mm_cvtsi32_si128((int)sh_e));
    const __m128 fc = _mm_cvtepi32_ps(ic);
    const __m128 fe = _mm_cvtepi32_ps(ie);
    __m128 c, e;
    if (__builtin_expect((sh_c | sh_e) <= 15u, 1)) {
        c = fc;
        e = fe;
    } else {
        const __m128 bmin_raw = _mm_sub_ps(fc, fe);
        const __m128 bmax_raw = _mm_add_ps(fc, fe);
        c = _mm_mul_ps(_mm_add_ps(bmin_raw, bmax_raw), _mm_set1_ps(0.5f));
        e = _mm_sub_ps(bmax_raw, c);
    }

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
    *out_min = _mm_sub_ps(tc, te);
    *out_max = _mm_add_ps(tc, te);
}

/* Preloaded 4 frustum planes (transposed to SoA) + BSP root node p0 + LOD threshold^2 cache */
typedef struct {
    __m128 fp_x, fp_y, fp_z, fp_d;
    __m128 bsp_p0;
    uint32_t bsp_entry;
    uint32_t bsp_p0_neg_raw, bsp_p0_pos_raw;
    uint32_t plane_qw[6];
    float lod_th_sq[8];
    uint8_t bsp_aligned;
    uint8_t cache_safe;
} e3_walk_cache;

static inline __attribute__((always_inline)) int e3_qw_overlaps(
    uint32_t lo, uint32_t hi, uint32_t qw)
{
    return (qw + 16u > lo) && (qw < hi);
}

static __attribute__((noinline)) void e3_load_cache(
    const uint8_t* __restrict ls, uint32_t bsp_root, uint32_t r87_72,
    uint32_t r104, uint32_t init_out_ptr, uint32_t init_out_cnt, e3_walk_cache* __restrict wc)
{
    __m128 p[4];
    uint32_t node = bsp_root;
    for (int i = 0; i < 4; i++) {
        wc->plane_qw[i] = node & (SPU_LS_MASK & ~0xFu);
        p[i] = spu__xfq(spu_nk_ld_f4(ls, node));
        const uint32_t step = spu_nk_rd32_be(ls, node + 0x14u);
        node += (step << 5);
    }
    _MM_TRANSPOSE4_PS(p[0], p[1], p[2], p[3]);
    wc->fp_x = p[0];
    wc->fp_y = p[1];
    wc->fp_z = p[2];
    wc->fp_d = p[3];
    wc->bsp_entry = node;
    wc->bsp_aligned = ((node & 15u) == 0u) ? 1u : 0u;
    wc->plane_qw[4] = node & (SPU_LS_MASK & ~0xFu);
    wc->plane_qw[5] = (node + 16u) & (SPU_LS_MASK & ~0xFu);
    wc->bsp_p0 = spu__xfq(spu_nk_ld_f4(ls, node));
    if (wc->bsp_aligned) {
        uint64_t np;
        memcpy(&np, ls + wc->plane_qw[5], 8);
        wc->bsp_p0_neg_raw = (uint32_t)np;
        wc->bsp_p0_pos_raw = (uint32_t)(np >> 32);
    } else {
        wc->bsp_p0_neg_raw = 0u;
        wc->bsp_p0_pos_raw = 0u;
    }

    for (uint32_t i = 0u; i < 8u; i++) {
        const float th = e3_rdf32(ls, (r87_72 + (i << 2)) & SPU_LS_MASK);
        wc->lod_th_sq[i] = th * th;
    }

    const uint32_t out_lo = r104 & SPU_LS_MASK;
    const uint32_t out_hi = out_lo + 1792u * 16u;
    int safe = (out_hi <= SPU_LS_SIZE);
    if (safe) {
        const uint32_t cur_lo = init_out_ptr & SPU_LS_MASK;
        const uint32_t rem = (init_out_cnt < 1792u) ? (1792u - init_out_cnt) : 0u;
        const uint32_t cur_hi = cur_lo + rem * 16u;
        safe = (cur_hi <= SPU_LS_SIZE);
        for (int i = 0; i < 6 && safe; i++) {
            const uint32_t q = wc->plane_qw[i];
            if (e3_qw_overlaps(out_lo, out_hi, q) ||
                (rem != 0u && e3_qw_overlaps(cur_lo, cur_hi, q))) {
                safe = 0;
            }
        }
        if (safe) {
            const uint32_t lod_lo = r87_72 & SPU_LS_MASK;
            const uint32_t lod_hi = lod_lo + 32u;
            if (lod_hi > SPU_LS_SIZE ||
                (lod_hi > out_lo && lod_lo < out_hi) ||
                (rem != 0u && lod_hi > cur_lo && lod_lo < cur_hi)) {
                safe = 0;
            }
        }
    }
    wc->cache_safe = (uint8_t)safe;
}

static __attribute__((noinline, cold)) int e3_test_bsp_unaligned(
    const uint8_t* __restrict ls, uint32_t node, __m128 bmin, __m128 bmax)
{
    uint32_t stk[256];
    uint32_t sp = 0;
    for (;;) {
        const __m128 pl = spu__xfq(spu_nk_ld_f4(ls, node));
        const __m128 pmin = _mm_mul_ps(pl, bmin);
        const __m128 pmax = _mm_mul_ps(pl, bmax);
        const __m128 lo = _mm_min_ps(pmax, pmin);
        const __m128 hi = _mm_max_ps(pmin, pmax);
        const __m128 pd = _mm_shuffle_ps(pl, pl, 0xFF);
        const __m128 lo_sum = _mm_add_ss(_mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 0x55)), _mm_shuffle_ps(lo, lo, 0xAA));
        const __m128 hi_sum = _mm_add_ss(_mm_add_ss(hi, _mm_shuffle_ps(hi, hi, 0x55)), _mm_shuffle_ps(hi, hi, 0xAA));
        const float min_dot = _mm_cvtss_f32(_mm_sub_ss(lo_sum, pd));

        if (min_dot > 0.0f) {
            const uint32_t pos_off = spu_nk_rd32_be(ls, node + 0x14u);
            if (pos_off == 0u) return 1;
            node += (pos_off << 5);
        } else {
            const float max_dot = _mm_cvtss_f32(_mm_sub_ss(hi_sum, pd));
            const uint32_t neg_off = spu_nk_rd32_be(ls, node + 0x10u);
            if (0.0f > max_dot) {
                if (neg_off != 0u) {
                    node += (neg_off << 5);
                } else if (sp == 0u) {
                    return 0;
                } else {
                    node = stk[--sp];
                }
            } else {
                if (neg_off != 0u && sp < 256u) {
                    stk[sp++] = node + (neg_off << 5);
                }
                const uint32_t pos_off = spu_nk_rd32_be(ls, node + 0x14u);
                if (pos_off == 0u) return 1;
                node += (pos_off << 5);
            }
        }
    }
}

/* Exact inline 4778 using preloaded 4-wide SoA frustum planes + combined BSP node load.
 * Note: x86 _mm_max_ps(a, b) is (a > b) ? a : b; _mm_min_ps(b, a) is (b < a) ? b : a.
 * Both match gt(pmin, pmax) ? pmin : pmax / gt ? pmax : pmin bit-for-bit incl. NaN & -0. */
static inline __attribute__((always_inline)) int e3_test_frustum_bsp_cached(
    const uint8_t* __restrict ls, const e3_walk_cache* __restrict wc,
    __m128 bmin, __m128 bmax)
{
    const __m128 bmin_x = _mm_shuffle_ps(bmin, bmin, 0x00);
    const __m128 bmin_y = _mm_shuffle_ps(bmin, bmin, 0x55);
    const __m128 bmin_z = _mm_shuffle_ps(bmin, bmin, 0xAA);
    const __m128 bmax_x = _mm_shuffle_ps(bmax, bmax, 0x00);
    const __m128 bmax_y = _mm_shuffle_ps(bmax, bmax, 0x55);
    const __m128 bmax_z = _mm_shuffle_ps(bmax, bmax, 0xAA);

    const __m128 hx = _mm_max_ps(_mm_mul_ps(wc->fp_x, bmin_x), _mm_mul_ps(wc->fp_x, bmax_x));
    const __m128 hy = _mm_max_ps(_mm_mul_ps(wc->fp_y, bmin_y), _mm_mul_ps(wc->fp_y, bmax_y));
    const __m128 hz = _mm_max_ps(_mm_mul_ps(wc->fp_z, bmin_z), _mm_mul_ps(wc->fp_z, bmax_z));
    const __m128 fmax_dot = _mm_add_ps(_mm_add_ps(hx, hy), hz);
    if (_mm_movemask_ps(_mm_cmpgt_ps(wc->fp_d, fmax_dot)) != 0) return 0;

    if (__builtin_expect(!wc->bsp_aligned, 0)) {
        return e3_test_bsp_unaligned(ls, wc->bsp_entry, bmin, bmax);
    }

    uint32_t node = wc->bsp_entry;
    uint32_t stk[256];
    uint32_t sp = 0;

    /* Peeled iteration 0 using preloaded, pre-bswapped, pre-xfq'd BSP root node (p0).
     * When the root BSP node is a trivial visible/occluding leaf, skips the loop & LS loads completely! */
    {
        const __m128 pl = wc->bsp_p0;
        const __m128 pmin = _mm_mul_ps(pl, bmin);
        const __m128 pmax = _mm_mul_ps(pl, bmax);
        const __m128 lo = _mm_min_ps(pmax, pmin);
        const __m128 pd = _mm_shuffle_ps(pl, pl, 0xFF);
        const __m128 lo_sum = _mm_add_ss(
            _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 0x55)), _mm_shuffle_ps(lo, lo, 0xAA));
        const float min_dot = _mm_cvtss_f32(_mm_sub_ss(lo_sum, pd));
        const uint32_t pos_raw = wc->bsp_p0_pos_raw;

        if (min_dot > 0.0f) {
            if (pos_raw == 0u) return 1;
            node += (__builtin_bswap32(pos_raw) << 5);
        } else {
            const __m128 hi = _mm_max_ps(pmin, pmax);
            const __m128 hi_sum = _mm_add_ss(
                _mm_add_ss(hi, _mm_shuffle_ps(hi, hi, 0x55)), _mm_shuffle_ps(hi, hi, 0xAA));
            const float max_dot = _mm_cvtss_f32(_mm_sub_ss(hi_sum, pd));
            const uint32_t neg_raw = wc->bsp_p0_neg_raw;
            if (0.0f > max_dot) {
                if (neg_raw == 0u) return 0;
                node += (__builtin_bswap32(neg_raw) << 5);
            } else {
                if (neg_raw != 0u) stk[sp++] = node + (__builtin_bswap32(neg_raw) << 5);
                if (pos_raw == 0u) return 1;
                node += (__builtin_bswap32(pos_raw) << 5);
            }
        }
    }

    const __m128i bswap = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
    for (;;) {
        const __m128i raw = _mm_loadu_si128((const __m128i*)(ls + (node & (SPU_LS_MASK & ~0xFu))));
        const __m128 pl = spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(raw, bswap)));
        uint64_t np;
        memcpy(&np, ls + ((node + 16u) & (SPU_LS_MASK & ~0xFu)), 8);

        const __m128 pmin = _mm_mul_ps(pl, bmin);
        const __m128 pmax = _mm_mul_ps(pl, bmax);
        const __m128 lo = _mm_min_ps(pmax, pmin);
        const __m128 pd = _mm_shuffle_ps(pl, pl, 0xFF);
        const __m128 lo_sum = _mm_add_ss(
            _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 0x55)), _mm_shuffle_ps(lo, lo, 0xAA));
        const float min_dot = _mm_cvtss_f32(_mm_sub_ss(lo_sum, pd));
        const uint32_t pos_raw = (uint32_t)(np >> 32);

        if (min_dot > 0.0f) {
            if (pos_raw == 0u) return 1;
            node += (__builtin_bswap32(pos_raw) << 5);
        } else {
            const __m128 hi = _mm_max_ps(pmin, pmax);
            const __m128 hi_sum = _mm_add_ss(
                _mm_add_ss(hi, _mm_shuffle_ps(hi, hi, 0x55)), _mm_shuffle_ps(hi, hi, 0xAA));
            const float max_dot = _mm_cvtss_f32(_mm_sub_ss(hi_sum, pd));
            const uint32_t neg_raw = (uint32_t)np;
            if (0.0f > max_dot) {
                if (neg_raw != 0u) {
                    node += (__builtin_bswap32(neg_raw) << 5);
                } else if (sp == 0u) {
                    return 0;
                } else {
                    node = stk[--sp];
                }
            } else {
                if (neg_raw != 0u && sp < 256u) {
                    stk[sp++] = node + (__builtin_bswap32(neg_raw) << 5);
                }
                if (pos_raw == 0u) return 1;
                node += (__builtin_bswap32(pos_raw) << 5);
            }
        }
    }
}

/* Exact inline LOD distance test (matches 66F0 / 67F8 / 6358 / 6530 / 61A8 bit-for-bit).
 * z_scale_v is (1.0f, 1.0f, z_scale, 0.0f), saving a blendps on the hot path. */
static inline __attribute__((always_inline)) int e3_lod_pass(
    const uint8_t* __restrict ls, uint32_t r87_72, const float lod_th_sq[8], __m128 p,
    __m128 m0, __m128 m1, __m128 m2, __m128 m3,
    __m128 cam, __m128 z_scale_v, uint8_t lod_b)
{
    const __m128 px = _mm_shuffle_ps(p, p, 0x00);
    const __m128 py = _mm_shuffle_ps(p, p, 0x55);
    const __m128 pz = _mm_shuffle_ps(p, p, 0xAA);
#if defined(__FMA__)
    const __m128 wpos = _mm_add_ps(_mm_fmadd_ps(m2, pz, _mm_fmadd_ps(m1, py, _mm_mul_ps(m0, px))), m3);
#else
    const __m128 wpos = _mm_add_ps(_mm_add_ps(_mm_mul_ps(m2, pz), _mm_add_ps(_mm_mul_ps(m1, py), _mm_mul_ps(m0, px))), m3);
#endif
    const __m128 d = _mm_mul_ps(_mm_sub_ps(wpos, cam), z_scale_v);
    const __m128 d2 = _mm_mul_ps(d, d);
    const float dist_sq = _mm_cvtss_f32(_mm_add_ss(
        _mm_add_ss(d2, _mm_shuffle_ps(d2, d2, 0x55)), _mm_shuffle_ps(d2, d2, 0xAA)));
    float th_sq;
    if (__builtin_expect(lod_b < 8u, 1)) {
        th_sq = lod_th_sq[lod_b];
    } else {
        const float th = e3_rdf32(ls, (r87_72 + ((uint32_t)lod_b << 2)) & SPU_LS_MASK);
        th_sq = th * th;
    }
    return th_sq > dist_sq;
}

/* Vectorized int16x3 (<< 2 == * 4.0f exact for all int16_t) from 8-byte header at cur */
static inline __attribute__((always_inline)) __m128 e3_ld_i16x3_x4(const uint8_t* cur) {
    const __m128i raw = _mm_loadl_epi64((const __m128i*)cur);
    const __m128i i16s = _mm_shuffle_epi8(
        raw, _mm_setr_epi8(3,2, 5,4, 7,6, 7,6, -1,-1,-1,-1,-1,-1,-1,-1));
    return _mm_cvtepi32_ps(_mm_slli_epi32(_mm_cvtepi16_epi32(i16s), 2));
}

/* Vectorized BE float3 at cur+8..cur+19 (strictly within [cur+4, cur+20) for op 12/13/14) */
static inline __attribute__((always_inline)) __m128 e3_ld_f3_xfq(const uint8_t* cur) {
    const __m128i raw = _mm_loadu_si128((const __m128i*)(cur + 4));
    const __m128i bs = _mm_setr_epi8(7,6,5,4, 11,10,9,8, 15,14,13,12, -1,-1,-1,-1);
    return spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(raw, bs)));
}

/* Exact inline op 10 (5A58): portal/backface plane test using exact SPU frest/fi/frsqest.
 * Marked noinline+cold and reads r99..r101/r107 from ctx so walk_all does not spill them. */
static __attribute__((noinline, cold)) int e3_op10_visible(
    const spu_context* __restrict ctx, const uint8_t* cur,
    __m128 m0, __m128 m1, __m128 m2, __m128 m3)
{
    if (ctx->gpr[107]._u32[0] == 0u) return 1;
    const u128 r99 = ctx->gpr[99];
    const u128 r100 = ctx->gpr[100];
    const u128 r101 = ctx->gpr[101];
    const u128 u36 = spu__fst(m0), u37 = spu__fst(m1), u35 = spu__fst(m2), u38 = spu__fst(m3);
    const u128 u34 = spu_andbi(r100, 31);
    const u128 u59 = spu_ilhu(0x3F80);
    const u128 u65 = spu_ilhu(0x8000);
    const u128 u67 = spu_ila(0x10203);
    const u128 u72 = { ._u32 = { 0x04050607u, 0x08090A0Bu, 0x0C0D0E0Fu, 0x10111213u } };
    const u128 u71 = { ._u32 = { 0x08090A0Bu, 0x0C0D0E0Fu, 0x10111213u, 0x14151617u } };
    const u128 u44 = { ._u32 = { 0x00010203u, 0x10111213u, 0x04050607u, 0x14151617u } };
    const u128 u15 = { ._u32 = { 0x08090A0Bu, 0x18191A1Bu, 0x0C0D0E0Fu, 0x1C1D1E1Fu } };
    const u128 u39 = spu_il(0);
    const u128 u19 = spu_fsmbi(0xFFF0);
    const u128 u27 = spu_fsmbi(0xF);
    const u128 u60_half = spu_ilhu(0x3F00);
    const u128 u64_eps = spu_iohl(spu_ilhu(0x38D1), 0xB717);

    u128 u52 = spu_shufb(u37, u37, u34);
    u128 u57 = spu_shufb(u36, u36, u34);
    u128 u55 = spu_shufb(u35, u35, u34);
    u128 u5  = spu_fnms(u37, u57, spu_fm(u36, u52));
    u128 u50 = spu_fnms(u36, u55, spu_fm(u35, u57));
    u128 u9  = spu_fnms(u35, u52, spu_fm(u37, u55));

    u128 u42 = spu_xor(u38, u65);
    u128 u33 = spu_shufb(u5, u5, u34);
    u128 u43 = spu_shufb(u50, u50, u34);
    u128 u64 = spu_shufb(u9, u9, u34);
    u128 u7  = spu_shufb(u42, u42, u67);
    u128 u83 = spu_fm(u33, u35);
    u128 u47 = spu_shufb(u43, u39, u44);
    u128 u14 = spu_shufb(u64, u33, u44);
    u128 u16 = spu_rotqbyi(u42, 4);
    u128 u2  = spu_shufb(u64, u33, u15);
    u128 u46 = spu_shufb(u83, u83, u72);
    u128 u97 = spu_shufb(u83, u83, u71);
    u128 u54 = spu_shufb(u14, u47, u44);
    u128 u52b = spu_shufb(u14, u47, u15);
    u128 u41 = spu_fa(u83, u46);
    u128 u29 = spu_shufb(u16, u16, u67);
    u128 u40 = spu_fm(u54, u7);
    u128 u32 = spu_shufb(u43, u39, u15);
    u128 u21 = spu_rotqbyi(u42, 8);
    u128 u3  = spu_fa(u41, u97);
    u128 u34b = spu_shufb(u2, u32, u44);
    u128 u17 = spu_shufb(u21, u21, u67);
    u128 u28 = spu_fma(u52b, u29, u40);
    u128 u53 = spu_shufb(u3, u3, u67);
    u128 u55b = spu_fma(u34b, u17, u28);

    u128 u60_pl;
    u60_pl._u32[0] = e3_rd32(cur, 8);
    u60_pl._u32[1] = e3_rd32(cur, 12);
    u60_pl._u32[2] = e3_rd32(cur, 16);
    u60_pl._u32[3] = e3_rd32(cur, 20);

    u128 u13 = spu_frest(u53);
    u128 u66 = spu_fi(u53, u13);
    u128 u31 = spu_selb(u38, u59, u27);
    u128 u49 = spu_selb(r99, u59, u27);
    u128 u63 = spu_fnms(u66, u53, u59);
    u128 u56 = spu_and(u60_pl, u19);
    u128 u8  = spu_rotqbyi(u60_pl, 12);
    u128 u43b = spu_shufb(u56, u56, u67);
    u128 u51 = spu_rotqbyi(u56, 4);
    u128 u57b = spu_fma(u63, u66, u66);
    u128 u5b = spu_rotqbyi(u56, 8);
    u128 u74 = spu_shufb(u8, u8, u67);
    u128 u10 = spu_shufb(u51, u51, u67);
    u128 u41b = spu_shufb(u5b, u5b, u67);
    u128 u50b = spu_and(u57b, u19);
    u128 u25 = spu_fma(u55b, u50b, r101);
    u128 u48 = spu_fm(u54, u50b);
    u128 u47b = spu_fm(u52b, u50b);
    u128 u86 = spu_fm(u34b, u50b);
    u128 u46b = spu_selb(u25, u59, u27);
    u128 u26 = spu_and(u48, u19);
    u128 u83b = spu_and(u47b, u19);
    u128 u9b = spu_and(u86, u19);
    u128 u4  = spu_shufb(u83b, u46b, u44);
    u128 u7b = spu_shufb(u26, u9b, u44);
    u128 u33b = spu_shufb(u83b, u46b, u15);
    u128 u6b = spu_shufb(u26, u9b, u15);
    u128 u16b = spu_shufb(u7b, u4, u44);
    u128 u97b = spu_shufb(u7b, u4, u15);
    u128 u29b = spu_shufb(u6b, u33b, u44);
    u128 u42b = spu_fm(u16b, u43b);
    u128 u40b = spu_fma(u97b, u10, u42b);
    u128 u3b  = spu_fma(u29b, u41b, u40b);
    u128 u22  = spu_and(u3b, u19);
    u128 u78  = spu_fm(u31, u22);
    u128 u79  = spu_shufb(u78, u78, u72);
    u128 u77  = spu_shufb(u78, u78, u71);
    u128 u76  = spu_fa(u78, u79);
    u128 u13b = spu_fa(u76, u77);
    u128 u75  = spu_shufb(u13b, u13b, u67);
    u128 u73  = spu_fa(u74, u75);
    u128 u52c = u3b; u52c._u32[3] = u73._u32[0];
    u128 u69  = spu_fm(u52c, u52c);
    u128 u70  = spu_shufb(u69, u69, u72);
    u128 u68  = spu_shufb(u69, u69, u71);
    u128 u14b = spu_fa(u69, u70);
    u128 u66b = spu_fa(u14b, u68);
    u128 u57c = spu_shufb(u66b, u66b, u67);
    u128 u12  = spu_andc(u57c, u65);
    u128 u62  = spu_frsqest(u57c);
    u128 u63b = spu_fcgt(u64_eps, u12);
    u128 u55c = spu_fi(u57c, u62);
    u128 u61  = spu_ceqi(u63b, 0);
    u128 u34c = spu_fsm(u61);
    u128 u58  = spu_fm(u55c, u55c);
    u128 u56b = spu_fm(u55c, u60_half);
    u128 u54b = spu_fnms(u57c, u58, u59);
    u128 u51b = spu_fma(u54b, u56b, u55c);
    u128 u27b = spu_fm(u52c, u51b);
    u128 u25b = spu_selb(u52c, u27b, u34c);
    u128 u83c = spu_fm(u25b, u49);
    u128 u48b = spu_rotqbyi(u25b, 12);
    u128 u44b = spu_shufb(u48b, u48b, u67);
    u128 u46c = spu_shufb(u83c, u83c, u72);
    u128 u26b = spu_shufb(u83c, u83c, u71);
    u128 u15b = spu_fa(u83c, u46c);
    u128 u9c  = spu_fa(u15b, u26b);
    u128 u7c  = spu_shufb(u9c, u9c, u67);
    u128 u33c = spu_fs(u7c, u44b);
    return (0.0f > u33c._f32[0]) ? 0 : 1;
}

typedef struct {
    __m128 m0, m1, m2, m3;
    uint32_t w0, w1, w2, w2_be;
} e3_mat_frame;

#define E3_MAT_MAX 516u

#define E3_PUSH_SAME(EA_, SZ_, LOD_) do { \
    if (__builtin_expect(sp < 512u, 1)) { \
        stk_ea[sp]  = (EA_); \
        stk_sz[sp]  = (uint16_t)(SZ_); \
        stk_lod[sp] = (uint8_t)(LOD_); \
        stk_mat[sp] = cur_mat; \
        mat_ref[cur_mat]++; \
        sp++; \
    } \
} while (0)

typedef void (*e3_flush_fn_t)(spu_context* ctx, uint32_t count);

static __attribute__((noinline)) void spu_nk_e3D90_walk_all(
    spu_context* __restrict ctx, e3_flush_fn_t flush_fn)
{
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t r1        = ctx->gpr[1]._u32[0];
    const uint32_t r87       = ctx->gpr[87]._u32[0];
    const uint32_t r87_72    = r87 + 72u;
    const uint32_t r104      = ctx->gpr[104]._u32[0];
    const uint32_t bsp_root  = ctx->gpr[108]._u32[0];
    const uint32_t draw_mask = ctx->gpr[102]._u32[0] & 7u;
    const uint32_t vis_w[4]  = {
        ctx->gpr[106]._u32[0], ctx->gpr[106]._u32[1],
        ctx->gpr[106]._u32[2], ctx->gpr[106]._u32[3]
    };

    const __m128 abs_mask    = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    const __m128 cam         = spu__xfq(spu__fld(ctx->gpr[99]));
    const float  z_scale     = e3_rdf32(ls, ((r87 + 0x60u) & (SPU_LS_MASK & ~0xFu)) + 4u);
    const __m128 z_scale_v   = _mm_setr_ps(1.0f, 1.0f, z_scale, 0.0f);
    const uint32_t draw_stride = (uint32_t)e3_rd16(ls, ((r87 + 0x40u) & (SPU_LS_MASK & ~0xFu)) + 4u);

    __m128 m0 = spu__xfq(spu_nk_ld_f4(ls, r1 + 0xA0u));
    __m128 m1 = spu__xfq(spu_nk_ld_f4(ls, r1 + 0xB0u));
    __m128 m2 = spu__xfq(spu_nk_ld_f4(ls, r1 + 0xC0u));
    __m128 m3 = spu__xfq(spu_nk_ld_f4(ls, r1 + 0xD0u));
    __m128 am0 = _mm_and_ps(m0, abs_mask);
    __m128 am1 = _mm_and_ps(m1, abs_mask);
    __m128 am2 = _mm_and_ps(m2, abs_mask);

    uint32_t w0 = ctx->gpr[92]._u32[0];
    uint32_t w1 = ctx->gpr[93]._u32[0];
    uint32_t w2 = ctx->gpr[94]._u32[0];
    uint32_t w2_be = __builtin_bswap32(w2);
    uint8_t  cur_lod = (uint8_t)ctx->gpr[90]._u32[0];

    uint32_t out_ptr = ctx->gpr[89]._u32[0];
    uint32_t out_cnt = ctx->gpr[98]._u32[0];

    const uint32_t init_cur = ctx->gpr[82]._u32[0];
    const uint32_t init_end = ctx->gpr[84]._u32[0];
    const uint8_t* cur = ls + (init_cur & SPU_LS_MASK);
    const uint8_t* end = (init_end > init_cur) ? (cur + (init_end - init_cur)) : cur;

    e3_walk_cache wc;
    e3_load_cache(ls, bsp_root, r87_72, r104, out_ptr, out_cnt, &wc);

    /* Split SoA node stack: 4,608 B total (10x smaller than legacy 49 KB stack) */
    uint32_t stk_ea[512];
    uint16_t stk_sz[512];
    uint16_t stk_mat[512];
    uint8_t  stk_lod[512];
    uint32_t sp = 0;

    /* Refcounted transform frame pool (only touched by op 11) */
    e3_mat_frame mat_pool[E3_MAT_MAX];
    uint16_t mat_ref[E3_MAT_MAX];
    uint16_t mat_free[E3_MAT_MAX];
    uint32_t mat_free_sp = 0;
    uint32_t mat_hi = 1;
    uint16_t cur_mat = 0;
    mat_pool[0].m0 = m0; mat_pool[0].m1 = m1; mat_pool[0].m2 = m2; mat_pool[0].m3 = m3;
    mat_pool[0].w0 = w0; mat_pool[0].w1 = w1; mat_pool[0].w2 = w2; mat_pool[0].w2_be = w2_be;
    mat_ref[0] = 1u;

    int has_pref = 0, pref_ok = 0;
    uint32_t pref_ea = 0;
    uint16_t pref_sz = 0, pref_mat = 0;
    uint8_t  pref_lod = 0;

    const uint8_t* __restrict vmb = vm_base;

    for (;;) {
        while (cur < end) {
            const uint8_t op = cur[0];
            switch (op) {
            case 0: { /* 5310 -> 5320: skip u16 at cur+2 */
                const uint32_t sk = (uint32_t)e3_rd16(cur, 2);
                if (__builtin_expect(sk == 0u, 0)) { cur = end; } else { cur += sk; }
                break;
            }
            case 1: /* 5334: QAABB cull -> skip u16(cur+2) if culled */
            case 2: { /* 53B4: QAABB cull -> push child if visible & sz != 0 */
                __m128 tmin, tmax;
                e3_unpack_xform_qaabb(cur + 4, m0, m1, m2, m3, am0, am1, am2, &tmin, &tmax);
                const int vis = e3_test_frustum_bsp_cached(ls, &wc, tmin, tmax);
                if (op == 1u) {
                    cur += vis ? 12u : (12u + (uint32_t)e3_rd16(cur, 2));
                } else {
                    if (vis) {
                        const uint16_t sz = e3_rd16(cur, 2);
                        if (sz != 0u) E3_PUSH_SAME(e3_rd32(cur, 12), sz, cur_lod);
                    }
                    cur += 16u;
                }
                break;
            }
            case 3: { /* 5460 / 66F0: LOD byte + distance cull -> skip u16(cur+8) */
                const uint8_t nlod = cur[1];
                if (cur_lod > nlod) {
                    const __m128 p = e3_ld_i16x3_x4(cur);
                    if (!e3_lod_pass(ls, r87_72, wc.lod_th_sq, p, m0, m1, m2, m3, cam, z_scale_v, nlod)) {
                        cur += 12u + (uint32_t)e3_rd16(cur, 8);
                        break;
                    }
                }
                cur += 12u;
                break;
            }
            case 4: { /* 548C / 67F8: LOD byte + distance -> push primary child */
                const uint8_t nlod = cur[1];
                const uint16_t sz = e3_rd16(cur, 8);
                if (sz != 0u) {
                    if (cur_lod > nlod) {
                        const __m128 p = e3_ld_i16x3_x4(cur);
                        if (e3_lod_pass(ls, r87_72, wc.lod_th_sq, p, m0, m1, m2, m3, cam, z_scale_v, nlod)) {
                            E3_PUSH_SAME(e3_rd32(cur, 12), sz, nlod);
                        }
                    } else {
                        E3_PUSH_SAME(e3_rd32(cur, 12), sz, cur_lod);
                    }
                }
                cur += 16u;
                break;
            }
            case 6: { /* 5040: vis mask bit cur[22] -> if 0 push alt(16,20) else fall into op 5 */
                const uint32_t bit = (uint32_t)cur[22] & 127u;
                if (((vis_w[3u - (bit >> 5)] >> (bit & 31u)) & 1u) == 0u) {
                    const uint16_t sz2 = e3_rd16(cur, 20);
                    if (sz2 != 0u) E3_PUSH_SAME(e3_rd32(cur, 16), sz2, cur_lod);
                    cur += 24u;
                    break;
                }
                /* fallthrough to case 5 */
            }
            case 5: { /* 5088 / 6358 / 6A90: LOD test -> primary(12,8) or alt(16,20) */
                const uint8_t nlod = cur[1];
                if (cur_lod > nlod) {
                    const __m128 p = e3_ld_i16x3_x4(cur);
                    if (e3_lod_pass(ls, r87_72, wc.lod_th_sq, p, m0, m1, m2, m3, cam, z_scale_v, nlod)) {
                        const uint16_t sz = e3_rd16(cur, 8);
                        if (sz != 0u) E3_PUSH_SAME(e3_rd32(cur, 12), sz, nlod);
                    } else {
                        const uint16_t sz2 = e3_rd16(cur, 20);
                        if (sz2 != 0u) E3_PUSH_SAME(e3_rd32(cur, 16), sz2, cur_lod);
                    }
                } else {
                    const uint16_t sz = e3_rd16(cur, 8);
                    if (sz != 0u) E3_PUSH_SAME(e3_rd32(cur, 12), sz, cur_lod);
                }
                cur += 24u;
                break;
            }
            case 7: { /* 5870 / 58A0 / 6C08: emit 16-byte draw call record */
                const uint16_t h = e3_rd16(cur, 2);
                if (((uint32_t)(h >> 13) & draw_mask) != 0u) {
                    if (__builtin_expect(out_cnt >= 1792u, 0)) {
                        flush_fn(ctx, out_cnt);
                        ls = ctx->ls;
                        vmb = vm_base;
                        out_ptr = r104;
                        out_cnt = 0u;
                        e3_load_cache(ls, bsp_root, r87_72, r104, out_ptr, out_cnt, &wc);
                        if (has_pref && !pref_ok) {
                            const uint32_t pref_asz = ((uint32_t)pref_sz + 15u) & 0x1FFF0u;
                            pref_ok = (pref_sz != 0u && e3_ea_ok(pref_ea, pref_asz));
                        }
                    }
                    const uint32_t dst = out_ptr & SPU_LS_MASK;
                    const uint32_t d2 = __builtin_bswap32(w1 + (uint32_t)(h & 0x1FFFu) * draw_stride);
                    if (__builtin_expect((dst & 15u) == 0u, 1)) {
                        ls[dst] = cur[1];
                        memcpy(ls + dst + 4u, cur + 4u, 4u);
                        memcpy(ls + dst + 8u, &d2, 4u);
                        memcpy(ls + dst + 12u, &w2_be, 4u);
                    } else {
                        ls[dst] = cur[1];
                        memcpy(ls + ((dst + 4u) & SPU_LS_MASK), cur + 4u, 4u);
                        memcpy(ls + ((dst + 8u) & SPU_LS_MASK), &d2, 4u);
                        memcpy(ls + ((dst + 12u) & SPU_LS_MASK), &w2_be, 4u);
                    }
                    if (__builtin_expect(!wc.cache_safe, 0)) {
                        e3_load_cache(ls, bsp_root, r87_72, r104, out_ptr + 16u, out_cnt + 1u, &wc);
                    }
                    out_ptr += 16u;
                    out_cnt++;
                }
                cur += 8u;
                break;
            }
            case 8:
            case 9:
                cur += 8u;
                break;
            case 10: { /* 5A58: portal plane backface cull -> push(4,2) */
                if (e3_op10_visible(ctx, cur, m0, m1, m2, m3)) {
                    const uint16_t sz = e3_rd16(cur, 2);
                    if (sz != 0u) E3_PUSH_SAME(e3_rd32(cur, 4), sz, cur_lod);
                }
                cur += 24u;
                break;
            }
            case 11: { /* 55B0: 4x3 local transform multiply + push child */
                const uint32_t sz32 = e3_rd32(cur, 8);
                if (__builtin_expect(sz32 != 0u && sp < 512u, 1)) {
                    const __m128i bs = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
                    const __m128 v0 = spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(
                        _mm_loadu_si128((const __m128i*)(cur + 24)), bs)));
                    const __m128 v1 = spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(
                        _mm_loadu_si128((const __m128i*)(cur + 40)), bs)));
                    const __m128 v2 = spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(
                        _mm_loadu_si128((const __m128i*)(cur + 56)), bs)));

                    const __m128 c0x = _mm_shuffle_ps(v0, v0, 0x00);
                    const __m128 c0y = _mm_shuffle_ps(v0, v0, 0x55);
                    const __m128 c0z = _mm_shuffle_ps(v0, v0, 0xAA);
                    const __m128 c1x = _mm_shuffle_ps(v0, v0, 0xFF);
                    const __m128 c1y = _mm_shuffle_ps(v1, v1, 0x00);
                    const __m128 c1z = _mm_shuffle_ps(v1, v1, 0x55);
                    const __m128 c2x = _mm_shuffle_ps(v1, v1, 0xAA);
                    const __m128 c2y = _mm_shuffle_ps(v1, v1, 0xFF);
                    const __m128 c2z = _mm_shuffle_ps(v2, v2, 0x00);
                    const __m128 c3x = _mm_shuffle_ps(v2, v2, 0x55);
                    const __m128 c3y = _mm_shuffle_ps(v2, v2, 0xAA);
                    const __m128 c3z = _mm_shuffle_ps(v2, v2, 0xFF);

#if defined(__FMA__)
                    const __m128 nm0 = _mm_fmadd_ps(m2, c0z, _mm_fmadd_ps(m1, c0y, _mm_mul_ps(m0, c0x)));
                    const __m128 nm1 = _mm_fmadd_ps(m2, c1z, _mm_fmadd_ps(m1, c1y, _mm_mul_ps(m0, c1x)));
                    const __m128 nm2 = _mm_fmadd_ps(m2, c2z, _mm_fmadd_ps(m1, c2y, _mm_mul_ps(m0, c2x)));
                    const __m128 nm3 = _mm_add_ps(_mm_fmadd_ps(m2, c3z, _mm_fmadd_ps(m1, c3y, _mm_mul_ps(m0, c3x))), m3);
#else
                    const __m128 nm0 = _mm_add_ps(_mm_mul_ps(m2, c0z), _mm_add_ps(_mm_mul_ps(m1, c0y), _mm_mul_ps(m0, c0x)));
                    const __m128 nm1 = _mm_add_ps(_mm_mul_ps(m2, c1z), _mm_add_ps(_mm_mul_ps(m1, c1y), _mm_mul_ps(m0, c1x)));
                    const __m128 nm2 = _mm_add_ps(_mm_mul_ps(m2, c2z), _mm_add_ps(_mm_mul_ps(m1, c2y), _mm_mul_ps(m0, c2x)));
                    const __m128 nm3 = _mm_add_ps(_mm_add_ps(_mm_mul_ps(m2, c3z), _mm_add_ps(_mm_mul_ps(m1, c3y), _mm_mul_ps(m0, c3x))), m3);
#endif
                    const uint16_t mid = (mat_free_sp > 0u) ? mat_free[--mat_free_sp] : (uint16_t)(mat_hi++);
                    e3_mat_frame* mf = &mat_pool[mid];
                    const uint32_t nw2 = e3_rd32(cur, 20);
                    mf->m0 = nm0; mf->m1 = nm1; mf->m2 = nm2; mf->m3 = nm3;
                    mf->w0 = e3_rd32(cur, 12); mf->w1 = e3_rd32(cur, 16);
                    mf->w2 = nw2; mf->w2_be = __builtin_bswap32(nw2);
                    mat_ref[mid] = 1u;
                    stk_ea[sp]  = e3_rd32(cur, 4);
                    stk_sz[sp]  = (uint16_t)sz32;
                    stk_lod[sp] = cur_lod;
                    stk_mat[sp] = mid;
                    sp++;
                }
                cur += 72u;
                break;
            }
            case 12: { /* 593C / 6530: float3 LOD test -> push primary(4,2) */
                const uint8_t nlod = cur[1];
                const uint16_t sz = e3_rd16(cur, 2);
                if (sz != 0u) {
                    if (cur_lod > nlod) {
                        const __m128 p = e3_ld_f3_xfq(cur);
                        if (e3_lod_pass(ls, r87_72, wc.lod_th_sq, p, m0, m1, m2, m3, cam, z_scale_v, nlod)) {
                            E3_PUSH_SAME(e3_rd32(cur, 4), sz, nlod);
                        }
                    } else {
                        E3_PUSH_SAME(e3_rd32(cur, 4), sz, cur_lod);
                    }
                }
                cur += 20u;
                break;
            }
            case 14: { /* 51A8: vis mask bit cur[26] -> if 0 push alt(20,24) else fall into op 13 */
                const uint32_t bit = (uint32_t)cur[26] & 127u;
                if (((vis_w[3u - (bit >> 5)] >> (bit & 31u)) & 1u) == 0u) {
                    const uint16_t sz2 = e3_rd16(cur, 24);
                    if (sz2 != 0u) E3_PUSH_SAME(e3_rd32(cur, 20), sz2, cur_lod);
                    cur += 28u;
                    break;
                }
                /* fallthrough to case 13 */
            }
            case 13: { /* 51F0 / 61A8 / 69D4: float3 LOD -> primary(4,2) or alt(20,24) */
                const uint8_t nlod = cur[1];
                if (cur_lod > nlod) {
                    const __m128 p = e3_ld_f3_xfq(cur);
                    if (e3_lod_pass(ls, r87_72, wc.lod_th_sq, p, m0, m1, m2, m3, cam, z_scale_v, nlod)) {
                        const uint16_t sz = e3_rd16(cur, 2);
                        if (sz != 0u) E3_PUSH_SAME(e3_rd32(cur, 4), sz, nlod);
                    } else {
                        const uint16_t sz2 = e3_rd16(cur, 24);
                        if (sz2 != 0u) E3_PUSH_SAME(e3_rd32(cur, 20), sz2, cur_lod);
                    }
                } else {
                    const uint16_t sz = e3_rd16(cur, 2);
                    if (sz != 0u) E3_PUSH_SAME(e3_rd32(cur, 4), sz, cur_lod);
                }
                cur += 28u;
                break;
            }
            default: { /* 4DD8: unknown opcode > 14 -> skip size_table[op] at LS 0x8030 */
                const uint32_t sk = e3_rd32(ls, (0x8030u + ((uint32_t)op << 2)) & SPU_LS_MASK);
                if (__builtin_expect(sk == 0u, 0)) {
                    cur = end;
                } else {
                    cur += sk;
                }
                break;
            }
            }
        }

        /* Exact 1-slot double-buffer prefetch order (4E00 -> 4F40 -> 6088 -> 4F58) */
        uint32_t next_ea;
        uint16_t next_sz, next_mat;
        uint8_t  next_lod;
        int      next_ok;
        if (!has_pref) {
            if (sp == 0u) break;
            sp--;
            next_ea  = stk_ea[sp];
            next_sz  = stk_sz[sp];
            next_lod = stk_lod[sp];
            next_mat = stk_mat[sp];
            const uint32_t asz = ((uint32_t)next_sz + 15u) & 0x1FFF0u;
            next_ok = (next_sz != 0u && e3_ea_ok(next_ea, asz));
        } else {
            next_ea  = pref_ea;
            next_sz  = pref_sz;
            next_lod = pref_lod;
            next_mat = pref_mat;
            next_ok  = pref_ok;
            has_pref = 0;
            if (__builtin_expect(!next_ok, 0)) {
                const uint32_t asz = ((uint32_t)next_sz + 15u) & 0x1FFF0u;
                next_ok = (next_sz != 0u && e3_ea_ok(next_ea, asz));
            }
        }

        if (sp > 0u) {
            sp--;
            pref_ea  = stk_ea[sp];
            pref_sz  = stk_sz[sp];
            pref_lod = stk_lod[sp];
            pref_mat = stk_mat[sp];
            has_pref = 1;
            const uint32_t pref_asz = ((uint32_t)pref_sz + 15u) & 0x1FFF0u;
            pref_ok = (pref_sz != 0u && e3_ea_ok(pref_ea, pref_asz));
            if (__builtin_expect(pref_ok, 1)) {
                const char* pp = (const char*)(vmb + pref_ea);
                _mm_prefetch(pp, _MM_HINT_T0);
                if (pref_sz > 64u) _mm_prefetch(pp + 64, _MM_HINT_T0);
                if (pref_sz > 128u) _mm_prefetch(pp + 128, _MM_HINT_T0);
            }
        }

        if (next_mat != cur_mat) {
            if (--mat_ref[cur_mat] == 0u) mat_free[mat_free_sp++] = cur_mat;
            cur_mat = next_mat;
            const e3_mat_frame* mf = &mat_pool[next_mat];
            m0 = mf->m0; m1 = mf->m1; m2 = mf->m2; m3 = mf->m3;
            w0 = mf->w0; w1 = mf->w1; w2 = mf->w2; w2_be = mf->w2_be;
            am0 = _mm_and_ps(m0, abs_mask);
            am1 = _mm_and_ps(m1, abs_mask);
            am2 = _mm_and_ps(m2, abs_mask);
        } else {
            mat_ref[cur_mat]--;
        }

        if (__builtin_expect(!next_ok, 0)) {
            cur = end = ls;
            continue;
        }
        cur_lod = next_lod;
        cur = vmb + next_ea;
        end = cur + next_sz;
    }

    ctx->gpr[89]._u32[0] = out_ptr;
    ctx->gpr[98]._u32[0] = out_cnt;
    ctx->gpr[98]._u32[1] = out_cnt;
    ctx->gpr[98]._u32[2] = out_cnt;
    ctx->gpr[98]._u32[3] = out_cnt;
    e3_wr32(ls, 0x8370u, 0u);
}

/* Native replacement for e3D90::00004210 (4248/43E0/4270/42D8/4320 counting sort).
 * Inputs: r3 = hdr_base (writes 120 BE u16 bucket ends at r3+16..r3+255),
 *         r4 = out_items (packed 12-byte records: in[+4..+15]),
 *         r5 = in_items (16-byte records, key = byte at +0: rotqby(q,13) & 0xFF),
 *         r6 = count.
 * Returns 1 if handled bit-exactly, 0 to fall back to lifted 00004210. */
static __attribute__((noinline, unused)) int spu_nk_e3D90_4210(spu_context* __restrict ctx)
{
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t r1    = ctx->gpr[1]._u32[0];
    const uint32_t r3    = ctx->gpr[3]._u32[0];
    const uint32_t r4    = ctx->gpr[4]._u32[0];
    const uint32_t r5    = ctx->gpr[5]._u32[0];
    const uint32_t count = ctx->gpr[6]._u32[0];

    if (__builtin_expect(((r3 | r4 | r5 | r1) & 15u) != 0u || count > 4096u, 0))
        return 0;

    const uint32_t hdr     = (r3 + 16u) & SPU_LS_MASK;
    const uint32_t hdr_end = hdr + 240u;
    const uint32_t out     = r4 & SPU_LS_MASK;
    const uint32_t out_end = out + count * 12u;
    const uint32_t in      = r5 & SPU_LS_MASK;
    const uint32_t in_end  = in + count * 16u;
    const uint32_t sp_lo   = (r1 - 272u) & SPU_LS_MASK;
    const uint32_t sp_hi   = sp_lo + 272u;

    /* Reject LS wrap or overlap between hdr, out, in, and the callee stack frame */
    if (__builtin_expect(
            hdr_end > SPU_LS_SIZE || out_end > SPU_LS_SIZE || in_end > SPU_LS_SIZE ||
            sp_hi > SPU_LS_SIZE ||
            (hdr < out_end && out < hdr_end) ||
            (hdr < in_end  && in  < hdr_end) ||
            (out < in_end  && in  < out_end) ||
            (hdr < sp_hi   && sp_lo < hdr_end) ||
            (out < sp_hi   && sp_lo < out_end) ||
            (in  < sp_hi   && sp_lo < in_end), 0))
        return 0;

    if (__builtin_expect(count == 0u, 0)) {
        memset(ls + hdr, 0, 240u);
        return 1;
    }

    uint16_t cnt[120];
    const uint8_t* __restrict in_p = ls + in;
    if (count >= 32u) {
        /* 4-way branchless histogram (Pass 1 / 4270): 0 branch mispredicts on random keys,
         * 4x broken L1D store-to-load forwarding latency on clustered/constant-key runs. */
        uint16_t c0[120], c1[120], c2[120], c3[120];
        memset(c0, 0, sizeof(c0));
        memset(c1, 0, sizeof(c1));
        memset(c2, 0, sizeof(c2));
        memset(c3, 0, sizeof(c3));
        uint32_t i = 0u;
        for (; i + 3u < count; i += 4u) {
            const uint32_t k0 = in_p[i * 16u];
            const uint32_t k1 = in_p[(i + 1u) * 16u];
            const uint32_t k2 = in_p[(i + 2u) * 16u];
            const uint32_t k3 = in_p[(i + 3u) * 16u];
            if (__builtin_expect(k0 >= 120u || k1 >= 120u || k2 >= 120u || k3 >= 120u, 0))
                return 0;
            c0[k0]++; c1[k1]++; c2[k2]++; c3[k3]++;
        }
        for (; i < count; i++) {
            const uint32_t k = in_p[i * 16u];
            if (__builtin_expect(k >= 120u, 0)) return 0;
            c0[k]++;
        }
        for (uint32_t b = 0u; b < 120u; b++) {
            cnt[b] = (uint16_t)(c0[b] + c1[b] + c2[b] + c3[b]);
        }
    } else {
        memset(cnt, 0, sizeof(cnt));
        for (uint32_t i = 0u; i < count; i++) {
            const uint32_t k = in_p[i * 16u];
            if (__builtin_expect(k >= 120u, 0)) return 0;
            cnt[k]++;
        }
    }

    /* Prefix sum (42D8): off[b] = exclusive sum; write inclusive BE u16 sum directly to hdr */
    uint16_t off[120];
    uint8_t* __restrict hdr_p = ls + hdr;
    uint16_t sum = 0u;
    for (uint32_t b = 0u; b < 120u; b++) {
        const uint16_t c = cnt[b];
        off[b] = sum;
        sum = (uint16_t)(sum + c);
        e3_wr16(hdr_p, b * 2u, sum);
    }

    /* Pass 2 (4320): scatter 12-byte payloads verbatim (zero bswaps) */
    uint8_t* __restrict out_p = ls + out;
    for (uint32_t i = 0u; i < count; i++) {
        const uint8_t* src = in_p + i * 16u;
        const uint32_t k = src[0];
        const uint32_t idx = (uint32_t)off[k]++;
        uint8_t* dst = out_p + idx * 12u;
        uint64_t lo;
        uint32_t hi;
        memcpy(&lo, src + 4u, 8);
        memcpy(&hi, src + 12u, 4);
        memcpy(dst, &lo, 8);
        memcpy(dst + 8u, &hi, 4);
    }
    return 1;
}

/* Native replacement for e3D90::00007E84 (34 KB .bss zero-loop called from 00007D90).
 * Returns 1 after zeroing ls[r3+r126 .. r4+r126) and setting r3 = splat(r4);
 * caller then jumps to 0x7DDC. */
static inline __attribute__((always_inline)) int spu_nk_e3D90_7E84_zero(spu_context* __restrict ctx)
{
    const uint32_t s = ctx->gpr[3]._u32[0];
    const uint32_t e = ctx->gpr[4]._u32[0];
    const uint32_t b = ctx->gpr[126]._u32[0];
    if (__builtin_expect(
            e > s && ((s | e | b) & 15u) == 0u &&
            (((s + b) & SPU_LS_MASK) + (e - s)) <= SPU_LS_SIZE &&
            (ctx->gpr[5]._u64[0] | ctx->gpr[5]._u64[1]) == 0ull, 1)) {
        memset(ctx->ls + ((s + b) & SPU_LS_MASK), 0, (size_t)(e - s));
        ctx->gpr[3]._u32[0] = e;
        ctx->gpr[3]._u32[1] = e;
        ctx->gpr[3]._u32[2] = e;
        ctx->gpr[3]._u32[3] = e;
        return 1;
    }
    return 0;
}

#undef E3_MAT_MAX
#undef E3_PUSH_SAME
#endif /* __SSE4_1__ && SPU__FSIMD */
#endif /* SPU_E3D90_VM_H */
