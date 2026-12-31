/* spu_e3D90_vm.h -- Wave 33: 100% cross-vendor portable (SSE4.1/AVX2/FMA3), bit-exact
 * native scene-graph bytecode VM + counting-sort + BSS-zero accelerators for
 * jobmod_50f371dc382d_e3D90 (w0/w5/w6/w7/w8/w9/w10 world culling).
 *
 * Wave 33 optimizations over Wave 31:
 *   1. Fused e3_qaabb_vis_cached: pshufb + sra/srl(24-sh) QAABB unpack (drops psrldq +
 *      pmovsxbd/zxbd) + branchless blendvps p/n-vertex frustum & BSP tests guarded by
 *      per-frame mat_fin (|m0..m3| < 2^89) && (sh_c | sh_e) <= 15u (saves 3 mulps + 3 maxps
 *      & 3c latency per frustum test and 2 mulps + minps/maxps per BSP node).
 *   2. Pre-bswapped BSP root offsets (bsp_p0_neg_off / bsp_p0_pos_off) + leaf-first push
 *      skip in BSP traversal.
 *   3. 128-byte e3_mat_frame (16B-aligned to avoid frame-pointer theft; removed dead
 *      w0/w2; parallel 8B mat_w with direct BE w2_be copy; Wave 53C caches am0..am2 +
 *      mat_fin) + register-cached cur_mat_ref
 *      (eliminates mat_ref RMW on non-op11 push/pop and duplicate cur_mat register) +
 *      64-bit vis_lo/vis_hi mask pair (eliminates stack vis_w[4] lookup in op 6/14).
 *   4. Split op 1/2 (drops dynamic op==1 branch mispredict; skips QAABB/frustum/BSP on
 *      op 2 when sz==0), pshufb+srai14 e3_ld_i16x3_x4 (drops pmovsxwd), and tight op 7
 *      draw-run fast loop (mask test before bswap, coalesced 8B tail store, deferred
 *      out_ptr update, zero dispatch per run, zero vzeroupper in walk_all).
 *   5. Counting sort spu_nk_e3D90_4210: 32B-aligned 4-way histograms, single-branch
 *      key-range check, AVX2 4-way sum + SSE4.1 SIMD prefix sum & BE byte-swap directly
 *      into off[]/hdr[], and tuned 4-way threshold.
 *
 * Wave 53C surgical optimizations (bit-exact, hardware-neutral):
 *   1. Split aligned deep BSP traversal into ordered (hot, no cold) and unordered
 *      (cold) specializations with child-node prefetch before the plane test.
 *   2. Per-walk 1-entry 64 KiB page cache for single-page e3_ea_ok validation.
 *   3. Cache am0..am2 + mat_fin in each e3_mat_frame on push; pop restores directly.
 *   4. Bounded prefetch of the next command line and draw output slots.
 *
 * Follow-up bit-exact tuning:
 *   1. e3_load_cache: paired 16B vector LOD-threshold loads (wrapped scalar fallback),
 *      16B-aligned lod_th_sq placement, and branchless vectorized cache_safe overlap
 *      validation (empty cur range when rem==0, no per-plane branch chain).
 *   2. QAABB paths: axis-sequential shuffles in unpack/frustum cut XMM live ranges and
 *      register spills; BSP deep-loop child prefetches are branchless.
 *   3. e3_ea_ok_cached: single-page xor test subsumes end>=ea and calls the committed
 *      check directly (no duplicate fast-path predicates).
 *   4. op 7 draw fast/generic paths load the 16-bit control word once and reuse it for
 *      both mask and index; e3D90_4210 uses a pointer-driven stride-16 histogram walk
 *      and AVX2 widened off[] stores; 7E84 uses a vector zero test and splat store.
 *
 * Pass-4 tuning (bit-exact):
 *   Inline the ordered depth>=1 aligned BSP traversal into walk_all, removing
 *   the m0..m3/am0..am2 XMM spill/reload pairs around every hot BSP call; keep
 *   the cold unordered specialization outlined. Move plane_qw from e3_walk_cache
 *   to a local array (shrinks the walk cache from 160B to 128B).
 *
 * Pass-5 tuning (bit-exact):
 *   Narrow cur_mat_ref to uint16_t so Clang no longer SLP-packs it with sp into
 *   one XMM register (removes the xmm5 spill/reload around every QAABB path).
 *   On GCC, pack the xfq limits and finite-matrix threshold into one aligned
 *   constant struct behind an opaque pointer so BSP probes and op11 use direct
 *   memory operands instead of rematerializing movd+vpbroadcastd per call.
 *
 * Pass-6 tuning (bit-exact):
 *   Extend the GCC packed-constant path to op11 transforms, op12/13 float3
 *   loads and e3_load_cache, and replace the struct-field memcpy in op11 with
 *   an explicit raw 32-bit load so GCC no longer emits a __memcpy_chk call and
 *   spills all live matrix XMM registers around it.
 *
 * Pass-7 tuning (bit-exact):
 *   Replace movemask+test on the hot frustum-plane and finite-matrix any-lane
 *   predicates with SSE4.1 ptest tests (identical predicate, fewer uops).
 *
 * Pass-8 tuning (bit-exact):
 *   Consolidate the three peeled-root deep BSP entry calls into one shared
 *   inlined traversal per QAABB path, removing ~250-300 instructions of
 *   duplicated walk_all code and pressure on L1i/spill slots.
 *
 * Preserves the exact 1-slot double-buffer prefetch visitation order and exact SPU
 * floating-point / rounding semantics (bit-exact under FZ+DAZ+RTZ, RN, RU, and RD).
 */
#ifndef SPU_E3D90_VM_H
#define SPU_E3D90_VM_H

#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD
#include <stdint.h>
#include <string.h>
#include <smmintrin.h>
#if defined(__FMA__) || defined(__AVX2__)
#include <immintrin.h>
#endif

extern uint8_t* vm_base;

/* Packed hot constant vectors. On GCC the opaque base pointer lets the BSP
 * probes and op11 finite-matrix check use direct memory operands instead of
 * rematerializing movd+vpbroadcastd splats per call; Clang already keeps the
 * xfq limits in XMM registers across the walk loop, so it keeps the plain
 * spu__xfq path. */
#if defined(__GNUC__) && !defined(__clang__)
typedef struct __attribute__((aligned(16))) {
    uint32_t xfq_lo[4];
    uint32_t xfq_hi[4];
    uint32_t mat_fin_thr[4];
} e3_consts;
static const e3_consts e3_k = {
    { 0xFF7FFFFFu, 0xFF7FFFFFu, 0xFF7FFFFFu, 0xFF7FFFFFu },
    { 0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu },
    { 0x6BFFFFFFu, 0x6BFFFFFFu, 0x6BFFFFFFu, 0x6BFFFFFFu },
};
static inline __attribute__((always_inline)) const e3_consts* e3_kp(void) {
    const e3_consts* p = &e3_k;
    __asm__("" : "+r"(p));
    return p;
}
static inline __attribute__((always_inline)) __m128 e3_xfq_k(__m128 v, const e3_consts* k) {
#if defined(SPU_XFLOAT_RUNTIME)
    (void)k;
    return spu__xfq(v);
#else
    __m128i x = _mm_castps_si128(v);
    x = _mm_min_epu32(x, _mm_load_si128((const __m128i*)k->xfq_lo));
    x = _mm_min_epi32(x, _mm_load_si128((const __m128i*)k->xfq_hi));
    return _mm_castsi128_ps(x);
#endif
}
#else
typedef struct e3_consts { int unused; } e3_consts;
static inline __attribute__((always_inline)) const e3_consts* e3_kp(void) {
    return (const e3_consts*)0;
}
static inline __attribute__((always_inline)) __m128 e3_xfq_k(__m128 v, const e3_consts* k) {
    (void)k;
    return spu__xfq(v);
}
#endif

#ifndef SPU_E3D90_VM_TEST_HOST
#include "spu_dma.h"
static inline __attribute__((always_inline)) int e3_ea_ok(uint32_t ea, uint32_t sz) {
    return sz > 0u && sz <= 0x4000u && (ea & 15u) == 0u && mfc_ea_range_committed((uint64_t)ea, sz);
}
static inline __attribute__((always_inline)) int e3_ea_ok_fast(uint32_t ea, uint32_t sz) {
    return sz > 0u && sz <= 0x4000u && (ea & 15u) == 0u;
}
static inline __attribute__((always_inline)) int e3_ea_ok_slow(uint32_t ea, uint32_t sz) {
    return mfc_ea_range_committed((uint64_t)ea, sz);
}
#else
static inline int e3_ea_ok(uint32_t ea, uint32_t sz) {
    (void)ea; return vm_base != NULL && sz > 0u;
}
static inline __attribute__((always_inline)) int e3_ea_ok_fast(uint32_t ea, uint32_t sz) {
    (void)ea; return sz > 0u;
}
static inline __attribute__((always_inline)) int e3_ea_ok_slow(uint32_t ea, uint32_t sz) {
    (void)ea; (void)sz; return vm_base != NULL;
}
#endif

/* Per-walk 1-entry 64 KiB page cache for e3_ea_ok: a single-page aligned range
 * inside a page already validated as committed skips the bitmap check. Cross-page,
 * wrapping, zero-size, unaligned or oversized ranges fall through to e3_ea_ok and
 * only valid single-page ranges update *cached_pg. */
static inline __attribute__((always_inline)) int e3_ea_ok_cached(
    uint32_t ea, uint32_t sz, uint32_t* cached_pg)
{
    if (!e3_ea_ok_fast(ea, sz)) return 0;
    /* sz <= 0x4000 by e3_ea_ok_fast: a 32-bit end wrap also flips the page
     * bits in (ea ^ end), so the single-page test subsumes end >= ea. */
    const uint32_t end = ea + sz - 1u;
    const uint32_t same_pg = ((ea ^ end) >> 16) == 0u;
    const uint32_t pg = ea >> 16;
    if (__builtin_expect(same_pg && pg == *cached_pg, 1))
        return 1;
    if (!e3_ea_ok_slow(ea, sz)) return 0;
    if (same_pg) *cached_pg = pg;
    return 1;
}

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

static inline __attribute__((always_inline)) uint32_t e3_rd32_raw(const uint8_t* p, uint32_t off) {
    uint32_t v;
    memcpy(&v, p + off, 4);
    return v;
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
 * Returns 1 when bmin/bmax are guaranteed finite with bmin <= bmax (enabling blendvps
 * p/n-vertex selection in frustum & BSP tests), 0 when general maxps/minps must run.
 * When (sh_c | sh_e) <= 15: |fc| <= 2^22, |fe| < 2^23, |fc+-fe| <= 12,550,144 < 2^24,
 * and 2*|fc| <= 2^23 < 2^24, so bmin=fc-fe, bmax=fc+fe, c=(bmin+bmax)*0.5, e=bmax-c
 * are all exact in IEEE float32 => c == fc and e == fe >= 0 bit-for-bit!
 * With mat_fin (|m0..m3| < 2^89), |tc|, |te| < 2^114 and |bmin|, |bmax| < 2^115. */
static inline __attribute__((always_inline)) uint8_t e3_mat_is_finite(
    __m128 m3, __m128 am0, __m128 am1, __m128 am2, __m128 abs_mask,
    const e3_consts* k)
{
    const __m128i am3 = _mm_castps_si128(_mm_and_ps(m3, abs_mask));
    const __m128i mhi = _mm_max_epu32(
        _mm_max_epu32(_mm_castps_si128(am0), _mm_castps_si128(am1)),
        _mm_max_epu32(_mm_castps_si128(am2), am3));
#if defined(__GNUC__) && !defined(__clang__)
    const __m128i thr = _mm_load_si128((const __m128i*)k->mat_fin_thr);
#else
    (void)k;
    const __m128i thr = _mm_set1_epi32(0x6BFFFFFF);
#endif
    const __m128i gt = _mm_cmpgt_epi32(mhi, thr);
    return _mm_testz_si128(gt, _mm_setr_epi32(-1, -1, -1, 0)) ? 1u : 0u;
}

static inline __attribute__((always_inline)) int e3_unpack_xform_qaabb(
    const uint8_t* src,
    __m128 m0, __m128 m1, __m128 m2, __m128 m3,
    __m128 am0, __m128 am1, __m128 am2, uint8_t mat_fin,
    __m128* out_min, __m128* out_max)
{
    const uint32_t sh_c = (uint32_t)src[0] & 0x3Fu;
    const uint32_t sh_e = (uint32_t)src[4] & 0x3Fu;
    const __m128i q8 = _mm_loadl_epi64((const __m128i*)src);
    __m128 c, e;
    int ordered;
    if (__builtin_expect((sh_c | sh_e) <= 15u, 1)) {
        const __m128i m_c = _mm_setr_epi8(-1,-1,-1,1, -1,-1,-1,2, -1,-1,-1,3, -1,-1,-1,-1);
        const __m128i m_e = _mm_setr_epi8(-1,-1,-1,5, -1,-1,-1,6, -1,-1,-1,7, -1,-1,-1,-1);
        const __m128i ic = _mm_sra_epi32(
            _mm_shuffle_epi8(q8, m_c), _mm_cvtsi32_si128((int)(24u - sh_c)));
        const __m128i ie = _mm_srl_epi32(
            _mm_shuffle_epi8(q8, m_e), _mm_cvtsi32_si128((int)(24u - sh_e)));
        c = _mm_cvtepi32_ps(ic);
        e = _mm_cvtepi32_ps(ie);
        ordered = (int)mat_fin;
    } else {
        const __m128i ic = _mm_sll_epi32(
            _mm_cvtepi8_epi32(_mm_srli_si128(q8, 1)), _mm_cvtsi32_si128((int)sh_c));
        const __m128i ie = _mm_sll_epi32(
            _mm_cvtepu8_epi32(_mm_srli_si128(q8, 5)), _mm_cvtsi32_si128((int)sh_e));
        const __m128 fc = _mm_cvtepi32_ps(ic);
        const __m128 fe = _mm_cvtepi32_ps(ie);
        const __m128 bmin_raw = _mm_sub_ps(fc, fe);
        const __m128 bmax_raw = _mm_add_ps(fc, fe);
        c = _mm_mul_ps(_mm_add_ps(bmin_raw, bmax_raw), _mm_set1_ps(0.5f));
        e = _mm_sub_ps(bmax_raw, c);
        ordered = 0;
    }

    const __m128 cx = _mm_shuffle_ps(c, c, 0x00);
    const __m128 cy = _mm_shuffle_ps(c, c, 0x55);
    const __m128 cz = _mm_shuffle_ps(c, c, 0xAA);
#if defined(__FMA__)
    const __m128 tc = _mm_add_ps(_mm_fmadd_ps(m2, cz, _mm_fmadd_ps(m1, cy, _mm_mul_ps(m0, cx))), m3);
#else
    const __m128 tc = _mm_add_ps(_mm_add_ps(_mm_mul_ps(m2, cz), _mm_add_ps(_mm_mul_ps(m1, cy), _mm_mul_ps(m0, cx))), m3);
#endif
    const __m128 ex = _mm_shuffle_ps(e, e, 0x00);
    const __m128 ey = _mm_shuffle_ps(e, e, 0x55);
    const __m128 ez = _mm_shuffle_ps(e, e, 0xAA);
#if defined(__FMA__)
    const __m128 te = _mm_fmadd_ps(ez, am2, _mm_fmadd_ps(ex, am0, _mm_mul_ps(ey, am1)));
#else
    const __m128 te = _mm_add_ps(_mm_mul_ps(ez, am2), _mm_add_ps(_mm_mul_ps(ex, am0), _mm_mul_ps(ey, am1)));
#endif
    *out_min = _mm_sub_ps(tc, te);
    *out_max = _mm_add_ps(tc, te);
    return ordered;
}

/* Preloaded 4 frustum planes (transposed to SoA) + BSP root node p0 + LOD threshold^2 cache */
typedef struct {
    __m128 fp_x, fp_y, fp_z, fp_d;
    __m128 bsp_p0;
    float lod_th_sq[8];
    uint32_t bsp_entry;
    uint32_t bsp_p0_neg_off, bsp_p0_pos_off;
    uint8_t bsp_aligned;
    uint8_t cache_safe;
} e3_walk_cache;

static __attribute__((noinline)) void e3_load_cache(
    const uint8_t* __restrict ls, uint32_t bsp_root, uint32_t r87_72,
    uint32_t r104, uint32_t init_out_ptr, uint32_t init_out_cnt, e3_walk_cache* __restrict wc)
{
    __m128 p[4];
    uint32_t plane_qw[6];
    uint32_t node = bsp_root;
    const e3_consts* e3k = e3_kp();
    for (int i = 0; i < 4; i++) {
        plane_qw[i] = node & (SPU_LS_MASK & ~0xFu);
        p[i] = e3_xfq_k(spu_nk_ld_f4(ls, node), e3k);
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
    plane_qw[4] = node & (SPU_LS_MASK & ~0xFu);
    plane_qw[5] = (node + 16u) & (SPU_LS_MASK & ~0xFu);
    wc->bsp_p0 = e3_xfq_k(spu_nk_ld_f4(ls, node), e3k);
    if (wc->bsp_aligned) {
        uint64_t np;
        memcpy(&np, ls + plane_qw[5], 8);
        /* One 64-bit bswap yields both BE child offsets (high->neg, low->pos). */
        const uint64_t nps = __builtin_bswap64(np);
        wc->bsp_p0_pos_off = (uint32_t)nps << 5;
        wc->bsp_p0_neg_off = (uint32_t)(nps >> 32) << 5;
    } else {
        wc->bsp_p0_neg_off = 0u;
        wc->bsp_p0_pos_off = 0u;
    }

    const uint32_t lod_lo = r87_72 & SPU_LS_MASK;
    if (__builtin_expect(lod_lo <= SPU_LS_SIZE - 32u, 1)) {
#if defined(__AVX2__)
        /* One 256-bit batch: load, byte-swap and square all 8 thresholds. */
        const __m256i bs = _mm256_setr_epi8(
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m256 t = _mm256_castsi256_ps(_mm256_shuffle_epi8(
            _mm256_loadu_si256((const __m256i*)(ls + lod_lo)), bs));
        _mm256_storeu_ps(&wc->lod_th_sq[0], _mm256_mul_ps(t, t));
#else
        const __m128i bs = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m128 t0 = _mm_castsi128_ps(_mm_shuffle_epi8(
            _mm_loadu_si128((const __m128i*)(ls + lod_lo)), bs));
        const __m128 t1 = _mm_castsi128_ps(_mm_shuffle_epi8(
            _mm_loadu_si128((const __m128i*)(ls + lod_lo + 16u)), bs));
        _mm_storeu_ps(&wc->lod_th_sq[0], _mm_mul_ps(t0, t0));
        _mm_storeu_ps(&wc->lod_th_sq[4], _mm_mul_ps(t1, t1));
#endif
    } else {
        for (uint32_t i = 0u; i < 8u; i++) {
            const float th = e3_rdf32(ls, (r87_72 + (i << 2)) & SPU_LS_MASK);
            wc->lod_th_sq[i] = th * th;
        }
    }

    const uint32_t out_lo = r104 & SPU_LS_MASK;
    const uint32_t out_hi = out_lo + 1792u * 16u;
    int safe = (out_hi <= SPU_LS_SIZE);
    if (safe) {
        const uint32_t rem = (init_out_cnt < 1792u) ? (1792u - init_out_cnt) : 0u;
        /* Empty current range ([0,0)) when rem == 0 makes both overlap tests
         * fold to false without branching on rem. */
        const uint32_t cur_lo = rem ? (init_out_ptr & SPU_LS_MASK) : 0u;
        const uint32_t cur_hi = cur_lo + rem * 16u;
        safe = (cur_hi <= SPU_LS_SIZE);
        const uint32_t lod_hi = lod_lo + 32u;
        uint32_t bad = (uint32_t)(lod_hi > SPU_LS_SIZE);
        bad |= (uint32_t)((lod_hi > out_lo) & (lod_lo < out_hi));
        bad |= (uint32_t)((lod_hi > cur_lo) & (lod_lo < cur_hi));
        for (int i = 0; i < 6; i++) {
            const uint32_t q = plane_qw[i];
            bad |= (uint32_t)((q + 16u > out_lo) & (q < out_hi));
            bad |= (uint32_t)((q + 16u > cur_lo) & (q < cur_hi));
        }
        safe = safe && (bad == 0u);
    }
    wc->cache_safe = (uint8_t)safe;
}

static __attribute__((noinline, cold)) int e3_test_bsp_unaligned(
    const uint8_t* __restrict ls, uint32_t node, __m128 bmin, __m128 bmax)
{
    uint32_t stk[256];
    uint32_t sp = 0;
    const e3_consts* e3k = e3_kp();
    for (;;) {
        const __m128 pl = e3_xfq_k(spu_nk_ld_f4(ls, node), e3k);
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

/* Depth>=1 aligned BSP traversal. The ordered (finite bmin <= bmax) specialization
 * is inlined into the walk so the caller's live matrix XMM registers (m0..m3,
 * am0..am2) are not spilled to the stack around the hot BSP call; the cold
 * unordered specialization is still outlined from the same always_inline body so
 * the inner loop has no branch on `ordered`. */
static inline __attribute__((always_inline)) int e3_test_bsp_deep_body(
    const uint8_t* __restrict ls, uint32_t node, uint32_t stk0, uint32_t sp0,
    __m128 bmin, __m128 bmax, int ordered)
{
    uint32_t stk[256];
    uint32_t sp = sp0;
    if (sp0 != 0u) stk[0] = stk0 & SPU_LS_MASK;
    const __m128i bswap = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
    const e3_consts* e3k = e3_kp();
    /* This loop is only entered when the root node is 16B aligned and every
     * child offset is a multiple of 32, so the node low nibble is always 0.
     * Keeping node/LS-masked lets the raw load drop its address mask; every
     * address and branch only depends on the low 18 bits. */
    node &= SPU_LS_MASK;
    for (;;) {
        const __m128i raw = _mm_loadu_si128((const __m128i*)(ls + node));
        const __m128 pl = e3_xfq_k(_mm_castsi128_ps(_mm_shuffle_epi8(raw, bswap)), e3k);
        uint64_t np;
        memcpy(&np, ls + ((node + 16u) & SPU_LS_MASK), 8);

        /* One 64-bit bswap replaces two 32-bit swaps: high word is the
         * remove/negative child offset, low word is the added/positive one. */
        const uint64_t nps = __builtin_bswap64(np);
        const uint32_t pos_be = (uint32_t)nps;
        const uint32_t neg_be = (uint32_t)(nps >> 32);
        const uint32_t pos_off = pos_be << 5;
        const uint32_t neg_off = neg_be << 5;
        /* Branchless child prefetch: offset 0 just re-prefetches the current
         * (L1-hot) node, while removing two branches from the hot BSP loop. */
        _mm_prefetch((const char*)(ls + ((node + pos_off) & SPU_LS_MASK)), _MM_HINT_T0);
        _mm_prefetch((const char*)(ls + ((node + neg_off) & SPU_LS_MASK)), _MM_HINT_T0);

        const __m128 pd = _mm_shuffle_ps(pl, pl, 0xFF);
        __m128 lo;
        if (__builtin_expect(ordered, 1)) {
            lo = _mm_mul_ps(pl, _mm_blendv_ps(bmin, bmax, pl));
        } else {
            lo = _mm_min_ps(_mm_mul_ps(pl, bmax), _mm_mul_ps(pl, bmin));
        }
        const __m128 lo_sum = _mm_add_ss(
            _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 0x55)), _mm_shuffle_ps(lo, lo, 0xAA));
        const float min_dot = _mm_cvtss_f32(_mm_sub_ss(lo_sum, pd));

        if (min_dot > 0.0f) {
            if (pos_be == 0u) return 1;
            node = (node + pos_off) & SPU_LS_MASK;
        } else {
            __m128 hi;
            if (__builtin_expect(ordered, 1)) {
                hi = _mm_mul_ps(pl, _mm_blendv_ps(bmax, bmin, pl));
            } else {
                hi = _mm_max_ps(_mm_mul_ps(pl, bmin), _mm_mul_ps(pl, bmax));
            }
            const __m128 hi_sum = _mm_add_ss(
                _mm_add_ss(hi, _mm_shuffle_ps(hi, hi, 0x55)), _mm_shuffle_ps(hi, hi, 0xAA));
            const float max_dot = _mm_cvtss_f32(_mm_sub_ss(hi_sum, pd));
            if (0.0f > max_dot) {
                if (neg_be != 0u) {
                    node = (node + neg_off) & SPU_LS_MASK;
                } else if (sp == 0u) {
                    return 0;
                } else {
                    node = stk[--sp];
                }
            } else {
                if (pos_be == 0u) return 1;
                if (neg_be != 0u && sp < 256u) {
                    stk[sp++] = (node + neg_off) & SPU_LS_MASK;
                }
                node = (node + pos_off) & SPU_LS_MASK;
            }
        }
    }
}

static inline __attribute__((always_inline)) int e3_test_bsp_deep_ordered(
    const uint8_t* __restrict ls, uint32_t node, uint32_t stk0, uint32_t sp0,
    __m128 bmin, __m128 bmax)
{
    return e3_test_bsp_deep_body(ls, node, stk0, sp0, bmin, bmax, 1);
}

static __attribute__((noinline, cold)) int e3_test_bsp_deep_unordered(
    const uint8_t* __restrict ls, uint32_t node, uint32_t stk0, uint32_t sp0,
    __m128 bmin, __m128 bmax)
{
    return e3_test_bsp_deep_body(ls, node, stk0, sp0, bmin, bmax, 0);
}

/* Any lane of (a > b) true: ptest avoids movemask + test on the funnel/plane path. */
static inline __attribute__((always_inline)) int e3_gt_any(__m128 a, __m128 b) {
    const __m128i c = _mm_castps_si128(_mm_cmpgt_ps(a, b));
    return !_mm_testz_si128(c, c);
}

/* Outlined unordered (!ordered) frustum + BSP root test so the hot case 1 / case 2
 * fast path is strictly branch-free ordered blendvps. */
static __attribute__((noinline, cold)) int e3_test_frustum_bsp_unordered(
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
    if (e3_gt_any(wc->fp_d, fmax_dot)) return 0;
    if (!wc->bsp_aligned) return e3_test_bsp_unaligned(ls, wc->bsp_entry, bmin, bmax);
    return e3_test_bsp_deep_unordered(ls, wc->bsp_entry, 0u, 0u, bmin, bmax);
}

/* Exact inline 4778 using preloaded 4-wide SoA frustum planes + peeled BSP root node (p0).
 * Note: x86 _mm_max_ps(a, b) is (a > b) ? a : b; _mm_min_ps(b, a) is (b < a) ? b : a.
 * Both match gt(pmin, pmax) ? pmin : pmax / gt ? pmax : pmin bit-for-bit incl. NaN & -0.
 * When ordered != 0 (all lanes 0..2 of bmin/bmax are finite with bmin <= bmax), blendvps
 * selects the exact p/n-vertex per plane (saves 3 mulps + 3 maxps on frustum test and
 * avoids computing both pmin/pmax when min_dot > 0 in BSP). */
static inline __attribute__((always_inline)) int e3_test_frustum_bsp_cached(
    const uint8_t* __restrict ls, const e3_walk_cache* __restrict wc,
    __m128 bmin, __m128 bmax, int ordered)
{
    if (__builtin_expect(!ordered, 0)) {
        return e3_test_frustum_bsp_unordered(ls, wc, bmin, bmax);
    }

    const __m128 hx = _mm_mul_ps(wc->fp_x, _mm_blendv_ps(
        _mm_shuffle_ps(bmax, bmax, 0x00), _mm_shuffle_ps(bmin, bmin, 0x00), wc->fp_x));
    const __m128 hy = _mm_mul_ps(wc->fp_y, _mm_blendv_ps(
        _mm_shuffle_ps(bmax, bmax, 0x55), _mm_shuffle_ps(bmin, bmin, 0x55), wc->fp_y));
    const __m128 hz = _mm_mul_ps(wc->fp_z, _mm_blendv_ps(
        _mm_shuffle_ps(bmax, bmax, 0xAA), _mm_shuffle_ps(bmin, bmin, 0xAA), wc->fp_z));
    const __m128 fmax_dot = _mm_add_ps(_mm_add_ps(hx, hy), hz);
    if (e3_gt_any(wc->fp_d, fmax_dot)) return 0;

    if (__builtin_expect(!wc->bsp_aligned, 0)) {
        return e3_test_bsp_unaligned(ls, wc->bsp_entry, bmin, bmax);
    }

    /* Peeled iteration 0 using preloaded, pre-bswapped, pre-shifted, pre-xfq'd BSP root (p0).
     * When the root BSP node is a trivial visible/occluding leaf, skips the deep loop entirely! */
    const uint32_t node = wc->bsp_entry;
    const __m128 pl = wc->bsp_p0;
    const __m128 pd = _mm_shuffle_ps(pl, pl, 0xFF);
    const __m128 lo = _mm_mul_ps(pl, _mm_blendv_ps(bmin, bmax, pl));
    const __m128 lo_sum = _mm_add_ss(
        _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 0x55)), _mm_shuffle_ps(lo, lo, 0xAA));
    const float min_dot = _mm_cvtss_f32(_mm_sub_ss(lo_sum, pd));
    const uint32_t pos_off = wc->bsp_p0_pos_off;

    /* All three peeled-root outcomes enter one inlined deep-loop instance. Keeping a
     * single call site avoids duplicating the whole traversal body three times per
     * QAABB path (6 copies in walk_all), cutting L1i pressure and spill slots. */
    uint32_t next_node;
    uint32_t stk0 = 0u;
    uint32_t sp0  = 0u;
    if (min_dot > 0.0f) {
        if (pos_off == 0u) return 1;
        next_node = node + pos_off;
    } else {
        const __m128 hi = _mm_mul_ps(pl, _mm_blendv_ps(bmax, bmin, pl));
        const __m128 hi_sum = _mm_add_ss(
            _mm_add_ss(hi, _mm_shuffle_ps(hi, hi, 0x55)), _mm_shuffle_ps(hi, hi, 0xAA));
        const float max_dot = _mm_cvtss_f32(_mm_sub_ss(hi_sum, pd));
        const uint32_t neg_off = wc->bsp_p0_neg_off;
        if (0.0f > max_dot) {
            if (neg_off == 0u) return 0;
            next_node = node + neg_off;
        } else {
            if (pos_off == 0u) return 1;
            next_node = node + pos_off;
            stk0 = node + neg_off;
            sp0 = (neg_off != 0u) ? 1u : 0u;
        }
    }
    return e3_test_bsp_deep_ordered(ls, next_node, stk0, sp0, bmin, bmax);
}

static inline __attribute__((always_inline)) int e3_qaabb_vis_cached(
    const uint8_t* __restrict ls, const e3_walk_cache* __restrict wc,
    const uint8_t* src,
    __m128 m0, __m128 m1, __m128 m2, __m128 m3,
    __m128 am0, __m128 am1, __m128 am2, uint8_t mat_fin)
{
    __m128 tmin, tmax;
    const int ordered = e3_unpack_xform_qaabb(src, m0, m1, m2, m3, am0, am1, am2, mat_fin, &tmin, &tmax);
    return e3_test_frustum_bsp_cached(ls, wc, tmin, tmax, ordered);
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

/* Vectorized int16x3 (<< 2 == * 4.0f exact for all int16_t) from 8-byte header at cur.
 * Placing BE bytes in bits [31:16] and arithmetic-shifting right by 14 sign-extends & *4 in 1 op. */
static inline __attribute__((always_inline)) __m128 e3_ld_i16x3_x4(const uint8_t* cur) {
    const __m128i raw = _mm_loadl_epi64((const __m128i*)cur);
    const __m128i hi16 = _mm_shuffle_epi8(
        raw, _mm_setr_epi8(-1,-1,3,2, -1,-1,5,4, -1,-1,7,6, -1,-1,7,6));
    return _mm_cvtepi32_ps(_mm_srai_epi32(hi16, 14));
}

/* Vectorized BE float3 at cur+8..cur+19 (strictly within [cur+4, cur+20) for op 12/13/14) */
static inline __attribute__((always_inline)) __m128 e3_ld_f3_xfq(
    const uint8_t* cur, const e3_consts* k)
{
    const __m128i raw = _mm_loadu_si128((const __m128i*)(cur + 4));
    const __m128i bs = _mm_setr_epi8(7,6,5,4, 11,10,9,8, 15,14,13,12, -1,-1,-1,-1);
    return e3_xfq_k(_mm_castsi128_ps(_mm_shuffle_epi8(raw, bs)), k);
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
    __m128 am0, am1, am2;
    uint8_t mat_fin;
} __attribute__((aligned(16))) e3_mat_frame;

static inline __attribute__((always_inline)) void e3_mat_frame_store(
    e3_mat_frame* mf, __m128 m0, __m128 m1, __m128 m2, __m128 m3, __m128 abs_mask,
    const e3_consts* k)
{
    const __m128 am0 = _mm_and_ps(m0, abs_mask);
    const __m128 am1 = _mm_and_ps(m1, abs_mask);
    const __m128 am2 = _mm_and_ps(m2, abs_mask);
    mf->m0 = m0; mf->m1 = m1; mf->m2 = m2; mf->m3 = m3;
    mf->am0 = am0; mf->am1 = am1; mf->am2 = am2;
    mf->mat_fin = e3_mat_is_finite(m3, am0, am1, am2, abs_mask, k);
}

static inline __attribute__((always_inline)) void e3_mat_frame_load(
    const e3_mat_frame* mf, __m128* m0, __m128* m1, __m128* m2, __m128* m3,
    __m128* am0, __m128* am1, __m128* am2, uint8_t* mat_fin)
{
    *m0 = mf->m0; *m1 = mf->m1; *m2 = mf->m2; *m3 = mf->m3;
    *am0 = mf->am0; *am1 = mf->am1; *am2 = mf->am2;
    *mat_fin = mf->mat_fin;
}

typedef struct {
    uint32_t w1, w2_be;
} e3_mat_draw;

#define E3_MAT_MAX 516u

#define E3_PUSH_SAME(EA_, SZ_, LOD_) do { \
    if (__builtin_expect(sp < 512u, 1)) { \
        stk_ea[sp]  = (EA_); \
        stk_sz[sp]  = (uint16_t)(SZ_); \
        stk_lod[sp] = (uint8_t)(LOD_); \
        stk_mat[sp] = cur_mat; \
        cur_mat_ref++; \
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
    const uint64_t vis_lo    = ((uint64_t)ctx->gpr[106]._u32[2] << 32) | (uint64_t)ctx->gpr[106]._u32[3];
    const uint64_t vis_hi    = ((uint64_t)ctx->gpr[106]._u32[0] << 32) | (uint64_t)ctx->gpr[106]._u32[1];

    const __m128 abs_mask    = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    const e3_consts* e3k     = e3_kp();
    const __m128 cam         = e3_xfq_k(spu__fld(ctx->gpr[99]), e3k);
    const float  z_scale     = e3_rdf32(ls, ((r87 + 0x60u) & (SPU_LS_MASK & ~0xFu)) + 4u);
    const __m128 z_scale_v   = _mm_setr_ps(1.0f, 1.0f, z_scale, 0.0f);
    const uint32_t draw_stride = (uint32_t)e3_rd16(ls, ((r87 + 0x40u) & (SPU_LS_MASK & ~0xFu)) + 4u);

    __m128 m0 = e3_xfq_k(spu_nk_ld_f4(ls, r1 + 0xA0u), e3k);
    __m128 m1 = e3_xfq_k(spu_nk_ld_f4(ls, r1 + 0xB0u), e3k);
    __m128 m2 = e3_xfq_k(spu_nk_ld_f4(ls, r1 + 0xC0u), e3k);
    __m128 m3 = e3_xfq_k(spu_nk_ld_f4(ls, r1 + 0xD0u), e3k);
    __m128 am0 = _mm_and_ps(m0, abs_mask);
    __m128 am1 = _mm_and_ps(m1, abs_mask);
    __m128 am2 = _mm_and_ps(m2, abs_mask);
    uint8_t mat_fin = e3_mat_is_finite(m3, am0, am1, am2, abs_mask, e3k);

    uint32_t w1    = ctx->gpr[93]._u32[0];
    uint32_t w2_be = __builtin_bswap32(ctx->gpr[94]._u32[0]);
    uint8_t  cur_lod = (uint8_t)ctx->gpr[90]._u32[0];

    uint32_t out_ptr = ctx->gpr[89]._u32[0];
    uint32_t out_cnt = ctx->gpr[98]._u32[0];
    uint8_t  out_aligned = ((out_ptr & 15u) == 0u) ? 1u : 0u;

    const uint32_t init_cur = ctx->gpr[82]._u32[0];
    const uint32_t init_end = ctx->gpr[84]._u32[0];
    const uint8_t* cur = ls + (init_cur & SPU_LS_MASK);
    const uint8_t* end = (init_end > init_cur) ? (cur + (init_end - init_cur)) : cur;

    e3_walk_cache wc;
    e3_load_cache(ls, bsp_root, r87_72, r104, out_ptr, out_cnt, &wc);

    /* Split SoA node stack: 4,608 B total */
    uint32_t stk_ea[512];
    uint16_t stk_sz[512];
    uint16_t stk_mat[512];
    uint8_t  stk_lod[512];
    uint32_t sp = 0;

    /* Refcounted transform frame pool (64B / 16B-aligned matrices; only touched by op 11) */
    e3_mat_frame mat_pool[E3_MAT_MAX];
    e3_mat_draw  mat_w[E3_MAT_MAX];
    uint16_t mat_ref[E3_MAT_MAX];
    uint16_t mat_free[E3_MAT_MAX];
    uint32_t mat_free_sp = 0;
    uint32_t mat_hi = 1;
    uint16_t cur_mat = 0;
    uint16_t cur_mat_ref = 1u;
    mat_pool[0].m0 = m0; mat_pool[0].m1 = m1; mat_pool[0].m2 = m2; mat_pool[0].m3 = m3;
    mat_pool[0].am0 = am0; mat_pool[0].am1 = am1; mat_pool[0].am2 = am2;
    mat_pool[0].mat_fin = mat_fin;
    mat_w[0].w1 = w1; mat_w[0].w2_be = w2_be;

    uint32_t cached_pg = ~0u;
    int has_pref = 0, pref_ok = 0;
    uint32_t pref_ea = 0;
    uint16_t pref_sz = 0, pref_mat = 0;
    uint8_t  pref_lod = 0;

    const uint8_t* __restrict vmb = vm_base;

    for (;;) {
        while (cur < end) {
            if (end - cur > 64) _mm_prefetch((const char*)(cur + 64), _MM_HINT_T0);
            const uint8_t op = cur[0];
            switch (op) {
            case 0: { /* 5310 -> 5320: skip u16 at cur+2 */
                if (__builtin_expect((cur[2] | cur[3]) == 0u, 0)) {
                    cur = end;
                } else {
                    cur += (uint32_t)e3_rd16(cur, 2);
                }
                break;
            }
            case 1: { /* 5334: QAABB cull -> skip u16(cur+2) if culled */
                const int vis = e3_qaabb_vis_cached(
                    ls, &wc, cur + 4, m0, m1, m2, m3, am0, am1, am2, mat_fin);
                cur += vis ? 12u : (12u + (uint32_t)e3_rd16(cur, 2));
                break;
            }
            case 2: { /* 53B4: QAABB cull -> push child if visible & sz != 0 */
                const uint16_t sz = e3_rd16(cur, 2);
                if (__builtin_expect(sz != 0u, 1)) {
                    if (e3_qaabb_vis_cached(
                            ls, &wc, cur + 4, m0, m1, m2, m3, am0, am1, am2, mat_fin)) {
                        E3_PUSH_SAME(e3_rd32(cur, 12), sz, cur_lod);
                    }
                }
                cur += 16u;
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
                const uint64_t vw = (bit & 64u) ? vis_hi : vis_lo;
                if (((vw >> (bit & 63u)) & 1u) == 0u) {
                    const uint16_t sz2 = e3_rd16(cur, 20);
                    if (sz2 != 0u) E3_PUSH_SAME(e3_rd32(cur, 16), sz2, cur_lod);
                    cur += 24u;
                    break;
                }
                /* fallthrough to case 5 */
                __attribute__((fallthrough));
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
                if (__builtin_expect(wc.cache_safe && out_aligned && out_cnt < 1792u, 1)) {
                    uint8_t* out_p = ls + (out_ptr & SPU_LS_MASK);
                    const uint32_t start_cnt = out_cnt;
                    uint32_t rem = 1792u - out_cnt;
                    for (;;) {
                        if (end - cur > 64) _mm_prefetch((const char*)(cur + 64), _MM_HINT_T0);
                        if (rem > 4u) _mm_prefetch((const char*)(out_p + 64), _MM_HINT_T0);
                        uint16_t raw2;
                        memcpy(&raw2, cur + 2, 2);
                        if ((((uint32_t)raw2 >> 5) & draw_mask) != 0u) {
                            const uint32_t idx = (uint32_t)__builtin_bswap16(raw2) & 0x1FFFu;
                            const uint32_t d2 = __builtin_bswap32(w1 + idx * draw_stride);
                            const uint64_t tail = (uint64_t)d2 | ((uint64_t)w2_be << 32);
                            out_p[0] = cur[1];
                            memcpy(out_p + 4u, cur + 4u, 4u);
                            memcpy(out_p + 8u, &tail, 8u);
                            out_p += 16u;
                            out_cnt++;
                            if (__builtin_expect(--rem == 0u, 0)) {
                                cur += 8u;
                                break;
                            }
                        }
                        cur += 8u;
                        if (cur >= end || cur[0] != 7u) break;
                    }
                    out_ptr += (out_cnt - start_cnt) << 4;
                    break;
                }
                uint16_t raw2;
                memcpy(&raw2, cur + 2, 2);
                if ((((uint32_t)raw2 >> 5) & draw_mask) != 0u) {
                    if (__builtin_expect(out_cnt >= 1792u, 0)) {
                        flush_fn(ctx, out_cnt);
                        ls = ctx->ls;
                        vmb = vm_base;
                        out_ptr = r104;
                        out_cnt = 0u;
                        out_aligned = ((r104 & 15u) == 0u) ? 1u : 0u;
                        e3_load_cache(ls, bsp_root, r87_72, r104, out_ptr, out_cnt, &wc);
                        if (has_pref && !pref_ok) {
                            const uint32_t pref_asz = ((uint32_t)pref_sz + 15u) & 0x1FFF0u;
                            pref_ok = (pref_sz != 0u && e3_ea_ok_cached(pref_ea, pref_asz, &cached_pg));
                        }
                    }
                    const uint32_t dst = out_ptr & SPU_LS_MASK;
                    _mm_prefetch((const char*)(ls + dst), _MM_HINT_T0);
                    const uint32_t idx = (uint32_t)__builtin_bswap16(raw2) & 0x1FFFu;
                    const uint32_t d2 = __builtin_bswap32(w1 + idx * draw_stride);
                    if (__builtin_expect(out_aligned, 1)) {
                        const uint64_t tail = (uint64_t)d2 | ((uint64_t)w2_be << 32);
                        ls[dst] = cur[1];
                        memcpy(ls + dst + 4u, cur + 4u, 4u);
                        memcpy(ls + dst + 8u, &tail, 8u);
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
                    const __m128 v0 = e3_xfq_k(_mm_castsi128_ps(_mm_shuffle_epi8(
                        _mm_loadu_si128((const __m128i*)(cur + 24)), bs)), e3k);
                    const __m128 v1 = e3_xfq_k(_mm_castsi128_ps(_mm_shuffle_epi8(
                        _mm_loadu_si128((const __m128i*)(cur + 40)), bs)), e3k);
                    const __m128 v2 = e3_xfq_k(_mm_castsi128_ps(_mm_shuffle_epi8(
                        _mm_loadu_si128((const __m128i*)(cur + 56)), bs)), e3k);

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
                    e3_mat_frame_store(mf, nm0, nm1, nm2, nm3, abs_mask, e3k);
                    mat_w[mid].w1 = e3_rd32(cur, 16);
                    mat_w[mid].w2_be = e3_rd32_raw(cur, 20);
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
                        const __m128 p = e3_ld_f3_xfq(cur, e3k);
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
                const uint64_t vw = (bit & 64u) ? vis_hi : vis_lo;
                if (((vw >> (bit & 63u)) & 1u) == 0u) {
                    const uint16_t sz2 = e3_rd16(cur, 24);
                    if (sz2 != 0u) E3_PUSH_SAME(e3_rd32(cur, 20), sz2, cur_lod);
                    cur += 28u;
                    break;
                }
                /* fallthrough to case 13 */
                __attribute__((fallthrough));
            }
            case 13: { /* 51F0 / 61A8 / 69D4: float3 LOD -> primary(4,2) or alt(20,24) */
                const uint8_t nlod = cur[1];
                if (cur_lod > nlod) {
                    const __m128 p = e3_ld_f3_xfq(cur, e3k);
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
            next_ok = (next_sz != 0u && e3_ea_ok_cached(next_ea, asz, &cached_pg));
        } else {
            next_ea  = pref_ea;
            next_sz  = pref_sz;
            next_lod = pref_lod;
            next_mat = pref_mat;
            next_ok  = pref_ok;
            has_pref = 0;
            if (__builtin_expect(!next_ok, 0)) {
                const uint32_t asz = ((uint32_t)next_sz + 15u) & 0x1FFF0u;
                next_ok = (next_sz != 0u && e3_ea_ok_cached(next_ea, asz, &cached_pg));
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
            pref_ok = (pref_sz != 0u && e3_ea_ok_cached(pref_ea, pref_asz, &cached_pg));
            if (__builtin_expect(pref_ok, 1)) {
                const char* pp = (const char*)(vmb + pref_ea);
                _mm_prefetch(pp, _MM_HINT_T0);
                if (pref_sz > 64u) _mm_prefetch(pp + 64, _MM_HINT_T0);
                if (pref_sz > 128u) _mm_prefetch(pp + 128, _MM_HINT_T0);
            }
        }

        if (next_mat != cur_mat) {
            if (--cur_mat_ref == 0u) {
                mat_free[mat_free_sp++] = cur_mat;
            } else {
                mat_ref[cur_mat] = (uint16_t)cur_mat_ref;
            }
            cur_mat = next_mat;
            cur_mat_ref = mat_ref[next_mat];
            const e3_mat_frame* mf = &mat_pool[next_mat];
            e3_mat_frame_load(mf, &m0, &m1, &m2, &m3, &am0, &am1, &am2, &mat_fin);
            w1 = mat_w[next_mat].w1; w2_be = mat_w[next_mat].w2_be;
        } else {
            cur_mat_ref--;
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

    uint32_t __attribute__((aligned(32))) off[120];
    uint16_t __attribute__((aligned(32))) cnt[128];
    const uint8_t* __restrict in_p = ls + in;
    const uint8_t* const in_end_p = in_p + count * 16u;
    if (count >= 64u) {
        /* 4-way branchless uint32 histogram (Pass 1 / 4270): 32B-aligned rows eliminate
         * 16-bit operand-size prefixes and partial-word STLF stalls on Zen 2; single-branch
         * key bounds check; AVX2/SSE4.1 packus reduction into uint16 cnt[].
         * Pointer-driven 16-byte-stride walk keeps [p+0/16/32/48] addressing clean. */
        uint32_t __attribute__((aligned(32))) c[4][128];
        memset(c, 0, sizeof(c));
        const uint8_t* p = in_p;
        const uint8_t* const p_end4 = in_p + ((count & ~3u) << 4);
        do {
            const uint32_t k0 = p[0];
            const uint32_t k1 = p[16];
            const uint32_t k2 = p[32];
            const uint32_t k3 = p[48];
            const uint32_t bad = ((k0 + 136u) | (k1 + 136u) | (k2 + 136u) | (k3 + 136u)) & 256u;
            if (__builtin_expect(bad != 0u, 0))
                return 0;
            c[0][k0]++; c[1][k1]++; c[2][k2]++; c[3][k3]++;
            p += 64;
        } while (p < p_end4);
        for (; p < in_end_p; p += 16) {
            const uint32_t k = p[0];
            if (__builtin_expect(k >= 120u, 0)) return 0;
            c[0][k]++;
        }
#if defined(__AVX2__)
        for (uint32_t b = 0u; b < 128u; b += 16u) {
            const __m256i a0 = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_load_si256((const __m256i*)(c[0] + b)),
                                 _mm256_load_si256((const __m256i*)(c[1] + b))),
                _mm256_add_epi32(_mm256_load_si256((const __m256i*)(c[2] + b)),
                                 _mm256_load_si256((const __m256i*)(c[3] + b))));
            const __m256i a1 = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_load_si256((const __m256i*)(c[0] + b + 8u)),
                                 _mm256_load_si256((const __m256i*)(c[1] + b + 8u))),
                _mm256_add_epi32(_mm256_load_si256((const __m256i*)(c[2] + b + 8u)),
                                 _mm256_load_si256((const __m256i*)(c[3] + b + 8u))));
            _mm256_store_si256((__m256i*)(cnt + b),
                               _mm256_permute4x64_epi64(_mm256_packus_epi32(a0, a1), 0xD8));
        }
#else
        for (uint32_t b = 0u; b < 120u; b += 8u) {
            const __m128i a0 = _mm_add_epi32(
                _mm_add_epi32(_mm_load_si128((const __m128i*)(c[0] + b)),
                              _mm_load_si128((const __m128i*)(c[1] + b))),
                _mm_add_epi32(_mm_load_si128((const __m128i*)(c[2] + b)),
                              _mm_load_si128((const __m128i*)(c[3] + b))));
            const __m128i a1 = _mm_add_epi32(
                _mm_add_epi32(_mm_load_si128((const __m128i*)(c[0] + b + 4u)),
                              _mm_load_si128((const __m128i*)(c[1] + b + 4u))),
                _mm_add_epi32(_mm_load_si128((const __m128i*)(c[2] + b + 4u)),
                              _mm_load_si128((const __m128i*)(c[3] + b + 4u))));
            _mm_store_si128((__m128i*)(cnt + b), _mm_packus_epi32(a0, a1));
        }
#endif
    } else {
        memset(cnt, 0, sizeof(cnt));
        for (const uint8_t* p = in_p; p < in_end_p; p += 16) {
            const uint32_t k = p[0];
            if (__builtin_expect(k >= 120u, 0)) return 0;
            cnt[k]++;
        }
    }

    /* SIMD prefix sum (42D8): 120 = 15 * 8 uint16_t lanes, zero remainder.
     * Pre-scales exclusive offsets by 12 into 32-bit off[b] (count <= 4096 => max 49152
     * fits in uint16_t before zero-extend) and writes inclusive BE u16 prefix to hdr_p. */
    uint8_t* __restrict hdr_p = ls + hdr;
    const __m128i bswap16 = _mm_setr_epi8(1,0, 3,2, 5,4, 7,6, 9,8, 11,10, 13,12, 15,14);
    const __m128i last16  = _mm_setr_epi8(14,15, 14,15, 14,15, 14,15, 14,15, 14,15, 14,15, 14,15);
    const __m128i k12     = _mm_set1_epi16(12);
    __m128i carry = _mm_setzero_si128();
    for (uint32_t b = 0u; b < 120u; b += 8u) {
        const __m128i orig = _mm_load_si128((const __m128i*)(cnt + b));
        __m128i v = _mm_add_epi16(orig, _mm_slli_si128(orig, 2));
        v = _mm_add_epi16(v, _mm_slli_si128(v, 4));
        v = _mm_add_epi16(v, _mm_slli_si128(v, 8));
        v = _mm_add_epi16(v, carry);
        carry = _mm_shuffle_epi8(v, last16);
        const __m128i ex = _mm_mullo_epi16(_mm_sub_epi16(v, orig), k12);
#if defined(__AVX2__)
        _mm256_store_si256((__m256i*)(off + b), _mm256_cvtepu16_epi32(ex));
#else
        _mm_store_si128((__m128i*)(off + b), _mm_cvtepu16_epi32(ex));
        _mm_store_si128((__m128i*)(off + b + 4u), _mm_cvtepu16_epi32(_mm_srli_si128(ex, 8)));
#endif
        _mm_storeu_si128((__m128i*)(hdr_p + b * 2u), _mm_shuffle_epi8(v, bswap16));
    }

    /* Pass 2 (4320): 2x-unrolled pre-scaled uint32 scatter for random keys (zero prev_k
     * mispredicts, zero *12 lea), dropping into a register-only run-drain loop whenever
     * k0 == k1 (zero off[] STLF stalls on clustered/mixed runs). */
    uint8_t* __restrict out_p = ls + out;
    const uint8_t* src = in_p;
    const uint8_t* const end_ptr = in_end_p;
    const uint8_t* const end_m1  = end_ptr - 16u;
    while (src < end_m1) {
        const uint32_t k0 = src[0];
        const uint32_t k1 = src[16];
        const uint32_t b0 = off[k0];
        if (__builtin_expect(k0 != k1, 1)) {
            const uint32_t b1 = off[k1];
            off[k0] = b0 + 12u;
            off[k1] = b1 + 12u;
            uint64_t lo0, lo1;
            uint32_t hi0, hi1;
            memcpy(&lo0, src + 4u, 8);
            memcpy(&hi0, src + 12u, 4);
            memcpy(&lo1, src + 20u, 8);
            memcpy(&hi1, src + 28u, 4);
            memcpy(out_p + b0, &lo0, 8);
            memcpy(out_p + b0 + 8u, &hi0, 4);
            memcpy(out_p + b1, &lo1, 8);
            memcpy(out_p + b1 + 8u, &hi1, 4);
            src += 32u;
        } else {
            uint8_t* dst = out_p + b0;
            uint64_t lo0, lo1;
            uint32_t hi0, hi1;
            memcpy(&lo0, src + 4u, 8);
            memcpy(&hi0, src + 12u, 4);
            memcpy(&lo1, src + 20u, 8);
            memcpy(&hi1, src + 28u, 4);
            memcpy(dst, &lo0, 8);
            memcpy(dst + 8u, &hi0, 4);
            memcpy(dst + 12u, &lo1, 8);
            memcpy(dst + 20u, &hi1, 4);
            dst += 24u;
            src += 32u;
            while (src < end_ptr && src[0] == k0) {
                uint64_t lo;
                uint32_t hi;
                memcpy(&lo, src + 4u, 8);
                memcpy(&hi, src + 12u, 4);
                memcpy(dst, &lo, 8);
                memcpy(dst + 8u, &hi, 4);
                dst += 12u;
                src += 16u;
            }
            off[k0] = (uint32_t)(dst - out_p);
        }
    }
    if (src < end_ptr) {
        const uint32_t bo = off[src[0]];
        uint64_t lo;
        uint32_t hi;
        memcpy(&lo, src + 4u, 8);
        memcpy(&hi, src + 12u, 4);
        memcpy(out_p + bo, &lo, 8);
        memcpy(out_p + bo + 8u, &hi, 4);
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
    const __m128i r5 = _mm_loadu_si128((const __m128i*)ctx->gpr[5]._u8);
    if (__builtin_expect(
            e > s && ((s | e | b) & 15u) == 0u &&
            (((s + b) & SPU_LS_MASK) + (e - s)) <= SPU_LS_SIZE &&
            _mm_testz_si128(r5, r5), 1)) {
        memset(ctx->ls + ((s + b) & SPU_LS_MASK), 0, (size_t)(e - s));
        _mm_storeu_si128((__m128i*)ctx->gpr[3]._u8, _mm_set1_epi32((int)e));
        return 1;
    }
    return 0;
}

#undef E3_MAT_MAX
#undef E3_PUSH_SAME
#endif /* __SSE4_1__ && SPU__FSIMD */
#endif /* SPU_E3D90_VM_H */
