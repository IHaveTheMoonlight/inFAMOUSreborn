/*
 * spu_eDF40_vm.h — Native SSE4.1/FMA3 accelerators for jobmod_e8de8458194f_eDF40
 * (inFAMOUS collision / command-stream SPU job, ovl 220).
 *
 * Profile-guided targets from /tmp/prof_w10.log + inFamousRecomp.map
 * (covering 14.77% of total w10 = 81.5% of non-DMA eDF40 compute on w10):
 *   1. spu_nk_eDF40_8140 (0x8140 -> 0x81FC -> cases 0..10 -> 0x83C8;
 *      incl. 0x82F8 = 11.68% of w10):
 *      Command-stream parameter-delta serializer. Replaces SPU_IBF_SITE dispatch
 *      and 7-19 unaligned spu_cwd/spu_shufb/spu_ls_read128 RMWs per packet with
 *      direct big-endian word ops and SSE4.1 spu_fceq comparisons.
 *      Atomic pre-pass falls back cleanly (return 0) on op>=11, buffer overflow,
 *      misalignment, overlap, or count>256.
 *   2. spu_nk_eDF40_7298 (0x7298 -> 0x74B0; 2.15% of w10):
 *      3x RGB byte-unpack + cuflt + FMA dot3 clamp + 24-byte command emit.
 *      Returns 0=fallback, 1=next item (0x6510), 2=loop exit (0x661C).
 *   3. spu_nk_eDF40_7020 (0x7020 -> 0x70E0 -> 0x7170 -> 0x71E8; 0.94% of w10):
 *      Eliminates two 32-step bit-by-bit software integer division loops plus
 *      frest/fi/NR reciprocals and 7 unaligned LS RMWs.
 *      Returns 0=fallback, 1=next item (0x6510), 2=loop exit (0x661C).
 *
 *   4. spu_nk_eDF40_FCA0 (0xFCA0 -> 0xFD68 -> 0xFDD8 -> 0xFBA8 -> 0xFBF0;
 *      8.02% of active w10):
 *      Fuses 3 DMA GETs (constant-size 32B fast paths + aligned block),
 *      eliminates 32-step div-by-3 setup and intermediate SPU_XFERs/spills.
 *      Returns 0=fallback, 1=jump to 0xFE38, 2=jump to 0xFC50.
 *   5. spu_nk_eDF40_FE38 (0xFE38 -> 0x5348 -> 0x8140 -> 0xFF40 -> 0xFFD0
 *      -> 0x10000; 7.59% + 2.76% of active w10):
 *      3 constant-size DMA GETs (incl. inline SSE4.1 112B), native 5348
 *      serializer (zero 400B stack frame / cwd / shufb RMWs), direct native
 *      8140 call (zero spu_drain_call), tag wait, and fused 10000 matrix prep.
 *      Returns 0=fallback, 1=jump to 0x10318, 2=jump to 0xFF40,
 *              3=jump to 0x102E0, 4=jump to 0x10000.
 *   6. spu_nk_eDF40_10000 (0x10000 -> 0x10318/0x102E0; 2.76% of active w10):
 *      SSE4.1/FMA3 transpose + 3x4*3x4 matrix multiply + vector transform.
 *      Returns 0=fallback, 1=jump to 0x10318, 2=jump to 0x102E0.
 *   7. spu_nk_eDF40_B398 (0xB398 -> 0xB530 -> [0xBC68] -> 0xB668 -> 0xB688
 *      -> 0xB834 -> 0xBB08 -> 0xB498; 1.51% + 2.58% = 4.09% of active w10):
 *      Fuses 4x4 cache compare, 4x4 matmul (+ optional BC68 post-mul),
 *      72B BE command emit, cofactor inverse-transpose + 3x frsqest/fi/NR
 *      normalizations, and 56B BE command emit (replacing 32 cwd/shufb RMWs
 *      and ~133 KB of lifted code).
 *      Returns 0=fallback, 1=jump to 0xB498, 2=jump to 0xBD88, 3=jump to 0xBD60.
 *
 * 100% cross-vendor portable (SSE4.1 + FMA3: AMD, Intel, NVIDIA/any x86-64).
 * 100.000% bit-exact with lifted eDF40 under live SPU MXCSR (FZ+DAZ+RTZ).
 */
#ifndef PS3RECOMP_SPU_EDF40_VM_H
#define PS3RECOMP_SPU_EDF40_VM_H

#include "spu_context.h"
#include "spu_helpers.h"
#include "spu_helpers_vec.h"
#include <limits.h>
#include <stdint.h>
#include <string.h>

#if defined(__SSE4_1__) && defined(__FMA__)
#include <immintrin.h>

static inline __attribute__((always_inline)) uint32_t ed_rd32_be(const uint8_t* ls, uint32_t addr) {
    uint32_t v;
    memcpy(&v, ls + (addr & 0x3FFFCu), 4);
    return __builtin_bswap32(v);
}

static inline __attribute__((always_inline)) void ed_wr32_be(uint8_t* ls, uint32_t addr, uint32_t v) {
    v = __builtin_bswap32(v);
    memcpy(ls + (addr & 0x3FFFCu), &v, 4);
}

static inline __attribute__((always_inline)) uint16_t ed_rd16_be(const uint8_t* ls, uint32_t addr) {
    uint16_t v;
    memcpy(&v, ls + (addr & 0x3FFFEu), 2);
    return __builtin_bswap16(v);
}

static inline __attribute__((always_inline)) uint32_t ed_rotl16(uint32_t v) {
    return (v << 16) | (v >> 16);
}

/* Load 4 consecutive 4-byte-aligned big-endian words into __m128i (lane i = word i). */
static inline __attribute__((always_inline)) __m128i ed_ld_u32x4(const uint8_t* ls, uint32_t addr) {
    const __m128i bswap = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
    __m128i raw = _mm_loadu_si128((const __m128i*)(ls + (addr & 0x3FFFCu)));
    return _mm_shuffle_epi8(raw, bswap);
}

/* Store 4 consecutive 4-byte-aligned big-endian words from __m128i (lane i = word i). */
static inline __attribute__((always_inline)) void ed_st_u32x4(uint8_t* ls, uint32_t addr, __m128i v) {
    const __m128i bswap = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
    _mm_storeu_si128((__m128i*)(ls + (addr & 0x3FFFCu)), _mm_shuffle_epi8(v, bswap));
}

/* Exact 4-lane SPU fceq bitmask matching spu_helpers_vec.h spu__v_fceq. */
static inline __attribute__((always_inline)) int ed_fceq4_mask(__m128i a, __m128i b) {
    __m128 fa = spu__xfq(_mm_castsi128_ps(a));
    __m128 fb = spu__xfq(_mm_castsi128_ps(b));
    return _mm_movemask_ps(_mm_cmpeq_ps(fa, fb));
}

static inline __attribute__((always_inline)) int ed_ovl(uint32_t a, uint32_t asz, uint32_t b, uint32_t bsz) {
    return a < b + bsz && b < a + asz;
}

static inline __attribute__((always_inline)) float ed_frest_fi_s(float a) {
    uint32_t bits;
    memcpy(&bits, &a, 4);
    uint32_t sign = bits & 0x80000000u;
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t est_u;
    if (__builtin_expect(exp == 0u, 0)) {
        est_u = sign | 0x7FFFFFFFu;
    } else {
        uint32_t rexp = (exp >= 253u) ? 0u : (253u - exp);
        est_u = sign | (rexp << 23) | (spu_frest_fraction_lut[(bits >> 18) & 0x1Fu] & 0x7FFFFFu);
    }
    return spu_fi(spu__vo(_mm_set1_epi32((int)bits)), spu__vo(_mm_set1_epi32((int)est_u)))._f32[0];
}

static inline __attribute__((always_inline)) float ed_frsqest_fi_s(float a) {
    uint32_t bits;
    memcpy(&bits, &a, 4);
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t rexp = (exp == 0u) ? 0xFFu : (190u - (exp + 1u) / 2u);
    uint32_t est_u = (rexp << 23) | (spu_frsqest_fraction_lut[(bits >> 18) & 0x3Fu] & 0x7FFFFFu);
    return spu_fi(spu__vo(_mm_set1_epi32((int)bits)), spu__vo(_mm_set1_epi32((int)est_u)))._f32[0];
}

static inline __attribute__((always_inline)) __m128 ed_f4_ld(const uint8_t* ls, uint32_t addr) {
    return _mm_castsi128_ps(ed_ld_u32x4(ls, addr));
}

static inline __attribute__((always_inline)) void ed_f4_st(uint8_t* ls, uint32_t addr, __m128 v) {
    ed_st_u32x4(ls, addr, _mm_castps_si128(v));
}

/* Exact 112-byte DMA GET inline fast path (spu_nk_dma_copy lacks case 112u). */
static inline __attribute__((always_inline)) void ed_dma_get_112(
    spu_context* ctx, uint32_t lsa, uint32_t ea, uint32_t tag)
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
            (uint32_t)(ea - 0x10000u) <= (0xFFFF0000u - 112u) &&
            (ea >> 28) != 0xCu &&
            m_lsa + 112u <= SPU_LS_SIZE &&
            (ctx->mfc_eah | ctx->list_stall_mask |
             (uint32_t)(ctx->resident_code[0].image_id | ctx->resident_code[1].image_id |
                        ctx->resident_code[2].image_id | ctx->resident_code[3].image_id)) == 0u &&
            !(ctx->image_id == 2 && m_lsa == 0xC00u) &&
            vm_base != NULL &&
            ((g_spu_dma_fast ^ 1) | (g_spu_ovl_fast_skip ^ 1) | g_occ_live | g_spu_ls_watch_n) == 0 &&
            !(g_ab_mask & 1), 1)) {
        const uint32_t pg0 = ea >> 16;
        const uint32_t pg1 = (ea + 111u) >> 16;
        uint32_t ok = (g_vm_page_bitmap[pg0 >> 3] >> (pg0 & 7u)) & 1u;
        if (__builtin_expect(pg1 != pg0, 0))
            ok &= (g_vm_page_bitmap[pg1 >> 3] >> (pg1 & 7u)) & 1u;
        if (__builtin_expect(ok != 0u, 1)) {
            ctx->mfc_lsa = lsa;
            ctx->mfc_eal = ea;
            ctx->mfc_size = 112u;
            ctx->mfc_tag = tag & 0x1Fu;
            const uint8_t* s = vm_base + ea;
            uint8_t* d = ctx->ls + m_lsa;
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
    }
    spu_dma_get_inline(ctx, lsa, ea, 112u, tag, 64u);
}

static inline __attribute__((always_inline)) __m128i ed_shufb_i(__m128i a, __m128i b, __m128i pat) {
    return spu__vi(spu_shufb(spu__vo(a), spu__vo(b), spu__vo(pat)));
}

/* ============================================================================
 * Kernel 1: eDF40::00008140 -> 000081FC -> cases 0..10 -> 000083C8
 *   spu_nk_eDF40_8140_args: pure helper used by both 8140 and FE38.
 *   Returns 1 if handled (*dirty_out set), 0 to fall back to lifted.
 * ============================================================================ */
static inline int spu_nk_eDF40_8140_args(
    spu_context* ctx, uint32_t obj, uint32_t r94, uint32_t r5in,
    uint32_t r6in, uint32_t r84, int32_t* dirty_out, uint64_t* steps_out)
{
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t r1   = ctx->gpr[1]._u32[0];
    const uint32_t do_cmp = r6in;

    if (__builtin_expect(((r1 | r84) & 15u) != 0u || ((obj | r94 | r5in | r6in) & 3u) != 0u, 0)) return 0;
    if (__builtin_expect(obj > 0x3FE90u || r84 > 0x3FFF0u, 0)) return 0;

    const uint32_t count = ed_rd32_be(ls, obj + 312u);
    if (__builtin_expect(count == 0u, 0)) {
        *dirty_out = 0;
        *steps_out = 1u;
        return 1;
    }
    if (__builtin_expect(count > 256u, 0)) return 0;

    const uint32_t desc_end = obj + 80u + count * 12u;
    if (__builtin_expect(desc_end > SPU_LS_SIZE, 0)) return 0;

    const uint32_t slot_mul = ed_rd32_be(ls, obj + 0x150u);
    const uint32_t slot_off = slot_mul * 44u;
    const uint32_t r93 = r5in + slot_off + 4u;
    const uint32_t r92 = r6in + slot_off + 4u;
    if (__builtin_expect(((r93 | r92) & 3u) != 0u || r93 < 4u || r92 < 4u || r93 > SPU_LS_SIZE || r92 > SPU_LS_SIZE, 0)) return 0;

    const uint32_t buf_end = ed_rd32_be(ls, r84 + 4u);
    const uint32_t cur0    = ed_rd32_be(ls, r84 + 8u);
    if (__builtin_expect((cur0 & 3u) != 0u || cur0 > SPU_LS_SIZE, 0)) return 0;

    /* Atomic non-mutating pre-pass:
     *   - Verifies op <= 10 (falls back on op == 11 call to 00004A20 or op > 11 stop 0x420)
     *   - Checks bounds/alignment and computes exact command buffer bytes needed
     *   - Records changed/emit bitmask so the commit pass skips redundant compares */
    uint64_t emit_mask[4] = {0, 0, 0, 0};
    uint32_t need = 0;
    int has_tbl = 0;
    int has_op4 = 0;
    int has_op5 = 0;
    uint32_t max_src_end = r93;
    uint32_t min_src = 0xFFFFFFFFu;
    uint32_t max_prev_end = r92;
    uint32_t min_prev = 0xFFFFFFFFu;

    for (uint32_t i = 0; i < count; i++) {
        const uint32_t desc = obj + 80u + i * 12u;
        const uint32_t op   = ed_rd32_be(ls, desc + 4u);
        if (__builtin_expect(op >= 11u, 0)) return 0;
        if (op == 10u) continue;

        const uint32_t cmd_id   = ed_rd32_be(ls, desc + 8u);
        const uint32_t data_idx = ed_rd32_be(ls, desc + 12u);
        const uint32_t data_off = data_idx * 4u;
        const uint32_t src  = r93 + data_off;
        const uint32_t prev = r92 + data_off;

        const uint32_t src_sz = (op == 5u) ? 36u : 16u;
        if (__builtin_expect(src > SPU_LS_SIZE - src_sz || ((src | prev) & 3u) != 0u, 0)) return 0;
        if (do_cmp != 0u && op != 5u) {
            if (__builtin_expect(prev > SPU_LS_SIZE - 16u, 0)) return 0;
        }
        if (src < min_src) min_src = src;
        if (src + src_sz > max_src_end) max_src_end = src + src_sz;
        if (do_cmp != 0u && op != 5u) {
            if (prev < min_prev) min_prev = prev;
            if (prev + 16u > max_prev_end) max_prev_end = prev + 16u;
        }

        int emit = 1;
        if (do_cmp != 0u && op != 5u) {
            __m128i va = ed_ld_u32x4(ls, src);
            __m128i vb = ed_ld_u32x4(ls, prev);
            int m = ed_fceq4_mask(va, vb);
            switch (op) {
                case 0: case 6: emit = ((m & 0x1) == 0); break;
                case 1: case 7: emit = ((m & 0x3) != 0x3); break;
                case 2: case 8: emit = ((m & 0x7) != 0x7); break;
                case 3: case 4: case 9: emit = (m != 0xF); break;
                default: break;
            }
        }
        if (!emit) continue;

        emit_mask[i >> 6] |= (1ull << (i & 63u));
        if (op <= 3u) {
            need += 24u;
        } else if (op == 4u) {
            has_op4 = 1;
            need += 40u;
        } else if (op == 5u) {
            has_op5 = 1;
            need += 56u;
        } else {
            /* op 6, 7, 8, 9: indexed 16-byte scatter into r94 + 10896 */
            has_tbl = 1;
            if (__builtin_expect(r94 > SPU_LS_SIZE - 10896u - 4096u, 0)) return 0;
            const uint32_t base_tbl = r94 + 10640u;
            const uint32_t dst_tbl  = r94 + 10896u;
            if (__builtin_expect(cmd_id > (SPU_LS_SIZE - base_tbl - 28u) / 4u, 0)) return 0;
            const uint32_t list_off = ed_rd32_be(ls, base_tbl + cmd_id * 4u + 24u);
            if (__builtin_expect(list_off > SPU_LS_SIZE - base_tbl, 0)) return 0;
            const uint32_t list = base_tbl + list_off;
            if (__builtin_expect((list & 1u) != 0u || list > SPU_LS_SIZE - 2u, 0)) return 0;
            const uint32_t n = ed_rd16_be(ls, list);
            if (__builtin_expect(n > (SPU_LS_SIZE - list - 2u) / 2u, 0)) return 0;
            /* Ensure scatter target does not alias descriptor/data/table list */
            if (__builtin_expect(ed_ovl(dst_tbl, 4096u, obj, 80u + count * 12u) ||
                                 ed_ovl(dst_tbl, 4096u, r84, 16u) ||
                                 ed_ovl(dst_tbl, 4096u, list, 2u + n * 2u) ||
                                 ed_ovl(dst_tbl, 4096u, base_tbl + cmd_id * 4u + 24u, 4u), 0)) return 0;
        }
    }

    if (need > 0u) {
        if (__builtin_expect(cur0 + need < cur0 || cur0 + need > buf_end || cur0 + need > SPU_LS_SIZE, 0)) return 0;
        if (__builtin_expect(ed_ovl(cur0, need, r84, 16u) ||
                             ed_ovl(cur0, need, obj, 80u + count * 12u), 0)) return 0;
        if (min_src < max_src_end && __builtin_expect(ed_ovl(cur0, need, min_src, max_src_end - min_src), 0)) return 0;
        if (has_op4 && __builtin_expect(ed_ovl(cur0, need, 0x12500u, 32u), 0)) return 0;
        if (has_op5 && __builtin_expect(ed_ovl(cur0, need, 0x124D0u, 48u), 0)) return 0;
    }
    if (has_op4 || has_op5) {
        const uint32_t s_lo = has_op5 ? 0x124D0u : 0x12500u;
        const uint32_t s_hi = has_op4 ? 0x12520u : 0x12500u;
        const uint32_t s_sz = s_hi - s_lo;
        if (min_src < max_src_end && __builtin_expect(ed_ovl(s_lo, s_sz, min_src, max_src_end - min_src), 0)) return 0;
        if (min_prev < max_prev_end && __builtin_expect(ed_ovl(s_lo, s_sz, min_prev, max_prev_end - min_prev), 0)) return 0;
        if (__builtin_expect(ed_ovl(s_lo, s_sz, r84, 16u) ||
                             ed_ovl(s_lo, s_sz, obj, 80u + count * 12u), 0)) return 0;
    }
    if (has_tbl) {
        const uint32_t dst_tbl = r94 + 10896u;
        if (min_src < max_src_end && __builtin_expect(ed_ovl(dst_tbl, 4096u, min_src, max_src_end - min_src), 0)) return 0;
        if (min_prev < max_prev_end && __builtin_expect(ed_ovl(dst_tbl, 4096u, min_prev, max_prev_end - min_prev), 0)) return 0;
        if (need > 0u && __builtin_expect(ed_ovl(dst_tbl, 4096u, cur0, need), 0)) return 0;
        if ((has_op4 || has_op5) && __builtin_expect(ed_ovl(dst_tbl, 4096u, 0x124D0u, 80u), 0)) return 0;
    }

    /* Commit pass — 100% atomic, zero IBF jumps, zero cwd/shufb RMWs. */
    uint32_t cur = cur0;
    int32_t dirty = 0;

    for (uint32_t i = 0; i < count; i++) {
        if ((emit_mask[i >> 6] & (1ull << (i & 63u))) == 0ull) continue;

        const uint32_t desc     = obj + 80u + i * 12u;
        const uint32_t op       = ed_rd32_be(ls, desc + 4u);
        const uint32_t cmd_id   = ed_rd32_be(ls, desc + 8u);
        const uint32_t data_idx = ed_rd32_be(ls, desc + 12u);
        const uint32_t src      = r93 + data_idx * 4u;

        if (op <= 3u) {
            ed_wr32_be(ls, cur + 0u, 0x00141EFCu);
            ed_wr32_be(ls, cur + 4u, cmd_id);
            __m128i raw = _mm_loadu_si128((const __m128i*)(ls + src));
            _mm_storeu_si128((__m128i*)(ls + cur + 8u), raw);
            cur += 24u;
        } else if (op == 4u) {
            uint32_t a0 = ed_rd32_be(ls, src + 0u);
            uint32_t a1 = ed_rd32_be(ls, src + 4u);
            uint32_t a2 = ed_rd32_be(ls, src + 8u);
            uint32_t a3 = ed_rd32_be(ls, src + 12u);
            ed_wr32_be(ls, 0x12500u, a0);
            ed_wr32_be(ls, 0x12504u, a1);
            ed_wr32_be(ls, 0x12510u, a2);
            ed_wr32_be(ls, 0x12514u, a3);
            __m128i q0 = _mm_load_si128((const __m128i*)(ls + 0x12500u));
            __m128i q1 = _mm_load_si128((const __m128i*)(ls + 0x12510u));
            ed_wr32_be(ls, cur + 0u, 0x00241EFCu);
            ed_wr32_be(ls, cur + 4u, cmd_id);
            _mm_storeu_si128((__m128i*)(ls + cur + 8u),  q0);
            _mm_storeu_si128((__m128i*)(ls + cur + 24u), q1);
            cur += 40u;
        } else if (op == 5u) {
            for (uint32_t w = 0; w < 3u; w++) {
                ed_wr32_be(ls, 0x124D0u + w * 4u, ed_rd32_be(ls, src + w * 4u));
                ed_wr32_be(ls, 0x124E0u + w * 4u, ed_rd32_be(ls, src + 12u + w * 4u));
                ed_wr32_be(ls, 0x124F0u + w * 4u, ed_rd32_be(ls, src + 24u + w * 4u));
            }
            __m128i q0 = _mm_load_si128((const __m128i*)(ls + 0x124D0u));
            __m128i q1 = _mm_load_si128((const __m128i*)(ls + 0x124E0u));
            __m128i q2 = _mm_load_si128((const __m128i*)(ls + 0x124F0u));
            ed_wr32_be(ls, cur + 0u, 0x00341EFCu);
            ed_wr32_be(ls, cur + 4u, cmd_id);
            _mm_storeu_si128((__m128i*)(ls + cur + 8u),  q0);
            _mm_storeu_si128((__m128i*)(ls + cur + 24u), q1);
            _mm_storeu_si128((__m128i*)(ls + cur + 40u), q2);
            cur += 56u;
        } else {
            /* op 6, 7, 8, 9: rotl16(word) stored in big-endian == swap 16-bit halves per word */
            const uint32_t base_tbl = r94 + 10640u;
            const uint32_t dst_tbl  = r94 + 10896u;
            const uint32_t list_off = ed_rd32_be(ls, base_tbl + cmd_id * 4u + 24u);
            const uint32_t list = base_tbl + list_off;
            const uint32_t n = ed_rd16_be(ls, list);
            __m128i raw = _mm_loadu_si128((const __m128i*)(ls + src));
            /* In BE memory, rotating each 32-bit word by 16 bits swaps its two 16-bit halves. */
            const __m128i swap16_be = _mm_setr_epi8(2,3,0,1, 6,7,4,5, 10,11,8,9, 14,15,12,13);
            __m128i be_rot = _mm_shuffle_epi8(raw, swap16_be);
            for (uint32_t k = 0; k < n; k++) {
                uint32_t idx = ed_rd16_be(ls, list + 2u + k * 2u) & 0xFFu;
                _mm_storeu_si128((__m128i*)(ls + dst_tbl + idx * 16u), be_rot);
            }
            dirty = 1;
        }
    }

    if (cur != cur0) {
        ed_wr32_be(ls, r84 + 8u, cur);
    }
    *dirty_out = dirty;
    *steps_out = (uint64_t)count;
    return 1;
}

static inline int spu_nk_eDF40_8140(spu_context* ctx) {
    int32_t dirty = 0;
    uint64_t steps = 0;
    if (__builtin_expect(!spu_nk_eDF40_8140_args(
            ctx,
            ctx->gpr[3]._u32[0], ctx->gpr[4]._u32[0], ctx->gpr[5]._u32[0],
            ctx->gpr[6]._u32[0], ctx->gpr[7]._u32[0], &dirty, &steps), 0))
        return 0;
    ctx->gpr[3] = spu_il(dirty);
    ctx->pc = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
    ctx->steps += steps;
    return 1;
}

/* ============================================================================
 * Kernel 2: eDF40::00007298 -> 000074B0 (2.15% of w10)
 *   Returns 0=fallback, 1=jump to 0x6510, 2=jump to 0x661C.
 * ============================================================================ */
static inline int spu_nk_eDF40_7298(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t r1   = ctx->gpr[1]._u32[0];
    const uint32_t r13  = ctx->gpr[13]._u32[0];
    const uint32_t r15  = ctx->gpr[15]._u32[0];
    const uint32_t r82  = ctx->gpr[82]._u32[0];
    const uint32_t r83  = ctx->gpr[83]._u32[0];
    const uint32_t r105 = ctx->gpr[105]._u32[0];

    if (__builtin_expect(((r1 | r83 | r105) & 15u) != 0u || ((r13 | r82) & 3u) != 0u, 0)) return 0;
    if (__builtin_expect(r82 > 0x3FE94u || r13 > 0x3FFF0u || r83 > 0x3FFF0u ||
                         r1 > 0x3FF40u || r105 > 0x3FFE0u, 0)) return 0;

    const int32_t slot = (int32_t)ed_rd32_be(ls, r82 + 340u);
    if (__builtin_expect(slot < 0, 0)) {
        const u128 next_r89 = spu_ai(ctx->gpr[89], 1);
        ctx->gpr[89] = next_r89;
        ctx->gpr[84] = spu_ai(ctx->gpr[84], 4);
        if ((int32_t)r15 > (int32_t)next_r89._u32[0]) {
            const u128 next_r13 = spu_ai(ctx->gpr[13], 12);
            ctx->gpr[13] = next_r13;
            ctx->gpr[85] = next_r13;
            ctx->pc = 0x6510u;
            return 1;
        }
        ctx->pc = 0x661Cu;
        return 2;
    }

    const uint32_t buf_end = ed_rd32_be(ls, r83 + 4u);
    const uint32_t cur     = ed_rd32_be(ls, r83 + 8u);
    const uint32_t next_cur = cur + 24u;
    if (__builtin_expect((cur & 3u) != 0u || next_cur < cur || next_cur > buf_end || next_cur > SPU_LS_SIZE, 0)) return 0;
    if (__builtin_expect(ed_ovl(cur, 24u, r82, 368u) ||
                         ed_ovl(cur, 24u, r83, 16u) ||
                         ed_ovl(cur, 24u, r1, 0xC0u) ||
                         ed_ovl(cur, 24u, r105, 32u) ||
                         ed_ovl(cur, 24u, r13, 12u), 0)) return 0;

    const uint32_t col0 = ed_rd32_be(ls, r105 + 12u);
    const uint32_t col1 = ed_rd32_be(ls, r105 + 16u);
    const uint32_t col2 = ed_rd32_be(ls, r105 + 20u);

    /* Preserve exact stack writes in 00007298 (word 0 of each slot). */
    ed_wr32_be(ls, r1 + 0x50u, col0);
    ed_wr32_be(ls, r1 + 0x40u, col1);
    ed_wr32_be(ls, r1 + 0x30u, col2);
    ed_wr32_be(ls, r1 + 0x20u, col0);
    ed_wr32_be(ls, r1 + 0x80u, col1);
    ed_wr32_be(ls, r1 + 0x90u, col2);

    /* Extract top 3 bytes (b0, b1, b2) of col0, col1, col2 and scale to [-2, +2]. */
    __m128i c0 = _mm_setr_epi32((int)((col0 >> 24) & 0xFFu), (int)((col0 >> 16) & 0xFFu),
                                (int)((col0 >>  8) & 0xFFu), (int)((col0 >>  8) & 0xFFu));
    __m128i c1 = _mm_setr_epi32((int)((col1 >> 24) & 0xFFu), (int)((col1 >> 16) & 0xFFu),
                                (int)((col1 >>  8) & 0xFFu), (int)((col1 >>  8) & 0xFFu));
    __m128i c2 = _mm_setr_epi32((int)((col2 >> 24) & 0xFFu), (int)((col2 >> 16) & 0xFFu),
                                (int)((col2 >>  8) & 0xFFu), (int)((col2 >>  8) & 0xFFu));

    const uint32_t u_inv255 = 0x3B808080u;
    float f_inv255; memcpy(&f_inv255, &u_inv255, 4);
    const __m128 v_inv255 = _mm_set1_ps(f_inv255);
    const __m128 v_four   = _mm_set1_ps(4.0f);
    const __m128 v_two    = _mm_set1_ps(2.0f);
    const __m128 v_one    = _mm_set1_ps(1.0f);
    const __m128 v_zero   = _mm_setzero_ps();
    const __m128 xyz_mask = _mm_castsi128_ps(_mm_setr_epi32(-1, -1, -1, 0));

    __m128 v0 = _mm_and_ps(_mm_fmsub_ps(_mm_mul_ps(_mm_cvtepi32_ps(c0), v_inv255), v_four, v_two), xyz_mask);
    __m128 v1 = _mm_and_ps(_mm_fmsub_ps(_mm_mul_ps(_mm_cvtepi32_ps(c1), v_inv255), v_four, v_two), xyz_mask);
    __m128 v2 = _mm_and_ps(_mm_fmsub_ps(_mm_mul_ps(_mm_cvtepi32_ps(c2), v_inv255), v_four, v_two), xyz_mask);

    __m128 wx = spu__xfq(_mm_castsi128_ps(_mm_set1_epi32((int)ed_rd32_be(ls, r13 + 0u))));
    __m128 wy = spu__xfq(_mm_castsi128_ps(_mm_set1_epi32((int)ed_rd32_be(ls, r13 + 4u))));
    __m128 wz = spu__xfq(_mm_castsi128_ps(_mm_set1_epi32((int)ed_rd32_be(ls, r13 + 8u))));

    __m128 acc = _mm_fmadd_ps(wz, v2, _mm_fmadd_ps(wy, v1, _mm_mul_ps(wx, v0)));
    /* Exact SPU clamp: selb(0, selb(acc, 1, fcgt(acc, 1)), fcgt(t, 0)) */
    __m128 t = _mm_blendv_ps(acc, v_one, _mm_cmpgt_ps(acc, v_one));
    __m128 out = _mm_and_ps(t, _mm_cmpgt_ps(t, v_zero));

    const __m128i bswap = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
    __m128i out_be = _mm_shuffle_epi8(_mm_castps_si128(out), bswap);
    _mm_store_si128((__m128i*)(ls + r1 + 0xB0u), out_be);

    ed_wr32_be(ls, cur + 0u, 0x00141EFCu);
    ed_wr32_be(ls, cur + 4u, (uint32_t)slot);
    _mm_storeu_si128((__m128i*)(ls + cur + 8u), out_be);
    ed_wr32_be(ls, r83 + 8u, next_cur);

    /* Normal path (74B0) reloads loop count r15 from *(u32*)(r82 + 360) with full-quadword rotation. */
    const __m128i bswap_r15 = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
    const u128 q15 = spu__vo(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(ls + ((r82 + 360u) & 0x3FFF0u))), bswap_r15));
    const u128 new_r15 = spu_rotqby(q15, spu_il((int32_t)(r82 + 360u)));
    const u128 next_r89 = spu_ai(ctx->gpr[89], 1);
    ctx->gpr[89] = next_r89;
    ctx->gpr[84] = spu_ai(ctx->gpr[84], 4);
    ctx->steps += 2u;
    if ((int32_t)new_r15._u32[0] > (int32_t)next_r89._u32[0]) {
        const u128 next_r13 = spu_ai(ctx->gpr[13], 12);
        ctx->gpr[13] = next_r13;
        ctx->gpr[15] = new_r15;
        ctx->gpr[85] = next_r13;
        ctx->pc = 0x6510u;
        return 1;
    }
    ctx->pc = 0x661Cu;
    return 2;
}

/* ============================================================================
 * Kernel 3: eDF40::00007020 -> 000070E0 -> 00007170 -> 000071E8 (0.94% of w10)
 *   Returns 0=fallback, 1=jump to 0x6510, 2=jump to 0x661C.
 * ============================================================================ */
static inline int spu_nk_eDF40_7020(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t r1   = ctx->gpr[1]._u32[0];
    const uint32_t r13  = ctx->gpr[13]._u32[0];
    const uint32_t r15  = ctx->gpr[15]._u32[0];
    const uint32_t r82  = ctx->gpr[82]._u32[0];
    const uint32_t r83  = ctx->gpr[83]._u32[0];
    const int32_t  r100 = (int32_t)ctx->gpr[100]._u32[0];

    if (__builtin_expect(((r1 | r83) & 15u) != 0u || ((r13 | r82) & 3u) != 0u, 0)) return 0;
    if (__builtin_expect(r82 > 0x3FE94u || r13 > 0x3FFF8u || r83 > 0x3FFF0u || r1 > 0x3FF30u, 0)) return 0;

    const int32_t slot = (int32_t)ed_rd32_be(ls, r82 + 0x150u);
    if (__builtin_expect(slot < 0, 0)) {
        const u128 next_r89 = spu_ai(ctx->gpr[89], 1);
        ctx->gpr[89] = next_r89;
        ctx->gpr[84] = spu_ai(ctx->gpr[84], 4);
        if ((int32_t)r15 > (int32_t)next_r89._u32[0]) {
            const u128 next_r13 = spu_ai(ctx->gpr[13], 8);
            ctx->gpr[13] = next_r13;
            ctx->gpr[85] = next_r13;
            ctx->pc = 0x6510u;
            return 1;
        }
        ctx->pc = 0x661Cu;
        return 2;
    }

    const int32_t a = (int32_t)ed_rd32_be(ls, r13 + 0u);
    const int32_t b = (int32_t)ed_rd32_be(ls, r13 + 4u);
    const int32_t prod = (int32_t)((uint32_t)a * (uint32_t)b);
    /* Fall back on zero (hits halt assert) or INT32_MIN edge cases in signed abs/div. */
    if (__builtin_expect(a == 0 || prod == 0 ||
                         r100 == INT32_MIN || prod == INT32_MIN || a == INT32_MIN, 0)) return 0;

    const uint32_t buf_end  = ed_rd32_be(ls, r83 + 4u);
    const uint32_t cur      = ed_rd32_be(ls, r83 + 8u);
    const uint32_t next_cur = cur + 24u;
    if (__builtin_expect((cur & 3u) != 0u || next_cur < cur || next_cur > buf_end || next_cur > SPU_LS_SIZE, 0)) return 0;
    if (__builtin_expect(ed_ovl(cur, 24u, r82, 368u) ||
                         ed_ovl(cur, 24u, r83, 16u) ||
                         ed_ovl(cur, 24u, r1 + 0xC0u, 16u), 0)) return 0;

    const int32_t rem1  = r100 % prod;
    const int32_t rem2  = rem1 % a;
    const int32_t quot2 = rem1 / a;

    const float fa = (float)a;
    const float fb = (float)b;
    const float frem2  = (float)rem2;
    const float fquot2 = (float)quot2;

    const float ya = ed_frest_fi_s(fa);
    const float yb = ed_frest_fi_s(fb);

    const float p0 = frem2 * ya;
    const float e0 = __builtin_fmaf(-p0, fa, frem2);
    const float x  = __builtin_fmaf(e0, ya, p0);

    const float p1 = fquot2 * yb;
    const float e1 = __builtin_fmaf(-p1, fb, fquot2);
    const float y  = __builtin_fmaf(e1, yb, p1);

    __m128 out = _mm_setr_ps(x, y, y, y);
    const __m128i bswap = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
    __m128i out_be = _mm_shuffle_epi8(_mm_castps_si128(out), bswap);
    _mm_store_si128((__m128i*)(ls + r1 + 0xC0u), out_be);

    ed_wr32_be(ls, cur + 0u, 0x00141EFCu);
    ed_wr32_be(ls, cur + 4u, (uint32_t)slot);
    _mm_storeu_si128((__m128i*)(ls + cur + 8u), out_be);
    ed_wr32_be(ls, r83 + 8u, next_cur);

    /* Normal path (71E8) reloads loop count r15 from *(u32*)(r82 + 360) with full-quadword rotation. */
    const u128 q15 = spu__vo(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(ls + ((r82 + 360u) & 0x3FFF0u))), bswap));
    const u128 new_r15 = spu_rotqby(q15, spu_il((int32_t)(r82 + 360u)));
    const u128 next_r89 = spu_ai(ctx->gpr[89], 1);
    ctx->gpr[89] = next_r89;
    ctx->gpr[84] = spu_ai(ctx->gpr[84], 4);
    ctx->steps += 4u;
    if ((int32_t)new_r15._u32[0] > (int32_t)next_r89._u32[0]) {
        const u128 next_r13 = spu_ai(ctx->gpr[13], 8);
        ctx->gpr[13] = next_r13;
        ctx->gpr[15] = new_r15;
        ctx->gpr[85] = next_r13;
        ctx->pc = 0x6510u;
        return 1;
    }
    ctx->pc = 0x661Cu;
    return 2;
}

/* ============================================================================
 * Kernel 4: eDF40::0000FCA0 -> 0000FD68 -> 0000FDD8 -> 0000FBA8 -> 0000FBF0
 *   Fuses 3 DMA GETs (constant-size 32B fast paths + aligned block),
 *   eliminates 32-step div-by-3 setup and intermediate SPU_XFERs/spills.
 *   Returns: 0=fallback, 1=jump to 0xFE38, 2=jump to 0xFC50.
 * ============================================================================ */
static inline int spu_nk_eDF40_FCA0(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t r1      = ctx->gpr[1]._u32[0];
    const uint32_t r83     = ctx->gpr[83]._u32[0];
    const uint32_t r84     = ctx->gpr[84]._u32[0];
    const uint32_t r85_old = ctx->gpr[85]._u32[0];
    const uint32_t r86_old = ctx->gpr[86]._u32[0];
    const uint32_t r87     = ctx->gpr[87]._u32[0];
    const uint32_t r88     = ctx->gpr[88]._u32[0];
    const uint32_t r89     = ctx->gpr[89]._u32[0];
    const uint32_t r91     = ctx->gpr[91]._u32[0];
    const uint32_t r93     = ctx->gpr[93]._u32[0];

    if (__builtin_expect(((r1 | r83 | r84 | r85_old | r87 | r91) & 3u) != 0u, 0)) return 0;
    if (__builtin_expect((ctx->list_stall_mask | (ctx->event_mask & 1u)) != 0u, 0)) return 0;

    const uint32_t tag_slot0 = (r88 << 2) + r1 + 32u + 0x190u;
    const uint32_t tag_slot1 = r85_old + r1 + 32u + 0x190u;
    if (__builtin_expect(r88 > 0x4000u || r85_old > 0x10000u ||
                         tag_slot0 < r1 || tag_slot1 < r1 ||
                         tag_slot0 > SPU_LS_SIZE - 4u || tag_slot1 > SPU_LS_SIZE - 4u, 0)) return 0;
    if (__builtin_expect(r91 > SPU_LS_SIZE - 12u || r83 > SPU_LS_SIZE - 12u ||
                         r84 > SPU_LS_SIZE - 1416u, 0)) return 0;

    /* DMA #1: 32 bytes from *(r91 + 4) into r87 + (r88 << 5) + 21760 */
    const uint32_t tag0 = ed_rd32_be(ls, tag_slot0);
    const uint32_t ea0  = ed_rd32_be(ls, r91 + 4u);
    const uint32_t lsa0 = r87 + (r88 << 5) + 21760u;
    spu_dma_get_inline(ctx, lsa0, ea0, 32u, tag0, 64u);

    uint32_t r94_out = ctx->gpr[94]._u32[0];
    const uint32_t v91_0 = ed_rd32_be(ls, r91 + 0u);
    const uint32_t v83_0 = ed_rd32_be(ls, r83 + 0u);
    if (v91_0 != v83_0) {
        /* Exact signed div/rem by 3 matching FD68, UB-free for INT32_MIN. */
        const int32_t  num  = (int32_t)(r89 + 1u);
        const uint32_t anum = (num < 0) ? (0u - (uint32_t)num) : (uint32_t)num;
        int32_t rem = (int32_t)(anum % 3u);
        if (num < 0) rem = -rem;
        r94_out = (uint32_t)rem;

        const uint32_t sz1  = (ed_rd32_be(ls, r84 + 1124u) + 15u) & ~15u;
        const uint32_t lsa1 = r87 + (r94_out << 9) + 21888u;
        spu_dma_get_inline(ctx, lsa1, v91_0, sz1, tag0, 64u);
    }

    /* DMA #3 (0xFDD8): 32 bytes from *(r91 + 8) if changed vs *(r83 + 8) */
    uint32_t r92_out = r93;
    const uint32_t v83_8 = ed_rd32_be(ls, r83 + 8u);
    const uint32_t v91_8 = ed_rd32_be(ls, r91 + 8u);
    if (v83_8 != v91_8) {
        r92_out = 1u - r93;
        const uint32_t lsa2 = r87 + (r92_out << 5) + 23424u;
        spu_dma_get_inline(ctx, lsa2, v91_8, 32u, tag0, 64u);
    }

    /* Tag wait (0xFBA8 -> 0xFBF0 fast path; list_stall_mask/event_mask checked above). */
    const uint32_t tag_idx  = ed_rd32_be(ls, tag_slot1);
    const uint32_t tsh      = tag_idx & 0x3Fu;
    const uint32_t tag_mask = (tsh > 31u) ? 0u : (1u << tsh);
    ctx->mfc_tag_mask   = tag_mask;
    ctx->mfc_tag_status = tag_mask;
    ctx->int_enable     = 1;

    const uint32_t r86_out = r87 + r86_old + 21760u;
    ctx->gpr[2]  = spu_il(0xFBD8);
    ctx->gpr[3]  = spu_il(0xFBF0);
    ctx->gpr[5]  = spu_il(1);
    ctx->gpr[72] = spu_make_preferred_u32(tag_mask);
    ctx->gpr[80] = spu_make_preferred_u32(tag_mask);
    ctx->gpr[81] = spu_make_preferred_u32(tag_idx);
    ctx->gpr[82] = spu_make_preferred_u32(tag_mask);
    ctx->gpr[85] = spu_il(1);
    ctx->gpr[86] = spu_make_preferred_u32(r86_out);
    ctx->gpr[92] = spu_make_preferred_u32(r92_out);
    ctx->gpr[94] = spu_make_preferred_u32(r94_out);
    ctx->steps += 4u;

    /* 0xFBF0 branch check: byte at (r84 + 776) == 0 OR ((w0(ls[r86_out & ~15]) >> 5) & 7) == *(r84 + 1412). */
    const uint8_t flag776 = ls[(r84 + 776u) & SPU_LS_MASK];
    if (flag776 == 0u) {
        ctx->pc = 0xFE38u;
        return 1;
    }
    const uint32_t w16   = ed_rd32_be(ls, r86_out & 0x3FFF0u);
    const uint32_t r18_w = (w16 << 24) >> 29;
    const uint32_t r10_w = ed_rd32_be(ls, r84 + 1412u);
    if (r18_w == r10_w) {
        ctx->pc = 0xFE38u;
        return 1;
    }
    ctx->pc = 0xFC50u;
    return 2;
}

/* ============================================================================
 * Helper: native eDF40::00005348 -> 54D8 -> 5500 -> 5580 -> 5400 -> 5470 -> 54BC
 *   Atomic non-mutating pre-pass. Eliminates 400B stack save/restore and
 *   10 unaligned cwd/shufb RMWs per 40-byte packet.
 *   Returns 1 if handled, 0 to fall back.
 * ============================================================================ */
static inline int spu_nk_eDF40_5348_inline(
    spu_context* ctx, uint32_t r3_obj, uint32_t r4_prev, uint32_t r6_buf)
{
    uint8_t* __restrict ls = ctx->ls;
    if (__builtin_expect((r6_buf & 15u) != 0u || ((r3_obj | r4_prev) & 3u) != 0u, 0)) return 0;
    const uint32_t r81 = r3_obj + 780u;
    if (__builtin_expect(r81 > SPU_LS_SIZE - 0x54u || r6_buf > SPU_LS_SIZE - 16u, 0)) return 0;

    const uint32_t count = ed_rd32_be(ls, r81 + 0x50u);
    if (count == 0u) return 1;
    if (__builtin_expect(count > 256u, 0)) return 0;
    if (__builtin_expect(r81 + count * 8u > SPU_LS_SIZE, 0)) return 0;

    const uint32_t buf_end = ed_rd32_be(ls, r6_buf + 4u);
    const uint32_t cur0    = ed_rd32_be(ls, r6_buf + 8u);
    const uint32_t total   = count * 40u;
    if (__builtin_expect((cur0 & 3u) != 0u || cur0 + total < cur0 ||
                         cur0 + total > buf_end || cur0 + total > SPU_LS_SIZE, 0)) return 0;

    /* Pre-pass validates every source entry bounds and checks aliasing against out buffer. */
    uint32_t min_src = 0xFFFFFFFFu, max_src_end = 0u;
    for (uint32_t i = 0; i < count; i++) {
        const uint32_t idx = ed_rd32_be(ls, r81 + i * 8u + 4u);
        const uint64_t r19_64 = (uint64_t)r4_prev + (uint64_t)idx * 44ull;
        if (__builtin_expect(r19_64 > (uint64_t)(SPU_LS_SIZE - 40u), 0)) return 0;
        const uint32_t r19 = (uint32_t)r19_64;
        if (r19 + 4u < min_src) min_src = r19 + 4u;
        if (r19 + 40u > max_src_end) max_src_end = r19 + 40u;
    }
    if (__builtin_expect(ed_ovl(cur0, total, r6_buf, 16u) ||
                         ed_ovl(cur0, total, r81, 0x54u) ||
                         ed_ovl(cur0, total, r81, count * 8u) ||
                         (min_src < max_src_end && ed_ovl(cur0, total, min_src, max_src_end - min_src)), 0))
        return 0;

    uint32_t cur = cur0;
    for (uint32_t i = 0; i < count; i++) {
        const uint32_t tag = ed_rd32_be(ls, r81 + i * 8u + 0u);
        const uint32_t idx = ed_rd32_be(ls, r81 + i * 8u + 4u);
        const uint32_t r19 = r4_prev + idx * 44u;
        const uint32_t hdr0 = ((tag << 5) + 6656u) | 0x001C0000u;
        const uint32_t hdr1 = ((tag << 2) + 6208u) | 0x00040000u;
        ed_wr32_be(ls, cur + 0u, hdr0);
        memcpy(ls + cur + 4u, ls + r19 + 4u, 28u);
        ed_wr32_be(ls, cur + 32u, hdr1);
        ed_wr32_be(ls, cur + 36u, ed_rd32_be(ls, r19 + 36u));
        cur += 40u;
    }
    ed_wr32_be(ls, r6_buf + 8u, cur);
    return 1;
}

/* ============================================================================
 * Kernel 6 (shared body): eDF40::00010000 -> 0x10318 / 0x102E0
 *   SSE4.1/FMA3 matrix transpose + 3x4*3x4 multiply + vector transform.
 *   Returns: 0=fallback (e.g. C2F8 fallthrough), 1=jump to 0x10318, 2=jump to 0x102E0.
 * ============================================================================ */
static inline __attribute__((always_inline)) int ed_10000_body(
    spu_context* ctx, uint32_t r1, uint32_t r84, uint32_t r19,
    __m128i q29, __m128i q82, __m128i q42, __m128i q44, __m128i q53)
{
    uint8_t* __restrict ls = ctx->ls;
    if (__builtin_expect((r1 & 15u) != 0u || (r84 & 3u) != 0u, 0)) return 0;
    if (__builtin_expect(r1 > SPU_LS_SIZE - 0x280u || r84 > SPU_LS_SIZE - 780u, 0)) return 0;

    /* Check branch condition first so return 0 is 100% side-effect-free.
     * Exact match to 0x10000:
     *   byte1 != 0             -> 0x10318 (B2C8)
     *   byte1 == 0 && byte2==0 -> 0x102E0 (9838)
     *   byte1 == 0 && byte2!=0 -> fallthrough to C2F8 (return 0) */
    const uint32_t b1_addr = (r84 + 772u) & SPU_LS_MASK;
    const uint32_t b2_addr = (r84 + 773u) & SPU_LS_MASK;
    if (__builtin_expect(r19 != r84 + 772u, 0)) return 0;
    const uint8_t byte1 = ls[b1_addr];
    const uint8_t byte2 = (byte1 == 0u) ? ls[b2_addr] : 0u;
    if (__builtin_expect(byte1 == 0u && byte2 != 0u, 0)) return 0;

    const __m128i q10   = ed_ld_u32x4(ls, 0x12170u);
    const __m128i q103  = spu__vi(ctx->gpr[103]);
    const __m128i q23   = ed_ld_u32x4(ls, 0x12870u);
    const __m128  m20   = spu__xfq(ed_f4_ld(ls, 0x127D0u));
    const __m128  m72   = spu__xfq(ed_f4_ld(ls, 0x127E0u));
    const __m128  m61   = spu__xfq(ed_f4_ld(ls, 0x127F0u));
    const __m128  m37   = spu__xfq(ed_f4_ld(ls, 0x12800u));
    const __m128  m49   = spu__xfq(ed_f4_ld(ls, (r84 + 0xB0u) & 0x3FFF0u));

    /* Fast SSE4.1 transpose when 0x12160/0x12170 are standard mergeh/mergel masks. */
    const __m128i std_mh = _mm_setr_epi8(0,1,2,3, 16,17,18,19, 4,5,6,7, 20,21,22,23);
    const __m128i std_ml = _mm_setr_epi8(8,9,10,11, 24,25,26,27, 12,13,14,15, 28,29,30,31);
    const __m128i bswap  = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
    const __m128i std_mh_be = _mm_shuffle_epi8(std_mh, bswap);
    const __m128i std_ml_be = _mm_shuffle_epi8(std_ml, bswap);

    __m128i c0i, c1i, c2i, c3i;
    if (__builtin_expect(
            _mm_movemask_epi8(_mm_cmpeq_epi8(q29, std_mh_be)) == 0xFFFF &&
            _mm_movemask_epi8(_mm_cmpeq_epi8(q10, std_ml_be)) == 0xFFFF, 1)) {
        __m128i t0 = _mm_unpacklo_epi32(q82, q44);
        __m128i t1 = _mm_unpacklo_epi32(q42, q103);
        __m128i t2 = _mm_unpackhi_epi32(q82, q44);
        __m128i t3 = _mm_unpackhi_epi32(q42, q103);
        c0i = _mm_unpacklo_epi32(t0, t1);
        c1i = _mm_unpackhi_epi32(t0, t1);
        c2i = _mm_unpacklo_epi32(t2, t3);
        c3i = _mm_unpackhi_epi32(t2, t3);
    } else {
        __m128i r45 = ed_shufb_i(q82, q44,  q29);
        __m128i r46 = ed_shufb_i(q42, q103, q29);
        __m128i r6  = ed_shufb_i(q82, q44,  q10);
        __m128i r28 = ed_shufb_i(q42, q103, q10);
        c0i = ed_shufb_i(r45, r46, q29);
        c1i = ed_shufb_i(r45, r46, q10);
        c2i = ed_shufb_i(r6,  r28, q29);
        c3i = ed_shufb_i(r6,  r28, q10);
    }

    const __m128 c0 = _mm_castsi128_ps(c0i);
    const __m128 c1 = _mm_castsi128_ps(c1i);
    const __m128 c2 = _mm_castsi128_ps(c2i);
    const __m128 c3 = _mm_castsi128_ps(c3i);

    __m128 r70 = _mm_fmadd_ps(m61, spu__xfq(_mm_shuffle_ps(c0, c0, _MM_SHUFFLE(2,2,2,2))),
                 _mm_fmadd_ps(m72, spu__xfq(_mm_shuffle_ps(c0, c0, _MM_SHUFFLE(1,1,1,1))),
                              _mm_mul_ps(m20, spu__xfq(_mm_shuffle_ps(c0, c0, _MM_SHUFFLE(0,0,0,0))))));
    __m128 r80 = _mm_fmadd_ps(m61, spu__xfq(_mm_shuffle_ps(c1, c1, _MM_SHUFFLE(2,2,2,2))),
                 _mm_fmadd_ps(m72, spu__xfq(_mm_shuffle_ps(c1, c1, _MM_SHUFFLE(1,1,1,1))),
                              _mm_mul_ps(m20, spu__xfq(_mm_shuffle_ps(c1, c1, _MM_SHUFFLE(0,0,0,0))))));
    __m128 r52 = _mm_fmadd_ps(m61, spu__xfq(_mm_shuffle_ps(c2, c2, _MM_SHUFFLE(2,2,2,2))),
                 _mm_fmadd_ps(m72, spu__xfq(_mm_shuffle_ps(c2, c2, _MM_SHUFFLE(1,1,1,1))),
                              _mm_mul_ps(m20, spu__xfq(_mm_shuffle_ps(c2, c2, _MM_SHUFFLE(0,0,0,0))))));
    __m128 r55 = _mm_fmadd_ps(m61, spu__xfq(_mm_shuffle_ps(c3, c3, _MM_SHUFFLE(2,2,2,2))),
                 _mm_fmadd_ps(m72, spu__xfq(_mm_shuffle_ps(c3, c3, _MM_SHUFFLE(1,1,1,1))),
                              _mm_mul_ps(m20, spu__xfq(_mm_shuffle_ps(c3, c3, _MM_SHUFFLE(0,0,0,0))))));

    /* r3 = (q53[2], q53[3], q23[0], 0.0f) */
    const __m128 r3  = _mm_castsi128_ps(_mm_setr_epi32(
        _mm_extract_epi32(q53, 2), _mm_extract_epi32(q53, 3), _mm_extract_epi32(q23, 0), 0));
    const __m128 v3x = spu__xfq(_mm_shuffle_ps(r3, r3, _MM_SHUFFLE(0,0,0,0)));
    const __m128 v3y = spu__xfq(_mm_shuffle_ps(r3, r3, _MM_SHUFFLE(1,1,1,1)));
    const __m128 v3z = spu__xfq(_mm_shuffle_ps(r3, r3, _MM_SHUFFLE(2,2,2,2)));

    __m128 r51 = _mm_fmadd_ps(r52, v3z, _mm_fmadd_ps(r80, v3y, _mm_mul_ps(r70, v3x)));
    __m128 r50 = _mm_add_ps(r55, m37);
    __m128 r48 = _mm_add_ps(r50, r51);
    __m128 r45 = _mm_sub_ps(r48, m49);
    const __m128 lane3_mask = _mm_castsi128_ps(_mm_setr_epi32(0, 0, 0, -1));
    __m128 r44 = _mm_blendv_ps(r45, _mm_set1_ps(1.0f), lane3_mask);

    ed_f4_st(ls, r1 + 0x240u, r70);
    ed_f4_st(ls, r1 + 0x250u, r80);
    ed_f4_st(ls, r1 + 0x260u, r52);
    ed_f4_st(ls, r1 + 0x270u, r44);

    ctx->gpr[2]  = spu_fsmbi(0xFFF0);
    ctx->gpr[3]  = spu__vo(_mm_castps_si128(r3));
    ctx->gpr[83] = spu__vo(_mm_setr_epi32(
        _mm_extract_epi32(q53, 2), _mm_extract_epi32(q53, 3),
        _mm_extract_epi32(q23, 0), _mm_extract_epi32(q23, 0)));
    ctx->gpr[93] = spu_rotqbyi(spu__vo(c0i), 8);
    ctx->steps += 2u;

    if (byte1 != 0u) {
        ctx->gpr[80] = spu__vo(_mm_castps_si128(r80));
        ctx->gpr[82] = spu_xsbh(spu_ceqbi(spu_il(byte1), 0));
        ctx->pc = 0x10318u;
        return 1;
    }
    ctx->gpr[80] = spu_il(773);
    ctx->gpr[82] = spu_xsbh(spu_ceqbi(spu_il(byte1), 0));
    ctx->pc = 0x102E0u;
    return 2;
}

static inline int spu_nk_eDF40_10000(spu_context* ctx) {
    return ed_10000_body(
        ctx,
        ctx->gpr[1]._u32[0], ctx->gpr[84]._u32[0], ctx->gpr[19]._u32[0],
        spu__vi(ctx->gpr[29]), spu__vi(ctx->gpr[82]), spu__vi(ctx->gpr[42]),
        spu__vi(ctx->gpr[44]), spu__vi(ctx->gpr[53]));
}

/* ============================================================================
 * Kernel 5: eDF40::0000FE38 -> 00005348 -> 00008140 -> 0000FF40 -> 0000FFD0
 *           -> 00010000
 *   3 constant-size DMA GETs (incl. inline SSE4.1 112B), native 5348, direct
 *   native 8140 (zero spu_drain_call), tag wait, and fused 10000 matrix prep.
 *   Returns: 0=fallback to 0xFE38, 1=jump to 0x10318, 2=jump to 0xFF40,
 *            3=jump to 0x102E0, 4=jump to 0x10000.
 * ============================================================================ */
static inline int spu_nk_eDF40_FE38(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t r1       = ctx->gpr[1]._u32[0];
    const uint32_t tag_r81  = ctx->gpr[81]._u32[0];
    const uint32_t tag_mask = ctx->gpr[82]._u32[0];
    const uint32_t r83      = ctx->gpr[83]._u32[0];
    const uint32_t r84      = ctx->gpr[84]._u32[0];
    const uint32_t r86      = ctx->gpr[86]._u32[0];
    const uint32_t r87      = ctx->gpr[87]._u32[0];
    const uint32_t r89_old  = ctx->gpr[89]._u32[0];
    const uint32_t r93_old  = ctx->gpr[93]._u32[0];
    const uint32_t r99_old  = ctx->gpr[99]._u32[0];
    const uint32_t r100_old = ctx->gpr[100]._u32[0];
    const uint32_t r102     = ctx->gpr[102]._u32[0];

    if (__builtin_expect(((r1 | r84 | r86 | r102) & 15u) != 0u ||
                         ((r83 | r87 | r99_old) & 3u) != 0u, 0)) return 0;
    if (__builtin_expect(r1 > SPU_LS_SIZE - 0x280u || r86 > SPU_LS_SIZE - 16u ||
                         r83 > SPU_LS_SIZE - 4u || r84 > SPU_LS_SIZE - 1132u, 0)) return 0;
    /* Ensure the 3 DMA targets (0x127D0..0x128B0) do not alias r86/r83/r84 so rollback is safe. */
    if (__builtin_expect(ed_ovl(0x127D0u, 0xE0u, r86, 16u) ||
                         ed_ovl(0x127D0u, 0xE0u, r83, 4u) ||
                         ed_ovl(0x127D0u, 0xE0u, r84, 1132u) ||
                         ed_ovl(0x127D0u, 0xE0u, r102, 16u), 0)) return 0;

    const uint32_t r85_new = r87 + (r89_old << 9) + 21888u;
    if (__builtin_expect((r85_new & 3u) != 0u, 0)) return 0;

    /* 3 constant-size DMA GETs: 112B @ 0x12840, 48B @ 0x12810, 64B @ 0x127D0. */
    const uint32_t ea0 = ed_rd32_be(ls, r86 + 4u) & ~15u;
    const uint32_t ea1 = ed_rd32_be(ls, r86 + 8u);
    const uint32_t ea2 = ed_rd32_be(ls, r86 + 12u);
    ed_dma_get_112(ctx, 0x12840u, ea0, tag_r81);
    spu_dma_get_inline(ctx, 0x12810u, ea1, 48u, tag_r81, 64u);
    spu_dma_get_inline(ctx, 0x127D0u, ea2, 64u, tag_r81, 64u);

    uint32_t r89_new  = 0u;
    uint32_t r99_new  = r99_old;
    uint32_t r100_new = r100_old;
    uint64_t extra_steps = 0u;

    const uint32_t v83 = ed_rd32_be(ls, r83);
    if (v83 != r100_old) {
        const uint32_t saved_cur = ed_rd32_be(ls, r102 + 8u);
        if (__builtin_expect(!spu_nk_eDF40_5348_inline(ctx, r84, r85_new, r102), 0)) return 0;
        int32_t dirty = 0;
        uint64_t s8140 = 0;
        if (__builtin_expect(!spu_nk_eDF40_8140_args(
                ctx, r84 + 780u, r84, r85_new, r99_old, r102, &dirty, &s8140), 0)) {
            /* Roll back ls[r102 + 8] so lifted 0000FE38 does not duplicate 5348 texture packets! */
            ed_wr32_be(ls, r102 + 8u, saved_cur);
            return 0;
        }
        extra_steps += s8140;
        r89_new = ((dirty & 0xFF) != 0) ? 1u : 0u;
        const uint8_t flg776 = ls[(r84 + 776u) & SPU_LS_MASK];
        if (flg776 == 0u) {
            r100_new = ed_rd32_be(ls, r83);
            r99_new  = r85_new;
        }
    }

    ctx->gpr[85]  = spu_make_preferred_u32(r85_new);
    ctx->gpr[89]  = spu_make_preferred_u32(r89_new);
    ctx->gpr[99]  = spu_make_preferred_u32(r99_new);
    ctx->gpr[100] = spu_make_preferred_u32(r100_new);
    ctx->steps += extra_steps + 2u;

    /* 0xFF40: check *(int32_t*)(r84 + 1128) > 0 (rare call to 0x63D8). */
    const int32_t cond_1128 = (int32_t)ed_rd32_be(ls, r84 + 1128u);
    if (__builtin_expect(cond_1128 > 0 || (ctx->list_stall_mask | (ctx->event_mask & 1u)) != 0u, 0)) {
        ctx->pc = 0xFF40u;
        return 2;
    }

    /* 0xFF40 -> 0xFFD0 fast tag wait. */
    const uint32_t r81_new = r87 + (r93_old << 5) + 23424u;
    ctx->mfc_tag_mask   = tag_mask;
    ctx->mfc_tag_status = tag_mask;
    ctx->int_enable     = 1;
    ctx->gpr[81] = spu_make_preferred_u32(r81_new);
    ctx->gpr[93] = spu_il(0);
    ctx->gpr[42] = spu_make_preferred_u32(tag_mask);

    /* Load 0xFFD0 tail inputs and run 0x10000 body inline (zero SPU_XFER). */
    const __m128i q29 = ed_ld_u32x4(ls, 0x12160u);
    const __m128i q82 = ed_ld_u32x4(ls, 0x12810u);
    const __m128i q44 = ed_ld_u32x4(ls, 0x12830u);
    const __m128i q42 = ed_ld_u32x4(ls, 0x12820u);
    const __m128i q53 = ed_ld_u32x4(ls, 0x12860u);
    const uint32_t r19 = r84 + 772u;

    int rc10 = ed_10000_body(ctx, r1, r84, r19, q29, q82, q42, q44, q53);
    if (__builtin_expect(rc10 == 1, 1)) return 1; /* 0x10318 */
    if (rc10 == 2) return 3;                      /* 0x102E0 */

    /* Rare fallback to 0x10000 (e.g. C2F8 fallthrough). */
    ctx->gpr[2]  = spu_il(0xFFD0);
    ctx->gpr[19] = spu_make_preferred_u32(r19);
    ctx->gpr[29] = spu__vo(q29);
    ctx->gpr[42] = spu__vo(q42);
    ctx->gpr[44] = spu__vo(q44);
    ctx->gpr[47] = spu_ilhu(0x3F80);
    ctx->gpr[48] = spu_il(772);
    ctx->gpr[50] = spu_il(0);
    ctx->gpr[53] = spu__vo(q53);
    ctx->gpr[65] = spu_ila(0x10203);
    ctx->gpr[82] = spu__vo(q82);
    ctx->pc = 0x10000u;
    return 4;
}

/* ============================================================================
 * Kernel 7: eDF40::0000B398 -> 0000B530 -> [0000BC68] -> 0000B668 -> 0000B688
 *           -> 0000B834 -> 0000BB08 -> 0000B498
 *   Fuses 4x4 cache compare, 4x4 matmul (+ optional BC68 post-mul),
 *   72B BE packet emit, cofactor inverse-transpose + 3x frsqest/fi/NR,
 *   and 56B BE packet emit.
 *   Returns: 0=fallback, 1=jump to 0xB498, 2=jump to 0xBD88, 3=jump to 0xBD60.
 * ============================================================================ */
static inline int spu_nk_eDF40_B398(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t r1  = ctx->gpr[1]._u32[0];
    const uint32_t r9  = ctx->gpr[9]._u32[0];
    const uint32_t r80 = ctx->gpr[80]._u32[0];
    const uint32_t r81 = ctx->gpr[81]._u32[0];
    const uint32_t r83 = ctx->gpr[83]._u32[0];
    const uint32_t r84 = ctx->gpr[84]._u32[0];
    const uint32_t r85 = ctx->gpr[85]._u32[0];

    if (__builtin_expect(((r1 | r9 | r80 | r81 | r83 | r84 | r85) & 15u) != 0u, 0)) return 0;
    if (__builtin_expect(r1 > SPU_LS_SIZE - 0xB0u || r80 > SPU_LS_SIZE - 64u ||
                         r9 > SPU_LS_SIZE - 21680u || r84 > SPU_LS_SIZE - 21632u ||
                         r85 > SPU_LS_SIZE - 1344u || r81 > SPU_LS_SIZE - 16u ||
                         r83 > SPU_LS_SIZE - 16u, 0)) return 0;

    const uint32_t r18 = r9 + 21616u;
    const uint32_t c0_dst = r84 + 21616u;
    const uint32_t r88 = r85 + 1152u;

    /* Load 4x4 A (r80) and cached 4x4 C (r9 + 21616). */
    const __m128i A0i = ed_ld_u32x4(ls, r80 +  0u);
    const __m128i A1i = ed_ld_u32x4(ls, r80 + 16u);
    const __m128i A2i = ed_ld_u32x4(ls, r80 + 32u);
    const __m128i A3i = ed_ld_u32x4(ls, r80 + 48u);
    const __m128i C0i = ed_ld_u32x4(ls, r18 +  0u);
    const __m128i C1i = ed_ld_u32x4(ls, r18 + 16u);
    const __m128i C2i = ed_ld_u32x4(ls, r18 + 32u);
    const __m128i C3i = ed_ld_u32x4(ls, r18 + 48u);

    /* Compare rows with lane 3 replaced by lane 2 (exact match to B398 selb+fceq). */
    const int eq =
        (ed_fceq4_mask(_mm_shuffle_epi32(A0i, _MM_SHUFFLE(2,2,1,0)),
                       _mm_shuffle_epi32(C0i, _MM_SHUFFLE(2,2,1,0))) &
         ed_fceq4_mask(_mm_shuffle_epi32(A1i, _MM_SHUFFLE(2,2,1,0)),
                       _mm_shuffle_epi32(C1i, _MM_SHUFFLE(2,2,1,0))) &
         ed_fceq4_mask(_mm_shuffle_epi32(A2i, _MM_SHUFFLE(2,2,1,0)),
                       _mm_shuffle_epi32(C2i, _MM_SHUFFLE(2,2,1,0))) &
         ed_fceq4_mask(_mm_shuffle_epi32(A3i, _MM_SHUFFLE(2,2,1,0)),
                       _mm_shuffle_epi32(C3i, _MM_SHUFFLE(2,2,1,0)))) == 0xF;

    if (eq) {
        ctx->gpr[17] = spu__vo(A0i);
        ctx->gpr[18] = spu_make_preferred_u32(r18);
        ctx->gpr[19] = spu_il(21616);
        ctx->gpr[21] = spu_ila(0x10203);
        ctx->gpr[22] = spu_fsmbi(0xF);
        ctx->gpr[88] = spu_make_preferred_u32(r88);
        ctx->pc = 0xB498u;
        ctx->steps += 1u;
        return 1;
    }

    const uint32_t buf_end = ed_rd32_be(ls, r81 + 4u);
    const uint32_t cur0    = ed_rd32_be(ls, r81 + 8u);
    if (__builtin_expect((cur0 & 3u) != 0u, 0)) return 0;

    /* Pre-check aliasing before any LS writes so return 0 is 100% atomic. */
    if (__builtin_expect(
            ed_ovl(c0_dst, 16u, r80, 64u) || ed_ovl(r18 + 16u, 48u, r80, 64u) ||
            ed_ovl(c0_dst, 16u, r85 + 112u, 144u) || ed_ovl(r18 + 16u, 48u, r85 + 112u, 144u) ||
            ed_ovl(c0_dst, 16u, r88, 192u) || ed_ovl(r18 + 16u, 48u, r88, 192u) ||
            ed_ovl(c0_dst, 16u, r81, 16u) || ed_ovl(r18 + 16u, 48u, r81, 16u) ||
            ed_ovl(c0_dst, 16u, r83, 16u) || ed_ovl(r18 + 16u, 48u, r83, 16u) ||
            ed_ovl(c0_dst, 16u, r1, 0xB0u) || ed_ovl(r18 + 16u, 48u, r1, 0xB0u) ||
            ed_ovl(r1, 0xB0u, r80, 64u) || ed_ovl(r1, 0xB0u, r85 + 112u, 144u) ||
            ed_ovl(r1, 0xB0u, r88, 192u) || ed_ovl(r1, 0xB0u, r81, 16u) ||
            ed_ovl(r1, 0xB0u, r83, 16u) ||
            ed_ovl(c0_dst, 16u, 0x12160u, 0xB0u) || ed_ovl(r18 + 16u, 48u, 0x12160u, 0xB0u) ||
            ed_ovl(r1, 0xB0u, 0x12160u, 0xB0u) ||
            ed_ovl(c0_dst, 16u, 0x12490u, 16u) || ed_ovl(r18 + 16u, 48u, 0x12490u, 16u) ||
            ed_ovl(r1, 0xB0u, 0x12490u, 16u), 0))
        return 0;

    if (cur0 + 72u >= cur0 && cur0 + 72u <= buf_end && cur0 + 72u <= SPU_LS_SIZE) {
        const uint32_t chk_sz = (cur0 + 128u >= cur0 && cur0 + 128u <= buf_end && cur0 + 128u <= SPU_LS_SIZE) ? 128u : 72u;
        if (__builtin_expect(
                ed_ovl(cur0, chk_sz, r80, 64u) || ed_ovl(cur0, chk_sz, r81, 16u) ||
                ed_ovl(cur0, chk_sz, r83, 16u) || ed_ovl(cur0, chk_sz, r85 + 112u, 144u) ||
                ed_ovl(cur0, chk_sz, r88, 192u) || ed_ovl(cur0, chk_sz, r1, 0xB0u) ||
                ed_ovl(cur0, chk_sz, c0_dst, 16u) || ed_ovl(cur0, chk_sz, r18 + 16u, 48u) ||
                ed_ovl(cur0, chk_sz, 0x12160u, 0xB0u) || ed_ovl(cur0, chk_sz, 0x12490u, 16u), 0))
            return 0;
    }

    /* 0xB530: update cached 4x4 matrix. */
    ed_st_u32x4(ls, c0_dst, A0i);
    ed_st_u32x4(ls, r18 + 16u, A1i);
    ed_st_u32x4(ls, r18 + 32u, A2i);
    ed_st_u32x4(ls, r18 + 48u, A3i);

    const __m128 xyz_mask   = _mm_castsi128_ps(_mm_setr_epi32(-1, -1, -1, 0));
    const __m128 lane3_mask = _mm_castsi128_ps(_mm_setr_epi32(0, 0, 0, -1));
    const __m128 A0m = _mm_and_ps(_mm_castsi128_ps(A0i), xyz_mask);
    const __m128 A1m = _mm_and_ps(_mm_castsi128_ps(A1i), xyz_mask);
    const __m128 A2m = _mm_and_ps(_mm_castsi128_ps(A2i), xyz_mask);
    const __m128 A3m = _mm_blendv_ps(_mm_castsi128_ps(A3i), _mm_set1_ps(1.0f), lane3_mask);

    const __m128 B0 = spu__xfq(ed_f4_ld(ls, r85 + 112u));
    const __m128 B1 = spu__xfq(ed_f4_ld(ls, r85 + 128u));
    const __m128 B2 = spu__xfq(ed_f4_ld(ls, r85 + 144u));
    const __m128 B3 = spu__xfq(ed_f4_ld(ls, r85 + 160u));

    __m128 M0 = _mm_fmadd_ps(B3, spu__xfq(_mm_shuffle_ps(A0m, A0m, _MM_SHUFFLE(3,3,3,3))),
                _mm_fmadd_ps(B2, spu__xfq(_mm_shuffle_ps(A0m, A0m, _MM_SHUFFLE(2,2,2,2))),
                _mm_fmadd_ps(B1, spu__xfq(_mm_shuffle_ps(A0m, A0m, _MM_SHUFFLE(1,1,1,1))),
                             _mm_mul_ps(B0, spu__xfq(_mm_shuffle_ps(A0m, A0m, _MM_SHUFFLE(0,0,0,0)))))));
    __m128 M1 = _mm_fmadd_ps(B3, spu__xfq(_mm_shuffle_ps(A1m, A1m, _MM_SHUFFLE(3,3,3,3))),
                _mm_fmadd_ps(B2, spu__xfq(_mm_shuffle_ps(A1m, A1m, _MM_SHUFFLE(2,2,2,2))),
                _mm_fmadd_ps(B1, spu__xfq(_mm_shuffle_ps(A1m, A1m, _MM_SHUFFLE(1,1,1,1))),
                             _mm_mul_ps(B0, spu__xfq(_mm_shuffle_ps(A1m, A1m, _MM_SHUFFLE(0,0,0,0)))))));
    __m128 M2 = _mm_fmadd_ps(B3, spu__xfq(_mm_shuffle_ps(A2m, A2m, _MM_SHUFFLE(3,3,3,3))),
                _mm_fmadd_ps(B2, spu__xfq(_mm_shuffle_ps(A2m, A2m, _MM_SHUFFLE(2,2,2,2))),
                _mm_fmadd_ps(B1, spu__xfq(_mm_shuffle_ps(A2m, A2m, _MM_SHUFFLE(1,1,1,1))),
                             _mm_mul_ps(B0, spu__xfq(_mm_shuffle_ps(A2m, A2m, _MM_SHUFFLE(0,0,0,0)))))));
    __m128 M3 = _mm_fmadd_ps(B3, spu__xfq(_mm_shuffle_ps(A3m, A3m, _MM_SHUFFLE(3,3,3,3))),
                _mm_fmadd_ps(B2, spu__xfq(_mm_shuffle_ps(A3m, A3m, _MM_SHUFFLE(2,2,2,2))),
                _mm_fmadd_ps(B1, spu__xfq(_mm_shuffle_ps(A3m, A3m, _MM_SHUFFLE(1,1,1,1))),
                             _mm_mul_ps(B0, spu__xfq(_mm_shuffle_ps(A3m, A3m, _MM_SHUFFLE(0,0,0,0)))))));

    /* Optional 0xBC68 post-multiply when (ls[r88 + 0x17] & ls[r83 + 0] & 0x20) != 0. */
    const uint8_t bc68_flg = (uint8_t)(ls[r88 + 0x17u] & ls[r83 + 0u] & 0x20u);
    if (__builtin_expect(bc68_flg != 0u, 0)) {
        const __m128 K0 = spu__xfq(ed_f4_ld(ls, 0x121D0u));
        const __m128 K1 = spu__xfq(ed_f4_ld(ls, 0x121E0u));
        const __m128 K2 = spu__xfq(ed_f4_ld(ls, 0x121F0u));
        __m128i K3i = ed_ld_u32x4(ls, 0x12200u);
        K3i = _mm_insert_epi32(K3i, (int)0x3AC49BA5u, 2);
        const __m128 K3 = spu__xfq(_mm_castsi128_ps(K3i));
        __m128 N0 = _mm_fmadd_ps(K3, spu__xfq(_mm_shuffle_ps(M0, M0, _MM_SHUFFLE(3,3,3,3))),
                    _mm_fmadd_ps(K2, spu__xfq(_mm_shuffle_ps(M0, M0, _MM_SHUFFLE(2,2,2,2))),
                    _mm_fmadd_ps(K1, spu__xfq(_mm_shuffle_ps(M0, M0, _MM_SHUFFLE(1,1,1,1))),
                                 _mm_mul_ps(K0, spu__xfq(_mm_shuffle_ps(M0, M0, _MM_SHUFFLE(0,0,0,0)))))));
        __m128 N1 = _mm_fmadd_ps(K3, spu__xfq(_mm_shuffle_ps(M1, M1, _MM_SHUFFLE(3,3,3,3))),
                    _mm_fmadd_ps(K2, spu__xfq(_mm_shuffle_ps(M1, M1, _MM_SHUFFLE(2,2,2,2))),
                    _mm_fmadd_ps(K1, spu__xfq(_mm_shuffle_ps(M1, M1, _MM_SHUFFLE(1,1,1,1))),
                                 _mm_mul_ps(K0, spu__xfq(_mm_shuffle_ps(M1, M1, _MM_SHUFFLE(0,0,0,0)))))));
        __m128 N2 = _mm_fmadd_ps(K3, spu__xfq(_mm_shuffle_ps(M2, M2, _MM_SHUFFLE(3,3,3,3))),
                    _mm_fmadd_ps(K2, spu__xfq(_mm_shuffle_ps(M2, M2, _MM_SHUFFLE(2,2,2,2))),
                    _mm_fmadd_ps(K1, spu__xfq(_mm_shuffle_ps(M2, M2, _MM_SHUFFLE(1,1,1,1))),
                                 _mm_mul_ps(K0, spu__xfq(_mm_shuffle_ps(M2, M2, _MM_SHUFFLE(0,0,0,0)))))));
        __m128 N3 = _mm_fmadd_ps(K3, spu__xfq(_mm_shuffle_ps(M3, M3, _MM_SHUFFLE(3,3,3,3))),
                    _mm_fmadd_ps(K2, spu__xfq(_mm_shuffle_ps(M3, M3, _MM_SHUFFLE(2,2,2,2))),
                    _mm_fmadd_ps(K1, spu__xfq(_mm_shuffle_ps(M3, M3, _MM_SHUFFLE(1,1,1,1))),
                                 _mm_mul_ps(K0, spu__xfq(_mm_shuffle_ps(M3, M3, _MM_SHUFFLE(0,0,0,0)))))));
        M0 = N0; M1 = N1; M2 = N2; M3 = N3;
    }

    ed_f4_st(ls, r1 + 0x30u, M0);
    ed_f4_st(ls, r1 + 0x40u, M1);
    ed_f4_st(ls, r1 + 0x50u, M2);
    ed_f4_st(ls, r1 + 0x60u, M3);

    /* 0xB668: check 72-byte packet space. */
    const uint32_t cmd_id = ed_rd32_be(ls, r88 + 0x1Cu);
    const uint32_t cur1   = cur0 + 72u;
    ctx->gpr[88] = spu_make_preferred_u32(r88);
    if (__builtin_expect(cur1 < cur0 || cur1 > buf_end || cur1 > SPU_LS_SIZE, 0)) {
        ctx->gpr[18] = spu_clgt(spu_make_preferred_u32(cur1), spu_make_preferred_u32(buf_end));
        ctx->gpr[23] = spu_make_preferred_u32(cur1);
        ctx->gpr[87] = spu_make_preferred_u32(cmd_id);
        ctx->pc = 0xBD88u;
        ctx->steps += 2u;
        return 2;
    }

    /* 0xB688: direct big-endian 72-byte command emit (replaces 18 cwd/shufb RMWs). */
    ed_wr32_be(ls, cur0 +  0u, 0x00441EFCu);
    ed_wr32_be(ls, cur0 +  4u, cmd_id);
    ed_f4_st(ls, cur0 +  8u, M0);
    ed_f4_st(ls, cur0 + 24u, M1);
    ed_f4_st(ls, cur0 + 40u, M2);
    ed_f4_st(ls, cur0 + 56u, M3);
    ed_wr32_be(ls, r81 + 8u, cur1);

    /* 0xB834: check *(int32_t*)(r88 + 0x30) >= 0. */
    const uint32_t r87_u = ed_rd32_be(ls, r88 + 0x30u);
    if ((int32_t)r87_u < 0) {
        ctx->gpr[87] = spu_make_preferred_u32(r87_u);
        ctx->pc = 0xB498u;
        ctx->steps += 4u;
        return 1;
    }

    /* 0xB834: cofactor / inverse-transpose 3x3 + transform + 3x frsqest/fi/NR. */
    const __m128i p59 = _mm_and_si128(ed_ld_u32x4(ls, 0x12490u), _mm_set1_epi8(31));
    const __m128i p180 = ed_ld_u32x4(ls, 0x12180u);
    const __m128i p190 = ed_ld_u32x4(ls, 0x12190u);
    const __m128i p160 = ed_ld_u32x4(ls, 0x12160u);
    const __m128i p170 = ed_ld_u32x4(ls, 0x12170u);
    const __m128  v200 = ed_f4_ld(ls, 0x12200u);

    const __m128 A0 = _mm_castsi128_ps(A0i);
    const __m128 A1 = _mm_castsi128_ps(A1i);
    const __m128 A2 = _mm_castsi128_ps(A2i);
    const __m128 A3n = _mm_xor_ps(_mm_castsi128_ps(A3i), _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u)));

    const __m128 sA0 = _mm_castsi128_ps(ed_shufb_i(A0i, A0i, p59));
    const __m128 sA1 = _mm_castsi128_ps(ed_shufb_i(A1i, A1i, p59));
    const __m128 sA2 = _mm_castsi128_ps(ed_shufb_i(A2i, A2i, p59));

    const __m128 qA0 = spu__xfq(A0), qA1 = spu__xfq(A1), qA2 = spu__xfq(A2);
    const __m128 qsA0 = spu__xfq(sA0), qsA1 = spu__xfq(sA1), qsA2 = spu__xfq(sA2);

    const __m128 c2 = _mm_fnmadd_ps(qA1, qsA0, _mm_mul_ps(qA0, qsA1));
    const __m128 c1 = _mm_fnmadd_ps(qA0, qsA2, _mm_mul_ps(qA2, qsA0));
    const __m128 c0 = _mm_fnmadd_ps(qA2, qsA1, _mm_mul_ps(qA1, qsA2));

    const __m128i r57i = ed_shufb_i(_mm_castps_si128(c2), _mm_castps_si128(c2), p59);
    const __m128i r16i = ed_shufb_i(_mm_castps_si128(c1), _mm_castps_si128(c1), p59);
    const __m128i r55i = ed_shufb_i(_mm_castps_si128(c0), _mm_castps_si128(c0), p59);
    const __m128i zeroi = _mm_setzero_si128();

    const __m128 r40 = _mm_mul_ps(spu__xfq(_mm_castsi128_ps(r57i)), qA2);
    const __m128 r49d = spu__xfq(_mm_castsi128_ps(ed_shufb_i(_mm_castps_si128(r40), _mm_castps_si128(r40), p180)));
    const __m128 r41d = spu__xfq(_mm_castsi128_ps(ed_shufb_i(_mm_castps_si128(r40), _mm_castps_si128(r40), p190)));
    const __m128 det_v = _mm_add_ps(_mm_add_ps(r40, r49d), r41d);
    const __m128 det   = _mm_shuffle_ps(det_v, det_v, _MM_SHUFFLE(0,0,0,0));

    const __m128i r48i = ed_shufb_i(r16i, zeroi, p160);
    const __m128i r6i  = ed_shufb_i(r55i, r57i,  p160);
    const __m128i r5i  = ed_shufb_i(r55i, r57i,  p170);
    const __m128i r50i = ed_shufb_i(r16i, zeroi, p170);
    const __m128  r79  = _mm_castsi128_ps(ed_shufb_i(r6i, r48i, p160));
    const __m128  r77  = _mm_castsi128_ps(ed_shufb_i(r6i, r48i, p170));
    const __m128  r76  = _mm_castsi128_ps(ed_shufb_i(r5i, r50i, p160));

    const __m128 r17t = _mm_fmadd_ps(spu__xfq(r76), spu__xfq(_mm_shuffle_ps(A3n, A3n, _MM_SHUFFLE(2,2,2,2))),
                        _mm_fmadd_ps(spu__xfq(r77), spu__xfq(_mm_shuffle_ps(A3n, A3n, _MM_SHUFFLE(1,1,1,1))),
                                     _mm_mul_ps(spu__xfq(r79), spu__xfq(_mm_shuffle_ps(A3n, A3n, _MM_SHUFFLE(0,0,0,0))))));

    const float det_s = _mm_cvtss_f32(det);
    const float rdet0 = ed_frest_fi_s(det_s);
    const __m128 v_one  = _mm_set1_ps(1.0f);
    const __m128 v_half = _mm_set1_ps(0.5f);
    const __m128 v_rdet0 = _mm_set1_ps(rdet0);
    const __m128 r74 = _mm_fnmadd_ps(v_rdet0, spu__xfq(det), v_one);
    const __m128 qrdet0 = spu__xfq(v_rdet0);
    const __m128 r72 = _mm_and_ps(_mm_fmadd_ps(r74, qrdet0, qrdet0), xyz_mask);
    const __m128 qr72 = spu__xfq(r72);

    const __m128 t0 = _mm_mul_ps(spu__xfq(r79), qr72);
    const __m128 t1 = _mm_mul_ps(spu__xfq(r77), qr72);
    const __m128 t2 = _mm_mul_ps(spu__xfq(r76), qr72);
    const __m128 r51 = _mm_fmadd_ps(r17t, qr72, spu__xfq(v200));

    const __m128 P0 = ed_f4_ld(ls, r85 + 0xC0u);
    const __m128 P1 = ed_f4_ld(ls, r85 + 0xD0u);
    const __m128 P2 = ed_f4_ld(ls, r85 + 0xE0u);
    const __m128 P3 = ed_f4_ld(ls, r85 + 0xF0u);

    const __m128 u0 = _mm_fmadd_ps(t2, spu__xfq(_mm_shuffle_ps(P0, P0, _MM_SHUFFLE(2,2,2,2))),
                      _mm_fmadd_ps(t1, spu__xfq(_mm_shuffle_ps(P0, P0, _MM_SHUFFLE(1,1,1,1))),
                                   _mm_mul_ps(t0, spu__xfq(_mm_shuffle_ps(P0, P0, _MM_SHUFFLE(0,0,0,0))))));
    const __m128 u1 = _mm_fmadd_ps(t2, spu__xfq(_mm_shuffle_ps(P1, P1, _MM_SHUFFLE(2,2,2,2))),
                      _mm_fmadd_ps(t1, spu__xfq(_mm_shuffle_ps(P1, P1, _MM_SHUFFLE(1,1,1,1))),
                                   _mm_mul_ps(t0, spu__xfq(_mm_shuffle_ps(P1, P1, _MM_SHUFFLE(0,0,0,0))))));
    const __m128 u2 = _mm_fmadd_ps(t2, spu__xfq(_mm_shuffle_ps(P2, P2, _MM_SHUFFLE(2,2,2,2))),
                      _mm_fmadd_ps(t1, spu__xfq(_mm_shuffle_ps(P2, P2, _MM_SHUFFLE(1,1,1,1))),
                                   _mm_mul_ps(t0, spu__xfq(_mm_shuffle_ps(P2, P2, _MM_SHUFFLE(0,0,0,0))))));
    const __m128 u3 = _mm_fmadd_ps(t2, spu__xfq(_mm_shuffle_ps(P3, P3, _MM_SHUFFLE(2,2,2,2))),
                      _mm_fmadd_ps(t1, spu__xfq(_mm_shuffle_ps(P3, P3, _MM_SHUFFLE(1,1,1,1))),
                                   _mm_mul_ps(t0, spu__xfq(_mm_shuffle_ps(P3, P3, _MM_SHUFFLE(0,0,0,0))))));
    const __m128 r49_out = _mm_add_ps(u3, r51);
    ed_f4_st(ls, r1 + 0xA0u, r49_out);

    const __m128 s0 = _mm_mul_ps(u0, u0);
    const __m128 s1 = _mm_mul_ps(u1, u1);
    const __m128 s2 = _mm_mul_ps(u2, u2);
    const __m128 l0v = _mm_add_ps(_mm_add_ps(s0, spu__xfq(_mm_castsi128_ps(ed_shufb_i(_mm_castps_si128(s0), _mm_castps_si128(s0), p180)))),
                                  spu__xfq(_mm_castsi128_ps(ed_shufb_i(_mm_castps_si128(s0), _mm_castps_si128(s0), p190))));
    const __m128 l1v = _mm_add_ps(_mm_add_ps(s1, spu__xfq(_mm_castsi128_ps(ed_shufb_i(_mm_castps_si128(s1), _mm_castps_si128(s1), p180)))),
                                  spu__xfq(_mm_castsi128_ps(ed_shufb_i(_mm_castps_si128(s1), _mm_castps_si128(s1), p190))));
    const __m128 l2v = _mm_add_ps(_mm_add_ps(s2, spu__xfq(_mm_castsi128_ps(ed_shufb_i(_mm_castps_si128(s2), _mm_castps_si128(s2), p180)))),
                                  spu__xfq(_mm_castsi128_ps(ed_shufb_i(_mm_castps_si128(s2), _mm_castps_si128(s2), p190))));
    const float l0 = _mm_cvtss_f32(l0v);
    const float l1 = _mm_cvtss_f32(l1v);
    const float l2 = _mm_cvtss_f32(l2v);
    const __m128 vl0 = _mm_set1_ps(l0), vl1 = _mm_set1_ps(l1), vl2 = _mm_set1_ps(l2);

    const uint32_t eps_u = 0x0DA2425Fu;
    float eps_f; memcpy(&eps_f, &eps_u, 4);
    const __m128 v_eps = spu__xfq(_mm_set1_ps(eps_f));
    const __m128 g0 = _mm_cmpgt_ps(spu__xfq(vl0), v_eps);
    const __m128 g1 = _mm_cmpgt_ps(spu__xfq(vl1), v_eps);
    const __m128 g2 = _mm_cmpgt_ps(spu__xfq(vl2), v_eps);

    const __m128 y0 = _mm_set1_ps(ed_frsqest_fi_s(l0));
    const __m128 y1 = _mm_set1_ps(ed_frsqest_fi_s(l1));
    const __m128 y2 = _mm_set1_ps(ed_frsqest_fi_s(l2));
    const __m128 qy0 = spu__xfq(y0), qy1 = spu__xfq(y1), qy2 = spu__xfq(y2);

    const __m128 rs0 = _mm_fmadd_ps(_mm_fnmadd_ps(vl0, _mm_mul_ps(qy0, qy0), v_one), _mm_mul_ps(qy0, v_half), qy0);
    const __m128 rs1 = _mm_fmadd_ps(_mm_fnmadd_ps(vl1, _mm_mul_ps(qy1, qy1), v_one), _mm_mul_ps(qy1, v_half), qy1);
    const __m128 rs2 = _mm_fmadd_ps(_mm_fnmadd_ps(vl2, _mm_mul_ps(qy2, qy2), v_one), _mm_mul_ps(qy2, v_half), qy2);

    const uint32_t sc_u = ed_rd32_be(ls, r88 + 0xB8u);
    float sc_f; memcpy(&sc_f, &sc_u, 4);
    const __m128 v_sc = spu__xfq(_mm_set1_ps(sc_f));

    const __m128 o0 = _mm_and_ps(_mm_mul_ps(v_sc, spu__xfq(_mm_and_ps(g0, _mm_mul_ps(u0, rs0)))), xyz_mask);
    const __m128 o1 = _mm_and_ps(_mm_mul_ps(v_sc, spu__xfq(_mm_and_ps(g1, _mm_mul_ps(u1, rs1)))), xyz_mask);
    /* Exact match to 0xB834: r52 (stored at r1+0x90) is NOT multiplied by scale (r65). */
    const __m128 o2 = _mm_and_ps(_mm_and_ps(g2, _mm_mul_ps(u2, rs2)), xyz_mask);

    ed_f4_st(ls, r1 + 0x70u, o0);
    ed_f4_st(ls, r1 + 0x80u, o1);
    ed_f4_st(ls, r1 + 0x90u, o2);

    /* 0xB834 -> 0xBD60 / 0xBB08: check 56-byte packet space. */
    const uint32_t cur2 = cur1 + 56u;
    if (__builtin_expect(cur2 < cur1 || cur2 > buf_end || cur2 > SPU_LS_SIZE, 0)) {
        ctx->gpr[87] = spu_make_preferred_u32(r87_u);
        ctx->pc = 0xBD60u;
        ctx->steps += 4u;
        return 3;
    }

    /* 0xBB08: direct big-endian 56-byte command emit (replaces 14 cwd/shufb RMWs). */
    ed_wr32_be(ls, cur1 +  0u, 0x00341EFCu);
    ed_wr32_be(ls, cur1 +  4u, r87_u);
    ed_f4_st(ls, cur1 +  8u, o0);
    ed_f4_st(ls, cur1 + 24u, o1);
    ed_f4_st(ls, cur1 + 40u, o2);
    ed_wr32_be(ls, r81 + 8u, cur2);

    ctx->gpr[87] = spu_make_preferred_u32(cur2);
    ctx->pc = 0xB498u;
    ctx->steps += 5u;
    return 1;
}

#else /* !(__SSE4_1__ && __FMA__) */
static inline int spu_nk_eDF40_8140(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_7298(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_7020(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_FCA0(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_FE38(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_10000(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_B398(spu_context* ctx) { (void)ctx; return 0; }
#endif

#endif /* PS3RECOMP_SPU_EDF40_VM_H */
