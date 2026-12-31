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
 *      3 constant-size DMA GETs (single fused fast-path guard + AVX2/SSE2
 *      spu_nk_dma_copy incl. 112B), native 5348 serializer (zero 400B stack
 *      frame / cwd / shufb RMWs), direct native 8140 call (zero spu_drain_call,
 *      with strict ls[r102 + 8] rollback on fallback), tag wait, and fused
 *      10000 matrix prep.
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
 *   8. spu_nk_eDF40_9940 (0x9940 -> 0xA5C0/0x9D18/0xB1B8/0x9B70; #1 hotspot on
 *      the heaviest SPURS worker, 20.2% of thread):
 *      4x4 affine matrix inverse (3x3 cofactor/determinant + SPU frest/fi/NR)
 *      + cached-matrix equality check + cache update.
 *      Returns 0=fallback, 1=jump to 0xA5C0, 2=jump to 0x9D18,
 *              3=jump to 0xB1B8, 4=jump to 0x9B70.
 *   9. spu_nk_eDF40_9450 (0x9450 -> 0x94F0/0x9510; 18.9% of w6):
 *      Fast early-out when 0x94F0 returns 0: skips the 6 stack saves/restores
 *      and SPU_RETs directly. Otherwise transfers to 0x9510 or 0x94F0 with
 *      exact stack/register state.
 *      Returns 0=fallback, 1=SPU_RET directly, 2=jump to 0x9510, 3=jump to 0x94F0.
 *  10. spu_nk_eDF40_5DE8 (0x5DE8 -> 0x6154/0x63B8/0x5EA0; called by 0xB498):
 *      Material-dirty check comparing 3 unaligned words at r3+21680/21684/21688
 *      against cached words at r5+0x30/0x40, with direct LS stack saves.
 *      Returns 0=fallback, 1=jump to 0x6154, 2=jump to 0x63B8, 3=jump to 0x5EA0.
 *  11. spu_nk_eDF40_63D8 (0x63D8 -> 0x661C/0x6510; called by 0xFF40, 9.9% of w6):
 *      Saves 33 stack quadwords, loads 3 unaligned words around r3+348/360/0x160,
 *      and prepares the 0x6510 jump-table dispatch state.
 *      Returns 0=fallback, 1=jump to 0x661C, 2=jump to 0x6510.
 *
 * Pass-4 tuning (bit-exact):
 *   - 5348: fold the header word into the payload load, writing each 40B record
 *     with two AVX2 stores instead of three (3 vs 4 stores on SSE4.1).
 *   - 9940: copy cached matrix rows as raw 16B lines (drops 6 pshufbs on miss).
 *   - FCA0: inline 32B DMA copy for runtime size==32 (avoids outlined copy call).
 *
 * Pass-5 tuning (bit-exact):
 *   - 9940: load A/C rows through a non-wrapping 4x16B fast path with plain
 *     base offsets, and recompute cache-update row addresses only on the update
 *     path so address temporaries do not spill on the hot inverse path.
 *   - B398: AVX2 paired 32B row loads + one 256-bit mask test on the cache-hit
 *     path; high rows are extracted only on cache miss.
 *   - Adjacent GPR pairs are stored via ed_st_gpr2i (32B AVX2 store under
 *     Clang; plain two-store form under GCC) in 10000/9940/B398/9450/5DE8.
 *
 * Pass-6 tuning (bit-exact):
 *   - 9940: AVX2 paired 32B A/C row loads + one 256-bit raw-equality test,
 *     reloading C0..C2 only on the rare cache miss.
 *   - 7298: one 16B column load + three pshufb lane expansions replace three
 *     scalar loads + movd + pmovzxbd.
 *   - B398: AVX2 32B cache-update stores from the paired A rows and paired
 *     32B byte-swapped M/O row spill + packet stores.
 *   - 9450/5DE8/63D8: contiguous stack GPR saves use paired reversed 32B AVX2
 *     load/bswap/store (exact wrap fallback to two masked 16B stores).
 *
 * Pass-7 tuning (bit-exact):
 *   - 63D8: hoist the contiguous stack-pair wrap test out of all 15 pair saves
 *     (one base check + unchecked fast pair stores, cold wrap fallback).
 *   - 10000: AVX2 paired 32B byte-swapped stores for the four outcome rows.
 *
 * Pass-8 tuning (bit-exact):
 *   - 8140: keep the command word raw BE in packed items and shift it straight
 *     into the packet header (removes the BE load bswap and commit bswap).
 *   - 7298/7020: load the slot word raw, bswap only for the sign test, and
 *     reuse the raw word in the packet header (removes one bswap per call).
 *   - B398: use SSE4.1 ptest (testc) for the per-row cache equality chain.
 *
 * 100% cross-vendor portable (SSE4.1 + FMA3, optional AVX2 DMA copy via
 * spu_nk_dma_copy: AMD, Intel, NVIDIA/any x86-64).
 * 100.000% bit-exact with lifted eDF40 under live SPU MXCSR (FZ+DAZ+RTZ).
 */
#ifndef PS3RECOMP_SPU_EDF40_VM_H
#define PS3RECOMP_SPU_EDF40_VM_H

#include "spu_context.h"
#include "spu_helpers.h"
#include "spu_helpers_vec.h"
#include "spu_xfk.h"
#include <limits.h>
#include <stdint.h>
#include <string.h>
#include "../../include/ps3emu/blood_hybrid.h"

#if defined(__SSE4_1__) && defined(__FMA__)
#include <immintrin.h>

/* spu_fi is always unfused (sub(mul)), matching spu_fi_scalar in both AVX2+FMA and
 * SSE4.1-only builds. */
#define ED_FI_FUSED 0

static inline __attribute__((always_inline)) __m128i ed_bswap_mask(void) {
    return _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
}

static inline __attribute__((always_inline)) __m128i ed_bswap_xyz_mask(void) {
    return _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, -1,-1,-1,-1);
}

#if defined(__AVX2__)
static inline __attribute__((always_inline)) __m256i ed_bswap_mask256(void) {
    return _mm256_setr_epi8(
        3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
        3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
}

static inline __attribute__((always_inline)) __m256i ed_bswap_xyz_mask256(void) {
    return _mm256_setr_epi8(
        3,2,1,0, 7,6,5,4, 11,10,9,8, -1,-1,-1,-1,
        3,2,1,0, 7,6,5,4, 11,10,9,8, -1,-1,-1,-1);
}
#endif

static inline __attribute__((always_inline)) __m128i ed_std_mh_mask(void) {
    return _mm_setr_epi8(0,1,2,3, 16,17,18,19, 4,5,6,7, 20,21,22,23);
}

static inline __attribute__((always_inline)) __m128i ed_std_ml_mask(void) {
    return _mm_setr_epi8(8,9,10,11, 24,25,26,27, 12,13,14,15, 28,29,30,31);
}

static inline __attribute__((always_inline)) uint32_t ed_rd32_be(const uint8_t* ls, uint32_t addr) {
    uint32_t v;
    memcpy(&v, ls + (addr & 0x3FFFCu), 4);
    return __builtin_bswap32(v);
}

static inline __attribute__((always_inline)) uint32_t ed_rd32_raw(const uint8_t* ls, uint32_t addr) {
    uint32_t v;
    memcpy(&v, ls + (addr & 0x3FFFCu), 4);
    return v;
}

static inline __attribute__((always_inline)) void ed_wr32_be(uint8_t* ls, uint32_t addr, uint32_t v) {
    v = __builtin_bswap32(v);
    memcpy(ls + (addr & 0x3FFFCu), &v, 4);
}

/* Emit an 8-byte packet header (constant BE magic stored in LE order + BE word1) in one store.
 * Callers must ensure (addr & 0x3FFFCu) + 8u <= SPU_LS_SIZE. */
static inline __attribute__((always_inline)) void ed_wr_pkt_hdr(
    uint8_t* ls, uint32_t addr, uint32_t magic_raw_le, uint32_t word1)
{
    const uint64_t hdr = (uint64_t)magic_raw_le | ((uint64_t)__builtin_bswap32(word1) << 32);
    memcpy(ls + (addr & 0x3FFFCu), &hdr, 8);
}

/* Same header when word1 is already in raw LS byte order (avoids a redundant
 * bswap after a BE word was loaded only for a numeric test). */
static inline __attribute__((always_inline)) void ed_wr_pkt_hdr_raw(
    uint8_t* ls, uint32_t addr, uint32_t magic_raw_le, uint32_t word1_raw)
{
    const uint64_t hdr = (uint64_t)magic_raw_le | ((uint64_t)word1_raw << 32);
    memcpy(ls + (addr & 0x3FFFCu), &hdr, 8);
}

/* Pointer-based LS accessors for loops whose bounds are already proven. */
static inline __attribute__((always_inline)) uint32_t ed_ld32_be_p(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return __builtin_bswap32(v);
}

static inline __attribute__((always_inline)) uint32_t ed_ld32_raw_p(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline __attribute__((always_inline)) void ed_wr32_be_p(uint8_t* p, uint32_t v) {
    v = __builtin_bswap32(v);
    memcpy(p, &v, 4);
}

static inline __attribute__((always_inline)) void ed_wr_pkt_hdr_p(
    uint8_t* p, uint32_t magic_raw_le, uint32_t word1)
{
    const uint64_t hdr = (uint64_t)magic_raw_le | ((uint64_t)__builtin_bswap32(word1) << 32);
    memcpy(p, &hdr, 8);
}

/* Emit an 8-byte packet header whose second word is already in raw LS byte
 * order in the low 32 bits of a packed item (high bits shift out). */
static inline __attribute__((always_inline)) void ed_wr_pkt_hdr_item_p(
    uint8_t* p, uint32_t magic_raw_le, uint64_t item)
{
    const uint64_t hdr = (uint64_t)magic_raw_le | (item << 32);
    memcpy(p, &hdr, 8);
}

/* 128-bit equality test: ptest under SSE4.1/AVX2, pcmpeqb+pmovmskb fallback. */
static inline __attribute__((always_inline)) int ed_eq128(__m128i a, __m128i b) {
#if defined(__SSE4_1__) || defined(__AVX2__)
    const __m128i d = _mm_xor_si128(a, b);
    return _mm_testz_si128(d, d);
#else
    return _mm_movemask_epi8(_mm_cmpeq_epi8(a, b)) == 0xFFFF;
#endif
}

#if !defined(SPU_XFLOAT_RUNTIME)
/* Preloadable compile-time clamp limits for hot loops with many comparisons
 * (spu_nk_eDF40_8140_args): keeps the two broadcast constants in registers
 * instead of rematerializing them around every spu__xfq call. */
static inline __attribute__((always_inline)) __m128i ed_xfq_lim_lo(void) {
    __m128i v = _mm_set1_epi32((int)0xFF7FFFFFu);
#if defined(__GNUC__)
    /* Opaque barrier: prevent the compiler from rematerializing the broadcast
     * from a GPR inside hot compare loops (keeps it in an XMM register). */
    __asm__("" : "+x"(v));
#endif
    return v;
}
static inline __attribute__((always_inline)) __m128i ed_xfq_lim_hi(void) {
    __m128i v = _mm_set1_epi32(0x7F7FFFFF);
#if defined(__GNUC__)
    __asm__("" : "+x"(v));
#endif
    return v;
}
static inline __attribute__((always_inline)) int ed_fceq4_mask_lims(
    __m128i a, __m128i b, __m128i lim_lo, __m128i lim_hi)
{
    __m128i xa = _mm_min_epu32(a, lim_lo);
    xa = _mm_min_epi32(xa, lim_hi);
    __m128i xb = _mm_min_epu32(b, lim_lo);
    xb = _mm_min_epi32(xb, lim_hi);
    return _mm_movemask_ps(_mm_cmpeq_ps(_mm_castsi128_ps(xa), _mm_castsi128_ps(xb)));
}
#endif

#if defined(__AVX2__)
/* AVX2 256-bit validation of the six standard eDF40 LS shuffle/constant tables
 * used by 0x9940: 0x12160/0x12170 exact, 0x12180/0x12190 ignoring shufb lane
 * source bit 4, 0x12490 low nibble, and 0x12200 exact. Bit-identical accept
 * set to the 128-bit sequence, 2 fewer loads and fewer boolean ops. */
static inline __attribute__((always_inline)) int ed_std_tables_9940_avx2(
    const uint8_t* ls, __m128i* p12180_out)
{
    const __m256i p1216 = _mm256_loadu_si256((const __m256i*)(ls + 0x12160u));
    const __m256i p1218 = _mm256_loadu_si256((const __m256i*)(ls + 0x12180u));
    const __m256i std_m = _mm256_setr_epi8(
        0,1,2,3, 16,17,18,19, 4,5,6,7, 20,21,22,23,
        8,9,10,11, 24,25,26,27, 12,13,14,15, 28,29,30,31);
    const __m256i std_r = _mm256_setr_epi8(
        4,5,6,7, 8,9,10,11, 12,13,14,15, 0,1,2,3,
        8,9,10,11, 12,13,14,15, 0,1,2,3, 4,5,6,7);
    const __m256i mask_ef = _mm256_set1_epi8((char)0xEF);
    const __m256i d256 = _mm256_or_si256(
        _mm256_xor_si256(p1216, std_m),
        _mm256_and_si256(_mm256_xor_si256(p1218, std_r), mask_ef));
    if (!_mm256_testz_si256(d256, d256)) return 0;

    const __m128i p12490 = _mm_loadu_si128((const __m128i*)(ls + 0x12490u));
    const __m128i p12200 = _mm_loadu_si128((const __m128i*)(ls + 0x12200u));
    const __m128i std_yzx = _mm_setr_epi8(4,5,6,7, 8,9,10,11, 0,1,2,3, 12,13,14,15);
    const __m128i std_122 = _mm_setr_epi8(0,0,0,0, 0,0,0,0, 0,0,0,0, 0x3F,(char)0x80,0,0);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i d128 = _mm_or_si128(
        _mm_xor_si128(_mm_and_si128(p12490, mask_0f), std_yzx),
        _mm_xor_si128(p12200, std_122));
    if (!_mm_testz_si128(d128, d128)) return 0;
    *p12180_out = _mm256_castsi256_si128(p1218);
    return 1;
}
#endif

static inline __attribute__((always_inline)) uint16_t ed_rd16_be(const uint8_t* ls, uint32_t addr) {
    uint16_t v;
    memcpy(&v, ls + (addr & 0x3FFFEu), 2);
    return __builtin_bswap16(v);
}

static inline __attribute__((always_inline)) u128 ed_pref_u32(uint32_t v) {
    /* Pure vmovd (zero GCC stack-build + 16B vmovdqa STLF stall vs spu_make_preferred_u32). */
    return spu__vo(_mm_cvtsi32_si128((int)v));
}

static inline __attribute__((always_inline)) uint32_t ed_rotl16(uint32_t v) {
    return (v << 16) | (v >> 16);
}

/* Load 4 consecutive 4-byte-aligned big-endian words into __m128i (lane i = word i). */
static inline __attribute__((always_inline)) __m128i ed_ld_u32x4(const uint8_t* ls, uint32_t addr) {
    __m128i raw = _mm_loadu_si128((const __m128i*)(ls + (addr & 0x3FFFCu)));
    return _mm_shuffle_epi8(raw, ed_bswap_mask());
}

/* Store 4 consecutive 4-byte-aligned big-endian words from __m128i (lane i = word i). */
static inline __attribute__((always_inline)) void ed_st_u32x4(uint8_t* ls, uint32_t addr, __m128i v) {
    _mm_storeu_si128((__m128i*)(ls + (addr & 0x3FFFCu)), _mm_shuffle_epi8(v, ed_bswap_mask()));
}

/* 16-byte-aligned LS quadword load/store matching spu_ls_read128/write128 masking. */
static inline __attribute__((always_inline)) __m128i ed_ld_ls128(const uint8_t* ls, uint32_t addr) {
    return ed_ld_u32x4(ls, addr & 0x3FFF0u);
}

static inline __attribute__((always_inline)) __m128i ed_ld_ls128_raw(const uint8_t* ls, uint32_t addr) {
    return _mm_loadu_si128((const __m128i*)(ls + (addr & 0x3FFF0u)));
}

static inline __attribute__((always_inline)) void ed_st_ls128(uint8_t* ls, uint32_t addr, __m128i v) {
    ed_st_u32x4(ls, addr & 0x3FFF0u, v);
}

/* Rotate a loaded quadword by (sh & 0xF) bytes, matching spu_rotqby(a, sh). */
static inline __attribute__((always_inline)) __m128i ed_rotqby_u128(__m128i a, uint32_t sh) {
    const __m128i ctl = _mm_load_si128((const __m128i*)spu__t_rot[sh & 0x0Fu]);
    return _mm_shuffle_epi8(a, ctl);
}

/* Word-lane rotates matching spu_rotqbyi(..., 8) and spu_rotqbyi(..., 4). */
static inline __attribute__((always_inline)) __m128i ed_rotqbyi8(__m128i a) {
    return _mm_shuffle_epi32(a, _MM_SHUFFLE(1, 0, 3, 2));
}

static inline __attribute__((always_inline)) __m128i ed_rotqbyi4(__m128i a) {
    return _mm_shuffle_epi32(a, _MM_SHUFFLE(0, 3, 2, 1));
}

/* Load 16-byte-aligned quadword at (addr & 0x3FFF0) and rotate left by (addr & 0xC) bytes
 * (exact match to spu_rotqby for 4-byte-aligned addr, zero LUT lookup). */
static inline __attribute__((always_inline)) u128 ed_ld_rotqby_w4(const uint8_t* ls, uint32_t addr) {
    const __m128i q = ed_ld_u32x4(ls, addr & 0x3FFF0u);
    switch (addr & 0xCu) {
        case 4u:  return spu__vo(_mm_shuffle_epi32(q, _MM_SHUFFLE(0, 3, 2, 1)));
        case 8u:  return spu__vo(_mm_shuffle_epi32(q, _MM_SHUFFLE(1, 0, 3, 2)));
        case 12u: return spu__vo(_mm_shuffle_epi32(q, _MM_SHUFFLE(2, 1, 0, 3)));
        default:  return spu__vo(q);
    }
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

static inline __attribute__((always_inline)) uint32_t ed_opaque_u32(uint32_t v) {
#if defined(__GNUC__) || defined(__clang__)
    __asm__("" : "+r"(v));
#endif
    return v;
}

/* Load four consecutive 16-byte LS rows starting at a masked base (& 0x3FFF0).
 * The non-wrapping case uses plain [p+0/16/32/48] addressing, avoiding four
 * per-row masks and clang's SLP address-vector materialization; the wrapped
 * tail falls back to the exact masked row addresses. */
static inline __attribute__((always_inline)) void ed_ld_rows4(
    const uint8_t* ls, uint32_t base,
    __m128i* r0, __m128i* r1, __m128i* r2, __m128i* r3)
{
    if (__builtin_expect(base <= SPU_LS_SIZE - 64u, 1)) {
        const uint8_t* p = ls + base;
        *r0 = _mm_loadu_si128((const __m128i*)(const void*)(p +  0u));
        *r1 = _mm_loadu_si128((const __m128i*)(const void*)(p + 16u));
        *r2 = _mm_loadu_si128((const __m128i*)(const void*)(p + 32u));
        *r3 = _mm_loadu_si128((const __m128i*)(const void*)(p + 48u));
    } else {
        *r0 = _mm_loadu_si128((const __m128i*)(const void*)(ls + ((base +  0u) & 0x3FFF0u)));
        *r1 = _mm_loadu_si128((const __m128i*)(const void*)(ls + ((base + 16u) & 0x3FFF0u)));
        *r2 = _mm_loadu_si128((const __m128i*)(const void*)(ls + ((base + 32u) & 0x3FFF0u)));
        *r3 = _mm_loadu_si128((const __m128i*)(const void*)(ls + ((base + 48u) & 0x3FFF0u)));
    }
}

#if defined(__AVX2__)
/* AVX2 paired 16-byte row loads: two 32B loads instead of four 16B loads on
 * the non-wrapping fast path; the wrapped tail is assembled from exact masked
 * row addresses. */
static inline __attribute__((always_inline)) void ed_ld_rows4_pairs(
    const uint8_t* ls, uint32_t base, __m256i* p01, __m256i* p23)
{
    if (__builtin_expect(base <= SPU_LS_SIZE - 64u, 1)) {
        const uint8_t* p = ls + base;
        *p01 = _mm256_loadu_si256((const __m256i*)(const void*)(p +  0u));
        *p23 = _mm256_loadu_si256((const __m256i*)(const void*)(p + 32u));
    } else {
        const __m128i r0 = _mm_loadu_si128((const __m128i*)(const void*)(ls + ((base +  0u) & 0x3FFF0u)));
        const __m128i r1 = _mm_loadu_si128((const __m128i*)(const void*)(ls + ((base + 16u) & 0x3FFF0u)));
        const __m128i r2 = _mm_loadu_si128((const __m128i*)(const void*)(ls + ((base + 32u) & 0x3FFF0u)));
        const __m128i r3 = _mm_loadu_si128((const __m128i*)(const void*)(ls + ((base + 48u) & 0x3FFF0u)));
        *p01 = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1);
        *p23 = _mm256_inserti128_si256(_mm256_castsi128_si256(r2), r3, 1);
    }
}
#endif

/* Unchecked adjacent GPR pair store: caller guarantees both LS quadwords are
 * contiguous 16B-aligned in-bounds lines (dst[0..31]). The AVX2 form loads the
 * reversed pair in one 32B load, byte-swaps both lanes together and writes one
 * 32B store; SSE4.1 uses two 16B byte-swapped stores without re-masking. */
static inline __attribute__((always_inline)) void ed_st_gpr_pair_ls_fast(
    uint8_t* dst, const spu_context* ctx, uint32_t r)
{
#if defined(__AVX2__)
    const __m256i v = _mm256_loadu_si256(
        (const __m256i*)(const void*)ctx->gpr[r]._u8);
    const __m256i sw = _mm256_permute2x128_si256(v, v, 0x01);
    _mm256_storeu_si256((__m256i*)(void*)dst,
        _mm256_shuffle_epi8(sw, ed_bswap_mask256()));
#else
    const __m128i bs = ed_bswap_mask();
    const __m128i hi = _mm_loadu_si128((const __m128i*)(const void*)ctx->gpr[r + 1u]._u8);
    const __m128i lo = _mm_loadu_si128((const __m128i*)(const void*)ctx->gpr[r]._u8);
    _mm_storeu_si128((__m128i*)(void*)dst, _mm_shuffle_epi8(hi, bs));
    _mm_storeu_si128((__m128i*)(void*)(dst + 16u), _mm_shuffle_epi8(lo, bs));
#endif
}

/* Store an adjacent GPR pair (gpr[r+1], gpr[r]) into two consecutive LS
 * quadwords at addr_lo and addr_lo+16. The fast path loads the reversed pair
 * in one 32B load, byte-swaps both lanes together and writes one 32B store. */
static inline __attribute__((always_inline)) void ed_st_gpr_pair_ls(
    uint8_t* ls, uint32_t addr_lo, const spu_context* ctx, uint32_t r)
{
    const uint32_t a0 = addr_lo & 0x3FFF0u;
    if (__builtin_expect(a0 <= SPU_LS_SIZE - 32u, 1)) {
        ed_st_gpr_pair_ls_fast(ls + a0, ctx, r);
        return;
    }
    ed_st_ls128(ls, addr_lo, _mm_loadu_si128((const __m128i*)(const void*)ctx->gpr[r + 1u]._u8));
    ed_st_ls128(ls, addr_lo + 16u, _mm_loadu_si128((const __m128i*)(const void*)ctx->gpr[r]._u8));
}

/* Store two adjacent quadword GPRs. Clang folds the pair into one 32-byte store
 * on AVX2 (and avoids extra spills with intrinsic stores on SSE4.1); GCC keeps
 * the plain two-store form, which schedules better there. */
static inline __attribute__((always_inline)) void ed_st_gpr2i(
    spu_context* ctx, uint32_t r, __m128i lo, __m128i hi)
{
#if defined(__clang__)
#if defined(__AVX2__)
    _mm256_storeu_si256((__m256i*)(void*)ctx->gpr[r]._u8,
        _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1));
#else
    _mm_storeu_si128((__m128i*)(void*)ctx->gpr[r]._u8, lo);
    _mm_storeu_si128((__m128i*)(void*)ctx->gpr[r + 1u]._u8, hi);
#endif
#else
    ctx->gpr[r] = spu__vo(lo);
    ctx->gpr[r + 1u] = spu__vo(hi);
#endif
}

/* Outlined rare-exponent spu_fi fallbacks keep spu_fi_scalar/ldexpf out of hot
 * callers (B398 previously pulled 5 ldexpf calls + 323 stack spills under GCC). */
static __attribute__((noinline)) float ed_fi_s_slow(uint32_t ra, uint32_t rb) {
    return spu_fi_scalar(ra, rb);
}

static __attribute__((noinline)) __m128 ed_fi_v4_slow(__m128i A, __m128i B) {
    return _mm_castsi128_ps(spu__vi(spu_fi(spu__vo(A), spu__vo(B))));
}

/* Scalar spu_fi matching spu_fi bit-for-bit without 4-lane splat or u128 round-trip.
 * Folds pow2(exp-13) * (1/524288) -> pow2(exp-32) for exp in [33, 244] (bit-exact,
 * strictly normal exponent >= 1, zero rounding for 10-bit/19-bit integer factors). */
static inline __attribute__((always_inline)) float ed_fi_s(uint32_t ra, uint32_t rb) {
    const uint32_t exp = (rb >> 23) & 0xFFu;
#if ED_FI_FUSED
    if (__builtin_expect(exp < 14u, 0)) return ed_fi_s_slow(ra, rb);
    const uint32_t base_bits = rb & 0xFFFFFC00u;
    float base; memcpy(&base, &base_bits, 4);
    const uint32_t sb = (exp - 13u) << 23;
    float scale; memcpy(&scale, &sb, 4);
    float step = (float)(rb & 0x3FFu) * scale;
    if (base < 0.0f) step = -step;
    const float y = (float)(ra & 0x7FFFFu) * (1.0f / 524288.0f);
    return __builtin_fmaf(-step, y, base);
#else
    if (__builtin_expect(exp < 33u || exp > 244u, 0)) return ed_fi_s_slow(ra, rb);
    const uint32_t base_bits = rb & 0xFFFFFC00u;
    float base; memcpy(&base, &base_bits, 4);
    const uint32_t sb = (exp - 32u) << 23;
    float scale; memcpy(&scale, &sb, 4);
    float step = (float)(rb & 0x3FFu) * scale;
    if (base < 0.0f) step = -step;
    const float y = (float)(ra & 0x7FFFFu);
    return _mm_cvtss_f32(_mm_sub_ss(_mm_set_ss(base), _mm_mul_ss(_mm_set_ss(step), _mm_set_ss(y))));
#endif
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
    return ed_fi_s(bits, est_u);
}

/* Vectorized spu_fi matching spu_fi bit-for-bit across all 4 lanes (lane-independent fallback). */
static inline __attribute__((always_inline)) __m128 ed_fi_v4(__m128i A, __m128i B) {
    const __m128i e = _mm_and_si128(_mm_srli_epi32(B, 23), _mm_set1_epi32(0xFF));
#if ED_FI_FUSED
    const __m128i bad_fused = _mm_cmplt_epi32(e, _mm_set1_epi32(14));
#if defined(__SSE4_1__) || defined(__AVX2__)
    if (__builtin_expect(!_mm_testz_si128(bad_fused, bad_fused), 0)) {
#else
    if (__builtin_expect(_mm_movemask_ps(_mm_castsi128_ps(bad_fused)) != 0, 0)) {
#endif
        return ed_fi_v4_slow(A, B);
    }
    const __m128 base = _mm_castsi128_ps(_mm_and_si128(B, _mm_set1_epi32((int)0xFFFFFC00u)));
    const __m128 p2   = _mm_castsi128_ps(_mm_slli_epi32(_mm_sub_epi32(e, _mm_set1_epi32(13)), 23));
    __m128 step = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(B, _mm_set1_epi32(0x3FF))), p2);
    step = _mm_xor_ps(step, _mm_and_ps(_mm_cmplt_ps(base, _mm_setzero_ps()),
                                       _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u))));
    const __m128 y = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(A, _mm_set1_epi32(0x7FFFF))),
                                _mm_set1_ps(1.0f / 524288.0f));
    return _mm_fnmadd_ps(step, y, base);
#else
    const __m128i bad = _mm_or_si128(_mm_cmplt_epi32(e, _mm_set1_epi32(33)),
                                     _mm_cmpgt_epi32(e, _mm_set1_epi32(244)));
#if defined(__SSE4_1__) || defined(__AVX2__)
    if (__builtin_expect(!_mm_testz_si128(bad, bad), 0))
#else
    if (__builtin_expect(_mm_movemask_ps(_mm_castsi128_ps(bad)) != 0, 0))
#endif
        return ed_fi_v4_slow(A, B);
    const __m128 base = _mm_castsi128_ps(_mm_and_si128(B, _mm_set1_epi32((int)0xFFFFFC00u)));
    const __m128 p2   = _mm_castsi128_ps(_mm_slli_epi32(_mm_sub_epi32(e, _mm_set1_epi32(32)), 23));
    __m128 step = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(B, _mm_set1_epi32(0x3FF))), p2);
    step = _mm_xor_ps(step, _mm_and_ps(_mm_cmplt_ps(base, _mm_setzero_ps()),
                                       _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u))));
    const __m128 y = _mm_cvtepi32_ps(_mm_and_si128(A, _mm_set1_epi32(0x7FFFF)));
    __m128 prod = _mm_mul_ps(step, y);
#if defined(__GNUC__)
    /* Keep the signed product opaque: prevents FMA contraction and clang folding
     * the step sign-flip into the subtract (rounding-sensitive under directed MXCSR). */
    __asm__("" : "+x"(prod));
#endif
    return _mm_sub_ps(base, prod);
#endif
}

/* 2-lane SIMD frest + fi (lanes 0, 1 computed; lanes 2, 3 mirror 0, 1). */
static inline __attribute__((always_inline)) __m128 ed_frest_fi_v2(__m128 a2) {
    const __m128i A = _mm_shuffle_epi32(_mm_castps_si128(a2), _MM_SHUFFLE(1, 0, 1, 0));
    const __m128i sign = _mm_and_si128(A, _mm_set1_epi32((int)0x80000000u));
    const __m128i ex   = _mm_and_si128(_mm_srli_epi32(A, 23), _mm_set1_epi32(0xFF));
    const __m128i fi   = _mm_and_si128(_mm_srli_epi32(A, 18), _mm_set1_epi32(0x1F));
    const uint32_t f0 = spu_frest_fraction_lut[_mm_extract_epi32(fi, 0)] & 0x7FFFFFu;
    const uint32_t f1 = spu_frest_fraction_lut[_mm_extract_epi32(fi, 1)] & 0x7FFFFFu;
    const __m128i fr   = _mm_setr_epi32((int)f0, (int)f1, (int)f0, (int)f1);
    const __m128i big  = _mm_cmpgt_epi32(ex, _mm_set1_epi32(252));
    const __m128i rexp = _mm_andnot_si128(big, _mm_sub_epi32(_mm_set1_epi32(253), ex));
    const __m128i norm = _mm_or_si128(sign, _mm_or_si128(_mm_slli_epi32(rexp, 23), fr));
    const __m128i zero = _mm_cmpeq_epi32(ex, _mm_setzero_si128());
    const __m128i est  = _mm_blendv_epi8(norm, _mm_or_si128(sign, _mm_set1_epi32(0x7FFFFFFF)), zero);
    return ed_fi_v4(A, est);
}

/* Splat-input frest + fi: one LUT read for a vector whose lanes are all equal
 * (bit-identical to ed_frest_fi_v2 on splat input, including the edge cases). */
static inline __attribute__((always_inline)) __m128 ed_frest_fi_splat(__m128 a) {
    const uint32_t bits = (uint32_t)_mm_cvtsi128_si32(_mm_castps_si128(a));
    const uint32_t sign = bits & 0x80000000u;
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t rexp = (exp >= 253u) ? 0u : (253u - exp);
    const uint32_t frac = spu_frest_fraction_lut[(bits >> 18) & 0x1Fu] & 0x7FFFFFu;
    const uint32_t norm = sign | (rexp << 23) | frac;
    const uint32_t est  = (exp == 0u) ? (sign | 0x7FFFFFFFu) : norm;
    return ed_fi_v4(_mm_set1_epi32((int)bits), _mm_set1_epi32((int)est));
}

/* 2-lane SIMD frest + fi specialized for non-zero int32->float operands
 * (exp in [127, 158] -> rexp in [95, 126], so rexp - 32 in [63, 94] is strictly normal). */
static inline __attribute__((always_inline)) __m128 ed_frest_fi_v2_nz(__m128 a2) {
    const __m128i A = _mm_shuffle_epi32(_mm_castps_si128(a2), _MM_SHUFFLE(1, 0, 1, 0));
    const __m128i sign = _mm_and_si128(A, _mm_set1_epi32((int)0x80000000u));
    const __m128i ex   = _mm_and_si128(_mm_srli_epi32(A, 23), _mm_set1_epi32(0xFF));
    const __m128i fi   = _mm_and_si128(_mm_srli_epi32(A, 18), _mm_set1_epi32(0x1F));
    const uint32_t f0  = spu_frest_fraction_lut[_mm_extract_epi32(fi, 0)] & 0x7FFFFFu;
    const uint32_t f1  = spu_frest_fraction_lut[_mm_extract_epi32(fi, 1)] & 0x7FFFFFu;
    const __m128i fr   = _mm_setr_epi32((int)f0, (int)f1, (int)f0, (int)f1);
    const __m128i rexp = _mm_sub_epi32(_mm_set1_epi32(253), ex);
    const __m128i B    = _mm_or_si128(sign, _mm_or_si128(_mm_slli_epi32(rexp, 23), fr));
    const __m128 base  = _mm_castsi128_ps(_mm_and_si128(B, _mm_set1_epi32((int)0xFFFFFC00u)));
#if ED_FI_FUSED
    const __m128 p2    = _mm_castsi128_ps(_mm_slli_epi32(_mm_sub_epi32(rexp, _mm_set1_epi32(13)), 23));
    __m128 step = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(B, _mm_set1_epi32(0x3FF))), p2);
    step = _mm_xor_ps(step, _mm_and_ps(_mm_cmplt_ps(base, _mm_setzero_ps()),
                                       _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u))));
    const __m128 y = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(A, _mm_set1_epi32(0x7FFFF))),
                                _mm_set1_ps(1.0f / 524288.0f));
    return _mm_fnmadd_ps(step, y, base);
#else
    const __m128 p2    = _mm_castsi128_ps(_mm_slli_epi32(_mm_sub_epi32(rexp, _mm_set1_epi32(32)), 23));
    __m128 step = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(B, _mm_set1_epi32(0x3FF))), p2);
    step = _mm_xor_ps(step, _mm_and_ps(_mm_cmplt_ps(base, _mm_setzero_ps()),
                                       _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u))));
    const __m128 y = _mm_cvtepi32_ps(_mm_and_si128(A, _mm_set1_epi32(0x7FFFF)));
    __m128 prod = _mm_mul_ps(step, y);
#if defined(__GNUC__)
    /* Keep the signed product opaque: prevents FMA contraction and clang folding
     * the step sign-flip into the subtract (rounding-sensitive under directed MXCSR). */
    __asm__("" : "+x"(prod));
#endif
    return _mm_sub_ps(base, prod);
#endif
}

/* 3-lane SIMD frsqest + fi using scalar LUT reads (lane 3 mirrors lane 0 to skip a 4th load). */
static inline __attribute__((always_inline)) __m128 ed_frsqest_fi_v3(__m128 a) {
    const __m128i A  = _mm_castps_si128(a);
    const __m128i ex = _mm_and_si128(_mm_srli_epi32(A, 23), _mm_set1_epi32(0xFF));
    const __m128i fi = _mm_and_si128(_mm_srli_epi32(A, 18), _mm_set1_epi32(0x3F));
    const int f0 = (int)(spu_frsqest_fraction_lut[_mm_extract_epi32(fi, 0)] & 0x7FFFFFu);
    const int f1 = (int)(spu_frsqest_fraction_lut[_mm_extract_epi32(fi, 1)] & 0x7FFFFFu);
    const int f2 = (int)(spu_frsqest_fraction_lut[_mm_extract_epi32(fi, 2)] & 0x7FFFFFu);
    const __m128i fr = _mm_setr_epi32(f0, f1, f2, f0);
    __m128i rexp = _mm_sub_epi32(_mm_set1_epi32(190), _mm_srli_epi32(_mm_add_epi32(ex, _mm_set1_epi32(1)), 1));
    rexp = _mm_blendv_epi8(rexp, _mm_set1_epi32(0xFF), _mm_cmpeq_epi32(ex, _mm_setzero_si128()));
    const __m128i est = _mm_or_si128(_mm_slli_epi32(rexp, 23), fr);
    return ed_fi_v4(A, est);
}

/* 4-lane SIMD frsqest + fi using scalar LUT reads (portable & faster than gather). */
static inline __attribute__((always_inline)) __m128 ed_frsqest_fi_v4(__m128 a) {
    const __m128i A  = _mm_castps_si128(a);
    const __m128i ex = _mm_and_si128(_mm_srli_epi32(A, 23), _mm_set1_epi32(0xFF));
    const __m128i fi = _mm_and_si128(_mm_srli_epi32(A, 18), _mm_set1_epi32(0x3F));
    const __m128i fr = _mm_setr_epi32(
        (int)(spu_frsqest_fraction_lut[_mm_extract_epi32(fi, 0)] & 0x7FFFFFu),
        (int)(spu_frsqest_fraction_lut[_mm_extract_epi32(fi, 1)] & 0x7FFFFFu),
        (int)(spu_frsqest_fraction_lut[_mm_extract_epi32(fi, 2)] & 0x7FFFFFu),
        (int)(spu_frsqest_fraction_lut[_mm_extract_epi32(fi, 3)] & 0x7FFFFFu));
    __m128i rexp = _mm_sub_epi32(_mm_set1_epi32(190), _mm_srli_epi32(_mm_add_epi32(ex, _mm_set1_epi32(1)), 1));
    rexp = _mm_blendv_epi8(rexp, _mm_set1_epi32(0xFF), _mm_cmpeq_epi32(ex, _mm_setzero_si128()));
    const __m128i est = _mm_or_si128(_mm_slli_epi32(rexp, 23), fr);
    return ed_fi_v4(A, est);
}

static inline __attribute__((always_inline)) __m128 ed_f4_ld(const uint8_t* ls, uint32_t addr) {
    return _mm_castsi128_ps(ed_ld_u32x4(ls, addr));
}

static inline __attribute__((always_inline)) void ed_f4_st(uint8_t* ls, uint32_t addr, __m128 v) {
    ed_st_u32x4(ls, addr, _mm_castps_si128(v));
}

#if defined(__AVX2__)
/* Store two adjacent 16B-aligned LS rows with one 32B byte-swapped store. */
static inline __attribute__((always_inline)) void ed_f4_st_pair(
    uint8_t* dst, __m128 a, __m128 b)
{
    const __m256i v = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_castps_si128(a)), _mm_castps_si128(b), 1);
    _mm256_storeu_si256((__m256i*)(void*)dst,
        _mm256_shuffle_epi8(v, ed_bswap_mask256()));
}
#endif

static inline __attribute__((always_inline)) int ed_dma_ea_ok(uint32_t ea, uint32_t size) {
    return (uint32_t)(ea - 0x10000u) <= (0xFFFF0000u - size) && (ea >> 28) != 0xCu;
}

static inline __attribute__((always_inline)) int ed_dma_fast_env_ok(const spu_context* ctx) {
    extern uint8_t* vm_base;
    extern int g_spu_dma_fast;
    extern int g_spu_ovl_fast_skip;
    extern volatile int g_occ_live;
    extern int g_spu_ls_watch_n;
    extern volatile int g_ab_mask;

    return (ctx->mfc_eah | ctx->list_stall_mask |
            (uint32_t)(ctx->resident_code[0].image_id | ctx->resident_code[1].image_id |
                       ctx->resident_code[2].image_id | ctx->resident_code[3].image_id)) == 0u &&
           vm_base != NULL &&
           ((g_spu_dma_fast ^ 1) | (g_spu_ovl_fast_skip ^ 1) | g_occ_live | g_spu_ls_watch_n) == 0 &&
           !(g_ab_mask & 1);
}

/* Cold out-of-line DMA GET fallback so callers never duplicate spu_nk_dma_copy's AVX2 switch. */
static __attribute__((noinline, cold)) void ed_dma_get_slow(
    spu_context* ctx, uint32_t lsa, uint32_t ea, uint32_t size, uint32_t tag)
{
    spu_dma_get_inline(ctx, lsa, ea, size, tag, 64u);
}

/* Captured quadwords (LE word order) loaded during FE38's 3 constant-size DMA GETs
 * so the FE38 cache-hit fast path skips 9 LS reloads, 256b->128b STLF stalls and
 * the 9 post-capture byte swaps. */
typedef struct {
    __m128i m20, m72, m61, m37; /* 0x127D0..0x1280F (64B @ ea2) */
    __m128i q82, q42, q44;      /* 0x12810..0x1283F (48B @ ea1) */
    __m128i q53, q23;           /* 0x12860..0x1287F (inside 112B @ ea0) */
} ed_fe38_dma_regs_t;

/* Fused 3x DMA GET fast path for FE38: checks volatile DMA globals and page boundaries once,
 * prefetches ea1/ea2, copies 112B @ 0x12840, 48B @ 0x12810, 64B @ 0x127D0 via unrolled AVX2
 * 32B chunks when available (128-bit SSE2 fallback), captures needed qwords into *out, and
 * writes final mfc_* once.
 * Returns 1 if fast path succeeded (*out populated), 0 if cold fallback ran. */
static inline __attribute__((always_inline)) int ed_dma_get_fe38_triple(
    spu_context* ctx, uint32_t ea0, uint32_t ea1, uint32_t ea2, uint32_t tag,
    ed_fe38_dma_regs_t* out)
{
    extern uint8_t* vm_base;
    extern uint8_t g_vm_page_bitmap[65536 / 8];

    if (__builtin_expect(
            ed_dma_ea_ok(ea0, 112u) && ed_dma_ea_ok(ea1, 48u) && ed_dma_ea_ok(ea2, 64u) &&
            ed_dma_fast_env_ok(ctx), 1)) {
        const uint32_t p0a = ea0 >> 16, p0b = (ea0 + 111u) >> 16;
        const uint32_t p1a = ea1 >> 16, p1b = (ea1 +  47u) >> 16;
        const uint32_t p2a = ea2 >> 16, p2b = (ea2 +  63u) >> 16;
        uint32_t ok = ((g_vm_page_bitmap[p0a >> 3] >> (p0a & 7u)) &
                       (g_vm_page_bitmap[p1a >> 3] >> (p1a & 7u)) &
                       (g_vm_page_bitmap[p2a >> 3] >> (p2a & 7u))) & 1u;
        if (__builtin_expect(((p0a ^ p0b) | (p1a ^ p1b) | (p2a ^ p2b)) != 0u, 0)) {
            ok &= ((g_vm_page_bitmap[p0b >> 3] >> (p0b & 7u)) &
                   (g_vm_page_bitmap[p1b >> 3] >> (p1b & 7u)) &
                   (g_vm_page_bitmap[p2b >> 3] >> (p2b & 7u))) & 1u;
        }
        if (__builtin_expect(ok != 0u, 1)) {
            ctx->mfc_lsa  = 0x127D0u;
            ctx->mfc_eal  = ea2;
            ctx->mfc_size = 64u;
            ctx->mfc_tag  = tag & 0x1Fu;
            const uint8_t* s0 = vm_base + ea0;
            const uint8_t* s1 = vm_base + ea1;
            const uint8_t* s2 = vm_base + ea2;
            uint8_t* ls = ctx->ls;
            /* Prefetch the two smaller DMA sources while the 112B copy runs. */
            _mm_prefetch((const char*)(s0 + 64u), _MM_HINT_T0);
            _mm_prefetch((const char*)s1, _MM_HINT_T0);
            _mm_prefetch((const char*)(s1 + 32u), _MM_HINT_T0);
            _mm_prefetch((const char*)s2, _MM_HINT_T0);
            _mm_prefetch((const char*)(s2 + 32u), _MM_HINT_T0);
#if defined(__AVX2__)
            /* Copy 112B @ 0x12840: 3x32B + 16B */
            const __m256i a0 = _mm256_loadu_si256((const __m256i*)(s0 +  0u));
            const __m256i a1 = _mm256_loadu_si256((const __m256i*)(s0 + 32u));
            const __m256i a2 = _mm256_loadu_si256((const __m256i*)(s0 + 64u));
            const __m128i a3 = _mm_loadu_si128((const __m128i*)(s0 + 96u));
            _mm256_storeu_si256((__m256i*)(ls + 0x12840u), a0);
            _mm256_storeu_si256((__m256i*)(ls + 0x12860u), a1);
            _mm256_storeu_si256((__m256i*)(ls + 0x12880u), a2);
            _mm_storeu_si128((__m128i*)(ls + 0x128A0u), a3);
            /* Copy 48B @ 0x12810: 32B + 16B */
            const __m256i b0 = _mm256_loadu_si256((const __m256i*)(s1 +  0u));
            const __m128i b1 = _mm_loadu_si128((const __m128i*)(s1 + 32u));
            _mm256_storeu_si256((__m256i*)(ls + 0x12810u), b0);
            _mm_storeu_si128((__m128i*)(ls + 0x12830u), b1);
            /* Copy 64B @ 0x127D0: 2x32B */
            const __m256i c0 = _mm256_loadu_si256((const __m256i*)(s2 +  0u));
            const __m256i c1 = _mm256_loadu_si256((const __m256i*)(s2 + 32u));
            _mm256_storeu_si256((__m256i*)(ls + 0x127D0u), c0);
            _mm256_storeu_si256((__m256i*)(ls + 0x127F0u), c1);
            /* Capture the 9 consumed qwords already in LE word order: 4x 256-bit +
             * 1x 128-bit pshufb replaces the 9 pshufbs previously done in FE38. */
            const __m256i bs = _mm256_setr_epi8(
                3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
                3,2,1,0,7,6,5,4, 11,10,9,8, 15,14,13,12);
            const __m256i a1s = _mm256_shuffle_epi8(a1, bs);
            const __m256i b0s = _mm256_shuffle_epi8(b0, bs);
            const __m256i c0s = _mm256_shuffle_epi8(c0, bs);
            const __m256i c1s = _mm256_shuffle_epi8(c1, bs);
            out->m20 = _mm256_castsi256_si128(c0s);
            out->m72 = _mm256_extracti128_si256(c0s, 1);
            out->m61 = _mm256_castsi256_si128(c1s);
            out->m37 = _mm256_extracti128_si256(c1s, 1);
            out->q82 = _mm256_castsi256_si128(b0s);
            out->q42 = _mm256_extracti128_si256(b0s, 1);
            out->q44 = _mm_shuffle_epi8(b1, ed_bswap_mask());
            out->q53 = _mm256_castsi256_si128(a1s);
            out->q23 = _mm256_extracti128_si256(a1s, 1);
#else
            /* Copy 112B @ 0x12840 */
            __m128i a0 = _mm_loadu_si128((const __m128i*)(s0 +  0u));
            __m128i a1 = _mm_loadu_si128((const __m128i*)(s0 + 16u));
            __m128i a2 = _mm_loadu_si128((const __m128i*)(s0 + 32u));
            __m128i a3 = _mm_loadu_si128((const __m128i*)(s0 + 48u));
            __m128i a4 = _mm_loadu_si128((const __m128i*)(s0 + 64u));
            __m128i a5 = _mm_loadu_si128((const __m128i*)(s0 + 80u));
            __m128i a6 = _mm_loadu_si128((const __m128i*)(s0 + 96u));
            _mm_storeu_si128((__m128i*)(ls + 0x12840u), a0);
            _mm_storeu_si128((__m128i*)(ls + 0x12850u), a1);
            _mm_storeu_si128((__m128i*)(ls + 0x12860u), a2);
            _mm_storeu_si128((__m128i*)(ls + 0x12870u), a3);
            _mm_storeu_si128((__m128i*)(ls + 0x12880u), a4);
            _mm_storeu_si128((__m128i*)(ls + 0x12890u), a5);
            _mm_storeu_si128((__m128i*)(ls + 0x128A0u), a6);
            /* Copy 48B @ 0x12810 */
            __m128i b0 = _mm_loadu_si128((const __m128i*)(s1 +  0u));
            __m128i b1 = _mm_loadu_si128((const __m128i*)(s1 + 16u));
            __m128i b2 = _mm_loadu_si128((const __m128i*)(s1 + 32u));
            _mm_storeu_si128((__m128i*)(ls + 0x12810u), b0);
            _mm_storeu_si128((__m128i*)(ls + 0x12820u), b1);
            _mm_storeu_si128((__m128i*)(ls + 0x12830u), b2);
            /* Copy 64B @ 0x127D0 */
            __m128i c0 = _mm_loadu_si128((const __m128i*)(s2 +  0u));
            __m128i c1 = _mm_loadu_si128((const __m128i*)(s2 + 16u));
            __m128i c2 = _mm_loadu_si128((const __m128i*)(s2 + 32u));
            __m128i c3 = _mm_loadu_si128((const __m128i*)(s2 + 48u));
            _mm_storeu_si128((__m128i*)(ls + 0x127D0u), c0);
            _mm_storeu_si128((__m128i*)(ls + 0x127E0u), c1);
            _mm_storeu_si128((__m128i*)(ls + 0x127F0u), c2);
            _mm_storeu_si128((__m128i*)(ls + 0x12800u), c3);
            const __m128i bs = ed_bswap_mask();
            out->m20 = _mm_shuffle_epi8(c0, bs);
            out->m72 = _mm_shuffle_epi8(c1, bs);
            out->m61 = _mm_shuffle_epi8(c2, bs);
            out->m37 = _mm_shuffle_epi8(c3, bs);
            out->q82 = _mm_shuffle_epi8(b0, bs);
            out->q42 = _mm_shuffle_epi8(b1, bs);
            out->q44 = _mm_shuffle_epi8(b2, bs);
            out->q53 = _mm_shuffle_epi8(a2, bs);
            out->q23 = _mm_shuffle_epi8(a3, bs);
#endif
            return 1;
        }
    }
    ed_dma_get_slow(ctx, 0x12840u, ea0, 112u, tag);
    ed_dma_get_slow(ctx, 0x12810u, ea1,  48u, tag);
    ed_dma_get_slow(ctx, 0x127D0u, ea2,  64u, tag);
    /* Cold-path zero-init keeps GCC -Wmaybe-uninitialized silent with zero hot-path cost. */
    memset(out, 0, sizeof(*out));
    return 0;
}

/* Outlined variable-size DMA copy: keeps spu_nk_dma_copy's large AVX2/SSE
 * switch out of FCA0's inlined hot body (the constant 32B callers keep their
 * straight-line move). */
static __attribute__((noinline)) void ed_dma_copy_var(
    uint8_t* dst, const uint8_t* src, uint32_t size)
{
    spu_nk_dma_copy(dst, src, size);
}

/* Single DMA GET using pre-verified ed_dma_fast_env_ok(ctx); cold out-of-line fallback. */
static inline __attribute__((always_inline)) void ed_dma_get_env_ok(
    spu_context* ctx, int env_ok, uint32_t lsa, uint32_t ea, uint32_t size, uint32_t tag)
{
    extern uint8_t* vm_base;
    extern uint8_t g_vm_page_bitmap[65536 / 8];

    const uint32_t m_lsa = lsa & SPU_LS_MASK;
    if (__builtin_expect(
            env_ok &&
            (size - 1u) < 16384u &&
            ed_dma_ea_ok(ea, size) &&
            m_lsa + size <= SPU_LS_SIZE &&
            (size < 512u || m_lsa >= 0x8000u) &&
            !(ctx->image_id == 2 && m_lsa == 0xC00u), 1)) {
        const uint32_t pg0 = ea >> 16;
        const uint32_t pg1 = (ea + size - 1u) >> 16;
        uint32_t ok = (g_vm_page_bitmap[pg0 >> 3] >> (pg0 & 7u)) & 1u;
        if (__builtin_expect(pg1 != pg0, 0))
            ok &= (g_vm_page_bitmap[pg1 >> 3] >> (pg1 & 7u)) & 1u;
        if (__builtin_expect(ok != 0u, 1)) {
            ctx->mfc_lsa  = lsa;
            ctx->mfc_eal  = ea;
            ctx->mfc_size = size;
            ctx->mfc_tag  = tag & 0x1Fu;
            if (size == 32u) {
#if defined(__AVX2__)
                const __m256i v0 = _mm256_loadu_si256((const __m256i*)(vm_base + ea));
                _mm256_storeu_si256((__m256i*)(void*)(ctx->ls + m_lsa), v0);
#else
                const __m128i v0 = _mm_loadu_si128((const __m128i*)(vm_base + ea));
                const __m128i v1 = _mm_loadu_si128((const __m128i*)(vm_base + ea + 16u));
                _mm_storeu_si128((__m128i*)(ctx->ls + m_lsa), v0);
                _mm_storeu_si128((__m128i*)(ctx->ls + m_lsa + 16u), v1);
#endif
            } else {
                ed_dma_copy_var(ctx->ls + m_lsa, vm_base + ea, size);
            }
            return;
        }
    }
    ed_dma_get_slow(ctx, lsa, ea, size, tag);
}

/* Non-aliasing 16-byte scatter helper for 8140 op 6..9 (caller proves disjointness). */
static inline __attribute__((always_inline)) void ed_scatter16(
    uint8_t* __restrict dst_base, const uint8_t* __restrict list_lo, uint32_t n, __m128i val)
{
    uint32_t k = 0u;
    for (; k + 4u <= n; k += 4u) {
        const uint32_t i0 = (uint32_t)list_lo[(k + 0u) * 2u] << 4;
        const uint32_t i1 = (uint32_t)list_lo[(k + 1u) * 2u] << 4;
        const uint32_t i2 = (uint32_t)list_lo[(k + 2u) * 2u] << 4;
        const uint32_t i3 = (uint32_t)list_lo[(k + 3u) * 2u] << 4;
        _mm_storeu_si128((__m128i*)(dst_base + i0), val);
        _mm_storeu_si128((__m128i*)(dst_base + i1), val);
        _mm_storeu_si128((__m128i*)(dst_base + i2), val);
        _mm_storeu_si128((__m128i*)(dst_base + i3), val);
    }
    for (; k < n; k++) {
        const uint32_t idx = (uint32_t)list_lo[k * 2u] << 4;
        _mm_storeu_si128((__m128i*)(dst_base + idx), val);
    }
}

static inline __attribute__((always_inline)) __m128i ed_shufb_i(__m128i a, __m128i b, __m128i pat) {
    return spu__vi(spu_shufb(spu__vo(a), spu__vo(b), spu__vo(pat)));
}

static inline __attribute__((always_inline)) __m128i ed_shufb_same_i(__m128i a, __m128i pat) {
    return spu__vi(spu__v_shufb_same(spu__vo(a), spu__vo(pat)));
}

/* ============================================================================
 * Kernel 1: eDF40::00008140 -> 000081FC -> cases 0..10 -> 000083C8
 *   spu_nk_eDF40_8140_args: pure helper used by both 8140 and FE38.
 *   Returns 0 on fallback, else bit63 set | (dirty << 32) | steps (count <= 256).
 * ============================================================================ */
static __attribute__((noinline)) uint64_t spu_nk_eDF40_8140_args(
    spu_context* ctx, uint32_t r1, uint32_t obj, uint32_t r94, uint32_t r5in,
    uint32_t r6in, uint32_t r84)
{
    uint8_t* __restrict ls = ctx->ls;
    const uint32_t do_cmp = r6in;

    if (__builtin_expect(((r1 | r84) & 15u) != 0u || ((obj | r94 | r5in | r6in) & 3u) != 0u, 0)) return 0;
    if (__builtin_expect(obj > 0x3FE90u || r84 > 0x3FFF0u, 0)) return 0;

    const uint32_t count = ed_rd32_be(ls, obj + 312u);
    if (__builtin_expect(count == 0u, 0)) {
        return (1ull << 63) | 1ull;
    }
    if (__builtin_expect(count > 256u, 0)) return 0;

    const uint32_t desc_end = obj + 80u + count * 12u;
    if (__builtin_expect(desc_end > SPU_LS_SIZE, 0)) return 0;

    const uint32_t slot_mul = ed_rd32_be(ls, obj + 0x150u);
    if (__builtin_expect(slot_mul > (SPU_LS_SIZE / 44u), 0)) return 0;
    const uint64_t r93_64 = (uint64_t)r5in + (uint64_t)slot_mul * 44ull + 4ull;
    const uint64_t r92_64 = (uint64_t)r6in + (uint64_t)slot_mul * 44ull + 4ull;
    if (__builtin_expect(r93_64 > (uint64_t)SPU_LS_SIZE || r92_64 > (uint64_t)SPU_LS_SIZE, 0)) return 0;
    const uint32_t r93 = (uint32_t)r93_64;
    const uint32_t r92 = (uint32_t)r92_64;

    const uint32_t buf_end = ed_rd32_be(ls, r84 + 4u);
    const uint32_t cur0    = ed_rd32_be(ls, r84 + 8u);
    if (__builtin_expect((cur0 & 3u) != 0u || cur0 > SPU_LS_SIZE, 0)) return 0;

    /* Branchless op -> 4-lane comparison mask LUT (nibbles 0..9):
     *   0,6 -> 0x1 | 1,7 -> 0x3 | 2,8 -> 0x7 | 3,4,9 -> 0xF | 5 -> 0x0 */
    const uint64_t k_op_lane_mask = 0xF7310FF731ull;
    const __m128i bswap = ed_bswap_mask();
#if !defined(SPU_XFLOAT_RUNTIME)
    const __m128i xflim_lo = ed_xfq_lim_lo();
    const __m128i xflim_hi = ed_xfq_lim_hi();
#endif

    /* Atomic non-mutating pre-pass:
     *   - Verifies op <= 10 (falls back on op == 11 call to 00004A20 or op > 11 stop 0x420)
     *   - Compares raw BE words first (skips pshufb + spu__xfq on bitwise-equal lanes)
     *   - Packs emitted items into 8B entries (<= 2 KB stack) so commit never re-reads desc/tbl */
    uint64_t items[256];
    uint32_t n_emit = 0u;
    uint32_t need = 0u;
    int has_tbl = 0;
    int has_op4 = 0;
    int has_op5 = 0;
    uint32_t max_src_end = r93;
    uint32_t min_src = 0xFFFFFFFFu;
    uint32_t max_prev_end = r92;
    uint32_t min_prev = 0xFFFFFFFFu;
    int has_prev = 0;

    const uint8_t* const ls_end = ls + SPU_LS_SIZE;
    const uint8_t* pdesc = ls + obj + 80u;
    for (uint32_t i = 0; i < count; i++, pdesc += 12u) {
        const uint32_t op = ed_ld32_be_p(pdesc + 4u);
        if (__builtin_expect(op >= 11u, 0)) return 0;
        if (op == 10u) continue;

        const uint8_t* pdata = pdesc + 12u;
        if (__builtin_expect(pdata == ls_end, 0)) pdata = ls;
        const uint32_t data_idx = ed_ld32_be_p(pdata);
        const uint32_t data_off = data_idx * 4u;
        const uint32_t src      = r93 + data_off;
        const uint32_t prev     = r92 + data_off;

        const uint32_t src_sz = (op == 5u) ? 36u : 16u;
        if (__builtin_expect(src > SPU_LS_SIZE - src_sz, 0)) return 0;

        int emit = 1;
        if (do_cmp != 0u && op != 5u) {
            if (__builtin_expect(prev > SPU_LS_SIZE - 16u, 0)) return 0;
            if (n_emit != 0u) {
                if (prev < min_prev) min_prev = prev;
                if (prev + 16u > max_prev_end) max_prev_end = prev + 16u;
                has_prev = 1;
            }

            const __m128i ra = _mm_loadu_si128((const __m128i*)(ls + src));
            const __m128i rb = _mm_loadu_si128((const __m128i*)(ls + prev));
            const int need_mask = (int)((k_op_lane_mask >> (op * 4u)) & 0xFu);
#if !defined(SPU_XFLOAT_RUNTIME)
            const int m_raw = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(ra, rb)));
            if ((m_raw & need_mask) == need_mask) {
                emit = 0;
            } else
#endif
            {
#if !defined(SPU_XFLOAT_RUNTIME)
                const int m = ed_fceq4_mask_lims(_mm_shuffle_epi8(ra, bswap),
                                                 _mm_shuffle_epi8(rb, bswap),
                                                 xflim_lo, xflim_hi);
#else
                const int m = ed_fceq4_mask(_mm_shuffle_epi8(ra, bswap),
                                            _mm_shuffle_epi8(rb, bswap));
#endif
                emit = ((m & need_mask) != need_mask);
            }
        }
        if (n_emit != 0u || emit) {
            if (src < min_src) min_src = src;
            if (src + src_sz > max_src_end) max_src_end = src + src_sz;
        }
        if (!emit) continue;

        /* Keep the command word in raw LS byte order in packed items: the packet
         * header copies it verbatim, so this drops the BE load bswap and the
         * commit-time bswap (one shift of the packed item supplies the high dword). */
        const uint32_t cmd_raw = ed_ld32_raw_p(pdesc + 8u);
        if (op <= 3u) {
            need += 24u;
            items[n_emit++] = ((uint64_t)op << 60) | ((uint64_t)src << 42) | (uint64_t)cmd_raw;
        } else if (op == 4u) {
            has_op4 = 1;
            need += 40u;
            items[n_emit++] = ((uint64_t)op << 60) | ((uint64_t)src << 42) | (uint64_t)cmd_raw;
        } else if (op == 5u) {
            has_op5 = 1;
            need += 56u;
            items[n_emit++] = ((uint64_t)op << 60) | ((uint64_t)src << 42) | (uint64_t)cmd_raw;
        } else {
            /* op 6, 7, 8, 9: indexed 16-byte scatter into r94 + 10896 */
            const uint32_t cmd_id = __builtin_bswap32(cmd_raw);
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
            /* Ensure scatter target does not alias table list or list pointer entry. */
            if (__builtin_expect(ed_ovl(dst_tbl, 4096u, list, 2u + n * 2u) ||
                                 ed_ovl(dst_tbl, 4096u, base_tbl + cmd_id * 4u + 24u, 4u), 0)) return 0;
            items[n_emit++] = ((uint64_t)op << 60) | ((uint64_t)src << 42) |
                              ((uint64_t)list << 16) | (uint64_t)n;
        }
    }

    if (n_emit == 0u) {
        return (1ull << 63) | (uint64_t)count;
    }

    /* Hoist the input bounding-box predicates once; has_prev is only set when a
     * comparison read prev after an earlier emitted packet (the only case where
     * interleaved lifted writes could alias it). */
    const int has_src = (min_src < max_src_end);
    const uint32_t src_sz_range = max_src_end - min_src;
    const uint32_t prev_sz = max_prev_end - min_prev;

    if (need > 0u) {
        if (__builtin_expect(cur0 + need < cur0 || cur0 + need > buf_end || cur0 + need > SPU_LS_SIZE, 0)) return 0;
        if (__builtin_expect(ed_ovl(cur0, need, r84, 16u) ||
                             ed_ovl(cur0, need, obj, 80u + count * 12u), 0)) return 0;
        if (has_src && __builtin_expect(ed_ovl(cur0, need, min_src, src_sz_range), 0)) return 0;
        if (has_prev && __builtin_expect(ed_ovl(cur0, need, min_prev, prev_sz), 0)) return 0;
        if (has_op4 && __builtin_expect(ed_ovl(cur0, need, 0x12500u, 32u), 0)) return 0;
        if (has_op5 && __builtin_expect(ed_ovl(cur0, need, 0x124D0u, 48u), 0)) return 0;
    }
    const uint32_t s_lo = has_op5 ? 0x124D0u : 0x12500u;
    const uint32_t s_hi = has_op4 ? 0x12520u : 0x12500u;
    const uint32_t s_sz = s_hi - s_lo;
    if (has_op4 || has_op5) {
        if (has_src && __builtin_expect(ed_ovl(s_lo, s_sz, min_src, src_sz_range), 0)) return 0;
        if (has_prev && __builtin_expect(ed_ovl(s_lo, s_sz, min_prev, prev_sz), 0)) return 0;
        if (__builtin_expect(ed_ovl(s_lo, s_sz, r84, 16u) ||
                             ed_ovl(s_lo, s_sz, obj, 80u + count * 12u), 0)) return 0;
    }
    if (has_tbl) {
        const uint32_t dst_tbl = r94 + 10896u;
        if (__builtin_expect(ed_ovl(dst_tbl, 4096u, obj, 80u + count * 12u) ||
                             ed_ovl(dst_tbl, 4096u, r84, 16u), 0)) return 0;
        if (has_src && __builtin_expect(ed_ovl(dst_tbl, 4096u, min_src, src_sz_range), 0)) return 0;
        if (has_prev && __builtin_expect(ed_ovl(dst_tbl, 4096u, min_prev, prev_sz), 0)) return 0;
        if (need > 0u && __builtin_expect(ed_ovl(dst_tbl, 4096u, cur0, need), 0)) return 0;
        if ((has_op4 || has_op5) && __builtin_expect(ed_ovl(dst_tbl, 4096u, s_lo, s_sz), 0)) return 0;
    }

    /* Hoist invariant scratch tail words for op 4/5 (zero bswap, zero STLF stall). */
    uint64_t p4_0 = 0, p4_1 = 0, last_op4_s0 = 0, last_op4_s1 = 0;
    uint32_t p5_0 = 0, p5_1 = 0, p5_2 = 0, last_op5_src = 0;
    uint32_t cur = cur0;
    int32_t dirty = 0;

    if (__builtin_expect(!has_op4 && !has_op5 && !has_tbl, 1)) {
        uint8_t* dst = ls + cur;
        uint32_t j = 0u;
        for (; j + 3u < n_emit; j += 4u) {
            const uint64_t it0 = items[j];
            const uint64_t it1 = items[j + 1u];
            const uint64_t it2 = items[j + 2u];
            const uint64_t it3 = items[j + 3u];
            const __m128i raw0 = _mm_loadu_si128((const __m128i*)(ls + ((it0 >> 42) & 0x3FFFFu)));
            const __m128i raw1 = _mm_loadu_si128((const __m128i*)(ls + ((it1 >> 42) & 0x3FFFFu)));
            const __m128i raw2 = _mm_loadu_si128((const __m128i*)(ls + ((it2 >> 42) & 0x3FFFFu)));
            const __m128i raw3 = _mm_loadu_si128((const __m128i*)(ls + ((it3 >> 42) & 0x3FFFFu)));
            ed_wr_pkt_hdr_item_p(dst,        0xFC1E1400u, it0);
            _mm_storeu_si128((__m128i*)(dst +  8u), raw0);
            ed_wr_pkt_hdr_item_p(dst + 24u,  0xFC1E1400u, it1);
            _mm_storeu_si128((__m128i*)(dst + 32u), raw1);
            ed_wr_pkt_hdr_item_p(dst + 48u,  0xFC1E1400u, it2);
            _mm_storeu_si128((__m128i*)(dst + 56u), raw2);
            ed_wr_pkt_hdr_item_p(dst + 72u,  0xFC1E1400u, it3);
            _mm_storeu_si128((__m128i*)(dst + 80u), raw3);
            dst += 96u;
        }
        for (; j < n_emit; j++) {
            const uint64_t it  = items[j];
            const __m128i raw  = _mm_loadu_si128((const __m128i*)(ls + ((it >> 42) & 0x3FFFFu)));
            ed_wr_pkt_hdr_item_p(dst, 0xFC1E1400u, it);
            _mm_storeu_si128((__m128i*)(dst + 8u), raw);
            dst += 24u;
        }
        cur = (uint32_t)(dst - ls);
    } else {
        if (has_op4) {
            memcpy(&p4_0, ls + 0x12508u, 8);
            memcpy(&p4_1, ls + 0x12518u, 8);
        }
        if (has_op5) {
            memcpy(&p5_0, ls + 0x124DCu, 4);
            memcpy(&p5_1, ls + 0x124ECu, 4);
            memcpy(&p5_2, ls + 0x124FCu, 4);
        }
        const __m128i swap16_be = _mm_setr_epi8(2,3,0,1, 6,7,4,5, 10,11,8,9, 14,15,12,13);
        uint8_t* const dst_tbl_ptr = ls + (r94 + 10896u);
        uint8_t* dst = ls + cur;

        for (uint32_t j = 0; j < n_emit; j++) {
            const uint64_t it  = items[j];
            const uint32_t op  = (uint32_t)(it >> 60);
            const uint32_t src = (uint32_t)((it >> 42) & 0x3FFFFu);
            const uint8_t* psrc = ls + src;

            if (op <= 3u) {
                ed_wr_pkt_hdr_item_p(dst, 0xFC1E1400u, it);
                __m128i raw = _mm_loadu_si128((const __m128i*)psrc);
                _mm_storeu_si128((__m128i*)(dst + 8u), raw);
                dst += 24u;
            } else if (op == 4u) {
                uint64_t s0, s1;
                memcpy(&s0, psrc + 0u, 8);
                memcpy(&s1, psrc + 8u, 8);
                last_op4_s0 = s0;
                last_op4_s1 = s1;
                ed_wr_pkt_hdr_item_p(dst, 0xFC1E2400u, it);
                memcpy(dst +  8u, &s0,   8);
                memcpy(dst + 16u, &p4_0, 8);
                memcpy(dst + 24u, &s1,   8);
                memcpy(dst + 32u, &p4_1, 8);
                dst += 40u;
            } else if (op == 5u) {
                last_op5_src = src;
                ed_wr_pkt_hdr_item_p(dst, 0xFC1E3400u, it);
                memcpy(dst +  8u, psrc +  0u, 12);
                memcpy(dst + 20u, &p5_0,       4);
                memcpy(dst + 24u, psrc + 12u, 12);
                memcpy(dst + 36u, &p5_1,       4);
                memcpy(dst + 40u, psrc + 24u, 12);
                memcpy(dst + 52u, &p5_2,       4);
                dst += 56u;
            } else {
                const uint32_t list = (uint32_t)((it >> 16) & 0x3FFFFu);
                const uint32_t n    = (uint32_t)(it & 0xFFFFu);
                const __m128i raw    = _mm_loadu_si128((const __m128i*)psrc);
                const __m128i be_rot = _mm_shuffle_epi8(raw, swap16_be);
                ed_scatter16(dst_tbl_ptr, ls + list + 3u, n, be_rot);
                dirty = 1;
            }
        }
        cur = (uint32_t)(dst - ls);
        if (has_op4) {
            memcpy(ls + 0x12500u, &last_op4_s0, 8);
            memcpy(ls + 0x12510u, &last_op4_s1, 8);
        }
        if (has_op5) {
            memcpy(ls + 0x124D0u, ls + last_op5_src +  0u, 12);
            memcpy(ls + 0x124E0u, ls + last_op5_src + 12u, 12);
            memcpy(ls + 0x124F0u, ls + last_op5_src + 24u, 12);
        }
    }
    if (cur != cur0) {
        ed_wr32_be(ls, r84 + 8u, cur);
    }
    return (1ull << 63) | ((uint64_t)(uint32_t)dirty << 32) | (uint64_t)count;
}

static inline int spu_nk_eDF40_8140(spu_context* ctx) {
    const uint64_t res = spu_nk_eDF40_8140_args(
        ctx, ctx->gpr[1]._u32[0],
        ctx->gpr[3]._u32[0], ctx->gpr[4]._u32[0], ctx->gpr[5]._u32[0],
        ctx->gpr[6]._u32[0], ctx->gpr[7]._u32[0]);
    if (__builtin_expect(!(res >> 63), 0)) return 0;
    ctx->gpr[3] = spu_il((int32_t)((res >> 32) & 1u));
    ctx->pc = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint32_t)res;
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

    const uint32_t slot_raw = ed_ld32_raw_p(ls + ((r82 + 340u) & 0x3FFFCu));
    const int32_t slot = (int32_t)__builtin_bswap32(slot_raw);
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

    const uint32_t buf_end  = ed_rd32_be(ls, r83 + 4u);
    const uint32_t cur      = ed_rd32_be(ls, r83 + 8u);
    const uint32_t next_cur = cur + 24u;
    if (__builtin_expect((cur & 3u) != 0u || cur > SPU_LS_SIZE - 24u, 0)) return 0;
    if (__builtin_expect(next_cur > buf_end, 0)) return 0;
    if (__builtin_expect(ed_ovl(cur, 24u, r82, 368u) ||
                         ed_ovl(cur, 24u, r83, 16u) ||
                         ed_ovl(cur, 24u, r1, 0xC0u) ||
                         ed_ovl(cur, 24u, r105, 32u) ||
                         ed_ovl(cur, 24u, r13, 12u), 0)) return 0;

    /* Keep col0/1/2 in raw BE order: zero bswap on all 6 stack stores. One 16B
     * load brings all three 4-byte columns in; pshufb expands each to 4 lanes
     * (replacing 3 movd + 3 pmovzxbd). r105 <= LS_SIZE - 32 leaves 16B in bounds. */
    const __m128i cols_raw = _mm_loadu_si128((const __m128i*)(const void*)(ls + r105 + 12u));
    const uint32_t col0_be = (uint32_t)_mm_cvtsi128_si32(cols_raw);
    const uint32_t col1_be = (uint32_t)_mm_extract_epi32(cols_raw, 1);
    const uint32_t col2_be = (uint32_t)_mm_extract_epi32(cols_raw, 2);

    memcpy(ls + r1 + 0x50u, &col0_be, 4);
    memcpy(ls + r1 + 0x40u, &col1_be, 4);
    memcpy(ls + r1 + 0x30u, &col2_be, 4);
    memcpy(ls + r1 + 0x20u, &col0_be, 4);
    memcpy(ls + r1 + 0x80u, &col1_be, 4);
    memcpy(ls + r1 + 0x90u, &col2_be, 4);

    /* Expand bytes (b0, b1, b2, b3) zero-extended to 32-bit lanes (lane 3 zeroed on BE store). */
    const __m128i c0 = _mm_shuffle_epi8(cols_raw,
        _mm_setr_epi8(0,-1,-1,-1, 1,-1,-1,-1, 2,-1,-1,-1, 3,-1,-1,-1));
    const __m128i c1 = _mm_shuffle_epi8(cols_raw,
        _mm_setr_epi8(4,-1,-1,-1, 5,-1,-1,-1, 6,-1,-1,-1, 7,-1,-1,-1));
    const __m128i c2 = _mm_shuffle_epi8(cols_raw,
        _mm_setr_epi8(8,-1,-1,-1, 9,-1,-1,-1, 10,-1,-1,-1, 11,-1,-1,-1));

    /* Fold (1/255) * 4.0f -> 4/255 (exact exponent +2: 0x3B808080 + 0x01000000 = 0x3C808080). */
    const uint32_t u_4_255 = 0x3C808080u;
    float f_4_255; memcpy(&f_4_255, &u_4_255, 4);
    const __m128 v_4_255  = _mm_set1_ps(f_4_255);
    const __m128 v_two    = _mm_set1_ps(2.0f);
    const __m128 v_one    = _mm_set1_ps(1.0f);
    const __m128 v_zero   = _mm_setzero_ps();

    const __m128 v0 = _mm_fmsub_ps(_mm_cvtepi32_ps(c0), v_4_255, v_two);
    const __m128 v1 = _mm_fmsub_ps(_mm_cvtepi32_ps(c1), v_4_255, v_two);
    const __m128 v2 = _mm_fmsub_ps(_mm_cvtepi32_ps(c2), v_4_255, v_two);

    /* Load w (r13 <= 0x3FFF0 guarantees 16B in-bounds) and apply spu__xfq once. */
    const __m128 w  = spu__xfq(ed_f4_ld(ls, r13));
    const __m128 wx = _mm_shuffle_ps(w, w, _MM_SHUFFLE(0,0,0,0));
    const __m128 wy = _mm_shuffle_ps(w, w, _MM_SHUFFLE(1,1,1,1));
    const __m128 wz = _mm_shuffle_ps(w, w, _MM_SHUFFLE(2,2,2,2));

    const __m128 acc = _mm_fmadd_ps(wz, v2, _mm_fmadd_ps(wy, v1, _mm_mul_ps(wx, v0)));
    /* Exact SPU clamp: selb(0, selb(acc, 1, fcgt(acc, 1)), fcgt(t, 0)) */
    const __m128 t   = _mm_blendv_ps(acc, v_one, _mm_cmpgt_ps(acc, v_one));
    const __m128 out = _mm_and_ps(t, _mm_cmpgt_ps(t, v_zero));

    /* Byte-swap lanes 0..2 and zero lane 3 in a single pshufb. */
    const __m128i out_be = _mm_shuffle_epi8(_mm_castps_si128(out), ed_bswap_xyz_mask());
    _mm_store_si128((__m128i*)(ls + r1 + 0xB0u), out_be);

    ed_wr_pkt_hdr_raw(ls, cur, 0xFC1E1400u, slot_raw);
    _mm_storeu_si128((__m128i*)(ls + cur + 8u), out_be);
    ed_wr32_be(ls, r83 + 8u, next_cur);

    /* Normal path (74B0) compares loop count *(i32*)(r82 + 360) and only rotates full qword if looping. */
    const int32_t new_r15_w0 = (int32_t)ed_rd32_be(ls, r82 + 360u);
    const u128 next_r89 = spu_ai(ctx->gpr[89], 1);
    ctx->gpr[89] = next_r89;
    ctx->gpr[84] = spu_ai(ctx->gpr[84], 4);
    ctx->steps += 2u;
    if (new_r15_w0 > (int32_t)next_r89._u32[0]) {
        const u128 next_r13 = spu_ai(ctx->gpr[13], 12);
        ctx->gpr[13] = next_r13;
        ctx->gpr[15] = ed_ld_rotqby_w4(ls, r82 + 360u);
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

    const uint32_t slot_raw = ed_ld32_raw_p(ls + ((r82 + 0x150u) & 0x3FFFCu));
    const int32_t slot = (int32_t)__builtin_bswap32(slot_raw);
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
    if (__builtin_expect((cur & 3u) != 0u || cur > SPU_LS_SIZE - 24u, 0)) return 0;
    if (__builtin_expect(next_cur > buf_end, 0)) return 0;
    if (__builtin_expect(ed_ovl(cur, 24u, r82, 368u) ||
                         ed_ovl(cur, 24u, r83, 16u) ||
                         ed_ovl(cur, 24u, r1 + 0xC0u, 16u), 0)) return 0;

    const int32_t rem1  = r100 % prod;
    const int32_t rem2  = rem1 % a;
    const int32_t quot2 = rem1 / a;

    /* Parallel int->float conversion + branchless 2-lane frest/fi + NR refinement. */
    const __m128 f4  = _mm_cvtepi32_ps(_mm_setr_epi32(a, b, rem2, quot2));
    const __m128 yab = ed_frest_fi_v2_nz(f4);
    const __m128 num = _mm_shuffle_ps(f4, f4, _MM_SHUFFLE(3, 2, 3, 2));
    const __m128 p   = _mm_mul_ps(num, yab);
    const __m128 e   = _mm_fnmadd_ps(p, f4, num);
    const __m128 xy  = _mm_fmadd_ps(e, yab, p);
    const __m128 out = _mm_shuffle_ps(xy, xy, _MM_SHUFFLE(1, 1, 1, 0));

    const __m128i out_be = _mm_shuffle_epi8(_mm_castps_si128(out), ed_bswap_mask());
    _mm_store_si128((__m128i*)(ls + r1 + 0xC0u), out_be);

    ed_wr_pkt_hdr_raw(ls, cur, 0xFC1E1400u, slot_raw);
    _mm_storeu_si128((__m128i*)(ls + cur + 8u), out_be);
    ed_wr32_be(ls, r83 + 8u, next_cur);

    /* Normal path (71E8) compares loop count *(i32*)(r82 + 360) and only rotates full qword if looping. */
    const int32_t new_r15_w0 = (int32_t)ed_rd32_be(ls, r82 + 360u);
    const u128 next_r89 = spu_ai(ctx->gpr[89], 1);
    ctx->gpr[89] = next_r89;
    ctx->gpr[84] = spu_ai(ctx->gpr[84], 4);
    ctx->steps += 4u;
    if (new_r15_w0 > (int32_t)next_r89._u32[0]) {
        const u128 next_r13 = spu_ai(ctx->gpr[13], 8);
        ctx->gpr[13] = next_r13;
        ctx->gpr[15] = ed_ld_rotqby_w4(ls, r82 + 360u);
        ctx->gpr[85] = next_r13;
        ctx->pc = 0x6510u;
        return 1;
    }
    ctx->pc = 0x661Cu;
    return 2;
}

/* ============================================================================
 * Kernel 4: eDF40::0000FCA0 -> 0000FD68 -> 0000FDD8 -> 0000FBA8 -> 0000FBF0
 *   Fuses 3 DMA GETs (single volatile-env check + constant-size 32B fast paths
 *   + aligned block), eliminates 32-step div-by-3 setup and intermediate XFERs.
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

    const int env_ok = ed_dma_fast_env_ok(ctx);

    /* DMA #1: 32 bytes from *(r91 + 4) into r87 + (r88 << 5) + 21760 */
    const uint32_t tag0 = ed_rd32_be(ls, tag_slot0);
    const uint32_t ea0  = ed_rd32_be(ls, r91 + 4u);
    const uint32_t lsa0 = r87 + (r88 << 5) + 21760u;
    ed_dma_get_env_ok(ctx, env_ok, lsa0, ea0, 32u, tag0);

    uint32_t r94_out = ctx->gpr[94]._u32[0];
    const uint32_t v91_0_raw = ed_rd32_raw(ls, r91 + 0u);
    const uint32_t v83_0_raw = ed_rd32_raw(ls, r83 + 0u);
    if (v91_0_raw != v83_0_raw) {
        /* Exact signed div/rem by 3 matching FD68, UB-free for INT32_MIN. */
        const int32_t  num  = (int32_t)(r89 + 1u);
        const uint32_t anum = (num < 0) ? (0u - (uint32_t)num) : (uint32_t)num;
        int32_t rem = (int32_t)(anum % 3u);
        if (num < 0) rem = -rem;
        r94_out = (uint32_t)rem;

        const uint32_t sz1  = (ed_rd32_be(ls, r84 + 1124u) + 15u) & ~15u;
        const uint32_t lsa1 = r87 + (r94_out << 9) + 21888u;
        ed_dma_get_env_ok(ctx, env_ok, lsa1, __builtin_bswap32(v91_0_raw), sz1, tag0);
    }

    /* DMA #3 (0xFDD8): 32 bytes from *(r91 + 8) if changed vs *(r83 + 8) */
    uint32_t r92_out = r93;
    const uint32_t v83_8_raw = ed_rd32_raw(ls, r83 + 8u);
    const uint32_t v91_8_raw = ed_rd32_raw(ls, r91 + 8u);
    if (v83_8_raw != v91_8_raw) {
        r92_out = 1u - r93;
        const uint32_t lsa2 = r87 + (r92_out << 5) + 23424u;
        ed_dma_get_env_ok(ctx, env_ok, lsa2, __builtin_bswap32(v91_8_raw), 32u, tag0);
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
    ctx->gpr[72] = ed_pref_u32(tag_mask);
    ctx->gpr[80] = ed_pref_u32(tag_mask);
    ctx->gpr[81] = ed_pref_u32(tag_idx);
    ctx->gpr[82] = ed_pref_u32(tag_mask);
    ctx->gpr[85] = spu_il(1);
    ctx->gpr[86] = ed_pref_u32(r86_out);
    ctx->gpr[92] = ed_pref_u32(r92_out);
    ctx->gpr[94] = ed_pref_u32(r94_out);
    ctx->steps += 4u;

    /* 0xFBF0 branch check: byte at (r84 + 776) == 0 OR ((w0(ls[r86_out & ~15]) >> 5) & 7) == *(r84 + 1412).
     * Bits 5..7 of BE word 0 sit directly in byte +3 (zero bswap32). */
    if (ls[(r84 + 776u) & SPU_LS_MASK] == 0u) {
        ctx->pc = 0xFE38u;
        return 1;
    }
    const uint32_t r18_w   = (uint32_t)(ls[(r86_out & 0x3FFF0u) + 3u] >> 5);
    const uint32_t r10_raw = ed_rd32_raw(ls, r84 + 1412u);
    if (r10_raw == (r18_w << 24)) {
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
static __attribute__((noinline)) int ed_5348_slow(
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

    /* Pre-pass validates bounds and caches (tag, r19) so commit never re-reads r81 or recomputes idx*44. */
    uint64_t pkts[256];
    uint32_t min_src = 0xFFFFFFFFu, max_src_end = 0u;
    const uint8_t* p81 = ls + r81;
    for (uint32_t i = 0; i < count; i++, p81 += 8u) {
        const uint32_t tag = ed_ld32_be_p(p81 + 0u);
        const uint32_t idx = ed_ld32_be_p(p81 + 4u);
        const uint64_t r19_64 = (uint64_t)r4_prev + (uint64_t)idx * 44ull;
        if (__builtin_expect(r19_64 > (uint64_t)(SPU_LS_SIZE - 40u), 0)) return 0;
        const uint32_t r19 = (uint32_t)r19_64;
        if (r19 + 4u < min_src) min_src = r19 + 4u;
        if (r19 + 40u > max_src_end) max_src_end = r19 + 40u;
        pkts[i] = ((uint64_t)tag << 32) | (uint64_t)r19;
    }
    const uint32_t r81_sz = (count * 8u > 0x54u) ? (count * 8u) : 0x54u;
    if (__builtin_expect(ed_ovl(cur0, total, r6_buf, 16u) ||
                         ed_ovl(cur0, total, r81, r81_sz) ||
                         (min_src < max_src_end && ed_ovl(cur0, total, min_src, max_src_end - min_src)), 0))
        return 0;

    uint8_t* dst = ls + cur0;
    for (uint32_t i = 0; i < count; i++) {
        const uint64_t pk  = pkts[i];
        const uint32_t tag = (uint32_t)(pk >> 32);
        const uint32_t r19 = (uint32_t)pk;
        const uint32_t hdr0 = ((tag << 5) + 6656u) | 0x001C0000u;
        const uint32_t hdr1 = ((tag << 2) + 6208u) | 0x00040000u;
        const uint8_t* src = ls + r19;
        const uint32_t w36_raw = ed_ld32_raw_p(src + 36u);
        const uint64_t tail = (uint64_t)__builtin_bswap32(hdr1) | ((uint64_t)w36_raw << 32);
        /* Header word replaces the first 4B of the payload load so the 40B record
         * needs one fewer store (AVX2: 32B + tail 8B; SSE: 16B + 16B + tail 8B).
         * src+0..39 is in-bounds and the first dword's loaded value is discarded,
         * so configured overlap checks on [src+4..src+40) remain exact. */
        const uint32_t hdr0_raw = __builtin_bswap32(hdr0);
#if defined(__AVX2__)
        const __m256i m = _mm256_blend_epi32(
            _mm256_loadu_si256((const __m256i*)(src + 0u)),
            _mm256_castsi128_si256(_mm_cvtsi32_si128((int)hdr0_raw)), 0x01);
        _mm256_storeu_si256((__m256i*)(dst + 0u), m);
#else
        const __m128i m0 = _mm_insert_epi32(
            _mm_loadu_si128((const __m128i*)(src + 0u)), (int)hdr0_raw, 0);
        const __m128i m1 = _mm_loadu_si128((const __m128i*)(src + 16u));
        _mm_storeu_si128((__m128i*)(dst + 0u), m0);
        _mm_storeu_si128((__m128i*)(dst + 16u), m1);
#endif
        memcpy(dst + 32u, &tail, 8);
        dst += 40u;
    }
    ed_wr32_be_p(ls + r6_buf + 8u, cur0 + total);
    return 1;
}

static inline __attribute__((always_inline)) int spu_nk_eDF40_5348_inline(
    spu_context* ctx, uint32_t r3_obj, uint32_t r4_prev, uint32_t r6_buf)
{
    return ed_5348_slow(ctx, r3_obj, r4_prev, r6_buf);
}

/* ============================================================================
 * Kernel 6 (shared body): eDF40::00010000 -> 0x10318 / 0x102E0
 *   SSE4.1/FMA3 matrix transpose + 3x4*3x4 multiply + vector transform.
 *   merge_is_be: 1 when q29_in is LE-word-order (10000 entry),
 *                0 when q29_in is raw BE bytes from LS (FE38 entry).
 *   Returns: 0=fallback (e.g. C2F8 fallthrough), 1=jump to 0x10318, 2=jump to 0x102E0.
 * ============================================================================ */
static inline __attribute__((always_inline)) int ed_10000_body_ex(
    spu_context* ctx, uint32_t r1, uint32_t r84, uint32_t r19,
    __m128i q29_in, __m128i q82, __m128i q42, __m128i q44, __m128i q53,
    __m128i q23, __m128 m20_in, __m128 m72_in, __m128 m61_in, __m128 m37_in,
    int merge_is_be)
{
    uint8_t* __restrict ls = ctx->ls;
    if (__builtin_expect((r1 & 15u) != 0u || (r84 & 3u) != 0u, 0)) return 0;
    if (__builtin_expect(r1 > SPU_LS_SIZE - 0x280u || r84 > SPU_LS_SIZE - 780u, 0)) return 0;

    /* Check branch condition first so return 0 is 100% side-effect-free.
     * Exact match to 0x10000:
     *   byte1 != 0             -> 0x10318 (B2C8)
     *   byte1 == 0 && byte2==0 -> 0x102E0 (9838)
     *   byte1 == 0 && byte2!=0 -> fallthrough to C2F8 (return 0) */
    if (__builtin_expect(r19 != r84 + 772u, 0)) return 0;
    const uint8_t byte1 = ls[(r84 + 772u) & SPU_LS_MASK];
    const uint8_t byte2 = (byte1 == 0u) ? ls[(r84 + 773u) & SPU_LS_MASK] : 0u;
    if (__builtin_expect(byte1 == 0u && byte2 != 0u, 0)) return 0;

    const __m128i q10_raw = _mm_loadu_si128((const __m128i*)(ls + 0x12170u));
    const __m128i q103    = spu__vi(ctx->gpr[103]);
    const __m128  m20     = spu__xfq(m20_in);
    const __m128  m72     = spu__xfq(m72_in);
    const __m128  m61     = spu__xfq(m61_in);
    const __m128  m37     = spu__xfq(m37_in);

    /* Fast SSE4.1 transpose when 0x12160/0x12170 are standard mergeh/mergel masks.
     * On FE38 path (merge_is_be == 0), compare raw BE bytes to skip 2 pshufbs on hot path. */
    const __m128i bswap  = ed_bswap_mask();
    const __m128i std_mh = ed_std_mh_mask();
    const __m128i std_ml = ed_std_ml_mask();
    /* q10_raw is always raw LS bytes, so it compares directly against std_ml;
     * only q29_in has LE-word order on the 10000 entry path. */
    const int is_std_merge = merge_is_be
        ? (ed_eq128(q29_in, _mm_shuffle_epi8(std_mh, bswap)) &&
           ed_eq128(q10_raw, std_ml))
        : (ed_eq128(q29_in, std_mh) && ed_eq128(q10_raw, std_ml));

    __m128i c0i, c1i, c2i, c3i;
    if (__builtin_expect(is_std_merge, 1)) {
        const __m128i t0 = _mm_unpacklo_epi32(q82, q44);
        const __m128i t1 = _mm_unpacklo_epi32(q42, q103);
        const __m128i t2 = _mm_unpackhi_epi32(q82, q44);
        const __m128i t3 = _mm_unpackhi_epi32(q42, q103);
        c0i = _mm_unpacklo_epi32(t0, t1);
        c1i = _mm_unpackhi_epi32(t0, t1);
        c2i = _mm_unpacklo_epi32(t2, t3);
        c3i = _mm_unpackhi_epi32(t2, t3);
    } else {
        const __m128i q29 = merge_is_be ? q29_in : _mm_shuffle_epi8(q29_in, bswap);
        const __m128i q10 = _mm_shuffle_epi8(q10_raw, bswap);
        const __m128i r45 = ed_shufb_i(q82, q44,  q29);
        const __m128i r46 = ed_shufb_i(q42, q103, q29);
        const __m128i r6  = ed_shufb_i(q82, q44,  q10);
        const __m128i r28 = ed_shufb_i(q42, q103, q10);
        c0i = ed_shufb_i(r45, r46, q29);
        c1i = ed_shufb_i(r45, r46, q10);
        c2i = ed_shufb_i(r6,  r28, q29);
        c3i = ed_shufb_i(r6,  r28, q10);
    }

    /* Hoist spu__xfq once per column before broadcasts (24 pmins -> 8 pmins). */
    const __m128 c0 = spu__xfq(_mm_castsi128_ps(c0i));
    const __m128 c1 = spu__xfq(_mm_castsi128_ps(c1i));
    const __m128 c2 = spu__xfq(_mm_castsi128_ps(c2i));
    const __m128 c3 = spu__xfq(_mm_castsi128_ps(c3i));

    const __m128 r70 = _mm_fmadd_ps(m61, _mm_shuffle_ps(c0, c0, _MM_SHUFFLE(2,2,2,2)),
                       _mm_fmadd_ps(m72, _mm_shuffle_ps(c0, c0, _MM_SHUFFLE(1,1,1,1)),
                                    _mm_mul_ps(m20, _mm_shuffle_ps(c0, c0, _MM_SHUFFLE(0,0,0,0)))));
    const __m128 r80 = _mm_fmadd_ps(m61, _mm_shuffle_ps(c1, c1, _MM_SHUFFLE(2,2,2,2)),
                       _mm_fmadd_ps(m72, _mm_shuffle_ps(c1, c1, _MM_SHUFFLE(1,1,1,1)),
                                    _mm_mul_ps(m20, _mm_shuffle_ps(c1, c1, _MM_SHUFFLE(0,0,0,0)))));
    const __m128 r52 = _mm_fmadd_ps(m61, _mm_shuffle_ps(c2, c2, _MM_SHUFFLE(2,2,2,2)),
                       _mm_fmadd_ps(m72, _mm_shuffle_ps(c2, c2, _MM_SHUFFLE(1,1,1,1)),
                                    _mm_mul_ps(m20, _mm_shuffle_ps(c2, c2, _MM_SHUFFLE(0,0,0,0)))));
    const __m128 r55 = _mm_fmadd_ps(m61, _mm_shuffle_ps(c3, c3, _MM_SHUFFLE(2,2,2,2)),
                       _mm_fmadd_ps(m72, _mm_shuffle_ps(c3, c3, _MM_SHUFFLE(1,1,1,1)),
                                    _mm_mul_ps(m20, _mm_shuffle_ps(c3, c3, _MM_SHUFFLE(0,0,0,0)))));

    /* Pure SIMD r83 = (q53[2], q53[3], q23[0], q23[0]) and r3 = (q53[2], q53[3], q23[0], 0). */
    const __m128i t83 = _mm_castps_si128(
        _mm_shuffle_ps(_mm_castsi128_ps(q53), _mm_castsi128_ps(q23), _MM_SHUFFLE(0, 0, 3, 2)));
    const __m128  r3  = _mm_castsi128_ps(_mm_blend_epi16(t83, _mm_setzero_si128(), 0xC0));
    const __m128  qr3 = spu__xfq(r3);
    const __m128  v3x = _mm_shuffle_ps(qr3, qr3, _MM_SHUFFLE(0,0,0,0));
    const __m128  v3y = _mm_shuffle_ps(qr3, qr3, _MM_SHUFFLE(1,1,1,1));
    const __m128  v3z = _mm_shuffle_ps(qr3, qr3, _MM_SHUFFLE(2,2,2,2));

    const __m128 r51 = _mm_fmadd_ps(r52, v3z, _mm_fmadd_ps(r80, v3y, _mm_mul_ps(r70, v3x)));
    const __m128 r50 = _mm_add_ps(r55, m37);
    const __m128 r48 = _mm_add_ps(r50, r51);
    /* Load/xfq r49 (m84+0xB0) late so it is not live across the transpose and
     * three matrix rows; still precedes the first output LS store below. */
    const __m128 r45 = _mm_sub_ps(r48,
        spu__xfq(ed_f4_ld(ls, (r84 + 0xB0u) & 0x3FFF0u)));
    const __m128 r44 = _mm_blend_ps(r45, _mm_set1_ps(1.0f), 0x8);

#if defined(__AVX2__)
    ed_f4_st_pair(ls + r1 + 0x240u, r70, r80);
    ed_f4_st_pair(ls + r1 + 0x260u, r52, r44);
#else
    ed_f4_st(ls, r1 + 0x240u, r70);
    ed_f4_st(ls, r1 + 0x250u, r80);
    ed_f4_st(ls, r1 + 0x260u, r52);
    ed_f4_st(ls, r1 + 0x270u, r44);
#endif

    ed_st_gpr2i(ctx, 2, _mm_setr_epi32(-1, -1, -1, 0), _mm_castps_si128(r3));
    ctx->gpr[93] = spu__vo(_mm_shuffle_epi32(c0i, _MM_SHUFFLE(1, 0, 3, 2))); /* rotqbyi(c0, 8) */
    /* Exact match to spu_xsbh(spu_ceqbi(spu_il(byte1), 0)): 0xFFFFFFFF if byte1==0 else 0xFFFF0000. */
    ed_st_gpr2i(ctx, 82, _mm_set1_epi32(byte1 ? (int)0xFFFF0000u : -1), t83);
    ctx->steps += 2u;

    if (byte1 != 0u) {
        ctx->gpr[80] = spu__vo(_mm_castps_si128(r80));
        ctx->pc = 0x10318u;
        return 1;
    }
    ctx->gpr[80] = spu_il(773);
    ctx->pc = 0x102E0u;
    return 2;
}

static inline int spu_nk_eDF40_10000(spu_context* ctx) {
    const uint8_t* ls = ctx->ls;
    return ed_10000_body_ex(
        ctx,
        ctx->gpr[1]._u32[0], ctx->gpr[84]._u32[0], ctx->gpr[19]._u32[0],
        spu__vi(ctx->gpr[29]), spu__vi(ctx->gpr[82]), spu__vi(ctx->gpr[42]),
        spu__vi(ctx->gpr[44]), spu__vi(ctx->gpr[53]),
        ed_ld_u32x4(ls, 0x12870u),
        ed_f4_ld(ls, 0x127D0u), ed_f4_ld(ls, 0x127E0u),
        ed_f4_ld(ls, 0x127F0u), ed_f4_ld(ls, 0x12800u), 1);
}

/* ============================================================================
 * Kernel 5: eDF40::0000FE38 -> 00005348 -> 00008140 -> 0000FF40 -> 0000FFD0
 *           -> 00010000
 *   3 constant-size DMA GETs (fused fast-path guard + AVX2/SSE2 copy), native
 *   5348, direct native 8140 (zero spu_drain_call, strict ls[r102+8] rollback
 *   on fallback), tag wait, and fused 10000 matrix prep.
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
    /* Ensure the 3 DMA targets (0x127D0..0x128B0) do not alias r86/r83/r84/r102 so rollback is safe. */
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
    ed_fe38_dma_regs_t dma_regs;
    int dma_cached = ed_dma_get_fe38_triple(ctx, ea0, ea1, ea2, tag_r81, &dma_regs);

    uint32_t r89_new  = 0u;
    uint32_t r99_new  = r99_old;
    uint32_t r100_new = r100_old;
    uint64_t extra_steps = 0u;

    const uint32_t v83 = ed_rd32_be(ls, r83);
    if (v83 != r100_old) {
        dma_cached = 0; /* reload from LS after 5348/8140 in case of arbitrary aliasing */
        const uint32_t saved_cur_raw = ed_rd32_raw(ls, r102 + 8u);
        if (__builtin_expect(!spu_nk_eDF40_5348_inline(ctx, r84, r85_new, r102), 0)) return 0;
        const uint64_t s8140 = spu_nk_eDF40_8140_args(
            ctx, r1, r84 + 780u, r84, r85_new, r99_old, r102);
        if (__builtin_expect(!(s8140 >> 63), 0)) {
            /* Roll back ls[r102 + 8] so lifted 0000FE38 does not duplicate 5348 texture packets! */
            memcpy(ls + ((r102 + 8u) & 0x3FFFCu), &saved_cur_raw, 4);
            return 0;
        }
        extra_steps += (uint32_t)s8140;
        r89_new = ((((uint32_t)(s8140 >> 32)) & 0xFFu) != 0u) ? 1u : 0u;
        const uint8_t flg776 = ls[(r84 + 776u) & SPU_LS_MASK];
        if (flg776 == 0u) {
            r100_new = ed_rd32_be(ls, r83);
            r99_new  = r85_new;
        }
    }

    ctx->gpr[85]  = ed_pref_u32(r85_new);
    ctx->gpr[89]  = ed_pref_u32(r89_new);
    ctx->gpr[99]  = ed_pref_u32(r99_new);
    ctx->gpr[100] = ed_pref_u32(r100_new);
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
    ctx->gpr[81] = ed_pref_u32(r81_new);
    ctx->gpr[93] = spu_il(0);
    ctx->gpr[42] = ed_pref_u32(tag_mask);

    /* Reuse DMA registers directly on FE38 cache hit (skips 9 LS reloads & STLF waits). */
    const __m128i bswap   = ed_bswap_mask();
    const __m128i q29_raw = _mm_loadu_si128((const __m128i*)(ls + 0x12160u));
    __m128i q82, q42, q44, q53, q23, m20i, m72i, m61i, m37i;
    if (__builtin_expect(dma_cached, 1)) {
        q82  = dma_regs.q82;
        q42  = dma_regs.q42;
        q44  = dma_regs.q44;
        q53  = dma_regs.q53;
        q23  = dma_regs.q23;
        m20i = dma_regs.m20;
        m72i = dma_regs.m72;
        m61i = dma_regs.m61;
        m37i = dma_regs.m37;
    } else {
        q82  = ed_ld_u32x4(ls, 0x12810u);
        q42  = ed_ld_u32x4(ls, 0x12820u);
        q44  = ed_ld_u32x4(ls, 0x12830u);
        q53  = ed_ld_u32x4(ls, 0x12860u);
        q23  = ed_ld_u32x4(ls, 0x12870u);
        m20i = ed_ld_u32x4(ls, 0x127D0u);
        m72i = ed_ld_u32x4(ls, 0x127E0u);
        m61i = ed_ld_u32x4(ls, 0x127F0u);
        m37i = ed_ld_u32x4(ls, 0x12800u);
    }
    const uint32_t r19 = r84 + 772u;

    int rc10 = ed_10000_body_ex(
        ctx, r1, r84, r19, q29_raw, q82, q42, q44, q53, q23,
        _mm_castsi128_ps(m20i), _mm_castsi128_ps(m72i),
        _mm_castsi128_ps(m61i), _mm_castsi128_ps(m37i), 0);
    if (__builtin_expect(rc10 == 1, 1)) return 1; /* 0x10318 */
    if (rc10 == 2) return 3;                      /* 0x102E0 */

    /* Rare fallback to 0x10000 (e.g. C2F8 fallthrough). */
    ctx->gpr[2]  = spu_il(0xFFD0);
    ctx->gpr[19] = ed_pref_u32(r19);
    ctx->gpr[29] = spu__vo(_mm_shuffle_epi8(q29_raw, bswap));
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

static __attribute__((noinline)) void ed_b398_bc68_postmul(
    const uint8_t* __restrict ls, __m128* ioM0, __m128* ioM1, __m128* ioM2, __m128* ioM3)
{
    const __m128 K0 = spu__xfq(ed_f4_ld(ls, 0x121D0u));
    const __m128 K1 = spu__xfq(ed_f4_ld(ls, 0x121E0u));
    const __m128 K2 = spu__xfq(ed_f4_ld(ls, 0x121F0u));
    __m128i K3i = ed_ld_u32x4(ls, 0x12200u);
    K3i = _mm_insert_epi32(K3i, (int)0x3AC49BA5u, 2);
    const __m128 K3  = spu__xfq(_mm_castsi128_ps(K3i));
    const __m128 qM0 = spu__xfq(*ioM0);
    const __m128 qM1 = spu__xfq(*ioM1);
    const __m128 qM2 = spu__xfq(*ioM2);
    const __m128 qM3 = spu__xfq(*ioM3);
    *ioM0 = _mm_fmadd_ps(K3, _mm_shuffle_ps(qM0, qM0, _MM_SHUFFLE(3,3,3,3)),
            _mm_fmadd_ps(K2, _mm_shuffle_ps(qM0, qM0, _MM_SHUFFLE(2,2,2,2)),
            _mm_fmadd_ps(K1, _mm_shuffle_ps(qM0, qM0, _MM_SHUFFLE(1,1,1,1)),
                         _mm_mul_ps(K0, _mm_shuffle_ps(qM0, qM0, _MM_SHUFFLE(0,0,0,0))))));
    *ioM1 = _mm_fmadd_ps(K3, _mm_shuffle_ps(qM1, qM1, _MM_SHUFFLE(3,3,3,3)),
            _mm_fmadd_ps(K2, _mm_shuffle_ps(qM1, qM1, _MM_SHUFFLE(2,2,2,2)),
            _mm_fmadd_ps(K1, _mm_shuffle_ps(qM1, qM1, _MM_SHUFFLE(1,1,1,1)),
                         _mm_mul_ps(K0, _mm_shuffle_ps(qM1, qM1, _MM_SHUFFLE(0,0,0,0))))));
    *ioM2 = _mm_fmadd_ps(K3, _mm_shuffle_ps(qM2, qM2, _MM_SHUFFLE(3,3,3,3)),
            _mm_fmadd_ps(K2, _mm_shuffle_ps(qM2, qM2, _MM_SHUFFLE(2,2,2,2)),
            _mm_fmadd_ps(K1, _mm_shuffle_ps(qM2, qM2, _MM_SHUFFLE(1,1,1,1)),
                         _mm_mul_ps(K0, _mm_shuffle_ps(qM2, qM2, _MM_SHUFFLE(0,0,0,0))))));
    *ioM3 = _mm_fmadd_ps(K3, _mm_shuffle_ps(qM3, qM3, _MM_SHUFFLE(3,3,3,3)),
            _mm_fmadd_ps(K2, _mm_shuffle_ps(qM3, qM3, _MM_SHUFFLE(2,2,2,2)),
            _mm_fmadd_ps(K1, _mm_shuffle_ps(qM3, qM3, _MM_SHUFFLE(1,1,1,1)),
                         _mm_mul_ps(K0, _mm_shuffle_ps(qM3, qM3, _MM_SHUFFLE(0,0,0,0))))));
}

static __attribute__((noinline)) float ed_b398_nonstd_cofactor(
    __m128i A0i, __m128i A1i, __m128i A2i, __m128 qA0, __m128 qA1, __m128 qA2,
    __m128i p59_raw, __m128i p160_raw, __m128i p170_raw, __m128i p180_raw, __m128i p190_raw,
    __m128* out_r79, __m128* out_r77, __m128* out_r76)
{
    const __m128i bswap = ed_bswap_mask();
    const __m128i zeroi = _mm_setzero_si128();
    const __m128i p59_idx = _mm_shuffle_epi8(
        _mm_xor_si128(_mm_and_si128(p59_raw, _mm_set1_epi8(0x0F)), _mm_set1_epi8(0x03)), bswap);
    const __m128 qsA0 = spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(A0i, p59_idx)));
    const __m128 qsA1 = spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(A1i, p59_idx)));
    const __m128 qsA2 = spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(A2i, p59_idx)));
    const __m128 c2   = _mm_fnmadd_ps(qA1, qsA0, _mm_mul_ps(qA0, qsA1));
    const __m128 c1   = _mm_fnmadd_ps(qA0, qsA2, _mm_mul_ps(qA2, qsA0));
    const __m128 c0   = _mm_fnmadd_ps(qA2, qsA1, _mm_mul_ps(qA1, qsA2));
    const __m128i r57i = _mm_shuffle_epi8(_mm_castps_si128(c2), p59_idx);
    const __m128i r16i = _mm_shuffle_epi8(_mm_castps_si128(c1), p59_idx);
    const __m128i r55i = _mm_shuffle_epi8(_mm_castps_si128(c0), p59_idx);
    const __m128  r40  = _mm_mul_ps(spu__xfq(_mm_castsi128_ps(r57i)), qA2);
    const __m128i p180 = _mm_shuffle_epi8(p180_raw, bswap);
    const __m128i p190 = _mm_shuffle_epi8(p190_raw, bswap);
    const __m128  r49d = spu__xfq(_mm_castsi128_ps(ed_shufb_same_i(_mm_castps_si128(r40), p180)));
    const __m128  r41d = spu__xfq(_mm_castsi128_ps(ed_shufb_same_i(_mm_castps_si128(r40), p190)));
    const __m128i p160 = _mm_shuffle_epi8(p160_raw, bswap);
    const __m128i p170 = _mm_shuffle_epi8(p170_raw, bswap);
    const __m128i r48i = ed_shufb_i(r16i, zeroi, p160);
    const __m128i r6i  = ed_shufb_i(r55i, r57i,  p160);
    const __m128i r5i  = ed_shufb_i(r55i, r57i,  p170);
    const __m128i r50i = ed_shufb_i(r16i, zeroi, p170);
    *out_r79 = _mm_castsi128_ps(ed_shufb_i(r6i, r48i, p160));
    *out_r77 = _mm_castsi128_ps(ed_shufb_i(r6i, r48i, p170));
    *out_r76 = _mm_castsi128_ps(ed_shufb_i(r5i, r50i, p160));
    return _mm_cvtss_f32(_mm_add_ss(_mm_add_ss(r40, r49d), r41d));
}

static __attribute__((noinline)) __m128 ed_b398_nonstd_lens(
    __m128 s0, __m128 s1, __m128 s2, __m128i p180_raw, __m128i p190_raw)
{
    const __m128i bswap = ed_bswap_mask();
    const __m128i p180 = _mm_shuffle_epi8(p180_raw, bswap);
    const __m128i p190 = _mm_shuffle_epi8(p190_raw, bswap);
    const float l0 = _mm_cvtss_f32(_mm_add_ss(
        _mm_add_ss(s0, spu__xfq(_mm_castsi128_ps(ed_shufb_same_i(_mm_castps_si128(s0), p180)))),
        spu__xfq(_mm_castsi128_ps(ed_shufb_same_i(_mm_castps_si128(s0), p190)))));
    const float l1 = _mm_cvtss_f32(_mm_add_ss(
        _mm_add_ss(s1, spu__xfq(_mm_castsi128_ps(ed_shufb_same_i(_mm_castps_si128(s1), p180)))),
        spu__xfq(_mm_castsi128_ps(ed_shufb_same_i(_mm_castps_si128(s1), p190)))));
    const float l2 = _mm_cvtss_f32(_mm_add_ss(
        _mm_add_ss(s2, spu__xfq(_mm_castsi128_ps(ed_shufb_same_i(_mm_castps_si128(s2), p180)))),
        spu__xfq(_mm_castsi128_ps(ed_shufb_same_i(_mm_castps_si128(s2), p190)))));
    return _mm_setr_ps(l0, l1, l2, 1.0f);
}

/* Shared cache-hit exit state for B398 (both the raw-equal and fceq-equal paths). */
static inline __attribute__((always_inline)) int ed_b398_hit_out(
    spu_context* ctx, __m128i A0i, uint32_t r18, uint32_t r88)
{
    ctx->gpr[17] = spu__vo(A0i);
    ed_st_gpr2i(ctx, 18, _mm_cvtsi32_si128((int)r18), _mm_set1_epi32(21616));
    ed_st_gpr2i(ctx, 21, _mm_set1_epi32(0x10203), _mm_setr_epi32(0, 0, 0, -1));
    ctx->gpr[88] = ed_pref_u32(r88);
    ctx->pc = 0xB498u;
    ctx->steps += 1u;
    return 1;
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

    const uint32_t r18    = r9 + 21616u;
    const uint32_t c0_dst = r84 + 21616u;
    const uint32_t r88    = r85 + 1152u;
    const __m128i bswap   = ed_bswap_mask();
    const __m128i xyz_mask_i = _mm_setr_epi32(-1, -1, -1, 0);

    /* Load raw BE 4x4 A (r80) and cached 4x4 C (r9 + 21616) without byte-swapping.
     * AVX2: pair adjacent rows into 32B loads; the hot cache-hit path tests lanes
     * 0..2 with two 256-bit xors and only extracts high rows on miss. */
#if defined(__AVX2__)
    const __m256i A01v = _mm256_loadu_si256((const __m256i*)(const void*)(ls + r80));
    const __m256i A23v = _mm256_loadu_si256((const __m256i*)(const void*)(ls + r80 + 32u));
    const __m256i C01v = _mm256_loadu_si256((const __m256i*)(const void*)(ls + r18));
    const __m256i C23v = _mm256_loadu_si256((const __m256i*)(const void*)(ls + r18 + 32u));
    const __m128i A0r = _mm256_castsi256_si128(A01v);
#else
    const __m128i A0r = _mm_loadu_si128((const __m128i*)(ls + r80 +  0u));
    const __m128i A1r = _mm_loadu_si128((const __m128i*)(ls + r80 + 16u));
    const __m128i A2r = _mm_loadu_si128((const __m128i*)(ls + r80 + 32u));
    const __m128i A3r = _mm_loadu_si128((const __m128i*)(ls + r80 + 48u));
    const __m128i C0r = _mm_loadu_si128((const __m128i*)(ls + r18 +  0u));
    const __m128i C1r = _mm_loadu_si128((const __m128i*)(ls + r18 + 16u));
    const __m128i C2r = _mm_loadu_si128((const __m128i*)(ls + r18 + 32u));
    const __m128i C3r = _mm_loadu_si128((const __m128i*)(ls + r18 + 48u));
#endif

#if !defined(SPU_XFLOAT_RUNTIME)
    /* Fast bitwise equality on lanes 0..2 skips 7/8 pshufbs + all 8 spu__xfqs on cache hit.
     * Safe under compile-time xfloat clamping because spu__xfq eliminates all NaNs. */
#if defined(__AVX2__)
    const __m256i xyz256 = _mm256_broadcastsi128_si256(xyz_mask_i);
    const __m256i dr256 = _mm256_or_si256(_mm256_xor_si256(A01v, C01v),
                                          _mm256_xor_si256(A23v, C23v));
    if (__builtin_expect(_mm256_testz_si256(dr256, xyz256), 1)) {
        return ed_b398_hit_out(ctx, _mm_shuffle_epi8(A0r, bswap), r18, r88);
    }
#else
    const __m128i dr = _mm_or_si128(
        _mm_or_si128(_mm_xor_si128(A0r, C0r), _mm_xor_si128(A1r, C1r)),
        _mm_or_si128(_mm_xor_si128(A2r, C2r), _mm_xor_si128(A3r, C3r)));
    if (__builtin_expect(_mm_testz_si128(dr, xyz_mask_i), 1)) {
        return ed_b398_hit_out(ctx, _mm_shuffle_epi8(A0r, bswap), r18, r88);
    }
#endif
#endif

#if defined(__AVX2__)
    const __m128i A1r = _mm256_extracti128_si256(A01v, 1);
    const __m128i A2r = _mm256_castsi256_si128(A23v);
    const __m128i A3r = _mm256_extracti128_si256(A23v, 1);
    const __m128i C0r = _mm256_castsi256_si128(C01v);
    const __m128i C1r = _mm256_extracti128_si256(C01v, 1);
    const __m128i C2r = _mm256_castsi256_si128(C23v);
    const __m128i C3r = _mm256_extracti128_si256(C23v, 1);
#endif

    const __m128i A0i = _mm_shuffle_epi8(A0r, bswap);
    const __m128i A1i = _mm_shuffle_epi8(A1r, bswap);
    const __m128i A2i = _mm_shuffle_epi8(A2r, bswap);
    const __m128i A3i = _mm_shuffle_epi8(A3r, bswap);

    /* Hoist spu__xfq once per row (32 pmins -> 8 pmins); qA0..qA2 are reused in 0xB834. */
    const __m128 qA0 = spu__xfq(_mm_castsi128_ps(A0i));
    const __m128 qA1 = spu__xfq(_mm_castsi128_ps(A1i));
    const __m128 qA2 = spu__xfq(_mm_castsi128_ps(A2i));
    const __m128 qA3 = spu__xfq(_mm_castsi128_ps(A3i));

    /* Exact SPU fceq check on lanes 0..2 (short-circuits on first unequal row; no pshufd needed). */
    if (_mm_testc_si128(_mm_castps_si128(_mm_cmpeq_ps(qA0, spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(C0r, bswap))))), xyz_mask_i) &&
        _mm_testc_si128(_mm_castps_si128(_mm_cmpeq_ps(qA1, spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(C1r, bswap))))), xyz_mask_i) &&
        _mm_testc_si128(_mm_castps_si128(_mm_cmpeq_ps(qA2, spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(C2r, bswap))))), xyz_mask_i) &&
        _mm_testc_si128(_mm_castps_si128(_mm_cmpeq_ps(qA3, spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(C3r, bswap))))), xyz_mask_i)) {
        return ed_b398_hit_out(ctx, A0i, r18, r88);
    }

    const uint32_t buf_end = ed_rd32_be(ls, r81 + 4u);
    const uint32_t cur0    = ed_rd32_be(ls, r81 + 8u);
    if (__builtin_expect((cur0 & 3u) != 0u, 0)) return 0;

    /* Pre-check aliasing before any LS writes so return 0 is 100% atomic.
     * Collapse contiguous 64B cache block when r84 == r9 (common case). */
    const int same_rc = (r84 == r9);
    if (__builtin_expect(same_rc, 1)) {
        if (__builtin_expect(
                ed_ovl(r18, 64u, r80, 64u) || ed_ovl(r18, 64u, r85 + 112u, 144u) ||
                ed_ovl(r18, 64u, r88, 192u) || ed_ovl(r18, 64u, r81, 16u) ||
                ed_ovl(r18, 64u, r83, 16u) || ed_ovl(r18, 64u, r1, 0xB0u) ||
                ed_ovl(r18, 64u, 0x12160u, 0xB0u) || ed_ovl(r18, 64u, 0x12490u, 16u) ||
                ed_ovl(r1, 0xB0u, r80, 64u) || ed_ovl(r1, 0xB0u, r85 + 112u, 144u) ||
                ed_ovl(r1, 0xB0u, r88, 192u) || ed_ovl(r1, 0xB0u, r81, 16u) ||
                ed_ovl(r1, 0xB0u, r83, 16u) || ed_ovl(r1, 0xB0u, 0x12160u, 0xB0u) ||
                ed_ovl(r1, 0xB0u, 0x12490u, 16u), 0))
            return 0;
    } else {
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
    }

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

    /* 0xB530: update cached 4x4 matrix directly in raw BE form (eliminates 4 pshufbs). */
#if defined(__AVX2__)
    if (__builtin_expect(same_rc, 1)) {
        /* Contiguous cache block: reuse the paired 32B loads for two 32B stores. */
        _mm256_storeu_si256((__m256i*)(void*)(ls + c0_dst), A01v);
        _mm256_storeu_si256((__m256i*)(void*)(ls + c0_dst + 32u), A23v);
    } else
#endif
    {
        _mm_storeu_si128((__m128i*)(ls + c0_dst),    A0r);
        _mm_storeu_si128((__m128i*)(ls + r18 + 16u), A1r);
        _mm_storeu_si128((__m128i*)(ls + r18 + 32u), A2r);
        _mm_storeu_si128((__m128i*)(ls + r18 + 48u), A3r);
    }

    const __m128 v_one  = _mm_set1_ps(1.0f);
    const __m128 v_zero = _mm_setzero_ps();
    const __m128 xyz_mask = _mm_castsi128_ps(xyz_mask_i);

    const __m128 B0 = spu__xfq(ed_f4_ld(ls, r85 + 112u));
    const __m128 B1 = spu__xfq(ed_f4_ld(ls, r85 + 128u));
    const __m128 B2 = spu__xfq(ed_f4_ld(ls, r85 + 144u));
    const __m128 B3 = spu__xfq(ed_f4_ld(ls, r85 + 160u));

    /* Preserve exact fmadd(B3, 0.0f, ...) on M0..M2 and fmadd(B3, 1.0f, ...) on M3 for -0.0f parity. */
    __m128 M0 = _mm_fmadd_ps(B3, v_zero,
                _mm_fmadd_ps(B2, _mm_shuffle_ps(qA0, qA0, _MM_SHUFFLE(2,2,2,2)),
                _mm_fmadd_ps(B1, _mm_shuffle_ps(qA0, qA0, _MM_SHUFFLE(1,1,1,1)),
                             _mm_mul_ps(B0, _mm_shuffle_ps(qA0, qA0, _MM_SHUFFLE(0,0,0,0))))));
    __m128 M1 = _mm_fmadd_ps(B3, v_zero,
                _mm_fmadd_ps(B2, _mm_shuffle_ps(qA1, qA1, _MM_SHUFFLE(2,2,2,2)),
                _mm_fmadd_ps(B1, _mm_shuffle_ps(qA1, qA1, _MM_SHUFFLE(1,1,1,1)),
                             _mm_mul_ps(B0, _mm_shuffle_ps(qA1, qA1, _MM_SHUFFLE(0,0,0,0))))));
    __m128 M2 = _mm_fmadd_ps(B3, v_zero,
                _mm_fmadd_ps(B2, _mm_shuffle_ps(qA2, qA2, _MM_SHUFFLE(2,2,2,2)),
                _mm_fmadd_ps(B1, _mm_shuffle_ps(qA2, qA2, _MM_SHUFFLE(1,1,1,1)),
                             _mm_mul_ps(B0, _mm_shuffle_ps(qA2, qA2, _MM_SHUFFLE(0,0,0,0))))));
    __m128 M3 = _mm_fmadd_ps(B3, v_one,
                _mm_fmadd_ps(B2, _mm_shuffle_ps(qA3, qA3, _MM_SHUFFLE(2,2,2,2)),
                _mm_fmadd_ps(B1, _mm_shuffle_ps(qA3, qA3, _MM_SHUFFLE(1,1,1,1)),
                             _mm_mul_ps(B0, _mm_shuffle_ps(qA3, qA3, _MM_SHUFFLE(0,0,0,0))))));

    /* Optional 0xBC68 post-multiply when (ls[r88 + 0x17] & ls[r83 + 0] & 0x20) != 0. */
    const uint8_t bc68_flg = (uint8_t)(ls[r88 + 0x17u] & ls[r83 + 0u] & 0x20u);
    if (__builtin_expect(bc68_flg != 0u, 0)) {
        ed_b398_bc68_postmul(ls, &M0, &M1, &M2, &M3);
    }

    /* Byte-swap M0..M3 once and reuse for both stack spill and 72B packet emit.
     * AVX2 pairs rows into 32B shuffled stores (2 swaps + 2 stores per spill/emit). */
#if defined(__AVX2__)
    const __m256i M01_be = _mm256_shuffle_epi8(
        _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castps_si128(M0)),
                                _mm_castps_si128(M1), 1), ed_bswap_mask256());
    const __m256i M23_be = _mm256_shuffle_epi8(
        _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castps_si128(M2)),
                                _mm_castps_si128(M3), 1), ed_bswap_mask256());
    _mm256_storeu_si256((__m256i*)(void*)(ls + r1 + 0x30u), M01_be);
    _mm256_storeu_si256((__m256i*)(void*)(ls + r1 + 0x50u), M23_be);
#else
    const __m128i M0_be = _mm_shuffle_epi8(_mm_castps_si128(M0), bswap);
    const __m128i M1_be = _mm_shuffle_epi8(_mm_castps_si128(M1), bswap);
    const __m128i M2_be = _mm_shuffle_epi8(_mm_castps_si128(M2), bswap);
    const __m128i M3_be = _mm_shuffle_epi8(_mm_castps_si128(M3), bswap);
    _mm_store_si128((__m128i*)(ls + r1 + 0x30u), M0_be);
    _mm_store_si128((__m128i*)(ls + r1 + 0x40u), M1_be);
    _mm_store_si128((__m128i*)(ls + r1 + 0x50u), M2_be);
    _mm_store_si128((__m128i*)(ls + r1 + 0x60u), M3_be);
#endif

    /* 0xB668: check 72-byte packet space. */
    const uint32_t cmd_id = ed_rd32_be(ls, r88 + 0x1Cu);
    const uint32_t cur1   = cur0 + 72u;
    ctx->gpr[88] = ed_pref_u32(r88);
    if (__builtin_expect(cur1 < cur0 || cur1 > buf_end || cur1 > SPU_LS_SIZE, 0)) {
        ctx->gpr[18] = spu_clgt(ed_pref_u32(cur1), ed_pref_u32(buf_end));
        ctx->gpr[23] = ed_pref_u32(cur1);
        ctx->gpr[87] = ed_pref_u32(cmd_id);
        ctx->pc = 0xBD88u;
        ctx->steps += 2u;
        return 2;
    }

    /* 0xB688: direct big-endian 72-byte command emit (replaces 18 cwd/shufb RMWs). */
    ed_wr_pkt_hdr(ls, cur0, 0xFC1E4400u, cmd_id);
#if defined(__AVX2__)
    _mm256_storeu_si256((__m256i*)(void*)(ls + cur0 +  8u), M01_be);
    _mm256_storeu_si256((__m256i*)(void*)(ls + cur0 + 40u), M23_be);
#else
    _mm_storeu_si128((__m128i*)(ls + cur0 +  8u), M0_be);
    _mm_storeu_si128((__m128i*)(ls + cur0 + 24u), M1_be);
    _mm_storeu_si128((__m128i*)(ls + cur0 + 40u), M2_be);
    _mm_storeu_si128((__m128i*)(ls + cur0 + 56u), M3_be);
#endif
    ed_wr32_be(ls, r81 + 8u, cur1);

    /* 0xB834: check *(int32_t*)(r88 + 0x30) >= 0. */
    const uint32_t r87_u = ed_rd32_be(ls, r88 + 0x30u);
    if ((int32_t)r87_u < 0) {
        ctx->gpr[87] = ed_pref_u32(r87_u);
        ctx->pc = 0xB498u;
        ctx->steps += 4u;
        return 1;
    }

    /* 0xB834: cofactor / inverse-transpose 3x3 + transform + vectorized 3x frsqest/fi/NR.
     * Validate the standard LS shuffle masks here (cold fallback reloads them only
     * when taken) so none of the raw table vectors stay live across the hot path. */
    const __m128i std_yzx = _mm_setr_epi8(4,5,6,7, 8,9,10,11, 0,1,2,3, 12,13,14,15);
    const __m128i p59_chk = _mm_and_si128(_mm_loadu_si128((const __m128i*)(ls + 0x12490u)),
                                          _mm_set1_epi8(31));
    const __m128i d_yzx = _mm_and_si128(_mm_xor_si128(p59_chk, std_yzx), xyz_mask_i);
    int std_m_ok;
#if defined(__AVX2__)
    const __m256i p1216 = _mm256_loadu_si256((const __m256i*)(ls + 0x12160u));
    const __m256i std_m = _mm256_setr_epi8(
        0,1,2,3, 16,17,18,19, 4,5,6,7, 20,21,22,23,
        8,9,10,11, 24,25,26,27, 12,13,14,15, 28,29,30,31);
    const __m256i dm256 = _mm256_xor_si256(p1216, std_m);
    std_m_ok = _mm256_testz_si256(dm256, dm256);
#else
    const __m128i p160_chk = _mm_loadu_si128((const __m128i*)(ls + 0x12160u));
    const __m128i p170_chk = _mm_loadu_si128((const __m128i*)(ls + 0x12170u));
    const __m128i m_diff = _mm_or_si128(
        d_yzx,
        _mm_or_si128(_mm_xor_si128(p160_chk, ed_std_mh_mask()),
                     _mm_xor_si128(p170_chk, ed_std_ml_mask())));
    std_m_ok = _mm_testz_si128(m_diff, m_diff);
#endif
    const uint32_t w180_0 = ed_ld32_raw_p(ls + 0x12180u);
    const uint32_t w190_0 = ed_ld32_raw_p(ls + 0x12190u);
    const int is_std_w12 =
        (((w180_0 & 0xEFEFEFEFu) ^ 0x07060504u) |
         ((w190_0 & 0xEFEFEFEFu) ^ 0x0B0A0908u)) == 0u;
#if defined(__AVX2__)
    std_m_ok &= _mm_testz_si128(d_yzx, d_yzx);
#endif

    /* Single branch for all 5 standard LS shuffle masks (yzx, mergeh, mergel, w1, w2);
     * non-standard fallback is outlined out-of-line to cut hot-path L1i & spills. */
    __m128 r79, r77, r76;
    float det_s;
    /* xfq clamps symmetrically on the sign bit: xfq(-A3) == -xfq(A3). */
    const __m128  qA3n  = _mm_xor_ps(qA3, _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u)));
    const __m128i zeroi = _mm_setzero_si128();
    const int is_std_b834 = std_m_ok && is_std_w12;

    if (__builtin_expect(is_std_b834, 1)) {
        const __m128 qsA0 = _mm_shuffle_ps(qA0, qA0, _MM_SHUFFLE(3, 0, 2, 1));
        const __m128 qsA1 = _mm_shuffle_ps(qA1, qA1, _MM_SHUFFLE(3, 0, 2, 1));
        const __m128 qsA2 = _mm_shuffle_ps(qA2, qA2, _MM_SHUFFLE(3, 0, 2, 1));
        const __m128 c2   = _mm_fnmadd_ps(qA1, qsA0, _mm_mul_ps(qA0, qsA1));
        const __m128 c1   = _mm_fnmadd_ps(qA0, qsA2, _mm_mul_ps(qA2, qsA0));
        const __m128 c0   = _mm_fnmadd_ps(qA2, qsA1, _mm_mul_ps(qA1, qsA2));
        const __m128 r57  = _mm_shuffle_ps(c2, c2, _MM_SHUFFLE(3, 0, 2, 1));
        const __m128 r16  = _mm_shuffle_ps(c1, c1, _MM_SHUFFLE(3, 0, 2, 1));
        const __m128 r55  = _mm_shuffle_ps(c0, c0, _MM_SHUFFLE(3, 0, 2, 1));
        const __m128 qr40 = spu__xfq(_mm_mul_ps(spu__xfq(r57), qA2));
        det_s = _mm_cvtss_f32(_mm_add_ss(
            _mm_add_ss(qr40, _mm_shuffle_ps(qr40, qr40, _MM_SHUFFLE(1,1,1,1))),
            _mm_shuffle_ps(qr40, qr40, _MM_SHUFFLE(2,2,2,2))));
        const __m128i t0 = _mm_unpacklo_epi32(_mm_castps_si128(r55), _mm_castps_si128(r57));
        const __m128i t1 = _mm_unpacklo_epi32(_mm_castps_si128(r16), zeroi);
        const __m128i t2 = _mm_unpackhi_epi32(_mm_castps_si128(r55), _mm_castps_si128(r57));
        const __m128i t3 = _mm_unpackhi_epi32(_mm_castps_si128(r16), zeroi);
        r79 = _mm_castsi128_ps(_mm_unpacklo_epi32(t0, t1));
        r77 = _mm_castsi128_ps(_mm_unpackhi_epi32(t0, t1));
        r76 = _mm_castsi128_ps(_mm_unpacklo_epi32(t2, t3));
    } else {
        const __m128i p59_raw  = _mm_and_si128(_mm_loadu_si128((const __m128i*)(ls + 0x12490u)),
                                               _mm_set1_epi8(31));
        const __m128i p160_raw = _mm_loadu_si128((const __m128i*)(ls + 0x12160u));
        const __m128i p170_raw = _mm_loadu_si128((const __m128i*)(ls + 0x12170u));
        const __m128i p180_raw = _mm_loadu_si128((const __m128i*)(ls + 0x12180u));
        const __m128i p190_raw = _mm_loadu_si128((const __m128i*)(ls + 0x12190u));
        det_s = ed_b398_nonstd_cofactor(A0i, A1i, A2i, qA0, qA1, qA2,
                                        p59_raw, p160_raw, p170_raw, p180_raw, p190_raw,
                                        &r79, &r77, &r76);
    }

    const __m128 qr79 = spu__xfq(r79);
    const __m128 qr77 = spu__xfq(r77);
    const __m128 qr76 = spu__xfq(r76);
    const __m128 r17t = _mm_fmadd_ps(qr76, _mm_shuffle_ps(qA3n, qA3n, _MM_SHUFFLE(2,2,2,2)),
                        _mm_fmadd_ps(qr77, _mm_shuffle_ps(qA3n, qA3n, _MM_SHUFFLE(1,1,1,1)),
                                     _mm_mul_ps(qr79, _mm_shuffle_ps(qA3n, qA3n, _MM_SHUFFLE(0,0,0,0)))));
    const float rdet0  = ed_frest_fi_s(det_s);
    const float qdet_s = _mm_cvtss_f32(spu__xfq(_mm_set_ss(det_s)));
    const float r74_s  = __builtin_fmaf(-rdet0, qdet_s, 1.0f);
    const float qrd0_s = _mm_cvtss_f32(spu__xfq(_mm_set_ss(rdet0)));
    const float r72_s  = __builtin_fmaf(r74_s, qrd0_s, qrd0_s);
    const __m128 qr72  = spu__xfq(_mm_and_ps(_mm_set1_ps(r72_s), xyz_mask));
    const __m128 mt0 = _mm_mul_ps(qr79, qr72);
    const __m128 mt1 = _mm_mul_ps(qr77, qr72);
    const __m128 mt2 = _mm_mul_ps(qr76, qr72);
    /* Load qP0..qP3 / v200 only now: LS writes above cannot alias them
     * (overlap validation rejected those cases), and early loads kept four
     * extra XMM registers live across the cofactor math and spilled. */
    const __m128 r51 = _mm_fmadd_ps(r17t, qr72, spu__xfq(ed_f4_ld(ls, 0x12200u)));
    const __m128 qP0 = spu__xfq(ed_f4_ld(ls, r85 + 0xC0u));
    const __m128 qP1 = spu__xfq(ed_f4_ld(ls, r85 + 0xD0u));
    const __m128 qP2 = spu__xfq(ed_f4_ld(ls, r85 + 0xE0u));
    const __m128 qP3 = spu__xfq(ed_f4_ld(ls, r85 + 0xF0u));
    const __m128 u0 = _mm_fmadd_ps(mt2, _mm_shuffle_ps(qP0, qP0, _MM_SHUFFLE(2,2,2,2)),
                      _mm_fmadd_ps(mt1, _mm_shuffle_ps(qP0, qP0, _MM_SHUFFLE(1,1,1,1)),
                                   _mm_mul_ps(mt0, _mm_shuffle_ps(qP0, qP0, _MM_SHUFFLE(0,0,0,0)))));
    const __m128 u1 = _mm_fmadd_ps(mt2, _mm_shuffle_ps(qP1, qP1, _MM_SHUFFLE(2,2,2,2)),
                      _mm_fmadd_ps(mt1, _mm_shuffle_ps(qP1, qP1, _MM_SHUFFLE(1,1,1,1)),
                                   _mm_mul_ps(mt0, _mm_shuffle_ps(qP1, qP1, _MM_SHUFFLE(0,0,0,0)))));
    const __m128 u2 = _mm_fmadd_ps(mt2, _mm_shuffle_ps(qP2, qP2, _MM_SHUFFLE(2,2,2,2)),
                      _mm_fmadd_ps(mt1, _mm_shuffle_ps(qP2, qP2, _MM_SHUFFLE(1,1,1,1)),
                                   _mm_mul_ps(mt0, _mm_shuffle_ps(qP2, qP2, _MM_SHUFFLE(0,0,0,0)))));
    const __m128 u3 = _mm_fmadd_ps(mt2, _mm_shuffle_ps(qP3, qP3, _MM_SHUFFLE(2,2,2,2)),
                      _mm_fmadd_ps(mt1, _mm_shuffle_ps(qP3, qP3, _MM_SHUFFLE(1,1,1,1)),
                                   _mm_mul_ps(mt0, _mm_shuffle_ps(qP3, qP3, _MM_SHUFFLE(0,0,0,0)))));
    ed_f4_st(ls, r1 + 0xA0u, _mm_add_ps(u3, r51));

    const __m128 s0 = _mm_mul_ps(u0, u0);
    const __m128 s1 = _mm_mul_ps(u1, u1);
    const __m128 s2 = _mm_mul_ps(u2, u2);
    __m128 L;
    if (__builtin_expect(is_std_b834, 1)) {
        const __m128 qs0 = spu__xfq(s0);
        const __m128 qs1 = spu__xfq(s1);
        const __m128 qs2 = spu__xfq(s2);
        const __m128 tt0 = _mm_unpacklo_ps(qs0, qs1);
        const __m128 tt1 = _mm_unpackhi_ps(qs0, qs1);
        const __m128 sx  = _mm_shuffle_ps(tt0, qs2, _MM_SHUFFLE(3, 0, 1, 0));
        const __m128 sy  = _mm_shuffle_ps(tt0, qs2, _MM_SHUFFLE(3, 1, 3, 2));
        const __m128 sz  = _mm_shuffle_ps(tt1, qs2, _MM_SHUFFLE(3, 2, 1, 0));
        L = _mm_blend_ps(_mm_add_ps(_mm_add_ps(sx, sy), sz), v_one, 0x8);
    } else {
        L = ed_b398_nonstd_lens(s0, s1, s2,
            _mm_loadu_si128((const __m128i*)(ls + 0x12180u)),
            _mm_loadu_si128((const __m128i*)(ls + 0x12190u)));
    }

    const __m128 v_eps = _mm_castsi128_ps(_mm_set1_epi32(0x0DA2425F));
    const __m128 G   = _mm_cmpgt_ps(spu__xfq(L), v_eps);
    const __m128 QY  = spu__xfq(ed_frsqest_fi_v3(L));
    const __m128 RS  = _mm_fmadd_ps(_mm_fnmadd_ps(L, _mm_mul_ps(QY, QY), v_one),
                                    _mm_mul_ps(QY, _mm_set1_ps(0.5f)), QY);

    const __m128 g0  = _mm_shuffle_ps(G,  G,  _MM_SHUFFLE(0,0,0,0));
    const __m128 g1  = _mm_shuffle_ps(G,  G,  _MM_SHUFFLE(1,1,1,1));
    const __m128 g2  = _mm_shuffle_ps(G,  G,  _MM_SHUFFLE(2,2,2,2));
    const __m128 rs0 = _mm_shuffle_ps(RS, RS, _MM_SHUFFLE(0,0,0,0));
    const __m128 rs1 = _mm_shuffle_ps(RS, RS, _MM_SHUFFLE(1,1,1,1));
    const __m128 rs2 = _mm_shuffle_ps(RS, RS, _MM_SHUFFLE(2,2,2,2));

    const uint32_t sc_u = ed_rd32_be(ls, r88 + 0xB8u);
    const __m128 v_sc = spu__xfq(_mm_castsi128_ps(_mm_set1_epi32((int)sc_u)));

    const __m128 o0 = _mm_mul_ps(v_sc, spu__xfq(_mm_and_ps(g0, _mm_mul_ps(u0, rs0))));
    const __m128 o1 = _mm_mul_ps(v_sc, spu__xfq(_mm_and_ps(g1, _mm_mul_ps(u1, rs1))));
    /* Exact match to 0xB834: r52 (stored at r1+0x90) is NOT multiplied by scale (r65). */
    const __m128 o2 = _mm_and_ps(g2, _mm_mul_ps(u2, rs2));

    /* Byte-swap lanes 0..2 and zero lane 3 once per vector; reuse for stack spill and 56B emit. */
    const __m128i bswap_xyz = ed_bswap_xyz_mask();
    const __m128i o2_be = _mm_shuffle_epi8(_mm_castps_si128(o2), bswap_xyz);
#if defined(__AVX2__)
    const __m256i o01_be = _mm256_shuffle_epi8(
        _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castps_si128(o0)),
                                _mm_castps_si128(o1), 1), ed_bswap_xyz_mask256());
    _mm256_storeu_si256((__m256i*)(void*)(ls + r1 + 0x70u), o01_be);
    _mm_store_si128((__m128i*)(ls + r1 + 0x90u), o2_be);
#else
    const __m128i o0_be = _mm_shuffle_epi8(_mm_castps_si128(o0), bswap_xyz);
    const __m128i o1_be = _mm_shuffle_epi8(_mm_castps_si128(o1), bswap_xyz);
    _mm_store_si128((__m128i*)(ls + r1 + 0x70u), o0_be);
    _mm_store_si128((__m128i*)(ls + r1 + 0x80u), o1_be);
    _mm_store_si128((__m128i*)(ls + r1 + 0x90u), o2_be);
#endif

    /* 0xB834 -> 0xBD60 / 0xBB08: check 56-byte packet space. */
    const uint32_t cur2 = cur1 + 56u;
    if (__builtin_expect(cur2 < cur1 || cur2 > buf_end || cur2 > SPU_LS_SIZE, 0)) {
        ctx->gpr[87] = ed_pref_u32(r87_u);
        ctx->pc = 0xBD60u;
        ctx->steps += 4u;
        return 3;
    }

    /* 0xBB08: direct big-endian 56-byte command emit (replaces 14 cwd/shufb RMWs). */
    ed_wr_pkt_hdr(ls, cur1, 0xFC1E3400u, r87_u);
#if defined(__AVX2__)
    _mm256_storeu_si256((__m256i*)(void*)(ls + cur1 +  8u), o01_be);
    _mm_storeu_si128((__m128i*)(ls + cur1 + 40u), o2_be);
#else
    _mm_storeu_si128((__m128i*)(ls + cur1 +  8u), o0_be);
    _mm_storeu_si128((__m128i*)(ls + cur1 + 24u), o1_be);
    _mm_storeu_si128((__m128i*)(ls + cur1 + 40u), o2_be);
#endif
    ed_wr32_be(ls, r81 + 8u, cur2);

    ctx->gpr[87] = ed_pref_u32(cur2);
    ctx->pc = 0xB498u;
    ctx->steps += 5u;
    return 1;
}

/* ============================================================================
 * Kernel 8: eDF40::00009940 -> 0000A5C0 / 00009D18 / 0000B1B8 / 00009B70
 *   4x4 affine matrix inverse (3x3 cofactor/determinant + SPU frest/fi/NR)
 *   + cached-matrix equality check + cache update.
 *   Returns: 0=fallback, 1=jump to 0xA5C0, 2=jump to 0x9D18,
 *            3=jump to 0xB1B8, 4=jump to 0x9B70.
 * ============================================================================ */
static inline int spu_nk_eDF40_9940(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const __m128i r88_v = spu__vi(ctx->gpr[88]);
    const uint32_t r88   = (uint32_t)_mm_cvtsi128_si32(r88_v);
    const uint32_t r9_in = ctx->gpr[9]._u32[0];
    const uint32_t r84   = ctx->gpr[84]._u32[0];

    /* Verify the LS shuffle/constant tables match the standard values before any
     * side effect; non-standard tables fall back to the lifted body (return 0). */
#if defined(__AVX2__)
    __m128i p12180;
    if (__builtin_expect(!ed_std_tables_9940_avx2(ls, &p12180), 0)) return 0;
#else
    const __m128i p12490 = _mm_loadu_si128((const __m128i*)(ls + 0x12490u));
    const __m128i p12160 = _mm_loadu_si128((const __m128i*)(ls + 0x12160u));
    const __m128i p12170 = _mm_loadu_si128((const __m128i*)(ls + 0x12170u));
    const __m128i p12180 = _mm_loadu_si128((const __m128i*)(ls + 0x12180u));
    const __m128i p12190 = _mm_loadu_si128((const __m128i*)(ls + 0x12190u));
    const __m128i p12200 = _mm_loadu_si128((const __m128i*)(ls + 0x12200u));

    const __m128i std_yzx   = _mm_setr_epi8(4,5,6,7, 8,9,10,11, 0,1,2,3, 12,13,14,15);
    const __m128i std_rot1  = _mm_setr_epi8(4,5,6,7, 8,9,10,11, 12,13,14,15, 0,1,2,3);
    const __m128i std_rot2  = _mm_setr_epi8(8,9,10,11, 12,13,14,15, 0,1,2,3, 4,5,6,7);
    const __m128i std_12200 = _mm_setr_epi8(0,0,0,0, 0,0,0,0, 0,0,0,0, 0x3F,(char)0x80,0,0);
    const __m128i mask_ef   = _mm_set1_epi8((char)0xEF);
    const __m128i mask_0f   = _mm_set1_epi8(0x0F);
    const __m128i d_yzx   = _mm_xor_si128(_mm_and_si128(p12490, mask_0f), std_yzx);
    const __m128i d_rot1  = _mm_and_si128(_mm_xor_si128(p12180, std_rot1), mask_ef);
    const __m128i d_rot2  = _mm_and_si128(_mm_xor_si128(p12190, std_rot2), mask_ef);
    const __m128i d_mh    = _mm_xor_si128(p12160, ed_std_mh_mask());
    const __m128i d_ml    = _mm_xor_si128(p12170, ed_std_ml_mask());
    const __m128i d_12200 = _mm_xor_si128(p12200, std_12200);
    const __m128i any_diff = _mm_or_si128(
        _mm_or_si128(_mm_or_si128(d_yzx, d_rot1), _mm_or_si128(d_rot2, d_mh)),
        _mm_or_si128(d_ml, d_12200));
    if (__builtin_expect(!_mm_testz_si128(any_diff, any_diff), 0)) return 0;
#endif

    const __m128i bswap      = ed_bswap_mask();
    const __m128i xyz_mask_i = _mm_setr_epi32(-1, -1, -1, 0);
    const __m128 sign_mask   = _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u));
    /* Retire r2 immediately so p12180 is not live across the matrix math. */
    ctx->gpr[2] = spu__vo(_mm_shuffle_epi8(p12180, bswap));

    /* Load the 4x4 matrix A (r84) and cached matrix C (r9 + 21616), 16B-aligned.
     * AVX2 pairs rows into 32B loads and tests the raw cache equality with one
     * 256-bit masked test; C0..C2 are only reloaded on the rare cache miss. */
    const uint32_t abase = r84 & 0x3FFF0u;
    const uint32_t cbase = (r9_in + 21616u) & 0x3FFF0u;
#if defined(__AVX2__) && !defined(SPU_XFLOAT_RUNTIME)
    __m256i A01r, A23r, C01r, C23r;
    ed_ld_rows4_pairs(ls, abase, &A01r, &A23r);
    ed_ld_rows4_pairs(ls, cbase, &C01r, &C23r);
    const __m256i xyz256 = _mm256_broadcastsi128_si256(xyz_mask_i);
    const __m256i cdiff256 = _mm256_or_si256(
        _mm256_xor_si256(A01r, C01r), _mm256_xor_si256(A23r, C23r));
    const int raw_eq = _mm256_testz_si256(cdiff256, xyz256);
    const __m128i A0r = _mm256_castsi256_si128(A01r);
    const __m128i A1r = _mm256_extracti128_si256(A01r, 1);
    const __m128i A2r = _mm256_castsi256_si128(A23r);
    const __m128i A3r = _mm256_extracti128_si256(A23r, 1);
    const __m128i C3r = _mm256_extracti128_si256(C23r, 1);
#else
    __m128i A0r, A1r, A2r, A3r, C0r, C1r, C2r, C3r;
    ed_ld_rows4(ls, abase, &A0r, &A1r, &A2r, &A3r);
    ed_ld_rows4(ls, cbase, &C0r, &C1r, &C2r, &C3r);
#if !defined(SPU_XFLOAT_RUNTIME)
    const __m128i cdiff = _mm_or_si128(
        _mm_or_si128(_mm_xor_si128(A0r, C0r), _mm_xor_si128(A1r, C1r)),
        _mm_or_si128(_mm_xor_si128(A2r, C2r), _mm_xor_si128(A3r, C3r)));
    const int raw_eq = _mm_testz_si128(cdiff, xyz_mask_i);
#else
    const int raw_eq = 0;
#endif
#endif

    /* Convert and retire each A row / live-out immediately: keeps the 4x4 math
     * out of the spill-inducing live ranges of A0..A3, C3 and p12180. */
    const __m128 A0 = _mm_castsi128_ps(_mm_shuffle_epi8(A0r, bswap));
    const __m128 qA0 = spu__xfq(A0);
    ctx->gpr[3] = spu__vo(_mm_castps_si128(_mm_shuffle_ps(A0, A0, _MM_SHUFFLE(2, 2, 1, 0))));
    const __m128 A1 = _mm_castsi128_ps(_mm_shuffle_epi8(A1r, bswap));
    const __m128 qA1 = spu__xfq(A1);
    ctx->gpr[6] = spu__vo(_mm_castps_si128(A1));
    const __m128 A2 = _mm_castsi128_ps(_mm_shuffle_epi8(A2r, bswap));
    const __m128 qA2 = spu__xfq(A2);
    const __m128 A3 = _mm_castsi128_ps(_mm_shuffle_epi8(A3r, bswap));
    const __m128 qA3 = spu__xfq(A3);
    ctx->gpr[7]  = spu__vo(_mm_castps_si128(A3));
    const __m128 r68 = _mm_xor_ps(A3, sign_mask);
    ctx->gpr[85] = spu__vo(_mm_castps_si128(_mm_shuffle_ps(
        r68, r68, _MM_SHUFFLE(0, 0, 0, 0))));
    const __m128 C3 = _mm_castsi128_ps(_mm_shuffle_epi8(C3r, bswap));
    ctx->gpr[82] = spu__vo(_mm_castps_si128(
        _mm_shuffle_ps(C3, C3, _MM_SHUFFLE(1, 0, 3, 2))));

    int eq0, eq1, eq2, eq3;
    if (__builtin_expect(raw_eq, 1)) {
        eq0 = eq1 = eq2 = eq3 = 7;
    } else {
#if defined(__AVX2__) && !defined(SPU_XFLOAT_RUNTIME)
        /* Raw compare already loaded C0..C2; reload only on this miss path so
         * the paired rows are not kept live across the A-row math. */
        const __m128i C0m = _mm_loadu_si128((const __m128i*)(const void*)(ls + cbase));
        const __m128i C1m = _mm_loadu_si128((const __m128i*)(const void*)(ls + ((cbase + 16u) & 0x3FFF0u)));
        const __m128i C2m = _mm_loadu_si128((const __m128i*)(const void*)(ls + ((cbase + 32u) & 0x3FFF0u)));
        const __m128 qC0 = spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(C0m, bswap)));
        const __m128 qC1 = spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(C1m, bswap)));
        const __m128 qC2 = spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(C2m, bswap)));
#else
        const __m128 qC0 = spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(C0r, bswap)));
        const __m128 qC1 = spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(C1r, bswap)));
        const __m128 qC2 = spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(C2r, bswap)));
#endif
        const __m128 qC3 = spu__xfq(C3);
        eq0 = _mm_movemask_ps(_mm_cmpeq_ps(qA0, qC0)) & 0x7;
        eq1 = _mm_movemask_ps(_mm_cmpeq_ps(qA1, qC1)) & 0x7;
        eq2 = _mm_movemask_ps(_mm_cmpeq_ps(qA2, qC2)) & 0x7;
        eq3 = _mm_movemask_ps(_mm_cmpeq_ps(qA3, qC3)) & 0x7;
    }

    /* 3x3 cofactor cross products (exact FMA order and operand clamps). */
    const __m128 yzxA0 = _mm_shuffle_ps(qA0, qA0, _MM_SHUFFLE(3, 0, 2, 1));
    const __m128 yzxA1 = _mm_shuffle_ps(qA1, qA1, _MM_SHUFFLE(3, 0, 2, 1));
    const __m128 yzxA2 = _mm_shuffle_ps(qA2, qA2, _MM_SHUFFLE(3, 0, 2, 1));
    const __m128 p29 = _mm_mul_ps(qA0, yzxA1);
    const __m128 p22 = _mm_mul_ps(qA2, yzxA0);
    const __m128 p27 = _mm_mul_ps(qA1, yzxA2);
    const __m128 r8  = _mm_fnmadd_ps(qA1, yzxA0, p29);
    const __m128 r11 = _mm_fnmadd_ps(qA0, yzxA2, p22);
    const __m128 cr9 = _mm_fnmadd_ps(qA2, yzxA1, p27);
    ctx->gpr[8] = spu__vo(_mm_castps_si128(r8));
    const __m128 r76 = _mm_shuffle_ps(r8,  r8,  _MM_SHUFFLE(3, 0, 2, 1));
    const __m128 r71 = _mm_shuffle_ps(r11, r11, _MM_SHUFFLE(3, 0, 2, 1));
    const __m128 r75 = _mm_shuffle_ps(cr9, cr9, _MM_SHUFFLE(3, 0, 2, 1));

    /* Determinant = sum of the first 3 lanes of cross(A0,A1)*A2. */
    const __m128 r80 = _mm_mul_ps(spu__xfq(r76), qA2);
    const __m128 r81 = _mm_shuffle_ps(r80, r80, _MM_SHUFFLE(0, 3, 2, 1));
    const __m128 r60 = _mm_shuffle_ps(r80, r80, _MM_SHUFFLE(1, 0, 3, 2));
    const __m128 r59 = _mm_add_ps(r80, spu__xfq(r81));
    const __m128 r58 = _mm_add_ps(r59, spu__xfq(r60));
    const __m128 det = _mm_shuffle_ps(r58, r58, _MM_SHUFFLE(0, 0, 0, 0));
    ed_st_gpr2i(ctx, 80, _mm_castps_si128(r80), _mm_castps_si128(r81));

    /* Exact SPU frest + fi + Newton-Raphson reciprocal of det (det is splatted). */
    const __m128 r21   = ed_frest_fi_splat(det);
    const __m128 v_one = _mm_set1_ps(1.0f);
    const __m128 qr21  = spu__xfq(r21);
    const __m128 r19   = _mm_fnmadd_ps(qr21, det, v_one);
    const __m128 r15   = _mm_fmadd_ps(r19, qr21, qr21);
    const __m128 xyz_mask = _mm_castsi128_ps(xyz_mask_i);
    const __m128 r13   = _mm_and_ps(r15, xyz_mask);
    ctx->gpr[21] = spu__vo(_mm_castps_si128(r21));
    ctx->gpr[19] = spu__vo(_mm_castps_si128(r19));
    ctx->gpr[15] = spu__vo(_mm_castps_si128(r15));
    ctx->gpr[29] = spu__vo(_mm_castps_si128(v_one));

    /* Adjugate columns (transpose of the 3 cross products, lane 3 zeroed). */
    const __m128 t0  = _mm_unpacklo_ps(r75, r71);
    const __m128 t1  = _mm_unpackhi_ps(r75, r71);
    const __m128 r20 = _mm_and_ps(_mm_shuffle_ps(t0, r76, _MM_SHUFFLE(0, 0, 1, 0)), xyz_mask);
    const __m128 r26 = _mm_and_ps(_mm_shuffle_ps(t0, r76, _MM_SHUFFLE(1, 1, 3, 2)), xyz_mask);
    const __m128 r9  = _mm_and_ps(_mm_shuffle_ps(t1, r76, _MM_SHUFFLE(2, 2, 1, 0)), xyz_mask);
    const __m128 q_r20 = spu__xfq(r20);
    const __m128 q_r26 = spu__xfq(r26);
    const __m128 q_r9  = spu__xfq(r9);
    ctx->gpr[26] = spu__vo(_mm_castps_si128(r26));
    ctx->gpr[9]  = spu__vo(_mm_castps_si128(r9));

    /* Inverse translation row + scaled columns. xfq is sign-symmetric, so the
     * clamped negated-A3 splats come straight from qA3 (no extra pmins). */
    const __m128 qA3_x = _mm_xor_ps(_mm_shuffle_ps(qA3, qA3, _MM_SHUFFLE(0, 0, 0, 0)), sign_mask);
    const __m128 qA3_y = _mm_xor_ps(_mm_shuffle_ps(qA3, qA3, _MM_SHUFFLE(1, 1, 1, 1)), sign_mask);
    const __m128 qA3_z = _mm_xor_ps(_mm_shuffle_ps(qA3, qA3, _MM_SHUFFLE(2, 2, 2, 2)), sign_mask);
    const __m128 r63 = _mm_mul_ps(q_r20, qA3_x);
    const __m128 r42 = _mm_fmadd_ps(q_r26, qA3_y, r63);
    const __m128 r10 = _mm_fmadd_ps(q_r9, qA3_z, r42);
    /* p12200 was verified bit-exact against std_12200 = [0,0,0,1.0f]. */
    const __m128 r14 = _mm_castsi128_ps(_mm_setr_epi32(0, 0, 0, 0x3F800000));
    const __m128 r96 = _mm_fmadd_ps(r10, r13, r14);
    const __m128 r92 = _mm_mul_ps(q_r20, r13);
    const __m128 r95 = _mm_mul_ps(q_r26, r13);
    const __m128 r94 = _mm_mul_ps(q_r9,  r13);
    ctx->gpr[10] = spu__vo(_mm_castps_si128(r10));
    ctx->gpr[14] = spu__vo(_mm_castps_si128(r14));
    ctx->gpr[96] = spu__vo(_mm_castps_si128(r96));
    ctx->gpr[92] = spu__vo(_mm_castps_si128(r92));
    ed_st_gpr2i(ctx, 94, _mm_castps_si128(r94), _mm_castps_si128(r95));

    /* Other live-out values (no LS write yet). */
    const __m128i r86_vec = _mm_add_epi32(r88_v, _mm_set1_epi32(1152));
    const __m128i r22 = _mm_setr_epi32((eq2 == 7) ? 0 : 1, 1, 1, 1);
    const __m128i r23 = _mm_setr_epi32((eq3 == 7) ? 0 : 1, 1, 1, 1);
    const __m128i r27_eq = _mm_setr_epi32((eq3 == 7) ? 0 : -1, -1, -1, -1);
    ed_st_gpr2i(ctx, 22, r22, r23);
    ctx->gpr[27] = spu__vo(r27_eq);
    ctx->gpr[86] = spu__vo(r86_vec);

    if (__builtin_expect((eq0 & eq1 & eq2 & eq3) == 7, 1)) {
        ctx->pc = 0xA5C0u;
        ctx->steps += 1u;
        return 1;
    }

    /* Update the cached matrix in the exact lifted order (handles aliasing).
     * The cached rows are raw BE bytes; copy each 16B row directly instead of
     * load-bswap + store-bswap (saves 6 pshufbs while preserving read/store order). */
    const uint32_t r89 = ctx->gpr[89]._u32[0];
    /* Recompute the row addresses only on the update path so the hot inverse
     * path does not keep/spill four address temporaries across the math. */
    const uint32_t a_m = ed_opaque_u32(r84);
    const uint32_t c_m = ed_opaque_u32(r9_in);
    const uint32_t s_m = ed_opaque_u32(r89);
    _mm_storeu_si128((__m128i*)(ls + ((s_m + 21616u) & 0x3FFF0u)),
                     _mm_loadu_si128((const __m128i*)(ls + ((a_m + 0x00u) & 0x3FFF0u))));
    const __m128i r38 = _mm_loadu_si128((const __m128i*)(ls + ((a_m + 0x10u) & 0x3FFF0u)));
    const __m128 r37 = _mm_castsi128_ps(ed_ld_u32x4(ls, (r88 + 1152u + 0x10u) & 0x3FFF0u));
    _mm_storeu_si128((__m128i*)(ls + ((c_m + 21616u + 0x10u) & 0x3FFF0u)), r38);
    const __m128i r36 = _mm_loadu_si128((const __m128i*)(ls + ((a_m + 0x20u) & 0x3FFF0u)));
    const __m128 r80_out = _mm_shuffle_ps(r37, r37, _MM_SHUFFLE(1, 0, 3, 2));
    _mm_storeu_si128((__m128i*)(ls + ((c_m + 21616u + 0x20u) & 0x3FFF0u)), r36);
    const __m128i r35 = _mm_loadu_si128((const __m128i*)(ls + ((a_m + 0x30u) & 0x3FFF0u)));
    _mm_storeu_si128((__m128i*)(ls + ((c_m + 21616u + 0x30u) & 0x3FFF0u)), r35);
    ctx->gpr[80] = spu__vo(_mm_castps_si128(r80_out));

    if (__builtin_expect(_mm_extract_epi32(_mm_castps_si128(r37), 2) < 0, 0)) {
        ctx->pc = 0x9D18u;
        ctx->steps += 1u;
        return 2;
    }

    const uint32_t r83 = ctx->gpr[83]._u32[0];
    const __m128 r43 = _mm_castsi128_ps(ed_ld_u32x4(ls, r83 & 0x3FFF0u));
    const __m128 r27_out = _mm_shuffle_ps(r43, r43, _MM_SHUFFLE(1, 0, 3, 2));
    const uint32_t r43_w1 = (uint32_t)_mm_extract_epi32(_mm_castps_si128(r43), 1);
    const uint32_t r43_w2 = (uint32_t)_mm_extract_epi32(_mm_castps_si128(r43), 2);
    if (__builtin_expect((uint32_t)(r43_w2 + 72u) > r43_w1, 0)) {
        ctx->pc = 0xB1B8u;
        ctx->steps += 1u;
        return 3;
    }

    ctx->gpr[27] = spu__vo(_mm_castps_si128(r27_out));
    ctx->pc = 0x9B70u;
    ctx->steps += 1u;
    return 4;
}

/* ============================================================================
 * Kernel 9: eDF40::00009450 -> 000094F0 / 00009510
 *   Fast early-out: when the 0x94F0 branch is taken and bit 3 of the byte at
 *   ls[r6] is clear, 000094F0 restores the saved stack quadwords and returns
 *   with r3 = 0.  We skip the 6 stack writes/reads entirely and SPU_RET.
 *   Returns: 0=fallback, 1=SPU_RET directly, 2=jump to 0x9510, 3=jump to 0x94F0.
 * ============================================================================ */
static inline int spu_nk_eDF40_9450(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    /* Inputs copied out on every taken path (kept as locals so gpr[3]/gpr[4]
     * are read before they are overwritten). */
    const __m128i r3_in  = spu__vi(ctx->gpr[3]);
    const __m128i r4_in  = spu__vi(ctx->gpr[4]);
    const __m128i r5_in  = spu__vi(ctx->gpr[5]);
    const __m128i r8_in  = spu__vi(ctx->gpr[8]);
    const __m128i r10_in = spu__vi(ctx->gpr[10]);
    const uint32_t r1 = ctx->gpr[1]._u32[0];
    const uint32_t r5 = ctx->gpr[5]._u32[0];
    const uint32_t r6 = ctx->gpr[6]._u32[0];
    const uint32_t r7 = ctx->gpr[7]._u32[0];

    const uint32_t base = r1 & 0x3FFF0u;
    const uint32_t d0 = r6 & 0x3FFF0u;
    const uint32_t d1 = (r7 + 0x10u) & 0x3FFF0u;
    const uint32_t d2 = (r5 + 0x60u) & 0x3FFF0u;

    /* If any data read aliases a stack write, fall back to the lifted body
     * (the fast path must not touch the stack, and the reads depend on the
     * stack writes in the lifted order). */
    const uint32_t i0 = (d0 - base - 0x3FFA0u) & 0x3FFFFu;
    const uint32_t i1 = (d1 - base - 0x3FFA0u) & 0x3FFFFu;
    const uint32_t i2 = (d2 - base - 0x3FFA0u) & 0x3FFFFu;
    if (__builtin_expect(
            (i0 <= 0x70u && ((0xBDu >> (i0 >> 4)) & 1u)) ||
            (i1 <= 0x70u && ((0xBDu >> (i1 >> 4)) & 1u)) ||
            (i2 <= 0x70u && ((0xBDu >> (i2 >> 4)) & 1u)), 0))
        return 0;

    /* r4 = top bytes of the four BE words (bytes 0,4,8,12) in lane 0..3;
     * extract directly from the raw load instead of swapping + shifting.
     * r44 only needs the raw lines: bswap is a per-lane bijection and commutes
     * with rotqbyi8, so byte-swap the single result once. */
    const __m128i r11_raw = ed_ld_ls128_raw(ls, d0);
    const __m128i r13_raw = ed_ld_ls128_raw(ls, d1);
    const __m128i r3_raw  = ed_ld_ls128_raw(ls, d2);
    const __m128i r4 = _mm_shuffle_epi8(r11_raw,
        _mm_setr_epi8(0,-1,-1,-1, 4,-1,-1,-1, 8,-1,-1,-1, 12,-1,-1,-1));
    const __m128i r6_rot_raw = ed_rotqbyi8(r13_raw);
    const __m128i r44_raw = _mm_and_si128(r3_raw, r6_rot_raw);
    const __m128i r44 = _mm_shuffle_epi8(r44_raw, ed_bswap_mask());
    const __m128i r2 = _mm_and_si128(r4, _mm_set1_epi32(16));

    const uint32_t b0 = (uint32_t)_mm_cvtsi128_si32(r4) & 0xFFu;
    const int r2_zero = ((b0 & 16u) == 0u);
    int branch_94f0 = r2_zero;
    if (!branch_94f0) {
        const __m128i r8 = _mm_cmpeq_epi32(r3_raw, r44_raw);
        branch_94f0 = ((_mm_movemask_ps(_mm_castsi128_ps(r8)) & 0x3) == 0x3);
    }

    if (branch_94f0 && (b0 & 8u) == 0u) {
        /* Fast early-out: 000094F0 restores r0/r1/r80..r83 and returns r3=0. */
        ed_st_gpr2i(ctx, 2, r2, _mm_setzero_si128());
        ctx->gpr[4]  = spu__vo(r4);
        ctx->gpr[12] = spu__vo(r4_in);
        ed_st_gpr2i(ctx, 40, r3_in, r5_in);
        ed_st_gpr2i(ctx, 43, r8_in, r44);
        ctx->gpr[45] = spu__vo(r10_in);
        return 1;
    }

    /* Non-early paths: stream the save-only stack inputs straight from gpr[]
     * (all 6 stores precede any gpr write) and keep only r1/r9 live. */
    const __m128i r1_in  = spu__vi(ctx->gpr[1]);
    const __m128i r9_in  = spu__vi(ctx->gpr[9]);
    ed_st_gpr_pair_ls(ls, base + 0x3FFC0u, ctx, 82u);        /* r1-0x40 gpr83, r1-0x30 gpr82 */
    ed_st_ls128(ls, base + 0x00010u, spu__vi(ctx->gpr[0]));  /* r1 + 0x10 */
    ed_st_gpr_pair_ls(ls, base + 0x3FFE0u, ctx, 80u);        /* r1-0x20 gpr81, r1-0x10 gpr80 */
    ed_st_ls128(ls, base + 0x3FFA0u, r1_in);                 /* r1 - 0x60 */
    const __m128i r1_new = _mm_sub_epi32(r1_in, _mm_set1_epi32(96));
    ed_st_gpr2i(ctx, 1, r1_new, r2);
    ctx->gpr[12] = spu__vo(r4_in);
    ed_st_gpr2i(ctx, 40, r3_in, r5_in);
    ed_st_gpr2i(ctx, 43, r8_in, r44);
    ctx->gpr[45] = spu__vo(r10_in);
    ctx->gpr[82] = spu__vo(r9_in);

    if (branch_94f0) {
        /* Transfer to 0x94F0 with the exact 00009450 branch state. */
        ctx->gpr[3] = spu__vo(r2_zero ? _mm_shuffle_epi8(r3_raw, ed_bswap_mask())
                                      : _mm_set1_epi32(2));
        ctx->gpr[4] = spu__vo(r4);
        return 3;
    }

    /* Neither 0x94F0 branch taken: compute the 0x9510 branch state. */
    const __m128i r15 = _mm_srli_epi32(r4, 3);
    const __m128i r14 = _mm_and_si128(r15, _mm_set1_epi32(1));
    const __m128i r42 = _mm_or_si128(_mm_set1_epi32(2), r14);
    ctx->gpr[3]  = spu__vo(_mm_set1_epi32(2));
    ctx->gpr[42] = spu__vo(r42);
    return 2;
}

/* ============================================================================
 * Kernel 10: eDF40::00005DE8 -> 00006154 / 000063B8 / 00005EA0
 *   Material-dirty check: compares 3 unaligned words at r3+21680/21684/21688
 *   against cached words at r5+0x30/0x40, saves 10 stack quadwords, and
 *   branches to 0x6154 (unchanged), 0x63B8 (overflow), or 0x5EA0 (dirty).
 *   Returns: 0=fallback, 1=jump to 0x6154, 2=jump to 0x63B8, 3=jump to 0x5EA0.
 * ============================================================================ */
static inline int spu_nk_eDF40_5DE8(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const __m128i r1_in  = spu__vi(ctx->gpr[1]);
    const __m128i r3_in  = spu__vi(ctx->gpr[3]);
    const __m128i r5_in  = spu__vi(ctx->gpr[5]);
    const __m128i r6_in  = spu__vi(ctx->gpr[6]);
    const __m128i r7_in  = spu__vi(ctx->gpr[7]);
    const uint32_t r1 = ctx->gpr[1]._u32[0];
    const uint32_t r3 = ctx->gpr[3]._u32[0];
    const uint32_t r5 = ctx->gpr[5]._u32[0];

    /* Stack saves 1-3 (before the data reads); save-only inputs stream
     * straight from gpr[] before any gpr is overwritten. */
    ed_st_ls128(ls, r1 - 0x50u, spu__vi(ctx->gpr[84]));
    ed_st_gpr_pair_ls(ls, r1 - 0x80u, ctx, 86u); /* gpr87 @ -0x80, gpr86 @ -0x70 */

    /* Data reads (exact lifted order). The three unaligned words at
     * r3+21680/21684/21688 share at most two 16B LS lines: load the first
     * line and the next one only when a word crosses a 16B boundary, then
     * compose the +4/+8 byte rotations. */
    const __m128i r22 = ed_ld_ls128(ls, r5 + 0x30u);
    const __m128i r19 = ed_ld_ls128(ls, r3 + 21680u);
    const uint32_t low = r3 & 0xFu;
    const int line2_needed = (low > 7u);
    __m128i r16, r14;
    if (__builtin_expect(!line2_needed, 1)) {
        r16 = r19;
        r14 = r19;
    } else {
        const __m128i line2 = ed_ld_ls128(ls, r3 + 21688u);
        r14 = line2;
        r16 = (low <= 11u) ? r19 : line2;
    }
    const __m128i r21 = ed_ld_ls128(ls, r5 + 0x40u);

    /* Stack saves 4-10. */
    ed_st_gpr_pair_ls(ls, r1 - 0x20u, ctx, 80u); /* gpr81 @ -0x20, gpr80 @ -0x10 */
    ed_st_gpr_pair_ls(ls, r1 - 0x40u, ctx, 82u); /* gpr83 @ -0x40, gpr82 @ -0x30 */
    ed_st_ls128(ls, r1 - 0x60u, spu__vi(ctx->gpr[85]));
    ed_st_ls128(ls, r1 + 0x10u, spu__vi(ctx->gpr[0]));
    ed_st_ls128(ls, r1 - 0xA0u, r1_in);

    const __m128i r18 = ed_rotqbyi8(r22);
    const __m128i r17 = ed_rotqby_u128(r19, r3);
    const __m128i r15 = ed_rotqby_u128(r16, r3 + 4u);
    const __m128i r9  = ed_rotqbyi8(r21);
    const __m128i r8  = ed_rotqby_u128(r14, r3 + 8u);
    const __m128i r11 = _mm_sub_epi32(r17, r18);
    const __m128i r3_new = _mm_sub_epi32(r15, r21);
    const __m128i r5_new = _mm_sub_epi32(r8, r9);
    const __m128i r4_new = _mm_or_si128(r11, r3_new);
    const __m128i r2 = _mm_or_si128(r4_new, r5_new);
    const __m128i r10 = _mm_add_epi32(r3_in, _mm_set1_epi32(21688));
    const __m128i r1_new = _mm_sub_epi32(r1_in, _mm_set1_epi32(160));
    const __m128i r86 = _mm_set1_epi32(21684);
    const __m128i r87 = _mm_set1_epi32(21688);
    const __m128i r84 = _mm_set1_epi32(21680);
    const __m128i r80 = r3_in;
    const __m128i r81 = r5_in;
    const __m128i r83 = r6_in;
    const __m128i r85 = r7_in;

    if ((uint32_t)_mm_cvtsi128_si32(r2) == 0u) {
        ed_st_gpr2i(ctx, 1, r1_new, r2);
        ctx->gpr[3]  = spu__vo(r3_new);
        ed_st_gpr2i(ctx, 8, r8, r9);
        ctx->gpr[10] = spu__vo(r10);
        ctx->gpr[81] = spu__vo(r81);
        ctx->gpr[83] = spu__vo(r83);
        ctx->gpr[85] = spu__vo(r85);
        ed_st_gpr2i(ctx, 86, r86, r87);
        return 1;
    }

    const __m128i r4_in = spu__vi(ctx->gpr[4]);
    const __m128i r82 = r4_in;
    const uint32_t r6 = ctx->gpr[6]._u32[0];
    const __m128i r25 = ed_ld_ls128(ls, r6);
    const __m128i r38 = ed_rotqbyi8(r25);
    const __m128i r23 = ed_rotqbyi4(r25);
    const __m128i r7_new = _mm_add_epi32(r38, _mm_set1_epi32(48));
    const __m128i sign = _mm_set1_epi32((int)0x80000000u);
    const __m128i r6_new = _mm_cmpgt_epi32(_mm_xor_si128(r7_new, sign),
                                           _mm_xor_si128(r23, sign));

    if ((uint32_t)_mm_cvtsi128_si32(r6_new) != 0u) {
        ed_st_gpr2i(ctx, 1, r1_new, r2);
        ctx->gpr[3]  = spu__vo(r3_new);
        ed_st_gpr2i(ctx, 6, r6_new, r7_new);
        ed_st_gpr2i(ctx, 8, r8, r9);
        ctx->gpr[10] = spu__vo(r10);
        ed_st_gpr2i(ctx, 80, r80, r81);
        ed_st_gpr2i(ctx, 82, r82, r83);
        ed_st_gpr2i(ctx, 84, r84, r85);
        ed_st_gpr2i(ctx, 86, r86, r87);
        return 2;
    }

    ed_st_gpr2i(ctx, 1, r1_new, r2);
    ctx->gpr[3]  = spu__vo(r3_new);
    ctx->gpr[38] = spu__vo(r38);
    ed_st_gpr2i(ctx, 80, r80, r81);
    ed_st_gpr2i(ctx, 82, r82, r83);
    ed_st_gpr2i(ctx, 84, r84, r85);
    ed_st_gpr2i(ctx, 86, r86, r87);
    return 3;
}

/* Rare wrap-around fallback for 63D8's 15 contiguous stack GPR-pair saves. */
static __attribute__((noinline, cold)) void ed_63d8_save_pairs_wrap(
    uint8_t* ls, const spu_context* ctx, uint32_t r1)
{
    ed_st_gpr_pair_ls(ls, r1 - 0x1F0u, ctx, 109u);
    ed_st_gpr_pair_ls(ls, r1 - 0x1D0u, ctx, 107u);
    ed_st_gpr_pair_ls(ls, r1 - 0x1B0u, ctx, 105u);
    ed_st_gpr_pair_ls(ls, r1 - 0x190u, ctx, 103u);
    ed_st_gpr_pair_ls(ls, r1 - 0x170u, ctx, 101u);
    ed_st_gpr_pair_ls(ls, r1 - 0x150u, ctx,  99u);
    ed_st_gpr_pair_ls(ls, r1 - 0x130u, ctx,  97u);
    ed_st_gpr_pair_ls(ls, r1 - 0x110u, ctx,  95u);
    ed_st_gpr_pair_ls(ls, r1 - 0xF0u,  ctx,  93u);
    ed_st_gpr_pair_ls(ls, r1 - 0xD0u,  ctx,  91u);
    ed_st_gpr_pair_ls(ls, r1 - 0xB0u,  ctx,  89u);
    ed_st_gpr_pair_ls(ls, r1 - 0x90u,  ctx,  87u);
    ed_st_gpr_pair_ls(ls, r1 - 0x70u,  ctx,  85u);
    ed_st_gpr_pair_ls(ls, r1 - 0x50u,  ctx,  83u);
    ed_st_gpr_pair_ls(ls, r1 - 0x20u,  ctx,  80u);
}

/* ============================================================================
 * Kernel 11: eDF40::000063D8 -> 0000661C / 00006510
 *   Saves 33 stack quadwords, loads 3 unaligned words around r3+348/360/0x160,
 *   branches to 0x661C when word 0 of the r3+360 load is <= 0, else prepares
 *   the 0x6510 jump-table dispatch state.
 *   Returns: 0=fallback, 1=jump to 0x661C, 2=jump to 0x6510.
 * ============================================================================ */
static inline int spu_nk_eDF40_63D8(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const __m128i r1_in  = spu__vi(ctx->gpr[1]);
    const uint32_t r1 = ctx->gpr[1]._u32[0];
    const uint32_t r3 = ctx->gpr[3]._u32[0];

    /* LS reads/writes in the exact lifted order. */
    const __m128i r17 = ed_ld_ls128(ls, r3 + 0x160u);
    ed_st_ls128(ls, r1 - 0x30u, spu__vi(ctx->gpr[82]));
    const __m128i r11 = ed_ld_ls128(ls, r3 + 360u);
    const __m128i r12 = ed_ld_ls128(ls, r3 + 348u);
    const __m128i r16 = ed_rotqby_u128(r17, r3);
    const __m128i r15 = ed_rotqby_u128(r11, r3 + 8u);
    const __m128i r3_new = ed_rotqby_u128(r12, r3 + 12u);
    const __m128i r2 = _mm_cmpgt_epi32(r15, _mm_setzero_si128());

    /* Remaining 32 stack saves (all after the r3-based reads). The contiguous
     * gpr descents are written as paired reversed 32B AVX2 loads/stores. All
     * 15 pair slots are contiguous in [sb-0x1F0, sb), so one base check hoists
     * the individually-masked wrap test out of every pair save. */
    const uint32_t sb = r1 & 0x3FFF0u;
    if (__builtin_expect(sb >= 0x1F0u, 1)) {
        uint8_t* sp = ls + (sb - 0x1F0u);
        ed_st_gpr_pair_ls_fast(sp + 0x000u, ctx, 109u); /* 110,109 */
        ed_st_gpr_pair_ls_fast(sp + 0x020u, ctx, 107u); /* 108,107 */
        ed_st_gpr_pair_ls_fast(sp + 0x040u, ctx, 105u); /* 106,105 */
        ed_st_gpr_pair_ls_fast(sp + 0x060u, ctx, 103u); /* 104,103 */
        ed_st_gpr_pair_ls_fast(sp + 0x080u, ctx, 101u); /* 102,101 */
        ed_st_gpr_pair_ls_fast(sp + 0x0A0u, ctx,  99u); /* 100,99  */
        ed_st_gpr_pair_ls_fast(sp + 0x0C0u, ctx,  97u); /* 98,97   */
        ed_st_gpr_pair_ls_fast(sp + 0x0E0u, ctx,  95u); /* 96,95   */
        ed_st_gpr_pair_ls_fast(sp + 0x100u, ctx,  93u); /* 94,93   */
        ed_st_gpr_pair_ls_fast(sp + 0x120u, ctx,  91u); /* 92,91   */
        ed_st_gpr_pair_ls_fast(sp + 0x140u, ctx,  89u); /* 90,89   */
        ed_st_gpr_pair_ls_fast(sp + 0x160u, ctx,  87u); /* 88,87   */
        ed_st_gpr_pair_ls_fast(sp + 0x180u, ctx,  85u); /* 86,85   */
        ed_st_gpr_pair_ls_fast(sp + 0x1A0u, ctx,  83u); /* 84,83   */
        ed_st_gpr_pair_ls_fast(sp + 0x1D0u, ctx,  80u); /* 81,80   */
    } else {
        ed_63d8_save_pairs_wrap(ls, ctx, r1);
    }
    ed_st_ls128(ls, r1 + 0x10u,  spu__vi(ctx->gpr[0]));
    ed_st_ls128(ls, r1 - 0x300u, r1_in);

    const __m128i r1_new = _mm_sub_epi32(r1_in, _mm_set1_epi32(768));
    const __m128i r18 = _mm_set1_epi32(348);

    if ((uint32_t)_mm_cvtsi128_si32(r2) == 0u) {
        ctx->gpr[1]  = spu__vo(r1_new);
        ctx->gpr[2]  = spu__vo(r2);
        ctx->gpr[3]  = spu__vo(r3_new);
        ctx->gpr[18] = spu__vo(r18);
        return 1;
    }

    /* Only the second exit needs gpr[3..10]; defer their loads past the
     * 33 LS stack stores so they are not live across the store burst. */
    const __m128i r3_in  = spu__vi(ctx->gpr[3]);
    const __m128i r4_in  = spu__vi(ctx->gpr[4]);
    const __m128i r5_in  = spu__vi(ctx->gpr[5]);
    const __m128i r6_in  = spu__vi(ctx->gpr[6]);
    const __m128i r7_in  = spu__vi(ctx->gpr[7]);
    const __m128i r8_in  = spu__vi(ctx->gpr[8]);
    const __m128i r9_in  = spu__vi(ctx->gpr[9]);
    const __m128i r10_in = spu__vi(ctx->gpr[10]);
    const __m128i r106 = ed_ld_ls128(ls, 0x121F0u);
    const __m128i r107 = ed_ld_ls128(ls, 0x12200u);
    const __m128i r100 = _mm_and_si128(r5_in, _mm_set1_epi32(255));
    const __m128i r22 = _mm_set1_epi32(44);
    const __m128i r21 = _mm_mullo_epi32(_mm_and_si128(r3_new, _mm_set1_epi32(0xFFFF)), r22);
    const __m128i r89 = _mm_setzero_si128();
    /* r100 lanes are masked to 0..255, so exact int->float == cuflt(...,155). */
    const __m128i r8 = _mm_castps_si128(_mm_cvtepi32_ps(r100));
    const __m128i r7 = _mm_set1_epi32(0x3B808080);
    const __m128i r5 = _mm_slli_epi32(r16, 2);
    const __m128i r97 = _mm_set1_epi32(0x6544);
    /* (low16*44) + (high16*44 << 16) mod 2^32 == r3_new * 44 mod 2^32. */
    const __m128i r9 = _mm_mullo_epi32(r3_new, r22);
    const __m128i r110 = spu__vi(spu_fm_k(spu__vo(r8), spu__vo(r7), 0));
    const __m128i r6 = _mm_add_epi32(r4_in, r9);
    const __m128i r4 = _mm_add_epi32(r6, _mm_set1_epi32(4));
    const __m128i r13 = _mm_add_epi32(r4, r5);
    const __m128i r14 = _mm_add_epi32(r3_in, _mm_set1_epi32(348));
    const __m128i r19 = _mm_set1_epi32(360);
    const __m128i r20 = _mm_set1_epi32(-768);

    ctx->gpr[1]   = spu__vo(r1_new);
    ctx->gpr[2]   = spu__vo(r2);
    ctx->gpr[3]   = spu__vo(r3_new);
    ctx->gpr[4]   = spu__vo(r4);
    ctx->gpr[5]   = spu__vo(r5);
    ctx->gpr[6]   = spu__vo(r6);
    ctx->gpr[7]   = spu__vo(r7);
    ctx->gpr[13]  = spu__vo(r13);
    ctx->gpr[14]  = spu__vo(r14);
    ctx->gpr[15]  = spu__vo(r15);
    ctx->gpr[16]  = spu__vo(r16);
    ctx->gpr[17]  = spu__vo(r17);
    ctx->gpr[18]  = spu__vo(r18);
    ctx->gpr[19]  = spu__vo(r19);
    ctx->gpr[20]  = spu__vo(r20);
    ctx->gpr[21]  = spu__vo(r21);
    ctx->gpr[22]  = spu__vo(r22);
    ctx->gpr[82]  = spu__vo(r3_in);
    ctx->gpr[83]  = spu__vo(r10_in);
    ctx->gpr[84]  = spu__vo(r3_in);
    ctx->gpr[89]  = spu__vo(r89);
    ctx->gpr[94]  = spu__vo(r8_in);
    ctx->gpr[97]  = spu__vo(r97);
    ctx->gpr[100] = spu__vo(r100);
    ctx->gpr[101] = spu__vo(r4_in);
    ctx->gpr[102] = spu__vo(r5_in);
    ctx->gpr[103] = spu__vo(r6_in);
    ctx->gpr[104] = spu__vo(r9_in);
    ctx->gpr[105] = spu__vo(r7_in);
    ctx->gpr[106] = spu__vo(r106);
    ctx->gpr[107] = spu__vo(r107);
    ctx->gpr[108] = spu__vo(r106);
    ctx->gpr[109] = spu__vo(r107);
    ctx->gpr[110] = spu__vo(r110);
    return 2;
}

/* ============================================================================
 * Blood fused eDF40 command-stream loop bridge (zero-firewall @c_fn entries)
 *
 * Packs the 24-word regs[] matching EDF40_REG_* in
 * blood/infamous_recompiled/spu_edf40_loop.blood, calls the verified
 * Blood bridge entry, and unpacks the live GPR outputs on the lifted exits.
 * Return contract:
 *   0 = fallback to the lifted function
 *   1 = jump to 0xF968, 2 = jump to 0x101E8, 3 = jump to 0xFE38
 *   4 = (10318/102E0 only) EXIT_FALLBACK -> continue at 0xFC50
 * ============================================================================ */
static inline void ed_blood_pack_regs(const spu_context* ctx, uint32_t regs[24]) {
    regs[0]  = ctx->gpr[1]._u32[0];
    regs[1]  = ctx->gpr[2]._u32[0];
    regs[2]  = ctx->gpr[3]._u32[0];
    regs[3]  = ctx->gpr[5]._u32[0];
    regs[4]  = ctx->gpr[72]._u32[0];
    regs[5]  = ctx->gpr[80]._u32[0];
    regs[6]  = ctx->gpr[81]._u32[0];
    regs[7]  = ctx->gpr[82]._u32[0];
    regs[8]  = ctx->gpr[83]._u32[0];
    regs[9]  = ctx->gpr[84]._u32[0];
    regs[10] = ctx->gpr[85]._u32[0];
    regs[11] = ctx->gpr[86]._u32[0];
    regs[12] = ctx->gpr[87]._u32[0];
    regs[13] = ctx->gpr[88]._u32[0];
    regs[14] = ctx->gpr[89]._u32[0];
    regs[15] = ctx->gpr[90]._u32[0];
    regs[16] = ctx->gpr[91]._u32[0];
    regs[17] = ctx->gpr[92]._u32[0];
    regs[18] = ctx->gpr[93]._u32[0];
    regs[19] = ctx->gpr[94]._u32[0];
    regs[20] = ctx->gpr[95]._u32[0];
    regs[21] = ctx->gpr[96]._u32[0];
    regs[22] = ctx->gpr[104]._u32[0];
    regs[23] = ctx->gpr[106]._u32[0];
}

static inline void ed_blood_unpack_regs(spu_context* ctx, const uint32_t regs[24]) {
    ctx->gpr[2]   = ed_pref_u32(regs[1]);
    ctx->gpr[3]   = ed_pref_u32(regs[2]);
    ctx->gpr[5]   = ed_pref_u32(regs[3]);
    ctx->gpr[72]  = ed_pref_u32(regs[4]);
    ctx->gpr[80]  = ed_pref_u32(regs[5]);
    ctx->gpr[81]  = ed_pref_u32(regs[6]);
    ctx->gpr[82]  = ed_pref_u32(regs[7]);
    ctx->gpr[83]  = ed_pref_u32(regs[8]);
    ctx->gpr[85]  = ed_pref_u32(regs[10]);
    ctx->gpr[86]  = ed_pref_u32(regs[11]);
    ctx->gpr[88]  = ed_pref_u32(regs[13]);
    ctx->gpr[89]  = ed_pref_u32(regs[14]);
    ctx->gpr[90]  = ed_pref_u32(regs[15]);
    ctx->gpr[91]  = ed_pref_u32(regs[16]);
    ctx->gpr[92]  = ed_pref_u32(regs[17]);
    ctx->gpr[93]  = ed_pref_u32(regs[18]);
    ctx->gpr[94]  = ed_pref_u32(regs[19]);
    ctx->gpr[96]  = ed_pref_u32(regs[21]);
    ctx->gpr[104] = ed_pref_u32(regs[22]);
}

static inline int spu_nk_eDF40_FC50_blood(spu_context* ctx) {
    static int s_on = -1;
    if (__builtin_expect(s_on < 0, 0)) {
        const char* e = getenv("BLOOD_EDF40_LOOP");
        s_on = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1;
    }
    if (!s_on) return 0;
    extern uint8_t* vm_base;
    if (__builtin_expect(!vm_base || !ctx || !ctx->ls, 0)) return 0;
    uint32_t regs[24];
    ed_blood_pack_regs(ctx, regs);
    int rc = 0;
    if (__builtin_expect(!blood_hybrid_spu_edf40_stream_loop(
            ctx->ls, SPU_LS_SIZE, vm_base, 0x100000000ULL, regs, 24u, &rc), 0))
        return 0;
    if (rc == 0x101E8) { ed_blood_unpack_regs(ctx, regs); return 2; }
    if (rc == 0xF968)  { ed_blood_unpack_regs(ctx, regs); return 1; }
    if (rc == 0xFE38)  { ed_blood_unpack_regs(ctx, regs); return 3; }
    return 0;
}

static inline int spu_nk_eDF40_10318_blood(spu_context* ctx) {
    static int s_on = -1;
    if (__builtin_expect(s_on < 0, 0)) {
        const char* e = getenv("BLOOD_EDF40_FUSED");
        s_on = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1;
    }
    if (!s_on) return 0;
    extern uint8_t* vm_base;
    if (__builtin_expect(!vm_base || !ctx || !ctx->ls, 0)) return 0;
    {
        const uint32_t a6 = ctx->gpr[86]._u32[0], a7 = ctx->gpr[81]._u32[0];
        if (a6 >= SPU_LS_SIZE || a7 >= SPU_LS_SIZE ||
            (((ctx->ls[a6] & 0x40u) == 0u) && (ctx->ls[a7] == 0u)))
            return 0;
    }
    uint32_t regs[24];
    ed_blood_pack_regs(ctx, regs);
    int rc = 0;
    if (__builtin_expect(!blood_hybrid_spu_edf40_10318_fused(
            ctx->ls, SPU_LS_SIZE, vm_base, 0x100000000ULL, regs, 24u, &rc), 0))
        return 0;
    if (rc == 0x101E8) { ed_blood_unpack_regs(ctx, regs); return 2; }
    if (rc == 0xF968)  { ed_blood_unpack_regs(ctx, regs); return 1; }
    if (rc == 0xFE38)  { ed_blood_unpack_regs(ctx, regs); return 3; }
    if (rc == 5) return 0; /* EXIT_SLOW_CALLEE: atomic lifted fallback */
    if (rc == 0) return 4; /* EXIT_FALLBACK: continue at 0xFC50 */
    return 0;
}

static inline int spu_nk_eDF40_102E0_blood(spu_context* ctx) {
    static int s_on = -1;
    if (__builtin_expect(s_on < 0, 0)) {
        const char* e = getenv("BLOOD_EDF40_FUSED");
        s_on = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1;
    }
    if (!s_on) return 0;
    extern uint8_t* vm_base;
    if (__builtin_expect(!vm_base || !ctx || !ctx->ls, 0)) return 0;
    {
        const uint32_t a6 = ctx->gpr[86]._u32[0], a7 = ctx->gpr[81]._u32[0];
        if (a6 >= SPU_LS_SIZE || a7 >= SPU_LS_SIZE ||
            (((ctx->ls[a6] & 0x40u) == 0u) && (ctx->ls[a7] == 0u)))
            return 0;
    }
    uint32_t regs[24];
    ed_blood_pack_regs(ctx, regs);
    int rc = 0;
    if (__builtin_expect(!blood_hybrid_spu_edf40_102e0_fused(
            ctx->ls, SPU_LS_SIZE, vm_base, 0x100000000ULL, regs, 24u, &rc), 0))
        return 0;
    if (rc == 0x101E8) { ed_blood_unpack_regs(ctx, regs); return 2; }
    if (rc == 0xF968)  { ed_blood_unpack_regs(ctx, regs); return 1; }
    if (rc == 0xFE38)  { ed_blood_unpack_regs(ctx, regs); return 3; }
    if (rc == 5) return 0; /* EXIT_SLOW_CALLEE: atomic lifted fallback */
    if (rc == 0) return 4; /* EXIT_FALLBACK: continue at 0xFC50 */
    return 0;
}

#else /* !(__SSE4_1__ && __FMA__) */
static inline int spu_nk_eDF40_8140(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_7298(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_7020(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_FCA0(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_FE38(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_10000(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_B398(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_9940(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_9450(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_5DE8(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_63D8(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_FC50_blood(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_10318_blood(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_eDF40_102E0_blood(spu_context* ctx) { (void)ctx; return 0; }
#endif

#endif /* PS3RECOMP_SPU_EDF40_VM_H */
