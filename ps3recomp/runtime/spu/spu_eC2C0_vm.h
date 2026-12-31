/* spu_eC2C0_vm.h -- Wave 54A: 100% cross-vendor portable (SSE4.1/FMA3) bit-exact
 * native SIMD kernel for jobmod_2e6aac472eee_eC2C0 :: func_0000F8C0.
 *
 * The lifted 0xF8C0 loop is a self-contained 151-line SIMD loop with 14 LS
 * quadword loads, 4 LS quadword stores, 31 spu_shufb calls (27 with
 * loop-invariant controls plus 4 controls that are byte rotations of the
 * invariant r29 vector), and ~40 SPU float ops.  This kernel:
 *   - keeps the LS base pointer in a register and masks addresses directly,
 *   - precomputes the SSSE3 index/blend/special vectors for all 11 invariant
 *     shufb controls once per call (4 ops per shufb instead of 9), with a
 *     no-special fast path selected when no control byte has bit 7 set,
 *   - uses shufb(A, B, rotqby(C, s)) == rotqby(shufb(A, B, C), s) to turn the
 *     4 dynamic-control shufb calls into precomputed shufb + byte rotate,
 *   - pairs independent same-control shufb calls via two 128-bit passes (faster
 *     than YMM insert/broadcast/extract pairing on Zen 2 and compact elsewhere),
 *   - replaces the generic SPU byte-rotate/shift table lookups with direct
 *     pshufd / pslldq / psrldq / pshufb sequences,
 *   - pre-clamps loop-invariant float operands and caches repeated xfq
 *     clamps of the same loop value within an iteration,
 *   - fuses spu_fcgt + spu_selb pairs into cmpgt + blendv,
 *   - preserves the exact SPU xfloat clamp (spu__xfq) and FMA rounding
 *     semantics of spu_fa_k / spu_fs_k / spu_fma_k / spu_fnms_k / spu_fcgt /
 *     spu_cflts, so the result is bit-identical to the lifted loop.
 *
 * All 53 modified GPRs are written back on exit; the loop condition, LS
 * masking, and write order match the lifted code exactly.  The only runtime
 * fallback is the r13 byte-mask check: if r13 is not a 0x00/0xFF byte mask,
 * the kernel returns 0 before touching ctx/LS so the lifted loop runs.
 */
#ifndef PS3RECOMP_SPU_EC2C0_VM_H
#define PS3RECOMP_SPU_EC2C0_VM_H

#include "spu_context.h"
#include "spu_helpers.h"
#include "spu_helpers_vec.h"
#include <stdint.h>
#include <string.h>

#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD
#include <smmintrin.h>
#include <immintrin.h>

/* Precomputed SSSE3 shufb control pieces (exact match to spu_shufb in
 * spu_helpers.h for every control byte, including 0x80/0xC0/0xE0 specials).
 * pshufb ignores control bits 5..6, so bit 4 (the a/b blend select) is packed
 * into bit 5 of idx and recovered with one 16-bit shift when blending.  This
 * keeps one control vector per shufb instead of a live idx/blend pair (halves
 * the control stack footprint and per-iteration control loads). */
typedef struct {
    __m128i idx;      /* (control ^ 3) low 4 bits | control.bit4 << 5 | control.bit7 */
    __m128i special;  /* LUT result for special selectors */
} ec_shufb_pre;

static inline __attribute__((always_inline)) ec_shufb_pre ec_make_pre(
    __m128i c, int need_special) {
    ec_shufb_pre p;
    p.idx = _mm_or_si128(
        _mm_and_si128(_mm_xor_si128(c, _mm_set1_epi8(0x03)),
                      _mm_set1_epi8((char)0x8F)),
        _mm_and_si128(_mm_slli_epi16(c, 1), _mm_set1_epi8(0x20)));
    if (need_special) {
        const __m128i lut = _mm_setr_epi8(0,0,0,0, 0,0,0,0, 0,0,0,0,
                                          (char)0xFF,(char)0xFF,(char)0x80,(char)0x80);
        p.special = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(c, 4),
                                                        _mm_set1_epi8(0x0F)));
    } else {
        p.special = _mm_setzero_si128();
    }
    return p;
}

static inline __attribute__((always_inline)) __m128i ec_shufb_pre_apply(
    __m128i a, __m128i b, const ec_shufb_pre* p, int has_special)
{
    /* Load idx once: both pshufb feeds and the blend mask derive from it. */
    const __m128i idx = p->idx;
    const __m128i blend = _mm_slli_epi16(idx, 2);
    __m128i r = _mm_blendv_epi8(_mm_shuffle_epi8(a, idx),
                                _mm_shuffle_epi8(b, idx), blend);
    if (__builtin_expect(has_special, 0)) r = _mm_or_si128(r, p->special);
    return r;
}

/* Two independent shufb calls with the same control.  A 256-bit YMM pair costs
 * more in insert/broadcast/extract than two 128-bit applies on Zen 2 and is no
 * better elsewhere, so keep both halves in XMM while sharing the control loads. */
#define EC_SHUFB_PAIR(a0, b0, a1, b1, p, out0, out1) do { \
    const __m128i _ec_idx = (p).idx; \
    const __m128i _ec_bl  = _mm_slli_epi16(_ec_idx, 2); \
    __m128i _ec_r0 = _mm_blendv_epi8(_mm_shuffle_epi8((a0), _ec_idx), \
                                     _mm_shuffle_epi8((b0), _ec_idx), _ec_bl); \
    __m128i _ec_r1 = _mm_blendv_epi8(_mm_shuffle_epi8((a1), _ec_idx), \
                                     _mm_shuffle_epi8((b1), _ec_idx), _ec_bl); \
    if (__builtin_expect(has_special, 0)) { \
        _ec_r0 = _mm_or_si128(_ec_r0, (p).special); \
        _ec_r1 = _mm_or_si128(_ec_r1, (p).special); \
    } \
    (out0) = _ec_r0; \
    (out1) = _ec_r1; \
} while (0)

/* Exact bitwise spu_selb (works for arbitrary masks). */
static inline __attribute__((always_inline)) __m128i ec_selb(
    __m128i a, __m128i b, __m128i c)
{
    return _mm_or_si128(_mm_andnot_si128(c, a), _mm_and_si128(b, c));
}

/* Exact spu_rotqby(a, b): byte rotate by (b.word0 & 0x0F). */
static inline __attribute__((always_inline)) __m128i ec_rotqby(
    __m128i a, __m128i b)
{
    const int sh = _mm_cvtsi128_si32(b) & 0x0F;
    return _mm_shuffle_epi8(a, _mm_load_si128((const __m128i*)spu__t_rot[sh]));
}

/* Immediate quadword byte rotates/shifts (host-native u128 layout). */
static inline __attribute__((always_inline)) __m128i ec_rotqbyi2(__m128i a) {
    return _mm_shuffle_epi8(a, _mm_setr_epi8(
        0x06,0x07,0x00,0x01, 0x0A,0x0B,0x04,0x05,
        0x0E,0x0F,0x08,0x09, 0x02,0x03,0x0C,0x0D));
}
static inline __attribute__((always_inline)) __m128i ec_rotqbyi4(__m128i a) {
    return _mm_shuffle_epi32(a, _MM_SHUFFLE(0, 3, 2, 1));
}
static inline __attribute__((always_inline)) __m128i ec_rotqbyi8(__m128i a) {
    return _mm_shuffle_epi32(a, _MM_SHUFFLE(1, 0, 3, 2));
}
static inline __attribute__((always_inline)) __m128i ec_rotqbyi12(__m128i a) {
    return _mm_shuffle_epi32(a, _MM_SHUFFLE(2, 1, 0, 3));
}
static inline __attribute__((always_inline)) __m128i ec_rotqmbyi_m2(__m128i a) {
    return _mm_shuffle_epi8(a, _mm_setr_epi8(
        0x02,0x03,(char)0x80,(char)0x80, 0x06,0x07,0x00,0x01,
        0x0A,0x0B,0x04,0x05, 0x0E,0x0F,0x08,0x09));
}
static inline __attribute__((always_inline)) __m128i ec_shlqbii4(__m128i a) {
    return _mm_or_si128(_mm_slli_epi32(a, 4),
                        _mm_srli_epi32(_mm_srli_si128(a, 4), 28));
}

/* Exact spu_cflts(a, 172) on an already-xfq-clamped operand. */
static inline __attribute__((always_inline)) __m128i ec_cflts172_clamped(__m128 a) {
    const __m128 v = _mm_mul_ps(a, _mm_set1_ps(2.0f));
    const __m128 ov = _mm_cmpge_ps(v, _mm_set1_ps(2147483648.0f));
    const __m128i r = _mm_cvttps_epi32(v);
    return _mm_blendv_epi8(r, _mm_set1_epi32(0x7FFFFFFF), _mm_castps_si128(ov));
}

/* LS quadword load/store with the exact spu_ls_read128/write128 masking and
 * big-endian word swap used by spu_helpers_vec.h. */
static inline __attribute__((always_inline)) __m128i ec_ls_read(
    const uint8_t* __restrict ls, uint32_t addr, __m128i bswap)
{
    const __m128i x = _mm_load_si128(
        (const __m128i*)(ls + (addr & (SPU_LS_MASK & ~0xFu))));
    return _mm_shuffle_epi8(x, bswap);
}
static inline __attribute__((always_inline)) void ec_ls_write(
    uint8_t* __restrict ls, uint32_t addr, __m128i val, __m128i bswap)
{
    _mm_store_si128((__m128i*)(ls + (addr & (SPU_LS_MASK & ~0xFu))),
                    _mm_shuffle_epi8(val, bswap));
}

static inline __attribute__((always_inline)) int ec_f8c0_run(
    spu_context* ctx, uint8_t* __restrict ls, const int has_special) {
    const __m128i bswap = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
    const __m128i zero = _mm_setzero_si128();
    const __m128i ones = _mm_set1_epi32(-1);
    /* Loop-invariant scalar words. */
    const uint32_t r3_w0  = (uint32_t)_mm_cvtsi128_si32(
        _mm_loadu_si128((const __m128i*)&ctx->gpr[3]));
    const uint32_t r8_w0  = (uint32_t)_mm_cvtsi128_si32(
        _mm_loadu_si128((const __m128i*)&ctx->gpr[8]));
    const uint32_t r33_w0 = (uint32_t)_mm_cvtsi128_si32(
        _mm_loadu_si128((const __m128i*)&ctx->gpr[33]));
    const uint32_t r42_w0 = (uint32_t)_mm_cvtsi128_si32(
        _mm_loadu_si128((const __m128i*)&ctx->gpr[42]));
    const uint32_t r45_w0 = (uint32_t)_mm_cvtsi128_si32(
        _mm_loadu_si128((const __m128i*)&ctx->gpr[45]));

    /* Loop-invariant integer vectors (r13 mask was validated by caller). */
    const __m128i r13 = _mm_loadu_si128((const __m128i*)&ctx->gpr[13]);
    const __m128i r22 = _mm_loadu_si128((const __m128i*)&ctx->gpr[22]);
    const __m128i r25 = _mm_loadu_si128((const __m128i*)&ctx->gpr[25]);
    const __m128i r29 = _mm_loadu_si128((const __m128i*)&ctx->gpr[29]);
    const __m128i r37 = _mm_loadu_si128((const __m128i*)&ctx->gpr[37]);
    const __m128i r43 = _mm_loadu_si128((const __m128i*)&ctx->gpr[43]);
    const __m128i r60 = _mm_loadu_si128((const __m128i*)&ctx->gpr[60]);

    /* Loop-invariant float operands, pre-clamped exactly as the lifted
     * spu_fa_k / spu_fma_k / spu_fcgt calls would clamp them each iteration. */
    const __m128 r5_cl  = spu__xfq(_mm_castsi128_ps(
        _mm_loadu_si128((const __m128i*)&ctx->gpr[5])));
    const __m128 r26_cl = spu__xfq(_mm_castsi128_ps(
        _mm_loadu_si128((const __m128i*)&ctx->gpr[26])));
    const __m128 r35_cl = spu__xfq(_mm_castsi128_ps(
        _mm_loadu_si128((const __m128i*)&ctx->gpr[35])));
    const __m128 r48_cl = spu__xfq(_mm_castsi128_ps(
        _mm_loadu_si128((const __m128i*)&ctx->gpr[48])));
    const __m128 r50_cl = spu__xfq(_mm_castsi128_ps(
        _mm_loadu_si128((const __m128i*)&ctx->gpr[50])));

    /* Precompute all 11 invariant shufb controls once per call (r29 is
     * also used as the control for the 4 rotated dynamic shufb calls). */
    const ec_shufb_pre p6  = ec_make_pre(_mm_loadu_si128((const __m128i*)&ctx->gpr[6]), has_special);
    const ec_shufb_pre p7  = ec_make_pre(_mm_loadu_si128((const __m128i*)&ctx->gpr[7]), has_special);
    const ec_shufb_pre p14 = ec_make_pre(_mm_loadu_si128((const __m128i*)&ctx->gpr[14]), has_special);
    const ec_shufb_pre p15 = ec_make_pre(_mm_loadu_si128((const __m128i*)&ctx->gpr[15]), has_special);
    const ec_shufb_pre p17 = ec_make_pre(_mm_loadu_si128((const __m128i*)&ctx->gpr[17]), has_special);
    const ec_shufb_pre p18 = ec_make_pre(_mm_loadu_si128((const __m128i*)&ctx->gpr[18]), has_special);
    const ec_shufb_pre p28 = ec_make_pre(_mm_loadu_si128((const __m128i*)&ctx->gpr[28]), has_special);
    const ec_shufb_pre p32 = ec_make_pre(_mm_loadu_si128((const __m128i*)&ctx->gpr[32]), has_special);
    const ec_shufb_pre p40 = ec_make_pre(_mm_loadu_si128((const __m128i*)&ctx->gpr[40]), has_special);
    const ec_shufb_pre p57 = ec_make_pre(_mm_loadu_si128((const __m128i*)&ctx->gpr[57]), has_special);
    const ec_shufb_pre p29 = ec_make_pre(r29, has_special);

    /* Precompute the invariant spu_shlqby mask from r33.word0 & 0x1F. */
    const uint32_t shl_sh = r33_w0 & 0x1Fu;
    const __m128i shlqby_mask = (shl_sh >= 16u)
        ? _mm_set1_epi8((char)0x80)
        : _mm_load_si128((const __m128i*)spu__t_shl[shl_sh]);

    /* Loop-carried GPRs. */
    __m128i r0  = _mm_loadu_si128((const __m128i*)&ctx->gpr[0]);
    __m128i r2  = _mm_loadu_si128((const __m128i*)&ctx->gpr[2]);
    __m128i r23 = _mm_loadu_si128((const __m128i*)&ctx->gpr[23]);
    __m128i r24 = _mm_loadu_si128((const __m128i*)&ctx->gpr[24]);
    __m128i r30 = _mm_loadu_si128((const __m128i*)&ctx->gpr[30]);
    __m128i r31 = _mm_loadu_si128((const __m128i*)&ctx->gpr[31]);
    __m128i r34 = _mm_loadu_si128((const __m128i*)&ctx->gpr[34]);
    __m128i r36 = _mm_loadu_si128((const __m128i*)&ctx->gpr[36]);
    __m128i r38 = _mm_loadu_si128((const __m128i*)&ctx->gpr[38]);
    __m128i r39 = _mm_loadu_si128((const __m128i*)&ctx->gpr[39]);
    __m128i r41 = _mm_loadu_si128((const __m128i*)&ctx->gpr[41]);
    __m128i r44 = _mm_loadu_si128((const __m128i*)&ctx->gpr[44]);
    __m128i r49 = _mm_loadu_si128((const __m128i*)&ctx->gpr[49]);
    __m128i r51 = _mm_loadu_si128((const __m128i*)&ctx->gpr[51]);
    __m128i r52 = _mm_loadu_si128((const __m128i*)&ctx->gpr[52]);
    __m128i r53 = _mm_loadu_si128((const __m128i*)&ctx->gpr[53]);
    __m128i r54 = _mm_loadu_si128((const __m128i*)&ctx->gpr[54]);
    __m128i r55 = _mm_loadu_si128((const __m128i*)&ctx->gpr[55]);
    __m128i r56 = _mm_loadu_si128((const __m128i*)&ctx->gpr[56]);
    __m128i r58 = _mm_loadu_si128((const __m128i*)&ctx->gpr[58]);
    __m128i r59 = _mm_loadu_si128((const __m128i*)&ctx->gpr[59]);
    __m128i r61 = _mm_loadu_si128((const __m128i*)&ctx->gpr[61]);
    __m128i r62 = _mm_loadu_si128((const __m128i*)&ctx->gpr[62]);
    __m128i r81 = _mm_loadu_si128((const __m128i*)&ctx->gpr[81]);
    __m128i r82 = _mm_loadu_si128((const __m128i*)&ctx->gpr[82]);
    __m128i r83 = _mm_loadu_si128((const __m128i*)&ctx->gpr[83]);
    __m128i r84 = _mm_loadu_si128((const __m128i*)&ctx->gpr[84]);
    __m128i r85 = _mm_loadu_si128((const __m128i*)&ctx->gpr[85]);
    __m128i r86 = _mm_loadu_si128((const __m128i*)&ctx->gpr[86]);
    __m128i r87 = _mm_loadu_si128((const __m128i*)&ctx->gpr[87]);
    __m128i r88 = _mm_loadu_si128((const __m128i*)&ctx->gpr[88]);
    __m128i r89 = _mm_loadu_si128((const __m128i*)&ctx->gpr[89]);
    __m128i r90 = _mm_loadu_si128((const __m128i*)&ctx->gpr[90]);
    __m128i r91 = _mm_loadu_si128((const __m128i*)&ctx->gpr[91]);
    __m128i r92 = _mm_loadu_si128((const __m128i*)&ctx->gpr[92]);
    __m128i r93 = _mm_loadu_si128((const __m128i*)&ctx->gpr[93]);
    __m128i r94 = _mm_loadu_si128((const __m128i*)&ctx->gpr[94]);
    __m128i r95 = _mm_loadu_si128((const __m128i*)&ctx->gpr[95]);
    __m128i r96 = _mm_loadu_si128((const __m128i*)&ctx->gpr[96]);
    __m128i r97 = _mm_loadu_si128((const __m128i*)&ctx->gpr[97]);

    /* r80 is only read as cmpeq(r80, 0) at step 3; carry that compare mask
     * (r63) instead, recomputing it from the already-advanced r41 (r41 - 32)
     * at the end of each continued iteration.  Saves one live spill vector. */
    __m128i r63 = _mm_cmpeq_epi32(
        _mm_loadu_si128((const __m128i*)&ctx->gpr[80]), zero);
    /* Temporaries written before read each iteration, but written back on exit. */
    __m128i r47, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73;

    for (;;) {
        /* 1 */  r47 = _mm_castps_si128(_mm_fnmadd_ps(
                    spu__xfq(_mm_castsi128_ps(r90)),
                    spu__xfq(_mm_castsi128_ps(r93)),
                    spu__xfq(_mm_castsi128_ps(r94))));
        /* 4 */  r64 = ec_rotqbyi8(r44);
        /* 5 */  r87 = ec_selb(r49, r53, r87);
        /* 6 */  r65 = r34;
        /* 7 */  r36 = ec_selb(r81, r23, r36);
        /* 8 */  r34 = r59;
        /* 9 */  const __m128 r51_cl = spu__xfq(_mm_castsi128_ps(r51));
                 const __m128 r30_cl = spu__xfq(_mm_castsi128_ps(r30));
                 const __m128i r80_cmp = _mm_castps_si128(
                     _mm_cmpgt_ps(r51_cl, r30_cl));
        /* 2+10 */ r66 = ec_rotqby(ec_shufb_pre_apply(r52, r44, &p29, has_special), r24);
        /* 11 */ r44 = r38;
        /* 12 */ r59 = ec_ls_read(ls,
                     (uint32_t)_mm_cvtsi128_si32(r41) + r45_w0, bswap);
        /* 13 */ r47 = _mm_castps_si128(_mm_fmadd_ps(
                     spu__xfq(_mm_castsi128_ps(r92)),
                     spu__xfq(_mm_castsi128_ps(r91)),
                     _mm_castsi128_ps(r47)));
        /* 14 */ r38 = ec_ls_read(ls,
                     (uint32_t)_mm_cvtsi128_si32(r41) + r42_w0, bswap);
        /* 15 */ const __m128 r82_cl = spu__xfq(_mm_castsi128_ps(r82));
                 const __m128 r31_old_cl = spu__xfq(_mm_castsi128_ps(r31));
                 const __m128i r52_cmp = _mm_castps_si128(
                     _mm_cmpgt_ps(r82_cl, r31_old_cl));
        /* 16+18 */ __m128i r30_new;
                 EC_SHUFB_PAIR(r58, r61, r56, r39, p32, r90, r30_new);
        /* 17 */ r67 = _mm_blendv_epi8(r51, r30, r80_cmp);
        /* 18 */ r30 = r30_new;
        /* 19 */ r31 = _mm_blendv_epi8(r82, r31, r52_cmp);
        /* 21 */ r41 = _mm_add_epi32(r41, _mm_set1_epi32(32));
        /* 22 */ r39 = ec_shufb_pre_apply(r88, r89, &p28, has_special);
        /* 23 */ const __m128 r87_cl = spu__xfq(_mm_castsi128_ps(r87));
                 const __m128i r52_cmp2 = _mm_castps_si128(
                     _mm_cmpgt_ps(r51_cl, r87_cl));
                 /* r87 is dead after step 45; keep its clamped value so the
                  * blend at step 45 is already xfq-clamped (no second clamp). */
                 r87 = _mm_castps_si128(r87_cl);
        /* 24 */ r89 = ec_shlqbii4(r59);
        /* 25 */ r88 = _mm_xor_si128(r47, r37);
        /* 26 */ r93 = ec_shufb_pre_apply(r90, r62, &p40, has_special);
        /* 27 */ r91 = _mm_slli_epi16(r38, 4);
        /* 28 */ r68 = ec_rotqbyi8(r65);
        /* 29 */ r47 = _mm_cmpeq_epi32(r94, r47);
        /* 30 */ r88 = _mm_shuffle_epi8(r88, shlqby_mask);
        /* 31 */ r90 = _mm_srli_epi32(r89, 16);
        /* 32 */ r94 = ec_ls_read(ls,
                     (uint32_t)_mm_cvtsi128_si32(r89) + r8_w0, bswap);
        /* 33 */ r47 = _mm_or_si128(r47, _mm_xor_si128(r95, ones));
        /* 34 */ r95 = ec_rotqbyi8(r89);
        /* 35 */ r92 = _mm_srli_epi32(r91, 16);
        /* 36 */ r69 = ec_rotqbyi8(r91);
        /* 37 */ r58 = _mm_blendv_epi8(r83, r84, r13);
        /* 38 */ r83 = ec_ls_read(ls,
                     (uint32_t)_mm_cvtsi128_si32(r91) + r8_w0, bswap);
        /* 39 */ r61 = _mm_blendv_epi8(r54, r55, r13);
        /* 40 */ r70 = ec_ls_read(ls,
                     (uint32_t)_mm_cvtsi128_si32(r90) + r8_w0, bswap);
        /* 41 */ const __m128 r36_cl = spu__xfq(_mm_castsi128_ps(r36));
                 const __m128i r84_cmp = _mm_castps_si128(
                     _mm_cmpgt_ps(r82_cl, r36_cl));
        /* 42 */ r54 = ec_rotqmbyi_m2(r95);
        /* 43 */ r62 = _mm_blendv_epi8(r85, r86, r13);
        /* 44 */ r30 = ec_shufb_pre_apply(r30, r39, &p7, has_special);
        /* 45 */ r39 = _mm_blendv_epi8(r87, _mm_castps_si128(r51_cl), r52_cmp2);
        /* 46 */ r47 = ec_shufb_pre_apply(r47, r88, &p32, has_special);
        /* 47 */ r36 = _mm_blendv_epi8(_mm_castps_si128(r36_cl),
                                        _mm_castps_si128(r82_cl), r84_cmp);
        /* 48 */ r52 = ec_rotqmbyi_m2(r69);
        /* 49 */ r84 = _mm_cmpeq_epi32(r93, ones);
        /* 50 */ r85 = ec_ls_read(ls,
                     (uint32_t)_mm_cvtsi128_si32(r69) + r8_w0, bswap);
        /* 51 */ r56 = _mm_castps_si128(_mm_add_ps(
                     _mm_castsi128_ps(r39), r5_cl));
        /* 52 */ r86 = ec_ls_read(ls,
                     (uint32_t)_mm_cvtsi128_si32(r95) + r8_w0, bswap);
        /* 53 */ r39 = _mm_castps_si128(_mm_add_ps(
                     _mm_castsi128_ps(r36), r5_cl));
        /* 54 */ r36 = ec_shufb_pre_apply(r84, r2, &p28, has_special);
        /* 55 */ const __m128 r67_cl = spu__xfq(_mm_castsi128_ps(r67));
                 r88 = _mm_castps_si128(_mm_cmpgt_ps(r67_cl, r50_cl));
        /* 56 */ r87 = ec_ls_read(ls,
                     (uint32_t)_mm_cvtsi128_si32(r92) + r8_w0, bswap);
        /* 57 */ const __m128 r53_cl = spu__xfq(_mm_castsi128_ps(r53));
                 r90 = _mm_castps_si128(_mm_sub_ps(
                     spu__xfq(_mm_castsi128_ps(r49)), r53_cl));
        /* 58 */ r49 = ec_ls_read(ls,
                     (uint32_t)_mm_cvtsi128_si32(r52) + r8_w0, bswap);
        /* 59 */ r92 = _mm_castps_si128(_mm_sub_ps(r51_cl, r53_cl));
        /* 60 */ r51 = ec_rotqbyi2(r91);
        /* 61 */ const __m128 r23_cl = spu__xfq(_mm_castsi128_ps(r23));
                 r91 = _mm_castps_si128(_mm_sub_ps(
                     spu__xfq(_mm_castsi128_ps(r81)), r23_cl));
        /* 62 */ r36 = ec_shufb_pre_apply(r47, r36, &p7, has_special);
        /* 63+67: ((x - 1) ^ sign) signed> 0x7FFFFFFD iff x is 0 or -1. */
        r47 = _mm_or_si128(
            _mm_cmpeq_epi32(r93, zero),
            _mm_cmpeq_epi32(r93, ones));
        /* 64 */ r52 = ec_rotqbyi2(r69);
        /* 65 */ r93 = _mm_castps_si128(_mm_sub_ps(r82_cl, r23_cl));
        /* 66 */ r23 = ec_ls_read(ls,
                     (uint32_t)_mm_cvtsi128_si32(r54) + r8_w0, bswap);
        /* 67 */ /* folded into step 63 above */
        /* 68 */ r53 = ec_rotqbyi2(r89);
        /* 69 */ r81 = _mm_andnot_si128(r22, r90);
        /* 70 */ r82 = ec_rotqbyi2(r95);
        /* 71 */ r47 = _mm_or_si128(r47, r25);
        /* 72 */ r51 = ec_ls_read(ls,
                     (uint32_t)_mm_cvtsi128_si32(r51) + r8_w0, bswap);
        /* 73 */ r84 = _mm_andnot_si128(r22, r92);
        /* 74 */ r52 = ec_ls_read(ls,
                     (uint32_t)_mm_cvtsi128_si32(r52) + r8_w0, bswap);
        /* 75 */ r36 = _mm_and_si128(r47, r36);
        /* 76 */ r47 = ec_ls_read(ls,
                     (uint32_t)_mm_cvtsi128_si32(r53) + r8_w0, bswap);
        /* 77 */ r53 = _mm_andnot_si128(r22, r91);
        /* 78 */ r82 = ec_ls_read(ls,
                     (uint32_t)_mm_cvtsi128_si32(r82) + r8_w0, bswap);
        /* 79 */ r30 = _mm_or_si128(r36, r30);
        /* 80+88 */ EC_SHUFB_PAIR(r83, r85, r87, r49, p6, r95, r69);
        /* 81 */ r36 = _mm_andnot_si128(r22, r93);
        /* 82 */ r55 = ec_shufb_pre_apply(r94, r86, &p17, has_special);
        /* 83 */ r30 = _mm_and_si128(r30, _mm_set1_epi8((char)0x80));
        /* 84+92 */ EC_SHUFB_PAIR(r83, r85, r87, r49, p15, r54, r83);
        /* 85 */ r2 = _mm_castps_si128(_mm_add_ps(
                     _mm_castsi128_ps(r84), _mm_castsi128_ps(r81)));
        /* 86 */ r94 = ec_shufb_pre_apply(r94, r86, &p14, has_special);
        /* 87 */ r30 = _mm_cmpeq_epi32(r30, zero);
        /* 89 */ r81 = _mm_and_si128(r63, r43);
        /* 90+112 */ EC_SHUFB_PAIR(r70, r23, r47, r82, p17, r84, r86);
        /* 91 */ r71 = _mm_castps_si128(_mm_add_ps(
                     _mm_castsi128_ps(r36), _mm_castsi128_ps(r53)));
        /* 93 */ r30 = _mm_andnot_si128(r81, r30);
        /* 94+128 */ __m128i r97_new;
                  EC_SHUFB_PAIR(r94, r95, r55, r54, p18, r81, r97_new);
        /* 95 */ r87 = _mm_and_si128(r97, r96);
        /* 96+106 */ EC_SHUFB_PAIR(r70, r23, r47, r82, p14, r23, r70);
        /* 97 */ r36 = _mm_and_si128(r30, _mm_set1_epi32(8));
        /* 98 */ r96 = ec_shufb_pre_apply(r51, r52, &p6, has_special);
        /* 99 */ const __m128 r31_cl = spu__xfq(_mm_castsi128_ps(r31));
                 r89 = _mm_castps_si128(_mm_cmpgt_ps(r31_cl, r48_cl));
        /* 100 */ r85 = ec_shufb_pre_apply(r51, r52, &p15, has_special);
        /* 101 */ r30 = _mm_add_epi32(r36, r24);
        /* 102 */ r49 = ec_rotqbyi4(r36);
        /* 103 */ r52 = ec_cflts172_clamped(r31_cl);
        /* 104 */ r51 = ec_rotqbyi8(r36);
        /* 105 */ r97 = ec_cflts172_clamped(
                      spu__xfq(_mm_castsi128_ps(r56)));
        /* 107 */ r72 = ec_cflts172_clamped(
                      spu__xfq(_mm_castsi128_ps(r39)));
        /* 108 */ r73 = ec_rotqby(r29, r30);
        /* 109 */ r31 = _mm_add_epi32(r49, r30);
        /* 110 */ r36 = ec_rotqbyi12(r36);
        /* 111 */ r67 = ec_cflts172_clamped(r67_cl);
        /* 113 */ r47 = _mm_add_epi32(r51, r31);
        /* 114 */ r49 = ec_shufb_pre_apply(r95, r94, &p57, has_special);
        /* 115 */ r53 = _mm_blendv_epi8(r69, r23, r13);
        /* 116 */ r64 = ec_rotqby(ec_shufb_pre_apply(r66, r64, &p29, has_special), r30);
        /* 117 */ r51 = _mm_blendv_epi8(r96, r70, r13);
        /* 119 */ r71 = _mm_castps_si128(_mm_add_ps(
                      _mm_castsi128_ps(r71), _mm_castsi128_ps(r2)));
        /* 120+122 */ EC_SHUFB_PAIR(r23, r69, r70, r96, p18, r23, r82);
        /* 121 */ r95 = _mm_and_si128(r97, r60);
        /* 123 */ r96 = _mm_and_si128(r72, r60);
        /* 124 */ r69 = ec_rotqby(r29, r47);
        /* 125 */ r95 = _mm_sub_epi32(r67, r95);
        /* 118+126 */ r65 = ec_rotqby(ec_shufb_pre_apply(r64, r65, &p29, has_special), r31);
        /* 127 */ r52 = _mm_sub_epi32(r52, r96);
        /* 128 */ r97 = r97_new;
        /* 129 */ r2 = _mm_and_si128(r87, r0);
        /* 130+132 */ EC_SHUFB_PAIR(r84, r83, r86, r85, p18, r96, r0);
        /* 131 */ r95 = _mm_and_si128(r95, r52);
        /* 133 */ r94 = _mm_castps_si128(_mm_fmadd_ps(
                      _mm_castsi128_ps(r71), r26_cl, r35_cl));
        /* 134 */ r52 = ec_rotqby(ec_shufb_pre_apply(r65, r68, &p29, has_special), r47);
        /* 135 */ r87 = _mm_castps_si128(_mm_cmpgt_ps(
                      spu__xfq(_mm_castsi128_ps(r53)),
                      spu__xfq(_mm_castsi128_ps(r49))));
        /* 136 */ ec_ls_write(ls,
                      (uint32_t)_mm_cvtsi128_si32(r24) + r3_w0, r66, bswap);
        /* 137 */ r24 = _mm_add_epi32(r47, r36);
        /* 138 */ ec_ls_write(ls,
                      (uint32_t)_mm_cvtsi128_si32(r30) + r3_w0, r64, bswap);
        /* 139 */ r36 = _mm_castps_si128(_mm_cmpgt_ps(
                      spu__xfq(_mm_castsi128_ps(r23)),
                      spu__xfq(_mm_castsi128_ps(r81))));
        /* 140 */ ec_ls_write(ls,
                      (uint32_t)_mm_cvtsi128_si32(r31) + r3_w0, r65, bswap);
        /* 141 */ r30 = _mm_blendv_epi8(r53, r49, r87);
        /* 142 */ ec_ls_write(ls,
                      (uint32_t)_mm_cvtsi128_si32(r47) + r3_w0, r52, bswap);
        /* 143 */ r31 = _mm_blendv_epi8(r23, r81, r36);
        /* 144 */ if (__builtin_expect(_mm_cvtsi128_si32(r63) != 0, 0)) break;
        r63 = _mm_cmpeq_epi32(_mm_add_epi32(r41, _mm_set1_epi32(-32)), zero);
        /* Prefetch the next iteration's r41-based loads (r41 already advanced). */
        _mm_prefetch((const char*)(ls + (((uint32_t)_mm_cvtsi128_si32(r41) + r45_w0)
                                        & (SPU_LS_MASK & ~0xFu))), _MM_HINT_T0);
        _mm_prefetch((const char*)(ls + (((uint32_t)_mm_cvtsi128_si32(r41) + r42_w0)
                                        & (SPU_LS_MASK & ~0xFu))), _MM_HINT_T0);
    }

    /* Exact writeback of every GPR modified by the lifted loop. */
    _mm_storeu_si128((__m128i*)&ctx->gpr[0],  r0);
    _mm_storeu_si128((__m128i*)&ctx->gpr[2],  r2);
    _mm_storeu_si128((__m128i*)&ctx->gpr[23], r23);
    _mm_storeu_si128((__m128i*)&ctx->gpr[24], r24);
    _mm_storeu_si128((__m128i*)&ctx->gpr[30], r30);
    _mm_storeu_si128((__m128i*)&ctx->gpr[31], r31);
    _mm_storeu_si128((__m128i*)&ctx->gpr[34], r34);
    _mm_storeu_si128((__m128i*)&ctx->gpr[36], r36);
    _mm_storeu_si128((__m128i*)&ctx->gpr[38], r38);
    _mm_storeu_si128((__m128i*)&ctx->gpr[39], r39);
    _mm_storeu_si128((__m128i*)&ctx->gpr[41], r41);
    _mm_storeu_si128((__m128i*)&ctx->gpr[44], r44);
    _mm_storeu_si128((__m128i*)&ctx->gpr[47], r47);
    _mm_storeu_si128((__m128i*)&ctx->gpr[49], r49);
    _mm_storeu_si128((__m128i*)&ctx->gpr[51], r51);
    _mm_storeu_si128((__m128i*)&ctx->gpr[52], r52);
    _mm_storeu_si128((__m128i*)&ctx->gpr[53], r53);
    _mm_storeu_si128((__m128i*)&ctx->gpr[54], r54);
    _mm_storeu_si128((__m128i*)&ctx->gpr[55], r55);
    _mm_storeu_si128((__m128i*)&ctx->gpr[56], r56);
    _mm_storeu_si128((__m128i*)&ctx->gpr[58], r58);
    _mm_storeu_si128((__m128i*)&ctx->gpr[59], r59);
    _mm_storeu_si128((__m128i*)&ctx->gpr[61], r61);
    _mm_storeu_si128((__m128i*)&ctx->gpr[62], r62);
    _mm_storeu_si128((__m128i*)&ctx->gpr[63], r63);
    _mm_storeu_si128((__m128i*)&ctx->gpr[64], r64);
    _mm_storeu_si128((__m128i*)&ctx->gpr[65], r65);
    _mm_storeu_si128((__m128i*)&ctx->gpr[66], r66);
    _mm_storeu_si128((__m128i*)&ctx->gpr[67], r67);
    _mm_storeu_si128((__m128i*)&ctx->gpr[68], r68);
    _mm_storeu_si128((__m128i*)&ctx->gpr[69], r69);
    _mm_storeu_si128((__m128i*)&ctx->gpr[70], r70);
    _mm_storeu_si128((__m128i*)&ctx->gpr[71], r71);
    _mm_storeu_si128((__m128i*)&ctx->gpr[72], r72);
    _mm_storeu_si128((__m128i*)&ctx->gpr[73], r73);
    _mm_storeu_si128((__m128i*)&ctx->gpr[80],
                     _mm_add_epi32(r41, _mm_set1_epi32(-32)));
    _mm_storeu_si128((__m128i*)&ctx->gpr[81], r81);
    _mm_storeu_si128((__m128i*)&ctx->gpr[82], r82);
    _mm_storeu_si128((__m128i*)&ctx->gpr[83], r83);
    _mm_storeu_si128((__m128i*)&ctx->gpr[84], r84);
    _mm_storeu_si128((__m128i*)&ctx->gpr[85], r85);
    _mm_storeu_si128((__m128i*)&ctx->gpr[86], r86);
    _mm_storeu_si128((__m128i*)&ctx->gpr[87], r87);
    _mm_storeu_si128((__m128i*)&ctx->gpr[88], r88);
    _mm_storeu_si128((__m128i*)&ctx->gpr[89], r89);
    _mm_storeu_si128((__m128i*)&ctx->gpr[90], r90);
    _mm_storeu_si128((__m128i*)&ctx->gpr[91], r91);
    _mm_storeu_si128((__m128i*)&ctx->gpr[92], r92);
    _mm_storeu_si128((__m128i*)&ctx->gpr[93], r93);
    _mm_storeu_si128((__m128i*)&ctx->gpr[94], r94);
    _mm_storeu_si128((__m128i*)&ctx->gpr[95], r95);
    _mm_storeu_si128((__m128i*)&ctx->gpr[96], r96);
    _mm_storeu_si128((__m128i*)&ctx->gpr[97], r97);
    return 1;
}

static __attribute__((noinline)) int spu_nk_eC2C0_F8C0(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    const __m128i zero = _mm_setzero_si128();
    const __m128i r13 = _mm_loadu_si128((const __m128i*)&ctx->gpr[13]);
    if (__builtin_expect(_mm_movemask_epi8(_mm_xor_si128(
            r13, _mm_cmpeq_epi8(r13, zero))) != 0xFFFF, 0)) return 0;
    /* Constant-fold the has_special branch out of the hot loop: every shufb
     * control is loop-invariant, so the two versions differ only by the rare
     * special-byte OR.  Clang does not unswitch this automatically. */
    const __m128i r29 = _mm_loadu_si128((const __m128i*)&ctx->gpr[29]);
    /* Bit 7 of any control byte selects an SPU shufb special byte.
     * OR the controls first, then extract one movemask instead of ten
     * movemask + scalar OR pairs. */
    const __m128i sp0 = _mm_or_si128(
        _mm_or_si128(_mm_loadu_si128((const __m128i*)&ctx->gpr[6]),
                     _mm_loadu_si128((const __m128i*)&ctx->gpr[7])),
        _mm_or_si128(_mm_loadu_si128((const __m128i*)&ctx->gpr[14]),
                     _mm_loadu_si128((const __m128i*)&ctx->gpr[15])));
    const __m128i sp1 = _mm_or_si128(
        _mm_or_si128(_mm_loadu_si128((const __m128i*)&ctx->gpr[17]),
                     _mm_loadu_si128((const __m128i*)&ctx->gpr[18])),
        _mm_or_si128(_mm_loadu_si128((const __m128i*)&ctx->gpr[28]),
                     _mm_loadu_si128((const __m128i*)&ctx->gpr[32])));
    const __m128i sp2 = _mm_or_si128(
        _mm_or_si128(_mm_loadu_si128((const __m128i*)&ctx->gpr[40]),
                     _mm_loadu_si128((const __m128i*)&ctx->gpr[57])),
        r29);
    const int has_special = _mm_movemask_epi8(
        _mm_or_si128(_mm_or_si128(sp0, sp1), sp2)) != 0;
    /* Instantiate the constant-folded no-special and rare-special loops
     * explicitly so neither compiler relies on loop unswitching. */
    if (__builtin_expect(!has_special, 1))
        return ec_f8c0_run(ctx, ls, 0);
    return ec_f8c0_run(ctx, ls, 1);
}

#else /* !(__SSE4_1__ && __FMA__ && SPU__FSIMD) */
static inline int spu_nk_eC2C0_F8C0(spu_context* ctx) { (void)ctx; return 0; }
#endif

#endif /* PS3RECOMP_SPU_EC2C0_VM_H */
