/*
 * spu_e9D68_vm.h — Native SSE4.1/AVX2/FMA accelerators for e9D68 (Sony Edge-Anim SPU).
 *
 * Replaces the hottest Edge-Anim kernels & bytecode dispatcher in jobmod_6cbbde2f1bfc_e9D68:
 *   1. spu_nk_e9D68_80B8 (0x80B8 -> 0x8180): 4x4 SoA matrix * 3x4 parent transform
 *   2. spu_nk_e9D68_8248 (0x8248 -> 0x8340): 4x4 SoA * 3x4 joint * 3x4 parent + transpose
 *   3. spu_nk_e9D68_9C18 (0x9C18 -> 0x9D40): Local-to-world skeleton hierarchy FK walk
 *   4. spu_nk_e9D68_C7A0 (0xC7A0 -> 0xC880): 4-lane cubic spline curve evaluator & blend
 *   5. spu_nk_e9D68_D674 (0xD674)          : Native bytecode dispatcher + super-dispatch loop
 *   6. spu_nk_e9D68_7CC0 (0x7CC0 -> 0x7D00): Joint bitmask scan & table pack (35.4M PGO!)
 *   7. spu_nk_e9D68_6598 (0x6598 -> 0x6600): Op  8 — 128B-stride LS copy (4.8M PGO, AVX2!)
 *   8. spu_nk_e9D68_D170 (0xD170 -> 0xD200): Op 10 — masked 128B-stride copy (1.8M PGO)
 *   9. spu_nk_e9D68_7F18 (0x7F18 -> 0x7F80): Op 37 — clz-skip masked 64B reverse copy (1.6M PGO)
 *  10. spu_nk_e9D68_D068 (0xD068 -> 0xD0C0): Op 45 — 2-joint gather & interleave (1.8M PGO)
 *  11. spu_nk_e9D68_5948 (0x5948 -> 0x59C0): Op 22 — packed vec/scale decompress (3.1M PGO)
 *  12. spu_nk_e9D68_5DE8 (0x5DE8 -> 0x5E80): Op 24 — quantized quat decompress (5.9M PGO)
 *  13. spu_nk_e9D68_9978 (0x9978 -> 0x9A40): Op 16 — 4-lane quat SLERP / blend (4.9M PGO)
 *
 * Cross-vendor SIMD optimizations (AMD, Intel, NVIDIA/any x86-64):
 *   - Direct __m128i shufb/fi/frsqest helpers (zero u128 marshaling, zero vpgatherdd penalty,
 *     exact fused/unfused match to spu_fi across SSE4.1+FMA and AVX2+FMA configs)
 *   - Compile-time constant SSSE3/SSE4.1 byte-shuffles, unpacks, and raw-BE operations
 *     replace dynamic spu_shufb calls and redundant bswaps in 7CC0, D068, 5948, and 5DE8
 *   - 2-wide __m256 AVX2 matrix/joint/quat batching in 80B8, 8248, 9C18, and 5DE8
 *     (guarded by #ifdef __AVX2__), with unrolled SSE4.1 loops and LS prefetching
 *   - O(1) SIMD duplicate-offset & all-0xF fast paths in D170, branchless gbb/shift in 7F18,
 *     exit-only state materialization & precomputed masks in 7CC0
 *   - Hot-path layout & PGO-ordered dispatch in D674
 *   - Atomic guards: every `return 0` leaves LS, GPRs, PC, and steps completely untouched
 *
 * 100% cross-vendor portable (SSE4.1 + FMA3, optional AVX2 guarded by #ifdef __AVX2__).
 * 100.000% bit-exact with lifted e9D68 under live SPU MXCSR (FZ+DAZ+RTZ).
 */
#ifndef PS3RECOMP_SPU_E9D68_VM_H
#define PS3RECOMP_SPU_E9D68_VM_H

#include "spu_context.h"
#include "spu_helpers.h"
#include "spu_helpers_vec.h"
#include <string.h>

#if defined(__SSE4_1__) && defined(__FMA__)
#include <immintrin.h>

static inline __attribute__((always_inline)) __m128i e9_bswap_mask(void) {
    return _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
}

/* Load 16-byte big-endian SPU LS quadword into __m128 (lane 0 = SPU w0 ... lane 3 = SPU w3),
 * with SPU extended-range float clamp (spu__xfq) applied once on load. */
static inline __attribute__((always_inline)) __m128 e9_ls_ld_f(const uint8_t* __restrict ls, uint32_t addr) {
    __m128i raw = _mm_load_si128((const __m128i*)(ls + (addr & 0x3FFF0u)));
    return spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(raw, e9_bswap_mask())));
}

/* Unmasked variant for already bounds-checked aligned pointers. */
static inline __attribute__((always_inline)) __m128 e9_ptr_ld_f(const uint8_t* __restrict p) {
    __m128i raw = _mm_load_si128((const __m128i*)p);
    return spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(raw, e9_bswap_mask())));
}

/* Convert raw big-endian 32-bit lanes to SPU float lanes (bswap + xfq).
 * Both ops are per-32-bit-lane, so this commutes with 4x4 transposes. */
static inline __attribute__((always_inline)) __m128 e9_bswap_xfq_ps(__m128 raw_bits) {
    return spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(_mm_castps_si128(raw_bits), e9_bswap_mask())));
}

/* Raw 16-byte big-endian SPU LS load without float clamping (for bit-copy / integer). */
static inline __attribute__((always_inline)) __m128i e9_ls_ld_i(const uint8_t* __restrict ls, uint32_t addr) {
    __m128i raw = _mm_load_si128((const __m128i*)(ls + (addr & 0x3FFF0u)));
    return _mm_shuffle_epi8(raw, e9_bswap_mask());
}

/* Raw 16-byte LS quadword load (stays in big-endian byte order for pure bit copies). */
static inline __attribute__((always_inline)) __m128i e9_ls_ld_raw(const uint8_t* __restrict ls, uint32_t addr) {
    return _mm_load_si128((const __m128i*)(ls + (addr & 0x3FFF0u)));
}

/* Load a single big-endian uint32 from LS (word 0 of aligned quadword). */
static inline __attribute__((always_inline)) uint32_t e9_ls_ld_be32(const uint8_t* __restrict ls, uint32_t addr) {
    uint32_t v;
    memcpy(&v, ls + (addr & 0x3FFF0u), 4);
    return __builtin_bswap32(v);
}

/* Unmasked variant for callers that already applied the 0x3FFF0 mask. */
static inline __attribute__((always_inline)) uint32_t e9_ptr_ld_be32(const uint8_t* __restrict p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return __builtin_bswap32(v);
}

/* Store __m128 into 16-byte big-endian SPU LS quadword. */
static inline __attribute__((always_inline)) void e9_ls_st_f(uint8_t* __restrict ls, uint32_t addr, __m128 v) {
    __m128i be = _mm_shuffle_epi8(_mm_castps_si128(v), e9_bswap_mask());
    _mm_store_si128((__m128i*)(ls + (addr & 0x3FFF0u)), be);
}

static inline __attribute__((always_inline)) void e9_ptr_st_f(uint8_t* __restrict p, __m128 v) {
    __m128i be = _mm_shuffle_epi8(_mm_castps_si128(v), e9_bswap_mask());
    _mm_store_si128((__m128i*)p, be);
}

static inline __attribute__((always_inline)) void e9_ls_st_i(uint8_t* __restrict ls, uint32_t addr, __m128i v) {
    _mm_store_si128((__m128i*)(ls + (addr & 0x3FFF0u)), _mm_shuffle_epi8(v, e9_bswap_mask()));
}

static inline __attribute__((always_inline)) void e9_ls_st_raw(uint8_t* __restrict ls, uint32_t addr, __m128i v) {
    _mm_store_si128((__m128i*)(ls + (addr & 0x3FFF0u)), v);
}

/* Exact 4x4 float transpose matching e9D68's 0xE490 / 0xE500 / fsmbi(0xFF) sequence:
 *   r0 = {a0, b0, c0, d0}, r1 = {a1, b1, c1, d1}, r2 = {a2, b2, c2, d2}, r3 = {a3, b3, c3, d3} */
static inline __attribute__((always_inline)) void e9_transpose4(
    __m128 a, __m128 b, __m128 c, __m128 d,
    __m128* o0, __m128* o1, __m128* o2, __m128* o3)
{
    __m128 t0 = _mm_unpacklo_ps(a, b); /* a0, b0, a1, b1 */
    __m128 t1 = _mm_unpackhi_ps(a, b); /* a2, b2, a3, b3 */
    __m128 t2 = _mm_unpacklo_ps(c, d); /* c0, d0, c1, d1 */
    __m128 t3 = _mm_unpackhi_ps(c, d); /* c2, d2, c3, d3 */
    *o0 = _mm_movelh_ps(t0, t2);       /* a0, b0, c0, d0 */
    *o1 = _mm_movehl_ps(t2, t0);       /* a1, b1, c1, d1 */
    *o2 = _mm_movelh_ps(t1, t3);       /* a2, b2, c2, d2 */
    *o3 = _mm_movehl_ps(t3, t1);       /* a3, b3, c3, d3 */
}

/* 3-row transpose when row 3 (w lane) is unused — saves movhlps + downstream bswap/xfq. */
static inline __attribute__((always_inline)) void e9_transpose4_3(
    __m128 a, __m128 b, __m128 c, __m128 d,
    __m128* o0, __m128* o1, __m128* o2)
{
    __m128 t0 = _mm_unpacklo_ps(a, b);
    __m128 t1 = _mm_unpackhi_ps(a, b);
    __m128 t2 = _mm_unpacklo_ps(c, d);
    __m128 t3 = _mm_unpackhi_ps(c, d);
    *o0 = _mm_movelh_ps(t0, t2);
    *o1 = _mm_movehl_ps(t2, t0);
    *o2 = _mm_movelh_ps(t1, t3);
}

#ifdef __AVX2__
static inline __attribute__((always_inline)) __m256i e9_bswap_mask256(void) {
    return _mm256_setr_epi8(
        3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
        3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
}

static inline __attribute__((always_inline)) __m256 e9_xfq256(__m256 v) {
#if defined(SPU_XFLOAT_RUNTIME)
    __m256i x = _mm256_castps_si256(v);
    x = _mm256_min_epu32(x, _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)&g_spu_xflim[0])));
    x = _mm256_min_epi32(x, _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)&g_spu_xflim[4])));
    return _mm256_castsi256_ps(x);
#else
    __m256i x = _mm256_castps_si256(v);
    x = _mm256_min_epu32(x, _mm256_set1_epi32((int)0xFF7FFFFFu));
    x = _mm256_min_epi32(x, _mm256_set1_epi32(0x7F7FFFFF));
    return _mm256_castsi256_ps(x);
#endif
}

static inline __attribute__((always_inline)) __m256 e9_bcast128_ps(__m128 v) {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(v), v, 1);
}

static inline __attribute__((always_inline)) __m256 e9_pair_ps(__m128 lo, __m128 hi) {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

static inline __attribute__((always_inline)) __m256 e9_ld_pair_f(const uint8_t* __restrict p0, const uint8_t* __restrict p1) {
    __m128i lo = _mm_load_si128((const __m128i*)p0);
    __m128i hi = _mm_load_si128((const __m128i*)p1);
    __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    return e9_xfq256(_mm256_castsi256_ps(_mm256_shuffle_epi8(v, e9_bswap_mask256())));
}

/* Load 32 contiguous raw bytes as two big-endian quadwords with one 256-bit
 * bswap+xfq (used when two adjacent 16-byte LS records can be fetched as a pair). */
static inline __attribute__((always_inline)) __m256 e9_ptr_ld_f256(const uint8_t* __restrict p) {
    __m256i raw = _mm256_loadu_si256((const __m256i*)p);
    return e9_xfq256(_mm256_castsi256_ps(_mm256_shuffle_epi8(raw, e9_bswap_mask256())));
}

/* Load two consecutive 64-byte LS records at p (128 contiguous bytes) as four
 * {record0.qN, record1.qN} YMM pairs using four 256-bit loads + lane permutes,
 * instead of eight 128-bit loads + inserts.  p is 16-byte aligned. */
static inline __attribute__((always_inline)) void e9_ld_2x64_f(
    const uint8_t* __restrict p, __m256i bs,
    __m256* q0, __m256* q1, __m256* q2, __m256* q3)
{
    const __m256i a0 = _mm256_loadu_si256((const __m256i*)(p + 0u));
    const __m256i a1 = _mm256_loadu_si256((const __m256i*)(p + 32u));
    const __m256i b0 = _mm256_loadu_si256((const __m256i*)(p + 64u));
    const __m256i b1 = _mm256_loadu_si256((const __m256i*)(p + 96u));
    const __m256i r0 = _mm256_permute2x128_si256(a0, b0, 0x20);
    const __m256i r1 = _mm256_permute2x128_si256(a0, b0, 0x31);
    const __m256i r2 = _mm256_permute2x128_si256(a1, b1, 0x20);
    const __m256i r3 = _mm256_permute2x128_si256(a1, b1, 0x31);
    *q0 = e9_xfq256(_mm256_castsi256_ps(_mm256_shuffle_epi8(r0, bs)));
    *q1 = e9_xfq256(_mm256_castsi256_ps(_mm256_shuffle_epi8(r1, bs)));
    *q2 = e9_xfq256(_mm256_castsi256_ps(_mm256_shuffle_epi8(r2, bs)));
    *q3 = e9_xfq256(_mm256_castsi256_ps(_mm256_shuffle_epi8(r3, bs)));
}

/* Load two consecutive 48-byte LS records at p (96 contiguous bytes) as three
 * {record0.qN, record1.qN} YMM pairs with three 256-bit loads + lane permutes. */
static inline __attribute__((always_inline)) void e9_ld_2x48_f(
    const uint8_t* __restrict p, __m256i bs,
    __m256* q0, __m256* q1, __m256* q2)
{
    const __m256i a = _mm256_loadu_si256((const __m256i*)(p + 0u));  /* r0.q0 | r0.q1 */
    const __m256i b = _mm256_loadu_si256((const __m256i*)(p + 32u)); /* r0.q2 | r1.q0 */
    const __m256i c = _mm256_loadu_si256((const __m256i*)(p + 64u)); /* r1.q1 | r1.q2 */
    const __m256i r0 = _mm256_permute2x128_si256(a, b, 0x30); /* r0.q0 | r1.q0 */
    const __m256i r1 = _mm256_permute2x128_si256(a, c, 0x21); /* r0.q1 | r1.q1 */
    const __m256i r2 = _mm256_permute2x128_si256(b, c, 0x30); /* r0.q2 | r1.q2 */
    *q0 = e9_xfq256(_mm256_castsi256_ps(_mm256_shuffle_epi8(r0, bs)));
    *q1 = e9_xfq256(_mm256_castsi256_ps(_mm256_shuffle_epi8(r1, bs)));
    *q2 = e9_xfq256(_mm256_castsi256_ps(_mm256_shuffle_epi8(r2, bs)));
}

static inline __attribute__((always_inline)) void e9_st_pair_f(uint8_t* __restrict p0, uint8_t* __restrict p1, __m256 v) {
    __m256i be = _mm256_shuffle_epi8(_mm256_castps_si256(v), e9_bswap_mask256());
    _mm_store_si128((__m128i*)p0, _mm256_castsi256_si128(be));
    _mm_store_si128((__m128i*)p1, _mm256_extracti128_si256(be, 1));
}

static inline __attribute__((always_inline)) void e9_transpose4_256(
    __m256 a, __m256 b, __m256 c, __m256 d,
    __m256* o0, __m256* o1, __m256* o2, __m256* o3)
{
    __m256 t0 = _mm256_unpacklo_ps(a, b);
    __m256 t1 = _mm256_unpackhi_ps(a, b);
    __m256 t2 = _mm256_unpacklo_ps(c, d);
    __m256 t3 = _mm256_unpackhi_ps(c, d);
    *o0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    *o1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    *o2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    *o3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
}
#endif

static inline __attribute__((always_inline)) uint32_t e9_rotl32(uint32_t v, unsigned s) {
    return (v << s) | (v >> (32u - s));
}

static inline __attribute__((always_inline)) __m128i e9_u128_ld(u128 v) {
    __m128i x;
    memcpy(&x, &v, 16);
    return x;
}

static inline __attribute__((always_inline)) u128 e9_u128_st(__m128i x) {
    u128 v;
    memcpy(&v, &x, 16);
    return v;
}

/* Direct __m128i SPU shufb (host-LE word order, identical to spu_shufb). */
static inline __attribute__((always_inline)) __m128i e9_shufb_m(__m128i a, __m128i b, __m128i c) {
    const __m128i idx = _mm_xor_si128(c, _mm_set1_epi8(0x03));
    __m128i r = _mm_blendv_epi8(_mm_shuffle_epi8(a, idx), _mm_shuffle_epi8(b, idx), _mm_slli_epi16(c, 3));
    const __m128i lut = _mm_setr_epi8(0,0,0,0, 0,0,0,0, 0,0,0,0, (char)0xFF,(char)0xFF,(char)0x80,(char)0x80);
    return _mm_or_si128(r, _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(c, 4), _mm_set1_epi8(0x0F))));
}

/* Direct __m128i SPU shufb operating purely in raw big-endian byte order (no ^3 XOR). */
static inline __attribute__((always_inline)) __m128i e9_shufb_be_m(__m128i a_be, __m128i b_be, __m128i c_be) {
    __m128i r = _mm_blendv_epi8(_mm_shuffle_epi8(a_be, c_be), _mm_shuffle_epi8(b_be, c_be), _mm_slli_epi16(c_be, 3));
    const __m128i lut = _mm_setr_epi8(0,0,0,0, 0,0,0,0, 0,0,0,0, (char)0xFF,(char)0xFF,(char)0x80,(char)0x80);
    return _mm_or_si128(r, _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(c_be, 4), _mm_set1_epi8(0x0F))));
}

static inline __attribute__((always_inline)) __m128i e9_selb_v(__m128i a, __m128i b, __m128i m) {
    return _mm_or_si128(_mm_and_si128(b, m), _mm_andnot_si128(m, a));
}

static inline __attribute__((always_inline)) __m128i e9_frsqest_m(__m128i a) {
    /* Exponent/rexp are pure SIMD; only the 64-entry fraction LUT gather stays scalar. */
    const __m128i ex = _mm_and_si128(_mm_srli_epi32(a, 23), _mm_set1_epi32(0xFF));
    __m128i rexp = _mm_sub_epi32(_mm_set1_epi32(190),
                                 _mm_srli_epi32(_mm_add_epi32(ex, _mm_set1_epi32(1)), 1));
    rexp = _mm_blendv_epi8(rexp, _mm_set1_epi32(0xFF),
                           _mm_cmpeq_epi32(ex, _mm_setzero_si128()));
    const uint32_t w0 = (uint32_t)_mm_cvtsi128_si32(a);
    const uint32_t w1 = (uint32_t)_mm_extract_epi32(a, 1);
    const uint32_t w2 = (uint32_t)_mm_extract_epi32(a, 2);
    const uint32_t w3 = (uint32_t)_mm_extract_epi32(a, 3);
    const __m128i fr = _mm_setr_epi32(
        (int)(spu_frsqest_fraction_lut[(w0 >> 18) & 0x3Fu] & 0x7FFFFFu),
        (int)(spu_frsqest_fraction_lut[(w1 >> 18) & 0x3Fu] & 0x7FFFFFu),
        (int)(spu_frsqest_fraction_lut[(w2 >> 18) & 0x3Fu] & 0x7FFFFFu),
        (int)(spu_frsqest_fraction_lut[(w3 >> 18) & 0x3Fu] & 0x7FFFFFu));
    return _mm_or_si128(_mm_slli_epi32(rexp, 23), fr);
}

static __attribute__((noinline)) __m128i e9_fi_m_slow(__m128i A, __m128i B) {
    return e9_u128_ld(spu_fi(e9_u128_st(A), e9_u128_st(B)));
}

/* Direct __m128i spu_fi matching spu_fi / unfused spu__v_fi bit-for-bit across all 4 MXCSR modes.
 * Fixes stale fused _mm_fnmadd_ps path (left over after b61fdda unfused spu__v_fi), folds
 * pow2(exp-13) * (1/524288) -> pow2(exp-32) for exp in [33, 244] (bit-exact, zero rounding),
 * and outlines rare-exp fallback so 5DE8/9978 drop spu_fi calls and spills. */
static inline __attribute__((always_inline)) __m128i e9_fi_m(__m128i A, __m128i B) {
    const __m128i e = _mm_and_si128(_mm_srli_epi32(B, 23), _mm_set1_epi32(0xFF));
    const __m128i bad = _mm_or_si128(_mm_cmplt_epi32(e, _mm_set1_epi32(33)),
                                     _mm_cmpgt_epi32(e, _mm_set1_epi32(244)));
    if (__builtin_expect(_mm_movemask_ps(_mm_castsi128_ps(bad)) != 0, 0)) {
        return e9_fi_m_slow(A, B);
    }
    const __m128 base = _mm_castsi128_ps(_mm_and_si128(B, _mm_set1_epi32((int)0xFFFFFC00u)));
    const __m128 p2   = _mm_castsi128_ps(_mm_slli_epi32(_mm_sub_epi32(e, _mm_set1_epi32(32)), 23));
    __m128 step = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(B, _mm_set1_epi32(0x3FF))), p2);
    step = _mm_xor_ps(step, _mm_and_ps(_mm_cmplt_ps(base, _mm_setzero_ps()),
                                       _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u))));
    const __m128 y = _mm_cvtepi32_ps(_mm_and_si128(A, _mm_set1_epi32(0x7FFFF)));
    __m128 prod = _mm_mul_ps(step, y);
#if defined(__GNUC__)
    /* Keep the signed product opaque: prevents both FMA contraction and clang folding
     * the step sign-flip into the subtract (rounding-sensitive under directed MXCSR). */
    __asm__("" : "+x"(prod));
#endif
    return _mm_castps_si128(_mm_sub_ps(base, prod));
}

/* Fast unfused spu_fi specialized for outputs of spu_frsqest: sign bit is always 0
 * (base >= 0.0f) and exponent is strictly in [62, 189] or 0xFF (when input exp == 0). */
static inline __attribute__((always_inline)) __m128i e9_fi_from_frsqest(__m128i A, __m128i B) {
    const __m128i e = _mm_srli_epi32(B, 23);
    if (__builtin_expect(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(e, _mm_set1_epi32(0xFF)))) != 0, 0)) {
        return e9_fi_m_slow(A, B);
    }
    const __m128 base = _mm_castsi128_ps(_mm_and_si128(B, _mm_set1_epi32((int)0xFFFFFC00u)));
    const __m128 p2   = _mm_castsi128_ps(_mm_slli_epi32(_mm_sub_epi32(e, _mm_set1_epi32(32)), 23));
    const __m128 step = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(B, _mm_set1_epi32(0x3FF))), p2);
    const __m128 y    = _mm_cvtepi32_ps(_mm_and_si128(A, _mm_set1_epi32(0x7FFFF)));
    __m128 prod = _mm_mul_ps(step, y);
#if defined(__GNUC__)
    __asm__("" : "+x"(prod));
#endif
    return _mm_castps_si128(_mm_sub_ps(base, prod));
}

#ifdef __AVX2__
/* Branchless 8-lane pure-YMM spu_frsqest fraction LUT (zero GPR crossings / pinsrd).
 * Clang's memory-folded broadcasts make the 4-table even-lookup + 3 deltas cheaper;
 * GCC rematerializes each scalar delta broadcast (3 uops each), so the 8-table full
 * lookup (7 blends, no corrections/constant broadcasts) is faster there.  Both
 * produce the identical 64-entry table. */
static inline __attribute__((always_inline)) __m256i e9_frsqest_lut8(__m256i idx) {
#if defined(__clang__)
    static const __attribute__((aligned(32))) uint32_t k_even[32] = {
        0x350160, 0x2F993D, 0x2AA523, 0x26190D, 0x21E4F9, 0x1E00E9, 0x1A5CD9, 0x16F8CB,
        0x13CCC0, 0x10CCB3, 0x0E00AA, 0x0B58A1, 0x08D498, 0x067491, 0x043089, 0x020C83,
        0x7FFDF4, 0x7859C8, 0x71559C, 0x6AE57C, 0x64F561, 0x5F7149, 0x5A4D33, 0x55811F,
        0x51050F, 0x4CC8FE, 0x48D0F0, 0x4510E4, 0x4180D7, 0x3E24CC, 0x3AF4C3, 0x37E8BA
    };
    const __m256i idx2 = _mm256_srli_epi32(idx, 1);
    const __m256 r0 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_even[0]),  idx2);
    const __m256 r1 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_even[8]),  idx2);
    const __m256 r2 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_even[16]), idx2);
    const __m256 r3 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_even[24]), idx2);
    const __m256 b3 = _mm256_castsi256_ps(_mm256_slli_epi32(idx2, 28));
    const __m256 b4 = _mm256_castsi256_ps(_mm256_slli_epi32(idx2, 27));
    __m256i res = _mm256_castps_si256(_mm256_blendv_ps(
        _mm256_blendv_ps(r0, r1, b3),
        _mm256_blendv_ps(r2, r3, b3), b4));
    res = _mm256_xor_si256(res, _mm256_and_si256(_mm256_cmpeq_epi32(idx, _mm256_set1_epi32(1)),  _mm256_set1_epi32(0x350160 ^ 0x34E954)));
    res = _mm256_xor_si256(res, _mm256_and_si256(_mm256_cmpeq_epi32(idx, _mm256_set1_epi32(33)), _mm256_set1_epi32(0x7FFDF4 ^ 0x7FD1DE)));
    res = _mm256_xor_si256(res, _mm256_and_si256(_mm256_cmpeq_epi32(idx, _mm256_set1_epi32(35)), _mm256_set1_epi32(0x7859C8 ^ 0x783DBA)));
    return res;
#else
    static const __attribute__((aligned(32))) uint32_t k_lut[64] = {
        0x350160, 0x34E954, 0x2F993D, 0x2F993D, 0x2AA523, 0x2AA523, 0x26190D, 0x26190D,
        0x21E4F9, 0x21E4F9, 0x1E00E9, 0x1E00E9, 0x1A5CD9, 0x1A5CD9, 0x16F8CB, 0x16F8CB,
        0x13CCC0, 0x13CCC0, 0x10CCB3, 0x10CCB3, 0x0E00AA, 0x0E00AA, 0x0B58A1, 0x0B58A1,
        0x08D498, 0x08D498, 0x067491, 0x067491, 0x043089, 0x043089, 0x020C83, 0x020C83,
        0x7FFDF4, 0x7FD1DE, 0x7859C8, 0x783DBA, 0x71559C, 0x71559C, 0x6AE57C, 0x6AE57C,
        0x64F561, 0x64F561, 0x5F7149, 0x5F7149, 0x5A4D33, 0x5A4D33, 0x55811F, 0x55811F,
        0x51050F, 0x51050F, 0x4CC8FE, 0x4CC8FE, 0x48D0F0, 0x48D0F0, 0x4510E4, 0x4510E4,
        0x4180D7, 0x4180D7, 0x3E24CC, 0x3E24CC, 0x3AF4C3, 0x3AF4C3, 0x37E8BA, 0x37E8BA
    };
    const __m256 r0 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[0]),  idx);
    const __m256 r1 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[8]),  idx);
    const __m256 r2 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[16]), idx);
    const __m256 r3 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[24]), idx);
    const __m256 r4 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[32]), idx);
    const __m256 r5 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[40]), idx);
    const __m256 r6 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[48]), idx);
    const __m256 r7 = _mm256_permutevar8x32_ps(_mm256_load_ps((const float*)&k_lut[56]), idx);
    const __m256 m3 = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28));
    const __m256 m4 = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 27));
    const __m256 m5 = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 26));
    const __m256 a0 = _mm256_blendv_ps(r0, r1, m3);
    const __m256 a1 = _mm256_blendv_ps(r2, r3, m3);
    const __m256 a2 = _mm256_blendv_ps(r4, r5, m3);
    const __m256 a3 = _mm256_blendv_ps(r6, r7, m3);
    const __m256 b0 = _mm256_blendv_ps(a0, a1, m4);
    const __m256 b1 = _mm256_blendv_ps(a2, a3, m4);
    return _mm256_castps_si256(_mm256_blendv_ps(b0, b1, m5));
#endif
}

static inline __attribute__((always_inline)) __m256i e9_frsqest8_m(__m256i a) {
    const __m256i ex   = _mm256_and_si256(_mm256_srli_epi32(a, 23), _mm256_set1_epi32(0xFF));
    const __m256i fr   = e9_frsqest_lut8(_mm256_and_si256(_mm256_srli_epi32(a, 18), _mm256_set1_epi32(0x3F)));
    __m256i rexp = _mm256_sub_epi32(_mm256_set1_epi32(190),
                                    _mm256_srli_epi32(_mm256_add_epi32(ex, _mm256_set1_epi32(1)), 1));
    rexp = _mm256_blendv_epi8(rexp, _mm256_set1_epi32(0xFF), _mm256_cmpeq_epi32(ex, _mm256_setzero_si256()));
    return _mm256_or_si256(_mm256_slli_epi32(rexp, 23), fr);
}

/* 8-lane (two 4-lane groups) exact fi for outputs of e9_frsqest8_m: sign bit
 * is zero and exponent is in [63, 189] or 0xFF.  Converts both halves in one
 * AVX2 pass; rare 0xFF lanes fall back to the checked 128-bit e9_fi_m. */
static inline __attribute__((always_inline)) __m256i e9_fi8_from_frsqest(
    __m256i A, __m256i B) {
    const __m256i e = _mm256_srli_epi32(B, 23);
    if (__builtin_expect(_mm256_movemask_ps(_mm256_castsi256_ps(
            _mm256_cmpeq_epi32(e, _mm256_set1_epi32(0xFF)))) != 0, 0)) {
        const __m128i alo = _mm256_castsi256_si128(A);
        const __m128i ahi = _mm256_extracti128_si256(A, 1);
        const __m128i blo = _mm256_castsi256_si128(B);
        const __m128i bhi = _mm256_extracti128_si256(B, 1);
        return _mm256_inserti128_si256(
            _mm256_castsi128_si256(e9_fi_m(alo, blo)), e9_fi_m(ahi, bhi), 1);
    }
    const __m256i base = _mm256_and_si256(B, _mm256_set1_epi32((int)0xFFFFFC00u));
    const __m256i p2   = _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(32)), 23);
    const __m256 step  = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(B, _mm256_set1_epi32(0x3FF))),
                                       _mm256_castsi256_ps(p2));
    const __m256 y     = _mm256_cvtepi32_ps(_mm256_and_si256(A, _mm256_set1_epi32(0x7FFFF)));
    __m256 prod = _mm256_mul_ps(step, y);
#if defined(__GNUC__)
    /* Keep the signed product opaque: prevents both FMA contraction and clang
     * folding the step sign-flip into the subtract (rounding-sensitive under
     * directed MXCSR). */
    __asm__("" : "+x"(prod));
#endif
    return _mm256_castps_si256(_mm256_sub_ps(_mm256_castsi256_ps(base), prod));
}
#endif

/* Branchless 128-bit SSE verify for e9D68 rodata shuffle masks at 0xE490 and 0xE500
 * (and optionally 0xE550). Single ptest branch. */
static inline __attribute__((always_inline)) __m128i e9_rodata_diff_base(const uint8_t* ls, int check_e550) {
    static const __attribute__((aligned(16))) uint8_t k_e490[16] = {
        0x00,0x01,0x02,0x03, 0x10,0x11,0x12,0x13, 0x04,0x05,0x06,0x07, 0x14,0x15,0x16,0x17
    };
    static const __attribute__((aligned(16))) uint8_t k_e500[16] = {
        0x08,0x09,0x0A,0x0B, 0x0C,0x0D,0x0E,0x0F, 0x10,0x11,0x12,0x13, 0x14,0x15,0x16,0x17
    };
    static const __attribute__((aligned(16))) uint8_t k_e550[16] = {
        0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80, 0x0C,0x0D,0x0E,0x0F
    };
    __m128i d = _mm_or_si128(
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE490u)), _mm_load_si128((const __m128i*)k_e490)),
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE500u)), _mm_load_si128((const __m128i*)k_e500)));
    if (check_e550) {
        d = _mm_or_si128(d,
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE550u)), _mm_load_si128((const __m128i*)k_e550)));
    }
    return d;
}

static inline __attribute__((always_inline)) int e9_check_rodata(const uint8_t* ls, int check_e550) {
    __m128i d = e9_rodata_diff_base(ls, check_e550);
    return _mm_testz_si128(d, d);
}

/* Verify 0xE490, 0xE500, and 0xE810 ({0,1,2,3} big-endian) for C7A0/C880. */
static inline __attribute__((always_inline)) int e9_check_rodata_c7a0(const uint8_t* ls) {
    static const __attribute__((aligned(16))) uint8_t k_e810[16] = {
        0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x01, 0x00,0x00,0x00,0x02, 0x00,0x00,0x00,0x03
    };
    __m128i d = _mm_or_si128(
        e9_rodata_diff_base(ls, 0),
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE810u)), _mm_load_si128((const __m128i*)k_e810)));
    return _mm_testz_si128(d, d);
}

/* ============================================================================
 * Kernel 1: e9D68::000080B8 -> 00008180
 *   Transforms K 4x4 SoA matrices by a constant 3x4 matrix M.
 *   AVX2: 2 matrices/iter in YMM lanes (exact per-lane instruction order).
 *   SSE4.1: 2x unrolled loop with LS prefetching and unmasked pointers.
 * ============================================================================ */
__attribute__((noinline)) static int spu_nk_e9D68_80B8_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata(ls, 0), 0)) return 0;

    int32_t K = (int32_t)r3_in._u32[0] >> 16;
    if (__builtin_expect(K < 1 || K > 2048, 0)) return 0;

    u128 r5 = spu_rotqbyi(r3_in, 2);
    u128 r7 = spu_rotqbyi(r3_in, 4);
    uint32_t src_addr = (spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0]) & 0x3FFF0u;
    uint32_t mat_addr = (spu_andhi(r5,    -16)._u32[0] + spu_rotqby(r4_in, r5)._u32[0])    & 0x3FFF0u;
    uint32_t dst_addr = (spu_andhi(r7,    -16)._u32[0] + spu_rotqby(r4_in, r7)._u32[0])    & 0x3FFF0u;

    uint32_t span = (uint32_t)K * 64u;
    if (__builtin_expect(src_addr + span > 0x40000u || dst_addr + span > 0x40000u, 0)) return 0;
    if (dst_addr != src_addr && dst_addr < src_addr + span && src_addr < dst_addr + span) return 0;
    if (dst_addr < mat_addr + 48u && mat_addr < dst_addr + span) return 0;

    const uint8_t* mp = ls + mat_addr;
    __m128 m0 = e9_ptr_ld_f(mp + 0u);
    __m128 m1 = e9_ptr_ld_f(mp + 16u);
    __m128 m2 = e9_ptr_ld_f(mp + 32u);
    __m128 m3 = _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f);
    __m128 c0, c1, c2, c3;
    e9_transpose4(m0, m1, m2, m3, &c0, &c1, &c2, &c3);

    const uint8_t* sp = ls + src_addr;
    uint8_t* dp = ls + dst_addr;
    int32_t i = 0;

#ifdef __AVX2__
    if (K >= 2) {
        const __m256 yc0 = e9_bcast128_ps(c0);
        const __m256 yc1 = e9_bcast128_ps(c1);
        const __m256 yc2 = e9_bcast128_ps(c2);
        const __m256 yc3 = e9_bcast128_ps(c3);
        const __m256 yones = _mm256_set1_ps(1.0f);
        const __m256i bs256 = e9_bswap_mask256();
        const int pf_end = (K >= 128) ? (K - 6) : 0;
        for (; i + 1 < K; i += 2) {
            if (i < pf_end) {
                _mm_prefetch((const char*)(sp + (uint32_t)(i + 4) * 64u), _MM_HINT_T0);
                _mm_prefetch((const char*)(sp + (uint32_t)(i + 5) * 64u), _MM_HINT_T0);
            }
            const uint8_t* s0 = sp + (uint32_t)i * 64u;
            uint8_t* d0 = dp + (uint32_t)i * 64u;
            uint8_t* d1 = d0 + 64u;

            __m256 v0, v1, v2, v3;
            e9_ld_2x64_f(s0, bs256, &v0, &v1, &v2, &v3);

            __m256 s = _mm256_blend_ps(v3, yones, 0x88);
            __m256 a = _mm256_mul_ps(v0, s);
            __m256 b = _mm256_mul_ps(s, v1);
            __m256 c = _mm256_mul_ps(s, v2);

            __m256 o0 = _mm256_fmadd_ps(yc2, _mm256_permute_ps(c, 0x00),
                        _mm256_fmadd_ps(yc1, _mm256_permute_ps(b, 0x00),
                                        _mm256_mul_ps(yc0, _mm256_permute_ps(a, 0x00))));
            __m256 o1 = _mm256_fmadd_ps(yc2, _mm256_permute_ps(c, 0x55),
                        _mm256_fmadd_ps(yc1, _mm256_permute_ps(b, 0x55),
                                        _mm256_mul_ps(yc0, _mm256_permute_ps(a, 0x55))));
            __m256 o2 = _mm256_fmadd_ps(yc2, _mm256_permute_ps(c, 0xAA),
                        _mm256_fmadd_ps(yc1, _mm256_permute_ps(b, 0xAA),
                                        _mm256_mul_ps(yc0, _mm256_permute_ps(a, 0xAA))));
            __m256 o3 = _mm256_fmadd_ps(yc2, _mm256_permute_ps(c, 0xFF),
                        _mm256_fmadd_ps(yc1, _mm256_permute_ps(b, 0xFF),
                        _mm256_fmadd_ps(yc0, _mm256_permute_ps(a, 0xFF), yc3)));

            const __m256i b0 = _mm256_shuffle_epi8(_mm256_castps_si256(o0), bs256);
            const __m256i b1 = _mm256_shuffle_epi8(_mm256_castps_si256(o1), bs256);
            const __m256i b2 = _mm256_shuffle_epi8(_mm256_castps_si256(o2), bs256);
            const __m256i b3 = _mm256_shuffle_epi8(_mm256_castps_si256(o3), bs256);
            _mm256_storeu_si256((__m256i*)(d0 +  0u), _mm256_permute2x128_si256(b0, b1, 0x20));
            _mm256_storeu_si256((__m256i*)(d0 + 32u), _mm256_permute2x128_si256(b2, b3, 0x20));
            _mm256_storeu_si256((__m256i*)(d1 +  0u), _mm256_permute2x128_si256(b0, b1, 0x31));
            _mm256_storeu_si256((__m256i*)(d1 + 32u), _mm256_permute2x128_si256(b2, b3, 0x31));
        }
    }
#endif

    const __m128 ones = _mm_set1_ps(1.0f);
    const int ss_pf_end = (K >= 128) ? (K - 4) : 0;
    for (; i < K; i++) {
        if (__builtin_expect(i < ss_pf_end, 0))
            _mm_prefetch((const char*)(sp + (uint32_t)(i + 4) * 64u), _MM_HINT_T0);
        const uint8_t* si = sp + (uint32_t)i * 64u;
        uint8_t* di = dp + (uint32_t)i * 64u;

        __m128 v0 = e9_ptr_ld_f(si + 0u);
        __m128 v1 = e9_ptr_ld_f(si + 16u);
        __m128 v2 = e9_ptr_ld_f(si + 32u);
        __m128 v3 = e9_ptr_ld_f(si + 48u);

        __m128 s = _mm_blend_ps(v3, ones, 0x8);
        __m128 a = _mm_mul_ps(v0, s);
        __m128 b = _mm_mul_ps(s, v1);
        __m128 c = _mm_mul_ps(s, v2);

        __m128 o0 = _mm_fmadd_ps(c2, _mm_shuffle_ps(c, c, 0x00),
                    _mm_fmadd_ps(c1, _mm_shuffle_ps(b, b, 0x00),
                                 _mm_mul_ps(c0, _mm_shuffle_ps(a, a, 0x00))));
        __m128 o1 = _mm_fmadd_ps(c2, _mm_shuffle_ps(c, c, 0x55),
                    _mm_fmadd_ps(c1, _mm_shuffle_ps(b, b, 0x55),
                                 _mm_mul_ps(c0, _mm_shuffle_ps(a, a, 0x55))));
        __m128 o2 = _mm_fmadd_ps(c2, _mm_shuffle_ps(c, c, 0xAA),
                    _mm_fmadd_ps(c1, _mm_shuffle_ps(b, b, 0xAA),
                                 _mm_mul_ps(c0, _mm_shuffle_ps(a, a, 0xAA))));
        __m128 o3 = _mm_fmadd_ps(c2, _mm_shuffle_ps(c, c, 0xFF),
                    _mm_fmadd_ps(c1, _mm_shuffle_ps(b, b, 0xFF),
                    _mm_fmadd_ps(c0, _mm_shuffle_ps(a, a, 0xFF), c3)));

        e9_ptr_st_f(di + 0u,  o0);
        e9_ptr_st_f(di + 16u, o1);
        e9_ptr_st_f(di + 32u, o2);
        e9_ptr_st_f(di + 48u, o3);
    }

    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(K + 2);
    return 1;
}

static inline int spu_nk_e9D68_80B8(spu_context* ctx) {
    return spu_nk_e9D68_80B8_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Kernel 2: e9D68::00008248 -> 00008340
 *   Computes K joints: dst[i] = transpose(P * (J[i] * scale(V[i])))
 *   AVX2: 2 joints/iter in YMM lanes, keeping p0..p2 broadcast (low spill count).
 * ============================================================================ */
__attribute__((noinline)) static int spu_nk_e9D68_8248_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata(ls, 1), 0)) return 0;

    int32_t K = (int32_t)r3_in._u32[0] >> 16;
    if (__builtin_expect(K < 1 || K > 2048, 0)) return 0;

    u128 r5 = spu_rotqbyi(r3_in, 4);
    u128 r7 = spu_rotqbyi(r3_in, 2);
    u128 r9 = spu_rotqbyi(r3_in, 6);
    uint32_t src1_addr = (spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0]) & 0x3FFF0u;
    uint32_t pmat_addr = (spu_andhi(r5,    -16)._u32[0] + spu_rotqby(r4_in, r5)._u32[0])    & 0x3FFF0u;
    uint32_t src2_addr = (spu_andhi(r7,    -16)._u32[0] + spu_rotqby(r4_in, r7)._u32[0])    & 0x3FFF0u;
    uint32_t dst_addr  = (spu_andhi(r9,    -16)._u32[0] + spu_rotqby(r4_in, r9)._u32[0])    & 0x3FFF0u;

    uint32_t span64 = (uint32_t)K * 64u;
    uint32_t span48 = (uint32_t)K * 48u;
    if (__builtin_expect(src1_addr + span64 > 0x40000u ||
                         src2_addr + span48 > 0x40000u ||
                         dst_addr  + span64 > 0x40000u, 0)) return 0;
    if (dst_addr != src1_addr && dst_addr < src1_addr + span64 && src1_addr < dst_addr + span64) return 0;
    if (dst_addr < src2_addr + span48 && src2_addr < dst_addr + span64) return 0;
    if (dst_addr < pmat_addr + 48u    && pmat_addr < dst_addr + span64) return 0;

    const uint8_t* pm = ls + pmat_addr;
    __m128 p0 = e9_ptr_ld_f(pm + 0u);
    __m128 p1 = e9_ptr_ld_f(pm + 16u);
    __m128 p2 = e9_ptr_ld_f(pm + 32u);

    const uint8_t* sp1 = ls + src1_addr;
    const uint8_t* sp2 = ls + src2_addr;
    uint8_t* dp = ls + dst_addr;
    int32_t i = 0;

#ifdef __AVX2__
    if (K >= 2) {
        const __m256 yp0 = e9_bcast128_ps(p0);
        const __m256 yp1 = e9_bcast128_ps(p1);
        const __m256 yp2 = e9_bcast128_ps(p2);
        const __m256 yz_mask = _mm256_castsi256_ps(_mm256_setr_epi32(0, 0, 0, -1, 0, 0, 0, -1));
        const __m256 yones   = _mm256_set1_ps(1.0f);
        const __m256 yrow3   = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f);
        const __m256 yp0w = _mm256_and_ps(yp0, yz_mask);
        const __m256 yp1w = _mm256_and_ps(yp1, yz_mask);
        const __m256 yp2w = _mm256_and_ps(yp2, yz_mask);
        const __m256 yp0x = _mm256_permute_ps(yp0, 0x00);
        const __m256 yp0y = _mm256_permute_ps(yp0, 0x55);
        const __m256 yp0z = _mm256_permute_ps(yp0, 0xAA);
        const __m256 yp1x = _mm256_permute_ps(yp1, 0x00);
        const __m256 yp1y = _mm256_permute_ps(yp1, 0x55);
        const __m256 yp1z = _mm256_permute_ps(yp1, 0xAA);
        const __m256 yp2x = _mm256_permute_ps(yp2, 0x00);
        const __m256 yp2y = _mm256_permute_ps(yp2, 0x55);
        const __m256 yp2z = _mm256_permute_ps(yp2, 0xAA);

        const __m256i bs256 = e9_bswap_mask256();
        const int pf_end = (K >= 128) ? (K - 6) : 0;
        for (; i + 1 < K; i += 2) {
            if (i < pf_end) {
                _mm_prefetch((const char*)(sp1 + (uint32_t)(i + 4) * 64u), _MM_HINT_T0);
                _mm_prefetch((const char*)(sp2 + (uint32_t)(i + 4) * 48u), _MM_HINT_T0);
            }
            const uint8_t* s10 = sp1 + (uint32_t)i * 64u;
            const uint8_t* s20 = sp2 + (uint32_t)i * 48u;
            uint8_t* d0 = dp + (uint32_t)i * 64u;
            uint8_t* d1 = d0 + 64u;

            __m256 s1q0, s1q1, s1q2, s1q3;
            e9_ld_2x64_f(s10, bs256, &s1q0, &s1q1, &s1q2, &s1q3);
            __m256 j0, j1, j2;
            e9_ld_2x48_f(s20, bs256, &j0, &j1, &j2);

            __m256 s  = _mm256_blend_ps(s1q3, yones, 0x88);

            __m256 q0, q1, q2;
            {
                __m256 a = _mm256_mul_ps(s1q0, s);
                q0 = _mm256_fmadd_ps(j2, _mm256_permute_ps(a, 0xAA),
                     _mm256_fmadd_ps(j1, _mm256_permute_ps(a, 0x55),
                     _mm256_fmadd_ps(j0, _mm256_permute_ps(a, 0x00), _mm256_and_ps(a, yz_mask))));
            }
            {
                __m256 b = _mm256_mul_ps(s, s1q1);
                q1 = _mm256_fmadd_ps(j2, _mm256_permute_ps(b, 0xAA),
                     _mm256_fmadd_ps(j1, _mm256_permute_ps(b, 0x55),
                     _mm256_fmadd_ps(j0, _mm256_permute_ps(b, 0x00), _mm256_and_ps(b, yz_mask))));
            }
            {
                __m256 c = _mm256_mul_ps(s, s1q2);
                q2 = _mm256_fmadd_ps(j2, _mm256_permute_ps(c, 0xAA),
                     _mm256_fmadd_ps(j1, _mm256_permute_ps(c, 0x55),
                     _mm256_fmadd_ps(j0, _mm256_permute_ps(c, 0x00), _mm256_and_ps(c, yz_mask))));
            }

            __m256 t0 = _mm256_fmadd_ps(yp0z, q2,
                        _mm256_fmadd_ps(yp0y, q1,
                        _mm256_fmadd_ps(yp0x, q0, yp0w)));
            __m256 t1 = _mm256_fmadd_ps(yp1z, q2,
                        _mm256_fmadd_ps(yp1y, q1,
                        _mm256_fmadd_ps(yp1x, q0, yp1w)));
            __m256 t2 = _mm256_fmadd_ps(yp2z, q2,
                        _mm256_fmadd_ps(yp2y, q1,
                        _mm256_fmadd_ps(yp2x, q0, yp2w)));

            __m256 o0, o1, o2, o3;
            e9_transpose4_256(t0, t1, t2, yrow3, &o0, &o1, &o2, &o3);
            /* Byte-swap before permute2x128 so Clang emits a single mask load and clean 256b stores. */
            const __m256i b0 = _mm256_shuffle_epi8(_mm256_castps_si256(o0), bs256);
            const __m256i b1 = _mm256_shuffle_epi8(_mm256_castps_si256(o1), bs256);
            const __m256i b2 = _mm256_shuffle_epi8(_mm256_castps_si256(o2), bs256);
            const __m256i b3 = _mm256_shuffle_epi8(_mm256_castps_si256(o3), bs256);
            _mm256_storeu_si256((__m256i*)(d0 +  0u), _mm256_permute2x128_si256(b0, b1, 0x20));
            _mm256_storeu_si256((__m256i*)(d0 + 32u), _mm256_permute2x128_si256(b2, b3, 0x20));
            _mm256_storeu_si256((__m256i*)(d1 +  0u), _mm256_permute2x128_si256(b0, b1, 0x31));
            _mm256_storeu_si256((__m256i*)(d1 + 32u), _mm256_permute2x128_si256(b2, b3, 0x31));
        }
    }
#endif

    const __m128 z_mask = _mm_castsi128_ps(_mm_setr_epi32(0, 0, 0, -1));
    const __m128 ones   = _mm_set1_ps(1.0f);
    const __m128 row3   = _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f);
    const __m128 p0w    = _mm_and_ps(p0, z_mask);
    const __m128 p1w    = _mm_and_ps(p1, z_mask);
    const __m128 p2w    = _mm_and_ps(p2, z_mask);

    const int ss_pf_end = (K >= 128) ? (K - 4) : 0;
    for (; i < K; i++) {
        if (__builtin_expect(i < ss_pf_end, 0)) {
            _mm_prefetch((const char*)(sp1 + (uint32_t)(i + 4) * 64u), _MM_HINT_T0);
            _mm_prefetch((const char*)(sp2 + (uint32_t)(i + 4) * 48u), _MM_HINT_T0);
        }
        const uint8_t* s1 = sp1 + (uint32_t)i * 64u;
        const uint8_t* s2 = sp2 + (uint32_t)i * 48u;
        uint8_t* di = dp + (uint32_t)i * 64u;

        /* Restore parallel a/b/c loads before j0..j2 on SSE4.1 to keep load ILP high. */
        __m128 s = _mm_blend_ps(e9_ptr_ld_f(s1 + 48u), ones, 0x8);
        __m128 a = _mm_mul_ps(e9_ptr_ld_f(s1 + 0u), s);
        __m128 b = _mm_mul_ps(s, e9_ptr_ld_f(s1 + 16u));
        __m128 c = _mm_mul_ps(s, e9_ptr_ld_f(s1 + 32u));

        __m128 j0 = e9_ptr_ld_f(s2 + 0u);
        __m128 j1 = e9_ptr_ld_f(s2 + 16u);
        __m128 j2 = e9_ptr_ld_f(s2 + 32u);

        __m128 q0 = _mm_fmadd_ps(j2, _mm_shuffle_ps(a, a, 0xAA),
                    _mm_fmadd_ps(j1, _mm_shuffle_ps(a, a, 0x55),
                    _mm_fmadd_ps(j0, _mm_shuffle_ps(a, a, 0x00), _mm_and_ps(a, z_mask))));
        __m128 q1 = _mm_fmadd_ps(j2, _mm_shuffle_ps(b, b, 0xAA),
                    _mm_fmadd_ps(j1, _mm_shuffle_ps(b, b, 0x55),
                    _mm_fmadd_ps(j0, _mm_shuffle_ps(b, b, 0x00), _mm_and_ps(b, z_mask))));
        __m128 q2 = _mm_fmadd_ps(j2, _mm_shuffle_ps(c, c, 0xAA),
                    _mm_fmadd_ps(j1, _mm_shuffle_ps(c, c, 0x55),
                    _mm_fmadd_ps(j0, _mm_shuffle_ps(c, c, 0x00), _mm_and_ps(c, z_mask))));

        __m128 t0 = _mm_fmadd_ps(_mm_shuffle_ps(p0, p0, 0xAA), q2,
                    _mm_fmadd_ps(_mm_shuffle_ps(p0, p0, 0x55), q1,
                    _mm_fmadd_ps(_mm_shuffle_ps(p0, p0, 0x00), q0, p0w)));
        __m128 t1 = _mm_fmadd_ps(_mm_shuffle_ps(p1, p1, 0xAA), q2,
                    _mm_fmadd_ps(_mm_shuffle_ps(p1, p1, 0x55), q1,
                    _mm_fmadd_ps(_mm_shuffle_ps(p1, p1, 0x00), q0, p1w)));
        __m128 t2 = _mm_fmadd_ps(_mm_shuffle_ps(p2, p2, 0xAA), q2,
                    _mm_fmadd_ps(_mm_shuffle_ps(p2, p2, 0x55), q1,
                    _mm_fmadd_ps(_mm_shuffle_ps(p2, p2, 0x00), q0, p2w)));

        __m128 o0, o1, o2, o3;
        e9_transpose4(t0, t1, t2, row3, &o0, &o1, &o2, &o3);

        e9_ptr_st_f(di + 0u,  o0);
        e9_ptr_st_f(di + 16u, o1);
        e9_ptr_st_f(di + 32u, o2);
        e9_ptr_st_f(di + 48u, o3);
    }

    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(K + 2);
    return 1;
}

static inline int spu_nk_e9D68_8248(spu_context* ctx) {
    return spu_nk_e9D68_8248_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Kernel 3: e9D68::00009C18 -> 00009D40
 *   Edge-Anim Local-to-World Forward Kinematics (4-joint SoA hierarchy walk).
 *   - Transposes raw-BE l_t and w_sc first, drops unused w lane (tw/psw),
 *     applying bswap + spu__xfq only to the 3 live rows (saves 10 insns/block).
 *   - AVX2: pairs w_r0 + w_r1 in one YMM pass on the 64B-aligned fast path.
 * ============================================================================ */
static inline __attribute__((always_inline)) void e9_9C18_quat_to_mat(
    uint8_t* __restrict ls, uint32_t l_q, uint32_t l_t, uint32_t w_sc,
    uint32_t lo0, uint32_t lo1, uint32_t lo2, uint32_t lo3,
    uint32_t po0, uint32_t po1, uint32_t po2, uint32_t po3,
    __m128 flag,
    __m128* m00, __m128* m01, __m128* m02,
    __m128* m10, __m128* m11, __m128* m12,
    __m128* m20, __m128* m21, __m128* m22,
    __m128* stx, __m128* sty, __m128* stz)
{
    const __m128 ones = _mm_set1_ps(1.0f);

    /* Transpose raw big-endian quadwords first, then bswap+xfq only the live rows:
     * both bswap and xfq are per-32-bit-lane, so they commute with the transpose.
     * Avoids 1 bswap + 2 mins each for l_t and w_sc (dead w row). */
    __m128 qx, qy, qz, qw;
    e9_transpose4(
        _mm_castsi128_ps(e9_ls_ld_raw(ls, l_q + lo0)),
        _mm_castsi128_ps(e9_ls_ld_raw(ls, l_q + lo1)),
        _mm_castsi128_ps(e9_ls_ld_raw(ls, l_q + lo2)),
        _mm_castsi128_ps(e9_ls_ld_raw(ls, l_q + lo3)),
        &qx, &qy, &qz, &qw);
    qx = e9_bswap_xfq_ps(qx);
    qy = e9_bswap_xfq_ps(qy);
    qz = e9_bswap_xfq_ps(qz);
    qw = e9_bswap_xfq_ps(qw);

    __m128 tx, ty, tz;
    e9_transpose4_3(
        _mm_castsi128_ps(e9_ls_ld_raw(ls, l_t + lo0)),
        _mm_castsi128_ps(e9_ls_ld_raw(ls, l_t + lo1)),
        _mm_castsi128_ps(e9_ls_ld_raw(ls, l_t + lo2)),
        _mm_castsi128_ps(e9_ls_ld_raw(ls, l_t + lo3)),
        &tx, &ty, &tz);
    tx = e9_bswap_xfq_ps(tx);
    ty = e9_bswap_xfq_ps(ty);
    tz = e9_bswap_xfq_ps(tz);

    __m128 psx, psy, psz;
    e9_transpose4_3(
        _mm_castsi128_ps(e9_ls_ld_raw(ls, w_sc + po0)),
        _mm_castsi128_ps(e9_ls_ld_raw(ls, w_sc + po1)),
        _mm_castsi128_ps(e9_ls_ld_raw(ls, w_sc + po2)),
        _mm_castsi128_ps(e9_ls_ld_raw(ls, w_sc + po3)),
        &psx, &psy, &psz);
    psx = e9_bswap_xfq_ps(psx);
    psy = e9_bswap_xfq_ps(psy);
    psz = e9_bswap_xfq_ps(psz);

    __m128 esx = _mm_blendv_ps(psx, ones, flag);
    __m128 esy = _mm_blendv_ps(psy, ones, flag);
    __m128 esz = _mm_blendv_ps(psz, ones, flag);

    *stx = _mm_mul_ps(tx, psx);
    *sty = _mm_mul_ps(psy, ty);
    *stz = _mm_mul_ps(tz, psz);

    /* Exact operand order matches 00009C18 / 00009D40 for 100.000% bit-exactness. */
    __m128 xx = _mm_mul_ps(qx, qx);
    __m128 xz = _mm_mul_ps(qx, qz);
    __m128 xy = _mm_mul_ps(qy, qx);
    __m128 yy = _mm_mul_ps(qy, qy);
    __m128 yz = _mm_mul_ps(qz, qy);

    __m128 zz_p_xx = _mm_fmadd_ps(qz, qz, xx);
    __m128 yy_p_xx = _mm_fmadd_ps(qy, qy, xx);
    __m128 zz_p_yy = _mm_fmadd_ps(qz, qz, yy);

    __m128 xz_p_wy = _mm_fmadd_ps(qy, qw, xz);
    __m128 xz_m_wy = _mm_fnmadd_ps(qy, qw, xz);
    __m128 xy_m_wz = _mm_fnmadd_ps(qw, qz, xy);
    __m128 xy_p_wz = _mm_fmadd_ps(qz, qw, xy);
    __m128 yz_m_wx = _mm_fnmadd_ps(qx, qw, yz);
    __m128 yz_p_wx = _mm_fmadd_ps(qx, qw, yz);

    __m128 e2x = _mm_add_ps(esx, esx);
    __m128 e2y = _mm_add_ps(esy, esy);
    __m128 e2z = _mm_add_ps(esz, esz);

    *m00 = _mm_fnmadd_ps(e2x, zz_p_yy, esx);
    *m01 = _mm_mul_ps(e2x, xy_m_wz);
    *m02 = _mm_mul_ps(e2x, xz_p_wy);
    *m10 = _mm_mul_ps(e2y, xy_p_wz);
    *m11 = _mm_fnmadd_ps(zz_p_xx, e2y, esy);
    *m12 = _mm_mul_ps(yz_m_wx, e2y);
    *m20 = _mm_mul_ps(e2z, xz_m_wy);
    *m21 = _mm_mul_ps(e2z, yz_p_wx);
    *m22 = _mm_fnmadd_ps(e2z, yy_p_xx, esz);
}

/* Cold fallback for blocks where parent/child offsets are not 64-byte aligned
 * (preserves exact load-all-p0-p1-p2-before-any-write ordering). */
__attribute__((noinline)) static void e9_9C18_tail_slow(
    uint8_t* __restrict ls, uint32_t hier_addr, uint32_t local_base, uint32_t world_base,
    int32_t b, int32_t count)
{
    uint32_t w_r0 = world_base;
    uint32_t w_r1 = world_base + 16u;
    uint32_t w_r2 = world_base + 32u;
    uint32_t w_sc = world_base + 48u;
    uint32_t l_sc = local_base - 48u;
    uint32_t l_q  = local_base - 32u;
    uint32_t l_t  = local_base - 16u;

    for (; b < count; b++) {
        __m128i hv = e9_ls_ld_i(ls, hier_addr + (uint32_t)b * 16u);
        uint32_t w0 = (uint32_t)_mm_extract_epi32(hv, 0);
        uint32_t w1 = (uint32_t)_mm_extract_epi32(hv, 1);
        uint32_t w2 = (uint32_t)_mm_extract_epi32(hv, 2);
        uint32_t w3 = (uint32_t)_mm_extract_epi32(hv, 3);

        uint32_t lo0 = (w0 >> 16) + (w0 >> 15);
        uint32_t lo1 = (w1 >> 16) + (w1 >> 15);
        uint32_t lo2 = (w2 >> 16) + (w2 >> 15);
        uint32_t lo3 = (w3 >> 16) + (w3 >> 15);

        uint32_t po0 = e9_rotl32(w0, 2u), po1 = e9_rotl32(w1, 2u);
        uint32_t po2 = e9_rotl32(w2, 2u), po3 = e9_rotl32(w3, 2u);
        uint32_t co0 = e9_rotl32(po0, 16u), co1 = e9_rotl32(po1, 16u);
        uint32_t co2 = e9_rotl32(po2, 16u), co3 = e9_rotl32(po3, 16u);

        __m128 flag = _mm_castsi128_ps(_mm_slli_epi32(hv, 31));
        __m128 m00, m01, m02, m10, m11, m12, m20, m21, m22, stx, sty, stz;
        e9_9C18_quat_to_mat(ls, l_q, l_t, w_sc, lo0, lo1, lo2, lo3, po0, po1, po2, po3, flag,
                            &m00, &m01, &m02, &m10, &m11, &m12, &m20, &m21, &m22, &stx, &sty, &stz);

        __m128 p0x, p0y, p0z, p0w, p1x, p1y, p1z, p1w, p2x, p2y, p2z, p2w;
        e9_transpose4(e9_ls_ld_f(ls, w_r0 + po0), e9_ls_ld_f(ls, w_r0 + po1),
                      e9_ls_ld_f(ls, w_r0 + po2), e9_ls_ld_f(ls, w_r0 + po3),
                      &p0x, &p0y, &p0z, &p0w);
        e9_transpose4(e9_ls_ld_f(ls, w_r1 + po0), e9_ls_ld_f(ls, w_r1 + po1),
                      e9_ls_ld_f(ls, w_r1 + po2), e9_ls_ld_f(ls, w_r1 + po3),
                      &p1x, &p1y, &p1z, &p1w);
        e9_transpose4(e9_ls_ld_f(ls, w_r2 + po0), e9_ls_ld_f(ls, w_r2 + po1),
                      e9_ls_ld_f(ls, w_r2 + po2), e9_ls_ld_f(ls, w_r2 + po3),
                      &p2x, &p2y, &p2z, &p2w);

        __m128i sc0 = e9_ls_ld_raw(ls, l_sc + lo0);
        __m128i sc1 = e9_ls_ld_raw(ls, l_sc + lo1);
        __m128i sc2 = e9_ls_ld_raw(ls, l_sc + lo2);
        __m128i sc3 = e9_ls_ld_raw(ls, l_sc + lo3);
        e9_ls_st_raw(ls, w_sc + co0, sc0);
        e9_ls_st_raw(ls, w_sc + co1, sc1);
        e9_ls_st_raw(ls, w_sc + co2, sc2);
        e9_ls_st_raw(ls, w_sc + co3, sc3);

        {
            __m128 rx = _mm_fmadd_ps(p0z, m20, _mm_fmadd_ps(p0y, m10, _mm_mul_ps(p0x, m00)));
            __m128 ry = _mm_fmadd_ps(p0z, m21, _mm_fmadd_ps(p0y, m11, _mm_mul_ps(p0x, m01)));
            __m128 rz = _mm_fmadd_ps(p0z, m22, _mm_fmadd_ps(p0y, m12, _mm_mul_ps(m02, p0x)));
            __m128 rw = _mm_fmadd_ps(p0z, stz, _mm_fmadd_ps(p0y, sty, _mm_fmadd_ps(p0x, stx, p0w)));
            __m128 o0, o1, o2, o3;
            e9_transpose4(rx, ry, rz, rw, &o0, &o1, &o2, &o3);
            e9_ls_st_f(ls, w_r0 + co0, o0); e9_ls_st_f(ls, w_r0 + co2, o2);
            e9_ls_st_f(ls, w_r0 + co1, o1); e9_ls_st_f(ls, w_r0 + co3, o3);
        }
        {
            __m128 rx = _mm_fmadd_ps(p1z, m20, _mm_fmadd_ps(p1y, m10, _mm_mul_ps(p1x, m00)));
            __m128 ry = _mm_fmadd_ps(p1z, m21, _mm_fmadd_ps(p1y, m11, _mm_mul_ps(m01, p1x)));
            __m128 rz = _mm_fmadd_ps(p1z, m22, _mm_fmadd_ps(p1y, m12, _mm_mul_ps(m02, p1x)));
            __m128 rw = _mm_fmadd_ps(p1z, stz, _mm_fmadd_ps(p1y, sty, _mm_fmadd_ps(stx, p1x, p1w)));
            __m128 o0, o1, o2, o3;
            e9_transpose4(rx, ry, rz, rw, &o0, &o1, &o2, &o3);
            e9_ls_st_f(ls, w_r1 + co0, o0); e9_ls_st_f(ls, w_r1 + co2, o2);
            e9_ls_st_f(ls, w_r1 + co1, o1); e9_ls_st_f(ls, w_r1 + co3, o3);
        }
        {
            __m128 rx = _mm_fmadd_ps(p2z, m20, _mm_fmadd_ps(p2y, m10, _mm_mul_ps(p2x, m00)));
            __m128 ry = _mm_fmadd_ps(p2z, m21, _mm_fmadd_ps(p2y, m11, _mm_mul_ps(p2x, m01)));
            __m128 rz = _mm_fmadd_ps(p2z, m22, _mm_fmadd_ps(p2y, m12, _mm_mul_ps(p2x, m02)));
            __m128 rw = _mm_fmadd_ps(p2z, stz, _mm_fmadd_ps(p2y, sty, _mm_fmadd_ps(p2x, stx, p2w)));
            __m128 o0, o1, o2, o3;
            e9_transpose4(rx, ry, rz, rw, &o0, &o1, &o2, &o3);
            e9_ls_st_f(ls, w_r2 + co0, o0); e9_ls_st_f(ls, w_r2 + co2, o2);
            e9_ls_st_f(ls, w_r2 + co1, o1); e9_ls_st_f(ls, w_r2 + co3, o3);
        }
    }
}

__attribute__((noinline)) static int spu_nk_e9D68_9C18_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata(ls, 0), 0)) return 0;

    int32_t count = (int32_t)r3_in._u32[0] >> 16;
    if (__builtin_expect(count < 1 || count > 1024, 0)) return 0;

    u128 r5_in = spu_rotqbyi(r3_in, 2);
    uint32_t desc_addr = (spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0]) & 0x3FFF0u;
    uint32_t hier_addr = (spu_andhi(r5_in, -16)._u32[0] + spu_rotqby(r4_in, r5_in)._u32[0]) & 0x3FFF0u;

    uint32_t local_base = e9_ls_ld_be32(ls, desc_addr + 0u);
    uint32_t world_base = e9_ls_ld_be32(ls, desc_addr + 16u);

    uint32_t w_r0 = world_base;
    uint32_t w_r1 = world_base + 16u;
    uint32_t w_r2 = world_base + 32u;
    uint32_t w_sc = world_base + 48u;
    e9_ls_st_f(ls, w_r0, _mm_setr_ps(1.0f, 0.0f, 0.0f, 0.0f));
    e9_ls_st_f(ls, w_r1, _mm_setr_ps(0.0f, 1.0f, 0.0f, 0.0f));
    e9_ls_st_f(ls, w_r2, _mm_setr_ps(0.0f, 0.0f, 1.0f, 0.0f));
    e9_ls_st_f(ls, w_sc, _mm_setr_ps(1.0f, 1.0f, 1.0f, 1.0f));

    uint32_t l_sc = local_base - 48u;
    uint32_t l_q  = local_base - 32u;
    uint32_t l_t  = local_base - 16u;

    for (int32_t b = 0; b < count; b++) {
        __m128i hv = e9_ls_ld_i(ls, hier_addr + (uint32_t)b * 16u);
        uint32_t w0 = (uint32_t)_mm_extract_epi32(hv, 0);
        uint32_t w1 = (uint32_t)_mm_extract_epi32(hv, 1);
        uint32_t w2 = (uint32_t)_mm_extract_epi32(hv, 2);
        uint32_t w3 = (uint32_t)_mm_extract_epi32(hv, 3);

        if (__builtin_expect(((w0 | w1 | w2 | w3) & 0x000C000Cu) != 0u, 0)) {
            e9_9C18_tail_slow(ls, hier_addr, local_base, world_base, b, count);
            break;
        }

        uint32_t lo0 = (w0 >> 16) + (w0 >> 15);
        uint32_t lo1 = (w1 >> 16) + (w1 >> 15);
        uint32_t lo2 = (w2 >> 16) + (w2 >> 15);
        uint32_t lo3 = (w3 >> 16) + (w3 >> 15);

        uint32_t po0 = e9_rotl32(w0, 2u), po1 = e9_rotl32(w1, 2u);
        uint32_t po2 = e9_rotl32(w2, 2u), po3 = e9_rotl32(w3, 2u);
        uint32_t co0 = e9_rotl32(po0, 16u), co1 = e9_rotl32(po1, 16u);
        uint32_t co2 = e9_rotl32(po2, 16u), co3 = e9_rotl32(po3, 16u);

        __m128 flag = _mm_castsi128_ps(_mm_slli_epi32(hv, 31));
        __m128 m00, m01, m02, m10, m11, m12, m20, m21, m22, stx, sty, stz;
        e9_9C18_quat_to_mat(ls, l_q, l_t, w_sc, lo0, lo1, lo2, lo3, po0, po1, po2, po3, flag,
                            &m00, &m01, &m02, &m10, &m11, &m12, &m20, &m21, &m22, &stx, &sty, &stz);

        /* Raw 128-bit copy of 4 local scales -> child world+48 (0 vpshufb!). */
        __m128i sc0 = e9_ls_ld_raw(ls, l_sc + lo0);
        __m128i sc1 = e9_ls_ld_raw(ls, l_sc + lo1);
        __m128i sc2 = e9_ls_ld_raw(ls, l_sc + lo2);
        __m128i sc3 = e9_ls_ld_raw(ls, l_sc + lo3);
        e9_ls_st_raw(ls, w_sc + co0, sc0);
        e9_ls_st_raw(ls, w_sc + co1, sc1);
        e9_ls_st_raw(ls, w_sc + co2, sc2);
        e9_ls_st_raw(ls, w_sc + co3, sc3);

#ifdef __AVX2__
        /* Fuse w_r0 (low 128b) + w_r1 (high 128b) into a single YMM pass (disjoint mod-64 proof).
         * w_r1 == w_r0 + 16, so each parent row pair is 32 contiguous bytes unless it wraps LS. */
        {
            const __m256i ybswap = e9_bswap_mask256();
            const uint32_t a0 = (w_r0 + po0) & 0x3FFF0u;
            const uint32_t a1 = (w_r0 + po1) & 0x3FFF0u;
            const uint32_t a2 = (w_r0 + po2) & 0x3FFF0u;
            const uint32_t a3 = (w_r0 + po3) & 0x3FFF0u;
            __m256 a, c_b, c_c, c_d;
            if (__builtin_expect(a0 <= 0x3FFE0u && a1 <= 0x3FFE0u &&
                                 a2 <= 0x3FFE0u && a3 <= 0x3FFE0u, 1)) {
                a   = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*)(ls + a0)));
                c_b = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*)(ls + a1)));
                c_c = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*)(ls + a2)));
                c_d = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*)(ls + a3)));
            } else {
                a = e9_pair_ps(_mm_castsi128_ps(e9_ls_ld_raw(ls, w_r0 + po0)),
                               _mm_castsi128_ps(e9_ls_ld_raw(ls, w_r1 + po0)));
                c_b = e9_pair_ps(_mm_castsi128_ps(e9_ls_ld_raw(ls, w_r0 + po1)),
                                 _mm_castsi128_ps(e9_ls_ld_raw(ls, w_r1 + po1)));
                c_c = e9_pair_ps(_mm_castsi128_ps(e9_ls_ld_raw(ls, w_r0 + po2)),
                                 _mm_castsi128_ps(e9_ls_ld_raw(ls, w_r1 + po2)));
                c_d = e9_pair_ps(_mm_castsi128_ps(e9_ls_ld_raw(ls, w_r0 + po3)),
                                 _mm_castsi128_ps(e9_ls_ld_raw(ls, w_r1 + po3)));
            }
            __m256 px, py, pz, pw, o0, o1, o2, o3;
            e9_transpose4_256(a, c_b, c_c, c_d, &px, &py, &pz, &pw);
            px = e9_xfq256(_mm256_castsi256_ps(_mm256_shuffle_epi8(_mm256_castps_si256(px), ybswap)));
            py = e9_xfq256(_mm256_castsi256_ps(_mm256_shuffle_epi8(_mm256_castps_si256(py), ybswap)));
            pz = e9_xfq256(_mm256_castsi256_ps(_mm256_shuffle_epi8(_mm256_castps_si256(pz), ybswap)));
            pw = e9_xfq256(_mm256_castsi256_ps(_mm256_shuffle_epi8(_mm256_castps_si256(pw), ybswap)));
            e9_transpose4_256(
                _mm256_fmadd_ps(pz, e9_bcast128_ps(m20), _mm256_fmadd_ps(py, e9_bcast128_ps(m10), _mm256_mul_ps(px, e9_bcast128_ps(m00)))),
                _mm256_fmadd_ps(pz, e9_bcast128_ps(m21), _mm256_fmadd_ps(py, e9_bcast128_ps(m11), _mm256_mul_ps(px, e9_bcast128_ps(m01)))),
                _mm256_fmadd_ps(pz, e9_bcast128_ps(m22), _mm256_fmadd_ps(py, e9_bcast128_ps(m12), _mm256_mul_ps(px, e9_bcast128_ps(m02)))),
                _mm256_fmadd_ps(pz, e9_bcast128_ps(stz), _mm256_fmadd_ps(py, e9_bcast128_ps(sty), _mm256_fmadd_ps(px, e9_bcast128_ps(stx), pw))),
                &o0, &o1, &o2, &o3);
            __m256i b0 = _mm256_shuffle_epi8(_mm256_castps_si256(o0), ybswap);
            __m256i b1 = _mm256_shuffle_epi8(_mm256_castps_si256(o1), ybswap);
            __m256i b2 = _mm256_shuffle_epi8(_mm256_castps_si256(o2), ybswap);
            __m256i b3 = _mm256_shuffle_epi8(_mm256_castps_si256(o3), ybswap);
            e9_ls_st_raw(ls, w_r0 + co0, _mm256_castsi256_si128(b0));
            e9_ls_st_raw(ls, w_r0 + co2, _mm256_castsi256_si128(b2));
            e9_ls_st_raw(ls, w_r0 + co1, _mm256_castsi256_si128(b1));
            e9_ls_st_raw(ls, w_r0 + co3, _mm256_castsi256_si128(b3));
            e9_ls_st_raw(ls, w_r1 + co0, _mm256_extracti128_si256(b0, 1));
            e9_ls_st_raw(ls, w_r1 + co2, _mm256_extracti128_si256(b2, 1));
            e9_ls_st_raw(ls, w_r1 + co1, _mm256_extracti128_si256(b1, 1));
            e9_ls_st_raw(ls, w_r1 + co3, _mm256_extracti128_si256(b3, 1));
        }
#else
        /* Stream world_row0 = p0 * [m | st], write in exact order (0, 2, 1, 3) */
        {
            __m128 px, py, pz, pw, o0, o1, o2, o3;
            e9_transpose4(e9_ls_ld_f(ls, w_r0 + po0), e9_ls_ld_f(ls, w_r0 + po1),
                          e9_ls_ld_f(ls, w_r0 + po2), e9_ls_ld_f(ls, w_r0 + po3),
                          &px, &py, &pz, &pw);
            e9_transpose4(
                _mm_fmadd_ps(pz, m20, _mm_fmadd_ps(py, m10, _mm_mul_ps(px, m00))),
                _mm_fmadd_ps(pz, m21, _mm_fmadd_ps(py, m11, _mm_mul_ps(px, m01))),
                _mm_fmadd_ps(pz, m22, _mm_fmadd_ps(py, m12, _mm_mul_ps(m02, px))),
                _mm_fmadd_ps(pz, stz, _mm_fmadd_ps(py, sty, _mm_fmadd_ps(px, stx, pw))),
                &o0, &o1, &o2, &o3);
            e9_ls_st_f(ls, w_r0 + co0, o0); e9_ls_st_f(ls, w_r0 + co2, o2);
            e9_ls_st_f(ls, w_r0 + co1, o1); e9_ls_st_f(ls, w_r0 + co3, o3);
        }

        /* Stream world_row1 = p1 * [m | st], write in exact order (0, 2, 1, 3) */
        {
            __m128 px, py, pz, pw, o0, o1, o2, o3;
            e9_transpose4(e9_ls_ld_f(ls, w_r1 + po0), e9_ls_ld_f(ls, w_r1 + po1),
                          e9_ls_ld_f(ls, w_r1 + po2), e9_ls_ld_f(ls, w_r1 + po3),
                          &px, &py, &pz, &pw);
            e9_transpose4(
                _mm_fmadd_ps(pz, m20, _mm_fmadd_ps(py, m10, _mm_mul_ps(px, m00))),
                _mm_fmadd_ps(pz, m21, _mm_fmadd_ps(py, m11, _mm_mul_ps(m01, px))),
                _mm_fmadd_ps(pz, m22, _mm_fmadd_ps(py, m12, _mm_mul_ps(m02, px))),
                _mm_fmadd_ps(pz, stz, _mm_fmadd_ps(py, sty, _mm_fmadd_ps(stx, px, pw))),
                &o0, &o1, &o2, &o3);
            e9_ls_st_f(ls, w_r1 + co0, o0); e9_ls_st_f(ls, w_r1 + co2, o2);
            e9_ls_st_f(ls, w_r1 + co1, o1); e9_ls_st_f(ls, w_r1 + co3, o3);
        }
#endif

        /* Stream world_row2 = p2 * [m | st], write in exact order (0, 2, 1, 3) */
        {
            __m128 px, py, pz, pw, o0, o1, o2, o3;
            e9_transpose4(e9_ls_ld_f(ls, w_r2 + po0), e9_ls_ld_f(ls, w_r2 + po1),
                          e9_ls_ld_f(ls, w_r2 + po2), e9_ls_ld_f(ls, w_r2 + po3),
                          &px, &py, &pz, &pw);
            e9_transpose4(
                _mm_fmadd_ps(pz, m20, _mm_fmadd_ps(py, m10, _mm_mul_ps(px, m00))),
                _mm_fmadd_ps(pz, m21, _mm_fmadd_ps(py, m11, _mm_mul_ps(px, m01))),
                _mm_fmadd_ps(pz, m22, _mm_fmadd_ps(py, m12, _mm_mul_ps(px, m02))),
                _mm_fmadd_ps(pz, stz, _mm_fmadd_ps(py, sty, _mm_fmadd_ps(px, stx, pw))),
                &o0, &o1, &o2, &o3);
            e9_ls_st_f(ls, w_r2 + co0, o0); e9_ls_st_f(ls, w_r2 + co2, o2);
            e9_ls_st_f(ls, w_r2 + co1, o1); e9_ls_st_f(ls, w_r2 + co3, o3);
        }
    }

    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(count + 1);
    return 1;
}

static inline int spu_nk_e9D68_9C18(spu_context* ctx) {
    return spu_nk_e9D68_9C18_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Kernel 4: e9D68::0000C7A0 -> 0000C880 (2.53% of w2)
 *   4-lane cubic spline curve evaluator + conditional additive blend.
 *   Preserves exact 3-stage pipeline read/write ordering.
 *   Optimizations: reuses slots0_peek, caches masked output addresses, drops
 *   redundant spu__xfq on already-clamped old_dst, shift-based flag masks,
 *   and LS prefetching ahead.
 * ============================================================================ */
typedef struct {
    __m128 u;
    __m128 c0, c1, c2, c3;
} e9_c7_s2;

static inline __attribute__((always_inline)) __m128 e9_c7_gather_w0(
    const uint8_t* __restrict ls, uint32_t dst_base, __m128i offs)
{
    uint32_t w0 = e9_ls_ld_be32(ls, dst_base + (uint32_t)_mm_extract_epi32(offs, 0));
    uint32_t w1 = e9_ls_ld_be32(ls, dst_base + (uint32_t)_mm_extract_epi32(offs, 1));
    uint32_t w2 = e9_ls_ld_be32(ls, dst_base + (uint32_t)_mm_extract_epi32(offs, 2));
    uint32_t w3 = e9_ls_ld_be32(ls, dst_base + (uint32_t)_mm_extract_epi32(offs, 3));
    return spu__xfq(_mm_castsi128_ps(_mm_setr_epi32((int)w0, (int)w1, (int)w2, (int)w3)));
}

__attribute__((noinline)) static int spu_nk_e9D68_C7A0_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata_c7a0(ls), 0)) return 0;

    int32_t N = (int32_t)r3_in._u32[0] >> 16;
    if (__builtin_expect(N < 1 || N > 4096, 0)) return 0;
    int32_t K = (int32_t)(int16_t)(r3_in._u32[1] & 0xFFFFu);
    if (__builtin_expect(K < 0 || K > 1024, 0)) return 0;

    u128 r5_in = spu_rotqbyi(r3_in, 2);
    uint32_t desc_addr = (spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0]) & 0x3FFF0u;
    uint32_t base      = (uint32_t)(spu_andhi(r5_in, -16)._u32[0] + spu_rotqby(r4_in, r5_in)._u32[0]);
    uint32_t dst_base  = e9_ls_ld_be32(ls, desc_addr + 0x20u);

    uint32_t stride = (r3_in._u32[0] >> 14) & ~3u;
    uint32_t p0 = base;
    uint32_t p1 = p0 + stride;
    uint32_t p2 = p1 + stride;
    uint32_t p3 = p2 + stride;
    uint32_t p4 = p3 + ((K > 1) ? stride : 0u);
    uint32_t p5 = p4 + ((K > 2) ? stride : 0u);
    uint32_t ctable_base = p5 + ((K > 3) ? stride : 0u);
    uint32_t cstep = (uint32_t)K << 6;
    uint32_t clan  = (uint32_t)K << 4;
    __m128i c_off = _mm_setr_epi32(
        (int)ctable_base,
        (int)(ctable_base + clan),
        (int)(ctable_base + clan * 2u),
        (int)(ctable_base + clan * 3u));
    const __m128i cstep_v  = _mm_set1_epi32((int)cstep);
    const __m128  k_7fff   = _mm_castsi128_ps(_mm_set1_epi32(0x7F7FFFFF));
    const __m128i mask_off = _mm_set1_epi32(0x3FFFC);
    const __m128i mask_2   = _mm_set1_epi32(2);
    const __m128i three    = _mm_set1_epi32(3);

    /* Guard: if group 0 has flag2 set (bit 1), it reads caller's stale ctx->gpr[30]. */
    __m128i slots0_peek = e9_ls_ld_i(ls, p0);
    if (__builtin_expect(!_mm_testz_si128(slots0_peek, mask_2), 0)) return 0;

    int32_t B = (N + 3) >> 2;
    typedef struct {
        __m128i slots;
        __m128  val, t0, k0, k1, k2;
    } c7_s1_t;

    __m128i slots_prev2;
    c7_s1_t s1_prev1;
    e9_c7_s2 s2_prev2;
    __m128 prev_r30 = _mm_setzero_ps();

    #define E9_C7_DO_S1_SLOTS(dst_s1, slots_val, off_val) do { \
        uint32_t _off = (off_val); \
        (dst_s1).slots = (slots_val); \
        __m128 _t0 = e9_ls_ld_f(ls, p1 + _off); \
        __m128 _t1 = e9_ls_ld_f(ls, p2 + _off); \
        (dst_s1).t0 = _t0; \
        (dst_s1).k0 = (K > 1) ? e9_ls_ld_f(ls, p3 + _off) : k_7fff; \
        (dst_s1).k1 = (K > 2) ? e9_ls_ld_f(ls, p4 + _off) : k_7fff; \
        (dst_s1).k2 = (K > 3) ? e9_ls_ld_f(ls, p5 + _off) : k_7fff; \
        __m128 _raw = e9_c7_gather_w0(ls, dst_base, _mm_srli_epi32((dst_s1).slots, 16)); \
        __m128 _mlo = _mm_cmpgt_ps(_t0, _raw); \
        __m128 _mhi = _mm_cmpgt_ps(_raw, _t1); \
        (dst_s1).val = _mm_blendv_ps(_mm_blendv_ps(_raw, _t0, _mlo), _t1, _mhi); \
    } while (0)

    #define E9_C7_DO_S1(dst_s1, off_val) do { \
        uint32_t _off_s = (off_val); \
        E9_C7_DO_S1_SLOTS(dst_s1, e9_ls_ld_i(ls, p0 + _off_s), _off_s); \
    } while (0)

    #define E9_C7_DO_S2(dst_s2, in_s1) do { \
        __m128 _c0 = _mm_cmpgt_ps((in_s1).k0, (in_s1).val); \
        __m128 _c1 = _mm_cmpgt_ps((in_s1).k1, (in_s1).val); \
        __m128 _c2 = _mm_cmpgt_ps((in_s1).k2, (in_s1).val); \
        __m128i _seg = _mm_add_epi32(three, _mm_add_epi32(_mm_castps_si128(_c2), \
                       _mm_add_epi32(_mm_castps_si128(_c0), _mm_castps_si128(_c1)))); \
        __m128i _caddr = _mm_add_epi32(_mm_slli_epi32(_seg, 4), c_off); \
        c_off = _mm_add_epi32(c_off, cstep_v); \
        __m128 _knot = _mm_blendv_ps(_mm_blendv_ps(_mm_blendv_ps((in_s1).k2, (in_s1).k1, _c2), (in_s1).k0, _c1), (in_s1).t0, _c0); \
        (dst_s2).u = spu__xfq(_mm_sub_ps((in_s1).val, _knot)); \
        e9_transpose4( \
            e9_ls_ld_f(ls, (uint32_t)_mm_extract_epi32(_caddr, 0)), \
            e9_ls_ld_f(ls, (uint32_t)_mm_extract_epi32(_caddr, 1)), \
            e9_ls_ld_f(ls, (uint32_t)_mm_extract_epi32(_caddr, 2)), \
            e9_ls_ld_f(ls, (uint32_t)_mm_extract_epi32(_caddr, 3)), \
            &(dst_s2).c0, &(dst_s2).c1, &(dst_s2).c2, &(dst_s2).c3); \
    } while (0)

    #define E9_C7_DO_S3_LOAD(in_slots, a0, a1, a2, a3, old_dst) do { \
        __m128i _oo = _mm_and_si128((in_slots), mask_off); \
        (a0) = (dst_base + (uint32_t)_mm_cvtsi128_si32(_oo))    & 0x3FFF0u; \
        (a1) = (dst_base + (uint32_t)_mm_extract_epi32(_oo, 1)) & 0x3FFF0u; \
        (a2) = (dst_base + (uint32_t)_mm_extract_epi32(_oo, 2)) & 0x3FFF0u; \
        (a3) = (dst_base + (uint32_t)_mm_extract_epi32(_oo, 3)) & 0x3FFF0u; \
        uint32_t _w0 = e9_ptr_ld_be32(ls + (a0)); \
        uint32_t _w1 = e9_ptr_ld_be32(ls + (a1)); \
        uint32_t _w2 = e9_ptr_ld_be32(ls + (a2)); \
        uint32_t _w3 = e9_ptr_ld_be32(ls + (a3)); \
        (old_dst) = spu__xfq(_mm_castsi128_ps(_mm_setr_epi32((int)_w0, (int)_w1, (int)_w2, (int)_w3))); \
    } while (0)

    #define E9_C7_DO_S3_WRITE(in_slots, in_s2, a0, a1, a2, a3, old_dst) do { \
        __m128 _f1 = _mm_castsi128_ps(_mm_srai_epi32(_mm_slli_epi32((in_slots), 31), 31)); \
        __m128 _f2 = _mm_castsi128_ps(_mm_srai_epi32(_mm_slli_epi32((in_slots), 30), 31)); \
        __m128 _acc = _mm_add_ps(spu__xfq(_mm_and_ps(prev_r30, _f2)), _mm_and_ps((old_dst), _f1)); \
        __m128 _h = _mm_fmadd_ps((in_s2).u, (in_s2).c0, (in_s2).c1); \
        _h = _mm_fmadd_ps(_h, (in_s2).u, (in_s2).c2); \
        _h = _mm_fmadd_ps(_h, (in_s2).u, (in_s2).c3); \
        prev_r30 = _mm_add_ps(_h, _acc); \
        __m128i _be = _mm_shuffle_epi8(_mm_castps_si128(prev_r30), e9_bswap_mask()); \
        _mm_store_si128((__m128i*)(ls + (a0)), _be); \
        _mm_store_si128((__m128i*)(ls + (a1)), _mm_bsrli_si128(_be, 4)); \
        _mm_store_si128((__m128i*)(ls + (a2)), _mm_bsrli_si128(_be, 8)); \
        _mm_store_si128((__m128i*)(ls + (a3)), _mm_bsrli_si128(_be, 12)); \
    } while (0)

    if (B == 1) {
        c7_s1_t s1_0;
        e9_c7_s2 s2_0;
        uint32_t a0, a1, a2, a3; __m128 od;
        E9_C7_DO_S1_SLOTS(s1_0, slots0_peek, 0u);
        E9_C7_DO_S2(s2_0, s1_0);
        E9_C7_DO_S3_LOAD(s1_0.slots, a0, a1, a2, a3, od);
        E9_C7_DO_S3_WRITE(s1_0.slots, s2_0, a0, a1, a2, a3, od);
    } else {
        c7_s1_t s1_0;
        E9_C7_DO_S1_SLOTS(s1_0, slots0_peek, 0u);
        slots_prev2 = s1_0.slots;
        E9_C7_DO_S1(s1_prev1, 16u);
        E9_C7_DO_S2(s2_prev2, s1_0);

        for (int32_t t = 2; t < B; t++) {
            if (__builtin_expect(B >= 64, 0) && t + 4 < B) {
                uint32_t poff = (uint32_t)(t + 4) * 16u;
                _mm_prefetch((const char*)(ls + ((p0 + poff) & 0x3FFF0u)), _MM_HINT_T0);
                _mm_prefetch((const char*)(ls + ((p1 + poff) & 0x3FFF0u)), _MM_HINT_T0);
            }
            uint32_t a0, a1, a2, a3; __m128 od;
            c7_s1_t s1_cur;
            e9_c7_s2 s2_prev1;
            E9_C7_DO_S3_LOAD(slots_prev2, a0, a1, a2, a3, od);
            E9_C7_DO_S1(s1_cur, (uint32_t)t * 16u);
            E9_C7_DO_S2(s2_prev1, s1_prev1);
            E9_C7_DO_S3_WRITE(slots_prev2, s2_prev2, a0, a1, a2, a3, od);
            slots_prev2 = s1_prev1.slots;
            s1_prev1 = s1_cur;
            s2_prev2 = s2_prev1;
        }

        {
            uint32_t a0, a1, a2, a3; __m128 od;
            e9_c7_s2 s2_last;
            E9_C7_DO_S3_LOAD(slots_prev2, a0, a1, a2, a3, od);
            E9_C7_DO_S2(s2_last, s1_prev1);
            E9_C7_DO_S3_WRITE(slots_prev2, s2_prev2, a0, a1, a2, a3, od);
            E9_C7_DO_S3_LOAD(s1_prev1.slots, a0, a1, a2, a3, od);
            E9_C7_DO_S3_WRITE(s1_prev1.slots, s2_last, a0, a1, a2, a3, od);
        }
    }

    #undef E9_C7_DO_S1_SLOTS
    #undef E9_C7_DO_S1
    #undef E9_C7_DO_S2
    #undef E9_C7_DO_S3_LOAD
    #undef E9_C7_DO_S3_WRITE

    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(B + 2);
    return 1;
}

static inline int spu_nk_e9D68_C7A0(spu_context* ctx) {
    return spu_nk_e9D68_C7A0_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Shared FSM mask table for masked quadword copies (D170 / 7F18)
 * ============================================================================ */
static inline __attribute__((always_inline)) __m128i e9_fsm_nibble(uint32_t nib) {
    static const __attribute__((aligned(16))) uint32_t k_fsm[16][4] = {
        { 0u,          0u,          0u,          0u          },
        { 0u,          0u,          0u,          0xFFFFFFFFu },
        { 0u,          0u,          0xFFFFFFFFu, 0u          },
        { 0u,          0u,          0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0u,          0xFFFFFFFFu, 0u,          0u          },
        { 0u,          0xFFFFFFFFu, 0u,          0xFFFFFFFFu },
        { 0u,          0xFFFFFFFFu, 0xFFFFFFFFu, 0u          },
        { 0u,          0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0xFFFFFFFFu, 0u,          0u,          0u          },
        { 0xFFFFFFFFu, 0u,          0u,          0xFFFFFFFFu },
        { 0xFFFFFFFFu, 0u,          0xFFFFFFFFu, 0u          },
        { 0xFFFFFFFFu, 0u,          0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0xFFFFFFFFu, 0xFFFFFFFFu, 0u,          0u          },
        { 0xFFFFFFFFu, 0xFFFFFFFFu, 0u,          0xFFFFFFFFu },
        { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u          },
        { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
    };
    return _mm_load_si128((const __m128i*)k_fsm[nib & 0xFu]);
}

/* ============================================================================
 * Kernel 6: e9D68::00007CC0 -> 00007D00 (35,350,208 PGO block counts — #1 in ovl 209!)
 *   Joint bitmask scanner & packed-index table builder.
 *   Optimizations:
 *     - Eliminates dead r19_hw/r29/r30/r2_v/r3_w0/r3_neg work
 *     - Defers exit-only GPR builds (r15, r19, r24, r27, r28) out of the hot loop
 *     - Precomputed k_r24_idx[5]/k_r24_b4[5] (iter 2+) & k_r10_idx[16]/k_r10_b4[16]
 *       eliminate dynamic shufb LUT/OR, paddd, pshufb(r11), pxor, and psllw
 *     - Raw-BE r31_be/r32_be/r25_be + pblendvb drops 2 bswaps + 2 bitwise ops/iter
 *     - Branchless clz((clz_in << 1) | 1u) - 15u and 16-entry popcount LUT
 * ============================================================================ */
static inline __attribute__((always_inline)) int e9_check_rodata_7cc0(const uint8_t* ls) {
    static const __attribute__((aligned(16))) uint8_t k_e830[16] = {
        0x00,0x00,0x00,0x00, 0xFF,0xFF,0xFF,0x03, 0xFF,0x03,0x03,0x02, 0x03,0x02,0x01,0x01
    };
    static const __attribute__((aligned(16))) uint8_t k_e630[16] = {
        0x80,0x1C,0x80,0x0C, 0x80,0x18,0x80,0x08, 0x80,0x14,0x80,0x04, 0x80,0x10,0x80,0x00
    };
    static const __attribute__((aligned(16))) uint8_t k_e5a0[16] = {
        0x02,0x03,0x06,0x07, 0x0A,0x0B,0x0E,0x0F, 0x12,0x13,0x16,0x17, 0x1A,0x1B,0x1E,0x1F
    };
    static const __attribute__((aligned(16))) uint8_t k_e4f0[16] = {
        0x04,0x05,0x06,0x07, 0x10,0x11,0x12,0x13, 0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80
    };
    __m128i d = _mm_or_si128(
        _mm_or_si128(
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE830u)), _mm_load_si128((const __m128i*)k_e830)),
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE630u)), _mm_load_si128((const __m128i*)k_e630))),
        _mm_or_si128(
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE5A0u)), _mm_load_si128((const __m128i*)k_e5a0)),
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE4F0u)), _mm_load_si128((const __m128i*)k_e4f0))));
    return _mm_testz_si128(d, d);
}

__attribute__((noinline)) static int spu_nk_e9D68_7CC0(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    if (__builtin_expect(!e9_check_rodata_7cc0(ls), 0)) return 0;

    static const __attribute__((aligned(16))) uint32_t k_r8[4] = {
        0x801C800Cu, 0x80188008u, 0x80148004u, 0x80108000u
    };
    typedef struct __attribute__((aligned(16))) {
        uint32_t k_r24_idx[5][4];
        uint32_t k_r24_b4[5][4];
        uint32_t k_r10_idx_be[16][4];
        uint32_t k_r10_b4_be[16][4];
        uint32_t k_r14_shr_be[16][4];
        uint32_t k_r17_rot[16][4];
        uint32_t k_r6_rot[16][4];
        uint8_t k_pc4[16];
        int8_t k_shl_win[32];
    } e9_7cc0_tables;
    static const e9_7cc0_tables k_t = {
        {
        { 0x831F830Fu, 0x831B830Bu, 0x83178307u, 0x83138303u }, /* c=0  */
        { 0x83238313u, 0x831F830Fu, 0x831B830Bu, 0x83178307u }, /* c=4  */
        { 0x83278317u, 0x83238313u, 0x831F830Fu, 0x831B830Bu }, /* c=8  */
        { 0x832B831Bu, 0x83278317u, 0x83238313u, 0x831F830Fu }, /* c=12 */
        { 0x832F831Fu, 0x832B831Bu, 0x83278317u, 0x83238313u }, /* c=16 */
    },
        {
        { 0x00E00060u, 0x00C00040u, 0x00A00020u, 0x00800000u }, /* c=0  */
        { 0x00000080u, 0x00E00060u, 0x00C00040u, 0x00A00020u }, /* c=4  */
        { 0x002000A0u, 0x00000080u, 0x00E00060u, 0x00C00040u }, /* c=8  */
        { 0x004000C0u, 0x002000A0u, 0x00000080u, 0x00E00060u }, /* c=12 */
        { 0x006000E0u, 0x004000C0u, 0x002000A0u, 0x00000080u }, /* c=16 */
    },
        {
        { 0x04050001u, 0x0C0D0809u, 0x14151011u, 0x1C1D1819u },
        { 0x09040500u, 0x110C0D08u, 0x19141510u, 0x011C1D18u },
        { 0x08090405u, 0x10110C0Du, 0x18191415u, 0x00011C1Du },
        { 0x0D080904u, 0x1510110Cu, 0x1D181914u, 0x0500011Cu },
        { 0x0C0D0809u, 0x14151011u, 0x1C1D1819u, 0x04050001u },
        { 0x110C0D08u, 0x19141510u, 0x011C1D18u, 0x09040500u },
        { 0x10110C0Du, 0x18191415u, 0x00011C1Du, 0x08090405u },
        { 0x1510110Cu, 0x1D181914u, 0x0500011Cu, 0x0D080904u },
        { 0x14151011u, 0x1C1D1819u, 0x04050001u, 0x0C0D0809u },
        { 0x19141510u, 0x011C1D18u, 0x09040500u, 0x110C0D08u },
        { 0x18191415u, 0x00011C1Du, 0x08090405u, 0x10110C0Du },
        { 0x1D181914u, 0x0500011Cu, 0x0D080904u, 0x1510110Cu },
        { 0x1C1D1819u, 0x04050001u, 0x0C0D0809u, 0x14151011u },
        { 0x011C1D18u, 0x09040500u, 0x110C0D08u, 0x19141510u },
        { 0x00011C1Du, 0x08090405u, 0x10110C0Du, 0x18191415u },
        { 0x0500011Cu, 0x0D080904u, 0x1510110Cu, 0x1D181914u },
    },
        {
        { 0x00000000u, 0x00000000u, 0x80808080u, 0x80808080u },
        { 0x00000000u, 0x80000000u, 0x80808080u, 0x00808080u },
        { 0x00000000u, 0x80800000u, 0x80808080u, 0x00008080u },
        { 0x00000000u, 0x80808000u, 0x80808080u, 0x00000080u },
        { 0x00000000u, 0x80808080u, 0x80808080u, 0x00000000u },
        { 0x80000000u, 0x80808080u, 0x00808080u, 0x00000000u },
        { 0x80800000u, 0x80808080u, 0x00008080u, 0x00000000u },
        { 0x80808000u, 0x80808080u, 0x00000080u, 0x00000000u },
        { 0x80808080u, 0x80808080u, 0x00000000u, 0x00000000u },
        { 0x80808080u, 0x00808080u, 0x00000000u, 0x80000000u },
        { 0x80808080u, 0x00008080u, 0x00000000u, 0x80800000u },
        { 0x80808080u, 0x00000080u, 0x00000000u, 0x80808000u },
        { 0x80808080u, 0x00000000u, 0x00000000u, 0x80808080u },
        { 0x00808080u, 0x00000000u, 0x80000000u, 0x80808080u },
        { 0x00008080u, 0x00000000u, 0x80800000u, 0x80808080u },
        { 0x00000080u, 0x00000000u, 0x80808000u, 0x80808080u },
    },
        {
        { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0xFFFFFF00u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0xFFFF0000u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0xFF000000u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0xFFFFFF00u, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0xFFFF0000u, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0xFF000000u, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0xFFFFFF00u, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0xFFFF0000u, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0xFF000000u, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0x00000000u, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0x00000000u, 0xFFFFFF00u },
        { 0x00000000u, 0x00000000u, 0x00000000u, 0xFFFF0000u },
        { 0x00000000u, 0x00000000u, 0x00000000u, 0xFF000000u },
    },
        {
        { 0x04040404u, 0xFFFFFF07u, 0xFF070706u, 0x07060505u },
        { 0x040404FFu, 0xFFFF07FFu, 0x07070607u, 0x06050504u },
        { 0x0404FFFFu, 0xFF07FF07u, 0x07060706u, 0x05050404u },
        { 0x04FFFFFFu, 0x07FF0707u, 0x06070605u, 0x05040404u },
        { 0xFFFFFF07u, 0xFF070706u, 0x07060505u, 0x04040404u },
        { 0xFFFF07FFu, 0x07070607u, 0x06050504u, 0x040404FFu },
        { 0xFF07FF07u, 0x07060706u, 0x05050404u, 0x0404FFFFu },
        { 0x07FF0707u, 0x06070605u, 0x05040404u, 0x04FFFFFFu },
        { 0xFF070706u, 0x07060505u, 0x04040404u, 0xFFFFFF07u },
        { 0x07070607u, 0x06050504u, 0x040404FFu, 0xFFFF07FFu },
        { 0x07060706u, 0x05050404u, 0x0404FFFFu, 0xFF07FF07u },
        { 0x06070605u, 0x05040404u, 0x04FFFFFFu, 0x07FF0707u },
        { 0x07060505u, 0x04040404u, 0xFFFFFF07u, 0xFF070706u },
        { 0x06050504u, 0x040404FFu, 0xFFFF07FFu, 0x07070607u },
        { 0x05050404u, 0x0404FFFFu, 0xFF07FF07u, 0x07060706u },
        { 0x05040404u, 0x04FFFFFFu, 0x07FF0707u, 0x06070605u },
    },
        {
        { 0x00000000u, 0xFFFFFF03u, 0xFF030302u, 0x03020101u },
        { 0x000000FFu, 0xFFFF03FFu, 0x03030203u, 0x02010100u },
        { 0x0000FFFFu, 0xFF03FF03u, 0x03020302u, 0x01010000u },
        { 0x00FFFFFFu, 0x03FF0303u, 0x02030201u, 0x01000000u },
        { 0xFFFFFF03u, 0xFF030302u, 0x03020101u, 0x00000000u },
        { 0xFFFF03FFu, 0x03030203u, 0x02010100u, 0x000000FFu },
        { 0xFF03FF03u, 0x03020302u, 0x01010000u, 0x0000FFFFu },
        { 0x03FF0303u, 0x02030201u, 0x01000000u, 0x00FFFFFFu },
        { 0xFF030302u, 0x03020101u, 0x00000000u, 0xFFFFFF03u },
        { 0x03030203u, 0x02010100u, 0x000000FFu, 0xFFFF03FFu },
        { 0x03020302u, 0x01010000u, 0x0000FFFFu, 0xFF03FF03u },
        { 0x02030201u, 0x01000000u, 0x00FFFFFFu, 0x03FF0303u },
        { 0x03020101u, 0x00000000u, 0xFFFFFF03u, 0xFF030302u },
        { 0x02010100u, 0x000000FFu, 0xFFFF03FFu, 0x03030203u },
        { 0x01010000u, 0x0000FFFFu, 0xFF03FF03u, 0x03020302u },
        { 0x01000000u, 0x00FFFFFFu, 0x03FF0303u, 0x02030201u },
    },
        { 0,1,1,2, 1,2,2,3, 1,2,2,3, 2,3,3,4 },
        {
        -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1,
         0, 1, 2, 3,  4, 5, 6, 7,  8, 9,10,11, 12,13,14,15
    }
    };
    static const __attribute__((aligned(16))) uint32_t k_r14_shr[16][4] = {
        { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00FFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x0000FFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x000000FFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x00FFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x0000FFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x000000FFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0x00FFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0x0000FFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0x000000FFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0x00000000u, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0x00000000u, 0x00FFFFFFu },
        { 0x00000000u, 0x00000000u, 0x00000000u, 0x0000FFFFu },
        { 0x00000000u, 0x00000000u, 0x00000000u, 0x000000FFu },
    };
    const __m128i bswap    = e9_bswap_mask();
    const __m128i r9_shuf  = _mm_setr_epi8(0,1,0,1, 0,1,0,1, 0,1,0,1, 0,1,0,1);
    const __m128i r11_shuf = _mm_setr_epi8(0,-1,0,-1, 0,-1,0,-1, 0,-1,0,-1, 0,-1,0,-1);
    const __m128i k_r4_rev = _mm_setr_epi8(12,13,14,15, 8,9,10,11, 4,5,6,7, 0,1,2,3);
    const __m128i k_r26_shuf = _mm_setr_epi8(15,-1,-1,-1, 11,12,13,14, 7,8,9,10, 3,4,5,6);
    const __m128i k_pop_lut = _mm_setr_epi8(0,1,1,2, 1,2,2,3, 1,2,2,3, 2,3,3,4);
    const __m128i k_0f   = _mm_set1_epi8(0x0F);
    const __m128i k_ffff = _mm_set1_epi32(0xFFFF);
    const __m128i k_zero = _mm_setzero_si128();

    u128 r3 = ctx->gpr[3];
    __m128i r4_rev = _mm_shuffle_epi8(e9_u128_ld(ctx->gpr[4]), k_r4_rev);
    __m128i r5_v   = e9_u128_ld(ctx->gpr[5]);
    __m128i r20    = e9_u128_ld(ctx->gpr[20]);
    __m128i r21    = e9_u128_ld(ctx->gpr[21]);
    __m128i r22    = e9_u128_ld(ctx->gpr[22]);
    __m128i r23    = e9_u128_ld(ctx->gpr[23]);
    __m128i r24_0  = e9_u128_ld(ctx->gpr[24]);
    __m128i r16    = k_zero;
    __m128i r18    = k_zero;
    __m128i r13    = k_zero;
    __m128i r25_be = k_zero;
    __m128i r26    = k_zero;
    __m128i r31_be = k_zero;
    __m128i r32_be = k_zero;

    uint32_t prev_r15_0 = 0xFFFFFFFFu;
    uint32_t prev_r15_1 = 0xFFFFFFFFu;
    uint32_t iters      = 1u;
    uint16_t base_hw    = 0u;
    uint32_t prev_shift = 0u;
    uint32_t prev_pc_hi = 0u;
    uint32_t last_r5_w0 = 0u;
    uint32_t last_r28_cnt = 0u;
    uint32_t last_shift = 0u;

    /* Peel iter 1 out of the loop (removes iters==1 branch & prev_r15_0==0 check,
     * and drops r24_0 / k_r8 / e9_shufb_m from inside the hot loop). */
    {
        uint32_t gbb = (~(uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(r4_rev, k_zero))) & 0xFFFFu;
        uint32_t b0  = (uint32_t)_mm_extract_epi8(r4_rev, 15);
        r26 = _mm_shuffle_epi8(r4_rev, k_r26_shuf);

        uint32_t r5_w0  = (uint32_t)_mm_cvtsi128_si32(r5_v);
        uint32_t r5_neg = (0u - r5_w0) & 15u;
        uint32_t r28_w0_pre = (b0 >> 1) & 7u;

        __m128i r24_eff = _mm_add_epi32(r24_0, _mm_load_si128((const __m128i*)k_r8));
        r20 = e9_shufb_m(r21, r20, r24_eff);

        uint32_t pc_hi   = (uint32_t)k_t.k_pc4[b0 >> 4];
        uint32_t r28_cnt = pc_hi << 2;
        uint32_t clz_in  = 32767u & gbb;
        uint32_t shift_bytes = (uint32_t)__builtin_clz((clz_in << 1) | 1u) - 15u;

        prev_r15_1 = gbb;

        __m128i r25_ah = r20;
        uint32_t r30_w0 = b0 >> 5;
        r31_be = _mm_load_si128((const __m128i*)(ls + (r5_w0 & 0x3FFF0u)));
        __m128i r27_be = _mm_load_si128((const __m128i*)k_t.k_r14_shr_be[r5_w0 & 15u]);

        __m128i r10_idx = _mm_load_si128((const __m128i*)k_t.k_r10_idx_be[r5_neg]);
        __m128i r10_b4  = _mm_load_si128((const __m128i*)k_t.k_r10_b4_be[r5_neg]);
        r32_be = _mm_blendv_epi8(_mm_shuffle_epi8(r22, r10_idx), _mm_shuffle_epi8(r23, r10_idx), r10_b4);

        {
            __m128i hi16 = _mm_srli_epi32(r25_ah, 16);
            __m128i lo16 = _mm_and_si128(r25_ah, k_ffff);
            r22 = _mm_mullo_epi32(hi16, _mm_set1_epi32(48));
            r23 = _mm_mullo_epi32(lo16, _mm_set1_epi32(48));
        }

        r20 = _mm_load_si128((const __m128i*)k_t.k_r17_rot[r28_w0_pre]);
        r4_rev = _mm_shuffle_epi8(r4_rev, _mm_loadu_si128((const __m128i*)(k_t.k_shl_win + (16u - shift_bytes))));
        uint32_t r21_sh = (r30_w0 - r28_cnt) & 15u;
        r25_be = _mm_blendv_epi8(r31_be, r32_be, r27_be);
        _mm_store_si128((__m128i*)(ls + ((r5_w0 + 0x10u) & 0x3FFF0u)), r32_be);
        r21 = _mm_load_si128((const __m128i*)k_t.k_r6_rot[r21_sh]);
        _mm_store_si128((__m128i*)(ls + (r5_w0 & 0x3FFF0u)), r25_be);

        r13  = _mm_add_epi8(
            _mm_shuffle_epi8(k_pop_lut, _mm_and_si128(r26, k_0f)),
            _mm_shuffle_epi8(k_pop_lut, _mm_and_si128(_mm_srli_epi16(r26, 4), k_0f)));
        /* r18 stays k_zero after iter 1 (matching ref: r18 = old_r13 << 1 = 0). */

        prev_shift   = shift_bytes;
        prev_pc_hi   = pc_hi;
        last_r5_w0   = r5_w0;
        last_r28_cnt = r28_cnt;
        last_shift   = shift_bytes;
    }

    for (;;) {
        iters++;
        uint32_t gbb = (~(uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(r4_rev, k_zero))) & 0xFFFFu;
        uint32_t b0  = (uint32_t)_mm_extract_epi8(r4_rev, 15);
        r26 = _mm_shuffle_epi8(r4_rev, k_r26_shuf);

        uint32_t r5_w0  = (uint32_t)_mm_cvtsi128_si32(r5_v);
        uint32_t r5_neg = (0u - r5_w0) & 15u;
        uint32_t r28_w0_pre = (b0 >> 1) & 7u;

        __m128i idx24 = _mm_load_si128((const __m128i*)k_t.k_r24_idx[prev_pc_hi]);
        __m128i b4_24 = _mm_load_si128((const __m128i*)k_t.k_r24_b4[prev_pc_hi]);
        r20 = _mm_blendv_epi8(_mm_shuffle_epi8(r21, idx24), _mm_shuffle_epi8(r20, idx24), b4_24);

        uint32_t pc_hi   = (uint32_t)k_t.k_pc4[b0 >> 4];
        uint32_t r28_cnt = pc_hi << 2;
        uint32_t clz_in  = 32767u & gbb;
        uint32_t shift_bytes = (uint32_t)__builtin_clz((clz_in << 1) | 1u) - 15u;

        prev_r15_0 = prev_r15_1;
        prev_r15_1 = gbb;

        __m128i r25_ah = _mm_add_epi16(r20, r16);
        uint32_t r30_w0 = b0 >> 5;
        r31_be = _mm_load_si128((const __m128i*)(ls + (r5_w0 & 0x3FFF0u)));
        __m128i r27_be = _mm_load_si128((const __m128i*)k_t.k_r14_shr_be[r5_w0 & 15u]);

        __m128i r10_idx = _mm_load_si128((const __m128i*)k_t.k_r10_idx_be[r5_neg]);
        __m128i r10_b4  = _mm_load_si128((const __m128i*)k_t.k_r10_b4_be[r5_neg]);
        r32_be = _mm_blendv_epi8(_mm_shuffle_epi8(r22, r10_idx), _mm_shuffle_epi8(r23, r10_idx), r10_b4);

        {
            __m128i hi16 = _mm_srli_epi32(r25_ah, 16);
            __m128i lo16 = _mm_and_si128(r25_ah, k_ffff);
            r22 = _mm_mullo_epi32(hi16, _mm_set1_epi32(48));
            r23 = _mm_mullo_epi32(lo16, _mm_set1_epi32(48));
        }

        r20 = _mm_load_si128((const __m128i*)k_t.k_r17_rot[r28_w0_pre]);
        r4_rev = _mm_shuffle_epi8(r4_rev, _mm_loadu_si128((const __m128i*)(k_t.k_shl_win + (16u - shift_bytes))));
        uint32_t r21_sh = (r30_w0 - r28_cnt) & 15u;
        r25_be = _mm_blendv_epi8(r31_be, r32_be, r27_be);
        _mm_store_si128((__m128i*)(ls + ((r5_w0 + 0x10u) & 0x3FFF0u)), r32_be);
        base_hw = (uint16_t)(base_hw + (uint16_t)(prev_shift << 3));
        r16 = _mm_set1_epi16((int16_t)base_hw);
        r21 = _mm_load_si128((const __m128i*)k_t.k_r6_rot[r21_sh]);
        _mm_store_si128((__m128i*)(ls + (r5_w0 & 0x3FFF0u)), r25_be);

        r5_v = _mm_add_epi32(r18, r5_v);
        r18  = _mm_slli_epi32(r13, 1);
        r13  = _mm_add_epi8(
            _mm_shuffle_epi8(k_pop_lut, _mm_and_si128(r26, k_0f)),
            _mm_shuffle_epi8(k_pop_lut, _mm_and_si128(_mm_srli_epi16(r26, 4), k_0f)));

        prev_shift   = shift_bytes;
        prev_pc_hi   = pc_hi;
        last_r5_w0   = r5_w0;
        last_r28_cnt = r28_cnt;
        last_shift   = shift_bytes;

        if (prev_r15_0 == 0u) break;
    }

    int16_t s3_0 = (int16_t)(r3._u16[0]);
    int16_t s3_2 = (int16_t)(r3._u16[2]);
    int16_t s3_4 = (int16_t)(r3._u16[4]);
    int16_t s3_6 = (int16_t)(r3._u16[6]);
    __m128i r2_end = _mm_setr_epi32((int32_t)s3_0 * 48, (int32_t)s3_2 * 48, (int32_t)s3_4 * 48, (int32_t)s3_6 * 48);
    uint32_t r5_w0 = (uint32_t)_mm_cvtsi128_si32(r5_v);
    __m128i r6_end = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r5_w0 & 0x3FFF0u))), bswap);
    __m128i r3_end = _mm_load_si128((const __m128i*)k_r14_shr[r5_w0 & 15u]);
    r2_end = _mm_shuffle_epi8(r2_end, r9_shuf);
    r2_end = e9_selb_v(r6_end, r2_end, r3_end);
    _mm_store_si128((__m128i*)(ls + (r5_w0 & 0x3FFF0u)), _mm_shuffle_epi8(r2_end, bswap));

    ctx->gpr[2]  = e9_u128_st(r2_end);
    ctx->gpr[3]  = e9_u128_st(r3_end);
    ctx->gpr[4]  = e9_u128_st(_mm_shuffle_epi8(r4_rev, k_r4_rev));
    ctx->gpr[5]  = e9_u128_st(r5_v);
    ctx->gpr[6]  = e9_u128_st(r6_end);
    ctx->gpr[13] = e9_u128_st(r13);
    ctx->gpr[15] = e9_u128_st(_mm_setr_epi32((int)prev_r15_0, (int)prev_r15_1, 0, 0));
    ctx->gpr[16] = e9_u128_st(r16);
    ctx->gpr[18] = e9_u128_st(r18);
    ctx->gpr[19] = e9_u128_st(_mm_setr_epi32((int)last_shift, 16, 16, 16));
    ctx->gpr[20] = e9_u128_st(r20);
    ctx->gpr[21] = e9_u128_st(r21);
    ctx->gpr[22] = e9_u128_st(r22);
    ctx->gpr[23] = e9_u128_st(r23);
    ctx->gpr[24] = e9_u128_st(_mm_shuffle_epi8(_mm_set1_epi32((int)last_r28_cnt), r11_shuf));
    ctx->gpr[25] = e9_u128_st(_mm_shuffle_epi8(r25_be, bswap));
    ctx->gpr[26] = e9_u128_st(r26);
    ctx->gpr[27] = e9_u128_st(_mm_load_si128((const __m128i*)k_r14_shr[last_r5_w0 & 15u]));
    ctx->gpr[28] = e9_u128_st(_mm_set1_epi32((int)last_r28_cnt));
    ctx->gpr[31] = e9_u128_st(_mm_shuffle_epi8(r31_be, bswap));
    ctx->gpr[32] = e9_u128_st(_mm_shuffle_epi8(r32_be, bswap));
    ctx->pc = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(iters + 1u);
    return 1;
}

/* ============================================================================
 * Kernel 7: e9D68::00006598 -> 00006600 (Op 8, 4,772,346 PGO block counts!)
 *   128-byte-stride LS copy. Unrolled 128B AVX2 / 64B SSE4.1 loops.
 * ============================================================================ */
__attribute__((noinline)) static int spu_nk_e9D68_6598_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0)
{
    uint32_t count = r3_in._u32[0] >> 16;
    if (__builtin_expect(count == 0u, 0)) {
        ctx->gpr[0] = r0;
        ctx->pc = r0._u32[0] & SPU_LS_MASK;
        ctx->steps += 1u;
        return 1;
    }
    if (__builtin_expect((count & 15u) != 0u || count > 0x3FFF0u, 0)) return 0;

    u128 r5 = spu_rotqbyi(r3_in, 2);
    uint32_t src = (spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0]) & 0x3FFF0u;
    uint32_t dst = (spu_andhi(r5,    -16)._u32[0] + spu_rotqby(r4_in, r5)._u32[0])    & 0x3FFF0u;

    if (__builtin_expect(src + count > 0x40000u || dst + count > 0x40000u, 0)) return 0;
    if (__builtin_expect(dst != src && dst < src + count && src < dst + count, 0)) return 0;

    if (dst != src) {
        uint8_t* __restrict d = ctx->ls + dst;
        const uint8_t* __restrict s = ctx->ls + src;
        uint32_t i = 0u;
#ifdef __AVX2__
        for (; i + 128u <= count; i += 128u) {
            __m256i v0 = _mm256_loadu_si256((const __m256i*)(s + i));
            __m256i v1 = _mm256_loadu_si256((const __m256i*)(s + i + 32u));
            __m256i v2 = _mm256_loadu_si256((const __m256i*)(s + i + 64u));
            __m256i v3 = _mm256_loadu_si256((const __m256i*)(s + i + 96u));
            _mm256_storeu_si256((__m256i*)(d + i),       v0);
            _mm256_storeu_si256((__m256i*)(d + i + 32u), v1);
            _mm256_storeu_si256((__m256i*)(d + i + 64u), v2);
            _mm256_storeu_si256((__m256i*)(d + i + 96u), v3);
        }
        for (; i + 32u <= count; i += 32u) {
            _mm256_storeu_si256((__m256i*)(d + i), _mm256_loadu_si256((const __m256i*)(s + i)));
        }
#else
        for (; i + 64u <= count; i += 64u) {
            __m128i v0 = _mm_load_si128((const __m128i*)(s + i));
            __m128i v1 = _mm_load_si128((const __m128i*)(s + i + 16u));
            __m128i v2 = _mm_load_si128((const __m128i*)(s + i + 32u));
            __m128i v3 = _mm_load_si128((const __m128i*)(s + i + 48u));
            _mm_store_si128((__m128i*)(d + i),       v0);
            _mm_store_si128((__m128i*)(d + i + 16u), v1);
            _mm_store_si128((__m128i*)(d + i + 32u), v2);
            _mm_store_si128((__m128i*)(d + i + 48u), v3);
        }
#endif
        for (; i < count; i += 16u) {
            _mm_store_si128((__m128i*)(d + i), _mm_load_si128((const __m128i*)(s + i)));
        }
    }

    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(((count + 127u) >> 7) + 1u);
    return 1;
}

static inline int spu_nk_e9D68_6598(spu_context* ctx) {
    return spu_nk_e9D68_6598_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0]);
}

/* ============================================================================
 * Kernel 8: e9D68::0000D170 -> 0000D200 (Op 10, 1,815,487 PGO block counts!)
 *   Masked 128-byte-stride copy using 4-bit fsm masks from a descriptor stream.
 *   Optimizations:
 *     - O(1) SIMD check for strictly ascending destination offsets bypasses the
 *       O(8^2) duplicate-destination loop in the common case
 *     - Fast path for {0, 0xF}-only masks skips all dst loads and blends
 * ============================================================================ */
static inline __attribute__((always_inline)) int e9_check_rodata_d170(const uint8_t* ls) {
    static const __attribute__((aligned(16))) uint8_t k_e820[16] = {
        0x00,0x00,0x00,0x10, 0x00,0x20,0x00,0x30, 0x00,0x40,0x00,0x50, 0x00,0x60,0x00,0x70
    };
    __m128i d = _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE820u)),
                              _mm_load_si128((const __m128i*)k_e820));
    return _mm_testz_si128(d, d);
}

__attribute__((noinline)) static void e9_d170_slow_dup(
    uint8_t* __restrict ls, const uint32_t da[8], const uint32_t nb[8], const __m128i sv[8])
{
    __m128i dv[8];
    int da_dup[8] = {0};
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < i; j++) {
            if (da[j] == da[i] && nb[j] != 0u) { da_dup[i] = 1; break; }
        }
        uint32_t n = nb[i];
        if ((n != 0u && n != 0xFu) || (n == 0u && da_dup[i])) {
            dv[i] = _mm_load_si128((const __m128i*)(ls + da[i]));
        }
    }
    for (int i = 0; i < 8; i++) {
        uint32_t n = nb[i];
        if (n == 0u) {
            if (__builtin_expect(da_dup[i], 0))
                _mm_store_si128((__m128i*)(ls + da[i]), dv[i]);
            continue;
        }
        if (n == 0xFu) _mm_store_si128((__m128i*)(ls + da[i]), sv[i]);
        else _mm_store_si128((__m128i*)(ls + da[i]), e9_selb_v(dv[i], sv[i], e9_fsm_nibble(n)));
    }
}

/* One 8-lane mask-table group.  Called with so == k_base in the hot loop and
 * sh_off for the single clamped tail group; noinline isolates its register
 * allocation from the outer loop so the unique-destination lane state stays in
 * registers. */
static __attribute__((noinline)) void e9_d170_process_impl(
    uint8_t* __restrict ls, uint32_t r7, uint32_t dst_base,
    const uint16_t* so, __m128i h14)
{
    __attribute__((aligned(16))) uint16_t ws[8];
    _mm_store_si128((__m128i*)ws, h14);

    /* O(1) proof of pairwise-distinct destinations: strictly increasing 16-bit offsets
     * imply distinct dst_base + off mod 0x40000 (since 0x10000 < 0x40000). */
    const __m128i k_fff0 = _mm_set1_epi16((short)0xFFF0);
    const __m128i k_s16  = _mm_set1_epi16((short)0x8000);
    __m128i offs_s = _mm_xor_si128(_mm_and_si128(h14, k_fff0), k_s16);
    __m128i next_s = _mm_srli_si128(offs_s, 2);
    __m128i not_inc = _mm_andnot_si128(_mm_cmpgt_epi16(next_s, offs_s),
                                       _mm_setr_epi16(-1,-1,-1,-1,-1,-1,-1,0));
    int unique_da = _mm_testz_si128(not_inc, not_inc);

    __m128i nibs = _mm_and_si128(h14, _mm_set1_epi16(0x000F));
    __m128i not_0f = _mm_xor_si128(_mm_or_si128(_mm_cmpeq_epi16(nibs, _mm_setzero_si128()),
                                                _mm_cmpeq_epi16(nibs, _mm_set1_epi16(0x000F))),
                                   _mm_set1_epi16(-1));
    int only_0f = _mm_testz_si128(not_0f, not_0f);

    if (__builtin_expect(only_0f && unique_da, 0)) {
        __m128i sv[8];
        uint32_t da[8];
        for (int i = 0; i < 8; i++) {
            da[i] = (dst_base + (ws[i] & 0xFFF0u)) & 0x3FFF0u;
            if (ws[i] & 0xFu) sv[i] = _mm_load_si128((const __m128i*)(ls + ((r7 + so[i]) & 0x3FFF0u)));
        }
        for (int i = 0; i < 8; i++) {
            if (ws[i] & 0xFu) _mm_store_si128((__m128i*)(ls + da[i]), sv[i]);
        }
        return;
    }

    if (__builtin_expect(unique_da, 1)) {
        /* All 8 da[i] are pairwise distinct: keep lane state in scalars and unroll
         * both passes so the compiler can scalarize the arrays into registers and
         * constant-fold the k_base source offsets in the hot loop. */
        uint32_t da0, da1, da2, da3, da4, da5, da6, da7;
        uint32_t nb0, nb1, nb2, nb3, nb4, nb5, nb6, nb7;
        __m128i sv0, sv1, sv2, sv3, sv4, sv5, sv6, sv7;
        #define E9_D170_LOAD_LANE(I, DAV, NBV, SVV) do { \
            const uint32_t _w = ws[(I)]; \
            (NBV) = _w & 0xFu; \
            (DAV) = (dst_base + (_w & 0xFFF0u)) & 0x3FFF0u; \
            (SVV) = _mm_undefined_si128(); \
            if ((NBV) != 0u) { \
                const uint32_t _sa = (r7 + so[(I)]) & 0x3FFF0u; \
                (SVV) = _mm_load_si128((const __m128i*)(ls + _sa)); \
            } \
        } while (0)
        E9_D170_LOAD_LANE(0, da0, nb0, sv0);
        E9_D170_LOAD_LANE(1, da1, nb1, sv1);
        E9_D170_LOAD_LANE(2, da2, nb2, sv2);
        E9_D170_LOAD_LANE(3, da3, nb3, sv3);
        E9_D170_LOAD_LANE(4, da4, nb4, sv4);
        E9_D170_LOAD_LANE(5, da5, nb5, sv5);
        E9_D170_LOAD_LANE(6, da6, nb6, sv6);
        E9_D170_LOAD_LANE(7, da7, nb7, sv7);
        #undef E9_D170_LOAD_LANE
        #define E9_D170_STORE_LANE(DAV, NBV, SVV) do { \
            const uint32_t _n = (NBV); \
            if (_n != 0u) { \
                const uint32_t _da = (DAV); \
                if (_n == 0xFu) { \
                    _mm_store_si128((__m128i*)(ls + _da), (SVV)); \
                } else { \
                    __m128i _dv = _mm_load_si128((const __m128i*)(ls + _da)); \
                    _mm_store_si128((__m128i*)(ls + _da), \
                                    e9_selb_v(_dv, (SVV), e9_fsm_nibble(_n))); \
                } \
            } \
        } while (0)
        E9_D170_STORE_LANE(da0, nb0, sv0);
        E9_D170_STORE_LANE(da1, nb1, sv1);
        E9_D170_STORE_LANE(da2, nb2, sv2);
        E9_D170_STORE_LANE(da3, nb3, sv3);
        E9_D170_STORE_LANE(da4, nb4, sv4);
        E9_D170_STORE_LANE(da5, nb5, sv5);
        E9_D170_STORE_LANE(da6, nb6, sv6);
        E9_D170_STORE_LANE(da7, nb7, sv7);
        #undef E9_D170_STORE_LANE
    } else {
        uint32_t da[8], nb[8];
        __m128i sv[8];
        for (int i = 0; i < 8; i++) {
            nb[i] = ws[i] & 0xFu;
            const uint32_t sa = (r7 + so[i]) & 0x3FFF0u;
            da[i] = (dst_base + (ws[i] & 0xFFF0u)) & 0x3FFF0u;
            if (nb[i] != 0u) sv[i] = _mm_load_si128((const __m128i*)(ls + sa));
        }
        e9_d170_slow_dup(ls, da, nb, sv);
    }
}

/* Cold single clamped tail group: keep its ~half of the unrolled kernel out of
 * the hot loop body and its register-spill frame. */
__attribute__((noinline)) static void e9_d170_process_tail(
    uint8_t* __restrict ls, uint32_t r7, uint32_t dst_base,
    const uint16_t* so, __m128i h14)
{
    e9_d170_process_impl(ls, r7, dst_base, so, h14);
}

__attribute__((noinline)) static int spu_nk_e9D68_D170_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata_d170(ls), 0)) return 0;

    static const uint16_t k_base[8] = { 0x00u, 0x10u, 0x20u, 0x30u, 0x40u, 0x50u, 0x60u, 0x70u };
    uint32_t count = r3_in._u32[0] >> 16;
    uint16_t clamp_hw = (uint16_t)((count - 16u) & 112u);
    uint16_t sh_off[8];
    for (int i = 0; i < 8; i++) sh_off[i] = (k_base[i] > clamp_hw) ? clamp_hw : k_base[i];

    u128 r7_in = spu_rotqbyi(r3_in, 2);
    u128 r9_in = spu_rotqbyi(r3_in, 4);
    uint32_t mask_ptr = spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0];
    uint32_t src_base = spu_andhi(r7_in, -16)._u32[0] + spu_rotqby(r4_in, r7_in)._u32[0];
    uint32_t dst_base = spu_andhi(r9_in, -16)._u32[0] + spu_rotqby(r4_in, r9_in)._u32[0];
    uint32_t r15 = src_base + count - 129u;

    uint32_t span = (src_base > r15) ? 0u : (r15 - src_base);
    if (__builtin_expect(span > 0x40000u, 0)) return 0;

    uint32_t r7 = src_base;
    uint32_t iters = 0u;
    const __m128i bswap16 = _mm_setr_epi8(1,0, 3,2, 5,4, 7,6, 9,8, 11,10, 13,12, 15,14);
    const int do_pf       = (count >= 4096u);
    uint32_t mp = mask_ptr & 0x3FFF0u;
    __m128i h14 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + mp)), bswap16);

    if (__builtin_expect(r7 > r15, 0)) {
        /* Single (already clamped) group.  Its trailing mask prefetch is unused. */
        iters = 1u;
        e9_d170_process_tail(ls, r7, dst_base, sh_off, h14);
    } else {
        for (;;) {
            iters++;
            if (__builtin_expect(do_pf, 0))
                _mm_prefetch((const char*)(ls + ((r7 + 256u) & 0x3FFF0u)), _MM_HINT_T0);
            const uint32_t next_mp = (mp + 16u) & 0x3FFF0u;
            const __m128i next_h14 = _mm_shuffle_epi8(
                _mm_load_si128((const __m128i*)(ls + next_mp)), bswap16);
            e9_d170_process_impl(ls, r7, dst_base, k_base, h14);
            r7 += 128u;
            mp = next_mp;
            h14 = next_h14;
            if (__builtin_expect(r7 > r15, 0)) break;
        }
        /* Final group uses the clamped offsets; no following mask read needed. */
        iters++;
        e9_d170_process_tail(ls, r7, dst_base, sh_off, h14);
    }

    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(iters + 1u);
    return 1;
}

static inline int spu_nk_e9D68_D170(spu_context* ctx) {
    return spu_nk_e9D68_D170_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Kernel 9: e9D68::00007F18 -> 00007F80 (Op 37, 1,607,456 PGO block counts!)
 *   clz-skipping reverse masked 64-byte (4-quadword) copy. Zero rodata deps!
 *   Optimizations:
 *     - Branchless pcmpeqb/pmovmskb gbb (replaces 14 branches)
 *     - Single pshufb shift of r4_rev (replaces 3-way 64-bit shift tree)
 *     - Skips unused s1..s3 and d0..d3 loads when nibble is 0 or 0xF
 * ============================================================================ */
__attribute__((noinline)) static int spu_nk_e9D68_7F18_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0)
{
    static const int8_t k_shl_win[32] = {
        -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1,
         0, 1, 2, 3,  4, 5, 6, 7,  8, 9,10,11, 12,13,14,15
    };
    const __m128i k_r4_rev = _mm_setr_epi8(12,13,14,15, 8,9,10,11, 4,5,6,7, 0,1,2,3);
    const __m128i k_zero   = _mm_setzero_si128();

    uint8_t* __restrict ls = ctx->ls;
    u128 r5_in = spu_rotqbyi(r3_in, 2);
    uint32_t r9 = r3_in._u32[0] >> 16;
    uint32_t r6 = (r3_in._u32[0] >> 22) & 0xFFFFFFFCu;
    uint32_t tbl_base = spu_andhi(r5_in, -16)._u32[0] + spu_rotqby(r4_in, r5_in)._u32[0];
    uint32_t tbl_off  = ((r3_in._u32[0] & 0xFF0000u) + 0x000F0000u) >> 14;
    uint32_t r2 = tbl_base;
    uint32_t r3 = (spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0]) - r6;

    u128 sh_v   = spu_splat_u32(128u - r9);
    u128 mask_v = spu_shlqbi(spu_shlqbybi(spu_fsmbi(0xFFFF), sh_v), sh_v);
    u128 r0_tbl = e9_u128_st(e9_ls_ld_i(ls, tbl_base + tbl_off));
    u128 r4     = spu_andc(mask_v, r0_tbl);

    __m128i r4_rev = _mm_shuffle_epi8(e9_u128_ld(r4), k_r4_rev);
    __m128i r7_be  = _mm_load_si128((const __m128i*)(ls + (r3 & 0x3FFF0u)));
    uint32_t iters = 0u;

    for (;;) {
        iters++;
        uint32_t gbb = (~(uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(r4_rev, k_zero))) & 0x3FFFu;
        uint32_t w0  = (uint32_t)_mm_extract_epi32(r4_rev, 3);
        uint32_t n0  = (w0 >> 28) & 0xFu;
        uint32_t n1  = (w0 >> 24) & 0xFu;
        uint32_t n2  = (w0 >> 20) & 0xFu;
        uint32_t n3  = (w0 >> 16) & 0xFu;

        __m128i s0 = r7_be, s1 = k_zero, s2 = k_zero, s3 = k_zero;
        __m128i d0 = k_zero, d1 = k_zero, d2 = k_zero, d3 = k_zero;
        if (n0 && n0 != 0xFu) d0 = _mm_load_si128((const __m128i*)(ls + (r2 & 0x3FFF0u)));
        if (n1) {
            s1 = _mm_load_si128((const __m128i*)(ls + ((r3 + 0x10u) & 0x3FFF0u)));
            if (n1 != 0xFu) d1 = _mm_load_si128((const __m128i*)(ls + ((r2 + 0x10u) & 0x3FFF0u)));
        }
        if (n2) {
            s2 = _mm_load_si128((const __m128i*)(ls + ((r3 + 0x20u) & 0x3FFF0u)));
            if (n2 != 0xFu) d2 = _mm_load_si128((const __m128i*)(ls + ((r2 + 0x20u) & 0x3FFF0u)));
        }
        if (n3) {
            s3 = _mm_load_si128((const __m128i*)(ls + ((r3 + 0x30u) & 0x3FFF0u)));
            if (n3 != 0xFu) d3 = _mm_load_si128((const __m128i*)(ls + ((r2 + 0x30u) & 0x3FFF0u)));
        }

        /* Branchless lz (gbb is 14-bit): clz((gbb<<1)|1)+1 equals clz(gbb)
         * for nonzero and 32 for zero, so the gbb==0 path needs no branch. */
        uint32_t lz = (uint32_t)__builtin_clz((gbb << 1) | 1u) + 1u;
        uint32_t step = lz << 5;
        uint32_t sh = lz - 16u; /* strictly in 2..16 */
        uint32_t r2_old = r2;
        r3 = (r3 - 512u) + step;
        r2 = (r2 - 512u) + step;

        r4_rev = _mm_shuffle_epi8(r4_rev, _mm_loadu_si128((const __m128i*)(k_shl_win + (16u - sh))));

        if (n0) {
            __m128i v = (n0 == 0xFu) ? s0 : e9_selb_v(d0, s0, e9_fsm_nibble(n0));
            _mm_store_si128((__m128i*)(ls + (r2_old & 0x3FFF0u)), v);
        }
        r7_be = _mm_load_si128((const __m128i*)(ls + (r3 & 0x3FFF0u)));
        if (n1) {
            __m128i v = (n1 == 0xFu) ? s1 : e9_selb_v(d1, s1, e9_fsm_nibble(n1));
            _mm_store_si128((__m128i*)(ls + ((r2_old + 0x10u) & 0x3FFF0u)), v);
        }
        if (n2) {
            __m128i v = (n2 == 0xFu) ? s2 : e9_selb_v(d2, s2, e9_fsm_nibble(n2));
            _mm_store_si128((__m128i*)(ls + ((r2_old + 0x20u) & 0x3FFF0u)), v);
        }
        if (n3) {
            __m128i v = (n3 == 0xFu) ? s3 : e9_selb_v(d3, s3, e9_fsm_nibble(n3));
            _mm_store_si128((__m128i*)(ls + ((r2_old + 0x30u) & 0x3FFF0u)), v);
        }

        if (gbb == 0u) break;
    }

    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(iters + 1u);
    return 1;
}

static inline int spu_nk_e9D68_7F18(spu_context* ctx) {
    return spu_nk_e9D68_7F18_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0]);
}

/* ============================================================================
 * Kernel 10: e9D68::0000D068 -> 0000D0C0 (Op 45, 1,787,886 PGO block counts!)
 *   2-at-a-time joint gather + shuffle.
 *   Optimizations:
 *     - Operates purely in raw big-endian byte order inside the loop (drops 11 pshufb/iter)
 *     - Replaces 4 constant shufb calls with 2 punpckldq + 2 punpcklqdq
 *     - Replaces 2 dynamic shufb calls with direct e9_shufb_be_m (no u128 wrapper, no ^3)
 * ============================================================================ */
static inline __attribute__((always_inline)) int e9_check_rodata_d068(const uint8_t* ls) {
    static const __attribute__((aligned(16))) uint8_t k_e490[16] = {
        0x00,0x01,0x02,0x03, 0x10,0x11,0x12,0x13, 0x04,0x05,0x06,0x07, 0x14,0x15,0x16,0x17
    };
    static const __attribute__((aligned(16))) uint8_t k_e750[16] = {
        0x00,0x01,0x02,0x03, 0x04,0x05,0x06,0x07, 0x08,0x09,0x0A,0x0B, 0x1C,0x1D,0x1E,0x1F
    };
    __m128i d = _mm_or_si128(
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE490u)), _mm_load_si128((const __m128i*)k_e490)),
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE750u)), _mm_load_si128((const __m128i*)k_e750)));
    return _mm_testz_si128(d, d);
}

__attribute__((noinline)) static int spu_nk_e9D68_D068_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata_d068(ls), 0)) return 0;

    uint32_t count = r3_in._u32[0] >> 16;
    if (__builtin_expect(count == 0u || (count & 1u) != 0u || count > 4096u, 0)) return 0;
    uint32_t r2 = count + 2u;

    u128 r5_in = spu_rotqbyi(r3_in, 2);
    uint32_t desc_addr = spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0];
    uint32_t r4 = spu_andhi(r5_in, -16)._u32[0] + spu_rotqby(r4_in, r5_in)._u32[0];
    const __m128i bswap = e9_bswap_mask();
    const uint32_t r9 = 0xE750u;

    uint32_t r7  = e9_ls_ld_be32(ls, desc_addr + 0x20u);
    uint32_t r3  = e9_ls_ld_be32(ls, desc_addr + 0x0u);
    uint32_t r5  = r4 + (count << 3);
    uint32_t r11 = r7 + 16u;
    uint32_t r12 = r7 + 32u;

    __m128i r10 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r4 & 0x3FFF0u))), bswap);
    __m128i r14 = _mm_shuffle_epi8(e9_u128_ld(ctx->gpr[14]), bswap);
    __m128i r15 = _mm_shuffle_epi8(e9_u128_ld(ctx->gpr[15]), bswap);
    __m128i r16 = _mm_shuffle_epi8(e9_u128_ld(ctx->gpr[16]), bswap);
    __m128i r17 = _mm_shuffle_epi8(e9_u128_ld(ctx->gpr[17]), bswap);
    __m128i r18 = _mm_shuffle_epi8(e9_u128_ld(ctx->gpr[18]), bswap);
    __m128i r19 = _mm_shuffle_epi8(e9_u128_ld(ctx->gpr[19]), bswap);
    uint32_t iters = 0u;

    for (;;) {
        iters++;
        uint32_t r10_w0 = (uint32_t)_mm_cvtsi128_si32(r10);
        uint32_t r10_w1 = (uint32_t)_mm_extract_epi32(r10, 1);
        uint32_t r13_w0 = (uint32_t)_mm_extract_epi32(r10, 2);
        uint32_t r13_w1 = (uint32_t)_mm_extract_epi32(r10, 3);

        /* r8_v = {0x00..03, 0x10..13, 0x04..07, 0x14..17} == punpckldq */
        r14 = _mm_unpacklo_epi32(r14, r15);
        r17 = _mm_unpacklo_epi32(r17, r18);
        r10 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r4 & 0x3FFF0u))), bswap);
        r2 -= 2u;
        r18 = _mm_load_si128((const __m128i*)(ls + ((r10_w1 + r5) & 0x3FFF0u)));
        r4 += 16u;
        __m128i r22 = _mm_load_si128((const __m128i*)(ls + ((r13_w1 + r5) & 0x3FFF0u)));
        uint32_t r20_w0 = r10_w1 >> 14;
        r15 = _mm_load_si128((const __m128i*)(ls + (((r10_w0 >> 16) + r9) & 0x3FFF0u)));
        uint32_t r21_w0 = r13_w1 >> 14;
        __m128i r23 = _mm_load_si128((const __m128i*)(ls + (((r13_w0 >> 16) + r9) & 0x3FFF0u)));
        /* r6_v = cdd(0, 8) = {b0, b1, a0, a1} == punpcklqdq(b, a) */
        r16 = _mm_unpacklo_epi64(r14, r16);
        r17 = _mm_unpacklo_epi64(r17, r19);
        uint32_t nr10_w0 = (uint32_t)_mm_cvtsi128_si32(r10);
        uint32_t nr13_w0 = (uint32_t)_mm_extract_epi32(r10, 2);
        r14 = _mm_load_si128((const __m128i*)(ls + ((nr10_w0 + r7) & 0x3FFF0u)));
        r16 = e9_shufb_be_m(r16, r18, r15);
        r19 = e9_shufb_be_m(r17, r22, r23);
        r15 = _mm_load_si128((const __m128i*)(ls + ((nr10_w0 + r11) & 0x3FFF0u)));
        r17 = _mm_load_si128((const __m128i*)(ls + ((nr13_w0 + r7) & 0x3FFF0u)));
        r18 = _mm_load_si128((const __m128i*)(ls + ((nr13_w0 + r11) & 0x3FFF0u)));
        _mm_store_si128((__m128i*)(ls + ((r20_w0 + r3) & 0x3FFF0u)), r16);
        _mm_store_si128((__m128i*)(ls + ((r21_w0 + r3) & 0x3FFF0u)), r19);
        r16 = _mm_load_si128((const __m128i*)(ls + ((nr10_w0 + r12) & 0x3FFF0u)));
        r19 = _mm_load_si128((const __m128i*)(ls + ((nr13_w0 + r12) & 0x3FFF0u)));
        if (r2 == 0u) break;
    }

    ctx->gpr[14] = e9_u128_st(_mm_shuffle_epi8(r14, bswap));
    ctx->gpr[15] = e9_u128_st(_mm_shuffle_epi8(r15, bswap));
    ctx->gpr[16] = e9_u128_st(_mm_shuffle_epi8(r16, bswap));
    ctx->gpr[17] = e9_u128_st(_mm_shuffle_epi8(r17, bswap));
    ctx->gpr[18] = e9_u128_st(_mm_shuffle_epi8(r18, bswap));
    ctx->gpr[19] = e9_u128_st(_mm_shuffle_epi8(r19, bswap));
    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(iters + 1u);
    return 1;
}

static inline int spu_nk_e9D68_D068(spu_context* ctx) {
    return spu_nk_e9D68_D068_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Kernel 11: e9D68::00005948 -> 000059C0 (Op 22, 3,104,927 PGO block counts!)
 *   Packed 16-bit integer-to-float vector/scale decompression (48B -> 8x16B).
 *   Optimizations:
 *     - Keeps r26/r27/r28 in raw BE (drops 3 bswaps/iter)
 *     - Replaces 6 dynamic e9_shufb_v calls with 4 single pshufb + 2 (palignr+pshufb)
 *     - Replaces 6x pextrd + 6x pinsrd for out3/out5 with pure-XMM unpackhi/movehl
 * ============================================================================ */
static inline __attribute__((always_inline)) int e9_check_rodata_5948(const uint8_t* ls) {
    static const __attribute__((aligned(16))) uint8_t k_e570[16] = {
        0x00,0x01,0x80,0x80, 0x02,0x03,0x80,0x80, 0x04,0x05,0x80,0x80, 0x06,0x07,0x80,0x80
    };
    static const __attribute__((aligned(16))) uint8_t k_e4c0[16] = {
        0x00,0x01,0x02,0x03, 0x04,0x05,0x06,0x07, 0x1C,0x1D,0x1E,0x1F, 0x80,0x80,0x80,0x80
    };
    static const __attribute__((aligned(16))) uint8_t k_e530[16] = {
        0x0C,0x0D,0x0E,0x0F, 0x1C,0x1D,0x1E,0x1F, 0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80
    };
    __m128i d = _mm_or_si128(
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE570u)), _mm_load_si128((const __m128i*)k_e570)),
        _mm_or_si128(
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE4C0u)), _mm_load_si128((const __m128i*)k_e4c0)),
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE530u)), _mm_load_si128((const __m128i*)k_e530))));
    return _mm_testz_si128(d, d);
}

__attribute__((noinline)) static int spu_nk_e9D68_5948_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata_5948(ls), 0)) return 0;

    u128 r7_in = spu_rotqbyi(r3_in, 2);
    uint32_t desc_addr = spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0];
    uint32_t r4  = spu_andhi(r7_in, -16)._u32[0] + spu_rotqby(r4_in, r7_in)._u32[0];
    uint32_t cnt = r3_in._u32[0] >> 16;
    uint32_t r2  = r4 + (cnt << 1);
    if (__builtin_expect((int32_t)r2 > (int32_t)r4 && (uint32_t)(r2 - r4) > 65536u, 0)) return 0;

    const __m128i bswap    = e9_bswap_mask();
    /* bswap with the unused w lane (output bytes 12..15) zeroed via pshufb 0x80. */
    const __m128i bswap_w0 = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, -128,-128,-128,-128);
    const __m128  f_scale  = _mm_castsi128_ps(_mm_set1_epi32(0x77800000));
    const __m128i c_7000   = _mm_set1_epi32(0x70000000);
    const __m128  zero_f   = _mm_setzero_ps();

    /* Direct raw-BE -> host-LE 16-to-32-bit unpack masks (high half filled, then >>3 arithmetic). */
    const __m128i m_r20 = _mm_setr_epi8(-1,-1, 1, 0, -1,-1, 3, 2, -1,-1, 5, 4, -1,-1, 7, 6);
    const __m128i m_r21 = _mm_setr_epi8(-1,-1, 3, 2, -1,-1, 5, 4, -1,-1, 7, 6, -1,-1, 1, 0);
    const __m128i m_r22 = _mm_setr_epi8(-1,-1,11,10, -1,-1,13,12, -1,-1,15,14, -1,-1, 1, 0);
    const __m128i m_r23 = _mm_setr_epi8(-1,-1, 9, 8, -1,-1,11,10, -1,-1,13,12, -1,-1,15,14);
    const __m128i m_r24 = _mm_setr_epi8(-1,-1, 5, 4, -1,-1, 7, 6, -1,-1, 9, 8, -1,-1, 3, 2);

    uint32_t r3  = e9_ls_ld_be32(ls, desc_addr + 0x20u);
    uint32_t r16 = r2;
    __m128i r12 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r4 & 0x3FFF0u))), bswap);
    __m128i r20 = e9_u128_ld(ctx->gpr[20]);
    __m128i r21 = e9_u128_ld(ctx->gpr[21]);
    __m128i r22 = e9_u128_ld(ctx->gpr[22]);
    __m128i r23 = e9_u128_ld(ctx->gpr[23]);
    __m128i r24 = e9_u128_ld(ctx->gpr[24]);
    __m128i r25 = e9_u128_ld(ctx->gpr[25]);
    uint32_t iters = 0u;

    for (;;) {
        iters++;
        int keep_going = ((int32_t)r2 > (int32_t)r4);

        __m128i r26_be = _mm_load_si128((const __m128i*)(ls + (r16 & 0x3FFF0u)));
        __m128i r27_be = _mm_load_si128((const __m128i*)(ls + ((r16 + 0x10u) & 0x3FFF0u)));
        __m128i r28_be = _mm_load_si128((const __m128i*)(ls + ((r16 + 0x20u) & 0x3FFF0u)));
        r16 += 48u;

        uint32_t w0 = (uint32_t)_mm_cvtsi128_si32(r12);
        uint32_t w1 = (uint32_t)_mm_extract_epi32(r12, 1);
        uint32_t w2 = (uint32_t)_mm_extract_epi32(r12, 2);
        uint32_t w3 = (uint32_t)_mm_extract_epi32(r12, 3);
        uint32_t o0 = r3 + ((w3 << 16) | (w0 >> 16));
        uint32_t o1 = r3 + w1;
        uint32_t o2 = r3 + (w1 >> 16);
        uint32_t o3 = r3 + w0;
        uint32_t o4 = r3 + ((w1 << 16) | (w2 >> 16));
        uint32_t o5 = r3 + w2;
        uint32_t o6 = r3 + ((w2 << 16) | (w3 >> 16));
        uint32_t o7 = r3 + w3;

        __m128 f20 = _mm_mul_ps(_mm_castsi128_ps(_mm_andnot_si128(c_7000, r20)), f_scale);
        __m128 f21 = _mm_mul_ps(_mm_castsi128_ps(_mm_andnot_si128(c_7000, r21)), f_scale);
        __m128 f22 = _mm_mul_ps(_mm_castsi128_ps(_mm_andnot_si128(c_7000, r22)), f_scale);
        __m128 f23 = _mm_mul_ps(_mm_castsi128_ps(_mm_andnot_si128(c_7000, r23)), f_scale);
        __m128 f24 = _mm_mul_ps(_mm_castsi128_ps(_mm_andnot_si128(c_7000, r24)), f_scale);
        __m128 f25 = _mm_mul_ps(_mm_castsi128_ps(_mm_andnot_si128(c_7000, r25)), f_scale);

        __m128i p20 = _mm_castps_si128(f20);
        __m128i p21 = _mm_castps_si128(f21);
        __m128i p22 = _mm_castps_si128(f22);
        __m128i p23 = _mm_castps_si128(f23);
        __m128i p24 = _mm_castps_si128(f24);
        __m128i p25 = _mm_castps_si128(f25);

        __m128i out3 = _mm_castps_si128(_mm_movehl_ps(_mm_unpackhi_ps(f21, zero_f), _mm_unpackhi_ps(f20, f22)));
        __m128i out5 = _mm_castps_si128(_mm_movehl_ps(_mm_unpackhi_ps(f24, zero_f), _mm_unpackhi_ps(f23, f25)));

        _mm_store_si128((__m128i*)(ls + (o0 & 0x3FFF0u)), _mm_shuffle_epi8(p20, bswap_w0));
        _mm_store_si128((__m128i*)(ls + (o1 & 0x3FFF0u)), _mm_shuffle_epi8(p22, bswap_w0));
        _mm_store_si128((__m128i*)(ls + (o2 & 0x3FFF0u)), _mm_shuffle_epi8(p21, bswap_w0));
        _mm_store_si128((__m128i*)(ls + (o3 & 0x3FFF0u)), _mm_shuffle_epi8(out3, bswap));
        _mm_store_si128((__m128i*)(ls + (o4 & 0x3FFF0u)), _mm_shuffle_epi8(p23, bswap_w0));
        _mm_store_si128((__m128i*)(ls + (o5 & 0x3FFF0u)), _mm_shuffle_epi8(out5, bswap));
        _mm_store_si128((__m128i*)(ls + (o6 & 0x3FFF0u)), _mm_shuffle_epi8(p24, bswap_w0));
        r12 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r4 & 0x3FFF0u))), bswap);
        _mm_store_si128((__m128i*)(ls + (o7 & 0x3FFF0u)), _mm_shuffle_epi8(p25, bswap_w0));

        r20 = _mm_srai_epi32(_mm_shuffle_epi8(r26_be, m_r20), 3);
        r21 = _mm_srai_epi32(_mm_shuffle_epi8(_mm_alignr_epi8(r27_be, r26_be, 10), m_r21), 3);
        r22 = _mm_srai_epi32(_mm_shuffle_epi8(_mm_alignr_epi8(r27_be, r26_be, 8),  m_r22), 3);
        r23 = _mm_srai_epi32(_mm_shuffle_epi8(r27_be, m_r23), 3);
        r24 = _mm_srai_epi32(_mm_shuffle_epi8(r28_be, m_r24), 3);
        r25 = _mm_srai_epi32(_mm_shuffle_epi8(r28_be, m_r22), 3);
        r4 += 16u;
        if (!keep_going) break;
    }

    ctx->gpr[20] = e9_u128_st(r20);
    ctx->gpr[21] = e9_u128_st(r21);
    ctx->gpr[22] = e9_u128_st(r22);
    ctx->gpr[23] = e9_u128_st(r23);
    ctx->gpr[24] = e9_u128_st(r24);
    ctx->gpr[25] = e9_u128_st(r25);
    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(iters + 1u);
    return 1;
}

static inline int spu_nk_e9D68_5948(spu_context* ctx) {
    return spu_nk_e9D68_5948_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Kernel 12: e9D68::00005DE8 -> 00005E80 (Op 24, 5,857,692 PGO block counts!)
 *   Edge-Anim quantized quaternion decompression (2x4 packed quats per iter).
 *   Optimizations:
 *     - Direct raw-BE unpacking (3 bswaps + 4 dynamic shufb -> 4x 2-pshufb+por)
 *     - 2x e9_transpose4 replace 12 dynamic shufb + 4 selb calls (~150 insns!)
 *     - Fused perm+bswap table k_qperm_be[4] replaces 8 LS loads + 8 bswaps + 8 shufb
 *       + 8 output bswaps (with exact iter-0 fallback if caller passed out-of-range r32/r33)
 *     - Direct e9_frsqest_m / e9_fi_m + optional AVX2 2-group FP pairing
 * ============================================================================ */
static inline __attribute__((always_inline)) int e9_check_rodata_5de8(const uint8_t* ls) {
    static const __attribute__((aligned(16))) uint8_t k_e5e0[16] = {
        0x80,0x80,0x00,0x01, 0x80,0x80,0x06,0x07, 0x80,0x80,0x0C,0x0D, 0x80,0x80,0x12,0x13
    };
    static const __attribute__((aligned(16))) uint8_t k_e590[16] = {
        0x02,0x03,0x04,0x05, 0x08,0x09,0x0A,0x0B, 0x0E,0x0F,0x10,0x11, 0x14,0x15,0x16,0x17
    };
    static const __attribute__((aligned(16))) uint8_t k_e690[16] = {
        0x0C,0x0D,0x0E,0x0F, 0x04,0x05,0x06,0x07, 0x08,0x09,0x0A,0x0B, 0x00,0x01,0x02,0x03
    };
    static const __attribute__((aligned(16))) uint8_t k_e6a0[16] = {
        0x00,0x01,0x02,0x03, 0x0C,0x0D,0x0E,0x0F, 0x08,0x09,0x0A,0x0B, 0x04,0x05,0x06,0x07
    };
    static const __attribute__((aligned(16))) uint8_t k_e6b0[16] = {
        0x00,0x01,0x02,0x03, 0x04,0x05,0x06,0x07, 0x0C,0x0D,0x0E,0x0F, 0x08,0x09,0x0A,0x0B
    };
    static const __attribute__((aligned(16))) uint8_t k_e6c0[16] = {
        0x00,0x01,0x02,0x03, 0x04,0x05,0x06,0x07, 0x08,0x09,0x0A,0x0B, 0x0C,0x0D,0x0E,0x0F
    };
    __m128i d = e9_rodata_diff_base(ls, 0);
    d = _mm_or_si128(d, _mm_or_si128(
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE5E0u)), _mm_load_si128((const __m128i*)k_e5e0)),
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE590u)), _mm_load_si128((const __m128i*)k_e590))));
    d = _mm_or_si128(d, _mm_or_si128(
        _mm_or_si128(
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE690u)), _mm_load_si128((const __m128i*)k_e690)),
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE6A0u)), _mm_load_si128((const __m128i*)k_e6a0))),
        _mm_or_si128(
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE6B0u)), _mm_load_si128((const __m128i*)k_e6b0)),
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE6C0u)), _mm_load_si128((const __m128i*)k_e6c0)))));
    return _mm_testz_si128(d, d);
}

__attribute__((noinline)) static void e9_5de8_perm_slow(
    const uint8_t* __restrict ls, uint32_t r2, __m128i r32, __m128i r33,
    __m128 q0, __m128 q1, __m128 q2, __m128 q3,
    __m128 q4, __m128 q5, __m128 q6, __m128 q7,
    __m128i out[8])
{
    const __m128i bswap = e9_bswap_mask();
    __m128i qs[8] = {
        _mm_castps_si128(q0), _mm_castps_si128(q1), _mm_castps_si128(q2), _mm_castps_si128(q3),
        _mm_castps_si128(q4), _mm_castps_si128(q5), _mm_castps_si128(q6), _mm_castps_si128(q7),
    };
    uint32_t ms[8] = {
        (uint32_t)_mm_cvtsi128_si32(r32),    (uint32_t)_mm_extract_epi32(r32, 1),
        (uint32_t)_mm_extract_epi32(r32, 2), (uint32_t)_mm_extract_epi32(r32, 3),
        (uint32_t)_mm_cvtsi128_si32(r33),    (uint32_t)_mm_extract_epi32(r33, 1),
        (uint32_t)_mm_extract_epi32(r33, 2), (uint32_t)_mm_extract_epi32(r33, 3),
    };
    for (int i = 0; i < 8; i++) {
        __m128i pm = _mm_load_si128((const __m128i*)(ls + ((r2 + ms[i]) & 0x3FFF0u)));
        __m128i b  = _mm_shuffle_epi8(qs[i], bswap);
        out[i] = e9_shufb_be_m(b, b, pm);
    }
}

__attribute__((noinline)) static int spu_nk_e9D68_5DE8_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata_5de8(ls), 0)) return 0;

    u128 r5_in = spu_rotqbyi(r3_in, 2);
    uint32_t desc_addr = spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0];
    uint32_t r4  = spu_andhi(r5_in, -16)._u32[0] + spu_rotqby(r4_in, r5_in)._u32[0];
    uint32_t cnt = r3_in._u32[0] >> 16;
    uint32_t r7  = r4 + (cnt << 1);
    if (__builtin_expect((int32_t)r7 > (int32_t)r4 && (uint32_t)(r7 - r4) > 65536u, 0)) return 0;

    static const __attribute__((aligned(16))) uint8_t k_qperm_be[4][16] = {
        { 15,14,13,12,  7, 6, 5, 4, 11,10, 9, 8,  3, 2, 1, 0 }, /* 0xE690: {w3,w1,w2,w0} BE */
        {  3, 2, 1, 0, 15,14,13,12, 11,10, 9, 8,  7, 6, 5, 4 }, /* 0xE6A0: {w0,w3,w2,w1} BE */
        {  3, 2, 1, 0,  7, 6, 5, 4, 15,14,13,12, 11,10, 9, 8 }, /* 0xE6B0: {w0,w1,w3,w2} BE */
        {  3, 2, 1, 0,  7, 6, 5, 4, 11,10, 9, 8, 15,14,13,12 }, /* 0xE6C0: {w0,w1,w2,w3} BE */
    };

    const __m128i bswap   = e9_bswap_mask();
    const __m128i m_3     = _mm_set1_epi32(3);
    const __m128i m_not30 = _mm_set1_epi32(~0x30);
#ifdef __AVX2__
    const __m256 yr17 = _mm256_set1_ps(1.0f);
    const __m256 yr19 = _mm256_set1_ps(0.5f);
    const __m256 yr25 = _mm256_castsi256_ps(_mm256_set1_epi32((int)0xBF3504F3u));
    const __m256 yr26 = _mm256_castsi256_ps(_mm256_set1_epi32(0x37B504F3));
    const __m256 yr27 = _mm256_castsi256_ps(_mm256_set1_epi32(0x383504F3));
#else
    const __m128i r12_v   = _mm_set1_epi32(0x7FFF);
    const __m128  r17_v   = _mm_set1_ps(1.0f);
    const __m128  r19_v   = _mm_set1_ps(0.5f);
    const __m128  r25_v   = _mm_castsi128_ps(_mm_set1_epi32((int)0xBF3504F3u));
    const __m128  r26_v   = _mm_castsi128_ps(_mm_set1_epi32(0x37B504F3));
    const __m128  r27_v   = _mm_castsi128_ps(_mm_set1_epi32(0x383504F3));
#endif

    /* Direct raw-BE -> host-LE unpack shuffle masks for r47, r48, r50, r40_s. */
    const __m128i m47_a = _mm_setr_epi8( 5, 4, 3, 2, 11,10, 9, 8, -1,-1,15,14, -1,-1,-1,-1);
    const __m128i m47_b = _mm_setr_epi8(-1,-1,-1,-1, -1,-1,-1,-1,  1, 0,-1,-1,  7, 6, 5, 4);
    const __m128i m48_a = _mm_setr_epi8(13,12,11,10, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1);
    const __m128i m48_b = _mm_setr_epi8(-1,-1,-1,-1,  3, 2, 1, 0,  9, 8, 7, 6, 15,14,13,12);
    const __m128i m50_a = _mm_setr_epi8( 1, 0,-1,-1,  7, 6,-1,-1, 13,12,-1,-1, -1,-1,-1,-1);
    const __m128i m50_b = _mm_setr_epi8(-1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1,  3, 2,-1,-1);
    const __m128i m40_a = _mm_setr_epi8( 9, 8,-1,-1, 15,14,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1);
    const __m128i m40_b = _mm_setr_epi8(-1,-1,-1,-1, -1,-1,-1,-1,  5, 4,-1,-1, 11,10,-1,-1);

    const uint32_t r2 = 0xE690u;
    const uint32_t r3 = e9_ls_ld_be32(ls, desc_addr + 0x20u);
    uint32_t r15 = r7;
    __m128i r21 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r4 & 0x3FFF0u))), bswap);
    __m128i r24_be = _mm_load_si128((const __m128i*)(ls + (r15 & 0x3FFF0u)));

    __m128i r28 = e9_u128_ld(ctx->gpr[28]);
    __m128i r29 = e9_u128_ld(ctx->gpr[29]);
    __m128i r30 = e9_u128_ld(ctx->gpr[30]);
    __m128i r31 = e9_u128_ld(ctx->gpr[31]);
    __m128i r32 = e9_u128_ld(ctx->gpr[32]);
    __m128i r33 = e9_u128_ld(ctx->gpr[33]);
    __m128i r34 = e9_u128_ld(ctx->gpr[34]);
    __m128i r35 = e9_u128_ld(ctx->gpr[35]);
    __m128i r36 = e9_u128_ld(ctx->gpr[36]);
    __m128i r37 = e9_u128_ld(ctx->gpr[37]);
    __m128i r38 = e9_u128_ld(ctx->gpr[38]);
    __m128i r39 = e9_u128_ld(ctx->gpr[39]);
#ifdef __AVX2__
    __m256 q345 = e9_pair_ps(_mm_castsi128_ps(r34), _mm_castsi128_ps(r35));
    __m256 q367 = e9_pair_ps(_mm_castsi128_ps(r36), _mm_castsi128_ps(r37));
    __m256 q389 = e9_pair_ps(_mm_castsi128_ps(r38), _mm_castsi128_ps(r39));
#endif
    /* After the first iteration r32/r33 are always (r47/r48 & 3) << 4, i.e.
     * lanes in {0x00,0x10,0x20,0x30}; only the caller's initial values can
     * take the slow all-shuffle path. */
    int fast_masks = _mm_testz_si128(_mm_or_si128(r32, r33), m_not30);
    uint32_t iters = 0u;

    /* Entry r28 is the caller's fi input; inside the loop the high-half fi
     * is produced directly from the previous iteration's frsqest result. */
    r28 = e9_fi_m(r29, r28);
#ifdef __AVX2__
    __m256 y31_29 = e9_pair_ps(_mm_castsi128_ps(r31), _mm_castsi128_ps(r29));
    __m256 y30_28 = e9_pair_ps(_mm_castsi128_ps(r30), _mm_castsi128_ps(r28));
#endif

    for (;;) {
        iters++;
        int keep_going = ((int32_t)r7 > (int32_t)r4);
#ifndef __AVX2__
        __m128i r28_next;
#endif


        __m128i r40_be = _mm_load_si128((const __m128i*)(ls + ((r15 + 0x10u) & 0x3FFF0u)));
        __m128i r41_be = _mm_load_si128((const __m128i*)(ls + ((r15 + 0x20u) & 0x3FFF0u)));
        uint32_t r21_w0 = (uint32_t)_mm_cvtsi128_si32(r21);
        uint32_t r21_w1 = (uint32_t)_mm_extract_epi32(r21, 1);
        uint32_t r21_w2 = (uint32_t)_mm_extract_epi32(r21, 2);
        uint32_t r21_w3 = (uint32_t)_mm_extract_epi32(r21, 3);
#ifndef __AVX2__
        __m128i r45_save = r38;
#endif
        r15 += 48u;

        __m128i r47   = _mm_or_si128(_mm_shuffle_epi8(r24_be, m47_a), _mm_shuffle_epi8(r40_be, m47_b));
        __m128i r48   = _mm_or_si128(_mm_shuffle_epi8(r40_be, m48_a), _mm_shuffle_epi8(r41_be, m48_b));
        __m128i r50   = _mm_or_si128(_mm_shuffle_epi8(r24_be, m50_a), _mm_shuffle_epi8(r40_be, m50_b));
        __m128i r40_s = _mm_or_si128(_mm_shuffle_epi8(r40_be, m40_a), _mm_shuffle_epi8(r41_be, m40_b));
        r24_be = _mm_load_si128((const __m128i*)(ls + (r15 & 0x3FFF0u)));

        __m128 f31, f28;
#ifdef __AVX2__
        __m256 yf_lo, yf_hi, yf_w;
        {
            __m256 y31x = e9_xfq256(y31_29);
            __m256 y30x = e9_xfq256(y30_28);
            __m256 yp = _mm256_mul_ps(y31x, y30x);
            __m256 yh = _mm256_mul_ps(y30x, yr19);
            yp = _mm256_fnmadd_ps(y30x, yp, yr17);
            yp = _mm256_fmadd_ps(yh, yp, y30x);
            __m256 yres = _mm256_mul_ps(y31x, yp);
            f31 = _mm256_castps256_ps128(yres);
            f28 = _mm256_extractf128_ps(yres, 1);

            __m256i y47_48 = _mm256_inserti128_si256(_mm256_castsi128_si256(r47), r48, 1);
            __m256 yc_lo = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(y47_48, 2), _mm256_set1_epi32(0x7FFF)));
            __m256 yc_hi = _mm256_cvtepi32_ps(_mm256_srli_epi32(y47_48, 17));
            __m256 yc_w  = _mm256_cvtepi32_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(r50), r40_s, 1));
            yf_lo = _mm256_fmadd_ps(yc_lo, yr27, yr25);
            yf_hi = _mm256_fmadd_ps(yc_hi, yr27, yr25);
            yf_w  = _mm256_fmadd_ps(yc_w,  yr26, yr25);
        }
#else
        __m128 f38, f39, f36, f37, f34, f35;
        {
            __m128 f29 = spu__xfq(_mm_castsi128_ps(r29));
            __m128 f28_in = spu__xfq(_mm_castsi128_ps(r28));
            __m128 f30 = spu__xfq(_mm_castsi128_ps(r30));
            __m128 f31_in = spu__xfq(_mm_castsi128_ps(r31));
            __m128 f21 = _mm_mul_ps(f31_in, f30);
            __m128 f38_t = _mm_mul_ps(f29, f28_in);
            __m128 f49 = _mm_mul_ps(r19_v, f30);
            __m128 f51 = _mm_mul_ps(f28_in, r19_v);
            f21 = _mm_fnmadd_ps(f30, f21, r17_v);
            f38_t = _mm_fnmadd_ps(f38_t, f28_in, r17_v);
            f21 = _mm_fmadd_ps(f49, f21, f30);
            f38_t = _mm_fmadd_ps(f51, f38_t, f28_in);
            f31 = _mm_mul_ps(f31_in, f21);
            f28 = _mm_mul_ps(f29, f38_t);

            __m128 c41 = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(r47, 2), r12_v));
            __m128 c52 = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(r48, 2), r12_v));
            __m128 c55 = _mm_cvtepi32_ps(_mm_srli_epi32(r47, 17));
            __m128 c29 = _mm_cvtepi32_ps(_mm_srli_epi32(r48, 17));
            __m128 c50 = _mm_cvtepi32_ps(r50);
            __m128 c35 = _mm_cvtepi32_ps(r40_s);
            f38 = _mm_fmadd_ps(c41, r27_v, r25_v);
            f39 = _mm_fmadd_ps(r27_v, c52, r25_v);
            f36 = _mm_fmadd_ps(c55, r27_v, r25_v);
            f37 = _mm_fmadd_ps(c29, r27_v, r25_v);
            f34 = _mm_fmadd_ps(c50, r26_v, r25_v);
            f35 = _mm_fmadd_ps(c35, r26_v, r25_v);
        }
#endif

        r21 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r4 & 0x3FFF0u))), bswap);
        r4 += 16u;

        /* Exact 2x 4x4 bit-copy transposes (replaces 12 dynamic e9_shufb_v + 4 e9_selb_v!). */
        __m128 q0, q1, q2, q3, q4, q5, q6, q7;
#ifdef __AVX2__
        {
            __m256 y0, y1, y2, y3;
            e9_transpose4_256(
                q345, q367, q389, e9_pair_ps(f31, f28),
                &y0, &y1, &y2, &y3);
            q0 = _mm256_castps256_ps128(y0); q4 = _mm256_extractf128_ps(y0, 1);
            q1 = _mm256_castps256_ps128(y1); q5 = _mm256_extractf128_ps(y1, 1);
            q2 = _mm256_castps256_ps128(y2); q6 = _mm256_extractf128_ps(y2, 1);
            q3 = _mm256_castps256_ps128(y3); q7 = _mm256_extractf128_ps(y3, 1);
        }
#else
        e9_transpose4(_mm_castsi128_ps(r34), _mm_castsi128_ps(r36), _mm_castsi128_ps(r45_save), f31, &q0, &q1, &q2, &q3);
        e9_transpose4(_mm_castsi128_ps(r35), _mm_castsi128_ps(r37), _mm_castsi128_ps(r39),      f28, &q4, &q5, &q6, &q7);
#endif

        /* r23 equals old r21 here (it is always the descriptor loaded on the
         * previous iteration), so its d_w0..d_w3 lanes are exactly
         * r21_w0..r21_w3; use those directly instead of keeping a duplicate. */
        __m128i o0, o1, o2, o3, o4, o5, o6, o7;
        if (__builtin_expect(fast_masks, 1)) {
            uint32_t m32_0 = (uint32_t)_mm_cvtsi128_si32(r32);
            uint32_t m32_1 = (uint32_t)_mm_extract_epi32(r32, 1);
            uint32_t m32_2 = (uint32_t)_mm_extract_epi32(r32, 2);
            uint32_t m32_3 = (uint32_t)_mm_extract_epi32(r32, 3);
            uint32_t m33_0 = (uint32_t)_mm_cvtsi128_si32(r33);
            uint32_t m33_1 = (uint32_t)_mm_extract_epi32(r33, 1);
            uint32_t m33_2 = (uint32_t)_mm_extract_epi32(r33, 2);
            uint32_t m33_3 = (uint32_t)_mm_extract_epi32(r33, 3);
            o0 = _mm_shuffle_epi8(_mm_castps_si128(q0), _mm_load_si128((const __m128i*)k_qperm_be[m32_0 >> 4]));
            o1 = _mm_shuffle_epi8(_mm_castps_si128(q1), _mm_load_si128((const __m128i*)k_qperm_be[m32_1 >> 4]));
            o2 = _mm_shuffle_epi8(_mm_castps_si128(q2), _mm_load_si128((const __m128i*)k_qperm_be[m32_2 >> 4]));
            o3 = _mm_shuffle_epi8(_mm_castps_si128(q3), _mm_load_si128((const __m128i*)k_qperm_be[m32_3 >> 4]));
            o4 = _mm_shuffle_epi8(_mm_castps_si128(q4), _mm_load_si128((const __m128i*)k_qperm_be[m33_0 >> 4]));
            o5 = _mm_shuffle_epi8(_mm_castps_si128(q5), _mm_load_si128((const __m128i*)k_qperm_be[m33_1 >> 4]));
            o6 = _mm_shuffle_epi8(_mm_castps_si128(q6), _mm_load_si128((const __m128i*)k_qperm_be[m33_2 >> 4]));
            o7 = _mm_shuffle_epi8(_mm_castps_si128(q7), _mm_load_si128((const __m128i*)k_qperm_be[m33_3 >> 4]));
        } else {
            __m128i out_s[8];
            e9_5de8_perm_slow(ls, r2, r32, r33, q0, q1, q2, q3, q4, q5, q6, q7, out_s);
            o0 = out_s[0]; o1 = out_s[1]; o2 = out_s[2]; o3 = out_s[3];
            o4 = out_s[4]; o5 = out_s[5]; o6 = out_s[6]; o7 = out_s[7];
        }
        _mm_store_si128((__m128i*)(ls + ((r3 + (r21_w0 >> 16)) & 0x3FFF0u)), o0);
        _mm_store_si128((__m128i*)(ls + ((r3 + r21_w0)           & 0x3FFF0u)), o1);
        _mm_store_si128((__m128i*)(ls + ((r3 + (r21_w1 >> 16)) & 0x3FFF0u)), o2);
        _mm_store_si128((__m128i*)(ls + ((r3 + r21_w1)           & 0x3FFF0u)), o3);
        _mm_store_si128((__m128i*)(ls + ((r3 + (r21_w2 >> 16)) & 0x3FFF0u)), o4);
        _mm_store_si128((__m128i*)(ls + ((r3 + r21_w2)           & 0x3FFF0u)), o5);
        _mm_store_si128((__m128i*)(ls + ((r3 + (r21_w3 >> 16)) & 0x3FFF0u)), o6);
        _mm_store_si128((__m128i*)(ls + ((r3 + r21_w3)           & 0x3FFF0u)), o7);

#ifdef __AVX2__
        {
            __m256 yn = _mm256_fnmadd_ps(yf_lo, yf_lo, yr17);
            yn = _mm256_fnmadd_ps(yf_hi, yf_hi, yn);
            yn = _mm256_fnmadd_ps(yf_w,  yf_w,  yn);
            __m256i yni = _mm256_castps_si256(yn);
            __m256i yest = e9_frsqest8_m(yni);
            __m256i yfin = e9_fi8_from_frsqest(yni, yest);
            r28 = _mm256_extracti128_si256(yest, 1);
            y31_29 = _mm256_castsi256_ps(yni);
            y30_28 = _mm256_castsi256_ps(yfin);
            q345 = yf_w;
            q367 = yf_hi;
            q389 = yf_lo;
        }
#else
        __m128 n29 = _mm_fnmadd_ps(f38, f38, r17_v);
        __m128 n57 = _mm_fnmadd_ps(f39, f39, r17_v);
        n29 = _mm_fnmadd_ps(f36, f36, n29);
        n57 = _mm_fnmadd_ps(f37, f37, n57);
        r31 = _mm_castps_si128(_mm_fnmadd_ps(f34, f34, n29));
        r29 = _mm_castps_si128(_mm_fnmadd_ps(f35, f35, n57));
        __m128i r30_est = e9_frsqest_m(r31);
        __m128i r28_est = e9_frsqest_m(r29);
        r30 = e9_fi_from_frsqest(r31, r30_est);
        r28 = r28_est;
        r28_next = e9_fi_from_frsqest(r29, r28_est);
#endif

        r32 = _mm_slli_epi32(_mm_and_si128(r47, m_3), 4);
        r33 = _mm_slli_epi32(_mm_and_si128(r48, m_3), 4);
        fast_masks = 1;
#ifndef __AVX2__
        r34 = _mm_castps_si128(f34);
        r35 = _mm_castps_si128(f35);
        r36 = _mm_castps_si128(f36);
        r37 = _mm_castps_si128(f37);
        r38 = _mm_castps_si128(f38);
        r39 = _mm_castps_si128(f39);
#endif
        if (!keep_going) break;
#ifndef __AVX2__
        r28 = r28_next;
#endif
    }

#ifdef __AVX2__
    ctx->gpr[28] = e9_u128_st(r28);
    ctx->gpr[29] = e9_u128_st(_mm256_extracti128_si256(_mm256_castps_si256(y31_29), 1));
    ctx->gpr[30] = e9_u128_st(_mm256_castsi256_si128(_mm256_castps_si256(y30_28)));
    ctx->gpr[31] = e9_u128_st(_mm256_castsi256_si128(_mm256_castps_si256(y31_29)));
#else
    ctx->gpr[28] = e9_u128_st(r28);
    ctx->gpr[29] = e9_u128_st(r29);
    ctx->gpr[30] = e9_u128_st(r30);
    ctx->gpr[31] = e9_u128_st(r31);
#endif
    ctx->gpr[32] = e9_u128_st(r32);
    ctx->gpr[33] = e9_u128_st(r33);
#ifdef __AVX2__
    _mm_storeu_ps((float*)&ctx->gpr[34], _mm256_castps256_ps128(q345));
    _mm_storeu_ps((float*)&ctx->gpr[35], _mm256_extractf128_ps(q345, 1));
    _mm_storeu_ps((float*)&ctx->gpr[36], _mm256_castps256_ps128(q367));
    _mm_storeu_ps((float*)&ctx->gpr[37], _mm256_extractf128_ps(q367, 1));
    _mm_storeu_ps((float*)&ctx->gpr[38], _mm256_castps256_ps128(q389));
    _mm_storeu_ps((float*)&ctx->gpr[39], _mm256_extractf128_ps(q389, 1));
#else
    ctx->gpr[34] = e9_u128_st(r34);
    ctx->gpr[35] = e9_u128_st(r35);
    ctx->gpr[36] = e9_u128_st(r36);
    ctx->gpr[37] = e9_u128_st(r37);
    ctx->gpr[38] = e9_u128_st(r38);
    ctx->gpr[39] = e9_u128_st(r39);
#endif
    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(iters + 1u);
    return 1;
}

static inline int spu_nk_e9D68_5DE8(spu_context* ctx) {
    return spu_nk_e9D68_5DE8_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Kernel 13: e9D68::00009978 -> 00009A40 (Op 16, 4,933,920 PGO block counts!)
 *   4-lane quaternion SLERP / blend (exact 3-stage pipeline with e9_transpose4).
 *   Optimizations:
 *     - Direct e9_frsqest_m + e9_fi_m (vectorized fi even on SSE4.1+FMA, zero u128 marshaling)
 *     - Direct pshufb rotation using spu__t_rot (skipped on final iteration)
 *     - LS prefetching 256B ahead on input quaternion stream
 *     - Optional AVX2 2-lane pairing of the dual asin/poly terms
 * ============================================================================ */
static inline __attribute__((always_inline)) int e9_check_rodata_9978(const uint8_t* ls) {
    static const __attribute__((aligned(16))) uint8_t k_e7d0[16] = {
        0x3F,0xC9,0x0F,0xDB, 0xBE,0x2A,0xA8,0xEB, 0x3C,0x08,0x38,0xB4, 0xB9,0x42,0x6D,0x4D
    };
    static const __attribute__((aligned(16))) uint8_t k_e7e0[16] = {
        0x3E,0x2A,0xAA,0xAB, 0x3D,0x99,0x99,0x9A, 0x3D,0x0F,0x5C,0x29, 0x3D,0x8B,0xAB,0x9D
    };
    __m128i d = _mm_or_si128(
        e9_rodata_diff_base(ls, 0),
        _mm_or_si128(
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE7D0u)), _mm_load_si128((const __m128i*)k_e7d0)),
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE7E0u)), _mm_load_si128((const __m128i*)k_e7e0))));
    return _mm_testz_si128(d, d);
}

__attribute__((noinline)) static int spu_nk_e9D68_9978_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata_9978(ls), 0)) return 0;

    u128 r7_in = spu_rotqbyi(r3_in, 2);
    uint32_t desc_addr = spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0];
    uint32_t r4 = spu_andhi(r7_in, -16)._u32[0] + spu_rotqby(r4_in, r7_in)._u32[0];
    int32_t cnt = (int32_t)(int16_t)(r3_in._u32[1] & 0xFFFFu);
    uint32_t r2_step = (r3_in._u32[0] >> 11) & 0xFFFFFFE0u;

    uint32_t d0_base = e9_ls_ld_be32(ls, desc_addr + 0x0u);
    uint32_t r12_out = e9_ls_ld_be32(ls, desc_addr + 0x20u);
    uint32_t r3_ptr0 = (uint32_t)(d0_base + cnt);
    uint32_t r3_ptr1 = r4;
    uint32_t r3_w1   = r4;
    uint32_t r2_end  = r3_ptr0 + r2_step + 128u;
    if (__builtin_expect((int32_t)r2_end > (int32_t)r3_ptr0 && (uint32_t)(r2_end - r3_ptr0) > 0x20000u, 0)) return 0;

    const __m128i bswap = e9_bswap_mask();
    const __m128 r17_v  = _mm_castsi128_ps(_mm_set1_epi32(0x3F800000));
    const __m128 r16_v  = _mm_castsi128_ps(_mm_set1_epi32(0x3F000000));
    const __m128 r26_v  = _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u));
    const __m128 r28_v  = _mm_castsi128_ps(_mm_set1_epi32(0x34000000));
    const __m128 r20_v  = _mm_sub_ps(r28_v, r17_v);
    const __m128 r17_c  = _mm_castsi128_ps(_mm_set1_epi32(0x3E2AAAAB));
    const __m128 r19_c  = _mm_castsi128_ps(_mm_set1_epi32(0x3D99999A));
    const __m128 r21_c  = _mm_castsi128_ps(_mm_set1_epi32(0x3D0F5C29));
    const __m128 r8_c   = _mm_castsi128_ps(_mm_set1_epi32(0x3D8BAB9D));
    const __m128 r9_c   = _mm_castsi128_ps(_mm_set1_epi32(0x3FC90FDB));
    const __m128 r13_c  = _mm_castsi128_ps(_mm_set1_epi32((int)0xBE2AA8EBu));
    const __m128 r14_c  = _mm_castsi128_ps(_mm_set1_epi32(0x3C0838B4));
    const __m128 r15_c  = _mm_castsi128_ps(_mm_set1_epi32((int)0xB9426D4Du));
    const __m128 zero_f = _mm_setzero_ps();
    const __m128 r5_w   = e9_ls_ld_f(ls, desc_addr + 0x40u);
    /* Fused bswap + spu__t_rot[i] shuffle: output[j] = raw[bswap[rot[i][j]]]. */
    static const __attribute__((aligned(16))) uint8_t k_rot_bswap[16][16] = {
        { 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12 },
        { 4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9, 0, 15, 14, 13 },
        { 5, 4, 3, 2, 9, 8, 7, 6, 13, 12, 11, 10, 1, 0, 15, 14 },
        { 6, 5, 4, 3, 10, 9, 8, 7, 14, 13, 12, 11, 2, 1, 0, 15 },
        { 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0 },
        { 8, 7, 6, 5, 12, 11, 10, 9, 0, 15, 14, 13, 4, 3, 2, 1 },
        { 9, 8, 7, 6, 13, 12, 11, 10, 1, 0, 15, 14, 5, 4, 3, 2 },
        { 10, 9, 8, 7, 14, 13, 12, 11, 2, 1, 0, 15, 6, 5, 4, 3 },
        { 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4 },
        { 12, 11, 10, 9, 0, 15, 14, 13, 4, 3, 2, 1, 8, 7, 6, 5 },
        { 13, 12, 11, 10, 1, 0, 15, 14, 5, 4, 3, 2, 9, 8, 7, 6 },
        { 14, 13, 12, 11, 2, 1, 0, 15, 6, 5, 4, 3, 10, 9, 8, 7 },
        { 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8 },
        { 0, 15, 14, 13, 4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9 },
        { 1, 0, 15, 14, 5, 4, 3, 2, 9, 8, 7, 6, 13, 12, 11, 10 },
        { 2, 1, 0, 15, 6, 5, 4, 3, 10, 9, 8, 7, 14, 13, 12, 11 },
    };

    __m128i r30 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r4 & 0x3FFF0u))), bswap);
    __m128 r31 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[31])));
    __m128 r32 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[32])));
    __m128 r33 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[33])));
    __m128 r34 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[34])));
    __m128 r35 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[35])));
    __m128 r36 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[36])));
    __m128 r37 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[37])));
    __m128 r38 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[38])));
    __m128 r39 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[39])));
    __m128 r40 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[40])));
    __m128 r41 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[41]));
    __m128 r42 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[42]));
    __m128 r43 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[43]));
    __m128 r44 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[44]));
    __m128 r45 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[45]));
    __m128 r46 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[46]));
    __m128 r47 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[47]));
    __m128 r48 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[48]));
    __m128 r49 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[49]));
    __m128 r50 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[50]));
    __m128 r51 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[51]));
    __m128 r52 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[52]));
    __m128 r53 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[53]));
    __m128 r54 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[54]));
    __m128 r55 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[55]));
    __m128 r56 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[56]));
    uint32_t iters = 0u;
    const int do_pf = (r2_step >= 8192u);

    for (;;) {
        iters++;
        int keep_going = ((int32_t)r2_end > (int32_t)r3_ptr0);
        if (__builtin_expect(do_pf, 0) && keep_going)
            _mm_prefetch((const char*)(ls + ((r3_ptr0 + 256u) & 0x3FFF0u)), _MM_HINT_T0);

        __m128 m57 = _mm_cmpgt_ps(r33, r34);
        __m128i r33_i = _mm_castps_si128(r33);
        __m128 r65 = _mm_castsi128_ps(e9_fi_from_frsqest(r33_i, e9_frsqest_m(r33_i)));

        __m128 nr58 = r52;
        __m128 nr52 = r41;
        __m128 t34  = _mm_blendv_ps(r33, r34, m57);
        __m128 t63  = _mm_fmadd_ps(t34, r8_c, r21_c);
        __m128 t67  = _mm_blendv_ps(zero_f, r9_c, m57);

        __m128 p0x, p0y, p0z, p0w, p1x, p1y, p1z, p1w;
#ifdef __AVX2__
        {
            /* 8 contiguous 16B quads = 4 contiguous 32B pairs.  Transpose both
             * 4x4 matrices in the two YMM lanes at once. */
            const uint32_t qa = r3_ptr0 & 0x3FFF0u;
            __m256 yq0, yq1, yq2, yq3;
            if (__builtin_expect(qa <= 0x3FF80u, 1)) {
                const uint8_t* qp = ls + qa;
                yq0 = e9_ptr_ld_f256(qp + 0x00u);
                yq1 = e9_ptr_ld_f256(qp + 0x20u);
                yq2 = e9_ptr_ld_f256(qp + 0x40u);
                yq3 = e9_ptr_ld_f256(qp + 0x60u);
            } else {
                yq0 = e9_pair_ps(e9_ls_ld_f(ls, r3_ptr0 + 0x00u), e9_ls_ld_f(ls, r3_ptr0 + 0x10u));
                yq1 = e9_pair_ps(e9_ls_ld_f(ls, r3_ptr0 + 0x20u), e9_ls_ld_f(ls, r3_ptr0 + 0x30u));
                yq2 = e9_pair_ps(e9_ls_ld_f(ls, r3_ptr0 + 0x40u), e9_ls_ld_f(ls, r3_ptr0 + 0x50u));
                yq3 = e9_pair_ps(e9_ls_ld_f(ls, r3_ptr0 + 0x60u), e9_ls_ld_f(ls, r3_ptr0 + 0x70u));
            }
            __m256 y0, y1, y2, y3;
            e9_transpose4_256(yq0, yq1, yq2, yq3, &y0, &y1, &y2, &y3);
            p0x = _mm256_castps256_ps128(y0); p1x = _mm256_extractf128_ps(y0, 1);
            p0y = _mm256_castps256_ps128(y1); p1y = _mm256_extractf128_ps(y1, 1);
            p0z = _mm256_castps256_ps128(y2); p1z = _mm256_extractf128_ps(y2, 1);
            p0w = _mm256_castps256_ps128(y3); p1w = _mm256_extractf128_ps(y3, 1);
        }
#else
        __m128 q59 = e9_ls_ld_f(ls, r3_ptr0 + 0x00u);
        __m128 q60 = e9_ls_ld_f(ls, r3_ptr0 + 0x20u);
        __m128 q62 = e9_ls_ld_f(ls, r3_ptr0 + 0x40u);
        __m128 q64 = e9_ls_ld_f(ls, r3_ptr0 + 0x60u);
        __m128 q66 = e9_ls_ld_f(ls, r3_ptr0 + 0x10u);
        __m128 q68 = e9_ls_ld_f(ls, r3_ptr0 + 0x30u);
        __m128 q69 = e9_ls_ld_f(ls, r3_ptr0 + 0x50u);
        __m128 q70 = e9_ls_ld_f(ls, r3_ptr0 + 0x70u);
        e9_transpose4(q59, q60, q62, q64, &p0x, &p0y, &p0z, &p0w);
        e9_transpose4(q66, q68, q69, q70, &p1x, &p1y, &p1z, &p1w);
#endif

        __m128 t41  = _mm_fmadd_ps(r15_c, r39, r14_c);
        __m128 t61  = _mm_fmadd_ps(r40, r15_c, r14_c);
        __m128 s_a0 = _mm_mul_ps(_mm_fmadd_ps(t41, r39, r13_c), r39);
        __m128 s_b0 = _mm_mul_ps(_mm_fmadd_ps(t61, r40, r13_c), r40);
        __m128 s_f37 = _mm_mul_ps(r35, r37);
        __m128 s_f35 = _mm_mul_ps(r38, r35);
        __m128 s_f45 = _mm_fmadd_ps(t63, t34, r19_c);
        __m128 s_f71 = _mm_mul_ps(r65, r33);
        __m128 s_f61 = _mm_mul_ps(r65, r16_v);
        __m128 s_f76 = _mm_fmadd_ps(s_f45, t34, r17_c);
        s_f71 = _mm_fnmadd_ps(s_f71, r65, r17_v);

        s_f37 = _mm_fmadd_ps(s_f37, s_a0, s_f37);
        s_f35 = _mm_fmadd_ps(s_f35, s_b0, s_f35);
        __m128 nr34 = _mm_fmadd_ps(s_f76, t34, r17_v);
        __m128 nr35 = _mm_fmadd_ps(s_f71, s_f61, r65);
        __m128 nr36 = _mm_xor_ps(s_f35, r36);

        __m128 nr41 = r45, nr38 = r49, nr49 = r53, nr75 = r42, nr42 = r46, nr73 = r50, nr50 = r54, nr43_in = r43;
        __m128 nr52b = _mm_mul_ps(nr52, s_f37);
        __m128 nr61b = _mm_mul_ps(nr75, s_f37);
        __m128 nr39b = _mm_mul_ps(nr43_in, s_f37);
        __m128 nr37b = _mm_mul_ps(s_f37, r48);
        nr43_in = r47;

        __m128 dot = _mm_mul_ps(p1x, p0x);
        dot = _mm_fmadd_ps(p1y, p0y, dot);
        dot = _mm_fmadd_ps(p1z, p0z, dot);
        __m128 next_r31 = _mm_fmadd_ps(p0w, p1w, dot);

        __m128 nr33 = _mm_mul_ps(nr35, r33);
        __m128 o_x = _mm_fmadd_ps(nr38, nr36, nr52b);
        __m128 o_y = _mm_fmadd_ps(nr73, nr36, nr61b);
        __m128 o_z = _mm_fmadd_ps(r55,  nr36, nr39b);
        __m128 o_w = _mm_fmadd_ps(r56,  nr36, nr37b);

        __m128 next_r32_a = _mm_blendv_ps(nr33, r32, m57);
        __m128 next_r32   = _mm_fmadd_ps(nr34, next_r32_a, t67);

        const __m128i r64_raw = _mm_load_si128(
            (const __m128i*)(ls + (r3_ptr1 & 0x3FFF0u)));

        __m128 out0, out1, out2, out3;
        e9_transpose4(o_x, o_y, o_z, o_w, &out0, &out1, &out2, &out3);

        uint32_t w0   = (uint32_t)_mm_cvtsi128_si32(r30);
        uint32_t w1   = (uint32_t)_mm_extract_epi32(r30, 1);
        uint32_t w3_9 = (uint32_t)_mm_extract_epi32(r30, 3);
        _mm_store_si128((__m128i*)(ls + ((r12_out + ((w3_9 << 16) | (w0 >> 16))) & 0x3FFF0u)), _mm_shuffle_epi8(_mm_castps_si128(out0), bswap));
        _mm_store_si128((__m128i*)(ls + ((r12_out + w0)                          & 0x3FFF0u)), _mm_shuffle_epi8(_mm_castps_si128(out1), bswap));
        _mm_store_si128((__m128i*)(ls + ((r12_out + ((w0 << 16) | (w1 >> 16)))   & 0x3FFF0u)), _mm_shuffle_epi8(_mm_castps_si128(out2), bswap));
        _mm_store_si128((__m128i*)(ls + ((r12_out + w1)                          & 0x3FFF0u)), _mm_shuffle_epi8(_mm_castps_si128(out3), bswap));

        r55 = r51; r51 = p1z;
        r48 = r44; r44 = p0w;
        r56 = nr58;
        r52 = p1w; r41 = nr41; r38 = nr38; r49 = nr49; r42 = nr42; r50 = nr50; r43 = nr43_in;
        r45 = p0x; r46 = p0y; r47 = p0z; r53 = p1x; r54 = p1y;

        r36 = _mm_and_ps(r31, r26_v);
        r37 = _mm_fnmadd_ps(next_r32, r5_w, next_r32);
        __m128 next_r38_f   = _mm_mul_ps(next_r32, r5_w);
        __m128 next_r62     = _mm_fnmadd_ps(next_r31, next_r31, r17_v);
        __m128 next_r32_abs = _mm_or_ps(next_r31, r26_v);
        __m128 next_r34_f   = _mm_mul_ps(next_r31, next_r31);
        __m128 m_small      = _mm_cmpgt_ps(r20_v, next_r32_abs);
        r39 = _mm_mul_ps(r37, r37);
        r40 = _mm_mul_ps(next_r38_f, next_r38_f);
        r33 = _mm_blendv_ps(next_r62, r28_v, m_small);
        r31 = next_r31;
        r32 = next_r32_abs;
        r34 = next_r34_f;
        r35 = nr35;
        r38 = next_r38_f;

        if (!keep_going) break;
        r30 = _mm_shuffle_epi8(r64_raw, _mm_load_si128((const __m128i*)k_rot_bswap[r3_ptr1 & 15u]));
        r3_ptr1 = r3_w1;
        r3_w1   += 8u;
        r3_ptr0 += 128u;
    }

    ctx->gpr[31] = e9_u128_st(_mm_castps_si128(r31));
    ctx->gpr[32] = e9_u128_st(_mm_castps_si128(r32));
    ctx->gpr[33] = e9_u128_st(_mm_castps_si128(r33));
    ctx->gpr[34] = e9_u128_st(_mm_castps_si128(r34));
    ctx->gpr[35] = e9_u128_st(_mm_castps_si128(r35));
    ctx->gpr[36] = e9_u128_st(_mm_castps_si128(r36));
    ctx->gpr[37] = e9_u128_st(_mm_castps_si128(r37));
    ctx->gpr[38] = e9_u128_st(_mm_castps_si128(r38));
    ctx->gpr[39] = e9_u128_st(_mm_castps_si128(r39));
    ctx->gpr[40] = e9_u128_st(_mm_castps_si128(r40));
    ctx->gpr[41] = e9_u128_st(_mm_castps_si128(r41));
    ctx->gpr[42] = e9_u128_st(_mm_castps_si128(r42));
    ctx->gpr[43] = e9_u128_st(_mm_castps_si128(r43));
    ctx->gpr[44] = e9_u128_st(_mm_castps_si128(r44));
    ctx->gpr[45] = e9_u128_st(_mm_castps_si128(r45));
    ctx->gpr[46] = e9_u128_st(_mm_castps_si128(r46));
    ctx->gpr[47] = e9_u128_st(_mm_castps_si128(r47));
    ctx->gpr[48] = e9_u128_st(_mm_castps_si128(r48));
    ctx->gpr[49] = e9_u128_st(_mm_castps_si128(r49));
    ctx->gpr[50] = e9_u128_st(_mm_castps_si128(r50));
    ctx->gpr[51] = e9_u128_st(_mm_castps_si128(r51));
    ctx->gpr[52] = e9_u128_st(_mm_castps_si128(r52));
    ctx->gpr[53] = e9_u128_st(_mm_castps_si128(r53));
    ctx->gpr[54] = e9_u128_st(_mm_castps_si128(r54));
    ctx->gpr[55] = e9_u128_st(_mm_castps_si128(r55));
    ctx->gpr[56] = e9_u128_st(_mm_castps_si128(r56));
    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(iters + 1u);
    return 1;
}

static inline int spu_nk_e9D68_9978(spu_context* ctx) {
    return spu_nk_e9D68_9978_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Kernel 5: e9D68::0000D674 (8.42M PGO block counts!)
 *   Native Edge-Anim bytecode dispatcher + super-dispatch loop.
 *   Hot-path layout (removed inverted unlikely hint) + PGO-ordered dispatch.
 * ============================================================================ */
/* Load the 16-byte payload at r83m (masked to 18 bits).  In the rare wrap case
 * bytes come from the end of LS followed by LS[0..], assembled from two LS
 * quads with a per-byte pshufb/blend (no scalar byte loop). */
static inline __attribute__((always_inline)) __m128i e9_d674_payload(
    const uint8_t* __restrict ls, uint32_t r83m, __m128i bswap)
{
    if (__builtin_expect(r83m <= 0x3FFF0u, 1))
        return _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(ls + r83m)), bswap);
    const __m128i lo = _mm_loadu_si128((const __m128i*)(ls + 0x3FFF0u));
    const __m128i hi = _mm_loadu_si128((const __m128i*)ls);
    const __m128i idx = _mm_add_epi8(
        _mm_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),
        _mm_set1_epi8((char)(r83m & 15u)));
    const __m128i wrap = _mm_cmpgt_epi8(idx, _mm_set1_epi8(15));
    const __m128i raw = _mm_blendv_epi8(
        _mm_shuffle_epi8(lo, idx), _mm_shuffle_epi8(hi, idx), wrap);
    return _mm_shuffle_epi8(raw, bswap);
}

static inline int spu_nk_e9D68_D674(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    uint32_t pc = ctx->gpr[81]._u32[0];
    const __m128i bswap = e9_bswap_mask();
    const u128 r0_d674 = spu_ila(0xD674u);
    static const uint64_t k_nat_ops =
        (1ULL << 8)  | (1ULL << 10) | (1ULL << 16) | (1ULL << 22) |
        (1ULL << 24) | (1ULL << 37) | (1ULL << 40) | (1ULL << 45) |
        (1ULL << 49) | (1ULL << 55) | (1ULL << 56) | (1ULL << 61);
    __m128i r4_v = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + 0xE9D0u)), bswap);

    for (uint32_t iters = 0; iters < 256u; iters++) {
        uint32_t q  = pc & 0x3FFF0u;
        uint32_t o  = pc & 15u;
        uint32_t b0 = ls[q + o];
        uint32_t b1 = ls[q + ((o + 1u) & 15u)];
        uint32_t r83 = pc + 2u;
        uint32_t r81_next = r83 + (b0 << 1);
        const int valid = (b0 <= 8u && b1 <= 61u);
        uint32_t target;
        if (__builtin_expect(!valid, 0)) {
            target = 0xDD60u;
        } else {
            uint32_t raw_t;
            memcpy(&raw_t, ls + (0xE850u + (b1 << 2)), 4);
            target = __builtin_bswap32(raw_t);
        }

        /* Hot super-dispatch path (ordered by e9D68 PGO counts; guards against 0xE850 patching). */
        if (__builtin_expect(iters < 255u && valid && (((k_nat_ops >> b1) & 1ULL) != 0ULL), 1)) {
            if (target == 0x4040u) {
                pc = r81_next;
                ctx->steps++;
                continue;
            }
            __m128i pay_v = e9_d674_payload(ls, r83 & 0x3FFFFu, bswap);
            u128 payload; memcpy(&payload, &pay_v, 16);
            u128 r4; memcpy(&r4, &r4_v, 16);
            int done = 0;
            if (target == 0x5DE8u)      done = spu_nk_e9D68_5DE8_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0x9978u) done = spu_nk_e9D68_9978_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0x6598u) done = spu_nk_e9D68_6598_args(ctx, payload, r4, r0_d674);
            else if (target == 0x5948u) done = spu_nk_e9D68_5948_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0x9C18u) done = spu_nk_e9D68_9C18_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0xD170u) done = spu_nk_e9D68_D170_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0xD068u) done = spu_nk_e9D68_D068_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0x7F18u) done = spu_nk_e9D68_7F18_args(ctx, payload, r4, r0_d674);
            else if (target == 0xC7A0u) done = spu_nk_e9D68_C7A0_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0x8248u) done = spu_nk_e9D68_8248_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0x80B8u) done = spu_nk_e9D68_80B8_args(ctx, payload, r4, r0_d674, 1);
            if (done) {
                r4_v = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + 0xE9D0u)), bswap);
                pc = r81_next;
                ctx->steps++;
                continue;
            }
        }

        __m128i pay_v = e9_d674_payload(ls, r83 & 0x3FFFFu, bswap);

        const uint32_t bad_b0 = (b0 > 8u) ? 0xFFFFFFFFu : 0u;
        const uint32_t bad_b1 = (b1 > 61u) ? 0xFFFFFFFFu : 0u;
        ctx->gpr[0]  = r0_d674;
        _mm_storeu_si128((__m128i*)&ctx->gpr[2], pay_v);
        _mm_storeu_si128((__m128i*)&ctx->gpr[3], pay_v);
        _mm_storeu_si128((__m128i*)&ctx->gpr[4], r4_v);
        ctx->gpr[7]  = spu_ila(0xDD60u);
        ctx->gpr[8]  = spu_splat_u32(bad_b0);
        ctx->gpr[9]  = spu_splat_u32(bad_b1);
        ctx->gpr[81] = spu_splat_u32(r81_next);
        ctx->gpr[82] = spu_splat_u32(b1);
        ctx->gpr[83] = spu_splat_u32(r83);
        ctx->gpr[84] = spu_splat_u32(target);
        ctx->pc = target;
        ctx->steps++;
        return 1;
    }
    return 0;
}

#else
static inline int spu_nk_e9D68_80B8(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_8248(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_9C18(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_C7A0(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_7CC0(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_6598(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_D170(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_7F18(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_D068(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_5948(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_5DE8(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_9978(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_D674(spu_context* ctx) { (void)ctx; return 0; }
#endif

#endif /* PS3RECOMP_SPU_E9D68_VM_H */
