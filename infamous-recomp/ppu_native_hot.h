/* ppu_native_hot.h -- Cross-vendor portable native SIMD accelerators for hot
 * pure/self-contained PPU main-thread functions in inFamous (BCES00220).
 *
 * Wave 31 + Wave 32 + Wave 33: accelerates 4 highest-impact pure/near-leaf
 * kernels identified in live PS3_PROF_MAIN=1 profiling (177.3 -> 200+ FPS):
 *
 *   1. ppu_native_00369118  -- BSP-tree segment clipper (0.75% main + called by
 *                              func_00369698 -> func_0011F230 -> func_002AF2F8).
 *                              100% pure leaf, 0 calls. Empty-tree fast exit,
 *                              compact 32B AoS 64-entry fast stack (2 KB, no
 *                              Windows 4 KB __chkstk; depth >= 64 falls back),
 *                              tracked cur_count (skips sraw32 + imul), and
 *                              disjoint tree_ea reload skip on leaf writes.
 *   2. ppu_native_00337030  -- BVH/KD-tree AABB-vs-plane overlap query (hot
 *                              callee of func_00221F90 [4.57% main] + 13 other
 *                              call sites). 100% pure leaf (func_004CC430 is
 *                              `return;`). Drops dead w_const loads/blends and
 *                              +0.0f adds, uses sign-selected p/n-vertex
 *                              blendv (AVX2 dual d_min/d_max under __AVX2__)
 *                              with zero cmpunord/movemask on finite ordered
 *                              AABBs, and single unbranched 64-bit child-pair
 *                              loads under V243A.
 *   3. ppu_native_00385700  -- OBB/AABB 4x4 matrix transform (hot callee of
 *                              func_00221F90 [4.57% main] + 36 other call
 *                              sites). 100% pure leaf, 0 calls. Drops dead
 *                              one_ea load and w-blends, drops redundant +0.0f
 *                              on e1/e2, stays 128-bit (VEX under -mavx2) to
 *                              avoid YMM cross-lane and vzeroupper overhead.
 *   4. ppu_native_002AF2F8  -- Sphere-overlap linked-list scanner (1.10% main).
 *                              Empty-list fast path, first-node prefetch,
 *                              4-lane simultaneous (dx, dy, dz, -(qr+cr))^2
 *                              culling loop, and cold noinline hit continuation
 *                              so the 0-hit fast path uses zero callee-saved
 *                              XMM spills and a 72B frame (down from 648B).
 *
 * Contract:
 *   - Every ppu_native_XXXX(ppu_context* ctx) returns 1 if handled, 0 to fall
 *     back to the lifted body unchanged.
 *   - 100% cross-vendor portable (AMD, NVIDIA, Intel): explicit AVX2 guarded by
 *     __AVX2__, SSE4.1 fallback under __SSE4_1__, and pure scalar IEEE-754
 *     fallback when __SSE4_1__ is absent or PNH_FORCE_SCALAR is defined.
 *   - Strictly unfused IEEE-754 float32 (matching the lifter's VMX templates
 *     and /clang:-ffp-contract=off), including signed-zero, subnormal, and
 *     PPC NaN semantics (default positive QNaN 0x7FC00000 / quieted payload).
 *   - Honors g_v243a_stflag store coherency and V243A_PICK() when compiled
 *     with ppu_memory_v243.h; falls back to vm_read/vm_write/ppu_stvx16
 *     otherwise.
 *
 * Integration (see ppu_regcache_v241.py):
 *   Include right after FP_HELPERS (so ppu_recomp.h + ppu_memory_v243.h are
 *   already visible), and guard entry of each target function with:
 *       if (ppu_native_XXXX(ctx)) return;
 */
#pragma once
#ifndef PPU_NATIVE_HOT_H
#define PPU_NATIVE_HOT_H

#include <stdint.h>
#include <string.h>
#include <math.h>

#if defined(PNH_USE_BLOOD_HYBRID) && !defined(PS3RECOMP_BLOOD_HYBRID_H)
#  include "ps3emu/blood_hybrid.h"
#endif

#if defined(__SSE4_1__) && !defined(PNH_FORCE_SCALAR)
#  define PNH_USE_SSE41 1
#  include <immintrin.h>
#else
#  define PNH_USE_SSE41 0
#endif

#if PNH_USE_SSE41 && defined(__AVX2__)
#  define PNH_USE_AVX2 1
#else
#  define PNH_USE_AVX2 0
#endif

#if defined(__clang__) || defined(__GNUC__)
#  define PNH_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define PNH_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define PNH_BSWAP16(x)  __builtin_bswap16((uint16_t)(x))
#  define PNH_BSWAP32(x)  __builtin_bswap32((uint32_t)(x))
#  define PNH_BSWAP64(x)  __builtin_bswap64((uint64_t)(x))
#  define PNH_NOINLINE    __attribute__((noinline))
#  define PNH_UNUSED      __attribute__((unused))
#else
#  define PNH_LIKELY(x)   (x)
#  define PNH_UNLIKELY(x) (x)
#  if defined(_MSC_VER)
#    define PNH_NOINLINE    __declspec(noinline)
#  else
#    define PNH_NOINLINE
#  endif
#  define PNH_UNUSED
static inline uint16_t pnh_bswap16_p(uint16_t x) { return (uint16_t)((x >> 8) | (x << 8)); }
static inline uint32_t pnh_bswap32_p(uint32_t x) {
    return (x >> 24) | ((x >> 8) & 0x0000FF00u) | ((x << 8) & 0x00FF0000u) | (x << 24);
}
static inline uint64_t pnh_bswap64_p(uint64_t x) {
    return ((uint64_t)pnh_bswap32_p((uint32_t)x) << 32) | pnh_bswap32_p((uint32_t)(x >> 32));
}
#  define PNH_BSWAP16(x) pnh_bswap16_p((uint16_t)(x))
#  define PNH_BSWAP32(x) pnh_bswap32_p((uint32_t)(x))
#  define PNH_BSWAP64(x) pnh_bswap64_p((uint64_t)(x))
#endif

#if defined(__STDC_VERSION__) || defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif

/* ---------------------------------------------------------------------------
 * Guest memory & coherency helpers (honors v243A lean mode + g_v243a_stflag)
 * -------------------------------------------------------------------------*/
#if defined(V243A_PICK)
#  define PNH_HAS_V243A 1
static inline int      pnh_gate_ok(void) { return V243A_PICK(); }
static inline int      pnh_ld_vx_ok(uint32_t ea) { (void)ea; return 1; }
static inline uint8_t  pnh_ld8 (uint8_t* b, uint32_t a) { return ppu__ld8L (b, a); }
static inline uint16_t pnh_ld16(uint8_t* b, uint32_t a) { return ppu__ld16L(b, a); }
static inline uint32_t pnh_ld32(uint8_t* b, uint32_t a) { return ppu__ld32L(b, a); }
static inline uint64_t pnh_ld64(uint8_t* b, uint32_t a) { return ppu__ld64L(b, a); }
static inline void     pnh_st8 (uint8_t* b, uint32_t a, uint8_t  v) { ppu__st8L (b, a, v); }
static inline void     pnh_st16(uint8_t* b, uint32_t a, uint16_t v) { ppu__st16L(b, a, v); }
static inline void     pnh_st32(uint8_t* b, uint32_t a, uint32_t v) { ppu__st32L(b, a, v); }
static inline void     pnh_st64(uint8_t* b, uint32_t a, uint64_t v) { ppu__st64L(b, a, v); }
static inline void     pnh_stvx16(uint8_t* b, uint32_t ea, const void* s) { ppu__stvx16L(b, ea, s); }
/* Valid only when (hi - lo) < 128 so [lo, hi] spans at most 2 128-byte lines. */
static inline int pnh_st_range_ok(uint32_t lo, uint32_t hi) {
    return PNH_LIKELY(lo >= 0x1000u && hi >= lo && hi < 0xE0000000u &&
                      !(g_v243a_stflag[lo >> 7] & 7u) &&
                      !(g_v243a_stflag[hi >> 7] & 7u));
}
static inline int pnh_bulk_ld_ok(uint32_t lo, uint64_t byte_len) {
    return PNH_LIKELY(byte_len > 0u && byte_len <= 0xE0000000ULL &&
                      (uint64_t)lo + byte_len <= 0xE0000000ULL);
}
static inline int pnh_bulk_st_ok(uint32_t lo, uint64_t byte_len) {
    if (PNH_UNLIKELY(byte_len == 0u || lo < 0x1000u || byte_len > 0xE0000000ULL ||
                     (uint64_t)lo + byte_len > 0xE0000000ULL))
        return 0;
    uint32_t hi = (uint32_t)((uint64_t)lo + byte_len - 1u);
    uint32_t l0 = lo >> 7;
    uint32_t l1 = hi >> 7;
    for (uint32_t l = l0; l <= l1; l++) {
        if (PNH_UNLIKELY(g_v243a_stflag[l] & 7u)) return 0;
    }
    return 1;
}
#else
#  define PNH_HAS_V243A 0
static inline int      pnh_gate_ok(void) { return 1; }
static inline int      pnh_ld_vx_ok(uint32_t ea) { return ((uint64_t)(ea & ~0xFu) + 16u) <= g_ppu_ld_lim; }
static inline uint8_t  pnh_ld8 (uint8_t* b, uint32_t a) { (void)b; return vm_read8 (a); }
static inline uint16_t pnh_ld16(uint8_t* b, uint32_t a) { (void)b; return vm_read16(a); }
static inline uint32_t pnh_ld32(uint8_t* b, uint32_t a) { (void)b; return vm_read32(a); }
static inline uint64_t pnh_ld64(uint8_t* b, uint32_t a) { (void)b; return vm_read64(a); }
static inline void     pnh_st8 (uint8_t* b, uint32_t a, uint8_t  v) { (void)b; vm_write8 (a, v); }
static inline void     pnh_st16(uint8_t* b, uint32_t a, uint16_t v) { (void)b; vm_write16(a, v); }
static inline void     pnh_st32(uint8_t* b, uint32_t a, uint32_t v) { (void)b; vm_write32(a, v); }
static inline void     pnh_st64(uint8_t* b, uint32_t a, uint64_t v) { (void)b; vm_write64(a, v); }
static inline void     pnh_stvx16(uint8_t* b, uint32_t ea, const void* s) { (void)b; (ppu_stvx16)(ea, s); }
static inline int      pnh_st_range_ok(uint32_t lo, uint32_t hi) { (void)lo; (void)hi; return 0; }
static inline int      pnh_bulk_ld_ok(uint32_t lo, uint64_t byte_len) {
    return PNH_LIKELY(byte_len > 0u && (uint64_t)lo + byte_len <= g_ppu_ld_lim);
}
static inline int      pnh_bulk_st_ok(uint32_t lo, uint64_t byte_len) {
    (void)lo; (void)byte_len; return 0;
}
#endif

static inline float pnh_ldf32(uint8_t* b, uint32_t a) {
    uint32_t u = pnh_ld32(b, a);
    float f; memcpy(&f, &u, 4); return f;
}
static inline void pnh_stf32(uint8_t* b, uint32_t a, float f) {
    uint32_t u; memcpy(&u, &f, 4);
    pnh_st32(b, a, u);
}
static inline void pnh_st32_raw(uint8_t* b, uint32_t a, uint32_t v) {
    uint32_t w = PNH_BSWAP32(v);
    memcpy(b + a, &w, 4);
}
static inline void pnh_st64_raw(uint8_t* b, uint32_t a, uint64_t v) {
    uint64_t w = PNH_BSWAP64(v);
    memcpy(b + a, &w, 8);
}
static inline void pnh_stf32_raw(uint8_t* b, uint32_t a, float f) {
    uint32_t u; memcpy(&u, &f, 4);
    pnh_st32_raw(b, a, u);
}

#if PNH_USE_SSE41
static inline void pnh_prefetch_t0(const void* p) { _mm_prefetch((const char*)p, _MM_HINT_T0); }
#else
static inline void pnh_prefetch_t0(const void* p) { (void)p; }
#endif

/* ---------------------------------------------------------------------------
 * Exact PPC scalar FP NaN helpers & sraw helper
 * -------------------------------------------------------------------------*/
static inline double pnh_fp_quiet_f64(double x) {
    uint64_t b; memcpy(&b, &x, 8);
    b |= 0x0008000000000000ULL;
    memcpy(&x, &b, 8);
    return x;
}
static inline double pnh_fp_default_qnan_f64(void) {
    uint64_t q = 0x7FF8000000000000ULL;
    double d; memcpy(&d, &q, 8);
    return d;
}
static inline double pnh_fp_bin_f64(double a, double b, double r) {
    if (a != a) return pnh_fp_quiet_f64(a);
    if (b != b) return pnh_fp_quiet_f64(b);
    if (r != r) return pnh_fp_default_qnan_f64();
    return r;
}
static inline float pnh_fsub_f32(float a, float b) {
    float r = a - b;
    if (PNH_UNLIKELY(r != r)) {
        double da = (double)a, db = (double)b;
        return (float)pnh_fp_bin_f64(da, db, da - db);
    }
    return r;
}
static inline float pnh_fdiv_f32(float a, float b) {
    float r = a / b;
    if (PNH_UNLIKELY(r != r)) {
        double da = (double)a, db = (double)b;
        return (float)pnh_fp_bin_f64(da, db, da / db);
    }
    return r;
}
static inline int32_t pnh_sraw32(uint32_t* xer, int32_t rs, int n) {
    uint32_t sh = (uint32_t)n & 63u;
    int32_t res;
    uint32_t ca;
    if (sh == 0u) {
        res = rs; ca = 0u;
    } else if (sh >= 32u) {
        res = rs >> 31; ca = (rs < 0) ? 1u : 0u;
    } else {
        uint32_t mask = (1u << sh) - 1u;
        ca = (rs < 0 && (((uint32_t)rs & mask) != 0u)) ? 1u : 0u;
        res = rs >> sh;
    }
    *xer = (*xer & ~(1u << 29)) | (ca << 29);
    return res;
}
static inline uint32_t pnh_cr_s32(int32_t a, int32_t b) {
    return (a < b) ? 8u : (a > b) ? 4u : 2u;
}
static inline uint32_t pnh_cr_u32(uint32_t a, uint32_t b) {
    return (a < b) ? 8u : (a > b) ? 4u : 2u;
}

/* ---------------------------------------------------------------------------
 * Portable 4-lane float32 SIMD layer (raw big-endian 16B <-> native LE f4)
 * -------------------------------------------------------------------------*/
typedef struct { uint8_t b[16]; } pnh_u128;

#if PNH_USE_SSE41
typedef __m128 pnh_f4;

static inline __m128i pnh_bswap128(__m128i x) {
    return _mm_shuffle_epi8(x, _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12));
}
static inline __m128i pnh_ldvx_raw_i(const uint8_t* vmb, uint32_t ea) {
    return _mm_loadu_si128((const __m128i*)(vmb + (ea & ~0xFu)));
}
static inline pnh_u128 pnh_u128_from_i(__m128i x) {
    pnh_u128 r; _mm_storeu_si128((__m128i*)r.b, x); return r;
}
static inline __m128i pnh_i_from_u128(pnh_u128 x) {
    return _mm_loadu_si128((const __m128i*)x.b);
}
static inline pnh_f4 pnh_i_to_f4(__m128i x) {
    return _mm_castsi128_ps(pnh_bswap128(x));
}
static inline __m128i pnh_f4_to_i(pnh_f4 x) {
    return pnh_bswap128(_mm_castps_si128(x));
}
static inline pnh_f4 pnh_ld_f4(const uint8_t* vmb, uint32_t ea) {
    return pnh_i_to_f4(pnh_ldvx_raw_i(vmb, ea));
}
static inline void pnh_st_f4_raw(uint8_t* vmb, uint32_t ea, pnh_f4 v) {
    _mm_storeu_si128((__m128i*)(vmb + (ea & ~0xFu)), pnh_f4_to_i(v));
}
static inline void pnh_st_i_raw(uint8_t* vmb, uint32_t ea, __m128i v) {
    _mm_storeu_si128((__m128i*)(vmb + (ea & ~0xFu)), v);
}
static inline pnh_f4 pnh_zero_f4(void) { return _mm_setzero_ps(); }
static inline pnh_f4 pnh_splat_f4(float x) { return _mm_set1_ps(x); }
static inline pnh_f4 pnh_add_f4(pnh_f4 a, pnh_f4 b) { return _mm_add_ps(a, b); }
static inline pnh_f4 pnh_sub_f4(pnh_f4 a, pnh_f4 b) { return _mm_sub_ps(a, b); }
static inline pnh_f4 pnh_mul_f4(pnh_f4 a, pnh_f4 b) { return _mm_mul_ps(a, b); }
/* Strictly unfused: matches VMX emulation (_mm_add_ps(_mm_mul_ps(a, b), c)). */
static inline pnh_f4 pnh_madd_f4(pnh_f4 a, pnh_f4 b, pnh_f4 c) {
    return _mm_add_ps(_mm_mul_ps(a, b), c);
}
static inline pnh_f4 pnh_abs_f4(pnh_f4 a) {
    return _mm_and_ps(a, _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF)));
}
static inline pnh_f4 pnh_neg_w_f4(pnh_f4 a) {
    return _mm_xor_ps(a, _mm_setr_ps(0.0f, 0.0f, 0.0f, -0.0f));
}
static inline pnh_f4 pnh_splat_lane0(pnh_f4 v) { return _mm_shuffle_ps(v, v, 0x00); }
static inline pnh_f4 pnh_splat_lane1(pnh_f4 v) { return _mm_shuffle_ps(v, v, 0x55); }
static inline pnh_f4 pnh_splat_lane2(pnh_f4 v) { return _mm_shuffle_ps(v, v, 0xAA); }
static inline pnh_f4 pnh_splat_lane3(pnh_f4 v) { return _mm_shuffle_ps(v, v, 0xFF); }
static inline float  pnh_lane0(pnh_f4 v) { return _mm_cvtss_f32(v); }
static inline pnh_f4 pnh_set_w(pnh_f4 xyz, pnh_f4 w) {
    return _mm_blend_ps(xyz, w, 0x8);
}
/* Exact match to lifter's v241_vmax / v241_vmin (signed-zero + NaN).
 * For ordered finite lanes maxps/minps picks the numeric extreme; the
 * opposite operand order resolves equal values, and AND (vmax) / OR (vmin)
 * of the two results reproduces the PPC signed-zero tie rule:
 *   vmax(+0,-0)=+0, vmax(-0,+0)=+0, vmax(-0,-0)=-0;
 *   vmin(+0,-0)=-0, vmin(-0,+0)=-0, vmin(+0,+0)=+0.
 * NaN priority is unchanged (quieted a, else quieted b). */
static inline pnh_f4 pnh_vmax_f4(pnh_f4 a, pnh_f4 b) {
    __m128 r = _mm_and_ps(_mm_max_ps(a, b), _mm_max_ps(b, a));
    r = _mm_blendv_ps(r, _mm_add_ps(b, b), _mm_cmpunord_ps(b, b));
    return _mm_blendv_ps(r, _mm_add_ps(a, a), _mm_cmpunord_ps(a, a));
}
static inline pnh_f4 pnh_vmin_f4(pnh_f4 a, pnh_f4 b) {
    __m128 r = _mm_or_ps(_mm_min_ps(a, b), _mm_min_ps(b, a));
    r = _mm_blendv_ps(r, _mm_add_ps(b, b), _mm_cmpunord_ps(b, b));
    return _mm_blendv_ps(r, _mm_add_ps(a, a), _mm_cmpunord_ps(a, a));
}
/* Exact match to lifter's ((m.x + m.y) + m.z) lane-0 reduction.
 * Uses movehdup + unpackhi so non-AVX SSE4.1 avoids extra movaps copies. */
static inline float pnh_hsum3(pnh_f4 v) {
    __m128 y = _mm_movehdup_ps(v);
    __m128 z = _mm_unpackhi_ps(v, v);
    return _mm_cvtss_f32(_mm_add_ss(_mm_add_ss(v, y), z));
}
#if PNH_USE_AVX2
static inline __m256i pnh_bswap256(__m256i x) {
    return _mm256_shuffle_epi8(x, _mm256_setr_epi8(
        3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
        3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12));
}
static inline __m256 pnh_ld_f4_pair(const uint8_t* vmb, uint32_t ea_aligned) {
    return _mm256_castsi256_ps(pnh_bswap256(_mm256_loadu_si256((const __m256i*)(vmb + ea_aligned))));
}
static inline __m256 pnh_pair128(__m128 lo, __m128 hi) {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}
static inline __m256 pnh_bcast128(__m128 v) {
    return _mm256_castsi256_ps(_mm256_broadcastsi128_si256(_mm_castps_si128(v)));
}
static inline __m256 pnh_hsum3_256(__m256 v) {
    __m256 y = _mm256_permute_ps(v, 0x55);
    __m256 z = _mm256_permute_ps(v, 0xAA);
    return _mm256_add_ps(_mm256_add_ps(v, y), z);
}
#endif
#else
typedef struct { float x, y, z, w; } pnh_f4;

static inline pnh_u128 pnh_ldvx_raw_u(const uint8_t* vmb, uint32_t ea) {
    pnh_u128 r; memcpy(r.b, vmb + (ea & ~0xFu), 16); return r;
}
static inline pnh_f4 pnh_u128_to_f4(pnh_u128 r) {
    uint32_t w[4]; float f[4];
    memcpy(w, r.b, 16);
    for (int i = 0; i < 4; i++) { w[i] = PNH_BSWAP32(w[i]); memcpy(&f[i], &w[i], 4); }
    pnh_f4 o = { f[0], f[1], f[2], f[3] };
    return o;
}
static inline pnh_u128 pnh_f4_to_u128(pnh_f4 v) {
    float f[4] = { v.x, v.y, v.z, v.w }; uint32_t w[4];
    for (int i = 0; i < 4; i++) { memcpy(&w[i], &f[i], 4); w[i] = PNH_BSWAP32(w[i]); }
    pnh_u128 o; memcpy(o.b, w, 16); return o;
}
static inline pnh_f4 pnh_ld_f4(const uint8_t* vmb, uint32_t ea) {
    return pnh_u128_to_f4(pnh_ldvx_raw_u(vmb, ea));
}
static inline void pnh_st_f4_raw(uint8_t* vmb, uint32_t ea, pnh_f4 v) {
    pnh_u128 u = pnh_f4_to_u128(v);
    memcpy(vmb + (ea & ~0xFu), u.b, 16);
}
static inline void pnh_st_u_raw(uint8_t* vmb, uint32_t ea, pnh_u128 v) {
    memcpy(vmb + (ea & ~0xFu), v.b, 16);
}
static inline pnh_f4 pnh_zero_f4(void) { pnh_f4 r = { 0.0f, 0.0f, 0.0f, 0.0f }; return r; }
static inline pnh_f4 pnh_splat_f4(float x) { pnh_f4 r = { x, x, x, x }; return r; }
static inline pnh_f4 pnh_add_f4(pnh_f4 a, pnh_f4 b) { pnh_f4 r = { a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w }; return r; }
static inline pnh_f4 pnh_sub_f4(pnh_f4 a, pnh_f4 b) { pnh_f4 r = { a.x-b.x, a.y-b.y, a.z-b.z, a.w-b.w }; return r; }
static inline pnh_f4 pnh_mul_f4(pnh_f4 a, pnh_f4 b) { pnh_f4 r = { a.x*b.x, a.y*b.y, a.z*b.z, a.w*b.w }; return r; }
static inline pnh_f4 pnh_madd_f4(pnh_f4 a, pnh_f4 b, pnh_f4 c) {
    pnh_f4 r = { a.x*b.x + c.x, a.y*b.y + c.y, a.z*b.z + c.z, a.w*b.w + c.w };
    return r;
}
static inline float pnh_abs_f32(float x) {
    uint32_t u; memcpy(&u, &x, 4); u &= 0x7FFFFFFFu; memcpy(&x, &u, 4); return x;
}
static inline pnh_f4 pnh_abs_f4(pnh_f4 a) {
    pnh_f4 r = { pnh_abs_f32(a.x), pnh_abs_f32(a.y), pnh_abs_f32(a.z), pnh_abs_f32(a.w) };
    return r;
}
static inline pnh_f4 pnh_neg_w_f4(pnh_f4 a) {
    uint32_t uw; memcpy(&uw, &a.w, 4); uw ^= 0x80000000u; memcpy(&a.w, &uw, 4);
    return a;
}
static inline pnh_f4 pnh_splat_lane0(pnh_f4 v) { return pnh_splat_f4(v.x); }
static inline pnh_f4 pnh_splat_lane1(pnh_f4 v) { return pnh_splat_f4(v.y); }
static inline pnh_f4 pnh_splat_lane2(pnh_f4 v) { return pnh_splat_f4(v.z); }
static inline pnh_f4 pnh_splat_lane3(pnh_f4 v) { return pnh_splat_f4(v.w); }
static inline float  pnh_lane0(pnh_f4 v) { return v.x; }
static inline pnh_f4 pnh_set_w(pnh_f4 xyz, pnh_f4 w) {
    pnh_f4 r = { xyz.x, xyz.y, xyz.z, w.w }; return r;
}
static inline float pnh_vmax_s(float a, float b) {
    if (a != a) return a + a;
    if (b != b) return b + b;
    if (a > b) return a;
    if (b > a) return b;
    uint32_t ua; memcpy(&ua, &a, 4);
    return (ua >> 31) ? b : a;
}
static inline float pnh_vmin_s(float a, float b) {
    if (a != a) return a + a;
    if (b != b) return b + b;
    if (a < b) return a;
    if (b < a) return b;
    uint32_t ua; memcpy(&ua, &a, 4);
    return (ua >> 31) ? a : b;
}
static inline pnh_f4 pnh_vmax_f4(pnh_f4 a, pnh_f4 b) {
    pnh_f4 r = { pnh_vmax_s(a.x,b.x), pnh_vmax_s(a.y,b.y), pnh_vmax_s(a.z,b.z), pnh_vmax_s(a.w,b.w) };
    return r;
}
static inline pnh_f4 pnh_vmin_f4(pnh_f4 a, pnh_f4 b) {
    pnh_f4 r = { pnh_vmin_s(a.x,b.x), pnh_vmin_s(a.y,b.y), pnh_vmin_s(a.z,b.z), pnh_vmin_s(a.w,b.w) };
    return r;
}
static inline float pnh_hsum3(pnh_f4 v) { return (v.x + v.y) + v.z; }
#endif

static inline uint32_t pnh_bsp_node_ea_base(uint32_t nodes_base, uint32_t max_node_ea, int16_t idx) {
    if (idx < 0) return 0u;
    uint32_t cand = nodes_base + (uint32_t)(int32_t)idx * 6u;
    return (cand < max_node_ea) ? cand : 0u;
}

/* ===========================================================================
 * 1. func_00369118 -- Non-recursive BSP-tree segment clipper (pure leaf)
 *    Inputs:  r3 = tree_ea, r4 = max_node_ea, r9 = max_out (i32),
 *             r10 = out_base, r2 = TOC, r1 = SP, vr[2] = p0, vr[3] = p1
 *    Returns: r3 = sign-extended int32 count of written 0x70-byte records
 *    Preserves all callee-saved GPR/FPR/VR, r1, r2, r4, vr[2], vr[3], lr, ctr,
 *    plus exact ctx->xer, ctx->cr (CR0), ctx->fpr[8..9].
 * =========================================================================*/
#if PNH_USE_SSE41
typedef __m128i pnh_bsp_raw16;
#else
typedef pnh_u128 pnh_bsp_raw16;
#endif

static inline int ppu_native_00369118(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint32_t sp_in = (uint32_t)ctx->gpr[1];
    const uint32_t out_base = (uint32_t)ctx->gpr[10];
    if (PNH_UNLIKELY(((sp_in | out_base) & 0xFu) != 0u)) return 0;

    const uint32_t tree_ea = (uint32_t)ctx->gpr[3];
    const uint32_t max_node_ea = (uint32_t)ctx->gpr[4];
    const int32_t  max_out = (int32_t)ctx->gpr[9];
    const uint32_t toc_ptr = pnh_ld32(vmb, (uint32_t)ctx->gpr[2] - 0x7AA0u);
    const uint32_t w_const_ea = pnh_ld32(vmb, toc_ptr - 0x7F80u);
    const uint32_t perm_ea = pnh_ld32(vmb, toc_ptr - 0x7F84u);
    if (PNH_UNLIKELY(!pnh_ld_vx_ok(w_const_ea) || !pnh_ld_vx_ok(perm_ea))) return 0;

    /* Fast broadcast expects standard lvsl lane-0 permute {0x10,0x11,0x12,0x13}. */
    static const uint8_t std_perm[4] = { 0x10u, 0x11u, 0x12u, 0x13u };
    if (PNH_UNLIKELY(memcmp(vmb + (perm_ea & ~0xFu), std_perm, 4) != 0)) return 0;

    const float eps = pnh_ldf32(vmb, toc_ptr - 0x7FECu);
    const double eps_d = (double)eps;

    /* Hoist tree pointers across internal node traversal; reload only if a leaf write could alias tree_ea. */
    uint32_t planes_base = pnh_ld32(vmb, tree_ea);
    uint32_t nodes_base  = pnh_ld32(vmb, tree_ea + 8u);
    const int16_t root_idx = (int16_t)pnh_ld16(vmb, tree_ea + 0x18u);
    uint32_t cur_node = pnh_bsp_node_ea_base(nodes_base, max_node_ea, root_idx);

    if (PNH_UNLIKELY(cur_node == 0u)) {
        ctx->gpr[3] = 0u;
        ctx->xer &= ~(1u << 29);
        ctx->cr = (ctx->cr & ~0xFu) | 2u;
        ctx->fpr[8] = eps_d;
        ctx->fpr[9] = 1.0;
        return 1;
    }

    /* Load raw unmasked segment endpoints from ctx->vr[2], ctx->vr[3]. */
#if PNH_USE_SSE41
    const __m128i p0_raw_i = _mm_loadu_si128((const __m128i*)ctx->vr[2].b);
    const __m128i p1_raw_i = _mm_loadu_si128((const __m128i*)ctx->vr[3].b);
    const pnh_f4 p0_raw = pnh_i_to_f4(p0_raw_i);
    const pnh_f4 p1_raw = pnh_i_to_f4(p1_raw_i);
    const __m128i zero_i = _mm_setzero_si128();
#else
    pnh_u128 p0_raw_u, p1_raw_u;
    memcpy(p0_raw_u.b, ctx->vr[2].b, 16);
    memcpy(p1_raw_u.b, ctx->vr[3].b, 16);
    const pnh_f4 p0_raw = pnh_u128_to_f4(p0_raw_u);
    const pnh_f4 p1_raw = pnh_u128_to_f4(p1_raw_u);
    const pnh_u128 zero_u = { {0} };
#endif
    const pnh_f4 zero = pnh_zero_f4();
    const uint32_t inv7 = 0xB6DB6DB7u;
    uint32_t xer = ctx->xer;
    uint32_t cr  = ctx->cr;

    /* Compact 32B AoS fast stack (64 entries = 2 KB, well under Windows 4 KB __chkstk;
     * depth >= 64 falls back cleanly to lifted body with zero extra register pressure). */
    typedef struct {
        pnh_bsp_raw16 plane_raw;
        uint32_t      node;
        uint32_t      plane_ea;
        float         t_val;
        uint8_t       flag;
    } pnh_bsp_entry;

    pnh_bsp_entry stack[64];
    pnh_bsp_entry cur;
#if PNH_USE_SSE41
    stack[0].plane_raw = zero_i;
    cur.plane_raw = zero_i;
#else
    stack[0].plane_raw = zero_u;
    cur.plane_raw = zero_u;
#endif
    stack[0].node = 0u;
    stack[0].plane_ea = 0u;
    stack[0].t_val = 1.0f;
    stack[0].flag = 0u;
    uint32_t sp = 0u;

    cur.node = cur_node;
    cur.plane_ea = 0u;
    cur.t_val = 0.0f;
    cur.flag = 0u;

    uint32_t out_ptr = out_base;
    uint32_t last_out = 0u;
    int32_t  cur_count = 0;

    for (;;) {
        if (cur.node != 0u) {
            const uint32_t node_ea = cur.node;
            const uint32_t plane_idx = (uint32_t)pnh_ld16(vmb, node_ea);
            const uint32_t plane_ea = planes_base + (plane_idx << 4);
            if (PNH_UNLIKELY(!pnh_ld_vx_ok(plane_ea))) return 0;

#if PNH_USE_SSE41
            const __m128i plane_raw = pnh_ldvx_raw_i(vmb, plane_ea);
            const pnh_f4  plane_f   = pnh_i_to_f4(plane_raw);
#else
            const pnh_u128 plane_raw = pnh_ldvx_raw_u(vmb, plane_ea);
            const pnh_f4   plane_f   = pnh_u128_to_f4(plane_raw);
#endif
            const float pw = pnh_lane0(pnh_splat_lane3(plane_f));
            const float d0 = pnh_hsum3(pnh_madd_f4(plane_f, p0_raw, zero)) - pw;
            const float d1 = pnh_hsum3(pnh_madd_f4(plane_f, p1_raw, zero)) - pw;

            /* Exact branch semantics of loc_00369234..loc_00369690 (float32 widens losslessly to f64). */
            int split = 0;
            int go_back = 0;
            if (d0 > eps) {
                if (d1 < eps) split = 1;
                else go_back = 1;
            } else if (d1 > eps) {
                if (d0 < eps) split = 1;
                else go_back = 1;
            }

            if (!split) {
                if (go_back) {
                    int16_t bi = (int16_t)pnh_ld16(vmb, node_ea + 4u);
                    cur.node = pnh_bsp_node_ea_base(nodes_base, max_node_ea, bi);
                    cur.flag = 0u;
                } else {
                    int16_t fi = (int16_t)pnh_ld16(vmb, node_ea + 2u);
                    cur.node = pnh_bsp_node_ea_base(nodes_base, max_node_ea, fi);
                    cur.flag = 1u;
                }
            } else {
                const float diff = pnh_fsub_f32(d0, d1);
                const float t = pnh_fdiv_f32(d0, diff);
                const uint8_t r0_flag = (fabsf(d0) > fabsf(d1))
                    ? ((d0 > eps) ? 0u : 1u)
                    : ((d1 > eps) ? 1u : 0u);

                if (cur.t_val < t) {
                    if (stack[sp].t_val > t) {
                        if (PNH_UNLIKELY(sp + 1u >= 64u)) return 0;
                        sp++;
                        stack[sp].plane_raw = plane_raw;
                        stack[sp].plane_ea = plane_ea;
                        stack[sp].t_val = t;
                        if (r0_flag == 0u) {
                            stack[sp].flag = 1u;
                            stack[sp].node = pnh_bsp_node_ea_base(nodes_base, max_node_ea, (int16_t)pnh_ld16(vmb, node_ea + 2u));
                            cur.node = pnh_bsp_node_ea_base(nodes_base, max_node_ea, (int16_t)pnh_ld16(vmb, node_ea + 4u));
                            cur.flag = 0u;
                        } else {
                            stack[sp].flag = 0u;
                            stack[sp].node = pnh_bsp_node_ea_base(nodes_base, max_node_ea, (int16_t)pnh_ld16(vmb, node_ea + 4u));
                            cur.node = pnh_bsp_node_ea_base(nodes_base, max_node_ea, (int16_t)pnh_ld16(vmb, node_ea + 2u));
                            cur.flag = 1u;
                        }
                    } else if (r0_flag != 0u) {
                        cur.node = pnh_bsp_node_ea_base(nodes_base, max_node_ea, (int16_t)pnh_ld16(vmb, node_ea + 2u));
                        cur.flag = 1u;
                    } else {
                        cur.node = pnh_bsp_node_ea_base(nodes_base, max_node_ea, (int16_t)pnh_ld16(vmb, node_ea + 4u));
                        cur.flag = 0u;
                    }
                } else if (r0_flag != 0u) {
                    cur.node = pnh_bsp_node_ea_base(nodes_base, max_node_ea, (int16_t)pnh_ld16(vmb, node_ea + 4u));
                    cur.flag = 0u;
                } else {
                    cur.node = pnh_bsp_node_ea_base(nodes_base, max_node_ea, (int16_t)pnh_ld16(vmb, node_ea + 2u));
                    cur.flag = 1u;
                }
            }
        } else {
            /* Leaf reached (cur.node == 0). */
            if (cur.flag != 0u) {
                if (last_out != 0u && cur.t_val == pnh_ldf32(vmb, last_out + 0x44u)) {
                    /* Merge adjacent co-boundary interval into last_out. */
                    const float t_end = stack[sp].t_val;
                    const float omt = pnh_fsub_f32(1.0f, t_end);
                    const pnh_f4 p_end = pnh_madd_f4(
                        p0_raw, pnh_splat_f4(omt),
                        pnh_madd_f4(p1_raw, pnh_splat_f4(t_end), zero));
                    if (pnh_st_range_ok(last_out + 0x10u, last_out + 0x53u)) {
                        pnh_st_f4_raw(vmb, last_out + 0x10u, p_end);
#if PNH_USE_SSE41
                        pnh_st_i_raw(vmb, last_out + 0x30u, stack[sp].plane_raw);
#else
                        pnh_st_u_raw(vmb, last_out + 0x30u, stack[sp].plane_raw);
#endif
                        pnh_stf32_raw(vmb, last_out + 0x44u, t_end);
                        pnh_st32_raw (vmb, last_out + 0x50u, stack[sp].plane_ea);
                        if (PNH_UNLIKELY(!(last_out + 0x53u < tree_ea || last_out + 0x10u > tree_ea + 11u))) {
                            planes_base = pnh_ld32(vmb, tree_ea);
                            nodes_base  = pnh_ld32(vmb, tree_ea + 8u);
                        }
                    } else {
#if PNH_USE_SSE41
                        __m128i pe_i = pnh_f4_to_i(p_end);
                        pnh_stvx16(vmb, last_out + 0x10u, &pe_i);
                        pnh_stvx16(vmb, last_out + 0x30u, &stack[sp].plane_raw);
#else
                        pnh_u128 pe_u = pnh_f4_to_u128(p_end);
                        pnh_stvx16(vmb, last_out + 0x10u, pe_u.b);
                        pnh_stvx16(vmb, last_out + 0x30u, stack[sp].plane_raw.b);
#endif
                        pnh_stf32(vmb, last_out + 0x44u, t_end);
                        pnh_st32 (vmb, last_out + 0x50u, stack[sp].plane_ea);
                        planes_base = pnh_ld32(vmb, tree_ea);
                        nodes_base  = pnh_ld32(vmb, tree_ea + 8u);
                    }
                } else {
                    int32_t count;
                    if (PNH_LIKELY(cur_count <= 0x01249248)) {
                        xer &= ~(1u << 29);
                        count = cur_count;
                    } else {
                        const int32_t sh = pnh_sraw32(&xer, (int32_t)(out_ptr - out_base), 4);
                        count = (int32_t)((uint32_t)sh * inv7);
                    }
                    cr = (cr & ~0xFu) | pnh_cr_s32(count, max_out);
                    if (!(count < max_out)) {
                        ctx->gpr[3] = (uint64_t)(int64_t)max_out;
                        ctx->xer = xer;
                        ctx->cr = cr;
                        ctx->fpr[8] = eps_d;
                        ctx->fpr[9] = 1.0;
                        return 1;
                    }
                    const float t0 = cur.t_val;
                    const float omt0 = pnh_fsub_f32(1.0f, t0);
                    const float t1 = stack[sp].t_val;
                    const float omt1 = pnh_fsub_f32(1.0f, t1);
                    const pnh_f4 p_start = pnh_madd_f4(
                        p0_raw, pnh_splat_f4(omt0),
                        pnh_madd_f4(p1_raw, pnh_splat_f4(t0), zero));
                    const pnh_f4 p_end = pnh_madd_f4(
                        p0_raw, pnh_splat_f4(omt1),
                        pnh_madd_f4(p1_raw, pnh_splat_f4(t1), zero));

                    if (pnh_st_range_ok(out_ptr, out_ptr + 0x6Fu)) {
                        uint32_t t0_bits, t1_bits;
                        memcpy(&t0_bits, &t0, 4);
                        memcpy(&t1_bits, &t1, 4);
                        const uint32_t be_t0 = PNH_BSWAP32(t0_bits);
                        const uint32_t be_t1 = PNH_BSWAP32(t1_bits);
                        const uint32_t be_p0 = PNH_BSWAP32(cur.plane_ea);
                        const uint32_t be_p1 = PNH_BSWAP32(stack[sp].plane_ea);
                        pnh_st_f4_raw(vmb, out_ptr + 0x00u, p_start);
                        pnh_st_f4_raw(vmb, out_ptr + 0x10u, p_end);
#if PNH_USE_SSE41
                        pnh_st_i_raw(vmb, out_ptr + 0x20u, cur.plane_raw);
                        pnh_st_i_raw(vmb, out_ptr + 0x30u, stack[sp].plane_raw);
                        pnh_st_i_raw(vmb, out_ptr + 0x40u, _mm_setr_epi32((int)be_t0, (int)be_t1, 0, (int)be_p0));
                        pnh_st_i_raw(vmb, out_ptr + 0x50u, _mm_setr_epi32((int)be_p1, 0, 0, 0));
                        pnh_st_i_raw(vmb, out_ptr + 0x60u, zero_i);
#else
                        const uint32_t w40[4] = { be_t0, be_t1, 0u, be_p0 };
                        const uint32_t w50[4] = { be_p1, 0u, 0u, 0u };
                        pnh_st_u_raw(vmb, out_ptr + 0x20u, cur.plane_raw);
                        pnh_st_u_raw(vmb, out_ptr + 0x30u, stack[sp].plane_raw);
                        memcpy(vmb + out_ptr + 0x40u, w40, 16);
                        memcpy(vmb + out_ptr + 0x50u, w50, 16);
                        pnh_st_u_raw(vmb, out_ptr + 0x60u, zero_u);
#endif
                        if (PNH_UNLIKELY(!(out_ptr + 0x6Fu < tree_ea || out_ptr > tree_ea + 11u))) {
                            planes_base = pnh_ld32(vmb, tree_ea);
                            nodes_base  = pnh_ld32(vmb, tree_ea + 8u);
                        }
                    } else {
#if PNH_USE_SSE41
                        __m128i ps_i = pnh_f4_to_i(p_start);
                        __m128i pe_i = pnh_f4_to_i(p_end);
                        pnh_stvx16(vmb, out_ptr + 0x00u, &ps_i);
                        pnh_stvx16(vmb, out_ptr + 0x10u, &pe_i);
                        pnh_stvx16(vmb, out_ptr + 0x20u, &cur.plane_raw);
                        pnh_stvx16(vmb, out_ptr + 0x30u, &stack[sp].plane_raw);
                        pnh_stvx16(vmb, out_ptr + 0x40u, &zero_i);
                        pnh_stvx16(vmb, out_ptr + 0x50u, &zero_i);
                        pnh_stvx16(vmb, out_ptr + 0x60u, &zero_i);
#else
                        pnh_u128 ps_u = pnh_f4_to_u128(p_start);
                        pnh_u128 pe_u = pnh_f4_to_u128(p_end);
                        pnh_stvx16(vmb, out_ptr + 0x00u, ps_u.b);
                        pnh_stvx16(vmb, out_ptr + 0x10u, pe_u.b);
                        pnh_stvx16(vmb, out_ptr + 0x20u, cur.plane_raw.b);
                        pnh_stvx16(vmb, out_ptr + 0x30u, stack[sp].plane_raw.b);
                        pnh_stvx16(vmb, out_ptr + 0x40u, zero_u.b);
                        pnh_stvx16(vmb, out_ptr + 0x50u, zero_u.b);
                        pnh_stvx16(vmb, out_ptr + 0x60u, zero_u.b);
#endif
                        pnh_stf32(vmb, out_ptr + 0x40u, t0);
                        pnh_stf32(vmb, out_ptr + 0x44u, t1);
                        pnh_st32 (vmb, out_ptr + 0x4Cu, cur.plane_ea);
                        pnh_st32 (vmb, out_ptr + 0x50u, stack[sp].plane_ea);
                        planes_base = pnh_ld32(vmb, tree_ea);
                        nodes_base  = pnh_ld32(vmb, tree_ea + 8u);
                    }
                    last_out = out_ptr;
                    out_ptr += 0x70u;
                    cur_count++;
                }
            }

            if (sp == 0u) break;
            cur = stack[sp];
            sp--;
        }
    }

    int32_t final_count;
    if (PNH_LIKELY(cur_count <= 0x01249248)) {
        xer &= ~(1u << 29);
        final_count = cur_count;
    } else {
        const int32_t final_sh = pnh_sraw32(&xer, (int32_t)(out_ptr - out_base), 4);
        final_count = (int32_t)((uint32_t)final_sh * inv7);
    }
    ctx->gpr[3] = (uint64_t)(int64_t)final_count;
    ctx->xer = xer;
    ctx->cr = (cr & ~0xFu) | 2u;
    ctx->fpr[8] = eps_d;
    ctx->fpr[9] = 1.0;
    return 1;
}

/* ===========================================================================
 * 2. func_00337030 -- BVH/KD-tree AABB-vs-plane overlap query (pure leaf)
 *    (Sole lifted call is func_004CC430, which is `return;`.)
 *    Inputs:  r3 = tree_ptr, r4 = aabb_ptr (min@+0x00, max@+0x10), r2 = TOC
 *    Returns: r3 = 0 or 1, CR0 = EQ (2)
 *    Zero guest memory writes.
 * =========================================================================*/
static inline int ppu_native_00337030(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint32_t tree_ea = (uint32_t)ctx->gpr[3];
    const uint32_t aabb_ea = (uint32_t)ctx->gpr[4];
    uint32_t node_ea = pnh_ld32(vmb, tree_ea + 4u);
    if (PNH_UNLIKELY(node_ea == 0u)) return 0;
    if (PNH_UNLIKELY(!pnh_ld_vx_ok(aabb_ea) || !pnh_ld_vx_ok(aabb_ea + 0x10u))) return 0;

    const uint32_t toc_ptr = pnh_ld32(vmb, (uint32_t)ctx->gpr[2] - 0x7B24u);
    const float eps = pnh_ldf32(vmb, toc_ptr - 0x7FE8u);

    /* Lane 3 (w) of p_lo/p_hi is never used by hsum3, so w_const_ea and set_w are eliminated. */
#if PNH_USE_AVX2
    __m128 p_lo, p_hi;
    __m256 aabb2;
    const int have_aabb2 = PNH_LIKELY((aabb_ea & ~0xFu) <= 0xFFFFFFDFu);
    if (have_aabb2) {
        aabb2 = pnh_ld_f4_pair(vmb, aabb_ea & ~0xFu);
        p_lo = _mm256_castps256_ps128(aabb2);
        p_hi = _mm256_extractf128_ps(aabb2, 1);
    } else {
        p_lo = pnh_ld_f4(vmb, aabb_ea);
        p_hi = pnh_ld_f4(vmb, aabb_ea + 0x10u);
        aabb2 = pnh_pair128(p_lo, p_hi);
    }
#else
    const pnh_f4 p_lo = pnh_ld_f4(vmb, aabb_ea);
    const pnh_f4 p_hi = pnh_ld_f4(vmb, aabb_ea + 0x10u);
#endif

    uint32_t stack[64];
    uint32_t sp = 0u;
    int32_t result;

#if PNH_USE_SSE41
    /* Check -Inf < p_lo.xyz <= p_hi.xyz < +Inf once outside the loop (also rejects any NaN).
     * For finite ordered AABBs, sign-selecting p/n-vertex with blendv skips vmin/vmax,
     * cmpunord, movemask, and both unord branches with bit-exact comparison outcomes. */
    const __m128 neg_inf = _mm_set1_ps(-INFINITY);
    const __m128 pos_inf = _mm_set1_ps(+INFINITY);
    const __m128 ok_v = _mm_and_ps(
        _mm_cmple_ps(p_lo, p_hi),
        _mm_and_ps(_mm_cmplt_ps(neg_inf, p_lo), _mm_cmplt_ps(p_hi, pos_inf)));
    if (PNH_LIKELY((_mm_movemask_ps(ok_v) & 7) == 7)) {
#if PNH_USE_AVX2
        const __m256 p_lh = aabb2;
        const __m256 p_hl = pnh_pair128(p_hi, p_lo);
#endif
        for (;;) {
            if (PNH_UNLIKELY(!pnh_ld_vx_ok(node_ea))) return 0;
            const pnh_f4 plane = pnh_ld_f4(vmb, node_ea);
#if PNH_HAS_V243A
            uint32_t left = 0u, right = 0u;
            const int have_lr = PNH_LIKELY(node_ea <= 0xDFFFFFE0u);
            if (have_lr) {
                const uint64_t lr = pnh_ld64(vmb, node_ea + 0x10u);
                left  = (uint32_t)(lr >> 32);
                right = (uint32_t)lr;
                /* Issue both child node line prefetches before the plane math
                 * so either traversal branch has its next node in flight. */
                if (right != 0u && right < 0xE0000000u) pnh_prefetch_t0(vmb + right);
                if (left  != 0u && left  < 0xE0000000u) pnh_prefetch_t0(vmb + left);
            }
#endif
#if PNH_USE_AVX2
            const __m256 pl2    = pnh_bcast128(plane);
            const __m256 v_sel  = _mm256_blendv_ps(p_lh, p_hl, pl2);
            const __m256 v_prod = _mm256_mul_ps(pl2, v_sel);
            const __m256 d_mm   = _mm256_sub_ps(pnh_hsum3_256(v_prod), _mm256_permute_ps(pl2, 0xFF));
            const float  d_min  = _mm_cvtss_f32(_mm256_castps256_ps128(d_mm));
            const float  d_max  = _mm_cvtss_f32(_mm256_extractf128_ps(d_mm, 1));
#else
            const float  pw     = pnh_lane0(pnh_splat_lane3(plane));
            const pnh_f4 v_lo   = _mm_mul_ps(plane, _mm_blendv_ps(p_lo, p_hi, plane));
            const pnh_f4 v_hi   = _mm_mul_ps(plane, _mm_blendv_ps(p_hi, p_lo, plane));
            const float  d_min  = pnh_hsum3(v_lo) - pw;
            const float  d_max  = pnh_hsum3(v_hi) - pw;
#endif
            if (d_min > eps) {
#if PNH_HAS_V243A
                node_ea = have_lr ? right : pnh_ld32(vmb, node_ea + 0x14u);
#else
                node_ea = pnh_ld32(vmb, node_ea + 0x14u);
#endif
                if (node_ea == 0u) { result = 1; break; }
            } else if (d_max < eps) {
#if PNH_HAS_V243A
                node_ea = have_lr ? left : pnh_ld32(vmb, node_ea + 0x10u);
#else
                node_ea = pnh_ld32(vmb, node_ea + 0x10u);
#endif
                if (node_ea == 0u) {
                    if (sp == 0u) { result = 0; break; }
                    sp--;
                    node_ea = stack[sp];
                }
            } else {
#if !PNH_HAS_V243A
                uint32_t left, right;
                if (PNH_LIKELY(node_ea <= 0xDFFFFFE0u)) {
                    const uint64_t lr = pnh_ld64(vmb, node_ea + 0x10u);
                    left  = (uint32_t)(lr >> 32);
                    right = (uint32_t)lr;
                } else {
                    left  = pnh_ld32(vmb, node_ea + 0x10u);
                    right = pnh_ld32(vmb, node_ea + 0x14u);
                }
#else
                if (PNH_UNLIKELY(!have_lr)) {
                    left  = pnh_ld32(vmb, node_ea + 0x10u);
                    right = pnh_ld32(vmb, node_ea + 0x14u);
                }
#endif
                if (right == 0u) { result = 1; break; }
                if (left != 0u) {
                    if (PNH_UNLIKELY(sp >= 64u)) return 0;
                    stack[sp++] = left;
                }
                node_ea = right;
            }
        }
        ctx->gpr[3] = (uint64_t)(int64_t)result;
        ctx->cr = (ctx->cr & ~0xFu) | 2u;
        return 1;
    }
#endif

    /* General fallback (degenerate/inverted/Inf/NaN AABB or scalar build). */
    for (;;) {
        if (PNH_UNLIKELY(!pnh_ld_vx_ok(node_ea))) return 0;
        const pnh_f4 plane = pnh_ld_f4(vmb, node_ea);
        const float  pw = pnh_lane0(pnh_splat_lane3(plane));
        const pnh_f4 m_lo = pnh_mul_f4(plane, p_lo);
        const pnh_f4 m_hi = pnh_mul_f4(plane, p_hi);
#if PNH_USE_SSE41
        const int unord = _mm_movemask_ps(_mm_cmpunord_ps(m_lo, m_hi)) & 7;
        const pnh_f4 v_hi = _mm_max_ps(m_lo, m_hi);
        const pnh_f4 v_lo = _mm_min_ps(m_lo, m_hi);
        const float  d_min = pnh_hsum3(v_lo) - pw;
        const float  d_max = pnh_hsum3(v_hi) - pw;
        if (PNH_LIKELY(unord == 0) && d_min > eps) {
#else
        const pnh_f4 v_hi = pnh_vmax_f4(m_lo, m_hi);
        const pnh_f4 v_lo = pnh_vmin_f4(m_lo, m_hi);
        const float  d_min = pnh_hsum3(v_lo) - pw;
        const float  d_max = pnh_hsum3(v_hi) - pw;
        if (d_min > eps) {
#endif
            node_ea = pnh_ld32(vmb, node_ea + 0x14u);
            if (node_ea == 0u) { result = 1; break; }
#if PNH_USE_SSE41
        } else if (PNH_LIKELY(unord == 0) && d_max < eps) {
#else
        } else if (d_max < eps) {
#endif
            node_ea = pnh_ld32(vmb, node_ea + 0x10u);
            if (node_ea == 0u) {
                if (sp == 0u) { result = 0; break; }
                sp--;
                node_ea = stack[sp];
            }
        } else {
            uint32_t left, right;
            if (PNH_LIKELY(node_ea <= 0xDFFFFFE0u)) {
                const uint64_t lr = pnh_ld64(vmb, node_ea + 0x10u);
                left  = (uint32_t)(lr >> 32);
                right = (uint32_t)lr;
            } else {
                left  = pnh_ld32(vmb, node_ea + 0x10u);
                right = pnh_ld32(vmb, node_ea + 0x14u);
            }
            if (right == 0u) { result = 1; break; }
            if (left != 0u) {
                if (PNH_UNLIKELY(sp >= 64u)) return 0;
                stack[sp++] = left;
            }
            node_ea = right;
        }
    }

    ctx->gpr[3] = (uint64_t)(int64_t)result;
    ctx->cr = (ctx->cr & ~0xFu) | 2u;
    return 1;
}

/* ===========================================================================
 * 3. func_00385700 -- OBB/AABB 4x4 matrix transform (pure leaf, 0 calls)
 *    Inputs:  r3 = out_ptr (min@+0x00, max@+0x10), r4 = aabb_ptr,
 *             r5 = mat_ptr (4 rows @ +0x00..+0x30), r2 = TOC
 *    Returns: r3 zero-extended to 32 bits; preserves CR/XER/FPR/callee-saved.
 * =========================================================================*/
static inline int ppu_native_00385700(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint32_t out_ea  = (uint32_t)ctx->gpr[3];
    const uint32_t aabb_ea = (uint32_t)ctx->gpr[4];
    const uint32_t mat_ea  = (uint32_t)ctx->gpr[5];

    /* Lane 3 (w) of center and extent is never read, so one_ea and set_w are eliminated. */
    const uint32_t toc_ptr = pnh_ld32(vmb, (uint32_t)ctx->gpr[2] - 0x7A00u);
    const uint32_t half_ea = pnh_ld32(vmb, toc_ptr - 0x7DBCu);
    if (PNH_UNLIKELY(!pnh_ld_vx_ok(aabb_ea) || !pnh_ld_vx_ok(aabb_ea + 0x10u) ||
                     !pnh_ld_vx_ok(mat_ea)  || !pnh_ld_vx_ok(mat_ea + 0x10u)  ||
                     !pnh_ld_vx_ok(mat_ea + 0x20u) || !pnh_ld_vx_ok(mat_ea + 0x30u) ||
                     !pnh_ld_vx_ok(half_ea))) return 0;

    const pnh_f4 zero   = pnh_zero_f4();
    const pnh_f4 half_s = pnh_splat_lane0(pnh_ld_f4(vmb, half_ea));

    /* Native 128-bit SIMD (VEX-encoded under -mavx2) avoids YMM cross-lane
     * extract/insert + vzeroupper overhead on a 10-instruction leaf kernel. */
    const pnh_f4 a_min  = pnh_ld_f4(vmb, aabb_ea);
    const pnh_f4 a_max  = pnh_ld_f4(vmb, aabb_ea + 0x10u);
    const pnh_f4 m0     = pnh_ld_f4(vmb, mat_ea);
    const pnh_f4 m1     = pnh_ld_f4(vmb, mat_ea + 0x10u);
    const pnh_f4 m2     = pnh_ld_f4(vmb, mat_ea + 0x20u);
    const pnh_f4 m3     = pnh_ld_f4(vmb, mat_ea + 0x30u);

    const pnh_f4 m0_abs = pnh_abs_f4(m0);
    const pnh_f4 m1_abs = pnh_abs_f4(m1);
    const pnh_f4 m2_abs = pnh_abs_f4(m2);

    const pnh_f4 center = pnh_madd_f4(pnh_add_f4(a_min, a_max), half_s, zero);
    const pnh_f4 extent = pnh_sub_f4(a_max, center);

    pnh_f4 c_out = pnh_madd_f4(m0, pnh_splat_lane0(center), zero);
    c_out = pnh_madd_f4(m1, pnh_splat_lane1(center), c_out);
    c_out = pnh_madd_f4(m2, pnh_splat_lane2(center), c_out);
    c_out = pnh_add_f4(c_out, m3);

    /* e0 is never -0.0f/SNaN after +0.0f, so omitting +0.0f on e1/e2 is bit-exact. */
    const pnh_f4 e0 = pnh_madd_f4(pnh_splat_lane0(extent), m0_abs, zero);
    const pnh_f4 e1 = pnh_mul_f4(pnh_splat_lane1(extent), m1_abs);
    const pnh_f4 e2 = pnh_mul_f4(pnh_splat_lane2(extent), m2_abs);
    const pnh_f4 e_out = pnh_add_f4(pnh_add_f4(e0, e1), e2);

    const pnh_f4 out_max = pnh_add_f4(c_out, e_out);
    const pnh_f4 out_min = pnh_sub_f4(c_out, e_out);

    const uint32_t out_lo = out_ea & ~0xFu;
    const uint32_t out_hi = (out_ea + 0x10u) & ~0xFu;
    if (pnh_st_range_ok(out_lo, out_hi + 0xFu)) {
        pnh_st_f4_raw(vmb, out_hi, out_max);
        pnh_st_f4_raw(vmb, out_lo, out_min);
    } else {
#if PNH_USE_SSE41
        __m128i hi_i = pnh_f4_to_i(out_max);
        __m128i lo_i = pnh_f4_to_i(out_min);
        pnh_stvx16(vmb, out_hi, &hi_i);
        pnh_stvx16(vmb, out_lo, &lo_i);
#else
        pnh_u128 hi_u = pnh_f4_to_u128(out_max);
        pnh_u128 lo_u = pnh_f4_to_u128(out_min);
        pnh_stvx16(vmb, out_hi, hi_u.b);
        pnh_stvx16(vmb, out_lo, lo_u.b);
#endif
    }

    ctx->gpr[3] = (uint64_t)out_ea;
    return 1;
}

/* ===========================================================================
 * 4. func_002AF2F8 -- Sphere-overlap linked-list scanner (near-leaf)
 *    Inlines func_002AF1F0, performs the tight sphere-overlap + flag culling
 *    loop in native SIMD with zero guest stack traffic and zero callee-saved
 *    XMM spills on the 0-hit fast path, and enters a cold noinline hit loop
 *    that builds the exact -0x100 PPC stack frame before invoking
 *    func_0011F230(ctx) on surviving hits.
 *    (Define PNH_NO_CALLBACKS to omit when testing pure leaves standalone.)
 * =========================================================================*/
#if !defined(PNH_NO_CALLBACKS)
static PNH_NOINLINE PNH_UNUSED int pnh_002AF2F8_hit_loop(
    ppu_context* ctx, uint8_t* const vmb,
    uint32_t cur, uint32_t obj_ea, uint32_t next_ea,
    pnh_f4 q_sph, pnh_bsp_raw16 qs_raw,
    uint32_t cr, uint32_t orig_r3, uint32_t orig_r2, uint64_t orig_r1,
    uint32_t vr28_ea)
{
    const uint64_t orig_lr = ctx->lr;
    const uint64_t sav_r26 = ctx->gpr[26];
    const uint64_t sav_r27 = ctx->gpr[27];
    const uint64_t sav_r28 = ctx->gpr[28];
    const uint64_t sav_r29 = ctx->gpr[29];
    const uint64_t sav_r30 = ctx->gpr[30];
    const uint64_t sav_r31 = ctx->gpr[31];
    const uint32_t r30_toc = pnh_ld32(vmb, orig_r2 - 0x7BC4u);
    uint32_t r27_const     = pnh_ld32(vmb, r30_toc - 0x7FCCu);
    uint32_t r28_base      = orig_r3 + 0x360u;
    pnh_f4   q_rad         = pnh_splat_lane3(q_sph);
    float    q_rad_s       = pnh_lane0(q_rad);
    pnh_f4   q_sph_negw    = pnh_neg_w_f4(q_sph);

#if PNH_USE_SSE41
    const __m128i zero_i = _mm_setzero_si128();
    __m128i sav_v28 = _mm_loadu_si128((const __m128i*)ctx->vr[28].b);
    __m128i sav_v29 = _mm_loadu_si128((const __m128i*)ctx->vr[29].b);
    __m128i sav_v30 = _mm_loadu_si128((const __m128i*)ctx->vr[30].b);
    __m128i sav_v31 = _mm_loadu_si128((const __m128i*)ctx->vr[31].b);
    __m128i vr28_i  = pnh_ldvx_raw_i(vmb, vr28_ea);
#else
    pnh_u128 sav_v28, sav_v29, sav_v30, sav_v31;
    memcpy(sav_v28.b, ctx->vr[28].b, 16);
    memcpy(sav_v29.b, ctx->vr[29].b, 16);
    memcpy(sav_v30.b, ctx->vr[30].b, 16);
    memcpy(sav_v31.b, ctx->vr[31].b, 16);
    pnh_u128 vr28_u = pnh_ldvx_raw_u(vmb, vr28_ea);
#endif

    const uint64_t fr1 = orig_r1 - 0x100ULL;
    const uint32_t f32 = (uint32_t)fr1;
    pnh_st64(vmb, f32, orig_r1);
    if (PNH_LIKELY((f32 & 0xFu) == 0u) && pnh_st_range_ok(f32 + 0x80u, f32 + 0xFFu)) {
#if PNH_USE_SSE41
        pnh_st_i_raw(vmb, f32 + 0x80u, sav_v28);
        pnh_st_i_raw(vmb, f32 + 0x90u, sav_v29);
        pnh_st_i_raw(vmb, f32 + 0xA0u, sav_v30);
        pnh_st_i_raw(vmb, f32 + 0xB0u, sav_v31);
#else
        pnh_st_u_raw(vmb, f32 + 0x80u, sav_v28);
        pnh_st_u_raw(vmb, f32 + 0x90u, sav_v29);
        pnh_st_u_raw(vmb, f32 + 0xA0u, sav_v30);
        pnh_st_u_raw(vmb, f32 + 0xB0u, sav_v31);
#endif
        pnh_st64_raw(vmb, f32 + 0xD0u, sav_r26);
        pnh_st64_raw(vmb, f32 + 0xD8u, sav_r27);
        pnh_st64_raw(vmb, f32 + 0xE0u, sav_r28);
        pnh_st64_raw(vmb, f32 + 0xE8u, sav_r29);
        pnh_st64_raw(vmb, f32 + 0xF0u, sav_r30);
        pnh_st64_raw(vmb, f32 + 0xF8u, sav_r31);
    } else {
#if PNH_USE_SSE41
        pnh_stvx16(vmb, f32 + 0x80u, &sav_v28);
        pnh_stvx16(vmb, f32 + 0x90u, &sav_v29);
        pnh_stvx16(vmb, f32 + 0xA0u, &sav_v30);
        pnh_stvx16(vmb, f32 + 0xB0u, &sav_v31);
#else
        pnh_stvx16(vmb, f32 + 0x80u, sav_v28.b);
        pnh_stvx16(vmb, f32 + 0x90u, sav_v29.b);
        pnh_stvx16(vmb, f32 + 0xA0u, sav_v30.b);
        pnh_stvx16(vmb, f32 + 0xB0u, sav_v31.b);
#endif
        pnh_st64(vmb, f32 + 0xD0u, sav_r26);
        pnh_st64(vmb, f32 + 0xD8u, sav_r27);
        pnh_st64(vmb, f32 + 0xE0u, sav_r28);
        pnh_st64(vmb, f32 + 0xE8u, sav_r29);
        pnh_st64(vmb, f32 + 0xF0u, sav_r30);
        pnh_st64(vmb, f32 + 0xF8u, sav_r31);
    }
    ctx->gpr[1] = fr1;

    int first_hit = 1;
    pnh_f4 cand = pnh_ld_f4(vmb, cur + 0x80u);
    pnh_f4 sq   = pnh_mul_f4(pnh_sub_f4(q_sph_negw, cand), pnh_sub_f4(q_sph_negw, cand));
    float dist_sq = pnh_hsum3(sq);

    for (;;) {
        if (!first_hit) {
            if (cur == 0u) break;
            (void)pnh_ld_vx_ok(cur + 0x80u);
            next_ea = pnh_ld32(vmb, cur + 0x94u);
            if (PNH_LIKELY(next_ea != 0u && next_ea < 0xE0000000u))
                pnh_prefetch_t0(vmb + next_ea + 0x80u);
            cand = pnh_ld_f4(vmb, cur + 0x80u);
            const pnh_f4 diff = pnh_sub_f4(q_sph_negw, cand);
            sq = pnh_mul_f4(diff, diff);
            const float r_sum_sq = pnh_lane0(pnh_splat_lane3(sq));
            dist_sq = pnh_hsum3(sq);
            if (!(r_sum_sq > dist_sq)) {
                cr = (cr & ~0xF0u) | (2u << 4);
                cur = next_ea;
                continue;
            }
            obj_ea = pnh_ld32(vmb, cur + 0xA0u);
            if ((pnh_ld32(vmb, obj_ea + 0x60u) & 1u) == 0u) {
                cr = (cr & ~0xFFu) | (8u << 4) | 2u;
                cur = next_ea;
                continue;
            }
        }
        first_hit = 0;

        /* Exact d2v uses (q_sph - cand)^2 so lane 3 holds (q_rad - c_rad)^2 for vr[12]/vr[13]. */
        const pnh_f4 diff_hit = pnh_sub_f4(q_sph, cand);
        const pnh_f4 d2v      = pnh_mul_f4(diff_hit, diff_hit);

        uint32_t u13, u0;
        if (PNH_LIKELY(r27_const <= 0xDFFFFFE0u)) {
            const uint64_t f13_f0 = pnh_ld64(vmb, r27_const + 0x8u);
            u13 = (uint32_t)(f13_f0 >> 32);
            u0  = (uint32_t)f13_f0;
        } else {
            u13 = pnh_ld32(vmb, r27_const + 0x8u);
            u0  = pnh_ld32(vmb, r27_const + 0xCu);
        }
        float f13, f0;
        memcpy(&f13, &u13, 4);
        memcpy(&f0, &u0, 4);
        const uint32_t be13 = PNH_BSWAP32(u13);
        const uint32_t be0  = PNH_BSWAP32(u0);
#if PNH_USE_SSE41
        const __m128i vr3_i = _mm_setr_epi32((int)be13, (int)be0, (int)be0, (int)be0);
        _mm_storeu_si128((__m128i*)ctx->vr[3].b, vr3_i);
        if (PNH_LIKELY((f32 & 0xFu) == 0u) && pnh_st_range_ok(f32 + 0x70u, f32 + 0x7Fu)) {
            pnh_st_i_raw(vmb, f32 + 0x70u, vr3_i);
        } else {
            pnh_st32(vmb, f32 + 0x70u, u13);
            pnh_st32(vmb, f32 + 0x74u, u0);
            pnh_st32(vmb, f32 + 0x78u, u0);
            pnh_st32(vmb, f32 + 0x7Cu, u0);
            if (PNH_UNLIKELY((f32 & 0xFu) != 0u))
                memcpy(ctx->vr[3].b, vmb + ((f32 + 0x70u) & ~0xFu), 16);
        }
#else
        const uint32_t vr3_w[4] = { be13, be0, be0, be0 };
        memcpy(ctx->vr[3].b, vr3_w, 16);
        if (PNH_LIKELY((f32 & 0xFu) == 0u) && pnh_st_range_ok(f32 + 0x70u, f32 + 0x7Fu)) {
            memcpy(vmb + f32 + 0x70u, vr3_w, 16);
        } else {
            pnh_st32(vmb, f32 + 0x70u, u13);
            pnh_st32(vmb, f32 + 0x74u, u0);
            pnh_st32(vmb, f32 + 0x78u, u0);
            pnh_st32(vmb, f32 + 0x7Cu, u0);
            if (PNH_UNLIKELY((f32 & 0xFu) != 0u))
                memcpy(ctx->vr[3].b, vmb + ((f32 + 0x70u) & ~0xFu), 16);
        }
#endif

        /* Exact register state expected by func_0011F230 at 0x002AF40C. */
        ctx->gpr[0]  = 1u;
        ctx->gpr[3]  = (uint64_t)r28_base;
        ctx->gpr[9]  = (uint64_t)cur;
        ctx->gpr[10] = (uint64_t)(uint32_t)(obj_ea + 0x3Cu);
        ctx->gpr[11] = (uint64_t)obj_ea;
        ctx->gpr[26] = 0x70ULL;
        ctx->gpr[27] = (uint64_t)r27_const;
        ctx->gpr[28] = (uint64_t)r28_base;
        ctx->gpr[29] = 0x80ULL;
        ctx->gpr[30] = (uint64_t)r30_toc;
        ctx->gpr[31] = (uint64_t)(uint32_t)(cur + 0x94u);
        ctx->fpr[0]  = (double)f0;
        ctx->fpr[13] = (double)f13;
        cr = (cr & ~0xFFu) | (8u << 4) | 4u;
        ctx->cr = cr;
#if PNH_USE_SSE41
        const __m128i v0_i = pnh_f4_to_i(pnh_splat_f4(dist_sq));
        const __m128i v1_i = _mm_set1_epi32(-1);
        const __m128i d2_i = pnh_f4_to_i(d2v);
        _mm_storeu_si128((__m128i*)ctx->vr[0].b, v0_i);
        _mm_storeu_si128((__m128i*)ctx->vr[1].b, v1_i);
        _mm_storeu_si128((__m128i*)ctx->vr[2].b, vr28_i);
        _mm_storeu_si128((__m128i*)ctx->vr[12].b, _mm_alignr_epi8(d2_i, d2_i, 8));
        _mm_storeu_si128((__m128i*)ctx->vr[13].b, _mm_alignr_epi8(d2_i, d2_i, 4));
        _mm_storeu_si128((__m128i*)ctx->vr[28].b, vr28_i);
        _mm_storeu_si128((__m128i*)ctx->vr[29].b, zero_i);
        _mm_storeu_si128((__m128i*)ctx->vr[30].b, pnh_f4_to_i(q_rad));
        _mm_storeu_si128((__m128i*)ctx->vr[31].b, qs_raw);
#else
        const pnh_u128 v0_u = pnh_f4_to_u128(pnh_splat_f4(dist_sq));
        const pnh_u128 d2_u = pnh_f4_to_u128(d2v);
        const pnh_u128 qr_u = pnh_f4_to_u128(q_rad);
        const uint8_t ff16[16] = {0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF};
        const uint8_t z16[16]  = {0};
        memcpy(ctx->vr[0].b, v0_u.b, 16);
        memcpy(ctx->vr[1].b, ff16, 16);
        memcpy(ctx->vr[2].b, vr28_u.b, 16);
        memcpy(ctx->vr[12].b, d2_u.b + 8, 8); memcpy(ctx->vr[12].b + 8, d2_u.b, 8);
        memcpy(ctx->vr[13].b, d2_u.b + 4, 12); memcpy(ctx->vr[13].b + 12, d2_u.b, 4);
        memcpy(ctx->vr[28].b, vr28_u.b, 16);
        memcpy(ctx->vr[29].b, z16, 16);
        memcpy(ctx->vr[30].b, qr_u.b, 16);
        memcpy(ctx->vr[31].b, qs_raw.b, 16);
#endif
        ctx->lr = 0x002AF40Cu;
        func_0011F230(ctx);

        r27_const = (uint32_t)ctx->gpr[27];
        r28_base  = (uint32_t)ctx->gpr[28];
        cr = ctx->cr;
#if PNH_USE_SSE41
        vr28_i  = _mm_loadu_si128((const __m128i*)ctx->vr[28].b);
        qs_raw  = _mm_loadu_si128((const __m128i*)ctx->vr[31].b);
        q_sph   = pnh_i_to_f4(qs_raw);
        q_rad   = pnh_i_to_f4(_mm_loadu_si128((const __m128i*)ctx->vr[30].b));
        q_rad_s = pnh_lane0(q_rad);
        q_sph_negw = pnh_set_w(q_sph, _mm_xor_ps(pnh_splat_f4(q_rad_s), _mm_set1_ps(-0.0f)));
#else
        memcpy(vr28_u.b, ctx->vr[28].b, 16);
        memcpy(qs_raw.b, ctx->vr[31].b, 16);
        q_sph = pnh_u128_to_f4(qs_raw);
        pnh_u128 qr2_u; memcpy(qr2_u.b, ctx->vr[30].b, 16);
        q_rad   = pnh_u128_to_f4(qr2_u);
        q_rad_s = pnh_lane0(q_rad);
        q_sph_negw = pnh_neg_w_f4(pnh_set_w(q_sph, pnh_splat_f4(q_rad_s)));
#endif
        /* Re-read next pointer from *(r31) in case callback mutated list. */
        cur = pnh_ld32(vmb, (uint32_t)ctx->gpr[31]);
    }

    ctx->gpr[1]  = orig_r1;
    ctx->gpr[26] = sav_r26;
    ctx->gpr[27] = sav_r27;
    ctx->gpr[28] = sav_r28;
    ctx->gpr[29] = sav_r29;
    ctx->gpr[30] = sav_r30;
    ctx->gpr[31] = sav_r31;
    ctx->lr      = orig_lr;
#if PNH_USE_SSE41
    _mm_storeu_si128((__m128i*)ctx->vr[28].b, sav_v28);
    _mm_storeu_si128((__m128i*)ctx->vr[29].b, sav_v29);
    _mm_storeu_si128((__m128i*)ctx->vr[30].b, sav_v30);
    _mm_storeu_si128((__m128i*)ctx->vr[31].b, sav_v31);
#else
    memcpy(ctx->vr[28].b, sav_v28.b, 16);
    memcpy(ctx->vr[29].b, sav_v29.b, 16);
    memcpy(ctx->vr[30].b, sav_v30.b, 16);
    memcpy(ctx->vr[31].b, sav_v31.b, 16);
#endif
    ctx->gpr[9]  = 0u;
    ctx->gpr[11] = 0u;
    ctx->cr = (cr & ~0xFu) | 2u;
    return 1;
}

static inline int ppu_native_002AF2F8(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint32_t orig_r3 = (uint32_t)ctx->gpr[3];
    const uint32_t orig_r4 = (uint32_t)ctx->gpr[4];

#if !PNH_HAS_V243A
    const uint32_t vr28_ea = pnh_ld32(vmb, orig_r3 + 0xF8u) + 0x70u;
    const uint32_t qs_ea   = pnh_ld32(vmb, orig_r3 + 0x148u) + 0x20u;
    if (PNH_UNLIKELY(!pnh_ld_vx_ok(vr28_ea) || !pnh_ld_vx_ok(qs_ea))) return 0;
#endif

    uint32_t cur = pnh_ld32(vmb, orig_r4 + 0x80u);
    uint32_t cr  = ctx->cr;

    if (PNH_LIKELY(cur != 0u)) {
        if (PNH_LIKELY(cur < 0xE0000000u))
            pnh_prefetch_t0(vmb + cur + 0x80u);
#if PNH_HAS_V243A
        const uint32_t qs_ea = pnh_ld32(vmb, orig_r3 + 0x148u) + 0x20u;
#endif
#if PNH_USE_SSE41
        const __m128i qs_raw = pnh_ldvx_raw_i(vmb, qs_ea);
        const pnh_f4  q_sph  = pnh_i_to_f4(qs_raw);
#else
        const pnh_u128 qs_raw = pnh_ldvx_raw_u(vmb, qs_ea);
        const pnh_f4   q_sph  = pnh_u128_to_f4(qs_raw);
#endif
        /* Lane 3 holds -q_rad so (-q_rad - c_rad)^2 == (q_rad + c_rad)^2 in one vsubps+vmulps. */
        const pnh_f4 q_sph_negw = pnh_neg_w_f4(q_sph);

        do {
            if (PNH_UNLIKELY(!pnh_ld_vx_ok(cur + 0x80u))) return 0;
            const uint32_t next_ea = pnh_ld32(vmb, cur + 0x94u);
            if (PNH_LIKELY(next_ea != 0u && next_ea < 0xE0000000u))
                pnh_prefetch_t0(vmb + next_ea + 0x80u);
            const pnh_f4 cand = pnh_ld_f4(vmb, cur + 0x80u);
            const pnh_f4 diff = pnh_sub_f4(q_sph_negw, cand);
            const pnh_f4 sq   = pnh_mul_f4(diff, diff);
            const float  r_sum_sq = pnh_lane0(pnh_splat_lane3(sq));
            const float  dist_sq  = pnh_hsum3(sq);

            if (r_sum_sq > dist_sq) {
                const uint32_t obj_ea = pnh_ld32(vmb, cur + 0xA0u);
                if ((pnh_ld32(vmb, obj_ea + 0x60u) & 1u) != 0u) {
#if PNH_HAS_V243A
                    const uint32_t vr28_ea = pnh_ld32(vmb, orig_r3 + 0xF8u) + 0x70u;
#endif
                    return pnh_002AF2F8_hit_loop(
                        ctx, vmb, cur, obj_ea, next_ea,
                        q_sph, qs_raw, cr,
                        orig_r3, (uint32_t)ctx->gpr[2], ctx->gpr[1], vr28_ea);
                }
                cr = (cr & ~0xFFu) | (8u << 4) | 2u;
            } else {
                cr = (cr & ~0xF0u) | (2u << 4);
            }
            cur = next_ea;
        } while (cur != 0u);
    }

    /* 0-hit fast exit: no stack frame pushed, zero callee-saved XMM saves. */
#if PNH_HAS_V243A
    const uint32_t vr28_ea = pnh_ld32(vmb, orig_r3 + 0xF8u) + 0x70u;
#endif
    ctx->gpr[3] = (uint64_t)orig_r3;
#if PNH_USE_SSE41
    _mm_storeu_si128((__m128i*)ctx->vr[2].b, pnh_ldvx_raw_i(vmb, vr28_ea));
#else
    pnh_u128 v2_u = pnh_ldvx_raw_u(vmb, vr28_ea);
    memcpy(ctx->vr[2].b, v2_u.b, 16);
#endif
    ctx->gpr[9]  = 0u;
    ctx->gpr[11] = 0u;
    ctx->cr = (cr & ~0xFu) | 2u;
    return 1;
}
#endif /* !PNH_NO_CALLBACKS */

/* ===========================================================================
 * 5. func_0047B898 -- Contiguous big-endian u32 linear table search (pure leaf)
 *    Inputs:  r3 = struct { u32 data_ptr; i32 count; }*, r4 = u32* needle_ptr
 *    Returns: r3 = sign-extended int32 matching index, or -1 if absent
 *    Uses Pure-Blood bridge when blood_hybrid_enabled(BLOOD_MOD_PPU_SPU_CPU)
 *    is active; otherwise falls back to portable AVX2/SSE4.1/scalar C search.
 * =========================================================================*/
static inline int ppu_native_0047B898(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint32_t hdr_ea = (uint32_t)ctx->gpr[3];
    const int32_t count = (int32_t)pnh_ld32(vmb, hdr_ea + 4u);
    if (PNH_UNLIKELY(count <= 0)) {
        ctx->gpr[3] = (uint64_t)(int64_t)-1;
        return 1;
    }
    const uint32_t data_ea = pnh_ld32(vmb, hdr_ea);
    const uint32_t needle  = pnh_ld32(vmb, (uint32_t)ctx->gpr[4]);
    const uint32_t n = (uint32_t)count;
    const uint64_t byte_span = (uint64_t)n * 4u;

    if (PNH_LIKELY(pnh_bulk_ld_ok(data_ea, byte_span))) {
        const uint8_t* p = vmb + data_ea;
#if defined(PS3RECOMP_BLOOD_HYBRID_H)
        if (blood_hybrid_enabled(BLOOD_MOD_PPU_SPU_CPU)) {
            int idx = -1;
            if (blood_hybrid_ppu_47B898_table_search(p, (size_t)byte_span, n, needle, &idx)) {
                ctx->gpr[3] = (uint64_t)(int64_t)idx;
                return 1;
            }
        }
#endif
        const uint32_t needle_be = PNH_BSWAP32(needle);
        uint32_t i = 0u;
#if PNH_USE_AVX2
        const __m256i vn8 = _mm256_set1_epi32((int)needle_be);
        for (; i + 16u <= n; i += 16u) {
            const __m256i v0 = _mm256_loadu_si256((const __m256i*)(const void*)(p + (size_t)i * 4u));
            const __m256i v1 = _mm256_loadu_si256((const __m256i*)(const void*)(p + (size_t)i * 4u + 32u));
            const uint32_t m0 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, vn8)));
            const uint32_t m1 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, vn8)));
            if ((m0 | m1) != 0u) {
                uint32_t hit = m0 ? (i + (uint32_t)__builtin_ctz(m0))
                                  : (i + 8u + (uint32_t)__builtin_ctz(m1));
                ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)hit;
                return 1;
            }
        }
#endif
#if PNH_USE_SSE41
        const __m128i vn4 = _mm_set1_epi32((int)needle_be);
        for (; i + 4u <= n; i += 4u) {
            const __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(p + (size_t)i * 4u));
            const uint32_t m = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v, vn4)));
            if (m != 0u) {
                uint32_t hit = i + (uint32_t)__builtin_ctz(m);
                ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)hit;
                return 1;
            }
        }
#endif
        for (; i < n; i++) {
            uint32_t w;
            memcpy(&w, p + (size_t)i * 4u, 4);
            if (w == needle_be) {
                ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)i;
                return 1;
            }
        }
        ctx->gpr[3] = (uint64_t)(int64_t)-1;
        return 1;
    }

    for (uint32_t i = 0u; i < n; i++) {
        if (pnh_ld32(vmb, data_ea + i * 4u) == needle) {
            ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)i;
            return 1;
        }
    }
    ctx->gpr[3] = (uint64_t)(int64_t)-1;
    return 1;
}

/* ===========================================================================
 * 6. func_0041D028 -- CTaskMgr 7-lane BE u16 min fence poll (pure leaf)
 *    Inputs:  r3 = mgr_ea, r4 = bucket, r5 = target
 *    Returns: r3 = 1 if min(slot+0x42..0x4E u16 BE) >= target, else 0
 * =========================================================================*/
static inline int ppu_native_0041D028(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint32_t mgr_ea = (uint32_t)ctx->gpr[3];
    const uint32_t bucket = (uint32_t)ctx->gpr[4];
    const uint32_t target = (uint32_t)ctx->gpr[5];
    const uint32_t base = pnh_ld32(vmb, mgr_ea);
    const uint32_t slot = base + 0x40u + ((bucket << 4) & 0xFFFFFFF0u);

    if (PNH_LIKELY(pnh_bulk_ld_ok(slot, 16u))) {
        const uint8_t* s16 = vmb + slot;
#if defined(PS3RECOMP_BLOOD_HYBRID_H)
        if (blood_hybrid_enabled(BLOOD_MOD_PPU_SPU_CPU)) {
            uint32_t done = 0u;
            if (blood_hybrid_ppu_0041D028(s16, target, &done)) {
                ctx->gpr[3] = (uint64_t)done;
                return 1;
            }
        }
#endif
        uint32_t w0, w1, w2, w3;
        memcpy(&w0, s16 +  0, 4); w0 = PNH_BSWAP32(w0);
        memcpy(&w1, s16 +  4, 4); w1 = PNH_BSWAP32(w1);
        memcpy(&w2, s16 +  8, 4); w2 = PNH_BSWAP32(w2);
        memcpy(&w3, s16 + 12, 4); w3 = PNH_BSWAP32(w3);
        uint32_t m = w0 & 0xFFFFu;
        uint32_t c1 = w1 >> 16;    if (c1 < m) m = c1;
        uint32_t c2 = w1 & 0xFFFFu; if (c2 < m) m = c2;
        uint32_t c3 = w2 >> 16;    if (c3 < m) m = c3;
        uint32_t c4 = w2 & 0xFFFFu; if (c4 < m) m = c4;
        uint32_t c5 = w3 >> 16;    if (c5 < m) m = c5;
        uint32_t c6 = w3 & 0xFFFFu; if (c6 < m) m = c6;
        ctx->gpr[3] = (m < target) ? 0u : 1u;
        return 1;
    }

    uint32_t m = pnh_ld16(vmb, slot + 2u);
    for (uint32_t k = 4u; k <= 14u; k += 2u) {
        uint32_t c = pnh_ld16(vmb, slot + k);
        if (c < m) m = c;
    }
    ctx->gpr[3] = (m < target) ? 0u : 1u;
    return 1;
}

/* ===========================================================================
 * 7. func_004BCB70 -- Bulk big-endian u32 ring/vector fill (pure leaf)
 *    Inputs:  r3 = vec_ea ({u32 data; u32 len;}), r4 = count (i32), r5 = val_ea
 *    Writes count copies of *(u32*)val_ea at data + len*4 and advances len once.
 * =========================================================================*/
static inline int ppu_native_004BCB70(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const int32_t count = (int32_t)ctx->gpr[4];
    if (PNH_UNLIKELY(count <= 0)) return 1;

    const uint32_t vec_ea = (uint32_t)ctx->gpr[3];
    const uint32_t val_ea = (uint32_t)ctx->gpr[5];
    const uint32_t data_ea = pnh_ld32(vmb, vec_ea);
    const uint32_t len = pnh_ld32(vmb, vec_ea + 4u);
    const uint32_t val = pnh_ld32(vmb, val_ea);
    const uint32_t n = (uint32_t)count;
    const uint32_t cur = data_ea + (len << 2);
    const uint64_t byte_len = (uint64_t)n * 4u;

    if (PNH_LIKELY(pnh_bulk_st_ok(cur, byte_len))) {
        uint8_t* dst = vmb + cur;
#if defined(PS3RECOMP_BLOOD_HYBRID_H)
        if (blood_hybrid_enabled(BLOOD_MOD_PPU_SPU_CPU)) {
            int written = 0;
            if (blood_hybrid_ppu_004BCB70(dst, (size_t)byte_len, n, val, &written) &&
                written == count) {
                pnh_st32(vmb, vec_ea + 4u, len + n);
                return 1;
            }
        }
#endif
        const uint32_t be = PNH_BSWAP32(val);
        uint32_t i = 0u;
#if PNH_USE_AVX2
        const __m256i v8 = _mm256_set1_epi32((int)be);
        for (; i + 8u <= n; i += 8u)
            _mm256_storeu_si256((__m256i*)(void*)(dst + (size_t)i * 4u), v8);
#endif
#if PNH_USE_SSE41
        const __m128i v4 = _mm_set1_epi32((int)be);
        for (; i + 4u <= n; i += 4u)
            _mm_storeu_si128((__m128i*)(void*)(dst + (size_t)i * 4u), v4);
#endif
        for (; i < n; i++)
            memcpy(dst + (size_t)i * 4u, &be, 4);
        pnh_st32(vmb, vec_ea + 4u, len + n);
        return 1;
    }

    for (uint32_t i = 0u; i < n; i++)
        pnh_st32(vmb, cur + i * 4u, val);
    pnh_st32(vmb, vec_ea + 4u, len + n);
    return 1;
}

#endif /* PPU_NATIVE_HOT_H */
