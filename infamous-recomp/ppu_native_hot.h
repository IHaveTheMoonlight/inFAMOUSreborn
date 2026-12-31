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

/* Pre-existing lifter-style noise in this generated-kernel header. */
#if defined(__clang__) || defined(__GNUC__)
# pragma GCC diagnostic push
# pragma GCC diagnostic ignored "-Wunused-variable"
# pragma GCC diagnostic ignored "-Wunused-but-set-variable"
# pragma GCC diagnostic ignored "-Wunused-label"
# pragma GCC diagnostic ignored "-Wstrict-aliasing"
#endif
#if defined(__clang__)
# pragma clang diagnostic push
# pragma clang diagnostic ignored "-Wself-assign"
#endif

#include <stdint.h>
#include <string.h>
#include <math.h>

extern "C" {
void ps3_taskwait_begin(void);
void ps3_taskwait_begin_r3(void);
void ps3_taskwait_spin(void);
void ps3_taskwait_end(void);
int infamous_anim_lod_skip(ppu_context* ctx);
double car_v233_dscale(ppu_context* ctx);
void car_v233_vis(ppu_context* ctx);
}

#if defined(PNH_USE_BLOOD_HYBRID) && !defined(PS3RECOMP_BLOOD_HYBRID_H)
#  include "ps3emu/blood_hybrid.h"
#endif
#if !defined(PNH_NO_CALLBACKS) && !defined(PS3RECOMP_BLOOD_HYBRID_H)
#  include "ps3emu/blood_hybrid.h"
#  include <stdlib.h>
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
static inline int pnh_gate_ok(void) {
    const int s = g_v243a_sel;
    if (PNH_LIKELY(s == 3)) return 1;
    return s > 0 && (g_ab_phase & 1) == s - 1;
}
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
    if (PNH_UNLIKELY(lo < 0x1000u || hi < lo || hi >= 0xE0000000u)) return 0;
    const uint32_t l0 = lo >> 7, l1 = hi >> 7;
    if (PNH_LIKELY(l0 == l1)) return !(g_v243a_stflag[l0] & 7u);
    return !((g_v243a_stflag[l0] | g_v243a_stflag[l1]) & 7u);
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
    if (PNH_LIKELY(l0 == l1)) return !(g_v243a_stflag[l0] & 7u);
    if (g_v243a_stflag[l0] & 7u) return 0;
    uint32_t l = l0 + 1u;
    for (; l + 8u <= l1; l += 8u) {
        uint64_t w;
        memcpy(&w, g_v243a_stflag + l, 8);
        if (PNH_UNLIKELY(w & 0x0707070707070707ULL)) return 0;
    }
    for (; l < l1; l++) {
        if (PNH_UNLIKELY(g_v243a_stflag[l] & 7u)) return 0;
    }
    return !(g_v243a_stflag[l1] & 7u);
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

/* SPU lock-line reservation bitmap (runtime/spu/spu_coherency.c): one bit per
 * 128-byte guest line.  A bulk raw store is safe only when every destination
 * line is clear (and no write-watch / PPU reservation is active). */
extern "C" unsigned char s_coh_bitmap[];
extern "C" int g_resv_store_active;
extern "C" uint32_t g_ww_lo, g_ww_hi;
static inline int pnh_coh_lines_clear(uint32_t lo, uint32_t hi) {
    const uint32_t l0 = lo >> 7, l1 = hi >> 7;
    const uint32_t b0 = l0 >> 3, b1 = l1 >> 3;
    if (b0 == b1) {
        const uint32_t m = (0xFFu << (l0 & 7u)) & (0xFFu >> (7u - (l1 & 7u)));
        return (s_coh_bitmap[b0] & (uint8_t)m) == 0u;
    }
    if (s_coh_bitmap[b0] & (uint8_t)(0xFFu << (l0 & 7u))) return 0;
    uint32_t b = b0 + 1u;
    for (; b + 8u <= b1; b += 8u) {
        uint64_t w;
        memcpy(&w, s_coh_bitmap + b, 8);
        if (PNH_UNLIKELY(w != 0ull)) return 0;
    }
    for (; b < b1; b++)
        if (PNH_UNLIKELY(s_coh_bitmap[b] != 0u)) return 0;
    if (s_coh_bitmap[b1] & (uint8_t)(0xFFu >> (7u - (l1 & 7u)))) return 0;
    return 1;
}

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
#elif defined(__clang__) || defined(__GNUC__)
static inline void pnh_prefetch_t0(const void* p) { __builtin_prefetch(p, 0, 3); }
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
        const uint32_t needle_be = PNH_BSWAP32(needle);
        uint32_t i = 0u;
#if PNH_USE_AVX2
        const __m256i vn8 = _mm256_set1_epi32((int)needle_be);
        for (; i + 16u <= n; i += 16u) {
            if (i + 32u <= n)
                pnh_prefetch_t0(p + (size_t)(i + 16u) * 4u);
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
            if (i + 16u <= n)
                pnh_prefetch_t0(p + (size_t)(i + 16u) * 4u);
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

    uint32_t m9, m, c5;
#if PNH_USE_SSE41
    if (PNH_LIKELY(pnh_bulk_ld_ok(slot, 16u))) {
        const __m128i raw = _mm_loadu_si128((const __m128i*)(const void*)(vmb + slot));
        /* Lane order selects c0..c6 = the seven big-endian u16 values at
         * slot+2..slot+15 as native u16 lanes; lane7 duplicates c6. */
        const __m128i v = _mm_shuffle_epi8(raw, _mm_setr_epi8(
            3,2, 5,4, 7,6, 9,8, 11,10, 13,12, 15,14, 15,14));
        const __m128i v6 = _mm_blend_epi16(v, _mm_set1_epi16(-1), 0xC0);
        m9 = (uint32_t)_mm_extract_epi16(_mm_minpos_epu16(v6), 0);
        m  = (uint32_t)_mm_extract_epi16(_mm_minpos_epu16(v), 0);
        c5 = (uint32_t)_mm_extract_epi16(v, 5);
    } else
#endif
    {
        uint32_t c0, c1, c2, c3, c4, c6;
        if (PNH_LIKELY(pnh_bulk_ld_ok(slot, 16u))) {
            const uint8_t* s16 = vmb + slot;
            uint32_t w0, w1, w2, w3;
            memcpy(&w0, s16 +  0, 4); w0 = PNH_BSWAP32(w0);
            memcpy(&w1, s16 +  4, 4); w1 = PNH_BSWAP32(w1);
            memcpy(&w2, s16 +  8, 4); w2 = PNH_BSWAP32(w2);
            memcpy(&w3, s16 + 12, 4); w3 = PNH_BSWAP32(w3);
            c0 = w0 & 0xFFFFu;
            c1 = w1 >> 16;
            c2 = w1 & 0xFFFFu;
            c3 = w2 >> 16;
            c4 = w2 & 0xFFFFu;
            c5 = w3 >> 16;
            c6 = w3 & 0xFFFFu;
        } else {
            c0 = pnh_ld16(vmb, slot + 2u);
            c1 = pnh_ld16(vmb, slot + 4u);
            c2 = pnh_ld16(vmb, slot + 6u);
            c3 = pnh_ld16(vmb, slot + 8u);
            c4 = pnh_ld16(vmb, slot + 0xAu);
            c5 = pnh_ld16(vmb, slot + 0xCu);
            c6 = pnh_ld16(vmb, slot + 0xEu);
        }
        /* Balanced reduction tree: same exact unsigned min. */
        const uint32_t m01 = (c0 < c1) ? c0 : c1;
        const uint32_t m23 = (c2 < c3) ? c2 : c3;
        const uint32_t m45 = (c4 < c5) ? c4 : c5;
        const uint32_t m03 = (m01 < m23) ? m01 : m23;
        m9 = (m03 < m45) ? m03 : m45;   /* first six lanes (gpr[9]) */
        m  = (m9 < c6) ? m9 : c6;
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint32_t cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_u32(m, target);
    ctx->gpr[0] = m;
    ctx->gpr[3] = (m < target) ? 0u : 1u;
    ctx->gpr[4] = slot;
    ctx->gpr[9] = m9;
    ctx->gpr[11] = c5;
    ctx->cr = cr;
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
    uint32_t cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32(count, 0);
    if (PNH_UNLIKELY(count <= 0)) {
        ctx->cr = cr;
        return 1;
    }

    const uint32_t vec_ea = (uint32_t)ctx->gpr[3];
    const uint32_t val_ea = (uint32_t)ctx->gpr[5];
    const uint32_t data_ea = pnh_ld32(vmb, vec_ea);
    const uint32_t len = pnh_ld32(vmb, vec_ea + 4u);
    const uint32_t val = pnh_ld32(vmb, val_ea);
    const uint32_t n = (uint32_t)count;
    const uint32_t cur = data_ea + (len << 2);
    const uint64_t byte_len = (uint64_t)n * 4u;

    if (PNH_LIKELY(pnh_bulk_st_ok(cur, byte_len) &&
                   g_resv_store_active == 0 && g_ww_hi == 0u)) {
        uint8_t* dst = vmb + cur;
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
    } else {
        for (uint32_t i = 0u; i < n; i++)
            pnh_st32(vmb, cur + i * 4u, val);
    }
    const uint32_t new_len = len + n;
    pnh_st32(vmb, vec_ea + 4u, new_len);
    ctx->gpr[0] = val;
    ctx->gpr[9] = new_len;
    ctx->gpr[10] = data_ea;
    ctx->gpr[11] = cur + (n - 1u) * 4u;
    ctx->ctr = 0;
    ctx->cr = cr;
    return 1;
}

/* ===========================================================================
 * 7b. func_0041AA70 -- Command packet block copier (pure leaf, no calls)
 *    Inputs: r3 = dst struct { u32 limit@4; u32 ptr@8; }, r4 = src packet
 *    Writes 0x00041E9C at dst.ptr, the u16 hdr at +4, then (n16>>3) 0x80-byte
 *    blocks each preceded by 0x00800B80 (0x84 stride), then (n16&7) 0x10-byte
 *    tail blocks preceded by ((n16&7)<<20)|0xB80.  If the computed end exceeds
 *    dst.limit, writes only the first header and trampolines to func_0041AC3C.
 *    All copies are raw big-endian bytes (read32+write32 = identity).
 * =========================================================================*/
static inline int ppu_native_0041AA70(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint32_t r3 = (uint32_t)ctx->gpr[3];
    const uint32_t r4 = (uint32_t)ctx->gpr[4];
    const uint32_t r5 = pnh_ld16(vmb, r4 + 0u);
    const uint32_t r6 = pnh_ld16(vmb, r4 + 2u);
    const uint32_t r7 = pnh_ld32(vmb, r3 + 8u);
    const uint32_t r9 = pnh_ld32(vmb, r3 + 4u);
    const uint32_t r8 = pnh_ld16(vmb, r4 + 0x12u);
    const uint32_t r12 = r5 >> 3;
    const uint32_t r11 = (r5 >> 1) & 0x7FFCu;
    const uint32_t r4t = r5 & 7u;
    const uint32_t end = r7 + 0xCu + r12 * 0x84u + r4t * 0x10u;
    uint32_t cr = ctx->cr;
    cr = (cr & ~0xF0000000u) | (pnh_cr_s32((int32_t)r12, 0) << 28);
    cr = (cr & ~0xFu) | pnh_cr_u32(end, r9);
    if (PNH_UNLIKELY(g_resv_store_active > 0 || g_ww_hi != 0u)) return 0;
    const int overflow = (end > r9);
    const uint32_t dst_end = overflow ? (r7 + 4u) : end;
    if (PNH_UNLIKELY(r7 < 0x1000u || dst_end > 0xE0000000u)) return 0;
#if PNH_HAS_V243A
    if (PNH_UNLIKELY(!pnh_bulk_st_ok(r7, (uint64_t)(dst_end - r7)))) return 0;
#else
    if (PNH_UNLIKELY(!pnh_coh_lines_clear(r7, dst_end - 1u))) return 0;
#endif
    const uint32_t src = r4 + r8;
    const uint64_t src_bytes = (uint64_t)r5 * 16u;
    if (!overflow && src_bytes != 0u &&
        PNH_UNLIKELY((uint64_t)src + src_bytes > 0xE0000000ULL)) return 0;
    pnh_st32(vmb, r7, 0x00041E9Cu);
    if (PNH_UNLIKELY(overflow)) {
        g_trampoline_fn = (void(*)(void*))func_0041AC3C;
        ctx->gpr[0] = 0x00041E9Cu;
        ctx->gpr[5] = r5;
        ctx->gpr[6] = r6;
        ctx->gpr[7] = r7;
        ctx->gpr[8] = r8;
        ctx->gpr[9] = r9;
        ctx->gpr[10] = end;
        ctx->gpr[11] = r11;
        ctx->gpr[12] = r12;
        ctx->cr = cr;
        ctx->ctr = r12;
        return 1;
    }
    pnh_st32(vmb, r7 + 4u, r6);
    uint32_t s = src;
    uint32_t d = r7 + 8u;
    uint32_t g0 = 0x00041E9Cu, g5 = r5, g8 = r8, g9 = r9, g10 = end, g11 = r11;
    if (r12 != 0u) {
        const uint32_t hdr_be = PNH_BSWAP32(0x00800B80u);
        for (uint32_t i = 0; i < r12; i++) {
            memcpy(vmb + d, &hdr_be, 4);
            memcpy(vmb + d + 4u, vmb + s, 0x80u);
            s += 0x80u; d += 0x84u;
        }
        g0 = pnh_ld32(vmb, s - 4u);
        g5 = 0x00800B80u;
        g8 = pnh_ld32(vmb, s - 0x0Cu);
        g9 = pnh_ld32(vmb, s - 0x1Cu);
        g10 = pnh_ld32(vmb, s - 0x14u);
        g11 = pnh_ld32(vmb, s - 0x08u);
    }
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r4t, 0);
    pnh_st32(vmb, r3 + 8u, d);
    uint32_t g12 = r12;
    if (r4t != 0u) {
        const uint32_t h2 = (r4t << 20) | 0xB80u;
        const uint32_t h2be = PNH_BSWAP32(h2);
        memcpy(vmb + d, &h2be, 4);
        d += 4u;
        for (uint32_t i = 0; i < r4t; i++) {
            memcpy(vmb + d, vmb + s, 0x10u);
            s += 0x10u; d += 0x10u;
        }
        g0 = pnh_ld32(vmb, s - 4u);
        g9 = pnh_ld32(vmb, s - 0x0Cu);
        g11 = pnh_ld32(vmb, s - 0x08u);
        pnh_st32(vmb, r3 + 8u, d);
        g12 = (r4t << 20) & 0xFFF00000u;
    }
    ctx->gpr[0] = g0;
    ctx->gpr[4] = r4t;
    ctx->gpr[5] = g5;
    ctx->gpr[6] = s;
    ctx->gpr[7] = d;
    ctx->gpr[8] = g8;
    ctx->gpr[9] = g9;
    ctx->gpr[10] = g10;
    ctx->gpr[11] = g11;
    ctx->gpr[12] = g12;
    ctx->cr = cr;
    ctx->ctr = 0;
    return 1;
}

/* ===========================================================================
 * 7c. func_00361A30 -- Vtable indirect-call wrapper (pure wrapper, 1 call)
 *    Inputs: r3 = object, r4 = call desc { u32 fn_off@0; u32 arg@4; }
 *    r0 = *(u32*)r4; if 0 -> return 0; else r9 = *(u32*)r3;
 *    r11 = *(u32*)(r9 + 0xC); ctr = *(u32*)r11; r2 = *(u32*)(r11+4);
 *    r5 = *(u32*)(r4+4); ps3_indirect_call(ctx); DRAIN_TRAMPOLINE(ctx);
 *    return r3 (also stored in r10).
 * =========================================================================*/
static inline int ppu_native_00361A30(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint32_t r1 = (uint32_t)ctx->gpr[1];
    const uint32_t r3 = (uint32_t)ctx->gpr[3];
    const uint32_t r4 = (uint32_t)ctx->gpr[4];
    const uint32_t r0 = pnh_ld32(vmb, r4 + 0u);
    const uint32_t lr = (uint32_t)ctx->lr;
    uint32_t cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    pnh_st64(vmb, r1 - 0x80u, r1);
    ctx->gpr[10] = 0;
    if (r0 == 0u) {
        ctx->gpr[0] = lr;
        ctx->gpr[1] = r1;
        ctx->gpr[3] = 0;
        ctx->gpr[4] = 0;
        ctx->gpr[9] = r3;
        ctx->gpr[11] = r4;
        ctx->cr = cr;
        return 1;
    }
    const uint32_t r9 = pnh_ld32(vmb, r3 + 0u);
    const uint32_t r5 = pnh_ld32(vmb, r4 + 4u);
    const uint32_t r11 = pnh_ld32(vmb, r9 + 0xCu);
    const uint32_t ctr = pnh_ld32(vmb, r11 + 0u);
    const uint32_t r2 = pnh_ld32(vmb, r11 + 4u);
    ctx->gpr[0] = ctr;
    ctx->gpr[1] = r1 - 0x80u;
    ctx->gpr[2] = r2;
    ctx->gpr[3] = r3;
    ctx->gpr[4] = r0;
    ctx->gpr[5] = r5;
    ctx->gpr[9] = r9;
    ctx->gpr[11] = r11;
    ctx->cr = cr;
    ctx->ctr = ctr;
    ps3_indirect_call(ctx);
    DRAIN_TRAMPOLINE(ctx);
    const uint32_t res = (uint32_t)ctx->gpr[3];
    ctx->gpr[2] = 0x0078BFC0u;
    ctx->gpr[10] = res;
    const uint32_t r1b = (uint32_t)ctx->gpr[1] + 0x80u;
    ctx->lr = lr;
    ctx->gpr[0] = lr;
    ctx->gpr[1] = r1b;
    ctx->gpr[3] = res;
    return 1;
}

/* ===========================================================================
 * 7d. func_0027FDF0 -- Visibility/update dispatcher wrapper (1 indirect call)
 *    Inputs: r3 = object.  If *(u32*)(obj+0x258) != 0: call vtable fn at
 *    *(*(obj)+0x9C); else if *(u32*)(obj+0x160) != 0: call func_000285A0;
 *    else call vtable fn at *(*(obj)+0x8C).  If the call returns 1, run the
 *    cleanup path (func_00354D88, func_0016DDD8, then func_00114250 /
 *    func_00202E98 when the byte result is nonzero); otherwise return it.
 * =========================================================================*/
static inline int ppu_native_0027FDF0(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint32_t r1_0 = (uint32_t)ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r27_0 = (uint32_t)ctx->gpr[27];
    const uint32_t r28_0 = (uint32_t)ctx->gpr[28];
    const uint32_t r29_0 = (uint32_t)ctx->gpr[29];
    const uint32_t r31_0 = (uint32_t)ctx->gpr[31];
    const uint32_t lr = (uint32_t)ctx->lr;
    pnh_st64(vmb, r1_0 - 0xA0u, r1_0);
    const uint32_t r1 = r1_0 - 0xA0u;
    uint32_t cr = ctx->cr;
    uint32_t r0 = pnh_ld32(vmb, r3_0 + 0x258u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    uint32_t r29 = r3_0, r27 = r3_0, r28 = r3_0, r31 = 0, r3 = r29;
    if (r0 == 0u) {
        r0 = pnh_ld32(vmb, r28 + 0x160u);
        r3 = r29;
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
        if (r0 != 0u) {
            r3 = (uint32_t)r0;
            ctx->lr = 0x0027FE98u;
            ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[3] = r3;
            ctx->gpr[27] = r27; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->cr = cr;
            func_000285A0(ctx);
            r27 = (uint32_t)ctx->gpr[27]; r28 = (uint32_t)ctx->gpr[28];
            r31 = (uint32_t)ctx->gpr[3];
            r29 = (uint32_t)ctx->gpr[29]; r3 = r29;
            cr = ctx->cr;
            cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r31, 1);
            if (r31 != 1u) goto ret_0027FE58;
            goto loc_0027FEB0;
        }
        const uint32_t r9 = pnh_ld32(vmb, r28 + 0u);
        const uint32_t r11 = pnh_ld32(vmb, r9 + 0x8Cu);
        const uint32_t ctr = pnh_ld32(vmb, r11 + 0u);
        ctx->ctr = ctr;
        ctx->gpr[2] = pnh_ld32(vmb, r11 + 4u);
        ctx->gpr[0] = ctr; ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[11] = r11; ctx->cr = cr;
        ps3_indirect_call(ctx); DRAIN_TRAMPOLINE(ctx);
        ctx->gpr[2] = 0x0078BFC0u;
        r31 = (uint32_t)ctx->gpr[3];
        r3 = r29;
        cr = ctx->cr;
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r31, 1);
        if (r31 != 1u) goto ret_0027FE58;
        goto loc_0027FEB0;
    }
    {
        const uint32_t r9 = pnh_ld32(vmb, r28 + 0u);
        const uint32_t r11 = pnh_ld32(vmb, r9 + 0x9Cu);
        const uint32_t ctr = pnh_ld32(vmb, r11 + 0u);
        ctx->ctr = ctr;
        ctx->gpr[2] = pnh_ld32(vmb, r11 + 4u);
        ctx->gpr[0] = ctr; ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[11] = r11; ctx->cr = cr;
        ps3_indirect_call(ctx); DRAIN_TRAMPOLINE(ctx);
        ctx->gpr[2] = 0x0078BFC0u;
        r31 = (uint32_t)ctx->gpr[3];
        r3 = r29;
        cr = ctx->cr;
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r31, 1);
        if (r31 != 1u) goto ret_0027FE58;
    }
loc_0027FEB0:
    ctx->lr = 0x0027FEB4u;
    ctx->gpr[3] = r3; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[31] = r31; ctx->cr = cr;
    func_00354D88(ctx);
    ctx->lr = 0x0027FEC0u;
    ctx->gpr[3] = r29;
    func_0016DDD8(ctx);
    r3 = (uint32_t)ctx->gpr[3] & 0xFFu;
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if (r3 == 0u) goto ret_0027FE58;
    r3 = pnh_ld32(vmb, r28 + 0x11Cu);
    ctx->lr = 0x0027FED8u;
    ctx->gpr[3] = r3; ctx->gpr[27] = r27; ctx->cr = cr;
    func_00114250(ctx);
    r3 = (uint32_t)(r27 + 0x120u);
    ctx->lr = 0x0027FEE8u;
    ctx->gpr[3] = r3;
    func_00202E98(ctx);
    {
        const uint32_t r1b = (uint32_t)ctx->gpr[1] + 0xA0u;
        ctx->lr = lr;
        ctx->gpr[0] = lr;
        ctx->gpr[1] = r1b;
        ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)r31;
        ctx->gpr[27] = r27_0; ctx->gpr[28] = r28_0; ctx->gpr[29] = r29_0; ctx->gpr[31] = r31_0;
        return 1;
    }
ret_0027FE58:
    {
        const uint32_t r1b = (uint32_t)ctx->gpr[1] + 0xA0u;
        ctx->lr = lr;
        ctx->gpr[0] = lr;
        ctx->gpr[1] = r1b;
        ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)r31;
        ctx->gpr[27] = r27_0; ctx->gpr[28] = r28_0; ctx->gpr[29] = r29_0; ctx->gpr[31] = r31_0;
        ctx->cr = cr;
        return 1;
    }
}

/* ===========================================================================
 * 7e. Small vtable-call wrappers (Wave 63): 003546A0, 00354F20, 00361B78,
 *     0032DC80, 00354780.  Each mirrors the lifted body's exact register and
 *     guest-stack side effects; all are pure wrappers around one/two calls.
 * =========================================================================*/
static inline int ppu_native_003546A0(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint32_t r1_0 = (uint32_t)ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r29_0 = (uint32_t)ctx->gpr[29];
    const uint32_t r31_0 = (uint32_t)ctx->gpr[31];
    const uint32_t lr = (uint32_t)ctx->lr;
    pnh_st64(vmb, r1_0 - 0x90u, r1_0);
    const uint32_t r1 = r1_0 - 0x90u;
    uint32_t cr = ctx->cr;
    uint32_t r3 = pnh_ld32(vmb, r3_0 + 0xF4u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    const uint32_t r29 = r3_0, r31 = r3_0;
    if (r3 != 0u) {
        const uint32_t r0 = pnh_ld32(vmb, r31 + 0xA8u);
        const uint32_t r9 = r3;
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 1);
        r3 = r9;
        if (r0 == 1u) {
            uint32_t r9b = pnh_ld32(vmb, r9 + 0u);
            uint32_t r11 = pnh_ld32(vmb, r9b + 0xCu);
            uint32_t r0b = pnh_ld32(vmb, r11 + 0u);
            const uint32_t g2 = pnh_ld32(vmb, r11 + 4u);
            ctx->ctr = r0b;
            ctx->gpr[0] = r0b; ctx->gpr[1] = r1; ctx->gpr[2] = g2;
            ctx->gpr[3] = r3; ctx->gpr[9] = r9b; ctx->gpr[11] = r11; ctx->cr = cr;
            ps3_indirect_call(ctx); DRAIN_TRAMPOLINE(ctx);
            ctx->gpr[2] = 0x0078BFC0u;
            r9b = pnh_ld32(vmb, r31 + 0u);
            r3 = r29;
            r11 = pnh_ld32(vmb, r9b + 0x90u);
            r0b = pnh_ld32(vmb, r11 + 0u);
            const uint32_t g2b = pnh_ld32(vmb, r11 + 4u);
            ctx->ctr = r0b;
            ctx->gpr[0] = r0b; ctx->gpr[2] = g2b; ctx->gpr[3] = r3;
            ctx->gpr[9] = r9b; ctx->gpr[11] = r11;
            ps3_indirect_call(ctx); DRAIN_TRAMPOLINE(ctx);
            ctx->gpr[2] = 0x0078BFC0u;
            const uint32_t r1b = (uint32_t)ctx->gpr[1] + 0x90u;
            ctx->lr = lr;
            ctx->gpr[0] = lr; ctx->gpr[1] = r1b; ctx->gpr[3] = 1u;
            ctx->gpr[29] = r29_0; ctx->gpr[31] = r31_0;
            return 1;
        }
    }
    {
        const uint32_t r9 = pnh_ld32(vmb, r31 + 0u);
        r3 = r29;
        const uint32_t r11 = pnh_ld32(vmb, r9 + 0x90u);
        const uint32_t r0 = pnh_ld32(vmb, r11 + 0u);
        const uint32_t g2 = pnh_ld32(vmb, r11 + 4u);
        ctx->ctr = r0;
        ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[2] = g2;
        ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[11] = r11; ctx->cr = cr;
        ps3_indirect_call(ctx); DRAIN_TRAMPOLINE(ctx);
        ctx->gpr[2] = 0x0078BFC0u;
        const uint32_t r1b = (uint32_t)ctx->gpr[1] + 0x90u;
        ctx->lr = lr;
        ctx->gpr[0] = lr; ctx->gpr[1] = r1b; ctx->gpr[3] = 1u;
        ctx->gpr[29] = r29_0; ctx->gpr[31] = r31_0;
        return 1;
    }
}

static inline int ppu_native_00354F20(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint32_t r1_0 = (uint32_t)ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r28_0 = (uint32_t)ctx->gpr[28];
    const uint32_t r29_0 = (uint32_t)ctx->gpr[29];
    const uint32_t lr = (uint32_t)ctx->lr;
    pnh_st64(vmb, r1_0 - 0x90u, r1_0);
    const uint32_t r1 = r1_0 - 0x90u;
    const uint32_t r29 = r3_0;
    const uint64_t r9v = pnh_ld32(vmb, r29 + 0u);
    ctx->gpr[9] = r9v;
    const uint64_t r11v = pnh_ld32(vmb, (uint32_t)r9v + 0x8Cu);
    ctx->gpr[11] = r11v;
    const uint32_t r0 = pnh_ld32(vmb, (uint32_t)r11v + 0u);
    ctx->ctr = r0;
    ctx->gpr[2] = pnh_ld32(vmb, (uint32_t)r11v + 4u);
    ctx->gpr[0] = r0; ctx->gpr[1] = r1;
    ps3_indirect_call(ctx); DRAIN_TRAMPOLINE(ctx);
    ctx->gpr[2] = 0x0078BFC0u;
    const uint32_t r28 = (uint32_t)ctx->gpr[3];
    ctx->lr = 0x00354F64u;
    ctx->gpr[3] = r29; ctx->gpr[28] = r28; ctx->gpr[29] = r29;
    func_00354D88(ctx);
    const uint32_t r1b = (uint32_t)ctx->gpr[1] + 0x90u;
    ctx->lr = lr;
    ctx->gpr[0] = lr; ctx->gpr[1] = r1b;
    ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)r28;
    ctx->gpr[28] = r28_0; ctx->gpr[29] = r29_0;
    return 1;
}

static inline int ppu_native_00361B78(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint32_t r1_0 = (uint32_t)ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r4_0 = (uint32_t)ctx->gpr[4];
    const uint32_t lr = (uint32_t)ctx->lr;
    pnh_st64(vmb, r1_0 - 0x80u, r1_0);
    uint32_t r1 = r1_0 - 0x80u;
    uint32_t cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r4_0, 0);
    uint32_t r3 = r3_0, r4 = r4_0, r9 = r3_0;
    if (r4 != 0u) {
        r9 = pnh_ld32(vmb, r9 + 0u);
        const uint64_t r11v = pnh_ld32(vmb, r9 + 0x14u);
        ctx->gpr[11] = r11v;
        const uint32_t r0 = pnh_ld32(vmb, (uint32_t)r11v + 0u);
        ctx->ctr = r0;
        ctx->gpr[2] = pnh_ld32(vmb, (uint32_t)r11v + 4u);
        ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4;
        ctx->gpr[9] = r9; ctx->cr = cr;
        ps3_indirect_call(ctx); DRAIN_TRAMPOLINE(ctx);
        ctx->gpr[2] = 0x0078BFC0u;
        r1 = (uint32_t)ctx->gpr[1];
        r3 = (uint32_t)ctx->gpr[3]; r4 = (uint32_t)ctx->gpr[4]; r9 = (uint32_t)ctx->gpr[9];
        cr = ctx->cr;
    }
    const uint32_t r1b = r1 + 0x80u;
    ctx->lr = lr;
    ctx->gpr[0] = lr; ctx->gpr[1] = r1b; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[9] = r9;
    ctx->cr = cr;
    return 1;
}

static inline int ppu_native_0032DC80(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint32_t r1_0 = (uint32_t)ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r4_0 = (uint32_t)ctx->gpr[4];
    const uint32_t r29_0 = (uint32_t)ctx->gpr[29];
    const uint32_t lr = (uint32_t)ctx->lr;
    pnh_st64(vmb, r1_0 - 0xA0u, r1_0);
    const uint32_t r1 = r1_0 - 0xA0u;
    ctx->gpr[7] = r4_0 + 0x202Cu;
    pnh_st64(vmb, r1 + 0xB0u, lr);
    pnh_st64(vmb, r1 + 0x88u, r29_0);
    const uint32_t r29 = r3_0;
    ctx->gpr[8] = pnh_ld32(vmb, r4_0 + 0x2030u);
    ctx->gpr[3] = r1 + 0x70u;
    ctx->gpr[4] = r4_0;
    ctx->gpr[9] = 0x80u;
    ctx->lr = 0x0032DCB4u;
    ctx->gpr[1] = r1; ctx->gpr[29] = r29;
    func_0032DB80(ctx);
    const uint32_t r1b = (uint32_t)ctx->gpr[1];
    const uint32_t r0 = pnh_ld32(vmb, r1b + 0x70u);
    ctx->gpr[3] = r29;
    pnh_st32(vmb, r29 + 0u, r0);
    const uint32_t lr2 = pnh_ld64(vmb, r1b + 0xB0u);
    const uint32_t r1c = r1b + 0xA0u;
    ctx->lr = lr2;
    ctx->gpr[0] = lr2; ctx->gpr[1] = r1c; ctx->gpr[29] = r29_0;
    return 1;
}

static inline int ppu_native_00354780(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r9 = pnh_ld32(vmb, r3_0 + 0x1Cu);
    uint32_t cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0);
    ctx->gpr[11] = r9;
    if (r9 != 0u) {
        const uint32_t r0 = pnh_ld32(vmb, r9 + 0xA8u);
        ctx->gpr[0] = r0;
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, -1);
        if (r0 != 0xFFFFFFFFu) {
            ctx->gpr[3] = (uint32_t)(r9 + 0xA0u);
            ctx->gpr[9] = r9;
            ctx->cr = cr;
            return 1;
        }
    }
    ctx->gpr[3] = 0u;
    ctx->gpr[9] = r9;
    ctx->cr = cr;
    return 1;
}

/* ===========================================================================
 * 7f. Wave 64: CTaskMgr wait loops + hidden particle job poll
 *     func_0041FC38 -- taskwait poll loop (calls 0041D028, then 0041DC00)
 *     func_002208A0 -- wrapper calling 002CFFE0
 *     func_002CFFE0 -- hidden particle job poll loop (calls 0041D028)
 *     func_0041DC00 -- cellSpursGetWorkloadInfo drain wait loop
 * =========================================================================*/
static inline int ppu_native_0041FC38(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r29_0 = (uint32_t)ctx->gpr[29];
    const uint32_t r30_0 = (uint32_t)ctx->gpr[30];
    const uint32_t r31_0 = (uint32_t)ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    pnh_st64(vmb, (uint32_t)r1_0 - 0x90u, r1_0);
    const uint32_t r1 = (uint32_t)r1_0 - 0x90u;
    const uint32_t r29 = r3_0;
    const uint32_t r30 = r3_0;
    const uint32_t r31 = pnh_ld16(vmb, r3_0 + 0x2Au);
    ctx->gpr[30] = r30;
    ps3_taskwait_begin();
    uint32_t cr = ctx->cr;
    for (;;) {
        ctx->gpr[3] = r30;
        ctx->gpr[4] = 3u;
        ctx->gpr[5] = r31;
        ctx->lr = 0x0041FC70u;
        if (!ppu_native_0041D028(ctx)) func_0041D028(ctx);
        uint32_t r3 = (uint32_t)ctx->gpr[3] & 0xFFu;
        cr = ctx->cr;
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
        if (r3 != 0u) break;
        ps3_taskwait_spin();
    }
    ps3_taskwait_end();
    ctx->lr = 0x0041FC88u;
    ctx->gpr[1] = r1;
    ctx->gpr[3] = r29;
    ctx->gpr[29] = r29;
    ctx->gpr[31] = r31;
    func_0041DC00(ctx);
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = (uint32_t)ctx->gpr[1] + 0x90u;
    ctx->gpr[29] = r29_0;
    ctx->gpr[30] = r30_0;
    ctx->gpr[31] = r31_0;
    ctx->cr = cr;
    return 1;
}

static inline int ppu_native_002CFFE0(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r4_0 = (uint32_t)ctx->gpr[4];
    const uint32_t r9_0 = (uint32_t)ctx->gpr[9];
    const uint32_t r31_orig = (uint32_t)ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    pnh_st64(vmb, (uint32_t)r1_0 - 0x80u, r1_0);
    const uint32_t r1 = (uint32_t)r1_0 - 0x80u;
    const uint32_t r31 = r4_0;
    uint32_t cr = ctx->cr;
    uint32_t r0 = pnh_ld32(vmb, r3_0 + 0x58u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if (r0 == 0u) goto ret_early;
    r0 = pnh_ld32(vmb, r4_0 + 0x4u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if (r0 == 0u) goto ret_early;
    r0 = pnh_ld32(vmb, r4_0 + 0x8u);
    {
        const uint32_t r9 = pnh_ld32(vmb, r3_0 + 0x5Cu);
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, (int32_t)r9);
        if (r0 != r9) {
            pnh_st16(vmb, r31 + 0x0u, 0u);
            pnh_st32(vmb, r31 + 0x4u, 0u);
            ctx->gpr[3] = r3_0;
            ctx->gpr[9] = 0u;
            goto ret_common;
        }
    }
    {
        ctx->gpr[3] = pnh_ld32(vmb, r31 + 0x4u);
        ctx->gpr[4] = 3u;
        ctx->gpr[5] = pnh_ld16(vmb, r31 + 0x0u);
        ctx->lr = 0x002D0054u;
        ctx->cr = cr;
        if (!ppu_native_0041D028(ctx)) func_0041D028(ctx);
        ctx->gpr[11] = 0x8Du;
        uint32_t r3 = (uint32_t)ctx->gpr[3] & 0xFFu;
        cr = ctx->cr;
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
        if (r3 == 0u) {
            ctx->gpr[3] = pnh_ld32(vmb, r31 + 0x4u);
            ps3_taskwait_begin_r3();
            for (;;) {
                ps3_taskwait_spin();
                ctx->gpr[3] = pnh_ld32(vmb, r31 + 0x4u);
                ctx->gpr[4] = 3u;
                ctx->gpr[5] = pnh_ld16(vmb, r31 + 0x0u);
                ctx->lr = 0x002D0054u;
                ctx->cr = cr;
                if (!ppu_native_0041D028(ctx)) func_0041D028(ctx);
                ctx->gpr[11] = 0x8Du;
                r3 = (uint32_t)ctx->gpr[3] & 0xFFu;
                cr = ctx->cr;
                cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
                if (r3 != 0u) break;
            }
            ps3_taskwait_end();
        }
        pnh_st16(vmb, r31 + 0x0u, 0u);
        pnh_st32(vmb, r31 + 0x4u, 0u);
        ctx->gpr[3] = 1u;
        ctx->gpr[9] = 0u;
        goto ret_common;
    }
ret_early:
    ctx->gpr[3] = r3_0;
    ctx->gpr[9] = r9_0;
ret_common:
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = r1 + 0x80u;
    ctx->gpr[31] = r31_orig;
    ctx->cr = cr;
    return 1;
}

static inline int ppu_native_002208A0(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint64_t r30_0_64 = ctx->gpr[30];
    const uint32_t r30_0 = (uint32_t)r30_0_64;
    const uint64_t lr64 = ctx->lr;
    pnh_st64(vmb, (uint32_t)r1_0 - 0x80u, r1_0);
    const uint32_t r1 = (uint32_t)r1_0 - 0x80u;
    pnh_st64(vmb, r1 + 0x70u, r30_0_64);
    pnh_st64(vmb, r1 + 0x90u, lr64);
    const uint32_t r30 = pnh_ld32(vmb, (uint32_t)ctx->gpr[2] + 0xFFFF8374u);
    const uint32_t r4 = r3_0 + 0xB8u;
    const uint32_t r3 = pnh_ld32(vmb, r30 + 0xFFFF8064u);
    ctx->lr = 0x002208C4u;
    ctx->gpr[1] = r1;
    ctx->gpr[3] = r3;
    ctx->gpr[4] = r4;
    func_002CFFE0(ctx);
    const uint32_t r1b = (uint32_t)ctx->gpr[1];
    const uint64_t lr2 = pnh_ld64(vmb, r1b + 0x90u);
    ctx->lr = lr2;
    ctx->gpr[0] = lr2;
    ctx->gpr[1] = r1b + 0x80u;
    ctx->gpr[30] = r30_0_64;
    return 1;
}

static inline int ppu_native_0041DC00(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint64_t r30_0_64 = ctx->gpr[30];
    const uint64_t r31_0_64 = ctx->gpr[31];
    const uint32_t r30_0 = (uint32_t)r30_0_64;
    const uint32_t r31_0 = (uint32_t)r31_0_64;
    const uint64_t lr64 = ctx->lr;
    pnh_st64(vmb, (uint32_t)r1_0 - 0x180u, r1_0);
    const uint32_t r1 = (uint32_t)r1_0 - 0x180u;
    pnh_st64(vmb, r1 + 0x170u, r30_0_64);
    pnh_st64(vmb, r1 + 0x190u, lr64);
    pnh_st64(vmb, r1 + 0x178u, r31_0_64);
    uint32_t r30 = r1 + 0x70u;
    uint32_t r31 = r3_0;
    uint32_t cr = ctx->cr;
    for (;;) {
        uint32_t r0 = pnh_ld32(vmb, r31 + 0x4u);
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
        if (r0 == 0u) break;
        __atomic_thread_fence(__ATOMIC_ACQ_REL);
        ctx->gpr[0] = r0;
        ctx->gpr[1] = r1;
        ctx->gpr[3] = pnh_ld32(vmb, r31 + 0x4u);
        ctx->gpr[4] = pnh_ld32(vmb, r31 + 0x8u);
        ctx->gpr[5] = r30;
        ctx->gpr[30] = r30;
        ctx->gpr[31] = r31;
        ctx->cr = cr;
        ctx->lr = 0x0041DC40u;
        ps3_hle_call(0x4E153E3Eu, ctx);
        r30 = (uint32_t)ctx->gpr[30];
        r31 = (uint32_t)ctx->gpr[31];
        cr = ctx->cr;
        ctx->gpr[2] = 0x0078BFC0u;
        r0 = pnh_ld8(vmb, (uint32_t)ctx->gpr[1] + 0x93u);
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
        if (r0 != 0u) continue;
        __atomic_thread_fence(__ATOMIC_ACQ_REL);
        ctx->gpr[0] = r0;
        ctx->gpr[3] = pnh_ld32(vmb, r31 + 0x4u);
        ctx->gpr[4] = pnh_ld32(vmb, r31 + 0x8u);
        ctx->gpr[5] = r30;
        ctx->cr = cr;
        ctx->lr = 0x0041DC64u;
        ps3_hle_call(0x4E153E3Eu, ctx);
        r30 = (uint32_t)ctx->gpr[30];
        r31 = (uint32_t)ctx->gpr[31];
        cr = ctx->cr;
        ctx->gpr[2] = 0x0078BFC0u;
        r0 = pnh_ld8(vmb, (uint32_t)ctx->gpr[1] + 0x90u);
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
        if (r0 != 0u) continue;
        break;
    }
    const uint64_t lr2 = pnh_ld64(vmb, r1 + 0x190u);
    ctx->lr = lr2;
    ctx->gpr[0] = lr2;
    ctx->gpr[1] = r1 + 0x180u;
    ctx->gpr[30] = r30_0_64;
    ctx->gpr[31] = r31_0_64;
    ctx->cr = cr;
    return 1;
}

/* ===========================================================================
 * 7g. func_001167C8 -- per-frame job/queue update (Wave 63 profile #1 main
 *     thread function, 6.2% of main-thread samples).  Mirrors the lifted
 *     body's exact register/call side effects.
 * =========================================================================*/
static inline int ppu_native_001167C8(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r4_0 = (uint32_t)ctx->gpr[4];
    const uint64_t r23_0 = ctx->gpr[23], r24_0 = ctx->gpr[24], r25_0 = ctx->gpr[25];
    const uint64_t r26_0 = ctx->gpr[26], r27_0 = ctx->gpr[27], r28_0 = ctx->gpr[28];
    const uint64_t r29_0 = ctx->gpr[29], r30_0 = ctx->gpr[30], r31_0 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr, xer = ctx->xer;
    pnh_st64(vmb, (uint32_t)r1_0 - 0xD0u, r1_0);
    uint32_t r1 = (uint32_t)r1_0 - 0xD0u;
    uint32_t r0 = (uint32_t)lr64, r3 = r3_0, r4 = r4_0, r5 = 0, r9 = 0, r10 = 0, r11 = 0;
    uint32_t r23 = r4_0, r24 = r3_0 + 0x6E0u, r25 = 0, r26 = 0, r27 = r3_0, r28 = 0, r29 = 0, r30 = 0, r31 = r3_0;
    r3 = pnh_ld32(vmb, r3_0 + 0x850u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, (int32_t)r24);
    r30 = pnh_ld32(vmb, (uint32_t)ctx->gpr[2] + 0xFFFF81FCu);
    if (r3 == r24) goto loc_00116A24;
loc_00116818:
    r3 = r3;
    r25 = r27;
    ctx->lr = 0x00116824u;
    ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[23] = r23; ctx->gpr[24] = r24;
    ctx->gpr[25] = r25; ctx->gpr[27] = r27; ctx->gpr[30] = r30; ctx->gpr[31] = r31; ctx->cr = cr;
    func_00196558(ctx); DRAIN_TRAMPOLINE(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r23 = (uint32_t)ctx->gpr[23]; r24 = (uint32_t)ctx->gpr[24];
    r26 = (uint32_t)ctx->gpr[26]; r27 = (uint32_t)ctx->gpr[27]; r29 = (uint32_t)ctx->gpr[29];
    r30 = (uint32_t)ctx->gpr[30]; cr = ctx->cr; xer = ctx->xer;
    r31 = (uint32_t)ctx->gpr[31];
    r0 = pnh_ld32(vmb, r31 + 0x70u);
    r9 = pnh_ld32(vmb, r31 + 0x868u);
    cr = (cr & ~0xFu) | pnh_cr_u32(r0, r9);
    if (r0 > r9) goto loc_001169A4;
loc_00116838:
    r28 = pnh_ld32(vmb, r30 + 0xFFFF8050u);
    r0 = 0;
    r31 = (uint32_t)ctx->gpr[31];
    r11 = pnh_ld32(vmb, r31 + 0x7Cu);
    pnh_st32(vmb, r31 + 0x70u, 0u);
    r26 = pnh_ld32(vmb, r31 + 0x85Cu);
    r9 = pnh_ld32(vmb, r28 + 0u);
    r0 = pnh_ld32(vmb, r9 + 0x8u);
    r0 = r0 - r11;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if (!((int32_t)r0 < 0)) goto loc_00116884;
loc_00116860:
    r3 = 5u; r11 = 0x8Du;
    ctx->gpr[0] = r0; ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[11] = r11;
    ctx->gpr[26] = r26; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->cr = cr;
    lv2_syscall(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r9 = (uint32_t)ctx->gpr[9]; r23 = (uint32_t)ctx->gpr[23];
    r24 = (uint32_t)ctx->gpr[24]; r26 = (uint32_t)ctx->gpr[26]; r27 = (uint32_t)ctx->gpr[27];
    r30 = (uint32_t)ctx->gpr[30]; cr = ctx->cr; xer = ctx->xer;
    r28 = (uint32_t)ctx->gpr[28];
    r29 = pnh_ld32(vmb, r28 + 0u);
    r31 = (uint32_t)ctx->gpr[31];
    r11 = pnh_ld32(vmb, r31 + 0x7Cu);
    r0 = pnh_ld32(vmb, r29 + 0x8u);
    r0 = r0 - r11;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((int32_t)r0 < 0) goto loc_00116860;
loc_00116884:
    r0 = r11 + 1u;
    r3 = pnh_ld32(vmb, r30 + 0xFFFF8044u);
    pnh_st32(vmb, r31 + 0x7Cu, r0);
    ctx->lr = 0x00116894u;
    ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[11] = r11; ctx->gpr[26] = r26;
    ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->cr = cr;
    func_00184A80(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r23 = (uint32_t)ctx->gpr[23]; r24 = (uint32_t)ctx->gpr[24];
    r26 = (uint32_t)ctx->gpr[26]; cr = ctx->cr; xer = ctx->xer;
    r11 = pnh_ld32(vmb, r31 + 0x6Cu);
    r9 = pnh_ld32(vmb, r30 + 0xFFFF801Cu);
    r11 = (r11 << 2) & 0xFFFFFFFCu;
    r10 = 0xFFFFFFFFu;
    r11 = r11 + 0x60u;
    r0 = pnh_ld32(vmb, r9 + 0x34u);
    r25 = (uint32_t)ctx->gpr[25];
    r11 = r25 + r11;
    r3 = pnh_ld32(vmb, r11 + 0x4u);
    r9 = ppc_rlwinm(r3, 13, 19, 30);
    r9 = r9 + r0;
    r9 = r9;
    r0 = pnh_ld16(vmb, r9 + 0u);
    cr = (cr & ~0xFu) | pnh_cr_u32(r0, 0xFFu);
    if (r0 > 0xFFu) goto loc_001168DC;
    r10 = r3;
    r10 = ppc_rlwimi(r10, r0, 20, 0, 11);
loc_001168DC:
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r23, 0);
    if (r23 == 0u) goto loc_00116980;
    r5 = pnh_ld32(vmb, r31 + 0x6D0u);
    r3 = r10;
    ctx->gpr[6] = (uint64_t)(int64_t)(int32_t)pnh_ld32(vmb, r31 + 0x7Cu);
    r4 = r26;
    ctx->gpr[7] = 0u;
    r5 = (uint32_t)((uint64_t)((int64_t)(uint64_t)r5 * (int64_t)0x170));
    r5 = r5 + r27;
    r5 = r5 + 0x3F8u;
    r5 = r5;
    ctx->lr = 0x00116910u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[9] = r9;
    ctx->gpr[10] = r10; ctx->gpr[11] = r11; ctx->cr = cr;
    func_003AA840(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r24 = (uint32_t)ctx->gpr[24]; r26 = (uint32_t)ctx->gpr[26];
    r27 = (uint32_t)ctx->gpr[27]; cr = ctx->cr; xer = ctx->xer;
    r0 = pnh_ld32(vmb, r31 + 0x850u);
    r9 = pnh_ld32(vmb, r31 + 0x6D0u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, (int32_t)r24);
    uint64_t g9_64;
    {
        const uint64_t a = r9, b = 1u;
        g9_64 = b - a;
        r9 = (uint32_t)g9_64;
        xer = (xer & ~(1u << 29)) | ((b >= a) ? (1u << 29) : 0u);
    }
    pnh_st32(vmb, r31 + 0x6D0u, r9);
    if (r0 == r24) goto loc_0011693C;
    r9 = (uint32_t)((uint64_t)((int64_t)g9_64 * (int64_t)0x170));
    r9 = r9 + 0x3F0u;
    r9 = r27 + r9;
    pnh_st32(vmb, r31 + 0x850u, r9);
loc_0011693C:
    r31 = (uint32_t)ctx->gpr[31];
    r0 = pnh_ld32(vmb, r31 + 0x6Cu);
    pnh_st32(vmb, r31 + 0x78u, r26);
    r0 = r0 ^ 1u;
    pnh_st32(vmb, r31 + 0x6Cu, r0);
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = (uint32_t)ctx->gpr[1] + 0xD0u;
    ctx->gpr[9] = r9;
    ctx->gpr[23] = r23_0; ctx->gpr[24] = r24_0; ctx->gpr[25] = r25_0;
    ctx->gpr[26] = r26_0; ctx->gpr[27] = r27_0; ctx->gpr[28] = r28_0;
    ctx->gpr[29] = r29_0; ctx->gpr[30] = r30_0; ctx->gpr[31] = r31_0;
    ctx->cr = cr; ctx->xer = xer;
    return 1;
loc_00116980:
    r5 = pnh_ld32(vmb, r31 + 0x7Cu);
    r3 = r10;
    r29 = pnh_ld32(vmb, r28 + 0u);
    r4 = r26;
    ctx->lr = 0x00116998u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = (uint64_t)(int64_t)(int32_t)r5; ctx->gpr[9] = r9;
    ctx->gpr[10] = r10; ctx->gpr[11] = r11; ctx->gpr[29] = r29; ctx->cr = cr;
    func_003AA778(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r9 = (uint32_t)ctx->gpr[9]; cr = ctx->cr; xer = ctx->xer;
    r3 = (uint32_t)ctx->gpr[3];
    pnh_st32(vmb, r29 + 0u, r3);
    goto loc_0011693C;
loc_001169A4:
    r0 = 0;
    r25 = (uint32_t)ctx->gpr[25];
    r3 = r25;
    pnh_st32(vmb, r31 + 0x70u, 0u);
    ctx->lr = 0x001169B4u;
    ctx->gpr[0] = r0; ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->cr = cr;
    func_00116570(ctx); DRAIN_TRAMPOLINE(ctx);
    r0 = (uint32_t)ctx->gpr[0]; r1 = (uint32_t)ctx->gpr[1]; r9 = (uint32_t)ctx->gpr[9];
    r23 = (uint32_t)ctx->gpr[23]; r24 = (uint32_t)ctx->gpr[24]; r26 = (uint32_t)ctx->gpr[26];
    r27 = (uint32_t)ctx->gpr[27]; r29 = (uint32_t)ctx->gpr[29]; r30 = (uint32_t)ctx->gpr[30];
    cr = ctx->cr; xer = ctx->xer;
    r31 = (uint32_t)ctx->gpr[31];
    r3 = pnh_ld32(vmb, r31 + 0x6D0u);
    r3 = (uint32_t)((uint64_t)((int64_t)(uint64_t)r3 * (int64_t)0x170));
    r3 = r3 + 0x3F0u;
    r3 = r27 + r3;
    r3 = r3;
    ctx->lr = 0x001169CCu;
    ctx->gpr[3] = r3;
    func_00197BD0(ctx); DRAIN_TRAMPOLINE(ctx);
    r0 = (uint32_t)ctx->gpr[0]; r1 = (uint32_t)ctx->gpr[1]; r23 = (uint32_t)ctx->gpr[23];
    r24 = (uint32_t)ctx->gpr[24]; r26 = (uint32_t)ctx->gpr[26]; r27 = (uint32_t)ctx->gpr[27];
    r29 = (uint32_t)ctx->gpr[29]; r30 = (uint32_t)ctx->gpr[30]; cr = ctx->cr; xer = ctx->xer;
    r31 = (uint32_t)ctx->gpr[31];
    r9 = pnh_ld32(vmb, r31 + 0x6D0u);
    r11 = pnh_ld32(vmb, r30 + 0xFFFF804Cu);
    {
        const uint64_t a = r9, b = 1u;
        g9_64 = b - a;
        r9 = (uint32_t)g9_64;
        xer = (xer & ~(1u << 29)) | ((b >= a) ? (1u << 29) : 0u);
    }
    r9 = (uint32_t)((uint64_t)((int64_t)g9_64 * (int64_t)0x170));
    r9 = r9 + 0x450u;
    r3 = pnh_ld32(vmb, r11 + 0x10u);
    r9 = (uint32_t)(int32_t)r9;
    r25 = (uint32_t)ctx->gpr[25];
    r4 = pnh_ld32(vmb, r25 + r9);
    ctx->lr = 0x001169F4u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->xer = xer;
    func_0025EDF8(ctx);
    r0 = (uint32_t)ctx->gpr[0]; r1 = (uint32_t)ctx->gpr[1]; r9 = (uint32_t)ctx->gpr[9];
    r23 = (uint32_t)ctx->gpr[23]; r24 = (uint32_t)ctx->gpr[24]; r26 = (uint32_t)ctx->gpr[26];
    r27 = (uint32_t)ctx->gpr[27]; cr = ctx->cr; xer = ctx->xer;
    r31 = (uint32_t)ctx->gpr[31];
    r3 = pnh_ld32(vmb, r31 + 0x6D0u);
    r3 = (uint32_t)((uint64_t)((int64_t)(uint64_t)r3 * (int64_t)0x170));
    r3 = r3 + 0x3F0u;
    r3 = r27 + r3;
    r3 = r3;
    ctx->lr = 0x00116A10u;
    ctx->gpr[3] = r3;
    func_00196558(ctx); DRAIN_TRAMPOLINE(ctx);
    r0 = (uint32_t)ctx->gpr[0]; r1 = (uint32_t)ctx->gpr[1]; r9 = (uint32_t)ctx->gpr[9];
    r23 = (uint32_t)ctx->gpr[23]; r24 = (uint32_t)ctx->gpr[24]; r26 = (uint32_t)ctx->gpr[26];
    r27 = (uint32_t)ctx->gpr[27]; r29 = (uint32_t)ctx->gpr[29]; r30 = (uint32_t)ctx->gpr[30];
    cr = ctx->cr; xer = ctx->xer;
    r31 = (uint32_t)ctx->gpr[31];
    r3 = pnh_ld32(vmb, r31 + 0x850u);
    ctx->lr = 0x00116A1Cu;
    ctx->gpr[3] = r3;
    func_00196558(ctx); DRAIN_TRAMPOLINE(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r23 = (uint32_t)ctx->gpr[23]; r24 = (uint32_t)ctx->gpr[24];
    r27 = (uint32_t)ctx->gpr[27]; r29 = (uint32_t)ctx->gpr[29]; r30 = (uint32_t)ctx->gpr[30];
    cr = ctx->cr; xer = ctx->xer;
    goto loc_00116838;
loc_00116A24:
    r3 = pnh_ld32(vmb, r31 + 0x6D0u);
    r3 = (uint32_t)((uint64_t)((int64_t)(uint64_t)r3 * (int64_t)0x170));
    r3 = r3 + 0x3F0u;
    r3 = r31 + r3;
    r3 = r3;
    ctx->lr = 0x00116A3Cu;
    ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[23] = r23;
    ctx->gpr[24] = r24; ctx->gpr[27] = r27; ctx->gpr[30] = r30; ctx->gpr[31] = r31; ctx->cr = cr;
    func_00197BD0(ctx); DRAIN_TRAMPOLINE(ctx);
    r0 = (uint32_t)ctx->gpr[0]; r1 = (uint32_t)ctx->gpr[1]; r23 = (uint32_t)ctx->gpr[23];
    r24 = (uint32_t)ctx->gpr[24]; r26 = (uint32_t)ctx->gpr[26]; r27 = (uint32_t)ctx->gpr[27];
    r29 = (uint32_t)ctx->gpr[29]; r30 = (uint32_t)ctx->gpr[30]; cr = ctx->cr; xer = ctx->xer;
    r9 = pnh_ld32(vmb, r30 + 0xFFFF804Cu);
    r3 = pnh_ld32(vmb, r9 + 0x10u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if (r3 == 0u) goto loc_00116A88;
    r31 = (uint32_t)ctx->gpr[31];
    r9 = pnh_ld32(vmb, r31 + 0x850u);
    r3 = r3;
    r4 = pnh_ld32(vmb, r9 + 0x60u);
    ctx->lr = 0x00116A60u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->cr = cr;
    func_0025EDF8(ctx);
    r0 = (uint32_t)ctx->gpr[0]; r1 = (uint32_t)ctx->gpr[1]; r9 = (uint32_t)ctx->gpr[9];
    r23 = (uint32_t)ctx->gpr[23]; r24 = (uint32_t)ctx->gpr[24]; r26 = (uint32_t)ctx->gpr[26];
    r27 = (uint32_t)ctx->gpr[27]; cr = ctx->cr; xer = ctx->xer;
loc_00116A64:
    r31 = (uint32_t)ctx->gpr[31];
    r3 = pnh_ld32(vmb, r31 + 0x6D0u);
    r3 = (uint32_t)((uint64_t)((int64_t)(uint64_t)r3 * (int64_t)0x170));
    r3 = r3 + 0x3F0u;
    r3 = r27 + r3;
    r3 = r3;
    ctx->lr = 0x00116A7Cu;
    ctx->gpr[3] = r3;
    func_00196558(ctx); DRAIN_TRAMPOLINE(ctx);
    r0 = (uint32_t)ctx->gpr[0]; r1 = (uint32_t)ctx->gpr[1]; r9 = (uint32_t)ctx->gpr[9];
    r23 = (uint32_t)ctx->gpr[23]; r24 = (uint32_t)ctx->gpr[24]; r26 = (uint32_t)ctx->gpr[26];
    r27 = (uint32_t)ctx->gpr[27]; r29 = (uint32_t)ctx->gpr[29]; r30 = (uint32_t)ctx->gpr[30];
    cr = ctx->cr; xer = ctx->xer;
    r31 = (uint32_t)ctx->gpr[31];
    r3 = pnh_ld32(vmb, r31 + 0x850u);
    goto loc_00116818;
loc_00116A88:
    r31 = (uint32_t)ctx->gpr[31];
    r3 = pnh_ld32(vmb, r31 + 0x6D0u);
    r5 = 0;
    r9 = pnh_ld32(vmb, r30 + 0xFFFF8008u);
    r4 = 0;
    r3 = (uint32_t)((uint64_t)((int64_t)(uint64_t)r3 * (int64_t)0x170));
    r0 = pnh_ld8(vmb, r9 + 0x4880u);
    r3 = r3 + 0x3F0u;
    const uint32_t r8v = pnh_ld8(vmb, r9 + 0x4883u);
    ctx->gpr[8] = r8v;
    r11 = pnh_ld8(vmb, r9 + 0x4881u);
    r3 = r31 + r3;
    r10 = pnh_ld8(vmb, r9 + 0x4882u);
    pnh_st8(vmb, r1 + 0x70u, (uint8_t)r0);
    pnh_st8(vmb, r1 + 0x71u, (uint8_t)r11);
    pnh_st8(vmb, r1 + 0x72u, (uint8_t)r10);
    pnh_st8(vmb, r1 + 0x73u, (uint8_t)r8v);
    r0 = ((uint32_t)r0 << 24) | ((uint32_t)r11 << 16) |
         ((uint32_t)r10 << 8) | r8v;
    r3 = r3;
    r5 = ppc_rldimi(r5, r0, 0, 32);
    ctx->lr = 0x00116AD4u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[10] = r10; ctx->cr = cr;
    func_00197A18(ctx);
    r0 = (uint32_t)ctx->gpr[0]; r1 = (uint32_t)ctx->gpr[1]; r9 = (uint32_t)ctx->gpr[9];
    r23 = (uint32_t)ctx->gpr[23]; cr = ctx->cr; xer = ctx->xer;
    goto loc_00116A64;
}

/* ===========================================================================
 * 7h. func_0021B068 -- node-list walker with indirect calls (Wave 63 profile
 *     0.7% of main thread).  Mirrors the lifted body's exact side effects.
 * =========================================================================*/
static inline int ppu_native_0021B068(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint64_t r24_0 = ctx->gpr[24], r25_0 = ctx->gpr[25], r26_0 = ctx->gpr[26];
    const uint64_t r27_0 = ctx->gpr[27], r28_0 = ctx->gpr[28], r29_0 = ctx->gpr[29];
    const uint64_t r30_0 = ctx->gpr[30], r31_0 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    pnh_st64(vmb, (uint32_t)r1_0 - 0xC0u, r1_0);
    uint32_t r1 = (uint32_t)r1_0 - 0xC0u;
    uint32_t r0 = 0, r2 = (uint32_t)ctx->gpr[2], r3 = r3_0, r9 = 0, r11 = 0;
    uint32_t r24 = 0, r25 = r3_0, r26 = 0, r27 = 3, r28 = r3_0, r29 = 0, r30 = 0, r31 = 0;
    pnh_st64(vmb, r1 + 0x88u, r25_0);
    pnh_st64(vmb, r1 + 0xD0u, lr64);
    r0 = pnh_ld32(vmb, r3_0 + 0x1A4u);
    pnh_st64(vmb, r1 + 0x98u, r27_0);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    pnh_st64(vmb, r1 + 0xA0u, r28_0);
    pnh_st64(vmb, r1 + 0xB0u, r30_0);
    pnh_st64(vmb, r1 + 0x80u, r24_0);
    pnh_st64(vmb, r1 + 0x90u, r26_0);
    pnh_st64(vmb, r1 + 0xA8u, r29_0);
    pnh_st64(vmb, r1 + 0xB8u, r31_0);
    r30 = pnh_ld32(vmb, r2 + 0xFFFF8370u);
    if (r0 == 0u) goto loc_0021B0CC;
    r0 = r0 ^ 2u;
    r11 = (uint32_t)ppc_sraw(&ctx->xer, (int32_t)r0, 0x1F);
    r9 = r11 ^ r0;
    r9 = r9 - r11;
    r9 = r9 + 0xFFFFFFFFu;
    r9 = ppc_rlwinm(r9, 1, 31, 31);
    r27 = r9 ^ 1u;
loc_0021B0CC:
    r0 = pnh_ld8(vmb, r28 + 0x1ACu);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if (r0 == 0u) goto loc_0021B0E4;
    r0 = pnh_ld8(vmb, r28 + 0x1ADu);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if (r0 == 0u) goto loc_0021B218;
loc_0021B0E4:
    r9 = pnh_ld32(vmb, r30 + 0xFFFF8000u);
    r26 = r25 + 0x170u;
    r24 = r1 + 0x74u;
    r29 = 0; r31 = 0;
    pnh_st32(vmb, r1 + 0x74u, r26);
    r0 = pnh_ld32(vmb, r9 + 0u);
    pnh_st32(vmb, r9 + 0u, r24);
    pnh_st32(vmb, r1 + 0x78u, r0);
loc_0021B108:
    r9 = pnh_ld32(vmb, r1 + 0x74u);
    ctx->gpr[4] = (uint64_t)(int64_t)(int32_t)r27;
    ctx->gpr[5] = r1 + 0x70u;
    ctx->gpr[6] = r1 + 0x71u;
    r11 = pnh_ld32(vmb, r9 + 0u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r11, 0);
    {
        const uint32_t node = r11;
        r9 = node;
        r11 = node + 0x68u;
        r3 = r9;
        pnh_st32(vmb, r1 + 0x74u, r11);
        if (node == 0u) goto loc_0021B1AC;
    }
loc_0021B134:
    {
        const uint32_t next_ea = pnh_ld32(vmb, r3 + 0x68u);
        if (next_ea != 0u && next_ea < 0xE0000000u)
            pnh_prefetch_t0(vmb + next_ea);
    }
    r9 = pnh_ld32(vmb, r9 + 0u);
    r11 = pnh_ld32(vmb, r9 + 0x14u);
    r0 = pnh_ld32(vmb, r11 + 0u);
    pnh_st64(vmb, r1 + 0x28u, r2);
    ctx->ctr = r0;
    r2 = pnh_ld32(vmb, r11 + 4u);
    ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[2] = r2; ctx->gpr[3] = r3;
    ctx->gpr[9] = r9; ctx->gpr[11] = r11; ctx->cr = cr;
    ps3_indirect_call(ctx); DRAIN_TRAMPOLINE(ctx);
    r1 = (uint32_t)ctx->gpr[1]; cr = ctx->cr;
    r2 = 0x0078BFC0u;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r31, 0);
    r0 = ppc_rlwinm(r29, 0, 24, 31);
    cr = (cr & ~0xF0u) | (pnh_cr_s32((int32_t)r0, 0) << 4);
    if (r31 != 0u) goto loc_0021B178;
    r0 = pnh_ld8(vmb, r1 + 0x70u);
    r31 = 1;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if (r0 != 0u) goto loc_0021B178;
    r31 = pnh_ld8(vmb, r1 + 0x71u);
loc_0021B178:
    if ((cr & 0x20u) == 0u) goto loc_0021B108;
    r9 = pnh_ld32(vmb, r1 + 0x74u);
    ctx->gpr[4] = (uint64_t)(int64_t)(int32_t)r27;
    r29 = pnh_ld8(vmb, r1 + 0x70u);
    ctx->gpr[5] = r1 + 0x70u;
    ctx->gpr[6] = r1 + 0x71u;
    r11 = pnh_ld32(vmb, r9 + 0u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r11, 0);
    {
        const uint32_t node = r11;
        r9 = node;
        r11 = node + 0x68u;
        r3 = r9;
        pnh_st32(vmb, r1 + 0x74u, r11);
        if (node != 0u) goto loc_0021B134;
    }
loc_0021B1AC:
    r3 = r24;
    r27 = r25;
    ctx->lr = 0x0021B1B8u;
    ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[2] = r2; ctx->gpr[3] = r3;
    ctx->gpr[11] = r11; ctx->gpr[24] = r24; ctx->gpr[25] = r25; ctx->gpr[26] = r26;
    ctx->gpr[27] = r27; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[30] = r30;
    ctx->gpr[31] = r31; ctx->cr = cr;
    func_004ACCB8(ctx);
    r1 = (uint32_t)ctx->gpr[1]; cr = ctx->cr;
    r0 = pnh_ld32(vmb, r28 + 0x1A4u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 1);
    pnh_st8(vmb, r28 + 0x1B0u, (uint8_t)r29);
    if (r0 == 1u) goto loc_0021B22C;
loc_0021B1CC:
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r31, 0);
    if (r31 == 0u) goto loc_0021B220;
loc_0021B1D4:
    r26 = (uint32_t)ctx->gpr[26];
    r0 = pnh_ld32(vmb, r26 + 0u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if (r0 != 0u) goto loc_0021B1E8;
    r27 = (uint32_t)ctx->gpr[27];
    r3 = r27;
    ctx->lr = 0x0021B1E8u;
    ctx->gpr[3] = r3; ctx->cr = cr;
    func_0021AFC8(ctx);
    r1 = (uint32_t)ctx->gpr[1]; cr = ctx->cr;
loc_0021B1E8:
    {
        const uint64_t lr2 = pnh_ld64(vmb, r1 + 0xD0u);
        ctx->lr = lr2;
        ctx->gpr[0] = lr2;
    }
    ctx->gpr[1] = r1 + 0xC0u;
    ctx->gpr[24] = r24_0; ctx->gpr[25] = r25_0; ctx->gpr[26] = r26_0;
    ctx->gpr[27] = r27_0; ctx->gpr[28] = r28_0; ctx->gpr[29] = r29_0;
    ctx->gpr[30] = r30_0; ctx->gpr[31] = r31_0;
    ctx->cr = cr;
    return 1;
loc_0021B218:
    r27 = ppc_rlwinm(r27, 0, 0, 30);
    goto loc_0021B0E4;
loc_0021B220:
    r27 = (uint32_t)ctx->gpr[27];
    r3 = r27;
    ctx->lr = 0x0021B228u;
    ctx->gpr[3] = r3; ctx->cr = cr;
    func_00219908(ctx);
    r1 = (uint32_t)ctx->gpr[1]; cr = ctx->cr;
    goto loc_0021B1D4;
loc_0021B22C:
    r0 = 2u;
    pnh_st32(vmb, r28 + 0x1A4u, r0);
    goto loc_0021B1CC;
}

/* ===========================================================================
 * 7i. func_00207D10 -- sorted-insert scan over a 12-byte-stride array
 *     (Wave 63 profile 0.6% of main thread).  Float compares use the exact
 *     PPC unordered/LT/GT/EQ CR0 encoding.
 * =========================================================================*/
static inline uint32_t pnh_cr_f64(double a, double b) {
    return (a != a || b != b) ? 1u : (a < b) ? 8u : (a > b) ? 4u : 2u;
}
static inline int ppu_native_00207D10(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r4_0 = (uint32_t)ctx->gpr[4];
    const uint32_t r5_0 = (uint32_t)ctx->gpr[5];
    const uint32_t r6_0 = (uint32_t)ctx->gpr[6];
    const uint32_t r7_0 = (uint32_t)ctx->gpr[7];
    const uint64_t r17_0 = ctx->gpr[17], r18_0 = ctx->gpr[18], r19_0 = ctx->gpr[19], r20_0 = ctx->gpr[20];
    const uint64_t r21_0 = ctx->gpr[21], r22_0 = ctx->gpr[22], r23_0 = ctx->gpr[23], r24_0 = ctx->gpr[24];
    const uint64_t r25_0 = ctx->gpr[25], r26_0 = ctx->gpr[26], r27_0 = ctx->gpr[27], r28_0 = ctx->gpr[28];
    const uint64_t r29_0 = ctx->gpr[29], r31_0 = ctx->gpr[31];
    const double f30_0 = ctx->fpr[30], f31_0 = ctx->fpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    pnh_st64(vmb, (uint32_t)r1_0 - 0x100u, r1_0);
    uint32_t r1 = (uint32_t)r1_0 - 0x100u;
    uint32_t r0 = 0, r3 = r3_0, r5 = r5_0, r6 = r6_0, r9 = (uint32_t)ctx->gpr[9], r10 = 0;
    uint64_t r11 = ctx->gpr[11];
    uint32_t r17 = r3_0, r18 = r5_0, r19 = 0, r20 = 0, r21 = 0, r22 = r6_0, r23 = r7_0, r24 = 0;
    uint32_t r25 = 0, r26 = 0, r27 = 0, r28 = 0, r29 = 0, r31 = r6_0 + 0xCu;
    double f30 = 0.0, f31 = 0.0;
    cr = (cr & ~0xFu) | pnh_cr_u32(r31, r7_0);
    {
        uint32_t u = pnh_ld32(vmb, r6_0 + 0x4u);
        float ff; memcpy(&ff, &u, 4); f30 = (double)ff;
    }
    if (!(r31 < r7_0)) goto loc_00207DB0;
    r20 = 0xAAAAAAABu;
    r19 = ppc_rlwinm(r4_0, 1, 0, 30);
    r24 = 0;
loc_00207D90:
    {
        const uint32_t next_ea = r31 + 0xCu;
        if (next_ea > r31 && next_ea < 0xE0000000u)
            pnh_prefetch_t0(vmb + next_ea);
        uint32_t u = pnh_ld32(vmb, r31 + 0x4u);
        float ff; memcpy(&ff, &u, 4); f31 = (double)ff;
    }
    cr = (cr & ~0xFu) | pnh_cr_f64(f31, f30);
    if (f31 < f30) goto loc_00207E00;
    f30 = f31;
loc_00207DA0:
    r31 = r31 + 0xCu;
    r24 = r24 + 0xCu;
    cr = (cr & ~0xFu) | pnh_cr_u32(r23, r31);
    if (r23 > r31) goto loc_00207D90;
loc_00207DB0:
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = r1 + 0x100u;
    ctx->gpr[9] = r9;
    ctx->gpr[17] = r17_0; ctx->gpr[18] = r18_0; ctx->gpr[19] = r19_0; ctx->gpr[20] = r20_0;
    ctx->gpr[21] = r21_0; ctx->gpr[22] = r22_0; ctx->gpr[23] = r23_0; ctx->gpr[24] = r24_0;
    ctx->gpr[25] = r25_0; ctx->gpr[26] = r26_0; ctx->gpr[27] = r27_0; ctx->gpr[28] = r28_0;
    ctx->gpr[29] = r29_0; ctx->gpr[31] = r31_0;
    ctx->fpr[30] = f30_0; ctx->fpr[31] = f31_0;
    ctx->cr = cr;
    return 1;
loc_00207E00:
    r28 = r22 + r24;
    r21 = pnh_ld8(vmb, r31 + 0x0u);
    r26 = 0xAAAAAAABu;
    r27 = r24;
    r29 = r28;
loc_00207E18:
    r10 = pnh_ld8(vmb, r29 + 0x0u);
    r9 = ppc_rlwinm(r21, 0, 24, 31);
    r28 = r28 - 12u;
    r0 = ppc_rlwinm(r10, 0, 24, 31);
    r3 = r17;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, (int32_t)r0);
    r6 = r18;
    if (r9 == r0) goto loc_00207E4C;
    r5 = pnh_ld32(vmb, r29 + 0x8u);
    ctx->gpr[4] = pnh_ld32(vmb, r31 + 0x8u);
    ctx->lr = 0x00207E44u;
    ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[5] = r5;
    ctx->gpr[6] = (uint64_t)(int64_t)(int32_t)r6;
    ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
    ctx->gpr[17] = r17; ctx->gpr[18] = r18; ctx->gpr[19] = r19; ctx->gpr[20] = r20;
    ctx->gpr[21] = r21; ctx->gpr[22] = r22; ctx->gpr[23] = r23; ctx->gpr[24] = r24;
    ctx->gpr[26] = r26; ctx->gpr[27] = r27; ctx->gpr[28] = r28; ctx->gpr[29] = r29;
    ctx->gpr[31] = r31; ctx->fpr[30] = f30; ctx->fpr[31] = f31; ctx->cr = cr;
    func_002078F8(ctx); DRAIN_TRAMPOLINE(ctx);
    r0 = (uint32_t)ctx->gpr[0]; r1 = (uint32_t)ctx->gpr[1]; r6 = (uint32_t)ctx->gpr[6];
    r17 = (uint32_t)ctx->gpr[17]; r18 = (uint32_t)ctx->gpr[18]; r19 = (uint32_t)ctx->gpr[19]; r20 = (uint32_t)ctx->gpr[20];
    r22 = (uint32_t)ctx->gpr[22]; r23 = (uint32_t)ctx->gpr[23]; r24 = (uint32_t)ctx->gpr[24];
    r26 = (uint32_t)ctx->gpr[26]; r27 = (uint32_t)ctx->gpr[27]; r28 = (uint32_t)ctx->gpr[28];
    r31 = (uint32_t)ctx->gpr[31]; f30 = ctx->fpr[30]; f31 = ctx->fpr[31]; cr = ctx->cr;
    r29 = (uint32_t)ctx->gpr[29];
    r10 = pnh_ld8(vmb, r29 + 0x0u);
    r21 = pnh_ld8(vmb, r31 + 0x0u);
loc_00207E4C:
    r11 = (uint32_t)ppc_sraw(&ctx->xer, (int32_t)r27, 2);
    r9 = ppc_rlwinm(r10, 0, 24, 31);
    r10 = pnh_ld32(vmb, r29 + 0x8u);
    cr = (cr & ~0xFu) | pnh_cr_u32(r22, r28);
    r9 = r19 + r9;
    r29 = r28;
    r9 = ppc_rlwinm(r9, 1, 0, 30);
    r27 = r27 - 12u;
    r9 = r9 + 0x70u;
    r11 = (uint64_t)((int64_t)(int32_t)r11 * (int64_t)(int32_t)r26);
    r9 = (uint32_t)(int64_t)(int32_t)r9;
    r11 = r11 + 1u;
    pnh_st16(vmb, r10 + r9, (uint16_t)r11);
    if (r22 > r28) goto loc_00207E90;
    {
        uint32_t u = pnh_ld32(vmb, r29 + 0x4u);
        float ff; memcpy(&ff, &u, 4);
        ctx->fpr[0] = (double)ff;
        const double f0 = ctx->fpr[0];
        cr = (cr & ~0xFu) | pnh_cr_f64(f0, f31);
        if (f0 > f31) goto loc_00207E18;
    }
loc_00207E90:
    r29 = r28 + 0xCu;
    r26 = pnh_ld32(vmb, r31 + 0x8u);
    r3 = r28 + 0x18u;
    {
        uint32_t u = pnh_ld32(vmb, r31 + 0x4u);
        float ff; memcpy(&ff, &u, 4); f31 = (double)ff;
    }
    r28 = r29;
    r25 = pnh_ld8(vmb, r31 + 0x2u);
    r5 = r31 - r29;
    r27 = pnh_ld8(vmb, r31 + 0x1u);
    r3 = r3;
    r5 = r5;
    ctx->gpr[4] = r28;
    r29 = r29 - r22;
    ctx->lr = 0x00207EC4u;
    ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[5] = r5; ctx->gpr[6] = r6;
    ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
    ctx->gpr[17] = r17; ctx->gpr[18] = r18; ctx->gpr[19] = r19; ctx->gpr[20] = r20;
    ctx->gpr[21] = r21; ctx->gpr[22] = r22; ctx->gpr[23] = r23; ctx->gpr[24] = r24;
    ctx->gpr[25] = r25; ctx->gpr[26] = r26; ctx->gpr[27] = r27; ctx->gpr[28] = r28;
    ctx->gpr[29] = r29; ctx->gpr[31] = r31; ctx->fpr[30] = f30; ctx->fpr[31] = f31; ctx->cr = cr;
    func_00448368(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r6 = (uint32_t)ctx->gpr[6]; r11 = (uint32_t)ctx->gpr[11];
    r17 = (uint32_t)ctx->gpr[17]; r18 = (uint32_t)ctx->gpr[18]; r19 = (uint32_t)ctx->gpr[19]; r20 = (uint32_t)ctx->gpr[20];
    r22 = (uint32_t)ctx->gpr[22]; r23 = (uint32_t)ctx->gpr[23]; r24 = (uint32_t)ctx->gpr[24];
    r26 = (uint32_t)ctx->gpr[26]; r27 = (uint32_t)ctx->gpr[27]; r28 = (uint32_t)ctx->gpr[28];
    r31 = (uint32_t)ctx->gpr[31]; f30 = ctx->fpr[30]; f31 = ctx->fpr[31]; cr = ctx->cr;
    r21 = (uint32_t)ctx->gpr[21];
    r9 = ppc_rlwinm(r21, 0, 24, 31);
    {
        uint32_t u; float ff = (float)f31; memcpy(&u, &ff, 4);
        pnh_st32(vmb, r28 + 0x4u, u);
    }
    r29 = (uint32_t)ctx->gpr[29];
    r29 = (uint32_t)ppc_sraw(&ctx->xer, (int32_t)r29, 2);
    r9 = r19 + r9;
    pnh_st8(vmb, r28 + 0x1u, (uint8_t)r27);
    r9 = ppc_rlwinm(r9, 1, 0, 30);
    r25 = (uint32_t)ctx->gpr[25];
    pnh_st8(vmb, r28 + 0x2u, (uint8_t)r25);
    r9 = r9 + 0x70u;
    pnh_st8(vmb, r28 + 0x0u, (uint8_t)r21);
    r9 = (uint32_t)(int64_t)(int32_t)r9;
    pnh_st32(vmb, r28 + 0x8u, r26);
    r29 = (uint32_t)((int64_t)(int32_t)r29 * (int64_t)(int32_t)r20);
    pnh_st16(vmb, r26 + r9, (uint16_t)r29);
    goto loc_00207DA0;
}

/* ===========================================================================
 * 7j. func_000B0880 -- list/queue insertion helper (Wave 63 profile 1.0% of
 *     main thread).  Mirrors the lifted body's exact register/call effects.
 * =========================================================================*/
static inline int ppu_native_000B0880(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r4_0 = (uint32_t)ctx->gpr[4];
    const uint32_t r5_0 = (uint32_t)ctx->gpr[5];
    const uint32_t r6_0 = (uint32_t)ctx->gpr[6];
    const uint64_t r20_0 = ctx->gpr[20], r21_0 = ctx->gpr[21], r22_0 = ctx->gpr[22], r23_0 = ctx->gpr[23];
    const uint64_t r24_0 = ctx->gpr[24], r25_0 = ctx->gpr[25], r26_0 = ctx->gpr[26], r27_0 = ctx->gpr[27];
    const uint64_t r28_0 = ctx->gpr[28], r29_0 = ctx->gpr[29], r30_0 = ctx->gpr[30], r31_0 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    pnh_st64(vmb, (uint32_t)r1_0 - 0xF0u, r1_0);
    uint32_t r1 = (uint32_t)r1_0 - 0xF0u;
    uint32_t r0 = 0, r3 = r3_0, r4 = r4_0, r5 = r5_0, r7 = 0, r8 = (uint32_t)ctx->gpr[8], r9 = 0, r10 = 0, r11 = 0;
    uint32_t r20 = 0, r21 = r6_0, r22 = 0, r23 = r3_0, r24 = 0, r25 = 0, r26 = 0, r27 = 0, r28 = 0, r29 = 0, r30 = 0, r31 = 0;
    pnh_st64(vmb, r1 + 0x100u, lr64);
    r9 = r1 + 0x78u;
    r0 = r3_0 + 0x24u;
    r11 = pnh_ld32(vmb, r4_0 + 0u);
    pnh_st64(vmb, r1 + 0xB0u, r24_0);
    pnh_st64(vmb, r1 + 0xB8u, r25_0);
    r24 = r0;
    r10 = pnh_ld32(vmb, r4_0 + 4u);
    r25 = r9;
    r0 = pnh_ld32(vmb, r5_0 + 0u);
    r9 = pnh_ld32(vmb, r5_0 + 4u);
    pnh_st64(vmb, r1 + 0xA0u, r22_0);
    pnh_st64(vmb, r1 + 0xA8u, r23_0);
    pnh_st64(vmb, r1 + 0xC0u, r26_0);
    pnh_st64(vmb, r1 + 0xE0u, r30_0);
    r26 = r4_0;
    r30 = pnh_ld32(vmb, (uint32_t)ctx->gpr[2] + 0xFFFF8168u);
    r22 = r3_0; r23 = r3_0;
    r4 = r25; r3 = r24;
    pnh_st64(vmb, r1 + 0x90u, r20_0);
    pnh_st64(vmb, r1 + 0x98u, r21_0);
    pnh_st64(vmb, r1 + 0xC8u, r27_0);
    pnh_st64(vmb, r1 + 0xE8u, r31_0);
    pnh_st64(vmb, r1 + 0xD0u, r28_0);
    pnh_st64(vmb, r1 + 0xD8u, r29_0);
    r27 = r5_0;
    pnh_st32(vmb, r1 + 0x78u, r0);
    pnh_st32(vmb, r1 + 0x7Cu, r9);
    pnh_st32(vmb, r1 + 0x80u, r11);
    pnh_st32(vmb, r1 + 0x84u, r10);
    r21 = r6_0;
    ctx->lr = 0x000B0910u;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[9] = r9; ctx->gpr[10] = r10;
    ctx->gpr[11] = r11; ctx->gpr[30] = r30;
    func_004841F0(ctx);
    r8 = (uint32_t)ctx->gpr[8]; cr = ctx->cr;
    r3 = (uint32_t)ctx->gpr[3];
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    r31 = r3;
    r20 = r26;
    if (r3 == 0u) goto loc_000B09E0;
    r0 = pnh_ld32(vmb, r3 + 0u);
    pnh_st32(vmb, r1 + 0x70u, r0);
loc_000B092C:
    r1 = (uint32_t)ctx->gpr[1];
    r9 = pnh_ld32(vmb, r1 + 0x70u);
    r7 = pnh_ld32(vmb, r9 + 0x50u);
    r0 = pnh_ld32(vmb, r7 + 4u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 7);
    if (r0 <= 7) goto loc_000B097C;
    r4 = r23 + 0x34u;
    r3 = 0x40u;
    ctx->lr = 0x000B0950u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[7] = r7; ctx->cr = cr;
    func_00362410(ctx);
    cr = ctx->cr;
    r1 = (uint32_t)ctx->gpr[1];
    r8 = pnh_ld32(vmb, r1 + 0x70u);
    r10 = 0;
    r3 = (uint32_t)ctx->gpr[3];
    r7 = r3;
    pnh_st32(vmb, r3 + 0x30u, r10);
    r11 = pnh_ld32(vmb, r8 + 0x50u);
    r0 = r3 + 0x10u;
    pnh_st32(vmb, r7 + 4u, r10);
    pnh_st32(vmb, r7 + 0u, r0);
    pnh_st32(vmb, r11 + 0x30u, r3);
    pnh_st32(vmb, r8 + 0x50u, r3);
loc_000B097C:
    r11 = pnh_ld32(vmb, r7 + 4u);
    r0 = pnh_ld32(vmb, r7 + 0u);
    r9 = ppc_rlwinm(r11, 2, 0, 29);
    r10 = pnh_ld32(vmb, r21 + 0u);
    r11 = r11 + 1u;
    r9 = r9 + r0;
    r9 = r9;
    pnh_st32(vmb, r7 + 4u, r11);
    pnh_st32(vmb, r9 + 0u, r10);
    {
        const uint64_t lr2 = pnh_ld64(vmb, r1 + 0x100u);
        ctx->lr = lr2;
        ctx->gpr[0] = lr2;
    }
    ctx->gpr[1] = r1 + 0xF0u;
    ctx->gpr[7] = r7; ctx->gpr[8] = r8; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
    ctx->gpr[20] = r20_0; ctx->gpr[21] = r21_0; ctx->gpr[22] = r22_0; ctx->gpr[23] = r23_0;
    ctx->gpr[24] = r24_0; ctx->gpr[25] = r25_0; ctx->gpr[26] = r26_0; ctx->gpr[27] = r27_0;
    ctx->gpr[28] = r28_0; ctx->gpr[29] = r29_0; ctx->gpr[30] = r30_0; ctx->gpr[31] = r31_0;
    ctx->cr = cr;
    return 1;
loc_000B09E0:
    r3 = 0x60u;
    ctx->lr = 0x000B09E8u;
    ctx->gpr[3] = r3; ctx->gpr[20] = r20; ctx->gpr[21] = r21; ctx->gpr[22] = r22; ctx->gpr[23] = r23;
    ctx->gpr[24] = r24; ctx->gpr[25] = r25; ctx->gpr[26] = r26; ctx->gpr[27] = r27; ctx->gpr[31] = r31;
    ctx->cr = cr;
    func_003624D0(ctx);
    r21 = (uint32_t)ctx->gpr[21]; r23 = (uint32_t)ctx->gpr[23]; cr = ctx->cr;
    r27 = (uint32_t)ctx->gpr[27];
    r11 = pnh_ld32(vmb, r27 + 0u);
    r3 = (uint32_t)ctx->gpr[3];
    r7 = r3;
    r29 = r3 + 0x10u;
    pnh_st32(vmb, r3 + 0u, r11);
    r11 = r7;
    r0 = pnh_ld32(vmb, r27 + 4u);
    r10 = r29;
    r28 = r3;
    r8 = r29 + 0x10u;
    r3 = r10;
    r31 = (uint32_t)ctx->gpr[31];
    pnh_st32(vmb, r11 + 8u, r31);
    r11 = r11 + 8u;
    pnh_st32(vmb, r11 + 4u, r31);
    pnh_st32(vmb, r7 + 4u, r0);
    pnh_st32(vmb, r10 + 4u, r31);
    pnh_st32(vmb, r10 + 0u, r8);
    r1 = (uint32_t)ctx->gpr[1];
    pnh_st32(vmb, r1 + 0x70u, r7);
    ctx->lr = 0x000B0A30u;
    ctx->gpr[3] = r3; ctx->gpr[7] = r7; ctx->gpr[8] = r8; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
    ctx->gpr[28] = r28; ctx->gpr[29] = r29;
    func_004841C0(ctx);
    r8 = (uint32_t)ctx->gpr[8]; cr = ctx->cr;
    r25 = (uint32_t)ctx->gpr[25];
    r4 = r25;
    r5 = r1 + 0x70u;
    r24 = (uint32_t)ctx->gpr[24];
    r3 = r24;
    pnh_st32(vmb, r28 + 0x40u, r31);
    pnh_st32(vmb, r28 + 0x50u, r29);
    ctx->lr = 0x000B0A4Cu;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5;
    func_00485168(ctx);
    r8 = (uint32_t)ctx->gpr[8]; r21 = (uint32_t)ctx->gpr[21]; r23 = (uint32_t)ctx->gpr[23]; cr = ctx->cr;
    r22 = (uint32_t)ctx->gpr[22];
    r0 = r22 + 0x14u;
    r28 = r0;
    r26 = (uint32_t)ctx->gpr[26];
    r4 = r26;
    r3 = r28;
    ctx->lr = 0x000B0A64u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4;
    func_00484308(ctx);
    r8 = (uint32_t)ctx->gpr[8]; cr = ctx->cr;
    r3 = (uint32_t)ctx->gpr[3];
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    r31 = r3;
    if (r3 == 0u) goto loc_000B0AA0;
    r0 = pnh_ld32(vmb, r3 + 0u);
    r1 = (uint32_t)ctx->gpr[1];
    pnh_st32(vmb, r1 + 0x74u, r0);
loc_000B0A7C:
    r1 = (uint32_t)ctx->gpr[1];
    r3 = pnh_ld32(vmb, r1 + 0x74u);
    r4 = 8;
    r30 = (uint32_t)ctx->gpr[30];
    ctx->gpr[6] = pnh_ld32(vmb, r30 + 0xFFFF8034u);
    r3 = r3 + 8u;
    r5 = pnh_ld32(vmb, r1 + 0x70u);
    ctx->lr = 0x000B0A98u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[28] = r28; ctx->gpr[31] = r31; ctx->cr = cr;
    func_00484568(ctx);
    r8 = (uint32_t)ctx->gpr[8]; cr = ctx->cr;
    goto loc_000B092C;
loc_000B0AA0:
    r3 = 0x10u;
    ctx->lr = 0x000B0AA8u;
    ctx->gpr[3] = r3; ctx->gpr[28] = r28; ctx->gpr[31] = r31; ctx->cr = cr;
    func_003624D0(ctx);
    r8 = (uint32_t)ctx->gpr[8]; r21 = (uint32_t)ctx->gpr[21]; r23 = (uint32_t)ctx->gpr[23]; cr = ctx->cr;
    r26 = (uint32_t)ctx->gpr[26];
    r9 = pnh_ld32(vmb, r26 + 0u);
    r22 = (uint32_t)ctx->gpr[22];
    r0 = pnh_ld8(vmb, r22 + 0x58u);
    r3 = (uint32_t)ctx->gpr[3];
    pnh_st32(vmb, r3 + 0u, r9);
    r9 = r3;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    r0 = pnh_ld32(vmb, r26 + 4u);
    r1 = (uint32_t)ctx->gpr[1];
    pnh_st32(vmb, r1 + 0x74u, r3);
    pnh_st32(vmb, r3 + 4u, r0);
    r31 = (uint32_t)ctx->gpr[31];
    pnh_st32(vmb, r9 + 8u, r31);
    r9 = r9 + 8u;
    pnh_st32(vmb, r9 + 4u, r31);
    if (r0 == 0u) goto loc_000B0B0C;
    r3 = r22 + 4u;
    r30 = (uint32_t)ctx->gpr[30];
    r5 = pnh_ld32(vmb, r30 + 0xFFFF8030u);
    r31 = r1 + 0x74u;
    r4 = r31;
    ctx->lr = 0x000B0AF0u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[31] = r31; ctx->cr = cr;
    func_00485588(ctx);
    r8 = (uint32_t)ctx->gpr[8]; r21 = (uint32_t)ctx->gpr[21]; cr = ctx->cr;
loc_000B0AF4:
    r28 = (uint32_t)ctx->gpr[28];
    r3 = r28;
    r20 = (uint32_t)ctx->gpr[20];
    r4 = r20;
    r5 = r31;
    ctx->lr = 0x000B0B04u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5;
    func_00484EE0(ctx);
    r8 = (uint32_t)ctx->gpr[8]; r21 = (uint32_t)ctx->gpr[21]; r23 = (uint32_t)ctx->gpr[23]; cr = ctx->cr;
    goto loc_000B0A7C;
loc_000B0B0C:
    r29 = r22 + 4u;
    r31 = r1 + 0x74u;
    r3 = r29;
    r4 = pnh_ld32(vmb, r29 + 4u);
    r4 = r4 + 1u;
    ctx->lr = 0x000B0B28u;
    ctx->gpr[3] = r3; ctx->gpr[4] = (uint64_t)(int64_t)(int32_t)r4; ctx->gpr[29] = r29; ctx->gpr[31] = r31; ctx->cr = cr;
    func_00485400(ctx);
    r8 = (uint32_t)ctx->gpr[8]; r21 = (uint32_t)ctx->gpr[21]; r23 = (uint32_t)ctx->gpr[23]; cr = ctx->cr;
    r11 = pnh_ld32(vmb, r29 + 4u);
    r0 = pnh_ld32(vmb, r29 + 0u);
    r9 = ppc_rlwinm(r11, 2, 0, 29);
    r11 = r11 + 1u;
    r9 = r9 + r0;
    r1 = (uint32_t)ctx->gpr[1];
    r0 = pnh_ld32(vmb, r1 + 0x74u);
    pnh_st32(vmb, r29 + 4u, r11);
    r9 = r9;
    pnh_st32(vmb, r9 + 0u, r0);
    goto loc_000B0AF4;
}

/* ===========================================================================
 * 7k. func_0025E418 -- command packet emitter with float/vector math
 *     (Wave 64 profile 1.1% of main thread).  Uses the preamble's exact
 *     single-precision FP helpers and raw big-endian vector stores.
 * =========================================================================*/
static inline int ppu_native_0025E418(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint64_t r27_0 = ctx->gpr[27], r28_0 = ctx->gpr[28], r29_0 = ctx->gpr[29];
    const uint64_t r30_0 = ctx->gpr[30], r31_0 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    pnh_st64(vmb, (uint32_t)r1_0 - 0x110u, r1_0);
    uint32_t r1 = (uint32_t)r1_0 - 0x110u;
    pnh_stvx16(vmb, (r1 + 0xD0u) & ~0xFu, ctx->vr[31].b);
    pnh_st64(vmb, r1 + 0x100u, r30_0);
    pnh_st64(vmb, r1 + 0x120u, lr64);
    pnh_st64(vmb, r1 + 0x108u, r31_0);
    pnh_st64(vmb, r1 + 0xE8u, r27_0);
    pnh_st64(vmb, r1 + 0xF0u, r28_0);
    pnh_st64(vmb, r1 + 0xF8u, r29_0);
    uint64_t r0_64 = lr64;
    uint32_t r0 = 0, r3 = r3_0, r4 = 0, r5 = 0, r9 = 0, r11 = 0, g10 = 0;
    uint32_t r27 = 0, r28 = 0, r29 = 0, r30 = 0, r31 = r3_0;
    double f0 = 0, f8 = 0, f9 = 0, f10 = 0, f11 = 0, f12 = 0, f13 = 0;
    r9 = r3_0 + 0x24u;
    r3 = r9;
    r9 = pnh_ld32(vmb, r9 + 0u);
    r30 = pnh_ld32(vmb, (uint32_t)ctx->gpr[2] + 0xFFFF83D4u);
    r11 = pnh_ld32(vmb, r30 + 0xFFFF8114u);
    r11 = pnh_ld32(vmb, r11 + 0x2020u);
    cr = (cr & ~0xFu) | pnh_cr_u32(r9, r11);
    if (r9 < r11) goto loc_0025E470;
    r0_64 = (uint64_t)r11 + 0x690000u;
    cr = (cr & ~0xFu) | pnh_cr_u32((uint32_t)r0_64, r9);
    if ((uint32_t)r0_64 > r9) goto loc_0025E678;
loc_0025E470:
    r3 = pnh_ld32(vmb, r31 + 0x14u);
    ctx->lr = 0x0025E478u;
    ctx->gpr[0] = r0_64; ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[11] = r11;
    ctx->gpr[30] = r30; ctx->gpr[31] = r31; ctx->cr = cr;
    func_003A7968(ctx); DRAIN_TRAMPOLINE(ctx);
    r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r30 = (uint32_t)ctx->gpr[30];
    r27 = pnh_ld32(vmb, r30 + 0xFFFF8028u);
    r3 = (uint32_t)ctx->gpr[3];
    r28 = r3;
    r4 = r28;
    r29 = pnh_ld32(vmb, r27 + 0u);
    r3 = r29;
    ctx->lr = 0x0025E494u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[27] = r27; ctx->gpr[28] = r28; ctx->gpr[29] = r29;
    func_0041AA70(ctx); DRAIN_TRAMPOLINE(ctx);
    r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r29 = (uint32_t)ctx->gpr[29]; r3 = r29;
    r28 = (uint32_t)ctx->gpr[28]; r4 = r28;
    ctx->lr = 0x0025E4A4u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4;
    func_0041A950(ctx); DRAIN_TRAMPOLINE(ctx);
    cr = ctx->cr;
    r31 = (uint32_t)ctx->gpr[31];
    r9 = pnh_ld32(vmb, r31 + 0x40u);
    r0 = pnh_ld32(vmb, r31 + 0x44u);
    r11 = pnh_ld32(vmb, r31 + 0x1Cu);
    g10 = 0x30000000u;
    r9 = r9 + r0;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0x2F);
    if ((int32_t)r9 <= 0x2F) g10 = ppc_rlwinm(r9, 24, 0, 7);
    ctx->gpr[10] = g10;
    r9 = r11;
    r27 = (uint32_t)ctx->gpr[27];
    r3 = pnh_ld32(vmb, r27 + 0u);
    r4 = r9;
    r0 = pnh_ld32(vmb, r9 + 0x8u);
    r0 = ppc_rlwinm(r0, 0, 8, 31);
    r0 = r0 | g10;
    pnh_st32(vmb, r9 + 0x8u, r0);
    ctx->lr = 0x0025E4E8u;
    ctx->gpr[0] = r0; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[9] = r9; ctx->gpr[11] = r11; ctx->cr = cr;
    func_0041B030(ctx); DRAIN_TRAMPOLINE(ctx);
    r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r31 = (uint32_t)ctx->gpr[31];
    r0 = pnh_ld32(vmb, r31 + 0x308u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    r9 = 0;
    pnh_st8(vmb, r31 + 0x28u, 0u);
    if ((int32_t)r0 < 0) goto loc_0025E584;
    r1 = (uint32_t)ctx->gpr[1];
    r3 = r1 + 0x90u;
    ctx->lr = 0x0025E508u;
    ctx->gpr[3] = r3; ctx->cr = cr;
    func_00196ED0(ctx);
    r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    {
        uint32_t u; float ff;
        u = pnh_ld32(vmb, r1 + 0x90u); memcpy(&ff, &u, 4); f11 = (double)ff;
        u = pnh_ld32(vmb, r1 + 0x94u); memcpy(&ff, &u, 4); f0 = (double)ff;
        u = pnh_ld32(vmb, r1 + 0x98u); memcpy(&ff, &u, 4); f12 = (double)ff;
        u = pnh_ld32(vmb, r1 + 0x9Cu); memcpy(&ff, &u, 4); f13 = (double)ff;
    }
    f10 = ppu_fp_single(ppu_fadd_f(f12, f11));
    f9 = ppu_fp_single(ppu_fadd_f(f13, f0));
    r30 = (uint32_t)ctx->gpr[30];
    { uint32_t u = pnh_ld32(vmb, r30 + 0xFFFF81D8u); float ff; memcpy(&ff, &u, 4); f8 = (double)ff; }
    f12 = ppu_fp_single(ppu_fsub_f(f12, f11));
    { uint32_t u = pnh_ld32(vmb, r30 + 0xFFFF81D0u); float ff; memcpy(&ff, &u, 4); f11 = (double)ff; }
    f13 = ppu_fp_single(ppu_fsub_f(f13, f0));
    { uint32_t u = pnh_ld32(vmb, r30 + 0xFFFF810Cu); float ff; memcpy(&ff, &u, 4); f0 = (double)ff; }
    r9 = 0xA0;
    r4 = pnh_ld32(vmb, r31 + 0x308u);
    r5 = r1 + 0xA0u;
    r27 = (uint32_t)ctx->gpr[27];
    r3 = pnh_ld32(vmb, r27 + 0u);
    r5 = ppc_rlwinm(r5, 0, 0, 27);
    f10 = ppu_fp_single(ppu_fmul_f(f10, f11));
    f9 = ppu_fp_single(ppu_fmadd_core_f(f9, f8, f0, 0, 0));
    f12 = ppu_fp_single(ppu_fmul_f(f12, f11));
    f13 = ppu_fp_single(ppu_fmul_f(f13, f8));
    { uint32_t u; float ff = (float)f10; memcpy(&u, &ff, 4); pnh_st32(vmb, r1 + 0xB8u, u); }
    { uint32_t u; float ff = (float)f9; memcpy(&u, &ff, 4); pnh_st32(vmb, r1 + 0xBCu, u); }
    { uint32_t u; float ff = (float)f12; memcpy(&u, &ff, 4); pnh_st32(vmb, r1 + 0xB0u, u); }
    { uint32_t u; float ff = (float)f13; memcpy(&u, &ff, 4); pnh_st32(vmb, r1 + 0xB4u, u); }
    memcpy(ctx->vr[0].b, vmb + ((r1 + 0xB0u) & ~0xFu), 16);
    pnh_stvx16(vmb, (r1 + 0xA0u) & ~0xFu, ctx->vr[0].b);
    ctx->lr = 0x0025E580u;
    ctx->gpr[0] = 0xB0u; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[9] = r9;
    ctx->fpr[0] = f0; ctx->fpr[8] = f8; ctx->fpr[9] = f9; ctx->fpr[10] = f10; ctx->fpr[11] = f11; ctx->fpr[12] = f12; ctx->fpr[13] = f13;
    func_0041AD20(ctx); DRAIN_TRAMPOLINE(ctx);
    r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
loc_0025E584:
    r31 = (uint32_t)ctx->gpr[31];
    r0 = pnh_ld32(vmb, r31 + 0x30Cu);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((int32_t)r0 < 0) goto loc_0025E64C;
    r1 = (uint32_t)ctx->gpr[1];
    r3 = r1 + 0x90u;
    r29 = r1 + 0xC0u;
    ctx->lr = 0x0025E59Cu;
    ctx->gpr[3] = r3; ctx->cr = cr;
    func_00196ED0(ctx);
    r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    {
        uint32_t u; float ff;
        u = pnh_ld32(vmb, r1 + 0x90u); memcpy(&ff, &u, 4); f13 = (double)ff;
        u = pnh_ld32(vmb, r1 + 0x94u); memcpy(&ff, &u, 4); f0 = (double)ff;
        u = pnh_ld32(vmb, r1 + 0x98u); memcpy(&ff, &u, 4); f10 = (double)ff;
        u = pnh_ld32(vmb, r1 + 0x9Cu); memcpy(&ff, &u, 4); f11 = (double)ff;
    }
    f9 = ppu_fp_single(ppu_fsub_f(f10, f13));
    f8 = ppu_fp_single(ppu_fsub_f(f11, f0));
    r30 = (uint32_t)ctx->gpr[30];
    { uint32_t u = pnh_ld32(vmb, r30 + 0xFFFF81D8u); float ff; memcpy(&ff, &u, 4); f12 = (double)ff; }
    f10 = ppu_fp_single(ppu_fadd_f(f10, f13));
    { uint32_t u = pnh_ld32(vmb, r30 + 0xFFFF81D0u); float ff; memcpy(&ff, &u, 4); f13 = (double)ff; }
    f11 = ppu_fp_single(ppu_fadd_f(f11, f0));
    { uint32_t u = pnh_ld32(vmb, r30 + 0xFFFF810Cu); float ff; memcpy(&ff, &u, 4); f0 = (double)ff; }
    r4 = pnh_ld32(vmb, r31 + 0x30Cu);
    r28 = 0xC0;
    { uint32_t u; float ff = (float)f13; memcpy(&u, &ff, 4); pnh_st32(vmb, r1 + 0x88u, u); }
    { uint32_t u; float ff = (float)f13; memcpy(&u, &ff, 4); pnh_st32(vmb, r1 + 0x8Cu, u); }
    r27 = (uint32_t)ctx->gpr[27];
    r3 = pnh_ld32(vmb, r27 + 0u);
    r5 = r29;
    { uint32_t u; float ff = (float)f13; memcpy(&u, &ff, 4); pnh_st32(vmb, r1 + 0x7Cu, u); }
    { uint32_t u; float ff = (float)f13; memcpy(&u, &ff, 4); pnh_st32(vmb, r1 + 0x78u, u); }
    f9 = ppu_fp_single(ppu_fmul_f(f9, f13));
    f8 = ppu_fp_single(ppu_fmul_f(f8, f12));
    f10 = ppu_fp_single(ppu_fmul_f(f10, f13));
    f11 = ppu_fp_single(ppu_fmadd_core_f(f11, f12, f0, 0, 0));
    { uint32_t u; float ff = (float)f9; memcpy(&u, &ff, 4); pnh_st32(vmb, r1 + 0x80u, u); }
    { uint32_t u; float ff = (float)f8; memcpy(&u, &ff, 4); pnh_st32(vmb, r1 + 0x84u, u); }
    memcpy(ctx->vr[0].b, vmb + ((r1 + 0x80u) & ~0xFu), 16);
    { uint32_t u; float ff = (float)f10; memcpy(&u, &ff, 4); pnh_st32(vmb, r1 + 0x70u, u); }
    { uint32_t u; float ff = (float)f11; memcpy(&u, &ff, 4); pnh_st32(vmb, r1 + 0x74u, u); }
    pnh_stvx16(vmb, (r1 + 0xC0u) & ~0xFu, ctx->vr[0].b);
    memcpy(ctx->vr[31].b, vmb + ((r1 + 0x70u) & ~0xFu), 16);
    ctx->lr = 0x0025E62Cu;
    ctx->gpr[0] = 0x70u; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[28] = r28; ctx->gpr[29] = r29;
    ctx->fpr[0] = f0; ctx->fpr[8] = f8; ctx->fpr[9] = f9; ctx->fpr[10] = f10; ctx->fpr[11] = f11; ctx->fpr[12] = f12; ctx->fpr[13] = f13;
    func_0041AD20(ctx); DRAIN_TRAMPOLINE(ctx);
    r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r31 = (uint32_t)ctx->gpr[31];
    r4 = pnh_ld32(vmb, r31 + 0x310u);
    r27 = (uint32_t)ctx->gpr[27];
    r3 = pnh_ld32(vmb, r27 + 0u);
    r29 = (uint32_t)ctx->gpr[29];
    r5 = r29;
    r1 = (uint32_t)ctx->gpr[1];
    r28 = (uint32_t)ctx->gpr[28];
    pnh_stvx16(vmb, (r1 + r28) & ~0xFu, ctx->vr[31].b);
    ctx->lr = 0x0025E648u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5;
    func_0041AD20(ctx); DRAIN_TRAMPOLINE(ctx);
    r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
loc_0025E64C:
    r1 = (uint32_t)ctx->gpr[1];
    memcpy(ctx->vr[31].b, vmb + ((r1 + 0xD0u) & ~0xFu), 16);
    {
        const uint64_t lr2 = pnh_ld64(vmb, r1 + 0x120u);
        ctx->lr = lr2;
        ctx->gpr[0] = lr2;
    }
    ctx->gpr[1] = r1 + 0x110u;
    ctx->gpr[9] = r9;
    ctx->gpr[27] = r27_0; ctx->gpr[28] = r28_0; ctx->gpr[29] = r29_0; ctx->gpr[30] = r30_0; ctx->gpr[31] = r31_0;
    ctx->cr = cr;
    return 1;
loc_0025E678:
    ctx->lr = 0x0025E67Cu;
    ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[11] = r11; ctx->cr = cr;
    func_0032D528(ctx);
    r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r0 = 0;
    r0_64 = 0;
    pnh_st8(vmb, r31 + 0x28u, 0u);
    goto loc_0025E470;
}

/* ===========================================================================
 * 7l. func_003F2EA0 -- list/array capacity check with 12 helper calls
 *     (Wave 64 profile 0.7% of main thread).
 * =========================================================================*/
static inline int ppu_native_003F2EA0(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r4_0 = (uint32_t)ctx->gpr[4];
    const uint32_t r5_0 = (uint32_t)ctx->gpr[5];
    const uint32_t r6_0 = (uint32_t)ctx->gpr[6];
    const uint32_t r7_0 = (uint32_t)ctx->gpr[7];
    const uint32_t r8_0 = (uint32_t)ctx->gpr[8];
    const uint32_t r9_0 = (uint32_t)ctx->gpr[9];
    const uint64_t r19_0 = ctx->gpr[19], r20_0 = ctx->gpr[20], r21_0 = ctx->gpr[21], r22_0 = ctx->gpr[22];
    const uint64_t r23_0 = ctx->gpr[23], r24_0 = ctx->gpr[24], r25_0 = ctx->gpr[25], r26_0 = ctx->gpr[26];
    const uint64_t r27_0 = ctx->gpr[27], r28_0 = ctx->gpr[28], r29_0 = ctx->gpr[29], r31_0 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    pnh_st64(vmb, (uint32_t)r1_0 - 0xE0u, r1_0);
    uint32_t r1 = (uint32_t)r1_0 - 0xE0u;
    uint32_t r0 = 0, r3 = r3_0, r4 = r4_0, r5 = r5_0, r6 = r6_0, r7 = r7_0, r8 = r8_0, r9 = r9_0, r10 = 0, r11 = 0;
    uint32_t r19 = 0, r20 = r9_0, r21 = r7_0, r22 = 0, r23 = r3_0, r24 = r5_0, r25 = r8_0, r26 = r6_0, r27 = r4_0, r28 = 0, r29 = 0, r31 = r3_0;
    const uint32_t g10 = ppc_rlwinm(r6_0, 3, 0, 28);
    ctx->gpr[10] = g10;
    r11 = pnh_ld32(vmb, r3_0 + 0x20u);
    r11 = r11 + 8u;
    r0 = pnh_ld32(vmb, r3_0 + 0x2Cu);
    r4 = g10 + r11;
    cr = (cr & ~0xFu) | pnh_cr_u32(r0, r4);
    r28 = pnh_ld32(vmb, r3_0 + 0x24u);
    r29 = pnh_ld32(vmb, r3_0 + 0x30u);
    r20 = r9_0;
    if (r0 < r4) goto loc_003F2FD8;
loc_003F2F20:
    r22 = ppc_rlwinm(r27, 1, 0, 30);
    r0 = pnh_ld32(vmb, r31 + 0x34u);
    r9 = r28 + r22;
    r9 = r9 - r29;
    r4 = r9 + 2u;
    cr = (cr & ~0xFu) | pnh_cr_u32(r0, r4);
    if (r0 < r4) goto loc_003F3128;
loc_003F2F3C:
    r28 = r27;
    r26 = r26;
    r27 = r24;
    r29 = r21;
    r24 = r25;
    r25 = r20;
    r3 = r23; r4 = r28; r5 = r27; r6 = r26; r7 = r29; r8 = r24; r9 = r25;
    ctx->lr = 0x003F2F74u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[6] = r6; ctx->gpr[7] = r7; ctx->gpr[8] = r8; ctx->gpr[9] = r9; ctx->cr = cr;
    func_003F0900(ctx);
    r4 = (uint32_t)ctx->gpr[4]; r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11];
    r3 = (uint32_t)ctx->gpr[3] & 0xFFu;
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if (r3 != 0u) goto loc_003F2FF8;
loc_003F2F80:
    r9 = pnh_ld32(vmb, r31 + 0x78u);
    r3 = 1;
    r9 = ppc_rlwinm(r9, 0, 1, 31);
    r9 = r9 + 1u;
    pnh_st32(vmb, r31 + 0x78u, r9);
loc_003F2F94:
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = r1 + 0xE0u;
    ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)r3;
    ctx->gpr[4] = r4; ctx->gpr[9] = r9; ctx->gpr[11] = r11;
    ctx->gpr[19] = r19_0; ctx->gpr[20] = r20_0; ctx->gpr[21] = r21_0; ctx->gpr[22] = r22_0;
    ctx->gpr[23] = r23_0; ctx->gpr[24] = r24_0; ctx->gpr[25] = r25_0; ctx->gpr[26] = r26_0;
    ctx->gpr[27] = r27_0; ctx->gpr[28] = r28_0; ctx->gpr[29] = r29_0; ctx->gpr[31] = r31_0;
    ctx->cr = cr;
    return 1;
loc_003F2FD8:
    ctx->lr = 0x003F2FE0u;
    ctx->gpr[1] = r1; ctx->gpr[4] = r4; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[31] = r31; ctx->cr = cr;
    func_003F0660(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r4 = (uint32_t)ctx->gpr[4]; r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11];
    r3 = (uint32_t)ctx->gpr[3] & 0xFFu;
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if (r3 != 0u) goto loc_003F2F20;
loc_003F2FEC:
    r3 = 0;
    goto loc_003F2F94;
loc_003F2FF8:
    r3 = r23;
    ctx->lr = 0x003F3000u;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3;
    ctx->gpr[20] = r20; ctx->gpr[21] = r21; ctx->gpr[22] = r22; ctx->gpr[23] = r23;
    ctx->gpr[24] = r24; ctx->gpr[25] = r25; ctx->gpr[26] = r26; ctx->gpr[27] = r27;
    ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[31] = r31; ctx->cr = cr;
    func_003F2E58(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r4 = (uint32_t)ctx->gpr[4]; r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11];
    r3 = (uint32_t)ctx->gpr[3] & 0xFFu;
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if (r3 == 0u) goto loc_003F2FEC;
    r31 = (uint32_t)ctx->gpr[31];
    r9 = pnh_ld32(vmb, r31 + 0x24u);
    r0 = pnh_ld32(vmb, r31 + 0x30u);
    r22 = (uint32_t)ctx->gpr[22];
    r9 = r22 + r9;
    r11 = pnh_ld32(vmb, r31 + 0x34u);
    r9 = r9 - r0;
    r4 = r9 + 2u;
    cr = (cr & ~0xFu) | pnh_cr_u32(r11, r4);
    if (r11 < r4) goto loc_003F3188;
loc_003F302C:
    r21 = (uint32_t)ctx->gpr[21];
    r19 = ppc_rlwinm(r21, 1, 0, 30);
    r9 = pnh_ld32(vmb, r31 + 0x54u);
    r0 = pnh_ld32(vmb, r31 + 0x60u);
    r9 = r19 + r9;
    r11 = pnh_ld32(vmb, r31 + 0x64u);
    r21 = pnh_ld32(vmb, r31 + 0x50u);
    r9 = r9 - r0;
    r4 = r9 + 2u;
    cr = (cr & ~0xFu) | pnh_cr_u32(r11, r4);
    if (r11 < r4) goto loc_003F3168;
loc_003F3054:
    r20 = (uint32_t)ctx->gpr[20];
    r20 = ppc_rlwinm(r20, 3, 0, 28);
    r9 = pnh_ld32(vmb, r31 + 0x5Cu);
    r0 = r21 + 8u;
    r0 = r20 + r0;
    cr = (cr & ~0xFu) | pnh_cr_u32(r9, r0);
    if (r9 < r0) goto loc_003F3148;
loc_003F306C:
    r28 = (uint32_t)ctx->gpr[28]; r4 = r28;
    r27 = (uint32_t)ctx->gpr[27]; r5 = r27;
    r26 = (uint32_t)ctx->gpr[26]; r6 = r26;
    r29 = (uint32_t)ctx->gpr[29]; r7 = r29;
    r24 = (uint32_t)ctx->gpr[24]; r8 = r24;
    r25 = (uint32_t)ctx->gpr[25]; r9 = r25;
    r23 = (uint32_t)ctx->gpr[23]; r3 = r23;
    ctx->lr = 0x003F308Cu;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[6] = r6; ctx->gpr[7] = r7; ctx->gpr[8] = r8; ctx->gpr[9] = r9; ctx->cr = cr;
    func_003F0900(ctx);
    r4 = (uint32_t)ctx->gpr[4]; r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11];
    r3 = (uint32_t)ctx->gpr[3] & 0xFFu;
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if (r3 == 0u) goto loc_003F2F80;
    r3 = r23;
    ctx->lr = 0x003F30A0u;
    ctx->gpr[3] = r3; ctx->gpr[19] = r19; ctx->gpr[20] = r20; ctx->gpr[21] = r21; ctx->cr = cr;
    func_003F2E58(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r4 = (uint32_t)ctx->gpr[4]; r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11];
    r3 = (uint32_t)ctx->gpr[3] & 0xFFu;
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if (r3 == 0u) goto loc_003F2FEC;
    r31 = (uint32_t)ctx->gpr[31];
    r9 = pnh_ld32(vmb, r31 + 0x24u);
    r0 = pnh_ld32(vmb, r31 + 0x30u);
    r22 = (uint32_t)ctx->gpr[22];
    r9 = r22 + r9;
    r11 = pnh_ld32(vmb, r31 + 0x34u);
    r9 = r9 - r0;
    r4 = r9 + 2u;
    cr = (cr & ~0xFu) | pnh_cr_u32(r11, r4);
    if (r11 < r4) goto loc_003F31C8;
loc_003F30CC:
    r9 = pnh_ld32(vmb, r31 + 0x54u);
    r0 = pnh_ld32(vmb, r31 + 0x60u);
    r19 = (uint32_t)ctx->gpr[19];
    r9 = r19 + r9;
    r11 = pnh_ld32(vmb, r31 + 0x64u);
    r29 = pnh_ld32(vmb, r31 + 0x50u);
    r9 = r9 - r0;
    r4 = r9 + 2u;
    cr = (cr & ~0xFu) | pnh_cr_u32(r11, r4);
    if (r11 < r4) goto loc_003F31A8;
loc_003F30F0:
    r0 = r29 + 8u;
    r9 = pnh_ld32(vmb, r31 + 0x5Cu);
    r20 = (uint32_t)ctx->gpr[20];
    r0 = r20 + r0;
    cr = (cr & ~0xFu) | pnh_cr_u32(r9, r0);
    if (!(r9 < r0)) goto loc_003F2F80;
    r23 = (uint32_t)ctx->gpr[23]; r3 = r23;
    r4 = r0;
    ctx->lr = 0x003F3110u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[29] = r29; ctx->cr = cr;
    func_003F0148(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r4 = (uint32_t)ctx->gpr[4]; r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11];
    r3 = (uint32_t)ctx->gpr[3] & 0xFFu;
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if (r3 != 0u) goto loc_003F2F80;
    r3 = 0;
    goto loc_003F2F94;
loc_003F3128:
    r3 = r23;
    ctx->lr = 0x003F3134u;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[31] = r31; ctx->cr = cr;
    func_003F04A8(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r4 = (uint32_t)ctx->gpr[4]; r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11];
    r3 = (uint32_t)ctx->gpr[3] & 0xFFu;
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if (r3 != 0u) goto loc_003F2F3C;
    r3 = 0;
    goto loc_003F2F94;
loc_003F3148:
    r4 = r0;
    r23 = (uint32_t)ctx->gpr[23]; r3 = r23;
    ctx->lr = 0x003F3154u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->cr = cr;
    func_003F0148(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r4 = (uint32_t)ctx->gpr[4]; r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11];
    r3 = (uint32_t)ctx->gpr[3] & 0xFFu;
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if (r3 != 0u) goto loc_003F306C;
    r3 = 0;
    goto loc_003F2F94;
loc_003F3168:
    r23 = (uint32_t)ctx->gpr[23]; r3 = r23;
    ctx->lr = 0x003F3174u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->cr = cr;
    func_003F02F0(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r4 = (uint32_t)ctx->gpr[4]; r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11];
    r3 = (uint32_t)ctx->gpr[3] & 0xFFu;
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if (r3 != 0u) goto loc_003F3054;
    r3 = 0;
    goto loc_003F2F94;
loc_003F3188:
    r23 = (uint32_t)ctx->gpr[23]; r3 = r23;
    ctx->lr = 0x003F3194u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->cr = cr;
    func_003F04A8(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r4 = (uint32_t)ctx->gpr[4]; r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11];
    r3 = (uint32_t)ctx->gpr[3] & 0xFFu;
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if (r3 != 0u) goto loc_003F302C;
    r3 = 0;
    goto loc_003F2F94;
loc_003F31A8:
    r23 = (uint32_t)ctx->gpr[23]; r3 = r23;
    ctx->lr = 0x003F31B4u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[29] = r29; ctx->cr = cr;
    func_003F02F0(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r4 = (uint32_t)ctx->gpr[4]; r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11];
    r3 = (uint32_t)ctx->gpr[3] & 0xFFu;
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if (r3 != 0u) goto loc_003F30F0;
    r3 = 0;
    goto loc_003F2F94;
loc_003F31C8:
    r23 = (uint32_t)ctx->gpr[23]; r3 = r23;
    ctx->lr = 0x003F31D4u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->cr = cr;
    func_003F04A8(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r4 = (uint32_t)ctx->gpr[4]; r9 = (uint32_t)ctx->gpr[9]; r11 = (uint32_t)ctx->gpr[11];
    r3 = (uint32_t)ctx->gpr[3] & 0xFFu;
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if (r3 != 0u) goto loc_003F30CC;
    r3 = 0;
    goto loc_003F2F94;
}

/* ===========================================================================
 * 7m. func_002CF5C8 -- command-buffer packet builder (Wave 66 profile #1
 *     remaining main-thread hotspot, 4.4% of main thread; 527 lifted lines,
 *     18 helper calls, 3 counted loops).  Native version keeps the hot
 *     register state in C++ locals, uses the exact PPC CR/XER encodings and
 *     mirrors every call's register/stack side effects bit-for-bit.
 * =========================================================================*/
static inline int ppu_native_002CF5C8(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r4_0 = (uint32_t)ctx->gpr[4];
    const uint32_t r5_0 = (uint32_t)ctx->gpr[5];
    const uint32_t r6_0 = (uint32_t)ctx->gpr[6];
    const uint32_t r7_0 = (uint32_t)ctx->gpr[7];
    const uint32_t r8_0 = (uint32_t)ctx->gpr[8];
    const uint32_t r10_0 = (uint32_t)ctx->gpr[10];
    const uint32_t r11_0 = (uint32_t)ctx->gpr[11];
    const uint64_t r14_0 = ctx->gpr[14], r15_0 = ctx->gpr[15], r16_0 = ctx->gpr[16];
    const uint64_t r17_0 = ctx->gpr[17], r18_0 = ctx->gpr[18], r19_0 = ctx->gpr[19];
    const uint64_t r20_0 = ctx->gpr[20], r21_0 = ctx->gpr[21], r22_0 = ctx->gpr[22];
    const uint64_t r23_0 = ctx->gpr[23], r24_0 = ctx->gpr[24], r25_0 = ctx->gpr[25];
    const uint64_t r26_0 = ctx->gpr[26], r27_0 = ctx->gpr[27], r28_0 = ctx->gpr[28];
    const uint64_t r29_0 = ctx->gpr[29], r30_0 = ctx->gpr[30], r31_0 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint32_t xer = ctx->xer;
    const uint32_t cr_orig = cr;
    uint32_t r1 = (uint32_t)r1_0 - 0x180u;
    pnh_st64(vmb, (uint32_t)r1_0 - 0x180u, r1_0);
    pnh_st64(vmb, r1 + 0x118u, r19_0);
    pnh_st64(vmb, r1 + 0xF8u, r15_0);
    pnh_st64(vmb, r1 + 0x100u, r16_0);
    pnh_st64(vmb, r1 + 0x110u, r18_0);
    pnh_st64(vmb, r1 + 0x138u, r23_0);
    pnh_st64(vmb, r1 + 0x158u, r27_0);
    pnh_st64(vmb, r1 + 0x160u, r28_0);
    pnh_st64(vmb, r1 + 0x168u, r29_0);
    pnh_st64(vmb, r1 + 0x170u, r30_0);
    pnh_st64(vmb, r1 + 0xF0u, r14_0);
    pnh_st64(vmb, r1 + 0x108u, r17_0);
    pnh_st64(vmb, r1 + 0x120u, r20_0);
    pnh_st64(vmb, r1 + 0x128u, r21_0);
    pnh_st64(vmb, r1 + 0x130u, r22_0);
    pnh_st64(vmb, r1 + 0x140u, r24_0);
    pnh_st64(vmb, r1 + 0x148u, r25_0);
    pnh_st64(vmb, r1 + 0x150u, r26_0);
    pnh_st64(vmb, r1 + 0x178u, r31_0);
    uint32_t r0 = 0, r3 = r3_0, r4 = r4_0, r6 = r6_0, r7 = r7_0, r8 = r8_0;
    uint64_t ctr_l = 0;
    uint64_t r5 = r5_0;
    uint32_t r9 = 0, r10 = r10_0, r11 = r11_0, r12 = cr_orig;
    uint32_t r14 = 0, r15 = r4_0, r16 = r8_0, r17 = 0, r18 = r4_0, r19 = r4_0 + 0x24u;
    uint32_t r20 = 0, r21 = 0, r22 = 0, r23 = r3_0, r24 = 0, r25 = 0, r26 = 0;
    uint32_t r27 = r5_0, r28 = r7_0, r29 = r6_0, r30 = 0, r31 = 0;
    r30 = pnh_ld32(vmb, (uint32_t)ctx->gpr[2] + 0xFFFF8468u);
    pnh_st32(vmb, r1 + 0x188u, r12);
    pnh_st64(vmb, r1 + 0x190u, lr64);
    r9 = pnh_ld32(vmb, r19 + 0x24u);
    r0 = pnh_ld32(vmb, r19 + 0x28u);
    r9 = r9 - 1u;
    cr = (cr & ~0xFu) | pnh_cr_u32(r0, r9);
    if ((cr & 8u) == 0u) goto loc_002CF65C;

loc_002CF6D8:
    r0 = r1 + 0xB0u;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r6, 0);
    pnh_st64(vmb, r1 + 0xE0u, (uint64_t)r0);
    r9 = r0;
    r0 = 0x10u;
    memset(ctx->vr[0].b, 0, 16);
    pnh_stvx16(vmb, r9, ctx->vr[0].b);
    pnh_stvx16(vmb, r9 + r0, ctx->vr[0].b);
    if ((cr & 4u) == 0u) goto loc_002CFC94;
    r9 = (uint32_t)(int32_t)r7;
    r11 = r6 - 1u;
    r10 = r9 + 0x108u;
    r8 = r9 + 8u;
    r11 = r11 + 1u;
    r9 = r9 + 0x88u;
    r6 = 0;
    r22 = 0;
    ctr_l = r11;
    ctx->ctr = ctr_l;
    r4 = 0x40000u;
    r5 = r1 + 0x70u;
    r3 = 0;
    goto loc_002CF75C;

loc_002CF740:
    r9 = (uint32_t)(int32_t)r10;
    r9 = r5 + r9;
    pnh_st8(vmb, r9 + 0x44u, (uint8_t)r3);
loc_002CF74C:
    r0 = r10 + 1u;
    pnh_st32(vmb, r1 + 0xB0u, r0);
loc_002CF754:
    r7 = r7 + 0xCu;
    ctr_l = ctr_l - 1u;
    if (ctr_l == 0u) { ctx->ctr = 0u; goto loc_002CF804; }
loc_002CF75C:
    r11 = (uint32_t)r7;
    r9 = r11 + 0x188u;
    r10 = pnh_ld32(vmb, r11 + 8u);
    r0 = ppc_rlwinm(r10, 0, 31, 31);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_002CF794;
    r9 = pnh_ld32(vmb, r11 + 0u);
    r22 = r22 + r9;
    cr = (cr & ~0xFu) | pnh_cr_u32(r22, r4);
    if ((cr & 4u) != 0u) { ctx->ctr = ctr_l; goto loc_002CF65C; }
    r0 = r9 + 0x3FFFu;
    r0 = ppc_rlwinm(r0, 18, 14, 31);
    r6 = r6 + r0;
loc_002CF794:
    r0 = ppc_rlwinm(r10, 0, 30, 30);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_002CF754;
    r9 = (uint32_t)r7;
    r0 = pnh_ld32(vmb, r9 + 4u);
    r8 = pnh_ld32(vmb, r9 + 0u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_002CF754;
    r10 = pnh_ld32(vmb, r1 + 0xB0u);
    cr = (cr & ~0xFu) | pnh_cr_u32(r10, 2u);
    if ((cr & 4u) != 0u) { ctx->ctr = ctr_l; goto loc_002CF65C; }
    r9 = ppc_rlwinm(r10, 2, 0, 29);
    r9 = (uint32_t)(int32_t)r9;
    r9 = r5 + r9;
    pnh_st32(vmb, r9 + 0x48u, r0);
    r0 = pnh_ld32(vmb, r11 + 8u);
    r0 = ppc_rlwinm(r0, 0, 31, 31);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) == 0u) goto loc_002CF740;
    r9 = r8 + 0xFu;
    r11 = (uint32_t)(int32_t)r10;
    r9 = ppc_rlwinm(r9, 0, 0, 27);
    r11 = r5 + r11;
    r9 = r9 + 0x3FFu;
    r9 = (uint32_t)ppc_sraw(&xer, (int32_t)r9, 0xA);
    {
    uint32_t ca = (xer >> 29) & 1u;
    uint32_t result = r9 + ca;
    xer = (xer & ~(1u << 29)) | ((result < r9) ? (1u << 29) : 0u);
    r9 = result;
    }
    pnh_st8(vmb, r11 + 0x44u, (uint8_t)r9);
    goto loc_002CF74C;

loc_002CF804:
    r9 = ppc_rlwinm(r6, 3, 0, 28);
    r26 = pnh_ld32(vmb, r30 + 0xFFFF8000u);
    r4 = 0x80u;
    r9 = r9 + 0xFu;
    r5 = r26 + 8u;
    r20 = ppc_rlwinm(r9, 0, 0, 27);
    r31 = 0;
    r3 = ppc_rlwinm(r20, 0, 0, 27);
    ctx->lr = 0x002CF828u;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5;
    ctx->gpr[6] = r6; ctx->gpr[7] = r7; ctx->gpr[8] = r8; ctx->gpr[10] = r10;
    ctx->cr = cr; ctx->xer = xer;
    func_00362480(ctx);
    r6 = (uint32_t)ctx->gpr[6]; r10 = (uint32_t)ctx->gpr[10]; cr = ctx->cr; xer = ctx->xer;
    r4 = 0;
    r3 = (uint32_t)ctx->gpr[3]; r7 = r3;
    r21 = r3;

loc_002CF838:
    r0 = r28 + r4;
    r11 = r0;
    r9 = pnh_ld32(vmb, r11 + 8u);
    r9 = ppc_rlwinm(r9, 0, 31, 31);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0);
    if ((cr & 2u) != 0u) goto loc_002CF8C0;
    r5 = pnh_ld32(vmb, r11 + 0u);
    r0 = pnh_ld32(vmb, r11 + 4u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r5, 0);
    if ((cr & 4u) == 0u) goto loc_002CF8C0;
    r9 = (uint32_t)(int32_t)r7;
    r11 = (uint32_t)ppc_rldicl(r5, 50, 46);
    r10 = r9 + 0x104u;
    r8 = r9 + 4u;
    r9 = r9 + 0x84u;
    r11 = r11 + 1u;
    r6 = r0;
    r0 = 0x4000u;
    ctr_l = r11;
    ctx->ctr = ctr_l;
loc_002CF890:
    r11 = (uint32_t)r7;
    ctr_l = ctr_l - 1u;
    if (ctr_l == 0u) { ctx->ctr = 0u; goto loc_002CFC44; }
    r5 = r5 - 16384u;
    r9 = r11 + 0x184u;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r5, 0);
    pnh_st32(vmb, r11 + 4u, r6);
    pnh_st32(vmb, r11 + 0u, r0);
    r6 = r6 + 0x4000u;
    r7 = r7 + 8u;
    if ((cr & 4u) != 0u) goto loc_002CF890;
    ctx->ctr = ctr_l;
loc_002CF8C0:
    r31 = r31 + 1u;
    r4 = r4 + 0xCu;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r29, (int32_t)r31);
    if ((cr & 2u) == 0u) goto loc_002CF838;
    r8 = r21 + r20;
    cr = (cr & ~0xFu) | pnh_cr_u32(r8, r7);
    if ((cr & 4u) == 0u) goto loc_002CF920;
    r9 = (uint32_t)(int32_t)r7;
    r0 = 0;
    r11 = r9 + 0x104u;
    r10 = r9 + 4u;
    r9 = r9 + 0x84u;
loc_002CF900:
    r9 = (uint32_t)r7;
    r7 = r7 + 8u;
    r11 = r9 + 0x184u;
    cr = (cr & ~0xFu) | pnh_cr_u32(r8, r7);
    pnh_st32(vmb, r9 + 4u, r0);
    pnh_st32(vmb, r9 + 0u, r0);
    if ((cr & 4u) != 0u) goto loc_002CF900;

loc_002CF920:
    r0 = ppc_rlwinm(r27, 2, 0, 29);
    r9 = pnh_ld32(vmb, r30 + 0xFFFF8020u);
    r8 = 0;
    r0 = (uint32_t)(int32_t)r0;
    r31 = pnh_ld32(vmb, r9 + r0);
    r24 = r31;
    r7 = pnh_ld32(vmb, r24 + 0u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r7, 0);
    if ((cr & 2u) != 0u) goto loc_002CF978;
    r9 = r7 - 1u;
    r10 = pnh_ld32(vmb, r24 + 4u);
    r11 = 0;
    r9 = r9 + 1u;
    ctr_l = r9;
    ctx->ctr = ctr_l;
loc_002CF960:
    r9 = r10 + r11;
    r11 = r11 + 0xCu;
    r9 = (uint32_t)r9;
    r0 = pnh_ld32(vmb, r9 + 4u);
    r8 = r8 + r0;
    ctr_l = ctr_l - 1u;
    if (ctr_l != 0u) goto loc_002CF960;
    ctx->ctr = 0u;

loc_002CF978:
    r0 = ~(r16 | r16);
    r1 = (uint32_t)ctx->gpr[1];
    r25 = r1 + 0x90u;
    r11 = (uint32_t)ppc_sraw(&xer, (int32_t)r0, 0x1F);
    r5 = r26 + 8u;
    r9 = r11 ^ r0;
    r4 = 0x80u;
    r9 = r11 - r9;
    r28 = r25;
    r14 = ppc_rlwinm(r9, 1, 31, 31);
    r29 = r14 + r7;
    r29 = r29 + 5u;
    r29 = r29 + r8;
    r29 = ppc_rlwinm(r29, 3, 0, 27);
    r29 = r29 + 0x20u;
    r29 = r29;
    r3 = r29;
    ctx->lr = 0x002CF9BCu;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[6] = r6;
    ctx->gpr[7] = r7; ctx->gpr[8] = r8; ctx->gpr[10] = r10; ctx->cr = cr; ctx->xer = xer;
    func_00362480(ctx);
    r6 = (uint32_t)ctx->gpr[6]; r7 = (uint32_t)ctx->gpr[7]; r8 = (uint32_t)ctx->gpr[8];
    r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr; xer = ctx->xer;
    r5 = r29;
    r3 = (uint32_t)ctx->gpr[3]; r4 = r3;
    r3 = r28;
    ctx->lr = 0x002CF9D0u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5;
    func_0041C640(ctx);
    r4 = (uint32_t)ctx->gpr[4]; r5 = (uint32_t)ctx->gpr[5]; r6 = (uint32_t)ctx->gpr[6];
    r7 = (uint32_t)ctx->gpr[7]; r8 = (uint32_t)ctx->gpr[8]; r10 = (uint32_t)ctx->gpr[10];
    r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r3 = r28;
    ctx->lr = 0x002CF9DCu;
    ctx->gpr[3] = r3;
    func_0041C688(ctx);
    r8 = (uint32_t)ctx->gpr[8]; r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r0 = r31 + 8u;
    r17 = r0;
    r3 = r17;
    ctx->lr = 0x002CF9F0u;
    ctx->gpr[3] = r3;
    func_00420118(ctx);
    r8 = (uint32_t)ctx->gpr[8]; r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r4 = pnh_ld32(vmb, r24 + 0u);
    r3 = (uint32_t)ctx->gpr[3]; r31 = r3;
    r5 = 1;
    r3 = r28;
    r6 = 0x10u;
    r7 = r31;
    ctx->lr = 0x002CFA10u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[6] = r6; ctx->gpr[7] = r7;
    func_0041C6B0(ctx);
    r8 = (uint32_t)ctx->gpr[8]; r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r4 = pnh_ld32(vmb, r24 + 0u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r4, 0);
    if ((cr & 2u) != 0u) goto loc_002CFA80;
    r31 = r31 + 0x10u;
    r27 = 0;
    r26 = 0;
loc_002CFA30:
    r29 = pnh_ld32(vmb, r24 + 4u);
    r4 = r27;
    r6 = r31;
    r29 = r26 + r29;
    r3 = r25;
    r29 = r29;
    r27 = r27 + 1u;
    r26 = r26 + 0xCu;
    r28 = pnh_ld32(vmb, r29 + 8u);
    r5 = pnh_ld32(vmb, r29 + 0u);
    r28 = ppc_rlwinm(r28, 22, 10, 31);
    r7 = (uint32_t)ppc_rldicl(r28, 0, 42);
    ctx->lr = 0x002CFA64u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[6] = r6; ctx->gpr[7] = r7; ctx->cr = cr;
    func_0041C6B0(ctx);
    r8 = (uint32_t)ctx->gpr[8]; r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r0 = pnh_ld32(vmb, r29 + 0u);
    r4 = pnh_ld32(vmb, r24 + 0u);
    r28 = (uint32_t)((int64_t)(int32_t)r28 * (int64_t)(int32_t)r0);
    cr = (cr & ~0xFu) | pnh_cr_u32(r4, r27);
    r31 = r31 + r28;
    if ((cr & 4u) != 0u) goto loc_002CFA30;

loc_002CFA80:
    r4 = r4;
    r6 = r17;
    r3 = r25;
    r5 = 0;
    r7 = 2;
    ctx->lr = 0x002CFA98u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[6] = r6; ctx->gpr[7] = r7;
    func_0041C978(ctx);
    r5 = (uint32_t)ctx->gpr[5]; r7 = (uint32_t)ctx->gpr[7]; r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11];
    r9 = pnh_ld32(vmb, r24 + 0u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0);
    if ((cr & 2u) != 0u) goto loc_002CFB5C;
    r27 = 0;
    r26 = 0;
    cr = (cr & ~(0xFu << 12)) | (pnh_cr_s32((int32_t)r22, 0) << 12);
loc_002CFAB8:
    r0 = pnh_ld32(vmb, r24 + 4u);
    r0 = r26 + r0;
    r31 = r0;
    r9 = pnh_ld32(vmb, r31 + 4u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0);
    if ((cr & 2u) != 0u) goto loc_002CFB48;
    r29 = 0;
    r28 = r27;
    goto loc_002CFAF8;
loc_002CFAE0:
    ctx->lr = 0x002CFAE4u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[6] = r6;
    ctx->gpr[7] = r7; ctx->gpr[8] = r8; ctx->cr = cr;
    func_0041C800(ctx);
    r5 = (uint32_t)ctx->gpr[5]; r6 = (uint32_t)ctx->gpr[6]; r7 = (uint32_t)ctx->gpr[7];
    r8 = (uint32_t)ctx->gpr[8]; r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r29 = r29 + 1u;
    r0 = pnh_ld32(vmb, r31 + 4u);
    cr = (cr & ~0xFu) | pnh_cr_u32(r0, r29);
    if ((cr & 4u) == 0u) goto loc_002CFB48;
loc_002CFAF8:
    r0 = r27 | r29;
    r5 = r29;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    r3 = r25;
    r4 = r28;
    r6 = 0;
    r7 = 0;
    r8 = 0;
    if ((cr & (2u << 12)) != 0u) goto loc_002CFAE0;
    r9 = 0;
    if ((cr & 2u) == 0u) goto loc_002CFAE0;
    r6 = r21;
    r7 = r20;
    r29 = r29 + 1u;
    ctx->lr = 0x002CFB34u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[6] = r6;
    ctx->gpr[7] = r7; ctx->gpr[8] = r8; ctx->gpr[9] = r9; ctx->cr = cr;
    func_0041C728(ctx);
    r5 = (uint32_t)ctx->gpr[5]; r6 = (uint32_t)ctx->gpr[6]; r7 = (uint32_t)ctx->gpr[7];
    r8 = (uint32_t)ctx->gpr[8]; r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r0 = pnh_ld32(vmb, r31 + 4u);
    cr = (cr & ~0xFu) | pnh_cr_u32(r0, r29);
    if ((cr & 4u) != 0u) goto loc_002CFAF8;
loc_002CFB48:
    r27 = r27 + 1u;
    r9 = pnh_ld32(vmb, r24 + 0u);
    r26 = r26 + 0xCu;
    cr = (cr & ~0xFu) | pnh_cr_u32(r9, r27);
    if ((cr & 4u) != 0u) goto loc_002CFAB8;

loc_002CFB5C:
    r0 = r9 + 1u;
    r4 = 1;
    r28 = r25;
    r4 = (r0 & 0x20u) ? 0u : (r4 << (r0 & 0x1Fu));
    r3 = r28;
    r4 = r4 - 1u;
    r31 = r18;
    r4 = r4;
    ctx->lr = 0x002CFB80u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->cr = cr;
    func_0041C858(ctx);
    r5 = (uint32_t)ctx->gpr[5]; r7 = (uint32_t)ctx->gpr[7]; r8 = (uint32_t)ctx->gpr[8];
    r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r14, 0);
    if ((cr & 2u) == 0u) goto loc_002CFC58;
loc_002CFB8C:
    r4 = pnh_ld32(vmb, r24 + 0u);
    r5 = 0;
    r3 = r28;
    ctx->lr = 0x002CFB9Cu;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->cr = cr;
    func_0041C8E0(ctx);
    r7 = (uint32_t)ctx->gpr[7]; r8 = (uint32_t)ctx->gpr[8]; r10 = (uint32_t)ctx->gpr[10];
    r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r5 = 0x20u;
    r3 = r28;
    r1 = (uint32_t)ctx->gpr[1];
    r4 = r1 + 0xB0u;
    ctx->lr = 0x002CFBB0u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5;
    func_0041C928(ctx);
    r5 = (uint32_t)ctx->gpr[5]; r7 = (uint32_t)ctx->gpr[7]; r8 = (uint32_t)ctx->gpr[8];
    r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r4 = r28;
    r3 = r1 + 0xD0u;
    ctx->lr = 0x002CFBC0u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4;
    func_0041C888(ctx);
    r7 = (uint32_t)ctx->gpr[7]; r8 = (uint32_t)ctx->gpr[8]; r10 = (uint32_t)ctx->gpr[10];
    r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r0 = 0;
    r9 = 0;
    pnh_st16(vmb, r1 + 0x80u, 0u);
    r4 = r19;
    r0 = 0xFFFFFFFFu;
    r3 = r1 + 0xD8u;
    pnh_st32(vmb, r1 + 0x84u, r9);
    pnh_st32(vmb, r1 + 0x88u, r0);
    ctx->lr = 0x002CFBECu;
    r5 = pnh_ld64(vmb, r1 + 0xD0u);
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[9] = r9;
    func_0041F4D0(ctx);
    r4 = (uint32_t)ctx->gpr[4]; cr = ctx->cr;
    r1 = (uint32_t)ctx->gpr[1];
    {
    const uint64_t r0_64 = pnh_ld64(vmb, r1 + 0xD8u);
    r11 = r1 + 0x80u;
    r9 = (uint32_t)ppc_rldicl(r0_64, 16, 48);
    pnh_st32(vmb, r1 + 0x74u, (uint32_t)r0_64);
    pnh_st16(vmb, r1 + 0x70u, (uint16_t)r9);
    }
    r0 = pnh_ld32(vmb, r15 + 0x5Cu);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r16, -1);
    {
    const uint64_t r9_64 = pnh_ld64(vmb, r1 + 0x70u);
    pnh_st32(vmb, r1 + 0x78u, r0);
    pnh_st64(vmb, r11 + 0u, r9_64);
    }
    pnh_st32(vmb, r11 + 8u, r0);
    if ((cr & 2u) != 0u) goto loc_002CFC88;
loc_002CFC28:
    r1 = (uint32_t)ctx->gpr[1];
    r0 = pnh_ld32(vmb, r1 + 0x84u);
    r11 = pnh_ld32(vmb, r1 + 0x88u);
    r9 = pnh_ld16(vmb, r1 + 0x80u);
    pnh_st32(vmb, r23 + 4u, r0);
    pnh_st16(vmb, r23 + 0u, (uint16_t)r9);
    pnh_st32(vmb, r23 + 8u, r11);
    goto loc_002CF674;

loc_002CFC44:
    r9 = (uint32_t)r7;
    r7 = r7 + 8u;
    pnh_st32(vmb, r9 + 4u, r6);
    pnh_st32(vmb, r9 + 0u, r5);
    goto loc_002CF8C0;

loc_002CFC58:
    r29 = ppc_rlwinm(r16, 2, 0, 29);
    r3 = r28;
    r29 = r29 + 0x60u;
    r4 = r18 + r29;
    r29 = (uint32_t)(int32_t)r29;
    r4 = r4;
    ctx->lr = 0x002CFC74u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->cr = cr;
    func_0041C6F8(ctx);
    r6 = (uint32_t)ctx->gpr[6]; r7 = (uint32_t)ctx->gpr[7]; r8 = (uint32_t)ctx->gpr[8];
    r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r9 = ppu_atomic_add16((uint32_t)(r31 + r29), 1);
    goto loc_002CFB8C;

loc_002CFC88:
    r3 = r31;
    ctx->lr = 0x002CFC90u;
    ctx->gpr[3] = r3; ctx->gpr[11] = r11; 
    ctx->cr = cr;
    func_002CEFA0(ctx);
    r4 = (uint32_t)ctx->gpr[4]; r5 = ctx->gpr[5]; r6 = (uint32_t)ctx->gpr[6];
    r7 = (uint32_t)ctx->gpr[7]; r8 = (uint32_t)ctx->gpr[8]; r10 = (uint32_t)ctx->gpr[10];
    cr = ctx->cr; xer = ctx->xer;
    goto loc_002CFC28;

loc_002CFC94:
    r26 = pnh_ld32(vmb, r30 + 0xFFFF8000u);
    r4 = 0x80u;
    r3 = 0;
    r5 = r26 + 8u;
    r22 = 0;
    ctx->lr = 0x002CFCACu;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5;
    ctx->cr = cr;
    func_00362480(ctx);
    r6 = (uint32_t)ctx->gpr[6]; r10 = (uint32_t)ctx->gpr[10]; cr = ctx->cr; xer = ctx->xer;
    r20 = 0;
    r3 = (uint32_t)ctx->gpr[3]; r21 = r3;
    goto loc_002CF920;

loc_002CF65C:
    r0 = 0;
    r9 = 0;
    pnh_st16(vmb, r23 + 0u, 0u);
    r0 = 0xFFFFFFFFu;
    pnh_st32(vmb, r23 + 4u, r9);
    pnh_st32(vmb, r23 + 8u, r0);

loc_002CF674:
    {
    const uint64_t lr2 = pnh_ld64(vmb, r1 + 0x190u);
    r12 = pnh_ld32(vmb, r1 + 0x188u);
    ctx->lr = lr2;
    ctx->gpr[0] = lr2;
    cr = (cr & 0xFFFF0FFFu) | (r12 & 0x0000F000u);
    }
    ctx->gpr[1] = r1_0;
    ctx->gpr[3] = r23;
    ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[6] = r6; ctx->gpr[7] = r7;
    ctx->gpr[8] = r8; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
    ctx->gpr[12] = r12;
    ctx->cr = cr;
    ctx->xer = xer;
    return 1;
}

/* ===========================================================================
 * 7n. func_00362680 -- aligned ring-buffer append + callback dispatch
 *     (Wave 66 profile 0.6% of main thread; 145 lifted lines, 2 calls, 1 loop).
 *     Native version keeps the 64-bit alignment math exact and mirrors the
 *     lifted register/stack side effects bit-for-bit.
 * =========================================================================*/
static inline int ppu_native_00362680(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint64_t r4_0 = ctx->gpr[4];
    const uint64_t r5_0 = ctx->gpr[5];
    const uint64_t r20_0 = ctx->gpr[20], r21_0 = ctx->gpr[21], r22_0 = ctx->gpr[22];
    const uint64_t r23_0 = ctx->gpr[23], r24_0 = ctx->gpr[24], r25_0 = ctx->gpr[25];
    const uint64_t r26_0 = ctx->gpr[26], r27_0 = ctx->gpr[27], r28_0 = ctx->gpr[28];
    const uint64_t r29_0 = ctx->gpr[29], r30_0 = ctx->gpr[30], r31_0 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint32_t r1 = (uint32_t)r1_0 - 0xE0u;
    pnh_st64(vmb, (uint32_t)r1_0 - 0xE0u, r1_0);
    pnh_st64(vmb, r1 + 0xD0u, r30_0);
    pnh_st64(vmb, r1 + 0xC0u, r28_0);
    pnh_st64(vmb, r1 + 0x80u, r20_0);
    pnh_st64(vmb, r1 + 0x88u, r21_0);
    pnh_st64(vmb, r1 + 0x90u, r22_0);
    pnh_st64(vmb, r1 + 0x98u, r23_0);
    pnh_st64(vmb, r1 + 0xA0u, r24_0);
    pnh_st64(vmb, r1 + 0xA8u, r25_0);
    pnh_st64(vmb, r1 + 0xB0u, r26_0);
    pnh_st64(vmb, r1 + 0xB8u, r27_0);
    pnh_st64(vmb, r1 + 0xC8u, r29_0);
    pnh_st64(vmb, r1 + 0xD8u, r31_0);
    uint32_t r30 = pnh_ld32(vmb, (uint32_t)ctx->gpr[2] + 0xFFFF8548u);
    uint32_t r28 = r3_0 + 0xCu;
    pnh_st64(vmb, r1 + 0xF0u, lr64);
    uint64_t r26 = r5_0;
    uint32_t r20 = pnh_ld32(vmb, r30 + 0xFFFF8020u);
    uint32_t r27 = r3_0;
    uint64_t r10 = pnh_ld32(vmb, r3_0 + 0x1Cu);
    uint64_t r22 = r4_0, r23 = r4_0;
    uint64_t r24 = 0ull - r5_0;
    uint32_t r25 = r28;
    uint32_t r21 = r1 + 0x74u;
    uint64_t r0 = 0, r3 = r3_0, r9 = 0, r29 = 0;
    uint64_t r4 = r4_0;
    uint32_t r11 = 0, r31 = 0;
    goto loc_0036272C;

loc_003626F0:
    r0 = pnh_ld32(vmb, r28 + 0u);
    r31 = (uint32_t)(r9 + r0);
    r11 = r31;
    r9 = pnh_ld32(vmb, r11 + 8u);
    r0 = pnh_ld32(vmb, r11 + 4u);
    r9 = r26 + r9;
    r9 = r9 - 1u;
    r3 = r9 & r24;
    r10 = r3 + r22;
    cr = (cr & ~0xFu) | pnh_cr_u32((uint32_t)r0, (uint32_t)r10);
    if ((cr & 8u) == 0u) goto loc_003627D4;
loc_0036271C:
    r10 = pnh_ld32(vmb, r27 + 0x1Cu);
    r0 = r10 + 1u;
    r10 = r0;
    pnh_st32(vmb, r27 + 0x1Cu, (uint32_t)r0);
loc_0036272C:
    r11 = pnh_ld32(vmb, r28 + 4u);
    r9 = (uint64_t)ppc_rlwinm((uint32_t)r10, 4, 0, 27);
    r0 = (uint64_t)ppc_rlwinm((uint32_t)r10, 2, 0, 29);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r11, (int32_t)r10);
    r4 = (uint64_t)(int64_t)(int32_t)(r11 + 1u);
    r3 = r25;
    r9 = r9 - r0;
    r29 = r23;
    if ((cr & 4u) != 0u) goto loc_003626F0;
    r0 = pnh_ld32(vmb, r27 + 0x20u);
    cr = (cr & ~0xFu) | pnh_cr_u32((uint32_t)r23, (uint32_t)r0);
    if ((cr & 8u) == 0u) goto loc_00362764;
    r29 = r0;
loc_00362764:
    ctx->lr = 0x00362768u;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
    ctx->cr = cr;
    func_004D1D18(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r4 = ctx->gpr[4]; 
    cr = ctx->cr;
    r9 = pnh_ld32(vmb, r28 + 4u);
    r10 = pnh_ld32(vmb, r28 + 0u);
    r11 = ppc_rlwinm((uint32_t)r9, 2, 0, 29);
    r0 = ppc_rlwinm((uint32_t)r9, 4, 0, 27);
    r9 = r9 + 1u;
    r0 = r0 - r11;
    r3 = r21;
    r31 = (uint32_t)(r0 + r10);
    pnh_st32(vmb, r28 + 4u, (uint32_t)r9);
    pnh_st32(vmb, r1 + 0x70u, r20);
    pnh_st32(vmb, r1 + 0x74u, (uint32_t)r29);
    pnh_st32(vmb, r1 + 0x78u, (uint32_t)r26);
    ctx->lr = 0x003627A0u;
    ctx->gpr[0] = r0; ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11; 
    func_003622B8(ctx); DRAIN_TRAMPOLINE(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r4 = ctx->gpr[4]; 
    cr = ctx->cr;
    r11 = r31;
    r3 = (uint32_t)ctx->gpr[3]; r0 = r29 + r3;
    pnh_st32(vmb, r11 + 8u, (uint32_t)r3);
    r9 = r3;
    pnh_st32(vmb, r11 + 0u, (uint32_t)r3);
    r9 = r26 + r9;
    pnh_st32(vmb, r11 + 4u, (uint32_t)r0);
    r9 = r9 - 1u;
    r3 = r9 & r24;
    r10 = r3 + r22;
    cr = (cr & ~0xFu) | pnh_cr_u32((uint32_t)r0, (uint32_t)r10);
    if ((cr & 8u) != 0u) goto loc_0036271C;
loc_003627D4:
    {
    const uint64_t lr2 = pnh_ld64(vmb, r1 + 0xF0u);
    ctx->lr = lr2;
    ctx->gpr[0] = lr2;
    }
    ctx->gpr[1] = r1_0;
    ctx->gpr[3] = (uint32_t)r3;
    ctx->gpr[4] = r4;
    ctx->gpr[9] = r9;
    ctx->gpr[10] = r10;
    ctx->gpr[11] = r11;
    ctx->cr = cr;
    pnh_st32(vmb, r11 + 8u, (uint32_t)r10);
    return 1;
}

/* ===========================================================================
 * 7o. func_00260C10 -- per-frame light/object SIMD update + list walk
 *     (Wave 69 profile 1.9% of main thread; 368 lifted lines, 12 helper calls,
 *     1 indirect call, large SSE block).  None of the 12 callees touch vector
 *     registers, so the native version keeps v1/v2/v5..v13 in locals and
 *     eliminates 132 vector reloads per invocation; the 6 scalar ppu_vldf4/
 *     ppu_vstf4 multiply-add templates are emitted as direct SSE intrinsics.
 * =========================================================================*/
static inline int ppu_native_00260C10(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r5_0 = (uint32_t)ctx->gpr[5];
    const uint32_t r8_0 = (uint32_t)ctx->gpr[8];
    const uint32_t r10_0 = (uint32_t)ctx->gpr[10];
    const uint32_t r11_0 = (uint32_t)ctx->gpr[11];
    const uint64_t r15_0 = ctx->gpr[15], r16_0 = ctx->gpr[16], r17_0 = ctx->gpr[17];
    const uint64_t r18_0 = ctx->gpr[18], r19_0 = ctx->gpr[19], r20_0 = ctx->gpr[20];
    const uint64_t r21_0 = ctx->gpr[21], r22_0 = ctx->gpr[22], r23_0 = ctx->gpr[23];
    const uint64_t r24_0 = ctx->gpr[24], r25_0 = ctx->gpr[25], r26_0 = ctx->gpr[26];
    const uint64_t r27_0 = ctx->gpr[27], r28_0 = ctx->gpr[28], r29_0 = ctx->gpr[29];
    const uint64_t r30_0 = ctx->gpr[30], r31_0 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint32_t r1 = (uint32_t)r1_0 - 0x150u;
    pnh_st64(vmb, (uint32_t)r1_0 - 0x150u, r1_0);
    pnh_st64(vmb, r1 + 0x120u, r26_0);
    pnh_st64(vmb, r1 + 0x140u, r30_0);
    pnh_st64(vmb, r1 + 0x118u, r25_0);
    pnh_st64(vmb, r1 + 0x160u, lr64);
    pnh_st64(vmb, r1 + 0xC8u, r15_0);
    pnh_st64(vmb, r1 + 0xD0u, r16_0);
    pnh_st64(vmb, r1 + 0xD8u, r17_0);
    pnh_st64(vmb, r1 + 0xE0u, r18_0);
    pnh_st64(vmb, r1 + 0xE8u, r19_0);
    pnh_st64(vmb, r1 + 0xF0u, r20_0);
    pnh_st64(vmb, r1 + 0xF8u, r21_0);
    pnh_st64(vmb, r1 + 0x100u, r22_0);
    pnh_st64(vmb, r1 + 0x108u, r23_0);
    pnh_st64(vmb, r1 + 0x110u, r24_0);
    pnh_st64(vmb, r1 + 0x128u, r27_0);
    pnh_st64(vmb, r1 + 0x130u, r28_0);
    pnh_st64(vmb, r1 + 0x138u, r29_0);
    pnh_st64(vmb, r1 + 0x148u, r31_0);
    uint32_t r0 = 0, r2 = (uint32_t)ctx->gpr[2], r3 = r3_0, r4 = 0, r5 = r5_0;
    uint32_t r8 = r8_0, r9 = 0, r10 = r10_0, r11 = r11_0;
    uint32_t r15 = 0, r16 = 0, r17 = 0, r18 = 0, r19 = 0, r20 = 0, r21 = 0, r22 = 0;
    uint32_t r23 = 0, r24 = 0, r25 = r3_0, r26 = r3_0, r27 = 0, r28 = 0, r29 = 0, r30 = 0, r31 = 0;
    __m128i v0 = _mm_setzero_si128();
    __m128i v1 = _mm_load_si128((const __m128i*)&ctx->vr[1]);
    __m128i v2 = _mm_load_si128((const __m128i*)&ctx->vr[2]);
    __m128i v5 = _mm_load_si128((const __m128i*)&ctx->vr[5]);
    __m128i v6 = _mm_load_si128((const __m128i*)&ctx->vr[6]);
    __m128i v7 = _mm_load_si128((const __m128i*)&ctx->vr[7]);
    __m128i v8 = _mm_load_si128((const __m128i*)&ctx->vr[8]);
    __m128i v9 = _mm_load_si128((const __m128i*)&ctx->vr[9]);
    __m128i v10 = _mm_load_si128((const __m128i*)&ctx->vr[10]);
    __m128i v11 = _mm_load_si128((const __m128i*)&ctx->vr[11]);
    __m128i v12 = _mm_load_si128((const __m128i*)&ctx->vr[12]);
    __m128i v13 = _mm_load_si128((const __m128i*)&ctx->vr[13]);
    __m128i v16 = _mm_setzero_si128();
    __m128i v17 = _mm_setzero_si128();
    r30 = pnh_ld32(vmb, r2 + 0xFFFF83D4u);
    ctx->lr = 0x00260C70u;
    ctx->gpr[1] = r1; 
    func_0025AA18(ctx);
    r2 = (uint32_t)ctx->gpr[2]; r5 = (uint32_t)ctx->gpr[5]; r8 = (uint32_t)ctx->gpr[8];
    r10 = (uint32_t)ctx->gpr[10]; cr = ctx->cr;
    r11 = pnh_ld32(vmb, r26 + 8u);
    r9 = r11;
    r0 = pnh_ld32(vmb, r9 + 0x40u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if (r0 == 0u) goto loc_00260C94;
    r3 = r26;
    ctx->lr = 0x00260C8Cu;
    ctx->gpr[3] = r3; ctx->cr = cr;
    func_0014BA50(ctx);
    r5 = (uint32_t)ctx->gpr[5]; r8 = (uint32_t)ctx->gpr[8]; r10 = (uint32_t)ctx->gpr[10]; cr = ctx->cr;
    r11 = pnh_ld32(vmb, r26 + 8u);
loc_00260C94:
    r9 = r11;
    r0 = pnh_ld32(vmb, r9 + 4u);
    r16 = ppc_rlwinm(r0, 0, 31, 31);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r16, 0);
    if (r16 != 0u) goto loc_0026107C;
    r20 = pnh_ld32(vmb, r30 + 0xFFFF8028u);
loc_00260CAC:
    r4 = pnh_ld8(vmb, r26 + 0x29u);
    r3 = pnh_ld32(vmb, r20 + 0u);
    ctx->lr = 0x00260CB8u;
    ctx->gpr[0] = r0; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[9] = r9; ctx->gpr[11] = r11;
    ctx->cr = cr;
    func_00419860(ctx); DRAIN_TRAMPOLINE(ctx);
    r2 = (uint32_t)ctx->gpr[2]; r8 = (uint32_t)ctx->gpr[8]; r10 = (uint32_t)ctx->gpr[10]; cr = ctx->cr;
    r15 = pnh_ld32(vmb, r30 + 0xFFFF8008u);
    r4 = pnh_ld32(vmb, r26 + 0x304u);
    r0 = 0;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r4, 0);
    pnh_st32(vmb, r15 + 0x7D8u, 0u);
    if ((int32_t)r4 < 0) goto loc_00260E40;
    r0 = pnh_ld8(vmb, r26 + 0x2B4u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if (r0 == 0u) goto loc_00261058;
    r9 = pnh_ld32(vmb, r30 + 0xFFFF8100u);
    r11 = pnh_ld32(vmb, r9 + 0u);
    r11 = r11 + 0x180u;
loc_00260CEC:
    r11 = r11;
    r0 = 0x80u;
    r9 = 0x10u;
    v17 = _mm_setzero_si128();
    v0 = _mm_loadu_si128((const __m128i*)(vmb + (r11 & ~0xFu)));
    r1 = (uint32_t)ctx->gpr[1];
    pnh_stvx16(vmb, (r1 + r0) & ~0xFu, &v0);
    r0 = 0x90u;
    v0 = _mm_loadu_si128((const __m128i*)(vmb + ((r11 + r9) & ~0xFu)));
    r9 = 0x20u;
    pnh_stvx16(vmb, (r1 + r0) & ~0xFu, &v0);
    r0 = 0xA0u;
    v0 = _mm_loadu_si128((const __m128i*)(vmb + ((r11 + r9) & ~0xFu)));
    r9 = 0x30u;
    pnh_stvx16(vmb, (r1 + r0) & ~0xFu, &v0);
    r0 = 0xB0u;
    v0 = _mm_loadu_si128((const __m128i*)(vmb + ((r11 + r9) & ~0xFu)));
    r9 = 0x30u;
    pnh_stvx16(vmb, (r1 + r0) & ~0xFu, &v0);
    v16 = _mm_loadu_si128((const __m128i*)(vmb + ((r25 + r9) & ~0xFu)));
    {
        const __m128 _m = _mm_cmpeq_ps(v241_f(v16), v241_f(v17));
        v0 = _mm_castps_si128(_m);
        cr = (cr & ~(0xFu << 4)) | (v241_cr6(_m) << 4);
    }
    if (((cr >> 4) & 8u) != 0u) goto loc_00260E28;
    _mm_store_si128((__m128i*)&ctx->vr[18], _mm_set1_epi32(0x01000000));
    v0 = _mm_setzero_si128();
    r9 = 0x80u;
    r11 = 0x90u;
    r10 = 0xA0u;
    {
        uint8_t tmp[32];
        memcpy(tmp, &ctx->vr[18], 16);
        memcpy(tmp + 16, &v0, 16);
        memcpy(&v12, tmp + 12, 16);
    }
    r0 = 0xB0u;
    v8 = _mm_loadu_si128((const __m128i*)(vmb + ((r1 + r9) & ~0xFu)));
    v9 = _mm_loadu_si128((const __m128i*)(vmb + ((r1 + r11) & ~0xFu)));
    v1 = v241_i(_mm_cvtepi32_ps(v241_bs(v12)));
    v2 = _mm_loadu_si128((const __m128i*)(vmb + ((r1 + r10) & ~0xFu)));
    v11 = _mm_loadu_si128((const __m128i*)(vmb + ((r1 + r0) & ~0xFu)));
    v13 = _mm_alignr_epi8(v12, v0, 12);
    v6 = _mm_shuffle_epi32(v2, 0x00);
    v7 = _mm_shuffle_epi32(v8, 0x00);
    v5 = _mm_shuffle_epi32(v9, 0x00);
    v10 = _mm_shuffle_epi32(v11, 0x00);
    v13 = v241_i(_mm_cvtepi32_ps(v241_bs(v13)));
    _mm_store_si128((__m128i*)&ctx->vr[19], _mm_shuffle_epi32(v2, 0x55));
    v12 = _mm_alignr_epi8(v12, v0, 8);
    _mm_store_si128((__m128i*)&ctx->vr[4], _mm_shuffle_epi32(v8, 0x55));
    _mm_store_si128((__m128i*)&ctx->vr[3], _mm_shuffle_epi32(v9, 0x55));
    v7 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v1), v241_f(v7)), v241_f(v17)));
    {
        uint8_t tmp[32];
        memcpy(tmp, &v0, 16);
        memcpy(tmp + 16, &ctx->vr[18], 16);
        memcpy(&v0, tmp + 4, 16);
    }
    v10 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v1), v241_f(v10)), v241_f(v17)));
    v5 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v1), v241_f(v5)), v241_f(v17)));
    v1 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v1), v241_f(v6)), v241_f(v17)));
    v6 = _mm_shuffle_epi32(v11, 0x55);
    v12 = v241_i(_mm_cvtepi32_ps(v241_bs(v12)));
    v0 = v241_i(_mm_cvtepi32_ps(v241_bs(v0)));
    {
        __m128i c4 = _mm_load_si128((const __m128i*)&ctx->vr[4]);
        _mm_store_si128((__m128i*)&ctx->vr[4], v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(c4)), v241_f(v7))));
    }
    v7 = _mm_shuffle_epi32(v8, 0xAA);
    v6 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v6)), v241_f(v10)));
    v10 = _mm_shuffle_epi32(v11, 0xAA);
    {
        __m128i c3 = _mm_load_si128((const __m128i*)&ctx->vr[3]);
        _mm_store_si128((__m128i*)&ctx->vr[3], v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(c3)), v241_f(v5))));
    }
    v5 = _mm_shuffle_epi32(v9, 0xAA);
    {
        __m128i c19 = _mm_load_si128((const __m128i*)&ctx->vr[19]);
        v13 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(c19)), v241_f(v1)));
    }
    v1 = _mm_set1_epi32(-1);
    _mm_store_si128((__m128i*)&ctx->vr[19], _mm_shuffle_epi32(v2, 0xAA));
    v8 = _mm_shuffle_epi32(v8, 0xFF);
    v9 = _mm_shuffle_epi32(v9, 0xFF);
    v1 = _mm_alignr_epi8(v17, v1, 12);
    v2 = _mm_shuffle_epi32(v2, 0xFF);
    v11 = _mm_shuffle_epi32(v11, 0xFF);
    {
        __m128i b4 = _mm_load_si128((const __m128i*)&ctx->vr[4]);
        v7 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v7)), v241_f(b4)));
    }
    v1 = _mm_alignr_epi8(v1, v17, 8);
    v10 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v10)), v241_f(v6)));
    {
        __m128i b3 = _mm_load_si128((const __m128i*)&ctx->vr[3]);
        v5 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v5)), v241_f(b3)));
    }
    {
        __m128i c19 = _mm_load_si128((const __m128i*)&ctx->vr[19]);
        v12 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(c19)), v241_f(v13)));
    }
    v0 = _mm_or_si128(_mm_andnot_si128(v1, v0), _mm_and_si128(v16, v1));
    v8 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v8)), v241_f(v7)));
    v11 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v11)), v241_f(v10)));
    v9 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v9)), v241_f(v5)));
    v0 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v2)), v241_f(v12)));
    pnh_stvx16(vmb, (r1 + r0) & ~0xFu, &v11);
    pnh_stvx16(vmb, (r1 + r9) & ~0xFu, &v8);
    pnh_stvx16(vmb, (r1 + r11) & ~0xFu, &v9);
    pnh_stvx16(vmb, (r1 + r10) & ~0xFu, &v0);
loc_00260E28:
    r5 = r1 + 0x80u;
    r3 = pnh_ld32(vmb, r20 + 0u);
    r4 = r4;
    r5 = ppc_rlwinm(r5, 0, 0, 27);
    ctx->lr = 0x00260E3Cu;
    ctx->gpr[0] = r0; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5;
    ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11; ctx->cr = cr;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    _mm_store_si128((__m128i*)&ctx->vr[1], v1);
    _mm_store_si128((__m128i*)&ctx->vr[2], v2);
    _mm_store_si128((__m128i*)&ctx->vr[5], v5);
    _mm_store_si128((__m128i*)&ctx->vr[6], v6);
    _mm_store_si128((__m128i*)&ctx->vr[7], v7);
    _mm_store_si128((__m128i*)&ctx->vr[8], v8);
    _mm_store_si128((__m128i*)&ctx->vr[9], v9);
    _mm_store_si128((__m128i*)&ctx->vr[10], v10);
    _mm_store_si128((__m128i*)&ctx->vr[11], v11);
    _mm_store_si128((__m128i*)&ctx->vr[12], v12);
    _mm_store_si128((__m128i*)&ctx->vr[13], v13);
    _mm_store_si128((__m128i*)&ctx->vr[16], v16);
    _mm_store_si128((__m128i*)&ctx->vr[17], v17);
    func_0041AF30(ctx); DRAIN_TRAMPOLINE(ctx);
    r2 = (uint32_t)ctx->gpr[2]; r4 = (uint32_t)ctx->gpr[4]; r8 = (uint32_t)ctx->gpr[8];
    r10 = (uint32_t)ctx->gpr[10]; cr = ctx->cr;
loc_00260E40:
    r18 = pnh_ld32(vmb, r30 + 0xFFFF8234u);
    r1 = (uint32_t)ctx->gpr[1];
    r17 = r1 + 0x70u;
    r9 = pnh_ld32(vmb, r30 + 0xFFFF800Cu);
    r22 = 0;
    r19 = pnh_ld32(vmb, r30 + 0xFFFF8100u);
    r24 = pnh_ld32(vmb, r30 + 0xFFFF8218u);
    r21 = pnh_ld32(vmb, r30 + 0xFFFF80FCu);
    r11 = pnh_ld32(vmb, r18 + 0u);
    r0 = pnh_ld32(vmb, r9 + 0u);
    r11 = r11 + 8u;
    pnh_st32(vmb, r1 + 0x74u, r0);
    pnh_st32(vmb, r1 + 0x70u, r11);
    pnh_st32(vmb, r9 + 0u, r17);
loc_00260E78:
    r1 = (uint32_t)ctx->gpr[1];
    r9 = pnh_ld32(vmb, r1 + 0x70u);
    r29 = pnh_ld32(vmb, r9 + 0u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r29, 0);
    r31 = r29;
    r0 = r29 + 8u;
    r5 = r31;
    pnh_st32(vmb, r1 + 0x70u, r0);
    if (r29 == 0u) goto loc_00260F18;
loc_00260E98:
    {
        const uint32_t next_ea = pnh_ld32(vmb, r31 + 8u);
        if (next_ea != 0u && next_ea < 0xE0000000u)
            pnh_prefetch_t0(vmb + next_ea);
    }
    r0 = pnh_ld32(vmb, r31 + 0x14u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if (r0 == 0u) goto loc_00260FB0;
    r0 = pnh_ld32(vmb, r31 + 0u);
    r3 = r25;
    r23 = 0;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((int32_t)r0 < 0) goto loc_00260FD0;
    pnh_st32(vmb, r21 + 0u, r29);
    r9 = pnh_ld32(vmb, r26 + 0u);
    r3 = r25;
    r11 = pnh_ld32(vmb, r9 + 0x18u);
    r0 = pnh_ld32(vmb, r11 + 0u);
    pnh_st64(vmb, r1 + 0x28u, r2);
    ctx->ctr = r0;
    r2 = pnh_ld32(vmb, r11 + 4u);
    ctx->gpr[0] = r0; ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5;
    ctx->gpr[9] = r9; ctx->gpr[11] = r11; ctx->cr = cr;
    ps3_indirect_call(ctx); DRAIN_TRAMPOLINE(ctx);
    r4 = (uint32_t)ctx->gpr[4]; r5 = (uint32_t)ctx->gpr[5]; r8 = (uint32_t)ctx->gpr[8];
    r9 = (uint32_t)ctx->gpr[9]; r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r2 = 0x0078BFC0u;
loc_00260EE0:
    r29 = r29 + 0x10u;
    r3 = r29;
    ctx->lr = 0x00260EECu;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[8] = r8; ctx->gpr[9] = r9;
    ctx->gpr[10] = r10; ctx->gpr[11] = r11; ctx->cr = cr;
    func_004841C0(ctx);
    r4 = (uint32_t)ctx->gpr[4]; r8 = (uint32_t)ctx->gpr[8]; r10 = (uint32_t)ctx->gpr[10];
    r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r1 = (uint32_t)ctx->gpr[1];
    r9 = pnh_ld32(vmb, r1 + 0x70u);
    pnh_st32(vmb, r31 + 0x50u, r29);
    pnh_st32(vmb, r31 + 0x40u, r22);
    r29 = pnh_ld32(vmb, r9 + 0u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r29, 0);
    r31 = r29;
    r0 = r29 + 8u;
    r5 = r31;
    pnh_st32(vmb, r1 + 0x70u, r0);
    if (r29 != 0u) goto loc_00260E98;
loc_00260F18:
    r3 = pnh_ld32(vmb, r20 + 0u);
    r4 = 0;
    ctx->lr = 0x00260F24u;
    ctx->gpr[0] = r0; ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5;
    ctx->gpr[9] = r9; ctx->gpr[11] = r11; 
    
    ctx->cr = cr;
    func_00419860(ctx); DRAIN_TRAMPOLINE(ctx);
    r0 = (uint32_t)ctx->gpr[0]; r2 = (uint32_t)ctx->gpr[2]; r4 = (uint32_t)ctx->gpr[4];
    r5 = (uint32_t)ctx->gpr[5]; r8 = (uint32_t)ctx->gpr[8]; r9 = (uint32_t)ctx->gpr[9];
    r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r16, 0);
    if (r16 == 0u) goto loc_00260F44;
    r3 = pnh_ld32(vmb, r20 + 0u);
    r4 = 0x183Cu;
    r5 = 1;
    ctx->lr = 0x00260F40u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->cr = cr;
    func_0041BE80(ctx); DRAIN_TRAMPOLINE(ctx);
    r0 = (uint32_t)ctx->gpr[0]; r2 = (uint32_t)ctx->gpr[2]; r4 = (uint32_t)ctx->gpr[4];
    r5 = (uint32_t)ctx->gpr[5]; r8 = (uint32_t)ctx->gpr[8]; r9 = (uint32_t)ctx->gpr[9];
    r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
loc_00260F44:
    r3 = pnh_ld32(vmb, r30 + 0xFFFF8218u);
    ctx->lr = 0x00260F4Cu;
    ctx->gpr[3] = r3; ctx->cr = cr;
    func_00115C58(ctx);
    r0 = (uint32_t)ctx->gpr[0]; r2 = (uint32_t)ctx->gpr[2]; r4 = (uint32_t)ctx->gpr[4];
    r5 = (uint32_t)ctx->gpr[5]; r8 = (uint32_t)ctx->gpr[8]; r9 = (uint32_t)ctx->gpr[9];
    r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r3 = r17;
    ctx->lr = 0x00260F58u;
    ctx->gpr[3] = r3;
    func_004843A0(ctx);
    r4 = (uint32_t)ctx->gpr[4]; r8 = (uint32_t)ctx->gpr[8]; r9 = (uint32_t)ctx->gpr[9];
    r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    {
        const uint64_t lr2 = pnh_ld64(vmb, r1 + 0x160u);
        ctx->lr = lr2;
        ctx->gpr[0] = lr2;
    }
    ctx->gpr[1] = r1_0;
    ctx->cr = cr;
    return 1;
loc_00260FB0:
    r3 = pnh_ld32(vmb, r19 + 0u);
    r4 = pnh_ld32(vmb, r18 + 0u);
    r3 = r3 + 0x380u;
    r3 = r3;
    ctx->lr = 0x00260FC4u;
    ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; 
    
    ctx->cr = cr;
    func_000B0720(ctx);
    r2 = (uint32_t)ctx->gpr[2]; r4 = (uint32_t)ctx->gpr[4]; r8 = (uint32_t)ctx->gpr[8];
    r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    goto loc_00260E78;
loc_00260FD0:
    ctx->lr = 0x00260FD4u;
    ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[9] = r9;
    ctx->gpr[11] = r11; 
    
    ctx->cr = cr;
    func_0025B920(ctx);
    r2 = (uint32_t)ctx->gpr[2]; r5 = (uint32_t)ctx->gpr[5]; r10 = (uint32_t)ctx->gpr[10];
    r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    r8 = pnh_ld32(vmb, r24 + 0x85Cu);
    r0 = pnh_ld32(vmb, r24 + 0x858u);
    r4 = 1;
    r9 = r8 + 4u;
    r28 = pnh_ld32(vmb, r19 + 0u);
    cr = (cr & ~0xFu) | pnh_cr_u32(r9, r0);
    if ((cr & 4u) != 0u) goto loc_00261068;
loc_00260FF0:
    r11 = pnh_ld32(vmb, r31 + 0u);
    r10 = r28;
    r4 = 0x207u;
    r11 = ~r11;
    r5 = 0;
    r0 = ppc_rlwinm(r11, 6, 0, 25);
    r11 = ppc_rlwinm(r11, 4, 0, 27);
    r9 = pnh_ld32(vmb, r10 + 0x700u);
    ctx->gpr[6] = 0xFFu;
    r11 = r11 + r0;
    r11 = r11 + r9;
    r11 = r11;
    pnh_st32(vmb, r11 + 0x38u, r8);
    r9 = pnh_ld32(vmb, r24 + 0x85Cu);
    r11 = r9;
    r9 = r9 + 4u;
    pnh_st32(vmb, r24 + 0x85Cu, r9);
    pnh_st32(vmb, r11 + 0u, r23);
    r0 = pnh_ld8(vmb, r26 + 0x29u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if (r0 == 0u) goto loc_00260EE0;
    r3 = pnh_ld32(vmb, r20 + 0u);
    ctx->lr = 0x0026104Cu;
    ctx->gpr[0] = r0; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[8] = r8;
    ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11; ctx->cr = cr;
    func_004198F0(ctx); DRAIN_TRAMPOLINE(ctx);
    r2 = (uint32_t)ctx->gpr[2]; r4 = (uint32_t)ctx->gpr[4]; r5 = (uint32_t)ctx->gpr[5];
    r8 = (uint32_t)ctx->gpr[8]; r9 = (uint32_t)ctx->gpr[9]; r10 = (uint32_t)ctx->gpr[10];
    r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    pnh_st8(vmb, r15 + 0x8FCu, (uint8_t)r23);
    goto loc_00260EE0;
loc_00261058:
    r9 = pnh_ld32(vmb, r30 + 0xFFFF8100u);
    r11 = pnh_ld32(vmb, r9 + 0u);
    r11 = r11 + 0x130u;
    goto loc_00260CEC;
loc_00261068:
    r3 = pnh_ld32(vmb, r30 + 0xFFFF802Cu);
    ctx->lr = 0x00261070u;
    ctx->gpr[0] = r0; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[8] = r8; ctx->gpr[9] = r9;
    ctx->cr = cr;
    func_003AA4C0(ctx); DRAIN_TRAMPOLINE(ctx);
    r2 = (uint32_t)ctx->gpr[2]; cr = ctx->cr;
    r8 = pnh_ld32(vmb, r24 + 0x85Cu);
    goto loc_00260FF0;
loc_0026107C:
    r20 = pnh_ld32(vmb, r30 + 0xFFFF8028u);
    r4 = 0x183Cu;
    r5 = 0;
    r3 = pnh_ld32(vmb, r20 + 0u);
    ctx->lr = 0x00261090u;
    ctx->gpr[0] = r0; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[9] = r9;
    ctx->gpr[11] = r11; ctx->cr = cr;
    func_0041BE80(ctx); DRAIN_TRAMPOLINE(ctx);
    r0 = (uint32_t)ctx->gpr[0]; r2 = (uint32_t)ctx->gpr[2]; r5 = (uint32_t)ctx->gpr[5];
    r8 = (uint32_t)ctx->gpr[8]; r9 = (uint32_t)ctx->gpr[9]; r10 = (uint32_t)ctx->gpr[10];
    r11 = (uint32_t)ctx->gpr[11]; cr = ctx->cr;
    goto loc_00260CAC;
}

/* ===========================================================================
 * 7p. func_000285A0 -- animation job kick/poll wrapper (Wave 69 profile 0.9%
 *     of main thread; 63 lifted lines, 3 calls + 1 indirect call).  Preserves
 *     the v216 infamous_anim_lod_skip trainer/LOD hook at entry.
 * =========================================================================*/
static inline int ppu_native_000285A0(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    if (infamous_anim_lod_skip(ctx)) { ctx->gpr[3] = 1; return 1; }
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint64_t r29_0 = ctx->gpr[29], r31_0 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint32_t r1 = (uint32_t)r1_0 - 0x90u;
    ctx->gpr[1] = r1;
    ctx->gpr[0] = lr64;
    pnh_st64(vmb, (uint32_t)r1_0 - 0x90u, r1_0);
    pnh_st64(vmb, r1 + 0x88u, r31_0);
    pnh_st64(vmb, r1 + 0xA0u, lr64);
    pnh_st64(vmb, r1 + 0x78u, r29_0);
    uint32_t r0 = 0, r2 = (uint32_t)ctx->gpr[2], r3 = r3_0, r9 = 0, r10 = 0, r11 = 0;
    uint32_t r29 = r3_0, r31 = r3_0;
    r3 = r3_0 + 0x684u;
    r3 = r3;
    r0 = pnh_ld8(vmb, r31 + 0x694u);
    ctx->gpr[0] = r0;
    r29 = r31;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    ctx->cr = cr;
    if (r0 == 0u) goto loc_00028610;
    ctx->lr = 0x000285D4u;
    ctx->gpr[3] = r3;
    func_004015D8(ctx);
    r3 = (uint32_t)ctx->gpr[3];
    cr = ctx->cr;
    r3 = ppc_rlwinm(r3, 0, 24, 31);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    ctx->cr = cr;
    r3 = 1;
    if ((cr & 2u) == 0u) goto loc_00028650;
loc_000285E8:
    r0 = pnh_ld8(vmb, r31 + 0x694u);
    r29 = (uint32_t)r29_0;
    r3 = r0 ^ 1u;
    {
        const uint64_t lr2 = pnh_ld64(vmb, r1 + 0xA0u);
        r31 = (uint32_t)r31_0;
        r1 = r1 + 0x90u;
        r3 = (uint32_t)(int32_t)r3;
        ctx->lr = lr2;
        ctx->gpr[0] = lr2;
    }
    ctx->gpr[1] = r1_0;
    ctx->gpr[3] = r3;
    ctx->gpr[29] = r29_0;
    ctx->gpr[31] = r31_0;
    return 1;
loc_00028610:
    r11 = pnh_ld32(vmb, r31 + 0x614u);
    r3 = r11;
    r9 = pnh_ld32(vmb, r11 + 0u);
    r10 = pnh_ld32(vmb, r9 + 0x8Cu);
    r0 = pnh_ld32(vmb, r10 + 0u);
    pnh_st64(vmb, r1 + 0x28u, r2);
    ctx->ctr = r0;
    r2 = pnh_ld32(vmb, r10 + 4u);
    ctx->gpr[0] = r0; ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
    ps3_indirect_call(ctx); DRAIN_TRAMPOLINE(ctx);
    r2 = 0x0078BFC0u;
    r3 = r3_0;
    ctx->lr = 0x00028640u;
    ctx->gpr[3] = r3;
    func_000282C8(ctx);
    r3 = r3_0;
    ctx->lr = 0x00028648u;
    ctx->gpr[3] = r3;
    func_00023B00(ctx);
    goto loc_000285E8;
loc_00028650:
    r0 = 0;
    r29 = (uint32_t)r29_0;
    r3 = (uint32_t)(int32_t)r3;
    pnh_st8(vmb, r31 + 0x694u, 0);
    {
        const uint64_t lr2 = pnh_ld64(vmb, r1 + 0xA0u);
        r31 = (uint32_t)r31_0;
        r1 = r1 + 0x90u;
        ctx->lr = lr2;
        ctx->gpr[0] = lr2;
    }
    ctx->gpr[1] = r1_0;
    ctx->gpr[3] = r3;
    ctx->gpr[29] = r29_0;
    ctx->gpr[31] = r31_0;
    return 1;
}

/* ===========================================================================
 * 7q. func_00024A10 -- per-object float update / list walk (Wave 69 profile
 *     0.8% of main thread; 394 lifted lines, 2 helper calls, float32 math).
 *     Native version keeps f27..f31 callee-saved floats and r23..r31 locals
 *     without guest ctx->gpr/fpr traffic; float compares use the exact PPC
 *     unordered/LT/GT/EQ CR encoding.
 * =========================================================================*/
static inline int ppu_native_00024A10(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r4_0 = (uint32_t)ctx->gpr[4];
    const uint32_t r5_0 = (uint32_t)ctx->gpr[5];
    const uint32_t r10_0 = (uint32_t)ctx->gpr[10];
    const uint32_t r11_0 = (uint32_t)ctx->gpr[11];
    const uint64_t r23_0 = ctx->gpr[23], r24_0 = ctx->gpr[24], r25_0 = ctx->gpr[25];
    const uint64_t r26_0 = ctx->gpr[26], r27_0 = ctx->gpr[27], r28_0 = ctx->gpr[28];
    const uint64_t r29_0 = ctx->gpr[29], r30_0 = ctx->gpr[30], r31_0 = ctx->gpr[31];
    const double f0_0 = ctx->fpr[0], f1_0 = ctx->fpr[1], f2_0 = ctx->fpr[2];
    const double f12_0 = ctx->fpr[12], f13_0 = ctx->fpr[13];
    const double f27_0 = ctx->fpr[27], f28_0 = ctx->fpr[28], f29_0 = ctx->fpr[29];
    const double f30_0 = ctx->fpr[30], f31_0 = ctx->fpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint32_t r1 = (uint32_t)r1_0 - 0xE0u;
    pnh_st64(vmb, (uint32_t)r1_0 - 0xE0u, r1_0);
    uint32_t r0 = 0, r3 = r3_0, r4 = r4_0, r5 = r5_0, r6 = 0, r8 = 0, r9 = 0, r10 = r10_0, r11 = r11_0;
    uint32_t r23 = 0, r24 = 0, r25 = r3_0, r26 = r3_0 + 0x20u, r27 = r3_0, r28 = 0, r29 = 0, r30 = 0, r31 = 0;
    uint64_t r0_64 = 0;
    double f0 = f0_0, f1 = f1_0, f2 = f2_0, f12 = f12_0, f13 = f13_0;
    double f27 = f27_0, f28 = f28_0, f29 = f29_0, f30 = f30_0, f31 = f31_0;
    r6 = pnh_ld32(vmb, r3_0 + 0u);
    ctx->gpr[6] = r6;
    r30 = pnh_ld32(vmb, (uint32_t)ctx->gpr[2] + 0xFFFF8068u);
    r9 = r6;
    r23 = pnh_ld32(vmb, r30 + 0xFFFF800Cu);
    r25 = r3_0;
    r8 = pnh_ld32(vmb, r9 + 0x618u);
    r26 = r3_0 + 0x20u;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r8, 0);
    r27 = r3_0;
    pnh_st32(vmb, r23 + 0u, r3_0);
    if (r8 == 0u) goto loc_00024AC4;
    r26 = r3_0;
    r10 = r8 + 8u;
    ctx->gpr[7] = 0x3F800000u;
    r0 = pnh_ld32(vmb, r26 + 0x20u); r26 += 0x20u;
loc_00024A90:
    r9 = pnh_ld32(vmb, r26 + 4u);
    r10 = r10;
    r11 = ppc_rlwinm(r9, 3, 0, 28);
    r9 = r9 + 1u;
    r11 = r11 + r0;
    pnh_st32(vmb, r26 + 4u, r9);
    r11 = r11;
    pnh_st32(vmb, r11 + 0u, r8);
    r8 = pnh_ld32(vmb, r10 + 0u);
    pnh_st32(vmb, r11 + 4u, ctx->gpr[7]);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r8, 0);
    r10 = r8 + 8u;
    if (r8 != 0u) goto loc_00024A90;
loc_00024AC4:
    r9 = r6;
    r9 = pnh_ld32(vmb, r9 + 0x610u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0);
    if (r9 == 0u) goto loc_00024AE4;
    r9 = r9;
    r0 = pnh_ld8(vmb, r9 + 0x1Cu);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if (r0 != 0u) goto loc_00024EC8;
loc_00024AE4:
    r9 = pnh_ld32(vmb, r30 + 0xFFFF8000u);
    { uint32_t tmp = pnh_ld32(vmb, r9 + 8u); float ftmp; memcpy(&ftmp, &tmp, 4); f28 = ftmp; }
loc_00024AEC:
    r0 = 0;
    pnh_st32(vmb, r27 + 4u, 0u);
    r9 = pnh_ld32(vmb, r26 + 4u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0);
    if ((cr & 4u) == 0u) goto loc_00024C50;
    { uint32_t tmp = pnh_ld32(vmb, r30 + 0xFFFF8004u); float ftmp; memcpy(&ftmp, &tmp, 4); f27 = ftmp; }
    r24 = 0;
    f29 = f27;
    r10 = 0;
loc_00024B10:
    r0 = ppc_rlwinm(r10, 3, 0, 28);
    r9 = pnh_ld32(vmb, r26 + 0u);
    r0 = r0 + r9;
    r28 = r0;
    r31 = pnh_ld32(vmb, r28 + 0u);
    { uint32_t tmp = pnh_ld32(vmb, r31 + 0x2Cu); float ftmp; memcpy(&ftmp, &tmp, 4); f13 = ftmp; }
    cr = (cr & ~0xFu) | pnh_cr_f64(f13, f29);
    if ((cr & 2u) != 0u) goto loc_00024C38;
    r9 = pnh_ld32(vmb, r31 + 4u);
    r11 = pnh_ld32(vmb, r9 + 0x14u);
    r0 = pnh_ld8(vmb, r11 + 0x66u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if (r0 != 0u) goto loc_00024CA0;
    { uint32_t tmp = pnh_ld32(vmb, r31 + 0x38u); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
    f12 = ppu_fp_single(ppu_fmul_f(f28, f0));
loc_00024B4C:
    { uint32_t tmp = pnh_ld32(vmb, r28 + 4u); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
    f0 = ppu_fp_single(ppu_fmul_f(f12, f0));
    { uint32_t tmp = pnh_ld32(vmb, r30 + 0xFFFF8004u); float ftmp; memcpy(&ftmp, &tmp, 4); ctx->fpr[11] = ftmp; }
    cr = (cr & ~0xFu) | pnh_cr_f64(f0, ctx->fpr[11]);
    if ((cr & 2u) != 0u) goto loc_00024C38;
    { uint32_t tmp = pnh_ld32(vmb, r31 + 0x28u); float ftmp; memcpy(&ftmp, &tmp, 4); f30 = ftmp; }
    f31 = ppu_fp_single(ppu_fadd_f(f0, f30));
    { uint32_t tmp = pnh_ld32(vmb, r31 + 0x2Cu); float ftmp; memcpy(&ftmp, &tmp, 4); f13 = ftmp; }
    cr = (cr & ~0xFu) | pnh_cr_f64(f31, f13);
    if ((cr & 4u) == 0u) goto loc_00024CC8;
    { uint32_t tmp = pnh_ld32(vmb, r31 + 0x38u); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
    cr = (cr & ~0xFu) | pnh_cr_f64(f0, ctx->fpr[11]);
    if ((cr & 4u) == 0u) goto loc_00024CC8;
    r0_64 = pnh_ld64(vmb, r31 + 0x10u);
    { float ftmp = (float)f13; uint32_t tmp; memcpy(&tmp, &ftmp, 4); pnh_st32(vmb, r31 + 0x28u, tmp); }
    r9 = (uint32_t)ppc_rldicl(r0_64, 1, 63);
    cr = (cr & ~(0xFu << 28)) | (pnh_cr_s32((int32_t)r9, 0) << 28);
    if ((cr & (2u << 28)) == 0u) goto loc_00024E30;
loc_00024B94:
    r9 = pnh_ld32(vmb, r31 + 4u);
    r11 = pnh_ld32(vmb, r9 + 0x14u);
    r0 = pnh_ld8(vmb, r11 + 0x6Au);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_00024D58;
    r11 = pnh_ld8(vmb, r27 + 0xCu);
loc_00024BB0:
    { uint32_t tmp = pnh_ld32(vmb, r31 + 0x2Cu); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
    r9 = ppc_rlwinm(r11, 0, 24, 31);
    cr = (cr & ~0xFu) | pnh_cr_f64(f31, f0);
    r4 = r28;
    r5 = r31;
    { uint32_t tmp = pnh_ld32(vmb, r30 + 0xFFFF8004u); float ftmp; memcpy(&ftmp, &tmp, 4); f1 = ftmp; }
    cr = (cr & ~0xF0u) | (pnh_cr_s32((int32_t)r9, 0) << 4);
    r29 = r25;
    if ((cr & 8u) != 0u) goto loc_00024C24;
loc_00024BD4:
    r3 = r29;
    if ((cr & (2u << 4)) == 0u) goto loc_00024D28;
    f31 = ppu_fp_single(ppu_fsub_f(f31, f0));
    r0_64 = pnh_ld64(vmb, r31 + 0x10u);
    r10 = (uint32_t)ppc_rldicl(r0_64, 1, 63);
    cr = (cr & ~(0xFu << 28)) | (pnh_cr_s32((int32_t)r10, 0) << 28);
    f2 = f31;
    if ((cr & (2u << 28)) != 0u) goto loc_00024BB0;
    pnh_st32(vmb, r31 + 0x3Cu, r9);
    ctx->lr = 0x00024BFCu;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[8] = r8; ctx->gpr[10] = r10;
    ctx->fpr[0] = f0; ctx->fpr[1] = f1; ctx->fpr[2] = f2; ctx->fpr[12] = f12; ctx->fpr[13] = f13;
    ctx->cr = cr;
    func_00024818(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r3 = (uint32_t)ctx->gpr[3]; r8 = (uint32_t)ctx->gpr[8]; r10 = (uint32_t)ctx->gpr[10];
    f2 = ctx->fpr[2]; f12 = ctx->fpr[12]; f13 = ctx->fpr[13]; cr = ctx->cr;
    r11 = pnh_ld8(vmb, r27 + 0xCu);
    { uint32_t tmp = pnh_ld32(vmb, r31 + 0x2Cu); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
    r4 = r28;
    cr = (cr & ~0xFu) | pnh_cr_f64(f31, f0);
    r9 = ppc_rlwinm(r11, 0, 24, 31);
    r5 = r31;
    { uint32_t tmp = pnh_ld32(vmb, r30 + 0xFFFF8004u); float ftmp; memcpy(&ftmp, &tmp, 4); f1 = ftmp; }
    cr = (cr & ~0xF0u) | (pnh_cr_s32((int32_t)r9, 0) << 4);
    r29 = r25;
    if ((cr & 8u) == 0u) goto loc_00024BD4;
loc_00024C24:
    r0 = ppc_rlwinm(r11, 0, 24, 31);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) == 0u) goto loc_00024D28;
    { float ftmp = (float)f31; uint32_t tmp; memcpy(&tmp, &ftmp, 4); pnh_st32(vmb, r31 + 0x28u, tmp); }
loc_00024C38:
    r9 = pnh_ld32(vmb, r27 + 4u);
    r10 = r9 + 1u;
    pnh_st32(vmb, r27 + 4u, r10);
    r0 = pnh_ld32(vmb, r26 + 4u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, (int32_t)r10);
    if ((cr & 4u) != 0u) goto loc_00024B10;
loc_00024C50:
    r0 = 0;
    pnh_st32(vmb, r23 + 0u, 0u);
    {
        const uint64_t lr2 = lr64;
        ctx->lr = lr2;
        ctx->gpr[0] = lr2;
    }
    ctx->gpr[1] = r1_0;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[8] = r8; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
    ctx->fpr[0] = f0; ctx->fpr[1] = f1; ctx->fpr[2] = f2; ctx->fpr[12] = f12; ctx->fpr[13] = f13;
    ctx->cr = cr;
    return 1;
loc_00024CA0:
    r0 = ppc_rlwinm(r24, 0, 24, 31);
    f12 = ppu_fp_single(ppu_fmul_f(f13, f27));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) == 0u) goto loc_00024B4C;
    { uint32_t tmp = pnh_ld32(vmb, r31 + 0x38u); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
    r24 = 1;
    f12 = ppu_fp_single(ppu_fmul_f(f28, f0));
    pnh_st32(vmb, r27 + 8u, r10);
    f27 = ppu_fp_single(ppu_fdiv_f(f12, f13));
    goto loc_00024B4C;
loc_00024CC8:
    { uint32_t tmp = pnh_ld32(vmb, r30 + 0xFFFF8004u); float ftmp; memcpy(&ftmp, &tmp, 4); f13 = ftmp; }
    cr = (cr & ~0xFu) | pnh_cr_f64(f31, f13);
    if ((cr & 8u) != 0u) goto loc_00024D94;
loc_00024CD4:
    r0_64 = pnh_ld64(vmb, r31 + 0x10u);
    { float ftmp = (float)f31; uint32_t tmp; memcpy(&tmp, &ftmp, 4); pnh_st32(vmb, r31 + 0x28u, tmp); }
    r9 = (uint32_t)ppc_rldicl(r0_64, 1, 63);
    cr = (cr & ~(0xFu << 28)) | (pnh_cr_s32((int32_t)r9, 0) << 28);
    if ((cr & (2u << 28)) == 0u) goto loc_00024D78;
loc_00024CE8:
    r0 = pnh_ld8(vmb, r27 + 0xCu);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_00024C38;
    r0 = pnh_ld32(vmb, r27 + 0u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_00024C50;
    r9 = pnh_ld32(vmb, r27 + 4u);
    r0 = 0;
    r10 = r9 + 1u;
    pnh_st8(vmb, r27 + 0xCu, 0u);
    pnh_st32(vmb, r27 + 4u, r10);
    r0 = pnh_ld32(vmb, r26 + 4u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, (int32_t)r10);
    if ((cr & 4u) != 0u) goto loc_00024B10;
    goto loc_00024C50;
loc_00024D28:
    r0 = pnh_ld32(vmb, r27 + 0u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_00024C50;
    r9 = pnh_ld32(vmb, r27 + 4u);
    r11 = 0;
    r10 = r9 + 1u;
    pnh_st8(vmb, r27 + 0xCu, 0u);
    pnh_st32(vmb, r27 + 4u, r10);
    r0 = pnh_ld32(vmb, r26 + 4u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, (int32_t)r10);
    if ((cr & 4u) != 0u) goto loc_00024B10;
    goto loc_00024C50;
loc_00024D58:
    r9 = pnh_ld32(vmb, r27 + 4u);
    { float ftmp = (float)f29; uint32_t tmp; memcpy(&tmp, &ftmp, 4); pnh_st32(vmb, r31 + 0x38u, tmp); }
    r10 = r9 + 1u;
    pnh_st32(vmb, r27 + 4u, r10);
    r0 = pnh_ld32(vmb, r26 + 4u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, (int32_t)r10);
    if ((cr & 4u) != 0u) goto loc_00024B10;
    goto loc_00024C50;
loc_00024D78:
    f1 = f30;
    r4 = r28;
    f2 = f31;
    r5 = r31;
    r3 = r25;
    ctx->lr = 0x00024D90u;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[8] = r8; ctx->gpr[10] = r10;
    ctx->fpr[0] = f0; ctx->fpr[1] = f1; ctx->fpr[2] = f2; ctx->fpr[12] = f12; ctx->fpr[13] = f13;
    ctx->cr = cr;
    func_00024818(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r3 = (uint32_t)ctx->gpr[3]; r4 = (uint32_t)ctx->gpr[4]; r5 = (uint32_t)ctx->gpr[5];
    r8 = (uint32_t)ctx->gpr[8]; r9 = (uint32_t)ctx->gpr[9]; r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11];
    f0 = ctx->fpr[0]; f1 = ctx->fpr[1]; f2 = ctx->fpr[2]; f12 = ctx->fpr[12]; f13 = ctx->fpr[13];
    cr = ctx->cr;
    goto loc_00024CE8;
loc_00024D94:
    { uint32_t tmp = pnh_ld32(vmb, r31 + 0x38u); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
    cr = (cr & ~0xFu) | pnh_cr_f64(f0, f13);
    if ((cr & 8u) == 0u) goto loc_00024CD4;
    r0_64 = pnh_ld64(vmb, r31 + 0x10u);
    { float ftmp = (float)f13; uint32_t tmp; memcpy(&tmp, &ftmp, 4); pnh_st32(vmb, r31 + 0x28u, tmp); }
    r9 = (uint32_t)ppc_rldicl(r0_64, 1, 63);
    cr = (cr & ~(0xFu << 28)) | (pnh_cr_s32((int32_t)r9, 0) << 28);
    if ((cr & (2u << 28)) == 0u) goto loc_00024ED4;
loc_00024DB4:
    r9 = pnh_ld32(vmb, r31 + 4u);
    r11 = pnh_ld32(vmb, r9 + 0x14u);
    r0 = pnh_ld8(vmb, r11 + 0x6Au);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_00024D58;
    r29 = r25;
    r11 = pnh_ld8(vmb, r27 + 0xCu);
    goto loc_00024DDC;
loc_00024DD4:
    cr = (cr & ~0xFu) | pnh_cr_f64(f31, f29);
    if ((cr & 8u) == 0u) goto loc_00024C24;
loc_00024DDC:
    r0 = ppc_rlwinm(r11, 0, 24, 31);
    r3 = r29;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    r4 = r28;
    r5 = r31;
    if ((cr & 2u) == 0u) goto loc_00024D28;
    r0_64 = pnh_ld64(vmb, r31 + 0x10u);
    { uint32_t tmp = pnh_ld32(vmb, r31 + 0x2Cu); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
    r9 = (uint32_t)ppc_rldicl(r0_64, 1, 63);
    f1 = f0;
    f31 = ppu_fp_single(ppu_fadd_f(f31, f0));
    cr = (cr & ~(0xFu << 28)) | (pnh_cr_s32((int32_t)r9, 0) << 28);
    if ((cr & (2u << 28)) != 0u) goto loc_00024DD4;
    r9 = pnh_ld32(vmb, r31 + 4u);
    f2 = f31;
    r11 = pnh_ld32(vmb, r9 + 0x14u);
    r0 = pnh_ld32(vmb, r11 + 0x28u);
    pnh_st32(vmb, r31 + 0x3Cu, r0);
    ctx->lr = 0x00024E28u;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[8] = r8; ctx->gpr[10] = r10;
    ctx->fpr[0] = f0; ctx->fpr[1] = f1; ctx->fpr[2] = f2; ctx->fpr[12] = f12; ctx->fpr[13] = f13;
    ctx->cr = cr;
    func_00024818(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r3 = (uint32_t)ctx->gpr[3]; r4 = (uint32_t)ctx->gpr[4]; r5 = (uint32_t)ctx->gpr[5];
    r8 = (uint32_t)ctx->gpr[8]; r9 = (uint32_t)ctx->gpr[9]; r10 = (uint32_t)ctx->gpr[10];
    f0 = ctx->fpr[0]; f1 = ctx->fpr[1]; f2 = ctx->fpr[2]; f12 = ctx->fpr[12]; f13 = ctx->fpr[13];
    cr = ctx->cr;
    r11 = pnh_ld8(vmb, r27 + 0xCu);
    goto loc_00024DD4;
loc_00024E30:
    f1 = f30;
    r3 = r25;
    f2 = f31;
    r4 = r28;
    r5 = r31;
    ctx->lr = 0x00024E48u;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[8] = r8; ctx->gpr[10] = r10;
    ctx->fpr[0] = f0; ctx->fpr[1] = f1; ctx->fpr[2] = f2; ctx->fpr[12] = f12; ctx->fpr[13] = f13;
    ctx->cr = cr;
    func_00024818(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r3 = (uint32_t)ctx->gpr[3]; r4 = (uint32_t)ctx->gpr[4]; r5 = (uint32_t)ctx->gpr[5];
    r8 = (uint32_t)ctx->gpr[8]; r9 = (uint32_t)ctx->gpr[9]; r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11];
    f0 = ctx->fpr[0]; f1 = ctx->fpr[1]; f2 = ctx->fpr[2]; f12 = ctx->fpr[12]; f13 = ctx->fpr[13];
    cr = ctx->cr;
    r29 = pnh_ld8(vmb, r27 + 0xCu);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r29, 0);
    if ((cr & 2u) == 0u) goto loc_00024D28;
    r0_64 = pnh_ld64(vmb, r31 + 0x10u);
    r9 = (uint32_t)ppc_rldicl(r0_64, 1, 63);
    cr = (cr & ~(0xFu << 28)) | (pnh_cr_s32((int32_t)r9, 0) << 28);
    if ((cr & (2u << 28)) != 0u) goto loc_00024B94;
    { uint32_t tmp = pnh_ld32(vmb, r31 + 0x28u); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
    f13 = ppu_fp_single(ppu_fsub_f(f31, f30));
    f0 = ppu_fp_single(ppu_fsub_f(f31, f0));
    { uint32_t tmp = pnh_ld32(vmb, r28 + 4u); float ftmp; memcpy(&ftmp, &tmp, 4); f12 = ftmp; }
    r3 = pnh_ld32(vmb, r31 + 0u);
    r4 = 0;
    f0 = ppu_fp_single(ppu_fmul_f(f0, f12));
    f0 = ppu_fp_single(ppu_fdiv_f(f0, f13));
    { float ftmp = (float)f0; uint32_t tmp; memcpy(&tmp, &ftmp, 4); pnh_st32(vmb, r27 + 0x10u, tmp); }
    ctx->lr = 0x00024E8Cu;
    ctx->gpr[0] = r0_64; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[9] = r9;
    ctx->fpr[0] = f0; ctx->fpr[12] = f12; ctx->fpr[13] = f13; ctx->cr = cr;
    func_00020F98(ctx); DRAIN_TRAMPOLINE(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r3 = (uint32_t)ctx->gpr[3]; r4 = (uint32_t)ctx->gpr[4]; r5 = (uint32_t)ctx->gpr[5];
    r8 = (uint32_t)ctx->gpr[8]; r9 = (uint32_t)ctx->gpr[9]; r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11];
    f0 = ctx->fpr[0]; f1 = ctx->fpr[1]; f2 = ctx->fpr[2]; f12 = ctx->fpr[12]; f13 = ctx->fpr[13];
    cr = ctx->cr;
    r0 = pnh_ld8(vmb, r27 + 0xCu);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_00024B94;
loc_00024E9C:
    r0 = pnh_ld32(vmb, r27 + 0u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_00024C50;
    r9 = pnh_ld32(vmb, r27 + 4u);
    pnh_st8(vmb, r27 + 0xCu, (uint8_t)r29);
    r10 = r9 + 1u;
    pnh_st32(vmb, r27 + 4u, r10);
    r0 = pnh_ld32(vmb, r26 + 4u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, (int32_t)r10);
    if ((cr & 4u) != 0u) goto loc_00024B10;
    goto loc_00024C50;
loc_00024EC8:
    r9 = pnh_ld32(vmb, r30 + 0xFFFF8000u);
    { uint32_t tmp = pnh_ld32(vmb, r9 + 0x28u); float ftmp; memcpy(&ftmp, &tmp, 4); f28 = ftmp; }
    goto loc_00024AEC;
loc_00024ED4:
    f1 = f30;
    r3 = r25;
    f2 = f31;
    r4 = r28;
    r5 = r31;
    ctx->lr = 0x00024EECu;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[8] = r8; ctx->gpr[10] = r10;
    ctx->fpr[0] = f0; ctx->fpr[1] = f1; ctx->fpr[2] = f2; ctx->fpr[12] = f12; ctx->fpr[13] = f13;
    ctx->cr = cr;
    func_00024818(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r3 = (uint32_t)ctx->gpr[3]; r4 = (uint32_t)ctx->gpr[4]; r5 = (uint32_t)ctx->gpr[5];
    r8 = (uint32_t)ctx->gpr[8]; r9 = (uint32_t)ctx->gpr[9]; r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11];
    f0 = ctx->fpr[0]; f1 = ctx->fpr[1]; f2 = ctx->fpr[2]; f12 = ctx->fpr[12]; f13 = ctx->fpr[13];
    cr = ctx->cr;
    r29 = pnh_ld8(vmb, r27 + 0xCu);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r29, 0);
    if ((cr & 2u) == 0u) goto loc_00024D28;
    r0_64 = pnh_ld64(vmb, r31 + 0x10u);
    r9 = (uint32_t)ppc_rldicl(r0_64, 1, 63);
    cr = (cr & ~(0xFu << 28)) | (pnh_cr_s32((int32_t)r9, 0) << 28);
    if ((cr & (2u << 28)) != 0u) goto loc_00024DB4;
    { uint32_t tmp = pnh_ld32(vmb, r31 + 0x28u); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
    f12 = ppu_fp_single(ppu_fsub_f(f31, f30));
    f0 = ppu_fp_single(ppu_fsub_f(f31, f0));
    { uint32_t tmp = pnh_ld32(vmb, r28 + 4u); float ftmp; memcpy(&ftmp, &tmp, 4); f13 = ftmp; }
    r3 = pnh_ld32(vmb, r31 + 0u);
    r4 = 0;
    f0 = ppu_fp_single(ppu_fmul_f(f0, f13));
    f0 = ppu_fp_single(ppu_fdiv_f(f0, f12));
    { float ftmp = (float)f0; uint32_t tmp; memcpy(&tmp, &ftmp, 4); pnh_st32(vmb, r27 + 0x10u, tmp); }
    ctx->lr = 0x00024F30u;
    ctx->gpr[0] = r0_64; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[9] = r9;
    ctx->fpr[0] = f0; ctx->fpr[12] = f12; ctx->fpr[13] = f13; ctx->cr = cr;
    func_00020F98(ctx); DRAIN_TRAMPOLINE(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r3 = (uint32_t)ctx->gpr[3]; r4 = (uint32_t)ctx->gpr[4]; r5 = (uint32_t)ctx->gpr[5];
    r8 = (uint32_t)ctx->gpr[8]; r9 = (uint32_t)ctx->gpr[9]; r10 = (uint32_t)ctx->gpr[10]; r11 = (uint32_t)ctx->gpr[11];
    f0 = ctx->fpr[0]; f1 = ctx->fpr[1]; f2 = ctx->fpr[2]; f12 = ctx->fpr[12]; f13 = ctx->fpr[13];
    cr = ctx->cr;
    r0 = pnh_ld8(vmb, r27 + 0xCu);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_00024DB4;
    goto loc_00024E9C;
}

/* ===========================================================================
 * 7r. func_0025AA18 -- per-frame object submit helper (Wave 71 profile 0.9%
 *     of main thread; 46 lifted lines, 2 helper calls).
 * =========================================================================*/
static inline int ppu_native_0025AA18(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint64_t r30_0 = ctx->gpr[30], r31_0 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint32_t r1 = (uint32_t)r1_0 - 0x80u;
    pnh_st64(vmb, (uint32_t)r1_0 - 0x80u, r1_0);
    uint32_t r0 = 0, r4 = 0, r9 = 0, r30 = 0, r31 = 0;
    r9 = pnh_ld32(vmb, r3_0 + 8u);
    r30 = pnh_ld32(vmb, (uint32_t)ctx->gpr[2] + 0xFFFF83D4u);
    r4 = pnh_ld32(vmb, r9 + 0x50u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r4, 0);
    r4 = (uint32_t)ppc_rldicl(r4, 0, 56);
    if ((cr & 4u) == 0u) goto loc_0025AA54;
    ctx->gpr[3] = pnh_ld32(vmb, r9 + 0x4Cu);
    ctx->gpr[5] = pnh_ld32(vmb, r30 + 0xFFFF802Cu);
    ctx->lr = 0x0025AA50u;
    ctx->gpr[1] = r1; ctx->gpr[4] = r4; ctx->cr = cr;
    func_003D6130(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r9 = (uint32_t)ctx->gpr[9]; cr = ctx->cr;
loc_0025AA54:
    r31 = pnh_ld32(vmb, r30 + 0xFFFF8008u);
    r4 = 0;
    r0 = pnh_ld32(vmb, r31 + 0x7D4u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_0025AA80;
    r9 = pnh_ld32(vmb, r30 + 0xFFFF8028u);
    ctx->gpr[3] = pnh_ld32(vmb, r9 + 0u);
    ctx->lr = 0x0025AA74u;
    ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[4] = r4; ctx->gpr[9] = r9; ctx->cr = cr;
    func_0041A1B0(ctx); DRAIN_TRAMPOLINE(ctx);
    r1 = (uint32_t)ctx->gpr[1]; r4 = (uint32_t)ctx->gpr[4]; r9 = (uint32_t)ctx->gpr[9]; cr = ctx->cr;
    r0 = 0;
    pnh_st32(vmb, r31 + 0x7D4u, 0u);
loc_0025AA80:
    {
        const uint64_t lr2 = lr64;
        ctx->lr = lr2;
        ctx->gpr[0] = lr2;
    }
    ctx->gpr[1] = r1_0;
    ctx->gpr[4] = r4; ctx->gpr[9] = r9;
    ctx->cr = cr;
    return 1;
}

/* ===========================================================================
 * 7s. func_003F3B28 -- retry loop with 3 helper calls (Wave 71 profile 0.6%
 *     of main thread; 83 lifted lines).
 * =========================================================================*/
static inline int ppu_native_003F3B28(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint64_t r28_0 = ctx->gpr[28], r29_0 = ctx->gpr[29], r30_0 = ctx->gpr[30], r31_0 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint32_t r1 = (uint32_t)r1_0 - 0x90u;
    pnh_st64(vmb, (uint32_t)r1_0 - 0x90u, r1_0);
    uint32_t r0 = 0, r3 = r3_0, r28 = r3_0, r29 = 0, r30 = 0, r31 = r3_0;
    r0 = pnh_ld32(vmb, r3 + 0xCCu);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    r30 = pnh_ld32(vmb, (uint32_t)ctx->gpr[2] + 0xFFFF868Cu);
    if ((cr & 2u) != 0u) goto loc_003F3B64;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 2);
    if ((cr & 2u) != 0u) goto loc_003F3B88;
loc_003F3B64:
    {
        const uint64_t lr2 = lr64;
        ctx->lr = lr2;
        ctx->gpr[0] = lr2;
    }
    ctx->gpr[1] = r1_0;
    ctx->cr = cr;
    return 1;
loc_003F3B88:
    r0 = pnh_ld32(vmb, r3 + 0xBCu);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_003F3B64;
    r29 = 0x000F423Fu;
    ctx->lr = 0x003F3BA0u;
    ctx->gpr[1] = r1; ctx->cr = cr;
    func_003F38F0(ctx);
    cr = ctx->cr;
loc_003F3BA0:
    r3 = r28;
    r29 = r29 - 1u;
    ctx->lr = 0x003F3BACu;
    ctx->gpr[3] = r3; ctx->cr = cr;
    func_003F3890(ctx);
    cr = ctx->cr;
    r3 = (uint32_t)ctx->gpr[3]; r0 = ppc_rlwinm(r3, 0, 24, 31);
    r3 = r28;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) == 0u) goto loc_003F3C04;
loc_003F3BBC:
    ctx->lr = 0x003F3BC0u;
    ctx->gpr[3] = r3; ctx->cr = cr;
    func_003F38F0(ctx);
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r29, -1);
    if ((cr & 2u) == 0u) goto loc_003F3BA0;
    ctx->gpr[4] = pnh_ld32(vmb, r31 + 0xC8u);
    r29 = 0x000F4240u;
    ctx->gpr[5] = pnh_ld32(vmb, r31 + 0xC0u);
    ctx->gpr[6] = pnh_ld32(vmb, r31 + 0xBCu);
    r3 = pnh_ld32(vmb, r30 + 0xFFFF8004u);
    r29 = r29 - 1u;
    ctx->lr = 0x003F3BE8u;
    ctx->gpr[3] = r3; ctx->cr = cr;
    func_0044F918(ctx);
    cr = ctx->cr;
    r3 = r28;
    ctx->lr = 0x003F3BF4u;
    ctx->gpr[3] = r3;
    func_003F3890(ctx);
    cr = ctx->cr;
    r3 = (uint32_t)ctx->gpr[3]; r0 = ppc_rlwinm(r3, 0, 24, 31);
    r3 = r28;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_003F3BBC;
loc_003F3C04:
    r0 = 0;
    pnh_st32(vmb, r31_0 + 0xCCu, 0u);
    {
        const uint64_t lr2 = lr64;
        ctx->lr = lr2;
        ctx->gpr[0] = lr2;
    }
    ctx->gpr[1] = r1_0;
    ctx->gpr[3] = r3;
    ctx->cr = cr;
    return 1;
}

/* ===========================================================================
 * 7t. func_00114BC0 -- per-entry SIMD transform loop (Wave 71 profile 0.6% of
 *     main thread; 293 lifted lines, 1 call to native 00385700).  Keeps the
 *     callee-saved v26..v31 in locals and skips the call-site ctx->vr stores
 *     and reloads because native 00385700 never touches vector registers.
 * =========================================================================*/
static inline int ppu_native_00114BC0(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint64_t r21_0 = ctx->gpr[21], r22_0 = ctx->gpr[22], r23_0 = ctx->gpr[23];
    const uint64_t r24_0 = ctx->gpr[24], r25_0 = ctx->gpr[25], r26_0 = ctx->gpr[26];
    const uint64_t r27_0 = ctx->gpr[27], r28_0 = ctx->gpr[28], r29_0 = ctx->gpr[29];
    const uint64_t r30_0 = ctx->gpr[30], r31_0 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint32_t r1 = (uint32_t)r1_0 - 0x1F0u;
    pnh_st64(vmb, (uint32_t)r1_0 - 0x1F0u, r1_0);
    __m128i v0 = _mm_setzero_si128();
    __m128i v1 = _mm_setzero_si128();
    __m128i v2 = _mm_setzero_si128();
    __m128i v3 = _mm_setzero_si128();
    __m128i v4 = _mm_setzero_si128();
    __m128i v5 = _mm_setzero_si128();
    __m128i v6 = _mm_setzero_si128();
    __m128i v7 = _mm_setzero_si128();
    __m128i v8 = _mm_setzero_si128();
    __m128i v9 = _mm_setzero_si128();
    __m128i v10 = _mm_setzero_si128();
    __m128i v11 = _mm_setzero_si128();
    __m128i v12 = _mm_setzero_si128();
    __m128i v13 = _mm_setzero_si128();
    __m128i v19 = _mm_setzero_si128();
    __m128i v26 = _mm_load_si128((const __m128i*)&ctx->vr[26]);
    __m128i v27 = _mm_load_si128((const __m128i*)&ctx->vr[27]);
    __m128i v28 = _mm_load_si128((const __m128i*)&ctx->vr[28]);
    __m128i v29 = _mm_load_si128((const __m128i*)&ctx->vr[29]);
    __m128i v30 = _mm_load_si128((const __m128i*)&ctx->vr[30]);
    __m128i v31 = _mm_load_si128((const __m128i*)&ctx->vr[31]);
    pnh_stvx16(vmb, r1 + 0x130u, &v26);
    pnh_stvx16(vmb, r1 + 0x140u, &v27);
    pnh_stvx16(vmb, r1 + 0x150u, &v28);
    pnh_stvx16(vmb, r1 + 0x160u, &v29);
    pnh_stvx16(vmb, r1 + 0x170u, &v30);
    pnh_stvx16(vmb, r1 + 0x180u, &v31);
    pnh_st64(vmb, r1 + 0x1E0u, r30_0);
    uint32_t r30 = pnh_ld32(vmb, (uint32_t)ctx->gpr[2] + 0xFFFF81F4u);
    pnh_st64(vmb, r1 + 0x200u, lr64);
    pnh_st64(vmb, r1 + 0x1B0u, r24_0);
    pnh_st64(vmb, r1 + 0x1B8u, r25_0);
    pnh_st64(vmb, r1 + 0x1D8u, r29_0);
    uint32_t r9 = pnh_ld32(vmb, r30 + 0xFFFF8020u);
    pnh_st64(vmb, r1 + 0x198u, r21_0);
    pnh_st64(vmb, r1 + 0x1A0u, r22_0);
    pnh_st64(vmb, r1 + 0x1A8u, r23_0);
    pnh_st64(vmb, r1 + 0x1C0u, r26_0);
    pnh_st64(vmb, r1 + 0x1C8u, r27_0);
    pnh_st64(vmb, r1 + 0x1D0u, r28_0);
    pnh_st64(vmb, r1 + 0x1E8u, r31_0);
    double f0 = 0, f12 = 0, f13 = 0;
    { uint32_t tmp = pnh_ld32(vmb, r9 + 0x28u); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
    uint32_t r3 = r3_0, r29 = r3_0 + 0x20u;
    uint32_t r21 = 0, r22 = 0, r23 = 0, r26 = 0, r27 = 0, r28 = 0, r31 = 0;
    f13 = -f0;
    uint32_t r11 = pnh_ld32(vmb, r30 + 0xFFFF8058u);
    {
        float ftmp = (float)f0; uint32_t tmp; memcpy(&tmp, &ftmp, 4);
        pnh_st32(vmb, r1 + 0x120u, tmp);
        uint64_t ea = (uint64_t)(r1 + 0x120u) & ~3ULL;
        uint32_t _w;
        if (PNH_LIKELY((r1 & 3u) == 0u)) _w = PNH_BSWAP32(tmp);
        else memcpy(&_w, vmb + (uint32_t)ea, 4);
        v0 = v241_lane32(_w, (uint32_t)(ea & 15) >> 2);
    }
    uint32_t r24 = r3_0;
    uint32_t r25 = r3_0;
    v12 = _mm_loadu_si128((const __m128i*)(vmb + (r11 & ~0xFu)));
    r11 = pnh_ld32(vmb, r29 + 4u);
    v13 = v241_vperm(v13, v0, v12);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r11, 0);
    {
        float ftmp = (float)f13; uint32_t tmp; memcpy(&tmp, &ftmp, 4);
        pnh_st32(vmb, r1 + 0x120u, tmp);
        uint64_t ea = (uint64_t)(r1 + 0x120u) & ~3ULL;
        uint32_t _w;
        if (PNH_LIKELY((r1 & 3u) == 0u)) _w = PNH_BSWAP32(tmp);
        else memcpy(&_w, vmb + (uint32_t)ea, 4);
        v0 = v241_lane32(_w, (uint32_t)(ea & 15) >> 2);
    }
    v1 = v241_vperm(v1, v0, v12);
    v12 = _mm_shuffle_epi32(v13, 0x00);
    v13 = _mm_shuffle_epi32(v1, 0x00);
    v29 = v12;
    v30 = v13;
    if ((cr & 4u) == 0u) goto loc_00114ED8;
    v1 = _mm_set1_epi32(0x01000000);
    v0 = _mm_setzero_si128();
    v31 = _mm_setzero_si128();
    v0 = _mm_alignr_epi8(v1, v0, 4);
    v26 = _mm_set1_epi32(-1);
    v27 = _mm_alignr_epi8(v26, v31, 4);
    r28 = 0x10u; r27 = 0x20u;
    v28 = v241_i(_mm_cvtepi32_ps(v241_bs(v0)));
    r26 = 0x110u;
    r23 = r1 + 0xC0u; r22 = r1 + 0xA0u; r21 = r1 + 0xE0u;
    goto loc_00114CD4;
loc_00114CC8:
    r31 = r31 + 1u;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r11, (int32_t)r31);
    if ((cr & 4u) == 0u) goto loc_00114ED8;
loc_00114CD4:
    {
        uint32_t r0 = pnh_ld32(vmb, r29 + 0u);
        r9 = ppc_rlwinm(r31, 5, 0, 26);
        r9 = r9 + r0;
        const uint32_t next_slot = (uint32_t)(r9 + 0x20u);
        if (next_slot > r9 && next_slot < 0xE0000000u)
            pnh_prefetch_t0(vmb + next_slot);
        r0 = pnh_ld8(vmb, r9 + 0u);
        r0 = ppc_rlwinm(r0, 0, 25, 25);
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
        if ((cr & 2u) == 0u) goto loc_00114CC8;
    }
    {
        uint32_t r8 = pnh_ld32(vmb, r9 + 0x10u);
        uint32_t r0 = 0x90u;
        v19 = _mm_alignr_epi8(v31, v26, 4);
        r3 = r23;
        r31 = r31 + 1u;
        r11 = pnh_ld32(vmb, r8 + 0xCu);
        r9 = r11 + 0x10u;
        r11 = r11 + 0x1Cu;
        { uint32_t tmp = pnh_ld32(vmb, r9 + 0u); float ftmp; memcpy(&ftmp, &tmp, 4); f13 = ftmp; }
        { uint32_t tmp = pnh_ld32(vmb, r9 + 4u); float ftmp; memcpy(&ftmp, &tmp, 4); f12 = ftmp; }
        { uint32_t tmp = pnh_ld32(vmb, r9 + 8u); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
        r9 = 0x80u;
        uint32_t w13a, w12a, w0a;
        { float ftmp = (float)f13; memcpy(&w13a, &ftmp, 4); pnh_st32(vmb, r1 + 0x90u, w13a); }
        { float ftmp = (float)f12; memcpy(&w12a, &ftmp, 4); pnh_st32(vmb, r1 + 0x94u, w12a); }
        { float ftmp = (float)f0; uint32_t tmp; memcpy(&tmp, &ftmp, 4); w0a = tmp; pnh_st32(vmb, r1 + 0x9Cu, tmp); }
        { float ftmp = (float)f0; uint32_t tmp; memcpy(&tmp, &ftmp, 4); pnh_st32(vmb, r1 + 0x98u, tmp); }
        { uint32_t tmp = pnh_ld32(vmb, r11 + 0u); float ftmp; memcpy(&ftmp, &tmp, 4); f13 = ftmp; }
        { uint32_t tmp = pnh_ld32(vmb, r11 + 4u); float ftmp; memcpy(&ftmp, &tmp, 4); f12 = ftmp; }
        { uint32_t tmp = pnh_ld32(vmb, r11 + 8u); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
        uint32_t w0b, w13b, w12b;
        { float ftmp = (float)f0; uint32_t tmp; memcpy(&tmp, &ftmp, 4); w0b = tmp; pnh_st32(vmb, r1 + 0x8Cu, tmp); }
        { float ftmp = (float)f13; memcpy(&w13b, &ftmp, 4); pnh_st32(vmb, r1 + 0x80u, w13b); }
        { float ftmp = (float)f12; memcpy(&w12b, &ftmp, 4); pnh_st32(vmb, r1 + 0x84u, w12b); }
        { float ftmp = (float)f0; uint32_t tmp; memcpy(&tmp, &ftmp, 4); pnh_st32(vmb, r1 + 0x88u, tmp); }
        const uint64_t g10 = pnh_ld32(vmb, r8 + 0x14u);
        ctx->gpr[10] = g10;
        if (PNH_LIKELY((r1 & 0xFu) == 0u))
            v0 = _mm_setr_epi32((int)PNH_BSWAP32(w13a), (int)PNH_BSWAP32(w12a),
                                (int)PNH_BSWAP32(w0a),  (int)PNH_BSWAP32(w0a));
        else
            v0 = _mm_loadu_si128((const __m128i*)(vmb + ((r1 + r0) & ~0xFu)));
        r0 = 0xA0u;
        if (PNH_LIKELY((r1 & 0xFu) == 0u))
            v1 = _mm_setr_epi32((int)PNH_BSWAP32(w13b), (int)PNH_BSWAP32(w12b),
                                (int)PNH_BSWAP32(w0b),  (int)PNH_BSWAP32(w0b));
        else
            v1 = _mm_loadu_si128((const __m128i*)(vmb + ((r1 + r9) & ~0xFu)));
        r9 = 0xB0u;
        r11 = pnh_ld32(vmb, (uint32_t)g10 + 8u);
        pnh_stvx16(vmb, (r1 + r0) & ~0xFu, &v0);
        r0 = 0x30u;
        pnh_stvx16(vmb, (r1 + r9) & ~0xFu, &v1);
        r9 = pnh_ld32(vmb, (uint32_t)g10 + 0xCu);
        v13 = _mm_loadu_si128((const __m128i*)(vmb + ((r11 + r27) & ~0xFu)));
        v1 = _mm_loadu_si128((const __m128i*)(vmb + (r11 & ~0xFu)));
        v0 = _mm_loadu_si128((const __m128i*)(vmb + ((r11 + r28) & ~0xFu)));
        v10 = _mm_unpackhi_epi32(v1, v13);
        v12 = _mm_unpackhi_epi32(v0, v28);
        v1 = _mm_unpacklo_epi32(v1, v13);
        v0 = _mm_unpacklo_epi32(v0, v28);
        v8 = _mm_loadu_si128((const __m128i*)(vmb + (r9 & ~0xFu)));
        v13 = _mm_unpackhi_epi32(v10, v12);
        v10 = _mm_unpacklo_epi32(v10, v12);
        v9 = _mm_unpackhi_epi32(v1, v0);
        v1 = _mm_unpacklo_epi32(v1, v0);
        v11 = _mm_shuffle_epi32(v13, 0x00);
        v5 = _mm_shuffle_epi32(v10, 0x00);
        v0 = _mm_shuffle_epi32(v9, 0x00);
        v12 = _mm_shuffle_epi32(v1, 0x00);
        v11 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v8), v241_f(v11)), v241_f(v31)));
        v3 = _mm_shuffle_epi32(v13, 0x55);
        v4 = _mm_loadu_si128((const __m128i*)(vmb + ((r9 + r28) & ~0xFu)));
        v5 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v8), v241_f(v5)), v241_f(v31)));
        v0 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v8), v241_f(v0)), v241_f(v31)));
        v7 = _mm_shuffle_epi32(v9, 0x55);
        v8 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v8), v241_f(v12)), v241_f(v31)));
        v2 = _mm_shuffle_epi32(v1, 0x55);
        v6 = _mm_shuffle_epi32(v10, 0x55);
        v13 = _mm_shuffle_epi32(v13, 0xAA);
        v12 = _mm_loadu_si128((const __m128i*)(vmb + ((r9 + r27) & ~0xFu)));
        v9 = _mm_shuffle_epi32(v9, 0xAA);
        v1 = _mm_shuffle_epi32(v1, 0xAA);
        v10 = _mm_shuffle_epi32(v10, 0xAA);
        v3 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v4), v241_f(v3)), v241_f(v11)));
        v6 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v4), v241_f(v6)), v241_f(v5)));
        v7 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v4), v241_f(v7)), v241_f(v0)));
        v0 = _mm_loadu_si128((const __m128i*)(vmb + ((r9 + r0) & ~0xFu)));
        v4 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v4), v241_f(v2)), v241_f(v8)));
        r0 = 0xF0u;
        r9 = 0x100u;
        v13 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v13)), v241_f(v3)));
        v10 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v10)), v241_f(v6)));
        v9 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v9)), v241_f(v7)));
        v12 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v1)), v241_f(v4)));
        v13 = v241_i(_mm_add_ps(v241_f(v13), v241_f(v0)));
        pnh_stvx16(vmb, (r1 + r0) & ~0xFu, &v9);
        r0 = 0xE0u;
        pnh_stvx16(vmb, (r1 + r9) & ~0xFu, &v10);
        pnh_stvx16(vmb, (r1 + r0) & ~0xFu, &v12);
        r0 = 0x70u;
        pnh_stvx16(vmb, (r1 + r26) & ~0xFu, &v13);
        r9 = pnh_ld32(vmb, r8 + 0xCu);
        r11 = pnh_ld32(vmb, r30 + 0xFFFF805Cu);
        r9 = r9 + 0x28u;
        r9 = r9;
        v0 = _mm_loadu_si128((const __m128i*)(vmb + (r11 & ~0xFu)));
        v8 = _mm_shuffle_epi32(v0, 0x00);
        { uint32_t tmp = pnh_ld32(vmb, r9 + 0u); float ftmp; memcpy(&ftmp, &tmp, 4); f13 = ftmp; }
        { uint32_t tmp = pnh_ld32(vmb, r9 + 4u); float ftmp; memcpy(&ftmp, &tmp, 4); f12 = ftmp; }
        { uint32_t tmp = pnh_ld32(vmb, r9 + 8u); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
        uint32_t w0c, w13c, w12c;
        { float ftmp = (float)f0; uint32_t tmp; memcpy(&tmp, &ftmp, 4); w0c = tmp; pnh_st32(vmb, r1 + 0x7Cu, tmp); }
        { float ftmp = (float)f13; memcpy(&w13c, &ftmp, 4); pnh_st32(vmb, r1 + 0x70u, w13c); }
        { float ftmp = (float)f12; memcpy(&w12c, &ftmp, 4); pnh_st32(vmb, r1 + 0x74u, w12c); }
        { float ftmp = (float)f0; uint32_t tmp; memcpy(&tmp, &ftmp, 4); pnh_st32(vmb, r1 + 0x78u, tmp); }
        if (PNH_LIKELY((r1 & 0xFu) == 0u))
            v0 = _mm_setr_epi32((int)PNH_BSWAP32(w13c), (int)PNH_BSWAP32(w12c),
                                (int)PNH_BSWAP32(w0c),  (int)PNH_BSWAP32(w0c));
        else
            v0 = _mm_loadu_si128((const __m128i*)(vmb + ((r1 + r0) & ~0xFu)));
        v0 = _mm_and_si128(v0, v19);
        v1 = _mm_shuffle_epi32(v0, 0x00);
        v11 = _mm_shuffle_epi32(v0, 0x55);
        v0 = _mm_shuffle_epi32(v0, 0xAA);
        v12 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v1)), v241_f(v31)));
        v9 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v9), v241_f(v11)), v241_f(v12)));
        v10 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v10), v241_f(v0)), v241_f(v9)));
        v13 = v241_i(_mm_add_ps(v241_f(v13), v241_f(v10)));
        v13 = _mm_or_si128(_mm_andnot_si128(v27, v13), _mm_and_si128(v8, v27));
        pnh_stvx16(vmb, (r1 + r26) & ~0xFu, &v13);
        ctx->lr = 0x00114EACu;
        ctx->gpr[1] = r1; ctx->gpr[3] = r3;
        ctx->gpr[4] = r22; ctx->gpr[5] = r21;
        ctx->fpr[0] = f0; ctx->fpr[12] = f12; ctx->fpr[13] = f13; ctx->cr = cr;
        func_00385700(ctx);
        f0 = ctx->fpr[0]; f13 = ctx->fpr[13];
        r11 = pnh_ld32(vmb, r29 + 4u);
        r0 = 0xD0u; r9 = 0xC0u;
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r11, (int32_t)r31);
        v1 = _mm_loadu_si128((const __m128i*)(vmb + ((r1 + r0) & ~0xFu)));
        v0 = _mm_loadu_si128((const __m128i*)(vmb + ((r1 + r9) & ~0xFu)));
        v30 = v241_i(v241_vmax(v241_f(v30), v241_f(v1)));
        v29 = v241_i(v241_vmin(v241_f(v29), v241_f(v0)));
        if ((cr & 4u) != 0u) goto loc_00114CD4;
    }
loc_00114ED8:
    {
        r9 = r25 + 0x50u;
        pnh_st8(vmb, r24 + 0x98u, 1u);
        r11 = r9;
        pnh_stvx16(vmb, r9 & ~0xFu, &v29);
        r9 = 0x10u;
        pnh_stvx16(vmb, (r11 + r9) & ~0xFu, &v30);
        const uint64_t lr2 = pnh_ld64(vmb, r1 + 0x200u);
        ctx->lr = lr2;
        ctx->gpr[0] = lr2;
    }
    ctx->gpr[1] = r1_0;
    ctx->gpr[9] = r9; ctx->gpr[11] = r11;
    ctx->fpr[0] = f0; ctx->fpr[13] = f13; ctx->cr = cr;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    _mm_store_si128((__m128i*)&ctx->vr[1], v1);
    _mm_store_si128((__m128i*)&ctx->vr[12], v12);
    _mm_store_si128((__m128i*)&ctx->vr[13], v13);
    return 1;
}

/* ===========================================================================
 * 7u. func_003243F8 -- 3-slot intrusive list drain / indirect-call driver
 *     (Wave 74 profile 1.0% of main thread; 359 lifted lines, 4 direct calls
 *     + 1 indirect call site).  Keeps callee-saved r24..r31 in locals and
 *     skips their ctx->gpr traffic; the dead block after the epilogue is a
 *     separate function (func_00324620) and is not part of this entry.
 * =========================================================================*/
static inline int ppu_native_003243F8(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint32_t r1_0 = (uint32_t)ctx->gpr[1];
    const uint32_t r2_0 = (uint32_t)ctx->gpr[2];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r7_0 = (uint32_t)ctx->gpr[7];
    const uint32_t r8_0 = (uint32_t)ctx->gpr[8];
    const uint32_t r10_0 = (uint32_t)ctx->gpr[10];
    const uint32_t r11_0 = (uint32_t)ctx->gpr[11];
    const uint32_t r24_0 = (uint32_t)ctx->gpr[24];
    const uint32_t r25_0 = (uint32_t)ctx->gpr[25];
    const uint32_t r26_0 = (uint32_t)ctx->gpr[26];
    const uint32_t r27_0 = (uint32_t)ctx->gpr[27];
    const uint32_t r28_0 = (uint32_t)ctx->gpr[28];
    const uint32_t r29_0 = (uint32_t)ctx->gpr[29];
    const uint32_t r30_0 = (uint32_t)ctx->gpr[30];
    const uint32_t r31_0 = (uint32_t)ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;

    uint32_t r1 = r1_0 - 0xB0u;
    pnh_st64(vmb, r1, (uint64_t)r1_0);
    pnh_st64(vmb, r1 + 0x70u, (uint64_t)r24_0);
    pnh_st64(vmb, r1 + 0x78u, (uint64_t)r25_0);
    pnh_st64(vmb, r1 + 0x80u, (uint64_t)r26_0);
    pnh_st64(vmb, r1 + 0x88u, (uint64_t)r27_0);
    pnh_st64(vmb, r1 + 0x90u, (uint64_t)r28_0);
    pnh_st64(vmb, r1 + 0x98u, (uint64_t)r29_0);
    pnh_st64(vmb, r1 + 0xA0u, (uint64_t)r30_0);
    pnh_st64(vmb, r1 + 0xA8u, (uint64_t)r31_0);
    pnh_st64(vmb, r1 + 0xC0u, lr64);

    uint32_t r0 = 0, r2 = r2_0, r3 = r3_0, r7 = r7_0, r8 = r8_0, r9 = 0, r10 = r10_0, r11 = r11_0;
    uint64_t ctr_l = 0;
    uint32_t r24 = r3_0;
    uint32_t r25, r26, r27 = 0, r28, r29, r30, r31;
    r9 = r3_0 + 0x10000u;
    r26 = r3_0 + 0xBACCu;
    r30 = pnh_ld32(vmb, r2_0 - 0x7B48u);
    r28 = r9;
    r25 = r9;
    pnh_st32(vmb, r9 - 0x4540u, 0u);

loc_0032444C:
    r31 = r26;
    r0 = pnh_ld32(vmb, r31 + 4u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 4u) == 0u) goto loc_0032457C;
    r29 = 0;
    goto loc_003244A8;

loc_00324468:
    r9 = r8;
    r29 = r29 + 1u;
    r3 = r9;
    r0 = pnh_ld32(vmb, r9 + 4u);
    pnh_st32(vmb, r28 - 0x453Cu, r0);
    r11 = pnh_ld32(vmb, r9 + 0u);
    r10 = pnh_ld32(vmb, r11 + 8u);
    r0 = pnh_ld32(vmb, r10 + 0u);
    pnh_st64(vmb, r1 + 0x28u, (uint64_t)r2);
    ctx->ctr = r0;
    r2 = pnh_ld32(vmb, r10 + 4u);
    ctx->gpr[0] = r0;
    ctx->gpr[1] = r1;
    ctx->gpr[2] = r2;
    ctx->gpr[3] = r3;
    ctx->gpr[7] = r7;
    ctx->gpr[8] = r8;
    ctx->gpr[9] = r9;
    ctx->gpr[10] = r10;
    ctx->gpr[11] = r11;
    ctx->cr = cr;
    ps3_indirect_call(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r1 = (uint32_t)ctx->gpr[1];
    r7 = (uint32_t)ctx->gpr[7];
    r8 = (uint32_t)ctx->gpr[8];
    r9 = (uint32_t)ctx->gpr[9];
    r10 = (uint32_t)ctx->gpr[10];
    r11 = (uint32_t)ctx->gpr[11];
    cr = ctx->cr;
    r2 = 0x0078BFC0u;
    r0 = pnh_ld32(vmb, r31 + 4u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, (int32_t)r29);
    if ((cr & 4u) == 0u) goto loc_0032457C;

loc_003244A8:
    r0 = pnh_ld32(vmb, r31 + 0u);
    r7 = ppc_rlwinm(r29, 2, 0, 29);
    r9 = r0 + r7;
    r8 = pnh_ld32(vmb, r9 + 0u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r8, 0);
    if ((cr & 2u) == 0u) goto loc_00324468;
    r10 = pnh_ld32(vmb, r31 + 4u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r10, 0);
    if ((cr & 2u) != 0u) goto loc_00324530;
    r9 = ppc_rlwinm(r10, 2, 0, 29);
    r11 = r10 - 1u;
    r9 = r9 + r0;
    r9 = r9 - 4u;
    r11 = r11 + 1u;
    ctr_l = r11;
    ctx->ctr = ctr_l;
    r0 = pnh_ld32(vmb, r9 + 0u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_0032451C;
    goto loc_00324530;

loc_00324500:
    r9 = pnh_ld32(vmb, r31 + 0u);
    r9 = r11 + r9;
    r9 = r9 - 4u;
    r0 = pnh_ld32(vmb, r9 + 0u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) == 0u) { ctx->ctr = ctr_l; goto loc_00324530; }

loc_0032451C:
    r0 = r10 - 1u;
    r11 = ppc_rlwinm(r0, 2, 0, 29);
    pnh_st32(vmb, r31 + 4u, r0);
    r10 = r0;
    ctr_l = ctr_l - 1u;
    if (ctr_l != 0u) goto loc_00324500;
    ctx->ctr = 0u;

loc_00324530:
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r10, (int32_t)r29);
    if ((cr & 4u) == 0u) goto loc_0032457C;
    r9 = ppc_rlwinm(r10, 2, 0, 29);
    r11 = pnh_ld32(vmb, r31 + 0u);
    r9 = r9 + r11;
    r11 = r7 + r11;
    r9 = r9 - 4u;
    r0 = pnh_ld32(vmb, r9 + 0u);
    r10 = r0;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    r8 = r0;
    pnh_st32(vmb, r11 + 0u, r0);
    pnh_st32(vmb, r10 + 4u, r29);
    r9 = pnh_ld32(vmb, r31 + 4u);
    r9 = r9 - 1u;
    pnh_st32(vmb, r31 + 4u, r9);
    if ((cr & 2u) == 0u) goto loc_00324468;

loc_0032457C:
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r27, 0);
    if ((cr & 2u) != 0u) goto loc_003245F0;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r27, 1);
    if ((cr & 2u) != 0u) goto loc_0032460C;
    r27 = r27 + 1u;
    r26 = r26 + 0x14u;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r27, 2);
    pnh_st32(vmb, r25 - 0x4540u, r27);
    if ((cr & 4u) == 0u) goto loc_0032444C;
    r0 = 0xFFFFFFFFu;
    r3 = r24;
    pnh_st32(vmb, r25 - 0x453Cu, r0);
    ctx->lr = 0x003245B0u;
    ctx->gpr[1] = r1;
    ctx->gpr[2] = r2;
    ctx->gpr[3] = r3;
    ctx->gpr[7] = r7;
    ctx->gpr[8] = r8;
    ctx->gpr[10] = r10;
    ctx->gpr[11] = r11;
    ctx->cr = cr;
    func_002BF550(ctx);
    r1 = (uint32_t)ctx->gpr[1];
    r2 = (uint32_t)ctx->gpr[2];
    r7 = (uint32_t)ctx->gpr[7];
    r8 = (uint32_t)ctx->gpr[8];
    r9 = (uint32_t)ctx->gpr[9];
    r10 = (uint32_t)ctx->gpr[10];
    r11 = (uint32_t)ctx->gpr[11];
    cr = ctx->cr;
    r3 = pnh_ld32(vmb, r30 - 0x7FF8u);
    ctx->lr = 0x003245BCu;
    func_0010E5F0(ctx);
    r7 = (uint32_t)ctx->gpr[7];
    r8 = (uint32_t)ctx->gpr[8];
    r9 = (uint32_t)ctx->gpr[9];
    r10 = (uint32_t)ctx->gpr[10];
    r11 = (uint32_t)ctx->gpr[11];
    cr = ctx->cr;
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = r1_0;
    ctx->gpr[3] = r3;
    return 1;

loc_003245F0:
    r3 = pnh_ld32(vmb, r30 - 0x8000u);
    ctx->lr = 0x003245F8u;
    ctx->gpr[0] = r0;
    ctx->gpr[1] = r1;
    ctx->gpr[2] = r2;
    ctx->gpr[3] = r3;
    ctx->gpr[7] = r7;
    ctx->gpr[8] = r8;
    ctx->gpr[9] = r9;
    ctx->gpr[10] = r10;
    ctx->gpr[11] = r11;
    ctx->cr = cr;
    func_001DF328(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r1 = (uint32_t)ctx->gpr[1];
    r2 = (uint32_t)ctx->gpr[2];
    r7 = (uint32_t)ctx->gpr[7];
    r8 = (uint32_t)ctx->gpr[8];
    r9 = (uint32_t)ctx->gpr[9];
    r10 = (uint32_t)ctx->gpr[10];
    r11 = (uint32_t)ctx->gpr[11];
    cr = ctx->cr;
    goto loc_003245FC;

loc_0032460C:
    r3 = pnh_ld32(vmb, r30 - 0x7FFCu);
    ctx->lr = 0x00324614u;
    ctx->gpr[1] = r1;
    ctx->gpr[2] = r2;
    ctx->gpr[3] = r3;
    ctx->gpr[7] = r7;
    ctx->gpr[9] = r9;
    ctx->gpr[10] = r10;
    ctx->gpr[11] = r11;
    ctx->cr = cr;
    func_00181BD8(ctx);
    r1 = (uint32_t)ctx->gpr[1];
    r2 = (uint32_t)ctx->gpr[2];
    r7 = (uint32_t)ctx->gpr[7];
    r8 = (uint32_t)ctx->gpr[8];
    r9 = (uint32_t)ctx->gpr[9];
    r10 = (uint32_t)ctx->gpr[10];
    r11 = (uint32_t)ctx->gpr[11];
    cr = ctx->cr;

loc_003245FC:
    r27 = r27 + 1u;
    r26 = r26 + 0x14u;
    pnh_st32(vmb, r28 - 0x4540u, r27);
    goto loc_0032444C;
}

/* ===========================================================================
 * 7v. func_002235C0 -- command-list builder (Wave 74 profile 0.6% of main
 *     thread; 352 lifted lines, 4 direct calls + 1 indirect call site).
 *     Keeps callee-saved r15..r31 in locals and skips their ctx->gpr traffic;
 *     reads the caller's stack arguments at r1_0+0x84/0x8C/0x94/0x9C/0x74/0x7C.
 * =========================================================================*/
static inline int ppu_native_002235C0(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint32_t r1_0 = (uint32_t)ctx->gpr[1];
    const uint32_t r2_0 = (uint32_t)ctx->gpr[2];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r4_0 = (uint32_t)ctx->gpr[4];
    const uint32_t r5_0 = (uint32_t)ctx->gpr[5];
    const uint32_t r6_0 = (uint32_t)ctx->gpr[6];
    const uint32_t r7_0 = (uint32_t)ctx->gpr[7];
    const uint32_t r8_0 = (uint32_t)ctx->gpr[8];
    const uint32_t r9_0 = (uint32_t)ctx->gpr[9];
    const uint32_t r10_0 = (uint32_t)ctx->gpr[10];
    const uint32_t r15_0 = (uint32_t)ctx->gpr[15], r16_0 = (uint32_t)ctx->gpr[16];
    const uint32_t r17_0 = (uint32_t)ctx->gpr[17], r18_0 = (uint32_t)ctx->gpr[18];
    const uint32_t r19_0 = (uint32_t)ctx->gpr[19], r20_0 = (uint32_t)ctx->gpr[20];
    const uint32_t r21_0 = (uint32_t)ctx->gpr[21], r22_0 = (uint32_t)ctx->gpr[22];
    const uint32_t r23_0 = (uint32_t)ctx->gpr[23], r24_0 = (uint32_t)ctx->gpr[24];
    const uint32_t r25_0 = (uint32_t)ctx->gpr[25], r26_0 = (uint32_t)ctx->gpr[26];
    const uint32_t r27_0 = (uint32_t)ctx->gpr[27], r28_0 = (uint32_t)ctx->gpr[28];
    const uint32_t r29_0 = (uint32_t)ctx->gpr[29], r30_0 = (uint32_t)ctx->gpr[30];
    const uint32_t r31_0 = (uint32_t)ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = 0;
    uint32_t r0 = 0, r2 = r2_0, r3 = r3_0, r4 = 0, r6 = 0, r7 = 0, r8 = 0, r9 = 0, r10 = 0, r11 = 0;
    uint32_t r18 = 0, r21 = 0, r22 = 0, r23 = 0, r28 = 0, r31 = 0;

    uint32_t r1 = r1_0 - 0x130u;
    pnh_st64(vmb, r1, (uint64_t)r1_0);
    pnh_st64(vmb, r1 + 0x120u, (uint64_t)r30_0);
    uint32_t r30 = pnh_ld32(vmb, r2_0 - 0x7C88u);
    pnh_st64(vmb, r1 + 0xC8u, (uint64_t)r19_0);
    pnh_st64(vmb, r1 + 0x110u, (uint64_t)r28_0);
    pnh_st64(vmb, r1 + 0x118u, (uint64_t)r29_0);
    uint32_t r29 = pnh_ld32(vmb, r1 + 0x1BCu) + 0xCu;
    uint32_t r19 = pnh_ld32(vmb, r30 - 0x8000u);
    r28 = r19;
    pnh_st64(vmb, r1 + 0xB8u, (uint64_t)r17_0);
    uint32_t r17 = r3_0;
    r3 = r28;
    pnh_st64(vmb, r1 + 0xA8u, (uint64_t)r15_0);
    pnh_st64(vmb, r1 + 0xB0u, (uint64_t)r16_0);
    pnh_st64(vmb, r1 + 0xC0u, (uint64_t)r18_0);
    pnh_st64(vmb, r1 + 0xD0u, (uint64_t)r20_0);
    r18 = r7_0;
    uint32_t r16 = pnh_ld32(vmb, r1 + 0x1B4u);
    uint32_t r20 = r10_0;
    uint32_t r15 = pnh_ld32(vmb, r1 + 0x1C4u);
    pnh_st64(vmb, r1 + 0xD8u, (uint64_t)r21_0);
    pnh_st64(vmb, r1 + 0xE0u, (uint64_t)r22_0);
    pnh_st64(vmb, r1 + 0xE8u, (uint64_t)r23_0);
    r22 = r9_0;
    pnh_st64(vmb, r1 + 0xF0u, (uint64_t)r24_0);
    pnh_st64(vmb, r1 + 0xF8u, (uint64_t)r25_0);
    uint32_t r24 = r8_0;
    uint32_t r25 = r5_0;
    pnh_st64(vmb, r1 + 0x100u, (uint64_t)r26_0);
    pnh_st64(vmb, r1 + 0x108u, (uint64_t)r27_0);
    uint32_t r26 = r6_0;
    uint32_t r27 = r4_0;
    pnh_st64(vmb, r1 + 0x128u, (uint64_t)r31_0);
    pnh_st64(vmb, r1 + 0x140u, lr64);

    ctx->lr = 0x00223654u;
    ctx->gpr[1] = r1;
    ctx->gpr[3] = r3;
    func_00362588(ctx);

    r0 = ppc_rlwinm(r29, 2, 0, 29);
    r10 = ppc_rlwinm(r29, 4, 0, 27);
    r31 = 1;
    r10 = r10 - r0;
    r11 = 0;
    r0 = 5;
    r9 = 0x10;
    pnh_st32(vmb, r1 + 0x84u, r11);
    pnh_st32(vmb, r1 + 0x90u, r9);
    pnh_st32(vmb, r1 + 0x8Cu, r10);
    pnh_st32(vmb, r1 + 0x80u, r31);
    pnh_st32(vmb, r1 + 0x78u, r0);
    pnh_st32(vmb, r1 + 0x70u, r11);
    pnh_st32(vmb, r1 + 0x74u, r11);
    pnh_st32(vmb, r1 + 0x7Cu, r29);
    pnh_st32(vmb, r1 + 0x88u, r19);
    r11 = pnh_ld32(vmb, r28 + 0u);
    r3 = r28;
    r4 = r1 + 0x8Cu;
    r23 = r22;
    r21 = r20;
    r9 = pnh_ld32(vmb, r11 + 0u);
    r0 = pnh_ld32(vmb, r9 + 0u);
    pnh_st64(vmb, r1 + 0x28u, (uint64_t)r2_0);
    ctx->ctr = r0;
    r2 = pnh_ld32(vmb, r9 + 4u);
    ctx->gpr[0] = r0;
    ctx->gpr[2] = r2;
    ctx->gpr[3] = r3;
    ctx->gpr[4] = r4;
    ctx->gpr[9] = r9;
    ctx->gpr[10] = r10;
    ctx->gpr[11] = r11;
    ps3_indirect_call(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r2 = 0x0078BFC0u;
    r9 = pnh_ld32(vmb, r1 + 0x74u);
    r8 = 0x90u;
    r0 = ppc_rlwinm(r9, 2, 0, 29);
    r11 = ppc_rlwinm(r9, 4, 0, 27);
    r9 = r9 + 1u;
    r11 = r11 - r0;
    r0 = 0x140u;
    r3 = (uint32_t)ctx->gpr[3];
    r11 = r3 + r11;
    pnh_st32(vmb, r1 + 0x74u, r9);
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r24, 0);
    r28 = r3;
    pnh_st32(vmb, r11 + 0u, r0);
    pnh_st32(vmb, r11 + 8u, r31);
    r10 = pnh_ld32(vmb, r1 + 0x74u);
    pnh_st32(vmb, r11 + 4u, r27);
    r0 = ppc_rlwinm(r10, 2, 0, 29);
    r9 = ppc_rlwinm(r10, 4, 0, 27);
    r10 = r10 + 1u;
    r9 = r9 - r0;
    pnh_st32(vmb, r1 + 0x74u, r10);
    r9 = r3 + r9;
    pnh_st32(vmb, r9 + 8u, r31);
    pnh_st32(vmb, r9 + 0u, r8);
    r10 = pnh_ld32(vmb, r1 + 0x74u);
    pnh_st32(vmb, r9 + 4u, r25);
    r0 = ppc_rlwinm(r10, 2, 0, 29);
    r11 = ppc_rlwinm(r10, 4, 0, 27);
    r10 = r10 + 1u;
    r11 = r11 - r0;
    r0 = 0xC0u;
    r11 = r3 + r11;
    pnh_st32(vmb, r1 + 0x74u, r10);
    pnh_st32(vmb, r11 + 0u, r0);
    pnh_st32(vmb, r11 + 8u, r31);
    r10 = pnh_ld32(vmb, r1 + 0x74u);
    pnh_st32(vmb, r11 + 4u, r26);
    r0 = ppc_rlwinm(r10, 2, 0, 29);
    r9 = ppc_rlwinm(r10, 4, 0, 27);
    r11 = 0xA0u;
    r9 = r9 - r0;
    r10 = r10 + 1u;
    r9 = r3 + r9;
    r0 = 3;
    pnh_st32(vmb, r1 + 0x74u, r10);
    pnh_st32(vmb, r9 + 4u, r18);
    pnh_st32(vmb, r9 + 8u, r0);
    pnh_st32(vmb, r9 + 0u, r11);
    if ((cr & 2u) != 0u) goto loc_002237C8;
    r11 = pnh_ld32(vmb, r1 + 0x74u);
    r0 = ppc_rlwinm(r11, 2, 0, 29);
    r9 = ppc_rlwinm(r11, 4, 0, 27);
    r11 = r11 + 1u;
    r9 = r9 - r0;
    r0 = 0x2400u;
    r9 = r3 + r9;
    pnh_st32(vmb, r1 + 0x74u, r11);
    pnh_st32(vmb, r9 + 4u, r24);
    pnh_st32(vmb, r9 + 0u, r0);
    pnh_st32(vmb, r9 + 8u, r31);

loc_002237C8:
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r23, 0);
    if ((cr & 2u) != 0u) goto loc_002237FC;
    r9 = pnh_ld32(vmb, r1 + 0x74u);
    r11 = ppc_rlwinm(r9, 4, 0, 27);
    r0 = ppc_rlwinm(r9, 2, 0, 29);
    r9 = r9 + 1u;
    r11 = r11 - r0;
    pnh_st32(vmb, r1 + 0x74u, r9);
    r11 = r28 + r11;
    pnh_st32(vmb, r11 + 4u, r22);
    pnh_st32(vmb, r11 + 0u, r8);
    pnh_st32(vmb, r11 + 8u, r31);

loc_002237FC:
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r21, 0);
    if ((cr & 2u) != 0u) goto loc_00223840;
    r11 = pnh_ld32(vmb, r1 + 0x74u);
    r8 = pnh_ld16(vmb, r25 + 0x84u);
    r0 = ppc_rlwinm(r11, 2, 0, 29);
    r9 = ppc_rlwinm(r11, 4, 0, 27);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r8, 0);
    r9 = r9 - r0;
    r11 = r11 + 1u;
    r9 = r28 + r9;
    r0 = 0xD0u;
    pnh_st32(vmb, r1 + 0x74u, r11);
    pnh_st32(vmb, r9 + 4u, r20);
    pnh_st32(vmb, r9 + 0u, r0);
    pnh_st32(vmb, r9 + 8u, r31);
    if ((cr & 2u) == 0u) goto loc_002239D8;

loc_00223840:
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r16, 0);
    if ((cr & 2u) != 0u) goto loc_00223894;
    r8 = r16;
    r6 = 1;
    r7 = 0x30u;

loc_00223858:
    r11 = pnh_ld32(vmb, r1 + 0x74u);
    r10 = r8;
    r9 = ppc_rlwinm(r11, 4, 0, 27);
    r0 = ppc_rlwinm(r11, 2, 0, 29);
    r11 = r11 + 1u;
    r9 = r9 - r0;
    pnh_st32(vmb, r1 + 0x74u, r11);
    r9 = r28 + r9;
    pnh_st32(vmb, r9 + 4u, r8);
    r8 = pnh_ld32(vmb, r10 + 0x2Cu);
    pnh_st32(vmb, r9 + 8u, r6);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r8, 0);
    pnh_st32(vmb, r9 + 0u, r7);
    if ((cr & 2u) == 0u) goto loc_00223858;

loc_00223894:
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r15, 0);
    if ((cr & 2u) != 0u) goto loc_002238D4;
    r11 = pnh_ld32(vmb, r1 + 0x74u);
    r10 = pnh_ld32(vmb, r18 + 0x88u);
    r0 = ppc_rlwinm(r11, 2, 0, 29);
    r9 = ppc_rlwinm(r11, 4, 0, 27);
    r10 = ppc_rlwinm(r10, 5, 0, 26);
    r9 = r9 - r0;
    r11 = r11 + 1u;
    r9 = r28 + r9;
    r0 = 1;
    pnh_st32(vmb, r1 + 0x74u, r11);
    pnh_st32(vmb, r9 + 4u, r15);
    pnh_st32(vmb, r9 + 8u, r0);
    pnh_st32(vmb, r9 + 0u, r10);

loc_002238D4:
    r9 = pnh_ld32(vmb, r1 + 0x74u);
    r6 = 0;
    r4 = pnh_ld32(vmb, r30 - 0x7FECu);
    r7 = r28;
    r0 = ppc_rlwinm(r9, 2, 0, 29);
    r10 = ppc_rlwinm(r9, 4, 0, 27);
    r9 = r9 + 1u;
    r10 = r10 - r0;
    r0 = 3;
    r10 = r28 + r10;
    pnh_st32(vmb, r1 + 0x74u, r9);
    ctx->gpr[5] = 0;
    r8 = 0xFFFFFFFFu;
    r3 = r17;
    pnh_st32(vmb, r1 + 0x70u, r28);
    pnh_st32(vmb, r10 + 8u, r0);
    pnh_st32(vmb, r10 + 0u, r6);
    r9 = pnh_ld32(vmb, r1 + 0x74u);
    r0 = ppc_rlwinm(r9, 2, 0, 29);
    r11 = ppc_rlwinm(r9, 4, 0, 27);
    r9 = r9 + 1u;
    r11 = r11 - r0;
    r0 = pnh_ld32(vmb, r1 + 0x1CCu);
    pnh_st32(vmb, r1 + 0x74u, r9);
    r11 = r28 + r11;
    pnh_st32(vmb, r10 + 4u, r0);
    r0 = 2;
    r9 = 0x3F70u;
    pnh_st32(vmb, r11 + 8u, r0);
    pnh_st32(vmb, r11 + 0u, r9);
    pnh_st32(vmb, r11 + 4u, r6);
    r6 = pnh_ld32(vmb, r1 + 0x74u);
    ctx->lr = 0x00223964u;
    ctx->gpr[2] = r2;
    ctx->gpr[3] = r3;
    ctx->gpr[4] = r4;
    ctx->gpr[6] = (uint64_t)(int64_t)(int32_t)r6;
    ctx->gpr[7] = r7;
    ctx->gpr[8] = 0xFFFFFFFFFFFFFFFFULL;
    ctx->gpr[10] = r10;
    ctx->gpr[11] = r11;
    ctx->cr = cr;
    func_002CF5C8(ctx);
    r3 = r1 + 0x70u;
    ctx->lr = 0x00223970u;
    ctx->gpr[3] = r3;
    func_00483570(ctx);
    r3 = r19;
    ctx->lr = 0x0022397Cu;
    ctx->gpr[3] = r3;
    func_00362820(ctx);
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = r1_0;
    ctx->gpr[3] = r17;
    return 1;

loc_002239D8:
    r9 = pnh_ld32(vmb, r1 + 0x74u);
    r8 = ppc_rlwinm(r8, 4, 0, 27);
    r0 = ppc_rlwinm(r9, 2, 0, 29);
    r11 = ppc_rlwinm(r9, 4, 0, 27);
    r9 = r9 + 1u;
    r11 = r11 - r0;
    r0 = pnh_ld16(vmb, r25 + 0x86u);
    pnh_st32(vmb, r1 + 0x74u, r9);
    r11 = r28 + r11;
    r10 = ppc_rlwinm(r0, 4, 0, 27);
    r0 = ppc_rlwinm(r0, 2, 0, 29);
    r10 = r10 - r0;
    pnh_st32(vmb, r11 + 0u, r8);
    pnh_st32(vmb, r11 + 8u, r31);
    r8 = pnh_ld32(vmb, r1 + 0x74u);
    r10 = r10 + 0xFu;
    r0 = ppc_rlwinm(r8, 2, 0, 29);
    r9 = ppc_rlwinm(r8, 4, 0, 27);
    r10 = ppc_rlwinm(r10, 0, 0, 27);
    r9 = r9 - r0;
    r0 = pnh_ld32(vmb, r1 + 0x1A4u);
    r8 = r8 + 1u;
    r9 = r28 + r9;
    pnh_st32(vmb, r11 + 4u, r0);
    r0 = pnh_ld32(vmb, r1 + 0x1ACu);
    pnh_st32(vmb, r1 + 0x74u, r8);
    pnh_st32(vmb, r9 + 4u, r0);
    pnh_st32(vmb, r9 + 8u, r31);
    pnh_st32(vmb, r9 + 0u, r10);
    goto loc_00223840;
}

/* ===========================================================================
 * 7w. func_00323E40 -- SIMD matrix/transform block + 6 calls (Wave 76 profile
 *     0.8% of main thread; 251 lifted lines).  Keeps v0..v19 in locals and
 *     skips the dead ctx->vr stores before func_0041AF30 (leaf + trampoline
 *     never touch vector regs); restores r27..r31 at exit for exact ctx state.
 * =========================================================================*/
static inline int ppu_native_00323E40(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint32_t r1_0 = (uint32_t)ctx->gpr[1];
    const uint32_t r2_0 = (uint32_t)ctx->gpr[2];
    const uint32_t r3_0 = (uint32_t)ctx->gpr[3];
    const uint32_t r4_0 = (uint32_t)ctx->gpr[4];
    const uint32_t r27_0 = (uint32_t)ctx->gpr[27], r28_0 = (uint32_t)ctx->gpr[28];
    const uint32_t r29_0 = (uint32_t)ctx->gpr[29], r30_0 = (uint32_t)ctx->gpr[30];
    const uint32_t r31_0 = (uint32_t)ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;

    uint32_t r1 = r1_0 - 0xF0u;
    pnh_st64(vmb, r1, (uint64_t)r1_0);
    pnh_st64(vmb, r1 + 0xE8u, (uint64_t)r31_0);
    pnh_st64(vmb, r1 + 0x100u, lr64);
    pnh_st64(vmb, r1 + 0xC8u, (uint64_t)r27_0);
    pnh_st64(vmb, r1 + 0xD0u, (uint64_t)r28_0);
    pnh_st64(vmb, r1 + 0xE0u, (uint64_t)r30_0);
    pnh_st64(vmb, r1 + 0xD8u, (uint64_t)r29_0);
    uint32_t r31 = r3_0;
    uint32_t r27 = r4_0, r28 = r4_0;
    uint32_t r4 = pnh_ld32(vmb, r31 + 0x330u);
    uint32_t r5 = r27;
    uint32_t r30 = pnh_ld32(vmb, r2_0 - 0x7B4Cu);
    r4 = (uint32_t)(int32_t)r4;
    uint32_t r29 = r3_0;
    ctx->lr = 0x00323E84u;
    ctx->gpr[1] = r1;
    ctx->gpr[4] = (uint64_t)(int64_t)(int32_t)r4;
    ctx->gpr[5] = r5;
    ctx->gpr[27] = r27; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[30] = r30; ctx->gpr[31] = r31;
    func_00261360(ctx);
    cr = ctx->cr;
    r4 = pnh_ld32(vmb, r31 + 0x334u);
    uint32_t r3 = r31;
    r4 = (uint32_t)(int32_t)r4;
    r5 = r27;
    ctx->lr = 0x00323E9Cu;
    ctx->gpr[3] = r3;
    ctx->gpr[4] = (uint64_t)(int64_t)(int32_t)r4;
    ctx->gpr[5] = r5;
    func_00261748(ctx);
    cr = ctx->cr;
    r4 = pnh_ld32(vmb, r31 + 0x338u);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r4, 0);
    if ((cr & 8u) != 0u) goto loc_003240CC;

    {
        __m128i v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19;
        uint32_t r0, r6, r7, r8, r9, r10, r11;
        float f0, f12, f13;
        v0 = _mm_set1_epi32(16777216);
        v1 = _mm_setzero_si128();
        r9 = pnh_ld32(vmb, r27 + 0u);
        r7 = 0x10u;
        r6 = 0x20u;
        v15 = _mm_set1_epi32(-1);
        v2 = _mm_setzero_si128();
        v1 = _mm_alignr_epi8(v0, v1, 4);
        r5 = 0x30u;
        r0 = 0x70u;
        ctx->gpr[10] = pnh_ld32(vmb, r9 + 0x14u);
        v7 = _mm_alignr_epi8(v2, v15, 4);
        r11 = pnh_ld32(vmb, r9 + 0xCu);
        v15 = _mm_alignr_epi8(v15, v2, 4);
        v1 = v241_i(_mm_cvtepi32_ps(v241_bs(v1)));
        r11 = r11 + 0x28u;
        r9 = pnh_ld32(vmb, (uint32_t)ctx->gpr[10] + 8u);
        r8 = pnh_ld32(vmb, (uint32_t)ctx->gpr[10] + 0xCu);
        v9 = _mm_loadu_si128((const __m128i*)(vmb + ((r9 + r6) & ~0xFu)));
        v13 = _mm_loadu_si128((const __m128i*)(vmb + (r9 & ~0xFu)));
        v0 = _mm_loadu_si128((const __m128i*)(vmb + ((r9 + r7) & ~0xFu)));
        v11 = _mm_unpacklo_epi32(v13, v9);
        r9 = pnh_ld32(vmb, r30 - 0x7E64u);
        v10 = _mm_unpacklo_epi32(v0, v1);
        v5 = _mm_loadu_si128((const __m128i*)(vmb + (r8 & ~0xFu)));
        v13 = _mm_unpackhi_epi32(v13, v9);
        v19 = _mm_loadu_si128((const __m128i*)(vmb + ((r8 + r7) & ~0xFu)));
        v12 = _mm_unpacklo_epi32(v11, v10);
        v11 = _mm_unpackhi_epi32(v11, v10);
        v0 = _mm_unpackhi_epi32(v0, v1);
        v8 = _mm_loadu_si128((const __m128i*)(vmb + ((r8 + r6) & ~0xFu)));
        v10 = _mm_shuffle_epi32(v12, 0x00);
        v9 = _mm_shuffle_epi32(v11, 0x00);
        v3 = _mm_shuffle_epi32(v12, 0x55);
        v1 = _mm_unpackhi_epi32(v13, v0);
        v10 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v5), v241_f(v10)), v241_f(v2)));
        v13 = _mm_unpacklo_epi32(v13, v0);
        v9 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v5), v241_f(v9)), v241_f(v2)));
        v6 = _mm_shuffle_epi32(v11, 0x55);
        v12 = _mm_shuffle_epi32(v12, 0xAA);
        v4 = _mm_shuffle_epi32(v1, 0x00);
        v0 = _mm_shuffle_epi32(v13, 0x00);
        f12 = pnh_ldf32(vmb, r11 + 0u);
        f13 = pnh_ldf32(vmb, r11 + 4u);
        f0 = pnh_ldf32(vmb, r11 + 8u);
        v4 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v5), v241_f(v4)), v241_f(v2)));
        v5 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v5), v241_f(v0)), v241_f(v2)));
        v16 = _mm_loadu_si128((const __m128i*)(vmb + ((r8 + r5) & ~0xFu)));
        pnh_stf32(vmb, r1 + 0x70u, f12);
        pnh_stf32(vmb, r1 + 0x74u, f13);
        v3 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v19), v241_f(v3)), v241_f(v10)));
        pnh_stf32(vmb, r1 + 0x7Cu, f0);
        v6 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v19), v241_f(v6)), v241_f(v9)));
        pnh_stf32(vmb, r1 + 0x78u, f0);
        v0 = _mm_loadu_si128((const __m128i*)(vmb + ((r1 + r0) & ~0xFu)));
        r0 = 0x40u;
        v10 = _mm_shuffle_epi32(v1, 0x55);
        r11 = pnh_ld32(vmb, r30 - 0x7FD4u);
        v0 = _mm_and_si128(v0, v7);
        v11 = _mm_shuffle_epi32(v11, 0xAA);
        v1 = _mm_shuffle_epi32(v1, 0xAA);
        v10 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v19), v241_f(v10)), v241_f(v4)));
        v9 = _mm_shuffle_epi32(v0, 0x00);
        v17 = _mm_loadu_si128((const __m128i*)(vmb + ((r11 + r7) & ~0xFu)));
        v18 = _mm_loadu_si128((const __m128i*)(vmb + ((r11 + r6) & ~0xFu)));
        v12 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v8), v241_f(v12)), v241_f(v3)));
        v3 = _mm_shuffle_epi32(v13, 0x55);
        v11 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v8), v241_f(v11)), v241_f(v6)));
        v13 = _mm_shuffle_epi32(v13, 0xAA);
        v6 = _mm_loadu_si128((const __m128i*)(vmb + (r9 & ~0xFu)));
        r9 = pnh_ld32(vmb, r30 - 0x7F0Cu);
        v19 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v19), v241_f(v3)), v241_f(v5)));
        v5 = _mm_shuffle_epi32(v0, 0x55);
        v14 = _mm_shuffle_epi32(v6, 0x00);
        v0 = _mm_shuffle_epi32(v0, 0xAA);
        v1 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v8), v241_f(v1)), v241_f(v10)));
        r3 = pnh_ld32(vmb, r9 + 0u);
        r9 = 0x90u;
        v9 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v9)), v241_f(v2)));
        v12 = _mm_and_si128(v12, v7);
        v6 = _mm_and_si128(v11, v7);
        v8 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v8), v241_f(v13)), v241_f(v19)));
        v19 = _mm_loadu_si128((const __m128i*)(vmb + ((r11 + r5) & ~0xFu)));
        v13 = _mm_shuffle_epi32(v12, 0x00);
        r5 = r1 + 0x80u;
        v10 = _mm_shuffle_epi32(v6, 0x00);
        v1 = v241_i(_mm_add_ps(v241_f(v1), v241_f(v16)));
        v3 = _mm_shuffle_epi32(v12, 0xAA);
        v4 = _mm_shuffle_epi32(v6, 0xAA);
        r5 = ppc_rlwinm(r5, 0, 0, 27);
        v13 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v17), v241_f(v13)), v241_f(v2)));
        v10 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v17), v241_f(v10)), v241_f(v2)));
        v11 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v11), v241_f(v5)), v241_f(v9)));
        v9 = _mm_shuffle_epi32(v12, 0x55);
        v5 = _mm_shuffle_epi32(v6, 0x55);
        v12 = _mm_shuffle_epi32(v12, 0xFF);
        v6 = _mm_shuffle_epi32(v6, 0xFF);
        v7 = _mm_and_si128(v8, v7);
        v9 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v18), v241_f(v9)), v241_f(v13)));
        v16 = _mm_shuffle_epi32(v7, 0xAA);
        v5 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v18), v241_f(v5)), v241_f(v10)));
        v13 = _mm_loadu_si128((const __m128i*)(vmb + ((r11 + r0) & ~0xFu)));
        v8 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v8), v241_f(v0)), v241_f(v11)));
        v0 = _mm_shuffle_epi32(v7, 0x00);
        v11 = _mm_shuffle_epi32(v7, 0x55);
        r0 = 0x80u;
        v7 = _mm_shuffle_epi32(v7, 0xFF);
        v0 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v17), v241_f(v0)), v241_f(v2)));
        v3 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v19), v241_f(v3)), v241_f(v9)));
        v4 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v19), v241_f(v4)), v241_f(v5)));
        v1 = v241_i(_mm_add_ps(v241_f(v1), v241_f(v8)));
        v11 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v18), v241_f(v11)), v241_f(v0)));
        v12 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v12)), v241_f(v3)));
        v6 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v6)), v241_f(v4)));
        v1 = _mm_or_si128(_mm_andnot_si128(v15, v1), _mm_and_si128(v14, v15));
        v16 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v19), v241_f(v16)), v241_f(v11)));
        v1 = _mm_or_si128(_mm_andnot_si128(v15, v1), _mm_and_si128(v14, v15));
        v0 = _mm_shuffle_epi32(v1, 0x00);
        v11 = _mm_shuffle_epi32(v1, 0x55);
        v10 = _mm_shuffle_epi32(v1, 0xAA);
        v1 = _mm_shuffle_epi32(v1, 0xFF);
        v17 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v17), v241_f(v0)), v241_f(v2)));
        ppu_stvx16((r1 + r0) & ~0xFu, &v12);
        r0 = 0xA0u;
        ppu_stvx16((r1 + r9) & ~0xFu, &v6);
        v7 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v7)), v241_f(v16)));
        v18 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v18), v241_f(v11)), v241_f(v17)));
        ppu_stvx16((r1 + r0) & ~0xFu, &v7);
        r0 = 0xB0u;
        v19 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v19), v241_f(v10)), v241_f(v18)));
        v13 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v1)), v241_f(v19)));
        ppu_stvx16((r1 + r0) & ~0xFu, &v13);
        ctx->lr = 0x003240C8u;
        ctx->gpr[0] = r0;
        ctx->gpr[3] = r3;
        ctx->gpr[4] = r4;
        ctx->gpr[5] = r5;
        ctx->gpr[6] = r6;
        ctx->gpr[7] = r7;
        ctx->gpr[8] = r8;
        ctx->gpr[9] = r9;
        ctx->gpr[11] = r11;
        ctx->fpr[0] = (double)f0;
        ctx->fpr[12] = (double)f12;
        ctx->fpr[13] = (double)f13;
        ctx->cr = cr;
        func_0041AF30(ctx);
        DRAIN_TRAMPOLINE(ctx);
        r31 = (uint32_t)ctx->gpr[31];
        cr = ctx->cr;
    }

loc_003240CC:
    r31 = pnh_ld32(vmb, r31 + 0x33Cu);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r31, 0);
    if ((cr & 8u) != 0u) goto loc_00324128;
    r27 = (uint32_t)ctx->gpr[27];
    r4 = pnh_ld32(vmb, r27 + 0u);
    {
        uint32_t r9 = pnh_ld32(vmb, r4 + 4u);
        r3 = pnh_ld32(vmb, r9 + 4u);
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
        if ((cr & 2u) != 0u) goto loc_00324128;
        r9 = pnh_ld32(vmb, r4 + 8u);
        r4 = pnh_ld16(vmb, r9 + 0u);
        r4 = ppc_rlwinm(r4, 0, 21, 31);
        r4 = r4 - 1u;
        r4 = (uint32_t)(int32_t)r4;
        ctx->lr = 0x00324108u;
        ctx->gpr[3] = r3;
        ctx->gpr[4] = (uint64_t)(int64_t)(int32_t)r4;
        ctx->cr = cr;
        func_0031BBC8(ctx);
        cr = ctx->cr;
    }
    r30 = (uint32_t)ctx->gpr[30];
    {
        float f2 = pnh_ldf32(vmb, r30 - 0x7FF8u);
        ctx->fpr[3] = (double)f2;
        uint32_t r9 = pnh_ld32(vmb, r30 - 0x7F0Cu);
        r4 = r31;
        ctx->fpr[4] = (double)pnh_ldf32(vmb, r30 - 0x7FE4u);
        r3 = pnh_ld32(vmb, r9 + 0u);
        ctx->lr = 0x00324124u;
        ctx->gpr[3] = r3;
        ctx->gpr[4] = r4;
        ctx->gpr[9] = r9;
        ctx->gpr[31] = r31;
        ctx->fpr[2] = (double)f2;
        func_0041AC80(ctx);
        DRAIN_TRAMPOLINE(ctx);
        r31 = (uint32_t)ctx->gpr[31];
        cr = ctx->cr;
    }

loc_00324128:
    r29 = (uint32_t)ctx->gpr[29];
    r3 = r29;
    r28 = (uint32_t)ctx->gpr[28];
    r4 = r28;
    ctx->lr = 0x00324134u;
    ctx->gpr[3] = r3;
    ctx->gpr[4] = r4;
    ctx->gpr[31] = r31;
    ctx->cr = cr;
    func_0025B9C8(ctx);
    cr = ctx->cr;
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = r1_0;
    ctx->gpr[27] = r27_0;
    ctx->gpr[28] = r28_0;
    ctx->gpr[29] = r29_0;
    ctx->gpr[30] = r30_0;
    ctx->gpr[31] = r31_0;
    return 1;
}

/* ===========================================================================
 * 7x. func_000B0ED0 -- 3-slot list builder / indirect-call driver (Wave 76
 *     profile 1.1% of main thread; 397 lifted lines, 14 direct calls + 2
 *     indirect call sites).  Keeps callee-saved r14..r31 in locals and skips
 *     their ctx->gpr traffic; mirrors the slow allocation path at 0x000B1364.
 * =========================================================================*/
static inline int ppu_native_000B0ED0(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r2_0 = ctx->gpr[2];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t r5_0 = ctx->gpr[5];
    const uint64_t r8_0 = ctx->gpr[8];
    const uint64_t r10_0 = ctx->gpr[10];
    const uint64_t r11_0 = ctx->gpr[11];
    const uint64_t r14_0 = ctx->gpr[14], r15_0 = ctx->gpr[15], r16_0 = ctx->gpr[16];
    const uint64_t r17_0 = ctx->gpr[17], r18_0 = ctx->gpr[18], r19_0 = ctx->gpr[19];
    const uint64_t r20_0 = ctx->gpr[20], r21_0 = ctx->gpr[21], r22_0 = ctx->gpr[22];
    const uint64_t r23_0 = ctx->gpr[23], r24_0 = ctx->gpr[24], r25_0 = ctx->gpr[25];
    const uint64_t r26_0 = ctx->gpr[26], r27_0 = ctx->gpr[27], r28_0 = ctx->gpr[28];
    const uint64_t r29_0 = ctx->gpr[29], r30_0 = ctx->gpr[30], r31_0 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint64_t ctr_l = 0;

    uint64_t r0 = 0, r1 = r1_0 - 0x350u, r2 = r2_0, r3 = r3_0, r4 = 0, r5 = r5_0;
    uint64_t r8 = r8_0, r9 = 0, r10 = r10_0, r11 = r11_0;
    uint64_t r14 = r14_0, r15 = r15_0, r16 = r16_0, r17 = r17_0, r18 = r18_0, r19 = r19_0;
    uint64_t r20 = r20_0, r21 = r21_0, r22 = r22_0, r23 = r23_0, r24 = r24_0, r25 = r25_0;
    uint64_t r26 = r26_0, r27 = r27_0, r28 = r28_0, r29 = r29_0, r30 = r30_0, r31 = r31_0;

    pnh_st64(vmb, (uint32_t)r1, r1_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x338u), r29_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x360u), lr64);
    r9 = pnh_ld32(vmb, (uint32_t)(r3_0 + 0u));
    pnh_st64(vmb, (uint32_t)(r1 + 0x2C0u), r14_0);
    r9 = r9 + 0x8A0u;
    pnh_st64(vmb, (uint32_t)(r1 + 0x308u), r23_0);
    r29 = (uint32_t)r9;
    pnh_st64(vmb, (uint32_t)(r1 + 0x340u), r30_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x2C8u), r15_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x2D0u), r16_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x2D8u), r17_0);
    r0 = pnh_ld32(vmb, (uint32_t)(r29 + 0u));
    r14 = r3_0;
    pnh_st64(vmb, (uint32_t)(r1 + 0x2E0u), r18_0);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    r30 = pnh_ld32(vmb, (uint32_t)(r2_0 - 0x7E98u));
    pnh_st64(vmb, (uint32_t)(r1 + 0x2E8u), r19_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x2F0u), r20_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x2F8u), r21_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x300u), r22_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x310u), r24_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x318u), r25_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x320u), r26_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x328u), r27_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x330u), r28_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x348u), r31_0);
    pnh_st32(vmb, (uint32_t)(r1 + 0x294u), (uint32_t)r5_0);
    r23 = r3_0;
    if ((cr & 2u) != 0u) goto loc_000B1364;

loc_000B0F4C:
    r29 = pnh_ld32(vmb, (uint32_t)(r29 + 0u));
    r5 = 0;
    r3 = r1 + 0x88u;
    r4 = r29;
    pnh_st64(vmb, (uint32_t)(r1 + 0x2A0u), r29);
    r31 = r1 + 0x80u;
    ctx->lr = 0x000B0F68u;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5;
    ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[31] = r31; ctx->cr = cr;
    func_002CFDB8(ctx);
    r1 = ctx->gpr[1]; r5 = ctx->gpr[5]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; cr = ctx->cr;
    r3 = r23 + 0x1B0u;
    r25 = r23 + 0x380u;
    r3 = (uint32_t)r3;
    r4 = r31;
    r21 = r1 + 0xA8u;
    ctx->lr = 0x000B0F84u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[14] = r14; ctx->gpr[21] = r21;
    ctx->gpr[23] = r23; ctx->gpr[25] = r25; ctx->gpr[30] = r30;
    func_000FB058(ctx);
    r1 = ctx->gpr[1]; r2 = ctx->gpr[2]; r8 = ctx->gpr[8]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11];
    r14 = ctx->gpr[14]; r15 = ctx->gpr[15]; r18 = ctx->gpr[18]; r19 = ctx->gpr[19]; r20 = ctx->gpr[20]; cr = ctx->cr;
    r9 = 0;
    r21 = ctx->gpr[21];
    r3 = r21;
    r4 = 0;
    r5 = 0x1E0u;
    pnh_st32(vmb, (uint32_t)(r1 + 0x290u), (uint32_t)r9);
    ctx->lr = 0x000B0FA0u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[9] = r9;
    func_00452AB0(ctx);
    r8 = ctx->gpr[8]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; cr = ctx->cr;
    r9 = pnh_ld32(vmb, (uint32_t)(r25 + 4u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0);
    if ((cr & 4u) == 0u) goto loc_000B1010;
    r9 = r9 - 1u;
    r11 = pnh_ld32(vmb, (uint32_t)(r25 + 0u));
    r9 = (uint32_t)r9;
    r8 = r11 + 0x34u;
    r9 = r9 + 1u;
    ctr_l = (uint32_t)r9;
    ctx->ctr = ctr_l;
    r9 = 0;
    pnh_st32(vmb, (uint32_t)(r1 + 0x290u), (uint32_t)r9);

loc_000B0FD0:
    r10 = (uint32_t)r8;
    r11 = r8 - 28u;
    r8 = r8 + 0x50u;
    r11 = (uint32_t)r11;
    r9 = pnh_ld32(vmb, (uint32_t)(r10 + 0u));
    r9 = ppc_rlwinm((uint32_t)r9, 2, 0, 29);
    r10 = pnh_ld32(vmb, (uint32_t)(r11 + 0u));
    r9 = (uint64_t)(int64_t)(int32_t)r9;
    r11 = pnh_ld32(vmb, (uint32_t)(r1 + 0x290u));
    r9 = r31 + r9;
    r11 = r11 + r10;
    pnh_st32(vmb, (uint32_t)(r1 + 0x290u), (uint32_t)r11);
    r0 = pnh_ld32(vmb, (uint32_t)(r9 + 0x28u));
    r0 = r0 + r10;
    pnh_st32(vmb, (uint32_t)(r9 + 0x28u), (uint32_t)r0);
    ctr_l = ctr_l - 1u;
    if (ctr_l != 0u) goto loc_000B0FD0;
    ctx->ctr = 0u;

loc_000B1010:
    r22 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7FB0u));
    r26 = 0;
    r0 = pnh_ld32(vmb, (uint32_t)(r1 + 0x294u));
    r28 = 0;
    r9 = pnh_ld32(vmb, (uint32_t)(r1 + 0x290u));
    r27 = (uint32_t)r22;
    r16 = (uint64_t)(int64_t)(int32_t)r0;
    r24 = r9 + 0x40u;
    r31 = r21;
    goto loc_000B1048;

loc_000B1038:
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r28, 0x77);
    r31 = r31 + 4u;
    r28 = r28 + 1u;
    if ((cr & 2u) != 0u) goto loc_000B10B8;

loc_000B1048:
    r29 = (uint64_t)(int64_t)(int32_t)r28;
    r5 = r16;
    r4 = r29;
    r3 = r27;
    ctx->lr = 0x000B105Cu;
    ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[10] = r10; ctx->gpr[11] = r11; ctx->cr = cr;
    func_00259D80(ctx);
    r3 = ctx->gpr[3]; r9 = ctx->gpr[9]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; r30 = ctx->gpr[30]; cr = ctx->cr;
    r4 = r29;
    r0 = ppc_rlwinm((uint32_t)r3, 0, 24, 31);
    r5 = r16;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    r3 = r27;
    if ((cr & 2u) != 0u) goto loc_000B1038;
    ctx->lr = 0x000B107Cu;
    ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->cr = cr;
    func_00259D50(ctx);
    r3 = ctx->gpr[3]; r5 = ctx->gpr[5]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; r30 = ctx->gpr[30]; cr = ctx->cr;
    r9 = (uint32_t)r31;
    r0 = pnh_ld8(vmb, (uint32_t)(r3 + 0x88u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    r0 = 8;
    r9 = pnh_ld32(vmb, (uint32_t)(r9 + 0u));
    if ((cr & 2u) == 0u) goto loc_000B10A4;
    r9 = ppc_rlwinm((uint32_t)r9, 3, 0, 28);
    {
        int32_t _a = (int32_t)r9, _b = (int32_t)r24;
        r9 = (uint64_t)(int64_t)(int32_t)((_b == 0 || (_a == (int32_t)0x80000000 && _b == -1)) ? 0 : _a / _b);
    }
    r0 = r9 + 1u;

loc_000B10A4:
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r28, 0x77);
    r26 = r26 + r0;
    r31 = r31 + 4u;
    r28 = r28 + 1u;
    if ((cr & 2u) == 0u) goto loc_000B1048;

loc_000B10B8:
    r17 = (uint32_t)r25;
    r4 = (uint64_t)(int64_t)(int32_t)r26;
    r3 = r17;
    r22 = (uint32_t)r22;
    r23 = r23 + 0x80u;
    pnh_st64(vmb, (uint32_t)(r1 + 0x298u), r22);
    ctx->lr = 0x000B10D4u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[8] = r8; ctx->gpr[9] = r9;
    ctx->gpr[16] = r16; ctx->gpr[17] = r17; ctx->gpr[22] = r22; ctx->gpr[23] = r23;
    ctx->gpr[24] = r24; ctx->gpr[26] = r26; ctx->gpr[27] = r27; ctx->gpr[28] = r28;
    ctx->gpr[29] = r29; ctx->gpr[31] = r31; ctx->cr = cr;
    func_00484A48(ctx);
    r1 = ctx->gpr[1]; r2 = ctx->gpr[2]; r5 = ctx->gpr[5]; r8 = ctx->gpr[8]; r9 = ctx->gpr[9];
    r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; r14 = ctx->gpr[14]; r18 = ctx->gpr[18];
    r19 = ctx->gpr[19]; r23 = ctx->gpr[23]; cr = ctx->cr;
    r0 = r1 + 0x98u;
    r17 = ctx->gpr[17];
    r3 = r17;
    r4 = 0;
    r21 = ctx->gpr[21];
    r15 = r21;
    r20 = 0;
    r21 = 0;
    pnh_st32(vmb, (uint32_t)(r1 + 0x2A8u), (uint32_t)r23);
    pnh_st64(vmb, (uint32_t)(r1 + 0x2B0u), r0);
    ctx->lr = 0x000B10FCu;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[15] = r15; ctx->gpr[20] = r20; ctx->gpr[21] = r21;
    func_00485330(ctx);
    r1 = ctx->gpr[1]; r2 = ctx->gpr[2]; r8 = ctx->gpr[8]; r9 = ctx->gpr[9]; r10 = ctx->gpr[10];
    r11 = ctx->gpr[11]; r14 = ctx->gpr[14]; r15 = ctx->gpr[15]; r20 = ctx->gpr[20]; cr = ctx->cr;
    goto loc_000B1118;

loc_000B1108:
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r20, 0x77);
    r15 = r15 + 4u;
    r20 = r20 + 1u;
    if ((cr & 2u) != 0u) goto loc_000B130C;

loc_000B1118:
    r31 = (uint64_t)(int64_t)(int32_t)r20;
    r3 = pnh_ld64(vmb, (uint32_t)(r1 + 0x298u));
    r16 = ctx->gpr[16];
    r5 = r16;
    r4 = r31;
    ctx->lr = 0x000B112Cu;
    ctx->gpr[2] = r2; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[11] = r11; ctx->cr = cr;
    func_00259D80(ctx);
    r3 = ctx->gpr[3]; r5 = ctx->gpr[5]; r9 = ctx->gpr[9]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; r30 = ctx->gpr[30]; cr = ctx->cr;
    r3 = ppc_rlwinm((uint32_t)r3, 0, 24, 31);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if ((cr & 2u) != 0u) goto loc_000B1108;
    r4 = r31;
    r3 = pnh_ld64(vmb, (uint32_t)(r1 + 0x298u));
    r5 = r16;
    ctx->lr = 0x000B114Cu;
    ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->cr = cr;
    func_00259D50(ctx);
    r3 = ctx->gpr[3]; r5 = ctx->gpr[5]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; r30 = ctx->gpr[30]; cr = ctx->cr;
    r0 = pnh_ld8(vmb, (uint32_t)(r3 + 0x1FCu));
    r23 = r3;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    r29 = r3;
    if ((cr & 2u) == 0u) goto loc_000B1174;
    r0 = pnh_ld8(vmb, (uint32_t)(r3 + 0x2C0u));
    r3 = 0;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_000B11AC;

loc_000B1174:
    r9 = pnh_ld32(vmb, (uint32_t)(r23 + 0u));
    r24 = (uint32_t)r29;
    r4 = pnh_ld32(vmb, (uint32_t)(r14 + 0u));
    r3 = r24;
    r11 = pnh_ld32(vmb, (uint32_t)(r9 + 0x14u));
    r0 = pnh_ld32(vmb, (uint32_t)(r11 + 0u));
    pnh_st64(vmb, (uint32_t)(r1 + 0x28u), r2);
    ctx->ctr = (uint32_t)r0;
    r2 = pnh_ld32(vmb, (uint32_t)(r11 + 4u));
    ctx->gpr[0] = r0; ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[4] = r4;
    ctx->gpr[9] = r9; ctx->gpr[11] = r11; ctx->cr = cr;
    ps3_indirect_call(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r1 = ctx->gpr[1]; r5 = ctx->gpr[5]; r8 = ctx->gpr[8]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; cr = ctx->cr;
    r2 = 0x0078BFC0u;
    r3 = r24;
    ctx->lr = 0x000B11A8u;
    ctx->gpr[3] = r3; ctx->gpr[29] = r29; ctx->gpr[31] = r31;
    func_0025A990(ctx);
    r1 = ctx->gpr[1]; r3 = ctx->gpr[3]; r5 = ctx->gpr[5]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; cr = ctx->cr;

loc_000B11AC:
    r9 = (uint32_t)r15;
    r0 = pnh_ld8(vmb, (uint32_t)(r23 + 0x88u));
    r22 = 8;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    r9 = pnh_ld32(vmb, (uint32_t)(r9 + 0u));
    if ((cr & 2u) == 0u) goto loc_000B11E0;
    r11 = pnh_ld32(vmb, (uint32_t)(r1 + 0x290u));
    r9 = ppc_rlwinm((uint32_t)r9, 3, 0, 28);
    r0 = r11 + 0x40u;
    {
        int32_t _a = (int32_t)r9, _b = (int32_t)r0;
        r9 = (uint64_t)(int64_t)(int32_t)((_b == 0 || (_a == (int32_t)0x80000000 && _b == -1)) ? 0 : _a / _b);
    }
    r22 = r9 + 1u;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r22, 0);
    if ((cr & 4u) == 0u) goto loc_000B1108;

loc_000B11E0:
    r18 = r29 + 0x80u;
    r19 = (uint32_t)r3;
    r31 = 0;
    r24 = (uint32_t)r29;

loc_000B11F0:
    r25 = ctx->gpr[25];
    r27 = pnh_ld32(vmb, (uint32_t)(r25 + 4u));
    r17 = ctx->gpr[17];
    r3 = r17;
    r0 = pnh_ld64(vmb, (uint32_t)(r1 + 0x2B0u));
    r4 = r27 + 1u;
    r26 = (uint32_t)r0;
    r4 = (uint64_t)(int64_t)(int32_t)r4;
    r27 = ~(r27 | r27);
    ctx->lr = 0x000B1210u;
    ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[11] = r11;
    ctx->gpr[15] = r15; ctx->gpr[18] = r18; ctx->gpr[19] = r19; ctx->gpr[20] = r20;
    ctx->gpr[22] = r22; ctx->gpr[23] = r23; ctx->gpr[24] = r24; ctx->gpr[26] = r26;
    ctx->gpr[27] = r27; ctx->gpr[29] = r29; ctx->gpr[31] = r31; ctx->cr = cr;
    func_004852B8(ctx);
    r1 = ctx->gpr[1]; r2 = ctx->gpr[2]; r14 = ctx->gpr[14]; r15 = ctx->gpr[15];
    r18 = ctx->gpr[18]; r19 = ctx->gpr[19]; r20 = ctx->gpr[20]; r23 = ctx->gpr[23]; cr = ctx->cr;
    r25 = ctx->gpr[25];
    r11 = pnh_ld32(vmb, (uint32_t)(r25 + 4u));
    r8 = pnh_ld32(vmb, (uint32_t)(r25 + 0u));
    r0 = ppc_rlwinm((uint32_t)r11, 6, 0, 25);
    ctx->gpr[7] = pnh_ld32(vmb, (uint32_t)(r23 + 0x1Cu));
    r10 = ppc_rlwinm((uint32_t)r11, 4, 0, 27);
    r9 = pnh_ld32(vmb, (uint32_t)(r1 + 0x80u));
    r11 = r11 + 1u;
    r4 = pnh_ld32(vmb, (uint32_t)(r1 + 0x2A8u));
    r10 = r10 + r0;
    r0 = 0;
    r10 = r10 + r8;
    pnh_st32(vmb, (uint32_t)(r25 + 4u), (uint32_t)r11);
    r28 = r10 + 0x40u;
    r29 = (uint32_t)r10;
    r28 = (uint32_t)r28;
    r11 = 0xFFFFFFFFu;
    r10 = r10 + 0x10u;
    ctx->gpr[6] = r29;
    r10 = (uint32_t)r10;
    pnh_st16(vmb, (uint32_t)(r28 + 0u), 0u);
    r0 = pnh_ld32(vmb, (uint32_t)(r1 + 0x294u));
    r3 = r26;
    pnh_st32(vmb, (uint32_t)(r28 + 8u), (uint32_t)r11);
    r5 = (uint32_t)r18;
    r11 = pnh_ld64(vmb, (uint32_t)(r1 + 0x2A0u));
    r8 = r19;
    pnh_st32(vmb, (uint32_t)(r29 + 4u), (uint32_t)r31);
    pnh_st32(vmb, (uint32_t)(r29 + 0x30u), (uint32_t)r0);
    r21 = ctx->gpr[21];
    pnh_st32(vmb, (uint32_t)(r28 + 4u), (uint32_t)r21);
    r22 = ctx->gpr[22];
    pnh_st32(vmb, (uint32_t)(r29 + 0u), (uint32_t)r22);
    pnh_st32(vmb, (uint32_t)(r29 + 0x10u), (uint32_t)r21);
    pnh_st32(vmb, (uint32_t)(r29 + 0x34u), (uint32_t)r20);
    pnh_st32(vmb, (uint32_t)(r29 + 0x38u), (uint32_t)r21);
    pnh_st64(vmb, (uint32_t)(r1 + 0x70u), r11);
    ctx->lr = 0x000B12A0u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[8] = r8; ctx->gpr[9] = r9;
    ctx->gpr[10] = r10; ctx->gpr[28] = r28; ctx->gpr[29] = r29;
    func_00298A50(ctx);
    r1 = ctx->gpr[1]; r2 = ctx->gpr[2]; r14 = ctx->gpr[14]; r15 = ctx->gpr[15];
    r18 = ctx->gpr[18]; r19 = ctx->gpr[19]; r20 = ctx->gpr[20]; r23 = ctx->gpr[23]; r30 = ctx->gpr[30]; cr = ctx->cr;
    r0 = pnh_ld64(vmb, (uint32_t)(r26 + 0u));
    ctx->gpr[6] = (uint32_t)r27;
    pnh_st64(vmb, (uint32_t)(r28 + 0u), r0);
    r9 = pnh_ld32(vmb, (uint32_t)(r26 + 8u));
    r24 = ctx->gpr[24];
    r4 = r24;
    r5 = 0;
    pnh_st32(vmb, (uint32_t)(r28 + 8u), (uint32_t)r9);
    r10 = pnh_ld32(vmb, (uint32_t)(r14 + 0u));
    ctx->gpr[7] = 0;
    r8 = 0;
    r3 = r10;
    r31 = r31 + 1u;
    r11 = pnh_ld32(vmb, (uint32_t)(r10 + 0u));
    r9 = pnh_ld32(vmb, (uint32_t)(r11 + 0x54u));
    r0 = pnh_ld32(vmb, (uint32_t)(r9 + 0u));
    pnh_st64(vmb, (uint32_t)(r1 + 0x28u), r2);
    ctx->ctr = (uint32_t)r0;
    r2 = pnh_ld32(vmb, (uint32_t)(r9 + 4u));
    ctx->gpr[0] = r0; ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5;
    ctx->gpr[8] = r8; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
    ps3_indirect_call(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r1 = ctx->gpr[1]; r3 = ctx->gpr[3]; r5 = ctx->gpr[5]; r8 = ctx->gpr[8]; r9 = ctx->gpr[9];
    r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; cr = ctx->cr;
    r2 = 0x0078BFC0u;
    r22 = ctx->gpr[22];
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r22, (int32_t)r31);
    if ((cr & 4u) != 0u) goto loc_000B11F0;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r20, 0x77);
    r15 = r15 + 4u;
    r20 = r20 + 1u;
    if ((cr & 2u) == 0u) goto loc_000B1118;

loc_000B130C:
    r0 = pnh_ld64(vmb, (uint32_t)(r1 + 0x360u));
    ctx->lr = r0;
    r1 = r1 + 0x350u;
    ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[2] = r2; ctx->gpr[3] = r3;
    ctx->gpr[9] = r9; ctx->gpr[11] = r11;
    ctx->gpr[14] = r14_0; ctx->gpr[15] = r15_0; ctx->gpr[16] = r16_0; ctx->gpr[17] = r17_0;
    ctx->gpr[18] = r18_0; ctx->gpr[19] = r19_0; ctx->gpr[20] = r20_0; ctx->gpr[21] = r21_0;
    ctx->gpr[22] = r22_0; ctx->gpr[23] = r23_0; ctx->gpr[24] = r24_0; ctx->gpr[25] = r25_0;
    ctx->gpr[26] = r26_0; ctx->gpr[27] = r27_0; ctx->gpr[28] = r28_0; ctx->gpr[29] = r29_0;
    ctx->gpr[30] = r30_0; ctx->gpr[31] = r31_0; ctx->cr = cr;
    return 1;

loc_000B1364:
    r3 = 0x78;
    ctx->lr = 0x000B136Cu;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[14] = r14;
    ctx->gpr[23] = r23; ctx->gpr[29] = r29; ctx->gpr[30] = r30; ctx->cr = cr;
    func_003624D0(ctx);
    r1 = ctx->gpr[1]; r2 = ctx->gpr[2]; r3 = ctx->gpr[3]; r5 = ctx->gpr[5]; r8 = ctx->gpr[8];
    r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; r14 = ctx->gpr[14]; r15 = ctx->gpr[15];
    r18 = ctx->gpr[18]; r19 = ctx->gpr[19]; r20 = ctx->gpr[20]; r23 = ctx->gpr[23];
    r30 = ctx->gpr[30]; cr = ctx->cr;
    r9 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7FB4u));
    r31 = (uint32_t)r3;
    r28 = r3;
    r3 = r31;
    r4 = pnh_ld32(vmb, (uint32_t)(r9 + 0u));
    ctx->lr = 0x000B1388u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4;
    func_002CEE48(ctx);
    r8 = ctx->gpr[8]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r28, 0);
    if ((cr & 8u) != 0u) goto loc_000B13A0;
    r9 = pnh_ld32(vmb, (uint32_t)(r31 + 0u));
    r9 = r9 + 1u;
    pnh_st32(vmb, (uint32_t)(r31 + 0u), (uint32_t)r9);

loc_000B13A0:
    r29 = ctx->gpr[29];
    r3 = pnh_ld32(vmb, (uint32_t)(r29 + 0u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if ((cr & 2u) != 0u) goto loc_000B13C4;
    r31 = (uint32_t)r3;
    r9 = pnh_ld32(vmb, (uint32_t)(r31 + 0u));
    r9 = r9 - 1u;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0);
    pnh_st32(vmb, (uint32_t)(r31 + 0u), (uint32_t)r9);
    if ((cr & 8u) != 0u) goto loc_000B13CC;

loc_000B13C4:
    pnh_st32(vmb, (uint32_t)(r29 + 0u), (uint32_t)r28);
    goto loc_000B0F4C;

loc_000B13CC:
    r3 = r31;
    ctx->lr = 0x000B13D4u;
    ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[28] = r28; ctx->gpr[31] = r31; ctx->cr = cr;
    func_002CF468(ctx);
    r1 = ctx->gpr[1]; r2 = ctx->gpr[2]; r5 = ctx->gpr[5]; r8 = ctx->gpr[8]; r9 = ctx->gpr[9];
    r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; r14 = ctx->gpr[14]; r15 = ctx->gpr[15];
    r18 = ctx->gpr[18]; r19 = ctx->gpr[19]; r20 = ctx->gpr[20]; r23 = ctx->gpr[23]; cr = ctx->cr;
    r3 = r31;
    ctx->lr = 0x000B13E0u;
    ctx->gpr[3] = r3;
    func_003621E0(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r1 = ctx->gpr[1]; r2 = ctx->gpr[2]; r8 = ctx->gpr[8]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11];
    r14 = ctx->gpr[14]; r15 = ctx->gpr[15]; r18 = ctx->gpr[18]; r19 = ctx->gpr[19];
    r20 = ctx->gpr[20]; r23 = ctx->gpr[23]; r30 = ctx->gpr[30]; cr = ctx->cr;
    r28 = ctx->gpr[28];
    r29 = ctx->gpr[29];
    pnh_st32(vmb, (uint32_t)(r29 + 0u), (uint32_t)r28);
    goto loc_000B0F4C;
}

/* ===========================================================================
 * 7y. func_003D6130 -- command-list emitter (Wave 76 profile 0.7% of main
 *     thread; 113 lifted lines, 1 call to 003AA4C0 on the slow path).
 *     Two loops: per-entry 8-byte command writes, then a 16-bit mask loop.
 * =========================================================================*/
static inline int ppu_native_003D6130(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t r4_0 = ctx->gpr[4];
    const uint64_t r5_0 = ctx->gpr[5];
    const uint64_t r11_0 = ctx->gpr[11];
    const uint64_t r28_0 = ctx->gpr[28];
    const uint64_t r29_0 = ctx->gpr[29];
    const uint64_t r31_0 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint64_t ctr_l = 0;

    uint64_t r0 = 0, r1 = r1_0 - 0x90u, r3 = 0, r4 = r4_0, r5 = r5_0;
    uint64_t r7 = 0, r8 = 0, r9 = 0, r10 = 0, r11 = r11_0;
    uint64_t r28 = r28_0, r29 = r29_0, r31 = r31_0;

    pnh_st64(vmb, (uint32_t)r1, r1_0);
    r28 = r4_0;
    r4 = pnh_ld32(vmb, (uint32_t)(r5_0 + 8u));
    r0 = pnh_ld32(vmb, (uint32_t)(r5_0 + 4u));
    r9 = r4 + 0x80u;
    cr = (cr & ~0xFu) | pnh_cr_u32((uint32_t)r9, (uint32_t)r0);
    r29 = r5_0;
    r3 = r3_0;
    r31 = r3_0;
    r3 = (uint32_t)r5_0;
    if ((cr & 4u) != 0u) goto loc_003D6268;

loc_003D616C:
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r28, 0);
    r28 = ppc_rldicl(r28, 0, 56);
    r3 = 0;
    ctr_l = (uint32_t)r28;
    ctx->ctr = ctr_l;
    if ((cr & 2u) != 0u) goto loc_003D6204;
    r4 = pnh_ld32(vmb, (uint32_t)(r29 + 8u));
    r28 = 1;

loc_003D61A0:
    {
        const uint32_t word1 = pnh_ld16(vmb, (uint32_t)(r31 + 2u));
        const uint32_t key   = pnh_ld16(vmb, (uint32_t)(r31 + 0u));
        const uint32_t dst   = (uint32_t)r4;
        r11 = word1;
        r8 = dst;
        ctx->gpr[6] = r31 + 0x82u;
        r5 = dst + 0x84u;
        r9 = (uint64_t)((((key << 2) + 0x1740u) & 0xFFFFFFFFu) | (4u << 16));
        const uint32_t mbit = (key & 0x20u) ? 0u : (1u << (key & 0x1Fu));
        pnh_st32(vmb, dst + 4u, word1);
        pnh_st32(vmb, dst + 0u, (uint32_t)r9);
        r3 |= (uint64_t)(int64_t)(int32_t)mbit;
        r4 += 8u;
        pnh_st32(vmb, (uint32_t)(r29 + 8u), (uint32_t)r4);
        r31 += 4u;
        ctr_l--;
        if (ctr_l != 0u) goto loc_003D61A0;
    }
    ctx->ctr = 0u;

loc_003D6204:
    /* Emit the zero mask bits in ascending order while reproducing the exact
     * final register/CR state of the 16-iteration bit scan. */
    r8 = 0x10000u;
    r10 = 0x1780u;
    r0 = 0x4177Cu;
    r7 = 2;
    cr = (cr & ~0xFu) | ((r3 & 0x8000u) ? 4u : 2u);
    {
        uint32_t bits = ~(uint32_t)r3 & 0xFFFFu;
        while (bits != 0u) {
            const uint32_t bit = (uint32_t)__builtin_ctz(bits);
            bits &= bits - 1u;
            const uint32_t word0 = ((0x1740u + (bit << 2)) | (4u << 16));
            r9 = pnh_ld32(vmb, (uint32_t)(r29 + 8u));
            r11 = (uint32_t)r9;
            r9 = r9 + 8u;
            pnh_st32(vmb, (uint32_t)(r29 + 8u), (uint32_t)r9);
            pnh_st32(vmb, (uint32_t)(r11 + 0u), word0);
            pnh_st32(vmb, (uint32_t)(r11 + 4u), (uint32_t)r7);
        }
    }
    ctr_l = 0;
    ctx->ctr = 0u;
    ctx->lr = lr64;
    r1 = r1 + 0x90u;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = r1;
    ctx->gpr[3] = r3;
    ctx->gpr[4] = r4;
    ctx->gpr[5] = r5;
    ctx->gpr[7] = r7;
    ctx->gpr[8] = r8;
    ctx->gpr[9] = r9;
    ctx->gpr[10] = r10;
    ctx->gpr[11] = r11;
    ctx->gpr[28] = r28_0;
    ctx->gpr[29] = r29_0;
    ctx->gpr[31] = r31_0;
    ctx->cr = cr;
    return 1;

loc_003D6268:
    r4 = 0x20u;
    ctx->lr = 0x003D6270u;
    ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4;
    ctx->gpr[9] = r9; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[31] = r31;
    ctx->cr = cr;
    func_003AA4C0(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r1 = ctx->gpr[1]; r4 = ctx->gpr[4]; r5 = ctx->gpr[5]; r9 = ctx->gpr[9];
    r11 = ctx->gpr[11]; r28 = ctx->gpr[28]; r29 = ctx->gpr[29]; r31 = ctx->gpr[31]; cr = ctx->cr;
    goto loc_003D616C;
}

/* ===========================================================================
 * 7z. func_0021FB90 -- SIMD vector compare / indirect-call wrapper (Wave 77
 *     profile 0.6% of main thread; 214 lifted lines, 5 direct calls + 2
 *     indirect call sites).  Keeps v0/v1/v13/v31 in locals and mirrors the
 *     lifter's float->double->float quieting for ctx->fpr[12]/[13].
 * =========================================================================*/
static inline float pnh_0021fb90_f2d2f(float f) {
    __m128 x = _mm_set_ss(f);
    __m128d d = _mm_cvtss_sd(_mm_setzero_pd(), x);
    return _mm_cvtss_f32(_mm_cvtsd_ss(_mm_setzero_ps(), d));
}
static inline int ppu_native_0021FB90(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r2_0 = ctx->gpr[2];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t r4_0 = ctx->gpr[4];
    const uint64_t r5_0 = ctx->gpr[5];
    const uint64_t r6_0 = ctx->gpr[6];
    const uint64_t r11_0 = ctx->gpr[11];
    const uint64_t r22_0 = ctx->gpr[22], r23_0 = ctx->gpr[23], r24_0 = ctx->gpr[24];
    const uint64_t r25_0 = ctx->gpr[25], r26_0 = ctx->gpr[26], r27_0 = ctx->gpr[27];
    const uint64_t r28_0 = ctx->gpr[28], r29_0 = ctx->gpr[29], r30_0 = ctx->gpr[30];
    const uint64_t r31_0 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    double f0 = ctx->fpr[0];
    uint32_t cr = ctx->cr;
    __m128i v0 = _mm_load_si128((const __m128i*)&ctx->vr[0]);
    __m128i v1 = _mm_load_si128((const __m128i*)&ctx->vr[1]);
    __m128i v13 = _mm_load_si128((const __m128i*)&ctx->vr[13]);
    __m128i v31 = _mm_load_si128((const __m128i*)&ctx->vr[31]);

    uint64_t r0 = 0, r1 = r1_0 - 0x160u, r2 = r2_0, r3 = 0, r4 = r4_0, r9 = 0, r11 = r11_0;
    uint64_t r22 = r22_0, r23 = r23_0, r24 = r24_0, r25 = r25_0, r26 = r26_0, r27 = r27_0;
    uint64_t r28 = r28_0, r29 = r29_0, r30 = r30_0, r31 = r31_0;

    r0 = 0xF0u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    ppu_stvx16((uint32_t)((r1 + r0) & ~0xFu), &v31);
    pnh_st64(vmb, (uint32_t)(r1 + 0x110u), r22_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x170u), lr64);
    r4 = r4_0;
    r0 = ppc_rlwinm((uint32_t)r4, 0, 31, 31);
    pnh_st64(vmb, (uint32_t)(r1 + 0x118u), r23_0);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x120u), r24_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x128u), r25_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x138u), r27_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x148u), r29_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x150u), r30_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x158u), r31_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x130u), r26_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x140u), r28_0);
    r30 = pnh_ld32(vmb, (uint32_t)(r2_0 - 0x7C90u));
    r25 = r4;
    r3 = r3_0; r27 = r3; r29 = r3;
    r24 = r5_0;
    r23 = r6_0;
    r22 = 0;
    r31 = (uint32_t)r3;
    if ((cr & 2u) == 0u) goto loc_0021FD78;
    r28 = r29;
    r0 = pnh_ld32(vmb, (uint32_t)(r28 + 0x30u)); r28 += 0x30u;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_0021FD98;

loc_0021FC08:
    r3 = r1 + 0xB0u;
    r4 = pnh_ld32(vmb, (uint32_t)(r27 + 0x34u));
    r29 = 0x20u;
    ctx->lr = 0x0021FC18u;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[27] = r27;
    ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[31] = r31; ctx->cr = cr;
    func_0021E880(ctx);
    r1 = ctx->gpr[1]; r2 = ctx->gpr[2]; f0 = ctx->fpr[0]; cr = ctx->cr;
    v1 = _mm_load_si128((const __m128i*)&ctx->vr[1]);
    v13 = _mm_load_si128((const __m128i*)&ctx->vr[13]);
    r9 = pnh_ld32(vmb, (uint32_t)(r27 + 0u));
    r0 = 0xE0u;
    r3 = r31;
    r11 = pnh_ld32(vmb, (uint32_t)(r9 + 0x24u));
    v0 = _mm_loadu_si128((const __m128i*)(vmb + ((r1 + r0) & ~0xFu)));
    ppu_stvx16((uint32_t)((r31 + r29) & ~0xFu), &v0);
    r0 = pnh_ld32(vmb, (uint32_t)(r11 + 0u));
    pnh_st64(vmb, (uint32_t)(r1 + 0x28u), r2);
    ctx->ctr = (uint32_t)r0;
    r2 = pnh_ld32(vmb, (uint32_t)(r11 + 4u));
    ctx->gpr[0] = r0; ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[11] = r11;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    ps3_indirect_call(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r1 = ctx->gpr[1]; r11 = ctx->gpr[11]; f0 = ctx->fpr[0]; cr = ctx->cr;
    v0 = _mm_load_si128((const __m128i*)&ctx->vr[0]);
    v1 = _mm_load_si128((const __m128i*)&ctx->vr[1]);
    v13 = _mm_load_si128((const __m128i*)&ctx->vr[13]);
    r2 = 0x0078BFC0u;
    r28 = pnh_ld32(vmb, (uint32_t)(r28 + 0u));
    r3 = ctx->gpr[3]; r26 = r3;
    v31 = _mm_loadu_si128((const __m128i*)(vmb + ((r31 + r29) & ~0xFu)));
    r29 = (uint32_t)r28;
    r9 = pnh_ld32(vmb, (uint32_t)(r29 + 0xB0u));
    r0 = ppc_rlwinm((uint32_t)r9, 0, 28, 31);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 1);
    if ((cr & 2u) != 0u) goto loc_0021FC80;
    r0 = ppc_rlwinm((uint32_t)r9, 0, 0, 27);
    r3 = r29;
    r0 = r0 | 1u;
    pnh_st32(vmb, (uint32_t)(r29 + 0xB0u), (uint32_t)r0);
    ctx->lr = 0x0021FC7Cu;
    ctx->gpr[0] = r0; ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[9] = r9;
    ctx->gpr[22] = r22; ctx->gpr[23] = r23; ctx->gpr[24] = r24; ctx->gpr[25] = r25;
    ctx->gpr[26] = r26; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[30] = r30; ctx->cr = cr;
    _mm_store_si128((__m128i*)&ctx->vr[31], v31);
    func_002881D0(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r1 = ctx->gpr[1]; r2 = ctx->gpr[2]; r22 = ctx->gpr[22]; r23 = ctx->gpr[23]; r24 = ctx->gpr[24];
    r25 = ctx->gpr[25]; r26 = ctx->gpr[26]; r27 = ctx->gpr[27]; r28 = ctx->gpr[28]; r29 = ctx->gpr[29];
    r30 = ctx->gpr[30]; r31 = ctx->gpr[31]; cr = ctx->cr;
    v13 = _mm_load_si128((const __m128i*)&ctx->vr[13]);
    v31 = _mm_load_si128((const __m128i*)&ctx->vr[31]);

loc_0021FC80:
    r0 = r28 + 0x28u;
    r9 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7EC8u));
    v13 = _mm_set1_epi32(0x00000080);
    r11 = (uint32_t)r0;
    r0 = 0xA0u;
    v0 = _mm_loadu_si128((const __m128i*)(vmb + (r9 & ~0xFu)));
    {
        float f13 = pnh_ldf32(vmb, (uint32_t)(r11 + 4u));
        float f12 = pnh_ldf32(vmb, (uint32_t)(r11 + 8u));
        float ff0 = pnh_ldf32(vmb, (uint32_t)(r11 + 0u));
        f0 = ff0;
        ctx->fpr[13] = (double)f13;
        ctx->fpr[12] = (double)f12;
        pnh_stf32(vmb, (uint32_t)(r1 + 0xA0u), ff0);
        pnh_stf32(vmb, (uint32_t)(r1 + 0xA4u), pnh_0021fb90_f2d2f(f13));
        pnh_stf32(vmb, (uint32_t)(r1 + 0xACu), pnh_0021fb90_f2d2f(f12));
        pnh_stf32(vmb, (uint32_t)(r1 + 0xA8u), pnh_0021fb90_f2d2f(f12));
    }
    {
        uint32_t val = ((uint32_t*)&v0)[0];
        uint32_t d[4] = {val, val, val, val};
        memcpy(&ctx->vr[12], d, 16);
    }
    v0 = _mm_loadu_si128((const __m128i*)(vmb + ((r1 + r0) & ~0xFu)));
    v0 = v241_i(_mm_sub_ps(v241_f(v0), v241_f(v31)));
    v0 = _mm_andnot_si128(v13, v0);
    v1 = _mm_shuffle_epi32(v0, 0x00);
    {
        uint32_t val = ((uint32_t*)&v0)[1];
        uint32_t d[4] = {val, val, val, val};
        memcpy(&v13, d, 16);
    }
    v0 = _mm_shuffle_epi32(v0, 0xAA);
    {
        float a[4], b[4], d[4];
        ppu_vldf4(&v1, a); ppu_vldf4(&v13, b);
        for (int i = 0; i < 4; i++)
            d[i] = (a[i] != a[i]) ? a[i] + a[i] : (b[i] != b[i]) ? b[i] + b[i]
                 : ((a[i] > b[i]) ? a[i] : (b[i] > a[i]) ? b[i] : (signbit(a[i]) ? b[i] : a[i]));
        ppu_vstf4(&v1, d);
    }
    v1 = v241_i(v241_vmax(v241_f(v1), v241_f(v0)));
    {
        float a[4], b[4];
        ppu_vldf4(&ctx->vr[12], a); ppu_vldf4(&v1, b);
        uint32_t d[4]; int t = 0;
        for (int i = 0; i < 4; i++) { int r = (a[i] > b[i]); d[i] = r ? ~0u : 0u; t += r; }
        memcpy(&ctx->vr[12], d, 16);
        uint32_t c6 = (t == 4 ? 8u : 0u) | (t == 0 ? 2u : 0u);
        cr = (cr & ~(0xFu << 4)) | (c6 << 4);
    }
    if ((cr & (8u << 4)) == 0u) goto loc_0021FDC8;

loc_0021FCE4:
    r0 = ppc_rlwinm((uint32_t)r22, 0, 24, 31);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) == 0u) goto loc_0021FD48;
    r0 = ppc_rlwinm((uint32_t)r26, 0, 24, 31);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_0021FD60;

loc_0021FCFC:
    r9 = 0;
    pnh_st8(vmb, (uint32_t)(r24 + 0u), (uint8_t)r26);

loc_0021FD04:
    r0 = 0xF0u;
    r22 = r22_0;
    pnh_st8(vmb, (uint32_t)(r23 + 0u), (uint8_t)r9);
    r24 = r24_0;
    r23 = r23_0;
    r25 = r25_0;
    v31 = _mm_loadu_si128((const __m128i*)(vmb + ((r1 + r0) & ~0xFu)));
    r0 = pnh_ld64(vmb, (uint32_t)(r1 + 0x170u));
    r26 = r26_0;
    r27 = r27_0;
    ctx->lr = r0;
    r28 = r28_0;
    r29 = r29_0;
    r30 = r30_0;
    r31 = r31_0;
    r1 = r1 + 0x160u;
    ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[2] = r2; ctx->gpr[9] = r9; ctx->gpr[11] = r11;
    ctx->gpr[22] = r22; ctx->gpr[23] = r23; ctx->gpr[24] = r24; ctx->gpr[25] = r25;
    ctx->gpr[26] = r26; ctx->gpr[27] = r27; ctx->gpr[28] = r28; ctx->gpr[29] = r29;
    ctx->gpr[30] = r30; ctx->gpr[31] = r31; ctx->fpr[0] = f0; ctx->cr = cr;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    _mm_store_si128((__m128i*)&ctx->vr[1], v1);
    _mm_store_si128((__m128i*)&ctx->vr[13], v13);
    _mm_store_si128((__m128i*)&ctx->vr[31], v31);
    return 1;

loc_0021FD48:
    pnh_st8(vmb, (uint32_t)(r24 + 0u), (uint8_t)r26);
    r9 = pnh_ld8(vmb, (uint32_t)(r27 + 0x65u));
    r9 = r9 - 1u;
    r9 = ppc_rlwinm((uint32_t)r9, 1, 31, 31);
    goto loc_0021FD04;

loc_0021FD60:
    r0 = ppc_rlwinm((uint32_t)r25, 0, 30, 30);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_0021FCFC;
    r3 = r31;
    ctx->lr = 0x0021FD74u;
    ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[22] = r22; ctx->gpr[23] = r23; ctx->gpr[24] = r24;
    ctx->gpr[25] = r25; ctx->gpr[26] = r26; ctx->gpr[27] = r27; ctx->gpr[28] = r28; ctx->gpr[29] = r29;
    ctx->gpr[30] = r30; ctx->gpr[31] = r31; ctx->fpr[0] = f0; ctx->cr = cr;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    _mm_store_si128((__m128i*)&ctx->vr[1], v1);
    _mm_store_si128((__m128i*)&ctx->vr[13], v13);
    _mm_store_si128((__m128i*)&ctx->vr[31], v31);
    func_0021AE98(ctx);
    r1 = ctx->gpr[1]; r2 = ctx->gpr[2]; r11 = ctx->gpr[11]; r23 = ctx->gpr[23]; r24 = ctx->gpr[24];
    r26 = ctx->gpr[26]; f0 = ctx->fpr[0]; cr = ctx->cr;
    v0 = _mm_load_si128((const __m128i*)&ctx->vr[0]);
    v1 = _mm_load_si128((const __m128i*)&ctx->vr[1]);
    v13 = _mm_load_si128((const __m128i*)&ctx->vr[13]);
    goto loc_0021FCFC;

loc_0021FD78:
    r3 = r31;
    r28 = r29;
    ctx->lr = 0x0021FD84u;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[22] = r22; ctx->gpr[23] = r23; ctx->gpr[24] = r24;
    ctx->gpr[25] = r25; ctx->gpr[27] = r27; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[30] = r30;
    ctx->gpr[31] = r31; ctx->cr = cr;
    func_0021F4B8(ctx);
    r1 = ctx->gpr[1]; r2 = ctx->gpr[2]; r23 = ctx->gpr[23]; r24 = ctx->gpr[24]; r25 = ctx->gpr[25];
    r26 = ctx->gpr[26]; r27 = ctx->gpr[27]; r28 = ctx->gpr[28]; r29 = ctx->gpr[29]; r30 = ctx->gpr[30];
    r31 = ctx->gpr[31]; f0 = ctx->fpr[0]; cr = ctx->cr;
    v0 = _mm_load_si128((const __m128i*)&ctx->vr[0]);
    v1 = _mm_load_si128((const __m128i*)&ctx->vr[1]);
    v13 = _mm_load_si128((const __m128i*)&ctx->vr[13]);
    v31 = _mm_load_si128((const __m128i*)&ctx->vr[31]);
    r0 = pnh_ld32(vmb, (uint32_t)(r28 + 0x30u)); r28 += 0x30u;
    r3 = ctx->gpr[3]; r22 = r3;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) == 0u) goto loc_0021FC08;

loc_0021FD98:
    r9 = pnh_ld32(vmb, (uint32_t)(r27 + 0u));
    r3 = r31;
    r11 = pnh_ld32(vmb, (uint32_t)(r9 + 0x24u));
    r0 = pnh_ld32(vmb, (uint32_t)(r11 + 0u));
    pnh_st64(vmb, (uint32_t)(r1 + 0x28u), r2);
    ctx->ctr = (uint32_t)r0;
    r2 = pnh_ld32(vmb, (uint32_t)(r11 + 4u));
    ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[11] = r11; ctx->cr = cr;
    ps3_indirect_call(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r1 = ctx->gpr[1]; r11 = ctx->gpr[11]; f0 = ctx->fpr[0]; cr = ctx->cr;
    v0 = _mm_load_si128((const __m128i*)&ctx->vr[0]);
    v1 = _mm_load_si128((const __m128i*)&ctx->vr[1]);
    v13 = _mm_load_si128((const __m128i*)&ctx->vr[13]);
    r2 = 0x0078BFC0u;
    r3 = ctx->gpr[3]; r26 = r3;
    goto loc_0021FCE4;

loc_0021FDC8:
    r0 = 0x70u;
    v0 = _mm_shuffle_epi32(v31, 0x00);
    v1 = _mm_shuffle_epi32(v31, 0x55);
    {
        uint32_t val = ((uint32_t*)&v31)[2];
        uint32_t d[4] = {val, val, val, val};
        memcpy(&v13, d, 16);
    }
    ppu_stvx16((uint32_t)((r1 + r0) & ~0xFu), &v0);
    r0 = 0x80u;
    { float ff = pnh_ldf32(vmb, (uint32_t)(r1 + 0x70u)); f0 = ff; pnh_stf32(vmb, (uint32_t)(r11 + 0u), ff); }
    ppu_stvx16((uint32_t)((r1 + r0) & ~0xFu), &v1);
    r0 = 0x90u;
    { float ff = pnh_ldf32(vmb, (uint32_t)(r1 + 0x80u)); f0 = ff; pnh_stf32(vmb, (uint32_t)(r11 + 4u), ff); }
    ppu_stvx16((uint32_t)((r1 + r0) & ~0xFu), &v13);
    r9 = pnh_ld32(vmb, (uint32_t)(r29 + 0x18u));
    { float ff = pnh_ldf32(vmb, (uint32_t)(r1 + 0x90u)); f0 = ff; cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0); pnh_stf32(vmb, (uint32_t)(r11 + 8u), ff); }
    if ((cr & 4u) == 0u) goto loc_0021FCE4;
    r4 = r28 + 0x14u;
    r3 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7EC4u));
    r4 = (uint32_t)r4;
    ctx->lr = 0x0021FE20u;
    ctx->gpr[0] = r0; ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[9] = r9; ctx->gpr[11] = r11;
    ctx->gpr[22] = r22; ctx->gpr[23] = r23; ctx->gpr[24] = r24; ctx->gpr[25] = r25; ctx->gpr[26] = r26;
    ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[30] = r30; ctx->fpr[0] = f0; ctx->cr = cr;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    _mm_store_si128((__m128i*)&ctx->vr[1], v1);
    _mm_store_si128((__m128i*)&ctx->vr[13], v13);
    _mm_store_si128((__m128i*)&ctx->vr[31], v31);
    func_0018A058(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r1 = ctx->gpr[1]; r2 = ctx->gpr[2]; r11 = ctx->gpr[11]; r22 = ctx->gpr[22]; r23 = ctx->gpr[23];
    r24 = ctx->gpr[24]; r25 = ctx->gpr[25]; r26 = ctx->gpr[26]; r27 = ctx->gpr[27]; r28 = ctx->gpr[28];
    r29 = ctx->gpr[29]; r30 = ctx->gpr[30]; r31 = ctx->gpr[31]; f0 = ctx->fpr[0]; cr = ctx->cr;
    v0 = _mm_load_si128((const __m128i*)&ctx->vr[0]);
    v1 = _mm_load_si128((const __m128i*)&ctx->vr[1]);
    v13 = _mm_load_si128((const __m128i*)&ctx->vr[13]);
    v31 = _mm_load_si128((const __m128i*)&ctx->vr[31]);
    goto loc_0021FCE4;
}

/* ===========================================================================
 * 7aa. func_00114F60 -- vehicle visibility / distance SIMD block (Wave 79
 *      profile 1.0% of main thread; 312 lifted lines, 11 direct calls + 2
 *      car_v233 hooks).  Keeps v0/v1/v2/v10/v11/v12/v13/v29/v30/v31 in locals,
 *      replaces the scalar ppu_vldf4/vstf4 templates with SSE intrinsics, and
 *      preserves the car_v233_dscale / car_v233_vis hooks and CR save/restore.
 * =========================================================================*/
static inline int ppu_native_00114F60(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r2_0 = ctx->gpr[2];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t r4_0 = ctx->gpr[4];
    const uint64_t r5_0 = ctx->gpr[5];
    const uint64_t r6_0 = ctx->gpr[6];
    const uint64_t r21_0 = ctx->gpr[21], r22_0 = ctx->gpr[22], r23_0 = ctx->gpr[23];
    const uint64_t r24_0 = ctx->gpr[24], r25_0 = ctx->gpr[25], r26_0 = ctx->gpr[26];
    const uint64_t r27_0 = ctx->gpr[27], r28_0 = ctx->gpr[28], r29_0 = ctx->gpr[29];
    const uint64_t r30_0 = ctx->gpr[30], r31_0 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    double f0 = ctx->fpr[0], f1 = 0, f12 = 0, f13 = 0, f31 = ctx->fpr[31];
    uint32_t cr = ctx->cr;
    __m128i v0 = _mm_setzero_si128(), v1 = _mm_setzero_si128(), v2 = _mm_setzero_si128();
    __m128i v10 = _mm_setzero_si128(), v11 = _mm_setzero_si128(), v12 = _mm_setzero_si128(), v13 = _mm_setzero_si128();
    __m128i v29 = _mm_load_si128((const __m128i*)&ctx->vr[29]);
    __m128i v30 = _mm_load_si128((const __m128i*)&ctx->vr[30]);
    __m128i v31 = _mm_load_si128((const __m128i*)&ctx->vr[31]);
    uint64_t r0 = 0, r1 = r1_0 - 0x160u, r9 = 0, r10 = 0, r11 = 0;
    ctx->gpr[1] = r1;

    ctx->gpr[12] = cr;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    ppu_stvx16((uint32_t)((r1 + 0xC0u) & ~0xFu), &v29);
    ppu_stvx16((uint32_t)((r1 + 0xD0u) & ~0xFu), &v30);
    ppu_stvx16((uint32_t)((r1 + 0xE0u) & ~0xFu), &v31);
    pnh_st64(vmb, (uint32_t)(r1 + 0x100u), r21_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x110u), r23_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x120u), r25_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x128u), r26_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x130u), r27_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x148u), r30_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x150u), r31_0);
    { uint64_t tmp; memcpy(&tmp, &f31, 8); pnh_st64(vmb, (uint32_t)(r1 + 0x158u), tmp); }
    ctx->gpr[27] = r3_0;
    pnh_st64(vmb, (uint32_t)(r1 + 0x108u), r22_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x118u), r24_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x138u), r28_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x140u), r29_0);
    ctx->gpr[30] = pnh_ld32(vmb, (uint32_t)(r2_0 - 0x7E0Cu));
    ctx->gpr[26] = r4_0;
    ctx->gpr[21] = r5_0;
    ctx->gpr[23] = r6_0;
    ctx->gpr[31] = r3_0;
    ctx->gpr[25] = r4_0;
    pnh_st32(vmb, (uint32_t)(r1 + 0x168u), cr);
    pnh_st64(vmb, (uint32_t)(r1 + 0x170u), lr64);
    ctx->gpr[0] = pnh_ld16(vmb, (uint32_t)(r3_0 + 0x92u));
    ctx->gpr[9] = pnh_ld32(vmb, (uint32_t)(r4_0 + 0x284u));
    ctx->gpr[0] = ctx->gpr[0] & ctx->gpr[9];
    ctx->gpr[0] = ppc_rlwinm((uint32_t)ctx->gpr[0], 0, 29, 31);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)ctx->gpr[0], 0);
    if ((cr & 2u) != 0u) goto loc_001151C0;
    ctx->gpr[0] = pnh_ld8(vmb, (uint32_t)(r4_0 + 0x2C0u));
    ctx->gpr[28] = 1;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)ctx->gpr[0], 0);
    if ((cr & 2u) != 0u) goto loc_0011526C;

loc_00115000:
    ctx->gpr[9] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[26] + 0x2E0u));
    ctx->gpr[0] = 0x9B0u;
    ctx->gpr[3] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[27] + 4u));
    ctx->gpr[29] = 0xA0u;
    v30 = _mm_setzero_si128();
    v29 = _mm_set1_epi32(-1);
    v31 = _mm_loadu_si128((const __m128i*)(vmb + ((ctx->gpr[9] + ctx->gpr[0]) & ~0xFu)));
    ctx->lr = 0x00115020u;
    ctx->cr = cr;
    func_00355188(ctx);
    DRAIN_TRAMPOLINE(ctx);
    v2 = _mm_load_si128((const __m128i*)&ctx->vr[2]);
    ctx->gpr[9] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[30] - 0x7FA0u));
    v13 = _mm_alignr_epi8(v30, v29, 12);
    v2 = v241_i(_mm_sub_ps(v241_f(v2), v241_f(v31)));
    ctx->gpr[24] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[30] - 0x7F9Cu));
    ctx->gpr[0] = pnh_ld8(vmb, (uint32_t)(ctx->gpr[27] + 0x98u));
    ctx->gpr[3] = (uint32_t)ctx->gpr[31];
    v13 = _mm_alignr_epi8(v13, v30, 8);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)ctx->gpr[0], 0);
    f0 = (double)pnh_ldf32(vmb, (uint32_t)(ctx->gpr[9] + 0u));
    ctx->gpr[0] = 0x90u;
    pnh_stf32(vmb, (uint32_t)(ctx->gpr[1] + 0xA0u), (float)f0);
    {
        uint64_t ea = (ctx->gpr[1] + ctx->gpr[29]) & ~3ULL;
        uint32_t w; memcpy(&w, vmb + (uint32_t)ea, 4);
        v0 = v241_lane32(w, (uint32_t)(ea & 15) >> 2);
    }
    v31 = _mm_loadu_si128((const __m128i*)(vmb + ((uint32_t)ctx->gpr[24] & ~0xFu)));
    v1 = v241_vperm(v30, v0, v31);
    v0 = _mm_shuffle_epi32(v2, 0xAA);
    v1 = _mm_shuffle_epi32(v1, 0x00);
    v0 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v1)), v241_f(v30)));
    v2 = _mm_blendv_epi8(v2, v0, v13);
    v2 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v2), v241_f(v2)), v241_f(v30)));
    v0 = _mm_alignr_epi8(v2, v2, 4);
    v1 = _mm_alignr_epi8(v2, v2, 8);
    v2 = v241_i(_mm_add_ps(v241_f(v2), v241_f(v0)));
    v2 = v241_i(_mm_add_ps(v241_f(v2), v241_f(v1)));
    v2 = _mm_shuffle_epi32(v2, 0x00);
    ppu_stvx16((uint32_t)((ctx->gpr[1] + ctx->gpr[0]) & ~0xFu), &v2);
    f31 = (double)pnh_ldf32(vmb, (uint32_t)(ctx->gpr[1] + 0x90u));
    ctx->fpr[31] = f31;
    ctx->cr = cr;
    f31 = f31 * car_v233_dscale(ctx);
    ctx->fpr[31] = f31;
    if ((cr & 2u) != 0u) goto loc_00115274;
    ctx->gpr[22] = ppc_rlwinm((uint32_t)ctx->gpr[28], 0, 24, 31);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)ctx->gpr[22], 0);
    if ((cr & 2u) != 0u) goto loc_00115154;

loc_0011509C:
    ctx->gpr[0] = pnh_ld8(vmb, (uint32_t)(ctx->gpr[27] + 0x96u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)ctx->gpr[0], 0);
    if ((cr & 2u) != 0u) goto loc_00115288;
    ctx->gpr[28] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[27] + 0xCu));

loc_001150AC:
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)ctx->gpr[28], 0);
    ctx->gpr[3] = 0;
    if ((cr & 4u) == 0u) goto loc_001151C4;
    ctx->gpr[25] = (uint32_t)ctx->gpr[25];
    ctx->gpr[24] = 0;
    ctx->gpr[29] = 0;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)ctx->gpr[23], 0);
    cr = (cr & ~(0xFu << 16)) | (pnh_cr_s32((int32_t)ctx->gpr[23], 1) << 16);
    cr = (cr & ~(0xFu << 20)) | (pnh_cr_s32((int32_t)ctx->gpr[23], 2) << 20);
    cr = (cr & ~(0xFu << 12)) | (pnh_cr_s32((int32_t)ctx->gpr[22], 0) << 12);
    ctx->gpr[22] = cr;
    ctx->gpr[22] = ppc_rlwinm((uint32_t)ctx->gpr[22], 28, 0, 3);

loc_001150E0:
    ctx->gpr[0] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[27] + 0x20u));
    ctx->gpr[9] = ppc_rlwinm((uint32_t)ctx->gpr[29], 5, 0, 26);
    ctx->gpr[9] = ctx->gpr[9] + ctx->gpr[0];
    ctx->gpr[3] = (uint32_t)ctx->gpr[9];
    ctx->gpr[0] = pnh_ld8(vmb, (uint32_t)(ctx->gpr[3] + 0u));
    ctx->gpr[0] = ppc_rlwinm((uint32_t)ctx->gpr[0], 0, 25, 25);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)ctx->gpr[0], 0);
    if ((cr & 2u) == 0u) goto loc_00115140;
    ctx->gpr[31] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[3] + 0x10u));
    ctx->gpr[11] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[26] + 0x284u));
    ctx->gpr[9] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[31] + 0xCu));
    ctx->gpr[0] = pnh_ld16(vmb, (uint32_t)(ctx->gpr[9] + 6u));
    ctx->gpr[0] = ctx->gpr[0] & ctx->gpr[11];
    ctx->gpr[0] = ppc_rlwinm((uint32_t)ctx->gpr[0], 0, 29, 31);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)ctx->gpr[0], 0);
    if ((cr & 2u) != 0u) goto loc_00115140;
    if ((cr & (2u << 12)) != 0u) goto loc_00115230;
    if ((cr & (2u << 16)) != 0u) goto loc_00115250;

loc_00115128:
    if ((cr & (2u << 20)) != 0u) goto loc_00115370;
    ctx->gpr[22] = ppc_rlwinm((uint32_t)ctx->gpr[22], 4, 0, 31);
    cr = (cr & 0xFFFFFFF0u) | ((uint32_t)ctx->gpr[22] & 0xFu);
    ctx->gpr[22] = ppc_rlwinm((uint32_t)ctx->gpr[22], 28, 0, 31);
    if ((cr & 2u) != 0u) goto loc_00115290;
    ctx->gpr[24] = 1;

loc_00115140:
    ctx->gpr[29] = ctx->gpr[29] + 1u;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)ctx->gpr[28], (int32_t)ctx->gpr[29]);
    if ((cr & 2u) == 0u) goto loc_001150E0;
    ctx->gpr[3] = ppc_rlwinm((uint32_t)ctx->gpr[24], 0, 24, 31);
    goto loc_001151C4;

loc_00115154:
    ctx->gpr[0] = pnh_ld8(vmb, (uint32_t)(ctx->gpr[27] + 0x2Eu));
    ctx->gpr[10] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[30] - 0x7FFCu));
    ctx->gpr[0] = ppc_rlwinm((uint32_t)ctx->gpr[0], 2, 22, 29);
    ctx->gpr[11] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[26] + 0x2E0u));
    ctx->gpr[9] = pnh_ld8(vmb, (uint32_t)(ctx->gpr[27] + 0x2Fu));
    ctx->gpr[9] = ppc_rlwinm((uint32_t)ctx->gpr[9], 2, 0, 29);
    f12 = (double)pnh_ldf32(vmb, (uint32_t)(ctx->gpr[11] + 0x2A8u));
    ctx->gpr[9] = ctx->gpr[9] + 4u;
    f13 = (double)pnh_ldf32(vmb, (uint32_t)(ctx->gpr[10] + ctx->gpr[0]));
    ctx->gpr[0] = 0x70u;
    f13 = ppu_fp_single(ppu_fmul(f13, f12));
    ctx->gpr[9] = (uint64_t)(int64_t)(int32_t)ctx->gpr[9];
    f0 = (double)pnh_ldf32(vmb, (uint32_t)(ctx->gpr[10] + ctx->gpr[9]));
    f0 = ppu_fp_single(ppu_fmul(f0, f12));
    pnh_stf32(vmb, (uint32_t)(ctx->gpr[1] + 0xA0u), (float)f13);
    {
        uint64_t ea = (ctx->gpr[1] + ctx->gpr[29]) & ~3ULL;
        uint32_t w; memcpy(&w, vmb + (uint32_t)ea, 4);
        v0 = v241_lane32(w, (uint32_t)(ea & 15) >> 2);
    }
    v0 = v241_vperm(v30, v0, v31);
    pnh_stf32(vmb, (uint32_t)(ctx->gpr[1] + 0xA0u), (float)f0);
    v0 = _mm_shuffle_epi32(v0, 0x00);
    {
        uint64_t ea = (ctx->gpr[1] + ctx->gpr[29]) & ~3ULL;
        uint32_t w; memcpy(&w, vmb + (uint32_t)ea, 4);
        v1 = v241_lane32(w, (uint32_t)(ea & 15) >> 2);
    }
    v1 = v241_vperm(v30, v1, v31);
    v0 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v0)), v241_f(v30)));
    v1 = _mm_shuffle_epi32(v1, 0x00);
    ppu_stvx16((uint32_t)((ctx->gpr[1] + ctx->gpr[0]) & ~0xFu), &v0);
    f0 = (double)pnh_ldf32(vmb, (uint32_t)(ctx->gpr[1] + 0x70u));
    {
        double a = f0, b = f31;
        uint32_t cr_val = (a != a || b != b) ? 1 : (a < b) ? 8 : (a > b) ? 4 : 2;
        cr = (cr & ~0xFu) | cr_val;
    }
    if ((cr & 4u) == 0u) goto loc_001152AC;

loc_001151C0:
    ctx->gpr[3] = 0;

loc_001151C4:
    ctx->cr = cr;
    car_v233_vis(ctx);
    ctx->gpr[0] = 0xC0u;
    ctx->gpr[12] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[1] + 0x168u));
    ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)ctx->gpr[3];
    ctx->gpr[21] = r21_0;
    ctx->gpr[22] = r22_0;
    cr = (cr & 0xFF0FFFFFu) | ((uint32_t)ctx->gpr[12] & 0x00F00000u);
    ctx->gpr[23] = r23_0;
    cr = (cr & 0xFFF0FFFFu) | ((uint32_t)ctx->gpr[12] & 0x000F0000u);
    ctx->gpr[24] = r24_0;
    cr = (cr & 0xFFFF0FFFu) | ((uint32_t)ctx->gpr[12] & 0x0000F000u);
    v29 = _mm_loadu_si128((const __m128i*)(vmb + ((ctx->gpr[1] + ctx->gpr[0]) & ~0xFu)));
    ctx->gpr[0] = 0xD0u;
    ctx->gpr[25] = r25_0;
    ctx->gpr[26] = r26_0;
    ctx->gpr[27] = r27_0;
    ctx->gpr[28] = r28_0;
    v30 = _mm_loadu_si128((const __m128i*)(vmb + ((ctx->gpr[1] + ctx->gpr[0]) & ~0xFu)));
    ctx->gpr[0] = 0xE0u;
    ctx->gpr[29] = r29_0;
    ctx->gpr[30] = r30_0;
    ctx->gpr[31] = r31_0;
    { uint64_t tmp = pnh_ld64(vmb, (uint32_t)(ctx->gpr[1] + 0x158u)); memcpy(&f31, &tmp, 8); }
    v31 = _mm_loadu_si128((const __m128i*)(vmb + ((ctx->gpr[1] + ctx->gpr[0]) & ~0xFu)));
    ctx->gpr[0] = pnh_ld64(vmb, (uint32_t)(ctx->gpr[1] + 0x170u));
    ctx->gpr[1] = ctx->gpr[1] + 0x160u;
    ctx->lr = ctx->gpr[0];
    ctx->fpr[0] = f0; ctx->fpr[1] = f1; ctx->fpr[12] = f12; ctx->fpr[13] = f13; ctx->fpr[31] = f31;
    ctx->cr = cr;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    _mm_store_si128((__m128i*)&ctx->vr[1], v1);
    _mm_store_si128((__m128i*)&ctx->vr[2], v2);
    _mm_store_si128((__m128i*)&ctx->vr[10], v10);
    _mm_store_si128((__m128i*)&ctx->vr[11], v11);
    _mm_store_si128((__m128i*)&ctx->vr[12], v12);
    _mm_store_si128((__m128i*)&ctx->vr[13], v13);
    _mm_store_si128((__m128i*)&ctx->vr[29], v29);
    _mm_store_si128((__m128i*)&ctx->vr[30], v30);
    _mm_store_si128((__m128i*)&ctx->vr[31], v31);
    return 1;

loc_00115230:
    ctx->fpr[1] = f31;
    ctx->gpr[3] = ctx->gpr[31];
    ctx->gpr[4] = ctx->gpr[25];
    ctx->lr = 0x00115240u;
    ctx->cr = cr;
    func_001122A8(ctx);
    DRAIN_TRAMPOLINE(ctx);
    ctx->gpr[3] = ppc_rlwinm((uint32_t)ctx->gpr[3], 0, 24, 31);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)ctx->gpr[3], 0);
    if ((cr & 2u) != 0u) goto loc_00115140;
    if ((cr & (2u << 16)) == 0u) goto loc_00115128;

loc_00115250:
    ctx->gpr[3] = ctx->gpr[31];
    ctx->gpr[4] = ctx->gpr[25];
    ctx->gpr[5] = (uint32_t)ctx->gpr[21];
    ctx->gpr[24] = 1;
    ctx->lr = 0x00115264u;
    ctx->cr = cr;
    func_0014C340(ctx);
    DRAIN_TRAMPOLINE(ctx);
    goto loc_00115140;

loc_0011526C:
    ctx->gpr[28] = pnh_ld8(vmb, (uint32_t)(ctx->gpr[3] + 0x99u));
    goto loc_00115000;

loc_00115274:
    ctx->gpr[22] = ppc_rlwinm((uint32_t)ctx->gpr[28], 0, 24, 31);
    ctx->lr = 0x0011527Cu;
    ctx->cr = cr;
    func_00114BC0(ctx);
    DRAIN_TRAMPOLINE(ctx);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)ctx->gpr[22], 0);
    if ((cr & 2u) == 0u) goto loc_0011509C;
    goto loc_00115154;

loc_00115288:
    ctx->gpr[28] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[27] + 0x24u));
    goto loc_001150AC;

loc_00115290:
    ctx->gpr[3] = ctx->gpr[31];
    ctx->gpr[4] = ctx->gpr[25];
    ctx->gpr[5] = (uint32_t)ctx->gpr[21];
    ctx->gpr[24] = 1;
    ctx->lr = 0x001152A4u;
    ctx->cr = cr;
    func_0014C6F0(ctx);
    DRAIN_TRAMPOLINE(ctx);
    goto loc_00115140;

loc_001152AC:
    v0 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v1), v241_f(v1)), v241_f(v30)));
    ctx->gpr[0] = 0x80u;
    ppu_stvx16((uint32_t)((ctx->gpr[1] + ctx->gpr[0]) & ~0xFu), &v0);
    f0 = (double)pnh_ldf32(vmb, (uint32_t)(ctx->gpr[1] + 0x80u));
    {
        double a = f0, b = f31;
        uint32_t cr_val = (a != a || b != b) ? 1 : (a < b) ? 8 : (a > b) ? 4 : 2;
        cr = (cr & ~0xFu) | cr_val;
    }
    if ((cr & 8u) != 0u) goto loc_001151C0;
    ctx->gpr[3] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[31] + 0u));
    ctx->gpr[3] = ctx->gpr[3] + 0x68u;
    ctx->gpr[3] = (uint32_t)ctx->gpr[3];
    ctx->lr = 0x001152D4u;
    ctx->cr = cr;
    func_0038A058(ctx);
    DRAIN_TRAMPOLINE(ctx);
    v2 = _mm_load_si128((const __m128i*)&ctx->vr[2]);
    ctx->gpr[9] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[31] + 0u));
    v31 = _mm_or_si128(v2, v2);
    ctx->gpr[3] = pnh_ld16(vmb, (uint32_t)(ctx->gpr[9] + 0x6Eu));
    ctx->gpr[3] = (uint64_t)(int64_t)(int16_t)ctx->gpr[3];
    ctx->lr = 0x001152ECu;
    ctx->cr = cr;
    func_00387850(ctx);
    DRAIN_TRAMPOLINE(ctx);
    ctx->gpr[0] = 0xA0u;
    ctx->gpr[9] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[30] - 0x7F98u));
    f1 = ctx->fpr[1];
    pnh_stf32(vmb, (uint32_t)(ctx->gpr[1] + 0xA0u), (float)f1);
    v12 = _mm_setzero_si128();
    v10 = _mm_loadu_si128((const __m128i*)(vmb + ((uint32_t)ctx->gpr[24] & ~0xFu)));
    v11 = _mm_alignr_epi8(v29, v12, 4);
    {
        uint64_t ea = (ctx->gpr[1] + ctx->gpr[0]) & ~3ULL;
        uint32_t w; memcpy(&w, vmb + (uint32_t)ea, 4);
        v0 = v241_lane32(w, (uint32_t)(ea & 15) >> 2);
    }
    v1 = v241_vperm(v12, v0, v10);
    v0 = _mm_loadu_si128((const __m128i*)(vmb + ((uint32_t)ctx->gpr[9] & ~0xFu)));
    v13 = _mm_shuffle_epi32(v0, 0x00);
    v1 = _mm_shuffle_epi32(v1, 0x00);
    v31 = _mm_blendv_epi8(v31, v13, v11);
    v2 = _mm_blendv_epi8(v31, v1, v11);
    v0 = _mm_shuffle_epi32(v2, 0xFF);
    {
        float a[4], b[4];
        ppu_vldf4(&v0, a); ppu_vldf4(&v12, b);
        uint32_t d[4]; int t = 0;
        for (int i = 0; i < 4; i++) { int r = (a[i] > b[i]); d[i] = r ? ~0u : 0u; t += r; }
        memcpy(&v0, d, 16);
        uint32_t c6 = (t == 4 ? 8u : 0u) | (t == 0 ? 2u : 0u);
        cr = (cr & ~(0xFu << 4)) | (c6 << 4);
    }
    if ((cr & (8u << 4)) == 0u) goto loc_0011538C;
    ctx->gpr[7] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[27] + 4u));
    ctx->gpr[3] = ctx->gpr[1] + 0xB0u;
    ctx->gpr[7] = ctx->gpr[7] + 0xB0u;
    ctx->gpr[7] = (uint32_t)ctx->gpr[7];
    ctx->lr = 0x00115344u;
    ctx->cr = cr;
    _mm_store_si128((__m128i*)&ctx->vr[2], v2);
    func_003855F8(ctx);
    DRAIN_TRAMPOLINE(ctx);
    ctx->gpr[0] = 0xB0u;
    ctx->gpr[3] = ctx->gpr[25] + 0x800u;
    ctx->gpr[3] = (uint32_t)ctx->gpr[3];
    v2 = _mm_loadu_si128((const __m128i*)(vmb + ((ctx->gpr[1] + ctx->gpr[0]) & ~0xFu)));
    ctx->lr = 0x0011535Cu;
    ctx->cr = cr;
    _mm_store_si128((__m128i*)&ctx->vr[2], v2);
    func_00337878(ctx);
    DRAIN_TRAMPOLINE(ctx);
    ctx->gpr[3] = ppc_rlwinm((uint32_t)ctx->gpr[3], 0, 24, 31);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)ctx->gpr[3], 0);
    if ((cr & 2u) == 0u) goto loc_0011509C;
    goto loc_001151C0;

loc_00115370:
    ctx->gpr[3] = ctx->gpr[31];
    ctx->gpr[4] = ctx->gpr[25];
    ctx->gpr[5] = (uint32_t)ctx->gpr[21];
    ctx->gpr[24] = 1;
    ctx->lr = 0x00115384u;
    ctx->cr = cr;
    func_0014BD70(ctx);
    DRAIN_TRAMPOLINE(ctx);
    goto loc_00115140;

loc_0011538C:
    ctx->gpr[4] = ctx->gpr[31] + 0x50u;
    ctx->gpr[3] = ctx->gpr[25] + 0x800u;
    ctx->gpr[4] = (uint32_t)ctx->gpr[4];
    ctx->gpr[3] = (uint32_t)ctx->gpr[3];
    ctx->lr = 0x001153A0u;
    ctx->cr = cr;
    func_00337030(ctx);
    DRAIN_TRAMPOLINE(ctx);
    ctx->gpr[3] = ppc_rlwinm((uint32_t)ctx->gpr[3], 0, 24, 31);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)ctx->gpr[3], 0);
    if ((cr & 2u) == 0u) goto loc_0011509C;
    goto loc_001151C0;
}

/* ===========================================================================
 * 7ab. func_00261360 -- SIMD lane-mask builder (Wave 80 profile 0.5% of main
 *      thread; 82 lifted lines, 2 calls: 004B8B58 + 0041AF30).  Keeps the
 *      vector temps in locals and skips the dead ctx->vr stores before
 *      0041AF30 (leaf + trampoline never touch vector regs).
 * =========================================================================*/
static inline int ppu_native_00261360(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r2_0 = ctx->gpr[2];
    const uint64_t r4_0 = ctx->gpr[4];
    const uint64_t r5_0 = ctx->gpr[5];
    const uint64_t r30_0 = ctx->gpr[30], r31_0 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    __m128i v0 = _mm_setzero_si128(), v1 = _mm_setzero_si128(), v9 = _mm_setzero_si128();
    __m128i v10 = _mm_setzero_si128(), v11 = _mm_setzero_si128(), v12 = _mm_setzero_si128(), v13 = _mm_setzero_si128();
    uint64_t r0 = 0, r1 = r1_0 - 0x100u, r4 = r4_0, r5 = r5_0, r9 = 0, r30 = r30_0, r31 = r31_0;

    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r4, 0);
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0xF0u), r30_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0xF8u), r31_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x110u), lr64);
    r30 = pnh_ld32(vmb, (uint32_t)(r2_0 - 0x7C2Cu));
    ctx->gpr[3] = r1 + 0xB0u;
    r31 = r4;
    if ((cr & 8u) != 0u) goto loc_0026141C;
    r5 = r5_0;
    r4 = pnh_ld32(vmb, (uint32_t)(r5 + 0u));
    ctx->lr = 0x00261390u;
    ctx->gpr[1] = r1; ctx->gpr[4] = r4; ctx->gpr[30] = r30;
    func_004B8B58(ctx);
    r9 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7DB8u));
    v1 = _mm_set1_epi32(-1);
    ctx->gpr[11] = pnh_ld32(vmb, (uint32_t)(r30 - 0x7FD8u));
    r0 = 0xE0u;
    v0 = _mm_setzero_si128();
    r5 = r1 + 0x70u;
    v13 = _mm_loadu_si128((const __m128i*)(vmb + (r9 & ~0xFu)));
    r9 = 0xD0u;
    v9 = _mm_alignr_epi8(v1, v0, 4);
    ctx->gpr[3] = pnh_ld32(vmb, (uint32_t)(ctx->gpr[11] + 0u));
    v11 = _mm_loadu_si128((const __m128i*)(vmb + ((r1 + r0) & ~0xFu)));
    r0 = 0xC0u;
    v1 = _mm_alignr_epi8(v0, v1, 4);
    r5 = ppc_rlwinm((uint32_t)r5, 0, 0, 27);
    v10 = _mm_shuffle_epi32(v13, 0x00);
    r4 = (uint32_t)r31;
    v12 = _mm_loadu_si128((const __m128i*)(vmb + ((r1 + r9) & ~0xFu)));
    r9 = 0xB0u;
    v13 = _mm_loadu_si128((const __m128i*)(vmb + ((r1 + r0) & ~0xFu)));
    r0 = 0x70u;
    v11 = _mm_or_si128(_mm_andnot_si128(v9, v11), _mm_and_si128(v10, v9));
    v12 = _mm_and_si128(v12, v1);
    v13 = _mm_and_si128(v13, v1);
    v0 = _mm_loadu_si128((const __m128i*)(vmb + ((r1 + r9) & ~0xFu)));
    r9 = 0x80u;
    v0 = _mm_and_si128(v0, v1);
    ppu_stvx16((uint32_t)((r1 + r0) & ~0xFu), &v0);
    r0 = 0x90u;
    ppu_stvx16((uint32_t)((r1 + r9) & ~0xFu), &v13);
    r9 = 0xA0u;
    ppu_stvx16((uint32_t)((r1 + r0) & ~0xFu), &v12);
    ppu_stvx16((uint32_t)((r1 + r9) & ~0xFu), &v11);
    ctx->lr = 0x00261418u;
    ctx->gpr[0] = r0; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[9] = r9; ctx->gpr[31] = r31; ctx->cr = cr;
    func_0041AF30(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r1 = (uint32_t)ctx->gpr[1];
    cr = ctx->cr;

loc_0026141C:
    r0 = pnh_ld64(vmb, (uint32_t)(r1 + 0x110u));
    r30 = r30_0;
    r31 = r31_0;
    ctx->lr = r0;
    r1 = r1 + 0x100u;
    ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[30] = r30; ctx->gpr[31] = r31; ctx->cr = cr;
    return 1;
}

/* ===========================================================================
 * 7ac. func_004841F0 -- hash-table lookup (Wave 81 profile 0.5% of main
 *      thread; 276 lifted lines but only the first ~60 are reachable from
 *      this entry -- the rest is merged adjacent-function dead code).
 *      Pure leaf, 0 calls; mirrors the 64-bit abs/AND hash check and xer.
 * =========================================================================*/
static inline int ppu_native_004841F0(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r4_0 = ctx->gpr[4];
    const uint64_t r5_0 = ctx->gpr[5];
    const uint64_t r6_0 = ctx->gpr[6];
    const uint64_t r7_0 = ctx->gpr[7];
    const uint64_t r9_0 = ctx->gpr[9];
    const uint64_t r10_0 = ctx->gpr[10];
    const uint64_t r11_0 = ctx->gpr[11];
    const uint64_t r12_0 = ctx->gpr[12];
    const uint64_t r28_0 = ctx->gpr[28], r29_0 = ctx->gpr[29], r31_0 = ctx->gpr[31];
    uint32_t cr = ctx->cr;
    uint32_t xer = ctx->xer;
    uint64_t r0 = 0, r3 = ctx->gpr[3], r4 = r4_0, r5 = r5_0, r6 = r6_0, r7 = r7_0, r8 = 0;
    uint64_t r9 = r9_0, r10 = r10_0, r11 = r11_0, r12 = r12_0;
    uint64_t r28 = 0, r29 = 0, r31 = 0;
    uint32_t next_ea = 0;

    r8 = pnh_ld32(vmb, (uint32_t)(r3 + 0u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r8, 0);
    if ((cr & 2u) == 0u) goto loc_00484220;
loc_00484208:
    r0 = 0;
loc_0048420C:
    r3 = (uint32_t)r0;
    r28 = r28_0; r29 = r29_0; r31 = r31_0;
    ctx->gpr[0] = r0; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[6] = r6;
    ctx->gpr[7] = r7; ctx->gpr[8] = r8; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
    ctx->gpr[12] = r12; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[31] = r31;
    ctx->cr = cr; ctx->xer = xer;
    return 1;

loc_00484220:
    r28 = pnh_ld32(vmb, (uint32_t)(r4 + 0xCu));
    r29 = pnh_ld32(vmb, (uint32_t)(r4 + 0u));
    r31 = pnh_ld32(vmb, (uint32_t)(r4 + 4u));
    r4 = pnh_ld32(vmb, (uint32_t)(r4 + 8u));
    r11 = r29 ^ r31;
    r10 = pnh_ld32(vmb, (uint32_t)(r3 + 4u));
    r0 = r4 ^ r28;
    r12 = r11 ^ r0;
    {
        uint32_t _b = (uint32_t)r8;
        r9 = (uint64_t)(int64_t)(int32_t)(_b == 0 ? 0 : (uint32_t)r12 / _b);
    }
    r9 = (uint64_t)((int64_t)(int32_t)r9 * (int64_t)(int32_t)r8);
    r9 = r12 - r9;
    r9 = ppc_rlwinm((uint32_t)r9, 2, 0, 29);
    r9 = r9 + r10;
    r9 = (uint32_t)r9;
    r3 = pnh_ld32(vmb, (uint32_t)(r9 + 0u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if ((cr & 2u) == 0u) goto loc_00484274;
    goto loc_00484208;

loc_00484268:
    r3 = next_ea;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if ((cr & 2u) != 0u) goto loc_00484208;

loc_00484274:
    r5 = (uint32_t)r3;
    r0 = r3 + 4u;
    r11 = (uint32_t)r0;
    next_ea = pnh_ld32(vmb, (uint32_t)(r5 + 0x18u));
    if (next_ea != 0u && next_ea < 0xE0000000u)
        pnh_prefetch_t0(vmb + next_ea);
    r9 = pnh_ld32(vmb, (uint32_t)(r5 + 0u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, (int32_t)r12);
    if ((cr & 2u) == 0u) goto loc_00484268;
    r0 = pnh_ld32(vmb, (uint32_t)(r11 + 0u));
    r9 = pnh_ld32(vmb, (uint32_t)(r11 + 8u));
    r0 = r29 ^ r0;
    r6 = pnh_ld32(vmb, (uint32_t)(r11 + 0xCu));
    r9 = r4 ^ r9;
    r10 = pnh_ld32(vmb, (uint32_t)(r11 + 4u));
    r10 = r31 ^ r10;
    r6 = r28 ^ r6;
    /* Fold the four sraw-31 signed-abs sequences to their exact 64-bit
     * results plus the final sraw CA bit. */
    r7  = ((int32_t)r0  < 0) ? ~(uint64_t)r0  : (uint64_t)r0  - 1u;
    r11 = ((int32_t)r9  < 0) ? ~(uint64_t)r9  : (uint64_t)r9  - 1u;
    r8  = ((int32_t)r10 < 0) ? ~(uint64_t)r10 : (uint64_t)r10 - 1u;
    r9  = ((int32_t)r6  < 0) ? ~(uint64_t)r6  : (uint64_t)r6  - 1u;
    r11 = r11 & r7;
    r9  = r9 & r8;
    r0  = r9 & r11;
    xer = (xer & ~(1u << 29)) |
          ((((int32_t)r6 < 0) && ((r6 & 0x7FFFFFFFu) != 0u)) ? (1u << 29) : 0u);
    cr = (cr & ~(0xFu << 28)) | (pnh_cr_s32((int32_t)r0, 0) << 28);
    if ((cr & (8u << 28)) == 0u) goto loc_00484268;
    r0 = r3 + 0x14u;
    goto loc_0048420C;
}

/* ===========================================================================
 * 7ad. func_003F3890 -- tiny wrapper: compares *(u32*)(r3+0xC0) vs
 *      *(u32*)(r3+0xBC); if equal calls func_0041D3E0 and returns
 *      (ret & 0xFF) != 0, else returns 0.  Wave 85 (76 samples, 0.5% main).
 * =========================================================================*/
static inline int ppu_native_003F3890(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint64_t r1 = r1_0 - 0x80u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    ctx->gpr[9] = r3_0;
    const uint32_t r11 = pnh_ld32(vmb, (uint32_t)(r3_0 + 0xC0u));
    ctx->gpr[11] = r11;
    const uint32_t r0 = pnh_ld32(vmb, (uint32_t)(r3_0 + 0xBCu));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r11, (int32_t)r0);
    if ((cr & 2u) != 0u) {
        ctx->lr = 0x003F38CCu;
        ctx->gpr[1] = r1;
        ctx->gpr[10] = 0;
        ctx->cr = cr;
        func_0041D3E0(ctx);
        uint64_t r3 = ctx->gpr[3];
        r3 = ppc_rldicl(r3, 0, 56);
        r1 = ctx->gpr[1] + 0x80u;
        r3 = 0u - r3;
        const uint64_t r10 = ppc_rldicl(r3, 1, 63);
        ctx->lr = lr64;
        ctx->gpr[0] = lr64;
        ctx->gpr[1] = r1;
        ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)r10;
        ctx->gpr[10] = r10;
        return 1;
    }
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = r1 + 0x80u;
    ctx->gpr[3] = 0;
    ctx->gpr[10] = 0;
    ctx->cr = cr;
    return 1;
}

/* ===========================================================================
 * 7ae. Wave 86 small hot PPU batch (each 27-55 samples, 0.2-0.4% main):
 *      func_00362480 indirect-call wrapper
 *      func_00387640 func_003875D8 + modulo helper
 *      func_000286D8 indirect-call wrapper
 *      func_00202D00 array scan calling func_002028A0
 *      func_000DB480 linked-list lookup calling func_00488EB8
 *      func_00219BA8 func_00355420 + conditional func_0018A058
 * =========================================================================*/
/* Wave 86 batch: 6 small hot PPU functions. */

/* func_00362480: indirect-call wrapper (55 samples, 0.4% main). */
static inline int ppu_native_00362480(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t r4_0 = ctx->gpr[4];
    const uint64_t r5_0 = ctx->gpr[5];
    const uint64_t lr64 = ctx->lr;
    const uint64_t r11 = pnh_ld32(vmb, (uint32_t)(r5_0 + 0u));
    ctx->gpr[11] = r11;
    uint64_t r1 = r1_0 - 0x90u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    pnh_st32(vmb, (uint32_t)(r1 + 0x70u), (uint32_t)r3_0);
    pnh_st32(vmb, (uint32_t)(r1 + 0x74u), (uint32_t)r4_0);
    const uint64_t r9 = pnh_ld32(vmb, (uint32_t)(r11 + 0u));
    ctx->gpr[9] = r9;
    ctx->gpr[4] = r1 + 0x70u;
    const uint64_t r3 = r5_0;
    const uint32_t r0 = pnh_ld32(vmb, (uint32_t)(r9 + 0u));
    ctx->ctr = r0;
    ctx->gpr[2] = pnh_ld32(vmb, (uint32_t)(r9 + 4u));
    ctx->gpr[0] = r0;
    ctx->gpr[1] = r1;
    ctx->gpr[3] = r3;
    ps3_indirect_call(ctx);
    DRAIN_TRAMPOLINE(ctx);
    ctx->gpr[2] = 0x0078BFC0u;
    const uint64_t r3b = (uint32_t)ctx->gpr[3];
    r1 = ctx->gpr[1] + 0x90u;
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = r1;
    ctx->gpr[3] = r3b;
    return 1;
}

/* func_00387640: calls func_003875D8 and returns (r3 % (r4-r3+1)) + r3. */
static inline int ppu_native_00387640(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r2_0 = ctx->gpr[2];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t r4_0 = ctx->gpr[4];
    const uint64_t cs28 = ctx->gpr[28], cs29 = ctx->gpr[29], cs30 = ctx->gpr[30];
    const uint64_t lr64 = ctx->lr;
    uint64_t r1 = r1_0 - 0x90u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    const uint64_t r30 = pnh_ld32(vmb, (uint32_t)(r2_0 - 0x79F4u));
    const uint64_t r28 = r3_0;
    uint64_t r29 = r4_0 - r28;
    const uint64_t r3 = pnh_ld32(vmb, (uint32_t)(r30 - 0x8000u));
    ctx->lr = 0x00387670u;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[28] = r28; ctx->gpr[29] = r29;
    func_003875D8(ctx);
    r29 = r29 + 1u;
    const uint64_t r3b = ctx->gpr[3];
    const uint32_t b = (uint32_t)r29;
    const uint32_t q = (b == 0u) ? 0u : (uint32_t)r3b / b;
    const uint64_t r0 = (uint64_t)((int64_t)(int32_t)q * (int64_t)(int32_t)r29);
    uint64_t r3c = r3b - r0;
    r3c = r3c + r28;
    r1 = ctx->gpr[1] + 0x90u;
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = r1;
    ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)r3c;
    ctx->gpr[28] = cs28;
    ctx->gpr[29] = cs29;
    ctx->gpr[30] = cs30;
    return 1;
}

/* func_000286D8: indirect-call wrapper (37 samples, 0.3% main). */
static inline int ppu_native_000286D8(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t r4_0 = ctx->gpr[4];
    const uint64_t r5_0 = ctx->gpr[5];
    const uint64_t r6_0 = ctx->gpr[6];
    const uint64_t lr64 = ctx->lr;
    uint64_t r1 = r1_0 - 0x80u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    const uint64_t r11 = pnh_ld32(vmb, (uint32_t)(r6_0 + 0u));
    ctx->gpr[11] = r11;
    ctx->gpr[10] = r5_0;
    ctx->gpr[5] = r4_0;
    ctx->gpr[4] = r3_0;
    const uint64_t r3 = (uint32_t)r6_0;
    const uint64_t r9 = pnh_ld32(vmb, (uint32_t)(r11 + 0x14u));
    ctx->gpr[6] = r5_0;
    const uint32_t r0 = pnh_ld32(vmb, (uint32_t)(r9 + 0u));
    ctx->ctr = r0;
    const uint64_t r2 = pnh_ld32(vmb, (uint32_t)(r9 + 4u));
    ctx->gpr[0] = r0;
    ctx->gpr[1] = r1;
    ctx->gpr[2] = r2;
    ctx->gpr[3] = r3;
    ctx->gpr[9] = r9;
    ps3_indirect_call(ctx);
    DRAIN_TRAMPOLINE(ctx);
    ctx->gpr[2] = 0x0078BFC0u;
    const uint64_t r3b = (uint32_t)ctx->gpr[3];
    r1 = ctx->gpr[1] + 0x80u;
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = r1;
    ctx->gpr[2] = 0x0078BFC0u;
    ctx->gpr[3] = r3b;
    return 1;
}

/* func_00202D00: loop over array of 0xC0-byte entries, calling func_002028A0
 * when entry+0xAC == 0 (49 samples, 0.4% main). */
static inline int ppu_native_00202D00(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t cs28 = ctx->gpr[28], cs29 = ctx->gpr[29], cs31 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint64_t r1 = r1_0 - 0x90u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    const uint64_t r28 = r3_0 + 0x18u;
    uint64_t r11 = pnh_ld32(vmb, (uint32_t)(r28 + 4u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r11, 0);
    uint64_t r29 = 0, r31 = 0, r9 = ctx->gpr[9];
    if ((cr & 4u) == 0u) goto loc_00202D78;
loc_00202D40:
    r9 = pnh_ld32(vmb, (uint32_t)(r28 + 0u));
    r29 = r29 + 1u;
    r9 = r31 + r9;
    r31 = r31 + 0xC0u;
    r9 = (uint32_t)r9;
    ctx->gpr[3] = r9;
    {
        const uint32_t next_ea = r9 + 0xC0u;
        if (next_ea > r9 && next_ea < 0xE0000000u)
            pnh_prefetch_t0(vmb + next_ea);
        const uint64_t r0 = pnh_ld8(vmb, (uint32_t)(r9 + 0xACu));
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
        if ((cr & 2u) == 0u) goto loc_00202D38;
    }
    ctx->lr = 0x00202D68u;
    ctx->gpr[1] = r1; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->cr = cr;
    func_002028A0(ctx);
    r1 = ctx->gpr[1]; r9 = ctx->gpr[9];
    r11 = pnh_ld32(vmb, (uint32_t)(r28 + 4u));
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r11, (int32_t)r29);
    if ((cr & 4u) != 0u) goto loc_00202D40;
    goto loc_00202D78;
loc_00202D38:
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r11, (int32_t)r29);
    if ((cr & 4u) != 0u) goto loc_00202D40;
loc_00202D78:
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = r1 + 0x90u;
    ctx->gpr[9] = r9;
    ctx->gpr[11] = r11;
    ctx->gpr[28] = cs28;
    ctx->gpr[29] = cs29;
    ctx->gpr[31] = cs31;
    ctx->cr = cr;
    return 1;
}

/* func_000DB480: linked-list lookup, calls func_00488EB8 on match (49 samples). */
static inline int ppu_native_000DB480(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r2_0 = ctx->gpr[2];
    const uint64_t cs30 = ctx->gpr[30], cs31 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint64_t r1 = r1_0 - 0x90u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x80u), cs30);
    const uint64_t r30 = pnh_ld32(vmb, (uint32_t)(r2_0 - 0x7E60u));
    const uint64_t r8 = r1 + 0x70u;
    pnh_st64(vmb, (uint32_t)(r1 + 0xA0u), lr64);
    pnh_st64(vmb, (uint32_t)(r1 + 0x88u), cs31);
    uint64_t r11 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7FF4u));
    uint64_t r9 = pnh_ld32(vmb, (uint32_t)(r30 - 0x8000u));
    r9 = r9 + 4u;
    const uint32_t g10 = pnh_ld32(vmb, (uint32_t)(r11 + 0u));
    ctx->gpr[10] = g10;
    pnh_st32(vmb, (uint32_t)(r11 + 0u), (uint32_t)r8);
    const uint32_t key = (uint32_t)ctx->gpr[3];
    uint32_t cur = pnh_ld32(vmb, (uint32_t)r9);
    uint64_t r31 = 0;
    uint64_t r0 = lr64;
    for (;;) {
        r11 = (uint64_t)cur;
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r11, 0);
        r31 = (uint32_t)r11;
        r9 = r11 + 0x88u;
        if ((cr & 2u) != 0u) goto loc_000DB504;
        r0 = pnh_ld32(vmb, (uint32_t)(r31 + 0x78u));
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, (int32_t)key);
        if ((cr & 2u) == 0u) {
            cur = pnh_ld32(vmb, (uint32_t)r9);
            if (cur != 0u && cur < 0xE0000000u)
                pnh_prefetch_t0(vmb + cur);
            continue;
        }
        pnh_st32(vmb, (uint32_t)(r1 + 0x70u), (uint32_t)r9);
        pnh_st32(vmb, (uint32_t)(r1 + 0x74u), g10);
        ctx->lr = 0x000DB4E4u;
        ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[3] = r8; ctx->gpr[11] = r11; ctx->gpr[30] = r30; ctx->cr = cr;
        func_00488EB8(ctx);
        cr = ctx->cr;
        const uint64_t r0b = pnh_ld64(vmb, (uint32_t)(r1 + 0xA0u));
        ctx->lr = r0b;
        ctx->gpr[0] = r0b; ctx->gpr[1] = r1 + 0x90u; ctx->gpr[3] = r31; ctx->gpr[8] = r8;
        ctx->gpr[30] = cs30; ctx->gpr[31] = cs31;
        return 1;
    }
loc_000DB504:
    pnh_st32(vmb, (uint32_t)(r1 + 0x70u), (uint32_t)r9);
    pnh_st32(vmb, (uint32_t)(r1 + 0x74u), g10);
    ctx->lr = 0x000DB518u;
    ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[3] = r8; ctx->gpr[11] = r11; ctx->gpr[30] = r30; ctx->cr = cr;
    func_00488EB8(ctx);
    cr = ctx->cr;
    {
        const uint64_t r0b = pnh_ld64(vmb, (uint32_t)(r1 + 0xA0u));
        ctx->lr = r0b;
        ctx->gpr[0] = r0b; ctx->gpr[1] = r1 + 0x90u; ctx->gpr[3] = 0; ctx->gpr[8] = r8;
        ctx->gpr[30] = cs30; ctx->gpr[31] = cs31;
    }
    return 1;
}

/* func_00219BA8: calls func_00355420 then conditionally func_0018A058 (49 samples). */
static inline int ppu_native_00219BA8(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r2_0 = ctx->gpr[2];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t cs28 = ctx->gpr[28], cs29 = ctx->gpr[29], cs30 = ctx->gpr[30];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint64_t r1 = r1_0 - 0x90u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    const uint64_t r29 = r3_0;
    const uint64_t r3 = (uint32_t)r3_0;
    const uint64_t r30 = pnh_ld32(vmb, (uint32_t)(r2_0 - 0x7C90u));
    ctx->lr = 0x00219BD0u;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[29] = r29; ctx->gpr[30] = r30;
    func_00355420(ctx);
    cr = ctx->cr;
    uint64_t r0 = pnh_ld8(vmb, (uint32_t)(r29 + 0x1B1u));
    const uint64_t r28 = r29 + 0x110u;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    ctx->gpr[4] = (uint32_t)r28;
    if ((cr & 2u) != 0u) goto loc_00219C04;
    r0 = pnh_ld32(vmb, (uint32_t)(r28 + 8u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 8u) != 0u) goto loc_00219C20;
loc_00219BF4:
    {
        uint64_t r3b = pnh_ld32(vmb, (uint32_t)(r30 - 0x7FE4u));
        r3b = r3b + 0x30u;
        ctx->lr = 0x00219C00u;
        ctx->gpr[0] = r0; ctx->gpr[3] = r3b; ctx->gpr[28] = r28; ctx->cr = cr;
        func_0018A058(ctx);
        DRAIN_TRAMPOLINE(ctx);
        cr = ctx->cr;
    }
loc_00219C04:
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = r1 + 0x90u;
    ctx->gpr[28] = cs28;
    ctx->gpr[29] = cs29;
    ctx->gpr[30] = cs30;
    ctx->cr = cr;
    return 1;
loc_00219C20:
    r0 = pnh_ld32(vmb, (uint32_t)(r28 + 4u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 8u) == 0u) goto loc_00219BF4;
    goto loc_00219C04;
}

/* ===========================================================================
 * 7af. Wave 87 small/medium hot PPU batch (each 28-51 samples, 0.2-0.4% main):
 *      func_0025B7D8 array loop calling func_003AA448/func_0044B4B8
 *      func_00355188 pure vector math
 *      func_00114250 state check + vector copy + func_002527A8
 *      func_00202D98 vector copy + func_003855F8 + tail-call trampoline
 *      func_0032DB80 atomic add + conditional func_00447DAC
 *      func_002039A0 indirect call + vector copy or func_003576C8
 *      func_0037F258 pure vector math + func_0037F0A8
 *      func_0025B9C8 setup + func_0041AC80/0029B460/0025B920 + indirect
 * =========================================================================*/
/* Wave 87 batch: 8 small/medium hot PPU functions. */

/* func_0025B7D8: loop over array calling func_003AA448 + func_0044B4B8 (35 samples). */
static inline int ppu_native_0025B7D8(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t r4_0 = ctx->gpr[4];
    const uint64_t cs27 = ctx->gpr[27], cs28 = ctx->gpr[28], cs29 = ctx->gpr[29], cs31 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint64_t r1 = r1_0 - 0xA0u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x88u), cs29);
    const uint64_t r29 = r3_0 + 0x88u;
    pnh_st64(vmb, (uint32_t)(r1 + 0xB0u), lr64);
    pnh_st64(vmb, (uint32_t)(r1 + 0x78u), cs27);
    pnh_st64(vmb, (uint32_t)(r1 + 0x80u), cs28);
    pnh_st64(vmb, (uint32_t)(r1 + 0x98u), cs31);
    uint64_t r0 = pnh_ld32(vmb, (uint32_t)(r29 + 4u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    uint64_t r27 = (uint32_t)r4_0;
    uint64_t r31 = 0, r28 = 0, r9 = 0, r3 = 0;
    if ((cr & 4u) == 0u) goto loc_0025B88C;
    for (;;) {
        r28 = (uint64_t)ppc_rlwinm((uint32_t)r31, 2, 0, 29);
        r9 = pnh_ld32(vmb, (uint32_t)(r29 + 0u));
        r31 = r31 + 1u;
        r9 = r28 + r9;
        r9 = (uint32_t)r9;
        const uint32_t next_slot = r9 + 4u;
        if (next_slot > r9 && next_slot < 0xE0000000u)
            pnh_prefetch_t0(vmb + next_slot);
        const uint64_t r11v = pnh_ld32(vmb, r9 + 0u);
        ctx->gpr[11] = r11v;
        r3 = pnh_ld32(vmb, (uint32_t)(r11v + 0x10u));
        ctx->lr = 0x0025B83Cu;
        ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[9] = r9;
        ctx->gpr[27] = r27; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[31] = r31; ctx->cr = cr;
        func_003AA448(ctx);
        DRAIN_TRAMPOLINE(ctx);
        r1 = ctx->gpr[1];
        r27 = ctx->gpr[27];
        ctx->gpr[4] = r27;
        r3 = (uint32_t)ctx->gpr[3];
        ctx->lr = 0x0025B84Cu;
        ctx->gpr[3] = r3;
        func_0044B4B8(ctx);
        r3 = ctx->gpr[3];
        cr = ctx->cr;
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
        if ((cr & 2u) != 0u) break;
        r0 = pnh_ld32(vmb, (uint32_t)(r29 + 4u));
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, (int32_t)r31);
        if ((cr & 4u) == 0u) goto loc_0025B88C;
    }
    r9 = pnh_ld32(vmb, (uint32_t)(r29 + 0u));
    r9 = r28 + r9;
    r9 = (uint32_t)r9;
    r3 = pnh_ld32(vmb, (uint32_t)(r9 + 0u));
    r3 = (uint32_t)r3;
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = r1 + 0xA0u;
    ctx->gpr[3] = r3;
    ctx->gpr[9] = r9;
    ctx->gpr[27] = cs27;
    ctx->gpr[28] = cs28;
    ctx->gpr[29] = cs29;
    ctx->gpr[31] = cs31;
    ctx->cr = cr;
    return 1;
loc_0025B88C:
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = r1 + 0xA0u;
    ctx->gpr[3] = 0;
    ctx->gpr[27] = cs27;
    ctx->gpr[28] = cs28;
    ctx->gpr[29] = cs29;
    ctx->gpr[31] = cs31;
    ctx->cr = cr;
    return 1;
}

/* func_00355188: pure vector math (28 samples). */
static inline int ppu_native_00355188(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r2_0 = ctx->gpr[2];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t cs30 = ctx->gpr[30];
    uint32_t cr = ctx->cr;
    __m128i v0 = _mm_set1_epi32(-1);
    __m128i v1 = _mm_setzero_si128();
    __m128i v2 = _mm_setzero_si128(), v9 = _mm_setzero_si128(), v10 = _mm_setzero_si128();
    __m128i v8 = _mm_load_si128((const __m128i*)&ctx->vr[8]);
    __m128i v11 = _mm_load_si128((const __m128i*)&ctx->vr[11]);
    __m128i v12 = _mm_load_si128((const __m128i*)&ctx->vr[12]);
    __m128i v13 = _mm_setzero_si128();
    uint64_t r0 = pnh_ld8(vmb, (uint32_t)(r3_0 + 0x64u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    v13 = _mm_alignr_epi8(v1, v0, 4);
    const uint64_t r30 = pnh_ld32(vmb, (uint32_t)(r2_0 - 0x7AF0u));
    ctx->gpr[7] = r3_0;
    uint64_t r10 = ctx->gpr[10];
    if ((cr & 2u) != 0u) goto loc_00355250;
    r0 = pnh_ld32(vmb, (uint32_t)(r3_0 + 0x1Cu));
    v8 = v1;
    v12 = _mm_alignr_epi8(v1, v0, 4);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    v11 = _mm_alignr_epi8(v0, v1, 4);
    r10 = (uint32_t)r0;
    if ((cr & 2u) != 0u) goto loc_00355250;
    {
        uint64_t r9 = 0x90u;
        const uint64_t g8 = pnh_ld32(vmb, (uint32_t)(r3_0 + 0x14u));
        ctx->gpr[8] = g8;
        uint64_t r0b = 0x80u;
        uint64_t r11 = pnh_ld32(vmb, (uint32_t)(r3_0 + 0x60u));
        r10 = pnh_ld32(vmb, (uint32_t)(r10 + 0xF8u));
        r11 = r11 + 1u;
        { uint64_t ea = (r3_0 + r9) & ~0xFULL; v1 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        r11 = (uint64_t)ppc_rlwinm((uint32_t)r11, 6, 0, 25);
        r9 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7FA8u));
        r11 = r11 + r10;
        r11 = (uint32_t)r11;
        { uint64_t ea = (r9) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        r9 = 0x20u;
        v10 = _mm_shuffle_epi32(v0, 0x00);
        { uint64_t ea = (g8 + r0b) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        r0b = 0x10u;
        v0 = _mm_and_si128(v0, v12);
        { uint64_t ea = (r11) & ~0xFULL; v12 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        { uint64_t ea = (r11 + r0b) & ~0xFULL; v13 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        r0b = 0x30u;
        v1 = v241_i(_mm_add_ps(v241_f(v1), v241_f(v0)));
        { uint64_t ea = (r11 + r9) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        { uint64_t ea = (r11 + r0b) & ~0xFULL; v9 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        v1 = _mm_or_si128(_mm_andnot_si128(v11, v1), _mm_and_si128(v10, v11));
        v11 = _mm_shuffle_epi32(v1, 0x00);
        v10 = _mm_shuffle_epi32(v1, 0x55);
        v1 = _mm_shuffle_epi32(v1, 0xAA);
        v12 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v11)), v241_f(v8)));
        v13 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v10)), v241_f(v12)));
        v0 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v1)), v241_f(v13)));
        v2 = v241_i(_mm_add_ps(v241_f(v0), v241_f(v9)));
        ctx->gpr[0] = r0b; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11; ctx->gpr[30] = cs30; ctx->cr = cr;
        _mm_store_si128((__m128i*)&ctx->vr[0], v0);
        _mm_store_si128((__m128i*)&ctx->vr[1], v1);
        _mm_store_si128((__m128i*)&ctx->vr[2], v2);
        _mm_store_si128((__m128i*)&ctx->vr[8], v8);
        _mm_store_si128((__m128i*)&ctx->vr[9], v9);
        _mm_store_si128((__m128i*)&ctx->vr[10], v10);
        _mm_store_si128((__m128i*)&ctx->vr[11], v11);
        _mm_store_si128((__m128i*)&ctx->vr[12], v12);
        _mm_store_si128((__m128i*)&ctx->vr[13], v13);
        return 1;
    }
loc_00355250:
    {
        uint64_t r11 = pnh_ld32(vmb, (uint32_t)(r3_0 + 0x14u));
        uint64_t r0b = 0x80u;
        uint64_t r9 = 0x90u;
        { uint64_t ea = (r11 + r0b) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        { uint64_t ea = (r3_0 + r9) & ~0xFULL; v1 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        v0 = _mm_and_si128(v0, v13);
        v2 = v241_i(_mm_add_ps(v241_f(v1), v241_f(v0)));
        ctx->gpr[0] = r0b; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11; ctx->gpr[30] = cs30; ctx->cr = cr;
        _mm_store_si128((__m128i*)&ctx->vr[0], v0);
        _mm_store_si128((__m128i*)&ctx->vr[1], v1);
        _mm_store_si128((__m128i*)&ctx->vr[2], v2);
        _mm_store_si128((__m128i*)&ctx->vr[8], v8);
        _mm_store_si128((__m128i*)&ctx->vr[11], v11);
        _mm_store_si128((__m128i*)&ctx->vr[12], v12);
        _mm_store_si128((__m128i*)&ctx->vr[13], v13);
        return 1;
    }
}

/* func_00114250: state check + conditional vector copy + func_002527A8 (33 samples). */
static inline int ppu_native_00114250(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r2_0 = ctx->gpr[2];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t cs30 = ctx->gpr[30], cs31 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint64_t r1 = r1_0 - 0xC0u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    uint64_t r0 = pnh_ld8(vmb, (uint32_t)(r3_0 + 0x9Bu));
    ctx->gpr[4] = (uint32_t)r3_0;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    const uint64_t r30 = pnh_ld32(vmb, (uint32_t)(r2_0 - 0x7E0Cu));
    const uint64_t r31 = r3_0;
    uint64_t r9 = ctx->gpr[9];
    if ((cr & 2u) == 0u) goto loc_00114290;
    r9 = pnh_ld8(vmb, (uint32_t)(r3_0 + 0x96u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0);
    if ((cr & 2u) != 0u) goto loc_00114288;
loc_001142A8:
    r0 = pnh_ld8(vmb, (uint32_t)(r3_0 + 0x97u));
    cr = (cr & ~(0xFu << 4)) | (pnh_cr_s32((int32_t)r9, 2) << 4);
    r0 = (uint64_t)ppc_rlwinm((uint32_t)r0, 0, 31, 31);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) == 0u) goto loc_001142E0;
loc_001142BC:
    r0 = pnh_ld8(vmb, (uint32_t)(r31 + 0x9Au));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) == 0u) goto loc_00114288;
loc_00114290:
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = r1 + 0xC0u;
    ctx->gpr[9] = r9;
    ctx->gpr[30] = cs30;
    ctx->gpr[31] = cs31;
    ctx->cr = cr;
    return 1;
loc_00114288:
    pnh_st8(vmb, (uint32_t)(r31 + 0x98u), 0);
    ctx->lr = lr64;
    ctx->gpr[0] = lr64;
    ctx->gpr[1] = r1 + 0xC0u;
    ctx->gpr[9] = r9;
    ctx->gpr[30] = cs30;
    ctx->gpr[31] = cs31;
    ctx->cr = cr;
    return 1;
loc_001142E0:
    ctx->gpr[5] = r1 + 0x70u;
    if ((cr & (2u << 4)) == 0u) goto loc_001142BC;
    {
        uint64_t r11 = pnh_ld16(vmb, (uint32_t)(r3_0 + 0x94u));
        r9 = pnh_ld32(vmb, (uint32_t)(r3_0 + 4u));
        r11 = (uint64_t)(int64_t)(int16_t)r11;
        uint64_t r3 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7FB8u));
        r11 = r11 + 1u;
        r0 = pnh_ld32(vmb, (uint32_t)(r9 + 0xF8u));
        r11 = (uint64_t)ppc_rlwinm((uint32_t)r11, 6, 0, 25);
        r9 = 0x10u;
        r11 = r11 + r0;
        r0 = 0x70u;
        r11 = (uint32_t)r11;
        __m128i v0;
        { uint64_t ea = (r11) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        ppu_stvx16((uint32_t)((r1 + r0) & ~0xFULL), &v0);
        r0 = 0x80u;
        { uint64_t ea = (r11 + r9) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        r9 = 0x20u;
        ppu_stvx16((uint32_t)((r1 + r0) & ~0xFULL), &v0);
        r0 = 0x90u;
        { uint64_t ea = (r11 + r9) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        r9 = 0x30u;
        ppu_stvx16((uint32_t)((r1 + r0) & ~0xFULL), &v0);
        r0 = 0xA0u;
        { uint64_t ea = (r11 + r9) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        ppu_stvx16((uint32_t)((r1 + r0) & ~0xFULL), &v0);
        ctx->lr = 0x0011434Cu;
        ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[11] = r11; ctx->gpr[31] = r31; ctx->cr = cr;
        _mm_store_si128((__m128i*)&ctx->vr[0], v0);
        func_002527A8(ctx);
        r1 = ctx->gpr[1]; r9 = ctx->gpr[9]; cr = ctx->cr;
        goto loc_001142BC;
    }
}

/* func_00202D98: vector copy + func_003855F8 + tail-call trampoline (51 samples). */
static inline int ppu_native_00202D98(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t cs28 = ctx->gpr[28], cs29 = ctx->gpr[29], cs31 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    __m128i v0 = _mm_load_si128((const __m128i*)&ctx->vr[0]);
    __m128i v1 = _mm_setzero_si128(), v2 = _mm_setzero_si128();
    uint64_t r1 = r1_0 - 0xA0u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x98u), cs31);
    const uint64_t r31 = r3_0;
    pnh_st64(vmb, (uint32_t)(r1 + 0xB0u), lr64);
    pnh_st64(vmb, (uint32_t)(r1 + 0x88u), cs29);
    const uint64_t g8 = r31 + 0x40u;
    ctx->gpr[8] = g8;
    pnh_st64(vmb, (uint32_t)(r1 + 0x80u), cs28);
    uint64_t r11 = pnh_ld32(vmb, (uint32_t)(r31 + 0x9Cu));
    uint64_t r10 = (uint32_t)g8;
    uint64_t r0 = pnh_ld32(vmb, (uint32_t)(r31 + 0xA4u));
    const uint64_t g6 = 0x10u;
    const uint64_t g5 = 0x20u;
    const uint64_t g4 = 0x30u;
    ctx->gpr[6] = g6;
    ctx->gpr[5] = g5;
    ctx->gpr[4] = g4;
    uint64_t r3 = r1 + 0x70u;
    uint64_t r9 = pnh_ld32(vmb, (uint32_t)(r11 + 0x14u));
    const uint64_t r28 = (uint32_t)r31;
    ctx->gpr[7] = r10;
    uint64_t r29 = pnh_ld32(vmb, (uint32_t)(r9 + 0xF0u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, (int32_t)r29);
    if ((cr & 2u) != 0u) goto loc_00202E78;
    r11 = pnh_ld32(vmb, (uint32_t)(r31 + 0xA0u));
    r0 = pnh_ld32(vmb, (uint32_t)(r9 + 0xF8u));
    r9 = pnh_ld64(vmb, (uint32_t)(r11 + 0x60u));
    r9 = (uint64_t)ppc_sraw(&ctx->xer, (int32_t)r9, 0x16);
    r9 = r9 + 1u;
    r9 = (uint64_t)ppc_rlwinm((uint32_t)r9, 6, 0, 25);
    r9 = r9 + r0;
    r9 = (uint32_t)r9;
    { uint64_t ea = (r9) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    ppu_stvx16((uint32_t)(g8 & ~0xFULL), &v0);
    { uint64_t ea = (r9 + g6) & ~0xFULL; v1 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    ppu_stvx16((uint32_t)((r10 + g6) & ~0xFULL), &v1);
    { uint64_t ea = (r9 + g5) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    ppu_stvx16((uint32_t)((r10 + g5) & ~0xFULL), &v0);
    { uint64_t ea = (r9 + g4) & ~0xFULL; v1 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    ppu_stvx16((uint32_t)((r10 + g4) & ~0xFULL), &v1);
    { uint64_t ea = (r11) & ~0xFULL; v2 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    ctx->lr = 0x00202E34u;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[10] = r10; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[31] = r31; ctx->cr = cr;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    _mm_store_si128((__m128i*)&ctx->vr[1], v1);
    _mm_store_si128((__m128i*)&ctx->vr[2], v2);
    func_003855F8(ctx);
    r10 = ctx->gpr[10]; r11 = ctx->gpr[11];
    {
        const uint64_t r31b = ctx->gpr[31];
        r0 = pnh_ld32(vmb, (uint32_t)(r31b + 0x90u));
        r3 = (uint32_t)r0;
        cr = ctx->cr;
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
        r0 = 0x70u;
        r9 = 0x80u;
        pnh_st32(vmb, (uint32_t)(r31b + 0xA4u), (uint32_t)r29);
        r1 = ctx->gpr[1];
        { uint64_t ea = (r1 + r0) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        ppu_stvx16((uint32_t)((r28 + r9) & ~0xFULL), &v0);
        if ((cr & 2u) != 0u) goto loc_00202E78;
        {
            const uint64_t r0b = pnh_ld64(vmb, (uint32_t)(r1 + 0xB0u));
            ctx->lr = r0b;
            g_trampoline_fn = (void(*)(void*))func_001FFCC8;
            ctx->gpr[0] = r0b; ctx->gpr[1] = r1 + 0xA0u; ctx->gpr[3] = r3; ctx->gpr[9] = r9;
            ctx->gpr[28] = cs28; ctx->gpr[29] = cs29; ctx->gpr[31] = cs31; ctx->cr = cr;
            _mm_store_si128((__m128i*)&ctx->vr[0], v0);
            return 1;
        }
    }
loc_00202E78:
    {
        const uint64_t r0b = pnh_ld64(vmb, (uint32_t)(r1 + 0xB0u));
        ctx->lr = r0b;
        ctx->gpr[0] = r0b; ctx->gpr[1] = r1 + 0xA0u; ctx->gpr[3] = r3; ctx->gpr[9] = r9;
        ctx->gpr[10] = r10; ctx->gpr[11] = r11;
        ctx->gpr[28] = cs28; ctx->gpr[29] = cs29; ctx->gpr[31] = cs31; ctx->cr = cr;
        _mm_store_si128((__m128i*)&ctx->vr[0], v0);
        return 1;
    }
}

/* func_0032DB80: atomic add + conditional func_00447DAC (29 samples). */
static inline int ppu_native_0032DB80(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t r5_0 = ctx->gpr[5];
    const uint64_t r6_0 = ctx->gpr[6];
    const uint64_t r7_0 = ctx->gpr[7];
    const uint64_t r8_0 = ctx->gpr[8];
    const uint64_t r9_0 = ctx->gpr[9];
    const uint64_t cs25 = ctx->gpr[25], cs26 = ctx->gpr[26], cs27 = ctx->gpr[27];
    const uint64_t cs28 = ctx->gpr[28], cs29 = ctx->gpr[29], cs31 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint64_t r1 = r1_0 - 0xB0u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    const uint64_t r27 = (uint32_t)r3_0;
    const uint64_t r29 = r9_0;
    const uint64_t r31 = r5_0;
    const uint64_t r28 = r7_0;
    const uint64_t r25 = r6_0;
    const uint64_t r26 = r8_0;
    ctx->lr = 0x0032DBC4u;
    ctx->gpr[3] = r27;
    func_0032D528(ctx);
    cr = ctx->cr;
    uint64_t r9 = r31 + r29;
    const uint64_t r29n = 0u - r29;
    r9 = r9 + (uint64_t)(int64_t)(-1);
    r9 = r9 & r29n;
    uint64_t r11, r8;
    for (;;) {
        r11 = pnh_ld32(vmb, (uint32_t)r28);
        ctx->reserve_addr = (uint32_t)r28;
        ctx->reserve_value = r11;
        r8 = r9 + r11;
        {
            const int _sc = (ctx->reserve_addr == (uint32_t)r28) && ppu_stwcx32(r28, (uint32_t)ctx->reserve_value, (uint32_t)r8);
            cr = (cr & ~(0xFu << 28)) | (_sc ? (2u << 28) : 0u);
            ctx->reserve_addr = 0;
        }
        uint64_t r0 = cr;
        r0 = (uint64_t)ppc_rlwinm((uint32_t)r0, 0, 2, 2);
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
        if ((cr & 2u) == 0u) break;
    }
    uint64_t r0 = (uint64_t)ppc_sraw(&ctx->xer, (int32_t)r31, 0x1F);
    cr = (cr & ~0xFu) | pnh_cr_u32((uint32_t)r26, (uint32_t)r8);
    r9 = r0 ^ r31;
    const uint64_t g10 = ((cr & 8u) == 0u) ? 0u : 1u;
    ctx->gpr[10] = g10;
    r9 = r9 - r0;
    r9 = r9 + (uint64_t)(int64_t)(-1);
    r0 = (uint64_t)ppc_rlwinm((uint32_t)r9, 1, 31, 31);
    r0 = r0 | g10;
    uint64_t r3 = 0;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) r3 = r11;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r25, 0);
    pnh_st32(vmb, (uint32_t)(r27 + 0u), (uint32_t)r3);
    if ((cr & 2u) != 0u) goto loc_0032DC54;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if ((cr & 2u) != 0u) goto loc_0032DC54;
    r3 = (uint32_t)r3;
    ctx->gpr[4] = (uint32_t)r25;
    ctx->gpr[5] = (uint32_t)r31;
    ctx->lr = 0x0032DC50u;
    ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[8] = r8; ctx->gpr[9] = r9; ctx->gpr[11] = r11;
    ctx->gpr[25] = r25; ctx->gpr[26] = r26; ctx->gpr[27] = r27; ctx->gpr[28] = r28; ctx->gpr[29] = r29n; ctx->gpr[31] = r31; ctx->cr = cr;
    func_00447DAC(ctx);
    r1 = ctx->gpr[1]; r8 = ctx->gpr[8]; r9 = ctx->gpr[9]; r11 = ctx->gpr[11]; cr = ctx->cr;
    {
        const uint64_t r27b = ctx->gpr[27];
        ctx->lr = lr64;
        ctx->gpr[0] = lr64; ctx->gpr[1] = r1 + 0xB0u; ctx->gpr[3] = r27b; ctx->gpr[8] = r8; ctx->gpr[9] = r9; ctx->gpr[11] = r11;
        ctx->gpr[25] = cs25; ctx->gpr[26] = cs26; ctx->gpr[27] = cs27; ctx->gpr[28] = cs28; ctx->gpr[29] = cs29; ctx->gpr[31] = cs31;
        ctx->cr = cr;
        return 1;
    }
loc_0032DC54:
    ctx->lr = lr64;
    ctx->gpr[0] = lr64; ctx->gpr[1] = r1 + 0xB0u; ctx->gpr[3] = r27; ctx->gpr[8] = r8; ctx->gpr[9] = r9; ctx->gpr[11] = r11;
    ctx->gpr[25] = cs25; ctx->gpr[26] = cs26; ctx->gpr[27] = cs27; ctx->gpr[28] = cs28; ctx->gpr[29] = cs29; ctx->gpr[31] = cs31;
    ctx->cr = cr;
    return 1;
}

/* func_002039A0: indirect call + vector copy or func_003576C8 (46 samples). */
static inline int ppu_native_002039A0(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t r4_0 = ctx->gpr[4];
    const uint64_t r5_0 = ctx->gpr[5];
    const uint64_t cs26 = ctx->gpr[26], cs27 = ctx->gpr[27], cs28 = ctx->gpr[28], cs29 = ctx->gpr[29], cs31 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    __m128i v0 = _mm_setzero_si128(), v1 = _mm_setzero_si128();
    const uint64_t g8 = 0x20u, g7 = 0x30u;
    uint64_t r11 = pnh_ld32(vmb, (uint32_t)(r5_0 + 0u));
    uint64_t r1 = r1_0 - 0xA0u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    uint64_t r9 = pnh_ld32(vmb, (uint32_t)(r11 + 8u));
    const uint64_t r26 = r5_0;
    const uint64_t r29 = (uint32_t)r5_0;
    uint64_t r10 = pnh_ld64(vmb, (uint32_t)(r4_0 + 0x60u));
    const uint64_t r27 = r3_0;
    uint32_t r0 = pnh_ld32(vmb, (uint32_t)(r9 + 0u));
    const uint64_t r31 = r3_0;
    ctx->ctr = r0;
    uint64_t r3 = r29;
    ctx->gpr[2] = pnh_ld32(vmb, (uint32_t)(r9 + 4u));
    const uint64_t r28 = (uint64_t)ppc_sraw(&ctx->xer, (int32_t)r10, 0x16);
    ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
    ps3_indirect_call(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r10 = ctx->gpr[10];
    ctx->gpr[2] = 0x0078BFC0u;
    ctx->gpr[4] = r29;
    r3 = ctx->gpr[3];
    r11 = (uint32_t)r3;
    r3 = (uint32_t)r31;
    r0 = pnh_ld32(vmb, (uint32_t)(r11 + 4u));
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 3);
    cr = (cr & ~(0xFu << 4)) | (pnh_cr_s32((int32_t)r0, 0x68) << 4);
    uint64_t r0b = 0;
    if ((cr & 4u) == 0u) goto loc_00203A34;
    {
        r0b = r28 + 1u;
        r10 = 0x10u;
        r0b = (uint64_t)ppc_rlwinm((uint32_t)r0b, 6, 0, 25);
        ctx->gpr[8] = g8;
        ctx->gpr[7] = g7;
        if ((cr & (4u << 4)) == 0u) goto loc_00203A68;
    }
loc_00203A34:
    ctx->lr = 0x00203A38u;
    ctx->gpr[3] = r3; ctx->gpr[10] = r10; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[31] = r31; ctx->cr = cr;
    func_003576C8(ctx);
    r10 = ctx->gpr[10];
    ctx->lr = lr64;
    ctx->gpr[0] = lr64; ctx->gpr[1] = r1 + 0xA0u; ctx->gpr[3] = (uint32_t)r27;
    ctx->gpr[26] = cs26; ctx->gpr[27] = cs27; ctx->gpr[28] = cs28; ctx->gpr[29] = cs29; ctx->gpr[31] = cs31;
    return 1;
loc_00203A68:
    {
        uint64_t r9b = pnh_ld32(vmb, (uint32_t)(r26 + 0xF8u));
        r9b = r0b + r9b;
        r9b = (uint32_t)r9b;
        { uint64_t ea = (r9b) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        ppu_stvx16((uint32_t)(r3 & ~0xFULL), &v0);
        { uint64_t ea = (r9b + r10) & ~0xFULL; v1 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        ppu_stvx16((uint32_t)((r3 + r10) & ~0xFULL), &v1);
        { uint64_t ea = (r9b + g8) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        ppu_stvx16((uint32_t)((r3 + g8) & ~0xFULL), &v0);
        { uint64_t ea = (r9b + g7) & ~0xFULL; v1 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        ppu_stvx16((uint32_t)((r3 + g7) & ~0xFULL), &v1);
        ctx->lr = lr64;
        ctx->gpr[0] = lr64; ctx->gpr[1] = r1 + 0xA0u; ctx->gpr[3] = (uint32_t)r27; ctx->gpr[9] = r9b; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
        ctx->gpr[26] = cs26; ctx->gpr[27] = cs27; ctx->gpr[28] = cs28; ctx->gpr[29] = cs29; ctx->gpr[31] = cs31; ctx->cr = cr;
        _mm_store_si128((__m128i*)&ctx->vr[0], v0);
        _mm_store_si128((__m128i*)&ctx->vr[1], v1);
        return 1;
    }
}

/* func_0037F258: pure vector math + func_0037F0A8 (29 samples). */
static inline int ppu_native_0037F258(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t lr64 = ctx->lr;
    uint64_t r1 = r1_0 - 0xC0u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0xD0u), lr64);
    uint64_t r9 = 0x20u;
    uint64_t r0 = 0x10u;
    __m128i v11, v8, v9, v10;
    { uint64_t ea = (r3_0) & ~0xFULL; v11 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    __m128i v0 = _mm_setzero_si128();
    __m128i v6 = _mm_shuffle_epi32(v11, 0x00);
    { uint64_t ea = (r3_0 + r9) & ~0xFULL; v8 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r9 = 0xA0u;
    __m128i v19 = _mm_shuffle_epi32(v11, 0x55);
    { uint64_t ea = (r3_0 + r0) & ~0xFULL; v9 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0x30u;
    __m128i v1 = _mm_unpacklo_epi32(v11, v8);
    __m128i v4 = _mm_shuffle_epi32(v8, 0x00);
    __m128i v5 = _mm_shuffle_epi32(v9, 0x00);
    __m128i v17 = _mm_shuffle_epi32(v8, 0x55);
    { uint64_t ea = (r3_0 + r0) & ~0xFULL; v10 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0x70u;
    __m128i v3 = _mm_shuffle_epi32(v9, 0x55);
    uint64_t r3 = r1 + 0x70u;
    __m128i v7 = _mm_unpacklo_epi32(v9, v10);
    __m128i v13 = _mm_shuffle_epi32(v10, 0x00);
    __m128i v18 = _mm_unpackhi_epi32(v9, v10);
    __m128i v2 = _mm_shuffle_epi32(v9, 0xAA);
    __m128i v12 = _mm_unpacklo_epi32(v1, v7);
    v1 = _mm_unpackhi_epi32(v1, v7);
    v7 = _mm_shuffle_epi32(v10, 0x55);
    v9 = _mm_shuffle_epi32(v9, 0xFF);
    v6 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v6)), v241_f(v0)));
    v13 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v13)), v241_f(v0)));
    v5 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v5)), v241_f(v0)));
    v12 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v4)), v241_f(v0)));
    v0 = _mm_unpackhi_epi32(v11, v8);
    v4 = _mm_shuffle_epi32(v11, 0xAA);
    v11 = _mm_shuffle_epi32(v11, 0xFF);
    v19 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v1), v241_f(v19)), v241_f(v6)));
    v6 = _mm_shuffle_epi32(v8, 0xAA);
    v7 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v1), v241_f(v7)), v241_f(v13)));
    v13 = _mm_unpacklo_epi32(v0, v18);
    v3 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v1), v241_f(v3)), v241_f(v5)));
    v0 = _mm_unpackhi_epi32(v0, v18);
    v1 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v1), v241_f(v17)), v241_f(v12)));
    v12 = _mm_shuffle_epi32(v10, 0xAA);
    v10 = _mm_shuffle_epi32(v10, 0xFF);
    v8 = _mm_shuffle_epi32(v8, 0xFF);
    v4 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v4)), v241_f(v19)));
    v12 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v12)), v241_f(v7)));
    v2 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v2)), v241_f(v3)));
    v13 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v6)), v241_f(v1)));
    v11 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v11)), v241_f(v4)));
    v10 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v10)), v241_f(v12)));
    v9 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v9)), v241_f(v2)));
    v0 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v8)), v241_f(v13)));
    ppu_stvx16((uint32_t)((r1 + r0) & ~0xFULL), &v11);
    r0 = 0x80u;
    ppu_stvx16((uint32_t)((r1 + r9) & ~0xFULL), &v10);
    r9 = 0x90u;
    ppu_stvx16((uint32_t)((r1 + r0) & ~0xFULL), &v9);
    ppu_stvx16((uint32_t)((r1 + r9) & ~0xFULL), &v0);
    ctx->lr = 0x0037F34Cu;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    _mm_store_si128((__m128i*)&ctx->vr[1], v1);
    _mm_store_si128((__m128i*)&ctx->vr[9], v9);
    _mm_store_si128((__m128i*)&ctx->vr[10], v10);
    _mm_store_si128((__m128i*)&ctx->vr[11], v11);
    _mm_store_si128((__m128i*)&ctx->vr[12], v12);
    _mm_store_si128((__m128i*)&ctx->vr[13], v13);
    func_0037F0A8(ctx);
    r1 = ctx->gpr[1];
    const uint64_t r0b = pnh_ld64(vmb, (uint32_t)(r1 + 0xD0u));
    uint64_t r3b = ctx->gpr[3];
    r3b = ppc_rldicl(r3b, 0, 56);
    ctx->lr = r0b;
    ctx->gpr[0] = r0b; ctx->gpr[1] = r1 + 0xC0u; ctx->gpr[3] = r3b;
    _mm_store_si128((__m128i*)&ctx->vr[2], v2);
    _mm_store_si128((__m128i*)&ctx->vr[3], v3);
    _mm_store_si128((__m128i*)&ctx->vr[4], v4);
    _mm_store_si128((__m128i*)&ctx->vr[5], v5);
    _mm_store_si128((__m128i*)&ctx->vr[6], v6);
    _mm_store_si128((__m128i*)&ctx->vr[7], v7);
    _mm_store_si128((__m128i*)&ctx->vr[8], v8);
    _mm_store_si128((__m128i*)&ctx->vr[17], v17);
    _mm_store_si128((__m128i*)&ctx->vr[18], v18);
    _mm_store_si128((__m128i*)&ctx->vr[19], v19);
    return 1;
}

/* func_0025B9C8: setup + func_0041AC80 + func_0029B460 + func_0025B920 + indirect (32 samples). */
static inline int ppu_native_0025B9C8(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r2_0 = ctx->gpr[2];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t r4_0 = ctx->gpr[4];
    const uint64_t cs27 = ctx->gpr[27], cs28 = ctx->gpr[28], cs29 = ctx->gpr[29], cs30 = ctx->gpr[30], cs31 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint64_t r1 = r1_0 - 0xB0u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    const uint64_t r30 = pnh_ld32(vmb, (uint32_t)(r2_0 - 0x7C2Cu));
    const uint64_t r29 = r4_0;
    const uint64_t r28 = r3_0;
    uint64_t r4 = pnh_ld32(vmb, (uint32_t)(r3_0 + 0x300u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r4, 0);
    {
        uint32_t tmp = pnh_ld32(vmb, (uint32_t)(r30 - 0x7EFCu)); float ftmp; memcpy(&ftmp, &tmp, 4);
        const double f2v = (double)ftmp;
        ctx->fpr[2] = f2v;
        ctx->fpr[3] = f2v;
    }
    {
        uint32_t tmp = pnh_ld32(vmb, (uint32_t)(r30 - 0x7EF4u)); float ftmp; memcpy(&ftmp, &tmp, 4); ctx->fpr[4] = ftmp;
    }
    const uint64_t r31 = r3_0;
    const uint64_t r27 = (uint32_t)r3_0;
    uint64_t r9 = 0;
    r4 = (uint32_t)r4;
    if ((cr & 8u) != 0u) goto loc_0025BA50;
    {
        uint64_t r11 = pnh_ld32(vmb, (uint32_t)(r29 + 0u));
        uint64_t r10 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7FD8u));
        double f0;
        { uint32_t tmp = pnh_ld32(vmb, (uint32_t)(r30 - 0x7F0Cu)); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
        uint64_t r9 = pnh_ld32(vmb, (uint32_t)(r11 + 0x14u));
        uint64_t r3 = pnh_ld32(vmb, (uint32_t)(r10 + 0u));
        uint64_t r0 = pnh_ld8(vmb, (uint32_t)(r9 + 3u));
        r0 = ppc_rldicl(r0, 0, 59);
        pnh_st64(vmb, (uint32_t)(r1 + 0x70u), r0);
        double f13;
        { uint64_t tmp = pnh_ld64(vmb, (uint32_t)(r1 + 0x70u)); memcpy(&f13, &tmp, 8); }
        { int64_t iv; memcpy(&iv, &f13, 8); f13 = (double)iv; }
        double f1 = ppu_frsp(f13);
        f1 = ppu_fp_single(ppu_fmul_f(f1, f0));
        ctx->lr = 0x0025BA4Cu;
        ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
        ctx->gpr[27] = r27; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[30] = r30; ctx->gpr[31] = r31;
        ctx->fpr[0] = f0; ctx->fpr[1] = f1; ctx->fpr[13] = f13; ctx->cr = cr;
        func_0041AC80(ctx);
        DRAIN_TRAMPOLINE(ctx);
        r1 = ctx->gpr[1]; r4 = ctx->gpr[4]; cr = ctx->cr;
    }
loc_0025BA50:
    {
        uint64_t r0 = pnh_ld32(vmb, (uint32_t)(r31 + 0x1E8u));
        uint64_t r3 = r28 + 0x80u;
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
        r3 = (uint32_t)r3;
        if ((cr & 4u) == 0u) goto loc_0025BAB4;
        uint64_t r8 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7F04u));
        uint64_t r11 = pnh_ld32(vmb, (uint32_t)(r29 + 0u));
        uint64_t r6 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7F00u));
        uint64_t r10 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7FD4u));
        const uint64_t r5v = pnh_ld32(vmb, (uint32_t)(r8 + 0u));
        uint64_t r4b = pnh_ld32(vmb, (uint32_t)(r11 + 0x14u));
        uint64_t r7 = pnh_ld32(vmb, (uint32_t)(r11 + 4u));
        r8 = pnh_ld32(vmb, (uint32_t)(r6 + 0u));
        r7 = r7 + 0x70u;
        r11 = pnh_ld32(vmb, (uint32_t)(r5v + 0u));
        r8 = r8 + 0x400u;
        r6 = pnh_ld64(vmb, (uint32_t)(r4b + 0u));
        r7 = (uint32_t)r7;
        ctx->gpr[5] = pnh_ld8(vmb, (uint32_t)(r4b + 1u));
        r8 = (uint32_t)r8;
        r6 = ppc_rldicl(r6, 0, 60);
        r4b = pnh_ld32(vmb, (uint32_t)(r11 + 0x1Cu));
        ctx->lr = 0x0025BAB0u;
        ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4b; ctx->gpr[6] = r6; ctx->gpr[7] = r7; ctx->gpr[8] = r8; ctx->gpr[9] = r9; ctx->gpr[10] = r10;
        ctx->gpr[27] = r27; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[30] = r30; ctx->gpr[31] = r31; ctx->cr = cr;
        func_0029B460(ctx);
        r1 = ctx->gpr[1]; r4 = ctx->gpr[4]; r9 = ctx->gpr[9]; cr = ctx->cr;
    }
loc_0025BAB4:
    {
        uint64_t r3 = r27;
        ctx->lr = 0x0025BABCu;
        ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[9] = r9;
        ctx->gpr[27] = r27; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[30] = r30; ctx->gpr[31] = r31; ctx->cr = cr;
        func_0025B920(ctx);
        r1 = ctx->gpr[1]; r4 = ctx->gpr[4]; cr = ctx->cr;
        const uint64_t r29b = ctx->gpr[29];
        uint64_t r11 = pnh_ld32(vmb, (uint32_t)(r29b + 0u));
        uint64_t r3b = r11;
        uint64_t r9b = pnh_ld32(vmb, (uint32_t)(r11 + 0u));
        uint64_t r10 = pnh_ld32(vmb, (uint32_t)(r9b + 8u));
        uint32_t r0 = pnh_ld32(vmb, (uint32_t)(r10 + 0u));
        ctx->ctr = r0;
        ctx->gpr[2] = pnh_ld32(vmb, (uint32_t)(r10 + 4u));
        ctx->gpr[0] = r0; ctx->gpr[3] = r3b; ctx->gpr[9] = r9b; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
        ps3_indirect_call(ctx);
        DRAIN_TRAMPOLINE(ctx);
        r1 = ctx->gpr[1]; r4 = ctx->gpr[4]; cr = ctx->cr;
        ctx->gpr[2] = 0x0078BFC0u;
        ctx->lr = lr64;
        ctx->gpr[0] = lr64; ctx->gpr[1] = r1 + 0xB0u;
        ctx->gpr[27] = cs27; ctx->gpr[28] = cs28; ctx->gpr[29] = cs29; ctx->gpr[30] = cs30; ctx->gpr[31] = cs31;
        return 1;
    }
}

/* ===========================================================================
 * 7ag. Wave 88 medium hot PPU batch (each 29-65 samples, 0.2-0.5% main):
 *      func_00362588 queue append helper
 *      func_003559D0 pure vector math
 *      func_003530A0 vector math + func_00355300 + tail-call trampoline
 *      func_0025CD40 vertex/index copy loop + func_0025BB08
 *      func_00354D88 vtable dispatch wrapper
 *      func_00355420 vector transform + indirect call + counter
 *      func_00355B10 vector math + 2 indirect calls
 * =========================================================================*/
/* Wave 88 batch: 7 medium hot PPU functions. */

/* func_00362588: queue append helper (29 samples). */
static inline int ppu_native_00362588(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r2_0 = ctx->gpr[2];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t cs28 = ctx->gpr[28], cs29 = ctx->gpr[29], cs30 = ctx->gpr[30], cs31 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint64_t r1 = r1_0 - 0x90u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    const uint64_t r30 = pnh_ld32(vmb, (uint32_t)(r2_0 - 0x7AB8u));
    uint64_t r9 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7FE4u));
    const uint64_t r31 = r3_0;
    const uint64_t r28 = r3_0;
    uint64_t r29 = r9 + 8u;
    uint64_t r0 = pnh_ld8(vmb, (uint32_t)(r9 + 0x20u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) {
        ctx->lr = 0x00362678u;
        ctx->gpr[1] = r1; ctx->gpr[3] = r29; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[30] = r30; ctx->gpr[31] = r31; ctx->cr = cr;
        func_0037AD78(ctx);
        r0 = ctx->gpr[0]; r1 = ctx->gpr[1]; r9 = ctx->gpr[9]; cr = ctx->cr;
    }
    ctx->lr = 0x003625D0u;
    ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[3] = r29; ctx->gpr[4] = 0; ctx->gpr[9] = r9;
    ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[30] = r30; ctx->gpr[31] = r31; ctx->cr = cr;
    func_0055D80C(ctx);
    r1 = ctx->gpr[1]; cr = ctx->cr;
    ctx->gpr[2] = 0x0078BFC0u;
    PPU_FENCE(acq_rel);
    r29 = r28 + 0x24u;
    uint64_t r3 = (uint32_t)r29;
    uint64_t r4 = pnh_ld32(vmb, (uint32_t)(r29 + 4u));
    r4 = r4 + 1u;
    r4 = (uint64_t)(int64_t)(int32_t)r4;
    ctx->lr = 0x003625F0u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[29] = r29;
    func_004D1B88(ctx);
    r1 = ctx->gpr[1]; cr = ctx->cr;
    uint64_t r9b = pnh_ld32(vmb, (uint32_t)(r29 + 4u));
    uint64_t r11 = pnh_ld32(vmb, (uint32_t)(r29 + 0u));
    uint64_t r0b = (uint64_t)ppc_rlwinm((uint32_t)r9b, 3, 0, 28);
    r9b = r9b + 1u;
    r0b = r0b + r11;
    const uint64_t g10 = r28 + 0xCu;
    const uint32_t g8 = (uint32_t)r0b;
    ctx->gpr[10] = g10;
    ctx->gpr[8] = g8;
    pnh_st32(vmb, (uint32_t)(r29 + 4u), (uint32_t)r9b);
    r11 = pnh_ld32(vmb, (uint32_t)(r31 + 0x1Cu));
    r3 = 0;
    pnh_st32(vmb, (uint32_t)(g8 + 0u), (uint32_t)r11);
    r0b = pnh_ld32(vmb, (uint32_t)(g10 + 4u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0b, 0);
    if ((cr & 4u) != 0u) {
        r0b = pnh_ld32(vmb, (uint32_t)(r31 + 0x1Cu));
        r11 = pnh_ld32(vmb, (uint32_t)(g10 + 0u));
        r9b = (uint64_t)ppc_rlwinm((uint32_t)r0b, 4, 0, 27);
        r0b = (uint64_t)ppc_rlwinm((uint32_t)r0b, 2, 0, 29);
        r9b = r9b - r0b;
        r9b = r9b + r11;
        r9b = (uint32_t)r9b;
        r3 = pnh_ld32(vmb, (uint32_t)(r9b + 8u));
    }
    ctx->lr = lr64;
    ctx->gpr[0] = lr64; ctx->gpr[1] = r1 + 0x90u; ctx->gpr[3] = r3; ctx->gpr[9] = r9b; ctx->gpr[11] = r11;
    ctx->gpr[28] = cs28; ctx->gpr[29] = cs29; ctx->gpr[30] = cs30; ctx->gpr[31] = cs31; ctx->cr = cr;
    pnh_st32(vmb, (uint32_t)(g8 + 4u), (uint32_t)r3);
    return 1;
}

/* func_003559D0: pure vector math (37 samples). */
static inline int ppu_native_003559D0(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r2_0 = ctx->gpr[2];
    const uint64_t r4_0 = ctx->gpr[4];
    const uint64_t cs30 = ctx->gpr[30];
    uint32_t cr = ctx->cr;
    __m128i v0 = _mm_setzero_si128(), v1 = _mm_setzero_si128(), v2 = _mm_setzero_si128();
    __m128i v3 = _mm_setzero_si128(), v4 = _mm_setzero_si128(), v5 = _mm_setzero_si128();
    __m128i v6 = _mm_setzero_si128(), v7 = _mm_setzero_si128(), v8 = _mm_setzero_si128();
    __m128i v9 = _mm_setzero_si128(), v10 = _mm_setzero_si128(), v11 = _mm_setzero_si128();
    __m128i v12 = _mm_setzero_si128(), v13 = _mm_setzero_si128();
    __m128i v15 = _mm_setzero_si128(), v16 = _mm_setzero_si128(), v17 = _mm_setzero_si128();
    __m128i v18 = _mm_setzero_si128(), v19 = _mm_setzero_si128();
    const uint64_t g8 = 0x80u;
    ctx->gpr[8] = g8;
    v18 = _mm_set1_epi32(-1);
    const uint64_t g11 = 0u;
    ctx->gpr[11] = g11;
    uint64_t r9 = 4;
    const uint64_t r30 = pnh_ld32(vmb, (uint32_t)(r2_0 - 0x7AF0u));
    v8 = _mm_setzero_si128();
    { uint64_t ea = (r4_0 + g8) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    uint64_t r0 = 0x70u;
    { uint8_t b = (uint8_t)(g11 & 0xF); v13 = v241_lvsl(b); }
    v11 = v241_i(_mm_add_ps(v241_f(v0), v241_f(v0)));
    { uint8_t b = (uint8_t)(16 - ((r9 + g11) & 0xF)); v1 = v241_lvsl(b); }
    v3 = _mm_alignr_epi8(v8, v18, 4);
    r9 = pnh_ld32(vmb, (uint32_t)(r4_0 + 0x14u));
    v1 = v241_vperm(v13, v13, v1);
    const uint64_t g10 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7F80u));
    ctx->gpr[10] = g10;
    v6 = _mm_alignr_epi8(v8, v18, 12);
    { uint64_t ea = (r4_0 + r0) & ~0xFULL; v12 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    v18 = _mm_alignr_epi8(v18, v8, 4);
    v10 = _mm_alignr_epi8(v13, v1, 8);
    v1 = _mm_alignr_epi8(v13, v1, 12);
    { uint64_t ea = (g10) & ~0xFULL; v15 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    v2 = _mm_alignr_epi8(v6, v8, 8);
    v13 = v241_vperm(v0, v0, v10);
    v0 = v241_vperm(v0, v0, v1);
    v9 = _mm_shuffle_epi32(v11, 0xFF);
    v10 = v241_vperm(v11, v11, v10);
    v19 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v11)), v241_f(v8)));
    v1 = v241_vperm(v11, v11, v1);
    { uint64_t ea = (r9 + r0) & ~0xFULL; v7 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0x90u;
    v5 = _mm_shuffle_epi32(v12, 0x00);
    v10 = v241_i(_mm_sub_ps(v241_f(v15), _mm_mul_ps(v241_f(v13), v241_f(v10))));
    v4 = _mm_shuffle_epi32(v12, 0x55);
    v13 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v9)), v241_f(v8)));
    v12 = _mm_shuffle_epi32(v12, 0xAA);
    v7 = v241_i(_mm_sub_ps(v241_f(v8), v241_f(v7)));
    { uint64_t ea = (r9 + ctx->gpr[8]) & ~0xFULL; v16 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    { uint64_t ea = (r4_0 + r0) & ~0xFULL; v17 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r9 = (uint32_t)ctx->gpr[3];
    r0 = 0x20u;
    ctx->gpr[3] = r9;
    v9 = v241_i(_mm_sub_ps(v241_f(v19), _mm_mul_ps(v241_f(v0), v241_f(v9))));
    v1 = v241_i(_mm_sub_ps(v241_f(v10), _mm_mul_ps(v241_f(v0), v241_f(v1))));
    v0 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v11)), v241_f(v13)));
    v19 = _mm_shuffle_epi32(v7, 0x55);
    v13 = _mm_shuffle_epi32(v7, 0x00);
    v7 = _mm_shuffle_epi32(v7, 0xAA);
    v9 = _mm_and_si128(v9, v3);
    v1 = _mm_and_si128(v1, v3);
    v0 = _mm_and_si128(v0, v3);
    v11 = _mm_or_si128(_mm_andnot_si128(v6, v1), _mm_and_si128(v9, v6));
    v10 = _mm_or_si128(_mm_andnot_si128(v6, v0), _mm_and_si128(v1, v6));
    v6 = _mm_or_si128(_mm_andnot_si128(v6, v9), _mm_and_si128(v0, v6));
    v11 = _mm_or_si128(_mm_andnot_si128(v2, v11), _mm_and_si128(v0, v2));
    v10 = _mm_or_si128(_mm_andnot_si128(v2, v10), _mm_and_si128(v9, v2));
    v6 = _mm_or_si128(_mm_andnot_si128(v2, v6), _mm_and_si128(v1, v2));
    v4 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v4), v241_f(v11)), v241_f(v8)));
    v5 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v5), v241_f(v10)), v241_f(v8)));
    v12 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v6)), v241_f(v8)));
    v19 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v4), v241_f(v19)), v241_f(v8)));
    v13 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v5), v241_f(v13)), v241_f(v8)));
    v7 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v7)), v241_f(v8)));
    v12 = _mm_and_si128(v12, v3);
    v5 = _mm_and_si128(v5, v3);
    v4 = _mm_and_si128(v4, v3);
    ppu_stvx16((uint32_t)((r9 + r0) & ~0xFULL), &v12);
    r0 = 0x10u;
    ppu_stvx16((uint32_t)(r9 & ~0xFULL), &v5);
    v13 = v241_i(_mm_add_ps(v241_f(v13), v241_f(v19)));
    ppu_stvx16((uint32_t)((r9 + r0) & ~0xFULL), &v4);
    r0 = 0x30u;
    v13 = v241_i(_mm_add_ps(v241_f(v13), v241_f(v7)));
    v13 = v241_i(_mm_add_ps(v241_f(v13), v241_f(v16)));
    v13 = v241_i(_mm_add_ps(v241_f(v13), v241_f(v17)));
    v13 = _mm_or_si128(_mm_andnot_si128(v18, v13), _mm_and_si128(v15, v18));
    ppu_stvx16((uint32_t)((r9 + r0) & ~0xFULL), &v13);
    ctx->gpr[0] = r0; ctx->gpr[9] = r9; ctx->gpr[30] = cs30;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    _mm_store_si128((__m128i*)&ctx->vr[1], v1);
    _mm_store_si128((__m128i*)&ctx->vr[2], v2);
    _mm_store_si128((__m128i*)&ctx->vr[3], v3);
    _mm_store_si128((__m128i*)&ctx->vr[4], v4);
    _mm_store_si128((__m128i*)&ctx->vr[5], v5);
    _mm_store_si128((__m128i*)&ctx->vr[6], v6);
    _mm_store_si128((__m128i*)&ctx->vr[7], v7);
    _mm_store_si128((__m128i*)&ctx->vr[8], v8);
    _mm_store_si128((__m128i*)&ctx->vr[9], v9);
    _mm_store_si128((__m128i*)&ctx->vr[10], v10);
    _mm_store_si128((__m128i*)&ctx->vr[11], v11);
    _mm_store_si128((__m128i*)&ctx->vr[12], v12);
    _mm_store_si128((__m128i*)&ctx->vr[13], v13);
    _mm_store_si128((__m128i*)&ctx->vr[15], v15);
    _mm_store_si128((__m128i*)&ctx->vr[16], v16);
    _mm_store_si128((__m128i*)&ctx->vr[17], v17);
    _mm_store_si128((__m128i*)&ctx->vr[18], v18);
    _mm_store_si128((__m128i*)&ctx->vr[19], v19);
    return 1;
}

/* func_003530A0: vector math + func_00355300 + tail-call trampoline (31 samples). */
static inline int ppu_native_003530A0(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r2_0 = ctx->gpr[2];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t cs29 = ctx->gpr[29], cs30 = ctx->gpr[30];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint64_t r1 = r1_0 - 0xE0u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    __m128i v31 = _mm_load_si128((const __m128i*)&ctx->vr[31]);
    ppu_stvx16((uint32_t)((r1 + 0xB0u) & ~0xFULL), &v31);
    pnh_st64(vmb, (uint32_t)(r1 + 0xC8u), cs29);
    __m128i v2 = _mm_load_si128((const __m128i*)&ctx->vr[2]);
    v31 = v2;
    uint64_t r29 = r3_0;
    pnh_st64(vmb, (uint32_t)(r1 + 0xF0u), lr64);
    pnh_st64(vmb, (uint32_t)(r1 + 0xD0u), cs30);
    uint64_t r3 = r1 + 0x70u;
    const uint64_t r30 = pnh_ld32(vmb, (uint32_t)(r2_0 - 0x7AF4u));
    ctx->gpr[4] = pnh_ld32(vmb, (uint32_t)(r29 + 4u));
    ctx->lr = 0x003530D4u;
    ctx->gpr[3] = r3;
    func_00355300(ctx);
    const uint64_t g11 = 0u;
    ctx->gpr[11] = g11;
    const uint64_t g10 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7F30u));
    ctx->gpr[10] = g10;
    __m128i v7 = _mm_set1_epi32(-1);
    const uint64_t g9 = 4u;
    ctx->gpr[9] = g9;
    uint64_t r0 = 0x80u;
    __m128i v9 = _mm_setzero_si128();
    __m128i v0;
    { uint8_t b = (uint8_t)(g11 & 0xF); v0 = v241_lvsl(b); }
    __m128i v3 = _mm_setzero_si128();
    __m128i v17;
    { uint64_t ea = (g10) & ~0xFULL; v17 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r3 = r29;
    __m128i v12;
    { uint8_t b = (uint8_t)(16 - ((g9 + g11) & 0xF)); v12 = v241_lvsl(b); }
    __m128i v8;
    { uint64_t ea = (r1 + r0) & ~0xFULL; v8 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0x70u;
    v12 = v241_vperm(v0, v0, v12);
    v7 = _mm_alignr_epi8(v9, v7, 4);
    v12 = _mm_alignr_epi8(v0, v12, 8);
    __m128i v10;
    { uint64_t ea = (r1 + r0) & ~0xFULL; v10 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0x90u;
    v31 = _mm_and_si128(v31, v7);
    __m128i v11 = v241_vperm(v8, v8, v12);
    v0 = v241_vperm(v10, v10, v12);
    __m128i v1;
    { uint64_t ea = (r1 + r0) & ~0xFULL; v1 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0xB0u;
    __m128i v19 = _mm_shuffle_epi32(v31, 0x00);
    __m128i v6 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v10), v241_f(v11)), v241_f(v9)));
    __m128i v13 = v241_vperm(v1, v1, v12);
    __m128i v5 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v1), v241_f(v0)), v241_f(v9)));
    __m128i v18 = _mm_shuffle_epi32(v31, 0x55);
    v31 = _mm_shuffle_epi32(v31, 0xAA);
    __m128i v4 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v8), v241_f(v13)), v241_f(v9)));
    v0 = v241_i(_mm_sub_ps(v241_f(v6), _mm_mul_ps(v241_f(v0), v241_f(v8))));
    v13 = v241_i(_mm_sub_ps(v241_f(v5), _mm_mul_ps(v241_f(v13), v241_f(v10))));
    v11 = v241_i(_mm_sub_ps(v241_f(v4), _mm_mul_ps(v241_f(v11), v241_f(v1))));
    v0 = v241_vperm(v0, v0, v12);
    v13 = v241_vperm(v13, v13, v12);
    v1 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v1)), v241_f(v9)));
    v11 = v241_vperm(v11, v11, v12);
    v10 = _mm_unpacklo_epi32(v13, v3);
    v13 = _mm_unpackhi_epi32(v13, v3);
    v2 = _mm_unpacklo_epi32(v11, v0);
    v11 = _mm_unpackhi_epi32(v11, v0);
    v12 = _mm_unpacklo_epi32(v2, v10);
    v11 = _mm_unpacklo_epi32(v11, v13);
    v2 = _mm_unpackhi_epi32(v2, v10);
    v0 = _mm_alignr_epi8(v1, v1, 4);
    v13 = _mm_alignr_epi8(v1, v1, 8);
    v1 = v241_i(_mm_add_ps(v241_f(v1), v241_f(v0)));
    v1 = v241_i(_mm_add_ps(v241_f(v1), v241_f(v13)));
    v1 = _mm_shuffle_epi32(v1, 0x00);
    v0 = v241_i(_mm_div_ps(_mm_set1_ps(1.0f), v241_f(v1)));
    v1 = v241_i(_mm_sub_ps(v241_f(v17), _mm_mul_ps(v241_f(v0), v241_f(v1))));
    v1 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v1), v241_f(v0)), v241_f(v0)));
    v1 = _mm_and_si128(v1, v7);
    v12 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v1)), v241_f(v9)));
    v2 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v2), v241_f(v1)), v241_f(v9)));
    v11 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v11), v241_f(v1)), v241_f(v9)));
    v12 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v12), v241_f(v19)), v241_f(v9)));
    v2 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v2), v241_f(v18)), v241_f(v12)));
    v2 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v11), v241_f(v31)), v241_f(v2)));
    { uint64_t ea = (r1 + r0) & ~0xFULL; v31 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    const uint64_t r0b = pnh_ld64(vmb, (uint32_t)(r1 + 0xF0u));
    r1 = r1 + 0xE0u;
    ctx->lr = r0b;
    g_trampoline_fn = (void(*)(void*))func_00351928;
    ctx->gpr[0] = r0b; ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[29] = cs29; ctx->gpr[30] = cs30;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    _mm_store_si128((__m128i*)&ctx->vr[1], v1);
    _mm_store_si128((__m128i*)&ctx->vr[2], v2);
    _mm_store_si128((__m128i*)&ctx->vr[3], v3);
    _mm_store_si128((__m128i*)&ctx->vr[4], v4);
    _mm_store_si128((__m128i*)&ctx->vr[5], v5);
    _mm_store_si128((__m128i*)&ctx->vr[6], v6);
    _mm_store_si128((__m128i*)&ctx->vr[7], v7);
    _mm_store_si128((__m128i*)&ctx->vr[8], v8);
    _mm_store_si128((__m128i*)&ctx->vr[9], v9);
    _mm_store_si128((__m128i*)&ctx->vr[10], v10);
    _mm_store_si128((__m128i*)&ctx->vr[11], v11);
    _mm_store_si128((__m128i*)&ctx->vr[12], v12);
    _mm_store_si128((__m128i*)&ctx->vr[13], v13);
    _mm_store_si128((__m128i*)&ctx->vr[17], v17);
    _mm_store_si128((__m128i*)&ctx->vr[18], v18);
    _mm_store_si128((__m128i*)&ctx->vr[19], v19);
    _mm_store_si128((__m128i*)&ctx->vr[31], v31);
    return 1;
}

/* func_0025CD40: vertex/index copy loop + func_0025BB08 (30 samples). */
static inline int ppu_native_0025CD40(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t r4_0 = ctx->gpr[4];
    const uint64_t r5_0 = ctx->gpr[5];
    const uint64_t r6_0 = ctx->gpr[6];
    const uint64_t cs25 = ctx->gpr[25], cs26 = ctx->gpr[26], cs27 = ctx->gpr[27];
    const uint64_t cs28 = ctx->gpr[28], cs29 = ctx->gpr[29], cs31 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint64_t ctr_l = 0;
    uint64_t r1 = r1_0 - 0xB0u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    uint64_t r0 = pnh_ld8(vmb, (uint32_t)(r3_0 + 0x28u));
    uint64_t r26 = r5_0;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    uint64_t r27 = r3_0;
    uint64_t r28 = r4_0;
    uint64_t r31 = r6_0;
    uint64_t r29 = r4_0;
    uint64_t r3 = r3_0, r4 = r4_0, r5 = r5_0, r6 = r6_0, r7 = ctx->gpr[7], r9 = ctx->gpr[9], r10 = ctx->gpr[10], r11 = ctx->gpr[11];
    uint64_t r25 = 0;
    uint32_t g8 = 0, g12 = 0;
    if ((cr & 2u) != 0u) {
        ctx->lr = 0x0025CE90u;
        ctx->gpr[1] = r1; ctx->gpr[26] = r26; ctx->gpr[27] = r27; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[31] = r31; ctx->cr = cr;
        func_0025BB08(ctx);
        r1 = ctx->gpr[1]; r3 = ctx->gpr[3]; r4 = ctx->gpr[4]; r6 = ctx->gpr[6]; r7 = ctx->gpr[7];
        r9 = ctx->gpr[9]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; cr = ctx->cr;
    }
loc_0025CD84:
    r5 = r29 + r26;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r29, (int32_t)r5);
    if ((cr & 8u) == 0u) goto loc_0025CE64;
    r26 = pnh_ld32(vmb, (uint32_t)(r27 + 0x1Cu));
    r9 = (uint64_t)ppc_rlwinm((uint32_t)r28, 2, 0, 29);
    r3 = pnh_ld32(vmb, (uint32_t)(r27 + 0x24u));
    r25 = r5;
    r29 = r9 + 0x10u;
    r27 = (uint32_t)r26;
loc_0025CDA8:
    r9 = (uint64_t)(int64_t)(int32_t)r29;
    r11 = pnh_ld32(vmb, (uint32_t)(r31 + 0u));
    r10 = pnh_ld32(vmb, (uint32_t)(r31 + 4u));
    r9 = r27 + r9;
    g8 = pnh_ld32(vmb, (uint32_t)(r31 + 8u));
    ctx->gpr[8] = g8;
    r4 = (uint64_t)ppc_rlwinm((uint32_t)r11, 16, 0, 31);
    r7 = pnh_ld32(vmb, (uint32_t)(r31 + 0xCu));
    r5 = (uint64_t)ppc_rlwinm((uint32_t)r10, 16, 0, 31);
    g12 = ppc_rlwinm(g8, 16, 0, 31);
    ctx->gpr[12] = g12;
    r7 = (uint64_t)ppc_rlwinm((uint32_t)r7, 16, 0, 31);
    r0 = pnh_ld32(vmb, (uint32_t)(r9 + 8u));
    r0 = r26 + r0;
    r9 = (uint32_t)r0;
    r11 = pnh_ld16(vmb, (uint32_t)(r9 + 0u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r11, 0);
    if ((cr & 4u) != 0u) {
        r9 = (uint64_t)(int64_t)(int32_t)r0;
        r11 = r11 + (uint64_t)(int64_t)(-1);
        r10 = r9 + 0x102u;
        ctx->gpr[8] = r9 + 2u;
        r9 = r9 + 0x82u;
        r11 = (uint32_t)r11;
        r6 = r0;
        r11 = r11 + 1u;
        ctr_l = (uint32_t)r11;
        ctx->ctr = ctr_l;
        do {
            r9 = (uint32_t)r6;
            r6 = r6 + 2u;
            r10 = r9 + 0x182u;
            r11 = pnh_ld16(vmb, (uint32_t)(r9 + 2u));
            r11 = (uint64_t)ppc_rlwinm((uint32_t)r11, 4, 20, 27);
            const uint32_t vtx_ea = r3 + (uint32_t)r11;
            r11 = vtx_ea;
#if PNH_HAS_V243A
            if (PNH_LIKELY(pnh_st_range_ok(vtx_ea, vtx_ea + 15u))) {
#if PNH_USE_SSE41
                const __m128i v = pnh_bswap128(_mm_setr_epi32(
                    (int)(uint32_t)r4, (int)(uint32_t)r5, (int)g12, (int)(uint32_t)r7));
                _mm_storeu_si128((__m128i*)(void*)(vmb + vtx_ea), v);
#else
                const uint32_t w[4] = {
                    PNH_BSWAP32((uint32_t)r4), PNH_BSWAP32((uint32_t)r5),
                    PNH_BSWAP32(g12), PNH_BSWAP32((uint32_t)r7)
                };
                memcpy(vmb + vtx_ea, w, 16);
#endif
            } else {
                pnh_st32(vmb, vtx_ea + 0xCu, (uint32_t)r7);
                pnh_st32(vmb, vtx_ea + 0u, (uint32_t)r4);
                pnh_st32(vmb, vtx_ea + 4u, (uint32_t)r5);
                pnh_st32(vmb, vtx_ea + 8u, g12);
            }
#else
            pnh_st32(vmb, vtx_ea + 0xCu, (uint32_t)r7);
            pnh_st32(vmb, vtx_ea + 0u, (uint32_t)r4);
            pnh_st32(vmb, vtx_ea + 4u, (uint32_t)r5);
            pnh_st32(vmb, vtx_ea + 8u, g12);
#endif
            ctr_l = ctr_l - 1u;
        } while (ctr_l != 0u);
        ctx->ctr = 0u;
    }
loc_0025CE4C:
    r28 = r28 + 1u;
    r29 = r29 + 4u;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r25, (int32_t)r28);
    if ((cr & 2u) == 0u) {
        r31 = r31 + 0x10u;
        goto loc_0025CDA8;
    }
loc_0025CE64:
    ctx->lr = lr64;
    ctx->gpr[0] = lr64; ctx->gpr[1] = r1 + 0xB0u; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[6] = r6; ctx->gpr[7] = r7;
    ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
    ctx->gpr[25] = cs25; ctx->gpr[26] = cs26; ctx->gpr[27] = cs27; ctx->gpr[28] = cs28; ctx->gpr[29] = cs29; ctx->gpr[31] = cs31;
    ctx->cr = cr;
    return 1;
}

/* func_00354D88: vtable dispatch wrapper (51 samples). */
static inline int ppu_native_00354D88(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t cs28 = ctx->gpr[28], cs29 = ctx->gpr[29], cs31 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    uint64_t r1 = r1_0 - 0x90u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    uint64_t r11 = pnh_ld32(vmb, (uint32_t)(r3_0 + 0xF4u));
    uint64_t r29 = r3_0;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r11, 0);
    uint64_t r31 = r3_0;
    uint64_t r28 = 0, r3 = 0, r4 = 0, r9 = 0, r10 = 0, r2 = 0;
    if ((cr & 2u) != 0u) goto loc_00354E48;
    {
        r11 = (uint32_t)r11;
        r28 = (uint32_t)r3_0;
        r3 = r11;
        r9 = pnh_ld32(vmb, (uint32_t)(r11 + 0u));
        r10 = pnh_ld32(vmb, (uint32_t)(r9 + 8u));
        uint32_t r0 = pnh_ld32(vmb, (uint32_t)(r10 + 0u));
        ctx->ctr = r0;
        r2 = pnh_ld32(vmb, (uint32_t)(r10 + 4u));
        ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11; ctx->cr = cr;
        ps3_indirect_call(ctx);
        DRAIN_TRAMPOLINE(ctx);
        r1 = ctx->gpr[1]; r3 = ctx->gpr[3]; r4 = ctx->gpr[4]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; cr = ctx->cr;
        r2 = 0x0078BFC0u;
        r3 = (uint64_t)ppc_rlwinm((uint32_t)r3, 0, 24, 31);
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
        if ((cr & 2u) == 0u) goto loc_00354E48;
    }
loc_00354DEC:
    r4 = 1;
    r9 = 1;
    goto loc_00354DF4;
loc_00354E48:
    r11 = pnh_ld32(vmb, (uint32_t)(r31 + 0u));
    r28 = (uint32_t)r29;
    r3 = r28;
    r9 = pnh_ld32(vmb, (uint32_t)(r11 + 0x70u));
    {
        uint32_t r0 = pnh_ld32(vmb, (uint32_t)(r9 + 0u));
        ctx->ctr = r0;
        r2 = pnh_ld32(vmb, (uint32_t)(r9 + 4u));
        ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[11] = r11; ctx->cr = cr;
        ps3_indirect_call(ctx);
        DRAIN_TRAMPOLINE(ctx);
        r1 = ctx->gpr[1]; r3 = ctx->gpr[3]; r4 = ctx->gpr[4]; r10 = ctx->gpr[10]; cr = ctx->cr;
        r2 = 0x0078BFC0u;
    }
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if ((cr & 2u) != 0u) goto loc_00354EA4;
    {
        uint64_t r0 = pnh_ld32(vmb, (uint32_t)(r31 + 0x60u));
        r11 = (uint32_t)r3;
        r0 = ~(r0 | r0);
        r10 = (uint64_t)ppc_sraw(&ctx->xer, (int32_t)r0, 0x1F);
        r9 = r10 ^ r0;
        r0 = pnh_ld32(vmb, (uint32_t)(r11 + 8u));
        r9 = r9 - r10;
        r9 = r9 + (uint64_t)(int64_t)(-1);
        r9 = (uint64_t)ppc_rlwinm((uint32_t)r9, 1, 31, 31);
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, (int32_t)r9);
        if ((cr & 8u) == 0u) goto loc_00354DEC;
    }
loc_00354EA4:
    r9 = pnh_ld32(vmb, (uint32_t)(r29 + 0u));
    r3 = r28;
    r11 = pnh_ld32(vmb, (uint32_t)(r9 + 8u));
    {
        uint32_t r0 = pnh_ld32(vmb, (uint32_t)(r11 + 0u));
        ctx->ctr = r0;
        r2 = pnh_ld32(vmb, (uint32_t)(r11 + 4u));
        ctx->gpr[0] = r0; ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11; ctx->cr = cr;
        ps3_indirect_call(ctx);
        DRAIN_TRAMPOLINE(ctx);
        r1 = ctx->gpr[1]; r3 = ctx->gpr[3]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; cr = ctx->cr;
        r2 = 0x0078BFC0u;
    }
    r3 = (uint32_t)r3;
    {
        uint64_t r0 = pnh_ld32(vmb, (uint32_t)(r3 + 4u));
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 4);
        if ((cr & 4u) == 0u) goto loc_00354F10;
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0x44);
        if ((cr & 4u) != 0u) goto loc_00354F10;
        r3 = pnh_ld32(vmb, (uint32_t)(r31 + 0x160u));
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
        if ((cr & 2u) != 0u) goto loc_00354F10;
        r3 = (uint32_t)r3;
        ctx->lr = 0x00354EF4u;
        ctx->gpr[3] = r3; ctx->cr = cr;
        func_00024018(ctx);
        r3 = ctx->gpr[3]; r11 = ctx->gpr[11]; cr = ctx->cr;
        r4 = 0;
        r3 = (uint64_t)ppc_rlwinm((uint32_t)r3, 0, 24, 31);
        r9 = 0;
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
        if ((cr & 2u) == 0u) goto loc_00354F10;
        goto loc_00354DF4;
    }
loc_00354F10:
    r4 = (uint64_t)(int64_t)(int32_t)(-1);
    r9 = (uint64_t)(int64_t)(int32_t)(-1);
loc_00354DF4:
    {
        uint64_t r0 = pnh_ld32(vmb, (uint32_t)(r31 + 0xA8u));
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, (int32_t)r9);
        if ((cr & 2u) != 0u) goto loc_00354E28;
        r9 = pnh_ld32(vmb, (uint32_t)(r31 + 0u));
        r3 = r28;
        r4 = (uint64_t)(int64_t)(int32_t)r4;
        r11 = pnh_ld32(vmb, (uint32_t)(r9 + 0x80u));
        uint32_t r0b = pnh_ld32(vmb, (uint32_t)(r11 + 0u));
        ctx->ctr = r0b;
        r2 = pnh_ld32(vmb, (uint32_t)(r11 + 4u));
        ctx->gpr[0] = r0b; ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11; ctx->cr = cr;
        ps3_indirect_call(ctx);
        DRAIN_TRAMPOLINE(ctx);
        r1 = ctx->gpr[1]; r3 = ctx->gpr[3]; r4 = ctx->gpr[4]; r9 = ctx->gpr[9]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; cr = ctx->cr;
        r2 = 0x0078BFC0u;
    }
loc_00354E28:
    ctx->lr = lr64;
    ctx->gpr[0] = lr64; ctx->gpr[1] = r1 + 0x90u; ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[4] = r4;
    ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
    ctx->gpr[28] = cs28; ctx->gpr[29] = cs29; ctx->gpr[31] = cs31; ctx->cr = cr;
    return 1;
}

/* func_00355420: vector transform + indirect call + counter (65 samples). */
static inline int ppu_native_00355420(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r2_0 = ctx->gpr[2];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t cs28 = ctx->gpr[28], cs29 = ctx->gpr[29], cs30 = ctx->gpr[30], cs31 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    __m128i v0 = _mm_setzero_si128(), v1 = _mm_setzero_si128();
    __m128i v2 = _mm_load_si128((const __m128i*)&ctx->vr[2]);
    __m128i v3 = _mm_load_si128((const __m128i*)&ctx->vr[3]);
    __m128i v4 = _mm_load_si128((const __m128i*)&ctx->vr[4]);
    __m128i v5 = _mm_load_si128((const __m128i*)&ctx->vr[5]);
    __m128i v6 = _mm_load_si128((const __m128i*)&ctx->vr[6]);
    __m128i v7 = _mm_load_si128((const __m128i*)&ctx->vr[7]);
    __m128i v8 = _mm_load_si128((const __m128i*)&ctx->vr[8]);
    __m128i v9 = _mm_load_si128((const __m128i*)&ctx->vr[9]);
    __m128i v10 = _mm_load_si128((const __m128i*)&ctx->vr[10]);
    __m128i v11 = _mm_setzero_si128(), v12 = _mm_setzero_si128();
    __m128i v13 = _mm_load_si128((const __m128i*)&ctx->vr[13]);
    __m128i v16 = _mm_load_si128((const __m128i*)&ctx->vr[16]);
    __m128i v17 = _mm_load_si128((const __m128i*)&ctx->vr[17]);
    __m128i v18 = _mm_load_si128((const __m128i*)&ctx->vr[18]);
    __m128i v19 = _mm_load_si128((const __m128i*)&ctx->vr[19]);
    uint64_t r1 = r1_0 - 0xD0u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    uint64_t r28 = r3_0;
    uint64_t r9 = pnh_ld32(vmb, (uint32_t)(r28 + 0u));
    uint64_t r31 = (uint32_t)r28;
    const uint64_t r30 = pnh_ld32(vmb, (uint32_t)(r2_0 - 0x7AF0u));
    ctx->gpr[3] = r1 + 0x70u;
    ctx->gpr[4] = r31;
    uint64_t r29 = r28 + 0xB0u;
    uint64_t r11 = pnh_ld32(vmb, (uint32_t)(r9 + 0x40u));
    {
        uint32_t r0 = pnh_ld32(vmb, (uint32_t)(r11 + 0u));
        ctx->ctr = r0;
        ctx->gpr[2] = pnh_ld32(vmb, (uint32_t)(r11 + 4u));
        ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[9] = r9; ctx->gpr[11] = r11;
        ps3_indirect_call(ctx);
        DRAIN_TRAMPOLINE(ctx);
        v2 = _mm_load_si128((const __m128i*)&ctx->vr[2]);
        v3 = _mm_load_si128((const __m128i*)&ctx->vr[3]);
        v4 = _mm_load_si128((const __m128i*)&ctx->vr[4]);
        v5 = _mm_load_si128((const __m128i*)&ctx->vr[5]);
        v6 = _mm_load_si128((const __m128i*)&ctx->vr[6]);
        v7 = _mm_load_si128((const __m128i*)&ctx->vr[7]);
        v8 = _mm_load_si128((const __m128i*)&ctx->vr[8]);
        v9 = _mm_load_si128((const __m128i*)&ctx->vr[9]);
        v10 = _mm_load_si128((const __m128i*)&ctx->vr[10]);
        v13 = _mm_load_si128((const __m128i*)&ctx->vr[13]);
        v16 = _mm_load_si128((const __m128i*)&ctx->vr[16]);
        v17 = _mm_load_si128((const __m128i*)&ctx->vr[17]);
        v18 = _mm_load_si128((const __m128i*)&ctx->vr[18]);
        v19 = _mm_load_si128((const __m128i*)&ctx->vr[19]);
    }
    ctx->gpr[2] = 0x0078BFC0u;
    uint64_t r0 = 0xA0u;
    uint64_t r10 = (uint32_t)r29;
    r9 = pnh_ld8(vmb, (uint32_t)(r31 + 0x64u));
    cr = ctx->cr;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0);
    r1 = ctx->gpr[1];
    { uint64_t ea = (r1 + r0) & ~0xFULL; v12 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0x90u;
    r9 = 0x80u;
    { uint64_t ea = (r1 + r0) & ~0xFULL; v1 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0x70u;
    { uint64_t ea = (r1 + r9) & ~0xFULL; v11 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    { uint64_t ea = (r1 + r0) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    if ((cr & 2u) != 0u) goto loc_00355550;
    {
        uint64_t r0b = pnh_ld32(vmb, (uint32_t)(r31 + 0x1Cu));
        v18 = _mm_shuffle_epi32(v12, 0x00);
        v9 = _mm_setzero_si128();
        v10 = _mm_shuffle_epi32(v0, 0x00);
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0b, 0);
        v4 = _mm_shuffle_epi32(v11, 0x00);
        v2 = _mm_shuffle_epi32(v1, 0x00);
        v17 = _mm_shuffle_epi32(v12, 0x55);
        v16 = _mm_shuffle_epi32(v12, 0xAA);
        v5 = _mm_shuffle_epi32(v0, 0x55);
        v3 = _mm_shuffle_epi32(v11, 0x55);
        v19 = _mm_shuffle_epi32(v1, 0x55);
        v8 = _mm_shuffle_epi32(v0, 0xAA);
        v7 = _mm_shuffle_epi32(v11, 0xAA);
        v6 = _mm_shuffle_epi32(v1, 0xAA);
        if ((cr & 2u) != 0u) goto loc_00355550;
        r11 = pnh_ld32(vmb, (uint32_t)(r28 + 0x1Cu));
        r9 = pnh_ld32(vmb, (uint32_t)(r28 + 0x60u));
        r9 = r9 + 1u;
        r0b = pnh_ld32(vmb, (uint32_t)(r11 + 0xF8u));
        r9 = (uint64_t)ppc_rlwinm((uint32_t)r9, 6, 0, 25);
        r11 = 0x30u;
        r9 = r9 + r0b;
        r0b = 0x10u;
        r9 = (uint32_t)r9;
        { uint64_t ea = (r9) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        { uint64_t ea = (r9 + r0b) & ~0xFULL; v13 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        r0b = 0x20u;
        v12 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v18)), v241_f(v9)));
        v11 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v10)), v241_f(v9)));
        v10 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v4)), v241_f(v9)));
        v0 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v2)), v241_f(v9)));
        { uint64_t ea = (r9 + r11) & ~0xFULL; v9 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        { uint64_t ea = (r9 + r0b) & ~0xFULL; v1 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        v12 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v17)), v241_f(v12)));
        v11 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v5)), v241_f(v11)));
        v10 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v3)), v241_f(v10)));
        v13 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v19)), v241_f(v0)));
        v12 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v1), v241_f(v16)), v241_f(v12)));
        v0 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v1), v241_f(v8)), v241_f(v11)));
        v11 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v1), v241_f(v7)), v241_f(v10)));
        v1 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v1), v241_f(v6)), v241_f(v13)));
        v12 = v241_i(_mm_add_ps(v241_f(v12), v241_f(v9)));
    }
loc_00355550:
    r0 = 0x30u;
    r11 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7FF0u));
    r9 = 0x10u;
    ppu_stvx16((uint32_t)(r29 & ~0xFULL), &v0);
    r11 = r11 + (1u << 16);
    ppu_stvx16((uint32_t)((r10 + r0) & ~0xFULL), &v12);
    r0 = 0x20u;
    ppu_stvx16((uint32_t)((r10 + r9) & ~0xFULL), &v11);
    r9 = pnh_ld32(vmb, (uint32_t)(r11 - 0x4460u));
    r9 = r9 + 1u;
    ppu_stvx16((uint32_t)((r10 + r0) & ~0xFULL), &v1);
    pnh_st32(vmb, (uint32_t)(r11 - 0x4460u), (uint32_t)r9);
    ctx->lr = lr64;
    pnh_st32(vmb, (uint32_t)(r28 + 0xF0u), (uint32_t)r9);
    ctx->gpr[0] = lr64; ctx->gpr[1] = r1 + 0xD0u; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
    ctx->gpr[28] = cs28; ctx->gpr[29] = cs29; ctx->gpr[30] = cs30; ctx->gpr[31] = cs31; ctx->cr = cr;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    _mm_store_si128((__m128i*)&ctx->vr[1], v1);
    _mm_store_si128((__m128i*)&ctx->vr[2], v2);
    _mm_store_si128((__m128i*)&ctx->vr[3], v3);
    _mm_store_si128((__m128i*)&ctx->vr[4], v4);
    _mm_store_si128((__m128i*)&ctx->vr[5], v5);
    _mm_store_si128((__m128i*)&ctx->vr[6], v6);
    _mm_store_si128((__m128i*)&ctx->vr[7], v7);
    _mm_store_si128((__m128i*)&ctx->vr[8], v8);
    _mm_store_si128((__m128i*)&ctx->vr[9], v9);
    _mm_store_si128((__m128i*)&ctx->vr[10], v10);
    _mm_store_si128((__m128i*)&ctx->vr[11], v11);
    _mm_store_si128((__m128i*)&ctx->vr[12], v12);
    _mm_store_si128((__m128i*)&ctx->vr[13], v13);
    _mm_store_si128((__m128i*)&ctx->vr[16], v16);
    _mm_store_si128((__m128i*)&ctx->vr[17], v17);
    _mm_store_si128((__m128i*)&ctx->vr[18], v18);
    _mm_store_si128((__m128i*)&ctx->vr[19], v19);
    return 1;
}

/* func_00355B10: vector math + 2 indirect calls (29 samples). */
static inline int ppu_native_00355B10(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r2_0 = ctx->gpr[2];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t r4_0 = ctx->gpr[4];
    const uint64_t cs28 = ctx->gpr[28], cs29 = ctx->gpr[29], cs30 = ctx->gpr[30], cs31 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    uint32_t cr = ctx->cr;
    __m128i v0 = _mm_setzero_si128();
    __m128i v1 = _mm_load_si128((const __m128i*)&ctx->vr[1]);
    __m128i v4 = _mm_load_si128((const __m128i*)&ctx->vr[4]);
    __m128i v5 = _mm_load_si128((const __m128i*)&ctx->vr[5]);
    __m128i v6 = _mm_load_si128((const __m128i*)&ctx->vr[6]);
    __m128i v7 = _mm_load_si128((const __m128i*)&ctx->vr[7]);
    __m128i v8 = _mm_load_si128((const __m128i*)&ctx->vr[8]);
    __m128i v9 = _mm_load_si128((const __m128i*)&ctx->vr[9]);
    __m128i v10 = _mm_load_si128((const __m128i*)&ctx->vr[10]);
    __m128i v11 = _mm_load_si128((const __m128i*)&ctx->vr[11]);
    __m128i v12 = _mm_load_si128((const __m128i*)&ctx->vr[12]);
    __m128i v13 = _mm_load_si128((const __m128i*)&ctx->vr[13]);
    uint64_t r1 = r1_0 - 0x150u;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x130u), cs28);
    pnh_st64(vmb, (uint32_t)(r1 + 0x160u), lr64);
    uint64_t r10 = pnh_ld32(vmb, (uint32_t)(r4_0 + 0xF4u));
    uint64_t r28 = r3_0;
    pnh_st64(vmb, (uint32_t)(r1 + 0x138u), cs29);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r10, 0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x140u), cs30);
    pnh_st64(vmb, (uint32_t)(r1 + 0x148u), cs31);
    const uint64_t r30 = pnh_ld32(vmb, (uint32_t)(r2_0 - 0x7AF0u));
    uint64_t r29 = r4_0;
    uint64_t r0 = r1 + 0xF0u;
    uint64_t r31 = 0;
    if ((cr & 2u) != 0u) goto loc_00355CD8;
    {
        r10 = (uint32_t)r10;
        r31 = (uint32_t)r0;
        uint64_t r3 = r1 + 0xB0u;
        uint64_t r4 = r10;
        uint64_t r9 = pnh_ld32(vmb, (uint32_t)(r10 + 0u));
        uint64_t r11 = pnh_ld32(vmb, (uint32_t)(r9 + 0x10u));
        uint32_t r0b = pnh_ld32(vmb, (uint32_t)(r11 + 0u));
        pnh_st64(vmb, (uint32_t)(r1 + 0x28u), r2_0);
        ctx->ctr = r0b;
        uint64_t r2 = pnh_ld32(vmb, (uint32_t)(r11 + 4u));
        ctx->gpr[0] = r0b; ctx->gpr[1] = r1; ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11; ctx->cr = cr;
        ps3_indirect_call(ctx);
        DRAIN_TRAMPOLINE(ctx);
        r10 = ctx->gpr[10]; cr = ctx->cr;
        v4 = _mm_load_si128((const __m128i*)&ctx->vr[4]);
        v5 = _mm_load_si128((const __m128i*)&ctx->vr[5]);
        v6 = _mm_load_si128((const __m128i*)&ctx->vr[6]);
        v7 = _mm_load_si128((const __m128i*)&ctx->vr[7]);
        v8 = _mm_load_si128((const __m128i*)&ctx->vr[8]);
        v9 = _mm_load_si128((const __m128i*)&ctx->vr[9]);
        v10 = _mm_load_si128((const __m128i*)&ctx->vr[10]);
        v11 = _mm_load_si128((const __m128i*)&ctx->vr[11]);
        ctx->gpr[2] = 0x0078BFC0u;
        uint64_t r0c = 0xE0u;
        uint64_t r9b = 0xD0u;
        uint64_t r11b = 0x10u;
        r1 = ctx->gpr[1];
        { uint64_t ea = (r1 + r0c) & ~0xFULL; v12 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        r0c = 0xC0u;
        { uint64_t ea = (r1 + r9b) & ~0xFULL; v13 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        r9b = 0xB0u;
        { uint64_t ea = (r1 + r0c) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        { uint64_t ea = (r1 + r9b) & ~0xFULL; v1 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        r9b = 0x20u;
        ppu_stvx16((uint32_t)((r31 + r11b) & ~0xFULL), &v0);
        r11b = 0x30u;
        ppu_stvx16((uint32_t)((r31 + r9b) & ~0xFULL), &v13);
        ppu_stvx16((uint32_t)((r31 + r11b) & ~0xFULL), &v12);
        ppu_stvx16((uint32_t)(r31 & ~0xFULL), &v1);
    }
loc_00355BB4:
    {
        uint64_t r9b = pnh_ld32(vmb, (uint32_t)(r29 + 0x1Cu));
        cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9b, 0);
        if ((cr & 2u) != 0u) goto loc_00355C84;
        r9b = (uint32_t)r9b;
        ctx->gpr[5] = pnh_ld32(vmb, (uint32_t)(r29 + 0x60u));
        uint64_t r3 = r1 + 0x70u;
        uint64_t r4 = r9b;
        ctx->gpr[5] = (uint64_t)(int64_t)(int32_t)ctx->gpr[5];
        uint64_t r11 = pnh_ld32(vmb, (uint32_t)(r9b + 0u));
        r9b = pnh_ld32(vmb, (uint32_t)(r11 + 0x50u));
        uint32_t r0b = pnh_ld32(vmb, (uint32_t)(r9b + 0u));
        pnh_st64(vmb, (uint32_t)(r1 + 0x28u), ctx->gpr[2]);
        ctx->ctr = r0b;
        ctx->gpr[2] = pnh_ld32(vmb, (uint32_t)(r9b + 4u));
        ctx->gpr[0] = r0b; ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[9] = r9b; ctx->gpr[10] = r10; ctx->gpr[11] = r11; ctx->cr = cr;
        _mm_store_si128((__m128i*)&ctx->vr[0], v0);
        _mm_store_si128((__m128i*)&ctx->vr[1], v1);
        _mm_store_si128((__m128i*)&ctx->vr[12], v12);
        _mm_store_si128((__m128i*)&ctx->vr[13], v13);
        ps3_indirect_call(ctx);
        DRAIN_TRAMPOLINE(ctx);
        cr = ctx->cr;
        ctx->gpr[2] = 0x0078BFC0u;
        uint64_t r0c = 0xA0u;
        v9 = _mm_set1_epi32(-1);
        uint64_t r8 = 0x30u;
        uint64_t r9c = pnh_ld32(vmb, (uint32_t)(r30 - 0x7F7Cu));
        v4 = _mm_setzero_si128();
        uint64_t r11b = 0x10u;
        { uint64_t ea = (r31) & ~0xFULL; v1 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        uint64_t r10b = 0x20u;
        r1 = ctx->gpr[1];
        { uint64_t ea = (r1 + r0c) & ~0xFULL; v11 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        r0c = 0x90u;
        v8 = _mm_alignr_epi8(v9, v4, 4);
        { uint64_t ea = (r9c) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        r9c = 0x80u;
        { uint64_t ea = (r31 + r11b) & ~0xFULL; v13 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        v7 = _mm_shuffle_epi32(v0, 0x00);
        { uint64_t ea = (r1 + r0c) & ~0xFULL; v5 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        r0c = 0x70u;
        { uint64_t ea = (r31 + r8) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        { uint64_t ea = (r1 + r9c) & ~0xFULL; v6 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        v11 = _mm_or_si128(_mm_andnot_si128(v8, v11), _mm_and_si128(v7, v8));
        v0 = _mm_or_si128(_mm_andnot_si128(v8, v0), _mm_and_si128(v7, v8));
        v13 = v241_i(_mm_add_ps(v241_f(v13), v241_f(v6)));
        { uint64_t ea = (r1 + r0c) & ~0xFULL; v10 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        { uint64_t ea = (r31 + r10b) & ~0xFULL; v12 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        v1 = v241_i(_mm_add_ps(v241_f(v1), v241_f(v10)));
        v9 = _mm_alignr_epi8(v4, v9, 4);
        v12 = v241_i(_mm_add_ps(v241_f(v12), v241_f(v5)));
        v0 = v241_i(_mm_add_ps(v241_f(v0), v241_f(v11)));
        v13 = _mm_and_si128(v13, v9);
        v1 = _mm_and_si128(v1, v9);
        v12 = _mm_and_si128(v12, v9);
        v0 = _mm_or_si128(_mm_andnot_si128(v8, v0), _mm_and_si128(v7, v8));
        ppu_stvx16((uint32_t)(r31 & ~0xFULL), &v1);
        ppu_stvx16((uint32_t)((r31 + r11b) & ~0xFULL), &v13);
        ppu_stvx16((uint32_t)((r31 + r10b) & ~0xFULL), &v12);
        ppu_stvx16((uint32_t)((r31 + r8) & ~0xFULL), &v0);
    }
loc_00355C84:
    {
        uint64_t r10b = 0x10u;
        { uint64_t ea = (r31) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        uint64_t r9b = (uint32_t)r28;
        uint64_t r0b = pnh_ld64(vmb, (uint32_t)(r1 + 0x160u));
        uint64_t r8 = 0x20u;
        ppu_stvx16((uint32_t)(r28 & ~0xFULL), &v0);
        uint64_t r11b = 0x30u;
        uint64_t r3 = r9b;
        { uint64_t ea = (r31 + r10b) & ~0xFULL; v1 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        ctx->lr = r0b;
        { uint64_t ea = (r9b + r10b) & ~0xFULL; ppu_stvx16((uint32_t)ea, &v1); }
        { uint64_t ea = (r31 + r8) & ~0xFULL; v13 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        { uint64_t ea = (r9b + r8) & ~0xFULL; ppu_stvx16((uint32_t)ea, &v13); }
        { uint64_t ea = (r31 + r11b) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
        { uint64_t ea = (r9b + r11b) & ~0xFULL; ppu_stvx16((uint32_t)ea, &v0); }
        ctx->gpr[0] = r0b; ctx->gpr[1] = r1 + 0x150u; ctx->gpr[2] = ctx->gpr[2]; ctx->gpr[3] = r3; ctx->gpr[8] = r8; ctx->gpr[9] = r9b; ctx->gpr[10] = r10b; ctx->gpr[11] = r11b;
        ctx->gpr[28] = cs28; ctx->gpr[29] = cs29; ctx->gpr[30] = cs30; ctx->gpr[31] = cs31; ctx->cr = cr;
        _mm_store_si128((__m128i*)&ctx->vr[0], v0);
        _mm_store_si128((__m128i*)&ctx->vr[1], v1);
        _mm_store_si128((__m128i*)&ctx->vr[4], v4);
        _mm_store_si128((__m128i*)&ctx->vr[5], v5);
        _mm_store_si128((__m128i*)&ctx->vr[6], v6);
        _mm_store_si128((__m128i*)&ctx->vr[7], v7);
        _mm_store_si128((__m128i*)&ctx->vr[8], v8);
        _mm_store_si128((__m128i*)&ctx->vr[9], v9);
        _mm_store_si128((__m128i*)&ctx->vr[10], v10);
        _mm_store_si128((__m128i*)&ctx->vr[11], v11);
        _mm_store_si128((__m128i*)&ctx->vr[12], v12);
        _mm_store_si128((__m128i*)&ctx->vr[13], v13);
        return 1;
    }
loc_00355CD8:
    {
        r31 = (uint32_t)r0;
        uint64_t r9b = 0x10u;
        v0 = _mm_setzero_si128();
        uint64_t r11b = 0x20u;
        ppu_stvx16((uint32_t)((r31 + r9b) & ~0xFULL), &v0);
        r9b = 0x30u;
        ppu_stvx16((uint32_t)((r31 + r11b) & ~0xFULL), &v0);
        ppu_stvx16((uint32_t)((r31 + r9b) & ~0xFULL), &v0);
        ppu_stvx16((uint32_t)(r31 & ~0xFULL), &v0);
        goto loc_00355BB4;
    }
}

/* ===========================================================================
 * 8. func_00221F90 -- Linked-list node processor / BVH query driver
 *    (Wave 55A; #1 non-wait hotspot on Main PPU in Wave 54 profiling).
 *    Inputs:  r1 = SP, r2 = TOC, r3 = context base, r4 = object base,
 *             plus callee-saved r14..r31 / v28..v31 / lr / cr.
 *    Calls:   func_002208A0, func_0021A4E0, func_003576C8, func_00385700,
 *             func_00337030, func_004AD210, func_004AD270, func_002208E0,
 *             ps3_indirect_call.  func_00385700 and func_00337030 are
 *             dispatched directly to ppu_native_00385700 / ppu_native_00337030
 *             with zero callee-saved spill/reload; if either returns 0 the
 *             exact lifted call with full spill/reload is used instead.
 *    Keeps callee-saved r14..r31 and v28..v31 in native locals across the
 *    loop, flushes them only around the external non-native calls, and
 *    prefetches the next linked-list node (next pointer at node + 0xA0).
 * =========================================================================*/
#if !defined(PNH_NO_CALLBACKS)
#if PNH_USE_SSE41
typedef __m128i pnh_raw16;
static inline pnh_raw16 pnh_raw16_ld(const uint8_t* p) { return _mm_loadu_si128((const __m128i*)p); }
static inline void pnh_raw16_st(uint8_t* p, pnh_raw16 v) { _mm_storeu_si128((__m128i*)p, v); }
static inline pnh_raw16 pnh_raw16_zero(void) { return _mm_setzero_si128(); }
static inline pnh_raw16 pnh_raw16_be_lane_u32(int lane, uint32_t val) {
    const uint32_t w = PNH_BSWAP32(val);
    switch (lane) {
        case 0: return _mm_setr_epi32((int)w, 0, 0, 0);
        case 1: return _mm_setr_epi32(0, (int)w, 0, 0);
        case 2: return _mm_setr_epi32(0, 0, (int)w, 0);
        default: return _mm_setr_epi32(0, 0, 0, (int)w);
    }
}
static inline pnh_raw16 pnh_raw16_set1_be_u32(uint32_t val) {
    return _mm_set1_epi32((int)PNH_BSWAP32(val));
}
#else
typedef pnh_u128 pnh_raw16;
static inline pnh_raw16 pnh_raw16_ld(const uint8_t* p) { pnh_u128 r; memcpy(r.b, p, 16); return r; }
static inline void pnh_raw16_st(uint8_t* p, pnh_raw16 v) { memcpy(p, v.b, 16); }
static inline pnh_raw16 pnh_raw16_zero(void) { pnh_u128 r; memset(r.b, 0, 16); return r; }
static inline pnh_raw16 pnh_raw16_be_lane_u32(int lane, uint32_t val) {
    pnh_u128 r; memset(r.b, 0, 16);
    r.b[lane * 4 + 0] = (uint8_t)(val >> 24);
    r.b[lane * 4 + 1] = (uint8_t)(val >> 16);
    r.b[lane * 4 + 2] = (uint8_t)(val >> 8);
    r.b[lane * 4 + 3] = (uint8_t)val;
    return r;
}
static inline pnh_raw16 pnh_raw16_set1_be_u32(uint32_t val) {
    pnh_u128 r;
    for (int i = 0; i < 4; i++) {
        r.b[i * 4 + 0] = (uint8_t)(val >> 24);
        r.b[i * 4 + 1] = (uint8_t)(val >> 16);
        r.b[i * 4 + 2] = (uint8_t)(val >> 8);
        r.b[i * 4 + 3] = (uint8_t)val;
    }
    return r;
}
#endif
static inline void pnh_raw16_stvx(uint8_t* vmb, uint32_t ea, pnh_raw16 v) {
    pnh_raw16 t = v;
    pnh_stvx16(vmb, ea, &t);
}

static PNH_NOINLINE int pnh_00221F90_body(ppu_context* ctx) {
    uint8_t* const vmb = vm_base;
    uint64_t r0 = 0;
    uint64_t r1 = ctx->gpr[1];
    uint64_t r2 = ctx->gpr[2];
    uint64_t r3 = 0;
    uint64_t r4 = 0;
    uint64_t r9 = 0;
    uint64_t r11 = ctx->gpr[11];
    uint64_t r14 = ctx->gpr[14];
    uint64_t r15 = ctx->gpr[15];
    uint64_t r16 = ctx->gpr[16];
    uint64_t r17 = ctx->gpr[17];
    uint64_t r18 = ctx->gpr[18];
    uint64_t r19 = ctx->gpr[19];
    uint64_t r20 = ctx->gpr[20];
    uint64_t r21 = ctx->gpr[21];
    uint64_t r22 = ctx->gpr[22];
    uint64_t r23 = ctx->gpr[23];
    uint64_t r24 = ctx->gpr[24];
    uint64_t r25 = ctx->gpr[25];
    uint64_t r26 = ctx->gpr[26];
    uint64_t r27 = ctx->gpr[27];
    uint64_t r28 = ctx->gpr[28];
    uint64_t r29 = ctx->gpr[29];
    uint64_t r30 = ctx->gpr[30];
    uint64_t r31 = ctx->gpr[31];
    const uint64_t cs14 = r14, cs15 = r15, cs16 = r16, cs17 = r17, cs18 = r18,
                   cs19 = r19, cs20 = r20, cs21 = r21, cs22 = r22, cs23 = r23,
                   cs24 = r24, cs25 = r25, cs26 = r26, cs27 = r27, cs28 = r28,
                   cs29 = r29, cs30 = r30, cs31 = r31;
    double f0 = 0.0, f12 = 0.0, f13 = 0.0;
    uint32_t cr = ctx->cr;
    pnh_raw16 v0 = pnh_raw16_ld(ctx->vr[0].b);
    pnh_raw16 v1 = pnh_raw16_ld(ctx->vr[1].b);
    pnh_raw16 v28 = pnh_raw16_ld(ctx->vr[28].b);
    pnh_raw16 v29 = pnh_raw16_ld(ctx->vr[29].b);
    pnh_raw16 v30 = pnh_raw16_ld(ctx->vr[30].b);
    pnh_raw16 v31 = pnh_raw16_ld(ctx->vr[31].b);

    /* Prologue: allocate -0x200 frame, save v28..v31, lr, and callee-saved GPRs. */
    r0 = 0x120;
    pnh_st64(vmb, (uint32_t)(r1 - 0x200), r1);
    r1 -= 0x200;
    pnh_raw16_stvx(vmb, (uint32_t)((r1 + r0) & ~0xFULL), v28);
    r0 = 0x130;
    pnh_raw16_stvx(vmb, (uint32_t)((r1 + r0) & ~0xFULL), v29);
    r0 = 0x140;
    pnh_raw16_stvx(vmb, (uint32_t)((r1 + r0) & ~0xFULL), v30);
    r0 = 0x150;
    pnh_raw16_stvx(vmb, (uint32_t)((r1 + r0) & ~0xFULL), v31);
    r0 = ctx->lr;
    pnh_st64(vmb, (uint32_t)(r1 + 0x190), r18);
    pnh_st64(vmb, (uint32_t)(r1 + 0x210), r0);
    r4 = ctx->gpr[4];
    r0 = pnh_ld32(vmb, (uint32_t)(r4 + 0x284));
    r18 = r4;
    pnh_st64(vmb, (uint32_t)(r1 + 0x198), r19);
    r0 = (uint64_t)(uint32_t)(r0 & 1u);
    pnh_st64(vmb, (uint32_t)(r1 + 0x1B8), r23);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x1D0), r26);
    pnh_st64(vmb, (uint32_t)(r1 + 0x1F0), r30);
    pnh_st64(vmb, (uint32_t)(r1 + 0x170), r14);
    pnh_st64(vmb, (uint32_t)(r1 + 0x178), r15);
    pnh_st64(vmb, (uint32_t)(r1 + 0x180), r16);
    pnh_st64(vmb, (uint32_t)(r1 + 0x188), r17);
    pnh_st64(vmb, (uint32_t)(r1 + 0x1A0), r20);
    pnh_st64(vmb, (uint32_t)(r1 + 0x1A8), r21);
    pnh_st64(vmb, (uint32_t)(r1 + 0x1B0), r22);
    pnh_st64(vmb, (uint32_t)(r1 + 0x1C0), r24);
    pnh_st64(vmb, (uint32_t)(r1 + 0x1C8), r25);
    pnh_st64(vmb, (uint32_t)(r1 + 0x1D8), r27);
    pnh_st64(vmb, (uint32_t)(r1 + 0x1E0), r28);
    pnh_st64(vmb, (uint32_t)(r1 + 0x1E8), r29);
    pnh_st64(vmb, (uint32_t)(r1 + 0x1F8), r31);
    r30 = pnh_ld32(vmb, (uint32_t)(r2 - 0x7C8C));
    r23 = r4;
    r3 = ctx->gpr[3];
    r26 = r3;
    r19 = r3;
    if ((int32_t)r0 == 0) goto loc_00222248;

    /* Init: build basis vectors and initialise the node walk. */
    v1 = pnh_raw16_zero();
    r11 = pnh_ld32(vmb, (uint32_t)(r30 - 0x8000));
    v0 = pnh_raw16_set1_be_u32(1u);
    r25 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7FB0));
    r24 = r3 + 0x70;
    v31 = pnh_raw16_be_lane_u32(0, 1u);
    r15 = r1 + 0x70;
    v0 = pnh_raw16_be_lane_u32(3, 1u);
    r0 = r1 + 0xA0;
    r9 = pnh_ld32(vmb, (uint32_t)(r11 + 0));
    r14 = 0xE0;
    r20 = (uint64_t)(uint32_t)r0;
    pnh_raw16_st(ctx->vr[13].b, pnh_raw16_be_lane_u32(1, 1u));
    r17 = 0;
    v1 = pnh_raw16_be_lane_u32(2, 1u);
    v28 = pnh_raw16_be_lane_u32(3, 0x3F800000u);
    r16 = r1 + 0xC0;
    pnh_st32(vmb, (uint32_t)(r1 + 0x74), (uint32_t)r9);
    v29 = pnh_raw16_be_lane_u32(1, 0x3F800000u);
    pnh_st32(vmb, (uint32_t)(r11 + 0), (uint32_t)r15);
    v30 = pnh_raw16_be_lane_u32(2, 0x3F800000u);
    pnh_st32(vmb, (uint32_t)(r1 + 0x70), (uint32_t)r24);

loc_00222080:
    r9 = pnh_ld32(vmb, (uint32_t)(r1 + 0x70));
    r28 = pnh_ld32(vmb, (uint32_t)(r9 + 0));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r28, 0);
    r29 = r28 + 0xA0;
    pnh_st32(vmb, (uint32_t)(r1 + 0x70), (uint32_t)r29);
    if ((int32_t)r28 == 0) goto loc_0022223C;
    {
        const uint32_t next_node = pnh_ld32(vmb, (uint32_t)r29);
        if (next_node != 0u && next_node < 0xE0000000u)
            pnh_prefetch_t0(vmb + next_node);
    }

loc_00222098:
    r31 = (uint64_t)(uint32_t)r28;
    r3 = r31;
    ctx->lr = 0x002220A4;
    ctx->gpr[1] = r1;
    ctx->gpr[2] = r2;
    ctx->gpr[3] = r3;
    ctx->gpr[9] = r9;
    ctx->gpr[11] = r11;
    ctx->gpr[30] = r30;
    ctx->gpr[31] = r31;
    ctx->cr = cr;
    func_002208A0(ctx);
    r1 = ctx->gpr[1];
    cr = ctx->cr;
    r9 = pnh_ld32(vmb, (uint32_t)(r31 + 0x88));
    r0 = pnh_ld16(vmb, (uint32_t)(r31 + 0x8C));
    r11 = pnh_ld16(vmb, (uint32_t)(r31 + 0x8E));
    r0 = r0 + r9;
    r9 = pnh_ld32(vmb, (uint32_t)(r31 + 0x94));
    r0 = r0 + r11;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((int32_t)r0 == 0) goto loc_002222C0;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0);
    if ((int32_t)r9 == 0) goto loc_00222080;

    r9 = pnh_ld32(vmb, (uint32_t)(r26 + 0x14));
    r3 = (uint64_t)(uint32_t)r19;
    r22 = pnh_ld32(vmb, (uint32_t)(r9 + 0x1E0));
    r4 = r22;
    ctx->lr = 0x002220E0;
    ctx->gpr[3] = r3;
    ctx->gpr[4] = r4;
    ctx->gpr[14] = r14;
    ctx->gpr[15] = r15;
    ctx->gpr[16] = r16;
    ctx->gpr[17] = r17;
    ctx->gpr[18] = r18;
    ctx->gpr[19] = r19;
    ctx->gpr[20] = r20;
    ctx->gpr[22] = r22;
    ctx->gpr[23] = r23;
    ctx->gpr[24] = r24;
    ctx->gpr[25] = r25;
    ctx->gpr[26] = r26;
    ctx->gpr[28] = r28;
    ctx->gpr[29] = r29;
    ctx->cr = cr;
    pnh_raw16_st(ctx->vr[0].b, v0);
    pnh_raw16_st(ctx->vr[1].b, v1);
    pnh_raw16_st(ctx->vr[28].b, v28);
    pnh_raw16_st(ctx->vr[29].b, v29);
    pnh_raw16_st(ctx->vr[30].b, v30);
    pnh_raw16_st(ctx->vr[31].b, v31);
    func_0021A4E0(ctx);
    r1 = ctx->gpr[1];
    r2 = ctx->gpr[2];
    r14 = ctx->gpr[14];
    r15 = ctx->gpr[15];
    r16 = ctx->gpr[16];
    r17 = ctx->gpr[17];
    r18 = ctx->gpr[18];
    r19 = ctx->gpr[19];
    r20 = ctx->gpr[20];
    r23 = ctx->gpr[23];
    r24 = ctx->gpr[24];
    r25 = ctx->gpr[25];
    r26 = ctx->gpr[26];
    cr = ctx->cr;
    v0 = pnh_raw16_ld(ctx->vr[0].b);
    v1 = pnh_raw16_ld(ctx->vr[1].b);
    v28 = pnh_raw16_ld(ctx->vr[28].b);
    v29 = pnh_raw16_ld(ctx->vr[29].b);
    v30 = pnh_raw16_ld(ctx->vr[30].b);
    v31 = pnh_raw16_ld(ctx->vr[31].b);

    /* nop */
    r9 = pnh_ld32(vmb, (uint32_t)(r26 + 0x34));
    r3 = ctx->gpr[3];
    r21 = r3;
    r3 = pnh_ld32(vmb, (uint32_t)(r9 + 0x180));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if ((int32_t)r3 == 0) goto loc_00222384;
    r29 = (uint64_t)(uint32_t)r3;
    r27 = pnh_ld32(vmb, (uint32_t)(r9 + 0x184));
    r3 = r29;
    r9 = pnh_ld32(vmb, (uint32_t)(r29 + 0));
    r11 = pnh_ld32(vmb, (uint32_t)(r9 + 8));
    r0 = pnh_ld32(vmb, (uint32_t)(r11 + 0));
    pnh_st64(vmb, (uint32_t)(r1 + 0x28), r2);
    ctx->ctr = (uint32_t)r0;
    r2 = pnh_ld32(vmb, (uint32_t)(r11 + 4));
    ctx->gpr[0] = r0;
    ctx->gpr[2] = r2;
    ctx->gpr[3] = r3;
    ctx->gpr[9] = r9;
    ctx->gpr[11] = r11;
    ctx->cr = cr;
    ps3_indirect_call(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r1 = ctx->gpr[1];
    cr = ctx->cr;
    v0 = pnh_raw16_ld(ctx->vr[0].b);
    v1 = pnh_raw16_ld(ctx->vr[1].b);
    r2 = 0x0078BFC0ULL;
    r3 = ctx->gpr[3];
    r3 = (uint64_t)(uint32_t)r3;
    r0 = pnh_ld32(vmb, (uint32_t)(r3 + 4));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 3);
    if ((int32_t)r0 <= 3) goto loc_0022213C;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0x68);
    if ((int32_t)r0 <= 0x68) goto loc_00222330;

loc_0022213C:
    r27 = r1 + 0xE0;
    r4 = r29;
    r3 = r27;
    ctx->lr = 0x0022214C;
    ctx->gpr[2] = r2;
    ctx->gpr[3] = r3;
    ctx->gpr[4] = r4;
    ctx->gpr[29] = r29;
    ctx->cr = cr;
    func_003576C8(ctx);
    r1 = ctx->gpr[1];
    r2 = ctx->gpr[2];
    cr = ctx->cr;
    v1 = pnh_raw16_ld(ctx->vr[1].b);
    /* nop */

loc_00222150:
    r28 = ctx->gpr[28];
    r9 = r28 + 0x60;
    r0 = 0x90;
    r9 = (uint64_t)(uint32_t)r9;
    r11 = r28 + 0x6C;
    ctx->gpr[5] = r27;
    r11 = (uint64_t)(uint32_t)r11;
    r3 = r20;
    {
        uint32_t tmp = pnh_ld32(vmb, (uint32_t)(r9 + 0x0));
        float ftmp; memcpy(&ftmp, &tmp, 4); f13 = (double)ftmp;
    }
    r4 = (uint64_t)(uint32_t)r16;
    {
        uint32_t tmp = pnh_ld32(vmb, (uint32_t)(r9 + 0x4));
        float ftmp; memcpy(&ftmp, &tmp, 4); f12 = (double)ftmp;
    }
    {
        uint32_t tmp = pnh_ld32(vmb, (uint32_t)(r9 + 0x8));
        float ftmp; memcpy(&ftmp, &tmp, 4); f0 = (double)ftmp;
    }
    r9 = 0xC0;
    {
        float ftmp = (float)f13; uint32_t tmp; memcpy(&tmp, &ftmp, 4);
        pnh_st32(vmb, (uint32_t)(r1 + 0x90), tmp);
    }
    {
        float ftmp = (float)f12; uint32_t tmp; memcpy(&tmp, &ftmp, 4);
        pnh_st32(vmb, (uint32_t)(r1 + 0x94), tmp);
    }
    {
        float ftmp = (float)f0; uint32_t tmp; memcpy(&tmp, &ftmp, 4);
        pnh_st32(vmb, (uint32_t)(r1 + 0x9C), tmp);
    }
    {
        float ftmp = (float)f0; uint32_t tmp; memcpy(&tmp, &ftmp, 4);
        pnh_st32(vmb, (uint32_t)(r1 + 0x98), tmp);
    }
    {
        const uint64_t ea = (r1 + r0) & ~0xFULL;
        v0 = pnh_raw16_ld(vmb + (uint32_t)ea);
    }
    r0 = 0x80;
    {
        const uint64_t ea = (r1 + r9) & ~0xFULL;
        pnh_raw16_stvx(vmb, (uint32_t)ea, v0);
    }
    {
        uint32_t tmp = pnh_ld32(vmb, (uint32_t)(r11 + 0x0));
        float ftmp; memcpy(&ftmp, &tmp, 4); f13 = (double)ftmp;
    }
    {
        uint32_t tmp = pnh_ld32(vmb, (uint32_t)(r11 + 0x4));
        float ftmp; memcpy(&ftmp, &tmp, 4); f12 = (double)ftmp;
    }
    {
        uint32_t tmp = pnh_ld32(vmb, (uint32_t)(r11 + 0x8));
        float ftmp; memcpy(&ftmp, &tmp, 4); f0 = (double)ftmp;
    }
    {
        float ftmp = (float)f0; uint32_t tmp; memcpy(&tmp, &ftmp, 4);
        pnh_st32(vmb, (uint32_t)(r1 + 0x8C), tmp);
    }
    {
        float ftmp = (float)f13; uint32_t tmp; memcpy(&tmp, &ftmp, 4);
        pnh_st32(vmb, (uint32_t)(r1 + 0x80), tmp);
    }
    {
        float ftmp = (float)f12; uint32_t tmp; memcpy(&tmp, &ftmp, 4);
        pnh_st32(vmb, (uint32_t)(r1 + 0x84), tmp);
    }
    {
        float ftmp = (float)f0; uint32_t tmp; memcpy(&tmp, &ftmp, 4);
        pnh_st32(vmb, (uint32_t)(r1 + 0x88), tmp);
    }
    {
        const uint64_t ea = (r1 + r0) & ~0xFULL;
        v0 = pnh_raw16_ld(vmb + (uint32_t)ea);
    }
    r0 = 0xD0;
    {
        const uint64_t ea = (r1 + r0) & ~0xFULL;
        pnh_raw16_stvx(vmb, (uint32_t)ea, v0);
    }

    /* func_00385700: native fast path with zero callee-saved spill/reload. */
    ctx->lr = 0x002221C8;
    ctx->gpr[2] = r2;
    ctx->gpr[3] = r3;
    ctx->gpr[4] = r4;
    ctx->fpr[0] = f0;
    ctx->fpr[12] = f12;
    ctx->fpr[13] = f13;
    ctx->cr = cr;
    pnh_raw16_st(ctx->vr[0].b, v0);
    if (PNH_LIKELY(ppu_native_00385700(ctx))) {
        r0 = ctx->gpr[0];
        r11 = ctx->gpr[11];
        cr = ctx->cr;
        v0 = pnh_raw16_ld(ctx->vr[0].b);
        v1 = pnh_raw16_ld(ctx->vr[1].b);
    } else {
        ctx->gpr[29] = r29;
        func_00385700(ctx);
        r0 = ctx->gpr[0];
        r11 = ctx->gpr[11];
        r30 = ctx->gpr[30];
        cr = ctx->cr;
        v0 = pnh_raw16_ld(ctx->vr[0].b);
        v1 = pnh_raw16_ld(ctx->vr[1].b);
    }
    /* nop */
    r3 = r18 + 0x800;
    r4 = r20;
    r3 = (uint64_t)(uint32_t)r3;
    ctx->lr = 0x002221DC;
    ctx->gpr[2] = r2;
    ctx->gpr[3] = r3;
    ctx->gpr[4] = r4;
    if (PNH_LIKELY(ppu_native_00337030(ctx))) {
        DRAIN_TRAMPOLINE(ctx);
        r0 = ctx->gpr[0];
        r3 = ctx->gpr[3];
        cr = ctx->cr;
        v0 = pnh_raw16_ld(ctx->vr[0].b);
        v1 = pnh_raw16_ld(ctx->vr[1].b);
        ctx->gpr[21] = r21;
        ctx->gpr[27] = r27;
    } else {
        ctx->gpr[21] = r21;
        ctx->gpr[27] = r27;
        func_00337030(ctx);
        DRAIN_TRAMPOLINE(ctx);
        r0 = ctx->gpr[0];
        r1 = ctx->gpr[1];
        r2 = ctx->gpr[2];
        r11 = ctx->gpr[11];
        r14 = ctx->gpr[14];
        r15 = ctx->gpr[15];
        r16 = ctx->gpr[16];
        r17 = ctx->gpr[17];
        r18 = ctx->gpr[18];
        r19 = ctx->gpr[19];
        r20 = ctx->gpr[20];
        r23 = ctx->gpr[23];
        r24 = ctx->gpr[24];
        r25 = ctx->gpr[25];
        r26 = ctx->gpr[26];
        r30 = ctx->gpr[30];
        cr = ctx->cr;
        v0 = pnh_raw16_ld(ctx->vr[0].b);
        v1 = pnh_raw16_ld(ctx->vr[1].b);
        v28 = pnh_raw16_ld(ctx->vr[28].b);
        v29 = pnh_raw16_ld(ctx->vr[29].b);
        v30 = pnh_raw16_ld(ctx->vr[30].b);
        v31 = pnh_raw16_ld(ctx->vr[31].b);
        r3 = ctx->gpr[3];
    }
    /* nop */
    r3 = (uint64_t)(uint32_t)(r3 & 0xFFu);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if ((int32_t)r3 == 0) goto loc_00222080;

    r11 = pnh_ld32(vmb, (uint32_t)(r23 + 0));
    r21 = ctx->gpr[21];
    r4 = (uint64_t)(uint32_t)r21;
    r22 = ctx->gpr[22];
    ctx->gpr[6] = r22;
    r31 = ctx->gpr[31];
    ctx->gpr[8] = r31;
    r3 = (uint64_t)(uint32_t)r18;
    ctx->gpr[5] = 0;
    r9 = pnh_ld32(vmb, (uint32_t)(r11 + 0x54));
    ctx->gpr[7] = 0;
    r0 = pnh_ld32(vmb, (uint32_t)(r9 + 0));
    pnh_st64(vmb, (uint32_t)(r1 + 0x28), r2);
    r2 = pnh_ld32(vmb, (uint32_t)(r9 + 4));
    ctx->ctr = (uint32_t)r0;
    ctx->gpr[0] = r0;
    ctx->gpr[2] = r2;
    ctx->gpr[3] = r3;
    ctx->gpr[4] = r4;
    ctx->gpr[9] = r9;
    ctx->gpr[11] = r11;
    ctx->cr = cr;
    ps3_indirect_call(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r0 = ctx->gpr[0];
    r1 = ctx->gpr[1];
    r11 = ctx->gpr[11];
    cr = ctx->cr;
    v0 = pnh_raw16_ld(ctx->vr[0].b);
    v1 = pnh_raw16_ld(ctx->vr[1].b);
    r2 = 0x0078BFC0ULL;
    r9 = pnh_ld32(vmb, (uint32_t)(r1 + 0x70));
    r28 = pnh_ld32(vmb, (uint32_t)(r9 + 0));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r28, 0);
    r29 = r28 + 0xA0;
    pnh_st32(vmb, (uint32_t)(r1 + 0x70), (uint32_t)r29);
    if ((int32_t)r28 != 0) goto loc_00222098;

loc_0022223C:
    r3 = (uint64_t)(uint32_t)r15;
    ctx->lr = 0x00222244;
    ctx->gpr[0] = r0;
    ctx->gpr[1] = r1;
    ctx->gpr[2] = r2;
    ctx->gpr[3] = r3;
    ctx->gpr[11] = r11;
    ctx->gpr[30] = r30;
    ctx->cr = cr;
    func_004AD210(ctx);
    r11 = ctx->gpr[11];
    cr = ctx->cr;
    /* nop */

loc_00222248:
    r0 = 0x120;
    r14 = cs14;
    r15 = cs15;
    r16 = cs16;
    r17 = cs17;
    r18 = cs18;
    {
        const uint64_t ea = (r1 + r0) & ~0xFULL;
        v28 = pnh_raw16_ld(vmb + (uint32_t)ea);
    }
    r0 = 0x130;
    r19 = cs19;
    r20 = cs20;
    r21 = cs21;
    r22 = cs22;
    {
        const uint64_t ea = (r1 + r0) & ~0xFULL;
        v29 = pnh_raw16_ld(vmb + (uint32_t)ea);
    }
    r0 = 0x140;
    r23 = cs23;
    r24 = cs24;
    r25 = cs25;
    r26 = cs26;
    {
        const uint64_t ea = (r1 + r0) & ~0xFULL;
        v30 = pnh_raw16_ld(vmb + (uint32_t)ea);
    }
    r0 = 0x150;
    r27 = cs27;
    r28 = cs28;
    r29 = cs29;
    r30 = cs30;
    {
        const uint64_t ea = (r1 + r0) & ~0xFULL;
        v31 = pnh_raw16_ld(vmb + (uint32_t)ea);
    }
    r0 = pnh_ld64(vmb, (uint32_t)(r1 + 0x210));
    r31 = cs31;
    r1 = r1 + 0x200;
    ctx->lr = r0;
    ctx->gpr[0] = r0;
    ctx->gpr[1] = r1;
    ctx->gpr[14] = r14;
    ctx->gpr[15] = r15;
    ctx->gpr[16] = r16;
    ctx->gpr[17] = r17;
    ctx->gpr[18] = r18;
    ctx->gpr[19] = r19;
    ctx->gpr[20] = r20;
    ctx->gpr[21] = r21;
    ctx->gpr[22] = r22;
    ctx->gpr[23] = r23;
    ctx->gpr[24] = r24;
    ctx->gpr[25] = r25;
    ctx->gpr[26] = r26;
    ctx->gpr[27] = r27;
    ctx->gpr[28] = r28;
    ctx->gpr[29] = r29;
    ctx->gpr[30] = r30;
    ctx->gpr[31] = r31;
    ctx->cr = cr;
    pnh_raw16_st(ctx->vr[0].b, v0);
    pnh_raw16_st(ctx->vr[1].b, v1);
    pnh_raw16_st(ctx->vr[28].b, v28);
    pnh_raw16_st(ctx->vr[29].b, v29);
    pnh_raw16_st(ctx->vr[30].b, v30);
    pnh_raw16_st(ctx->vr[31].b, v31);
    return 1;

loc_002222C0:
    r3 = (uint64_t)(uint32_t)r24;
    r4 = r31;
    ctx->lr = 0x002222CC;
    ctx->gpr[3] = r3;
    ctx->gpr[4] = r4;
    ctx->gpr[11] = r11;
    ctx->cr = cr;
    func_004AD270(ctx);
    cr = ctx->cr;
    /* nop */
    r11 = (uint64_t)(uint32_t)r29;
    r9 = pnh_ld32(vmb, (uint32_t)(r11 + 0x4));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0);
    if ((int32_t)r9 == 0) goto loc_002223B8;
    r9 = (uint64_t)(uint32_t)r9;
    r0 = pnh_ld32(vmb, (uint32_t)(r11 + 0x0));
    pnh_st32(vmb, (uint32_t)(r9 + 0xA0), (uint32_t)r0);
loc_002222EC:
    r9 = pnh_ld32(vmb, (uint32_t)(r11 + 0x0));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0);
    if ((int32_t)r9 == 0) goto loc_002223AC;
    r9 = (uint64_t)(uint32_t)r9;
    r0 = pnh_ld32(vmb, (uint32_t)(r11 + 0x4));
    pnh_st32(vmb, (uint32_t)(r9 + 0xA4), (uint32_t)r0);
loc_00222304:
    r3 = r31;
    pnh_st32(vmb, (uint32_t)(r11 + 0x4), (uint32_t)r17);
    pnh_st32(vmb, (uint32_t)(r11 + 0x0), (uint32_t)r17);
    ctx->lr = 0x00222314;
    ctx->gpr[0] = r0;
    ctx->gpr[3] = r3;
    ctx->gpr[9] = r9;
    ctx->gpr[11] = r11;
    ctx->gpr[14] = r14;
    ctx->gpr[15] = r15;
    ctx->gpr[16] = r16;
    ctx->gpr[17] = r17;
    ctx->gpr[18] = r18;
    ctx->gpr[19] = r19;
    ctx->gpr[20] = r20;
    ctx->gpr[23] = r23;
    ctx->gpr[24] = r24;
    ctx->gpr[25] = r25;
    ctx->gpr[26] = r26;
    ctx->gpr[28] = r28;
    ctx->gpr[29] = r29;
    ctx->cr = cr;
    pnh_raw16_st(ctx->vr[0].b, v0);
    pnh_raw16_st(ctx->vr[1].b, v1);
    pnh_raw16_st(ctx->vr[28].b, v28);
    pnh_raw16_st(ctx->vr[29].b, v29);
    pnh_raw16_st(ctx->vr[30].b, v30);
    pnh_raw16_st(ctx->vr[31].b, v31);
    func_002208E0(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r1 = ctx->gpr[1];
    r2 = ctx->gpr[2];
    r11 = ctx->gpr[11];
    r14 = ctx->gpr[14];
    r15 = ctx->gpr[15];
    r16 = ctx->gpr[16];
    r17 = ctx->gpr[17];
    r18 = ctx->gpr[18];
    r19 = ctx->gpr[19];
    r20 = ctx->gpr[20];
    r23 = ctx->gpr[23];
    r24 = ctx->gpr[24];
    r25 = ctx->gpr[25];
    r26 = ctx->gpr[26];
    r30 = ctx->gpr[30];
    cr = ctx->cr;
    v0 = pnh_raw16_ld(ctx->vr[0].b);
    v1 = pnh_raw16_ld(ctx->vr[1].b);
    v28 = pnh_raw16_ld(ctx->vr[28].b);
    v29 = pnh_raw16_ld(ctx->vr[29].b);
    v30 = pnh_raw16_ld(ctx->vr[30].b);
    v31 = pnh_raw16_ld(ctx->vr[31].b);
    r9 = pnh_ld32(vmb, (uint32_t)(r25 + 0x40));
    r0 = pnh_ld32(vmb, (uint32_t)(r25 + 0x24));
    r9 = r9 + (uint64_t)(int64_t)(-1);
    r28 = ctx->gpr[28];
    pnh_st32(vmb, (uint32_t)(r25 + 0x24), (uint32_t)r28);
    pnh_st32(vmb, (uint32_t)(r25 + 0x40), (uint32_t)r9);
    r31 = ctx->gpr[31];
    pnh_st32(vmb, (uint32_t)(r31 + 0x0), (uint32_t)r0);
    goto loc_00222080;

loc_00222330:
    r9 = r27 + 1;
    r0 = pnh_ld32(vmb, (uint32_t)(r29 + 0xF8));
    r27 = r1 + 0xE0;
    r9 = (uint64_t)(uint32_t)((((uint32_t)r9 << 6) | ((uint32_t)r9 >> 26)) & 0xFFFFFFC0u);
    r9 = r9 + r0;
    r0 = 0x10;
    r9 = (uint64_t)(uint32_t)r9;
    {
        const uint64_t ea = r9 & ~0xFULL;
        v0 = pnh_raw16_ld(vmb + (uint32_t)ea);
    }
    {
        const uint64_t ea = (r1 + r14) & ~0xFULL;
        pnh_raw16_stvx(vmb, (uint32_t)ea, v0);
    }
    {
        const uint64_t ea = (r9 + r0) & ~0xFULL;
        v0 = pnh_raw16_ld(vmb + (uint32_t)ea);
    }
    r0 = 0xF0;
    {
        const uint64_t ea = (r1 + r0) & ~0xFULL;
        pnh_raw16_stvx(vmb, (uint32_t)ea, v0);
    }
    r0 = 0x20;
    {
        const uint64_t ea = (r9 + r0) & ~0xFULL;
        v0 = pnh_raw16_ld(vmb + (uint32_t)ea);
    }
    r0 = 0x100;
    {
        const uint64_t ea = (r1 + r0) & ~0xFULL;
        pnh_raw16_stvx(vmb, (uint32_t)ea, v0);
    }
    r0 = 0x30;
    {
        const uint64_t ea = (r9 + r0) & ~0xFULL;
        v0 = pnh_raw16_ld(vmb + (uint32_t)ea);
    }
    r0 = 0x110;
    {
        const uint64_t ea = (r1 + r0) & ~0xFULL;
        pnh_raw16_stvx(vmb, (uint32_t)ea, v0);
    }
    goto loc_00222150;

loc_00222384:
    r0 = 0xF0;
    v0 = pnh_raw16_be_lane_u32(0, 0x3F800000u);
    r27 = r1 + 0xE0;
    {
        const uint64_t ea = (r1 + r0) & ~0xFULL;
        pnh_raw16_stvx(vmb, (uint32_t)ea, v29);
    }
    r0 = 0x100;
    {
        const uint64_t ea = (r1 + r0) & ~0xFULL;
        pnh_raw16_stvx(vmb, (uint32_t)ea, v30);
    }
    r0 = 0x110;
    {
        const uint64_t ea = (r1 + r0) & ~0xFULL;
        pnh_raw16_stvx(vmb, (uint32_t)ea, v28);
    }
    {
        const uint64_t ea = (r1 + r14) & ~0xFULL;
        pnh_raw16_stvx(vmb, (uint32_t)ea, v0);
    }
    goto loc_00222150;

loc_002223AC:
    r0 = pnh_ld32(vmb, (uint32_t)(r11 + 0x4));
    pnh_st32(vmb, (uint32_t)(r24 + 0x4), (uint32_t)r0);
    goto loc_00222304;

loc_002223B8:
    r0 = pnh_ld32(vmb, (uint32_t)(r11 + 0x0));
    pnh_st32(vmb, (uint32_t)(r24 + 0x0), (uint32_t)r0);
    goto loc_002222EC;
}

/* ===========================================================================
 * 8b. func_00222D30 -- node-list update / SIMD transform driver (Wave 84;
 *     #8 non-wait hotspot on Main PPU in Wave 82 profiling, 1.4% of main
 *     thread, 200 samples).  Calls func_00387640, func_00220308,
 *     ps3_indirect_call, func_0021C6F8 (x2), func_002235C0 (native),
 *     func_004AD270, func_002208E0, func_004AD210, func_003576C8.
 *     Keeps callee-saved r14..r31 and v26..v31 in native locals across the
 *     loop, mirrors the lifted ctx->gpr/fpr/vr/cr traffic around each call
 *     exactly, and uses the same SSE4.1 vector ops as the lifted body.
 * =========================================================================*/
static PNH_NOINLINE int pnh_00222D30_body(ppu_context* ctx) {
    uint8_t* const vmb = vm_base;
    const uint64_t r1_0 = ctx->gpr[1];
    const uint64_t r2_0 = ctx->gpr[2];
    const uint64_t r3_0 = ctx->gpr[3];
    const uint64_t r7_0 = ctx->gpr[7];
    const uint64_t r10_0 = ctx->gpr[10];
    const uint64_t r11_0 = ctx->gpr[11];
    const uint64_t cs14 = ctx->gpr[14], cs15 = ctx->gpr[15], cs16 = ctx->gpr[16], cs17 = ctx->gpr[17];
    const uint64_t cs18 = ctx->gpr[18], cs19 = ctx->gpr[19], cs20 = ctx->gpr[20], cs21 = ctx->gpr[21];
    const uint64_t cs22 = ctx->gpr[22], cs23 = ctx->gpr[23], cs24 = ctx->gpr[24], cs25 = ctx->gpr[25];
    const uint64_t cs26 = ctx->gpr[26], cs27 = ctx->gpr[27], cs28 = ctx->gpr[28], cs29 = ctx->gpr[29];
    const uint64_t cs30 = ctx->gpr[30], cs31 = ctx->gpr[31];
    const uint64_t lr64 = ctx->lr;
    double f0 = ctx->fpr[0], f1 = 0;
    uint32_t cr = ctx->cr;
    __m128i v0 = _mm_setzero_si128();
    __m128i v1 = _mm_load_si128((const __m128i*)&ctx->vr[1]);
    __m128i v2 = _mm_setzero_si128(), v3 = _mm_setzero_si128(), v4 = _mm_setzero_si128(), v5 = _mm_setzero_si128();
    __m128i v6 = _mm_load_si128((const __m128i*)&ctx->vr[6]);
    __m128i v7 = _mm_load_si128((const __m128i*)&ctx->vr[7]);
    __m128i v8 = _mm_load_si128((const __m128i*)&ctx->vr[8]);
    __m128i v9 = _mm_load_si128((const __m128i*)&ctx->vr[9]);
    __m128i v10 = _mm_load_si128((const __m128i*)&ctx->vr[10]);
    __m128i v11 = _mm_load_si128((const __m128i*)&ctx->vr[11]);
    __m128i v12 = _mm_load_si128((const __m128i*)&ctx->vr[12]);
    __m128i v13 = _mm_load_si128((const __m128i*)&ctx->vr[13]);
    __m128i v15 = _mm_setzero_si128(), v16 = _mm_setzero_si128(), v17 = _mm_setzero_si128();
    __m128i v18 = _mm_setzero_si128(), v19 = _mm_setzero_si128();
    __m128i v26 = _mm_load_si128((const __m128i*)&ctx->vr[26]);
    __m128i v27 = _mm_load_si128((const __m128i*)&ctx->vr[27]);
    __m128i v28 = _mm_load_si128((const __m128i*)&ctx->vr[28]);
    __m128i v29 = _mm_load_si128((const __m128i*)&ctx->vr[29]);
    __m128i v30 = _mm_load_si128((const __m128i*)&ctx->vr[30]);
    __m128i v31 = _mm_load_si128((const __m128i*)&ctx->vr[31]);
    uint64_t r0 = 0, r1 = r1_0 - 0x370u, r2 = r2_0, r3 = r3_0, r4 = 0, r7 = r7_0, r9 = 0, r10 = r10_0, r11 = r11_0;
    uint64_t r14 = cs14, r15 = cs15, r16 = cs16, r17 = cs17, r18 = cs18, r19 = cs19, r20 = cs20, r21 = cs21;
    uint64_t r22 = cs22, r23 = cs23, r24 = cs24, r25 = cs25, r26 = cs26, r27 = cs27, r28 = cs28, r29 = cs29, r30 = cs30, r31 = cs31;

    /* Prologue: allocate -0x370 frame, save v26..v31, lr, and callee-saved GPRs. */
    r0 = 0x270;
    pnh_st64(vmb, (uint32_t)r1, r1_0);
    v0 = _mm_setzero_si128();
    ppu_stvx16((uint32_t)((r1 + 0x270u) & ~0xFu), &v26);
    ppu_stvx16((uint32_t)((r1 + 0x280u) & ~0xFu), &v27);
    ppu_stvx16((uint32_t)((r1 + 0x290u) & ~0xFu), &v28);
    ppu_stvx16((uint32_t)((r1 + 0x2A0u) & ~0xFu), &v29);
    ppu_stvx16((uint32_t)((r1 + 0x2B0u) & ~0xFu), &v30);
    ppu_stvx16((uint32_t)((r1 + 0x2C0u) & ~0xFu), &v31);
    r0 = lr64;
    pnh_st64(vmb, (uint32_t)(r1 + 0x360u), cs30);
    r30 = pnh_ld32(vmb, (uint32_t)(r2_0 - 0x7C8Cu));
    pnh_st64(vmb, (uint32_t)(r1 + 0x380u), r0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x348u), cs27);
    r3 = r3_0;
    r27 = pnh_ld32(vmb, (uint32_t)(r3 + 0x14u));
    r0 = 0xE0;
    pnh_st64(vmb, (uint32_t)(r1 + 0x350u), cs28);
    r9 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7F3Cu));
    r28 = (uint32_t)r27;
    pnh_st64(vmb, (uint32_t)(r1 + 0x340u), cs26);
    pnh_st64(vmb, (uint32_t)(r1 + 0x368u), cs31);
    pnh_st64(vmb, (uint32_t)(r1 + 0x2E0u), cs14);
    pnh_st64(vmb, (uint32_t)(r1 + 0x2E8u), cs15);
    r9 = pnh_ld32(vmb, (uint32_t)(r9 + 0x1D0u));
    r31 = r3;
    pnh_st64(vmb, (uint32_t)(r1 + 0x2F0u), cs16);
    pnh_st32(vmb, (uint32_t)(r1 + 0x248u), (uint32_t)r9);
    r9 = pnh_ld32(vmb, (uint32_t)(r28 + 0xC0u));
    r26 = r3;
    pnh_st64(vmb, (uint32_t)(r1 + 0x2F8u), cs17);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0);
    ppu_stvx16((uint32_t)((r1 + r0) & ~0xFu), &v0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x300u), cs18);
    pnh_st64(vmb, (uint32_t)(r1 + 0x308u), cs19);
    pnh_st64(vmb, (uint32_t)(r1 + 0x310u), cs20);
    pnh_st64(vmb, (uint32_t)(r1 + 0x318u), cs21);
    pnh_st64(vmb, (uint32_t)(r1 + 0x320u), cs22);
    pnh_st64(vmb, (uint32_t)(r1 + 0x328u), cs23);
    pnh_st64(vmb, (uint32_t)(r1 + 0x330u), cs24);
    pnh_st64(vmb, (uint32_t)(r1 + 0x338u), cs25);
    pnh_st64(vmb, (uint32_t)(r1 + 0x358u), cs29);
    if ((cr & 2u) != 0u) goto loc_00222DF8;
    r0 = pnh_ld16(vmb, (uint32_t)(r28 + 0x94u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) == 0u) goto loc_002233C0;
loc_00222DF8:
    r0 = 0;
    pnh_st32(vmb, (uint32_t)(r1 + 0x244u), 0);
    pnh_st32(vmb, (uint32_t)(r1 + 0x240u), 0);
loc_00222E04:
    r4 = (uint64_t)(int64_t)(int32_t)(-1);
    r3 = 0;
    r4 = ppc_rldicl(r4, 0, 34);
    r14 = 0;
    ctx->lr = 0x00222E18u;
    ctx->gpr[1] = r1; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[9] = r9; ctx->gpr[11] = r11;
    ctx->gpr[28] = r28; ctx->gpr[30] = r30; ctx->gpr[31] = r31; ctx->cr = cr;
    func_00387640(ctx);
    r7 = ctx->gpr[7]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; cr = ctx->cr;
    r3 = ctx->gpr[3];
    r19 = r3;
    r3 = pnh_ld32(vmb, (uint32_t)(r31 + 0x78u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if ((cr & 2u) != 0u) goto loc_00222E3C;
    r3 = (uint32_t)r3;
    r1 = ctx->gpr[1];
    r4 = r1 + 0xE0u;
    ctx->lr = 0x00222E38u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->cr = cr;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    func_00220308(ctx);
    r7 = ctx->gpr[7]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; f0 = ctx->fpr[0]; cr = ctx->cr;
    v0 = _mm_load_si128((const __m128i*)&ctx->vr[0]);
    v1 = _mm_load_si128((const __m128i*)&ctx->vr[1]);
    v10 = _mm_load_si128((const __m128i*)&ctx->vr[10]);
    v11 = _mm_load_si128((const __m128i*)&ctx->vr[11]);
    v12 = _mm_load_si128((const __m128i*)&ctx->vr[12]);
    v13 = _mm_load_si128((const __m128i*)&ctx->vr[13]);
    r3 = ctx->gpr[3];
    r14 = r3;
loc_00222E3C:
    r9 = pnh_ld32(vmb, (uint32_t)(r31 + 0x34u));
    r3 = pnh_ld32(vmb, (uint32_t)(r9 + 0x180u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r3, 0);
    if ((cr & 2u) != 0u) goto loc_00223424;
    r31 = (uint32_t)r3;
    r29 = pnh_ld32(vmb, (uint32_t)(r9 + 0x184u));
    r3 = r31;
    r9 = pnh_ld32(vmb, (uint32_t)(r31 + 0u));
    r11 = pnh_ld32(vmb, (uint32_t)(r9 + 8u));
    r0 = pnh_ld32(vmb, (uint32_t)(r11 + 0u));
    r1 = ctx->gpr[1];
    pnh_st64(vmb, (uint32_t)(r1 + 0x28u), r2);
    ctx->ctr = (uint32_t)r0;
    r2 = pnh_ld32(vmb, (uint32_t)(r11 + 4u));
    ctx->gpr[0] = r0; ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[9] = r9; ctx->gpr[11] = r11; ctx->cr = cr;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    ps3_indirect_call(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r7 = ctx->gpr[7]; r10 = ctx->gpr[10]; f0 = ctx->fpr[0]; cr = ctx->cr;
    v0 = _mm_load_si128((const __m128i*)&ctx->vr[0]);
    v1 = _mm_load_si128((const __m128i*)&ctx->vr[1]);
    v6 = _mm_load_si128((const __m128i*)&ctx->vr[6]);
    v7 = _mm_load_si128((const __m128i*)&ctx->vr[7]);
    v8 = _mm_load_si128((const __m128i*)&ctx->vr[8]);
    v9 = _mm_load_si128((const __m128i*)&ctx->vr[9]);
    v10 = _mm_load_si128((const __m128i*)&ctx->vr[10]);
    v11 = _mm_load_si128((const __m128i*)&ctx->vr[11]);
    v12 = _mm_load_si128((const __m128i*)&ctx->vr[12]);
    v13 = _mm_load_si128((const __m128i*)&ctx->vr[13]);
    r2 = 0x0078BFC0ULL;
    r3 = ctx->gpr[3];
    r3 = (uint32_t)r3;
    r0 = pnh_ld32(vmb, (uint32_t)(r3 + 4u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 3);
    if ((int32_t)r0 <= 3) goto loc_002233D8;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0x68);
    if ((int32_t)r0 > 0x68) goto loc_002233D8;
    r9 = r29 + 1u;
    r0 = pnh_ld32(vmb, (uint32_t)(r31 + 0xF8u));
    r11 = 0x30;
    r9 = (uint64_t)ppc_rlwinm((uint32_t)r9, 6, 0, 25);
    r9 = r9 + r0;
    r0 = 0x20;
    r9 = (uint32_t)r9;
    { uint64_t ea = (r9 + r0) & ~0xFULL; v18 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0x10;
    { uint64_t ea = (r9 + r11) & ~0xFULL; v15 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    { uint64_t ea = (r9) & ~0xFULL; v17 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    { uint64_t ea = (r9 + r0) & ~0xFULL; v16 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
loc_00222EC0:
    r9 = 0;
    v5 = _mm_set1_epi32(16777216);
    r11 = 4;
    v2 = _mm_set1_epi32(-1);
    v9 = _mm_setzero_si128();
    v28 = v15;
    v3 = _mm_setzero_si128();
    v29 = v18;
    v8 = v241_i(_mm_sub_ps(v241_f(v9), v241_f(v15)));
    r0 = 0x230;
    { uint8_t b = (uint8_t)((r9) & 0xF); v0 = v241_lvsl(b); }
    r4 = r28;
    { uint8_t b = (uint8_t)(16 - ((r11) & 0xF)); v11 = v241_lvsl(b); }
    r1 = ctx->gpr[1];
    r3 = r1 + 0x1C0u;
    r9 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7F0Cu));
    v5 = _mm_alignr_epi8(v5, v3, 4);
    v11 = v241_vperm(v0, v0, v11);
    r11 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7FF4u));
    v2 = _mm_alignr_epi8(v9, v2, 4);
    ctx->gpr[5] = r1 + 0x200u;
    v30 = v16;
    v5 = v241_i(_mm_cvtepi32_ps(v241_bs(v5)));
    v11 = _mm_alignr_epi8(v0, v11, 8);
    v31 = v17;
    { uint64_t ea = (r9) & ~0xFULL; v19 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r9 = 0x220;
    { uint32_t tmp = pnh_ld32(vmb, (uint32_t)(r11 + 8u)); float ftmp; memcpy(&ftmp, &tmp, 4); f1 = ftmp; }
    v13 = v241_vperm(v16, v16, v11);
    v0 = v241_vperm(v17, v17, v11);
    v12 = v241_vperm(v18, v18, v11);
    v4 = _mm_shuffle_epi32(v8, 0x00);
    v1 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v17), v241_f(v13)), v241_f(v9)));
    v6 = _mm_shuffle_epi32(v8, 0x55);
    v10 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v18), v241_f(v0)), v241_f(v9)));
    v8 = _mm_shuffle_epi32(v8, 0xAA);
    v7 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v16), v241_f(v12)), v241_f(v9)));
    v0 = v241_i(_mm_sub_ps(v241_f(v1), _mm_mul_ps(v241_f(v0), v241_f(v16))));
    v12 = v241_i(_mm_sub_ps(v241_f(v10), _mm_mul_ps(v241_f(v12), v241_f(v17))));
    v13 = v241_i(_mm_sub_ps(v241_f(v7), _mm_mul_ps(v241_f(v13), v241_f(v18))));
    v0 = v241_vperm(v0, v0, v11);
    v12 = v241_vperm(v12, v12, v11);
    v13 = v241_vperm(v13, v13, v11);
    v1 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v0), v241_f(v18)), v241_f(v9)));
    v10 = _mm_unpacklo_epi32(v12, v3);
    v11 = _mm_unpacklo_epi32(v13, v0);
    v12 = _mm_unpackhi_epi32(v12, v3);
    v13 = _mm_unpackhi_epi32(v13, v0);
    v7 = _mm_unpacklo_epi32(v11, v10);
    v11 = _mm_unpackhi_epi32(v11, v10);
    v13 = _mm_unpacklo_epi32(v13, v12);
    v4 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v7), v241_f(v4)), v241_f(v9)));
    v0 = _mm_alignr_epi8(v1, v1, 4);
    v12 = _mm_alignr_epi8(v1, v1, 8);
    v1 = v241_i(_mm_add_ps(v241_f(v1), v241_f(v0)));
    v6 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v11), v241_f(v6)), v241_f(v4)));
    v1 = v241_i(_mm_add_ps(v241_f(v1), v241_f(v12)));
    v8 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v8)), v241_f(v6)));
    v1 = _mm_shuffle_epi32(v1, 0x00);
    v0 = v241_i(_mm_div_ps(_mm_set1_ps(1.0f), v241_f(v1)));
    v1 = v241_i(_mm_sub_ps(v241_f(v19), _mm_mul_ps(v241_f(v0), v241_f(v1))));
    v1 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v1), v241_f(v0)), v241_f(v0)));
    v1 = _mm_and_si128(v1, v2);
    v13 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v13), v241_f(v1)), v241_f(v9)));
    v8 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v8), v241_f(v1)), v241_f(v5)));
    v7 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v7), v241_f(v1)), v241_f(v9)));
    v11 = v241_i(_mm_add_ps(_mm_mul_ps(v241_f(v11), v241_f(v1)), v241_f(v9)));
    ppu_stvx16((uint32_t)((r1 + r0) & ~0xFu), &v8);
    r0 = 0x200;
    ppu_stvx16((uint32_t)((r1 + r9) & ~0xFu), &v13);
    r9 = 0x210;
    ppu_stvx16((uint32_t)((r1 + r0) & ~0xFu), &v7);
    ppu_stvx16((uint32_t)((r1 + r9) & ~0xFu), &v11);
    ctx->lr = 0x00222FE4u;
    ctx->gpr[0] = r0; ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[9] = r9; ctx->gpr[11] = r11;
    ctx->gpr[14] = r14; ctx->gpr[19] = r19; ctx->gpr[26] = r26; ctx->gpr[27] = r27; ctx->gpr[29] = r29; ctx->gpr[31] = r31;
    ctx->fpr[1] = f1; ctx->cr = cr;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    _mm_store_si128((__m128i*)&ctx->vr[1], v1);
    _mm_store_si128((__m128i*)&ctx->vr[2], v2);
    _mm_store_si128((__m128i*)&ctx->vr[3], v3);
    _mm_store_si128((__m128i*)&ctx->vr[4], v4);
    _mm_store_si128((__m128i*)&ctx->vr[5], v5);
    _mm_store_si128((__m128i*)&ctx->vr[6], v6);
    _mm_store_si128((__m128i*)&ctx->vr[7], v7);
    _mm_store_si128((__m128i*)&ctx->vr[8], v8);
    _mm_store_si128((__m128i*)&ctx->vr[9], v9);
    _mm_store_si128((__m128i*)&ctx->vr[10], v10);
    _mm_store_si128((__m128i*)&ctx->vr[11], v11);
    _mm_store_si128((__m128i*)&ctx->vr[12], v12);
    _mm_store_si128((__m128i*)&ctx->vr[13], v13);
    _mm_store_si128((__m128i*)&ctx->vr[15], v15);
    _mm_store_si128((__m128i*)&ctx->vr[16], v16);
    _mm_store_si128((__m128i*)&ctx->vr[17], v17);
    _mm_store_si128((__m128i*)&ctx->vr[18], v18);
    _mm_store_si128((__m128i*)&ctx->vr[19], v19);
    _mm_store_si128((__m128i*)&ctx->vr[28], v28);
    _mm_store_si128((__m128i*)&ctx->vr[29], v29);
    _mm_store_si128((__m128i*)&ctx->vr[30], v30);
    _mm_store_si128((__m128i*)&ctx->vr[31], v31);
    func_0021C6F8(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r2 = ctx->gpr[2]; r7 = ctx->gpr[7]; r25 = ctx->gpr[25]; r27 = ctx->gpr[27]; f0 = ctx->fpr[0]; cr = ctx->cr;
    v28 = _mm_load_si128((const __m128i*)&ctx->vr[28]);
    v29 = _mm_load_si128((const __m128i*)&ctx->vr[29]);
    v30 = _mm_load_si128((const __m128i*)&ctx->vr[30]);
    v31 = _mm_load_si128((const __m128i*)&ctx->vr[31]);
    r0 = 0x1F0;
    r9 = 0x1E0;
    r1 = ctx->gpr[1];
    { uint64_t ea = (r1 + r0) & ~0xFULL; v6 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0x1D0;
    { uint64_t ea = (r1 + r9) & ~0xFULL; v13 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r9 = 0x1C0;
    { uint64_t ea = (r1 + r0) & ~0xFULL; v7 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    { uint64_t ea = (r1 + r9) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
loc_00223008:
    r14 = ctx->gpr[14];
    r0 = (uint64_t)ppc_sraw(&ctx->xer, (int32_t)r14, 0x1F);
    r30 = ctx->gpr[30];
    r10 = pnh_ld32(vmb, (uint32_t)(r30 - 0x8000u));
    v12 = _mm_unpacklo_epi32(v31, v29);
    r26 = ctx->gpr[26];
    r21 = r26 + 0x70u;
    r11 = r0 ^ r14;
    v9 = _mm_unpackhi_epi32(v31, v29);
    v11 = _mm_unpackhi_epi32(v30, v28);
    r20 = 0;
    r11 = r0 - r11;
    v8 = _mm_unpackhi_epi32(v0, v13);
    r0 = r1 + 0xA0u;
    v1 = _mm_unpacklo_epi32(v30, v28);
    v13 = _mm_unpacklo_epi32(v0, v13);
    r9 = pnh_ld32(vmb, (uint32_t)(r10 + 0u));
    v0 = _mm_unpacklo_epi32(v7, v6);
    pnh_st64(vmb, (uint32_t)(r1 + 0x260u), r0);
    v10 = _mm_unpackhi_epi32(v7, v6);
    r0 = r1 + 0xD0u;
    r17 = (uint64_t)ppc_rlwinm((uint32_t)r11, 1, 31, 31);
    v26 = _mm_unpackhi_epi32(v12, v1);
    r11 = r27 + 0x120u;
    v27 = _mm_unpacklo_epi32(v9, v11);
    r18 = (uint32_t)r0;
    r0 = pnh_ld64(vmb, (uint32_t)(r1 + 0x260u));
    r27 = r27 + 0x10u;
    v30 = _mm_unpackhi_epi32(v13, v0);
    v29 = _mm_unpacklo_epi32(v8, v10);
    pnh_st32(vmb, (uint32_t)(r1 + 0x250u), (uint32_t)r11);
    v28 = _mm_unpacklo_epi32(v12, v1);
    r22 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7FB0u));
    v31 = _mm_unpacklo_epi32(v13, v0);
    r16 = 0x10;
    r15 = 0x20;
    pnh_st32(vmb, (uint32_t)(r1 + 0x24Cu), (uint32_t)r27);
    pnh_st32(vmb, (uint32_t)(r1 + 0xA4u), (uint32_t)r9);
    pnh_st32(vmb, (uint32_t)(r10 + 0u), (uint32_t)r0);
    pnh_st32(vmb, (uint32_t)(r1 + 0xA0u), (uint32_t)r21);
loc_0022309C:
    r1 = ctx->gpr[1];
    r9 = pnh_ld32(vmb, (uint32_t)(r1 + 0xA0u));
    r24 = pnh_ld32(vmb, (uint32_t)(r9 + 0u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r24, 0);
    r23 = r24 + 0xA0u;
    pnh_st32(vmb, (uint32_t)(r1 + 0xA0u), (uint32_t)r23);
    if ((cr & 2u) != 0u) goto loc_0022330C;
loc_002230B8:
    r31 = (uint32_t)r24;
    {
        const uint32_t next_ea = pnh_ld32(vmb, r31 + 0xA0u);
        if (next_ea != 0u && next_ea < 0xE0000000u)
            pnh_prefetch_t0(vmb + next_ea);
    }
    r19 = ctx->gpr[19];
    r19 = r19 + 1u;
    r0 = pnh_ld16(vmb, (uint32_t)(r31 + 0x8Cu));
    r9 = pnh_ld32(vmb, (uint32_t)(r31 + 0x88u));
    r11 = pnh_ld16(vmb, (uint32_t)(r31 + 0x8Eu));
    r0 = r0 + r9;
    r11 = r0 + r11;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r11, 0);
    if ((cr & 2u) != 0u) goto loc_00223288;
    r9 = r24 + 0x30u;
    ppu_stvx16((uint32_t)(r31 & ~0xFULL), &v28);
    r0 = 0xE0;
    ppu_stvx16((uint32_t)((r31 + r16) & ~0xFULL), &v26);
    r9 = (uint32_t)r9;
    ppu_stvx16((uint32_t)((r31 + r15) & ~0xFULL), &v27);
    pnh_st8(vmb, (uint32_t)(r31 + 0x92u), (uint8_t)r17);
    r7 = (uint64_t)ppc_rlwinm((uint32_t)r11, 5, 0, 26);
    r30 = ctx->gpr[30];
    r11 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7F3Cu));
    r10 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7F38u));
    ctx->gpr[8] = r7;
    ppu_stvx16((uint32_t)((r9 + r15) & ~0xFULL), &v29);
    ppu_stvx16((uint32_t)(r9 & ~0xFULL), &v31);
    ppu_stvx16((uint32_t)((r9 + r16) & ~0xFULL), &v30);
    r9 = r24 + 0x78u;
    { uint64_t ea = (r1 + r0) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0xC0;
    r9 = (uint32_t)r9;
    ctx->gpr[6] = pnh_ld32(vmb, (uint32_t)(r11 + 0x10u));
    v1 = _mm_shuffle_epi32(v0, 0x00);
    v13 = _mm_shuffle_epi32(v0, 0x55);
    v0 = _mm_shuffle_epi32(v0, 0xAA);
    ppu_stvx16((uint32_t)((r1 + r0) & ~0xFULL), &v1);
    r0 = 0xB0;
    { uint32_t tmp = pnh_ld32(vmb, (uint32_t)(r1 + 0xC0u)); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
    { float ftmp = (float)f0; uint32_t tmp; memcpy(&tmp, &ftmp, 4); pnh_st32(vmb, (uint32_t)(r9 + 0u), tmp); }
    ppu_stvx16((uint32_t)((r1 + r0) & ~0xFULL), &v13);
    r0 = 0xF0;
    { uint32_t tmp = pnh_ld32(vmb, (uint32_t)(r1 + 0xB0u)); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
    { float ftmp = (float)f0; uint32_t tmp; memcpy(&tmp, &ftmp, 4); pnh_st32(vmb, (uint32_t)(r9 + 4u), tmp); }
    ppu_stvx16((uint32_t)((r1 + r0) & ~0xFULL), &v0);
    { uint32_t tmp = pnh_ld32(vmb, (uint32_t)(r1 + 0xF0u)); float ftmp; memcpy(&ftmp, &tmp, 4); f0 = ftmp; }
    { float ftmp = (float)f0; uint32_t tmp; memcpy(&tmp, &ftmp, 4); pnh_st32(vmb, (uint32_t)(r9 + 8u), tmp); }
    pnh_st32(vmb, (uint32_t)(r31 + 0x84u), (uint32_t)r19);
loc_00223168:
    { uint64_t ea = r10; r25 = pnh_ld32(vmb, (uint32_t)ea); ctx->reserve_addr = (uint32_t)ea; ctx->reserve_value = r25; }
    r11 = ctx->gpr[8] + r25;
    { uint64_t ea = r10; int _sc = (ctx->reserve_addr == (uint32_t)ea) && ppu_stwcx32(ea, (uint32_t)ctx->reserve_value, (uint32_t)r11); cr = (cr & ~(0xFu << 28)) | (_sc ? (2u << 28) : 0u); ctx->reserve_addr = 0; }
    r0 = cr;
    r0 = (uint64_t)ppc_rlwinm((uint32_t)r0, 0, 2, 2);
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) != 0u) goto loc_00223168;
    r0 = (uint64_t)ppc_sraw(&ctx->xer, (int32_t)r7, 0x1F);
    cr = (cr & ~0xFu) | pnh_cr_u32((uint32_t)ctx->gpr[6], (uint32_t)r11);
    r9 = r0 ^ r7;
    r11 = 1;
    r9 = r9 - r0;
    r9 = r9 - 1u;
    r0 = (uint64_t)ppc_rlwinm((uint32_t)r9, 1, 31, 31);
    if ((cr & 8u) != 0u) goto loc_002231A8;
    r11 = 0;
loc_002231A8:
    r0 = r0 | r11;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, 0);
    if ((cr & 2u) == 0u) goto loc_00223288;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r25, 0);
    if ((cr & 2u) != 0u) goto loc_00223288;
    r28 = pnh_ld32(vmb, (uint32_t)(r31 + 0xB0u));
    r27 = 0;
    r26 = pnh_ld32(vmb, (uint32_t)(r31 + 0xACu));
    ctx->gpr[12] = 0;
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r28, 0);
    pnh_st32(vmb, (uint32_t)(r31 + 0xACu), (uint32_t)r25);
    if ((cr & 2u) != 0u) goto loc_00223200;
    r9 = r28;
loc_002231E0:
    r9 = (uint32_t)r9;
    r27 = r27 + 1u;
    r9 = pnh_ld32(vmb, (uint32_t)(r9 + 0x2Cu));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0);
    if ((cr & 2u) == 0u) goto loc_002231E0;
    r9 = (uint64_t)ppc_rlwinm((uint32_t)r27, 4, 0, 27);
    r0 = (uint64_t)ppc_rlwinm((uint32_t)r27, 6, 0, 25);
    ctx->gpr[12] = r0 - r9;
loc_00223200:
    r29 = r24 + 0xB8u;
    r10 = pnh_ld32(vmb, (uint32_t)(r31 + 0xB4u));
    r0 = pnh_ld32(vmb, (uint32_t)(r1 + 0x244u));
    r14 = ctx->gpr[14];
    r9 = (uint32_t)r14;
    r29 = (uint32_t)r29;
    r11 = pnh_ld32(vmb, (uint32_t)(r1 + 0x240u));
    r4 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7F08u));
    r28 = (uint32_t)r28;
    r27 = (uint64_t)(int64_t)(int32_t)r27;
    ctx->gpr[5] = pnh_ld32(vmb, (uint32_t)(r1 + 0x24Cu));
    r26 = (uint32_t)r26;
    ctx->gpr[6] = pnh_ld32(vmb, (uint32_t)(r1 + 0x250u));
    r25 = (uint32_t)r25;
    ctx->gpr[8] = pnh_ld32(vmb, (uint32_t)(r1 + 0x248u));
    r10 = (uint32_t)r10;
    r3 = r18;
    r7 = r31;
    pnh_st16(vmb, (uint32_t)(r31 + 0x90u), (uint16_t)ctx->gpr[12]);
    pnh_st32(vmb, (uint32_t)(r31 + 0xB0u), (uint32_t)r20);
    pnh_st32(vmb, (uint32_t)(r31 + 0xB4u), (uint32_t)r20);
    pnh_st64(vmb, (uint32_t)(r1 + 0x70u), r0);
    pnh_st64(vmb, (uint32_t)(r1 + 0x78u), r11);
    pnh_st64(vmb, (uint32_t)(r1 + 0x80u), r28);
    pnh_st64(vmb, (uint32_t)(r1 + 0x88u), r27);
    pnh_st64(vmb, (uint32_t)(r1 + 0x90u), r26);
    pnh_st64(vmb, (uint32_t)(r1 + 0x98u), r25);
    ctx->lr = 0x0022326Cu;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[7] = r7; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
    ctx->gpr[15] = r15; ctx->gpr[16] = r16; ctx->gpr[17] = r17; ctx->gpr[18] = r18; ctx->gpr[19] = r19; ctx->gpr[20] = r20;
    ctx->gpr[21] = r21; ctx->gpr[22] = r22; ctx->gpr[23] = r23; ctx->gpr[24] = r24; ctx->gpr[25] = r25; ctx->gpr[26] = r26;
    ctx->gpr[27] = r27; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[31] = r31;
    ctx->fpr[0] = f0; ctx->cr = cr;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    _mm_store_si128((__m128i*)&ctx->vr[1], v1);
    _mm_store_si128((__m128i*)&ctx->vr[6], v6);
    _mm_store_si128((__m128i*)&ctx->vr[7], v7);
    _mm_store_si128((__m128i*)&ctx->vr[8], v8);
    _mm_store_si128((__m128i*)&ctx->vr[9], v9);
    _mm_store_si128((__m128i*)&ctx->vr[10], v10);
    _mm_store_si128((__m128i*)&ctx->vr[11], v11);
    _mm_store_si128((__m128i*)&ctx->vr[12], v12);
    _mm_store_si128((__m128i*)&ctx->vr[13], v13);
    _mm_store_si128((__m128i*)&ctx->vr[26], v26);
    _mm_store_si128((__m128i*)&ctx->vr[27], v27);
    _mm_store_si128((__m128i*)&ctx->vr[28], v28);
    _mm_store_si128((__m128i*)&ctx->vr[29], v29);
    _mm_store_si128((__m128i*)&ctx->vr[30], v30);
    _mm_store_si128((__m128i*)&ctx->vr[31], v31);
    func_002235C0(ctx);
    r2 = ctx->gpr[2]; r7 = ctx->gpr[7]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; f0 = ctx->fpr[0]; cr = ctx->cr;
    v0 = _mm_load_si128((const __m128i*)&ctx->vr[0]);
    v1 = _mm_load_si128((const __m128i*)&ctx->vr[1]);
    v6 = _mm_load_si128((const __m128i*)&ctx->vr[6]);
    v7 = _mm_load_si128((const __m128i*)&ctx->vr[7]);
    v8 = _mm_load_si128((const __m128i*)&ctx->vr[8]);
    v9 = _mm_load_si128((const __m128i*)&ctx->vr[9]);
    v10 = _mm_load_si128((const __m128i*)&ctx->vr[10]);
    v11 = _mm_load_si128((const __m128i*)&ctx->vr[11]);
    v12 = _mm_load_si128((const __m128i*)&ctx->vr[12]);
    v13 = _mm_load_si128((const __m128i*)&ctx->vr[13]);
    v26 = _mm_load_si128((const __m128i*)&ctx->vr[26]);
    v27 = _mm_load_si128((const __m128i*)&ctx->vr[27]);
    v28 = _mm_load_si128((const __m128i*)&ctx->vr[28]);
    v29 = _mm_load_si128((const __m128i*)&ctx->vr[29]);
    v30 = _mm_load_si128((const __m128i*)&ctx->vr[30]);
    v31 = _mm_load_si128((const __m128i*)&ctx->vr[31]);
    r9 = pnh_ld64(vmb, (uint32_t)(r18 + 0u));
    pnh_st64(vmb, (uint32_t)(r29 + 0u), r9);
    r0 = pnh_ld32(vmb, (uint32_t)(r18 + 8u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r0, -1);
    pnh_st32(vmb, (uint32_t)(r29 + 8u), (uint32_t)r0);
    if ((cr & 2u) == 0u) goto loc_0022309C;
loc_00223288:
    r3 = (uint32_t)r21;
    r4 = r31;
    ctx->lr = 0x00223294u;
    ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[11] = r11; ctx->cr = cr;
    func_004AD270(ctx);
    cr = ctx->cr;
    r11 = (uint32_t)r23;
    r9 = pnh_ld32(vmb, (uint32_t)(r11 + 4u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0);
    if ((cr & 2u) != 0u) goto loc_00223418;
    r9 = (uint32_t)r9;
    r0 = pnh_ld32(vmb, (uint32_t)(r11 + 0u));
    pnh_st32(vmb, (uint32_t)(r9 + 0xA0u), (uint32_t)r0);
loc_002232B4:
    r9 = pnh_ld32(vmb, (uint32_t)(r11 + 0u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r9, 0);
    if ((cr & 2u) != 0u) goto loc_0022340C;
    r9 = (uint32_t)r9;
    r0 = pnh_ld32(vmb, (uint32_t)(r11 + 4u));
    pnh_st32(vmb, (uint32_t)(r9 + 0xA4u), (uint32_t)r0);
loc_002232CC:
    r3 = r31;
    pnh_st32(vmb, (uint32_t)(r11 + 4u), (uint32_t)r20);
    pnh_st32(vmb, (uint32_t)(r11 + 0u), (uint32_t)r20);
    ctx->lr = 0x002232DCu;
    ctx->gpr[0] = r0; ctx->gpr[3] = r3; ctx->gpr[7] = r7; ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[11] = r11;
    ctx->gpr[15] = r15; ctx->gpr[16] = r16; ctx->gpr[17] = r17; ctx->gpr[18] = r18; ctx->gpr[19] = r19; ctx->gpr[20] = r20;
    ctx->gpr[21] = r21; ctx->gpr[22] = r22; ctx->gpr[23] = r23; ctx->gpr[24] = r24; ctx->gpr[25] = r25; ctx->gpr[27] = r27;
    ctx->gpr[31] = r31; ctx->fpr[0] = f0; ctx->cr = cr;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    _mm_store_si128((__m128i*)&ctx->vr[1], v1);
    _mm_store_si128((__m128i*)&ctx->vr[6], v6);
    _mm_store_si128((__m128i*)&ctx->vr[7], v7);
    _mm_store_si128((__m128i*)&ctx->vr[8], v8);
    _mm_store_si128((__m128i*)&ctx->vr[9], v9);
    _mm_store_si128((__m128i*)&ctx->vr[10], v10);
    _mm_store_si128((__m128i*)&ctx->vr[11], v11);
    _mm_store_si128((__m128i*)&ctx->vr[12], v12);
    _mm_store_si128((__m128i*)&ctx->vr[13], v13);
    _mm_store_si128((__m128i*)&ctx->vr[26], v26);
    _mm_store_si128((__m128i*)&ctx->vr[27], v27);
    _mm_store_si128((__m128i*)&ctx->vr[28], v28);
    _mm_store_si128((__m128i*)&ctx->vr[29], v29);
    _mm_store_si128((__m128i*)&ctx->vr[30], v30);
    _mm_store_si128((__m128i*)&ctx->vr[31], v31);
    func_002208E0(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r2 = ctx->gpr[2]; r7 = ctx->gpr[7]; r10 = ctx->gpr[10]; r11 = ctx->gpr[11];
    r15 = ctx->gpr[15]; r16 = ctx->gpr[16]; r17 = ctx->gpr[17]; r18 = ctx->gpr[18]; r20 = ctx->gpr[20]; r21 = ctx->gpr[21];
    r25 = ctx->gpr[25]; r27 = ctx->gpr[27]; f0 = ctx->fpr[0]; cr = ctx->cr;
    v0 = _mm_load_si128((const __m128i*)&ctx->vr[0]);
    v1 = _mm_load_si128((const __m128i*)&ctx->vr[1]);
    v6 = _mm_load_si128((const __m128i*)&ctx->vr[6]);
    v7 = _mm_load_si128((const __m128i*)&ctx->vr[7]);
    v8 = _mm_load_si128((const __m128i*)&ctx->vr[8]);
    v9 = _mm_load_si128((const __m128i*)&ctx->vr[9]);
    v10 = _mm_load_si128((const __m128i*)&ctx->vr[10]);
    v11 = _mm_load_si128((const __m128i*)&ctx->vr[11]);
    v12 = _mm_load_si128((const __m128i*)&ctx->vr[12]);
    v13 = _mm_load_si128((const __m128i*)&ctx->vr[13]);
    v26 = _mm_load_si128((const __m128i*)&ctx->vr[26]);
    v27 = _mm_load_si128((const __m128i*)&ctx->vr[27]);
    v28 = _mm_load_si128((const __m128i*)&ctx->vr[28]);
    v29 = _mm_load_si128((const __m128i*)&ctx->vr[29]);
    v30 = _mm_load_si128((const __m128i*)&ctx->vr[30]);
    v31 = _mm_load_si128((const __m128i*)&ctx->vr[31]);
    r22 = ctx->gpr[22];
    r9 = pnh_ld32(vmb, (uint32_t)(r22 + 0x40u));
    r0 = pnh_ld32(vmb, (uint32_t)(r22 + 0x24u));
    r9 = r9 - 1u;
    r24 = ctx->gpr[24];
    pnh_st32(vmb, (uint32_t)(r22 + 0x24u), (uint32_t)r24);
    pnh_st32(vmb, (uint32_t)(r22 + 0x40u), (uint32_t)r9);
    r1 = ctx->gpr[1];
    r9 = pnh_ld32(vmb, (uint32_t)(r1 + 0xA0u));
    r31 = ctx->gpr[31];
    pnh_st32(vmb, (uint32_t)(r31 + 0u), (uint32_t)r0);
    r24 = pnh_ld32(vmb, (uint32_t)(r9 + 0u));
    cr = (cr & ~0xFu) | pnh_cr_s32((int32_t)r24, 0);
    r23 = r24 + 0xA0u;
    pnh_st32(vmb, (uint32_t)(r1 + 0xA0u), (uint32_t)r23);
    if ((cr & 2u) == 0u) goto loc_002230B8;
loc_0022330C:
    r0 = pnh_ld32(vmb, (uint32_t)(r21 + 0u));
    r3 = r1 + 0xA0u;
    r9 = (uint64_t)ppc_sraw(&ctx->xer, (int32_t)r0, 0x1F);
    r29 = r9 ^ r0;
    r29 = r29 - r9;
    ctx->lr = 0x00223324u;
    ctx->gpr[0] = r0; ctx->gpr[3] = r3; ctx->gpr[11] = r11; ctx->cr = cr;
    func_004AD210(ctx);
    r10 = ctx->gpr[10]; r11 = ctx->gpr[11]; cr = ctx->cr;
    r14 = cs14; r15 = cs15; r16 = cs16; r17 = cs17; r18 = cs18; r19 = cs19;
    r29 = r29 - 1u;
    r20 = cs20; r21 = cs21; r22 = cs22; r23 = cs23; r24 = cs24; r25 = cs25;
    r29 = (uint64_t)ppc_rlwinm((uint32_t)r29, 1, 31, 31);
    r26 = cs26; r27 = cs27; r28 = cs28;
    r29 = r29 ^ 1u;
    r3 = (uint64_t)(int64_t)(int32_t)r29;
    r29 = cs29; r30 = cs30; r31 = cs31;
    r0 = 0x270;
    { uint64_t ea = (r1 + r0) & ~0xFULL; v26 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0x280;
    { uint64_t ea = (r1 + r0) & ~0xFULL; v27 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0x290;
    { uint64_t ea = (r1 + r0) & ~0xFULL; v28 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0x2A0;
    { uint64_t ea = (r1 + r0) & ~0xFULL; v29 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0x2B0;
    { uint64_t ea = (r1 + r0) & ~0xFULL; v30 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0x2C0;
    { uint64_t ea = (r1 + r0) & ~0xFULL; v31 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = pnh_ld64(vmb, (uint32_t)(r1 + 0x380u));
    r1 = r1 + 0x370u;
    ctx->lr = r0;
    ctx->gpr[0] = r0; ctx->gpr[1] = r1; ctx->gpr[3] = r3;
    ctx->gpr[14] = r14; ctx->gpr[15] = r15; ctx->gpr[16] = r16; ctx->gpr[17] = r17; ctx->gpr[18] = r18; ctx->gpr[19] = r19;
    ctx->gpr[20] = r20; ctx->gpr[21] = r21; ctx->gpr[22] = r22; ctx->gpr[23] = r23; ctx->gpr[24] = r24; ctx->gpr[25] = r25;
    ctx->gpr[26] = r26; ctx->gpr[27] = r27; ctx->gpr[28] = r28; ctx->gpr[29] = r29; ctx->gpr[30] = r30; ctx->gpr[31] = r31;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    _mm_store_si128((__m128i*)&ctx->vr[1], v1);
    _mm_store_si128((__m128i*)&ctx->vr[6], v6);
    _mm_store_si128((__m128i*)&ctx->vr[7], v7);
    _mm_store_si128((__m128i*)&ctx->vr[8], v8);
    _mm_store_si128((__m128i*)&ctx->vr[9], v9);
    _mm_store_si128((__m128i*)&ctx->vr[10], v10);
    _mm_store_si128((__m128i*)&ctx->vr[11], v11);
    _mm_store_si128((__m128i*)&ctx->vr[12], v12);
    _mm_store_si128((__m128i*)&ctx->vr[13], v13);
    _mm_store_si128((__m128i*)&ctx->vr[26], v26);
    _mm_store_si128((__m128i*)&ctx->vr[27], v27);
    _mm_store_si128((__m128i*)&ctx->vr[28], v28);
    _mm_store_si128((__m128i*)&ctx->vr[29], v29);
    _mm_store_si128((__m128i*)&ctx->vr[30], v30);
    _mm_store_si128((__m128i*)&ctx->vr[31], v31);
    return 1;
loc_002233C0:
    r9 = (uint32_t)r9;
    r11 = pnh_ld32(vmb, (uint32_t)(r9 + 8u));
    r9 = pnh_ld32(vmb, (uint32_t)(r9 + 0u));
    pnh_st32(vmb, (uint32_t)(r1 + 0x240u), (uint32_t)r11);
    pnh_st32(vmb, (uint32_t)(r1 + 0x244u), (uint32_t)r9);
    goto loc_00222E04;
loc_002233D8:
    r4 = r31;
    r1 = ctx->gpr[1];
    r3 = r1 + 0x180u;
    ctx->lr = 0x002233E4u;
    ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[29] = r29; ctx->gpr[31] = r31; ctx->cr = cr;
    func_003576C8(ctx);
    r2 = ctx->gpr[2]; r7 = ctx->gpr[7]; r10 = ctx->gpr[10]; f0 = ctx->fpr[0]; cr = ctx->cr;
    r0 = 0x1B0;
    r9 = 0x1A0;
    r1 = ctx->gpr[1];
    { uint64_t ea = (r1 + r0) & ~0xFULL; v15 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0x190;
    { uint64_t ea = (r1 + r9) & ~0xFULL; v18 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r9 = 0x180;
    { uint64_t ea = (r1 + r0) & ~0xFULL; v16 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    { uint64_t ea = (r1 + r9) & ~0xFULL; v17 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    goto loc_00222EC0;
loc_0022340C:
    r0 = pnh_ld32(vmb, (uint32_t)(r11 + 4u));
    pnh_st32(vmb, (uint32_t)(r21 + 4u), (uint32_t)r0);
    goto loc_002232CC;
loc_00223418:
    r0 = pnh_ld32(vmb, (uint32_t)(r11 + 0u));
    pnh_st32(vmb, (uint32_t)(r21 + 0u), (uint32_t)r0);
    goto loc_002232B4;
loc_00223424:
    v13 = _mm_set1_epi32(16777216);
    v1 = _mm_setzero_si128();
    r9 = pnh_ld32(vmb, (uint32_t)(r30 - 0x7FF4u));
    r0 = 0x130;
    r4 = r28;
    r1 = ctx->gpr[1];
    r3 = r1 + 0x140u;
    v0 = _mm_alignr_epi8(v1, v13, 12);
    ctx->gpr[5] = r1 + 0x100u;
    v13 = _mm_alignr_epi8(v13, v1, 4);
    { uint32_t tmp = pnh_ld32(vmb, (uint32_t)(r9 + 8u)); float ftmp; memcpy(&ftmp, &tmp, 4); f1 = ftmp; }
    r9 = 0x100;
    v31 = v241_i(_mm_cvtepi32_ps(v241_bs(v0)));
    v12 = _mm_alignr_epi8(v0, v1, 8);
    v28 = v241_i(_mm_cvtepi32_ps(v241_bs(v13)));
    v1 = _mm_alignr_epi8(v0, v1, 12);
    v29 = v241_i(_mm_cvtepi32_ps(v241_bs(v12)));
    v30 = v241_i(_mm_cvtepi32_ps(v241_bs(v1)));
    ppu_stvx16((uint32_t)((r1 + r0) & ~0xFu), &v28);
    r0 = 0x120;
    ppu_stvx16((uint32_t)((r1 + r9) & ~0xFu), &v31);
    r9 = 0x110;
    ppu_stvx16((uint32_t)((r1 + r0) & ~0xFu), &v29);
    ppu_stvx16((uint32_t)((r1 + r9) & ~0xFu), &v30);
    ctx->lr = 0x00223484u;
    ctx->gpr[0] = r0; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[9] = r9;
    ctx->gpr[14] = r14; ctx->gpr[19] = r19; ctx->gpr[26] = r26; ctx->gpr[27] = r27;
    ctx->fpr[1] = f1; ctx->cr = cr;
    _mm_store_si128((__m128i*)&ctx->vr[0], v0);
    _mm_store_si128((__m128i*)&ctx->vr[1], v1);
    _mm_store_si128((__m128i*)&ctx->vr[12], v12);
    _mm_store_si128((__m128i*)&ctx->vr[13], v13);
    _mm_store_si128((__m128i*)&ctx->vr[28], v28);
    _mm_store_si128((__m128i*)&ctx->vr[29], v29);
    _mm_store_si128((__m128i*)&ctx->vr[30], v30);
    _mm_store_si128((__m128i*)&ctx->vr[31], v31);
    func_0021C6F8(ctx);
    DRAIN_TRAMPOLINE(ctx);
    r2 = ctx->gpr[2]; r7 = ctx->gpr[7]; r25 = ctx->gpr[25]; r27 = ctx->gpr[27]; f0 = ctx->fpr[0]; cr = ctx->cr;
    v28 = _mm_load_si128((const __m128i*)&ctx->vr[28]);
    v29 = _mm_load_si128((const __m128i*)&ctx->vr[29]);
    v30 = _mm_load_si128((const __m128i*)&ctx->vr[30]);
    v31 = _mm_load_si128((const __m128i*)&ctx->vr[31]);
    r0 = 0x170;
    r9 = 0x160;
    r1 = ctx->gpr[1];
    { uint64_t ea = (r1 + r0) & ~0xFULL; v6 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r0 = 0x150;
    { uint64_t ea = (r1 + r9) & ~0xFULL; v13 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    r9 = 0x140;
    { uint64_t ea = (r1 + r0) & ~0xFULL; v7 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    { uint64_t ea = (r1 + r9) & ~0xFULL; v0 = _mm_loadu_si128((const __m128i*)(vmb + (uint32_t)ea)); }
    goto loc_00223008;
}

static inline int ppu_native_00222D30(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    return pnh_00222D30_body(ctx);
}

static inline int ppu_native_00221F90(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    return pnh_00221F90_body(ctx);
}

/* ===========================================================================
 * 9. func_00449FC0 -- Renderer draw-list introsort (5-arg live ABI)
 *    Inputs: r3 = list_ea, r4 = count, r5 = depth_in, r6 = size_in,
 *            r7 = comparator OPD pointer (code at OPD+0 must be 0x000B0608).
 *    Calls the Pure-Blood bridge zero-firewall draw-list sort when available;
 *    returns 0 to fall back to the lifted body for any other comparator/error.
 * =========================================================================*/
static inline int ppu_native_00449FC0(ppu_context* ctx) {
#if defined(BLOOD_PPU_SORT) && BLOOD_PPU_SORT == 0
    (void)ctx;
    return 0;
#else
    static int s_blood_ppu_sort = -1;
    if (PNH_UNLIKELY(s_blood_ppu_sort < 0)) {
        const char* e = getenv("BLOOD_PPU_SORT");
        s_blood_ppu_sort = (e && e[0] == '0') ? 0 : 1;
    }
    if (!s_blood_ppu_sort) return 0;
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    if (PNH_UNLIKELY(!vmb)) return 0;
    const uint32_t cmp_opd = (uint32_t)ctx->gpr[7];
    if (PNH_UNLIKELY(cmp_opd == 0u)) return 0;
    if (pnh_ld32(vmb, cmp_opd) != 0x000B0608u) return 0;
    const uint32_t list_ea = (uint32_t)ctx->gpr[3];
    const uint32_t count = (uint32_t)ctx->gpr[4];
    const uint32_t depth_in = (uint32_t)ctx->gpr[5];
    const uint32_t size_in = (uint32_t)ctx->gpr[6];
    if (PNH_UNLIKELY(blood_hybrid_ppu_drawlist_sort(
            vmb, 0x100000000ULL, list_ea, count, depth_in, size_in) == 0))
        return 0;
    return 1;
#endif
}
#endif /* !PNH_NO_CALLBACKS */

#if defined(__clang__) || defined(__GNUC__)
# pragma GCC diagnostic pop
#endif
#if defined(__clang__)
# pragma clang diagnostic pop
#endif

#endif /* PPU_NATIVE_HOT_H */
