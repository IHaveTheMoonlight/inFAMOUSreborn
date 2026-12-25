/* ppu_native_hot.h -- Cross-vendor portable native SIMD accelerators for hot
 * pure/self-contained PPU main-thread functions in inFamous (BCES00220).
 *
 * Wave 31: accelerates 4 highest-impact pure/near-leaf kernels identified in
 * live PS3_PROF_MAIN=1 profiling (177.3 FPS -> 200+ FPS push):
 *
 *   1. ppu_native_00369118  -- BSP-tree segment clipper (0.75% main + called by
 *                              func_00369698 -> func_0011F230 -> func_002AF2F8).
 *                              100% pure leaf, 0 calls. Eliminates 8 KB guest
 *                              stack traffic, v241_bs byte-swaps, and vperm
 *                              scalar broadcasts.
 *   2. ppu_native_00337030  -- BVH/KD-tree AABB-vs-plane overlap query (hot
 *                              callee of func_00221F90 [4.57% main] + 13 other
 *                              call sites). 100% pure leaf (func_004CC430 is
 *                              `return;`). Eliminates guest-stack traversal
 *                              spills, vmin/vmax round-trips, and v241_bs.
 *   3. ppu_native_00385700  -- OBB/AABB 4x4 matrix transform (hot callee of
 *                              func_00221F90 [4.57% main] + 36 other call
 *                              sites). 100% pure leaf, 0 calls. Eliminates 18
 *                              v241_bs byte-swaps and v241_sllv per call.
 *   4. ppu_native_002AF2F8  -- Sphere-overlap linked-list scanner (1.10% main).
 *                              Inlines func_002AF1F0, runs sphere culling in
 *                              native SIMD with lazy stack-frame setup, calls
 *                              func_0011F230(ctx) only on surviving hits.
 *
 * Contract:
 *   - Every ppu_native_XXXX(ppu_context* ctx) returns 1 if handled, 0 to fall
 *     back to the lifted body unchanged.
 *   - 100% cross-vendor portable: SSE4.1/AVX2 (VEX-encoded under -mavx2) with
 *     pure scalar IEEE-754 fallback when __SSE4_1__ is absent or
 *     PNH_FORCE_SCALAR is defined.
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

#if defined(__SSE4_1__) && !defined(PNH_FORCE_SCALAR)
#  define PNH_USE_SSE41 1
#  include <immintrin.h>
#else
#  define PNH_USE_SSE41 0
#endif

#if defined(__clang__) || defined(__GNUC__)
#  define PNH_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define PNH_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define PNH_BSWAP16(x)  __builtin_bswap16((uint16_t)(x))
#  define PNH_BSWAP32(x)  __builtin_bswap32((uint32_t)(x))
#  define PNH_BSWAP64(x)  __builtin_bswap64((uint64_t)(x))
#else
#  define PNH_LIKELY(x)   (x)
#  define PNH_UNLIKELY(x) (x)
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
#else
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
static inline pnh_f4 pnh_splat_lane0(pnh_f4 v) { return _mm_shuffle_ps(v, v, 0x00); }
static inline pnh_f4 pnh_splat_lane1(pnh_f4 v) { return _mm_shuffle_ps(v, v, 0x55); }
static inline pnh_f4 pnh_splat_lane2(pnh_f4 v) { return _mm_shuffle_ps(v, v, 0xAA); }
static inline pnh_f4 pnh_splat_lane3(pnh_f4 v) { return _mm_shuffle_ps(v, v, 0xFF); }
static inline float  pnh_lane0(pnh_f4 v) { return _mm_cvtss_f32(v); }
static inline pnh_f4 pnh_set_w(pnh_f4 xyz, pnh_f4 w) {
    return _mm_blend_ps(xyz, w, 0x8);
}
/* Exact match to lifter's v241_vmax / v241_vmin (signed-zero + NaN). */
static inline pnh_f4 pnh_vmax_f4(pnh_f4 a, pnh_f4 b) {
    __m128 r = _mm_blendv_ps(a, b, a);
    r = _mm_blendv_ps(r, b, _mm_cmpgt_ps(b, a));
    r = _mm_blendv_ps(r, a, _mm_cmpgt_ps(a, b));
    r = _mm_blendv_ps(r, _mm_add_ps(b, b), _mm_cmpunord_ps(b, b));
    return _mm_blendv_ps(r, _mm_add_ps(a, a), _mm_cmpunord_ps(a, a));
}
static inline pnh_f4 pnh_vmin_f4(pnh_f4 a, pnh_f4 b) {
    __m128 r = _mm_blendv_ps(b, a, a);
    r = _mm_blendv_ps(r, b, _mm_cmplt_ps(b, a));
    r = _mm_blendv_ps(r, a, _mm_cmplt_ps(a, b));
    r = _mm_blendv_ps(r, _mm_add_ps(b, b), _mm_cmpunord_ps(b, b));
    return _mm_blendv_ps(r, _mm_add_ps(a, a), _mm_cmpunord_ps(a, a));
}
/* Exact match to lifter's ((m.x + m.y) + m.z) lane-0 reduction. */
static inline float pnh_hsum3(pnh_f4 v) {
    __m128 y = _mm_shuffle_ps(v, v, 0x55);
    __m128 z = _mm_shuffle_ps(v, v, 0xAA);
    return _mm_cvtss_f32(_mm_add_ss(_mm_add_ss(v, y), z));
}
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
    uint32_t perm0;
    memcpy(&perm0, vmb + (perm_ea & ~0xFu), 4);
    if (PNH_UNLIKELY(perm0 != 0x13121110u)) return 0;

    const float eps = pnh_ldf32(vmb, toc_ptr - 0x7FECu);
    const double eps_d = (double)eps;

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

    /* Ordered largest-first: 32 bytes (2 entries/cache line) vs 48 bytes before. */
    typedef struct {
#if PNH_USE_SSE41
        __m128i  plane_raw;
#else
        pnh_u128 plane_raw;
#endif
        uint32_t node;
        uint32_t plane_ea;
        float    t_val;
        uint8_t  flag;
    } pnh_bsp_entry;

    pnh_bsp_entry stack[256];
#if PNH_USE_SSE41
    stack[0].plane_raw = zero_i;
#else
    stack[0].plane_raw = zero_u;
#endif
    stack[0].node = 0u;
    stack[0].plane_ea = 0u;
    stack[0].t_val = 1.0f;
    stack[0].flag = 0u;
    uint32_t sp = 0u;

    /* Hoist tree pointers across internal node traversal; reload after leaf writes for aliasing safety. */
    uint32_t planes_base = pnh_ld32(vmb, tree_ea);
    uint32_t nodes_base  = pnh_ld32(vmb, tree_ea + 8u);
    int16_t root_idx = (int16_t)pnh_ld16(vmb, tree_ea + 0x18u);
    pnh_bsp_entry cur;
#if PNH_USE_SSE41
    cur.plane_raw = zero_i;
#else
    cur.plane_raw = zero_u;
#endif
    cur.node = pnh_bsp_node_ea_base(nodes_base, max_node_ea, root_idx);
    cur.plane_ea = 0u;
    cur.t_val = 0.0f;
    cur.flag = 0u;

    uint32_t out_ptr = out_base;
    uint32_t last_out = 0u;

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
                        if (PNH_UNLIKELY(sp + 1u >= 256u)) return 0;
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
                    if (pnh_st_range_ok(last_out, last_out + 0x53u)) {
                        pnh_st_f4_raw(vmb, last_out + 0x10u, p_end);
#if PNH_USE_SSE41
                        pnh_st_i_raw(vmb, last_out + 0x30u, stack[sp].plane_raw);
#else
                        pnh_st_u_raw(vmb, last_out + 0x30u, stack[sp].plane_raw);
#endif
                        pnh_stf32_raw(vmb, last_out + 0x44u, t_end);
                        pnh_st32_raw (vmb, last_out + 0x50u, stack[sp].plane_ea);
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
                    }
                    planes_base = pnh_ld32(vmb, tree_ea);
                    nodes_base  = pnh_ld32(vmb, tree_ea + 8u);
                } else {
                    const int32_t sh = pnh_sraw32(&xer, (int32_t)(out_ptr - out_base), 4);
                    const int32_t count = (int32_t)((uint32_t)sh * inv7);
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
                    }
                    planes_base = pnh_ld32(vmb, tree_ea);
                    nodes_base  = pnh_ld32(vmb, tree_ea + 8u);
                    last_out = out_ptr;
                    out_ptr += 0x70u;
                }
            }

            if (sp == 0u) break;
            cur = stack[sp];
            sp--;
        }
    }

    const int32_t final_sh = pnh_sraw32(&xer, (int32_t)(out_ptr - out_base), 4);
    const int32_t final_count = (int32_t)((uint32_t)final_sh * inv7);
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
    const uint32_t w_const_ea = pnh_ld32(vmb, toc_ptr - 0x7FECu);
    if (PNH_UNLIKELY(!pnh_ld_vx_ok(w_const_ea))) return 0;

    const float eps = pnh_ldf32(vmb, toc_ptr - 0x7FE8u);
    const pnh_f4 w_splat = pnh_splat_f4(pnh_ldf32(vmb, w_const_ea & ~0xFu));
    const pnh_f4 p_lo = pnh_set_w(pnh_ld_f4(vmb, aabb_ea), w_splat);
    const pnh_f4 p_hi = pnh_set_w(pnh_ld_f4(vmb, aabb_ea + 0x10u), w_splat);
    const pnh_f4 zero = pnh_zero_f4();

    uint32_t stack[64];
    uint32_t sp = 0u;
    int32_t result;

    for (;;) {
        if (PNH_UNLIKELY(!pnh_ld_vx_ok(node_ea))) return 0;
        const pnh_f4 plane = pnh_ld_f4(vmb, node_ea);
        const float  pw = pnh_lane0(pnh_splat_lane3(plane));
        const pnh_f4 m_lo = pnh_madd_f4(plane, p_lo, zero);
        const pnh_f4 m_hi = pnh_madd_f4(plane, p_hi, zero);
#if PNH_USE_SSE41
        /* Ordered fast path: for non-NaN lanes, _mm_max_ps/_mm_min_ps match pnh_vmax/vmin up to
         * +/-0.0 sign, which is invisible to hsum3-pw and >/< compares. Any NaN in lanes 0..2
         * makes both d_min and d_max NaN (both compares false -> straddle branch). */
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
            if (left != 0u) {
                if (PNH_UNLIKELY(sp >= 64u)) return 0;
                stack[sp++] = left;
            }
            if (right == 0u) { result = 1; break; }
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

    const uint32_t toc_ptr = pnh_ld32(vmb, (uint32_t)ctx->gpr[2] - 0x7A00u);
    uint32_t half_ea, one_ea;
    if (PNH_LIKELY(toc_ptr >= 0x7DC0u && toc_ptr < 0xE0000000u)) {
        const uint64_t ho = pnh_ld64(vmb, toc_ptr - 0x7DBCu);
        half_ea = (uint32_t)(ho >> 32);
        one_ea  = (uint32_t)ho;
    } else {
        one_ea  = pnh_ld32(vmb, toc_ptr - 0x7DB8u);
        half_ea = pnh_ld32(vmb, toc_ptr - 0x7DBCu);
    }
    if (PNH_UNLIKELY(!pnh_ld_vx_ok(aabb_ea) || !pnh_ld_vx_ok(aabb_ea + 0x10u) ||
                     !pnh_ld_vx_ok(mat_ea)  || !pnh_ld_vx_ok(mat_ea + 0x10u)  ||
                     !pnh_ld_vx_ok(mat_ea + 0x20u) || !pnh_ld_vx_ok(mat_ea + 0x30u) ||
                     !pnh_ld_vx_ok(one_ea)  || !pnh_ld_vx_ok(half_ea))) return 0;

    const pnh_f4 zero   = pnh_zero_f4();
    const pnh_f4 one_s  = pnh_splat_lane0(pnh_ld_f4(vmb, one_ea));
    const pnh_f4 half_s = pnh_splat_lane0(pnh_ld_f4(vmb, half_ea));

    const pnh_f4 a_min  = pnh_ld_f4(vmb, aabb_ea);
    const pnh_f4 a_max  = pnh_ld_f4(vmb, aabb_ea + 0x10u);
    const pnh_f4 m0     = pnh_ld_f4(vmb, mat_ea);
    const pnh_f4 m1     = pnh_ld_f4(vmb, mat_ea + 0x10u);
    const pnh_f4 m2     = pnh_ld_f4(vmb, mat_ea + 0x20u);
    const pnh_f4 m3     = pnh_ld_f4(vmb, mat_ea + 0x30u);

    const pnh_f4 m0_abs = pnh_abs_f4(m0);
    const pnh_f4 m1_abs = pnh_abs_f4(m1);
    const pnh_f4 m2_abs = pnh_abs_f4(m2);

    const pnh_f4 min_1  = pnh_set_w(a_min, one_s);
    const pnh_f4 max_1  = pnh_set_w(a_max, one_s);
    const pnh_f4 center = pnh_madd_f4(pnh_add_f4(min_1, max_1), half_s, zero);
    const pnh_f4 extent = pnh_sub_f4(a_max, center);

    pnh_f4 c_out = pnh_madd_f4(m0, pnh_splat_lane0(center), zero);
    c_out = pnh_madd_f4(m1, pnh_splat_lane1(center), c_out);
    c_out = pnh_madd_f4(m2, pnh_splat_lane2(center), c_out);
    c_out = pnh_add_f4(c_out, m3);

    const pnh_f4 e0 = pnh_madd_f4(pnh_splat_lane0(extent), m0_abs, zero);
    const pnh_f4 e1 = pnh_madd_f4(pnh_splat_lane1(extent), m1_abs, zero);
    const pnh_f4 e2 = pnh_madd_f4(pnh_splat_lane2(extent), m2_abs, zero);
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
 *    loop in native SIMD with zero guest stack traffic on the 0-hit fast path,
 *    and lazily builds the exact -0x100 PPC stack frame before invoking
 *    func_0011F230(ctx) on surviving hits.
 *    (Define PNH_NO_CALLBACKS to omit when testing pure leaves standalone.)
 * =========================================================================*/
#if !defined(PNH_NO_CALLBACKS)
static inline int ppu_native_002AF2F8(ppu_context* ctx) {
    if (PNH_UNLIKELY(!pnh_gate_ok())) return 0;
    uint8_t* const vmb = vm_base;
    const uint64_t orig_r1 = ctx->gpr[1];
    const uint32_t orig_r2 = (uint32_t)ctx->gpr[2];
    const uint32_t orig_r3 = (uint32_t)ctx->gpr[3];
    const uint32_t orig_r4 = (uint32_t)ctx->gpr[4];

    const uint32_t vr28_ea = pnh_ld32(vmb, orig_r3 + 0xF8u) + 0x70u;
    const uint32_t qs_ea   = pnh_ld32(vmb, orig_r3 + 0x148u) + 0x20u;
    if (PNH_UNLIKELY(!pnh_ld_vx_ok(vr28_ea) || !pnh_ld_vx_ok(qs_ea))) return 0;

#if PNH_USE_SSE41
    const __m128i zero_i = _mm_setzero_si128();
    __m128i qs_i   = pnh_ldvx_raw_i(vmb, qs_ea);
    pnh_f4  q_sph  = pnh_i_to_f4(qs_i);
    __m128i vr28_i = zero_i;
    __m128i sav_v28 = zero_i, sav_v29 = zero_i, sav_v30 = zero_i, sav_v31 = zero_i;
#else
    pnh_u128 qs_u  = pnh_ldvx_raw_u(vmb, qs_ea);
    pnh_f4   q_sph = pnh_u128_to_f4(qs_u);
    pnh_u128 vr28_u = { {0} };
    pnh_u128 sav_v28 = { {0} }, sav_v29 = { {0} }, sav_v30 = { {0} }, sav_v31 = { {0} };
#endif
    const pnh_f4 zero = pnh_zero_f4();
    float  q_rad_s = pnh_lane0(pnh_splat_lane3(q_sph));
    pnh_f4 q_rad   = zero;

    /* Lazy-initialized on the first surviving hit so 0-hit calls skip 12+ loads. */
    uint64_t orig_lr = 0u;
    uint64_t sav_r26 = 0u, sav_r27 = 0u, sav_r28 = 0u, sav_r29 = 0u, sav_r30 = 0u, sav_r31 = 0u;
    uint32_t r30_toc = 0u, r27_const = 0u, r28_base = 0u;

    uint32_t cur = pnh_ld32(vmb, orig_r4 + 0x80u);
    uint32_t cr  = ctx->cr;
    int frame_pushed = 0;

    while (cur != 0u) {
        if (PNH_UNLIKELY(!pnh_ld_vx_ok(cur + 0x80u))) {
            if (!frame_pushed) return 0;
        }
        uint32_t next_ea = pnh_ld32(vmb, cur + 0x94u);
#if PNH_USE_SSE41
        if (PNH_LIKELY(next_ea != 0u && next_ea < 0xE0000000u))
            _mm_prefetch((const char*)(vmb + next_ea + 0x80u), _MM_HINT_T0);
#endif
        const pnh_f4 cand = pnh_ld_f4(vmb, cur + 0x80u);
        const pnh_f4 diff = pnh_sub_f4(q_sph, cand);
        const pnh_f4 d2v  = pnh_madd_f4(diff, diff, zero);
        const float rsum_s   = q_rad_s + pnh_lane0(pnh_splat_lane3(cand));
        const float r_sum_sq = rsum_s * rsum_s + 0.0f;
        const float dist_sq  = pnh_hsum3(d2v);

        if (r_sum_sq > dist_sq) {
            const uint32_t obj_ea = pnh_ld32(vmb, cur + 0xA0u);
            const uint32_t flags  = pnh_ld32(vmb, obj_ea + 0x60u) & 1u;
            if (flags != 0u) {
                if (!frame_pushed) {
                    orig_lr = ctx->lr;
                    sav_r26 = ctx->gpr[26];
                    sav_r27 = ctx->gpr[27];
                    sav_r28 = ctx->gpr[28];
                    sav_r29 = ctx->gpr[29];
                    sav_r30 = ctx->gpr[30];
                    sav_r31 = ctx->gpr[31];
                    r30_toc   = pnh_ld32(vmb, orig_r2 - 0x7BC4u);
                    r27_const = pnh_ld32(vmb, r30_toc - 0x7FCCu);
                    r28_base  = orig_r3 + 0x360u;
                    q_rad     = pnh_splat_f4(q_rad_s);
#if PNH_USE_SSE41
                    sav_v28 = _mm_loadu_si128((const __m128i*)ctx->vr[28].b);
                    sav_v29 = _mm_loadu_si128((const __m128i*)ctx->vr[29].b);
                    sav_v30 = _mm_loadu_si128((const __m128i*)ctx->vr[30].b);
                    sav_v31 = _mm_loadu_si128((const __m128i*)ctx->vr[31].b);
                    vr28_i  = pnh_ldvx_raw_i(vmb, vr28_ea);
#else
                    memcpy(sav_v28.b, ctx->vr[28].b, 16);
                    memcpy(sav_v29.b, ctx->vr[29].b, 16);
                    memcpy(sav_v30.b, ctx->vr[30].b, 16);
                    memcpy(sav_v31.b, ctx->vr[31].b, 16);
                    vr28_u = pnh_ldvx_raw_u(vmb, vr28_ea);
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
                    frame_pushed = 1;
                }
                const uint32_t f32 = (uint32_t)ctx->gpr[1];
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
                const pnh_f4 v0_f = pnh_splat_f4(dist_sq);
                const __m128i v0_i = pnh_f4_to_i(v0_f);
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
                _mm_storeu_si128((__m128i*)ctx->vr[31].b, qs_i);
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
                memcpy(ctx->vr[31].b, qs_u.b, 16);
#endif
                ctx->lr = 0x002AF40Cu;
                func_0011F230(ctx);

                r27_const = (uint32_t)ctx->gpr[27];
                r28_base  = (uint32_t)ctx->gpr[28];
                cr = ctx->cr;
#if PNH_USE_SSE41
                vr28_i  = _mm_loadu_si128((const __m128i*)ctx->vr[28].b);
                qs_i    = _mm_loadu_si128((const __m128i*)ctx->vr[31].b);
                q_sph   = pnh_i_to_f4(qs_i);
                q_rad   = pnh_i_to_f4(_mm_loadu_si128((const __m128i*)ctx->vr[30].b));
                q_rad_s = pnh_lane0(q_rad);
#else
                memcpy(vr28_u.b, ctx->vr[28].b, 16);
                memcpy(qs_u.b, ctx->vr[31].b, 16);
                q_sph = pnh_u128_to_f4(qs_u);
                pnh_u128 qr2_u; memcpy(qr2_u.b, ctx->vr[30].b, 16);
                q_rad   = pnh_u128_to_f4(qr2_u);
                q_rad_s = pnh_lane0(q_rad);
#endif
                /* Re-read next pointer from *(r31) in case callback mutated list. */
                next_ea = pnh_ld32(vmb, (uint32_t)ctx->gpr[31]);
            } else {
                cr = (cr & ~0xFFu) | (8u << 4) | 2u;
            }
        } else {
            cr = (cr & ~0xF0u) | (2u << 4);
        }
        cur = next_ea;
    }

    if (frame_pushed) {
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
    } else {
        ctx->gpr[3] = (uint64_t)orig_r3;
#if PNH_USE_SSE41
        _mm_storeu_si128((__m128i*)ctx->vr[2].b, pnh_ldvx_raw_i(vmb, vr28_ea));
#else
        pnh_u128 v2_u = pnh_ldvx_raw_u(vmb, vr28_ea);
        memcpy(ctx->vr[2].b, v2_u.b, 16);
#endif
    }
    ctx->gpr[9]  = 0u;
    ctx->gpr[11] = 0u;
    ctx->cr = (cr & ~0xFu) | 2u;
    return 1;
}
#endif /* !PNH_NO_CALLBACKS */

#endif /* PPU_NATIVE_HOT_H */
