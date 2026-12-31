/* v200 SPU_XFK: float ops whose operands are known to come straight from another float op of the same basic block
 * (tools: spu_xfk.py) skip the xfloat operand clamp for those operands. A float-op result is finite unless it
 * overflowed, so the clamp is a no-op for it in every case except an overflow to +-Inf (never seen in the job code;
 * on the SPU the result would saturate). m = bit i set -> clamp operand i (as before). -DSPU_XFK_EXACT clamps all. */
#ifndef SPU_XFK_H
#define SPU_XFK_H
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#  define SPU__XFK_INLINE static inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#  define SPU__XFK_INLINE static __forceinline
#else
#  define SPU__XFK_INLINE static inline
#endif

#if defined(SPU__FSIMD) && SPU__FSIMD && (defined(__SSE2__) || defined(_M_X64))
/* Bitcasts are forced inline through the same width-aware SSE load/store idiom
 * as spu__fld/spu__fst: the compiler folds them into register moves in lifted
 * chains, but unlike a memcpy local it also avoids GCC spilling a u128 GPR
 * pair to the red zone at a float-op boundary. */
SPU__XFK_INLINE __m128 spu__xfk_ld(u128 a)
{
    return _mm_castsi128_ps(_mm_loadu_si128((const __m128i*)&a));
}
SPU__XFK_INLINE u128 spu__xfk_st(__m128 v)
{
    u128 r;
    _mm_storeu_si128((__m128i*)&r, _mm_castps_si128(v));
    return r;
}
#if defined(__SSE4_1__)
SPU__XFK_INLINE __m128 spu__xfk_clamp(__m128 v) { return spu__xfq(v); }
#else
/* Plain SSE2 has no pminud, so spu__xfq branches on g_spu_xfloat around a
 * mask/blend clamp. Do the same clamp as one branchless blend keyed by the
 * flag: identical bits for every input (exponent-255 lanes saturate to
 * +-FLT_MAX when xfloat is on, untouched when off), but no per-operand
 * clamp branch splitting the lifted loop CFG. */
SPU__XFK_INLINE __m128 spu__xfk_clamp(__m128 v)
{
    const __m128i i = _mm_castps_si128(v);
    const __m128i e = _mm_set1_epi32(0x7F800000);
    const __m128i m = _mm_cmpeq_epi32(_mm_and_si128(i, e), e);
    const __m128i cl = _mm_or_si128(_mm_and_si128(i, _mm_set1_epi32((int)0x80000000u)),
                                    _mm_set1_epi32(0x7F7FFFFF));
    const __m128i on = _mm_set1_epi32(-(spu__xfloat_on() != 0));
    const __m128i do_cl = _mm_and_si128(m, on);
    return _mm_castsi128_ps(_mm_or_si128(_mm_and_si128(do_cl, cl),
                                         _mm_andnot_si128(do_cl, i)));
}
#endif

#if defined(SPU_XFK_EXACT)
#  define SPU__XFKC(m, i, v) spu__xfk_clamp(v)
#else
/* Bit test instead of shift+and: one test when m is not a literal, constant-
 * folded to nothing (or a direct clamp) when it is, as in lifted code. */
#  define SPU__XFKC(m, i, v) ((((m) & (1u << (i))) != 0u) ? spu__xfk_clamp(v) : (v))
#endif

#define spu_fa_k(a, b, m)      spu__xfk_st(_mm_add_ps(SPU__XFKC(m, 0, spu__xfk_ld(a)), SPU__XFKC(m, 1, spu__xfk_ld(b))))
#define spu_fs_k(a, b, m)      spu__xfk_st(_mm_sub_ps(SPU__XFKC(m, 0, spu__xfk_ld(a)), SPU__XFKC(m, 1, spu__xfk_ld(b))))
#define spu_fm_k(a, b, m)      spu__xfk_st(_mm_mul_ps(SPU__XFKC(m, 0, spu__xfk_ld(a)), SPU__XFKC(m, 1, spu__xfk_ld(b))))
#if defined(__FMA__)
#define spu_fma_k(a, b, c, m)  spu__xfk_st(_mm_fmadd_ps (SPU__XFKC(m, 0, spu__xfk_ld(a)), SPU__XFKC(m, 1, spu__xfk_ld(b)), SPU__XFKC(m, 2, spu__xfk_ld(c))))
#define spu_fms_k(a, b, c, m)  spu__xfk_st(_mm_fmsub_ps (SPU__XFKC(m, 0, spu__xfk_ld(a)), SPU__XFKC(m, 1, spu__xfk_ld(b)), SPU__XFKC(m, 2, spu__xfk_ld(c))))
#define spu_fnms_k(a, b, c, m) spu__xfk_st(_mm_fnmadd_ps(SPU__XFKC(m, 0, spu__xfk_ld(a)), SPU__XFKC(m, 1, spu__xfk_ld(b)), SPU__XFKC(m, 2, spu__xfk_ld(c))))
#else
/* No hardware FMA: keep the mask semantics in the exact fmaf path instead of
 * clamping every operand through spu_fma/spu_fms/spu_fnms. The bit tests are
 * compile-time constants in lifted code, so unclamped operands cost nothing. */
SPU__XFK_INLINE __m128 spu__xfk_clamp_m(unsigned m, int i, __m128 v)
{
#if defined(SPU_XFK_EXACT)
    (void)m; (void)i;
    return spu__xfk_clamp(v);
#else
    return (((m & (1u << i)) != 0u) ? spu__xfk_clamp(v) : v);
#endif
}
/* SSE2 has no extractps: broadcast a constant lane to lane 0 with pshufd
 * (SSE2, unlike shufps, folds a spilled operand into the shuffle load on GCC
 * instead of emitting a separate movaps; the immediate folds at each site). */
#define SPU__XFK_LANE(v, i) \
    _mm_cvtss_f32(_mm_castsi128_ps( \
        _mm_shuffle_epi32(_mm_castps_si128(v), _MM_SHUFFLE((i), (i), (i), (i)))))
SPU__XFK_INLINE __m128 spu__xfk_pack4(float x0, float x1, float x2, float x3)
{
    const __m128 lo = _mm_unpacklo_ps(_mm_set_ss(x0), _mm_set_ss(x1));
    const __m128 hi = _mm_unpacklo_ps(_mm_set_ss(x2), _mm_set_ss(x3));
    return _mm_movelh_ps(lo, hi);
}
SPU__XFK_INLINE u128 spu__xfk_scalar_fma(u128 a, u128 b, u128 c, unsigned m, int neg_b, int neg_c)
{
    /* Scalar lanes, no stack arrays: the old float[4] buffers made GCC emit a
     * stack-protector canary and a 4-iteration call loop around fmaf, and the
     * u128 round-trip before that spilled each lane individually. Negating the
     * clamped vector flips the sign bit once, matching unary minus per lane. */
    __m128 va = spu__xfk_clamp_m(m, 0, spu__xfk_ld(a));
    __m128 vb = spu__xfk_clamp_m(m, 1, spu__xfk_ld(b));
    __m128 vc = spu__xfk_clamp_m(m, 2, spu__xfk_ld(c));
    const __m128 sign = _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u));
    if (neg_b) vb = _mm_xor_ps(vb, sign);
    if (neg_c) vc = _mm_xor_ps(vc, sign);
    const float r0 = fmaf(SPU__XFK_LANE(va, 0), SPU__XFK_LANE(vb, 0), SPU__XFK_LANE(vc, 0));
    const float r1 = fmaf(SPU__XFK_LANE(va, 1), SPU__XFK_LANE(vb, 1), SPU__XFK_LANE(vc, 1));
    const float r2 = fmaf(SPU__XFK_LANE(va, 2), SPU__XFK_LANE(vb, 2), SPU__XFK_LANE(vc, 2));
    const float r3 = fmaf(SPU__XFK_LANE(va, 3), SPU__XFK_LANE(vb, 3), SPU__XFK_LANE(vc, 3));
    return spu__xfk_st(spu__xfk_pack4(r0, r1, r2, r3));
}
#undef SPU__XFK_LANE
#define spu_fma_k(a, b, c, m)  spu__xfk_scalar_fma((a), (b), (c), (m), 0, 0)
#define spu_fms_k(a, b, c, m)  spu__xfk_scalar_fma((a), (b), (c), (m), 0, 1)
#define spu_fnms_k(a, b, c, m) spu__xfk_scalar_fma((a), (b), (c), (m), 1, 0)
#endif
#elif defined(__aarch64__) && !defined(__AARCH64EB__) && \
      (defined(__ARM_NEON) || defined(__ARM_NEON__))
/* ARM64 NEON path (the context/LS helpers already include arm_neon.h). The
 * clamp is the helper's two integer mins (or runtime limits with
 * SPU_XFLOAT_RUNTIME), exactly like the SSE4.1 path, and the fused forms use
 * NEON's single-rounding FMA in the same operand order as the scalar helpers. */
#include <arm_neon.h>
SPU__XFK_INLINE float32x4_t spu__xfk_nld(u128 a) { float32x4_t v; memcpy(&v, &a, sizeof v); return v; }
SPU__XFK_INLINE u128 spu__xfk_nst(float32x4_t v) { u128 r; memcpy(&r, &v, sizeof r); return r; }
SPU__XFK_INLINE float32x4_t spu__xfk_nclamp(float32x4_t v) { return spu__xfq(v); }
#if defined(SPU_XFK_EXACT)
#  define SPU__XFKC(m, i, v) spu__xfk_nclamp(v)
#else
#  define SPU__XFKC(m, i, v) ((((m) & (1u << (i))) != 0u) ? spu__xfk_nclamp(v) : (v))
#endif
#define spu_fa_k(a, b, m)      spu__xfk_nst(vaddq_f32(SPU__XFKC(m, 0, spu__xfk_nld(a)), SPU__XFKC(m, 1, spu__xfk_nld(b))))
#define spu_fs_k(a, b, m)      spu__xfk_nst(vsubq_f32(SPU__XFKC(m, 0, spu__xfk_nld(a)), SPU__XFKC(m, 1, spu__xfk_nld(b))))
#define spu_fm_k(a, b, m)      spu__xfk_nst(vmulq_f32(SPU__XFKC(m, 0, spu__xfk_nld(a)), SPU__XFKC(m, 1, spu__xfk_nld(b))))
#if defined(__ARM_FEATURE_FMA)
#define spu_fma_k(a, b, c, m)  spu__xfk_nst(vfmaq_f32(SPU__XFKC(m, 2, spu__xfk_nld(c)), SPU__XFKC(m, 0, spu__xfk_nld(a)), SPU__XFKC(m, 1, spu__xfk_nld(b))))
#define spu_fms_k(a, b, c, m)  spu__xfk_nst(vfmaq_f32(vnegq_f32(SPU__XFKC(m, 2, spu__xfk_nld(c))), SPU__XFKC(m, 0, spu__xfk_nld(a)), SPU__XFKC(m, 1, spu__xfk_nld(b))))
#define spu_fnms_k(a, b, c, m) spu__xfk_nst(vfmsq_f32(SPU__XFKC(m, 2, spu__xfk_nld(c)), SPU__XFKC(m, 0, spu__xfk_nld(a)), SPU__XFKC(m, 1, spu__xfk_nld(b))))
#else
#define spu_fma_k(a, b, c, m)  spu_fma(a, b, c)
#define spu_fms_k(a, b, c, m)  spu_fms(a, b, c)
#define spu_fnms_k(a, b, c, m) spu_fnms(a, b, c)
#endif
#else
/* Portable non-SSE fallback: the scalar helpers clamp every operand. */
#define spu_fa_k(a, b, m)      spu_fa(a, b)
#define spu_fs_k(a, b, m)      spu_fs(a, b)
#define spu_fm_k(a, b, m)      spu_fm(a, b)
#define spu_fma_k(a, b, c, m)  spu_fma(a, b, c)
#define spu_fms_k(a, b, c, m)  spu_fms(a, b, c)
#define spu_fnms_k(a, b, c, m) spu_fnms(a, b, c)
#endif
#endif
