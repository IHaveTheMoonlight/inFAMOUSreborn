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

#if defined(SPU__FSIMD) && SPU__FSIMD
/* Bitcasts are forced inline through the same memcpy idiom as spu__fld/spu__fst:
 * the compiler lowers them to register moves, never a stack copy or a call. */
SPU__XFK_INLINE __m128 spu__xfk_ld(u128 a) { __m128 v; memcpy(&v, &a, sizeof v); return v; }
SPU__XFK_INLINE u128   spu__xfk_st(__m128 v) { u128 r; memcpy(&r, &v, sizeof r); return r; }
SPU__XFK_INLINE __m128 spu__xfk_clamp(__m128 v) { return spu__xfq(v); }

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
/* No hardware FMA: fall back to the helpers' exact fmaf path (operands all
 * clamped, which is the architectural SPU behaviour). */
#define spu_fma_k(a, b, c, m)  spu_fma(a, b, c)
#define spu_fms_k(a, b, c, m)  spu_fms(a, b, c)
#define spu_fnms_k(a, b, c, m) spu_fnms(a, b, c)
#endif
#elif defined(__aarch64__) && !defined(__AARCH64EB__) && \
      (defined(__ARM_NEON) || defined(__ARM_NEON__))
/* ARM64 NEON path (the context/LS helpers already include arm_neon.h). The
 * clamp is the same exponent-255 -> max-finite substitution as spu_xf, and
 * the fused forms use NEON's single-rounding FMA in the same operand order
 * as the scalar helpers. */
#include <arm_neon.h>
SPU__XFK_INLINE float32x4_t spu__xfk_nld(u128 a) { float32x4_t v; memcpy(&v, &a, sizeof v); return v; }
SPU__XFK_INLINE u128 spu__xfk_nst(float32x4_t v) { u128 r; memcpy(&r, &v, sizeof r); return r; }
SPU__XFK_INLINE float32x4_t spu__xfk_nclamp(float32x4_t v)
{
    if (!spu__xfloat_on()) return v;
    const uint32x4_t i = vreinterpretq_u32_f32(v);
    const uint32x4_t e = vdupq_n_u32(0x7F800000u);
    const uint32x4_t m = vceqq_u32(vandq_u32(i, e), e);
    const uint32x4_t cl = vorrq_u32(vandq_u32(i, vdupq_n_u32(0x80000000u)),
                                    vdupq_n_u32(0x7F7FFFFFu));
    return vreinterpretq_f32_u32(vbslq_u32(m, cl, i));
}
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
#define spu_fnms_k(a, b, c, m) spu__xfk_nst(vfmaq_f32(SPU__XFKC(m, 2, spu__xfk_nld(c)), SPU__XFKC(m, 0, spu__xfk_nld(a)), vnegq_f32(SPU__XFKC(m, 1, spu__xfk_nld(b)))))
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
