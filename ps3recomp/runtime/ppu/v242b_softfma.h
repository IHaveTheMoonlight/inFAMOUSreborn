/* v242B: software fused multiply-add for builds WITHOUT hardware FMA (PORT_CPU_COMPAT, pre-Haswell CPUs).
 * The AVX2 build computes fma/fmaf with one vfmadd (single rounding in the current MXCSR mode, DAZ/FTZ honoured);
 * these give the same bits without the instruction:
 *   v242b_fmaf: float, via double: the product of two floats is exact in double; the sum is formed toward zero
 *               with the inexact flag folded into the last bit (round-to-odd, 53 >= 24 + 2 bits) and then converted
 *               to float in the CALLER's MXCSR mode -> correctly rounded in every mode. In RZ (the SPU threads' mode)
 *               truncation composes, so the plain (float)(p + c) is already exact there (fast path).
 *   v242b_fma:  double, exact integer arithmetic (106-bit product, 128-bit aligned sum with sticky, round-to-odd to
 *               63 bits, then rounded to 53 bits in the MXCSR rounding mode; subnormal / overflow per mode).
 * Verified bit-for-bit against vfmadd under RN/RZ/RU/RD (+FTZ/DAZ) by tools/v242b_fmatest.c (bench job 980).
 * NaN inputs: a quiet NaN comes back (payload choice may differ from the hardware's operand order). */
#ifndef V242B_SOFTFMA_H
#define V242B_SOFTFMA_H
#include <stdint.h>
#include <string.h>
#include <emmintrin.h>
#include <xmmintrin.h>
#if defined(_MSC_VER)
#  include <intrin.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#  define V242B_NOINL __declspec(noinline)
#  define V242B_ALWAYS_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#  define V242B_NOINL __attribute__((noinline))
#  define V242B_ALWAYS_INLINE inline __attribute__((always_inline))
#else
#  define V242B_NOINL
#  define V242B_ALWAYS_INLINE inline
#endif

#if defined(_MSC_VER)
#  define V242B_BARRIER(x) do { _ReadWriteBarrier(); (void)(x); } while (0)
#elif defined(__GNUC__) || defined(__clang__)
#  define V242B_BARRIER(x) __asm__ volatile("" : "+x"(x))
#else
#  define V242B_BARRIER(x) do { (void)(x); } while (0)
#endif

#if defined(__GNUC__) || defined(__clang__)
#  define V242B_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define V242B_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#  define V242B_LIKELY(x)   (x)
#  define V242B_UNLIKELY(x) (x)
#endif


static V242B_ALWAYS_INLINE unsigned v242b__getcsr(void)
{
#if defined(_MSC_VER)
    return _mm_getcsr();
#else
    unsigned csr;
    __asm__ volatile("stmxcsr %0" : "=m"(csr));
    return csr;
#endif
}

static V242B_ALWAYS_INLINE void v242b__setcsr(unsigned csr)
{
#if defined(_MSC_VER)
    _mm_setcsr(csr);
#else
    __asm__ volatile("ldmxcsr %0" :: "m"(csr));
#endif
}

static V242B_ALWAYS_INLINE float v242b_fmaf(float a, float b, float c)
{
    const unsigned csr = v242b__getcsr();
#if !defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__))
    /* Tie the FP conversions to the MXCSR read so the compiler cannot hoist
     * them across an intervening _mm_setcsr / v242b__setcsr. */
    __asm__ volatile("" : "+x"(a), "+x"(b), "+x"(c) : "r"(csr));
#endif
    /* conversions + product in the caller's mode: DAZ applies to the float inputs; the product is exact */
    const __m128d p  = _mm_mul_sd(_mm_cvtss_sd(_mm_setzero_pd(), _mm_set_ss(a)),
                                  _mm_cvtss_sd(_mm_setzero_pd(), _mm_set_ss(b)));
    const __m128d cd = _mm_cvtss_sd(_mm_setzero_pd(), _mm_set_ss(c));
    if ((csr & 0x6000u) == 0x6000u)   /* RZ: RZ_float(RZ_double(x)) == RZ_float(x) */
        return _mm_cvtss_f32(_mm_cvtsd_ss(_mm_setzero_ps(), _mm_add_sd(p, cd)));
#if !defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__))
    /* Round-to-odd: do the add in RZ as one ordered asm block so the compiler
     * cannot move it across the MXCSR mode switches, then restore the caller's
     * mode in a block that also orders the final conversion after the restore. */
    const unsigned rzcsr = (csr & ~0x603Fu) | 0x6000u;
    unsigned flags;
    __m128d s = p;
    __asm__ volatile("ldmxcsr %2\n\taddsd %3, %0\n\tstmxcsr %1"
                     : "+x"(s), "=m"(flags) : "m"(rzcsr), "x"(cd));
    __asm__ volatile("ldmxcsr %1" : "+x"(s) : "m"(csr));
    if (flags & 0x20u) s = _mm_castsi128_pd(_mm_or_si128(_mm_castpd_si128(s), _mm_cvtsi32_si128(1)));
    /* RD: the RZ add produced +0 for an exact cancellation / opposite-sign zeros;
     * IEEE FMA in RD returns -0 there unless both product and c are +0. */
    if (V242B_UNLIKELY((csr & 0x6000u) == 0x2000u &&
                          _mm_cvtsd_f64(s) == 0.0)) {
        const __m128i sign = _mm_and_si128(
            _mm_or_si128(_mm_castpd_si128(p), _mm_castpd_si128(cd)),
            _mm_set_epi64x(0, (long long)0x8000000000000000ULL));
        s = _mm_castsi128_pd(sign);
    }
    return _mm_cvtss_f32(_mm_cvtsd_ss(_mm_setzero_ps(), s));
#else
    v242b__setcsr((csr & ~0x603Fu) | 0x6000u);   /* toward zero, flags cleared */
    __m128d s = _mm_add_sd(p, cd);
    V242B_BARRIER(s);
    const unsigned inexact = v242b__getcsr() & 0x20u;
    v242b__setcsr(csr);
    if (inexact) s = _mm_castsi128_pd(_mm_or_si128(_mm_castpd_si128(s), _mm_cvtsi32_si128(1)));
    if (V242B_UNLIKELY((csr & 0x6000u) == 0x2000u &&
                          _mm_cvtsd_f64(s) == 0.0)) {
        const __m128i sign = _mm_and_si128(
            _mm_or_si128(_mm_castpd_si128(p), _mm_castpd_si128(cd)),
            _mm_set_epi64x(0, (long long)0x8000000000000000ULL));
        s = _mm_castsi128_pd(sign);
    }
    return _mm_cvtss_f32(_mm_cvtsd_ss(_mm_setzero_ps(), s));
#endif
}

static V242B_ALWAYS_INLINE int v242b__clz64(uint64_t x)
{
    return __builtin_clzll(x);
}

static V242B_ALWAYS_INLINE int v242b__clz128(unsigned __int128 x)
{
    const uint64_t hi = (uint64_t)(x >> 64);
    if (V242B_LIKELY(hi != 0)) return __builtin_clzll(hi);
    return 64 + __builtin_clzll((uint64_t)x);
}

static V242B_NOINL double v242b__fma_special(double a, double b, double c)
{
    /* NaN / Inf anywhere: the plain ops give the IEEE special result (one rounding is
     * never involved) -- except when c is an infinity and a,b are finite: the exact
     * product is finite, so the sum is c even if the rounded product overflows. */
    uint64_t ua, ub, uc;
    memcpy(&ua, &a, 8); memcpy(&ub, &b, 8); memcpy(&uc, &c, 8);
    if (((uc >> 52) & 0x7FFu) == 0x7FFu && !(uc & 0x000FFFFFFFFFFFFFull) &&
        ((ua >> 52) & 0x7FFu) != 0x7FFu && ((ub >> 52) & 0x7FFu) != 0x7FFu)
        return c;
    const __m128d p = _mm_mul_sd(_mm_set_sd(a), _mm_set_sd(b));
    return _mm_cvtsd_f64(_mm_add_sd(p, _mm_set_sd(c)));
}

static V242B_NOINL double v242b_fma(double a, double b, double c)
{
    const unsigned csr = v242b__getcsr();
    const unsigned rc = (csr >> 13) & 3u;   /* 0 RN, 1 RD, 2 RU, 3 RZ */
    uint64_t ua, ub, uc;
    memcpy(&ua, &a, 8); memcpy(&ub, &b, 8); memcpy(&uc, &c, 8);
    if (V242B_UNLIKELY((csr & 0x40u) != 0)) {   /* DAZ: denormal inputs are zeros */
        if (!(ua & 0x7FF0000000000000ull)) ua &= 0x8000000000000000ull;
        if (!(ub & 0x7FF0000000000000ull)) ub &= 0x8000000000000000ull;
        if (!(uc & 0x7FF0000000000000ull)) uc &= 0x8000000000000000ull;
        memcpy(&a, &ua, 8); memcpy(&b, &ub, 8); memcpy(&c, &uc, 8);
    }
    const uint32_t ea_f = (uint32_t)(ua >> 52) & 0x7FFu;
    const uint32_t eb_f = (uint32_t)(ub >> 52) & 0x7FFu;
    const uint32_t ec_f = (uint32_t)(uc >> 52) & 0x7FFu;
    /* NaN / Inf anywhere: outlined so the hot path stays small. */
    if (V242B_UNLIKELY(ea_f == 0x7FFu || eb_f == 0x7FFu || ec_f == 0x7FFu))
        return v242b__fma_special(a, b, c);
    const int a0 = !(ua << 1), b0 = !(ub << 1), c0 = !(uc << 1);
    if (V242B_UNLIKELY(a0 || b0)) {   /* exact (signed) zero product: one rounding */
        const __m128d p = _mm_mul_sd(_mm_set_sd(a), _mm_set_sd(b));
        return _mm_cvtsd_f64(_mm_add_sd(p, _mm_set_sd(c)));
    }
    if (V242B_UNLIKELY(c0))   /* fma(a,b,+-0) = round(a*b) for a nonzero product */
        return _mm_cvtsd_f64(_mm_mul_sd(_mm_set_sd(a), _mm_set_sd(b)));
    /* Normalise subnormals branchlessly: value = m * 2^e. */
    const uint64_t ma = (ua & 0x000FFFFFFFFFFFFFull) | ((uint64_t)(ea_f != 0) << 52);
    const uint64_t mb = (ub & 0x000FFFFFFFFFFFFFull) | ((uint64_t)(eb_f != 0) << 52);
    const uint64_t mc = (uc & 0x000FFFFFFFFFFFFFull) | ((uint64_t)(ec_f != 0) << 52);
    const int ea = (int)ea_f - 1075 + (ea_f == 0);
    const int eb = (int)eb_f - 1075 + (eb_f == 0);
    const int ec = (int)ec_f - 1075 + (ec_f == 0);
    const unsigned sp = (unsigned)((ua ^ ub) >> 63), sc = (unsigned)(uc >> 63);
    unsigned __int128 P = (unsigned __int128)ma * mb;
    int xp = ea + eb, xc = ec;                 /* value = P * 2^xp, C * 2^xc */
    { const int sh = v242b__clz128(P) - 2; P <<= sh; xp -= sh; }   /* top bit at 125 */
    { const int sh = v242b__clz64(mc) + 62;
      const unsigned __int128 C = (unsigned __int128)mc << sh;
      xc -= sh;
      /* Pick the larger magnitude and the signs branchlessly. */
      const unsigned p_ge_c = (unsigned)(xp > xc || (xp == xc && P >= C));
      const unsigned __int128 mask = (unsigned __int128)0 - (unsigned __int128)p_ge_c;
      const unsigned __int128 diff = (P ^ C) & mask;
      const unsigned __int128 L = C ^ diff;
      const unsigned __int128 S = P ^ diff;
      const int xl = p_ge_c ? xp : xc;
      const int xs = p_ge_c ? xc : xp;
      const unsigned sl = p_ge_c ? sp : sc;
      const unsigned ss = p_ge_c ? sc : sp;
      const int d = xl - xs;
      unsigned __int128 Ss = S;
      if (d > 0) {
          if (V242B_UNLIKELY(d >= 127)) Ss = 1;
          else {
              const unsigned __int128 lost = Ss & (((unsigned __int128)1 << d) - 1);
              Ss = (Ss >> d) | (lost ? 1 : 0);
          }
      }
      const unsigned __int128 smask = (unsigned __int128)0 - (unsigned __int128)(sl == ss);
      const unsigned __int128 addS = (Ss & smask) | ((0 - Ss) & ~smask);
      const unsigned __int128 R = L + addS;
      if (V242B_UNLIKELY(!R)) return (rc == 1) ? -0.0 : 0.0;   /* exact cancellation */
      const unsigned sign = sl;
      /* round-to-odd to a 63-bit significand: value = M * 2^E */
      const int t = 127 - v242b__clz128(R);
      uint64_t M; int E;
      if (V242B_LIKELY(t > 62)) {
          const int sh2 = t - 62;
          const unsigned __int128 lost = R & (((unsigned __int128)1 << sh2) - 1);
          M = (uint64_t)(R >> sh2) | (lost ? 1 : 0); E = xl + sh2;
      } else { M = (uint64_t)R << (62 - t); E = xl - (62 - t); }
      const int x = E + 62;                      /* unbiased exponent of the top bit */
      uint64_t Q, rem, half;
      if (V242B_LIKELY(x >= -1022)) {
          /* Normal result: fixed 10-bit drop, constant shifts. */
          Q = M >> 10; rem = M & 0x3FFu; half = 0x200u;
          int up;
          if (rc == 0) up = rem > half || (rem == half && (Q & 1));
          else if (rc == 3) up = 0;
          else up = rem && ((rc == 2) ^ (sign != 0));
          Q += (uint64_t)up;
          int xe = x;
          if (V242B_UNLIKELY(Q >> 53)) { Q >>= 1; xe++; }
          uint64_t bits;
          if (V242B_UNLIKELY(xe > 1023)) {   /* overflow */
              const int to_inf = (rc == 0) || (rc == 2 && !sign) || (rc == 1 && sign);
              bits = to_inf ? 0x7FF0000000000000ull : 0x7FEFFFFFFFFFFFFFull;
          } else bits = ((uint64_t)(xe + 1023) << 52) | (Q & 0xFFFFFFFFFFFFFull);
          bits |= (uint64_t)sign << 63;
          double r; memcpy(&r, &bits, 8);
          return r;
      }
      int shift = 10 + (-1022 - x);
      if (shift >= 64) { Q = 0; rem = 1; half = 2; /* nonzero, below half */ }
      else { Q = M >> shift; rem = M & ((1ull << shift) - 1); half = 1ull << (shift - 1); }
      int up;
      if (rc == 0) up = rem > half || (rem == half && (Q & 1));
      else if (rc == 3) up = 0;
      else up = rem && ((rc == 2) ^ (sign != 0));
      Q += (uint64_t)up;
      if (V242B_UNLIKELY((csr & 0x8000u) != 0)) {
          /* FTZ: flush tiny results to signed zero. Hardware checks tininess
           * on the 53-bit significand normalized at the minimum exponent, so a
           * result that reaches the smallest normal survives only if it also
           * rounds to it on that grid (thresholds 3/4 ulp for RN, 1/2 ulp for
           * RU positive / RD negative; Q == 2^52 can only happen at x == -1023). */
          int keep = 0;
          if (Q >= (1ull << 52)) {
              if (rc == 0) keep = rem >= 0x600u;
              else if ((rc == 2 && !sign) || (rc == 1 && sign)) keep = rem > 0x400u;
          }
          if (!keep) Q = 0;
      }
      uint64_t bits = Q;   /* subnormal; Q == 2^52 encodes the smallest normal */
      bits |= (uint64_t)sign << 63;
      double r; memcpy(&r, &bits, 8);
      return r;
    }
}
#endif
