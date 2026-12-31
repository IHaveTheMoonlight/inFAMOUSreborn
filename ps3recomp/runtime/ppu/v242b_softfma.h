/* v242B: software fused multiply-add for builds WITHOUT hardware FMA (PORT_CPU_COMPAT, pre-Haswell CPUs).
 * The AVX2 build computes fma/fmaf with one vfmadd (single rounding in the current MXCSR mode, DAZ/FTZ honoured);
 * these give the same bits without the instruction:
 *   v242b_fmaf: float, via double: the product of two floats is exact in double; the sum is formed toward zero
 *               with the inexact flag folded into the last bit (round-to-odd, 53 >= 24 + 2 bits) and then converted
 *               to float in the CALLER's MXCSR mode -> correctly rounded in every mode. In RZ (the SPU threads' mode)
 *               truncation composes, so the plain (float)(p + c) is already exact there (fast path).
 *   v242b_fma:  double, exact integer arithmetic (106-bit product, 128-bit aligned sum with sticky, round-to-odd to
 *               63 bits, then rounded to 53 bits in the MXCSR rounding mode; subnormal / overflow per mode).
 * AArch64 always has hardware FMA: the same API is implemented directly with the FPCR rounding/FZ controls
 * (there is no MXCSR; v242b__getcsr/v242b__setcsr translate between the two register layouts). When the x86
 * build does enable FMA (-mfma / __FMA__), the hardware instruction is used directly as well.
 * Verified bit-for-bit against vfmadd under RN/RZ/RU/RD (+FTZ/DAZ) by tools/v242b_fmatest.c (bench job 980).
 * NaN inputs: a quiet NaN comes back (payload choice may differ from the hardware's operand order). */
#ifndef V242B_SOFTFMA_H
#define V242B_SOFTFMA_H
#include <stdint.h>
#include <string.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#  define V242B_ARM64 1
#else
#  define V242B_ARM64 0
#endif

#if defined(_MSC_VER)
#  include <intrin.h>
#  if V242B_ARM64 && !defined(__clang__)
#    include <arm64intr.h>
#    include <math.h>
#  endif
#endif

#if V242B_ARM64
#  define V242B_HW_FMA 0
#else
#  include <emmintrin.h>
#  include <xmmintrin.h>
#  if defined(__FMA__) && (defined(__GNUC__) || defined(__clang__))
#    include <immintrin.h>
#    define V242B_HW_FMA 1
#  else
#    define V242B_HW_FMA 0
#  endif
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

#if V242B_ARM64
static V242B_ALWAYS_INLINE uint64_t v242b__read_fpcr(void)
{
#  if defined(__GNUC__) || defined(__clang__)
    uint64_t v;
    __asm__ volatile("mrs %0, fpcr" : "=r"(v));
    return v;
#  else
    return (uint64_t)_ReadStatusReg(ARM64_FPCR);
#  endif
}
static V242B_ALWAYS_INLINE void v242b__write_fpcr(uint64_t v)
{
#  if defined(__GNUC__) || defined(__clang__)
    __asm__ volatile("msr fpcr, %0" :: "r"(v));
#  else
    _WriteStatusReg(ARM64_FPCR, (__int64)v);
#  endif
}
static V242B_ALWAYS_INLINE uint64_t v242b__read_fpsr(void)
{
#  if defined(__GNUC__) || defined(__clang__)
    uint64_t v;
    __asm__ volatile("mrs %0, fpsr" : "=r"(v));
    return v;
#  else
    return (uint64_t)_ReadStatusReg(ARM64_FPSR);
#  endif
}
static V242B_ALWAYS_INLINE void v242b__write_fpsr(uint64_t v)
{
#  if defined(__GNUC__) || defined(__clang__)
    __asm__ volatile("msr fpsr, %0" :: "r"(v));
#  else
    _WriteStatusReg(ARM64_FPSR, (__int64)v);
#  endif
}

/* MXCSR <-> FPCR: x86 RC is RN=0, RD=1, RU=2, RZ=3; AArch64 RMode is RN=0, RP=1, RM=2, RZ=3.
 * The two non-RZ directed modes swap their 2-bit codes. FZ in FPCR flushes inputs and outputs
 * (the combined DAZ|FTZ behaviour), so it maps to both bits of the MXCSR view. */
static V242B_ALWAYS_INLINE unsigned v242b__getcsr(void)
{
    const uint64_t fpcr = v242b__read_fpcr();
    const unsigned rm = (unsigned)((fpcr >> 22) & 3u);
    const unsigned rc = ((rm & 1u) << 1) | ((rm >> 1) & 1u);
    unsigned csr = rc << 13;
    if (fpcr & (1ull << 24)) csr |= 0x8000u | 0x0040u;   /* FZ -> FTZ | DAZ */
    const unsigned af = (unsigned)(v242b__read_fpsr() & 0xFFu);
    csr |= (af & 0x01u) ? (1u << 0) : 0u;   /* IOC -> IE */
    csr |= (af & 0x80u) ? (1u << 1) : 0u;   /* IDC -> DE */
    csr |= (af & 0x02u) ? (1u << 2) : 0u;   /* DZC -> ZE */
    csr |= (af & 0x04u) ? (1u << 3) : 0u;   /* OFC -> OE */
    csr |= (af & 0x08u) ? (1u << 4) : 0u;   /* UFC -> UE */
    csr |= (af & 0x10u) ? (1u << 5) : 0u;   /* IXC -> PE */
    return csr;
}
static V242B_ALWAYS_INLINE void v242b__setcsr(unsigned csr)
{
    uint64_t fpcr = v242b__read_fpcr();
    const unsigned rc = (csr >> 13) & 3u;
    const unsigned rm = ((rc & 1u) << 1) | ((rc >> 1) & 1u);
    fpcr = (fpcr & ~(3ull << 22)) | ((uint64_t)rm << 22);
    if (csr & 0x8040u) fpcr |= (1ull << 24); else fpcr &= ~(1ull << 24);
    v242b__write_fpcr(fpcr);
    uint64_t fpsr = v242b__read_fpsr() & ~0x9Full;
    if (csr & (1u << 0)) fpsr |= 0x01u;
    if (csr & (1u << 1)) fpsr |= 0x80u;
    if (csr & (1u << 2)) fpsr |= 0x02u;
    if (csr & (1u << 3)) fpsr |= 0x04u;
    if (csr & (1u << 4)) fpsr |= 0x08u;
    if (csr & (1u << 5)) fpsr |= 0x10u;
    v242b__write_fpsr(fpsr);
}
#else
/* v264: use the compiler intrinsics rather than inline-asm memory operands.
 * GCC's -fstack-protector-strong treats an address-taken local as needing a
 * canary, which put a stack frame and canary check in front of every soft FMA. */
static V242B_ALWAYS_INLINE unsigned v242b__getcsr(void)
{
    return _mm_getcsr();
}

static V242B_ALWAYS_INLINE void v242b__setcsr(unsigned csr)
{
    _mm_setcsr(csr);
}
#endif

#if V242B_ARM64
static V242B_ALWAYS_INLINE float v242b_fmaf(float a, float b, float c)
{
#  if defined(__GNUC__) || defined(__clang__)
    float r;
    __asm__ volatile("fmadd %s0, %s1, %s2, %s3"
                     : "=w"(r) : "w"(a), "w"(b), "w"(c));
    return r;
#  else
    return fmaf(a, b, c);
#  endif
}

static V242B_ALWAYS_INLINE double v242b_fma(double a, double b, double c)
{
#  if defined(__GNUC__) || defined(__clang__)
    double r;
    __asm__ volatile("fmadd %d0, %d1, %d2, %d3"
                     : "=w"(r) : "w"(a), "w"(b), "w"(c));
    return r;
#  else
    return fma(a, b, c);
#  endif
}
#else
#if !V242B_HW_FMA
/* Cold half of the float FMA: exact float-midpoint results in RN (where the
 * fast double add could double-round) and subnormal/underflow results (whose
 * midpoint grid is not aligned to the double mantissa). Uses round-to-odd in
 * double for RN; directed rounding composes, so those modes just use the
 * caller-mode double add. */
static V242B_NOINL float v242b__fmaf_slow(float a, float b, float c)
{
    const unsigned csr = v242b__getcsr();
#  if !defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__))
    /* Tie the FP conversions to the MXCSR read so the compiler cannot hoist
     * them across an intervening _mm_setcsr / v242b__setcsr. */
    __asm__ volatile("" : "+x"(a), "+x"(b), "+x"(c) : "r"(csr));
#  endif
    __m128d p  = _mm_mul_sd(_mm_cvtss_sd(_mm_setzero_pd(), _mm_set_ss(a)),
                            _mm_cvtss_sd(_mm_setzero_pd(), _mm_set_ss(b)));
    __m128d cd = _mm_cvtss_sd(_mm_setzero_pd(), _mm_set_ss(c));
    if ((csr & 0x6000u) != 0u)   /* RD/RU/RZ: directed double rounding composes */
        return _mm_cvtss_f32(_mm_cvtsd_ss(_mm_setzero_ps(), _mm_add_sd(p, cd)));
#  if !defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__))
    const unsigned rzcsr = (csr & ~0x603Fu) | 0x6000u;
    v242b__setcsr(rzcsr);
    __asm__ volatile("" : "+x"(p), "+x"(cd) : "r"(rzcsr) : "memory");
    __m128d s = _mm_add_sd(p, cd);
    __asm__ volatile("" : "+x"(s) :: "memory");
    const unsigned flags = v242b__getcsr();
    v242b__setcsr(csr);
    __asm__ volatile("" : "+x"(s) :: "memory");
    if (flags & 0x20u) s = _mm_castsi128_pd(_mm_or_si128(_mm_castpd_si128(s), _mm_cvtsi32_si128(1)));
    return _mm_cvtss_f32(_mm_cvtsd_ss(_mm_setzero_ps(), s));
#  else
    v242b__setcsr((csr & ~0x603Fu) | 0x6000u);   /* toward zero, flags cleared */
    __m128d s = _mm_add_sd(p, cd);
    V242B_BARRIER(s);
    const unsigned inexact = v242b__getcsr() & 0x20u;
    v242b__setcsr(csr);
    if (inexact) s = _mm_castsi128_pd(_mm_or_si128(_mm_castpd_si128(s), _mm_cvtsi32_si128(1)));
    return _mm_cvtss_f32(_mm_cvtsd_ss(_mm_setzero_ps(), s));
#  endif
}
#endif

static V242B_ALWAYS_INLINE float v242b_fmaf(float a, float b, float c)
{
#if V242B_HW_FMA
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
#else
    /* Double precision has enough headroom (53 >= 2*24 + 2) that a caller-mode
     * double add followed by the float conversion equals the single-rounded FMA
     * except when the double sum lands exactly on a float midpoint (RN only)
     * or in the float-subnormal range, where the midpoint grid shifts. Those
     * rare cases take the outlined exact path above; no MXCSR switch on the
     * common path. Plain scalar arithmetic avoids GCC's movd round-trip through
     * the intrinsic _mm_set_ss/_mm_cvtss_sd pair; the barrier keeps the product
     * and add from being contracted on any target that happens to offer FMA. */
    double prod = (double)a * (double)b;
#if defined(_MSC_VER) || defined(__FMA4__) || defined(__FP_FAST_FMA) || defined(__FP_FAST_FMAF)
    V242B_BARRIER(prod);
#endif
    const double s = prod + (double)c;
    uint64_t bits; memcpy(&bits, &s, sizeof(bits));
    const uint64_t abits = bits & 0x7FFFFFFFFFFFFFFFull;
    /* Subnormal/small or exact float-midpoint double sum: one range test catches
     * exp < 897 (and excludes abits == 0), then the midpoint test only runs on
     * the rare low-mantissa pattern. */
    if (V242B_UNLIKELY((abits - 1ull) < 0x380FFFFFFFFFFFFFull ||
                       ((abits & 0x1FFFFFFFull) == 0x10000000ull &&
                        abits < 0x7FF0000000000000ull)))
        return v242b__fmaf_slow(a, b, c);
    return (float)s;
#endif
}

#if !V242B_HW_FMA
static V242B_ALWAYS_INLINE int v242b__clz64(uint64_t x)
{
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long i;
    _BitScanReverse64(&i, x);
    return 63 - (int)i;
#else
    return __builtin_clzll(x);
#endif
}

/* Final rounding step shared by the normal and subnormal paths. */
static V242B_ALWAYS_INLINE uint64_t v242b__round_inc(unsigned rc, unsigned sign,
                                                     uint64_t rem, uint64_t half, uint64_t q)
{
    if (rc == 0u)   /* RN: nearest, ties to even */
        return (uint64_t)(rem > half || (rem == half && (q & 1u)));
    /* Directed: away from zero only for RD-negative (rc 1) / RU-positive (rc 2);
     * RZ (rc 3) never increments. rc == 2 - sign selects exactly those two. */
    return (uint64_t)(rem != 0u && rc == 2u - sign);
}

/* Cold half of the double FMA: subnormal / underflow (and FTZ) result encoding.
 * Outlined so the hot normal path keeps a small frame and straight fallthrough. */
static V242B_NOINL double v242b__fma_subnormal(uint64_t M, int x, unsigned rc,
                                               unsigned sign, unsigned csr)
{
    int shift = 10 + (-1022 - x);
    uint64_t Q, rem, half;
    if (shift >= 64) { Q = 0; rem = 1; half = 2; /* nonzero, below half */ }
    else { Q = M >> shift; rem = M & ((1ull << shift) - 1); half = 1ull << (shift - 1); }
    Q += v242b__round_inc(rc, sign, rem, half, Q);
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

/* Outlined exact-zero-product / zero-addend cases: one rounding, but rare
 * enough in normal data that keeping them out of the main frame helps. One
 * handler and one combined hot-path test replace two branches. */
static V242B_NOINL double v242b__fma_zero(double a, double b, double c)
{
    uint64_t ua, ub;
    memcpy(&ua, &a, 8); memcpy(&ub, &b, 8);
    const __m128d p = _mm_mul_sd(_mm_set_sd(a), _mm_set_sd(b));
    if (!(ua << 1) || !(ub << 1))
        return _mm_cvtsd_f64(_mm_add_sd(p, _mm_set_sd(c)));
    return _mm_cvtsd_f64(p);
}
#endif

#if V242B_HW_FMA
static V242B_ALWAYS_INLINE double v242b_fma(double a, double b, double c)
{
    return _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)));
}
#else
static V242B_NOINL double v242b_fma(double a, double b, double c)
{
    const unsigned csr = v242b__getcsr();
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
    /* NaN / Inf anywhere: exp 0x7FF is the only value whose +1 sets bit 11,
     * so one OR keeps the three range checks branchless. Outlined handler. */
    if (V242B_UNLIKELY(((ea_f + 1u) | (eb_f + 1u) | (ec_f + 1u)) & 0x800u))
        return v242b__fma_special(a, b, c);
    /* Exact (signed) zero product or zero addend: one rounding, outlined. */
    if (V242B_UNLIKELY(!(ua << 1) || !(ub << 1) || !(uc << 1)))
        return v242b__fma_zero(a, b, c);
    const uint64_t ma = (ua & 0x000FFFFFFFFFFFFFull) | ((uint64_t)(ea_f != 0) << 52);
    const uint64_t mb = (ub & 0x000FFFFFFFFFFFFFull) | ((uint64_t)(eb_f != 0) << 52);
    const uint64_t mc = (uc & 0x000FFFFFFFFFFFFFull) | ((uint64_t)(ec_f != 0) << 52);
    const int ea = (int)ea_f - 1075 + (ea_f == 0);
    const int eb = (int)eb_f - 1075 + (eb_f == 0);
    const int ec = (int)ec_f - 1075 + (ec_f == 0);
    const unsigned sp = (unsigned)((ua ^ ub) >> 63), sc = (unsigned)(uc >> 63);
    const unsigned __int128 prod = (unsigned __int128)ma * mb;
    uint64_t ph = (uint64_t)(prod >> 64), pl = (uint64_t)prod;
    int xp = ea + eb;
    {   /* Top bit of P at 125. Product < 2^106 => ph < 2^42; when ph != 0,
         * the shift is < 64 and needs no 128-bit variable-shift sequence. */
        if (V242B_LIKELY(ph != 0)) {
            const int sh = v242b__clz64(ph) - 2;
            ph = (ph << sh) | (pl >> (64 - sh));
            pl <<= sh;
            xp -= sh;
        } else {
            const int lz = v242b__clz64(pl);
            const int sh = lz + 62;
            if (sh >= 64) { ph = pl << (sh - 64); pl = 0; }
            else          { ph = pl >> (64 - sh); pl <<= sh; }
            xp -= sh;
        }
    }
    /* C = mc << shc with shc = clz64(mc) + 62 >= 73: low 64 bits are always
     * zero, so the alignment is one 64-bit shift (works for subnormal mc too). */
    const int shc = v242b__clz64(mc) + 62;
    const uint64_t ch = mc << (shc - 64);
    const int xc = ec - shc;
    const int dx = xp - xc;
    /* Branchless magnitude order: C's low 64 bits are zero, so when xp == xc
     * P >= C is exactly ph >= ch. Work on the two 64-bit limbs directly so the
     * swap/add stay integer operations without 128-bit compare/shift trees. */
    const unsigned p_ge_c = (unsigned)(dx > 0) |
                            ((unsigned)(dx == 0) & (unsigned)(ph >= ch));
    const uint64_t pmask = (uint64_t)0 - (uint64_t)p_ge_c;
    const uint64_t hx = ph ^ ch;
    const uint64_t lhi = ch ^ (hx & pmask);
    const uint64_t shi = ph ^ (hx & pmask);
    const uint64_t llo = pl & pmask;
    const uint64_t slo = pl & ~pmask;
    const int xl = p_ge_c ? xp : xc;
    const unsigned sign = p_ge_c ? sp : sc;
    const int d = dx < 0 ? -dx : dx;   /* >= 0; d == 0 leaves S unchanged below */
    /* Right-align S in two 64-bit limbs with a sticky bit. The explicit limb
     * paths keep the common d==0/d<64 cases to constant shifts instead of a
     * generic 128-bit variable-shift sequence. */
    uint64_t sslo = slo, sshi = shi;
    if (V242B_UNLIKELY(d >= 127)) {
        sslo = 1; sshi = 0;
    } else if (d != 0) {
        if (d < 64) {
            const unsigned sh = (unsigned)d;
            const uint64_t lost = slo & ((1ull << sh) - 1u);
            sslo = (slo >> sh) | (shi << (64u - sh)) | (uint64_t)(lost != 0);
            sshi = shi >> sh;
        } else {
            const unsigned sh = (unsigned)(d - 64);
            const uint64_t lost = slo | (shi & ((1ull << sh) - 1u));
            sslo = (shi >> sh) | (uint64_t)(lost != 0);
            sshi = 0;
        }
    }
    const uint64_t neglo = (uint64_t)0 - sslo;
    const uint64_t neghi = (uint64_t)0 - sshi - (uint64_t)(sslo != 0);
    const uint64_t same_mask = (uint64_t)0 - (uint64_t)(sp == sc);
    const uint64_t addlo = (sslo & same_mask) | (neglo & ~same_mask);
    const uint64_t addhi = (sshi & same_mask) | (neghi & ~same_mask);
    const uint64_t rlo = llo + addlo;
    const uint64_t rhi = lhi + addhi + (uint64_t)(rlo < llo);
    const unsigned rc = (csr >> 13) & 3u;   /* 0 RN, 1 RD, 2 RU, 3 RZ */
    if (V242B_UNLIKELY(!(rlo | rhi))) return (rc == 1) ? -0.0 : 0.0;   /* exact cancellation */
    /* round-to-odd to a 63-bit significand: value = M * 2^E */
    uint64_t M; int E;
    if (V242B_LIKELY(rhi != 0)) {
        const int sh2 = 65 - v242b__clz64(rhi);   /* t - 62; t = 127 - clz */
        /* sh2 is 2..64; when it is 64 (result top bit 126) the shift is
         * exactly one limb: M = rhi with all of rlo as sticky. */
        if (V242B_UNLIKELY(sh2 == 64)) {
            M = rhi | (uint64_t)(rlo != 0);
        } else {
            const unsigned sh = (unsigned)sh2;
            M = (rhi << (64u - sh)) | (rlo >> sh)
              | (uint64_t)((rlo & ((1ull << sh) - 1u)) != 0);
        }
        E = xl + sh2;
    } else if (rlo >> 63) {                       /* t == 63 */
        M = (rlo >> 1) | (rlo & 1u);
        E = xl + 1;
    } else {
        const int shl = v242b__clz64(rlo) - 1;    /* top bit to position 62 */
        M = rlo << shl;
        E = xl - shl;
    }
    const int x = E + 62;                      /* unbiased exponent of the top bit */
    if (V242B_UNLIKELY(x < -1022))
        return v242b__fma_subnormal(M, x, rc, sign, csr);
    /* Normal result: fixed 10-bit drop, constant shifts. */
    uint64_t Q = M >> 10, rem = M & 0x3FFu;
    const uint64_t half = 0x200u;
    Q += v242b__round_inc(rc, sign, rem, half, Q);
    int xe = x;
    if (V242B_UNLIKELY(Q >> 53)) { Q >>= 1; xe++; }
    uint64_t bits;
    if (V242B_UNLIKELY(xe > 1023)) {   /* overflow */
        const int to_inf = (rc == 0) | (rc == 2u - sign);
        bits = to_inf ? 0x7FF0000000000000ull : 0x7FEFFFFFFFFFFFFFull;
    } else bits = ((uint64_t)(xe + 1022) << 52) + Q;   /* Q carries the hidden bit */
    bits |= (uint64_t)sign << 63;
    double r; memcpy(&r, &bits, 8);
    return r;
}
#endif
#endif
#endif
