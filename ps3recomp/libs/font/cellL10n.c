/*
 * ps3recomp - cellL10n HLE implementation
 *
 * Character encoding conversion using hand-rolled UTF codecs.
 * Covers the common UTF-8/16/32 conversions that PS3 games rely on.
 * Exotic encodings (Shift-JIS, EUC-JP, GB18030) return NOT_SUPPORTED
 * unless a future CJK table is added.
 */

#include "cellL10n.h"
#include <stdio.h>
#include <stdlib.h>   /* getenv -- cached one-time below */
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#  define L10N_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define L10N_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define L10N_NOINLINE    __attribute__((noinline, cold))
#  define L10N_OUTLINE     __attribute__((noinline))
#  define L10N_ALWAYS_INLINE inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#  define L10N_LIKELY(x)   (x)
#  define L10N_UNLIKELY(x) (x)
#  define L10N_NOINLINE    __declspec(noinline)
#  define L10N_OUTLINE     __declspec(noinline)
#  define L10N_ALWAYS_INLINE __forceinline
#else
#  define L10N_LIKELY(x)   (x)
#  define L10N_UNLIKELY(x) (x)
#  define L10N_NOINLINE
#  define L10N_OUTLINE
#  define L10N_ALWAYS_INLINE inline
#endif

/* Portable SIMD guards for ASCII-span scanning and widening/narrowing copies.
 * AVX2 is strictly gated by __AVX2__, SSE2 by the x86 baseline, NEON by an
 * ARM64 target; SWAR/scalar tails cover every other host. */
#if defined(_M_X64) || defined(__x86_64__) || defined(__SSE2__) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#  define L10N_HAS_SSE2 1
#  include <emmintrin.h>
#else
#  define L10N_HAS_SSE2 0
#endif
#if (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX2__)
#  include <immintrin.h>
#  define L10N_HAS_AVX2 1
#else
#  define L10N_HAS_AVX2 0
#endif
#if (defined(_M_X64) || defined(__x86_64__)) && (defined(__AVX2__) || defined(__SSE4_1__))
#  include <immintrin.h>
#  define L10N_HAS_SSE4_1 1
#else
#  define L10N_HAS_SSE4_1 0
#endif
#if defined(_M_ARM64) || (defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__)))
#  if !defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#    define L10N_HAS_NEON 1
#    include <arm_neon.h>
#  endif
#endif
#ifndef L10N_HAS_NEON
#  define L10N_HAS_NEON 0
#endif

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables the diagnostics.
 * The getenv probe lives in a cold helper so hot conversion paths only pay
 * one relaxed load and a predicted-not-taken branch. */
static int s_l10n_verbose = -1;
static L10N_NOINLINE int l10n_trace_probe(void)
{
    const char* e = getenv("PS3_VERBOSE");
    int v = (e && e[0] && e[0] != '0') ? 1 : 0;
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&s_l10n_verbose, v, __ATOMIC_RELAXED);
#else
    s_l10n_verbose = v;
#endif
    return v;
}

static inline int l10n_trace_on(void)
{
#if defined(__GNUC__) || defined(__clang__)
    int v = __atomic_load_n(&s_l10n_verbose, __ATOMIC_RELAXED);
    if (L10N_UNLIKELY(v < 0))
        v = l10n_trace_probe();
    return v;
#else
    int v = s_l10n_verbose;
    if (L10N_UNLIKELY(v < 0))
        v = l10n_trace_probe();
    return v;
#endif
}

/* Cold trace helpers keep printf formatting out of the conversion paths. */
static L10N_NOINLINE void l10n_trace_unsupported_converter(u32 src, u32 dst)
{
    printf("[cellL10n] get_converter: unsupported %u -> %u\n", src, dst);
}

static L10N_NOINLINE void l10n_trace_unsupported_convert(u32 src, u32 dst)
{
    printf("[cellL10n] convert: unsupported %u -> %u\n", src, dst);
}

#if L10N_HAS_AVX2 || L10N_HAS_SSE4_1 || L10N_HAS_SSE2
/* x is always nonzero at every call site (it comes from a SIMD movemask). */
static inline u32 l10n_ctz32(u32 x)
{
#if defined(__GNUC__) || defined(__clang__)
    return (u32)__builtin_ctz(x);
#else
    u32 n = 0;
    while ((x & 1u) == 0u) { x >>= 1; n++; }
    return n;
#endif
}
#endif

/* ---------------------------------------------------------------------------
 * Internal UTF helpers
 * -----------------------------------------------------------------------*/

/* Decode one UTF-8 codepoint. Returns bytes consumed, 0 on error. */
static L10N_ALWAYS_INLINE int decode_utf8(const u8* s, u32 len, u32* cp)
{
    if (len == 0) return 0;

    u8 b = s[0];
    if (b < 0x80) {
        *cp = b;
        return 1;
    } else if ((b & 0xE0) == 0xC0) {
        if (len < 2 || (s[1] & 0xC0) != 0x80) return 0;
        *cp = ((u32)(b & 0x1F) << 6) | (s[1] & 0x3F);
        if (*cp < 0x80) return 0; /* overlong */
        return 2;
    } else if ((b & 0xF0) == 0xE0) {
        if (len < 3 || (s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80) return 0;
        *cp = ((u32)(b & 0x0F) << 12) | ((u32)(s[1] & 0x3F) << 6) | (s[2] & 0x3F);
        if (*cp < 0x800) return 0;
        if (*cp >= 0xD800 && *cp <= 0xDFFF) return 0; /* surrogate */
        return 3;
    } else if ((b & 0xF8) == 0xF0) {
        if (len < 4 || (s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80 || (s[3] & 0xC0) != 0x80)
            return 0;
        *cp = ((u32)(b & 0x07) << 18) | ((u32)(s[1] & 0x3F) << 12)
            | ((u32)(s[2] & 0x3F) << 6) | (s[3] & 0x3F);
        if (*cp < 0x10000 || *cp > 0x10FFFF) return 0;
        return 4;
    }
    return 0;
}

/* Encode one codepoint to UTF-8. Returns bytes written. */
static L10N_ALWAYS_INLINE int encode_utf8(u32 cp, u8* out, u32 max)
{
    if (cp < 0x80) {
        if (max < 1) return 0;
        out[0] = (u8)cp;
        return 1;
    } else if (cp < 0x800) {
        if (max < 2) return 0;
        out[0] = 0xC0 | (u8)(cp >> 6);
        out[1] = 0x80 | (u8)(cp & 0x3F);
        return 2;
    } else if (cp < 0x10000) {
        if (max < 3) return 0;
        if (cp >= 0xD800 && cp <= 0xDFFF) return 0;
        out[0] = 0xE0 | (u8)(cp >> 12);
        out[1] = 0x80 | (u8)((cp >> 6) & 0x3F);
        out[2] = 0x80 | (u8)(cp & 0x3F);
        return 3;
    } else if (cp <= 0x10FFFF) {
        if (max < 4) return 0;
        out[0] = 0xF0 | (u8)(cp >> 18);
        out[1] = 0x80 | (u8)((cp >> 12) & 0x3F);
        out[2] = 0x80 | (u8)((cp >> 6) & 0x3F);
        out[3] = 0x80 | (u8)(cp & 0x3F);
        return 4;
    }
    return 0;
}

/* Decode one UTF-16 codepoint (handles surrogates). Returns u16s consumed. */
static L10N_ALWAYS_INLINE int decode_utf16(const u16* s, u32 len, u32* cp)
{
    if (len == 0) return 0;

    u16 w = s[0];
    if (w >= 0xD800 && w <= 0xDBFF) {
        /* High surrogate */
        if (len < 2) return 0;
        u16 lo = s[1];
        if (lo < 0xDC00 || lo > 0xDFFF) return 0;
        *cp = 0x10000 + ((u32)(w - 0xD800) << 10) + (lo - 0xDC00);
        return 2;
    } else if (w >= 0xDC00 && w <= 0xDFFF) {
        return 0; /* lone low surrogate */
    }
    *cp = w;
    return 1;
}

/* Encode one codepoint to UTF-16. Returns u16s written. */
static L10N_ALWAYS_INLINE int encode_utf16(u32 cp, u16* out, u32 max)
{
    if (cp < 0x10000) {
        if (cp >= 0xD800 && cp <= 0xDFFF) return 0;
        if (max < 1) return 0;
        out[0] = (u16)cp;
        return 1;
    } else if (cp <= 0x10FFFF) {
        if (max < 2) return 0;
        cp -= 0x10000;
        out[0] = 0xD800 + (u16)(cp >> 10);
        out[1] = 0xDC00 + (u16)(cp & 0x3FF);
        return 2;
    }
    return 0;
}

/* ---------------------------------------------------------------------------
 * Portable ASCII-span helpers (AVX2 / SSE2 / NEON / SWAR / scalar)
 *
 * Each span helper returns the number of leading values < 0x80 within
 * limit units, never reading past s[limit - 1].  The copy helpers then
 * convert only values already proven to be ASCII.
 * -----------------------------------------------------------------------*/

static L10N_ALWAYS_INLINE u32 l10n_ascii_span_u8(const u8* s, u32 limit)
{
    u32 i = 0;
#if L10N_HAS_AVX2
    const __m256i sign256 = _mm256_set1_epi8((char)0x80);
    const __m128i sign128 = _mm_set1_epi8((char)0x80);
    for (; i + 64u <= limit; i += 64u) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(const void*)(s + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(const void*)(s + i + 32u));
        if (!_mm256_testz_si256(_mm256_or_si256(a, b), sign256)) {
            u32 ma = (u32)_mm256_movemask_epi8(a);
            if (ma) return i + l10n_ctz32(ma);
            return i + 32u + l10n_ctz32((u32)_mm256_movemask_epi8(b));
        }
    }
    for (; i + 32u <= limit; i += 32u) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(const void*)(s + i));
        if (!_mm256_testz_si256(v, sign256))
            return i + l10n_ctz32((u32)_mm256_movemask_epi8(v));
    }
    if (i + 16u <= limit) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(s + i));
        if (!_mm_testz_si128(v, sign128))
            return i + l10n_ctz32((u32)_mm_movemask_epi8(v));
        i += 16u;
    }
#elif L10N_HAS_SSE4_1
    const __m128i sign128 = _mm_set1_epi8((char)0x80);
    for (; i + 64u <= limit; i += 64u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(s + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(s + i + 16u));
        __m128i c = _mm_loadu_si128((const __m128i*)(const void*)(s + i + 32u));
        __m128i d = _mm_loadu_si128((const __m128i*)(const void*)(s + i + 48u));
        if (!_mm_testz_si128(_mm_or_si128(_mm_or_si128(a, b),
                                          _mm_or_si128(c, d)), sign128))
            break;
    }
    for (; i + 32u <= limit; i += 32u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(s + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(s + i + 16u));
        if (!_mm_testz_si128(_mm_or_si128(a, b), sign128)) {
            u32 ma = (u32)_mm_movemask_epi8(a);
            if (ma) return i + l10n_ctz32(ma);
            return i + 16u + l10n_ctz32((u32)_mm_movemask_epi8(b));
        }
    }
    for (; i + 16u <= limit; i += 16u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(s + i));
        if (!_mm_testz_si128(v, sign128))
            return i + l10n_ctz32((u32)_mm_movemask_epi8(v));
    }
#elif L10N_HAS_SSE2
    for (; i + 64u <= limit; i += 64u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(s + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(s + i + 16u));
        __m128i c = _mm_loadu_si128((const __m128i*)(const void*)(s + i + 32u));
        __m128i d = _mm_loadu_si128((const __m128i*)(const void*)(s + i + 48u));
        if (_mm_movemask_epi8(_mm_or_si128(_mm_or_si128(a, b),
                                           _mm_or_si128(c, d))) != 0)
            break;
    }
    for (; i + 32u <= limit; i += 32u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(s + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(s + i + 16u));
        if (_mm_movemask_epi8(_mm_or_si128(a, b)) != 0) {
            u32 ma = (u32)_mm_movemask_epi8(a);
            if (ma) return i + l10n_ctz32(ma);
            return i + 16u + l10n_ctz32((u32)_mm_movemask_epi8(b));
        }
    }
    for (; i + 16u <= limit; i += 16u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(s + i));
        u32 m = (u32)_mm_movemask_epi8(v);
        if (m) return i + l10n_ctz32(m);
    }
#endif
#if L10N_HAS_NEON
    for (; i + 32u <= limit; i += 32u) {
        uint8x16_t a = vld1q_u8(s + i);
        uint8x16_t b = vld1q_u8(s + i + 16u);
        if (vmaxvq_u8(vmaxq_u8(a, b)) >= 0x80u) {
            while (s[i] < 0x80u) i++;
            return i;
        }
    }
    for (; i + 16u <= limit; i += 16u) {
        uint8x16_t v = vld1q_u8(s + i);
        if (vmaxvq_u8(v) >= 0x80u) {
            while (s[i] < 0x80u) i++;
            return i;
        }
    }
#endif
    for (; i + 8u <= limit; i += 8u) {
        u64 w;
        memcpy(&w, s + i, sizeof(w));
        if (w & 0x8080808080808080ULL) {
            while (s[i] < 0x80u) i++;
            return i;
        }
    }
    while (i < limit && s[i] < 0x80u) i++;
    return i;
}

static L10N_ALWAYS_INLINE u32 l10n_ascii_span_u16(const u16* s, u32 limit)
{
    u32 i = 0;
#if L10N_HAS_AVX2
    const __m256i mask256 = _mm256_set1_epi16((short)0xFF80);
    const __m256i zero256 = _mm256_setzero_si256();
    const __m128i mask128_41 = _mm_set1_epi16((short)0xFF80);
    const __m128i zero128 = _mm_setzero_si128();
    for (; i + 32u <= limit; i += 32u) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(const void*)(s + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(const void*)(s + i + 16u));
        if (!_mm256_testz_si256(_mm256_or_si256(a, b), mask256)) {
            __m256i eqa = _mm256_cmpeq_epi16(_mm256_and_si256(a, mask256), zero256);
            u32 ma = ~((u32)_mm256_movemask_epi8(eqa));
            if (ma) return i + (l10n_ctz32(ma) >> 1);
            __m256i eqb = _mm256_cmpeq_epi16(_mm256_and_si256(b, mask256), zero256);
            u32 mb = ~((u32)_mm256_movemask_epi8(eqb));
            return i + 16u + (l10n_ctz32(mb) >> 1);
        }
    }
    for (; i + 16u <= limit; i += 16u) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(const void*)(s + i));
        if (!_mm256_testz_si256(v, mask256)) {
            __m256i eq = _mm256_cmpeq_epi16(_mm256_and_si256(v, mask256), zero256);
            u32 m = ~((u32)_mm256_movemask_epi8(eq));
            return i + (l10n_ctz32(m) >> 1);
        }
    }
    if (i + 8u <= limit) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(s + i));
        if (!_mm_testz_si128(v, mask128_41)) {
            __m128i eq = _mm_cmpeq_epi16(_mm_and_si128(v, mask128_41), zero128);
            u32 m = (~(u32)_mm_movemask_epi8(eq)) & 0xFFFFu;
            return i + (l10n_ctz32(m) >> 1);
        }
        i += 8u;
    }
#elif L10N_HAS_SSE4_1
    const __m128i mask128_41 = _mm_set1_epi16((short)0xFF80);
    const __m128i zero128 = _mm_setzero_si128();
    for (; i + 32u <= limit; i += 32u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(s + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(s + i + 8u));
        __m128i c = _mm_loadu_si128((const __m128i*)(const void*)(s + i + 16u));
        __m128i d = _mm_loadu_si128((const __m128i*)(const void*)(s + i + 24u));
        if (!_mm_testz_si128(_mm_or_si128(_mm_or_si128(a, b),
                                          _mm_or_si128(c, d)), mask128_41))
            break;
    }
    for (; i + 16u <= limit; i += 16u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(s + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(s + i + 8u));
        if (!_mm_testz_si128(_mm_or_si128(a, b), mask128_41)) {
            __m128i eqa = _mm_cmpeq_epi16(_mm_and_si128(a, mask128_41), zero128);
            u32 ma = (~(u32)_mm_movemask_epi8(eqa)) & 0xFFFFu;
            if (ma) return i + (l10n_ctz32(ma) >> 1);
            __m128i eqb = _mm_cmpeq_epi16(_mm_and_si128(b, mask128_41), zero128);
            u32 mb = (~(u32)_mm_movemask_epi8(eqb)) & 0xFFFFu;
            return i + 8u + (l10n_ctz32(mb) >> 1);
        }
    }
    for (; i + 8u <= limit; i += 8u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(s + i));
        if (!_mm_testz_si128(v, mask128_41)) {
            __m128i eq = _mm_cmpeq_epi16(_mm_and_si128(v, mask128_41), zero128);
            u32 m = (~(u32)_mm_movemask_epi8(eq)) & 0xFFFFu;
            return i + (l10n_ctz32(m) >> 1);
        }
    }
#elif L10N_HAS_SSE2
    const __m128i mask128 = _mm_set1_epi16((short)0xFF80);
    const __m128i zero128 = _mm_setzero_si128();
    for (; i + 32u <= limit; i += 32u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(s + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(s + i + 8u));
        __m128i c = _mm_loadu_si128((const __m128i*)(const void*)(s + i + 16u));
        __m128i d = _mm_loadu_si128((const __m128i*)(const void*)(s + i + 24u));
        __m128i ea = _mm_cmpeq_epi16(_mm_and_si128(a, mask128), zero128);
        __m128i eb = _mm_cmpeq_epi16(_mm_and_si128(b, mask128), zero128);
        __m128i ec = _mm_cmpeq_epi16(_mm_and_si128(c, mask128), zero128);
        __m128i ed = _mm_cmpeq_epi16(_mm_and_si128(d, mask128), zero128);
        if (_mm_movemask_epi8(_mm_and_si128(_mm_and_si128(ea, eb),
                                            _mm_and_si128(ec, ed))) != 0xFFFF)
            break;
    }
    for (; i + 16u <= limit; i += 16u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(s + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(s + i + 8u));
        __m128i ea = _mm_cmpeq_epi16(_mm_and_si128(a, mask128), zero128);
        __m128i eb = _mm_cmpeq_epi16(_mm_and_si128(b, mask128), zero128);
        if (_mm_movemask_epi8(_mm_and_si128(ea, eb)) != 0xFFFF) {
            u32 ma = (~(u32)_mm_movemask_epi8(ea)) & 0xFFFFu;
            if (ma) return i + (l10n_ctz32(ma) >> 1);
            u32 mb = (~(u32)_mm_movemask_epi8(eb)) & 0xFFFFu;
            return i + 8u + (l10n_ctz32(mb) >> 1);
        }
    }
    for (; i + 8u <= limit; i += 8u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(s + i));
        __m128i eq = _mm_cmpeq_epi16(_mm_and_si128(v, mask128), zero128);
        u32 mm = (u32)_mm_movemask_epi8(eq);
        if (mm != 0xFFFFu) {
            u32 m = (~mm) & 0xFFFFu;
            return i + (l10n_ctz32(m) >> 1);
        }
    }
#endif
#if L10N_HAS_NEON
    for (; i + 16u <= limit; i += 16u) {
        uint16x8_t a = vld1q_u16(s + i);
        uint16x8_t b = vld1q_u16(s + i + 8u);
        if (vmaxvq_u16(vmaxq_u16(a, b)) >= 0x80u) {
            while (s[i] < 0x80u) i++;
            return i;
        }
    }
    for (; i + 8u <= limit; i += 8u) {
        uint16x8_t v = vld1q_u16(s + i);
        if (vmaxvq_u16(v) >= 0x80u) {
            while (s[i] < 0x80u) i++;
            return i;
        }
    }
#endif
    for (; i + 4u <= limit; i += 4u) {
        u64 w;
        memcpy(&w, s + i, sizeof(w));
        if (w & 0xFF80FF80FF80FF80ULL) {
            while (s[i] < 0x80u) i++;
            return i;
        }
    }
    while (i < limit && s[i] < 0x80u) i++;
    return i;
}

static L10N_ALWAYS_INLINE void l10n_widen_u8_u16(u16* dst, const u8* src, u32 n)
{
    u32 i = 0;
#if L10N_HAS_AVX2
    for (; i + 64u <= n; i += 64u) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(const void*)(src + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(const void*)(src + i + 32u));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i),
                            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(a)));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 16u),
                            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(a, 1)));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 32u),
                            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(b)));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 48u),
                            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(b, 1)));
    }
    for (; i + 32u <= n; i += 32u) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(const void*)(src + i));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i),
                            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v)));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 16u),
                            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1)));
    }
    for (; i + 16u <= n; i += 16u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i),
                            _mm256_cvtepu8_epi16(v));
    }
    if (i + 8u <= n) {
        __m128i v = _mm_loadl_epi64((const __m128i*)(const void*)(src + i));
        _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_cvtepu8_epi16(v));
        i += 8u;
    }
#elif L10N_HAS_SSE2
    const __m128i zero = _mm_setzero_si128();
    for (; i + 32u <= n; i += 32u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 16u));
        _mm_storeu_si128((__m128i*)(void*)(dst + i),
                         _mm_unpacklo_epi8(a, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 8u),
                         _mm_unpackhi_epi8(a, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 16u),
                         _mm_unpacklo_epi8(b, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 24u),
                         _mm_unpackhi_epi8(b, zero));
    }
    for (; i + 16u <= n; i += 16u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        _mm_storeu_si128((__m128i*)(void*)(dst + i),
                         _mm_unpacklo_epi8(v, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 8u),
                         _mm_unpackhi_epi8(v, zero));
    }
    for (; i + 8u <= n; i += 8u) {
        __m128i v = _mm_loadl_epi64((const __m128i*)(const void*)(src + i));
        _mm_storeu_si128((__m128i*)(void*)(dst + i),
                         _mm_unpacklo_epi8(v, zero));
    }
#endif
#if L10N_HAS_NEON
    for (; i + 32u <= n; i += 32u) {
        uint8x16_t a = vld1q_u8(src + i);
        uint8x16_t b = vld1q_u8(src + i + 16u);
        vst1q_u16(dst + i, vmovl_u8(vget_low_u8(a)));
        vst1q_u16(dst + i + 8u, vmovl_u8(vget_high_u8(a)));
        vst1q_u16(dst + i + 16u, vmovl_u8(vget_low_u8(b)));
        vst1q_u16(dst + i + 24u, vmovl_u8(vget_high_u8(b)));
    }
    for (; i + 16u <= n; i += 16u) {
        uint8x16_t v = vld1q_u8(src + i);
        vst1q_u16(dst + i, vmovl_u8(vget_low_u8(v)));
        vst1q_u16(dst + i + 8u, vmovl_u8(vget_high_u8(v)));
    }
    for (; i + 8u <= n; i += 8u) {
        vst1q_u16(dst + i, vmovl_u8(vld1_u8(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] = (u16)src[i];
}

/* ---------------------------------------------------------------------------
 * Fused ASCII prefix scanners/conversions
 *
 * The conversion loops below convert an ASCII prefix bounded by the output
 * capacity in one pass: the SIMD main loops widen/narrow/copy while checking
 * the high bits, and a scalar tail stops at the first non-ASCII value.
 * Returns the number of leading ASCII values converted.
 * -----------------------------------------------------------------------*/

static L10N_ALWAYS_INLINE u32 l10n_ascii_copy_u8(u8* dst, const u8* src, u32 limit)
{
    u32 i = 0;
#if L10N_HAS_AVX2
    const __m256i sign256 = _mm256_set1_epi8((char)0x80);
    for (; i + 64u <= limit; i += 64u) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(const void*)(src + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(const void*)(src + i + 32u));
        if (!_mm256_testz_si256(_mm256_or_si256(a, b), sign256)) break;
        _mm256_storeu_si256((__m256i*)(void*)(dst + i), a);
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 32u), b);
    }
    for (; i + 32u <= limit; i += 32u) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(const void*)(src + i));
        if (!_mm256_testz_si256(v, sign256)) break;
        _mm256_storeu_si256((__m256i*)(void*)(dst + i), v);
    }
    if (i + 16u <= limit) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        if (_mm_testz_si128(v, _mm_set1_epi8((char)0x80))) {
            _mm_storeu_si128((__m128i*)(void*)(dst + i), v);
            i += 16u;
        }
    }
#elif L10N_HAS_SSE4_1
    const __m128i copy_sign128 = _mm_set1_epi8((char)0x80);
    for (; i + 32u <= limit; i += 32u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 16u));
        if (!_mm_testz_si128(_mm_or_si128(a, b), copy_sign128)) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i), a);
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 16u), b);
    }
    for (; i + 16u <= limit; i += 16u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        if (!_mm_testz_si128(v, copy_sign128)) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i), v);
    }
#elif L10N_HAS_SSE2
    for (; i + 32u <= limit; i += 32u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 16u));
        if (_mm_movemask_epi8(_mm_or_si128(a, b)) != 0) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i), a);
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 16u), b);
    }
    for (; i + 16u <= limit; i += 16u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        if (_mm_movemask_epi8(v) != 0) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i), v);
    }
#endif
#if L10N_HAS_NEON
    for (; i + 32u <= limit; i += 32u) {
        uint8x16_t a = vld1q_u8(src + i);
        uint8x16_t b = vld1q_u8(src + i + 16u);
        if (vmaxvq_u8(vmaxq_u8(a, b)) >= 0x80u) break;
        vst1q_u8(dst + i, a);
        vst1q_u8(dst + i + 16u, b);
    }
    for (; i + 16u <= limit; i += 16u) {
        uint8x16_t v = vld1q_u8(src + i);
        if (vmaxvq_u8(v) >= 0x80u) break;
        vst1q_u8(dst + i, v);
    }
#endif
    if (i + 8u <= limit) {
        u64 w;
        memcpy(&w, src + i, sizeof(w));
        if (!(w & 0x8080808080808080ULL)) {
            memcpy(dst + i, &w, sizeof(w));
            i += 8u;
        }
    }
    if (i + 4u <= limit) {
        u32 w;
        memcpy(&w, src + i, sizeof(w));
        if (!(w & 0x80808080u)) {
            memcpy(dst + i, &w, sizeof(w));
            i += 4u;
        }
    }
    for (; i < limit; i++) {
        u8 c = src[i];
        if (c >= 0x80u) break;
        dst[i] = c;
    }
    return i;
}

static L10N_ALWAYS_INLINE u32 l10n_ascii_widen_u8_u16(u16* dst, const u8* src, u32 limit)
{
    u32 i = 0;
#if L10N_HAS_AVX2
    const __m256i sign256 = _mm256_set1_epi8((char)0x80);
    for (; i + 64u <= limit; i += 64u) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(const void*)(src + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(const void*)(src + i + 32u));
        if (!_mm256_testz_si256(_mm256_or_si256(a, b), sign256)) break;
        _mm256_storeu_si256((__m256i*)(void*)(dst + i),
                            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(a)));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 16u),
                            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(a, 1)));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 32u),
                            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(b)));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 48u),
                            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(b, 1)));
    }
    for (; i + 32u <= limit; i += 32u) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(const void*)(src + i));
        if (!_mm256_testz_si256(v, sign256)) break;
        __m128i lo = _mm256_castsi256_si128(v);
        __m128i hi = _mm256_extracti128_si256(v, 1);
        _mm256_storeu_si256((__m256i*)(void*)(dst + i), _mm256_cvtepu8_epi16(lo));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 16u), _mm256_cvtepu8_epi16(hi));
    }
    for (; i + 16u <= limit; i += 16u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        if (!_mm_testz_si128(v, _mm_set1_epi8((char)0x80))) break;
        _mm256_storeu_si256((__m256i*)(void*)(dst + i), _mm256_cvtepu8_epi16(v));
    }
    if (i + 8u <= limit) {
        __m128i v = _mm_loadl_epi64((const __m128i*)(const void*)(src + i));
        if (_mm_testz_si128(v, _mm_set1_epi8((char)0x80))) {
            _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_cvtepu8_epi16(v));
            i += 8u;
        }
    }
#elif L10N_HAS_SSE4_1
    const __m128i widen_zero_41 = _mm_setzero_si128();
    const __m128i widen_sign128 = _mm_set1_epi8((char)0x80);
    for (; i + 32u <= limit; i += 32u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 16u));
        if (!_mm_testz_si128(_mm_or_si128(a, b), widen_sign128)) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_unpacklo_epi8(a, widen_zero_41));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 8u), _mm_unpackhi_epi8(a, widen_zero_41));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 16u), _mm_unpacklo_epi8(b, widen_zero_41));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 24u), _mm_unpackhi_epi8(b, widen_zero_41));
    }
    for (; i + 16u <= limit; i += 16u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        if (!_mm_testz_si128(v, widen_sign128)) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_unpacklo_epi8(v, widen_zero_41));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 8u), _mm_unpackhi_epi8(v, widen_zero_41));
    }
    if (i + 8u <= limit) {
        __m128i v = _mm_loadl_epi64((const __m128i*)(const void*)(src + i));
        if (_mm_testz_si128(v, widen_sign128)) {
            _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_cvtepu8_epi16(v));
            i += 8u;
        }
    }
#elif L10N_HAS_SSE2
    const __m128i zero = _mm_setzero_si128();
    for (; i + 32u <= limit; i += 32u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 16u));
        if (_mm_movemask_epi8(_mm_or_si128(a, b)) != 0) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_unpacklo_epi8(a, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 8u), _mm_unpackhi_epi8(a, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 16u), _mm_unpacklo_epi8(b, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 24u), _mm_unpackhi_epi8(b, zero));
    }
    for (; i + 16u <= limit; i += 16u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        if (_mm_movemask_epi8(v) != 0) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_unpacklo_epi8(v, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 8u), _mm_unpackhi_epi8(v, zero));
    }
#endif
#if L10N_HAS_NEON
    for (; i + 32u <= limit; i += 32u) {
        uint8x16_t a = vld1q_u8(src + i);
        uint8x16_t b = vld1q_u8(src + i + 16u);
        if (vmaxvq_u8(vmaxq_u8(a, b)) >= 0x80u) break;
        vst1q_u16(dst + i, vmovl_u8(vget_low_u8(a)));
        vst1q_u16(dst + i + 8u, vmovl_u8(vget_high_u8(a)));
        vst1q_u16(dst + i + 16u, vmovl_u8(vget_low_u8(b)));
        vst1q_u16(dst + i + 24u, vmovl_u8(vget_high_u8(b)));
    }
    for (; i + 16u <= limit; i += 16u) {
        uint8x16_t v = vld1q_u8(src + i);
        if (vmaxvq_u8(v) >= 0x80u) break;
        vst1q_u16(dst + i, vmovl_u8(vget_low_u8(v)));
        vst1q_u16(dst + i + 8u, vmovl_u8(vget_high_u8(v)));
    }
#endif
    for (; i < limit; i++) {
        u8 c = src[i];
        if (c >= 0x80u) break;
        dst[i] = (u16)c;
    }
    return i;
}

static L10N_ALWAYS_INLINE u32 l10n_ascii_widen_u8_u32(u32* dst, const u8* src, u32 limit)
{
    u32 i = 0;
#if L10N_HAS_AVX2
    const __m128i sign128 = _mm_set1_epi8((char)0x80);
    for (; i + 64u <= limit; i += 64u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 16u));
        __m128i c = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 32u));
        __m128i d = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 48u));
        if (!_mm_testz_si128(_mm_or_si128(_mm_or_si128(a, b),
                                          _mm_or_si128(c, d)), sign128)) break;
        _mm256_storeu_si256((__m256i*)(void*)(dst + i), _mm256_cvtepu8_epi32(a));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 8u),
                            _mm256_cvtepu8_epi32(_mm_srli_si128(a, 8)));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 16u), _mm256_cvtepu8_epi32(b));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 24u),
                            _mm256_cvtepu8_epi32(_mm_srli_si128(b, 8)));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 32u), _mm256_cvtepu8_epi32(c));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 40u),
                            _mm256_cvtepu8_epi32(_mm_srli_si128(c, 8)));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 48u), _mm256_cvtepu8_epi32(d));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 56u),
                            _mm256_cvtepu8_epi32(_mm_srli_si128(d, 8)));
    }
    for (; i + 32u <= limit; i += 32u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 16u));
        if (!_mm_testz_si128(_mm_or_si128(a, b), sign128)) break;
        _mm256_storeu_si256((__m256i*)(void*)(dst + i), _mm256_cvtepu8_epi32(a));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 8u),
                            _mm256_cvtepu8_epi32(_mm_srli_si128(a, 8)));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 16u), _mm256_cvtepu8_epi32(b));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 24u),
                            _mm256_cvtepu8_epi32(_mm_srli_si128(b, 8)));
    }
    for (; i + 16u <= limit; i += 16u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        if (!_mm_testz_si128(v, sign128)) break;
        _mm256_storeu_si256((__m256i*)(void*)(dst + i), _mm256_cvtepu8_epi32(v));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 8u),
                            _mm256_cvtepu8_epi32(_mm_srli_si128(v, 8)));
    }
    if (i + 8u <= limit) {
        __m128i v = _mm_loadl_epi64((const __m128i*)(const void*)(src + i));
        if (_mm_testz_si128(v, sign128)) {
            _mm256_storeu_si256((__m256i*)(void*)(dst + i), _mm256_cvtepu8_epi32(v));
            i += 8u;
        }
    }
#elif L10N_HAS_SSE4_1
    const __m128i w32_sign128 = _mm_set1_epi8((char)0x80);
    const __m128i w32_zero = _mm_setzero_si128();
    for (; i + 32u <= limit; i += 32u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 16u));
        if (!_mm_testz_si128(_mm_or_si128(a, b), w32_sign128)) break;
        __m128i alo = _mm_unpacklo_epi8(a, w32_zero);
        __m128i ahi = _mm_unpackhi_epi8(a, w32_zero);
        __m128i blo = _mm_unpacklo_epi8(b, w32_zero);
        __m128i bhi = _mm_unpackhi_epi8(b, w32_zero);
        _mm_storeu_si128((__m128i*)(void*)(dst + i),
                         _mm_unpacklo_epi16(alo, w32_zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 4u),
                         _mm_unpackhi_epi16(alo, w32_zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 8u),
                         _mm_unpacklo_epi16(ahi, w32_zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 12u),
                         _mm_unpackhi_epi16(ahi, w32_zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 16u),
                         _mm_unpacklo_epi16(blo, w32_zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 20u),
                         _mm_unpackhi_epi16(blo, w32_zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 24u),
                         _mm_unpacklo_epi16(bhi, w32_zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 28u),
                         _mm_unpackhi_epi16(bhi, w32_zero));
    }
    for (; i + 16u <= limit; i += 16u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        if (!_mm_testz_si128(v, w32_sign128)) break;
        __m128i lo = _mm_unpacklo_epi8(v, w32_zero);
        __m128i hi = _mm_unpackhi_epi8(v, w32_zero);
        _mm_storeu_si128((__m128i*)(void*)(dst + i),
                         _mm_unpacklo_epi16(lo, w32_zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 4u),
                         _mm_unpackhi_epi16(lo, w32_zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 8u),
                         _mm_unpacklo_epi16(hi, w32_zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 12u),
                         _mm_unpackhi_epi16(hi, w32_zero));
    }
    if (i + 8u <= limit) {
        __m128i v = _mm_loadl_epi64((const __m128i*)(const void*)(src + i));
        if (_mm_testz_si128(v, w32_sign128)) {
            __m128i lo = _mm_unpacklo_epi8(v, w32_zero);
            _mm_storeu_si128((__m128i*)(void*)(dst + i),
                             _mm_unpacklo_epi16(lo, w32_zero));
            _mm_storeu_si128((__m128i*)(void*)(dst + i + 4u),
                             _mm_unpackhi_epi16(lo, w32_zero));
            i += 8u;
        }
    }
#elif L10N_HAS_SSE2
    const __m128i zero = _mm_setzero_si128();
    for (; i + 32u <= limit; i += 32u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 16u));
        if (_mm_movemask_epi8(_mm_or_si128(a, b)) != 0) break;
        __m128i alo = _mm_unpacklo_epi8(a, zero);
        __m128i ahi = _mm_unpackhi_epi8(a, zero);
        __m128i blo = _mm_unpacklo_epi8(b, zero);
        __m128i bhi = _mm_unpackhi_epi8(b, zero);
        _mm_storeu_si128((__m128i*)(void*)(dst + i),
                         _mm_unpacklo_epi16(alo, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 4u),
                         _mm_unpackhi_epi16(alo, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 8u),
                         _mm_unpacklo_epi16(ahi, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 12u),
                         _mm_unpackhi_epi16(ahi, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 16u),
                         _mm_unpacklo_epi16(blo, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 20u),
                         _mm_unpackhi_epi16(blo, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 24u),
                         _mm_unpacklo_epi16(bhi, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 28u),
                         _mm_unpackhi_epi16(bhi, zero));
    }
    for (; i + 16u <= limit; i += 16u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        if (_mm_movemask_epi8(v) != 0) break;
        __m128i lo = _mm_unpacklo_epi8(v, zero);
        __m128i hi = _mm_unpackhi_epi8(v, zero);
        _mm_storeu_si128((__m128i*)(void*)(dst + i),
                         _mm_unpacklo_epi16(lo, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 4u),
                         _mm_unpackhi_epi16(lo, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 8u),
                         _mm_unpacklo_epi16(hi, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 12u),
                         _mm_unpackhi_epi16(hi, zero));
    }
    if (i + 8u <= limit) {
        __m128i v = _mm_loadl_epi64((const __m128i*)(const void*)(src + i));
        if (_mm_movemask_epi8(v) == 0) {
            __m128i lo = _mm_unpacklo_epi8(v, zero);
            _mm_storeu_si128((__m128i*)(void*)(dst + i),
                             _mm_unpacklo_epi16(lo, zero));
            _mm_storeu_si128((__m128i*)(void*)(dst + i + 4u),
                             _mm_unpackhi_epi16(lo, zero));
            i += 8u;
        }
    }
#endif
#if L10N_HAS_NEON
    for (; i + 16u <= limit; i += 16u) {
        uint8x16_t v = vld1q_u8(src + i);
        if (vmaxvq_u8(v) >= 0x80u) break;
        uint16x8_t lo = vmovl_u8(vget_low_u8(v));
        uint16x8_t hi = vmovl_u8(vget_high_u8(v));
        vst1q_u32(dst + i, vmovl_u16(vget_low_u16(lo)));
        vst1q_u32(dst + i + 4u, vmovl_u16(vget_high_u16(lo)));
        vst1q_u32(dst + i + 8u, vmovl_u16(vget_low_u16(hi)));
        vst1q_u32(dst + i + 12u, vmovl_u16(vget_high_u16(hi)));
    }
    if (i + 8u <= limit) {
        uint8x8_t v = vld1_u8(src + i);
        if (vmaxv_u8(v) < 0x80u) {
            uint16x8_t w = vmovl_u8(v);
            vst1q_u32(dst + i, vmovl_u16(vget_low_u16(w)));
            vst1q_u32(dst + i + 4u, vmovl_u16(vget_high_u16(w)));
            i += 8u;
        }
    }
#endif
    for (; i < limit; i++) {
        u8 c = src[i];
        if (c >= 0x80u) break;
        dst[i] = (u32)c;
    }
    return i;
}

static L10N_ALWAYS_INLINE u32 l10n_ascii_widen_u16_u32(u32* dst, const u16* src, u32 limit)
{
    u32 i = 0;
#if L10N_HAS_AVX2
    const __m256i mask256 = _mm256_set1_epi16((short)0xFF80);
    const __m128i mask128 = _mm_set1_epi16((short)0xFF80);
    const __m128i zero128 = _mm_setzero_si128();
    for (; i + 32u <= limit; i += 32u) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(const void*)(src + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(const void*)(src + i + 16u));
        if (!_mm256_testz_si256(_mm256_or_si256(a, b), mask256)) break;
        _mm256_storeu_si256((__m256i*)(void*)(dst + i),
                            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(a)));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 8u),
                            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(a, 1)));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 16u),
                            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(b)));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 24u),
                            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(b, 1)));
    }
    for (; i + 16u <= limit; i += 16u) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(const void*)(src + i));
        if (!_mm256_testz_si256(v, mask256)) break;
        _mm256_storeu_si256((__m256i*)(void*)(dst + i),
                            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(v)));
        _mm256_storeu_si256((__m256i*)(void*)(dst + i + 8u),
                            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(v, 1)));
    }
    for (; i + 8u <= limit; i += 8u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        if (!_mm_testz_si128(v, mask128)) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_unpacklo_epi16(v, zero128));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 4u), _mm_unpackhi_epi16(v, zero128));
    }
    if (i + 4u <= limit) {
        __m128i v = _mm_loadl_epi64((const __m128i*)(const void*)(src + i));
        if (_mm_testz_si128(v, mask128)) {
            _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_unpacklo_epi16(v, zero128));
            i += 4u;
        }
    }
#elif L10N_HAS_SSE4_1
    const __m128i wu16_mask128 = _mm_set1_epi16((short)0xFF80);
    const __m128i wu16_zero = _mm_setzero_si128();
    for (; i + 16u <= limit; i += 16u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 8u));
        if (!_mm_testz_si128(_mm_or_si128(a, b), wu16_mask128)) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i),
                         _mm_unpacklo_epi16(a, wu16_zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 4u),
                         _mm_unpackhi_epi16(a, wu16_zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 8u),
                         _mm_unpacklo_epi16(b, wu16_zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 12u),
                         _mm_unpackhi_epi16(b, wu16_zero));
    }
    for (; i + 8u <= limit; i += 8u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        if (!_mm_testz_si128(v, wu16_mask128)) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_unpacklo_epi16(v, wu16_zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 4u), _mm_unpackhi_epi16(v, wu16_zero));
    }
    if (i + 4u <= limit) {
        __m128i v = _mm_loadl_epi64((const __m128i*)(const void*)(src + i));
        if (_mm_testz_si128(v, wu16_mask128)) {
            _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_unpacklo_epi16(v, wu16_zero));
            i += 4u;
        }
    }
#elif L10N_HAS_SSE2
    const __m128i mask128 = _mm_set1_epi16((short)0xFF80);
    const __m128i zero = _mm_setzero_si128();
    for (; i + 16u <= limit; i += 16u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 8u));
        __m128i ma = _mm_cmpeq_epi16(_mm_and_si128(a, mask128), zero);
        __m128i mb = _mm_cmpeq_epi16(_mm_and_si128(b, mask128), zero);
        if (_mm_movemask_epi8(_mm_and_si128(ma, mb)) != 0xFFFF) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_unpacklo_epi16(a, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 4u), _mm_unpackhi_epi16(a, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 8u), _mm_unpacklo_epi16(b, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 12u), _mm_unpackhi_epi16(b, zero));
    }
    for (; i + 8u <= limit; i += 8u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i m = _mm_cmpeq_epi16(_mm_and_si128(v, mask128), zero);
        if (_mm_movemask_epi8(m) != 0xFFFF) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_unpacklo_epi16(v, zero));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 4u), _mm_unpackhi_epi16(v, zero));
    }
    if (i + 4u <= limit) {
        __m128i v = _mm_loadl_epi64((const __m128i*)(const void*)(src + i));
        __m128i m = _mm_cmpeq_epi16(_mm_and_si128(v, mask128), zero);
        if ((_mm_movemask_epi8(m) & 0xFF) == 0xFF) {
            _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_unpacklo_epi16(v, zero));
            i += 4u;
        }
    }
#endif
#if L10N_HAS_NEON
    for (; i + 8u <= limit; i += 8u) {
        uint16x8_t v = vld1q_u16(src + i);
        if (vmaxvq_u16(v) >= 0x80u) break;
        vst1q_u32(dst + i, vmovl_u16(vget_low_u16(v)));
        vst1q_u32(dst + i + 4u, vmovl_u16(vget_high_u16(v)));
    }
    if (i + 4u <= limit) {
        uint16x4_t v = vld1_u16(src + i);
        if (vmaxv_u16(v) < 0x80u) {
            vst1q_u32(dst + i, vmovl_u16(v));
            i += 4u;
        }
    }
#endif
    for (; i < limit; i++) {
        u16 c = src[i];
        if (c >= 0x80u) break;
        dst[i] = (u32)c;
    }
    return i;
}

static L10N_ALWAYS_INLINE u32 l10n_ascii_narrow_u16_u8(u8* dst, const u16* src, u32 limit)
{
    u32 i = 0;
#if L10N_HAS_AVX2
    const __m256i mask256 = _mm256_set1_epi16((short)0xFF80);
    const __m128i mask128 = _mm_set1_epi16((short)0xFF80);
    for (; i + 32u <= limit; i += 32u) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(const void*)(src + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(const void*)(src + i + 16u));
        if (!_mm256_testz_si256(_mm256_or_si256(a, b), mask256)) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i),
                         _mm_packus_epi16(_mm256_castsi256_si128(a),
                                          _mm256_extracti128_si256(a, 1)));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 16u),
                         _mm_packus_epi16(_mm256_castsi256_si128(b),
                                          _mm256_extracti128_si256(b, 1)));
    }
    for (; i + 16u <= limit; i += 16u) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(const void*)(src + i));
        if (!_mm256_testz_si256(v, mask256)) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i),
                         _mm_packus_epi16(_mm256_castsi256_si128(v),
                                          _mm256_extracti128_si256(v, 1)));
    }
    for (; i + 8u <= limit; i += 8u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        if (!_mm_testz_si128(v, mask128)) break;
        _mm_storel_epi64((__m128i*)(void*)(dst + i), _mm_packus_epi16(v, v));
    }
    if (i + 4u <= limit) {
        __m128i v = _mm_loadl_epi64((const __m128i*)(const void*)(src + i));
        if (_mm_testz_si128(v, mask128)) {
            u32 bits = (u32)_mm_cvtsi128_si32(_mm_packus_epi16(v, v));
            memcpy(dst + i, &bits, sizeof(bits));
            i += 4u;
        }
    }
#elif L10N_HAS_SSE4_1
    const __m128i n16_mask128 = _mm_set1_epi16((short)0xFF80);
    for (; i + 16u <= limit; i += 16u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 8u));
        if (!_mm_testz_si128(_mm_or_si128(a, b), n16_mask128)) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_packus_epi16(a, b));
    }
    for (; i + 8u <= limit; i += 8u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        if (!_mm_testz_si128(a, n16_mask128)) break;
        _mm_storel_epi64((__m128i*)(void*)(dst + i), _mm_packus_epi16(a, a));
    }
    if (i + 4u <= limit) {
        __m128i a = _mm_loadl_epi64((const __m128i*)(const void*)(src + i));
        if (_mm_testz_si128(a, n16_mask128)) {
            u32 bits = (u32)_mm_cvtsi128_si32(_mm_packus_epi16(a, a));
            memcpy(dst + i, &bits, sizeof(bits));
            i += 4u;
        }
    }
#elif L10N_HAS_SSE2
    const __m128i mask128 = _mm_set1_epi16((short)0xFF80);
    const __m128i zero = _mm_setzero_si128();
    for (; i + 16u <= limit; i += 16u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 8u));
        __m128i ma = _mm_cmpeq_epi16(_mm_and_si128(a, mask128), zero);
        __m128i mb = _mm_cmpeq_epi16(_mm_and_si128(b, mask128), zero);
        if (_mm_movemask_epi8(_mm_and_si128(ma, mb)) != 0xFFFF) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_packus_epi16(a, b));
    }
    for (; i + 8u <= limit; i += 8u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i m = _mm_cmpeq_epi16(_mm_and_si128(a, mask128), zero);
        if (_mm_movemask_epi8(m) != 0xFFFF) break;
        _mm_storel_epi64((__m128i*)(void*)(dst + i), _mm_packus_epi16(a, zero));
    }
    if (i + 4u <= limit) {
        __m128i a = _mm_loadl_epi64((const __m128i*)(const void*)(src + i));
        __m128i m = _mm_cmpeq_epi16(_mm_and_si128(a, mask128), zero);
        if ((_mm_movemask_epi8(m) & 0xFF) == 0xFF) {
            u32 bits = (u32)_mm_cvtsi128_si32(_mm_packus_epi16(a, zero));
            memcpy(dst + i, &bits, sizeof(bits));
            i += 4u;
        }
    }
#endif
#if L10N_HAS_NEON
    for (; i + 16u <= limit; i += 16u) {
        uint16x8_t a = vld1q_u16(src + i);
        uint16x8_t b = vld1q_u16(src + i + 8u);
        if (vmaxvq_u16(vmaxq_u16(a, b)) >= 0x80u) break;
        vst1q_u8(dst + i, vcombine_u8(vqmovn_u16(a), vqmovn_u16(b)));
    }
    for (; i + 8u <= limit; i += 8u) {
        uint16x8_t a = vld1q_u16(src + i);
        if (vmaxvq_u16(a) >= 0x80u) break;
        vst1_u8(dst + i, vqmovn_u16(a));
    }
    if (i + 4u <= limit) {
        uint16x4_t a = vld1_u16(src + i);
        if (vmaxv_u16(a) < 0x80u) {
            uint8x8_t b = vqmovn_u16(vcombine_u16(a, vdup_n_u16(0u)));
            u32 bits = vget_lane_u32(vreinterpret_u32_u8(b), 0);
            memcpy(dst + i, &bits, sizeof(bits));
            i += 4u;
        }
    }
#endif
    for (; i < limit; i++) {
        u16 c = src[i];
        if (c >= 0x80u) break;
        dst[i] = (u8)c;
    }
    return i;
}

static L10N_ALWAYS_INLINE u32 l10n_ascii_narrow_u32_u8(u8* dst, const u32* src, u32 limit)
{
    u32 i = 0;
#if L10N_HAS_AVX2
    const __m256i mask256 = _mm256_set1_epi32((int)0xFFFFFF80u);
    const __m128i mask128 = _mm_set1_epi32((int)0xFFFFFF80u);
    const __m128i zero = _mm_setzero_si128();
    for (; i + 16u <= limit; i += 16u) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(const void*)(src + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(const void*)(src + i + 8u));
        if (!_mm256_testz_si256(_mm256_or_si256(a, b), mask256)) break;
        __m128i p16a = _mm_packs_epi32(_mm256_castsi256_si128(a),
                                       _mm256_extracti128_si256(a, 1));
        __m128i p16b = _mm_packs_epi32(_mm256_castsi256_si128(b),
                                       _mm256_extracti128_si256(b, 1));
        _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_packus_epi16(p16a, p16b));
    }
    for (; i + 8u <= limit; i += 8u) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(const void*)(src + i));
        if (!_mm256_testz_si256(v, mask256)) break;
        __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(v),
                                      _mm256_extracti128_si256(v, 1));
        _mm_storel_epi64((__m128i*)(void*)(dst + i), _mm_packus_epi16(p16, p16));
    }
    for (; i + 4u <= limit; i += 4u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        if (!_mm_testz_si128(v, mask128)) break;
        __m128i p16 = _mm_packs_epi32(v, zero);
        __m128i p8 = _mm_packus_epi16(p16, zero);
        u32 bits = (u32)_mm_cvtsi128_si32(p8);
        memcpy(dst + i, &bits, sizeof(bits));
    }
#elif L10N_HAS_SSE4_1
    const __m128i n32_mask128 = _mm_set1_epi32((int)0xFFFFFF80u);
    const __m128i n32_zero = _mm_setzero_si128();
    for (; i + 8u <= limit; i += 8u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 4u));
        if (!_mm_testz_si128(_mm_or_si128(a, b), n32_mask128)) break;
        __m128i p16 = _mm_packs_epi32(a, b);
        _mm_storel_epi64((__m128i*)(void*)(dst + i), _mm_packus_epi16(p16, n32_zero));
    }
    for (; i + 4u <= limit; i += 4u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        if (!_mm_testz_si128(v, n32_mask128)) break;
        __m128i p16 = _mm_packs_epi32(v, n32_zero);
        __m128i p8 = _mm_packus_epi16(p16, n32_zero);
        u32 bits = (u32)_mm_cvtsi128_si32(p8);
        memcpy(dst + i, &bits, sizeof(bits));
    }
#elif L10N_HAS_SSE2
    const __m128i mask128 = _mm_set1_epi32((int)0xFFFFFF80u);
    const __m128i zero = _mm_setzero_si128();
    for (; i + 8u <= limit; i += 8u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 4u));
        __m128i ma = _mm_cmpeq_epi32(_mm_and_si128(a, mask128), zero);
        __m128i mb = _mm_cmpeq_epi32(_mm_and_si128(b, mask128), zero);
        if (_mm_movemask_epi8(_mm_and_si128(ma, mb)) != 0xFFFF) break;
        __m128i p16 = _mm_packs_epi32(a, b);
        _mm_storel_epi64((__m128i*)(void*)(dst + i), _mm_packus_epi16(p16, zero));
    }
    for (; i + 4u <= limit; i += 4u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i m = _mm_cmpeq_epi32(_mm_and_si128(v, mask128), zero);
        if (_mm_movemask_epi8(m) != 0xFFFF) break;
        __m128i p16 = _mm_packs_epi32(v, zero);
        __m128i p8 = _mm_packus_epi16(p16, zero);
        u32 bits = (u32)_mm_cvtsi128_si32(p8);
        memcpy(dst + i, &bits, sizeof(bits));
    }
#endif
#if L10N_HAS_NEON
    for (; i + 8u <= limit; i += 8u) {
        uint32x4_t a = vld1q_u32(src + i);
        uint32x4_t b = vld1q_u32(src + i + 4u);
        if (vmaxvq_u32(vmaxq_u32(a, b)) >= 0x80u) break;
        uint16x8_t h = vcombine_u16(vqmovn_u32(a), vqmovn_u32(b));
        vst1_u8(dst + i, vqmovn_u16(h));
    }
    for (; i + 4u <= limit; i += 4u) {
        uint32x4_t v = vld1q_u32(src + i);
        if (vmaxvq_u32(v) >= 0x80u) break;
        uint16x4_t h = vqmovn_u32(v);
        uint8x8_t b = vqmovn_u16(vcombine_u16(h, vdup_n_u16(0u)));
        u32 bits = vget_lane_u32(vreinterpret_u32_u8(b), 0);
        memcpy(dst + i, &bits, sizeof(bits));
    }
#endif
    for (; i < limit; i++) {
        u32 c = src[i];
        if (c >= 0x80u) break;
        dst[i] = (u8)c;
    }
    return i;
}

static L10N_ALWAYS_INLINE u32 l10n_ascii_narrow_u32_u16(u16* dst, const u32* src, u32 limit)
{
    u32 i = 0;
#if L10N_HAS_AVX2
    const __m256i mask256 = _mm256_set1_epi32((int)0xFFFFFF80u);
    const __m128i mask128 = _mm_set1_epi32((int)0xFFFFFF80u);
    const __m128i zero = _mm_setzero_si128();
    for (; i + 16u <= limit; i += 16u) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(const void*)(src + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(const void*)(src + i + 8u));
        if (!_mm256_testz_si256(_mm256_or_si256(a, b), mask256)) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i),
                         _mm_packs_epi32(_mm256_castsi256_si128(a),
                                         _mm256_extracti128_si256(a, 1)));
        _mm_storeu_si128((__m128i*)(void*)(dst + i + 8u),
                         _mm_packs_epi32(_mm256_castsi256_si128(b),
                                         _mm256_extracti128_si256(b, 1)));
    }
    for (; i + 8u <= limit; i += 8u) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(const void*)(src + i));
        if (!_mm256_testz_si256(v, mask256)) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i),
                         _mm_packs_epi32(_mm256_castsi256_si128(v),
                                         _mm256_extracti128_si256(v, 1)));
    }
    for (; i + 4u <= limit; i += 4u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        if (!_mm_testz_si128(a, mask128)) break;
        _mm_storel_epi64((__m128i*)(void*)(dst + i), _mm_packs_epi32(a, zero));
    }
#elif L10N_HAS_SSE4_1
    const __m128i n32u16_mask128 = _mm_set1_epi32((int)0xFFFFFF80u);
    const __m128i n32u16_zero = _mm_setzero_si128();
    for (; i + 8u <= limit; i += 8u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 4u));
        if (!_mm_testz_si128(_mm_or_si128(a, b), n32u16_mask128)) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_packs_epi32(a, b));
    }
    for (; i + 4u <= limit; i += 4u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        if (!_mm_testz_si128(a, n32u16_mask128)) break;
        _mm_storel_epi64((__m128i*)(void*)(dst + i), _mm_packs_epi32(a, n32u16_zero));
    }
#elif L10N_HAS_SSE2
    const __m128i mask128 = _mm_set1_epi32((int)0xFFFFFF80u);
    const __m128i zero = _mm_setzero_si128();
    for (; i + 8u <= limit; i += 8u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(src + i + 4u));
        __m128i ma = _mm_cmpeq_epi32(_mm_and_si128(a, mask128), zero);
        __m128i mb = _mm_cmpeq_epi32(_mm_and_si128(b, mask128), zero);
        if (_mm_movemask_epi8(_mm_and_si128(ma, mb)) != 0xFFFF) break;
        _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_packs_epi32(a, b));
    }
    for (; i + 4u <= limit; i += 4u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(src + i));
        __m128i m = _mm_cmpeq_epi32(_mm_and_si128(a, mask128), zero);
        if (_mm_movemask_epi8(m) != 0xFFFF) break;
        _mm_storel_epi64((__m128i*)(void*)(dst + i), _mm_packs_epi32(a, zero));
    }
#endif
#if L10N_HAS_NEON
    for (; i + 8u <= limit; i += 8u) {
        uint32x4_t a = vld1q_u32(src + i);
        uint32x4_t b = vld1q_u32(src + i + 4u);
        if (vmaxvq_u32(vmaxq_u32(a, b)) >= 0x80u) break;
        vst1q_u16(dst + i, vcombine_u16(vqmovn_u32(a), vqmovn_u32(b)));
    }
    for (; i + 4u <= limit; i += 4u) {
        uint32x4_t a = vld1q_u32(src + i);
        if (vmaxvq_u32(a) >= 0x80u) break;
        vst1_u16(dst + i, vqmovn_u32(a));
    }
#endif
    for (; i < limit; i++) {
        u32 c = src[i];
        if (c >= 0x80u) break;
        dst[i] = (u16)c;
    }
    return i;
}

static L10N_ALWAYS_INLINE u32 l10n_zlen_u16(const u16* s, u32 limit)
{
    u32 i = 0;
#if L10N_HAS_AVX2
    const __m256i zero256 = _mm256_setzero_si256();
    for (; i + 32u <= limit; i += 32u) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(const void*)(s + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(const void*)(s + i + 16u));
        __m256i eqa = _mm256_cmpeq_epi16(a, zero256);
        __m256i eqb = _mm256_cmpeq_epi16(b, zero256);
        u32 m = (u32)_mm256_movemask_epi8(_mm256_or_si256(eqa, eqb));
        if (m) {
            u32 ma = (u32)_mm256_movemask_epi8(eqa);
            if (ma) return i + (l10n_ctz32(ma) >> 1);
            return i + 16u + (l10n_ctz32((u32)_mm256_movemask_epi8(eqb)) >> 1);
        }
    }
    for (; i + 16u <= limit; i += 16u) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(const void*)(s + i));
        __m256i eq = _mm256_cmpeq_epi16(v, zero256);
        u32 m = (u32)_mm256_movemask_epi8(eq);
        if (m) return i + (l10n_ctz32(m) >> 1);
    }
#endif
#if L10N_HAS_SSE2
    const __m128i zero128 = _mm_setzero_si128();
    for (; i + 8u <= limit; i += 8u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(s + i));
        __m128i eq = _mm_cmpeq_epi16(v, zero128);
        u32 m = (u32)_mm_movemask_epi8(eq);
        if (m) return i + (l10n_ctz32(m) >> 1);
    }
#endif
#if L10N_HAS_NEON
    for (; i + 8u <= limit; i += 8u) {
        uint16x8_t v = vld1q_u16(s + i);
        if (vminvq_u16(v) == 0u) {
            while (s[i] != 0) i++;
            return i;
        }
    }
#endif
    for (; i + 4u <= limit; i += 4u) {
        u64 w;
        memcpy(&w, s + i, sizeof(w));
        u64 z = ~((((w & 0x7FFF7FFF7FFF7FFFULL) + 0x7FFF7FFF7FFF7FFFULL)
                    | w) | 0x7FFF7FFF7FFF7FFFULL);
        if (z & 0x8000800080008000ULL) {
            while (s[i] != 0) i++;
            return i;
        }
    }
    while (i < limit && s[i] != 0) i++;
    return i;
}

/* ---------------------------------------------------------------------------
 * UTF-8 <-> UTF-16
 * -----------------------------------------------------------------------*/

s32 UTF8toUTF16(const u8* utf8, u32 utf8_len,
                u16* utf16, u32* utf16_len)
{
    if (!utf8 || !utf16 || !utf16_len)
        return (s32)CELL_L10N_ERROR_INVALID_PARAM;

    u32 out_max = *utf16_len;
    u32 out_pos = 0;
    u32 in_pos = 0;

    while (in_pos < utf8_len) {
        u8 b = utf8[in_pos];
        if (L10N_LIKELY(b < 0x80)) {
            u32 avail = out_max - out_pos;
            if (L10N_UNLIKELY(avail == 0))
                return (s32)CELL_L10N_ERROR_INSUFFICIENT;
            u32 run = utf8_len - in_pos;
            if (run > avail) run = avail;
            u32 n = l10n_ascii_widen_u8_u16(utf16 + out_pos, utf8 + in_pos, run);
            in_pos += n;
            out_pos += n;
            continue;
        }

        u32 cp;
        int consumed = decode_utf8(utf8 + in_pos, utf8_len - in_pos, &cp);
        if (L10N_UNLIKELY(consumed == 0))
            return (s32)CELL_L10N_ERROR_ILLEGAL_SEQUENCE;

        int written = encode_utf16(cp, utf16 + out_pos, out_max - out_pos);
        if (L10N_UNLIKELY(written == 0))
            return (s32)CELL_L10N_ERROR_INSUFFICIENT;

        in_pos += (u32)consumed;
        out_pos += (u32)written;
    }

    *utf16_len = out_pos;
    return CELL_OK;
}

s32 UTF16toUTF8(const u16* utf16, u32 utf16_len,
                u8* utf8, u32* utf8_len)
{
    if (!utf16 || !utf8 || !utf8_len)
        return (s32)CELL_L10N_ERROR_INVALID_PARAM;

    u32 out_max = *utf8_len;
    u32 out_pos = 0;
    u32 in_pos = 0;

    while (in_pos < utf16_len) {
        u16 w = utf16[in_pos];
        if (L10N_LIKELY(w < 0x80)) {
            u32 avail = out_max - out_pos;
            if (L10N_UNLIKELY(avail == 0))
                return (s32)CELL_L10N_ERROR_INSUFFICIENT;
            u32 run = utf16_len - in_pos;
            if (run > avail) run = avail;
            u32 n = l10n_ascii_narrow_u16_u8(utf8 + out_pos, utf16 + in_pos, run);
            in_pos += n;
            out_pos += n;
            continue;
        }

        u32 cp;
        int consumed = decode_utf16(utf16 + in_pos, utf16_len - in_pos, &cp);
        if (L10N_UNLIKELY(consumed == 0))
            return (s32)CELL_L10N_ERROR_ILLEGAL_SEQUENCE;

        int written = encode_utf8(cp, utf8 + out_pos, out_max - out_pos);
        if (L10N_UNLIKELY(written == 0))
            return (s32)CELL_L10N_ERROR_INSUFFICIENT;

        in_pos += (u32)consumed;
        out_pos += (u32)written;
    }

    *utf8_len = out_pos;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * UTF-8 <-> UTF-32
 * -----------------------------------------------------------------------*/

s32 UTF8toUTF32(const u8* utf8, u32 utf8_len,
                u32* utf32, u32* utf32_len)
{
    if (!utf8 || !utf32 || !utf32_len)
        return (s32)CELL_L10N_ERROR_INVALID_PARAM;

    u32 out_max = *utf32_len;
    u32 out_pos = 0;
    u32 in_pos = 0;

    while (in_pos < utf8_len) {
        u8 b = utf8[in_pos];
        if (L10N_LIKELY(b < 0x80)) {
            u32 avail = out_max - out_pos;
            if (L10N_UNLIKELY(avail == 0))
                return (s32)CELL_L10N_ERROR_INSUFFICIENT;
            u32 run = utf8_len - in_pos;
            if (run > avail) run = avail;
            u32 n = l10n_ascii_widen_u8_u32(utf32 + out_pos, utf8 + in_pos, run);
            in_pos += n;
            out_pos += n;
            continue;
        }

        u32 cp;
        int consumed = decode_utf8(utf8 + in_pos, utf8_len - in_pos, &cp);
        if (L10N_UNLIKELY(consumed == 0))
            return (s32)CELL_L10N_ERROR_ILLEGAL_SEQUENCE;

        if (L10N_UNLIKELY(out_pos >= out_max))
            return (s32)CELL_L10N_ERROR_INSUFFICIENT;

        utf32[out_pos++] = cp;
        in_pos += (u32)consumed;
    }

    *utf32_len = out_pos;
    return CELL_OK;
}

s32 UTF32toUTF8(const u32* utf32, u32 utf32_len,
                u8* utf8, u32* utf8_len)
{
    if (!utf32 || !utf8 || !utf8_len)
        return (s32)CELL_L10N_ERROR_INVALID_PARAM;

    u32 out_max = *utf8_len;
    u32 out_pos = 0;
    u32 i = 0;

    while (i < utf32_len) {
        u32 cp = utf32[i];
        if (L10N_LIKELY(cp < 0x80)) {
            u32 avail = out_max - out_pos;
            if (L10N_UNLIKELY(avail == 0))
                return (s32)CELL_L10N_ERROR_INSUFFICIENT;
            u32 run = utf32_len - i;
            if (run > avail) run = avail;
            u32 n = l10n_ascii_narrow_u32_u8(utf8 + out_pos, utf32 + i, run);
            out_pos += n;
            i += n;
            continue;
        }

        int written = encode_utf8(cp, utf8 + out_pos, out_max - out_pos);
        if (L10N_UNLIKELY(written == 0))
            return (s32)CELL_L10N_ERROR_INSUFFICIENT;
        out_pos += (u32)written;
        i++;
    }

    *utf8_len = out_pos;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * UTF-16 <-> UTF-32
 * -----------------------------------------------------------------------*/

s32 UTF16toUTF32(const u16* utf16, u32 utf16_len,
                 u32* utf32, u32* utf32_len)
{
    if (!utf16 || !utf32 || !utf32_len)
        return (s32)CELL_L10N_ERROR_INVALID_PARAM;

    u32 out_max = *utf32_len;
    u32 out_pos = 0;
    u32 in_pos = 0;

    while (in_pos < utf16_len) {
        u16 w = utf16[in_pos];
        if (L10N_LIKELY(w < 0x80)) {
            u32 avail = out_max - out_pos;
            if (L10N_UNLIKELY(avail == 0))
                return (s32)CELL_L10N_ERROR_INSUFFICIENT;
            u32 run = utf16_len - in_pos;
            if (run > avail) run = avail;
            u32 n = l10n_ascii_widen_u16_u32(utf32 + out_pos, utf16 + in_pos, run);
            in_pos += n;
            out_pos += n;
            continue;
        }

        u32 cp;
        int consumed = decode_utf16(utf16 + in_pos, utf16_len - in_pos, &cp);
        if (L10N_UNLIKELY(consumed == 0))
            return (s32)CELL_L10N_ERROR_ILLEGAL_SEQUENCE;

        if (L10N_UNLIKELY(out_pos >= out_max))
            return (s32)CELL_L10N_ERROR_INSUFFICIENT;

        utf32[out_pos++] = cp;
        in_pos += (u32)consumed;
    }

    *utf32_len = out_pos;
    return CELL_OK;
}

s32 UTF32toUTF16(const u32* utf32, u32 utf32_len,
                 u16* utf16, u32* utf16_len)
{
    if (!utf32 || !utf16 || !utf16_len)
        return (s32)CELL_L10N_ERROR_INVALID_PARAM;

    u32 out_max = *utf16_len;
    u32 out_pos = 0;
    u32 i = 0;

    while (i < utf32_len) {
        u32 cp = utf32[i];
        if (L10N_LIKELY(cp < 0x80)) {
            u32 avail = out_max - out_pos;
            if (L10N_UNLIKELY(avail == 0))
                return (s32)CELL_L10N_ERROR_INSUFFICIENT;
            u32 run = utf32_len - i;
            if (run > avail) run = avail;
            u32 n = l10n_ascii_narrow_u32_u16(utf16 + out_pos, utf32 + i, run);
            out_pos += n;
            i += n;
            continue;
        }

        int written = encode_utf16(cp, utf16 + out_pos, out_max - out_pos);
        if (L10N_UNLIKELY(written == 0))
            return (s32)CELL_L10N_ERROR_INSUFFICIENT;
        out_pos += (u32)written;
        i++;
    }

    *utf16_len = out_pos;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * UCS-2 (BMP-only subset of UTF-16, no surrogates)
 * -----------------------------------------------------------------------*/

s32 UTF8toUCS2(const u8* utf8, u32 utf8_len,
               u16* ucs2, u32* ucs2_len)
{
    if (!utf8 || !ucs2 || !ucs2_len)
        return (s32)CELL_L10N_ERROR_INVALID_PARAM;

    u32 out_max = *ucs2_len;
    u32 out_pos = 0;
    u32 in_pos = 0;

    while (in_pos < utf8_len) {
        u8 b = utf8[in_pos];
        if (L10N_LIKELY(b < 0x80)) {
            u32 avail = out_max - out_pos;
            if (L10N_UNLIKELY(avail == 0))
                return (s32)CELL_L10N_ERROR_INSUFFICIENT;
            u32 run = utf8_len - in_pos;
            if (run > avail) run = avail;
            u32 n = l10n_ascii_widen_u8_u16(ucs2 + out_pos, utf8 + in_pos, run);
            in_pos += n;
            out_pos += n;
            continue;
        }

        u32 cp;
        int consumed = decode_utf8(utf8 + in_pos, utf8_len - in_pos, &cp);
        if (L10N_UNLIKELY(consumed == 0))
            return (s32)CELL_L10N_ERROR_ILLEGAL_SEQUENCE;

        if (L10N_UNLIKELY(cp > 0xFFFF))
            return (s32)CELL_L10N_ERROR_ILLEGAL_SEQUENCE;

        if (L10N_UNLIKELY(out_pos >= out_max))
            return (s32)CELL_L10N_ERROR_INSUFFICIENT;

        ucs2[out_pos++] = (u16)cp;
        in_pos += (u32)consumed;
    }

    *ucs2_len = out_pos;
    return CELL_OK;
}

s32 UCS2toUTF8(const u16* ucs2, u32 ucs2_len,
               u8* utf8, u32* utf8_len)
{
    /* UCS-2 is just UTF-16 without surrogates */
    return UTF16toUTF8(ucs2, ucs2_len, utf8, utf8_len);
}

/* ---------------------------------------------------------------------------
 * String conversion (null-terminated)
 * -----------------------------------------------------------------------*/

s32 UTF8stoUTF16s(const u8* utf8, u32* utf8_len,
                  u16* utf16, u32* utf16_len)
{
    if (!utf8 || !utf8_len || !utf16 || !utf16_len)
        return (s32)CELL_L10N_ERROR_INVALID_PARAM;

    /* Find actual string length (up to *utf8_len) */
    u32 src_len = *utf8_len;
    const u8* nul = (const u8*)memchr(utf8, 0, src_len);
    if (nul)
        src_len = (u32)(nul - utf8);

    /* UTF8toUTF16 leaves the capacity untouched on failure and writes the
     * produced unit count on success, so the caller's output pointer can be
     * used directly without an addressable stack temporary. */
    u32 dst_cap = *utf16_len;
    s32 rc = UTF8toUTF16(utf8, src_len, utf16, utf16_len);
    if (rc != CELL_OK) return rc;

    /* Null-terminate if space available */
    if (*utf16_len < dst_cap)
        utf16[*utf16_len] = 0;

    *utf8_len = src_len;
    return CELL_OK;
}

s32 UTF16stoUTF8s(const u16* utf16, u32* utf16_len,
                  u8* utf8, u32* utf8_len)
{
    if (!utf16 || !utf16_len || !utf8 || !utf8_len)
        return (s32)CELL_L10N_ERROR_INVALID_PARAM;

    u32 src_len = l10n_zlen_u16(utf16, *utf16_len);

    u32 dst_cap = *utf8_len;
    s32 rc = UTF16toUTF8(utf16, src_len, utf8, utf8_len);
    if (rc != CELL_OK) return rc;

    if (*utf8_len < dst_cap)
        utf8[*utf8_len] = 0;

    *utf16_len = src_len;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Size queries
 * -----------------------------------------------------------------------*/

s32 UTF8toUTF16Size(const u8* utf8, u32 utf8_len, u32* out_size)
{
    if (!utf8 || !out_size)
        return (s32)CELL_L10N_ERROR_INVALID_PARAM;

    u32 count = 0;
    u32 pos = 0;

    while (pos < utf8_len) {
        if (L10N_LIKELY(utf8[pos] < 0x80)) {
            u32 n = l10n_ascii_span_u8(utf8 + pos, utf8_len - pos);
            pos += n;
            count += n;
            continue;
        }

        u32 cp;
        int consumed = decode_utf8(utf8 + pos, utf8_len - pos, &cp);
        if (L10N_UNLIKELY(consumed == 0))
            return (s32)CELL_L10N_ERROR_ILLEGAL_SEQUENCE;
        pos += (u32)consumed;
        count += (cp >= 0x10000) ? 2 : 1;
    }

    *out_size = count;
    return CELL_OK;
}

s32 UTF16toUTF8Size(const u16* utf16, u32 utf16_len, u32* out_size)
{
    if (!utf16 || !out_size)
        return (s32)CELL_L10N_ERROR_INVALID_PARAM;

    u32 count = 0;
    u32 pos = 0;

    while (pos < utf16_len) {
        if (L10N_LIKELY(utf16[pos] < 0x80)) {
            u32 n = l10n_ascii_span_u16(utf16 + pos, utf16_len - pos);
            pos += n;
            count += n;
            continue;
        }

        u32 cp;
        int consumed = decode_utf16(utf16 + pos, utf16_len - pos, &cp);
        if (L10N_UNLIKELY(consumed == 0))
            return (s32)CELL_L10N_ERROR_ILLEGAL_SEQUENCE;
        pos += (u32)consumed;

        if (cp < 0x80) count += 1;
        else if (cp < 0x800) count += 2;
        else if (cp < 0x10000) count += 3;
        else count += 4;
    }

    *out_size = count;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Codepoint length queries
 * -----------------------------------------------------------------------*/

s32 UTF8Len(const u8* utf8)
{
    if (!utf8) return 0;

    u8 b = utf8[0];
    if (b < 0x80) return 1;
    if ((b & 0xE0) == 0xC0) return 2;
    if ((b & 0xF0) == 0xE0) return 3;
    if ((b & 0xF8) == 0xF0) return 4;
    return 0; /* invalid */
}

s32 UTF16Len(const u16* utf16)
{
    if (!utf16) return 0;

    u16 w = utf16[0];
    if (w >= 0xD800 && w <= 0xDBFF) return 2; /* surrogate pair */
    return 1;
}

/* ---------------------------------------------------------------------------
 * Generic converter interface
 * -----------------------------------------------------------------------*/

s32 l10n_get_converter(u32 src_encoding, u32 dst_encoding)
{
    /* We support UTF-family conversions natively */
    if (src_encoding <= L10N_UCS2 && dst_encoding <= L10N_UCS2)
        return CELL_OK;

    /* ASCII <-> UTF-8 is trivial */
    if ((src_encoding == L10N_ASCII && dst_encoding == L10N_UTF8) ||
        (src_encoding == L10N_UTF8 && dst_encoding == L10N_ASCII))
        return CELL_OK;

    /* ISO-8859-1 <-> UTF conversions */
    if (src_encoding == L10N_ISO_8859_1 && dst_encoding <= L10N_UCS2)
        return CELL_OK;
    if (src_encoding <= L10N_UCS2 && dst_encoding == L10N_ISO_8859_1)
        return CELL_OK;

    if (L10N_UNLIKELY(l10n_trace_on()))
        l10n_trace_unsupported_converter(src_encoding, dst_encoding);
    return (s32)CELL_L10N_ERROR_NOT_SUPPORTED;
}

/* Outlined Latin-1 paths keep the l10n_convert dispatcher compact. */
static L10N_OUTLINE s32 l10n_latin1_to_utf8(
    const u8* s, u32 src_len, u8* d, u32 dst_max, u32* dst_len)
{
    u32 out_pos = 0;
    u32 i = 0;
    while (i < src_len) {
        u8 c = s[i];
        if (L10N_LIKELY(c < 0x80)) {
            u32 avail = dst_max - out_pos;
            if (L10N_UNLIKELY(avail == 0))
                return (s32)CELL_L10N_ERROR_INSUFFICIENT;
            u32 run = src_len - i;
            if (run > avail) run = avail;
            u32 n = l10n_ascii_copy_u8(d + out_pos, s + i, run);
            out_pos += n;
            i += n;
            continue;
        }
        int w = encode_utf8(c, d + out_pos, dst_max - out_pos);
        if (L10N_UNLIKELY(w == 0))
            return (s32)CELL_L10N_ERROR_INSUFFICIENT;
        out_pos += (u32)w;
        i++;
    }
    *dst_len = out_pos;
    return CELL_OK;
}

static L10N_OUTLINE s32 l10n_latin1_to_utf16(
    const u8* s, u32 src_len, u16* d, u32 dst_max, u32* dst_len)
{
    u32 max_units = dst_max / sizeof(u16);
    u32 count = src_len < max_units ? src_len : max_units;
    /* ISO-8859-1 codepoints = Unicode codepoints */
    l10n_widen_u8_u16(d, s, count);
    *dst_len = count * sizeof(u16);
    return CELL_OK;
}

s32 l10n_convert(u32 src_encoding, const void* src, u32 src_len,
                 u32 dst_encoding, void* dst, u32 dst_max, u32* dst_len)
{
    if (!src || !dst || !dst_len)
        return (s32)CELL_L10N_ERROR_INVALID_PARAM;

    /* UTF-8 -> UTF-16 */
    if (src_encoding == L10N_UTF8 && dst_encoding == L10N_UTF16) {
        *dst_len = dst_max / sizeof(u16);
        s32 rc = UTF8toUTF16((const u8*)src, src_len,
                             (u16*)dst, dst_len);
        *dst_len *= sizeof(u16);
        return rc;
    }

    /* UTF-16 -> UTF-8 */
    if (src_encoding == L10N_UTF16 && dst_encoding == L10N_UTF8) {
        *dst_len = dst_max;
        return UTF16toUTF8((const u16*)src, src_len / sizeof(u16),
                           (u8*)dst, dst_len);
    }

    /* Same encoding - just copy */
    if (src_encoding == dst_encoding) {
        u32 copy_len = src_len < dst_max ? src_len : dst_max;
        memcpy(dst, src, copy_len);
        *dst_len = copy_len;
        return CELL_OK;
    }

    /* ASCII -> UTF-8 (identity for 7-bit) */
    if (src_encoding == L10N_ASCII && dst_encoding == L10N_UTF8) {
        u32 copy_len = src_len < dst_max ? src_len : dst_max;
        memcpy(dst, src, copy_len);
        *dst_len = copy_len;
        return CELL_OK;
    }

    /* ISO-8859-1 -> UTF-8 */
    if (src_encoding == L10N_ISO_8859_1 && dst_encoding == L10N_UTF8)
        return l10n_latin1_to_utf8((const u8*)src, src_len,
                                   (u8*)dst, dst_max, dst_len);

    /* ISO-8859-1 -> UTF-16 */
    if (src_encoding == L10N_ISO_8859_1 && dst_encoding == L10N_UTF16)
        return l10n_latin1_to_utf16((const u8*)src, src_len,
                                    (u16*)dst, dst_max, dst_len);

    if (L10N_UNLIKELY(l10n_trace_on()))
        l10n_trace_unsupported_convert(src_encoding, dst_encoding);
    return (s32)CELL_L10N_ERROR_NOT_SUPPORTED;
}

s32 l10n_convert_str(s32 src_code, const void* src, u32* src_len,
                     s32 dst_code, void* dst, u32* dst_len)
{
    if (!src || !src_len || !dst || !dst_len)
        return (s32)CELL_L10N_ERROR_INVALID_PARAM;

    u32 out_len = *dst_len;
    s32 rc = l10n_convert((u32)src_code, src, *src_len,
                          (u32)dst_code, dst, out_len, dst_len);
    return rc;
}
