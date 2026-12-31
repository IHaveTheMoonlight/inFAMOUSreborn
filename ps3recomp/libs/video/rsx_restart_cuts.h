#ifndef PS3RECOMP_RSX_RESTART_CUTS_H
#define PS3RECOMP_RSX_RESTART_CUTS_H

#include "ps3emu/ps3types.h"

#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER)
#define RSX_CUT_FORCE_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define RSX_CUT_FORCE_INLINE inline __attribute__((always_inline))
#else
#define RSX_CUT_FORCE_INLINE inline
#endif

#if defined(__GNUC__) || defined(__clang__)
#define RSX_CUT_LIKELY(x)   __builtin_expect(!!(x), 1)
#define RSX_CUT_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define RSX_CUT_LIKELY(x)   (x)
#define RSX_CUT_UNLIKELY(x) (x)
#endif

/* Optional guarded SIMD paths for the hot no-restart index scans. Guest index
 * arrays are read as big-endian bytes, so each lane is compared against the
 * byte-swapped sentinel on little-endian x86 and little-endian AArch64 NEON.
 * Every build also has an exact portable SWAR/scalar fallback below. */
#if !defined(RSX_RESTART_SCALAR_ONLY) && \
    (defined(__x86_64__) || defined(_M_X64) || \
     defined(__i386__) || defined(_M_IX86))
#if defined(__AVX2__) || defined(_M_AVX2)
#include <immintrin.h>
#define RSX_CUT_AVX2 1
#define RSX_CUT_SSE2 1
#elif defined(__SSE2__) || defined(_M_X64) || \
      (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define RSX_CUT_SSE2 1
#endif
#endif

#if !defined(RSX_RESTART_SCALAR_ONLY) && \
    defined(__aarch64__) && defined(__ARM_NEON) && !defined(__AARCH64EB__)
#include <arm_neon.h>
#define RSX_CUT_NEON 1
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define RSX_CUT_BSWAP16(v) __builtin_bswap16(v)
#define RSX_CUT_BSWAP32(v) __builtin_bswap32(v)
#define RSX_CUT_BSWAP64(v) __builtin_bswap64(v)
#elif defined(_MSC_VER)
#define RSX_CUT_BSWAP16(v) _byteswap_ushort(v)
#define RSX_CUT_BSWAP32(v) _byteswap_ulong(v)
#define RSX_CUT_BSWAP64(v) _byteswap_uint64(v)
#else
static RSX_CUT_FORCE_INLINE u16 rsx_cut_bswap16_fallback(u16 v)
{
    return (u16)((v >> 8) | (v << 8));
}
static RSX_CUT_FORCE_INLINE u32 rsx_cut_bswap32_fallback(u32 v)
{
    return ((v >> 24) & 0xFFu) | ((v >> 8) & 0xFF00u) |
           ((v << 8) & 0xFF0000u) | ((v << 24) & 0xFF000000u);
}
static RSX_CUT_FORCE_INLINE u64 rsx_cut_bswap64_fallback(u64 v)
{
    return ((u64)rsx_cut_bswap32_fallback((u32)v) << 32) |
           (u64)rsx_cut_bswap32_fallback((u32)(v >> 32));
}
#define RSX_CUT_BSWAP16(v) rsx_cut_bswap16_fallback(v)
#define RSX_CUT_BSWAP32(v) rsx_cut_bswap32_fallback(v)
#define RSX_CUT_BSWAP64(v) rsx_cut_bswap64_fallback(v)
#endif

static RSX_CUT_FORCE_INLINE u16 rsx_cut_bswap16(u16 v)
{
    return (u16)RSX_CUT_BSWAP16(v);
}

static RSX_CUT_FORCE_INLINE u32 rsx_cut_bswap32(u32 v)
{
    return (u32)RSX_CUT_BSWAP32(v);
}

static RSX_CUT_FORCE_INLINE u64 rsx_cut_bswap64(u64 v)
{
    return (u64)RSX_CUT_BSWAP64(v);
}

static RSX_CUT_FORCE_INLINE u32 rsx_cut_ctz32(u32 v)
{
#if defined(__GNUC__) || defined(__clang__)
    return (u32)__builtin_ctz(v);
#elif defined(_MSC_VER)
    unsigned long bit = 0;
    _BitScanForward(&bit, v);
    return (u32)bit;
#else
    u32 n = 0;
    while ((v & 1u) == 0u) { v >>= 1; n++; }
    return n;
#endif
}

static RSX_CUT_FORCE_INLINE u32 rsx_cut_ctz64(u64 v)
{
#if defined(__GNUC__) || defined(__clang__)
    return (u32)__builtin_ctzll(v);
#elif defined(_MSC_VER) && defined(_M_X64)
    unsigned long bit = 0;
    _BitScanForward64(&bit, v);
    return (u32)bit;
#else
    u32 n = 0;
    while ((v & 1u) == 0u) { v >>= 1; n++; }
    return n;
#endif
}

/* Highest set bit position from the MSB; callers pass non-zero masks. SWAR
 * big-endian loads place the earliest index in the highest lane bit, so the
 * first hit is found with clz rather than ctz. */
static RSX_CUT_FORCE_INLINE u32 rsx_cut_clz64(u64 v)
{
#if defined(__GNUC__) || defined(__clang__)
    return (u32)__builtin_clzll(v);
#elif defined(_MSC_VER) && defined(_M_X64)
    unsigned long bit = 0;
    _BitScanReverse64(&bit, v);
    return 63u - (u32)bit;
#else
    u32 n = 0;
    while ((v & 0x8000000000000000ULL) == 0u) { v <<= 1; n++; }
    return n;
#endif
}

/* Guest index streams are big-endian. */
static RSX_CUT_FORCE_INLINE u16 rsx_restart_read_u16_be(const u8* p)
{
    return (u16)(((u16)p[0] << 8) | (u16)p[1]);
}

static RSX_CUT_FORCE_INLINE u32 rsx_restart_read_u32_be(const u8* p)
{
    return ((u32)p[0] << 24) | ((u32)p[1] << 16) |
           ((u32)p[2] << 8) | (u32)p[3];
}

/* Use the compiler builtin for the unaligned SWAR load so freestanding and
 * cross-target builds inline it to a single load instead of a libc call. */
#if defined(__GNUC__) || defined(__clang__)
#define RSX_CUT_MEMCPY __builtin_memcpy
#else
#define RSX_CUT_MEMCPY memcpy
#endif

/* Load eight bytes as a big-endian u64 independent of host endianness. */
static RSX_CUT_FORCE_INLINE u64 rsx_cut_load_be64(const u8* p)
{
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    u64 v;
    RSX_CUT_MEMCPY(&v, p, sizeof(v));
    return v;
#elif defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
      __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    u64 v;
    RSX_CUT_MEMCPY(&v, p, sizeof(v));
    return rsx_cut_bswap64(v);
#else
    return ((u64)p[0] << 56) | ((u64)p[1] << 48) |
           ((u64)p[2] << 40) | ((u64)p[3] << 32) |
           ((u64)p[4] << 24) | ((u64)p[5] << 16) |
           ((u64)p[6] << 8) | (u64)p[7];
#endif
}

/* Exact "any 16/32-bit lane is zero" for SWAR chunks. The add-based form does
 * not borrow across lanes, so a hit is never a false positive from a
 * neighbour lane (unlike the classic subtract form). */
static RSX_CUT_FORCE_INLINE u64 rsx_cut_swar_zero16(u64 x)
{
    return ~(((x & 0x7FFF7FFF7FFF7FFFu) + 0x7FFF7FFF7FFF7FFFu) | x) &
           0x8000800080008000ULL;
}

static RSX_CUT_FORCE_INLINE u64 rsx_cut_swar_zero32(u64 x)
{
    return ~(((x & 0x7FFFFFFF7FFFFFFFULL) + 0x7FFFFFFF7FFFFFFFULL) | x) &
           0x8000000080000000ULL;
}

#if defined(RSX_CUT_NEON)
/* Narrow a 16x8 compare result to one byte per lane so ctz gives the lane. */
static RSX_CUT_FORCE_INLINE u64 rsx_cut_neon_u16_mask(uint16x8_t eq)
{
    return (u64)vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(eq)), 0);
}

static RSX_CUT_FORCE_INLINE u64 rsx_cut_neon_u32_mask(uint32x4_t eq)
{
    return (u64)vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(eq)), 0);
}

/* Reducing max tests for any hit without widening back to a GPR mask. */
static RSX_CUT_FORCE_INLINE int rsx_cut_neon_u16_any(uint16x8_t eq)
{
    return vmaxvq_u16(eq) != 0u;
}

static RSX_CUT_FORCE_INLINE int rsx_cut_neon_u32_any(uint32x4_t eq)
{
    return vmaxvq_u32(eq) != 0u;
}

static RSX_CUT_FORCE_INLINE u32 rsx_cut_neon_u32_first(uint32x4_t eq,
                                                        u32 base)
{
    return base + (rsx_cut_ctz64(rsx_cut_neon_u32_mask(eq)) >> 4);
}
#endif

/* Core scans assume validated arguments: indices != NULL and i <= count.
 * The public wrappers check those once; the restart-cut loops then call the
 * core directly so the common no-restart path and every cut iteration do not
 * repeat the same null/width/start tests. */
static RSX_CUT_FORCE_INLINE u32 rsx_restart_find_u16_core(
    const u8* indices, u32 count, u16 want, u32 i)
{
#if defined(RSX_CUT_AVX2)
    {
        const __m256i cmp = _mm256_set1_epi16((short)rsx_cut_bswap16(want));
        for (; count - i >= 64u; i += 64u) {
            const __m256i eq0 = _mm256_cmpeq_epi16(_mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)i * 2u)), cmp);
            const __m256i eq1 = _mm256_cmpeq_epi16(_mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)(i + 16u) * 2u)), cmp);
            const __m256i eq2 = _mm256_cmpeq_epi16(_mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)(i + 32u) * 2u)), cmp);
            const __m256i eq3 = _mm256_cmpeq_epi16(_mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)(i + 48u) * 2u)), cmp);
            /* Collapse the four compares before extracting a mask so the
             * common no-restart path pays for one movemask per 64 indices;
             * the per-block masks are only recovered after a hit. */
            const __m256i any = _mm256_or_si256(
                _mm256_or_si256(eq0, eq1), _mm256_or_si256(eq2, eq3));
            if (RSX_CUT_UNLIKELY(_mm256_movemask_epi8(any) != 0)) {
                const u32 m0 = (u32)_mm256_movemask_epi8(eq0);
                if (m0)
                    return i + (rsx_cut_ctz32(m0) >> 1);
                const u32 m1 = (u32)_mm256_movemask_epi8(eq1);
                if (m1)
                    return i + 16u + (rsx_cut_ctz32(m1) >> 1);
                const u32 m2 = (u32)_mm256_movemask_epi8(eq2);
                if (m2)
                    return i + 32u + (rsx_cut_ctz32(m2) >> 1);
                return i + 48u + (rsx_cut_ctz32((u32)_mm256_movemask_epi8(eq3)) >> 1);
            }
        }
        for (; count - i >= 32u; i += 32u) {
            const __m256i eq0 = _mm256_cmpeq_epi16(_mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)i * 2u)), cmp);
            const __m256i eq1 = _mm256_cmpeq_epi16(_mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)(i + 16u) * 2u)), cmp);
            const __m256i any = _mm256_or_si256(eq0, eq1);
            if (RSX_CUT_UNLIKELY(_mm256_movemask_epi8(any) != 0)) {
                const u32 m0 = (u32)_mm256_movemask_epi8(eq0);
                if (m0)
                    return i + (rsx_cut_ctz32(m0) >> 1);
                return i + 16u +
                       (rsx_cut_ctz32((u32)_mm256_movemask_epi8(eq1)) >> 1);
            }
        }
        for (; count - i >= 16u; i += 16u) {
            const __m256i eq = _mm256_cmpeq_epi16(_mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)i * 2u)), cmp);
            const u32 mask = (u32)_mm256_movemask_epi8(eq);
            if (RSX_CUT_UNLIKELY(mask != 0u))
                return i + (rsx_cut_ctz32(mask) >> 1);
        }
    }
#endif
#if defined(RSX_CUT_SSE2)
    {
        const __m128i cmp = _mm_set1_epi16((short)rsx_cut_bswap16(want));
#if !defined(RSX_CUT_AVX2)
        for (; count - i >= 32u; i += 32u) {
            const __m128i eq0 = _mm_cmpeq_epi16(_mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)i * 2u)), cmp);
            const __m128i eq1 = _mm_cmpeq_epi16(_mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)(i + 8u) * 2u)), cmp);
            const __m128i eq2 = _mm_cmpeq_epi16(_mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)(i + 16u) * 2u)), cmp);
            const __m128i eq3 = _mm_cmpeq_epi16(_mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)(i + 24u) * 2u)), cmp);
            const __m128i any = _mm_or_si128(
                _mm_or_si128(eq0, eq1), _mm_or_si128(eq2, eq3));
            if (RSX_CUT_UNLIKELY(_mm_movemask_epi8(any) != 0)) {
                const u32 m0 = (u32)_mm_movemask_epi8(eq0);
                if (m0)
                    return i + (rsx_cut_ctz32(m0) >> 1);
                const u32 m1 = (u32)_mm_movemask_epi8(eq1);
                if (m1)
                    return i + 8u + (rsx_cut_ctz32(m1) >> 1);
                const u32 m2 = (u32)_mm_movemask_epi8(eq2);
                if (m2)
                    return i + 16u + (rsx_cut_ctz32(m2) >> 1);
                return i + 24u +
                       (rsx_cut_ctz32((u32)_mm_movemask_epi8(eq3)) >> 1);
            }
        }
        for (; count - i >= 16u; i += 16u) {
            const __m128i eq0 = _mm_cmpeq_epi16(_mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)i * 2u)), cmp);
            const __m128i eq1 = _mm_cmpeq_epi16(_mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)(i + 8u) * 2u)), cmp);
            const __m128i any = _mm_or_si128(eq0, eq1);
            if (RSX_CUT_UNLIKELY(_mm_movemask_epi8(any) != 0)) {
                const u32 m0 = (u32)_mm_movemask_epi8(eq0);
                if (m0)
                    return i + (rsx_cut_ctz32(m0) >> 1);
                return i + 8u +
                       (rsx_cut_ctz32((u32)_mm_movemask_epi8(eq1)) >> 1);
            }
        }
#endif
        for (; count - i >= 8u; i += 8u) {
            const __m128i eq = _mm_cmpeq_epi16(_mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)i * 2u)), cmp);
            const u32 mask = (u32)_mm_movemask_epi8(eq);
            if (RSX_CUT_UNLIKELY(mask != 0u))
                return i + (rsx_cut_ctz32(mask) >> 1);
        }
    }
#endif
#if defined(RSX_CUT_NEON)
    {
        const uint16x8_t cmp = vdupq_n_u16((uint16_t)rsx_cut_bswap16(want));
        for (; count - i >= 32u; i += 32u) {
            const uint16x8_t eq0 = vceqq_u16(vreinterpretq_u16_u8(
                vld1q_u8(indices + (size_t)i * 2u)), cmp);
            const uint16x8_t eq1 = vceqq_u16(vreinterpretq_u16_u8(
                vld1q_u8(indices + (size_t)(i + 8u) * 2u)), cmp);
            const uint16x8_t eq2 = vceqq_u16(vreinterpretq_u16_u8(
                vld1q_u8(indices + (size_t)(i + 16u) * 2u)), cmp);
            const uint16x8_t eq3 = vceqq_u16(vreinterpretq_u16_u8(
                vld1q_u8(indices + (size_t)(i + 24u) * 2u)), cmp);
            const uint16x8_t any = vorrq_u16(vorrq_u16(eq0, eq1),
                                             vorrq_u16(eq2, eq3));
            if (RSX_CUT_UNLIKELY(rsx_cut_neon_u16_any(any))) {
                u64 bits = rsx_cut_neon_u16_mask(eq0);
                if (bits)
                    return i + (rsx_cut_ctz64(bits) >> 3);
                bits = rsx_cut_neon_u16_mask(eq1);
                if (bits)
                    return i + 8u + (rsx_cut_ctz64(bits) >> 3);
                bits = rsx_cut_neon_u16_mask(eq2);
                if (bits)
                    return i + 16u + (rsx_cut_ctz64(bits) >> 3);
                bits = rsx_cut_neon_u16_mask(eq3);
                return i + 24u + (rsx_cut_ctz64(bits) >> 3);
            }
        }
        for (; count - i >= 16u; i += 16u) {
            const uint16x8_t eq0 = vceqq_u16(vreinterpretq_u16_u8(
                vld1q_u8(indices + (size_t)i * 2u)), cmp);
            const uint16x8_t eq1 = vceqq_u16(vreinterpretq_u16_u8(
                vld1q_u8(indices + (size_t)(i + 8u) * 2u)), cmp);
            if (RSX_CUT_UNLIKELY(rsx_cut_neon_u16_any(vorrq_u16(eq0, eq1)))) {
                u64 bits = rsx_cut_neon_u16_mask(eq0);
                if (bits)
                    return i + (rsx_cut_ctz64(bits) >> 3);
                bits = rsx_cut_neon_u16_mask(eq1);
                return i + 8u + (rsx_cut_ctz64(bits) >> 3);
            }
        }
        for (; count - i >= 8u; i += 8u) {
            const uint16x8_t eq = vceqq_u16(vreinterpretq_u16_u8(
                vld1q_u8(indices + (size_t)i * 2u)), cmp);
            if (RSX_CUT_UNLIKELY(rsx_cut_neon_u16_any(eq))) {
                const u64 bits = rsx_cut_neon_u16_mask(eq);
                return i + (rsx_cut_ctz64(bits) >> 3);
            }
        }
    }
#endif
    {
        const u64 rep = (u64)want * 0x0001000100010001ULL;
#if defined(RSX_CUT_SSE2) || defined(RSX_CUT_NEON)
        /* SIMD handled all full chunks; at most one 4-lane SWAR block and
         * three scalar lanes remain. */
        if (count - i >= 4u) {
            const u64 h = rsx_cut_swar_zero16(
                rsx_cut_load_be64(indices + (size_t)i * 2u) ^ rep);
            if (RSX_CUT_UNLIKELY(h != 0u))
                return i + (rsx_cut_clz64(h) >> 4);
            i += 4u;
        }
#else
        for (; count - i >= 8u; i += 8u) {
            const u64 h0 = rsx_cut_swar_zero16(
                rsx_cut_load_be64(indices + (size_t)i * 2u) ^ rep);
            const u64 h1 = rsx_cut_swar_zero16(
                rsx_cut_load_be64(indices + (size_t)(i + 4u) * 2u) ^ rep);
            if (RSX_CUT_UNLIKELY((h0 | h1) != 0u)) {
                if (h0)
                    return i + (rsx_cut_clz64(h0) >> 4);
                return i + 4u + (rsx_cut_clz64(h1) >> 4);
            }
        }
        for (; count - i >= 4u; i += 4u) {
            const u64 h = rsx_cut_swar_zero16(
                rsx_cut_load_be64(indices + (size_t)i * 2u) ^ rep);
            if (RSX_CUT_UNLIKELY(h != 0u))
                return i + (rsx_cut_clz64(h) >> 4);
        }
#endif
    }
    for (; i < count; i++) {
        if (rsx_restart_read_u16_be(indices + (size_t)i * 2u) == want)
            return i;
    }
    return count;
}

/* Core scan for 32-bit big-endian indices; see rsx_restart_find_u16_core. */
static RSX_CUT_FORCE_INLINE u32 rsx_restart_find_u32_core(
    const u8* indices, u32 count, u32 want, u32 i)
{
#if defined(RSX_CUT_AVX2)
    {
        const __m256i cmp = _mm256_set1_epi32((int)rsx_cut_bswap32(want));
        for (; count - i >= 32u; i += 32u) {
            const __m256i eq0 = _mm256_cmpeq_epi32(_mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)i * 4u)), cmp);
            const __m256i eq1 = _mm256_cmpeq_epi32(_mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)(i + 8u) * 4u)), cmp);
            const __m256i eq2 = _mm256_cmpeq_epi32(_mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)(i + 16u) * 4u)), cmp);
            const __m256i eq3 = _mm256_cmpeq_epi32(_mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)(i + 24u) * 4u)), cmp);
            const __m256i any = _mm256_or_si256(
                _mm256_or_si256(eq0, eq1), _mm256_or_si256(eq2, eq3));
            if (RSX_CUT_UNLIKELY(_mm256_movemask_epi8(any) != 0)) {
                const u32 m0 = (u32)_mm256_movemask_epi8(eq0);
                if (m0)
                    return i + (rsx_cut_ctz32(m0) >> 2);
                const u32 m1 = (u32)_mm256_movemask_epi8(eq1);
                if (m1)
                    return i + 8u + (rsx_cut_ctz32(m1) >> 2);
                const u32 m2 = (u32)_mm256_movemask_epi8(eq2);
                if (m2)
                    return i + 16u + (rsx_cut_ctz32(m2) >> 2);
                return i + 24u +
                       (rsx_cut_ctz32((u32)_mm256_movemask_epi8(eq3)) >> 2);
            }
        }
        for (; count - i >= 16u; i += 16u) {
            const __m256i eq0 = _mm256_cmpeq_epi32(_mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)i * 4u)), cmp);
            const __m256i eq1 = _mm256_cmpeq_epi32(_mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)(i + 8u) * 4u)), cmp);
            if (RSX_CUT_UNLIKELY(_mm256_movemask_epi8(
                    _mm256_or_si256(eq0, eq1)) != 0)) {
                const u32 m0 = (u32)_mm256_movemask_epi8(eq0);
                if (m0)
                    return i + (rsx_cut_ctz32(m0) >> 2);
                return i + 8u +
                       (rsx_cut_ctz32((u32)_mm256_movemask_epi8(eq1)) >> 2);
            }
        }
        for (; count - i >= 8u; i += 8u) {
            const __m256i eq = _mm256_cmpeq_epi32(_mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)i * 4u)), cmp);
            const u32 mask = (u32)_mm256_movemask_epi8(eq);
            if (RSX_CUT_UNLIKELY(mask != 0u))
                return i + (rsx_cut_ctz32(mask) >> 2);
        }
    }
#endif
#if defined(RSX_CUT_SSE2)
    {
        const __m128i cmp = _mm_set1_epi32((int)rsx_cut_bswap32(want));
#if !defined(RSX_CUT_AVX2)
        for (; count - i >= 16u; i += 16u) {
            const __m128i eq0 = _mm_cmpeq_epi32(_mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)i * 4u)), cmp);
            const __m128i eq1 = _mm_cmpeq_epi32(_mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)(i + 4u) * 4u)), cmp);
            const __m128i eq2 = _mm_cmpeq_epi32(_mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)(i + 8u) * 4u)), cmp);
            const __m128i eq3 = _mm_cmpeq_epi32(_mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)(i + 12u) * 4u)), cmp);
            const __m128i any = _mm_or_si128(
                _mm_or_si128(eq0, eq1), _mm_or_si128(eq2, eq3));
            if (RSX_CUT_UNLIKELY(_mm_movemask_epi8(any) != 0)) {
                const u32 m0 = (u32)_mm_movemask_epi8(eq0);
                if (m0)
                    return i + (rsx_cut_ctz32(m0) >> 2);
                const u32 m1 = (u32)_mm_movemask_epi8(eq1);
                if (m1)
                    return i + 4u + (rsx_cut_ctz32(m1) >> 2);
                const u32 m2 = (u32)_mm_movemask_epi8(eq2);
                if (m2)
                    return i + 8u + (rsx_cut_ctz32(m2) >> 2);
                return i + 12u +
                       (rsx_cut_ctz32((u32)_mm_movemask_epi8(eq3)) >> 2);
            }
        }
        for (; count - i >= 8u; i += 8u) {
            const __m128i eq0 = _mm_cmpeq_epi32(_mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)i * 4u)), cmp);
            const __m128i eq1 = _mm_cmpeq_epi32(_mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)(i + 4u) * 4u)), cmp);
            if (RSX_CUT_UNLIKELY(_mm_movemask_epi8(
                    _mm_or_si128(eq0, eq1)) != 0)) {
                const u32 m0 = (u32)_mm_movemask_epi8(eq0);
                if (m0)
                    return i + (rsx_cut_ctz32(m0) >> 2);
                return i + 4u +
                       (rsx_cut_ctz32((u32)_mm_movemask_epi8(eq1)) >> 2);
            }
        }
#endif
        for (; count - i >= 4u; i += 4u) {
            const __m128i eq = _mm_cmpeq_epi32(_mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)i * 4u)), cmp);
            const u32 mask = (u32)_mm_movemask_epi8(eq);
            if (RSX_CUT_UNLIKELY(mask != 0u))
                return i + (rsx_cut_ctz32(mask) >> 2);
        }
    }
#endif
#if defined(RSX_CUT_NEON)
    {
        const uint32x4_t cmp = vdupq_n_u32(rsx_cut_bswap32(want));
        for (; count - i >= 16u; i += 16u) {
            const uint32x4_t eq0 = vceqq_u32(vreinterpretq_u32_u8(
                vld1q_u8(indices + (size_t)i * 4u)), cmp);
            const uint32x4_t eq1 = vceqq_u32(vreinterpretq_u32_u8(
                vld1q_u8(indices + (size_t)(i + 4u) * 4u)), cmp);
            const uint32x4_t eq2 = vceqq_u32(vreinterpretq_u32_u8(
                vld1q_u8(indices + (size_t)(i + 8u) * 4u)), cmp);
            const uint32x4_t eq3 = vceqq_u32(vreinterpretq_u32_u8(
                vld1q_u8(indices + (size_t)(i + 12u) * 4u)), cmp);
            const uint32x4_t any = vorrq_u32(vorrq_u32(eq0, eq1),
                                             vorrq_u32(eq2, eq3));
            if (RSX_CUT_UNLIKELY(rsx_cut_neon_u32_any(any))) {
                if (rsx_cut_neon_u32_any(eq0))
                    return rsx_cut_neon_u32_first(eq0, i);
                if (rsx_cut_neon_u32_any(eq1))
                    return rsx_cut_neon_u32_first(eq1, i + 4u);
                if (rsx_cut_neon_u32_any(eq2))
                    return rsx_cut_neon_u32_first(eq2, i + 8u);
                return rsx_cut_neon_u32_first(eq3, i + 12u);
            }
        }
        for (; count - i >= 8u; i += 8u) {
            const uint32x4_t eq0 = vceqq_u32(vreinterpretq_u32_u8(
                vld1q_u8(indices + (size_t)i * 4u)), cmp);
            const uint32x4_t eq1 = vceqq_u32(vreinterpretq_u32_u8(
                vld1q_u8(indices + (size_t)(i + 4u) * 4u)), cmp);
            if (RSX_CUT_UNLIKELY(rsx_cut_neon_u32_any(vorrq_u32(eq0, eq1)))) {
                if (rsx_cut_neon_u32_any(eq0))
                    return rsx_cut_neon_u32_first(eq0, i);
                return rsx_cut_neon_u32_first(eq1, i + 4u);
            }
        }
        for (; count - i >= 4u; i += 4u) {
            const uint32x4_t eq = vceqq_u32(vreinterpretq_u32_u8(
                vld1q_u8(indices + (size_t)i * 4u)), cmp);
            if (RSX_CUT_UNLIKELY(rsx_cut_neon_u32_any(eq)))
                return rsx_cut_neon_u32_first(eq, i);
        }
    }
#endif
    {
        const u64 rep = ((u64)want << 32) | (u64)want;
#if defined(RSX_CUT_SSE2) || defined(RSX_CUT_NEON)
        if (count - i >= 2u) {
            const u64 h = rsx_cut_swar_zero32(
                rsx_cut_load_be64(indices + (size_t)i * 4u) ^ rep);
            if (RSX_CUT_UNLIKELY(h != 0u))
                return i + (rsx_cut_clz64(h) >> 5);
            i += 2u;
        }
#else
        for (; count - i >= 4u; i += 4u) {
            const u8* p = indices + (size_t)i * 4u;
            const u64 h0 = rsx_cut_swar_zero32(rsx_cut_load_be64(p) ^ rep);
            const u64 h1 = rsx_cut_swar_zero32(rsx_cut_load_be64(p + 8u) ^ rep);
            if (RSX_CUT_UNLIKELY((h0 | h1) != 0u)) {
                if (h0)
                    return i + (rsx_cut_clz64(h0) >> 5);
                return i + 2u + (rsx_cut_clz64(h1) >> 5);
            }
        }
        for (; count - i >= 2u; i += 2u) {
            const u64 h = rsx_cut_swar_zero32(
                rsx_cut_load_be64(indices + (size_t)i * 4u) ^ rep);
            if (RSX_CUT_UNLIKELY(h != 0u))
                return i + (rsx_cut_clz64(h) >> 5);
        }
#endif
    }
    for (; i < count; i++) {
        if (rsx_restart_read_u32_be(indices + (size_t)i * 4u) == want)
            return i;
    }
    return count;
}

/* Index of the first big-endian u16 index at or after `start` equal to
 * `restart_value`, or `count` when the run contains no restart. */
static RSX_CUT_FORCE_INLINE u32 rsx_restart_find_next_u16(
    const u8* indices, u32 count, u32 restart_value, u32 start)
{
    if (!indices || restart_value > 0xFFFFu || start >= count)
        return count;
    return rsx_restart_find_u16_core(indices, count, (u16)restart_value, start);
}

/* As rsx_restart_find_next_u16, for 32-bit big-endian indices. */
static RSX_CUT_FORCE_INLINE u32 rsx_restart_find_next_u32(
    const u8* indices, u32 count, u32 restart_value, u32 start)
{
    if (!indices || start >= count)
        return count;
    return rsx_restart_find_u32_core(indices, count, restart_value, start);
}

/* Fast presence query: false exits after one vector/SWAR pass for the common
 * draw with no primitive restarts. */
static RSX_CUT_FORCE_INLINE int rsx_restart_has_u16(
    const u8* indices, u32 count, u32 restart_value)
{
    if (!indices || restart_value > 0xFFFFu)
        return 0;
    return rsx_restart_find_u16_core(indices, count,
                                     (u16)restart_value, 0u) < count;
}

static RSX_CUT_FORCE_INLINE int rsx_restart_has_u32(
    const u8* indices, u32 count, u32 restart_value)
{
    if (!indices)
        return 0;
    return rsx_restart_find_u32_core(indices, count,
                                     restart_value, 0u) < count;
}

/* A draw may contain one primitive-restart marker for every tiny strip.
 * Keep the cut list growable instead of imposing an arbitrary per-draw cap. */
static RSX_CUT_FORCE_INLINE int rsx_restart_cut_push(u32** cuts, u32* count,
                                                     u32* capacity,
                                                     u32 vertex_offset)
{
    if (RSX_CUT_UNLIKELY(*count == *capacity)) {
        u32 next = *capacity ? *capacity * 2u : 1024u;
        if (next <= *capacity)
            return 0;
        u32* grown = (u32*)realloc(*cuts, (size_t)next * sizeof(*grown));
        if (!grown)
            return 0;
        *cuts = grown;
        *capacity = next;
    }
    (*cuts)[(*count)++] = vertex_offset;
    return 1;
}

/* Scan a contiguous big-endian u16 index run and append one cut per restart
 * sentinel. A cut records the number of non-restart indices emitted before
 * the sentinel, offset by `vertex_base` (the convention the draw engines
 * already use with rsx_restart_cut_push). Returns 1 on success (including the
 * no-restart fast path, which pushes nothing and never allocates), 0 on
 * allocation failure. `emitted`, when non-NULL, receives the non-restart
 * index count. */
static RSX_CUT_FORCE_INLINE int rsx_restart_scan_u16(
    const u8* indices, u32 count, u32 restart_value, u32 vertex_base,
    u32** cuts, u32* count_out, u32* capacity, u32* emitted)
{
    if (!count || restart_value > 0xFFFFu) {
        if (emitted) *emitted = count;
        return 1;
    }
    if (!indices)
        return 0;
    const u16 want = (u16)restart_value;
    u32 pos = rsx_restart_find_u16_core(indices, count, want, 0u);
    if (pos == count) {
        if (emitted) *emitted = count;
        return 1;
    }
    if (!cuts || !count_out || !capacity)
        return 0;
    u32 removed = 0u;
    do {
        if (!rsx_restart_cut_push(cuts, count_out, capacity,
                                  vertex_base + pos - removed))
            return 0;
        removed++;
        pos = rsx_restart_find_u16_core(indices, count, want, pos + 1u);
    } while (pos < count);
    if (emitted) *emitted = count - removed;
    return 1;
}

/* As rsx_restart_scan_u16, for 32-bit big-endian indices. */
static RSX_CUT_FORCE_INLINE int rsx_restart_scan_u32(
    const u8* indices, u32 count, u32 restart_value, u32 vertex_base,
    u32** cuts, u32* count_out, u32* capacity, u32* emitted)
{
    if (!count) {
        if (emitted) *emitted = count;
        return 1;
    }
    if (!indices)
        return 0;
    u32 pos = rsx_restart_find_u32_core(indices, count, restart_value, 0u);
    if (pos == count) {
        if (emitted) *emitted = count;
        return 1;
    }
    if (!cuts || !count_out || !capacity)
        return 0;
    u32 removed = 0u;
    do {
        if (!rsx_restart_cut_push(cuts, count_out, capacity,
                                  vertex_base + pos - removed))
            return 0;
        removed++;
        pos = rsx_restart_find_u32_core(indices, count, restart_value,
                                        pos + 1u);
    } while (pos < count);
    if (emitted) *emitted = count - removed;
    return 1;
}

/* Width-dispatching wrapper for callers holding the index-array format bit. */
static RSX_CUT_FORCE_INLINE int rsx_restart_scan(
    const u8* indices, u32 count, int index_is_u32, u32 restart_value,
    u32 vertex_base, u32** cuts, u32* count_out, u32* capacity, u32* emitted)
{
    return index_is_u32
        ? rsx_restart_scan_u32(indices, count, restart_value, vertex_base,
                               cuts, count_out, capacity, emitted)
        : rsx_restart_scan_u16(indices, count, restart_value, vertex_base,
                               cuts, count_out, capacity, emitted);
}

static RSX_CUT_FORCE_INLINE void rsx_restart_segment_bounds(
    const u32* cuts, u32 cut_count, u32 vertex_count, u32 segment,
    u32* first, u32* count)
{
    const u32 begin = segment ? cuts[segment - 1] : 0;
    const u32 end = segment < cut_count ? cuts[segment] : vertex_count;
    *first = begin;
    *count = end > begin ? end - begin : 0;
}

#endif
