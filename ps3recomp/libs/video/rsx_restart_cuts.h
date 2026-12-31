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

/* Load eight bytes as a big-endian u64 independent of host endianness. */
static RSX_CUT_FORCE_INLINE u64 rsx_cut_load_be64(const u8* p)
{
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    u64 v;
    memcpy(&v, p, sizeof(v));
    return v;
#elif defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
      __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    u64 v;
    memcpy(&v, p, sizeof(v));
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

/* Index of the first big-endian u16 index at or after `start` equal to
 * `restart_value`, or `count` when the run contains no restart. The common
 * no-restart case scans 16/8 elements per vector step and exits without ever
 * touching the cut list or taking a per-element hit branch. */
static RSX_CUT_FORCE_INLINE u32 rsx_restart_find_next_u16(
    const u8* indices, u32 count, u32 restart_value, u32 start)
{
    if (!indices || restart_value > 0xFFFFu || start >= count)
        return count;
    const u16 want = (u16)restart_value;
    u32 i = start;
#if defined(RSX_CUT_AVX2)
    {
        const __m256i cmp = _mm256_set1_epi16((short)rsx_cut_bswap16(want));
        for (; count - i >= 32u; i += 32u) {
            const __m256i v0 = _mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)i * 2u));
            const __m256i v1 = _mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)(i + 16u) * 2u));
            const u32 m0 = (u32)_mm256_movemask_epi8(
                _mm256_cmpeq_epi16(v0, cmp));
            const u32 m1 = (u32)_mm256_movemask_epi8(
                _mm256_cmpeq_epi16(v1, cmp));
            if (RSX_CUT_UNLIKELY((m0 | m1) != 0u)) {
                if (m0)
                    return i + (rsx_cut_ctz32(m0) >> 1);
                return i + 16u + (rsx_cut_ctz32(m1) >> 1);
            }
        }
        for (; count - i >= 16u; i += 16u) {
            const __m256i v = _mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)i * 2u));
            const u32 mask = (u32)_mm256_movemask_epi8(
                _mm256_cmpeq_epi16(v, cmp));
            if (RSX_CUT_UNLIKELY(mask != 0u))
                return i + (rsx_cut_ctz32(mask) >> 1);
        }
    }
#endif
#if defined(RSX_CUT_SSE2)
    {
        const __m128i cmp = _mm_set1_epi16((short)rsx_cut_bswap16(want));
        for (; count - i >= 16u; i += 16u) {
            const __m128i v0 = _mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)i * 2u));
            const __m128i v1 = _mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)(i + 8u) * 2u));
            const u32 m0 = (u32)_mm_movemask_epi8(_mm_cmpeq_epi16(v0, cmp));
            const u32 m1 = (u32)_mm_movemask_epi8(_mm_cmpeq_epi16(v1, cmp));
            if (RSX_CUT_UNLIKELY((m0 | m1) != 0u)) {
                if (m0)
                    return i + (rsx_cut_ctz32(m0) >> 1);
                return i + 8u + (rsx_cut_ctz32(m1) >> 1);
            }
        }
        for (; count - i >= 8u; i += 8u) {
            const __m128i v = _mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)i * 2u));
            const u32 mask = (u32)_mm_movemask_epi8(_mm_cmpeq_epi16(v, cmp));
            if (RSX_CUT_UNLIKELY(mask != 0u))
                return i + (rsx_cut_ctz32(mask) >> 1);
        }
    }
#endif
#if defined(RSX_CUT_NEON)
    {
        const uint16x8_t cmp = vdupq_n_u16((uint16_t)rsx_cut_bswap16(want));
        for (; count - i >= 16u; i += 16u) {
            const uint16x8_t v0 = vreinterpretq_u16_u8(
                vld1q_u8(indices + (size_t)i * 2u));
            const uint16x8_t v1 = vreinterpretq_u16_u8(
                vld1q_u8(indices + (size_t)(i + 8u) * 2u));
            const u64 b0 = (u64)vget_lane_u64(vreinterpret_u64_u8(
                vmovn_u16(vceqq_u16(v0, cmp))), 0);
            const u64 b1 = (u64)vget_lane_u64(vreinterpret_u64_u8(
                vmovn_u16(vceqq_u16(v1, cmp))), 0);
            if (RSX_CUT_UNLIKELY((b0 | b1) != 0u)) {
                if (b0)
                    return i + (rsx_cut_ctz64(b0) >> 3);
                return i + 8u + (rsx_cut_ctz64(b1) >> 3);
            }
        }
        for (; count - i >= 8u; i += 8u) {
            const uint16x8_t v = vreinterpretq_u16_u8(
                vld1q_u8(indices + (size_t)i * 2u));
            const u64 bits = (u64)vget_lane_u64(vreinterpret_u64_u8(
                vmovn_u16(vceqq_u16(v, cmp))), 0);
            if (RSX_CUT_UNLIKELY(bits != 0u))
                return i + (rsx_cut_ctz64(bits) >> 3);
        }
    }
#endif
    {
        const u64 rep = (u64)want * 0x0001000100010001ULL;
        for (; count - i >= 8u; i += 8u) {
            const u64 x0 = rsx_cut_load_be64(indices + (size_t)i * 2u) ^ rep;
            const u64 x1 = rsx_cut_load_be64(
                indices + (size_t)(i + 4u) * 2u) ^ rep;
            if (RSX_CUT_UNLIKELY((rsx_cut_swar_zero16(x0) |
                                  rsx_cut_swar_zero16(x1)) != 0u)) {
                for (u32 k = 0; k < 8u; k++) {
                    if (rsx_restart_read_u16_be(
                            indices + (size_t)(i + k) * 2u) == want)
                        return i + k;
                }
            }
        }
        for (; count - i >= 4u; i += 4u) {
            const u64 x = rsx_cut_load_be64(indices + (size_t)i * 2u) ^ rep;
            if (RSX_CUT_UNLIKELY(rsx_cut_swar_zero16(x) != 0u)) {
                for (u32 k = 0; k < 4u; k++) {
                    if (rsx_restart_read_u16_be(
                            indices + (size_t)(i + k) * 2u) == want)
                        return i + k;
                }
            }
        }
    }
    for (; i < count; i++) {
        if (rsx_restart_read_u16_be(indices + (size_t)i * 2u) == want)
            return i;
    }
    return count;
}

/* As rsx_restart_find_next_u16, for 32-bit big-endian indices. */
static RSX_CUT_FORCE_INLINE u32 rsx_restart_find_next_u32(
    const u8* indices, u32 count, u32 restart_value, u32 start)
{
    if (!indices || start >= count)
        return count;
    u32 i = start;
#if defined(RSX_CUT_AVX2)
    {
        const __m256i cmp = _mm256_set1_epi32(
            (int)rsx_cut_bswap32(restart_value));
        for (; count - i >= 16u; i += 16u) {
            const __m256i v0 = _mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)i * 4u));
            const __m256i v1 = _mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)(i + 8u) * 4u));
            const u32 m0 = (u32)_mm256_movemask_epi8(
                _mm256_cmpeq_epi32(v0, cmp));
            const u32 m1 = (u32)_mm256_movemask_epi8(
                _mm256_cmpeq_epi32(v1, cmp));
            if (RSX_CUT_UNLIKELY((m0 | m1) != 0u)) {
                if (m0)
                    return i + (rsx_cut_ctz32(m0) >> 2);
                return i + 8u + (rsx_cut_ctz32(m1) >> 2);
            }
        }
        for (; count - i >= 8u; i += 8u) {
            const __m256i v = _mm256_loadu_si256(
                (const __m256i*)(const void*)(indices + (size_t)i * 4u));
            const u32 mask = (u32)_mm256_movemask_epi8(
                _mm256_cmpeq_epi32(v, cmp));
            if (RSX_CUT_UNLIKELY(mask != 0u))
                return i + (rsx_cut_ctz32(mask) >> 2);
        }
    }
#endif
#if defined(RSX_CUT_SSE2)
    {
        const __m128i cmp = _mm_set1_epi32(
            (int)rsx_cut_bswap32(restart_value));
        for (; count - i >= 8u; i += 8u) {
            const __m128i v0 = _mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)i * 4u));
            const __m128i v1 = _mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)(i + 4u) * 4u));
            const u32 m0 = (u32)_mm_movemask_epi8(_mm_cmpeq_epi32(v0, cmp));
            const u32 m1 = (u32)_mm_movemask_epi8(_mm_cmpeq_epi32(v1, cmp));
            if (RSX_CUT_UNLIKELY((m0 | m1) != 0u)) {
                if (m0)
                    return i + (rsx_cut_ctz32(m0) >> 2);
                return i + 4u + (rsx_cut_ctz32(m1) >> 2);
            }
        }
        for (; count - i >= 4u; i += 4u) {
            const __m128i v = _mm_loadu_si128(
                (const __m128i*)(const void*)(indices + (size_t)i * 4u));
            const u32 mask = (u32)_mm_movemask_epi8(_mm_cmpeq_epi32(v, cmp));
            if (RSX_CUT_UNLIKELY(mask != 0u))
                return i + (rsx_cut_ctz32(mask) >> 2);
        }
    }
#endif
#if defined(RSX_CUT_NEON)
    {
        const uint32x4_t cmp = vdupq_n_u32(rsx_cut_bswap32(restart_value));
        for (; count - i >= 8u; i += 8u) {
            const uint32x4_t v0 = vreinterpretq_u32_u8(
                vld1q_u8(indices + (size_t)i * 4u));
            const uint32x4_t v1 = vreinterpretq_u32_u8(
                vld1q_u8(indices + (size_t)(i + 4u) * 4u));
            const uint64x2_t q0 = vreinterpretq_u64_u32(vceqq_u32(v0, cmp));
            const uint64x2_t q1 = vreinterpretq_u64_u32(vceqq_u32(v1, cmp));
            const u64 l0 = (u64)vgetq_lane_u64(q0, 0);
            const u64 h0 = (u64)vgetq_lane_u64(q0, 1);
            const u64 l1 = (u64)vgetq_lane_u64(q1, 0);
            const u64 h1 = (u64)vgetq_lane_u64(q1, 1);
            if (RSX_CUT_UNLIKELY((l0 | h0 | l1 | h1) != 0u)) {
                if (l0) return i + (rsx_cut_ctz64(l0) >> 5);
                if (h0) return i + 2u + (rsx_cut_ctz64(h0) >> 5);
                if (l1) return i + 4u + (rsx_cut_ctz64(l1) >> 5);
                return i + 6u + (rsx_cut_ctz64(h1) >> 5);
            }
        }
        for (; count - i >= 4u; i += 4u) {
            const uint32x4_t v = vreinterpretq_u32_u8(
                vld1q_u8(indices + (size_t)i * 4u));
            const uint64x2_t q = vreinterpretq_u64_u32(vceqq_u32(v, cmp));
            const u64 lo = (u64)vgetq_lane_u64(q, 0);
            const u64 hi = (u64)vgetq_lane_u64(q, 1);
            if (RSX_CUT_UNLIKELY((lo | hi) != 0u)) {
                if (lo) return i + (rsx_cut_ctz64(lo) >> 5);
                return i + 2u + (rsx_cut_ctz64(hi) >> 5);
            }
        }
    }
#endif
    {
        const u64 rep = ((u64)restart_value << 32) | (u64)restart_value;
        for (; count - i >= 4u; i += 4u) {
            const u8* p = indices + (size_t)i * 4u;
            const u64 x0 = rsx_cut_load_be64(p) ^ rep;
            const u64 x1 = rsx_cut_load_be64(p + 8u) ^ rep;
            if (RSX_CUT_UNLIKELY((rsx_cut_swar_zero32(x0) |
                                  rsx_cut_swar_zero32(x1)) != 0u)) {
                for (u32 k = 0; k < 4u; k++) {
                    if (rsx_restart_read_u32_be(p + k * 4u) == restart_value)
                        return i + k;
                }
            }
        }
    }
    for (; i < count; i++) {
        if (rsx_restart_read_u32_be(indices + (size_t)i * 4u) == restart_value)
            return i;
    }
    return count;
}

/* Fast presence query: false exits after one vector/SWAR pass for the common
 * draw with no primitive restarts. */
static RSX_CUT_FORCE_INLINE int rsx_restart_has_u16(
    const u8* indices, u32 count, u32 restart_value)
{
    return rsx_restart_find_next_u16(indices, count, restart_value, 0u) < count;
}

static RSX_CUT_FORCE_INLINE int rsx_restart_has_u32(
    const u8* indices, u32 count, u32 restart_value)
{
    return rsx_restart_find_next_u32(indices, count, restart_value, 0u) < count;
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
    u32 pos = rsx_restart_find_next_u16(indices, count, restart_value, 0u);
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
        pos = rsx_restart_find_next_u16(indices, count, restart_value,
                                        pos + 1u);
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
    u32 pos = rsx_restart_find_next_u32(indices, count, restart_value, 0u);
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
        pos = rsx_restart_find_next_u32(indices, count, restart_value,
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
