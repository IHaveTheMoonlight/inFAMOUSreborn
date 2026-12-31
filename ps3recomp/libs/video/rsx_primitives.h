/*
 * ps3recomp - RSX primitive types
 *
 * Two questions every backend has to answer about a primitive, and neither is
 * host-API business:
 *
 *   - can the hardware draw it directly, or must the CPU expand it first?
 *   - which of the topologies every modern API does have does it become?
 *
 * Both were being answered separately in three places, and the three did not
 * agree. The D3D12 backend dispatched on bare numbers (`primitive == 8`) with
 * the name only in a comment. The Metal backend had its own prim_to_metal and
 * prim_needs_expansion. This header had a third set that nothing called at all
 * -- and which counted LINE_LOOP as needing conversion while leaving POLYGON
 * out, the opposite of what Metal did. Those dead helpers generated index
 * buffers, which is not how either backend actually works: both expand
 * vertices on the CPU. They are gone rather than reconciled; a third backend
 * following them would have written the wrong thing.
 */
#ifndef PS3RECOMP_RSX_PRIMITIVES_H
#define PS3RECOMP_RSX_PRIMITIVES_H

#include "rsx_commands.h"

/* Optional SIMD paths for the index emitters. Every build keeps the exact
 * scalar implementation below, and RSX_PRIM_SCALAR_ONLY forces it. */
#if !defined(RSX_PRIM_SCALAR_ONLY) && \
    (defined(__x86_64__) || defined(_M_X64) || \
     defined(__i386__) || defined(_M_IX86))
#if defined(__AVX2__) || defined(_M_AVX2)
#include <immintrin.h>
#define RSX_PRIM_AVX2 1
#define RSX_PRIM_SSE2 1
#elif defined(__SSE2__) || defined(_M_X64) || \
      (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define RSX_PRIM_SSE2 1
#endif
#endif

#if !defined(RSX_PRIM_SCALAR_ONLY) && \
    (defined(__aarch64__) || defined(_M_ARM64)) && \
    (defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64)) && \
    !defined(__AARCH64EB__)
#include <arm_neon.h>
#define RSX_PRIM_NEON 1
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Tiny classification and index-emission helpers sit directly in the draw
 * path. Force them inline on every compiler the renderer supports; the plain
 * `inline` hint is not honoured by MSVC in C mode and was left to the linker
 * at low optimisation levels. */
#if defined(_MSC_VER)
#define RSX_PRIM_ALWAYS_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define RSX_PRIM_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define RSX_PRIM_ALWAYS_INLINE inline
#endif

/* The topologies every modern host API has. A backend maps these to its own
 * enum; nothing here assumes any particular API's numbering. */
typedef enum {
    RSX_TOPOLOGY_UNSUPPORTED = 0,
    RSX_TOPOLOGY_POINTS,
    RSX_TOPOLOGY_LINES,
    RSX_TOPOLOGY_LINE_STRIP,
    RSX_TOPOLOGY_TRIANGLES,
    RSX_TOPOLOGY_TRIANGLE_STRIP
} rsx_topology;

#if defined(RSX_PRIM_NEON)
static RSX_PRIM_ALWAYS_INLINE uint32x4_t rsx_prim_neon_u32x4(
    u32 a, u32 b, u32 c, u32 d)
{
    uint32x4_t v = vdupq_n_u32(a);
    v = vsetq_lane_u32(b, v, 1);
    v = vsetq_lane_u32(c, v, 2);
    v = vsetq_lane_u32(d, v, 3);
    return v;
}
#endif

/* Does drawing this primitive require the CPU to expand it into triangles
 * first?
 *
 * Quads, quad strips, triangle fans and polygons have no equivalent on any
 * modern API, so their vertices must be re-emitted as a triangle list.
 *
 * LINE_LOOP is deliberately NOT in that set. It is a line strip plus one
 * closing edge, which is a smaller fix than a full expansion, and both
 * backends currently approximate it as a plain strip -- so saying "yes" here
 * would claim an expansion that neither performs. Whoever closes the loop
 * should revisit this, and the test says so. */
static RSX_PRIM_ALWAYS_INLINE int rsx_primitive_needs_expansion(u32 rsx_prim)
{
    /* FAN(7), QUADS(8), QUAD_STRIP(9) and POLYGON(10) are contiguous, so one
     * unsigned range test replaces the shift/mask and also rejects every
     * value outside the NV4097 primitive id space. */
    return rsx_prim - (u32)RSX_PRIMITIVE_TRIANGLE_FAN <=
           (u32)(RSX_PRIMITIVE_POLYGON - RSX_PRIMITIVE_TRIANGLE_FAN);
}

/* The topology this primitive is DRAWN as, after any expansion above.
 *
 * So the expandable types report TRIANGLES: that is what comes out of the
 * expansion, not a claim the hardware understands them. LINE_LOOP reports
 * LINE_STRIP, matching the approximation described above. */
static RSX_PRIM_ALWAYS_INLINE rsx_topology rsx_primitive_topology(u32 rsx_prim)
{
    /* Indexed by the raw NV4097 primitive id, one nibble per entry so the
     * 16-entry table lives in one immediate instead of a rodata load:
     *   0:END 0, 1:POINTS 1, 2:LINES 2, 3:LOOP 3, 4:STRIP 3,
     *   5:TRIANGLES 4, 6:STRIP 5, 7:FAN 4, 8:QUADS 4, 9:QSTRIP 4,
     *   10:POLYGON 4, 11..15:0. Values outside 0..15 are unsupported. */
    return rsx_prim < 16u
        ? (rsx_topology)((0x0000044445433210ULL >> (rsx_prim << 2)) & 0xFu)
        : RSX_TOPOLOGY_UNSUPPORTED;
}

/* Index count for a single restart-free strip/fan segment of `vertices`
 * vertices: (N-2) triangles, three indices each. */
static RSX_PRIM_ALWAYS_INLINE u32 rsx_primitive_strip_index_count(u32 vertices)
{
    return vertices >= 3u ? (vertices - 2u) * 3u : 0u;
}

/* Index count for a quad list of `vertices` vertices: floor(N/4) quads,
 * two triangles per quad. */
static RSX_PRIM_ALWAYS_INLINE u32 rsx_primitive_quad_index_count(u32 vertices)
{
    return (vertices >> 2) * 6u;
}

/* Append one strip segment's expanded triangle-list indices. `first` is the
 * absolute vertex index of the segment's first vertex, `count` its vertex
 * count. Returns the number of indices written. Pairs of triangles share
 * vertices and alternate winding, so emitting four or eight triangles at a
 * time removes the per-index parity branch and cuts loop overhead. */
static RSX_PRIM_ALWAYS_INLINE u32 rsx_primitive_emit_strip_indices(
    u32* out, u32 first, u32 count)
{
    if (count < 3u)
        return 0u;
    const u32 triangles = count - 2u;
    u32* p = out;
    u32 i = 0u;
#if defined(RSX_PRIM_AVX2)
    if (triangles >= 4u) {
        const __m256i base = _mm256_set1_epi32((int)first);
        __m256i v0 = _mm256_add_epi32(
            base, _mm256_setr_epi32(0, 1, 2, 2, 1, 3, 2, 3));
        __m256i v1 = _mm256_add_epi32(
            base, _mm256_setr_epi32(4, 4, 3, 5, 4, 5, 6, 6));
        if (triangles - i >= 8u) {
            __m256i v2 = _mm256_add_epi32(
                base, _mm256_setr_epi32(5, 7, 6, 7, 8, 8, 7, 9));
            const __m256i step8 = _mm256_set1_epi32(8);
            for (; triangles - i >= 8u; i += 8u, p += 24) {
                _mm256_storeu_si256((__m256i*)(void*)p, v0);
                _mm256_storeu_si256((__m256i*)(void*)(p + 8u), v1);
                _mm256_storeu_si256((__m256i*)(void*)(p + 16u), v2);
                v0 = _mm256_add_epi32(v0, step8);
                v1 = _mm256_add_epi32(v1, step8);
                v2 = _mm256_add_epi32(v2, step8);
            }
        }
        if (triangles - i >= 4u) {
            /* The next four triangles are the first 12 lanes of the 8-triangle
             * pattern: one 256-bit store plus one 128-bit store. */
            _mm256_storeu_si256((__m256i*)(void*)p, v0);
            _mm_storeu_si128((__m128i*)(void*)(p + 8u),
                             _mm256_castsi256_si128(v1));
            i += 4u;
            p += 12;
        }
    }
#endif
#if defined(RSX_PRIM_SSE2)
    if (triangles - i >= 2u) {
        const __m128i base = _mm_set1_epi32((int)(first + i));
        __m128i v0 = _mm_add_epi32(base, _mm_setr_epi32(0, 1, 2, 2));
        __m128i v1 = _mm_add_epi32(base, _mm_setr_epi32(1, 3, 2, 3));
#if !defined(RSX_PRIM_AVX2)
        if (triangles - i >= 4u) {
            __m128i v2 = _mm_add_epi32(base, _mm_setr_epi32(4, 4, 3, 5));
            const __m128i step4 = _mm_set1_epi32(4);
            for (; triangles - i >= 4u; i += 4u, p += 12) {
                _mm_storeu_si128((__m128i*)(void*)p, v0);
                _mm_storeu_si128((__m128i*)(void*)(p + 4u), v1);
                _mm_storeu_si128((__m128i*)(void*)(p + 8u), v2);
                v0 = _mm_add_epi32(v0, step4);
                v1 = _mm_add_epi32(v1, step4);
                v2 = _mm_add_epi32(v2, step4);
            }
        }
#endif
        if (triangles - i >= 2u) {
            /* The two-triangle tail is the first four lanes of v0 followed by
             * the low two lanes of v1. */
            _mm_storeu_si128((__m128i*)(void*)p, v0);
            _mm_storel_epi64((__m128i*)(void*)(p + 4u), v1);
            i += 2u;
            p += 6;
        }
    }
#endif
#if defined(RSX_PRIM_NEON)
    if (triangles - i >= 2u) {
        const uint32x4_t base = vdupq_n_u32(first + i);
        uint32x4_t v0 = vaddq_u32(base, rsx_prim_neon_u32x4(0, 1, 2, 2));
        uint32x4_t v1 = vaddq_u32(base, rsx_prim_neon_u32x4(1, 3, 2, 3));
        if (triangles - i >= 4u) {
            uint32x4_t v2 = vaddq_u32(base, rsx_prim_neon_u32x4(4, 4, 3, 5));
            const uint32x4_t step4 = vdupq_n_u32(4);
            for (; triangles - i >= 4u; i += 4u, p += 12) {
                vst1q_u32(p, v0);
                vst1q_u32(p + 4u, v1);
                vst1q_u32(p + 8u, v2);
                v0 = vaddq_u32(v0, step4);
                v1 = vaddq_u32(v1, step4);
                v2 = vaddq_u32(v2, step4);
            }
        }
        if (triangles - i >= 2u) {
            vst1q_u32(p, v0);
            vst1_u32(p + 4u, vget_low_u32(v1));
            i += 2u;
            p += 6;
        }
    }
#elif !defined(RSX_PRIM_SSE2)
    for (; triangles - i > 3u; i += 4u, p += 12) {
        const u32 v = first + i;
        p[0] = v;      p[1] = v + 1u; p[2] = v + 2u;
        p[3] = v + 2u; p[4] = v + 1u; p[5] = v + 3u;
        p[6] = v + 2u; p[7] = v + 3u; p[8] = v + 4u;
        p[9] = v + 4u; p[10] = v + 3u; p[11] = v + 5u;
    }
    for (; triangles - i > 1u; i += 2u, p += 6) {
        const u32 v = first + i;
        p[0] = v;      p[1] = v + 1u; p[2] = v + 2u;
        p[3] = v + 2u; p[4] = v + 1u; p[5] = v + 3u;
    }
#endif
    if (i < triangles) {
        const u32 v = first + i;
        p[0] = v; p[1] = v + 1u; p[2] = v + 2u;
    }
    return triangles * 3u;
}

/* Append one triangle-fan segment's expanded triangle-list indices. The
 * centre vertex stays fixed for the whole segment while the rim advances;
 * `t` is the 0-based triangle number (rim vertex first + 1 + t). */
static RSX_PRIM_ALWAYS_INLINE u32 rsx_primitive_emit_fan_indices(
    u32* out, u32 first, u32 count)
{
    if (count < 3u)
        return 0u;
    const u32 triangles = count - 2u;
    u32* p = out;
    u32 t = 0u;
#if defined(RSX_PRIM_AVX2)
    if (triangles >= 4u) {
        const __m256i center = _mm256_set1_epi32((int)first);
        __m256i v0 = _mm256_add_epi32(
            center, _mm256_setr_epi32(0, 1, 2, 0, 2, 3, 0, 3));
        __m256i v1 = _mm256_add_epi32(
            center, _mm256_setr_epi32(4, 0, 4, 5, 0, 5, 6, 0));
        if (triangles - t >= 8u) {
            __m256i v2 = _mm256_add_epi32(
                center, _mm256_setr_epi32(6, 7, 0, 7, 8, 0, 8, 9));
            const __m256i s0 = _mm256_setr_epi32(0, 8, 8, 0, 8, 8, 0, 8);
            const __m256i s1 = _mm256_setr_epi32(8, 0, 8, 8, 0, 8, 8, 0);
            const __m256i s2 = _mm256_setr_epi32(8, 8, 0, 8, 8, 0, 8, 8);
            for (; triangles - t >= 8u; t += 8u, p += 24) {
                _mm256_storeu_si256((__m256i*)(void*)p, v0);
                _mm256_storeu_si256((__m256i*)(void*)(p + 8u), v1);
                _mm256_storeu_si256((__m256i*)(void*)(p + 16u), v2);
                v0 = _mm256_add_epi32(v0, s0);
                v1 = _mm256_add_epi32(v1, s1);
                v2 = _mm256_add_epi32(v2, s2);
            }
        }
        if (triangles - t >= 4u) {
            _mm256_storeu_si256((__m256i*)(void*)p, v0);
            _mm_storeu_si128((__m128i*)(void*)(p + 8u),
                             _mm256_castsi256_si128(v1));
            t += 4u;
            p += 12;
        }
    }
#endif
#if defined(RSX_PRIM_SSE2)
    if (triangles - t >= 2u) {
        const __m128i center = _mm_set1_epi32((int)first);
        __m128i v0 = _mm_add_epi32(center,
            _mm_setr_epi32(0, (int)(t + 1u), (int)(t + 2u), 0));
        __m128i v1 = _mm_add_epi32(center,
            _mm_setr_epi32((int)(t + 2u), (int)(t + 3u), 0,
                           (int)(t + 3u)));
#if !defined(RSX_PRIM_AVX2)
        if (triangles - t >= 4u) {
            __m128i v2 = _mm_add_epi32(center,
                _mm_setr_epi32((int)(t + 4u), 0, (int)(t + 4u),
                               (int)(t + 5u)));
            const __m128i s0 = _mm_setr_epi32(0, 4, 4, 0);
            const __m128i s1 = _mm_setr_epi32(4, 4, 0, 4);
            const __m128i s2 = _mm_setr_epi32(4, 0, 4, 4);
            for (; triangles - t >= 4u; t += 4u, p += 12) {
                _mm_storeu_si128((__m128i*)(void*)p, v0);
                _mm_storeu_si128((__m128i*)(void*)(p + 4u), v1);
                _mm_storeu_si128((__m128i*)(void*)(p + 8u), v2);
                v0 = _mm_add_epi32(v0, s0);
                v1 = _mm_add_epi32(v1, s1);
                v2 = _mm_add_epi32(v2, s2);
            }
        }
#endif
        if (triangles - t >= 2u) {
            _mm_storeu_si128((__m128i*)(void*)p, v0);
            _mm_storel_epi64((__m128i*)(void*)(p + 4u), v1);
            t += 2u;
            p += 6;
        }
    }
#endif
#if defined(RSX_PRIM_NEON)
    if (triangles - t >= 2u) {
        const uint32x4_t center = vdupq_n_u32(first);
        uint32x4_t v0 = vaddq_u32(center,
            rsx_prim_neon_u32x4(0u, t + 1u, t + 2u, 0u));
        uint32x4_t v1 = vaddq_u32(center,
            rsx_prim_neon_u32x4(t + 2u, t + 3u, 0u, t + 3u));
        if (triangles - t >= 4u) {
            uint32x4_t v2 = vaddq_u32(center,
                rsx_prim_neon_u32x4(t + 4u, 0u, t + 4u, t + 5u));
            const uint32x4_t s0 = rsx_prim_neon_u32x4(0, 4, 4, 0);
            const uint32x4_t s1 = rsx_prim_neon_u32x4(4, 4, 0, 4);
            const uint32x4_t s2 = rsx_prim_neon_u32x4(4, 0, 4, 4);
            for (; triangles - t >= 4u; t += 4u, p += 12) {
                vst1q_u32(p, v0);
                vst1q_u32(p + 4u, v1);
                vst1q_u32(p + 8u, v2);
                v0 = vaddq_u32(v0, s0);
                v1 = vaddq_u32(v1, s1);
                v2 = vaddq_u32(v2, s2);
            }
        }
        if (triangles - t >= 2u) {
            vst1q_u32(p, v0);
            vst1_u32(p + 4u, vget_low_u32(v1));
            t += 2u;
            p += 6;
        }
    }
#elif !defined(RSX_PRIM_SSE2)
    for (; triangles - t >= 4u; t += 4u, p += 12) {
        const u32 v = first + 1u + t;
        p[0] = first; p[1] = v;      p[2] = v + 1u;
        p[3] = first; p[4] = v + 1u; p[5] = v + 2u;
        p[6] = first; p[7] = v + 2u; p[8] = v + 3u;
        p[9] = first; p[10] = v + 3u; p[11] = v + 4u;
    }
    for (; triangles - t >= 2u; t += 2u, p += 6) {
        const u32 v = first + 1u + t;
        p[0] = first; p[1] = v;      p[2] = v + 1u;
        p[3] = first; p[4] = v + 1u; p[5] = v + 2u;
    }
#endif
    if (t < triangles) {
        const u32 v = first + 1u + t;
        p[0] = first; p[1] = v; p[2] = v + 1u;
    }
    return triangles * 3u;
}

/* Append quad-list expanded triangle-list indices (two triangles per quad,
 * diagonal 0-2). SIMD handles two/four quads at a time; the scalar fallback
 * keeps four-quad unrolling for non-x86/non-ARM targets. */
static RSX_PRIM_ALWAYS_INLINE u32 rsx_primitive_emit_quad_indices(
    u32* out, u32 first_vertex, u32 vertex_count)
{
    const u32 quads = vertex_count >> 2;
    u32* p = out;
    u32 base = first_vertex;
    u32 q = 0u;
#if defined(RSX_PRIM_AVX2)
    if (quads >= 2u) {
        const __m256i b = _mm256_set1_epi32((int)first_vertex);
        __m256i v0 = _mm256_add_epi32(
            b, _mm256_setr_epi32(0, 1, 2, 2, 3, 0, 4, 5));
        __m256i v1 = _mm256_add_epi32(
            b, _mm256_setr_epi32(6, 6, 7, 4, 8, 9, 10, 10));
        if (quads - q >= 4u) {
            __m256i v2 = _mm256_add_epi32(
                b, _mm256_setr_epi32(11, 8, 12, 13, 14, 14, 15, 12));
            const __m256i step16 = _mm256_set1_epi32(16);
            for (; quads - q >= 4u; q += 4u, base += 16u, p += 24) {
                _mm256_storeu_si256((__m256i*)(void*)p, v0);
                _mm256_storeu_si256((__m256i*)(void*)(p + 8u), v1);
                _mm256_storeu_si256((__m256i*)(void*)(p + 16u), v2);
                v0 = _mm256_add_epi32(v0, step16);
                v1 = _mm256_add_epi32(v1, step16);
                v2 = _mm256_add_epi32(v2, step16);
            }
        }
        if (quads - q >= 2u) {
            _mm256_storeu_si256((__m256i*)(void*)p, v0);
            _mm_storeu_si128((__m128i*)(void*)(p + 8u),
                             _mm256_castsi256_si128(v1));
            q += 2u;
            base += 8u;
            p += 12;
        }
    }
#endif
#if defined(RSX_PRIM_SSE2)
    if (q < quads) {
        const __m128i b = _mm_set1_epi32((int)base);
        __m128i v0 = _mm_add_epi32(b, _mm_setr_epi32(0, 1, 2, 2));
        __m128i v1 = _mm_add_epi32(b, _mm_setr_epi32(3, 0, 4, 5));
#if !defined(RSX_PRIM_AVX2)
        if (quads - q >= 2u) {
            __m128i v2 = _mm_add_epi32(b, _mm_setr_epi32(6, 6, 7, 4));
            const __m128i step8 = _mm_set1_epi32(8);
            for (; quads - q >= 2u; q += 2u, base += 8u, p += 12) {
                _mm_storeu_si128((__m128i*)(void*)p, v0);
                _mm_storeu_si128((__m128i*)(void*)(p + 4u), v1);
                _mm_storeu_si128((__m128i*)(void*)(p + 8u), v2);
                v0 = _mm_add_epi32(v0, step8);
                v1 = _mm_add_epi32(v1, step8);
                v2 = _mm_add_epi32(v2, step8);
            }
        }
#endif
        if (q < quads) {
            /* One quad is the first four lanes of v0 and the low two lanes of
             * v1 ([b, b+1, b+2, b+2, b+3, b]). */
            _mm_storeu_si128((__m128i*)(void*)p, v0);
            _mm_storel_epi64((__m128i*)(void*)(p + 4u), v1);
            q += 1u;
            p += 6;
        }
    }
#endif
#if defined(RSX_PRIM_NEON)
    if (q < quads) {
        const uint32x4_t b = vdupq_n_u32(base);
        uint32x4_t v0 = vaddq_u32(b, rsx_prim_neon_u32x4(0, 1, 2, 2));
        uint32x4_t v1 = vaddq_u32(b, rsx_prim_neon_u32x4(3, 0, 4, 5));
        if (quads - q >= 2u) {
            uint32x4_t v2 = vaddq_u32(b, rsx_prim_neon_u32x4(6, 6, 7, 4));
            const uint32x4_t step8 = vdupq_n_u32(8);
            for (; quads - q >= 2u; q += 2u, base += 8u, p += 12) {
                vst1q_u32(p, v0);
                vst1q_u32(p + 4u, v1);
                vst1q_u32(p + 8u, v2);
                v0 = vaddq_u32(v0, step8);
                v1 = vaddq_u32(v1, step8);
                v2 = vaddq_u32(v2, step8);
            }
        }
        if (q < quads) {
            vst1q_u32(p, v0);
            vst1_u32(p + 4u, vget_low_u32(v1));
            q += 1u;
            p += 6;
        }
    }
#elif !defined(RSX_PRIM_SSE2)
    for (; quads - q >= 4u; q += 4u, base += 16u, p += 24) {
        p[0] = base;       p[1] = base + 1u;  p[2] = base + 2u;
        p[3] = base + 2u;  p[4] = base + 3u;  p[5] = base;
        p[6] = base + 4u;  p[7] = base + 5u;  p[8] = base + 6u;
        p[9] = base + 6u;  p[10] = base + 7u; p[11] = base + 4u;
        p[12] = base + 8u; p[13] = base + 9u; p[14] = base + 10u;
        p[15] = base + 10u; p[16] = base + 11u; p[17] = base + 8u;
        p[18] = base + 12u; p[19] = base + 13u; p[20] = base + 14u;
        p[21] = base + 14u; p[22] = base + 15u; p[23] = base + 12u;
    }
    for (; quads - q >= 2u; q += 2u, base += 8u, p += 12) {
        p[0] = base;      p[1] = base + 1u; p[2] = base + 2u;
        p[3] = base + 2u; p[4] = base + 3u; p[5] = base;
        p[6] = base + 4u; p[7] = base + 5u; p[8] = base + 6u;
        p[9] = base + 6u; p[10] = base + 7u; p[11] = base + 4u;
    }
    if (q < quads) {
        p[0] = base;      p[1] = base + 1u; p[2] = base + 2u;
        p[3] = base + 2u; p[4] = base + 3u; p[5] = base;
    }
#endif
    return quads * 6u;
}

#ifdef __cplusplus
}
#endif
#endif
