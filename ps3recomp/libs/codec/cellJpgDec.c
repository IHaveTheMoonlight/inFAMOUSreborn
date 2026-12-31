/*
 * ps3recomp - cellJpgDec HLE implementation
 *
 * Real JPEG decoding using stb_image.h.
 * Guest memory is accessed through vm_base (host_ptr = vm_base + guest_addr).
 * PS3 file paths are translated through cellfs_translate_path().
 *
 * NOTE: STB_IMAGE_IMPLEMENTATION is defined in cellPngDec.c.
 *       This file only includes stb_image.h for the declarations.
 *       You must vendor stb_image.h at libs/codec/stb_image.h.
 */

#include "cellJpgDec.h"
#include "cellFs.h"
#include "ps3emu/blood_hybrid.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../../runtime/ppu/ppu_memory.h"   /* vm_write32 (BE store into guest) */
#include <stddef.h>   /* offsetof */

#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
  #define JPGDEC_BIG_ENDIAN 1
#else
  #define JPGDEC_BIG_ENDIAN 0
#endif

#if !JPGDEC_BIG_ENDIAN && (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX2__)
  #include <immintrin.h>
  #define JPGDEC_AVX2  1
  #define JPGDEC_SSSE3 1
#elif !JPGDEC_BIG_ENDIAN && (defined(_M_X64) || defined(__x86_64__)) && defined(__SSE4_1__)
  #include <smmintrin.h>
  #define JPGDEC_SSSE3 1
#elif !JPGDEC_BIG_ENDIAN && (defined(_M_X64) || defined(__x86_64__)) && defined(__SSSE3__)
  #include <tmmintrin.h>
  #define JPGDEC_SSSE3 1
#elif !JPGDEC_BIG_ENDIAN && (defined(__SSE2__) || defined(_M_X64) || \
                             (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
  #include <emmintrin.h>
  #define JPGDEC_SSE2 1
#endif

#if !JPGDEC_BIG_ENDIAN && (defined(_M_ARM64) || \
    (defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))))
  #include <arm_neon.h>
  #define JPGDEC_NEON 1
#endif

#if defined(__GNUC__) || defined(__clang__)
  #define JPGDEC_ALWAYS_INLINE inline __attribute__((always_inline))
  #define JPGDEC_NOINLINE __attribute__((noinline))
#else
  #define JPGDEC_ALWAYS_INLINE inline
  #define JPGDEC_NOINLINE
#endif

#if JPGDEC_BIG_ENDIAN
static inline u32 jpgdec_argb_word(u32 v) { return (v >> 8) | (v << 24); }
#else
static inline u32 jpgdec_argb_word(u32 v) { return (v << 8) | (v >> 24); }
#endif

#if defined(JPGDEC_NEON)
static const u8 jpgdec_neon_rgba_argb[16] = {
    3, 0, 1, 2,   7, 4, 5, 6,  11, 8, 9, 10,  15, 12, 13, 14
};
#endif

#if defined(JPGDEC_AVX2)
static JPGDEC_ALWAYS_INLINE void jpgdec_swizzle_block(u8* dst, const u8* src,
                                                       __m256i shuf)
{
    __m256i v0 = _mm256_loadu_si256((const __m256i*)(src));
    __m256i v1 = _mm256_loadu_si256((const __m256i*)(src + 32u));
    __m256i v2 = _mm256_loadu_si256((const __m256i*)(src + 64u));
    __m256i v3 = _mm256_loadu_si256((const __m256i*)(src + 96u));
    __m256i v4 = _mm256_loadu_si256((const __m256i*)(src + 128u));
    __m256i v5 = _mm256_loadu_si256((const __m256i*)(src + 160u));
    __m256i v6 = _mm256_loadu_si256((const __m256i*)(src + 192u));
    __m256i v7 = _mm256_loadu_si256((const __m256i*)(src + 224u));
    _mm256_storeu_si256((__m256i*)(dst),        _mm256_shuffle_epi8(v0, shuf));
    _mm256_storeu_si256((__m256i*)(dst + 32u),  _mm256_shuffle_epi8(v1, shuf));
    _mm256_storeu_si256((__m256i*)(dst + 64u),  _mm256_shuffle_epi8(v2, shuf));
    _mm256_storeu_si256((__m256i*)(dst + 96u),  _mm256_shuffle_epi8(v3, shuf));
    _mm256_storeu_si256((__m256i*)(dst + 128u), _mm256_shuffle_epi8(v4, shuf));
    _mm256_storeu_si256((__m256i*)(dst + 160u), _mm256_shuffle_epi8(v5, shuf));
    _mm256_storeu_si256((__m256i*)(dst + 192u), _mm256_shuffle_epi8(v6, shuf));
    _mm256_storeu_si256((__m256i*)(dst + 224u), _mm256_shuffle_epi8(v7, shuf));
}
#elif defined(JPGDEC_SSSE3)
static JPGDEC_ALWAYS_INLINE void jpgdec_swizzle_block(u8* dst, const u8* src,
                                                       __m128i shuf)
{
    __m128i v0 = _mm_loadu_si128((const __m128i*)(src));
    __m128i v1 = _mm_loadu_si128((const __m128i*)(src + 16u));
    __m128i v2 = _mm_loadu_si128((const __m128i*)(src + 32u));
    __m128i v3 = _mm_loadu_si128((const __m128i*)(src + 48u));
    __m128i v4 = _mm_loadu_si128((const __m128i*)(src + 64u));
    __m128i v5 = _mm_loadu_si128((const __m128i*)(src + 80u));
    __m128i v6 = _mm_loadu_si128((const __m128i*)(src + 96u));
    __m128i v7 = _mm_loadu_si128((const __m128i*)(src + 112u));
    _mm_storeu_si128((__m128i*)(dst),       _mm_shuffle_epi8(v0, shuf));
    _mm_storeu_si128((__m128i*)(dst + 16u), _mm_shuffle_epi8(v1, shuf));
    _mm_storeu_si128((__m128i*)(dst + 32u), _mm_shuffle_epi8(v2, shuf));
    _mm_storeu_si128((__m128i*)(dst + 48u), _mm_shuffle_epi8(v3, shuf));
    _mm_storeu_si128((__m128i*)(dst + 64u), _mm_shuffle_epi8(v4, shuf));
    _mm_storeu_si128((__m128i*)(dst + 80u), _mm_shuffle_epi8(v5, shuf));
    _mm_storeu_si128((__m128i*)(dst + 96u), _mm_shuffle_epi8(v6, shuf));
    _mm_storeu_si128((__m128i*)(dst + 112u),_mm_shuffle_epi8(v7, shuf));
}
#elif defined(JPGDEC_NEON)
static JPGDEC_ALWAYS_INLINE void jpgdec_swizzle_block(u8* dst, const u8* src,
                                                       uint8x16_t shuf)
{
    uint8x16_t v0 = vld1q_u8(src);
    uint8x16_t v1 = vld1q_u8(src + 16u);
    uint8x16_t v2 = vld1q_u8(src + 32u);
    uint8x16_t v3 = vld1q_u8(src + 48u);
    uint8x16_t v4 = vld1q_u8(src + 64u);
    uint8x16_t v5 = vld1q_u8(src + 80u);
    uint8x16_t v6 = vld1q_u8(src + 96u);
    uint8x16_t v7 = vld1q_u8(src + 112u);
    vst1q_u8(dst,       vqtbl1q_u8(v0, shuf));
    vst1q_u8(dst + 16u, vqtbl1q_u8(v1, shuf));
    vst1q_u8(dst + 32u, vqtbl1q_u8(v2, shuf));
    vst1q_u8(dst + 48u, vqtbl1q_u8(v3, shuf));
    vst1q_u8(dst + 64u, vqtbl1q_u8(v4, shuf));
    vst1q_u8(dst + 80u, vqtbl1q_u8(v5, shuf));
    vst1q_u8(dst + 96u, vqtbl1q_u8(v6, shuf));
    vst1q_u8(dst + 112u,vqtbl1q_u8(v7, shuf));
}
#elif defined(JPGDEC_SSE2)
static JPGDEC_ALWAYS_INLINE void jpgdec_swizzle_block(u8* dst, const u8* src)
{
    __m128i v0 = _mm_loadu_si128((const __m128i*)(src));
    __m128i v1 = _mm_loadu_si128((const __m128i*)(src + 16u));
    __m128i v2 = _mm_loadu_si128((const __m128i*)(src + 32u));
    __m128i v3 = _mm_loadu_si128((const __m128i*)(src + 48u));
    __m128i v4 = _mm_loadu_si128((const __m128i*)(src + 64u));
    __m128i v5 = _mm_loadu_si128((const __m128i*)(src + 80u));
    __m128i v6 = _mm_loadu_si128((const __m128i*)(src + 96u));
    __m128i v7 = _mm_loadu_si128((const __m128i*)(src + 112u));
    v0 = _mm_or_si128(_mm_slli_epi32(v0, 8), _mm_srli_epi32(v0, 24));
    v1 = _mm_or_si128(_mm_slli_epi32(v1, 8), _mm_srli_epi32(v1, 24));
    v2 = _mm_or_si128(_mm_slli_epi32(v2, 8), _mm_srli_epi32(v2, 24));
    v3 = _mm_or_si128(_mm_slli_epi32(v3, 8), _mm_srli_epi32(v3, 24));
    v4 = _mm_or_si128(_mm_slli_epi32(v4, 8), _mm_srli_epi32(v4, 24));
    v5 = _mm_or_si128(_mm_slli_epi32(v5, 8), _mm_srli_epi32(v5, 24));
    v6 = _mm_or_si128(_mm_slli_epi32(v6, 8), _mm_srli_epi32(v6, 24));
    v7 = _mm_or_si128(_mm_slli_epi32(v7, 8), _mm_srli_epi32(v7, 24));
    _mm_storeu_si128((__m128i*)(dst),        v0);
    _mm_storeu_si128((__m128i*)(dst + 16u),  v1);
    _mm_storeu_si128((__m128i*)(dst + 32u),  v2);
    _mm_storeu_si128((__m128i*)(dst + 48u),  v3);
    _mm_storeu_si128((__m128i*)(dst + 64u),  v4);
    _mm_storeu_si128((__m128i*)(dst + 80u),  v5);
    _mm_storeu_si128((__m128i*)(dst + 96u),  v6);
    _mm_storeu_si128((__m128i*)(dst + 112u), v7);
}
#endif

/* Copy RGBA pixels to ARGB (PS3 native) in a single pass. */
static void jpgdec_copy_rgba_to_argb(u8* dst, const u8* src, size_t nbytes)
{
    size_t i = 0;
#if defined(JPGDEC_AVX2)
    const __m256i shuf = _mm256_setr_epi8(
        3, 0, 1, 2,   7, 4, 5, 6,  11, 8, 9, 10,  15, 12, 13, 14,
        3, 0, 1, 2,   7, 4, 5, 6,  11, 8, 9, 10,  15, 12, 13, 14);
    for (; i + 512u <= nbytes; i += 512u) {
        jpgdec_swizzle_block(dst + i, src + i, shuf);
        jpgdec_swizzle_block(dst + i + 256u, src + i + 256u, shuf);
    }
    if (i + 256u <= nbytes) {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(src + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(src + i + 32u));
        __m256i v2 = _mm256_loadu_si256((const __m256i*)(src + i + 64u));
        __m256i v3 = _mm256_loadu_si256((const __m256i*)(src + i + 96u));
        __m256i v4 = _mm256_loadu_si256((const __m256i*)(src + i + 128u));
        __m256i v5 = _mm256_loadu_si256((const __m256i*)(src + i + 160u));
        __m256i v6 = _mm256_loadu_si256((const __m256i*)(src + i + 192u));
        __m256i v7 = _mm256_loadu_si256((const __m256i*)(src + i + 224u));
        _mm256_storeu_si256((__m256i*)(dst + i),        _mm256_shuffle_epi8(v0, shuf));
        _mm256_storeu_si256((__m256i*)(dst + i + 32u),  _mm256_shuffle_epi8(v1, shuf));
        _mm256_storeu_si256((__m256i*)(dst + i + 64u),  _mm256_shuffle_epi8(v2, shuf));
        _mm256_storeu_si256((__m256i*)(dst + i + 96u),  _mm256_shuffle_epi8(v3, shuf));
        _mm256_storeu_si256((__m256i*)(dst + i + 128u), _mm256_shuffle_epi8(v4, shuf));
        _mm256_storeu_si256((__m256i*)(dst + i + 160u), _mm256_shuffle_epi8(v5, shuf));
        _mm256_storeu_si256((__m256i*)(dst + i + 192u), _mm256_shuffle_epi8(v6, shuf));
        _mm256_storeu_si256((__m256i*)(dst + i + 224u), _mm256_shuffle_epi8(v7, shuf));
        i += 256u;
    }
    if (i + 128u <= nbytes) {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(src + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(src + i + 32u));
        __m256i v2 = _mm256_loadu_si256((const __m256i*)(src + i + 64u));
        __m256i v3 = _mm256_loadu_si256((const __m256i*)(src + i + 96u));
        _mm256_storeu_si256((__m256i*)(dst + i),        _mm256_shuffle_epi8(v0, shuf));
        _mm256_storeu_si256((__m256i*)(dst + i + 32u),  _mm256_shuffle_epi8(v1, shuf));
        _mm256_storeu_si256((__m256i*)(dst + i + 64u),  _mm256_shuffle_epi8(v2, shuf));
        _mm256_storeu_si256((__m256i*)(dst + i + 96u),  _mm256_shuffle_epi8(v3, shuf));
        i += 128u;
    }
    if (i + 64u <= nbytes) {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(src + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(src + i + 32u));
        _mm256_storeu_si256((__m256i*)(dst + i),       _mm256_shuffle_epi8(v0, shuf));
        _mm256_storeu_si256((__m256i*)(dst + i + 32u), _mm256_shuffle_epi8(v1, shuf));
        i += 64u;
    }
    if (i + 32u <= nbytes) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(src + i));
        _mm256_storeu_si256((__m256i*)(dst + i), _mm256_shuffle_epi8(v, shuf));
        i += 32u;
    }
#elif defined(JPGDEC_SSSE3)
    const __m128i shuf = _mm_setr_epi8(
        3, 0, 1, 2,   7, 4, 5, 6,  11, 8, 9, 10,  15, 12, 13, 14);
    for (; i + 256u <= nbytes; i += 256u) {
        jpgdec_swizzle_block(dst + i, src + i, shuf);
        jpgdec_swizzle_block(dst + i + 128u, src + i + 128u, shuf);
    }
    if (i + 64u <= nbytes) {
        __m128i v0 = _mm_loadu_si128((const __m128i*)(src + i));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(src + i + 16u));
        __m128i v2 = _mm_loadu_si128((const __m128i*)(src + i + 32u));
        __m128i v3 = _mm_loadu_si128((const __m128i*)(src + i + 48u));
        _mm_storeu_si128((__m128i*)(dst + i),       _mm_shuffle_epi8(v0, shuf));
        _mm_storeu_si128((__m128i*)(dst + i + 16u), _mm_shuffle_epi8(v1, shuf));
        _mm_storeu_si128((__m128i*)(dst + i + 32u), _mm_shuffle_epi8(v2, shuf));
        _mm_storeu_si128((__m128i*)(dst + i + 48u), _mm_shuffle_epi8(v3, shuf));
        i += 64u;
    }
    if (i + 32u <= nbytes) {
        __m128i v0 = _mm_loadu_si128((const __m128i*)(src + i));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(src + i + 16u));
        _mm_storeu_si128((__m128i*)(dst + i),       _mm_shuffle_epi8(v0, shuf));
        _mm_storeu_si128((__m128i*)(dst + i + 16u), _mm_shuffle_epi8(v1, shuf));
        i += 32u;
    }
    if (i + 16u <= nbytes) {
        __m128i v = _mm_loadu_si128((const __m128i*)(src + i));
        _mm_storeu_si128((__m128i*)(dst + i), _mm_shuffle_epi8(v, shuf));
        i += 16u;
    }
#elif defined(JPGDEC_NEON)
    const uint8x16_t shuf = vld1q_u8(jpgdec_neon_rgba_argb);
    for (; i + 256u <= nbytes; i += 256u) {
        jpgdec_swizzle_block(dst + i, src + i, shuf);
        jpgdec_swizzle_block(dst + i + 128u, src + i + 128u, shuf);
    }
    if (i + 64u <= nbytes) {
        uint8x16_t v0 = vld1q_u8(src + i);
        uint8x16_t v1 = vld1q_u8(src + i + 16u);
        uint8x16_t v2 = vld1q_u8(src + i + 32u);
        uint8x16_t v3 = vld1q_u8(src + i + 48u);
        vst1q_u8(dst + i,       vqtbl1q_u8(v0, shuf));
        vst1q_u8(dst + i + 16u, vqtbl1q_u8(v1, shuf));
        vst1q_u8(dst + i + 32u, vqtbl1q_u8(v2, shuf));
        vst1q_u8(dst + i + 48u, vqtbl1q_u8(v3, shuf));
        i += 64u;
    }
    if (i + 32u <= nbytes) {
        uint8x16_t v0 = vld1q_u8(src + i);
        uint8x16_t v1 = vld1q_u8(src + i + 16u);
        vst1q_u8(dst + i,       vqtbl1q_u8(v0, shuf));
        vst1q_u8(dst + i + 16u, vqtbl1q_u8(v1, shuf));
        i += 32u;
    }
    if (i + 16u <= nbytes) {
        uint8x16_t v = vld1q_u8(src + i);
        vst1q_u8(dst + i, vqtbl1q_u8(v, shuf));
        i += 16u;
    }
#elif defined(JPGDEC_SSE2)
    for (; i + 256u <= nbytes; i += 256u) {
        jpgdec_swizzle_block(dst + i, src + i);
        jpgdec_swizzle_block(dst + i + 128u, src + i + 128u);
    }
    if (i + 64u <= nbytes) {
        __m128i v0 = _mm_loadu_si128((const __m128i*)(src + i));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(src + i + 16u));
        __m128i v2 = _mm_loadu_si128((const __m128i*)(src + i + 32u));
        __m128i v3 = _mm_loadu_si128((const __m128i*)(src + i + 48u));
        v0 = _mm_or_si128(_mm_slli_epi32(v0, 8), _mm_srli_epi32(v0, 24));
        v1 = _mm_or_si128(_mm_slli_epi32(v1, 8), _mm_srli_epi32(v1, 24));
        v2 = _mm_or_si128(_mm_slli_epi32(v2, 8), _mm_srli_epi32(v2, 24));
        v3 = _mm_or_si128(_mm_slli_epi32(v3, 8), _mm_srli_epi32(v3, 24));
        _mm_storeu_si128((__m128i*)(dst + i),       v0);
        _mm_storeu_si128((__m128i*)(dst + i + 16u), v1);
        _mm_storeu_si128((__m128i*)(dst + i + 32u), v2);
        _mm_storeu_si128((__m128i*)(dst + i + 48u), v3);
        i += 64u;
    }
    if (i + 32u <= nbytes) {
        __m128i v0 = _mm_loadu_si128((const __m128i*)(src + i));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(src + i + 16u));
        v0 = _mm_or_si128(_mm_slli_epi32(v0, 8), _mm_srli_epi32(v0, 24));
        v1 = _mm_or_si128(_mm_slli_epi32(v1, 8), _mm_srli_epi32(v1, 24));
        _mm_storeu_si128((__m128i*)(dst + i),       v0);
        _mm_storeu_si128((__m128i*)(dst + i + 16u), v1);
        i += 32u;
    }
    if (i + 16u <= nbytes) {
        __m128i v = _mm_loadu_si128((const __m128i*)(src + i));
        v = _mm_or_si128(_mm_slli_epi32(v, 8), _mm_srli_epi32(v, 24));
        _mm_storeu_si128((__m128i*)(dst + i), v);
        i += 16u;
    }
#endif
#if !JPGDEC_BIG_ENDIAN
    for (; i + 8u <= nbytes; i += 8u) {
        u64 v;
        memcpy(&v, src + i, 8);
        v = ((v << 8) & 0xFFFFFF00FFFFFF00ULL) |
            ((v >> 24) & 0x000000FF000000FFULL);
        memcpy(dst + i, &v, 8);
    }
#endif
    for (; i + 4u <= nbytes; i += 4u) {
        u32 v;
        memcpy(&v, src + i, 4);
        v = jpgdec_argb_word(v);
        memcpy(dst + i, &v, 4);
    }
}

/* In-place RGBA -> ARGB swizzle for zero-copy Blood decode. */
static void jpgdec_rgba_to_argb_inplace(u8* buf, size_t nbytes)
{
    jpgdec_copy_rgba_to_argb(buf, buf, nbytes);
}

static inline int jpgdec_output_components(u32 color_space)
{
    switch (color_space) {
        case CELL_JPGDEC_GRAYSCALE: return 1;
        case CELL_JPGDEC_RGB:       return 3;
        case CELL_JPGDEC_RGBA:
        case CELL_JPGDEC_ARGB:      return 4;
        default:                    return 3;
    }
}

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables the per-call logs.
 * Resolving the env var is outlined so hot entry frames only test one int. */
static int s_jpgdec_verbose = -1;

static PPU_MEM_NOINLINE int jpgdec_trace_resolve(void)
{
    const char* e = getenv("PS3_VERBOSE");
    const int v = (e && e[0] && e[0] != '0') ? 1 : 0;
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&s_jpgdec_verbose, v, __ATOMIC_RELAXED);
#else
    s_jpgdec_verbose = v;
#endif
    return v;
}

static inline int jpgdec_trace_on(void)
{
#if defined(__GNUC__) || defined(__clang__)
    const int v = __atomic_load_n(&s_jpgdec_verbose, __ATOMIC_RELAXED);
#else
    const int v = s_jpgdec_verbose;
#endif
    if (PPU_MEM_UNLIKELY(v < 0))
        return jpgdec_trace_resolve();
    return v;
}

/* vm_base: base pointer for the PS3 guest address space */
extern uint8_t* vm_base;

/* ---------------------------------------------------------------------------
 * stb_image inclusion (declarations only — impl is in cellPngDec.c)
 * -----------------------------------------------------------------------*/
#if __has_include("stb_image.h")
  #define JPGDEC_HAS_STB 1
  #include "stb_image.h"
#elif defined(PS3RECOMP_HAS_STB_IMAGE)
  #define JPGDEC_HAS_STB 1
  #include "stb_image.h"
#else
  #define JPGDEC_HAS_STB 0
  /* stb_image.h not found — place it at libs/codec/stb_image.h */
#endif

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

#define JPGDEC_MAX_HANDLES      4
#define JPGDEC_MAX_SUBHANDLES   8

typedef struct {
    int in_use;
} JpgDecMainState;

typedef struct {
    int               in_use;
    u32               main_handle;
    CellJpgDecSrc     src;
    CellJpgDecInfo    info;
    CellJpgDecInParam in_param;
    int               header_read;
    int               param_set;
    u8*               src_data;
    u32               src_size;
    int               src_allocated;
    u32               scratch[3]; /* decoder info outputs (no stack canary) */
} JpgDecSubState;

static JpgDecMainState s_jpg_main[JPGDEC_MAX_HANDLES];
static JpgDecSubState  s_jpg_sub[JPGDEC_MAX_SUBHANDLES];

/* Outlined cold trace/error logging keeps printf formatting and argument
 * setup out of the hot codec frames. */
static PPU_MEM_NOINLINE void jpgdec_log_vm_base_null(u32 guest_addr)
{
    printf("[cellJpgDec] ERROR: vm_base is NULL, cannot translate guest addr 0x%08X\n", guest_addr);
}
static PPU_MEM_NOINLINE void jpgdec_log_translate_fail(const char* path)
{
    printf("[cellJpgDec] Cannot translate path: %s\n", path);
}
static PPU_MEM_NOINLINE void jpgdec_log_open_fail(const char* path, const char* host)
{
    printf("[cellJpgDec] Cannot open file: %s (host: %s)\n", path, host);
}
static PPU_MEM_NOINLINE void jpgdec_log_empty_file(const char* host)
{
    printf("[cellJpgDec] File is empty or offset past end: %s\n", host);
}
static PPU_MEM_NOINLINE void jpgdec_log_loaded(u32 size, const char* host)
{
    printf("[cellJpgDec] Loaded %u bytes from '%s'\n", size, host);
}
static PPU_MEM_NOINLINE void jpgdec_log_trace_create(void)
{
    printf("[cellJpgDec] Create()\n");
}
static PPU_MEM_NOINLINE void jpgdec_log_trace_destroy(u32 handle)
{
    printf("[cellJpgDec] Destroy(handle=%u)\n", handle);
}
static PPU_MEM_NOINLINE void jpgdec_log_trace_open(u32 main_handle, u32 src_select)
{
    printf("[cellJpgDec] Open(main=%u, srcSelect=%u)\n", main_handle, src_select);
}
static PPU_MEM_NOINLINE void jpgdec_log_trace_open_file(const char* name)
{
    printf("[cellJpgDec]   file: '%s'\n", name);
}
static PPU_MEM_NOINLINE void jpgdec_log_trace_open_buffer(u32 addr, u32 size)
{
    printf("[cellJpgDec]   buffer: guest_addr=0x%08X size=%u\n", addr, size);
}
static PPU_MEM_NOINLINE void jpgdec_log_trace_read_header(u32 sub_handle)
{
    printf("[cellJpgDec] ReadHeader(sub=%u)\n", sub_handle);
}
static PPU_MEM_NOINLINE void jpgdec_log_trace_info_native(u32 bw, u32 bh, u32 comp)
{
    printf("[cellJpgDec]   %ux%u, %u components (Native Blood)\n", bw, bh, comp);
}
#if JPGDEC_HAS_STB
static PPU_MEM_NOINLINE void jpgdec_log_trace_info_stbi(u32 w, u32 h, u32 comp)
{
    printf("[cellJpgDec]   %ux%u, %u components\n", w, h, comp);
}
static PPU_MEM_NOINLINE void jpgdec_log_stbi_info_fail(void)
{
    printf("[cellJpgDec] stbi_info failed: %s\n", stbi_failure_reason());
}
#else
static PPU_MEM_NOINLINE void jpgdec_log_trace_info_header_only(u32 w, u32 h)
{
    printf("[cellJpgDec]   %ux%u (header-only parse, no stb_image)\n", w, h);
}
#endif
static PPU_MEM_NOINLINE void jpgdec_log_trace_decode(u32 sub_handle)
{
    printf("[cellJpgDec] DecodeData(sub=%u)\n", sub_handle);
}
static PPU_MEM_NOINLINE void jpgdec_log_trace_decoded_native(u32 bw, u32 bh, u32 bytes,
                                                             u32 addr)
{
    printf("[cellJpgDec]   decoded %ux%u (%u bytes) -> guest 0x%08X (Native Blood)\n",
           bw, bh, bytes, addr);
}
#if JPGDEC_HAS_STB
static PPU_MEM_NOINLINE void jpgdec_log_stbi_load_fail(void)
{
    printf("[cellJpgDec] stbi_load failed: %s\n", stbi_failure_reason());
}
static PPU_MEM_NOINLINE void jpgdec_log_trace_decoded_stbi(u32 w, u32 h, u32 bytes,
                                                           u32 addr)
{
    printf("[cellJpgDec]   decoded %ux%u (%u bytes) -> guest 0x%08X\n",
           w, h, bytes, addr);
}
#else
static PPU_MEM_NOINLINE void jpgdec_log_no_stb(void)
{
    printf("[cellJpgDec] DecodeData: stb_image not available — place stb_image.h in libs/codec/\n");
}
#endif
static PPU_MEM_NOINLINE void jpgdec_log_trace_close(u32 sub_handle)
{
    printf("[cellJpgDec] Close(sub=%u)\n", sub_handle);
}

/* ---------------------------------------------------------------------------
 * Helper: load source data into host memory
 * -----------------------------------------------------------------------*/

/* File-source loading is outlined so the common BUFFER path (and the loader
 * frame itself) never pay for the 1 KiB host path buffer. */
static JPGDEC_NOINLINE int jpgdec_load_file_source(JpgDecSubState* sub)
{
    char host_path[CELL_FS_MAX_FS_PATH_LENGTH];
    if (cellfs_translate_path(sub->src.fileName, host_path, sizeof(host_path)) != 0) {
        jpgdec_log_translate_fail(sub->src.fileName);
        return -1;
    }

    FILE* f = fopen(host_path, "rb");
    if (!f) {
        jpgdec_log_open_fail(sub->src.fileName, host_path);
        return -1;
    }

    fseek(f, 0, SEEK_END);
    long total_size = ftell(f);

    long read_offset = (long)sub->src.fileOffset;
    long read_size;

    if (sub->src.fileSize > 0 && (long)sub->src.fileSize < (total_size - read_offset))
        read_size = (long)sub->src.fileSize;
    else
        read_size = total_size - read_offset;

    if (read_size <= 0) {
        fclose(f);
        jpgdec_log_empty_file(host_path);
        return -1;
    }

    fseek(f, read_offset, SEEK_SET);

    sub->src_data = (u8*)malloc((size_t)read_size);
    if (!sub->src_data) { fclose(f); return -1; }

    sub->src_size = (u32)fread(sub->src_data, 1, (size_t)read_size, f);
    sub->src_allocated = 1;
    fclose(f);

    if (PPU_MEM_UNLIKELY(jpgdec_trace_on()))
        jpgdec_log_loaded(sub->src_size, host_path);
    return 0;
}

static int jpgdec_load_source(JpgDecSubState* sub)
{
    if (sub->src_data) return 0;

    if (sub->src.srcSelect == CELL_JPGDEC_BUFFER) {
        /* streamPtr is a 32-bit guest address */
        u32 guest_addr = (u32)sub->src.streamPtr;
        if (!vm_base) {
            jpgdec_log_vm_base_null(guest_addr);
            return -1;
        }
        sub->src_data = vm_base + guest_addr;
        sub->src_size = sub->src.streamSize;
        sub->src_allocated = 0;
        return 0;
    }

    if (sub->src.srcSelect == CELL_JPGDEC_FILE)
        return jpgdec_load_file_source(sub);

    return -1;
}

static void jpgdec_free_source(JpgDecSubState* sub)
{
    if (sub->src_allocated && sub->src_data)
        free(sub->src_data);
    sub->src_data = NULL;
    sub->src_size = 0;
    sub->src_allocated = 0;
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

/* ---------------------------------------------------------------------------
 * Guest struct access
 *
 * Same as cellGifDec: none of these structs holds a pointer, so the guest lays
 * them out as we do and offsetof() gives a usable guest offset. Only the
 * address and the byte order differ. CellJpgDecOutParam leads with a u64, so it
 * is written field by field rather than word by word.
 * -----------------------------------------------------------------------*/
#define JPG_EA(p) ((u32)(uintptr_t)(p))

static void jpgdec_src_load(CellJpgDecSrc* h, const CellJpgDecSrc* guest_ea)
{
    u32 ea = JPG_EA(guest_ea);
    if (!ea) {
        memset(h, 0, sizeof(*h));
        return;
    }
    h->srcSelect       = vm_read32(ea + (u32)offsetof(CellJpgDecSrc, srcSelect));
    h->fileOffset      = vm_read64(ea + (u32)offsetof(CellJpgDecSrc, fileOffset));
    h->fileSize        = vm_read32(ea + (u32)offsetof(CellJpgDecSrc, fileSize));
    h->streamPtr       = vm_read64(ea + (u32)offsetof(CellJpgDecSrc, streamPtr));
    h->streamSize      = vm_read32(ea + (u32)offsetof(CellJpgDecSrc, streamSize));
    h->spuThreadEnable = vm_read32(ea + (u32)offsetof(CellJpgDecSrc, spuThreadEnable));
    if (h->srcSelect == CELL_JPGDEC_BUFFER) {
        h->fileName[0] = '\0';
    } else {
        memcpy(h->fileName, vm_base + ea + offsetof(CellJpgDecSrc, fileName),
               sizeof(h->fileName));
        h->fileName[sizeof(h->fileName) - 1] = '\0';
    }
}

static void jpgdec_in_param_load(CellJpgDecInParam* h,
                                 const CellJpgDecInParam* guest_ea)
{
    u32 ea = JPG_EA(guest_ea);
    if (!ea) {
        memset(h, 0, sizeof(*h));
        return;
    }
    /* Field reads avoid the temporary word array (and its stack canary). */
    h->commandPtr       = vm_read32(ea + (u32)offsetof(CellJpgDecInParam, commandPtr));
    h->outputMode       = vm_read32(ea + (u32)offsetof(CellJpgDecInParam, outputMode));
    h->outputColorSpace = vm_read32(ea + (u32)offsetof(CellJpgDecInParam, outputColorSpace));
    h->downScale        = vm_read32(ea + (u32)offsetof(CellJpgDecInParam, downScale));
    h->outputBitDepth   = vm_read32(ea + (u32)offsetof(CellJpgDecInParam, outputBitDepth));
}

static JPGDEC_ALWAYS_INLINE void jpgdec_put_be32(u8* p, u32 v)
{
    const u32 w = ps3_bswap32(v);
    memcpy(p, &w, 4);
}

/* CellJpgDecInfo is four consecutive u32. */
static JPGDEC_NOINLINE void jpgdec_info_store(u32 ea, const CellJpgDecInfo* h)
{
    if (!ea)
        return;
    u8 be_buf[16];
    if (PPU_MEM_UNLIKELY(g_ww_hi && ea < g_ww_hi && (u64)ea + 16u > g_ww_lo)) {
        PS3_WW_CHECK(ea + 0u, h->imageWidth, 4);
        PS3_WW_CHECK(ea + 4u, h->imageHeight, 4);
        PS3_WW_CHECK(ea + 8u, h->numComponents, 4);
        PS3_WW_CHECK(ea + 12u, h->colorSpace, 4);
    }
    jpgdec_put_be32(be_buf + 0u, h->imageWidth);
    jpgdec_put_be32(be_buf + 4u, h->imageHeight);
    jpgdec_put_be32(be_buf + 8u, h->numComponents);
    jpgdec_put_be32(be_buf + 12u, h->colorSpace);
    vm_memcpy_to(ea, be_buf, sizeof(be_buf));
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        ppu_resv_break_store(ea + 0u);
        ppu_resv_break_store(ea + 4u);
        ppu_resv_break_store(ea + 8u);
        ppu_resv_break_store(ea + 12u);
    }
}

/* Outlined scalar serialisation keeps host_out and its canary out of
 * cellJpgDecSetParameter. */
static JPGDEC_NOINLINE void jpgdec_out_param_store(u32 ea, u64 outputWidthByte,
                                                    u32 outputWidth, u32 outputHeight,
                                                    u32 outputComponents, u32 outputMode,
                                                    u32 outputColorSpace, u32 downScale,
                                                    u32 useMemorySpace)
{
    if (!ea)
        return;
    const u64 be_wb = ps3_bswap64(outputWidthByte);
    u32 words[7];
    words[0] = outputWidth;
    words[1] = outputHeight;
    words[2] = outputComponents;
    words[3] = outputMode;
    words[4] = outputColorSpace;
    words[5] = downScale;
    words[6] = useMemorySpace;
    u8 be_buf[36];
    memcpy(be_buf, &be_wb, 8);
    for (u32 i = 0; i < 7; i++)
        jpgdec_put_be32(be_buf + 8u + (size_t)i * 4u, words[i]);
    if (PPU_MEM_UNLIKELY(g_ww_hi && ea < g_ww_hi && (u64)ea + sizeof(be_buf) > g_ww_lo)) {
        PS3_WW_CHECK(ea + 0u, outputWidthByte, 8);
        for (u32 i = 0; i < 7; i++)
            PS3_WW_CHECK(ea + 8u + i * 4u, words[i], 4);
    }
    vm_memcpy_to(ea, be_buf, sizeof(be_buf));
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        ppu_resv_break_store(ea + 0u);
        for (u32 i = 0; i < 7; i++)
            ppu_resv_break_store(ea + 8u + i * 4u);
    }
}

#if JPGDEC_HAS_STB
/* Outlined stb helpers keep fallback decode/header locals out of the hot
 * native-Block entry frames. */
static JPGDEC_NOINLINE s32 jpgdec_header_stbi(JpgDecSubState* sub, u32 info_ea)
{
    int* const w = (int*)&sub->scratch[0];
    int* const h = (int*)&sub->scratch[1];
    int* const comp = (int*)&sub->scratch[2];
    if (!stbi_info_from_memory(sub->src_data, (int)sub->src_size, w, h, comp)) {
        jpgdec_log_stbi_info_fail();
        return CELL_JPGDEC_ERROR_HEADER;
    }

    sub->info.imageWidth    = (u32)*w;
    sub->info.imageHeight   = (u32)*h;
    sub->info.numComponents = (u32)*comp;

    switch (*comp) {
        case 1: sub->info.colorSpace = CELL_JPGDEC_GRAYSCALE; break;
        case 3: sub->info.colorSpace = CELL_JPGDEC_RGB;       break;
        default: sub->info.colorSpace = CELL_JPGDEC_RGB;      break;
    }

    if (PPU_MEM_UNLIKELY(jpgdec_trace_on()))
        jpgdec_log_trace_info_stbi((u32)*w, (u32)*h, (u32)*comp);

    sub->header_read = 1;
    jpgdec_info_store(info_ea, &sub->info);
    return CELL_OK;
}

static JPGDEC_NOINLINE s32 jpgdec_decode_stbi(JpgDecSubState* sub, u32 data_addr,
                                               u32 desired_comp, int swizzle_argb,
                                               u32 datainfo_addr)
{
    int* const w = (int*)&sub->scratch[0];
    int* const h = (int*)&sub->scratch[1];
    int* const comp = (int*)&sub->scratch[2];

    u8* pixels = stbi_load_from_memory(sub->src_data, (int)sub->src_size,
                                        w, h, comp, (int)desired_comp);
    if (!pixels) {
        jpgdec_log_stbi_load_fail();
        if (datainfo_addr) vm_write32(datainfo_addr, CELL_JPGDEC_DEC_STATUS_STOP);
        return CELL_JPGDEC_ERROR_STREAM_FORMAT;
    }

    u32 total = (u32)*w * (u32)*h * desired_comp;
    u8* data_host = vm_base + data_addr;

    /* Single-pass fused RGBA->ARGB swizzle + copy (PS3 native ARGB order). */
    if (swizzle_argb)
        jpgdec_copy_rgba_to_argb(data_host, pixels, total);
    else
        memcpy(data_host, pixels, total);
    stbi_image_free(pixels);

    if (PPU_MEM_UNLIKELY(jpgdec_trace_on()))
        jpgdec_log_trace_decoded_stbi((u32)*w, (u32)*h, total, data_addr);

    if (datainfo_addr) vm_write32(datainfo_addr, CELL_JPGDEC_DEC_STATUS_FINISH);
    return CELL_OK;
}
#endif

/* Outlined native decode path: keeps address-taken stack locals (and the
 * stack-protector canary they pull into the entry frame) out of DecodeData.
 * Returns 1 when the native decoder handled the image. */
static JPGDEC_NOINLINE int jpgdec_decode_native(JpgDecSubState* sub, u32 data_addr,
                                                 u32 desired_comp, int swizzle_argb,
                                                 u32 datainfo_addr)
{
    if (!(blood_hybrid_enabled(BLOOD_MOD_HLE_CODEC) &&
          sub->info.imageWidth > 0 && sub->info.imageHeight > 0))
        return 0;
    const u64 total_cap = (u64)sub->info.imageWidth * (u64)sub->info.imageHeight *
                          (u64)desired_comp;
    if (total_cap == 0 || total_cap > (64ULL * 1024ULL * 1024ULL))
        return 0;

    u8* data_host = vm_base + data_addr;
    const int src_disjoint = sub->src_allocated ||
                             (data_host + total_cap <= sub->src_data) ||
                             (sub->src_data + sub->src_size <= data_host);
    if (src_disjoint) {
        /* Zero-copy direct decode into guest buffer (avoids malloc/mmap + memcpy). */
        u32* const out = sub->scratch;
        out[0] = out[1] = 0;
        if (blood_hybrid_jpg_decode_rgba(sub->src_data, sub->src_size, desired_comp,
                                         data_host, (u32)total_cap, &out[0], &out[1])) {
            const u32 bw = out[0], bh = out[1];
            u32 total = bw * bh * desired_comp;
            if (swizzle_argb)
                jpgdec_rgba_to_argb_inplace(data_host, total);
            if (PPU_MEM_UNLIKELY(jpgdec_trace_on()))
                jpgdec_log_trace_decoded_native(bw, bh, total, data_addr);
            if (datainfo_addr) vm_write32(datainfo_addr, CELL_JPGDEC_DEC_STATUS_FINISH);
            return 1;
        }
        blood_hybrid_note_fallback(BLOOD_MOD_HLE_CODEC, "jpg_decode");
        return 0;
    }

    u8* pixels = (u8*)malloc((size_t)total_cap);
    if (pixels) {
        u32* const out = sub->scratch;
        out[0] = out[1] = 0;
        if (blood_hybrid_jpg_decode_rgba(sub->src_data, sub->src_size, desired_comp,
                                         pixels, (u32)total_cap, &out[0], &out[1])) {
            const u32 bw = out[0], bh = out[1];
            u32 total = bw * bh * desired_comp;
            if (swizzle_argb)
                jpgdec_copy_rgba_to_argb(data_host, pixels, total);
            else
                memcpy(data_host, pixels, total);
            free(pixels);
            if (PPU_MEM_UNLIKELY(jpgdec_trace_on()))
                jpgdec_log_trace_decoded_native(bw, bh, total, data_addr);
            if (datainfo_addr) vm_write32(datainfo_addr, CELL_JPGDEC_DEC_STATUS_FINISH);
            return 1;
        }
        free(pixels);
        blood_hybrid_note_fallback(BLOOD_MOD_HLE_CODEC, "jpg_decode");
    }
    return 0;
}

s32 cellJpgDecCreate(CellJpgDecMainHandle* mainHandle,
                     const CellJpgDecThreadInParam* threadInParam,
                     CellJpgDecThreadOutParam* threadOutParam)
{
    (void)threadInParam;
    if (PPU_MEM_UNLIKELY(jpgdec_trace_on()))
        jpgdec_log_trace_create();

    if (!mainHandle)
        return CELL_JPGDEC_ERROR_ARG;

    for (u32 i = 0; i < JPGDEC_MAX_HANDLES; i++) {
        if (!s_jpg_main[i].in_use) {
            s_jpg_main[i].in_use = 1;
            vm_write32((u32)(uintptr_t)mainHandle, (u32)i);
            if (threadOutParam)
                vm_write32(JPG_EA(threadOutParam)
               + (u32)offsetof(CellJpgDecThreadOutParam, jpgCodecVersion),
               0x00010000);
            return CELL_OK;
        }
    }

    return CELL_JPGDEC_ERROR_BUSY;
}

s32 cellJpgDecDestroy(CellJpgDecMainHandle mainHandle)
{
    if (PPU_MEM_UNLIKELY(jpgdec_trace_on()))
        jpgdec_log_trace_destroy(mainHandle);

    if (mainHandle >= JPGDEC_MAX_HANDLES || !s_jpg_main[mainHandle].in_use)
        return CELL_JPGDEC_ERROR_ARG;

    for (u32 i = 0; i < JPGDEC_MAX_SUBHANDLES; i++) {
        if (s_jpg_sub[i].in_use && s_jpg_sub[i].main_handle == mainHandle) {
            jpgdec_free_source(&s_jpg_sub[i]);
            s_jpg_sub[i].in_use = 0;
        }
    }

    s_jpg_main[mainHandle].in_use = 0;
    return CELL_OK;
}

s32 cellJpgDecOpen(CellJpgDecMainHandle mainHandle,
                   CellJpgDecSubHandle* subHandle,
                   const CellJpgDecSrc* src,
                   CellJpgDecOpnInfo* openInfo)
{
    if (PPU_MEM_UNLIKELY(jpgdec_trace_on()))
        jpgdec_log_trace_open(mainHandle, src ? vm_read32(JPG_EA(src)) : 0xFFFFFFFFu);

    if (mainHandle >= JPGDEC_MAX_HANDLES || !s_jpg_main[mainHandle].in_use)
        return CELL_JPGDEC_ERROR_SEQ;

    if (!subHandle || !src)
        return CELL_JPGDEC_ERROR_ARG;

    for (u32 i = 0; i < JPGDEC_MAX_SUBHANDLES; i++) {
        if (!s_jpg_sub[i].in_use) {
            memset(&s_jpg_sub[i], 0, sizeof(JpgDecSubState));
            s_jpg_sub[i].in_use = 1;
            s_jpg_sub[i].main_handle = mainHandle;
            jpgdec_src_load(&s_jpg_sub[i].src, src);
            vm_write32((u32)(uintptr_t)subHandle, (u32)i);
            if (openInfo)
                vm_write32(JPG_EA(openInfo), 0);   /* initSpaceAllocated */

            /* read back from the host copy just loaded */
            if (PPU_MEM_UNLIKELY(jpgdec_trace_on())) {
                const CellJpgDecSrc* hsrc = &s_jpg_sub[i].src;
                if (hsrc->srcSelect == CELL_JPGDEC_FILE)
                    jpgdec_log_trace_open_file(hsrc->fileName);
                else if (hsrc->srcSelect == CELL_JPGDEC_BUFFER)
                    jpgdec_log_trace_open_buffer((u32)hsrc->streamPtr, hsrc->streamSize);
            }

            return CELL_OK;
        }
    }

    return CELL_JPGDEC_ERROR_BUSY;
}

s32 cellJpgDecReadHeader(CellJpgDecMainHandle mainHandle,
                         CellJpgDecSubHandle subHandle,
                         CellJpgDecInfo* info)
{
    (void)mainHandle;
    if (PPU_MEM_UNLIKELY(jpgdec_trace_on()))
        jpgdec_log_trace_read_header(subHandle);

    if (subHandle >= JPGDEC_MAX_SUBHANDLES || !s_jpg_sub[subHandle].in_use)
        return CELL_JPGDEC_ERROR_SEQ;

    if (!info)
        return CELL_JPGDEC_ERROR_ARG;

    JpgDecSubState* sub = &s_jpg_sub[subHandle];

    if (jpgdec_load_source(sub) < 0)
        return CELL_JPGDEC_ERROR_OPEN_FILE;

    /* Native Blood v5 JPEG header parser (ps3_hle_codec, Module #16, zero shims).
     * Outputs land in handle state so the entry frame needs no canary. */
    {
        u32* const out = sub->scratch;
        out[0] = out[1] = out[2] = 0;
        if (blood_hybrid_jpg_decode_info(sub->src_data, sub->src_size,
                                         &out[0], &out[1], &out[2])) {
            const u32 bw = out[0], bh = out[1], bc = out[2];
            sub->info.imageWidth    = bw;
            sub->info.imageHeight   = bh;
            sub->info.numComponents = bc;
            sub->info.colorSpace    = (bc == 1u) ? CELL_JPGDEC_GRAYSCALE : CELL_JPGDEC_RGB;
            if (PPU_MEM_UNLIKELY(jpgdec_trace_on()))
                jpgdec_log_trace_info_native(bw, bh, bc);
            sub->header_read = 1;
            jpgdec_info_store(JPG_EA(info), &sub->info);
            return CELL_OK;
        }
    }

#if JPGDEC_HAS_STB
    return jpgdec_header_stbi(sub, JPG_EA(info));
#else
    /* Fallback: minimal JPEG header parsing — look for SOI and SOF0 */
    if (sub->src_size < 4 || sub->src_data[0] != 0xFF || sub->src_data[1] != 0xD8)
        return CELL_JPGDEC_ERROR_STREAM_FORMAT;

    /* Scan for SOF0 marker (0xFF 0xC0) or SOF2 (0xFF 0xC2) */
    for (u32 i = 2; i + 10 < sub->src_size; ) {
        if (sub->src_data[i] != 0xFF) { i++; continue; }
        u8 marker = sub->src_data[i + 1];
        if (marker == 0xC0 || marker == 0xC2) {
            u32 h = ((u32)sub->src_data[i+5] << 8) | sub->src_data[i+6];
            u32 w = ((u32)sub->src_data[i+7] << 8) | sub->src_data[i+8];
            u32 c = sub->src_data[i+9];

            sub->info.imageWidth    = w;
            sub->info.imageHeight   = h;
            sub->info.numComponents = c;
            sub->info.colorSpace    = (c == 1) ? CELL_JPGDEC_GRAYSCALE : CELL_JPGDEC_RGB;

            if (PPU_MEM_UNLIKELY(jpgdec_trace_on()))
                jpgdec_log_trace_info_header_only(w, h);

            sub->header_read = 1;
            jpgdec_info_store(JPG_EA(info), &sub->info);
            return CELL_OK;
        }
        if (marker == 0x00 || marker == 0xFF) { i++; continue; }
        if (i + 3 < sub->src_size) {
            u32 len = ((u32)sub->src_data[i+2] << 8) | sub->src_data[i+3];
            i += 2 + len;
        } else {
            break;
        }
    }

    return CELL_JPGDEC_ERROR_HEADER;
#endif
}

s32 cellJpgDecSetParameter(CellJpgDecMainHandle mainHandle,
                           CellJpgDecSubHandle subHandle,
                           const CellJpgDecInParam* inParam,
                           CellJpgDecOutParam* outParam)
{
    (void)mainHandle;

    if (subHandle >= JPGDEC_MAX_SUBHANDLES || !s_jpg_sub[subHandle].in_use)
        return CELL_JPGDEC_ERROR_SEQ;

    if (!inParam || !outParam)
        return CELL_JPGDEC_ERROR_ARG;

    JpgDecSubState* sub = &s_jpg_sub[subHandle];
    if (!sub->header_read)
        return CELL_JPGDEC_ERROR_SEQ;

    const u32 out_ea = JPG_EA(outParam);
    jpgdec_in_param_load(&sub->in_param, inParam);
    sub->param_set = 1;

    u32 out_cs = sub->in_param.outputColorSpace;
    const u32 out_comp = (u32)jpgdec_output_components(out_cs);
    if (out_cs != CELL_JPGDEC_GRAYSCALE &&
        out_cs != CELL_JPGDEC_RGB &&
        out_cs != CELL_JPGDEC_RGBA &&
        out_cs != CELL_JPGDEC_ARGB)
        out_cs = CELL_JPGDEC_RGB;

    const u32 ds = (sub->in_param.downScale > 0) ? sub->in_param.downScale : 1;
    u32 out_w = sub->info.imageWidth / ds;
    u32 out_h = sub->info.imageHeight / ds;
    if (out_w == 0) out_w = 1;
    if (out_h == 0) out_h = 1;

    const u64 width_byte = (u64)(out_w * out_comp);
    jpgdec_out_param_store(out_ea, width_byte, out_w, out_h, out_comp,
                           0u, out_cs, ds, (u32)(width_byte * out_h));

    return CELL_OK;
}

s32 cellJpgDecDecodeData(CellJpgDecMainHandle mainHandle,
                         CellJpgDecSubHandle subHandle,
                         u8* data,
                         CellJpgDecDataInfo* dataInfo)
{
    (void)mainHandle;
    if (PPU_MEM_UNLIKELY(jpgdec_trace_on()))
        jpgdec_log_trace_decode(subHandle);

    if (subHandle >= JPGDEC_MAX_SUBHANDLES || !s_jpg_sub[subHandle].in_use)
        return CELL_JPGDEC_ERROR_SEQ;

    if (!data || !dataInfo)
        return CELL_JPGDEC_ERROR_ARG;

    JpgDecSubState* sub = &s_jpg_sub[subHandle];
    if (!sub->header_read || !sub->param_set)
        return CELL_JPGDEC_ERROR_SEQ;

    /* `data` and `dataInfo` arrive as raw guest effective addresses (the generic
     * HLE dispatcher passes GPRs straight through), so they must be translated
     * to host memory before use -- exactly as sub->src_data is above and as
     * cellPngDecDecodeData does. Writing decoded pixels straight into `data`
     * dereferenced it as a host pointer, corrupting/crashing instead of landing
     * in the guest's output buffer. status is one BE u32 in guest memory. */
    u32 data_addr     = (u32)(uintptr_t)data;
    u32 datainfo_addr = (u32)(uintptr_t)dataInfo;
    if (!vm_base) return CELL_JPGDEC_ERROR_ARG;

    const int to_argb = (sub->in_param.outputColorSpace == CELL_JPGDEC_ARGB);
    const u32 desired_comp = (u32)jpgdec_output_components(sub->in_param.outputColorSpace);
    const int swizzle_argb = to_argb && desired_comp == 4u;

    /* Native Blood v5 JPEG decoder (ps3_hle_codec, Module #16, zero shims) */
    if (jpgdec_decode_native(sub, data_addr, desired_comp, swizzle_argb, datainfo_addr))
        return CELL_OK;

#if JPGDEC_HAS_STB
    return jpgdec_decode_stbi(sub, data_addr, desired_comp, swizzle_argb, datainfo_addr);
#else
    jpgdec_log_no_stb();
    if (datainfo_addr) vm_write32(datainfo_addr, CELL_JPGDEC_DEC_STATUS_STOP);
    return (s32)CELL_ENOSYS;
#endif
}

s32 cellJpgDecClose(CellJpgDecMainHandle mainHandle,
                    CellJpgDecSubHandle subHandle)
{
    (void)mainHandle;
    if (PPU_MEM_UNLIKELY(jpgdec_trace_on()))
        jpgdec_log_trace_close(subHandle);

    if (subHandle >= JPGDEC_MAX_SUBHANDLES || !s_jpg_sub[subHandle].in_use)
        return CELL_JPGDEC_ERROR_SEQ;

    jpgdec_free_source(&s_jpg_sub[subHandle]);
    s_jpg_sub[subHandle].in_use = 0;
    return CELL_OK;
}
