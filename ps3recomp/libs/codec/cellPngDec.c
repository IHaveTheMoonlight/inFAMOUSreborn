/*
 * ps3recomp - cellPngDec HLE implementation
 *
 * Real PNG decoding using stb_image.h.
 * Guest memory is accessed through vm_base (host_ptr = vm_base + guest_addr).
 * PS3 file paths are translated through cellfs_translate_path().
 *
 * NOTE: You must vendor stb_image.h at libs/codec/stb_image.h.
 *       Download from https://github.com/nothings/stb/blob/master/stb_image.h
 */

#include "cellPngDec.h"
#include "cellFs.h"
#include "ps3emu/blood_hybrid.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* vm_base: base pointer for the PS3 guest address space */
extern uint8_t* vm_base;

/* Guest memory access (translate + byte-swap). The guest passes POINTERS as
 * 32-bit big-endian addresses into vm_base; every struct field the guest reads
 * or writes is big-endian, so we marshal each field explicitly rather than
 * overlaying a host struct (which would be little-endian and mis-packed --
 * e.g. the real CellPngDecSrc.fileName is a char* at +4, not an inline array).
 * The real SDK <cell/codec/pngdec.h> is the ABI source of truth. */
#include "../../runtime/ppu/ppu_memory.h"

#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
  #define PNGDEC_BIG_ENDIAN 1
#else
  #define PNGDEC_BIG_ENDIAN 0
#endif

#if !PNGDEC_BIG_ENDIAN && (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX2__)
  #include <immintrin.h>
  #define PNGDEC_AVX2  1
  #define PNGDEC_SSSE3 1
#elif !PNGDEC_BIG_ENDIAN && (defined(_M_X64) || defined(__x86_64__)) && defined(__SSE4_1__)
  #include <smmintrin.h>
  #define PNGDEC_SSSE3 1
#elif !PNGDEC_BIG_ENDIAN && (defined(_M_X64) || defined(__x86_64__)) && defined(__SSSE3__)
  #include <tmmintrin.h>
  #define PNGDEC_SSSE3 1
#elif !PNGDEC_BIG_ENDIAN && (defined(__SSE2__) || defined(_M_X64) || \
                             (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
  #include <emmintrin.h>
  #define PNGDEC_SSE2 1
#endif

#if !PNGDEC_BIG_ENDIAN && (defined(_M_ARM64) || \
    (defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))))
  #include <arm_neon.h>
  #define PNGDEC_NEON 1
#endif

/* RGBA bytes [R,G,B,A] -> ARGB bytes [A,R,G,B] is a 32-bit byte rotation.
 * Portable fallbacks widen this to 8-byte pairs; guarded SIMD is used when
 * the build enables it and the scalar tail handles the remaining pixels. */
#if defined(__GNUC__) || defined(__clang__)
  #define PNGDEC_ALWAYS_INLINE inline __attribute__((always_inline))
  #define PNGDEC_NOINLINE __attribute__((noinline))
#else
  #define PNGDEC_ALWAYS_INLINE inline
  #define PNGDEC_NOINLINE
#endif

#if PNGDEC_BIG_ENDIAN
static inline u32 pngdec_argb_word(u32 v) { return (v >> 8) | (v << 24); }
#else
static inline u32 pngdec_argb_word(u32 v) { return (v << 8) | (v >> 24); }
#endif

#if defined(PNGDEC_NEON)
static const u8 pngdec_neon_rgba_argb[16] = {
    3, 0, 1, 2,   7, 4, 5, 6,  11, 8, 9, 10,  15, 12, 13, 14
};
#endif

#if defined(PNGDEC_AVX2)
static PNGDEC_ALWAYS_INLINE void pngdec_swizzle_block(u8* dst, const u8* src,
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
#elif defined(PNGDEC_SSSE3)
static PNGDEC_ALWAYS_INLINE void pngdec_swizzle_block(u8* dst, const u8* src,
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
#elif defined(PNGDEC_NEON)
static PNGDEC_ALWAYS_INLINE void pngdec_swizzle_block(u8* dst, const u8* src,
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
#elif defined(PNGDEC_SSE2)
static PNGDEC_ALWAYS_INLINE void pngdec_swizzle_block(u8* dst, const u8* src)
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
static void pngdec_copy_rgba_to_argb(u8* dst, const u8* src, size_t nbytes)
{
    size_t i = 0;
#if defined(PNGDEC_AVX2)
    const __m256i shuf = _mm256_setr_epi8(
        3, 0, 1, 2,   7, 4, 5, 6,  11, 8, 9, 10,  15, 12, 13, 14,
        3, 0, 1, 2,   7, 4, 5, 6,  11, 8, 9, 10,  15, 12, 13, 14);
    for (; i + 512u <= nbytes; i += 512u) {
        pngdec_swizzle_block(dst + i, src + i, shuf);
        pngdec_swizzle_block(dst + i + 256u, src + i + 256u, shuf);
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
#elif defined(PNGDEC_SSSE3)
    const __m128i shuf = _mm_setr_epi8(
        3, 0, 1, 2,   7, 4, 5, 6,  11, 8, 9, 10,  15, 12, 13, 14);
    for (; i + 256u <= nbytes; i += 256u) {
        pngdec_swizzle_block(dst + i, src + i, shuf);
        pngdec_swizzle_block(dst + i + 128u, src + i + 128u, shuf);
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
#elif defined(PNGDEC_NEON)
    const uint8x16_t shuf = vld1q_u8(pngdec_neon_rgba_argb);
    for (; i + 256u <= nbytes; i += 256u) {
        pngdec_swizzle_block(dst + i, src + i, shuf);
        pngdec_swizzle_block(dst + i + 128u, src + i + 128u, shuf);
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
#elif defined(PNGDEC_SSE2)
    for (; i + 256u <= nbytes; i += 256u) {
        pngdec_swizzle_block(dst + i, src + i);
        pngdec_swizzle_block(dst + i + 128u, src + i + 128u);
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
#if !PNGDEC_BIG_ENDIAN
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
        v = pngdec_argb_word(v);
        memcpy(dst + i, &v, 4);
    }
}

/* RGBA -> ARGB move where dst > src and the ranges may overlap: process from
 * the end so a store can never overwrite a source pixel not read yet. */
static void pngdec_rgba_to_argb_backward(u8* dst, const u8* src, size_t nbytes)
{
    size_t i = nbytes & ~(size_t)3u;
#if defined(PNGDEC_AVX2)
    const __m256i shuf = _mm256_setr_epi8(
        3, 0, 1, 2,   7, 4, 5, 6,  11, 8, 9, 10,  15, 12, 13, 14,
        3, 0, 1, 2,   7, 4, 5, 6,  11, 8, 9, 10,  15, 12, 13, 14);
    while (i >= 512u) {
        i -= 512u;
        pngdec_swizzle_block(dst + i + 256u, src + i + 256u, shuf);
        pngdec_swizzle_block(dst + i, src + i, shuf);
    }
    if (i >= 256u) {
        i -= 256u;
        pngdec_swizzle_block(dst + i, src + i, shuf);
    }
    if (i >= 128u) {
        i -= 128u;
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(src + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(src + i + 32u));
        __m256i v2 = _mm256_loadu_si256((const __m256i*)(src + i + 64u));
        __m256i v3 = _mm256_loadu_si256((const __m256i*)(src + i + 96u));
        _mm256_storeu_si256((__m256i*)(dst + i),        _mm256_shuffle_epi8(v0, shuf));
        _mm256_storeu_si256((__m256i*)(dst + i + 32u),  _mm256_shuffle_epi8(v1, shuf));
        _mm256_storeu_si256((__m256i*)(dst + i + 64u),  _mm256_shuffle_epi8(v2, shuf));
        _mm256_storeu_si256((__m256i*)(dst + i + 96u),  _mm256_shuffle_epi8(v3, shuf));
    }
    if (i >= 64u) {
        i -= 64u;
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(src + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(src + i + 32u));
        _mm256_storeu_si256((__m256i*)(dst + i),       _mm256_shuffle_epi8(v0, shuf));
        _mm256_storeu_si256((__m256i*)(dst + i + 32u), _mm256_shuffle_epi8(v1, shuf));
    }
    if (i >= 32u) {
        i -= 32u;
        __m256i v = _mm256_loadu_si256((const __m256i*)(src + i));
        _mm256_storeu_si256((__m256i*)(dst + i), _mm256_shuffle_epi8(v, shuf));
    }
#elif defined(PNGDEC_SSSE3)
    const __m128i shuf = _mm_setr_epi8(
        3, 0, 1, 2,   7, 4, 5, 6,  11, 8, 9, 10,  15, 12, 13, 14);
    while (i >= 256u) {
        i -= 256u;
        pngdec_swizzle_block(dst + i + 128u, src + i + 128u, shuf);
        pngdec_swizzle_block(dst + i, src + i, shuf);
    }
    if (i >= 64u) {
        i -= 64u;
        __m128i v0 = _mm_loadu_si128((const __m128i*)(src + i));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(src + i + 16u));
        __m128i v2 = _mm_loadu_si128((const __m128i*)(src + i + 32u));
        __m128i v3 = _mm_loadu_si128((const __m128i*)(src + i + 48u));
        _mm_storeu_si128((__m128i*)(dst + i),       _mm_shuffle_epi8(v0, shuf));
        _mm_storeu_si128((__m128i*)(dst + i + 16u), _mm_shuffle_epi8(v1, shuf));
        _mm_storeu_si128((__m128i*)(dst + i + 32u), _mm_shuffle_epi8(v2, shuf));
        _mm_storeu_si128((__m128i*)(dst + i + 48u), _mm_shuffle_epi8(v3, shuf));
    }
    if (i >= 32u) {
        i -= 32u;
        __m128i v0 = _mm_loadu_si128((const __m128i*)(src + i));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(src + i + 16u));
        _mm_storeu_si128((__m128i*)(dst + i),       _mm_shuffle_epi8(v0, shuf));
        _mm_storeu_si128((__m128i*)(dst + i + 16u), _mm_shuffle_epi8(v1, shuf));
    }
    if (i >= 16u) {
        i -= 16u;
        __m128i v = _mm_loadu_si128((const __m128i*)(src + i));
        _mm_storeu_si128((__m128i*)(dst + i), _mm_shuffle_epi8(v, shuf));
    }
#elif defined(PNGDEC_NEON)
    const uint8x16_t shuf = vld1q_u8(pngdec_neon_rgba_argb);
    while (i >= 256u) {
        i -= 256u;
        pngdec_swizzle_block(dst + i + 128u, src + i + 128u, shuf);
        pngdec_swizzle_block(dst + i, src + i, shuf);
    }
    if (i >= 64u) {
        i -= 64u;
        uint8x16_t v0 = vld1q_u8(src + i);
        uint8x16_t v1 = vld1q_u8(src + i + 16u);
        uint8x16_t v2 = vld1q_u8(src + i + 32u);
        uint8x16_t v3 = vld1q_u8(src + i + 48u);
        vst1q_u8(dst + i,       vqtbl1q_u8(v0, shuf));
        vst1q_u8(dst + i + 16u, vqtbl1q_u8(v1, shuf));
        vst1q_u8(dst + i + 32u, vqtbl1q_u8(v2, shuf));
        vst1q_u8(dst + i + 48u, vqtbl1q_u8(v3, shuf));
    }
    if (i >= 32u) {
        i -= 32u;
        uint8x16_t v0 = vld1q_u8(src + i);
        uint8x16_t v1 = vld1q_u8(src + i + 16u);
        vst1q_u8(dst + i,       vqtbl1q_u8(v0, shuf));
        vst1q_u8(dst + i + 16u, vqtbl1q_u8(v1, shuf));
    }
    if (i >= 16u) {
        i -= 16u;
        uint8x16_t v = vld1q_u8(src + i);
        vst1q_u8(dst + i, vqtbl1q_u8(v, shuf));
    }
#elif defined(PNGDEC_SSE2)
    while (i >= 256u) {
        i -= 256u;
        pngdec_swizzle_block(dst + i + 128u, src + i + 128u);
        pngdec_swizzle_block(dst + i, src + i);
    }
    if (i >= 64u) {
        i -= 64u;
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
    }
    if (i >= 32u) {
        i -= 32u;
        __m128i v0 = _mm_loadu_si128((const __m128i*)(src + i));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(src + i + 16u));
        v0 = _mm_or_si128(_mm_slli_epi32(v0, 8), _mm_srli_epi32(v0, 24));
        v1 = _mm_or_si128(_mm_slli_epi32(v1, 8), _mm_srli_epi32(v1, 24));
        _mm_storeu_si128((__m128i*)(dst + i),       v0);
        _mm_storeu_si128((__m128i*)(dst + i + 16u), v1);
    }
    if (i >= 16u) {
        i -= 16u;
        __m128i v = _mm_loadu_si128((const __m128i*)(src + i));
        v = _mm_or_si128(_mm_slli_epi32(v, 8), _mm_srli_epi32(v, 24));
        _mm_storeu_si128((__m128i*)(dst + i), v);
    }
#endif
#if !PNGDEC_BIG_ENDIAN
    while (i >= 8u) {
        i -= 8u;
        u64 v;
        memcpy(&v, src + i, 8);
        v = ((v << 8) & 0xFFFFFF00FFFFFF00ULL) |
            ((v >> 24) & 0x000000FF000000FFULL);
        memcpy(dst + i, &v, 8);
    }
#endif
    while (i >= 4u) {
        i -= 4u;
        u32 v;
        memcpy(&v, src + i, 4);
        v = pngdec_argb_word(v);
        memcpy(dst + i, &v, 4);
    }
}

/* In-place RGBA -> ARGB swizzle for zero-copy Blood decode. */
static void pngdec_rgba_to_argb_inplace(u8* buf, size_t nbytes)
{
    pngdec_copy_rgba_to_argb(buf, buf, nbytes);
}

static inline u32 pngdec_output_components(u32 color_space)
{
    switch (color_space) {
        case CELL_PNGDEC_COLOR_SPACE_GRAYSCALE: return 1;
        case CELL_PNGDEC_COLOR_SPACE_RGB:       return 3;
        case CELL_PNGDEC_COLOR_SPACE_RGBA:
        case CELL_PNGDEC_COLOR_SPACE_ARGB:      return 4;
        default:                                return 4;
    }
}

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables the per-call logs.
 * Resolving the env var is outlined so hot entry frames only test one int. */
static int s_pngdec_verbose = -1;

static PPU_MEM_NOINLINE int pngdec_trace_resolve(void)
{
    const char* e = getenv("PS3_VERBOSE");
    const int v = (e && e[0] && e[0] != '0') ? 1 : 0;
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&s_pngdec_verbose, v, __ATOMIC_RELAXED);
#else
    s_pngdec_verbose = v;
#endif
    return v;
}

static inline int pngdec_trace_on(void)
{
#if defined(__GNUC__) || defined(__clang__)
    const int v = __atomic_load_n(&s_pngdec_verbose, __ATOMIC_RELAXED);
#else
    const int v = s_pngdec_verbose;
#endif
    if (PPU_MEM_UNLIKELY(v < 0))
        return pngdec_trace_resolve();
    return v;
}

/* Padding bytes inside the tight decode footprint are saved/restored around
 * the direct padded decode so gaps between rows stay byte-identical. */
static PNGDEC_ALWAYS_INLINE void pngdec_gap_copy(u8* dst, const u8* src, size_t n)
{
    if (n >= 256u) {
        memcpy(dst, src, n);
        return;
    }
    /* Compile-time sizes inline into wide moves; avoids a libc call per gap. */
    while (n >= 64u) {
        memcpy(dst, src, 64u);
        src += 64u;
        dst += 64u;
        n -= 64u;
    }
    if (n >= 32u) {
        memcpy(dst, src, 32u);
        src += 32u;
        dst += 32u;
        n -= 32u;
    }
    if (n >= 16u) {
        memcpy(dst, src, 16u);
        src += 16u;
        dst += 16u;
        n -= 16u;
    }
    if (n >= 8u) {
        memcpy(dst, src, 8u);
        src += 8u;
        dst += 8u;
        n -= 8u;
    }
    if (n >= 4u) {
        memcpy(dst, src, 4u);
        src += 4u;
        dst += 4u;
        n -= 4u;
    }
    while (n--)
        *dst++ = *src++;
}

static size_t pngdec_padded_bytes(size_t row_bytes, u32 bh, u64 pitch)
{
    if (bh <= 1u || pitch <= (u64)row_bytes)
        return 0;
    const u64 gap = pitch - (u64)row_bytes;
    const u64 gaps = (u64)(bh - 1u);
    /* No gap reaches past the tight footprint: every row contributes `gap`. */
    if (gap <= (u64)row_bytes / gaps)
        return (size_t)(gaps * gap);
    const u64 tight = (u64)row_bytes * (u64)bh;
    size_t total = 0;
    u64 gs = (u64)row_bytes;
    u64 ge = pitch;
    for (u32 y = 0; y + 1u < bh; y++, gs += pitch, ge += pitch) {
        if (gs >= tight)
            break;
        const u64 lim = ge > tight ? tight : ge;
        total += (size_t)(lim - gs);
    }
    return total;
}

static PNGDEC_NOINLINE void pngdec_padded_copy(u8* base, size_t row_bytes, u32 bh, u64 pitch,
                                               u8* save, int to_save)
{
    if (!save || bh <= 1u || pitch <= (u64)row_bytes)
        return;
    const u64 gap = pitch - (u64)row_bytes;
    const u64 gaps = (u64)(bh - 1u);
    if (gap <= (u64)row_bytes / gaps) {
        const size_t g = (size_t)gap;
        u8* p = base + row_bytes;
        u8* s = save;
        const u32 rows = bh - 1u;
        if (to_save) {
            for (u32 y = 0; y < rows; y++, p += pitch, s += g)
                pngdec_gap_copy(s, p, g);
        } else {
            for (u32 y = 0; y < rows; y++, p += pitch, s += g)
                pngdec_gap_copy(p, s, g);
        }
        return;
    }
    const u64 tight = (u64)row_bytes * (u64)bh;
    u64 gs = (u64)row_bytes;
    u64 ge = pitch;
    u8* p = base + row_bytes;
    u8* s = save;
    if (to_save) {
        for (u32 y = 0; y + 1u < bh; y++, gs += pitch, ge += pitch, p += pitch) {
            if (gs >= tight)
                break;
            const u64 lim = ge > tight ? tight : ge;
            const size_t len = (size_t)(lim - gs);
            pngdec_gap_copy(s, p, len);
            s += len;
        }
    } else {
        for (u32 y = 0; y + 1u < bh; y++, gs += pitch, ge += pitch, p += pitch) {
            if (gs >= tight)
                break;
            const u64 lim = ge > tight ? tight : ge;
            const size_t len = (size_t)(lim - gs);
            pngdec_gap_copy(p, s, len);
            s += len;
        }
    }
}

/* Expand a tightly decoded image in place to the requested row pitch. Rows
 * are moved from last to first so earlier source rows are still intact. */
static PNGDEC_NOINLINE void pngdec_expand_pitched(u8* base, u32 bw, u32 bh, u32 comp,
                                                  int to_argb, u64 pitch)
{
    const size_t row_bytes = (size_t)bw * (size_t)comp;
    if (bh == 0 || row_bytes == 0)
        return;
    if (to_argb && comp == 4u) {
        /* A row no longer overlaps the next source row once y*gap >= row. */
        u32 split = bh;
        if (pitch > (u64)row_bytes) {
            const u64 gap = pitch - (u64)row_bytes;
            const u64 safe_y = (u64)row_bytes / gap + ((u64)row_bytes % gap != 0u);
            split = safe_y < 1u ? 1u : safe_y > (u64)bh ? bh : (u32)safe_y;
        }
        u32 y = bh;
        while (y > split && y > 1u) {
            y--;
            pngdec_copy_rgba_to_argb(base + (u64)y * pitch,
                                     base + (u64)y * row_bytes, row_bytes);
        }
        while (y > 1u) {
            y--;
            pngdec_rgba_to_argb_backward(base + (u64)y * pitch,
                                         base + (u64)y * row_bytes, row_bytes);
        }
        pngdec_rgba_to_argb_inplace(base, row_bytes);
    } else {
        u32 split = bh;
        if (pitch > (u64)row_bytes) {
            const u64 gap = pitch - (u64)row_bytes;
            const u64 safe_y = (u64)row_bytes / gap + ((u64)row_bytes % gap != 0u);
            split = safe_y < 1u ? 1u : safe_y > (u64)bh ? bh : (u32)safe_y;
        }
        u32 y = bh;
        while (y > split && y > 1u) {
            y--;
            memcpy(base + (u64)y * pitch, base + (u64)y * row_bytes, row_bytes);
        }
        while (y > 1u) {
            y--;
            memmove(base + (u64)y * pitch, base + (u64)y * row_bytes, row_bytes);
        }
    }
}

static inline void pngdec_write_pixels(u32 data_addr, const u8* pixels,
                                       u32 bw, u32 bh, u32 desired_comp,
                                       int to_argb, u64 dst_pitch)
{
    const u32 row_bytes = bw * desired_comp;
    u8* dst = vm_base + data_addr;
    if (dst_pitch <= (u64)row_bytes) {
        const size_t total_bytes = (size_t)row_bytes * (size_t)bh;
        if (to_argb)
            pngdec_copy_rgba_to_argb(dst, pixels, total_bytes);
        else
            memcpy(dst, pixels, total_bytes);
        return;
    }
    const u8* src = pixels;
    if (to_argb) {
        for (u32 y = 0; y < bh; y++, dst += dst_pitch, src += row_bytes)
            pngdec_copy_rgba_to_argb(dst, src, row_bytes);
    } else {
        for (u32 y = 0; y < bh; y++, dst += dst_pitch, src += row_bytes)
            memcpy(dst, src, row_bytes);
    }
}

/* Read a NUL-terminated guest string into a host buffer. */
static void vm_read_str(u32 addr, char* dst, size_t cap)
{
    if (!cap) return;
    if (!addr) { dst[0] = 0; return; }
    const char* src = (const char*)(vm_base + addr);
    const void* nul = memchr(src, '\0', cap - 1);
    size_t n = nul ? (size_t)((const char*)nul - src) : (cap - 1);
    memcpy(dst, src, n);
    dst[n] = 0;
}

/* ---------------------------------------------------------------------------
 * stb_image inclusion
 *
 * cellPngDec.c is the "owner" TU — it defines STB_IMAGE_IMPLEMENTATION.
 * cellJpgDec.c and cellGifDec.c just include the header without the impl.
 * -----------------------------------------------------------------------*/
#if __has_include("stb_image.h")
  #define PNGDEC_HAS_STB 1
  #define STB_IMAGE_IMPLEMENTATION
  #define STBI_ONLY_PNG
  #define STBI_ONLY_JPEG
  #define STBI_ONLY_GIF
  #include "stb_image.h"
#elif defined(PS3RECOMP_HAS_STB_IMAGE)
  #define PNGDEC_HAS_STB 1
  #include "stb_image.h"
#else
  #define PNGDEC_HAS_STB 0
  /* stb_image.h not found — place it at libs/codec/stb_image.h */
#endif

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

#define PNGDEC_MAX_HANDLES      4
#define PNGDEC_MAX_SUBHANDLES   8

typedef struct {
    int  in_use;
} PngDecMainState;

typedef struct {
    int               in_use;
    u32               main_handle;
    CellPngDecSrc     src;
    CellPngDecInfo    info;
    CellPngDecInParam in_param;
    int               header_read;
    int               param_set;
    /* Source data loaded into host memory for stb_image */
    u8*               src_data;
    u32               src_size;
    int               src_allocated; /* 1 if we malloc'd src_data */
    u32               scratch[4];    /* decoder info outputs (no stack canary) */
    u8                pad_buf[1024]; /* pitched decode padding scratch */
    char              filename[CELL_PNGDEC_MAX_PATH]; /* host copy of guest path */
} PngDecSubState;

static PngDecMainState s_png_main[PNGDEC_MAX_HANDLES];
static PngDecSubState  s_png_sub[PNGDEC_MAX_SUBHANDLES];

/* Outlined cold trace/error logging keeps printf formatting and argument
 * setup out of the hot codec frames. */
static PPU_MEM_NOINLINE void pngdec_log_vm_base_null(u32 guest_addr)
{
    printf("[cellPngDec] ERROR: vm_base is NULL, cannot translate guest addr 0x%08X\n", guest_addr);
}
static PPU_MEM_NOINLINE void pngdec_log_translate_fail(const char* path)
{
    printf("[cellPngDec] Cannot translate path: %s\n", path);
}
static PPU_MEM_NOINLINE void pngdec_log_open_fail(const char* path, const char* host)
{
    printf("[cellPngDec] Cannot open file: %s (host: %s)\n", path, host);
}
static PPU_MEM_NOINLINE void pngdec_log_empty_file(const char* host)
{
    printf("[cellPngDec] File is empty or offset past end: %s\n", host);
}
static PPU_MEM_NOINLINE void pngdec_log_loaded(u32 size, const char* host)
{
    printf("[cellPngDec] Loaded %u bytes from '%s'\n", size, host);
}
static PPU_MEM_NOINLINE void pngdec_log_trace_create(void)
{
    printf("[cellPngDec] Create()\n");
}
static PPU_MEM_NOINLINE void pngdec_log_trace_destroy(u32 handle)
{
    printf("[cellPngDec] Destroy(handle=%u)\n", handle);
}
static PPU_MEM_NOINLINE void pngdec_log_trace_open(u32 main_handle, u32 src_select)
{
    printf("[cellPngDec] Open(main=%u, srcSelect=%u)\n", main_handle, src_select);
}
static PPU_MEM_NOINLINE void pngdec_log_trace_open_file(const char* name)
{
    printf("[cellPngDec]   file: '%s'\n", name);
}
static PPU_MEM_NOINLINE void pngdec_log_trace_open_buffer(u32 addr, u32 size)
{
    printf("[cellPngDec]   buffer: guest_addr=0x%08X size=%u\n", addr, size);
}
static PPU_MEM_NOINLINE void pngdec_log_trace_read_header(u32 sub_handle)
{
    printf("[cellPngDec] ReadHeader(sub=%u)\n", sub_handle);
}
static PPU_MEM_NOINLINE void pngdec_log_trace_info_native(u32 bw, u32 bh, u32 comp)
{
    printf("[cellPngDec]   %ux%u, %u components (Native Blood)\n", bw, bh, comp);
}
#if PNGDEC_HAS_STB
static PPU_MEM_NOINLINE void pngdec_log_trace_info_stbi(u32 w, u32 h, u32 comp)
{
    printf("[cellPngDec]   %ux%u, %u components\n", w, h, comp);
}
static PPU_MEM_NOINLINE void pngdec_log_stbi_info_fail(void)
{
    printf("[cellPngDec] stbi_info failed: %s\n", stbi_failure_reason());
}
#else
static PPU_MEM_NOINLINE void pngdec_log_trace_info_header_only(u32 w, u32 h)
{
    printf("[cellPngDec]   %ux%u (header-only parse, no stb_image)\n", w, h);
}
#endif
static PPU_MEM_NOINLINE void pngdec_log_trace_set_param(u32 sub_handle, u32 cs)
{
    printf("[cellPngDec] SetParameter(sub=%u, outputColorSpace=%u)\n", sub_handle, cs);
}
static PPU_MEM_NOINLINE void pngdec_log_trace_decode(u32 sub_handle)
{
    printf("[cellPngDec] DecodeData(sub=%u)\n", sub_handle);
}
static PPU_MEM_NOINLINE void pngdec_log_trace_decoded_native(u32 bw, u32 bh, u32 addr)
{
    printf("[cellPngDec]   decoded %ux%u -> guest 0x%08X (Native Blood)\n", bw, bh, addr);
}
#if PNGDEC_HAS_STB
static PPU_MEM_NOINLINE void pngdec_log_stbi_load_fail(void)
{
    printf("[cellPngDec] stbi_load failed: %s\n", stbi_failure_reason());
}
static PPU_MEM_NOINLINE void pngdec_log_trace_decoded_stbi(u32 w, u32 h, u32 addr,
                                                           u64 pitch, u32 row)
{
    printf("[cellPngDec]   decoded %ux%u -> guest 0x%08X (pitch %llu, row %u)\n",
           w, h, addr, (unsigned long long)pitch, row);
}
#else
static PPU_MEM_NOINLINE void pngdec_log_no_stb(void)
{
    printf("[cellPngDec] DecodeData: stb_image not available — place stb_image.h in libs/codec/\n");
}
#endif
static PPU_MEM_NOINLINE void pngdec_log_trace_close(u32 sub_handle)
{
    printf("[cellPngDec] Close(sub=%u)\n", sub_handle);
}

/* ---------------------------------------------------------------------------
 * Helper: load source data into host memory
 *
 * For BUFFER sources, the guest provides a PS3 address — we translate it
 * through vm_base. For FILE sources, we translate the PS3 path to a host
 * path and read the file.
 * -----------------------------------------------------------------------*/

/* File-source loading is outlined so the common BUFFER path (and the loader
 * frame itself) never pay for the 1 KiB host path buffer. */
static PNGDEC_NOINLINE int pngdec_load_file_source(PngDecSubState* sub)
{
    /* Translate PS3 path (e.g. "/dev_hdd0/game/NPUA80001/ICON0.PNG")
     * to a host filesystem path. */
    char host_path[CELL_FS_MAX_FS_PATH_LENGTH];
    if (cellfs_translate_path(sub->src.fileName, host_path, sizeof(host_path)) != 0) {
        pngdec_log_translate_fail(sub->src.fileName);
        return -1;
    }

    FILE* f = fopen(host_path, "rb");
    if (!f) {
        pngdec_log_open_fail(sub->src.fileName, host_path);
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
        pngdec_log_empty_file(host_path);
        return -1;
    }

    fseek(f, read_offset, SEEK_SET);

    sub->src_data = (u8*)malloc((size_t)read_size);
    if (!sub->src_data) {
        fclose(f);
        return -1;
    }

    sub->src_size = (u32)fread(sub->src_data, 1, (size_t)read_size, f);
    sub->src_allocated = 1;
    fclose(f);

    if (PPU_MEM_UNLIKELY(pngdec_trace_on()))
        pngdec_log_loaded(sub->src_size, host_path);
    return 0;
}

static int pngdec_load_source(PngDecSubState* sub)
{
    if (sub->src_data) return 0; /* already loaded */

    if (sub->src.srcSelect == CELL_PNGDEC_BUFFER) {
        /* streamPtr is a 32-bit guest address */
        u32 guest_addr = (u32)sub->src.streamPtr;
        if (!vm_base) {
            pngdec_log_vm_base_null(guest_addr);
            return -1;
        }
        sub->src_data = vm_base + guest_addr;
        sub->src_size = sub->src.streamSize;
        sub->src_allocated = 0;
        return 0;
    }

    if (sub->src.srcSelect == CELL_PNGDEC_FILE)
        return pngdec_load_file_source(sub);

    return -1;
}

static void pngdec_free_source(PngDecSubState* sub)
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

/* All public entry points take GUEST addresses (u32) for pointer parameters --
 * the HLE bridge passes the raw gpr values, so a `CellPngDecMainHandle*` arrives
 * as a big-endian guest address, NOT a host pointer. Handles are opaque to the
 * guest, so we hand back small indices. */

s32 cellPngDecCreate(u32 mainHandle_addr, u32 threadInParam_addr, u32 threadOutParam_addr)
{
    (void)threadInParam_addr;
    if (PPU_MEM_UNLIKELY(pngdec_trace_on()))
        pngdec_log_trace_create();

    if (!mainHandle_addr)
        return CELL_PNGDEC_ERROR_ARG;

    for (u32 i = 0; i < PNGDEC_MAX_HANDLES; i++) {
        if (!s_png_main[i].in_use) {
            s_png_main[i].in_use = 1;
            vm_write32(mainHandle_addr, i);   /* handle value -> guest memory */
            if (threadOutParam_addr)
                vm_write32(threadOutParam_addr + 0, 0x00010000);  /* pngCodecVersion */
            return CELL_OK;
        }
    }

    return CELL_PNGDEC_ERROR_BUSY;
}

s32 cellPngDecDestroy(CellPngDecMainHandle mainHandle)
{
    if (PPU_MEM_UNLIKELY(pngdec_trace_on()))
        pngdec_log_trace_destroy(mainHandle);

    if (mainHandle >= PNGDEC_MAX_HANDLES || !s_png_main[mainHandle].in_use)
        return CELL_PNGDEC_ERROR_ARG;

    for (u32 i = 0; i < PNGDEC_MAX_SUBHANDLES; i++) {
        if (s_png_sub[i].in_use && s_png_sub[i].main_handle == mainHandle) {
            pngdec_free_source(&s_png_sub[i]);
            s_png_sub[i].in_use = 0;
        }
    }

    s_png_main[mainHandle].in_use = 0;
    return CELL_OK;
}

/* CellPngDecSrc guest layout (real SDK, 32 bytes):
 *   +0  srcSelect(u32)  +4 fileName(char*)  +8 fileOffset(s64)
 *   +16 fileSize(u32)   +20 streamPtr(void*) +24 streamSize(u32)
 *   +28 spuThreadEnable(u32) */
s32 cellPngDecOpen(CellPngDecMainHandle mainHandle,
                   u32 subHandle_addr, u32 src_addr, u32 openInfo_addr)
{
    if (mainHandle >= PNGDEC_MAX_HANDLES || !s_png_main[mainHandle].in_use)
        return CELL_PNGDEC_ERROR_SEQ;

    if (!subHandle_addr || !src_addr)
        return CELL_PNGDEC_ERROR_ARG;

    u32 srcSelect = vm_read32(src_addr + 0);
    if (PPU_MEM_UNLIKELY(pngdec_trace_on()))
        pngdec_log_trace_open(mainHandle, srcSelect);

    for (u32 i = 0; i < PNGDEC_MAX_SUBHANDLES; i++) {
        if (!s_png_sub[i].in_use) {
            PngDecSubState* sub = &s_png_sub[i];
            memset(sub, 0, sizeof(PngDecSubState));
            sub->in_use = 1;
            sub->main_handle = mainHandle;
            sub->src.srcSelect = srcSelect;
            sub->src.fileOffset = (u64)vm_read64(src_addr + 8);
            sub->src.fileSize   = vm_read32(src_addr + 16);
            sub->src.streamPtr  = vm_read32(src_addr + 20);  /* guest addr as value */
            sub->src.streamSize = vm_read32(src_addr + 24);
            if (srcSelect == CELL_PNGDEC_FILE) {
                u32 name_addr = vm_read32(src_addr + 4);
                vm_read_str(name_addr, sub->filename, sizeof(sub->filename));
                sub->src.fileName = sub->filename;
                if (PPU_MEM_UNLIKELY(pngdec_trace_on()))
                    pngdec_log_trace_open_file(sub->filename);
            } else if (srcSelect == CELL_PNGDEC_BUFFER) {
                if (PPU_MEM_UNLIKELY(pngdec_trace_on()))
                    pngdec_log_trace_open_buffer((u32)sub->src.streamPtr, sub->src.streamSize);
            }

            vm_write32(subHandle_addr, i);
            if (openInfo_addr)
                vm_write32(openInfo_addr + 0, 0);   /* initSpaceAllocated */
            return CELL_OK;
        }
    }

    return CELL_PNGDEC_ERROR_BUSY;
}

static PNGDEC_ALWAYS_INLINE void pngdec_put_be32(u8* p, u32 v)
{
    const u32 w = ps3_bswap32(v);
    memcpy(p, &w, 4);
}

/* CellPngDecInfo guest layout (7 x u32): imageWidth, imageHeight,
 * numComponents, colorSpace, bitDepth, interlaceMethod, chunkInformation.
 * Outlined with unrolled field stores: one guest block store, one local
 * buffer frame and no per-call word-array loop in ReadHeader. */
static PNGDEC_NOINLINE void pngdec_write_info(u32 addr, const CellPngDecInfo* in)
{
    u8 be_buf[28];
    if (PPU_MEM_UNLIKELY(g_ww_hi && addr < g_ww_hi && (u64)addr + 28u > g_ww_lo)) {
        PS3_WW_CHECK(addr + 0u,  in->imageWidth, 4);
        PS3_WW_CHECK(addr + 4u,  in->imageHeight, 4);
        PS3_WW_CHECK(addr + 8u,  in->numComponents, 4);
        PS3_WW_CHECK(addr + 12u, in->colorSpace, 4);
        PS3_WW_CHECK(addr + 16u, in->bitDepth, 4);
        PS3_WW_CHECK(addr + 20u, in->interlaceMethod, 4);
        PS3_WW_CHECK(addr + 24u, in->chunkInformation, 4);
    }
    pngdec_put_be32(be_buf + 0u,  in->imageWidth);
    pngdec_put_be32(be_buf + 4u,  in->imageHeight);
    pngdec_put_be32(be_buf + 8u,  in->numComponents);
    pngdec_put_be32(be_buf + 12u, in->colorSpace);
    pngdec_put_be32(be_buf + 16u, in->bitDepth);
    pngdec_put_be32(be_buf + 20u, in->interlaceMethod);
    pngdec_put_be32(be_buf + 24u, in->chunkInformation);
    vm_memcpy_to(addr, be_buf, sizeof(be_buf));
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        ppu_resv_break_store(addr + 0u);
        ppu_resv_break_store(addr + 4u);
        ppu_resv_break_store(addr + 8u);
        ppu_resv_break_store(addr + 12u);
        ppu_resv_break_store(addr + 16u);
        ppu_resv_break_store(addr + 20u);
        ppu_resv_break_store(addr + 24u);
    }
}

#if PNGDEC_HAS_STB
/* Outlined stb header fallback keeps the inlined stbi_info context and its
 * stack-protector frame out of the native-Block ReadHeader path. */
static PNGDEC_NOINLINE s32 pngdec_header_stbi(PngDecSubState* sub, u32 info_addr)
{
    int* const w = (int*)&sub->scratch[0];
    int* const h = (int*)&sub->scratch[1];
    int* const comp = (int*)&sub->scratch[2];
    if (!stbi_info_from_memory(sub->src_data, (int)sub->src_size, w, h, comp)) {
        pngdec_log_stbi_info_fail();
        return CELL_PNGDEC_ERROR_HEADER;
    }

    sub->info.imageWidth    = (u32)*w;
    sub->info.imageHeight   = (u32)*h;
    sub->info.numComponents = (u32)*comp;
    sub->info.bitDepth      = 8;
    sub->info.interlaceMethod = 0;
    sub->info.chunkInformation = 0;

    switch (*comp) {
        case 1: sub->info.colorSpace = CELL_PNGDEC_GRAYSCALE; break;
        case 2: sub->info.colorSpace = CELL_PNGDEC_GRAYSCALE_ALPHA; break;
        case 3: sub->info.colorSpace = CELL_PNGDEC_RGB; break;
        case 4: sub->info.colorSpace = CELL_PNGDEC_RGBA; break;
        default: sub->info.colorSpace = CELL_PNGDEC_RGBA; break;
    }

    if (PPU_MEM_UNLIKELY(pngdec_trace_on()))
        pngdec_log_trace_info_stbi((u32)*w, (u32)*h, (u32)*comp);

    sub->header_read = 1;
    pngdec_write_info(info_addr, &sub->info);
    return CELL_OK;
}
#endif

s32 cellPngDecReadHeader(CellPngDecMainHandle mainHandle,
                         CellPngDecSubHandle subHandle,
                         u32 info_addr)
{
    (void)mainHandle;
    if (PPU_MEM_UNLIKELY(pngdec_trace_on()))
        pngdec_log_trace_read_header(subHandle);

    if (subHandle >= PNGDEC_MAX_SUBHANDLES || !s_png_sub[subHandle].in_use)
        return CELL_PNGDEC_ERROR_SEQ;

    if (!info_addr)
        return CELL_PNGDEC_ERROR_ARG;

    PngDecSubState* sub = &s_png_sub[subHandle];

    if (pngdec_load_source(sub) < 0)
        return CELL_PNGDEC_ERROR_OPEN_FILE;

    /* Native Blood v5 PNG header parser (ps3_hle_codec, Module #16, zero shims).
     * Outputs land in the handle state so no address-taken stack locals pull a
     * stack-protector canary into this entry frame. */
    {
        u32* const out = sub->scratch;
        out[0] = out[1] = out[2] = out[3] = 0;
        if (blood_hybrid_png_decode_info(sub->src_data, sub->src_size,
                                         &out[0], &out[1], &out[2], &out[3])) {
            const u32 bw = out[0], bh = out[1], bct = out[2], bbd = out[3];
            sub->info.imageWidth = bw;
            sub->info.imageHeight = bh;
            sub->info.bitDepth = bbd ? bbd : 8u;
            sub->info.interlaceMethod = 0;
            sub->info.chunkInformation = 0;
            switch (bct) {
                case 0: sub->info.colorSpace = CELL_PNGDEC_GRAYSCALE;       sub->info.numComponents = 1; break;
                case 2: sub->info.colorSpace = CELL_PNGDEC_RGB;             sub->info.numComponents = 3; break;
                case 3: sub->info.colorSpace = CELL_PNGDEC_PALETTE;         sub->info.numComponents = 1; break;
                case 4: sub->info.colorSpace = CELL_PNGDEC_GRAYSCALE_ALPHA; sub->info.numComponents = 2; break;
                case 6: sub->info.colorSpace = CELL_PNGDEC_RGBA;            sub->info.numComponents = 4; break;
                default: sub->info.colorSpace = CELL_PNGDEC_RGBA;           sub->info.numComponents = 4; break;
            }
            if (PPU_MEM_UNLIKELY(pngdec_trace_on()))
                pngdec_log_trace_info_native(bw, bh, sub->info.numComponents);
            sub->header_read = 1;
            pngdec_write_info(info_addr, &sub->info);
            return CELL_OK;
        }
    }

#if PNGDEC_HAS_STB
    return pngdec_header_stbi(sub, info_addr);
#else
    /* Fallback: minimal PNG header parsing without stb_image */
    if (sub->src_size < 33) /* minimum: 8 sig + 25 IHDR */
        return CELL_PNGDEC_ERROR_HEADER;

    /* Check PNG signature */
    static const u8 png_sig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    if (memcmp(sub->src_data, png_sig, 8) != 0)
        return CELL_PNGDEC_ERROR_STREAM_FORMAT;

    /* Parse IHDR (starts at offset 8, length=4, type=4, data=13) */
    const u8* ihdr = sub->src_data + 16; /* skip sig(8) + length(4) + "IHDR"(4) */
    u32 w = ((u32)ihdr[0] << 24) | ((u32)ihdr[1] << 16) | ((u32)ihdr[2] << 8) | ihdr[3];
    u32 h = ((u32)ihdr[4] << 24) | ((u32)ihdr[5] << 16) | ((u32)ihdr[6] << 8) | ihdr[7];
    u8 bit_depth   = ihdr[8];
    u8 color_type  = ihdr[9];
    u8 interlace   = ihdr[12];

    sub->info.imageWidth  = w;
    sub->info.imageHeight = h;
    sub->info.bitDepth    = bit_depth;
    sub->info.interlaceMethod = interlace;

    switch (color_type) {
        case 0: sub->info.colorSpace = CELL_PNGDEC_GRAYSCALE;       sub->info.numComponents = 1; break;
        case 2: sub->info.colorSpace = CELL_PNGDEC_RGB;             sub->info.numComponents = 3; break;
        case 3: sub->info.colorSpace = CELL_PNGDEC_PALETTE;         sub->info.numComponents = 1; break;
        case 4: sub->info.colorSpace = CELL_PNGDEC_GRAYSCALE_ALPHA; sub->info.numComponents = 2; break;
        case 6: sub->info.colorSpace = CELL_PNGDEC_RGBA;            sub->info.numComponents = 4; break;
        default: sub->info.colorSpace = CELL_PNGDEC_RGBA;           sub->info.numComponents = 4; break;
    }

    if (PPU_MEM_UNLIKELY(pngdec_trace_on()))
        pngdec_log_trace_info_header_only(w, h);

    sub->header_read = 1;
    pngdec_write_info(info_addr, &sub->info);
    return CELL_OK;
#endif
}

/* CellPngDecInParam guest layout (7 x u32): commandPtr, outputMode,
 * outputColorSpace, outputBitDepth, outputPackFlag, outputAlphaSelect,
 * outputColorAlpha.
 * CellPngDecOutParam guest layout: outputWidthByte(u64 @0), then u32s at
 * +8 width, +12 height, +16 components, +20 bitDepth, +24 mode, +28 colorSpace,
 * +32 useMemorySpace. Outlined so SetParameter keeps no 36-byte pack buffer
 * or stack canary in its entry frame. */
static PNGDEC_NOINLINE void pngdec_store_out_param(u32 addr, u64 widthByte,
                                                   u32 width, u32 height,
                                                   u32 comp, u32 out_cs)
{
    u8 be_out[36];
    u32 out_words[7];
    out_words[0] = width;
    out_words[1] = height;
    out_words[2] = comp;
    out_words[3] = 8u;
    out_words[4] = 0u;
    out_words[5] = out_cs;
    out_words[6] = (u32)(widthByte * height);
    const u64 be_wb = ps3_bswap64(widthByte);
    memcpy(be_out, &be_wb, 8);
    for (u32 i = 0; i < 7; i++)
        pngdec_put_be32(be_out + 8u + (size_t)i * 4u, out_words[i]);
    if (PPU_MEM_UNLIKELY(g_ww_hi && addr < g_ww_hi && (u64)addr + 36u > g_ww_lo)) {
        PS3_WW_CHECK(addr + 0u, widthByte, 8);
        for (u32 i = 0; i < 7; i++)
            PS3_WW_CHECK(addr + 8u + i * 4u, out_words[i], 4);
    }
    vm_memcpy_to(addr, be_out, sizeof(be_out));
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        ppu_resv_break_store(addr + 0u);
        for (u32 i = 0; i < 7; i++)
            ppu_resv_break_store(addr + 8u + i * 4u);
    }
}

s32 cellPngDecSetParameter(CellPngDecMainHandle mainHandle,
                           CellPngDecSubHandle subHandle,
                           u32 inParam_addr, u32 outParam_addr)
{
    (void)mainHandle;

    if (subHandle >= PNGDEC_MAX_SUBHANDLES || !s_png_sub[subHandle].in_use)
        return CELL_PNGDEC_ERROR_SEQ;

    if (!inParam_addr || !outParam_addr)
        return CELL_PNGDEC_ERROR_ARG;

    PngDecSubState* sub = &s_png_sub[subHandle];
    if (!sub->header_read)
        return CELL_PNGDEC_ERROR_SEQ;

    sub->in_param.commandPtr        = vm_read32(inParam_addr + 0u);
    sub->in_param.outputMode        = vm_read32(inParam_addr + 4u);
    sub->in_param.outputColorSpace  = vm_read32(inParam_addr + 8u);
    sub->in_param.outputBitDepth    = vm_read32(inParam_addr + 12u);
    sub->in_param.outputPackFlag    = vm_read32(inParam_addr + 16u);
    sub->in_param.outputAlphaSelect = vm_read32(inParam_addr + 20u);
    sub->in_param.outputColorAlpha  = vm_read32(inParam_addr + 24u);
    sub->param_set = 1;

    if (PPU_MEM_UNLIKELY(pngdec_trace_on()))
        pngdec_log_trace_set_param(subHandle, sub->in_param.outputColorSpace);

    /* Compute output parameters */
    u32 out_cs = sub->in_param.outputColorSpace;
    u32 out_comp = pngdec_output_components(out_cs);
    if (out_cs != CELL_PNGDEC_COLOR_SPACE_GRAYSCALE &&
        out_cs != CELL_PNGDEC_COLOR_SPACE_RGB &&
        out_cs != CELL_PNGDEC_COLOR_SPACE_RGBA &&
        out_cs != CELL_PNGDEC_COLOR_SPACE_ARGB)
        out_cs = CELL_PNGDEC_COLOR_SPACE_RGBA;

    const u64 widthByte = (u64)(sub->info.imageWidth * out_comp);
    pngdec_store_out_param(outParam_addr, widthByte, sub->info.imageWidth,
                           sub->info.imageHeight, out_comp, out_cs);
    return CELL_OK;
}

/* Fallback for an unexpected status value (the codec only produces FINISH/STOP). */
static PNGDEC_NOINLINE void pngdec_write_outinfo_other(u32 addr, u32 status)
{
    u8 be[16] = {0};
    pngdec_put_be32(be + 12u, status);
    if (PPU_MEM_UNLIKELY(g_ww_hi && addr < g_ww_hi && (u64)addr + 16u > g_ww_lo)) {
        PS3_WW_CHECK(addr + 0u, 0u, 4);
        PS3_WW_CHECK(addr + 4u, 0u, 4);
        PS3_WW_CHECK(addr + 8u, 0u, 4);
        PS3_WW_CHECK(addr + 12u, status, 4);
    }
    vm_memcpy_to(addr, be, sizeof(be));
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        ppu_resv_break_store(addr + 0u);
        ppu_resv_break_store(addr + 4u);
        ppu_resv_break_store(addr + 8u);
        ppu_resv_break_store(addr + 12u);
    }
}

/* CellPngDecDataOutInfo guest layout (4 x u32): chunkInformation, numText,
 * numUnknownChunk, status. FINISH (0) and STOP (1) are the only statuses the
 * codec produces, so build them from static big-endian templates without a
 * stack buffer or per-word swap loop; the helper stays out of line to keep
 * the coherence/reservation scan in one place. */
static PNGDEC_NOINLINE void pngdec_write_outinfo(u32 addr, u32 status)
{
    if (!addr) return;
    if (PPU_MEM_UNLIKELY(status > 1u)) {
        pngdec_write_outinfo_other(addr, status);
        return;
    }
    static const u8 be_zero16[16] = {0};
    static const u8 be_stop16[16] = {
        0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 1
    };
    const u8* src = status ? be_stop16 : be_zero16;
    if (PPU_MEM_UNLIKELY(g_ww_hi && addr < g_ww_hi && (u64)addr + 16u > g_ww_lo)) {
        PS3_WW_CHECK(addr + 0u, 0u, 4);
        PS3_WW_CHECK(addr + 4u, 0u, 4);
        PS3_WW_CHECK(addr + 8u, 0u, 4);
        PS3_WW_CHECK(addr + 12u, status, 4);
    }
    vm_memcpy_to(addr, src, 16u);
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        ppu_resv_break_store(addr + 0u);
        ppu_resv_break_store(addr + 4u);
        ppu_resv_break_store(addr + 8u);
        ppu_resv_break_store(addr + 12u);
    }
}

#if PNGDEC_HAS_STB
/* Outlined stb decode fallback keeps the inlined stbi_load context and its
 * stack-protector frame out of the native-Block DecodeData path. */
static PNGDEC_NOINLINE s32 pngdec_decode_stbi(PngDecSubState* sub, u32 data_addr,
                                               u32 desired_comp, int swizzle_argb,
                                               u64 dst_pitch, u32 dataOutInfo_addr)
{
    int* const w = (int*)&sub->scratch[0];
    int* const h = (int*)&sub->scratch[1];
    int* const comp = (int*)&sub->scratch[2];
    u8* pixels = stbi_load_from_memory(sub->src_data, (int)sub->src_size,
                                       w, h, comp, (int)desired_comp);
    if (!pixels) {
        pngdec_log_stbi_load_fail();
        pngdec_write_outinfo(dataOutInfo_addr, CELL_PNGDEC_DEC_STATUS_STOP);
        return CELL_PNGDEC_ERROR_STREAM_FORMAT;
    }

    u32 row_bytes = (u32)*w * desired_comp;
    u64 eff_pitch = (dst_pitch < row_bytes) ? row_bytes : dst_pitch;

    /* Single-pass fused RGBA->ARGB swizzle + row copy into guest buffer. */
    pngdec_write_pixels(data_addr, pixels, (u32)*w, (u32)*h, desired_comp,
                        swizzle_argb, eff_pitch);
    stbi_image_free(pixels);

    if (PPU_MEM_UNLIKELY(pngdec_trace_on()))
        pngdec_log_trace_decoded_stbi((u32)*w, (u32)*h, data_addr, eff_pitch, row_bytes);

    pngdec_write_outinfo(dataOutInfo_addr, CELL_PNGDEC_DEC_STATUS_FINISH);
    return CELL_OK;
}
#endif

/* Outlined temp-buffer fallback for overlapping source/output buffers. */
static PNGDEC_NOINLINE int pngdec_decode_temp(PngDecSubState* sub, u32 data_addr,
                                               u32 desired_comp, u64 dst_pitch,
                                               u64 total_cap, int swizzle_argb,
                                               u32 dataOutInfo_addr)
{
    u8* pixels = (u8*)malloc((size_t)total_cap);
    if (pixels) {
        u32* const out = sub->scratch;
        out[0] = out[1] = 0;
        if (blood_hybrid_png_decode_rgba(sub->src_data, sub->src_size, desired_comp,
                                         pixels, (u32)total_cap, &out[0], &out[1])) {
            const u32 bw = out[0], bh = out[1];
            pngdec_write_pixels(data_addr, pixels, bw, bh, desired_comp,
                                swizzle_argb, dst_pitch);
            free(pixels);
            if (PPU_MEM_UNLIKELY(pngdec_trace_on()))
                pngdec_log_trace_decoded_native(bw, bh, data_addr);
            pngdec_write_outinfo(dataOutInfo_addr, CELL_PNGDEC_DEC_STATUS_FINISH);
            return 1;
        }
        free(pixels);
        blood_hybrid_note_fallback(BLOOD_MOD_HLE_CODEC, "png_decode");
    }
    return 0;
}

/* Outlined pitched direct-decode path: keeps the 1 KiB padding scratch and
 * its stack-protector frame out of the hot DecodeData entry.
 * Returns 1 when the image was decoded into the guest buffer. */
static PNGDEC_NOINLINE int pngdec_decode_pitched(PngDecSubState* sub, u8* data_host,
                                                  size_t tight_row, u32 desired_comp,
                                                  u64 dst_pitch, u64 total_cap,
                                                  int swizzle_argb, u32 data_addr,
                                                  u32 dataOutInfo_addr)
{
    const u32 bh_total = sub->info.imageHeight;
    const size_t pad_total = pngdec_padded_bytes(tight_row, bh_total, dst_pitch);
    u8* pad_save = NULL;
    int pad_heap = 0;
    int have_pad = 1;
    /* Wide gaps cost more to save/restore than the temp allocation they
     * avoid; fall back to the temp path. */
    if (pad_total > 4096u && (u64)pad_total * 16u > total_cap)
        have_pad = 0;
    if (have_pad && pad_total) {
        if (pad_total <= sizeof(sub->pad_buf)) {
            pad_save = sub->pad_buf;
        } else {
            pad_save = (u8*)malloc(pad_total);
            if (!pad_save)
                have_pad = 0;
            else
                pad_heap = 1;
        }
    }
    if (have_pad) {
        u32* const out = sub->scratch;
        out[0] = out[1] = 0;
        if (pad_save)
            pngdec_padded_copy(data_host, tight_row, bh_total, dst_pitch, pad_save, 1);
        const int ok = blood_hybrid_png_decode_rgba(sub->src_data, sub->src_size,
                                                    desired_comp, data_host,
                                                    (u32)total_cap, &out[0], &out[1]);
        const u32 bw = out[0], bh = out[1];
        if (ok)
            pngdec_expand_pitched(data_host, bw, bh, desired_comp, swizzle_argb, dst_pitch);
        if (pad_save) {
            pngdec_padded_copy(data_host, tight_row, bh_total, dst_pitch, pad_save, 0);
            if (pad_heap)
                free(pad_save);
        }
        if (ok) {
            if (PPU_MEM_UNLIKELY(pngdec_trace_on()))
                pngdec_log_trace_decoded_native(bw, bh, data_addr);
            pngdec_write_outinfo(dataOutInfo_addr, CELL_PNGDEC_DEC_STATUS_FINISH);
            return 1;
        }
        blood_hybrid_note_fallback(BLOOD_MOD_HLE_CODEC, "png_decode");
        return 0;
    }
    return pngdec_decode_temp(sub, data_addr, desired_comp, dst_pitch, total_cap,
                              swizzle_argb, dataOutInfo_addr);
}

/* Outlined native decode path: keeps address-taken stack locals (and the
 * stack-protector canary they pull into the entry frame) out of DecodeData.
 * Returns 1 when the native decoder handled the image. */
static PNGDEC_NOINLINE int pngdec_decode_native(PngDecSubState* sub, u32 data_addr,
                                                 u32 desired_comp, u64 dst_pitch,
                                                 int swizzle_argb, u32 dataOutInfo_addr)
{
    const u64 expected_row = (u64)sub->info.imageWidth * (u64)desired_comp;
    const u64 total_cap = expected_row * (u64)sub->info.imageHeight;
    if (total_cap == 0 || total_cap > (64ULL * 1024ULL * 1024ULL))
        return 0;

    u8* data_host = vm_base + data_addr;
    const int src_disjoint = sub->src_allocated ||
                             (data_host + total_cap <= sub->src_data) ||
                             (sub->src_data + sub->src_size <= data_host);
    if (src_disjoint) {
        if (dst_pitch <= expected_row) {
            /* Zero-copy direct decode into guest buffer (avoids malloc/mmap + memcpy). */
            u32* const out = sub->scratch;
            out[0] = out[1] = 0;
            if (blood_hybrid_png_decode_rgba(sub->src_data, sub->src_size, desired_comp,
                                             data_host, (u32)total_cap, &out[0], &out[1])) {
                const u32 bw = out[0], bh = out[1];
                if (swizzle_argb)
                    pngdec_rgba_to_argb_inplace(data_host, (size_t)bw * (size_t)bh * 4u);
                if (PPU_MEM_UNLIKELY(pngdec_trace_on()))
                    pngdec_log_trace_decoded_native(bw, bh, data_addr);
                pngdec_write_outinfo(dataOutInfo_addr, CELL_PNGDEC_DEC_STATUS_FINISH);
                return 1;
            }
            blood_hybrid_note_fallback(BLOOD_MOD_HLE_CODEC, "png_decode");
        } else if (pngdec_decode_pitched(sub, data_host, (size_t)expected_row,
                                         desired_comp, dst_pitch, total_cap,
                                         swizzle_argb, data_addr,
                                         dataOutInfo_addr)) {
            return 1;
        }
    } else if (pngdec_decode_temp(sub, data_addr, desired_comp, dst_pitch,
                                  total_cap, swizzle_argb, dataOutInfo_addr)) {
        return 1;
    }
    return 0;
}

s32 cellPngDecDecodeData(CellPngDecMainHandle mainHandle,
                         CellPngDecSubHandle subHandle,
                         u32 data_addr, u32 dataCtrlParam_addr, u32 dataOutInfo_addr)
{
    (void)mainHandle;
    if (PPU_MEM_UNLIKELY(pngdec_trace_on()))
        pngdec_log_trace_decode(subHandle);

    if (subHandle >= PNGDEC_MAX_SUBHANDLES || !s_png_sub[subHandle].in_use)
        return CELL_PNGDEC_ERROR_SEQ;

    if (!data_addr)
        return CELL_PNGDEC_ERROR_ARG;

    PngDecSubState* sub = &s_png_sub[subHandle];
    if (!sub->header_read || !sub->param_set)
        return CELL_PNGDEC_ERROR_SEQ;

    const u64 dst_pitch = dataCtrlParam_addr ? vm_read64(dataCtrlParam_addr + 0) : 0;
    const int to_argb = (sub->in_param.outputColorSpace == CELL_PNGDEC_COLOR_SPACE_ARGB);
    const u32 desired_comp = pngdec_output_components(sub->in_param.outputColorSpace);
    const int swizzle_argb = to_argb && desired_comp == 4u;

    /* Native Blood v5 PNG decoder (ps3_hle_codec, Module #16, zero shims) */
    if (blood_hybrid_enabled(BLOOD_MOD_HLE_CODEC) && sub->info.imageWidth > 0 &&
        sub->info.imageHeight > 0 &&
        pngdec_decode_native(sub, data_addr, desired_comp, dst_pitch,
                             swizzle_argb, dataOutInfo_addr))
        return CELL_OK;

#if PNGDEC_HAS_STB
    return pngdec_decode_stbi(sub, data_addr, desired_comp, swizzle_argb,
                              dst_pitch, dataOutInfo_addr);
#else
    pngdec_log_no_stb();
    pngdec_write_outinfo(dataOutInfo_addr, CELL_PNGDEC_DEC_STATUS_STOP);
    return (s32)CELL_ENOSYS;
#endif
}

s32 cellPngDecClose(CellPngDecMainHandle mainHandle,
                    CellPngDecSubHandle subHandle)
{
    (void)mainHandle;
    if (PPU_MEM_UNLIKELY(pngdec_trace_on()))
        pngdec_log_trace_close(subHandle);

    if (subHandle >= PNGDEC_MAX_SUBHANDLES || !s_png_sub[subHandle].in_use)
        return CELL_PNGDEC_ERROR_SEQ;

    pngdec_free_source(&s_png_sub[subHandle]);
    s_png_sub[subHandle].in_use = 0;
    return CELL_OK;
}
