/*
 * ps3recomp - cellFont HLE implementation
 *
 * Font system with optional stb_truetype.h backend for actual TTF rendering.
 * Without stb_truetype, returns valid (but empty) glyph data so games
 * don't crash.
 */

#include "cellFont.h"
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_read/vm_write: guest EA -> host */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(__GNUC__) || defined(__clang__)
#  define FONT_LIKELY(x) __builtin_expect(!!(x), 1)
#  define FONT_ALWAYS_INLINE inline __attribute__((always_inline))
#  define FONT_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#  define FONT_LIKELY(x) (x)
#  define FONT_ALWAYS_INLINE __forceinline
#  define FONT_NOINLINE __declspec(noinline)
#else
#  define FONT_LIKELY(x) (x)
#  define FONT_ALWAYS_INLINE inline
#  define FONT_NOINLINE
#endif

#if defined(_M_X64) || defined(__x86_64__) || defined(__SSE2__) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
  #define FONT_HAS_SSE2 1
  #include <emmintrin.h>
#endif
#if (defined(_M_X64) || defined(__x86_64__)) && (defined(__AVX2__) || defined(__SSE4_1__))
  #include <immintrin.h>
#endif

#if (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX2__)
#  define FONT_HAS_AVX2 1
#else
#  define FONT_HAS_AVX2 0
#endif

/* pshufb (SSSE3, bundled with SSE4.1) byte-shuffles guest big-endian stores. */
#if (defined(_M_X64) || defined(__x86_64__)) && \
    (defined(__AVX2__) || defined(__SSE4_1__))
#  define FONT_HAS_SSE4_1 1
#else
#  define FONT_HAS_SSE4_1 0
#endif

/* ARM64 NEON glyph blitter; byte-lane select requires little-endian. */
#if defined(_M_ARM64) || (defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__)))
#  if !defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#    define FONT_HAS_NEON 1
#    include <arm_neon.h>
#  endif
#endif
#ifndef FONT_HAS_NEON
#  define FONT_HAS_NEON 0
#endif

/* Try to include stb_truetype */
#if __has_include("stb_truetype.h")
  #define FONT_HAS_STB 1
  #ifndef STB_TRUETYPE_IMPLEMENTATION
    #define STB_TRUETYPE_IMPLEMENTATION
  #endif
  #include "stb_truetype.h"
#elif defined(PS3RECOMP_HAS_STB_TRUETYPE)
  #define FONT_HAS_STB 1
  #include "stb_truetype.h"
#else
  #define FONT_HAS_STB 0
#endif

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables per-call logs.
 * The getenv probe is kept out of line so API entry points only pay one
 * relaxed load and a predicted-not-taken branch. */
static int s_font_verbose = -1;
static PPU_MEM_NOINLINE int font_trace_probe(void)
{
    const char* e = getenv("PS3_VERBOSE");
    int v = (e && e[0] && e[0] != '0') ? 1 : 0;
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&s_font_verbose, v, __ATOMIC_RELAXED);
#else
    s_font_verbose = v;
#endif
    return v;
}

static inline int font_trace_on(void)
{
#if defined(__GNUC__) || defined(__clang__)
    int v = __atomic_load_n(&s_font_verbose, __ATOMIC_RELAXED);
    if (PPU_MEM_UNLIKELY(v < 0))
        v = font_trace_probe();
    return v;
#else
    int v = s_font_verbose;
    if (PPU_MEM_UNLIKELY(v < 0))
        v = font_trace_probe();
    return v;
#endif
}

/* Cold trace helpers keep formatting/code size out of the hot frames. */
static PPU_MEM_NOINLINE void font_trace_init(void)
{
    printf("[cellFont] Init()\n");
}
static PPU_MEM_NOINLINE void font_trace_end(void)
{
    printf("[cellFont] End()\n");
}
static PPU_MEM_NOINLINE void font_trace_open_file(const char* path)
{
    printf("[cellFont] OpenFontFile(%s)\n", path ? path : "(null)");
}
static PPU_MEM_NOINLINE void font_trace_open_memory(u32 dataSize)
{
    printf("[cellFont] OpenFontMemory(size=%u)\n", dataSize);
}
static PPU_MEM_NOINLINE void font_trace_open_fontset(u32 want_type)
{
    printf("[cellFont] OpenFontset(type=0x%X)\n", want_type);
}
static PPU_MEM_NOINLINE void font_log_open_failed(const char* path)
{
    printf("[cellFont] Cannot open font file: %s\n", path);
}
#if FONT_HAS_STB
static PPU_MEM_NOINLINE void font_log_stb_init_failed(const char* path)
{
    printf("[cellFont] stbtt_InitFont failed for: %s\n", path);
}
#endif

static inline u32 font_float_bits(float v)
{
    u32 bits;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

/* ---------------------------------------------------------------------------
 * Per-font L2-friendly caches (lazily allocated only for active STB fonts)
 * -----------------------------------------------------------------------*/

#if FONT_HAS_STB
#define FONT_CACHE_SLOTS   256u
#define FONT_CACHE_MASK    (FONT_CACHE_SLOTS - 1u)
#define FONT_BITMAP_SLAB   65536u
#define FONT_BITMAP_MAX    16384u

typedef struct {
    u32 code;
    s32 glyph;
    s32 advance_width;
    s32 left_side_bearing;
    u8  valid;
} FontGlyphEntry;

typedef struct {
    u32                  code;
    u32                  scale_bits;
    s32                  glyph;
    CellFontGlyphMetrics metrics;
    u8                   valid;
} FontMetricsEntry;

typedef struct {
    u32 code;
    u32 scale_bits;
    u32 gen;
    u32 off;
    s32 bw;
    s32 bh;
    u8  valid;
} FontBitmapEntry;

typedef struct {
    FontGlyphEntry   glyphs[FONT_CACHE_SLOTS];
    FontMetricsEntry metrics[FONT_CACHE_SLOTS];
    FontBitmapEntry  bitmaps[FONT_CACHE_SLOTS];
    u32              slab_used;
    u32              slab_gen;
    u8               slab[FONT_BITMAP_SLAB];
} FontCache;

static inline u32 font_hash_code(u32 code)
{
    u32 h = code * 0x9E3779B1u;
    return (h ^ (h >> 16)) & FONT_CACHE_MASK;
}

static inline u32 font_hash_code_scale(u32 code, u32 scale_bits)
{
    u32 h = (code * 0x9E3779B1u) ^ (scale_bits * 0x85EBCA6Bu);
    return (h ^ (h >> 16)) & FONT_CACHE_MASK;
}
#endif

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

typedef struct {
    int     in_use;
    u32     type;
    float   scale_x;
    float   scale_y;
    float   effect_weight;
    float   effect_slant;
    u32     renderer;       /* bound renderer index, or 0xFFFFFFFF */
    /* Font data */
    u8*     font_data;      /* TTF file data (owned if loaded from file) */
    u32     font_data_size;
    int     font_data_owned;
#if FONT_HAS_STB
    stbtt_fontinfo stb_info;
    int     stb_valid;
    int     v_ascent;
    int     v_descent;
    int     v_line_gap;
    float   stb_scale;
    u32     stb_scale_bits;
    FontCache* cache;
#endif
} FontSlot;

typedef struct {
    int in_use;
} RendererSlot;

static int          s_font_initialized = 0;
static u32          s_open_mode = CELL_FONT_OPEN_MODE_DEFAULT;
static FontSlot     s_fonts[CELL_FONT_MAX_OPENED];
static RendererSlot s_renderers[CELL_FONT_MAX_RENDERERS];

/* ---------------------------------------------------------------------------
 * Helpers
 * -----------------------------------------------------------------------*/

static void font_release_slot(FontSlot* slot)
{
    if (slot->font_data_owned && slot->font_data)
        free(slot->font_data);
    slot->font_data = NULL;
    slot->font_data_owned = 0;
#if FONT_HAS_STB
    if (slot->cache) {
        free(slot->cache);
        slot->cache = NULL;
    }
    slot->stb_valid = 0;
#endif
    slot->in_use = 0;
}

static FontSlot* font_alloc_slot(void)
{
    for (int i = 0; i < CELL_FONT_MAX_OPENED; i++) {
        if (!s_fonts[i].in_use) {
            memset(&s_fonts[i], 0, sizeof(FontSlot));
            s_fonts[i].in_use = 1;
            s_fonts[i].scale_x = 1.0f;
            s_fonts[i].scale_y = 1.0f;
            s_fonts[i].renderer = 0xFFFFFFFF;
            return &s_fonts[i];
        }
    }
    return NULL;
}

#if FONT_HAS_STB
static void font_update_stb_scale(FontSlot* slot)
{
    if (!slot->stb_valid) {
        slot->stb_scale = 0.0f;
        slot->stb_scale_bits = 0u;
        return;
    }
    float s = stbtt_ScaleForPixelHeight(&slot->stb_info, slot->scale_y);
    slot->stb_scale = s;
    slot->stb_scale_bits = font_float_bits(s);
}

static void font_init_stb_metadata(FontSlot* slot)
{
    slot->stb_valid = 1;
    stbtt_GetFontVMetrics(&slot->stb_info, &slot->v_ascent, &slot->v_descent, &slot->v_line_gap);
    font_update_stb_scale(slot);
    slot->cache = (FontCache*)calloc(1, sizeof(FontCache));
    if (slot->cache) slot->cache->slab_gen = 1u;
}

static const FontGlyphEntry* font_lookup_glyph(FontSlot* slot, u32 code, FontGlyphEntry* scratch)
{
    FontCache* cache = slot->cache;
    if (FONT_LIKELY(cache != NULL)) {
        FontGlyphEntry* e = &cache->glyphs[font_hash_code(code)];
        if (FONT_LIKELY(e->valid && e->code == code))
            return e;
        int glyph = stbtt_FindGlyphIndex(&slot->stb_info, (int)code);
        int adv = 0, lsb = 0;
        if (FONT_LIKELY(glyph != 0))
            stbtt_GetGlyphHMetrics(&slot->stb_info, glyph, &adv, &lsb);
        e->code = code;
        e->glyph = glyph;
        e->advance_width = adv;
        e->left_side_bearing = lsb;
        e->valid = 1u;
        return e;
    }
    int glyph = stbtt_FindGlyphIndex(&slot->stb_info, (int)code);
    int adv = 0, lsb = 0;
    if (glyph != 0)
        stbtt_GetGlyphHMetrics(&slot->stb_info, glyph, &adv, &lsb);
    scratch->code = code;
    scratch->glyph = glyph;
    scratch->advance_width = adv;
    scratch->left_side_bearing = lsb;
    scratch->valid = 1u;
    return scratch;
}

static inline u64 font_zero_mask64(u64 x)
{
    u64 z = ~((((x & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x) |
             0x7F7F7F7F7F7F7F7FULL);
    return z | (z - (z >> 7));
}

static inline u32 font_zero_mask32(u32 x)
{
    u32 z = ~((((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x) | 0x7F7F7F7Fu);
    return z | (z - (z >> 7));
}

static inline void font_blit_row_1byte(u8* dst, const u8* src, int count)
{
    int col = 0;
#if FONT_HAS_AVX2
    const __m256i zero256 = _mm256_setzero_si256();
    for (; col + 64 <= count; col += 64) {
        __m256i s0 = _mm256_loadu_si256((const __m256i*)(src + col));
        __m256i s1 = _mm256_loadu_si256((const __m256i*)(src + col + 32));
        __m256i d0 = _mm256_loadu_si256((const __m256i*)(dst + col));
        __m256i d1 = _mm256_loadu_si256((const __m256i*)(dst + col + 32));
        __m256i z0 = _mm256_cmpeq_epi8(s0, zero256);
        __m256i z1 = _mm256_cmpeq_epi8(s1, zero256);
        _mm256_storeu_si256((__m256i*)(dst + col),
                            _mm256_blendv_epi8(s0, d0, z0));
        _mm256_storeu_si256((__m256i*)(dst + col + 32),
                            _mm256_blendv_epi8(s1, d1, z1));
    }
    if (col + 32 <= count) {
        __m256i s = _mm256_loadu_si256((const __m256i*)(src + col));
        __m256i is_zero = _mm256_cmpeq_epi8(s, zero256);
        __m256i d = _mm256_loadu_si256((const __m256i*)(dst + col));
        _mm256_storeu_si256((__m256i*)(dst + col),
                            _mm256_blendv_epi8(s, d, is_zero));
        col += 32;
    }
    if (col + 16 <= count) {
        const __m128i zero128 = _mm_setzero_si128();
        __m128i s = _mm_loadu_si128((const __m128i*)(src + col));
        __m128i is_zero = _mm_cmpeq_epi8(s, zero128);
        __m128i d = _mm_loadu_si128((const __m128i*)(dst + col));
        _mm_storeu_si128((__m128i*)(dst + col), _mm_blendv_epi8(s, d, is_zero));
        col += 16;
    }
#elif FONT_HAS_SSE4_1
    const __m128i zero128 = _mm_setzero_si128();
    for (; col + 64 <= count; col += 64) {
        __m128i s0 = _mm_loadu_si128((const __m128i*)(src + col));
        __m128i s1 = _mm_loadu_si128((const __m128i*)(src + col + 16));
        __m128i s2 = _mm_loadu_si128((const __m128i*)(src + col + 32));
        __m128i s3 = _mm_loadu_si128((const __m128i*)(src + col + 48));
        __m128i d0 = _mm_loadu_si128((const __m128i*)(dst + col));
        __m128i d1 = _mm_loadu_si128((const __m128i*)(dst + col + 16));
        __m128i d2 = _mm_loadu_si128((const __m128i*)(dst + col + 32));
        __m128i d3 = _mm_loadu_si128((const __m128i*)(dst + col + 48));
        __m128i z0 = _mm_cmpeq_epi8(s0, zero128);
        __m128i z1 = _mm_cmpeq_epi8(s1, zero128);
        __m128i z2 = _mm_cmpeq_epi8(s2, zero128);
        __m128i z3 = _mm_cmpeq_epi8(s3, zero128);
        _mm_storeu_si128((__m128i*)(dst + col),      _mm_blendv_epi8(s0, d0, z0));
        _mm_storeu_si128((__m128i*)(dst + col + 16), _mm_blendv_epi8(s1, d1, z1));
        _mm_storeu_si128((__m128i*)(dst + col + 32), _mm_blendv_epi8(s2, d2, z2));
        _mm_storeu_si128((__m128i*)(dst + col + 48), _mm_blendv_epi8(s3, d3, z3));
    }
    for (; col + 32 <= count; col += 32) {
        __m128i s0 = _mm_loadu_si128((const __m128i*)(src + col));
        __m128i s1 = _mm_loadu_si128((const __m128i*)(src + col + 16));
        __m128i d0 = _mm_loadu_si128((const __m128i*)(dst + col));
        __m128i d1 = _mm_loadu_si128((const __m128i*)(dst + col + 16));
        __m128i z0 = _mm_cmpeq_epi8(s0, zero128);
        __m128i z1 = _mm_cmpeq_epi8(s1, zero128);
        _mm_storeu_si128((__m128i*)(dst + col), _mm_blendv_epi8(s0, d0, z0));
        _mm_storeu_si128((__m128i*)(dst + col + 16), _mm_blendv_epi8(s1, d1, z1));
    }
    if (col + 16 <= count) {
        __m128i s = _mm_loadu_si128((const __m128i*)(src + col));
        __m128i is_zero = _mm_cmpeq_epi8(s, zero128);
        __m128i d = _mm_loadu_si128((const __m128i*)(dst + col));
        _mm_storeu_si128((__m128i*)(dst + col), _mm_blendv_epi8(s, d, is_zero));
        col += 16;
    }
#elif FONT_HAS_SSE2
    {
        const __m128i z = _mm_setzero_si128();
        for (; col + 64 <= count; col += 64) {
            __m128i s0 = _mm_loadu_si128((const __m128i*)(src + col));
            __m128i s1 = _mm_loadu_si128((const __m128i*)(src + col + 16));
            __m128i s2 = _mm_loadu_si128((const __m128i*)(src + col + 32));
            __m128i s3 = _mm_loadu_si128((const __m128i*)(src + col + 48));
            __m128i d0 = _mm_loadu_si128((const __m128i*)(dst + col));
            __m128i d1 = _mm_loadu_si128((const __m128i*)(dst + col + 16));
            __m128i d2 = _mm_loadu_si128((const __m128i*)(dst + col + 32));
            __m128i d3 = _mm_loadu_si128((const __m128i*)(dst + col + 48));
            __m128i m0 = _mm_cmpeq_epi8(s0, z);
            __m128i m1 = _mm_cmpeq_epi8(s1, z);
            __m128i m2 = _mm_cmpeq_epi8(s2, z);
            __m128i m3 = _mm_cmpeq_epi8(s3, z);
            _mm_storeu_si128((__m128i*)(dst + col),
                             _mm_or_si128(s0, _mm_and_si128(d0, m0)));
            _mm_storeu_si128((__m128i*)(dst + col + 16),
                             _mm_or_si128(s1, _mm_and_si128(d1, m1)));
            _mm_storeu_si128((__m128i*)(dst + col + 32),
                             _mm_or_si128(s2, _mm_and_si128(d2, m2)));
            _mm_storeu_si128((__m128i*)(dst + col + 48),
                             _mm_or_si128(s3, _mm_and_si128(d3, m3)));
        }
        for (; col + 32 <= count; col += 32) {
            __m128i s0 = _mm_loadu_si128((const __m128i*)(src + col));
            __m128i s1 = _mm_loadu_si128((const __m128i*)(src + col + 16));
            __m128i d0 = _mm_loadu_si128((const __m128i*)(dst + col));
            __m128i d1 = _mm_loadu_si128((const __m128i*)(dst + col + 16));
            __m128i m0 = _mm_cmpeq_epi8(s0, z);
            __m128i m1 = _mm_cmpeq_epi8(s1, z);
            _mm_storeu_si128((__m128i*)(dst + col),
                             _mm_or_si128(s0, _mm_and_si128(d0, m0)));
            _mm_storeu_si128((__m128i*)(dst + col + 16),
                             _mm_or_si128(s1, _mm_and_si128(d1, m1)));
        }
        if (col + 16 <= count) {
            __m128i s = _mm_loadu_si128((const __m128i*)(src + col));
            __m128i d = _mm_loadu_si128((const __m128i*)(dst + col));
            __m128i m = _mm_cmpeq_epi8(s, z);
            _mm_storeu_si128((__m128i*)(dst + col),
                             _mm_or_si128(s, _mm_and_si128(d, m)));
            col += 16;
        }
    }
#endif
#if FONT_HAS_NEON
    {
        const uint8x16_t zero = vdupq_n_u8(0u);
        for (; col + 64 <= count; col += 64) {
            uint8x16_t s0 = vld1q_u8(src + col);
            uint8x16_t s1 = vld1q_u8(src + col + 16);
            uint8x16_t s2 = vld1q_u8(src + col + 32);
            uint8x16_t s3 = vld1q_u8(src + col + 48);
            uint8x16_t d0 = vld1q_u8(dst + col);
            uint8x16_t d1 = vld1q_u8(dst + col + 16);
            uint8x16_t d2 = vld1q_u8(dst + col + 32);
            uint8x16_t d3 = vld1q_u8(dst + col + 48);
            vst1q_u8(dst + col,      vbslq_u8(vceqq_u8(s0, zero), d0, s0));
            vst1q_u8(dst + col + 16, vbslq_u8(vceqq_u8(s1, zero), d1, s1));
            vst1q_u8(dst + col + 32, vbslq_u8(vceqq_u8(s2, zero), d2, s2));
            vst1q_u8(dst + col + 48, vbslq_u8(vceqq_u8(s3, zero), d3, s3));
        }
        if (col + 32 <= count) {
            uint8x16_t s0 = vld1q_u8(src + col);
            uint8x16_t s1 = vld1q_u8(src + col + 16);
            uint8x16_t d0 = vld1q_u8(dst + col);
            uint8x16_t d1 = vld1q_u8(dst + col + 16);
            vst1q_u8(dst + col,      vbslq_u8(vceqq_u8(s0, zero), d0, s0));
            vst1q_u8(dst + col + 16, vbslq_u8(vceqq_u8(s1, zero), d1, s1));
            col += 32;
        }
        if (col + 16 <= count) {
            uint8x16_t s = vld1q_u8(src + col);
            uint8x16_t d = vld1q_u8(dst + col);
            vst1q_u8(dst + col, vbslq_u8(vceqq_u8(s, zero), d, s));
            col += 16;
        }
    }
#endif
    /*
     * Strictly branchless word-wide mask select.  The scalar tail covers
     * narrow glyphs and non-x86/non-NEON hosts without edge mispredictions.
     */
    for (; col + 8 <= count; col += 8) {
        u64 s, d;
        memcpy(&s, src + col, sizeof(s));
        memcpy(&d, dst + col, sizeof(d));
        d = s | (d & font_zero_mask64(s));
        memcpy(dst + col, &d, sizeof(d));
    }
    if (col + 4 <= count) {
        u32 s, d;
        memcpy(&s, src + col, sizeof(s));
        memcpy(&d, dst + col, sizeof(d));
        d = s | (d & font_zero_mask32(s));
        memcpy(dst + col, &d, sizeof(d));
        col += 4;
    }
    for (; col < count; col++) {
        u32 a = src[col];
        u32 keep = 0u - (u32)(a == 0u);
        dst[col] = (u8)(a | ((u32)dst[col] & keep));
    }
}

static inline void font_blend_pixel_4byte(u8* d, u8 a)
{
    u32 keep = 0u - (u32)(a == 0u);
    d[0] = (u8)(a | ((u32)d[0] & keep));
}

#if FONT_HAS_SSE2 && !FONT_HAS_SSE4_1
static inline void font_blit4_pixels_sse2(__m128i alpha, u8* dst,
                                          __m128i zero, __m128i hi_mask)
{
    __m128i d = _mm_loadu_si128((const __m128i*)dst);
    __m128i is_zero = _mm_cmpeq_epi32(alpha, zero);
    __m128i keep = _mm_or_si128(hi_mask, is_zero);
    __m128i res = _mm_or_si128(alpha, _mm_and_si128(d, keep));
    _mm_storeu_si128((__m128i*)dst, res);
}
#endif

#if FONT_HAS_SSE4_1
static inline void font_blit4_pixels_sse4_1(__m128i alpha, u8* dst,
                                             __m128i zero, __m128i hi_mask)
{
    __m128i d = _mm_loadu_si128((const __m128i*)dst);
    __m128i is_zero = _mm_cmpeq_epi32(alpha, zero);
    __m128i low = _mm_blendv_epi8(alpha, d, is_zero);
    __m128i res = _mm_blendv_epi8(low, d, hi_mask);
    _mm_storeu_si128((__m128i*)dst, res);
}
#endif

#if FONT_HAS_AVX2
static inline void font_blit8_pixels_avx2(__m256i alpha, u8* dst,
                                          __m256i zero, __m256i hi_mask)
{
    __m256i d = _mm256_loadu_si256((const __m256i*)dst);
    __m256i is_zero = _mm256_cmpeq_epi32(alpha, zero);
    __m256i low = _mm256_blendv_epi8(alpha, d, is_zero);
    __m256i res = _mm256_blendv_epi8(low, d, hi_mask);
    _mm256_storeu_si256((__m256i*)dst, res);
}
#endif

#if FONT_HAS_NEON
static inline void font_blit4_pixels_neon(uint32x4_t alpha, u8* dst,
                                          uint32x4_t zero, uint32x4_t hi_mask)
{
    uint32x4_t d = vreinterpretq_u32_u8(vld1q_u8(dst));
    uint32x4_t is_zero = vceqq_u32(alpha, zero);
    uint32x4_t keep = vorrq_u32(hi_mask, is_zero);
    uint32x4_t res = vorrq_u32(alpha, vandq_u32(d, keep));
    vst1q_u8(dst, vreinterpretq_u8_u32(res));
}
#endif

static inline void font_blit_row_4byte(u8* dst, const u8* src, int count)
{
    int col = 0;
#if FONT_HAS_AVX2
    const __m256i zero256 = _mm256_setzero_si256();
    const __m256i hi_mask256 = _mm256_set1_epi32((int)0xFFFFFF00u);
    for (; col + 32 <= count; col += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(src + col));
        __m128i a0 = _mm256_castsi256_si128(v);
        __m128i a1 = _mm256_extracti128_si256(v, 1);
        __m256i p0 = _mm256_cvtepu8_epi32(a0);
        __m256i p1 = _mm256_cvtepu8_epi32(_mm_srli_si128(a0, 8));
        __m256i p2 = _mm256_cvtepu8_epi32(a1);
        __m256i p3 = _mm256_cvtepu8_epi32(_mm_srli_si128(a1, 8));
        u8* d = dst + (size_t)col * 4u;
        font_blit8_pixels_avx2(p0, d,      zero256, hi_mask256);
        font_blit8_pixels_avx2(p1, d + 32, zero256, hi_mask256);
        font_blit8_pixels_avx2(p2, d + 64, zero256, hi_mask256);
        font_blit8_pixels_avx2(p3, d + 96, zero256, hi_mask256);
    }
    for (; col + 16 <= count; col += 16) {
        __m128i a = _mm_loadu_si128((const __m128i*)(src + col));
        __m256i p0 = _mm256_cvtepu8_epi32(a);
        __m256i p1 = _mm256_cvtepu8_epi32(_mm_srli_si128(a, 8));
        u8* d = dst + (size_t)col * 4u;
        font_blit8_pixels_avx2(p0, d,      zero256, hi_mask256);
        font_blit8_pixels_avx2(p1, d + 32, zero256, hi_mask256);
    }
    if (col + 8 <= count) {
        __m128i a = _mm_loadl_epi64((const __m128i*)(src + col));
        __m256i p0 = _mm256_cvtepu8_epi32(a);
        font_blit8_pixels_avx2(p0, dst + (size_t)col * 4u, zero256, hi_mask256);
        col += 8;
    }
    if (col + 4 <= count) {
        const __m128i zero = _mm_setzero_si128();
        const __m128i hi_mask = _mm_set1_epi32((int)0xFFFFFF00u);
        u32 av;
        memcpy(&av, src + col, sizeof(av));
        __m128i a = _mm_cvtsi32_si128((int)av);
        __m128i p = _mm_cvtepu8_epi32(a);
        font_blit4_pixels_sse4_1(p, dst + (size_t)col * 4u, zero, hi_mask);
        col += 4;
    }
#elif FONT_HAS_SSE4_1
    const __m128i zero = _mm_setzero_si128();
    const __m128i hi_mask = _mm_set1_epi32((int)0xFFFFFF00u);
    for (; col + 16 <= count; col += 16) {
        __m128i a = _mm_loadu_si128((const __m128i*)(src + col));
        __m128i p0 = _mm_cvtepu8_epi32(a);
        __m128i p1 = _mm_cvtepu8_epi32(_mm_srli_si128(a, 4));
        __m128i p2 = _mm_cvtepu8_epi32(_mm_srli_si128(a, 8));
        __m128i p3 = _mm_cvtepu8_epi32(_mm_srli_si128(a, 12));
        u8* d = dst + (size_t)col * 4u;
        font_blit4_pixels_sse4_1(p0, d,      zero, hi_mask);
        font_blit4_pixels_sse4_1(p1, d + 16, zero, hi_mask);
        font_blit4_pixels_sse4_1(p2, d + 32, zero, hi_mask);
        font_blit4_pixels_sse4_1(p3, d + 48, zero, hi_mask);
    }
    if (col + 8 <= count) {
        __m128i a = _mm_loadl_epi64((const __m128i*)(src + col));
        __m128i p0 = _mm_cvtepu8_epi32(a);
        __m128i p1 = _mm_cvtepu8_epi32(_mm_srli_si128(a, 4));
        u8* d = dst + (size_t)col * 4u;
        font_blit4_pixels_sse4_1(p0, d,      zero, hi_mask);
        font_blit4_pixels_sse4_1(p1, d + 16, zero, hi_mask);
        col += 8;
    }
    if (col + 4 <= count) {
        u32 av;
        memcpy(&av, src + col, sizeof(av));
        __m128i a = _mm_cvtsi32_si128((int)av);
        __m128i p = _mm_cvtepu8_epi32(a);
        font_blit4_pixels_sse4_1(p, dst + (size_t)col * 4u, zero, hi_mask);
        col += 4;
    }
#elif FONT_HAS_SSE2
    const __m128i zero = _mm_setzero_si128();
    const __m128i hi_mask = _mm_set1_epi32((int)0xFFFFFF00u);
    for (; col + 16 <= count; col += 16) {
        __m128i a = _mm_loadu_si128((const __m128i*)(src + col));
        __m128i lo = _mm_unpacklo_epi8(a, zero);
        __m128i hi = _mm_unpackhi_epi8(a, zero);
        __m128i p0 = _mm_unpacklo_epi16(lo, zero);
        __m128i p1 = _mm_unpackhi_epi16(lo, zero);
        __m128i p2 = _mm_unpacklo_epi16(hi, zero);
        __m128i p3 = _mm_unpackhi_epi16(hi, zero);
        u8* d = dst + (size_t)col * 4u;
        font_blit4_pixels_sse2(p0, d,      zero, hi_mask);
        font_blit4_pixels_sse2(p1, d + 16, zero, hi_mask);
        font_blit4_pixels_sse2(p2, d + 32, zero, hi_mask);
        font_blit4_pixels_sse2(p3, d + 48, zero, hi_mask);
    }
    if (col + 8 <= count) {
        __m128i a = _mm_loadl_epi64((const __m128i*)(src + col));
        __m128i w = _mm_unpacklo_epi8(a, zero);
        __m128i p0 = _mm_unpacklo_epi16(w, zero);
        __m128i p1 = _mm_unpackhi_epi16(w, zero);
        u8* d = dst + (size_t)col * 4u;
        font_blit4_pixels_sse2(p0, d,      zero, hi_mask);
        font_blit4_pixels_sse2(p1, d + 16, zero, hi_mask);
        col += 8;
    }
    if (col + 4 <= count) {
        u32 av;
        memcpy(&av, src + col, sizeof(av));
        __m128i a = _mm_cvtsi32_si128((int)av);
        __m128i w = _mm_unpacklo_epi8(a, zero);
        __m128i p = _mm_unpacklo_epi16(w, zero);
        font_blit4_pixels_sse2(p, dst + (size_t)col * 4u, zero, hi_mask);
        col += 4;
    }
#endif
#if FONT_HAS_NEON
    const uint32x4_t zero = vdupq_n_u32(0u);
    const uint32x4_t hi_mask = vdupq_n_u32(0xFFFFFF00u);
    for (; col + 16 <= count; col += 16) {
        uint8x16_t a = vld1q_u8(src + col);
        uint16x8_t lo16 = vmovl_u8(vget_low_u8(a));
        uint16x8_t hi16 = vmovl_u8(vget_high_u8(a));
        uint32x4_t p0 = vmovl_u16(vget_low_u16(lo16));
        uint32x4_t p1 = vmovl_u16(vget_high_u16(lo16));
        uint32x4_t p2 = vmovl_u16(vget_low_u16(hi16));
        uint32x4_t p3 = vmovl_u16(vget_high_u16(hi16));
        u8* d = dst + (size_t)col * 4u;
        font_blit4_pixels_neon(p0, d,      zero, hi_mask);
        font_blit4_pixels_neon(p1, d + 16, zero, hi_mask);
        font_blit4_pixels_neon(p2, d + 32, zero, hi_mask);
        font_blit4_pixels_neon(p3, d + 48, zero, hi_mask);
    }
    if (col + 8 <= count) {
        uint16x8_t w = vmovl_u8(vld1_u8(src + col));
        u8* d = dst + (size_t)col * 4u;
        font_blit4_pixels_neon(vmovl_u16(vget_low_u16(w)), d, zero, hi_mask);
        font_blit4_pixels_neon(vmovl_u16(vget_high_u16(w)), d + 16, zero, hi_mask);
        col += 8;
    }
    if (col + 4 <= count) {
        u32 av;
        memcpy(&av, src + col, sizeof(av));
        uint16x8_t w = vmovl_u8(vcreate_u8((uint64_t)av));
        font_blit4_pixels_neon(vmovl_u16(vget_low_u16(w)),
                               dst + (size_t)col * 4u, zero, hi_mask);
        col += 4;
    }
#endif
    for (; col + 4 <= count; col += 4) {
        u8* d = dst + (size_t)col * 4u;
        font_blend_pixel_4byte(d,      src[col]);
        font_blend_pixel_4byte(d + 4,  src[col + 1]);
        font_blend_pixel_4byte(d + 8,  src[col + 2]);
        font_blend_pixel_4byte(d + 12, src[col + 3]);
    }
    for (; col < count; col++)
        font_blend_pixel_4byte(dst + (size_t)col * 4u, src[col]);
}
#endif

/* ---------------------------------------------------------------------------
 * Guest struct marshalling
 * -----------------------------------------------------------------------*/
enum {
    FONT_O_HANDLE = 0,  FONT_O_TYPE = 4,  FONT_O_SCALEX = 8, FONT_O_SCALEY = 12,
    SURF_O_BUFFER = 0,  SURF_O_WIDTHBYTE = 4, SURF_O_PIXELSIZE = 8,
    SURF_O_WIDTH  = 12, SURF_O_HEIGHT = 16,
    IMG_O_BUFFER  = 0,  IMG_O_WIDTHBYTE = 4,  IMG_O_PIXELSIZE = 8,
    IMG_O_WIDTH   = 12, IMG_O_HEIGHT = 16,
    LAY_O_BASELINEY = 0, LAY_O_LINEHEIGHT = 4, LAY_O_EFFECTHEIGHT = 8
};

#define FONT_EA(p) ((u32)(uintptr_t)(p))

static FONT_ALWAYS_INLINE void font_store_be_word(u8* dst, u32 idx, u32 w)
{
    u32 raw = ps3_bswap32(w);
    memcpy(dst + (size_t)idx * 4u, &raw, 4u);
}

/* Cold helper: byte-swap a heap/stack word array (only the slow paths have
 * an addressable array to begin with). */
static FONT_ALWAYS_INLINE void font_store_words_be(u8* dst, const u32* words, u32 n)
{
    u32 i = 0;
#if FONT_HAS_AVX2
    const __m256i shuf = _mm256_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12,
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
    for (; i + 8u <= n; i += 8u) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(const void*)(words + i));
        _mm256_storeu_si256((__m256i*)(void*)(dst + (size_t)i * 4u),
                            _mm256_shuffle_epi8(v, shuf));
    }
#endif
#if FONT_HAS_SSE4_1
    const __m128i shuf128 = _mm_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
    for (; i + 4u <= n; i += 4u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(words + i));
        _mm_storeu_si128((__m128i*)(void*)(dst + (size_t)i * 4u),
                         _mm_shuffle_epi8(v, shuf128));
    }
#endif
#if FONT_HAS_NEON
    for (; i + 8u <= n; i += 8u) {
        uint8x16_t a = vreinterpretq_u8_u32(
            vld1q_u32((const uint32_t*)(const void*)(words + i)));
        uint8x16_t b = vreinterpretq_u8_u32(
            vld1q_u32((const uint32_t*)(const void*)(words + i + 4u)));
        vst1q_u8(dst + (size_t)i * 4u, vrev32q_u8(a));
        vst1q_u8(dst + (size_t)i * 4u + 16u, vrev32q_u8(b));
    }
    for (; i + 4u <= n; i += 4u) {
        uint8x16_t a = vreinterpretq_u8_u32(
            vld1q_u32((const uint32_t*)(const void*)(words + i)));
        vst1q_u8(dst + (size_t)i * 4u, vrev32q_u8(a));
    }
#endif
#if FONT_HAS_SSE2 && !FONT_HAS_SSE4_1
    for (; i + 4u <= n; i += 4u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(words + i));
        v = _mm_or_si128(_mm_slli_epi16(v, 8), _mm_srli_epi16(v, 8));
        v = _mm_shufflelo_epi16(v, 0xB1);
        v = _mm_shufflehi_epi16(v, 0xB1);
        _mm_storeu_si128((__m128i*)(void*)(dst + (size_t)i * 4u), v);
    }
#endif
    for (; i < n; i++) {
        u32 raw = ps3_bswap32(words[i]);
        memcpy(dst + (size_t)i * 4u, &raw, 4u);
    }
}

/* Cold path of the guest word store: WWATCH reports, the coherence-locked
 * reserved-line path (which needs a temporary BE buffer), and reservation
 * breaks.  Outlining it keeps the common store frame-free and lets callers
 * tail-call into it only when a diagnostic or coherence gate is active. */
static PPU_MEM_NOINLINE void font_store_words_slow(u32 ea, const u32* words, u32 chunk)
{
    size_t len = (size_t)chunk * 4u;
    if (g_ww_hi && ea < g_ww_hi && (u64)ea + (u64)len > g_ww_lo) {
        for (u32 i = 0; i < chunk; i++)
            PS3_WW_CHECK(ea + i * 4u, words[i], 4);
    }
    if (vm_block_reserved(ea, len)) {
        u8 be[32];
        font_store_words_be(be, words, chunk);
        vm_memcpy_to(ea, be, len);
    } else {
        font_store_words_be(vm_ptr8(ea), words, chunk);
    }
    if (g_resv_store_active > 0) {
        for (u32 i = 0; i < chunk; i++)
            ppu_resv_break_store(ea + i * 4u);
    }
}

/* Cold path of a scalar guest word store: materialise the 1..8 source words
 * on the stack (only here, out of line) and run the shared WWATCH/coherence/
 * reservation handler. */
static PPU_MEM_NOINLINE void font_store_words_slow_packed(
    u32 ea, u32 n, u64 p01, u64 p23, u64 p45, u64 p67)
{
    u32 words[8];
    words[0] = (u32)p01;
    words[1] = (u32)(p01 >> 32);
    words[2] = (u32)p23;
    words[3] = (u32)(p23 >> 32);
    words[4] = (u32)p45;
    words[5] = (u32)(p45 >> 32);
    words[6] = (u32)p67;
    words[7] = (u32)(p67 >> 32);
    font_store_words_slow(ea, words, n);
}

static FONT_ALWAYS_INLINE void font_store_be_packed(u8* dst, u32 n,
    u64 p01, u64 p23, u64 p45, u64 p67)
{
#if FONT_HAS_AVX2
    if (n >= 8u) {
        const __m256i shuf = _mm256_setr_epi8(
            3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12,
            3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
        __m256i v = _mm256_set_epi64x((long long)p67, (long long)p45,
                                      (long long)p23, (long long)p01);
        _mm256_storeu_si256((__m256i*)(void*)dst, _mm256_shuffle_epi8(v, shuf));
        return;
    }
#endif
#if FONT_HAS_SSE4_1 || FONT_HAS_SSE2 || FONT_HAS_NEON
    if (n >= 8u) {
#if FONT_HAS_SSE4_1
        const __m128i shuf = _mm_setr_epi8(
            3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
        __m128i a = _mm_set_epi64x((long long)p23, (long long)p01);
        __m128i b = _mm_set_epi64x((long long)p67, (long long)p45);
        _mm_storeu_si128((__m128i*)(void*)dst, _mm_shuffle_epi8(a, shuf));
        _mm_storeu_si128((__m128i*)(void*)(dst + 16), _mm_shuffle_epi8(b, shuf));
#elif FONT_HAS_SSE2
        __m128i a = _mm_set_epi64x((long long)p23, (long long)p01);
        __m128i b = _mm_set_epi64x((long long)p67, (long long)p45);
        a = _mm_or_si128(_mm_slli_epi16(a, 8), _mm_srli_epi16(a, 8));
        a = _mm_shufflelo_epi16(a, 0xB1);
        a = _mm_shufflehi_epi16(a, 0xB1);
        b = _mm_or_si128(_mm_slli_epi16(b, 8), _mm_srli_epi16(b, 8));
        b = _mm_shufflelo_epi16(b, 0xB1);
        b = _mm_shufflehi_epi16(b, 0xB1);
        _mm_storeu_si128((__m128i*)(void*)dst, a);
        _mm_storeu_si128((__m128i*)(void*)(dst + 16), b);
#else
        uint8x16_t a = vreinterpretq_u8_u32(
            vcombine_u32(vcreate_u32(p01), vcreate_u32(p23)));
        uint8x16_t b = vreinterpretq_u8_u32(
            vcombine_u32(vcreate_u32(p45), vcreate_u32(p67)));
        vst1q_u8(dst, vrev32q_u8(a));
        vst1q_u8(dst + 16, vrev32q_u8(b));
#endif
        return;
    }
    if (n >= 4u) {
#if FONT_HAS_SSE4_1
        const __m128i shuf = _mm_setr_epi8(
            3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
        __m128i a = _mm_set_epi64x((long long)p23, (long long)p01);
        _mm_storeu_si128((__m128i*)(void*)dst, _mm_shuffle_epi8(a, shuf));
#elif FONT_HAS_SSE2
        __m128i a = _mm_set_epi64x((long long)p23, (long long)p01);
        a = _mm_or_si128(_mm_slli_epi16(a, 8), _mm_srli_epi16(a, 8));
        a = _mm_shufflelo_epi16(a, 0xB1);
        a = _mm_shufflehi_epi16(a, 0xB1);
        _mm_storeu_si128((__m128i*)(void*)dst, a);
#else
        uint8x16_t a = vreinterpretq_u8_u32(
            vcombine_u32(vcreate_u32(p01), vcreate_u32(p23)));
        vst1q_u8(dst, vrev32q_u8(a));
#endif
        if (n == 4u) return;
        if (n > 4u) font_store_be_word(dst, 4u, (u32)p45);
        if (n > 5u) font_store_be_word(dst, 5u, (u32)(p45 >> 32));
        if (n > 6u) font_store_be_word(dst, 6u, (u32)p67);
        return;
    }
#endif
    if (n > 0u) font_store_be_word(dst, 0u, (u32)p01);
    if (n > 1u) font_store_be_word(dst, 1u, (u32)(p01 >> 32));
    if (n > 2u) font_store_be_word(dst, 2u, (u32)p23);
}

/* Out-of-line fixed-size guest store: shared gate + byte-swapping fast path.
 * Taking packed register pairs keeps all arguments in registers even for the
 * 7/8-word stores, so callers never need an addressable word array. */
static FONT_NOINLINE void font_store_words_packed(u32 ea, u32 n,
    u64 p01, u64 p23, u64 p45, u64 p67)
{
    if (!ea || !n) return;
    size_t len = (size_t)n * 4u;
    if (PPU_MEM_UNLIKELY((g_ww_hi && ea < g_ww_hi &&
                          (u64)ea + (u64)len > g_ww_lo) ||
                         g_resv_store_active > 0 ||
                         vm_block_reserved(ea, len))) {
        font_store_words_slow_packed(ea, n, p01, p23, p45, p67);
        return;
    }
    font_store_be_packed(vm_ptr8(ea), n, p01, p23, p45, p67);
}

static FONT_ALWAYS_INLINE void font_store_words2(u32 ea, u32 w0, u32 w1)
{
    font_store_words_packed(ea, 2u, (u64)w0 | ((u64)w1 << 32), 0u, 0u, 0u);
}

static FONT_ALWAYS_INLINE void font_store_words3(u32 ea,
    u32 w0, u32 w1, u32 w2)
{
    font_store_words_packed(ea, 3u, (u64)w0 | ((u64)w1 << 32),
                            (u64)w2, 0u, 0u);
}

static FONT_ALWAYS_INLINE void font_store_words4(u32 ea,
    u32 w0, u32 w1, u32 w2, u32 w3)
{
    font_store_words_packed(ea, 4u,
                            (u64)w0 | ((u64)w1 << 32),
                            (u64)w2 | ((u64)w3 << 32), 0u, 0u);
}

static FONT_ALWAYS_INLINE void font_store_words5(u32 ea,
    u32 w0, u32 w1, u32 w2, u32 w3, u32 w4)
{
    font_store_words_packed(ea, 5u,
                            (u64)w0 | ((u64)w1 << 32),
                            (u64)w2 | ((u64)w3 << 32),
                            (u64)w4, 0u);
}

/* Cold path of the metrics store: source words are only ever materialised
 * here, so the hot helper stores the host struct lanes directly. */
static PPU_MEM_NOINLINE void font_metrics_store_slow(
    u32 ea, const CellFontGlyphMetrics* h)
{
    u32 words[8];
    words[0] = font_float_bits(h->width);
    words[1] = font_float_bits(h->height);
    words[2] = font_float_bits(h->h_bearing_x);
    words[3] = font_float_bits(h->h_bearing_y);
    words[4] = font_float_bits(h->h_advance);
    words[5] = font_float_bits(h->v_bearing_x);
    words[6] = font_float_bits(h->v_bearing_y);
    words[7] = font_float_bits(h->v_advance);
    font_store_words_slow(ea, words, 8u);
}

/* CellFontGlyphMetrics is eight consecutive floats in guest order. */
static FONT_NOINLINE void font_metrics_store(CellFontGlyphMetrics* guest_ea,
                               const CellFontGlyphMetrics* h)
{
    u32 ea = FONT_EA(guest_ea);
    if (!ea) return;
    size_t len = 8u * 4u;
    if (PPU_MEM_UNLIKELY((g_ww_hi && ea < g_ww_hi &&
                          (u64)ea + (u64)len > g_ww_lo) ||
                         g_resv_store_active > 0 ||
                         vm_block_reserved(ea, len))) {
        font_metrics_store_slow(ea, h);
        return;
    }
    u8* dst = vm_ptr8(ea);
#if FONT_HAS_SSE4_1
    const __m128i shuf = _mm_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
    __m128i v0 = _mm_loadu_si128((const __m128i*)(const void*)h);
    __m128i v1 = _mm_loadu_si128((const __m128i*)(const void*)((const u8*)h + 16));
    _mm_storeu_si128((__m128i*)(void*)dst, _mm_shuffle_epi8(v0, shuf));
    _mm_storeu_si128((__m128i*)(void*)(dst + 16), _mm_shuffle_epi8(v1, shuf));
#elif FONT_HAS_SSE2
    __m128i v0 = _mm_loadu_si128((const __m128i*)(const void*)h);
    __m128i v1 = _mm_loadu_si128((const __m128i*)(const void*)((const u8*)h + 16));
    v0 = _mm_or_si128(_mm_slli_epi16(v0, 8), _mm_srli_epi16(v0, 8));
    v0 = _mm_shufflelo_epi16(v0, 0xB1);
    v0 = _mm_shufflehi_epi16(v0, 0xB1);
    v1 = _mm_or_si128(_mm_slli_epi16(v1, 8), _mm_srli_epi16(v1, 8));
    v1 = _mm_shufflelo_epi16(v1, 0xB1);
    v1 = _mm_shufflehi_epi16(v1, 0xB1);
    _mm_storeu_si128((__m128i*)(void*)dst, v0);
    _mm_storeu_si128((__m128i*)(void*)(dst + 16), v1);
#elif FONT_HAS_NEON
    uint8x16_t v0 = vld1q_u8((const u8*)h);
    uint8x16_t v1 = vld1q_u8((const u8*)h + 16);
    vst1q_u8(dst, vrev32q_u8(v0));
    vst1q_u8(dst + 16, vrev32q_u8(v1));
#else
    font_store_be_word(dst, 0u, font_float_bits(h->width));
    font_store_be_word(dst, 1u, font_float_bits(h->height));
    font_store_be_word(dst, 2u, font_float_bits(h->h_bearing_x));
    font_store_be_word(dst, 3u, font_float_bits(h->h_bearing_y));
    font_store_be_word(dst, 4u, font_float_bits(h->h_advance));
    font_store_be_word(dst, 5u, font_float_bits(h->v_bearing_x));
    font_store_be_word(dst, 6u, font_float_bits(h->v_bearing_y));
    font_store_be_word(dst, 7u, font_float_bits(h->v_advance));
#endif
}

static FONT_ALWAYS_INLINE void font_surface_load(CellFontRenderSurface* h,
                             const CellFontRenderSurface* guest_ea)
{
    u32 ea = FONT_EA(guest_ea);
    if (!ea) {
        h->buffer = NULL;
        h->widthByte = 0;
        h->pixelSizeByte = 0;
        h->width = 0;
        h->height = 0;
        return;
    }
    const u8* src = vm_ptr8(ea);
    u32 w0, w1, w2, w3, w4;
    memcpy(&w0, src, 4u);
    memcpy(&w1, src + 4u, 4u);
    memcpy(&w2, src + 8u, 4u);
    memcpy(&w3, src + 12u, 4u);
    memcpy(&w4, src + 16u, 4u);
    u32 buf = ps3_bswap32(w0);
    h->buffer        = buf ? (u8*)(vm_base + buf) : NULL;
    h->widthByte     = (s32)ps3_bswap32(w1);
    h->pixelSizeByte = (s32)ps3_bswap32(w2);
    h->width         = (s32)ps3_bswap32(w3);
    h->height        = (s32)ps3_bswap32(w4);
}

/* buffer is left as the title set it -- we render into the surface, never
 * hand back a buffer of our own. */
static void font_image_store(CellFontGlyphImage* guest_ea,
                             s32 widthByte, s32 pixelSizeByte, s32 w, s32 hgt)
{
    u32 ea = FONT_EA(guest_ea);
    if (!ea) return;
    font_store_words5(ea, 0u, (u32)widthByte, (u32)pixelSizeByte,
                      (u32)w, (u32)hgt);
}

static void font_store(CellFont* guest_ea, u32 handle, u32 type,
                       float sx, float sy)
{
    u32 ea = FONT_EA(guest_ea);
    if (!ea) return;
    font_store_words4(ea, handle, type, font_float_bits(sx), font_float_bits(sy));
}

static FontSlot* font_get_slot(CellFont* font)
{
    u32 ea = FONT_EA(font);
    if (!ea)
        return NULL;
    u32 handle = vm_read32(ea + FONT_O_HANDLE);
    if (handle >= CELL_FONT_MAX_OPENED)
        return NULL;
    FontSlot* slot = &s_fonts[handle];
    if (!slot->in_use)
        return NULL;
    return slot;
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

s32 cellFontInit(const CellFontConfig* config)
{
    (void)config;
    if (PPU_MEM_UNLIKELY(font_trace_on()))
        font_trace_init();

    if (s_font_initialized)
        return CELL_FONT_ERROR_ALREADY_INITIALIZED;

    memset(s_fonts, 0, sizeof(s_fonts));
    memset(s_renderers, 0, sizeof(s_renderers));
    s_font_initialized = 1;
    return CELL_OK;
}

s32 cellFontEnd(void)
{
    if (PPU_MEM_UNLIKELY(font_trace_on()))
        font_trace_end();

    if (!s_font_initialized)
        return CELL_FONT_ERROR_UNINITIALIZED;

    for (int i = 0; i < CELL_FONT_MAX_OPENED; i++) {
        if (s_fonts[i].in_use)
            font_release_slot(&s_fonts[i]);
    }

    s_font_initialized = 0;
    return CELL_OK;
}

s32 cellFontOpenFontFile(CellFont* font, const char* fontPath, u32 subNum, s32 uniqueId)
{
    (void)subNum;
    (void)uniqueId;
    fontPath = GUEST_PTR(fontPath, const char*);
    if (PPU_MEM_UNLIKELY(font_trace_on()))
        font_trace_open_file(fontPath);

    if (!s_font_initialized) return CELL_FONT_ERROR_UNINITIALIZED;
    if (!font || !fontPath)  return CELL_FONT_ERROR_INVALID_PARAMETER;

    FontSlot* slot = font_alloc_slot();
    if (!slot) return CELL_FONT_ERROR_ALLOCATION_FAILED;

    FILE* f = fopen(fontPath, "rb");
    if (!f) {
        slot->in_use = 0;
        font_log_open_failed(fontPath);
        return CELL_FONT_ERROR_OPEN_FAILED;
    }

    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (size < 0) {
        fclose(f);
        slot->in_use = 0;
        return CELL_FONT_ERROR_OPEN_FAILED;
    }

    slot->font_data = (u8*)malloc((size_t)size);
    if (!slot->font_data) {
        fclose(f);
        slot->in_use = 0;
        return CELL_FONT_ERROR_ALLOCATION_FAILED;
    }

    slot->font_data_size = (u32)fread(slot->font_data, 1, (size_t)size, f);
    slot->font_data_owned = 1;
    fclose(f);

#if FONT_HAS_STB
    if (stbtt_InitFont(&slot->stb_info, slot->font_data,
                       stbtt_GetFontOffsetForIndex(slot->font_data, 0))) {
        font_init_stb_metadata(slot);
    } else {
        font_log_stb_init_failed(fontPath);
        slot->stb_valid = 0;
    }
#endif

    font_store(font, (u32)(slot - s_fonts), 0, 1.0f, 1.0f);

    return CELL_OK;
}

s32 cellFontOpenFontMemory(CellFont* font, const void* data, u32 dataSize, u32 subNum, s32 uniqueId)
{
    (void)subNum;
    (void)uniqueId;
    if (PPU_MEM_UNLIKELY(font_trace_on()))
        font_trace_open_memory(dataSize);

    if (!s_font_initialized) return CELL_FONT_ERROR_UNINITIALIZED;
    if (!font || !data || dataSize == 0) return CELL_FONT_ERROR_INVALID_PARAMETER;

    FontSlot* slot = font_alloc_slot();
    if (!slot) return CELL_FONT_ERROR_ALLOCATION_FAILED;

    slot->font_data = GUEST_PTR(data, u8*); /* borrowed guest buffer */
    slot->font_data_size = dataSize;
    slot->font_data_owned = 0;

#if FONT_HAS_STB
    if (stbtt_InitFont(&slot->stb_info, slot->font_data,
                       stbtt_GetFontOffsetForIndex(slot->font_data, 0))) {
        font_init_stb_metadata(slot);
    } else {
        slot->stb_valid = 0;
    }
#endif

    font_store(font, (u32)(slot - s_fonts), 0, 1.0f, 1.0f);

    return CELL_OK;
}

s32 cellFontOpenFontset(CellFontLibrary lib, CellFontType* fontType, CellFont* font)
{
    (void)lib;
    u32 want_type = fontType ? vm_read32(FONT_EA(fontType)) : 0;
    if (PPU_MEM_UNLIKELY(font_trace_on()))
        font_trace_open_fontset(want_type);

    if (!s_font_initialized) return CELL_FONT_ERROR_UNINITIALIZED;
    if (!font) return CELL_FONT_ERROR_INVALID_PARAMETER;

    FontSlot* slot = font_alloc_slot();
    if (!slot) return CELL_FONT_ERROR_ALLOCATION_FAILED;

    slot->type = want_type;

    font_store(font, (u32)(slot - s_fonts), slot->type, 1.0f, 1.0f);

    return CELL_OK;
}

s32 cellFontCloseFont(CellFont* font)
{
    if (!s_font_initialized) return CELL_FONT_ERROR_UNINITIALIZED;

    FontSlot* slot = font_get_slot(font);
    if (!slot) return CELL_FONT_ERROR_INVALID_PARAMETER;

    font_release_slot(slot);
    return CELL_OK;
}

s32 cellFontSetFontOpenMode(u32 openMode)
{
    s_open_mode = openMode;
    return CELL_OK;
}

s32 cellFontCreateRenderer(CellFontLibrary lib, CellFontRenderer* renderer)
{
    (void)lib;
    if (!s_font_initialized) return CELL_FONT_ERROR_UNINITIALIZED;
    if (!renderer) return CELL_FONT_ERROR_INVALID_PARAMETER;

    for (u32 i = 0; i < CELL_FONT_MAX_RENDERERS; i++) {
        if (!s_renderers[i].in_use) {
            s_renderers[i].in_use = 1;
            vm_write32(FONT_EA(renderer), i);
            return CELL_OK;
        }
    }

    return CELL_FONT_ERROR_ALLOCATION_FAILED;
}

s32 cellFontDestroyRenderer(CellFontRenderer renderer)
{
    if (!s_font_initialized) return CELL_FONT_ERROR_UNINITIALIZED;
    if (renderer >= CELL_FONT_MAX_RENDERERS) return CELL_FONT_ERROR_INVALID_PARAMETER;

    s_renderers[renderer].in_use = 0;
    return CELL_OK;
}

s32 cellFontBindRenderer(CellFont* font, CellFontRenderer renderer)
{
    if (!s_font_initialized) return CELL_FONT_ERROR_UNINITIALIZED;

    FontSlot* slot = font_get_slot(font);
    if (!slot) return CELL_FONT_ERROR_INVALID_PARAMETER;
    if (renderer >= CELL_FONT_MAX_RENDERERS || !s_renderers[renderer].in_use)
        return CELL_FONT_ERROR_INVALID_PARAMETER;

    if (slot->renderer != 0xFFFFFFFF)
        return CELL_FONT_ERROR_RENDERER_ALREADY_BIND;

    slot->renderer = renderer;
    return CELL_OK;
}

s32 cellFontUnbindRenderer(CellFont* font)
{
    if (!s_font_initialized) return CELL_FONT_ERROR_UNINITIALIZED;

    FontSlot* slot = font_get_slot(font);
    if (!slot) return CELL_FONT_ERROR_INVALID_PARAMETER;

    slot->renderer = 0xFFFFFFFF;
    return CELL_OK;
}

s32 cellFontSetScalePixel(CellFont* font, float w, float h)
{
    if (!s_font_initialized) return CELL_FONT_ERROR_UNINITIALIZED;

    FontSlot* slot = font_get_slot(font);
    if (!slot) return CELL_FONT_ERROR_INVALID_PARAMETER;

    slot->scale_x = w;
    if (slot->scale_y != h) {
        slot->scale_y = h;
#if FONT_HAS_STB
        font_update_stb_scale(slot);
#endif
    }
    font_store_words2(FONT_EA(font) + FONT_O_SCALEX,
                      font_float_bits(w), font_float_bits(h));

    return CELL_OK;
}

s32 cellFontSetEffectWeight(CellFont* font, float weight)
{
    FontSlot* slot = font_get_slot(font);
    if (!slot) return CELL_FONT_ERROR_INVALID_PARAMETER;
    slot->effect_weight = weight;
    return CELL_OK;
}

s32 cellFontSetEffectSlant(CellFont* font, float slant)
{
    FontSlot* slot = font_get_slot(font);
    if (!slot) return CELL_FONT_ERROR_INVALID_PARAMETER;
    slot->effect_slant = slant;
    return CELL_OK;
}

s32 cellFontGetHorizontalLayout(CellFont* font, CellFontHorizontalLayout* layout)
{
    if (!s_font_initialized) return CELL_FONT_ERROR_UNINITIALIZED;
    if (!layout) return CELL_FONT_ERROR_INVALID_PARAMETER;

    FontSlot* slot = font_get_slot(font);
    if (!slot) return CELL_FONT_ERROR_INVALID_PARAMETER;

    float baseline_y, line_height, effect_height;
#if FONT_HAS_STB
    if (slot->stb_valid) {
        float scale = slot->stb_scale;
        baseline_y = (float)slot->v_ascent * scale;
        line_height = (float)(slot->v_ascent - slot->v_descent + slot->v_line_gap) * scale;
        effect_height = (float)(slot->v_ascent - slot->v_descent) * scale;
    } else
#endif
    {
        baseline_y = slot->scale_y * 0.8f;
        line_height = slot->scale_y * 1.2f;
        effect_height = slot->scale_y;
    }

    font_store_words3(FONT_EA(layout),
                      font_float_bits(baseline_y),
                      font_float_bits(line_height),
                      font_float_bits(effect_height));
    return CELL_OK;
}

/* Cold/uncached metrics path: glyph lookup, STB raster metrics and cache
 * fill.  Keeping it out of line leaves the cached lookup tiny and frame-free. */
static FONT_NOINLINE void font_metrics_for_slot_slow(
    FontSlot* slot, u32 code, CellFontGlyphMetrics* metrics, int* out_glyph)
{
    (void)code;
#if FONT_HAS_STB
    if (slot->stb_valid) {
        u32 scale_bits = slot->stb_scale_bits;
        FontCache* cache = slot->cache;
        FontMetricsEntry* me = NULL;
        if (cache != NULL) {
            me = &cache->metrics[font_hash_code_scale(code, scale_bits)];
            if (me->valid && me->code == code && me->scale_bits == scale_bits) {
                *metrics = me->metrics;
                if (PPU_MEM_UNLIKELY(me->glyph == 0))
                    metrics->h_advance = slot->scale_x * 0.5f;
                if (out_glyph) *out_glyph = me->glyph;
                return;
            }
        }

        FontGlyphEntry gscratch;
        const FontGlyphEntry* ge = font_lookup_glyph(slot, code, &gscratch);
        int glyph = ge->glyph;
        if (out_glyph) *out_glyph = glyph;

        metrics->width = 0.0f;
        metrics->height = 0.0f;
        metrics->h_bearing_x = 0.0f;
        metrics->h_bearing_y = 0.0f;
        metrics->v_bearing_x = 0.0f;
        metrics->v_bearing_y = 0.0f;
        metrics->v_advance = 0.0f;

        if (PPU_MEM_UNLIKELY(glyph == 0)) {
            metrics->h_advance = slot->scale_x * 0.5f;
        } else {
            float scale = slot->stb_scale;
            int x0, y0, x1, y1;
            stbtt_GetGlyphBitmapBox(&slot->stb_info, glyph, scale, scale, &x0, &y0, &x1, &y1);
            metrics->width       = (float)(x1 - x0);
            metrics->height      = (float)(y1 - y0);
            metrics->h_bearing_x = (float)ge->left_side_bearing * scale;
            metrics->h_bearing_y = (float)(-y0);
            metrics->h_advance   = (float)ge->advance_width * scale;
            metrics->v_advance   = metrics->height;
        }

        if (me) {
            me->code = code;
            me->scale_bits = scale_bits;
            me->glyph = glyph;
            me->metrics = *metrics;
            me->valid = 1u;
        }
        return;
    }
#endif
    if (out_glyph) *out_glyph = 0;
    metrics->width       = slot->scale_x * 0.6f;
    metrics->height      = slot->scale_y * 0.8f;
    metrics->h_bearing_x = 0.0f;
    metrics->h_bearing_y = slot->scale_y * 0.7f;
    metrics->h_advance   = slot->scale_x * 0.6f;
    metrics->v_bearing_x = 0.0f;
    metrics->v_bearing_y = 0.0f;
    metrics->v_advance   = slot->scale_y;
}

/* Resolves metrics for a glyph and optionally reports the glyph index.
 * Cache hits return a pointer straight into the cache entry so callers do
 * not copy the 32-byte struct twice; misses fill the caller's scratch. */
static FONT_NOINLINE const CellFontGlyphMetrics* font_metrics_get(
    FontSlot* slot, u32 code, CellFontGlyphMetrics* scratch, int* out_glyph)
{
#if FONT_HAS_STB
    if (FONT_LIKELY(slot->stb_valid)) {
        FontCache* cache = slot->cache;
        if (FONT_LIKELY(cache != NULL)) {
            u32 scale_bits = slot->stb_scale_bits;
            FontMetricsEntry* me =
                &cache->metrics[font_hash_code_scale(code, scale_bits)];
            /* Missing glyphs fall through to the slow path: their h_advance
             * depends on scale_x, which is not part of the cache key. */
            if (FONT_LIKELY(me->valid && me->code == code &&
                            me->scale_bits == scale_bits && me->glyph != 0)) {
                if (out_glyph) *out_glyph = me->glyph;
                return &me->metrics;
            }
        }
    }
#endif
    font_metrics_for_slot_slow(slot, code, scratch, out_glyph);
    return scratch;
}

/* Vertical metrics are the horizontal block with the bearing/advance pairs
 * swapped; build packed destination words directly to keep callers free of
 * an addressable stack struct. */
static FONT_NOINLINE void font_metrics_store_vertical(
    CellFontGlyphMetrics* guest_ea, const CellFontGlyphMetrics* h)
{
    u32 ea = FONT_EA(guest_ea);
    if (!ea) return;
    font_store_words_packed(ea, 8u,
        (u64)font_float_bits(h->width) |
            ((u64)font_float_bits(h->height) << 32),
        (u64)font_float_bits(h->v_bearing_x) |
            ((u64)font_float_bits(h->v_bearing_y) << 32),
        (u64)font_float_bits(h->v_advance) |
            ((u64)font_float_bits(h->h_bearing_x) << 32),
        (u64)font_float_bits(h->h_bearing_y) |
            ((u64)font_float_bits(h->h_advance) << 32));
}

static FONT_NOINLINE s32 font_metrics_get_guest_slow(
    FontSlot* slot, u32 code, CellFontGlyphMetrics* metrics, int vertical)
{
    CellFontGlyphMetrics scratch;
    const CellFontGlyphMetrics* h = font_metrics_get(slot, code, &scratch, NULL);
    if (vertical)
        font_metrics_store_vertical(metrics, h);
    else
        font_metrics_store(metrics, h);
    return CELL_OK;
}

s32 cellFontGetRenderCharGlyphMetrics(CellFont* font, u32 code,
                                       CellFontGlyphMetrics* metrics)
{
    if (!metrics) return CELL_FONT_ERROR_INVALID_PARAMETER;
    if (!s_font_initialized) return CELL_FONT_ERROR_UNINITIALIZED;
    FontSlot* slot = font_get_slot(font);
    if (!slot) return CELL_FONT_ERROR_INVALID_PARAMETER;
#if FONT_HAS_STB
    if (FONT_LIKELY(slot->stb_valid)) {
        FontCache* cache = slot->cache;
        if (FONT_LIKELY(cache != NULL)) {
            u32 scale_bits = slot->stb_scale_bits;
            FontMetricsEntry* me =
                &cache->metrics[font_hash_code_scale(code, scale_bits)];
            if (FONT_LIKELY(me->valid && me->code == code &&
                            me->scale_bits == scale_bits &&
                            me->glyph != 0)) {
                font_metrics_store(metrics, &me->metrics);
                return CELL_OK;
            }
        }
    }
#endif
    return font_metrics_get_guest_slow(slot, code, metrics, 0);
}

s32 cellFontGetRenderCharGlyphMetricsVertical(CellFont* font, u32 code,
                                               CellFontGlyphMetrics* metrics)
{
    if (!metrics) return CELL_FONT_ERROR_INVALID_PARAMETER;
    if (!s_font_initialized) return CELL_FONT_ERROR_UNINITIALIZED;
    FontSlot* slot = font_get_slot(font);
    if (!slot) return CELL_FONT_ERROR_INVALID_PARAMETER;
#if FONT_HAS_STB
    if (FONT_LIKELY(slot->stb_valid)) {
        FontCache* cache = slot->cache;
        if (FONT_LIKELY(cache != NULL)) {
            u32 scale_bits = slot->stb_scale_bits;
            FontMetricsEntry* me =
                &cache->metrics[font_hash_code_scale(code, scale_bits)];
            if (FONT_LIKELY(me->valid && me->code == code &&
                            me->scale_bits == scale_bits &&
                            me->glyph != 0)) {
                font_metrics_store_vertical(metrics, &me->metrics);
                return CELL_OK;
            }
        }
    }
#endif
    return font_metrics_get_guest_slow(slot, code, metrics, 1);
}

#if FONT_HAS_STB
/* Cold/miss bitmap resolution: cache fill, negative cache recording, overflow
 * fallback and owned rasters all live out of line so the glyph blit hot path
 * stays compact. */
static FONT_NOINLINE const u8* font_bitmap_resolve_slow(
    FontSlot* slot, u32 code, u32 scale_bits, int glyph,
    int* bw_io, int* bh_io, u8** owned_io)
{
    int bw = *bw_io;
    int bh = *bh_io;
    const u8* bitmap = NULL;
    u8* owned = NULL;
    FontCache* cache = slot->cache;

    if (cache != NULL) {
        u32 bidx = font_hash_code_scale(code, scale_bits);
        FontBitmapEntry* be = &cache->bitmaps[bidx];
        if (bw > 0 && bh > 0 && (u32)bw * (u32)bh <= FONT_BITMAP_MAX) {
            u32 need = (u32)bw * (u32)bh;
            if (cache->slab_used + need > FONT_BITMAP_SLAB) {
                cache->slab_used = 0u;
                cache->slab_gen++;
                if (cache->slab_gen == 0u) cache->slab_gen = 1u;
            }
            u32 off = cache->slab_used;
            u8* dst_bmp = cache->slab + off;
            float scale = slot->stb_scale;
            stbtt_MakeGlyphBitmap(&slot->stb_info, dst_bmp, bw, bh, bw,
                                  scale, scale, glyph);
            cache->slab_used = off + need;
            be->code = code;
            be->scale_bits = scale_bits;
            be->gen = cache->slab_gen;
            be->off = off;
            be->bw = bw;
            be->bh = bh;
            be->valid = 1u;
            bitmap = dst_bmp;
        } else if (bw <= 0 || bh <= 0) {
            be->code = code;
            be->scale_bits = scale_bits;
            be->gen = cache->slab_gen;
            be->off = 0u;
            be->bw = 0;
            be->bh = 0;
            be->valid = 1u;
            return NULL;
        }
    }

    if (!bitmap) {
        int bx, by;
        float scale = slot->stb_scale;
        owned = stbtt_GetGlyphBitmap(&slot->stb_info, scale, scale,
                                     glyph, &bw, &bh, &bx, &by);
        if (!owned) return NULL;
        bitmap = owned;
    }

    *bw_io = bw;
    *bh_io = bh;
    *owned_io = owned;
    return bitmap;
}
#endif

s32 cellFontRenderCharGlyphImage(CellFont* font, u32 code,
                                  CellFontRenderSurface* surface,
                                  float x, float y,
                                  CellFontGlyphMetrics* metrics,
                                  CellFontGlyphImage* image)
{
    (void)x;
    (void)y;
    if (!s_font_initialized) return CELL_FONT_ERROR_UNINITIALIZED;

    FontSlot* slot = font_get_slot(font);
    if (!slot) return CELL_FONT_ERROR_INVALID_PARAMETER;

    CellFontGlyphMetrics hm_scratch;
    int glyph = 0;
    const CellFontGlyphMetrics* hm =
        font_metrics_get(slot, code, &hm_scratch, &glyph);
    if (metrics) font_metrics_store(metrics, hm);

    CellFontRenderSurface hs;
    font_surface_load(&hs, surface);

#if FONT_HAS_STB
    if (slot->stb_valid && hs.buffer) {
        float scale = slot->stb_scale;
        if (glyph == 0 || scale == 0.0f) goto done;

        const u8* bitmap = NULL;
        u8* owned_bitmap = NULL;
        int bw = (int)hm->width;
        int bh = (int)hm->height;
        u32 scale_bits = slot->stb_scale_bits;
        FontCache* cache = slot->cache;

        if (FONT_LIKELY(cache != NULL)) {
            u32 bidx = font_hash_code_scale(code, scale_bits);
            FontBitmapEntry* be = &cache->bitmaps[bidx];
            if (FONT_LIKELY(be->valid && be->gen == cache->slab_gen &&
                               be->code == code && be->scale_bits == scale_bits)) {
                bw = be->bw;
                bh = be->bh;
                if (PPU_MEM_UNLIKELY(bw <= 0 || bh <= 0)) goto done;
                bitmap = cache->slab + be->off;
            }
        }

        if (!bitmap) {
            bitmap = font_bitmap_resolve_slow(slot, code, scale_bits, glyph,
                                              &bw, &bh, &owned_bitmap);
            if (!bitmap) goto done;
        }

        /* Hoist full X/Y clip bounds out of the inner blit loop. */
        int dx = (int)(x + hm->h_bearing_x);
        int dy = (int)(y - hm->h_bearing_y);
        int row0 = (dy < 0) ? -dy : 0;
        int row1 = (dy + bh > hs.height) ? (hs.height - dy) : bh;
        int col0 = (dx < 0) ? -dx : 0;
        int col1 = (dx + bw > hs.width) ? (hs.width - dx) : bw;

        if (row0 < row1 && col0 < col1) {
            int count = col1 - col0;
            const int dst_stride = hs.widthByte;
            const int ps = hs.pixelSizeByte;
            const u8* src_row = bitmap + row0 * bw + col0;
            u8* dst_row = hs.buffer + (dy + row0) * dst_stride + (dx + col0) * ps;
            if (ps == 1) {
                for (int row = row0; row < row1; row++) {
                    font_blit_row_1byte(dst_row, src_row, count);
                    src_row += bw;
                    dst_row += dst_stride;
                }
            } else if (ps == 4) {
                for (int row = row0; row < row1; row++) {
                    font_blit_row_4byte(dst_row, src_row, count);
                    src_row += bw;
                    dst_row += dst_stride;
                }
            } else {
                for (int row = row0; row < row1; row++) {
                    u8* d = dst_row;
                    for (int col = 0; col < count; col++) {
                        u32 a = src_row[col];
                        u32 keep = 0u - (u32)(a == 0u);
                        *d = (u8)(a | ((u32)*d & keep));
                        d += ps;
                    }
                    src_row += bw;
                    dst_row += dst_stride;
                }
            }
        }

        if (owned_bitmap) stbtt_FreeBitmap(owned_bitmap, NULL);

        if (image)
            font_image_store(image, bw, 1, bw, bh);

        return CELL_OK;
    }
done:
#endif
    if (image) {
        font_image_store(image, (s32)hm->width, 1,
                         (s32)hm->width, (s32)hm->height);
    }

    return CELL_OK;
}

s32 cellFontSetupRenderScalePixel(CellFont* font, float w, float h)
{
    return cellFontSetScalePixel(font, w, h);
}
