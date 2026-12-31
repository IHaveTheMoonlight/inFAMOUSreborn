/*
 * ps3recomp - cellFontFT HLE implementation
 *
 * FreeType-based font rendering. Uses the same fallback metrics strategy as
 * cellFont — if no real font data is loaded, returns reasonable default metrics.
 * Glyph rendering produces empty bitmaps (no real rasterization without FreeType).
 */

#include "cellFontFT.h"
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_read/vm_write: guest EA -> host */
#include <stdio.h>
#include <stdlib.h>   /* getenv -- cached one-time below */
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#  define FONTFT_ALWAYS_INLINE inline __attribute__((always_inline))
#  define FONTFT_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#  define FONTFT_ALWAYS_INLINE __forceinline
#  define FONTFT_NOINLINE __declspec(noinline)
#else
#  define FONTFT_ALWAYS_INLINE inline
#  define FONTFT_NOINLINE
#endif

#if defined(_M_X64) || defined(__x86_64__) || defined(__SSE2__) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#  define FONTFT_HAS_SSE2 1
#  include <emmintrin.h>
#else
#  define FONTFT_HAS_SSE2 0
#endif
#if (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX2__)
#  include <immintrin.h>
#  define FONTFT_HAS_AVX2 1
#else
#  define FONTFT_HAS_AVX2 0
#endif
#if (defined(_M_X64) || defined(__x86_64__)) && (defined(__AVX2__) || defined(__SSE4_1__))
#  include <immintrin.h>
#  define FONTFT_HAS_SSE4_1 1
#else
#  define FONTFT_HAS_SSE4_1 0
#endif
#if defined(_M_ARM64) || (defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__)))
#  if !defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#    define FONTFT_HAS_NEON 1
#    include <arm_neon.h>
#  endif
#endif
#ifndef FONTFT_HAS_NEON
#  define FONTFT_HAS_NEON 0
#endif

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables per-call logs.
 * The getenv probe is kept out of line so API entry points only pay one
 * relaxed load and a predicted-not-taken branch. */
static int s_fontft_verbose = -1;
static PPU_MEM_NOINLINE int fontft_trace_probe(void)
{
    const char* e = getenv("PS3_VERBOSE");
    int v = (e && e[0] && e[0] != '0') ? 1 : 0;
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&s_fontft_verbose, v, __ATOMIC_RELAXED);
#else
    s_fontft_verbose = v;
#endif
    return v;
}

static inline int fontft_trace_on(void)
{
#if defined(__GNUC__) || defined(__clang__)
    int v = __atomic_load_n(&s_fontft_verbose, __ATOMIC_RELAXED);
    if (PPU_MEM_UNLIKELY(v < 0))
        v = fontft_trace_probe();
    return v;
#else
    int v = s_fontft_verbose;
    if (PPU_MEM_UNLIKELY(v < 0))
        v = fontft_trace_probe();
    return v;
#endif
}

/* Cold trace helpers keep formatting/code size out of the hot frames. */
static PPU_MEM_NOINLINE void fontft_trace_init(void)
{
    printf("[cellFontFT] Init()\n");
}
static PPU_MEM_NOINLINE void fontft_trace_end(void)
{
    printf("[cellFontFT] End()\n");
}
static PPU_MEM_NOINLINE void fontft_trace_open_file(const char* path)
{
    printf("[cellFontFT] OpenFontFile(%s)\n", path ? path : "(null)");
}
static PPU_MEM_NOINLINE void fontft_trace_open_memory(u32 dataSize)
{
    printf("[cellFontFT] OpenFontMemory(size=%u)\n", dataSize);
}

/* ---------------------------------------------------------------------------
 * Guest struct access
 *
 * Same story as cellFont.c: these pointers are guest EAs, the fields are
 * big-endian, and CellFontFTGlyphImage leads with an 8-byte host pointer where
 * the guest has 4. Offsets are the guest ABI, spelled out so no host padding
 * can move them.
 * -----------------------------------------------------------------------*/
enum {
    FT_O_HANDLE = 0, FT_O_TYPE = 4, FT_O_SCALE = 8,
    FT_FONT_GUEST_SIZE = 28,          /* handle, type, scale, reserved[4] */
    FTIMG_O_BUFFER = 0, FTIMG_O_WIDTH = 4, FTIMG_O_HEIGHT = 8,
    FTIMG_O_PITCH  = 12, FTIMG_O_FORMAT = 16
};

#define FT_EA(p) ((u32)(uintptr_t)(p))

static inline u32 ft_float_bits(float v)
{
    u32 bits;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static FONTFT_ALWAYS_INLINE void ft_store_words_be(u8* dst, const u32* words, u32 n)
{
    u32 i = 0;
#if FONTFT_HAS_AVX2
    const __m256i shuf = _mm256_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12,
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
    for (; i + 8u <= n; i += 8u) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(const void*)(words + i));
        _mm256_storeu_si256((__m256i*)(void*)(dst + (size_t)i * 4u),
                            _mm256_shuffle_epi8(v, shuf));
    }
#endif
#if FONTFT_HAS_SSE4_1
    const __m128i shuf128 = _mm_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
    for (; i + 4u <= n; i += 4u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(words + i));
        _mm_storeu_si128((__m128i*)(void*)(dst + (size_t)i * 4u),
                         _mm_shuffle_epi8(v, shuf128));
    }
#endif
#if FONTFT_HAS_NEON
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
#if FONTFT_HAS_SSE2 && !FONTFT_HAS_SSE4_1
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

static FONTFT_ALWAYS_INLINE void ft_store_be_word(u8* dst, u32 idx, u32 w)
{
    u32 raw = ps3_bswap32(w);
    memcpy(dst + (size_t)idx * 4u, &raw, 4u);
}

static FONTFT_ALWAYS_INLINE void ft_store_be_packed(u8* dst, u32 n,
    u64 p01, u64 p23, u64 p45, u64 p67)
{
#if FONTFT_HAS_AVX2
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
#if FONTFT_HAS_SSE4_1 || FONTFT_HAS_SSE2 || FONTFT_HAS_NEON
    if (n >= 8u) {
#if FONTFT_HAS_SSE4_1
        const __m128i shuf = _mm_setr_epi8(
            3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
        __m128i a = _mm_set_epi64x((long long)p23, (long long)p01);
        __m128i b = _mm_set_epi64x((long long)p67, (long long)p45);
        _mm_storeu_si128((__m128i*)(void*)dst, _mm_shuffle_epi8(a, shuf));
        _mm_storeu_si128((__m128i*)(void*)(dst + 16), _mm_shuffle_epi8(b, shuf));
#elif FONTFT_HAS_SSE2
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
#if FONTFT_HAS_SSE4_1
        const __m128i shuf = _mm_setr_epi8(
            3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
        __m128i a = _mm_set_epi64x((long long)p23, (long long)p01);
        _mm_storeu_si128((__m128i*)(void*)dst, _mm_shuffle_epi8(a, shuf));
#elif FONTFT_HAS_SSE2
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
        if (n > 4u) ft_store_be_word(dst, 4u, (u32)p45);
        if (n > 5u) ft_store_be_word(dst, 5u, (u32)(p45 >> 32));
        if (n > 6u) ft_store_be_word(dst, 6u, (u32)p67);
        return;
    }
#endif
    if (n > 0u) ft_store_be_word(dst, 0u, (u32)p01);
    if (n > 1u) ft_store_be_word(dst, 1u, (u32)(p01 >> 32));
    if (n > 2u) ft_store_be_word(dst, 2u, (u32)p23);
}

/* Cold path of the guest word store: WWATCH reports, the coherence-locked
 * reserved-line path (which needs a temporary BE buffer), and reservation
 * breaks.  Outlining it keeps the common store frame-free and lets callers
 * tail-call into it only when a diagnostic or coherence gate is active. */
static PPU_MEM_NOINLINE void ft_store_words_slow(u32 ea, const u32* words, u32 chunk)
{
    size_t len = (size_t)chunk * 4u;
    if (g_ww_hi && ea < g_ww_hi && (u64)ea + (u64)len > g_ww_lo) {
        for (u32 i = 0; i < chunk; i++)
            PS3_WW_CHECK(ea + i * 4u, words[i], 4);
    }
    if (vm_block_reserved(ea, len)) {
        u8 be[32];
        ft_store_words_be(be, words, chunk);
        vm_memcpy_to(ea, be, len);
    } else {
        ft_store_words_be(vm_ptr8(ea), words, chunk);
    }
    if (g_resv_store_active > 0) {
        for (u32 i = 0; i < chunk; i++)
            ppu_resv_break_store(ea + i * 4u);
    }
}

static PPU_MEM_NOINLINE void ft_store_words_slow_packed(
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
    ft_store_words_slow(ea, words, n);
}

/* Out-of-line fixed-size guest store: shared gate + byte-swapping fast path.
 * Packed register pairs keep every argument in registers for 7/8-word stores,
 * so callers never materialise an addressable word array. */
static FONTFT_NOINLINE void ft_store_words_packed(u32 ea, u32 n,
    u64 p01, u64 p23, u64 p45, u64 p67)
{
    if (!ea || !n) return;
    size_t len = (size_t)n * 4u;
    if (PPU_MEM_UNLIKELY((g_ww_hi && ea < g_ww_hi &&
                          (u64)ea + (u64)len > g_ww_lo) ||
                         g_resv_store_active > 0 ||
                         vm_block_reserved(ea, len))) {
        ft_store_words_slow_packed(ea, n, p01, p23, p45, p67);
        return;
    }
    ft_store_be_packed(vm_ptr8(ea), n, p01, p23, p45, p67);
}

static FONTFT_ALWAYS_INLINE void ft_store_words4(u32 ea,
    u32 w0, u32 w1, u32 w2, u32 w3)
{
    ft_store_words_packed(ea, 4u,
                          (u64)w0 | ((u64)w1 << 32),
                          (u64)w2 | ((u64)w3 << 32), 0u, 0u);
}

static FONTFT_ALWAYS_INLINE void ft_store_words7(u32 ea,
    u32 w0, u32 w1, u32 w2, u32 w3, u32 w4, u32 w5, u32 w6)
{
    ft_store_words_packed(ea, 7u,
                          (u64)w0 | ((u64)w1 << 32),
                          (u64)w2 | ((u64)w3 << 32),
                          (u64)w4 | ((u64)w5 << 32),
                          (u64)w6);
}

static FONTFT_ALWAYS_INLINE void ft_store_words8(u32 ea,
    u32 w0, u32 w1, u32 w2, u32 w3,
    u32 w4, u32 w5, u32 w6, u32 w7)
{
    ft_store_words_packed(ea, 8u,
                          (u64)w0 | ((u64)w1 << 32),
                          (u64)w2 | ((u64)w3 << 32),
                          (u64)w4 | ((u64)w5 << 32),
                          (u64)w6 | ((u64)w7 << 32));
}

static u32 ft_handle(const CellFontFT* font)
{
    u32 ea = FT_EA(font);
    return ea ? vm_read32(ea + FT_O_HANDLE) : 0xFFFFFFFFu;
}

static void ft_font_store(CellFontFT* font, u32 handle, u32 type, float scale)
{
    u32 ea = FT_EA(font);
    if (!ea) return;
    ft_store_words7(ea, handle, type, ft_float_bits(scale), 0u, 0u, 0u, 0u);
}

static void ft_font_clear(CellFontFT* font)
{
    u32 ea = FT_EA(font);
    if (!ea) return;
    ft_store_words7(ea, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
}

/* Internal state */

#define MAX_FT_FONTS 16
#define FT_FONT_PATH_MAX 256

/* Keep the hot metadata compact; paths live in a separate cold table so
 * per-glyph slot lookups stay inside a few cache lines. */
typedef struct {
    int in_use;
    float size;
    /* We don't have actual FreeType, so we store enough to return metrics */
    int from_file;
} FTFontSlot;

static int s_initialized = 0;
static FTFontSlot s_fonts[MAX_FT_FONTS];
static char s_font_paths[MAX_FT_FONTS][FT_FONT_PATH_MAX];

/* API */

s32 cellFontFTInit(const CellFontFTConfig* config, CellFontFTLibrary* lib)
{
    (void)config;
    if (PPU_MEM_UNLIKELY(fontft_trace_on()))
        fontft_trace_init();

    if (s_initialized)
        return (s32)CELL_FONTFT_ERROR_ALREADY_INITIALIZED;

    /* Slot metadata is already zero: static init or cellFontFTEnd()'s clear. */
    s_initialized = 1;

    if (lib) vm_write32(FT_EA(lib), 1);
    return CELL_OK;
}

s32 cellFontFTEnd(CellFontFTLibrary lib)
{
    (void)lib;
    if (PPU_MEM_UNLIKELY(fontft_trace_on()))
        fontft_trace_end();

    memset(s_fonts, 0, sizeof(s_fonts));
    /* s_font_paths is write-only bookkeeping rewritten by OpenFontFile. */
    s_initialized = 0;
    return CELL_OK;
}

static int ft_alloc_slot(void)
{
    for (int i = 0; i < MAX_FT_FONTS; i++) {
        if (!s_fonts[i].in_use) return i;
    }
    return -1;
}



s32 cellFontFTOpenFontFile(CellFontFTLibrary lib, const char* path,
                           u32 index, CellFontFT* font)
{
    (void)lib; (void)index;
    path = GUEST_PTR(path, const char*);
    if (PPU_MEM_UNLIKELY(fontft_trace_on()))
        fontft_trace_open_file(path);

    if (!s_initialized) return (s32)CELL_FONTFT_ERROR_NOT_INITIALIZED;
    if (!path || !font) return (s32)CELL_FONTFT_ERROR_INVALID_ARGUMENT;

    int slot = ft_alloc_slot();
    if (slot < 0) return (s32)CELL_FONTFT_ERROR_OUT_OF_MEMORY;

    s_fonts[slot].in_use = 1;
    s_fonts[slot].size = 16.0f; /* default size */
    s_fonts[slot].from_file = 1;
    strncpy(s_font_paths[slot], path, sizeof(s_font_paths[slot]) - 1);
    s_font_paths[slot][sizeof(s_font_paths[slot]) - 1] = '\0';

    ft_font_store(font, (u32)slot, 1, 1.0f);

    return CELL_OK;
}

s32 cellFontFTOpenFontMemory(CellFontFTLibrary lib, const void* data,
                             u32 dataSize, u32 index, CellFontFT* font)
{
    (void)lib; (void)data; (void)dataSize; (void)index;
    if (PPU_MEM_UNLIKELY(fontft_trace_on()))
        fontft_trace_open_memory(dataSize);

    if (!s_initialized) return (s32)CELL_FONTFT_ERROR_NOT_INITIALIZED;
    if (!data || !font) return (s32)CELL_FONTFT_ERROR_INVALID_ARGUMENT;

    int slot = ft_alloc_slot();
    if (slot < 0) return (s32)CELL_FONTFT_ERROR_OUT_OF_MEMORY;

    s_fonts[slot].in_use = 1;
    s_fonts[slot].size = 16.0f;
    s_fonts[slot].from_file = 0;

    ft_font_store(font, (u32)slot, 2, 1.0f);

    return CELL_OK;
}

s32 cellFontFTCloseFont(CellFontFT* font)
{
    if (!font) return (s32)CELL_FONTFT_ERROR_INVALID_ARGUMENT;
    if (!s_initialized) return (s32)CELL_FONTFT_ERROR_NOT_INITIALIZED;

    u32 h = ft_handle(font);
    if (h >= MAX_FT_FONTS || !s_fonts[h].in_use)
        return (s32)CELL_FONTFT_ERROR_INVALID_ARGUMENT;

    s_fonts[h].in_use = 0;
    ft_font_clear(font);
    return CELL_OK;
}

s32 cellFontFTSetFontSize(CellFontFT* font, float size)
{
    if (!font) return (s32)CELL_FONTFT_ERROR_INVALID_ARGUMENT;
    if (!s_initialized) return (s32)CELL_FONTFT_ERROR_NOT_INITIALIZED;

    u32 h = ft_handle(font);
    if (h >= MAX_FT_FONTS || !s_fonts[h].in_use)
        return (s32)CELL_FONTFT_ERROR_INVALID_ARGUMENT;

    s_fonts[h].size = size;
    vm_write_f32(FT_EA(font) + FT_O_SCALE, size / 16.0f);
    return CELL_OK;
}

s32 cellFontFTGetFontMetrics(const CellFontFT* font, CellFontFTFontMetrics* metrics)
{
    if (!font || !metrics) return (s32)CELL_FONTFT_ERROR_INVALID_ARGUMENT;
    if (!s_initialized) return (s32)CELL_FONTFT_ERROR_NOT_INITIALIZED;

    u32 h = ft_handle(font);
    if (h >= MAX_FT_FONTS || !s_fonts[h].in_use)
        return (s32)CELL_FONTFT_ERROR_INVALID_ARGUMENT;

    float size = s_fonts[h].size;

    /* Fallback metrics based on typical proportions */
    ft_store_words4(FT_EA(metrics),
                    ft_float_bits(size * 0.8f),   /* ascender   */
                    ft_float_bits(size * -0.2f),  /* descender  */
                    ft_float_bits(size * 1.2f),   /* lineHeight */
                    ft_float_bits(size * 0.6f));  /* maxAdvance */

    return CELL_OK;
}

s32 cellFontFTGetGlyphMetrics(const CellFontFT* font, u32 charCode,
                              CellFontFTGlyphMetrics* metrics)
{
    if (!font || !metrics) return (s32)CELL_FONTFT_ERROR_INVALID_ARGUMENT;
    if (!s_initialized) return (s32)CELL_FONTFT_ERROR_NOT_INITIALIZED;

    u32 h = ft_handle(font);
    if (h >= MAX_FT_FONTS || !s_fonts[h].in_use)
        return (s32)CELL_FONTFT_ERROR_INVALID_ARGUMENT;

    (void)charCode;
    float size = s_fonts[h].size;

    /* Fallback glyph metrics */
    const float height = size * 0.8f;
    ft_store_words8(FT_EA(metrics),
                    ft_float_bits(size * 0.5f),    /* width     */
                    ft_float_bits(height),         /* height    */
                    0u,                            /* hBearingX */
                    ft_float_bits(height),         /* hBearingY */
                    ft_float_bits(size * 0.6f),    /* hAdvance  */
                    ft_float_bits(size * -0.25f),  /* vBearingX */
                    ft_float_bits(size * 0.1f),    /* vBearingY */
                    ft_float_bits(size * 1.2f));   /* vAdvance  */

    return CELL_OK;
}

s32 cellFontFTRenderGlyph(const CellFontFT* font, u32 charCode,
                          CellFontFTGlyphImage* image)
{
    if (!font || !image) return (s32)CELL_FONTFT_ERROR_INVALID_ARGUMENT;
    if (!s_initialized) return (s32)CELL_FONTFT_ERROR_NOT_INITIALIZED;

    u32 h = ft_handle(font);
    if (h >= MAX_FT_FONTS || !s_fonts[h].in_use)
        return (s32)CELL_FONTFT_ERROR_INVALID_ARGUMENT;

    (void)charCode;
    float size = s_fonts[h].size;

    /* Produce an empty glyph bitmap (no real rasterization without FreeType) */
    u32 w = (u32)(size * 0.5f);
    u32 hh = (u32)(size * 0.8f);
    if (w < 1) w = 1;
    if (hh < 1) hh = 1;

    u32 img_ea = FT_EA(image);
    /* width, height, pitch, 8-bit alpha */
    ft_store_words4(img_ea + FTIMG_O_WIDTH, w, hh, w, 0u);

    /* If caller provided a buffer, zero it */
    u32 buf_ea = vm_read32(img_ea + FTIMG_O_BUFFER);
    if (buf_ea) {
        vm_memset(buf_ea, 0, (size_t)w * (size_t)hh);
    }

    return CELL_OK;
}

s32 cellFontFTGetCharGlyphCode(const CellFontFT* font, u32 charCode, u32* glyphCode)
{
    (void)font;
    if (!glyphCode) return (s32)CELL_FONTFT_ERROR_INVALID_ARGUMENT;
    /* Direct mapping: char code = glyph code (no cmap lookup without FreeType) */
    vm_write32(FT_EA(glyphCode), charCode);
    return CELL_OK;
}

s32 cellFontFTGetKerning(const CellFontFT* font, u32 leftChar, u32 rightChar,
                         float* kernX, float* kernY)
{
    (void)font; (void)leftChar; (void)rightChar;
    /* No kerning data without FreeType */
    if (kernX) vm_write_f32(FT_EA(kernX), 0.0f);
    if (kernY) vm_write_f32(FT_EA(kernY), 0.0f);
    return CELL_OK;
}
