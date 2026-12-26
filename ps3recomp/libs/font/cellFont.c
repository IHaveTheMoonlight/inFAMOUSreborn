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

#if (defined(_M_X64) || defined(__x86_64__)) && (defined(__AVX2__) || defined(__SSE4_1__))
  #include <immintrin.h>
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

static inline u32 font_float_bits(float v)
{
    u32 bits;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static inline u32 font_hash_code(u32 code)
{
    return (code ^ (code >> 8)) & FONT_CACHE_MASK;
}

static inline u32 font_hash_code_scale(u32 code, u32 scale_bits)
{
    return (code ^ (scale_bits * 0x9E3779B1u)) & FONT_CACHE_MASK;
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
    if (cache) {
        FontGlyphEntry* e = &cache->glyphs[font_hash_code(code)];
        if (e->valid && e->code == code) return e;
        int glyph = stbtt_FindGlyphIndex(&slot->stb_info, (int)code);
        int adv = 0, lsb = 0;
        if (glyph != 0)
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

static inline void font_blit_row_1byte(u8* dst, const u8* src, int count)
{
    int col = 0;
#if (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX2__)
    const __m256i zero256 = _mm256_setzero_si256();
    for (; col + 32 <= count; col += 32) {
        __m256i s = _mm256_loadu_si256((const __m256i*)(src + col));
        __m256i is_zero = _mm256_cmpeq_epi8(s, zero256);
        __m256i d = _mm256_loadu_si256((const __m256i*)(dst + col));
        _mm256_storeu_si256((__m256i*)(dst + col), _mm256_blendv_epi8(s, d, is_zero));
    }
#endif
#if (defined(_M_X64) || defined(__x86_64__)) && (defined(__AVX2__) || defined(__SSE4_1__))
    const __m128i zero128 = _mm_setzero_si128();
    for (; col + 16 <= count; col += 16) {
        __m128i s = _mm_loadu_si128((const __m128i*)(src + col));
        __m128i is_zero = _mm_cmpeq_epi8(s, zero128);
        __m128i d = _mm_loadu_si128((const __m128i*)(dst + col));
        _mm_storeu_si128((__m128i*)(dst + col), _mm_blendv_epi8(s, d, is_zero));
    }
#endif
    /* Strictly branchless mask select avoids anti-aliased edge mispredictions on Zen 2. */
    for (; col < count; col++) {
        u32 a = src[col];
        u32 keep = 0u - (u32)(a == 0u);
        dst[col] = (u8)(a | ((u32)dst[col] & keep));
    }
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

/* CellFontGlyphMetrics is eight consecutive floats in guest order. */
static void font_metrics_store(CellFontGlyphMetrics* guest_ea,
                               const CellFontGlyphMetrics* h)
{
    u32 ea = FONT_EA(guest_ea);
    if (!ea) return;
    vm_write_f32(ea +  0, h->width);
    vm_write_f32(ea +  4, h->height);
    vm_write_f32(ea +  8, h->h_bearing_x);
    vm_write_f32(ea + 12, h->h_bearing_y);
    vm_write_f32(ea + 16, h->h_advance);
    vm_write_f32(ea + 20, h->v_bearing_x);
    vm_write_f32(ea + 24, h->v_bearing_y);
    vm_write_f32(ea + 28, h->v_advance);
}

static void font_surface_load(CellFontRenderSurface* h,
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
    u32 buf = vm_read32(ea + SURF_O_BUFFER);
    h->buffer        = buf ? (u8*)(vm_base + buf) : NULL;
    h->widthByte     = (s32)vm_read32(ea + SURF_O_WIDTHBYTE);
    h->pixelSizeByte = (s32)vm_read32(ea + SURF_O_PIXELSIZE);
    h->width         = (s32)vm_read32(ea + SURF_O_WIDTH);
    h->height        = (s32)vm_read32(ea + SURF_O_HEIGHT);
}

/* buffer is left as the title set it -- we render into the surface, never
 * hand back a buffer of our own. */
static void font_image_store(CellFontGlyphImage* guest_ea,
                             s32 widthByte, s32 pixelSizeByte, s32 w, s32 hgt)
{
    u32 ea = FONT_EA(guest_ea);
    if (!ea) return;
    vm_write32(ea + IMG_O_BUFFER,    0);
    vm_write32(ea + IMG_O_WIDTHBYTE, (u32)widthByte);
    vm_write32(ea + IMG_O_PIXELSIZE, (u32)pixelSizeByte);
    vm_write32(ea + IMG_O_WIDTH,     (u32)w);
    vm_write32(ea + IMG_O_HEIGHT,    (u32)hgt);
}

static void font_store(CellFont* guest_ea, u32 handle, u32 type,
                       float sx, float sy)
{
    u32 ea = FONT_EA(guest_ea);
    if (!ea) return;
    vm_write32(ea + FONT_O_HANDLE, handle);
    vm_write32(ea + FONT_O_TYPE,   type);
    vm_write_f32(ea + FONT_O_SCALEX, sx);
    vm_write_f32(ea + FONT_O_SCALEY, sy);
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
    printf("[cellFont] Init()\n");

    if (s_font_initialized)
        return CELL_FONT_ERROR_ALREADY_INITIALIZED;

    memset(s_fonts, 0, sizeof(s_fonts));
    memset(s_renderers, 0, sizeof(s_renderers));
    s_font_initialized = 1;
    return CELL_OK;
}

s32 cellFontEnd(void)
{
    printf("[cellFont] End()\n");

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
    printf("[cellFont] OpenFontFile(%s)\n", fontPath ? fontPath : "(null)");

    if (!s_font_initialized) return CELL_FONT_ERROR_UNINITIALIZED;
    if (!font || !fontPath)  return CELL_FONT_ERROR_INVALID_PARAMETER;

    FontSlot* slot = font_alloc_slot();
    if (!slot) return CELL_FONT_ERROR_ALLOCATION_FAILED;

    FILE* f = fopen(fontPath, "rb");
    if (!f) {
        slot->in_use = 0;
        printf("[cellFont] Cannot open font file: %s\n", fontPath);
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
        printf("[cellFont] stbtt_InitFont failed for: %s\n", fontPath);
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
    printf("[cellFont] OpenFontMemory(size=%u)\n", dataSize);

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
    printf("[cellFont] OpenFontset(type=0x%X)\n", want_type);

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
    vm_write_f32(FONT_EA(font) + FONT_O_SCALEX, w);
    vm_write_f32(FONT_EA(font) + FONT_O_SCALEY, h);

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

#if FONT_HAS_STB
    if (slot->stb_valid) {
        float scale = slot->stb_scale;
        vm_write_f32(FONT_EA(layout) + LAY_O_BASELINEY, (float)slot->v_ascent * scale);
        vm_write_f32(FONT_EA(layout) + LAY_O_LINEHEIGHT,
                     (float)(slot->v_ascent - slot->v_descent + slot->v_line_gap) * scale);
        vm_write_f32(FONT_EA(layout) + LAY_O_EFFECTHEIGHT,
                     (float)(slot->v_ascent - slot->v_descent) * scale);
        return CELL_OK;
    }
#endif

    vm_write_f32(FONT_EA(layout) + LAY_O_BASELINEY,    slot->scale_y * 0.8f);
    vm_write_f32(FONT_EA(layout) + LAY_O_LINEHEIGHT,   slot->scale_y * 1.2f);
    vm_write_f32(FONT_EA(layout) + LAY_O_EFFECTHEIGHT, slot->scale_y);
    return CELL_OK;
}

/* Fills a HOST metrics struct (and optionally returns the resolved glyph index). */
static void font_metrics_for_slot(FontSlot* slot, u32 code,
                                  CellFontGlyphMetrics* metrics, int* out_glyph)
{
#if FONT_HAS_STB
    if (slot->stb_valid) {
        u32 scale_bits = slot->stb_scale_bits;
        FontCache* cache = slot->cache;
        if (cache) {
            FontMetricsEntry* me = &cache->metrics[font_hash_code_scale(code, scale_bits)];
            if (me->valid && me->code == code && me->scale_bits == scale_bits) {
                if (me->glyph == 0) {
                    metrics->width = 0.0f;
                    metrics->height = 0.0f;
                    metrics->h_bearing_x = 0.0f;
                    metrics->h_bearing_y = 0.0f;
                    metrics->h_advance = slot->scale_x * 0.5f;
                    metrics->v_bearing_x = 0.0f;
                    metrics->v_bearing_y = 0.0f;
                    metrics->v_advance = 0.0f;
                } else {
                    *metrics = me->metrics;
                }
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

        if (glyph == 0) {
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

        if (cache) {
            FontMetricsEntry* me = &cache->metrics[font_hash_code_scale(code, scale_bits)];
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

s32 cellFontGetRenderCharGlyphMetrics(CellFont* font, u32 code,
                                       CellFontGlyphMetrics* metrics)
{
    if (!metrics) return CELL_FONT_ERROR_INVALID_PARAMETER;
    if (!s_font_initialized) return CELL_FONT_ERROR_UNINITIALIZED;
    FontSlot* slot = font_get_slot(font);
    if (!slot) return CELL_FONT_ERROR_INVALID_PARAMETER;
    CellFontGlyphMetrics h;
    font_metrics_for_slot(slot, code, &h, NULL);
    font_metrics_store(metrics, &h);
    return CELL_OK;
}

s32 cellFontGetRenderCharGlyphMetricsVertical(CellFont* font, u32 code,
                                               CellFontGlyphMetrics* metrics)
{
    if (!metrics) return CELL_FONT_ERROR_INVALID_PARAMETER;
    if (!s_font_initialized) return CELL_FONT_ERROR_UNINITIALIZED;
    FontSlot* slot = font_get_slot(font);
    if (!slot) return CELL_FONT_ERROR_INVALID_PARAMETER;

    CellFontGlyphMetrics h;
    font_metrics_for_slot(slot, code, &h, NULL);

    float tmp;
    tmp = h.h_bearing_x; h.h_bearing_x = h.v_bearing_x; h.v_bearing_x = tmp;
    tmp = h.h_bearing_y; h.h_bearing_y = h.v_bearing_y; h.v_bearing_y = tmp;
    tmp = h.h_advance;   h.h_advance   = h.v_advance;   h.v_advance   = tmp;

    font_metrics_store(metrics, &h);
    return CELL_OK;
}

s32 cellFontRenderCharGlyphImage(CellFont* font, u32 code,
                                  CellFontRenderSurface* surface,
                                  float x, float y,
                                  CellFontGlyphMetrics* metrics,
                                  CellFontGlyphImage* image)
{
    if (!s_font_initialized) return CELL_FONT_ERROR_UNINITIALIZED;

    FontSlot* slot = font_get_slot(font);
    if (!slot) return CELL_FONT_ERROR_INVALID_PARAMETER;

    CellFontGlyphMetrics hm;
    int glyph = 0;
    font_metrics_for_slot(slot, code, &hm, &glyph);
    if (metrics) font_metrics_store(metrics, &hm);

    CellFontRenderSurface hs;
    font_surface_load(&hs, surface);

#if FONT_HAS_STB
    if (slot->stb_valid && hs.buffer) {
        float scale = slot->stb_scale;
        if (glyph == 0 || scale == 0.0f) goto done;

        const u8* bitmap = NULL;
        u8* owned_bitmap = NULL;
        int bw = (int)hm.width;
        int bh = (int)hm.height;
        u32 scale_bits = slot->stb_scale_bits;
        FontCache* cache = slot->cache;

        if (cache) {
            u32 bidx = font_hash_code_scale(code, scale_bits);
            FontBitmapEntry* be = &cache->bitmaps[bidx];
            if (be->valid && be->gen == cache->slab_gen &&
                be->code == code && be->scale_bits == scale_bits) {
                bw = be->bw;
                bh = be->bh;
                if (bw <= 0 || bh <= 0) goto done;
                bitmap = cache->slab + be->off;
            } else if (bw > 0 && bh > 0 && (u32)bw * (u32)bh <= FONT_BITMAP_MAX) {
                u32 need = (u32)bw * (u32)bh;
                if (cache->slab_used + need > FONT_BITMAP_SLAB) {
                    cache->slab_used = 0u;
                    cache->slab_gen++;
                    if (cache->slab_gen == 0u) cache->slab_gen = 1u;
                }
                u32 off = cache->slab_used;
                u8* dst_bmp = cache->slab + off;
                stbtt_MakeGlyphBitmap(&slot->stb_info, dst_bmp, bw, bh, bw, scale, scale, glyph);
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
                goto done;
            }
        }

        if (!bitmap) {
            int bx, by;
            owned_bitmap = stbtt_GetGlyphBitmap(&slot->stb_info, scale, scale,
                                                glyph, &bw, &bh, &bx, &by);
            if (!owned_bitmap) goto done;
            bitmap = owned_bitmap;
        }

        /* Hoist full X/Y clip bounds out of the inner blit loop. */
        int dx = (int)(x + hm.h_bearing_x);
        int dy = (int)(y - hm.h_bearing_y);
        int row0 = (dy < 0) ? -dy : 0;
        int row1 = (dy + bh > hs.height) ? (hs.height - dy) : bh;
        int col0 = (dx < 0) ? -dx : 0;
        int col1 = (dx + bw > hs.width) ? (hs.width - dx) : bw;

        if (row0 < row1 && col0 < col1) {
            int count = col1 - col0;
            const u8* src_row = bitmap + row0 * bw + col0;
            u8* dst_row = hs.buffer + (dy + row0) * hs.widthByte + (dx + col0) * hs.pixelSizeByte;
            if (hs.pixelSizeByte == 1) {
                for (int row = row0; row < row1; row++) {
                    font_blit_row_1byte(dst_row, src_row, count);
                    src_row += bw;
                    dst_row += hs.widthByte;
                }
            } else {
                const int ps = hs.pixelSizeByte;
                for (int row = row0; row < row1; row++) {
                    u8* d = dst_row;
                    for (int col = 0; col < count; col++) {
                        u32 a = src_row[col];
                        u32 keep = 0u - (u32)(a == 0u);
                        *d = (u8)(a | ((u32)*d & keep));
                        d += ps;
                    }
                    src_row += bw;
                    dst_row += hs.widthByte;
                }
            }
        }

        if (owned_bitmap) stbtt_FreeBitmap(owned_bitmap, NULL);

        if (image)
            font_image_store(image, bw, 1, bw, bh);

        return CELL_OK;
    }
#endif

done:
    if (image) {
        font_image_store(image, (s32)hm.width, 1,
                         (s32)hm.width, (s32)hm.height);
    }

    return CELL_OK;
}

s32 cellFontSetupRenderScalePixel(CellFont* font, float w, float h)
{
    return cellFontSetScalePixel(font, w, h);
}
