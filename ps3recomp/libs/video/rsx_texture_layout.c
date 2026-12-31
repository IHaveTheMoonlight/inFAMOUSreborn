/*
 * ps3recomp - RSX texture layout (see rsx_texture_layout.h)
 */
#include "rsx_texture_layout.h"
#include "rsx_texture_formats.h"
#include "ps3emu/blood_hybrid.h"

#include <stdlib.h>   /* getenv, atoi */
#include <string.h>   /* memcpy       */

#if (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX2__)
#include <immintrin.h>
#define RSX_TEX_AVX2  1
#define RSX_TEX_SSE41 1
#define RSX_TEX_SSSE3 1
#define RSX_TEX_SSE2  1
#elif (defined(_M_X64) || defined(__x86_64__)) && defined(__SSE4_1__)
#include <smmintrin.h>
#define RSX_TEX_SSE41 1
#define RSX_TEX_SSSE3 1
#define RSX_TEX_SSE2  1
#elif (defined(_M_X64) || defined(__x86_64__)) && defined(__SSSE3__)
#include <tmmintrin.h>
#define RSX_TEX_SSSE3 1
#define RSX_TEX_SSE2  1
#elif defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#define RSX_TEX_SSE2  1
#endif

#if (defined(__aarch64__) || defined(_M_ARM64)) && \
    (defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64)) && \
    (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#include <arm_neon.h>
#define RSX_TEX_NEON 1
#endif

#if defined(__GNUC__) || defined(__clang__)
#define RSX_TEX_NOINLINE __attribute__((noinline))
#else
#define RSX_TEX_NOINLINE
#endif

/* v71 TEX95_RGBA8 (default 1): Y16_X16 (0x95, inFamous' 64x64 terrain normal map) is converted to
 * R8G8B8A8 = (Y>>8, X>>8, 0, 255) and uploaded like every A8R8G8B8 texture; the R16G16 path removed the
 * D3D12 device in v42. lanes_y16x16 reads components 0/1 either way. TEX95_RGBA8=0 = R16G16. */
static int tex95_rgba8(void)
{
    static int v = -1;
    if (v < 0) { const char* e = getenv("TEX95_RGBA8"); v = (e && *e == '0') ? 0 : 1; }
    return v;
}

u32 rsx_log2_ceil(u32 v)
{
#if defined(__clang__) || defined(__GNUC__)
    return (v <= 1u) ? 0u : (u32)(32 - __builtin_clz(v - 1u));
#else
    u32 l = 0;
    while ((1u << l) < v) l++;
    return l;
#endif
}

/* Spread bits 0..7 of an index into even bit positions 0, 2, ..., 14.  A
 * 512-byte u16 table stays resident in L1 and replaces four dependent
 * shift/mask rounds per half-word on every target (including PPC/ARM builds
 * where no PDEP-style instruction exists). */
static const u16 rsx_morton_spread8_lut[256] = {
    0x0000, 0x0001, 0x0004, 0x0005, 0x0010, 0x0011, 0x0014, 0x0015,
    0x0040, 0x0041, 0x0044, 0x0045, 0x0050, 0x0051, 0x0054, 0x0055,
    0x0100, 0x0101, 0x0104, 0x0105, 0x0110, 0x0111, 0x0114, 0x0115,
    0x0140, 0x0141, 0x0144, 0x0145, 0x0150, 0x0151, 0x0154, 0x0155,
    0x0400, 0x0401, 0x0404, 0x0405, 0x0410, 0x0411, 0x0414, 0x0415,
    0x0440, 0x0441, 0x0444, 0x0445, 0x0450, 0x0451, 0x0454, 0x0455,
    0x0500, 0x0501, 0x0504, 0x0505, 0x0510, 0x0511, 0x0514, 0x0515,
    0x0540, 0x0541, 0x0544, 0x0545, 0x0550, 0x0551, 0x0554, 0x0555,
    0x1000, 0x1001, 0x1004, 0x1005, 0x1010, 0x1011, 0x1014, 0x1015,
    0x1040, 0x1041, 0x1044, 0x1045, 0x1050, 0x1051, 0x1054, 0x1055,
    0x1100, 0x1101, 0x1104, 0x1105, 0x1110, 0x1111, 0x1114, 0x1115,
    0x1140, 0x1141, 0x1144, 0x1145, 0x1150, 0x1151, 0x1154, 0x1155,
    0x1400, 0x1401, 0x1404, 0x1405, 0x1410, 0x1411, 0x1414, 0x1415,
    0x1440, 0x1441, 0x1444, 0x1445, 0x1450, 0x1451, 0x1454, 0x1455,
    0x1500, 0x1501, 0x1504, 0x1505, 0x1510, 0x1511, 0x1514, 0x1515,
    0x1540, 0x1541, 0x1544, 0x1545, 0x1550, 0x1551, 0x1554, 0x1555,
    0x4000, 0x4001, 0x4004, 0x4005, 0x4010, 0x4011, 0x4014, 0x4015,
    0x4040, 0x4041, 0x4044, 0x4045, 0x4050, 0x4051, 0x4054, 0x4055,
    0x4100, 0x4101, 0x4104, 0x4105, 0x4110, 0x4111, 0x4114, 0x4115,
    0x4140, 0x4141, 0x4144, 0x4145, 0x4150, 0x4151, 0x4154, 0x4155,
    0x4400, 0x4401, 0x4404, 0x4405, 0x4410, 0x4411, 0x4414, 0x4415,
    0x4440, 0x4441, 0x4444, 0x4445, 0x4450, 0x4451, 0x4454, 0x4455,
    0x4500, 0x4501, 0x4504, 0x4505, 0x4510, 0x4511, 0x4514, 0x4515,
    0x4540, 0x4541, 0x4544, 0x4545, 0x4550, 0x4551, 0x4554, 0x4555,
    0x5000, 0x5001, 0x5004, 0x5005, 0x5010, 0x5011, 0x5014, 0x5015,
    0x5040, 0x5041, 0x5044, 0x5045, 0x5050, 0x5051, 0x5054, 0x5055,
    0x5100, 0x5101, 0x5104, 0x5105, 0x5110, 0x5111, 0x5114, 0x5115,
    0x5140, 0x5141, 0x5144, 0x5145, 0x5150, 0x5151, 0x5154, 0x5155,
    0x5400, 0x5401, 0x5404, 0x5405, 0x5410, 0x5411, 0x5414, 0x5415,
    0x5440, 0x5441, 0x5444, 0x5445, 0x5450, 0x5451, 0x5454, 0x5455,
    0x5500, 0x5501, 0x5504, 0x5505, 0x5510, 0x5511, 0x5514, 0x5515,
    0x5540, 0x5541, 0x5544, 0x5545, 0x5550, 0x5551, 0x5554, 0x5555,
};

/* Spread bits 0..15 of `v` into even bit positions 0, 2, 4, ..., 30. */
static inline u32 rsx_morton_spread16(u32 v)
{
    return (u32)rsx_morton_spread8_lut[v & 0xFFu] |
           ((u32)rsx_morton_spread8_lut[(v >> 8) & 0xFFu] << 16);
}

static inline u32 rsx_swizzle_offset_i(u32 x, u32 y, u32 log2w, u32 log2h)
{
    const u32 m = (log2w < log2h) ? log2w : log2h;
    if (__builtin_expect(m <= 15u, 1)) {
        const u32 mask = (1u << m) - 1u;
        const u32 lo = rsx_morton_spread16(x & mask) |
                       (rsx_morton_spread16(y & mask) << 1);
        const u32 hi = ((x >> m) | (y >> m)) << (2u * m);
        return lo | hi;
    }
    u32 off = 0, shift = 0;
    while (log2w && log2h) {
        off |= (x & 1u) << shift; x >>= 1; shift++;
        off |= (y & 1u) << shift; y >>= 1; shift++;
        log2w--; log2h--;
    }
    off |= (x | y) << shift;     /* only one of x/y still has bits */
    return off;
}

u32 rsx_swizzle_offset(u32 x, u32 y, u32 log2w, u32 log2h)
{
    /* Inline Morton bit-interleave (avoid per-pixel cross-DLL FFI overhead). */
    return rsx_swizzle_offset_i(x, y, log2w, log2h);
}

/* Incremental counter in Morton order: `lo` advances through the spread bits
 * selected by `lo_mask`, carrying into `hi` by `hi_step` when the low field
 * wraps.  This replaces a spread/interleave computation per row or column
 * with one subtract/and per step. */
typedef struct {
    u32 lo, hi, lo_mask, hi_step;
} rsx_morton_counter;

static inline void rsx_morton_counter_init(rsx_morton_counter* c,
                                            u32 lo_mask, u32 hi_step)
{
    c->lo = 0u; c->hi = 0u;
    c->lo_mask = lo_mask; c->hi_step = hi_step;
}

static inline u32 rsx_morton_counter_next(rsx_morton_counter* c)
{
    const u32 v = c->lo | c->hi;
    if (c->lo == c->lo_mask) {
        c->lo = 0u;
        c->hi += c->hi_step;
    } else {
        c->lo = (c->lo - c->lo_mask) & c->lo_mask;
    }
    return v;
}

/* Per-row iterator: yields the Morton texel offset of column 0 at y = 0,1,2,... */
typedef struct {
    rsx_morton_counter c;
    u32 l2w, l2h;
    int fast;
} rsx_row_counter;

static inline void rsx_row_counter_init(rsx_row_counter* r,
                                        u32 log2w, u32 log2h)
{
    const u32 m = (log2w < log2h) ? log2w : log2h;
    r->l2w = log2w; r->l2h = log2h;
    if (__builtin_expect(m <= 15u, 1)) {
        rsx_morton_counter_init(&r->c,
            rsx_morton_spread16((1u << m) - 1u) << 1,
            1u << (2u * m));
        r->fast = 1;
    } else {
        rsx_morton_counter_init(&r->c, 0u, 0u);
        r->fast = 0;
    }
}

static inline u32 rsx_row_counter_next(rsx_row_counter* r, u32 y)
{
    if (__builtin_expect(r->fast, 1))
        return rsx_morton_counter_next(&r->c);
    return rsx_swizzle_offset_i(0u, y, r->l2w, r->l2h);
}

#if defined(RSX_TEX_SSSE3) || defined(RSX_TEX_SSE2) || defined(RSX_TEX_NEON)
/* Per-tile-row iterator: yields the Morton texel offset of (0, 4*t) for
 * tile rows t = 0,1,2,...  With min(log2w, log2h) = m >= 2, the low m bits of
 * y = 4*t spread to bits 5..2m-1 while the remaining y bits shift to 2m, which
 * is the same increment/wrap counter shape as one texel row -- one
 * subtract/and per 4-row tile group instead of a full spread/interleave. */
typedef struct {
    rsx_morton_counter c;
    u32 l2w, l2h;
    int fast;
} rsx_tile_row_counter;

static inline void rsx_tile_row_counter_init(rsx_tile_row_counter* r,
                                              u32 log2w, u32 log2h)
{
    const u32 m = (log2w < log2h) ? log2w : log2h;
    r->l2w = log2w; r->l2h = log2h;
    if (__builtin_expect(m >= 2u && m <= 15u, 1)) {
        rsx_morton_counter_init(&r->c,
            rsx_morton_spread16((1u << (m - 2u)) - 1u) << 5,
            1u << (2u * m));
        r->fast = 1;
    } else {
        rsx_morton_counter_init(&r->c, 0u, 0u);
        r->fast = 0;
    }
}

static inline u32 rsx_tile_row_counter_next(rsx_tile_row_counter* r, u32 y)
{
    if (__builtin_expect(r->fast, 1))
        return rsx_morton_counter_next(&r->c);
    return rsx_swizzle_offset_i(0u, y, r->l2w, r->l2h);
}
#endif

void rsx_texture_layout(u32 rsx_fmt, u32 w, u32 h, rsx_tex_layout* out)
{
    rsx_texture_layout_pitched(rsx_fmt, w, h, 0, out);
}

void rsx_texture_layout_pitched(u32 rsx_fmt, u32 w, u32 h, u32 pitch,
                                rsx_tex_layout* out)
{
    if (!out) return;

    /* Format classes (base = fmt & 0x9F, masking off the LN/UN flag bits).
     * The LBP loading screen exercises the first group: 0x85 A8R8G8B8
     * (swizzled UI art), 0x8B G8B8 (the 1024x2048 linear font atlas -- without
     * it no text renders at all), 0x86/87/88 DXT1/23/45 (512x512 detail and
     * LUT layers bound on every draw). The rest are what the live draw engine
     * reached for once a real title's frame was being drawn. */
    u32 basef = rsx_fmt & 0x9Fu;
    u32 src_bpp = 1, dst_bpp = 1;
    const u32 block_bytes = rsx_texture_block_size(basef);

    out->base_format    = basef;
    out->compressed     = block_bytes != 0u;
    out->block_bytes    = block_bytes;
    out->fmt            = RSX_TEXFMT_R8;

    switch (basef) {
    /* Four bytes, A,R,G,B. D8R8G8B8 is the same image with no alpha channel:
     * the byte is there but means nothing, so the decode forces it to one
     * rather than letting whatever the guest left behind modulate a draw. */
    case 0x85: case 0x9E:
        out->fmt = RSX_TEXFMT_R8G8B8A8; src_bpp = dst_bpp = 4; break;
    /* Two 8-bit channels. HILO is a normal-map pair; HILO_S8's channels are
     * signed, which is not modelled -- neither reference backend samples it,
     * so there is nothing to mirror and unorm is the conservative reading. */
    case 0x8B: case 0x8C: case 0x8D:
        out->fmt = RSX_TEXFMT_R8G8;     src_bpp = dst_bpp = 2; break;
    /* Packed 16-bit colour: two source bytes unpacked to four host ones. */
    case 0x82: case 0x83: case 0x84: case 0x97: case 0x9D:
        out->fmt = RSX_TEXFMT_R8G8B8A8; src_bpp = 2; dst_bpp = 4; break;
    case 0x86: out->fmt = RSX_TEXFMT_BC1; break;
    case 0x87: out->fmt = RSX_TEXFMT_BC2; break;
    case 0x88: out->fmt = RSX_TEXFMT_BC3; break;
    /* Depth read as colour. Both sample as a single red channel: a shader
     * reading one of these wants the depth value, and spreading it across RGB
     * would only make the crossbar's job ambiguous. DEPTH24_D8's 24-bit
     * integer has no host format, so it is normalised into a float, which is
     * exact -- 24 bits fit a float32 mantissa. */
    case 0x90: out->fmt = RSX_TEXFMT_R32F;  src_bpp = dst_bpp = 4; break;
    case 0x92: case 0x94:
        out->fmt = RSX_TEXFMT_R16;      src_bpp = dst_bpp = 2; break;
    case 0x95:   /* v71: decoded to RGBA8 (Y,X,0,1) by default -- the R16G16 upload removed the device (v42) */
        out->fmt = tex95_rgba8() ? RSX_TEXFMT_R8G8B8A8 : RSX_TEXFMT_R16G16; src_bpp = dst_bpp = 4; break;
    /* Float render targets sampled back as textures. Host formats take these
     * bit for bit; only the guest's big-endian component order changes. */
    case 0x9A: out->fmt = RSX_TEXFMT_R16G16B16A16F; src_bpp = dst_bpp = 8;  break;
    case 0x9B: out->fmt = RSX_TEXFMT_R32G32B32A32F; src_bpp = dst_bpp = 16; break;
    case 0x9C: out->fmt = RSX_TEXFMT_R32F;   src_bpp = dst_bpp = 4; break;
    case 0x9F: out->fmt = RSX_TEXFMT_R16G16F; src_bpp = dst_bpp = 4; break;
    default:   break;   /* R8, one byte per texel -- the pre-existing fallback */
    }

    if (out->compressed) {
        /* Compressed data is stored as linear rows of 4x4 blocks, and is never
         * Morton-swizzled on RSX. */
        out->bytes_per_texel = 0;
        out->swizzled = 0;
        out->row_bytes = ((w + 3u) / 4u) * out->block_bytes;
        out->rows      = (h + 3u) / 4u;
        out->dst_bytes_per_texel = 0;
        out->dst_row_bytes       = out->row_bytes;
    } else {
        /* Swizzled unless the LN bit is set. The hardware requires power-of-two
         * dimensions to swizzle, so a NPOT image is linear regardless. */
        out->swizzled  = !(rsx_fmt & 0x20u) &&
                         w && h &&
                         (w & (w - 1u)) == 0u && (h & (h - 1u)) == 0u;
        out->bytes_per_texel = src_bpp;
        out->row_bytes = w * src_bpp;
        /* A swizzled image has no rows to space out, so the pitch register
         * only applies to a linear one. */
        if (pitch > out->row_bytes && (rsx_fmt & 0x20u))
            out->row_bytes = pitch;
        out->rows      = h;
        out->dst_bytes_per_texel = dst_bpp;
        out->dst_row_bytes       = w * dst_bpp;
    }

    out->face_bytes = out->row_bytes * out->rows;
}

u32 rsx_texture_mip_chain(u32 rsx_fmt, u32 w, u32 h, u32 levels, u32 pitch,
                          rsx_tex_level* out)
{
    if (!out || !w || !h) return 0;
    if (levels == 0) levels = 1;
    if (levels > RSX_MAX_TEXTURE_LEVELS) levels = RSX_MAX_TEXTURE_LEVELS;

    u32 mw = w, mh = h, off = 0, n = 0;
    while (n < levels) {
        rsx_tex_level* lv = &out[n];
        lv->w = mw; lv->h = mh; lv->offset = off;
        /* Only level 0 has a pitch register; the rest are packed at their own
         * width, as the live draw engine's texture_source_span walks them. */
        rsx_texture_layout_pitched(rsx_fmt, mw, mh, n == 0 ? pitch : 0, &lv->tl);
        off += lv->tl.face_bytes;
        n++;
        if (mw == 1 && mh == 1) break;   /* no level below 1x1 */
        if (mw > 1) mw >>= 1;
        if (mh > 1) mh >>= 1;
    }
    return n;
}

u32 rsx_texture_cube_face_stride(u32 rsx_fmt, u32 w, u32 h, u32 levels,
                                 u32 pitch)
{
    rsx_tex_level lv[RSX_MAX_TEXTURE_LEVELS];
    const u32 n = rsx_texture_mip_chain(rsx_fmt, w, h, levels, pitch, lv);
    if (!n) return 0;
    const u32 total = lv[n - 1].offset + lv[n - 1].tl.face_bytes;
    return (total + 127u) & ~127u;
}

int rsx_texture_argb_is_rgba(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char* e = getenv("TEX_RGBA");
        cached = e ? atoi(e) : 0;
    }
    return cached;
}

/* A 5- or 6-bit field widened to 8 bits, and a 4-bit one, exactly as the live
 * draw engine's decode_texel widens them. */
static inline u8 expand5(u32 v) { return (u8)(v * 255u / 31u); }
static inline u8 expand6(u32 v) { return (u8)(v * 255u / 63u); }
static inline u8 expand4(u32 v) { return (u8)(v * 17u); }

/* Guest half-words and words are big-endian. */
static inline u32 be16(const u8* p) { return ((u32)p[0] << 8) | p[1]; }
static inline u32 be32(const u8* p)
{
    return ((u32)p[0] << 24) | ((u32)p[1] << 16) | ((u32)p[2] << 8) | p[3];
}

static inline u32 rsx_bswap32_word(u32 v)
{
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_bswap32(v);
#elif defined(_MSC_VER)
    return _byteswap_ulong(v);
#else
    return ((v >> 24) & 0xFFu) | ((v >> 8) & 0xFF00u) |
           ((v << 8) & 0xFF0000u) | ((v << 24) & 0xFF000000u);
#endif
}

static inline u64 rsx_bswap64_word(u64 v)
{
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_bswap64(v);
#elif defined(_MSC_VER)
    return _byteswap_uint64(v);
#else
    return ((u64)rsx_bswap32_word((u32)(v >> 32))) |
           ((u64)rsx_bswap32_word((u32)v) << 32);
#endif
}

/* Four adjacent 16-bit words in a 64-bit load/store.  The alternating-lane
 * mask works identically on little- and big-endian hosts. */
static inline u64 rsx_bswap16x4_word(u64 v)
{
    return ((v & 0x00FF00FF00FF00FFull) << 8) |
           ((v >> 8) & 0x00FF00FF00FF00FFull);
}

/* Two adjacent 32-bit words in one 64-bit load/store: swap the word halves
 * and reverse all bytes, which is endian-independent. */
static inline u64 rsx_bswap32x2_word(u64 v)
{
    v = (v << 32) | (v >> 32);
    return rsx_bswap64_word(v);
}

#ifdef RSX_TEX_SSE2
#if !defined(RSX_TEX_SSSE3)
/* SSE2 baseline byte-swap helpers (used when SSSE3 pshufb is unavailable). */
static inline __m128i rsx_bswap16x8_sse2(__m128i v)
{
    return _mm_or_si128(_mm_slli_epi16(v, 8), _mm_srli_epi16(v, 8));
}

static inline __m128i rsx_bswap32x4_sse2(__m128i v)
{
    v = rsx_bswap16x8_sse2(v);
    v = _mm_shufflelo_epi16(v, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_shufflehi_epi16(v, _MM_SHUFFLE(2, 3, 0, 1));
}

static inline __m128i rsx_y16x16_4x_sse2(__m128i raw)
{
    const __m128i x = rsx_bswap16x8_sse2(raw);
    const __m128i hi = _mm_mulhi_epu16(
        _mm_adds_epu16(x, _mm_set1_epi16(128)),
        _mm_set1_epi16((short)65281));
    const __m128i packed = _mm_packus_epi16(
        _mm_srli_epi16(hi, 8), _mm_setzero_si128());
    return _mm_unpacklo_epi16(packed, _mm_set1_epi16((short)0xFF00));
}

static inline __m128i rsx_depth24_4x_sse2(__m128i raw)
{
    const __m128i d = _mm_srli_epi32(rsx_bswap32x4_sse2(raw), 8);
    return _mm_castps_si128(
        _mm_div_ps(_mm_cvtepi32_ps(d), _mm_set1_ps(16777215.0f)));
}

static inline u32 rsx_linear32_rotate_sse2_span(u8* d, const u8* sr, u32 x,
                                                u32 n, u32 amask)
{
    const __m128i am = _mm_set1_epi32((int)amask);
#define RSX_LIN32_ROT(v) \
    _mm_or_si128(_mm_srli_epi32((v), 8), _mm_slli_epi32((v), 24))
/* Four 16-byte vectors (16 texels) per group keeps the live set inside the
 * 16-register SSE2 file; keeping all eight live spilled two XMMs to the red
 * zone in the 32-texel loop. */
#define RSX_LIN32_AMASK4(SP, DP) do {                                        \
    const __m128i v0 = _mm_or_si128(                                         \
        RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)(SP))), am);           \
    const __m128i v1 = _mm_or_si128(                                         \
        RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)((SP) + 16u))), am);   \
    const __m128i v2 = _mm_or_si128(                                         \
        RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)((SP) + 32u))), am);   \
    const __m128i v3 = _mm_or_si128(                                         \
        RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)((SP) + 48u))), am);   \
    _mm_storeu_si128((__m128i*)((DP)),       v0);                            \
    _mm_storeu_si128((__m128i*)((DP) + 16u), v1);                            \
    _mm_storeu_si128((__m128i*)((DP) + 32u), v2);                            \
    _mm_storeu_si128((__m128i*)((DP) + 48u), v3);                            \
} while (0)
#define RSX_LIN32_PLAIN4(SP, DP) do {                                        \
    const __m128i v0 = RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)(SP))); \
    const __m128i v1 = RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)((SP) + 16u))); \
    const __m128i v2 = RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)((SP) + 32u))); \
    const __m128i v3 = RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)((SP) + 48u))); \
    _mm_storeu_si128((__m128i*)((DP)),       v0);                            \
    _mm_storeu_si128((__m128i*)((DP) + 16u), v1);                            \
    _mm_storeu_si128((__m128i*)((DP) + 32u), v2);                            \
    _mm_storeu_si128((__m128i*)((DP) + 48u), v3);                            \
} while (0)
    if (amask) {
        for (; x + 32u <= n; x += 32u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            RSX_LIN32_AMASK4(sp, dp);
            RSX_LIN32_AMASK4(sp + 64u, dp + 64u);
        }
        for (; x + 16u <= n; x += 16u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m128i a0 = _mm_or_si128(
                RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)(sp))), am);
            const __m128i a1 = _mm_or_si128(
                RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)(sp + 16u))), am);
            const __m128i a2 = _mm_or_si128(
                RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)(sp + 32u))), am);
            const __m128i a3 = _mm_or_si128(
                RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)(sp + 48u))), am);
            _mm_storeu_si128((__m128i*)(dp), a0);
            _mm_storeu_si128((__m128i*)(dp + 16u), a1);
            _mm_storeu_si128((__m128i*)(dp + 32u), a2);
            _mm_storeu_si128((__m128i*)(dp + 48u), a3);
        }
        for (; x + 8u <= n; x += 8u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            _mm_storeu_si128((__m128i*)(dp), _mm_or_si128(
                RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)(sp))), am));
            _mm_storeu_si128((__m128i*)(dp + 16u), _mm_or_si128(
                RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)(sp + 16u))), am));
        }
        for (; x + 4u <= n; x += 4u) {
            _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u), _mm_or_si128(
                RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)(sr + (size_t)x * 4u))),
                am));
        }
    } else {
        for (; x + 32u <= n; x += 32u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            RSX_LIN32_PLAIN4(sp, dp);
            RSX_LIN32_PLAIN4(sp + 64u, dp + 64u);
        }
        for (; x + 16u <= n; x += 16u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m128i a0 = RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)(sp)));
            const __m128i a1 = RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)(sp + 16u)));
            const __m128i a2 = RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)(sp + 32u)));
            const __m128i a3 = RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)(sp + 48u)));
            _mm_storeu_si128((__m128i*)(dp), a0);
            _mm_storeu_si128((__m128i*)(dp + 16u), a1);
            _mm_storeu_si128((__m128i*)(dp + 32u), a2);
            _mm_storeu_si128((__m128i*)(dp + 48u), a3);
        }
        for (; x + 8u <= n; x += 8u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            _mm_storeu_si128((__m128i*)(dp),
                RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)(sp))));
            _mm_storeu_si128((__m128i*)(dp + 16u),
                RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)(sp + 16u))));
        }
        for (; x + 4u <= n; x += 4u) {
            _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u),
                RSX_LIN32_ROT(_mm_loadu_si128((const __m128i*)(sr + (size_t)x * 4u))));
        }
    }
#undef RSX_LIN32_ROT
#undef RSX_LIN32_AMASK4
#undef RSX_LIN32_PLAIN4
    return x;
}
#endif
#endif

/* `n` components of `width` bytes, big-endian in guest memory and
 * little-endian on every host this runs on. */
static void swap_components(u8* d, const u8* s, u32 n, u32 width)
{
    if (width == 2u) {
        for (u32 c = 0; c < n; c++) {
            const u8 b0 = s[c * 2u], b1 = s[c * 2u + 1u];
            d[c * 2u] = b1;
            d[c * 2u + 1u] = b0;
        }
        return;
    }
    if (width == 4u) {
        for (u32 c = 0; c < n; c++) {
            u32 v;
            memcpy(&v, s + c * 4u, 4);
            v = rsx_bswap32_word(v);
            memcpy(d + c * 4u, &v, 4);
        }
        return;
    }
    for (u32 c = 0; c < n; c++)
        for (u32 b = 0; b < width; b++)
            d[c * width + b] = s[c * width + (width - 1u - b)];
}

/* One source texel at `s` to one host texel at `d`, which receives
 * tl->dst_bytes_per_texel bytes. */
static void decode_texel(const rsx_tex_layout* tl, const u8* s, u8* d,
                         int argb_as_rgba)
{
    switch (tl->base_format) {
    case 0x85:            /* A8R8G8B8 */
    case 0x9E:            /* D8R8G8B8: the alpha byte is not a channel */
        if (argb_as_rgba) {
            d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
        } else {
            /* guest A,R,G,B -> host R,G,B,A */
            d[0] = s[1]; d[1] = s[2]; d[2] = s[3]; d[3] = s[0];
        }
        if (tl->base_format == 0x9E) d[3] = 255;
        return;

    /* Packed 16-bit colour. RSX numbers these fields from the high bit of a
     * big-endian half-word, so the half-word is read that way and each field
     * widened to a byte. */
    case 0x82: case 0x9D: {   /* A1R5G5B5, and D1R5G5B5 with no alpha */
        const u32 v = be16(s);
        d[0] = expand5((v >> 10) & 0x1Fu);
        d[1] = expand5((v >>  5) & 0x1Fu);
        d[2] = expand5( v        & 0x1Fu);
        d[3] = (tl->base_format == 0x9D) ? 255u
             : (u8)((v & 0x8000u) ? 255u : 0u);
        return;
    }
    case 0x83: {              /* A4R4G4B4 */
        const u32 v = be16(s);
        d[0] = expand4((v >> 8) & 0xFu);
        d[1] = expand4((v >> 4) & 0xFu);
        d[2] = expand4( v       & 0xFu);
        d[3] = expand4((v >> 12) & 0xFu);
        return;
    }
    case 0x84: {              /* R5G6B5 */
        const u32 v = be16(s);
        d[0] = expand5((v >> 11) & 0x1Fu);
        d[1] = expand6((v >>  5) & 0x3Fu);
        d[2] = expand5( v        & 0x1Fu);
        d[3] = 255;
        return;
    }
    case 0x97: {              /* R5G5B5A1: alpha is the LOW bit, not the high */
        const u32 v = be16(s);
        d[0] = expand5((v >> 11) & 0x1Fu);
        d[1] = expand5((v >>  6) & 0x1Fu);
        d[2] = expand5((v >>  1) & 0x1Fu);
        d[3] = (u8)((v & 1u) ? 255u : 0u);
        return;
    }

    case 0x95:                /* v71 Y16_X16 -> RGBA8 (Y, X, 0, 1), rounded from 16 bits */
        if (tl->fmt == RSX_TEXFMT_R8G8B8A8) {
            d[0] = (u8)((be16(s)     * 255u + 32767u) / 65535u);
            d[1] = (u8)((be16(s + 2) * 255u + 32767u) / 65535u);
            d[2] = 0; d[3] = 255;
            return;
        }
        break;
    case 0x90: {              /* DEPTH24_D8: depth in the top 24 bits */
        const float f = (float)(be32(s) >> 8) / 16777215.0f;
        memcpy(d, &f, sizeof f);
        return;
    }

    default:
        break;
    }

    /* Everything left keeps its bits. One byte per component needs nothing
     * done to it; wider components are swapped out of big-endian. */
    switch (tl->fmt) {
    case RSX_TEXFMT_R16:             swap_components(d, s, 1, 2); return;
    case RSX_TEXFMT_R16G16:
    case RSX_TEXFMT_R16G16F:         swap_components(d, s, 2, 2); return;
    case RSX_TEXFMT_R16G16B16A16F:   swap_components(d, s, 4, 2); return;
    case RSX_TEXFMT_R32F:            swap_components(d, s, 1, 4); return;
    case RSX_TEXFMT_R32G32B32A32F:   swap_components(d, s, 4, 4); return;
    default:
        for (u32 b = 0; b < tl->dst_bytes_per_texel; b++) d[b] = s[b];
        return;
    }
}

#ifdef RSX_TEX_NEON
static const u8 rsx_neon_sh_argb[16] = {
    1, 2, 3, 0,  5, 6, 7, 4,  9, 10, 11, 8,  13, 14, 15, 12
};
static const u8 rsx_neon_sh_bs16[16] = {
    1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14
};
static const u8 rsx_neon_sh_bs32[16] = {
    3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12
};
#endif

/* Linear 32-bit A8R8G8B8 (0x85) / D8R8G8B8 (0x9E) row decoder.
 * Bit-identical to per-texel rotate ((v >> 8) | (v << 24)) | amask. */
static void rsx_decode_linear32_argb_span(u8* d, const u8* sr, u32 n,
                                          u32 amask, int argb_as_rgba)
{
    u32 x = 0;
    if (argb_as_rgba) {
        if (!amask) {
            memcpy(d, sr, (size_t)n * 4u);
            return;
        }
#ifdef RSX_TEX_AVX2
        const __m256i am256 = _mm256_set1_epi32((int)amask);
        for (; x + 64u <= n; x += 64u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m256i v0 = _mm256_loadu_si256((const __m256i*)(sp));
            const __m256i v1 = _mm256_loadu_si256((const __m256i*)(sp + 32u));
            const __m256i v2 = _mm256_loadu_si256((const __m256i*)(sp + 64u));
            const __m256i v3 = _mm256_loadu_si256((const __m256i*)(sp + 96u));
            _mm256_storeu_si256((__m256i*)(dp),        _mm256_or_si256(v0, am256));
            _mm256_storeu_si256((__m256i*)(dp + 32u),  _mm256_or_si256(v1, am256));
            _mm256_storeu_si256((__m256i*)(dp + 64u),  _mm256_or_si256(v2, am256));
            _mm256_storeu_si256((__m256i*)(dp + 96u),  _mm256_or_si256(v3, am256));
            const __m256i w0 = _mm256_loadu_si256((const __m256i*)(sp + 128u));
            const __m256i w1 = _mm256_loadu_si256((const __m256i*)(sp + 160u));
            const __m256i w2 = _mm256_loadu_si256((const __m256i*)(sp + 192u));
            const __m256i w3 = _mm256_loadu_si256((const __m256i*)(sp + 224u));
            _mm256_storeu_si256((__m256i*)(dp + 128u), _mm256_or_si256(w0, am256));
            _mm256_storeu_si256((__m256i*)(dp + 160u), _mm256_or_si256(w1, am256));
            _mm256_storeu_si256((__m256i*)(dp + 192u), _mm256_or_si256(w2, am256));
            _mm256_storeu_si256((__m256i*)(dp + 224u), _mm256_or_si256(w3, am256));
        }
        for (; x + 32u <= n; x += 32u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m256i v0 = _mm256_loadu_si256((const __m256i*)(sp));
            const __m256i v1 = _mm256_loadu_si256((const __m256i*)(sp + 32u));
            const __m256i v2 = _mm256_loadu_si256((const __m256i*)(sp + 64u));
            const __m256i v3 = _mm256_loadu_si256((const __m256i*)(sp + 96u));
            _mm256_storeu_si256((__m256i*)(dp),        _mm256_or_si256(v0, am256));
            _mm256_storeu_si256((__m256i*)(dp + 32u),  _mm256_or_si256(v1, am256));
            _mm256_storeu_si256((__m256i*)(dp + 64u),  _mm256_or_si256(v2, am256));
            _mm256_storeu_si256((__m256i*)(dp + 96u),  _mm256_or_si256(v3, am256));
        }
        for (; x + 16u <= n; x += 16u) {
            const __m256i v0 = _mm256_loadu_si256((const __m256i*)(sr + (size_t)x * 4u));
            const __m256i v1 = _mm256_loadu_si256((const __m256i*)(sr + (size_t)x * 4u + 32u));
            _mm256_storeu_si256((__m256i*)(d + (size_t)x * 4u), _mm256_or_si256(v0, am256));
            _mm256_storeu_si256((__m256i*)(d + (size_t)x * 4u + 32u), _mm256_or_si256(v1, am256));
        }
        for (; x + 8u <= n; x += 8u) {
            const __m256i v = _mm256_loadu_si256((const __m256i*)(sr + (size_t)x * 4u));
            _mm256_storeu_si256((__m256i*)(d + (size_t)x * 4u), _mm256_or_si256(v, am256));
        }
#endif
#ifdef RSX_TEX_NEON
        const uint8x16_t am128 = vreinterpretq_u8_u32(vdupq_n_u32(amask));
        for (; x + 32u <= n; x += 32u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const uint8x16_t a0 = vorrq_u8(vld1q_u8(sp),        am128);
            const uint8x16_t a1 = vorrq_u8(vld1q_u8(sp + 16u),  am128);
            const uint8x16_t a2 = vorrq_u8(vld1q_u8(sp + 32u),  am128);
            const uint8x16_t a3 = vorrq_u8(vld1q_u8(sp + 48u),  am128);
            const uint8x16_t b0 = vorrq_u8(vld1q_u8(sp + 64u),  am128);
            const uint8x16_t b1 = vorrq_u8(vld1q_u8(sp + 80u),  am128);
            const uint8x16_t b2 = vorrq_u8(vld1q_u8(sp + 96u),  am128);
            const uint8x16_t b3 = vorrq_u8(vld1q_u8(sp + 112u), am128);
            vst1q_u8(dp,        a0);
            vst1q_u8(dp + 16u,  a1);
            vst1q_u8(dp + 32u,  a2);
            vst1q_u8(dp + 48u,  a3);
            vst1q_u8(dp + 64u,  b0);
            vst1q_u8(dp + 80u,  b1);
            vst1q_u8(dp + 96u,  b2);
            vst1q_u8(dp + 112u, b3);
        }
        for (; x + 16u <= n; x += 16u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const uint8x16_t v0 = vld1q_u8(sp);
            const uint8x16_t v1 = vld1q_u8(sp + 16u);
            const uint8x16_t v2 = vld1q_u8(sp + 32u);
            const uint8x16_t v3 = vld1q_u8(sp + 48u);
            vst1q_u8(dp,        vorrq_u8(v0, am128));
            vst1q_u8(dp + 16u,  vorrq_u8(v1, am128));
            vst1q_u8(dp + 32u,  vorrq_u8(v2, am128));
            vst1q_u8(dp + 48u,  vorrq_u8(v3, am128));
        }
        for (; x + 8u <= n; x += 8u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            vst1q_u8(dp,       vorrq_u8(vld1q_u8(sp), am128));
            vst1q_u8(dp + 16u, vorrq_u8(vld1q_u8(sp + 16u), am128));
        }
        for (; x + 4u <= n; x += 4u) {
            vst1q_u8(d + (size_t)x * 4u,
                     vorrq_u8(vld1q_u8(sr + (size_t)x * 4u), am128));
        }
#endif
#ifdef RSX_TEX_SSSE3
        const __m128i am128 = _mm_set1_epi32((int)amask);
        for (; x + 32u <= n; x += 32u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m128i a0 = _mm_or_si128(_mm_loadu_si128((const __m128i*)(sp)),        am128);
            const __m128i a1 = _mm_or_si128(_mm_loadu_si128((const __m128i*)(sp + 16u)),  am128);
            const __m128i a2 = _mm_or_si128(_mm_loadu_si128((const __m128i*)(sp + 32u)),  am128);
            const __m128i a3 = _mm_or_si128(_mm_loadu_si128((const __m128i*)(sp + 48u)),  am128);
            const __m128i b0 = _mm_or_si128(_mm_loadu_si128((const __m128i*)(sp + 64u)),  am128);
            const __m128i b1 = _mm_or_si128(_mm_loadu_si128((const __m128i*)(sp + 80u)),  am128);
            const __m128i b2 = _mm_or_si128(_mm_loadu_si128((const __m128i*)(sp + 96u)),  am128);
            const __m128i b3 = _mm_or_si128(_mm_loadu_si128((const __m128i*)(sp + 112u)), am128);
            _mm_storeu_si128((__m128i*)(dp),        a0);
            _mm_storeu_si128((__m128i*)(dp + 16u),  a1);
            _mm_storeu_si128((__m128i*)(dp + 32u),  a2);
            _mm_storeu_si128((__m128i*)(dp + 48u),  a3);
            _mm_storeu_si128((__m128i*)(dp + 64u),  b0);
            _mm_storeu_si128((__m128i*)(dp + 80u),  b1);
            _mm_storeu_si128((__m128i*)(dp + 96u),  b2);
            _mm_storeu_si128((__m128i*)(dp + 112u), b3);
        }
        for (; x + 16u <= n; x += 16u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m128i v0 = _mm_loadu_si128((const __m128i*)(sp));
            const __m128i v1 = _mm_loadu_si128((const __m128i*)(sp + 16u));
            const __m128i v2 = _mm_loadu_si128((const __m128i*)(sp + 32u));
            const __m128i v3 = _mm_loadu_si128((const __m128i*)(sp + 48u));
            _mm_storeu_si128((__m128i*)(dp),       _mm_or_si128(v0, am128));
            _mm_storeu_si128((__m128i*)(dp + 16u), _mm_or_si128(v1, am128));
            _mm_storeu_si128((__m128i*)(dp + 32u), _mm_or_si128(v2, am128));
            _mm_storeu_si128((__m128i*)(dp + 48u), _mm_or_si128(v3, am128));
        }
        for (; x + 8u <= n; x += 8u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m128i v0 = _mm_loadu_si128((const __m128i*)(sp));
            const __m128i v1 = _mm_loadu_si128((const __m128i*)(sp + 16u));
            _mm_storeu_si128((__m128i*)(dp),       _mm_or_si128(v0, am128));
            _mm_storeu_si128((__m128i*)(dp + 16u), _mm_or_si128(v1, am128));
        }
        for (; x + 4u <= n; x += 4u) {
            const __m128i v = _mm_loadu_si128((const __m128i*)(sr + (size_t)x * 4u));
            _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u), _mm_or_si128(v, am128));
        }
#endif
#if defined(RSX_TEX_SSE2) && !defined(RSX_TEX_SSSE3)
        const __m128i am_sse2 = _mm_set1_epi32((int)amask);
        for (; x + 32u <= n; x += 32u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m128i a0 = _mm_or_si128(
                _mm_loadu_si128((const __m128i*)(sp)), am_sse2);
            const __m128i a1 = _mm_or_si128(
                _mm_loadu_si128((const __m128i*)(sp + 16u)), am_sse2);
            const __m128i a2 = _mm_or_si128(
                _mm_loadu_si128((const __m128i*)(sp + 32u)), am_sse2);
            const __m128i a3 = _mm_or_si128(
                _mm_loadu_si128((const __m128i*)(sp + 48u)), am_sse2);
            _mm_storeu_si128((__m128i*)(dp), a0);
            _mm_storeu_si128((__m128i*)(dp + 16u), a1);
            _mm_storeu_si128((__m128i*)(dp + 32u), a2);
            _mm_storeu_si128((__m128i*)(dp + 48u), a3);
            const __m128i b0 = _mm_or_si128(
                _mm_loadu_si128((const __m128i*)(sp + 64u)), am_sse2);
            const __m128i b1 = _mm_or_si128(
                _mm_loadu_si128((const __m128i*)(sp + 80u)), am_sse2);
            const __m128i b2 = _mm_or_si128(
                _mm_loadu_si128((const __m128i*)(sp + 96u)), am_sse2);
            const __m128i b3 = _mm_or_si128(
                _mm_loadu_si128((const __m128i*)(sp + 112u)), am_sse2);
            _mm_storeu_si128((__m128i*)(dp + 64u), b0);
            _mm_storeu_si128((__m128i*)(dp + 80u), b1);
            _mm_storeu_si128((__m128i*)(dp + 96u), b2);
            _mm_storeu_si128((__m128i*)(dp + 112u), b3);
        }
        for (; x + 16u <= n; x += 16u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m128i a0 = _mm_or_si128(
                _mm_loadu_si128((const __m128i*)(sp)), am_sse2);
            const __m128i a1 = _mm_or_si128(
                _mm_loadu_si128((const __m128i*)(sp + 16u)), am_sse2);
            const __m128i a2 = _mm_or_si128(
                _mm_loadu_si128((const __m128i*)(sp + 32u)), am_sse2);
            const __m128i a3 = _mm_or_si128(
                _mm_loadu_si128((const __m128i*)(sp + 48u)), am_sse2);
            _mm_storeu_si128((__m128i*)(dp), a0);
            _mm_storeu_si128((__m128i*)(dp + 16u), a1);
            _mm_storeu_si128((__m128i*)(dp + 32u), a2);
            _mm_storeu_si128((__m128i*)(dp + 48u), a3);
        }
        for (; x + 8u <= n; x += 8u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            _mm_storeu_si128((__m128i*)(dp), _mm_or_si128(
                _mm_loadu_si128((const __m128i*)(sp)), am_sse2));
            _mm_storeu_si128((__m128i*)(dp + 16u), _mm_or_si128(
                _mm_loadu_si128((const __m128i*)(sp + 16u)), am_sse2));
        }
        for (; x + 4u <= n; x += 4u) {
            _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u), _mm_or_si128(
                _mm_loadu_si128((const __m128i*)(sr + (size_t)x * 4u)), am_sse2));
        }
#endif
        for (; x < n; x++) {
            u32 v;
            memcpy(&v, sr + (size_t)x * 4u, 4);
            v |= amask;
            memcpy(d + (size_t)x * 4u, &v, 4);
        }
        return;
    }

#ifdef RSX_TEX_AVX2
    const __m256i shuf256 = _mm256_setr_epi8(
        1, 2, 3, 0,  5, 6, 7, 4,  9, 10, 11, 8,  13, 14, 15, 12,
        1, 2, 3, 0,  5, 6, 7, 4,  9, 10, 11, 8,  13, 14, 15, 12);
    const __m256i am256 = _mm256_set1_epi32((int)amask);
#endif
#ifdef RSX_TEX_NEON
    const uint8x16_t shuf_n = vld1q_u8(rsx_neon_sh_argb);
    const uint8x16_t am_n = vreinterpretq_u8_u32(vdupq_n_u32(amask));
#endif
#ifdef RSX_TEX_SSSE3
    const __m128i shuf128 = _mm_setr_epi8(
        1, 2, 3, 0,  5, 6, 7, 4,  9, 10, 11, 8,  13, 14, 15, 12);
    const __m128i am128 = _mm_set1_epi32((int)amask);
#endif
    if (!amask) {
#ifdef RSX_TEX_AVX2
        for (; x + 64u <= n; x += 64u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m256i v0 = _mm256_loadu_si256((const __m256i*)(sp));
            const __m256i v1 = _mm256_loadu_si256((const __m256i*)(sp + 32u));
            const __m256i v2 = _mm256_loadu_si256((const __m256i*)(sp + 64u));
            const __m256i v3 = _mm256_loadu_si256((const __m256i*)(sp + 96u));
            _mm256_storeu_si256((__m256i*)(dp),        _mm256_shuffle_epi8(v0, shuf256));
            _mm256_storeu_si256((__m256i*)(dp + 32u),  _mm256_shuffle_epi8(v1, shuf256));
            _mm256_storeu_si256((__m256i*)(dp + 64u),  _mm256_shuffle_epi8(v2, shuf256));
            _mm256_storeu_si256((__m256i*)(dp + 96u),  _mm256_shuffle_epi8(v3, shuf256));
            const __m256i w0 = _mm256_loadu_si256((const __m256i*)(sp + 128u));
            const __m256i w1 = _mm256_loadu_si256((const __m256i*)(sp + 160u));
            const __m256i w2 = _mm256_loadu_si256((const __m256i*)(sp + 192u));
            const __m256i w3 = _mm256_loadu_si256((const __m256i*)(sp + 224u));
            _mm256_storeu_si256((__m256i*)(dp + 128u), _mm256_shuffle_epi8(w0, shuf256));
            _mm256_storeu_si256((__m256i*)(dp + 160u), _mm256_shuffle_epi8(w1, shuf256));
            _mm256_storeu_si256((__m256i*)(dp + 192u), _mm256_shuffle_epi8(w2, shuf256));
            _mm256_storeu_si256((__m256i*)(dp + 224u), _mm256_shuffle_epi8(w3, shuf256));
        }
        for (; x + 32u <= n; x += 32u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m256i v0 = _mm256_loadu_si256((const __m256i*)(sp));
            const __m256i v1 = _mm256_loadu_si256((const __m256i*)(sp + 32u));
            const __m256i v2 = _mm256_loadu_si256((const __m256i*)(sp + 64u));
            const __m256i v3 = _mm256_loadu_si256((const __m256i*)(sp + 96u));
            _mm256_storeu_si256((__m256i*)(dp),        _mm256_shuffle_epi8(v0, shuf256));
            _mm256_storeu_si256((__m256i*)(dp + 32u),  _mm256_shuffle_epi8(v1, shuf256));
            _mm256_storeu_si256((__m256i*)(dp + 64u),  _mm256_shuffle_epi8(v2, shuf256));
            _mm256_storeu_si256((__m256i*)(dp + 96u),  _mm256_shuffle_epi8(v3, shuf256));
        }
        for (; x + 16u <= n; x += 16u) {
            const __m256i v0 = _mm256_loadu_si256((const __m256i*)(sr + (size_t)x * 4u));
            const __m256i v1 = _mm256_loadu_si256((const __m256i*)(sr + (size_t)x * 4u + 32u));
            _mm256_storeu_si256((__m256i*)(d + (size_t)x * 4u), _mm256_shuffle_epi8(v0, shuf256));
            _mm256_storeu_si256((__m256i*)(d + (size_t)x * 4u + 32u), _mm256_shuffle_epi8(v1, shuf256));
        }
        for (; x + 8u <= n; x += 8u) {
            const __m256i v = _mm256_loadu_si256((const __m256i*)(sr + (size_t)x * 4u));
            _mm256_storeu_si256((__m256i*)(d + (size_t)x * 4u), _mm256_shuffle_epi8(v, shuf256));
        }
#endif
#ifdef RSX_TEX_NEON
        for (; x + 32u <= n; x += 32u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const uint8x16_t a0 = vqtbl1q_u8(vld1q_u8(sp),        shuf_n);
            const uint8x16_t a1 = vqtbl1q_u8(vld1q_u8(sp + 16u),  shuf_n);
            const uint8x16_t a2 = vqtbl1q_u8(vld1q_u8(sp + 32u),  shuf_n);
            const uint8x16_t a3 = vqtbl1q_u8(vld1q_u8(sp + 48u),  shuf_n);
            const uint8x16_t b0 = vqtbl1q_u8(vld1q_u8(sp + 64u),  shuf_n);
            const uint8x16_t b1 = vqtbl1q_u8(vld1q_u8(sp + 80u),  shuf_n);
            const uint8x16_t b2 = vqtbl1q_u8(vld1q_u8(sp + 96u),  shuf_n);
            const uint8x16_t b3 = vqtbl1q_u8(vld1q_u8(sp + 112u), shuf_n);
            vst1q_u8(dp,        a0);
            vst1q_u8(dp + 16u,  a1);
            vst1q_u8(dp + 32u,  a2);
            vst1q_u8(dp + 48u,  a3);
            vst1q_u8(dp + 64u,  b0);
            vst1q_u8(dp + 80u,  b1);
            vst1q_u8(dp + 96u,  b2);
            vst1q_u8(dp + 112u, b3);
        }
        for (; x + 16u <= n; x += 16u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            vst1q_u8(dp,        vqtbl1q_u8(vld1q_u8(sp),        shuf_n));
            vst1q_u8(dp + 16u,  vqtbl1q_u8(vld1q_u8(sp + 16u),  shuf_n));
            vst1q_u8(dp + 32u,  vqtbl1q_u8(vld1q_u8(sp + 32u),  shuf_n));
            vst1q_u8(dp + 48u,  vqtbl1q_u8(vld1q_u8(sp + 48u),  shuf_n));
        }
        for (; x + 8u <= n; x += 8u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            vst1q_u8(dp,       vqtbl1q_u8(vld1q_u8(sp),       shuf_n));
            vst1q_u8(dp + 16u, vqtbl1q_u8(vld1q_u8(sp + 16u), shuf_n));
        }
        for (; x + 4u <= n; x += 4u) {
            vst1q_u8(d + (size_t)x * 4u,
                     vqtbl1q_u8(vld1q_u8(sr + (size_t)x * 4u), shuf_n));
        }
#endif
#ifdef RSX_TEX_SSSE3
        for (; x + 32u <= n; x += 32u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m128i a0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sp)),        shuf128);
            const __m128i a1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sp + 16u)),  shuf128);
            const __m128i a2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sp + 32u)),  shuf128);
            const __m128i a3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sp + 48u)),  shuf128);
            const __m128i b0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sp + 64u)),  shuf128);
            const __m128i b1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sp + 80u)),  shuf128);
            const __m128i b2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sp + 96u)),  shuf128);
            const __m128i b3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sp + 112u)), shuf128);
            _mm_storeu_si128((__m128i*)(dp),        a0);
            _mm_storeu_si128((__m128i*)(dp + 16u),  a1);
            _mm_storeu_si128((__m128i*)(dp + 32u),  a2);
            _mm_storeu_si128((__m128i*)(dp + 48u),  a3);
            _mm_storeu_si128((__m128i*)(dp + 64u),  b0);
            _mm_storeu_si128((__m128i*)(dp + 80u),  b1);
            _mm_storeu_si128((__m128i*)(dp + 96u),  b2);
            _mm_storeu_si128((__m128i*)(dp + 112u), b3);
        }
        for (; x + 16u <= n; x += 16u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m128i v0 = _mm_loadu_si128((const __m128i*)(sp));
            const __m128i v1 = _mm_loadu_si128((const __m128i*)(sp + 16u));
            const __m128i v2 = _mm_loadu_si128((const __m128i*)(sp + 32u));
            const __m128i v3 = _mm_loadu_si128((const __m128i*)(sp + 48u));
            _mm_storeu_si128((__m128i*)(dp),       _mm_shuffle_epi8(v0, shuf128));
            _mm_storeu_si128((__m128i*)(dp + 16u), _mm_shuffle_epi8(v1, shuf128));
            _mm_storeu_si128((__m128i*)(dp + 32u), _mm_shuffle_epi8(v2, shuf128));
            _mm_storeu_si128((__m128i*)(dp + 48u), _mm_shuffle_epi8(v3, shuf128));
        }
        for (; x + 8u <= n; x += 8u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m128i v0 = _mm_loadu_si128((const __m128i*)(sp));
            const __m128i v1 = _mm_loadu_si128((const __m128i*)(sp + 16u));
            _mm_storeu_si128((__m128i*)(dp),       _mm_shuffle_epi8(v0, shuf128));
            _mm_storeu_si128((__m128i*)(dp + 16u), _mm_shuffle_epi8(v1, shuf128));
        }
        for (; x + 4u <= n; x += 4u) {
            const __m128i v = _mm_loadu_si128((const __m128i*)(sr + (size_t)x * 4u));
            _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u), _mm_shuffle_epi8(v, shuf128));
        }
#endif
#if defined(RSX_TEX_SSE2) && !defined(RSX_TEX_SSSE3)
        x = rsx_linear32_rotate_sse2_span(d, sr, x, n, 0u);
#endif
        for (; x < n; x++) {
            u32 v;
            memcpy(&v, sr + (size_t)x * 4u, 4);
            v = (v >> 8) | (v << 24);
            memcpy(d + (size_t)x * 4u, &v, 4);
        }
    } else {
#ifdef RSX_TEX_AVX2
        for (; x + 64u <= n; x += 64u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m256i v0 = _mm256_loadu_si256((const __m256i*)(sp));
            const __m256i v1 = _mm256_loadu_si256((const __m256i*)(sp + 32u));
            const __m256i v2 = _mm256_loadu_si256((const __m256i*)(sp + 64u));
            const __m256i v3 = _mm256_loadu_si256((const __m256i*)(sp + 96u));
            _mm256_storeu_si256((__m256i*)(dp),
                _mm256_or_si256(_mm256_shuffle_epi8(v0, shuf256), am256));
            _mm256_storeu_si256((__m256i*)(dp + 32u),
                _mm256_or_si256(_mm256_shuffle_epi8(v1, shuf256), am256));
            _mm256_storeu_si256((__m256i*)(dp + 64u),
                _mm256_or_si256(_mm256_shuffle_epi8(v2, shuf256), am256));
            _mm256_storeu_si256((__m256i*)(dp + 96u),
                _mm256_or_si256(_mm256_shuffle_epi8(v3, shuf256), am256));
            const __m256i w0 = _mm256_loadu_si256((const __m256i*)(sp + 128u));
            const __m256i w1 = _mm256_loadu_si256((const __m256i*)(sp + 160u));
            const __m256i w2 = _mm256_loadu_si256((const __m256i*)(sp + 192u));
            const __m256i w3 = _mm256_loadu_si256((const __m256i*)(sp + 224u));
            _mm256_storeu_si256((__m256i*)(dp + 128u),
                _mm256_or_si256(_mm256_shuffle_epi8(w0, shuf256), am256));
            _mm256_storeu_si256((__m256i*)(dp + 160u),
                _mm256_or_si256(_mm256_shuffle_epi8(w1, shuf256), am256));
            _mm256_storeu_si256((__m256i*)(dp + 192u),
                _mm256_or_si256(_mm256_shuffle_epi8(w2, shuf256), am256));
            _mm256_storeu_si256((__m256i*)(dp + 224u),
                _mm256_or_si256(_mm256_shuffle_epi8(w3, shuf256), am256));
        }
        for (; x + 32u <= n; x += 32u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m256i v0 = _mm256_loadu_si256((const __m256i*)(sp));
            const __m256i v1 = _mm256_loadu_si256((const __m256i*)(sp + 32u));
            const __m256i v2 = _mm256_loadu_si256((const __m256i*)(sp + 64u));
            const __m256i v3 = _mm256_loadu_si256((const __m256i*)(sp + 96u));
            _mm256_storeu_si256((__m256i*)(dp),
                _mm256_or_si256(_mm256_shuffle_epi8(v0, shuf256), am256));
            _mm256_storeu_si256((__m256i*)(dp + 32u),
                _mm256_or_si256(_mm256_shuffle_epi8(v1, shuf256), am256));
            _mm256_storeu_si256((__m256i*)(dp + 64u),
                _mm256_or_si256(_mm256_shuffle_epi8(v2, shuf256), am256));
            _mm256_storeu_si256((__m256i*)(dp + 96u),
                _mm256_or_si256(_mm256_shuffle_epi8(v3, shuf256), am256));
        }
        for (; x + 16u <= n; x += 16u) {
            const __m256i v0 = _mm256_loadu_si256((const __m256i*)(sr + (size_t)x * 4u));
            const __m256i v1 = _mm256_loadu_si256((const __m256i*)(sr + (size_t)x * 4u + 32u));
            _mm256_storeu_si256((__m256i*)(d + (size_t)x * 4u),
                _mm256_or_si256(_mm256_shuffle_epi8(v0, shuf256), am256));
            _mm256_storeu_si256((__m256i*)(d + (size_t)x * 4u + 32u),
                _mm256_or_si256(_mm256_shuffle_epi8(v1, shuf256), am256));
        }
        for (; x + 8u <= n; x += 8u) {
            const __m256i v = _mm256_loadu_si256((const __m256i*)(sr + (size_t)x * 4u));
            _mm256_storeu_si256((__m256i*)(d + (size_t)x * 4u),
                _mm256_or_si256(_mm256_shuffle_epi8(v, shuf256), am256));
        }
#endif
#ifdef RSX_TEX_NEON
        for (; x + 32u <= n; x += 32u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const uint8x16_t a0 = vorrq_u8(vqtbl1q_u8(vld1q_u8(sp),        shuf_n), am_n);
            const uint8x16_t a1 = vorrq_u8(vqtbl1q_u8(vld1q_u8(sp + 16u),  shuf_n), am_n);
            const uint8x16_t a2 = vorrq_u8(vqtbl1q_u8(vld1q_u8(sp + 32u),  shuf_n), am_n);
            const uint8x16_t a3 = vorrq_u8(vqtbl1q_u8(vld1q_u8(sp + 48u),  shuf_n), am_n);
            const uint8x16_t b0 = vorrq_u8(vqtbl1q_u8(vld1q_u8(sp + 64u),  shuf_n), am_n);
            const uint8x16_t b1 = vorrq_u8(vqtbl1q_u8(vld1q_u8(sp + 80u),  shuf_n), am_n);
            const uint8x16_t b2 = vorrq_u8(vqtbl1q_u8(vld1q_u8(sp + 96u),  shuf_n), am_n);
            const uint8x16_t b3 = vorrq_u8(vqtbl1q_u8(vld1q_u8(sp + 112u), shuf_n), am_n);
            vst1q_u8(dp,        a0);
            vst1q_u8(dp + 16u,  a1);
            vst1q_u8(dp + 32u,  a2);
            vst1q_u8(dp + 48u,  a3);
            vst1q_u8(dp + 64u,  b0);
            vst1q_u8(dp + 80u,  b1);
            vst1q_u8(dp + 96u,  b2);
            vst1q_u8(dp + 112u, b3);
        }
        for (; x + 16u <= n; x += 16u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            vst1q_u8(dp,        vorrq_u8(vqtbl1q_u8(vld1q_u8(sp),        shuf_n), am_n));
            vst1q_u8(dp + 16u,  vorrq_u8(vqtbl1q_u8(vld1q_u8(sp + 16u),  shuf_n), am_n));
            vst1q_u8(dp + 32u,  vorrq_u8(vqtbl1q_u8(vld1q_u8(sp + 32u),  shuf_n), am_n));
            vst1q_u8(dp + 48u,  vorrq_u8(vqtbl1q_u8(vld1q_u8(sp + 48u),  shuf_n), am_n));
        }
        for (; x + 8u <= n; x += 8u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            vst1q_u8(dp,       vorrq_u8(vqtbl1q_u8(vld1q_u8(sp),       shuf_n), am_n));
            vst1q_u8(dp + 16u, vorrq_u8(vqtbl1q_u8(vld1q_u8(sp + 16u), shuf_n), am_n));
        }
        for (; x + 4u <= n; x += 4u) {
            vst1q_u8(d + (size_t)x * 4u,
                     vorrq_u8(vqtbl1q_u8(vld1q_u8(sr + (size_t)x * 4u), shuf_n), am_n));
        }
#endif
#ifdef RSX_TEX_SSSE3
        for (; x + 32u <= n; x += 32u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m128i a0 = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sp)),        shuf128), am128);
            const __m128i a1 = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sp + 16u)),  shuf128), am128);
            const __m128i a2 = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sp + 32u)),  shuf128), am128);
            const __m128i a3 = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sp + 48u)),  shuf128), am128);
            const __m128i b0 = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sp + 64u)),  shuf128), am128);
            const __m128i b1 = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sp + 80u)),  shuf128), am128);
            const __m128i b2 = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sp + 96u)),  shuf128), am128);
            const __m128i b3 = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sp + 112u)), shuf128), am128);
            _mm_storeu_si128((__m128i*)(dp),        a0);
            _mm_storeu_si128((__m128i*)(dp + 16u),  a1);
            _mm_storeu_si128((__m128i*)(dp + 32u),  a2);
            _mm_storeu_si128((__m128i*)(dp + 48u),  a3);
            _mm_storeu_si128((__m128i*)(dp + 64u),  b0);
            _mm_storeu_si128((__m128i*)(dp + 80u),  b1);
            _mm_storeu_si128((__m128i*)(dp + 96u),  b2);
            _mm_storeu_si128((__m128i*)(dp + 112u), b3);
        }
        for (; x + 16u <= n; x += 16u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m128i v0 = _mm_loadu_si128((const __m128i*)(sp));
            const __m128i v1 = _mm_loadu_si128((const __m128i*)(sp + 16u));
            const __m128i v2 = _mm_loadu_si128((const __m128i*)(sp + 32u));
            const __m128i v3 = _mm_loadu_si128((const __m128i*)(sp + 48u));
            _mm_storeu_si128((__m128i*)(dp),       _mm_or_si128(_mm_shuffle_epi8(v0, shuf128), am128));
            _mm_storeu_si128((__m128i*)(dp + 16u), _mm_or_si128(_mm_shuffle_epi8(v1, shuf128), am128));
            _mm_storeu_si128((__m128i*)(dp + 32u), _mm_or_si128(_mm_shuffle_epi8(v2, shuf128), am128));
            _mm_storeu_si128((__m128i*)(dp + 48u), _mm_or_si128(_mm_shuffle_epi8(v3, shuf128), am128));
        }
        for (; x + 8u <= n; x += 8u) {
            const u8* sp = sr + (size_t)x * 4u;
            u8* dp = d + (size_t)x * 4u;
            const __m128i v0 = _mm_loadu_si128((const __m128i*)(sp));
            const __m128i v1 = _mm_loadu_si128((const __m128i*)(sp + 16u));
            _mm_storeu_si128((__m128i*)(dp),       _mm_or_si128(_mm_shuffle_epi8(v0, shuf128), am128));
            _mm_storeu_si128((__m128i*)(dp + 16u), _mm_or_si128(_mm_shuffle_epi8(v1, shuf128), am128));
        }
        for (; x + 4u <= n; x += 4u) {
            const __m128i v = _mm_loadu_si128((const __m128i*)(sr + (size_t)x * 4u));
            _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u),
                _mm_or_si128(_mm_shuffle_epi8(v, shuf128), am128));
        }
#endif
#if defined(RSX_TEX_SSE2) && !defined(RSX_TEX_SSSE3)
        x = rsx_linear32_rotate_sse2_span(d, sr, x, n, amask);
#endif
        for (; x < n; x++) {
            u32 v;
            memcpy(&v, sr + (size_t)x * 4u, 4);
            v = ((v >> 8) | (v << 24)) | amask;
            memcpy(d + (size_t)x * 4u, &v, 4);
        }
    }
}

static void rsx_decode_linear32_argb(u8* d, u32 dst_pitch,
                                     const u8* src, u32 src_row_bytes,
                                     u32 w, u32 h, u32 amask, int argb_as_rgba)
{
    const size_t row_bytes = (size_t)w * 4u;
    if (dst_pitch == row_bytes && src_row_bytes == row_bytes &&
        (u64)w * (u64)h <= 0xFFFFFFFFull) {
        rsx_decode_linear32_argb_span(d, src, w * h, amask, argb_as_rgba);
        return;
    }
    for (u32 y = 0; y < h; y++)
        rsx_decode_linear32_argb_span(d + (size_t)y * dst_pitch,
                                      src + (size_t)y * src_row_bytes,
                                      w, amask, argb_as_rgba);
}

/* Byte-swap every 16-bit word in `nbytes` (even) from `src` to `dst`. */
static void rsx_bswap16_span(u8* d, const u8* s, size_t nbytes)
{
    size_t i = 0;
#ifdef RSX_TEX_AVX2
    const __m256i shuf256 = _mm256_setr_epi8(
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14,
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14);
    for (; i + 128u <= nbytes; i += 128u) {
        const __m256i v0 = _mm256_loadu_si256((const __m256i*)(s + i));
        const __m256i v1 = _mm256_loadu_si256((const __m256i*)(s + i + 32u));
        const __m256i v2 = _mm256_loadu_si256((const __m256i*)(s + i + 64u));
        const __m256i v3 = _mm256_loadu_si256((const __m256i*)(s + i + 96u));
        _mm256_storeu_si256((__m256i*)(d + i),        _mm256_shuffle_epi8(v0, shuf256));
        _mm256_storeu_si256((__m256i*)(d + i + 32u),  _mm256_shuffle_epi8(v1, shuf256));
        _mm256_storeu_si256((__m256i*)(d + i + 64u),  _mm256_shuffle_epi8(v2, shuf256));
        _mm256_storeu_si256((__m256i*)(d + i + 96u),  _mm256_shuffle_epi8(v3, shuf256));
    }
    for (; i + 64u <= nbytes; i += 64u) {
        const __m256i v0 = _mm256_loadu_si256((const __m256i*)(s + i));
        const __m256i v1 = _mm256_loadu_si256((const __m256i*)(s + i + 32u));
        _mm256_storeu_si256((__m256i*)(d + i), _mm256_shuffle_epi8(v0, shuf256));
        _mm256_storeu_si256((__m256i*)(d + i + 32u), _mm256_shuffle_epi8(v1, shuf256));
    }
    for (; i + 32u <= nbytes; i += 32u) {
        const __m256i v = _mm256_loadu_si256((const __m256i*)(s + i));
        _mm256_storeu_si256((__m256i*)(d + i), _mm256_shuffle_epi8(v, shuf256));
    }
#endif
#ifdef RSX_TEX_NEON
    for (; i + 128u <= nbytes; i += 128u) {
        const uint8x16_t v0 = vrev16q_u8(vld1q_u8(s + i));
        const uint8x16_t v1 = vrev16q_u8(vld1q_u8(s + i + 16u));
        const uint8x16_t v2 = vrev16q_u8(vld1q_u8(s + i + 32u));
        const uint8x16_t v3 = vrev16q_u8(vld1q_u8(s + i + 48u));
        const uint8x16_t v4 = vrev16q_u8(vld1q_u8(s + i + 64u));
        const uint8x16_t v5 = vrev16q_u8(vld1q_u8(s + i + 80u));
        const uint8x16_t v6 = vrev16q_u8(vld1q_u8(s + i + 96u));
        const uint8x16_t v7 = vrev16q_u8(vld1q_u8(s + i + 112u));
        vst1q_u8(d + i,        v0);
        vst1q_u8(d + i + 16u,  v1);
        vst1q_u8(d + i + 32u,  v2);
        vst1q_u8(d + i + 48u,  v3);
        vst1q_u8(d + i + 64u,  v4);
        vst1q_u8(d + i + 80u,  v5);
        vst1q_u8(d + i + 96u,  v6);
        vst1q_u8(d + i + 112u, v7);
    }
    for (; i + 64u <= nbytes; i += 64u) {
        vst1q_u8(d + i,        vrev16q_u8(vld1q_u8(s + i)));
        vst1q_u8(d + i + 16u,  vrev16q_u8(vld1q_u8(s + i + 16u)));
        vst1q_u8(d + i + 32u,  vrev16q_u8(vld1q_u8(s + i + 32u)));
        vst1q_u8(d + i + 48u,  vrev16q_u8(vld1q_u8(s + i + 48u)));
    }
    for (; i + 32u <= nbytes; i += 32u) {
        vst1q_u8(d + i,       vrev16q_u8(vld1q_u8(s + i)));
        vst1q_u8(d + i + 16u, vrev16q_u8(vld1q_u8(s + i + 16u)));
    }
    for (; i + 16u <= nbytes; i += 16u)
        vst1q_u8(d + i, vrev16q_u8(vld1q_u8(s + i)));
#endif
#ifdef RSX_TEX_SSSE3
    const __m128i shuf128 = _mm_setr_epi8(
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14);
    for (; i + 128u <= nbytes; i += 128u) {
        const __m128i v0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(s + i)),        shuf128);
        const __m128i v1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(s + i + 16u)),  shuf128);
        const __m128i v2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(s + i + 32u)),  shuf128);
        const __m128i v3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(s + i + 48u)),  shuf128);
        const __m128i v4 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(s + i + 64u)),  shuf128);
        const __m128i v5 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(s + i + 80u)),  shuf128);
        const __m128i v6 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(s + i + 96u)),  shuf128);
        const __m128i v7 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(s + i + 112u)), shuf128);
        _mm_storeu_si128((__m128i*)(d + i),        v0);
        _mm_storeu_si128((__m128i*)(d + i + 16u),  v1);
        _mm_storeu_si128((__m128i*)(d + i + 32u),  v2);
        _mm_storeu_si128((__m128i*)(d + i + 48u),  v3);
        _mm_storeu_si128((__m128i*)(d + i + 64u),  v4);
        _mm_storeu_si128((__m128i*)(d + i + 80u),  v5);
        _mm_storeu_si128((__m128i*)(d + i + 96u),  v6);
        _mm_storeu_si128((__m128i*)(d + i + 112u), v7);
    }
    for (; i + 64u <= nbytes; i += 64u) {
        const __m128i v0 = _mm_loadu_si128((const __m128i*)(s + i));
        const __m128i v1 = _mm_loadu_si128((const __m128i*)(s + i + 16u));
        const __m128i v2 = _mm_loadu_si128((const __m128i*)(s + i + 32u));
        const __m128i v3 = _mm_loadu_si128((const __m128i*)(s + i + 48u));
        _mm_storeu_si128((__m128i*)(d + i),       _mm_shuffle_epi8(v0, shuf128));
        _mm_storeu_si128((__m128i*)(d + i + 16u), _mm_shuffle_epi8(v1, shuf128));
        _mm_storeu_si128((__m128i*)(d + i + 32u), _mm_shuffle_epi8(v2, shuf128));
        _mm_storeu_si128((__m128i*)(d + i + 48u), _mm_shuffle_epi8(v3, shuf128));
    }
    for (; i + 32u <= nbytes; i += 32u) {
        const __m128i v0 = _mm_loadu_si128((const __m128i*)(s + i));
        const __m128i v1 = _mm_loadu_si128((const __m128i*)(s + i + 16u));
        _mm_storeu_si128((__m128i*)(d + i),       _mm_shuffle_epi8(v0, shuf128));
        _mm_storeu_si128((__m128i*)(d + i + 16u), _mm_shuffle_epi8(v1, shuf128));
    }
    for (; i + 16u <= nbytes; i += 16u) {
        const __m128i v = _mm_loadu_si128((const __m128i*)(s + i));
        _mm_storeu_si128((__m128i*)(d + i), _mm_shuffle_epi8(v, shuf128));
    }
#endif
#if defined(RSX_TEX_SSE2) && !defined(RSX_TEX_SSSE3)
    for (; i + 128u <= nbytes; i += 128u) {
        const __m128i v0 = rsx_bswap16x8_sse2(_mm_loadu_si128((const __m128i*)(s + i)));
        const __m128i v1 = rsx_bswap16x8_sse2(_mm_loadu_si128((const __m128i*)(s + i + 16u)));
        const __m128i v2 = rsx_bswap16x8_sse2(_mm_loadu_si128((const __m128i*)(s + i + 32u)));
        const __m128i v3 = rsx_bswap16x8_sse2(_mm_loadu_si128((const __m128i*)(s + i + 48u)));
        const __m128i v4 = rsx_bswap16x8_sse2(_mm_loadu_si128((const __m128i*)(s + i + 64u)));
        const __m128i v5 = rsx_bswap16x8_sse2(_mm_loadu_si128((const __m128i*)(s + i + 80u)));
        const __m128i v6 = rsx_bswap16x8_sse2(_mm_loadu_si128((const __m128i*)(s + i + 96u)));
        const __m128i v7 = rsx_bswap16x8_sse2(_mm_loadu_si128((const __m128i*)(s + i + 112u)));
        _mm_storeu_si128((__m128i*)(d + i), v0);
        _mm_storeu_si128((__m128i*)(d + i + 16u), v1);
        _mm_storeu_si128((__m128i*)(d + i + 32u), v2);
        _mm_storeu_si128((__m128i*)(d + i + 48u), v3);
        _mm_storeu_si128((__m128i*)(d + i + 64u), v4);
        _mm_storeu_si128((__m128i*)(d + i + 80u), v5);
        _mm_storeu_si128((__m128i*)(d + i + 96u), v6);
        _mm_storeu_si128((__m128i*)(d + i + 112u), v7);
    }
    for (; i + 64u <= nbytes; i += 64u) {
        const __m128i v0 = rsx_bswap16x8_sse2(_mm_loadu_si128((const __m128i*)(s + i)));
        const __m128i v1 = rsx_bswap16x8_sse2(_mm_loadu_si128((const __m128i*)(s + i + 16u)));
        const __m128i v2 = rsx_bswap16x8_sse2(_mm_loadu_si128((const __m128i*)(s + i + 32u)));
        const __m128i v3 = rsx_bswap16x8_sse2(_mm_loadu_si128((const __m128i*)(s + i + 48u)));
        _mm_storeu_si128((__m128i*)(d + i), v0);
        _mm_storeu_si128((__m128i*)(d + i + 16u), v1);
        _mm_storeu_si128((__m128i*)(d + i + 32u), v2);
        _mm_storeu_si128((__m128i*)(d + i + 48u), v3);
    }
    for (; i + 32u <= nbytes; i += 32u) {
        const __m128i v0 = rsx_bswap16x8_sse2(_mm_loadu_si128((const __m128i*)(s + i)));
        const __m128i v1 = rsx_bswap16x8_sse2(_mm_loadu_si128((const __m128i*)(s + i + 16u)));
        _mm_storeu_si128((__m128i*)(d + i), v0);
        _mm_storeu_si128((__m128i*)(d + i + 16u), v1);
    }
    for (; i + 16u <= nbytes; i += 16u) {
        _mm_storeu_si128((__m128i*)(d + i),
            rsx_bswap16x8_sse2(_mm_loadu_si128((const __m128i*)(s + i))));
    }
#endif
    for (; i + 16u <= nbytes; i += 16u) {
        u64 v0, v1;
        memcpy(&v0, s + i, 8);
        memcpy(&v1, s + i + 8u, 8);
        v0 = rsx_bswap16x4_word(v0);
        v1 = rsx_bswap16x4_word(v1);
        memcpy(d + i, &v0, 8);
        memcpy(d + i + 8u, &v1, 8);
    }
    for (; i + 8u <= nbytes; i += 8u) {
        u64 v;
        memcpy(&v, s + i, 8);
        v = rsx_bswap16x4_word(v);
        memcpy(d + i, &v, 8);
    }
    for (; i + 2u <= nbytes; i += 2u) {
        const u8 b0 = s[i], b1 = s[i + 1u];
        d[i] = b1;
        d[i + 1u] = b0;
    }
}

/* Byte-swap every 32-bit word in `nbytes` (multiple of 4) from `src` to `dst`. */
static void rsx_bswap32_span(u8* d, const u8* s, size_t nbytes)
{
    size_t i = 0;
#ifdef RSX_TEX_AVX2
    const __m256i shuf256 = _mm256_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12,
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
    for (; i + 128u <= nbytes; i += 128u) {
        const __m256i v0 = _mm256_loadu_si256((const __m256i*)(s + i));
        const __m256i v1 = _mm256_loadu_si256((const __m256i*)(s + i + 32u));
        const __m256i v2 = _mm256_loadu_si256((const __m256i*)(s + i + 64u));
        const __m256i v3 = _mm256_loadu_si256((const __m256i*)(s + i + 96u));
        _mm256_storeu_si256((__m256i*)(d + i),        _mm256_shuffle_epi8(v0, shuf256));
        _mm256_storeu_si256((__m256i*)(d + i + 32u),  _mm256_shuffle_epi8(v1, shuf256));
        _mm256_storeu_si256((__m256i*)(d + i + 64u),  _mm256_shuffle_epi8(v2, shuf256));
        _mm256_storeu_si256((__m256i*)(d + i + 96u),  _mm256_shuffle_epi8(v3, shuf256));
    }
    for (; i + 64u <= nbytes; i += 64u) {
        const __m256i v0 = _mm256_loadu_si256((const __m256i*)(s + i));
        const __m256i v1 = _mm256_loadu_si256((const __m256i*)(s + i + 32u));
        _mm256_storeu_si256((__m256i*)(d + i), _mm256_shuffle_epi8(v0, shuf256));
        _mm256_storeu_si256((__m256i*)(d + i + 32u), _mm256_shuffle_epi8(v1, shuf256));
    }
    for (; i + 32u <= nbytes; i += 32u) {
        const __m256i v = _mm256_loadu_si256((const __m256i*)(s + i));
        _mm256_storeu_si256((__m256i*)(d + i), _mm256_shuffle_epi8(v, shuf256));
    }
#endif
#ifdef RSX_TEX_NEON
    for (; i + 128u <= nbytes; i += 128u) {
        const uint8x16_t v0 = vrev32q_u8(vld1q_u8(s + i));
        const uint8x16_t v1 = vrev32q_u8(vld1q_u8(s + i + 16u));
        const uint8x16_t v2 = vrev32q_u8(vld1q_u8(s + i + 32u));
        const uint8x16_t v3 = vrev32q_u8(vld1q_u8(s + i + 48u));
        const uint8x16_t v4 = vrev32q_u8(vld1q_u8(s + i + 64u));
        const uint8x16_t v5 = vrev32q_u8(vld1q_u8(s + i + 80u));
        const uint8x16_t v6 = vrev32q_u8(vld1q_u8(s + i + 96u));
        const uint8x16_t v7 = vrev32q_u8(vld1q_u8(s + i + 112u));
        vst1q_u8(d + i,        v0);
        vst1q_u8(d + i + 16u,  v1);
        vst1q_u8(d + i + 32u,  v2);
        vst1q_u8(d + i + 48u,  v3);
        vst1q_u8(d + i + 64u,  v4);
        vst1q_u8(d + i + 80u,  v5);
        vst1q_u8(d + i + 96u,  v6);
        vst1q_u8(d + i + 112u, v7);
    }
    for (; i + 64u <= nbytes; i += 64u) {
        vst1q_u8(d + i,        vrev32q_u8(vld1q_u8(s + i)));
        vst1q_u8(d + i + 16u,  vrev32q_u8(vld1q_u8(s + i + 16u)));
        vst1q_u8(d + i + 32u,  vrev32q_u8(vld1q_u8(s + i + 32u)));
        vst1q_u8(d + i + 48u,  vrev32q_u8(vld1q_u8(s + i + 48u)));
    }
    for (; i + 32u <= nbytes; i += 32u) {
        vst1q_u8(d + i,       vrev32q_u8(vld1q_u8(s + i)));
        vst1q_u8(d + i + 16u, vrev32q_u8(vld1q_u8(s + i + 16u)));
    }
    for (; i + 16u <= nbytes; i += 16u)
        vst1q_u8(d + i, vrev32q_u8(vld1q_u8(s + i)));
#endif
#ifdef RSX_TEX_SSSE3
    const __m128i shuf128 = _mm_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
    for (; i + 128u <= nbytes; i += 128u) {
        const __m128i v0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(s + i)),        shuf128);
        const __m128i v1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(s + i + 16u)),  shuf128);
        const __m128i v2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(s + i + 32u)),  shuf128);
        const __m128i v3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(s + i + 48u)),  shuf128);
        const __m128i v4 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(s + i + 64u)),  shuf128);
        const __m128i v5 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(s + i + 80u)),  shuf128);
        const __m128i v6 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(s + i + 96u)),  shuf128);
        const __m128i v7 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(s + i + 112u)), shuf128);
        _mm_storeu_si128((__m128i*)(d + i),        v0);
        _mm_storeu_si128((__m128i*)(d + i + 16u),  v1);
        _mm_storeu_si128((__m128i*)(d + i + 32u),  v2);
        _mm_storeu_si128((__m128i*)(d + i + 48u),  v3);
        _mm_storeu_si128((__m128i*)(d + i + 64u),  v4);
        _mm_storeu_si128((__m128i*)(d + i + 80u),  v5);
        _mm_storeu_si128((__m128i*)(d + i + 96u),  v6);
        _mm_storeu_si128((__m128i*)(d + i + 112u), v7);
    }
    for (; i + 64u <= nbytes; i += 64u) {
        const __m128i v0 = _mm_loadu_si128((const __m128i*)(s + i));
        const __m128i v1 = _mm_loadu_si128((const __m128i*)(s + i + 16u));
        const __m128i v2 = _mm_loadu_si128((const __m128i*)(s + i + 32u));
        const __m128i v3 = _mm_loadu_si128((const __m128i*)(s + i + 48u));
        _mm_storeu_si128((__m128i*)(d + i),       _mm_shuffle_epi8(v0, shuf128));
        _mm_storeu_si128((__m128i*)(d + i + 16u), _mm_shuffle_epi8(v1, shuf128));
        _mm_storeu_si128((__m128i*)(d + i + 32u), _mm_shuffle_epi8(v2, shuf128));
        _mm_storeu_si128((__m128i*)(d + i + 48u), _mm_shuffle_epi8(v3, shuf128));
    }
    for (; i + 32u <= nbytes; i += 32u) {
        const __m128i v0 = _mm_loadu_si128((const __m128i*)(s + i));
        const __m128i v1 = _mm_loadu_si128((const __m128i*)(s + i + 16u));
        _mm_storeu_si128((__m128i*)(d + i),       _mm_shuffle_epi8(v0, shuf128));
        _mm_storeu_si128((__m128i*)(d + i + 16u), _mm_shuffle_epi8(v1, shuf128));
    }
    for (; i + 16u <= nbytes; i += 16u) {
        const __m128i v = _mm_loadu_si128((const __m128i*)(s + i));
        _mm_storeu_si128((__m128i*)(d + i), _mm_shuffle_epi8(v, shuf128));
    }
#endif
#if defined(RSX_TEX_SSE2) && !defined(RSX_TEX_SSSE3)
    for (; i + 128u <= nbytes; i += 128u) {
        const __m128i v0 = rsx_bswap32x4_sse2(_mm_loadu_si128((const __m128i*)(s + i)));
        const __m128i v1 = rsx_bswap32x4_sse2(_mm_loadu_si128((const __m128i*)(s + i + 16u)));
        const __m128i v2 = rsx_bswap32x4_sse2(_mm_loadu_si128((const __m128i*)(s + i + 32u)));
        const __m128i v3 = rsx_bswap32x4_sse2(_mm_loadu_si128((const __m128i*)(s + i + 48u)));
        const __m128i v4 = rsx_bswap32x4_sse2(_mm_loadu_si128((const __m128i*)(s + i + 64u)));
        const __m128i v5 = rsx_bswap32x4_sse2(_mm_loadu_si128((const __m128i*)(s + i + 80u)));
        const __m128i v6 = rsx_bswap32x4_sse2(_mm_loadu_si128((const __m128i*)(s + i + 96u)));
        const __m128i v7 = rsx_bswap32x4_sse2(_mm_loadu_si128((const __m128i*)(s + i + 112u)));
        _mm_storeu_si128((__m128i*)(d + i), v0);
        _mm_storeu_si128((__m128i*)(d + i + 16u), v1);
        _mm_storeu_si128((__m128i*)(d + i + 32u), v2);
        _mm_storeu_si128((__m128i*)(d + i + 48u), v3);
        _mm_storeu_si128((__m128i*)(d + i + 64u), v4);
        _mm_storeu_si128((__m128i*)(d + i + 80u), v5);
        _mm_storeu_si128((__m128i*)(d + i + 96u), v6);
        _mm_storeu_si128((__m128i*)(d + i + 112u), v7);
    }
    for (; i + 64u <= nbytes; i += 64u) {
        const __m128i v0 = rsx_bswap32x4_sse2(_mm_loadu_si128((const __m128i*)(s + i)));
        const __m128i v1 = rsx_bswap32x4_sse2(_mm_loadu_si128((const __m128i*)(s + i + 16u)));
        const __m128i v2 = rsx_bswap32x4_sse2(_mm_loadu_si128((const __m128i*)(s + i + 32u)));
        const __m128i v3 = rsx_bswap32x4_sse2(_mm_loadu_si128((const __m128i*)(s + i + 48u)));
        _mm_storeu_si128((__m128i*)(d + i), v0);
        _mm_storeu_si128((__m128i*)(d + i + 16u), v1);
        _mm_storeu_si128((__m128i*)(d + i + 32u), v2);
        _mm_storeu_si128((__m128i*)(d + i + 48u), v3);
    }
    for (; i + 32u <= nbytes; i += 32u) {
        const __m128i v0 = rsx_bswap32x4_sse2(_mm_loadu_si128((const __m128i*)(s + i)));
        const __m128i v1 = rsx_bswap32x4_sse2(_mm_loadu_si128((const __m128i*)(s + i + 16u)));
        _mm_storeu_si128((__m128i*)(d + i), v0);
        _mm_storeu_si128((__m128i*)(d + i + 16u), v1);
    }
    for (; i + 16u <= nbytes; i += 16u) {
        _mm_storeu_si128((__m128i*)(d + i),
            rsx_bswap32x4_sse2(_mm_loadu_si128((const __m128i*)(s + i))));
    }
#endif
    for (; i + 16u <= nbytes; i += 16u) {
        u64 v0, v1;
        memcpy(&v0, s + i, 8);
        memcpy(&v1, s + i + 8u, 8);
        v0 = rsx_bswap32x2_word(v0);
        v1 = rsx_bswap32x2_word(v1);
        memcpy(d + i, &v0, 8);
        memcpy(d + i + 8u, &v1, 8);
    }
    for (; i + 8u <= nbytes; i += 8u) {
        u64 v;
        memcpy(&v, s + i, 8);
        v = rsx_bswap32x2_word(v);
        memcpy(d + i, &v, 8);
    }
    for (; i + 4u <= nbytes; i += 4u) {
        u32 v;
        memcpy(&v, s + i, 4);
        v = rsx_bswap32_word(v);
        memcpy(d + i, &v, 4);
    }
}

#ifdef RSX_TEX_SSSE3
/* Exact packed-16bit -> RGBA8 vector kernels.
 * Verified bit-identical to expand5(v) = (v * 255) / 31, expand6(v) = (v * 255) / 63,
 * and expand4(v) = v * 17 across every input value:
 *   expand5: mulhi_epu16(v << 9, 1053), mulhi_epu16(v << 6, 8424),
 *            mulhi_epu16(v << 5, 16847), (mullo_epi16(v, 2106)) >> 8
 *   expand6: mulhi_epu16(v << 5, 8290)
 * Output: *lo = RGBA for texels 0..3, *hi = RGBA for texels 4..7. */
static inline void rsx_unpack_8x_packed16_sse(u32 basef, __m128i raw,
                                              __m128i* lo_out, __m128i* hi_out)
{
    __m128i rg, ba;
    const __m128i ff00 = _mm_set1_epi16((short)0xFF00);
    if (basef == 0x83u) {
        /* A4R4G4B4 directly from big-endian bytes (b0 = A|R, b1 = G|B): no bswap16. */
        const __m128i m0f = _mm_set1_epi16(0x000F);
        const __m128i mf000 = _mm_set1_epi16((short)0xF000);
        const __m128i rn = _mm_and_si128(raw, m0f);
        const __m128i r  = _mm_or_si128(rn, _mm_slli_epi16(rn, 4));
        const __m128i g0 = _mm_and_si128(raw, mf000);
        const __m128i gh = _mm_or_si128(g0, _mm_srli_epi16(g0, 4));
        const __m128i bn = _mm_and_si128(_mm_srli_epi16(raw, 8), m0f);
        const __m128i b  = _mm_or_si128(bn, _mm_slli_epi16(bn, 4));
        const __m128i a0 = _mm_and_si128(_mm_slli_epi16(raw, 8), mf000);
        const __m128i ah = _mm_or_si128(a0, _mm_srli_epi16(a0, 4));
        rg = _mm_or_si128(r, gh);
        ba = _mm_or_si128(b, ah);
    } else {
        const __m128i bs16 = _mm_setr_epi8(
            1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14);
        const __m128i v = _mm_shuffle_epi8(raw, bs16);
        const __m128i c1053 = _mm_set1_epi16(1053);
        const __m128i c2106 = _mm_set1_epi16(2106);
        if (basef == 0x84u) {
            /* R5G6B5 */
            const __m128i r  = _mm_mulhi_epu16(_mm_srli_epi16(_mm_and_si128(v, _mm_set1_epi16((short)0xF800)), 2), c1053);
            const __m128i gh = _mm_slli_epi16(_mm_mulhi_epu16(_mm_and_si128(v, _mm_set1_epi16(0x07E0)), _mm_set1_epi16(8290)), 8);
            const __m128i b  = _mm_srli_epi16(_mm_mullo_epi16(_mm_and_si128(v, _mm_set1_epi16(0x001F)), c2106), 8);
            rg = _mm_or_si128(r, gh);
            ba = _mm_or_si128(b, ff00);
        } else if (basef == 0x97u) {
            /* R5G5B5A1 */
            const __m128i r  = _mm_mulhi_epu16(_mm_srli_epi16(_mm_and_si128(v, _mm_set1_epi16((short)0xF800)), 2), c1053);
            const __m128i gh = _mm_slli_epi16(_mm_mulhi_epu16(_mm_and_si128(v, _mm_set1_epi16(0x07C0)), _mm_set1_epi16(8424)), 8);
            const __m128i b  = _mm_srli_epi16(_mm_mullo_epi16(_mm_and_si128(_mm_srli_epi16(v, 1), _mm_set1_epi16(0x001F)), c2106), 8);
            const __m128i ah = _mm_and_si128(_mm_srai_epi16(_mm_slli_epi16(v, 15), 15), ff00);
            rg = _mm_or_si128(r, gh);
            ba = _mm_or_si128(b, ah);
        } else {
            /* 0x82 A1R5G5B5 / 0x9D D1R5G5B5 */
            const __m128i r  = _mm_mulhi_epu16(_mm_srli_epi16(_mm_and_si128(v, _mm_set1_epi16(0x7C00)), 1), c1053);
            const __m128i gh = _mm_slli_epi16(_mm_mulhi_epu16(_mm_and_si128(v, _mm_set1_epi16(0x03E0)), _mm_set1_epi16(16847)), 8);
            const __m128i b  = _mm_srli_epi16(_mm_mullo_epi16(_mm_and_si128(v, _mm_set1_epi16(0x001F)), c2106), 8);
            const __m128i ah = (basef == 0x9Du) ? ff00 : _mm_and_si128(_mm_srai_epi16(v, 15), ff00);
            rg = _mm_or_si128(r, gh);
            ba = _mm_or_si128(b, ah);
        }
    }
    *lo_out = _mm_unpacklo_epi16(rg, ba);
    *hi_out = _mm_unpackhi_epi16(rg, ba);
}

/* Y16_X16 (0x95) -> RGBA8 (Y, X, 0, 255), bit-identical to (be16*255 + 32767) / 65535
 * across the entire 16-bit input domain [0..65535]:
 *   q = mulhi_epu16(saturating_add(x, 128), 65281) >> 8
 * Byte-exact in 5 SIMD instructions (bswap16, paddusw, pmulhuw, pshufb, por). */
static inline __m128i rsx_y16x16_4x_sse(__m128i raw)
{
    const __m128i bs16 = _mm_setr_epi8(
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14);
    const __m128i pack_hi = _mm_setr_epi8(
        1, 3, -1, -1,  5, 7, -1, -1,  9, 11, -1, -1,  13, 15, -1, -1);
    const __m128i x = _mm_shuffle_epi8(raw, bs16);
    const __m128i hi = _mm_mulhi_epu16(
        _mm_adds_epu16(x, _mm_set1_epi16(128)),
        _mm_set1_epi16((short)65281));
    return _mm_or_si128(_mm_shuffle_epi8(hi, pack_hi),
                        _mm_set1_epi32((int)0xFF000000u));
}

static inline __m128i rsx_depth24_4x_sse(__m128i raw)
{
    const __m128i bs32 = _mm_setr_epi8(3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
    const __m128i d = _mm_srli_epi32(_mm_shuffle_epi8(raw, bs32), 8);
    return _mm_castps_si128(_mm_div_ps(_mm_cvtepi32_ps(d), _mm_set1_ps(16777215.0f)));
}
#endif

#if defined(RSX_TEX_SSE2) && !defined(RSX_TEX_SSSE3)
/* SSE2 baseline twin of rsx_unpack_8x_packed16_sse: identical arithmetic,
 * replacing only the pshufb byte swap with shift/or. */
static inline void rsx_unpack_8x_packed16_sse2(u32 basef, __m128i raw,
                                                __m128i* lo_out, __m128i* hi_out)
{
    __m128i rg, ba;
    const __m128i ff00 = _mm_set1_epi16((short)0xFF00);
    if (basef == 0x83u) {
        const __m128i m0f = _mm_set1_epi16(0x000F);
        const __m128i mf000 = _mm_set1_epi16((short)0xF000);
        const __m128i rn = _mm_and_si128(raw, m0f);
        const __m128i r  = _mm_or_si128(rn, _mm_slli_epi16(rn, 4));
        const __m128i g0 = _mm_and_si128(raw, mf000);
        const __m128i gh = _mm_or_si128(g0, _mm_srli_epi16(g0, 4));
        const __m128i bn = _mm_and_si128(_mm_srli_epi16(raw, 8), m0f);
        const __m128i b  = _mm_or_si128(bn, _mm_slli_epi16(bn, 4));
        const __m128i a0 = _mm_and_si128(_mm_slli_epi16(raw, 8), mf000);
        const __m128i ah = _mm_or_si128(a0, _mm_srli_epi16(a0, 4));
        rg = _mm_or_si128(r, gh);
        ba = _mm_or_si128(b, ah);
    } else {
        const __m128i v = rsx_bswap16x8_sse2(raw);
        const __m128i c1053 = _mm_set1_epi16(1053);
        const __m128i c2106 = _mm_set1_epi16(2106);
        if (basef == 0x84u) {
            const __m128i r  = _mm_mulhi_epu16(_mm_srli_epi16(_mm_and_si128(v, _mm_set1_epi16((short)0xF800)), 2), c1053);
            const __m128i gh = _mm_slli_epi16(_mm_mulhi_epu16(_mm_and_si128(v, _mm_set1_epi16(0x07E0)), _mm_set1_epi16(8290)), 8);
            const __m128i b  = _mm_srli_epi16(_mm_mullo_epi16(_mm_and_si128(v, _mm_set1_epi16(0x001F)), c2106), 8);
            rg = _mm_or_si128(r, gh);
            ba = _mm_or_si128(b, ff00);
        } else if (basef == 0x97u) {
            const __m128i r  = _mm_mulhi_epu16(_mm_srli_epi16(_mm_and_si128(v, _mm_set1_epi16((short)0xF800)), 2), c1053);
            const __m128i gh = _mm_slli_epi16(_mm_mulhi_epu16(_mm_and_si128(v, _mm_set1_epi16(0x07C0)), _mm_set1_epi16(8424)), 8);
            const __m128i b  = _mm_srli_epi16(_mm_mullo_epi16(_mm_and_si128(_mm_srli_epi16(v, 1), _mm_set1_epi16(0x001F)), c2106), 8);
            const __m128i ah = _mm_and_si128(_mm_srai_epi16(_mm_slli_epi16(v, 15), 15), ff00);
            rg = _mm_or_si128(r, gh);
            ba = _mm_or_si128(b, ah);
        } else {
            const __m128i r  = _mm_mulhi_epu16(_mm_srli_epi16(_mm_and_si128(v, _mm_set1_epi16(0x7C00)), 1), c1053);
            const __m128i gh = _mm_slli_epi16(_mm_mulhi_epu16(_mm_and_si128(v, _mm_set1_epi16(0x03E0)), _mm_set1_epi16(16847)), 8);
            const __m128i b  = _mm_srli_epi16(_mm_mullo_epi16(_mm_and_si128(v, _mm_set1_epi16(0x001F)), c2106), 8);
            const __m128i ah = (basef == 0x9Du) ? ff00 : _mm_and_si128(_mm_srai_epi16(v, 15), ff00);
            rg = _mm_or_si128(r, gh);
            ba = _mm_or_si128(b, ah);
        }
    }
    *lo_out = _mm_unpacklo_epi16(rg, ba);
    *hi_out = _mm_unpackhi_epi16(rg, ba);
}
/* Let the shared linear-packing macro below target the SSE2 unpacker. */
#define rsx_unpack_8x_packed16_sse rsx_unpack_8x_packed16_sse2
#endif

#ifdef RSX_TEX_AVX2
/* Exact packed-16bit -> RGBA8 for 16 texels.
 * Writes `lo0` (texels 0..3), `hi0` (texels 4..7), `lo1` (texels 8..11), `hi1` (texels 12..15),
 * or packed in-lane: `out_a` = [0..3 | 8..11], `out_b` = [4..7 | 12..15]. */
static inline void rsx_unpack_16x_packed16_avx2_inlane(u32 basef, __m256i raw,
                                                       __m256i* out_a, __m256i* out_b)
{
    __m256i rg, ba;
    const __m256i ff00 = _mm256_set1_epi16((short)0xFF00);
    if (basef == 0x83u) {
        const __m256i m0f = _mm256_set1_epi16(0x000F);
        const __m256i mf000 = _mm256_set1_epi16((short)0xF000);
        const __m256i rn = _mm256_and_si256(raw, m0f);
        const __m256i r  = _mm256_or_si256(rn, _mm256_slli_epi16(rn, 4));
        const __m256i g0 = _mm256_and_si256(raw, mf000);
        const __m256i gh = _mm256_or_si256(g0, _mm256_srli_epi16(g0, 4));
        const __m256i bn = _mm256_and_si256(_mm256_srli_epi16(raw, 8), m0f);
        const __m256i b  = _mm256_or_si256(bn, _mm256_slli_epi16(bn, 4));
        const __m256i a0 = _mm256_and_si256(_mm256_slli_epi16(raw, 8), mf000);
        const __m256i ah = _mm256_or_si256(a0, _mm256_srli_epi16(a0, 4));
        rg = _mm256_or_si256(r, gh);
        ba = _mm256_or_si256(b, ah);
    } else {
        const __m256i bs16 = _mm256_setr_epi8(
            1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14,
            1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14);
        const __m256i v = _mm256_shuffle_epi8(raw, bs16);
        const __m256i c1053 = _mm256_set1_epi16(1053);
        const __m256i c2106 = _mm256_set1_epi16(2106);
        if (basef == 0x84u) {
            const __m256i r  = _mm256_mulhi_epu16(_mm256_srli_epi16(_mm256_and_si256(v, _mm256_set1_epi16((short)0xF800)), 2), c1053);
            const __m256i gh = _mm256_slli_epi16(_mm256_mulhi_epu16(_mm256_and_si256(v, _mm256_set1_epi16(0x07E0)), _mm256_set1_epi16(8290)), 8);
            const __m256i b  = _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_and_si256(v, _mm256_set1_epi16(0x001F)), c2106), 8);
            rg = _mm256_or_si256(r, gh);
            ba = _mm256_or_si256(b, ff00);
        } else if (basef == 0x97u) {
            const __m256i r  = _mm256_mulhi_epu16(_mm256_srli_epi16(_mm256_and_si256(v, _mm256_set1_epi16((short)0xF800)), 2), c1053);
            const __m256i gh = _mm256_slli_epi16(_mm256_mulhi_epu16(_mm256_and_si256(v, _mm256_set1_epi16(0x07C0)), _mm256_set1_epi16(8424)), 8);
            const __m256i b  = _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 1), _mm256_set1_epi16(0x001F)), c2106), 8);
            const __m256i ah = _mm256_and_si256(_mm256_srai_epi16(_mm256_slli_epi16(v, 15), 15), ff00);
            rg = _mm256_or_si256(r, gh);
            ba = _mm256_or_si256(b, ah);
        } else {
            const __m256i r  = _mm256_mulhi_epu16(_mm256_srli_epi16(_mm256_and_si256(v, _mm256_set1_epi16(0x7C00)), 1), c1053);
            const __m256i gh = _mm256_slli_epi16(_mm256_mulhi_epu16(_mm256_and_si256(v, _mm256_set1_epi16(0x03E0)), _mm256_set1_epi16(16847)), 8);
            const __m256i b  = _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_and_si256(v, _mm256_set1_epi16(0x001F)), c2106), 8);
            const __m256i ah = (basef == 0x9Du) ? ff00 : _mm256_and_si256(_mm256_srai_epi16(v, 15), ff00);
            rg = _mm256_or_si256(r, gh);
            ba = _mm256_or_si256(b, ah);
        }
    }
    *out_a = _mm256_unpacklo_epi16(rg, ba);
    *out_b = _mm256_unpackhi_epi16(rg, ba);
}

static inline __m256i rsx_y16x16_8x_avx2(__m256i raw)
{
    const __m256i bs16 = _mm256_setr_epi8(
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14,
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14);
    const __m256i pack_hi = _mm256_setr_epi8(
        1, 3, -1, -1,  5, 7, -1, -1,  9, 11, -1, -1,  13, 15, -1, -1,
        1, 3, -1, -1,  5, 7, -1, -1,  9, 11, -1, -1,  13, 15, -1, -1);
    const __m256i x = _mm256_shuffle_epi8(raw, bs16);
    const __m256i hi = _mm256_mulhi_epu16(
        _mm256_adds_epu16(x, _mm256_set1_epi16(128)),
        _mm256_set1_epi16((short)65281));
    return _mm256_or_si256(_mm256_shuffle_epi8(hi, pack_hi),
                           _mm256_set1_epi32((int)0xFF000000u));
}

static inline __m256i rsx_depth24_8x_avx2(__m256i raw)
{
    const __m256i bs32 = _mm256_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12,
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
    const __m256i d = _mm256_srli_epi32(_mm256_shuffle_epi8(raw, bs32), 8);
    return _mm256_castps_si256(_mm256_div_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(16777215.0f)));
}
#endif

#ifdef RSX_TEX_NEON
/* Arithmetic expand5/expand6 are exact over the full 5/6-bit domains:
 *   floor(v * 255 / 31) == (v * 1053) >> 7            for v in [0, 31]
 *   floor(v * 255 / 63) == ((u32)v * 4145) >> 10      for v in [0, 63]
 * (1053 * 31 = 32643 fits u16; the 6-bit product uses a widening multiply.) */
static inline uint16x8_t rsx_expand5_8x_u16_neon(uint16x8_t v5)
{
    return vshrq_n_u16(vmulq_n_u16(v5, 1053u), 7);
}

static inline uint16x8_t rsx_expand6_8x_u16_neon(uint16x8_t v6)
{
    const uint32x4_t lo = vmull_n_u16(vget_low_u16(v6), 4145u);
    const uint32x4_t hi = vmull_n_u16(vget_high_u16(v6), 4145u);
    return vcombine_u16(vshrn_n_u32(lo, 10), vshrn_n_u32(hi, 10));
}

static inline void rsx_unpack_8x_packed16_neon(u32 basef, uint8x16_t raw,
                                                uint8x16_t* lo_out, uint8x16_t* hi_out)
{
    uint16x8_t rg, ba;
    if (basef == 0x83u) {
        /* A4R4G4B4 directly from big-endian bytes (b0 = A|R, b1 = G|B): no bswap16. */
        const uint16x8_t r0 = vreinterpretq_u16_u8(raw);
        const uint16x8_t m0f = vdupq_n_u16(0x000Fu);
        const uint16x8_t rn = vandq_u16(r0, m0f);
        const uint16x8_t an = vandq_u16(vshrq_n_u16(r0, 4), m0f);
        const uint16x8_t bn = vandq_u16(vshrq_n_u16(r0, 8), m0f);
        const uint16x8_t gn = vandq_u16(vshrq_n_u16(r0, 12), m0f);
        const uint16x8_t r = vorrq_u16(rn, vshlq_n_u16(rn, 4));
        const uint16x8_t g = vorrq_u16(gn, vshlq_n_u16(gn, 4));
        const uint16x8_t b = vorrq_u16(bn, vshlq_n_u16(bn, 4));
        const uint16x8_t a = vorrq_u16(an, vshlq_n_u16(an, 4));
        rg = vorrq_u16(r, vshlq_n_u16(g, 8));
        ba = vorrq_u16(b, vshlq_n_u16(a, 8));
    } else {
        const uint16x8_t v = vreinterpretq_u16_u8(vrev16q_u8(raw));
        const uint16x8_t m1f = vdupq_n_u16(0x001Fu);
        const uint16x8_t m3f = vdupq_n_u16(0x003Fu);
        const uint16x8_t ff00 = vdupq_n_u16(0xFF00u);
        if (basef == 0x84u) {
            const uint16x8_t r = rsx_expand5_8x_u16_neon(vandq_u16(vshrq_n_u16(v, 11), m1f));
            const uint16x8_t g = rsx_expand6_8x_u16_neon(vandq_u16(vshrq_n_u16(v, 5), m3f));
            const uint16x8_t b = rsx_expand5_8x_u16_neon(vandq_u16(v, m1f));
            rg = vorrq_u16(r, vshlq_n_u16(g, 8));
            ba = vorrq_u16(b, ff00);
        } else if (basef == 0x97u) {
            const uint16x8_t r = rsx_expand5_8x_u16_neon(vandq_u16(vshrq_n_u16(v, 11), m1f));
            const uint16x8_t g = rsx_expand5_8x_u16_neon(vandq_u16(vshrq_n_u16(v, 6), m1f));
            const uint16x8_t b = rsx_expand5_8x_u16_neon(vandq_u16(vshrq_n_u16(v, 1), m1f));
            const uint16x8_t one = vdupq_n_u16(1u);
            const uint16x8_t ah = vandq_u16(vceqq_u16(vandq_u16(v, one), one), ff00);
            rg = vorrq_u16(r, vshlq_n_u16(g, 8));
            ba = vorrq_u16(b, ah);
        } else {
            const uint16x8_t r = rsx_expand5_8x_u16_neon(vandq_u16(vshrq_n_u16(v, 10), m1f));
            const uint16x8_t g = rsx_expand5_8x_u16_neon(vandq_u16(vshrq_n_u16(v, 5), m1f));
            const uint16x8_t b = rsx_expand5_8x_u16_neon(vandq_u16(v, m1f));
            uint16x8_t ah;
            if (basef == 0x9Du) {
                ah = ff00;
            } else {
                const int16x8_t sign = vshrq_n_s16(vreinterpretq_s16_u16(v), 15);
                ah = vandq_u16(vreinterpretq_u16_s16(sign), ff00);
            }
            rg = vorrq_u16(r, vshlq_n_u16(g, 8));
            ba = vorrq_u16(b, ah);
        }
    }
    const uint16x8x2_t z = vzipq_u16(rg, ba);
    *lo_out = vreinterpretq_u8_u16(z.val[0]);
    *hi_out = vreinterpretq_u8_u16(z.val[1]);
}

static inline uint8x16_t rsx_y16x16_4x_neon(uint8x16_t raw)
{
    const uint16x8_t x = vreinterpretq_u16_u8(vrev16q_u8(raw));
    const uint16x8_t sat = vqaddq_u16(x, vdupq_n_u16(128u));
    const uint32x4_t plo = vmull_n_u16(vget_low_u16(sat), 65281u);
    const uint32x4_t phi = vmull_n_u16(vget_high_u16(sat), 65281u);
    const uint16x8_t q = vcombine_u16(vshrn_n_u32(plo, 16), vshrn_n_u32(phi, 16));
    const uint16x4_t c = vreinterpret_u16_u8(vshrn_n_u16(q, 8));
    const uint16x4x2_t z = vzip_u16(c, vdup_n_u16(0xFF00u));
    return vreinterpretq_u8_u16(vcombine_u16(z.val[0], z.val[1]));
}

static inline uint8x16_t rsx_depth24_4x_neon(uint8x16_t raw)
{
    const uint32x4_t be = vreinterpretq_u32_u8(vrev32q_u8(raw));
    const uint32x4_t d = vshrq_n_u32(be, 8);
    const float32x4_t f = vcvtq_f32_s32(vreinterpretq_s32_u32(d));
    return vreinterpretq_u8_f32(vdivq_f32(f, vdupq_n_f32(16777215.0f)));
}
#endif

#ifdef RSX_TEX_AVX2
#define RSX_LIN_PACKED16_AVX2(BASEF)                                                    \
    for (; x + 32u <= n; x += 32u) {                                                    \
        __m256i a0, b0, a1, b1;                                                         \
        const u8* sp = s + (size_t)x * 2u;                                              \
        u8* dp = d + (size_t)x * 4u;                                                    \
        rsx_unpack_16x_packed16_avx2_inlane(                                            \
            (BASEF), _mm256_loadu_si256((const __m256i*)(sp)), &a0, &b0);               \
        _mm256_storeu_si256((__m256i*)(dp),       _mm256_permute2x128_si256(a0, b0, 0x20)); \
        _mm256_storeu_si256((__m256i*)(dp + 32u), _mm256_permute2x128_si256(a0, b0, 0x31)); \
        rsx_unpack_16x_packed16_avx2_inlane(                                            \
            (BASEF), _mm256_loadu_si256((const __m256i*)(sp + 32u)), &a1, &b1);         \
        _mm256_storeu_si256((__m256i*)(dp + 64u), _mm256_permute2x128_si256(a1, b1, 0x20)); \
        _mm256_storeu_si256((__m256i*)(dp + 96u), _mm256_permute2x128_si256(a1, b1, 0x31)); \
    }                                                                                   \
    for (; x + 16u <= n; x += 16u) {                                                    \
        __m256i a, b;                                                                   \
        const u8* sp = s + (size_t)x * 2u;                                              \
        u8* dp = d + (size_t)x * 4u;                                                    \
        rsx_unpack_16x_packed16_avx2_inlane(                                            \
            (BASEF), _mm256_loadu_si256((const __m256i*)(sp)), &a, &b);                 \
        _mm256_storeu_si256((__m256i*)(dp),       _mm256_permute2x128_si256(a, b, 0x20)); \
        _mm256_storeu_si256((__m256i*)(dp + 32u), _mm256_permute2x128_si256(a, b, 0x31)); \
    }
#else
#define RSX_LIN_PACKED16_AVX2(BASEF)
#endif

#if defined(RSX_TEX_SSSE3) || defined(RSX_TEX_SSE2)
#define RSX_LIN_PACKED16_SSE(BASEF)                                                     \
    for (; x + 32u <= n; x += 32u) {                                                    \
        const u8* sp = s + (size_t)x * 2u;                                              \
        u8* dp = d + (size_t)x * 4u;                                                    \
        __m128i a0, a1, a2, a3;                                                         \
        rsx_unpack_8x_packed16_sse(                                                     \
            (BASEF), _mm_loadu_si128((const __m128i*)(sp)), &a0, &a1);                  \
        rsx_unpack_8x_packed16_sse(                                                     \
            (BASEF), _mm_loadu_si128((const __m128i*)(sp + 16u)), &a2, &a3);            \
        _mm_storeu_si128((__m128i*)(dp),        a0);                                    \
        _mm_storeu_si128((__m128i*)(dp + 16u),  a1);                                    \
        _mm_storeu_si128((__m128i*)(dp + 32u),  a2);                                    \
        _mm_storeu_si128((__m128i*)(dp + 48u),  a3);                                    \
        rsx_unpack_8x_packed16_sse(                                                     \
            (BASEF), _mm_loadu_si128((const __m128i*)(sp + 32u)), &a0, &a1);            \
        rsx_unpack_8x_packed16_sse(                                                     \
            (BASEF), _mm_loadu_si128((const __m128i*)(sp + 48u)), &a2, &a3);            \
        _mm_storeu_si128((__m128i*)(dp + 64u),  a0);                                    \
        _mm_storeu_si128((__m128i*)(dp + 80u),  a1);                                    \
        _mm_storeu_si128((__m128i*)(dp + 96u),  a2);                                    \
        _mm_storeu_si128((__m128i*)(dp + 112u), a3);                                    \
    }                                                                                   \
    for (; x + 16u <= n; x += 16u) {                                                    \
        const u8* sp = s + (size_t)x * 2u;                                              \
        u8* dp = d + (size_t)x * 4u;                                                    \
        __m128i lo0, hi0, lo1, hi1;                                                     \
        rsx_unpack_8x_packed16_sse(                                                     \
            (BASEF), _mm_loadu_si128((const __m128i*)(sp)), &lo0, &hi0);                \
        rsx_unpack_8x_packed16_sse(                                                     \
            (BASEF), _mm_loadu_si128((const __m128i*)(sp + 16u)), &lo1, &hi1);          \
        _mm_storeu_si128((__m128i*)(dp),       lo0);                                    \
        _mm_storeu_si128((__m128i*)(dp + 16u), hi0);                                    \
        _mm_storeu_si128((__m128i*)(dp + 32u), lo1);                                    \
        _mm_storeu_si128((__m128i*)(dp + 48u), hi1);                                    \
    }                                                                                   \
    for (; x + 8u <= n; x += 8u) {                                                      \
        __m128i lo, hi;                                                                 \
        rsx_unpack_8x_packed16_sse(                                                     \
            (BASEF), _mm_loadu_si128((const __m128i*)(s + (size_t)x * 2u)), &lo, &hi);  \
        _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u),       lo);                     \
        _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u + 16u), hi);                     \
    }

static inline u32 rsx_lin_packed16_vec(u32 basef, u8* d, const u8* s, u32 n)
{
    u32 x = 0;
    switch (basef) {
    case 0x82u: { RSX_LIN_PACKED16_AVX2(0x82u) RSX_LIN_PACKED16_SSE(0x82u) return x; }
    case 0x83u: { RSX_LIN_PACKED16_AVX2(0x83u) RSX_LIN_PACKED16_SSE(0x83u) return x; }
    case 0x84u: { RSX_LIN_PACKED16_AVX2(0x84u) RSX_LIN_PACKED16_SSE(0x84u) return x; }
    case 0x97u: { RSX_LIN_PACKED16_AVX2(0x97u) RSX_LIN_PACKED16_SSE(0x97u) return x; }
    default:    { RSX_LIN_PACKED16_AVX2(0x9Du) RSX_LIN_PACKED16_SSE(0x9Du) return x; }
    }
}
#undef RSX_LIN_PACKED16_SSE
#endif
#undef RSX_LIN_PACKED16_AVX2

#ifdef RSX_TEX_NEON
#define RSX_LIN_PACKED16_NEON(BASEF)                                                    \
    for (; x + 32u <= n; x += 32u) {                                                    \
        const u8* sp = s + (size_t)x * 2u;                                              \
        u8* dp = d + (size_t)x * 4u;                                                    \
        uint8x16_t a0, a1, a2, a3, a4, a5, a6, a7;                                      \
        rsx_unpack_8x_packed16_neon(                                                    \
            (BASEF), vld1q_u8(sp), &a0, &a1);                                           \
        rsx_unpack_8x_packed16_neon(                                                    \
            (BASEF), vld1q_u8(sp + 16u), &a2, &a3);                                     \
        rsx_unpack_8x_packed16_neon(                                                    \
            (BASEF), vld1q_u8(sp + 32u), &a4, &a5);                                     \
        rsx_unpack_8x_packed16_neon(                                                    \
            (BASEF), vld1q_u8(sp + 48u), &a6, &a7);                                     \
        vst1q_u8(dp,        a0);                                                        \
        vst1q_u8(dp + 16u,  a1);                                                        \
        vst1q_u8(dp + 32u,  a2);                                                        \
        vst1q_u8(dp + 48u,  a3);                                                        \
        vst1q_u8(dp + 64u,  a4);                                                        \
        vst1q_u8(dp + 80u,  a5);                                                        \
        vst1q_u8(dp + 96u,  a6);                                                        \
        vst1q_u8(dp + 112u, a7);                                                        \
    }                                                                                   \
    for (; x + 16u <= n; x += 16u) {                                                    \
        const u8* sp = s + (size_t)x * 2u;                                              \
        u8* dp = d + (size_t)x * 4u;                                                    \
        uint8x16_t lo0, hi0, lo1, hi1;                                                  \
        rsx_unpack_8x_packed16_neon(                                                    \
            (BASEF), vld1q_u8(sp), &lo0, &hi0);                                         \
        rsx_unpack_8x_packed16_neon(                                                    \
            (BASEF), vld1q_u8(sp + 16u), &lo1, &hi1);                                   \
        vst1q_u8(dp,       lo0);                                                        \
        vst1q_u8(dp + 16u, hi0);                                                        \
        vst1q_u8(dp + 32u, lo1);                                                        \
        vst1q_u8(dp + 48u, hi1);                                                        \
    }                                                                                   \
    for (; x + 8u <= n; x += 8u) {                                                      \
        uint8x16_t lo, hi;                                                              \
        rsx_unpack_8x_packed16_neon(                                                    \
            (BASEF), vld1q_u8(s + (size_t)x * 2u), &lo, &hi);                           \
        vst1q_u8(d + (size_t)x * 4u,       lo);                                         \
        vst1q_u8(d + (size_t)x * 4u + 16u, hi);                                         \
    }

static inline u32 rsx_lin_packed16_vec_neon(u32 basef, u8* d, const u8* s, u32 n)
{
    u32 x = 0;
    switch (basef) {
    case 0x82u: { RSX_LIN_PACKED16_NEON(0x82u) return x; }
    case 0x83u: { RSX_LIN_PACKED16_NEON(0x83u) return x; }
    case 0x84u: { RSX_LIN_PACKED16_NEON(0x84u) return x; }
    case 0x97u: { RSX_LIN_PACKED16_NEON(0x97u) return x; }
    default:    { RSX_LIN_PACKED16_NEON(0x9Du) return x; }
    }
}
#undef RSX_LIN_PACKED16_NEON
#endif

/* Big-endian packed half-word `v` -> RGBA8 at `_d`, with the format branch
 * resolved by the caller (BASEF is a literal in every expansion). */
#define RSX_PACK16_UNPACK(BASEF, V, D)                                                    \
    do {                                                                                  \
        const u32 _v = (V);                                                               \
        u8* const _d = (D);                                                               \
        if ((BASEF) == 0x83u) {                                                           \
            _d[0] = expand4((_v >> 8) & 0xFu);                                            \
            _d[1] = expand4((_v >> 4) & 0xFu);                                            \
            _d[2] = expand4( _v       & 0xFu);                                            \
            _d[3] = expand4((_v >> 12) & 0xFu);                                           \
        } else if ((BASEF) == 0x84u) {                                                    \
            _d[0] = expand5((_v >> 11) & 0x1Fu);                                          \
            _d[1] = expand6((_v >>  5) & 0x3Fu);                                          \
            _d[2] = expand5( _v        & 0x1Fu);                                          \
            _d[3] = 255u;                                                                 \
        } else if ((BASEF) == 0x97u) {                                                    \
            _d[0] = expand5((_v >> 11) & 0x1Fu);                                          \
            _d[1] = expand5((_v >>  6) & 0x1Fu);                                          \
            _d[2] = expand5((_v >>  1) & 0x1Fu);                                          \
            _d[3] = (u8)((_v & 1u) ? 255u : 0u);                                          \
        } else if ((BASEF) == 0x9Du) {                                                    \
            _d[0] = expand5((_v >> 10) & 0x1Fu);                                          \
            _d[1] = expand5((_v >>  5) & 0x1Fu);                                          \
            _d[2] = expand5( _v        & 0x1Fu);                                          \
            _d[3] = 255u;                                                                 \
        } else { /* 0x82 A1R5G5B5 */                                                      \
            _d[0] = expand5((_v >> 10) & 0x1Fu);                                          \
            _d[1] = expand5((_v >>  5) & 0x1Fu);                                          \
            _d[2] = expand5( _v        & 0x1Fu);                                          \
            _d[3] = (u8)((_v & 0x8000u) ? 255u : 0u);                                     \
        }                                                                                 \
    } while (0)

#define RSX_LIN_PACK16_SCALAR(BASEF)                                                      \
    for (; x < n; x++) {                                                                  \
        const u32 v = be16(s + (size_t)x * 2u);                                           \
        RSX_PACK16_UNPACK((BASEF), v, d + (size_t)x * 4u);                                \
    }

static void rsx_decode_linear_packed16_span(const rsx_tex_layout* tl, u8* d,
                                            const u8* s, u32 n)
{
    u32 x = 0;
#if defined(RSX_TEX_SSSE3) || defined(RSX_TEX_SSE2)
    x = rsx_lin_packed16_vec(tl->base_format, d, s, n);
#elif defined(RSX_TEX_NEON)
    x = rsx_lin_packed16_vec_neon(tl->base_format, d, s, n);
#endif
    switch (tl->base_format) {
    case 0x82u: RSX_LIN_PACK16_SCALAR(0x82u) break;
    case 0x83u: RSX_LIN_PACK16_SCALAR(0x83u) break;
    case 0x84u: RSX_LIN_PACK16_SCALAR(0x84u) break;
    case 0x97u: RSX_LIN_PACK16_SCALAR(0x97u) break;
    default:    RSX_LIN_PACK16_SCALAR(0x9Du) break;
    }
}
#undef RSX_LIN_PACK16_SCALAR

static void rsx_decode_linear_y16x16_rgba8_span(const rsx_tex_layout* tl, u8* d,
                                                const u8* s, u32 n)
{
    (void)tl;
    u32 x = 0;
#ifdef RSX_TEX_AVX2
    for (; x + 64u <= n; x += 64u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const __m256i v0 = _mm256_loadu_si256((const __m256i*)(sp));
        const __m256i v1 = _mm256_loadu_si256((const __m256i*)(sp + 32u));
        const __m256i v2 = _mm256_loadu_si256((const __m256i*)(sp + 64u));
        const __m256i v3 = _mm256_loadu_si256((const __m256i*)(sp + 96u));
        _mm256_storeu_si256((__m256i*)(dp),        rsx_y16x16_8x_avx2(v0));
        _mm256_storeu_si256((__m256i*)(dp + 32u),  rsx_y16x16_8x_avx2(v1));
        _mm256_storeu_si256((__m256i*)(dp + 64u),  rsx_y16x16_8x_avx2(v2));
        _mm256_storeu_si256((__m256i*)(dp + 96u),  rsx_y16x16_8x_avx2(v3));
        const __m256i w0 = _mm256_loadu_si256((const __m256i*)(sp + 128u));
        const __m256i w1 = _mm256_loadu_si256((const __m256i*)(sp + 160u));
        const __m256i w2 = _mm256_loadu_si256((const __m256i*)(sp + 192u));
        const __m256i w3 = _mm256_loadu_si256((const __m256i*)(sp + 224u));
        _mm256_storeu_si256((__m256i*)(dp + 128u), rsx_y16x16_8x_avx2(w0));
        _mm256_storeu_si256((__m256i*)(dp + 160u), rsx_y16x16_8x_avx2(w1));
        _mm256_storeu_si256((__m256i*)(dp + 192u), rsx_y16x16_8x_avx2(w2));
        _mm256_storeu_si256((__m256i*)(dp + 224u), rsx_y16x16_8x_avx2(w3));
    }
    for (; x + 32u <= n; x += 32u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const __m256i v0 = _mm256_loadu_si256((const __m256i*)(sp));
        const __m256i v1 = _mm256_loadu_si256((const __m256i*)(sp + 32u));
        const __m256i v2 = _mm256_loadu_si256((const __m256i*)(sp + 64u));
        const __m256i v3 = _mm256_loadu_si256((const __m256i*)(sp + 96u));
        _mm256_storeu_si256((__m256i*)(dp),        rsx_y16x16_8x_avx2(v0));
        _mm256_storeu_si256((__m256i*)(dp + 32u),  rsx_y16x16_8x_avx2(v1));
        _mm256_storeu_si256((__m256i*)(dp + 64u),  rsx_y16x16_8x_avx2(v2));
        _mm256_storeu_si256((__m256i*)(dp + 96u),  rsx_y16x16_8x_avx2(v3));
    }
    for (; x + 16u <= n; x += 16u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const __m256i v0 = _mm256_loadu_si256((const __m256i*)(sp));
        const __m256i v1 = _mm256_loadu_si256((const __m256i*)(sp + 32u));
        _mm256_storeu_si256((__m256i*)(dp),       rsx_y16x16_8x_avx2(v0));
        _mm256_storeu_si256((__m256i*)(dp + 32u), rsx_y16x16_8x_avx2(v1));
    }
    for (; x + 8u <= n; x += 8u) {
        const __m256i v = _mm256_loadu_si256((const __m256i*)(s + (size_t)x * 4u));
        _mm256_storeu_si256((__m256i*)(d + (size_t)x * 4u), rsx_y16x16_8x_avx2(v));
    }
#endif
#ifdef RSX_TEX_NEON
    for (; x + 32u <= n; x += 32u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const uint8x16_t a0 = rsx_y16x16_4x_neon(vld1q_u8(sp));
        const uint8x16_t a1 = rsx_y16x16_4x_neon(vld1q_u8(sp + 16u));
        const uint8x16_t a2 = rsx_y16x16_4x_neon(vld1q_u8(sp + 32u));
        const uint8x16_t a3 = rsx_y16x16_4x_neon(vld1q_u8(sp + 48u));
        vst1q_u8(dp,       a0);
        vst1q_u8(dp + 16u, a1);
        vst1q_u8(dp + 32u, a2);
        vst1q_u8(dp + 48u, a3);
        const uint8x16_t b0 = rsx_y16x16_4x_neon(vld1q_u8(sp + 64u));
        const uint8x16_t b1 = rsx_y16x16_4x_neon(vld1q_u8(sp + 80u));
        const uint8x16_t b2 = rsx_y16x16_4x_neon(vld1q_u8(sp + 96u));
        const uint8x16_t b3 = rsx_y16x16_4x_neon(vld1q_u8(sp + 112u));
        vst1q_u8(dp + 64u,  b0);
        vst1q_u8(dp + 80u,  b1);
        vst1q_u8(dp + 96u,  b2);
        vst1q_u8(dp + 112u, b3);
    }
    for (; x + 16u <= n; x += 16u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const uint8x16_t a0 = rsx_y16x16_4x_neon(vld1q_u8(sp));
        const uint8x16_t a1 = rsx_y16x16_4x_neon(vld1q_u8(sp + 16u));
        const uint8x16_t a2 = rsx_y16x16_4x_neon(vld1q_u8(sp + 32u));
        const uint8x16_t a3 = rsx_y16x16_4x_neon(vld1q_u8(sp + 48u));
        vst1q_u8(dp,       a0);
        vst1q_u8(dp + 16u, a1);
        vst1q_u8(dp + 32u, a2);
        vst1q_u8(dp + 48u, a3);
    }
    for (; x + 8u <= n; x += 8u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        vst1q_u8(dp,       rsx_y16x16_4x_neon(vld1q_u8(sp)));
        vst1q_u8(dp + 16u, rsx_y16x16_4x_neon(vld1q_u8(sp + 16u)));
    }
    for (; x + 4u <= n; x += 4u) {
        vst1q_u8(d + (size_t)x * 4u,
                 rsx_y16x16_4x_neon(vld1q_u8(s + (size_t)x * 4u)));
    }
#endif
#ifdef RSX_TEX_SSSE3
    for (; x + 32u <= n; x += 32u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const __m128i a0 = rsx_y16x16_4x_sse(_mm_loadu_si128((const __m128i*)(sp)));
        const __m128i a1 = rsx_y16x16_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 16u)));
        const __m128i a2 = rsx_y16x16_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 32u)));
        const __m128i a3 = rsx_y16x16_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 48u)));
        _mm_storeu_si128((__m128i*)(dp),       a0);
        _mm_storeu_si128((__m128i*)(dp + 16u), a1);
        _mm_storeu_si128((__m128i*)(dp + 32u), a2);
        _mm_storeu_si128((__m128i*)(dp + 48u), a3);
        const __m128i b0 = rsx_y16x16_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 64u)));
        const __m128i b1 = rsx_y16x16_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 80u)));
        const __m128i b2 = rsx_y16x16_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 96u)));
        const __m128i b3 = rsx_y16x16_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 112u)));
        _mm_storeu_si128((__m128i*)(dp + 64u),  b0);
        _mm_storeu_si128((__m128i*)(dp + 80u),  b1);
        _mm_storeu_si128((__m128i*)(dp + 96u),  b2);
        _mm_storeu_si128((__m128i*)(dp + 112u), b3);
    }
    for (; x + 16u <= n; x += 16u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const __m128i a0 = rsx_y16x16_4x_sse(_mm_loadu_si128((const __m128i*)(sp)));
        const __m128i a1 = rsx_y16x16_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 16u)));
        const __m128i a2 = rsx_y16x16_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 32u)));
        const __m128i a3 = rsx_y16x16_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 48u)));
        _mm_storeu_si128((__m128i*)(dp),       a0);
        _mm_storeu_si128((__m128i*)(dp + 16u), a1);
        _mm_storeu_si128((__m128i*)(dp + 32u), a2);
        _mm_storeu_si128((__m128i*)(dp + 48u), a3);
    }
    for (; x + 8u <= n; x += 8u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const __m128i v0 = _mm_loadu_si128((const __m128i*)(sp));
        const __m128i v1 = _mm_loadu_si128((const __m128i*)(sp + 16u));
        _mm_storeu_si128((__m128i*)(dp),       rsx_y16x16_4x_sse(v0));
        _mm_storeu_si128((__m128i*)(dp + 16u), rsx_y16x16_4x_sse(v1));
    }
    for (; x + 4u <= n; x += 4u) {
        const __m128i v = _mm_loadu_si128((const __m128i*)(s + (size_t)x * 4u));
        _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u), rsx_y16x16_4x_sse(v));
    }
#endif
#if defined(RSX_TEX_SSE2) && !defined(RSX_TEX_SSSE3)
    for (; x + 32u <= n; x += 32u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const __m128i a0 = rsx_y16x16_4x_sse2(_mm_loadu_si128((const __m128i*)(sp)));
        const __m128i a1 = rsx_y16x16_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 16u)));
        const __m128i a2 = rsx_y16x16_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 32u)));
        const __m128i a3 = rsx_y16x16_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 48u)));
        _mm_storeu_si128((__m128i*)(dp),       a0);
        _mm_storeu_si128((__m128i*)(dp + 16u), a1);
        _mm_storeu_si128((__m128i*)(dp + 32u), a2);
        _mm_storeu_si128((__m128i*)(dp + 48u), a3);
        const __m128i b0 = rsx_y16x16_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 64u)));
        const __m128i b1 = rsx_y16x16_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 80u)));
        const __m128i b2 = rsx_y16x16_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 96u)));
        const __m128i b3 = rsx_y16x16_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 112u)));
        _mm_storeu_si128((__m128i*)(dp + 64u),  b0);
        _mm_storeu_si128((__m128i*)(dp + 80u),  b1);
        _mm_storeu_si128((__m128i*)(dp + 96u),  b2);
        _mm_storeu_si128((__m128i*)(dp + 112u), b3);
    }
    for (; x + 16u <= n; x += 16u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const __m128i a0 = rsx_y16x16_4x_sse2(_mm_loadu_si128((const __m128i*)(sp)));
        const __m128i a1 = rsx_y16x16_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 16u)));
        const __m128i a2 = rsx_y16x16_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 32u)));
        const __m128i a3 = rsx_y16x16_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 48u)));
        _mm_storeu_si128((__m128i*)(dp),       a0);
        _mm_storeu_si128((__m128i*)(dp + 16u), a1);
        _mm_storeu_si128((__m128i*)(dp + 32u), a2);
        _mm_storeu_si128((__m128i*)(dp + 48u), a3);
    }
    for (; x + 8u <= n; x += 8u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        _mm_storeu_si128((__m128i*)(dp),
            rsx_y16x16_4x_sse2(_mm_loadu_si128((const __m128i*)(sp))));
        _mm_storeu_si128((__m128i*)(dp + 16u),
            rsx_y16x16_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 16u))));
    }
    for (; x + 4u <= n; x += 4u) {
        _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u),
            rsx_y16x16_4x_sse2(_mm_loadu_si128((const __m128i*)(s + (size_t)x * 4u))));
    }
#endif
    for (; x < n; x++) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        dp[0] = (u8)((be16(sp) * 255u + 32767u) / 65535u);
        dp[1] = (u8)((be16(sp + 2u) * 255u + 32767u) / 65535u);
        dp[2] = 0;
        dp[3] = 255;
    }
}

static void rsx_decode_linear_depth24_span(const rsx_tex_layout* tl, u8* d,
                                           const u8* s, u32 n)
{
    (void)tl;
    u32 x = 0;
#ifdef RSX_TEX_AVX2
    for (; x + 64u <= n; x += 64u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const __m256i v0 = _mm256_loadu_si256((const __m256i*)(sp));
        const __m256i v1 = _mm256_loadu_si256((const __m256i*)(sp + 32u));
        const __m256i v2 = _mm256_loadu_si256((const __m256i*)(sp + 64u));
        const __m256i v3 = _mm256_loadu_si256((const __m256i*)(sp + 96u));
        _mm256_storeu_si256((__m256i*)(dp),        rsx_depth24_8x_avx2(v0));
        _mm256_storeu_si256((__m256i*)(dp + 32u),  rsx_depth24_8x_avx2(v1));
        _mm256_storeu_si256((__m256i*)(dp + 64u),  rsx_depth24_8x_avx2(v2));
        _mm256_storeu_si256((__m256i*)(dp + 96u),  rsx_depth24_8x_avx2(v3));
        const __m256i w0 = _mm256_loadu_si256((const __m256i*)(sp + 128u));
        const __m256i w1 = _mm256_loadu_si256((const __m256i*)(sp + 160u));
        const __m256i w2 = _mm256_loadu_si256((const __m256i*)(sp + 192u));
        const __m256i w3 = _mm256_loadu_si256((const __m256i*)(sp + 224u));
        _mm256_storeu_si256((__m256i*)(dp + 128u), rsx_depth24_8x_avx2(w0));
        _mm256_storeu_si256((__m256i*)(dp + 160u), rsx_depth24_8x_avx2(w1));
        _mm256_storeu_si256((__m256i*)(dp + 192u), rsx_depth24_8x_avx2(w2));
        _mm256_storeu_si256((__m256i*)(dp + 224u), rsx_depth24_8x_avx2(w3));
    }
    for (; x + 32u <= n; x += 32u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const __m256i v0 = _mm256_loadu_si256((const __m256i*)(sp));
        const __m256i v1 = _mm256_loadu_si256((const __m256i*)(sp + 32u));
        const __m256i v2 = _mm256_loadu_si256((const __m256i*)(sp + 64u));
        const __m256i v3 = _mm256_loadu_si256((const __m256i*)(sp + 96u));
        _mm256_storeu_si256((__m256i*)(dp),        rsx_depth24_8x_avx2(v0));
        _mm256_storeu_si256((__m256i*)(dp + 32u),  rsx_depth24_8x_avx2(v1));
        _mm256_storeu_si256((__m256i*)(dp + 64u),  rsx_depth24_8x_avx2(v2));
        _mm256_storeu_si256((__m256i*)(dp + 96u),  rsx_depth24_8x_avx2(v3));
    }
    for (; x + 16u <= n; x += 16u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const __m256i v0 = _mm256_loadu_si256((const __m256i*)(sp));
        const __m256i v1 = _mm256_loadu_si256((const __m256i*)(sp + 32u));
        _mm256_storeu_si256((__m256i*)(dp),       rsx_depth24_8x_avx2(v0));
        _mm256_storeu_si256((__m256i*)(dp + 32u), rsx_depth24_8x_avx2(v1));
    }
    for (; x + 8u <= n; x += 8u) {
        const __m256i v = _mm256_loadu_si256((const __m256i*)(s + (size_t)x * 4u));
        _mm256_storeu_si256((__m256i*)(d + (size_t)x * 4u), rsx_depth24_8x_avx2(v));
    }
#endif
#ifdef RSX_TEX_NEON
    for (; x + 32u <= n; x += 32u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const uint8x16_t a0 = rsx_depth24_4x_neon(vld1q_u8(sp));
        const uint8x16_t a1 = rsx_depth24_4x_neon(vld1q_u8(sp + 16u));
        const uint8x16_t a2 = rsx_depth24_4x_neon(vld1q_u8(sp + 32u));
        const uint8x16_t a3 = rsx_depth24_4x_neon(vld1q_u8(sp + 48u));
        vst1q_u8(dp,       a0);
        vst1q_u8(dp + 16u, a1);
        vst1q_u8(dp + 32u, a2);
        vst1q_u8(dp + 48u, a3);
        const uint8x16_t b0 = rsx_depth24_4x_neon(vld1q_u8(sp + 64u));
        const uint8x16_t b1 = rsx_depth24_4x_neon(vld1q_u8(sp + 80u));
        const uint8x16_t b2 = rsx_depth24_4x_neon(vld1q_u8(sp + 96u));
        const uint8x16_t b3 = rsx_depth24_4x_neon(vld1q_u8(sp + 112u));
        vst1q_u8(dp + 64u,  b0);
        vst1q_u8(dp + 80u,  b1);
        vst1q_u8(dp + 96u,  b2);
        vst1q_u8(dp + 112u, b3);
    }
    for (; x + 16u <= n; x += 16u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const uint8x16_t a0 = rsx_depth24_4x_neon(vld1q_u8(sp));
        const uint8x16_t a1 = rsx_depth24_4x_neon(vld1q_u8(sp + 16u));
        const uint8x16_t a2 = rsx_depth24_4x_neon(vld1q_u8(sp + 32u));
        const uint8x16_t a3 = rsx_depth24_4x_neon(vld1q_u8(sp + 48u));
        vst1q_u8(dp,       a0);
        vst1q_u8(dp + 16u, a1);
        vst1q_u8(dp + 32u, a2);
        vst1q_u8(dp + 48u, a3);
    }
    for (; x + 8u <= n; x += 8u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        vst1q_u8(dp,       rsx_depth24_4x_neon(vld1q_u8(sp)));
        vst1q_u8(dp + 16u, rsx_depth24_4x_neon(vld1q_u8(sp + 16u)));
    }
    for (; x + 4u <= n; x += 4u) {
        vst1q_u8(d + (size_t)x * 4u,
                 rsx_depth24_4x_neon(vld1q_u8(s + (size_t)x * 4u)));
    }
#endif
#ifdef RSX_TEX_SSSE3
    for (; x + 32u <= n; x += 32u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const __m128i a0 = rsx_depth24_4x_sse(_mm_loadu_si128((const __m128i*)(sp)));
        const __m128i a1 = rsx_depth24_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 16u)));
        const __m128i a2 = rsx_depth24_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 32u)));
        const __m128i a3 = rsx_depth24_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 48u)));
        _mm_storeu_si128((__m128i*)(dp),       a0);
        _mm_storeu_si128((__m128i*)(dp + 16u), a1);
        _mm_storeu_si128((__m128i*)(dp + 32u), a2);
        _mm_storeu_si128((__m128i*)(dp + 48u), a3);
        const __m128i b0 = rsx_depth24_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 64u)));
        const __m128i b1 = rsx_depth24_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 80u)));
        const __m128i b2 = rsx_depth24_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 96u)));
        const __m128i b3 = rsx_depth24_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 112u)));
        _mm_storeu_si128((__m128i*)(dp + 64u),  b0);
        _mm_storeu_si128((__m128i*)(dp + 80u),  b1);
        _mm_storeu_si128((__m128i*)(dp + 96u),  b2);
        _mm_storeu_si128((__m128i*)(dp + 112u), b3);
    }
    for (; x + 16u <= n; x += 16u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const __m128i a0 = rsx_depth24_4x_sse(_mm_loadu_si128((const __m128i*)(sp)));
        const __m128i a1 = rsx_depth24_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 16u)));
        const __m128i a2 = rsx_depth24_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 32u)));
        const __m128i a3 = rsx_depth24_4x_sse(_mm_loadu_si128((const __m128i*)(sp + 48u)));
        _mm_storeu_si128((__m128i*)(dp),       a0);
        _mm_storeu_si128((__m128i*)(dp + 16u), a1);
        _mm_storeu_si128((__m128i*)(dp + 32u), a2);
        _mm_storeu_si128((__m128i*)(dp + 48u), a3);
    }
    for (; x + 8u <= n; x += 8u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const __m128i v0 = _mm_loadu_si128((const __m128i*)(sp));
        const __m128i v1 = _mm_loadu_si128((const __m128i*)(sp + 16u));
        _mm_storeu_si128((__m128i*)(dp),       rsx_depth24_4x_sse(v0));
        _mm_storeu_si128((__m128i*)(dp + 16u), rsx_depth24_4x_sse(v1));
    }
    for (; x + 4u <= n; x += 4u) {
        const __m128i v = _mm_loadu_si128((const __m128i*)(s + (size_t)x * 4u));
        _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u), rsx_depth24_4x_sse(v));
    }
#endif
#if defined(RSX_TEX_SSE2) && !defined(RSX_TEX_SSSE3)
    for (; x + 32u <= n; x += 32u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const __m128i a0 = rsx_depth24_4x_sse2(_mm_loadu_si128((const __m128i*)(sp)));
        const __m128i a1 = rsx_depth24_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 16u)));
        const __m128i a2 = rsx_depth24_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 32u)));
        const __m128i a3 = rsx_depth24_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 48u)));
        _mm_storeu_si128((__m128i*)(dp),       a0);
        _mm_storeu_si128((__m128i*)(dp + 16u), a1);
        _mm_storeu_si128((__m128i*)(dp + 32u), a2);
        _mm_storeu_si128((__m128i*)(dp + 48u), a3);
        const __m128i b0 = rsx_depth24_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 64u)));
        const __m128i b1 = rsx_depth24_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 80u)));
        const __m128i b2 = rsx_depth24_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 96u)));
        const __m128i b3 = rsx_depth24_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 112u)));
        _mm_storeu_si128((__m128i*)(dp + 64u),  b0);
        _mm_storeu_si128((__m128i*)(dp + 80u),  b1);
        _mm_storeu_si128((__m128i*)(dp + 96u),  b2);
        _mm_storeu_si128((__m128i*)(dp + 112u), b3);
    }
    for (; x + 16u <= n; x += 16u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        const __m128i a0 = rsx_depth24_4x_sse2(_mm_loadu_si128((const __m128i*)(sp)));
        const __m128i a1 = rsx_depth24_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 16u)));
        const __m128i a2 = rsx_depth24_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 32u)));
        const __m128i a3 = rsx_depth24_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 48u)));
        _mm_storeu_si128((__m128i*)(dp),       a0);
        _mm_storeu_si128((__m128i*)(dp + 16u), a1);
        _mm_storeu_si128((__m128i*)(dp + 32u), a2);
        _mm_storeu_si128((__m128i*)(dp + 48u), a3);
    }
    for (; x + 8u <= n; x += 8u) {
        const u8* sp = s + (size_t)x * 4u;
        u8* dp = d + (size_t)x * 4u;
        _mm_storeu_si128((__m128i*)(dp),
            rsx_depth24_4x_sse2(_mm_loadu_si128((const __m128i*)(sp))));
        _mm_storeu_si128((__m128i*)(dp + 16u),
            rsx_depth24_4x_sse2(_mm_loadu_si128((const __m128i*)(sp + 16u))));
    }
    for (; x + 4u <= n; x += 4u) {
        _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u),
            rsx_depth24_4x_sse2(_mm_loadu_si128((const __m128i*)(s + (size_t)x * 4u))));
    }
#endif
    for (; x < n; x++) {
        const float f = (float)(be32(s + (size_t)x * 4u) >> 8) / 16777215.0f;
        memcpy(d + (size_t)x * 4u, &f, sizeof f);
    }
}

/* Linear uncompressed fast dispatcher (all formats). Returns 1 if handled. */
static int rsx_decode_linear_fast(u8* d, u32 dst_pitch, const u8* src,
                                  u32 w, u32 h, const rsx_tex_layout* tl,
                                  int argb_as_rgba)
{
    const u32 sbpp = tl->bytes_per_texel, dbpp = tl->dst_bytes_per_texel;
    const size_t src_row = (size_t)w * sbpp;
    const size_t dst_row = (size_t)w * dbpp;
    const int tight = (dst_pitch == dst_row && tl->row_bytes == src_row &&
                       (u64)w * (u64)h <= 0xFFFFFFFFull);

    if ((tl->fmt == RSX_TEXFMT_R8 || tl->fmt == RSX_TEXFMT_R8G8) && sbpp == dbpp) {
        if (tight) {
            memcpy(d, src, src_row * (size_t)h);
        } else {
            for (u32 y = 0; y < h; y++)
                memcpy(d + (size_t)y * dst_pitch,
                       src + (size_t)y * tl->row_bytes, src_row);
        }
        return 1;
    }

    if ((tl->base_format == 0x85u || tl->base_format == 0x9Eu) &&
        sbpp == 4u && dbpp == 4u) {
        const u32 amask = (tl->base_format == 0x9Eu) ? 0xFF000000u : 0u;
        rsx_decode_linear32_argb(d, dst_pitch, src, tl->row_bytes, w, h, amask, argb_as_rgba);
        return 1;
    }

    if ((tl->base_format == 0x82u || tl->base_format == 0x83u ||
         tl->base_format == 0x84u || tl->base_format == 0x97u ||
         tl->base_format == 0x9Du) && sbpp == 2u && dbpp == 4u) {
        if (tight) {
            rsx_decode_linear_packed16_span(tl, d, src, w * h);
        } else {
            for (u32 y = 0; y < h; y++)
                rsx_decode_linear_packed16_span(tl, d + (size_t)y * dst_pitch,
                                                src + (size_t)y * tl->row_bytes, w);
        }
        return 1;
    }

    if (tl->base_format == 0x95u && tl->fmt == RSX_TEXFMT_R8G8B8A8 &&
        sbpp == 4u && dbpp == 4u) {
        if (tight) {
            rsx_decode_linear_y16x16_rgba8_span(tl, d, src, w * h);
        } else {
            for (u32 y = 0; y < h; y++)
                rsx_decode_linear_y16x16_rgba8_span(tl, d + (size_t)y * dst_pitch,
                                                    src + (size_t)y * tl->row_bytes, w);
        }
        return 1;
    }

    if (tl->base_format == 0x90u && sbpp == 4u && dbpp == 4u) {
        if (tight) {
            rsx_decode_linear_depth24_span(tl, d, src, w * h);
        } else {
            for (u32 y = 0; y < h; y++)
                rsx_decode_linear_depth24_span(tl, d + (size_t)y * dst_pitch,
                                               src + (size_t)y * tl->row_bytes, w);
        }
        return 1;
    }

    if (sbpp == dbpp &&
        (tl->fmt == RSX_TEXFMT_R16 || tl->fmt == RSX_TEXFMT_R16G16 ||
         tl->fmt == RSX_TEXFMT_R16G16F || tl->fmt == RSX_TEXFMT_R16G16B16A16F) &&
        (src_row % 2u) == 0u) {
        if (tight) {
            rsx_bswap16_span(d, src, src_row * (size_t)h);
        } else {
            for (u32 y = 0; y < h; y++)
                rsx_bswap16_span(d + (size_t)y * dst_pitch,
                                 src + (size_t)y * tl->row_bytes, src_row);
        }
        return 1;
    }

    if (sbpp == dbpp &&
        (tl->fmt == RSX_TEXFMT_R32F || tl->fmt == RSX_TEXFMT_R32G32B32A32F) &&
        (src_row % 4u) == 0u) {
        if (tight) {
            rsx_bswap32_span(d, src, src_row * (size_t)h);
        } else {
            for (u32 y = 0; y < h; y++)
                rsx_bswap32_span(d + (size_t)y * dst_pitch,
                                 src + (size_t)y * tl->row_bytes, src_row);
        }
        return 1;
    }

    return 0;
}

/* --- Swizzled (Morton-order) tile decoders -------------------------------
 * For any power-of-two texture with w >= 4, h >= 4 (so min(log2w, log2h) >= 2),
 * the low 4 bits of rsx_swizzle_offset(x, y) are always (x0, y0, x1, y1), so
 * every 4x4 tile is 16 contiguous source texels (64 B = 1 cache line at 4 B/tex).
 * When w >= 8, h >= 4, bit 4 is always x2 (whether interleaved or leftover), so
 * every 8x4 tile is 32 contiguous source texels (64 B at 2 B/tex, 128 B at 4 B/tex).
 * When w >= 8, h >= 8, bit 5 is always y2, so every 8x8 tile is 64 contiguous
 * texels (64 B = 1 cache line at 1 B/tex).
 * Reading tiles sequentially achieves 100% cache-line utilization instead of
 * re-fetching every source cache line 4x-16x on large textures. */
#if defined(RSX_TEX_SSSE3) || defined(RSX_TEX_SSE2) || defined(RSX_TEX_NEON)
typedef enum {
    RSX_TILE32_COPY = 0,
    RSX_TILE32_COPY_AMASK,
    RSX_TILE32_ARGB_TO_RGBA,
    RSX_TILE32_ARGB_TO_RGBA_AMASK,
    RSX_TILE32_BSWAP16,
    RSX_TILE32_BSWAP32,
    RSX_TILE32_Y16X16_RGBA8,
    RSX_TILE32_DEPTH24
} rsx_tile32_op;

/* Fast incremental Morton x-offset table for 4-texel wide tile columns (w >= 4). */
static inline void rsx_fill_xblk4(u32* xblk, u32 nbx, u32 l2w, u32 l2h, u32 bpp)
{
    if (__builtin_expect(l2w <= l2h && l2w >= 2u && l2w <= 15u, 1)) {
        const u32 lo_mask = rsx_morton_spread16((1u << (l2w - 2u)) - 1u) << 4;
        u32 lo = 0u;
        for (u32 bx = 0; bx < nbx; bx++) {
            xblk[bx] = lo * bpp;
            lo = (lo - lo_mask) & lo_mask;
        }
        return;
    }
    const u32 m = (l2w < l2h) ? l2w : l2h;
    if (__builtin_expect(m >= 2u && m <= 15u, 1)) {
        const u32 lo_mask = rsx_morton_spread16((1u << (m - 2u)) - 1u) << 4;
        const u32 hi_step = 1u << (2u * m);
        u32 lo = 0u, hi = 0u;
        for (u32 bx = 0; bx < nbx; bx++) {
            xblk[bx] = (lo | hi) * bpp;
            if (lo == lo_mask) {
                lo = 0u;
                hi += hi_step;
            } else {
                lo = (lo - lo_mask) & lo_mask;
            }
        }
        return;
    }
    for (u32 bx = 0; bx < nbx; bx++)
        xblk[bx] = rsx_swizzle_offset_i(bx << 2, 0, l2w, l2h) * bpp;
}

#if defined(RSX_TEX_SSSE3) || defined(RSX_TEX_SSE2)
#ifdef RSX_TEX_AVX2
static inline __m256i rsx_tile32_apply_avx2(rsx_tile32_op op, __m256i v,
                                            __m256i shuf, __m256i amask)
{
    switch (op) {
    case RSX_TILE32_COPY:               return v;
    case RSX_TILE32_COPY_AMASK:         return _mm256_or_si256(v, amask);
    case RSX_TILE32_ARGB_TO_RGBA:       return _mm256_shuffle_epi8(v, shuf);
    case RSX_TILE32_ARGB_TO_RGBA_AMASK: return _mm256_or_si256(_mm256_shuffle_epi8(v, shuf), amask);
    case RSX_TILE32_BSWAP16:            return _mm256_shuffle_epi8(v, shuf);
    case RSX_TILE32_BSWAP32:            return _mm256_shuffle_epi8(v, shuf);
    case RSX_TILE32_Y16X16_RGBA8:       return rsx_y16x16_8x_avx2(v);
    case RSX_TILE32_DEPTH24:            return rsx_depth24_8x_avx2(v);
    }
    return v;
}

/* One 8x4 pair of adjacent 4x4 tiles (128 contiguous source bytes) into
 * four 32-byte output rows.  Width >= 8 guarantees the two tile columns are
 * Morton-adjacent, so both are loaded from one base. */
static inline void rsx_tile32_avx2_2col(rsx_tile32_op op, const u8* sblk,
                                        u8* d0, u8* d1, u8* d2, u8* d3,
                                        __m256i shuf, __m256i amask)
{
    const __m256i q0a = rsx_tile32_apply_avx2(op, _mm256_loadu_si256((const __m256i*)(sblk)),       shuf, amask);
    const __m256i q1a = rsx_tile32_apply_avx2(op, _mm256_loadu_si256((const __m256i*)(sblk + 32u)), shuf, amask);
    const __m256i q0b = rsx_tile32_apply_avx2(op, _mm256_loadu_si256((const __m256i*)(sblk + 64u)), shuf, amask);
    const __m256i q1b = rsx_tile32_apply_avx2(op, _mm256_loadu_si256((const __m256i*)(sblk + 96u)), shuf, amask);
    const __m256i r01a = _mm256_permute4x64_epi64(q0a, _MM_SHUFFLE(3, 1, 2, 0));
    const __m256i r23a = _mm256_permute4x64_epi64(q1a, _MM_SHUFFLE(3, 1, 2, 0));
    const __m256i r01b = _mm256_permute4x64_epi64(q0b, _MM_SHUFFLE(3, 1, 2, 0));
    const __m256i r23b = _mm256_permute4x64_epi64(q1b, _MM_SHUFFLE(3, 1, 2, 0));
    _mm256_storeu_si256((__m256i*)d0, _mm256_permute2x128_si256(r01a, r01b, 0x20));
    _mm256_storeu_si256((__m256i*)d1, _mm256_permute2x128_si256(r01a, r01b, 0x31));
    _mm256_storeu_si256((__m256i*)d2, _mm256_permute2x128_si256(r23a, r23b, 0x20));
    _mm256_storeu_si256((__m256i*)d3, _mm256_permute2x128_si256(r23a, r23b, 0x31));
}
#endif

#if !defined(RSX_TEX_AVX2)
static inline __m128i rsx_tile32_apply_sse(rsx_tile32_op op, __m128i v,
                                           __m128i shuf, __m128i amask)
{
#ifdef RSX_TEX_SSSE3
#define RSX_TILE32_ROT() _mm_shuffle_epi8(v, shuf)
#define RSX_TILE32_BS16() _mm_shuffle_epi8(v, shuf)
#define RSX_TILE32_BS32() _mm_shuffle_epi8(v, shuf)
#define RSX_TILE32_Y16(vv) rsx_y16x16_4x_sse(vv)
#define RSX_TILE32_D24(vv) rsx_depth24_4x_sse(vv)
#else
    (void)shuf;
#define RSX_TILE32_ROT() _mm_or_si128(_mm_srli_epi32(v, 8), _mm_slli_epi32(v, 24))
#define RSX_TILE32_BS16() rsx_bswap16x8_sse2(v)
#define RSX_TILE32_BS32() rsx_bswap32x4_sse2(v)
#define RSX_TILE32_Y16(vv) rsx_y16x16_4x_sse2(vv)
#define RSX_TILE32_D24(vv) rsx_depth24_4x_sse2(vv)
#endif
    switch (op) {
    case RSX_TILE32_COPY:               return v;
    case RSX_TILE32_COPY_AMASK:         return _mm_or_si128(v, amask);
    case RSX_TILE32_ARGB_TO_RGBA:       return RSX_TILE32_ROT();
    case RSX_TILE32_ARGB_TO_RGBA_AMASK: return _mm_or_si128(RSX_TILE32_ROT(), amask);
    case RSX_TILE32_BSWAP16:            return RSX_TILE32_BS16();
    case RSX_TILE32_BSWAP32:            return RSX_TILE32_BS32();
    case RSX_TILE32_Y16X16_RGBA8:       return RSX_TILE32_Y16(v);
    case RSX_TILE32_DEPTH24:            return RSX_TILE32_D24(v);
    }
    return v;
#undef RSX_TILE32_ROT
#undef RSX_TILE32_BS16
#undef RSX_TILE32_BS32
#undef RSX_TILE32_Y16
#undef RSX_TILE32_D24
}

static inline void rsx_tile32_sse_2col(rsx_tile32_op op, const u8* sblk,
                                       u8* d0, u8* d1, u8* d2, u8* d3,
                                       __m128i shuf, __m128i amask)
{
    const __m128i a0 = rsx_tile32_apply_sse(op, _mm_loadu_si128((const __m128i*)(sblk)),        shuf, amask);
    const __m128i b0 = rsx_tile32_apply_sse(op, _mm_loadu_si128((const __m128i*)(sblk + 16u)),  shuf, amask);
    const __m128i c0 = rsx_tile32_apply_sse(op, _mm_loadu_si128((const __m128i*)(sblk + 32u)),  shuf, amask);
    const __m128i e0 = rsx_tile32_apply_sse(op, _mm_loadu_si128((const __m128i*)(sblk + 48u)),  shuf, amask);
    const __m128i a1 = rsx_tile32_apply_sse(op, _mm_loadu_si128((const __m128i*)(sblk + 64u)),  shuf, amask);
    const __m128i b1 = rsx_tile32_apply_sse(op, _mm_loadu_si128((const __m128i*)(sblk + 80u)),  shuf, amask);
    const __m128i c1 = rsx_tile32_apply_sse(op, _mm_loadu_si128((const __m128i*)(sblk + 96u)),  shuf, amask);
    const __m128i e1 = rsx_tile32_apply_sse(op, _mm_loadu_si128((const __m128i*)(sblk + 112u)), shuf, amask);
    _mm_storeu_si128((__m128i*)(d0),       _mm_unpacklo_epi64(a0, b0));
    _mm_storeu_si128((__m128i*)(d1),       _mm_unpackhi_epi64(a0, b0));
    _mm_storeu_si128((__m128i*)(d2),       _mm_unpacklo_epi64(c0, e0));
    _mm_storeu_si128((__m128i*)(d3),       _mm_unpackhi_epi64(c0, e0));
    _mm_storeu_si128((__m128i*)(d0 + 16u), _mm_unpacklo_epi64(a1, b1));
    _mm_storeu_si128((__m128i*)(d1 + 16u), _mm_unpackhi_epi64(a1, b1));
    _mm_storeu_si128((__m128i*)(d2 + 16u), _mm_unpacklo_epi64(c1, e1));
    _mm_storeu_si128((__m128i*)(d3 + 16u), _mm_unpackhi_epi64(c1, e1));
}
#endif

#ifdef RSX_TEX_AVX2
/* Wave 48C: L1d-resident 4-row strip buffer (16 KiB) + non-temporal streaming flush for >= 4 MiB
 * (1024x1024+) swizzled 32-bit textures. Eliminates 4-row strided WC write-combining thrashing on
 * D3D12 UPLOAD heaps, halves DRAM bandwidth (zero RFO reads), and avoids cache pollution across
 * all x86-64 CPUs (1.84x-1.92x faster on cached RAM, larger win on WC UPLOAD). */
#if defined(_MSC_VER)
#define RSX_TEX_ALIGN32 __declspec(align(32))
#else
#define RSX_TEX_ALIGN32 __attribute__((aligned(32)))
#endif
#define RSX_TILE32_NT_BODY(OP, SHUF256, AM256)                                               \
    do {                                                                                     \
        const __m256i shuf256 = (SHUF256);                                                   \
        const __m256i am256   = (AM256);                                                     \
        (void)shuf256; (void)am256;                                                          \
        RSX_TEX_ALIGN32 u8 strip[4][4096];                                                      \
        rsx_tile_row_counter yc;                                                             \
        rsx_tile_row_counter_init(&yc, l2w, l2h);                                            \
        for (u32 y = 0; y < h; y += 4u) {                                                    \
            const u8* sy = src + (size_t)rsx_tile_row_counter_next(&yc, y) * 4u;             \
            for (u32 bx0 = 0; bx0 < nbx; bx0 += 256u) {                                      \
                const u32 bx_lim = (bx0 + 256u < nbx) ? (bx0 + 256u) : nbx;                  \
                const u32 chunk_bytes = (bx_lim - bx0) << 4;                                 \
                const u32 dst_x0 = bx0 << 4;                                                 \
                u32 bx = bx0;                                                                \
                for (; bx + 4u <= bx_lim; bx += 4u) {                                        \
                    const u32 sx = (bx - bx0) << 4;                                          \
                    rsx_tile32_avx2_2col((OP), sy + xblk[bx],                                \
                        strip[0] + sx, strip[1] + sx, strip[2] + sx, strip[3] + sx,          \
                        shuf256, am256);                                                     \
                    rsx_tile32_avx2_2col((OP), sy + xblk[bx + 2u],                           \
                        strip[0] + sx + 32u, strip[1] + sx + 32u,                            \
                        strip[2] + sx + 32u, strip[3] + sx + 32u,                            \
                        shuf256, am256);                                                     \
                }                                                                            \
                for (; bx < bx_lim; bx += 2u) {                                              \
                    const u32 sx = (bx - bx0) << 4;                                          \
                    rsx_tile32_avx2_2col((OP), sy + xblk[bx],                                \
                        strip[0] + sx, strip[1] + sx, strip[2] + sx, strip[3] + sx,          \
                        shuf256, am256);                                                     \
                }                                                                            \
                for (u32 r = 0; r < 4u; r++) {                                               \
                    u8* dr = d + (size_t)(y + r) * dst_pitch + dst_x0;                       \
                    u32 x = 0;                                                               \
                    for (; x + 64u <= chunk_bytes; x += 64u) {                               \
                        _mm256_stream_si256((__m256i*)(dr + x),                              \
                                            _mm256_load_si256((const __m256i*)(strip[r] + x))); \
                        _mm256_stream_si256((__m256i*)(dr + x + 32u),                        \
                                            _mm256_load_si256((const __m256i*)(strip[r] + x + 32u))); \
                    }                                                                        \
                    for (; x < chunk_bytes; x += 32u)                                        \
                        _mm256_stream_si256((__m256i*)(dr + x),                              \
                                            _mm256_load_si256((const __m256i*)(strip[r] + x))); \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
        _mm_sfence();                                                                        \
    } while (0)

#define RSX_TILE32_LOOP(OP, SHUF256, AM256, SHUF128, AM128)                                  \
    do {                                                                                     \
        if (__builtin_expect((u64)w * (u64)h >= 1048576ull && (nbx & 1u) == 0u &&            \
                             (((uintptr_t)d | (uintptr_t)dst_pitch) & 31u) == 0u, 0)) {      \
            RSX_TILE32_NT_BODY((OP), (SHUF256), (AM256));                                    \
            break;                                                                           \
        }                                                                                    \
        const __m256i shuf256 = (SHUF256);                                                   \
        const __m256i am256   = (AM256);                                                     \
        (void)shuf256; (void)am256;                                                          \
        rsx_tile_row_counter yc;                                                             \
        rsx_tile_row_counter_init(&yc, l2w, l2h);                                            \
        for (u32 y = 0; y < h; y += 4u) {                                                    \
            const u8* sy = src + (size_t)rsx_tile_row_counter_next(&yc, y) * 4u;             \
            u8* d0 = d + (size_t)y * dst_pitch;                                              \
            u8* d1 = d0 + dst_pitch;                                                         \
            u8* d2 = d1 + dst_pitch;                                                         \
            u8* d3 = d2 + dst_pitch;                                                         \
            u32 bx = 0;                                                                      \
            if (w >= 8u) {                                                                   \
                for (; bx + 4u <= nbx; bx += 4u) {                                           \
                    const u32 dx = bx << 4;                                                  \
                    rsx_tile32_avx2_2col((OP), sy + xblk[bx],                                \
                        d0 + dx, d1 + dx, d2 + dx, d3 + dx, shuf256, am256);                 \
                    rsx_tile32_avx2_2col((OP), sy + xblk[bx + 2u],                           \
                        d0 + dx + 32u, d1 + dx + 32u, d2 + dx + 32u, d3 + dx + 32u,          \
                        shuf256, am256);                                                     \
                }                                                                            \
                for (; bx + 2u <= nbx; bx += 2u) {                                           \
                    const u32 dx = bx << 4;                                                  \
                    rsx_tile32_avx2_2col((OP), sy + xblk[bx],                                \
                        d0 + dx, d1 + dx, d2 + dx, d3 + dx, shuf256, am256);                 \
                }                                                                            \
            }                                                                                \
            for (; bx < nbx; bx++) {                                                         \
                const u8* sblk = sy + xblk[bx];                                              \
                const u32 dx = bx << 4;                                                      \
                __m256i q0 = rsx_tile32_apply_avx2((OP), _mm256_loadu_si256((const __m256i*)(sblk)),       shuf256, am256); \
                __m256i q1 = rsx_tile32_apply_avx2((OP), _mm256_loadu_si256((const __m256i*)(sblk + 32u)), shuf256, am256); \
                const __m256i r01 = _mm256_permute4x64_epi64(q0, _MM_SHUFFLE(3, 1, 2, 0));   \
                const __m256i r23 = _mm256_permute4x64_epi64(q1, _MM_SHUFFLE(3, 1, 2, 0));   \
                _mm_storeu_si128((__m128i*)(d0 + dx), _mm256_castsi256_si128(r01));          \
                _mm_storeu_si128((__m128i*)(d1 + dx), _mm256_extracti128_si256(r01, 1));     \
                _mm_storeu_si128((__m128i*)(d2 + dx), _mm256_castsi256_si128(r23));          \
                _mm_storeu_si128((__m128i*)(d3 + dx), _mm256_extracti128_si256(r23, 1));     \
            }                                                                                \
        }                                                                                    \
    } while (0)
#else
#define RSX_TILE32_LOOP(OP, SHUF256, AM256, SHUF128, AM128)                                  \
    do {                                                                                     \
        const __m128i shuf128 = (SHUF128);                                                   \
        const __m128i am128   = (AM128);                                                     \
        (void)shuf128; (void)am128;                                                          \
        rsx_tile_row_counter yc;                                                             \
        rsx_tile_row_counter_init(&yc, l2w, l2h);                                            \
        for (u32 y = 0; y < h; y += 4u) {                                                    \
            const u8* sy = src + (size_t)rsx_tile_row_counter_next(&yc, y) * 4u;             \
            u8* d0 = d + (size_t)y * dst_pitch;                                              \
            u8* d1 = d0 + dst_pitch;                                                         \
            u8* d2 = d1 + dst_pitch;                                                         \
            u8* d3 = d2 + dst_pitch;                                                         \
            u32 bx = 0;                                                                      \
            if (w >= 8u) {                                                                   \
                for (; bx + 4u <= nbx; bx += 4u) {                                           \
                    const u32 dx = bx << 4;                                                  \
                    rsx_tile32_sse_2col((OP), sy + xblk[bx],                                 \
                        d0 + dx, d1 + dx, d2 + dx, d3 + dx, shuf128, am128);                 \
                    rsx_tile32_sse_2col((OP), sy + xblk[bx + 2u],                            \
                        d0 + dx + 32u, d1 + dx + 32u, d2 + dx + 32u, d3 + dx + 32u,          \
                        shuf128, am128);                                                     \
                }                                                                            \
                for (; bx + 2u <= nbx; bx += 2u) {                                           \
                    const u32 dx = bx << 4;                                                  \
                    rsx_tile32_sse_2col((OP), sy + xblk[bx],                                 \
                        d0 + dx, d1 + dx, d2 + dx, d3 + dx, shuf128, am128);                 \
                }                                                                            \
            }                                                                                \
            for (; bx < nbx; bx++) {                                                         \
                const u8* sblk = sy + xblk[bx];                                              \
                const u32 dx = bx << 4;                                                      \
                const __m128i a = rsx_tile32_apply_sse((OP), _mm_loadu_si128((const __m128i*)(sblk)),       shuf128, am128); \
                const __m128i b = rsx_tile32_apply_sse((OP), _mm_loadu_si128((const __m128i*)(sblk + 16u)), shuf128, am128); \
                const __m128i c = rsx_tile32_apply_sse((OP), _mm_loadu_si128((const __m128i*)(sblk + 32u)), shuf128, am128); \
                const __m128i e = rsx_tile32_apply_sse((OP), _mm_loadu_si128((const __m128i*)(sblk + 48u)), shuf128, am128); \
                _mm_storeu_si128((__m128i*)(d0 + dx), _mm_unpacklo_epi64(a, b));             \
                _mm_storeu_si128((__m128i*)(d1 + dx), _mm_unpackhi_epi64(a, b));             \
                _mm_storeu_si128((__m128i*)(d2 + dx), _mm_unpacklo_epi64(c, e));             \
                _mm_storeu_si128((__m128i*)(d3 + dx), _mm_unpackhi_epi64(c, e));             \
            }                                                                                \
        }                                                                                    \
    } while (0)
#endif

static void rsx_decode_swizzled_32bit_tiles(u8* d, u32 dst_pitch, const u8* src,
                                            u32 w, u32 h, u32 l2w, u32 l2h,
                                            rsx_tile32_op op, u32 amask_u32)
{
    /* w >= 4, h >= 4, POT, and w <= 4096 -> at most 1024 4-texel columns (4 KB stack). */
    u32 xblk[1024];
    const u32 nbx = w >> 2;
    rsx_fill_xblk4(xblk, nbx, l2w, l2h, 4u);

#ifdef RSX_TEX_AVX2
    const __m256i sh_argb = _mm256_setr_epi8(
        1, 2, 3, 0,  5, 6, 7, 4,  9, 10, 11, 8,  13, 14, 15, 12,
        1, 2, 3, 0,  5, 6, 7, 4,  9, 10, 11, 8,  13, 14, 15, 12);
    const __m256i sh_bs16 = _mm256_setr_epi8(
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14,
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14);
    const __m256i sh_bs32 = _mm256_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12,
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
    const __m256i am = _mm256_set1_epi32((int)amask_u32);
    const __m256i z = _mm256_setzero_si256();
#else
    const __m128i sh_argb = _mm_setr_epi8(1, 2, 3, 0,  5, 6, 7, 4,  9, 10, 11, 8,  13, 14, 15, 12);
    const __m128i sh_bs16 = _mm_setr_epi8(1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14);
    const __m128i sh_bs32 = _mm_setr_epi8(3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
    const __m128i am = _mm_set1_epi32((int)amask_u32);
    const __m128i z = _mm_setzero_si128();
#endif

    switch (op) {
    case RSX_TILE32_COPY:               RSX_TILE32_LOOP(RSX_TILE32_COPY,               z,       z,  z,       z);  break;
    case RSX_TILE32_COPY_AMASK:         RSX_TILE32_LOOP(RSX_TILE32_COPY_AMASK,         z,       am, z,       am); break;
    case RSX_TILE32_ARGB_TO_RGBA:       RSX_TILE32_LOOP(RSX_TILE32_ARGB_TO_RGBA,       sh_argb, z,  sh_argb, z);  break;
    case RSX_TILE32_ARGB_TO_RGBA_AMASK: RSX_TILE32_LOOP(RSX_TILE32_ARGB_TO_RGBA_AMASK, sh_argb, am, sh_argb, am); break;
    case RSX_TILE32_BSWAP16:            RSX_TILE32_LOOP(RSX_TILE32_BSWAP16,            sh_bs16, z,  sh_bs16, z);  break;
    case RSX_TILE32_BSWAP32:            RSX_TILE32_LOOP(RSX_TILE32_BSWAP32,            sh_bs32, z,  sh_bs32, z);  break;
    case RSX_TILE32_Y16X16_RGBA8:       RSX_TILE32_LOOP(RSX_TILE32_Y16X16_RGBA8,       z,       z,  z,       z);  break;
    case RSX_TILE32_DEPTH24:            RSX_TILE32_LOOP(RSX_TILE32_DEPTH24,            z,       z,  z,       z);  break;
    }
}
#undef RSX_TILE32_LOOP
#undef RSX_TILE32_NT_BODY

static inline __m128i rsx_deint_r8_128(__m128i v, __m128i shuf)
{
#ifdef RSX_TEX_SSSE3
    (void)shuf;
    return _mm_shuffle_epi8(v, shuf);
#else
    (void)shuf;
    v = _mm_shufflelo_epi16(v, _MM_SHUFFLE(3, 1, 2, 0));
    return _mm_shufflehi_epi16(v, _MM_SHUFFLE(3, 1, 2, 0));
#endif
}

static void rsx_decode_swizzled_r8_tiles(u8* d, u32 dst_pitch, const u8* src,
                                         u32 w, u32 h, u32 l2w, u32 l2h)
{
    u32 xblk[1024];
    const u32 nbx = w >> 2;
    rsx_fill_xblk4(xblk, nbx, l2w, l2h, 1u);

#ifdef RSX_TEX_AVX2
    const __m256i deint256 = _mm256_setr_epi8(
        0, 1, 4, 5,  2, 3, 6, 7,  8, 9, 12, 13,  10, 11, 14, 15,
        0, 1, 4, 5,  2, 3, 6, 7,  8, 9, 12, 13,  10, 11, 14, 15);
    const __m256i perm256 = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
#endif
    const __m128i deint128 = _mm_setr_epi8(
        0, 1, 4, 5,  2, 3, 6, 7,  8, 9, 12, 13,  10, 11, 14, 15);
    rsx_tile_row_counter yc;
    rsx_tile_row_counter_init(&yc, l2w, l2h);
    for (u32 y = 0; y < h; y += 4u) {
        const u8* sy = src + (size_t)rsx_tile_row_counter_next(&yc, y);
        u8* d0 = d + (size_t)y * dst_pitch;
        u8* d1 = d0 + dst_pitch;
        u8* d2 = d1 + dst_pitch;
        u8* d3 = d2 + dst_pitch;
        u32 bx = 0;
#ifdef RSX_TEX_AVX2
        if (w >= 8u) {
            for (; bx + 8u <= nbx; bx += 8u) {
                const u8* pa_s = sy + xblk[bx];
                const u8* pb_s = sy + xblk[bx + 2u];
                const u8* pc_s = sy + xblk[bx + 4u];
                const u8* pd_s = sy + xblk[bx + 6u];
                const __m256i pa = _mm256_permutevar8x32_epi32(
                    _mm256_shuffle_epi8(
                        _mm256_loadu_si256((const __m256i*)pa_s), deint256),
                    perm256);
                const __m256i pb = _mm256_permutevar8x32_epi32(
                    _mm256_shuffle_epi8(
                        _mm256_loadu_si256((const __m256i*)pb_s), deint256),
                    perm256);
                const __m256i pc = _mm256_permutevar8x32_epi32(
                    _mm256_shuffle_epi8(
                        _mm256_loadu_si256((const __m256i*)pc_s), deint256),
                    perm256);
                const __m256i pd = _mm256_permutevar8x32_epi32(
                    _mm256_shuffle_epi8(
                        _mm256_loadu_si256((const __m256i*)pd_s), deint256),
                    perm256);
                const __m256i ab01 = _mm256_unpacklo_epi64(pa, pb);
                const __m256i ab23 = _mm256_unpackhi_epi64(pa, pb);
                const __m256i cd01 = _mm256_unpacklo_epi64(pc, pd);
                const __m256i cd23 = _mm256_unpackhi_epi64(pc, pd);
                const u32 dx = bx << 2;
                _mm256_storeu_si256((__m256i*)(d0 + dx),
                    _mm256_permute2x128_si256(ab01, cd01, 0x20));
                _mm256_storeu_si256((__m256i*)(d1 + dx),
                    _mm256_permute2x128_si256(ab23, cd23, 0x20));
                _mm256_storeu_si256((__m256i*)(d2 + dx),
                    _mm256_permute2x128_si256(ab01, cd01, 0x31));
                _mm256_storeu_si256((__m256i*)(d3 + dx),
                    _mm256_permute2x128_si256(ab23, cd23, 0x31));
            }
            for (; bx + 4u <= nbx; bx += 4u) {
                const u8* pa_s = sy + xblk[bx];
                const u8* pb_s = sy + xblk[bx + 2u];
                const __m256i pa = _mm256_permutevar8x32_epi32(
                    _mm256_shuffle_epi8(
                        _mm256_loadu_si256((const __m256i*)pa_s), deint256),
                    perm256);
                const __m256i pb = _mm256_permutevar8x32_epi32(
                    _mm256_shuffle_epi8(
                        _mm256_loadu_si256((const __m256i*)pb_s), deint256),
                    perm256);
                const __m128i a01 = _mm256_castsi256_si128(pa);
                const __m128i a23 = _mm256_extracti128_si256(pa, 1);
                const __m128i b01 = _mm256_castsi256_si128(pb);
                const __m128i b23 = _mm256_extracti128_si256(pb, 1);
                const u32 dx = bx << 2;
                _mm_storeu_si128((__m128i*)(d0 + dx), _mm_unpacklo_epi64(a01, b01));
                _mm_storeu_si128((__m128i*)(d1 + dx), _mm_unpackhi_epi64(a01, b01));
                _mm_storeu_si128((__m128i*)(d2 + dx), _mm_unpacklo_epi64(a23, b23));
                _mm_storeu_si128((__m128i*)(d3 + dx), _mm_unpackhi_epi64(a23, b23));
            }
            for (; bx + 2u <= nbx; bx += 2u) {
                const u8* sblk = sy + xblk[bx];
                const u32 dx = bx << 2;
                const __m256i v = _mm256_shuffle_epi8(
                    _mm256_loadu_si256((const __m256i*)sblk), deint256);
                const __m256i p = _mm256_permutevar8x32_epi32(v, perm256);
                const __m128i r01 = _mm256_castsi256_si128(p);
                const __m128i r23 = _mm256_extracti128_si256(p, 1);
                _mm_storel_epi64((__m128i*)(d0 + dx), r01);
                _mm_storeh_pi((__m64*)(d1 + dx), _mm_castsi128_ps(r01));
                _mm_storel_epi64((__m128i*)(d2 + dx), r23);
                _mm_storeh_pi((__m64*)(d3 + dx), _mm_castsi128_ps(r23));
            }
        }
#else
        if (w >= 8u) {
            for (; bx + 4u <= nbx; bx += 4u) {
                const u8* sa = sy + xblk[bx];
                const u8* sb = sy + xblk[bx + 2u];
                const __m128i va0 = rsx_deint_r8_128(
                    _mm_loadu_si128((const __m128i*)sa), deint128);
                const __m128i vb0 = rsx_deint_r8_128(
                    _mm_loadu_si128((const __m128i*)(sa + 16u)), deint128);
                const __m128i r01a = _mm_unpacklo_epi32(va0, vb0);
                const __m128i r23a = _mm_unpackhi_epi32(va0, vb0);
                const __m128i va1 = rsx_deint_r8_128(
                    _mm_loadu_si128((const __m128i*)sb), deint128);
                const __m128i vb1 = rsx_deint_r8_128(
                    _mm_loadu_si128((const __m128i*)(sb + 16u)), deint128);
                const __m128i r01b = _mm_unpacklo_epi32(va1, vb1);
                const __m128i r23b = _mm_unpackhi_epi32(va1, vb1);
                const u32 dx = bx << 2;
                _mm_storeu_si128((__m128i*)(d0 + dx),
                    _mm_unpacklo_epi64(r01a, r01b));
                _mm_storeu_si128((__m128i*)(d1 + dx),
                    _mm_unpackhi_epi64(r01a, r01b));
                _mm_storeu_si128((__m128i*)(d2 + dx),
                    _mm_unpacklo_epi64(r23a, r23b));
                _mm_storeu_si128((__m128i*)(d3 + dx),
                    _mm_unpackhi_epi64(r23a, r23b));
            }
            for (; bx + 2u <= nbx; bx += 2u) {
                const u8* sblk = sy + xblk[bx];
                const u32 dx = bx << 2;
                const __m128i va = rsx_deint_r8_128(
                    _mm_loadu_si128((const __m128i*)sblk), deint128);
                const __m128i vb = rsx_deint_r8_128(
                    _mm_loadu_si128((const __m128i*)(sblk + 16u)), deint128);
                const __m128i r01 = _mm_unpacklo_epi32(va, vb);
                const __m128i r23 = _mm_unpackhi_epi32(va, vb);
                _mm_storel_epi64((__m128i*)(d0 + dx), r01);
                _mm_storeh_pi((__m64*)(d1 + dx), _mm_castsi128_ps(r01));
                _mm_storel_epi64((__m128i*)(d2 + dx), r23);
                _mm_storeh_pi((__m64*)(d3 + dx), _mm_castsi128_ps(r23));
            }
        }
#endif
        for (; bx < nbx; bx++) {
            const u8* sblk = sy + xblk[bx];
            const u32 dx = bx << 2;
            const __m128i v = rsx_deint_r8_128(
                _mm_loadu_si128((const __m128i*)sblk), deint128);
            const u32 r0 = (u32)_mm_cvtsi128_si32(v);
            const u32 r1 = (u32)_mm_cvtsi128_si32(_mm_srli_si128(v, 4));
            const u32 r2 = (u32)_mm_cvtsi128_si32(_mm_srli_si128(v, 8));
            const u32 r3 = (u32)_mm_cvtsi128_si32(_mm_srli_si128(v, 12));
            memcpy(d0 + dx, &r0, 4);
            memcpy(d1 + dx, &r1, 4);
            memcpy(d2 + dx, &r2, 4);
            memcpy(d3 + dx, &r3, 4);
        }
    }
}

/* Swizzled 16-bit texels (R8G8 raw copy, R16 bswap16, or packed16 -> RGBA8),
 * specialized outside the inner tile loop so there are zero per-tile branches. */
#ifdef RSX_TEX_AVX2
#define RSX_TILE16_AVX2_BODY(MODE, BASEF)                                                    \
    if (w >= 8u) {                                                                           \
        if ((MODE) != 2) {                                                                   \
            for (; bx + 4u <= nbx; bx += 4u) {                                               \
                const u8* sblka = sy + xblk[bx];                                             \
                const u8* sblkb = sy + xblk[bx + 2u];                                        \
                const u32 dx = bx << 3;                                                      \
                __m256i v0a = _mm256_loadu_si256((const __m256i*)(sblka));                   \
                __m256i v1a = _mm256_loadu_si256((const __m256i*)(sblka + 32u));             \
                __m256i v0b = _mm256_loadu_si256((const __m256i*)(sblkb));                   \
                __m256i v1b = _mm256_loadu_si256((const __m256i*)(sblkb + 32u));             \
                if ((MODE) == 1) {                                                           \
                    v0a = _mm256_shuffle_epi8(v0a, bs16_256);                                \
                    v1a = _mm256_shuffle_epi8(v1a, bs16_256);                                \
                    v0b = _mm256_shuffle_epi8(v0b, bs16_256);                                \
                    v1b = _mm256_shuffle_epi8(v1b, bs16_256);                                \
                }                                                                            \
                const __m256i p0a = _mm256_shuffle_epi32(v0a, _MM_SHUFFLE(3, 1, 2, 0));      \
                const __m256i p1a = _mm256_shuffle_epi32(v1a, _MM_SHUFFLE(3, 1, 2, 0));      \
                const __m256i p0b = _mm256_shuffle_epi32(v0b, _MM_SHUFFLE(3, 1, 2, 0));      \
                const __m256i p1b = _mm256_shuffle_epi32(v1b, _MM_SHUFFLE(3, 1, 2, 0));      \
                const __m256i r02a = _mm256_unpacklo_epi64(p0a, p1a);                        \
                const __m256i r13a = _mm256_unpackhi_epi64(p0a, p1a);                        \
                const __m256i r02b = _mm256_unpacklo_epi64(p0b, p1b);                        \
                const __m256i r13b = _mm256_unpackhi_epi64(p0b, p1b);                        \
                _mm256_storeu_si256((__m256i*)(d0 + dx), _mm256_permute2x128_si256(r02a, r02b, 0x20)); \
                _mm256_storeu_si256((__m256i*)(d1 + dx), _mm256_permute2x128_si256(r13a, r13b, 0x20)); \
                _mm256_storeu_si256((__m256i*)(d2 + dx), _mm256_permute2x128_si256(r02a, r02b, 0x31)); \
                _mm256_storeu_si256((__m256i*)(d3 + dx), _mm256_permute2x128_si256(r13a, r13b, 0x31)); \
            }                                                                                \
        }                                                                                    \
        for (; bx + 2u <= nbx; bx += 2u) {                                                   \
            const u8* sblk = sy + xblk[bx];                                                  \
            const u32 dx = bx << ((MODE) == 2 ? 4u : 3u);                                    \
            __m256i v0 = _mm256_loadu_si256((const __m256i*)(sblk));                         \
            __m256i v1 = _mm256_loadu_si256((const __m256i*)(sblk + 32u));                   \
            if ((MODE) == 1) {                                                               \
                v0 = _mm256_shuffle_epi8(v0, bs16_256);                                      \
                v1 = _mm256_shuffle_epi8(v1, bs16_256);                                      \
            }                                                                                \
            const __m256i p0 = _mm256_shuffle_epi32(v0, _MM_SHUFFLE(3, 1, 2, 0));            \
            const __m256i p1 = _mm256_shuffle_epi32(v1, _MM_SHUFFLE(3, 1, 2, 0));            \
            const __m256i r02 = _mm256_unpacklo_epi64(p0, p1);                               \
            const __m256i r13 = _mm256_unpackhi_epi64(p0, p1);                               \
            if ((MODE) == 2) {                                                               \
                __m256i a02, b02, a13, b13;                                                  \
                rsx_unpack_16x_packed16_avx2_inlane((BASEF), r02, &a02, &b02);               \
                rsx_unpack_16x_packed16_avx2_inlane((BASEF), r13, &a13, &b13);               \
                _mm256_storeu_si256((__m256i*)(d0 + dx), _mm256_permute2x128_si256(a02, b02, 0x20)); \
                _mm256_storeu_si256((__m256i*)(d1 + dx), _mm256_permute2x128_si256(a13, b13, 0x20)); \
                _mm256_storeu_si256((__m256i*)(d2 + dx), _mm256_permute2x128_si256(a02, b02, 0x31)); \
                _mm256_storeu_si256((__m256i*)(d3 + dx), _mm256_permute2x128_si256(a13, b13, 0x31)); \
            } else {                                                                         \
                _mm_storeu_si128((__m128i*)(d0 + dx), _mm256_castsi256_si128(r02));          \
                _mm_storeu_si128((__m128i*)(d1 + dx), _mm256_castsi256_si128(r13));          \
                _mm_storeu_si128((__m128i*)(d2 + dx), _mm256_extracti128_si256(r02, 1));     \
                _mm_storeu_si128((__m128i*)(d3 + dx), _mm256_extracti128_si256(r13, 1));     \
            }                                                                                \
        }                                                                                    \
    }
#else
#define RSX_TILE16_AVX2_BODY(MODE, BASEF)
#endif

/* SSE2/SSSE3 two-tile body: two adjacent 4x4 tiles form an 8x4 Morton tile
 * (64 B at 2 B/texel) for w >= 8, so each output row is one contiguous 16-byte
 * store instead of two 8-byte stores. */
static inline __m128i rsx_tile_bs16_128(__m128i v, __m128i shuf)
{
#ifdef RSX_TEX_SSSE3
    (void)shuf;
    return _mm_shuffle_epi8(v, shuf);
#else
    (void)shuf;
    return rsx_bswap16x8_sse2(v);
#endif
}

#ifdef RSX_TEX_AVX2
#define RSX_TILE16_SSE2_BODY(MODE, BASEF)
#else
#define RSX_TILE16_SSE2_2COL(MODE, BASEF, SBLK, DX)                                          \
    do {                                                                                     \
        const u8* sblk = (SBLK);                                                             \
        const u32 dxv = (DX);                                                                \
        __m128i v0a = _mm_loadu_si128((const __m128i*)(sblk));                               \
        __m128i v1a = _mm_loadu_si128((const __m128i*)(sblk + 16u));                         \
        __m128i v0b = _mm_loadu_si128((const __m128i*)(sblk + 32u));                         \
        __m128i v1b = _mm_loadu_si128((const __m128i*)(sblk + 48u));                         \
        if ((MODE) == 1) {                                                                   \
            v0a = rsx_tile_bs16_128(v0a, bs16_128);                                          \
            v1a = rsx_tile_bs16_128(v1a, bs16_128);                                          \
            v0b = rsx_tile_bs16_128(v0b, bs16_128);                                          \
            v1b = rsx_tile_bs16_128(v1b, bs16_128);                                          \
        }                                                                                    \
        const __m128i r01a = _mm_shuffle_epi32(v0a, _MM_SHUFFLE(3, 1, 2, 0));                \
        const __m128i r23a = _mm_shuffle_epi32(v1a, _MM_SHUFFLE(3, 1, 2, 0));                \
        const __m128i r01b = _mm_shuffle_epi32(v0b, _MM_SHUFFLE(3, 1, 2, 0));                \
        const __m128i r23b = _mm_shuffle_epi32(v1b, _MM_SHUFFLE(3, 1, 2, 0));                \
        if ((MODE) == 2) {                                                                   \
            __m128i u0, u1;                                                                  \
            rsx_unpack_8x_packed16_sse((BASEF), r01a, &u0, &u1);                             \
            _mm_storeu_si128((__m128i*)(d0 + dxv), u0);                                      \
            _mm_storeu_si128((__m128i*)(d1 + dxv), u1);                                      \
            rsx_unpack_8x_packed16_sse((BASEF), r23a, &u0, &u1);                             \
            _mm_storeu_si128((__m128i*)(d2 + dxv), u0);                                      \
            _mm_storeu_si128((__m128i*)(d3 + dxv), u1);                                      \
            rsx_unpack_8x_packed16_sse((BASEF), r01b, &u0, &u1);                             \
            _mm_storeu_si128((__m128i*)(d0 + dxv + 16u), u0);                                \
            _mm_storeu_si128((__m128i*)(d1 + dxv + 16u), u1);                                \
            rsx_unpack_8x_packed16_sse((BASEF), r23b, &u0, &u1);                             \
            _mm_storeu_si128((__m128i*)(d2 + dxv + 16u), u0);                                \
            _mm_storeu_si128((__m128i*)(d3 + dxv + 16u), u1);                                \
        } else {                                                                             \
            _mm_storeu_si128((__m128i*)(d0 + dxv), _mm_unpacklo_epi64(r01a, r01b));          \
            _mm_storeu_si128((__m128i*)(d1 + dxv), _mm_unpackhi_epi64(r01a, r01b));          \
            _mm_storeu_si128((__m128i*)(d2 + dxv), _mm_unpacklo_epi64(r23a, r23b));          \
            _mm_storeu_si128((__m128i*)(d3 + dxv), _mm_unpackhi_epi64(r23a, r23b));          \
        }                                                                                    \
    } while (0)

#define RSX_TILE16_SSE2_BODY(MODE, BASEF)                                                    \
    if (w >= 8u) {                                                                           \
        if ((MODE) != 2) {                                                                   \
            for (; bx + 4u <= nbx; bx += 4u) {                                               \
                const u32 dx = bx << 3;                                                      \
                RSX_TILE16_SSE2_2COL(MODE, BASEF, sy + xblk[bx], dx);                        \
                RSX_TILE16_SSE2_2COL(MODE, BASEF, sy + xblk[bx + 2u], dx + 16u);             \
            }                                                                                \
        }                                                                                    \
        for (; bx + 2u <= nbx; bx += 2u) {                                                   \
            const u32 dx = bx << ((MODE) == 2 ? 4u : 3u);                                    \
            RSX_TILE16_SSE2_2COL(MODE, BASEF, sy + xblk[bx], dx);                            \
        }                                                                                    \
    }
#endif

#define RSX_TILE16_LOOP(MODE, BASEF)                                                         \
    do {                                                                                     \
        rsx_tile_row_counter yc;                                                             \
        rsx_tile_row_counter_init(&yc, l2w, l2h);                                            \
        for (u32 y = 0; y < h; y += 4u) {                                                    \
            const u8* sy = src + (size_t)rsx_tile_row_counter_next(&yc, y) * 2u;             \
            u8* d0 = d + (size_t)y * dst_pitch;                                              \
            u8* d1 = d0 + dst_pitch;                                                         \
            u8* d2 = d1 + dst_pitch;                                                         \
            u8* d3 = d2 + dst_pitch;                                                         \
            u32 bx = 0;                                                                      \
            RSX_TILE16_AVX2_BODY(MODE, BASEF)                                                \
            RSX_TILE16_SSE2_BODY(MODE, BASEF)                                                \
            for (; bx < nbx; bx++) {                                                         \
                const u8* sblk = sy + xblk[bx];                                              \
                const u32 dx = bx << ((MODE) == 2 ? 4u : 3u);                                \
                __m128i v0 = _mm_loadu_si128((const __m128i*)(sblk));                        \
                __m128i v1 = _mm_loadu_si128((const __m128i*)(sblk + 16u));                  \
                if ((MODE) == 1) {                                                           \
                    v0 = rsx_tile_bs16_128(v0, bs16_128);                                    \
                    v1 = rsx_tile_bs16_128(v1, bs16_128);                                    \
                }                                                                            \
                const __m128i r01 = _mm_shuffle_epi32(v0, _MM_SHUFFLE(3, 1, 2, 0));          \
                const __m128i r23 = _mm_shuffle_epi32(v1, _MM_SHUFFLE(3, 1, 2, 0));          \
                if ((MODE) == 2) {                                                           \
                    __m128i u0, u1;                                                          \
                    rsx_unpack_8x_packed16_sse((BASEF), r01, &u0, &u1);                      \
                    _mm_storeu_si128((__m128i*)(d0 + dx), u0);                               \
                    _mm_storeu_si128((__m128i*)(d1 + dx), u1);                               \
                    rsx_unpack_8x_packed16_sse((BASEF), r23, &u0, &u1);                      \
                    _mm_storeu_si128((__m128i*)(d2 + dx), u0);                               \
                    _mm_storeu_si128((__m128i*)(d3 + dx), u1);                               \
                } else {                                                                     \
                    _mm_storel_epi64((__m128i*)(d0 + dx), r01);                              \
                    _mm_storeh_pi((__m64*)(d1 + dx), _mm_castsi128_ps(r01));                 \
                    _mm_storel_epi64((__m128i*)(d2 + dx), r23);                              \
                    _mm_storeh_pi((__m64*)(d3 + dx), _mm_castsi128_ps(r23));                 \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
    } while (0)

static void rsx_decode_swizzled_16bit_tiles(const rsx_tex_layout* tl, u8* d,
                                            u32 dst_pitch, const u8* src,
                                            u32 w, u32 h, u32 l2w, u32 l2h,
                                            int mode /* 0=copy, 1=bswap16, 2=packed16 */)
{
    u32 xblk[1024];
    const u32 nbx = w >> 2;
    rsx_fill_xblk4(xblk, nbx, l2w, l2h, 2u);

#ifdef RSX_TEX_AVX2
    const __m256i bs16_256 = _mm256_setr_epi8(
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14,
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14);
    (void)bs16_256;
#endif
    const __m128i bs16_128 = _mm_setr_epi8(
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14);
    (void)bs16_128;

    if (mode == 0) {
        RSX_TILE16_LOOP(0, 0);
    } else if (mode == 1) {
        RSX_TILE16_LOOP(1, 0);
    } else {
        switch (tl->base_format) {
        case 0x82u: RSX_TILE16_LOOP(2, 0x82u); break;
        case 0x83u: RSX_TILE16_LOOP(2, 0x83u); break;
        case 0x84u: RSX_TILE16_LOOP(2, 0x84u); break;
        case 0x97u: RSX_TILE16_LOOP(2, 0x97u); break;
        default:    RSX_TILE16_LOOP(2, 0x9Du); break;
        }
    }
}
#undef RSX_TILE16_LOOP
#undef RSX_TILE16_SSE2_2COL
#undef RSX_TILE16_SSE2_BODY
#undef RSX_TILE16_AVX2_BODY

/* Swizzled 64-bit texels (R16G16B16A16F: 0x9A) in 4x4 (128 B) cache-line tiles. */
#ifdef RSX_TEX_AVX2
static inline void rsx_tile64_avx2_bswap16_store(const u8* sblk,
                                                 u8* d0, u8* d1, u8* d2, u8* d3,
                                                 __m256i bs16)
{
    const __m256i q0 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sblk)),       bs16);
    const __m256i q1 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sblk + 32u)), bs16);
    const __m256i q2 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sblk + 64u)), bs16);
    const __m256i q3 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sblk + 96u)), bs16);
    _mm256_storeu_si256((__m256i*)(d0), _mm256_permute2x128_si256(q0, q1, 0x20));
    _mm256_storeu_si256((__m256i*)(d1), _mm256_permute2x128_si256(q0, q1, 0x31));
    _mm256_storeu_si256((__m256i*)(d2), _mm256_permute2x128_si256(q2, q3, 0x20));
    _mm256_storeu_si256((__m256i*)(d3), _mm256_permute2x128_si256(q2, q3, 0x31));
}
#endif

static void rsx_decode_swizzled_64bit_bswap16_tiles(u8* d, u32 dst_pitch,
                                                    const u8* src, u32 w, u32 h,
                                                    u32 l2w, u32 l2h)
{
    u32 xblk[1024];
    const u32 nbx = w >> 2;
    rsx_fill_xblk4(xblk, nbx, l2w, l2h, 8u);

#ifdef RSX_TEX_AVX2
    const __m256i bs16 = _mm256_setr_epi8(
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14,
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14);
#else
    const __m128i bs16 = _mm_setr_epi8(
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14);
#endif

    rsx_tile_row_counter yc;
    rsx_tile_row_counter_init(&yc, l2w, l2h);
    for (u32 y = 0; y < h; y += 4u) {
        const u8* sy = src + (size_t)rsx_tile_row_counter_next(&yc, y) * 8u;
        u8* d0 = d + (size_t)y * dst_pitch;
        u8* d1 = d0 + dst_pitch;
        u8* d2 = d1 + dst_pitch;
        u8* d3 = d2 + dst_pitch;
        u32 bx = 0;
#ifdef RSX_TEX_AVX2
        if (w >= 8u) {
            for (; bx + 2u <= nbx; bx += 2u) {
                const u32 dx = bx << 5;
                rsx_tile64_avx2_bswap16_store(sy + xblk[bx],
                    d0 + dx, d1 + dx, d2 + dx, d3 + dx, bs16);
                rsx_tile64_avx2_bswap16_store(sy + xblk[bx + 1u],
                    d0 + dx + 32u, d1 + dx + 32u, d2 + dx + 32u, d3 + dx + 32u,
                    bs16);
            }
        }
        for (; bx < nbx; bx++) {
            const u32 dx = bx << 5;
            rsx_tile64_avx2_bswap16_store(sy + xblk[bx],
                d0 + dx, d1 + dx, d2 + dx, d3 + dx, bs16);
        }
#else
        if (w >= 8u) {
            for (; bx + 2u <= nbx; bx += 2u) {
                const u32 dx = bx << 5;
                const u8* sa = sy + xblk[bx];
                const u8* sb = sy + xblk[bx + 1u];
                _mm_storeu_si128((__m128i*)(d0 + dx),        rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sa)),       bs16));
                _mm_storeu_si128((__m128i*)(d1 + dx),        rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sa + 16u)), bs16));
                _mm_storeu_si128((__m128i*)(d0 + dx + 16u),  rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sa + 32u)), bs16));
                _mm_storeu_si128((__m128i*)(d1 + dx + 16u),  rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sa + 48u)), bs16));
                _mm_storeu_si128((__m128i*)(d2 + dx),        rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sa + 64u)), bs16));
                _mm_storeu_si128((__m128i*)(d3 + dx),        rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sa + 80u)), bs16));
                _mm_storeu_si128((__m128i*)(d2 + dx + 16u),  rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sa + 96u)), bs16));
                _mm_storeu_si128((__m128i*)(d3 + dx + 16u),  rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sa + 112u)), bs16));
                _mm_storeu_si128((__m128i*)(d0 + dx + 32u),  rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sb)),       bs16));
                _mm_storeu_si128((__m128i*)(d1 + dx + 32u),  rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sb + 16u)), bs16));
                _mm_storeu_si128((__m128i*)(d0 + dx + 48u),  rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sb + 32u)), bs16));
                _mm_storeu_si128((__m128i*)(d1 + dx + 48u),  rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sb + 48u)), bs16));
                _mm_storeu_si128((__m128i*)(d2 + dx + 32u),  rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sb + 64u)), bs16));
                _mm_storeu_si128((__m128i*)(d3 + dx + 32u),  rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sb + 80u)), bs16));
                _mm_storeu_si128((__m128i*)(d2 + dx + 48u),  rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sb + 96u)), bs16));
                _mm_storeu_si128((__m128i*)(d3 + dx + 48u),  rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sb + 112u)), bs16));
            }
        }
        for (; bx < nbx; bx++) {
            const u8* sblk = sy + xblk[bx];
            const u32 dx = bx << 5;
            _mm_storeu_si128((__m128i*)(d0 + dx),       rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sblk)),        bs16));
            _mm_storeu_si128((__m128i*)(d1 + dx),       rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sblk + 16u)),  bs16));
            _mm_storeu_si128((__m128i*)(d0 + dx + 16u), rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sblk + 32u)),  bs16));
            _mm_storeu_si128((__m128i*)(d1 + dx + 16u), rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sblk + 48u)),  bs16));
            _mm_storeu_si128((__m128i*)(d2 + dx),       rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sblk + 64u)),  bs16));
            _mm_storeu_si128((__m128i*)(d3 + dx),       rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sblk + 80u)),  bs16));
            _mm_storeu_si128((__m128i*)(d2 + dx + 16u), rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sblk + 96u)),  bs16));
            _mm_storeu_si128((__m128i*)(d3 + dx + 16u), rsx_tile_bs16_128(_mm_loadu_si128((const __m128i*)(sblk + 112u)), bs16));
        }
#endif
    }
}

/* Swizzled 128-bit texels (R32G32B32A32F: 0x9B) in 4x4 (256 B) tiles. */
#ifndef RSX_TEX_AVX2
static inline __m128i rsx_tile_bs32_128(__m128i v, __m128i shuf)
{
#ifdef RSX_TEX_SSSE3
    (void)shuf;
    return _mm_shuffle_epi8(v, shuf);
#else
    (void)shuf;
    return rsx_bswap32x4_sse2(v);
#endif
}
#endif

static void rsx_decode_swizzled_128bit_bswap32_tiles(u8* d, u32 dst_pitch,
                                                     const u8* src, u32 w, u32 h,
                                                     u32 l2w, u32 l2h)
{
    u32 xblk[1024];
    const u32 nbx = w >> 2;
    rsx_fill_xblk4(xblk, nbx, l2w, l2h, 16u);

#ifdef RSX_TEX_AVX2
    const __m256i bs32 = _mm256_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12,
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
#else
    const __m128i bs32 = _mm_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
#endif

    rsx_tile_row_counter yc;
    rsx_tile_row_counter_init(&yc, l2w, l2h);
    for (u32 y = 0; y < h; y += 4u) {
        const u8* sy = src + (size_t)rsx_tile_row_counter_next(&yc, y) * 16u;
        u8* d0 = d + (size_t)y * dst_pitch;
        u8* d1 = d0 + dst_pitch;
        u8* d2 = d1 + dst_pitch;
        u8* d3 = d2 + dst_pitch;
        for (u32 bx = 0; bx < nbx; bx++) {
            const u8* sblk = sy + xblk[bx];
            const u32 dx = bx << 6;
#ifdef RSX_TEX_AVX2
            _mm256_storeu_si256((__m256i*)(d0 + dx),       _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sblk)),        bs32));
            _mm256_storeu_si256((__m256i*)(d1 + dx),       _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sblk + 32u)),  bs32));
            _mm256_storeu_si256((__m256i*)(d0 + dx + 32u), _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sblk + 64u)),  bs32));
            _mm256_storeu_si256((__m256i*)(d1 + dx + 32u), _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sblk + 96u)),  bs32));
            _mm256_storeu_si256((__m256i*)(d2 + dx),       _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sblk + 128u)), bs32));
            _mm256_storeu_si256((__m256i*)(d3 + dx),       _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sblk + 160u)), bs32));
            _mm256_storeu_si256((__m256i*)(d2 + dx + 32u), _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sblk + 192u)), bs32));
            _mm256_storeu_si256((__m256i*)(d3 + dx + 32u), _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sblk + 224u)), bs32));
#else
            _mm_storeu_si128((__m128i*)(d0 + dx),       rsx_tile_bs32_128(_mm_loadu_si128((const __m128i*)(sblk)),        bs32));
            _mm_storeu_si128((__m128i*)(d0 + dx + 16u), rsx_tile_bs32_128(_mm_loadu_si128((const __m128i*)(sblk + 16u)),  bs32));
            _mm_storeu_si128((__m128i*)(d1 + dx),       rsx_tile_bs32_128(_mm_loadu_si128((const __m128i*)(sblk + 32u)),  bs32));
            _mm_storeu_si128((__m128i*)(d1 + dx + 16u), rsx_tile_bs32_128(_mm_loadu_si128((const __m128i*)(sblk + 48u)),  bs32));
            _mm_storeu_si128((__m128i*)(d0 + dx + 32u), rsx_tile_bs32_128(_mm_loadu_si128((const __m128i*)(sblk + 64u)),  bs32));
            _mm_storeu_si128((__m128i*)(d0 + dx + 48u), rsx_tile_bs32_128(_mm_loadu_si128((const __m128i*)(sblk + 80u)),  bs32));
            _mm_storeu_si128((__m128i*)(d1 + dx + 32u), rsx_tile_bs32_128(_mm_loadu_si128((const __m128i*)(sblk + 96u)),  bs32));
            _mm_storeu_si128((__m128i*)(d1 + dx + 48u), rsx_tile_bs32_128(_mm_loadu_si128((const __m128i*)(sblk + 112u)), bs32));
            _mm_storeu_si128((__m128i*)(d2 + dx),       rsx_tile_bs32_128(_mm_loadu_si128((const __m128i*)(sblk + 128u)), bs32));
            _mm_storeu_si128((__m128i*)(d2 + dx + 16u), rsx_tile_bs32_128(_mm_loadu_si128((const __m128i*)(sblk + 144u)), bs32));
            _mm_storeu_si128((__m128i*)(d3 + dx),       rsx_tile_bs32_128(_mm_loadu_si128((const __m128i*)(sblk + 160u)), bs32));
            _mm_storeu_si128((__m128i*)(d3 + dx + 16u), rsx_tile_bs32_128(_mm_loadu_si128((const __m128i*)(sblk + 176u)), bs32));
            _mm_storeu_si128((__m128i*)(d2 + dx + 32u), rsx_tile_bs32_128(_mm_loadu_si128((const __m128i*)(sblk + 192u)), bs32));
            _mm_storeu_si128((__m128i*)(d2 + dx + 48u), rsx_tile_bs32_128(_mm_loadu_si128((const __m128i*)(sblk + 208u)), bs32));
            _mm_storeu_si128((__m128i*)(d3 + dx + 32u), rsx_tile_bs32_128(_mm_loadu_si128((const __m128i*)(sblk + 224u)), bs32));
            _mm_storeu_si128((__m128i*)(d3 + dx + 48u), rsx_tile_bs32_128(_mm_loadu_si128((const __m128i*)(sblk + 240u)), bs32));
#endif
        }
    }
}
#elif defined(RSX_TEX_NEON)
static inline void rsx_store_u64_neon(u8* p, uint64x1_t v)
{
    const u64 x = vget_lane_u64(v, 0);
    memcpy(p, &x, 8);
}

static inline uint8x16_t rsx_tile32_apply_neon(rsx_tile32_op op, uint8x16_t v,
                                               uint8x16_t shuf, uint8x16_t amask)
{
    switch (op) {
    case RSX_TILE32_COPY:               return v;
    case RSX_TILE32_COPY_AMASK:         return vorrq_u8(v, amask);
    case RSX_TILE32_ARGB_TO_RGBA:       return vqtbl1q_u8(v, shuf);
    case RSX_TILE32_ARGB_TO_RGBA_AMASK: return vorrq_u8(vqtbl1q_u8(v, shuf), amask);
    case RSX_TILE32_BSWAP16:            return vqtbl1q_u8(v, shuf);
    case RSX_TILE32_BSWAP32:            return vqtbl1q_u8(v, shuf);
    case RSX_TILE32_Y16X16_RGBA8:       return rsx_y16x16_4x_neon(v);
    case RSX_TILE32_DEPTH24:            return rsx_depth24_4x_neon(v);
    }
    return v;
}

static inline void rsx_tile32_neon_1col(rsx_tile32_op op, const u8* sblk,
                                        u8* d0, u8* d1, u8* d2, u8* d3,
                                        uint8x16_t shuf, uint8x16_t amask)
{
    const uint8x16_t v0 = rsx_tile32_apply_neon(op, vld1q_u8(sblk),       shuf, amask);
    const uint8x16_t v1 = rsx_tile32_apply_neon(op, vld1q_u8(sblk + 16u), shuf, amask);
    const uint8x16_t v2 = rsx_tile32_apply_neon(op, vld1q_u8(sblk + 32u), shuf, amask);
    const uint8x16_t v3 = rsx_tile32_apply_neon(op, vld1q_u8(sblk + 48u), shuf, amask);
    const uint64x2_t qa = vreinterpretq_u64_u8(v0);
    const uint64x2_t qb = vreinterpretq_u64_u8(v1);
    const uint64x2_t qc = vreinterpretq_u64_u8(v2);
    const uint64x2_t qd = vreinterpretq_u64_u8(v3);
    vst1q_u8(d0, vreinterpretq_u8_u64(vzip1q_u64(qa, qb)));
    vst1q_u8(d1, vreinterpretq_u8_u64(vzip2q_u64(qa, qb)));
    vst1q_u8(d2, vreinterpretq_u8_u64(vzip1q_u64(qc, qd)));
    vst1q_u8(d3, vreinterpretq_u8_u64(vzip2q_u64(qc, qd)));
}

#define RSX_TILE32_NEON_LOOP(OP, SHUFVEC, AMVEC)                                            \
    do {                                                                                    \
        const uint8x16_t shuf_v = (SHUFVEC);                                                \
        const uint8x16_t am_v = (AMVEC);                                                    \
        (void)shuf_v; (void)am_v;                                                           \
        rsx_tile_row_counter yc;                                                            \
        rsx_tile_row_counter_init(&yc, l2w, l2h);                                           \
        for (u32 y = 0; y < h; y += 4u) {                                                   \
            const u8* sy = src + (size_t)rsx_tile_row_counter_next(&yc, y) * 4u;            \
            u8* d0 = d + (size_t)y * dst_pitch;                                             \
            u8* d1 = d0 + dst_pitch;                                                        \
            u8* d2 = d1 + dst_pitch;                                                        \
            u8* d3 = d2 + dst_pitch;                                                        \
            u32 bx = 0;                                                                     \
            if (w >= 8u) {                                                                  \
                for (; bx + 2u <= nbx; bx += 2u) {                                          \
                    const u32 dx = bx << 4;                                                 \
                    rsx_tile32_neon_1col((OP), sy + xblk[bx],                               \
                        d0 + dx, d1 + dx, d2 + dx, d3 + dx, shuf_v, am_v);                  \
                    rsx_tile32_neon_1col((OP), sy + xblk[bx + 1u],                          \
                        d0 + dx + 16u, d1 + dx + 16u, d2 + dx + 16u, d3 + dx + 16u,         \
                        shuf_v, am_v);                                                      \
                }                                                                           \
            }                                                                               \
            for (; bx < nbx; bx++) {                                                        \
                const u32 dx = bx << 4;                                                     \
                rsx_tile32_neon_1col((OP), sy + xblk[bx],                                   \
                    d0 + dx, d1 + dx, d2 + dx, d3 + dx, shuf_v, am_v);                      \
            }                                                                               \
        }                                                                                   \
    } while (0)

static void rsx_decode_swizzled_32bit_tiles(u8* d, u32 dst_pitch, const u8* src,
                                            u32 w, u32 h, u32 l2w, u32 l2h,
                                            rsx_tile32_op op, u32 amask_u32)
{
    u32 xblk[1024];
    const u32 nbx = w >> 2;
    rsx_fill_xblk4(xblk, nbx, l2w, l2h, 4u);
    (void)w;

    const uint8x16_t sh_argb = vld1q_u8(rsx_neon_sh_argb);
    const uint8x16_t sh_bs16 = vld1q_u8(rsx_neon_sh_bs16);
    const uint8x16_t sh_bs32 = vld1q_u8(rsx_neon_sh_bs32);
    const uint8x16_t amask_v = vreinterpretq_u8_u32(vdupq_n_u32(amask_u32));
    const uint8x16_t z = vdupq_n_u8(0);

    switch (op) {
    case RSX_TILE32_COPY:               RSX_TILE32_NEON_LOOP(RSX_TILE32_COPY,               z,       z);  break;
    case RSX_TILE32_COPY_AMASK:         RSX_TILE32_NEON_LOOP(RSX_TILE32_COPY_AMASK,         z,       amask_v); break;
    case RSX_TILE32_ARGB_TO_RGBA:       RSX_TILE32_NEON_LOOP(RSX_TILE32_ARGB_TO_RGBA,       sh_argb, z);  break;
    case RSX_TILE32_ARGB_TO_RGBA_AMASK: RSX_TILE32_NEON_LOOP(RSX_TILE32_ARGB_TO_RGBA_AMASK, sh_argb, amask_v); break;
    case RSX_TILE32_BSWAP16:            RSX_TILE32_NEON_LOOP(RSX_TILE32_BSWAP16,            sh_bs16, z);  break;
    case RSX_TILE32_BSWAP32:            RSX_TILE32_NEON_LOOP(RSX_TILE32_BSWAP32,            sh_bs32, z);  break;
    case RSX_TILE32_Y16X16_RGBA8:       RSX_TILE32_NEON_LOOP(RSX_TILE32_Y16X16_RGBA8,       z,       z);  break;
    case RSX_TILE32_DEPTH24:            RSX_TILE32_NEON_LOOP(RSX_TILE32_DEPTH24,            z,       z);  break;
    }
}
#undef RSX_TILE32_NEON_LOOP

static void rsx_decode_swizzled_r8_tiles(u8* d, u32 dst_pitch, const u8* src,
                                         u32 w, u32 h, u32 l2w, u32 l2h)
{
    u32 xblk[1024];
    const u32 nbx = w >> 2;
    rsx_fill_xblk4(xblk, nbx, l2w, l2h, 1u);
    static const u8 k_deint[16] = {
        0, 1, 4, 5,  2, 3, 6, 7,  8, 9, 12, 13,  10, 11, 14, 15
    };
    const uint8x16_t deint = vld1q_u8(k_deint);

    rsx_tile_row_counter yc;
    rsx_tile_row_counter_init(&yc, l2w, l2h);
    for (u32 y = 0; y < h; y += 4u) {
        const u8* sy = src + (size_t)rsx_tile_row_counter_next(&yc, y);
        u8* d0 = d + (size_t)y * dst_pitch;
        u8* d1 = d0 + dst_pitch;
        u8* d2 = d1 + dst_pitch;
        u8* d3 = d2 + dst_pitch;
        u32 bx = 0;
        if (w >= 8u) {
            for (; bx + 4u <= nbx; bx += 4u) {
                const uint8x16_t a = vqtbl1q_u8(vld1q_u8(sy + xblk[bx]), deint);
                const uint8x16_t b = vqtbl1q_u8(vld1q_u8(sy + xblk[bx + 1u]), deint);
                const uint8x16_t c = vqtbl1q_u8(vld1q_u8(sy + xblk[bx + 2u]), deint);
                const uint8x16_t d4 = vqtbl1q_u8(vld1q_u8(sy + xblk[bx + 3u]), deint);
                const uint32x4x2_t za = vzipq_u32(vreinterpretq_u32_u8(a),
                                                  vreinterpretq_u32_u8(b));
                const uint32x4x2_t zb = vzipq_u32(vreinterpretq_u32_u8(c),
                                                  vreinterpretq_u32_u8(d4));
                const u32 dx = bx << 2;
                const uint64x2_t qa0 = vreinterpretq_u64_u32(za.val[0]);
                const uint64x2_t qa1 = vreinterpretq_u64_u32(za.val[1]);
                const uint64x2_t qb0 = vreinterpretq_u64_u32(zb.val[0]);
                const uint64x2_t qb1 = vreinterpretq_u64_u32(zb.val[1]);
                vst1q_u8(d0 + dx, vreinterpretq_u8_u64(vzip1q_u64(qa0, qb0)));
                vst1q_u8(d1 + dx, vreinterpretq_u8_u64(vzip2q_u64(qa0, qb0)));
                vst1q_u8(d2 + dx, vreinterpretq_u8_u64(vzip1q_u64(qa1, qb1)));
                vst1q_u8(d3 + dx, vreinterpretq_u8_u64(vzip2q_u64(qa1, qb1)));
            }
            for (; bx + 2u <= nbx; bx += 2u) {
                const uint8x16_t a = vqtbl1q_u8(vld1q_u8(sy + xblk[bx]), deint);
                const uint8x16_t b = vqtbl1q_u8(vld1q_u8(sy + xblk[bx + 1u]), deint);
                const uint32x4x2_t z = vzipq_u32(vreinterpretq_u32_u8(a),
                                                 vreinterpretq_u32_u8(b));
                const u32 dx = bx << 2;
                const uint64x2_t z0 = vreinterpretq_u64_u32(z.val[0]);
                const uint64x2_t z1 = vreinterpretq_u64_u32(z.val[1]);
                rsx_store_u64_neon(d0 + dx, vget_low_u64(z0));
                rsx_store_u64_neon(d1 + dx, vget_high_u64(z0));
                rsx_store_u64_neon(d2 + dx, vget_low_u64(z1));
                rsx_store_u64_neon(d3 + dx, vget_high_u64(z1));
            }
        }
        for (; bx < nbx; bx++) {
            const uint8x16_t a = vqtbl1q_u8(vld1q_u8(sy + xblk[bx]), deint);
            const uint32x4_t va = vreinterpretq_u32_u8(a);
            const u32 dx = bx << 2;
            const u32 r0 = vgetq_lane_u32(va, 0);
            const u32 r1 = vgetq_lane_u32(va, 1);
            const u32 r2 = vgetq_lane_u32(va, 2);
            const u32 r3 = vgetq_lane_u32(va, 3);
            memcpy(d0 + dx, &r0, 4);
            memcpy(d1 + dx, &r1, 4);
            memcpy(d2 + dx, &r2, 4);
            memcpy(d3 + dx, &r3, 4);
        }
    }
}

#define RSX_TILE16_NEON_2COL(MODE, BASEF, S0, S1, DX)                                      \
    do {                                                                                    \
        const u8* sa = (S0);                                                                \
        const u8* sb = (S1);                                                                \
        const u32 dxv = (DX);                                                               \
        uint8x16_t a0 = vld1q_u8(sa);                                                       \
        uint8x16_t a1 = vld1q_u8(sa + 16u);                                                 \
        uint8x16_t b0 = vld1q_u8(sb);                                                       \
        uint8x16_t b1 = vld1q_u8(sb + 16u);                                                 \
        if ((MODE) == 1) {                                                                  \
            a0 = vrev16q_u8(a0); a1 = vrev16q_u8(a1);                                       \
            b0 = vrev16q_u8(b0); b1 = vrev16q_u8(b1);                                       \
        }                                                                                   \
        const uint8x16_t r01a = vqtbl1q_u8(a0, pair_perm);                                  \
        const uint8x16_t r23a = vqtbl1q_u8(a1, pair_perm);                                  \
        const uint8x16_t r01b = vqtbl1q_u8(b0, pair_perm);                                  \
        const uint8x16_t r23b = vqtbl1q_u8(b1, pair_perm);                                  \
        if ((MODE) == 2) {                                                                  \
            uint8x16_t lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;                              \
            rsx_unpack_8x_packed16_neon((BASEF), r01a, &lo0, &hi0);                         \
            rsx_unpack_8x_packed16_neon((BASEF), r23a, &lo1, &hi1);                         \
            rsx_unpack_8x_packed16_neon((BASEF), r01b, &lo2, &hi2);                         \
            rsx_unpack_8x_packed16_neon((BASEF), r23b, &lo3, &hi3);                         \
            vst1q_u8(d0 + dxv,        lo0);                                                 \
            vst1q_u8(d0 + dxv + 16u,  lo2);                                                 \
            vst1q_u8(d1 + dxv,        hi0);                                                 \
            vst1q_u8(d1 + dxv + 16u,  hi2);                                                 \
            vst1q_u8(d2 + dxv,        lo1);                                                 \
            vst1q_u8(d2 + dxv + 16u,  lo3);                                                 \
            vst1q_u8(d3 + dxv,        hi1);                                                 \
            vst1q_u8(d3 + dxv + 16u,  hi3);                                                 \
        } else {                                                                            \
            const uint64x2_t q01a = vreinterpretq_u64_u8(r01a);                             \
            const uint64x2_t q23a = vreinterpretq_u64_u8(r23a);                             \
            const uint64x2_t q01b = vreinterpretq_u64_u8(r01b);                             \
            const uint64x2_t q23b = vreinterpretq_u64_u8(r23b);                             \
            vst1q_u8(d0 + dxv, vreinterpretq_u8_u64(                                        \
                vzip1q_u64(q01a, q01b)));                                                   \
            vst1q_u8(d1 + dxv, vreinterpretq_u8_u64(                                        \
                vzip2q_u64(q01a, q01b)));                                                   \
            vst1q_u8(d2 + dxv, vreinterpretq_u8_u64(                                        \
                vzip1q_u64(q23a, q23b)));                                                   \
            vst1q_u8(d3 + dxv, vreinterpretq_u8_u64(                                        \
                vzip2q_u64(q23a, q23b)));                                                   \
        }                                                                                   \
    } while (0)

#define RSX_TILE16_NEON_LOOP(MODE, BASEF)                                                   \
    do {                                                                                    \
        rsx_tile_row_counter yc;                                                            \
        rsx_tile_row_counter_init(&yc, l2w, l2h);                                           \
        for (u32 y = 0; y < h; y += 4u) {                                                   \
            const u8* sy = src + (size_t)rsx_tile_row_counter_next(&yc, y) * 2u;            \
            u8* d0 = d + (size_t)y * dst_pitch;                                             \
            u8* d1 = d0 + dst_pitch;                                                        \
            u8* d2 = d1 + dst_pitch;                                                        \
            u8* d3 = d2 + dst_pitch;                                                        \
            u32 bx = 0;                                                                     \
            if (w >= 8u) {                                                                  \
                if ((MODE) != 2) {                                                          \
                    for (; bx + 4u <= nbx; bx += 4u) {                                      \
                        const u32 dx = bx << 3;                                             \
                        RSX_TILE16_NEON_2COL(MODE, BASEF, sy + xblk[bx],                    \
                            sy + xblk[bx + 1u], dx);                                        \
                        RSX_TILE16_NEON_2COL(MODE, BASEF, sy + xblk[bx + 2u],               \
                            sy + xblk[bx + 3u], dx + 16u);                                  \
                    }                                                                       \
                }                                                                           \
                for (; bx + 2u <= nbx; bx += 2u) {                                          \
                    const u32 dx = bx << ((MODE) == 2 ? 4u : 3u);                           \
                    RSX_TILE16_NEON_2COL(MODE, BASEF, sy + xblk[bx],                        \
                        sy + xblk[bx + 1u], dx);                                            \
                }                                                                           \
            }                                                                               \
            for (; bx < nbx; bx++) {                                                        \
                const u8* sa = sy + xblk[bx];                                               \
                uint8x16_t a0 = vld1q_u8(sa);                                               \
                uint8x16_t a1 = vld1q_u8(sa + 16u);                                         \
                if ((MODE) == 1) {                                                          \
                    a0 = vrev16q_u8(a0); a1 = vrev16q_u8(a1);                               \
                }                                                                           \
                const uint8x16_t r01 = vqtbl1q_u8(a0, pair_perm);                           \
                const uint8x16_t r23 = vqtbl1q_u8(a1, pair_perm);                           \
                if ((MODE) == 2) {                                                          \
                    uint8x16_t lo0, hi0, lo1, hi1;                                          \
                    rsx_unpack_8x_packed16_neon((BASEF), r01, &lo0, &hi0);                  \
                    rsx_unpack_8x_packed16_neon((BASEF), r23, &lo1, &hi1);                  \
                    const u32 dx = bx << 4;                                                 \
                    vst1q_u8(d0 + dx, lo0);                                                 \
                    vst1q_u8(d1 + dx, hi0);                                                 \
                    vst1q_u8(d2 + dx, lo1);                                                 \
                    vst1q_u8(d3 + dx, hi1);                                                 \
                } else {                                                                    \
                    const u32 dx = bx << 3;                                                 \
                    const uint64x2_t q01 = vreinterpretq_u64_u8(r01);                       \
                    const uint64x2_t q23 = vreinterpretq_u64_u8(r23);                       \
                    rsx_store_u64_neon(d0 + dx, vget_low_u64(q01));                         \
                    rsx_store_u64_neon(d1 + dx, vget_high_u64(q01));                        \
                    rsx_store_u64_neon(d2 + dx, vget_low_u64(q23));                         \
                    rsx_store_u64_neon(d3 + dx, vget_high_u64(q23));                        \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
    } while (0)

static void rsx_decode_swizzled_16bit_tiles(const rsx_tex_layout* tl, u8* d,
                                            u32 dst_pitch, const u8* src,
                                            u32 w, u32 h, u32 l2w, u32 l2h,
                                            int mode)
{
    u32 xblk[1024];
    const u32 nbx = w >> 2;
    rsx_fill_xblk4(xblk, nbx, l2w, l2h, 2u);
    static const u8 k_pair_perm[16] = {
        0, 1, 2, 3,  8, 9, 10, 11,  4, 5, 6, 7,  12, 13, 14, 15
    };
    const uint8x16_t pair_perm = vld1q_u8(k_pair_perm);

    if (mode == 0) {
        RSX_TILE16_NEON_LOOP(0, 0);
    } else if (mode == 1) {
        RSX_TILE16_NEON_LOOP(1, 0);
    } else {
        switch (tl->base_format) {
        case 0x82u: RSX_TILE16_NEON_LOOP(2, 0x82u); break;
        case 0x83u: RSX_TILE16_NEON_LOOP(2, 0x83u); break;
        case 0x84u: RSX_TILE16_NEON_LOOP(2, 0x84u); break;
        case 0x97u: RSX_TILE16_NEON_LOOP(2, 0x97u); break;
        default:    RSX_TILE16_NEON_LOOP(2, 0x9Du); break;
        }
    }
}
#undef RSX_TILE16_NEON_LOOP
#undef RSX_TILE16_NEON_2COL

static inline void rsx_tile64_neon_bswap16_store(const u8* sblk,
                                                 u8* d0, u8* d1, u8* d2, u8* d3,
                                                 u32 dx)
{
    const uint8x16_t c0 = vrev16q_u8(vld1q_u8(sblk));
    const uint8x16_t c1 = vrev16q_u8(vld1q_u8(sblk + 16u));
    const uint8x16_t c2 = vrev16q_u8(vld1q_u8(sblk + 32u));
    const uint8x16_t c3 = vrev16q_u8(vld1q_u8(sblk + 48u));
    const uint8x16_t c4 = vrev16q_u8(vld1q_u8(sblk + 64u));
    const uint8x16_t c5 = vrev16q_u8(vld1q_u8(sblk + 80u));
    const uint8x16_t c6 = vrev16q_u8(vld1q_u8(sblk + 96u));
    const uint8x16_t c7 = vrev16q_u8(vld1q_u8(sblk + 112u));
    vst1q_u8(d0 + dx,       c0);
    vst1q_u8(d0 + dx + 16u, c2);
    vst1q_u8(d1 + dx,       c1);
    vst1q_u8(d1 + dx + 16u, c3);
    vst1q_u8(d2 + dx,       c4);
    vst1q_u8(d2 + dx + 16u, c6);
    vst1q_u8(d3 + dx,       c5);
    vst1q_u8(d3 + dx + 16u, c7);
}

static void rsx_decode_swizzled_64bit_bswap16_tiles(u8* d, u32 dst_pitch,
                                                    const u8* src, u32 w, u32 h,
                                                    u32 l2w, u32 l2h)
{
    u32 xblk[1024];
    const u32 nbx = w >> 2;
    rsx_fill_xblk4(xblk, nbx, l2w, l2h, 8u);

    rsx_tile_row_counter yc;
    rsx_tile_row_counter_init(&yc, l2w, l2h);
    for (u32 y = 0; y < h; y += 4u) {
        const u8* sy = src + (size_t)rsx_tile_row_counter_next(&yc, y) * 8u;
        u8* d0 = d + (size_t)y * dst_pitch;
        u8* d1 = d0 + dst_pitch;
        u8* d2 = d1 + dst_pitch;
        u8* d3 = d2 + dst_pitch;
        u32 bx = 0;
        if (w >= 8u) {
            for (; bx + 2u <= nbx; bx += 2u) {
                const u32 dx = bx << 5;
                rsx_tile64_neon_bswap16_store(sy + xblk[bx], d0, d1, d2, d3, dx);
                rsx_tile64_neon_bswap16_store(sy + xblk[bx + 1u], d0, d1, d2, d3, dx + 32u);
            }
        }
        for (; bx < nbx; bx++) {
            rsx_tile64_neon_bswap16_store(sy + xblk[bx], d0, d1, d2, d3, bx << 5);
        }
    }
}

static void rsx_decode_swizzled_128bit_bswap32_tiles(u8* d, u32 dst_pitch,
                                                     const u8* src, u32 w, u32 h,
                                                     u32 l2w, u32 l2h)
{
    u32 xblk[1024];
    const u32 nbx = w >> 2;
    rsx_fill_xblk4(xblk, nbx, l2w, l2h, 16u);

    rsx_tile_row_counter yc;
    rsx_tile_row_counter_init(&yc, l2w, l2h);
    for (u32 y = 0; y < h; y += 4u) {
        const u8* sy = src + (size_t)rsx_tile_row_counter_next(&yc, y) * 16u;
        u8* d0 = d + (size_t)y * dst_pitch;
        u8* d1 = d0 + dst_pitch;
        u8* d2 = d1 + dst_pitch;
        u8* d3 = d2 + dst_pitch;
        for (u32 bx = 0; bx < nbx; bx++) {
            const u8* sblk = sy + xblk[bx];
            const u32 dx = bx << 6;
            const uint8x16_t c0  = vrev32q_u8(vld1q_u8(sblk));
            const uint8x16_t c1  = vrev32q_u8(vld1q_u8(sblk + 16u));
            const uint8x16_t c2  = vrev32q_u8(vld1q_u8(sblk + 32u));
            const uint8x16_t c3  = vrev32q_u8(vld1q_u8(sblk + 48u));
            const uint8x16_t c4  = vrev32q_u8(vld1q_u8(sblk + 64u));
            const uint8x16_t c5  = vrev32q_u8(vld1q_u8(sblk + 80u));
            const uint8x16_t c6  = vrev32q_u8(vld1q_u8(sblk + 96u));
            const uint8x16_t c7  = vrev32q_u8(vld1q_u8(sblk + 112u));
            const uint8x16_t c8  = vrev32q_u8(vld1q_u8(sblk + 128u));
            const uint8x16_t c9  = vrev32q_u8(vld1q_u8(sblk + 144u));
            const uint8x16_t c10 = vrev32q_u8(vld1q_u8(sblk + 160u));
            const uint8x16_t c11 = vrev32q_u8(vld1q_u8(sblk + 176u));
            const uint8x16_t c12 = vrev32q_u8(vld1q_u8(sblk + 192u));
            const uint8x16_t c13 = vrev32q_u8(vld1q_u8(sblk + 208u));
            const uint8x16_t c14 = vrev32q_u8(vld1q_u8(sblk + 224u));
            const uint8x16_t c15 = vrev32q_u8(vld1q_u8(sblk + 240u));
            vst1q_u8(d0 + dx,       c0);
            vst1q_u8(d0 + dx + 16u, c1);
            vst1q_u8(d0 + dx + 32u, c4);
            vst1q_u8(d0 + dx + 48u, c5);
            vst1q_u8(d1 + dx,       c2);
            vst1q_u8(d1 + dx + 16u, c3);
            vst1q_u8(d1 + dx + 32u, c6);
            vst1q_u8(d1 + dx + 48u, c7);
            vst1q_u8(d2 + dx,       c8);
            vst1q_u8(d2 + dx + 16u, c9);
            vst1q_u8(d2 + dx + 32u, c12);
            vst1q_u8(d2 + dx + 48u, c13);
            vst1q_u8(d3 + dx,       c10);
            vst1q_u8(d3 + dx + 16u, c11);
            vst1q_u8(d3 + dx + 32u, c14);
            vst1q_u8(d3 + dx + 48u, c15);
        }
    }
}
#endif /* RSX_TEX_SSSE3 / RSX_TEX_NEON */
#endif /* RSX_TEX_SSSE3 || RSX_TEX_NEON */

static RSX_TEX_NOINLINE int rsx_decode_swizzled_fallback(
    u8* d, u32 dst_pitch, const u8* src, u32 w, u32 h,
    const rsx_tex_layout* tl, int argb_as_rgba)
{
    const u32 l2w = rsx_log2_ceil(w), l2h = rsx_log2_ceil(h);
    const u32 sbpp = tl->bytes_per_texel, dbpp = tl->dst_bytes_per_texel;

    /* Portable tabulated-Morton fallback (covers small w/h < 4 and non-SSSE3
     * builds).  Column offsets are generated incrementally in Morton order
     * instead of interleaving x/y bits per texel, and every common format has
     * a specialized row loop with a hoisted format switch and pitch. */
    u32 xs_l[1024];
    u32* const xs = (w <= 1024u) ? xs_l : (u32*)malloc((size_t)w * sizeof(u32));
    if (!xs) return 0;
    const u32 l2m = (l2w < l2h) ? l2w : l2h;
    if (__builtin_expect(l2m <= 15u, 1)) {
        rsx_morton_counter xc;
        rsx_morton_counter_init(&xc,
            rsx_morton_spread16((1u << l2m) - 1u),
            1u << (2u * l2m));
        for (u32 x = 0; x < w; x++)
            xs[x] = rsx_morton_counter_next(&xc) * sbpp;
    } else {
        for (u32 x = 0; x < w; x++)
            xs[x] = rsx_swizzle_offset_i(x, 0u, l2w, l2h) * sbpp;
    }

#define RSX_SWZ_PACK16_ROWS(BASEF)                                                       \
    do {                                                                                 \
        rsx_row_counter yc;                                                              \
        rsx_row_counter_init(&yc, l2w, l2h);                                             \
        for (u32 y = 0; y < h; y++) {                                                    \
            const u8* sy = src + (size_t)rsx_row_counter_next(&yc, y) * 2u;              \
            u8* drow = d + (size_t)y * dst_pitch;                                        \
            for (u32 x = 0; x < w; x++) {                                                \
                const u32 v = be16(sy + xs[x]);                                          \
                RSX_PACK16_UNPACK((BASEF), v, drow + (size_t)x * 4u);                    \
            }                                                                            \
        }                                                                                \
    } while (0)

    if ((tl->base_format == 0x85u || tl->base_format == 0x9Eu) &&
        sbpp == 4u && dbpp == 4u) {
        const u32 amask = (tl->base_format == 0x9Eu) ? 0xFF000000u : 0u;
        rsx_row_counter yc;
        rsx_row_counter_init(&yc, l2w, l2h);
        if (argb_as_rgba) {
            for (u32 y = 0; y < h; y++) {
                const u8* sy = src + (size_t)rsx_row_counter_next(&yc, y) * 4u;
                u8* drow = d + (size_t)y * dst_pitch;
                for (u32 x = 0; x < w; x++) {
                    u32 v;
                    memcpy(&v, sy + xs[x], 4);
                    v |= amask;
                    memcpy(drow + (size_t)x * 4u, &v, 4);
                }
            }
        } else {
            for (u32 y = 0; y < h; y++) {
                const u8* sy = src + (size_t)rsx_row_counter_next(&yc, y) * 4u;
                u8* drow = d + (size_t)y * dst_pitch;
                for (u32 x = 0; x < w; x++) {
                    u32 v;
                    memcpy(&v, sy + xs[x], 4);
                    v = ((v >> 8) | (v << 24)) | amask;
                    memcpy(drow + (size_t)x * 4u, &v, 4);
                }
            }
        }
    } else if (tl->fmt == RSX_TEXFMT_R8 && sbpp == 1u && dbpp == 1u) {
        rsx_row_counter yc;
        rsx_row_counter_init(&yc, l2w, l2h);
        for (u32 y = 0; y < h; y++) {
            const u8* sy = src + (size_t)rsx_row_counter_next(&yc, y);
            u8* drow = d + (size_t)y * dst_pitch;
            for (u32 x = 0; x < w; x++)
                drow[x] = sy[xs[x]];
        }
    } else if (tl->fmt == RSX_TEXFMT_R8G8 && sbpp == 2u && dbpp == 2u) {
        rsx_row_counter yc;
        rsx_row_counter_init(&yc, l2w, l2h);
        for (u32 y = 0; y < h; y++) {
            const u8* sy = src + (size_t)rsx_row_counter_next(&yc, y) * 2u;
            u8* drow = d + (size_t)y * dst_pitch;
            for (u32 x = 0; x < w; x++) {
                u16 v;
                memcpy(&v, sy + xs[x], 2);
                memcpy(drow + (size_t)x * 2u, &v, 2);
            }
        }
    } else if (tl->fmt == RSX_TEXFMT_R16 && sbpp == 2u && dbpp == 2u) {
        rsx_row_counter yc;
        rsx_row_counter_init(&yc, l2w, l2h);
        for (u32 y = 0; y < h; y++) {
            const u8* sy = src + (size_t)rsx_row_counter_next(&yc, y) * 2u;
            u8* drow = d + (size_t)y * dst_pitch;
            for (u32 x = 0; x < w; x++) {
                u16 v;
                memcpy(&v, sy + xs[x], 2);
                v = (u16)((v >> 8) | (v << 8));
                memcpy(drow + (size_t)x * 2u, &v, 2);
            }
        }
    } else if ((tl->base_format == 0x82u || tl->base_format == 0x83u ||
                tl->base_format == 0x84u || tl->base_format == 0x97u ||
                tl->base_format == 0x9Du) && sbpp == 2u && dbpp == 4u) {
        switch (tl->base_format) {
        case 0x82u: RSX_SWZ_PACK16_ROWS(0x82u); break;
        case 0x83u: RSX_SWZ_PACK16_ROWS(0x83u); break;
        case 0x84u: RSX_SWZ_PACK16_ROWS(0x84u); break;
        case 0x97u: RSX_SWZ_PACK16_ROWS(0x97u); break;
        default:    RSX_SWZ_PACK16_ROWS(0x9Du); break;
        }
    } else if (tl->base_format == 0x95u && tl->fmt == RSX_TEXFMT_R8G8B8A8 &&
               sbpp == 4u && dbpp == 4u) {
        rsx_row_counter yc;
        rsx_row_counter_init(&yc, l2w, l2h);
        for (u32 y = 0; y < h; y++) {
            const u8* sy = src + (size_t)rsx_row_counter_next(&yc, y) * 4u;
            u8* drow = d + (size_t)y * dst_pitch;
            for (u32 x = 0; x < w; x++) {
                const u8* sp = sy + xs[x];
                u8* dp = drow + (size_t)x * 4u;
                dp[0] = (u8)((be16(sp) * 255u + 32767u) / 65535u);
                dp[1] = (u8)((be16(sp + 2u) * 255u + 32767u) / 65535u);
                dp[2] = 0;
                dp[3] = 255;
            }
        }
    } else if (tl->base_format == 0x90u && sbpp == 4u && dbpp == 4u) {
        rsx_row_counter yc;
        rsx_row_counter_init(&yc, l2w, l2h);
        for (u32 y = 0; y < h; y++) {
            const u8* sy = src + (size_t)rsx_row_counter_next(&yc, y) * 4u;
            u8* drow = d + (size_t)y * dst_pitch;
            for (u32 x = 0; x < w; x++) {
                const float f = (float)(be32(sy + xs[x]) >> 8) / 16777215.0f;
                memcpy(drow + (size_t)x * 4u, &f, sizeof f);
            }
        }
    } else if (sbpp == 4u && dbpp == 4u &&
               (tl->fmt == RSX_TEXFMT_R16G16 || tl->fmt == RSX_TEXFMT_R16G16F)) {
        rsx_row_counter yc;
        rsx_row_counter_init(&yc, l2w, l2h);
        for (u32 y = 0; y < h; y++) {
            const u8* sy = src + (size_t)rsx_row_counter_next(&yc, y) * 4u;
            u8* drow = d + (size_t)y * dst_pitch;
            for (u32 x = 0; x < w; x++) {
                u32 v;
                memcpy(&v, sy + xs[x], 4);
                v = ((v & 0x00FF00FFu) << 8) | ((v >> 8) & 0x00FF00FFu);
                memcpy(drow + (size_t)x * 4u, &v, 4);
            }
        }
    } else if (sbpp == 4u && dbpp == 4u && tl->fmt == RSX_TEXFMT_R32F) {
        rsx_row_counter yc;
        rsx_row_counter_init(&yc, l2w, l2h);
        for (u32 y = 0; y < h; y++) {
            const u8* sy = src + (size_t)rsx_row_counter_next(&yc, y) * 4u;
            u8* drow = d + (size_t)y * dst_pitch;
            for (u32 x = 0; x < w; x++) {
                u32 v;
                memcpy(&v, sy + xs[x], 4);
                v = rsx_bswap32_word(v);
                memcpy(drow + (size_t)x * 4u, &v, 4);
            }
        }
    } else if (sbpp == 8u && dbpp == 8u &&
               tl->fmt == RSX_TEXFMT_R16G16B16A16F) {
        rsx_row_counter yc;
        rsx_row_counter_init(&yc, l2w, l2h);
        for (u32 y = 0; y < h; y++) {
            const u8* sy = src + (size_t)rsx_row_counter_next(&yc, y) * 8u;
            u8* drow = d + (size_t)y * dst_pitch;
            for (u32 x = 0; x < w; x++) {
                u64 v;
                memcpy(&v, sy + xs[x], 8);
                v = rsx_bswap16x4_word(v);
                memcpy(drow + (size_t)x * 8u, &v, 8);
            }
        }
    } else if (sbpp == 16u && dbpp == 16u &&
               tl->fmt == RSX_TEXFMT_R32G32B32A32F) {
        rsx_row_counter yc;
        rsx_row_counter_init(&yc, l2w, l2h);
        for (u32 y = 0; y < h; y++) {
            const u8* sy = src + (size_t)rsx_row_counter_next(&yc, y) * 16u;
            u8* drow = d + (size_t)y * dst_pitch;
            for (u32 x = 0; x < w; x++) {
                u64 v0, v1;
                memcpy(&v0, sy + xs[x], 8);
                memcpy(&v1, sy + xs[x] + 8u, 8);
                v0 = rsx_bswap32x2_word(v0);
                v1 = rsx_bswap32x2_word(v1);
                memcpy(drow + (size_t)x * 16u, &v0, 8);
                memcpy(drow + (size_t)x * 16u + 8u, &v1, 8);
            }
        }
    } else {
        rsx_row_counter yc;
        rsx_row_counter_init(&yc, l2w, l2h);
        for (u32 y = 0; y < h; y++) {
            const u8* sy = src + (size_t)rsx_row_counter_next(&yc, y) * sbpp;
            u8* drow = d + (size_t)y * dst_pitch;
            for (u32 x = 0; x < w; x++)
                decode_texel(tl, sy + xs[x], drow + (size_t)x * dbpp, argb_as_rgba);
        }
    }
#undef RSX_SWZ_PACK16_ROWS
#undef RSX_PACK16_UNPACK
    if (xs != xs_l) free(xs);
    return 1;
}

static int rsx_decode_swizzled_fast(u8* d, u32 dst_pitch, const u8* src,
                                    u32 w, u32 h, const rsx_tex_layout* tl,
                                    int argb_as_rgba)
{
    if (w > 4096u) return 0;
#if defined(RSX_TEX_SSSE3) || defined(RSX_TEX_SSE2) || defined(RSX_TEX_NEON)
    const u32 l2w = rsx_log2_ceil(w), l2h = rsx_log2_ceil(h);
    const u32 sbpp = tl->bytes_per_texel, dbpp = tl->dst_bytes_per_texel;
    if (w >= 4u && h >= 4u && (w & 3u) == 0u && (h & 3u) == 0u) {
        if ((tl->base_format == 0x85u || tl->base_format == 0x9Eu) &&
            sbpp == 4u && dbpp == 4u) {
            const u32 amask = (tl->base_format == 0x9Eu) ? 0xFF000000u : 0u;
            const rsx_tile32_op op = argb_as_rgba
                ? (amask ? RSX_TILE32_COPY_AMASK : RSX_TILE32_COPY)
                : (amask ? RSX_TILE32_ARGB_TO_RGBA_AMASK : RSX_TILE32_ARGB_TO_RGBA);
            rsx_decode_swizzled_32bit_tiles(d, dst_pitch, src, w, h, l2w, l2h, op, amask);
            return 1;
        }
        if (tl->base_format == 0x95u && tl->fmt == RSX_TEXFMT_R8G8B8A8 &&
            sbpp == 4u && dbpp == 4u) {
            rsx_decode_swizzled_32bit_tiles(d, dst_pitch, src, w, h, l2w, l2h,
                                            RSX_TILE32_Y16X16_RGBA8, 0u);
            return 1;
        }
        if (tl->base_format == 0x90u && sbpp == 4u && dbpp == 4u) {
            rsx_decode_swizzled_32bit_tiles(d, dst_pitch, src, w, h, l2w, l2h,
                                            RSX_TILE32_DEPTH24, 0u);
            return 1;
        }
        if (sbpp == 4u && dbpp == 4u &&
            (tl->fmt == RSX_TEXFMT_R16G16 || tl->fmt == RSX_TEXFMT_R16G16F)) {
            rsx_decode_swizzled_32bit_tiles(d, dst_pitch, src, w, h, l2w, l2h,
                                            RSX_TILE32_BSWAP16, 0u);
            return 1;
        }
        if (sbpp == 4u && dbpp == 4u && tl->fmt == RSX_TEXFMT_R32F) {
            rsx_decode_swizzled_32bit_tiles(d, dst_pitch, src, w, h, l2w, l2h,
                                            RSX_TILE32_BSWAP32, 0u);
            return 1;
        }
        if (tl->fmt == RSX_TEXFMT_R8 && sbpp == 1u && dbpp == 1u) {
            rsx_decode_swizzled_r8_tiles(d, dst_pitch, src, w, h, l2w, l2h);
            return 1;
        }
        if (tl->fmt == RSX_TEXFMT_R8G8 && sbpp == 2u && dbpp == 2u) {
            rsx_decode_swizzled_16bit_tiles(tl, d, dst_pitch, src, w, h, l2w, l2h, 0);
            return 1;
        }
        if (tl->fmt == RSX_TEXFMT_R16 && sbpp == 2u && dbpp == 2u) {
            rsx_decode_swizzled_16bit_tiles(tl, d, dst_pitch, src, w, h, l2w, l2h, 1);
            return 1;
        }
        if ((tl->base_format == 0x82u || tl->base_format == 0x83u ||
             tl->base_format == 0x84u || tl->base_format == 0x97u ||
             tl->base_format == 0x9Du) && sbpp == 2u && dbpp == 4u) {
            rsx_decode_swizzled_16bit_tiles(tl, d, dst_pitch, src, w, h, l2w, l2h, 2);
            return 1;
        }
        if (tl->fmt == RSX_TEXFMT_R16G16B16A16F && sbpp == 8u && dbpp == 8u) {
            rsx_decode_swizzled_64bit_bswap16_tiles(d, dst_pitch, src, w, h, l2w, l2h);
            return 1;
        }
        if (tl->fmt == RSX_TEXFMT_R32G32B32A32F && sbpp == 16u && dbpp == 16u) {
            rsx_decode_swizzled_128bit_bswap32_tiles(d, dst_pitch, src, w, h, l2w, l2h);
            return 1;
        }
    }
#endif

    return rsx_decode_swizzled_fallback(d, dst_pitch, src, w, h, tl, argb_as_rgba);
}

void rsx_texture_decode(void* dst, u32 dst_pitch,
                        const u8* src, u32 w, u32 h,
                        const rsx_tex_layout* tl, int argb_as_rgba)
{
    if (!dst || !src || !tl || !w || !h) return;

    u8* d = (u8*)dst;

    if (tl->compressed) {
        /* BC1/2/3 are bit-identical to DXT1/23/45, so the payload is copied
         * rather than converted -- only the row stride changes. */
        const u32 rows = tl->rows, row_bytes = tl->row_bytes;
        if (dst_pitch == row_bytes) {
            memcpy(d, src, (size_t)rows * row_bytes);
        } else {
            const u8* s = src;
            u8* dp = d;
            for (u32 y = 0; y < rows; y++, s += row_bytes, dp += dst_pitch)
                memcpy(dp, s, row_bytes);
        }
        return;
    }

    if (tl->swizzled) {
        if (rsx_decode_swizzled_fast(d, dst_pitch, src, w, h, tl, argb_as_rgba))
            return;
    } else {
        if (rsx_decode_linear_fast(d, dst_pitch, src, w, h, tl, argb_as_rgba))
            return;
    }

    const u32 l2w = rsx_log2_ceil(w), l2h = rsx_log2_ceil(h);
    const u32 sbpp = tl->bytes_per_texel, dbpp = tl->dst_bytes_per_texel;

    if (tl->swizzled) {
        const u32 m = (l2w < l2h) ? l2w : l2h;
        const int fast = (m <= 15u);
        const u32 x_mask = fast ? rsx_morton_spread16((1u << m) - 1u) : 0u;
        const u32 hi_step = fast ? (1u << (2u * m)) : 0u;
        rsx_row_counter yc;
        rsx_row_counter_init(&yc, l2w, l2h);
        for (u32 y = 0; y < h; y++) {
            const u32 yoff = rsx_row_counter_next(&yc, y);
            u8* drow = d + (size_t)y * dst_pitch;
            if (fast) {
                rsx_morton_counter xc;
                rsx_morton_counter_init(&xc, x_mask, hi_step);
                for (u32 x = 0; x < w; x++) {
                    const u32 off = rsx_morton_counter_next(&xc) | yoff;
                    decode_texel(tl, src + (size_t)off * sbpp,
                                 drow + (size_t)x * dbpp, argb_as_rgba);
                }
            } else {
                for (u32 x = 0; x < w; x++)
                    decode_texel(tl,
                        src + (size_t)rsx_swizzle_offset_i(x, y, l2w, l2h) * sbpp,
                        drow + (size_t)x * dbpp, argb_as_rgba);
            }
        }
    } else {
        for (u32 y = 0; y < h; y++) {
            const u8* sr = src + (size_t)y * tl->row_bytes;
            u8* drow = d + (size_t)y * dst_pitch;
            for (u32 x = 0; x < w; x++)
                decode_texel(tl, sr + (size_t)x * sbpp,
                             drow + (size_t)x * dbpp, argb_as_rgba);
        }
    }
}

void rsx_texture_component_remap(u32 control1, u32 rsx_fmt, u8 out[4])
{
    if (__builtin_expect(!out, 0)) return;

    /* Source codes index the presented vector {A,R,G,B}. The uploaded resource
     * holds R,G,B,A at components 0..3, so A is component 3 and R,G,B are
     * 0,1,2 -- that is what lanes_argb says. G8B8 only has two real channels,
     * and the sampler presents them as {G,R,G,R}.
     * v41 Y16_X16 (0x95): RPCS3 presents it as {G,R,G,R} (ARGB order) of an R16G16 resource
     * filled by a 32-bit byte swap (R = X = the SECOND halfword in memory). Our decoder swaps
     * each halfword in place, so component 0 = the FIRST halfword (Y), 1 = X: A,G <- 0, R,B <- 1.
     * v44 B8 (0x81): ONE real channel in an R8 resource. RPCS3 presents it as {ONE,R,R,R} (ARGB order).
     * lanes_argb sent sources G/B to components 1/2 of the R8 resource = 0: inFamous' sun-light ramp
     * (512x8 B8, remap 0xAAFF = every channel <- B) read 0 -> the lights' diffuse term vanished.
     * Indexed by ((op << 2) | s): op=0 -> ZERO, op=1 -> ONE, op=2/3 -> lanes[s]. */
    static const u8 k_remap_lut[4][16] = {
        /* 0: ARGB {3, 0, 1, 2} */
        { RSX_REMAP_ZERO, RSX_REMAP_ZERO, RSX_REMAP_ZERO, RSX_REMAP_ZERO,
          RSX_REMAP_ONE,  RSX_REMAP_ONE,  RSX_REMAP_ONE,  RSX_REMAP_ONE,
          3, 0, 1, 2,  3, 0, 1, 2 },
        /* 1: G8B8 {1, 0, 1, 0} */
        { RSX_REMAP_ZERO, RSX_REMAP_ZERO, RSX_REMAP_ZERO, RSX_REMAP_ZERO,
          RSX_REMAP_ONE,  RSX_REMAP_ONE,  RSX_REMAP_ONE,  RSX_REMAP_ONE,
          1, 0, 1, 0,  1, 0, 1, 0 },
        /* 2: Y16_X16 {0, 1, 0, 1} */
        { RSX_REMAP_ZERO, RSX_REMAP_ZERO, RSX_REMAP_ZERO, RSX_REMAP_ZERO,
          RSX_REMAP_ONE,  RSX_REMAP_ONE,  RSX_REMAP_ONE,  RSX_REMAP_ONE,
          0, 1, 0, 1,  0, 1, 0, 1 },
        /* 3: B8 {ONE, 0, 0, 0} */
        { RSX_REMAP_ZERO, RSX_REMAP_ZERO, RSX_REMAP_ZERO, RSX_REMAP_ZERO,
          RSX_REMAP_ONE,  RSX_REMAP_ONE,  RSX_REMAP_ONE,  RSX_REMAP_ONE,
          RSX_REMAP_ONE, 0, 0, 0,  RSX_REMAP_ONE, 0, 0, 0 },
    };
    static int b8_on = -1;
    if (__builtin_expect(b8_on < 0, 0)) {
        const char* e = getenv("B8_REMAP");
        b8_on = (e && *e == '0') ? 0 : 1;
    }

    const u32 basef = rsx_fmt & 0x9Fu;
    const u8* lut = (basef == 0x8Bu) ? k_remap_lut[1]
                  : (basef == 0x95u) ? k_remap_lut[2]
                  : (basef == 0x81u && b8_on) ? k_remap_lut[3]
                  : k_remap_lut[0];

    const u32 c1 = control1 & 0xFFFFu;
    if (__builtin_expect(c1 == 0xAAE4u || c1 == 0u, 1)) {
        /* Identity crossbar {A,R,G,B} -> lanes[0..3]. */
        memcpy(out, lut + 8, 4);
        return;
    }

    /* i runs A, R, G, B -- the crossbar's field order, LSB first. */
    out[0] = lut[(((c1 >>  8) & 3u) << 2) | ( c1       & 3u)];
    out[1] = lut[(((c1 >> 10) & 3u) << 2) | ((c1 >> 2) & 3u)];
    out[2] = lut[(((c1 >> 12) & 3u) << 2) | ((c1 >> 4) & 3u)];
    out[3] = lut[(((c1 >> 14) & 3u) << 2) | ((c1 >> 6) & 3u)];
}

/* v235D TEX_FAST_DECODE: exact fast path of rsx_texture_decode for 32-bit A8R8G8B8 / D8R8G8B8 (0x85 / 0x9E),
 * swizzled or linear, and all other uncompressed swizzled formats via cache-line-aligned Morton tile SIMD
 * decoders (with tabulated Morton fallback for w/h < 4 or non-SSSE3 targets).
 * Returns 1 when handled (caller then skips rsx_texture_decode), 0 = not this format/layout. */
int rsx_texture_decode_fast32(void* dst, u32 dst_pitch, const u8* src, u32 w, u32 h,
                              const rsx_tex_layout* tl, int argb_as_rgba)
{
    if (!dst || !src || !tl || !w || !h || tl->compressed) return 0;
    if (w > 4096u) return 0;
    u8* d = (u8*)dst;
    if (tl->swizzled)
        return rsx_decode_swizzled_fast(d, dst_pitch, src, w, h, tl, argb_as_rgba);
    if ((tl->base_format == 0x85u || tl->base_format == 0x9Eu) &&
        tl->bytes_per_texel == 4u && tl->dst_bytes_per_texel == 4u) {
        const u32 amask = (tl->base_format == 0x9Eu) ? 0xFF000000u : 0u;
        rsx_decode_linear32_argb(d, dst_pitch, src, tl->row_bytes, w, h, amask, argb_as_rgba);
        return 1;
    }
    return 0;
}
