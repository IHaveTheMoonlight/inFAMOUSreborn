/*
 * ps3recomp - RSX texture layout (see rsx_texture_layout.h)
 */
#include "rsx_texture_layout.h"
#include "ps3emu/blood_hybrid.h"

#include <stdlib.h>   /* getenv, atoi */
#include <string.h>   /* memcpy       */

#if (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX2__)
#include <immintrin.h>
#define RSX_TEX_AVX2  1
#define RSX_TEX_SSE41 1
#define RSX_TEX_SSSE3 1
#elif (defined(_M_X64) || defined(__x86_64__)) && defined(__SSE4_1__)
#include <smmintrin.h>
#define RSX_TEX_SSE41 1
#define RSX_TEX_SSSE3 1
#elif (defined(_M_X64) || defined(__x86_64__)) && defined(__SSSE3__)
#include <tmmintrin.h>
#define RSX_TEX_SSSE3 1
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

/* Spread bits 0..15 of `v` into even bit positions 0, 2, 4, ..., 30.
 * Pure ALU (no BMI2 PDEP): uniformly fast on AMD Zen 1/2/3/4/5, Intel, and ARM. */
static inline u32 rsx_morton_spread16(u32 v)
{
    v = (v | (v << 8)) & 0x00FF00FFu;
    v = (v | (v << 4)) & 0x0F0F0F0Fu;
    v = (v | (v << 2)) & 0x33333333u;
    v = (v | (v << 1)) & 0x55555555u;
    return v;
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

    out->base_format    = basef;
    out->compressed     = 0;
    out->block_bytes    = 0;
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
    case 0x86: out->fmt = RSX_TEXFMT_BC1; out->compressed = 1; out->block_bytes = 8;  break;
    case 0x87: out->fmt = RSX_TEXFMT_BC2; out->compressed = 1; out->block_bytes = 16; break;
    case 0x88: out->fmt = RSX_TEXFMT_BC3; out->compressed = 1; out->block_bytes = 16; break;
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

/* `n` components of `width` bytes, big-endian in guest memory and
 * little-endian on every host this runs on. */
static void swap_components(u8* d, const u8* s, u32 n, u32 width)
{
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
#ifdef RSX_TEX_SSSE3
        const __m128i am128 = _mm_set1_epi32((int)amask);
        for (; x + 4u <= n; x += 4u) {
            const __m128i v = _mm_loadu_si128((const __m128i*)(sr + (size_t)x * 4u));
            _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u), _mm_or_si128(v, am128));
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
#ifdef RSX_TEX_SSSE3
    const __m128i shuf128 = _mm_setr_epi8(
        1, 2, 3, 0,  5, 6, 7, 4,  9, 10, 11, 8,  13, 14, 15, 12);
    const __m128i am128 = _mm_set1_epi32((int)amask);
#endif
    if (!amask) {
#ifdef RSX_TEX_AVX2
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
#ifdef RSX_TEX_SSSE3
        for (; x + 4u <= n; x += 4u) {
            const __m128i v = _mm_loadu_si128((const __m128i*)(sr + (size_t)x * 4u));
            _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u), _mm_shuffle_epi8(v, shuf128));
        }
#endif
        for (; x < n; x++) {
            u32 v;
            memcpy(&v, sr + (size_t)x * 4u, 4);
            v = (v >> 8) | (v << 24);
            memcpy(d + (size_t)x * 4u, &v, 4);
        }
    } else {
#ifdef RSX_TEX_AVX2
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
#ifdef RSX_TEX_SSSE3
        for (; x + 4u <= n; x += 4u) {
            const __m128i v = _mm_loadu_si128((const __m128i*)(sr + (size_t)x * 4u));
            _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u),
                _mm_or_si128(_mm_shuffle_epi8(v, shuf128), am128));
        }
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
#ifdef RSX_TEX_SSSE3
    const __m128i shuf128 = _mm_setr_epi8(
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14);
    for (; i + 16u <= nbytes; i += 16u) {
        const __m128i v = _mm_loadu_si128((const __m128i*)(s + i));
        _mm_storeu_si128((__m128i*)(d + i), _mm_shuffle_epi8(v, shuf128));
    }
#endif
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
#ifdef RSX_TEX_SSSE3
    const __m128i shuf128 = _mm_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
    for (; i + 16u <= nbytes; i += 16u) {
        const __m128i v = _mm_loadu_si128((const __m128i*)(s + i));
        _mm_storeu_si128((__m128i*)(d + i), _mm_shuffle_epi8(v, shuf128));
    }
#endif
    for (; i + 4u <= nbytes; i += 4u) {
        u32 v;
        memcpy(&v, s + i, 4);
#if defined(__clang__) || defined(__GNUC__)
        v = __builtin_bswap32(v);
#elif defined(_MSC_VER)
        v = _byteswap_ulong(v);
#else
        v = ((v >> 24) & 0xFFu) | ((v >> 8) & 0xFF00u) |
            ((v << 8) & 0xFF0000u) | ((v << 24) & 0xFF000000u);
#endif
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

#ifdef RSX_TEX_AVX2
#define RSX_LIN_PACKED16_AVX2(BASEF)                                                    \
    for (; x + 16u <= n; x += 16u) {                                                    \
        __m256i a, b;                                                                   \
        rsx_unpack_16x_packed16_avx2_inlane(                                            \
            (BASEF), _mm256_loadu_si256((const __m256i*)(s + (size_t)x * 2u)), &a, &b); \
        _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u),        _mm256_castsi256_si128(a));       \
        _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u + 16u),  _mm256_castsi256_si128(b));       \
        _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u + 32u),  _mm256_extracti128_si256(a, 1));  \
        _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u + 48u),  _mm256_extracti128_si256(b, 1));  \
    }
#else
#define RSX_LIN_PACKED16_AVX2(BASEF)
#endif

#ifdef RSX_TEX_SSSE3
#define RSX_LIN_PACKED16_SSE(BASEF)                                                     \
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

static void rsx_decode_linear_packed16_span(const rsx_tex_layout* tl, u8* d,
                                            const u8* s, u32 n)
{
    u32 x = 0;
#ifdef RSX_TEX_SSSE3
    x = rsx_lin_packed16_vec(tl->base_format, d, s, n);
#endif
    for (; x < n; x++)
        decode_texel(tl, s + (size_t)x * 2u, d + (size_t)x * 4u, 0);
}

static void rsx_decode_linear_y16x16_rgba8_span(const rsx_tex_layout* tl, u8* d,
                                                const u8* s, u32 n)
{
    u32 x = 0;
#ifdef RSX_TEX_AVX2
    for (; x + 8u <= n; x += 8u) {
        const __m256i v = _mm256_loadu_si256((const __m256i*)(s + (size_t)x * 4u));
        _mm256_storeu_si256((__m256i*)(d + (size_t)x * 4u), rsx_y16x16_8x_avx2(v));
    }
#endif
#ifdef RSX_TEX_SSSE3
    for (; x + 4u <= n; x += 4u) {
        const __m128i v = _mm_loadu_si128((const __m128i*)(s + (size_t)x * 4u));
        _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u), rsx_y16x16_4x_sse(v));
    }
#endif
    for (; x < n; x++)
        decode_texel(tl, s + (size_t)x * 4u, d + (size_t)x * 4u, 0);
}

static void rsx_decode_linear_depth24_span(const rsx_tex_layout* tl, u8* d,
                                           const u8* s, u32 n)
{
    u32 x = 0;
#ifdef RSX_TEX_AVX2
    for (; x + 8u <= n; x += 8u) {
        const __m256i v = _mm256_loadu_si256((const __m256i*)(s + (size_t)x * 4u));
        _mm256_storeu_si256((__m256i*)(d + (size_t)x * 4u), rsx_depth24_8x_avx2(v));
    }
#endif
#ifdef RSX_TEX_SSSE3
    for (; x + 4u <= n; x += 4u) {
        const __m128i v = _mm_loadu_si128((const __m128i*)(s + (size_t)x * 4u));
        _mm_storeu_si128((__m128i*)(d + (size_t)x * 4u), rsx_depth24_4x_sse(v));
    }
#endif
    for (; x < n; x++)
        decode_texel(tl, s + (size_t)x * 4u, d + (size_t)x * 4u, 0);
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
#ifdef RSX_TEX_SSSE3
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
#endif

static inline __m128i rsx_tile32_apply_sse(rsx_tile32_op op, __m128i v,
                                           __m128i shuf, __m128i amask)
{
    switch (op) {
    case RSX_TILE32_COPY:               return v;
    case RSX_TILE32_COPY_AMASK:         return _mm_or_si128(v, amask);
    case RSX_TILE32_ARGB_TO_RGBA:       return _mm_shuffle_epi8(v, shuf);
    case RSX_TILE32_ARGB_TO_RGBA_AMASK: return _mm_or_si128(_mm_shuffle_epi8(v, shuf), amask);
    case RSX_TILE32_BSWAP16:            return _mm_shuffle_epi8(v, shuf);
    case RSX_TILE32_BSWAP32:            return _mm_shuffle_epi8(v, shuf);
    case RSX_TILE32_Y16X16_RGBA8:       return rsx_y16x16_4x_sse(v);
    case RSX_TILE32_DEPTH24:            return rsx_depth24_4x_sse(v);
    }
    return v;
}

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
        for (u32 y = 0; y < h; y += 4u) {                                                    \
            const u8* sy = src + (size_t)rsx_swizzle_offset_i(0, y, l2w, l2h) * 4u;          \
            for (u32 bx0 = 0; bx0 < nbx; bx0 += 256u) {                                      \
                const u32 bx_lim = (bx0 + 256u < nbx) ? (bx0 + 256u) : nbx;                  \
                const u32 chunk_bytes = (bx_lim - bx0) << 4;                                 \
                const u32 dst_x0 = bx0 << 4;                                                 \
                for (u32 bx = bx0; bx < bx_lim; bx += 2u) {                                  \
                    const u8* sblk = sy + xblk[bx];                                          \
                    const u32 sx = (bx - bx0) << 4;                                          \
                    __m256i q0a = rsx_tile32_apply_avx2((OP), _mm256_loadu_si256((const __m256i*)(sblk)),       shuf256, am256); \
                    __m256i q1a = rsx_tile32_apply_avx2((OP), _mm256_loadu_si256((const __m256i*)(sblk + 32u)), shuf256, am256); \
                    __m256i q0b = rsx_tile32_apply_avx2((OP), _mm256_loadu_si256((const __m256i*)(sblk + 64u)), shuf256, am256); \
                    __m256i q1b = rsx_tile32_apply_avx2((OP), _mm256_loadu_si256((const __m256i*)(sblk + 96u)), shuf256, am256); \
                    const __m256i r01a = _mm256_permute4x64_epi64(q0a, _MM_SHUFFLE(3, 1, 2, 0)); \
                    const __m256i r23a = _mm256_permute4x64_epi64(q1a, _MM_SHUFFLE(3, 1, 2, 0)); \
                    const __m256i r01b = _mm256_permute4x64_epi64(q0b, _MM_SHUFFLE(3, 1, 2, 0)); \
                    const __m256i r23b = _mm256_permute4x64_epi64(q1b, _MM_SHUFFLE(3, 1, 2, 0)); \
                    _mm256_store_si256((__m256i*)(strip[0] + sx), _mm256_permute2x128_si256(r01a, r01b, 0x20)); \
                    _mm256_store_si256((__m256i*)(strip[1] + sx), _mm256_permute2x128_si256(r01a, r01b, 0x31)); \
                    _mm256_store_si256((__m256i*)(strip[2] + sx), _mm256_permute2x128_si256(r23a, r23b, 0x20)); \
                    _mm256_store_si256((__m256i*)(strip[3] + sx), _mm256_permute2x128_si256(r23a, r23b, 0x31)); \
                }                                                                            \
                for (u32 r = 0; r < 4u; r++) {                                               \
                    u8* dr = d + (size_t)(y + r) * dst_pitch + dst_x0;                       \
                    for (u32 x = 0; x < chunk_bytes; x += 32u)                               \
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
        for (u32 y = 0; y < h; y += 4u) {                                                    \
            const u8* sy = src + (size_t)rsx_swizzle_offset_i(0, y, l2w, l2h) * 4u;          \
            u8* d0 = d + (size_t)y * dst_pitch;                                              \
            u8* d1 = d0 + dst_pitch;                                                         \
            u8* d2 = d1 + dst_pitch;                                                         \
            u8* d3 = d2 + dst_pitch;                                                         \
            u32 bx = 0;                                                                      \
            if (w >= 8u) {                                                                   \
                for (; bx + 2u <= nbx; bx += 2u) {                                           \
                    const u8* sblk = sy + xblk[bx];                                          \
                    const u32 dx = bx << 4;                                                  \
                    __m256i q0a = rsx_tile32_apply_avx2((OP), _mm256_loadu_si256((const __m256i*)(sblk)),       shuf256, am256); \
                    __m256i q1a = rsx_tile32_apply_avx2((OP), _mm256_loadu_si256((const __m256i*)(sblk + 32u)), shuf256, am256); \
                    __m256i q0b = rsx_tile32_apply_avx2((OP), _mm256_loadu_si256((const __m256i*)(sblk + 64u)), shuf256, am256); \
                    __m256i q1b = rsx_tile32_apply_avx2((OP), _mm256_loadu_si256((const __m256i*)(sblk + 96u)), shuf256, am256); \
                    const __m256i r01a = _mm256_permute4x64_epi64(q0a, _MM_SHUFFLE(3, 1, 2, 0)); \
                    const __m256i r23a = _mm256_permute4x64_epi64(q1a, _MM_SHUFFLE(3, 1, 2, 0)); \
                    const __m256i r01b = _mm256_permute4x64_epi64(q0b, _MM_SHUFFLE(3, 1, 2, 0)); \
                    const __m256i r23b = _mm256_permute4x64_epi64(q1b, _MM_SHUFFLE(3, 1, 2, 0)); \
                    _mm256_storeu_si256((__m256i*)(d0 + dx), _mm256_permute2x128_si256(r01a, r01b, 0x20)); \
                    _mm256_storeu_si256((__m256i*)(d1 + dx), _mm256_permute2x128_si256(r01a, r01b, 0x31)); \
                    _mm256_storeu_si256((__m256i*)(d2 + dx), _mm256_permute2x128_si256(r23a, r23b, 0x20)); \
                    _mm256_storeu_si256((__m256i*)(d3 + dx), _mm256_permute2x128_si256(r23a, r23b, 0x31)); \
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
        for (u32 y = 0; y < h; y += 4u) {                                                    \
            const u8* sy = src + (size_t)rsx_swizzle_offset_i(0, y, l2w, l2h) * 4u;          \
            u8* d0 = d + (size_t)y * dst_pitch;                                              \
            u8* d1 = d0 + dst_pitch;                                                         \
            u8* d2 = d1 + dst_pitch;                                                         \
            u8* d3 = d2 + dst_pitch;                                                         \
            for (u32 bx = 0; bx < nbx; bx++) {                                               \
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

    for (u32 y = 0; y < h; y += 4u) {
        const u8* sy = src + (size_t)rsx_swizzle_offset_i(0, y, l2w, l2h);
        u8* d0 = d + (size_t)y * dst_pitch;
        u8* d1 = d0 + dst_pitch;
        u8* d2 = d1 + dst_pitch;
        u8* d3 = d2 + dst_pitch;
        u32 bx = 0;
#ifdef RSX_TEX_AVX2
        if (w >= 8u) {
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
#endif
        for (; bx < nbx; bx++) {
            const u8* sblk = sy + xblk[bx];
            const u32 dx = bx << 2;
            const __m128i v = _mm_shuffle_epi8(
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
        for (; bx + 2u <= nbx; bx += 2u) {                                                   \
            const u8* sblk = sy + xblk[bx];                                                  \
            const u32 dx = bx << ((MODE) == 2 ? 4u : 3u);                                    \
            __m256i v0 = _mm256_loadu_si256((const __m256i*)(sblk));                         \
            __m256i v1 = _mm256_loadu_si256((const __m256i*)(sblk + 32u));                   \
            if ((MODE) == 1) {                                                               \
                v0 = _mm256_shuffle_epi8(v0, bs16_256);                                      \
                v1 = _mm256_shuffle_epi8(v1, bs16_256);                                      \
            }                                                                                \
            const __m256i p0 = _mm256_permutevar8x32_epi32(v0, perm256);                     \
            const __m256i p1 = _mm256_permutevar8x32_epi32(v1, perm256);                     \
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

#define RSX_TILE16_LOOP(MODE, BASEF)                                                         \
    do {                                                                                     \
        for (u32 y = 0; y < h; y += 4u) {                                                    \
            const u8* sy = src + (size_t)rsx_swizzle_offset_i(0, y, l2w, l2h) * 2u;          \
            u8* d0 = d + (size_t)y * dst_pitch;                                              \
            u8* d1 = d0 + dst_pitch;                                                         \
            u8* d2 = d1 + dst_pitch;                                                         \
            u8* d3 = d2 + dst_pitch;                                                         \
            u32 bx = 0;                                                                      \
            RSX_TILE16_AVX2_BODY(MODE, BASEF)                                                \
            for (; bx < nbx; bx++) {                                                         \
                const u8* sblk = sy + xblk[bx];                                              \
                const u32 dx = bx << ((MODE) == 2 ? 4u : 3u);                                \
                __m128i v0 = _mm_loadu_si128((const __m128i*)(sblk));                        \
                __m128i v1 = _mm_loadu_si128((const __m128i*)(sblk + 16u));                  \
                if ((MODE) == 1) {                                                           \
                    v0 = _mm_shuffle_epi8(v0, bs16_128);                                     \
                    v1 = _mm_shuffle_epi8(v1, bs16_128);                                     \
                }                                                                            \
                const __m128i r01 = _mm_shuffle_epi32(v0, _MM_SHUFFLE(3, 1, 2, 0));          \
                const __m128i r23 = _mm_shuffle_epi32(v1, _MM_SHUFFLE(3, 1, 2, 0));          \
                if ((MODE) == 2) {                                                           \
                    __m128i u0, u1, u2, u3;                                                  \
                    rsx_unpack_8x_packed16_sse((BASEF), r01, &u0, &u1);                      \
                    rsx_unpack_8x_packed16_sse((BASEF), r23, &u2, &u3);                      \
                    _mm_storeu_si128((__m128i*)(d0 + dx), u0);                               \
                    _mm_storeu_si128((__m128i*)(d1 + dx), u1);                               \
                    _mm_storeu_si128((__m128i*)(d2 + dx), u2);                               \
                    _mm_storeu_si128((__m128i*)(d3 + dx), u3);                               \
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
    const __m256i perm256 = _mm256_setr_epi32(0, 2, 1, 3,  4, 6, 5, 7);
    const __m256i bs16_256 = _mm256_setr_epi8(
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14,
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14);
    (void)perm256; (void)bs16_256;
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
#undef RSX_TILE16_AVX2_BODY

/* Swizzled 64-bit texels (R16G16B16A16F: 0x9A) in 4x4 (128 B) cache-line tiles. */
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

    for (u32 y = 0; y < h; y += 4u) {
        const u8* sy = src + (size_t)rsx_swizzle_offset_i(0, y, l2w, l2h) * 8u;
        u8* d0 = d + (size_t)y * dst_pitch;
        u8* d1 = d0 + dst_pitch;
        u8* d2 = d1 + dst_pitch;
        u8* d3 = d2 + dst_pitch;
        for (u32 bx = 0; bx < nbx; bx++) {
            const u8* sblk = sy + xblk[bx];
            const u32 dx = bx << 5;
#ifdef RSX_TEX_AVX2
            const __m256i q0 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sblk)),       bs16);
            const __m256i q1 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sblk + 32u)), bs16);
            const __m256i q2 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sblk + 64u)), bs16);
            const __m256i q3 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sblk + 96u)), bs16);
            _mm256_storeu_si256((__m256i*)(d0 + dx), _mm256_permute2x128_si256(q0, q1, 0x20));
            _mm256_storeu_si256((__m256i*)(d1 + dx), _mm256_permute2x128_si256(q0, q1, 0x31));
            _mm256_storeu_si256((__m256i*)(d2 + dx), _mm256_permute2x128_si256(q2, q3, 0x20));
            _mm256_storeu_si256((__m256i*)(d3 + dx), _mm256_permute2x128_si256(q2, q3, 0x31));
#else
            _mm_storeu_si128((__m128i*)(d0 + dx),       _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sblk)),        bs16));
            _mm_storeu_si128((__m128i*)(d1 + dx),       _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sblk + 16u)),  bs16));
            _mm_storeu_si128((__m128i*)(d0 + dx + 16u), _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sblk + 32u)),  bs16));
            _mm_storeu_si128((__m128i*)(d1 + dx + 16u), _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sblk + 48u)),  bs16));
            _mm_storeu_si128((__m128i*)(d2 + dx),       _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sblk + 64u)),  bs16));
            _mm_storeu_si128((__m128i*)(d3 + dx),       _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sblk + 80u)),  bs16));
            _mm_storeu_si128((__m128i*)(d2 + dx + 16u), _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sblk + 96u)),  bs16));
            _mm_storeu_si128((__m128i*)(d3 + dx + 16u), _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(sblk + 112u)), bs16));
#endif
        }
    }
}

/* Swizzled 128-bit texels (R32G32B32A32F: 0x9B) in 4x4 (256 B) tiles. */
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

    for (u32 y = 0; y < h; y += 4u) {
        const u8* sy = src + (size_t)rsx_swizzle_offset_i(0, y, l2w, l2h) * 16u;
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
            static const u8 k_dx[16] = {
                0, 16, 0, 16, 32, 48, 32, 48, 0, 16, 0, 16, 32, 48, 32, 48
            };
            u8* const rows[4] = { d0 + dx, d1 + dx, d2 + dx, d3 + dx };
            static const u8 k_dy[16] = {
                0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3
            };
            for (u32 k = 0; k < 16u; k++) {
                const __m128i v = _mm_shuffle_epi8(
                    _mm_loadu_si128((const __m128i*)(sblk + k * 16u)), bs32);
                _mm_storeu_si128((__m128i*)(rows[k_dy[k]] + k_dx[k]), v);
            }
#endif
        }
    }
}
#endif

static int rsx_decode_swizzled_fast(u8* d, u32 dst_pitch, const u8* src,
                                    u32 w, u32 h, const rsx_tex_layout* tl,
                                    int argb_as_rgba)
{
    if (w > 4096u) return 0;
    const u32 l2w = rsx_log2_ceil(w), l2h = rsx_log2_ceil(h);
    const u32 sbpp = tl->bytes_per_texel, dbpp = tl->dst_bytes_per_texel;

#ifdef RSX_TEX_SSSE3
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

    /* Portable tabulated-Morton fallback (covers small w/h < 4 and non-SSSE3 builds). */
    u32 xs_l[1024];
    u32* const xs = (w <= 1024u) ? xs_l : (u32*)malloc((size_t)w * sizeof(u32));
    if (!xs) return 0;
    for (u32 x = 0; x < w; x++) xs[x] = rsx_swizzle_offset(x, 0, l2w, l2h) * sbpp;

    if ((tl->base_format == 0x85u || tl->base_format == 0x9Eu) &&
        sbpp == 4u && dbpp == 4u) {
        const u32 amask = (tl->base_format == 0x9Eu) ? 0xFF000000u : 0u;
        for (u32 y = 0; y < h; y++) {
            const u8* sy = src + (size_t)rsx_swizzle_offset(0, y, l2w, l2h) * 4u;
            u8* drow = d + (size_t)y * dst_pitch;
            if (argb_as_rgba) {
                for (u32 x = 0; x < w; x++) { u32 v; memcpy(&v, sy + xs[x], 4); v |= amask; memcpy(drow + (size_t)x * 4u, &v, 4); }
            } else {
                for (u32 x = 0; x < w; x++) { u32 v; memcpy(&v, sy + xs[x], 4); v = ((v >> 8) | (v << 24)) | amask; memcpy(drow + (size_t)x * 4u, &v, 4); }
            }
        }
    } else {
        for (u32 y = 0; y < h; y++) {
            const u8* sy = src + (size_t)rsx_swizzle_offset(0, y, l2w, l2h) * sbpp;
            u8* drow = d + (size_t)y * dst_pitch;
            for (u32 x = 0; x < w; x++)
                decode_texel(tl, sy + xs[x], drow + (size_t)x * dbpp, argb_as_rgba);
        }
    }
    if (xs != xs_l) free(xs);
    return 1;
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
        if (dst_pitch == tl->row_bytes) {
            memcpy(d, src, (size_t)tl->rows * tl->row_bytes);
        } else {
            for (u32 y = 0; y < tl->rows; y++)
                memcpy(d + (size_t)y * dst_pitch,
                       src + (size_t)y * tl->row_bytes, tl->row_bytes);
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

    for (u32 y = 0; y < h; y++) {
        u8* drow = d + (size_t)y * dst_pitch;
        for (u32 x = 0; x < w; x++) {
            const u8* s = tl->swizzled
                ? src + (size_t)rsx_swizzle_offset(x, y, l2w, l2h) * sbpp
                : src + (size_t)y * tl->row_bytes + (size_t)x * sbpp;
            decode_texel(tl, s, drow + (size_t)x * dbpp, argb_as_rgba);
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
