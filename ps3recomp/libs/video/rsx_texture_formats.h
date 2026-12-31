/*
 * ps3recomp - RSX Texture Format Mapping
 *
 * Maps RSX NV40-style texture formats to DXGI formats for D3D12.
 * Reference: RPCS3 rpcs3/Emu/RSX/gcm_enums.h and rsx_utils.h
 */

#ifndef PS3RECOMP_RSX_TEXTURE_FORMATS_H
#define PS3RECOMP_RSX_TEXTURE_FORMATS_H

#include "rsx_commands.h"

#if defined(_MSC_VER)
#define RSX_TEX_FORCE_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define RSX_TEX_FORCE_INLINE inline __attribute__((always_inline))
#else
#define RSX_TEX_FORCE_INLINE inline
#endif

/* Keep each compact LUT in one aligned cache line so a per-texture format
 * query never pays for a split load. */
#if defined(_MSC_VER)
#define RSX_TEX_ALIGN_PREFIX __declspec(align(64))
#define RSX_TEX_ALIGN_SUFFIX
#elif defined(__GNUC__) || defined(__clang__)
#define RSX_TEX_ALIGN_PREFIX
#define RSX_TEX_ALIGN_SUFFIX __attribute__((aligned(64)))
#else
#define RSX_TEX_ALIGN_PREFIX
#define RSX_TEX_ALIGN_SUFFIX
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* RSX texture format values (from NV4097_SET_TEXTURE_FORMAT, bits 8-15) */
#define RSX_TEXTURE_B8               0x81
#define RSX_TEXTURE_A1R5G5B5         0x82
#define RSX_TEXTURE_A4R4G4B4         0x83
#define RSX_TEXTURE_R5G6B5           0x84
#define RSX_TEXTURE_A8R8G8B8         0x85
#define RSX_TEXTURE_COMPRESSED_DXT1  0x86
#define RSX_TEXTURE_COMPRESSED_DXT23 0x87
#define RSX_TEXTURE_COMPRESSED_DXT45 0x88
#define RSX_TEXTURE_G8B8             0x8B
#define RSX_TEXTURE_R6G5B5           0x8F
#define RSX_TEXTURE_DEPTH24_D8       0x90
#define RSX_TEXTURE_DEPTH24_D8_FLOAT 0x91
#define RSX_TEXTURE_DEPTH16          0x92
#define RSX_TEXTURE_DEPTH16_FLOAT    0x93
#define RSX_TEXTURE_X16              0x94  /* float16 single channel */
#define RSX_TEXTURE_Y16_X16          0x95  /* float16 two channels */
#define RSX_TEXTURE_R5G5B5A1         0x97
#define RSX_TEXTURE_W16_Z16_Y16_X16_FLOAT 0x9A
#define RSX_TEXTURE_W32_Z32_Y32_X32_FLOAT 0x9B
#define RSX_TEXTURE_X32_FLOAT        0x9C
#define RSX_TEXTURE_D1R5G5B5         0x9D
#define RSX_TEXTURE_D8R8G8B8         0x9E
#define RSX_TEXTURE_Y16_X16_FLOAT    0x9F
#define RSX_TEXTURE_COMPRESSED_B8R8_G8R8 0xAD
#define RSX_TEXTURE_COMPRESSED_R8B8_R8G8 0xAE

/* The format byte is an 8-bit index, but every defined RSX texture format
 * lies in 0x80..0x9F and all other codes take the old switch defaults. Two
 * 32-byte tables offset by 0x80 replace the former pair of 256-byte tables,
 * cutting the hot rodata footprint from 512 bytes to 64 (one cache line per
 * query). The unsigned range test also rejects wrap-around values safely.
 *
 * bpp defaults to 32 for unknown/unsupported codes; DXGI defaults to 0
 * (DXGI_FORMAT_UNKNOWN). */
static const RSX_TEX_ALIGN_PREFIX u8 rsx_texture_bpp_lut[32]
    RSX_TEX_ALIGN_SUFFIX = {
    /* 0x80 */ 32,  8, 16, 16, 16, 32,  4,  8,
    /* 0x88 */  8, 32, 32, 16, 32, 32, 32, 32,
    /* 0x90 */ 32, 32, 16, 16, 16, 32, 32, 32,
    /* 0x98 */ 32, 32, 64,128, 32, 32, 32, 32,
};

static const RSX_TEX_ALIGN_PREFIX u8 rsx_texture_dxgi_lut[32]
    RSX_TEX_ALIGN_SUFFIX = {
    /* 0x80 */  0, 61, 86,115, 85, 87, 71, 74,
    /* 0x88 */ 77,  0,  0, 49,  0,  0,  0,  0,
    /* 0x90 */ 45,  0, 55,  0, 54, 34,  0, 86,
    /* 0x98 */  0,  0, 10,  2, 41,  0, 87, 34,
};

/* Extract the base format from the full texture format word.
 * The format field is in bits 8-15 of the NV4097_SET_TEXTURE_FORMAT register. */
static RSX_TEX_FORCE_INLINE u32 rsx_texture_get_format(u32 format_word)
{
    return (format_word >> 8) & 0xFF;
}

/* Check if format is swizzled (bit 5 of format_word) */
static RSX_TEX_FORCE_INLINE int rsx_texture_is_swizzled(u32 format_word)
{
    return (format_word & 0x20) != 0;
}

/* Get bits per pixel for an RSX texture format. Out-of-range formats fold to
 * index 0, whose entry is the 32-bpp default, so the query becomes one
 * branchless masked load. */
static RSX_TEX_FORCE_INLINE u32 rsx_texture_bpp(u32 format)
{
    const u32 off = format - 0x80u;
    const u32 idx = off & (0u - (u32)(off < 32u));
    return (u32)rsx_texture_bpp_lut[idx];
}

/* Check if an RSX texture format is 4x4 block-compressed (DXT1/3/5).
 * The three compressed codes are contiguous (0x86..0x88), so a single
 * unsigned range test replaces the table load and bounds check. */
static RSX_TEX_FORCE_INLINE int rsx_texture_is_compressed(u32 format)
{
    return format - (u32)RSX_TEXTURE_COMPRESSED_DXT1 <=
           (u32)(RSX_TEXTURE_COMPRESSED_DXT45 - RSX_TEXTURE_COMPRESSED_DXT1);
}

/* Bytes in one 4x4 compressed block (8 for DXT1, 16 for DXT3/5, else 0).
 * Only the three contiguous DXT codes have blocks and DXT3/5 share the same
 * size, so one range test plus a branchless mask avoids a table load and a
 * branch on every format query. */
static RSX_TEX_FORCE_INLINE u32 rsx_texture_block_size(u32 format)
{
    const u32 dxt = format - (u32)RSX_TEXTURE_COMPRESSED_DXT1;
    const u32 valid = (u32)(dxt <=
        (u32)(RSX_TEXTURE_COMPRESSED_DXT45 - RSX_TEXTURE_COMPRESSED_DXT1));
    return (0u - valid) & (8u + ((u32)(dxt != 0u) << 3));
}

/* DXGI format constants (subset needed for texture mapping) */
#define DXGI_FORMAT_R8_UNORM_TEX         61
#define DXGI_FORMAT_R8G8_UNORM_TEX       49
#define DXGI_FORMAT_B8G8R8A8_UNORM       87
#define DXGI_FORMAT_B5G5R5A1_UNORM       86
#define DXGI_FORMAT_B5G6R5_UNORM         85
#define DXGI_FORMAT_B4G4R4A4_UNORM       115
#define DXGI_FORMAT_R16_FLOAT_TEX        54
#define DXGI_FORMAT_R16G16_FLOAT_TEX     34
#define DXGI_FORMAT_R16G16B16A16_FLOAT_TEX 10
#define DXGI_FORMAT_R32_FLOAT_TEX        41
#define DXGI_FORMAT_R32G32B32A32_FLOAT_TEX 2
#define DXGI_FORMAT_BC1_UNORM            71  /* DXT1 */
#define DXGI_FORMAT_BC2_UNORM            74  /* DXT3 */
#define DXGI_FORMAT_BC3_UNORM            77  /* DXT5 */
#define DXGI_FORMAT_D24_UNORM_S8_UINT    45
#define DXGI_FORMAT_D16_UNORM            55

/* Map RSX texture format to DXGI format.
 * Returns 0 (DXGI_FORMAT_UNKNOWN) for unsupported formats. Index 0 holds that
 * unknown-format default, so an invalid format becomes a branchless masked
 * load like rsx_texture_bpp. */
static RSX_TEX_FORCE_INLINE u32 rsx_to_dxgi_texture_format(u32 rsx_format)
{
    const u32 off = rsx_format - 0x80u;
    const u32 idx = off & (0u - (u32)(off < 32u));
    return (u32)rsx_texture_dxgi_lut[idx];
}

#ifdef __cplusplus
}
#endif
#endif
