/*
 * ps3recomp - RSX Vertex Format Mapping
 *
 * Maps RSX vertex attribute types to host API formats.
 * RSX uses NV-style vertex attribute encoding from the NV4097 register.
 */

#ifndef PS3RECOMP_RSX_VERTEX_FORMATS_H
#define PS3RECOMP_RSX_VERTEX_FORMATS_H

#include "rsx_commands.h"

#if defined(_MSC_VER)
#define RSX_VTX_FORCE_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define RSX_VTX_FORCE_INLINE inline __attribute__((always_inline))
#else
#define RSX_VTX_FORCE_INLINE inline
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* RSX vertex attribute type values (from NV4097_SET_VERTEX_DATA_ARRAY_FORMAT) */
#define RSX_VERTEX_TYPE_NONE           0  /* disabled */
#define RSX_VERTEX_TYPE_S1             1  /* signed normalized 16-bit */
#define RSX_VERTEX_TYPE_F              2  /* float32 */
#define RSX_VERTEX_TYPE_SF             3  /* half-float (float16) */
#define RSX_VERTEX_TYPE_UB             4  /* unsigned byte */
#define RSX_VERTEX_TYPE_S32K           5  /* signed 16-bit */
#define RSX_VERTEX_TYPE_CMP            6  /* compressed (11-11-10 packed) */
#define RSX_VERTEX_TYPE_UB256          7  /* unsigned byte (0-255, NOT normalized) */

/* One byte per type; types outside 0..7 are disabled/unknown (size 0). */
static const u8 rsx_vertex_type_size_lut[8] = {
    0, 2, 4, 2, 1, 2, 4, 1
};

/* Get the byte size of one component for an RSX vertex type */
static RSX_VTX_FORCE_INLINE u32 rsx_vertex_type_size(u32 type)
{
    return type < 8u ? (u32)rsx_vertex_type_size_lut[type] : 0u;
}

/* Get the total byte size of a vertex attribute (type * components) */
static RSX_VTX_FORCE_INLINE u32 rsx_vertex_attrib_size(u32 type,
                                                       u32 num_components)
{
    if (type >= 8u)
        return 0u;
    if (type == RSX_VERTEX_TYPE_CMP)
        return 4u; /* always 4 bytes packed, independent of components */
    return (u32)rsx_vertex_type_size_lut[type] * num_components;
}

static RSX_VTX_FORCE_INLINE u32 rsx_vertex_ctz32(u32 v)
{
#if defined(__GNUC__) || defined(__clang__)
    return (u32)__builtin_ctz(v);
#else
    u32 n = 0;
    while ((v & 1u) == 0u) { v >>= 1; n++; }
    return n;
#endif
}

/* Resolve one attribute's element under
 * NV4097_SET_FREQUENCY_DIVIDER_OPERATION. Frequency 0/1 is ordinary vertex
 * fetch, a set operation bit is modulo (instanced template), and a clear bit
 * is division (one per-instance datum shared by `frequency` vertices). */
static RSX_VTX_FORCE_INLINE u32 rsx_vertex_element_index(u32 vertex_id,
                                                         u32 base_index,
                                                         u32 frequency,
                                                         u32 modulo)
{
    if (frequency <= 1)
        return (vertex_id + base_index) & 0x000FFFFFu;
    /* Power-of-two frequencies are common for instancing; turn the integer
     * divide/modulo into a mask or shift. Frequency > 1 here, so ctz is safe. */
    if ((frequency & (frequency - 1u)) == 0u) {
        if (modulo)
            return vertex_id & (frequency - 1u);
        return vertex_id >> rsx_vertex_ctz32(frequency);
    }
    if (modulo)
        return vertex_id % frequency;
    return vertex_id / frequency;
}

/* DXGI format values for D3D12 input layout */
#define DXGI_FORMAT_R32_FLOAT           41
#define DXGI_FORMAT_R32G32_FLOAT        16
#define DXGI_FORMAT_R32G32B32_FLOAT     6
#define DXGI_FORMAT_R32G32B32A32_FLOAT  2
#define DXGI_FORMAT_R16_FLOAT           54
#define DXGI_FORMAT_R16G16_FLOAT        34
#define DXGI_FORMAT_R16G16B16A16_FLOAT  10
#define DXGI_FORMAT_R8_UNORM            61
#define DXGI_FORMAT_R8G8_UNORM          49
#define DXGI_FORMAT_R8G8B8A8_UNORM      28
#define DXGI_FORMAT_R8_UINT             62
#define DXGI_FORMAT_R8G8_UINT           50
#define DXGI_FORMAT_R8G8B8A8_UINT       30
#define DXGI_FORMAT_R16_SNORM           56
#define DXGI_FORMAT_R16G16_SNORM        36
#define DXGI_FORMAT_R16G16B16A16_SNORM  13

/* Indexed by [RSX type][component count 0..7]. Counts 5..7 are padded with 0
 * (DXGI_FORMAT_UNKNOWN), matching the old nested switch exactly, so both
 * bounds collapse into one `(type | count) >= 8` test and a shift/index. */
static const u8 rsx_vertex_dxgi_lut[8][8] = {
    /* NONE  */ {  0,  0,  0,  0,  0, 0, 0, 0 },
    /* S1    */ {  0, 56, 36,  0, 13, 0, 0, 0 },
    /* F     */ {  0, 41, 16,  6,  2, 0, 0, 0 },
    /* SF    */ {  0, 54, 34,  0, 10, 0, 0, 0 },
    /* UB    */ {  0, 61, 49,  0, 28, 0, 0, 0 },
    /* S32K  */ {  0,  0,  0,  0,  0, 0, 0, 0 },
    /* CMP   */ {  0,  0,  0,  0,  0, 0, 0, 0 },
    /* UB256 */ {  0, 62, 50,  0, 30, 0, 0, 0 },
};

/* Map RSX vertex type + component count to DXGI format.
 * Returns 0 (DXGI_FORMAT_UNKNOWN) for unsupported combinations. */
static RSX_VTX_FORCE_INLINE u32 rsx_to_dxgi_format(u32 type,
                                                   u32 num_components)
{
    if ((type | num_components) >= 8u)
        return 0u;
    return (u32)rsx_vertex_dxgi_lut[type][num_components];
}

#ifdef __cplusplus
}
#endif
#endif
