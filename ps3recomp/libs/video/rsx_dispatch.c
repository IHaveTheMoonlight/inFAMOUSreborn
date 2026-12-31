/*
 * ps3recomp - NV4097 method dispatcher (Track B / LAYER 2)
 *
 * See rsx_dispatch.h for the design and the clean-room source list.
 *
 * Register/method facts used here (envytools rnndb nv30-40_3d + Mesa nv30
 * + psdevwiki; RPCS3 consulted as a read-only semantics oracle):
 *
 *   0x0194 DMA_COLOR0, 0x018C DMA_COLOR1, 0x01B4/0x01B8 DMA_COLOR2/3,
 *   0x0198 DMA_ZETA                DMA handle 0xFEED0000 = RSX local memory,
 *                                  0xFEED0001 = main (IO-mapped) memory
 *   0x0200 RT_HORIZ  x[0:15] w[16:31]      0x0204 RT_VERT y/h
 *   0x0208 RT_FORMAT color[0:4] depth[5:7] type[8:11] aa[12:15]
 *   0x020C/021C/0280/0284 COLOR0-3_PITCH   0x0210/0218/0288/028C COLOR0-3_OFFSET
 *   0x0214 ZETA_OFFSET   0x022C ZETA_PITCH   0x0220 RT_ENABLE
 *   0x0A00 VIEWPORT_HORIZ x/w   0x0A04 VIEWPORT_VERT y/h
 *   0x0A20..0x0A2C VIEWPORT_TRANSLATE[4]  0x0A30..0x0A3C VIEWPORT_SCALE[4]
 *   0x0B80..0x0BFC VP_UPLOAD_INST window (load ptr auto-advances per vec4)
 *   0x1680+i*4 VTXBUF_OFFSET[i]  bit31 = location, [0:30] = offset
 *   0x1840+i*4 TEX_SIZE1[i] (control3) pitch[0:19] depth[20:31]
 *   0x1A00+i*0x20 fragment texture unit i (16 units, 8 words each):
 *     +0x00 TEX_OFFSET   +0x04 TEX_FORMAT dma[0:1] (1 = local, 2 = main)
 *                          cube[2] border[3] dims[4:7] fmt[8:15] mips[16:19]
 *     +0x08 TEX_WRAP     +0x0C TEX_ENABLE (control0, enable = bit 31)
 *     +0x10 TEX_SWIZZLE (component remap)  +0x14 TEX_FILTER
 *     +0x18 TEX_NPOT_SIZE height[0:15] width[16:31]  +0x1C TEX_BORDER_COLOR
 *   0x1738 VERTEX_DATA_BASE_OFFSET  0x173C VB_ELEMENT_BASE
 *   0x1740+i*4 VTXFMT[i] type[0:3] size[4:7] stride[8:15] frequency[16:31]
 *   0x1808 VERTEX_BEGIN_END  arg = primitive, 0 = end
 *   0x1814 VB_VERTEX_BATCH   first[0:23] (count-1)[24:31]
 *   0x1818 INLINE_ARRAY     vertex data pushed through the FIFO itself
 *   0x181C IDXBUF_OFFSET     0x1820 IDXBUF_FORMAT location[0:3] type[4:11]
 *   0x1824 VB_INDEX_BATCH    first[0:23] (count-1)[24:31]
 *   0x1D8C CLEAR_DEPTH_VALUE  0x1D90 CLEAR_COLOR_VALUE (A8R8G8B8)
 *   0x1D94 CLEAR_BUFFERS     Z=0x01 S=0x02 R=0x10 G=0x20 B=0x40 A=0x80
 *   0x1E9C VP_UPLOAD_FROM_ID (transform program load pointer)
 *   0x1EFC VP_UPLOAD_CONST_ID (transform constant load pointer; NOT
 *          auto-advancing — every burst re-reads it)
 *   0x1F00..0x1F7C VP_UPLOAD_CONST window: word i -> slot load + i/4, lane i%4
 *   0xE944 gcm driver-queue flip (established empirically from this title)
 */

#include "rsx_dispatch.h"

#include <string.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(__GNUC__) || defined(__clang__)
#define RSX_DSP_FORCEINLINE __attribute__((always_inline)) inline
#define RSX_DSP_NOINLINE __attribute__((noinline))
#define RSX_DSP_COLD_NOINLINE __attribute__((noinline, cold))
#define RSX_DSP_UNUSED __attribute__((unused))
#define RSX_DSP_LIKELY(x)   __builtin_expect(!!(x), 1)
#define RSX_DSP_UNLIKELY(x) __builtin_expect(!!(x), 0)
#elif defined(_MSC_VER)
#define RSX_DSP_FORCEINLINE __forceinline
#define RSX_DSP_NOINLINE __declspec(noinline)
#define RSX_DSP_COLD_NOINLINE __declspec(noinline)
#define RSX_DSP_UNUSED
#define RSX_DSP_LIKELY(x)   (x)
#define RSX_DSP_UNLIKELY(x) (x)
#else
#define RSX_DSP_FORCEINLINE inline
#define RSX_DSP_NOINLINE
#define RSX_DSP_COLD_NOINLINE
#define RSX_DSP_UNUSED
#define RSX_DSP_LIKELY(x)   (x)
#define RSX_DSP_UNLIKELY(x) (x)
#endif

#define M_DMA_COLOR1            0x018C
#define M_DMA_COLOR0            0x0194
#define M_DMA_ZETA              0x0198
#define M_DMA_COLOR2            0x01B4
#define M_DMA_COLOR3            0x01B8
#define M_RT_HORIZ              0x0200
#define M_RT_VERT               0x0204
#define M_RT_FORMAT             0x0208
#define M_COLOR0_PITCH          0x020C
#define M_COLOR0_OFFSET         0x0210
#define M_ZETA_OFFSET           0x0214
#define M_COLOR1_OFFSET         0x0218
#define M_COLOR1_PITCH          0x021C
#define M_RT_ENABLE             0x0220
#define M_ZETA_PITCH            0x022C
#define M_COLOR2_PITCH          0x0280
#define M_COLOR3_PITCH          0x0284
#define M_COLOR2_OFFSET         0x0288
#define M_COLOR3_OFFSET         0x028C
#define M_VIEWPORT_HORIZ        0x0A00
#define M_VIEWPORT_VERT         0x0A04
#define M_VIEWPORT_TRANSLATE    0x0A20
#define M_VIEWPORT_SCALE        0x0A30
#define M_VP_UPLOAD_INST        0x0B80
#define M_VTXBUF_OFFSET         0x1680
#define M_VERTEX_DATA_BASE      0x1738
#define M_VB_ELEMENT_BASE       0x173C
#define M_VTXFMT                0x1740
#define M_VERTEX_BEGIN_END      0x1808
#define M_VB_VERTEX_BATCH       0x1814
#define M_INLINE_ARRAY          0x1818
#define M_IDXBUF_OFFSET         0x181C
#define M_IDXBUF_FORMAT         0x1820
#define M_VB_INDEX_BATCH        0x1824
#define M_TEX_SIZE1             0x1840  /* + unit * 4  (control3)           */
#define M_TEX_OFFSET            0x1A00  /* + unit * 0x20 (8-word unit block) */
#define M_VERTEX_TEXTURE        0x0900  /* + unit * 0x20 (8-word unit block) */
#define M_FP_ACTIVE_PROGRAM     0x08E4  /* offset | dma-context [1:0]        */
#define M_FP_CONTROL            0x1D60
#define M_VP_START_FROM_ID      0x1EA0
#define M_VTX_ATTR_4F           0x1C00  /* + attr * 0x10, 4 float words      */
#define M_CLEAR_DEPTH_VALUE     0x1D8C
#define M_CLEAR_COLOR_VALUE     0x1D90
#define M_CLEAR_BUFFERS         0x1D94
#define M_VP_UPLOAD_FROM_ID     0x1E9C
#define M_VP_UPLOAD_CONST_ID    0x1EFC
#define M_VP_UPLOAD_CONST       0x1F00
#define M_GCM_FLIP_HEAD_0       0xE920
#define M_GCM_FLIP_HEAD_1       0xE924
#define M_GCM_DRIVER_FLIP       0xE944
/* Primitive restart: a sentinel index value that breaks a TRIANGLE_STRIP/
 * FAN mid-draw with no connecting triangle (RPCS3 oracle: gcm_enums.h
 * NV4097_SET_RESTART_INDEX_ENABLE/NV4097_SET_RESTART_INDEX; semantics in
 * rsx_methods.h restart_index_enabled()/restart_index() -- enabled only
 * when the enable bit is set AND, for 16-bit index buffers, the configured
 * value fits in 16 bits). */
#define M_RESTART_INDEX_ENABLE  0x1DAC
#define M_RESTART_INDEX         0x1DB0

/* Render state consumed directly by the replay harness's PSO builder
 * (rsx_dsp_reg reads straight out of the register file, so these already
 * took effect before being classified here; this fixes the coverage report
 * to match reality instead of showing them as TODO). Addresses from
 * tools/nv40_methods.py (envytools rnndb). */
#define M_ALPHA_FUNC_ENABLE     0x0304
#define M_ALPHA_FUNC_FUNC       0x0308
#define M_ALPHA_FUNC_REF        0x030C
#define M_BLEND_FUNC_ENABLE     0x0310
#define M_BLEND_FUNC_SRC        0x0314
#define M_BLEND_FUNC_DST        0x0318
#define M_COLOR_MASK            0x0324
#define M_MRT_COLOR_MASK        0x0370
#define M_DEPTH_FUNC            0x0A6C
#define M_DEPTH_WRITE_ENABLE    0x0A70
#define M_DEPTH_TEST_ENABLE     0x0A74
#define M_CULL_FACE             0x1830
#define M_FRONT_FACE            0x1834
#define M_CULL_FACE_ENABLE      0x183C
#define M_VTX_CACHE_INVALIDATE  0x1714
#define M_NV4097_NOP            0x0100
#define M_VP_ATTRIB_EN          0x1FF0
#define M_VP_RESULT_EN          0x1FF4

#define DMA_HANDLE_LOCAL        0xFEED0000u
#define DMA_HANDLE_MAIN         0xFEED0001u

static RSX_DSP_FORCEINLINE u32 dma_to_location(u32 handle)
{
    return handle == DMA_HANDLE_MAIN ? RSX_LOCATION_MAIN : RSX_LOCATION_LOCAL;
}

static void mark_class(rsx_dispatch* rsx, u32 method, u32 count, u8 klass)
{
    for (u32 i = 0; i < count; i++)
        rsx->klass[(method >> 2) + i] = klass;
}

void rsx_dispatch_init(rsx_dispatch* rsx, const rsx_dispatch_sink* sink)
{
    memset(rsx, 0, sizeof(*rsx));
    if (sink)
        rsx->sink = *sink;

    /* s31 (scratch/s31_blue_emitter.md): the nv40 RESET DEFAULT for
     * COLOR_MASK is all-channels-on (RPCS3 rsx_methods.cpp:345,983 seeds
     * registers[NV4097_SET_COLOR_MASK]=0x1010101). Seeding it here makes a
     * raw register read trustworthy for every consumer: a game-written 0 is
     * a REAL "write no color channels" (the character shadow-mask
     * depth-prime pass), distinguishable from never-initialized. Without
     * the seed, consumers substituted mask=ALL for 0 and force-wrote the
     * depth-only pass's garbage FP output (the blue-character class). */
    rsx->regs[M_COLOR_MASK >> 2] = 0x01010101u;

    /* NV40 reset state is counter-clockwise front winding.  Leaving this
     * register zero made a live stream that relied on the hardware default
     * cull the exterior of orphanage meshes, while captured replay was correct
     * because its seeded register image already contained 0x901. */
    rsx->regs[M_FRONT_FACE >> 2] = 0x0901u;

    /* NV40 reset ZSTENCIL_CLEAR_VALUE (Z24S8: depth24<<8 | stencil8) is
     * 0xFFFFFF00 = depth 1.0, stencil 0 (RPCS3 rsx_methods.cpp reset image
     * as numbering oracle). Seeded so a raw register read is trustworthy for
     * clear consumers, mirroring COLOR_MASK/FRONT_FACE above. */
    rsx->regs[0x1D8C >> 2] = 0xFFFFFF00u;

    /* Execution methods */
    mark_class(rsx, M_VERTEX_BEGIN_END,  1, RSX_DSP_CLASS_EXEC);
    mark_class(rsx, M_VB_VERTEX_BATCH,   1, RSX_DSP_CLASS_EXEC);
    mark_class(rsx, M_INLINE_ARRAY,      1, RSX_DSP_CLASS_EXEC);
    mark_class(rsx, M_VB_INDEX_BATCH,    1, RSX_DSP_CLASS_EXEC);
    mark_class(rsx, M_CLEAR_BUFFERS,     1, RSX_DSP_CLASS_EXEC);
    mark_class(rsx, M_VP_UPLOAD_INST,   32, RSX_DSP_CLASS_EXEC);
    mark_class(rsx, M_VP_UPLOAD_CONST,  32, RSX_DSP_CLASS_EXEC);
    mark_class(rsx, M_GCM_FLIP_HEAD_0,   1, RSX_DSP_CLASS_EXEC);
    mark_class(rsx, M_GCM_FLIP_HEAD_1,   1, RSX_DSP_CLASS_EXEC);
    mark_class(rsx, M_GCM_DRIVER_FLIP,   1, RSX_DSP_CLASS_EXEC);

    /* State the getters decode */
    mark_class(rsx, M_DMA_COLOR1,        1, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_DMA_COLOR0,        2, RSX_DSP_CLASS_STATE); /* +ZETA */
    mark_class(rsx, M_DMA_COLOR2,        2, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_RT_HORIZ,         12, RSX_DSP_CLASS_STATE); /* 0x200..0x22C */
    mark_class(rsx, M_COLOR2_PITCH,      4, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_VIEWPORT_HORIZ,    2, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_VIEWPORT_TRANSLATE, 8, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_VTXBUF_OFFSET,    16, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_VERTEX_DATA_BASE,  2, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_VTXFMT,           16, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_IDXBUF_OFFSET,     2, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_TEX_SIZE1,        16, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_TEX_OFFSET, RSX_DSP_NUM_TEXTURES * 8, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_CLEAR_DEPTH_VALUE, 2, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_VP_UPLOAD_FROM_ID, 1, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_RESTART_INDEX_ENABLE, 2, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_VP_UPLOAD_CONST_ID, 1, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_FP_ACTIVE_PROGRAM, 1, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_FP_CONTROL,        1, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_VP_START_FROM_ID,  1, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_VTX_ATTR_4F,      64, RSX_DSP_CLASS_STATE);

    /* Alpha test / blend / color-mask / depth / cull: rsx_dsp_reg reads these
     * straight from the register file (replay_main.c's decode_render_state,
     * color-mask application), so they were already live; this only corrects
     * the coverage report. */
    mark_class(rsx, M_ALPHA_FUNC_ENABLE, 3, RSX_DSP_CLASS_STATE); /* ..FUNC_REF */
    mark_class(rsx, M_BLEND_FUNC_ENABLE, 5, RSX_DSP_CLASS_STATE); /* ..BLEND_EQUATION */
    mark_class(rsx, M_COLOR_MASK,        1, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_MRT_COLOR_MASK,    1, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_DEPTH_FUNC,        3, RSX_DSP_CLASS_STATE); /* ..TEST_ENABLE */
    mark_class(rsx, M_CULL_FACE,         1, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_FRONT_FACE,        1, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_CULL_FACE_ENABLE,  1, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_VP_ATTRIB_EN,      1, RSX_DSP_CLASS_STATE);
    mark_class(rsx, M_VP_RESULT_EN,      1, RSX_DSP_CLASS_STATE);

    /* Explicit no-ops: the vertex cache invalidate hint and the reserved
     * NOP method carry no state the replay harness needs (there is no CPU
     * vertex cache to invalidate; every draw re-fetches from guest memory
     * each time). Classifying them EXEC removes them from the TODO count
     * without pretending they do anything. */
    mark_class(rsx, M_VTX_CACHE_INVALIDATE, 1, RSX_DSP_CLASS_EXEC);
    mark_class(rsx, M_NV4097_NOP,           1, RSX_DSP_CLASS_EXEC);
}

void rsx_dispatch_seed_registers(rsx_dispatch* rsx, const u32* regs, u32 count)
{
    if (count > RSX_DSP_NUM_REGS)
        count = RSX_DSP_NUM_REGS;
    memcpy(rsx->regs, regs, count * sizeof(u32));
}

void rsx_dispatch_seed_transform_program(rsx_dispatch* rsx, const u32* words, u32 count)
{
    if (count > RSX_DSP_VP_WORDS)
        count = RSX_DSP_VP_WORDS;
    memcpy(rsx->vp, words, count * sizeof(u32));
}

void rsx_dispatch_seed_transform_constants(rsx_dispatch* rsx, const u32* words, u32 count)
{
    const u32 max_words = RSX_DSP_NUM_CONSTANTS * 4;
    if (count > max_words)
        count = max_words;
    memcpy(rsx->constants, words, count * sizeof(u32));
}

/* Every NV4097_SET_VERTEX_DATA* variant writes the same constant ("current")
 * attribute register a disabled array feeds. Only the 4F form was decoded, so a
 * colour set with SetVertexData4ub read as the (0,0,0,1) default: Tornado
 * Outbreak's UI draws its vertex colour that way, alpha 0 failed the alpha test
 * on every glyph, and 58 draws a frame reached an all-black screen. Fold each
 * variant into the 4F slots rsx_dsp_vertex_default reads. Offsets and packing
 * from the SDK (gcm_implementation_sub.h; x is the LOW byte/half). */
static RSX_DSP_FORCEINLINE RSX_DSP_UNUSED u32 vtx_f32_bits(float v)
{
    u32 w;
    memcpy(&w, &v, 4);
    return w;
}

#if (defined(_M_X64) || defined(__x86_64__)) && (defined(__SSE4_1__) || defined(__AVX2__))
#include <smmintrin.h>
#define RSX_DSP_SSE41 1
#endif
#if (defined(_M_X64) || defined(__x86_64__)) && (defined(__SSE4_1__) || defined(__SSE2__) || defined(__AVX2__))
#include <emmintrin.h>
#define RSX_DSP_SSE2 1
#endif
#if defined(_M_ARM64) || (defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__)))
#include <arm_neon.h>
#define RSX_DSP_NEON 1
#endif

static RSX_DSP_FORCEINLINE u32 rsx_dsp_bswap32(u32 v)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap32(v);
#elif defined(_MSC_VER)
    return _byteswap_ulong(v);
#else
    return ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
           ((v & 0x00FF0000u) >> 8)  | ((v & 0xFF000000u) >> 24);
#endif
}

/* Specialized SET_VERTEX_DATA folds. rsx_dispatch_method dispatches on the
 * exact method window first, so each here is force-inlined with no range
 * checks or unreachable variant branches; all write the same contiguous 4F
 * vec4 slots rsx_dsp_vertex_default reads. */
#define RSX_DSP_F32_ONE_BITS 0x3F800000u

/* Convert two packed signed 16-bit lanes to two IEEE-754 floats, low lane
 * first. The SIMD paths use exact int-to-float conversion; the scaled variant
 * applies the same single-precision multiply as the scalar form. */
static RSX_DSP_FORCEINLINE void vtx_fold_s16_pair_raw(u32* dst, u32 arg)
{
#if defined(RSX_DSP_NEON)
    const int16x4_t s16 = vreinterpret_s16_u32(vdup_n_u32(arg));
    const int32x4_t iv = vmovl_s16(s16);
    const float32x4_t fv = vcvtq_f32_s32(iv);
    vst1_f32((float*)dst, vget_low_f32(fv));
#elif defined(RSX_DSP_SSE41)
    const __m128i iv = _mm_cvtepi16_epi32(_mm_cvtsi32_si128((int)arg));
    const __m128 fv = _mm_cvtepi32_ps(iv);
    _mm_storel_epi64((__m128i*)dst, _mm_castps_si128(fv));
#elif defined(RSX_DSP_SSE2)
    const __m128i x = _mm_cvtsi32_si128((int)arg);
    const __m128i iv = _mm_unpacklo_epi16(x, _mm_srai_epi16(x, 15));
    const __m128 fv = _mm_cvtepi32_ps(iv);
    _mm_storel_epi64((__m128i*)dst, _mm_castps_si128(fv));
#else
    dst[0] = vtx_f32_bits((float)(int16_t)(arg & 0xFFFF));
    dst[1] = vtx_f32_bits((float)(int16_t)(arg >> 16));
#endif
}

static RSX_DSP_FORCEINLINE void vtx_fold_s16_pair_scaled(u32* dst, u32 arg)
{
    const float k = 1.0f / 32767.0f;
#if defined(RSX_DSP_NEON)
    const int16x4_t s16 = vreinterpret_s16_u32(vdup_n_u32(arg));
    const int32x4_t iv = vmovl_s16(s16);
    const float32x4_t fv = vmulq_f32(vcvtq_f32_s32(iv), vdupq_n_f32(k));
    vst1_f32((float*)dst, vget_low_f32(fv));
#elif defined(RSX_DSP_SSE41)
    const __m128i iv = _mm_cvtepi16_epi32(_mm_cvtsi32_si128((int)arg));
    const __m128 fv = _mm_mul_ps(_mm_cvtepi32_ps(iv), _mm_set1_ps(k));
    _mm_storel_epi64((__m128i*)dst, _mm_castps_si128(fv));
#elif defined(RSX_DSP_SSE2)
    const __m128i x = _mm_cvtsi32_si128((int)arg);
    const __m128i iv = _mm_unpacklo_epi16(x, _mm_srai_epi16(x, 15));
    const __m128 fv = _mm_mul_ps(_mm_cvtepi32_ps(iv), _mm_set1_ps(k));
    _mm_storel_epi64((__m128i*)dst, _mm_castps_si128(fv));
#else
    dst[0] = vtx_f32_bits((float)(int16_t)(arg & 0xFFFF) * k);
    dst[1] = vtx_f32_bits((float)(int16_t)(arg >> 16) * k);
#endif
}

static RSX_DSP_FORCEINLINE void vtx_const_fold_scaled4s(rsx_dispatch* rsx, u32 m, u32 arg)
{
    const u32 rel = m - 0x0A80u;
    const u32 attr = rel >> 3;
    const u32 word = (rel >> 2) & 1u;
    u32* const dst = &rsx->regs[(M_VTX_ATTR_4F >> 2) + attr * 4u];
    vtx_fold_s16_pair_scaled(dst + word * 2u, arg);
}

static RSX_DSP_FORCEINLINE void vtx_const_fold_data3f(rsx_dispatch* rsx, u32 m, u32 arg)
{
    const u32 rel = m - 0x1500u;
    const u32 attr = rel >> 4;
    const u32 word = (rel >> 2) & 3u;
    u32* const dst = &rsx->regs[(M_VTX_ATTR_4F >> 2) + attr * 4u];
    if (word < 3u) dst[word] = arg;
    if (word == 0u) dst[3] = RSX_DSP_F32_ONE_BITS;
}

static RSX_DSP_FORCEINLINE void vtx_const_fold_data2f(rsx_dispatch* rsx, u32 m, u32 arg)
{
    const u32 rel = m - 0x1880u;
    const u32 attr = rel >> 3;
    const u32 word = (rel >> 2) & 1u;
    u32* const dst = &rsx->regs[(M_VTX_ATTR_4F >> 2) + attr * 4u];
    dst[word] = arg;
    if (word == 0u) { dst[2] = 0u; dst[3] = RSX_DSP_F32_ONE_BITS; }
}

static RSX_DSP_FORCEINLINE void vtx_const_fold_data2s(rsx_dispatch* rsx, u32 m, u32 arg)
{
    const u32 attr = (m - 0x1900u) >> 2;
    u32* const dst = &rsx->regs[(M_VTX_ATTR_4F >> 2) + attr * 4u];
    vtx_fold_s16_pair_raw(dst, arg);
    dst[2] = 0u;
    dst[3] = RSX_DSP_F32_ONE_BITS;
}

static RSX_DSP_FORCEINLINE void vtx_const_fold_data4ub(rsx_dispatch* rsx, u32 m, u32 arg)
{
    const u32 attr = (m - 0x1940u) >> 2;
    u32* const dst = &rsx->regs[(M_VTX_ATTR_4F >> 2) + attr * 4u];
#ifdef RSX_DSP_NEON
    /* Low byte maps to dst[0]; ARM64 fdiv is IEEE correctly rounded, matching
     * the scalar /255.0f bit-for-bit across all 256 byte values. */
    const uint8x8_t bytes = vreinterpret_u8_u32(vdup_n_u32(arg));
    const uint16x8_t words = vmovl_u8(bytes);
    const uint32x4_t iv = vmovl_u16(vget_low_u16(words));
    const float32x4_t fv = vdivq_f32(vcvtq_f32_u32(iv), vdupq_n_f32(255.0f));
    vst1q_f32((float*)dst, fv);
#elif defined(RSX_DSP_SSE41)
    /* Bit-exact IEEE 754 division across all 4 lanes simultaneously; the low
     * byte of arg maps to dst[0] (explicit zero-extension + PMOVZXBD). */
    const __m128i iv = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)arg));
    const __m128 fv = _mm_div_ps(_mm_cvtepi32_ps(iv), _mm_set1_ps(255.0f));
    _mm_storeu_ps((float*)dst, fv);
#elif defined(RSX_DSP_SSE2)
    /* SSE2 zero-extend 4 bytes -> 4 dwords in two unpacks (no SSE4.1). */
    const __m128i bytes = _mm_cvtsi32_si128((int)arg);
    const __m128i words = _mm_unpacklo_epi8(bytes, _mm_setzero_si128());
    const __m128i iv = _mm_unpacklo_epi16(words, _mm_setzero_si128());
    const __m128 fv = _mm_div_ps(_mm_cvtepi32_ps(iv), _mm_set1_ps(255.0f));
    _mm_storeu_ps((float*)dst, fv);
#else
    for (u32 c = 0; c < 4; c++)
        dst[c] = vtx_f32_bits((float)((arg >> (8 * c)) & 0xFF) / 255.0f);
#endif
}

static RSX_DSP_FORCEINLINE void vtx_const_fold_data4s(rsx_dispatch* rsx, u32 m, u32 arg)
{
    const u32 rel = m - 0x1980u;
    const u32 attr = rel >> 3;
    const u32 word = (rel >> 2) & 1u;
    u32* const dst = &rsx->regs[(M_VTX_ATTR_4F >> 2) + attr * 4u];
    vtx_fold_s16_pair_raw(dst + word * 2u, arg);
}

static RSX_DSP_FORCEINLINE void vtx_const_fold_data1f(rsx_dispatch* rsx, u32 m, u32 arg)
{
    const u32 attr = (m - 0x1E40u) >> 2;
    u32* const dst = &rsx->regs[(M_VTX_ATTR_4F >> 2) + attr * 4u];
    dst[0] = arg;
    dst[1] = 0u;
    dst[2] = 0u;
    dst[3] = RSX_DSP_F32_ONE_BITS;
}

/* Cold RSX_CONST_LOG diagnostic: kept out of rsx_dispatch_method's hot path.
 * s_const_log_lo == -1 means disabled, -2 means "parse env on first upload". */
static int s_const_log_lo = -2, s_const_log_hi = 0, s_const_log_n = 0;
static RSX_DSP_COLD_NOINLINE void rsx_dispatch_const_log(u32 slot, u32 word, u32 arg, u32 method, u32 load_id)
{
    if (s_const_log_lo == -2) {
        const char* e = getenv("RSX_CONST_LOG");
        s_const_log_lo = -1;
        if (e) sscanf(e, "%d,%d", &s_const_log_lo, &s_const_log_hi);
    }
    if (s_const_log_lo >= 0 && (int)slot >= s_const_log_lo &&
        (int)slot <= s_const_log_hi && s_const_log_n < 400) {
        s_const_log_n++;
        fprintf(stderr, "[const-load] c[%u].%c = 0x%08X (method 0x%04X id=%u)\n", slot,
                "xyzw"[word & 3], arg, method, load_id);
    }
}

static RSX_DSP_COLD_NOINLINE void rsx_dispatch_log_oob(u32 method, u32 arg)
{
    static int n = 0;
    if (n < 8) {
        n++;
        fprintf(stderr, "[rsx-dispatch] method 0x%05X (arg 0x%08X) out of range -- dropped\n",
                method, arg);
    }
}

/* Callback/fold side of the dispatcher: anything past the plain register
 * stores. Outlined so the hot transfer-constant and plain-state entry paths
 * stay leaf and keep the argument in a GPR (the fold helpers otherwise pull
 * GCC's allocator into XMM for the whole function). */
static RSX_DSP_NOINLINE void rsx_dispatch_method_special(rsx_dispatch* rsx, u32 method, u32 arg)
{
    /* Draw/attribute state block: only the four execution methods in
     * 0x1800..0x183C do anything beyond the plain register store. Check that
     * window first: array/index batches and begin/end are the hot path. */
    if (method >= 0x1800u && method < 0x1840u) {
        /* Ordered by submission frequency: array/index batches are the
         * bulk of the draw stream, begin/end frames them, inline arrays
         * are rare immediate-mode batches. */
        if (method == M_VB_VERTEX_BATCH) {
            if (rsx->sink.draw_arrays)
                rsx->sink.draw_arrays(rsx->sink.user, rsx,
                                      arg & 0xFFFFFF, (arg >> 24) + 1);
            return;
        }
        if (method == M_VB_INDEX_BATCH) {
            if (rsx->sink.draw_index_array)
                rsx->sink.draw_index_array(rsx->sink.user, rsx,
                                           arg & 0xFFFFFF, (arg >> 24) + 1);
            return;
        }
        switch (method) {
        case M_VERTEX_BEGIN_END:
            if (arg) {
                rsx->in_begin_end = 1;
                rsx->current_primitive = arg;
                rsx->inline_len = 0;
                if (rsx->sink.begin)
                    rsx->sink.begin(rsx->sink.user, rsx, arg);
            } else {
                rsx->in_begin_end = 0;
                /* Hand an inline stream over BEFORE end: the sink reads end
                 * as "draw what you have", so a batch delivered after it
                 * would be drawn one primitive late, or not at all. */
                if (rsx->inline_len && rsx->sink.inline_array)
                    rsx->sink.inline_array(rsx->sink.user, rsx,
                                           rsx->inline_data, rsx->inline_len);
                rsx->inline_len = 0;
                if (rsx->sink.end)
                    rsx->sink.end(rsx->sink.user, rsx);
            }
            return;

        /* INLINE_ARRAY: store the words back in guest big-endian byte order. */
        case M_INLINE_ARRAY: {
            const u32 len = rsx->inline_len;
            if (RSX_DSP_LIKELY(len + 4u <= RSX_DSP_INLINE_MAX_BYTES)) {
                const u32 be = rsx_dsp_bswap32(arg);
                memcpy(rsx->inline_data + len, &be, 4);
                rsx->inline_len = len + 4u;
            } else if (len) {
                /* Truncating leaves a torn final vertex; drop the whole
                 * stream and count it instead of drawing something
                 * half-read. */
                rsx->inline_len = 0;
                rsx->inline_dropped++;
            }
            return;
        }

        default:
            break;
        }
        return;
    }
    if (method >= 0x1600u && method < 0x1880u)
        return;

    /* Remaining special write windows as a range tree. Everything else is a
     * plain register store (already recorded above). Each fold helper is
     * force-inlined for its exact window, so no variant-range checks remain. */
    if (method >= 0x1880u) {
        if (method < 0x1A00u) {
            if (method < 0x1900u)      vtx_const_fold_data2f(rsx, method, arg);
            else if (method < 0x1940u) vtx_const_fold_data2s(rsx, method, arg);
            else if (method < 0x1980u) vtx_const_fold_data4ub(rsx, method, arg);
            else                       vtx_const_fold_data4s(rsx, method, arg);
            return;
        }
        if (method < 0x1E00u) {
            if (method == M_CLEAR_BUFFERS && rsx->sink.clear)
                rsx->sink.clear(rsx->sink.user, rsx, arg);
            return;
        }
        if (method < 0x1E40u)
            return;
        if (method < 0x1E80u) {
            vtx_const_fold_data1f(rsx, method, arg);
            return;
        }
        if (method >= M_GCM_FLIP_HEAD_0) {
            switch (method) {
            case M_GCM_FLIP_HEAD_0:
            case M_GCM_FLIP_HEAD_1:
            case M_GCM_DRIVER_FLIP:
                if (rsx->sink.flip)
                    rsx->sink.flip(rsx->sink.user, rsx, arg);
                break;
            default:
                break;
            }
        }
        return;
    }
    if (method >= 0x1500u) {
        /* 0x1500..0x15FC (0x1600.. already handled above). */
        vtx_const_fold_data3f(rsx, method, arg);
        return;
    }
    if (method >= M_VP_UPLOAD_INST) {
        /* Transform program upload window: word goes to instruction slot
         * VP_UPLOAD_FROM_ID; the load pointer advances after every completed
         * vec4 (hardware auto-increment, confirmed against the RPCS3 oracle). */
        if (method < M_VP_UPLOAD_INST + 32u * 4u) {
            const u32 lane = ((method - M_VP_UPLOAD_INST) >> 2) & 3;
            u32* load = &rsx->regs[M_VP_UPLOAD_FROM_ID >> 2];
            const u32 pos = *load * 4 + lane;
            if (RSX_DSP_LIKELY(pos < RSX_DSP_VP_WORDS))
                rsx->vp[pos] = arg;
            if (lane == 3)
                (*load)++;
        }
        return;
    }
    if (method < 0x0B00u)
        vtx_const_fold_scaled4s(rsx, method, arg);
}

void rsx_dispatch_method(rsx_dispatch* rsx, u32 method, u32 arg)
{
    method &= 0xFFFFC;
    const u32 idx = method >> 2;
    /* regs[] covers methods 0..0xFFFC (subchannel bits included). A larger
     * value is not a method -- and indexing with it wrote past regs[] into
     * vp[] and constants[]: Tornado Outbreak's c[461] held two copies of a
     * "load constant 461" command header, i.e. FIFO words stored as shader
     * constants. Drop it, and say what it was. */
    if (RSX_DSP_UNLIKELY(idx >= RSX_DSP_NUM_REGS)) {
        rsx_dispatch_log_oob(method, arg);
        return;
    }
    rsx->seen[idx]++;
    rsx->regs[idx] = arg;

    /* Transform constant upload window (hot: the bulk of submitted methods):
     * word i of the burst writes constants[VP_UPLOAD_CONST_ID + i/4][i%4];
     * the load pointer does NOT advance. */
    if (RSX_DSP_LIKELY((method - M_VP_UPLOAD_CONST) < 32u * 4u)) {
        const u32 word = (method - M_VP_UPLOAD_CONST) >> 2;
        const u32 load_id = rsx->regs[M_VP_UPLOAD_CONST_ID >> 2];
        const u32 slot = load_id + (word >> 2);
        if (RSX_DSP_LIKELY(slot < RSX_DSP_NUM_CONSTANTS))
            rsx->constants[slot][word & 3] = arg;
        if (RSX_DSP_UNLIKELY(s_const_log_lo != -1))
            rsx_dispatch_const_log(slot, word, arg, method, load_id);
        return;
    }

    /* Plain low state writes (surface, alpha/blend/depth/stencil, shader
     * state, viewport) need no folding; skip the execution switch entirely. */
    if (method < 0x0A80u)
        return;

    /* Fragment/vertex texture blocks and constant vertex-attribute 4F slots
     * are plain register writes: no folding and no execution callbacks. */
    if (RSX_DSP_LIKELY((method - 0x1A00u) < 0x300u))
        return;

    rsx_dispatch_method_special(rsx, method, arg);
}

/* ---- getters ----------------------------------------------------------- */

u32 rsx_dsp_clear_color(const rsx_dispatch* rsx)
{
    return rsx_dsp_reg(rsx, M_CLEAR_COLOR_VALUE);
}

u32 rsx_dsp_clear_zstencil(const rsx_dispatch* rsx)
{
    return rsx_dsp_reg(rsx, M_CLEAR_DEPTH_VALUE);
}

void rsx_dsp_get_surface(const rsx_dispatch* rsx, rsx_dsp_surface* out)
{
    const u32 fmt = rsx_dsp_reg(rsx, M_RT_FORMAT);
    out->color_format = fmt & 0x1F;
    out->depth_format = (fmt >> 5) & 7;
    out->raster_type  = (fmt >> 8) & 0xF;

    const u32 h = rsx_dsp_reg(rsx, M_RT_HORIZ);
    const u32 v = rsx_dsp_reg(rsx, M_RT_VERT);
    out->clip_x = h & 0xFFFF;
    out->clip_w = h >> 16;
    out->clip_y = v & 0xFFFF;
    out->clip_h = v >> 16;

    out->color_offset[0] = rsx_dsp_reg(rsx, M_COLOR0_OFFSET);
    out->color_offset[1] = rsx_dsp_reg(rsx, M_COLOR1_OFFSET);
    out->color_offset[2] = rsx_dsp_reg(rsx, M_COLOR2_OFFSET);
    out->color_offset[3] = rsx_dsp_reg(rsx, M_COLOR3_OFFSET);
    out->color_pitch[0]  = rsx_dsp_reg(rsx, M_COLOR0_PITCH);
    out->color_pitch[1]  = rsx_dsp_reg(rsx, M_COLOR1_PITCH);
    out->color_pitch[2]  = rsx_dsp_reg(rsx, M_COLOR2_PITCH);
    out->color_pitch[3]  = rsx_dsp_reg(rsx, M_COLOR3_PITCH);
    out->color_location[0] = dma_to_location(rsx_dsp_reg(rsx, M_DMA_COLOR0));
    out->color_location[1] = dma_to_location(rsx_dsp_reg(rsx, M_DMA_COLOR1));
    out->color_location[2] = dma_to_location(rsx_dsp_reg(rsx, M_DMA_COLOR2));
    out->color_location[3] = dma_to_location(rsx_dsp_reg(rsx, M_DMA_COLOR3));
    out->color_target  = rsx_dsp_reg(rsx, M_RT_ENABLE);
    out->zeta_offset   = rsx_dsp_reg(rsx, M_ZETA_OFFSET);
    out->zeta_pitch    = rsx_dsp_reg(rsx, M_ZETA_PITCH);
    out->zeta_location = dma_to_location(rsx_dsp_reg(rsx, M_DMA_ZETA));
}

void rsx_dsp_get_viewport(const rsx_dispatch* rsx, rsx_dsp_viewport* out)
{
    const u32 h = rsx_dsp_reg(rsx, M_VIEWPORT_HORIZ);
    const u32 v = rsx_dsp_reg(rsx, M_VIEWPORT_VERT);
    out->x = h & 0xFFFF;
    out->w = h >> 16;
    out->y = v & 0xFFFF;
    out->h = v >> 16;
    /* Both 4-float blocks are contiguous register runs. */
    memcpy(out->translate, &rsx->regs[M_VIEWPORT_TRANSLATE >> 2], 16);
    memcpy(out->scale, &rsx->regs[M_VIEWPORT_SCALE >> 2], 16);
}

void rsx_dsp_get_vertex_attr(const rsx_dispatch* rsx, u32 index, rsx_dsp_vertex_attr* out)
{
    if (index >= RSX_DSP_NUM_VERTEX_ATTR) {
        memset(out, 0, sizeof(*out));
        return;
    }
    const u32 fmt = rsx->regs[(M_VTXFMT >> 2) + index];
    const u32 off = rsx->regs[(M_VTXBUF_OFFSET >> 2) + index];
    out->type      = fmt & 7;
    out->size      = (fmt >> 4) & 0xF;
    out->stride    = (fmt >> 8) & 0xFF;
    out->frequency = fmt >> 16;
    out->offset    = off & 0x7FFFFFFF;
    out->location  = off >> 31;
}

void rsx_dsp_get_texture(const rsx_dispatch* rsx, u32 unit, rsx_dsp_texture* out)
{
    if (unit >= RSX_DSP_NUM_TEXTURES) {
        memset(out, 0, sizeof(*out));
        return;
    }
    /* Each unit is an aligned 8-word register block; index it directly so the
     * getter does not re-mask a computed method address per field. */
    const u32* const r = &rsx->regs[(M_TEX_OFFSET >> 2) + unit * 8u];
    const u32 fmt  = r[1];
    out->offset    = r[0];
    out->location  = (fmt & 3) == 2 ? RSX_LOCATION_MAIN : RSX_LOCATION_LOCAL;
    out->cubemap   = (fmt >> 2) & 1;
    out->dimension = (fmt >> 4) & 0xF;
    out->format    = (fmt >> 8) & 0xFF;
    out->mipmaps   = fmt >> 16;
    out->wrap      = r[2];
    out->control0  = r[3];
    out->enabled   = out->control0 >> 31;
    out->remap     = r[4];
    out->filter    = r[5];
    const u32 rect = r[6];
    out->width     = rect >> 16;
    out->height    = rect & 0xFFFF;
    out->border_color = r[7];
    const u32 sz1  = rsx->regs[(M_TEX_SIZE1 >> 2) + unit];
    out->pitch     = sz1 & 0xFFFFF;
    out->depth     = sz1 >> 20;
}

void rsx_dsp_get_vertex_texture(const rsx_dispatch* rsx, u32 unit,
                                rsx_dsp_vertex_texture* out)
{
    if (unit >= RSX_DSP_NUM_VERTEX_TEXTURES) {
        memset(out, 0, sizeof(*out));
        return;
    }
    const u32* const r = &rsx->regs[(M_VERTEX_TEXTURE >> 2) + unit * 8u];
    const u32 fmt  = r[1];
    out->offset    = r[0];
    out->location  = (fmt & 3) == 2 ? RSX_LOCATION_MAIN : RSX_LOCATION_LOCAL;
    out->cubemap   = (fmt >> 2) & 1;
    out->dimension = (fmt >> 4) & 0xF;
    out->format    = (fmt >> 8) & 0xFF;
    out->mipmaps   = fmt >> 16;
    out->wrap      = r[2];
    out->control0  = r[3];
    out->enabled   = out->control0 >> 31;
    const u32 ctl3 = r[4];
    out->pitch     = ctl3 & 0xFFFFF;
    out->depth     = ctl3 >> 20;
    out->filter    = r[5];
    const u32 rect = r[6];
    out->width     = rect >> 16;
    out->height    = rect & 0xFFFF;
    out->border_color = r[7];
}

u32 rsx_dsp_vertex_data_base_offset(const rsx_dispatch* rsx)
{
    return rsx_dsp_reg(rsx, M_VERTEX_DATA_BASE);
}

u32 rsx_dsp_vertex_data_base_index(const rsx_dispatch* rsx)
{
    return rsx_dsp_reg(rsx, M_VB_ELEMENT_BASE);
}

u32 rsx_dsp_fragment_program(const rsx_dispatch* rsx, u32* location)
{
    const u32 v = rsx_dsp_reg(rsx, M_FP_ACTIVE_PROGRAM);
    if (location)
        *location = (v & 3) == 2 ? RSX_LOCATION_MAIN : RSX_LOCATION_LOCAL;
    return v & ~3u;
}

u32 rsx_dsp_shader_control(const rsx_dispatch* rsx)
{
    return rsx_dsp_reg(rsx, M_FP_CONTROL);
}

u32 rsx_dsp_vp_start(const rsx_dispatch* rsx)
{
    return rsx_dsp_reg(rsx, M_VP_START_FROM_ID);
}

int rsx_dsp_restart_index_enabled(const rsx_dispatch* rsx, int index_is_u32)
{
    if (!rsx_dsp_reg(rsx, M_RESTART_INDEX_ENABLE))
        return 0;
    /* RPCS3 oracle (rsx_methods.h restart_index_enabled()): a 16-bit index
     * buffer disables restart entirely if the configured sentinel doesn't
     * fit in 16 bits, rather than truncating it. */
    if (!index_is_u32 && rsx_dsp_reg(rsx, M_RESTART_INDEX) > 0xFFFFu)
        return 0;
    return 1;
}

u32 rsx_dsp_restart_index(const rsx_dispatch* rsx)
{
    return rsx_dsp_reg(rsx, M_RESTART_INDEX);
}

void rsx_dsp_vertex_default(const rsx_dispatch* rsx, u32 index, float out[4])
{
    if (index < RSX_DSP_NUM_VERTEX_ATTR) {
        const u32* const w = &rsx->regs[(M_VTX_ATTR_4F >> 2) + index * 4u];
        if (w[0] | w[1] | w[2] | w[3]) {
            memcpy(out, w, 16);
            return;
        }
    }
    out[0] = out[1] = out[2] = 0.0f;
    out[3] = 1.0f;
}

void rsx_dsp_get_index_array(const rsx_dispatch* rsx, rsx_dsp_index_array* out)
{
    out->offset   = rsx_dsp_reg(rsx, M_IDXBUF_OFFSET);
    const u32 fmt = rsx_dsp_reg(rsx, M_IDXBUF_FORMAT);
    out->location = fmt & 0xF;               /* location index directly     */
    out->is_u32   = ((fmt >> 4) & 0xFF) == 0; /* type 0 = u32, 1 = u16      */
}
