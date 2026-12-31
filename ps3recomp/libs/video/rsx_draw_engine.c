/*
 * ps3recomp - platform-neutral RSX draw engine (see rsx_draw_engine.h)
 *
 * The orchestration carried across from libs/video/rsx_live_draw.c, the
 * NV4097 -> D3D12 engine a title has shipped on. Line numbers in the comments
 * below are that file's, so the two can be read side by side; the file itself
 * is vendored and stays exactly as it is.
 *
 * What is deliberately left out, because it is not renderer behaviour a title
 * needs: the shader disk cache, movie mode and its compositor, the a010
 * probe, and every YZ_PERF_PROFILE block.
 */
#include "rsx_draw_engine.h"

#include "rsx_fp_decompiler.h"
#include "rsx_primitives.h"
#include "rsx_restart_cuts.h"
#include "rsx_vertex_formats.h"
#include "rsx_vp_decompiler.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX2__)
#include <immintrin.h>
#define RSX_DE_AVX2  1
#define RSX_DE_SSE41 1
#define RSX_DE_SSSE3 1
#define RSX_DE_SSE2  1
#elif (defined(_M_X64) || defined(__x86_64__)) && defined(__SSE4_1__)
#include <smmintrin.h>
#define RSX_DE_SSE41 1
#define RSX_DE_SSSE3 1
#define RSX_DE_SSE2  1
#elif (defined(_M_X64) || defined(__x86_64__)) && defined(__SSSE3__)
#include <tmmintrin.h>
#define RSX_DE_SSSE3 1
#define RSX_DE_SSE2  1
#elif (defined(_M_X64) || defined(__x86_64__)) && defined(__SSE2__)
#include <emmintrin.h>
#define RSX_DE_SSE2  1
#endif

#if defined(_M_ARM64) || (defined(__aarch64__) && \
    (defined(__ARM_NEON) || defined(__ARM_NEON__)))
#include <arm_neon.h>
#define RSX_DE_NEON 1
static inline uint32x4_t rsx_de_neon_u32x4(u32 a, u32 b, u32 c, u32 d)
{
    uint32x4_t v = vdupq_n_u32(a);
    v = vsetq_lane_u32(b, v, 1);
    v = vsetq_lane_u32(c, v, 2);
    v = vsetq_lane_u32(d, v, 3);
    return v;
}

static inline uint32x4_t rsx_de_neon_tbl2_u32(
    uint32x4_t a, uint32x4_t b, const u8 idx[16])
{
    uint8x16x2_t table;
    table.val[0] = vreinterpretq_u8_u32(a);
    table.val[1] = vreinterpretq_u8_u32(b);
    return vreinterpretq_u32_u8(
        vqtbl2q_u8(table, vld1q_u8(idx)));
}
#endif

#if defined(__GNUC__) || defined(__clang__)
#define RSX_DE_LIKELY(x)   __builtin_expect(!!(x), 1)
#define RSX_DE_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define RSX_DE_NOINLINE    __attribute__((noinline))
#else
#define RSX_DE_LIKELY(x)   (x)
#define RSX_DE_UNLIKELY(x) (x)
#define RSX_DE_NOINLINE
#endif

static inline u32 rsx_de_rd_be32(const u8* p)
{
    u32 w;
    memcpy(&w, p, 4);
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_bswap32(w);
#elif defined(_MSC_VER)
    return _byteswap_ulong(w);
#else
    return ((w >> 24) & 0xFFu) | ((w >> 8) & 0xFF00u) |
           ((w << 8) & 0xFF0000u) | ((w << 24) & 0xFF000000u);
#endif
}

static inline u16 rsx_de_rd_be16(const u8* p)
{
    u16 w;
    memcpy(&w, p, 2);
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_bswap16(w);
#elif defined(_MSC_VER)
    return _byteswap_ushort(w);
#else
    return (u16)((w >> 8) | (w << 8));
#endif
}

/* Expand a contiguous big-endian index run into compact draw references.
 * The AVX2 path byte-swaps and interleaves eight references (32-byte load)
 * per iteration, the SSSE3/NEON paths do four, and the scalar tail is the
 * exact portable fallback.  Reference order is always 0..count-1. */
static inline void eng_expand_refs_u32(const u8* p, rsx_vertex_ref* dst,
                                       u32 count, u32 base_index)
{
    u32 i = 0;
#ifdef RSX_DE_AVX2
    {
        const __m256i bs = _mm256_setr_epi8(
            3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12,
            3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
        const __m256i base = _mm256_set1_epi32((int)base_index);
        for (; i + 8u <= count; i += 8u) {
            const __m256i v = _mm256_shuffle_epi8(
                _mm256_loadu_si256(
                    (const __m256i*)(const void*)(p + (size_t)i * 4u)),
                bs);
            const __m256i lo = _mm256_unpacklo_epi32(v, base);
            const __m256i hi = _mm256_unpackhi_epi32(v, base);
            _mm256_storeu_si256((__m256i*)(void*)(dst + i),
                                _mm256_permute2x128_si256(lo, hi, 0x20));
            _mm256_storeu_si256((__m256i*)(void*)(dst + i + 4u),
                                _mm256_permute2x128_si256(lo, hi, 0x31));
        }
    }
#elif defined(RSX_DE_NEON)
    {
        const uint32x4_t base = vdupq_n_u32(base_index);
        for (; i + 4u <= count; i += 4u) {
            const uint8x16_t raw = vld1q_u8(p + (size_t)i * 4u);
            const uint32x4_t v = vreinterpretq_u32_u8(vrev32q_u8(raw));
            vst1q_u32((u32*)(void*)(dst + i), vzip1q_u32(v, base));
            vst1q_u32((u32*)(void*)(dst + i + 2u), vzip2q_u32(v, base));
        }
    }
#endif
#ifdef RSX_DE_SSSE3
    {
        const __m128i bs = _mm_setr_epi8(
            3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
        const __m128i base = _mm_set1_epi32((int)base_index);
        for (; i + 4u <= count; i += 4u) {
            const __m128i v = _mm_shuffle_epi8(
                _mm_loadu_si128((const __m128i*)(const void*)(p + (size_t)i * 4u)),
                bs);
            _mm_storeu_si128((__m128i*)(void*)(dst + i),
                             _mm_unpacklo_epi32(v, base));
            _mm_storeu_si128((__m128i*)(void*)(dst + i + 2u),
                             _mm_unpackhi_epi32(v, base));
        }
    }
#elif defined(RSX_DE_SSE2)
    {
        const __m128i base = _mm_set1_epi32((int)base_index);
        for (; i + 4u <= count; i += 4u) {
            __m128i v = _mm_loadu_si128(
                (const __m128i*)(const void*)(p + (size_t)i * 4u));
            v = _mm_or_si128(_mm_slli_epi16(v, 8), _mm_srli_epi16(v, 8));
            v = _mm_shufflelo_epi16(v, _MM_SHUFFLE(2, 3, 0, 1));
            v = _mm_shufflehi_epi16(v, _MM_SHUFFLE(2, 3, 0, 1));
            _mm_storeu_si128((__m128i*)(void*)(dst + i),
                             _mm_unpacklo_epi32(v, base));
            _mm_storeu_si128((__m128i*)(void*)(dst + i + 2u),
                             _mm_unpackhi_epi32(v, base));
        }
    }
#endif
    for (; i < count; i++) {
        dst[i].vertex_id = rsx_de_rd_be32(p + (size_t)i * 4u);
        dst[i].base_index = base_index;
    }
}

static inline void eng_expand_refs_u16(const u8* p, rsx_vertex_ref* dst,
                                       u32 count, u32 base_index)
{
    u32 i = 0;
#ifdef RSX_DE_AVX2
    {
        const __m128i bs16 = _mm_setr_epi8(
            1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14);
        const __m256i base = _mm256_set1_epi32((int)base_index);
        for (; i + 8u <= count; i += 8u) {
            const __m128i raw = _mm_loadu_si128(
                (const __m128i*)(const void*)(p + (size_t)i * 2u));
            const __m256i v = _mm256_cvtepu16_epi32(
                _mm_shuffle_epi8(raw, bs16));
            const __m256i lo = _mm256_unpacklo_epi32(v, base);
            const __m256i hi = _mm256_unpackhi_epi32(v, base);
            _mm256_storeu_si256((__m256i*)(void*)(dst + i),
                                _mm256_permute2x128_si256(lo, hi, 0x20));
            _mm256_storeu_si256((__m256i*)(void*)(dst + i + 4u),
                                _mm256_permute2x128_si256(lo, hi, 0x31));
        }
    }
#elif defined(RSX_DE_NEON)
    {
        const uint32x4_t base = vdupq_n_u32(base_index);
        for (; i + 4u <= count; i += 4u) {
            const uint8x8_t raw = vld1_u8(p + (size_t)i * 2u);
            const uint16x4_t h = vreinterpret_u16_u8(vrev16_u8(raw));
            const uint32x4_t v = vmovl_u16(h);
            vst1q_u32((u32*)(void*)(dst + i), vzip1q_u32(v, base));
            vst1q_u32((u32*)(void*)(dst + i + 2u), vzip2q_u32(v, base));
        }
    }
#endif
#ifdef RSX_DE_SSSE3
    {
        const __m128i bs = _mm_setr_epi8(
            1, 0, -1, -1,  3, 2, -1, -1,  5, 4, -1, -1,  7, 6, -1, -1);
        const __m128i base = _mm_set1_epi32((int)base_index);
        for (; i + 4u <= count; i += 4u) {
            const __m128i raw = _mm_loadl_epi64(
                (const __m128i*)(const void*)(p + (size_t)i * 2u));
            const __m128i v = _mm_shuffle_epi8(raw, bs);
            _mm_storeu_si128((__m128i*)(void*)(dst + i),
                             _mm_unpacklo_epi32(v, base));
            _mm_storeu_si128((__m128i*)(void*)(dst + i + 2u),
                             _mm_unpackhi_epi32(v, base));
        }
    }
#elif defined(RSX_DE_SSE2)
    {
        const __m128i base = _mm_set1_epi32((int)base_index);
        const __m128i zero = _mm_setzero_si128();
        for (; i + 4u <= count; i += 4u) {
            const __m128i raw = _mm_loadl_epi64(
                (const __m128i*)(const void*)(p + (size_t)i * 2u));
            __m128i v = _mm_unpacklo_epi16(raw, zero);
            v = _mm_or_si128(_mm_slli_epi16(v, 8), _mm_srli_epi16(v, 8));
            _mm_storeu_si128((__m128i*)(void*)(dst + i),
                             _mm_unpacklo_epi32(v, base));
            _mm_storeu_si128((__m128i*)(void*)(dst + i + 2u),
                             _mm_unpackhi_epi32(v, base));
        }
    }
#endif
    for (; i < count; i++) {
        dst[i].vertex_id = (u32)rsx_de_rd_be16(p + (size_t)i * 2u);
        dst[i].base_index = base_index;
    }
}

/* Guest memory and the RSX offset resolvers, declared the way every backend
 * that reads guest data declares them (rsx_vertex_fetch.h). */
extern u8* vm_base;
u32 cellGcmResolveLocated(int local, u32 offset);
/* Non-zero only when the offset's page is in the IO table, so a caller can
 * tell IO-mapped main memory from "assume VRAM". */
u32 cellGcmResolveIO(u32 offset);
/* The guest VM's OOB guard: the size a host backed, or 0 for "the whole 32-bit
 * space is backed and no check is needed" (runtime/memory/vm.h). */
extern u32 ppu_vm_size;

/* ------------------------------------------------------------------------- */

#define ENG_MAX_SURFACES   64
#define ENG_MAX_ZDEPTHS    64
#define ENG_MAX_TEXTURES   RSX_DRAW_ENGINE_TEXTURE_CACHE
#define ENG_MAX_VTEXTURES  64
#define ENG_MAX_PIPELINES  8192
#define ENG_PIPE_HASH_CAP  16384u
#define ENG_TEX_HASH_CAP   2048u
#define ENG_MAX_BATCHES    256
#define ENG_VERT_STRIDE    (RSX_DSP_NUM_VERTEX_ATTR * 16u)
#define ENG_INVALID        0xFFFFFFFFu
/* Guest textures larger than this are a misdecoded register, not an image;
 * rsx_live_draw.c rejects the same 4096 bound (2033). */
#define ENG_MAX_TEX_DIM    4096u
/* A surface declaration beyond this is a guest pointer read as clip
 * dimensions. rsx_live_draw.c's surface-guard (2625) preserves the existing
 * target rather than destroying a live one. */
#define ENG_MAX_SURFACE_DIM 8192u

#define ENG_VP_CB_BYTES    ((RSX_DSP_NUM_CONSTANTS + 2) * 16u)
#define ENG_FP_MAX_BYTES   0x10000u

#define M_ALPHA_TEST_ENABLE   0x0304
#define M_ALPHA_FUNC          0x0308
#define M_ALPHA_REF           0x030C
#define M_BLEND_ENABLE        0x0310
#define M_BLEND_SFACTOR       0x0314
#define M_BLEND_DFACTOR       0x0318
#define M_BLEND_EQUATION      0x0320
#define M_COLOR_MASK          0x0324
#define M_STENCIL_TEST_ENABLE 0x0328
#define M_STENCIL_MASK        0x032C
#define M_STENCIL_FUNC        0x0330
#define M_STENCIL_FUNC_REF    0x0334
#define M_STENCIL_FUNC_MASK   0x0338
#define M_STENCIL_OP_FAIL     0x033C
#define M_STENCIL_OP_ZFAIL    0x0340
#define M_STENCIL_OP_ZPASS    0x0344
#define M_TWO_SIDED_STENCIL   0x0348
#define M_BACK_STENCIL_FUNC   0x0350
#define M_BACK_STENCIL_OP_FAIL  0x035C
#define M_BACK_STENCIL_OP_ZFAIL 0x0360
#define M_BACK_STENCIL_OP_ZPASS 0x0364
#define M_SCISSOR_HORIZONTAL  0x08C0
#define M_SCISSOR_VERTICAL    0x08C4
#define M_DEPTH_FUNC          0x0A6C
#define M_DEPTH_WRITE         0x0A70
#define M_DEPTH_TEST_ENABLE   0x0A74
#define M_ZSTENCIL_CLEAR      0x1D8C
#define M_RT_FORMAT           0x0208
#define M_VERTEX_TEXTURE      0x0900
#define M_TEX_OFFSET          0x1A00

/* ---- module state -------------------------------------------------------- */

typedef struct {
    u32 location, offset;
    u32 w, h;
    rsx_be_format fmt;
    u32 handle;
} eng_surface;

typedef struct {
    u32 location, offset;
    u32 w, h;
    u32 handle;
    u32 snapshot;          /* sampleable copy, or 0                        */
    int cleared;
    int had_write;
    int snapshot_valid;
} eng_zdepth;

typedef struct {
    u32 location, offset, format, width, height, pitch, remap, cubemap;
    u32 handle;
    u64 content_hash;
    u32 last_hash_frame;
    u64 last_use_serial;
} eng_texture;

typedef struct { u64 key; u32 handle; u8 fixed; } eng_pipeline;

typedef struct { u32 first, count; } eng_batch;

typedef struct {
    u32 location, offset, pitch, width, height;
    int valid;
} eng_display_buffer;

static struct {
    const rsx_draw_backend* be;
    int ready;
    int default_on;
    u32 width, height;

    rsx_dispatch rsx;

    eng_surface surfaces[ENG_MAX_SURFACES];
    u32 n_surfaces;
    eng_zdepth zdepths[ENG_MAX_ZDEPTHS];
    u32 n_zdepths;
    eng_texture textures[ENG_MAX_TEXTURES];
    u32 n_textures;
    u16 tex_hash_slots[ENG_TEX_HASH_CAP];   /* 0 = empty, else texture index + 1 */
    eng_pipeline pipelines[ENG_MAX_PIPELINES];
    u32 n_pipelines;
    u16 pipe_hash_slots[ENG_PIPE_HASH_CAP]; /* 0 = empty, else pipeline index + 1 */
    eng_display_buffer display_buffers[8];

    u32 frames;
    u64 texture_use_serial;
    u32 guest_draws;
    u32 last_guest_draws;
    u32 last_present_surface;
    u32 last_flip_buffer;

    /* staging: decoded texture levels, the constant blocks, the index list */
    u8* tex_staging;
    u32 tex_staging_cap;
    u8* vp_cb;
    u8* fp_cb;
    u32 fp_cb_cap;
    u32* indices;
    u32 index_cap;

    rsx_fp_constant_block fp_constants;
} g;

/* The decompilers' HLSL. The VP decompiler builds bodies up to 192 KB. */
static char s_vs_hlsl[256 * 1024];
static char s_ps_hlsl[256 * 1024];

/* The draw accumulator: one BEGIN_END group's batches, references and cuts. */
static struct {
    eng_batch arr[ENG_MAX_BATCHES];
    u32 n_arr;
    eng_batch idx[ENG_MAX_BATCHES];
    u32 n_idx;
    u32 n_packets;

    rsx_vertex_ref* refs;
    u32 n_refs, cap_refs, n_source_refs;
    int refs_remapped;
    rsx_vertex_remap ref_remap;

    u32* cuts;
    u32 n_cuts, cap_cuts;

    u8* verts;
    u64 verts_cap;
    u32 n_verts;

    rsx_vertex_layout_plan layout;
    rsx_vertex_fetch_plan fetch_plan;
    int fetch_ok;

    /* INLINE_ARRAY stream for this group, when the vertices came down the
     * FIFO rather than from a vertex array. */
    const u8* inl;
    u32 inl_bytes;
} dc;

/* ---- guest memory -------------------------------------------------------- */

/* rsx_dsp_* locations are RSX_LOCATION_LOCAL = 0 / _MAIN = 1;
 * cellGcmResolveLocated's argument is the opposite sense (1 = local), and
 * getting that backwards resolves every VRAM object through the IO table. */
static rsx_vertex_guest_ptr_fn s_guest_reader;
static void* s_guest_user;

void rsx_draw_engine_set_guest_memory(rsx_vertex_guest_ptr_fn reader, void* user)
{
    s_guest_reader = reader;
    s_guest_user = user;
}

static const u8* eng_guest_ptr(void* user, u32 location, u32 offset,
                               u32 min_bytes)
{
    (void)user;
    if (!min_bytes || min_bytes > (256u << 20)) return NULL;
    if (s_guest_reader) return s_guest_reader(s_guest_user, location, offset, min_bytes);
    if (!vm_base) return NULL;
    const u32 ea = cellGcmResolveLocated(location == RSX_LOCATION_LOCAL, offset);
    if (!ea) return NULL;
    if (ppu_vm_size && (u64)ea + min_bytes > ppu_vm_size) return NULL;
    return vm_base + ea;
}

static inline u64 eng_fnv1a_byte(u64 hash, u8 b)
{
    return (hash ^ (u64)b) * 1099511628211ull;
}

static inline u64 eng_fnv1a_u32_le(u64 hash, u32 v)
{
    hash = (hash ^ (u64)(v & 0xFFu)) * 1099511628211ull;
    hash = (hash ^ (u64)((v >> 8) & 0xFFu)) * 1099511628211ull;
    hash = (hash ^ (u64)((v >> 16) & 0xFFu)) * 1099511628211ull;
    hash = (hash ^ (u64)(v >> 24)) * 1099511628211ull;
    return hash;
}

static inline u64 eng_fnv1a_u32_native(u64 hash, u32 v)
{
#if (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__) || \
    defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    return eng_fnv1a_u32_le(hash, v);
#else
    const u8* p = (const u8*)&v;
    for (u32 i = 0; i < 4; i++)
        hash = eng_fnv1a_byte(hash, p[i]);
    return hash;
#endif
}

/* Word-at-a-time mutation/hash over an arbitrary byte span. Used for the
 * vertex program bytes in the pipeline key: 64-bit chunks cut the per-draw
 * hashing work by 8x over the byte FNV chain (the identity is internal). */
static u64 eng_hash_bytes(const void* data, u32 n, u64 hash)
{
    const u8* p = (const u8*)data;
    u32 i = 0;
    for (; i + 8u <= n; i += 8u) {
        u64 w;
        memcpy(&w, p + i, sizeof(w));
        hash = (hash ^ w) * 1099511628211ull;
    }
    for (; i < n; i++)
        hash = eng_fnv1a_byte(hash, p[i]);
    return hash;
}

static inline u32 eng_tex_key_hash(u32 location, u32 offset, u32 fmt,
                                   u32 w, u32 h, u32 pitch, u32 remap, u32 cube)
{
    u64 k = ((u64)offset << 1) ^ (u64)location;
    k ^= ((u64)fmt << 32) | ((u64)w << 16) | h;
    k *= 0x9e3779b97f4a7c15ull;
    k ^= ((u64)pitch << 17) ^ ((u64)remap << 1) ^ cube;
    k *= 0xbf58476d1ce4e5b9ull;
    return (u32)(k >> 32) & (ENG_TEX_HASH_CAP - 1u);
}

static void eng_tex_hash_remove(u32 slot_idx)
{
    const eng_texture* e = &g.textures[slot_idx];
    const u32 mask = ENG_TEX_HASH_CAP - 1u;
    const u32 target = (u32)(slot_idx + 1u);
    u32 pos = eng_tex_key_hash(e->location, e->offset, e->format,
                               e->width, e->height, e->pitch, e->remap, e->cubemap);
    for (u32 probe = 0; probe < ENG_TEX_HASH_CAP; probe++) {
        if (g.tex_hash_slots[pos] == 0u) return;
        if (g.tex_hash_slots[pos] == target) {
            /* Backward-shift deletion: zero tombstones. */
            u32 hole = pos;
            for (;;) {
                pos = (pos + 1u) & mask;
                const u16 val = g.tex_hash_slots[pos];
                if (val == 0u) {
                    g.tex_hash_slots[hole] = 0u;
                    return;
                }
                const eng_texture* t = &g.textures[val - 1u];
                const u32 home = eng_tex_key_hash(t->location, t->offset, t->format,
                                                  t->width, t->height, t->pitch,
                                                  t->remap, t->cubemap);
                const u32 dist_pos = (pos - home) & mask;
                const u32 dist_hole = (hole - home) & mask;
                if (dist_hole < dist_pos) {
                    g.tex_hash_slots[hole] = val;
                    hole = pos;
                }
            }
        }
        pos = (pos + 1u) & mask;
    }
}

static void eng_tex_hash_insert(u32 slot_idx)
{
    const eng_texture* e = &g.textures[slot_idx];
    const u32 mask = ENG_TEX_HASH_CAP - 1u;
    u32 pos = eng_tex_key_hash(e->location, e->offset, e->format,
                               e->width, e->height, e->pitch, e->remap, e->cubemap);
    while (g.tex_hash_slots[pos] != 0u)
        pos = (pos + 1u) & mask;
    g.tex_hash_slots[pos] = (u16)(slot_idx + 1u);
}

static inline u32 eng_pipe_hash_idx(u64 key)
{
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdull;
    return (u32)(key >> 32) & (ENG_PIPE_HASH_CAP - 1u);
}

/* ---- render state -------------------------------------------------------- */

void rsx_draw_engine_decode_render_state(const rsx_dispatch* rsx,
                                         rsx_be_render_state* rs)
{
    /* Every field below is assigned; the old zero-fill only cleared padding. */
    rs->alpha_test_enable = rsx_dsp_reg(rsx, M_ALPHA_TEST_ENABLE) & 1;
    rs->alpha_func   = rsx_dsp_reg(rsx, M_ALPHA_FUNC);
    rs->alpha_ref_raw = rsx_dsp_reg(rsx, M_ALPHA_REF);
    const u32 color_format = rsx_dsp_reg(rsx, M_RT_FORMAT) & 0x1Fu;
    rs->alpha_ref_format = color_format;
    rs->rt_fp16 = color_format == RSX_SURFACE_FMT_F_W16Z16Y16X16;
    rs->blend_enable = rsx_dsp_reg(rsx, M_BLEND_ENABLE) & 1;
    const u32 sfac = rsx_dsp_reg(rsx, M_BLEND_SFACTOR);
    const u32 dfac = rsx_dsp_reg(rsx, M_BLEND_DFACTOR);
    const u32 eq   = rsx_dsp_reg(rsx, M_BLEND_EQUATION);
    rs->sf_rgb = sfac & 0xFFFF; rs->sf_a = sfac >> 16;
    rs->df_rgb = dfac & 0xFFFF; rs->df_a = dfac >> 16;
    rs->eq_rgb = eq & 0xFFFF;   rs->eq_a = eq >> 16;
    rs->depth_test  = rsx_dsp_reg(rsx, M_DEPTH_TEST_ENABLE) & 1;
    rs->depth_write = rsx_dsp_reg(rsx, M_DEPTH_WRITE) & 1;
    rs->depth_func  = rsx_dsp_reg(rsx, M_DEPTH_FUNC);
    rs->cull_enable = rsx_dsp_reg(rsx, 0x183C) & 1;
    rs->cull_face   = rsx_dsp_reg(rsx, 0x1830);
    rs->front_face  = rsx_dsp_reg(rsx, 0x1834);
    /* The RAW register: a game-written 0 is a real "write no colour channel"
     * (a depth-prime pass), and rsx_dispatch_init seeds the nv40 reset value
     * so never-written reads as all-on. */
    rs->color_mask  = rsx_dsp_reg(rsx, M_COLOR_MASK);
    rs->stencil_enable    = rsx_dsp_reg(rsx, M_STENCIL_TEST_ENABLE) & 1;
    rs->stencil_two_sided = rsx_dsp_reg(rsx, M_TWO_SIDED_STENCIL) & 1;
    rs->s_func       = rsx_dsp_reg(rsx, M_STENCIL_FUNC);
    rs->s_func_mask  = rsx_dsp_reg(rsx, M_STENCIL_FUNC_MASK) & 0xFF;
    rs->s_write_mask = rsx_dsp_reg(rsx, M_STENCIL_MASK) & 0xFF;
    rs->s_fail       = rsx_dsp_reg(rsx, M_STENCIL_OP_FAIL);
    rs->s_zfail      = rsx_dsp_reg(rsx, M_STENCIL_OP_ZFAIL);
    rs->s_zpass      = rsx_dsp_reg(rsx, M_STENCIL_OP_ZPASS);
    rs->bs_func      = rsx_dsp_reg(rsx, M_BACK_STENCIL_FUNC);
    rs->bs_fail      = rsx_dsp_reg(rsx, M_BACK_STENCIL_OP_FAIL);
    rs->bs_zfail     = rsx_dsp_reg(rsx, M_BACK_STENCIL_OP_ZFAIL);
    rs->bs_zpass     = rsx_dsp_reg(rsx, M_BACK_STENCIL_OP_ZPASS);
}

u64 rsx_draw_engine_hash_render_state(const rsx_be_render_state* rs, u64 hash)
{
#define ENG_HASH_FIELD(name) hash = eng_fnv1a_u32_native(hash, (u32)rs->name)
    /* The alpha REFERENCE is deliberately absent: it lives in the fragment
     * constant block, so a title animating a fade must not compile a new
     * pipeline per frame. Enable and compare mode still select a variant.
     * Every field is listed by name so struct padding can never be identity
     * (rsx_live_draw.c:3151-3185). */
    ENG_HASH_FIELD(alpha_test_enable);
    ENG_HASH_FIELD(alpha_func);
    ENG_HASH_FIELD(blend_enable);
    ENG_HASH_FIELD(sf_rgb);
    ENG_HASH_FIELD(df_rgb);
    ENG_HASH_FIELD(sf_a);
    ENG_HASH_FIELD(df_a);
    ENG_HASH_FIELD(eq_rgb);
    ENG_HASH_FIELD(eq_a);
    ENG_HASH_FIELD(depth_test);
    ENG_HASH_FIELD(depth_write);
    ENG_HASH_FIELD(depth_func);
    ENG_HASH_FIELD(cull_enable);
    ENG_HASH_FIELD(cull_face);
    ENG_HASH_FIELD(front_face);
    ENG_HASH_FIELD(color_mask);
    ENG_HASH_FIELD(rt_fp16);
    ENG_HASH_FIELD(stencil_enable);
    ENG_HASH_FIELD(stencil_two_sided);
    ENG_HASH_FIELD(s_func);
    ENG_HASH_FIELD(s_func_mask);
    ENG_HASH_FIELD(s_write_mask);
    ENG_HASH_FIELD(s_fail);
    ENG_HASH_FIELD(s_zfail);
    ENG_HASH_FIELD(s_zpass);
    ENG_HASH_FIELD(bs_func);
    ENG_HASH_FIELD(bs_fail);
    ENG_HASH_FIELD(bs_zfail);
    ENG_HASH_FIELD(bs_zpass);
#undef ENG_HASH_FIELD
    return hash;
}

/* ---- topology expansion -------------------------------------------------- */

/* Every expansion is bounded by the restart cuts, so a strip that the guest
 * broke with the sentinel index gets no connecting triangle across the break.
 * Missing that decode is what upstream's aa7fb63 records as "the exploded
 * spiky mesh that occluded the scene". */
u32 rsx_draw_engine_topology_index_count(u32 primitive, u32 source_refs,
                                         const u32* cuts, u32 cut_count)
{
    const u32 segments = cut_count + 1;
    switch (primitive) {
    case RSX_PRIMITIVE_TRIANGLES:
        return source_refs - source_refs % 3u;
    case RSX_PRIMITIVE_TRIANGLE_STRIP:
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_POLYGON: {
        if (!cut_count)
            return source_refs >= 3u ? (source_refs - 2u) * 3u : 0u;
        u32 total = 0, begin = 0;
        for (u32 s = 0; s < segments; s++) {
            const u32 end = s < cut_count ? cuts[s] : source_refs;
            const u32 count = end > begin ? end - begin : 0;
            begin = end;
            if (count >= 3) total += (count - 2) * 3;
        }
        return total;
    }
    case RSX_PRIMITIVE_QUAD_STRIP: {
        /* Two vertices per quad after the first pair, so a segment of n
         * carries (n - 2) / 2 quads and an odd trailing vertex is dropped. */
        if (!cut_count)
            return source_refs >= 4u
                ? ((source_refs - 2u) / 2u) * 6u : 0u;
        u32 total = 0, begin = 0;
        for (u32 s = 0; s < segments; s++) {
            const u32 end = s < cut_count ? cuts[s] : source_refs;
            const u32 count = end > begin ? end - begin : 0;
            begin = end;
            if (count >= 4) total += ((count - 2u) / 2u) * 6u;
        }
        return total;
    }
    case RSX_PRIMITIVE_QUADS:
        return (source_refs / 4u) * 6u;
    default:
        return 0;
    }
}

static RSX_DE_NOINLINE void eng_write_strip_indices(
    u32 source_refs, const u32* cuts, u32 cut_count,
    const u32* occurrence_to_unique, u32* indices)
{
    u32 write = 0;
    const u32 segments = cut_count + 1u;
        u32 begin = 0;
        for (u32 s = 0; s < segments; s++) {
            const u32 end = s < cut_count ? cuts[s] : source_refs;
            const u32 count = end > begin ? end - begin : 0;
            if (count < 3) { begin = end; continue; }
            const u32 tris = count - 2u;
            u32 i = 0;
            /* Odd triangles swap their first two vertices, so the whole strip
             * keeps one winding. Emit 8 triangles (24 indices) per SIMD iteration
             * with hoisted vectors to eliminate per-triangle branches. */
            if (!occurrence_to_unique) {
#ifdef RSX_DE_AVX2
                __m256i v0 = _mm256_add_epi32(_mm256_set1_epi32((int)begin),
                                              _mm256_setr_epi32(0, 1, 2, 2, 1, 3, 2, 3));
                __m256i v1 = _mm256_add_epi32(_mm256_set1_epi32((int)begin),
                                              _mm256_setr_epi32(4, 4, 3, 5, 4, 5, 6, 6));
                __m256i v2 = _mm256_add_epi32(_mm256_set1_epi32((int)begin),
                                              _mm256_setr_epi32(5, 7, 6, 7, 8, 8, 7, 9));
                const __m256i step8 = _mm256_set1_epi32(8);
                for (; i + 8u <= tris; i += 8u) {
                    u32* out = indices + write;
                    _mm256_storeu_si256((__m256i*)out, v0);
                    _mm256_storeu_si256((__m256i*)(out + 8u), v1);
                    _mm256_storeu_si256((__m256i*)(out + 16u), v2);
                    v0 = _mm256_add_epi32(v0, step8);
                    v1 = _mm256_add_epi32(v1, step8);
                    v2 = _mm256_add_epi32(v2, step8);
                    write += 24u;
                }
#endif
#if defined(RSX_DE_SSE2)
                {
                    __m128i sv0 = _mm_add_epi32(
                        _mm_set1_epi32((int)(begin + i)),
                        _mm_setr_epi32(0, 1, 2, 2));
                    __m128i sv1 = _mm_add_epi32(
                        _mm_set1_epi32((int)(begin + i)),
                        _mm_setr_epi32(1, 3, 2, 3));
                    __m128i sv2 = _mm_add_epi32(
                        _mm_set1_epi32((int)(begin + i)),
                        _mm_setr_epi32(4, 4, 3, 5));
                    const __m128i step4 = _mm_set1_epi32(4);
                    for (; i + 4u <= tris; i += 4u) {
                        u32* out = indices + write;
                        _mm_storeu_si128((__m128i*)(void*)out, sv0);
                        _mm_storeu_si128((__m128i*)(void*)(out + 4u), sv1);
                        _mm_storeu_si128((__m128i*)(void*)(out + 8u), sv2);
                        sv0 = _mm_add_epi32(sv0, step4);
                        sv1 = _mm_add_epi32(sv1, step4);
                        sv2 = _mm_add_epi32(sv2, step4);
                        write += 12u;
                    }
                }
#elif defined(RSX_DE_NEON)
                {
                    const uint32x4_t vb = vdupq_n_u32(begin + i);
                    uint32x4_t nv0 = vaddq_u32(vb, rsx_de_neon_u32x4(0,1,2,2));
                    uint32x4_t nv1 = vaddq_u32(vb, rsx_de_neon_u32x4(1,3,2,3));
                    uint32x4_t nv2 = vaddq_u32(vb, rsx_de_neon_u32x4(4,4,3,5));
                    const uint32x4_t step4 = vdupq_n_u32(4);
                    for (; i + 4u <= tris; i += 4u) {
                        u32* out = indices + write;
                        vst1q_u32(out, nv0);
                        vst1q_u32(out + 4u, nv1);
                        vst1q_u32(out + 8u, nv2);
                        nv0 = vaddq_u32(nv0, step4);
                        nv1 = vaddq_u32(nv1, step4);
                        nv2 = vaddq_u32(nv2, step4);
                        write += 12u;
                    }
                }
#endif
                for (; i + 2u <= tris; i += 2u) {
                    const u32 b = begin + i;
                    u32* out = indices + write;
                    out[0] = b;      out[1] = b + 1u; out[2] = b + 2u;
                    out[3] = b + 2u; out[4] = b + 1u; out[5] = b + 3u;
                    write += 6u;
                }
                for (; i < tris; i++) {
                    const u32 b = begin + i;
                    u32* out = indices + write;
                    out[0] = b + (i & 1u);
                    out[1] = b + 1u - (i & 1u);
                    out[2] = b + 2u;
                    write += 3u;
                }
            } else {
                const u32* occ = occurrence_to_unique;
#ifdef RSX_DE_AVX2
                {
                    const __m256i idx0 = _mm256_setr_epi32(
                        0, 1, 2, 2, 1, 3, 2, 3);
                    const __m256i idx1 = _mm256_setr_epi32(
                        4, 4, 3, 5, 4, 5, 6, 6);
                    const __m256i idxL = _mm256_setr_epi32(
                        5, 7, 6, 7, 0, 0, 7, 0);
                    const __m256i idxH = _mm256_setr_epi32(
                        0, 0, 0, 0, 4, 4, 0, 5);
                    for (; i + 8u <= tris; i += 8u) {
                        const u32 b = begin + i;
                        const __m256i L = _mm256_loadu_si256(
                            (const __m256i*)(const void*)(occ + b));
                        const __m128i H = _mm_loadl_epi64(
                            (const __m128i*)(const void*)(occ + b + 8u));
                        const __m256i Hv = _mm256_broadcastq_epi64(H);
                        u32* out = indices + write;
                        _mm256_storeu_si256((__m256i*)(void*)out,
                            _mm256_permutevar8x32_epi32(L, idx0));
                        _mm256_storeu_si256((__m256i*)(void*)(out + 8u),
                            _mm256_permutevar8x32_epi32(L, idx1));
                        _mm256_storeu_si256((__m256i*)(void*)(out + 16u),
                            _mm256_blend_epi32(
                                _mm256_permutevar8x32_epi32(L, idxL),
                                _mm256_permutevar8x32_epi32(Hv, idxH),
                                0xB0));
                        write += 24u;
                    }
                }
#endif
#if defined(RSX_DE_SSE2)
                for (; i + 4u <= tris; i += 4u) {
                    const u32 b = begin + i;
                    const __m128i L = _mm_loadu_si128(
                        (const __m128i*)(const void*)(occ + b));
                    const __m128i H = _mm_loadl_epi64(
                        (const __m128i*)(const void*)(occ + b + 4u));
                    u32* out = indices + write;
                    _mm_storeu_si128((__m128i*)(void*)out,
                        _mm_shuffle_epi32(L, _MM_SHUFFLE(2, 2, 1, 0)));
                    _mm_storeu_si128((__m128i*)(void*)(out + 4u),
                        _mm_shuffle_epi32(L, _MM_SHUFFLE(3, 2, 3, 1)));
                    const __m128i A = _mm_unpacklo_epi32(H, H);
                    const __m128i B = _mm_castps_si128(_mm_shuffle_ps(
                        _mm_castsi128_ps(L), _mm_castsi128_ps(H),
                        _MM_SHUFFLE(1, 1, 3, 3)));
                    const __m128i R = _mm_castps_si128(_mm_shuffle_ps(
                        _mm_castsi128_ps(A), _mm_castsi128_ps(B),
                        _MM_SHUFFLE(2, 0, 0, 0)));
                    _mm_storeu_si128((__m128i*)(void*)(out + 8u), R);
                    write += 12u;
                }
#elif defined(RSX_DE_NEON)
                {
                    static const u8 kS0[16] = {
                        0, 1, 2, 3, 4, 5, 6, 7,
                        8, 9, 10, 11, 8, 9, 10, 11 };
                    static const u8 kS1[16] = {
                        4, 5, 6, 7, 12, 13, 14, 15,
                        8, 9, 10, 11, 12, 13, 14, 15 };
                    static const u8 kS2[16] = {
                        16, 17, 18, 19, 16, 17, 18, 19,
                        12, 13, 14, 15, 20, 21, 22, 23 };
                    for (; i + 4u <= tris; i += 4u) {
                        const u32 b = begin + i;
                        const uint32x4_t L = vld1q_u32(occ + b);
                        const uint32x4_t H = vcombine_u32(
                            vld1_u32(occ + b + 4u), vdup_n_u32(0u));
                        u32* out = indices + write;
                        vst1q_u32(out,
                            rsx_de_neon_tbl2_u32(L, L, kS0));
                        vst1q_u32(out + 4u,
                            rsx_de_neon_tbl2_u32(L, L, kS1));
                        vst1q_u32(out + 8u,
                            rsx_de_neon_tbl2_u32(L, H, kS2));
                        write += 12u;
                    }
                }
#endif
                for (; i + 2u <= tris; i += 2u) {
                    const u32 b = begin + i;
                    const u32 v0 = occ[b], v1 = occ[b + 1u], v2 = occ[b + 2u], v3 = occ[b + 3u];
                    u32* out = indices + write;
                    out[0] = v0; out[1] = v1; out[2] = v2;
                    out[3] = v2; out[4] = v1; out[5] = v3;
                    write += 6u;
                }
                for (; i < tris; i++) {
                    const u32 b = begin + i;
                    u32* out = indices + write;
                    out[0] = occ[b + (i & 1u)];
                    out[1] = occ[b + 1u - (i & 1u)];
                    out[2] = occ[b + 2u];
                    write += 3u;
                }
            }
            begin = end;
        }
}

static RSX_DE_NOINLINE void eng_write_fan_indices(
    u32 source_refs, const u32* cuts, u32 cut_count,
    const u32* occurrence_to_unique, u32* indices)
{
    u32 write = 0;
    const u32 segments = cut_count + 1u;
        u32 begin = 0;
        for (u32 s = 0; s < segments; s++) {
            const u32 end = s < cut_count ? cuts[s] : source_refs;
            const u32 count = end > begin ? end - begin : 0;
            if (count < 3) { begin = end; continue; }
            if (!occurrence_to_unique) {
                const u32 tris = count - 2u;
                u32 i = 0;
#ifdef RSX_DE_AVX2
                __m256i f0 = _mm256_add_epi32(
                    _mm256_set1_epi32((int)begin),
                    _mm256_setr_epi32(0, 1, 2, 0, 2, 3, 0, 3));
                __m256i f1 = _mm256_add_epi32(
                    _mm256_set1_epi32((int)begin),
                    _mm256_setr_epi32(4, 0, 4, 5, 0, 5, 6, 0));
                __m256i f2 = _mm256_add_epi32(
                    _mm256_set1_epi32((int)begin),
                    _mm256_setr_epi32(6, 7, 0, 7, 8, 0, 8, 9));
                const __m256i s0 = _mm256_setr_epi32(0, 8, 8, 0, 8, 8, 0, 8);
                const __m256i s1 = _mm256_setr_epi32(8, 0, 8, 8, 0, 8, 8, 0);
                const __m256i s2 = _mm256_setr_epi32(8, 8, 0, 8, 8, 0, 8, 8);
                for (; i + 8u <= tris; i += 8u) {
                    u32* out = indices + write;
                    _mm256_storeu_si256((__m256i*)(void*)out, f0);
                    _mm256_storeu_si256((__m256i*)(void*)(out + 8u), f1);
                    _mm256_storeu_si256((__m256i*)(void*)(out + 16u), f2);
                    f0 = _mm256_add_epi32(f0, s0);
                    f1 = _mm256_add_epi32(f1, s1);
                    f2 = _mm256_add_epi32(f2, s2);
                    write += 24u;
                }
#endif
#if defined(RSX_DE_SSE2)
                {
                    const int bi = (int)begin;
                    const int ti = (int)i;
                    __m128i fv0 = _mm_add_epi32(
                        _mm_set1_epi32(bi),
                        _mm_setr_epi32(0, ti + 1, ti + 2, 0));
                    __m128i fv1 = _mm_add_epi32(
                        _mm_set1_epi32(bi),
                        _mm_setr_epi32(ti + 2, ti + 3, 0, ti + 3));
                    __m128i fv2 = _mm_add_epi32(
                        _mm_set1_epi32(bi),
                        _mm_setr_epi32(ti + 4, 0, ti + 4, ti + 5));
                    const __m128i fs0 = _mm_setr_epi32(0, 4, 4, 0);
                    const __m128i fs1 = _mm_setr_epi32(4, 4, 0, 4);
                    const __m128i fs2 = _mm_setr_epi32(4, 0, 4, 4);
                    for (; i + 4u <= tris; i += 4u) {
                        u32* out = indices + write;
                        _mm_storeu_si128((__m128i*)(void*)out, fv0);
                        _mm_storeu_si128((__m128i*)(void*)(out + 4u), fv1);
                        _mm_storeu_si128((__m128i*)(void*)(out + 8u), fv2);
                        fv0 = _mm_add_epi32(fv0, fs0);
                        fv1 = _mm_add_epi32(fv1, fs1);
                        fv2 = _mm_add_epi32(fv2, fs2);
                        write += 12u;
                    }
                }
#elif defined(RSX_DE_NEON)
                {
                    const uint32x4_t vb = vdupq_n_u32(begin);
                    uint32x4_t fv0 = vaddq_u32(vb,
                        rsx_de_neon_u32x4(0u, i + 1u, i + 2u, 0u));
                    uint32x4_t fv1 = vaddq_u32(vb,
                        rsx_de_neon_u32x4(i + 2u, i + 3u, 0u, i + 3u));
                    uint32x4_t fv2 = vaddq_u32(vb,
                        rsx_de_neon_u32x4(i + 4u, 0u, i + 4u, i + 5u));
                    const uint32x4_t fs0 = rsx_de_neon_u32x4(0,4,4,0);
                    const uint32x4_t fs1 = rsx_de_neon_u32x4(4,4,0,4);
                    const uint32x4_t fs2 = rsx_de_neon_u32x4(4,0,4,4);
                    for (; i + 4u <= tris; i += 4u) {
                        u32* out = indices + write;
                        vst1q_u32(out, fv0);
                        vst1q_u32(out + 4u, fv1);
                        vst1q_u32(out + 8u, fv2);
                        fv0 = vaddq_u32(fv0, fs0);
                        fv1 = vaddq_u32(fv1, fs1);
                        fv2 = vaddq_u32(fv2, fs2);
                        write += 12u;
                    }
                }
#endif
                for (; i < tris; i++) {
                    u32* out = indices + write;
                    const u32 v = begin + 1u + i;
                    out[0] = begin;
                    out[1] = v;
                    out[2] = v + 1u;
                    write += 3u;
                }
            } else {
                const u32* occ = occurrence_to_unique;
                const u32 v0 = occ[begin];
                const u32 tris = count - 2u;
                u32 j = 0;
#ifdef RSX_DE_AVX2
                {
                    const __m256i C = _mm256_set1_epi32((int)v0);
                    const __m256i idx0 = _mm256_setr_epi32(
                        0, 0, 1, 1, 1, 2, 2, 2);
                    const __m256i idx1 = _mm256_setr_epi32(
                        3, 0, 3, 4, 0, 4, 5, 0);
                    const __m256i idx2 = _mm256_setr_epi32(
                        5, 6, 0, 6, 7, 0, 7, 0);
                    for (; j + 8u <= tris; j += 8u) {
                        const u32 b = begin + 1u + j;
                        const __m256i L = _mm256_loadu_si256(
                            (const __m256i*)(const void*)(occ + b));
                        const __m256i H = _mm256_set1_epi32((int)occ[b + 8u]);
                        u32* out = indices + write;
                        _mm256_storeu_si256((__m256i*)(void*)out,
                            _mm256_blend_epi32(
                                _mm256_permutevar8x32_epi32(L, idx0),
                                C, 0x49));
                        _mm256_storeu_si256((__m256i*)(void*)(out + 8u),
                            _mm256_blend_epi32(
                                _mm256_permutevar8x32_epi32(L, idx1),
                                C, 0x92));
                        __m256i t = _mm256_blend_epi32(
                            _mm256_permutevar8x32_epi32(L, idx2),
                            C, 0x24);
                        t = _mm256_blend_epi32(t, H, 0x80);
                        _mm256_storeu_si256((__m256i*)(void*)(out + 16u), t);
                        write += 24u;
                    }
                }
#endif
#ifdef RSX_DE_SSE41
                {
                    const __m128i C = _mm_set1_epi32((int)v0);
                    for (; j + 4u <= tris; j += 4u) {
                        const u32 b = begin + 1u + j;
                        const __m128i L = _mm_loadu_si128(
                            (const __m128i*)(const void*)(occ + b));
                        const __m128i H = _mm_set1_epi32(
                            (int)occ[b + 4u]);
                        u32* out = indices + write;
                        const __m128i A = _mm_shuffle_epi32(
                            L, _MM_SHUFFLE(1, 1, 0, 0));
                        _mm_storeu_si128((__m128i*)(void*)out,
                            _mm_castps_si128(_mm_blend_ps(
                                _mm_castsi128_ps(A),
                                _mm_castsi128_ps(C), 0x9)));
                        const __m128i B = _mm_shuffle_epi32(
                            L, _MM_SHUFFLE(2, 2, 2, 1));
                        _mm_storeu_si128((__m128i*)(void*)(out + 4u),
                            _mm_castps_si128(_mm_blend_ps(
                                _mm_castsi128_ps(B),
                                _mm_castsi128_ps(C), 0x4)));
                        const __m128i D = _mm_shuffle_epi32(
                            L, _MM_SHUFFLE(3, 3, 3, 3));
                        __m128i R = _mm_castps_si128(_mm_blend_ps(
                            _mm_castsi128_ps(D),
                            _mm_castsi128_ps(C), 0x2));
                        R = _mm_castps_si128(_mm_blend_ps(
                            _mm_castsi128_ps(R),
                            _mm_castsi128_ps(H), 0x8));
                        _mm_storeu_si128((__m128i*)(void*)(out + 8u), R);
                        write += 12u;
                    }
                }
#elif defined(RSX_DE_SSE2)
                {
                    const __m128i C = _mm_set1_epi32((int)v0);
                    const __m128i m03 = _mm_setr_epi32(-1, 0, 0, -1);
                    const __m128i m1 = _mm_setr_epi32(0, -1, 0, 0);
                    const __m128i m2 = _mm_setr_epi32(0, 0, -1, 0);
                    const __m128i m3 = _mm_setr_epi32(0, 0, 0, -1);
                    for (; j + 4u <= tris; j += 4u) {
                        const u32 b = begin + 1u + j;
                        const __m128i L = _mm_loadu_si128(
                            (const __m128i*)(const void*)(occ + b));
                        const __m128i H = _mm_set1_epi32(
                            (int)occ[b + 4u]);
                        const __m128i s0 = _mm_shuffle_epi32(
                            L, _MM_SHUFFLE(0, 1, 0, 0));
                        const __m128i s1 = _mm_shuffle_epi32(
                            L, _MM_SHUFFLE(2, 0, 2, 1));
                        const __m128i s2 = _mm_shuffle_epi32(
                            L, _MM_SHUFFLE(0, 3, 0, 3));
                        const __m128i v0v = _mm_or_si128(
                            _mm_and_si128(m03, C),
                            _mm_andnot_si128(m03, s0));
                        const __m128i v1v = _mm_or_si128(
                            _mm_and_si128(m2, C),
                            _mm_andnot_si128(m2, s1));
                        __m128i v2v = _mm_or_si128(
                            _mm_and_si128(m1, C),
                            _mm_andnot_si128(m1, s2));
                        v2v = _mm_or_si128(
                            _mm_and_si128(m3, H),
                            _mm_andnot_si128(m3, v2v));
                        u32* out = indices + write;
                        _mm_storeu_si128((__m128i*)(void*)out, v0v);
                        _mm_storeu_si128((__m128i*)(void*)(out + 4u), v1v);
                        _mm_storeu_si128((__m128i*)(void*)(out + 8u), v2v);
                        write += 12u;
                    }
                }
#elif defined(RSX_DE_NEON)
                {
                    static const u8 kF0[16] = {
                        16, 17, 18, 19, 0, 1, 2, 3,
                        4, 5, 6, 7, 16, 17, 18, 19 };
                    static const u8 kF1[16] = {
                        4, 5, 6, 7, 8, 9, 10, 11,
                        16, 17, 18, 19, 8, 9, 10, 11 };
                    static const u8 kF2[16] = {
                        12, 13, 14, 15, 16, 17, 18, 19,
                        12, 13, 14, 15, 20, 21, 22, 23 };
                    for (; j + 4u <= tris; j += 4u) {
                        const u32 b = begin + 1u + j;
                        const uint32x4_t L = vld1q_u32(occ + b);
                        uint32x2_t ch = vdup_n_u32(v0);
                        ch = vset_lane_u32(occ[b + 4u], ch, 1);
                        const uint32x4_t CH = vcombine_u32(
                            ch, vdup_n_u32(0u));
                        u32* out = indices + write;
                        vst1q_u32(out,
                            rsx_de_neon_tbl2_u32(L, CH, kF0));
                        vst1q_u32(out + 4u,
                            rsx_de_neon_tbl2_u32(L, CH, kF1));
                        vst1q_u32(out + 8u,
                            rsx_de_neon_tbl2_u32(L, CH, kF2));
                        write += 12u;
                    }
                }
#endif
                for (; j < tris; j++) {
                    const u32 b = begin + 1u + j;
                    u32* out = indices + write;
                    out[0] = v0;
                    out[1] = occ[b];
                    out[2] = occ[b + 1u];
                    write += 3u;
                }
            }
            begin = end;
        }
}

static RSX_DE_NOINLINE void eng_write_quad_strip_indices(
    u32 source_refs, const u32* cuts, u32 cut_count,
    const u32* occurrence_to_unique, u32* indices)
{
    u32 write = 0;
    const u32 segments = cut_count + 1u;
        u32 begin = 0;
        for (u32 s = 0; s < segments; s++) {
            const u32 end = s < cut_count ? cuts[s] : source_refs;
            const u32 count = end > begin ? end - begin : 0;
            if (count < 4) { begin = end; continue; }
            if (!occurrence_to_unique) {
                const u32 nquads = (count - 2u) / 2u;
                u32 q = 0;
#ifdef RSX_DE_AVX2
                __m256i q0 = _mm256_add_epi32(
                    _mm256_set1_epi32((int)begin),
                    _mm256_setr_epi32(0, 1, 2, 1, 3, 2, 2, 3));
                __m256i q1 = _mm256_add_epi32(
                    _mm256_set1_epi32((int)begin),
                    _mm256_setr_epi32(4, 3, 5, 4, 4, 5, 6, 5));
                __m256i q2 = _mm256_add_epi32(
                    _mm256_set1_epi32((int)begin),
                    _mm256_setr_epi32(7, 6, 6, 7, 8, 7, 9, 8));
                const __m256i step8 = _mm256_set1_epi32(8);
                for (; q + 4u <= nquads; q += 4u) {
                    u32* out = indices + write;
                    _mm256_storeu_si256((__m256i*)(void*)out, q0);
                    _mm256_storeu_si256((__m256i*)(void*)(out + 8u), q1);
                    _mm256_storeu_si256((__m256i*)(void*)(out + 16u), q2);
                    q0 = _mm256_add_epi32(q0, step8);
                    q1 = _mm256_add_epi32(q1, step8);
                    q2 = _mm256_add_epi32(q2, step8);
                    write += 24u;
                }
#endif
#if defined(RSX_DE_SSE2)
                {
                    const __m128i qb = _mm_set1_epi32(
                        (int)(begin + q * 2u));
                    __m128i qv0 = _mm_add_epi32(
                        qb, _mm_setr_epi32(0, 1, 2, 1));
                    __m128i qv1 = _mm_add_epi32(
                        qb, _mm_setr_epi32(3, 2, 2, 3));
                    __m128i qv2 = _mm_add_epi32(
                        qb, _mm_setr_epi32(4, 3, 5, 4));
                    const __m128i qstep = _mm_set1_epi32(4);
                    for (; q + 2u <= nquads; q += 2u) {
                        u32* out = indices + write;
                        _mm_storeu_si128((__m128i*)(void*)out, qv0);
                        _mm_storeu_si128((__m128i*)(void*)(out + 4u), qv1);
                        _mm_storeu_si128((__m128i*)(void*)(out + 8u), qv2);
                        qv0 = _mm_add_epi32(qv0, qstep);
                        qv1 = _mm_add_epi32(qv1, qstep);
                        qv2 = _mm_add_epi32(qv2, qstep);
                        write += 12u;
                    }
                }
#elif defined(RSX_DE_NEON)
                {
                    const uint32x4_t qb = vdupq_n_u32(begin + q * 2u);
                    uint32x4_t qv0 = vaddq_u32(qb, rsx_de_neon_u32x4(0,1,2,1));
                    uint32x4_t qv1 = vaddq_u32(qb, rsx_de_neon_u32x4(3,2,2,3));
                    uint32x4_t qv2 = vaddq_u32(qb, rsx_de_neon_u32x4(4,3,5,4));
                    const uint32x4_t qstep = vdupq_n_u32(4);
                    for (; q + 2u <= nquads; q += 2u) {
                        u32* out = indices + write;
                        vst1q_u32(out, qv0);
                        vst1q_u32(out + 4u, qv1);
                        vst1q_u32(out + 8u, qv2);
                        qv0 = vaddq_u32(qv0, qstep);
                        qv1 = vaddq_u32(qv1, qstep);
                        qv2 = vaddq_u32(qv2, qstep);
                        write += 12u;
                    }
                }
#endif
                for (; q < nquads; q++) {
                    u32* out = indices + write;
                    const u32 b = begin + q * 2u;
                    out[0] = b;      out[1] = b + 1u; out[2] = b + 2u;
                    out[3] = b + 1u; out[4] = b + 3u; out[5] = b + 2u;
                    write += 6u;
                }
            } else {
                const u32* occ = occurrence_to_unique;
                const u32 nquads = (count - 2u) / 2u;
                u32 q = 0;
#ifdef RSX_DE_AVX2
                {
                    const __m256i idx0 = _mm256_setr_epi32(
                        0, 1, 2, 1, 3, 2, 2, 3);
                    const __m256i idx1 = _mm256_setr_epi32(
                        4, 3, 5, 4, 4, 5, 6, 5);
                    const __m256i idxL2 = _mm256_setr_epi32(
                        7, 6, 6, 7, 0, 7, 0, 0);
                    const __m256i idxH2 = _mm256_setr_epi32(
                        0, 0, 0, 0, 4, 0, 5, 0);
                    for (; q + 4u <= nquads; q += 4u) {
                        const u32 b = begin + q * 2u;
                        const __m256i L = _mm256_loadu_si256(
                            (const __m256i*)(const void*)(occ + b));
                        const __m128i H = _mm_loadl_epi64(
                            (const __m128i*)(const void*)(occ + b + 8u));
                        const __m256i Hv = _mm256_broadcastq_epi64(H);
                        u32* out = indices + write;
                        _mm256_storeu_si256((__m256i*)(void*)out,
                            _mm256_permutevar8x32_epi32(L, idx0));
                        _mm256_storeu_si256((__m256i*)(void*)(out + 8u),
                            _mm256_permutevar8x32_epi32(L, idx1));
                        _mm256_storeu_si256((__m256i*)(void*)(out + 16u),
                            _mm256_blend_epi32(
                                _mm256_permutevar8x32_epi32(L, idxL2),
                                _mm256_permutevar8x32_epi32(Hv, idxH2),
                                0xD0));
                        write += 24u;
                    }
                }
#endif
#if defined(RSX_DE_SSE2)
                for (; q + 2u <= nquads; q += 2u) {
                    const u32 b = begin + q * 2u;
                    const __m128i L = _mm_loadu_si128(
                        (const __m128i*)(const void*)(occ + b));
                    const __m128i H = _mm_loadl_epi64(
                        (const __m128i*)(const void*)(occ + b + 4u));
                    u32* out = indices + write;
                    _mm_storeu_si128((__m128i*)(void*)out,
                        _mm_shuffle_epi32(L, _MM_SHUFFLE(1, 2, 1, 0)));
                    _mm_storeu_si128((__m128i*)(void*)(out + 4u),
                        _mm_shuffle_epi32(L, _MM_SHUFFLE(3, 2, 2, 3)));
                    const __m128i L3 = _mm_shuffle_epi32(
                        L, _MM_SHUFFLE(3, 3, 3, 3));
                    const __m128i T = _mm_unpacklo_epi32(H, L3);
                    _mm_storeu_si128((__m128i*)(void*)(out + 8u),
                        _mm_shuffle_epi32(T, _MM_SHUFFLE(0, 2, 1, 0)));
                    write += 12u;
                }
#elif defined(RSX_DE_NEON)
                {
                    static const u8 kQ0[16] = {
                        0, 1, 2, 3, 4, 5, 6, 7,
                        8, 9, 10, 11, 4, 5, 6, 7 };
                    static const u8 kQ1[16] = {
                        12, 13, 14, 15, 8, 9, 10, 11,
                        8, 9, 10, 11, 12, 13, 14, 15 };
                    static const u8 kQ2[16] = {
                        16, 17, 18, 19, 12, 13, 14, 15,
                        20, 21, 22, 23, 16, 17, 18, 19 };
                    for (; q + 2u <= nquads; q += 2u) {
                        const u32 b = begin + q * 2u;
                        const uint32x4_t L = vld1q_u32(occ + b);
                        const uint32x4_t H = vcombine_u32(
                            vld1_u32(occ + b + 4u), vdup_n_u32(0u));
                        u32* out = indices + write;
                        vst1q_u32(out,
                            rsx_de_neon_tbl2_u32(L, L, kQ0));
                        vst1q_u32(out + 4u,
                            rsx_de_neon_tbl2_u32(L, L, kQ1));
                        vst1q_u32(out + 8u,
                            rsx_de_neon_tbl2_u32(L, H, kQ2));
                        write += 12u;
                    }
                }
#endif
                for (; q < nquads; q++) {
                    const u32 b = begin + q * 2u;
                    const u32 v0 = occ[b], v1 = occ[b + 1u], v2 = occ[b + 2u], v3 = occ[b + 3u];
                    u32* out = indices + write;
                    out[0] = v0; out[1] = v1; out[2] = v2;
                    out[3] = v1; out[4] = v3; out[5] = v2;
                    write += 6u;
                }
            }
            begin = end;
        }
}

static RSX_DE_NOINLINE void eng_write_quads_indices(
    u32 source_refs, const u32* occurrence_to_unique, u32* indices)
{
    u32 write = 0;
        const u32 nquads = source_refs / 4u;
        if (!occurrence_to_unique) {
            u32 q = 0;
#ifdef RSX_DE_AVX2
            __m256i v0 = _mm256_setr_epi32(0, 1, 2, 2, 3, 0, 4, 5);
            __m256i v1 = _mm256_setr_epi32(6, 6, 7, 4, 8, 9, 10, 10);
            __m256i v2 = _mm256_setr_epi32(11, 8, 12, 13, 14, 14, 15, 12);
            const __m256i step16 = _mm256_set1_epi32(16);
            for (; q + 4u <= nquads; q += 4u) {
                u32* out = indices + write;
                _mm256_storeu_si256((__m256i*)out, v0);
                _mm256_storeu_si256((__m256i*)(out + 8u), v1);
                _mm256_storeu_si256((__m256i*)(out + 16u), v2);
                v0 = _mm256_add_epi32(v0, step16);
                v1 = _mm256_add_epi32(v1, step16);
                v2 = _mm256_add_epi32(v2, step16);
                write += 24u;
            }
#endif
#if defined(RSX_DE_SSE2)
            {
                const __m128i qb = _mm_set1_epi32((int)(q * 4u));
                __m128i qv0 = _mm_add_epi32(qb, _mm_setr_epi32(0, 1, 2, 2));
                __m128i qv1 = _mm_add_epi32(qb, _mm_setr_epi32(3, 0, 4, 5));
                __m128i qv2 = _mm_add_epi32(qb, _mm_setr_epi32(6, 6, 7, 4));
                const __m128i qstep = _mm_set1_epi32(8);
                for (; q + 2u <= nquads; q += 2u) {
                    u32* out = indices + write;
                    _mm_storeu_si128((__m128i*)(void*)out, qv0);
                    _mm_storeu_si128((__m128i*)(void*)(out + 4u), qv1);
                    _mm_storeu_si128((__m128i*)(void*)(out + 8u), qv2);
                    qv0 = _mm_add_epi32(qv0, qstep);
                    qv1 = _mm_add_epi32(qv1, qstep);
                    qv2 = _mm_add_epi32(qv2, qstep);
                    write += 12u;
                }
            }
#elif defined(RSX_DE_NEON)
            {
                const uint32x4_t qb = vdupq_n_u32(q * 4u);
                uint32x4_t qv0 = vaddq_u32(qb, rsx_de_neon_u32x4(0,1,2,2));
                uint32x4_t qv1 = vaddq_u32(qb, rsx_de_neon_u32x4(3,0,4,5));
                uint32x4_t qv2 = vaddq_u32(qb, rsx_de_neon_u32x4(6,6,7,4));
                const uint32x4_t qstep = vdupq_n_u32(8);
                for (; q + 2u <= nquads; q += 2u) {
                    u32* out = indices + write;
                    vst1q_u32(out, qv0);
                    vst1q_u32(out + 4u, qv1);
                    vst1q_u32(out + 8u, qv2);
                    qv0 = vaddq_u32(qv0, qstep);
                    qv1 = vaddq_u32(qv1, qstep);
                    qv2 = vaddq_u32(qv2, qstep);
                    write += 12u;
                }
            }
#endif
            for (; q < nquads; q++) {
                const u32 b = q * 4u;
                u32* out = indices + write;
                out[0] = b;      out[1] = b + 1u; out[2] = b + 2u;
                out[3] = b + 2u; out[4] = b + 3u; out[5] = b;
                write += 6u;
            }
        } else {
            const u32* occ = occurrence_to_unique;
            u32 q = 0;
#ifdef RSX_DE_AVX2
            {
                const __m256i idx0 = _mm256_setr_epi32(
                    0, 1, 2, 2, 3, 0, 4, 5);
                const __m256i idxA = _mm256_setr_epi32(
                    6, 6, 7, 4, 0, 0, 0, 0);
                const __m256i idxB = _mm256_setr_epi32(
                    0, 0, 0, 0, 0, 1, 2, 2);
                const __m256i idx2 = _mm256_setr_epi32(
                    3, 0, 4, 5, 6, 6, 7, 4);
                for (; q + 4u <= nquads; q += 4u) {
                    const u32 b = q * 4u;
                    const __m256i S0 = _mm256_loadu_si256(
                        (const __m256i*)(const void*)(occ + b));
                    const __m256i S1 = _mm256_loadu_si256(
                        (const __m256i*)(const void*)(occ + b + 8u));
                    u32* out = indices + write;
                    _mm256_storeu_si256((__m256i*)(void*)out,
                        _mm256_permutevar8x32_epi32(S0, idx0));
                    _mm256_storeu_si256((__m256i*)(void*)(out + 8u),
                        _mm256_blend_epi32(
                            _mm256_permutevar8x32_epi32(S0, idxA),
                            _mm256_permutevar8x32_epi32(S1, idxB),
                            0xF0));
                    _mm256_storeu_si256((__m256i*)(void*)(out + 16u),
                        _mm256_permutevar8x32_epi32(S1, idx2));
                    write += 24u;
                }
            }
#endif
#if defined(RSX_DE_SSE2)
            for (; q + 2u <= nquads; q += 2u) {
                const u32 b = q * 4u;
                const __m128i A = _mm_loadu_si128(
                    (const __m128i*)(const void*)(occ + b));
                const __m128i B = _mm_loadu_si128(
                    (const __m128i*)(const void*)(occ + b + 4u));
                u32* out = indices + write;
                _mm_storeu_si128((__m128i*)(void*)out,
                    _mm_shuffle_epi32(A, _MM_SHUFFLE(2, 2, 1, 0)));
                const __m128i Ar = _mm_shuffle_epi32(
                    A, _MM_SHUFFLE(3, 3, 0, 3));
                const __m128i Br = _mm_shuffle_epi32(
                    B, _MM_SHUFFLE(1, 1, 1, 0));
                _mm_storeu_si128((__m128i*)(void*)(out + 4u),
                    _mm_unpacklo_epi64(Ar, Br));
                _mm_storeu_si128((__m128i*)(void*)(out + 8u),
                    _mm_shuffle_epi32(B, _MM_SHUFFLE(0, 3, 2, 2)));
                write += 12u;
            }
#elif defined(RSX_DE_NEON)
            {
                static const u8 kD0[16] = {
                    0, 1, 2, 3, 4, 5, 6, 7,
                    8, 9, 10, 11, 8, 9, 10, 11 };
                static const u8 kD1[16] = {
                    12, 13, 14, 15, 0, 1, 2, 3,
                    16, 17, 18, 19, 20, 21, 22, 23 };
                static const u8 kD2[16] = {
                    24, 25, 26, 27, 24, 25, 26, 27,
                    28, 29, 30, 31, 16, 17, 18, 19 };
                for (; q + 2u <= nquads; q += 2u) {
                    const u32 b = q * 4u;
                    const uint32x4_t A = vld1q_u32(occ + b);
                    const uint32x4_t B = vld1q_u32(occ + b + 4u);
                    u32* out = indices + write;
                    vst1q_u32(out,
                        rsx_de_neon_tbl2_u32(A, A, kD0));
                    vst1q_u32(out + 4u,
                        rsx_de_neon_tbl2_u32(A, B, kD1));
                    vst1q_u32(out + 8u,
                        rsx_de_neon_tbl2_u32(A, B, kD2));
                    write += 12u;
                }
            }
#endif
            for (; q < nquads; q++) {
                const u32 b = q * 4u;
                const u32 v0 = occ[b], v1 = occ[b + 1u], v2 = occ[b + 2u], v3 = occ[b + 3u];
                u32* out = indices + write;
                out[0] = v0; out[1] = v1; out[2] = v2;
                out[3] = v2; out[4] = v3; out[5] = v0;
                write += 6u;
            }
        }
}

void rsx_draw_engine_write_topology_indices(u32 primitive, u32 source_refs,
                                            const u32* cuts, u32 cut_count,
                                            const u32* occurrence_to_unique,
                                            u32* indices)
{
    switch (primitive) {
    case RSX_PRIMITIVE_TRIANGLES: {
        const u32 count = source_refs - source_refs % 3u;
        if (occurrence_to_unique) {
            memcpy(indices, occurrence_to_unique, (size_t)count * sizeof(u32));
        } else {
            u32 o = 0;
#ifdef RSX_DE_AVX2
            {
                __m256i v = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
                const __m256i step = _mm256_set1_epi32(8);
                for (; o + 8u <= count; o += 8u) {
                    _mm256_storeu_si256((__m256i*)(void*)(indices + o), v);
                    v = _mm256_add_epi32(v, step);
                }
            }
#endif
#if defined(RSX_DE_SSE2)
            {
                __m128i v = _mm_add_epi32(
                    _mm_set1_epi32((int)o),
                    _mm_setr_epi32(0, 1, 2, 3));
                const __m128i step = _mm_set1_epi32(4);
                for (; o + 4u <= count; o += 4u) {
                    _mm_storeu_si128((__m128i*)(void*)(indices + o), v);
                    v = _mm_add_epi32(v, step);
                }
            }
#elif defined(RSX_DE_NEON)
            {
                uint32x4_t v = rsx_de_neon_u32x4(o, o + 1u, o + 2u, o + 3u);
                const uint32x4_t step = vdupq_n_u32(4u);
                for (; o + 4u <= count; o += 4u) {
                    vst1q_u32(indices + o, v);
                    v = vaddq_u32(v, step);
                }
            }
#endif
            for (; o < count; o++)
                indices[o] = o;
        }
        break;
    }
    case RSX_PRIMITIVE_TRIANGLE_STRIP:
        eng_write_strip_indices(source_refs, cuts, cut_count,
                                occurrence_to_unique, indices);
        break;
    /* A polygon is a convex fan around its own first vertex, which is what
     * both of this tree's other renderers make of one. */
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_POLYGON:
        eng_write_fan_indices(source_refs, cuts, cut_count,
                              occurrence_to_unique, indices);
        break;
    case RSX_PRIMITIVE_QUAD_STRIP:
        eng_write_quad_strip_indices(source_refs, cuts, cut_count,
                                     occurrence_to_unique, indices);
        break;
    case RSX_PRIMITIVE_QUADS:
        eng_write_quads_indices(source_refs, occurrence_to_unique, indices);
        break;
    default:
        break;
    }
}
/* Does this primitive become an indexed triangle list, and is the index buffer
 * needed at all? rsx_vertex_topology_plan answers that for the reference
 * engine, whose own expansion stops at quads. Quad strips and polygons are
 * this engine's, so their two cases are decided here rather than in the
 * shared helper, which the vendored rsx_live_draw.c also calls. */
static int eng_topology_rebuild(u32 primitive, int refs_remapped, int* indexed)
{
    if (primitive == RSX_PRIMITIVE_QUAD_STRIP ||
        primitive == RSX_PRIMITIVE_POLYGON) {
        (void)refs_remapped;
        *indexed = 1;
        return 1;
    }
    return rsx_vertex_topology_plan(primitive, refs_remapped, indexed);
}

/* ---- surfaces ------------------------------------------------------------ */

static rsx_be_format eng_surface_format(u32 color_format)
{
    switch (color_format & 0x1Fu) {
    case RSX_SURFACE_FMT_F_W16Z16Y16X16: return RSX_BE_FMT_R16G16B16A16F;
    case 0x0C: return RSX_BE_FMT_R32G32B32A32F;
    case 0x0D: return RSX_BE_FMT_R32F;
    default:   return RSX_BE_FMT_R8G8B8A8;
    }
}

/* Decode the guest's own bytes behind a colour surface into host R,G,B,A rows
 * so a freshly created target starts with what the title CPU-initialised it
 * to. Returns the staging pointer, or NULL when the bytes are unreadable or
 * the format is not one the decoder handles. */
static const void* eng_surface_seed(u32 location, u32 offset, u32 w, u32 h,
                                    rsx_be_format fmt, u32* out_row_bytes)
{
    *out_row_bytes = 0;
    if (fmt != RSX_BE_FMT_R8G8B8A8) return NULL;
    /* Only a surface in IO-mapped MAIN memory is seeded. RSX local memory is
     * reserved and not backed by this tree's guest VM -- runtime/memory/vm.h
     * maps the whole space PROT_NONE and commits main memory and the stacks,
     * leaving a runner to commit what its own title needs -- so reading a VRAM
     * surface's backing would fault long before it could help. Both halves are
     * checked: the DMA context says which space the offset is in, and the IO
     * table says the page is really mapped. */
    if (location != RSX_LOCATION_MAIN ||
        (!s_guest_reader && !cellGcmResolveIO(offset))) return NULL;
    rsx_tex_layout tl;
    /* A8R8G8B8 with the LN bit: a surface is linear, never swizzled. */
    rsx_texture_layout(0x85u | 0x20u, w, h, &tl);
    if (!tl.face_bytes || !tl.dst_row_bytes) return NULL;
    const u8* src = eng_guest_ptr(NULL, location, offset, tl.face_bytes);
    if (!src) return NULL;
    const u32 bytes = tl.dst_row_bytes * tl.rows;
    if (g.tex_staging_cap < bytes) {
        u8* n = (u8*)realloc(g.tex_staging, bytes);
        if (!n) return NULL;
        g.tex_staging = n;
        g.tex_staging_cap = bytes;
    }
    rsx_texture_decode(g.tex_staging, tl.dst_row_bytes, src, w, h, &tl,
                       rsx_texture_argb_is_rgba());
    *out_row_bytes = tl.dst_row_bytes;
    return g.tex_staging;
}

/* The colour target for this (location, offset), created or reallocated when
 * the size or format moved. Returns a slot index, or ENG_INVALID.
 * rsx_live_draw.c's surface_get (2605-2690). */
static u32 eng_surface_get(u32 location, u32 offset, u32 want_w, u32 want_h,
                          rsx_be_format want_fmt)
{
    if (!want_w) want_w = g.width;
    if (!want_h) want_h = g.height;

    u32 slot = ENG_MAX_SURFACES;
    for (u32 i = 0; i < g.n_surfaces; i++)
        if (g.surfaces[i].location == location && g.surfaces[i].offset == offset) {
            if (g.surfaces[i].w == want_w && g.surfaces[i].h == want_h &&
                g.surfaces[i].fmt == want_fmt)
                return i;
            slot = i;
            break;
        }

    /* Never destroy a usable render target because one malformed command
     * decoded a guest pointer as clip dimensions. */
    if (want_w > ENG_MAX_SURFACE_DIM || want_h > ENG_MAX_SURFACE_DIM) {
        static u32 logs = 0;
        if ((logs < 8 && logs++ < 8))
            fprintf(stderr, "[rsx engine] rejected implausible surface 0x%X %ux%u;"
                            " keeping the %s target\n", offset, want_w, want_h,
                    slot < ENG_MAX_SURFACES ? "existing" : "absent");
        return slot < ENG_MAX_SURFACES ? slot : ENG_INVALID;
    }
    if (slot == ENG_MAX_SURFACES) {
        if (g.n_surfaces >= ENG_MAX_SURFACES) return ENG_INVALID;
        slot = g.n_surfaces;
    }

    u32 seed_row = 0;
    const void* seed = eng_surface_seed(location, offset, want_w, want_h,
                                        want_fmt, &seed_row);
    const u32 handle = g.be->color_target_create(g.be->user, want_fmt,
                                                 want_w, want_h, seed, seed_row);
    if (!handle)
        return (slot < g.n_surfaces && g.surfaces[slot].handle) ? slot : ENG_INVALID;

    eng_surface* s = &g.surfaces[slot];
    if (s->handle) g.be->color_target_release(g.be->user, s->handle);
    s->location = location; s->offset = offset;
    s->w = want_w; s->h = want_h; s->fmt = want_fmt;
    s->handle = handle;
    if (slot == g.n_surfaces) g.n_surfaces++;
    { static u32 logs = 0; if ((logs < 16 && logs++ < 16))
        fprintf(stderr, "[rsx engine] surface %u:0x%08X %ux%u fmt %d%s\n",
                location, offset, want_w, want_h, (int)want_fmt,
                seed ? " (seeded from guest memory)" : ""); }
    return slot;
}

/* The colour targets SET_SURFACE_COLOR_TARGET names, as slots into
 * g.surfaces, with A first. One for an ordinary draw; an MRT set adds B, C
 * and D, each created at target A's size and format, which is the rule the
 * vtable path's target_for binds by. Resolution stops at the first member
 * that cannot be created, as that path stops at the first gap. Returns how
 * many were resolved, or 0. */
static u32 eng_target_set_from_surface(const rsx_dsp_surface* sf,
                                       u32 slots[RSX_BE_MAX_COLOR_TARGETS])
{
    /* SET_SURFACE_COLOR_TARGET 2 selects B alone; every other value starts at
     * A, and the MRT selectors add B, C and D on top of it. */
    const u32 sel = (sf->color_target == CELL_GCM_SURFACE_TARGET_1) ? 1u : 0u;
    const rsx_be_format fmt = eng_surface_format(sf->color_format);
    const u32 first = eng_surface_get(sf->color_location[sel], sf->color_offset[sel],
                                      sf->clip_w, sf->clip_h, fmt);
    if (first == ENG_INVALID) return 0;
    slots[0] = first;
    u32 n = 1;

    static const u32 mrt_from[3] = {
        CELL_GCM_SURFACE_TARGET_MRT1, CELL_GCM_SURFACE_TARGET_MRT2,
        CELL_GCM_SURFACE_TARGET_MRT3
    };
    for (u32 i = 0; i < 3; i++) {
        if (sf->color_target < mrt_from[i]) break;
        const u32 slot = eng_surface_get(sf->color_location[i + 1],
                                         sf->color_offset[i + 1],
                                         sf->clip_w, sf->clip_h, fmt);
        if (slot == ENG_INVALID) break;
        /* A set naming one buffer twice would attach the same target twice,
         * which no host API allows. */
        int seen = 0;
        for (u32 k = 0; k < n; k++) if (slots[k] == slot) seen = 1;
        if (seen) break;
        slots[n++] = slot;
    }
    return n;
}

static u32 eng_current_target_set(u32 slots[RSX_BE_MAX_COLOR_TARGETS])
{
    rsx_dsp_surface sf;
    rsx_dsp_get_surface(&g.rsx, &sf);
    return eng_target_set_from_surface(&sf, slots);
}

static u32 eng_current_surface(void)
{
    u32 slots[RSX_BE_MAX_COLOR_TARGETS];
    return eng_current_target_set(slots) ? slots[0] : ENG_INVALID;
}

/* ---- per-zeta depth ------------------------------------------------------ */

/* One depth target per guest zeta address. Sharing a single resource across a
 * title's shadow, scene and post passes cross-contaminates later depth tests;
 * upstream's ef3271b records that as "the black player-character mass". */
static u32 eng_zdepth_get(u32 location, u32 offset, u32 rt_w, u32 rt_h)
{
    /* The attachment must cover the whole canvas: an early pass declaring a
     * smaller clip than the live viewport otherwise gets a target the host
     * API rejects when a later, larger pass binds it. */
    u32 want_w = rt_w > g.width ? rt_w : g.width;
    u32 want_h = rt_h > g.height ? rt_h : g.height;
    if (want_w > ENG_MAX_SURFACE_DIM || want_h > ENG_MAX_SURFACE_DIM)
        return ENG_INVALID;

    u32 slot = ENG_MAX_ZDEPTHS;
    for (u32 i = 0; i < g.n_zdepths; i++) {
        eng_zdepth* z = &g.zdepths[i];
        if (z->location == location && z->offset == offset) {
            if (z->w >= want_w && z->h >= want_h) return i;
            slot = i;
            if (want_w < z->w) want_w = z->w;
            if (want_h < z->h) want_h = z->h;
            break;
        }
    }
    if (slot == ENG_MAX_ZDEPTHS) {
        if (g.n_zdepths >= ENG_MAX_ZDEPTHS) return ENG_INVALID;
        slot = g.n_zdepths;
    }

    const u32 handle = g.be->depth_target_create(g.be->user, want_w, want_h);
    if (!handle)
        return (slot < g.n_zdepths && g.zdepths[slot].handle) ? slot : ENG_INVALID;

    eng_zdepth* z = &g.zdepths[slot];
    if (z->handle) g.be->depth_target_release(g.be->user, z->handle);
    z->location = location; z->offset = offset;
    z->w = want_w; z->h = want_h;
    z->handle = handle;
    z->snapshot = 0;
    z->cleared = 0;
    z->had_write = 0;
    z->snapshot_valid = 0;
    if (slot == g.n_zdepths) g.n_zdepths++;
    return slot;
}

/* A depth target read back as a texture, but only once the pass has executed
 * a depth-WRITING draw: a write-enable bit alone does not prove the pass
 * produced a usable depth map, and a clear-only zeta falls through to guest
 * memory instead (rsx_live_draw.c:6016-6018, 6265-6269). */
static u32 eng_zdepth_snapshot(u32 slot)
{
    eng_zdepth* z = &g.zdepths[slot];
    if (!z->handle || !z->had_write) return 0;
    if (z->snapshot_valid && z->snapshot) return z->snapshot;
    if (!g.be->depth_snapshot) return 0;
    const u32 tex = g.be->depth_snapshot(g.be->user, z->handle, z->w, z->h);
    if (!tex) return 0;
    z->snapshot = tex;
    z->snapshot_valid = 1;
    return tex;
}

/* ---- textures ------------------------------------------------------------ */

static rsx_be_format eng_texfmt(rsx_texfmt f)
{
    switch (f) {
    case RSX_TEXFMT_R8:              return RSX_BE_FMT_R8;
    case RSX_TEXFMT_R8G8:            return RSX_BE_FMT_R8G8;
    case RSX_TEXFMT_R8G8B8A8:        return RSX_BE_FMT_R8G8B8A8;
    case RSX_TEXFMT_BC1:             return RSX_BE_FMT_BC1;
    case RSX_TEXFMT_BC2:             return RSX_BE_FMT_BC2;
    case RSX_TEXFMT_BC3:             return RSX_BE_FMT_BC3;
    case RSX_TEXFMT_R16:             return RSX_BE_FMT_R16;
    case RSX_TEXFMT_R16G16:          return RSX_BE_FMT_R16G16;
    case RSX_TEXFMT_R16G16F:         return RSX_BE_FMT_R16G16F;
    case RSX_TEXFMT_R16G16B16A16F:   return RSX_BE_FMT_R16G16B16A16F;
    case RSX_TEXFMT_R32F:            return RSX_BE_FMT_R32F;
    case RSX_TEXFMT_R32G32B32A32F:   return RSX_BE_FMT_R32G32B32A32F;
    default:                         return RSX_BE_FMT_R8;
    }
}

/* How many guest bytes a texture occupies: the whole mip chain, times six for
 * a cube map. That is what the content hash has to cover, or a title
 * animating one face or one lower level keeps its stale upload. */
static u32 eng_texture_span(u32 fmt, u32 w, u32 h, u32 levels, u32 pitch, int cube)
{
    if (cube) return rsx_texture_cube_face_stride(fmt, w, h, levels, pitch) * 6u;
    rsx_tex_level lv[RSX_MAX_TEXTURE_LEVELS];
    const u32 n = rsx_texture_mip_chain(fmt, w, h, levels, pitch, lv);
    if (!n) return 0;
    return lv[n - 1].offset + lv[n - 1].tl.face_bytes;
}

/* One hash per cached texture per presented frame. Word-at-a-time FNV over
 * the whole span is deliberately cheap: this is a mutation detector, not a
 * content id (rsx_live_draw.c:2002-2026). */
static u64 eng_texture_content_hash(u32 location, u32 offset, u32 span,
                                    int* readable)
{
    const u8* src = span ? eng_guest_ptr(NULL, location, offset, span) : NULL;
    if (!src) { *readable = 0; return 0; }
    u64 hash = 1469598103934665603ull;
    u32 i = 0;
    for (; i + 8 <= span; i += 8) {
        u64 word;
        memcpy(&word, src + i, sizeof(word));
        hash ^= word;
        hash *= 1099511628211ull;
    }
    for (; i < span; i++) { hash ^= src[i]; hash *= 1099511628211ull; }
    *readable = 1;
    return hash;
}

static int eng_staging_reserve(u32 bytes)
{
    if (g.tex_staging_cap >= bytes) return 1;
    u8* n = (u8*)realloc(g.tex_staging, bytes);
    if (!n) return 0;
    g.tex_staging = n;
    g.tex_staging_cap = bytes;
    return 1;
}

/* Decode a guest texture out of guest memory and hand every face and level to
 * the backend. Returns the backend handle, or 0. */
static u32 eng_texture_upload(u32 location, u32 offset, u32 fmt, u32 w, u32 h,
                              u32 levels, u32 pitch, int cube, u32 remap)
{
    rsx_tex_level lv[RSX_MAX_TEXTURE_LEVELS];
    const u32 nlv = rsx_texture_mip_chain(fmt, w, h, levels, pitch, lv);
    if (!nlv || !lv[0].tl.face_bytes) return 0;
    const u32 faces = cube ? 6u : 1u;
    const u32 face_stride = cube
        ? rsx_texture_cube_face_stride(fmt, w, h, levels, pitch) : 0u;
    /* Reuse the chain just decoded instead of walking it a second time. */
    const u32 span = cube
        ? face_stride * 6u
        : lv[nlv - 1u].offset + lv[nlv - 1u].tl.face_bytes;
    const u8* src = eng_guest_ptr(NULL, location, offset, span);
    if (!src) return 0;

    const u32 handle = g.be->texture_create(g.be->user, eng_texfmt(lv[0].tl.fmt),
                                            w, h, nlv, faces, remap, fmt);
    if (!handle) return 0;

    for (u32 f = 0; f < faces; f++) {
        const u8* face = src + (size_t)f * face_stride;
        for (u32 m = 0; m < nlv; m++) {
            const rsx_tex_layout* tl = &lv[m].tl;
            if (!eng_staging_reserve(tl->dst_row_bytes * tl->rows)) {
                g.be->texture_release(g.be->user, handle);
                return 0;
            }
            rsx_texture_decode(g.tex_staging, tl->dst_row_bytes,
                               face + lv[m].offset, lv[m].w, lv[m].h, tl,
                               rsx_texture_argb_is_rgba());
            g.be->texture_upload(g.be->user, handle, f, m, lv[m].w, lv[m].h,
                                 g.tex_staging, tl->dst_row_bytes, tl->rows);
        }
    }
    return handle;
}

/* The cache slot for a texture unit's bytes, keyed on where they are and what
 * the registers say they are. An already-cached entry is re-hashed at most
 * once per presented frame and re-decoded when the guest changed it, which is
 * what makes an animated UI or a video texture update at all. A miss with the
 * cache full evicts the least recently used entry rather than returning
 * nothing: returning white "made the recovered orphanage render as flat
 * green/black geometry" (rsx_live_draw.c:2326-2334). */
static u32 eng_texture_slot(u32 location, u32 offset, u32 fmt, u32 w, u32 h,
                            u32 levels, u32 pitch, int cube, u32 remap)
{
    if (!w || !h || w > ENG_MAX_TEX_DIM || h > ENG_MAX_TEX_DIM) return 0;
    const u32 span = eng_texture_span(fmt, w, h, levels, pitch, cube);
    if (!span) return 0;

    const u32 cubemap = (u32)(cube != 0);
    const u32 mask = ENG_TEX_HASH_CAP - 1u;
    u32 pos = eng_tex_key_hash(location, offset, fmt, w, h, pitch, remap, cubemap);
    for (u32 probe = 0; probe < ENG_TEX_HASH_CAP; probe++) {
        const u16 sv = g.tex_hash_slots[pos];
        if (sv == 0u) break;
        eng_texture* e = &g.textures[sv - 1u];
        if (e->location != location || e->offset != offset ||
            e->format != fmt || e->width != w || e->height != h ||
            e->pitch != pitch || e->remap != remap ||
            e->cubemap != cubemap) {
            pos = (pos + 1u) & mask;
            continue;
        }
        if (e->handle && e->last_hash_frame != g.frames) {
            int readable = 0;
            const u64 hash = eng_texture_content_hash(location, offset, span,
                                                      &readable);
            e->last_hash_frame = g.frames;
            if (readable && hash != e->content_hash) {
                const u32 fresh = eng_texture_upload(location, offset, fmt, w, h,
                                                     levels, pitch, cube, remap);
                if (fresh) {
                    g.be->texture_release(g.be->user, e->handle);
                    e->handle = fresh;
                    e->content_hash = hash;
                }
            }
        }
        e->last_use_serial = ++g.texture_use_serial;
        return e->handle;
    }

    u32 index;
    u32 evicted = 0;
    if (g.n_textures < ENG_MAX_TEXTURES) {
        index = g.n_textures++;
    } else {
        index = 0;
        for (u32 i = 1; i < g.n_textures; i++)
            if (g.textures[i].last_use_serial < g.textures[index].last_use_serial)
                index = i;
        evicted = g.textures[index].handle;
    }

    eng_texture e;
    memset(&e, 0, sizeof(e));
    e.location = location; e.offset = offset; e.format = fmt;
    e.width = w; e.height = h; e.pitch = pitch;
    e.remap = remap; e.cubemap = cubemap;
    e.last_hash_frame = g.frames;
    e.last_use_serial = ++g.texture_use_serial;
    { int readable = 0;
      e.content_hash = eng_texture_content_hash(location, offset, span, &readable); }
    e.handle = eng_texture_upload(location, offset, fmt, w, h, levels, pitch,
                                  cube, remap);
    if (e.handle && evicted) g.be->texture_release(g.be->user, evicted);
    if (e.handle || !evicted) {
        if (evicted) eng_tex_hash_remove(index);
        g.textures[index] = e;
        eng_tex_hash_insert(index);
    }
    return e.handle;
}

/* SET_TEXTURE_FILTER's min field is [18:16] (1 NEAREST, 2 LINEAR, then 3..6,
 * the four combinations of a nearest/linear minification with a
 * nearest/linear mip filter) and mag [26:24]; SET_TEXTURE_CONTROL0 carries
 * max LOD at [18:7] and min LOD at [30:19], both 4.8 fixed point. RSX's LOD
 * bias, SET_TEXTURE_FILTER [12:0], is not applied: the reference engine
 * leaves it at zero too. */
static void eng_decode_sampler(u32 filter, u32 wrap, u32 control0,
                               rsx_be_sampler_desc* out)
{
    const u32 minf = (filter >> 16) & 7u;
    const u32 magf = (filter >> 24) & 7u;
    out->min_linear  = (u8)(minf == 2 || minf == 4 || minf == 6);
    out->mag_linear  = (u8)(magf == 2);
    out->mip_present = (u8)(minf >= 3);
    out->mip_linear  = (u8)(minf == 5 || minf == 6);
    out->wrap_s = (u8)(wrap & 0xFu);
    out->wrap_t = (u8)((wrap >> 8) & 0xFu);
    out->wrap_r = (u8)((wrap >> 16) & 0xFu);
    out->min_lod = (float)((control0 >> 19) & 0xFFFu) / 256.0f;
    out->max_lod = out->mip_present ? (float)((control0 >> 7) & 0xFFFu) / 256.0f
                                    : 0.0f;
    if (out->max_lod < out->min_lod) out->max_lod = out->min_lod;
}

/* ---- pipelines ----------------------------------------------------------- */

/* Are both of the guest's own programs resident? One answer, used by the
 * layout and by the pipeline, because they must not disagree: the built-in
 * program declares all sixteen inputs, so narrowing the layout for it would
 * leave the pipeline's vertex descriptor short of what the shader reads. */
static int eng_guest_programs(const u8** out_vp, u32* out_vp_instrs,
                              const u8** out_fp, u32* out_fp_size)
{
    const u8* vp_uc = NULL;
    u32 vp_instrs = 0;
    const u32 start = rsx_dsp_vp_start(&g.rsx);
    if (start < RSX_DSP_VP_INSTR) {
        vp_uc = (const u8*)(g.rsx.vp + start * 4);
        vp_instrs = rsx_vp_program_size_instrs(
            vp_uc, (RSX_DSP_VP_INSTR - start) * 16u);
    }

    /* A zero SET_SHADER_PROGRAM is "none", not "the program at offset 0": the
     * register carries the location in its low two bits, so a real program can
     * never read back as zero. */
    const u8* fp_uc = NULL;
    u32 fp_size = 0;
    const u32 fp_active = rsx_dsp_reg(&g.rsx, 0x08E4);
    if (fp_active) {
        const u32 fp_loc = (fp_active & 3u) == 2u
            ? RSX_LOCATION_MAIN : RSX_LOCATION_LOCAL;
        const u32 fp_off = fp_active & ~3u;
        fp_uc = eng_guest_ptr(NULL, fp_loc, fp_off, 16);
        fp_size = fp_uc ? rsx_fp_program_size(fp_uc, ENG_FP_MAX_BYTES) : 0;
        if (fp_size) fp_uc = eng_guest_ptr(NULL, fp_loc, fp_off, fp_size);
        if (!fp_uc) fp_size = 0;
    }

    if (out_vp) *out_vp = vp_uc;
    if (out_vp_instrs) *out_vp_instrs = vp_instrs;
    if (out_fp) *out_fp = fp_uc;
    if (out_fp_size) *out_fp_size = fp_size;
    return vp_instrs && fp_size;
}

/* The layout the active vertex program actually reads. An uncertain analysis
 * falls back to all sixteen registers (rsx_live_draw.c:3625-3643). */
static void eng_vertex_layout(rsx_vertex_layout_plan* layout,
                              int have_guest_programs,
                              const u8* uc, u32 instrs)
{
    u32 mask = 0xFFFFu;
    if (have_guest_programs) {
        rsx_vp_input_analysis analysis = { 0xFFFFu, 0 };
        if (rsx_vp_analyze_inputs(uc, instrs * 16u, &analysis) == (int)instrs &&
            analysis.exact && analysis.input_mask)
            mask = analysis.input_mask;
    }
    rsx_vertex_layout_plan_init(layout, mask);
}

/* What a draw runs before a title has loaded programs of its own.
 *
 * The reference engine has no fallback and drops such a draw, because a title
 * always has both programs resident by the time it draws anything. A general
 * toolkit does not get to assume that: the host harness's fixed-function modes
 * are exactly this case, and so is the first frame of a title that clears and
 * flips before its first SET_TRANSFORM_PROGRAM. It is written in the same HLSL
 * shape the decompilers emit -- ATTRn inputs, the COLOR0/TEXCOORD varyings, the
 * VPConst block and the viewport epilogue -- so it goes through the one
 * pipeline_create the backend already implements rather than needing a second
 * entry point for a built-in shader.
 *
 * Vertex constant rows 0..3 are the transform when the guest programmed them
 * and identity when it did not: an all-zero matrix would collapse every vertex
 * onto the origin. */
static const char* const kEngFixedVS =
"struct VSInput {\n"
"    float4 a0:ATTR0;  float4 a1:ATTR1;  float4 a2:ATTR2;  float4 a3:ATTR3;\n"
"    float4 a4:ATTR4;  float4 a5:ATTR5;  float4 a6:ATTR6;  float4 a7:ATTR7;\n"
"    float4 a8:ATTR8;  float4 a9:ATTR9;  float4 a10:ATTR10; float4 a11:ATTR11;\n"
"    float4 a12:ATTR12; float4 a13:ATTR13; float4 a14:ATTR14; float4 a15:ATTR15;\n"
"};\n"
"struct VSOutput {\n"
"    float4 pos:SV_Position; float4 col0:COLOR0; float4 col1:COLOR1;\n"
"    float4 fog:FOG;\n"
"    float4 t0:TEXCOORD0; float4 t1:TEXCOORD1; float4 t2:TEXCOORD2; float4 t3:TEXCOORD3;\n"
"    float4 t4:TEXCOORD4; float4 t5:TEXCOORD5; float4 t6:TEXCOORD6; float4 t7:TEXCOORD7;\n"
"};\n"
"cbuffer VPConst : register(b0) {\n"
"    float4 vp_c[512];\n"
"    float4 vp_posscale;\n"
"    float4 vp_posoffset;\n"
"};\n"
"VSOutput main(VSInput input) {\n"
"    float4 _p = float4(dot(vp_c[0], input.a0), dot(vp_c[1], input.a0),\n"
"                       dot(vp_c[2], input.a0), dot(vp_c[3], input.a0));\n"
"    float _m = dot(abs(vp_c[0]), 1.0) + dot(abs(vp_c[1]), 1.0)\n"
"             + dot(abs(vp_c[2]), 1.0) + dot(abs(vp_c[3]), 1.0);\n"
"    if (_m == 0.0) _p = input.a0;\n"
"    VSOutput Out;\n"
"    Out.pos = float4(_p.xyz * vp_posscale.xyz + _p.w * vp_posoffset.xyz, _p.w);\n"
"    Out.col0 = input.a3; Out.col1 = float4(0,0,0,1); Out.fog = (float4)0;\n"
"    Out.t0 = input.a8; Out.t1 = (float4)0; Out.t2 = (float4)0; Out.t3 = (float4)0;\n"
"    Out.t4 = (float4)0; Out.t5 = (float4)0; Out.t6 = (float4)0; Out.t7 = (float4)0;\n"
"    return Out;\n"
"}\n";

static const char* const kEngFixedPS =
"struct PSInput {\n"
"    float4 position : SV_POSITION; float4 col0 : COLOR0; float4 col1 : COLOR1;\n"
"    float4 fog : FOG;\n"
"    float4 tc0:TEXCOORD0; float4 tc1:TEXCOORD1; float4 tc2:TEXCOORD2; float4 tc3:TEXCOORD3;\n"
"    float4 tc4:TEXCOORD4; float4 tc5:TEXCOORD5; float4 tc6:TEXCOORD6; float4 tc7:TEXCOORD7;\n"
"};\n"
"float4 main(PSInput input) : SV_TARGET { return input.col0; }\n";

/* The pipeline for this draw, built once per distinct key. A negative result
 * is cached too (handle 0), so a program pair that will not translate is not
 * retried on every draw of every frame. */
static u32 eng_pipeline_get(const rsx_vertex_layout_plan* layout,
                            const rsx_be_render_state* rs,
                            rsx_be_format rt_fmt, u32 rt_count, int* out_fixed,
                            const u8* vp_uc, u32 vp_instrs,
                            const u8* fp_uc, u32 fp_size, int fixed,
                            u32 cube_mask, u32 vtex_mask)
{
    *out_fixed = 1;
    const u32 fp_ctrl = rsx_dsp_shader_control(&g.rsx);

    /* rsx_fp_collect_constants clears the block itself; the built-in path
     * only needs the count reset so stale values are not published. */
    if (fixed) {
        g.fp_constants.count = 0;
    } else if (rsx_fp_collect_constants(fp_uc, fp_size, &g.fp_constants) < 0) {
        return 0;
    }

    /* Identity: the vertex program's own bytes, the fragment program's
     * STRUCTURE (its inline constants are hoisted into the buffered block, so
     * a constant change must not be a new pipeline), the export-width bit of
     * SHADER_CONTROL, the cube and vertex-texture masks, the input layout,
     * and the structural render state. */
    u64 key = 1469598103934665603ull;
    if (fixed) {
        key = eng_fnv1a_u32_native(key, 0x4E464958u);   /* "XIFN" */
    } else {
        key = eng_hash_bytes(vp_uc, vp_instrs * 16u, key);
        key = rsx_fp_structural_hash(fp_uc, fp_size, key);
        if (!key) return 0;
        key = eng_fnv1a_u32_native(key, fp_ctrl & 0x40u);
        key = eng_fnv1a_u32_native(key, cube_mask);
        key = eng_fnv1a_u32_native(key, vtex_mask);
    }
    key = eng_fnv1a_u32_native(key, layout->mask);
    key = eng_fnv1a_u32_native(key, layout->stride);
    key = eng_fnv1a_u32_native(key, (u32)rt_fmt);
    /* How many colour attachments the pass will have is pipeline identity:
     * a host API matches the two against each other. */
    key = eng_fnv1a_u32_native(key, rt_count);
    key = rsx_draw_engine_hash_render_state(rs, key);

    const u32 pipe_mask = ENG_PIPE_HASH_CAP - 1u;
    u32 ppos = eng_pipe_hash_idx(key);
    for (u32 probe = 0; probe < ENG_PIPE_HASH_CAP; probe++) {
        const u16 sv = g.pipe_hash_slots[ppos];
        if (sv == 0u) break;
        const eng_pipeline* ep = &g.pipelines[sv - 1u];
        if (ep->key == key) {
            *out_fixed = ep->fixed;
            return ep->handle;
        }
        ppos = (ppos + 1u) & pipe_mask;
    }
    if (g.n_pipelines >= ENG_MAX_PIPELINES) return 0;

    u32 handle = 0;
    int vi = 1, fi = 1;
    u32 nconst = 0;
    if (fixed) {
        snprintf(s_vs_hlsl, sizeof s_vs_hlsl, "%s", kEngFixedVS);
        snprintf(s_ps_hlsl, sizeof s_ps_hlsl, "%s", kEngFixedPS);
    } else {
        vi = rsx_vp_decompile_compact_ex(vp_uc, vp_instrs * 16u, vtex_mask,
                                         layout->mask, s_vs_hlsl,
                                         sizeof s_vs_hlsl);
        fi = rsx_fp_decompile_buffered_ex(fp_uc, fp_size, fp_ctrl, cube_mask,
                                          s_ps_hlsl, sizeof s_ps_hlsl, &nconst);
        if (fi > 0 && nconst != g.fp_constants.count) fi = -1;
        if (fi > 0 && rs->alpha_test_enable &&
            rsx_fp_apply_alpha_test_buffered(s_ps_hlsl, sizeof s_ps_hlsl,
                                             rs->alpha_func) < 0)
            fi = -1;
    }
    if (vi > 0 && fi > 0)
        handle = g.be->pipeline_create(g.be->user, s_vs_hlsl, s_ps_hlsl, rs,
                                       layout, layout->stride, rt_fmt, rt_count);
    { static u32 logs = 0; if ((logs < 32 && logs++ < 32))
        fprintf(stderr, "[rsx engine] pipeline %016llx: %s vp %d, fp %d,"
                        " %u constants -> %s\n",
                (unsigned long long)key, fixed ? "built-in" : "guest",
                vi, fi, nconst, handle ? "ok" : "FAILED (draw dropped)"); }

    g.pipelines[g.n_pipelines].key = key;
    g.pipelines[g.n_pipelines].handle = handle;
    g.pipelines[g.n_pipelines].fixed = (u8)fixed;
    g.pipe_hash_slots[ppos] = (u16)(g.n_pipelines + 1u);
    g.n_pipelines++;
    *out_fixed = fixed;
    return handle;
}

/* ---- draw accumulation --------------------------------------------------- */

static void dc_reset(void)
{
    dc.n_arr = dc.n_idx = dc.n_packets = 0;
    dc.n_refs = dc.n_source_refs = dc.n_verts = dc.n_cuts = 0;
    dc.refs_remapped = 0;
    dc.fetch_ok = 1;
    dc.inl = NULL;
    dc.inl_bytes = 0;
}

static int dc_refs_reserve(u32 extra)
{
    const u32 need = dc.n_refs + extra;
    if (need < dc.n_refs) return 0;
    if (need <= dc.cap_refs) return 1;
    u32 next = dc.cap_refs ? dc.cap_refs : 4096u;
    while (next < need) {
        if (next > 0xFFFFFFFFu / 2u) { next = need; break; }
        next *= 2u;
    }
    rsx_vertex_ref* r = (rsx_vertex_ref*)realloc(dc.refs,
                                                 (size_t)next * sizeof(*r));
    if (!r) return 0;
    dc.refs = r;
    dc.cap_refs = next;
    return 1;
}

static int dc_reserve_verts(u64 bytes)
{
    if (bytes <= dc.verts_cap) return 1;
    u64 next = dc.verts_cap ? dc.verts_cap : (1u << 20);
    while (next < bytes) next *= 2u;
    u8* v = (u8*)realloc(dc.verts, (size_t)next);
    if (!v) return 0;
    dc.verts = v;
    dc.verts_cap = next;
    return 1;
}

static int dc_reserve_indices(u32 count)
{
    if (count <= g.index_cap) return 1;
    u32 next = g.index_cap ? g.index_cap : 4096u;
    while (next < count) next *= 2u;
    u32* p = (u32*)realloc(g.indices, (size_t)next * sizeof(u32));
    if (!p) return 0;
    g.indices = p;
    g.index_cap = next;
    return 1;
}

/* Batch form of rsx_vertex_fetch_one (rsx_vertex_compact.c). Keeping the
 * per-vertex loop inside the compact module lets the compiler hoist the plan
 * fields across the whole reference list and drops one external call per
 * vertex. */
int rsx_vertex_fetch_batch(const rsx_vertex_fetch_plan* plan,
                           const rsx_vertex_ref* refs, u32 count,
                           u8* out, u32 stride);

/* Turn this group's batches into a reference list, recording a CUT rather
 * than fetching a phantom vertex wherever the restart sentinel appears, then
 * collapse repeated references and fetch each unique vertex once.
 * rsx_live_draw.c's fetch_batches_hoisted (4165-4292). */
static RSX_DE_NOINLINE void dc_fetch(const rsx_vertex_layout_plan* layout,
                                     int allow_remap)
{
    for (u32 b = 0; b < dc.n_arr; b++) {
        const u32 count = dc.arr[b].count;
        if (!count) continue;
        if (!dc_refs_reserve(count)) { dc.fetch_ok = 0; break; }
        const u32 first = dc.arr[b].first;
        rsx_vertex_ref* dst = dc.refs + dc.n_refs;
        dc.n_refs += count;
        u32 i = 0;
#ifdef RSX_DE_AVX2
        {
            __m256i v = _mm256_add_epi32(
                _mm256_set1_epi32((int)first),
                _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            const __m256i step = _mm256_set1_epi32(8);
            const __m256i zero = _mm256_setzero_si256();
            for (; i + 8u <= count; i += 8u) {
                const __m256i lo = _mm256_unpacklo_epi32(v, zero);
                const __m256i hi = _mm256_unpackhi_epi32(v, zero);
                _mm256_storeu_si256((__m256i*)(void*)(dst + i),
                                    _mm256_permute2x128_si256(lo, hi, 0x20));
                _mm256_storeu_si256((__m256i*)(void*)(dst + i + 4u),
                                    _mm256_permute2x128_si256(lo, hi, 0x31));
                v = _mm256_add_epi32(v, step);
            }
        }
#endif
#if defined(RSX_DE_SSE2)
        {
            __m128i v = _mm_add_epi32(
                _mm_set1_epi32((int)(first + i)),
                _mm_setr_epi32(0, 1, 2, 3));
            const __m128i step = _mm_set1_epi32(4);
            const __m128i zero = _mm_setzero_si128();
            for (; i + 4u <= count; i += 4u) {
                _mm_storeu_si128((__m128i*)(void*)(dst + i),
                                 _mm_unpacklo_epi32(v, zero));
                _mm_storeu_si128((__m128i*)(void*)(dst + i + 2u),
                                 _mm_unpackhi_epi32(v, zero));
                v = _mm_add_epi32(v, step);
            }
        }
#elif defined(RSX_DE_NEON)
        {
            uint32x4_t v = vaddq_u32(
                vdupq_n_u32(first + i),
                rsx_de_neon_u32x4(0, 1, 2, 3));
            const uint32x4_t step = vdupq_n_u32(4);
            const uint32x4_t zero = vdupq_n_u32(0);
            for (; i + 4u <= count; i += 4u) {
                vst1q_u32((u32*)(void*)(dst + i), vzip1q_u32(v, zero));
                vst1q_u32((u32*)(void*)(dst + i + 2u),
                          vzip2q_u32(v, zero));
                v = vaddq_u32(v, step);
            }
        }
#endif
        for (; i < count; i++) {
            dst[i].vertex_id = first + i;
            dst[i].base_index = 0u;
        }
    }

    if (dc.n_idx && dc.fetch_ok) {
        const u32 base_index = rsx_dsp_vertex_data_base_index(&g.rsx);
        rsx_dsp_index_array ia;
        rsx_dsp_get_index_array(&g.rsx, &ia);
        const u32 esz = ia.is_u32 ? 4u : 2u;
        const int restart_en = rsx_dsp_restart_index_enabled(&g.rsx, ia.is_u32);
        const u32 restart_val = rsx_dsp_restart_index(&g.rsx);
        /* The index array's location field is a DMA selector, not the
         * rsx_dsp location enum: 0 selects local memory. */
        const u32 ia_loc = ia.location ? RSX_LOCATION_MAIN : RSX_LOCATION_LOCAL;

        for (u32 b = 0; b < dc.n_idx && dc.fetch_ok; b++) {
            const u32 first = dc.idx[b].first, count = dc.idx[b].count;
            if (!count) continue;
            const u64 start = (u64)ia.offset + (u64)first * esz;
            const u64 bytes = (u64)count * esz;
            const u8* run = NULL;
            if (start <= 0xFFFFFFFFull && bytes <= 0xFFFFFFFFull &&
                start + bytes <= 0x100000000ull)
                run = eng_guest_ptr(NULL, ia_loc, (u32)start, (u32)bytes);

            if (!run) {
                /* Per-element resolver: preserve the 32-bit address arithmetic
                 * the legacy fallback has always used. */
                for (u32 i = 0; i < count && dc.fetch_ok; i++) {
                    const u8* p = eng_guest_ptr(NULL, ia_loc,
                        ia.offset + (first + i) * esz, esz);
                    if (RSX_DE_UNLIKELY(!p)) { dc.fetch_ok = 0; break; }
                    const u32 index = ia.is_u32
                        ? rsx_de_rd_be32(p)
                        : (u32)rsx_de_rd_be16(p);
                    if (restart_en && index == restart_val) {
                        if (!rsx_restart_cut_push(&dc.cuts, &dc.n_cuts,
                                                  &dc.cap_cuts, dc.n_refs))
                            dc.fetch_ok = 0;
                        continue;
                    }
                    if (!dc_refs_reserve(1u)) { dc.fetch_ok = 0; break; }
                    dc.refs[dc.n_refs].vertex_id = index;
                    dc.refs[dc.n_refs].base_index = base_index;
                    dc.n_refs++;
                }
                continue;
            }

            if (!dc_refs_reserve(count)) { dc.fetch_ok = 0; break; }
            const u32 base_refs = dc.n_refs;
            rsx_vertex_ref* dst = dc.refs + base_refs;
            u32 emitted = count;
            const u32 cut_base = dc.n_cuts;
            if (restart_en) {
                /* Vectorized/SWAR scan records the exact cut positions and
                 * leaves emitted == count for the common no-restart draw. */
                if (!rsx_restart_scan(run, count, ia.is_u32, restart_val,
                                      base_refs, &dc.cuts, &dc.n_cuts,
                                      &dc.cap_cuts, &emitted)) {
                    dc.fetch_ok = 0;
                    break;
                }
            }
            if (RSX_DE_LIKELY(emitted == count)) {
                /* No restart sentinel in this run: expand without any
                 * per-index restart check. */
                if (ia.is_u32)
                    eng_expand_refs_u32(run, dst, count, base_index);
                else
                    eng_expand_refs_u16(run, dst, count, base_index);
                dc.n_refs = base_refs + count;
            } else {
                /* Cut positions are absolute reference offsets: emit each
                 * non-restart span and step over its sentinel index. */
                const u8* p = run;
                u32 out = 0;
                const u32 step = ia.is_u32 ? 4u : 2u;
                for (u32 c = cut_base; c < dc.n_cuts; c++) {
                    const u32 limit = dc.cuts[c] - base_refs;
                    const u32 n = limit > out ? limit - out : 0u;
                    if (n) {
                        if (ia.is_u32)
                            eng_expand_refs_u32(p, dst + out, n, base_index);
                        else
                            eng_expand_refs_u16(p, dst + out, n, base_index);
                        p += (size_t)n * step;
                        out = limit;
                    }
                    p += step;
                }
                const u32 n = emitted > out ? emitted - out : 0u;
                if (n) {
                    if (ia.is_u32)
                        eng_expand_refs_u32(p, dst + out, n, base_index);
                    else
                        eng_expand_refs_u16(p, dst + out, n, base_index);
                }
                dc.n_refs = base_refs + emitted;
            }
        }
    }
    if (!dc.fetch_ok) return;

    dc.n_source_refs = dc.n_refs;
    /* Only a topology this engine rebuilds through an index buffer may share
     * repeated references. A line strip or a point list is drawn in the order
     * it arrived, so collapsing duplicates would reorder it. Draw-array
     * batches are already consecutive and have the same base_index, so when
     * their ranges are non-overlapping there is nothing to collapse and the
     * hash-build can be skipped entirely. */
    int refs_unique = 0;
    if (allow_remap && dc.n_refs > 1 && !dc.n_idx && dc.n_arr <= 32u) {
        refs_unique = 1;
        for (u32 i = 0; i < dc.n_arr && refs_unique; i++) {
            const u64 a0 = dc.arr[i].first;
            const u64 a1 = a0 + dc.arr[i].count;
            if (a1 > 0x100000000ull) { refs_unique = 0; break; }
            for (u32 j = 0; j < i; j++) {
                const u64 b0 = dc.arr[j].first;
                const u64 b1 = b0 + dc.arr[j].count;
                if (a0 < b1 && b0 < a1) { refs_unique = 0; break; }
            }
        }
    }
    if (allow_remap && dc.n_refs > 1 && !refs_unique) {
        u32 unique = dc.n_refs;
        if (rsx_vertex_remap_build(&dc.ref_remap, dc.refs, dc.n_refs, &unique)) {
            dc.refs_remapped = unique < dc.n_refs;
            dc.n_refs = unique;
        }
    }

    dc.layout = *layout;
    rsx_vertex_fetch_plan_init(&dc.fetch_plan, &g.rsx, layout, eng_guest_ptr, NULL);
    rsx_vertex_fetch_plan_set_inline(&dc.fetch_plan, &g.rsx, dc.inl, dc.inl_bytes);
    rsx_vertex_fetch_plan_prepare(&dc.fetch_plan, dc.refs, dc.n_refs);
    if (!dc_reserve_verts((u64)dc.n_refs * layout->stride)) {
        dc.fetch_ok = 0;
        return;
    }
    const u32 stride = layout->stride;
    const u32 n_refs = dc.n_refs;
    const rsx_vertex_ref* refs = dc.refs;
    if (!rsx_vertex_fetch_batch(&dc.fetch_plan, refs, n_refs,
                                stride ? dc.verts : NULL, stride)) {
        dc.fetch_ok = 0;
        return;
    }
    dc.n_verts = n_refs;
}

/* ---- sink ---------------------------------------------------------------- */

static void sink_begin(void* user, const rsx_dispatch* r, u32 prim)
{
    (void)user; (void)r; (void)prim;
    dc_reset();
}

static void sink_draw_arrays(void* user, const rsx_dispatch* r, u32 first, u32 count)
{
    (void)user; (void)r;
    dc.n_packets++;
    if (dc.n_arr >= ENG_MAX_BATCHES) return;
    dc.arr[dc.n_arr].first = first;
    dc.arr[dc.n_arr].count = count;
    dc.n_arr++;
}

/* INLINE_ARRAY delivers one finished stream rather than a (first, count)
 * range; queue it as an ordinary consecutive batch and let the fetch plan
 * read the vertices out of it (rsx_vertex_fetch_plan_set_inline). */
static void sink_inline_array(void* user, const rsx_dispatch* r,
                              const u8* data, u32 bytes)
{
    (void)user;
    const u32 stride = rsx_vertex_inline_layout(r, NULL);
    if (!stride || bytes < stride) return;
    dc.inl = data;
    dc.inl_bytes = bytes;
    dc.n_packets++;
    if (dc.n_arr >= ENG_MAX_BATCHES) return;
    dc.arr[dc.n_arr].first = 0;
    dc.arr[dc.n_arr].count = bytes / stride;
    dc.n_arr++;
}

static void sink_draw_index(void* user, const rsx_dispatch* r, u32 first, u32 count)
{
    (void)user; (void)r;
    dc.n_packets++;
    if (dc.n_idx >= ENG_MAX_BATCHES) return;
    dc.idx[dc.n_idx].first = first;
    dc.idx[dc.n_idx].count = count;
    dc.n_idx++;
}

/* Which texture units this draw binds, and from where: a unit naming a
 * registered colour surface samples that live target rather than guest
 * memory (every post-process, shadow and reflection in a PS3 title is a
 * render-to-texture read back through a texture unit), a unit naming a
 * tracked zeta in DEPTH24_D8 samples its snapshot, and everything else is a
 * guest upload (rsx_live_draw.c:5986-6062). */
static u32 sink_bind_textures(const u32* target_slots, u32 n_targets,
                              u32 current_zslot,
                              u32 textures[RSX_BE_MAX_TEXTURES],
                              rsx_be_sampler_desc samplers[RSX_BE_MAX_TEXTURES],
                              u32* out_cube_mask)
{
    u32 mask = 0, cube_mask = 0;
    const u32 n_surfaces = g.n_surfaces;
    const eng_surface* surfaces = g.surfaces;
    for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++) {
        /* Skip disabled units on the enable bit before decoding the block. */
        if (!(rsx_dsp_reg(&g.rsx, M_TEX_OFFSET + u * 0x20u + 0x0Cu) &
              0x80000000u))
            continue;
        rsx_dsp_texture t;
        rsx_dsp_get_texture(&g.rsx, u, &t);
        if (!t.enabled) continue;
        mask |= 1u << u;
        /* A cube face is square by construction, so a non-square image
         * cannot be one; the fragment program is compiled against this mask
         * and a texturecube slot filled with a 2D texture is a validation
         * failure, not a wrong pixel. */
        if (t.cubemap && t.width && t.width == t.height)
            cube_mask |= 1u << u;
        eng_decode_sampler(t.filter, t.wrap, t.control0, &samplers[u]);

        int sampled = -1;
        for (u32 i = 0; i < n_surfaces; i++) {
            if (!surfaces[i].handle || surfaces[i].location != t.location ||
                surfaces[i].offset != t.offset)
                continue;
            /* Not one this draw writes: reading a target a pass is writing
             * is undefined on every API, and an MRT set writes more than
             * one of them. */
            int own = 0;
            for (u32 k = 0; k < n_targets; k++) if (target_slots[k] == i) own = 1;
            if (own) break;
            sampled = (int)i;
            break;
        }
        if (sampled >= 0) {
            const u32 view = g.be->surface_view
                ? g.be->surface_view(g.be->user, surfaces[sampled].handle,
                                     t.remap & 0xFFFFu, t.format)
                : 0;
            textures[u] = view ? view : surfaces[sampled].handle;
            continue;
        }
        const u32 base_fmt = t.format & RSX_TEX_FMT_BASE_MASK & ~(u32)RSX_TEX_FMT_UNNORM;
        if (base_fmt == RSX_TEX_FMT_DEPTH24_D8) {
            for (u32 i = 0; i < g.n_zdepths; i++)
                if (g.zdepths[i].location == t.location &&
                    g.zdepths[i].offset == t.offset && current_zslot != i) {
                    const u32 snap = eng_zdepth_snapshot(i);
                    if (snap) textures[u] = snap;
                    break;
                }
            if (textures[u]) continue;
        }
        textures[u] = eng_texture_slot(t.location, t.offset, t.format,
                                       t.width, t.height, t.mipmaps, t.pitch,
                                       (int)t.cubemap, t.remap & 0xFFFFu);
    }
    *out_cube_mask = cube_mask;
    return mask;
}

static u32 sink_bind_vertex_textures(
    u32 textures[RSX_BE_MAX_VERTEX_TEXTURES],
    rsx_be_sampler_desc samplers[RSX_BE_MAX_VERTEX_TEXTURES],
    u32* out_declared_mask)
{
    u32 bound = 0, declared = 0;
    for (u32 u = 0; u < RSX_BE_MAX_VERTEX_TEXTURES; u++) {
        if (!(rsx_dsp_reg(&g.rsx, M_VERTEX_TEXTURE + u * 0x20u + 0x0Cu) &
              0x80000000u))
            continue;
        rsx_dsp_vertex_texture vt;
        rsx_dsp_get_vertex_texture(&g.rsx, u, &vt);
        if (!vt.enabled || !vt.width || !vt.height) continue;
        declared |= 1u << u;
        eng_decode_sampler(vt.filter, vt.wrap, vt.control0, &samplers[u]);
        /* A vertex unit has no crossbar, so its remap is the identity. */
        textures[u] = eng_texture_slot(vt.location, vt.offset, vt.format,
                                       vt.width, vt.height, vt.mipmaps,
                                       vt.pitch, 0, 0xAAE4u);
        if (textures[u]) bound |= 1u << u;
    }
    *out_declared_mask = declared;
    return bound;
}

static void sink_end(void* user, const rsx_dispatch* r)
{
    (void)user; (void)r;
    if (!g.ready || !dc.n_packets) return;

    const u32 prim = g.rsx.current_primitive;
    /* Everything that becomes triangles -- lists, strips, fans, quads, quad
     * strips and polygons -- is REBUILT into one triangle list through an
     * index buffer. A host strip topology cannot express a restart cut, which
     * is the whole reason the reference engine rebuilds them, and rebuilding
     * is also what lets repeated references share an uploaded vertex. Points
     * and lines pass through as the guest issued them, and anything left that
     * would need an expansion this engine does not have is dropped rather
     * than drawn as something else. */
    rsx_topology topology = RSX_TOPOLOGY_TRIANGLES;
    int scratch = 0;
    const int rebuild = eng_topology_rebuild(prim, 0, &scratch) != 0;
    if (!rebuild) {
        if (rsx_primitive_needs_expansion(prim)) return;
        topology = rsx_primitive_topology(prim);
        if (topology == RSX_TOPOLOGY_UNSUPPORTED) return;
    }

    const u8* vp_uc = NULL;
    const u8* fp_uc = NULL;
    u32 vp_instrs = 0, fp_size = 0;
    const int have_guest_programs =
        eng_guest_programs(&vp_uc, &vp_instrs, &fp_uc, &fp_size);
    rsx_vertex_layout_plan layout;
    eng_vertex_layout(&layout, have_guest_programs, vp_uc, vp_instrs);
    dc_fetch(&layout, rebuild);
    if (!dc.n_verts || !dc.fetch_ok) return;

    int indexed = 0;
    u32 n_draw = dc.n_source_refs;
    if (rebuild) {
        if (!eng_topology_rebuild(prim, dc.refs_remapped, &indexed)) return;
        n_draw = indexed
            ? rsx_draw_engine_topology_index_count(prim, dc.n_source_refs,
                                                   dc.cuts, dc.n_cuts)
            : dc.n_source_refs - dc.n_source_refs % 3u;
    }
    if (!n_draw) return;

    rsx_be_render_state rs;
    rsx_draw_engine_decode_render_state(&g.rsx, &rs);

    rsx_dsp_surface sf;
    rsx_dsp_get_surface(&g.rsx, &sf);
    u32 targets[RSX_BE_MAX_COLOR_TARGETS];
    const u32 n_targets = eng_target_set_from_surface(&sf, targets);
    if (!n_targets) return;
    const u32 target = targets[0];

    rsx_dsp_viewport vp;
    rsx_dsp_get_viewport(&g.rsx, &vp);
    const u32 zslot = eng_zdepth_get(sf.zeta_location, sf.zeta_offset,
                                     sf.clip_w, sf.clip_h);

    /* Textures before any pipeline or target binding: a cache refresh can
     * replace a resource, and the backend is free to submit while doing it. */
    u32 textures[RSX_BE_MAX_TEXTURES];
    rsx_be_sampler_desc samplers[RSX_BE_MAX_TEXTURES];
    u32 vtextures[RSX_BE_MAX_VERTEX_TEXTURES];
    rsx_be_sampler_desc vsamplers[RSX_BE_MAX_VERTEX_TEXTURES];
    memset(textures, 0, sizeof textures);
    memset(samplers, 0, sizeof samplers);
    memset(vtextures, 0, sizeof vtextures);
    memset(vsamplers, 0, sizeof vsamplers);
    u32 cube_mask = 0;
    const u32 tex_mask = sink_bind_textures(targets, n_targets, zslot,
                                            textures, samplers, &cube_mask);
    u32 declared_vtex_mask = 0;
    const u32 vtex_bound_mask =
        sink_bind_vertex_textures(vtextures, vsamplers, &declared_vtex_mask);

    /* A guest program pair that will not translate has no fallback: the draw
     * is dropped, as the reference engine drops it. Substituting the built-in
     * program would draw the geometry in the wrong colours, which is harder to
     * see than a missing object and hides the translation failure. */
    int pipeline_is_fixed = 1;
    const u32 pipeline = eng_pipeline_get(&layout, &rs,
                                          eng_surface_format(sf.color_format),
                                          n_targets, &pipeline_is_fixed,
                                          vp_uc, vp_instrs, fp_uc, fp_size,
                                          !have_guest_programs, cube_mask,
                                          declared_vtex_mask);
    if (!pipeline) return;

    if (indexed) {
        if (!dc_reserve_indices(n_draw)) return;
        rsx_draw_engine_write_topology_indices(
            prim, dc.n_source_refs, dc.cuts, dc.n_cuts,
            dc.refs_remapped ? dc.ref_remap.occurrence_to_unique : NULL,
            g.indices);
    }

    /* The transform constant block, then the viewport epilogue the vertex
     * program's tail multiplies by: RSX window coordinates mapped into the
     * host's clip space (rsx_live_draw.c:6143-6156). */
    const float W = sf.clip_w ? (float)sf.clip_w : (float)g.width;
    const float H = sf.clip_h ? (float)sf.clip_h : (float)g.height;
    float xf[8] = { 1, 1, 1, 0, 0, 0, 0, 0 };
    if (vp.scale[0] != 0.0f || vp.translate[0] != 0.0f) {
        xf[0] = vp.scale[0] / (W * 0.5f);
        xf[1] = -(vp.scale[1] / (H * 0.5f));
        xf[2] = vp.scale[2];
        xf[4] = (vp.translate[0] - W * 0.5f) / (W * 0.5f);
        xf[5] = -((vp.translate[1] - H * 0.5f) / (H * 0.5f));
        xf[6] = vp.translate[2];
    }
    memcpy(g.vp_cb, g.rsx.constants, RSX_DSP_NUM_CONSTANTS * 16u);
    memcpy(g.vp_cb + RSX_DSP_NUM_CONSTANTS * 16u, xf, sizeof xf);

    /* The buffered fragment constants, then fp_alpha: the layout
     * rsx_fp_decompile_buffered_ex compiled the shader against. */
    const u32 nslots = g.fp_constants.count ? g.fp_constants.count : 1u;
    const u32 fp_bytes = (nslots + 1u) * 16u;
    if (g.fp_cb_cap < fp_bytes) {
        u8* n = (u8*)realloc(g.fp_cb, fp_bytes);
        if (!n) return;
        g.fp_cb = n;
        g.fp_cb_cap = fp_bytes;
    }
    memset(g.fp_cb, 0, fp_bytes);
    if (g.fp_constants.count)
        memcpy(g.fp_cb, g.fp_constants.values, g.fp_constants.count * 16u);
    { float* alpha = (float*)(g.fp_cb + nslots * 16u);
      alpha[0] = rsx_fp_alpha_ref(rs.alpha_ref_raw, rs.alpha_ref_format);
      alpha[1] = alpha[2] = alpha[3] = 0.0f; }

    /* The depth attachment is cleared the first time it is bound, so a title
     * that never clears its shadow zeta still tests against something. */
    const u32 depth_handle = (zslot != ENG_INVALID) ? g.zdepths[zslot].handle : 0;
    if (zslot != ENG_INVALID && !g.zdepths[zslot].cleared) {
        g.be->clear_depth_stencil(g.be->user, depth_handle,
                                  RSX_BE_CLEAR_DEPTH | RSX_BE_CLEAR_STENCIL,
                                  1.0f, 0);
        g.zdepths[zslot].cleared = 1;
        g.zdepths[zslot].had_write = 0;
    }

    u32 handles[RSX_BE_MAX_COLOR_TARGETS];
    for (u32 i = 0; i < n_targets; i++) handles[i] = g.surfaces[targets[i]].handle;
    g.be->bind_targets(g.be->user, handles, n_targets, depth_handle);
    g.be->bind_pipeline(g.be->user, pipeline);
    g.be->bind_vs_constants(g.be->user, g.vp_cb, ENG_VP_CB_BYTES);
    g.be->bind_ps_constants(g.be->user, g.fp_cb, fp_bytes);
    g.be->bind_textures(g.be->user, textures, samplers, tex_mask);
    g.be->bind_vertex_textures(g.be->user, vtextures, vsamplers, vtex_bound_mask);
    g.be->set_viewport(g.be->user, 0.0f, 0.0f, W, H);

    /* The guest scissor intersected with the surface. The nv40 reset is a
     * full 4096x4096 window and a never-written register reads 0 here, which
     * the w == 0 test treats as no scissor, so only a real game scissor
     * narrows anything (rsx_live_draw.c:6180-6197). */
    {
        u32 sx = 0, sy = 0;
        u32 sw = g.surfaces[target].w, sh = g.surfaces[target].h;
        const u32 h = rsx_dsp_reg(&g.rsx, M_SCISSOR_HORIZONTAL);
        const u32 v = rsx_dsp_reg(&g.rsx, M_SCISSOR_VERTICAL);
        const u32 gx = h & 0xFFFFu, gw = h >> 16;
        const u32 gy = v & 0xFFFFu, gh = v >> 16;
        if (gw > 0 && gh > 0) {
            u32 right = sx + sw, bottom = sy + sh;
            if (gx > sx) sx = gx;
            if (gy > sy) sy = gy;
            if (gx + gw < right)  right = gx + gw;
            if (gy + gh < bottom) bottom = gy + gh;
            sw = right > sx ? right - sx : 0;
            sh = bottom > sy ? bottom - sy : 0;
        }
        g.be->set_scissor(g.be->user, sx, sy, sw, sh);
    }
    /* Dynamic, and deliberately outside the pipeline key. */
    g.be->set_stencil_ref(g.be->user,
                          rsx_dsp_reg(&g.rsx, M_STENCIL_FUNC_REF) & 0xFFu);

    const u32 uploaded = indexed ? dc.n_verts : n_draw;
    g.be->draw(g.be->user, topology, dc.verts, uploaded, layout.stride,
               indexed ? g.indices : NULL, indexed ? n_draw : 0);
    /* Counted only when the draw ran the guest's OWN programs, which is what
     * the test hook means: a draw through the built-in pair is a draw, not
     * evidence that the decompile-translate-compile path worked. */
    if (!pipeline_is_fixed) g.guest_draws++;

    if (zslot != ENG_INVALID && rs.depth_test && rs.depth_write)
        g.zdepths[zslot].had_write = 1;
}

static void sink_clear(void* user, const rsx_dispatch* r, u32 mask)
{
    (void)user; (void)r;
    if (!g.ready) return;
    u32 targets[RSX_BE_MAX_COLOR_TARGETS];
    const u32 n_targets = eng_current_target_set(targets);
    if (!n_targets) return;

    if (mask & (RSX_CLEAR_COLOR_R | RSX_CLEAR_COLOR_G |
                RSX_CLEAR_COLOR_B | RSX_CLEAR_COLOR_A)) {
        const u32 c = rsx_dsp_clear_color(&g.rsx);
        const float rgba[4] = {
            (float)((c >> 16) & 0xFF) / 255.0f,
            (float)((c >>  8) & 0xFF) / 255.0f,
            (float)( c        & 0xFF) / 255.0f,
            (float)((c >> 24) & 0xFF) / 255.0f,
        };
        /* Every target the set names, not only A: a deferred pass clears its
         * whole G-buffer in one CLEAR_SURFACE, and B, C and D would otherwise
         * keep whatever the last frame left in them. */
        for (u32 i = 0; i < n_targets; i++)
            g.be->clear_color(g.be->user, g.surfaces[targets[i]].handle, rgba);
    }
    if (mask & (RSX_CLEAR_DEPTH | RSX_CLEAR_STENCIL)) {
        rsx_dsp_surface sf;
        rsx_dsp_get_surface(&g.rsx, &sf);
        const u32 zslot = eng_zdepth_get(sf.zeta_location, sf.zeta_offset,
                                         sf.clip_w, sf.clip_h);
        if (zslot == ENG_INVALID) return;
        u32 flags = 0;
        if (mask & RSX_CLEAR_DEPTH)   flags |= RSX_BE_CLEAR_DEPTH;
        if (mask & RSX_CLEAR_STENCIL) flags |= RSX_BE_CLEAR_STENCIL;
        /* ZSTENCIL_CLEAR_VALUE is Z24S8: depth24 << 8 | stencil8, with the
         * nv40 reset 0xFFFFFF00 seeded by rsx_dispatch_init, so a stream that
         * never writes it still clears to 1.0 / 0. */
        const u32 zs = rsx_dsp_reg(&g.rsx, M_ZSTENCIL_CLEAR);
        g.be->clear_depth_stencil(g.be->user, g.zdepths[zslot].handle, flags,
                                  zs ? (float)(zs >> 8) / 16777215.0f : 1.0f,
                                  (u8)(zs & 0xFFu));
        g.zdepths[zslot].cleared = 1;
        if (mask & RSX_CLEAR_DEPTH) {
            /* A clear invalidates the older published depth image; the next
             * texture consumer resolves the newly written pass exactly once. */
            g.zdepths[zslot].had_write = 0;
            g.zdepths[zslot].snapshot_valid = 0;
        }
    }
}

/* Resolve a flip's buffer id to a REGISTERED surface rather than whatever is
 * currently bound: the live target at that instant is often an offscreen
 * shadow or post-process surface, and copying it presents black despite the
 * scene's draws having executed (rsx_live_draw.c:7557-7570). */
static u32 eng_present_surface(u32 buffer_id)
{
    if (buffer_id < 8 && g.display_buffers[buffer_id].valid) {
        const eng_display_buffer* d = &g.display_buffers[buffer_id];
        for (u32 i = 0; i < g.n_surfaces; i++)
            if (g.surfaces[i].handle && g.surfaces[i].location == d->location &&
                g.surfaces[i].offset == d->offset)
                return i;
    }
    return eng_current_surface();
}

static void eng_present(u32 buffer_id)
{
    if (!g.ready) return;
    const u32 target = eng_present_surface(buffer_id);
    if (target == ENG_INVALID) return;
    static int frame_dump_env = -1;
    if (frame_dump_env < 0)
        frame_dump_env = getenv("PS3RECOMP_METAL_FRAME_DUMP") != NULL;
    if (frame_dump_env && g.frames % 120 == 0) {
        u32 current = eng_current_surface();
        fprintf(stderr, "[rsx capture] frame=%u buffer=%u selected=%u current=%u draws=%u surfaces=%u\n",
                g.frames, buffer_id, target, current, g.guest_draws, g.n_surfaces);
        for (u32 i = 0; i < g.n_surfaces; ++i)
            fprintf(stderr, "[rsx capture] surface %u loc=%u offset=%08X size=%ux%u handle=%u\n",
                    i, g.surfaces[i].location, g.surfaces[i].offset,
                    g.surfaces[i].w, g.surfaces[i].h, g.surfaces[i].handle);
    }
    g.last_present_surface = target;
    g.be->present(g.be->user, g.surfaces[target].handle);
    g.frames++;
    g.last_guest_draws = g.guest_draws;
    g.guest_draws = 0;
}

static void sink_flip(void* user, const rsx_dispatch* r, u32 arg)
{
    (void)user; (void)r;
    g.last_flip_buffer = arg & 7u;
    eng_present(g.last_flip_buffer);
}

/* ---- public API ---------------------------------------------------------- */

void rsx_draw_engine_set_backend(const rsx_draw_backend* backend)
{
    g.be = backend;
}

void rsx_draw_engine_set_default(int on)
{
    g.default_on = on;
}

int rsx_draw_engine_enabled(void)
{
    static int cached = -1;
    static int env_seen = 0;
    static int env_on = 0;
    if (cached >= 0) return g.be ? cached : 0;
    if (!env_seen) {
        const char* e = getenv("PS3RECOMP_RSX_ENGINE");
        env_seen = 1;
        if (e && *e) env_on = (strcmp(e, "dispatch") == 0) ? 1 : -1;
    }
    /* The environment is authoritative in both directions; without it the
     * backend's own default decides. Cached after the first backend has
     * registered, so the FIFO walker pays one compare. */
    const int on = env_on > 0 ? 1 : (env_on < 0 ? 0 : g.default_on);
    if (!g.be) return 0;
    cached = on;
    return cached;
}

int rsx_draw_engine_init(u32 width, u32 height)
{
    if (!g.be) return -1;
    g.width  = width  ? width  : 1280;
    g.height = height ? height : 720;
    g.vp_cb = (u8*)calloc(1, ENG_VP_CB_BYTES);
    if (!g.vp_cb) return -1;
    if (g.be->init && g.be->init(g.be->user, g.width, g.height) != 0) {
        free(g.vp_cb); g.vp_cb = NULL;
        return -1;
    }
    rsx_dispatch_sink sink;
    memset(&sink, 0, sizeof sink);
    sink.clear            = sink_clear;
    sink.begin            = sink_begin;
    sink.end              = sink_end;
    sink.draw_arrays      = sink_draw_arrays;
    sink.draw_index_array = sink_draw_index;
    sink.inline_array     = sink_inline_array;
    sink.flip             = sink_flip;
    rsx_dispatch_init(&g.rsx, &sink);
    g.ready = 1;
    fprintf(stderr, "[rsx engine] register-file draw engine up (%ux%u)\n",
            g.width, g.height);
    return 0;
}

void rsx_draw_engine_shutdown(void)
{
    if (!g.be) return;
    if (g.ready && g.be->submit_and_wait)
        g.be->submit_and_wait(g.be->user, RSX_BE_FLUSH_SHUTDOWN);
    for (u32 i = 0; i < g.n_textures; i++)
        if (g.textures[i].handle) g.be->texture_release(g.be->user, g.textures[i].handle);
    for (u32 i = 0; i < g.n_pipelines; i++)
        if (g.pipelines[i].handle) g.be->pipeline_release(g.be->user, g.pipelines[i].handle);
    for (u32 i = 0; i < g.n_surfaces; i++)
        if (g.surfaces[i].handle) g.be->color_target_release(g.be->user, g.surfaces[i].handle);
    for (u32 i = 0; i < g.n_zdepths; i++)
        if (g.zdepths[i].handle) g.be->depth_target_release(g.be->user, g.zdepths[i].handle);
    if (g.ready && g.be->shutdown) g.be->shutdown(g.be->user);

    rsx_draw_engine_set_guest_memory(NULL, NULL);
    free(dc.refs); free(dc.cuts); free(dc.verts);
    rsx_vertex_remap_destroy(&dc.ref_remap);
    memset(&dc, 0, sizeof dc);
    free(g.tex_staging); free(g.vp_cb); free(g.fp_cb); free(g.indices);
    const rsx_draw_backend* be = g.be;
    memset(&g, 0, sizeof g);
    g.be = be;
}

void rsx_draw_engine_method(u32 method, u32 arg)
{
    if (RSX_DE_UNLIKELY(!g.ready)) return;
    /* The subchannel is a binding slot, not an engine selector, and a title
     * whose SPU-built command lists bind NV4097 elsewhere would otherwise
     * store its state in the wrong register bank.  Standard NV4097 methods
     * (< 0x2000) strip the subchannel with & 0x1FFC.  Driver methods
     * (0xE9xx, 0xEBxx) encode the subchannel bits as part of the address;
     * preserve them with the wider mask. */
    u32 m = (method >= 0xE000u) ? (method & 0xFFFCu) : (method & 0x1FFCu);
    rsx_dispatch_method(&g.rsx, m, arg);
}

void rsx_draw_engine_set_display_buffer(u32 buffer_id, u32 location, u32 offset,
                                        u32 pitch, u32 width, u32 height)
{
    if (buffer_id >= 8) return;
    eng_display_buffer* d = &g.display_buffers[buffer_id];
    d->location = location;
    d->offset = offset;
    d->pitch = pitch;
    d->width = width;
    d->height = height;
    d->valid = width && height;
}

void rsx_draw_engine_flush(void)
{
    if (g.ready && g.be->submit_and_wait)
        g.be->submit_and_wait(g.be->user, RSX_BE_FLUSH_GUEST_REFERENCE);
}

void rsx_draw_engine_present(void)
{
    /* A host that drives the flip itself gets whichever buffer the guest's
     * own last flip named, and display buffer 0 before there has been one:
     * a runner that both consumes 0xE944 and calls here would otherwise
     * re-present a double-buffered title's OTHER scanout. Presenting twice is
     * harmless either way -- the engine never clears the surface, so a second
     * present just blits the same image again. */
    eng_present(g.last_flip_buffer);
}

void rsx_draw_engine_present_buffer(u32 buffer_id)
{
    g.last_flip_buffer = buffer_id & 7u;
    eng_present(g.last_flip_buffer);
}

u32 rsx_draw_engine_guest_draws(void)
{
    return g.last_guest_draws;
}

u32 rsx_draw_engine_readback_center(void)
{
    if (!g.ready || !g.be->readback) return 0;
    const u32 slot = g.last_present_surface;
    if (slot >= g.n_surfaces) return 0;
    const eng_surface* s = &g.surfaces[slot];
    if (!s->handle || s->fmt != RSX_BE_FMT_R8G8B8A8 || !s->w || !s->h) return 0;
    u8 px[4] = { 0, 0, 0, 0 };
    g.be->readback(g.be->user, s->handle, s->w / 2u, s->h / 2u, 1, 1, px, 4);
    /* Decoded rows are R,G,B,A; the guest's own clear colour is A8R8G8B8, and
     * a host comparing the two wants them in the same order. */
    return ((u32)px[3] << 24) | ((u32)px[0] << 16) |
           ((u32)px[1] << 8)  |  (u32)px[2];
}
