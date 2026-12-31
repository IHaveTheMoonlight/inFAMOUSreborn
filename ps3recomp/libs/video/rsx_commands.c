/*
 * ps3recomp - RSX Command Buffer Processor
 *
 * Parses NV47xx GPU methods from the command buffer and updates RSX state.
 * Dispatches to the registered graphics backend for actual rendering.
 *
 * Command buffer format (NV47xx FIFO):
 *   Each command is a 32-bit header followed by N data words.
 *   Header format: [31:29] type | [28:18] count | [17:13] subchannel | [12:2] method | [1:0] flags
 *
 *   Type 0 (increasing): method, method+4, method+8, ... for each data word
 *   Type 2 (non-increasing): same method repeated for each data word
 *   Type 1 (jump): jump to address in data
 *   Type 3 (call/return): call/return from subroutine
 */

#include "rsx_commands.h"
#include "ps3emu/blood_hybrid.h"
#include "ps3emu/milestone.h"   /* ps3_ms -- boot milestone log */
#include <stdio.h>
#include <stdlib.h>   /* getenv -- an implicit decl returns int, truncating the pointer */
#include "rsx_getenv_cache.h"   /* cached getenv() for hot paths (2026-10-04) */
#include <stddef.h>
#include <string.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif

/* Smallest valid tiled pitch >= size (RSX supports only specific pitches).
 * Routed through Pure-Blood when the RSX renderer module is active. */
u32 rsx_get_tiled_pitch_size(u32 size)
{
    u32 r = 0;
    if (!blood_hybrid_rsx_get_tiled_pitch_size(size, &r)) {
        static const u32 k_valid_pitches[] = {
            0x0200, 0x0300, 0x0400, 0x0500, 0x0600, 0x0700, 0x0800,
            0x0A00, 0x0C00, 0x0D00, 0x0E00, 0x1000, 0x1400, 0x1800,
            0x1A00, 0x1C00, 0x2000, 0x2800, 0x3000, 0x3400, 0x3800,
            0x4000, 0x5000, 0x6000, 0x6800, 0x7000, 0x8000, 0xA000,
            0xC000, 0xD000, 0xE000, 0x10000,
        };
        if (size) {
            for (size_t i = 0; i < sizeof(k_valid_pitches) / sizeof(k_valid_pitches[0]); i++) {
                if (k_valid_pitches[i] >= size) { r = k_valid_pitches[i]; break; }
            }
        }
    }
    return r;
}

/* Portable SIMD guards (cross-vendor: AMD / Intel / compatible / ARM64).
 * AVX2 is strictly gated by __AVX2__, SSE4.1 by __SSE4_1__, SSE2 by
 * __SSE2__ (baseline x86-64), NEON by an ARM64 target, with pure scalar
 * fallbacks everywhere else. */
#if (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX2__)
#include <immintrin.h>
#define RSX_CMD_AVX2  1
#define RSX_CMD_SSE41 1
#define RSX_CMD_SSE2  1
#elif (defined(_M_X64) || defined(__x86_64__)) && defined(__SSE4_1__)
#include <smmintrin.h>
#define RSX_CMD_SSE41 1
#define RSX_CMD_SSE2  1
#elif (defined(_M_X64) || defined(__x86_64__)) && (defined(__SSE2__) || defined(_M_X64))
#include <emmintrin.h>
#define RSX_CMD_SSE2  1
#endif

#if defined(_M_ARM64) || (defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__)))
#include <arm_neon.h>
#define RSX_CMD_NEON 1
#endif

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(offsetof(rsx_texture_state, offset) == 0, "tex.offset");
_Static_assert(offsetof(rsx_texture_state, format) == 4, "tex.format");
_Static_assert(offsetof(rsx_texture_state, address) == 8, "tex.address");
_Static_assert(offsetof(rsx_texture_state, control0) == 12, "tex.control0");
_Static_assert(offsetof(rsx_texture_state, control1) == 16, "tex.control1");
_Static_assert(offsetof(rsx_texture_state, filter) == 20, "tex.filter");
_Static_assert(offsetof(rsx_texture_state, image_rect) == 24, "tex.image_rect");
_Static_assert(offsetof(rsx_texture_state, border_color) == 28, "tex.border_color");
_Static_assert(offsetof(rsx_texture_state, control3) == 32, "tex.control3");
_Static_assert(sizeof(((rsx_state*)0)->vertex_constants[0]) == 16, "vconst vec4");
_Static_assert(sizeof(((rsx_state*)0)->vertex_data4f[0]) == 16, "vdata4f vec4");
#endif

#if defined(__GNUC__) || defined(__clang__)
#define RSX_FORCEINLINE __attribute__((always_inline)) inline
#define RSX_NOINLINE __attribute__((noinline))
#define RSX_LIKELY(x)   __builtin_expect(!!(x), 1)
#define RSX_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define RSX_INLINE_MEMCPY __builtin_memcpy
#elif defined(_MSC_VER)
#define RSX_FORCEINLINE __forceinline
#define RSX_NOINLINE __declspec(noinline)
#define RSX_LIKELY(x)   (x)
#define RSX_UNLIKELY(x) (x)
#define RSX_INLINE_MEMCPY memcpy
#else
#define RSX_FORCEINLINE inline
#define RSX_NOINLINE
#define RSX_LIKELY(x)   (x)
#define RSX_UNLIKELY(x) (x)
#define RSX_INLINE_MEMCPY memcpy
#endif

/* Zen 2 command-buffer fast path: on GCC/Clang AVX2 builds, pin
 * rsx_process_command_buffer to SSE4.1 without AVX (zero YMM registers and
 * zero vzeroupper transitions across draw/begin/blood_hybrid calls) while
 * keeping all small diff-copy helpers force-inlined via 128-bit vector
 * extensions. Bulk transform-constant / vertex-attribute uploads dispatch to
 * an outlined AVX2 helper so only large bursts pay one vzeroupper. MSVC,
 * clang-cl, -msse4.1, ARM64 NEON and scalar builds use the portable helpers. */
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
#define RSX_CMD_NOAVX_VEC 1
#define RSX_CMD_NOAVX __attribute__((target("sse4.1,no-avx")))
#else
#define RSX_CMD_NOAVX
#endif

#if defined(__GNUC__) || defined(__clang__)
#define RSX_CMD_AVX2_FN __attribute__((target("avx2")))
#define RSX_CMD_AVX2_NOINLINE __attribute__((noinline, target("avx2")))
#elif defined(_MSC_VER)
#define RSX_CMD_AVX2_FN
#define RSX_CMD_AVX2_NOINLINE __declspec(noinline)
#else
#define RSX_CMD_AVX2_FN
#define RSX_CMD_AVX2_NOINLINE
#endif
/* v33: set by the D3D12 backend when async vertex conversion is on; called before any
 * RSX-side write the guest can observe (labels, semaphores, reference, 2D transfers). */
void (*g_rsx_vtx_sync)(void) = 0;
volatile u32 g_rsx_vattr_gen = 1;   /* Wave 26: bumped on any vertex attrib / vertex_data4f / freq change */
int g_rsx_tex_b8_maybe = 0;         /* Wave 32: tracks whether D3D12 tex_bound may be 1 (last bound tex was B8 0x81) */
#include "../../runtime/memory/vm.h"    /* VM_HLE_INJECT_BASE */

/* ---------------------------------------------------------------------------
 * Global backend
 * -----------------------------------------------------------------------*/

static rsx_backend* s_backend = NULL;

/* Last NV406E_SET_REFERENCE value seen in the FIFO. The title writes a
 * reference then spins on the GCM control register's `ref` field until the RSX
 * reports it as reached; cellGcmSys mirrors this into the guest control
 * register after each drain so those waits (cellGcmFinish / wait-label) unblock. */
u32 g_rsx_last_reference = 0;

void rsx_set_backend(rsx_backend* backend)
{
    s_backend = backend;
}

rsx_backend* rsx_get_backend(void)
{
    return s_backend;
}

/* ---------------------------------------------------------------------------
 * State initialization
 * -----------------------------------------------------------------------*/

void rsx_state_init(rsx_state* state)
{
    memset(state, 0, sizeof(rsx_state));
    /* RSX reset value for the constant vertex attributes is (0,0,0,1); a zeroed
     * struct would leave w at 0. */
    for (int _i = 0; _i < RSX_MAX_VERTEX_ATTRIBS; _i++)
        state->vertex_data4f[_i][3] = 1.0f;

    /* Default viewport */
    state->viewport_w = 1280;
    state->viewport_h = 720;
    state->clip_min = 0.0f;
    state->clip_max = 1.0f;
    state->depth_bounds_min = 0.0f;   /* v35 */
    state->depth_bounds_max = 1.0f;

    /* Default scissor */
    state->scissor_w = 4096;
    state->scissor_h = 4096;

    /* Default depth */
    state->depth_func = 1; /* LESS */
    state->depth_mask = 1;

    /* Default cull */
    state->cull_face = 1; /* BACK */
    state->front_face = 0; /* CW */

    /* Default color mask: all channels writable (A|R|G|B) */
    state->color_mask = 0x01010101;

    /* Default stencil: sensible initial values */
    state->stencil_func = 0x0207; /* ALWAYS */
    state->stencil_ref = 0;
    state->stencil_mask = 0xFF;
    state->stencil_op_fail = 0x1E00;  /* KEEP */
    state->stencil_op_zfail = 0x1E00; /* KEEP */
    state->stencil_op_zpass = 0x1E00; /* KEEP */
    state->stencil_wmask = 0xFF; state->bstencil_wmask = 0xFF; state->bstencil_func = 0x0207;
    state->bstencil_mask = 0xFF; state->bstencil_op_fail = state->bstencil_op_zfail = state->bstencil_op_zpass = 0x1E00;

    /* Default alpha test */
    state->alpha_func = 0x0207; /* ALWAYS */
    state->alpha_ref = 0;

    /* Default shader control: 32-bit colour exports (r0..) -- matches every
     * title that never programs the register. */
    state->shader_control = CELL_GCM_SHADER_CONTROL_32_BITS_EXPORTS;

    /* Mark everything dirty */
    state->surface_dirty = 1;
    state->viewport_dirty = 1;
    state->blend_dirty = 1;
    state->depth_dirty = 1;
    state->stencil_dirty = 1;
    state->texture_dirty = 1;
    state->texture_dirty_mask = 0xFFFFu;
    state->vertex_dirty = 1;
    state->color_mask_dirty = 1;
    state->alpha_dirty = 1;
    state->shader_dirty = 1;
}

/* ---------------------------------------------------------------------------
 * Method processing
 * -----------------------------------------------------------------------*/

static int s_surfdbg_on = -1;
static int s_rtt_dump_on = -1;

#if defined(__GNUC__) || defined(__clang__)
#define RSX_COLD_NOINLINE __attribute__((noinline, cold))
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
#define RSX_CMD_NOAVX_COLD_NOINLINE __attribute__((noinline, cold, target("sse4.1,no-avx")))
#else
#define RSX_CMD_NOAVX_COLD_NOINLINE __attribute__((noinline, cold))
#endif
#elif defined(_MSC_VER)
#define RSX_COLD_NOINLINE __declspec(noinline)
#define RSX_CMD_NOAVX_COLD_NOINLINE __declspec(noinline)
#else
#define RSX_COLD_NOINLINE
#define RSX_CMD_NOAVX_COLD_NOINLINE
#endif

static RSX_COLD_NOINLINE void rsx_log_surf_aoff(u32 data)
{
    if (s_surfdbg_on < 0) s_surfdbg_on = getenv("SURFDBG") ? 1 : 0;
    if (!s_surfdbg_on) return;
    static unsigned _seen[32];
    static int _n = 0;
    if (_n >= 32) return;
    for (int k = 0; k < _n; k++) if (_seen[k] == data) return;
    _seen[_n++] = data;
    fprintf(stderr, "[SURF] color offset -> 0x%08X%c", data, 10);
}

static RSX_COLD_NOINLINE void rsx_log_color_target(u32 data, const rsx_state* state)
{
    static int _ct = 0;
    if (_ct >= 24) return;
    if (s_rtt_dump_on < 0) s_rtt_dump_on = getenv("RTT_DUMP") ? 1 : 0;
    if (!s_rtt_dump_on) return;
    _ct++;
    fprintf(stderr, "[RSXCT] color_target=0x%X offA=0x%X offB=0x%X offC=0x%X offD=0x%X%s",
            data, state->surface_color_offset[0], state->surface_color_offset[1],
            state->surface_color_offset[2], state->surface_color_offset[3], "\n");
}

static RSX_FORCEINLINE RSX_CMD_NOAVX int process_surface_method(rsx_state* state, u32 method, u32 data)
{
    switch (method) {
    case NV4097_SET_SURFACE_FORMAT:
        if (state->surface_format != data) {
            state->surface_format = data;
            state->surface_dirty = 1;
        }
        return 0;
    case NV4097_SET_SURFACE_CLIP_HORIZONTAL: {
        const u32 sx = data & 0xFFFFu;
        const u32 sw = (data >> 16) & 0xFFFFu;
        if (state->surface_clip_x != sx || state->surface_clip_w != sw) {
            state->surface_clip_x = sx;
            state->surface_clip_w = sw;
            state->surface_dirty = 1;
        }
        return 0;
    }
    case NV4097_SET_SURFACE_CLIP_VERTICAL: {
        const u32 sy = data & 0xFFFFu;
        const u32 sh = (data >> 16) & 0xFFFFu;
        if (state->surface_clip_y != sy || state->surface_clip_h != sh) {
            state->surface_clip_y = sy;
            state->surface_clip_h = sh;
            state->surface_dirty = 1;
        }
        return 0;
    }
    case NV4097_SET_SURFACE_COLOR_AOFFSET: {
        const int chg = (state->surface_color_offset[0] != data);
        if (chg) {
            state->surface_color_offset[0] = data;
            state->surface_dirty = 1;
        }
        if (RSX_UNLIKELY(s_surfdbg_on != 0 && (s_surfdbg_on < 0 || chg))) rsx_log_surf_aoff(data);
        return 0;
    }
    case NV4097_SET_SURFACE_COLOR_BOFFSET:
        if (state->surface_color_offset[1] != data) {
            state->surface_color_offset[1] = data;
            state->surface_dirty = 1;
        }
        return 0;
    case NV4097_SET_SURFACE_COLOR_COFFSET:
        if (state->surface_color_offset[2] != data) {
            state->surface_color_offset[2] = data;
            state->surface_dirty = 1;
        }
        return 0;
    case NV4097_SET_SURFACE_COLOR_DOFFSET:
        if (state->surface_color_offset[3] != data) {
            state->surface_color_offset[3] = data;
            state->surface_dirty = 1;
        }
        return 0;
    case NV4097_SET_SURFACE_ZETA_OFFSET:
        if (state->surface_zeta_offset != data) {
            state->surface_zeta_offset = data;
            state->surface_dirty = 1;
        }
        return 0;
    case NV4097_SET_SURFACE_COLOR_TARGET:
        if (RSX_UNLIKELY(s_rtt_dump_on != 0)) rsx_log_color_target(data, state);
        if (state->color_target != data) {
            state->color_target = data;
            state->surface_dirty = 1;
        }
        return 0;
    case NV4097_SET_SURFACE_PITCH_A:
        if (state->surface_color_pitch[0] != data) state->surface_color_pitch[0] = data;
        return 0;
    case NV4097_SET_SURFACE_PITCH_B:
        if (state->surface_color_pitch[1] != data) state->surface_color_pitch[1] = data;
        return 0;
    case NV4097_SET_SURFACE_PITCH_C:
        if (state->surface_color_pitch[2] != data) state->surface_color_pitch[2] = data;
        return 0;
    case NV4097_SET_SURFACE_PITCH_D:
        if (state->surface_color_pitch[3] != data) state->surface_color_pitch[3] = data;
        return 0;
    case NV4097_SET_SURFACE_PITCH_Z:
        if (state->surface_zeta_pitch != data) state->surface_zeta_pitch = data;
        return 0;
    default:
        return -1;
    }
}

/* ---------------------------------------------------------------------------
 * Portable SIMD state-diff helpers (AVX2 / SSE4.1 / SSE2 / NEON / scalar)
 * -----------------------------------------------------------------------*/

#if defined(RSX_CMD_SSE2) || defined(RSX_CMD_NEON)
static const u8 s_rsx_pop4[16] = { 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4 };
static RSX_FORCEINLINE RSX_CMD_NOAVX u32 rsx_popcount4(u32 x)
{
    return s_rsx_pop4[x & 0xFu];
}
#endif

static RSX_FORCEINLINE RSX_CMD_NOAVX u32 rsx_ctz32(u32 x)
{
#if defined(__GNUC__) || defined(__clang__)
    return (u32)__builtin_ctz(x);
#elif defined(_MSC_VER)
    unsigned long i;
    _BitScanForward(&i, (unsigned long)x);
    return (u32)i;
#else
    u32 n = 0;
    while ((x & 1u) == 0u) { x >>= 1; n++; }
    return n;
#endif
}

static RSX_FORCEINLINE RSX_CMD_NOAVX u32 rsx_clz32(u32 x)
{
#if defined(__GNUC__) || defined(__clang__)
    return (u32)__builtin_clz(x);
#elif defined(_MSC_VER)
    unsigned long i;
    _BitScanReverse(&i, (unsigned long)x);
    return 31u - (u32)i;
#else
    u32 n = 0;
    while ((x & 0x80000000u) == 0u) { x <<= 1; n++; }
    return n;
#endif
}

static RSX_FORCEINLINE RSX_CMD_NOAVX int rsx_store_f32_bits_if_changed(float* dst, u32 data)
{
    u32 old_bits;
    RSX_INLINE_MEMCPY(&old_bits, dst, 4u);
    if (old_bits == data)
        return 0;
    RSX_INLINE_MEMCPY(dst, &data, 4u);
    return 1;
}

static RSX_FORCEINLINE RSX_CMD_NOAVX void rsx_tconst_mark_span(rsx_state* state, u32 s0, u32 s1)
{
    if (!state->vertex_constants_dirty) {
        state->vertex_constants_lo = s0;
        state->vertex_constants_hi = s1;
        state->vertex_constants_dirty = 1;
    } else {
        if (s0 < state->vertex_constants_lo) state->vertex_constants_lo = s0;
        if (s1 > state->vertex_constants_hi) state->vertex_constants_hi = s1;
    }
}

/* Write one vertex constant word with exact raw-bit compare semantics and
 * widen the pending dirty slot span only when the stored bits changed. */
static RSX_FORCEINLINE RSX_CMD_NOAVX void rsx_tconst_store_word(rsx_state* state, u32 slot, u32 lane, u32 data)
{
    u8* const dst = (u8*)state->vertex_constants + ((size_t)slot * 16u) + (size_t)lane * 4u;
    u32 old_bits;
    RSX_INLINE_MEMCPY(&old_bits, dst, 4u);
    if (old_bits == data)
        return;
    RSX_INLINE_MEMCPY(dst, &data, 4u);
    rsx_tconst_mark_span(state, slot, slot);
}

#ifdef RSX_CMD_AVX2
/* Popcount of an 8-bit mask via the shared 16-entry nibble table. */
static RSX_FORCEINLINE RSX_CMD_NOAVX u32 rsx_popcount8(u32 x)
{
    return s_rsx_pop4[x & 0xFu] + s_rsx_pop4[(x >> 4) & 0xFu];
}

/* 32-byte AVX2 diff-copy core (per-word compare + movemask, exact
 * changed-word count). Kept as a target("avx2") always_inline body so the
 * command-buffer no-AVX caller can pull it in through one outlined wrapper. */
static RSX_FORCEINLINE RSX_CMD_AVX2_FN int rsx_diff_copy_bytes_u32_avx2_body(u8* dst, const u32* src, u32 n)
{
    int chg = 0;
    u32 k = 0;
    for (; k + 16u <= n; k += 16u) {
        const __m256i nv0 = _mm256_loadu_si256((const __m256i*)(src + k));
        const __m256i ov0 = _mm256_loadu_si256((const __m256i*)(dst + k * 4u));
        const u32 eqm0 = (u32)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(nv0, ov0)));
        if (eqm0 != 0xFFu) {
            _mm256_storeu_si256((__m256i*)(dst + k * 4u), nv0);
            chg += (int)(8u - rsx_popcount8(eqm0));
        }
        const __m256i nv1 = _mm256_loadu_si256((const __m256i*)(src + k + 8u));
        const __m256i ov1 = _mm256_loadu_si256((const __m256i*)(dst + (k + 8u) * 4u));
        const u32 eqm1 = (u32)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(nv1, ov1)));
        if (eqm1 != 0xFFu) {
            _mm256_storeu_si256((__m256i*)(dst + (k + 8u) * 4u), nv1);
            chg += (int)(8u - rsx_popcount8(eqm1));
        }
    }
    for (; k + 8u <= n; k += 8u) {
        const __m256i nv = _mm256_loadu_si256((const __m256i*)(src + k));
        const __m256i ov = _mm256_loadu_si256((const __m256i*)(dst + k * 4u));
        const u32 eqm = (u32)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(nv, ov)));
        if (eqm != 0xFFu) {
            _mm256_storeu_si256((__m256i*)(dst + k * 4u), nv);
            chg += (int)(8u - rsx_popcount8(eqm));
        }
    }
    for (; k + 4u <= n; k += 4u) {
        const __m128i nv = _mm_loadu_si128((const __m128i*)(src + k));
        const __m128i ov = _mm_loadu_si128((const __m128i*)(dst + k * 4u));
        const u32 eqm = (u32)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(nv, ov)));
        if (eqm != 0xFu) {
            _mm_storeu_si128((__m128i*)(dst + k * 4u), nv);
            chg += (int)(4u - rsx_popcount4(eqm));
        }
    }
    for (; k < n; k++) {
        u32 old_bits;
        memcpy(&old_bits, dst + k * 4u, 4);
        if (old_bits != src[k]) {
            memcpy(dst + k * 4u, &src[k], 4);
            chg++;
        }
    }
    return chg;
}

static RSX_FORCEINLINE RSX_CMD_AVX2_FN void rsx_diff_copy_tconst_avx2_body(rsx_state* state, u32 base, const u32* src, u32 n)
{
    if (n == 0u)
        return;
    u8* const dst = (u8*)state->vertex_constants + (size_t)base * 4u;
    const u32 s_first = base >> 2;
    const u32 s_last  = (base + n - 1u) >> 2;
    if (state->vertex_constants_dirty &&
        s_first >= state->vertex_constants_lo && s_last <= state->vertex_constants_hi) {
        u32 k = 0;
        for (; k + 16u <= n; k += 16u) {
            _mm256_storeu_si256((__m256i*)(dst + k * 4u), _mm256_loadu_si256((const __m256i*)(src + k)));
            _mm256_storeu_si256((__m256i*)(dst + (k + 8u) * 4u), _mm256_loadu_si256((const __m256i*)(src + k + 8u)));
        }
        for (; k + 8u <= n; k += 8u)
            _mm256_storeu_si256((__m256i*)(dst + k * 4u), _mm256_loadu_si256((const __m256i*)(src + k)));
        for (; k + 4u <= n; k += 4u)
            _mm_storeu_si128((__m128i*)(dst + k * 4u), _mm_loadu_si128((const __m128i*)(src + k)));
        const u32 rem = n - k;
        if (rem) {
            memcpy(dst + k * 4u, src + k, 4);
            if (rem > 1u) {
                memcpy(dst + (k + 1u) * 4u, src + k + 1u, 4);
                if (rem > 2u)
                    memcpy(dst + (k + 2u) * 4u, src + k + 2u, 4);
            }
        }
        return;
    }
    u32 k = 0, first_k = n, last_k = 0, first_mask = 0u, last_mask = 0u;
    for (; k + 16u <= n; k += 16u) {
        const __m256i nv0 = _mm256_loadu_si256((const __m256i*)(src + k));
        const __m256i ov0 = _mm256_loadu_si256((const __m256i*)(dst + k * 4u));
        const u32 eqm0 = (u32)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(nv0, ov0)));
        if (eqm0 != 0xFFu) {
            const u32 neq = eqm0 ^ 0xFFu;
            _mm256_storeu_si256((__m256i*)(dst + k * 4u), nv0);
            if (first_k == n) { first_k = k; first_mask = neq; }
            last_k = k;
            last_mask = neq;
        }
        const u32 k1 = k + 8u;
        const __m256i nv1 = _mm256_loadu_si256((const __m256i*)(src + k1));
        const __m256i ov1 = _mm256_loadu_si256((const __m256i*)(dst + k1 * 4u));
        const u32 eqm1 = (u32)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(nv1, ov1)));
        if (eqm1 != 0xFFu) {
            const u32 neq = eqm1 ^ 0xFFu;
            _mm256_storeu_si256((__m256i*)(dst + k1 * 4u), nv1);
            if (first_k == n) { first_k = k1; first_mask = neq; }
            last_k = k1;
            last_mask = neq;
        }
    }
    for (; k + 8u <= n; k += 8u) {
        const __m256i nv = _mm256_loadu_si256((const __m256i*)(src + k));
        const __m256i ov = _mm256_loadu_si256((const __m256i*)(dst + k * 4u));
        const u32 eqm = (u32)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(nv, ov)));
        if (eqm != 0xFFu) {
            const u32 neq = eqm ^ 0xFFu;
            _mm256_storeu_si256((__m256i*)(dst + k * 4u), nv);
            if (first_k == n) { first_k = k; first_mask = neq; }
            last_k = k;
            last_mask = neq;
        }
    }
    for (; k + 4u <= n; k += 4u) {
        const __m128i nv = _mm_loadu_si128((const __m128i*)(src + k));
        const __m128i ov = _mm_loadu_si128((const __m128i*)(dst + k * 4u));
        const u32 eqm = (u32)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(nv, ov)));
        if (eqm != 0xFu) {
            const u32 neq = eqm ^ 0xFu;
            _mm_storeu_si128((__m128i*)(dst + k * 4u), nv);
            if (first_k == n) { first_k = k; first_mask = neq; }
            last_k = k;
            last_mask = neq;
        }
    }
    const u32 rem = n - k;
    if (rem) {
        u32 old_bits;
        memcpy(&old_bits, dst + k * 4u, 4);
        if (old_bits != src[k]) {
            memcpy(dst + k * 4u, &src[k], 4);
            if (first_k == n) { first_k = k; first_mask = 1u; }
            last_k = k; last_mask = 1u;
        }
        if (rem > 1u) {
            const u32 k1 = k + 1u;
            memcpy(&old_bits, dst + k1 * 4u, 4);
            if (old_bits != src[k1]) {
                memcpy(dst + k1 * 4u, &src[k1], 4);
                if (first_k == n) { first_k = k1; first_mask = 1u; }
                last_k = k1; last_mask = 1u;
            }
            if (rem > 2u) {
                const u32 k2 = k + 2u;
                memcpy(&old_bits, dst + k2 * 4u, 4);
                if (old_bits != src[k2]) {
                    memcpy(dst + k2 * 4u, &src[k2], 4);
                    if (first_k == n) { first_k = k2; first_mask = 1u; }
                    last_k = k2; last_mask = 1u;
                }
            }
        }
    }
    if (first_k < n) {
        const u32 s0 = (base + first_k + (u32)rsx_ctz32(first_mask)) >> 2;
        const u32 s1 = (base + last_k + (31u - (u32)rsx_clz32(last_mask))) >> 2;
        rsx_tconst_mark_span(state, s0, s1);
    }
}
#endif /* RSX_CMD_AVX2 */

#ifdef RSX_CMD_NEON
static const u32 s_rsx_neon_w[4] = { 1u, 2u, 4u, 8u };
static RSX_FORCEINLINE RSX_CMD_NOAVX u32 rsx_neon_eqmask4(uint32x4_t eq)
{
    const uint32x4_t bits = vshrq_n_u32(eq, 31);
    return vaddvq_u32(vmulq_u32(bits, vld1q_u32(s_rsx_neon_w)));
}
#endif

#ifndef RSX_CMD_NOAVX_VEC
static RSX_FORCEINLINE int rsx_diff_copy_bytes_u32(u8* dst, const u32* src, u32 n)
{
#ifdef RSX_CMD_AVX2
    return rsx_diff_copy_bytes_u32_avx2_body(dst, src, n);
#else
    int chg = 0;
    u32 k = 0;
#ifdef RSX_CMD_SSE2
    for (; k + 8u <= n; k += 8u) {
        const __m128i nv0 = _mm_loadu_si128((const __m128i*)(src + k));
        const __m128i ov0 = _mm_loadu_si128((const __m128i*)(dst + k * 4u));
        const u32 eqm0 = (u32)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(nv0, ov0)));
        if (eqm0 != 0xFu) {
            _mm_storeu_si128((__m128i*)(dst + k * 4u), nv0);
            chg += (int)(4u - rsx_popcount4(eqm0));
        }
        const __m128i nv1 = _mm_loadu_si128((const __m128i*)(src + k + 4u));
        const __m128i ov1 = _mm_loadu_si128((const __m128i*)(dst + (k + 4u) * 4u));
        const u32 eqm1 = (u32)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(nv1, ov1)));
        if (eqm1 != 0xFu) {
            _mm_storeu_si128((__m128i*)(dst + (k + 4u) * 4u), nv1);
            chg += (int)(4u - rsx_popcount4(eqm1));
        }
    }
    for (; k + 4u <= n; k += 4u) {
        const __m128i nv = _mm_loadu_si128((const __m128i*)(src + k));
        const __m128i ov = _mm_loadu_si128((const __m128i*)(dst + k * 4u));
        /* One compare + movemask serves both the unchanged test and the
         * changed-word count (no extra compare on the changed path). */
        const u32 eqm = (u32)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(nv, ov)));
        if (eqm != 0xFu) {
            _mm_storeu_si128((__m128i*)(dst + k * 4u), nv);
            chg += (int)(4u - rsx_popcount4(eqm));
        }
    }
#elif defined(RSX_CMD_NEON)
    for (; k + 8u <= n; k += 8u) {
        const uint32x4_t nv0 = vld1q_u32(src + k);
        const uint32x4_t ov0 = vld1q_u32((const u32*)(dst + k * 4u));
        const uint32x4_t eq0 = vceqq_u32(nv0, ov0);
        if (vminvq_u32(eq0) != 0xFFFFFFFFu) {
            vst1q_u32((u32*)(dst + k * 4u), nv0);
            chg += (int)(4u - rsx_popcount4(rsx_neon_eqmask4(eq0)));
        }
        const uint32x4_t nv1 = vld1q_u32(src + k + 4u);
        const uint32x4_t ov1 = vld1q_u32((const u32*)(dst + (k + 4u) * 4u));
        const uint32x4_t eq1 = vceqq_u32(nv1, ov1);
        if (vminvq_u32(eq1) != 0xFFFFFFFFu) {
            vst1q_u32((u32*)(dst + (k + 4u) * 4u), nv1);
            chg += (int)(4u - rsx_popcount4(rsx_neon_eqmask4(eq1)));
        }
    }
    for (; k + 4u <= n; k += 4u) {
        const uint32x4_t nv = vld1q_u32(src + k);
        const uint32x4_t ov = vld1q_u32((const u32*)(dst + k * 4u));
        const uint32x4_t eq = vceqq_u32(nv, ov);
        if (vminvq_u32(eq) != 0xFFFFFFFFu) {
            vst1q_u32((u32*)(dst + k * 4u), nv);
            chg += (int)(4u - rsx_popcount4(rsx_neon_eqmask4(eq)));
        }
    }
#endif
    for (; k < n; k++) {
        u32 old_bits;
        memcpy(&old_bits, dst + k * 4u, 4);
        if (old_bits != src[k]) {
            memcpy(dst + k * 4u, &src[k], 4);
            chg++;
        }
    }
    return chg;
#endif
}

static RSX_FORCEINLINE int rsx_diff_copy_tex8(rsx_texture_state* tex, const u32* src)
{
    u32* const dst = &tex->offset;
#ifdef RSX_CMD_AVX2
    const __m256i nv = _mm256_loadu_si256((const __m256i*)src);
    const __m256i ov = _mm256_loadu_si256((const __m256i*)dst);
    const __m256i diff = _mm256_xor_si256(nv, ov);
    if (_mm256_testz_si256(diff, diff))
        return 0;
    _mm256_storeu_si256((__m256i*)dst, nv);
    return 1;
#elif defined(RSX_CMD_SSE41)
    const __m128i nv0 = _mm_loadu_si128((const __m128i*)src);
    const __m128i nv1 = _mm_loadu_si128((const __m128i*)(src + 4));
    const __m128i ov0 = _mm_loadu_si128((const __m128i*)dst);
    const __m128i ov1 = _mm_loadu_si128((const __m128i*)(dst + 4));
    const __m128i diff = _mm_or_si128(_mm_xor_si128(nv0, ov0), _mm_xor_si128(nv1, ov1));
    if (_mm_testz_si128(diff, diff))
        return 0;
    _mm_storeu_si128((__m128i*)dst, nv0);
    _mm_storeu_si128((__m128i*)(dst + 4), nv1);
    return 1;
#elif defined(RSX_CMD_SSE2)
    const __m128i nv0 = _mm_loadu_si128((const __m128i*)src);
    const __m128i nv1 = _mm_loadu_si128((const __m128i*)(src + 4));
    const __m128i ov0 = _mm_loadu_si128((const __m128i*)dst);
    const __m128i ov1 = _mm_loadu_si128((const __m128i*)(dst + 4));
    const __m128i diff = _mm_or_si128(_mm_xor_si128(nv0, ov0), _mm_xor_si128(nv1, ov1));
    if (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(diff, _mm_setzero_si128()))) == 0xF)
        return 0;
    _mm_storeu_si128((__m128i*)dst, nv0);
    _mm_storeu_si128((__m128i*)(dst + 4), nv1);
    return 1;
#elif defined(RSX_CMD_NEON)
    const uint32x4_t nv0 = vld1q_u32(src);
    const uint32x4_t nv1 = vld1q_u32(src + 4);
    const uint32x4_t ov0 = vld1q_u32(dst);
    const uint32x4_t ov1 = vld1q_u32(dst + 4);
    const uint32x4_t eq = vandq_u32(vceqq_u32(nv0, ov0), vceqq_u32(nv1, ov1));
    if (vminvq_u32(eq) == 0xFFFFFFFFu)
        return 0;
    vst1q_u32(dst, nv0);
    vst1q_u32(dst + 4, nv1);
    return 1;
#else
    int chg = 0;
    for (u32 k = 0; k < 8u; k++) {
        if (dst[k] != src[k]) {
            dst[k] = src[k];
            chg = 1;
        }
    }
    return chg;
#endif
}

/* Blind copy of one full 8-word fragment texture unit (used once the unit is
 * already dirty, where change detection would only report a guaranteed rebuild). */
static RSX_FORCEINLINE void rsx_store_tex8(rsx_texture_state* tex, const u32* src)
{
    u32* const dst = &tex->offset;
#ifdef RSX_CMD_AVX2
    _mm256_storeu_si256((__m256i*)dst, _mm256_loadu_si256((const __m256i*)src));
#elif defined(RSX_CMD_SSE2)
    _mm_storeu_si128((__m128i*)dst, _mm_loadu_si128((const __m128i*)src));
    _mm_storeu_si128((__m128i*)(dst + 4), _mm_loadu_si128((const __m128i*)(src + 4)));
#elif defined(RSX_CMD_NEON)
    vst1q_u32(dst, vld1q_u32(src));
    vst1q_u32(dst + 4, vld1q_u32(src + 4));
#else
    memcpy(dst, src, 8u * sizeof(u32));
#endif
}

static RSX_FORCEINLINE void rsx_diff_copy_tconst(rsx_state* state, u32 base, const u32* src, u32 n)
{
#ifdef RSX_CMD_AVX2
    rsx_diff_copy_tconst_avx2_body(state, base, src, n);
#else
    if (n == 0u)
        return;
    u8* const dst = (u8*)state->vertex_constants + (size_t)base * 4u;
    const u32 s_first = base >> 2;
    const u32 s_last  = (base + n - 1u) >> 2;
    /* Already inside the dirty slot span: blind inline SIMD copy with zero old-value loads/compares. */
    if (state->vertex_constants_dirty &&
        s_first >= state->vertex_constants_lo && s_last <= state->vertex_constants_hi) {
        u32 k = 0;
#ifdef RSX_CMD_SSE2
        for (; k + 8u <= n; k += 8u) {
            _mm_storeu_si128((__m128i*)(dst + k * 4u), _mm_loadu_si128((const __m128i*)(src + k)));
            _mm_storeu_si128((__m128i*)(dst + (k + 4u) * 4u), _mm_loadu_si128((const __m128i*)(src + k + 4u)));
        }
        for (; k + 4u <= n; k += 4u)
            _mm_storeu_si128((__m128i*)(dst + k * 4u), _mm_loadu_si128((const __m128i*)(src + k)));
#elif defined(RSX_CMD_NEON)
        for (; k + 8u <= n; k += 8u) {
            vst1q_u32((u32*)(dst + k * 4u), vld1q_u32(src + k));
            vst1q_u32((u32*)(dst + (k + 4u) * 4u), vld1q_u32(src + k + 4u));
        }
        for (; k + 4u <= n; k += 4u)
            vst1q_u32((u32*)(dst + k * 4u), vld1q_u32(src + k));
#else
        for (; k < n; k++)
            memcpy(dst + k * 4u, src + k, 4);
#endif
        const u32 rem = n - k;
        if (rem) {
            memcpy(dst + k * 4u, src + k, 4);
            if (rem > 1u) {
                memcpy(dst + (k + 1u) * 4u, src + (k + 1u), 4);
                if (rem > 2u)
                    memcpy(dst + (k + 2u) * 4u, src + (k + 2u), 4);
            }
        }
        return;
    }
    u32 k = 0, first_k = n, last_k = 0, first_mask = 0u, last_mask = 0u;
#ifdef RSX_CMD_SSE2
    for (; k + 8u <= n; k += 8u) {
        const __m128i nv0 = _mm_loadu_si128((const __m128i*)(src + k));
        const __m128i ov0 = _mm_loadu_si128((const __m128i*)(dst + k * 4u));
        const u32 eqm0 = (u32)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(nv0, ov0)));
        if (eqm0 != 0xFu) {
            const u32 neq = eqm0 ^ 0xFu;
            _mm_storeu_si128((__m128i*)(dst + k * 4u), nv0);
            if (first_k == n) { first_k = k; first_mask = neq; }
            last_k = k; last_mask = neq;
        }
        const u32 k1 = k + 4u;
        const __m128i nv1 = _mm_loadu_si128((const __m128i*)(src + k1));
        const __m128i ov1 = _mm_loadu_si128((const __m128i*)(dst + k1 * 4u));
        const u32 eqm1 = (u32)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(nv1, ov1)));
        if (eqm1 != 0xFu) {
            const u32 neq = eqm1 ^ 0xFu;
            _mm_storeu_si128((__m128i*)(dst + k1 * 4u), nv1);
            if (first_k == n) { first_k = k1; first_mask = neq; }
            last_k = k1; last_mask = neq;
        }
    }
    for (; k + 4u <= n; k += 4u) {
        const __m128i nv = _mm_loadu_si128((const __m128i*)(src + k));
        const __m128i ov = _mm_loadu_si128((const __m128i*)(dst + k * 4u));
        const u32 eqm = (u32)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(nv, ov)));
        if (eqm != 0xFu) {
            const u32 neq = eqm ^ 0xFu;
            _mm_storeu_si128((__m128i*)(dst + k * 4u), nv);
            if (first_k == n) { first_k = k; first_mask = neq; }
            last_k = k; last_mask = neq;
        }
    }
#elif defined(RSX_CMD_NEON)
    for (; k + 8u <= n; k += 8u) {
        const uint32x4_t nv0 = vld1q_u32(src + k);
        const uint32x4_t ov0 = vld1q_u32((const u32*)(dst + k * 4u));
        const uint32x4_t eq0 = vceqq_u32(nv0, ov0);
        if (vminvq_u32(eq0) != 0xFFFFFFFFu) {
            const u32 neq = rsx_neon_eqmask4(eq0) ^ 0xFu;
            vst1q_u32((u32*)(dst + k * 4u), nv0);
            if (first_k == n) { first_k = k; first_mask = neq; }
            last_k = k; last_mask = neq;
        }
        const u32 k1 = k + 4u;
        const uint32x4_t nv1 = vld1q_u32(src + k1);
        const uint32x4_t ov1 = vld1q_u32((const u32*)(dst + k1 * 4u));
        const uint32x4_t eq1 = vceqq_u32(nv1, ov1);
        if (vminvq_u32(eq1) != 0xFFFFFFFFu) {
            const u32 neq = rsx_neon_eqmask4(eq1) ^ 0xFu;
            vst1q_u32((u32*)(dst + k1 * 4u), nv1);
            if (first_k == n) { first_k = k1; first_mask = neq; }
            last_k = k1; last_mask = neq;
        }
    }
    for (; k + 4u <= n; k += 4u) {
        const uint32x4_t nv = vld1q_u32(src + k);
        const uint32x4_t ov = vld1q_u32((const u32*)(dst + k * 4u));
        const uint32x4_t eq = vceqq_u32(nv, ov);
        if (vminvq_u32(eq) != 0xFFFFFFFFu) {
            const u32 neq = rsx_neon_eqmask4(eq) ^ 0xFu;
            vst1q_u32((u32*)(dst + k * 4u), nv);
            if (first_k == n) { first_k = k; first_mask = neq; }
            last_k = k; last_mask = neq;
        }
    }
#else
    for (; k < n; k++) {
        u32 old_bits;
        memcpy(&old_bits, dst + k * 4u, 4);
        if (old_bits != src[k]) {
            memcpy(dst + k * 4u, &src[k], 4);
            if (first_k == n) { first_k = k; first_mask = 1u; }
            last_k = k; last_mask = 1u;
        }
    }
#endif
    const u32 rem = n - k;
    if (rem) {
        u32 old_bits;
        memcpy(&old_bits, dst + k * 4u, 4);
        if (old_bits != src[k]) {
            memcpy(dst + k * 4u, &src[k], 4);
            if (first_k == n) { first_k = k; first_mask = 1u; }
            last_k = k; last_mask = 1u;
        }
        if (rem > 1u) {
            const u32 k1 = k + 1u;
            memcpy(&old_bits, dst + k1 * 4u, 4);
            if (old_bits != src[k1]) {
                memcpy(dst + k1 * 4u, &src[k1], 4);
                if (first_k == n) { first_k = k1; first_mask = 1u; }
                last_k = k1; last_mask = 1u;
            }
            if (rem > 2u) {
                const u32 k2 = k + 2u;
                memcpy(&old_bits, dst + k2 * 4u, 4);
                if (old_bits != src[k2]) {
                    memcpy(dst + k2 * 4u, &src[k2], 4);
                    if (first_k == n) { first_k = k2; first_mask = 1u; }
                    last_k = k2; last_mask = 1u;
                }
            }
        }
    }
    if (first_k < n) {
        const u32 s0 = (base + first_k + (u32)rsx_ctz32(first_mask)) >> 2;
        const u32 s1 = (base + last_k + (31u - (u32)rsx_clz32(last_mask))) >> 2;
        rsx_tconst_mark_span(state, s0, s1);
    }
#endif
}
#endif /* !RSX_CMD_NOAVX_VEC */

static RSX_FORCEINLINE int rsx_diff_copy_vtx4ub(float dst[4], u32 data)
{
#ifdef RSX_CMD_SSE2
    const __m128i bytes = _mm_cvtsi32_si128((int)data);
#ifdef RSX_CMD_SSE41
    const __m128i u32s = _mm_cvtepu8_epi32(bytes);
#else
    const __m128i words = _mm_unpacklo_epi8(bytes, _mm_setzero_si128());
    const __m128i u32s = _mm_unpacklo_epi16(words, _mm_setzero_si128());
#endif
    const __m128i iv = _mm_shuffle_epi32(u32s, _MM_SHUFFLE(0, 1, 2, 3));
    /* Bit-exact IEEE 754 division by 255.0f (mul by 1/255 differs on 126/256 byte values). */
    const __m128i nv = _mm_castps_si128(_mm_div_ps(_mm_cvtepi32_ps(iv), _mm_set1_ps(255.0f)));
    const __m128i ov = _mm_loadu_si128((const __m128i*)dst);
    const __m128i diff = _mm_xor_si128(nv, ov);
#ifdef RSX_CMD_SSE41
    if (_mm_testz_si128(diff, diff))
        return 0;
#else
    if (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(diff, _mm_setzero_si128()))) == 0xF)
        return 0;
#endif
    _mm_storeu_si128((__m128i*)dst, nv);
    return 1;
#elif defined(RSX_CMD_NEON)
    /* Same top-byte-first lane reversal and exact IEEE division as the SSE path. */
    const uint8x8_t bytes = vreinterpret_u8_u32(vdup_n_u32(data));
    const uint16x8_t words = vmovl_u8(bytes);
    const uint32x4_t iv = vmovl_u16(vget_low_u16(words));
    const uint32x4_t pairs = vrev64q_u32(iv);
    const uint32x4_t rev = vcombine_u32(vget_high_u32(pairs), vget_low_u32(pairs));
    const uint32x4_t nv = vreinterpretq_u32_f32(
        vdivq_f32(vcvtq_f32_u32(rev), vdupq_n_f32(255.0f)));
    const uint32x4_t ov = vld1q_u32((const u32*)dst);
    if (vminvq_u32(vceqq_u32(nv, ov)) == 0xFFFFFFFFu)
        return 0;
    vst1q_u32((u32*)dst, nv);
    return 1;
#else
    const float f0 = (float)((data >> 24) & 0xFFu) / 255.0f;
    const float f1 = (float)((data >> 16) & 0xFFu) / 255.0f;
    const float f2 = (float)((data >>  8) & 0xFFu) / 255.0f;
    const float f3 = (float)( data        & 0xFFu) / 255.0f;
    u32 n0, n1, n2, n3, o0, o1, o2, o3;
    memcpy(&n0, &f0, 4); memcpy(&n1, &f1, 4); memcpy(&n2, &f2, 4); memcpy(&n3, &f3, 4);
    memcpy(&o0, &dst[0], 4); memcpy(&o1, &dst[1], 4); memcpy(&o2, &dst[2], 4); memcpy(&o3, &dst[3], 4);
    if (((n0 ^ o0) | (n1 ^ o1) | (n2 ^ o2) | (n3 ^ o3)) == 0u)
        return 0;
    memcpy(&dst[0], &n0, 4); memcpy(&dst[1], &n1, 4); memcpy(&dst[2], &n2, 4); memcpy(&dst[3], &n3, 4);
    return 1;
#endif
}

/* ---------------------------------------------------------------------------
 * Texture method processing
 *
 * Texture registers are laid out in 16 units, each spanning 0x20 bytes:
 *   Unit 0: 0x1A00..0x1A1C
 *   Unit 1: 0x1A20..0x1A3C
 *   ...
 *   Unit N: 0x1A00 + N*0x20 .. 0x1A1C + N*0x20
 * -----------------------------------------------------------------------*/

static RSX_FORCEINLINE RSX_CMD_NOAVX int process_texture_unit_write(
    rsx_state* state, u32 unit, u32 reg, u32 data)
{
    rsx_texture_state* const tex = &state->textures[unit];
    u32* const slot = &tex->offset + (reg >> 2);
    const u32 umask = 1u << unit;

    /* Already queued for bind: overwrite directly, no change test or b8 probe
     * needed (the bind path re-checks the format when it flushes the unit). */
    if (state->texture_dirty_mask & umask) {
        *slot = data;
        return 0;
    }
    if (*slot == data &&
        RSX_LIKELY(!g_rsx_tex_b8_maybe && ((tex->format >> 8) & 0x9Fu) != 0x81u))
        return 0;

    *slot = data;
    tex->dirty = 1;
    state->texture_dirty = 1;
    state->texture_dirty_mask |= umask;
    return 0;
}

static RSX_FORCEINLINE RSX_CMD_NOAVX int process_texture_method(rsx_state* state, u32 method, u32 data)
{
    /* Compute texture unit index and register offset within the unit */
    const u32 base = method - NV4097_SET_TEXTURE_OFFSET; /* 0x1A00 */
    const u32 unit = base >> 5;
    const u32 reg  = base & 0x1Fu;

    if (RSX_UNLIKELY(unit >= RSX_MAX_TEXTURES || (reg & 3u) != 0u))
        return -1;

    return process_texture_unit_write(state, unit, reg, data);
}

/* Vertex texture unit block: 0x0900 + unit*0x20, eight words. Same order as a
 * fragment unit's except at +0x10, which is CONTROL3 (the row pitch) rather
 * than CONTROL1 (the component crossbar) -- a vertex unit has no crossbar. */
static RSX_FORCEINLINE RSX_CMD_NOAVX void process_vertex_texture_unit_write(
    rsx_state* state, u32 unit, u32 reg, u32 data)
{
    rsx_texture_state* const tex = &state->vertex_textures[unit];
    u32* const slot = (reg == 0x10u) ? &tex->control3 : (&tex->offset + (reg >> 2));

    if (*slot == data)
        return;

    *slot = data;
    tex->dirty = 1;
    state->texture_dirty = 1;
}

static RSX_FORCEINLINE RSX_CMD_NOAVX int process_vertex_texture_method(rsx_state* state, u32 method, u32 data)
{
    const u32 base = method - NV4097_SET_VERTEX_TEXTURE_OFFSET;
    const u32 unit = base >> 5;
    const u32 reg  = base & 0x1Fu;

    if (RSX_UNLIKELY(unit >= RSX_MAX_VERTEX_TEXTURES || (reg & 3u) != 0u))
        return -1;

    process_vertex_texture_unit_write(state, unit, reg, data);
    return 0;
}

/* SET_TEXTURE_CONTROL3: 0x1840 + unit*4, one word per unit rather than a slot
 * in the 0x20-byte unit block. */
static RSX_FORCEINLINE RSX_CMD_NOAVX int process_texture_control3_unit(
    rsx_state* state, u32 unit, u32 data)
{
    if (state->textures[unit].control3 == data)
        return 0;
    state->textures[unit].control3 = data;
    state->textures[unit].dirty = 1;
    state->texture_dirty = 1;
    state->texture_dirty_mask |= (1u << unit);
    return 0;
}

static RSX_FORCEINLINE RSX_CMD_NOAVX int process_texture_control3(rsx_state* state, u32 method, u32 data)
{
    const u32 unit = (method - NV4097_SET_TEXTURE_CONTROL3) >> 2;
    if (RSX_UNLIKELY(unit >= RSX_MAX_TEXTURES))
        return -1;
    return process_texture_control3_unit(state, unit, data);
}

/* ---------------------------------------------------------------------------
 * Vertex attribute method processing
 *
 * FORMAT registers: 0x1740 + attrib*4  (16 attributes)
 * OFFSET registers: 0x1680 + attrib*4  (16 attributes)
 * -----------------------------------------------------------------------*/

static RSX_FORCEINLINE RSX_CMD_NOAVX void process_vertex_attrib_format(rsx_state* state, u32 index, u32 data)
{
    rsx_vertex_attrib* const attr = &state->vertex_attribs[index];

    /*
     * Format register layout:
     *   [3:0]   type   (float, half, ubyte, short, etc.)
     *   [7:4]   size   (number of components: 1-4)
     *   [15:8]  stride (bytes between consecutive elements)
     *   [31:16] frequency (instancing divisor)
     * SIZE (the component count) is what enables the attribute: NV4097 uses
     * size == 0 to mean "this array is off".
     */
    if (attr->format != data) {
        const u32 size = (data >> 4) & 0xFu;
        attr->type      = data & 0xFu;
        attr->size      = size;
        attr->stride    = (data >> 8) & 0xFFu;
        attr->frequency = (data >> 16) & 0xFFFFu;
        attr->enabled   = (size != 0);
        attr->format    = data;
        state->vertex_dirty = 1;
        g_rsx_vattr_gen++;
    }
}

static RSX_FORCEINLINE RSX_CMD_NOAVX void process_vertex_attrib_offset(rsx_state* state, u32 index, u32 data)
{
    rsx_vertex_attrib* const attr = &state->vertex_attribs[index];
    if (attr->offset != data) {
        attr->offset = data;
        state->vertex_dirty = 1;
        g_rsx_vattr_gen++;
    }
}

/* ---------------------------------------------------------------------------
 * Main method dispatch
 * -----------------------------------------------------------------------*/

/* Primitive batches (BEGIN_END begins) since the last flip; read and reset by
 * cellGcmSys' flip path for FRAME_DRAWS=1 (a renderer-independent "how much
 * is the guest drawing" -- the Linux null backend has no title bar). */
volatile unsigned g_rsx_frame_draws = 0;
/* v64: bumped whenever the vertex-program microcode store actually CHANGES (re-uploading the
 * same program -- every draw in inFamous -- does not); the backend caches its per-draw VP
 * hashing on it. */
volatile u32 g_rsx_vp_gen = 1;
volatile unsigned g_rsx_frame_verts = 0;  /* FRAME_DRAWS: vertices (indices) submitted this frame */
volatile unsigned g_rsx_frame_xverts = 0; /* ... expanded to triangle lists (what the D3D12 VP path stores) */
volatile unsigned long long g_rsx_frame_pbytes = 0; /* ... x 16 B x (highest enabled attrib + 1) */
static int s_frame_draws_on = -1;
static RSX_COLD_NOINLINE void frame_vert_account_slow(const rsx_state* st, u32 count)
{
    if (s_frame_draws_on < 0) s_frame_draws_on = getenv("FRAME_DRAWS") ? 1 : 0;
    if (!s_frame_draws_on) return;
    u32 x = count;
    switch (st->primitive_type) {
    case RSX_PRIMITIVE_QUADS: x = count / 4 * 6; break;
    case RSX_PRIMITIVE_TRIANGLE_STRIP: case RSX_PRIMITIVE_TRIANGLE_FAN: x = count >= 3 ? 3 * (count - 2) : 0; break;
    default: break;
    }
    int hi = 0;
    for (int i = 0; i < 16; i++) if (st->vertex_attribs[i].enabled) hi = i;
    g_rsx_frame_verts += count;
    g_rsx_frame_xverts += x;
    g_rsx_frame_pbytes += (unsigned long long)x * 16u * (unsigned)(hi + 1);
}

static RSX_FORCEINLINE RSX_CMD_NOAVX void frame_vert_account(const rsx_state* st, u32 count)
{
    if (__builtin_expect(s_frame_draws_on == 0, 1)) return;
    frame_vert_account_slow(st, count);
}

/* v33 STENCIL_LOG=<n>: the first n distinct (fp, depth, stencil) states at draw time. */
static int s_stencil_log_cap = -1;
static int s_stencil_log_n = 0;
static RSX_COLD_NOINLINE void rsx_stencil_log_slow(const rsx_state* st)
{
    if (s_stencil_log_cap < 0) { const char* e = getenv("STENCIL_LOG"); s_stencil_log_cap = e ? atoi(e) : 0; }
    if (!s_stencil_log_cap || s_stencil_log_n >= s_stencil_log_cap) return;
    { static int f = -1; static u32 lo = 0, hi = 0;
      if (f < 0) { const char* e = getenv("STENCIL_FP"); f = e ? 1 : 0; if (e) { lo = (u32)strtoul(e, NULL, 16); const char* c = strchr(e, '-'); hi = c ? (u32)strtoul(c + 1, NULL, 16) : lo; } }
      if (f && (st->shader_program < lo || st->shader_program > hi)) return; }
    { static int sf = -1; static u32 surf = 0;
      if (sf < 0) { const char* e = getenv("STENCIL_SURF"); sf = e ? 1 : 0; if (e) surf = (u32)strtoul(e, NULL, 16); }
      if (sf && (st->surface_color_offset[0] != surf || !st->depth_mask)) return; }
    static u32 seen[512][4]; static int ns = 0;
    u32 k0 = st->shader_program, k1 = (st->stencil_test_enable << 31) | (st->stencil2_enable << 30) | ((st->stencil_func & 0xFFF) << 16) | ((st->stencil_ref & 0xFF) << 8) | (st->stencil_mask & 0xFF);
    u32 k2 = ((st->stencil_op_fail & 0xFFF) << 20) ^ ((st->stencil_op_zfail & 0xFFF) << 8) ^ (st->stencil_op_zpass & 0xFFF) ^ (st->stencil_wmask << 24);
    u32 k3 = (st->depth_test_enable << 31) | (st->depth_mask << 30) | (st->depth_func & 0xFFFF);
    for (int i = 0; i < ns; i++) if (seen[i][0] == k0 && seen[i][1] == k1 && seen[i][2] == k2 && seen[i][3] == k3) return;
    if (ns < 512) { seen[ns][0] = k0; seen[ns][1] = k1; seen[ns][2] = k2; seen[ns][3] = k3; ns++; }
    s_stencil_log_n++;
    fprintf(stderr, "[BLENDST] en=%d sf=0x%X df=0x%X eq=0x%X col=0x%X cmask=0x%X\n", st->blend_enable, st->blend_sfactor, st->blend_dfactor, st->blend_equation, st->blend_color, st->color_mask);
    fprintf(stderr, "[STENCIL] fp=0x%08X ct=0x%X surf=0x%X zeta=0x%X | z test=%d write=%d func=0x%X | s en=%d 2s=%d func=0x%X ref=0x%X fmask=0x%X wmask=0x%X ops=%X/%X/%X | back func=0x%X ref=0x%X ops=%X/%X/%X\n",
            st->shader_program, st->color_target, st->surface_color_offset[0], st->surface_zeta_offset,
            st->depth_test_enable, st->depth_mask, st->depth_func,
            st->stencil_test_enable, st->stencil2_enable, st->stencil_func, st->stencil_ref, st->stencil_mask, st->stencil_wmask,
            st->stencil_op_fail, st->stencil_op_zfail, st->stencil_op_zpass,
            st->bstencil_func, st->bstencil_ref, st->bstencil_op_fail, st->bstencil_op_zfail, st->bstencil_op_zpass);
}

static RSX_FORCEINLINE RSX_CMD_NOAVX void rsx_stencil_log(const rsx_state* st)
{
    if (RSX_LIKELY(s_stencil_log_cap == 0)) return;
    if (RSX_LIKELY(s_stencil_log_cap > 0 && s_stencil_log_n >= s_stencil_log_cap)) return;
    rsx_stencil_log_slow(st);
}

/* Cold logging / diagnostic helpers kept out of rsx_process_method so its hot path
 * uses a tiny stack frame with zero XMM spills. */
static int s_any_trace = -1;
static long long s_mhist_after = -2, s_mhist_len = 4000000LL, s_mhist_cnt_all = 0;
static int s_rsx_trace_cap = -1, s_rsx_trace_n = 0;
static int s_imm_trace_cap = -1, s_imm_trace_n = 0;
static int s_rsx_pd = -1;
static int s_fp_dump_on = -1;
static char s_fp_dump_dir[256];
static int s_vdata_dbg_on = -1;
static int s_load_dbg_on = -1;
static int s_tconst_dbg_on = -1;
static int s_seq_dbg_on = -1;
/* Cached ORs of the lazily resolved debug switches, so the transform-constant
 * hot path tests one word instead of reloading two or three globals per word.
 * -1 means "not resolved yet", which also forces the first slow-path init. */
static int s_tconst_dbg_active = -1;
static int s_tconst_block_dbg = -1;
static int s_mvp_dbg_on = -1;
static int s_unk_ns = 0;
static int s_aa_ns = 0;
static int s_mrt_mask_ns = 0;
static int s_mrt_blend_ns = 0;
static int s_clear_n = 0;
static int s_clear_log_on = -1;
static int s_drange_ns = 0;
static int s_dbounds_ns = 0;
static int s_fog_ns = 0;

static RSX_COLD_NOINLINE void rsx_init_tconst_dbg(void)
{
    if (s_tconst_dbg_on < 0) s_tconst_dbg_on = getenv("TCONST_DBG") ? 1 : 0;
    if (s_seq_dbg_on < 0)    s_seq_dbg_on    = getenv("SEQ_DBG") ? 1 : 0;
    if (s_load_dbg_on < 0)   s_load_dbg_on   = getenv("LOAD_DBG") ? 1 : 0;
    s_tconst_dbg_active = s_tconst_dbg_on | s_seq_dbg_on;
    s_tconst_block_dbg = s_tconst_dbg_active | s_load_dbg_on;
}

static RSX_COLD_NOINLINE void rsx_init_vdata_dbg(void)
{
    if (s_vdata_dbg_on < 0) s_vdata_dbg_on = getenv("VDATA_DBG") ? 1 : 0;
}

static RSX_COLD_NOINLINE void rsx_trace_init_and_run(rsx_state* state, u32 method, u32 data)
{
    if (s_any_trace < 0) {
        const char* mh = getenv("RSX_MHIST");
        s_mhist_after = mh ? atoll(mh) * 1000LL : -1;
        if (mh && strchr(mh, ':')) s_mhist_len = atoll(strchr(mh, ':') + 1) * 1000LL;
        const char* rt = getenv("RSX_TRACE");
        s_rsx_trace_cap = rt ? (atoi(rt) > 1 ? atoi(rt) : 250) : 0;
        const char* it = getenv("IMM_MTRACE");
        s_imm_trace_cap = it ? atoi(it) : 0;
        const char* pd = getenv("RSX_PREDISPATCH");
        s_rsx_pd = (pd && *pd == '0') ? 0 : 1;
        s_any_trace = (s_mhist_after >= 0 || s_rsx_trace_cap > 0 || s_imm_trace_cap > 0) ? 1 : 0;
    }
    if (s_mhist_after >= 0) {
        static unsigned _cnt[0x4000]; static unsigned _last[0x4000];
        s_mhist_cnt_all++;
        if ((s_mhist_cnt_all % 250000) == 0) fprintf(stderr, "[mhist] n=%lld\n", s_mhist_cnt_all);
        if (s_mhist_cnt_all > s_mhist_after && s_mhist_cnt_all <= s_mhist_after + s_mhist_len) {
            unsigned k = (method >> 2) & 0x3FFF; _cnt[k]++; _last[k] = data;
        }
        if (s_mhist_cnt_all == s_mhist_after + s_mhist_len) {
            fprintf(stderr, "[mhist] after %lld methods:\n", s_mhist_cnt_all);
            for (unsigned k = 0; k < 0x4000; k++)
                if (_cnt[k]) fprintf(stderr, "[mhist] 0x%04X %8u last=0x%08X\n", k << 2, _cnt[k], _last[k]);
        }
    }
    if (s_rsx_trace_cap && s_rsx_trace_n < s_rsx_trace_cap) {
        s_rsx_trace_n++;
        fprintf(stderr, "[rsxm] method=0x%04X data=0x%08X\n", method, data);
    }
    if (s_imm_trace_cap && state->in_begin_end && s_imm_trace_n < s_imm_trace_cap) {
        s_imm_trace_n++;
        fprintf(stderr, "[immm] method=0x%04X data=0x%08X\n", method, data);
    }
}

static RSX_COLD_NOINLINE void rsx_log_label_write(u32 addr, u32 val, u32 raw)
{
    static int _l = 0;
    if (_l < 8) { _l++; fprintf(stderr, "[RSX] label write @0x%08X = 0x%08X (sync fence, raw 0x%08X)\n", addr, val, raw); }
}

/* NV406E semaphore / label write state shared by the generic method path and
 * the command-buffer one-word fast path. */
static u32 s_sem_off = 0;
static int s_label_log_n = 0;
static RSX_FORCEINLINE RSX_CMD_NOAVX void rsx_sem_label_write(u32 data)
{
    extern void vm_write32(uint32_t a, uint32_t v);
    if (g_rsx_vtx_sync) g_rsx_vtx_sync();
    const u32 val = (data & 0xff00ff00u) | ((data >> 16) & 0xffu) | ((data & 0xffu) << 16);
    const u32 addr = VM_HLE_INJECT_BASE + (s_sem_off & 0x00FFFFFFu);
    vm_write32(addr, val);
    if (RSX_UNLIKELY(s_label_log_n < 8)) {
        s_label_log_n++;
        rsx_log_label_write(addr, val, data);
    }
}
static RSX_FORCEINLINE RSX_CMD_NOAVX void rsx_sem_write_raw(u32 data)
{
    extern void vm_write32(uint32_t a, uint32_t v);
    if (g_rsx_vtx_sync) g_rsx_vtx_sync();
    vm_write32(VM_HLE_INJECT_BASE + (s_sem_off & 0x00FFFFFFu), data);
}

static RSX_COLD_NOINLINE void rsx_log_aa_control(u32 data, u32 fp)
{
    static u32 seen[32];
    if (s_aa_ns >= 32) return;
    for (int i = 0; i < s_aa_ns; i++) if (seen[i] == data) return;
    seen[s_aa_ns++] = data;
    fprintf(stderr, "[AA] ANTI_ALIASING_CONTROL = 0x%08X (msaa %u, alpha-to-coverage %u, alpha-to-one %u, sample mask 0x%04X; fp 0x%X)\n",
            data, data & 1u, (data >> 4) & 1u, (data >> 8) & 1u, data >> 16, fp);
}

static RSX_COLD_NOINLINE void rsx_log_mrt_mask(u32 data, u32 fp)
{
    static u32 seen[16];
    if (s_mrt_mask_ns >= 16) return;
    for (int i = 0; i < s_mrt_mask_ns; i++) if (seen[i] == data) return;
    seen[s_mrt_mask_ns++] = data;
    fprintf(stderr, "[MRT] colour mask MRT = 0x%08X (fp 0x%X)\n", data, fp);
}

static RSX_COLD_NOINLINE void rsx_log_mrt_blend(u32 data, int blend_en, u32 fp)
{
    static u32 seen[16];
    if (s_mrt_blend_ns >= 16) return;
    for (int i = 0; i < s_mrt_blend_ns; i++) if (seen[i] == data) return;
    seen[s_mrt_blend_ns++] = data;
    fprintf(stderr, "[MRT] blend enable MRT = 0x%08X (RT0 blend %d, fp 0x%X)\n", data, blend_en, fp);
}

static RSX_COLD_NOINLINE void rsx_log_clear(const rsx_state* state, u32 data)
{
    if (s_clear_n < 12) {
        s_clear_n++;
        fprintf(stderr, "[RSX] CLEAR_SURFACE mask=0x%X color=0x%08X\n", data, state->color_clear_value);
    }
    static long cl = -2; static long n = 0;
    if (cl == -2) {
        const char* e = getenv("CLEAR_LOG");
        cl = e ? atol(e) : -1;
        s_clear_log_on = (cl >= 0) ? 1 : 0;
    }
    if (cl >= 0 && n++ >= cl && n < cl + 60000)
        fprintf(stderr, "[CLR] #%ld mask=0x%X surf=0x%X ct=0x%X zeta=0x%X color=0x%08X zs=0x%08X\n", n, data,
                state->surface_color_offset[0], state->color_target, state->surface_zeta_offset,
                state->color_clear_value, state->zstencil_clear_value);
}

/* Shared clear dispatch used by both rsx_process_method and the
 * command-buffer single-word fast path (exact same log + backend call). */
static RSX_FORCEINLINE RSX_CMD_NOAVX void rsx_clear_surface(rsx_state* state, u32 data)
{
    if (RSX_UNLIKELY(s_clear_n < 12 || s_clear_log_on != 0)) rsx_log_clear(state, data);
    rsx_backend* const bk = s_backend;
    if (bk && bk->clear) {
        const float depth = (float)(state->zstencil_clear_value >> 8) / (float)0xFFFFFF;
        const u8 stencil = (u8)(state->zstencil_clear_value & 0xFF);
        bk->clear(bk->userdata, data, state->color_clear_value, depth, stencil);
    }
}

static RSX_COLD_NOINLINE void rsx_log_depth_range(float mn, float mx, u32 fp)
{
    static float seen[16][2];
    if (s_drange_ns >= 16) return;
    for (int i = 0; i < s_drange_ns; i++) if (seen[i][0] == mn && seen[i][1] == mx) return;
    seen[s_drange_ns][0] = mn; seen[s_drange_ns][1] = mx; s_drange_ns++;
    fprintf(stderr, "[RSX] depth range [%g, %g] (fp 0x%X)\n", mn, mx, fp);
}

static RSX_COLD_NOINLINE void rsx_log_depth_bounds(int en, float mn, float mx, u32 fp)
{
    static u32 seen[16][3];
    if (s_dbounds_ns >= 16) return;
    u32 bmn, bmx; memcpy(&bmn, &mn, 4); memcpy(&bmx, &mx, 4);
    for (int i = 0; i < s_dbounds_ns; i++) if (seen[i][0] == (u32)en && seen[i][1] == bmn && seen[i][2] == bmx) return;
    seen[s_dbounds_ns][0] = (u32)en; seen[s_dbounds_ns][1] = bmn; seen[s_dbounds_ns][2] = bmx; s_dbounds_ns++;
    fprintf(stderr, "[RSX] depth bounds %s [%g, %g] (fp 0x%X)\n", en ? "ON" : "off", mn, mx, fp);
}

static RSX_COLD_NOINLINE void rsx_log_fog(u32 mode, float p0, float p1)
{
    static u32 seen[24][3];
    if (s_fog_ns >= 24) return;
    u32 bp0, bp1; memcpy(&bp0, &p0, 4); memcpy(&bp1, &p1, 4);
    for (int i = 0; i < s_fog_ns; i++) if (seen[i][0] == mode && seen[i][1] == bp0 && seen[i][2] == bp1) return;
    seen[s_fog_ns][0] = mode; seen[s_fog_ns][1] = bp0; seen[s_fog_ns][2] = bp1; s_fog_ns++;
    fprintf(stderr, "[FOG] mode=0x%X p0=%g p1=%g%c", mode, p0, p1, 10);
}

static RSX_COLD_NOINLINE void rsx_log_vdata4f(u32 idx, u32 lane, float f)
{
    if (s_vdata_dbg_on < 0) s_vdata_dbg_on = getenv("VDATA_DBG") ? 1 : 0;
    static int _n = 0;
    if (s_vdata_dbg_on && _n < 400) { _n++; fprintf(stderr, "[VDATA4F] attr=%u lane=%u = %.4f%c", idx, lane, f, 10); }
}

static RSX_COLD_NOINLINE void rsx_log_tc_load(u32 data)
{
    if (s_load_dbg_on < 0) s_load_dbg_on = getenv("LOAD_DBG") ? 1 : 0;
    s_tconst_block_dbg = s_tconst_dbg_on | s_seq_dbg_on | s_load_dbg_on;
    static int _n = 0;
    if (s_load_dbg_on && _n < 200) { _n++; fprintf(stderr, "[LOAD] transform_constant_load = %u\n", data); }
}

static RSX_COLD_NOINLINE void rsx_log_tconst(u32 load, u32 slot, u32 lane, float f)
{
    if (s_tconst_dbg_on < 0) s_tconst_dbg_on = getenv("TCONST_DBG") ? 1 : 0;
    if (s_seq_dbg_on < 0) s_seq_dbg_on = getenv("SEQ_DBG") ? 1 : 0;
    s_tconst_dbg_active = s_tconst_dbg_on | s_seq_dbg_on;
    s_tconst_block_dbg = s_tconst_dbg_active | s_load_dbg_on;
    static int _n = 0, _max = -1, _sq = 0, _all = -1;
    if (s_tconst_dbg_on) {
        if (_max < 0) { const char* m = getenv("TCONST_MAX"); _max = m ? atoi(m) : 64; }
        if (_all < 0) _all = getenv("TCONST_ALL") ? 1 : 0;
        int _hit = _all ? (_n < _max) : (slot >= 12 && slot <= 30 && _n < 400);
        if (_hit) { _n++; fprintf(stderr, "[TCONST] load=%u slot=%u lane=%u = %.4f\n", load, slot, lane, f); }
    }
    if (s_seq_dbg_on && slot == 256 && lane == 0 && _sq < 500) {
        _sq++;
        fprintf(stderr, "[SEQ] upload c256.x=%.4f (load=%u)\n", f, load);
    }
}

static RSX_COLD_NOINLINE void rsx_fp_dump_check(const rsx_state* state)
{
    if (s_fp_dump_on < 0) {
        const char* e = getenv("FP_DUMP");
        s_fp_dump_on = (e && *e) ? 1 : 0;
        if (s_fp_dump_on) snprintf(s_fp_dump_dir, sizeof s_fp_dump_dir, "%s", e);
    }
    if (!s_fp_dump_on) return;
    static u32 tseen[16];
    for (int ai = 0; ai < 16; ai++) {
        const rsx_vertex_attrib* va = &state->vertex_attribs[ai];
        if (!va->enabled || !va->stride) continue;
        if (!(tseen[ai] & (1u << (va->type & 31)))) {
            tseen[ai] |= 1u << (va->type & 31);
            fprintf(stderr, "[VTXTYPES] attr %d type %u size %u stride %u (fp 0x%08X)\n",
                    ai, va->type, va->size, va->stride, state->shader_program);
        }
    }
    static u32 seen[1024]; static unsigned nseen = 0;
    u32 fpa = state->shader_program; unsigned i;
    for (i = 0; i < nseen; i++) if (seen[i] == fpa) break;
    if (i == nseen && nseen < 1024) {
        seen[nseen++] = fpa;
        extern u32 cellGcmResolveLocated(int local, u32 offset);
        extern uint8_t* vm_base;
        extern int rsx_fp_decompile_ex(const u8*, u32, u32, u32, char*, u32);
        u32 off = cellGcmResolveLocated((fpa & 3u) == 1, fpa & ~3u);
        char path[400];
        snprintf(path, sizeof path, "%s/fp_%08X_ct%02X.bin", s_fp_dump_dir, fpa, state->color_target);
        FILE* f = fopen(path, "wb");
        if (f) { fwrite(vm_base + off, 1, 4096, f); fclose(f); }
        static char hl[65536];
        int n = rsx_fp_decompile_ex(vm_base + off, 4096, state->shader_control & 0x40u, 0u, hl, sizeof hl);
        snprintf(path, sizeof path, "%s/fp_%08X_ct%02X.hlsl", s_fp_dump_dir, fpa, state->color_target);
        f = fopen(path, "w");
        if (f) { fprintf(f, "// fp=0x%08X ctrl=0x%X color_target=0x%X n=%d\n%s\n", fpa, state->shader_control,
                         state->color_target, n, n > 0 ? hl : "(decompile failed)"); fclose(f); }
    }
}

static RSX_COLD_NOINLINE void rsx_imm_draw(rsx_state* state)
{
    static int s_imm_off = -1;
    if (s_imm_off < 0) s_imm_off = getenv("RSX_NO_IMMEDIATE") ? 1 : 0;
    if (s_imm_off) return;
    static unsigned s_imm_n = 0;
    if (s_imm_n < 8) {
        s_imm_n++;
        fprintf(stderr, "[RSX] immediate-mode draw prim=%u verts=%u\n",
                state->primitive_type, state->imm_count);
    }
    int saved[RSX_MAX_VERTEX_ATTRIBS];
    for (u32 i = 0; i < RSX_MAX_VERTEX_ATTRIBS; i++) {
        saved[i] = state->vertex_attribs[i].enabled;
        state->vertex_attribs[i].enabled = 0;
    }
    { static int _id = -1, _in = 0; if (_id < 0) _id = getenv("IMM_DBG") ? 1 : 0;
      if (_id && _in < 12) { _in++;
        for (u32 _v = 0; _v < state->imm_count; _v++) {
            fprintf(stderr, "[IMM] draw prim=%u v%u:", state->primitive_type, _v);
            for (int _a = 0; _a < 16; _a++) {
                const float* q = state->imm_verts[_v][_a];
                if (q[0] || q[1] || q[2] || (q[3] && q[3] != 1.0f))
                    fprintf(stderr, " a%d=(%.3f,%.3f,%.3f,%.3f)", _a, q[0], q[1], q[2], q[3]);
            }
            fprintf(stderr, "\n");
        } } }
    state->imm_active = 1;
    rsx_backend* const bk = s_backend;
    if (bk->set_vertex_attribs) bk->set_vertex_attribs(bk->userdata, state);
    bk->draw_arrays(bk->userdata, state->primitive_type, 0, state->imm_count);
    state->imm_active = 0;
    for (u32 i = 0; i < RSX_MAX_VERTEX_ATTRIBS; i++)
        state->vertex_attribs[i].enabled = saved[i];
    state->vertex_dirty = 1;
}

/* Cold immediate-mode vertex snapshot: copies the 16 constant attributes
 * into the inline-draw ring. Outlined so the hot command-state switch keeps
 * a compact frame instead of an inlined 256-byte rep movs. */
static RSX_CMD_NOAVX_COLD_NOINLINE void rsx_imm_capture_vertex(rsx_state* state)
{
    const u32 n = state->imm_count;
    if (n >= RSX_IMM_MAX_VERTS)
        return;
    RSX_INLINE_MEMCPY(state->imm_verts[n], state->vertex_data4f, sizeof(state->vertex_data4f));
    state->imm_count = n + 1u;
}

static int s_draw_idx_log_n = 0;
static int s_draw_arr_log_n = 0;
/* Cached (s_draw_arr_log_n < 32 || SEQ_DBG || MVPDBG); resolved once by the
 * first DRAW_ARRAYS log call, so the draw loops test one word per draw. */
static int s_draw_log_active = -1;

static RSX_COLD_NOINLINE void rsx_log_draw_arrays(const rsx_state* state, u32 first, u32 count)
{
    if (s_draw_arr_log_n < 32) { s_draw_arr_log_n++; fprintf(stderr, "[RSX] DRAW_ARRAYS prim=%u first=%u count=%u\n", state->primitive_type, first, count); }
    if (s_seq_dbg_on < 0) s_seq_dbg_on = getenv("SEQ_DBG") ? 1 : 0;
    static int _sq = 0;
    if (s_seq_dbg_on && _sq < 500) {
        _sq++;
        fprintf(stderr, "[SEQ] DRAW surf0=0x%X c256.x=%.4f c257.y=%.4f\n",
                state->surface_color_offset[0], state->vertex_constants[256][0],
                state->vertex_constants[257][1]);
    }
    if (s_mvp_dbg_on < 0) s_mvp_dbg_on = getenv("MVPDBG") ? 1 : 0;
    if (s_mvp_dbg_on && state->surface_color_offset[0] == 0xCC0000) {
        static int _once = 0;
        if (!_once) {
            _once = 1;
            for (int s = 0; s < RSX_MAX_VERTEX_CONSTANTS; s++) {
                const float* v = state->vertex_constants[s];
                if (v[0] || v[1] || v[2] || v[3])
                    fprintf(stderr, "[MVP] c[%3d] = %10.4f %10.4f %10.4f %10.4f\n",
                            s, v[0], v[1], v[2], v[3]);
            }
        }
    }
    s_draw_log_active = (s_draw_arr_log_n < 32 || s_seq_dbg_on != 0 ||
                         s_mvp_dbg_on != 0) ? 1 : 0;
}

static RSX_COLD_NOINLINE void rsx_log_draw_indexed(const rsx_state* state, u32 first, u32 count)
{
    if (s_draw_idx_log_n < 8) {
        s_draw_idx_log_n++;
        fprintf(stderr, "[RSX] DRAW_INDEX_ARRAY prim=%u first=%u count=%u idxoff=0x%X dma=0x%X\n",
                state->primitive_type, first, count, state->index_array_offset, state->index_array_dma);
    }
}

static RSX_COLD_NOINLINE void rsx_log_unknown_method(u32 method, u32 data)
{
    static u32 seen[96];
    if (s_unk_ns >= 96) return;
    for (int i = 0; i < s_unk_ns; i++) if (seen[i] == method) return;
    seen[s_unk_ns++] = method;
    fprintf(stderr, "[RSX-UNK] method 0x%04X = 0x%08X (first time)\n", method, data);
}

#ifndef NDEBUG
static RSX_COLD_NOINLINE void rsx_log_unknown_method_dbg(u32 method, u32 data)
{
    static int s_unknown_count = 0;
    if (s_unknown_count < 50) {
        printf("[RSX] unknown method 0x%04X = 0x%08X\n", method, data);
        s_unknown_count++;
    }
}
#endif

/* v221C DCOAL (see cellGcmSys.c gcm_dcoal_*): one DRAW_INDEX_ARRAY RUN = the contiguous (first, 256) arguments of ONE
 * non-incrementing DRAW_INDEX_ARRAY packet, handed to the back end as a single draw_indexed(first, total). Nothing can
 * change state between the arguments of one packet, so this is exactly the per-argument handler below with the counts
 * summed. Only used when the back end set g_rsx_dcoal_ok (it splits/chunks counts > 256 itself). */
volatile int g_rsx_dcoal_ok = 0;
/* Outlined debug/milestone path for indexed draws: the hot entry point below
 * stays a leaf and tail-calls the backend when no extra diagnostics are active. */
static RSX_NOINLINE void rsx_draw_index_run_extras(rsx_state* state, u32 first, u32 count)
{
    frame_vert_account(state, count);
    ps3_ms_fast("rsx:draw_indexed");
    rsx_backend* const bk = s_backend;
    if (__builtin_expect(bk != NULL && bk->draw_indexed != NULL, 1)) {
        rsx_stencil_log(state);
        bk->draw_indexed(bk->userdata, state->primitive_type, first, count);
    }
}
void rsx_draw_index_run(rsx_state* state, u32 first, u32 count)
{
    if (RSX_UNLIKELY(s_frame_draws_on != 0 || g_ms_enabled != 0 || s_stencil_log_cap != 0)) {
        rsx_draw_index_run_extras(state, first, count);
        return;
    }
    rsx_backend* const bk = s_backend;
    if (__builtin_expect(bk != NULL && bk->draw_indexed != NULL, 1))
        bk->draw_indexed(bk->userdata, state->primitive_type, first, count);
}

/* Dirty-state flush for BEGIN_END(prim != 0). Outlined so the common clean
 * path of rsx_begin_draw_fast remains a compact leaf instead of carrying a
 * full 6-register save/stack frame around callbacks that are usually idle. */
static RSX_NOINLINE void rsx_begin_draw_flush(rsx_state* state, rsx_backend* bk)
{
    /* Collapse the 7 cold state dirty flags into a single predicted-not-taken branch. */
    const int cold_dirty = state->surface_dirty | state->viewport_dirty |
                           state->blend_dirty | state->depth_dirty |
                           state->stencil_dirty | state->color_mask_dirty |
                           state->alpha_dirty;
    if (cold_dirty != 0) {
        void* const ud = bk->userdata;
        if (state->surface_dirty) {
            state->surface_dirty = 0;
            if (bk->set_render_target) bk->set_render_target(ud, state);
        }
        if (state->viewport_dirty) {
            state->viewport_dirty = 0;
            if (bk->set_viewport) bk->set_viewport(ud, state);
        }
        if (state->blend_dirty) {
            state->blend_dirty = 0;
            if (bk->set_blend) bk->set_blend(ud, state);
        }
        if (state->depth_dirty | state->stencil_dirty) {
            state->depth_dirty = 0;
            state->stencil_dirty = 0;
            if (bk->set_depth_stencil) bk->set_depth_stencil(ud, state);
        }
        if (state->color_mask_dirty) {
            state->color_mask_dirty = 0;
            if (bk->set_color_mask) bk->set_color_mask(ud, state);
        }
        if (state->alpha_dirty) {
            state->alpha_dirty = 0;
            if (bk->set_alpha_test) bk->set_alpha_test(ud, state);
        }
    }
    if (RSX_UNLIKELY(state->shader_dirty != 0)) {
        state->shader_dirty = 0;
        if (bk->set_shader) bk->set_shader(bk->userdata, state);
    }
    if (state->vertex_dirty) {
        state->vertex_dirty = 0;
        if (bk->set_vertex_attribs) bk->set_vertex_attribs(bk->userdata, state);
    }
    if (state->texture_dirty) {
        state->texture_dirty = 0;
        void (*const bind_fn)(void*, u32, const rsx_texture_state*) = bk->bind_texture;
        u32 tm = state->texture_dirty_mask;
        state->texture_dirty_mask = 0;
        if (RSX_LIKELY(bind_fn != NULL)) {
            void* const ud = bk->userdata;
            while (tm) {
                const u32 i = (u32)__builtin_ctz(tm);
                tm &= tm - 1u;
                rsx_texture_state* const tex = &state->textures[i];
                const u32 base_fmt = (tex->format >> 8) & 0x9Fu;
                bind_fn(ud, i, tex);
                if (RSX_UNLIKELY(base_fmt == 0x81u)) {
                    g_rsx_tex_b8_maybe = 1;
                } else if (RSX_UNLIKELY(g_rsx_tex_b8_maybe != 0 &&
                                        (tex->image_rect & 0xFFFFu) != 0u &&
                                        (tex->image_rect >> 16) != 0u)) {
                    g_rsx_tex_b8_maybe = 0;
                }
                tex->dirty = 0;
            }
        }
    }
}
/* Wave 27: fast SET_BEGIN_END(prim != 0) directly from cellGcmSys.c O(1) switch (bypasses rsx_process_method) */
void rsx_begin_draw_fast(rsx_state* state, u32 data)
{
    state->primitive_type = data;
    state->in_begin_end = 1;
    state->begin_epoch++;
    g_rsx_frame_draws++;
    if (RSX_UNLIKELY(state->imm_count != 0u)) state->imm_count = 0;
    rsx_backend* const bk = s_backend;
    if (RSX_LIKELY(bk != NULL)) {
        const int any_dirty = state->surface_dirty | state->viewport_dirty |
                              state->blend_dirty | state->depth_dirty |
                              state->stencil_dirty | state->color_mask_dirty |
                              state->alpha_dirty | state->shader_dirty |
                              state->vertex_dirty | state->texture_dirty;
        if (RSX_UNLIKELY(any_dirty != 0))
            rsx_begin_draw_flush(state, bk);
    }
}

/* Hot transform-constant window (0x1F00..0x1FFC, minus the two aliasing
 * single-address methods). Shared by the leaf entry point and its traced
 * cold-path shim. */
static RSX_COLD_NOINLINE int rsx_process_tconst_debug(rsx_state* state, u32 method, u32 data)
{
    const u32 reg_offset = (method - NV4097_SET_TRANSFORM_CONSTANT) >> 2;
    const u32 slot = state->transform_constant_load + (reg_offset >> 2);
    const u32 lane = reg_offset & 3u;
    if (slot < RSX_MAX_VERTEX_CONSTANTS) {
        float f;
        memcpy(&f, &data, 4);
        rsx_log_tconst(state->transform_constant_load, slot, lane, f);
        rsx_tconst_store_word(state, slot, lane, data);
    }
    return 0;
}
static RSX_FORCEINLINE int rsx_process_tconst_fast(rsx_state* state, u32 method, u32 data)
{
    if (RSX_UNLIKELY(s_tconst_dbg_active != 0))
        return rsx_process_tconst_debug(state, method, data);
    const u32 reg_offset = (method - NV4097_SET_TRANSFORM_CONSTANT) >> 2;
    const u32 slot = state->transform_constant_load + (reg_offset >> 2);
    const u32 lane = reg_offset & 3u;
    if (RSX_LIKELY(slot < RSX_MAX_VERTEX_CONSTANTS))
        rsx_tconst_store_word(state, slot, lane, data);
    return 0;
}
static RSX_FORCEINLINE int rsx_process_tconst_window(u32 method)
{
    return (method - NV4097_SET_TRANSFORM_CONSTANT) < 64u * 4u &&
           method != 0x1FC0u && method != NV4097_SET_VERTEX_ATTRIB_OUTPUT_MASK;
}

/* Everything below the two hot register blocks. Outlined so the public entry
 * stays a leaf for the overwhelmingly common transform-constant and texture
 * writes instead of paying a prologue/stack frame for rare callback paths. */
static RSX_NOINLINE int rsx_process_method_rest(rsx_state* state, u32 method, u32 data)
{
    /* Fast switch for single-address NV4097/NV406E methods. */
    switch (method) {
    case NV4097_SET_INDEX_ARRAY_ADDRESS:
        if (state->index_array_offset != data) state->index_array_offset = data;
        return 0;
    case NV4097_SET_INDEX_ARRAY_DMA:
        if (state->index_array_dma != data) state->index_array_dma = data;
        return 0;
    case NV4097_SET_BEGIN_END:
        if (data != 0) {
            if (RSX_UNLIKELY(s_fp_dump_on != 0)) rsx_fp_dump_check(state);
            rsx_begin_draw_fast(state, data);
        } else {
            state->in_begin_end = 0;
            if (RSX_UNLIKELY(state->imm_count != 0 && s_backend && s_backend->draw_arrays))
                rsx_imm_draw(state);
            state->imm_count = 0;
        }
        return 0;
    case NV4097_DRAW_INDEX_ARRAY: {
        const u32 first = data & 0xFFFFFFu;
        const u32 count = ((data >> 24) & 0xFFu) + 1u;
        if (RSX_UNLIKELY(s_draw_idx_log_n < 8)) rsx_log_draw_indexed(state, first, count);
        rsx_draw_index_run(state, first, count);
        return 0;
    }
    case NV4097_DRAW_ARRAYS: {
        const u32 first = data & 0xFFFFFFu;
        const u32 count = ((data >> 24) & 0xFFu) + 1u;
        if (RSX_UNLIKELY(s_draw_log_active != 0))
            rsx_log_draw_arrays(state, first, count);
        frame_vert_account(state, count);
        ps3_ms_fast("rsx:draw_arrays");
        rsx_backend* const bk = s_backend;
        if (RSX_LIKELY(bk != NULL && bk->draw_arrays != NULL)) {
            rsx_stencil_log(state);
            bk->draw_arrays(bk->userdata, state->primitive_type, first, count);
        }
        return 0;
    }
    case 0x00001FC0:
        if (state->frequency_divider_op != data) {
            state->frequency_divider_op = data;
            g_rsx_vattr_gen++;
        }
        return 0;
    case 0x1D6C:
        s_sem_off = data;
        return 0;
    case 0x1D70:
        rsx_sem_label_write(data);
        return 0;
    case 0x1D74:
        rsx_sem_write_raw(data);
        return 0;
    case NV4097_SET_VIEWPORT_HORIZONTAL: {
        const u32 vx = data & 0xFFFFu;
        const u32 vw = (data >> 16) & 0xFFFFu;
        if (state->viewport_x != vx || state->viewport_w != vw) {
            state->viewport_x = vx;
            state->viewport_w = vw;
            state->viewport_dirty = 1;
        }
        return 0;
    }
    case NV4097_SET_VIEWPORT_VERTICAL: {
        const u32 vy = data & 0xFFFFu;
        const u32 vh = (data >> 16) & 0xFFFFu;
        if (state->viewport_y != vy || state->viewport_h != vh) {
            state->viewport_y = vy;
            state->viewport_h = vh;
            state->viewport_dirty = 1;
        }
        return 0;
    }
    case 0x1D7C: {
        extern u32 g_rsx_aa_control;
        const int chg = (g_rsx_aa_control != data);
        if (chg) g_rsx_aa_control = data;
        if (RSX_UNLIKELY(s_aa_ns < 32 && (chg || s_aa_ns == 0)))
            rsx_log_aa_control(data, state->shader_program);
        return 0;
    }
    case 0x0370: {
        const int chg = (state->color_mask_mrt != data || !(state->mrt_seen & 1));
        if (chg) {
            state->color_mask_mrt = data;
            state->mrt_seen |= 1;
            state->color_mask_dirty = 1;
        }
        if (RSX_UNLIKELY(s_mrt_mask_ns < 16 && (chg || s_mrt_mask_ns == 0)))
            rsx_log_mrt_mask(data, state->shader_program);
        return 0;
    }
    case 0x036C: {
        const int chg = (state->blend_enable_mrt != data || !(state->mrt_seen & 2));
        if (chg) {
            state->blend_enable_mrt = data;
            state->mrt_seen |= 2;
            state->blend_dirty = 1;
        }
        if (RSX_UNLIKELY(s_mrt_blend_ns < 16 && (chg || s_mrt_blend_ns == 0)))
            rsx_log_mrt_blend(data, state->blend_enable, state->shader_program);
        return 0;
    }
    case NV4097_SET_COLOR_MASK:
        if (state->color_mask != data) {
            state->color_mask = data;
            state->color_mask_dirty = 1;
        }
        return 0;
    case NV4097_SET_ALPHA_TEST_ENABLE: {
        const int v = data ? 1 : 0;
        if (state->alpha_test_enable != v) {
            state->alpha_test_enable = v;
            state->alpha_dirty = 1;
        }
        return 0;
    }
    case NV4097_SET_ALPHA_FUNC:
        if (state->alpha_func != data) {
            state->alpha_func = data;
            state->alpha_dirty = 1;
        }
        return 0;
    case NV4097_SET_ALPHA_REF:
        if (state->alpha_ref != data) {
            state->alpha_ref = data;
            state->alpha_dirty = 1;
        }
        return 0;
    case NV4097_SET_COLOR_CLEAR_VALUE:
        if (state->color_clear_value != data) state->color_clear_value = data;
        return 0;
    case NV4097_SET_ZSTENCIL_CLEAR_VALUE:
        if (state->zstencil_clear_value != data) state->zstencil_clear_value = data;
        return 0;
    case NV4097_CLEAR_SURFACE:
        rsx_clear_surface(state, data);
        return 0;
    case NV4097_SET_BLEND_ENABLE: {
        const int v = data ? 1 : 0;
        if (state->blend_enable != v) {
            state->blend_enable = v;
            state->blend_dirty = 1;
        }
        return 0;
    }
    case NV4097_SET_BLEND_FUNC_SFACTOR:
        if (state->blend_sfactor != data) {
            state->blend_sfactor = data;
            state->blend_dirty = 1;
        }
        return 0;
    case NV4097_SET_BLEND_FUNC_DFACTOR:
        if (state->blend_dfactor != data) {
            state->blend_dfactor = data;
            state->blend_dirty = 1;
        }
        return 0;
    case NV4097_SET_BLEND_EQUATION:
        if (state->blend_equation != data) {
            state->blend_equation = data;
            state->blend_dirty = 1;
        }
        return 0;
    case NV4097_SET_DEPTH_TEST_ENABLE: {
        const int v = data ? 1 : 0;
        if (state->depth_test_enable != v) {
            state->depth_test_enable = v;
            state->depth_dirty = 1;
        }
        return 0;
    }
    case NV4097_SET_DEPTH_FUNC:
        if (state->depth_func != data) {
            state->depth_func = data;
            state->depth_dirty = 1;
        }
        return 0;
    case NV4097_SET_DEPTH_MASK: {
        const int v = data ? 1 : 0;
        if (state->depth_mask != v) {
            state->depth_mask = v;
            state->depth_dirty = 1;
        }
        return 0;
    }
    case 0x0394:
        rsx_store_f32_bits_if_changed(&state->clip_min, data);
        return 0;
    case 0x0398: {
        const int chg = rsx_store_f32_bits_if_changed(&state->clip_max, data);
        if (RSX_UNLIKELY(s_drange_ns < 16 && (chg || s_drange_ns == 0)))
            rsx_log_depth_range(state->clip_min, state->clip_max, state->shader_program);
        return 0;
    }
    case 0x0380: {
        const int v = data ? 1 : 0;
        const int chg = (state->depth_bounds_enable != v);
        if (chg) {
            state->depth_bounds_enable = v;
            state->depth_dirty = 1;
        }
        if (RSX_UNLIKELY(s_dbounds_ns < 16 && (chg || s_dbounds_ns == 0)))
            rsx_log_depth_bounds(state->depth_bounds_enable, state->depth_bounds_min, state->depth_bounds_max, state->shader_program);
        return 0;
    }
    case 0x0384: {
        const int chg = rsx_store_f32_bits_if_changed(&state->depth_bounds_min, data);
        if (chg) state->depth_dirty = 1;
        if (RSX_UNLIKELY(s_dbounds_ns < 16 && (chg || s_dbounds_ns == 0)))
            rsx_log_depth_bounds(state->depth_bounds_enable, state->depth_bounds_min, state->depth_bounds_max, state->shader_program);
        return 0;
    }
    case 0x0388: {
        const int chg = rsx_store_f32_bits_if_changed(&state->depth_bounds_max, data);
        if (chg) state->depth_dirty = 1;
        if (RSX_UNLIKELY(s_dbounds_ns < 16 && (chg || s_dbounds_ns == 0)))
            rsx_log_depth_bounds(state->depth_bounds_enable, state->depth_bounds_min, state->depth_bounds_max, state->shader_program);
        return 0;
    }
    case 0x032C: if (state->stencil_wmask != data) { state->stencil_wmask = data; state->stencil_dirty = 1; } return 0;
    case 0x0348: { const int v = data ? 1 : 0; if (state->stencil2_enable != v) { state->stencil2_enable = v; state->stencil_dirty = 1; } return 0; }
    case 0x034C: if (state->bstencil_wmask != data) { state->bstencil_wmask = data; state->stencil_dirty = 1; } return 0;
    case 0x0350: if (state->bstencil_func != data) { state->bstencil_func = data; state->stencil_dirty = 1; } return 0;
    case 0x0354: if (state->bstencil_ref != data) { state->bstencil_ref = data; state->stencil_dirty = 1; } return 0;
    case 0x0358: if (state->bstencil_mask != data) { state->bstencil_mask = data; state->stencil_dirty = 1; } return 0;
    case 0x035C: if (state->bstencil_op_fail != data) { state->bstencil_op_fail = data; state->stencil_dirty = 1; } return 0;
    case 0x0360: if (state->bstencil_op_zfail != data) { state->bstencil_op_zfail = data; state->stencil_dirty = 1; } return 0;
    case 0x0364: if (state->bstencil_op_zpass != data) { state->bstencil_op_zpass = data; state->stencil_dirty = 1; } return 0;
    case NV4097_SET_STENCIL_TEST_ENABLE: {
        const int v = data ? 1 : 0;
        if (state->stencil_test_enable != v) {
            state->stencil_test_enable = v;
            state->stencil_dirty = 1;
        }
        return 0;
    }
    case NV4097_SET_STENCIL_FUNC:
        if (state->stencil_func != data) {
            state->stencil_func = data;
            state->stencil_dirty = 1;
        }
        return 0;
    case NV4097_SET_STENCIL_FUNC_REF:
        if (state->stencil_ref != data) {
            state->stencil_ref = data;
            state->stencil_dirty = 1;
        }
        return 0;
    case NV4097_SET_STENCIL_FUNC_MASK:
        if (state->stencil_mask != data) {
            state->stencil_mask = data;
            state->stencil_dirty = 1;
        }
        return 0;
    case NV4097_SET_STENCIL_OP_FAIL:
        if (state->stencil_op_fail != data) {
            state->stencil_op_fail = data;
            state->stencil_dirty = 1;
        }
        return 0;
    case NV4097_SET_STENCIL_OP_ZFAIL:
        if (state->stencil_op_zfail != data) {
            state->stencil_op_zfail = data;
            state->stencil_dirty = 1;
        }
        return 0;
    case NV4097_SET_STENCIL_OP_ZPASS:
        if (state->stencil_op_zpass != data) {
            state->stencil_op_zpass = data;
            state->stencil_dirty = 1;
        }
        return 0;
    case NV4097_SET_CULL_FACE_ENABLE: {
        const int v = data ? 1 : 0;
        if (state->cull_face_enable != v) state->cull_face_enable = v;
        return 0;
    }
    case NV4097_SET_CULL_FACE:
        if (state->cull_face != data) state->cull_face = data;
        return 0;
    case NV4097_SET_FRONT_FACE:
        if (state->front_face != data) state->front_face = data;
        return 0;
    case NV4097_SET_SHADER_PROGRAM:
        if (state->shader_program != data) {
            state->shader_program = data;
            state->fragment_program_addr = data & ~0x3u;
            state->shader_dirty = 1;
        }
        return 0;
    case NV4097_SET_TRANSFORM_PROGRAM_LOAD: {
        const u32 w = data * 16u;
        if (state->vp_ucode_write != w) state->vp_ucode_write = w;
        if (state->transform_program_load != data) {
            state->transform_program_load = data;
            state->shader_dirty = 1;
        }
        return 0;
    }
    case NV4097_SET_TRANSFORM_PROGRAM_START:
        if (state->transform_program_start != data) {
            state->transform_program_start = data;
            state->vp_dirty = 1;
            state->shader_dirty = 1;
        }
        return 0;
    case NV4097_SET_VERTEX_ATTRIB_OUTPUT_MASK:
        if (state->vertex_attrib_output_mask != data) state->vertex_attrib_output_mask = data;
        return 0;
    case NV4097_SET_TRANSFORM_CONSTANT_LOAD:
        if (RSX_UNLIKELY(s_load_dbg_on != 0)) rsx_log_tc_load(data);
        if (state->transform_constant_load != data) state->transform_constant_load = data;
        return 0;
    case 0x08CC: {
        const int chg = (state->fog_mode != data);
        if (chg) state->fog_mode = data;
        if (RSX_UNLIKELY(s_fog_ns < 24 && (chg || s_fog_ns == 0)))
            rsx_log_fog(state->fog_mode, state->fog_param[0], state->fog_param[1]);
        return 0;
    }
    case 0x08D0:
    case 0x08D4: {
        const int chg = rsx_store_f32_bits_if_changed(&state->fog_param[(method - 0x08D0) >> 2], data);
        if (RSX_UNLIKELY(s_fog_ns < 24 && (chg || s_fog_ns == 0)))
            rsx_log_fog(state->fog_mode, state->fog_param[0], state->fog_param[1]);
        return 0;
    }
    case NV4097_SET_SHADER_CONTROL:
        if (state->shader_control != data) {
            state->shader_control = data;
            state->shader_dirty = 1;
        }
        return 0;
    case NV4097_SET_SCISSOR_HORIZONTAL: {
        const u32 sx = data & 0xFFFFu;
        const u32 sw = (data >> 16) & 0xFFFFu;
        if (state->scissor_x != sx || state->scissor_w != sw) {
            state->scissor_x = sx;
            state->scissor_w = sw;
        }
        return 0;
    }
    case NV4097_SET_SCISSOR_VERTICAL: {
        const u32 sy = data & 0xFFFFu;
        const u32 sh = (data >> 16) & 0xFFFFu;
        if (state->scissor_y != sy || state->scissor_h != sh) {
            state->scissor_y = sy;
            state->scissor_h = sh;
        }
        return 0;
    }
    case 0x0050:
        if (g_rsx_vtx_sync) g_rsx_vtx_sync();
        g_rsx_last_reference = data;
        return 0;
    case 0xE920:
    case 0xE924:
        return 0;
    default:
        break;
    }

    /* Remaining 64-byte-aligned register-block methods via compact O(1) bucket switch. */
    switch (method >> 6) {
    case 0x2E: /* 0x0B80..0x0BBC */
    case 0x2F: /* 0x0BC0..0x0BFC */
        {
            const u32 w = state->vp_ucode_write;
            if (RSX_LIKELY(w <= sizeof(state->vp_ucode) - 4u)) {
                u32 old;
                memcpy(&old, &state->vp_ucode[w], 4);
                const int grew = (w + 4u > state->vp_ucode_bytes);
                if (old != data || grew) {
                    memcpy(&state->vp_ucode[w], &data, 4);
                    if (grew) state->vp_ucode_bytes = w + 4u;
                    g_rsx_vp_gen++;
                    state->vp_dirty = 1;
                }
                state->vp_ucode_write = w + 4u;
            }
            return 0;
        }
    case 0x08: /* 0x0200..0x023C */
    case 0x0A: /* 0x0280..0x02BC */
        if (method <= 0x23Cu || (method >= 0x280u && method <= 0x28Cu))
            return process_surface_method(state, method, data);
        break;
    case 0x61: /* 0x1840..0x187C */
        return process_texture_control3(state, method, data);
    case 0x24: /* 0x0900..0x093C */
    case 0x25: /* 0x0940..0x097C */
        return process_vertex_texture_method(state, method, data);
    case 0x5D: /* 0x1740..0x177C */
        process_vertex_attrib_format(state, (method - NV4097_SET_VERTEX_DATA_ARRAY_FORMAT) >> 2, data);
        return 0;
    case 0x5A: /* 0x1680..0x16BC */
        process_vertex_attrib_offset(state, (method - NV4097_SET_VERTEX_DATA_ARRAY_OFFSET) >> 2, data);
        return 0;
    case 0x28: /* 0x0A00..0x0A3C */
        if ((method - 0x0A20u) < 0x10u) {
            rsx_store_f32_bits_if_changed(&state->viewport_offset[(method - 0x0A20u) >> 2], data);
            return 0;
        }
        if ((method - 0x0A30u) < 0x10u) {
            rsx_store_f32_bits_if_changed(&state->viewport_scale[(method - 0x0A30u) >> 2], data);
            return 0;
        }
        break;
    case 0x62: /* 0x1880..0x18BC */
    case 0x63: /* 0x18C0..0x18FC */
        {
            const u32 idx  = (method - 0x1880u) >> 3;
            const u32 lane = ((method - 0x1880u) >> 2) & 1u;
            u32 old_bits;
            memcpy(&old_bits, &state->vertex_data4f[idx][lane], 4);
            int chg = (old_bits != data);
            if (chg) memcpy(&state->vertex_data4f[idx][lane], &data, 4);
            if (lane == 1u) {
                static const u32 k_zw[2] = { 0u, 0x3F800000u };
                if (memcmp(&state->vertex_data4f[idx][2], k_zw, 8) != 0) {
                    memcpy(&state->vertex_data4f[idx][2], k_zw, 8);
                    chg = 1;
                }
            }
            if (chg) g_rsx_vattr_gen++;
            if (idx == 0 && lane == 1u && state->in_begin_end && state->imm_count < RSX_IMM_MAX_VERTS)
                rsx_imm_capture_vertex(state);
            return 0;
        }
    case 0x65: /* 0x1940..0x197C */
        {
            const u32 idx = (method - 0x1940u) >> 2;
            if (rsx_diff_copy_vtx4ub(state->vertex_data4f[idx], data))
                g_rsx_vattr_gen++;
            return 0;
        }
    case 0x70: /* 0x1C00..0x1C3C */
    case 0x71: /* 0x1C40..0x1C7C */
    case 0x72: /* 0x1C80..0x1CBC */
    case 0x73: /* 0x1CC0..0x1CFC */
        {
            const u32 idx  = (method - 0x1C00u) >> 4;
            const u32 lane = ((method - 0x1C00u) >> 2) & 3u;
            u32 old_bits;
            memcpy(&old_bits, &state->vertex_data4f[idx][lane], 4);
            if (old_bits != data) {
                memcpy(&state->vertex_data4f[idx][lane], &data, 4);
                g_rsx_vattr_gen++;
            }
            if (idx == 0 && lane == 3u && state->in_begin_end && state->imm_count < RSX_IMM_MAX_VERTS)
                rsx_imm_capture_vertex(state);
            if (RSX_UNLIKELY(s_vdata_dbg_on != 0)) {
                float f; memcpy(&f, &data, 4);
                rsx_log_vdata4f(idx, lane, f);
            }
            return 0;
        }
    default:
        break;
    }

    if (RSX_UNLIKELY(s_unk_ns < 96)) rsx_log_unknown_method(method, data);
#ifndef NDEBUG
    rsx_log_unknown_method_dbg(method, data);
#endif

    return -1;
}

/* Cold shim for RSX_MHIST/RSX_TRACE/IMM_MTRACE builds: trace exactly as before,
 * then run the same hot-window checks and generic path. */
static RSX_COLD_NOINLINE int rsx_process_method_traced(rsx_state* state, u32 method, u32 data)
{
    rsx_trace_init_and_run(state, method, data);
    if (RSX_LIKELY(rsx_process_tconst_window(method)))
        return rsx_process_tconst_fast(state, method, data);
    if ((method - NV4097_SET_TEXTURE_OFFSET) < RSX_MAX_TEXTURES * 0x20u)
        return process_texture_method(state, method, data);
    return rsx_process_method_rest(state, method, data);
}

int rsx_process_method(rsx_state* state, u32 method, u32 data)
{
    if (RSX_UNLIKELY(s_any_trace != 0))
        return rsx_process_method_traced(state, method, data);

    /* Fast path for the two highest-frequency register blocks (strictly disjoint from
     * the single-address state methods 0x1FC0 and 0x1FF4 that alias this window). */
    if (RSX_LIKELY(rsx_process_tconst_window(method)))
        return rsx_process_tconst_fast(state, method, data);
    if ((method - NV4097_SET_TEXTURE_OFFSET) < RSX_MAX_TEXTURES * 0x20u)
        return process_texture_method(state, method, data);

    return rsx_process_method_rest(state, method, data);
}

/* ---------------------------------------------------------------------------
 * Command buffer parsing
 * -----------------------------------------------------------------------*/

/* Zen 2 command-buffer fast path: on GCC/Clang AVX2 builds, pin
 * rsx_process_command_buffer to SSE4.1 without AVX (zero YMM registers and
 * zero vzeroupper transitions across draw/begin/blood_hybrid calls) while
 * keeping all diff-copy helpers force-inlined via 128-bit vector extensions.
 * MSVC, clang-cl, -msse4.1, and non-x86 builds use the portable helpers above. */
#ifdef RSX_CMD_NOAVX_VEC
typedef char          rsx_v16b __attribute__((vector_size(16)));
typedef unsigned char rsx_v16u __attribute__((vector_size(16)));
typedef unsigned char rsx_v4u  __attribute__((vector_size(4)));
typedef int           rsx_v4i  __attribute__((vector_size(16)));
typedef float         rsx_v4f  __attribute__((vector_size(16)));
typedef long long rsx_v2di __attribute__((vector_size(16)));
static RSX_FORCEINLINE RSX_CMD_NOAVX rsx_v16b rsx_ld16(const void* p) {
    rsx_v16b r; __builtin_memcpy(&r, p, 16); return r;
}
static RSX_FORCEINLINE RSX_CMD_NOAVX void rsx_st16(void* p, rsx_v16b v) {
    __builtin_memcpy(p, &v, 16);
}
static RSX_FORCEINLINE RSX_CMD_NOAVX int rsx_diff_zero16(rsx_v16b d) {
    return __builtin_ia32_ptestz128((rsx_v2di)d, (rsx_v2di)d);
}
static RSX_FORCEINLINE RSX_CMD_NOAVX u32 rsx_cmpeq_mask4(rsx_v16b a, rsx_v16b b) {
    const rsx_v4i eq = ((rsx_v4i)a == (rsx_v4i)b);
    return (u32)__builtin_ia32_movmskps((rsx_v4f)eq);
}
static RSX_FORCEINLINE RSX_CMD_NOAVX int rsx_diff_copy_bytes_u32_sse(u8* dst, const u32* src, u32 n)
{
    int chg = 0;
    u32 k = 0;
    for (; k + 8u <= n; k += 8u) {
        const rsx_v16b nv0 = rsx_ld16(src + k);
        const rsx_v16b ov0 = rsx_ld16(dst + k * 4u);
        const u32 eqm0 = rsx_cmpeq_mask4(nv0, ov0);
        if (eqm0 != 0xFu) {
            rsx_st16(dst + k * 4u, nv0);
            chg += (int)(4u - rsx_popcount4(eqm0));
        }
        const rsx_v16b nv1 = rsx_ld16(src + k + 4u);
        const rsx_v16b ov1 = rsx_ld16(dst + (k + 4u) * 4u);
        const u32 eqm1 = rsx_cmpeq_mask4(nv1, ov1);
        if (eqm1 != 0xFu) {
            rsx_st16(dst + (k + 4u) * 4u, nv1);
            chg += (int)(4u - rsx_popcount4(eqm1));
        }
    }
    for (; k + 4u <= n; k += 4u) {
        const rsx_v16b nv = rsx_ld16(src + k);
        const rsx_v16b ov = rsx_ld16(dst + k * 4u);
        const u32 eqm = rsx_cmpeq_mask4(nv, ov);
        if (eqm != 0xFu) {
            rsx_st16(dst + k * 4u, nv);
            chg += (int)(4u - rsx_popcount4(eqm));
        }
    }
    for (; k < n; k++) {
        u32 ob;
        __builtin_memcpy(&ob, dst + k * 4u, 4);
        if (ob != src[k]) {
            __builtin_memcpy(dst + k * 4u, &src[k], 4);
            chg++;
        }
    }
    return chg;
}
static RSX_FORCEINLINE RSX_CMD_NOAVX int rsx_diff_copy_tex8_sse(rsx_texture_state* tex, const u32* src)
{
    u32* const dst = &tex->offset;
    const rsx_v16b nv0 = rsx_ld16(src), nv1 = rsx_ld16(src + 4);
    const rsx_v16b ov0 = rsx_ld16(dst), ov1 = rsx_ld16(dst + 4);
    if (rsx_diff_zero16((nv0 ^ ov0) | (nv1 ^ ov1)))
        return 0;
    rsx_st16(dst, nv0);
    rsx_st16(dst + 4, nv1);
    return 1;
}
static RSX_FORCEINLINE RSX_CMD_NOAVX void rsx_store_tex8_sse(rsx_texture_state* tex, const u32* src)
{
    u32* const dst = &tex->offset;
    rsx_st16(dst, rsx_ld16(src));
    rsx_st16(dst + 4, rsx_ld16(src + 4));
}
/* Same bit-exact 4ub -> float4 diff-copy as rsx_diff_copy_vtx4ub, pinned to
 * the command loop's no-AVX target so it always inlines there instead of
 * becoming an out-of-line VEX call on every immediate vertex colour write. */
static RSX_FORCEINLINE RSX_CMD_NOAVX int rsx_diff_copy_vtx4ub_sse(float dst[4], u32 data)
{
#if defined(__clang__)
    rsx_v16u raw = { 0 };
    __builtin_memcpy(&raw, &data, 4);
    const rsx_v4u b = __builtin_shufflevector(raw, raw, 3, 2, 1, 0);
    const rsx_v4i iv = __builtin_convertvector(b, rsx_v4i);
#else
    rsx_v16b raw = { 0 };
    __builtin_memcpy(&raw, &data, 4);
    const rsx_v4i iv = __builtin_shuffle(__builtin_ia32_pmovzxbd128(raw),
                                         (rsx_v4i){ 3, 2, 1, 0 });
#endif
    const rsx_v4f fv = __builtin_convertvector(iv, rsx_v4f);
    const rsx_v4f div = { 255.0f, 255.0f, 255.0f, 255.0f };
    const rsx_v4f nv = fv / div;
    rsx_v16b nb;
    __builtin_memcpy(&nb, &nv, 16);
    if (rsx_diff_zero16(nb ^ rsx_ld16(dst)))
        return 0;
    rsx_st16(dst, nb);
    return 1;
}
static RSX_FORCEINLINE RSX_CMD_NOAVX void rsx_diff_copy_tconst_sse(rsx_state* state, u32 base, const u32* src, u32 n)
{
    u8* const dst = (u8*)state->vertex_constants + (size_t)base * 4u;
    const u32 s_first = base >> 2;
    const u32 s_last  = (base + n - 1u) >> 2;
    if (state->vertex_constants_dirty &&
        s_first >= state->vertex_constants_lo && s_last <= state->vertex_constants_hi) {
        u32 k = 0;
        for (; k + 8u <= n; k += 8u) {
            rsx_st16(dst + k * 4u, rsx_ld16(src + k));
            rsx_st16(dst + (k + 4u) * 4u, rsx_ld16(src + k + 4u));
        }
        for (; k + 4u <= n; k += 4u)
            rsx_st16(dst + k * 4u, rsx_ld16(src + k));
        const u32 rem = n - k;
        if (rem) {
            __builtin_memcpy(dst + k * 4u, src + k, 4);
            if (rem > 1u) {
                __builtin_memcpy(dst + (k + 1u) * 4u, src + k + 1u, 4);
                if (rem > 2u)
                    __builtin_memcpy(dst + (k + 2u) * 4u, src + k + 2u, 4);
            }
        }
        return;
    }
    u32 k = 0, first_k = n, last_k = 0, first_mask = 0u, last_mask = 0u;
    for (; k + 8u <= n; k += 8u) {
        const rsx_v16b nv0 = rsx_ld16(src + k);
        const rsx_v16b ov0 = rsx_ld16(dst + k * 4u);
        const u32 eqm0 = rsx_cmpeq_mask4(nv0, ov0);
        if (eqm0 != 0xFu) {
            const u32 neq = eqm0 ^ 0xFu;
            rsx_st16(dst + k * 4u, nv0);
            if (first_k == n) { first_k = k; first_mask = neq; }
            last_k = k;
            last_mask = neq;
        }
        const u32 k1 = k + 4u;
        const rsx_v16b nv1 = rsx_ld16(src + k1);
        const rsx_v16b ov1 = rsx_ld16(dst + k1 * 4u);
        const u32 eqm1 = rsx_cmpeq_mask4(nv1, ov1);
        if (eqm1 != 0xFu) {
            const u32 neq = eqm1 ^ 0xFu;
            rsx_st16(dst + k1 * 4u, nv1);
            if (first_k == n) { first_k = k1; first_mask = neq; }
            last_k = k1;
            last_mask = neq;
        }
    }
    for (; k + 4u <= n; k += 4u) {
        const rsx_v16b nv = rsx_ld16(src + k);
        const rsx_v16b ov = rsx_ld16(dst + k * 4u);
        const u32 eqm = rsx_cmpeq_mask4(nv, ov);
        if (eqm != 0xFu) {
            const u32 neq = eqm ^ 0xFu;
            rsx_st16(dst + k * 4u, nv);
            if (first_k == n) { first_k = k; first_mask = neq; }
            last_k = k;
            last_mask = neq;
        }
    }
    const u32 rem = n - k;
    if (rem) {
        u32 ob;
        __builtin_memcpy(&ob, dst + k * 4u, 4);
        if (ob != src[k]) {
            __builtin_memcpy(dst + k * 4u, &src[k], 4);
            if (first_k == n) { first_k = k; first_mask = 1u; }
            last_k = k; last_mask = 1u;
        }
        if (rem > 1u) {
            const u32 k1 = k + 1u;
            __builtin_memcpy(&ob, dst + k1 * 4u, 4);
            if (ob != src[k1]) {
                __builtin_memcpy(dst + k1 * 4u, &src[k1], 4);
                if (first_k == n) { first_k = k1; first_mask = 1u; }
                last_k = k1; last_mask = 1u;
            }
            if (rem > 2u) {
                const u32 k2 = k + 2u;
                __builtin_memcpy(&ob, dst + k2 * 4u, 4);
                if (ob != src[k2]) {
                    __builtin_memcpy(dst + k2 * 4u, &src[k2], 4);
                    if (first_k == n) { first_k = k2; first_mask = 1u; }
                    last_k = k2; last_mask = 1u;
                }
            }
        }
    }
    if (first_k < n) {
        const u32 s0 = (base + first_k + (u32)__builtin_ctz(first_mask)) >> 2;
        const u32 s1 = (base + last_k + (31u - (u32)__builtin_clz(last_mask))) >> 2;
        if (!state->vertex_constants_dirty) {
            state->vertex_constants_lo = s0;
            state->vertex_constants_hi = s1;
            state->vertex_constants_dirty = 1;
        } else {
            if (s0 < state->vertex_constants_lo) state->vertex_constants_lo = s0;
            if (s1 > state->vertex_constants_hi) state->vertex_constants_hi = s1;
        }
    }
}
/* Outlined 32-byte AVX2 wrappers for bulk uploads inside the no-AVX command
 * loop: one call + vzeroupper only for bursts large enough to pay for it. */
#ifdef RSX_CMD_AVX2
static RSX_CMD_AVX2_NOINLINE int rsx_diff_copy_bytes_u32_avx2(u8* dst, const u32* src, u32 n)
{
    return rsx_diff_copy_bytes_u32_avx2_body(dst, src, n);
}
static RSX_CMD_AVX2_NOINLINE void rsx_diff_copy_tconst_avx2(rsx_state* state, u32 base, const u32* src, u32 n)
{
    rsx_diff_copy_tconst_avx2_body(state, base, src, n);
}
#define RSX_CMD_AVX2_BULK_MIN 16u
static RSX_FORCEINLINE RSX_CMD_NOAVX int rsx_diff_copy_bytes_u32_bulk_cmd(u8* dst, const u32* src, u32 n)
{
    if (n >= RSX_CMD_AVX2_BULK_MIN)
        return rsx_diff_copy_bytes_u32_avx2(dst, src, n);
    return rsx_diff_copy_bytes_u32_sse(dst, src, n);
}
static RSX_FORCEINLINE RSX_CMD_NOAVX void rsx_diff_copy_tconst_bulk_cmd(rsx_state* state, u32 base, const u32* src, u32 n)
{
    if (n >= RSX_CMD_AVX2_BULK_MIN)
        rsx_diff_copy_tconst_avx2(state, base, src, n);
    else
        rsx_diff_copy_tconst_sse(state, base, src, n);
}
#endif

static RSX_FORCEINLINE RSX_CMD_NOAVX void frame_vert_account_cmd(const rsx_state* st, u32 count)
{
    if (RSX_LIKELY(s_frame_draws_on == 0)) return;
    frame_vert_account_slow(st, count);
}
static RSX_FORCEINLINE RSX_CMD_NOAVX void rsx_stencil_log_cmd(const rsx_state* st)
{
    if (RSX_LIKELY(s_stencil_log_cap == 0)) return;
    if (RSX_LIKELY(s_stencil_log_cap > 0 && s_stencil_log_n >= s_stencil_log_cap)) return;
    rsx_stencil_log_slow(st);
}
#define RSX_CMD_MEMCPY   __builtin_memcpy
#define RSX_DCB_U32      rsx_diff_copy_bytes_u32_sse
#define RSX_DC_TEX8      rsx_diff_copy_tex8_sse
#define RSX_ST_TEX8      rsx_store_tex8_sse
#define RSX_DC_TCONST    rsx_diff_copy_tconst_sse
#define RSX_DC_VTX4UB    rsx_diff_copy_vtx4ub_sse
#define RSX_FVA_CMD      frame_vert_account_cmd
#define RSX_SLOG_CMD     rsx_stencil_log_cmd
#else
#define RSX_CMD_MEMCPY   memcpy
#define RSX_DCB_U32      rsx_diff_copy_bytes_u32
#define RSX_DC_TEX8      rsx_diff_copy_tex8
#define RSX_ST_TEX8      rsx_store_tex8
#define RSX_DC_TCONST    rsx_diff_copy_tconst
#define RSX_DC_VTX4UB    rsx_diff_copy_vtx4ub
#define rsx_diff_copy_bytes_u32_bulk_cmd rsx_diff_copy_bytes_u32
#define rsx_diff_copy_tconst_bulk_cmd    rsx_diff_copy_tconst
#define RSX_FVA_CMD      frame_vert_account
#define RSX_SLOG_CMD     rsx_stencil_log
#endif

static RSX_FORCEINLINE RSX_CMD_NOAVX void rsx_stencil_burst_fast(
    rsx_state* state, u32 method, const u32* args, u32 n);

/* Structured increasing-packet handlers, outlined from the command loop so
 * its hot transform-constant/draw/state paths keep a compact register set
 * (especially on clang, which otherwise hoists every inlined field address
 * into loop-carried spills). Return 1 when consumed, 0 to use the generic
 * per-word fallback. */
static RSX_CMD_NOAVX RSX_NOINLINE int rsx_cmd_increasing_one_fast(
    rsx_state* state, u32 method, u32 d)
{
                    /* Every remaining structured window is a whole 64-byte
                     * method block, so one bucket switch dispatches them all
                     * without a chain of range checks. */
                    switch (method >> 6) {
                    case 0x24u: /* 0x0900..0x093C: vertex texture 0/1 */
                    case 0x25u: /* 0x0940..0x097C: vertex texture 2/3 */
                    {
                        const u32 base = method - NV4097_SET_VERTEX_TEXTURE_OFFSET;
                        process_vertex_texture_unit_write(state, base >> 5, base & 0x1Fu, d);
                        return 1;
                    }

                    case 0x2Eu: /* 0x0B80..0x0BBC */
                    case 0x2Fu: /* 0x0BC0..0x0BFC: transform program upload */
                    {
                        const u32 w = state->vp_ucode_write;
                        if (RSX_LIKELY(w <= sizeof(state->vp_ucode) - 4u)) {
                            u32 old;
                            RSX_CMD_MEMCPY(&old, &state->vp_ucode[w], 4u);
                            const int grew = (w + 4u > state->vp_ucode_bytes);
                            if (old != d || grew) {
                                RSX_CMD_MEMCPY(&state->vp_ucode[w], &d, 4u);
                                if (grew) state->vp_ucode_bytes = w + 4u;
                                g_rsx_vp_gen++;
                                state->vp_dirty = 1;
                            }
                            state->vp_ucode_write = w + 4u;
                        }
                        return 1;
                    }

                    case 0x5Au: /* 0x1680..0x16BC: vertex attribute offsets */
                        process_vertex_attrib_offset(state, (method - NV4097_SET_VERTEX_DATA_ARRAY_OFFSET) >> 2, d);
                        return 1;

                    case 0x5Du: /* 0x1740..0x177C: vertex attribute formats */
                        process_vertex_attrib_format(state, (method - NV4097_SET_VERTEX_DATA_ARRAY_FORMAT) >> 2, d);
                        return 1;

                    case 0x61u: /* 0x1840..0x187C: texture CONTROL3 */
                        process_texture_control3_unit(state, (method - NV4097_SET_TEXTURE_CONTROL3) >> 2, d);
                        return 1;

                    case 0x62u: /* 0x1880..0x18BC */
                    case 0x63u: /* 0x18C0..0x18FC: constant vertex attributes 2f/2s */
                    {
                        const u32 idx  = (method - 0x1880u) >> 3;
                        const u32 lane = ((method - 0x1880u) >> 2) & 1u;
                        u32 old_bits;
                        RSX_CMD_MEMCPY(&old_bits, &state->vertex_data4f[idx][lane], 4u);
                        int chg = (old_bits != d);
                        if (chg) RSX_CMD_MEMCPY(&state->vertex_data4f[idx][lane], &d, 4u);
                        if (lane == 1u) {
                            u32 z, w;
                            RSX_CMD_MEMCPY(&z, &state->vertex_data4f[idx][2], 4u);
                            RSX_CMD_MEMCPY(&w, &state->vertex_data4f[idx][3], 4u);
                            if (z != 0u || w != 0x3F800000u) {
                                z = 0u; w = 0x3F800000u;
                                RSX_CMD_MEMCPY(&state->vertex_data4f[idx][2], &z, 4u);
                                RSX_CMD_MEMCPY(&state->vertex_data4f[idx][3], &w, 4u);
                                chg = 1;
                            }
                        }
                        if (chg) g_rsx_vattr_gen++;
                        if (idx == 0u && lane == 1u && state->in_begin_end &&
                            state->imm_count < RSX_IMM_MAX_VERTS)
                            rsx_imm_capture_vertex(state);
                        return 1;
                    }

                    case 0x65u: /* 0x1940..0x197C: constant vertex attributes 4ub */
                    {
                        const u32 idx = (method - 0x1940u) >> 2;
                        if (RSX_DC_VTX4UB(state->vertex_data4f[idx], d))
                            g_rsx_vattr_gen++;
                        return 1;
                    }

                    case 0x70u: /* 0x1C00..0x1C3C */
                    case 0x71u: /* 0x1C40..0x1C7C */
                    case 0x72u: /* 0x1C80..0x1CBC */
                    case 0x73u: /* 0x1CC0..0x1CFC: constant vertex attributes 4f */
                    {
                        if (RSX_UNLIKELY(s_vdata_dbg_on != 0)) {
                            if (s_vdata_dbg_on < 0) rsx_init_vdata_dbg();
                            if (s_vdata_dbg_on != 0) return 0;
                        }
                        const u32 idx  = (method - 0x1C00u) >> 4;
                        const u32 lane = ((method - 0x1C00u) >> 2) & 3u;
                        if (rsx_store_f32_bits_if_changed(&state->vertex_data4f[idx][lane], d))
                            g_rsx_vattr_gen++;
                        if (idx == 0u && lane == 3u && state->in_begin_end &&
                            state->imm_count < RSX_IMM_MAX_VERTS)
                            rsx_imm_capture_vertex(state);
                        return 1;
                    }

                    default:
                        return 0;
                    }
    return 0;
}

static RSX_CMD_NOAVX RSX_NOINLINE int rsx_cmd_increasing_block_fast(
    rsx_state* state, u32 method, const u32* args, u32 n)
{
                if (n == 2u && method == NV4097_SET_INDEX_ARRAY_ADDRESS) {
                    if (state->index_array_offset != args[0]) state->index_array_offset = args[0];
                    if (state->index_array_dma != args[1]) state->index_array_dma = args[1];
                    return 1;
                }

                const u32 last_method = method + (n - 1u) * 4u;

                /* 1. Transform constants (0x1EFC..0x1FBC; strictly below 0x1FC0/0x1FF4). */
                if (RSX_LIKELY(method >= NV4097_SET_TRANSFORM_CONSTANT_LOAD &&
                    last_method < 0x1FC0u)) {
                    if (RSX_UNLIKELY(s_tconst_block_dbg != 0)) {
                        if (s_tconst_dbg_on < 0 || s_seq_dbg_on < 0 || s_load_dbg_on < 0)
                            rsx_init_tconst_dbg();
                        if (s_tconst_block_dbg != 0)
                            return 0;
                    }
                    u32 i0 = 0u;
                    u32 ld = state->transform_constant_load;
                    if (method == NV4097_SET_TRANSFORM_CONSTANT_LOAD) {
                        ld = args[0];
                        i0 = 1u;
                        if (state->transform_constant_load != ld) state->transform_constant_load = ld;
                    }
                    if (RSX_LIKELY(ld < RSX_MAX_VERTEX_CONSTANTS)) {
                        const u32 r0 = (method + i0 * 4u - NV4097_SET_TRANSFORM_CONSTANT) >> 2;
                        const u32 base = ld * 4u + r0;
                        u32 tc_n = n - i0;
                        if (RSX_LIKELY(base < RSX_MAX_VERTEX_CONSTANTS * 4u)) {
                            if (RSX_UNLIKELY(base + tc_n > RSX_MAX_VERTEX_CONSTANTS * 4u))
                                tc_n = RSX_MAX_VERTEX_CONSTANTS * 4u - base;
                            if (tc_n != 0u)
                                rsx_diff_copy_tconst_bulk_cmd(state, base, args + i0, tc_n);
                        }
                    }
                    return 1;
                }

                switch (method >> 6) {
                case 0x08u: /* 0x0200..0x023C: surface A cluster */
                    if (method >= NV4097_SET_SURFACE_CLIP_HORIZONTAL &&
                        last_method <= NV4097_SET_SURFACE_COLOR_TARGET) {
                        for (u32 i = 0; i < n; i++)
                            (void)process_surface_method(state, method + i * 4u, args[i]);
                        return 1;
                    }
                    return 0;

                case 0x0Au: /* 0x0280..0x02BC: surface C/D cluster */
                    if (method >= NV4097_SET_SURFACE_PITCH_C &&
                        last_method <= NV4097_SET_SURFACE_COLOR_DOFFSET) {
                        for (u32 i = 0; i < n; i++)
                            (void)process_surface_method(state, method + i * 4u, args[i]);
                        return 1;
                    }
                    return 0;

                case 0x0Cu: /* 0x0300..0x033C: alpha test, blend */
                    if (method >= NV4097_SET_ALPHA_TEST_ENABLE && last_method <= NV4097_SET_ALPHA_REF) {
                        int chg = 0;
                        for (u32 i = 0; i < n; i++) {
                            const u32 m = method + i * 4u, d = args[i];
                            if (m == NV4097_SET_ALPHA_TEST_ENABLE) { const int v = d ? 1 : 0; if (state->alpha_test_enable != v) { state->alpha_test_enable = v; chg = 1; } }
                            else if (m == NV4097_SET_ALPHA_FUNC) { if (state->alpha_func != d) { state->alpha_func = d; chg = 1; } }
                            else { if (state->alpha_ref != d) { state->alpha_ref = d; chg = 1; } }
                        }
                        if (chg) state->alpha_dirty = 1;
                        return 1;
                    }
                    if (method >= NV4097_SET_BLEND_ENABLE && last_method <= NV4097_SET_BLEND_FUNC_DFACTOR) {
                        int chg = 0;
                        for (u32 i = 0; i < n; i++) {
                            const u32 m = method + i * 4u, d = args[i];
                            if (m == NV4097_SET_BLEND_ENABLE) { const int v = d ? 1 : 0; if (state->blend_enable != v) { state->blend_enable = v; chg = 1; } }
                            else if (m == NV4097_SET_BLEND_FUNC_SFACTOR) { if (state->blend_sfactor != d) { state->blend_sfactor = d; chg = 1; } }
                            else { if (state->blend_dfactor != d) { state->blend_dfactor = d; chg = 1; } }
                        }
                        if (chg) state->blend_dirty = 1;
                        return 1;
                    }
                    if (method >= NV4097_SET_STENCIL_TEST_ENABLE && last_method <= 0x0364u) {
                        rsx_stencil_burst_fast(state, method, args, n);
                        return 1;
                    }
                    return 0;

                case 0x0Du: /* 0x0340..0x037C: two-sided stencil tail */
                    if (method >= NV4097_SET_STENCIL_TEST_ENABLE && last_method <= 0x0364u) {
                        rsx_stencil_burst_fast(state, method, args, n);
                        return 1;
                    }
                    return 0;

                case 0x23u: /* 0x08C0..0x08FC: scissor pair */
                    if (method == NV4097_SET_SCISSOR_HORIZONTAL && last_method == NV4097_SET_SCISSOR_VERTICAL) {
                        const u32 d0 = args[0], d1 = args[1];
                        const u32 sx = d0 & 0xFFFFu, sw = d0 >> 16;
                        const u32 sy = d1 & 0xFFFFu, sh = d1 >> 16;
                        if (state->scissor_x != sx || state->scissor_w != sw) {
                            state->scissor_x = sx; state->scissor_w = sw;
                        }
                        if (state->scissor_y != sy || state->scissor_h != sh) {
                            state->scissor_y = sy; state->scissor_h = sh;
                        }
                        return 1;
                    }
                    return 0;

                case 0x24u:
                case 0x25u: /* 0x0900..0x097C: vertex texture blocks */
                    if (method >= NV4097_SET_VERTEX_TEXTURE_OFFSET &&
                        last_method < NV4097_SET_VERTEX_TEXTURE_OFFSET + RSX_MAX_VERTEX_TEXTURES * 0x20u) {
                        int any_chg = 0;
                        u32 i = 0u;
                        while (i < n) {
                            const u32 base = (method + i * 4u) - NV4097_SET_VERTEX_TEXTURE_OFFSET;
                            const u32 unit = base >> 5;
                            const u32 reg = base & 0x1Fu;
                            const u32 space = (0x20u - reg) >> 2;
                            const u32 rem = n - i;
                            const u32 take = (rem < space) ? rem : space;
                            rsx_texture_state* const tex = &state->vertex_textures[unit];
                            int uchg = 0;
                            for (u32 k = 0; k < take; k++) {
                                const u32 r = reg + k * 4u;
                                u32* const slot = (r == 0x10u) ? &tex->control3 : (&tex->offset + (r >> 2));
                                if (*slot != args[i + k]) {
                                    *slot = args[i + k];
                                    uchg = 1;
                                }
                            }
                            if (uchg) {
                                tex->dirty = 1;
                                any_chg = 1;
                            }
                            i += take;
                        }
                        if (any_chg)
                            state->texture_dirty = 1;
                        return 1;
                    }
                    return 0;

                case 0x28u: /* 0x0A00..0x0A3C: viewport H/V, offset/scale */
                    if (method == NV4097_SET_VIEWPORT_HORIZONTAL && last_method == NV4097_SET_VIEWPORT_VERTICAL) {
                        const u32 d0 = args[0], d1 = args[1];
                        const u32 vx = d0 & 0xFFFFu, vw = d0 >> 16;
                        const u32 vy = d1 & 0xFFFFu, vh = d1 >> 16;
                        int chg = 0;
                        if (state->viewport_x != vx || state->viewport_w != vw) {
                            state->viewport_x = vx; state->viewport_w = vw; chg = 1;
                        }
                        if (state->viewport_y != vy || state->viewport_h != vh) {
                            state->viewport_y = vy; state->viewport_h = vh; chg = 1;
                        }
                        if (chg) state->viewport_dirty = 1;
                        return 1;
                    }
                    if (method >= 0x0A20u && last_method < 0x0A30u) {
                        RSX_DCB_U32((u8*)&state->viewport_offset[0] + (method - 0x0A20u), args, n);
                        return 1;
                    }
                    if (method >= 0x0A30u && last_method < 0x0A40u) {
                        RSX_DCB_U32((u8*)&state->viewport_scale[0] + (method - 0x0A30u), args, n);
                        return 1;
                    }
                    return 0;

                case 0x29u: /* 0x0A40..0x0A7C: depth func/mask/test */
                    if (method >= NV4097_SET_DEPTH_FUNC && last_method <= NV4097_SET_DEPTH_TEST_ENABLE) {
                        int chg = 0;
                        for (u32 i = 0; i < n; i++) {
                            const u32 m = method + i * 4u, d = args[i];
                            if (m == NV4097_SET_DEPTH_FUNC) { if (state->depth_func != d) { state->depth_func = d; chg = 1; } }
                            else if (m == NV4097_SET_DEPTH_MASK) { const int v = d ? 1 : 0; if (state->depth_mask != v) { state->depth_mask = v; chg = 1; } }
                            else { const int v = d ? 1 : 0; if (state->depth_test_enable != v) { state->depth_test_enable = v; chg = 1; } }
                        }
                        if (chg) state->depth_dirty = 1;
                        return 1;
                    }
                    return 0;

                case 0x2Eu:
                case 0x2Fu: /* 0x0B80..0x0BFC: VP microcode upload */
                    if (method >= NV4097_SET_TRANSFORM_PROGRAM &&
                        last_method < NV4097_SET_TRANSFORM_PROGRAM + 32u * 4u) {
                        const u32 wp = state->vp_ucode_write;
                        const u32 bytes = n * 4u;
                        if (RSX_LIKELY(wp <= sizeof(state->vp_ucode) - bytes)) {
                            const u32 old_bytes = state->vp_ucode_bytes;
                            const u32 end = wp + bytes;
                            u32 changed = 0u;
                            u32 n_old = 0u;
                            if (old_bytes > wp) {
                                const u32 avail = (old_bytes - wp) >> 2;
                                n_old = (avail < n) ? avail : n;
                                if (n_old != 0u)
                                    changed += (u32)rsx_diff_copy_bytes_u32_bulk_cmd(&state->vp_ucode[wp], args, n_old);
                            }
                            if (n_old < n) {
                                const u32 extra = n - n_old;
                                RSX_CMD_MEMCPY(&state->vp_ucode[wp + n_old * 4u], args + n_old, extra * 4u);
                                changed += extra;
                                state->vp_ucode_bytes = end;
                            }
                            state->vp_ucode_write = end;
                            if (changed != 0u) {
                                g_rsx_vp_gen += changed;
                                state->vp_dirty = 1;
                            }
                            return 1;
                        }
                    }
                    return 0;

                case 0x5Au: /* 0x1680..0x16BC: vertex attribute offsets */
                    if (method >= NV4097_SET_VERTEX_DATA_ARRAY_OFFSET &&
                        last_method < NV4097_SET_VERTEX_DATA_ARRAY_OFFSET + RSX_MAX_VERTEX_ATTRIBS * 4u) {
                        const u32 index0 = (method - NV4097_SET_VERTEX_DATA_ARRAY_OFFSET) >> 2;
                        u32 chg = 0u;
                        for (u32 i = 0; i < n; i++) {
                            rsx_vertex_attrib* const attr = &state->vertex_attribs[index0 + i];
                            if (attr->offset != args[i]) {
                                attr->offset = args[i];
                                chg++;
                            }
                        }
                        if (chg != 0u) {
                            state->vertex_dirty = 1;
                            g_rsx_vattr_gen += chg;
                        }
                        return 1;
                    }
                    return 0;

                case 0x5Du: /* 0x1740..0x177C: vertex attribute formats */
                    if (method >= NV4097_SET_VERTEX_DATA_ARRAY_FORMAT &&
                        last_method < NV4097_SET_VERTEX_DATA_ARRAY_FORMAT + RSX_MAX_VERTEX_ATTRIBS * 4u) {
                        const u32 index0 = (method - NV4097_SET_VERTEX_DATA_ARRAY_FORMAT) >> 2;
                        u32 chg = 0u;
                        for (u32 i = 0; i < n; i++) {
                            const u32 d = args[i];
                            rsx_vertex_attrib* const attr = &state->vertex_attribs[index0 + i];
                            if (attr->format != d) {
                                const u32 size = (d >> 4) & 0xFu;
                                attr->type      = d & 0xFu;
                                attr->size      = size;
                                attr->stride    = (d >> 8) & 0xFFu;
                                attr->frequency = (d >> 16) & 0xFFFFu;
                                attr->enabled   = (size != 0);
                                attr->format    = d;
                                chg++;
                            }
                        }
                        if (chg != 0u) {
                            state->vertex_dirty = 1;
                            g_rsx_vattr_gen += chg;
                        }
                        return 1;
                    }
                    return 0;

                case 0x60u: /* 0x1800..0x183C: cull face / front face pair */
                    if (method == NV4097_SET_CULL_FACE && last_method == NV4097_SET_FRONT_FACE) {
                        const u32 d0 = args[0], d1 = args[1];
                        if (state->cull_face != d0) state->cull_face = d0;
                        if (state->front_face != d1) state->front_face = d1;
                        return 1;
                    }
                    return 0;

                case 0x61u: /* 0x1840..0x187C: texture CONTROL3 sampler pitch/depth */
                    if (method >= NV4097_SET_TEXTURE_CONTROL3 &&
                        last_method < NV4097_SET_TEXTURE_CONTROL3 + RSX_MAX_TEXTURES * 4u) {
                        const u32 unit0 = (method - NV4097_SET_TEXTURE_CONTROL3) >> 2;
                        u32 dmask = 0u;
                        for (u32 i = 0; i < n; i++) {
                            rsx_texture_state* const tex = &state->textures[unit0 + i];
                            if (tex->control3 != args[i]) {
                                tex->control3 = args[i];
                                tex->dirty = 1;
                                dmask |= (1u << (unit0 + i));
                            }
                        }
                        if (dmask) {
                            state->texture_dirty_mask |= dmask;
                            state->texture_dirty = 1;
                        }
                        return 1;
                    }
                    return 0;

                case 0x68u:
                case 0x69u:
                case 0x6Au:
                case 0x6Bu:
                case 0x6Cu:
                case 0x6Du:
                case 0x6Eu:
                case 0x6Fu: /* 0x1A00..0x1BFC: fragment texture blocks */
                    if (method >= NV4097_SET_TEXTURE_OFFSET &&
                        last_method < NV4097_SET_TEXTURE_OFFSET + RSX_MAX_TEXTURES * 0x20u) {
                        /* Neither the dirty mask nor the B8 probe flag can change
                         * inside this packet; snapshot them once. */
                        const u32 dirty_mask0 = state->texture_dirty_mask;
                        const int b8_maybe = g_rsx_tex_b8_maybe;
                        if (((method - NV4097_SET_TEXTURE_OFFSET) & 0x1Fu) == 0u && (n & 7u) == 0u) {
                            const u32 unit0 = (method - NV4097_SET_TEXTURE_OFFSET) >> 5;
                            const u32 units = n >> 3;
                            u32 dmask = 0u;
                            for (u32 u = 0; u < units; u++) {
                                const u32 unit = unit0 + u;
                                const u32 umask = 1u << unit;
                                rsx_texture_state* const tex = &state->textures[unit];
                                if (dirty_mask0 & umask) {
                                    RSX_ST_TEX8(tex, args + u * 8u);
                                } else if (RSX_DC_TEX8(tex, args + u * 8u) ||
                                           RSX_UNLIKELY(b8_maybe || ((tex->format >> 8) & 0x9Fu) == 0x81u)) {
                                    tex->dirty = 1;
                                    dmask |= umask;
                                }
                            }
                            if (dmask) {
                                state->texture_dirty_mask |= dmask;
                                state->texture_dirty = 1;
                            }
                            return 1;
                        }
                        u32 dmask = 0u;
                        u32 i = 0u;
                        while (i < n) {
                            const u32 base = (method + i * 4u) - NV4097_SET_TEXTURE_OFFSET;
                            const u32 unit = base >> 5;
                            const u32 reg = base & 0x1Fu;
                            const u32 space = (0x20u - reg) >> 2;
                            const u32 rem = n - i;
                            const u32 take = (rem < space) ? rem : space;
                            rsx_texture_state* const tex = &state->textures[unit];
                            const u32 umask = 1u << unit;
                            if (dirty_mask0 & umask) {
                                /* Unit already queued for bind: overwrite without
                                 * change detection; dirty flags are already set. */
                                if (take == 8u && reg == 0u) {
                                    RSX_ST_TEX8(tex, args + i);
                                } else {
                                    RSX_CMD_MEMCPY(&tex->offset + (reg >> 2), args + i, take * 4u);
                                }
                                i += take;
                                continue;
                            }
                            int uchg;
                            if (take == 8u && reg == 0u) {
                                uchg = RSX_DC_TEX8(tex, args + i);
                            } else {
                                uchg = RSX_DCB_U32((u8*)(&tex->offset + (reg >> 2)), args + i, take);
                            }
                            if (uchg || RSX_UNLIKELY(b8_maybe || ((tex->format >> 8) & 0x9Fu) == 0x81u)) {
                                tex->dirty = 1;
                                dmask |= umask;
                            }
                            i += take;
                        }
                        if (dmask) {
                            state->texture_dirty_mask |= dmask;
                            state->texture_dirty = 1;
                        }
                        return 1;
                    }
                    return 0;

                case 0x65u: /* 0x1940..0x197C: constant vertex attributes 4ub burst */
                    if (method >= 0x1940u &&
                        last_method < 0x1940u + RSX_MAX_VERTEX_ATTRIBS * 4u) {
                        const u32 idx0 = (method - 0x1940u) >> 2;
                        u32 chg = 0u;
                        for (u32 i = 0; i < n; i++) {
                            if (RSX_DC_VTX4UB(state->vertex_data4f[idx0 + i], args[i]))
                                chg++;
                        }
                        if (chg != 0u)
                            g_rsx_vattr_gen += chg;
                        return 1;
                    }
                    return 0;

                case 0x70u:
                case 0x71u:
                case 0x72u:
                case 0x73u: /* 0x1C00..0x1CFC: constant vertex attributes 4f */
                    if (method >= 0x1C00u &&
                        last_method < 0x1C00u + RSX_MAX_VERTEX_ATTRIBS * 16u) {
                        if (RSX_UNLIKELY(s_vdata_dbg_on != 0)) {
                            if (s_vdata_dbg_on < 0) rsx_init_vdata_dbg();
                            if (s_vdata_dbg_on != 0) return 0;
                        }
                        if (RSX_LIKELY(!state->in_begin_end)) {
                            u8* const dst = (u8*)state->vertex_data4f + (method - 0x1C00u);
                            const u32 chg = (u32)rsx_diff_copy_bytes_u32_bulk_cmd(dst, args, n);
                            if (chg != 0u)
                                g_rsx_vattr_gen += chg;
                            return 1;
                        }
                        /* Immediate-mode attribute stream: preserve per-word
                         * dirty accounting and capture attribute 0's completed
                         * vec4 as the next vertex. */
                        for (u32 i = 0; i < n; i++) {
                            const u32 rel = (method + i * 4u) - 0x1C00u;
                            const u32 idx = rel >> 4;
                            const u32 lane = (rel >> 2) & 3u;
                            if (rsx_store_f32_bits_if_changed(&state->vertex_data4f[idx][lane], args[i]))
                                g_rsx_vattr_gen++;
                            if (idx == 0u && lane == 3u && state->imm_count < RSX_IMM_MAX_VERTS)
                                rsx_imm_capture_vertex(state);
                        }
                        return 1;
                    }
                    return 0;

                default:
                    return 0;
                }

    return 0;
}

/* Command-loop variant of ps3_ms_fast: the AVX2 caller is pinned to
 * sse4.1,no-avx, so the header's plain inline would be outlined with VEX
 * encodings and called on every draw; keep the guard inline here. */
static RSX_FORCEINLINE RSX_CMD_NOAVX void rsx_ms_fast_cmd(const char* key)
{
    if (RSX_UNLIKELY(g_ms_enabled != 0))
        ps3_ms(key);
}

/* Pure single-word state setters shared by the command-buffer fast path.
 * Mirrors rsx_process_method's handlers (including no-op suppression) without
 * walking its trace/transform/texture guards and bucket switch. Returns 1 if
 * the method was consumed, 0 for anything else (left to rsx_process_method). */
static RSX_FORCEINLINE RSX_CMD_NOAVX int rsx_state1_fast(rsx_state* state, u32 method, u32 data)
{
    /* Hot texture and surface windows get a direct range check ahead of the
     * sparse state switch. Surface range includes the unused 0x224/0x228
     * holes; process_surface_method returns -1 there so they fall through to
     * the generic unknown-method path unchanged. */
    if ((method - NV4097_SET_TEXTURE_OFFSET) < RSX_MAX_TEXTURES * 0x20u) {
        const u32 base = method - NV4097_SET_TEXTURE_OFFSET;
        process_texture_unit_write(state, base >> 5, base & 0x1Fu, data);
        return 1;
    }
    /* One span covers the 0x200..0x22C and 0x280..0x28C surface clusters;
     * the holes between them return -1 from process_surface_method and
     * fall through unchanged. */
    if ((method - NV4097_SET_SURFACE_CLIP_HORIZONTAL) <=
        (NV4097_SET_SURFACE_COLOR_DOFFSET - NV4097_SET_SURFACE_CLIP_HORIZONTAL)) {
        if (process_surface_method(state, method, data) == 0)
            return 1;
    }

    switch (method) {
    case NV4097_SET_BEGIN_END:
        if (data != 0u) {
            if (RSX_UNLIKELY(s_fp_dump_on != 0)) rsx_fp_dump_check(state);
            rsx_begin_draw_fast(state, data);
        } else {
            state->in_begin_end = 0;
            if (RSX_UNLIKELY(state->imm_count != 0 && s_backend && s_backend->draw_arrays))
                rsx_imm_draw(state);
            state->imm_count = 0;
        }
        return 1;
    case NV4097_DRAW_INDEX_ARRAY: {
        const u32 first = data & 0xFFFFFFu;
        const u32 count_v = (data >> 24) + 1u;
        if (RSX_UNLIKELY(s_draw_idx_log_n < 8)) rsx_log_draw_indexed(state, first, count_v);
        rsx_draw_index_run(state, first, count_v);
        return 1;
    }
    case NV4097_DRAW_ARRAYS: {
        const u32 first = data & 0xFFFFFFu;
        const u32 count_v = (data >> 24) + 1u;
        if (RSX_UNLIKELY(s_draw_log_active != 0))
            rsx_log_draw_arrays(state, first, count_v);
        frame_vert_account(state, count_v);
        rsx_ms_fast_cmd("rsx:draw_arrays");
        rsx_backend* const bk = s_backend;
        if (RSX_LIKELY(bk != NULL && bk->draw_arrays != NULL)) {
            rsx_stencil_log(state);
            bk->draw_arrays(bk->userdata, state->primitive_type, first, count_v);
        }
        return 1;
    }
    case NV4097_SET_INDEX_ARRAY_ADDRESS:
        if (state->index_array_offset != data) state->index_array_offset = data;
        return 1;
    case NV4097_SET_INDEX_ARRAY_DMA:
        if (state->index_array_dma != data) state->index_array_dma = data;
        return 1;
    case NV4097_SET_SHADER_PROGRAM:
        if (state->shader_program != data) {
            state->shader_program = data;
            state->fragment_program_addr = data & ~0x3u;
            state->shader_dirty = 1;
        }
        return 1;
    case NV4097_SET_SHADER_CONTROL:
        if (state->shader_control != data) {
            state->shader_control = data;
            state->shader_dirty = 1;
        }
        return 1;
    case NV4097_SET_TRANSFORM_PROGRAM_LOAD: {
        const u32 w = data * 16u;
        if (state->vp_ucode_write != w) state->vp_ucode_write = w;
        if (state->transform_program_load != data) {
            state->transform_program_load = data;
            state->shader_dirty = 1;
        }
        return 1;
    }
    case NV4097_SET_TRANSFORM_CONSTANT_LOAD:
        if (RSX_UNLIKELY(s_load_dbg_on != 0)) return 0;
        if (state->transform_constant_load != data) state->transform_constant_load = data;
        return 1;
    case 0x0370u: {
        const int chg = (state->color_mask_mrt != data || !(state->mrt_seen & 1));
        if (chg) {
            state->color_mask_mrt = data;
            state->mrt_seen |= 1;
            state->color_mask_dirty = 1;
        }
        if (RSX_UNLIKELY(s_mrt_mask_ns < 16 && (chg || s_mrt_mask_ns == 0)))
            rsx_log_mrt_mask(data, state->shader_program);
        return 1;
    }
    case 0x036Cu: {
        const int chg = (state->blend_enable_mrt != data || !(state->mrt_seen & 2));
        if (chg) {
            state->blend_enable_mrt = data;
            state->mrt_seen |= 2;
            state->blend_dirty = 1;
        }
        if (RSX_UNLIKELY(s_mrt_blend_ns < 16 && (chg || s_mrt_blend_ns == 0)))
            rsx_log_mrt_blend(data, state->blend_enable, state->shader_program);
        return 1;
    }
    case 0x0394u:
        rsx_store_f32_bits_if_changed(&state->clip_min, data);
        return 1;
    case 0x0398u: {
        const int chg = rsx_store_f32_bits_if_changed(&state->clip_max, data);
        if (RSX_UNLIKELY(s_drange_ns < 16 && (chg || s_drange_ns == 0)))
            rsx_log_depth_range(state->clip_min, state->clip_max, state->shader_program);
        return 1;
    }
    case 0x0380u: {
        const int v = data ? 1 : 0;
        const int chg = (state->depth_bounds_enable != v);
        if (chg) {
            state->depth_bounds_enable = v;
            state->depth_dirty = 1;
        }
        if (RSX_UNLIKELY(s_dbounds_ns < 16 && (chg || s_dbounds_ns == 0)))
            rsx_log_depth_bounds(state->depth_bounds_enable, state->depth_bounds_min,
                                 state->depth_bounds_max, state->shader_program);
        return 1;
    }
    case 0x0384u: {
        const int chg = rsx_store_f32_bits_if_changed(&state->depth_bounds_min, data);
        if (chg) state->depth_dirty = 1;
        if (RSX_UNLIKELY(s_dbounds_ns < 16 && (chg || s_dbounds_ns == 0)))
            rsx_log_depth_bounds(state->depth_bounds_enable, state->depth_bounds_min,
                                 state->depth_bounds_max, state->shader_program);
        return 1;
    }
    case 0x0388u: {
        const int chg = rsx_store_f32_bits_if_changed(&state->depth_bounds_max, data);
        if (chg) state->depth_dirty = 1;
        if (RSX_UNLIKELY(s_dbounds_ns < 16 && (chg || s_dbounds_ns == 0)))
            rsx_log_depth_bounds(state->depth_bounds_enable, state->depth_bounds_min,
                                 state->depth_bounds_max, state->shader_program);
        return 1;
    }
    case 0x08CCu: {
        const int chg = (state->fog_mode != data);
        if (chg) state->fog_mode = data;
        if (RSX_UNLIKELY(s_fog_ns < 24 && (chg || s_fog_ns == 0)))
            rsx_log_fog(state->fog_mode, state->fog_param[0], state->fog_param[1]);
        return 1;
    }
    case 0x08D0u:
    case 0x08D4u: {
        const int chg = rsx_store_f32_bits_if_changed(&state->fog_param[(method - 0x08D0u) >> 2], data);
        if (RSX_UNLIKELY(s_fog_ns < 24 && (chg || s_fog_ns == 0)))
            rsx_log_fog(state->fog_mode, state->fog_param[0], state->fog_param[1]);
        return 1;
    }
    case NV4097_SET_VIEWPORT_HORIZONTAL: {
        const u32 vx = data & 0xFFFFu, vw = (data >> 16) & 0xFFFFu;
        if (state->viewport_x != vx || state->viewport_w != vw) {
            state->viewport_x = vx; state->viewport_w = vw; state->viewport_dirty = 1;
        }
        return 1;
    }
    case NV4097_SET_VIEWPORT_VERTICAL: {
        const u32 vy = data & 0xFFFFu, vh = (data >> 16) & 0xFFFFu;
        if (state->viewport_y != vy || state->viewport_h != vh) {
            state->viewport_y = vy; state->viewport_h = vh; state->viewport_dirty = 1;
        }
        return 1;
    }
    case NV4097_SET_SCISSOR_HORIZONTAL: {
        const u32 sx = data & 0xFFFFu, sw = (data >> 16) & 0xFFFFu;
        if (state->scissor_x != sx || state->scissor_w != sw) {
            state->scissor_x = sx; state->scissor_w = sw;
        }
        return 1;
    }
    case NV4097_SET_SCISSOR_VERTICAL: {
        const u32 sy = data & 0xFFFFu, sh = (data >> 16) & 0xFFFFu;
        if (state->scissor_y != sy || state->scissor_h != sh) {
            state->scissor_y = sy; state->scissor_h = sh;
        }
        return 1;
    }
    case NV4097_SET_COLOR_MASK:
        if (state->color_mask != data) { state->color_mask = data; state->color_mask_dirty = 1; }
        return 1;
    case NV4097_SET_ALPHA_TEST_ENABLE: {
        const int v = data ? 1 : 0;
        if (state->alpha_test_enable != v) { state->alpha_test_enable = v; state->alpha_dirty = 1; }
        return 1;
    }
    case NV4097_SET_ALPHA_FUNC:
        if (state->alpha_func != data) { state->alpha_func = data; state->alpha_dirty = 1; }
        return 1;
    case NV4097_SET_ALPHA_REF:
        if (state->alpha_ref != data) { state->alpha_ref = data; state->alpha_dirty = 1; }
        return 1;
    case NV4097_SET_BLEND_ENABLE: {
        const int v = data ? 1 : 0;
        if (state->blend_enable != v) { state->blend_enable = v; state->blend_dirty = 1; }
        return 1;
    }
    case NV4097_SET_BLEND_FUNC_SFACTOR:
        if (state->blend_sfactor != data) { state->blend_sfactor = data; state->blend_dirty = 1; }
        return 1;
    case NV4097_SET_BLEND_FUNC_DFACTOR:
        if (state->blend_dfactor != data) { state->blend_dfactor = data; state->blend_dirty = 1; }
        return 1;
    case NV4097_SET_BLEND_EQUATION:
        if (state->blend_equation != data) { state->blend_equation = data; state->blend_dirty = 1; }
        return 1;
    case NV4097_SET_DEPTH_FUNC:
        if (state->depth_func != data) { state->depth_func = data; state->depth_dirty = 1; }
        return 1;
    case NV4097_SET_DEPTH_MASK: {
        const int v = data ? 1 : 0;
        if (state->depth_mask != v) { state->depth_mask = v; state->depth_dirty = 1; }
        return 1;
    }
    case NV4097_SET_DEPTH_TEST_ENABLE: {
        const int v = data ? 1 : 0;
        if (state->depth_test_enable != v) { state->depth_test_enable = v; state->depth_dirty = 1; }
        return 1;
    }
    case NV4097_SET_STENCIL_TEST_ENABLE: {
        const int v = data ? 1 : 0;
        if (state->stencil_test_enable != v) { state->stencil_test_enable = v; state->stencil_dirty = 1; }
        return 1;
    }
    case 0x032Cu:
        if (state->stencil_wmask != data) { state->stencil_wmask = data; state->stencil_dirty = 1; }
        return 1;
    case NV4097_SET_STENCIL_FUNC:
        if (state->stencil_func != data) { state->stencil_func = data; state->stencil_dirty = 1; }
        return 1;
    case NV4097_SET_STENCIL_FUNC_REF:
        if (state->stencil_ref != data) { state->stencil_ref = data; state->stencil_dirty = 1; }
        return 1;
    case NV4097_SET_STENCIL_FUNC_MASK:
        if (state->stencil_mask != data) { state->stencil_mask = data; state->stencil_dirty = 1; }
        return 1;
    case NV4097_SET_STENCIL_OP_FAIL:
        if (state->stencil_op_fail != data) { state->stencil_op_fail = data; state->stencil_dirty = 1; }
        return 1;
    case NV4097_SET_STENCIL_OP_ZFAIL:
        if (state->stencil_op_zfail != data) { state->stencil_op_zfail = data; state->stencil_dirty = 1; }
        return 1;
    case NV4097_SET_STENCIL_OP_ZPASS:
        if (state->stencil_op_zpass != data) { state->stencil_op_zpass = data; state->stencil_dirty = 1; }
        return 1;
    case 0x0348u: {
        const int v = data ? 1 : 0;
        if (state->stencil2_enable != v) { state->stencil2_enable = v; state->stencil_dirty = 1; }
        return 1;
    }
    case 0x034Cu:
        if (state->bstencil_wmask != data) { state->bstencil_wmask = data; state->stencil_dirty = 1; }
        return 1;
    case 0x0350u:
        if (state->bstencil_func != data) { state->bstencil_func = data; state->stencil_dirty = 1; }
        return 1;
    case 0x0354u:
        if (state->bstencil_ref != data) { state->bstencil_ref = data; state->stencil_dirty = 1; }
        return 1;
    case 0x0358u:
        if (state->bstencil_mask != data) { state->bstencil_mask = data; state->stencil_dirty = 1; }
        return 1;
    case 0x035Cu:
        if (state->bstencil_op_fail != data) { state->bstencil_op_fail = data; state->stencil_dirty = 1; }
        return 1;
    case 0x0360u:
        if (state->bstencil_op_zfail != data) { state->bstencil_op_zfail = data; state->stencil_dirty = 1; }
        return 1;
    case 0x0364u:
        if (state->bstencil_op_zpass != data) { state->bstencil_op_zpass = data; state->stencil_dirty = 1; }
        return 1;
    case NV4097_SET_CULL_FACE_ENABLE: {
        const int v = data ? 1 : 0;
        if (state->cull_face_enable != v) state->cull_face_enable = v;
        return 1;
    }
    case NV4097_SET_CULL_FACE:
        if (state->cull_face != data) state->cull_face = data;
        return 1;
    case NV4097_SET_FRONT_FACE:
        if (state->front_face != data) state->front_face = data;
        return 1;
    case NV4097_SET_VERTEX_ATTRIB_OUTPUT_MASK:
        if (state->vertex_attrib_output_mask != data) state->vertex_attrib_output_mask = data;
        return 1;
    case 0x1FC0u:
        if (state->frequency_divider_op != data) {
            state->frequency_divider_op = data;
            g_rsx_vattr_gen++;
        }
        return 1;
    case NV4097_SET_COLOR_CLEAR_VALUE:
        if (state->color_clear_value != data) state->color_clear_value = data;
        return 1;
    case NV4097_SET_ZSTENCIL_CLEAR_VALUE:
        if (state->zstencil_clear_value != data) state->zstencil_clear_value = data;
        return 1;
    case NV4097_CLEAR_SURFACE:
        rsx_clear_surface(state, data);
        return 1;
    case NV4097_SET_TRANSFORM_PROGRAM_START:
        if (state->transform_program_start != data) {
            state->transform_program_start = data;
            state->vp_dirty = 1;
            state->shader_dirty = 1;
        }
        return 1;
    case 0x0050u:
        if (g_rsx_vtx_sync) g_rsx_vtx_sync();
        g_rsx_last_reference = data;
        return 1;
    case 0x1D6Cu:
        s_sem_off = data;
        return 1;
    case 0x1D70u:
        rsx_sem_label_write(data);
        return 1;
    case 0x1D74u:
        rsx_sem_write_raw(data);
        return 1;
    case 0x1D7Cu: {
        extern u32 g_rsx_aa_control;
        const int chg = (g_rsx_aa_control != data);
        if (chg) g_rsx_aa_control = data;
        if (RSX_UNLIKELY(s_aa_ns < 32 && (chg || s_aa_ns == 0)))
            rsx_log_aa_control(data, state->shader_program);
        return 1;
    }
    case 0xE920u:
    case 0xE924u:
        return 1;
    default:
        break;
    }
    if ((method - 0x0A20u) < 0x10u) {
        rsx_store_f32_bits_if_changed(&state->viewport_offset[(method - 0x0A20u) >> 2], data);
        return 1;
    }
    if ((method - 0x0A30u) < 0x10u) {
        rsx_store_f32_bits_if_changed(&state->viewport_scale[(method - 0x0A30u) >> 2], data);
        return 1;
    }
    return 0;
}

static RSX_FORCEINLINE RSX_CMD_NOAVX void rsx_stencil_burst_fast(rsx_state* state, u32 method, const u32* args, u32 n)
{
    int chg = 0;
    for (u32 i = 0; i < n; i++) {
        const u32 m = method + i * 4u, d = args[i];
        switch (m) {
        case NV4097_SET_STENCIL_TEST_ENABLE: { const int v = d ? 1 : 0; if (state->stencil_test_enable != v) { state->stencil_test_enable = v; chg = 1; } break; }
        case 0x032Cu: if (state->stencil_wmask != d) { state->stencil_wmask = d; chg = 1; } break;
        case NV4097_SET_STENCIL_FUNC: if (state->stencil_func != d) { state->stencil_func = d; chg = 1; } break;
        case NV4097_SET_STENCIL_FUNC_REF: if (state->stencil_ref != d) { state->stencil_ref = d; chg = 1; } break;
        case NV4097_SET_STENCIL_FUNC_MASK: if (state->stencil_mask != d) { state->stencil_mask = d; chg = 1; } break;
        case NV4097_SET_STENCIL_OP_FAIL: if (state->stencil_op_fail != d) { state->stencil_op_fail = d; chg = 1; } break;
        case NV4097_SET_STENCIL_OP_ZFAIL: if (state->stencil_op_zfail != d) { state->stencil_op_zfail = d; chg = 1; } break;
        case NV4097_SET_STENCIL_OP_ZPASS: if (state->stencil_op_zpass != d) { state->stencil_op_zpass = d; chg = 1; } break;
        case 0x0348u: { const int v = d ? 1 : 0; if (state->stencil2_enable != v) { state->stencil2_enable = v; chg = 1; } break; }
        case 0x034Cu: if (state->bstencil_wmask != d) { state->bstencil_wmask = d; chg = 1; } break;
        case 0x0350u: if (state->bstencil_func != d) { state->bstencil_func = d; chg = 1; } break;
        case 0x0354u: if (state->bstencil_ref != d) { state->bstencil_ref = d; chg = 1; } break;
        case 0x0358u: if (state->bstencil_mask != d) { state->bstencil_mask = d; chg = 1; } break;
        case 0x035Cu: if (state->bstencil_op_fail != d) { state->bstencil_op_fail = d; chg = 1; } break;
        case 0x0360u: if (state->bstencil_op_zfail != d) { state->bstencil_op_zfail = d; chg = 1; } break;
        case 0x0364u: if (state->bstencil_op_zpass != d) { state->bstencil_op_zpass = d; chg = 1; } break;
        default: break;
        }
    }
    if (chg) state->stencil_dirty = 1;
}

static int s_cmdbuf_log_n = 0;
static RSX_COLD_NOINLINE void rsx_log_cmdbuf(u32 count, u32 first_hdr)
{
    if (s_cmdbuf_log_n < 16) {
        s_cmdbuf_log_n++;
        fprintf(stderr, "[RSX] process_cmd_buffer words=%u first_hdr=0x%08X\n", count, first_hdr);
    }
}

/* Cold fallback loops for packets that miss the structured fast paths. Kept
 * out of rsx_process_command_buffer so its hot frame stays compact. */
static RSX_CMD_NOAVX_COLD_NOINLINE void rsx_cmd_slow_increasing(
    rsx_state* state, u32 method, const u32* args, u32 n)
{
    for (u32 i = 0; i < n; i++)
        rsx_process_method(state, method + i * 4u, args[i]);
}

static RSX_CMD_NOAVX_COLD_NOINLINE void rsx_cmd_slow_non_increasing(
    rsx_state* state, u32 method, const u32* args, u32 n)
{
    for (u32 i = 0; i < n; i++)
        rsx_process_method(state, method, args[i]);
}

static RSX_NOINLINE RSX_CMD_NOAVX int rsx_process_command_buffer_fast(
    rsx_state* state, const u32* buf, u32 size)
{
    int methods_processed = 0;
    u32 pos = 0;
    const u32 count = size / 4; /* size in dwords */

    while (pos < count) {
        const u32 header = buf[pos++];
        const u32 type = header >> 29;

        if (RSX_LIKELY(type == 0u || type == 2u)) {
            /* Increasing or non-increasing method: header[12:2] is the word
             * index, already in method-byte units. */
            const u32 method = header & 0x1FFCu;
            const u32 num_data = (header >> 18) & 0x7FFu;
            const u32 avail = count - pos;
            const u32 n = (num_data < avail) ? num_data : avail;
            const u32* const args = buf + pos;
            pos += n;
            methods_processed += (int)n;

            if (n == 0u)
                continue;

            {
                /* Fast non-increasing (type == 2) draw bursts: bypass rsx_process_method per word. */
                if (type == 2u) {
                    if (method == NV4097_DRAW_INDEX_ARRAY) {
                        if (RSX_UNLIKELY(s_draw_idx_log_n < 8)) {
                            for (u32 i = 0; i < n; i++) {
                                const u32 d = args[i];
                                const u32 first = d & 0xFFFFFFu;
                                const u32 count_v = (d >> 24) + 1u;
                                rsx_log_draw_indexed(state, first, count_v);
                                rsx_draw_index_run(state, first, count_v);
                            }
                        } else {
                            rsx_backend* const bk = s_backend;
                            void (*const draw_indexed_fn)(void*, u32, u32, u32) =
                                (bk != NULL) ? bk->draw_indexed : NULL;
                            void* const ud = (bk != NULL) ? bk->userdata : NULL;
                            const int extras = (s_frame_draws_on != 0) |
                                               (g_ms_enabled != 0) |
                                               (s_stencil_log_cap != 0);
                            if (RSX_LIKELY(!extras)) {
                                if (RSX_LIKELY(draw_indexed_fn != NULL)) {
                                    for (u32 i = 0; i < n; i++) {
                                        const u32 d = args[i];
                                        draw_indexed_fn(ud, state->primitive_type,
                                                        d & 0xFFFFFFu, (d >> 24) + 1u);
                                    }
                                }
                                continue;
                            }
                            for (u32 i = 0; i < n; i++) {
                                const u32 d = args[i];
                                const u32 first = d & 0xFFFFFFu;
                                const u32 count_v = (d >> 24) + 1u;
                                RSX_FVA_CMD(state, count_v);
                                rsx_ms_fast_cmd("rsx:draw_indexed");
                                if (RSX_LIKELY(draw_indexed_fn != NULL)) {
                                    RSX_SLOG_CMD(state);
                                    draw_indexed_fn(ud, state->primitive_type, first, count_v);
                                }
                            }
                        }
                        continue;
                    }
                    if (method == NV4097_DRAW_ARRAYS) {
                        rsx_backend* const bk = s_backend;
                        void (*const draw_arrays_fn)(void*, u32, u32, u32) =
                            (bk != NULL) ? bk->draw_arrays : NULL;
                        void* const ud = (bk != NULL) ? bk->userdata : NULL;
                        const int extras = (s_frame_draws_on != 0) |
                                           (g_ms_enabled != 0) |
                                           (s_stencil_log_cap != 0) |
                                           (s_draw_log_active != 0);
                        if (RSX_LIKELY(!extras)) {
                            if (RSX_LIKELY(draw_arrays_fn != NULL)) {
                                for (u32 i = 0; i < n; i++) {
                                    const u32 d = args[i];
                                    draw_arrays_fn(ud, state->primitive_type,
                                                   d & 0xFFFFFFu, (d >> 24) + 1u);
                                }
                            }
                            continue;
                        }
                        for (u32 i = 0; i < n; i++) {
                            const u32 d = args[i];
                            const u32 first = d & 0xFFFFFFu;
                            const u32 count_v = (d >> 24) + 1u;
                            if (RSX_UNLIKELY(s_draw_log_active != 0))
                                rsx_log_draw_arrays(state, first, count_v);
                            RSX_FVA_CMD(state, count_v);
                            rsx_ms_fast_cmd("rsx:draw_arrays");
                            if (RSX_LIKELY(draw_arrays_fn != NULL)) {
                                RSX_SLOG_CMD(state);
                                draw_arrays_fn(ud, state->primitive_type, first, count_v);
                            }
                        }
                        continue;
                    }
                    goto slow_non_increasing;
                }

                /* Increasing (type == 0): check multi-word block packets first, then hot single-word methods. */
                if (n == 1u) {
                    const u32 d = args[0];
                    /* Transform-constant single-word uploads are the hottest
                     * method class; check that window before the sparse state
                     * switch. 0x1FC0 / 0x1FF4 are single-address state methods
                     * inside the window and stay with rsx_state1_fast. */
                    if (RSX_LIKELY(method >= NV4097_SET_TRANSFORM_CONSTANT &&
                        method < NV4097_SET_TRANSFORM_CONSTANT + 64u * 4u &&
                        method != 0x1FC0u && method != NV4097_SET_VERTEX_ATTRIB_OUTPUT_MASK)) {
                        if (RSX_UNLIKELY(s_tconst_dbg_active != 0)) {
                            if (s_tconst_dbg_on < 0 || s_seq_dbg_on < 0)
                                rsx_init_tconst_dbg();
                            if (s_tconst_dbg_active != 0)
                                goto slow_increasing;
                        }
                        const u32 reg_offset = (method - NV4097_SET_TRANSFORM_CONSTANT) >> 2;
                        const u32 slot = state->transform_constant_load + (reg_offset >> 2);
                        const u32 lane = reg_offset & 3u;
                        if (RSX_LIKELY(slot < RSX_MAX_VERTEX_CONSTANTS))
                            rsx_tconst_store_word(state, slot, lane, d);
                        continue;
                    }
                    /* Plain state, surface/texture windows and the execution
                     * methods resolve in one inlined call. */
                    if (rsx_state1_fast(state, method, d))
                        continue;

                    if (rsx_cmd_increasing_one_fast(state, method, d))
                        continue;
                    goto slow_increasing;
                }

                if (rsx_cmd_increasing_block_fast(state, method, args, n))
                    continue;
                goto slow_increasing;
            }
            if (type == 0u) {
            slow_increasing:
                rsx_cmd_slow_increasing(state, method, args, n);
            } else {
            slow_non_increasing:
                rsx_cmd_slow_non_increasing(state, method, args, n);
            }
        } else if (type == 1u) {
            /* Jump — change command buffer read position */
            /* In recomp context, this is handled by the caller */
            break;
        } else {
            /* Unknown type, skip */
            break;
        }
    }

    return methods_processed;
}

/* Trace-enabled command-buffer processing is a cold diagnostic path; every
 * packet goes through the traced per-method entry so the hot loop above never
 * carries or tests the trace state. */
static RSX_CMD_NOAVX_COLD_NOINLINE int rsx_process_command_buffer_traced(
    rsx_state* state, const u32* buf, u32 size)
{
    int methods_processed = 0;
    u32 pos = 0;
    const u32 count = size / 4;
    while (pos < count) {
        const u32 header = buf[pos++];
        const u32 type = header >> 29;
        if (type == 0u || type == 2u) {
            const u32 method = header & 0x1FFCu;
            const u32 num_data = (header >> 18) & 0x7FFu;
            const u32 avail = count - pos;
            const u32 n = (num_data < avail) ? num_data : avail;
            const u32* const args = buf + pos;
            pos += n;
            methods_processed += (int)n;
            if (n == 0u)
                continue;
            if (type == 0u)
                rsx_cmd_slow_increasing(state, method, args, n);
            else
                rsx_cmd_slow_non_increasing(state, method, args, n);
            /* s_any_trace is -1 until the first traced method resolves it.
             * Once it resolves to 0, switch to the fast loop for the rest of
             * this buffer exactly like the old in-loop check did. */
            if (s_any_trace == 0) {
                methods_processed += rsx_process_command_buffer_fast(
                    state, buf + pos, (count - pos) * 4u);
                break;
            }
        } else if (type == 1u) {
            break;
        } else {
            break;
        }
    }
    return methods_processed;
}

RSX_CMD_NOAVX int rsx_process_command_buffer(rsx_state* state, const u32* buf, u32 size)
{
    const u32 count = size / 4;
    if (RSX_UNLIKELY(count != 0u && s_cmdbuf_log_n < 16))
        rsx_log_cmdbuf(count, buf[0]);
    if (RSX_UNLIKELY(s_any_trace != 0))
        return rsx_process_command_buffer_traced(state, buf, size);
    return rsx_process_command_buffer_fast(state, buf, size);
}

/* v39: last NV4097_SET_ANTI_ALIASING_CONTROL value (see the 0x1D7C handler). */
u32 g_rsx_aa_control = 0xFFFF0000u;
