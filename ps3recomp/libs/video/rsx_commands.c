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
#include "ps3emu/milestone.h"   /* ps3_ms -- boot milestone log */
#include <stdio.h>
#include <stdlib.h>   /* getenv -- an implicit decl returns int, truncating the pointer */
#include "rsx_getenv_cache.h"   /* cached getenv() for hot paths (2026-10-04) */
#include <string.h>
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
#define RSX_COLD_NOINLINE __attribute__((noinline))
#else
#define RSX_COLD_NOINLINE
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

static int process_surface_method(rsx_state* state, u32 method, u32 data)
{
    switch (method) {
    case NV4097_SET_SURFACE_FORMAT:
        state->surface_format = data;
        state->surface_dirty = 1;
        return 0;
    case NV4097_SET_SURFACE_CLIP_HORIZONTAL:
        state->surface_clip_x = data & 0xFFFF;
        state->surface_clip_w = (data >> 16) & 0xFFFF;
        state->surface_dirty = 1;
        return 0;
    case NV4097_SET_SURFACE_CLIP_VERTICAL:
        state->surface_clip_y = data & 0xFFFF;
        state->surface_clip_h = (data >> 16) & 0xFFFF;
        state->surface_dirty = 1;
        return 0;
    case NV4097_SET_SURFACE_COLOR_AOFFSET:
        state->surface_color_offset[0] = data;
        if (__builtin_expect(s_surfdbg_on != 0, 0)) rsx_log_surf_aoff(data);
        state->surface_dirty = 1;
        return 0;
    case NV4097_SET_SURFACE_COLOR_BOFFSET:
        state->surface_color_offset[1] = data;
        state->surface_dirty = 1;
        return 0;
    case NV4097_SET_SURFACE_COLOR_COFFSET:
        state->surface_color_offset[2] = data;
        state->surface_dirty = 1;
        return 0;
    case NV4097_SET_SURFACE_COLOR_DOFFSET:
        state->surface_color_offset[3] = data;
        state->surface_dirty = 1;
        return 0;
    case NV4097_SET_SURFACE_ZETA_OFFSET:
        state->surface_zeta_offset = data;
        state->surface_dirty = 1;
        return 0;
    case NV4097_SET_SURFACE_COLOR_TARGET:
        if (__builtin_expect(s_rtt_dump_on != 0, 0)) rsx_log_color_target(data, state);
        state->color_target = data;
        state->surface_dirty = 1;
        return 0;
    case NV4097_SET_SURFACE_PITCH_A:
        state->surface_color_pitch[0] = data;
        return 0;
    case NV4097_SET_SURFACE_PITCH_B:
        state->surface_color_pitch[1] = data;
        return 0;
    case NV4097_SET_SURFACE_PITCH_C:
        state->surface_color_pitch[2] = data;
        return 0;
    case NV4097_SET_SURFACE_PITCH_D:
        state->surface_color_pitch[3] = data;
        return 0;
    case NV4097_SET_SURFACE_PITCH_Z:
        state->surface_zeta_pitch = data;
        return 0;
    default:
        return -1;
    }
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

static int process_texture_method(rsx_state* state, u32 method, u32 data)
{
    /* Compute texture unit index and register offset within the unit */
    u32 base = method - NV4097_SET_TEXTURE_OFFSET; /* 0x1A00 */
    u32 unit = base / 0x20;
    u32 reg  = base % 0x20;

    if (unit >= RSX_MAX_TEXTURES)
        return -1;

    rsx_texture_state* tex = &state->textures[unit];
    u32* slot;

    switch (reg) {
    case 0x00: slot = &tex->offset; break;       /* TEXTURE_OFFSET */
    case 0x04: slot = &tex->format; break;       /* TEXTURE_FORMAT */
    case 0x08: slot = &tex->address; break;      /* TEXTURE_ADDRESS (wrap S/T/R) */
    case 0x0C: slot = &tex->control0; break;     /* TEXTURE_CONTROL0 (enable, min/max LOD, max aniso) */
    case 0x10: slot = &tex->control1; break;     /* TEXTURE_CONTROL1 (remap) */
    case 0x14: slot = &tex->filter; break;       /* TEXTURE_FILTER (bias, min/mag filter) */
    case 0x18: slot = &tex->image_rect; break;   /* TEXTURE_IMAGE_RECT (width << 16 | height) */
    case 0x1C: slot = &tex->border_color; break; /* TEXTURE_BORDER_COLOR */
    default:
        return -1;
    }

    if (*slot == data &&
        __builtin_expect(!g_rsx_tex_b8_maybe && ((tex->format >> 8) & 0x9Fu) != 0x81u, 1))
        return 0;

    *slot = data;
    tex->dirty = 1;
    state->texture_dirty = 1;
    state->texture_dirty_mask |= (1u << unit);
    return 0;
}

/* Vertex texture unit block: 0x0900 + unit*0x20, eight words. Same order as a
 * fragment unit's except at +0x10, which is CONTROL3 (the row pitch) rather
 * than CONTROL1 (the component crossbar) -- a vertex unit has no crossbar. */
static int process_vertex_texture_method(rsx_state* state, u32 method, u32 data)
{
    u32 base = method - NV4097_SET_VERTEX_TEXTURE_OFFSET;
    u32 unit = base / 0x20;
    u32 reg  = base % 0x20;

    if (unit >= RSX_MAX_VERTEX_TEXTURES)
        return -1;

    rsx_texture_state* tex = &state->vertex_textures[unit];
    u32* slot;

    switch (reg) {
    case 0x00: slot = &tex->offset; break;
    case 0x04: slot = &tex->format; break;
    case 0x08: slot = &tex->address; break;
    case 0x0C: slot = &tex->control0; break;
    case 0x10: slot = &tex->control3; break;   /* CONTROL1's slot */
    case 0x14: slot = &tex->filter; break;
    case 0x18: slot = &tex->image_rect; break;
    case 0x1C: slot = &tex->border_color; break;
    default:
        return -1;
    }

    if (*slot == data)
        return 0;

    *slot = data;
    tex->dirty = 1;
    state->texture_dirty = 1;
    return 0;
}

/* SET_TEXTURE_CONTROL3: 0x1840 + unit*4, one word per unit rather than a slot
 * in the 0x20-byte unit block. */
static int process_texture_control3(rsx_state* state, u32 method, u32 data)
{
    u32 unit = (method - NV4097_SET_TEXTURE_CONTROL3) / 4;
    if (unit >= RSX_MAX_TEXTURES)
        return -1;
    if (state->textures[unit].control3 == data)
        return 0;
    state->textures[unit].control3 = data;
    state->textures[unit].dirty = 1;
    state->texture_dirty = 1;
    state->texture_dirty_mask |= (1u << unit);
    return 0;
}

/* ---------------------------------------------------------------------------
 * Vertex attribute method processing
 *
 * FORMAT registers: 0x1740 + attrib*4  (16 attributes)
 * OFFSET registers: 0x1680 + attrib*4  (16 attributes)
 * -----------------------------------------------------------------------*/

static int process_vertex_attrib_method(rsx_state* state, u32 method, u32 data)
{
    if (method >= NV4097_SET_VERTEX_DATA_ARRAY_FORMAT &&
        method < NV4097_SET_VERTEX_DATA_ARRAY_FORMAT + RSX_MAX_VERTEX_ATTRIBS * 4) {
        u32 index = (method - NV4097_SET_VERTEX_DATA_ARRAY_FORMAT) / 4;
        rsx_vertex_attrib* attr = &state->vertex_attribs[index];

        /*
         * Format register layout:
         *   [3:0]   type   (float, half, ubyte, short, etc.)
         *   [7:4]   size   (number of components: 1-4)
         *   [15:8]  stride (bytes between consecutive elements)
         *   [16]    enable
         */
        if (attr->format != data) {
            attr->type      = data & 0xF;
            attr->size      = (data >> 4) & 0xF;
            attr->stride    = (data >> 8) & 0xFF;
            attr->frequency = (data >> 16) & 0xFFFF;   /* instancing divisor */
            /* SIZE (the component count) is what enables the attribute: NV4097 uses
             * size == 0 to mean "this array is off". Keying off `type` instead marked
             * every unused slot enabled-with-zero-components, because PSGL writes a
             * bare type (e.g. 0x00000002 = float32, size 0, stride 0) into the slots
             * it is NOT using -- so the input layout was built from 16 attributes of
             * which most were degenerate, and the draws rasterized nothing. */
            attr->enabled   = (attr->size != 0);
            attr->format    = data;
            state->vertex_dirty = 1;
            g_rsx_vattr_gen++;
        }
        return 0;
    }

    if (method >= NV4097_SET_VERTEX_DATA_ARRAY_OFFSET &&
        method < NV4097_SET_VERTEX_DATA_ARRAY_OFFSET + RSX_MAX_VERTEX_ATTRIBS * 4) {
        u32 index = (method - NV4097_SET_VERTEX_DATA_ARRAY_OFFSET) / 4;
        if (state->vertex_attribs[index].offset != data) {
            state->vertex_attribs[index].offset = data;
            state->vertex_dirty = 1;
            g_rsx_vattr_gen++;
        }
        return 0;
    }

    return -1;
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

static inline void frame_vert_account(const rsx_state* st, u32 count)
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

static inline void rsx_stencil_log(const rsx_state* st)
{
    if (__builtin_expect(s_stencil_log_cap == 0 || s_stencil_log_n >= s_stencil_log_cap, 1)) {
        if (__builtin_expect(s_stencil_log_cap >= 0, 1)) return;
    }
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
static int s_mvp_dbg_on = -1;
static int s_unk_ns = 0;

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

static RSX_COLD_NOINLINE void rsx_log_aa_control(u32 data, u32 fp)
{
    static u32 seen[32]; static int ns = 0;
    if (ns >= 32) return;
    for (int i = 0; i < ns; i++) if (seen[i] == data) return;
    seen[ns++] = data;
    fprintf(stderr, "[AA] ANTI_ALIASING_CONTROL = 0x%08X (msaa %u, alpha-to-coverage %u, alpha-to-one %u, sample mask 0x%04X; fp 0x%X)\n",
            data, data & 1u, (data >> 4) & 1u, (data >> 8) & 1u, data >> 16, fp);
}

static RSX_COLD_NOINLINE void rsx_log_mrt_mask(u32 data, u32 fp)
{
    static u32 seen[16]; static int ns = 0;
    if (ns >= 16) return;
    for (int i = 0; i < ns; i++) if (seen[i] == data) return;
    seen[ns++] = data;
    fprintf(stderr, "[MRT] colour mask MRT = 0x%08X (fp 0x%X)\n", data, fp);
}

static RSX_COLD_NOINLINE void rsx_log_mrt_blend(u32 data, int blend_en, u32 fp)
{
    static u32 seen[16]; static int ns = 0;
    if (ns >= 16) return;
    for (int i = 0; i < ns; i++) if (seen[i] == data) return;
    seen[ns++] = data;
    fprintf(stderr, "[MRT] blend enable MRT = 0x%08X (RT0 blend %d, fp 0x%X)\n", data, blend_en, fp);
}

static RSX_COLD_NOINLINE void rsx_log_clear(const rsx_state* state, u32 data)
{
    static int _c = 0;
    if (_c < 12) { _c++; fprintf(stderr, "[RSX] CLEAR_SURFACE mask=0x%X color=0x%08X\n", data, state->color_clear_value); }
    static long cl = -2; static long n = 0;
    if (cl == -2) { const char* e = getenv("CLEAR_LOG"); cl = e ? atol(e) : -1; }
    if (cl >= 0 && n++ >= cl && n < cl + 60000)
        fprintf(stderr, "[CLR] #%ld mask=0x%X surf=0x%X ct=0x%X zeta=0x%X color=0x%08X zs=0x%08X\n", n, data,
                state->surface_color_offset[0], state->color_target, state->surface_zeta_offset,
                state->color_clear_value, state->zstencil_clear_value);
}

static RSX_COLD_NOINLINE void rsx_log_depth_range(float mn, float mx, u32 fp)
{
    static float seen[16][2]; static int ns = 0;
    if (ns >= 16) return;
    for (int i = 0; i < ns; i++) if (seen[i][0] == mn && seen[i][1] == mx) return;
    seen[ns][0] = mn; seen[ns][1] = mx; ns++;
    fprintf(stderr, "[RSX] depth range [%g, %g] (fp 0x%X)\n", mn, mx, fp);
}

static RSX_COLD_NOINLINE void rsx_log_depth_bounds(int en, float mn, float mx, u32 fp)
{
    static u32 seen[16][3]; static int ns = 0;
    if (ns >= 16) return;
    u32 bmn, bmx; memcpy(&bmn, &mn, 4); memcpy(&bmx, &mx, 4);
    for (int i = 0; i < ns; i++) if (seen[i][0] == (u32)en && seen[i][1] == bmn && seen[i][2] == bmx) return;
    seen[ns][0] = (u32)en; seen[ns][1] = bmn; seen[ns][2] = bmx; ns++;
    fprintf(stderr, "[RSX] depth bounds %s [%g, %g] (fp 0x%X)\n", en ? "ON" : "off", mn, mx, fp);
}

static RSX_COLD_NOINLINE void rsx_log_fog(u32 mode, float p0, float p1)
{
    static u32 seen[24][3]; static int ns = 0;
    if (ns >= 24) return;
    u32 bp0, bp1; memcpy(&bp0, &p0, 4); memcpy(&bp1, &p1, 4);
    for (int i = 0; i < ns; i++) if (seen[i][0] == mode && seen[i][1] == bp0 && seen[i][2] == bp1) return;
    seen[ns][0] = mode; seen[ns][1] = bp0; seen[ns][2] = bp1; ns++;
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
    static int _n = 0;
    if (s_load_dbg_on && _n < 200) { _n++; fprintf(stderr, "[LOAD] transform_constant_load = %u\n", data); }
}

static RSX_COLD_NOINLINE void rsx_log_tconst(u32 load, u32 slot, u32 lane, float f)
{
    if (s_tconst_dbg_on < 0) s_tconst_dbg_on = getenv("TCONST_DBG") ? 1 : 0;
    if (s_seq_dbg_on < 0) s_seq_dbg_on = getenv("SEQ_DBG") ? 1 : 0;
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

static RSX_COLD_NOINLINE void rsx_log_draw_arrays(const rsx_state* state, u32 first, u32 count)
{
    static int _d = 0;
    if (_d < 32) { _d++; fprintf(stderr, "[RSX] DRAW_ARRAYS prim=%u first=%u count=%u\n", state->primitive_type, first, count); }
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
}

static RSX_COLD_NOINLINE void rsx_log_draw_indexed(const rsx_state* state, u32 first, u32 count)
{
    static int _d = 0;
    if (_d < 8) {
        _d++;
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

/* v221C DCOAL (see cellGcmSys.c gcm_dcoal_*): one DRAW_INDEX_ARRAY RUN = the contiguous (first, 256) arguments of ONE
 * non-incrementing DRAW_INDEX_ARRAY packet, handed to the back end as a single draw_indexed(first, total). Nothing can
 * change state between the arguments of one packet, so this is exactly the per-argument handler below with the counts
 * summed. Only used when the back end set g_rsx_dcoal_ok (it splits/chunks counts > 256 itself). */
volatile int g_rsx_dcoal_ok = 0;
void rsx_draw_index_run(rsx_state* state, u32 first, u32 count)
{
    frame_vert_account(state, count);
    ps3_ms("rsx:draw_indexed");
    rsx_backend* const bk = s_backend;
    if (__builtin_expect(bk != NULL && bk->draw_indexed != NULL, 1)) {
        rsx_stencil_log(state);
        bk->draw_indexed(bk->userdata, state->primitive_type, first, count);
    }
}
/* Wave 27: fast SET_BEGIN_END(prim != 0) directly from cellGcmSys.c O(1) switch (bypasses rsx_process_method) */
void rsx_begin_draw_fast(rsx_state* state, u32 data)
{
    state->primitive_type = data;
    state->in_begin_end = 1;
    state->begin_epoch++;
    g_rsx_frame_draws++;
    if (__builtin_expect(state->imm_count != 0u, 0)) state->imm_count = 0;
    rsx_backend* const bk = s_backend;
    if (__builtin_expect(bk != NULL, 1)) {
        if (__builtin_expect(state->surface_dirty, 0)) {
            state->surface_dirty = 0;
            if (bk->set_render_target) bk->set_render_target(bk->userdata, state);
        }
        if (__builtin_expect(state->viewport_dirty, 0)) {
            state->viewport_dirty = 0;
            if (bk->set_viewport) bk->set_viewport(bk->userdata, state);
        }
        if (__builtin_expect(state->blend_dirty, 0)) {
            state->blend_dirty = 0;
            if (bk->set_blend) bk->set_blend(bk->userdata, state);
        }
        if (__builtin_expect(state->depth_dirty | state->stencil_dirty, 0)) {
            state->depth_dirty = 0;
            state->stencil_dirty = 0;
            if (bk->set_depth_stencil) bk->set_depth_stencil(bk->userdata, state);
        }
        if (__builtin_expect(state->color_mask_dirty, 0)) {
            state->color_mask_dirty = 0;
            if (bk->set_color_mask) bk->set_color_mask(bk->userdata, state);
        }
        if (__builtin_expect(state->alpha_dirty, 0)) {
            state->alpha_dirty = 0;
            if (bk->set_alpha_test) bk->set_alpha_test(bk->userdata, state);
        }
        if (__builtin_expect(state->shader_dirty, 0)) {
            state->shader_dirty = 0;
            if (bk->set_shader) bk->set_shader(bk->userdata, state);
        }
        if (state->vertex_dirty) {
            state->vertex_dirty = 0;
            if (bk->set_vertex_attribs) bk->set_vertex_attribs(bk->userdata, state);
        }
        if (state->texture_dirty) {
            state->texture_dirty = 0;
            if (bk->bind_texture) {
                u32 tm = state->texture_dirty_mask;
                state->texture_dirty_mask = 0;
                while (tm) {
                    const u32 i = (u32)__builtin_ctz(tm);
                    tm &= tm - 1u;
                    rsx_texture_state* const tex = &state->textures[i];
                    const u32 base_fmt = (tex->format >> 8) & 0x9Fu;
                    bk->bind_texture(bk->userdata, i, tex);
                    if (__builtin_expect(base_fmt == 0x81u, 0)) {
                        g_rsx_tex_b8_maybe = 1;
                    } else if (__builtin_expect(g_rsx_tex_b8_maybe != 0 &&
                                                (tex->image_rect & 0xFFFFu) != 0u &&
                                                (tex->image_rect >> 16) != 0u, 0)) {
                        g_rsx_tex_b8_maybe = 0;
                    }
                    tex->dirty = 0;
                }
            } else {
                state->texture_dirty_mask = 0;
            }
        }
    }
}
int rsx_process_method(rsx_state* state, u32 method, u32 data)
{
    static u32 s_sem_off = 0;
    if (__builtin_expect(s_any_trace != 0, 0))
        rsx_trace_init_and_run(state, method, data);

    /* Fast O(1) switch for single-address NV4097/NV406E methods (replaces the old 40-branch if-chain). */
    switch (method) {
    case NV4097_SET_INDEX_ARRAY_ADDRESS:
        state->index_array_offset = data;
        return 0;
    case NV4097_SET_INDEX_ARRAY_DMA:
        state->index_array_dma = data;
        return 0;
    case NV4097_SET_BEGIN_END:
        if (data != 0) {
            if (__builtin_expect(s_fp_dump_on != 0, 0)) rsx_fp_dump_check(state);
            rsx_begin_draw_fast(state, data);
        } else {
            state->in_begin_end = 0;
            if (__builtin_expect(state->imm_count != 0 && s_backend && s_backend->draw_arrays, 0))
                rsx_imm_draw(state);
            state->imm_count = 0;
        }
        return 0;
    case NV4097_DRAW_INDEX_ARRAY: {
        u32 first = data & 0xFFFFFFu;
        u32 count = ((data >> 24) & 0xFFu) + 1u;
        { static int _d = 0; if (__builtin_expect(_d < 8, 0)) { _d++; rsx_log_draw_indexed(state, first, count); } }
        rsx_draw_index_run(state, first, count);
        return 0;
    }
    case NV4097_DRAW_ARRAYS: {
        u32 first = data & 0xFFFFFFu;
        u32 count = ((data >> 24) & 0xFFu) + 1u;
        { static int _d = 0; if (__builtin_expect(_d < 32 || s_seq_dbg_on != 0 || s_mvp_dbg_on != 0, 0)) { _d++; rsx_log_draw_arrays(state, first, count); } }
        frame_vert_account(state, count);
        ps3_ms("rsx:draw_arrays");
        rsx_backend* const bk = s_backend;
        if (__builtin_expect(bk != NULL && bk->draw_arrays != NULL, 1)) {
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
    /* NV4097_SET_VERTEX_DATA_BASE_INDEX (20 bits): added to indexed-draw indices before vertex fetch. */
    case 0x0000173C:
        state->vertex_base_index = data & 0xFFFFFu;
        g_rsx_vattr_gen++;
        return 0;
    case 0x1D6C:
        s_sem_off = data;
        return 0;
    case 0x1D70: {
        extern void vm_write32(uint32_t a, uint32_t v);
        if (g_rsx_vtx_sync) g_rsx_vtx_sync();
        u32 val = (data & 0xff00ff00u) | ((data >> 16) & 0xffu) | ((data & 0xffu) << 16);
        u32 addr = VM_HLE_INJECT_BASE + (s_sem_off & 0x00FFFFFFu);
        vm_write32(addr, val);
        { static int _l = 0; if (__builtin_expect(_l < 8, 0)) { _l++; rsx_log_label_write(addr, val, data); } }
        return 0;
    }
    case 0x1D74: {
        extern void vm_write32(uint32_t a, uint32_t v);
        if (g_rsx_vtx_sync) g_rsx_vtx_sync();
        vm_write32(VM_HLE_INJECT_BASE + (s_sem_off & 0x00FFFFFFu), data);
        return 0;
    }
    case NV4097_SET_VIEWPORT_HORIZONTAL:
        state->viewport_x = data & 0xFFFFu;
        state->viewport_w = (data >> 16) & 0xFFFFu;
        state->viewport_dirty = 1;
        return 0;
    case NV4097_SET_VIEWPORT_VERTICAL:
        state->viewport_y = data & 0xFFFFu;
        state->viewport_h = (data >> 16) & 0xFFFFu;
        state->viewport_dirty = 1;
        return 0;
    case 0x1D7C: {
        extern u32 g_rsx_aa_control;
        g_rsx_aa_control = data;
        rsx_log_aa_control(data, state->shader_program);
        return 0;
    }
    case 0x0370:
        state->color_mask_mrt = data;
        state->mrt_seen |= 1;
        state->color_mask_dirty = 1;
        rsx_log_mrt_mask(data, state->shader_program);
        return 0;
    case 0x036C:
        state->blend_enable_mrt = data;
        state->mrt_seen |= 2;
        state->blend_dirty = 1;
        rsx_log_mrt_blend(data, state->blend_enable, state->shader_program);
        return 0;
    case NV4097_SET_COLOR_MASK:
        state->color_mask = data;
        state->color_mask_dirty = 1;
        return 0;
    case NV4097_SET_ALPHA_TEST_ENABLE:
        state->alpha_test_enable = data ? 1 : 0;
        state->alpha_dirty = 1;
        return 0;
    case NV4097_SET_ALPHA_FUNC:
        state->alpha_func = data;
        state->alpha_dirty = 1;
        return 0;
    case NV4097_SET_ALPHA_REF:
        state->alpha_ref = data;
        state->alpha_dirty = 1;
        return 0;
    case NV4097_SET_COLOR_CLEAR_VALUE:
        state->color_clear_value = data;
        return 0;
    case NV4097_SET_ZSTENCIL_CLEAR_VALUE:
        state->zstencil_clear_value = data;
        return 0;
    case NV4097_CLEAR_SURFACE:
        rsx_log_clear(state, data);
        if (s_backend && s_backend->clear) {
            float depth = (float)(state->zstencil_clear_value >> 8) / (float)0xFFFFFF;
            u8 stencil = state->zstencil_clear_value & 0xFF;
            s_backend->clear(s_backend->userdata, data,
                             state->color_clear_value, depth, stencil);
        }
        return 0;
    case NV4097_SET_BLEND_ENABLE:
        state->blend_enable = data ? 1 : 0;
        state->blend_dirty = 1;
        return 0;
    case NV4097_SET_BLEND_FUNC_SFACTOR:
        state->blend_sfactor = data;
        state->blend_dirty = 1;
        return 0;
    case NV4097_SET_BLEND_FUNC_DFACTOR:
        state->blend_dfactor = data;
        state->blend_dirty = 1;
        return 0;
    case NV4097_SET_BLEND_EQUATION:
        state->blend_equation = data;
        state->blend_dirty = 1;
        return 0;
    case NV4097_SET_DEPTH_TEST_ENABLE:
        state->depth_test_enable = data ? 1 : 0;
        state->depth_dirty = 1;
        return 0;
    case NV4097_SET_DEPTH_FUNC:
        state->depth_func = data;
        state->depth_dirty = 1;
        return 0;
    case NV4097_SET_DEPTH_MASK:
        state->depth_mask = data ? 1 : 0;
        state->depth_dirty = 1;
        return 0;
    case 0x0394: {
        float f; memcpy(&f, &data, 4);
        state->clip_min = f;
        return 0;
    }
    case 0x0398: {
        float f; memcpy(&f, &data, 4);
        state->clip_max = f;
        rsx_log_depth_range(state->clip_min, state->clip_max, state->shader_program);
        return 0;
    }
    case 0x0380:
        state->depth_bounds_enable = data ? 1 : 0;
        state->depth_dirty = 1;
        rsx_log_depth_bounds(state->depth_bounds_enable, state->depth_bounds_min, state->depth_bounds_max, state->shader_program);
        return 0;
    case 0x0384: {
        float f; memcpy(&f, &data, 4);
        state->depth_bounds_min = f;
        state->depth_dirty = 1;
        rsx_log_depth_bounds(state->depth_bounds_enable, state->depth_bounds_min, state->depth_bounds_max, state->shader_program);
        return 0;
    }
    case 0x0388: {
        float f; memcpy(&f, &data, 4);
        state->depth_bounds_max = f;
        state->depth_dirty = 1;
        rsx_log_depth_bounds(state->depth_bounds_enable, state->depth_bounds_min, state->depth_bounds_max, state->shader_program);
        return 0;
    }
    case 0x032C: state->stencil_wmask = data; state->stencil_dirty = 1; return 0;
    case 0x0348: state->stencil2_enable = data ? 1 : 0; state->stencil_dirty = 1; return 0;
    case 0x034C: state->bstencil_wmask = data; state->stencil_dirty = 1; return 0;
    case 0x0350: state->bstencil_func = data; state->stencil_dirty = 1; return 0;
    case 0x0354: state->bstencil_ref = data; state->stencil_dirty = 1; return 0;
    case 0x0358: state->bstencil_mask = data; state->stencil_dirty = 1; return 0;
    case 0x035C: state->bstencil_op_fail = data; state->stencil_dirty = 1; return 0;
    case 0x0360: state->bstencil_op_zfail = data; state->stencil_dirty = 1; return 0;
    case 0x0364: state->bstencil_op_zpass = data; state->stencil_dirty = 1; return 0;
    case NV4097_SET_STENCIL_TEST_ENABLE:
        state->stencil_test_enable = data ? 1 : 0;
        state->stencil_dirty = 1;
        return 0;
    case NV4097_SET_STENCIL_FUNC:
        state->stencil_func = data;
        state->stencil_dirty = 1;
        return 0;
    case NV4097_SET_STENCIL_FUNC_REF:
        state->stencil_ref = data;
        state->stencil_dirty = 1;
        return 0;
    case NV4097_SET_STENCIL_FUNC_MASK:
        state->stencil_mask = data;
        state->stencil_dirty = 1;
        return 0;
    case NV4097_SET_STENCIL_OP_FAIL:
        state->stencil_op_fail = data;
        state->stencil_dirty = 1;
        return 0;
    case NV4097_SET_STENCIL_OP_ZFAIL:
        state->stencil_op_zfail = data;
        state->stencil_dirty = 1;
        return 0;
    case NV4097_SET_STENCIL_OP_ZPASS:
        state->stencil_op_zpass = data;
        state->stencil_dirty = 1;
        return 0;
    case NV4097_SET_CULL_FACE_ENABLE:
        state->cull_face_enable = data ? 1 : 0;
        return 0;
    case NV4097_SET_CULL_FACE:
        state->cull_face = data;
        return 0;
    case NV4097_SET_FRONT_FACE:
        state->front_face = data;
        return 0;
    case NV4097_SET_SHADER_PROGRAM:
        if (state->shader_program != data) {
            state->shader_program = data;
            state->fragment_program_addr = data & ~0x3u;
            state->shader_dirty = 1;
        }
        return 0;
    case NV4097_SET_TRANSFORM_PROGRAM_LOAD:
        state->vp_ucode_write = data * 16;
        if (state->transform_program_load != data) {
            state->transform_program_load = data;
            state->shader_dirty = 1;
        }
        return 0;
    case NV4097_SET_TRANSFORM_PROGRAM_START:
        if (state->transform_program_start != data) {
            state->transform_program_start = data;
            state->vp_dirty = 1;
            state->shader_dirty = 1;
        }
        return 0;
    case NV4097_SET_VERTEX_ATTRIB_OUTPUT_MASK:
        state->vertex_attrib_output_mask = data;
        return 0;
    case NV4097_SET_TRANSFORM_CONSTANT_LOAD:
        if (__builtin_expect(s_load_dbg_on != 0, 0)) rsx_log_tc_load(data);
        state->transform_constant_load = data;
        return 0;
    case 0x08CC:
        state->fog_mode = data;
        rsx_log_fog(state->fog_mode, state->fog_param[0], state->fog_param[1]);
        return 0;
    case 0x08D0:
    case 0x08D4: {
        float f; memcpy(&f, &data, 4);
        state->fog_param[(method - 0x08D0) >> 2] = f;
        rsx_log_fog(state->fog_mode, state->fog_param[0], state->fog_param[1]);
        return 0;
    }
    case NV4097_SET_SHADER_CONTROL:
        if (state->shader_control != data) {
            state->shader_control = data;
            state->shader_dirty = 1;
        }
        return 0;
    case NV4097_SET_SCISSOR_HORIZONTAL:
        state->scissor_x = data & 0xFFFFu;
        state->scissor_w = (data >> 16) & 0xFFFFu;
        return 0;
    case NV4097_SET_SCISSOR_VERTICAL:
        state->scissor_y = data & 0xFFFFu;
        state->scissor_h = (data >> 16) & 0xFFFFu;
        return 0;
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

    /* Register-block methods */
    if (method >= NV4097_SET_TRANSFORM_PROGRAM &&
        method <  NV4097_SET_TRANSFORM_PROGRAM + 32 * 4) {
        u32 w = state->vp_ucode_write;
        if (w + 4 <= sizeof(state->vp_ucode)) {
            u32 old; memcpy(&old, &state->vp_ucode[w], 4);
            const int grew = (w + 4 > state->vp_ucode_bytes);
            if (old != data || grew) {
                memcpy(&state->vp_ucode[w], &data, 4);
                if (grew) state->vp_ucode_bytes = w + 4;
                g_rsx_vp_gen++;
                state->vp_dirty = 1;
            }
            state->vp_ucode_write = w + 4;
        }
        return 0;
    }
    if (method >= NV4097_SET_TRANSFORM_CONSTANT &&
        method <  NV4097_SET_TRANSFORM_CONSTANT + 64 * 4) {
        u32 reg_offset = (method - NV4097_SET_TRANSFORM_CONSTANT) >> 2;
        u32 slot = state->transform_constant_load + (reg_offset >> 2);
        u32 lane = reg_offset & 3;
        if (slot < RSX_MAX_VERTEX_CONSTANTS) {
            if (__builtin_expect(s_tconst_dbg_on != 0 || s_seq_dbg_on != 0, 0)) {
                float f; memcpy(&f, &data, 4);
                rsx_log_tconst(state->transform_constant_load, slot, lane, f);
            }
            u32 old_bits;
            memcpy(&old_bits, &state->vertex_constants[slot][lane], 4);
            if (old_bits != data) {
                memcpy(&state->vertex_constants[slot][lane], &data, 4);
                if (!state->vertex_constants_dirty) {
                    state->vertex_constants_lo = slot;
                    state->vertex_constants_hi = slot;
                    state->vertex_constants_dirty = 1;
                } else {
                    if (slot < state->vertex_constants_lo) state->vertex_constants_lo = slot;
                    if (slot > state->vertex_constants_hi) state->vertex_constants_hi = slot;
                }
            }
        }
        return 0;
    }
    if ((method >= 0x200 && method <= 0x23C) ||
        (method >= 0x280 && method <= 0x28C))
        return process_surface_method(state, method, data);

    if (method >= 0x1A00 && method < 0x1A00 + RSX_MAX_TEXTURES * 0x20)
        return process_texture_method(state, method, data);

    if (method >= NV4097_SET_TEXTURE_CONTROL3 &&
        method < NV4097_SET_TEXTURE_CONTROL3 + RSX_MAX_TEXTURES * 4)
        return process_texture_control3(state, method, data);

    if (method >= NV4097_SET_VERTEX_TEXTURE_OFFSET &&
        method < NV4097_SET_VERTEX_TEXTURE_OFFSET + RSX_MAX_VERTEX_TEXTURES * 0x20)
        return process_vertex_texture_method(state, method, data);

    if (method >= 0x1740 && method < 0x1740 + RSX_MAX_VERTEX_ATTRIBS * 4)
        return process_vertex_attrib_method(state, method, data);

    if (method >= 0x1680 && method < 0x1680 + RSX_MAX_VERTEX_ATTRIBS * 4)
        return process_vertex_attrib_method(state, method, data);

    if (method >= 0x0A20 && method < 0x0A30) {
        float v; memcpy(&v, &data, 4);
        state->viewport_offset[(method - 0x0A20) >> 2] = v;
        return 0;
    }
    if (method >= 0x0A30 && method < 0x0A40) {
        float v; memcpy(&v, &data, 4);
        state->viewport_scale[(method - 0x0A30) >> 2] = v;
        return 0;
    }

    if (method >= 0x1880u && method < 0x1880u + RSX_MAX_VERTEX_ATTRIBS * 8u) {
        u32 idx  = (method - 0x1880u) >> 3;
        u32 lane = ((method - 0x1880u) >> 2) & 1;
        u32 old_bits;
        memcpy(&old_bits, &state->vertex_data4f[idx][lane], 4);
        int chg = (old_bits != data);
        if (chg) memcpy(&state->vertex_data4f[idx][lane], &data, 4);
        if (lane == 1) {
            u32 z_old, w_old;
            memcpy(&z_old, &state->vertex_data4f[idx][2], 4);
            memcpy(&w_old, &state->vertex_data4f[idx][3], 4);
            if (z_old != 0u) { state->vertex_data4f[idx][2] = 0.0f; chg = 1; }
            if (w_old != 0x3F800000u) { state->vertex_data4f[idx][3] = 1.0f; chg = 1; }
        }
        if (chg) g_rsx_vattr_gen++;
        if (idx == 0 && lane == 1 && state->in_begin_end && state->imm_count < RSX_IMM_MAX_VERTS)
            memcpy(state->imm_verts[state->imm_count++], state->vertex_data4f, sizeof(state->vertex_data4f));
        return 0;
    }
    if (method >= 0x1940u && method < 0x1940u + RSX_MAX_VERTEX_ATTRIBS * 4u) {
        u32 idx = (method - 0x1940u) >> 2;
        const float nv[4] = {
            (float)((data >> 24) & 0xFF) / 255.0f,
            (float)((data >> 16) & 0xFF) / 255.0f,
            (float)((data >>  8) & 0xFF) / 255.0f,
            (float)( data        & 0xFF) / 255.0f
        };
        if (memcmp(state->vertex_data4f[idx], nv, sizeof(nv)) != 0) {
            memcpy(state->vertex_data4f[idx], nv, sizeof(nv));
            g_rsx_vattr_gen++;
        }
        return 0;
    }
    if (method >= 0x1C00u && method < 0x1C00u + RSX_MAX_VERTEX_ATTRIBS * 16u) {
        u32 idx  = (method - 0x1C00u) >> 4;
        u32 lane = ((method - 0x1C00u) >> 2) & 3;
        u32 old_bits;
        memcpy(&old_bits, &state->vertex_data4f[idx][lane], 4);
        if (old_bits != data) {
            memcpy(&state->vertex_data4f[idx][lane], &data, 4);
            g_rsx_vattr_gen++;
        }
        if (idx == 0 && lane == 3 && state->in_begin_end && state->imm_count < RSX_IMM_MAX_VERTS)
            memcpy(state->imm_verts[state->imm_count++], state->vertex_data4f, sizeof(state->vertex_data4f));
        if (__builtin_expect(s_vdata_dbg_on != 0, 0)) {
            float f; memcpy(&f, &data, 4);
            rsx_log_vdata4f(idx, lane, f);
        }
        return 0;
    }

    if (__builtin_expect(s_unk_ns < 96, 0)) rsx_log_unknown_method(method, data);
#ifndef NDEBUG
    static int s_unknown_count = 0;
    if (s_unknown_count < 50) {
        printf("[RSX] unknown method 0x%04X = 0x%08X\n", method, data);
        s_unknown_count++;
    }
#endif

    return -1;
}

/* ---------------------------------------------------------------------------
 * Command buffer parsing
 * -----------------------------------------------------------------------*/

int rsx_process_command_buffer(rsx_state* state, const u32* buf, u32 size)
{
    int methods_processed = 0;
    u32 pos = 0;
    u32 count = size / 4; /* size in dwords */

    { static int _c=0; if (count && (_c < 16 && _c++ < 16)) fprintf(stderr, "[RSX] process_cmd_buffer words=%u first_hdr=0x%08X\n", count, buf[0]); }
    while (pos < count) {
        u32 header = buf[pos++];
        u32 type = (header >> 29) & 0x7;

        if (type == 0 || type == 2) {
            /* Increasing or non-increasing method */
            u32 method = (header >> 2) & 0x7FF;
            method <<= 2; /* method addresses are dword-aligned */
            u32 num_data = (header >> 18) & 0x7FF;
            int increasing = (type == 0);

            for (u32 i = 0; i < num_data && pos < count; i++) {
                u32 data = buf[pos++];
                u32 m = increasing ? (method + i * 4) : method;
                rsx_process_method(state, m, data);
                methods_processed++;
            }
        } else if (type == 1) {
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

/* v39: last NV4097_SET_ANTI_ALIASING_CONTROL value (see the 0x1D7C handler). */
u32 g_rsx_aa_control = 0xFFFF0000u;
