/*
 * ps3recomp - RSX Fragment Program (NV40 ISA) → HLSL decompiler
 *
 * See rsx_fp_decompiler.h and docs/RSX_FRAGMENT_PROGRAM.md.
 *
 * The encoding (4 words / 16 bytes per instruction; CONST sources carry an
 * inline 16-byte constant in the following slot) is taken verbatim from
 * Mesa/nouveau nvfx_shader.h. Bit positions are spelled out as named macros
 * below so this file is self-documenting.
 */

#include <stdlib.h>
#include "rsx_fp_decompiler.h"
#include "ps3emu/blood_hybrid.h"
#include <stdio.h>
#include <string.h>

/* ---- DWORD 0 (OPDEST) --------------------------------------------------- */
#define FP_END              (1u << 0)
#define FP_OUT_REG_SHIFT    1
#define FP_OUT_REG_MASK     (63u << 1)
#define FP_OUT_HALF         (1u << 7)
#define FP_COND_WRITE       (1u << 8)
#define FP_OUT_MASK_SHIFT   9          /* X@9 Y@10 Z@11 W@12 */
#define FP_INPUT_SRC_SHIFT  13
#define FP_INPUT_SRC_MASK   (15u << 13)
#define FP_TEX_UNIT_SHIFT   17
#define FP_TEX_UNIT_MASK    (15u << 17)
#define FP_OPCODE_SHIFT     24
#define FP_OPCODE_MASK      (0x3Fu << 24)
#define FP_OUT_NONE         (1u << 30)
#define FP_OUT_SAT          (1u << 31)

/* ---- DWORD 1/2/3 (SRC0/1/2) --------------------------------------------- */
#define FP_REG_TYPE_SHIFT   0
#define FP_REG_TYPE_MASK    (3u << 0)
#define   FP_REG_TYPE_TEMP  0
#define   FP_REG_TYPE_INPUT 1
#define   FP_REG_TYPE_CONST 2
#define FP_SRC_REG_SHIFT    2
#define FP_SRC_REG_MASK     (63u << 2)
#define FP_SRC_HALF         (1u << 8)
#define FP_SRC_SWZ_SHIFT    9          /* X@9 Y@11 Z@13 W@15, 2 bits each */
#define FP_SRC_NEGATE       (1u << 17)
#define FP_SRC0_ABS         (1u << 29) /* in DWORD1 */
#define FP_SRC1_ABS         (1u << 18) /* in DWORD2 */
#define FP_BRANCH           (1u << 31) /* DWORD2 bit31: instruction is a branch */

/* ---- Execution-condition / condition-code fields (SRC0 = DWORD1) ---------
 * The NV40 fragment ISA predicates each instruction on a condition register
 * (CC0/CC1). Layout verified against RPCS3's RSXFragmentProgram.h SRC0 union
 * (exec_if_lt@18, exec_if_eq@19, exec_if_gr@20, cond_swizzle@21..28,
 * cond_mod_reg_index@30, cond_reg_index@31) and OPDEST.set_cond@8. All three
 * exec bits set (0b111) == unconditional (the default); none set == never.
 * Dropped entirely until now: MEASURED present in 4 of this capture's 43
 * fragment programs (scratch/a010_reports/fragment/, cond_detail_out.txt) —
 * genuine SET_CC→exec_if producer/consumer pairs (incl. conditional TEX). */
#define FP_EXEC_IF_LT       (1u << 18)
#define FP_EXEC_IF_EQ       (1u << 19)
#define FP_EXEC_IF_GR       (1u << 20)
#define FP_COND_SWZ_SHIFT   21          /* X@21 Y@23 Z@25 W@27, 2 bits each */
#define FP_COND_MOD_REG     (1u << 30)  /* set_cond WRITE target: cc0/cc1     */
#define FP_COND_REG         (1u << 31)  /* exec_if READ source:   cc0/cc1     */

/* ---- Opcodes ------------------------------------------------------------ */
enum {
    OP_NOP=0x00, OP_MOV=0x01, OP_MUL=0x02, OP_ADD=0x03, OP_MAD=0x04,
    OP_DP3=0x05, OP_DP4=0x06, OP_DST=0x07, OP_MIN=0x08, OP_MAX=0x09,
    OP_SLT=0x0A, OP_SGE=0x0B, OP_SLE=0x0C, OP_SGT=0x0D, OP_SNE=0x0E,
    OP_SEQ=0x0F, OP_FRC=0x10, OP_FLR=0x11, OP_KIL=0x12, OP_PK4B=0x13,
    OP_UP4B=0x14, OP_DDX=0x15, OP_DDY=0x16, OP_TEX=0x17, OP_TXP=0x18,
    OP_TXD=0x19, OP_RCP=0x1A, OP_RSQ=0x1B, OP_EX2=0x1C, OP_LG2=0x1D,
    OP_LIT=0x1E, OP_LRP=0x1F, OP_STR=0x20, OP_SFL=0x21, OP_COS=0x22,
    OP_SIN=0x23, OP_PK2H=0x24, OP_UP2H=0x25, OP_POW=0x26, OP_PK4UB=0x27,
    OP_UP4UB=0x28, OP_PK2US=0x29, OP_UP2US=0x2A, OP_DP2A=0x2E, OP_TXL=0x2F,
    OP_TXB=0x31, OP_RFL=0x36, OP_DP2=0x38, OP_NRM=0x39, OP_DIV=0x3A,
    OP_DIVSQ=0x3B, OP_LIF=0x3C, OP_FENCT=0x3D, OP_FENCB=0x3E
};

const char* rsx_fp_opcode_name(u32 op)
{
    switch (op) {
    case OP_NOP: return "NOP"; case OP_MOV: return "MOV"; case OP_MUL: return "MUL";
    case OP_ADD: return "ADD"; case OP_MAD: return "MAD"; case OP_DP3: return "DP3";
    case OP_DP4: return "DP4"; case OP_DST: return "DST"; case OP_MIN: return "MIN";
    case OP_MAX: return "MAX"; case OP_SLT: return "SLT"; case OP_SGE: return "SGE";
    case OP_SLE: return "SLE"; case OP_SGT: return "SGT"; case OP_SNE: return "SNE";
    case OP_SEQ: return "SEQ"; case OP_FRC: return "FRC"; case OP_FLR: return "FLR";
    case OP_KIL: return "KIL"; case OP_DDX: return "DDX"; case OP_DDY: return "DDY";
    case OP_TEX: return "TEX"; case OP_TXP: return "TXP"; case OP_TXD: return "TXD";
    case OP_RCP: return "RCP"; case OP_RSQ: return "RSQ"; case OP_EX2: return "EX2";
    case OP_LG2: return "LG2"; case OP_LIT: return "LIT"; case OP_LRP: return "LRP";
    case OP_STR: return "STR"; case OP_SFL: return "SFL"; case OP_COS: return "COS";
    case OP_SIN: return "SIN"; case OP_POW: return "POW"; case OP_DP2A: return "DP2A";
    case OP_TXL: return "TXL"; case OP_TXB: return "TXB"; case OP_RFL: return "RFL";
    case OP_DIV: return "DIV"; case OP_DP2: return "DP2"; case OP_NRM: return "NRM";
    case OP_DIVSQ: return "DIVSQ"; case OP_LIF: return "LIF";
    case OP_FENCT: return "FENCT"; case OP_FENCB: return "FENCB";
    default:     return "?";
    }
}

/* ------------------------------------------------------------------------- */

u32 rsx_fp_read_word(const u8* p)
{
    u32 be;
    memcpy(&be, p, 4);
#if defined(__clang__) || defined(__GNUC__)
    be = __builtin_bswap32(be);
#elif defined(_MSC_VER)
    be = _byteswap_ulong(be);
#else
    be = ((be >> 24) & 0xFFu) | ((be >> 8) & 0xFF00u) |
         ((be << 8) & 0xFF0000u) | ((be << 24) & 0xFF000000u);
#endif
    return (be << 16) | (be >> 16);   /* 16-bit half-word swap */
}

u32 rsx_fp_texture_mask(const u8* ucode, u32 max_bytes)
{
    if (!ucode) return 0xFFFFu;
    u32 mask = 0;
    for (u32 off = 0; off + 16 <= max_bytes; ) {
        u32 w0 = rsx_fp_read_word(ucode + off), w1 = rsx_fp_read_word(ucode + off + 4);
        u32 w2 = rsx_fp_read_word(ucode + off + 8), w3 = rsx_fp_read_word(ucode + off + 12);
        u32 op = (w0 & FP_OPCODE_MASK) >> FP_OPCODE_SHIFT;
        /* Branch destinations may extend past the first END instruction.
         * Keep all bindings for flow-control programs until CFG analysis exists. */
        if (w2 & FP_BRANCH) return 0xFFFFu;
        if (op == OP_TEX || op == OP_TXP || op == OP_TXD || op == OP_TXL || op == OP_TXB)
            mask |= 1u << ((w0 & FP_TEX_UNIT_MASK) >> FP_TEX_UNIT_SHIFT);
        off += 16;
        if ((w1 & 3u) == FP_REG_TYPE_CONST || (w2 & 3u) == FP_REG_TYPE_CONST ||
            (w3 & 3u) == FP_REG_TYPE_CONST) {
            if (off + 16 > max_bytes) return 0xFFFFu;
            off += 16;
        }
        if (w0 & FP_END) return mask;
    }
    return 0xFFFFu;
}

u32 rsx_fp_program_size(const u8* ucode, u32 max_bytes)
{
    if (!ucode) return 0;
    u32 off = 0;
    while (off + 16 <= max_bytes) {
        u32 w0 = rsx_fp_read_word(ucode + off + 0);
        u32 w1 = rsx_fp_read_word(ucode + off + 4);
        u32 w2 = rsx_fp_read_word(ucode + off + 8);
        u32 w3 = rsx_fp_read_word(ucode + off + 12);
        off += 16;
        /* A CONST source pulls an inline 16-byte constant slot. */
        if (((w1 & FP_REG_TYPE_MASK) >> FP_REG_TYPE_SHIFT) == FP_REG_TYPE_CONST ||
            ((w2 & FP_REG_TYPE_MASK) >> FP_REG_TYPE_SHIFT) == FP_REG_TYPE_CONST ||
            ((w3 & FP_REG_TYPE_MASK) >> FP_REG_TYPE_SHIFT) == FP_REG_TYPE_CONST) {
            if (off + 16 <= max_bytes) off += 16;
        }
        if (w0 & FP_END) return off;
    }
    return 0;
}

static int fp_instruction_has_constant(u32 w1, u32 w2, u32 w3)
{
    return
        ((w1 & FP_REG_TYPE_MASK) >> FP_REG_TYPE_SHIFT) ==
            FP_REG_TYPE_CONST ||
        ((w2 & FP_REG_TYPE_MASK) >> FP_REG_TYPE_SHIFT) ==
            FP_REG_TYPE_CONST ||
        ((w3 & FP_REG_TYPE_MASK) >> FP_REG_TYPE_SHIFT) ==
            FP_REG_TYPE_CONST;
}

unsigned long long g_rsx_fp_nonfinite_constants = 0;

/* An inline fragment constant is never legitimately non-finite.  A NaN one
 * poisons every pixel the program touches, which on an FP16 HDR target shows
 * up as a saturated white fill rather than as an obviously broken draw.
 * Substitute zero and count it so the underlying bad read stays visible. */
u32 rsx_fp_sanitize_constant_word(u32 w)
{
    /* Exact integer magnitude check for |f| <= 3.0e38f (bits 0x7F61B1E6u):
     * rejects NaN (> 0x7F800000), +-Inf (== 0x7F800000), and |f| > 3.0e38f
     * in a single integer compare with zero FP/XMM domain crossing. */
    if (__builtin_expect((w & 0x7FFFFFFFu) <= 0x7F61B1E6u, 1))
        return w;
    g_rsx_fp_nonfinite_constants++;
    return 0;
}

int rsx_fp_collect_constants(
    const u8* ucode, u32 max_bytes, rsx_fp_constant_block* out)
{
    if (!ucode || !out)
        return -1;
    memset(out, 0, sizeof(*out));

    u32 off = 0;
    while (off + 16 <= max_bytes) {
        const u32 w0 = rsx_fp_read_word(ucode + off + 0);
        const u32 w1 = rsx_fp_read_word(ucode + off + 4);
        const u32 w2 = rsx_fp_read_word(ucode + off + 8);
        const u32 w3 = rsx_fp_read_word(ucode + off + 12);
        off += 16;
        if (fp_instruction_has_constant(w1, w2, w3)) {
            if (off + 16 > max_bytes ||
                out->count >= RSX_FP_MAX_INLINE_CONSTANTS)
                return -1;
            for (u32 component = 0; component < 4; ++component)
                out->values[out->count][component] =
                    rsx_fp_sanitize_constant_word(
                        rsx_fp_read_word(ucode + off + component * 4));
            out->count++;
            off += 16;
        }
        if (w0 & FP_END)
            return (int)out->count;
    }
    return -1;
}

static inline u64 fp_hash_byte(u64 hash, u8 b)
{
    return (hash ^ (u64)b) * 1099511628211ull;
}

static inline u64 fp_hash_16(const u8* p, u64 h)
{
    h = fp_hash_byte(h, p[0]);  h = fp_hash_byte(h, p[1]);
    h = fp_hash_byte(h, p[2]);  h = fp_hash_byte(h, p[3]);
    h = fp_hash_byte(h, p[4]);  h = fp_hash_byte(h, p[5]);
    h = fp_hash_byte(h, p[6]);  h = fp_hash_byte(h, p[7]);
    h = fp_hash_byte(h, p[8]);  h = fp_hash_byte(h, p[9]);
    h = fp_hash_byte(h, p[10]); h = fp_hash_byte(h, p[11]);
    h = fp_hash_byte(h, p[12]); h = fp_hash_byte(h, p[13]);
    h = fp_hash_byte(h, p[14]); h = fp_hash_byte(h, p[15]);
    return h;
}

static u64 fp_hash_bytes(const void* data, u32 size, u64 hash)
{
    const u8* bytes = (const u8*)data;
    u32 i = 0;
    for (; i + 4u <= size; i += 4u) {
        hash = fp_hash_byte(hash, bytes[i + 0u]);
        hash = fp_hash_byte(hash, bytes[i + 1u]);
        hash = fp_hash_byte(hash, bytes[i + 2u]);
        hash = fp_hash_byte(hash, bytes[i + 3u]);
    }
    for (; i < size; ++i)
        hash = fp_hash_byte(hash, bytes[i]);
    return hash;
}

u64 rsx_fp_structural_hash(const u8* ucode, u32 max_bytes, u64 seed)
{
    if (!ucode)
        return 0;
    static const u32 structural_tag = 0x31535046u; /* "FPS1" */
    u64 hash = fp_hash_bytes(&structural_tag, sizeof(structural_tag), seed);
    u32 off = 0;
    u32 instruction_count = 0;
    u32 constant_count = 0;
    while (off + 16 <= max_bytes) {
        const u32 w0 = rsx_fp_read_word(ucode + off + 0);
        const u32 w1 = rsx_fp_read_word(ucode + off + 4);
        const u32 w2 = rsx_fp_read_word(ucode + off + 8);
        const u32 w3 = rsx_fp_read_word(ucode + off + 12);
        hash = fp_hash_16(ucode + off, hash);
        instruction_count++;
        off += 16;
        if (fp_instruction_has_constant(w1, w2, w3)) {
            if (off + 16 > max_bytes ||
                constant_count >= RSX_FP_MAX_INLINE_CONSTANTS)
                return 0;
            constant_count++;
            off += 16;
        }
        if (w0 & FP_END) {
            hash = fp_hash_bytes(
                &instruction_count, sizeof(instruction_count), hash);
            hash = fp_hash_bytes(
                &constant_count, sizeof(constant_count), hash);
            return hash;
        }
    }
    return 0;
}

u64 rsx_fp_literal_source_hash(
    const u8* ucode, u32 max_bytes, u64 seed)
{
    const u64 structural =
        rsx_fp_structural_hash(ucode, max_bytes, seed);
    if (!structural)
        return 0;
    rsx_fp_constant_block constants;
    if (rsx_fp_collect_constants(ucode, max_bytes, &constants) < 0)
        return 0;
    u64 hash = structural;
    for (u32 slot = 0; slot < constants.count; ++slot) {
        float value[4];
        for (u32 component = 0; component < 4; ++component)
            memcpy(
                &value[component],
                &constants.values[slot][component],
                sizeof(value[component]));
        char literal[128];
        const int length = snprintf(
            literal, sizeof(literal), "float4(%g,%g,%g,%g)",
            value[0], value[1], value[2], value[3]);
        if (length < 0 || (u32)length >= sizeof(literal))
            return 0;
        hash = fp_hash_bytes(literal, (u32)length, hash);
    }
    return hash;
}

int rsx_fp_constant_ring_plan(
    u32 used, u32 capacity, u32 data_bytes,
    u32* out_offset, u32* out_allocation_bytes)
{
    if (!out_offset || !out_allocation_bytes || data_bytes == 0)
        return -1;
    if (data_bytes > 0xFFFFFF00u)
        return -1;
    const u32 allocation = (data_bytes + 255u) & ~255u;
    if (allocation > capacity)
        return -1;
    if (used > capacity || allocation > capacity - used)
        return 0;
    *out_offset = used;
    *out_allocation_bytes = allocation;
    return 1;
}

int rsx_vertex_constant_ring_plan(
    u32 used, u32 capacity, u32 block_bytes, u32* out_offset)
{
    if (!out_offset || block_bytes == 0 || (block_bytes & 255u) != 0 ||
        block_bytes > capacity)
        return -1;
    if (used > capacity || block_bytes > capacity - used)
        return 0;
    *out_offset = used;
    return 1;
}

/* Bounded string appender. */
typedef struct { char* p; u32 cap; u32 len; int ok; } Out;

static inline void out_bytes(Out* o, const char* s, u32 n)
{
    if (!o->ok) return;
    if (o->len + n + 1u > o->cap) { o->ok = 0; return; }
    memcpy(o->p + o->len, s, n);
    o->len += n;
    o->p[o->len] = '\0';
}

#define out_lit(o, lit) out_bytes((o), "" lit "", (u32)(sizeof("" lit "") - 1u))

static inline void out_ch(Out* o, char ch)
{
    if (!o->ok) return;
    if (o->len + 2u > o->cap) { o->ok = 0; return; }
    o->p[o->len++] = ch;
    o->p[o->len] = '\0';
}

static inline void out_u32(Out* o, u32 v)
{
    if (!o->ok) return;
    if (v < 10u) {
        out_ch(o, (char)('0' + v));
        return;
    }
    char tmp[12];
    u32 n = 0;
    while (v) {
        tmp[n++] = (char)('0' + (v % 10u));
        v /= 10u;
    }
    if (o->len + n + 1u > o->cap) { o->ok = 0; return; }
    char* d = o->p + o->len;
    while (n) *d++ = tmp[--n];
    *d = '\0';
    o->len = (u32)(d - o->p);
}

static inline void out_i32(Out* o, int v)
{
    if (v < 0) { out_ch(o, '-'); out_u32(o, (u32)(-(long long)v)); }
    else       { out_u32(o, (u32)v); }
}

static void out_puts(Out* o, const char* s)
{
    out_bytes(o, s, (u32)strlen(s));
}

/* Decoded view of one source word. */
typedef struct {
    u32 type;       /* FP_REG_TYPE_* */
    u32 index;
    int half;
    int negate;
    int abs;
    char swz[5];    /* e.g. "xyzw" */
} Src;

static void decode_src(u32 w, int abs_bit, Src* s)
{
    static const char comp[4] = {'x','y','z','w'};
    s->type   = (w & FP_REG_TYPE_MASK) >> FP_REG_TYPE_SHIFT;
    s->index  = (w & FP_SRC_REG_MASK)  >> FP_SRC_REG_SHIFT;
    s->half   = (w & FP_SRC_HALF) ? 1 : 0;
    s->negate = (w & FP_SRC_NEGATE) ? 1 : 0;
    s->abs    = abs_bit ? 1 : 0;
    for (int i = 0; i < 4; i++)
        s->swz[i] = comp[(w >> (FP_SRC_SWZ_SHIFT + 2 * i)) & 3];
    s->swz[4] = '\0';
}

/* HLSL expression for the interpolated input selected by OPDEST.INPUT_SRC.
 * The backend's passthrough VS forwards COL0/COL1/FOG/TEXCOORD0..7; WPOS maps
 * to SV_POSITION (screen-space — an approximation of the RSX window coord). */
static const char* input_expr(u32 input_src)
{
    static const char* tc[8] = {
        "input.tc0", "input.tc1", "input.tc2", "input.tc3",
        "input.tc4", "input.tc5", "input.tc6", "input.tc7" };
    switch (input_src) {
    case 0x0: return "input.position"; /* WPOS */
    case 0x1: return "input.col0";     /* COL0 */
    case 0x2: return "input.col1";     /* COL1 */
    case 0x3: return "input.fog";      /* FOGC */
    default:
        if (input_src >= 0x4 && input_src <= 0xB) return tc[input_src - 0x4]; /* TC0..7 */
        /* v47: 0xE = FACING (+1 front, -1 back). inFamous' character shaders do
         * `MUL h0.xyz, r2, FACING` (two-sided normal) and NRM it; reading 0 here zeroed the
         * normal -> NaN -> black (v46 made NRM(0)=0 -> wrong, noisy normals = "flicker").
         * FP_FACE=0 -> old constant 0; FP_FACE_FLIP=1 -> inverted sign. */
        if (input_src == 0xE) {
            static int fm = -1;
            if (fm < 0) { const char* e = getenv("FP_FACE"); const char* f = getenv("FP_FACE_FLIP");
                          fm = (e && *e == '0') ? 0 : ((f && *f == '1') ? 2 : 1); }
            if (fm == 1) return "(input.rsx_face ? float4(1,1,1,1) : float4(-1,-1,-1,-1))";
            if (fm == 2) return "(input.rsx_face ? float4(-1,-1,-1,-1) : float4(1,1,1,1))";
        }
        return "float4(0,0,0,0)";      /* TC8/TC9 not plumbed */
    }
}

/* Build the swizzled/negated/abs'd HLSL for one source directly into `buf`.
 * Returns byte length written (excluding NUL). */
static inline u32 fmt_src_fast(const Src* s, u32 input_src, const float* k, int has_k,
                               int buffered, u32 constant_slot, char* buf)
{
    Out o = { buf, 200u, 0u, 1 };
    if (s->negate) out_lit(&o, "-(");
    if (s->abs)    out_lit(&o, "abs(");
    out_ch(&o, '(');
    if (s->type == FP_REG_TYPE_TEMP) {
        out_ch(&o, s->half ? 'h' : 'r');
        out_ch(&o, '[');
        out_u32(&o, s->index);
        out_ch(&o, ']');
    } else if (s->type == FP_REG_TYPE_INPUT) {
        out_puts(&o, input_expr(input_src));
    } else { /* CONST */
        if (buffered && has_k) {
            out_lit(&o, "fp_constants[");
            out_u32(&o, constant_slot);
            out_ch(&o, ']');
        } else if (has_k) {
            char lit[128];
            const int n = snprintf(lit, sizeof(lit), "float4(%g,%g,%g,%g)",
                                   k[0], k[1], k[2], k[3]);
            if (n > 0) out_bytes(&o, lit, (u32)n < sizeof(lit) ? (u32)n : (u32)(sizeof(lit) - 1u));
        } else {
            out_lit(&o, "float4(0,0,0,0)");
        }
    }
    out_lit(&o, ").");
    out_bytes(&o, s->swz, 4u);
    if (s->abs)    out_ch(&o, ')');
    if (s->negate) out_ch(&o, ')');
    return o.len;
}

/* Dest write-mask letters from OPDEST bits 9..12 (X..W). */
static inline u32 dest_mask_len(u32 op0, char* m)
{
    u32 n = 0;
    if (op0 & (1u << (FP_OUT_MASK_SHIFT + 0))) m[n++] = 'x';
    if (op0 & (1u << (FP_OUT_MASK_SHIFT + 1))) m[n++] = 'y';
    if (op0 & (1u << (FP_OUT_MASK_SHIFT + 2))) m[n++] = 'z';
    if (op0 & (1u << (FP_OUT_MASK_SHIFT + 3))) m[n++] = 'w';
    if (n == 0) { m[0] = 'x'; m[1] = 'y'; m[2] = 'z'; m[3] = 'w'; n = 4; }
    m[n] = '\0';
    return n;
}

/* CELL_GCM_SHADER_CONTROL_32_BITS_EXPORTS: when set, fragment output is fp32
 * (color = r0); when clear, output is fp16 (color = h0). Matches RPCS3
 * FragmentProgramDecompiler::BuildCode (gcm_enums.h). */
#define FP_CTRL_32BIT_EXPORTS 0x40u
/* CELL_GCM_SHADER_CONTROL_DEPTH_EXPORT: any of these bits set => the program
 * writes the fragment depth, always from the fp32 register r1.z (RPCS3
 * GLFragmentProgram insertMainEnd; NV_fragment_program). r1.z starts as the
 * fragment's own depth. Only exported when the program touches r1 at all.
 * inFamous builds its half-res depth (0x0F340000) this way; without it the
 * smoke particles depth-test against garbage and vanish. */
#define FP_CTRL_DEPTH_EXPORT 0x0Eu

/* The four colour exports live at fixed register indices, one set per export
 * width: r0/r2/r3/r4 with 32-bit exports and h0/h4/h6/h8 with 16-bit ones
 * (rsx_commands.h, SHADER_CONTROL 0x40; RPCS3 FragmentProgramDecompiler's
 * BuildCode table). Everything else in the file is a plain temp. */
#define FP_MAX_COLOR_TARGETS 4
static const u32 fp_export_reg[2][FP_MAX_COLOR_TARGETS] = {
    { 0, 2, 3, 4 },   /* 32-bit exports: r */
    { 0, 4, 6, 8 },   /* 16-bit exports: h */
};

/* Which colour target a destination register is, or -1 for a plain temp. */
static int fp_export_target(u32 index, int half)
{
    for (int t = 0; t < FP_MAX_COLOR_TARGETS; t++)
        if (fp_export_reg[half][t] == index) return t;
    return -1;
}

int rsx_fp_decompile(const u8* ucode, u32 max_bytes, u32 ctrl, char* out, u32 out_size)
{
    return rsx_fp_decompile_ex(ucode, max_bytes, ctrl, 0u, out, out_size);
}

static int rsx_fp_decompile_internal(
    const u8* ucode, u32 max_bytes, u32 ctrl, u32 tex_cube_mask,
    int buffered, char* out, u32 out_size, u32* out_constant_count)
{
    if (!ucode || !out || out_size == 0) return -1;

    u32 buffered_constant_count = 0;
    if (out_constant_count)
        *out_constant_count = 0;

    /* The BODY is emitted first and the preamble is inserted in front of it
     * afterwards. main's signature names the return type, and the return type
     * is a struct as soon as the program turns out to write a second colour
     * export -- which is only known once every instruction has been decoded.
     * Emitting the preamble here would mean guessing it. */
    Out o = { out, out_size, 0, 1 };
    out[0] = '\0';
    out_lit(&o,
        "    float4 r[48]; float4 h[48];\n"
        /* Fully initialise both register files: RSX programs routinely read a
         * register lane before writing it (the hardware reads undefined), but
         * HLSL rejects use-before-init (error X4000). Zero everything. */
        "    [unroll] for (int _i = 0; _i < 48; _i++) { r[_i] = (float4)0; h[_i] = (float4)0; }\n"
        /* Condition-code registers for exec_if predication / set_cond. Reset
         * to 0 (NV40 CC power-up state). Dead in non-predicated programs. */
        "    float4 cc0 = (float4)0; float4 cc1 = (float4)0;\n");
    const int depth_ctrl = (ctrl != RSX_FP_CTRL_AUTO) && (ctrl & FP_CTRL_DEPTH_EXPORT);
    if (depth_ctrl)
        out_lit(&o, "    r[1].z = input.position.z;\n");
    const u32 body_start = o.len;
    (void)body_start;
    int touched_r1 = 0;
    int ended = 0;

    /* Which colour export each register file received a write to, indexed
     * [half][target]. The whole file is tracked, not just target 0, because
     * the highest one written decides how many SV_TARGETs come out. */
    int wrote[2][FP_MAX_COLOR_TARGETS];
    memset(wrote, 0, sizeof wrote);
    int count = 0;
    u32 off = 0;
    u32 constant_slot = 0;

    /* Open IFE/LOOP/REP blocks: the byte offset each one's else branch starts
     * at (0 = none) and where it ends. See the branch case below. */
    enum { FP_MAX_BLOCKS = 32 };
    u32 blk_else[FP_MAX_BLOCKS], blk_end[FP_MAX_BLOCKS];
    int blk_loop[FP_MAX_BLOCKS];
    int n_blk = 0, n_loop = 0, loops_open = 0;

    while (off + 16 <= max_bytes) {
        /* Close blocks ending here, innermost first, then open an else. Ends
         * before elses, as RPCS3's FragmentProgramDecompiler::Decompile does. */
        while (n_blk > 0 && blk_end[n_blk - 1] == off) {
            out_lit(&o, "    }\n");
            loops_open -= blk_loop[--n_blk];
        }
        if (n_blk > 0 && blk_else[n_blk - 1] == off) {
            out_lit(&o, "    } else {\n");
            blk_else[n_blk - 1] = 0;
        }
        u32 w0 = rsx_fp_read_word(ucode + off + 0);
        u32 w1 = rsx_fp_read_word(ucode + off + 4);
        u32 w2 = rsx_fp_read_word(ucode + off + 8);
        u32 w3 = rsx_fp_read_word(ucode + off + 12);
        off += 16;
        count++;

        u32 opcode    = (w0 & FP_OPCODE_MASK) >> FP_OPCODE_SHIFT;
        u32 input_src = (w0 & FP_INPUT_SRC_MASK) >> FP_INPUT_SRC_SHIFT;
        u32 tex_unit  = (w0 & FP_TEX_UNIT_MASK) >> FP_TEX_UNIT_SHIFT;
        int is_branch = (w2 & FP_BRANCH) ? 1 : 0;

        /* Execution condition (exec_if) + condition-code write (set_cond).
         * Faithful to RPCS3 FragmentProgramDecompiler {GetRawCond, AddCodeCond,
         * SetDst}: all-set == unconditional, none-set == never, otherwise a
         * per-component select of the result vs the destination, gated by a
         * sign test of the cond-swizzled CC register. */
        int exec_lt   = (w1 & FP_EXEC_IF_LT) ? 1 : 0;
        int exec_eq   = (w1 & FP_EXEC_IF_EQ) ? 1 : 0;
        int exec_gr   = (w1 & FP_EXEC_IF_GR) ? 1 : 0;
        int is_uncond = (exec_lt && exec_eq && exec_gr);
        int is_never  = (!exec_lt && !exec_eq && !exec_gr);
        int set_cond  = (w0 & FP_COND_WRITE) ? 1 : 0;
        u32 cc_read   = (w1 & FP_COND_REG)     ? 1u : 0u;
        u32 cc_write  = (w1 & FP_COND_MOD_REG) ? 1u : 0u;
        static const char comp_c[4] = {'x','y','z','w'};
        char cswz[5];
        cswz[0] = comp_c[(w1 >> (FP_COND_SWZ_SHIFT + 0)) & 3];
        cswz[1] = comp_c[(w1 >> (FP_COND_SWZ_SHIFT + 2)) & 3];
        cswz[2] = comp_c[(w1 >> (FP_COND_SWZ_SHIFT + 4)) & 3];
        cswz[3] = comp_c[(w1 >> (FP_COND_SWZ_SHIFT + 6)) & 3];
        cswz[4] = '\0';
        /* HLSL comparison operator for the exec_if sign mask (matches the
         * oracle's SGE/SLE/SNE/SGT/SLT/SEQ selection in GetRawCond). */
        const char* cmp_op = "==";
        u32 cmp_len = 2u;
        if      (exec_gr && exec_eq) { cmp_op = ">="; cmp_len = 2u; }
        else if (exec_lt && exec_eq) { cmp_op = "<="; cmp_len = 2u; }
        else if (exec_gr && exec_lt) { cmp_op = "!="; cmp_len = 2u; }
        else if (exec_gr)            { cmp_op = ">";  cmp_len = 1u; }
        else if (exec_lt)            { cmp_op = "<";  cmp_len = 1u; }
        else                         { cmp_op = "=="; cmp_len = 2u; }

        Src s0, s1, s2;
        decode_src(w1, w1 & FP_SRC0_ABS, &s0);
        decode_src(w2, w2 & FP_SRC1_ABS, &s1);
        decode_src(w3, 0,                &s2);

        /* Inline constant: any CONST source pulls the next 16 bytes as a
         * float4 literal and advances past it. */
        float k[4] = {0,0,0,0};
        int has_k = 0;
        if (s0.type == FP_REG_TYPE_CONST || s1.type == FP_REG_TYPE_CONST ||
            s2.type == FP_REG_TYPE_CONST) {
            if (buffered) {
                if (off + 16 > max_bytes ||
                    constant_slot >= RSX_FP_MAX_INLINE_CONSTANTS)
                    return -1;
                off += 16;
                buffered_constant_count++;
            } else if (off + 16 <= max_bytes) {
                for (int i = 0; i < 4; i++) {
                    u32 cw = rsx_fp_sanitize_constant_word(
                        rsx_fp_read_word(ucode + off + i * 4));
                    memcpy(&k[i], &cw, 4);
                }
                off += 16;
            }
            has_k = 1;
        }

        /* Flow control: SRC1.branch set, and OPDEST's opcode field selects
         * BRK/CAL/IFE/LOOP/REP/RET (RPCS3 RSXFragmentProgram.h, 0x40..0x45). */
        if (is_branch) {
            if (has_k)
                constant_slot++;
            const u32 end_at = (w3 & 0x7FFFFFFFu) << 2;
            switch (opcode) {
            case 0x02: /* IFE */
            case 0x03: /* LOOP */
            case 0x04: /* REP */
                if (n_blk == FP_MAX_BLOCKS || end_at <= off) {
                    out_lit(&o, "    /* TODO: malformed flow-control op skipped */\n");
                    break;
                }
                if (opcode == 0x02) {
                    const u32 else_at = (w2 & 0x7FFFFFFFu) << 2;
                    blk_else[n_blk] = else_at != end_at ? else_at : 0;
                    blk_loop[n_blk] = 0;
                    out_lit(&o, "    if (");
                    if (is_uncond) out_lit(&o, "true");
                    else if (is_never) out_lit(&o, "false");
                    else {
                        out_lit(&o, "cc");
                        out_ch(&o, (char)('0' + cc_read));
                        out_ch(&o, '.');
                        out_ch(&o, cswz[0]);
                        out_ch(&o, ' ');
                        out_bytes(&o, cmp_op, cmp_len);
                        out_lit(&o, " 0.0");
                    }
                    out_lit(&o, ") {\n");
                } else {
                    const u32 end_n = (w2 >> 2) & 0xFFu, init = (w2 >> 10) & 0xFFu;
                    const u32 inc = (w2 >> 19) & 0xFFu;
                    blk_else[n_blk] = 0;
                    blk_loop[n_blk] = 1;
                    out_lit(&o, "    if (");
                    if (is_uncond) out_lit(&o, "true");
                    else if (is_never) out_lit(&o, "false");
                    else {
                        out_lit(&o, "cc");
                        out_ch(&o, (char)('0' + cc_read));
                        out_ch(&o, '.');
                        out_ch(&o, cswz[0]);
                        out_ch(&o, ' ');
                        out_bytes(&o, cmp_op, cmp_len);
                        out_lit(&o, " 0.0");
                    }
                    out_lit(&o, ") [loop] for (int _l");
                    out_i32(&o, n_loop); out_lit(&o, " = "); out_u32(&o, init);
                    out_lit(&o, "; _l"); out_i32(&o, n_loop); out_lit(&o, " < "); out_u32(&o, end_n);
                    out_lit(&o, "; _l"); out_i32(&o, n_loop); out_lit(&o, " += "); out_u32(&o, inc ? inc : 1u);
                    out_lit(&o, ") {\n");
                    { static int n = 0; if ((n < 16 && n++ < 16))
                        fprintf(stderr, "[FP] %s loop init=%u end=%u inc=%u depth=%d\n",
                                opcode == 0x03 ? "LOOP" : "REP", init, end_n, inc, loops_open + 1); }
                    n_loop++;
                    loops_open++;
                }
                blk_end[n_blk++] = end_at;
                break;
            case 0x00: /* BRK */
                if (loops_open) {
                    out_lit(&o, "    if (");
                    if (is_uncond) out_lit(&o, "true");
                    else if (is_never) out_lit(&o, "false");
                    else {
                        out_lit(&o, "cc");
                        out_ch(&o, (char)('0' + cc_read));
                        out_ch(&o, '.');
                        out_ch(&o, cswz[0]);
                        out_ch(&o, ' ');
                        out_bytes(&o, cmp_op, cmp_len);
                        out_lit(&o, " 0.0");
                    }
                    out_lit(&o, ") break;\n");
                }
                break;
            default:   /* CAL / RET: no subroutine support yet */
                out_lit(&o, "    /* TODO: CAL/RET flow-control op skipped */\n");
                break;
            }
            if (w0 & FP_END) { ended = 1; break; }
            continue;
        }

        char a[200], b[200], c[200];
        u32 alen = 0, blen = 0, clen = 0;
        if (opcode != OP_NOP && opcode != OP_FENCT && opcode != OP_FENCB && opcode != OP_KIL) {
            alen = fmt_src_fast(&s0, input_src, k, has_k, buffered, constant_slot, a);
            blen = fmt_src_fast(&s1, input_src, k, has_k, buffered, constant_slot, b);
            clen = fmt_src_fast(&s2, input_src, k, has_k, buffered, constant_slot, c);
        }
        if (has_k)
            constant_slot++;

        int has_dest = !(w0 & FP_OUT_NONE);
        if (opcode == OP_NOP || opcode == OP_FENCT || opcode == OP_FENCB) {
            if (w0 & FP_END) { ended = 1; break; }
            continue;
        }
        if (opcode == OP_KIL) {
            if (!is_never) {
                if (is_uncond) {
                    out_lit(&o, "    discard;\n");
                } else {
                    out_lit(&o, "    if (any(cc");
                    out_ch(&o, (char)('0' + cc_read));
                    out_ch(&o, '.');
                    out_bytes(&o, cswz, 4u);
                    out_ch(&o, ' ');
                    out_bytes(&o, cmp_op, cmp_len);
                    out_lit(&o, " (float4)0)) discard;\n");
                }
            }
            if (w0 & FP_END) { ended = 1; break; }
            continue;
        }

        if (!(has_dest || set_cond)) {
            if (w0 & FP_END) { ended = 1; break; }
            continue;
        }

        /* Build the RHS expression directly into the output buffer when handled. */
        int handled = 1;
        const u32 saved_len = o.len;
        out_lit(&o, "    { float4 _v = (float4)(");
        switch (opcode) {
        case OP_MOV: out_bytes(&o, a, alen); break;
        case OP_MUL:
            out_ch(&o, '('); out_bytes(&o, a, alen); out_lit(&o, ") * (");
            out_bytes(&o, b, blen); out_ch(&o, ')'); break;
        case OP_ADD:
            out_ch(&o, '('); out_bytes(&o, a, alen); out_lit(&o, ") + (");
            out_bytes(&o, b, blen); out_ch(&o, ')'); break;
        case OP_MAD:
            out_ch(&o, '('); out_bytes(&o, a, alen); out_lit(&o, ") * (");
            out_bytes(&o, b, blen); out_lit(&o, ") + ("); out_bytes(&o, c, clen); out_ch(&o, ')'); break;
        case OP_DP3:
            out_lit(&o, "dot(("); out_bytes(&o, a, alen); out_lit(&o, ").xyz, (");
            out_bytes(&o, b, blen); out_lit(&o, ").xyz)"); break;
        case OP_DP4:
            out_lit(&o, "dot(("); out_bytes(&o, a, alen); out_lit(&o, "), (");
            out_bytes(&o, b, blen); out_lit(&o, "))"); break;
        case OP_MIN:
            out_lit(&o, "min(("); out_bytes(&o, a, alen); out_lit(&o, "), (");
            out_bytes(&o, b, blen); out_lit(&o, "))"); break;
        case OP_MAX:
            out_lit(&o, "max(("); out_bytes(&o, a, alen); out_lit(&o, "), (");
            out_bytes(&o, b, blen); out_lit(&o, "))"); break;
        case OP_FRC:
            out_lit(&o, "frac("); out_bytes(&o, a, alen); out_ch(&o, ')'); break;
        case OP_FLR:
            out_lit(&o, "floor("); out_bytes(&o, a, alen); out_ch(&o, ')'); break;
        case OP_RCP:
            out_lit(&o, "(1.0 / ("); out_bytes(&o, a, alen); out_lit(&o, ").x)"); break;
        case OP_RSQ:
            out_lit(&o, "rsqrt(abs(("); out_bytes(&o, a, alen); out_lit(&o, ").x))"); break;
        case OP_EX2:
            out_lit(&o, "exp2(("); out_bytes(&o, a, alen); out_lit(&o, ").x)"); break;
        case OP_LG2:
            out_lit(&o, "log2(("); out_bytes(&o, a, alen); out_lit(&o, ").x)"); break;
        case OP_COS:
            out_lit(&o, "cos(("); out_bytes(&o, a, alen); out_lit(&o, ").x)"); break;
        case OP_SIN:
            out_lit(&o, "sin(("); out_bytes(&o, a, alen); out_lit(&o, ").x)"); break;
        case OP_POW:
            out_lit(&o, "pow(("); out_bytes(&o, a, alen); out_lit(&o, ").x, (");
            out_bytes(&o, b, blen); out_lit(&o, ").x)"); break;
        case OP_DIV:
            out_ch(&o, '('); out_bytes(&o, a, alen); out_lit(&o, ") / (");
            out_bytes(&o, b, blen); out_lit(&o, ").x"); break;
        case OP_DIVSQ:
            out_lit(&o, "(abs("); out_bytes(&o, a, alen); out_lit(&o, ") > 0.0 ? (");
            out_bytes(&o, a, alen); out_lit(&o, ") / sqrt(abs((");
            out_bytes(&o, b, blen); out_lit(&o, ").x)) : (float4)0.0)"); break;
        case OP_DP2:
            out_lit(&o, "dot(("); out_bytes(&o, a, alen); out_lit(&o, ").xy, (");
            out_bytes(&o, b, blen); out_lit(&o, ").xy)"); break;
        case OP_NRM: {
            static int nz = -1;
            if (nz < 0) { const char* e = getenv("FP_NRM_ZERO"); nz = (e && *e == '0') ? 0 : 1; }
            if (nz) {
                out_lit(&o, "float4((abs(("); out_bytes(&o, a, alen);
                out_lit(&o, ").xyz) > 0.0 ? ("); out_bytes(&o, a, alen);
                out_lit(&o, ").xyz * rsqrt(dot(("); out_bytes(&o, a, alen);
                out_lit(&o, ").xyz, ("); out_bytes(&o, a, alen);
                out_lit(&o, ").xyz)) : (float3)0.0), 1.0)");
            } else {
                out_lit(&o, "float4(normalize(("); out_bytes(&o, a, alen);
                out_lit(&o, ").xyz), 1.0)");
            }
            break;
        }
        case OP_LRP:
            out_lit(&o, "lerp(("); out_bytes(&o, c, clen); out_lit(&o, "), (");
            out_bytes(&o, b, blen); out_lit(&o, "), ("); out_bytes(&o, a, alen); out_lit(&o, "))"); break;
        case OP_LIF:
            out_lit(&o, "float4(1.0, ("); out_bytes(&o, a, alen); out_lit(&o, ").y, (");
            out_bytes(&o, a, alen); out_lit(&o, ").y > 0.0 ? exp2((");
            out_bytes(&o, a, alen); out_lit(&o, ").w) : 0.0, 1.0)"); break;
        case OP_SLT:
            out_lit(&o, "(float4)(("); out_bytes(&o, a, alen); out_lit(&o, ") <  (");
            out_bytes(&o, b, blen); out_lit(&o, "))"); break;
        case OP_SGE:
            out_lit(&o, "(float4)(("); out_bytes(&o, a, alen); out_lit(&o, ") >= (");
            out_bytes(&o, b, blen); out_lit(&o, "))"); break;
        case OP_SLE:
            out_lit(&o, "(float4)(("); out_bytes(&o, a, alen); out_lit(&o, ") <= (");
            out_bytes(&o, b, blen); out_lit(&o, "))"); break;
        case OP_SGT:
            out_lit(&o, "(float4)(("); out_bytes(&o, a, alen); out_lit(&o, ") >  (");
            out_bytes(&o, b, blen); out_lit(&o, "))"); break;
        case OP_SNE:
            out_lit(&o, "(float4)(("); out_bytes(&o, a, alen); out_lit(&o, ") != (");
            out_bytes(&o, b, blen); out_lit(&o, "))"); break;
        case OP_SEQ:
            out_lit(&o, "(float4)(("); out_bytes(&o, a, alen); out_lit(&o, ") == (");
            out_bytes(&o, b, blen); out_lit(&o, "))"); break;
        case OP_TEX:
            if (tex_cube_mask) {
                out_lit(&o, "rsx_tex"); out_u32(&o, tex_unit);
            } else {
                out_lit(&o, "rsx_tex["); out_u32(&o, tex_unit); out_ch(&o, ']');
            }
            out_lit(&o, ".Sample(rsx_samp["); out_u32(&o, tex_unit);
            out_lit(&o, "], ("); out_bytes(&o, a, alen);
            if ((tex_cube_mask >> tex_unit) & 1u)
                out_lit(&o, ").xyz)");
            else
                out_lit(&o, ").xy)");
            break;
        case OP_TXP:
            if (tex_cube_mask) {
                out_lit(&o, "rsx_tex"); out_u32(&o, tex_unit);
            } else {
                out_lit(&o, "rsx_tex["); out_u32(&o, tex_unit); out_ch(&o, ']');
            }
            out_lit(&o, ".Sample(rsx_samp["); out_u32(&o, tex_unit);
            out_lit(&o, "], ("); out_bytes(&o, a, alen);
            if ((tex_cube_mask >> tex_unit) & 1u) {
                out_lit(&o, ").xyz)");
            } else {
                out_lit(&o, ").xy / ("); out_bytes(&o, a, alen); out_lit(&o, ").w)");
            }
            break;
        case OP_TXB:
        case OP_TXL:
            if (tex_cube_mask) {
                out_lit(&o, "rsx_tex"); out_u32(&o, tex_unit);
            } else {
                out_lit(&o, "rsx_tex["); out_u32(&o, tex_unit); out_ch(&o, ']');
            }
            if (opcode == OP_TXB)
                out_lit(&o, ".SampleBias(rsx_samp[");
            else
                out_lit(&o, ".SampleLevel(rsx_samp[");
            out_u32(&o, tex_unit);
            out_lit(&o, "], ("); out_bytes(&o, a, alen);
            if ((tex_cube_mask >> tex_unit) & 1u)
                out_lit(&o, ").xyz, (");
            else
                out_lit(&o, ").xy, (");
            out_bytes(&o, b, blen); out_lit(&o, ").x)");
            break;
        default:
            o.len = saved_len;
            if (o.ok) o.p[o.len] = '\0';
            out_lit(&o, "    /* TODO: unhandled FP opcode ");
            out_puts(&o, rsx_fp_opcode_name(opcode));
            out_lit(&o, " */\n");
            handled = 0;
            break;
        }

        if (handled) {
            /* Track whether r[1] was actually emitted as a source operand. */
            if (depth_ctrl && !touched_r1) {
                const int uses_s0 = 1;
                const int uses_s1 = (opcode == OP_MUL || opcode == OP_ADD || opcode == OP_MAD ||
                                     opcode == OP_DP3 || opcode == OP_DP4 || opcode == OP_MIN ||
                                     opcode == OP_MAX || opcode == OP_POW || opcode == OP_DIV ||
                                     opcode == OP_DIVSQ || opcode == OP_DP2 || opcode == OP_LRP ||
                                     opcode == OP_SLT || opcode == OP_SGE || opcode == OP_SLE ||
                                     opcode == OP_SGT || opcode == OP_SNE || opcode == OP_SEQ ||
                                     opcode == OP_TXB || opcode == OP_TXL);
                const int uses_s2 = (opcode == OP_MAD || opcode == OP_LRP);
                if ((uses_s0 && s0.type == FP_REG_TYPE_TEMP && !s0.half && s0.index == 1u) ||
                    (uses_s1 && s1.type == FP_REG_TYPE_TEMP && !s1.half && s1.index == 1u) ||
                    (uses_s2 && s2.type == FP_REG_TYPE_TEMP && !s2.half && s2.index == 1u))
                    touched_r1 = 1;
            }
            u32 dst_idx = (w0 & FP_OUT_REG_MASK) >> FP_OUT_REG_SHIFT;
            int dst_half = (w0 & FP_OUT_HALF) ? 1 : 0;
            char reg_c = dst_half ? 'h' : 'r';
            char m[5];
            u32 mlen = dest_mask_len(w0, m);

            if (depth_ctrl && has_dest && !dst_half && dst_idx == 1u)
                touched_r1 = 1;

            /* NV40 per-instruction result-scale modifier (SRC1 word bits
             * 28-30): 1/2/3 = *2, *4, *8; 5/6/7 = /2, /4, /8; applied to the
             * result BEFORE saturate (RPCS3 FragmentProgramDecompiler.cpp
             * SetDst, RSXFragmentProgram.h SRC1.scale:3). */
            u32 res_scale = (w2 >> 28) & 0x7u;
            static const char* const scale_txt[8] = { "", " * 2.0", " * 4.0", " * 8.0",
                                                      "", " / 2.0", " / 4.0", " / 8.0" };
            static const u8 scale_len[8] = { 0, 6, 6, 6, 0, 6, 6, 6 };

            out_ch(&o, ')');
            if (scale_len[res_scale]) out_bytes(&o, scale_txt[res_scale], scale_len[res_scale]);
            out_ch(&o, ';');
            if (w0 & FP_OUT_SAT) out_lit(&o, " _v = saturate(_v);");

            if (has_dest && is_uncond && !set_cond) {
                /* Common unconditional path — kept byte-identical. */
                out_ch(&o, ' ');
                out_ch(&o, reg_c);
                out_ch(&o, '[');
                out_u32(&o, dst_idx);
                out_lit(&o, "].");
                out_bytes(&o, m, mlen);
                out_lit(&o, " = _v.");
                out_bytes(&o, m, mlen);
                out_lit(&o, "; }\n");
            } else {
                out_ch(&o, '\n');
                if (has_dest) {
                    if (is_uncond) {
                        out_lit(&o, "      ");
                        out_ch(&o, reg_c);
                        out_ch(&o, '[');
                        out_u32(&o, dst_idx);
                        out_lit(&o, "].");
                        out_bytes(&o, m, mlen);
                        out_lit(&o, " = _v.");
                        out_bytes(&o, m, mlen);
                        out_lit(&o, ";\n");
                    } else if (is_never) {
                        out_lit(&o, "      /* exec_if=none: write suppressed */\n");
                    } else {
                        static int s_sel = -1;
                        if (s_sel < 0) { const char* e = getenv("FP_LERP_SELECT"); s_sel = (e && *e == '0') ? 0 : 1; }
                        out_lit(&o, "      float4 _p = (float4)((cc");
                        out_ch(&o, (char)('0' + cc_read));
                        out_lit(&o, ").");
                        out_bytes(&o, cswz, 4u);
                        out_ch(&o, ' ');
                        out_bytes(&o, cmp_op, cmp_len);
                        out_lit(&o, " (float4)0.0);\n      ");
                        out_ch(&o, reg_c);
                        out_ch(&o, '[');
                        out_u32(&o, dst_idx);
                        out_lit(&o, "].");
                        out_bytes(&o, m, mlen);
                        if (s_sel) {
                            out_lit(&o, " = (_p.");
                            out_bytes(&o, m, mlen);
                            out_lit(&o, " != 0.0) ? _v.");
                            out_bytes(&o, m, mlen);
                            out_lit(&o, " : ");
                            out_ch(&o, reg_c);
                            out_ch(&o, '[');
                            out_u32(&o, dst_idx);
                            out_lit(&o, "].");
                            out_bytes(&o, m, mlen);
                            out_lit(&o, ";\n");
                        } else {
                            out_lit(&o, " = lerp(");
                            out_ch(&o, reg_c);
                            out_ch(&o, '[');
                            out_u32(&o, dst_idx);
                            out_lit(&o, "].");
                            out_bytes(&o, m, mlen);
                            out_lit(&o, ", _v.");
                            out_bytes(&o, m, mlen);
                            out_lit(&o, ", _p.");
                            out_bytes(&o, m, mlen);
                            out_lit(&o, ");\n");
                        }
                    }
                }
                if (set_cond) {
                    out_lit(&o, "      cc");
                    out_ch(&o, (char)('0' + cc_write));
                    out_ch(&o, '.');
                    out_bytes(&o, m, mlen);
                    out_lit(&o, " = ");
                    if (has_dest) {
                        out_ch(&o, reg_c);
                        out_ch(&o, '[');
                        out_u32(&o, dst_idx);
                        out_lit(&o, "].");
                        out_bytes(&o, m, mlen);
                    } else {
                        out_lit(&o, "_v.");
                        out_bytes(&o, m, mlen);
                    }
                    out_lit(&o, ";\n");
                }
                out_lit(&o, "    }\n");
            }

            if (has_dest) {
                const int target = fp_export_target(dst_idx, dst_half);
                if (target >= 0) wrote[dst_half][target] = 1;
            }
        }

        if (w0 & FP_END) { ended = 1; break; }
    }
    if (buffered && !ended)
        return -1;
    if (out_constant_count)
        *out_constant_count = buffered_constant_count;
    /* A block whose end address is at or past END never saw it: close it. */
    while (n_blk-- > 0)
        out_lit(&o, "    }\n");

    int half_exports;
    if (ctrl == RSX_FP_CTRL_AUTO) {
        half_exports = (wrote[0][0] || !wrote[1][0]) ? 0 : 1;
    } else {
        half_exports = (ctrl & FP_CTRL_32BIT_EXPORTS) ? 0 : 1;
    }
    const char export_c = half_exports ? 'h' : 'r';

    u32 targets = 1;
    for (u32 t = FP_MAX_COLOR_TARGETS; t-- > 1; )
        if (wrote[half_exports][t]) { targets = t + 1; break; }

    /* Depth export: only when the body actually touches r1 (tracked during emit). */
    const int depth_out = depth_ctrl && o.ok && touched_r1;
    if (targets == 1 && !depth_out) {
        out_lit(&o, "    float4 _o = ");
        out_ch(&o, export_c);
        out_lit(&o, "[0];\n    return (_o == _o) ? _o : (float4)0;\n}\n");
    } else {
        out_lit(&o, "    PSOutput _out;\n");
        for (u32 t = 0; t < targets; t++) {
            out_lit(&o, "    float4 _o");
            out_u32(&o, t);
            out_lit(&o, " = ");
            out_ch(&o, export_c);
            out_ch(&o, '[');
            out_u32(&o, fp_export_reg[half_exports][t]);
            out_lit(&o, "];\n    _out.t");
            out_u32(&o, t);
            out_lit(&o, " = (_o");
            out_u32(&o, t);
            out_lit(&o, " == _o");
            out_u32(&o, t);
            out_lit(&o, ") ? _o");
            out_u32(&o, t);
            out_lit(&o, " : (float4)0;\n");
        }
        if (depth_out)
            out_lit(&o, "    float _dz = r[1].z;\n"
                        "    _out.depth = (_dz == _dz) ? saturate(_dz) : 1.0;\n");
        out_lit(&o, "    return _out;\n}\n");
    }

    char preamble[2048];
    Out p = { preamble, sizeof(preamble), 0, 1 };
    preamble[0] = '\0';
    out_lit(&p,
        "struct PSInput {\n"
        "    float4 position : SV_POSITION; float4 col0 : COLOR0; float4 col1 : COLOR1;\n"
        "    float4 fog : FOG;\n"
        "    float4 tc0:TEXCOORD0; float4 tc1:TEXCOORD1; float4 tc2:TEXCOORD2; float4 tc3:TEXCOORD3;\n"
        "    float4 tc4:TEXCOORD4; float4 tc5:TEXCOORD5; float4 tc6:TEXCOORD6; float4 tc7:TEXCOORD7;\n"
        "    bool rsx_face : SV_IsFrontFace;\n"
        "};\n");
    if (tex_cube_mask == 0) {
        out_lit(&p, "Texture2D    rsx_tex[16] : register(t0);\n");
    } else {
        for (u32 u = 0; u < 16; u++) {
            if ((tex_cube_mask >> u) & 1u)
                out_lit(&p, "TextureCube rsx_tex");
            else
                out_lit(&p, "Texture2D   rsx_tex");
            out_u32(&p, u);
            out_lit(&p, " : register(t");
            out_u32(&p, u);
            out_lit(&p, ");\n");
        }
    }
    out_lit(&p, "SamplerState rsx_samp[16] : register(s0);\n");
    if (buffered) {
        out_lit(&p, "cbuffer PSConstants : register(b1) {\n"
                    "    float4 fp_constants[");
        out_u32(&p, buffered_constant_count ? buffered_constant_count : 1u);
        out_lit(&p, "];\n"
                    "    float4 fp_alpha;\n"
                    "};\n");
    }
    if (targets == 1 && !depth_out) {
        out_lit(&p, "float4 main(PSInput input) : SV_TARGET {\n");
    } else {
        out_lit(&p, "struct PSOutput {\n");
        for (u32 t = 0; t < targets; t++) {
            out_lit(&p, "    float4 t");
            out_u32(&p, t);
            out_lit(&p, " : SV_TARGET");
            out_u32(&p, t);
            out_lit(&p, ";\n");
        }
        if (depth_out)
            out_lit(&p, "    float depth : SV_Depth;\n");
        out_lit(&p, "};\n"
                    "PSOutput main(PSInput input) {\n");
    }

    if (!o.ok || !p.ok) return -1;
    if (o.len + p.len + 1 > out_size) return -1;
    memmove(out + p.len, out, o.len + 1);
    memcpy(out, preamble, p.len);
    return count;
}

int rsx_fp_decompile_legacy_ex(const u8* ucode, u32 max_bytes, u32 ctrl,
                               u32 tex_cube_mask, char* out, u32 out_size)
{
    return rsx_fp_decompile_internal(
        ucode, max_bytes, ctrl, tex_cube_mask, 0, out, out_size, NULL);
}

int rsx_fp_decompile_buffered_legacy_ex(
    const u8* ucode, u32 max_bytes, u32 ctrl, u32 tex_cube_mask,
    char* out, u32 out_size, u32* out_constant_count)
{
    return rsx_fp_decompile_internal(
        ucode, max_bytes, ctrl, tex_cube_mask, 1, out, out_size,
        out_constant_count);
}

int rsx_fp_decompile_ex(const u8* ucode, u32 max_bytes, u32 ctrl,
                        u32 tex_cube_mask, char* out, u32 out_size)
{
    if (blood_hybrid_enabled(BLOOD_MOD_RSX_FP_SHADER)) {
        int b_n = blood_hybrid_fp_decompile(ucode, max_bytes, ctrl, tex_cube_mask, 0, out, out_size, NULL);
        if (b_n > 0) return b_n;
    }
    return rsx_fp_decompile_internal(
        ucode, max_bytes, ctrl, tex_cube_mask, 0, out, out_size, NULL);
}

int rsx_fp_decompile_buffered_ex(
    const u8* ucode, u32 max_bytes, u32 ctrl, u32 tex_cube_mask,
    char* out, u32 out_size, u32* out_constant_count)
{
    if (blood_hybrid_enabled(BLOOD_MOD_RSX_FP_SHADER)) {
        int b_n = blood_hybrid_fp_decompile(ucode, max_bytes, ctrl, tex_cube_mask, 1, out, out_size, out_constant_count);
        if (b_n > 0) return b_n;
    }
    return rsx_fp_decompile_internal(
        ucode, max_bytes, ctrl, tex_cube_mask, 1, out, out_size,
        out_constant_count);
}

static float fp_half_to_float(u16 h)
{
    const u32 sign = (u32)(h & 0x8000u) << 16;
    u32 exponent = (h >> 10) & 0x1Fu;
    u32 mantissa = h & 0x03FFu;
    u32 bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = 127u - 15u + 1u;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x03FFu;
            bits = sign | (exponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1Fu) {
        bits = sign | 0x7F800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + (127u - 15u)) << 23) | (mantissa << 13);
    }
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

float rsx_fp_alpha_ref(u32 raw, u32 surface_color_format)
{
    /* NV4097 surface color formats: 14=W16Z16Y16X16,
     * 15=W32Z32Y32X32, 16=X32. */
    if (surface_color_format == 14u)
        return fp_half_to_float((u16)(raw & 0xFFFFu));
    if (surface_color_format == 15u || surface_color_format == 16u) {
        float value;
        memcpy(&value, &raw, sizeof(value));
        return value;
    }
    return (float)(raw & 0xFFu) / 255.0f;
}

/* The comparison the alpha test has to pass. The alpha it tests is colour
 * target 0's, which for a single-target program is the returned value itself
 * and for an MRT one is the returned struct's first member -- the NV40 alpha
 * test has one input however many targets the program feeds. `cmp` is the
 * CELL_GCM function minus 0x200, with NEVER (0) spelled out and ALWAYS (7)
 * already handled by the caller. */
static void fp_alpha_pass_expr(u32 cmp, const char* alpha, char* out, u32 out_size)
{
    static const char* op[8] = { NULL, "<", "==", "<=", ">", "!=", ">=", NULL };
    if (cmp == 0 || cmp >= 7 || !op[cmp])
        snprintf(out, out_size, "false");
    else
        snprintf(out, out_size, "%s.a %s _rsx_alpha_ref", alpha, op[cmp]);
}

/* Where that alpha lives, and what type the value being returned has. */
static int fp_returns_struct(const char* hlsl)
{
    return strstr(hlsl, "struct PSOutput") != NULL;
}

/* Reverse-search for the final "    return " marker (almost always in the last ~80 bytes). */
static char* fp_find_last_return(char* hlsl, size_t len)
{
    static const char needle[] = "    return ";
    const size_t nlen = sizeof(needle) - 1u;
    if (len < nlen) return NULL;
    for (size_t i = len - nlen + 1u; i-- > 0; ) {
        if (hlsl[i] == ' ' && memcmp(hlsl + i, needle, nlen) == 0)
            return hlsl + i;
    }
    return NULL;
}

int rsx_fp_apply_alpha_test(char* hlsl, u32 out_size, u32 func, float ref)
{
    if (!hlsl || out_size == 0)
        return -1;

    const u32 cmp = func >= 0x0200u && func <= 0x0207u ? func - 0x0200u : 7u;
    if (cmp == 7u)
        return 0;

    const size_t hlen = strlen(hlsl);
    char* marker = fp_find_last_return(hlsl, hlen);
    if (!marker)
        return -1;
    char* expression = marker + 11u;
    char* terminator = strstr(expression, ";\n}\n");
    if (!terminator || terminator == expression ||
        (size_t)(terminator - expression) >= 96)
        return -1;
    char output[96];
    const size_t expr_len = (size_t)(terminator - expression);
    memcpy(output, expression, expr_len);
    output[expr_len] = '\0';

    const int mrt = fp_returns_struct(hlsl);
    char pass[96];
    fp_alpha_pass_expr(cmp, mrt ? "_rsx_out.t0" : "_rsx_out", pass, sizeof(pass));
    char suffix[512];
    const int n = snprintf(suffix, sizeof(suffix),
        "    %s _rsx_out = %s;\n"
        "    const float _rsx_alpha_ref = %.9g;\n"
        "    if (!(%s)) discard;\n"
        "    return _rsx_out;\n}\n",
        mrt ? "PSOutput" : "float4", output, (double)ref, pass);
    if (n < 0 || (u32)n >= sizeof(suffix))
        return -1;
    const size_t prefix = (size_t)(marker - hlsl);
    if (prefix + (size_t)n + 1 > out_size)
        return -1;
    memcpy(marker, suffix, (size_t)n + 1);
    return 1;
}

int rsx_fp_apply_alpha_test_buffered(
    char* hlsl, u32 out_size, u32 func)
{
    if (!hlsl || out_size == 0)
        return -1;

    const u32 cmp =
        func >= 0x0200u && func <= 0x0207u ? func - 0x0200u : 7u;
    if (cmp == 7u)
        return 0;

    const size_t hlen = strlen(hlsl);
    char* marker = fp_find_last_return(hlsl, hlen);
    if (!marker)
        return -1;
    char* expression = marker + 11u;
    char* terminator = strstr(expression, ";\n}\n");
    if (!terminator || terminator == expression ||
        (size_t)(terminator - expression) >= 96)
        return -1;
    const size_t expr_len = (size_t)(terminator - expression);
    char output[96];
    memcpy(output, expression, expr_len);
    const int mrt = fp_returns_struct(hlsl);
    static const char* const op[8] = { NULL, "<", "==", "<=", ">", "!=", ">=", NULL };

    const size_t prefix = (size_t)(marker - hlsl);
    Out so = { marker, out_size - (u32)prefix, 0u, 1 };
    if (mrt)
        out_lit(&so, "    PSOutput _rsx_out = ");
    else
        out_lit(&so, "    float4 _rsx_out = ");
    out_bytes(&so, output, (u32)expr_len);
    out_lit(&so, ";\n    const float _rsx_alpha_ref = fp_alpha.x;\n    if (!(");
    if (cmp == 0 || cmp >= 7 || !op[cmp]) {
        out_lit(&so, "false");
    } else {
        if (mrt)
            out_lit(&so, "_rsx_out.t0.a ");
        else
            out_lit(&so, "_rsx_out.a ");
        out_puts(&so, op[cmp]);
        out_lit(&so, " _rsx_alpha_ref");
    }
    out_lit(&so, ")) discard;\n    return _rsx_out;\n}\n");
    return so.ok ? 1 : -1;
}

/* --- kept from this tree when adopting the newer decompiler ---------------
 * rsx_d3d12_backend.c calls both of these: extract_consts feeds the per-draw
 * fp_k[] slots, code_hash keys the PSO cache on the ucode rather than the
 * constants. The live-draw engine does not need them, so they are absent
 * upstream in caner's fork. */

/* Walk a program the same way the decompiler does and copy out its inline
 * constants in the SAME order the decompiler assigns fp_k[] indices. The backend
 * calls this per draw, so re-patched constants take effect without recompiling. */
int rsx_fp_extract_consts(const u8* ucode, u32 max_bytes, float* out, int max_out)
{
    if (!ucode || !out) return 0;
    u32 off = 0; int n = 0;
    while (off + 16 <= max_bytes) {
        u32 w0 = rsx_fp_read_word(ucode + off + 0);
        u32 w1 = rsx_fp_read_word(ucode + off + 4);
        u32 w2 = rsx_fp_read_word(ucode + off + 8);
        u32 w3 = rsx_fp_read_word(ucode + off + 12);
        off += 16;
        int is_branch = (w2 & FP_BRANCH) != 0;
        int has_k = !is_branch &&
            ((((w1 & FP_REG_TYPE_MASK) >> FP_REG_TYPE_SHIFT) == FP_REG_TYPE_CONST) ||
             (((w2 & FP_REG_TYPE_MASK) >> FP_REG_TYPE_SHIFT) == FP_REG_TYPE_CONST) ||
             (((w3 & FP_REG_TYPE_MASK) >> FP_REG_TYPE_SHIFT) == FP_REG_TYPE_CONST));
        if (has_k) {
            if (off + 16 <= max_bytes) {
                for (int i = 0; i < 4; i++) {
                    u32 cw = rsx_fp_sanitize_constant_word(
                        rsx_fp_read_word(ucode + off + i * 4));
                    if (n < max_out) memcpy(&out[n * 4 + i], &cw, 4);
                }
                off += 16;
            }
            if (n < max_out) n++;
        }
        if (w0 & FP_END) break;
    }
    { static int dbg = -1;
      if (dbg < 0) { const char* e = getenv("FP_KDBG"); dbg = e ? atoi(e) : 0; }
      if (dbg) { static int m = 0; if ((m < 3 && m++ < 3)) {
        fprintf(stderr, "[FPK] %d consts%c", n, 10);
        for (int _q = 0; _q < n; _q++)
            fprintf(stderr, "   k[%2d] = (%g %g %g %g)%c", _q, out[_q*4+0],
                    out[_q*4+1], out[_q*4+2], out[_q*4+3], 10); } }
    }
    return n;
}

/* FNV-1a over a program's INSTRUCTION words only, skipping the inline constant
 * slots. With constants hoisted into fp_k[] the compiled shader does not depend
 * on their values, so including them in the pipeline key made it change every
 * time the title re-patched a constant -- which is exactly what thrashed the
 * cache. */
u32 rsx_fp_code_hash(const u8* ucode, u32 max_bytes)
{
    u32 h = 2166136261u;
    if (!ucode) return h;
    u32 off = 0;
    while (off + 16 <= max_bytes) {
        u32 w0 = rsx_fp_read_word(ucode + off + 0);
        u32 w1 = rsx_fp_read_word(ucode + off + 4);
        u32 w2 = rsx_fp_read_word(ucode + off + 8);
        u32 w3 = rsx_fp_read_word(ucode + off + 12);
        const u8* p = ucode + off;
        h = (h ^ p[0])  * 16777619u; h = (h ^ p[1])  * 16777619u;
        h = (h ^ p[2])  * 16777619u; h = (h ^ p[3])  * 16777619u;
        h = (h ^ p[4])  * 16777619u; h = (h ^ p[5])  * 16777619u;
        h = (h ^ p[6])  * 16777619u; h = (h ^ p[7])  * 16777619u;
        h = (h ^ p[8])  * 16777619u; h = (h ^ p[9])  * 16777619u;
        h = (h ^ p[10]) * 16777619u; h = (h ^ p[11]) * 16777619u;
        h = (h ^ p[12]) * 16777619u; h = (h ^ p[13]) * 16777619u;
        h = (h ^ p[14]) * 16777619u; h = (h ^ p[15]) * 16777619u;
        off += 16;
        int is_branch = (w2 & FP_BRANCH) != 0;
        int has_k = !is_branch &&
            ((((w1 & FP_REG_TYPE_MASK) >> FP_REG_TYPE_SHIFT) == FP_REG_TYPE_CONST) ||
             (((w2 & FP_REG_TYPE_MASK) >> FP_REG_TYPE_SHIFT) == FP_REG_TYPE_CONST) ||
             (((w3 & FP_REG_TYPE_MASK) >> FP_REG_TYPE_SHIFT) == FP_REG_TYPE_CONST));
        if (has_k) off += 16;            /* skip the constant, do not hash it */
        if (w0 & FP_END) break;
    }
    return h;
}

/* Scale texel-space coordinates to the 0..1 range HLSL sampling expects.
 *
 * An RSX texture whose format carries RSX_TEX_FMT_UNNORM (0x40) is addressed in
 * TEXELS, not normalised units. ps1_netemu composites the PS1 framebuffer with
 * exactly that: format 0xE2 (A1R5G5B5 | UNNORM | LINEAR) over a 1024x512
 * texture, and a quad whose texture coordinates run 1..638 by 2..474 --
 *
 *     [uvdbg] unit=0 ps1fb 1024x512 pitch=2048 fmt=0xE2
 *     [uvdbg]   v0 pos(-1.0 -1.0) tc(1.0000 2.0000)
 *     [uvdbg]   v2 pos(0.8 0.8)   tc(638.0000 474.0000)
 *
 * The bit was only ever masked OUT of the base format so the decoder could
 * recognise A1R5G5B5, and never honoured for addressing. So the sampler was
 * handed coordinates hundreds of times out of range, which under clamp lands on
 * one edge texel for the whole quad -- a flat, uniform result. That is the
 * black screen: the PS1 renders, the composite pass runs, and it samples one
 * corner texel.
 *
 * D3D12 has no unnormalised addressing mode, so the division has to happen in
 * the shader. Doing it as a post-pass over the generated HLSL rather than
 * inside the emitter keeps it beside rsx_fp_apply_alpha_test, which already
 * works this way, and leaves every non-UNNORM program byte-identical.
 *
 * Cube units are skipped: their coordinate is a float3 direction, and
 * RSX_TEX_FMT_UNNORM has no meaning for one.
 */
int rsx_fp_apply_unnorm_scale(char* hlsl, u32 hlsl_size, u32 unnorm_mask,
                              const u32 dim[][2], u32 cube_mask)
{
    if (!hlsl || !unnorm_mask) return 0;
    int patched = 0;

    for (u32 u = 0; u < 16; u++) {
        if (!((unnorm_mask >> u) & 1u)) continue;
        if ((cube_mask >> u) & 1u) continue;
        const u32 w = dim[u][0], h = dim[u][1];
        if (!w || !h) continue;

        /* Both spellings the emitter produces for a 2D unit. */
        char needles[2][40];
        snprintf(needles[0], sizeof needles[0], "rsx_tex[%u].Sample(rsx_samp[%u],", u, u);
        snprintf(needles[1], sizeof needles[1], "rsx_tex%u.Sample(rsx_samp[%u],", u, u);

        for (int nidx = 0; nidx < 2; nidx++) {
            const char* needle = needles[nidx];
            const u32 nlen = (u32)strlen(needle);
            for (;;) {
                char* at = strstr(hlsl, needle);
                if (!at) break;
                /* The '(' of Sample(, then its matching ')'. */
                char* open = at + nlen - 1;   /* the ',' ... step back to '(' */
                while (open > at && *open != '(') open--;
                if (*open != '(') break;
                int depth = 0;
                char* p = open;
                for (; *p; p++) {
                    if (*p == '(') depth++;
                    else if (*p == ')') { depth--; if (!depth) break; }
                }
                if (*p != ')') break;

                char scale[80];
                snprintf(scale, sizeof scale, " * float2(%.9g, %.9g)",
                         1.0 / (double)w, 1.0 / (double)h);
                const u32 slen = (u32)strlen(scale);
                const u32 used = (u32)strlen(hlsl);
                if (used + slen + 1 > hlsl_size) return -1;

                memmove(p + slen, p, used - (u32)(p - hlsl) + 1);
                memcpy(p, scale, slen);
                patched++;

                /* Mark this call site done so the next strstr moves past it:
                 * the inserted text is inside the call, so an unmarked scan
                 * would find the same site forever. */
                memcpy(at, "rsx_TEX", 7);
            }
        }
        /* Restore the marker. */
        for (char* q = hlsl; (q = strstr(q, "rsx_TEX")) != NULL; )
            memcpy(q, "rsx_tex", 7);
    }
    return patched;
}
