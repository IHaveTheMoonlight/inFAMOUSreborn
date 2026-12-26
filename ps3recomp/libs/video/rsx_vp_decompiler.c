/*
 * ps3recomp - RSX Vertex Program (NV40 ISA) -> HLSL decompiler
 *
 * See rsx_vp_decompiler.h. The 4-word instruction encoding (D0..D3 fields,
 * source operand layout, opcode numbers) follows the public NV40 vertex
 * program layout as documented in the NV_vertex_program3 extension spec and
 * the envytools rnndb; RPCS3 was consulted as a READ-ONLY semantics oracle
 * for the field positions and the dest-write rules (no code copied).
 *
 * Field facts used (verified against the oracle 2026-07-03):
 *   D0: mask_w/z/y/x pairs [2:9] are the CC swizzle, cond [10:12],
 *       cond_test_enable [13], dst_tmp [15:20], src0/1/2_abs [21:23],
 *       addr_reg_sel [24], saturate [26], vec_result [30]
 *   D1: src0h [0:7], input_src [8:11], const_src [12:21],
 *       vec_opcode [22:26], sca_opcode [27:31]
 *   D2: src2h [0:5], src1 [6:22], src0l [23:31]
 *   D3: end [0], index_const [1], dst [2:6], sca_dst_tmp [7:12],
 *       vec_writemask w/z/y/x [13:16], sca_writemask w/z/y/x [17:20],
 *       src2l [21:31]
 *   SRC (17 bits): reg_type [0:1] (1 = temp, 2 = input, 3 = constant),
 *       tmp_src [2:7], swz w/z/y/x [8:15] (2 bits each), neg [16]
 *   Dest rules: the VEC result goes to output o[D3.dst] when D0.vec_result
 *       (dst 0x1F = none) AND to temp r[D0.dst_tmp] (0x3F = none); the SCA
 *       result goes to o[D3.dst] when !D0.vec_result, else to
 *       r[D3.sca_dst_tmp]. The SCA unit reads SRC2.
 *   VEC ADD reads src0 + src2 (not src1).
 *   Output register map: o0 = HPOS, o1 = COL0, o2 = COL1, o3/o4 = back-face
 *       colors, o5.x = FOG, o6 = point size / TEX9, o7..o14 = TEX0..7,
 *       o15 = TEX8. Unwritten outputs default to (0,0,0,1).
 */
#include "rsx_vp_decompiler.h"
#include "ps3emu/blood_hybrid.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- little-endian word read (RPCS3-capture native order) --------------- */
static inline u32 rd_le(const u8* p)
{
    u32 w;
    memcpy(&w, p, 4);
    return w;
}

/* ---- opcode names ------------------------------------------------------ */
const char* rsx_vp_vec_name(u32 op)
{
    static const char* n[] = {"NOP","MOV","MUL","ADD","MAD","DP3","DPH","DP4",
        "DST","MIN","MAX","SLT","SGE","ARL","FRC","FLR","SEQ","SFL","SGT","SLE",
        "SNE","STR","SSG","?","?","TXL"};
    return op < 26 ? n[op] : "?";
}
const char* rsx_vp_sca_name(u32 op)
{
    static const char* n[] = {"NOP","MOV","RCP","RCC","RSQ","EXP","LOG","LIT",
        "BRA","BRI","CAL","CLI","RET","LG2","EX2","SIN","COS","BRB","CLB","PSH","POP"};
    return op < 21 ? n[op] : "?";
}

u32 rsx_vp_program_size_instrs(const u8* ucode, u32 max_bytes)
{
    if (!ucode) return 0;
    u32 off = 0, instrs = 0;
    while (off + 16 <= max_bytes) {
        u32 d3 = rd_le(ucode + off + 12);
        instrs++;
        off += 16;
        if (d3 & 1u) return instrs;   /* D3.end */
    }
    return 0;
}

/* ---- output appender --------------------------------------------------- */
typedef struct { char* p; u32 cap; u32 len; int overflow; } Out;

static inline void out_bytes(Out* o, const char* s, u32 n)
{
    if (o->len + n + 1u > o->cap) { o->overflow = 1; return; }
    memcpy(o->p + o->len, s, n);
    o->len += n;
    o->p[o->len] = '\0';
}

#define out_lit(o, lit) out_bytes((o), "" lit "", (u32)(sizeof("" lit "") - 1u))

static inline void out_ch(Out* o, char ch)
{
    if (o->len + 2u > o->cap) { o->overflow = 1; return; }
    o->p[o->len++] = ch;
    o->p[o->len] = '\0';
}

static inline void out_u32(Out* o, u32 v)
{
    char tmp[12];
    u32 n = 0;
    if (v == 0u) {
        out_ch(o, '0');
        return;
    }
    while (v) {
        tmp[n++] = (char)('0' + (v % 10u));
        v /= 10u;
    }
    if (o->len + n + 1u > o->cap) { o->overflow = 1; return; }
    char* d = o->p + o->len;
    while (n) *d++ = tmp[--n];
    *d = '\0';
    o->len = (u32)(d - o->p);
}

static inline void out_i32(Out* o, int v)
{
    if (v < 0) {
        out_ch(o, '-');
        out_u32(o, (u32)(-(long long)v));
    } else {
        out_u32(o, (u32)v);
    }
}

static void emit(Out* o, const char* s)
{
    out_bytes(o, s, (u32)strlen(s));
}

/* ---- source operand ---------------------------------------------------- */
static const char SWZ[4] = {'x','y','z','w'};

/* Build the HLSL expression for one 17-bit source field directly into `buf`.
 * Returns length written (excluding NUL).
 * reg_type: 1 = temp r[], 2 = input v[], 3 = constant vp_c[]. */
static inline u32 fmt_src_fast(u32 src, int is_abs, u32 input_src, u32 const_src,
                               int index_const, u32 addr_sel, u32 addr_swz,
                               char* buf)
{
    Out s = { buf, 96u, 0u, 0 };
    const u32 reg_type = src & 3u;
    const u32 tmp_src  = (src >> 2) & 0x3Fu;
    const u32 sw = (src >> 8) & 3u, sz = (src >> 10) & 3u;
    const u32 sy = (src >> 12) & 3u, sx = (src >> 14) & 3u;
    const int neg = (int)((src >> 16) & 1u);

    if (neg) out_ch(&s, '-');
    if (is_abs) out_lit(&s, "abs(");
    else        out_ch(&s, '(');

    switch (reg_type) {
    case 2:
        out_lit(&s, "v[");
        out_u32(&s, input_src & 15u);
        out_ch(&s, ']');
        break;
    case 3:
        if (index_const) {
            out_lit(&s, "vp_c[(");
            out_u32(&s, const_src);
            out_lit(&s, "u + a");
            out_ch(&s, (char)('0' + (addr_sel & 1u)));
            out_ch(&s, '.');
            out_ch(&s, SWZ[addr_swz & 3u]);
            out_lit(&s, ") & 511u]");
        } else {
            out_lit(&s, "vp_c[");
            out_u32(&s, const_src & 511u);
            out_ch(&s, ']');
        }
        break;
    default:
        out_lit(&s, "r[");
        out_u32(&s, tmp_src & 31u);
        out_ch(&s, ']');
        break;
    }

    if (s.len + 7u <= s.cap) {
        char* d = s.p + s.len;
        d[0] = ')'; d[1] = '.';
        d[2] = SWZ[sx]; d[3] = SWZ[sy]; d[4] = SWZ[sz]; d[5] = SWZ[sw];
        d[6] = '\0';
        s.len += 6u;
    }
    return s.len;
}

/* writemask string from 4 bits (x,y,z,w order) -> "xyzw" subset */
static inline u32 mask_str(int mx, int my, int mz, int mw, char* m)
{
    u32 i = 0;
    if (mx) m[i++] = 'x';
    if (my) m[i++] = 'y';
    if (mz) m[i++] = 'z';
    if (mw) m[i++] = 'w';
    m[i] = '\0';
    return i;
}

/* Emit "        dst[idx].mask = _v.mask;\n" (skips when mask empty). */
static inline void emit_store_fast(Out* b, const char* dst_prefix, u32 prefix_len,
                                   u32 idx, const char* m, u32 mlen)
{
    if (!mlen) return;
    out_lit(b, "        ");
    out_bytes(b, dst_prefix, prefix_len);
    out_ch(b, '[');
    out_u32(b, idx);
    out_lit(b, "].");
    out_bytes(b, m, mlen);
    out_lit(b, " = _v.");
    out_bytes(b, m, mlen);
    out_lit(b, ";\n");
}

/* ---- flow control -------------------------------------------------------- */
#define RSX_VP_MAX_INSTR 512

static u32 s_vp_branch_base = 0;   /* VP slot the program being decompiled starts at */
void rsx_vp_set_branch_base(u32 start_slot) { s_vp_branch_base = start_slot; }

/* BRA BRI CAL CLI RET BRB CLB (scalar opcodes). */
static int vp_is_flow(u32 sca_op)
{
    return sca_op == 0x08 || sca_op == 0x09 || sca_op == 0x0A || sca_op == 0x0B ||
           sca_op == 0x0C || sca_op == 0x11 || sca_op == 0x12;
}

/* Branch target (NV40 layout, RPCS3 as oracle): D0[23] << 9 | D2[0:5] << 3 |
 * D3[29:31], an absolute VP slot; made relative to the program start. */
static u32 vp_branch_target(u32 d0, u32 d2, u32 d3)
{
    const u32 t = (((d0 >> 23) & 1u) << 9) | ((d2 & 0x3Fu) << 3) | ((d3 >> 29) & 7u);
    return t >= s_vp_branch_base ? t - s_vp_branch_base : t;
}

/* Condition-code state for one instruction (D0). The NV40 VP has two CC
 * registers; a write under cond-test lands only in the components whose
 * CC component (through the D0 CC swizzle) compares true against zero.
 * cond: 0 = never, 1 LT, 2 EQ, 3 LE, 4 GT, 5 NE, 6 GE, 7 = always. */
typedef struct { int test; u32 cond, sel; char swz[4]; } CondCtx;

/* Emit the store, predicated per component when a cond test is active. */
static inline void emit_store_cc_fast(Out* b, const char* dst_prefix, u32 prefix_len,
                                      u32 idx, const char* m, u32 mlen, const CondCtx* cc)
{
    if (!cc->test) { emit_store_fast(b, dst_prefix, prefix_len, idx, m, mlen); return; }
    if (cc->cond == 0) return;                      /* FL: never writes */
    static const char* const cmp[8] = { 0, "<", "==", "<=", ">", "!=", ">=", 0 };
    static const u8 cmplen[8] = { 0, 1, 2, 2, 1, 2, 2, 0 };
    for (u32 k = 0; k < mlen; k++) {
        const char ch = m[k];
        const int ci = (ch == 'x') ? 0 : (ch == 'y') ? 1 : (ch == 'z') ? 2 : 3;
        out_lit(b, "        if (cc[");
        out_ch(b, (char)('0' + (cc->sel & 1u)));
        out_lit(b, "].");
        out_ch(b, cc->swz[ci]);
        out_ch(b, ' ');
        out_bytes(b, cmp[cc->cond], cmplen[cc->cond]);
        out_lit(b, " 0.0) ");
        out_bytes(b, dst_prefix, prefix_len);
        out_ch(b, '[');
        out_u32(b, idx);
        out_lit(b, "].");
        out_ch(b, ch);
        out_lit(b, " = _v.");
        out_ch(b, ch);
        out_lit(b, ";\n");
    }
}

static u32 vec_source_use(u32 op, int* exact)
{
    switch (op) {
    case 0x00: return 0;       /* NOP */
    case 0x01: return 1u;      /* src0 */
    case 0x02: return 3u;      /* src0, src1 */
    case 0x03: return 5u;      /* src0, src2 */
    case 0x04: return 7u;      /* src0, src1, src2 */
    case 0x05: case 0x06: case 0x07: case 0x08:
    case 0x09: case 0x0A: case 0x0B: case 0x0C:
    case 0x10: case 0x12: case 0x13: case 0x14:
        return 3u;             /* src0, src1 */
    case 0x0D: case 0x0E: case 0x0F: case 0x16: case 0x19:
        return 1u;             /* src0 */
    case 0x11: case 0x15:
        return 0;              /* source-independent constants */
    default:
        *exact = 0;
        return 0;
    }
}

static u32 sca_source_use(u32 op, int* exact)
{
    switch (op) {
    case 0x00:
        return 0;
    case 0x01: case 0x02: case 0x03: case 0x04:
    case 0x05: case 0x06: case 0x07:
    case 0x0D: case 0x0E: case 0x0F: case 0x10:
        return 4u;             /* scalar ALU reads src2 */
    default:
        /* Flow control and currently unsupported scalar opcodes make a
         * narrowed data-flow result unsafe. */
        *exact = 0;
        return 0;
    }
}

int rsx_vp_analyze_inputs(const u8* ucode, u32 max_bytes,
                          rsx_vp_input_analysis* analysis)
{
    if (!ucode || !analysis) return -1;
    if (blood_hybrid_enabled(BLOOD_MOD_RSX_VP_SHADER)) {
        u32 b_mask = 0; int b_exact = 0;
        int b_n = blood_hybrid_vp_analyze_inputs(ucode, max_bytes, &b_mask, &b_exact);
        if (b_n > 0) {
            analysis->input_mask = b_mask;
            analysis->exact = b_exact;
            return b_n;
        }
    }
    analysis->input_mask = 0;
    analysis->exact = 1;
    u32 off = 0;
    int instrs = 0;
    int ended = 0;
    while (off + 16 <= max_bytes) {
        const u32 d1 = rd_le(ucode + off + 4);
        const u32 d2 = rd_le(ucode + off + 8);
        const u32 d3 = rd_le(ucode + off + 12);
        off += 16;
        instrs++;

        const u32 vec_op = (d1 >> 22) & 0x1F;
        const u32 sca_op = (d1 >> 27) & 0x1F;
        const u32 input_src = (d1 >> 8) & 0xF;
        const u32 src0 = ((d2 >> 23) & 0x1FF) | ((d1 & 0xFF) << 9);
        const u32 src1 = (d2 >> 6) & 0x1FFFF;
        const u32 src2 = ((d3 >> 21) & 0x7FF) | ((d2 & 0x3F) << 11);
        const u32 sources[3] = {src0, src1, src2};
        const int vec_writes = ((d3 >> 13) & 0xFu) != 0;
        const int sca_writes = ((d3 >> 17) & 0xFu) != 0;
        u32 use = 0;
        if (vec_writes && vec_op)
            use |= vec_source_use(vec_op, &analysis->exact);
        if (sca_writes && sca_op)
            use |= sca_source_use(sca_op, &analysis->exact);
        for (u32 source = 0; source < 3; source++)
            if ((use & (1u << source)) && (sources[source] & 3u) == 2u)
                analysis->input_mask |= 1u << input_src;

        if (d3 & 1u) {
            ended = 1;
            break;
        }
    }
    if (!ended) {
        analysis->input_mask = 0xFFFFu;
        analysis->exact = 0;
        return -1;
    }
    if (!analysis->exact)
        analysis->input_mask = 0xFFFFu;
    return instrs;
}

static int rsx_vp_decompile_impl(
    const u8* ucode, u32 max_bytes, u32 vtex_mask, int compact_inputs,
    u32 input_mask, char* out, u32 out_size);

int rsx_vp_decompile(const u8* ucode, u32 max_bytes, char* out, u32 out_size)
{
    return rsx_vp_decompile_ex(ucode, max_bytes, 0u, out, out_size);
}

int rsx_vp_decompile_legacy_ex(const u8* ucode, u32 max_bytes, u32 vtex_mask,
                               char* out, u32 out_size)
{
    return rsx_vp_decompile_impl(
        ucode, max_bytes, vtex_mask, 0, 0xFFFFu, out, out_size);
}

int rsx_vp_decompile_ex(const u8* ucode, u32 max_bytes, u32 vtex_mask,
                        char* out, u32 out_size)
{
    if (blood_hybrid_enabled(BLOOD_MOD_RSX_VP_SHADER)) {
        int b_n = blood_hybrid_vp_decompile(ucode, max_bytes, vtex_mask, s_vp_branch_base, out, out_size);
        if (b_n > 0) return b_n;
    }
    return rsx_vp_decompile_impl(
        ucode, max_bytes, vtex_mask, 0, 0xFFFFu, out, out_size);
}

int rsx_vp_decompile_compact_ex(
    const u8* ucode, u32 max_bytes, u32 vtex_mask, u32 input_mask,
    char* out, u32 out_size)
{
    rsx_vp_input_analysis analysis;
    if (rsx_vp_analyze_inputs(ucode, max_bytes, &analysis) < 0 ||
        !analysis.exact ||
        (analysis.input_mask & ~(input_mask & 0xFFFFu)) != 0)
        input_mask = 0xFFFFu;
    else
        input_mask = analysis.input_mask;
    return rsx_vp_decompile_impl(
        ucode, max_bytes, vtex_mask, 1, input_mask, out, out_size);
}

static int rsx_vp_decompile_impl(
    const u8* ucode, u32 max_bytes, u32 vtex_mask, int compact_inputs,
    u32 input_mask, char* out, u32 out_size)
{
    if (!ucode || !out || out_size < 256) return -1;

    /* Body is built first, preamble/epilogue wrap it. */
    static char body[192 * 1024];
    Out b = { body, sizeof(body), 0, 0 };
    body[0] = '\0';

    int n_cond_skipped = 0, n_flow_skipped = 0;

    /* Flow control (BRI/CAL/CLI/RET...). It carries no write mask, so it was
     * dropped and every block ran straight through: a lit shader that
     * branches around its lighting when lighting is off (@20 -> 134 on
     * cc.y == 0 in Tornado Outbreak's UI/particle shader) zeroed its colour
     * and summed no lights -- black text, black smoke, black leaves.
     *
     * A branching program is emitted as a block state machine: leaders are
     * the entry, every branch target and the instruction after every branch;
     * each block is "if (_pc == N) { ... _pc = next-or-target; }" inside a
     * bounded loop, with a small call stack for CAL/RET. Branch-free programs
     * are emitted exactly as before. Targets are VP slot addresses; the slot
     * the program starts at comes from rsx_vp_set_branch_base(). */
    static u8 leader[RSX_VP_MAX_INSTR + 1];
    int has_flow = 0;
    {
        u32 o2 = 0; int k = 0;
        while (o2 + 16 <= max_bytes && k < RSX_VP_MAX_INSTR) {
            const u32 e1 = rd_le(ucode + o2 + 4);
            const u32 e3 = rd_le(ucode + o2 + 12);
            const u32 so = (e1 >> 27) & 0x1F;
            if (vp_is_flow(so)) {
                if (!has_flow) {
                    memset(leader, 0, sizeof leader);
                    leader[0] = 1;
                    has_flow = 1;
                }
                const u32 e0 = rd_le(ucode + o2);
                const u32 e2 = rd_le(ucode + o2 + 8);
                const u32 t = vp_branch_target(e0, e2, e3);
                if (t < RSX_VP_MAX_INSTR) leader[t] = 1;
                leader[k + 1] = 1;
            }
            k++; o2 += 16;
            if (e3 & 1u) break;
        }
    }
    int block_open = 0;

    u32 off = 0; int instrs = 0;
    while (off + 16 <= max_bytes) {
        u32 d0 = rd_le(ucode+off+0), d1 = rd_le(ucode+off+4);
        u32 d2 = rd_le(ucode+off+8), d3 = rd_le(ucode+off+12);
        if (has_flow && instrs < RSX_VP_MAX_INSTR && leader[instrs]) {
            if (block_open) {
                out_lit(&b, "        _pc = ");
                out_i32(&b, instrs);
                out_lit(&b, ";\n    }\n");
            }
            out_lit(&b, "    if (_pc == ");
            out_i32(&b, instrs);
            out_lit(&b, ") {\n");
            block_open = 1;
        }
        off += 16; instrs++;

        u32 vec_op = (d1 >> 22) & 0x1F;
        u32 sca_op = (d1 >> 27) & 0x1F;
        u32 input_src = (d1 >> 8) & 0xF;
        u32 const_src = (d1 >> 12) & 0x3FF;
        int index_const = (d3 >> 1) & 1;

        /* assemble the three 17-bit source fields */
        u32 src0 = ((d2 >> 23) & 0x1FF) | ((d1 & 0xFF) << 9);
        u32 src1 = (d2 >> 6) & 0x1FFFF;
        u32 src2 = ((d3 >> 21) & 0x7FF) | ((d2 & 0x3F) << 11);
        int a0 = (d0 >> 21) & 1, a1 = (d0 >> 22) & 1, a2 = (d0 >> 23) & 1;
        u32 addr_sel = (d0 >> 24) & 1;
        u32 addr_swz = d0 & 3;
        int saturate = (d0 >> 26) & 1;
        int cond_test = (d0 >> 13) & 1;
        u32 cond = (d0 >> 10) & 7;

        char A[96], B[96], C[96];
        u32 Alen = 0, Blen = 0, Clen = 0;

        u32 dst_tmp     = (d0 >> 15) & 0x3F;
        u32 dst_out     = (d3 >> 2) & 0x1F;
        u32 sca_dst_tmp = (d3 >> 7) & 0x3F;
        int vec_result  = (d0 >> 30) & 1;

        int vmx=(d3>>16)&1, vmy=(d3>>15)&1, vmz=(d3>>14)&1, vmw=(d3>>13)&1;
        int smx=(d3>>20)&1, smy=(d3>>19)&1, smz=(d3>>18)&1, smw=(d3>>17)&1;

        /* Condition codes (D0: CC swizzle [2:9], cond [10:12], test [13],
         * update-enable [14] and [29], CC register select [25]). They were
         * not modeled: every predicated write ran unconditionally and every
         * CC-only write was dropped. Tornado Outbreak's UI shader replaces
         * the vertex colour with a material constant under a CC test, so its
         * text took that constant's alpha of 0 and the alpha test discarded
         * every glyph. */
        CondCtx cc = { cond_test && cond != 7, cond, (d0 >> 25) & 1, {0} };
        cc.swz[0] = SWZ[(d0 >> 8) & 3]; cc.swz[1] = SWZ[(d0 >> 6) & 3];
        cc.swz[2] = SWZ[(d0 >> 4) & 3]; cc.swz[3] = SWZ[(d0 >> 2) & 3];
        const int cc_update = ((d0 >> 14) & 1) && ((d0 >> 29) & 1);
        if (cc.test) n_cond_skipped++;

        /* ---- vector ALU ---- */
        if ((vmx|vmy|vmz|vmw) && vec_op != 0x00) {
            Alen = fmt_src_fast(src0, a0, input_src, const_src, index_const, addr_sel, addr_swz, A);
            if (vec_op != 0x01 && vec_op != 0x03 && vec_op != 0x0D && vec_op != 0x0E &&
                vec_op != 0x0F && vec_op != 0x11 && vec_op != 0x15 && vec_op != 0x16 && vec_op != 0x19)
                Blen = fmt_src_fast(src1, a1, input_src, const_src, index_const, addr_sel, addr_swz, B);
            if (vec_op == 0x03 || vec_op == 0x04)
                Clen = fmt_src_fast(src2, a2, input_src, const_src, index_const, addr_sel, addr_swz, C);

            int handled = 1;
            const u32 saved_len = b.len;
            switch (vec_op) {
            case 0x01:
                out_lit(&b, "    { float4 _v = (float4)(");
                out_bytes(&b, A, Alen);
                break;
            case 0x02:
                out_lit(&b, "    { float4 _v = (float4)(vp_mul((");
                out_bytes(&b, A, Alen); out_lit(&b, "),("); out_bytes(&b, B, Blen); out_lit(&b, "))");
                break;
            case 0x03:
                out_lit(&b, "    { float4 _v = (float4)((");
                out_bytes(&b, A, Alen); out_lit(&b, ")+("); out_bytes(&b, C, Clen); out_ch(&b, ')');
                break;
            case 0x04:
                out_lit(&b, "    { float4 _v = (float4)(vp_mul((");
                out_bytes(&b, A, Alen); out_lit(&b, "),("); out_bytes(&b, B, Blen);
                out_lit(&b, "))+("); out_bytes(&b, C, Clen); out_ch(&b, ')');
                break;
            case 0x05:
                out_lit(&b, "    { float4 _v = (float4)(vp_dot3((");
                out_bytes(&b, A, Alen); out_lit(&b, "),("); out_bytes(&b, B, Blen); out_lit(&b, "))");
                break;
            case 0x06:
                out_lit(&b, "    { float4 _v = (float4)((vp_dot3((");
                out_bytes(&b, A, Alen); out_lit(&b, "),("); out_bytes(&b, B, Blen);
                out_lit(&b, "))+("); out_bytes(&b, B, Blen); out_lit(&b, ").w)");
                break;
            case 0x07:
                out_lit(&b, "    { float4 _v = (float4)(vp_dot4((");
                out_bytes(&b, A, Alen); out_lit(&b, "),("); out_bytes(&b, B, Blen); out_lit(&b, "))");
                break;
            case 0x08:
                out_lit(&b, "    { float4 _v = (float4)(float4(1,(");
                out_bytes(&b, A, Alen); out_lit(&b, ").y*("); out_bytes(&b, B, Blen);
                out_lit(&b, ").y,("); out_bytes(&b, A, Alen); out_lit(&b, ").z,(");
                out_bytes(&b, B, Blen); out_lit(&b, ").w)");
                break;
            case 0x09:
                out_lit(&b, "    { float4 _v = (float4)(min((");
                out_bytes(&b, A, Alen); out_lit(&b, "),("); out_bytes(&b, B, Blen); out_lit(&b, "))");
                break;
            case 0x0A:
                out_lit(&b, "    { float4 _v = (float4)(max((");
                out_bytes(&b, A, Alen); out_lit(&b, "),("); out_bytes(&b, B, Blen); out_lit(&b, "))");
                break;
            case 0x0B:
                out_lit(&b, "    { float4 _v = (float4)((float4)((");
                out_bytes(&b, A, Alen); out_lit(&b, ")<("); out_bytes(&b, B, Blen); out_lit(&b, "))");
                break;
            case 0x0C:
                out_lit(&b, "    { float4 _v = (float4)((float4)((");
                out_bytes(&b, A, Alen); out_lit(&b, ")>=("); out_bytes(&b, B, Blen); out_lit(&b, "))");
                break;
            case 0x0E:
                out_lit(&b, "    { float4 _v = (float4)(frac(");
                out_bytes(&b, A, Alen); out_ch(&b, ')');
                break;
            case 0x0F:
                out_lit(&b, "    { float4 _v = (float4)(floor(");
                out_bytes(&b, A, Alen); out_ch(&b, ')');
                break;
            case 0x10:
                out_lit(&b, "    { float4 _v = (float4)((float4)((");
                out_bytes(&b, A, Alen); out_lit(&b, ")==("); out_bytes(&b, B, Blen); out_lit(&b, "))");
                break;
            case 0x11:
                out_lit(&b, "    { float4 _v = (float4)((float4)0");
                break;
            case 0x12:
                out_lit(&b, "    { float4 _v = (float4)((float4)((");
                out_bytes(&b, A, Alen); out_lit(&b, ")>("); out_bytes(&b, B, Blen); out_lit(&b, "))");
                break;
            case 0x13:
                out_lit(&b, "    { float4 _v = (float4)((float4)((");
                out_bytes(&b, A, Alen); out_lit(&b, ")<=("); out_bytes(&b, B, Blen); out_lit(&b, "))");
                break;
            case 0x14:
                out_lit(&b, "    { float4 _v = (float4)((float4)((");
                out_bytes(&b, A, Alen); out_lit(&b, ")!=("); out_bytes(&b, B, Blen); out_lit(&b, "))");
                break;
            case 0x15:
                out_lit(&b, "    { float4 _v = (float4)(float4(1,1,1,1)");
                break;
            case 0x16:
                out_lit(&b, "    { float4 _v = (float4)(sign(");
                out_bytes(&b, A, Alen); out_ch(&b, ')');
                break;
            case 0x19: {
                const u32 tex_unit = (d2 >> 8) & 3u;
                out_lit(&b, "    { float4 _v = (float4)(");
                if ((vtex_mask >> tex_unit) & 1u) {
                    out_lit(&b, "rsx_vtex");
                    out_ch(&b, (char)('0' + tex_unit));
                    out_lit(&b, ".SampleLevel(rsx_vsamp");
                    out_ch(&b, (char)('0' + tex_unit));
                    out_lit(&b, ", (");
                    out_bytes(&b, A, Alen);
                    out_lit(&b, ").xy, 0.0)");
                } else {
                    out_lit(&b, "float4(0,0,0,0)");
                }
                break;
            }
            case 0x0D: /* ARL: address register load, rounds down */
                if (vmx|vmy|vmz|vmw) {
                    char m[6]; u32 mlen = mask_str(vmx,vmy,vmz,vmw,m);
                    out_lit(&b, "    { int4 _a = (int4)floor(");
                    out_bytes(&b, A, Alen);
                    out_lit(&b, "); a");
                    out_ch(&b, (char)('0' + (addr_sel & 1u)));
                    out_ch(&b, '.');
                    out_bytes(&b, m, mlen);
                    out_lit(&b, " = _a.");
                    out_bytes(&b, m, mlen);
                    out_lit(&b, "; }\n");
                }
                handled = 0;
                break;
            default:
                n_flow_skipped++;
                out_lit(&b, "    /* TODO: unhandled VP vec op */\n");
                handled = 0;
                break;
            }

            if (handled) {
                char m[6]; u32 mlen = mask_str(vmx,vmy,vmz,vmw,m);
                out_lit(&b, ");");
                if (saturate) out_lit(&b, " _v = saturate(_v);");
                out_ch(&b, '\n');
                if (vec_result && dst_out != 0x1F)
                    emit_store_cc_fast(&b, "o", 1u, dst_out & 15u, m, mlen, &cc);
                if (dst_tmp != 0x3F)
                    emit_store_cc_fast(&b, "r", 1u, dst_tmp & 31u, m, mlen, &cc);
                if (cc_update)
                    emit_store_cc_fast(&b, "cc", 2u, cc.sel, m, mlen, &cc);
                out_lit(&b, "    }\n");
            } else {
                (void)saved_len;
            }
        }

        /* Flow control has no write mask, so the ALU path below skips it
         * silently. Mark it, with the decoded target, so a dump shows where a
         * program branches. */
        char flow_term[256];
        Out ft = { flow_term, sizeof(flow_term), 0, 0 };
        flow_term[0] = '\0';
        if (vp_is_flow(sca_op)) {
            const u32 tgt = vp_branch_target(d0, d2, d3);
            out_lit(&b, "    /* FLOW ");
            emit(&b, rsx_vp_sca_name(sca_op));
            out_lit(&b, " @");
            out_i32(&b, instrs - 1);
            out_lit(&b, " -> ");
            out_u32(&b, tgt);
            out_lit(&b, " cond=");
            out_u32(&b, cond);
            out_lit(&b, " test=");
            out_ch(&b, (char)('0' + cond_test));
            out_lit(&b, " swz=");
            out_ch(&b, SWZ[(d0 >> 8) & 3]);
            out_ch(&b, SWZ[(d0 >> 6) & 3]);
            out_ch(&b, SWZ[(d0 >> 4) & 3]);
            out_ch(&b, SWZ[(d0 >> 2) & 3]);
            out_lit(&b, " */\n");
            /* The condition applies whether or not cond_test is set: every
             * branch in these programs has test=0 with a real cond. */
            static const char* const cmp[8] = { 0, "<", "==", "<=", ">", "!=", ">=", 0 };
            char c[48];
            Out co = { c, sizeof(c), 0, 0 };
            if (cond == 7)      out_lit(&co, "true");
            else if (cond == 0) out_lit(&co, "false");
            else {
                out_lit(&co, "(cc[");
                out_ch(&co, (char)('0' + ((d0 >> 25) & 1u)));
                out_lit(&co, "].");
                out_ch(&co, SWZ[(d0 >> 8) & 3]);
                out_ch(&co, ' ');
                emit(&co, cmp[cond]);
                out_lit(&co, " 0.0)");
            }
            const int next = instrs;
            if (sca_op == 0x09 || sca_op == 0x08) {          /* BRI, BRA */
                out_lit(&ft, "        _pc = ");
                out_bytes(&ft, c, co.len);
                out_lit(&ft, " ? ");
                out_u32(&ft, tgt);
                out_lit(&ft, " : ");
                out_i32(&ft, next);
                out_lit(&ft, ";\n");
            } else if (sca_op == 0x0A || sca_op == 0x0B) {   /* CAL, CLI */
                out_lit(&ft, "        if (");
                out_bytes(&ft, c, co.len);
                out_lit(&ft, ") { _cs[_csp] = ");
                out_i32(&ft, next);
                out_lit(&ft, "; _csp = min(_csp + 1, 7); _pc = ");
                out_u32(&ft, tgt);
                out_lit(&ft, "; } else _pc = ");
                out_i32(&ft, next);
                out_lit(&ft, ";\n");
            } else if (sca_op == 0x0C) {                     /* RET */
                out_lit(&ft, "        if (");
                out_bytes(&ft, c, co.len);
                out_lit(&ft, ") { if (_csp > 0) { _csp--; _pc = _cs[_csp]; } else _pc = -1; } else _pc = ");
                out_i32(&ft, next);
                out_lit(&ft, ";\n");
            } else {                                         /* BRB/CLB: boolean-register branches */
                n_flow_skipped++;
                out_lit(&ft, "        _pc = ");
                out_i32(&ft, next);
                out_lit(&ft, "; /* TODO: ");
                emit(&ft, rsx_vp_sca_name(sca_op));
                out_lit(&ft, " not modelled */\n");
            }
        }
        /* ---- scalar ALU (reads SRC2) ---- */
        if ((smx|smy|smz|smw) && sca_op != 0x00) {
            if (!Clen)
                Clen = fmt_src_fast(src2, a2, input_src, const_src, index_const, addr_sel, addr_swz, C);
            int sca_handled = 1;
            switch (sca_op) {
            case 0x01:
                out_lit(&b, "    { float4 _v = (float4)(");
                out_bytes(&b, C, Clen);
                break;
            case 0x02:
                out_lit(&b, "    { float4 _v = (float4)((1.0/(");
                out_bytes(&b, C, Clen); out_lit(&b, ").x)");
                break;
            case 0x03:
                out_lit(&b, "    { float4 _v = (float4)(clamp(1.0/(");
                out_bytes(&b, C, Clen); out_lit(&b, ").x, 5.42101e-20, 1.884467e19)");
                break;
            case 0x04:
                out_lit(&b, "    { float4 _v = (float4)(rsqrt(max(abs((");
                out_bytes(&b, C, Clen); out_lit(&b, ").x), 1e-10))");
                break;
            case 0x05:
            case 0x0E:
                out_lit(&b, "    { float4 _v = (float4)(exp2((");
                out_bytes(&b, C, Clen); out_lit(&b, ").x)");
                break;
            case 0x06:
            case 0x0D:
                out_lit(&b, "    { float4 _v = (float4)(log2(max(abs((");
                out_bytes(&b, C, Clen); out_lit(&b, ").x), 1e-10))");
                break;
            case 0x0F:
                out_lit(&b, "    { float4 _v = (float4)(sin((");
                out_bytes(&b, C, Clen); out_lit(&b, ").x)");
                break;
            case 0x10:
                out_lit(&b, "    { float4 _v = (float4)(cos((");
                out_bytes(&b, C, Clen); out_lit(&b, ").x)");
                break;
            case 0x07: /* LIT: (1, max(s.x,0), s.x>0 ? 2^(s.w*log2(max(s.y,eps))) : 0, 1) */
                out_lit(&b, "    { float4 _v = (float4)(float4(1.0, max((");
                out_bytes(&b, C, Clen); out_lit(&b, ").x, 0.0), ((");
                out_bytes(&b, C, Clen); out_lit(&b, ").x > 0.0) ? exp2(clamp((");
                out_bytes(&b, C, Clen); out_lit(&b, ").w, -127.996, 127.996) * log2(max((");
                out_bytes(&b, C, Clen); out_lit(&b, ").y, 1e-10))) : 0.0, 1.0)");
                break;
            default:
                n_flow_skipped++;
                out_lit(&b, "    /* TODO: VP flow-control op skipped */\n");
                sca_handled = 0;
                break;
            }
            if (sca_handled) {
                char m[6]; u32 mlen = mask_str(smx,smy,smz,smw,m);
                out_lit(&b, ");");
                if (saturate) out_lit(&b, " _v = saturate(_v);");
                out_ch(&b, '\n');
                /* SCA writes the output register when the VEC unit does not
                 * own it; otherwise it targets its own temp. */
                if (!vec_result && dst_out != 0x1F)
                    emit_store_cc_fast(&b, "o", 1u, dst_out & 15u, m, mlen, &cc);
                if (sca_dst_tmp != 0x3F)
                    emit_store_cc_fast(&b, "r", 1u, sca_dst_tmp & 31u, m, mlen, &cc);
                out_lit(&b, "    }\n");
            }
        }

        if (has_flow && ft.len) {
            out_bytes(&b, flow_term, ft.len);
            out_lit(&b, "    }\n");
            block_open = 0;
        }
        if (d3 & 1u) break; /* end */
    }
    if (block_open) out_lit(&b, "        _pc = -1;\n    }\n");

    if (b.overflow) return -1;

    /* ---- assemble full shader ---- */
    Out o = { out, out_size, 0, 0 };
    if (!compact_inputs) {
        out_lit(&o,
            /* All 16 RSX vertex attributes arrive as float4 (the harness
             * fetches and converts them on the CPU). */
            "struct VSInput {\n"
            "    float4 a0:ATTR0;  float4 a1:ATTR1;  float4 a2:ATTR2;  float4 a3:ATTR3;\n"
            "    float4 a4:ATTR4;  float4 a5:ATTR5;  float4 a6:ATTR6;  float4 a7:ATTR7;\n"
            "    float4 a8:ATTR8;  float4 a9:ATTR9;  float4 a10:ATTR10; float4 a11:ATTR11;\n"
            "    float4 a12:ATTR12; float4 a13:ATTR13; float4 a14:ATTR14; float4 a15:ATTR15;\n"
            "};\n");
    } else {
        out_lit(&o, "struct VSInput {\n");
        if (!(input_mask & 0xFFFFu))
            out_lit(&o, "    uint vertex_id:SV_VertexID;\n");
        for (u32 attr = 0; attr < 16; attr++) {
            if (!(input_mask & (1u << attr))) continue;
            out_lit(&o, "    float4 a");
            out_u32(&o, attr);
            out_lit(&o, ":ATTR");
            out_u32(&o, attr);
            out_lit(&o, ";\n");
        }
        out_lit(&o, "};\n");
    }
    out_lit(&o,
        "struct VSOutput {\n"
        "    float4 pos:SV_Position; float4 col0:COLOR0; float4 col1:COLOR1;\n"
        "    float4 fog:FOG;\n"
        "    float4 t0:TEXCOORD0; float4 t1:TEXCOORD1; float4 t2:TEXCOORD2; float4 t3:TEXCOORD3;\n"
        "    float4 t4:TEXCOORD4; float4 t5:TEXCOORD5; float4 t6:TEXCOORD6; float4 t7:TEXCOORD7;\n"
        "};\n"
        /* b0: 512 vec4 transform constants + the RSX viewport transform,
         * pre-mapped by the harness to D3D clip space:
         *   ndc.xyz = clip.xyz * vp_posscale.xyz + clip.w * vp_posoffset.xyz */
        "cbuffer VPConst : register(b0) {\n"
        "    float4 vp_c[512];\n"
        "    float4 vp_posscale;\n"
        "    float4 vp_posoffset;\n"
        "};\n"
        /* NV vertex programs multiply by the legacy rule: 0 times anything,
         * INF and NaN included, is 0. IEEE gives NaN, and one RCP of a zero
         * distance then poisons a whole lighting sum -- Tornado Outbreak's UI
         * text came out NaN, which the FP's NaN guard turned into black. */
        /* Scalar logic per component: glslang's HLSL front end (the Metal
         * path) does not take || on vectors. */
        "float vp_mul1(float a, float b) { return (a == 0.0 || b == 0.0) ? 0.0 : a * b; }\n"
        "float4 vp_mul(float4 a, float4 b) { return float4(vp_mul1(a.x, b.x), vp_mul1(a.y, b.y),"
        " vp_mul1(a.z, b.z), vp_mul1(a.w, b.w)); }\n"
        "float vp_dot3(float4 a, float4 b) { float4 m = vp_mul(a, b); return m.x + m.y + m.z; }\n"
        "float vp_dot4(float4 a, float4 b) { float4 m = vp_mul(a, b); return m.x + m.y + m.z + m.w; }\n");

    for (u32 vtu = 0; vtu < 4; vtu++) {
        if (!((vtex_mask >> vtu) & 1u)) continue;
        out_lit(&o, "Texture2D rsx_vtex");
        out_ch(&o, (char)('0' + vtu));
        out_lit(&o, " : register(t");
        out_u32(&o, 16u + vtu);
        out_lit(&o, ");\nSamplerState rsx_vsamp");
        out_ch(&o, (char)('0' + vtu));
        out_lit(&o, " : register(s");
        out_ch(&o, (char)('0' + vtu));
        out_lit(&o, ");\n");
    }

    out_lit(&o, "VSOutput main(VSInput input) {\n");
    if (!compact_inputs) {
        out_lit(&o,
            "    float4 v[16];\n"
            "    v[0]=input.a0;  v[1]=input.a1;  v[2]=input.a2;  v[3]=input.a3;\n"
            "    v[4]=input.a4;  v[5]=input.a5;  v[6]=input.a6;  v[7]=input.a7;\n"
            "    v[8]=input.a8;  v[9]=input.a9;  v[10]=input.a10; v[11]=input.a11;\n"
            "    v[12]=input.a12; v[13]=input.a13; v[14]=input.a14; v[15]=input.a15;\n");
    } else {
        out_lit(&o,
            "    float4 v[16];\n"
            "    [unroll] for (int _k=0;_k<16;_k++) v[_k]=float4(0,0,0,1);\n");
        for (u32 attr = 0; attr < 16; attr++) {
            if (!(input_mask & (1u << attr))) continue;
            out_lit(&o, "    v[");
            out_u32(&o, attr);
            out_lit(&o, "]=input.a");
            out_u32(&o, attr);
            out_lit(&o, ";\n");
        }
    }
    out_lit(&o,
        "    float4 r[32]; float4 o[16];\n"
        "    [unroll] for (int _i=0;_i<32;_i++) r[_i]=(float4)0;\n"
        "    [unroll] for (int _j=0;_j<16;_j++) o[_j]=float4(0,0,0,1);\n"
        "    int4 a0 = (int4)0; int4 a1 = (int4)0;\n"
        "    float4 cc[2]; cc[0] = (float4)0; cc[1] = (float4)0;\n");

    if (has_flow) {
        /* VP_FLOW_ITERS=<n>: cap on state-machine steps per vertex (default
         * 16384). A branch whose condition we model wrong spins to the cap on
         * EVERY vertex; on a big frame that is a GPU timeout (DEVICE_HUNG,
         * inFamous 2026-10-04). Lower it to test that theory. */
        static int s_iters = -1;
        if (s_iters < 0) { const char* e = getenv("VP_FLOW_ITERS");
                           s_iters = (e && atoi(e) > 0) ? atoi(e) : 16384; }
        { static int n = 0; if ((n < 16 && n++ < 16))
            fprintf(stderr, "[VP] flow-control program (%d instrs) -> state machine, cap %d steps/vertex\n",
                    instrs, s_iters); }
        out_lit(&o, "    int _pc = 0; int _cs[8]; int _csp = 0;\n"
                    "    [loop] for (int _it = 0; _it < ");
        out_i32(&o, s_iters);
        out_lit(&o, " && _pc >= 0; _it++) {\n");
    }
    out_bytes(&o, body, b.len);
    if (has_flow) out_lit(&o, "    }\n");

    /* Output register map (see header comment): o0 = HPOS through the RSX
     * viewport transform, o1/o2 = colors, o5.x = fog, o7..o14 = TEX0..7. */
    out_lit(&o,
        "    VSOutput Out;\n"
        "    float4 _p = o[0];\n"
        "    Out.pos = float4(_p.xyz * vp_posscale.xyz + _p.w * vp_posoffset.xyz, _p.w);\n"
        "    Out.col0 = o[1]; Out.col1 = o[2]; Out.fog = o[5].xxxx;\n"
        "    Out.t0=o[7];  Out.t1=o[8];  Out.t2=o[9];  Out.t3=o[10];\n"
        "    Out.t4=o[11]; Out.t5=o[12]; Out.t6=o[13]; Out.t7=o[14];\n"
        "    return Out;\n"
        "}\n");

    (void)n_cond_skipped;
    (void)n_flow_skipped;
    if (o.overflow) return -1;
    return instrs;
}
