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

#if defined(_MSC_VER)
#define VP_INLINE static __forceinline
#define VP_NOINLINE __declspec(noinline)
#define VP_COLD_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define VP_INLINE static inline __attribute__((always_inline))
#define VP_NOINLINE __attribute__((noinline))
#define VP_COLD_NOINLINE __attribute__((noinline, cold))
#else
#define VP_INLINE static inline
#define VP_NOINLINE
#define VP_COLD_NOINLINE
#endif

#if defined(__GNUC__) || defined(__clang__)
#define VP_LIKELY(x)   __builtin_expect(!!(x), 1)
#define VP_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define VP_LIKELY(x)   (x)
#define VP_UNLIKELY(x) (x)
#endif

/* ---- little-endian word read (RPCS3-capture native order) --------------- */
VP_INLINE u32 rd_le(const u8* p)
{
    u32 w;
    memcpy(&w, p, 4);
    return w;
}

/* One 16-byte instruction slot loaded as a block so the compiler can use one
 * vector/wide load instead of four scalar loads in the decompile loop. */
typedef struct { u32 d0, d1, d2, d3; } vp_words16;
VP_INLINE vp_words16 vp_read_words16_fast(const u8* p)
{
    vp_words16 r;
    memcpy(&r, p, sizeof r);
    return r;
}

/* ---- opcode names ------------------------------------------------------ */
const char* rsx_vp_vec_name(u32 op)
{
    static const char* n[] = {"NOP","MOV","MUL","ADD","MAD","DP3","DPH","DP4",
        "DST","MIN","MAX","SLT","SGE","ARL","FRC","FLR","SEQ","SFL","SGT","SLE",
        "SNE","STR","SSG","?","?","TXL"};
    return op < 26 ? n[op] : "?";
}
static const char* const vp_sca_names[21] = {
    "NOP","MOV","RCP","RCC","RSQ","EXP","LOG","LIT",
    "BRA","BRI","CAL","CLI","RET","LG2","EX2","SIN","COS","BRB","CLB","PSH","POP"};
const char* rsx_vp_sca_name(u32 op)
{
    return op < 21 ? vp_sca_names[op] : "?";
}
/* Every scalar mnemonic above is exactly three characters; unknown is one. */
VP_INLINE u32 vp_sca_name_len(u32 op) { return op < 21 ? 3u : 1u; }

u32 rsx_vp_program_size_instrs(const u8* ucode, u32 max_bytes)
{
    if (!ucode) return 0;
    u32 off = 0, instrs = 0;
    /* Scan four instruction slots per iteration; only each D3.end bit matters. */
    while (off + 64u <= max_bytes) {
        if (rd_le(ucode + off + 12) & 1u) return instrs + 1u;
        if (rd_le(ucode + off + 28) & 1u) return instrs + 2u;
        if (rd_le(ucode + off + 44) & 1u) return instrs + 3u;
        if (rd_le(ucode + off + 60) & 1u) return instrs + 4u;
        instrs += 4u;
        off += 64u;
    }
    while (off + 16u <= max_bytes) {
        instrs++;
        if (rd_le(ucode + off + 12) & 1u) return instrs;   /* D3.end */
        off += 16u;
    }
    return 0;
}

/* ---- output appender --------------------------------------------------- */
/* Buffers are consumed by explicit length; only the final shader string is
 * NUL-terminated, once, after emission. */
typedef struct { char* p; u32 cap; u32 len; int overflow; } Out;

/* Short copies (operand expressions, masks, most literal fragments) inline to
 * fixed-width moves; only long fragments fall back to a libc memcpy call. */
VP_INLINE void copy_small(char* d, const char* s, u32 n)
{
    if (n >= 16u) {
        memcpy(d, s, 16); d += 16; s += 16; n -= 16u;
        if (n >= 16u) {
            memcpy(d, s, 16); d += 16; s += 16; n -= 16u;
            if (n >= 16u) {
                memcpy(d, s, 16); d += 16; s += 16; n -= 16u;
            }
        }
    }
    if (n >= 8u) { memcpy(d, s, 8); d += 8; s += 8; n -= 8u; }
    if (n >= 4u) { memcpy(d, s, 4); d += 4; s += 4; n -= 4u; }
    if (n >= 2u) { memcpy(d, s, 2); d += 2; s += 2; n -= 2u; }
    if (n) d[0] = s[0];
}

VP_NOINLINE static void out_long(Out* o, const char* s, u32 n)
{
    if (VP_UNLIKELY(o->len + n >= o->cap)) { o->overflow = 1; return; }
    memcpy(o->p + o->len, s, n);
    o->len += n;
}

VP_INLINE void out_bytes(Out* o, const char* s, u32 n)
{
    if (n <= 63u) {
        if (VP_UNLIKELY(o->len + n >= o->cap)) { o->overflow = 1; return; }
        copy_small(o->p + o->len, s, n);
        o->len += n;
    } else {
        out_long(o, s, n);
    }
}

/* Table fragments and write masks are all <= 63 bytes, so the hot emitter can
 * skip the long-fragment branch and out_long call. */
VP_INLINE void out_frag(Out* o, const char* s, u32 n)
{
    if (VP_UNLIKELY(o->len + n >= o->cap)) { o->overflow = 1; return; }
    copy_small(o->p + o->len, s, n);
    o->len += n;
}

/* Append one formatted source/operand expression from a fixed 40-byte
 * scratch buffer. Head/tail overlapping copies handle short lengths with one
 * or two unaligned moves and never read or write past the logical length, so
 * partial output on buffer overflow stays byte-identical as well. */
VP_INLINE void out_expr(Out* o, const char* s, u32 n)
{
    if (VP_UNLIKELY(o->len + n >= o->cap)) { o->overflow = 1; return; }
    char* d = o->p + o->len;
    if (n >= 16u) {
        u32 off = 0;
        do {
            memcpy(d + off, s + off, 16u);
            off += 16u;
        } while (off + 16u <= n);
        if (off != n)
            memcpy(d + n - 16u, s + n - 16u, 16u);
    } else if (n >= 8u) {
        memcpy(d, s, 8u);
        memcpy(d + n - 8u, s + n - 8u, 8u);
    } else if (n >= 4u) {
        memcpy(d, s, 4u);
        memcpy(d + n - 4u, s + n - 4u, 4u);
    } else if (n >= 2u) {
        memcpy(d, s, 2u);
        memcpy(d + n - 2u, s + n - 2u, 2u);
    } else if (n) {
        d[0] = s[0];
    }
    o->len += n;
}

#define out_lit(o, lit) out_bytes((o), "" lit "", (u32)(sizeof("" lit "") - 1u))

VP_INLINE void out_ch(Out* o, char ch)
{
    if (VP_UNLIKELY(o->len + 1u >= o->cap)) { o->overflow = 1; return; }
    o->p[o->len++] = ch;
}

/* Two decimal digits per byte pair, for branch-light small integer output. */
static const char VP_DIG2[201] =
    "00010203040506070809"
    "10111213141516171819"
    "20212223242526272829"
    "30313233343536373839"
    "40414243444546474849"
    "50515253545556575859"
    "60616263646566676869"
    "70717273747576777879"
    "80818283848586878889"
    "90919293949596979899";

/* Source operand indices are at most 1023 (10-bit const_src), inputs 15 and
 * temps 31; the bounded conversion avoids a dead decimal-division loop at
 * every inlined call site. */
VP_INLINE u32 u32_to_str(char* d, u32 v)
{
    if (v < 10u) {
        d[0] = (char)('0' + v);
        return 1u;
    }
    if (v < 100u) {
        const char* s = VP_DIG2 + (v << 1);
        d[0] = s[0]; d[1] = s[1];
        return 2u;
    }
    if (v < 1000u) {
        const u32 q = v / 100u;
        const u32 r = v - q * 100u;
        const char* ls = VP_DIG2 + (r << 1);
        d[0] = (char)('0' + q);
        d[1] = ls[0]; d[2] = ls[1];
        return 3u;
    }
    /* 1000..1023 */
    const char* ls = VP_DIG2 + ((v - 1000u) << 1);
    d[0] = '1'; d[1] = '0'; d[2] = ls[0]; d[3] = ls[1];
    return 4u;
}

VP_COLD_NOINLINE static void out_u32_long(Out* o, u32 v)
{
    char tmp[10];
    u32 n = 0;
    while (v) {
        tmp[n++] = (char)('0' + (v % 10u));
        v /= 10u;
    }
    if (VP_UNLIKELY(o->len + n >= o->cap)) { o->overflow = 1; return; }
    char* d = o->p + o->len;
    for (u32 i = 0; i < n; i++) d[i] = tmp[n - 1u - i];
    o->len += n;
}

VP_INLINE void out_u32(Out* o, u32 v)
{
    if (v < 10u) {
        if (VP_UNLIKELY(o->len + 1u >= o->cap)) { o->overflow = 1; return; }
        o->p[o->len++] = (char)('0' + v);
        return;
    }
    if (v < 100u) {
        if (VP_UNLIKELY(o->len + 2u >= o->cap)) { o->overflow = 1; return; }
        const char* s = VP_DIG2 + (v << 1);
        char* d = o->p + o->len;
        d[0] = s[0]; d[1] = s[1];
        o->len += 2u;
        return;
    }
    if (v < 10000u) {
        const u32 q = v / 100u;
        const u32 r = v - q * 100u;
        const char* ls = VP_DIG2 + (r << 1);
        if (q < 10u) {
            if (VP_UNLIKELY(o->len + 3u >= o->cap)) { o->overflow = 1; return; }
            char* d = o->p + o->len;
            d[0] = (char)('0' + q);
            d[1] = ls[0]; d[2] = ls[1];
            o->len += 3u;
            return;
        }
        if (VP_UNLIKELY(o->len + 4u >= o->cap)) { o->overflow = 1; return; }
        const char* hs = VP_DIG2 + (q << 1);
        char* d = o->p + o->len;
        d[0] = hs[0]; d[1] = hs[1]; d[2] = ls[0]; d[3] = ls[1];
        o->len += 4u;
        return;
    }
    out_u32_long(o, v);
}

VP_INLINE void out_i32(Out* o, int v)
{
    if (v < 0) {
        out_ch(o, '-');
        out_u32(o, (u32)(-(long long)v));
    } else {
        out_u32(o, (u32)v);
    }
}

/* ---- source operand ---------------------------------------------------- */
static const char SWZ[4] = {'x','y','z','w'};

/* Build the HLSL expression for one 17-bit source field directly into `buf`.
 * Returns length written.
 * reg_type: 1 = temp r[], 2 = input v[], 3 = constant vp_c[]. */
VP_INLINE u32 fmt_src_fast(u32 src, int is_abs, u32 input_src, u32 const_src,
                           int index_const, u32 addr_sel, u32 addr_swz,
                           char* buf)
{
    char* d = buf;
    const u32 reg_type = src & 3u;
    const u32 tmp_src  = (src >> 2) & 0x3Fu;
    const u32 sw = (src >> 8) & 3u, sz = (src >> 10) & 3u;
    const u32 sy = (src >> 12) & 3u, sx = (src >> 14) & 3u;
    const int neg = (int)((src >> 16) & 1u);

    if (neg) *d++ = '-';
    if (is_abs) { memcpy(d, "abs(", 4); d += 4; }
    else        *d++ = '(';

    switch (reg_type) {
    case 2:
        d[0] = 'v'; d[1] = '[';
        d += 2;
        d += u32_to_str(d, input_src & 15u);
        *d++ = ']';
        break;
    case 3:
        if (index_const) {
            memcpy(d, "vp_c[(", 6); d += 6;
            d += u32_to_str(d, const_src);
            memcpy(d, "u + a", 5); d += 5;
            *d++ = (char)('0' + (addr_sel & 1u));
            *d++ = '.';
            *d++ = SWZ[addr_swz & 3u];
            memcpy(d, ") & 511u]", 9); d += 9;
        } else {
            memcpy(d, "vp_c[", 5); d += 5;
            d += u32_to_str(d, const_src & 511u);
            *d++ = ']';
        }
        break;
    default:
        d[0] = 'r'; d[1] = '[';
        d += 2;
        d += u32_to_str(d, tmp_src & 31u);
        *d++ = ']';
        break;
    }

    d[0] = ')'; d[1] = '.';
    d[2] = SWZ[sx]; d[3] = SWZ[sy]; d[4] = SWZ[sz]; d[5] = SWZ[sw];
    return (u32)(d + 6 - buf);
}

/* Writemask strings indexed by the raw D3 mask nibble
 * (bit0 = w, bit1 = z, bit2 = y, bit3 = x): ordered x,y,z,w. Rows are packed
 * to 4 bytes (space padded) so the hot path copies a fixed word; only the
 * first VP_MASK_LEN[m] bytes are logically emitted. */
static const char VP_MASK_STR[16][4] = {
    {' ',' ',' ',' '}, {'w',' ',' ',' '}, {'z',' ',' ',' '}, {'z','w',' ',' '},
    {'y',' ',' ',' '}, {'y','w',' ',' '}, {'y','z',' ',' '}, {'y','z','w',' '},
    {'x',' ',' ',' '}, {'x','w',' ',' '}, {'x','z',' ',' '}, {'x','z','w',' '},
    {'x','y',' ',' '}, {'x','y','w',' '}, {'x','y','z',' '}, {'x','y','z','w'}
};
static const u8 VP_MASK_LEN[16] = {0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4};

VP_COLD_NOINLINE static void emit_store_fast_slow(Out* b, const char* dst_prefix,
                                                 u32 prefix_len, u32 idx,
                                                 const char* m, u32 mlen)
{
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

/* Emit "        dst[idx].mask = _v.mask;\n" (skips when mask empty). The
 * common case formats the whole store through one capacity check; a near-full
 * buffer falls back to the piecewise path to keep exact overflow behavior. */
VP_INLINE void emit_store_fast(Out* b, const char* dst_prefix, u32 prefix_len,
                               u32 idx, const char* m, u32 mlen)
{
    if (!mlen) return;
    const u32 idx_len = idx < 10u ? 1u : 2u;
    const u32 total = 8u + prefix_len + 1u + idx_len + 2u + mlen + 6u +
                      mlen + 2u;
    if (VP_UNLIKELY(b->len + total >= b->cap)) {
        emit_store_fast_slow(b, dst_prefix, prefix_len, idx, m, mlen);
        return;
    }
    char* d = b->p + b->len;
    memcpy(d, "        ", 8u); d += 8;
    memcpy(d, dst_prefix, prefix_len); d += prefix_len;
    *d++ = '[';
    if (idx_len == 1u) *d++ = (char)('0' + idx);
    else {
        const char* ds = VP_DIG2 + (idx << 1);
        d[0] = ds[0]; d[1] = ds[1]; d += 2;
    }
    d[0] = ']'; d[1] = '.'; d += 2;
    memcpy(d, m, 4u); d += mlen;
    memcpy(d, " = _v.", 6u); d += 6;
    if (mlen == 1u) *d = m[0];
    else memcpy(d, m, 4u);          /* ";" + "\n" tail has >=4 bytes for mlen>=2 */
    d += mlen;
    d[0] = ';'; d[1] = '\n';
    b->len += total;
}

/* Close an ALU statement: ");" + optional saturate + newline. A near-full
 * buffer falls back to the original piecewise appends so partial output on
 * overflow stays identical. */
VP_INLINE void vp_close_alu(Out* b, int saturate)
{
    if (saturate) {
        if (VP_UNLIKELY(b->len + (u32)(sizeof("); _v = saturate(_v);\n") - 1u) >= b->cap)) {
            out_lit(b, ");");
            out_lit(b, " _v = saturate(_v);");
            out_ch(b, '\n');
            return;
        }
        out_lit(b, "); _v = saturate(_v);\n");
    } else {
        if (VP_UNLIKELY(b->len + 3u >= b->cap)) {
            out_lit(b, ");");
            out_ch(b, '\n');
            return;
        }
        out_lit(b, ");\n");
    }
}

/* ---- flow control -------------------------------------------------------- */
#define RSX_VP_MAX_INSTR 512

static u32 s_vp_branch_base = 0;   /* VP slot the program being decompiled starts at */
void rsx_vp_set_branch_base(u32 start_slot) { s_vp_branch_base = start_slot; }

/* BRA BRI CAL CLI RET BRB CLB (scalar opcodes): 0x08..0x0C, 0x11, 0x12. */
#define VP_FLOW_MASK 0x61F00u
VP_INLINE int vp_is_flow(u32 sca_op)
{
    return (int)((VP_FLOW_MASK >> sca_op) & 1u);
}

/* Branch target (NV40 layout, RPCS3 as oracle): D0[23] << 9 | D2[0:5] << 3 |
 * D3[29:31], an absolute VP slot; made relative to the program start. */
VP_INLINE u32 vp_branch_target(u32 d0, u32 d2, u32 d3)
{
    const u32 t = (((d0 >> 23) & 1u) << 9) | ((d2 & 0x3Fu) << 3) | ((d3 >> 29) & 7u);
    const u32 base = s_vp_branch_base;
    return t >= base ? t - base : t;
}

/* Condition-code state for one instruction (D0). The NV40 VP has two CC
 * registers; a write under cond-test lands only in the components whose
 * CC component (through the D0 CC swizzle) compares true against zero.
 * cond: 0 = never, 1 LT, 2 EQ, 3 LE, 4 GT, 5 NE, 6 GE, 7 = always. */
typedef struct { int test; u32 cond, sel; char swz[4]; } CondCtx;

static const char* const VP_CMP_TXT[8] = { 0, "<", "==", "<=", ">", "!=", ">=", 0 };
static const u8 VP_CMP_LEN[8] = { 0, 1, 2, 2, 1, 2, 2, 0 };

/* Predicated stores are rare (cc test active); keep the per-component emission
 * loop out of the hot unconditional store path. */
VP_COLD_NOINLINE static void emit_store_cc_slow(
    Out* b, const char* dst_prefix, u32 prefix_len, u32 idx,
    const char* m, u32 mlen, const CondCtx* cc)
{
    if (cc->cond == 0) return;                      /* FL: never writes */
    for (u32 k = 0; k < mlen; k++) {
        const char ch = m[k];
        const int ci = (ch == 'x') ? 0 : (ch == 'y') ? 1 : (ch == 'z') ? 2 : 3;
        out_lit(b, "        if (cc[");
        out_ch(b, (char)('0' + (cc->sel & 1u)));
        out_lit(b, "].");
        out_ch(b, cc->swz[ci]);
        out_ch(b, ' ');
        out_bytes(b, VP_CMP_TXT[cc->cond], VP_CMP_LEN[cc->cond]);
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

/* Emit the store, predicated per component when a cond test is active. */
VP_INLINE void emit_store_cc_fast(Out* b, const char* dst_prefix, u32 prefix_len,
                                  u32 idx, const char* m, u32 mlen, const CondCtx* cc)
{
    if (VP_LIKELY(!cc->test)) {
        emit_store_fast(b, dst_prefix, prefix_len, idx, m, mlen);
        return;
    }
    emit_store_cc_slow(b, dst_prefix, prefix_len, idx, m, mlen, cc);
}

/* Emit the FLOW comment into `b`. The state-machine branch snippet is emitted
 * after the scalar ALU of the same instruction (see vp_emit_flow_term).
 * Both halves are outlined cold: flow programs are rare and this keeps their
 * scratch buffers out of the hot instruction loop's stack frame. */
VP_COLD_NOINLINE static void vp_emit_flow_comment(
    Out* b, u32 d0, u32 d2, u32 d3, u32 sca_op,
    u32 cond, int cond_test, int instrs)
{
    const u32 tgt = vp_branch_target(d0, d2, d3);
    out_lit(b, "    /* FLOW ");
    out_bytes(b, rsx_vp_sca_name(sca_op), vp_sca_name_len(sca_op));
    out_lit(b, " @");
    out_i32(b, instrs - 1);
    out_lit(b, " -> ");
    out_u32(b, tgt);
    out_lit(b, " cond=");
    out_u32(b, cond);
    out_lit(b, " test=");
    out_ch(b, (char)('0' + cond_test));
    out_lit(b, " swz=");
    out_ch(b, SWZ[(d0 >> 8) & 3]);
    out_ch(b, SWZ[(d0 >> 6) & 3]);
    out_ch(b, SWZ[(d0 >> 4) & 3]);
    out_ch(b, SWZ[(d0 >> 2) & 3]);
    out_lit(b, " */\n");
}

VP_COLD_NOINLINE static void vp_emit_flow_term(
    Out* b, u32 d0, u32 d2, u32 d3, u32 sca_op, u32 cond, int instrs)
{
    char term[256];
    Out ft = { term, sizeof(term), 0u, 0 };
    const u32 tgt = vp_branch_target(d0, d2, d3);
    /* The condition applies whether or not cond_test is set: every branch in
     * these programs has test=0 with a real cond. */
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
        out_bytes(&co, VP_CMP_TXT[cond], VP_CMP_LEN[cond]);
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
    } else {                                         /* BRB/CLB */
        out_lit(&ft, "        _pc = ");
        out_i32(&ft, next);
        out_lit(&ft, "; /* TODO: ");
        out_bytes(&ft, rsx_vp_sca_name(sca_op), vp_sca_name_len(sca_op));
        out_lit(&ft, " not modelled */\n");
    }
    out_bytes(b, term, ft.len);
}

/* Source-use masks indexed by opcode; bit7 = opcode makes analysis inexact.
 * bit0/1/2 = reads src0/src1/src2. */
static const u8 VP_VEC_USE[32] = {
    0,   1,   3,   5,   7,   3,   3,   3,   /* 00..07 */
    3,   3,   3,   3,   3,   1,   1,   1,   /* 08..0F */
    3,   0,   3,   3,   3,   0,   1, 0x80,  /* 10..17 */
   0x80,   1, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80 /* 18..1F */
};
static const u8 VP_SCA_USE[32] = {
    0,   4,   4,   4,   4,   4,   4,   4,   /* 00..07 */
   0x80, 0x80, 0x80, 0x80, 0x80, 4,   4,   4,   /* 08..0F */
    4,  0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, /* 10..17 */
   0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80  /* 18..1F */
};

/* Static literal fragment with its exact byte length, for shared emitters
 * that select a small text table by opcode. Each row is a complete original
 * append fragment so partial output on buffer overflow stays byte-identical. */
typedef struct { const char* s; u32 n; } vp_str;
#define VP_STR(s) { (s), (u32)(sizeof(s) - 1u) }

VP_COLD_NOINLINE static int vp_analysis_fail(rsx_vp_input_analysis* analysis)
{
    analysis->input_mask = 0xFFFFu;
    analysis->exact = 0;
    return -1;
}

VP_COLD_NOINLINE static int vp_decompile_fail(void)
{
    return -1;
}

VP_COLD_NOINLINE static void vp_log_flow_program(int instrs, int iters)
{
    static int n = 0;
    if (n < 16) {
        fprintf(stderr, "[VP] flow-control program (%d instrs) -> state machine, cap %d steps/vertex\n",
                instrs, iters);
        n++;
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
    u32 input_mask = 0;
    int exact = 1;
    const u32 n_avail = max_bytes >> 4;
    u32 idx = 0;
    int instrs = 0;
    int ended = 0;
    for (; idx < n_avail; idx++) {
        const u8* p = ucode + (idx << 4);
        const u32 d1 = rd_le(p + 4);
        const u32 d3 = rd_le(p + 12);
        instrs++;

        const u32 vec_op = (d1 >> 22) & 0x1F;
        const u32 sca_op = (d1 >> 27) & 0x1F;
        const u32 vm = VP_VEC_USE[vec_op] & (u32)(0u - (u32)(((d3 >> 13) & 0xFu) != 0u));
        const u32 sm = VP_SCA_USE[sca_op] & (u32)(0u - (u32)(((d3 >> 17) & 0xFu) != 0u));
        if ((vm | sm) & 0x80u) {
            exact = 0;
            if (d3 & 1u) ended = 1;
            else idx++;
            break;
        }
        const u32 use = vm | sm;
        if (use) {
            const u32 d2 = rd_le(p + 8);
            const u32 input_src = (d1 >> 8) & 0xF;
            /* Only the low two bits (the register type) of each assembled
             * source field are consulted; they come straight from the top bits
             * of D2/D3 without materialising the 17-bit source fields. */
            const u32 hit = ((u32)(((d2 >> 23) & 3u) == 2u) & (use & 1u)) |
                            ((u32)(((d2 >> 6) & 3u) == 2u) & ((use >> 1) & 1u)) |
                            ((u32)(((d3 >> 21) & 3u) == 2u) & ((use >> 2) & 1u));
            input_mask |= hit << input_src;
        }
        if (d3 & 1u) {
            ended = 1;
            break;
        }
    }
    if (!ended) {
        /* Scan the remainder for D3.end only; mask/exact are already forced
         * to their conservative values once an inexact opcode is seen.
         * Four slots per iteration matches rsx_vp_program_size_instrs. */
        u32 off = idx << 4;
        while (idx + 4u <= n_avail) {
            if (rd_le(ucode + off + 12) & 1u) { instrs += 1; ended = 1; break; }
            if (rd_le(ucode + off + 28) & 1u) { instrs += 2; ended = 1; break; }
            if (rd_le(ucode + off + 44) & 1u) { instrs += 3; ended = 1; break; }
            if (rd_le(ucode + off + 60) & 1u) { instrs += 4; ended = 1; break; }
            instrs += 4;
            idx += 4u;
            off += 64u;
        }
        while (!ended && idx < n_avail) {
            const u32 d3 = rd_le(ucode + off + 12);
            instrs++;
            idx++;
            off += 16u;
            if (d3 & 1u) {
                ended = 1;
                break;
            }
        }
    }
    if (!ended)
        return vp_analysis_fail(analysis);
    analysis->input_mask = exact ? input_mask : 0xFFFFu;
    analysis->exact = exact;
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

/* First flow-control slot lazily initialises the leader table; marking is
 * cold (branching VP programs are rare) and kept out of the unrolled scan. */
VP_COLD_NOINLINE static void vp_mark_flow_slot(u8* leader, int* has_flow,
                                               u32 slot, const u8* ip, u32 e3)
{
    if (!*has_flow) {
        memset(leader, 0, RSX_VP_MAX_INSTR + 1);
        leader[0] = 1;
        *has_flow = 1;
    }
    const u32 t = vp_branch_target(rd_le(ip), rd_le(ip + 8), e3);
    if (t < RSX_VP_MAX_INSTR) leader[t] = 1;
    leader[slot + 1] = 1;
}

static int rsx_vp_decompile_impl(
    const u8* ucode, u32 max_bytes, u32 vtex_mask, int compact_inputs,
    u32 input_mask, char* out, u32 out_size)
{
    if (!ucode || !out || out_size < 256) return vp_decompile_fail();

    /* Emit directly into the caller's buffer (no intermediate body copy). */
    Out b = { out, out_size, 0, 0 };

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
        const u32 n_scan = max_bytes >> 4;
        const u32 lim = n_scan < RSX_VP_MAX_INSTR ? n_scan : RSX_VP_MAX_INSTR;
        u32 k = 0;
#define VP_SCAN_STEP(kk) do { \
            const u8* ip = ucode + ((kk) << 4); \
            const u32 e3 = rd_le(ip + 12); \
            const u32 so = (rd_le(ip + 4) >> 27) & 0x1F; \
            if (vp_is_flow(so)) \
                vp_mark_flow_slot(leader, &has_flow, (kk), ip, e3); \
            if (e3 & 1u) goto vp_scan_done; \
        } while (0)
        while (k + 3u < lim) {
            VP_SCAN_STEP(k);
            VP_SCAN_STEP(k + 1u);
            VP_SCAN_STEP(k + 2u);
            VP_SCAN_STEP(k + 3u);
            k += 4u;
        }
        while (k < lim) {
            VP_SCAN_STEP(k);
            k++;
        }
#undef VP_SCAN_STEP
vp_scan_done: ;
    }
    int block_open = 0;

    /* ---- emit preamble directly into the output buffer ---- */
    if (!compact_inputs) {
        out_lit(&b,
            /* All 16 RSX vertex attributes arrive as float4 (the harness
             * fetches and converts them on the CPU). */
            "struct VSInput {\n"
            "    float4 a0:ATTR0;  float4 a1:ATTR1;  float4 a2:ATTR2;  float4 a3:ATTR3;\n"
            "    float4 a4:ATTR4;  float4 a5:ATTR5;  float4 a6:ATTR6;  float4 a7:ATTR7;\n"
            "    float4 a8:ATTR8;  float4 a9:ATTR9;  float4 a10:ATTR10; float4 a11:ATTR11;\n"
            "    float4 a12:ATTR12; float4 a13:ATTR13; float4 a14:ATTR14; float4 a15:ATTR15;\n"
            "};\n");
    } else {
        out_lit(&b, "struct VSInput {\n");
        if (!(input_mask & 0xFFFFu))
            out_lit(&b, "    uint vertex_id:SV_VertexID;\n");
        for (u32 attr = 0; attr < 16; attr++) {
            if (!(input_mask & (1u << attr))) continue;
            out_lit(&b, "    float4 a");
            out_u32(&b, attr);
            out_lit(&b, ":ATTR");
            out_u32(&b, attr);
            out_lit(&b, ";\n");
        }
        out_lit(&b, "};\n");
    }
    out_lit(&b,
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
        out_lit(&b, "Texture2D rsx_vtex");
        out_ch(&b, (char)('0' + vtu));
        out_lit(&b, " : register(t");
        out_u32(&b, 16u + vtu);
        out_lit(&b, ");\nSamplerState rsx_vsamp");
        out_ch(&b, (char)('0' + vtu));
        out_lit(&b, " : register(s");
        out_ch(&b, (char)('0' + vtu));
        out_lit(&b, ");\n");
    }

    out_lit(&b, "VSOutput main(VSInput input) {\n");
    if (!compact_inputs) {
        out_lit(&b,
            "    float4 v[16];\n"
            "    v[0]=input.a0;  v[1]=input.a1;  v[2]=input.a2;  v[3]=input.a3;\n"
            "    v[4]=input.a4;  v[5]=input.a5;  v[6]=input.a6;  v[7]=input.a7;\n"
            "    v[8]=input.a8;  v[9]=input.a9;  v[10]=input.a10; v[11]=input.a11;\n"
            "    v[12]=input.a12; v[13]=input.a13; v[14]=input.a14; v[15]=input.a15;\n");
    } else {
        out_lit(&b,
            "    float4 v[16];\n"
            "    [unroll] for (int _k=0;_k<16;_k++) v[_k]=float4(0,0,0,1);\n");
        for (u32 attr = 0; attr < 16; attr++) {
            if (!(input_mask & (1u << attr))) continue;
            out_lit(&b, "    v[");
            out_u32(&b, attr);
            out_lit(&b, "]=input.a");
            out_u32(&b, attr);
            out_lit(&b, ";\n");
        }
    }
    out_lit(&b,
        "    float4 r[32]; float4 o[16];\n"
        "    [unroll] for (int _i=0;_i<32;_i++) r[_i]=(float4)0;\n"
        "    [unroll] for (int _j=0;_j<16;_j++) o[_j]=float4(0,0,0,1);\n"
        "    int4 a0 = (int4)0; int4 a1 = (int4)0;\n"
        "    float4 cc[2]; cc[0] = (float4)0; cc[1] = (float4)0;\n");

    /* VP_FLOW_ITERS=<n>: cap on state-machine steps per vertex (default
     * 16384). A branch whose condition we model wrong spins to the cap on
     * EVERY vertex; on a big frame that is a GPU timeout (DEVICE_HUNG,
     * inFamous 2026-10-04). Lower it to test that theory. */
    static int s_iters = -1;
    if (has_flow) {
        if (s_iters < 0) { const char* e = getenv("VP_FLOW_ITERS");
                           const int v = e ? atoi(e) : 0;
                           s_iters = v > 0 ? v : 16384; }
        out_lit(&b, "    int _pc = 0; int _cs[8]; int _csp = 0;\n"
                    "    [loop] for (int _it = 0; _it < ");
        out_i32(&b, s_iters);
        out_lit(&b, " && _pc >= 0; _it++) {\n");
    }
    const u32 body_start = b.len;
    const u32 body_cap = 192u * 1024u;

    u32 off = 0; int instrs = 0;
    while (off + 16 <= max_bytes) {
        const vp_words16 iw = vp_read_words16_fast(ucode + off);
        u32 d0 = iw.d0, d1 = iw.d1, d2 = iw.d2, d3 = iw.d3;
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

        char A[40], B[40], C[40];
        u32 Alen = 0, Blen = 0, Clen = 0;

        const u32 vm = (d3 >> 13) & 0xFu;
        const u32 sm = (d3 >> 17) & 0xFu;

        /* Condition codes (D0: CC swizzle [2:9], cond [10:12], test [13],
         * update-enable [14] and [29], CC register select [25]). They were
         * not modeled: every predicated write ran unconditionally and every
         * CC-only write was dropped. Tornado Outbreak's UI shader replaces
         * the vertex colour with a material constant under a CC test, so its
         * text took that constant's alpha of 0 and the alpha test discarded
         * every glyph. */
        CondCtx cc;
        cc.test = cond_test && cond != 7;
        cc.cond = cond;
        cc.sel = (d0 >> 25) & 1;
        if (cc.test && cond != 0) {
            cc.swz[0] = SWZ[(d0 >> 8) & 3]; cc.swz[1] = SWZ[(d0 >> 6) & 3];
            cc.swz[2] = SWZ[(d0 >> 4) & 3]; cc.swz[3] = SWZ[(d0 >> 2) & 3];
        }
        const int cc_update = ((d0 >> 14) & 1) && ((d0 >> 29) & 1);

        /* ---- vector ALU ---- */
        /* Bitmasks of vector opcodes whose emitted expression consumes SRC0 /
         * SRC1 (constant-result and unhandled opcodes skip formatting them). */
        static const u32 VP_VEC_USE_A = 0x025DFFFEu;
        static const u32 VP_VEC_USE_B = 0x001D1FF4u;
        if (vm && vec_op != 0x00) {
            if (VP_VEC_USE_A & (1u << vec_op))
                Alen = fmt_src_fast(src0, a0, input_src, const_src, index_const, addr_sel, addr_swz, A);
            if (VP_VEC_USE_B & (1u << vec_op))
                Blen = fmt_src_fast(src1, a1, input_src, const_src, index_const, addr_sel, addr_swz, B);
            if (vec_op == 0x03 || vec_op == 0x04)
                Clen = fmt_src_fast(src2, a2, input_src, const_src, index_const, addr_sel, addr_swz, C);

            int handled = 1;
            switch (vec_op) {
            case 0x01: case 0x0E: case 0x0F: case 0x16: {
                static const vp_str pre[4] = {
                    VP_STR("    { float4 _v = (float4)("),
                    VP_STR("    { float4 _v = (float4)(frac("),
                    VP_STR("    { float4 _v = (float4)(floor("),
                    VP_STR("    { float4 _v = (float4)(sign(")
                };
                static const u8 slot[32] = {
                    [0x01]=0, [0x0E]=1, [0x0F]=2, [0x16]=3
                };
                const u32 k = slot[vec_op];
                out_frag(&b, pre[k].s, pre[k].n);
                out_expr(&b, A, Alen);
                if (k) out_ch(&b, ')');
                break;
            }
            case 0x02: case 0x05: case 0x07: case 0x09: case 0x0A:
            case 0x0B: case 0x0C: case 0x10: case 0x12: case 0x13: case 0x14: {
                static const vp_str pre[11] = {
                    VP_STR("    { float4 _v = (float4)(vp_mul(("),
                    VP_STR("    { float4 _v = (float4)(vp_dot3(("),
                    VP_STR("    { float4 _v = (float4)(vp_dot4(("),
                    VP_STR("    { float4 _v = (float4)(min(("),
                    VP_STR("    { float4 _v = (float4)(max(("),
                    VP_STR("    { float4 _v = (float4)((float4)(("),
                    VP_STR("    { float4 _v = (float4)((float4)(("),
                    VP_STR("    { float4 _v = (float4)((float4)(("),
                    VP_STR("    { float4 _v = (float4)((float4)(("),
                    VP_STR("    { float4 _v = (float4)((float4)(("),
                    VP_STR("    { float4 _v = (float4)((float4)((")
                };
                static const vp_str mid[11] = {
                    VP_STR("),("), VP_STR("),("), VP_STR("),("),
                    VP_STR("),("), VP_STR("),("),
                    VP_STR(")<("), VP_STR(")>=("), VP_STR(")==("),
                    VP_STR(")>("), VP_STR(")<=("), VP_STR(")!=(")
                };
                static const u8 slot[32] = {
                    [0x02]=0, [0x05]=1, [0x07]=2, [0x09]=3, [0x0A]=4,
                    [0x0B]=5, [0x0C]=6, [0x10]=7, [0x12]=8, [0x13]=9, [0x14]=10
                };
                const u32 k = slot[vec_op];
                out_frag(&b, pre[k].s, pre[k].n);
                out_expr(&b, A, Alen);
                out_frag(&b, mid[k].s, mid[k].n);
                out_expr(&b, B, Blen); out_lit(&b, "))");
                break;
            }
            case 0x03:
                out_lit(&b, "    { float4 _v = (float4)((");
                out_expr(&b, A, Alen); out_lit(&b, ")+("); out_expr(&b, C, Clen); out_ch(&b, ')');
                break;
            case 0x04:
                out_lit(&b, "    { float4 _v = (float4)(vp_mul((");
                out_expr(&b, A, Alen); out_lit(&b, "),("); out_expr(&b, B, Blen);
                out_lit(&b, "))+("); out_expr(&b, C, Clen); out_ch(&b, ')');
                break;
            case 0x06:
                out_lit(&b, "    { float4 _v = (float4)((vp_dot3((");
                out_expr(&b, A, Alen); out_lit(&b, "),("); out_expr(&b, B, Blen);
                out_lit(&b, "))+("); out_expr(&b, B, Blen); out_lit(&b, ").w)");
                break;
            case 0x08:
                out_lit(&b, "    { float4 _v = (float4)(float4(1,(");
                out_expr(&b, A, Alen); out_lit(&b, ").y*("); out_expr(&b, B, Blen);
                out_lit(&b, ").y,("); out_expr(&b, A, Alen); out_lit(&b, ").z,(");
                out_expr(&b, B, Blen); out_lit(&b, ").w)");
                break;
            case 0x11:
                out_lit(&b, "    { float4 _v = (float4)((float4)0");
                break;
            case 0x15:
                out_lit(&b, "    { float4 _v = (float4)(float4(1,1,1,1)");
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
                    out_expr(&b, A, Alen);
                    out_lit(&b, ").xy, 0.0)");
                } else {
                    out_lit(&b, "float4(0,0,0,0)");
                }
                break;
            }
            case 0x0D: /* ARL: address register load, rounds down */
                {
                const char* am = VP_MASK_STR[vm];
                const u32 amlen = VP_MASK_LEN[vm];
                out_lit(&b, "    { int4 _a = (int4)floor(");
                out_expr(&b, A, Alen);
                out_lit(&b, "); a");
                out_ch(&b, (char)('0' + (addr_sel & 1u)));
                out_ch(&b, '.');
                out_frag(&b, am, amlen);
                out_lit(&b, " = _a.");
                out_frag(&b, am, amlen);
                out_lit(&b, "; }\n");
                }
                handled = 0;
                break;
            default:
                out_lit(&b, "    /* TODO: unhandled VP vec op */\n");
                handled = 0;
                break;
            }

            if (handled) {
                vp_close_alu(&b, saturate);
                const char* vmask_str = VP_MASK_STR[vm];
                const u32 vmask_len = VP_MASK_LEN[vm];
                const u32 dst_out = (d3 >> 2) & 0x1F;
                const u32 dst_tmp = (d0 >> 15) & 0x3F;
                if (((d0 >> 30) & 1) && dst_out != 0x1F)
                    emit_store_cc_fast(&b, "o", 1u, dst_out & 15u, vmask_str, vmask_len, &cc);
                if (dst_tmp != 0x3F)
                    emit_store_cc_fast(&b, "r", 1u, dst_tmp & 31u, vmask_str, vmask_len, &cc);
                if (cc_update)
                    emit_store_cc_fast(&b, "cc", 2u, cc.sel, vmask_str, vmask_len, &cc);
                out_lit(&b, "    }\n");
            }
        }

        /* Flow control has no write mask, so the ALU path below skips it
         * silently. Mark it, with the decoded target, so a dump shows where a
         * program branches. */
        int flow_sca = 0;
        if (VP_UNLIKELY(vp_is_flow(sca_op))) {
            flow_sca = 1;
            vp_emit_flow_comment(&b, d0, d2, d3, sca_op, cond, cond_test, instrs);
        }
        /* ---- scalar ALU (reads SRC2) ---- */
        if (sm && sca_op != 0x00) {
            if (!Clen)
                Clen = fmt_src_fast(src2, a2, input_src, const_src, index_const, addr_sel, addr_swz, C);
            int sca_handled = 1;
            switch (sca_op) {
            case 0x01: case 0x02: case 0x03: case 0x04: case 0x05:
            case 0x06: case 0x0D: case 0x0E: case 0x0F: case 0x10: {
                static const vp_str pre[8] = {
                    VP_STR("    { float4 _v = (float4)("),
                    VP_STR("    { float4 _v = (float4)((1.0/("),
                    VP_STR("    { float4 _v = (float4)(clamp(1.0/("),
                    VP_STR("    { float4 _v = (float4)(rsqrt(max(abs(("),
                    VP_STR("    { float4 _v = (float4)(exp2(("),
                    VP_STR("    { float4 _v = (float4)(log2(max(abs(("),
                    VP_STR("    { float4 _v = (float4)(sin(("),
                    VP_STR("    { float4 _v = (float4)(cos((")
                };
                static const vp_str suf[8] = {
                    VP_STR(""), VP_STR(").x)"),
                    VP_STR(").x, 5.42101e-20, 1.884467e19)"),
                    VP_STR(").x), 1e-10))"), VP_STR(").x)"),
                    VP_STR(").x), 1e-10))"), VP_STR(").x)"), VP_STR(").x)")
                };
                static const u8 slot[32] = {
                    [0x01]=0, [0x02]=1, [0x03]=2, [0x04]=3, [0x05]=4,
                    [0x06]=5, [0x0D]=5, [0x0E]=4, [0x0F]=6, [0x10]=7
                };
                const u32 k = slot[sca_op];
                out_frag(&b, pre[k].s, pre[k].n);
                out_expr(&b, C, Clen);
                if (suf[k].n) out_frag(&b, suf[k].s, suf[k].n);
                break;
            }
            case 0x07: /* LIT: (1, max(s.x,0), s.x>0 ? 2^(s.w*log2(max(s.y,eps))) : 0, 1) */
                out_lit(&b, "    { float4 _v = (float4)(float4(1.0, max((");
                out_expr(&b, C, Clen); out_lit(&b, ").x, 0.0), ((");
                out_expr(&b, C, Clen); out_lit(&b, ").x > 0.0) ? exp2(clamp((");
                out_expr(&b, C, Clen); out_lit(&b, ").w, -127.996, 127.996) * log2(max((");
                out_expr(&b, C, Clen); out_lit(&b, ").y, 1e-10))) : 0.0, 1.0)");
                break;
            default:
                out_lit(&b, "    /* TODO: VP flow-control op skipped */\n");
                sca_handled = 0;
                break;
            }
            if (sca_handled) {
                vp_close_alu(&b, saturate);
                /* SCA writes the output register when the VEC unit does not
                 * own it; otherwise it targets its own temp. */
                const char* smask_str = VP_MASK_STR[sm];
                const u32 smask_len = VP_MASK_LEN[sm];
                const u32 dst_out = (d3 >> 2) & 0x1F;
                const u32 sca_dst_tmp = (d3 >> 7) & 0x3F;
                if (!((d0 >> 30) & 1) && dst_out != 0x1F)
                    emit_store_cc_fast(&b, "o", 1u, dst_out & 15u, smask_str, smask_len, &cc);
                if (sca_dst_tmp != 0x3F)
                    emit_store_cc_fast(&b, "r", 1u, sca_dst_tmp & 31u, smask_str, smask_len, &cc);
                out_lit(&b, "    }\n");
            }
        }

        if (has_flow && flow_sca) {
            vp_emit_flow_term(&b, d0, d2, d3, sca_op, cond, instrs);
            out_lit(&b, "    }\n");
            block_open = 0;
        }
        if (d3 & 1u) break; /* end */
    }
    if (block_open) out_lit(&b, "        _pc = -1;\n    }\n");

    if (has_flow) vp_log_flow_program(instrs, s_iters);
    if (b.overflow) return vp_decompile_fail();
    if (b.len - body_start >= body_cap) return vp_decompile_fail();
    if (has_flow) out_lit(&b, "    }\n");

    /* Output register map (see header comment): o0 = HPOS through the RSX
     * viewport transform, o1/o2 = colors, o5.x = fog, o7..o14 = TEX0..7. */
    out_lit(&b,
        "    VSOutput Out;\n"
        "    float4 _p = o[0];\n"
        "    Out.pos = float4(_p.xyz * vp_posscale.xyz + _p.w * vp_posoffset.xyz, _p.w);\n"
        "    Out.col0 = o[1]; Out.col1 = o[2]; Out.fog = o[5].xxxx;\n"
        "    Out.t0=o[7];  Out.t1=o[8];  Out.t2=o[9];  Out.t3=o[10];\n"
        "    Out.t4=o[11]; Out.t5=o[12]; Out.t6=o[13]; Out.t7=o[14];\n"
        "    return Out;\n"
        "}\n");

    if (b.overflow) return vp_decompile_fail();
    out[b.len] = '\0';
    return instrs;
}
