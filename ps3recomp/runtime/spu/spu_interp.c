/* spu_interp.c — SPU interpreter core. See spu_interp.h.
 *
 * Decode tables are generated from the validated Python decoder
 * (tools/gen_spu_interp.py -> spu_interp_tables.inc); execute calls the SAME
 * spu_<mnemonic> helpers the lifter emits, so interpreted and lifted code are
 * bit-identical. Uncommon opcodes trap loudly (never silently wrong).
 */
#include "../../libs/video/rsx_getenv_cache.h"   /* cached getenv(): SPU hot paths called getenv per PM run (2026-10-04) */
#if defined(__SSE2__) || defined(_M_X64)
#include <xmmintrin.h>
#include <emmintrin.h>
#endif
#include "spu_interp.h"
#include "spu_helpers.h"
/* v98f: the whole-register SSE/AVX2 forms of the integer helpers (v95, tested bit-identical to
 * spu_helpers.h by tests/test_spu_helpers_vec.c). The LS accessors stay the spu_context.h ones
 * (they keep the SPU_LS_WATCH / LOWREAD / SMC_WATCH probes). SPU_INTERP_NO_VEC builds without. */
#if !defined(SPU_INTERP_NO_VEC)
#include "spu_helpers_vec.h"
#undef spu_ls_read128
#undef spu_ls_write128
#endif
#include <stdio.h>
#include <stdlib.h>

/* Channel ABI (runtime/spu/spu_channels.c); the lifter emits these same protos
 * into each generated spu_recomp.h — declared here to stay header-independent. */
u128 spu_rdch(spu_context* ctx, uint32_t channel);
void spu_wrch(spu_context* ctx, uint32_t channel, u128 value);
uint32_t spu_rchcnt(spu_context* ctx, uint32_t channel);

#include "spu_interp_tables.inc"   /* spu_op enum, spu_op_name[], spu_dec_* */
#include "spu_laneprof.h"   /* v96a */

/* Work descriptor for the next SYS_SPU_THREAD_STOP_RECEIVE_EVENT service, set
 * by the event-port send that wakes a sim SPU. Dispatch is synchronous on the
 * sending PPU host thread. The raw SPU also has an asynchronous startup
 * instance, so a process-global slot races and can be consumed by the wrong
 * instance. Keep the handoff on the dispatching host thread instead. */
#if defined(_MSC_VER)
#  define SPU_INTERP_TLS __declspec(thread)
#else
#  define SPU_INTERP_TLS __thread
#endif
/* v52: approximate SPU extended-range floats (spu_helpers.h spu_xfv). SPU_XFLOAT=0 = off. */
int g_spu_xfloat = 1;
/* v131: spu_helpers.h spu__xfq clamp limits (SSE4.1 path); must follow g_spu_xfloat. */
uint32_t g_spu_xflim[8] = { 0xFF7FFFFFu, 0xFF7FFFFFu, 0xFF7FFFFFu, 0xFF7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu };
#if defined(__GNUC__) || defined(__clang__)
__attribute__((constructor)) static void spu_xfloat_env(void)
{
    const char* e = getenv("SPU_XFLOAT");
    if (e && *e == '0') { g_spu_xfloat = 0; for (int i = 0; i < 4; i++) { g_spu_xflim[i] = 0xFFFFFFFFu; g_spu_xflim[4 + i] = 0x7FFFFFFFu; } }
    fprintf(stderr, "[SPU] v52 approximate xfloat (exponent-255 operands = +-FLT_MAX) %s (SPU_XFLOAT)\n", g_spu_xfloat ? "ON" : "OFF");
}
#endif
static SPU_INTERP_TLS uint32_t s_spu_pending_evt[3];
static SPU_INTERP_TLS int      s_spu_pending_evt_valid;

void spu_interp_set_pending_event(uint32_t data1, uint32_t data2, uint32_t data3)
{
    s_spu_pending_evt[0] = data1;
    s_spu_pending_evt[1] = data2;
    s_spu_pending_evt[2] = data3;
    s_spu_pending_evt_valid = 1;
}

void spu_interp_clear_pending_event(void)
{
    s_spu_pending_evt_valid = 0;
}

/* ---- decode: 32-bit insn -> fields (mirrors spu_disasm.spu_decode order) ---- */
/* Packed decode (12 bytes): mutually exclusive imm/tgt share one slot.
 * Channel ops use the same 7-bit field as `ra` (bits 7..13 of the insn). */
typedef struct {
    uint8_t  op;
    uint8_t  rt, ra, rb, rc;
    uint8_t  pad[3];
    union {
        int32_t  imm; /* sign/zero-extended immediate or shift, per format */
        uint32_t tgt; /* absolute LS branch target (br-family) */
    } u;
} spu_ins;
typedef char spu_ins_is_12[sizeof(spu_ins) == 12 ? 1 : -1];

static int32_t sx(uint32_t v, int bits) {
    uint32_t m = 1u << (bits - 1);
    return (int32_t)((v ^ m) - m);
}

static inline __attribute__((always_inline)) uint32_t spu_bswap32(uint32_t v) {
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_bswap32(v);
#elif defined(_MSC_VER)
    return _byteswap_ulong(v);
#else
    return ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
           ((v & 0x00FF0000u) >> 8)  | ((v & 0xFF000000u) >> 24);
#endif
}

/* Decode-cache entries store the raw host-order instruction word (same bytes as
 * LS) so a cache hit compares directly against the fetched word without a
 * byteswap; only a refill/cold execute needs the big-endian value. */
static inline __attribute__((always_inline)) uint32_t spu_fetch_raw32(const uint8_t* ls, uint32_t pc) {
    uint32_t insn;
    memcpy(&insn, ls + (pc & SPU_LS_MASK), 4);
    return insn;
}
static inline __attribute__((always_inline)) uint32_t spu_fetch_be32(const uint8_t* ls, uint32_t pc) {
    return spu_bswap32(spu_fetch_raw32(ls, pc));
}

static void spu_decode1(uint32_t insn, uint32_t pc, spu_ins* d) {
    d->rt = insn & 0x7F; d->ra = (insn >> 7) & 0x7F;
    d->rb = (insn >> 14) & 0x7F; d->rc = (insn >> 21) & 0x7F;
    d->u.tgt = 0;
    spu_op op;

    /* RRR (4) */
    if ((op = spu_dec_rrr((insn >> 28) & 0xF)) != SPU_word) { d->op = (uint8_t)op; return; }
    /* RI18 (7) */
    if ((op = spu_dec_ri18((insn >> 25) & 0x7F)) != SPU_word) {
        d->op = (uint8_t)op;
        uint32_t i18 = (insn >> 7) & 0x3FFFF;
        d->u.imm = (op == SPU_ila) ? (int32_t)i18 : (int32_t)(i18 & 0xFFFF);
        return;
    }
    /* RI16 (9) — before RI10 (shared top-8-bit opcodes) */
    if ((op = spu_dec_ri16((insn >> 23) & 0x1FF)) != SPU_word) {
        d->op = (uint8_t)op;
        int32_t i16 = sx((insn >> 7) & 0xFFFF, 16);
        switch (op) {
        case SPU_lqa: case SPU_stqa: d->u.tgt = ((uint32_t)(i16 & 0xFFFF) << 2) & 0x3FFF0; break;
        case SPU_lqr: case SPU_stqr: d->u.tgt = ((uint32_t)(i16 * 4) + pc) & 0x3FFF0; break;
        case SPU_br: case SPU_brsl: case SPU_brz: case SPU_brnz:
        case SPU_brhz: case SPU_brhnz: d->u.tgt = ((uint32_t)(i16 * 4) + pc) & 0x3FFFF; break;
        case SPU_bra: case SPU_brasl: d->u.tgt = ((uint32_t)(i16 * 4)) & 0x3FFFF; break;
        case SPU_il: d->u.imm = i16; break;
        default: d->u.imm = (int32_t)(i16 & 0xFFFF); break; /* ilh/ilhu/iohl */
        }
        return;
    }
    /* channel ops (op11) — before RI10 (wrch/shli op8 clash) */
    uint32_t op11 = (insn >> 21) & 0x7FF;
    if (op11 == 0x00D) { d->op = (uint8_t)SPU_rdch;   return; }
    if (op11 == 0x10D) { d->op = (uint8_t)SPU_wrch;   return; }
    if (op11 == 0x00F) { d->op = (uint8_t)SPU_rchcnt; return; }
    /* RI10 (8) */
    if ((op = spu_dec_ri10((insn >> 24) & 0xFF)) != SPU_word) {
        d->op = (uint8_t)op;
        int32_t i10 = sx((insn >> 14) & 0x3FF, 10);
        d->u.imm = (op == SPU_lqd || op == SPU_stqd) ? (i10 << 4) : i10;
        return;
    }
    /* RI8 (10) float<->int conversions */
    if ((op = spu_dec_ri8((insn >> 22) & 0x3FF)) != SPU_word) { d->op = (uint8_t)op; d->u.imm = (insn >> 14) & 0xFF; return; }
    /* RR (11) */
    if ((op = spu_dec_rr(op11)) != SPU_word) {
        d->op = (uint8_t)op;
        if (op == SPU_stop) d->u.imm = insn & 0x3FFF;
        return;
    }
    /* RI7 (11) rotate/shift/gen-control immediates */
    if ((op = spu_dec_ri7(op11)) != SPU_word) {
        d->op = (uint8_t)op;
        d->u.imm = spu_ri7_unsigned(op) ? d->rb : sx(d->rb, 7);
        return;
    }
    /* LSX (redundant with RR's lqx/stqx, kept for order-parity) */
    if ((op = spu_dec_lsx(op11)) != SPU_word) { d->op = (uint8_t)op; return; }
    d->op = (uint8_t)SPU_word;
}

/* spu_lifted_lookup() is defined by spu_fn_registry.c (the single owner of the
 * lifted-function table + eviction). Declared in spu_interp.h. */

/* ---- execute one instruction; returns 1 if the SPU stopped ---- */
#define A   (ctx->gpr[d.ra])
#define B   (ctx->gpr[d.rb])
#define T   (ctx->gpr[d.rt])          /* also the 3rd source in RRR */
#define DST (ctx->gpr[d.rt])          /* default destination */
#define DSTC (ctx->gpr[d.rc])         /* RRR destination */
#define I   (d.u.imm)
#define TGT (d.u.tgt)
#define PREF(r) ((r)._u32[0])

/* v98f / Wave 45A: compact 16-byte per-thread decode cache (2048 entries = 32 KiB,
 * fits inside Zen 2's 32 KiB L1d; was 4096 * 32B = 128 KiB). Keyed by (pc, insn);
 * registry generation invalidates the thread-local cache via t_spu_dc_gen. */
#define SPU_DC_SHIFT 11
#define SPU_DC_N (1u << SPU_DC_SHIFT)
#define SPU_DC_VALID 0x8000u
/* Tag layout: bits 0..10 = pc >> (SPU_DC_SHIFT-2) (bits 9..12 are slot-fixed,
 * bits 13..17 distinguish aliases), bits 12..14 = SPU_DCF_* slow flags, bit 15
 * = valid. The hot fetch compares the whole tag (plus the instruction word)
 * against `(pc >> 9) | VALID` with one combined mismatch test: any flag bit
 * also reads as mismatch and is dispatched by the shared cold resolver. */
#define SPU_DC_FLAG_SHIFT 12u
#define SPU_DC_FLAG_MASK (7u << SPU_DC_FLAG_SHIFT)
#define SPU_DC_TAG(pc) ((uint32_t)(((pc) >> (SPU_DC_SHIFT - 2u)) | SPU_DC_VALID))
#define SPU_DC_TOK(pc) SPU_DC_TAG(pc)
typedef struct {
    uint32_t insn;
    union { int32_t imm; uint32_t tgt; } u;
    uint16_t tag_flags; /* bits 0..10: pc>>9, bits 12..14: SPU_DCF_*, bit 15: valid */
    uint8_t  op;
    uint8_t  rt, ra, rb, rc; /* register index * 2: lets x86 address gpr[reg] as [base + idx*8] */
    uint8_t  pad;
} spu_dc_ent;
typedef char spu_dc_ent_is_16[sizeof(spu_dc_ent) == 16 ? 1 : -1];
/* Extract the slow-path flags only on the cold path. */
#define SPU_DC_SLOW_FLAGS(ce) (((uint32_t)(*(const volatile uint16_t*)&(ce)->tag_flags) >> SPU_DC_FLAG_SHIFT) & 7u)
/* Byte offset of the direct-mapped entry: ((pc >> 2) & (SPU_DC_N-1)) * 16,
 * expressed as one mask + scaled index so x86 emits [base + idx*4]. */
#define SPU_DC_PTR(base, pc) ((spu_dc_ent*)((char*)(base) + (((pc) & ((SPU_DC_N - 1u) << 2)) << 2)))
typedef char spu_op_fits_u8[SPU_OP_COUNT <= 255 ? 1 : -1];
/* Synthetic decode-cache dispatch op for shufb with ra == rb (single-source
 * shuffle): predecoded once at refill so the fast loop dispatches straight to the
 * cheaper one-source pshufb sequence without a per-execution source compare. */
#if (defined(__GNUC__) || defined(__clang__)) && !defined(SPU_INTERP_NO_CGOTO) && \
    (SPU__SIMD || SPU__NEON || SPU__SSE2)
#define SPU_DC_SHUFB_SAME 1
#define SPU_DC_OP_SHUFB_SAME ((uint8_t)SPU_OP_COUNT)
#else
#define SPU_DC_SHUFB_SAME 0
#endif
/* Fast-loop quadword byte-shift immediate pre-masking: refill stores the already
 * masked table index in ce->u.imm so the hot op does not re-mask / negate it. */
#if (defined(__GNUC__) || defined(__clang__)) && !defined(SPU_INTERP_NO_CGOTO) && \
    !defined(SPU_INTERP_NO_VEC) && \
    (SPU__SIMD || SPU__NEON || SPU__SSE2)
#define SPU_DC_ROT_FAST 1
#else
#define SPU_DC_ROT_FAST 0
#endif
static SPU_INTERP_TLS spu_dc_ent t_spu_dc[SPU_DC_N] __attribute__((aligned(16)));
static SPU_INTERP_TLS uint32_t   t_spu_dc_gen;
/* v98f differential test (SPU_INTERP_DIFF): dry runs stop BEFORE any instruction with an effect
 * outside gpr/LS (channel ops, stop, iret, interrupt branches, conditional halts). */
static SPU_INTERP_TLS int t_spu_dry, t_spu_dry_abort;
#define SPU_DRY_GUARD() do { if (__builtin_expect(t_spu_dry, 0)) { t_spu_dry_abort = 1; ctx->pc = pc; ctx->stop_code = 0; ctx->status = SPU_STATUS_STOPPED_BY_HALT; return 1; } } while (0)

/* v98f stage 2: execute one already-decoded instruction (shared by both loops). */
static inline __attribute__((always_inline)) int spu_step_impl(spu_context* ctx, const uint32_t pc, const uint32_t insn, const spu_ins d, const int cached) {
    uint32_t next = pc + 4;

    switch (d.op) {
    /* immediates / loads */
    case SPU_il: DST = spu_splat_u32((uint32_t)(int32_t)I); break;
    /* ilh replicates the 16-bit immediate into all EIGHT halfwords. It used to
     * share il's word splat (0x0000XXXX), zeroing every odd halfword lane of
     * the constant -- the interpreted Bink decoder (inFamous) then left every
     * other 32-px column band of its frames unwritten. 2026-10-03. */
    case SPU_ilh: DST = spu_ilh((uint16_t)I); break;
    case SPU_ilhu: DST = spu_splat_u32((uint32_t)I << 16); break;
    case SPU_ila:  DST = spu_splat_u32((uint32_t)I & 0x3FFFF); break;
    case SPU_iohl: DST = spu_ori(DST, (int32_t)((uint32_t)I & 0xFFFF)); break;
    case SPU_fsmbi: DST = spu_fsmbi(I); break;
    case SPU_lqd: case SPU_lqx: case SPU_lqa: case SPU_lqr: {
        uint32_t a = (d.op==SPU_lqd) ? PREF(A)+ (uint32_t)I
                   : (d.op==SPU_lqx) ? PREF(A)+PREF(B) : TGT;
        DST = spu_ls_read128(ctx, a); break; }
    case SPU_stqd: case SPU_stqx: case SPU_stqa: case SPU_stqr: {
        uint32_t a = (d.op==SPU_stqd) ? PREF(A)+ (uint32_t)I
                   : (d.op==SPU_stqx) ? PREF(A)+PREF(B) : TGT;
        spu_ls_write128(ctx, a, DST); break; }
    /* integer arithmetic */
    case SPU_a:  DST = spu_a(A,B); break;
    case SPU_ai: DST = spu_ai(A,I); break;
    case SPU_sf: DST = spu_sf(A,B); break;
    case SPU_sfi:DST = spu_sfi(A,I); break;
    case SPU_ah: DST = spu_ah(A,B); break;
    case SPU_ahi:DST = spu_ahi(A,I); break;
    case SPU_sfh:DST = spu_sfh(A,B); break;
    case SPU_sfhi:DST = spu_sfhi(A,I); break;
    case SPU_addx: DST = spu_addx(A,B,DST); break;
    case SPU_sfx:  DST = spu_sfx(A,B,DST); break;
    case SPU_cg:   DST = spu_cg(A,B); break;
    case SPU_cgx:  DST = spu_cgx(A,B,DST); break;
    case SPU_mpyi: DST = spu_mpyi(A,I); break;
    /* logical */
    case SPU_and: DST = spu_and(A,B); break;
    case SPU_or:  DST = spu_or(A,B); break;
    case SPU_xor: DST = spu_xor(A,B); break;
    case SPU_nand:DST = spu_nand(A,B); break;
    case SPU_nor: DST = spu_nor(A,B); break;
    case SPU_andc:DST = spu_andc(A,B); break;
    case SPU_orc: DST = spu_orc(A,B); break;
    case SPU_eqv: DST = spu_eqv(A,B); break;
    case SPU_andi:DST = spu_andi(A,I); break;
    case SPU_ori: DST = spu_ori(A,I); break;
    case SPU_xori:DST = spu_xori(A,I); break;
    case SPU_andbi:DST = spu_andbi(A,I); break;
    case SPU_andhi:DST = spu_andhi(A,I); break;
    case SPU_orhi: DST = spu_orhi(A,I); break;
    case SPU_orbi: DST = spu_orbi(A,I); break;
    case SPU_xorhi:DST = spu_xorhi(A,I); break;
    case SPU_xorbi:DST = spu_xorbi(A,I); break;
    case SPU_orx:  DST = spu_orx(A); break;
    /* compares */
    case SPU_ceq: DST = spu_ceq(A,B); break;
    case SPU_ceqh:DST = spu_ceqh(A,B); break;
    case SPU_ceqb:DST = spu_ceqb(A,B); break;
    case SPU_ceqi:DST = spu_ceqi(A,I); break;
    case SPU_cgt: DST = spu_cgt(A,B); break;
    case SPU_cgth:DST = spu_cgth(A,B); break;
    case SPU_cgtb:DST = spu_cgtb(A,B); break;
    case SPU_cgti:DST = spu_cgti(A,I); break;
    case SPU_clgt: DST = spu_clgt(A,B); break;
    case SPU_clgth:DST = spu_clgth(A,B); break;
    case SPU_clgtb:DST = spu_clgtb(A,B); break;
    case SPU_clgti:DST = spu_clgti(A,I); break;
    /* shifts / rotates */
    case SPU_shl:  DST = spu_shl(A,B); break;
    case SPU_shli: DST = spu_shli(A,I); break;
    case SPU_shlh: DST = spu_shlh(A,B); break;
    case SPU_shlhi:DST = spu_shlhi(A,I); break;
    case SPU_rot:  DST = spu_rot(A,B); break;
    case SPU_roti: DST = spu_roti(A,I); break;
    case SPU_rotm: DST = spu_rotm(A,B); break;
    case SPU_rotmi:DST = spu_rotmi(A,I); break;
    case SPU_rotma:DST = spu_rotma(A,B); break;
    case SPU_rotmai:DST = spu_rotmai(A,I); break;
    case SPU_roth: DST = spu_roth(A,B); break;
    case SPU_rothi:DST = spu_rothi(A,I); break;
    case SPU_shlqbi: DST = spu_shlqbi(A,B); break;
    case SPU_shlqbii:DST = spu_shlqbii(A,I); break;
    case SPU_shlqby: DST = spu_shlqby(A,B); break;
    case SPU_shlqbyi:DST = spu_shlqbyi(A,I); break;
    case SPU_rotqbi: DST = spu_rotqbi(A,B); break;
    case SPU_rotqbii:DST = spu_rotqbii(A,I); break;
    case SPU_rotqby: DST = spu_rotqby(A,B); break;
    case SPU_rotqbyi:DST = spu_rotqbyi(A,I); break;
    case SPU_rotqmby: DST = spu_rotqmby(A,B); break;
    case SPU_rotqmbyi:DST = spu_rotqmbyi(A,I); break;
    /* select / shuffle / masks / bitcount (RRR: dest=rc, srcs=ra,rb,rt) */
    case SPU_selb:  DSTC = spu_selb(A,B,T); break;
    case SPU_shufb: DSTC = spu_shufb(A,B,T); break;
    case SPU_fsm:  DST = spu_fsm(A); break;
    case SPU_fsmb: DST = spu_fsmb(A); break;
    case SPU_fsmh: DST = spu_fsmh(A); break;
    case SPU_gb:   DST = spu_gb(A); break;
    case SPU_gbb:  DST = spu_gbb(A); break;
    case SPU_gbh:  DST = spu_gbh(A); break;
    case SPU_clz:  DST = spu_clz(A); break;
    case SPU_cntb: DST = spu_cntb(A); break;
    /* gen-controls for insertion */
    case SPU_cbd: DST = spu_cbd(A,I); break;
    case SPU_chd: DST = spu_chd(A,I); break;
    case SPU_cwd: DST = spu_cwd(A,I); break;
    case SPU_cdd: DST = spu_cdd(A,I); break;
    case SPU_cbx: DST = spu_cbx(A,B); break;
    case SPU_chx: DST = spu_chx(A,B); break;
    case SPU_cwx: DST = spu_cwx(A,B); break;
    case SPU_cdx: DST = spu_cdx(A,B); break;
    /* multiply */
    case SPU_mpy:  DST = spu_mpy(A,B); break;
    case SPU_mpyu: DST = spu_mpyu(A,B); break;
    case SPU_mpyui:DST = spu_mpyui(A,I); break;
    case SPU_mpyh: DST = spu_mpyh(A,B); break;
    case SPU_mpya: DSTC = spu_mpya(A,B,T); break;
    /* sign-extend */
    case SPU_xsbh: DST = spu_xsbh(A); break;
    case SPU_xshw: DST = spu_xshw(A); break;
    case SPU_xswd: DST = spu_xswd(A); break;
    /* float */
    case SPU_fa: DST = spu_fa(A,B); break;
    case SPU_fs: DST = spu_fs(A,B); break;
    case SPU_fm: DST = spu_fm(A,B); break;
    case SPU_fcgt: DST = spu_fcgt(A,B); break;
    case SPU_fceq: DST = spu_fceq(A,B); break;
    case SPU_cflts: DST = spu_cflts(A,I); break;
    case SPU_cfltu: DST = spu_cfltu(A,I); break;
    case SPU_csflt: DST = spu_csflt(A,I); break;
    case SPU_cuflt: DST = spu_cuflt(A,I); break;
    case SPU_frest:  DST = spu_frest(A); break;
    case SPU_frsqest:DST = spu_frsqest(A); break;
    case SPU_fi:     DST = spu_fi(A,B); break;
    case SPU_fcmgt:  DST = spu_fcmgt(A,B); break;
    case SPU_fcmeq:  DST = spu_fcmeq(A,B); break;
    /* Double precision. SPU DP rounds to nearest and keeps denormals, while the
     * SPU run sets MXCSR to truncate + FTZ/DAZ for single precision -- switch for
     * the op. (Was unimplemented: a WWS job hit `dfs` at LS 0x816C and trapped.) */
#if SPU__SSE2
#define SPU_DP(expr) do { unsigned _c = _mm_getcsr(); _mm_setcsr(_c & ~0xE040u); DST = (expr); _mm_setcsr(_c); } while (0)
#else
#define SPU_DP(expr) do { DST = (expr); } while (0)
#endif
    case SPU_dfa:   SPU_DP(spu_dfa(A,B)); break;
    case SPU_dfs:   SPU_DP(spu_dfs(A,B)); break;
    case SPU_dfm:   SPU_DP(spu_dfm(A,B)); break;
    case SPU_dfma:  SPU_DP(spu_dfma(A,B,DST)); break;
    case SPU_dfms:  SPU_DP(spu_dfms(A,B,DST)); break;
    case SPU_dfnms: SPU_DP(spu_dfnms(A,B,DST)); break;
    case SPU_dfnma: SPU_DP(spu_dfnma(A,B,DST)); break;
    case SPU_dfceq: DST = spu_dfceq(A,B); break;
    case SPU_dfcmeq:DST = spu_dfcmeq(A,B); break;
    case SPU_dfcgt: DST = spu_dfcgt(A,B); break;
    case SPU_dfcmgt:DST = spu_dfcmgt(A,B); break;
    case SPU_dftsv: DST = spu_dftsv(A,(int32_t)I); break;
    case SPU_bisled: { SPU_DRY_GUARD(); uint32_t t = PREF(A) & 0x3FFFC; DST = spu_link(pc + 4);
                       if ((ctx->event_status & ctx->event_mask) != 0) next = t;
                       break; }
    case SPU_fesd:   DST = spu_fesd(A); break;
    case SPU_frds:   DST = spu_frds(A); break;
    case SPU_fma:  DSTC = spu_fma(A,B,T); break;    /* RRR: dest=rc */
    case SPU_fms:  DSTC = spu_fms(A,B,T); break;
    case SPU_fnms: DSTC = spu_fnms(A,B,T); break;
    /* immediate byte/halfword compares */
    case SPU_ceqbi: DST = spu_ceqbi(A,I); break;
    case SPU_cgtbi: DST = spu_cgtbi(A,I); break;
    case SPU_clgtbi:DST = spu_clgtbi(A,I); break;
    case SPU_ceqhi: DST = spu_ceqhi(A,I); break;
    case SPU_cgthi: DST = spu_cgthi(A,I); break;
    case SPU_clgthi:DST = spu_clgthi(A,I); break;
    /* integer / byte extras */
    case SPU_bg:    DST = spu_bg(A,B); break;
    case SPU_absdb: DST = spu_absdb(A,B); break;
    case SPU_avgb:  DST = spu_avgb(A,B); break;
    case SPU_sumb:  DST = spu_sumb(A,B); break;
    case SPU_mpys:  DST = spu_mpys(A,B); break;
    case SPU_mpyhh: DST = spu_mpyhh(A,B); break;
    case SPU_mpyhhu:DST = spu_mpyhhu(A,B); break;
    /* mpyhha / mpyhhau are RR-form (op11 0x346 / 0x34E): rt is BOTH the
     * accumulator and the destination. This used to be treated as RRR -- the
     * accumulator came from the low 7 bits (rt, correct by luck) but the result
     * went to "rc" = bits 21-27, which for an RR op are opcode bits (r70) -- so
     * rt never got the sum and r70 was clobbered. 2026-10-03. */
    case SPU_mpyhha: DST = spu_mpyhha(A,B,DST); break;
    case SPU_mpyhhau:DST = spu_mpyhhau(A,B,DST); break;
    case SPU_bgx:    DST = spu_bgx(A,B,DST); break;
    /* halfword shifts right that had no case (decoded, then halted as unimplemented) */
    case SPU_rothmi: DST = spu_rothmi(A,I); break;
    case SPU_rotmahi:DST = spu_rotmahi(A,I); break;
    case SPU_rotmah: { u128 r; for (int i = 0; i < 8; i++) { uint32_t sh = (0u - B._u16[i]) & 0x1F;
                         r._s16[i] = (sh > 15) ? (int16_t)(A._s16[i] >> 15) : (int16_t)(A._s16[i] >> sh); }
                       DST = r; break; }
    /* rotate / shift extras */
    case SPU_rothm:    DST = spu_rothm(A,B); break;
    case SPU_rotqmbi:  DST = spu_rotqmbi(A,B); break;
    case SPU_rotqmbii: DST = spu_rotqmbii(A,(int)I); break;
    case SPU_rotqbybi: DST = spu_rotqbybi(A,B); break;
    case SPU_rotqmbybi:DST = spu_rotqmbybi(A,B); break;
    case SPU_shlqbybi: DST = spu_shlqbybi(A,B); break;
    /* channels */
    case SPU_wrch: SPU_DRY_GUARD(); spu_wrch(ctx, d.ra, DST); break;
    case SPU_rdch: SPU_DRY_GUARD(); DST = spu_rdch(ctx, d.ra); break;
    case SPU_rchcnt: SPU_DRY_GUARD(); DST = spu_splat_u32(spu_rchcnt(ctx, d.ra)); break;
    /* hints / no-ops */
    case SPU_nop: case SPU_lnop: case SPU_sync: case SPU_dsync:
    case SPU_hbr: case SPU_hbra: case SPU_hbrr: case SPU_mtspr:
    case SPU_mfspr: case SPU_fscrrd: case SPU_fscrwr: break;
    /* control flow */
    case SPU_br: case SPU_bra: next = TGT; break;
    case SPU_brsl: case SPU_brasl: DST = spu_link(pc + 4); next = TGT;
        /* v98f: the call-trace ring is only ever printed with SPU_CALLTRACE (which keeps the
         * slow loop); the fast loop skips the shared-global stores. */
        if (!cached) { extern void spu_trace_call(uint32_t,uint32_t); spu_trace_call(pc, TGT); } break;
    case SPU_brz:  if (PREF(DST) == 0) next = TGT; break;
    case SPU_brnz: if (PREF(DST) != 0) next = TGT; break;
    case SPU_brhz: if ((PREF(DST) & 0xFFFF) == 0) next = TGT; break;
    case SPU_brhnz:if ((PREF(DST) & 0xFFFF) != 0) next = TGT; break;
    case SPU_bi:   next = PREF(A) & 0x3FFFC; break;
    /* Read the target BEFORE writing the link: `bisl $0,$0` (the WWS jobs'
     * JobApi calls) has rt == ra, and writing first made the call branch
     * to its own return address, i.e. silently skip the callee. */
    case SPU_bisl: next = PREF(A) & 0x3FFFC; DST = spu_link(pc + 4); break;
    case SPU_iret: SPU_DRY_GUARD(); next = ctx->srr0 & 0x3FFFC; break;
    case SPU_biz:  if (PREF(DST) == 0) next = PREF(A) & 0x3FFFC; break;
    case SPU_binz: if (PREF(DST) != 0) next = PREF(A) & 0x3FFFC; break;
    case SPU_bihz: if ((PREF(DST) & 0xFFFF) == 0) next = PREF(A) & 0x3FFFC; break;
    case SPU_bihnz:if ((PREF(DST) & 0xFFFF) != 0) next = PREF(A) & 0x3FFFC; break;
    case SPU_stop: case SPU_stopd: SPU_DRY_GUARD();
        ctx->pc = next; ctx->stop_code = (uint32_t)I;
        ctx->status = SPU_STATUS_STOPPED_BY_STOP; return 1;
    /* conditional halts (assertions): stop the SPU when the condition holds,
     * else continue. The preferred word of ra is compared. */
    case SPU_heq: case SPU_heqi: case SPU_hgt: case SPU_hgti:
    case SPU_hlgt: case SPU_hlgti: { SPU_DRY_GUARD();
        uint32_t a = PREF(A), rhs = (d.op==SPU_heq||d.op==SPU_hgt||d.op==SPU_hlgt) ? PREF(B) : (uint32_t)I;
        int hit = (d.op==SPU_heq||d.op==SPU_heqi)   ? (a == rhs)
                : (d.op==SPU_hgt||d.op==SPU_hgti)   ? ((int32_t)a > (int32_t)rhs)
                :                                     (a > rhs);      /* hlgt/hlgti */
        if (hit) { extern void spu_trace_dump(uint32_t); spu_trace_dump(pc);
                   ctx->pc = pc; ctx->stop_code = 0x1000; ctx->status = SPU_STATUS_STOPPED_BY_HALT; return 1; }
        break; }
    default: SPU_DRY_GUARD();
        fprintf(stderr, "[spu_interp] unimplemented op '%s' (0x%08X) at LS 0x%05X\n",
                d.op < SPU_OP_COUNT ? spu_op_name[d.op] : "?", insn, pc);
        ctx->pc = pc; ctx->status = SPU_STATUS_STOPPED_BY_HALT; return 1;
    }
    ctx->pc = next;
    return 0;
}
static __attribute__((noinline)) int spu_step(spu_context* ctx) {
    uint32_t pc = ctx->pc;
    uint32_t insn = spu_fetch_be32(ctx->ls, pc);
    spu_ins d; spu_decode1(insn, pc, &d);
    return spu_step_impl(ctx, pc, insn, d, 0);
}

uint32_t g_spu_interp_last_pc = 0;
uint64_t g_spu_interp_steps   = 0;

/* Call-trace ring buffer for diagnosing SPU asserts (env SPU_CALLTRACE). */
#define SPU_TRACE_N 32
static struct { uint32_t from, to; } s_trace[SPU_TRACE_N];
static unsigned s_trace_i = 0;
void spu_trace_call(uint32_t from, uint32_t to) {
    s_trace[s_trace_i % SPU_TRACE_N].from = from;
    s_trace[s_trace_i % SPU_TRACE_N].to   = to;
    s_trace_i++;
}

/* Diagnostic / trace env switches, resolved once into one bitmask. The slow
 * loop and the halt/call-trace paths used to re-test a dozen separate env
 * statics (and getenv for SPU_CALLTRACE) on every step/halt; now one cached
 * word gates the whole diagnostic block. Parsed values live beside the mask. */
enum {
    SPU_TR_TRACE     = 1u << 0,  /* YDKJ_SPU_TRACE            */
    SPU_TR_STEPCAP   = 1u << 1,  /* SPU_STEPCAP               */
    SPU_TR_GATE1     = 1u << 2,  /* YDKJ_CRI_GATE1TRACE       */
    SPU_TR_PCLOG     = 1u << 3,  /* SPU_INTERP_PCLOG          */
    SPU_TR_REGDUMP   = 1u << 4,  /* SPU_INTERP_REGDUMP_PC     */
    SPU_TR_JOBAPI    = 1u << 5,  /* WWS_JOBAPI                */
    SPU_TR_DELTA     = 1u << 6,  /* SPU_INTERP_DELTA          */
    SPU_TR_CALLTRACE = 1u << 7,  /* SPU_CALLTRACE             */
    SPU_TR_JOBDUMP   = 1u << 8,  /* WWS_JOBDUMP_SPURS / _WID  */
    /* Any of these disables the v98f fast loop (slow loop services them). */
    SPU_TR_DISABLE_FAST = SPU_TR_TRACE | SPU_TR_STEPCAP | SPU_TR_GATE1 |
                          SPU_TR_PCLOG | SPU_TR_REGDUMP | SPU_TR_JOBAPI |
                          SPU_TR_DELTA | SPU_TR_CALLTRACE,
};
static unsigned s_spu_trace_flags;
static int      s_spu_trace_inited;
static int      s_tr_trace_left;      /* YDKJ_SPU_TRACE countdown */
static uint64_t s_tr_cap;             /* SPU_STEPCAP */
static int      s_tr_gate1_left;      /* YDKJ_CRI_GATE1TRACE countdown */
static int      s_tr_gate1_in;
static FILE*    s_tr_pcl;             /* SPU_INTERP_PCLOG */
static uint32_t s_tr_rdpc, s_tr_spurs;/* REGDUMP pc / WWS_JOBDUMP_SPURS */
static int      s_tr_rdn;             /* REGDUMP remaining dumps */
static int      s_tr_wid = -1;        /* WWS_JOBDUMP_WID */
static FILE*    s_tr_dt;              /* SPU_INTERP_DELTA */
static long     s_tr_dt_left;
static u128     s_tr_dt_before[128];
static unsigned spu_trace_flags(void) {
    if (__builtin_expect(!s_spu_trace_inited, 0)) {
        unsigned f = 0;
        const char* e;
        if ((e = (getenv)("YDKJ_SPU_TRACE")) != 0) {
            f |= SPU_TR_TRACE; s_tr_trace_left = atoi(e);
        }
        if ((e = (getenv)("SPU_STEPCAP")) != 0) {
            f |= SPU_TR_STEPCAP; s_tr_cap = strtoull(e, 0, 0);
        }
        if ((e = (getenv)("YDKJ_CRI_GATE1TRACE")) != 0) {
            f |= SPU_TR_GATE1; s_tr_gate1_left = atoi(e);
        }
        if ((e = (getenv)("SPU_INTERP_PCLOG")) != 0) {
            f |= SPU_TR_PCLOG; s_tr_pcl = fopen(e, "w");
        }
        if ((e = (getenv)("SPU_INTERP_REGDUMP_PC")) != 0) {
            f |= SPU_TR_REGDUMP;
            char* q; s_tr_rdpc = (uint32_t)strtoul(e, &q, 16);
            s_tr_rdn = (*q == ':') ? atoi(q + 1) : 2;
        }
        if ((e = (getenv)("WWS_JOBDUMP_SPURS")) != 0) {
            f |= SPU_TR_JOBDUMP; s_tr_spurs = (uint32_t)strtoul(e, 0, 16);
        }
        if ((getenv)("WWS_JOBAPI")) f |= SPU_TR_JOBAPI;
        if ((e = (getenv)("SPU_INTERP_DELTA")) != 0) {
            f |= SPU_TR_DELTA;
            char fn[260]; const char* c = strchr(e, ':');
            size_t n = c ? (size_t)(c - e) : strlen(e);
            if (n >= sizeof fn) n = sizeof fn - 1;
            memcpy(fn, e, n); fn[n] = 0;
            s_tr_dt_left = c ? atol(c + 1) : 200000;
            s_tr_dt = fopen(fn, "w");
        }
        if ((e = (getenv)("WWS_JOBDUMP_WID")) != 0) {
            f |= SPU_TR_JOBDUMP; s_tr_wid = atoi(e);
        }
        if ((getenv)("SPU_CALLTRACE")) f |= SPU_TR_CALLTRACE;
        s_spu_trace_flags = f;
        s_spu_trace_inited = 1;
    }
    return s_spu_trace_flags;
}
void spu_trace_dump(uint32_t at) {
    if (!(spu_trace_flags() & SPU_TR_CALLTRACE)) return;
    fprintf(stderr, "[SPU-TRACE] halt at LS 0x%05X; last %d calls (from->to):\n", at, SPU_TRACE_N);
    unsigned n = s_trace_i < SPU_TRACE_N ? s_trace_i : SPU_TRACE_N;
    for (unsigned k = 0; k < n; k++) {
        unsigned idx = (s_trace_i - n + k) % SPU_TRACE_N;
        fprintf(stderr, "   0x%05X -> 0x%05X\n", s_trace[idx].from, s_trace[idx].to);
    }
}

uint32_t spu_interp_run(spu_context* ctx, uint32_t start_lsa) {
    return spu_interp_run_until(ctx, start_lsa, 0);
}

static uint32_t spu_interp_run_until_impl(spu_context* ctx, uint32_t start_lsa, uint32_t stop_lsa);
static uint32_t spu_interp_run_until_fast(spu_context* ctx, uint32_t start_lsa, uint32_t stop_lsa);
/* v98f fast interpreter loop. The SPU interpreter runs code that has no lift: in inFamous mainly
 * the per-batch code fragments that BatchJobList's job module (overlay 209) calls through
 * pointers in its data buffers (bisl at 0xA620/0xA674/0xA6C0) -- they carry per-instance constants
 * and sit at varying LS addresses, so they cannot be lifted ahead of time. w2 spent 50-60% of its
 * lane time there at ~100 ns per SPU instruction. The fast loop executes the SAME spu_step code
 * (same helpers, same semantics) but (1) caches decodes per (pc, word), (2) tests a bitmap of
 * registered lifted entries before the per-step rejoin lookup (registry walk on every miss),
 * (3) does no per-step stores to shared globals (g_spu_interp_last_pc / the call-trace ring were
 * written on every step/call by all interpreting lanes at once -> cache-line ping-pong), and
 * (4) skips the per-step debug-env checks (any debug env set -> old loop).
 * SPU_INTERP_FAST=0 -> old loop; PS3_AB phase 1 (g_ab_mask & 1) -> old loop.
 * SPU_INTERP_DIFF=N: the first N interpreter runs execute both loops dry from the same state and
 * compare all GPRs + the whole LS + pc/status ([INTERP-DIFF] summary lines). */
extern volatile int g_ab_mask;
static int s_fast_ok = -1;
static int spu_interp_fast_ok(void) {
    if (__builtin_expect(s_fast_ok < 0, 0)) {
        const char* e = getenv("SPU_INTERP_FAST");
        int ok = !(e && *e == '0');
        if (spu_trace_flags() & SPU_TR_DISABLE_FAST) ok = 0;
        fprintf(stderr, "[SPU] v98f fast interpreter loop: %s (SPU_INTERP_FAST=0 off; PS3_AB phase 1 off)\n", ok ? "ON" : "OFF");
        s_fast_ok = ok;
    }
    return s_fast_ok;
}
static void spu_interp_diff(spu_context* ctx, uint32_t start_lsa, uint32_t stop_lsa);
static volatile long s_diff_left = -1;
/* v96a [LANEPROF]: interpreter time inside policy-module runs. */
uint32_t spu_interp_run_until(spu_context* ctx, uint32_t start_lsa, uint32_t stop_lsa) {
    uint64_t t0 = spu_lp_begin();
    if (__builtin_expect(t0 != 0, 0)) {
        g_spu_lp.last_interp_pc = start_lsa & 0x3FFFFu;
        g_spu_lp.last_interp_ovl = ctx->resident_ovl;
    }
    uint32_t r;
    int fast = spu_interp_fast_ok() && !(g_ab_mask & 1);
    if (__builtin_expect(s_diff_left != 0, 0)) {
        if (s_diff_left < 0) { const char* e = getenv("SPU_INTERP_DIFF"); s_diff_left = e ? atol(e) : 0; }
        static long s_minpc = -1; if (s_minpc < 0) { const char* e = getenv("SPU_INTERP_DIFF_MINPC"); s_minpc = e ? strtol(e, 0, 16) : 0; }
        if (s_diff_left > 0 && spu_interp_fast_ok() && (start_lsa & 0x3FFFF) >= (uint32_t)s_minpc) spu_interp_diff(ctx, start_lsa, stop_lsa);
    }
    r = fast ? spu_interp_run_until_fast(ctx, start_lsa, stop_lsa)
             : spu_interp_run_until_impl(ctx, start_lsa, stop_lsa);
    spu_lp_end(t0, LP_INTERP);
    return r;
}

extern uint8_t g_spu_fn_bitmap[0x40000 / 32];   /* spu_channels.c: bit set = some image registered a fn at that LS word */
extern volatile uint32_t g_spu_fn_reg_gen;       /* spu_channels.c: bumped on every registration (v98f stage 2) */
extern int g_spu_ls_watch_n;                     /* spu_context.h: -1 until first read, then 0/armed */
#define SPU_DCF_LIFTED  1u   /* the bitmap bit for this pc was set (or pc >= 256 KB): do the real lookup */
#define SPU_DCF_A70     2u   /* pc == 0xA70 (taskset syscall HLE check) */
#define SPU_DCF_PLUG    4u   /* v135: a compiled WWS plugin function starts here (spu_plug_lookup, ABX 0x10) */
/* v135: the interpreter rejoins compiled WWS plugin code (infamous-recomp/spu/wwsplug) at any plugin function start.
 * Without this, once the interpreter owned a plugin call -- e.g. it was running a job-module lift gap after an
 * interrupt unwind and that code called the plugin -- it interpreted the whole plugin (play134/135: interpreter time
 * unchanged with the plugins compiled). Checked only where the decode cache is filled (once per pc+word, pc >= 64 KB)
 * and only while ABX 0x10 is on; never on a run's first instruction (guaranteed progress). */
extern volatile int g_abx;
typedef void (*spu_plug_fn_t)(spu_context*);
extern spu_plug_fn_t spu_plug_lookup(spu_context* ctx, uint32_t pc);
volatile long g_spu_plug_rejoins;   /* v135: interpreter -> compiled plugin hand-backs ([plug] line) */
static __attribute__((noinline)) spu_dc_ent* spu_dc_refill(spu_context* ctx, uint32_t pc, uint32_t insn_raw, uint32_t gen) {
    if (__builtin_expect(t_spu_dc_gen != gen, 0)) {
        memset(t_spu_dc, 0, sizeof(t_spu_dc));
        t_spu_dc_gen = gen;
    }
    spu_dc_ent* ce = SPU_DC_PTR(t_spu_dc, pc);
    spu_ins d;
    spu_decode1(spu_bswap32(insn_raw), pc, &d);
    uint32_t u = d.u.tgt;
    uint8_t op = d.op;
#if SPU_DC_SHUFB_SAME
    if (d.op == SPU_shufb && d.ra == d.rb) op = SPU_DC_OP_SHUFB_SAME;
#endif
#if SPU_DC_ROT_FAST
    if (d.op == SPU_rotqbyi) u = (uint32_t)d.u.imm & 0x0Fu;
    else if (d.op == SPU_shlqbyi) u = (uint32_t)d.u.imm & 0x1Fu;
    else if (d.op == SPU_rotqmbyi) u = (uint32_t)((0 - d.u.imm) & 0x1F);
#endif
    const uint32_t lif = (pc >= 0x40000u || (g_spu_fn_bitmap[pc >> 5] & (1u << ((pc >> 2) & 7)))) ? SPU_DCF_LIFTED : 0u;
    const uint32_t fl = lif | (pc == 0xA70u ? SPU_DCF_A70 : 0u)
                      | ((!lif && (g_abx & 0x10) && spu_plug_lookup(ctx, pc)) ? SPU_DCF_PLUG : 0u);
    const uint16_t tag = (uint16_t)(SPU_DC_TAG(pc) | (fl << SPU_DC_FLAG_SHIFT));
    /* Pack the 16-byte entry into two 64-bit stores (fields match spu_dc_ent). */
    const uint64_t lo = (uint64_t)insn_raw | ((uint64_t)u << 32);
    const uint64_t hi = (uint64_t)tag
                      | ((uint64_t)op << 16)
                      | ((uint64_t)(uint8_t)(d.rt << 1) << 24)
                      | ((uint64_t)(uint8_t)(d.ra << 1) << 32)
                      | ((uint64_t)(uint8_t)(d.rb << 1) << 40)
                      | ((uint64_t)(uint8_t)(d.rc << 1) << 48);
    memcpy(ce, &lo, 8);
    memcpy((char*)ce + 8, &hi, 8);
    return ce;
}

/* Pass-8: return (pc << 2) | action instead of taking out-param pointers. The
 * old &_pc / &_ret locals were address-taken stack slots, which forced a
 * stack-protector canary and spill slots into the fast loop on GCC. The packed
 * result fits in one register (LS PCs are <= 0x40000):
 * action 0 = continue unchanged pc, 1 = return new_pc (the stop/rejoin PC),
 * 2 = continue at new_pc (taskset-syscall resume). */
static __attribute__((noinline)) uint32_t spu_fast_handle_flags(spu_context* ctx, uint32_t pc, uint32_t stop_lsa, uint32_t fl, uint64_t steps) {
    const uint8_t* const ls = ctx->ls;
    ctx->pc = pc;
    if (fl & SPU_DCF_A70) {
        if (t_spu_dry) { t_spu_dry_abort = 1; ctx->status = SPU_STATUS_STOPPED_BY_HALT; return 1u; }
        uint32_t sc = ((uint32_t)ls[0x27C4]<<24)|((uint32_t)ls[0x27C5]<<16)
                    | ((uint32_t)ls[0x27C6]<<8) | ls[0x27C7];
        if (ctx->image_id == 22 || (ctx->policy_mode && sc == 0xA70u)) {
            extern void spu_spurs_taskset_syscall(spu_context*);
            int _save = ctx->image_id; ctx->image_id = 22;
            spu_spurs_taskset_syscall(ctx);
            ctx->image_id = _save;
            const uint32_t npc = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
            ctx->pc = npc;
            return (npc << 2) | 2u; /* continue */
        }
    }
    if (((stop_lsa && pc == stop_lsa) || ((fl & SPU_DCF_LIFTED) && spu_lifted_lookup(ctx, pc))) &&
        ctx->image_id >= 0) {
        g_spu_interp_steps = steps; g_spu_interp_last_pc = pc;
        return (pc << 2) | 1u;
    }
    if ((fl & SPU_DCF_PLUG) && steps && (g_abx & 0x10) && ctx->image_id >= 0) {
        g_spu_plug_rejoins++;
        g_spu_interp_steps = steps; g_spu_interp_last_pc = pc;
        return (pc << 2) | 1u;
    }
    return pc << 2;
}

static __attribute__((noinline, unused)) uint32_t spu_step_cold_fast(spu_context* ctx, uint32_t pc, uint32_t insn, spu_ins d) {
    ctx->pc = pc;
    const int stopped = spu_step_impl(ctx, pc, insn, d, 1);
    return (ctx->pc << 2) | (uint32_t)stopped;
}

/* Probe-free LS access uses the shared spu_context.h lowering, which selects
 * ARM64 NEON vrev32q_u8, x86 SSSE3 pshufb, or the portable bswap fallback. The
 * fast loop only runs after spu_interp_probe_init() confirmed no diagnostic
 * probes are armed, so none of the per-access probe gates are needed here. */
/* Default x86-64 builds have SSE2 but not SSSE3 pshufb. Byte-swapping the
 * four 32-bit lanes with three SSE2 ops plus two 16-bit lane shuffles beats the
 * scalar 4x bswap + unpack path that spu__ls_ld128/st128 use when SPU_LS_SIMD
 * is off. SSSE3+ keeps its single pshufb, NEON its vrev32q, portable its
 * scalar fallback. Bit-exact with spu__ls_ld128/st128 (same per-word bswap). */
#if SPU__SSE2 && !SPU__SIMD && !SPU__NEON
static inline __attribute__((always_inline)) __m128i spu_interp_bswap32v(__m128i x) {
    x = _mm_or_si128(_mm_slli_epi16(x, 8), _mm_srli_epi16(x, 8));
    return _mm_shufflehi_epi16(_mm_shufflelo_epi16(x, 0xB1), 0xB1);
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_ls_ld128(const uint8_t* p) {
    const __m128i x = spu_interp_bswap32v(_mm_loadu_si128((const __m128i*)p));
    u128 v; memcpy(&v, &x, 16); return v;
}
static inline __attribute__((always_inline, unused)) void spu_interp_ls_st128(uint8_t* p, u128 v) {
    __m128i x; memcpy(&x, &v, 16);
    _mm_storeu_si128((__m128i*)p, spu_interp_bswap32v(x));
}
#else
static inline __attribute__((always_inline, unused)) u128 spu_interp_ls_ld128(const uint8_t* p) {
    return spu__ls_ld128(p);
}
static inline __attribute__((always_inline, unused)) void spu_interp_ls_st128(uint8_t* p, u128 v) {
    spu__ls_st128(p, v);
}
#endif
static inline __attribute__((always_inline, unused)) u128 spu_fast_ls_rd(const uint8_t* ls, uint32_t lsa) {
    return spu_interp_ls_ld128(ls + (lsa & (SPU_LS_MASK & ~0xFu)));
}
static inline __attribute__((always_inline, unused)) void spu_fast_ls_wr(uint8_t* ls, uint32_t lsa, u128 v) {
    spu_interp_ls_st128(ls + (lsa & (SPU_LS_MASK & ~0xFu)), v);
}
/* lqa/lqr/stqa/stqr decode targets are already masked to 0x3FFF0: skip the
 * redundant alignment mask in the probe-free fast loop. */
static inline __attribute__((always_inline, unused)) u128 spu_fast_ls_rd_aligned(const uint8_t* ls, uint32_t lsa) {
    return spu_interp_ls_ld128(ls + lsa);
}
static inline __attribute__((always_inline, unused)) void spu_fast_ls_wr_aligned(uint8_t* ls, uint32_t lsa, u128 v) {
    spu_interp_ls_st128(ls + lsa, v);
}

/* Resolve the lazily-initialised LS diagnostic probe gates once (same defaults as
 * spu_context.h / spu_channels.c) so the fast loop can skip the per-access probe test
 * when none is enabled, and fall back to the slow loop (which services all probes)
 * when any of them is armed. */
static void spu_interp_probe_init(void) {
    if (__builtin_expect((g_spu_ls_watch_n | g_spu_ls_probe | g_spu_smc_watch) < 0, 0)) {
        if (g_spu_ls_watch_n < 0) { int n; (void)spu_ls_watch_list(&n); }
        if (g_spu_ls_probe < 0) g_spu_ls_probe = getenv("SPU_LS_LOWREAD") ? 1 : 0;
        if (g_spu_smc_watch < 0) g_spu_smc_watch = getenv("SPU_SMC_WATCH") ? 1 : 0;
        g_spu_ls_rd_diag = ((g_spu_ls_probe | g_spu_ls_watch_n) != 0);
        g_spu_ls_wr_diag = ((g_spu_ls_watch_n | g_spu_smc_watch) != 0);
    }
}

#if SPU__SSE2 && !defined(__AVX2__) && !SPU__NEON
/* Pass-6/Pass-8: variable per-lane word shift/rotate kernels for the SSE2,
 * SSSE3 and SSE4.1 fast loop. SSE2/SSSE3/SSE4.1 has no per-lane variable
 * shifts; the pshufb/multiply emulation in spu_helpers_vec.h is large and
 * spills in the interpreter handlers, and the scalar baseline-SSE2 helpers
 * bloat each handler and spill as well. Build the per-lane 2^k factor with a
 * float exponent (exact for k=0..15 in every MXCSR mode), then shift via
 * pmullw/pmulhuw. For 32-bit lanes the two halfword halves are combined with
 * the same factor: low/high halves are shifted directly and the cross-halfword
 * carry is the high product of the swapped halves. Bit-identical to
 * spu_helpers.h over all counts. */
static inline __attribute__((always_inline)) __m128i spu_interp_sel128(__m128i a, __m128i b, __m128i m) {
#if defined(__SSE4_1__)
    return _mm_blendv_epi8(a, b, m);
#else
    return _mm_or_si128(_mm_and_si128(m, b), _mm_andnot_si128(m, a));
#endif
}
static inline __attribute__((always_inline)) __m128i spu_interp_pow2_w32(__m128i c) {
    const __m128i n = _mm_and_si128(c, _mm_set1_epi32(15));
    const __m128i e = _mm_slli_epi32(_mm_add_epi32(n, _mm_set1_epi32(127)), 23);
    const __m128i p = _mm_cvttps_epi32(_mm_castsi128_ps(e));
    return _mm_or_si128(p, _mm_slli_epi32(p, 16));
}
static inline __attribute__((always_inline)) __m128i spu_interp_swap16(__m128i x) {
    return _mm_shufflehi_epi16(_mm_shufflelo_epi16(x, 0xB1), 0xB1);
}
static inline __attribute__((always_inline)) __m128i spu_interp_shl32_sse2(__m128i va, __m128i c) {
    const __m128i p = spu_interp_pow2_w32(c);
    const __m128i sw = spu_interp_swap16(va);
    const __m128i small = _mm_or_si128(_mm_mullo_epi16(va, p),
        _mm_and_si128(_mm_mulhi_epu16(sw, p), _mm_set1_epi32((int)0xFFFF0000u)));
    const __m128i large = _mm_mullo_epi16(_mm_slli_epi32(va, 16), p);
    const __m128i sel_l = _mm_cmpgt_epi32(c, _mm_set1_epi32(15));
    const __m128i zero = _mm_cmpgt_epi32(c, _mm_set1_epi32(31));
    return _mm_andnot_si128(zero, spu_interp_sel128(small, large, sel_l));
}
static inline __attribute__((always_inline)) __m128i spu_interp_shr32_core_sse2(
        __m128i va, __m128i q, __m128i z0, __m128i sel_l, __m128i zero) {
    const __m128i lowmask = _mm_set1_epi32(0x0000FFFF);
    const __m128i sw = spu_interp_swap16(va);
    __m128i small = _mm_or_si128(_mm_mulhi_epu16(va, q),
        _mm_and_si128(_mm_mullo_epi16(sw, q), lowmask));
    small = spu_interp_sel128(small, va, z0);
    const __m128i ahi = _mm_srli_epi32(va, 16);
    __m128i large = _mm_mulhi_epu16(ahi, q);
    large = spu_interp_sel128(large, ahi, z0);
    return _mm_andnot_si128(zero, spu_interp_sel128(small, large, sel_l));
}
static inline __attribute__((always_inline)) __m128i spu_interp_shr32_sse2(__m128i va, __m128i c) {
    const __m128i zero32 = _mm_setzero_si128();
    const __m128i q = spu_interp_pow2_w32(_mm_sub_epi32(zero32, c));
    const __m128i z0 = _mm_cmpeq_epi32(_mm_and_si128(c, _mm_set1_epi32(15)), zero32);
    const __m128i sel_l = _mm_cmpgt_epi32(c, _mm_set1_epi32(15));
    const __m128i zero = _mm_cmpgt_epi32(c, _mm_set1_epi32(31));
    return spu_interp_shr32_core_sse2(va, q, z0, sel_l, zero);
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_shl(u128 a_, u128 b_) {
    __m128i va, vb; memcpy(&va, &a_, 16); memcpy(&vb, &b_, 16);
    const __m128i out = spu_interp_shl32_sse2(va, _mm_and_si128(vb, _mm_set1_epi32(0x3F)));
    u128 o; memcpy(&o, &out, 16); return o;
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_rotm(u128 a_, u128 b_) {
    __m128i va, vb; memcpy(&va, &a_, 16); memcpy(&vb, &b_, 16);
    const __m128i c = _mm_and_si128(_mm_sub_epi32(_mm_setzero_si128(), vb), _mm_set1_epi32(0x3F));
    const __m128i out = spu_interp_shr32_sse2(va, c);
    u128 o; memcpy(&o, &out, 16); return o;
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_rotma(u128 a_, u128 b_) {
    __m128i va, vb; memcpy(&va, &a_, 16); memcpy(&vb, &b_, 16);
    const __m128i zero32 = _mm_setzero_si128();
    const __m128i c = _mm_and_si128(_mm_sub_epi32(zero32, vb), _mm_set1_epi32(0x3F));
    const __m128i q = spu_interp_pow2_w32(_mm_sub_epi32(zero32, c));
    const __m128i z0 = _mm_cmpeq_epi32(_mm_and_si128(c, _mm_set1_epi32(15)), zero32);
    const __m128i sel_l = _mm_cmpgt_epi32(c, _mm_set1_epi32(15));
    const __m128i zero = _mm_cmpgt_epi32(c, _mm_set1_epi32(31));
    /* arithmetic right shift = logical shift of (va ^ sign) ^ sign; one
     * shrink core instead of running it a second time for the fill mask. */
    const __m128i sign = _mm_srai_epi32(va, 31);
    const __m128i lr = spu_interp_shr32_core_sse2(_mm_xor_si128(va, sign), q, z0, sel_l, zero);
    const __m128i out = _mm_xor_si128(lr, sign);
    u128 o; memcpy(&o, &out, 16); return o;
}
#else
#define spu_interp_shl(a, b)   spu_shl((a), (b))
#define spu_interp_rotm(a, b)  spu_rotm((a), (b))
#define spu_interp_rotma(a, b) spu_rotma((a), (b))
#endif

#if SPU__SSE2 && !SPU__SIMD && !SPU__NEON && defined(__clang__)
/* Pass-6: baseline-SSE2 variable halfword shift/rotate kernels for Clang's fast
 * loop. Clang scalarizes the spu_helpers.h byte/word lane loops with stack
 * spills; the same exact 2^k multiply decomposition stays in registers. GCC
 * keeps the compact scalar helpers here (measured faster than the vector form),
 * while SSSE3+/AVX2/NEON keep their native helpers. */
static inline __attribute__((always_inline)) __m128i spu_interp_pow2_h16(__m128i c) {
    const __m128i z = _mm_setzero_si128();
    const __m128i n = _mm_and_si128(c, _mm_set1_epi16(0x000F));
    const __m128i lo = _mm_unpacklo_epi16(n, z);
    const __m128i hi = _mm_unpackhi_epi16(n, z);
    const __m128i e0 = _mm_slli_epi32(_mm_add_epi32(lo, _mm_set1_epi32(127)), 23);
    const __m128i e1 = _mm_slli_epi32(_mm_add_epi32(hi, _mm_set1_epi32(127)), 23);
    const __m128i p0 = _mm_cvttps_epi32(_mm_castsi128_ps(e0));
    const __m128i p1 = _mm_cvttps_epi32(_mm_castsi128_ps(e1));
    __m128i p = _mm_packs_epi32(p0, p1);
    /* 2^15 saturates to 32767 in signed packing; bump those lanes to 0x8000. */
    const __m128i fix = _mm_and_si128(_mm_cmpeq_epi16(n, _mm_set1_epi16(15)), _mm_set1_epi16(1));
    return _mm_add_epi16(p, fix);
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_shlh(u128 a_, u128 b_) {
    __m128i va, vb; memcpy(&va, &a_, 16); memcpy(&vb, &b_, 16);
    const __m128i c = _mm_and_si128(vb, _mm_set1_epi16(0x1F));
    const __m128i p = spu_interp_pow2_h16(c);
    const __m128i r = _mm_mullo_epi16(va, p);
    const __m128i z = _mm_srai_epi16(_mm_slli_epi16(c, 11), 15);
    const __m128i out = _mm_andnot_si128(z, r);
    u128 o; memcpy(&o, &out, 16); return o;
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_roth(u128 a_, u128 b_) {
    __m128i va, vb; memcpy(&va, &a_, 16); memcpy(&vb, &b_, 16);
    const __m128i c = _mm_and_si128(vb, _mm_set1_epi16(0x0F));
    const __m128i p = spu_interp_pow2_h16(c);
    const __m128i out = _mm_or_si128(_mm_mullo_epi16(va, p), _mm_mulhi_epu16(va, p));
    u128 o; memcpy(&o, &out, 16); return o;
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_rothm(u128 a_, u128 b_) {
    __m128i va, vb; memcpy(&va, &a_, 16); memcpy(&vb, &b_, 16);
    const __m128i z = _mm_setzero_si128();
    const __m128i sh = _mm_and_si128(_mm_sub_epi16(z, vb), _mm_set1_epi16(0x1F));
    const __m128i p = spu_interp_pow2_h16(vb);
    __m128i r = _mm_mulhi_epu16(va, p);
    r = spu_interp_sel128(r, va, _mm_cmpeq_epi16(sh, z));
    const __m128i zhi = _mm_srai_epi16(_mm_slli_epi16(sh, 11), 15);
    const __m128i out = _mm_andnot_si128(zhi, r);
    u128 o; memcpy(&o, &out, 16); return o;
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_rothma(u128 a_, u128 b_) {
    __m128i va, vb; memcpy(&va, &a_, 16); memcpy(&vb, &b_, 16);
    const __m128i z = _mm_setzero_si128();
    const __m128i sh = _mm_and_si128(_mm_sub_epi16(z, vb), _mm_set1_epi16(0x1F));
    const __m128i p = spu_interp_pow2_h16(vb);
    const __m128i z0 = _mm_cmpeq_epi16(sh, z);
    const __m128i zhi = _mm_srai_epi16(_mm_slli_epi16(sh, 11), 15);
    __m128i lr = _mm_mulhi_epu16(va, p);
    lr = spu_interp_sel128(lr, va, z0);
    lr = _mm_andnot_si128(zhi, lr);
    __m128i ones = _mm_mulhi_epu16(_mm_set1_epi16(-1), p);
    ones = _mm_or_si128(ones, z0);
    ones = _mm_andnot_si128(zhi, ones);
    const __m128i sign = _mm_srai_epi16(va, 15);
    const __m128i out = _mm_or_si128(lr, _mm_andnot_si128(ones, sign));
    u128 o; memcpy(&o, &out, 16); return o;
}
#else
#define spu_interp_shlh(a, b)  spu_shlh((a), (b))
#define spu_interp_roth(a, b)  spu_roth((a), (b))
#define spu_interp_rothm(a, b) spu_rothm((a), (b))
#define spu_interp_rothma(a, b) spu_rothma((a), (b))
#endif

#if SPU__SSE2 && !SPU__SIMD && !SPU__NEON
/* Default x86-64 (SSE2, no SSSE3) fallbacks for the byte-permute helpers that
 * spu_helpers.h implements with pshufb only when SPU__SIMD is on. The byte
 * rotate/shift family is a whole-quadword shift, so it needs no arithmetic:
 * convert to SPU byte order (lane i = SPU byte i), shift 64-bit lanes, convert
 * back. shufb is a branchless 16-byte lookup (no per-byte mispredicting
 * branches). Results are bit-identical to the scalar helpers; the SSSE3/AVX2
 * and NEON builds keep their single pshufb / vqtbl paths. */
static inline __attribute__((always_inline)) __m128i spu_interp_sse2_spuorder(u128 a) {
    __m128i x; memcpy(&x, &a, 16);
    return spu_interp_bswap32v(x);
}
static inline __attribute__((always_inline)) u128 spu_interp_sse2_hostorder(__m128i x) {
    x = spu_interp_bswap32v(x);
    u128 a; memcpy(&a, &x, 16); return a;
}
/* Repack byte lanes toward lower indices: out[i] = in[i+k] (0 <= k <= 15). */
static inline __attribute__((always_inline)) __m128i spu_interp_sse2_shr_bytes(__m128i v, int k) {
    if (k >= 8)
        return _mm_srl_epi64(_mm_srli_si128(v, 8), _mm_cvtsi32_si128((k - 8) * 8));
    const __m128i a = _mm_srl_epi64(v, _mm_cvtsi32_si128(k * 8));
    const __m128i hi = _mm_srli_si128(v, 8);
    const __m128i b = _mm_sll_epi64(hi, _mm_cvtsi32_si128(64 - k * 8));
    return _mm_or_si128(a, b);
}
/* out[i] = in[i-k] (0 <= k <= 15). */
static inline __attribute__((always_inline)) __m128i spu_interp_sse2_shl_bytes(__m128i v, int k) {
    if (k >= 8)
        return _mm_sll_epi64(_mm_slli_si128(v, 8), _mm_cvtsi32_si128((k - 8) * 8));
    const __m128i a = _mm_sll_epi64(v, _mm_cvtsi32_si128(k * 8));
    const __m128i lo = _mm_slli_si128(v, 8);
    const __m128i b = _mm_srl_epi64(lo, _mm_cvtsi32_si128(64 - k * 8));
    return _mm_or_si128(a, b);
}
static __attribute__((noinline, unused)) u128 spu_interp_rotqbyi_sse2(u128 a, uint32_t sh) {
    sh &= 0x0Fu;
    if (sh == 0u) return a;
    const __m128i v = spu_interp_sse2_spuorder(a);
    const __m128i r = _mm_or_si128(spu_interp_sse2_shr_bytes(v, (int)sh),
                                   spu_interp_sse2_shl_bytes(v, 16 - (int)sh));
    return spu_interp_sse2_hostorder(r);
}
static __attribute__((noinline, unused)) u128 spu_interp_shlqbyi_sse2(u128 a, uint32_t sh) {
    sh &= 0x1Fu;
    if (sh >= 16u) return spu_zero();
    const __m128i r = spu_interp_sse2_shr_bytes(spu_interp_sse2_spuorder(a), (int)sh);
    return spu_interp_sse2_hostorder(r);
}
static __attribute__((noinline, unused)) u128 spu_interp_rotqmbyi_sse2(u128 a, uint32_t sh) {
    if (sh >= 16u) return spu_zero();
    const __m128i r = spu_interp_sse2_shl_bytes(spu_interp_sse2_spuorder(a), (int)sh);
    return spu_interp_sse2_hostorder(r);
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_rotqby(u128 a, u128 b) {
    return spu_interp_rotqbyi_sse2(a, b._u32[0]);
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_shlqby(u128 a, u128 b) {
    return spu_interp_shlqbyi_sse2(a, b._u32[0]);
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_shlqbybi(u128 a, u128 b) {
    return spu_interp_shlqbyi_sse2(a, b._u32[0] >> 3);
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_rotqbybi(u128 a, u128 b) {
    return spu_interp_rotqbyi_sse2(a, b._u32[0] >> 3);
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_rotqmby(u128 a, u128 b) {
    return spu_interp_rotqmbyi_sse2(a, (0u - b._u32[0]) & 0x1Fu);
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_rotqmbybi(u128 a, u128 b) {
    return spu_interp_rotqmbyi_sse2(a, (0u - (b._u32[0] >> 3)) & 0x1Fu);
}
static const uint8_t spu_interp_shufb_lut_sse2[16] = {
    0,0,0,0, 0,0,0,0, 0,0,0,0, 0xFF,0xFF,0x80,0x80
};
static inline __attribute__((always_inline, unused)) u128 spu_interp_shufb_sse2(u128 a, u128 b, u128 c) {
    u128 o;
    for (int h = 0; h < 16; h++) {
        const uint8_t s = c._u8[h];
        const uint8_t k = (uint8_t)((s & 0x0Fu) ^ 3u);
        const uint8_t lo = (s & 0x10u) ? b._u8[k] : a._u8[k];
        const uint8_t hi = spu_interp_shufb_lut_sse2[s >> 4];
        const uint8_t m = (uint8_t)(0u - ((uint32_t)s >> 7));
        o._u8[h] = (uint8_t)((lo & (uint8_t)~m) | (hi & m));
    }
    return o;
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_shufb_same_sse2(u128 a, u128 c) {
    u128 o;
    for (int h = 0; h < 16; h++) {
        const uint8_t s = c._u8[h];
        const uint8_t lo = a._u8[(s & 0x0Fu) ^ 3u];
        const uint8_t hi = spu_interp_shufb_lut_sse2[s >> 4];
        const uint8_t m = (uint8_t)(0u - ((uint32_t)s >> 7));
        o._u8[h] = (uint8_t)((lo & (uint8_t)~m) | (hi & m));
    }
    return o;
}
#define spu_interp_shufb(a, b, c) spu_interp_shufb_sse2((a), (b), (c))
#else
static inline __attribute__((always_inline, unused)) u128 spu_interp_rotqby(u128 a, u128 b) { return spu_rotqby(a, b); }
static inline __attribute__((always_inline, unused)) u128 spu_interp_shlqby(u128 a, u128 b) { return spu_shlqby(a, b); }
static inline __attribute__((always_inline, unused)) u128 spu_interp_shlqbybi(u128 a, u128 b) { return spu_shlqbybi(a, b); }
static inline __attribute__((always_inline, unused)) u128 spu_interp_rotqbybi(u128 a, u128 b) { return spu_rotqbybi(a, b); }
static inline __attribute__((always_inline, unused)) u128 spu_interp_rotqmby(u128 a, u128 b) { return spu_rotqmby(a, b); }
static inline __attribute__((always_inline, unused)) u128 spu_interp_rotqmbybi(u128 a, u128 b) { return spu_rotqmbybi(a, b); }
#define spu_interp_shufb(a, b, c) spu_shufb((a), (b), (c))
#endif

#if SPU_DC_SHUFB_SAME
/* shufb(a, a, c): bit 4 of the selector (a vs b) is redundant. Same pshufb/LUT
 * result as spu_shufb(a, a, c), without the second pshufb/blend/shift. */
static inline __attribute__((always_inline)) u128 spu_interp_shufb_same(u128 a, u128 c) {
#if SPU__NEON
    const uint8x16_t va = spu__nvld(a), vc = spu__nvld(c);
    const uint8x16_t idx = veorq_u8(vandq_u8(vc, vdupq_n_u8(0x0F)), vdupq_n_u8(0x03));
    const uint8x16_t valid = vcltq_u8(vc, vdupq_n_u8(0x80));
    uint8x16_t r = vandq_u8(vqtbl1q_u8(va, idx), valid);
    const uint8x16_t lut = vld1q_u8(spu__t_shufb_lut);
    r = vorrq_u8(r, vqtbl1q_u8(lut, vshrq_n_u8(vc, 4)));
    return spu__nvst(r);
#elif SPU__SIMD
    __m128i va, vc; memcpy(&va, &a, 16); memcpy(&vc, &c, 16);
    const __m128i idx = _mm_xor_si128(vc, _mm_set1_epi8(0x03));
    __m128i r = _mm_shuffle_epi8(va, idx);
    const __m128i lut = _mm_setr_epi8(0,0,0,0, 0,0,0,0, 0,0,0,0, (char)0xFF,(char)0xFF,(char)0x80,(char)0x80);
    r = _mm_or_si128(r, _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(vc, 4), _mm_set1_epi8(0x0F))));
    u128 o; memcpy(&o, &r, 16); return o;
#else
    return spu_interp_shufb_same_sse2(a, c);
#endif
}
#endif

#if SPU_DC_ROT_FAST
/* Runtime-immediate quadword byte shifts/rotates for the interpreter: one pshufb from
 * the existing shuffle tables using the pre-masked index stored at refill. The
 * lifted-code spu__v_* wrappers switch on the immediate to pick a free pshufd when it
 * is a compile-time constant; here the immediate is a runtime decode-cache field, so
 * that switch became a jump table + indirect branch. */
static inline __attribute__((always_inline)) u128 spu_interp_rotqbyi(u128 a, uint32_t sh) {
#if SPU__SSE2 && !SPU__SIMD && !SPU__NEON
    return spu_interp_rotqbyi_sse2(a, sh);
#else
    return spu__pshufb(a, spu__t_rot[sh]);
#endif
}
static inline __attribute__((always_inline)) u128 spu_interp_shlqbyi(u128 a, uint32_t sh) {
#if SPU__SSE2 && !SPU__SIMD && !SPU__NEON
    return spu_interp_shlqbyi_sse2(a, sh);
#else
    return sh >= 16u ? spu_zero() : spu__pshufb(a, spu__t_shl[sh]);
#endif
}
static inline __attribute__((always_inline)) u128 spu_interp_rotqmbyi(u128 a, uint32_t sh) {
#if SPU__SSE2 && !SPU__SIMD && !SPU__NEON
    return spu_interp_rotqmbyi_sse2(a, sh);
#else
    return sh >= 16u ? spu_zero() : spu__pshufb(a, spu__t_shr[sh]);
#endif
}
#else
#define spu_interp_rotqbyi(a, sh)  spu_rotqbyi((a), (sh))
#define spu_interp_shlqbyi(a, sh)  spu_shlqbyi((a), (sh))
#define spu_interp_rotqmbyi(a, i7) spu_rotqmbyi((a), (i7))
#endif

#if SPU__SSE2 && !defined(__FMA__) && !SPU__NEON
/* SPU single-precision FMA on x86 builds without -mfma: spu_helpers.h calls
 * libm fmaf() four times per instruction. In the SPU's normal MXCSR mode
 * (round-to-zero + FTZ/DAZ, SPU_FLOAT_MODE=1) the exact product of two floats
 * fits in a double and truncation composes, so (float)((double)a*b + c) is
 * bit-identical to a single-rounded fmaf (same identity as ppu/v242b_softfma.h).
 * SSE2 vectorizes the four lanes with cvtps2pd/mulpd/addpd/cvtpd_ps; other
 * rounding modes keep the scalar fmaf reference path. */
#if defined(__SSE4_1__) && !defined(SPU_XFLOAT_RUNTIME)
#define SPU_INTERP_FMA_CLAMPED 1
#else
#define SPU_INTERP_FMA_CLAMPED 0
#endif
#if SPU_INTERP_FMA_CLAMPED
/* Pass-7: keep only the double-intermediate fast path inline; the rare non-RZ
 * fmaf loop goes out-of-line so fma/fms/fnms do not embed three copies of the
 * scalar loop and its stack spills in the fast loop. */
static __attribute__((noinline, unused)) u128 spu_interp_fma_slow(__m128 va, __m128 vb, __m128 vc) {
    const u128 ba = spu__fst(va), bb = spu__fst(vb), bc = spu__fst(vc);
    u128 r;
    for (int i = 0; i < 4; i++) r._f32[i] = fmaf(ba._f32[i], bb._f32[i], bc._f32[i]);
    return r;
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_fma_core(__m128 va, __m128 vb, __m128 vc) {
    if (__builtin_expect((_mm_getcsr() & 0x6000u) == 0x6000u, 1)) {
        const __m128d a0 = _mm_cvtps_pd(va), b0 = _mm_cvtps_pd(vb), c0 = _mm_cvtps_pd(vc);
        const __m128d a1 = _mm_cvtps_pd(_mm_movehl_ps(va, va));
        const __m128d b1 = _mm_cvtps_pd(_mm_movehl_ps(vb, vb));
        const __m128d c1 = _mm_cvtps_pd(_mm_movehl_ps(vc, vc));
        const __m128d r0 = _mm_add_pd(_mm_mul_pd(a0, b0), c0);
        const __m128d r1 = _mm_add_pd(_mm_mul_pd(a1, b1), c1);
        return spu__fst(_mm_movelh_ps(_mm_cvtpd_ps(r0), _mm_cvtpd_ps(r1)));
    }
    return spu_interp_fma_slow(va, vb, vc);
}
#else
/* On baseline SSE2 the extra gate check in an inlined handler changes GCC's
 * whole-loop register allocation (reloads the TLS base per step); the
 * out-of-line core keeps the dispatch registers intact and still replaces four
 * libm fmaf calls with one call. */
static __attribute__((noinline, unused)) u128 spu_interp_fma_core(__m128 va, __m128 vb, __m128 vc) {
    /* Unclamped xfloat=0 may pass Inf/NaN operands whose NaN payload the fmaf
     * software fallback could choose differently from the double path. */
    const int fast_rz = ((_mm_getcsr() & 0x6000u) == 0x6000u) && g_spu_xfloat;
    if (__builtin_expect(fast_rz, 1)) {
        const __m128d a0 = _mm_cvtps_pd(va), b0 = _mm_cvtps_pd(vb), c0 = _mm_cvtps_pd(vc);
        const __m128d a1 = _mm_cvtps_pd(_mm_movehl_ps(va, va));
        const __m128d b1 = _mm_cvtps_pd(_mm_movehl_ps(vb, vb));
        const __m128d c1 = _mm_cvtps_pd(_mm_movehl_ps(vc, vc));
        const __m128d r0 = _mm_add_pd(_mm_mul_pd(a0, b0), c0);
        const __m128d r1 = _mm_add_pd(_mm_mul_pd(a1, b1), c1);
        return spu__fst(_mm_movelh_ps(_mm_cvtpd_ps(r0), _mm_cvtpd_ps(r1)));
    }
    const u128 ba = spu__fst(va), bb = spu__fst(vb), bc = spu__fst(vc);
    u128 r;
    for (int i = 0; i < 4; i++) r._f32[i] = fmaf(ba._f32[i], bb._f32[i], bc._f32[i]);
    return r;
}
#endif
static inline __attribute__((always_inline, unused)) u128 spu_interp_fma(u128 a, u128 b, u128 c) {
    return spu_interp_fma_core(spu__xfq(spu__fld(a)), spu__xfq(spu__fld(b)), spu__xfq(spu__fld(c)));
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_fms(u128 a, u128 b, u128 c) {
    __m128 va = spu__xfq(spu__fld(a)), vb = spu__xfq(spu__fld(b)), vc = spu__xfq(spu__fld(c));
    vc = _mm_castsi128_ps(_mm_xor_si128(_mm_castps_si128(vc), _mm_set1_epi32((int)0x80000000u)));
    return spu_interp_fma_core(va, vb, vc);
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_fnms(u128 a, u128 b, u128 c) {
    __m128 va = spu__xfq(spu__fld(a)), vb = spu__xfq(spu__fld(b)), vc = spu__xfq(spu__fld(c));
    vb = _mm_castsi128_ps(_mm_xor_si128(_mm_castps_si128(vb), _mm_set1_epi32((int)0x80000000u)));
    return spu_interp_fma_core(va, vb, vc);
}
#else
#define spu_interp_fma(a, b, c)  spu_fma((a), (b), (c))
#define spu_interp_fms(a, b, c)  spu_fms((a), (b), (c))
#define spu_interp_fnms(a, b, c) spu_fnms((a), (b), (c))
#endif

#if defined(__SSE4_1__) && !defined(SPU_INTERP_NO_VEC) && \
    !defined(SPU_HELPERS_VEC_DISABLE) && !defined(SPU_HELPERS_V130_DISABLE) && \
    !defined(SPU_HELPERS_V130_NO_REDIRECT) && SPU__FSIMD
#define SPU_INTERP_VEC_V130 1
#else
#define SPU_INTERP_VEC_V130 0
#endif
#if SPU__FSIMD
/* Pass-7: float->int and fi carry exact scalar fallbacks for NaN/denormal or
 * out-of-range estimate exponents. Keep those rare scalar loops out-of-line so
 * the fast loop holds only the vector path and its guard. On SSE4.1+ the
 * spu_helpers_vec.h v130 redirects are the existing fast paths; mirror them
 * here so behaviour stays bit-identical. */
/* Out-of-line per-lane wrapper: keeps the reference scalar sequence (no SLP
 * lane-vectorization), matching the inlined reference rounding under every
 * MXCSR mode on both GCC and Clang. */
static __attribute__((noinline, unused)) float spu_interp_fi_lane(uint32_t ra, uint32_t rb) {
    return spu_fi_scalar(ra, rb);
}
static __attribute__((noinline, unused)) u128 spu_interp_fi_slow(u128 a, u128 b) {
    u128 r;
    for (int i = 0; i < 4; i++)
        r._f32[i] = spu_interp_fi_lane(a._u32[i], b._u32[i]);
    return r;
}
static inline __attribute__((always_inline, unused)) u128 spu_interp_fi(const u128* pa, const u128* pb) {
#if SPU_INTERP_VEC_V130
    /* Pass-8: take the register-file slots directly. The rare slow fallback
     * reloads the originals from memory instead of forcing the vector fast
     * path to keep a spilled copy live across the guard. B's intermediates are
     * built before loading A so A's live range stays short. */
    const __m128i VB = spu__vi(*pb);
    const __m128i eb = _mm_and_si128(VB, _mm_set1_epi32(0x7F800000));
    const __m128i bad = _mm_or_si128(
        _mm_sub_epi32(eb, _mm_set1_epi32(14 << 23)),
        _mm_sub_epi32(_mm_set1_epi32(244 << 23), eb));
    if (__builtin_expect(_mm_movemask_ps(_mm_castsi128_ps(bad)) != 0, 0))
        return spu_interp_fi_slow(*pa, *pb);
    const __m128 base = _mm_castsi128_ps(_mm_and_si128(VB, _mm_set1_epi32((int)0xFFFFFC00u)));
    const __m128 p2 = _mm_castsi128_ps(_mm_and_si128(
        _mm_sub_epi32(VB, _mm_set1_epi32(13 << 23)),
        _mm_set1_epi32((int)0xFF800000u)));
    const __m128 step = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(VB, _mm_set1_epi32(0x3FF))), p2);
    const __m128i VA = spu__vi(*pa);
    const __m128 y = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(VA, _mm_set1_epi32(0x7FFFF))), _mm_set1_ps(1.0f / 524288.0f));
    __m128 prod = _mm_mul_ps(step, y);
#if defined(__GNUC__)
    __asm__("" : "+x"(prod));
#endif
    return spu__fst(_mm_sub_ps(base, prod));
#elif SPU__NEON
    const uint32x4_t VB = spu__nld_u32(*pb);
    const uint32x4_t eb = vandq_u32(VB, vdupq_n_u32(0x7F800000u));
    const uint32x4_t bad = vorrq_u32(
        vsubq_u32(eb, vdupq_n_u32(14u << 23)),
        vsubq_u32(vdupq_n_u32(244u << 23), eb));
    const int32x2_t mn = vpmin_s32(vget_low_s32(vreinterpretq_s32_u32(bad)),
                                   vget_high_s32(vreinterpretq_s32_u32(bad)));
    if (__builtin_expect(vget_lane_s32(vpmin_s32(mn, mn), 0) < 0, 0))
        return spu_interp_fi_slow(*pa, *pb);
    const float32x4_t base = vreinterpretq_f32_u32(vandq_u32(VB, vdupq_n_u32(0xFFFFFC00u)));
    const float32x4_t p2 = vreinterpretq_f32_u32(vandq_u32(
        vsubq_u32(VB, vdupq_n_u32(13u << 23)), vdupq_n_u32(0xFF800000u)));
    const float32x4_t step = vmulq_f32(
        vcvtq_f32_s32(vreinterpretq_s32_u32(vandq_u32(VB, vdupq_n_u32(0x3FFu)))), p2);
    const uint32x4_t VA = spu__nld_u32(*pa);
    const float32x4_t y = vmulq_f32(
        vcvtq_f32_s32(vreinterpretq_s32_u32(vandq_u32(VA, vdupq_n_u32(0x7FFFFu)))),
        vdupq_n_f32(1.0f / 524288.0f));
    float32x4_t prod = vmulq_f32(step, y);
#if defined(__GNUC__) || defined(__clang__)
    __asm__("" : "+w"(prod));
#endif
    return spu__nst_f32(vsubq_f32(base, prod));
#else
    const __m128i VB = spu__ld128(*pb);
    const __m128i eb = _mm_and_si128(VB, _mm_set1_epi32(0x7F800000));
    const __m128i bad = _mm_or_si128(
        _mm_sub_epi32(eb, _mm_set1_epi32(14 << 23)),
        _mm_sub_epi32(_mm_set1_epi32(244 << 23), eb));
    if (__builtin_expect(_mm_movemask_ps(_mm_castsi128_ps(bad)) != 0, 0))
        return spu_interp_fi_slow(*pa, *pb);
    const __m128 base = _mm_castsi128_ps(_mm_and_si128(VB, _mm_set1_epi32((int)0xFFFFFC00u)));
    const __m128 p2 = _mm_castsi128_ps(_mm_and_si128(
        _mm_sub_epi32(VB, _mm_set1_epi32(13 << 23)),
        _mm_set1_epi32((int)0xFF800000u)));
    const __m128 step = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(VB, _mm_set1_epi32(0x3FF))), p2);
    const __m128i VA = spu__ld128(*pa);
    const __m128 y = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(VA, _mm_set1_epi32(0x7FFFF))), _mm_set1_ps(1.0f / 524288.0f));
    __m128 prod = _mm_mul_ps(step, y);
#if defined(__GNUC__) || defined(__clang__)
    __asm__("" : "+x"(prod));
#endif
    return spu__st128(_mm_castps_si128(_mm_sub_ps(base, prod)));
#endif
}

#if SPU_INTERP_VEC_V130 || SPU__SIMD || SPU__NEON || SPU__SSE2
static __attribute__((noinline, unused)) u128 spu_interp_cflts_slow(u128 a, int i8) {
    u128 r; double f=spu__p2(173-i8); a=spu_xfv(a);
    for(int i=0;i<4;i++){ double v=(double)a._f32[i]*f; if(v>2147483647.0)v=2147483647.0; if(v<-2147483648.0)v=-2147483648.0; r._s32[i]=(int32_t)v; }
    return r;
}
#if SPU_INTERP_VEC_V130 && defined(__AVX2__)
/* Pass-8: the out-of-range RI8 scale branch is rare; keep its AVX2 wide
 * conversion out of the fast loop (like the SSE4.1 scalar fallback) while
 * preserving the exact xfq-clamped semantics, including SPU_XFLOAT=0. */
static __attribute__((noinline, unused)) u128 spu_interp_cflts_wide(u128 a, int i8) {
    const __m128 VA = spu__xfq(spu__fld(a));
    __m256d d = _mm256_mul_pd(_mm256_cvtps_pd(VA), _mm256_set1_pd(spu__p2(173 - i8)));
    d = _mm256_max_pd(_mm256_min_pd(d, _mm256_set1_pd(2147483647.0)),
                      _mm256_set1_pd(-2147483648.0));
    return spu__vo(_mm256_cvttpd_epi32(d));
}
#endif
static inline __attribute__((always_inline, unused)) u128 spu_interp_cflts(const u128* pa, int i8) {
#if SPU_INTERP_VEC_V130
    const __m128 VA = spu__xfq(spu__fld(*pa));
#if defined(SPU_XFLOAT_RUNTIME)
    if (__builtin_expect(_mm_movemask_ps(_mm_cmpunord_ps(VA, VA)) != 0, 0))
        return spu_interp_cflts_slow(*pa, i8);
#endif
    if (__builtin_expect(i8 >= 48 && i8 <= 255, 1)) {
        const __m128 v = (i8 == 173) ? VA : _mm_mul_ps(VA, spu__v_p2f(173 - i8));
        const __m128 ov = _mm_cmpge_ps(v, _mm_set1_ps(2147483648.0f));
        const __m128i r = _mm_cvttps_epi32(v);
        return spu__vo(_mm_blendv_epi8(r, _mm_set1_epi32(0x7FFFFFFF), _mm_castps_si128(ov)));
    }
#if defined(__AVX2__)
    return spu_interp_cflts_wide(*pa, i8);
#else
    return spu_interp_cflts_slow(*pa, i8);
#endif
#elif SPU__NEON
    float32x4_t VA = spu__nld_f32(*pa);
    if (spu__xfloat_on()) VA = spu__xfvq(VA);
    if (__builtin_expect(vminvq_u32(vceqq_f32(VA, VA)) == 0xFFFFFFFFu, 1)) {
        const float64x2_t sc = vdupq_n_f64(spu__p2(173 - i8));
        const float64x2_t mx = vdupq_n_f64(2147483647.0);
        const float64x2_t mn = vdupq_n_f64(-2147483648.0);
        const float64x2_t d0 = vmaxq_f64(vminq_f64(vmulq_f64(vcvt_f64_f32(vget_low_f32(VA)), sc), mx), mn);
        const float64x2_t d1 = vmaxq_f64(vminq_f64(vmulq_f64(vcvt_f64_f32(vget_high_f32(VA)), sc), mx), mn);
        return spu__nst_s32(vcombine_s32(vmovn_s64(vcvtq_s64_f64(d0)),
                                         vmovn_s64(vcvtq_s64_f64(d1))));
    }
    return spu_interp_cflts_slow(*pa, i8);
#else
    __m128 VA = spu__fld(*pa);
    if (spu__xfloat_on()) VA = spu__xfvq(VA);
    if (__builtin_expect(_mm_movemask_ps(_mm_cmpunord_ps(VA, VA)) == 0, 1)) {
        const double sc = spu__p2(173 - i8);
#if defined(__AVX2__)
        __m256d d = _mm256_mul_pd(_mm256_cvtps_pd(VA), _mm256_set1_pd(sc));
        d = _mm256_max_pd(_mm256_min_pd(d, _mm256_set1_pd(2147483647.0)),
                          _mm256_set1_pd(-2147483648.0));
        return spu__st128(_mm256_cvttpd_epi32(d));
#else
        const __m128d mx = _mm_set1_pd(2147483647.0), mn = _mm_set1_pd(-2147483648.0);
        __m128d d0 = _mm_mul_pd(_mm_cvtps_pd(VA), _mm_set1_pd(sc));
        __m128d d1 = _mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(VA, VA)), _mm_set1_pd(sc));
        d0 = _mm_max_pd(_mm_min_pd(d0, mx), mn);
        d1 = _mm_max_pd(_mm_min_pd(d1, mx), mn);
        return spu__st128(_mm_unpacklo_epi64(_mm_cvttpd_epi32(d0), _mm_cvttpd_epi32(d1)));
#endif
    }
    return spu_interp_cflts_slow(*pa, i8);
#endif
}

static __attribute__((noinline, unused)) u128 spu_interp_cfltu_slow(u128 a, int i8) {
    u128 r; double f=spu__p2(173-i8); a=spu_xfv(a);
    for(int i=0;i<4;i++){ double v=(double)a._f32[i]*f; if(v<0)v=0; if(v>4294967295.0)v=4294967295.0; r._u32[i]=(uint32_t)v; }
    return r;
}
#if SPU_INTERP_VEC_V130 && defined(__AVX2__)
static __attribute__((noinline, unused)) u128 spu_interp_cfltu_wide(u128 a, int i8) {
    const __m128 VA = spu__xfq(spu__fld(a));
    __m256d d = _mm256_mul_pd(_mm256_cvtps_pd(VA), _mm256_set1_pd(spu__p2(173 - i8)));
    const __m256d p231 = _mm256_set1_pd(2147483648.0);
    d = _mm256_max_pd(_mm256_min_pd(d, _mm256_set1_pd(4294967295.0)), _mm256_setzero_pd());
    const __m256d hi = _mm256_cmp_pd(d, p231, _CMP_GE_OQ);
    const __m256d d_adj = _mm256_sub_pd(d, _mm256_and_pd(hi, p231));
    const __m128i hm = _mm_and_si128(_mm256_cvtpd_epi32(_mm256_and_pd(hi, _mm256_set1_pd(1.0))), _mm_set1_epi32(1));
    return spu__vo(_mm_xor_si128(_mm256_cvttpd_epi32(d_adj), _mm_slli_epi32(hm, 31)));
}
#endif
static inline __attribute__((always_inline, unused)) u128 spu_interp_cfltu(const u128* pa, int i8) {
#if SPU_INTERP_VEC_V130
    const __m128 VA = spu__xfq(spu__fld(*pa));
#if defined(SPU_XFLOAT_RUNTIME)
    if (__builtin_expect(_mm_movemask_ps(_mm_cmpunord_ps(VA, VA)) != 0, 0))
        return spu_interp_cfltu_slow(*pa, i8);
#endif
    if (__builtin_expect(i8 >= 48 && i8 <= 255, 1)) {
        const __m128 v = (i8 == 173) ? VA : _mm_mul_ps(VA, spu__v_p2f(173 - i8));
        const __m128 p231 = _mm_set1_ps(2147483648.0f);
        const __m128 hi = _mm_cmpge_ps(v, p231);
        const __m128 ov = _mm_cmpge_ps(v, _mm_set1_ps(4294967296.0f));
        const __m128 v_adj = _mm_max_ps(_mm_sub_ps(v, _mm_and_ps(hi, p231)), _mm_setzero_ps());
        __m128i r = _mm_xor_si128(_mm_cvttps_epi32(v_adj),
                                  _mm_and_si128(_mm_castps_si128(hi), _mm_set1_epi32((int)0x80000000u)));
        return spu__vo(_mm_or_si128(r, _mm_castps_si128(ov)));
    }
#if defined(__AVX2__)
    return spu_interp_cfltu_wide(*pa, i8);
#else
    return spu_interp_cfltu_slow(*pa, i8);
#endif
#elif SPU__NEON
    float32x4_t VA = spu__nld_f32(*pa);
    if (spu__xfloat_on()) VA = spu__xfvq(VA);
    if (__builtin_expect(vminvq_u32(vceqq_f32(VA, VA)) == 0xFFFFFFFFu, 1)) {
        const float64x2_t sc = vdupq_n_f64(spu__p2(173 - i8));
        const float64x2_t mx = vdupq_n_f64(4294967295.0);
        const float64x2_t z = vdupq_n_f64(0.0);
        const float64x2_t d0 = vmaxq_f64(vminq_f64(vmulq_f64(vcvt_f64_f32(vget_low_f32(VA)), sc), mx), z);
        const float64x2_t d1 = vmaxq_f64(vminq_f64(vmulq_f64(vcvt_f64_f32(vget_high_f32(VA)), sc), mx), z);
        return spu__nst_u32(vcombine_u32(vmovn_u64(vcvtq_u64_f64(d0)),
                                         vmovn_u64(vcvtq_u64_f64(d1))));
    }
    return spu_interp_cfltu_slow(*pa, i8);
#else
    __m128 VA = spu__fld(*pa);
    if (spu__xfloat_on()) VA = spu__xfvq(VA);
    if (__builtin_expect(_mm_movemask_ps(_mm_cmpunord_ps(VA, VA)) == 0, 1)) {
        const double sc = spu__p2(173 - i8);
#if defined(__AVX2__)
        __m256d d = _mm256_mul_pd(_mm256_cvtps_pd(VA), _mm256_set1_pd(sc));
        d = _mm256_max_pd(_mm256_min_pd(d, _mm256_set1_pd(4294967295.0)), _mm256_setzero_pd());
        const __m256d p231 = _mm256_set1_pd(2147483648.0);
        const __m256d hi = _mm256_cmp_pd(d, p231, _CMP_GE_OQ);
        const __m256d adj = _mm256_sub_pd(d, _mm256_and_pd(hi, p231));
        const __m128i hm = _mm_and_si128(_mm256_cvtpd_epi32(_mm256_and_pd(hi, _mm256_set1_pd(1.0))),
                                         _mm_set1_epi32(1));
        return spu__st128(_mm_xor_si128(_mm256_cvttpd_epi32(adj), _mm_slli_epi32(hm, 31)));
#else
        const __m128d mx = _mm_set1_pd(4294967295.0), z = _mm_setzero_pd();
        const __m128d p231 = _mm_set1_pd(2147483648.0);
        __m128d d0 = _mm_mul_pd(_mm_cvtps_pd(VA), _mm_set1_pd(sc));
        __m128d d1 = _mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(VA, VA)), _mm_set1_pd(sc));
        d0 = _mm_max_pd(_mm_min_pd(d0, mx), z);
        d1 = _mm_max_pd(_mm_min_pd(d1, mx), z);
        const __m128d h0 = _mm_cmpge_pd(d0, p231), h1 = _mm_cmpge_pd(d1, p231);
        __m128i r0 = _mm_cvttpd_epi32(_mm_sub_pd(d0, _mm_and_pd(h0, p231)));
        __m128i r1 = _mm_cvttpd_epi32(_mm_sub_pd(d1, _mm_and_pd(h1, p231)));
        const __m128i sgn = _mm_set1_epi32((int)0x80000000u);
        const __m128i m0 = _mm_and_si128(
            _mm_shuffle_epi32(_mm_castpd_si128(h0), _MM_SHUFFLE(0, 0, 2, 0)), sgn);
        const __m128i m1 = _mm_and_si128(
            _mm_shuffle_epi32(_mm_castpd_si128(h1), _MM_SHUFFLE(0, 0, 2, 0)), sgn);
        r0 = _mm_xor_si128(r0, m0);
        r1 = _mm_xor_si128(r1, m1);
        return spu__st128(_mm_unpacklo_epi64(r0, r1));
#endif
    }
    return spu_interp_cfltu_slow(*pa, i8);
#endif
}
#else
/* Default SSE2 keeps the compact inline scalar fallback (the out-of-line call
 * would add loop-state spills on that build for only ~17B/op saved). */
#define spu_interp_cflts(pa, i8) spu_cflts(*(pa), (i8))
#define spu_interp_cfltu(pa, i8) spu_cfltu(*(pa), (i8))
#endif
#else
#define spu_interp_fi(pa, pb)    spu_fi(*(pa), *(pb))
#define spu_interp_cflts(pa, i8) spu_cflts(*(pa), (i8))
#define spu_interp_cfltu(pa, i8) spu_cfltu(*(pa), (i8))
#endif
/* Pass-7: the estimate kernels (vector table lookups on SSSE3+/NEON, scalar
 * LUT loops on default SSE2) are large and comparatively rare; keep them
 * out-of-line so they do not inflate the fast loop/register pressure. */
static __attribute__((noinline, unused)) u128 spu_interp_frest(u128 a) { return spu_frest(a); }
static __attribute__((noinline, unused)) u128 spu_interp_frsqest(u128 a) { return spu_frsqest(a); }

static uint32_t spu_interp_run_until_fast(spu_context* ctx, uint32_t start_lsa, uint32_t stop_lsa) {
    spu_interp_probe_init();
    if (__builtin_expect((g_spu_ls_watch_n | g_spu_ls_probe | g_spu_smc_watch) != 0, 0))
        return spu_interp_run_until_impl(ctx, start_lsa, stop_lsa);
    uint32_t pc = start_lsa & 0x3FFFCu;
    const uint32_t stop_cmp = stop_lsa ? stop_lsa : 0xFFFFFFFFu;
    ctx->pc = pc;
    ctx->status = SPU_STATUS_RUNNING;
    uint64_t steps = 0;
    uint8_t* const ls = ctx->ls;
    uint32_t gen = __atomic_load_n(&g_spu_fn_reg_gen, __ATOMIC_RELAXED);
    if (__builtin_expect(t_spu_dc_gen != gen, 0)) {
        memset(t_spu_dc, 0, sizeof(t_spu_dc));
        t_spu_dc_gen = gen;
    }
    spu_dc_ent* const dc = t_spu_dc;

#if (defined(__GNUC__) || defined(__clang__)) && !defined(SPU_INTERP_NO_CGOTO)
    char* const gprb = (char*)ctx->gpr;
    /* Wave 45A: compact computed-goto threaded dispatch (each hot opcode predicts its
     * own successor in Zen 2's BTB/ITTAGE; cold/rare ops fall through to op_cold). */
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Winitializer-overrides"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Woverride-init"
#endif
    static const void* const s_disp[SPU_OP_COUNT + SPU_DC_SHUFB_SAME] = {
        [0 ... SPU_OP_COUNT - 1] = &&op_cold,
        [SPU_il] = &&op_il, [SPU_ilh] = &&op_ilh, [SPU_ilhu] = &&op_ilhu, [SPU_ila] = &&op_ila,
        [SPU_iohl] = &&op_iohl, [SPU_fsmbi] = &&op_fsmbi,
        [SPU_lqd] = &&op_lqd, [SPU_lqx] = &&op_lqx, [SPU_lqa] = &&op_lqa, [SPU_lqr] = &&op_lqr,
        [SPU_stqd] = &&op_stqd, [SPU_stqx] = &&op_stqx, [SPU_stqa] = &&op_stqa, [SPU_stqr] = &&op_stqr,
        [SPU_a] = &&op_a, [SPU_ai] = &&op_ai, [SPU_sf] = &&op_sf, [SPU_sfi] = &&op_sfi,
        [SPU_ah] = &&op_ah, [SPU_ahi] = &&op_ahi, [SPU_sfh] = &&op_sfh, [SPU_sfhi] = &&op_sfhi,
        [SPU_addx] = &&op_addx, [SPU_sfx] = &&op_sfx, [SPU_cg] = &&op_cg, [SPU_cgx] = &&op_cgx,
        [SPU_bg] = &&op_bg, [SPU_bgx] = &&op_bgx,
        [SPU_mpyi] = &&op_mpyi, [SPU_mpyui] = &&op_mpyui, [SPU_mpy] = &&op_mpy, [SPU_mpyu] = &&op_mpyu,
        [SPU_mpya] = &&op_mpya, [SPU_mpys] = &&op_mpys, [SPU_mpyh] = &&op_mpyh, [SPU_mpyhh] = &&op_mpyhh,
        [SPU_mpyhhu] = &&op_mpyhhu,
        /* mpyhha/mpyhhau, bit-level quadword shifts, rotate-mask-byte,
         * register gen-controls, fesd/frds and gbb/gbh are rare enough to share
         * the out-of-line cold step: keeps the hot dispatch loop compact. */
        [SPU_and] = &&op_and, [SPU_or] = &&op_or, [SPU_xor] = &&op_xor, [SPU_andc] = &&op_andc,
        [SPU_nand] = &&op_nand, [SPU_nor] = &&op_nor, [SPU_orc] = &&op_orc, [SPU_eqv] = &&op_eqv,
        [SPU_andi] = &&op_andi, [SPU_ori] = &&op_ori, [SPU_xori] = &&op_xori,
        [SPU_andbi] = &&op_andbi, [SPU_andhi] = &&op_andhi, [SPU_orbi] = &&op_orbi, [SPU_orhi] = &&op_orhi,
        [SPU_xorbi] = &&op_xorbi, [SPU_xorhi] = &&op_xorhi, [SPU_orx] = &&op_orx,
        [SPU_ceq] = &&op_ceq, [SPU_ceqi] = &&op_ceqi, [SPU_cgt] = &&op_cgt, [SPU_cgti] = &&op_cgti,
        [SPU_clgt] = &&op_clgt, [SPU_clgti] = &&op_clgti,
        [SPU_ceqb] = &&op_ceqb, [SPU_ceqh] = &&op_ceqh, [SPU_ceqbi] = &&op_ceqbi, [SPU_ceqhi] = &&op_ceqhi,
        [SPU_cgtb] = &&op_cgtb, [SPU_cgth] = &&op_cgth, [SPU_cgtbi] = &&op_cgtbi, [SPU_cgthi] = &&op_cgthi,
        [SPU_clgtb] = &&op_clgtb, [SPU_clgth] = &&op_clgth, [SPU_clgtbi] = &&op_clgtbi, [SPU_clgthi] = &&op_clgthi,
        [SPU_shl] = &&op_shl, [SPU_shli] = &&op_shli, [SPU_rot] = &&op_rot, [SPU_roti] = &&op_roti,
        [SPU_rotm] = &&op_rotm, [SPU_rotmi] = &&op_rotmi, [SPU_rotma] = &&op_rotma, [SPU_rotmai] = &&op_rotmai,
        [SPU_shlh] = &&op_shlh, [SPU_shlhi] = &&op_shlhi, [SPU_roth] = &&op_roth, [SPU_rothi] = &&op_rothi,
        [SPU_rothm] = &&op_rothm, [SPU_rothmi] = &&op_rothmi, [SPU_rotmah] = &&op_rotmah, [SPU_rotmahi] = &&op_rotmahi,
        [SPU_shlqby] = &&op_shlqby, [SPU_shlqbyi] = &&op_shlqbyi,
        [SPU_rotqby] = &&op_rotqby, [SPU_rotqbyi] = &&op_rotqbyi, [SPU_rotqmbyi] = &&op_rotqmbyi,
        [SPU_shlqbybi] = &&op_shlqbybi, [SPU_rotqbybi] = &&op_rotqbybi,
        [SPU_selb] = &&op_selb, [SPU_shufb] = &&op_shufb,
        [SPU_fsm] = &&op_fsm, [SPU_fsmb] = &&op_fsmb, [SPU_fsmh] = &&op_fsmh,
        [SPU_gb] = &&op_gb,
        [SPU_clz] = &&op_clz, [SPU_cntb] = &&op_cntb,
        [SPU_absdb] = &&op_absdb, [SPU_avgb] = &&op_avgb, [SPU_sumb] = &&op_sumb,
        [SPU_cbd] = &&op_cbd, [SPU_chd] = &&op_chd, [SPU_cwd] = &&op_cwd, [SPU_cdd] = &&op_cdd,
        [SPU_xsbh] = &&op_xsbh, [SPU_xshw] = &&op_xshw, [SPU_xswd] = &&op_xswd,
        [SPU_fa] = &&op_fa, [SPU_fs] = &&op_fs, [SPU_fm] = &&op_fm,
        [SPU_fma] = &&op_fma, [SPU_fms] = &&op_fms, [SPU_fnms] = &&op_fnms,
        [SPU_fcgt] = &&op_fcgt, [SPU_fceq] = &&op_fceq, [SPU_fcmgt] = &&op_fcmgt, [SPU_fcmeq] = &&op_fcmeq,
        [SPU_cflts] = &&op_cflts, [SPU_cfltu] = &&op_cfltu, [SPU_csflt] = &&op_csflt, [SPU_cuflt] = &&op_cuflt,
        [SPU_frest] = &&op_frest, [SPU_frsqest] = &&op_frsqest,
        [SPU_fi] = &&op_fi,
        [SPU_nop] = &&op_nop, [SPU_lnop] = &&op_nop, [SPU_hbr] = &&op_nop, [SPU_hbra] = &&op_nop, [SPU_hbrr] = &&op_nop,
        [SPU_sync] = &&op_nop, [SPU_dsync] = &&op_nop, [SPU_mtspr] = &&op_nop, [SPU_mfspr] = &&op_nop,
        [SPU_fscrrd] = &&op_nop, [SPU_fscrwr] = &&op_nop,
        [SPU_br] = &&op_br, [SPU_bra] = &&op_br, [SPU_brsl] = &&op_brsl, [SPU_brasl] = &&op_brsl,
        [SPU_brz] = &&op_brz, [SPU_brnz] = &&op_brnz, [SPU_brhz] = &&op_brhz, [SPU_brhnz] = &&op_brhnz,
        [SPU_bi] = &&op_bi, [SPU_bisl] = &&op_bisl, [SPU_biz] = &&op_biz, [SPU_binz] = &&op_binz,
        [SPU_bihz] = &&op_bihz, [SPU_bihnz] = &&op_bihnz,
        [SPU_wrch] = &&op_wrch, [SPU_rdch] = &&op_rdch, [SPU_rchcnt] = &&op_rchcnt,
#if SPU_DC_SHUFB_SAME
        [SPU_DC_OP_SHUFB_SAME] = &&op_shufb_same,
#endif
    };
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    const spu_dc_ent* ce;
#define CG_LBL2(p, l) p##l
#define CG_LBL(p, l) CG_LBL2(p, l)
#define CG_FETCH() do { \
        const uint32_t _insn = spu_fetch_raw32(ls, pc); \
        ce = SPU_DC_PTR(dc, pc); \
        const uint32_t _tag = ce->tag_flags; \
        const uint32_t _diff = _tag ^ SPU_DC_TOK(pc); \
        if (__builtin_expect((_diff | (ce->insn ^ _insn)) != 0u, 0)) goto cg_cold; \
        if (__builtin_expect(pc == stop_cmp, 0)) goto cg_stop; \
        steps++; \
        goto *s_disp[ce->op]; \
    } while (0)
/* Clang gives each hot opcode its own successor prediction site (duplicated
 * fetch). GCC tail-merges those fetches anyway and at this opcode count can
 * give up on merging, bloating the loop past L1i; an explicit shared fetch
 * site keeps GCC's footprint ~16 KiB. Less-hot opcodes use the shared site on
 * both compilers so adding dispatch coverage stays compact. */
#if defined(__clang__)
#define CG_NEXT() do { pc += 4; CG_FETCH(); } while (0)
#define CG_JUMP(x) do { pc = (x); CG_FETCH(); } while (0)
#define CG_NEXT_SHARED() do { pc += 4; goto cg_fetch_shared; } while (0)
#define CG_JUMP_SHARED(x) do { pc = (x); goto cg_fetch_shared; } while (0)
#else
#define CG_NEXT() do { pc += 4; goto cg_fetch_shared; } while (0)
#define CG_JUMP(x) do { pc = (x); goto cg_fetch_shared; } while (0)
#define CG_NEXT_SHARED() CG_NEXT()
#define CG_JUMP_SHARED(x) CG_JUMP((x))
#endif
#define CG_REG(k) (*(u128*)(gprb + (size_t)(k) * 8u))
#define CG_A  CG_REG(ce->ra)
#define CG_B  CG_REG(ce->rb)
#define CG_T  CG_REG(ce->rt)
#define CG_RC CG_REG(ce->rc)
#define CG_I  (ce->u.imm)
#define CG_TG (ce->u.tgt)

cg_top:
cg_fetch_shared:
    CG_FETCH();
op_il:      CG_T = spu_splat_u32((uint32_t)(int32_t)CG_I); CG_NEXT();
op_ilh:     CG_T = spu_ilh((uint16_t)CG_I); CG_NEXT();
op_ilhu:    CG_T = spu_splat_u32((uint32_t)CG_I << 16); CG_NEXT();
op_ila:     CG_T = spu_splat_u32((uint32_t)CG_I & 0x3FFFFu); CG_NEXT();
op_iohl:    CG_T = spu_ori(CG_T, (int32_t)((uint32_t)CG_I & 0xFFFFu)); CG_NEXT();
op_fsmbi:   CG_T = spu_fsmbi(CG_I); CG_NEXT();
/* LS diagnostic probes (watch/lowread/smc) are serviced by the slow loop; this loop
 * only runs probe-free. The one per-access check kept is the image-2 WWS code-buffer
 * write probe at aligned LS 0x1320: one masked compare, no global load. */
#define CG_LS_RD(addr) spu_fast_ls_rd(ls, (addr))
#define CG_LS_RD_TGT(addr) spu_fast_ls_rd_aligned(ls, (addr))
#define CG_LS_WR(addr, val) do { \
    const uint32_t _lsa = (addr); \
    if (__builtin_expect((_lsa & (SPU_LS_MASK & ~0xFu)) == 0x1320u, 0)) { \
        ctx->pc = pc; spu_ls_write128(ctx, _lsa, (val)); \
    } else { \
        spu_fast_ls_wr(ls, _lsa, (val)); \
    } \
} while (0)
#define CG_LS_WR_TGT(addr, val) do { \
    const uint32_t _lsa = (addr); \
    if (__builtin_expect(_lsa == 0x1320u, 0)) { \
        ctx->pc = pc; spu_ls_write128(ctx, _lsa, (val)); \
    } else { \
        spu_fast_ls_wr_aligned(ls, _lsa, (val)); \
    } \
} while (0)
op_lqd:     CG_T = CG_LS_RD(CG_A._u32[0] + (uint32_t)CG_I); CG_NEXT();
op_lqx:     CG_T = CG_LS_RD(CG_A._u32[0] + CG_B._u32[0]); CG_NEXT();
op_lqa:
op_lqr:     CG_T = CG_LS_RD_TGT(CG_TG); CG_NEXT();
op_stqd:    CG_LS_WR(CG_A._u32[0] + (uint32_t)CG_I, CG_T); CG_NEXT();
op_stqx:    CG_LS_WR(CG_A._u32[0] + CG_B._u32[0], CG_T); CG_NEXT();
op_stqa:
op_stqr:    CG_LS_WR_TGT(CG_TG, CG_T); CG_NEXT();
#undef CG_LS_RD
#undef CG_LS_RD_TGT
#undef CG_LS_WR
#undef CG_LS_WR_TGT
op_a:       CG_T = spu_a(CG_A, CG_B); CG_NEXT();
op_ai:      CG_T = spu_ai(CG_A, CG_I); CG_NEXT();
op_sf:      CG_T = spu_sf(CG_A, CG_B); CG_NEXT();
op_sfi:     CG_T = spu_sfi(CG_A, CG_I); CG_NEXT();
op_ah:      CG_T = spu_ah(CG_A, CG_B); CG_NEXT();
op_ahi:     CG_T = spu_ahi(CG_A, CG_I); CG_NEXT();
op_sfh:     CG_T = spu_sfh(CG_A, CG_B); CG_NEXT();
op_sfhi:    CG_T = spu_sfhi(CG_A, CG_I); CG_NEXT();
op_mpyi:    CG_T = spu_mpyi(CG_A, CG_I); CG_NEXT();
op_mpy:     CG_T = spu_mpy(CG_A, CG_B); CG_NEXT();
op_mpyu:    CG_T = spu_mpyu(CG_A, CG_B); CG_NEXT();
op_mpya:    CG_RC = spu_mpya(CG_A, CG_B, CG_T); CG_NEXT();
op_and:     CG_T = spu_and(CG_A, CG_B); CG_NEXT();
op_or:      CG_T = spu_or(CG_A, CG_B); CG_NEXT();
op_xor:     CG_T = spu_xor(CG_A, CG_B); CG_NEXT();
op_andc:    CG_T = spu_andc(CG_A, CG_B); CG_NEXT();
op_andi:    CG_T = spu_andi(CG_A, CG_I); CG_NEXT();
op_ori:     CG_T = spu_ori(CG_A, CG_I); CG_NEXT();
op_xori:    CG_T = spu_xori(CG_A, CG_I); CG_NEXT();
op_ceq:     CG_T = spu_ceq(CG_A, CG_B); CG_NEXT();
op_ceqi:    CG_T = spu_ceqi(CG_A, CG_I); CG_NEXT();
op_cgt:     CG_T = spu_cgt(CG_A, CG_B); CG_NEXT();
op_cgti:    CG_T = spu_cgti(CG_A, CG_I); CG_NEXT();
op_clgt:    CG_T = spu_clgt(CG_A, CG_B); CG_NEXT();
op_clgti:   CG_T = spu_clgti(CG_A, CG_I); CG_NEXT();
op_shl:     CG_T = spu_interp_shl(CG_A, CG_B); CG_NEXT();
op_shli:    CG_T = spu_shli(CG_A, CG_I); CG_NEXT();
op_rot:     CG_T = spu_rot(CG_A, CG_B); CG_NEXT();
op_roti:    CG_T = spu_roti(CG_A, CG_I); CG_NEXT();
op_rotm:    CG_T = spu_interp_rotm(CG_A, CG_B); CG_NEXT();
op_rotmi:   CG_T = spu_rotmi(CG_A, CG_I); CG_NEXT();
op_rotma:   CG_T = spu_interp_rotma(CG_A, CG_B); CG_NEXT();
op_rotmai:  CG_T = spu_rotmai(CG_A, CG_I); CG_NEXT();
op_shlqby:  CG_T = spu_interp_shlqby(CG_A, CG_B); CG_NEXT();
op_shlqbyi: CG_T = spu_interp_shlqbyi(CG_A, CG_I); CG_NEXT();
op_rotqby:  CG_T = spu_interp_rotqby(CG_A, CG_B); CG_NEXT();
op_rotqbyi: CG_T = spu_interp_rotqbyi(CG_A, CG_I); CG_NEXT();
op_rotqmbyi:CG_T = spu_interp_rotqmbyi(CG_A, CG_I); CG_NEXT();
op_selb:    CG_RC = spu_selb(CG_A, CG_B, CG_T); CG_NEXT();
op_shufb:   CG_RC = spu_interp_shufb(CG_A, CG_B, CG_T); CG_NEXT();
#if SPU_DC_SHUFB_SAME
op_shufb_same: CG_RC = spu_interp_shufb_same(CG_A, CG_T); CG_NEXT();
#endif
op_cbd:     CG_T = spu_cbd(CG_A, CG_I); CG_NEXT();
op_chd:     CG_T = spu_chd(CG_A, CG_I); CG_NEXT();
op_cwd:     CG_T = spu_cwd(CG_A, CG_I); CG_NEXT();
op_cdd:     CG_T = spu_cdd(CG_A, CG_I); CG_NEXT();
op_fa:      CG_T = spu_fa(CG_A, CG_B); CG_NEXT();
op_fs:      CG_T = spu_fs(CG_A, CG_B); CG_NEXT();
op_fm:      CG_T = spu_fm(CG_A, CG_B); CG_NEXT();
op_fma:     CG_RC = spu_interp_fma(CG_A, CG_B, CG_T); CG_NEXT();
op_fms:     CG_RC = spu_interp_fms(CG_A, CG_B, CG_T); CG_NEXT();
op_fnms:    CG_RC = spu_interp_fnms(CG_A, CG_B, CG_T); CG_NEXT();
op_fcgt:    CG_T = spu_fcgt(CG_A, CG_B); CG_NEXT();
op_fceq:    CG_T = spu_fceq(CG_A, CG_B); CG_NEXT();
op_fcmgt:   CG_T = spu_fcmgt(CG_A, CG_B); CG_NEXT();
op_fcmeq:   CG_T = spu_fcmeq(CG_A, CG_B); CG_NEXT();
op_cflts:   CG_T = spu_interp_cflts(&CG_A, CG_I); CG_NEXT();
op_cfltu:   CG_T = spu_interp_cfltu(&CG_A, CG_I); CG_NEXT();
op_csflt:   CG_T = spu_csflt(CG_A, CG_I); CG_NEXT();
op_cuflt:   CG_T = spu_cuflt(CG_A, CG_I); CG_NEXT();
op_nop:     CG_NEXT();
op_br:      CG_JUMP(CG_TG);
op_brsl:    CG_T = spu_link(pc + 4); CG_JUMP(CG_TG);
op_brz:     CG_JUMP((CG_T._u32[0] == 0u) ? CG_TG : (pc + 4));
op_brnz:    CG_JUMP((CG_T._u32[0] != 0u) ? CG_TG : (pc + 4));
op_brhz:    CG_JUMP(((CG_T._u32[0] & 0xFFFFu) == 0u) ? CG_TG : (pc + 4));
op_brhnz:   CG_JUMP(((CG_T._u32[0] & 0xFFFFu) != 0u) ? CG_TG : (pc + 4));
op_bi:      CG_JUMP(CG_A._u32[0] & 0x3FFFCu);
op_bisl:    { const uint32_t _t = CG_A._u32[0] & 0x3FFFCu; CG_T = spu_link(pc + 4); CG_JUMP(_t); }
op_biz:     CG_JUMP((CG_T._u32[0] == 0u) ? (CG_A._u32[0] & 0x3FFFCu) : (pc + 4));
op_binz:    CG_JUMP((CG_T._u32[0] != 0u) ? (CG_A._u32[0] & 0x3FFFCu) : (pc + 4));
/* Extended arithmetic / logic / compares / shifts / bit ops. These use the
 * shared fetch site so adding coverage does not duplicate the decoder check
 * and indirect dispatch on every opcode. */
op_addx:    CG_T = spu_addx(CG_A, CG_B, CG_T); CG_NEXT_SHARED();
op_sfx:     CG_T = spu_sfx(CG_A, CG_B, CG_T); CG_NEXT_SHARED();
op_cg:      CG_T = spu_cg(CG_A, CG_B); CG_NEXT_SHARED();
op_cgx:     CG_T = spu_cgx(CG_A, CG_B, CG_T); CG_NEXT_SHARED();
op_bg:      CG_T = spu_bg(CG_A, CG_B); CG_NEXT_SHARED();
op_bgx:     CG_T = spu_bgx(CG_A, CG_B, CG_T); CG_NEXT_SHARED();
op_mpyui:   CG_T = spu_mpyui(CG_A, CG_I); CG_NEXT_SHARED();
op_mpys:    CG_T = spu_mpys(CG_A, CG_B); CG_NEXT_SHARED();
op_mpyh:    CG_T = spu_mpyh(CG_A, CG_B); CG_NEXT_SHARED();
op_mpyhh:   CG_T = spu_mpyhh(CG_A, CG_B); CG_NEXT_SHARED();
op_mpyhhu:  CG_T = spu_mpyhhu(CG_A, CG_B); CG_NEXT_SHARED();
op_nand:    CG_T = spu_nand(CG_A, CG_B); CG_NEXT_SHARED();
op_nor:     CG_T = spu_nor(CG_A, CG_B); CG_NEXT_SHARED();
op_orc:     CG_T = spu_orc(CG_A, CG_B); CG_NEXT_SHARED();
op_eqv:     CG_T = spu_eqv(CG_A, CG_B); CG_NEXT_SHARED();
op_andbi:   CG_T = spu_andbi(CG_A, CG_I); CG_NEXT_SHARED();
op_andhi:   CG_T = spu_andhi(CG_A, CG_I); CG_NEXT_SHARED();
op_orbi:    CG_T = spu_orbi(CG_A, CG_I); CG_NEXT_SHARED();
op_orhi:    CG_T = spu_orhi(CG_A, CG_I); CG_NEXT_SHARED();
op_xorbi:   CG_T = spu_xorbi(CG_A, CG_I); CG_NEXT_SHARED();
op_xorhi:   CG_T = spu_xorhi(CG_A, CG_I); CG_NEXT_SHARED();
op_orx:     CG_T = spu_orx(CG_A); CG_NEXT_SHARED();
op_ceqb:    CG_T = spu_ceqb(CG_A, CG_B); CG_NEXT_SHARED();
op_ceqh:    CG_T = spu_ceqh(CG_A, CG_B); CG_NEXT_SHARED();
op_ceqbi:   CG_T = spu_ceqbi(CG_A, CG_I); CG_NEXT_SHARED();
op_ceqhi:   CG_T = spu_ceqhi(CG_A, CG_I); CG_NEXT_SHARED();
op_cgtb:    CG_T = spu_cgtb(CG_A, CG_B); CG_NEXT_SHARED();
op_cgth:    CG_T = spu_cgth(CG_A, CG_B); CG_NEXT_SHARED();
op_cgtbi:   CG_T = spu_cgtbi(CG_A, CG_I); CG_NEXT_SHARED();
op_cgthi:   CG_T = spu_cgthi(CG_A, CG_I); CG_NEXT_SHARED();
op_clgtb:   CG_T = spu_clgtb(CG_A, CG_B); CG_NEXT_SHARED();
op_clgth:   CG_T = spu_clgth(CG_A, CG_B); CG_NEXT_SHARED();
op_clgtbi:  CG_T = spu_clgtbi(CG_A, CG_I); CG_NEXT_SHARED();
op_clgthi:  CG_T = spu_clgthi(CG_A, CG_I); CG_NEXT_SHARED();
op_shlh:    CG_T = spu_interp_shlh(CG_A, CG_B); CG_NEXT_SHARED();
op_shlhi:   CG_T = spu_shlhi(CG_A, CG_I); CG_NEXT_SHARED();
op_roth:    CG_T = spu_interp_roth(CG_A, CG_B); CG_NEXT_SHARED();
op_rothi:   CG_T = spu_rothi(CG_A, CG_I); CG_NEXT_SHARED();
op_rothm:   CG_T = spu_interp_rothm(CG_A, CG_B); CG_NEXT_SHARED();
op_rothmi:  CG_T = spu_rothmi(CG_A, CG_I); CG_NEXT_SHARED();
op_rotmah:  CG_T = spu_interp_rothma(CG_A, CG_B); CG_NEXT_SHARED();
op_rotmahi: CG_T = spu_rotmahi(CG_A, CG_I); CG_NEXT_SHARED();
op_shlqbybi:CG_T = spu_interp_shlqbybi(CG_A, CG_B); CG_NEXT_SHARED();
op_rotqbybi:CG_T = spu_interp_rotqbybi(CG_A, CG_B); CG_NEXT_SHARED();
op_fsm:     CG_T = spu_fsm(CG_A); CG_NEXT_SHARED();
op_fsmb:    CG_T = spu_fsmb(CG_A); CG_NEXT_SHARED();
op_fsmh:    CG_T = spu_fsmh(CG_A); CG_NEXT_SHARED();
op_gb:      CG_T = spu_gb(CG_A); CG_NEXT_SHARED();
op_clz:     CG_T = spu_clz(CG_A); CG_NEXT_SHARED();
op_cntb:    CG_T = spu_cntb(CG_A); CG_NEXT_SHARED();
op_absdb:   CG_T = spu_absdb(CG_A, CG_B); CG_NEXT_SHARED();
op_avgb:    CG_T = spu_avgb(CG_A, CG_B); CG_NEXT_SHARED();
op_sumb:    CG_T = spu_sumb(CG_A, CG_B); CG_NEXT_SHARED();
op_xsbh:    CG_T = spu_xsbh(CG_A); CG_NEXT_SHARED();
op_xshw:    CG_T = spu_xshw(CG_A); CG_NEXT_SHARED();
op_xswd:    CG_T = spu_xswd(CG_A); CG_NEXT_SHARED();
op_fi:      CG_T = spu_interp_fi(&CG_A, &CG_B); CG_NEXT_SHARED();
op_bihz:    CG_JUMP_SHARED(((CG_T._u32[0] & 0xFFFFu) == 0u) ? (CG_A._u32[0] & 0x3FFFCu) : (pc + 4));
op_bihnz:   CG_JUMP_SHARED(((CG_T._u32[0] & 0xFFFFu) != 0u) ? (CG_A._u32[0] & 0x3FFFCu) : (pc + 4));
/* Remaining estimate ops. Kept after the hottest handlers and on the shared
 * fetch site (Clang) so they do not shift the hot dispatch body out of L1i. */
op_frest:   CG_T = spu_interp_frest(CG_A); CG_NEXT_SHARED();
op_frsqest: CG_T = spu_interp_frsqest(CG_A); CG_NEXT_SHARED();
/* Channel ops keep ctx->pc current across the out-of-line helper (probes/logs
 * read it) and reproduce the dry-run abort the cold path took. */
#define CG_DRY_STOP() do { \
        t_spu_dry_abort = 1; ctx->pc = pc; ctx->stop_code = 0; \
        ctx->status = SPU_STATUS_STOPPED_BY_HALT; \
        g_spu_interp_steps = steps; g_spu_interp_last_pc = pc; return 0; \
    } while (0)
/* Channel ops keep ctx->pc current across the out-of-line helper (probes/logs
 * read it). On GCC route their refetch through the shared fetch site instead
 * of triplicating the decoder block (Clang keeps its per-op successor site). */
#if defined(__clang__)
#define CG_CH_FETCH() do { pc += 4; ctx->pc = pc; CG_FETCH(); } while (0)
#else
#define CG_CH_FETCH() do { pc += 4; ctx->pc = pc; goto cg_fetch_shared; } while (0)
#endif
op_wrch: {
    if (__builtin_expect(t_spu_dry, 0)) CG_DRY_STOP();
    ctx->pc = pc; spu_wrch(ctx, ce->ra >> 1, CG_T); CG_CH_FETCH();
}
op_rdch: {
    if (__builtin_expect(t_spu_dry, 0)) CG_DRY_STOP();
    ctx->pc = pc; CG_T = spu_rdch(ctx, ce->ra >> 1); CG_CH_FETCH();
}
op_rchcnt: {
    if (__builtin_expect(t_spu_dry, 0)) CG_DRY_STOP();
    ctx->pc = pc; CG_T = spu_splat_u32(spu_rchcnt(ctx, ce->ra >> 1)); CG_CH_FETCH();
}
#undef CG_CH_FETCH
#undef CG_DRY_STOP
/* Clean-tag stop_lsa hit: tag/insn already matched with no slow flags. */
cg_stop: {
    const uint32_t _fr = spu_fast_handle_flags(ctx, pc, stop_lsa, 0u, steps);
    const uint32_t _frc = _fr & 3u;
    pc = _fr >> 2;
    if (_frc == 1) return pc;
    if (_frc == 2) goto cg_top;
    steps++;
    goto *s_disp[ce->op];
}
/* Shared cold fetch resolution: refill the decode-cache entry on a tag/insn
 * miss, service slow-path flags or the stop_lsa hit, then dispatch the
 * freshly decoded instruction. Kept single-instance so Clang's per-opcode
 * successor fetch sites do not duplicate the refill/flags blocks. */
cg_cold: {
    const uint32_t _insn = spu_fetch_raw32(ls, pc);
    ce = SPU_DC_PTR(dc, pc);
    uint32_t _tag = ce->tag_flags;
    const uint32_t _diff = _tag ^ SPU_DC_TOK(pc);
    if (__builtin_expect((_diff & ~SPU_DC_FLAG_MASK) != 0u || ce->insn != _insn, 0)) {
        gen = __atomic_load_n(&g_spu_fn_reg_gen, __ATOMIC_RELAXED);
        ce = spu_dc_refill(ctx, pc, _insn, gen);
        _tag = ce->tag_flags;
    }
    if (__builtin_expect((_tag & SPU_DC_FLAG_MASK) != 0u || pc == stop_cmp, 0)) {
        const uint32_t _fr = spu_fast_handle_flags(ctx, pc, stop_lsa, SPU_DC_SLOW_FLAGS(ce), steps);
        const uint32_t _frc = _fr & 3u;
        pc = _fr >> 2;
        if (_frc == 1) return pc;
        if (_frc == 2) goto cg_top;
    }
    steps++;
    goto *s_disp[ce->op];
}
op_cold: {
    spu_ins d;
    d.op = ce->op;
    d.rt = ce->rt >> 1; d.ra = ce->ra >> 1; d.rb = ce->rb >> 1; d.rc = ce->rc >> 1;
    d.u.tgt = ce->u.tgt;
    const uint32_t _sr = spu_step_cold_fast(ctx, pc, spu_bswap32(spu_fetch_raw32(ls, pc)), d);
    const uint32_t _pc = _sr >> 2;
    if (__builtin_expect((_sr & 3u) != 0u, 0)) {
        pc = _pc;
        if (ctx->stop_code == 0x110 && s_spu_pending_evt_valid && !t_spu_dry_abort) {
            spu_channel_read(&ctx->ch_out_mbox);
            ctx->rcv_evt[0] = 0;
            ctx->rcv_evt[1] = s_spu_pending_evt[0];
            ctx->rcv_evt[2] = s_spu_pending_evt[1];
            ctx->rcv_evt[3] = s_spu_pending_evt[2];
            ctx->rcv_evt_n = 4; ctx->rcv_evt_i = 0;
            s_spu_pending_evt_valid = 0;
            ctx->status = SPU_STATUS_RUNNING;
            goto cg_top;
        }
        g_spu_interp_steps = steps; g_spu_interp_last_pc = pc;
        return ctx->stop_code;
    }
    pc = _pc;
    goto cg_top;
}
#undef CG_FETCH
#undef CG_NEXT
#undef CG_JUMP
#undef CG_NEXT_SHARED
#undef CG_JUMP_SHARED
#undef CG_LBL
#undef CG_LBL2
#undef CG_REG
#undef CG_A
#undef CG_B
#undef CG_T
#undef CG_RC
#undef CG_I
#undef CG_TG
#else
    for (;;) {
        uint32_t insn_raw = spu_fetch_raw32(ls, pc);
        const spu_dc_ent* ce = SPU_DC_PTR(dc, pc);
        const uint32_t tok = SPU_DC_TOK(pc);
        const uint32_t tag = ce->tag_flags;
        const uint32_t diff = tag ^ tok;
        if (__builtin_expect((diff | (ce->insn ^ insn_raw)) != 0u, 0)) {
            if (__builtin_expect((diff & ~SPU_DC_FLAG_MASK) != 0u || ce->insn != insn_raw, 0)) {
                gen = __atomic_load_n(&g_spu_fn_reg_gen, __ATOMIC_RELAXED);
                ce = spu_dc_refill(ctx, pc, insn_raw, gen);
            }
        }
        if (__builtin_expect((ce->tag_flags & SPU_DC_FLAG_MASK) != 0u || pc == stop_cmp, 0)) {
            const uint32_t fr = spu_fast_handle_flags(ctx, pc, stop_lsa, SPU_DC_SLOW_FLAGS(ce), steps);
            const uint32_t frc = fr & 3u;
            pc = fr >> 2;
            if (frc == 1) return pc;
            if (frc == 2) continue;
        }
        steps++;
        spu_ins d;
        d.op = ce->op;
        d.rt = ce->rt >> 1; d.ra = ce->ra >> 1; d.rb = ce->rb >> 1; d.rc = ce->rc >> 1;
        d.u.tgt = ce->u.tgt;
        if (spu_step_impl(ctx, pc, spu_bswap32(insn_raw), d, 1)) {
            if (ctx->stop_code == 0x110 && s_spu_pending_evt_valid && !t_spu_dry_abort) {
                spu_channel_read(&ctx->ch_out_mbox);
                ctx->rcv_evt[0] = 0;
                ctx->rcv_evt[1] = s_spu_pending_evt[0];
                ctx->rcv_evt[2] = s_spu_pending_evt[1];
                ctx->rcv_evt[3] = s_spu_pending_evt[2];
                ctx->rcv_evt_n = 4; ctx->rcv_evt_i = 0;
                s_spu_pending_evt_valid = 0;
                ctx->status = SPU_STATUS_RUNNING;
                continue;
            }
            g_spu_interp_steps = steps; g_spu_interp_last_pc = ctx->pc;
            return ctx->stop_code;
        }
        pc = ctx->pc;
    }
#endif
}

static uint64_t spu_diff_now(void) {
#if defined(_MSC_VER) && !defined(__clang__)
    return __rdtsc();
#elif defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    return __builtin_ia32_rdtsc();
#else
    return 0;
#endif
}
static void spu_interp_diff(spu_context* ctx, uint32_t start_lsa, uint32_t stop_lsa) {
    static volatile long lk;
    static long n_run, n_same, n_diff, n_abort; static uint64_t c_fast, c_slow, st_fast;
#if defined(_MSC_VER) && !defined(__clang__)
    if (_InterlockedDecrement(&s_diff_left) < 0) { s_diff_left = 0; return; }
#else
    if (__sync_sub_and_fetch(&s_diff_left, 1) < 0) { s_diff_left = 0; return; }
#endif
    static SPU_INTERP_TLS uint8_t* ls0; static SPU_INTERP_TLS uint8_t* lsA;
    if (!ls0) { ls0 = (uint8_t*)malloc(SPU_LS_SIZE); lsA = (uint8_t*)malloc(SPU_LS_SIZE); }
    if (!ls0 || !lsA) return;
    u128 g0[128], gA[128];
    memcpy(g0, ctx->gpr, sizeof g0); memcpy(ls0, ctx->ls, SPU_LS_SIZE);
    uint32_t pc0 = ctx->pc, st0 = ctx->status, sc0 = ctx->stop_code;
    uint32_t lp0 = g_spu_interp_last_pc; uint64_t gs0 = g_spu_interp_steps;
    t_spu_dry = 1; t_spu_dry_abort = 0;
    uint64_t a0 = spu_diff_now();
    uint32_t rA = spu_interp_run_until_fast(ctx, start_lsa, stop_lsa);
    uint64_t a1 = spu_diff_now();
    uint64_t stepsA = g_spu_interp_steps;
    int abA = t_spu_dry_abort; uint32_t pcA = ctx->pc, stA = ctx->status, scA = ctx->stop_code;
    memcpy(gA, ctx->gpr, sizeof gA); memcpy(lsA, ctx->ls, SPU_LS_SIZE);
    memcpy(ctx->gpr, g0, sizeof g0); memcpy(ctx->ls, ls0, SPU_LS_SIZE);
    ctx->pc = pc0; ctx->status = st0; ctx->stop_code = sc0;
    t_spu_dry_abort = 0;
    uint64_t b0 = spu_diff_now();
    uint32_t rB = spu_interp_run_until_impl(ctx, start_lsa, stop_lsa);
    uint64_t b1 = spu_diff_now();
    int abB = t_spu_dry_abort;
    int same = (rA == rB) && (abA == abB) && pcA == ctx->pc && stA == ctx->status && (abA || scA == ctx->stop_code) &&
               !memcmp(gA, ctx->gpr, sizeof gA) && !memcmp(lsA, ctx->ls, SPU_LS_SIZE);
    int bad_reg = -1; long bad_ls = -1;
    if (!same) { for (int g = 0; g < 128; g++) if (memcmp(&gA[g], &ctx->gpr[g], 16)) { bad_reg = g; break; }
                 for (long o = 0; o < SPU_LS_SIZE; o++) if (lsA[o] != ctx->ls[o]) { bad_ls = o; break; } }
    memcpy(ctx->gpr, g0, sizeof g0); memcpy(ctx->ls, ls0, SPU_LS_SIZE);
    ctx->pc = pc0; ctx->status = st0; ctx->stop_code = sc0;
    g_spu_interp_last_pc = lp0; g_spu_interp_steps = gs0;
    t_spu_dry = 0; t_spu_dry_abort = 0;
    while (__sync_lock_test_and_set(&lk, 1)) { }
    n_run++; if (abA || abB) n_abort++; if (same) n_same++; else n_diff++;
    if (!abA && !abB) { c_fast += a1 - a0; c_slow += b1 - b0; st_fast += stepsA; }
    long nr = n_run;
    if (!same && n_diff <= 16)
        fprintf(stderr, "[INTERP-DIFF] MISMATCH start=0x%05X stop=0x%05X img=%d ovl=%d rA=0x%X rB=0x%X ab=%d/%d pc=%05X/%05X st=%X/%X reg=%d ls=0x%05lX\n",
                start_lsa, stop_lsa, ctx->image_id, ctx->resident_ovl, rA, rB, abA, abB, pcA, ctx->pc, stA, ctx->status, bad_reg, bad_ls);
    if ((nr & (nr - 1)) == 0 || s_diff_left == 0)
        fprintf(stderr, "[INTERP-DIFF] runs %ld: identical %ld, mismatched %ld (dry-aborted %ld) | fast %.1f vs old %.1f cycles/step (%llu steps)\n",
                nr, n_same, n_diff, n_abort, st_fast ? (double)c_fast / st_fast : 0.0, st_fast ? (double)c_slow / st_fast : 0.0,
                (unsigned long long)st_fast);
    __sync_lock_release(&lk);
}
static uint32_t spu_interp_run_until_impl(spu_context* ctx, uint32_t start_lsa, uint32_t stop_lsa) {
    ctx->pc = start_lsa & 0x3FFFC;
    ctx->status = SPU_STATUS_RUNNING;
    uint64_t steps = 0;
    const unsigned trf = spu_trace_flags();
    /* YDKJ_SPU_TRACE=N: log the last N PCs into a ring buffer and dump them when the
     * interp halts -- shows the path to a branch-to-0 (the cri task/policy wall).
     * YDKJ_CRI_GATE1TRACE=N: cri decode task busy-spins in the validator func_00026E80
     * (LS 0x26E80..0x26F14), a straight-line leaf that returns r3 = 0 / 0x8041090F /
     * 0x80410909. Hand-decoding its selb/fsm/gb/ceqh lanes proved unreliable, so log the
     * ACTUAL runtime result + inputs the first N times it returns. Fires on range-exit
     * (pc left the fn), when r3 and the leaf's non-restored intermediates are still live. */
    uint32_t ring[64]; int rc=0, rn=0;
    for (;;) {
        /* Match the lifted path: only synthetic HLE tasks may bypass the
         * resident policy. Real tasksets also store 0xA70 in their API table.
         * Preserve the legacy CRI return convention while invoking the HLE. */
        if (ctx->pc == 0xA70u) {
            uint32_t sc = ((uint32_t)ctx->ls[0x27C4]<<24)|((uint32_t)ctx->ls[0x27C5]<<16)
                        | ((uint32_t)ctx->ls[0x27C6]<<8) | ctx->ls[0x27C7];
            if (ctx->image_id == 22 || (ctx->policy_mode && sc == 0xA70u)) {
                extern void spu_spurs_taskset_syscall(spu_context*);
                int _save = ctx->image_id; ctx->image_id = 22;
                spu_spurs_taskset_syscall(ctx);
                ctx->image_id = _save;
                ctx->pc = ctx->gpr[0]._u32[0] & SPU_LS_MASK;   /* resume at link r0 */
                continue;
            }
        }
        /* Rejoin the compiled fast path only for images that HAVE lifted
         * functions (image_id >= 0). image_id < 0 = pure interpretation: an
         * un-lifted image (e.g. a title's raw SPU jobs) must never rejoin
         * another image's functions that happen to share an LS address. */
        /* ponytail: pc-only match; a recursive call through the same site would stop early -- compare r1 too if one shows up. */
        if (ctx->image_id >= 0 && ((stop_lsa && ctx->pc == stop_lsa) || spu_lifted_lookup(ctx, ctx->pc))) { g_spu_interp_steps = steps; g_spu_interp_last_pc = ctx->pc; return ctx->pc; }  /* rejoin fast path */
        g_spu_interp_last_pc = ctx->pc;
        steps++;
        int dt_this = 0; uint32_t dt_pc = 0, dt_w = 0;
        if (__builtin_expect(trf != 0, 0)) {
            /* SPU_INTERP_PCLOG=<file>: every interpreted pc + r3 preferred word
             * (offline job replay / divergence hunting; never set in normal runs). */
            if (s_tr_pcl)
                fprintf(s_tr_pcl, "%05X r3=%08X r1=%05X\n", ctx->pc & 0x3FFFF, ctx->gpr[3]._u32[0], ctx->gpr[1]._u32[0] & 0x3FFFF);
            /* SPU_INTERP_REGDUMP_PC=<hex pc>[:<n>]: dump r0-r127 + LS 0x26000-0x26200 the
             * first n (default 2) times the interpreter reaches that pc. */
            if ((trf & SPU_TR_REGDUMP) && s_tr_rdn > 0 && (ctx->pc & 0x3FFFF) == s_tr_rdpc &&
                (!s_tr_spurs || (((uint32_t)ctx->ls[0x133C] << 24) | ((uint32_t)ctx->ls[0x133D] << 16) |
                                ((uint32_t)ctx->ls[0x133E] << 8) | ctx->ls[0x133F]) == s_tr_spurs)) { s_tr_rdn--;
                fprintf(stderr, "[regdump] pc=0x%05X img=%d\n", s_tr_rdpc, ctx->image_id);
                for (int g = 0; g < 128; g++)
                    fprintf(stderr, "[regdump]  r%-3d=%08X %08X %08X %08X\n", g, ctx->gpr[g]._u32[0], ctx->gpr[g]._u32[1], ctx->gpr[g]._u32[2], ctx->gpr[g]._u32[3]);
                for (uint32_t o = 0x26000; o < 0x26200; o += 16)
                    fprintf(stderr, "[regdump]  LS %05X %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X\n", o,
                        ctx->ls[o],ctx->ls[o+1],ctx->ls[o+2],ctx->ls[o+3],ctx->ls[o+4],ctx->ls[o+5],ctx->ls[o+6],ctx->ls[o+7],
                        ctx->ls[o+8],ctx->ls[o+9],ctx->ls[o+10],ctx->ls[o+11],ctx->ls[o+12],ctx->ls[o+13],ctx->ls[o+14],ctx->ls[o+15]);
                fflush(stderr); }
            if ((trf & SPU_TR_JOBAPI) && ctx->policy_mode) { extern void spu_wws_jobapi_trace(spu_context*); spu_wws_jobapi_trace(ctx); }
            if ((trf & SPU_TR_GATE1) && s_tr_gate1_left > 0) {
                int inr = (ctx->pc >= 0x26E80u && ctx->pc < 0x26F14u);
                if (inr) { s_tr_gate1_in = 1; }
                else if (s_tr_gate1_in) {
                    s_tr_gate1_in = 0;
                    #define GLB(o) (((uint32_t)ctx->ls[(o)]<<24)|((uint32_t)ctx->ls[(o)+1]<<16)|((uint32_t)ctx->ls[(o)+2]<<8)|ctx->ls[(o)+3])
                    fprintf(stderr,"[gate1] func_00026E80 ret r3=%08X | LS2FB0=%08X LS2FB4=%08X LS2FB8=%08X | LS1E0=%08X LS1E4=%08X LS1E8=%08X | r1=%05X r29=%08X r32=%08X r16=%08X r22=%08X r8=%08X r6=%08X\n",
                        ctx->gpr[3]._u32[0], GLB(0x2FB0),GLB(0x2FB4),GLB(0x2FB8), GLB(0x1E0),GLB(0x1E4),GLB(0x1E8),
                        ctx->gpr[1]._u32[0], ctx->gpr[29]._u32[0], ctx->gpr[32]._u32[0],
                        ctx->gpr[16]._u32[0], ctx->gpr[22]._u32[0], ctx->gpr[8]._u32[0], ctx->gpr[6]._u32[0]);
                    #undef GLB
                    fflush(stderr); s_tr_gate1_left--;
                }
            }
            if (s_tr_trace_left > 0) { ring[rc&63]=ctx->pc; rc++; if(rn<64)rn++; }
            /* SPU_STEPCAP=N: a task that never halts (infinite work/wait loop) never
             * dumps its ring. Force a one-shot dump after N steps to see where it loops. */
            if ((trf & SPU_TR_TRACE) && s_tr_trace_left > 0 && s_tr_cap && steps == s_tr_cap) {
                fprintf(stderr,"[spu-trace] STEPCAP pc=0x%05X after %llu steps; last %d PCs:",
                        ctx->pc, (unsigned long long)steps, rn);
                for(int k=rn;k>0;k--) fprintf(stderr," %05X", ring[(rc-k)&63]);
                fprintf(stderr,"\n");
                /* dump the LS 0x2700 SpursTasksetContext the poll reads -- compare to the
                 * working RPCS3 SPU0 dump (RUNNING/READY/ENABLED=0x80000000, SIGNALLED=0). */
                #define LB(o) (((uint32_t)ctx->ls[(o)]<<24)|((uint32_t)ctx->ls[(o)+1]<<16)|((uint32_t)ctx->ls[(o)+2]<<8)|ctx->ls[(o)+3])
                fprintf(stderr,"[spu-trace] LS ctx: RUN=%08X READY=%08X PEND=%08X ENA=%08X SIG=%08X WAIT=%08X | 2790=%08X 2794=%08X 27D8=%08X 2FB0=%08X\n",
                    LB(0x2700),LB(0x2710),LB(0x2720),LB(0x2730),LB(0x2740),LB(0x2750),LB(0x2790),LB(0x2794),LB(0x27D8),LB(0x2FB0));
                #undef LB
                fflush(stderr); s_tr_trace_left--; g_spu_interp_steps=steps; return 0x2000u;
            }
            /* SPU_INTERP_DELTA=<file>[:<maxlines>]: per-step register delta trace
             * (pc, insn word, every GPR that changed) for contexts passing the
             * WWS_JOBDUMP_SPURS filter -- an exact execution trace of one job. */
            if (trf & SPU_TR_DELTA) {
                dt_pc = ctx->pc & 0x3FFFF;
                dt_this = s_tr_dt && s_tr_dt_left > 0 && ctx->policy_mode &&
                    (s_tr_wid < 0 || (((int)ctx->ls[0x1340] << 8) | ctx->ls[0x1341]) == s_tr_wid) &&
                    (!s_tr_spurs || (((uint32_t)ctx->ls[0x133C] << 24) | ((uint32_t)ctx->ls[0x133D] << 16) |
                                ((uint32_t)ctx->ls[0x133E] << 8) | ctx->ls[0x133F]) == s_tr_spurs);
                if (dt_this) { memcpy(s_tr_dt_before, ctx->gpr, sizeof s_tr_dt_before);
                    dt_w = ((uint32_t)ctx->ls[dt_pc] << 24) | ((uint32_t)ctx->ls[dt_pc+1] << 16) | ((uint32_t)ctx->ls[dt_pc+2] << 8) | ctx->ls[dt_pc+3]; }
            }
        }
        int dt_stop = spu_step(ctx);
        if (__builtin_expect(dt_this, 0)) { s_tr_dt_left--;
            fprintf(s_tr_dt, "%05X %08X", dt_pc, dt_w);
            for (int g = 0; g < 128; g++) if (memcmp(&s_tr_dt_before[g], &ctx->gpr[g], 16))
                fprintf(s_tr_dt, " r%d=%08X.%08X.%08X.%08X", g, ctx->gpr[g]._u32[0], ctx->gpr[g]._u32[1], ctx->gpr[g]._u32[2], ctx->gpr[g]._u32[3]);
            fputc('\n', s_tr_dt); if ((s_tr_dt_left & 255) == 0) fflush(s_tr_dt); }
        if (dt_stop) {
            /* stop 0x110 = SYS_SPU_THREAD_STOP_RECEIVE_EVENT. The worker writes
             * the SPU queue number to its out-mailbox, stops, and lv2 replies
             * with {CELL_OK, data1, data2, data3} in the in-mailbox -- which is
             * how these sim SPUs receive each frame's work-descriptor EA.
             * Treating the stop as "job finished" let them resume with nothing
             * in that structure and DMA their results to address 0.
             * Service it and keep running; with no event pending, fall through
             * to the old behaviour so nothing waits forever. */
            if (ctx->stop_code == 0x110 && s_spu_pending_evt_valid) {
                spu_channel_read(&ctx->ch_out_mbox);      /* the SPU queue key */
                ctx->rcv_evt[0] = 0;                      /* CELL_OK */
                ctx->rcv_evt[1] = s_spu_pending_evt[0];
                ctx->rcv_evt[2] = s_spu_pending_evt[1];
                ctx->rcv_evt[3] = s_spu_pending_evt[2];
                ctx->rcv_evt_n = 4; ctx->rcv_evt_i = 0;
                s_spu_pending_evt_valid = 0;
                ctx->status = SPU_STATUS_RUNNING;
                continue;
            }
            g_spu_interp_steps = steps;
            if (s_tr_trace_left > 0) { fprintf(stderr,"[spu-trace] halt stop=0x%X pc=0x%05X after %llu steps; last %d PCs:",
                    ctx->stop_code, ctx->pc, (unsigned long long)steps, rn);
                for(int k=rn;k>0;k--) fprintf(stderr," %05X", ring[(rc-k)&63]);
                fprintf(stderr,"\n"); fflush(stderr); s_tr_trace_left--; }
            return ctx->stop_code; }
    }
}

void spu_dispatch(spu_context* ctx, uint32_t target) {
    for (;;) {
        target &= 0x3FFFC;
        spu_lifted_fn fn = spu_lifted_lookup(ctx, target);
        if (fn) { ctx->pc = target; fn(ctx); return; }
        uint32_t next = spu_interp_run(ctx, target);
        if (ctx->status & (SPU_STATUS_STOPPED_BY_STOP | SPU_STATUS_STOPPED_BY_HALT))
            return;
        if ((next & 0x3FFFC) == target) return;   /* no-progress guard */
        target = next;
    }
}
