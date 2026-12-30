#!/usr/bin/env python3
"""v241B: ppu_regcache.py + --vr / --vr-ab / --nodrain (VMX register caching, FP fast helpers, trampoline-drain elision;
see the v241B blocks below). Without those flags the output is byte-identical to ppu_regcache.py.

v103 PPU register caching (perf agent C) -- source-to-source pass over the lifted PPU TUs.

usage: python ppu_regcache.py <in.cpp> <out.cpp> [--stats] [--vmb]     (env PPU_RC_MINREF, default 4)

v156 --vmb (CMake PORT_PPU_VMB_LOCAL, default ON): every lifted function (transformed or copied
unchanged) gets `uint8_t* const rc_vmb = vm_base;` at entry and is wrapped in
`#define PPU_VMB rc_vmb` ... `#define PPU_VMB vm_base`, so the inline guest-memory helpers of
ppu_recomp.h (v156: base pointer passed as PPU_VMB) use a local the guest stores cannot alias
instead of re-loading the global vm_base after every store. vm_base is set before any guest code
runs and never changes, so the copy is exact.

The lifter writes every guest register access as ctx->gpr[N] / ctx->fpr[N] / ctx->cr / ctx->xer.
Every guest store goes through a char-typed memcpy into vm_base, which may alias *ctx, so the
compiler must reload every register after each store and store every result back at once.
This pass keeps the GPRs/FPRs/CR/XER that a lifted function references >= MINREF times in locals
(rc_gN, rc_fN, rc_cr, rc_xer) and synchronises them with *ctx only where someone else can look:

  * sync points: every call that gets ctx (func_X(ctx), ps3_indirect_call, lv2_syscall,
    ps3_hle_call, DRAIN_TRAMPOLINE) or may read g_active_ctx (ps3_taskwait_*()), every `return;`
    and the closing brace. Before a sync: store back the registers that MAY be dirty there
    (line-level forward dataflow over the goto graph). After a call: reload the "eager" set E.
  * loads are lazy: a register is loaded from ctx at the start of the first line that reads it
    while its local is not known valid. Registers for which that is unsafe (dirty on one path,
    stale on another at a read or a sync) are moved into E (loaded at entry, reloaded after every
    call) until the analysis is consistent.
  * a function whose lines are not single complete statements (unbalanced braces, braceless
    if/else) or that calls anything outside the known helper set is copied unchanged.

VR registers, lr, ctr and the reservation stay in ctx. Output is deterministic; it is generated at
build time from the hand-patched recompiled/*.cpp (CMake PORT_PPU_REGCACHE).
Verification (cloud, 2026-10-08): differential harness, old vs new from identical random state,
every runtime call hashes the whole ctx and clobbers registers; 0 diffs on ~1,400 functions x 40
seeds with NaN-free inputs; planted missing-spill / missing-reload bugs are caught (428 / 369 of 678
functions). Known benign difference: with NaN inputs, the host may pick a different NaN payload
(the compiler is free to commute FP operands / fold float<->double round trips).
"""
import re, sys, os
MINREF = int(os.environ.get('PPU_RC_MINREF', '4'))
VRMODE = '--vr' in sys.argv          # v241B: also cache the VMX registers (see vr_rewrite / VR_HELPERS)
# v241B --vr-ab=<file>: in-run A/B twin. Functions named in <file> (one func_XXXXXXXX per line) are emitted twice,
# func_X__o (exactly the v103/v156 code) and func_X__n (--vr code), behind a dispatcher func_X that picks one per call
# from g_v241_vrsel / the PS3_AB phase (ppu_loader.cpp). All other functions are emitted exactly as without --vr.
VRAB = None
for _a in sys.argv:
    if _a.startswith('--vr-ab='):
        VRAB = set(open(_a[8:]).read().split())
if VRAB is not None:
    VRMODE = False
# v241B --nodrain: drop the DRAIN_TRAMPOLINE after a direct call to a lifted function that never assigns
# g_trampoline_fn. Exact: g_trampoline_fn is 0 before every call (the caller drained the previous one), a callee
# drains after each of its own calls (ps3_indirect_call drains inside, the runtime never sets it), so it is still
# 0 when a non-setter returns and the drain loop would not run. The setter set is computed over ALL sibling TUs
# (ppu_recomp_00N.cpp next to the input); a call to anything not defined there keeps its drain.
NODRAIN = '--nodrain' in sys.argv
INTERPROC = '--interproc' in sys.argv
IP_RD = {}
IP_WR = {}
IP_MUST_WR = {}
DIRECT_ONLY_CALL = re.compile(r'^(func_[0-9A-Fa-f]{8}\w*)\(ctx\);$')
_POPCOUNT = int.bit_count if hasattr(int, 'bit_count') else (lambda x: bin(x).count('1'))


def _popcount(x):
    return _POPCOUNT(x)


def _s64(x):
    x &= 0xFFFFFFFFFFFFFFFF
    return x - (1 << 64) if (x >> 63) else x


def _s32(x):
    x &= 0xFFFFFFFF
    return x - (1 << 32) if (x >> 31) else x


def _s16(x):
    x &= 0xFFFF
    return x - (1 << 16) if (x >> 15) else x


def _bswap32(x):
    x &= 0xFFFFFFFF
    return int.from_bytes(x.to_bytes(4, 'big'), 'little')


def _bswap16(x):
    x &= 0xFFFF
    return int.from_bytes(x.to_bytes(2, 'big'), 'little')

GBIT = {}
for _i in range(32):
    GBIT['g%d' % _i] = _i
    GBIT['f%d' % _i] = 32 + _i
    GBIT['v%d' % _i] = 64 + _i
GBIT['cr'] = 96
GBIT['xer'] = 97
ALL98 = (1 << 98) - 1

# Wave 30 Win A: exact register RW masks for ps3_taskwait_* hooks (verified in ps3recomp/libs/spurs/cellSpurs.c):
#   ps3_taskwait_begin()    reads g_active_ctx->gpr[30] only, writes no guest registers
#   ps3_taskwait_begin_r3() reads g_active_ctx->gpr[3]  only, writes no guest registers
#   ps3_taskwait_spin()     does not touch g_active_ctx at all (0 reads, 0 writes)
#   ps3_taskwait_end()      reads g_active_ctx->thread_id only (0 guest register reads, 0 writes)
TASKWAIT_ONLY_CALL = re.compile(r'^(ps3_taskwait_\w+)\(\);$')
TASKWAIT_RW = {
    'ps3_taskwait_begin':    (1 << GBIT['g30'], 0),
    'ps3_taskwait_begin_r3': (1 << GBIT['g3'],  0),
    'ps3_taskwait_spin':     (0, 0),
    'ps3_taskwait_end':      (0, 0),
}

# Wave 30 Win B / Wave 31 Win A: PPC64 LV2 ABI callee-saved GPRs (r14..r31), FPRs (f14..f31),
# and Altivec VRs (v20..v31) preserved across ps3_indirect_call.
# Verified across all 27,305 lifted functions + registered C handlers (ydkj_memmove_0036FA74,
# hle_gcm_callback, hle_cellGcmInitBody, pm_native_*, trainer_entity_hook):
#   - r14..r31: 0 setjmp/longjmp, 0 callable non-ABI r14..r31 readers/writers, 0 C-handler writes.
#   - v20..v31: 0 non-continuation functions read before save, write unsaved, or omit restore; 0 C-handler accesses.
#   - f14..f31: 0 non-continuation live functions read before save, write unsaved, or omit restore
#     (all 26 JT hits are strictly inside unreachable dead .word blocks; 3 save_r12/rest_r11 fns
#      save and restore all f26..f31; all others are g_trampoline_fn split continuation chunks); 0 C-handler writes.
ICALL_ONLY_CALL = re.compile(r'^ps3_indirect_call\(ctx\);(?:\s*DRAIN_TRAMPOLINE\(ctx\);)?$')
CALLEE_SAVED_GPRS_MASK = sum(1 << GBIT['g%d' % _r] for _r in range(14, 32))
CALLEE_SAVED_FPRS_MASK = sum(1 << GBIT['f%d' % _r] for _r in range(14, 32))
CALLEE_SAVED_VRS_MASK  = sum(1 << GBIT['v%d' % _r] for _r in range(20, 32))
CALLEE_SAVED_ALL_MASK  = CALLEE_SAVED_GPRS_MASK | CALLEE_SAVED_FPRS_MASK | CALLEE_SAVED_VRS_MASK
ICALL_RD = ALL98 & ~CALLEE_SAVED_ALL_MASK
ICALL_WR = ALL98 & ~CALLEE_SAVED_ALL_MASK

FN_START = re.compile(r'^void (func_\w+)\(ppu_context\* ctx\) \{\s*$')
REG_V = re.compile(r'ctx->(gpr|fpr)\[(\d+)\]|ctx->(cr|xer)\b|ctx->vr\[(\d+)\]')
REG_N = re.compile(r'ctx->(gpr|fpr)\[(\d+)\]|ctx->(cr|xer)\b')
REG = REG_V if VRMODE else REG_N
# write = assignment (not ==), compound assignment, ++/--, or address taken
WRITE_AFTER = re.compile(r'\s*(?:[-+*/%&|^]|<<|>>)?=(?!=)|\s*(?:\+\+|--)')
SYNC = re.compile(
    r'(?:(?:\bfunc_[0-9A-Fa-f]{8}\w*|\bps3_indirect_call|\blv2_syscall)\(ctx\);'
    r'|\bps3_hle_call\([^;()]*\bctx\);'
    r'|\bDRAIN_TRAMPOLINE\(ctx\);'
    r'|\bps3_taskwait_\w+\(\);)'
    r'(?:\s*DRAIN_TRAMPOLINE\(ctx\);)?')
RET = re.compile(r'\breturn;')
CALL = re.compile(r'\b([A-Za-z_]\w*)\s*\(')
ALLOWED = set('''vm_read8 vm_read16 vm_read32 vm_read64 vm_write8 vm_write16 vm_write32 vm_write64
memcpy memset if for while switch return sizeof void PPU_FENCE ppc_rldicl ppc_rldicr ppc_rldic ppc_rldimi
ppc_rlwinm ppc_rlwimi ppc_sraw ppc_srad ppc_mulhd ppc_mulhdu ppc_rotl64 ppc_mask64
ppu_vldf4 ppu_vstf4 ppu_vldu4 ppu_vstu4 ppu_stvx16 ppu_fp_single ppu_fmul ppu_fadd ppu_fsub ppu_fdiv
ppu_fmadd_core ppu_frsp ppu_f2i32 ppu_f2i64 ppu_stwcx32 ppu_stdcx64 ppu_timebase_now ppu_dcbz128
ppu_atomic_add16 ppu_vbswap32 sqrtf sqrt fabs fabsf floorf ceilf truncf nearbyintf signbit __builtin_clz __builtin_clzll
_mm_load_si128 _mm_store_si128
DRAIN_TRAMPOLINE ps3_indirect_call lv2_syscall ps3_hle_call
ps3_taskwait_begin ps3_taskwait_begin_r3 ps3_taskwait_spin ps3_taskwait_end'''.split())
COMMENT = re.compile(r'/\*.*?\*/')
_PLAIN_EQ = re.compile(r'\s*=(?!=)')
_CTX_NONCACHED_RX = re.compile(r'ctx->(?:vr\[\d+\]|(?:lr|ctr|fpscr|vscr|reserve_addr|reserve_value|reserve_valid)\b)')
_CTX_WORD_RX = re.compile(r'\bctx\b')
_COND_OR_LOOP_RX = re.compile(r'\b(?:if|else|for|while|switch|case|default)\b|\?|&&|\|\|')
_LINE_COND_START_RX = re.compile(r'^\s*(?:loc_\w+:\s*)?(?:if|else|for|while|switch|case|default)\b')
_R1_DISP_RX = re.compile(r'ctx->gpr\[1\] \+ \(int64_t\)\((-?0x[0-9A-Fa-f]+|-?\d+)\)')
_GPR_ADDR_RX = re.compile(r'&ctx->gpr\[(\d+)\]')
_GPR_REF_RX = re.compile(r'ctx->gpr\[(\d+)\]')
_CS_REST_RX = re.compile(r'^\s*(?:loc_\w+:\s*)?ctx->gpr\[(\d+)\] = _cs_\1;\s*$')
_CS_NAME_RX = re.compile(r'\b_cs_(v|f)?(\d+)\b')
_SELF_ZERO_GPR_RX = re.compile(r'^(\s*(?:loc_\w+:\s*)?)ctx->gpr\[(\d+)\] = ctx->gpr\[(\d+)\] (?:\^|-) ctx->gpr\[\3\];(\s*)$')
_SELF_COPY_GPR_RX = re.compile(r'^(\s*(?:loc_\w+:\s*)?)ctx->gpr\[(\d+)\] = ctx->gpr\[(\d+)\] (?:\||&) ctx->gpr\[\3\];(\s*)$')
_LIS_GPR_RX = re.compile(r'^\s*(?:loc_\w+:\s*)?ctx->gpr\[(\d+)\] = \(int64_t\)\(int32_t\)\(\(uint32_t\)\(?(-?0x[0-9A-Fa-f]+|-?\d+)\)? << 16\);\s*$')
_ADDI_GPR_RX = re.compile(r'^\s*(?:loc_\w+:\s*)?ctx->gpr\[(\d+)\] = ctx->gpr\[(\d+)\] \+ \(int64_t\)\((-?0x[0-9A-Fa-f]+|-?\d+)\);\s*$')
_ORI_GPR_RX = re.compile(r'^\s*(?:loc_\w+:\s*)?ctx->gpr\[(\d+)\] = ctx->gpr\[(\d+)\] \| (-?0x[0-9A-Fa-f]+|-?\d+);\s*$')
_TOCFIX_RX = re.compile(r'^\s*(?:loc_\w+:\s*)?ctx->gpr\[2\] = (0x[0-9A-Fa-f]+)ULL;\s*/\*TOCFIX[^*]*\*/\s*$')
_UNCOND_GOTO_FULL_RX = re.compile(r'^\s*(?:loc_\w+:\s*)?(?:ctx->lr = 0x[0-9A-Fa-f]+;\s*)?goto loc_\w+;\s*$')
_UNCOND_RET_FULL_RX = re.compile(r'^\s*(?:loc_\w+:\s*)?return;\s*$')
_RC_VR_RO_PFX = re.compile(r'(?:\bppu_vld[fu]4\(\s*|\bppu_stvx16\([^;()]+,\s*|\bmemcpy\([^;,()]+,\s*|_mm_load_si128\(\(const __m128i\*\)&?)$')
_RC_VR_RO_SFX_MEM = re.compile(r'^\s*,\s*16\s*\)')
_RC_VR_RO_SFX_STVX = re.compile(r'^\s*\)')
_RC_VR_WO_PFX = re.compile(r'(?:\bppu_vst[fu]4\(\s*|\bmemcpy\(\s*|\bmemset\(\s*|_mm_store_si128\(\(__m128i\*\)&?)$')
_RC_VR_WO_SFX_MEM = re.compile(r'^\s*,\s*(?:[^;,()]|\([^;()]*\))+,\s*16\s*\)')
_RC_CONST_U8_PTR_RX = re.compile(r'\bconst uint8_t\*\s*(\w+)\s*=\s*\(const uint8_t\*\)&rc_(v\d+)\b')
_NONCONST_CAST_RX = re.compile(r'\bconst_cast\b')
_REG_DERIVED_MOD_RX = re.compile(r'ctx->gpr\[(\d+)\]\s*(?:[-+*/%&|^]|<<|>>)?=(?!=)|ctx->gpr\[(\d+)\]\s*(?:\+\+|--)')
_VM_ACC_REG_RX = re.compile(r'\bvm_(?:read|write)(8|16|32|64)\(ctx->gpr\[(\d+)\](?:\s*\+\s*(-?0x[0-9A-Fa-f]+|-?\d+))?\s*[,)]')
_MINREF_FPR_ENV = os.environ.get('PPU_RC_MINREF_FPR')
_MINREF_CR_ENV = os.environ.get('PPU_RC_MINREF_CR')


def _strip_comment(l):
    return COMMENT.sub('', l) if '/*' in l else l


_WA_FIRST_CHARS = frozenset(' \t\r\n=+-*/%&|^<>')
_REG_STR_MAP = {}
_REG_BIT_MAP = {}
_REG_LOC_MAP = {}
for _ri in range(32):
    for _rpf, _rtp in (('g', 'gpr'), ('f', 'fpr'), ('v', 'vr')):
        _rk = 'ctx->%s[%d]' % (_rtp, _ri)
        _rn = '%s%d' % (_rpf, _ri)
        _REG_STR_MAP[_rk] = _rn
        _REG_BIT_MAP[_rk] = 1 << GBIT[_rn]
        _REG_LOC_MAP[_rk] = 'rc_' + _rn
for _rn in ('cr', 'xer'):
    _rk = 'ctx->' + _rn
    _REG_STR_MAP[_rk] = _rn
    _REG_BIT_MAP[_rk] = 1 << GBIT[_rn]
    _REG_LOC_MAP[_rk] = 'rc_' + _rn


def regname(m):
    r = _REG_STR_MAP.get(m.group(0))
    if r is not None:
        return r
    li = m.lastindex
    if li == 2:
        return ('g' if m.group(1) == 'gpr' else 'f') + m.group(2)
    if li == 3:
        return m.group(3)
    return 'v' + m.group(4)          # v241B --vr


def local(r):
    return {'cr': 'rc_cr', 'xer': 'rc_xer'}.get(r, 'rc_' + r)


def ctxref(r):
    if r in ('cr', 'xer'):
        return 'ctx->' + r
    if r[0] == 'v':
        return 'ctx->vr[%s]' % r[1:]
    return 'ctx->%s[%s]' % ('gpr' if r[0] == 'g' else 'fpr', r[1:])


def ctype(r):
    return {'g': 'uint64_t', 'f': 'double', 'v': '__m128i'}.get(r[0], 'uint32_t') if r not in ('cr', 'xer') else 'uint32_t'


def st_reg(r):    # store a cached register back into ctx
    if r[0] == 'v' and r not in ('cr', 'xer'):
        return '_mm_store_si128((__m128i*)&%s, %s); ' % (ctxref(r), local(r))
    return '%s = %s; ' % (ctxref(r), local(r))


def ld_reg(r):    # (re)load a cached register from ctx
    if r[0] == 'v' and r not in ('cr', 'xer'):
        return '%s = _mm_load_si128((const __m128i*)&%s); ' % (local(r), ctxref(r))
    return '%s = %s; ' % (local(r), ctxref(r))


def order(r):
    if r in ('cr', 'xer'):
        return (2, r)
    return ({'g': 0, 'f': 1, 'v': 3}[r[0]], int(r[1:]))


LOC = re.compile(r'\brc_(g\d+|f\d+|v\d+|cr|xer)\b')
EVT = re.compile('(' + SYNC.pattern + ')|' + RET.pattern)
GOTO = re.compile(r'\bgoto (loc_\w+);')
UNCOND_PREFIX = re.compile(r'^\s*(?:ctx->lr = 0x[0-9A-Fa-f]+;\s*)?$')
BRACELESS = re.compile(r'^\s*(?:(?:if|for|while|switch)\b.*\)\s*$|else\b|case\b|default\b)')
LABEL = re.compile(r'^\s*(loc_\w+):')



# ---------------------------------------------------------------------------------------------
# v241B --vr: VMX register caching + vector intrinsics for the lifter's VMX templates.
# With --vr the VRs a transformed function touches live in __m128i locals rc_vN that hold the SAME raw
# big-endian guest bytes as ctx->vr[N] (so byte-move ops stay byte-exact), synchronised with ctx by the
# same dataflow as the GPRs (spill may-dirty before a sync, lazy reload after). The lifter's per-lane
# scalar templates (ppu_vldf4 / byte loops) are replaced by SSE/AVX2 intrinsics computing the identical
# per-lane IEEE single operations (mul then add -- never fused, cmp*_ps = the C relational operators,
# sqrt/div correctly rounded, cvtdq2ps = the C int->float conversion under the same MXCSR); templates
# without a rewrite keep working on the local through its address. Only an out-of-line stvx gets the
# address of a TEMPORARY copy, so the cached locals never escape and stay in xmm registers.
# Without --vr the output is byte-identical to the v103/v156 pass.
VR_HELPERS = r'''/* v241B ppu_regcache.py --vr: VMX helpers (raw big-endian lanes in __m128i) */
#include <immintrin.h>
#if !defined(__SSE4_1__)
#error "PORT_PPU_VR (v241B) needs SSE4.1 in the lifted PPU TUs (-msse4.1 or -mavx2)"
#endif
/* per-lane variable shifts: AVX2 vpsllvd/vpsrlvd/vpsravd, else the same per-lane C (counts are already & 31) */
#if defined(__AVX2__)
#define v241_sllv(a, n) _mm_sllv_epi32((a), (n))
#define v241_srlv(a, n) _mm_srlv_epi32((a), (n))
#define v241_srav(a, n) _mm_srav_epi32((a), (n))
#else
static inline __m128i v241_sllv(__m128i a, __m128i n) {
    uint32_t x[4], c[4]; memcpy(x, &a, 16); memcpy(c, &n, 16);
    for (int i = 0; i < 4; i++) x[i] = x[i] << c[i];
    memcpy(&a, x, 16); return a; }
static inline __m128i v241_srlv(__m128i a, __m128i n) {
    uint32_t x[4], c[4]; memcpy(x, &a, 16); memcpy(c, &n, 16);
    for (int i = 0; i < 4; i++) x[i] = x[i] >> c[i];
    memcpy(&a, x, 16); return a; }
static inline __m128i v241_srav(__m128i a, __m128i n) {
    uint32_t x[4], c[4]; memcpy(x, &a, 16); memcpy(c, &n, 16);
    for (int i = 0; i < 4; i++) x[i] = (uint32_t)((int32_t)x[i] >> c[i]);
    memcpy(&a, x, 16); return a; }
#endif
static inline __m128i v241_bs(__m128i x) { return _mm_shuffle_epi8(x, _mm_setr_epi8(3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12)); }
static inline __m128i v241_bsh(__m128i x) { return _mm_shuffle_epi8(x, _mm_setr_epi8(1,0,3,2,5,4,7,6,9,8,11,10,13,12,15,14)); }
static inline __m128i v241_vslo(__m128i a, __m128i b) {
    const int s = (_mm_extract_epi8(b, 15) >> 3) & 15;
    const __m128i ix = _mm_add_epi8(_mm_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15), _mm_set1_epi8((char)s));
    return _mm_shuffle_epi8(a, _mm_or_si128(ix, _mm_cmpgt_epi8(ix, _mm_set1_epi8(15)))); }
static inline __m128i v241_vsro(__m128i a, __m128i b) {
    const int s = (_mm_extract_epi8(b, 15) >> 3) & 15;
    return _mm_shuffle_epi8(a, _mm_sub_epi8(_mm_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15), _mm_set1_epi8((char)s))); }
static inline __m128  v241_f(__m128i x) { return _mm_castsi128_ps(v241_bs(x)); }
static inline __m128i v241_i(__m128 x)  { return v241_bs(_mm_castps_si128(x)); }
static inline __m128i v241_vperm(__m128i a, __m128i b, __m128i c) {
    const __m128i ix = _mm_and_si128(c, _mm_set1_epi8(0x0F));
    return _mm_blendv_epi8(_mm_shuffle_epi8(a, ix), _mm_shuffle_epi8(b, ix), _mm_slli_epi16(c, 3)); }
static inline __m128i v241_lvsl(uint8_t b) { return _mm_add_epi8(_mm_set1_epi8((char)b), _mm_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15)); }
static inline __m128i v241_lane32(uint32_t w, uint32_t k) {
    return _mm_and_si128(_mm_set1_epi32((int)w), _mm_cmpeq_epi32(_mm_set1_epi32((int)k), _mm_setr_epi32(0,1,2,3))); }
static inline __m128 v241_vmax(__m128 a, __m128 b) {   /* = the lifter's per-lane vmaxfp expression */
    __m128 r = _mm_and_ps(_mm_max_ps(a, b), _mm_max_ps(b, a));   /* ordered extreme + PPC +0 tie */
    r = _mm_blendv_ps(r, _mm_add_ps(b, b), _mm_cmpunord_ps(b, b));
    return _mm_blendv_ps(r, _mm_add_ps(a, a), _mm_cmpunord_ps(a, a)); }
static inline __m128 v241_vmin(__m128 a, __m128 b) {   /* = the lifter's per-lane vminfp expression */
    __m128 r = _mm_or_ps(_mm_min_ps(a, b), _mm_min_ps(b, a));    /* ordered extreme + PPC -0 tie */
    r = _mm_blendv_ps(r, _mm_add_ps(b, b), _mm_cmpunord_ps(b, b));
    return _mm_blendv_ps(r, _mm_add_ps(a, a), _mm_cmpunord_ps(a, a)); }
static inline uint32_t v241_cr6(__m128 m) { const int k = _mm_movemask_ps(m); return (k == 15 ? 8u : 0u) | (k == 0 ? 2u : 0u); }
static inline uint32_t v241_cr6i(__m128i m) { return v241_cr6(_mm_castsi128_ps(m)); }
static inline uint32_t v241_cr6b(__m128i m) { const int k = _mm_movemask_epi8(m); return (k == 0xFFFF ? 8u : 0u) | (k == 0 ? 2u : 0u); }
/* --vr-ab dispatcher: g_v241_vrsel (ppu_loader.cpp, env PPU_VR / PPU_VR_PHASE): -1 = new code, 2 = old code,
 * 0/1 = new code only in PS3_AB phases of that parity */
extern "C" int g_v241_vrsel;
extern "C" volatile int g_ab_phase;
#define V241_VR_PICK() (g_v241_vrsel < 0 || (g_v241_vrsel < 2 && (g_ab_phase & 1) == g_v241_vrsel))
'''

# v241B --vr also: scalar FP ops with ONE NaN test on the result instead of one per operand (+ result). x86 propagates
# any NaN input into the result, so "result is not NaN" implies "no input NaN and no invalid op" -> the old helper
# would return exactly r; otherwise the old helper itself computes the PPC NaN result. Placed before the first
# function (they use the preamble's ppu_fp_bin / ppu_fmadd_core).
FP_HELPERS = r'''/* v241B --vr: scalar FP fast forms (one NaN test) */
static inline double ppu_fadd_f(double a, double b) { const double r = a + b; return __builtin_expect(r != r, 0) ? ppu_fp_bin(a, b, r) : r; }
static inline double ppu_fsub_f(double a, double b) { const double r = a - b; return __builtin_expect(r != r, 0) ? ppu_fp_bin(a, b, r) : r; }
static inline double ppu_fmul_f(double a, double b) { const double r = a * b; return __builtin_expect(r != r, 0) ? ppu_fp_bin(a, b, r) : r; }
static inline double ppu_fdiv_f(double a, double b) { const double r = a / b; return __builtin_expect(r != r, 0) ? ppu_fp_bin(a, b, r) : r; }
static inline double ppu_fmadd_core_f(double a, double c, double b, int neg_b, int neg_res) {
    const double r = fma(a, c, neg_b ? -b : b);
    if (__builtin_expect(r != r, 0)) return ppu_fmadd_core(a, c, b, neg_b, neg_res);
    return neg_res ? -r : r; }
'''
FP_FAST = re.compile(r'\b(ppu_fadd|ppu_fsub|ppu_fmul|ppu_fdiv|ppu_fmadd_core)\(')

NATIVE_HOT_FNS = {
    'func_00369118': 'ppu_native_00369118',
    'func_00337030': 'ppu_native_00337030',
    'func_00385700': 'ppu_native_00385700',
    'func_002AF2F8': 'ppu_native_002AF2F8',
    'func_00221F90': 'ppu_native_00221F90',
    'func_0041AA70': 'ppu_native_0041AA70',
    'func_00361A30': 'ppu_native_00361A30',
    'func_0027FDF0': 'ppu_native_0027FDF0',
    'func_003546A0': 'ppu_native_003546A0',
    'func_00354F20': 'ppu_native_00354F20',
    'func_00361B78': 'ppu_native_00361B78',
    'func_0032DC80': 'ppu_native_0032DC80',
    'func_00354780': 'ppu_native_00354780',
    'func_0041D028': 'ppu_native_0041D028',
    'func_004BCB70': 'ppu_native_004BCB70',
    'func_0041FC38': 'ppu_native_0041FC38',
    'func_00449FC0': 'ppu_native_00449FC0',
    'func_002208A0': 'ppu_native_002208A0',
    'func_002CFFE0': 'ppu_native_002CFFE0',
    'func_0041DC00': 'ppu_native_0041DC00',
    'func_001167C8': 'ppu_native_001167C8',
    'func_0021B068': 'ppu_native_0021B068',
    'func_00207D10': 'ppu_native_00207D10',
    'func_000B0880': 'ppu_native_000B0880',
    'func_0025E418': 'ppu_native_0025E418',
    'func_003F2EA0': 'ppu_native_003F2EA0',
    'func_002CF5C8': 'ppu_native_002CF5C8',
    'func_00362680': 'ppu_native_00362680',
    'func_00260C10': 'ppu_native_00260C10',
    'func_000285A0': 'ppu_native_000285A0',
    'func_00024A10': 'ppu_native_00024A10',
    'func_0025AA18': 'ppu_native_0025AA18',
    'func_003F3B28': 'ppu_native_003F3B28',
    'func_00114BC0': 'ppu_native_00114BC0',
    'func_003243F8': 'ppu_native_003243F8',
    'func_002235C0': 'ppu_native_002235C0',
    'func_00323E40': 'ppu_native_00323E40',
    'func_000B0ED0': 'ppu_native_000B0ED0',
    'func_003D6130': 'ppu_native_003D6130',
    'func_0021FB90': 'ppu_native_0021FB90',
    'func_00114F60': 'ppu_native_00114F60',
    'func_00261360': 'ppu_native_00261360',
    'func_004841F0': 'ppu_native_004841F0',
    'func_00222D30': 'ppu_native_00222D30',
    'func_003F3890': 'ppu_native_003F3890',
    'func_00362480': 'ppu_native_00362480',
    'func_00387640': 'ppu_native_00387640',
    'func_000286D8': 'ppu_native_000286D8',
    'func_00202D00': 'ppu_native_00202D00',
    'func_000DB480': 'ppu_native_000DB480',
    'func_00219BA8': 'ppu_native_00219BA8',
    'func_0025B7D8': 'ppu_native_0025B7D8',
    'func_00355188': 'ppu_native_00355188',
    'func_00114250': 'ppu_native_00114250',
    'func_00202D98': 'ppu_native_00202D98',
    'func_0032DB80': 'ppu_native_0032DB80',
    'func_002039A0': 'ppu_native_002039A0',
    'func_0037F258': 'ppu_native_0037F258',
    'func_0025B9C8': 'ppu_native_0025B9C8',
    'func_00362588': 'ppu_native_00362588',
    'func_003559D0': 'ppu_native_003559D0',
    'func_003530A0': 'ppu_native_003530A0',
    'func_0025CD40': 'ppu_native_0025CD40',
    'func_00354D88': 'ppu_native_00354D88',
    'func_00355420': 'ppu_native_00355420',
    'func_00355B10': 'ppu_native_00355B10',
}
NATIVE_HOT_INC = '#include "ppu_native_hot.h"\n'

V = r'ctx->vr\[(\d+)\]'
X = r'([^;{}]+?)'     # an ea expression
def _rx(t):
    t = re.escape(t).replace(r'V', V).replace(r'XX', X).replace(r'NN', r'(\d+)')
    return re.compile(t)
def _v(n): return 'ctx->vr[%s]' % n


def _vr_copy_or_zero(kind, d, a, b):
    if a == b:
        if kind in ('xor', 'andc'):
            return '%s = _mm_setzero_si128();' % _v(d)
        if d == a:
            return '(void)0;'
        return '%s = %s;' % (_v(d), _v(a))
    if kind == 'xor':
        return '%s = _mm_xor_si128(%s, %s);' % (_v(d), _v(a), _v(b))
    if kind == 'or':
        return '%s = _mm_or_si128(%s, %s);' % (_v(d), _v(a), _v(b))
    if kind == 'and':
        return '%s = _mm_and_si128(%s, %s);' % (_v(d), _v(a), _v(b))
    return '%s = _mm_andnot_si128(%s, %s);' % (_v(d), _v(b), _v(a))


def _vr_cmpgt_emit(ety, n, m):
    if m.group(4) and m.group(5) != m.group(6):
        return None
    a, b, d = _v(m.group(1)), _v(m.group(2)), _v(m.group(3))
    if ety == 'int32_t':
        cmp_e = '_mm_cmpgt_epi32(v241_bs(%s), v241_bs(%s))' % (a, b)
    elif ety == 'uint32_t':
        cmp_e = ('_mm_cmpgt_epi32(_mm_xor_si128(v241_bs(%s), _mm_set1_epi32((int)0x80000000u)), '
                 '_mm_xor_si128(v241_bs(%s), _mm_set1_epi32((int)0x80000000u)))') % (a, b)
    elif ety == 'int16_t':
        cmp_e = '_mm_cmpgt_epi16(v241_bsh(%s), v241_bsh(%s))' % (a, b)
    elif ety == 'uint16_t':
        cmp_e = ('_mm_cmpgt_epi16(_mm_xor_si128(v241_bsh(%s), _mm_set1_epi16((short)-32768)), '
                 '_mm_xor_si128(v241_bsh(%s), _mm_set1_epi16((short)-32768)))') % (a, b)
    elif ety == 'int8_t':
        cmp_e = '_mm_cmpgt_epi8(%s, %s)' % (a, b)
    else:
        cmp_e = ('_mm_cmpgt_epi8(_mm_xor_si128(%s, _mm_set1_epi8(-128)), '
                 '_mm_xor_si128(%s, _mm_set1_epi8(-128)))') % (a, b)
    cr6 = (' ctx->cr=(ctx->cr & ~(0xFu<<%s))|(v241_cr6b(_m)<<%s);' % (m.group(5), m.group(5))) if m.group(4) else ''
    return '{ const __m128i _m = %s; %s = _m;%s }' % (cmp_e, d, cr6)


def _vr_addsub_emit(w, op, m):
    a, b, d = _v(m.group(1)), _v(m.group(2)), _v(m.group(3))
    if w == 1:
        fn = '_mm_add_epi8' if op == '+' else '_mm_sub_epi8'
        return '%s = %s(%s, %s);' % (d, fn, a, b)
    if w == 2:
        fn = '_mm_add_epi16' if op == '+' else '_mm_sub_epi16'
        return '%s = v241_bsh(%s(v241_bsh(%s), v241_bsh(%s)));' % (d, fn, a, b)
    fn = '_mm_add_epi32' if op == '+' else '_mm_sub_epi32'
    return '%s = v241_bs(%s(v241_bs(%s), v241_bs(%s)));' % (d, fn, a, b)


def _vr_minmax_be_emit(ty, op, m):
    a, b, d = _v(m.group(1)), _v(m.group(2)), _v(m.group(3))
    is_max = (op == '>')
    if ty == 'int32_t':
        return '%s = v241_bs(%s(v241_bs(%s), v241_bs(%s)));' % (d, '_mm_max_epi32' if is_max else '_mm_min_epi32', a, b)
    if ty == 'uint32_t':
        return '%s = v241_bs(%s(v241_bs(%s), v241_bs(%s)));' % (d, '_mm_max_epu32' if is_max else '_mm_min_epu32', a, b)
    if ty == 'int16_t':
        return '%s = v241_bsh(%s(v241_bsh(%s), v241_bsh(%s)));' % (d, '_mm_max_epi16' if is_max else '_mm_min_epi16', a, b)
    return '%s = v241_bsh(%s(v241_bsh(%s), v241_bsh(%s)));' % (d, '_mm_max_epu16' if is_max else '_mm_min_epu16', a, b)


def _vr_vcfsx_scaled_emit(m):
    scale = int(m.group(2))
    if scale <= 0 or (scale & (scale - 1)) != 0 or scale > (1 << 31):
        return None
    return '%s = v241_i(_mm_mul_ps(_mm_cvtepi32_ps(v241_bs(%s)), _mm_set1_ps(1.0f / %d.0f)));' % (
        _v(m.group(3)), _v(m.group(1)), scale)


def _vr_mrghb_emit(m):
    idxs = m.group(*range(4, 20))
    if idxs == tuple(str(i // 2) for i in range(16)):
        return '%s = _mm_unpacklo_epi8(%s, %s);' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))
    if idxs == tuple(str(8 + i // 2) for i in range(16)):
        return '%s = _mm_unpackhi_epi8(%s, %s);' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))
    return None


F = lambda n: 'v241_f(%s)' % _v(n)
VR_RULES = [
 # stvx: the cached local never escapes -- an out-of-line store gets a temporary copy
 (_rx('{ uint64_t ea = XX; ppu_stvx16((uint32_t)ea, &V); }'),
  lambda m: '{ uint64_t ea = %s; __m128i _t = %s; ppu_stvx16((uint32_t)ea, &_t); }' % (m.group(1), _v(m.group(2)))),
 # lvx
 (_rx('{ uint64_t ea = XX; memcpy(&V, vm_base + (uint32_t)ea, 16); }'),
  lambda m: '{ uint64_t ea = %s; %s = _mm_loadu_si128((const __m128i*)(vm_base + (uint32_t)ea)); }' % (m.group(1), _v(m.group(2)))),
 # lvewx (word-aligned ea: the word lands in lane (ea & 15) / 4, the rest is zero)
 (_rx('{ uint64_t ea = XX; ea &= ~3ULL; memset(&V, 0, 16); memcpy((uint8_t*)&V + (ea & 15), vm_base + (uint32_t)ea, 4); }'),
  lambda m: (None if m.group(2) != m.group(3) else
             '{ uint64_t ea = %s; ea &= ~3ULL; uint32_t _w; memcpy(&_w, vm_base + (uint32_t)ea, 4); %s = v241_lane32(_w, (uint32_t)(ea & 15) >> 2); }'
             % (m.group(1), _v(m.group(2))))),
 # vspltw
 (_rx('{ uint32_t* d = (uint32_t*)&V; uint32_t val = ((uint32_t*)&V)[NN]; d[0] = d[1] = d[2] = d[3] = val; }'),
  lambda m: None if int(m.group(3)) > 3 else '%s = _mm_shuffle_epi32(%s, 0x%02X);' % (_v(m.group(1)), _v(m.group(2)), 0x55 * int(m.group(3)))),
 # vmaddfp / vnmsubfp / vaddfp / vsubfp
 (_rx('{ float a[4],b[4],c[4],d[4]; ppu_vldf4(&V,a); ppu_vldf4(&V,b); ppu_vldf4(&V,c); for(int i=0;i<4;i++) d[i]=a[i]*c[i]+b[i]; ppu_vstf4(&V,d); }'),
  lambda m: '%s = v241_i(_mm_add_ps(_mm_mul_ps(%s, %s), %s));' % (_v(m.group(4)), F(m.group(1)), F(m.group(3)), F(m.group(2)))),
 (_rx('{ float a[4],b[4],c[4],d[4]; ppu_vldf4(&V,a); ppu_vldf4(&V,b); ppu_vldf4(&V,c); for(int i=0;i<4;i++) d[i]=b[i]-a[i]*c[i]; ppu_vstf4(&V,d); }'),
  lambda m: '%s = v241_i(_mm_sub_ps(%s, _mm_mul_ps(%s, %s)));' % (_v(m.group(4)), F(m.group(2)), F(m.group(1)), F(m.group(3)))),
 (_rx('{ float a[4],b[4],d[4]; ppu_vldf4(&V,a); ppu_vldf4(&V,b); for(int i=0;i<4;i++) d[i]=a[i]+b[i]; ppu_vstf4(&V,d); }'),
  lambda m: '%s = v241_i(_mm_add_ps(%s, %s));' % (_v(m.group(3)), F(m.group(1)), F(m.group(2)))),
 (_rx('{ float a[4],b[4],d[4]; ppu_vldf4(&V,a); ppu_vldf4(&V,b); for(int i=0;i<4;i++) d[i]=a[i]-b[i]; ppu_vstf4(&V,d); }'),
  lambda m: '%s = v241_i(_mm_sub_ps(%s, %s));' % (_v(m.group(3)), F(m.group(1)), F(m.group(2)))),
 # vrsqrtefp / vrefp (the lifter computes them exactly: 1/sqrt, 1/x)
 (_rx('{ float b[4],d[4]; ppu_vldf4(&V,b); for(int i=0;i<4;i++) d[i]=1.0f/sqrtf(b[i]); ppu_vstf4(&V,d); }'),
  lambda m: '%s = v241_i(_mm_div_ps(_mm_set1_ps(1.0f), _mm_sqrt_ps(%s)));' % (_v(m.group(2)), F(m.group(1)))),
 (_rx('{ float b[4],d[4]; ppu_vldf4(&V,b); for(int i=0;i<4;i++) d[i]=1.0f/b[i]; ppu_vstf4(&V,d); }'),
  lambda m: '%s = v241_i(_mm_div_ps(_mm_set1_ps(1.0f), %s));' % (_v(m.group(2)), F(m.group(1)))),
 # vcfsx (scale 0)
 (_rx('{ uint32_t bi[4]; ppu_vldu4(&V,bi); float d[4]; for(int i=0;i<4;i++) d[i]=(float)(int32_t)bi[i]; ppu_vstf4(&V,d); }'),
  lambda m: '%s = v241_i(_mm_cvtepi32_ps(v241_bs(%s)));' % (_v(m.group(2)), _v(m.group(1)))),
 # logic (self-xor/self-andc -> zero, self-or/self-and -> copy/noop)
 (_rx('{ uint64_t* d = (uint64_t*)&V; uint64_t* a = (uint64_t*)&V; uint64_t* b = (uint64_t*)&V; d[0] = a[0] ^ b[0]; d[1] = a[1] ^ b[1]; }'),
  lambda m: _vr_copy_or_zero('xor', m.group(1), m.group(2), m.group(3))),
 (_rx('{ uint64_t* d = (uint64_t*)&V; uint64_t* a = (uint64_t*)&V; uint64_t* b = (uint64_t*)&V; d[0] = a[0] | b[0]; d[1] = a[1] | b[1]; }'),
  lambda m: _vr_copy_or_zero('or', m.group(1), m.group(2), m.group(3))),
 (_rx('{ uint64_t* d=(uint64_t*)&V; uint64_t* a=(uint64_t*)&V; uint64_t* b=(uint64_t*)&V; for(int i=0;i<2;i++) d[i]=a[i]&b[i]; }'),
  lambda m: _vr_copy_or_zero('and', m.group(1), m.group(2), m.group(3))),
 (_rx('{ uint64_t* d=(uint64_t*)&V; uint64_t* a=(uint64_t*)&V; uint64_t* b=(uint64_t*)&V; d[0]=a[0]&~b[0]; d[1]=a[1]&~b[1]; }'),
  lambda m: _vr_copy_or_zero('andc', m.group(1), m.group(2), m.group(3))),
 (_rx('{ uint64_t* d=(uint64_t*)&V; uint64_t* a=(uint64_t*)&V; uint64_t* b=(uint64_t*)&V; uint64_t* c=(uint64_t*)&V; d[0]=(a[0]&~c[0])|(b[0]&c[0]); d[1]=(a[1]&~c[1])|(b[1]&c[1]); }'),
  lambda m: '%s = _mm_or_si128(_mm_andnot_si128(%s, %s), _mm_and_si128(%s, %s));' % (
      _v(m.group(1)), _v(m.group(4)), _v(m.group(2)), _v(m.group(3)), _v(m.group(4)))),
 # vsldoi
 (_rx('{ uint8_t tmp[32]; memcpy(tmp, &V, 16); memcpy(tmp+16, &V, 16); memcpy(&V, tmp + NN, 16); }'),
  lambda m: None if int(m.group(4)) > 16 else '%s = _mm_alignr_epi8(%s, %s, %d);' % (_v(m.group(3)), _v(m.group(2)), _v(m.group(1)), int(m.group(4)))),
 # vperm
 (_rx('{ uint8_t* a = (uint8_t*)&V; uint8_t* b = (uint8_t*)&V; uint8_t* c = (uint8_t*)&V; uint8_t* d = (uint8_t*)&V; uint8_t tmp[16]; for (int i = 0; i < 16; i++) { uint8_t sel = c[i] & 0x1F; tmp[i] = (sel < 16) ? a[sel] : b[sel - 16]; } memcpy(d, tmp, 16); }'),
  lambda m: '%s = v241_vperm(%s, %s, %s);' % (_v(m.group(4)), _v(m.group(1)), _v(m.group(2)), _v(m.group(3)))),
 # vmrghw / vmrglw
 (_rx('{ uint32_t* d=(uint32_t*)&V; uint32_t* a=(uint32_t*)&V; uint32_t* b=(uint32_t*)&V; uint32_t t[4]; t[0]=a[NN]; t[1]=b[NN]; t[2]=a[NN]; t[3]=b[NN]; memcpy(d, t, 16); }'),
  lambda m: ('%s = _mm_unpacklo_epi32(%s, %s);' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))
             if m.group(4, 5, 6, 7) == ('0', '0', '1', '1') else
             '%s = _mm_unpackhi_epi32(%s, %s);' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))
             if m.group(4, 5, 6, 7) == ('2', '2', '3', '3') else None)),
 # vmrghh / vmrglh
 (_rx('{ uint16_t* d=(uint16_t*)&V; uint16_t* a=(uint16_t*)&V; uint16_t* b=(uint16_t*)&V; uint16_t t[8]; t[0]=a[NN]; t[1]=b[NN]; t[2]=a[NN]; t[3]=b[NN]; t[4]=a[NN]; t[5]=b[NN]; t[6]=a[NN]; t[7]=b[NN]; memcpy(d, t, 16); }'),
  lambda m: ('%s = _mm_unpacklo_epi16(%s, %s);' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))
             if m.group(*range(4, 12)) == ('0', '0', '1', '1', '2', '2', '3', '3') else
             '%s = _mm_unpackhi_epi16(%s, %s);' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))
             if m.group(*range(4, 12)) == ('4', '4', '5', '5', '6', '6', '7', '7') else None)),
 # vspltisw / vspltish
 (re.compile(r'\{ uint32_t v\[4\]; for\(int i=0;i<4;i\+\+\) v\[i\]=\(uint32_t\)\(int32_t\)(-?\d+); ppu_vstu4\(&' + V + r',v\); \}'),
  lambda m: '%s = _mm_set1_epi32(%d);' % (_v(m.group(2)), _s32(_bswap32(int(m.group(1)))))),
 (re.compile(r'\{ uint8_t\* p=\(uint8_t\*\)&' + V + r'; uint16_t hv=\(uint16_t\)\(\(int16_t\)(-?\d+)\); for\(int i=0;i<8;i\+\+\)\{ p\[i\*2\]=\(uint8_t\)\(hv>>8\); p\[i\*2\+1\]=\(uint8_t\)hv; \} \}'),
  lambda m: '%s = _mm_set1_epi16(%d);' % (_v(m.group(1)), _s16(_bswap16(int(m.group(2)))))),
 # lvsl / lvsr
 (re.compile(r'\{ uint8_t b = (\(uint8_t\)\([^;{}]+\)); for \(int i = 0; i < 16; i\+\+\) \(\(uint8_t\*\)&' + V + r'\)\[i\] = b \+ i; \}'),
  lambda m: '{ uint8_t b = %s; %s = v241_lvsl(b); }' % (m.group(1), _v(m.group(2)))),
 # float compares (vcmpgtfp / vcmpgefp / vcmpeqfp, with and without the CR6 dot form)
 (re.compile(r'\{ float a\[4\],b\[4\]; ppu_vldf4\(&' + V + r',a\); ppu_vldf4\(&' + V + r',b\); uint32_t d\[4\]; int t=0; for\(int i=0;i<4;i\+\+\)\{ int r=\(a\[i\](>|>=|==)b\[i\]\); d\[i\]=r\?~0u:0u; t\+=r; \} memcpy\(&' + V
             + r', d, 16\);( uint32_t c6=\(t==4\?8u:0u\)\|\(t==0\?2u:0u\); ctx->cr=\(ctx->cr & ~\(0xFu<<(\d+)\)\)\|\(c6<<(\d+)\);)? \}'),
  lambda m: (None if (m.group(5) and m.group(6) != m.group(7)) else
             ('{ const __m128 _m = _mm_%s_ps(%s, %s); %s = _mm_castps_si128(_m);%s }' % (
                 {'>': 'cmpgt', '>=': 'cmpge', '==': 'cmpeq'}[m.group(3)], F(m.group(1)), F(m.group(2)), _v(m.group(4)),
                 (' ctx->cr=(ctx->cr & ~(0xFu<<%s))|(v241_cr6(_m)<<%s);' % (m.group(6), m.group(6))) if m.group(5) else '')))),
 # vcmpequw (lane equality is byte-order independent)
 (re.compile(r'\{ uint32_t a\[4\],b\[4\]; ppu_vldu4\(&' + V + r',a\); ppu_vldu4\(&' + V + r',b\); uint32_t d\[4\]; int t=0; for\(int i=0;i<4;i\+\+\)\{ int r=\(a\[i\]==b\[i\]\); d\[i\]=r\?~0u:0u; t\+=r; \} memcpy\(&' + V
             + r', d, 16\);( uint32_t c6=\(t==4\?8u:0u\)\|\(t==0\?2u:0u\); ctx->cr=\(ctx->cr & ~\(0xFu<<(\d+)\)\)\|\(c6<<(\d+)\);)? \}'),
  lambda m: (None if (m.group(4) and m.group(5) != m.group(6)) else
             ('{ const __m128i _m = _mm_cmpeq_epi32(%s, %s); %s = _m;%s }' % (
                 _v(m.group(1)), _v(m.group(2)), _v(m.group(3)),
                 (' ctx->cr=(ctx->cr & ~(0xFu<<%s))|(v241_cr6i(_m)<<%s);' % (m.group(5), m.group(5))) if m.group(4) else '')))),
 # vmaxfp / vminfp
 (_rx('{ float a[4],b[4],d[4]; ppu_vldf4(&V,a); ppu_vldf4(&V,b); for(int i=0;i<4;i++) d[i] = (a[i]!=a[i]) ? a[i]+a[i] : (b[i]!=b[i]) ? b[i]+b[i] : ((a[i]>b[i]) ? a[i] : (b[i]>a[i]) ? b[i] : (signbit(a[i]) ? b[i] : a[i])); ppu_vstf4(&V,d); }'),
  lambda m: '%s = v241_i(v241_vmax(%s, %s));' % (_v(m.group(3)), F(m.group(1)), F(m.group(2)))),
 (_rx('{ float a[4],b[4],d[4]; ppu_vldf4(&V,a); ppu_vldf4(&V,b); for(int i=0;i<4;i++) d[i] = (a[i]!=a[i]) ? a[i]+a[i] : (b[i]!=b[i]) ? b[i]+b[i] : ((a[i]<b[i]) ? a[i] : (b[i]<a[i]) ? b[i] : (signbit(a[i]) ? a[i] : b[i])); ppu_vstf4(&V,d); }'),
  lambda m: '%s = v241_i(v241_vmin(%s, %s));' % (_v(m.group(3)), F(m.group(1)), F(m.group(2)))),
 # vslw / vsrw / vsraw
 (_rx('{ uint32_t a[4],b[4],d[4]; ppu_vldu4(&V,a); ppu_vldu4(&V,b); for(int i=0;i<4;i++) d[i]=a[i]<<(b[i]&31u); ppu_vstu4(&V,d); }'),
  lambda m: '%s = v241_bs(v241_sllv(v241_bs(%s), _mm_and_si128(v241_bs(%s), _mm_set1_epi32(31))));' % (_v(m.group(3)), _v(m.group(1)), _v(m.group(2)))),
 (_rx('{ uint32_t a[4],b[4],d[4]; ppu_vldu4(&V,a); ppu_vldu4(&V,b); for(int i=0;i<4;i++) d[i]=a[i]>>(b[i]&31u); ppu_vstu4(&V,d); }'),
  lambda m: '%s = v241_bs(v241_srlv(v241_bs(%s), _mm_and_si128(v241_bs(%s), _mm_set1_epi32(31))));' % (_v(m.group(3)), _v(m.group(1)), _v(m.group(2)))),
 (_rx('{ uint32_t a[4],b[4],d[4]; ppu_vldu4(&V,a); ppu_vldu4(&V,b); for(int i=0;i<4;i++) d[i]=(uint32_t)((int32_t)a[i]>>(b[i]&31u)); ppu_vstu4(&V,d); }'),
  lambda m: '%s = v241_bs(v241_srav(v241_bs(%s), _mm_and_si128(v241_bs(%s), _mm_set1_epi32(31))));' % (_v(m.group(3)), _v(m.group(1)), _v(m.group(2)))),
 # --- extended SSE4.1 rules (appended to preserve indices 0..27 for PPU_VR_RULES_OFF) ---
 # vmulfp
 (_rx('{ float a[4],b[4],d[4]; ppu_vldf4(&V,a); ppu_vldf4(&V,b); for(int i=0;i<4;i++) d[i]=a[i]*b[i]; ppu_vstf4(&V,d); }'),
  lambda m: '%s = v241_i(_mm_mul_ps(%s, %s));' % (_v(m.group(3)), F(m.group(1)), F(m.group(2)))),
 # vnor
 (_rx('{ uint64_t* d=(uint64_t*)&V; uint64_t* a=(uint64_t*)&V; uint64_t* b=(uint64_t*)&V; d[0]=~(a[0]|b[0]); d[1]=~(a[1]|b[1]); }'),
  lambda m: '%s = _mm_xor_si128(_mm_or_si128(%s, %s), _mm_set1_epi32(-1));' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))),
 # vspltisb
 (re.compile(r'\{ memset\(&' + V + r', \(uint8_t\)(-?\d+), 16\); \}'),
  lambda m: '%s = _mm_set1_epi8((char)(uint8_t)(%d));' % (_v(m.group(1)), int(m.group(2)) & 0xFF)),
 # vmrghb / vmrglb (unrolled template from ppu_lifter.py)
 (_rx('{ uint8_t* d=(uint8_t*)&V; uint8_t* a=(uint8_t*)&V; uint8_t* b=(uint8_t*)&V; uint8_t t[16]; '
      't[0]=a[NN]; t[1]=b[NN]; t[2]=a[NN]; t[3]=b[NN]; t[4]=a[NN]; t[5]=b[NN]; t[6]=a[NN]; t[7]=b[NN]; '
      't[8]=a[NN]; t[9]=b[NN]; t[10]=a[NN]; t[11]=b[NN]; t[12]=a[NN]; t[13]=b[NN]; t[14]=a[NN]; t[15]=b[NN]; memcpy(d, t, 16); }'),
  _vr_mrghb_emit),
 # vrfim / vrfin / vrfiz / vrfip (SSE4.1 roundps, exact IEEE-754)
 (_rx('{ float b[4],d[4]; ppu_vldf4(&V,b); for(int i=0;i<4;i++) d[i]=floorf(b[i]); ppu_vstf4(&V,d); }'),
  lambda m: '%s = v241_i(_mm_round_ps(%s, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));' % (_v(m.group(2)), F(m.group(1)))),
 (_rx('{ float b[4],d[4]; ppu_vldf4(&V,b); for(int i=0;i<4;i++) d[i]=ceilf(b[i]); ppu_vstf4(&V,d); }'),
  lambda m: '%s = v241_i(_mm_round_ps(%s, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC));' % (_v(m.group(2)), F(m.group(1)))),
 (_rx('{ float b[4],d[4]; ppu_vldf4(&V,b); for(int i=0;i<4;i++) d[i]=truncf(b[i]); ppu_vstf4(&V,d); }'),
  lambda m: '%s = v241_i(_mm_round_ps(%s, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));' % (_v(m.group(2)), F(m.group(1)))),
 (_rx('{ float b[4],d[4]; ppu_vldf4(&V,b); for(int i=0;i<4;i++) d[i]=nearbyintf(b[i]); ppu_vstf4(&V,d); }'),
  lambda m: '%s = v241_i(_mm_round_ps(%s, _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC));' % (_v(m.group(2)), F(m.group(1)))),
 # vcfsx (power-of-2 scale > 0)
 (re.compile(r'\{ uint32_t bi\[4\]; ppu_vldu4\(&' + V + r',bi\); float d\[4\]; for\(int i=0;i<4;i\+\+\) d\[i\]=\(float\)\(int32_t\)bi\[i\] / (\d+)\.0f; ppu_vstf4\(&' + V + r',d\); \}'),
  _vr_vcfsx_scaled_emit),
 # vrlw
 (_rx('{ uint32_t a[4],b[4],d[4]; ppu_vldu4(&V,a); ppu_vldu4(&V,b); for(int i=0;i<4;i++){ uint32_t s=b[i]&31u; d[i]=s?((a[i]<<s)|(a[i]>>(32u-s))):a[i]; } ppu_vstu4(&V,d); }'),
  lambda m: ('{ const __m128i _a = v241_bs(%s); const __m128i _s = _mm_and_si128(v241_bs(%s), _mm_set1_epi32(31)); '
             '%s = v241_bs(_mm_or_si128(v241_sllv(_a, _s), v241_srlv(_a, _mm_and_si128(_mm_sub_epi32(_mm_setzero_si128(), _s), _mm_set1_epi32(31))))); }')
             % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))),
 # vslo / vsro
 (_rx('{ uint8_t a_[16], r_[16]; memcpy(a_, &V, 16); const unsigned s_ = (((const uint8_t*)&V)[15] >> 3) & 15u; for (unsigned i_ = 0; i_ < 16u; i_++) r_[i_] = (i_ + s_ < 16u) ? a_[i_ + s_] : 0; memcpy(&V, r_, 16); }'),
  lambda m: '%s = v241_vslo(%s, %s);' % (_v(m.group(3)), _v(m.group(1)), _v(m.group(2)))),
 (_rx('{ uint8_t a_[16], r_[16]; memcpy(a_, &V, 16); const unsigned s_ = (((const uint8_t*)&V)[15] >> 3) & 15u; for (unsigned i_ = 0; i_ < 16u; i_++) r_[i_] = (i_ >= s_) ? a_[i_ - s_] : 0; memcpy(&V, r_, 16); }'),
  lambda m: '%s = v241_vsro(%s, %s);' % (_v(m.group(3)), _v(m.group(1)), _v(m.group(2)))),
 # vcmpequb / vcmpequh
 (_rx('{ uint8_t* d=(uint8_t*)&V; uint8_t* a=(uint8_t*)&V; uint8_t* b=(uint8_t*)&V; for(int i=0;i<16;i++) d[i]=a[i]==b[i]?0xFFu:0u; }'),
  lambda m: '%s = _mm_cmpeq_epi8(%s, %s);' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))),
 (_rx('{ uint16_t* a=(uint16_t*)&V; uint16_t* b=(uint16_t*)&V; uint16_t* d=(uint16_t*)&V; for(int i=0;i<8;i++) d[i]=a[i]==b[i]?(uint16_t)~0:0; }'),
  lambda m: '%s = _mm_cmpeq_epi16(%s, %s);' % (_v(m.group(3)), _v(m.group(1)), _v(m.group(2)))),
 # vaddubm/vsububm/vadduhm/vsubuhm/vadduwm/vsubuwm
]

for _ty, _cnt, _w in [('uint8_t', 16, 1), ('uint16_t', 8, 2), ('uint32_t', 4, 4)]:
    for _op in ('+', '-'):
        _pat = (r'\{ const uint8_t\* a=\(const uint8_t\*\)&' + V + r'; const uint8_t\* b=\(const uint8_t\*\)&' + V
                + r'; uint8_t d\[16\]; for\(int i=0;i<' + str(_cnt) + r';i\+\+\)\{ ' + _ty + r' x=0,y=0; '
                r'for\(int k=0;k<' + str(_w) + r';k\+\+\)\{ x=\(' + _ty + r'\)\(\(x<<8\)\|a\[i\*' + str(_w) + r'\+k\]\); '
                r'y=\(' + _ty + r'\)\(\(y<<8\)\|b\[i\*' + str(_w) + r'\+k\]\); \} '
                + _ty + r' r=\(' + _ty + r'\)\(x' + re.escape(_op) + r'y\); '
                r'for\(int k=0;k<' + str(_w) + r';k\+\+\) d\[i\*' + str(_w) + r'\+k\]=\(uint8_t\)\(r>>\(8\*\(' + str(_w) + r'-1-k\)\)\); \} '
                r'memcpy\(&' + V + r', d, 16\); \}')
        VR_RULES.append((re.compile(_pat), lambda m, _ww=_w, _oo=_op: _vr_addsub_emit(_ww, _oo, m)))

for _ety, _uty, _cnt, _w in [('int8_t', 'uint8_t', 16, 1), ('uint8_t', 'uint8_t', 16, 1),
                              ('int16_t', 'uint16_t', 8, 2), ('uint16_t', 'uint16_t', 8, 2),
                              ('int32_t', 'uint32_t', 4, 4), ('uint32_t', 'uint32_t', 4, 4)]:
    _pat = (r'\{ const uint8_t\* a=\(const uint8_t\*\)&' + V + r'; const uint8_t\* b=\(const uint8_t\*\)&' + V
            + r'; uint8_t d\[16\]; int t=0; for\(int i=0;i<' + str(_cnt) + r';i\+\+\)\{ ' + _uty + r' x=0,y=0; '
            r'for\(int k=0;k<' + str(_w) + r';k\+\+\)\{ x=\(' + _uty + r'\)\(\(x<<8\)\|a\[i\*' + str(_w) + r'\+k\]\); '
            r'y=\(' + _uty + r'\)\(\(y<<8\)\|b\[i\*' + str(_w) + r'\+k\]\); \} '
            r'int gt=\(\(' + _ety + r'\)x>\(' + _ety + r'\)y\); '
            r'for\(int k=0;k<' + str(_w) + r';k\+\+\) d\[i\*' + str(_w) + r'\+k\]=gt\?0xFFu:0x00u; t\+=gt; \} '
            r'memcpy\(&' + V + r', d, 16\);( uint32_t c6=\(t==' + str(_cnt) + r'\?8u:0u\)\|\(t==0\?2u:0u\); ctx->cr=\(ctx->cr & ~\(0xFu<<(\d+)\)\)\|\(c6<<(\d+)\);)? \}')
    VR_RULES.append((re.compile(_pat), lambda m, _ee=_ety, _nn=_cnt: _vr_cmpgt_emit(_ee, _nn, m)))

for _ty, _cnt, _w in [('uint16_t', 8, 2), ('int16_t', 8, 2), ('uint32_t', 4, 4), ('int32_t', 4, 4)]:
    for _op in ('>', '<'):
        _pat = (r'\{ const uint8_t\* a=\(const uint8_t\*\)&' + V + r'; const uint8_t\* b=\(const uint8_t\*\)&' + V
                + r'; uint8_t o\[16\]; for\(int i=0;i<' + str(_cnt) + r';i\+\+\)\{ uint32_t ux=0,uy=0; '
                r'for\(int k=0;k<' + str(_w) + r';k\+\+\)\{ ux=\(ux<<8\)\|a\[i\*' + str(_w) + r'\+k\]; uy=\(uy<<8\)\|b\[i\*' + str(_w) + r'\+k\]; \} '
                + _ty + r' x=\(' + _ty + r'\)ux, y=\(' + _ty + r'\)uy; ' + _ty + r' r=\(x' + _op + r'y\)\?x:y; '
                r'for\(int k=0;k<' + str(_w) + r';k\+\+\) o\[i\*' + str(_w) + r'\+k\]=\(uint8_t\)\(\(\(' + _ty + r'\)r\)>>\(8\*\(' + str(_w) + r'-1-k\)\)\); \} '
                r'memcpy\(&' + V + r', o, 16\); \}')
        VR_RULES.append((re.compile(_pat), lambda m, _tt=_ty, _oo=_op: _vr_minmax_be_emit(_tt, _oo, m)))

for _ty, _op, _fn in [('uint8_t', '>', '_mm_max_epu8'), ('uint8_t', '<', '_mm_min_epu8'),
                       ('int8_t', '>', '_mm_max_epi8'), ('int8_t', '<', '_mm_min_epi8')]:
    _pat = (r'\{ ' + _ty + r'\* d=\(' + _ty + r'\*\)&' + V + r'; ' + _ty + r'\* a=\(' + _ty + r'\*\)&' + V
            + r'; ' + _ty + r'\* b=\(' + _ty + r'\*\)&' + V
            + r'; for\(int i=0;i<16;i\+\+\) d\[i\]=a\[i\]' + _op + r'b\[i\]\?a\[i\]:b\[i\]; \}')
    VR_RULES.append((re.compile(_pat), lambda m, _f=_fn: '%s = %s(%s, %s);' % (_v(m.group(1)), _f, _v(m.group(2)), _v(m.group(3)))))

VR_RULES.extend([
 (_rx('{ int8_t* d=(int8_t*)&V; int8_t* a=(int8_t*)&V; int8_t* b=(int8_t*)&V; for(int i=0;i<16;i++){int32_t r=(int32_t)a[i]+(int32_t)b[i]; d[i]=(int8_t)(r>127?127:r<-128?-128:r);} }'),
  lambda m: '%s = _mm_adds_epi8(%s, %s);' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))),
 (_rx('{ uint8_t* d=(uint8_t*)&V; uint8_t* a=(uint8_t*)&V; uint8_t* b=(uint8_t*)&V; for(int i=0;i<16;i++){int32_t r=(int32_t)a[i]-(int32_t)b[i]; d[i]=(uint8_t)(r<0?0:r);} }'),
  lambda m: '%s = _mm_subs_epu8(%s, %s);' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))),
 # --- Wave 44E extended SSE4.1/SSSE3 rules (strictly appended after existing indices) ---
 # vcfux (unscaled): exact split hi*65536 + lo rounds once for all uint32_t values
 (_rx('{ uint32_t bi[4]; ppu_vldu4(&V,bi); float d[4]; for(int i=0;i<4;i++) d[i]=(float)(uint32_t)bi[i]; ppu_vstf4(&V,d); }'),
  lambda m: ('{ const __m128i _u = v241_bs(%s); '
             '%s = v241_i(_mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_srli_epi32(_u, 16)), _mm_set1_ps(65536.0f)), '
             '_mm_cvtepi32_ps(_mm_and_si128(_u, _mm_set1_epi32(0xFFFF))))); }') % (_v(m.group(1)), _v(m.group(2)))),
 # vcfux (power-of-2 scaled)
 (re.compile(r'\{ uint32_t bi\[4\]; ppu_vldu4\(&' + V + r',bi\); float d\[4\]; for\(int i=0;i<4;i\+\+\) d\[i\]=\(float\)\(uint32_t\)bi\[i\] / (\d+)\.0f; ppu_vstf4\(&' + V + r',d\); \}'),
  lambda m: (None if (int(m.group(2)) <= 0 or (int(m.group(2)) & (int(m.group(2)) - 1)) != 0 or int(m.group(2)) > (1 << 31)) else
             ('{ const __m128i _u = v241_bs(%s); '
              '%s = v241_i(_mm_mul_ps(_mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_srli_epi32(_u, 16)), _mm_set1_ps(65536.0f)), '
              '_mm_cvtepi32_ps(_mm_and_si128(_u, _mm_set1_epi32(0xFFFF)))), _mm_set1_ps(1.0f / %d.0f))); }') % (
                 _v(m.group(1)), _v(m.group(3)), int(m.group(2))))),
 # vctsxs (unscaled, exact saturation + NaN -> 0)
 (_rx('{ float b[4]; ppu_vldf4(&V,b); uint32_t d[4]; for(int i=0;i<4;i++){ float v=b[i]; d[i]=(uint32_t)(int32_t)((v!=v) ? 0 : (v>=2147483647.0f) ? 2147483647 : (v<=-2147483648.0f) ? (-2147483647-1) : (int32_t)v); } ppu_vstu4(&V,d); }'),
  lambda m: ('{ const __m128 _v = %s; __m128i _r = _mm_cvttps_epi32(_v); '
             '_r = _mm_andnot_si128(_mm_castps_si128(_mm_cmpunord_ps(_v, _v)), _r); '
             '_r = _mm_blendv_epi8(_r, _mm_set1_epi32(0x7FFFFFFF), _mm_castps_si128(_mm_cmpge_ps(_v, _mm_set1_ps(2147483648.0f)))); '
             '%s = v241_bs(_r); }') % (F(m.group(1)), _v(m.group(2)))),
 # vspltb / vsplth
 (_rx('{ uint8_t* d=(uint8_t*)&V; uint8_t* b=(uint8_t*)&V; uint8_t v=b[NN]; for(int i=0;i<16;i++) d[i]=v; }'),
  lambda m: None if int(m.group(3)) > 15 else '%s = _mm_shuffle_epi8(%s, _mm_set1_epi8((char)%d));' % (_v(m.group(1)), _v(m.group(2)), int(m.group(3)))),
 (_rx('{ uint16_t* d=(uint16_t*)&V; uint16_t* b=(uint16_t*)&V; uint16_t v=b[NN]; for(int i=0;i<8;i++) d[i]=v; }'),
  lambda m: None if int(m.group(3)) > 7 else '%s = _mm_shuffle_epi8(%s, _mm_set1_epi16((short)(%d)));' % (
      _v(m.group(1)), _v(m.group(2)), (2 * int(m.group(3))) | ((2 * int(m.group(3)) + 1) << 8))),
 # vupkhsh / vupklsh / vupkhsb / vupklsb (big-endian exact)
 (_rx('{ const uint8_t* b=(const uint8_t*)&V; uint8_t r[16]; for(int i=0;i<4;i++){ int16_t h=(int16_t)((b[2*i]<<8)|b[2*i+1]); int32_t v=(int32_t)h; r[4*i]=(uint8_t)(v>>24); r[4*i+1]=(uint8_t)(v>>16); r[4*i+2]=(uint8_t)(v>>8); r[4*i+3]=(uint8_t)v; } memcpy(&V, r, 16); }'),
  lambda m: '%s = v241_bs(_mm_cvtepi16_epi32(v241_bsh(%s)));' % (_v(m.group(2)), _v(m.group(1)))),
 (_rx('{ const uint8_t* b=(const uint8_t*)&V; uint8_t r[16]; for(int i=0;i<4;i++){ int16_t h=(int16_t)((b[2*(4+i)]<<8)|b[2*(4+i)+1]); int32_t v=(int32_t)h; r[4*i]=(uint8_t)(v>>24); r[4*i+1]=(uint8_t)(v>>16); r[4*i+2]=(uint8_t)(v>>8); r[4*i+3]=(uint8_t)v; } memcpy(&V, r, 16); }'),
  lambda m: '%s = v241_bs(_mm_cvtepi16_epi32(_mm_srli_si128(v241_bsh(%s), 8)));' % (_v(m.group(2)), _v(m.group(1)))),
 (_rx('{ const uint8_t* b=(const uint8_t*)&V; uint8_t r[16]; for(int i=0;i<8;i++){ int16_t v=(int16_t)(int8_t)b[i]; r[2*i]=(uint8_t)(v>>8); r[2*i+1]=(uint8_t)v; } memcpy(&V, r, 16); }'),
  lambda m: '%s = v241_bsh(_mm_cvtepi8_epi16(%s));' % (_v(m.group(2)), _v(m.group(1)))),
 (_rx('{ const uint8_t* b=(const uint8_t*)&V; uint8_t r[16]; for(int i=0;i<8;i++){ int16_t v=(int16_t)(int8_t)b[8+i]; r[2*i]=(uint8_t)(v>>8); r[2*i+1]=(uint8_t)v; } memcpy(&V, r, 16); }'),
  lambda m: '%s = v241_bsh(_mm_cvtepi8_epi16(_mm_srli_si128(%s, 8)));' % (_v(m.group(2)), _v(m.group(1)))),
 # vavgub
 (_rx('{ uint8_t* d=(uint8_t*)&V; uint8_t* a=(uint8_t*)&V; uint8_t* b=(uint8_t*)&V; for(int i=0;i<16;i++) d[i]=(uint8_t)(((unsigned)a[i]+(unsigned)b[i]+1u)>>1); }'),
  lambda m: '%s = _mm_avg_epu8(%s, %s);' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))),
 # vadduhs / vaddshs / vpkshss / vpkuhus (matches lifter's host-order templates exactly)
 (_rx('{ uint16_t* d=(uint16_t*)&V; uint16_t* a=(uint16_t*)&V; uint16_t* b=(uint16_t*)&V; for(int i=0;i<8;i++){uint32_t r=(uint32_t)a[i]+(uint32_t)b[i]; d[i]=(uint16_t)(r>65535u?65535u:r);} }'),
  lambda m: '%s = _mm_adds_epu16(%s, %s);' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))),
 (_rx('{ int16_t* d=(int16_t*)&V; int16_t* a=(int16_t*)&V; int16_t* b=(int16_t*)&V; for(int i=0;i<8;i++){int32_t r=(int32_t)a[i]+(int32_t)b[i]; d[i]=(int16_t)(r>32767?32767:r<-32768?-32768:r);} }'),
  lambda m: '%s = _mm_adds_epi16(%s, %s);' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))),
 (_rx('{ int8_t* d=(int8_t*)&V; int16_t* a=(int16_t*)&V; int16_t* b=(int16_t*)&V; for(int i=0;i<8;i++){int32_t v=a[i]; d[i]=(int8_t)(v>127?127:v<-128?-128:v);} for(int i=0;i<8;i++){int32_t v=b[i]; d[8+i]=(int8_t)(v>127?127:v<-128?-128:v);} }'),
  lambda m: '%s = _mm_packs_epi16(%s, %s);' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))),
 (_rx('{ uint8_t* d=(uint8_t*)&V; uint16_t* a=(uint16_t*)&V; uint16_t* b=(uint16_t*)&V; for(int i=0;i<8;i++){uint32_t v=a[i]; d[i]=(uint8_t)(v>255u?255u:v);} for(int i=0;i<8;i++){uint32_t v=b[i]; d[8+i]=(uint8_t)(v>255u?255u:v);} }'),
  lambda m: '%s = _mm_packus_epi16(_mm_min_epu16(%s, _mm_set1_epi16(255)), _mm_min_epu16(%s, _mm_set1_epi16(255)));' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))),
 # vcmpbfp (with and without CR6 dot form)
 (re.compile(r'\{ float a\[4\],b\[4\]; uint32_t d\[4\]; ppu_vldf4\(&' + V + r',a\); ppu_vldf4\(&' + V + r',b\); for\(int i=0;i<4;i\+\+\) \{ uint32_t r=0; if\(!\(a\[i\]<=b\[i\]\)\) r\|=0x80000000u; if\(!\(a\[i\]>=-b\[i\]\)\) r\|=0x40000000u; d\[i\]=r; \} ppu_vstu4\(&' + V + r',d\); (ctx->cr=\(ctx->cr & ~\(0xFu<<4\)\)\|\(\(\(d\[0\]\|d\[1\]\|d\[2\]\|d\[3\]\)==0\?2u:0u\)<<4\); )?\}'),
  lambda m: ('{ const __m128 _a = %s, _b = %s; '
             'const __m128i _m0 = _mm_and_si128(_mm_castps_si128(_mm_cmpnle_ps(_a, _b)), _mm_set1_epi32((int)0x80000000u)); '
             'const __m128i _m1 = _mm_and_si128(_mm_castps_si128(_mm_cmpnge_ps(_a, _mm_xor_ps(_b, _mm_set1_ps(-0.0f)))), _mm_set1_epi32(0x40000000)); '
             'const __m128i _r = _mm_or_si128(_m0, _m1); %s = v241_bs(_r);%s }') % (
                 F(m.group(1)), F(m.group(2)), _v(m.group(3)),
                 (' ctx->cr=(ctx->cr & ~(0xFu<<4))|((_mm_testz_si128(_r, _r)?2u:0u)<<4);' if m.group(4) else ''))),
 # vcmpequw host-pointer form
 (_rx('{ uint32_t* a=(uint32_t*)&V; uint32_t* b=(uint32_t*)&V; uint32_t* d=(uint32_t*)&V; for(int i=0;i<4;i++) d[i]=a[i]==b[i]?~0u:0; }'),
  lambda m: '%s = _mm_cmpeq_epi32(%s, %s);' % (_v(m.group(3)), _v(m.group(1)), _v(m.group(2)))),
 # vmrghb/h/w, vmrglb/h/w loop form from ppu_lifter.py
 (re.compile(r'\{ (uint8_t|uint16_t|uint32_t) tmp\[(16|8|4)\]; \1\* a=\(\1\*\)&' + V + r'; \1\* b=\(\1\*\)&' + V +
             r'; for\(int i=0;i<(8|4|2);i\+\+\) \{ tmp\[i\*2\]=a\[(\d+)\+i\]; tmp\[i\*2\+1\]=b\[\6\+i\]; \} memcpy\(&' + V + r', tmp, 16\); \}'),
  lambda m: (None if int(m.group(2)) != 2 * int(m.group(5)) or int(m.group(6)) not in (0, int(m.group(5))) else
             '%s = _mm_unpack%s_epi%s(%s, %s);' % (
                 _v(m.group(7)), 'lo' if int(m.group(6)) == 0 else 'hi',
                 {'uint8_t': '8', 'uint16_t': '16', 'uint32_t': '32'}[m.group(1)],
                 _v(m.group(3)), _v(m.group(4))))),
])

# Fast literal substring pre-filters matching VR_RULES order (eliminates ~95% of regex calls)
_VR_NEEDLES = (
    'ppu_stvx16', 'vm_base', 'memset', 'val = ((uint32_t*)', 'a[i]*c[i]+b[i]', 'b[i]-a[i]*c[i]',
    'a[i]+b[i]', 'a[i]-b[i]', '1.0f/sqrtf', '1.0f/b[i]', 'bi[i];', 'a[0] ^ b[0]', 'a[0] | b[0]',
    'a[i]&b[i]', 'a[0]&~b[0]', '(a[0]&~c[0])', 'tmp[32]', 'sel = c[i]', 'uint32_t t[4]',
    'uint16_t t[8]', 'uint32_t v[4]', 'uint16_t hv=', 'b + i', 'ppu_vldf4', 'ppu_vldu4',
    'a[i]>b[i]', 'a[i]<b[i]', 'a[i]<<(b[i]', 'a[i]>>(b[i]', '(int32_t)a[i]>>(b[i]',
    'a[i]*b[i]', '~(a[0]|b[0])', 'memset', 'uint8_t t[16]', 'floorf', 'ceilf', 'truncf',
    'nearbyintf', 'bi[i]', 'b[i]&31u', 'i_ + s_', 'i_ >= s_', '==b[i]?0xFFu', '==b[i]?(uint16_t)~0',
)
_VR_RULE_FAST = []
for _idx, (_rx_e, _fn_e) in enumerate(VR_RULES):
    _unesc = re.sub(r'\\(.)', r'\1', _rx_e.pattern)
    if _idx < len(_VR_NEEDLES):
        _nd = _VR_NEEDLES[_idx]
    elif 'int gt=' in _unesc:
        _nd = 'int gt='
    elif 'uint32_t ux=0' in _unesc:
        _nd = 'uint32_t ux=0'
    elif 'b[2*(4+i)]<<8' in _unesc:
        _nd = 'b[2*(4+i)]<<8'
    elif 'b[2*i]<<8' in _unesc:
        _nd = 'b[2*i]<<8'
    elif '(int8_t)b[8+i]' in _unesc:
        _nd = '(int8_t)b[8+i]'
    elif '(int8_t)b[i]' in _unesc:
        _nd = '(int8_t)b[i]'
    elif 'const uint8_t* a=' in _unesc:
        _nd = 'const uint8_t* a='
    elif '(uint32_t)bi[i] /' in _unesc:
        _nd = '(uint32_t)bi[i] /'
    elif '(uint32_t)bi[i];' in _unesc:
        _nd = '(uint32_t)bi[i];'
    elif '2147483647.0f' in _unesc:
        _nd = '2147483647.0f'
    elif 'uint8_t v=b[' in _unesc:
        _nd = 'uint8_t v=b['
    elif 'uint16_t v=b[' in _unesc:
        _nd = 'uint16_t v=b['
    elif '+1u)>>1' in _unesc:
        _nd = '+1u)>>1'
    elif '65535u?65535u' in _unesc:
        _nd = '65535u?65535u'
    elif '32767?32767' in _unesc:
        _nd = '32767?32767'
    elif 'd[8+i]=(int8_t)' in _unesc:
        _nd = 'd[8+i]=(int8_t)'
    elif '255u?255u' in _unesc:
        _nd = '255u?255u'
    elif '0x80000000u' in _unesc:
        _nd = '0x80000000u'
    elif 'a[i]==b[i]?~0u:0' in _unesc:
        _nd = 'a[i]==b[i]?~0u:0'
    elif 'tmp[i*2]=a[' in _unesc:
        _nd = 'tmp[i*2]=a['
    elif '8_t* d=' in _unesc:
        _nd = '8_t* d='
    else:
        _nd = ''
    _VR_RULE_FAST.append((_idx, _nd, _rx_e, _fn_e))

VR_OFF = set(int(x) for x in os.environ.get('PPU_VR_RULES_OFF', '').split(',') if x)   # debug: disable rules


def vr_rewrite(l, stats):
    """Replace the VMX template on this line (if any) by its intrinsic form, still spelled with ctx->vr[N]
    (REG.sub turns those into rc_vN afterwards). Lines without a known template are returned unchanged."""
    for k, nd, rx, fn in _VR_RULE_FAST:
        if k in VR_OFF or (nd and nd not in l):
            continue
        m = rx.search(l)
        if m:
            r = fn(m)
            if r is None:
                continue
            stats['vr_rw'] = stats.get('vr_rw', 0) + 1
            return l[:m.start()] + r + l[m.end():]
    stats['vr_keep'] = stats.get('vr_keep', 0) + 1
    return l


# Wave 23: Dead callee-saved GPR prologue store & LR stack round-trip elimination.
# The lifter already saves callee-saved GPRs to host locals (`uint64_t _cs_K = ctx->gpr[K];`)
# and restores from `_cs_K` at every epilogue, leaving 66,551 dead `vm_write64(r1 + OFF, gpr[K])`
# prologue stores that each perform bswap64 + guest RAM store + stflag write!
# Likewise, LR save/reload (`vm_write64(r1 + FRAME+0x10, r0)` -> `vm_read64(r1 + FRAME+0x10)`)
# can live in a host local `uint64_t _cs_lr` whenever the slot is never otherwise addressed.
_CS_DECL_RX = re.compile(r'^\s*uint64_t _cs_(\d+) = ctx->gpr\[\1\];\s*$')
_STDU_RX    = re.compile(r'^\s*vm_write64\(ctx->gpr\[1\] \+ (-?0x[0-9A-Fa-f]+), ctx->gpr\[1\]\);\s*ctx->gpr\[1\] \+= (-?0x[0-9A-Fa-f]+);\s*$')
_CS_ST_RX   = re.compile(r'^\s*vm_write64\(ctx->gpr\[1\] \+ (-?0x[0-9A-Fa-f]+), ctx->gpr\[(\d+)\]\);\s*$')
_CS_LD_RX  = re.compile(r'^(\s*ctx->gpr\[(\d+)\] = )vm_read64\(ctx->gpr\[1\] \+ (-?0x[0-9A-Fa-f]+)\);(\s*)$')
_VM_ACC_R1_RX = re.compile(r'\bvm_(?:read|write)(8|16|32|64)\(ctx->gpr\[1\] \+ (-?0x[0-9A-Fa-f]+|-?\d+)\s*[,)]')
_LR_SAVE_RX = re.compile(r'^\s*vm_write64\(ctx->gpr\[1\] \+ (0x[0-9A-Fa-f]+), ctx->gpr\[0\]\);\s*$')
_LR_LOAD_RX = re.compile(r'^(\s*ctx->gpr\[(\d+)\] = )vm_read64\(ctx->gpr\[1\] \+ (0x[0-9A-Fa-f]+)\);(\s*)$')
_CR_SAVE_RX = re.compile(r'^\s*vm_write32\(ctx->gpr\[1\] \+ (0x[0-9A-Fa-f]+), ctx->gpr\[12\]\);\s*$')
_CR_LOAD_RX = re.compile(r'^(\s*ctx->gpr\[12\] = )vm_read32\(ctx->gpr\[1\] \+ (0x[0-9A-Fa-f]+)\);(\s*)$')
_LI_GPR_RX  = re.compile(r'^\s*(?:loc_\w+:\s*)?ctx->gpr\[(\d+)\] = \(int64_t\)\(int32_t\)\((-?0x[0-9A-Fa-f]+|-?\d+)\);\s*$')
_MR_GPR_RX  = re.compile(r'^\s*(?:loc_\w+:\s*)?ctx->gpr\[(\d+)\] = ctx->gpr\[(\d+)\](?:\s*\|\s*ctx->gpr\[\2\])?;\s*$')
_GPR_WR_RX  = re.compile(r'ctx->gpr\[(\d+)\]\s*(?:[-+*/%&|^]|<<|>>)?=(?!=)')
_STVX_R1_R0_RX = re.compile(r'^\s*(?:loc_\w+:\s*)?\{ uint64_t ea = \(\(ctx->gpr\[1\] \+ ctx->gpr\[0\]\)\) & ~0xFULL; ppu_stvx16\(\(uint32_t\)ea, &ctx->vr\[(\d+)\]\); \}\s*$')
_LVX_R1_RX     = re.compile(r'^(\s*(?:loc_\w+:\s*)?)\{ uint64_t ea = \(\(ctx->gpr\[1\] \+ ctx->gpr\[(\d+)\]\)\) & ~0xFULL; memcpy\(&ctx->vr\[(\d+)\], vm_base \+ \(uint32_t\)ea, 16\); \}(\s*)$')
_STVX_LVX_R1_IDX_RX = re.compile(r'^\s*(?:loc_\w+:\s*)?\{ uint64_t ea = \(\(ctx->gpr\[1\] \+ ctx->gpr\[(\d+)\]\)\) & ~0xFULL; (?:ppu_stvx16\(\(uint32_t\)ea, &ctx->vr\[\d+\]\)|memcpy\(&ctx->vr\[\d+\], vm_base \+ \(uint32_t\)ea, 16\)); \}\s*$')
_STVX_LVX_R1_ZERO_RX = re.compile(r'^\s*(?:loc_\w+:\s*)?\{ uint64_t ea = \(ctx->gpr\[1\]\) & ~0xFULL; (?:ppu_stvx16\(\(uint32_t\)ea, &ctx->vr\[\d+\]\)|memcpy\(&ctx->vr\[\d+\], vm_base \+ \(uint32_t\)ea, 16\)); \}\s*$')
_STFD_R1_RX = re.compile(r'^\s*(?:loc_\w+:\s*)?\{ uint64_t tmp; memcpy\(&tmp, &ctx->fpr\[(\d+)\], 8\); vm_write64\(ctx->gpr\[1\] \+ (-?0x[0-9A-Fa-f]+), tmp\); \}\s*$')
_LFD_R1_RX  = re.compile(r'^(\s*(?:loc_\w+:\s*)?)\{ uint64_t tmp = vm_read64\(ctx->gpr\[1\] \+ (-?0x[0-9A-Fa-f]+)\); memcpy\(&ctx->fpr\[(\d+)\], &tmp, 8\); \}(\s*)$')
_CS_VR_SAVE_RX = re.compile(r'^(\s*)__m128i _cs_v(\d+) = _mm_load_si128\(\(const __m128i\*\)&ctx->vr\[\2\]\);(\s*)$')
_CS_VR_REST_RX = re.compile(r'^(\s*(?:loc_\w+:\s*)?)_mm_store_si128\(\(__m128i\*\)&ctx->vr\[(\d+)\], _cs_v\2\);(\s*)$')
_UNCOND_GOTO_RX = re.compile(r'^\s*(?:loc_\w+:\s*)?goto loc_\w+;\s*$')
_UNCOND_RET_RX  = re.compile(r'^\s*(?:loc_\w+:\s*)?return;\s*$')
_VR_REF_RX = re.compile(r'ctx->vr\[(\d+)\]')
_FPR_REF_RX = re.compile(r'ctx->fpr\[(\d+)\]')
_R1_MOD_RX  = re.compile(r'ctx->gpr\[1\]\s*(?:[-+*/%&|^]|<<|>>)?=(?!=)')
_R1_ADDR_RX = re.compile(r'ctx->gpr\[(\d+)\]\s*=\s*ctx->gpr\[1\]\s*\+\s*\(int64_t\)\((-?0x[0-9A-Fa-f]+|-?\d+)\);')
_STOP_PROLOG_RX = re.compile(r'^\s*(?:loc_\w+:|if\b|for\b|while\b|switch\b|goto\b|return\b)|\b(?:func_|ps3_|lv2_|DRAIN_TRAMPOLINE|g_trampoline_fn)')


def _invalidate_gpr_line(l, cur):
    """Remove any GPR possibly written or address-taken on line l from cur."""
    for wm in _GPR_WR_RX.finditer(l):
        cur.pop(int(wm.group(1)), None)
    if '&ctx->gpr[' in l:
        for am in _GPR_ADDR_RX.finditer(l):
            cur.pop(int(am.group(1)), None)


def _compute_gpr_consts(body, ip_wr=None):
    """Conservative forward dataflow tracking exact signed 64-bit constant values of ctx->gpr[0..31]."""
    n = len(body)
    labels = {}
    succ = []
    for i, l in enumerate(body):
        if 'loc_' in l:
            lm = LABEL.match(l)
            if lm:
                labels[lm.group(1)] = i
        code = _strip_comment(l)
        targets = GOTO.findall(code) if 'goto ' in code else []
        if _UNCOND_GOTO_FULL_RX.match(code) or _UNCOND_RET_FULL_RX.match(code):
            succ.append((targets, False))
        else:
            succ.append((targets, True))
    g_in = [None] * n
    g_in[0] = {}
    work = [0]
    in_work = {0}
    while work:
        i = work.pop()
        in_work.discard(i)
        cur = dict(g_in[i])
        l = body[i]
        code = _strip_comment(l)
        if 'lv2_syscall' in code or 'ps3_hle_call' in code or 'g_trampoline_fn' in code:
            cur.clear()
        elif 'ps3_indirect_call' in code or 'func_' in code or 'DRAIN_TRAMPOLINE' in code or 'switch' in code:
            if 'DRAIN_TRAMPOLINE' in code and 'ps3_indirect_call' not in code:
                cur.clear()
            elif 'func_' in code:
                # Clear all registers unless interprocedural write mask is known for every direct call on this line.
                calls_ok = True
                if ip_wr is not None:
                    fcs = [c.group(1) for c in CALL.finditer(code) if c.group(1).startswith('func_')]
                    if not fcs or any(c not in ip_wr for c in fcs):
                        calls_ok = False
                    else:
                        for c in fcs:
                            wm = ip_wr[c]
                            for r in list(cur.keys()):
                                if (wm >> r) & 1:
                                    cur.pop(r, None)
                else:
                    calls_ok = False
                if not calls_ok:
                    cur.clear()
            if 'ps3_indirect_call' in code or 'switch' in code:
                for r in range(14):
                    cur.pop(r, None)
            _invalidate_gpr_line(code, cur)
        elif 'ps3_taskwait_' in code:
            _invalidate_gpr_line(code, cur)
        else:
            lm = _LI_GPR_RX.match(code) if '(int64_t)(int32_t)' in code else None
            lism = _LIS_GPR_RX.match(code) if (lm is None and '<< 16' in code) else None
            mm = _MR_GPR_RX.match(code) if (lm is None and lism is None) else None
            am = _ADDI_GPR_RX.match(code) if (lm is None and lism is None and mm is None and '+ (int64_t)' in code) else None
            om = _ORI_GPR_RX.match(code) if (lm is None and lism is None and mm is None and am is None and ' | ' in code) else None
            tm = _TOCFIX_RX.match(l) if (lm is None and lism is None and mm is None and am is None and om is None and 'TOCFIX' in l) else None
            zm = _SELF_ZERO_GPR_RX.match(code) if (lm is None and lism is None and mm is None and am is None and om is None and tm is None) else None
            if lm:
                cur[int(lm.group(1))] = _s32(int(lm.group(2), 0))
            elif lism:
                cur[int(lism.group(1))] = _s32((int(lism.group(2), 0) & 0xFFFF) << 16)
            elif mm:
                dst, src = int(mm.group(1)), int(mm.group(2))
                if src in cur:
                    cur[dst] = cur[src]
                else:
                    cur.pop(dst, None)
            elif am:
                dst, src = int(am.group(1)), int(am.group(2))
                if src in cur:
                    cur[dst] = _s64(cur[src] + int(am.group(3), 0))
                else:
                    cur.pop(dst, None)
            elif om:
                dst, src = int(om.group(1)), int(om.group(2))
                if src in cur:
                    cur[dst] = _s64((cur[src] & 0xFFFFFFFFFFFFFFFF) | (int(om.group(3), 0) & 0xFFFFFFFFFFFFFFFF))
                else:
                    cur.pop(dst, None)
            elif tm:
                cur[2] = _s64(int(tm.group(1), 16))
            elif zm:
                cur[int(zm.group(2))] = 0
            else:
                _invalidate_gpr_line(code, cur)
        targets, fall = succ[i]
        out_idx = ([i + 1] if fall and i + 1 < n else []) + [labels[t] for t in targets if t in labels]
        for t in out_idx:
            if g_in[t] is None:
                g_in[t] = dict(cur)
                if t not in in_work:
                    work.append(t); in_work.add(t)
            else:
                old = g_in[t]
                if old:
                    ni = {k: v for k, v in old.items() if cur.get(k) == v}
                    if len(ni) != len(old):
                        g_in[t] = ni
                        if t not in in_work:
                            work.append(t); in_work.add(t)
    return g_in


def _check_derived_r1_safe(body, dst, ov, from_idx, tgt, sz):
    """Verify a local-var pointer `r_dst = r1 + ov` is not indexed or adjusted inside body to overlap [tgt, tgt+sz)."""
    needle = 'ctx->gpr[%d]' % dst
    for k in range(from_idx + 1, len(body)):
        lk = body[k]
        if needle not in lk:
            continue
        code = _strip_comment(lk)
        if needle not in code:
            continue
        # Stop tracking once overwritten cleanly (without reading needle on RHS)
        if _REG_DERIVED_MOD_RX.search(code):
            lhs_ok = False
            for mm in _REG_DERIVED_MOD_RX.finditer(code):
                rd = int(mm.group(1) if mm.group(1) is not None else mm.group(2))
                if rd == dst:
                    if code.count(needle) == 1 and _PLAIN_EQ.match(code, mm.end()):
                        lhs_ok = True
                    else:
                        return False
            if lhs_ok and code.count(needle) == 1:
                continue
        vm_hits = 0
        for vm in _VM_ACC_REG_RX.finditer(code):
            if int(vm.group(2)) != dst:
                continue
            vm_hits += 1
            w = int(vm.group(1)) // 8
            disp = int(vm.group(3), 0) if vm.group(3) else 0
            eff = ov + disp
            if eff < tgt + sz and eff + w > tgt:
                return False
        if vm_hits == code.count(needle):
            continue
        if any(op in code for op in (' + ', ' - ', '+=', '-=', 'vm_read', 'vm_write', 'ppu_stvx16', 'memcpy')):
            return False
    return True


def _line_r1_disjoint(lj, tgt, sz, frame, gconst, allow_above=False, body=None, line_idx=-1):
    """Return True iff every ctx->gpr[1] reference on lj is strictly disjoint from [tgt, tgt + sz)."""
    n_r1 = lj.count('ctx->gpr[1]')
    if n_r1 == 0:
        return True
    matched = 0
    for vm in _VM_ACC_R1_RX.finditer(lj):
        matched += 1
        w = int(vm.group(1)) // 8
        c = int(vm.group(2), 0)
        if c < tgt + sz and c + w > tgt:
            return False
    if matched == n_r1:
        return True
    sv = _STVX_LVX_R1_IDX_RX.match(lj)
    if sv and gconst is not None:
        r = int(sv.group(1))
        if r in gconst:
            c = gconst[r] & ~0xF
            if c + 16 <= tgt or c >= tgt + sz:
                matched += 1
                if matched == n_r1:
                    return True
            else:
                return False
    sv0 = _STVX_LVX_R1_ZERO_RX.match(lj)
    if sv0:
        if 16 <= tgt or 0 >= tgt + sz:
            matched += 1
            if matched == n_r1:
                return True
        else:
            return False
    ls = lj.strip()
    am = _R1_ADDR_RX.match(ls)
    if am:
        dst = int(am.group(1))
        ov = int(am.group(2), 0)
        if dst == 1 and frame is not None and ov == frame:
            matched += 2
            return matched >= n_r1
        if dst != 1 and 'vm_read' not in lj and 'vm_write' not in lj:
            disjoint = (tgt >= 0 and 0 <= ov < tgt) or (allow_above and (ov >= tgt + sz or ov < 0))
            if disjoint:
                if body is not None and line_idx >= 0 and not _check_derived_r1_safe(body, dst, ov, line_idx, tgt, sz):
                    return False
                matched += 1
                return matched >= n_r1
    return False


def _find_vr_fpr_promos(body, frame, stdu_idx, cand_vr, cand_fpr, g_in=None, joined_body=None, r1_lines=None):
    """Verify disjointness and matching restores for prologue v20..v31 and f14..f31 saves.
    Returns (vr_promos, fpr_promos), each a list of (save_idx, reg, [(load_idx, pre, post), ...])."""
    vr_promos = []
    fpr_promos = []
    if not cand_vr and not cand_fpr:
        return vr_promos, fpr_promos
    if g_in is None:
        g_in = _compute_gpr_consts(body)
    if joined_body is None:
        joined_body = ''.join(body)
    if r1_lines is None:
        r1_lines = [(j, lj) for j, lj in enumerate(body) if 'ctx->gpr[1]' in lj]
    if cand_vr and (frame is None or (frame & 0xF) == 0):
        for li, v, off_v, after in cand_vr:
            if (off_v & 0xF) != 0:
                continue
            if after:
                if not (0 < off_v and off_v + 16 <= frame and (off_v >= 0x30 or off_v + 16 <= 0x28)):
                    continue
                post_off = off_v
            else:
                if not (-0x300 <= off_v <= -16):
                    continue
                post_off = (frame + off_v) if frame is not None else off_v
                if frame is not None and (post_off < 0 or post_off + 16 > frame):
                    continue
            if '_cs_v' in joined_body and re.search(r'\b_cs_v%d\b' % v, joined_body):
                continue
            loads_v = []
            ok = True
            for j, lj in r1_lines:
                if j == li or j == stdu_idx:
                    continue
                tgt = off_v if (frame is None or j < stdu_idx) else post_off
                gc = g_in[j]
                lm = _LVX_R1_RX.match(lj) if j > li else None
                if lm and int(lm.group(3)) == v and lj.count('ctx->gpr[1]') == 1:
                    r_idx = int(lm.group(2))
                    if gc is not None and gc.get(r_idx) == tgt:
                        loads_v.append((j, lm.group(1), lm.group(4)))
                        continue
                if not _line_r1_disjoint(lj, tgt, 16, frame, gc, body=body, line_idx=j):
                    ok = False
                    break
            if ok and loads_v:
                vr_promos.append((li, v, loads_v))
    if cand_fpr:
        for li, f, off_v, after in cand_fpr:
            if (off_v & 7) != 0:
                continue
            if after:
                if not (0 < off_v and off_v + 8 <= frame and (off_v >= 0x30 or off_v + 8 <= 0x28)):
                    continue
                post_off = off_v
            else:
                if not (-0x300 <= off_v <= -8):
                    continue
                post_off = (frame + off_v) if frame is not None else off_v
                if frame is not None and (post_off < 0 or post_off + 8 > frame):
                    continue
            if '_cs_f' in joined_body and re.search(r'\b_cs_f%d\b' % f, joined_body):
                continue
            loads_f = []
            ok = True
            for j, lj in r1_lines:
                if j == li or j == stdu_idx:
                    continue
                tgt = off_v if (frame is None or j < stdu_idx) else post_off
                lm = _LFD_R1_RX.match(lj) if j > li else None
                if lm and int(lm.group(3)) == f and int(lm.group(2), 16) == tgt and lj.count('ctx->gpr[1]') == 1:
                    loads_f.append((j, lm.group(1), lm.group(4)))
                    continue
                if not _line_r1_disjoint(lj, tgt, 8, frame, g_in[j], body=body, line_idx=j):
                    ok = False
                    break
            if ok and loads_f:
                fpr_promos.append((li, f, loads_f))
    return vr_promos, fpr_promos


def _scan_prologue_saves(body, cs_saved=frozenset(), vr_enabled=None):
    """Scan straight-line prologue for stdu, GPR/LR/CR/VR/FPR saves."""
    if vr_enabled is None:
        vr_enabled = VRMODE
    n = len(body)
    idx = 0
    while idx < n and '_cs_' in body[idx] and _CS_DECL_RX.match(body[idx]):
        idx += 1
    frame = None
    stdu_idx = -1
    mod_gprs = set()
    mod_vrs = set()
    mod_fprs = set()
    cand_cs = []
    cand_promo = []
    promo_seen_k = set()
    cand_vr = []
    vr_seen = set()
    cand_fpr = []
    fpr_seen = set()
    cand_lr = None
    cand_cr = None
    lr_in_r0 = False
    cr_in_r12 = False
    r0_val = None
    for i in range(idx, min(n, idx + 120)):
        l = body[i]
        if _STOP_PROLOG_RX.search(l):
            break
        has_w64 = 'vm_write64' in l
        has_r1 = 'ctx->gpr[1]' in l
        if has_w64 and has_r1:
            sm = _STDU_RX.match(l)
            if sm and sm.group(1) == sm.group(2):
                v = int(sm.group(1), 16)
                if v < 0 and frame is None:
                    frame = -v
                    stdu_idx = i
                    continue
                else:
                    break
        if has_r1 and _R1_MOD_RX.search(l):
            break
        has_gpr = 'ctx->gpr[' in l
        if has_gpr:
            ls = l.strip()
            if ls == 'ctx->gpr[0] = ctx->lr;':
                lr_in_r0 = True
                r0_val = None
                mod_gprs.add(0)
                continue
            if ls == 'ctx->gpr[12] = ctx->cr;':
                cr_in_r12 = True
                mod_gprs.add(12)
                continue
            if 'ctx->gpr[0]' in l and '(int64_t)(int32_t)' in l:
                lm0 = _LI_GPR_RX.match(l)
                if lm0 and int(lm0.group(1)) == 0:
                    r0_val = _s32(int(lm0.group(2), 0))
                    lr_in_r0 = False
                    mod_gprs.add(0)
                    continue
        if vr_enabled and 'ppu_stvx16' in l and has_r1:
            svm = _STVX_R1_R0_RX.match(l)
            if svm:
                vr = int(svm.group(1))
                if 20 <= vr <= 31 and vr not in mod_vrs and vr not in vr_seen and r0_val is not None:
                    cand_vr.append((i, vr, r0_val, frame is not None))
                    vr_seen.add(vr)
                continue
        if 'ctx->fpr[' in l and has_w64 and has_r1:
            sfm = _STFD_R1_RX.match(l)
            if sfm:
                fr = int(sfm.group(1))
                off_v = int(sfm.group(2), 16)
                if 14 <= fr <= 31 and fr not in mod_fprs and fr not in fpr_seen:
                    cand_fpr.append((i, fr, off_v, frame is not None))
                    fpr_seen.add(fr)
                continue
        if has_w64 and has_r1 and has_gpr:
            cm = _CS_ST_RX.match(l)
            if cm:
                off_s = cm.group(1)
                k = int(cm.group(2))
                off_v = int(off_s, 16)
                if k in cs_saved and k not in mod_gprs:
                    cand_cs.append((i, k, off_s, off_v, frame is not None))
                    continue
                if 14 <= k <= 31 and k not in cs_saved and k not in mod_gprs and k not in promo_seen_k:
                    cand_promo.append((i, k, off_s, off_v, frame is not None))
                    promo_seen_k.add(k)
                    continue
                if k == 0 and lr_in_r0 and cand_lr is None:
                    if (frame is None and off_v == 0x10) or (frame is not None and off_v == frame + 0x10):
                        cand_lr = (i, off_s, off_v, frame is not None)
                        continue
        if cr_in_r12 and cand_cr is None and 'vm_write32' in l and has_r1:
            crm = _CR_SAVE_RX.match(l)
            if crm:
                off_s = crm.group(1)
                off_v = int(off_s, 16)
                if (frame is None and off_v == 0x8) or (frame is not None and off_v == frame + 0x8):
                    cand_cr = (i, off_s, off_v, frame is not None)
                    continue
        if has_gpr:
            for wm in _GPR_WR_RX.finditer(l):
                rg = int(wm.group(1))
                mod_gprs.add(rg)
                if rg == 0:
                    lr_in_r0 = False
                    r0_val = None
                elif rg == 12:
                    cr_in_r12 = False
            if '&ctx->gpr[' in l:
                for am in _GPR_ADDR_RX.finditer(l):
                    rg = int(am.group(1))
                    mod_gprs.add(rg)
                    if rg == 0:
                        lr_in_r0 = False
                        r0_val = None
                    elif rg == 12:
                        cr_in_r12 = False
        if 'ctx->vr[' in l:
            for vm in _VR_REF_RX.finditer(l):
                mod_vrs.add(int(vm.group(1)))
        if 'ctx->fpr[' in l:
            for fm in _FPR_REF_RX.finditer(l):
                fr = int(fm.group(1))
                pre = l[max(0, fm.start() - 1):fm.start()]
                wa = WRITE_AFTER.match(l, fm.end())
                if pre == '&' or wa:
                    mod_fprs.add(fr)
    return frame, stdu_idx, cand_cs, cand_promo, cand_lr, cand_cr, cand_vr, cand_fpr


def _r1_only_frame_adj(body, frame, stdu_idx):
    for i, l in enumerate(body):
        if i == stdu_idx:
            continue
        if _R1_MOD_RX.search(l):
            am = _R1_ADDR_RX.match(l.strip())
            if not (am and frame is not None and int(am.group(1)) == 1 and int(am.group(2), 0) == frame):
                return False
    return True


def strip_dead_prologue_saves(body, stats, ip_wr=None):
    """Eliminate proven-dead `_cs_K` prologue `vm_write64` stores and promote LR/CR/GPR/VR/FPR saves."""
    if any('g_trampoline_fn' in x for x in body):
        return body
    cs_saved = set()
    idx = 0
    n = len(body)
    while idx < n:
        if '_cs_' not in body[idx]:
            break
        m = _CS_DECL_RX.match(body[idx])
        if not m:
            break
        k = int(m.group(1))
        if 14 <= k <= 31:
            cs_saved.add(k)
        idx += 1

    frame, stdu_idx, cand_cs, cand_promo, cand_lr, cand_cr, cand_vr, cand_fpr = _scan_prologue_saves(
        body, cs_saved, vr_enabled=VRMODE)

    if (not cand_cs and not cand_promo and cand_lr is None and cand_cr is None
            and not cand_vr and not cand_fpr and not (frame is not None and frame >= 0x30)):
        return body

    # Precompute r1-touching lines once (avoids scanning the full function per candidate save slot)
    r1_lines = [(j, lj) for j, lj in enumerate(body) if 'ctx->gpr[1]' in lj]

    # Safety check: verify stack pointer `r1` is only adjusted by prologue stdu and epilogue +frame
    # (or never adjusted if frame is None).
    for i, l in r1_lines:
        if i == stdu_idx:
            continue
        if _R1_MOD_RX.search(l):
            am = _R1_ADDR_RX.match(l.strip())
            if not (am and frame is not None and int(am.group(1)) == 1 and int(am.group(2), 0) == frame):
                return body

    joined_body = ''.join(body) if (cand_promo or cand_vr or cand_fpr or cand_lr is not None or cand_cr is not None) else ''
    need_g_in = bool(cand_vr) or any('ctx->gpr[1] + ctx->gpr[' in lj for _, lj in r1_lines)
    g_in = _compute_gpr_consts(body, ip_wr=ip_wr) if need_g_in else None
    g_at = (lambda idx: g_in[idx]) if g_in is not None else (lambda _idx: None)

    # Check dead _cs_K stores: every other r1 access must be provably disjoint from the slot
    drop_lines = set()
    for li, k, off_s, off_v, after in cand_cs:
        if after:
            if not (0 < off_v < frame):
                continue
            post_off = off_v
        else:
            if not (-0x120 <= off_v < 0):
                continue
            post_off = (frame + off_v) if frame is not None else off_v
            if frame is not None and (post_off < 0 or post_off + 8 > frame):
                continue
        aliased = False
        for j, lj in r1_lines:
            if j == li or j == stdu_idx:
                continue
            tgt = off_v if (frame is None or j < stdu_idx) else post_off
            if not _line_r1_disjoint(lj, tgt, 8, frame, g_at(j), body=body, line_idx=j):
                aliased = True
                break
        if not aliased:
            drop_lines.add(li)

    # Wave 28: strip dead TOC saves `vm_write64(ctx->gpr[1] + 0x28, ctx->gpr[2]);` when TOCFIX
    # eliminated every reload of `ctx->gpr[1] + 0x28` in this function and no r1 address aliases it.
    if frame is not None and frame >= 0x30 and any('0x28' in lj and 'ctx->gpr[2]' in lj for _, lj in r1_lines):
        toc_writes = []
        toc_used = False
        for j, lj in r1_lines:
            if j == stdu_idx:
                continue
            if lj.strip() == 'vm_write64(ctx->gpr[1] + 0x28, ctx->gpr[2]);' and j > stdu_idx:
                toc_writes.append(j)
                continue
            tgt = -frame + 0x28 if j < stdu_idx else 0x28
            if not _line_r1_disjoint(lj, tgt, 8, frame, g_at(j), allow_above=(j > stdu_idx), body=(body if j > stdu_idx else None), line_idx=j):
                toc_used = True
                break
        if toc_writes and not toc_used:
            for j in toc_writes:
                drop_lines.add(j)
            stats['dead_toc'] = stats.get('dead_toc', 0) + len(toc_writes)

    # Check dead LR save/reload round-trip: `ctx->gpr[1] + LR_OFF` only written at cand_lr and read via _LR_LOAD_RX
    lr_replace = None
    if cand_lr is not None and frame is not None and stdu_idx >= 0 and '_cs_lr' not in joined_body:
        li, off_s, off_v, after = cand_lr
        lr_loads = []
        lr_ok = True
        for j, lj in r1_lines:
            if j == li or j == stdu_idx:
                continue
            tgt = 0x10 if j < stdu_idx else (frame + 0x10)
            lm = _LR_LOAD_RX.match(lj) if j > li else None
            if lm and int(lm.group(3), 16) == tgt and lj.count('ctx->gpr[1]') == 1:
                lr_loads.append((j, lm.group(1), lm.group(4)))
                continue
            if not _line_r1_disjoint(lj, tgt, 8, frame, g_at(j), body=body, line_idx=j):
                lr_ok = False
                break
        if lr_ok and lr_loads:
            lr_replace = (li, lr_loads)

    # Wave 31 Win C: promote dead CR save/reload round-trip at `frame + 0x8` to `uint32_t _cs_cr`.
    cr_replace = None
    if cand_cr is not None and frame is not None and stdu_idx >= 0 and '_cs_cr' not in joined_body:
        li, off_s, off_v, after = cand_cr
        cr_loads = []
        cr_ok = True
        for j, lj in r1_lines:
            if j == li or j == stdu_idx:
                continue
            tgt_cr = 0x8 if j < stdu_idx else (frame + 0x8)
            lm = _CR_LOAD_RX.match(lj) if j > li else None
            if lm and int(lm.group(2), 16) == tgt_cr and lj.count('ctx->gpr[1]') == 1:
                cr_loads.append((j, lm.group(1), lm.group(3)))
                continue
            if not _line_r1_disjoint(lj, tgt_cr, 4, frame, g_at(j), body=body, line_idx=j):
                cr_ok = False
                break
        if cr_ok and cr_loads:
            cr_replace = (li, cr_loads)

    # Wave 30 Win C: promote non-_cs_ ABI callee-save GPR (r14..r31) stack save/restore pairs
    # (positive offsets after stdu, or negative red-zone offsets in frameless leaves) to `_cs_K`.
    promo_replaces = []  # (save_idx, k, [(load_idx, pre, post), ...])
    if cand_promo:
        for li, k, off_s, off_v, after in cand_promo:
            if (off_v & 7) != 0:
                continue
            if after:
                if not (0 < off_v < frame and off_v != 0x28):
                    continue
                post_off = off_v
            else:
                if not (-0x120 <= off_v < 0):
                    continue
                post_off = (frame + off_v) if frame is not None else off_v
                if frame is not None and (post_off < 0 or post_off + 8 > frame):
                    continue
            if '_cs_' in joined_body and re.search(r'\b_cs_%d\b' % k, joined_body):
                continue
            loads_k = []
            ok = True
            for j, lj in r1_lines:
                if j == li or j == stdu_idx:
                    continue
                tgt = off_v if (frame is None or j < stdu_idx) else post_off
                lm = _CS_LD_RX.match(lj) if j > li else None
                if lm and int(lm.group(2)) == k and int(lm.group(3), 16) == tgt and lj.count('ctx->gpr[1]') == 1:
                    loads_k.append((j, lm.group(1), lm.group(4)))
                    continue
                if not _line_r1_disjoint(lj, tgt, 8, frame, g_at(j), body=body, line_idx=j):
                    ok = False
                    break
            if ok and loads_k:
                promo_replaces.append((li, k, loads_k))

    # Wave 31 Win B: promote prologue/epilogue callee-saved v20..v31 (ppu_stvx16/lvx)
    # and f14..f31 (stfd/lfd) to local host `_cs_vK` / `_cs_fK` variables.
    vr_promos, fpr_promos = _find_vr_fpr_promos(
        body, frame, stdu_idx, cand_vr, cand_fpr, g_in=g_in, joined_body=joined_body, r1_lines=r1_lines)

    if not drop_lines and lr_replace is None and cr_replace is None and not promo_replaces and not vr_promos and not fpr_promos:
        return body

    new_body = list(body)
    if lr_replace is not None:
        li, lr_loads = lr_replace
        eol = '\r\n' if new_body[li].endswith('\r\n') else '\n'
        new_body[li] = '        uint64_t _cs_lr = ctx->gpr[0];' + eol
        for j, pre, post in lr_loads:
            new_body[j] = pre + '_cs_lr;' + post
        stats['dead_lr'] = stats.get('dead_lr', 0) + 1
    if cr_replace is not None:
        li, cr_loads = cr_replace
        eol = '\r\n' if new_body[li].endswith('\r\n') else '\n'
        new_body[li] = '        uint32_t _cs_cr = (uint32_t)ctx->gpr[12];' + eol
        for j, pre, post in cr_loads:
            new_body[j] = pre + '_cs_cr;' + post
        stats['dead_cr'] = stats.get('dead_cr', 0) + 1
    if promo_replaces:
        for li, k, loads_k in promo_replaces:
            eol = '\r\n' if new_body[li].endswith('\r\n') else '\n'
            new_body[li] = '        uint64_t _cs_%d = ctx->gpr[%d];%s' % (k, k, eol)
            for j, pre, post in loads_k:
                new_body[j] = pre + ('_cs_%d;' % k) + post
        stats['promo_cs'] = stats.get('promo_cs', 0) + len(promo_replaces)
    if vr_promos:
        for li, v, loads_v in vr_promos:
            eol = '\r\n' if new_body[li].endswith('\r\n') else '\n'
            new_body[li] = '        __m128i _cs_v%d = _mm_load_si128((const __m128i*)&ctx->vr[%d]);%s' % (v, v, eol)
            for j, pre, post in loads_v:
                new_body[j] = pre + ('_mm_store_si128((__m128i*)&ctx->vr[%d], _cs_v%d);' % (v, v)) + post
        stats['promo_vr'] = stats.get('promo_vr', 0) + len(vr_promos)
    if fpr_promos:
        for li, f, loads_f in fpr_promos:
            eol = '\r\n' if new_body[li].endswith('\r\n') else '\n'
            new_body[li] = '        double _cs_f%d = ctx->fpr[%d];%s' % (f, f, eol)
            for j, pre, post in loads_f:
                new_body[j] = pre + ('ctx->fpr[%d] = _cs_f%d;' % (f, f)) + post
        stats['promo_fpr'] = stats.get('promo_fpr', 0) + len(fpr_promos)
    if drop_lines:
        stats['dead_cs'] = stats.get('dead_cs', 0) + len(drop_lines)
        new_body = [l for i, l in enumerate(new_body) if i not in drop_lines]
    return new_body


def _classify_rc_vr_ro_ptrs(nl):
    """Return set of `rc_vN` names bound solely to non-escaped, non-written `const uint8_t*` locals on nl."""
    if 'const uint8_t*' not in nl or _NONCONST_CAST_RX.search(nl):
        return frozenset()
    ro = set()
    for pm in _RC_CONST_U8_PTR_RX.finditer(nl):
        pname, rname = pm.group(1), pm.group(2)
        if re.search(r'\(\s*(?:unsigned\s+)?(?:char|uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t|uint64_t|int64_t|void)\s*\*\s*\)\s*' + re.escape(pname) + r'\b', nl):
            continue
        if re.search(r'(?:\*\s*' + re.escape(pname) + r'\s*=|\b' + re.escape(pname) + r'\s*\[[^\]]*\]\s*(?:[-+*/%&|^]|<<|>>)?=(?!=))', nl):
            continue
        ro.add(pm.start(2))
    return frozenset(ro)


def _classify_loc_access(nl, m, ro_ptrs):
    """Classify a `rc_*` occurrence as (is_read, is_write) accurately for known vector/memory helpers."""
    start, end = m.start(), m.end()
    if start > 0 and nl[start - 1] == '&':
        if start in ro_ptrs:
            return True, False
        win_start = start - 40 if start > 41 else 0
        if _RC_VR_RO_PFX.search(nl, win_start, start - 1):
            t_start = start - 15 if start > 15 else 0
            if 'ppu_vld' in nl[t_start:start - 1]:
                return True, False
            if 'ppu_stvx16' in nl[win_start:start - 1] and _RC_VR_RO_SFX_STVX.match(nl, end):
                return True, False
            if 'memcpy' in nl[win_start:start - 1] and _RC_VR_RO_SFX_MEM.match(nl, end):
                return True, False
            if '_mm_load_si128' in nl[win_start:start - 1]:
                return True, False
        if _RC_VR_WO_PFX.search(nl, win_start, start - 1):
            t_start = start - 15 if start > 15 else 0
            tail = nl[t_start:start - 1]
            if 'ppu_vst' in tail:
                return False, True
            if ('memcpy' in tail or 'memset' in tail) and _RC_VR_WO_SFX_MEM.match(nl, end):
                return False, True
            if '_mm_store_si128' in nl[win_start:start - 1]:
                return False, True
        return True, True
    nlen = len(nl)
    if end < nlen:
        ch = nl[end]
        if ch == ' ' and end + 1 < nlen and nl[end + 1] == '=' and (end + 2 >= nlen or nl[end + 2] != '='):
            return False, True
        if ch in _WA_FIRST_CHARS:
            wa = WRITE_AFTER.match(nl, end)
            if wa:
                return wa.group(0).lstrip() != '=', True
    return True, False


def _comment_spans(nl):
    if '/*' not in nl:
        return ()
    return [(m.start(), m.end()) for m in COMMENT.finditer(nl)]


def _in_spans(pos, spans):
    for a, b in spans:
        if a <= pos < b:
            return True
    return False


def _stmt_cuts(nl, spans):
    first = nl.find(';')
    if first < 0:
        return ()
    if not spans:
        # Fast path: single trailing ';' (vast majority of lifted lines)
        second = nl.find(';', first + 1)
        if second < 0:
            return (first,)
        cuts = [first, second]
        pos = nl.find(';', second + 1)
        while pos >= 0:
            cuts.append(pos)
            pos = nl.find(';', pos + 1)
        return cuts
    return [i for i, ch in enumerate(nl) if ch == ';' and not _in_spans(i, spans)]


def _stmt_index(pos, cuts):
    if not cuts:
        return 0
    if len(cuts) == 1:
        return 0 if pos <= cuts[0] else 1
    idx = 0
    for c in cuts:
        if pos > c:
            idx += 1
        else:
            break
    return idx


def _parse_line_events(nl, U, bit, spans, code=None, u_gb=None, rw_cache=None):
    """Build ordered statement-grouped events for line nl.
    Returns (stmts, is_uncond, rd_line, late_line) where each stmt is (sr, sw, syncs_list).
    syncs_list holds (kind, rm, wm, must_wm) where kind is 's', 'c', or 'r'."""
    cuts = _stmt_cuts(nl, spans)
    n_st = len(cuts) + 1
    st_r = [0] * n_st
    st_w = [0] * n_st
    st_ev = [[] for _ in range(n_st)]
    if code is None:
        code = _strip_comment(nl)
    is_uncond = not _COND_OR_LOOP_RX.search(code)
    if 'rc_' in nl:
        ro_ptrs = _classify_rc_vr_ro_ptrs(nl)
        for m in LOC.finditer(nl):
            if spans and _in_spans(m.start(), spans):
                continue
            rname = m.group(1)
            mk = bit.get(rname)
            if mk is None:
                continue
            si = _stmt_index(m.start(), cuts)
            ir, iw = _classify_loc_access(nl, m, ro_ptrs)
            if ir:
                st_r[si] |= mk
            if iw:
                st_w[si] |= mk
    if 'return;' in nl or 'ctx);' in nl or 'ps3_taskwait_' in nl:
        ALL = (1 << len(U)) - 1
        for m in EVT.finditer(nl):
            if spans and _in_spans(m.start(), spans):
                continue
            si = _stmt_index(m.start(), cuts)
            if m.group(1):
                pfx = _strip_comment(nl[:m.start()])
                k = 's' if UNCOND_PREFIX.match(pfx) else 'c'
                ms = m.group(0).strip()
                gr = gw = gmw = None
                twm = TASKWAIT_ONLY_CALL.match(ms)
                if twm and twm.group(1) in TASKWAIT_RW:
                    gr, gw = TASKWAIT_RW[twm.group(1)]
                    gmw = 0
                elif ICALL_ONLY_CALL.match(ms):
                    gr, gw = ICALL_RD, ICALL_WR
                    gmw = 0
                elif INTERPROC:
                    dm = DIRECT_ONLY_CALL.match(ms)
                    if dm and dm.group(1) in IP_RD:
                        callee = dm.group(1)
                        gr, gw = IP_RD[callee], IP_WR[callee]
                        gmw = IP_MUST_WR.get(callee, 0)
                if gr is not None:
                    ckey = (gr, gw, gmw)
                    proj = rw_cache.get(ckey) if rw_cache is not None else None
                    if proj is None:
                        rm = wm = mwm = 0
                        pairs = u_gb if u_gb is not None else [(GBIT[r], bit[r]) for r in U]
                        for gb, b in pairs:
                            if (gr >> gb) & 1: rm |= b
                            if (gw >> gb) & 1: wm |= b
                            if (gmw >> gb) & 1: mwm |= b
                        proj = (rm, wm, mwm)
                        if rw_cache is not None:
                            rw_cache[ckey] = proj
                    st_ev[si].append((k, proj[0], proj[1], proj[2], True))
                else:
                    st_ev[si].append((k, ALL, ALL, 0, False))
            else:
                st_ev[si].append(('r', ALL, 0, 0, False))
    stmts = [(st_r[k], st_w[k], st_ev[k]) for k in range(n_st)]
    # Forward intra-line summary: rd_line (needed at line entry) and late (read after clobbering sync on same line)
    rd_line = 0
    late = 0
    killed = 0
    seen_wm = 0
    killed_since_sync = 0
    for sr, sw, evs in stmts:
        if sr:
            after_sync = sr & seen_wm & ~killed_since_sync
            if after_sync:
                late |= after_sync
            before = sr & ~(seen_wm & ~killed_since_sync) & ~killed
            rd_line |= before
        if is_uncond and sw:
            killed |= sw
            killed_since_sync |= sw
        for k, rm, wm, mwm, _ in evs:
            if k in ('s', 'c'):
                seen_wm |= wm
                killed_since_sync &= ~wm
    return stmts, is_uncond, rd_line, late


def _compute_local_liveness(stmts_list, is_uncond_list, succ_out, preds, n, ALL):
    """Exact backward liveness over reachable CFG lines.
    Uses a zero-allocation reverse sweep on DAGs and fast reverse iteration on cyclic CFGs."""
    lr_in = [0] * (n + 1)
    ls_in = [0] * (n + 1)
    ls_in[n] = ALL
    ev_live_info = [None] * n
    has_cycle = any(t <= i for i in range(n) for t in succ_out[i])
    changed = True
    while changed:
        changed = False
        for i in range(n - 1, -1, -1):
            lr = 0
            ls = 0
            for t in succ_out[i]:
                lr |= lr_in[t]
                ls |= ls_in[t]
            stmts = stmts_list[i]
            is_uncond = is_uncond_list[i]
            info_rev = None
            for sr, sw, evs in reversed(stmts):
                if evs:
                    if info_rev is None:
                        info_rev = []
                    for k, rm, wm, mwm, _ in reversed(evs):
                        info_rev.append((lr, ls))
                        if k == 'r':
                            ls |= ALL
                        elif k == 's':
                            lr &= ~wm
                            ls |= (rm | (wm & ~mwm))
                        elif k == 'c':
                            ls |= (rm | (wm & ~mwm))
                if is_uncond and sw:
                    lr &= ~sw
                    ls &= ~sw
                if sr:
                    lr |= sr
            if info_rev is not None:
                info_rev.reverse()
                ev_live_info[i] = info_rev
            if lr != lr_in[i] or ls != ls_in[i]:
                lr_in[i] = lr
                ls_in[i] = ls
                if has_cycle:
                    for p in preds[i]:
                        if p >= i:
                            changed = True
                            break
    return lr_in, ls_in, ev_live_info


def _transform_fn_impl(name, body, vr, vexcl, minref, minref_fpr, minref_cr):
    """Core implementation of transform_fn returning (result_or_None, delta_stats, skip_entries)."""
    REG = (REG_V if vr else REG_N) if vr is not None else globals()['REG']
    vr = VRMODE if vr is None else vr
    dstats = dict(fns=0, skipped=0, skipped_ctx=0, sync=0, regs=0, spills=0, lazyloads=0,
                  ip_reloads=0, ip_spill_saved=0, dead_rl_saved=0, vr_rw=0, vr_keep=0)
    skips = []
    refs = {}
    for l in body:
        code = _strip_comment(l)
        if '(' in code:
            for c in CALL.finditer(code):
                n = c.group(1)
                if n.startswith('func_') or n in ALLOWED:
                    continue
                dstats['skipped'] += 1
                skips.append(name + ':' + n)
                return None, dstats, skips
        # the dataflow below is line-based: every line must be a complete statement sequence
        if code.count('{') != code.count('}') or BRACELESS.match(code):
            dstats['skipped'] += 1
            skips.append(name + ':multiline')
            return None, dstats, skips
        if 'ctx->' in code:
            for m in REG.finditer(code):
                r = regname(m)
                refs[r] = refs.get(r, 0) + 1
    # Cache GPRs >= minref, FPRs >= minref_fpr, CR/XER >= minref_cr, VRs >= 1 (unless evicted into vexcl).
    # Registers promoted below minref are guarded by the eager-reload cost check below.
    used = set()
    for r, c in refs.items():
        if r in vexcl:
            continue
        if r[0] == 'v' and r not in ('cr', 'xer'):
            used.add(r)
        elif r[0] == 'f' and c >= minref_fpr:
            used.add(r)
        elif r in ('cr', 'xer') and c >= minref_cr:
            used.add(r)
        elif c >= minref:
            used.add(r)
    if not used:
        return None, dstats, skips
    U = sorted(used, key=order)
    bit = {r: 1 << k for k, r in enumerate(U)}
    tl = []          # transformed lines (registers -> locals)
    for l in body:
        if vr and '_cs_v' in l:
            mv = _CS_VR_SAVE_RX.match(l)
            if mv and ('v' + mv.group(2)) in used:
                l = '%s__m128i _cs_v%s = rc_v%s;%s' % (mv.group(1), mv.group(2), mv.group(2), mv.group(3))
            else:
                mr = _CS_VR_REST_RX.match(l)
                if mr and ('v' + mr.group(2)) in used:
                    l = '%src_v%s = _cs_v%s;%s' % (mr.group(1), mr.group(2), mr.group(2), mr.group(3))
        if vr and 'ctx->vr[' in l and not (vexcl and any('ctx->vr[%s]' % x[1:] in l for x in vexcl)):
            l = vr_rewrite(l, dstats)
        if vr and 'ppu_f' in l:
            l = FP_FAST.sub(lambda m: m.group(1) + '_f(', l)
        if 'ctx->gpr[' in l:
            zm = _SELF_ZERO_GPR_RX.match(l)
            if zm and ('g' + zm.group(2)) in used:
                l = '%sctx->gpr[%s] = 0ULL;%s' % (zm.group(1), zm.group(2), zm.group(4))
            elif ' | ' in l or ' & ' in l:
                cm = _SELF_COPY_GPR_RX.match(l)
                if cm:
                    gd, gs = 'g' + cm.group(2), 'g' + cm.group(3)
                    if cm.group(2) == cm.group(3) and gd in used:
                        l = '%s(void)0;%s' % (cm.group(1), cm.group(4))
                    elif cm.group(2) != cm.group(3) and (gd in used or gs in used):
                        l = '%sctx->gpr[%s] = ctx->gpr[%s];%s' % (cm.group(1), cm.group(2), cm.group(3), cm.group(4))
        if 'ctx->' in l:
            nl = REG.sub(lambda m: _local_if_used(m, used), l)
        else:
            nl = l
        if 'ctx' in nl:
            chk = _strip_comment(nl)
            if 'return;' in chk or 'ctx);' in chk or 'ps3_taskwait_' in chk:
                chk = EVT.sub('', chk)
            if 'ctx->' in chk:
                chk = REG.sub('', chk)
                chk = _CTX_NONCACHED_RX.sub('', chk)
            if 'ctx' in chk and _CTX_WORD_RX.search(chk):
                dstats['skipped_ctx'] += 1
                skips.append(name + ':ctx:' + l.strip()[:60])
                return None, dstats, skips
        tl.append(nl)
    n = len(tl)
    ALL = (1 << len(U)) - 1
    u_gb = [(GBIT[r], bit[r]) for r in U]
    rw_cache = {}
    stmts_list = []
    is_uncond_list = []
    line_cond_start = []
    spans_list = []
    rd_line = []
    late = 0
    labels = {}
    raw_succ = []
    falls = []
    for i, nl in enumerate(tl):
        spans = _comment_spans(nl) if '/*' in nl else ()
        spans_list.append(spans)
        code = _strip_comment(nl) if spans else nl
        stmts, is_uncond, rl_i, late_i = _parse_line_events(nl, U, bit, spans, code=code, u_gb=u_gb, rw_cache=rw_cache)
        stmts_list.append(stmts)
        is_uncond_list.append(is_uncond)
        line_cond_start.append(bool(_LINE_COND_START_RX.match(code)))
        rd_line.append(rl_i)
        late |= late_i
        if 'loc_' in nl:
            lm = LABEL.match(nl)
            if lm:
                labels[lm.group(1)] = i
        has_goto = 'goto ' in code
        raw_succ.append(GOTO.findall(code) if has_goto else [])
        falls.append(not ((has_goto and _UNCOND_GOTO_FULL_RX.match(code)) or ('return;' in code and _UNCOND_RET_FULL_RX.match(code))))
    succ_out = []
    preds = [[] for _ in range(n + 1)]
    for i in range(n):
        outs = ([i + 1] if falls[i] else []) + [labels[x] for x in raw_succ[i] if x in labels]
        succ_out.append(outs)
        for t in outs:
            preds[t].append(i)
    lr_in, ls_in, ev_live_info = _compute_local_liveness(stmts_list, is_uncond_list, succ_out, preds, n, ALL)
    E = late
    it = 0
    has_fwd_cycle = any(t <= i for i in range(n) for t in succ_out[i])
    while True:
        it += 1
        vin = [ALL] * (n + 1); din = [0] * (n + 1); reach = [False] * (n + 1)
        vin[0] = E & (lr_in[0] | ls_in[0]); reach[0] = True
        conflict = 0
        def run(i, v, d):
            nonlocal conflict
            need = rd_line[i] & ~v
            conflict |= need & d
            v |= need
            is_unc = not line_cond_start[i]
            info = ev_live_info[i]
            if info:
                eidx = 0
                for _, sw, evs in stmts_list[i]:
                    for k, rm, wm, mwm, _ in evs:
                        lr_a, ls_a = info[eidx]
                        eidx += 1
                        if k == 'r':
                            conflict |= d & ~v
                        else:
                            spill_need = rm | (wm & ~mwm)
                            conflict |= (d & spill_need) & ~v
                            if k == 's':
                                rl_m = E & wm & (lr_a | ls_a)
                                v = (v & ~wm) | rl_m
                                d = d & ~(rm | wm)
                            else:
                                rl_m = E & wm & (lr_a | ls_a)
                                v &= (~wm | rl_m)
                    if sw:
                        if is_unc:
                            v |= sw
                        d |= sw
            else:
                for _, sw, _ in stmts_list[i]:
                    if sw:
                        if is_unc:
                            v |= sw
                        d |= sw
            return v, d
        changed = True
        while changed:
            changed = False
            for i in range(n):
                if not reach[i]:
                    continue
                v, d = run(i, vin[i], din[i])
                for t in succ_out[i]:
                    nv = (vin[t] & v) if reach[t] else v
                    nd = (din[t] | d) if reach[t] else d
                    if not reach[t] or nv != vin[t] or nd != din[t]:
                        reach[t] = True; vin[t] = nv; din[t] = nd
                        if has_fwd_cycle and t <= i:
                            changed = True
        if reach[n]:
            conflict |= din[n] & ~vin[n]
        if conflict & ~E == 0:
            if conflict:
                raise RuntimeError('ppu_regcache: unresolved conflict in %s: %s' % (
                    name, [r for r in U if conflict & bit[r]]))
            break
        E |= conflict
    # Compute exact per-register reload counts on reachable lines for individual eager eviction
    evict = set()
    if E:
        rl_counts = {}
        for i in range(n):
            if not reach[i]:
                continue
            info = ev_live_info[i]
            if not info:
                continue
            eidx = 0
            for _, _, evs in stmts_list[i]:
                for k, rm, wm, mwm, _ in evs:
                    lr_a, ls_a = info[eidx]
                    eidx += 1
                    if k == 's':
                        rl_m = E & wm & (lr_a | ls_a)
                    elif k == 'c':
                        rl_m = E & wm & (lr_a | ls_a)
                    else:
                        continue
                    while rl_m:
                        lsb = rl_m & -rl_m
                        rl_counts[lsb] = rl_counts.get(lsb, 0) + 1
                        rl_m ^= lsb
        for r in U:
            b = bit[r]
            if not (E & b):
                continue
            nsy_r = rl_counts.get(b, 0)
            if r[0] == 'v' and r not in ('cr', 'xer'):
                if vr and nsy_r > VR_EAGER_K * refs[r]:
                    evict.add(r)
            elif refs[r] < minref:
                if nsy_r > 1 or nsy_r >= refs[r]:
                    evict.add(r)
    if evict:
        return _transform_fn_impl(name, body, vr, vexcl | frozenset(evict), minref, minref_fpr, minref_cr)
    def spill(d):
        return ''.join(st_reg(r) for r in U if d & bit[r])
    def loads(m):
        return ''.join(ld_reg(r) for r in U if m & bit[r])
    out = []; nsync = 0; nst = 0; nld = 0; nrl = 0; saved_spills = 0; saved_rl = 0
    for i, nl in enumerate(tl):
        if not reach[i]:
            out.append(nl); continue
        v = vin[i]; d = din[i]
        need = rd_line[i] & ~v
        v |= need
        ld = loads(need & ~d)
        nld += ld.count(';')
        info = ev_live_info[i]
        if info:
            ev_emits = []
            eidx = 0
            for sr, sw, evs in stmts_list[i]:
                for k, rm, wm, mwm, custom_rw in evs:
                    lr_a, ls_a = info[eidx]
                    eidx += 1
                    if k == 'r':
                        ev_emits.append(('r', d, 0, False))
                    else:
                        spill_need = rm | (wm & ~mwm)
                        sd = d & spill_need
                        saved_spills += _popcount(d & (mwm & ~rm))
                        if k == 's':
                            rl_m = E & wm & (lr_a | ls_a)
                            saved_rl += _popcount((E & wm) & ~(lr_a | ls_a))
                            v = (v & ~wm) | rl_m
                            d = d & ~(rm | wm)
                        else:
                            rl_m = E & wm & (lr_a | ls_a)
                            saved_rl += _popcount((E & wm) & ~(lr_a | ls_a))
                            v &= (~wm | rl_m)
                        ev_emits.append((k, sd, rl_m, custom_rw))
                if sw:
                    if not line_cond_start[i]:
                        v |= sw
                    d |= sw
            it_em = iter(ev_emits)
            spans = spans_list[i]
            def _s(m):
                if spans and _in_spans(m.start(), spans):
                    return m.group(0)
                ek, sd, rl_m, custom_rw = next(it_em)
                s_ = spill(sd)
                nonlocal nsync, nst, nrl
                nst += s_.count(';')
                if ek != 'r':
                    nsync += 1
                    if (not INTERPROC) and (not custom_rw) and (rl_m == E):
                        return '{ ' + s_ + m.group(0) + ' RC_RL }'
                    r_ = loads(rl_m)
                    nrl += r_.count(';')
                    return '{ ' + s_ + m.group(0) + (' ' + r_ if r_ else ' ') + '}'
                return '{ ' + s_ + 'return; }'
            nl2 = EVT.sub(_s, nl)
        else:
            nl2 = nl
        if ld:
            lm = LABEL.match(nl2)
            if lm:   # keep the label first: `loc_X: loads; rest`
                nl2 = nl2[:lm.end()] + ' ' + ld + nl2[lm.end():]
            else:
                nl2 = '        ' + ld + nl2.lstrip(' ')
        out.append(nl2)
    end = spill(din[n]) if reach[n] else ''
    nst += end.count(';')
    dstats['fns'] = 1; dstats['sync'] = nsync; dstats['regs'] = len(U); dstats['spills'] = nst
    dstats['lazyloads'] = nld; dstats['ip_reloads'] = nrl
    dstats['ip_spill_saved'] = saved_spills; dstats['dead_rl_saved'] = saved_rl
    dstats['eager'] = _popcount(E)
    dstats['iters'] = it
    entry_e = E & (lr_in[0] | ls_in[0])
    rl = ' '.join(ld_reg(r).strip() for r in U if E & bit[r])
    def init(r):
        if entry_e & bit[r]:
            return ld_reg(r)[len(local(r)) + 3:].rstrip('; ')
        return '_mm_setzero_si128()' if r[0] == 'v' and r not in ('cr', 'xer') else '0'
    decl = ''.join('    %s %s = %s;\n' % (ctype(r), local(r), init(r)) for r in U)
    head = '#define RC_RL %s\n' % rl
    return (head, decl, out, end), dstats, skips


def transform_fn(name, body, stats, vr=None, vexcl=frozenset(), minref=None):
    """body = list of lines between the opening and the closing brace (exclusive)."""
    minref = MINREF if minref is None else minref
    minref_fpr = int(_MINREF_FPR_ENV) if _MINREF_FPR_ENV is not None else min(minref, 2)
    minref_cr = int(_MINREF_CR_ENV) if _MINREF_CR_ENV is not None else min(minref, 2)
    res, dstats, skips = _transform_fn_impl(name, body, vr, vexcl, minref, minref_fpr, minref_cr)
    for k in ('fns', 'skipped', 'skipped_ctx', 'sync', 'regs', 'spills', 'lazyloads', 'eager', 'vr_rw', 'vr_keep',
              'ip_spill_saved', 'dead_rl_saved'):
        if dstats.get(k):
            stats[k] = stats.get(k, 0) + dstats[k]
    if INTERPROC and dstats.get('ip_reloads'):
        stats['ip_reloads'] = stats.get('ip_reloads', 0) + dstats['ip_reloads']
    if dstats.get('iters'):
        stats['iters'] = max(stats.get('iters', 0), dstats['iters'])
    if skips:
        stats.setdefault('skip_names', set()).update(skips)
    return res


def emit_ab(o, name, l, body, close, stats, vmb):
    """v241B --vr-ab: old/new twin + dispatcher. Returns False (emit normally) when --vr changes nothing."""
    st2 = dict(fns=0, skipped=0, skipped_ctx=0, sync=0, regs=0, spills=0)
    body_n = [ND_SUB(x) for x in body] if ND_SUB else body     # --nodrain only in the new copy
    rn = transform_fn(name, body_n, st2, True, minref=MINREF_NEW)
    ro = transform_fn(name, body, stats, False)
    if vmb:
        raise SystemExit('--vr-ab with --vmb is not supported')
    def render(tag, r, b):
        hdr = l.replace('void %s(' % name, 'void %s__%s(' % (name, tag), 1)
        if r is None:
            return [hdr] + list(b) + [close]
        head, decl, out, end = r
        return [head, hdr, decl] + list(out) + ['    ' + end + '\n', close, '#undef RC_RL\n']
    to, tn = render('o', ro, body), render('n', rn, body_n)
    if [x.replace('__n(', '__o(', 1) for x in tn] == to:
        return False    # the new code generation changes nothing here
    o.extend(to); o.extend(tn)
    o.append('void %s(ppu_context* ctx) { if (V241_VR_PICK()) %s__n(ctx); else %s__o(ctx); }   /* v241B --vr-ab */\n'
             % (name, name, name))
    stats['vr_ab'] = stats.get('vr_ab', 0) + 1
    return True


ND_SUB = None
MINREF_NEW = int(os.environ.get('PPU_RC_MINREF_NEW', str(MINREF)))   # v241B experiment: MINREF of the --vr-ab new copies only
VR_EAGER_K = float(os.environ.get('PPU_VR_EAGER_K', '2'))
DRAIN_CALL = re.compile(r'\b(func_[0-9A-Fa-f]{8}\w*)\(ctx\); DRAIN_TRAMPOLINE\(ctx\);')
ANY_FUNC_CALL = re.compile(r'\b(func_[0-9A-Fa-f]{8}\w*)\(ctx\);')
def scan_setters(src):
    import glob
    d = os.path.dirname(os.path.abspath(src))
    defined, setters = set(), set()
    undrained = {}
    files = sorted(glob.glob(os.path.join(d, 'ppu_recomp_[0-9][0-9][0-9].cpp')))
    if not files:
        raise SystemExit('--nodrain: no sibling ppu_recomp_NNN.cpp next to ' + src)
    for f in files:
        cur = None
        with open(f, 'r', encoding='latin-1') as fh:
            for l in fh:
                if l.startswith('void func_'):
                    m = FN_START.match(l.rstrip('\r\n'))
                    if m:
                        cur = m.group(1); defined.add(cur); continue
                if l.startswith('}'):
                    cur = None; continue
                if not cur:
                    continue
                code = _strip_comment(l)
                if 'g_trampoline_fn' in code:
                    setters.add(cur)
                if 'func_' in code:
                    for cm in ANY_FUNC_CALL.finditer(code):
                        callee = cm.group(1)
                        if (callee + '(ctx); DRAIN_TRAMPOLINE(ctx);') not in code:
                            undrained.setdefault(cur, set()).add(callee)
    # Exact conservative fixed-point transitive closure: a function is only drain-free
    # if it never sets g_trampoline_fn directly AND makes no undrained call to a setter/unknown fn.
    changed = True
    while changed:
        changed = False
        for fn, callees in undrained.items():
            if fn in setters:
                continue
            if any(c not in defined or c in setters for c in callees):
                setters.add(fn)
                changed = True
    return defined, setters


def _local_if_used(m, used):
    key = m.group(0)
    r = _REG_STR_MAP.get(key)
    if r is None:
        r = regname(m)
    return _REG_LOC_MAP.get(key) if (r in used and key in _REG_LOC_MAP) else (local(r) if r in used else key)


def _compute_preserved(body, pre_codes=None, pre_labels=None, pre_succ=None):
    """Exact forward clean-bitflow proving which g14..g31 (_cs_N), v20..v31 (stvx/lvx), and
    f14..f31 (stfd/lfd) are saved unmodified in the straight-line prologue and restored before
    every reachable return AND reachable fall-off-the-end closing brace."""
    cs_saved = {}
    for l in body:
        if '_cs_' not in l:
            break
        sm = _CS_DECL_RX.match(l)
        if sm:
            k = int(sm.group(1))
            if 14 <= k <= 31:
                cs_saved[k] = 1 << GBIT['g%d' % k]
        else:
            break
    cand_vr = []
    cand_fpr = []
    if any(('ctx->vr[' in x and 'ppu_stvx16' in x) or ('ctx->fpr[' in x and 'vm_write64' in x) for x in body[:120]):
        frame, stdu_idx, _, _, _, _, cand_vr, cand_fpr = _scan_prologue_saves(body, cs_saved.keys(), vr_enabled=True)
    else:
        frame, stdu_idx = None, -1
    r1_lines = None
    vr_promos = []
    fpr_promos = []
    if cand_vr or cand_fpr:
        r1_lines = [(j, lj) for j, lj in enumerate(body) if 'ctx->gpr[1]' in lj]
        ok_r1 = True
        for i, l in r1_lines:
            if i == stdu_idx:
                continue
            if _R1_MOD_RX.search(l):
                am = _R1_ADDR_RX.match(l.strip())
                if not (am and frame is not None and int(am.group(1)) == 1 and int(am.group(2), 0) == frame):
                    ok_r1 = False
                    break
        if ok_r1:
            g_in = _compute_gpr_consts(body)
            vr_promos, fpr_promos = _find_vr_fpr_promos(
                body, frame, stdu_idx, cand_vr, cand_fpr, g_in=g_in, r1_lines=r1_lines)
    cand_mask = 0
    rest_at = {}
    reg_bit = {}
    for k, b in cs_saved.items():
        cand_mask |= b
        reg_bit[('g', k)] = b
    for _, v, loads_v in vr_promos:
        b = 1 << GBIT['v%d' % v]
        cand_mask |= b
        reg_bit[('v', v)] = b
        for j, _, _ in loads_v:
            rest_at[j] = rest_at.get(j, 0) | b
    for _, f, loads_f in fpr_promos:
        b = 1 << GBIT['f%d' % f]
        cand_mask |= b
        reg_bit[('f', f)] = b
        for j, _, _ in loads_f:
            rest_at[j] = rest_at.get(j, 0) | b
    if not cand_mask:
        return 0
    n = len(body)
    if pre_codes is not None and pre_succ is not None:
        codes = pre_codes
        succ_out = pre_succ
    else:
        codes = []
        labels = {}
        raw_succ = []
        for i, l in enumerate(body):
            code = _strip_comment(l)
            codes.append(code)
            if 'loc_' in code:
                lm = LABEL.match(code)
                if lm:
                    labels[lm.group(1)] = i
            has_goto = 'goto ' in code
            targets = GOTO.findall(code) if has_goto else []
            fall = not ((has_goto and _UNCOND_GOTO_FULL_RX.match(code)) or ('return;' in code and _UNCOND_RET_FULL_RX.match(code)))
            raw_succ.append((targets, fall))
        succ_out = [([i + 1] if fall else []) + [labels[t] for t in targets if t in labels]
                    for i, (targets, fall) in enumerate(raw_succ)]
    c_in = [None] * (n + 1)
    c_in[0] = cand_mask
    work = [0]
    in_work = {0}
    ret_clean = None
    while work:
        i = work.pop()
        in_work.discard(i)
        cur = c_in[i]
        code = codes[i]
        rm = rest_at.get(i, 0)
        csr = _CS_REST_RX.match(code) if '_cs_' in code else None
        if rm:
            cur |= rm
        elif csr and int(csr.group(1)) in cs_saved:
            cur |= cs_saved[int(csr.group(1))]
        else:
            if '_' in code and ('lv2_syscall' in code or 'ps3_hle_call' in code or 'g_trampoline_fn' in code or 'func_' in code):
                cur = 0
            if cur and 'ctx->gpr[' in code:
                for wm in _GPR_WR_RX.finditer(code):
                    b = reg_bit.get(('g', int(wm.group(1))), 0)
                    if b: cur &= ~b
                if '&ctx->gpr[' in code:
                    for am in _GPR_ADDR_RX.finditer(code):
                        b = reg_bit.get(('g', int(am.group(1))), 0)
                        if b: cur &= ~b
            if cur and 'ctx->vr[' in code:
                for vm in _VR_REF_RX.finditer(code):
                    b = reg_bit.get(('v', int(vm.group(1))), 0)
                    if b:
                        pre = code[vm.start() - 1] if vm.start() > 0 else ''
                        wa = WRITE_AFTER.match(code, vm.end()) if (vm.end() < len(code) and code[vm.end()] in _WA_FIRST_CHARS) else None
                        if wa or (pre == '&' and not ('ppu_stvx16' in code and _RC_VR_RO_SFX_STVX.match(code, vm.end()))):
                            cur &= ~b
            if cur and 'ctx->fpr[' in code:
                for fm in _FPR_REF_RX.finditer(code):
                    b = reg_bit.get(('f', int(fm.group(1))), 0)
                    if b:
                        pre = code[fm.start() - 1] if fm.start() > 0 else ''
                        wa = WRITE_AFTER.match(code, fm.end()) if (fm.end() < len(code) and code[fm.end()] in _WA_FIRST_CHARS) else None
                        if pre == '&' or wa:
                            cur &= ~b
        if 'return;' in code:
            ret_clean = cur if ret_clean is None else (ret_clean & cur)
        for t in succ_out[i]:
            if c_in[t] is None:
                c_in[t] = cur
                if t < n and t not in in_work:
                    work.append(t); in_work.add(t)
            else:
                nc = c_in[t] & cur
                if nc != c_in[t]:
                    c_in[t] = nc
                    if t < n and t not in in_work:
                        work.append(t); in_work.add(t)
    # Include fall-off-the-end closing brace `}` if reachable
    if c_in[n] is not None:
        ret_clean = c_in[n] if ret_clean is None else (ret_clean & c_in[n])
    return 0 if ret_clean is None else ret_clean


def _compute_vf_preserved(body):
    """Compatibility wrapper returning preserved v20..v31 and f14..f31 mask."""
    return _compute_preserved(body) & (CALLEE_SAVED_FPRS_MASK | CALLEE_SAVED_VRS_MASK)


def _classify_ctx_reg_access(code, m):
    """Classify a `ctx->gpr/fpr/vr/cr/xer` occurrence as (is_read, is_write)."""
    start, end = m.start(), m.end()
    if start > 0 and code[start - 1] == '&':
        win_start = start - 40 if start > 41 else 0
        if _RC_VR_RO_PFX.search(code, win_start, start - 1):
            t_start = start - 15 if start > 15 else 0
            if 'ppu_vld' in code[t_start:start - 1]:
                return True, False
            if 'ppu_stvx16' in code[win_start:start - 1] and _RC_VR_RO_SFX_STVX.match(code, end):
                return True, False
            if 'memcpy' in code[win_start:start - 1] and _RC_VR_RO_SFX_MEM.match(code, end):
                return True, False
            if '_mm_load_si128' in code[win_start:start - 1]:
                return True, False
        if _RC_VR_WO_PFX.search(code, win_start, start - 1):
            t_start = start - 15 if start > 15 else 0
            tail = code[t_start:start - 1]
            if 'ppu_vst' in tail:
                return False, True
            if ('memcpy' in tail or 'memset' in tail) and _RC_VR_WO_SFX_MEM.match(code, end):
                return False, True
            if '_mm_store_si128' in code[win_start:start - 1]:
                return False, True
        return True, True
    clen = len(code)
    if end < clen:
        ch = code[end]
        if ch == ' ' and end + 1 < clen and code[end + 1] == '=' and (end + 2 >= clen or code[end + 2] != '='):
            return False, True
        if ch in _WA_FIRST_CHARS:
            wa = WRITE_AFTER.match(code, end)
            if wa:
                return wa.group(0).lstrip() != '=', True
    return True, False


def _parse_ip_fn_cfg(body, pre_codes=None):
    """Parse a non-opaque function body into per-line CFG records for exact live_in and local must_wr.
    Returns None if multiline/braceless."""
    n = len(body)
    lines_info = []
    labels = {}
    codes = pre_codes if pre_codes is not None else [_strip_comment(l) for l in body]
    for i, code in enumerate(codes):
        if code.count('{') != code.count('}') or BRACELESS.match(code):
            return None
        if 'loc_' in code:
            lm = LABEL.match(code)
            if lm:
                labels[lm.group(1)] = i
        cuts = _stmt_cuts(code, ())
        n_st = len(cuts) + 1
        st_r = [0] * n_st
        st_w = [0] * n_st
        st_calls = [[] for _ in range(n_st)]
        is_uncond = not _COND_OR_LOOP_RX.search(code)
        if 'ctx->' in code:
            for rm in REG_V.finditer(code):
                b = _REG_BIT_MAP.get(rm.group(0))
                if b is None:
                    b = 1 << GBIT[regname(rm)]
                si = _stmt_index(rm.start(), cuts) if cuts else 0
                ir, iw = _classify_ctx_reg_access(code, rm)
                if ir: st_r[si] |= b
                if iw: st_w[si] |= b
        if '(' in code and ('func_' in code or 'ps3_' in code):
            for cm in CALL.finditer(code):
                cn = cm.group(1)
                if cn.startswith('func_') or cn == 'ps3_indirect_call' or cn.startswith('ps3_taskwait_'):
                    st_calls[_stmt_index(cm.start(), cuts) if cuts else 0].append(cn)
        has_goto = 'goto ' in code
        targets = GOTO.findall(code) if has_goto else []
        is_ret = 'return;' in code
        fall = not ((has_goto and _UNCOND_GOTO_FULL_RX.match(code)) or (is_ret and _UNCOND_RET_FULL_RX.match(code)))
        lines_info.append(([(st_r[k], st_w[k], st_calls[k]) for k in range(n_st)], is_uncond, targets, fall, is_ret))
    succ = []
    preds = [[] for _ in range(n + 1)]
    for i, (_, _, targets, fall, _) in enumerate(lines_info):
        outs = ([i + 1] if fall else []) + [labels[t] for t in targets if t in labels]
        succ.append(outs)
        for t in outs:
            preds[t].append(i)
    return n, lines_info, succ, preds


def _compute_local_must_wr(cfg):
    """Forward intersection computing registers unconditionally written on ALL reachable paths to exit."""
    n, lines_info, succ, _ = cfg
    mw_in = [None] * (n + 1)
    mw_in[0] = 0
    work = [0]
    in_work = {0}
    ret_mw = None
    while work:
        i = work.pop()
        in_work.discard(i)
        cur = mw_in[i]
        stmts, is_uncond, _, _, is_ret = lines_info[i]
        if is_uncond:
            for _, sw, _ in stmts:
                cur |= sw
        if is_ret:
            ret_mw = cur if ret_mw is None else (ret_mw & cur)
        for t in succ[i]:
            if mw_in[t] is None:
                mw_in[t] = cur
                if t < n and t not in in_work:
                    work.append(t); in_work.add(t)
            else:
                nw = mw_in[t] & cur
                if nw != mw_in[t]:
                    mw_in[t] = nw
                    if t < n and t not in in_work:
                        work.append(t); in_work.add(t)
    if mw_in[n] is not None:
        ret_mw = mw_in[n] if ret_mw is None else (ret_mw & mw_in[n])
    return 0 if ret_mw is None else ret_mw


def _compute_fn_live_in(cfg, rd_map, must_wr_map, has_cycle):
    """Backward may-read-before-write over a function's CFG using current callee rd/must_wr maps."""
    n, lines_info, succ, preds = cfg
    live_in = [0] * (n + 1)
    changed = True
    while changed:
        changed = False
        for i in range(n - 1, -1, -1):
            cur = 0
            for t in succ[i]:
                cur |= live_in[t]
            stmts, is_uncond, _, _, _ = lines_info[i]
            for sr, sw, calls in reversed(stmts):
                if calls:
                    for cn in reversed(calls):
                        if cn == 'ps3_indirect_call':
                            cur |= ICALL_RD
                        elif cn in TASKWAIT_RW:
                            cur |= TASKWAIT_RW[cn][0]
                        else:
                            if is_uncond:
                                cur &= ~must_wr_map.get(cn, 0)
                            cur |= rd_map.get(cn, ALL98)
                if is_uncond and sw:
                    cur &= ~sw
                if sr:
                    cur |= sr
            if cur != live_in[i]:
                live_in[i] = cur
                if has_cycle:
                    for p in preds[i]:
                        if p >= i:
                            changed = True
                            break
    return live_in[0]


def scan_interproc_full(src):
    """Exact conservative fixed-point transitive READS (live-in), WRITES (may-write), and
    MUST_WRITES (must-write on all paths) bitmasks over all 98 registers (g0..g31, f0..f31,
    v0..v31, cr, xer) across all sibling ppu_recomp_NNN.cpp TUs."""
    import glob
    d = os.path.dirname(os.path.abspath(src))
    files = sorted(glob.glob(os.path.join(d, 'ppu_recomp_[0-9][0-9][0-9].cpp')))
    if not files:
        raise SystemExit('--interproc: no sibling ppu_recomp_NNN.cpp next to ' + src)
    raw_rd = {}; raw_wr = {}; callees = {}; opaque = set(); preserved = {}; cfgs = {}; cfg_cycles = {}
    for f in files:
        cur = None; has_tramp = False; cur_body = []; cur_codes = []
        with open(f, 'r', encoding='latin-1') as fh:
            for l in fh:
                if l.startswith('void func_'):
                    m = FN_START.match(l.rstrip('\r\n'))
                    if m:
                        cur = m.group(1); raw_rd[cur] = 0; raw_wr[cur] = 0; callees[cur] = set()
                        has_tramp = False; cur_body = []; cur_codes = []
                        continue
                if cur and l.startswith('}'):
                    if cur not in opaque:
                        cfg = _parse_ip_fn_cfg(cur_body, pre_codes=cur_codes)
                        if cfg is not None:
                            cfgs[cur] = cfg
                            cfg_cycles[cur] = any(t <= i for i in range(cfg[0]) for t in cfg[2][i])
                            # Derive raw_rd/raw_wr directly from parsed cfg (avoids double regex pass)
                            rr = rw = 0
                            for stmts, _, _, _, _ in cfg[1]:
                                for sr, sw, calls in stmts:
                                    rr |= sr; rw |= sw
                                    for cn in calls:
                                        if cn == 'ps3_indirect_call':
                                            rr |= ICALL_RD; rw |= ICALL_WR
                                        elif cn in TASKWAIT_RW:
                                            tr, tw = TASKWAIT_RW[cn]
                                            rr |= tr; rw |= tw
                            raw_rd[cur] = rr; raw_wr[cur] = rw
                            if not has_tramp:
                                pm = _compute_preserved(cur_body, pre_codes=cur_codes, pre_succ=cfg[2])
                                if pm:
                                    preserved[cur] = pm
                        else:
                            # Multiline fallback: scan cached stripped lines once
                            rr = rw = 0
                            for bcode in cur_codes:
                                if '(' in bcode and 'ps3_' in bcode:
                                    for cm in CALL.finditer(bcode):
                                        cn = cm.group(1)
                                        if cn == 'ps3_indirect_call':
                                            rr |= ICALL_RD; rw |= ICALL_WR
                                        elif cn in TASKWAIT_RW:
                                            tr, tw = TASKWAIT_RW[cn]
                                            rr |= tr; rw |= tw
                                if 'ctx->' in bcode:
                                    for rm in REG_V.finditer(bcode):
                                        b = _REG_BIT_MAP.get(rm.group(0))
                                        if b is None:
                                            b = 1 << GBIT[regname(rm)]
                                        ir, iw = _classify_ctx_reg_access(bcode, rm)
                                        if ir: rr |= b
                                        if iw: rw |= b
                            raw_rd[cur] = rr; raw_wr[cur] = rw
                            if not has_tramp:
                                pm = _compute_preserved(cur_body, pre_codes=cur_codes)
                                if pm:
                                    preserved[cur] = pm
                    cur = None; cur_body = []; cur_codes = []; continue
                if not cur:
                    continue
                if cur in opaque:
                    continue
                code = _strip_comment(l)
                cur_body.append(l)
                cur_codes.append(code)
                if 'g_trampoline_fn' in code:
                    has_tramp = True
                    opaque.add(cur)
                    continue
                if 'lv2_syscall' in code or 'ps3_hle_call' in code:
                    opaque.add(cur); continue
                if '(' in code:
                    for cm in CALL.finditer(code):
                        cn = cm.group(1)
                        if cn.startswith('ps3_taskwait_'):
                            if cn not in TASKWAIT_RW:
                                opaque.add(cur); break
                        elif cn == 'ps3_indirect_call':
                            continue
                        elif cn.startswith('func_'):
                            callees[cur].add(cn)
                        elif cn not in ALLOWED:
                            opaque.add(cur); break
    defined = set(raw_rd.keys())
    for fn, cs in callees.items():
        if fn not in opaque and any(c not in defined for c in cs):
            opaque.add(fn)
    rd = {}
    wr = {}
    must_wr = {}
    callers = {}
    rd_seed = {fn: (ALL98 if fn in opaque else 0) for fn in defined}
    for fn in defined:
        if fn in opaque:
            rd[fn] = ALL98; wr[fn] = ALL98; must_wr[fn] = 0
        else:
            pm = preserved.get(fn, 0)
            wr[fn] = raw_wr[fn] & ~pm
            if fn in cfgs:
                must_wr[fn] = _compute_local_must_wr(cfgs[fn]) & ~pm
                rd[fn] = _compute_fn_live_in(cfgs[fn], rd_seed, {}, cfg_cycles[fn]) if not callees[fn] else 0
            else:
                must_wr[fn] = 0
                rd[fn] = raw_rd[fn]
            for c in callees[fn]:
                callers.setdefault(c, []).append(fn)
    # Seed non-leaf CFG funcs with initial live-in assuming non-opaque callee rd=0 (exact least fixed point)
    for fn in defined:
        if fn not in opaque and fn in cfgs and callees[fn]:
            rd[fn] = _compute_fn_live_in(cfgs[fn], rd_seed, must_wr, cfg_cycles[fn])
    # Propagate may-write (wr) and live-in (rd) ONLY for non-leaf callers whose callees exist
    work = [fn for fn in defined if fn not in opaque and callees[fn]]
    in_work = set(work)
    while work:
        fn = work.pop()
        in_work.discard(fn)
        pm = preserved.get(fn, 0)
        nw = raw_wr[fn]
        for c in callees[fn]:
            nw |= wr[c]
        if pm:
            nw &= ~pm
        if fn in cfgs:
            nr = _compute_fn_live_in(cfgs[fn], rd, must_wr, cfg_cycles[fn])
        else:
            nr = raw_rd[fn]
            for c in callees[fn]:
                nr |= rd[c]
        if nr != rd[fn] or nw != wr[fn]:
            rd[fn] = nr; wr[fn] = nw
            for caller in callers.get(fn, ()):
                if caller not in opaque and caller not in in_work:
                    work.append(caller); in_work.add(caller)
    return rd, wr, must_wr


def scan_interproc(src):
    """Compatibility wrapper returning (rd, wr) masks."""
    rd, wr, _ = scan_interproc_full(src)
    return rd, wr


def main():
    src, dst = sys.argv[1], sys.argv[2]
    with open(src, 'r', encoding='latin-1', newline='') as fh:
        data = fh.read()
    lines = data.splitlines(True)
    global ND_SUB, IP_RD, IP_WR, IP_MUST_WR
    nd = [0]
    if NODRAIN:
        defined, setters = scan_setters(src)
        def _nd(m):
            if m.group(1) in defined and m.group(1) not in setters:
                nd[0] += 1
                return m.group(1) + '(ctx);'
            return m.group(0)
        ND_SUB = lambda l: DRAIN_CALL.sub(_nd, l) if 'DRAIN_TRAMPOLINE' in l else l
        if VRAB is None:
            lines = [ND_SUB(l) for l in lines]
            ND_SUB = None
    if INTERPROC:
        IP_RD, IP_WR, IP_MUST_WR = scan_interproc_full(src)
    else:
        IP_RD, IP_WR, IP_MUST_WR = {}, {}, {}
    stats = dict(fns=0, skipped=0, skipped_ctx=0, sync=0, regs=0, spills=0, total=0)
    vmb = '--vmb' in sys.argv
    if vmb:
        stats['vmb'] = 0
    VMB_DECL = '    uint8_t* const rc_vmb = vm_base;   /* v156 --vmb */\n'
    VMB_ON = '#undef PPU_VMB\n#define PPU_VMB rc_vmb\n'
    VMB_OFF = '#undef PPU_VMB\n#define PPU_VMB vm_base\n'
    o = []
    helpers_done = not (VRMODE or VRAB is not None)
    fp_done = not (VRMODE or VRAB is not None)
    nh_done = False
    o.append('/* v103 ppu_regcache.py: register-cached copy of %s -- generated at build time, do not edit. */\n'
             % src.replace('\\', '/').split('/')[-1])
    i, n = 0, len(lines)
    while i < n:
        l = lines[i]
        m = FN_START.match(l.rstrip('\r\n')) if l.startswith('void func_') else None
        if not m:
            o.append(l); i += 1
            if not helpers_done and l.startswith('#include "ppu_recomp.h"'):
                o.append(VR_HELPERS); helpers_done = True
            continue
        # Do NOT add __restrict to `ctx`: lifted PPU functions alias `ctx` via the
        # thread-local `g_active_ctx` (e.g. ppu_stwcx32/ppu_stdcx64 read
        # `g_active_ctx->reserve_addr` without taking `ctx`). Marking `ctx` as
        # __restrict lets LLVM DSE `ctx->reserve_addr = ea;` before ppu_stwcx32,
        # turning every lwarx/stwcx. loop (e.g. func_004203A8) into an infinite hang.
        j = i + 1
        while j < n and not lines[j].startswith('}'):
            j += 1
        if j >= n:
            raise SystemExit('unterminated function at line %d' % (i + 1))
        stats['total'] += 1
        if not fp_done:
            o.append(FP_HELPERS); fp_done = True
        if not nh_done:
            o.append(NATIVE_HOT_INC); nh_done = True
        body = lines[i + 1:j]
        _nh = NATIVE_HOT_FNS.get(m.group(1))
        if _nh is None and VRAB is not None and m.group(1) in VRAB:
            if emit_ab(o, m.group(1), l, body, lines[j], stats, vmb):
                i = j + 1
                continue
        body = strip_dead_prologue_saves(body, stats, ip_wr=(IP_WR if INTERPROC else None))
        r = transform_fn(m.group(1), body, stats)
        if vmb:
            o.append(VMB_ON); stats['vmb'] += 1
        if r is None:
            o.append(l)
            if vmb: o.append(VMB_DECL)
            if _nh:
                o.append('    if (%s(ctx)) return;\n' % _nh)
            o.extend(body)
            o.append(lines[j])
        else:
            head, decl, out, end = r
            o.append(head); o.append(l)
            if vmb: o.append(VMB_DECL)
            if _nh:
                o.append('    if (%s(ctx)) return;\n' % _nh)
            o.append(decl); o.extend(out)
            o.append('    ' + end + '\n'); o.append(lines[j])
            o.append('#undef RC_RL\n')
        if vmb:
            o.append(VMB_OFF)
        i = j + 1
    if not helpers_done:
        raise SystemExit('--vr: no #include "ppu_recomp.h" line to put the VMX helpers after')
    with open(dst, 'w', encoding='latin-1', newline='') as fh:
        fh.write(''.join(o))
    if NODRAIN:
        stats['nodrain'] = nd[0]
    if '--stats' in sys.argv:
        sk = stats.pop('skip_names', set())
        print(src, stats, file=sys.stderr)
        for s in sorted(sk)[:40]:
            print('  skipped', s, file=sys.stderr)


if __name__ == '__main__':
    main()
