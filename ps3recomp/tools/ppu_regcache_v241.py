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
DIRECT_ONLY_CALL = re.compile(r'^(func_[0-9A-Fa-f]{8}\w*)\(ctx\);$')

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
ppu_atomic_add16 ppu_vbswap32 sqrtf sqrt fabs fabsf signbit __builtin_clz __builtin_clzll
_mm_load_si128 _mm_store_si128
DRAIN_TRAMPOLINE ps3_indirect_call lv2_syscall ps3_hle_call
ps3_taskwait_begin ps3_taskwait_begin_r3 ps3_taskwait_spin ps3_taskwait_end'''.split())
COMMENT = re.compile(r'/\*.*?\*/')


def regname(m):
    if m.group(1):
        return ('g' if m.group(1) == 'gpr' else 'f') + m.group(2)
    if m.group(3):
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
static inline __m128i v241_sllv(__m128i a, __m128i n) { uint32_t x[4], c[4]; memcpy(x, &a, 16); memcpy(c, &n, 16);
    for (int i = 0; i < 4; i++) x[i] = x[i] << c[i]; memcpy(&a, x, 16); return a; }
static inline __m128i v241_srlv(__m128i a, __m128i n) { uint32_t x[4], c[4]; memcpy(x, &a, 16); memcpy(c, &n, 16);
    for (int i = 0; i < 4; i++) x[i] = x[i] >> c[i]; memcpy(&a, x, 16); return a; }
static inline __m128i v241_srav(__m128i a, __m128i n) { uint32_t x[4], c[4]; memcpy(x, &a, 16); memcpy(c, &n, 16);
    for (int i = 0; i < 4; i++) x[i] = (uint32_t)((int32_t)x[i] >> c[i]); memcpy(&a, x, 16); return a; }
#endif
static inline __m128i v241_bs(__m128i x) { return _mm_shuffle_epi8(x, _mm_setr_epi8(3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12)); }
static inline __m128  v241_f(__m128i x) { return _mm_castsi128_ps(v241_bs(x)); }
static inline __m128i v241_i(__m128 x)  { return v241_bs(_mm_castps_si128(x)); }
static inline __m128i v241_vperm(__m128i a, __m128i b, __m128i c) {
    const __m128i ix = _mm_and_si128(c, _mm_set1_epi8(0x0F));
    return _mm_blendv_epi8(_mm_shuffle_epi8(a, ix), _mm_shuffle_epi8(b, ix), _mm_slli_epi16(c, 3)); }
static inline __m128i v241_lvsl(uint8_t b) { return _mm_add_epi8(_mm_set1_epi8((char)b), _mm_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15)); }
static inline __m128i v241_lane32(uint32_t w, uint32_t k) {
    return _mm_and_si128(_mm_set1_epi32((int)w), _mm_cmpeq_epi32(_mm_set1_epi32((int)k), _mm_setr_epi32(0,1,2,3))); }
static inline __m128 v241_vmax(__m128 a, __m128 b) {   /* = the lifter's per-lane vmaxfp expression */
    __m128 r = _mm_blendv_ps(a, b, a);                                   /* equal: signbit(a) ? b : a */
    r = _mm_blendv_ps(r, b, _mm_cmpgt_ps(b, a)); r = _mm_blendv_ps(r, a, _mm_cmpgt_ps(a, b));
    r = _mm_blendv_ps(r, _mm_add_ps(b, b), _mm_cmpunord_ps(b, b));
    return _mm_blendv_ps(r, _mm_add_ps(a, a), _mm_cmpunord_ps(a, a)); }
static inline __m128 v241_vmin(__m128 a, __m128 b) {   /* = the lifter's per-lane vminfp expression */
    __m128 r = _mm_blendv_ps(b, a, a);                                   /* equal: signbit(a) ? a : b */
    r = _mm_blendv_ps(r, b, _mm_cmplt_ps(b, a)); r = _mm_blendv_ps(r, a, _mm_cmplt_ps(a, b));
    r = _mm_blendv_ps(r, _mm_add_ps(b, b), _mm_cmpunord_ps(b, b));
    return _mm_blendv_ps(r, _mm_add_ps(a, a), _mm_cmpunord_ps(a, a)); }
static inline uint32_t v241_cr6(__m128 m) { const int k = _mm_movemask_ps(m); return (k == 15 ? 8u : 0u) | (k == 0 ? 2u : 0u); }
static inline uint32_t v241_cr6i(__m128i m) { return v241_cr6(_mm_castsi128_ps(m)); }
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
}
NATIVE_HOT_INC = '#include "ppu_native_hot.h"\n'

V = r'ctx->vr\[(\d+)\]'
X = r'([^;{}]+?)'     # an ea expression
def _rx(t):
    t = re.escape(t).replace(r'V', V).replace(r'XX', X).replace(r'NN', r'(\d+)')
    return re.compile(t)
def _v(n): return 'ctx->vr[%s]' % n

def _bswap32(x): x &= 0xFFFFFFFF; return int.from_bytes(x.to_bytes(4, 'big'), 'little')
def _bswap16(x): x &= 0xFFFF; return int.from_bytes(x.to_bytes(2, 'big'), 'little')
def _s32(x): x &= 0xFFFFFFFF; return x - (1 << 32) if x >> 31 else x
def _s16(x): x &= 0xFFFF; return x - (1 << 16) if x >> 15 else x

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
 # logic
 (_rx('{ uint64_t* d = (uint64_t*)&V; uint64_t* a = (uint64_t*)&V; uint64_t* b = (uint64_t*)&V; d[0] = a[0] ^ b[0]; d[1] = a[1] ^ b[1]; }'),
  lambda m: '%s = _mm_xor_si128(%s, %s);' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))),
 (_rx('{ uint64_t* d = (uint64_t*)&V; uint64_t* a = (uint64_t*)&V; uint64_t* b = (uint64_t*)&V; d[0] = a[0] | b[0]; d[1] = a[1] | b[1]; }'),
  lambda m: '%s = _mm_or_si128(%s, %s);' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))),
 (_rx('{ uint64_t* d=(uint64_t*)&V; uint64_t* a=(uint64_t*)&V; uint64_t* b=(uint64_t*)&V; for(int i=0;i<2;i++) d[i]=a[i]&b[i]; }'),
  lambda m: '%s = _mm_and_si128(%s, %s);' % (_v(m.group(1)), _v(m.group(2)), _v(m.group(3)))),
 (_rx('{ uint64_t* d=(uint64_t*)&V; uint64_t* a=(uint64_t*)&V; uint64_t* b=(uint64_t*)&V; d[0]=a[0]&~b[0]; d[1]=a[1]&~b[1]; }'),
  lambda m: '%s = _mm_andnot_si128(%s, %s);' % (_v(m.group(1)), _v(m.group(3)), _v(m.group(2)))),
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
]


VR_OFF = set(int(x) for x in os.environ.get('PPU_VR_RULES_OFF', '').split(',') if x)   # debug: disable rules


def vr_rewrite(l, stats):
    """Replace the VMX template on this line (if any) by its intrinsic form, still spelled with ctx->vr[N]
    (REG.sub turns those into rc_vN afterwards). Lines without a known template are returned unchanged."""
    for k, (rx, fn) in enumerate(VR_RULES):
        if k in VR_OFF:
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


def _compute_gpr_consts(body):
    """Conservative forward dataflow tracking exact constant integer values of ctx->gpr[0..31]."""
    n = len(body)
    labels = {}
    succ = []
    for i, l in enumerate(body):
        lm = LABEL.match(l)
        if lm:
            labels[lm.group(1)] = i
        targets = GOTO.findall(l)
        if _UNCOND_GOTO_RX.match(l) or _UNCOND_RET_RX.match(l):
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
        if 'lv2_syscall' in l or 'ps3_hle_call' in l or 'g_trampoline_fn' in l:
            cur.clear()
        elif 'ps3_indirect_call' in l or 'func_' in l or 'DRAIN_TRAMPOLINE' in l:
            for r in range(14):
                cur.pop(r, None)
        elif 'ps3_taskwait_' in l:
            pass
        elif 'switch' in l:
            for r in range(14):
                cur.pop(r, None)
        else:
            lm = _LI_GPR_RX.match(l)
            mm = None if lm else _MR_GPR_RX.match(l)
            if lm:
                cur[int(lm.group(1))] = int(lm.group(2), 0)
            elif mm:
                dst, src = int(mm.group(1)), int(mm.group(2))
                if src in cur:
                    cur[dst] = cur[src]
                else:
                    cur.pop(dst, None)
            else:
                for wm in _GPR_WR_RX.finditer(l):
                    cur.pop(int(wm.group(1)), None)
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


def _line_r1_disjoint(lj, tgt, sz, frame, gconst):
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
        if dst != 1 and tgt >= 0 and 'vm_read' not in lj and 'vm_write' not in lj and 0 <= ov < tgt:
            matched += 1
            return matched >= n_r1
    return False


def _find_vr_fpr_promos(body, frame, stdu_idx, cand_vr, cand_fpr, g_in=None, joined_body=None):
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
            if re.search(r'\b_cs_v%d\b' % v, joined_body):
                continue
            loads_v = []
            ok = True
            for j, lj in enumerate(body):
                if j == li or j == stdu_idx or 'ctx->gpr[1]' not in lj:
                    continue
                tgt = off_v if (frame is None or j < stdu_idx) else post_off
                gc = g_in[j]
                lm = _LVX_R1_RX.match(lj)
                if lm and int(lm.group(3)) == v and lj.count('ctx->gpr[1]') == 1:
                    r_idx = int(lm.group(2))
                    if gc is not None and gc.get(r_idx) == tgt:
                        loads_v.append((j, lm.group(1), lm.group(4)))
                        continue
                if not _line_r1_disjoint(lj, tgt, 16, frame, gc):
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
            if re.search(r'\b_cs_f%d\b' % f, joined_body):
                continue
            loads_f = []
            ok = True
            for j, lj in enumerate(body):
                if j == li or j == stdu_idx or 'ctx->gpr[1]' not in lj:
                    continue
                tgt = off_v if (frame is None or j < stdu_idx) else post_off
                lm = _LFD_R1_RX.match(lj)
                if lm and int(lm.group(3)) == f and int(lm.group(2), 16) == tgt and lj.count('ctx->gpr[1]') == 1:
                    loads_f.append((j, lm.group(1), lm.group(4)))
                    continue
                if not _line_r1_disjoint(lj, tgt, 8, frame, g_in[j]):
                    ok = False
                    break
            if ok and loads_f:
                fpr_promos.append((li, f, loads_f))
    return vr_promos, fpr_promos


def _scan_prologue_saves(body, cs_saved=frozenset()):
    """Scan straight-line prologue for stdu, GPR/LR/CR/VR/FPR saves."""
    n = len(body)
    idx = 0
    while idx < n and _CS_DECL_RX.match(body[idx]):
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
        sm = _STDU_RX.match(l)
        if sm and sm.group(1) == sm.group(2):
            v = int(sm.group(1), 16)
            if v < 0 and frame is None:
                frame = -v
                stdu_idx = i
                continue
            else:
                break
        if _R1_MOD_RX.search(l):
            break
        if l.strip() == 'ctx->gpr[0] = ctx->lr;':
            lr_in_r0 = True
            r0_val = None
            mod_gprs.add(0)
            continue
        if l.strip() == 'ctx->gpr[12] = ctx->cr;':
            cr_in_r12 = True
            mod_gprs.add(12)
            continue
        lm0 = _LI_GPR_RX.match(l)
        if lm0 and int(lm0.group(1)) == 0:
            r0_val = int(lm0.group(2), 0)
            lr_in_r0 = False
            mod_gprs.add(0)
            continue
        svm = _STVX_R1_R0_RX.match(l)
        if svm:
            vr = int(svm.group(1))
            if 20 <= vr <= 31 and vr not in mod_vrs and vr not in vr_seen and r0_val is not None:
                cand_vr.append((i, vr, r0_val, frame is not None))
                vr_seen.add(vr)
            continue
        sfm = _STFD_R1_RX.match(l)
        if sfm:
            fr = int(sfm.group(1))
            off_v = int(sfm.group(2), 16)
            if 14 <= fr <= 31 and fr not in mod_fprs and fr not in fpr_seen:
                cand_fpr.append((i, fr, off_v, frame is not None))
                fpr_seen.add(fr)
            continue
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
        crm = _CR_SAVE_RX.match(l)
        if crm and cr_in_r12 and cand_cr is None:
            off_s = crm.group(1)
            off_v = int(off_s, 16)
            if (frame is None and off_v == 0x8) or (frame is not None and off_v == frame + 0x8):
                cand_cr = (i, off_s, off_v, frame is not None)
                continue
        for wm in _GPR_WR_RX.finditer(l):
            rg = int(wm.group(1))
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


def strip_dead_prologue_saves(body, stats):
    """Eliminate proven-dead `_cs_K` prologue `vm_write64` stores and promote LR/CR/GPR/VR/FPR saves."""
    cs_saved = set()
    idx = 0
    n = len(body)
    while idx < n:
        m = _CS_DECL_RX.match(body[idx])
        if not m:
            break
        k = int(m.group(1))
        if 14 <= k <= 31:
            cs_saved.add(k)
        idx += 1

    frame, stdu_idx, cand_cs, cand_promo, cand_lr, cand_cr, cand_vr, cand_fpr = _scan_prologue_saves(body, cs_saved)
    if not VRMODE:
        cand_vr = []

    if not cand_cs and not cand_promo and cand_lr is None and cand_cr is None and not cand_vr and not cand_fpr:
        return body

    # Safety check: verify stack pointer `r1` is only adjusted by prologue stdu and epilogue +frame
    # (or never adjusted if frame is None). Also reject if any non-epilogue address of r1 could alias.
    if not _r1_only_frame_adj(body, frame, stdu_idx):
        return body

    # Reject if any instruction escapes an address into the callee-save/LR area (`rX = r1 + C` with C >= min_off)
    min_cs_post = None
    if frame is not None:
        for _, _, _, ov, after in cand_cs:
            eff = ov if after else (frame + ov)
            if min_cs_post is None or eff < min_cs_post:
                min_cs_post = eff
    # Check dead _cs_K stores: slot string must not appear anywhere else in body, and no address escape >= slot
    drop_lines = set()
    for li, k, off_s, off_v, after in cand_cs:
        # Must be inside callee-save zone (pre-stdu negative red-zone or post-stdu within frame)
        if after:
            if not (0 < off_v < frame):
                continue
            post_off = off_v
        else:
            if not (-0x120 <= off_v < 0):
                continue
            post_off = (frame + off_v) if frame is not None else off_v
        needle1 = 'ctx->gpr[1] + ' + off_s
        if not after and frame is not None:
            needle2_u = 'ctx->gpr[1] + 0x%X' % post_off
            needle2_l = 'ctx->gpr[1] + 0x%x' % post_off
        else:
            needle2_u = needle1
            needle2_l = needle1
        aliased = False
        for j, lj in enumerate(body):
            if j == li:
                continue
            if needle1 in lj or needle2_u in lj or needle2_l in lj:
                aliased = True
                break
            # Conservative check: if any non-vm_read/vm_write computes an address off r1 >= post_off
            if 'ctx->gpr[1]' in lj and 'vm_read' not in lj and 'vm_write' not in lj:
                am = _R1_ADDR_RX.match(lj.strip())
                if am and int(am.group(1)) == 1:
                    continue
                if 'ctx->gpr[1] +' in lj or 'ctx->gpr[1] -' in lj:
                    # Check if it's a known smaller local-var or negative red-zone offset (hex or decimal)
                    om = re.search(r'ctx->gpr\[1\] \+ \(int64_t\)\((-?0x[0-9A-Fa-f]+|-?\d+)\)', lj)
                    if om and int(om.group(1), 0) < post_off:
                        continue
                    aliased = True
                    break
        if not aliased:
            drop_lines.add(li)

    # Wave 28: strip dead TOC saves `vm_write64(ctx->gpr[1] + 0x28, ctx->gpr[2]);` when TOCFIX
    # eliminated every reload of `ctx->gpr[1] + 0x28` in this function and no r1 address <= 0x28 escapes!
    if frame is not None and frame >= 0x30:
        toc_writes = []
        toc_used = False
        for j, lj in enumerate(body):
            ls = lj.strip()
            if ls == 'vm_write64(ctx->gpr[1] + 0x28, ctx->gpr[2]);':
                toc_writes.append(j)
            elif 'ctx->gpr[1] + 0x28' in lj or 'ctx->gpr[1] + 40)' in lj:
                toc_used = True
                break
            elif 'ctx->gpr[1]' in lj and 'vm_read' not in lj and 'vm_write' not in lj:
                am = _R1_ADDR_RX.match(ls)
                if am and int(am.group(1)) == 1:
                    continue
                if 'ctx->gpr[1] +' in lj or 'ctx->gpr[1] -' in lj:
                    om = re.search(r'ctx->gpr\[1\] \+ \(int64_t\)\((-?0x[0-9A-Fa-f]+|-?\d+)\)', lj)
                    if om:
                        ov = int(om.group(1), 0)
                        if ov > 0x28 or ov < 0:
                            continue
                    toc_used = True
                    break
        if toc_writes and not toc_used:
            for j in toc_writes:
                drop_lines.add(j)
            stats['dead_toc'] = stats.get('dead_toc', 0) + len(toc_writes)

    # Check dead LR save/reload round-trip: `ctx->gpr[1] + LR_OFF` only written at cand_lr and read via _LR_LOAD_RX
    lr_replace = None
    if cand_lr is not None and frame is not None:
        li, off_s, off_v, after = cand_lr
        post_lr_s = hex(frame + 0x10)
        # Note: pre-stdu is `0x10`, post-stdu is `frame + 0x10` (same physical slot!)
        # Normalize hex case (lifter uses uppercase hex like 0x90 / 0x1A0)
        post_lr_hex = '0x%X' % (frame + 0x10)
        post_lr_hex_l = '0x%x' % (frame + 0x10)
        lr_loads = []
        lr_ok = True
        for j, lj in enumerate(body):
            if j == li:
                continue
            if ('ctx->gpr[1] + ' + off_s) in lj or ('ctx->gpr[1] + ' + post_lr_hex) in lj or ('ctx->gpr[1] + ' + post_lr_hex_l) in lj:
                lm = _LR_LOAD_RX.match(lj)
                if lm and int(lm.group(3), 16) in (0x10, frame + 0x10):
                    lr_loads.append((j, lm.group(1), lm.group(4)))
                else:
                    lr_ok = False
                    break
        if lr_ok and lr_loads:
            lr_replace = (li, lr_loads)

    # Wave 31 Win C: promote dead CR save/reload round-trip at `frame + 0x8` to `uint32_t _cs_cr`.
    cr_replace = None
    if cand_cr is not None and frame is not None:
        li, off_s, off_v, after = cand_cr
        tgt_cr = frame + 0x8
        cr_loads = []
        cr_ok = True
        for j, lj in enumerate(body):
            if j == li or j == stdu_idx or 'ctx->gpr[1]' not in lj:
                continue
            lm = _CR_LOAD_RX.match(lj)
            if lm and int(lm.group(2), 16) == tgt_cr and lj.count('ctx->gpr[1]') == 1:
                cr_loads.append((j, lm.group(1), lm.group(3)))
                continue
            if not _line_r1_disjoint(lj, tgt_cr, 4, frame, None):
                cr_ok = False
                break
        if cr_ok and cr_loads and not any('_cs_cr' in x for x in body):
            cr_replace = (li, cr_loads)

    # Wave 30 Win C: promote non-_cs_ ABI callee-save GPR (r14..r31) stack save/restore pairs
    # (positive offsets after stdu, or negative red-zone offsets in frameless leaves) to `_cs_K`.
    joined_body = ''.join(body) if (cand_promo or cand_vr or cand_fpr) else ''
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
            if re.search(r'\b_cs_%d\b' % k, joined_body):
                continue
            loads_k = []
            ok = True
            for j, lj in enumerate(body):
                if j == li or j == stdu_idx:
                    continue
                if 'ctx->gpr[1]' not in lj:
                    continue
                tgt = off_v if (frame is None or j < stdu_idx) else post_off
                lm = _CS_LD_RX.match(lj)
                if lm and int(lm.group(2)) == k and int(lm.group(3), 16) == tgt:
                    if lj.count('ctx->gpr[1]') == 1:
                        loads_k.append((j, lm.group(1), lm.group(4)))
                        continue
                # Verify every r1 access on this line is strictly disjoint from [tgt, tgt + 8)
                matched_r1 = 0
                for vm in _VM_ACC_R1_RX.finditer(lj):
                    matched_r1 += 1
                    w = int(vm.group(1)) // 8
                    c = int(vm.group(2), 0)
                    if c < tgt + 8 and c + w > tgt:
                        ok = False
                        break
                if not ok:
                    break
                am = _R1_ADDR_RX.match(lj.strip())
                if am and int(am.group(1)) == 1 and frame is not None and int(am.group(2), 0) == frame:
                    matched_r1 += 2  # `r1 = r1 + frame` contains two `ctx->gpr[1]` tokens
                if matched_r1 < lj.count('ctx->gpr[1]'):
                    # Check safe local-var pointer escape strictly disjoint from callee-save slot
                    if tgt >= 0 and 'vm_read' not in lj and 'vm_write' not in lj:
                        om = re.search(r'ctx->gpr\[1\] \+ \(int64_t\)\((-?0x[0-9A-Fa-f]+|-?\d+)\)', lj)
                        if om and matched_r1 == 0 and lj.count('ctx->gpr[1]') == 1 and int(om.group(1), 0) < tgt:
                            continue
                    ok = False
                    break
            if ok and loads_k:
                promo_replaces.append((li, k, loads_k))

    # Wave 31 Win B: promote prologue/epilogue callee-saved v20..v31 (ppu_stvx16/lvx)
    # and f14..f31 (stfd/lfd) to local host `_cs_vK` / `_cs_fK` variables.
    vr_promos, fpr_promos = _find_vr_fpr_promos(body, frame, stdu_idx, cand_vr, cand_fpr, joined_body=joined_body)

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


def transform_fn(name, body, stats, vr=None, vexcl=frozenset(), minref=None):
    minref = MINREF if minref is None else minref
    REG = (REG_V if vr else REG_N) if vr is not None else globals()['REG']
    vr = VRMODE if vr is None else vr
    """body = list of lines between the opening and the closing brace (exclusive)."""
    refs = {}
    for l in body:
        code = COMMENT.sub('', l)
        for c in CALL.finditer(code):
            n = c.group(1)
            if n.startswith('func_') or n in ALLOWED:
                continue
            stats['skipped'] += 1
            stats.setdefault('skip_names', set()).add(name + ':' + n)
            return None
        # the dataflow below is line-based: every line must be a complete statement sequence
        if code.count('{') != code.count('}') or BRACELESS.match(code):
            stats['skipped'] += 1
            stats.setdefault('skip_names', set()).add(name + ':multiline')
            return None
        for m in REG.finditer(l):
            r = regname(m)
            refs[r] = refs.get(r, 0) + 1
    # only registers referenced often enough are worth a local: every cached register costs a load
    # at entry and a store at exit/sync, and with ~30 live locals x86 runs out of callee-saved
    # registers (the slow-path calls in the memory helpers) and parks them on the stack anyway.
    used = set(r for r, c in refs.items() if (c >= minref and r not in vexcl) or (r[0] == 'v' and r not in ('cr', 'xer') and r not in vexcl))
    if not used:
        return None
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
            l = vr_rewrite(l, stats)
        if vr and 'ppu_f' in l:
            l = FP_FAST.sub(lambda m: m.group(1) + '_f(', l)
        nl = REG.sub(lambda m: local(regname(m)) if regname(m) in used else m.group(0), l)
        chk = EVT.sub('', nl)
        chk = REG.sub('', chk)
        chk = re.sub(r'ctx->(?:vr\[\d+\]|(?:lr|ctr|fpscr|vscr|reserve_addr|reserve_value|reserve_valid)\b)', '', chk)
        chk = COMMENT.sub('', chk)
        if re.search(r'\bctx\b', chk):
            stats['skipped_ctx'] += 1
            stats.setdefault('skip_names', set()).add(name + ':ctx:' + l.strip()[:60])
            return None
        tl.append(nl)
    # per line: ordered events (pos, kind, mask): 'R' read, 'w' write, 's' sync, 'c' conditional
    # sync, 'r' return. A register is cached lazily: loaded from ctx at the start of the first line
    # that reads it while its local is not known valid (V), so a call only costs the reloads of the
    # E set (registers that must stay valid everywhere) instead of every cached register.
    evs = []; labels = {}; succ = []; rd_line = []; late = 0
    for i, nl in enumerate(tl):
        e = []
        for m in LOC.finditer(nl):
            mk = bit[m.group(1)]
            pre = nl[max(0, m.start() - 1):m.start()]
            wa = WRITE_AFTER.match(nl, m.end())
            if pre == '&' or wa:
                e.append((m.start(), 'w', mk))
            if pre == '&' or not wa or not re.match(r'\s*=(?!=)', nl[m.end():]):
                e.append((m.start(), 'R', mk))   # plain read, compound assignment, ++/--, &x
        for m in EVT.finditer(nl):
            k = 'r'
            rw = None
            if m.group(1):
                # a sync resets the state only when it runs unconditionally: nothing but an
                # `ctx->lr = imm;` in front of it on its line (else: `if (c) { ...; sync }` etc.)
                k = 's' if UNCOND_PREFIX.match(COMMENT.sub('', nl[:m.start()])) else 'c'
                ms = m.group(0).strip()
                gr = gw = None
                twm = TASKWAIT_ONLY_CALL.match(ms)
                if twm and twm.group(1) in TASKWAIT_RW:
                    gr, gw = TASKWAIT_RW[twm.group(1)]
                elif ICALL_ONLY_CALL.match(ms):
                    gr, gw = ICALL_RD, ICALL_WR
                elif INTERPROC:
                    dm = DIRECT_ONLY_CALL.match(ms)
                    if dm and dm.group(1) in IP_RD:
                        callee = dm.group(1)
                        gr, gw = IP_RD[callee], IP_WR[callee]
                if gr is not None:
                    rm = 0; wm = 0
                    for r in U:
                        gb = GBIT[r]
                        if (gr >> gb) & 1: rm |= bit[r]
                        if (gw >> gb) & 1: wm |= bit[r]
                    rw = (rm, wm)
            e.append((m.start(), k, rw))
        e.sort(key=lambda t: (t[0], t[1] != 'R'))
        evs.append(e)
        r_all = 0; seen_sync = False
        for pos, k, mk in e:
            if k in ('s', 'c'): seen_sync = True
            elif k == 'R':
                if seen_sync: late |= mk     # read after a call on the same line: keep it eager
                else: r_all |= mk
        rd_line.append(r_all)
        lm = LABEL.match(nl)
        if lm: labels[lm.group(1)] = i
        succ.append(GOTO.findall(nl))
    n = len(tl)
    ALL = (1 << len(U)) - 1
    E = late
    it = 0
    while True:
        it += 1
        vin = [ALL] * (n + 1); din = [0] * (n + 1); reach = [False] * (n + 1)
        vin[0] = E; reach[0] = True
        conflict = 0
        def run(i, v, d, emit=None):
            need = rd_line[i] & ~v
            nonlocal conflict
            conflict |= need & d
            v |= need
            if emit is not None: emit.append(need & ~d)
            for pos, k, mk in evs[i]:
                if k == 'w': v |= mk; d |= mk
                elif k == 'r':
                    conflict |= d & ~v
                    if emit is not None: emit.append((d, 0))
                elif k in ('s', 'c'):
                    rm, wm = (ALL, ALL) if mk is None else mk
                    tm = rm | wm
                    conflict |= (d & tm) & ~v
                    if emit is not None: emit.append((d & tm, E & wm, mk is not None))
                    if k == 's':
                        v = (v & ~wm) | (E & wm)
                        d = d & ~tm
                    elif k == 'c':
                        v &= (~wm | E)   # merge of taken and not-taken paths
            return v, d
        changed = True
        while changed:
            changed = False
            for i in range(n):
                if not reach[i]: continue
                v, d = run(i, vin[i], din[i])
                for t in [i + 1] + [labels[x] for x in succ[i] if x in labels]:
                    nv = vin[t] & v if reach[t] else v
                    nd = din[t] | d
                    if not reach[t] or nv != vin[t] or nd != din[t]:
                        reach[t] = True; vin[t] = nv; din[t] = nd
                        if t <= i: changed = True
        # end of function: spill what may be dirty (must be valid)
        if reach[n]: conflict |= din[n] & ~vin[n]
        if conflict & ~E == 0: break
        E |= conflict
    # v241B: a VR that would have to be reloaded after EVERY call (eager set) stays in ctx instead (its templates are
    # left as they were): 16-byte reloads at each of many call sites cost more than the cached local saves.
    evr = frozenset(r for r in U if r[0] == 'v' and r not in ('cr', 'xer') and E & bit[r])
    if vr and evr:
        evr_mask = 0
        for r in evr: evr_mask |= bit[r]
        nsy = sum(bin(evr_mask & (ALL if mk is None else mk[1])).count('1')
                  for e in evs for _, k, mk in e if k in ('s', 'c'))
        nvl = sum(1 for x in body if 'ctx->vr[' in x)
        if nsy > VR_EAGER_K * nvl:   # many VR-clobbering call sites x eager VRs: the reloads would dominate
            return transform_fn(name, body, stats, vr, vexcl | evr, minref)
    def spill(d):
        return ''.join(st_reg(r) for r in U if d & bit[r])
    def loads(m):
        return ''.join(ld_reg(r) for r in U if m & bit[r])
    out = []; nsync = 0; nst = 0; nld = 0; nrl = 0
    for i, nl in enumerate(tl):
        if not reach[i]:
            out.append(nl); continue
        sp = []
        run(i, vin[i], din[i], sp)
        ld = loads(sp[0]); nld += ld.count(';')
        k = iter(sp[1:])
        def _s(m):
            ev_ = next(k)
            sd, rl_mask = ev_[0], ev_[1]
            custom_rw = len(ev_) > 2 and ev_[2]
            s_ = spill(sd)
            nonlocal nsync, nst, nrl
            nst += s_.count(';')
            if m.group(1):
                nsync += 1
                if INTERPROC or custom_rw:
                    r_ = loads(rl_mask)
                    nrl += r_.count(';')
                    return '{ ' + s_ + m.group(0) + (' ' + r_ if r_ else ' ') + '}'
                return '{ ' + s_ + m.group(0) + ' RC_RL }'
            return '{ ' + s_ + 'return; }'
        nl2 = EVT.sub(_s, nl)
        if ld:
            lm = LABEL.match(nl2)
            if lm:   # keep the label first: `loc_X: loads; rest`
                nl2 = nl2[:lm.end()] + ' ' + ld + nl2[lm.end():]
            else:
                nl2 = '        ' + ld + nl2.lstrip(' ')
        out.append(nl2)
    end = spill(din[n]) if reach[n] else ''
    nst += end.count(';')
    stats['fns'] += 1; stats['sync'] += nsync; stats['regs'] += len(U); stats['spills'] += nst
    stats['lazyloads'] = stats.get('lazyloads', 0) + nld
    if INTERPROC:
        stats['ip_reloads'] = stats.get('ip_reloads', 0) + nrl
    stats['eager'] = stats.get('eager', 0) + bin(E).count('1')
    stats['iters'] = max(stats.get('iters', 0), it)
    rl = ' '.join(ld_reg(r).strip() for r in U if E & bit[r])
    def init(r):
        if E & bit[r]:
            return ld_reg(r)[len(local(r)) + 3:].rstrip('; ')
        return '_mm_setzero_si128()' if r[0] == 'v' and r not in ('cr', 'xer') else '0'
    decl = ''.join('    %s %s = %s;\n' % (ctype(r), local(r), init(r)) for r in U)
    head = '#define RC_RL %s\n' % rl
    return head, decl, out, end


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
        for l in open(f, 'r', encoding='latin-1'):
            m = FN_START.match(l.rstrip('\r\n'))
            if m:
                cur = m.group(1); defined.add(cur); continue
            if l.startswith('}'):
                cur = None; continue
            if not cur:
                continue
            if 'g_trampoline_fn' in l:
                setters.add(cur)
            for cm in ANY_FUNC_CALL.finditer(l):
                callee = cm.group(1)
                if (callee + '(ctx); DRAIN_TRAMPOLINE(ctx);') not in l:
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


def _compute_vf_preserved(body):
    """Prove which v20..v31 and f14..f31 are saved unmodified in straight-line prologue
    and restored from the exact same disjoint stack slot before every reachable return."""
    frame, stdu_idx, _, _, _, _, cand_vr, cand_fpr = _scan_prologue_saves(body)
    if (not cand_vr and not cand_fpr) or not _r1_only_frame_adj(body, frame, stdu_idx):
        return 0
    g_in = _compute_gpr_consts(body)
    vr_promos, fpr_promos = _find_vr_fpr_promos(body, frame, stdu_idx, cand_vr, cand_fpr, g_in=g_in)
    if not vr_promos and not fpr_promos:
        return 0
    cand_mask = 0
    rest_at = {}
    reg_bit = {}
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
    n = len(body)
    labels = {}
    succ = []
    for i, l in enumerate(body):
        lm = LABEL.match(l)
        if lm:
            labels[lm.group(1)] = i
        targets = GOTO.findall(l)
        if _UNCOND_GOTO_RX.match(l) or _UNCOND_RET_RX.match(l):
            succ.append((targets, False))
        else:
            succ.append((targets, True))
    # Forward dataflow: bit set in clean[i] iff register currently holds its entry value.
    c_in = [None] * n
    c_in[0] = cand_mask
    work = [0]
    in_work = {0}
    ret_clean = None
    while work:
        i = work.pop()
        in_work.discard(i)
        cur = c_in[i]
        l = body[i]
        rm = rest_at.get(i, 0)
        if rm:
            cur |= rm
        else:
            if 'lv2_syscall' in l or 'ps3_hle_call' in l or 'g_trampoline_fn' in l:
                cur = 0
            elif 'func_' in l:
                # Conservative: direct call could overwrite v20..v31/f14..f31 before epilogue restore.
                cur = 0
            if 'ctx->vr[' in l:
                for vm in _VR_REF_RX.finditer(l):
                    v = int(vm.group(1))
                    b = reg_bit.get(('v', v), 0)
                    if b and 'ppu_stvx16' not in l:
                        cur &= ~b
            if 'ctx->fpr[' in l:
                for fm in _FPR_REF_RX.finditer(l):
                    f = int(fm.group(1))
                    b = reg_bit.get(('f', f), 0)
                    if b:
                        pre = l[max(0, fm.start() - 1):fm.start()]
                        wa = WRITE_AFTER.match(l, fm.end())
                        if pre == '&' or wa:
                            cur &= ~b
        if 'return;' in l:
            ret_clean = cur if ret_clean is None else (ret_clean & cur)
        targets, fall = succ[i]
        out_idx = ([i + 1] if fall and i + 1 < n else []) + [labels[t] for t in targets if t in labels]
        for t in out_idx:
            if c_in[t] is None:
                c_in[t] = cur
                if t not in in_work:
                    work.append(t); in_work.add(t)
            else:
                nc = c_in[t] & cur
                if nc != c_in[t]:
                    c_in[t] = nc
                    if t not in in_work:
                        work.append(t); in_work.add(t)
    return 0 if ret_clean is None else ret_clean


def scan_interproc(src):
    """Exact conservative fixed-point transitive READS/WRITES bitmasks over all 98 registers
    (g0..g31, f0..f31, v0..v31, cr, xer) across all sibling ppu_recomp_NNN.cpp TUs.
    Also detects exact lifter callee-save pairs for g14..g31 (`_cs_N`), f14..f31 (`stfd`/`lfd`),
    and v20..v31 (`stvx`/`lvx`) restored before every return in non-trampoline functions, and
    propagates exact ICALL_RD/ICALL_WR across pure ps3_indirect_call wrappers."""
    import glob
    d = os.path.dirname(os.path.abspath(src))
    files = sorted(glob.glob(os.path.join(d, 'ppu_recomp_[0-9][0-9][0-9].cpp')))
    if not files:
        raise SystemExit('--interproc: no sibling ppu_recomp_NNN.cpp next to ' + src)
    CS_SAVE = re.compile(r'^\s*uint64_t _cs_(\d+) = ctx->gpr\[\1\];\s*$')
    CS_REST = re.compile(r'^\s*ctx->gpr\[(\d+)\] = _cs_\1;\s*$')
    rd = {}; wr = {}; callees = {}; opaque = set(); preserved = {}
    for f in files:
        cur = None; cs_saved = 0; cs_seen = 0; cs_all_ret = None; has_tramp = False
        cur_body = []
        for l in open(f, 'r', encoding='latin-1'):
            m = FN_START.match(l.rstrip('\r\n'))
            if m:
                cur = m.group(1); rd[cur] = 0; wr[cur] = 0; callees[cur] = set()
                cs_saved = 0; cs_seen = 0; cs_all_ret = None; has_tramp = False
                cur_body = []
                continue
            if l.startswith('}'):
                if cur and not has_tramp:
                    pm = (cs_saved & cs_all_ret) if (cs_saved and cs_all_ret is not None) else 0
                    if pm or any(('ctx->vr[' in x and 'ppu_stvx16' in x) or ('ctx->fpr[' in x and 'vm_write64' in x) for x in cur_body[:120]):
                        pm |= _compute_vf_preserved(cur_body)
                    if pm:
                        preserved[cur] = pm
                cur = None; cur_body = []; continue
            if not cur:
                continue
            cur_body.append(l)
            sm = CS_SAVE.match(l)
            if sm:
                cs_saved |= 1 << int(sm.group(1))
            rm2 = CS_REST.match(l)
            if rm2:
                cs_seen |= 1 << int(rm2.group(1))
            if 'return;' in l:
                cs_all_ret = cs_seen if cs_all_ret is None else (cs_all_ret & cs_seen)
                cs_seen = 0
            elif LABEL.match(l):
                cs_seen = 0
            if 'g_trampoline_fn' in l:
                has_tramp = True
            if cur in opaque:
                continue
            code = COMMENT.sub('', l)
            if ('lv2_syscall' in code or 'ps3_hle_call' in code or 'g_trampoline_fn' in code):
                opaque.add(cur); continue
            r_cur = rd[cur]; w_cur = wr[cur]
            tw_bad = False
            for cm in CALL.finditer(code):
                cn = cm.group(1)
                if cn.startswith('ps3_taskwait_'):
                    if cn in TASKWAIT_RW:
                        tr, tw = TASKWAIT_RW[cn]
                        r_cur |= tr; w_cur |= tw
                    else:
                        opaque.add(cur); tw_bad = True; break
                elif cn == 'ps3_indirect_call':
                    r_cur |= ICALL_RD; w_cur |= ICALL_WR
                elif cn.startswith('func_'):
                    callees[cur].add(cn)
                elif cn not in ALLOWED:
                    opaque.add(cur); tw_bad = True; break
            if tw_bad or cur in opaque:
                continue
            for rm in REG_V.finditer(code):
                b = 1 << GBIT[regname(rm)]
                pre = code[max(0, rm.start() - 1):rm.start()]
                wa = WRITE_AFTER.match(code, rm.end())
                if pre == '&' or wa:
                    w_cur |= b
                if pre == '&' or not wa or not re.match(r'\s*=(?!=)', code[rm.end():]):
                    r_cur |= b
            rd[cur] = r_cur; wr[cur] = w_cur
    defined = set(rd.keys())
    for fn in opaque:
        rd[fn] = ALL98; wr[fn] = ALL98
    for fn, cs in callees.items():
        if fn not in opaque and any(c not in defined for c in cs):
            rd[fn] = ALL98; wr[fn] = ALL98; opaque.add(fn)
    changed = True
    while changed:
        changed = False
        for fn, cs in callees.items():
            if not cs or (rd[fn] == ALL98 and wr[fn] == ALL98):
                continue
            nr = rd[fn]; nw = wr[fn]
            for c in cs:
                nr |= rd[c]; nw |= wr[c]
            pm = preserved.get(fn, 0)
            if pm:
                nw &= ~pm
            if nr != rd[fn] or nw != wr[fn]:
                rd[fn] = nr; wr[fn] = nw; changed = True
    for fn, pm in preserved.items():
        wr[fn] &= ~pm
    return rd, wr


def main():
    src, dst = sys.argv[1], sys.argv[2]
    data = open(src, 'r', encoding='latin-1', newline='').read()
    lines = data.splitlines(True)
    global ND_SUB, IP_RD, IP_WR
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
        IP_RD, IP_WR = scan_interproc(src)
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
        m = FN_START.match(l.rstrip('\r\n'))
        if not m:
            o.append(l); i += 1
            if not helpers_done and l.startswith('#include "ppu_recomp.h"'):
                o.append(VR_HELPERS); helpers_done = True
            continue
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
        body = strip_dead_prologue_saves(body, stats)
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
    open(dst, 'w', encoding='latin-1', newline='').write(''.join(o))
    if NODRAIN:
        stats['nodrain'] = nd[0]
    if '--stats' in sys.argv:
        sk = stats.pop('skip_names', set())
        print(src, stats, file=sys.stderr)
        for s in sorted(sk)[:40]:
            print('  skipped', s, file=sys.stderr)


if __name__ == '__main__':
    main()
