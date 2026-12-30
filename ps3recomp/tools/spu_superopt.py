#!/usr/bin/env python3
"""spu_superopt.py -- Wave 11 SPU Superblock + Interprocedural Liveness + Vector Shufb Optimizer.

Transforms a register-cached lifted SPU file (spu/<image>/spu_recomp_rc.c) into a
semantically bit-exact, dramatically faster build-time copy (<build>/spu_opt/<image>/spu_recomp_rc.c):

  1. Superblock / Multi-Block Loop Merging (SCC-preserving):
     Merges connected direct SPU_XFER / SPU_FAST_XFER basic blocks (including all 770
     multi-block SPU loops across the 31 SPU images!) into unified C functions with
     direct `goto sb_B<j>;` transitions instead of spilling/reloading 30-50 u128
     registers + spu_tlc + musttail across every basic block.
     - Internal forward edges: zero spills, zero reloads, zero indirect barriers.
     - Internal loop back-edges (j <= i): single predicted-not-taken check for
       interrupts / lockstep / diagnostic hooks + `ctx->steps++; goto sb_B<j>;`.
     - Original public function symbols remain intact as 2-instruction musttail thunks
       so indirect branch tables (s_ibf_fn[]), s_spu_rc_pairs[], and brsl calls are
       100% unchanged.

  2. Exact Interprocedural Backward Liveness (EXT_LIVE_IN) + Intra-Superblock Liveness:
     - Computes exact fixed-point live-in GPR sets across all direct SPU_XFERs in the TU
       (treating all returns, indirect branches, calls, channels, halts, and solo funcs
       conservatively as reading all 128 GPRs).
     - Eliminates dead entry loads (`u128 rN;` instead of `rN = ctx->gpr[N];`).
     - Eliminates dead exit spills at external SPU_XFER sites (`dirty & (LIVE_IN[T] | {0..3})`).
     - Treats pure MFC parameter writes (`spu_wrch` for MFC_LSA/EAH/EAL/Size/TagID/WrTagMask)
       as GPR/LS-pure (zero spills/reloads across the 6 parameter writes per DMA).

  3. Portable SSE4.1/AVX2 spu_shufb Specialization:
     - Local constant-splat propagation: `spu_shufb(rA, rA, const_0x00010203)` ->
       `spu__v_splat_w0(rA)` (1-instruction `_mm_shuffle_epi32` instead of 7+ ops).
     - Same-source `spu_shufb(rA, rA, rC)` -> `spu__v_shufb_same(rA, rC)` (drops the
       redundant second pshufb, shift, and blendv).

100% cross-vendor portable (standard SSE4.1/AVX2 intrinsics in spu_helpers_vec.h).
Usage: spu_superopt.py <in.c> <out.c> [--stats] [--max-sb N] [--no-merge]
"""
import os
import re
import sys
from collections import defaultdict

sys.setrecursionlimit(100000)

ALL_REGS = frozenset(range(128))
ALWAYS_KEEP_XFER = frozenset((0, 1, 2, 3))

FHEAD_RE = re.compile(r'^(static\s+)?void\s+(\w+)\(spu_context\*\s*ctx\)\s*\{\s*$')
PC_FROM_NAME_RE = re.compile(r'^(\w+?)_spu_func_([0-9A-Fa-f]+)$')
GPR_RE = re.compile(r'ctx->gpr\[(\d+)\]')
ASSIGN_GPR_RE = re.compile(r'ctx->gpr\[(\d+)\]\s*=(?!=)')
REG_LOCAL_RE = re.compile(r'\br(\d+)\b')
LABEL_RE = re.compile(r'^\s*(loc_[0-9A-Fa-f]+):\s*$')
GOTO_RE = re.compile(r'^\s*(?:if\s*\((.*)\)\s*)?goto\s+(loc_[0-9A-Fa-f]+);\s*$')
SPILL_ONLY_RE = re.compile(r'^\s*(?:ctx->gpr\[\d+\]\s*=\s*r\d+;\s*)+$')
RELOAD_ONLY_RE = re.compile(r'^\s*(?:r\d+\s*=\s*ctx->gpr\[\d+\];\s*)*(?:spu_rc_ls\s*=\s*ctx->ls;\s*)+$')
LEAD_SPILL_RE = re.compile(r'^(?:\s*ctx->gpr\[\d+\]\s*=\s*r\d+;)+\s*')
TRAIL_RELOAD_RE = re.compile(r'\s*(?:r\d+\s*=\s*ctx->gpr\[\d+\];\s*)*(?:spu_rc_ls\s*=\s*ctx->ls;\s*)+$')
XFER_UNCOND_RE = re.compile(
    r'^\s*\{\s*ctx->pc\s*=\s*(0x[0-9A-Fa-f]+);\s*(SPU_(?:FAST_)?XFER)\(ctx,\s*(\w+)\);\s*\}\s*$'
)
LINK_XFER_RE = re.compile(
    r'^(\s*)(ctx->gpr\[\d+\]\s*=\s*spu_link\([^;]+\);)\s*(\{\s*ctx->pc\s*=\s*0x[0-9A-Fa-f]+;\s*SPU_(?:FAST_)?XFER\(ctx,\s*\w+\);\s*\})\s*$'
)
WRCH_PURE_RE = re.compile(
    r'^(\s*)spu_wrch\(ctx,\s*(MFC_LSA|MFC_EAH|MFC_EAL|MFC_Size|MFC_TagID|MFC_WrTagMask|16|17|18|19|20|22),\s*ctx->gpr\[(\d+)\]\);\s*$'
)
WRCH_TAGUPD_RE = re.compile(
    r'^(\s*)spu_wrch\(ctx,\s*(?:MFC_WrTagUpdate|23),\s*ctx->gpr\[(\d+)\]\);\s*$'
)
RDCH_PURE_RE = re.compile(
    r'^(\s*)ctx->gpr\[(\d+)\]\s*=\s*spu_rdch\(ctx,\s*(MFC_RdTagStat|MFC_RdAtomicStat|MFC_RdTagMask|24|27|12)\);\s*$')
RDCH_PURE_FIELD = {
    'MFC_RdTagStat': 'mfc_tag_status', '24': 'mfc_tag_status',
    'MFC_RdAtomicStat': 'atomic_stat', '27': 'atomic_stat',
    'MFC_RdTagMask': 'mfc_tag_mask', '12': 'mfc_tag_mask',
}
INT_CTRL_RE = re.compile(r'^(\s*)ctx->int_enable\s*=\s*([01]);\s*$')
WRCH_ANY_RE = re.compile(r'^\s*spu_wrch\(ctx,\s*[^,]+,\s*ctx->gpr\[(\d+)\]\);\s*$')
RDCH_ANY_RE = re.compile(r'^\s*ctx->gpr\[(\d+)\]\s*=\s*spu_(?:rdch|rchcnt)\(ctx,\s*[^)]+\);\s*$')
DIRECT_CALL_RE = re.compile(r'ctx->host_depth\+\+;\s*(\w+)\(ctx\);\s*spu_drain_call\(')
LINK_ASSIGN_RE = re.compile(r'ctx->gpr\[(\d+)\]\s*=\s*spu_link\(')
NORET_RE = re.compile(r'\breturn\b|\bSPU_RET\b|\bSPU_RET_REG\b|\bSPU_XFER\b|\bSPU_FAST_XFER\b|\bSPU_TAILCALL\b')

# Native SIMD kernel registry (Wave 12: 100% bit-exact cross-vendor SSE4.1/FMA kernels in spu_native_kernels.h)
# Maps rc_spu_func name -> (helper_fn, reads_frozenset, writes_frozenset, ret_reg)
NATIVE_KERNELS = {
    'jobmod_50f371dc382d_e3D90_rc_spu_func_00007AE0': ('spu_nk_e3D90_7AE0', frozenset((3, 4)), frozenset(), 0),
    'jobmod_50f371dc382d_e3D90_rc_spu_func_00007598': ('spu_nk_e3D90_7598', frozenset((3, 4, 5)), frozenset(), 0),
    'jobmod_50f371dc382d_e3D90_rc_spu_func_00004030': ('spu_nk_e3D90_4030', frozenset((3, 4)), frozenset((3,)), 0),
    'jobmod_50f371dc382d_e3D90_rc_spu_func_00004778': ('spu_nk_e3D90_4778', frozenset((3, 4)), frozenset((3,)), 0),
    'jobmod_d46637430ef9_e5BB8_rc_spu_func_00009390': ('spu_nk_e5BB8_9390', frozenset((3,)), frozenset((3,)), 0),
    'jobmod_d46637430ef9_e5BB8_rc_spu_func_00009888': ('spu_nk_e5BB8_9888', frozenset((3,)), frozenset((3,)), 0),
    'jobmod_d46637430ef9_e5BB8_rc_spu_func_00009640': ('spu_nk_e5BB8_9640', frozenset((3, 4)), frozenset(), 0),
    'jobmod_d46637430ef9_e5BB8_rc_spu_func_00008E30': ('spu_nk_e5BB8_8E30', frozenset((3, 4, 5)), frozenset(), 0),
}

# Local xfk finiteness propagation matchers
XFK2_RE = re.compile(r'^(\s*r(\d+)\s*=\s*spu_(?:fa|fs|fm)_k\()r(\d+),\s*r(\d+),\s*(\d+)(\);\s*)$')
XFK3_RE = re.compile(r'^(\s*r(\d+)\s*=\s*spu_(?:fma|fms|fnms)_k\()r(\d+),\s*r(\d+),\s*r(\d+),\s*(\d+)(\);\s*)$')
FINITE_DEF_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_(?:fa|fs|fm|fma|fms|fnms|csflt|cuflt)(?:_k)?\(')
FSMBI0_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_fsmbi\(0(?:x0+)?\);\s*$')
SPLAT_W_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu__v_splat_w[0-3]\(r(\d+)\);\s*$')
ROTQBYI_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_(?:rotqbyi|shlqbyi|rotqmbyi)\(r(\d+),\s*(-?(?:0x[0-9A-Fa-f]+|\d+))\);\s*$')
SELB_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_selb\(r(\d+),\s*r(\d+),\s*r(\d+)\);\s*$')
ANDC_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_andc\(r(\d+),\s*r(\d+)\);\s*$')

# Constant splat patterns for spu_shufb(a, b, c)
SPLAT_FN = {
    0x00010203: 'spu__v_splat_w0',
    0x04050607: 'spu__v_splat_w1',
    0x08090A0B: 'spu__v_splat_w2',
    0x0C0D0E0F: 'spu__v_splat_w3',
}
SPLAT_B_FN = {
    0x10111213: 'spu__v_splat_w0',
    0x14151617: 'spu__v_splat_w1',
    0x18191A1B: 'spu__v_splat_w2',
    0x1C1D1E1F: 'spu__v_splat_w3',
}
# Local reg-form constant/shufb/peephole matchers
ILA_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_ila\((0x[0-9A-Fa-f]+|\d+)\);\s*$')
IL_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_il\((-?(?:0x[0-9A-Fa-f]+|\d+))\);\s*$')
ILHU_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_ilhu\((0x[0-9A-Fa-f]+|\d+)\);\s*$')
SPLAT_U32_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_splat_u32\((0x[0-9A-Fa-f]+|\d+)\);\s*$')
FSMBI_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_fsmbi\((0x[0-9A-Fa-f]+|\d+)\);\s*$')
IOHL_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_iohl\(r(\d+),\s*(0x[0-9A-Fa-f]+|\d+)\);\s*$')
ORI0_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_ori\(r(\d+),\s*0(?:x0+)?\);\s*$')
XORI0_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_xori\(r(\d+),\s*0(?:x0+)?\);\s*$')
AI0_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_ai\(r(\d+),\s*0(?:x0+)?\);\s*$')
ANDIM1_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_andi\(r(\d+),\s*(?:-1|0x[Ff]{8})\);\s*$')
ANDI0_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_andi\(r(\d+),\s*0(?:x0+)?\);\s*$')
ORIM1_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_ori\(r(\d+),\s*(?:-1|0x[Ff]{8})\);\s*$')
SHL_ROT_IMM_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_(shli|roti|rotmi|rotmai)\(r(\d+),\s*(-?(?:0x[0-9A-Fa-f]+|\d+))\);\s*$')
COPY_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*r(\d+);\s*$')
BIN_ALG_LOCAL_RE = re.compile(r'^\s*r(\d+)\s*=\s*spu_(or|and|xor|a|sf|andc|orc|nand|nor|eqv|ceq)\(r(\d+),\s*r(\d+)\);\s*$')
SHUFB_SAME_LOCAL_RE = re.compile(r'\bspu_shufb\((r\d+),\s*\1,\s*r(\d+)\)')
SHUFB_ANY_LOCAL_RE = re.compile(r'\bspu_shufb\((r\d+),\s*(r\d+),\s*(r\d+)\)')
ASSIGN_LOCAL_RE = re.compile(r'\br(\d+)\s*=(?!=)')

# Strict whitelist of side-effect-free pure GPR helpers eligible for dead-store elimination
PURE_DSE_FUNCS = frozenset((
    'spu_il', 'spu_ila', 'spu_ilhu', 'spu_ilh', 'spu_fsmbi', 'spu_fsm',
    'spu_splat_u32', 'spu_make_preferred_u32', 'spu_iohl', 'spu_pref_u32',
    'spu_a', 'spu_sf', 'spu_ah', 'spu_sfh', 'spu_ai', 'spu_sfi', 'spu_ahi', 'spu_sfhi',
    'spu_addx', 'spu_sfx', 'spu_cg', 'spu_bg',
    'spu_and', 'spu_or', 'spu_xor', 'spu_andc', 'spu_orc', 'spu_nor', 'spu_nand', 'spu_eqv',
    'spu_selb', 'spu_andi', 'spu_ori', 'spu_xori', 'spu_andhi', 'spu_orhi', 'spu_xorhi',
    'spu_andbi', 'spu_orbi', 'spu_xorbi',
    'spu_ceq', 'spu_ceqh', 'spu_ceqb', 'spu_cgt', 'spu_clgt', 'spu_clgth',
    'spu_ceqi', 'spu_ceqhi', 'spu_ceqbi', 'spu_cgti', 'spu_cgthi', 'spu_cgtbi',
    'spu_clgti', 'spu_clgthi', 'spu_clgtbi',
    'spu_shl', 'spu_shli', 'spu_shlhi', 'spu_rot', 'spu_roti', 'spu_rotm', 'spu_rotmi',
    'spu_rotma', 'spu_rotmai', 'spu_rothmi', 'spu_rotmhi', 'spu_rotmahi',
    'spu_rotqbyi', 'spu_shlqbyi', 'spu_rotqmbyi', 'spu_rotqbi', 'spu_shlqbi', 'spu_rotqmbi',
    'spu_rotqbii', 'spu_shlqbii', 'spu_rotqmbii',
    'spu_xsbh', 'spu_xshw', 'spu_shufb', 'spu_mpy', 'spu_mpyu', 'spu_mpyh', 'spu_mpyhh',
    'spu_mpys', 'spu_mpya', 'spu_mpyi', 'spu_mpyui',
    'spu_clz', 'spu_cntb', 'spu_absdb', 'spu_avgb', 'spu_sumb',
    'spu_cbd', 'spu_chd', 'spu_cwd', 'spu_cdd', 'spu_cbx', 'spu_chx', 'spu_cwx', 'spu_cdx',
    'spu__v_shufb_same', 'spu__v_splat_w0', 'spu__v_splat_w1', 'spu__v_splat_w2', 'spu__v_splat_w3',
))
PURE_DSE_STMT_RE = re.compile(r'^\s*ctx->gpr\[(\d+)\]\s*=\s*([^;]+);\s*$')
CALL_IDENT_RE = re.compile(r'\b([A-Za-z_]\w*)\s*\(')


def _is_finite_u32(val):
    return (val & 0x7F800000) != 0x7F800000


def _classify_shufb_const(cv):
    bs = ((cv >> 24) & 0xFF, (cv >> 16) & 0xFF, (cv >> 8) & 0xFF, cv & 0xFF)
    if all((b & 0xC0) == 0x80 for b in bs):
        return ('const', 'spu_il(0)')
    if all((b & 0xE0) == 0xC0 for b in bs):
        return ('const', 'spu_il(-1)')
    if all((b & 0xE0) == 0xE0 for b in bs):
        return ('const', 'spu_il(-2139062144)')
    if all(b <= 0x0F or b >= 0x80 for b in bs):
        return ('a', None)
    if all((0x10 <= b <= 0x1F) or b >= 0x80 for b in bs):
        return ('b', None)
    return (None, None)


def is_dse_safe_pure_stmt(s):
    """Return destination GPR index iff `s` is a single side-effect-free GPR assignment."""
    m = PURE_DSE_STMT_RE.match(s)
    if not m or s.count(';') != 1:
        return None
    rhs = m.group(2).strip()
    if '=' in rhs or '++' in rhs or '--' in rhs or 'spu_ls_' in rhs:
        return None
    if 'ctx' in GPR_RE.sub('', rhs):
        return None
    for cm in CALL_IDENT_RE.finditer(rhs):
        if cm.group(1) not in PURE_DSE_FUNCS:
            return None
    return int(m.group(1))


def split_if(s):
    """'if (C) { B }' on one line -> (indent, C, B) or None."""
    st = s.lstrip()
    if not st.startswith('if ('):
        return None
    ind = s[:len(s) - len(st)]
    dep = 0
    j = -1
    for idx in range(3, len(st)):
        ch = st[idx]
        if ch == '(':
            dep += 1
        elif ch == ')':
            dep -= 1
            if dep == 0:
                j = idx
                break
    if j < 0:
        return None
    cond = st[4:j]
    rest = st[j + 1:].rstrip()
    if not (rest.startswith(' {') and rest.endswith('}')):
        return None
    body = rest[2:-1]
    d = 0
    for ch in body:
        if ch == '{':
            d += 1
        elif ch == '}':
            d -= 1
            if d < 0:
                return None
    if d != 0:
        return None
    return ind, cond, body


def is_pure_gpr(s):
    t = GPR_RE.sub('', s).replace('spu_ls_read128(ctx,', '').replace('spu_ls_write128(ctx,', '')
    return not re.search(r'\bctx\b|\breturn\b|\bextern\b|g_spu_|\bSPU_|^\s*#|\bgoto\b', t)


def loc_regs(s):
    return GPR_RE.sub(lambda m: 'r' + m.group(1), s)


def optimize_shufb_lines(lines, stats):
    """Safe intra-basic-block constant splat + same-source spu_shufb specialization +
    xfk finiteness propagation across shuffles/selects/abs.
    Works on already-register-cached lines (`rN = ...`). Resets state at any label,
    branch, impure call, or reload."""
    consts = {}  # reg_num -> uint32 splat word value
    finite = set()  # reg_nums guaranteed to hold finite float lanes (no exp=255)
    out = []
    for ln in lines:
        s = ln.strip()
        if (not s or s.endswith(':') or s.endswith(': ;') or 'goto ' in s or 'return' in s
                or 'SPU_' in s or 'spu_drain' in s or 'spu_indirect' in s
                or 'ctx->gpr[' in s or 'spu_rdch' in s or 'spu_rchcnt' in s
                or 'spu_stop' in s or 'spu_halt' in s or 'lodx_' in s
                or (s.startswith('if (') and '{' in s)):
            if 'spu_shufb(' in ln:
                new_ln, cnt = SHUFB_SAME_LOCAL_RE.subn(r'spu__v_shufb_same(\1, r\2)', ln)
                if cnt:
                    stats['shufb_same'] += cnt
                    ln = new_ln
            consts.clear()
            finite.clear()
            out.append(ln)
            continue

        # Rewrite spu_shufb(rA, rB, rC) using current uniform consts BEFORE updating destination reg
        if 'spu_shufb(' in ln:
            def _rep(m):
                ra, rb, rc_s = m.group(1), m.group(2), m.group(3)
                rc = int(rc_s[1:])
                cv = consts.get(rc)
                if cv is not None:
                    if cv in SPLAT_FN:
                        stats['shufb_splat'] += 1
                        return '%s(%s)' % (SPLAT_FN[cv], ra)
                    if cv in SPLAT_B_FN:
                        stats['shufb_splat'] += 1
                        return '%s(%s)' % (SPLAT_B_FN[cv], rb)
                    kind, expr = _classify_shufb_const(cv)
                    if kind == 'const':
                        stats['shufb_const'] += 1
                        return expr
                    if kind == 'a':
                        stats['shufb_same'] += 1
                        return 'spu__v_shufb_same(%s, %s)' % (ra, rc_s)
                    if kind == 'b':
                        stats['shufb_same'] += 1
                        return 'spu__v_shufb_same(%s, %s)' % (rb, rc_s)
                if ra == rb:
                    stats['shufb_same'] += 1
                    return 'spu__v_shufb_same(%s, %s)' % (ra, rc_s)
                return m.group(0)
            ln = SHUFB_ANY_LOCAL_RE.sub(_rep, ln)

        # Tighten spu_*_k(..., mask) using tracked finite float registers
        if '_k(' in ln:
            xm2 = XFK2_RE.match(ln)
            if xm2:
                pre, dst, a, b, mask_s, post = xm2.groups()
                omask = int(mask_s)
                nmask = omask
                if int(a) in finite:
                    nmask &= ~1
                if int(b) in finite:
                    nmask &= ~2
                if nmask != omask:
                    stats['xfk_clamps_elided'] += bin(omask ^ nmask).count('1')
                    ln = '%sr%s, r%s, %d%s' % (pre, a, b, nmask, post)
                dreg = int(dst)
                consts.pop(dreg, None)
                finite.add(dreg)
                out.append(ln)
                continue
            xm3 = XFK3_RE.match(ln)
            if xm3:
                pre, dst, a, b, c, mask_s, post = xm3.groups()
                omask = int(mask_s)
                nmask = omask
                if int(a) in finite:
                    nmask &= ~1
                if int(b) in finite:
                    nmask &= ~2
                if int(c) in finite:
                    nmask &= ~4
                if nmask != omask:
                    stats['xfk_clamps_elided'] += bin(omask ^ nmask).count('1')
                    ln = '%sr%s, r%s, r%s, %d%s' % (pre, a, b, c, nmask, post)
                dreg = int(dst)
                consts.pop(dreg, None)
                finite.add(dreg)
                out.append(ln)
                continue

        # Fast pre-filter (Wave 40A): skip spu_* regex cascade on plain copy/non-spu lines
        if 'spu_' not in ln:
            m = COPY_LOCAL_RE.match(ln) if '=' in ln else None
            if m:
                dst, src = int(m.group(1)), int(m.group(2))
                if dst == src:
                    stats['peephole_noop'] += 1
                    continue
                if src in consts:
                    consts[dst] = consts[src]
                else:
                    consts.pop(dst, None)
                if src in finite:
                    finite.add(dst)
                else:
                    finite.discard(dst)
                out.append(ln)
                continue
            for dm in ASSIGN_LOCAL_RE.finditer(ln):
                dreg = int(dm.group(1))
                consts.pop(dreg, None)
                finite.discard(dreg)
            out.append(ln)
            continue

        # Update tracked splat constants, algebraic peepholes, & finite-float set
        m = ILA_LOCAL_RE.match(ln)
        if m:
            dreg = int(m.group(1))
            val = int(m.group(2), 0) & 0x3FFFF
            consts[dreg] = val
            finite.add(dreg)  # top 14 bits are 0 -> exp != 255
            out.append(ln)
            continue
        m = IL_LOCAL_RE.match(ln)
        if m:
            dreg = int(m.group(1))
            val = int(m.group(2), 0) & 0xFFFFFFFF
            consts[dreg] = val
            if _is_finite_u32(val):
                finite.add(dreg)
            else:
                finite.discard(dreg)
            out.append(ln)
            continue
        m = SPLAT_U32_LOCAL_RE.match(ln)
        if m:
            dreg = int(m.group(1))
            val = int(m.group(2), 0) & 0xFFFFFFFF
            consts[dreg] = val
            if _is_finite_u32(val):
                finite.add(dreg)
            else:
                finite.discard(dreg)
            out.append(ln)
            continue
        m = ILHU_LOCAL_RE.match(ln)
        if m:
            dreg = int(m.group(1))
            val = (int(m.group(2), 0) & 0xFFFF) << 16
            consts[dreg] = val
            if _is_finite_u32(val):
                finite.add(dreg)
            else:
                finite.discard(dreg)
            out.append(ln)
            continue
        m = IOHL_LOCAL_RE.match(ln)
        if m:
            dst, src, imm = int(m.group(1)), int(m.group(2)), int(m.group(3), 0) & 0xFFFF
            ind = ln[:len(ln) - len(ln.lstrip())]
            if imm == 0:
                stats['peepholes'] += 1
                if dst == src:
                    stats['peephole_noop'] += 1
                    continue
                if src in consts:
                    consts[dst] = consts[src]
                else:
                    consts.pop(dst, None)
                if src in finite:
                    finite.add(dst)
                else:
                    finite.discard(dst)
                out.append('%sr%d = r%d;' % (ind, dst, src))
                continue
            if src in consts:
                val = consts[src] | imm
                consts[dst] = val
                if _is_finite_u32(val):
                    finite.add(dst)
                else:
                    finite.discard(dst)
            else:
                consts.pop(dst, None)
                finite.discard(dst)
            out.append(ln)
            continue
        m = ANDI0_LOCAL_RE.match(ln)
        if m:
            dreg = int(m.group(1))
            ind = ln[:len(ln) - len(ln.lstrip())]
            stats['peepholes'] += 1
            consts[dreg] = 0
            finite.add(dreg)
            out.append('%sr%d = spu_il(0);' % (ind, dreg))
            continue
        m = ORIM1_LOCAL_RE.match(ln)
        if m:
            dreg = int(m.group(1))
            ind = ln[:len(ln) - len(ln.lstrip())]
            stats['peepholes'] += 1
            consts[dreg] = 0xFFFFFFFF
            finite.discard(dreg)
            out.append('%sr%d = spu_il(-1);' % (ind, dreg))
            continue
        m = SHL_ROT_IMM_LOCAL_RE.match(ln)
        if m:
            dst, op, src, imm = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4), 0)
            ind = ln[:len(ln) - len(ln.lstrip())]
            if op == 'roti':
                sh = imm & 31
            elif op == 'shli':
                sh = imm & 0x3F
            else:
                sh = (0 - imm) & 0x3F
            if sh == 0:
                stats['peepholes'] += 1
                if dst == src:
                    stats['peephole_noop'] += 1
                    continue
                if src in consts:
                    consts[dst] = consts[src]
                else:
                    consts.pop(dst, None)
                if src in finite:
                    finite.add(dst)
                else:
                    finite.discard(dst)
                out.append('%sr%d = r%d;' % (ind, dst, src))
                continue
            if op in ('shli', 'rotmi') and sh >= 32:
                stats['peepholes'] += 1
                consts[dst] = 0
                finite.add(dst)
                out.append('%sr%d = spu_il(0);' % (ind, dst))
                continue
            consts.pop(dst, None)
            finite.discard(dst)
            out.append(ln)
            continue
        m = (ORI0_LOCAL_RE.match(ln) or XORI0_LOCAL_RE.match(ln)
             or AI0_LOCAL_RE.match(ln) or ANDIM1_LOCAL_RE.match(ln))
        if m:
            dst, src = int(m.group(1)), int(m.group(2))
            ind = ln[:len(ln) - len(ln.lstrip())]
            stats['peepholes'] += 1
            if dst == src:
                stats['peephole_noop'] += 1
                continue
            if src in consts:
                consts[dst] = consts[src]
            else:
                consts.pop(dst, None)
            if src in finite:
                finite.add(dst)
            else:
                finite.discard(dst)
            out.append('%sr%d = r%d;' % (ind, dst, src))
            continue
        m = COPY_LOCAL_RE.match(ln)
        if m:
            dst, src = int(m.group(1)), int(m.group(2))
            if dst == src:
                stats['peephole_noop'] += 1
                continue
            if src in consts:
                consts[dst] = consts[src]
            else:
                consts.pop(dst, None)
            if src in finite:
                finite.add(dst)
            else:
                finite.discard(dst)
            out.append(ln)
            continue
        m = FSMBI_LOCAL_RE.match(ln)
        if m:
            dreg = int(m.group(1))
            fval = int(m.group(2), 0) & 0xFFFF
            if fval == 0:
                consts[dreg] = 0
                finite.add(dreg)
                out.append(ln)
            elif fval == 0xFFFF:
                ind = ln[:len(ln) - len(ln.lstrip())]
                consts[dreg] = 0xFFFFFFFF
                finite.discard(dreg)
                stats['peepholes'] += 1
                out.append('%sr%d = spu_il(-1);' % (ind, dreg))
            else:
                consts.pop(dreg, None)
                finite.discard(dreg)
                out.append(ln)
            continue
        m = FINITE_DEF_RE.match(ln)
        if m:
            dreg = int(m.group(1))
            consts.pop(dreg, None)
            finite.add(dreg)
            out.append(ln)
            continue
        m = SPLAT_W_LOCAL_RE.match(ln)
        if m:
            dst, src = int(m.group(1)), int(m.group(2))
            if src in consts:
                consts[dst] = consts[src]
            else:
                consts.pop(dst, None)
            if src in finite:
                finite.add(dst)
            else:
                finite.discard(dst)
            out.append(ln)
            continue
        m = ROTQBYI_LOCAL_RE.match(ln)
        if m:
            dst, src, imm = int(m.group(1)), int(m.group(2)), int(m.group(3), 0)
            ind = ln[:len(ln) - len(ln.lstrip())]
            if 'spu_rotqbyi(' in ln and (imm & 15) == 0:
                stats['peepholes'] += 1
                if dst == src:
                    stats['peephole_noop'] += 1
                    continue
                if src in consts:
                    consts[dst] = consts[src]
                else:
                    consts.pop(dst, None)
                if src in finite:
                    finite.add(dst)
                else:
                    finite.discard(dst)
                out.append('%sr%d = r%d;' % (ind, dst, src))
                continue
            if 'spu_shlqbyi(' in ln:
                sh = imm & 0x1F
                if sh == 0:
                    stats['peepholes'] += 1
                    if dst == src:
                        stats['peephole_noop'] += 1
                        continue
                    if src in consts:
                        consts[dst] = consts[src]
                    else:
                        consts.pop(dst, None)
                    if src in finite:
                        finite.add(dst)
                    else:
                        finite.discard(dst)
                    out.append('%sr%d = r%d;' % (ind, dst, src))
                    continue
                if sh >= 16:
                    stats['peepholes'] += 1
                    consts[dst] = 0
                    finite.add(dst)
                    out.append('%sr%d = spu_il(0);' % (ind, dst))
                    continue
            if 'spu_rotqmbyi(' in ln:
                sh = (0 - imm) & 0x1F
                if sh == 0:
                    stats['peepholes'] += 1
                    if dst == src:
                        stats['peephole_noop'] += 1
                        continue
                    if src in consts:
                        consts[dst] = consts[src]
                    else:
                        consts.pop(dst, None)
                    if src in finite:
                        finite.add(dst)
                    else:
                        finite.discard(dst)
                    out.append('%sr%d = r%d;' % (ind, dst, src))
                    continue
                if sh >= 16:
                    stats['peepholes'] += 1
                    consts[dst] = 0
                    finite.add(dst)
                    out.append('%sr%d = spu_il(0);' % (ind, dst))
                    continue
            if 'spu_rotqbyi(' in ln and (imm & 3) == 0 and src in consts:
                consts[dst] = consts[src]
            else:
                consts.pop(dst, None)
            if (imm & 3) == 0 and src in finite:
                finite.add(dst)
            else:
                finite.discard(dst)
            out.append(ln)
            continue
        m = SELB_LOCAL_RE.match(ln)
        if m:
            dst, a, b, c = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
            ind = ln[:len(ln) - len(ln.lstrip())]
            cc = consts.get(c)
            pick = a if (a == b or cc == 0) else (b if cc == 0xFFFFFFFF else None)
            if pick is not None:
                stats['peepholes'] += 1
                if dst == pick:
                    stats['peephole_noop'] += 1
                    continue
                if pick in consts:
                    consts[dst] = consts[pick]
                else:
                    consts.pop(dst, None)
                if pick in finite:
                    finite.add(dst)
                else:
                    finite.discard(dst)
                out.append('%sr%d = r%d;' % (ind, dst, pick))
                continue
            consts.pop(dst, None)
            if a in finite and b in finite:
                finite.add(dst)
            else:
                finite.discard(dst)
            out.append(ln)
            continue
        m = BIN_ALG_LOCAL_RE.match(ln)
        if m:
            dst, op, a, b = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
            ind = ln[:len(ln) - len(ln.lstrip())]
            ca, cb = consts.get(a), consts.get(b)
            folded_const = None
            folded_reg = None
            if op == 'and':
                if ca == 0 or cb == 0:
                    folded_const = 0
                elif cb == 0xFFFFFFFF:
                    folded_reg = a
                elif ca == 0xFFFFFFFF or a == b:
                    folded_reg = b
            elif op == 'or':
                if ca == 0xFFFFFFFF or cb == 0xFFFFFFFF:
                    folded_const = 0xFFFFFFFF
                elif cb == 0:
                    folded_reg = a
                elif ca == 0 or a == b:
                    folded_reg = b
            elif op == 'xor':
                if a == b:
                    folded_const = 0
                elif cb == 0:
                    folded_reg = a
                elif ca == 0:
                    folded_reg = b
            elif op == 'a':
                if ca == 0 and cb == 0:
                    folded_const = 0
                elif cb == 0:
                    folded_reg = a
                elif ca == 0:
                    folded_reg = b
            elif op == 'sf':
                # SPU sf(a, b) computes b - a
                if a == b:
                    folded_const = 0
                elif ca == 0:
                    folded_reg = b
            elif op == 'andc':
                if a == b or ca == 0 or cb == 0xFFFFFFFF:
                    folded_const = 0
                elif cb == 0:
                    folded_reg = a
            elif op == 'orc':
                # SPU orc(a, b) computes a | ~b
                if a == b or cb == 0 or ca == 0xFFFFFFFF:
                    folded_const = 0xFFFFFFFF
                elif cb == 0xFFFFFFFF:
                    folded_reg = a
            elif op == 'nand':
                if ca == 0 or cb == 0:
                    folded_const = 0xFFFFFFFF
            elif op == 'nor':
                if ca == 0xFFFFFFFF or cb == 0xFFFFFFFF:
                    folded_const = 0
            elif op in ('eqv', 'ceq'):
                if a == b:
                    folded_const = 0xFFFFFFFF
            if folded_const is not None:
                stats['peepholes'] += 1
                consts[dst] = folded_const
                if _is_finite_u32(folded_const):
                    finite.add(dst)
                else:
                    finite.discard(dst)
                out.append('%sr%d = spu_il(%d);' % (ind, dst, -1 if folded_const == 0xFFFFFFFF else 0))
                continue
            if folded_reg is not None:
                stats['peepholes'] += 1
                if dst == folded_reg:
                    stats['peephole_noop'] += 1
                    continue
                if folded_reg in consts:
                    consts[dst] = consts[folded_reg]
                else:
                    consts.pop(dst, None)
                if folded_reg in finite:
                    finite.add(dst)
                else:
                    finite.discard(dst)
                out.append('%sr%d = r%d;' % (ind, dst, folded_reg))
                continue
            # Track exact finiteness for non-folded bitwise ops (exp != 255 preserved)
            is_fin = False
            if op == 'and':
                is_fin = (a in finite or b in finite or
                          (ca is not None and _is_finite_u32(ca)) or
                          (cb is not None and _is_finite_u32(cb)))
            elif op == 'andc':
                is_fin = (a in finite or (cb is not None and (cb & 0x7F800000) == 0x7F800000))
            elif op == 'xor':
                is_fin = ((a in finite and cb == 0x80000000) or (b in finite and ca == 0x80000000))
            consts.pop(dst, None)
            if is_fin:
                finite.add(dst)
            else:
                finite.discard(dst)
            out.append(ln)
            continue

        # Any other assignment kills destination register's constant & finiteness
        for dm in ASSIGN_LOCAL_RE.finditer(ln):
            dreg = int(dm.group(1))
            consts.pop(dreg, None)
            finite.discard(dreg)
        out.append(ln)
    return out


def canonicalize_body(raw_body):
    """Strip spu_regcache.py locals/spills/reloads back to canonical ctx->gpr[N] statements.
    Preserves spu_fa_k/spu_fm_k/SPU_IBF_CALL/lodx_v231_apply verbatim."""
    stmts = []
    for ln in raw_body:
        st = ln.strip()
        if not st:
            continue
        if st.startswith('uint8_t* spu_rc_ls = ctx->ls;'):
            continue
        if st.startswith('u128 ') and 'ctx->gpr[' in st:
            continue
        if SPILL_ONLY_RE.match(ln):
            continue
        if RELOAD_ONLY_RE.match(ln):
            continue
        sp = split_if(ln)
        if sp:
            ind, cond, body = sp
            cond_c = REG_LOCAL_RE.sub(lambda m: 'ctx->gpr[' + m.group(1) + ']', cond)
            body_c = LEAD_SPILL_RE.sub('', body.strip())
            body_c = TRAIL_RELOAD_RE.sub('', body_c).strip()
            body_c = REG_LOCAL_RE.sub(lambda m: 'ctx->gpr[' + m.group(1) + ']', body_c)
            ln_c = '%sif (%s) { %s }' % (ind, cond_c, body_c)
        else:
            ln_c = REG_LOCAL_RE.sub(lambda m: 'ctx->gpr[' + m.group(1) + ']', ln)
        # Split combined `ctx->gpr[N] = spu_link(...); { ctx->pc = ...; SPU_XFER(...); }`
        lm = LINK_XFER_RE.match(ln_c)
        if lm:
            stmts.append(lm.group(1) + lm.group(2))
            stmts.append(lm.group(1) + lm.group(3))
        else:
            stmts.append(ln_c)
    # Sanity check: no stray spu_rc_ls or local rN left
    for s in stmts:
        if 'spu_rc_ls' in s:
            raise ValueError('Stray spu_rc_ls after canonicalize: ' + s)
        if REG_LOCAL_RE.search(s):
            raise ValueError('Stray rN after canonicalize: ' + s)
    return stmts


def classify_stmts(stmts, known_fns):
    """Classify canonical statements into structured IR items."""
    items = []
    for s in stmts:
        m = LABEL_RE.match(s)
        if m:
            items.append(('label', m.group(1), s))
            continue
        m = GOTO_RE.match(s)
        if m:
            cond = m.group(1)
            if cond is None or is_pure_gpr('if (' + cond + ')'):
                items.append(('goto', (cond, m.group(2)), s))
                continue
        m = XFER_UNCOND_RE.match(s)
        if m and m.group(3) in known_fns:
            items.append(('xfer_uncond', (m.group(1), m.group(2), m.group(3)), s))
            continue
        m = WRCH_PURE_RE.match(s)
        if m:
            items.append(('wrch_pure', (m.group(1), m.group(2), int(m.group(3))), s))
            continue
        m = WRCH_TAGUPD_RE.match(s)
        if m:
            items.append(('wrch_tagupd', (m.group(1), int(m.group(2))), s))
            continue
        m = RDCH_PURE_RE.match(s)
        if m:
            items.append(('rdch_pure', (m.group(1), int(m.group(2)), RDCH_PURE_FIELD[m.group(3)]), s))
            continue
        m = INT_CTRL_RE.match(s)
        if m:
            items.append(('int_ctrl', (m.group(1), int(m.group(2))), s))
            continue
        if is_pure_gpr(s):
            items.append(('pure', None, s))
            continue
        sp = split_if(s)
        if sp and is_pure_gpr('if (' + sp[1] + ')'):
            ind, cond, body = sp
            xm = XFER_UNCOND_RE.match('{' + body + '}')
            if xm and xm.group(3) in known_fns:
                items.append(('xfer_cond', (ind, cond, xm.group(1), xm.group(2), xm.group(3)), s))
                continue
            items.append(('if_impure', (ind, cond, body), s))
            continue
        items.append(('impure', None, s))
    return items


def pure_uses_defs(s):
    """Return (uses, kills) for a pure canonical statement."""
    u = set(int(x) for x in GPR_RE.findall(s))
    d = set(int(x) for x in ASSIGN_GPR_RE.findall(s))
    if len(d) == 1 and s.count(';') == 1:
        m = ASSIGN_GPR_RE.search(s)
        rhs = s[m.end():]
        lhs_u = set(int(x) for x in GPR_RE.findall(s[:m.start()]))
        rhs_u = set(int(x) for x in GPR_RE.findall(rhs))
        return lhs_u | rhs_u, d
    return u, set()


def is_noret_impure(s):
    return (not re.search(r'\bif\b', s)) and (NORET_RE.search(s) is not None)


def is_clean_abi_ret_func(items):
    """Return True iff every SPU_RET(ctx) in this function is a genuine function return
    (i.e. r0 is either never written or only restored from Local Store via spu_ls_read128,
    never computed by spu_ila/spu_selb/spu_a as a computed branch)."""
    for k, v, s in items:
        if k == 'pure':
            if re.search(r'ctx->gpr\[0\]\s*=(?!=)', s) and 'spu_ls_read128' not in s:
                return False
        elif k == 'rdch_pure':
            if v[1] == 0:
                return False
        elif k in ('impure', 'if_impure'):
            # Calls write ctx->gpr[0] = spu_link(...), which is fine only if the function
            # restores r0 from stack before returning -- wait: if a function calls a callee
            # via brsl $r0, it MUST have saved r0 on entry and restored r0 via ls_read128
            # before SPU_RET, EXCEPT tail/computed tricks. So if there's any non-call write
            # to gpr[0] that isn't spu_link or spu_ls_read128, be conservative.
            if re.search(r'ctx->gpr\[0\]\s*=(?!=)', s) and 'spu_link(' not in s and 'spu_ls_read128' not in s:
                return False
    return True


def spu_ret_reg_of_stmt(s):
    """Return link register K (0 for SPU_RET(ctx), K for SPU_RET_REG(ctx, K)) or None."""
    st = s.strip()
    if re.match(r'^(?:ctx->int_enable\s*=\s*[01];\s*)?SPU_RET\(ctx\);$', st):
        return 0
    m = re.match(r'^(?:ctx->int_enable\s*=\s*[01];\s*)?SPU_RET_REG\(ctx,\s*(\d+)\);$', st)
    if m:
        return int(m.group(1))
    return None


def pure_leaf_ret_reg(items):
    """Return link register K (>=0) iff every statement in items is pure/label/goto/wrch_pure
    or a clean SPU_RET / SPU_RET_REG(ctx, K) (all using the same K), with zero XFERs, zero
    calls, zero channels (other than pure wrch), and rK never written. Else return None."""
    ret_reg = None
    for k, v, s in items:
        if k in ('pure', 'label', 'goto', 'wrch_pure'):
            continue
        elif k == 'impure':
            rr = spu_ret_reg_of_stmt(s)
            if rr is None:
                return None
            if ret_reg is None:
                ret_reg = rr
            elif ret_reg != rr:
                return None
        elif k == 'if_impure':
            rr = spu_ret_reg_of_stmt(v[2])
            if rr is None:
                return None
            if ret_reg is None:
                ret_reg = rr
            elif ret_reg != rr:
                return None
        else:
            return None
    if ret_reg is None:
        return None
    # Verify ret_reg is never overwritten inside the leaf
    pat = re.compile(r'ctx->gpr\[%d\]\s*=(?!=)' % ret_reg)
    for k, v, s in items:
        if k == 'pure' and pat.search(s):
            return None
    return ret_reg


def is_spu_ret_stmt(s):
    """Exact standalone `SPU_RET(ctx);` or `SPU_RET_REG(ctx, K);`."""
    return spu_ret_reg_of_stmt(s) is not None


def compute_func_live_in(items, ext_live_in, ret_live=ALL_REGS, clean_ret=False, collect_after_calls=None,
                         true_in=None, is_jobmod=False):
    """Compute exact entry LIVE_IN set for one canonicalized function given ext_live_in
    and this function's ret_live set. If collect_after_calls is a dict (callee -> set),
    records LIVE_AFTER immediately after every direct call site."""
    n = len(items)
    labels = {}
    for i, (k, v, _) in enumerate(items):
        if k == 'label':
            labels[v] = i
    succ = []
    for i, (k, v, s) in enumerate(items):
        nx = [i + 1] if i + 1 <= n else []
        if k == 'goto':
            cond, tgt = v
            succ.append(([i + 1] if cond is not None else []) + [labels[tgt]])
        elif k == 'xfer_uncond':
            succ.append([])
        elif k == 'impure' and is_noret_impure(s):
            succ.append([])
        else:
            succ.append(nx)

    lin = [set() for _ in range(n + 1)]
    lin[n] = set(ALL_REGS)  # conservative fall-through off end
    ud = []
    for k, v, s in items:
        if k == 'pure':
            ud.append(pure_uses_defs(s))
        elif k == 'goto':
            u = set(int(x) for x in GPR_RE.findall(v[0])) if v[0] is not None else set()
            ud.append((u, set()))
        elif k == 'wrch_pure':
            ud.append(({v[2]}, set()))
        elif k == 'wrch_tagupd':
            ud.append(({v[1]}, set()))
        elif k == 'rdch_pure':
            ud.append((set(), {v[1]}))
        elif k == 'int_ctrl':
            ud.append((set(), set()))
        else:
            ud.append(None)

    def impure_transfer(s, lo):
        st = s.strip()
        if clean_ret and is_spu_ret_stmt(st):
            return set(ret_live)
        if 'spu_stop(ctx)' in st or 'spu_halt(' in st:
            return set(ALWAYS_KEEP_XFER)
        if st == 'spu_arch_fence();':
            return set(lo)
        if st.startswith('lodx_v231_apply('):
            return set(lo) | set(int(x) for x in GPR_RE.findall(st))
        if st.startswith('lodx233_test('):
            return set(lo) | {1, 82, 87}
        wm = WRCH_ANY_RE.match(st)
        if wm:
            return set(lo) | {int(wm.group(1))}
        rm = RDCH_ANY_RE.match(st)
        if rm:
            return set(lo) - {int(rm.group(1))}
        cm = DIRECT_CALL_RE.search(st)
        if cm:
            callee = cm.group(1)
            callee_in = set(ext_live_in.get(callee, ALL_REGS))
            if is_jobmod and true_in is not None and 'ctx->gpr[0] = spu_link(' in st:
                # Standard brsl $r0 call in a jobmod_* C++ module: callee can only read regs
                # it actually reads (true_in[callee]) plus ABI regs r0..r10 and r80..r127
                # (never artificial r11..r79 from an internal SPU_IBF_SITE like memcpy 7ED8!).
                callee_in &= (set(true_in.get(callee, ())) | set(range(0, 11)) | set(range(80, 128)))
            lm = LINK_ASSIGN_RE.search(st)
            if lm:
                callee_in.discard(int(lm.group(1)))
            return (set(lo) | callee_in | ALWAYS_KEEP_XFER)
        if 'spu_drain_call(' in st:
            u_bt = set(int(x) for x in GPR_RE.findall(st))
            lm = LINK_ASSIGN_RE.search(st)
            if lm:
                u_bt.discard(int(lm.group(1)))
            if is_jobmod and 'SPU_IBF_CALL' in st:
                return (set(lo) | u_bt | set(range(0, 11)) | set(range(80, 128)))
            return (set(lo) | u_bt | ALWAYS_KEEP_XFER)
        return set(ALL_REGS)

    changed = True
    while changed:
        changed = False
        for i in range(n - 1, -1, -1):
            k, v, s = items[i]
            lo = set()
            for j in succ[i]:
                lo |= lin[j]
            if k == 'pure':
                u, d = ud[i]
                new = u | (lo - d)
            elif k == 'rdch_pure':
                new = lo - {v[1]}
            elif k in ('label', 'goto', 'wrch_pure', 'wrch_tagupd', 'int_ctrl'):
                u = ud[i][0] if ud[i] else set()
                new = u | lo
            elif k == 'xfer_uncond':
                tgt = v[2]
                new = set(ext_live_in[tgt]) | ALWAYS_KEEP_XFER
            elif k == 'xfer_cond':
                cond = v[1]
                tgt = v[4]
                cu = set(int(x) for x in GPR_RE.findall(cond))
                new = cu | lo | set(ext_live_in[tgt]) | ALWAYS_KEEP_XFER
            elif k == 'if_impure':
                ind, cond, body = v
                cu = set(int(x) for x in GPR_RE.findall(cond))
                bt = impure_transfer(body, set() if NORET_RE.search(body) else lo)
                new = cu | lo | bt
            else:
                new = impure_transfer(s, lo)
            if new != lin[i]:
                lin[i] = new
                changed = True

    if collect_after_calls is not None:
        for i, (k, v, s) in enumerate(items):
            if (k == 'impure' or k == 'if_impure') and 'spu_drain_call(' in s:
                cm = DIRECT_CALL_RE.search(s)
                if cm:
                    callee = cm.group(1)
                    ac = collect_after_calls[callee]
                    for j in succ[i]:
                        ac |= lin[j]
    return frozenset(lin[0])


def compute_solo_direct_after_calls(raw_body, ext_live_in, collect_after_calls):
    """Collect registers live after any direct spu_drain_call(...) in a solo function."""
    for idx, ln in enumerate(raw_body):
        if 'spu_drain_call(' not in ln:
            continue
        cm = DIRECT_CALL_RE.search(ln)
        if not cm:
            continue
        callee = cm.group(1)
        ac = collect_after_calls[callee]
        if idx + 1 < len(raw_body):
            for m in re.finditer(r'\br(\d+)\s*=\s*ctx->gpr\[\1\]', raw_body[idx + 1]):
                ac.add(int(m.group(1)))
        for tail in raw_body[idx + 1:]:
            for xm in re.finditer(r'SPU_(?:FAST_)?XFER\(ctx,\s*(\w+)\)', tail):
                tgt = xm.group(1)
                if tgt in ext_live_in:
                    ac |= set(ext_live_in[tgt])
                else:
                    ac |= set(ALL_REGS)


def compute_true_reads_in(funcs, eligible_items):
    """Exact backward dataflow of registers ACTUALLY READ by real SPU instructions (not
    artificial ALL_128 from unknown barriers), used ONLY to discover which volatile regs
    r4..r79 any caller actually reads after a direct brsl call."""
    true_in = {fn['name']: frozenset() for fn in funcs}
    # For solo functions, seed with their real entry reads (regs read before written, excluding spills)
    for fn in funcs:
        if fn['name'] in eligible_items:
            continue
        u, d = set(), set()
        for l in fn['body']:
            st = l.strip()
            if st.startswith('u128 ') or st.startswith('uint8_t*') or SPILL_ONLY_RE.match(l) or RELOAD_ONLY_RE.match(l):
                continue
            for m in REG_LOCAL_RE.finditer(l):
                r = int(m.group(1))
                if r not in d:
                    u.add(r)
            for m in GPR_RE.finditer(l):
                r = int(m.group(1))
                if r not in d:
                    u.add(r)
            am = re.match(r'^\s*r(\d+)\s*=(?!=)', l)
            if am:
                d.add(int(am.group(1)))
        true_in[fn['name']] = frozenset(u)

    rev_adj = defaultdict(set)
    for name, items in eligible_items.items():
        for k, v, s in items:
            if k == 'xfer_uncond':
                rev_adj[v[2]].add(name)
            elif k == 'xfer_cond':
                rev_adj[v[4]].add(name)
            elif k in ('impure', 'if_impure'):
                cm = DIRECT_CALL_RE.search(s)
                if cm:
                    rev_adj[cm.group(1)].add(name)

    def one_fn(items, collect_ac=None):
        n = len(items)
        labels = {v: i for i, (k, v, _) in enumerate(items) if k == 'label'}
        succ = []
        for i, (k, v, s) in enumerate(items):
            nx = [i + 1] if i + 1 <= n else []
            if k == 'goto':
                succ.append(([i + 1] if v[0] is not None else []) + [labels[v[1]]])
            elif k == 'xfer_uncond' or (k == 'impure' and is_noret_impure(s)):
                succ.append([])
            else:
                succ.append(nx)
        lin = [set() for _ in range(n + 1)]
        changed = True
        while changed:
            changed = False
            for i in range(n - 1, -1, -1):
                k, v, s = items[i]
                lo = set()
                for j in succ[i]:
                    lo |= lin[j]
                if k == 'pure':
                    u, d = pure_uses_defs(s)
                    new = u | (lo - d)
                elif k == 'goto':
                    u = set(int(x) for x in GPR_RE.findall(v[0])) if v[0] is not None else set()
                    new = u | lo
                elif k == 'wrch_pure':
                    new = {v[2]} | lo
                elif k == 'wrch_tagupd':
                    new = {v[1]} | lo
                elif k == 'rdch_pure':
                    new = lo - {v[1]}
                elif k == 'int_ctrl':
                    new = lo
                elif k == 'xfer_uncond':
                    new = set(true_in.get(v[2], ()))
                elif k == 'xfer_cond':
                    cu = set(int(x) for x in GPR_RE.findall(v[1]))
                    new = cu | lo | set(true_in.get(v[4], ()))
                elif k == 'if_impure':
                    cu = set(int(x) for x in GPR_RE.findall(v[1]))
                    body = v[2]
                    cm = DIRECT_CALL_RE.search(body)
                    bu = set(true_in.get(cm.group(1), ())) if cm else set(int(x) for x in GPR_RE.findall(body))
                    new = cu | lo | bu
                elif k == 'impure':
                    cm = DIRECT_CALL_RE.search(s)
                    if cm:
                        bu = set(true_in.get(cm.group(1), ()))
                        lm = LINK_ASSIGN_RE.search(s)
                        if lm:
                            bu.discard(int(lm.group(1)))
                        new = lo | bu
                    elif RDCH_ANY_RE.match(s.strip()):
                        rm = RDCH_ANY_RE.match(s.strip())
                        new = lo - {int(rm.group(1))}
                    else:
                        new = lo | set(int(x) for x in GPR_RE.findall(s))
                else:
                    new = lo
                if new != lin[i]:
                    lin[i] = new
                    changed = True
        if collect_ac is not None:
            for i, (k, v, s) in enumerate(items):
                if k in ('impure', 'if_impure') and 'spu_drain_call(' in s:
                    cm = DIRECT_CALL_RE.search(s)
                    if cm:
                        ac = collect_ac[cm.group(1)]
                        for j in succ[i]:
                            ac |= lin[j]
        return frozenset(lin[0])

    work = list(eligible_items.keys())
    in_work = set(work)
    while work:
        name = work.pop()
        in_work.discard(name)
        ni = one_fn(eligible_items[name])
        if ni != true_in[name]:
            true_in[name] = ni
            for pred in rev_adj[name]:
                if pred in eligible_items and pred not in in_work:
                    work.append(pred)
                    in_work.add(pred)

    after_calls = defaultdict(set)
    for name, items in eligible_items.items():
        one_fn(items, collect_ac=after_calls)
    for fn in funcs:
        if fn['name'] not in eligible_items:
            compute_solo_direct_after_calls(fn['body'], true_in, after_calls)
    return after_calls, true_in


def compute_interproc_live_in(funcs, eligible_items, enable_ret_liveness=False):
    """Exact fixed-point backward liveness across all direct SPU_XFERs + per-component
    exact SPU_RET liveness derived from TRUE_READS after every direct call site."""
    clean_ret_map = {name: is_clean_abi_ret_func(items) for name, items in eligible_items.items()}
    elig_set = set(eligible_items.keys())

    uadj = defaultdict(set)
    addr_taken_pcs = set()
    for fn in funcs:
        btxt = '\n'.join(fn['body'])
        for m in re.finditer(r'spu_ila\((0x[0-9A-Fa-f]+|\d+)\)', btxt):
            addr_taken_pcs.add(int(m.group(1), 0) & 0x3FFFF)
        for xm in re.finditer(r'SPU_(?:FAST_)?XFER\(ctx,\s*(\w+)\)', btxt):
            t = xm.group(1)
            uadj[fn['name']].add(t)
            uadj[t].add(fn['name'])

    comp_of = {}
    comp_members = {}
    cid = 0
    for fn in funcs:
        u = fn['name']
        if u in comp_of:
            continue
        comp = []
        stk = [u]
        comp_of[u] = cid
        while stk:
            x = stk.pop()
            comp.append(x)
            for y in uadj[x]:
                if y not in comp_of:
                    comp_of[y] = cid
                    stk.append(y)
        comp_members[cid] = comp
        cid += 1

    ABI_BASE_RET = frozenset((0, 1, 2, 3)) | frozenset(range(80, 128))
    fn_pc = {fn['name']: (fn['pc'] & 0x3FFFF) for fn in funcs}
    # Compute exact switch-table SPU_IBF_SITE liveness for pure switch dispatchers in jobmod_*
    # (functions with SPU_IBF_SITE and NO int_enable / SPU_IBF_CALL / SPU_RET_REG / spu_stop / spu_rdch).
    # Their indirect jump targets are orphan / address-taken entries in this module, so their live-in
    # set is (own reads) | (direct XFER targets' live-in) | ABI_BASE_RET | (union of TRUE_READS_IN
    # of all orphan / address-taken functions in this module).
    xfer_targets_all = set()
    direct_call_targets_all = set()
    for fn in funcs:
        bt = '\n'.join(fn['body'])
        for xm in re.finditer(r'SPU_(?:FAST_)?XFER\(ctx,\s*(\w+)\)', bt):
            xfer_targets_all.add(xm.group(1))
        for cm in DIRECT_CALL_RE.finditer(bt):
            direct_call_targets_all.add(cm.group(1))

    true_after_calls, true_in = compute_true_reads_in(funcs, eligible_items) if enable_ret_liveness else ({}, {})

    # Identify pure switch-table SPU_IBF_SITE solo functions AND constant-target SPU_IBF_SITE
    # interrupt-bracket stubs (e.g. `r2 = spu_ila(0x5010); ctx->int_enable = 0; SPU_IBF_SITE(ctx, 2, ...)`).
    pc_to_fn = {(fn['pc'] & 0x3FFFF): fn['name'] for fn in funcs if fn['pc'] >= 0}
    const_ibf_targets = set()
    switch_solo_info = {}  # fn_name -> (own_reads, [direct_xfer_targets], is_const_only, own_kills)
    if enable_ret_liveness:
        for fn in funcs:
            nm = fn['name']
            if nm in eligible_items:
                continue
            bt = '\n'.join(fn['body'])
            if ('SPU_IBF_SITE(' in bt
                    and 'SPU_IBF_CALL' not in bt
                    and 'SPU_RET_REG' not in bt
                    and 'spu_stop' not in bt
                    and 'spu_drain_call' not in bt):
                own_reads = set(true_in.get(nm, ()))
                txs = list(set(re.findall(r'SPU_(?:FAST_)?XFER\(ctx,\s*(\w+)\)', bt)))
                # Check if SPU_IBF_SITE jumps through a register assigned a constant spu_ila(0xXXXX) in this block
                im = re.search(r'SPU_IBF_SITE\(ctx,\s*(\d+),', bt)
                const_tgt = None
                if im and bt.count('SPU_IBF_SITE(') == 1 and 'goto ' not in bt.replace('goto spu_ibf_top;', ''):
                    ireg = im.group(1)
                    pre = bt[:im.start()]
                    asgs = re.findall(r'^\s*r' + ireg + r'\s*=\s*(.+?);\s*$', pre, re.M)
                    if asgs:
                        cm = re.match(r'^spu_ila\((0x[0-9A-Fa-f]+|\d+)\)$', asgs[-1].strip())
                        if cm:
                            tpc = int(cm.group(1), 0) & 0x3FFFF
                            if tpc in pc_to_fn:
                                const_tgt = pc_to_fn[tpc]
                if const_tgt is not None:
                    const_ibf_targets.add(const_tgt)
                    kills = set()
                    for l in fn['body']:
                        st = l.strip()
                        if st.startswith('u128 ') or st.startswith('if ('):
                            continue
                        km = re.match(r'^r(\d+)\s*=(?!=)', st)
                        if km:
                            kills.add(int(km.group(1)))
                        rm = RDCH_ANY_RE.match(st)
                        if rm:
                            kills.add(int(rm.group(1)))
                    txs.append(const_tgt)
                    switch_solo_info[nm] = (frozenset(own_reads), txs, True, frozenset(kills))
                elif 'ctx->int_enable' not in bt and 'spu_rdch' not in bt:
                    switch_solo_info[nm] = (frozenset(own_reads), txs, False, frozenset())
            elif ('SPU_IBF_RETSELF(' in bt
                    and 'SPU_IBF_SITE(' not in bt
                    and 'SPU_IBF_CALL' not in bt
                    and 'SPU_RET_REG' not in bt
                    and 'spu_stop' not in bt
                    and 'spu_drain_call' not in bt):
                own_reads = set(true_in.get(nm, ())) | set(ABI_BASE_RET)
                txs = list(set(re.findall(r'SPU_(?:FAST_)?XFER\(ctx,\s*(\w+)\)', bt)))
                switch_solo_info[nm] = (frozenset(own_reads), txs, True, frozenset())

    # Also exclude JobApi / interrupt-bracket solo functions (int_enable = 0|1 / SPU_IBF_CALL) from switch targets
    ibf_stub_fns = set(const_ibf_targets)
    for fn in funcs:
        bt = '\n'.join(fn['body'])
        if 'ctx->int_enable' in bt or 'SPU_IBF_CALL' in bt:
            ibf_stub_fns.add(fn['name'])

    switch_ibf_live_base = set(ABI_BASE_RET)
    if enable_ret_liveness:
        for fn in funcs:
            nm = fn['name']
            if nm in ibf_stub_fns:
                continue
            is_orphan = (nm not in xfer_targets_all) and (nm not in direct_call_targets_all)
            if is_orphan:
                switch_ibf_live_base |= set(true_in.get(nm, ()))
    switch_ibf_live_base = frozenset(switch_ibf_live_base)

    comp_ret_live = {}
    comp_exact_ret = {}
    for c, members in comp_members.items():
        any_addr_taken = any(fn_pc.get(m, -1) in addr_taken_pcs for m in members)
        all_elig_or_sw = all((m in elig_set or m in switch_solo_info) for m in members)
        if enable_ret_liveness and all_elig_or_sw:
            # Even if a block's PC was taken via spu_ila for a constant interrupt-bracket stub (like 5010/5028),
            # clean SPU_RET in a jobmod_* component still follows C++ ABI + direct callers!
            rl = set(ABI_BASE_RET)
            for m in members:
                rl |= true_after_calls.get(m, set())
            comp_exact_ret[c] = True
            comp_ret_live[c] = frozenset(rl)
        else:
            comp_exact_ret[c] = False
            comp_ret_live[c] = ALL_REGS

    ext_live_in = {}
    for fn in funcs:
        nm = fn['name']
        if nm in eligible_items:
            ext_live_in[nm] = frozenset()
        elif nm in switch_solo_info:
            own_r, _, is_const, _ = switch_solo_info[nm]
            ext_live_in[nm] = own_r if is_const else (own_r | switch_ibf_live_base)
        else:
            ext_live_in[nm] = ALL_REGS

    rev_adj = defaultdict(set)
    for name, items in eligible_items.items():
        for k, v, s in items:
            if k == 'xfer_uncond':
                rev_adj[v[2]].add(name)
            elif k == 'xfer_cond':
                rev_adj[v[4]].add(name)
            elif k in ('impure', 'if_impure'):
                cm = DIRECT_CALL_RE.search(s)
                if cm:
                    rev_adj[cm.group(1)].add(name)
    for nm, (_, txs, _, _) in switch_solo_info.items():
        for t in txs:
            rev_adj[t].add(nm)

    work = list(eligible_items.keys()) + list(switch_solo_info.keys())
    in_work = set(work)
    while work:
        name = work.pop()
        in_work.discard(name)
        if name in switch_solo_info:
            own_r, txs, is_const, kills = switch_solo_info[name]
            ni = set() if is_const else set(switch_ibf_live_base)
            for t in txs:
                ni |= set(ext_live_in.get(t, ALL_REGS))
            if is_const:
                ni -= set(kills)
            ni |= set(own_r) | ALWAYS_KEEP_XFER
            new_in = frozenset(ni)
        else:
            c = comp_of[name]
            new_in = compute_func_live_in(
                eligible_items[name], ext_live_in,
                ret_live=comp_ret_live[c],
                clean_ret=(comp_exact_ret[c] and clean_ret_map[name]),
                true_in=true_in, is_jobmod=enable_ret_liveness,
            )
        if new_in != ext_live_in[name]:
            ext_live_in[name] = new_in
            for pred in rev_adj[name]:
                if (pred in eligible_items or pred in switch_solo_info) and pred not in in_work:
                    work.append(pred)
                    in_work.add(pred)

    fn_ret_live = {fn['name']: comp_ret_live[comp_of[fn['name']]] for fn in funcs}
    fn_clean_ret = {name: (comp_exact_ret[comp_of[name]] and clean_ret_map[name]) for name in eligible_items}
    return ext_live_in, fn_ret_live, fn_clean_ret


def partition_superblocks(funcs, eligible_items, max_sb=48, max_scc=64):
    """Partition eligible functions into SCC-preserving superblocks of size >= 2."""
    elig_set = set(eligible_items.keys())
    fn_order = {fn['name']: idx for idx, fn in enumerate(funcs)}
    fn_prefix = {fn['name']: fn['prefix'] for fn in funcs}

    adj = defaultdict(set)
    uadj = defaultdict(set)
    for name, items in eligible_items.items():
        p = fn_prefix[name]
        for k, v, _ in items:
            tgt = v[2] if k == 'xfer_uncond' else (v[4] if k == 'xfer_cond' else None)
            if tgt and tgt in elig_set and fn_prefix[tgt] == p:
                adj[name].add(tgt)
                uadj[name].add(tgt)
                uadj[tgt].add(name)

    # Weakly connected components
    visited = set()
    wccs = []
    for fn in funcs:
        u = fn['name']
        if u not in elig_set or u in visited:
            continue
        comp = []
        stk = [u]
        visited.add(u)
        while stk:
            x = stk.pop()
            comp.append(x)
            for y in uadj[x]:
                if y not in visited:
                    visited.add(y)
                    stk.append(y)
        comp.sort(key=lambda x: fn_order[x])
        wccs.append(comp)

    superblocks = []  # list of lists of fn names (each len >= 2)
    for comp in wccs:
        if len(comp) < 2:
            continue
        if len(comp) <= max_sb:
            superblocks.append(comp)
            continue

        # Tarjan SCC on this large WCC
        idx_map = {}
        low = {}
        onstk = set()
        stk = []
        cur = [0]
        sccs = []
        comp_set = set(comp)

        def strong(v):
            idx_map[v] = low[v] = cur[0]
            cur[0] += 1
            stk.append(v)
            onstk.add(v)
            for w in sorted(adj[v], key=lambda x: fn_order[x]):
                if w not in comp_set:
                    continue
                if w not in idx_map:
                    strong(w)
                    low[v] = min(low[v], low[w])
                elif w in onstk:
                    low[v] = min(low[v], idx_map[w])
            if low[v] == idx_map[v]:
                c = []
                while True:
                    w = stk.pop()
                    onstk.remove(w)
                    c.append(w)
                    if w == v:
                        break
                c.sort(key=lambda x: fn_order[x])
                sccs.append(c)

        for u in comp:
            if u not in idx_map:
                strong(u)
        # Tarjan produces reverse topological order -> reverse to get entry-first order
        sccs.reverse()

        # Greedily pack adjacent SCCs into chunks <= max_sb (keep any SCC <= max_scc intact!)
        cur_chunk = []
        for sc in sccs:
            if len(sc) > max_scc:
                # Very huge SCC (rare/none > 59): flush current and keep huge SCC solo-split
                if len(cur_chunk) >= 2:
                    superblocks.append(cur_chunk)
                cur_chunk = []
                continue
            if cur_chunk and len(cur_chunk) + len(sc) > max_sb:
                if len(cur_chunk) >= 2:
                    superblocks.append(cur_chunk)
                cur_chunk = list(sc)
            else:
                cur_chunk.extend(sc)
        if len(cur_chunk) >= 2:
            superblocks.append(cur_chunk)

    # Sort each superblock by PC / original order so forward edges naturally go j > i
    for sb in superblocks:
        sb.sort(key=lambda x: fn_order[x])
    return superblocks


def inline_tiny_xfers(name, items, eligible_items, fn_clean_ret, max_tiny=8, max_depth=3):
    """Inline tiny straight-line SPU_XFER targets (<= max_tiny items, no labels/gotos/calls)
    directly into `items` while keeping the function's original symbol name (100% PGO match!).
    If expansion reaches an XFER back to `name` (self), emits a self-loop transfer!"""
    def is_tiny(tgt):
        if tgt == name or tgt not in eligible_items or tgt in (
                'jobmod_50f371dc382d_e3D90_rc_spu_func_00004D60',
                'jobmod_e8de8458194f_eDF40_rc_spu_func_0000B2C8',
                'jobmod_e8de8458194f_eDF40_rc_spu_func_00008140',
                'jobmod_e8de8458194f_eDF40_rc_spu_func_00007298',
                'jobmod_e8de8458194f_eDF40_rc_spu_func_00007020',
                'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_0000C7A0',
                'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_00007CC0',
                'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_00006598',
                'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_0000D170',
                'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_00007F18',
                'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_0000D068',
                'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_00005948',
                'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_00005DE8',
                'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_00009978',
                'jobmod_54e4b59fdaf0_e2128_rc_spu_func_00004E50',
                'jobmod_54e4b59fdaf0_e2128_rc_spu_func_000050E8',
                'jobmod_54e4b59fdaf0_e2128_rc_spu_func_00005040',
                'jobmod_54e4b59fdaf0_e2128_rc_spu_func_000052A8',
                'jobmod_c4539324c102_eBAC8_rc_spu_func_0000F650',
                'jobmod_c4539324c102_eBAC8_rc_spu_func_0000F570',
                'jobmod_c4539324c102_eBAC8_rc_spu_func_0000EDA0'):
            return False
        titems = eligible_items[tgt]
        if len(titems) == 0 or len(titems) > max_tiny:
            return False
        for idx_t, (k, v, s) in enumerate(titems):
            if k in ('pure', 'wrch_pure', 'wrch_tagupd', 'rdch_pure'):
                continue
            if k == 'int_ctrl':
                if v[1] == 0:
                    continue
                if idx_t == len(titems) - 2 and titems[idx_t + 1][0] == 'xfer_uncond':
                    continue
                return False
            if k in ('xfer_uncond', 'xfer_cond'):
                continue
            if k == 'impure' and fn_clean_ret.get(tgt) and is_spu_ret_stmt(s):
                continue
            return False
        return True

    lbl_ctr = [0]

    def expand(cur_items, depth, visited):
        if depth >= max_depth:
            return list(cur_items)
        out = []
        for idx_c, (k, v, s) in enumerate(cur_items):
            if k == 'xfer_uncond':
                pc_str, macro, tgt = v
                prev_is_ien1 = (idx_c > 0 and cur_items[idx_c - 1][0] == 'int_ctrl' and cur_items[idx_c - 1][1][1] == 1)
                if not prev_is_ien1 and tgt not in visited and is_tiny(tgt):
                    sub = expand(eligible_items[tgt], depth + 1, visited | {tgt})
                    out.extend(sub)
                    continue
                out.append((k, v, s))
            elif k == 'xfer_cond':
                ind, cond, pc_str, macro, tgt = v
                if tgt not in visited and is_tiny(tgt) and len(eligible_items[tgt]) <= 7:
                    lbl_ctr[0] += 1
                    skip_lbl = 'loc_inl_skip_%d' % lbl_ctr[0]
                    sub = expand(eligible_items[tgt], depth + 1, visited | {tgt})
                    neg_cond = '!(%s)' % cond
                    out.append(('goto', (neg_cond, skip_lbl), '%sif (%s) goto %s;' % (ind, neg_cond, skip_lbl)))
                    out.extend(sub)
                    out.append(('label', skip_lbl, '%s:' % skip_lbl))
                    continue
                out.append((k, v, s))
            else:
                out.append((k, v, s))
        return out

    expanded = expand(items, 0, {name})
    # Check if expansion produced any self-XFER back to `name`
    has_self = any(
        (k == 'xfer_uncond' and v[2] == name) or (k == 'xfer_cond' and v[4] == name)
        for k, v, _ in expanded
    )
    return expanded, has_self


def emit_unified_regcache(blocks, block_items_list, block_pcs, ext_live_in, sb_fn_name, stats,
                          fn_ret_live=None, clean_ret_flags=None, pure_leaves=None, leaf_body_mode=False):
    """Emit either a single optimized function (len(blocks) == 1) or a merged superblock
    core function + entry thunks (len(blocks) >= 2) with exact forward may-dirty and
    exact backward local liveness."""
    is_sb = len(blocks) >= 2
    block_idx = {name: i for i, name in enumerate(blocks)}

    # Build unified flat statement list across all blocks in the region.
    # Each entry: (kind, payload, raw_s, owner_bi)
    # Kinds: 'bhead', 'label', 'goto', 'int_fwd', 'int_back', 'ext_xfer', 'wrch_pure', 'pure', 'if_impure', 'impure'
    flat = []
    bhead_idx = {}
    local_label_idx = {}

    # Check if single-function mode has self-XFERs (created by tiny-XFER tail-inlining!)
    has_self_loop = (not is_sb) and any(
        (k == 'xfer_uncond' and v[2] == blocks[0]) or (k == 'xfer_cond' and v[4] == blocks[0])
        for k, v, _ in block_items_list[0]
    )

    for bi, (bname, items) in enumerate(zip(blocks, block_items_list)):
        bhead_idx[bi] = len(flat)
        if is_sb or has_self_loop:
            flat.append(('bhead', bi, '', bi))
        for k, v, s in items:
            if k == 'label':
                new_lbl = ('sb_l%d_%s' % (bi, v)) if is_sb else v
                local_label_idx[(bi, v)] = len(flat)
                flat.append(('label', new_lbl, s, bi))
            elif k == 'goto':
                cond, tgt = v
                new_lbl = ('sb_l%d_%s' % (bi, tgt)) if is_sb else tgt
                flat.append(('goto', (cond, (bi, tgt), new_lbl), s, bi))
            elif k == 'xfer_uncond':
                pc_str, macro, tgt = v
                if (is_sb or has_self_loop) and tgt in block_idx:
                    tj = block_idx[tgt]
                    if is_sb and tj > bi:
                        flat.append(('int_fwd', (None, tj, macro), s, bi))
                        stats['xfer_fwd_merged'] += 1
                    else:
                        flat.append(('int_back', (None, tj, pc_str, tgt, macro), s, bi))
                        stats['xfer_back_merged'] += 1
                else:
                    flat.append(('ext_xfer', (None, pc_str, macro, tgt), s, bi))
            elif k == 'xfer_cond':
                ind, cond, pc_str, macro, tgt = v
                if (is_sb or has_self_loop) and tgt in block_idx:
                    tj = block_idx[tgt]
                    if is_sb and tj > bi:
                        flat.append(('int_fwd', ((ind, cond), tj, macro), s, bi))
                        stats['xfer_fwd_merged'] += 1
                    else:
                        flat.append(('int_back', ((ind, cond), tj, pc_str, tgt, macro), s, bi))
                        stats['xfer_back_merged'] += 1
                else:
                    flat.append(('ext_xfer', ((ind, cond), pc_str, macro, tgt), s, bi))
            else:
                flat.append((k, v, s, bi))
        # Mark end-of-block sentinel if a block could fall off its end
        flat.append(('bend', bi, '', bi))

    n = len(flat)
    used = set()
    written = set()
    for k, v, s, _ in flat:
        if k == 'pure':
            used.update(int(x) for x in GPR_RE.findall(s))
            written.update(int(x) for x in ASSIGN_GPR_RE.findall(s))
        elif k == 'wrch_pure':
            used.add(v[2])
        elif k == 'wrch_tagupd':
            used.add(v[1])
        elif k == 'rdch_pure':
            used.add(v[1])
            written.add(v[1])
        elif k == 'goto' and v[0] is not None:
            used.update(int(x) for x in GPR_RE.findall(v[0]))
        elif k in ('int_fwd', 'int_back', 'ext_xfer') and v[0] is not None:
            used.update(int(x) for x in GPR_RE.findall(v[0][1]))
        elif k == 'if_impure':
            used.update(int(x) for x in GPR_RE.findall(v[1]))

    # Build CFG successors over flat[]
    succ = []
    for i, (k, v, s, bi) in enumerate(flat):
        nx = [i + 1] if i + 1 < n else []
        if k == 'bend':
            succ.append([])
        elif k == 'goto':
            cond, lkey, _ = v
            succ.append(([i + 1] if cond is not None else []) + [local_label_idx[lkey]])
        elif k == 'int_fwd':
            cinfo, tj, _ = v
            succ.append(([i + 1] if cinfo is not None else []) + [bhead_idx[tj]])
        elif k == 'int_back':
            cinfo, tj, _, _, _ = v
            succ.append(([i + 1] if cinfo is not None else []) + [bhead_idx[tj]])
        elif k == 'ext_xfer':
            cinfo, _, _, _ = v
            succ.append([i + 1] if cinfo is not None else [])
        elif k == 'impure' and is_noret_impure(s):
            succ.append([])
        else:
            succ.append(nx)

    # ---- Forward may-dirty + Backward local liveness + Iterative Dead-Store Elimination ----
    def match_pure_leaf_call(s):
        """Return (callee, leaf_reads, leaf_writes, ret_reg) if s is a direct call whose
        link register matches a registered pure leaf's ret_reg, else None."""
        if not pure_leaves:
            return None
        cm = DIRECT_CALL_RE.search(s)
        if not cm or cm.group(1) not in pure_leaves:
            return None
        callee = cm.group(1)
        l_reads, l_writes, l_ret_reg = pure_leaves[callee]
        lm = LINK_ASSIGN_RE.search(s)
        link_reg = int(lm.group(1)) if lm else 0
        if link_reg != l_ret_reg:
            return None
        return (callee, l_reads, l_writes, l_ret_reg)

    def run_dataflow():
        # Every block entry bhead_idx[bi] can be entered externally with din = empty!
        din = [None] * n
        work = []
        for bi in range(len(blocks)):
            ei = bhead_idx[bi]
            din[ei] = frozenset()
            work.append(ei)

        while work:
            i = work.pop()
            k, v, s, _ = flat[i]
            d = din[i]
            if k == 'pure':
                out_d = d | frozenset(int(x) for x in ASSIGN_GPR_RE.findall(s))
            elif k == 'rdch_pure':
                out_d = d | frozenset((v[1],))
            elif k == 'impure':
                if 'lodx233_test(' in s:
                    # lodx233_test only reads {r1, r82, r87} and modifies NO GPRs (only LS if active)
                    out_d = d
                else:
                    pl = match_pure_leaf_call(s)
                    if pl is not None:
                        _, l_reads, l_writes, _ = pl
                        spilled_in = d & l_reads
                        out_d = (d - spilled_in) - l_writes
                    else:
                        out_d = frozenset()
            else:
                out_d = d
            for j in succ[i]:
                if din[j] is None:
                    din[j] = out_d
                    work.append(j)
                elif not (out_d <= din[j]):
                    din[j] = din[j] | out_d
                    work.append(j)

        def _spill_set(i, count_stats):
            if din[i] is None:
                return set()
            k, v, s, bi = flat[i]
            d = set(din[i])
            if k == 'ext_xfer':
                tgt = v[3]
                return d & (set(ext_live_in[tgt]) | ALWAYS_KEEP_XFER)
            is_clean = bool(clean_ret_flags and clean_ret_flags[bi])
            rl = fn_ret_live[blocks[bi]] if fn_ret_live else ALL_REGS
            if is_clean and k == 'impure' and is_spu_ret_stmt(s):
                kept = d & set(rl)
                if count_stats:
                    stats['ret_spills_elided'] += max(0, len(d) - len(kept))
                    stats['ret_spills_kept'] += len(kept)
                return kept
            if is_clean and k == 'if_impure' and is_spu_ret_stmt(v[2]):
                kept = d & set(rl)
                if count_stats:
                    stats['ret_spills_elided'] += max(0, len(d) - len(kept))
                    stats['ret_spills_kept'] += len(kept)
                return kept
            if k == 'impure':
                if 'lodx233_test(' in s:
                    return d & {1, 82, 87}
                pl = match_pure_leaf_call(s)
                if pl is not None:
                    _, l_reads, _, _ = pl
                    return d & set(l_reads)
            return d

        # Every spill at ext_xfer, int_back (cold bailout), impure, if_impure, bend READS its spilled locals!
        ud = []
        for i, (k, v, s, _) in enumerate(flat):
            if k == 'pure':
                ud.append(pure_uses_defs(s))
            elif k == 'wrch_pure':
                ud.append(({v[2]}, set()))
            elif k == 'wrch_tagupd':
                ud.append(({v[1]}, set()))
            elif k == 'rdch_pure':
                ud.append((set(), {v[1]}))
            elif k in ('int_ctrl', 'nop'):
                ud.append((set(), set()))
            elif k == 'goto':
                u = set(int(x) for x in GPR_RE.findall(v[0])) if v[0] is not None else set()
                ud.append((u, set()))
            elif k in ('int_fwd', 'int_back', 'ext_xfer'):
                u = set(int(x) for x in GPR_RE.findall(v[0][1])) if v[0] is not None else set()
                ud.append((u, set()))
            elif k == 'if_impure':
                ud.append((set(int(x) for x in GPR_RE.findall(v[1])), set()))
            else:
                ud.append((set(), set()))

        lin = [set() for _ in range(n)]
        changed = True
        while changed:
            changed = False
            for i in range(n - 1, -1, -1):
                k, v, s, _ = flat[i]
                lo = set()
                for j in succ[i]:
                    lo |= lin[j]
                if k == 'pure':
                    u, d = ud[i]
                    new = u | (lo - d)
                elif k == 'rdch_pure':
                    new = lo - {v[1]}
                elif k == 'wrch_tagupd':
                    new = {v[1]} | lo | (set(din[i]) if din[i] is not None else set())
                elif k == 'int_ctrl':
                    if v[1] == 1 and i + 1 < n and flat[i + 1][0] == 'int_fwd':
                        tj = flat[i + 1][1][1]
                        tgt = blocks[tj]
                        bail_sp = (set(din[i]) & (set(ext_live_in[tgt]) | ALWAYS_KEEP_XFER)) if din[i] is not None else set()
                        new = lo | bail_sp
                    else:
                        new = lo
                elif k in ('bhead', 'label', 'goto', 'wrch_pure', 'int_fwd', 'nop'):
                    new = ud[i][0] | lo
                elif k == 'int_back':
                    tgt = v[3]
                    bail_sp = (set(din[i]) & (set(ext_live_in[tgt]) | ALWAYS_KEEP_XFER)) if din[i] is not None else set()
                    new = ud[i][0] | lo | bail_sp
                elif k == 'ext_xfer':
                    new = ud[i][0] | lo | _spill_set(i, False)
                elif k == 'if_impure':
                    new = ud[i][0] | lo | _spill_set(i, False)
                elif k == 'impure':
                    if 'lodx233_test(' in s:
                        new = _spill_set(i, False) | lo
                    else:
                        pl = match_pure_leaf_call(s)
                        if pl is not None:
                            _, _, l_writes, _ = pl
                            new = _spill_set(i, False) | (lo - set(l_writes))
                        else:
                            new = _spill_set(i, False)
                elif k == 'bend':
                    new = _spill_set(i, False)
                else:
                    new = lo
                if new != lin[i]:
                    lin[i] = new
                    changed = True
        return din, lin, ud, _spill_set

    # Iterative exact dead-store elimination (up to 8 passes for cascading dead temps)
    for _dse_pass in range(8):
        din, lin, ud, _spill_set = run_dataflow()
        dropped = 0
        for i, (k, v, s, bi) in enumerate(flat):
            if k != 'pure' or din[i] is None:
                continue
            dreg = is_dse_safe_pure_stmt(s)
            if dreg is None:
                continue
            lo = set()
            for j in succ[i]:
                lo |= lin[j]
            if dreg not in lo:
                flat[i] = ('nop', None, '', bi)
                dropped += 1
        stats['dead_stores_elided'] += dropped
        if not dropped:
            break

    # Final dataflow & recompute live register declaration set `used` after DSE
    din, lin, ud, _spill_set = run_dataflow()
    used = set()
    written = set()
    for k, v, s, _ in flat:
        if k == 'pure':
            used.update(int(x) for x in GPR_RE.findall(s))
            written.update(int(x) for x in ASSIGN_GPR_RE.findall(s))
        elif k == 'wrch_pure':
            used.add(v[2])
        elif k == 'wrch_tagupd':
            used.add(v[1])
        elif k == 'rdch_pure':
            used.add(v[1])
            written.add(v[1])
        elif k == 'goto' and v[0] is not None:
            used.update(int(x) for x in GPR_RE.findall(v[0]))
        elif k in ('int_fwd', 'int_back', 'ext_xfer') and v[0] is not None:
            used.update(int(x) for x in GPR_RE.findall(v[0][1]))
        elif k == 'if_impure':
            used.update(int(x) for x in GPR_RE.findall(v[1]))

    def spill_set_at(i):
        return _spill_set(i, True)

    def fmt_spill(regs):
        return ' '.join('ctx->gpr[%d] = r%d;' % (r, r) for r in sorted(regs))

    def fmt_reload(regs):
        return ' '.join('r%d = ctx->gpr[%d];' % (r, r) for r in sorted(regs))

    def fmt_back_bailout(i, pc_str, tgt, macro):
        # On cold bailout to tgt, only spill dirty regs that tgt can observe!
        sp_regs = set(din[i] or ()) & (set(ext_live_in[tgt]) | ALWAYS_KEEP_XFER)
        sp = fmt_spill(sp_regs)
        sp_part = (sp + ' ') if sp else ''
        if macro == 'SPU_FAST_XFER':
            cond_expr = '(!g_spu_fast_tail) || (ctx->int_enable && (ctx->event_status & ctx->event_mask))'
        else:
            cond_expr = '(!g_spu_xfer_fast) || (ctx->int_enable && (ctx->event_status & ctx->event_mask))'
        return ('if (__builtin_expect(%s, 0)) { %sctx->pc = %s; g_spu_trampoline_fn = %s; return; }'
                % (cond_expr, sp_part, pc_str, tgt))

    # Track stats for dead loads / dead spills eliminated vs naive regcache
    U = sorted(used)
    out = []
    if is_sb:
        out.append('static void %s(spu_context* ctx) {' % sb_fn_name)
    else:
        b0 = blocks[0]
        # Caller supplies header for single function
        pass

    out.append('\tuint8_t* __restrict spu_rc_ls = ctx->ls;')
    if U:
        if is_sb:
            out.append('\tu128 ' + ', '.join('r%d' % r for r in U) + ';')
            out.append('\tswitch (ctx->pc & SPU_LS_MASK) {')
            for bi in range(len(blocks)):
                ei = bhead_idx[bi]
                live_entry = sorted(lin[ei] & used)
                stats['entry_loads_kept'] += len(live_entry)
                stats['entry_loads_elided'] += max(0, len(U) - len(live_entry))
                ld = fmt_reload(live_entry)
                out.append('\tcase 0x%X: %s goto sb_B%d;' % (block_pcs[bi], ld, bi))
            out.append('\tdefault: return;')
            out.append('\t}')
        else:
            live_entry = sorted(lin[0] & used)
            dead_entry = [r for r in U if r not in lin[0]]
            stats['entry_loads_kept'] += len(live_entry)
            stats['entry_loads_elided'] += len(dead_entry)
            decls = ['r%d = ctx->gpr[%d]' % (r, r) if r in lin[0] else 'r%d' % r for r in U]
            out.append('\tu128 ' + ', '.join(decls) + ';')

    # Emit statements
    for i, (k, v, s, bi) in enumerate(flat):
        if k == 'nop':
            continue
        elif k == 'bhead':
            out.append('sb_B%d: ;' % v)
        elif k == 'bend':
            if din[i] is not None:
                sp = fmt_spill(din[i])
                if sp:
                    out.append('\t' + sp)
            if is_sb:
                out.append('\treturn;')
        elif k == 'label':
            out.append('%s:' % v)
        elif k == 'pure':
            out.append(loc_regs(s))
        elif k == 'wrch_pure':
            ind, ch, reg = v
            stats['wrch_pure'] += 1
            out.append('%sspu_wrch(ctx, %s, r%d);' % (ind, ch, reg))
        elif k == 'wrch_tagupd':
            ind, reg = v
            sp = fmt_spill(din[i] or ())
            lo = set()
            for j in succ[i]:
                lo |= lin[j]
            rl = fmt_reload(lo & used)
            out.append('%sif (__builtin_expect((ctx->list_stall_mask | (ctx->event_mask & 1u)) == 0u, 1)) ctx->mfc_tag_status = ctx->mfc_tag_mask; else { %sspu_wrch(ctx, MFC_WrTagUpdate, r%d); %sspu_rc_ls = ctx->ls; }'
                       % (ind, (sp + ' ') if sp else '', reg, (rl + ' ') if rl else ''))
        elif k == 'rdch_pure':
            ind, dst_reg, field = v
            out.append('%sr%d = spu_make_preferred_u32(ctx->%s);' % (ind, dst_reg, field))
        elif k == 'int_ctrl':
            ind, ie_val = v
            if ie_val == 1 and i + 1 < n and flat[i + 1][0] == 'int_fwd':
                tj = flat[i + 1][1][1]
                tgt = blocks[tj]
                pc_val = block_pcs[tj]
                sp_regs = set(din[i] or ()) & (set(ext_live_in[tgt]) | ALWAYS_KEEP_XFER)
                sp = fmt_spill(sp_regs)
                out.append('%sctx->int_enable = 1; if (__builtin_expect((ctx->event_status & ctx->event_mask) != 0u, 0)) { %sctx->pc = 0x%X; g_spu_trampoline_fn = %s; return; }'
                           % (ind, (sp + ' ') if sp else '', pc_val, tgt))
            else:
                out.append('%sctx->int_enable = %d;' % (ind, ie_val))
        elif k == 'goto':
            cond, _, new_lbl = v
            ind = s[:len(s) - len(s.lstrip())]
            if cond is None:
                out.append('%sgoto %s;' % (ind, new_lbl))
            else:
                out.append('%sif (%s) goto %s;' % (ind, loc_regs(cond), new_lbl))
        elif k == 'int_fwd':
            cinfo, tj, _ = v
            if cinfo is None:
                ind = s[:len(s) - len(s.lstrip())]
                out.append('%sgoto sb_B%d;' % (ind, tj))
            else:
                ind, cond = cinfo
                out.append('%sif (%s) goto sb_B%d;' % (ind, loc_regs(cond), tj))
        elif k == 'int_back':
            cinfo, tj, pc_str, tgt, macro = v
            bail = fmt_back_bailout(i, pc_str, tgt, macro)
            step = '' if macro == 'SPU_FAST_XFER' else 'ctx->steps++; '
            if cinfo is None:
                ind = s[:len(s) - len(s.lstrip())]
                out.append('%s{ %s %sgoto sb_B%d; }' % (ind, bail, step, tj))
            else:
                ind, cond = cinfo
                out.append('%sif (%s) { %s %sgoto sb_B%d; }' % (ind, loc_regs(cond), bail, step, tj))
        elif k == 'ext_xfer':
            cinfo, pc_str, macro, tgt = v
            all_d = set(din[i] or ())
            kept_d = spill_set_at(i)
            stats['xfer_spills_kept'] += len(kept_d)
            stats['xfer_spills_elided'] += max(0, len(all_d) - len(kept_d))
            sp = fmt_spill(kept_d)
            sp_part = (sp + ' ') if sp else ''
            if cinfo is None:
                ind = s[:len(s) - len(s.lstrip())]
                out.append('%s{ %sctx->pc = %s; %s(ctx, %s); }' % (ind, sp_part, pc_str, macro, tgt))
            else:
                ind, cond = cinfo
                out.append('%sif (%s) { %sctx->pc = %s; %s(ctx, %s); }' % (ind, loc_regs(cond), sp_part, pc_str, macro, tgt))
        elif k == 'if_impure':
            ind, cond, body = v
            sp = fmt_spill(spill_set_at(i))
            sp_part = (sp + ' ') if sp else ''
            pc_set = ''
            if is_sb and not ('ctx->pc =' in body or 'SPU_RET' in body):
                pc_set = 'ctx->pc = 0x%X; ' % block_pcs[bi]
            emit_body = 'return;' if (leaf_body_mode and is_spu_ret_stmt(body)) else body.strip()
            if NORET_RE.search(body):
                tail = ''
            else:
                lo = set()
                for j in succ[i]:
                    lo |= lin[j]
                rl = fmt_reload(lo & used)
                tail = ' ' + (rl + ' ' if rl else '') + 'spu_rc_ls = ctx->ls;'
            out.append('%sif (%s) { %s%s%s%s }' % (ind, loc_regs(cond), sp_part, pc_set, emit_body, tail))
        elif k == 'impure':
            ind = s[:len(s) - len(s.lstrip())]
            if 'lodx233_test(' in s:
                sp = fmt_spill(spill_set_at(i))
                sp_part = (sp + ' ') if sp else ''
                out.append('%sif (__builtin_expect(g_l233_init == 2, 0)) { %s%s }' % (ind, sp_part, s.strip()))
                stats['lodx_guarded'] += 1
                continue
            pl = match_pure_leaf_call(s)
            if pl is not None:
                callee, _, l_writes, l_ret_reg = pl
                sp = fmt_spill(spill_set_at(i))
                if sp:
                    out.append(ind + sp)
                # Preserve link register in ctx->gpr[l_ret_reg] only if caller actually reads it after call
                lo = set()
                for j in succ[i]:
                    lo |= lin[j]
                if l_ret_reg in lo:
                    lm = re.search(r'(ctx->gpr\[\d+\]\s*=\s*spu_link\([^;]+\);)', s)
                    if lm:
                        out.append(ind + lm.group(1))
                out.append('%s%s_leaf(ctx);' % (ind, callee))
                rl = fmt_reload((lo & used) & set(l_writes))
                if rl:
                    out.append(ind + rl)
                stats['leaf_calls_fast'] += 1
            else:
                sp = fmt_spill(spill_set_at(i))
                if sp:
                    out.append(ind + sp)
                if is_sb and not ('ctx->pc =' in s or 'SPU_RET' in s):
                    out.append('%sctx->pc = 0x%X;' % (ind, block_pcs[bi]))
                if leaf_body_mode and is_spu_ret_stmt(s):
                    out.append('%sreturn;' % ind)
                else:
                    out.append(s)
                if not is_noret_impure(s):
                    lo = set()
                    for j in succ[i]:
                        lo |= lin[j]
                    rl = fmt_reload(lo & used)
                    out.append(ind + (rl + ' ' if rl else '') + 'spu_rc_ls = ctx->ls;')

    # Apply local constant-splat & same-source spu_shufb specialization over emitted body
    out = optimize_shufb_lines(out, stats)

    if is_sb:
        out.append('}')
        return out
    return out


def detect_dma_leaf_wrappers(funcs):
    """Auto-detect Sony PS3 SDK `bid -> spu_wrch(MFC_*)... -> bie SPU_RET` wrappers across
    all jobmod_* modules. Returns dict: wrapper_name -> (reads_frozenset, writes_frozenset, body_lines)."""
    by_pc = {}
    for fn in funcs:
        if fn['pc'] >= 0:
            by_pc[fn['pc'] & 0x3FFFF] = fn

    # Step 1: detect target B functions (pure spu_wrch MFC_* + optional spu_il + ctx->int_enable=1 SPU_RET)
    dma_b = {}
    for pc, fn in by_pc.items():
        btxt = '\n'.join(fn['body'])
        if ('spu_wrch(' not in btxt or 'SPU_RET(ctx);' not in btxt
                or 'SPU_XFER' in btxt or 'spu_drain_call' in btxt or 'spu_rdch' in btxt
                or 'spu_rchcnt' in btxt or 'SPU_IBF_SITE' in btxt):
            continue
        lines = [l.strip() for l in fn['body'] if l.strip()]
        ok = True
        reads = set()
        writes = set()
        emitted = []
        const_local = {}  # local rN -> expr
        for l in lines:
            if (l.startswith('uint8_t*') or l.startswith('u128 ') or l.startswith('spu_ibf_top')
                    or l == 'spu_rc_ls = ctx->ls;' or l.startswith('/*')):
                continue
            m_il = re.match(r'^r(\d+)\s*=\s*(spu_il\([^;]+\));$', l)
            if m_il:
                rnum = int(m_il.group(1))
                const_local[rnum] = m_il.group(2)
                writes.add(rnum)
                emitted.append('\tctx->gpr[%d] = %s;' % (rnum, m_il.group(2)))
                continue
            m_sp = re.match(r'^ctx->gpr\[(\d+)\]\s*=\s*r(\d+);$', l)
            if m_sp and int(m_sp.group(1)) == int(m_sp.group(2)) and int(m_sp.group(1)) in const_local:
                continue
            m_w = re.match(r'^spu_wrch\(ctx,\s*([^,]+),\s*ctx->gpr\[(\d+)\]\);$', l)
            if m_w:
                reg = int(m_w.group(2))
                if reg not in const_local:
                    reads.add(reg)
                emitted.append('\t%s' % l)
                continue
            if 'SPU_RET(ctx);' in l and 'ctx->int_enable = 1;' in l:
                continue
            ok = False
            break
        if ok and emitted:
            # Wave 17a: detect pure MFC_GET/GETB/GETF (64/65/66) wrapper -> spu_dma_get_inline!
            ch_map = {}
            cmd_val = None
            for el in emitted:
                mw2 = re.match(r'^\tspu_wrch\(ctx,\s*([^,]+),\s*ctx->gpr\[(\d+)\]\);$', el)
                if mw2:
                    ch_n = mw2.group(1).strip()
                    reg_n = int(mw2.group(2))
                    ch_map[ch_n] = reg_n
                    if ch_n == 'MFC_Cmd' and reg_n in const_local:
                        mc = re.match(r'^spu_il\((\d+)\)$', const_local[reg_n])
                        if mc:
                            cmd_val = int(mc.group(1))
            if (cmd_val in (64, 65, 66)
                    and set(ch_map.keys()) == {'MFC_LSA', 'MFC_EAL', 'MFC_Size', 'MFC_TagID', 'MFC_Cmd'}
                    and len(emitted) == 6):
                fast_call = ('\tspu_dma_get_inline(ctx, ctx->gpr[%d]._u32[0], ctx->gpr[%d]._u32[0], '
                             'ctx->gpr[%d]._u32[0], ctx->gpr[%d]._u32[0], %du);'
                             % (ch_map['MFC_LSA'], ch_map['MFC_EAL'], ch_map['MFC_Size'], ch_map['MFC_TagID'], cmd_val))
                dma_b[pc] = (frozenset(reads), frozenset(writes), [fast_call], True)
            else:
                dma_b[pc] = (frozenset(reads), frozenset(writes), emitted, False)

    # Step 2: detect wrapper A functions (`rK = spu_ila(PC_B); ctx->int_enable = 0; SPU_IBF_SITE(...)`)
    wrappers = {}
    for pc, fn in by_pc.items():
        btxt = '\n'.join(fn['body'])
        if 'ctx->int_enable = 0; SPU_IBF_SITE(' not in btxt or 'spu_wrch' in btxt:
            continue
        m = re.search(r'\br(\d+)\s*=\s*spu_ila\((0x[0-9A-Fa-f]+)\);', btxt)
        if not m:
            continue
        kreg = int(m.group(1))
        tgt = int(m.group(2), 16) & 0x3FFFF
        if tgt not in dma_b:
            continue
        # Ensure A has no other side effects besides setting rK = spu_ila(tgt) and bidding to B
        lines = [l.strip() for l in fn['body'] if l.strip()]
        ok = True
        for l in lines:
            if (l.startswith('uint8_t*') or l.startswith('u128 ') or l.startswith('spu_ibf_top')
                    or l.startswith('/*') or l.startswith('if (((r')
                    or re.match(r'^r\d+\s*=\s*spu_ila\(0x[0-9A-Fa-f]+\);$', l)
                    or re.match(r'^ctx->gpr\[\d+\]\s*=\s*r\d+;$', l)
                    or 'SPU_IBF_SITE(' in l):
                continue
            ok = False
            break
        if ok:
            b_reads, b_writes, b_emitted, is_inline_get = dma_b[tgt]
            if is_inline_get:
                body_lines = list(b_emitted)
            else:
                body_lines = ['\tctx->int_enable = 0;'] + list(b_emitted) + ['\tctx->int_enable = 1;']
            # Keep rK consistent only if not already overwritten by b_writes
            wrappers[fn['name']] = (b_reads, b_writes | frozenset((kreg,)), body_lines)
    return wrappers


def upgrade_ibf_find_to_lut(lines, stats):
    """Replace open-addressing hash + atomic TLS store in *_ibf_find with a 3-instruction
    static inline direct-indexed uint16_t s_ibf_lut[(pc - LO) >> 2] table (O(1), 0 TLS writes)."""
    txt = '\n'.join(lines)
    m_hk = re.search(r'static const uint32_t s_ibf_hk\[\d+\]\s*=\s*\{([^}]+)\};', txt)
    m_hv = re.search(r'static const uint16_t s_ibf_hv\[\d+\]\s*=\s*\{([^}]+)\};', txt)
    m_fn = re.search(r'static spu_ibf_fn (\w+_ibf_find)\(uint32_t pc, uint32_t\* c\)\n\{.*?\n\}', txt, re.S)
    if not (m_hk and m_hv and m_fn):
        return lines
    hk = [int(x.strip().rstrip('u'), 0) for x in m_hk.group(1).split(',') if x.strip()]
    hv = [int(x.strip().rstrip('u'), 0) for x in m_hv.group(1).split(',') if x.strip()]
    if len(hk) != len(hv):
        return lines
    pc_to_idx = {}
    for k, v in zip(hk, hv):
        if k != 0 and k != 0x4A40 and 0x4000 <= k < 0x3E000:
            pc_to_idx[k] = v
    if not pc_to_idx:
        return lines
    lo = min(pc_to_idx.keys())
    hi = max(pc_to_idx.keys())
    n = ((hi - lo) >> 2) + 1
    if n > 65536:
        return lines
    lut = [0] * n
    for k, v in pc_to_idx.items():
        if ((k - lo) & 3) == 0:
            lut[(k - lo) >> 2] = v
    find_name = m_fn.group(1)
    lut_str = ','.join(str(x) for x in lut)
    new_block = (
        '/* Wave 13: O(1) direct-indexed IBF lookup table (replaces hash probe + atomic TLS store) */\n'
        'static const uint16_t s_ibf_lut[%d] = {%s};\n'
        'static inline __attribute__((always_inline)) spu_ibf_fn %s(uint32_t pc, uint32_t* c)\n'
        '{\n'
        '    (void)c;\n'
        '    if (__builtin_expect((pc & 3u) || pc < 0x%Xu || pc > 0x%Xu, 0)) return 0;\n'
        '    const uint16_t r = s_ibf_lut[(pc - 0x%Xu) >> 2];\n'
        '    return r ? s_ibf_fn[r - 1u] : 0;\n'
        '}'
    ) % (n, lut_str, find_name, lo, hi, lo)
    # Replace forward decl, remove s_ibf_hk & s_ibf_hv, replace old find definition (using fresh regexes!)
    txt = txt.replace('static spu_ibf_fn %s(uint32_t pc, uint32_t* c);' % find_name,
                      'static inline __attribute__((always_inline)) spu_ibf_fn %s(uint32_t pc, uint32_t* c);' % find_name)
    txt = re.sub(r'static const uint32_t s_ibf_hk\[\d+\]\s*=\s*\{[^}]+\};\n?', '', txt, count=1)
    txt = re.sub(r'static const uint16_t s_ibf_hv\[\d+\]\s*=\s*\{[^}]+\};\n?', '', txt, count=1)
    m_fn2 = re.search(r'static spu_ibf_fn %s\(uint32_t pc, uint32_t\* c\)\n\{.*?\n\}' % re.escape(find_name), txt, re.S)
    if m_fn2:
        txt = txt[:m_fn2.start()] + new_block + txt[m_fn2.end():]
        stats['ibf_lut_upgraded'] = n
    return txt.split('\n')


def transform_file(src, max_sb=48, enable_merge=True):
    stats = defaultdict(int)
    lines = src.split('\n')

    # Special case: wwsplug uses position-independent g_spu_frag_delta + SPU_PLUG_XFER.
    # Run safe shufb specialization only so plugin delta semantics stay 100% untouched.
    if 'SPU_PLUG_XFER' in src or 'g_spu_frag_delta' in src:
        out = optimize_shufb_lines(lines, stats)
        stats['mode'] = 'wwsplug_shufb_only'
        return '\n'.join(out), stats

    # Parse all functions + surrounding chunks
    chunks = []  # ('raw', [lines]) or ('fn', fn_dict)
    funcs = []
    cur_raw = []
    i = 0
    while i < len(lines):
        m = FHEAD_RE.match(lines[i])
        if m:
            if cur_raw:
                chunks.append(('raw', cur_raw))
                cur_raw = []
            is_static = bool(m.group(1))
            name = m.group(2)
            j = i + 1
            while j < len(lines) and lines[j] != '}':
                j += 1
            body = lines[i + 1:j]
            pm = PC_FROM_NAME_RE.match(name)
            fn = {
                'name': name,
                'is_static': is_static,
                'header': lines[i],
                'body': body,
                'prefix': pm.group(1) if pm else '',
                'pc': int(pm.group(2), 16) if pm else -1,
            }
            funcs.append(fn)
            chunks.append(('fn', fn))
            i = j + 1
        else:
            cur_raw.append(lines[i])
            i += 1
    if cur_raw:
        chunks.append(('raw', cur_raw))

    known_fns = {fn['name'] for fn in funcs}
    fn_by_name = {fn['name']: fn for fn in funcs}
    fn_by_pc = {fn['pc'] & 0x3FFFF: fn for fn in funcs if fn['pc'] is not None}
    is_jobmod = any(fn['name'].startswith('jobmod_') for fn in funcs)

    # Detect bid->MFC_DMA->bie leaf wrappers FIRST (before pre-lowering constant bid/bie sites!)
    dma_leaves = detect_dma_leaf_wrappers(funcs) if is_jobmod else {}

    # Wave 29: Pre-lower constant-target bid/bie SPU_IBF_SITE blocks (485 sites across all 31 jobmods!)
    # BEFORE eligible_items / liveness / tiny-XFER inlining, eliminating ALL_REGS liveness poisoning
    # and letting FBD0->FBD8 / FFA8->FFB8 inline directly into callers!
    if is_jobmod:
        for fn in funcs:
            if fn['name'] in dma_leaves or fn['pc'] < 0 or not fn['prefix']:
                continue
            btxt = '\n'.join(fn['body'])
            if ('SPU_IBF_SITE(' not in btxt
                    or btxt.count('SPU_IBF_SITE(') != 1
                    or 'SPU_IBF_RETSELF' in btxt
                    or 'goto ' in btxt.replace('goto spu_ibf_top;', '')
                    or re.search(r'^\s*#', btxt, re.M)
                    or re.search(r'if\s*\([^\n]*SPU_IBF_SITE', btxt)):
                continue
            m_ibf = re.search(r'(ctx->int_enable\s*=\s*([01]);\s*)(SPU_IBF_SITE\(ctx,\s*(\d+),[^\n]+)\s*$', btxt)
            if not m_ibf:
                continue
            ie_val = int(m_ibf.group(2))
            kreg = int(m_ibf.group(4))
            pre = btxt[:m_ibf.start()]
            assigns = re.findall(r'\br%d\s*=\s*([^;]+);' % kreg, pre)
            if not assigns:
                continue
            m_ila = re.match(r'^spu_ila\((0x[0-9A-Fa-f]+|\d+)\)$', assigns[-1].strip())
            if not m_ila:
                continue
            tgt_pc = int(m_ila.group(1), 0) & 0x3FFFF
            tgt_fn = fn_by_pc.get(tgt_pc)
            if not tgt_fn or tgt_fn['name'] == fn['name']:
                continue
            new_body = []
            for bl in pre.split('\n'):
                st = bl.strip()
                if st == 'spu_ibf_top: ;' or 'v200 loop-back' in bl:
                    continue
                new_body.append(bl)
            new_body.append('        ctx->int_enable = %d;' % ie_val)
            new_body.append('        { ctx->pc = 0x%X; SPU_XFER(ctx, %s); }' % (tgt_pc, tgt_fn['name']))
            fn['body'] = new_body
            stats['const_ibf_prelowered'] += 1

    # Determine eligibility & canonicalize eligible functions
    eligible_items = {}
    for fn in funcs:
        btxt = '\n'.join(fn['body'])
        if (fn['pc'] < 0 or not fn['prefix']
                or 'spu_ibf_top' in btxt
                or 'SPU_IBF_SITE' in btxt
                or 'SPU_IBF_RETSELF' in btxt
                or 'v200 loop-back' in btxt
                or re.search(r'^\s*#', btxt, re.M)):
            stats['solo_ineligible'] += 1
            continue
        try:
            canon = canonicalize_body(fn['body'])
            items = classify_stmts(canon, known_fns)
            # Verify all local gotos target labels inside this function
            lbls = {v for k, v, _ in items if k == 'label'}
            ok = True
            for k, v, _ in items:
                if k == 'goto' and v[1] not in lbls:
                    ok = False
                    break
            if not ok:
                stats['solo_ineligible'] += 1
                continue
            eligible_items[fn['name']] = items
            stats['eligible_funcs'] += 1
        except Exception:
            stats['solo_ineligible'] += 1

    # Pass A: Interprocedural backward liveness + per-component exact SPU_RET liveness on jobmod_* modules
    ext_live_in, fn_ret_live, fn_clean_ret = compute_interproc_live_in(
        funcs, eligible_items, enable_ret_liveness=is_jobmod
    )
    stats['exact_ret_funcs'] = sum(1 for v in fn_clean_ret.values() if v)

    # Identify pure leaf functions (only pure ops + clean SPU_RET/SPU_RET_REG, zero XFERs/calls/channels)
    # PLUS bit-exact native SIMD kernels (NATIVE_KERNELS) AND auto-detected bid->MFC_DMA->bie wrappers!
    pure_leaves = {}  # fn_name -> (reads_frozenset, writes_frozenset, ret_reg)
    native_in_tu = {}  # fn_name -> helper_fn
    for fn in funcs:
        name = fn['name']
        if name in NATIVE_KERNELS:
            helper_fn, l_reads, l_writes, l_ret_reg = NATIVE_KERNELS[name]
            pure_leaves[name] = (l_reads, l_writes, l_ret_reg)
            native_in_tu[name] = helper_fn
            stats['native_kernels'] += 1
            continue
        if name in dma_leaves:
            l_reads, l_writes, _ = dma_leaves[name]
            pure_leaves[name] = (l_reads, l_writes, 0)
            stats['dma_leaves'] += 1
            continue
        items = eligible_items.get(name)
        if items is None:
            continue
        rr = pure_leaf_ret_reg(items)
        if rr is not None and (rr != 0 or fn_clean_ret.get(name) or not is_jobmod):
            # Exact registers read by the leaf ITSELF (never pass-through ret_live!)
            l_reads = compute_func_live_in(items, {}, ret_live=frozenset(), clean_ret=True)
            wr = set()
            for k, v, s in items:
                if k == 'pure':
                    wr.update(int(x) for x in ASSIGN_GPR_RE.findall(s))
            if is_jobmod and rr == 0 and fn_clean_ret.get(name):
                l_writes = frozenset(wr & set(fn_ret_live[name]))
            else:
                l_writes = frozenset(wr)
            pure_leaves[name] = (frozenset(l_reads), l_writes, rr)
    stats['pure_leaves'] = len(pure_leaves)

    # Pass B: Superblock partitioning
    superblocks = partition_superblocks(funcs, eligible_items, max_sb=max_sb) if enable_merge else []
    sb_of_fn = {}
    sb_cores = {}  # first_fn_name -> list of lines for sb core function
    for sb_id, sb in enumerate(superblocks):
        # Verify distinct masked PCs inside superblock
        pcs = [fn_by_name[n]['pc'] & 0x3FFFF for n in sb]
        if len(set(pcs)) != len(pcs):
            continue
        prefix = fn_by_name[sb[0]]['prefix']
        sb_fn_name = '%s_sb_%d' % (prefix, sb_id)
        items_list = [eligible_items[n] for n in sb]
        cr_flags = [fn_clean_ret[n] for n in sb]
        core_lines = emit_unified_regcache(sb, items_list, pcs, ext_live_in, sb_fn_name, stats,
                                           fn_ret_live=fn_ret_live, clean_ret_flags=cr_flags,
                                           pure_leaves=pure_leaves)
        sb_cores[sb[0]] = (sb_fn_name, core_lines)
        for n in sb:
            sb_of_fn[n] = (sb_fn_name, fn_by_name[n]['pc'] & 0x3FFFF)
        stats['superblocks'] += 1
        stats['funcs_in_superblocks'] += len(sb)

    # Forward-declare all superblock cores and pure-leaf fast helpers before the first function
    sb_fwd_decls = ['/* spu_superopt.py: superblock & pure-leaf forward declarations */']
    has_e3d90_vm = 'jobmod_50f371dc382d_e3D90_rc_spu_func_00004D60' in fn_by_name
    has_e5bb8_vm = 'jobmod_d46637430ef9_e5BB8_rc_spu_func_000069F0' in fn_by_name
    has_e2128_vm = 'jobmod_54e4b59fdaf0_e2128_rc_spu_func_00004ECC' in fn_by_name
    has_e4e10_vm = 'jobmod_0308a0f1346d_e4E10_rc_spu_func_00004844' in fn_by_name
    has_e9d68_vm = 'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_00009C18' in fn_by_name
    has_edf40_vm = 'jobmod_e8de8458194f_eDF40_rc_spu_func_00008140' in fn_by_name
    has_ebac8_vm = 'jobmod_c4539324c102_eBAC8_rc_spu_func_0000F650' in fn_by_name
    has_ec2c0_vm = 'jobmod_2e6aac472eee_eC2C0_rc_spu_func_0000F620' in fn_by_name
    if native_in_tu or dma_leaves or has_e2128_vm or has_e5bb8_vm or has_e3d90_vm or has_e4e10_vm or has_e9d68_vm or has_edf40_vm or has_ebac8_vm or has_ec2c0_vm:
        sb_fwd_decls.append('#include "spu_native_kernels.h"')
    if has_e3d90_vm:
        sb_fwd_decls.append('#include "spu_e3D90_vm.h"')
        sb_fwd_decls.append('''static void jobmod_50f371dc382d_e3D90_rc_flush_bridge(spu_context* ctx, uint32_t count) {
\tu128 r1 = ctx->gpr[1], r96 = ctx->gpr[96], r103 = ctx->gpr[103], r104 = ctx->gpr[104];
\tu128 c = { ._u32 = { count, count, count, count } };
\tctx->gpr[3]  = r96;
\tctx->gpr[4]  = spu_ai(r96, 256);
\tctx->gpr[5]  = spu_ai(r96, 512);
\tctx->gpr[6]  = r104;
\tctx->gpr[7]  = c;
\tctx->gpr[8]  = spu_ai(r96, 96);
\tctx->gpr[9]  = r103;
\tctx->gpr[10] = spu_ai(r1, 32);
\tctx->gpr[11] = spu_ai(r1, 48);
\tctx->gpr[89] = r104;
\tctx->gpr[0]  = spu_link(0x6C3C);
\tint32_t _si  = (int32_t)ctx->image_id;
\tctx->host_depth++;
\tjobmod_50f371dc382d_e3D90_rc_spu_func_00004460(ctx);
\tspu_drain_call(ctx, 0x6C3C);
\tctx->host_depth--;
\tspu_img_restore(ctx, _si);
}''')
    if has_e5bb8_vm:
        sb_fwd_decls.append('#include "spu_e5BB8_vm.h"')
    if has_e2128_vm:
        sb_fwd_decls.append('#include "spu_e2128_vm.h"')
    if has_e4e10_vm:
        sb_fwd_decls.append('#include "spu_e4E10_vm.h"')
    if has_e9d68_vm:
        sb_fwd_decls.append('#include "spu_e9D68_vm.h"')
    if has_edf40_vm:
        sb_fwd_decls.append('#include "spu_eDF40_vm.h"')
    if has_ebac8_vm:
        sb_fwd_decls.append('#include "spu_eBAC8_vm.h"')
    if has_ec2c0_vm:
        sb_fwd_decls.append('#include "spu_eC2C0_vm.h"')
    for _, (sb_fn_name, _) in sb_cores.items():
        sb_fwd_decls.append('static void %s(spu_context* ctx);' % sb_fn_name)
    for lname in sorted(pure_leaves.keys()):
        sb_fwd_decls.append('static inline void %s_leaf(spu_context* ctx);' % lname)

    # Reconstruct output file
    out_lines = []
    emitted_fwd = False
    for ckind, payload in chunks:
        if ckind == 'raw':
            out_lines.extend(payload)
            continue
        fn = payload
        if not emitted_fwd:
            if sb_cores or pure_leaves or dma_leaves or has_e2128_vm or has_e5bb8_vm or has_e3d90_vm or has_e4e10_vm or has_e9d68_vm or has_edf40_vm or has_ebac8_vm or has_ec2c0_vm:
                out_lines.extend(sb_fwd_decls)
                out_lines.append('')
            emitted_fwd = True
        name = fn['name']
        if name in sb_cores:
            _, core_lines = sb_cores[name]
            out_lines.extend(core_lines)
            out_lines.append('')
        if name in sb_of_fn:
            sb_fn_name, pc_val = sb_of_fn[name]
            qual = 'static ' if fn['is_static'] else ''
            out_lines.append('%svoid %s(spu_context* ctx) { ctx->pc = 0x%X; __attribute__((musttail)) return %s(ctx); }'
                             % (qual, name, pc_val, sb_fn_name))
        elif name in native_in_tu:
            helper_fn = native_in_tu[name]
            _, _, l_ret_reg = pure_leaves[name]
            out_lines.append('static inline void %s_leaf(spu_context* ctx) { %s(ctx); }' % (name, helper_fn))
            out_lines.append(fn['header'])
            out_lines.append('\t%s_leaf(ctx);' % name)
            out_lines.append('\t%s;' % ('SPU_RET(ctx)' if l_ret_reg == 0 else 'SPU_RET_REG(ctx, %d)' % l_ret_reg))
            out_lines.append('}')
        elif name in dma_leaves:
            _, _, dma_body = dma_leaves[name]
            out_lines.append('static inline void %s_leaf(spu_context* ctx) {' % name)
            out_lines.extend(dma_body)
            out_lines.append('}')
            out_lines.append(fn['header'])
            out_lines.append('\t%s_leaf(ctx);' % name)
            out_lines.append('\tSPU_RET(ctx);')
            out_lines.append('}')
        elif name in pure_leaves:
            # Emit static inline `_leaf(ctx)` (allows LLVM to inline directly into hot callers with
            # zero spu_drain_call/host_depth/callee-save reloads!), plus keep public symbol intact!
            _, _, l_ret_reg = pure_leaves[name]
            use_clean = fn_clean_ret.get(name, False) and (l_ret_reg == 0)
            leaf_body = emit_unified_regcache([name], [eligible_items[name]], [fn['pc'] & 0x3FFFF],
                                              ext_live_in, '', stats,
                                              fn_ret_live=fn_ret_live, clean_ret_flags=[use_clean],
                                              pure_leaves=pure_leaves, leaf_body_mode=True)
            out_lines.append('static inline void %s_leaf(spu_context* ctx) {' % name)
            out_lines.extend(leaf_body)
            out_lines.append('}')
            out_lines.append(fn['header'])
            out_lines.append('\t%s_leaf(ctx);' % name)
            out_lines.append('\t%s;' % ('SPU_RET(ctx)' if l_ret_reg == 0 else 'SPU_RET_REG(ctx, %d)' % l_ret_reg))
            out_lines.append('}')
        elif name in eligible_items:
            # Solo eligible function: tiny-XFER tail-inlining + self-loop goto + dead-load/spill + pure wrch + shufb!
            f_items = eligible_items[name]
            if is_jobmod:
                f_items, has_self = inline_tiny_xfers(name, f_items, eligible_items, fn_clean_ret)
                if has_self:
                    stats['self_loops_formed'] += 1
            body_lines = emit_unified_regcache([name], [f_items], [fn['pc'] & 0x3FFFF],
                                               ext_live_in, '', stats,
                                               fn_ret_live=fn_ret_live, clean_ret_flags=[fn_clean_ret[name]],
                                               pure_leaves=pure_leaves)
            out_lines.append(fn['header'])
            if name == 'jobmod_50f371dc382d_e3D90_rc_spu_func_00004D60':
                out_lines.append('#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(g_l233_init != 2 && vm_base != NULL, 1)) {')
                out_lines.append('\t\tspu_nk_e3D90_walk_all(ctx, jobmod_50f371dc382d_e3D90_rc_flush_bridge);')
                out_lines.append('\t\tctx->pc = 0x6B40;')
                out_lines.append('\t\tSPU_XFER(ctx, jobmod_50f371dc382d_e3D90_rc_spu_func_00006B40);')
                out_lines.append('\t}')
                out_lines.append('#endif')
            elif name == 'jobmod_50f371dc382d_e3D90_rc_spu_func_00004210':
                out_lines.append('#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e3D90_4210(ctx), 1)) {')
                out_lines.append('\t\tSPU_RET(ctx);')
                out_lines.append('\t}')
                out_lines.append('#endif')
            elif name == 'jobmod_50f371dc382d_e3D90_rc_spu_func_00007E84':
                out_lines.append('#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e3D90_7E84_zero(ctx), 1)) {')
                out_lines.append('\t\tctx->pc = 0x7DDC; SPU_XFER(ctx, jobmod_50f371dc382d_e3D90_rc_spu_func_00007DDC);')
                out_lines.append('\t}')
                out_lines.append('#endif')
            elif name == 'jobmod_d46637430ef9_e5BB8_rc_spu_func_000069F0':
                out_lines.append('#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\t{ int _e5rc = spu_nk_e5BB8_loop(ctx);')
                out_lines.append('\t  if (__builtin_expect(_e5rc >= 0, 1)) {')
                out_lines.append('\t      if (_e5rc == 0) { ctx->pc = 0x72D8; SPU_XFER(ctx, jobmod_d46637430ef9_e5BB8_rc_spu_func_000072D8); }')
                out_lines.append('\t      if (_e5rc == 1) { ctx->pc = 0x6D68; SPU_XFER(ctx, jobmod_d46637430ef9_e5BB8_rc_spu_func_00006D68); }')
                out_lines.append('\t      ctx->pc = 0x7860; SPU_XFER(ctx, jobmod_d46637430ef9_e5BB8_rc_spu_func_00007860);')
                out_lines.append('\t  } }')
                out_lines.append('#endif')
            elif name == 'jobmod_d46637430ef9_e5BB8_rc_spu_func_00009CAC':
                out_lines.append('\t{ uint32_t _s = ctx->gpr[3]._u32[0], _e = ctx->gpr[4]._u32[0], _b = ctx->gpr[126]._u32[0];')
                out_lines.append('\t  if (__builtin_expect(_e > _s && ((_s | _e | _b) & 15u) == 0u && (((_s + _b) & SPU_LS_MASK) + (_e - _s)) <= SPU_LS_SIZE && (ctx->gpr[5]._u64[0] | ctx->gpr[5]._u64[1]) == 0ull, 1)) {')
                out_lines.append('\t      memset(ctx->ls + ((_s + _b) & SPU_LS_MASK), 0, (size_t)(_e - _s));')
                out_lines.append('\t      ctx->gpr[3] = spu_make_preferred_u32(_e); ctx->gpr[6] = spu_il(0);')
                out_lines.append('\t      ctx->pc = 0x9C04; SPU_XFER(ctx, jobmod_d46637430ef9_e5BB8_rc_spu_func_00009C04);')
                out_lines.append('\t  } }')
            elif (len(body_lines) >= 8 and
                  'spu_ls_write128(ctx, r3._u32[0] + r126._u32[0], r5);' in body_lines[3] and
                  'r3 = spu_ai(r3, 16);' in body_lines[4] and
                  'r6 = spu_clgt(r4, r3);' in body_lines[5] and
                  'if (r6._u32[0] != 0) goto ' in body_lines[6]):
                # Wave 21/32: auto-replace ALL 19 SPU jobmod .bss zero-loops (incl. eDF40::00012034 134.9M,
                # e27D0::000068C4 3.3M, e0080::00004174 17.9M, e9D68::0000DE5C!) with memset!
                # Handles both unmerged (len==8 -> SPU_XFER) and inline_tiny_xfers-merged (len>8) bodies.
                if len(body_lines) == 8 and 'SPU_XFER(ctx, ' in body_lines[7]:
                    _m_xf = re.search(r'ctx->pc = (0x[0-9A-Fa-f]+); SPU_XFER\(ctx, (\w+)\);', body_lines[7])
                    if _m_xf:
                        out_lines.append('\t{ uint32_t _s = ctx->gpr[3]._u32[0], _e = ctx->gpr[4]._u32[0], _b = ctx->gpr[126]._u32[0];')
                        out_lines.append('\t  if (__builtin_expect(_e > _s && ((_s | _e | _b) & 15u) == 0u && (((_s + _b) & SPU_LS_MASK) + (_e - _s)) <= SPU_LS_SIZE && (ctx->gpr[5]._u64[0] | ctx->gpr[5]._u64[1]) == 0ull, 1)) {')
                        out_lines.append('\t      memset(ctx->ls + ((_s + _b) & SPU_LS_MASK), 0, (size_t)(_e - _s));')
                        out_lines.append('\t      ctx->gpr[3] = spu_make_preferred_u32(_e);')
                        out_lines.append('\t      ctx->pc = %s; SPU_XFER(ctx, %s);' % (_m_xf.group(1), _m_xf.group(2)))
                        out_lines.append('\t  } }')
                else:
                    body_lines = list(body_lines)
                    body_lines.insert(7, '_bss_zero_done:;')
                    body_lines.insert(3, '\t  } }')
                    body_lines.insert(3, '\t      r3 = spu_make_preferred_u32(_e); r6 = spu_il(0); goto _bss_zero_done;')
                    body_lines.insert(3, '\t      memset(spu_rc_ls + ((_s + _b) & SPU_LS_MASK), 0, (size_t)(_e - _s));')
                    body_lines.insert(3, '\t  if (__builtin_expect(_e > _s && ((_s | _e | _b) & 15u) == 0u && (((_s + _b) & SPU_LS_MASK) + (_e - _s)) <= SPU_LS_SIZE && (r5._u64[0] | r5._u64[1]) == 0ull, 1)) {')
                    body_lines.insert(3, '\t{ uint32_t _s = r3._u32[0], _e = r4._u32[0], _b = r126._u32[0];')
                    stats['bss_zero_memset'] = stats.get('bss_zero_memset', 0) + 1
            elif name == 'jobmod_54e4b59fdaf0_e2128_rc_spu_func_00004ECC':
                out_lines.append('#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\t{ int _e2rc = spu_nk_e2128_broadphase(ctx);')
                out_lines.append('\t  if (__builtin_expect(_e2rc >= 0, 1)) {')
                out_lines.append('\t      if (_e2rc == 0) { ctx->pc = 0x5014; SPU_XFER(ctx, jobmod_54e4b59fdaf0_e2128_rc_spu_func_00005014); }')
                out_lines.append('\t      ctx->pc = 0x5128; SPU_XFER(ctx, jobmod_54e4b59fdaf0_e2128_rc_spu_func_00005128);')
                out_lines.append('\t  } }')
                out_lines.append('#endif')
            elif name == 'jobmod_54e4b59fdaf0_e2128_rc_spu_func_00004E50':
                out_lines.append('#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e2128_4E50(ctx), 1)) {')
                out_lines.append('\t    ctx->pc = 0x55B0; SPU_XFER(ctx, jobmod_54e4b59fdaf0_e2128_rc_spu_func_000055B0);')
                out_lines.append('\t}')
                out_lines.append('#endif')
            elif name == 'jobmod_54e4b59fdaf0_e2128_rc_spu_func_000050E8':
                out_lines.append('#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e2128_50E8(ctx), 1)) {')
                out_lines.append('\t    ctx->gpr[81] = ctx->gpr[108]; ctx->gpr[3] = spu_fsmbi(0x0);')
                out_lines.append('\t    if (ctx->gpr[111]._u32[0] == 0) { ctx->pc = 0x50CC; SPU_XFER(ctx, jobmod_54e4b59fdaf0_e2128_rc_spu_func_000050CC); }')
                out_lines.append('\t    ctx->pc = 0x4E9C; SPU_XFER(ctx, jobmod_54e4b59fdaf0_e2128_rc_spu_func_00004E9C);')
                out_lines.append('\t}')
                out_lines.append('#endif')
            elif name == 'jobmod_54e4b59fdaf0_e2128_rc_spu_func_00005040':
                out_lines.append('#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e2128_5040(ctx), 1)) {')
                out_lines.append('\t    if ((int32_t)ctx->gpr[107]._u32[0] > 9) { ctx->pc = 0x55B0; SPU_XFER(ctx, jobmod_54e4b59fdaf0_e2128_rc_spu_func_000055B0); }')
                out_lines.append('\t    if ((int32_t)ctx->gpr[88]._u32[0] > 0) { ctx->gpr[6] = spu_il(0); ctx->pc = 0x50E8; SPU_XFER(ctx, jobmod_54e4b59fdaf0_e2128_rc_spu_func_000050E8); }')
                out_lines.append('\t    ctx->gpr[81] = ctx->gpr[108]; ctx->gpr[3] = spu_fsmbi(0x0);')
                out_lines.append('\t    if (ctx->gpr[111]._u32[0] == 0) { ctx->pc = 0x50CC; SPU_XFER(ctx, jobmod_54e4b59fdaf0_e2128_rc_spu_func_000050CC); }')
                out_lines.append('\t    ctx->pc = 0x4E9C; SPU_XFER(ctx, jobmod_54e4b59fdaf0_e2128_rc_spu_func_00004E9C);')
                out_lines.append('\t}')
                out_lines.append('#endif')
            elif name == 'jobmod_54e4b59fdaf0_e2128_rc_spu_func_000052A8':
                out_lines.append('#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\t{ int _e2o = spu_nk_e2128_52A8(ctx);')
                out_lines.append('\t  if (__builtin_expect(_e2o >= 0, 1)) {')
                out_lines.append('\t      if (_e2o == 0) { ctx->pc = 0x5018; SPU_XFER(ctx, jobmod_54e4b59fdaf0_e2128_rc_spu_func_00005018); }')
                out_lines.append('\t      ctx->pc = 0x5308; SPU_XFER(ctx, jobmod_54e4b59fdaf0_e2128_rc_spu_func_00005308);')
                out_lines.append('\t  } }')
                out_lines.append('#endif')
            elif name == 'jobmod_c4539324c102_eBAC8_rc_spu_func_0000F650':
                out_lines.append('#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_eBAC8_F650(ctx), 1)) { SPU_RET(ctx); }')
                out_lines.append('#endif')
            elif name == 'jobmod_c4539324c102_eBAC8_rc_spu_func_0000F570':
                out_lines.append('#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_eBAC8_F570(ctx), 1)) { SPU_RET(ctx); }')
                out_lines.append('#endif')
            elif name == 'jobmod_c4539324c102_eBAC8_rc_spu_func_0000EDA0':
                out_lines.append('#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_eBAC8_EDA0(ctx), 1)) { ctx->pc = 0xEE28; SPU_XFER(ctx, jobmod_c4539324c102_eBAC8_rc_spu_func_0000EE28); }')
                out_lines.append('#endif')
            elif name == 'jobmod_2e6aac472eee_eC2C0_rc_spu_func_0000F620':
                out_lines.append('#if defined(__SSE4_1__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_eC2C0_F620(ctx), 1)) {')
                out_lines.append('\t    if (__builtin_expect(ctx->gpr[3]._u32[0] == 0u, 1)) { ctx->steps++; SPU_RET(ctx); }')
                out_lines.append('\t    ctx->pc = 0xF630; SPU_XFER(ctx, jobmod_2e6aac472eee_eC2C0_rc_spu_func_0000F630);')
                out_lines.append('\t}')
                out_lines.append('#endif')
            elif name == 'jobmod_2e6aac472eee_eC2C0_rc_spu_func_0000F8C0':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_eC2C0_F8C0(ctx), 1)) { ctx->pc = 0xFDE0; SPU_XFER(ctx, jobmod_2e6aac472eee_eC2C0_rc_spu_func_0000FDE0); }')
                out_lines.append('#endif')
            elif name == 'jobmod_0308a0f1346d_e4E10_rc_spu_func_000044B8':
                # Inject native 64x32 wave dispersion loop right before loc_000044B8 and jump to post-loop tail!
                patched = []
                in_hook = False
                tail_placed = False
                for bl in body_lines:
                    if not in_hook and bl.strip() == 'loc_000044B8:':
                        patched.append('\tif (__builtin_expect(spu_nk_e4E10_4498(ctx), 1)) {')
                        patched.append('\t    r80 = ctx->gpr[80]; r81 = ctx->gpr[81]; r88 = ctx->gpr[88]; r89 = ctx->gpr[89]; r90 = ctx->gpr[90]; r92 = ctx->gpr[92];')
                        patched.append('\t    goto _e4E10_44B8_tail;')
                        patched.append('\t}')
                        in_hook = True
                    patched.append(bl)
                    if not tail_placed and 'jobmod_0308a0f1346d_e4E10_rc_spu_func_00004498' in bl and 'SPU_XFER' in bl:
                        patched.append('_e4E10_44B8_tail:;')
                        tail_placed = True
                if in_hook and tail_placed:
                    body_lines = patched
            elif name == 'jobmod_0308a0f1346d_e4E10_rc_spu_func_00004844':
                # Inject native 64x64 Morton normal-map loop right before loc_00004844 and jump to post-loop tail!
                patched = []
                in_hook = False
                tail_placed = False
                for bl in body_lines:
                    if not in_hook and bl.strip() == 'loc_00004844:':
                        patched.append('\tif (__builtin_expect(spu_nk_e4E10_4810(ctx), 1)) {')
                        patched.append('\t    r17 = ctx->gpr[17]; r24 = ctx->gpr[24]; r25 = ctx->gpr[25]; r37 = ctx->gpr[37]; r94 = ctx->gpr[94]; r95 = ctx->gpr[95];')
                        patched.append('\t    goto _e4E10_4844_tail;')
                        patched.append('\t}')
                        in_hook = True
                    patched.append(bl)
                    if not tail_placed and 'jobmod_0308a0f1346d_e4E10_rc_spu_func_00004810' in bl and 'SPU_XFER' in bl:
                        patched.append('_e4E10_4844_tail:;')
                        tail_placed = True
                if in_hook and tail_placed:
                    body_lines = patched
            elif name == 'jobmod_0308a0f1346d_e4E10_rc_spu_func_00008670':
                out_lines.append('#if defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e4E10_8670(ctx), 1)) { SPU_RET(ctx); }')
                out_lines.append('#endif')
            elif name == 'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_000080B8':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e9D68_80B8(ctx), 1)) { SPU_RET(ctx); }')
                out_lines.append('#endif')
            elif name == 'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_00008248':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e9D68_8248(ctx), 1)) { SPU_RET(ctx); }')
                out_lines.append('#endif')
            elif name == 'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_00009C18':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e9D68_9C18(ctx), 1)) { SPU_RET(ctx); }')
                out_lines.append('#endif')
            elif name == 'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_0000C7A0':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e9D68_C7A0(ctx), 1)) { SPU_RET(ctx); }')
                out_lines.append('#endif')
            elif name == 'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_00007CC0':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e9D68_7CC0(ctx), 1)) { SPU_RET(ctx); }')
                out_lines.append('#endif')
            elif name == 'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_00006598':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e9D68_6598(ctx), 1)) { SPU_RET(ctx); }')
                out_lines.append('#endif')
            elif name == 'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_0000D170':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e9D68_D170(ctx), 1)) { SPU_RET(ctx); }')
                out_lines.append('#endif')
            elif name == 'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_00007F18':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e9D68_7F18(ctx), 1)) { SPU_RET(ctx); }')
                out_lines.append('#endif')
            elif name == 'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_0000D068':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e9D68_D068(ctx), 1)) { SPU_RET(ctx); }')
                out_lines.append('#endif')
            elif name == 'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_00005948':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e9D68_5948(ctx), 1)) { SPU_RET(ctx); }')
                out_lines.append('#endif')
            elif name == 'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_00005DE8':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e9D68_5DE8(ctx), 1)) { SPU_RET(ctx); }')
                out_lines.append('#endif')
            elif name == 'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_00009978':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_e9D68_9978(ctx), 1)) { SPU_RET(ctx); }')
                out_lines.append('#endif')
            elif name == 'jobmod_e8de8458194f_eDF40_rc_spu_func_00008140':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\tif (__builtin_expect(spu_nk_eDF40_8140(ctx), 1)) { SPU_RET(ctx); }')
                out_lines.append('#endif')
            elif name == 'jobmod_e8de8458194f_eDF40_rc_spu_func_00007298':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\t{ int _edrc = spu_nk_eDF40_7298(ctx); if (__builtin_expect(_edrc > 0, 1)) { if (_edrc == 1) { ctx->pc = 0x6510; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_00006510); } ctx->pc = 0x661C; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000661C); } }')
                out_lines.append('#endif')
            elif name == 'jobmod_e8de8458194f_eDF40_rc_spu_func_00007020':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\t{ int _edrc = spu_nk_eDF40_7020(ctx); if (__builtin_expect(_edrc > 0, 1)) { if (_edrc == 1) { ctx->pc = 0x6510; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_00006510); } ctx->pc = 0x661C; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000661C); } }')
                out_lines.append('#endif')
            elif name == 'jobmod_e8de8458194f_eDF40_rc_spu_func_0000B2C8':
                # Wave 29: 2-byte fast early-out BEFORE saving/restoring 13 LS stack quadwords (25.8% of w10!).
                # Exact match for rotqbyi(ls_read128(r6), 13) & 64 != 0 || rotqbyi(ls_read128(r7), 13) byte3 != 0
                # (SPU byte 0 of aligned quadword -> LSB of word 0 after rotqbyi(..., 13)).
                out_lines.append('\t{ uint8_t _b6 = ctx->ls[ctx->gpr[6]._u32[0] & 0x3FFF0u];')
                out_lines.append('\t  uint8_t _b7 = ctx->ls[ctx->gpr[7]._u32[0] & 0x3FFF0u];')
                out_lines.append('\t  if (__builtin_expect((_b6 & 0x40u) != 0u || _b7 != 0u, 1)) { SPU_RET(ctx); } }')
            elif name == 'jobmod_e8de8458194f_eDF40_rc_spu_func_00009838':
                # Wave 54C: exact same 2-byte fast early-out BEFORE saving/restoring 20 LS stack quadwords
                # (000102E0 -> 00009838 -> 000098E0 pure epilogue; 20.2% of heaviest SPURS worker TID 3879940!).
                out_lines.append('\t{ uint8_t _b6 = ctx->ls[ctx->gpr[6]._u32[0] & 0x3FFF0u];')
                out_lines.append('\t  uint8_t _b7 = ctx->ls[ctx->gpr[7]._u32[0] & 0x3FFF0u];')
                out_lines.append('\t  if (__builtin_expect((_b6 & 0x40u) != 0u || _b7 != 0u, 1)) { SPU_RET(ctx); } }')
            elif name == 'jobmod_e8de8458194f_eDF40_rc_spu_func_00009940':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\t{ int _edrc = spu_nk_eDF40_9940(ctx); if (__builtin_expect(_edrc > 0, 1)) { if (_edrc == 1) { ctx->pc = 0xA5C0; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000A5C0); } if (_edrc == 2) { ctx->pc = 0x9D18; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_00009D18); } if (_edrc == 3) { ctx->pc = 0xB1B8; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000B1B8); } ctx->pc = 0x9B70; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_00009B70); } }')
                out_lines.append('#endif')
            elif name == 'jobmod_e8de8458194f_eDF40_rc_spu_func_0000FC50':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\t{ int _edrc = spu_nk_eDF40_FC50_blood(ctx); if (__builtin_expect(_edrc > 0, 1)) { if (_edrc == 1) { ctx->pc = 0xF968; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000F968); } if (_edrc == 2) { ctx->pc = 0x101E8; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_000101E8); } ctx->pc = 0xFE38; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000FE38); } }')
                out_lines.append('#endif')
            elif name == 'jobmod_e8de8458194f_eDF40_rc_spu_func_00010318':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\t{ int _edrc = spu_nk_eDF40_10318_blood(ctx); if (__builtin_expect(_edrc > 0, 1)) { if (_edrc == 1) { ctx->pc = 0xF968; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000F968); } if (_edrc == 2) { ctx->pc = 0x101E8; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_000101E8); } if (_edrc == 3) { ctx->pc = 0xFE38; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000FE38); } if (_edrc == 4) { ctx->pc = 0xFC50; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000FC50); } } }')
                out_lines.append('#endif')
            elif name == 'jobmod_e8de8458194f_eDF40_rc_spu_func_000102E0':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\t{ int _edrc = spu_nk_eDF40_102E0_blood(ctx); if (__builtin_expect(_edrc > 0, 1)) { if (_edrc == 1) { ctx->pc = 0xF968; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000F968); } if (_edrc == 2) { ctx->pc = 0x101E8; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_000101E8); } if (_edrc == 3) { ctx->pc = 0xFE38; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000FE38); } if (_edrc == 4) { ctx->pc = 0xFC50; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000FC50); } } }')
                out_lines.append('#endif')
            elif name == 'jobmod_e8de8458194f_eDF40_rc_spu_func_0000FCA0':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\t{ int _edrc = spu_nk_eDF40_FCA0(ctx); if (__builtin_expect(_edrc > 0, 1)) { if (_edrc == 1) { ctx->pc = 0xFE38; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000FE38); } ctx->pc = 0xFC50; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000FC50); } }')
                out_lines.append('#endif')
            elif name == 'jobmod_e8de8458194f_eDF40_rc_spu_func_0000FE38':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\t{ int _edrc = spu_nk_eDF40_FE38(ctx); if (__builtin_expect(_edrc > 0, 1)) { if (_edrc == 1) { ctx->pc = 0x10318; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_00010318); } if (_edrc == 2) { ctx->pc = 0xFF40; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000FF40); } if (_edrc == 3) { ctx->pc = 0x102E0; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_000102E0); } ctx->pc = 0x10000; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_00010000); } }')
                out_lines.append('#endif')
            elif name == 'jobmod_e8de8458194f_eDF40_rc_spu_func_00010000':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\t{ int _edrc = spu_nk_eDF40_10000(ctx); if (__builtin_expect(_edrc > 0, 1)) { if (_edrc == 1) { ctx->pc = 0x10318; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_00010318); } ctx->pc = 0x102E0; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_000102E0); } }')
                out_lines.append('#endif')
            elif name == 'jobmod_e8de8458194f_eDF40_rc_spu_func_0000B398':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\t{ int _edrc = spu_nk_eDF40_B398(ctx); if (__builtin_expect(_edrc > 0, 1)) { if (_edrc == 1) { ctx->pc = 0xB498; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000B498); } if (_edrc == 2) { ctx->pc = 0xBD88; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000BD88); } ctx->pc = 0xBD60; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000BD60); } }')
                out_lines.append('#endif')
            elif name == 'jobmod_e8de8458194f_eDF40_rc_spu_func_00009450':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\t{ int _edrc = spu_nk_eDF40_9450(ctx); if (__builtin_expect(_edrc > 0, 1)) { if (_edrc == 1) { SPU_RET(ctx); } if (_edrc == 2) { ctx->pc = 0x9510; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_00009510); } ctx->pc = 0x94F0; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_000094F0); } }')
                out_lines.append('#endif')
            elif name == 'jobmod_e8de8458194f_eDF40_rc_spu_func_00005DE8':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\t{ int _edrc = spu_nk_eDF40_5DE8(ctx); if (__builtin_expect(_edrc > 0, 1)) { if (_edrc == 1) { ctx->pc = 0x6154; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_00006154); } if (_edrc == 2) { ctx->pc = 0x63B8; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_000063B8); } ctx->pc = 0x5EA0; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_00005EA0); } }')
                out_lines.append('#endif')
            elif name == 'jobmod_e8de8458194f_eDF40_rc_spu_func_000063D8':
                out_lines.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                out_lines.append('\t{ int _edrc = spu_nk_eDF40_63D8(ctx); if (__builtin_expect(_edrc > 0, 1)) { if (_edrc == 1) { ctx->pc = 0x661C; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_0000661C); } ctx->pc = 0x6510; SPU_XFER(ctx, jobmod_e8de8458194f_eDF40_rc_spu_func_00006510); } }')
                out_lines.append('#endif')
            elif name == 'jobmod_e8de8458194f_eDF40_rc_spu_func_0000FD68':
                # Wave 22: replace 32-step bit-by-bit software division loop for (r89+1)/3, (r89+1)%3 with native div/mod
                patched = []
                in_div = False
                done_div = False
                for bl in body_lines:
                    if not in_div and bl.strip() == 'loc_0000FD68:':
                        patched.append('\tif (__builtin_expect(ctx->gpr[80]._u32[0] == 3u, 1)) {')
                        patched.append('\t    int32_t _num = (int32_t)(ctx->gpr[89]._u32[0] + 1u);')
                        patched.append('\t    r7  = spu_make_preferred_u32((uint32_t)(_num / 3));')
                        patched.append('\t    r94 = spu_make_preferred_u32((uint32_t)(_num % 3));')
                        patched.append('\t    goto _eDF40_FD68_after_div;')
                        patched.append('\t}')
                        in_div = True
                    patched.append(bl)
                    if not done_div and 'r7 = spu_selb(r7, r15, r17);' in bl:
                        patched.append('_eDF40_FD68_after_div:;')
                        done_div = True
                if in_div and done_div:
                    body_lines = patched
            out_lines.extend(body_lines)
            out_lines.append('}')
        else:
            # Ineligible (spu_ibf_top etc.): preserve structure verbatim + safe shufb specialization
            # + Wave 16b: lower constant-target bid/bie SPU_IBF_SITE (e.g. eDF40 FFA8/FFB8) to direct SPU_XFER!
            opt_b = optimize_shufb_lines(fn['body'], stats)
            if is_jobmod:
                btxt_in = '\n'.join(opt_b)
                if 'SPU_IBF_SITE(' in btxt_in and 'goto ' not in btxt_in.replace('goto spu_ibf_top;', ''):
                    m_ibf = re.search(r'(ctx->int_enable\s*=\s*([01]);\s*)(SPU_IBF_SITE\(ctx,\s*(\d+),[^\n]+)', btxt_in)
                    if m_ibf:
                        ie_val = int(m_ibf.group(2))
                        kreg = int(m_ibf.group(4))
                        # Find the last assignment to r<kreg> before the SPU_IBF_SITE
                        pre = btxt_in[:m_ibf.start()]
                        assigns = re.findall(r'\br%d\s*=\s*([^;]+);' % kreg, pre)
                        if assigns:
                            m_ila = re.match(r'^spu_ila\((0x[0-9A-Fa-f]+|\d+)\)$', assigns[-1].strip())
                            if m_ila:
                                tgt_pc = int(m_ila.group(1), 0) & 0x3FFFF
                                tgt_fn = fn_by_pc.get(tgt_pc)
                                if tgt_fn and tgt_fn['name'] != name:
                                    if ie_val == 0:
                                        repl = 'ctx->int_enable = 0; { ctx->pc = 0x%Xu; SPU_XFER(ctx, %s); }' % (tgt_pc, tgt_fn['name'])
                                    else:
                                        repl = ('ctx->int_enable = 1; if (__builtin_expect((ctx->event_status & ctx->event_mask) == 0u, 1)) '
                                                '{ ctx->pc = 0x%Xu; SPU_XFER(ctx, %s); } %s' % (tgt_pc, tgt_fn['name'], m_ibf.group(3)))
                                    opt_b = (btxt_in[:m_ibf.start()] + repl + btxt_in[m_ibf.end():]).split('\n')
                                    stats['const_ibf_lowered'] += 1
            if name == 'jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_0000D674':
                patched_d = []
                hooked_d = False
                for bl in opt_b:
                    patched_d.append(bl)
                    if not hooked_d and bl.strip() == 'spu_ibf_top: ;':
                        patched_d.append('#if defined(__SSE4_1__) && defined(__FMA__) && defined(SPU__FSIMD) && SPU__FSIMD')
                        patched_d.append('\tspu_nk_e9D68_D674(ctx);')
                        patched_d.append('\tSPU_IBF_SITE(ctx, 84, 0xD674u, jobmod_6cbbde2f1bfc_e9D68_rc_spu_func_0000D674, s_ibf_c[21], jobmod_6cbbde2f1bfc_e9D68_ibf_find) ctx->pc = ctx->gpr[84]._u32[0]; g_spu_trampoline_fn = spu_indirect_branch; return;')
                        patched_d.append('#endif')
                        hooked_d = True
                if hooked_d:
                    opt_b = patched_d
            out_lines.append(fn['header'])
            out_lines.extend(opt_b)
            out_lines.append('}')

    if is_jobmod:
        out_lines = upgrade_ibf_find_to_lut(out_lines, stats)

    # Wave 22: global MFC channel inliner across ALL functions (including bid/bie/spu_ibf_top blocks!)
    # Eliminates millions of out-of-line spu_wrch / spu_rdch calls (10.6% of w0, 6.0% of w10!).
    _re_wr_mfc = re.compile(
        r'^(\s*)spu_wrch\(ctx,\s*(MFC_LSA|MFC_EAH|MFC_EAL|MFC_Size|MFC_TagID|MFC_WrTagMask|MFC_WrTagUpdate|16|17|18|19|20|22|23),\s*([^;]+?)\);\s*$'
    )
    _re_rd_mfc = re.compile(
        r'^(\s*)([A-Za-z_][A-Za-z0-9_>\-\[\]]*)\s*=\s*spu_rdch\(ctx,\s*(MFC_RdTagStat|MFC_RdAtomicStat|MFC_RdTagMask|24|27|12)\);\s*$'
    )
    _wr_map = {
        'MFC_LSA': 'ctx->mfc_lsa = (%s)._u32[0];',
        '16': 'ctx->mfc_lsa = (%s)._u32[0];',
        'MFC_EAH': 'ctx->mfc_eah = (%s)._u32[0];',
        '17': 'ctx->mfc_eah = (%s)._u32[0];',
        'MFC_EAL': 'ctx->mfc_eal = (%s)._u32[0];',
        '18': 'ctx->mfc_eal = (%s)._u32[0];',
        'MFC_Size': 'ctx->mfc_size = (%s)._u32[0];',
        '19': 'ctx->mfc_size = (%s)._u32[0];',
        'MFC_TagID': 'ctx->mfc_tag = (%s)._u32[0] & 0x1Fu;',
        '20': 'ctx->mfc_tag = (%s)._u32[0] & 0x1Fu;',
        'MFC_WrTagMask': 'ctx->mfc_tag_mask = (%s)._u32[0];',
        '22': 'ctx->mfc_tag_mask = (%s)._u32[0];',
    }
    _rd_map = {
        'MFC_RdTagStat': 'ctx->mfc_tag_status',
        '24': 'ctx->mfc_tag_status',
        'MFC_RdAtomicStat': 'ctx->atomic_stat',
        '27': 'ctx->atomic_stat',
        'MFC_RdTagMask': 'ctx->mfc_tag_mask',
        '12': 'ctx->mfc_tag_mask',
    }
    inlined_ch = 0
    for idx in range(len(out_lines)):
        ln = out_lines[idx]
        if 'spu_wrch(' in ln:
            m = _re_wr_mfc.match(ln)
            if m:
                ind, ch, arg = m.group(1), m.group(2), m.group(3).strip()
                if ch in ('MFC_WrTagUpdate', '23'):
                    out_lines[idx] = (
                        '%sif (__builtin_expect((ctx->list_stall_mask | (ctx->event_mask & 1u)) == 0u, 1)) '
                        'ctx->mfc_tag_status = ctx->mfc_tag_mask; else spu_wrch(ctx, MFC_WrTagUpdate, %s);'
                        % (ind, arg)
                    )
                else:
                    out_lines[idx] = ind + (_wr_map[ch] % arg)
                inlined_ch += 1
        elif 'spu_rdch(' in ln:
            m = _re_rd_mfc.match(ln)
            if m:
                ind, dst, ch = m.group(1), m.group(2), m.group(3)
                out_lines[idx] = '%s%s = spu_make_preferred_u32(%s);' % (ind, dst, _rd_map[ch])
                inlined_ch += 1
    stats['global_mfc_ch_inlined'] = inlined_ch

    header_comment = '/* POST-OPTIMIZED by ps3recomp/tools/spu_superopt.py (Wave 22: native VMs + global MFC ch inline + DMA leaves + O(1) IBF LUT + liveness + shufb) */\n'
    return header_comment + '\n'.join(out_lines), stats


def main():
    args = sys.argv[1:]
    show_stats = '--stats' in args
    enable_merge = '--no-merge' not in args
    max_sb = 48
    pos = []
    i = 0
    while i < len(args):
        if args[i] == '--max-sb' and i + 1 < len(args):
            max_sb = int(args[i + 1])
            i += 2
        elif args[i].startswith('--'):
            i += 1
        else:
            pos.append(args[i])
            i += 1
    if len(pos) != 2:
        print('Usage: spu_superopt.py <in.c> <out.c> [--stats] [--max-sb N] [--no-merge]', file=sys.stderr)
        sys.exit(2)
    in_path, out_path = pos
    src = open(in_path, encoding='utf-8', errors='surrogateescape').read()
    dst, stats = transform_file(src, max_sb=max_sb, enable_merge=enable_merge)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    open(out_path, 'w', encoding='utf-8', errors='surrogateescape', newline='\n').write(dst)
    if show_stats:
        tag = os.path.basename(os.path.dirname(os.path.abspath(in_path)))
        print('[spu_superopt] %-30s exact_ret=%d leaves=%d fast_calls=%d ret_elided=%d/%d xfer_elided=%d/%d loads_elided=%d/%d dse=%d peep=%d shufb=%d/%d/%d' % (
            tag,
            stats['exact_ret_funcs'], stats['pure_leaves'], stats['leaf_calls_fast'],
            stats['ret_spills_elided'], stats['ret_spills_elided'] + stats['ret_spills_kept'],
            stats['xfer_spills_elided'], stats['xfer_spills_elided'] + stats['xfer_spills_kept'],
            stats['entry_loads_elided'], stats['entry_loads_elided'] + stats['entry_loads_kept'],
            stats['dead_stores_elided'], stats['peepholes'] + stats['peephole_noop'],
            stats['shufb_splat'], stats['shufb_const'], stats['shufb_same'],
        ))


if __name__ == '__main__':
    main()
