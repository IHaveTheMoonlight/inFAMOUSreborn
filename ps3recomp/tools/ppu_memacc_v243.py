#!/usr/bin/env python3
"""v243A ppu_memacc_v243.py -- lean guest-memory accessor twins for lifted PPU functions (v243).

usage: python ppu_memacc_v243.py <in.cpp> <out.cpp> --list=<names.txt> --hdr=<ppu_memory_v243.h> [--mode=ab|all] [--stats]
       (in.cpp may equal out.cpp: the file is read completely before it is written)

Runs AFTER ppu_regcache(_v241).py on its output (CMake PORT_PPU_MEMLEAN=AB). For every function named in the list
(one base name func_XXXXXXXX per line, '#' comments; if the TU has a v241B twin func_X__n, that copy is the one the
shipping dispatcher runs and is the one twinned) it emits
    F__v243m  = the same body with the guest accessors bound to the lean helpers of ppu_memory_v243.h,
    F__v243l  = the unchanged body,
    F         = dispatcher: V243A_PICK() ? F__v243m : F__v243l   (g_v243a_sel, spu_coherency.c; it calls
                v243a_lean_try() while the decision is still pending).
Every other line of the TU is copied unchanged. Both twins are renamed, i.e. both lose their PGO profile (fair in-run
A/B). With --mode=all the selected function is instead rewritten in place: it keeps its original symbol and PGO
profile, has no twin and pays no dispatcher branch/call. The executable must call v243a_lean_require() before the
first guest instruction in that mode. The lean helpers are only valid in the runtime's standard fast mode.
"""
import sys, re

ACC = ['vm_read8', 'vm_read16', 'vm_read32', 'vm_read64', 'vm_write8', 'vm_write16', 'vm_write32', 'vm_write64', 'ppu_stvx16']
LEAN_ON = ['#pragma push_macro("%s")' % n for n in ACC] + ['#undef %s' % n for n in ACC] + [
    '#define vm_read8(a)  ppu__ld8L(PPU_VMB, (a))', '#define vm_read16(a) ppu__ld16L(PPU_VMB, (a))',
    '#define vm_read32(a) ppu__ld32L(PPU_VMB, (a))', '#define vm_read64(a) ppu__ld64L(PPU_VMB, (a))',
    '#define vm_write8(a, v)  ppu__st8L(PPU_VMB, (a), (v))', '#define vm_write16(a, v) ppu__st16L(PPU_VMB, (a), (v))',
    '#define vm_write32(a, v) ppu__st32L(PPU_VMB, (a), (v))', '#define vm_write64(a, v) ppu__st64L(PPU_VMB, (a), (v))',
    '#define ppu_stvx16(ea, src) ppu__stvx16L(PPU_VMB, (ea), (src))']
LEAN_OFF = ['#pragma pop_macro("%s")' % n for n in ACC]

ACC_RX = re.compile(r'\b(?:vm_(?:read|write)(?:8|16|32|64)|ppu_stvx16)\b')
BLOCK_COMMENT_RX = re.compile(r'/\*.*?\*/')
LINE_COMMENT_RX = re.compile(r'//[^\n]*')
NON_FUNC_DEF_RX = re.compile(r'^(?:extern\s+"C"\s+)?(?:static\s+|inline\s+)*[A-Za-z_][\w\s\*&:<>]*\s+(?!func_[0-9A-Fa-z_]+\s*\()[A-Za-z_]\w*\s*\([^;]*\)\s*(?:\{|$)')
SIG_RX = re.compile(r'^void (func_[0-9A-Fa-z_]+)\((ppu_context\*(?:\s+__restrict)?\s+ctx)\)\s*\{(.*)$')


CTX_RESTRICT_RX = re.compile(r'\bppu_context\s*\*\s*__restrict\s+ctx\b')


def _ctx_restrict(params):
    """Strip any __restrict from `ctx` (do NOT emit __restrict on ppu_context*).
    Lifted PPU functions alias `ctx` through TLS `g_active_ctx` (e.g. ppu_stwcx32
    reads `g_active_ctx->reserve_addr` without taking `ctx`), so `__restrict`
    causes LLVM DSE to delete `ctx->reserve_addr = ea;` before `ppu_stwcx32`."""
    p = params.strip()
    if '__restrict' not in p:
        return p
    if 'ppu_context* __restrict ctx' in p:
        return p.replace('ppu_context* __restrict ctx', 'ppu_context* ctx', 1)
    return CTX_RESTRICT_RX.sub('ppu_context* ctx', p, count=1)


def _count_accessors(body_lines):
    """Count real guest-memory accessor references in body_lines (ignoring comments)."""
    cnt = 0
    for l in body_lines:
        if 'vm_' not in l and 'ppu_stvx16' not in l:
            continue
        code = l
        if '/*' in code:
            code = BLOCK_COMMENT_RX.sub('', code)
        if '//' in code:
            code = LINE_COMMENT_RX.sub('', code)
        if 'vm_' in code or 'ppu_stvx16' in code:
            cnt += len(ACC_RX.findall(code))
    return cnt


def _find_fn_end(lines, start_idx):
    j = start_idx + 1
    n = len(lines)
    while j < n and not lines[j].startswith('}'):
        j += 1
    if j >= n:
        raise SystemExit('ppu_memacc_v243: unterminated function at line %d' % (start_idx + 1))
    return j


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        raise SystemExit('usage: ppu_memacc_v243.py <in.cpp> <out.cpp> --list=<names.txt> --hdr=<hdr> [--mode=ab|all] [--stats]')
    src, dst = a[0], a[1]
    opts = dict(x.split('=', 1) if '=' in x else (x, '1') for x in a[2:])
    mode = opts.get('--mode', 'ab').lower()
    if mode not in ('ab', 'all'):
        raise SystemExit('ppu_memacc_v243: --mode must be ab or all (got %r)' % mode)
    names = set()
    all_funcs = False
    with open(opts['--list'], encoding='utf-8', errors='replace') as fh:
        for ln in fh:
            ln = ln.split('#', 1)[0].strip()
            if ln == '*': all_funcs = True
            elif ln: names.add(ln.split()[0])
    hdr = opts['--hdr'].replace('\\', '/')
    # Preserve raw single-byte latin-1 content verbatim (matches ppu_regcache_v241.py)
    with open(src, 'r', encoding='latin-1', newline='') as fh:
        raw = fh.read()
    L = raw.replace('\r\n', '\n').split('\n')
    defs = {}
    for i, l in enumerate(L):
        if l.startswith('void func_'):
            m = SIG_RX.match(l)
            if m:
                defs[m.group(1)] = i
    if all_funcs and mode == 'all':
        o = []; inc_done = False; lean_on = False; nt = 0; skipped_nomem = 0; sites = 0
        i = 0; n_lines = len(L)
        while i < n_lines:
            l = L[i]
            if not inc_done and l.startswith('#include "ppu_recomp.h"'):
                o.append(l); o.append('#include "%s"   /* v243A ppu_memacc_v243.py (ALL funcs) */' % hdr)
                inc_done = True; i += 1; continue
            if l.startswith('void func_'):
                m = SIG_RX.match(l)
                if m and not ('}' in l and l.rstrip().endswith('}')):
                    j = _find_fn_end(L, i)
                    body = L[i + 1:j + 1]
                    ac = _count_accessors(body)
                    if ac > 0:
                        if not inc_done:
                            raise SystemExit('ppu_memacc_v243: no #include "ppu_recomp.h" line before function in ' + src)
                        if not lean_on:
                            o.extend(LEAN_ON)
                            lean_on = True
                        rparams = _ctx_restrict(m.group(2))
                        o.append(l.replace(m.group(2), rparams, 1))
                        o.extend(body)
                        nt += 1; sites += ac
                    else:
                        if lean_on:
                            o.extend(LEAN_OFF)
                            lean_on = False
                        o.append(l)
                        o.extend(body)
                        skipped_nomem += 1
                    i = j + 1; continue
            # Close LEAN_OFF before any non-lifted C/C++ helper function definition
            if lean_on and l and l[0] not in (' ', '\t', '#', '/', '}') and '(' in l and not l.startswith('void func_') and NON_FUNC_DEF_RX.match(l):
                o.extend(LEAN_OFF)
                lean_on = False
            o.append(l); i += 1
        if lean_on:
            o.extend(LEAN_OFF)
        if nt and not inc_done:
            raise SystemExit('ppu_memacc_v243: no #include "ppu_recomp.h" line in ' + src)
        with open(dst, 'w', encoding='latin-1', newline='\n') as fh:
            fh.write('\n'.join(o))
        if '--stats' in opts:
            print('%s: v243A memlean ALL-TU direct bodies %d functions (%d sites, %d accessor-free skipped)' %
                  (src, nt, sites, skipped_nomem))
        return
    targets = set()
    if all_funcs:
        for fn, idx in defs.items():
            if L[idx].rstrip().endswith('}'):
                continue
            if fn.endswith('__o') and (fn[:-3] + '__n') in defs:
                continue
            if (fn + '__n') in defs and not L[defs[fn + '__n']].rstrip().endswith('}'):
                continue
            targets.add(fn)
    else:
        for n in names:
            nn = n + '__n'
            if nn in defs and not L[defs[nn]].rstrip().endswith('}'):
                targets.add(nn)
            elif n in defs and not L[defs[n]].rstrip().endswith('}'):
                targets.add(n)
    o = []; inc_done = False; nt = 0; skipped_nomem = 0; sites = 0
    i = 0; n_lines = len(L)
    while i < n_lines:
        l = L[i]
        if not inc_done and l.startswith('#include "ppu_recomp.h"'):
            o.append(l); o.append('#include "%s"   /* v243A ppu_memacc_v243.py */' % hdr); inc_done = True; i += 1; continue
        if l.startswith('void func_'):
            m = SIG_RX.match(l)
            if m and m.group(1) in targets and not ('}' in l and l.rstrip().endswith('}')):
                j = _find_fn_end(L, i)
                name = m.group(1); params = _ctx_restrict(m.group(2)); tail = m.group(3)
                body = L[i + 1:j + 1]
                ac = _count_accessors(body)
                if ac == 0:
                    o.append(l); o.extend(body)
                    skipped_nomem += 1; i = j + 1; continue
                if not inc_done:
                    raise SystemExit('ppu_memacc_v243: no #include "ppu_recomp.h" line before function in ' + src)
                o.extend(LEAN_ON)
                if mode == 'all':
                    note = tail if tail.strip() else '   /* v245 direct lean guest accessors */'
                    o.append('void %s(%s) {%s' % (name, params, note))
                    o.extend(body)
                    o.extend(LEAN_OFF)
                    nt += 1; sites += ac; i = j + 1; continue
                o.append('void %s__v243m(%s) {%s' % (name, params, tail)); o.extend(body)
                o.extend(LEAN_OFF)
                o.append('void %s__v243l(%s) {%s' % (name, params, tail)); o.extend(body)
                o.append('void %s(%s) { if (V243A_PICK()) %s__v243m(ctx); else { if (g_v243a_sel < 0) v243a_lean_try(); %s__v243l(ctx); } }   /* v243A */'
                         % (name, params, name, name))
                nt += 1; sites += ac; i = j + 1; continue
        o.append(l); i += 1
    if nt and not inc_done:
        raise SystemExit('ppu_memacc_v243: no #include "ppu_recomp.h" line in ' + src)
    # forward declarations of the renamed twins are not needed: each is defined before its dispatcher
    with open(dst, 'w', encoding='latin-1', newline='\n') as fh:
        fh.write('\n'.join(o))
    if '--stats' in opts:
        print('%s: v243A memlean %s %d of %s (%d sites, %d accessor-free skipped)' %
              (src, 'direct bodies' if mode == 'all' else 'twins', nt,
               'ALL' if all_funcs else '%d listed' % len(names), sites, skipped_nomem))

if __name__ == '__main__':
    main()
