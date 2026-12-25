/*
 * spu_e9D68_vm.h — Native SSE4.1/AVX2/FMA accelerators for e9D68 (Sony Edge-Anim SPU).
 *
 * Replaces the hottest Edge-Anim kernels & bytecode dispatcher in jobmod_6cbbde2f1bfc_e9D68:
 *   1. spu_nk_e9D68_80B8 (0x80B8 -> 0x8180): 4x4 SoA matrix * 3x4 parent transform
 *   2. spu_nk_e9D68_8248 (0x8248 -> 0x8340): 4x4 SoA * 3x4 joint * 3x4 parent + transpose
 *   3. spu_nk_e9D68_9C18 (0x9C18 -> 0x9D40): Local-to-world skeleton hierarchy FK walk
 *   4. spu_nk_e9D68_C7A0 (0xC7A0 -> 0xC880): 4-lane cubic spline curve evaluator & blend
 *   5. spu_nk_e9D68_D674 (0xD674)          : Native bytecode dispatcher + super-dispatch loop
 *   6. spu_nk_e9D68_7CC0 (0x7CC0 -> 0x7D00): Joint bitmask scan & table pack (35.4M PGO!)
 *   7. spu_nk_e9D68_6598 (0x6598 -> 0x6600): Op  8 — 128B-stride LS copy (4.8M PGO, AVX2!)
 *   8. spu_nk_e9D68_D170 (0xD170 -> 0xD200): Op 10 — masked 128B-stride copy (1.8M PGO)
 *   9. spu_nk_e9D68_7F18 (0x7F18 -> 0x7F80): Op 37 — clz-skip masked 64B reverse copy (1.6M PGO)
 *  10. spu_nk_e9D68_D068 (0xD068 -> 0xD0C0): Op 45 — 2-joint gather & interleave (1.8M PGO)
 *  11. spu_nk_e9D68_5948 (0x5948 -> 0x59C0): Op 22 — packed vec/scale decompress (3.1M PGO)
 *  12. spu_nk_e9D68_5DE8 (0x5DE8 -> 0x5E80): Op 24 — quantized quat decompress (5.9M PGO)
 *  13. spu_nk_e9D68_9978 (0x9978 -> 0x9A40): Op 16 — 4-lane quat SLERP / blend (4.9M PGO)
 *
 * Wave 32 optimizations:
 *   - Accelerates the #1..#12 hottest remaining lifted functions in ovl 209 (e9D68, 100% of w2)
 *   - Expands spu_nk_e9D68_D674 super-dispatch mask from 5 opcodes to 12 opcodes
 *     {8, 10, 16, 22, 24, 37, 40, 45, 49, 55, 56, 61}, eliminating millions of IBF round-trips
 *   - Atomic guards: every `return 0` leaves LS, GPRs, PC, and steps completely untouched
 *
 * 100% cross-vendor portable (SSE4.1 + FMA3, optional AVX2 guarded by #ifdef __AVX2__).
 * 100.000% bit-exact with lifted e9D68 under live SPU MXCSR (FZ+DAZ+RTZ).
 */
#ifndef PS3RECOMP_SPU_E9D68_VM_H
#define PS3RECOMP_SPU_E9D68_VM_H

#include "spu_context.h"
#include "spu_helpers.h"
#include "spu_helpers_vec.h"
#include <string.h>

#if defined(__SSE4_1__) && defined(__FMA__)
#include <immintrin.h>

static inline __attribute__((always_inline)) __m128i e9_bswap_mask(void) {
    return _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
}

/* Load 16-byte big-endian SPU LS quadword into __m128 (lane 0 = SPU w0 ... lane 3 = SPU w3),
 * with SPU extended-range float clamp (spu__xfq) applied once on load. */
static inline __attribute__((always_inline)) __m128 e9_ls_ld_f(const uint8_t* __restrict ls, uint32_t addr) {
    __m128i raw = _mm_load_si128((const __m128i*)(ls + (addr & 0x3FFF0u)));
    return spu__xfq(_mm_castsi128_ps(_mm_shuffle_epi8(raw, e9_bswap_mask())));
}

/* Raw 16-byte big-endian SPU LS load without float clamping (for bit-copy / integer). */
static inline __attribute__((always_inline)) __m128i e9_ls_ld_i(const uint8_t* __restrict ls, uint32_t addr) {
    __m128i raw = _mm_load_si128((const __m128i*)(ls + (addr & 0x3FFF0u)));
    return _mm_shuffle_epi8(raw, e9_bswap_mask());
}

/* Raw 16-byte LS quadword load (stays in big-endian byte order for pure bit copies). */
static inline __attribute__((always_inline)) __m128i e9_ls_ld_raw(const uint8_t* __restrict ls, uint32_t addr) {
    return _mm_load_si128((const __m128i*)(ls + (addr & 0x3FFF0u)));
}

/* Load a single big-endian uint32 from LS (word 0 of aligned quadword) with spu__xfq clamp. */
static inline __attribute__((always_inline)) uint32_t e9_ls_ld_be32(const uint8_t* __restrict ls, uint32_t addr) {
    uint32_t v;
    memcpy(&v, ls + (addr & 0x3FFF0u), 4);
    return __builtin_bswap32(v);
}

/* Store __m128 into 16-byte big-endian SPU LS quadword. */
static inline __attribute__((always_inline)) void e9_ls_st_f(uint8_t* __restrict ls, uint32_t addr, __m128 v) {
    __m128i be = _mm_shuffle_epi8(_mm_castps_si128(v), e9_bswap_mask());
    _mm_store_si128((__m128i*)(ls + (addr & 0x3FFF0u)), be);
}

static inline __attribute__((always_inline)) void e9_ls_st_i(uint8_t* __restrict ls, uint32_t addr, __m128i v) {
    _mm_store_si128((__m128i*)(ls + (addr & 0x3FFF0u)), _mm_shuffle_epi8(v, e9_bswap_mask()));
}

static inline __attribute__((always_inline)) void e9_ls_st_raw(uint8_t* __restrict ls, uint32_t addr, __m128i v) {
    _mm_store_si128((__m128i*)(ls + (addr & 0x3FFF0u)), v);
}

/* Exact 4x4 float transpose matching e9D68's 0xE490 / 0xE500 / fsmbi(0xFF) sequence:
 *   r0 = {a0, b0, c0, d0}, r1 = {a1, b1, c1, d1}, r2 = {a2, b2, c2, d2}, r3 = {a3, b3, c3, d3} */
static inline __attribute__((always_inline)) void e9_transpose4(
    __m128 a, __m128 b, __m128 c, __m128 d,
    __m128* o0, __m128* o1, __m128* o2, __m128* o3)
{
    __m128 t0 = _mm_unpacklo_ps(a, b); /* a0, b0, a1, b1 */
    __m128 t1 = _mm_unpackhi_ps(a, b); /* a2, b2, a3, b3 */
    __m128 t2 = _mm_unpacklo_ps(c, d); /* c0, d0, c1, d1 */
    __m128 t3 = _mm_unpackhi_ps(c, d); /* c2, d2, c3, d3 */
    *o0 = _mm_movelh_ps(t0, t2);       /* a0, b0, c0, d0 */
    *o1 = _mm_movehl_ps(t2, t0);       /* a1, b1, c1, d1 */
    *o2 = _mm_movelh_ps(t1, t3);       /* a2, b2, c2, d2 */
    *o3 = _mm_movehl_ps(t3, t1);       /* a3, b3, c3, d3 */
}

static inline __attribute__((always_inline)) uint32_t e9_rotl32(uint32_t v, unsigned s) {
    return (v << s) | (v >> (32u - s));
}

/* Branchless 128-bit SSE verify for e9D68 rodata shuffle masks at 0xE490 and 0xE500
 * (and optionally 0xE550). Single ptest branch. */
static inline __attribute__((always_inline)) int e9_check_rodata(const uint8_t* ls, int check_e550) {
    static const uint8_t k_e490[16] = {
        0x00,0x01,0x02,0x03, 0x10,0x11,0x12,0x13, 0x04,0x05,0x06,0x07, 0x14,0x15,0x16,0x17
    };
    static const uint8_t k_e500[16] = {
        0x08,0x09,0x0A,0x0B, 0x0C,0x0D,0x0E,0x0F, 0x10,0x11,0x12,0x13, 0x14,0x15,0x16,0x17
    };
    static const uint8_t k_e550[16] = {
        0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80, 0x0C,0x0D,0x0E,0x0F
    };
    __m128i d = _mm_or_si128(
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE490u)), _mm_loadu_si128((const __m128i*)k_e490)),
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE500u)), _mm_loadu_si128((const __m128i*)k_e500)));
    if (check_e550) {
        d = _mm_or_si128(d,
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE550u)), _mm_loadu_si128((const __m128i*)k_e550)));
    }
    return _mm_testz_si128(d, d);
}

/* Verify 0xE490, 0xE500, and 0xE810 ({0,1,2,3} big-endian) for C7A0/C880. */
static inline __attribute__((always_inline)) int e9_check_rodata_c7a0(const uint8_t* ls) {
    static const uint8_t k_e490[16] = {
        0x00,0x01,0x02,0x03, 0x10,0x11,0x12,0x13, 0x04,0x05,0x06,0x07, 0x14,0x15,0x16,0x17
    };
    static const uint8_t k_e500[16] = {
        0x08,0x09,0x0A,0x0B, 0x0C,0x0D,0x0E,0x0F, 0x10,0x11,0x12,0x13, 0x14,0x15,0x16,0x17
    };
    static const uint8_t k_e810[16] = {
        0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x01, 0x00,0x00,0x00,0x02, 0x00,0x00,0x00,0x03
    };
    __m128i d = _mm_or_si128(
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE490u)), _mm_loadu_si128((const __m128i*)k_e490)),
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE500u)), _mm_loadu_si128((const __m128i*)k_e500)));
    d = _mm_or_si128(d,
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE810u)), _mm_loadu_si128((const __m128i*)k_e810)));
    return _mm_testz_si128(d, d);
}

/* ============================================================================
 * Kernel 1: e9D68::000080B8 -> 00008180
 *   Transforms K 4x4 SoA matrices by a constant 3x4 matrix M.
 *   Returns 1 if handled (ctx->pc set to return addr), 0 to fall back to lifted.
 * ============================================================================ */
__attribute__((noinline)) static int spu_nk_e9D68_80B8_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata(ls, 0), 0)) return 0;

    int32_t K = (int32_t)r3_in._u32[0] >> 16;
    if (__builtin_expect(K < 1 || K > 2048, 0)) return 0;

    u128 r5 = spu_rotqbyi(r3_in, 2);
    u128 r7 = spu_rotqbyi(r3_in, 4);
    uint32_t src_addr = (spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0]) & 0x3FFF0u;
    uint32_t mat_addr = (spu_andhi(r5,    -16)._u32[0] + spu_rotqby(r4_in, r5)._u32[0])    & 0x3FFF0u;
    uint32_t dst_addr = (spu_andhi(r7,    -16)._u32[0] + spu_rotqby(r4_in, r7)._u32[0])    & 0x3FFF0u;

    uint32_t span = (uint32_t)K * 64u;
    if (__builtin_expect(src_addr + span > 0x40000u || dst_addr + span > 0x40000u, 0)) return 0;
    if (dst_addr != src_addr && dst_addr < src_addr + span && src_addr < dst_addr + span) return 0;
    if (dst_addr < mat_addr + 48u && mat_addr < dst_addr + span) return 0;

    __m128 m0 = e9_ls_ld_f(ls, mat_addr + 0u);
    __m128 m1 = e9_ls_ld_f(ls, mat_addr + 16u);
    __m128 m2 = e9_ls_ld_f(ls, mat_addr + 32u);
    __m128 m3 = _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f);
    __m128 c0, c1, c2, c3;
    e9_transpose4(m0, m1, m2, m3, &c0, &c1, &c2, &c3);

    const __m128 ones = _mm_set1_ps(1.0f);

    for (int32_t i = 0; i < K; i++) {
        uint32_t si = src_addr + (uint32_t)i * 64u;
        uint32_t di = dst_addr + (uint32_t)i * 64u;

        __m128 v0 = e9_ls_ld_f(ls, si + 0u);
        __m128 v1 = e9_ls_ld_f(ls, si + 16u);
        __m128 v2 = e9_ls_ld_f(ls, si + 32u);
        __m128 v3 = e9_ls_ld_f(ls, si + 48u);

        __m128 s = _mm_blend_ps(v3, ones, 0x8);
        __m128 a = _mm_mul_ps(v0, s);
        __m128 b = _mm_mul_ps(s, v1);
        __m128 c = _mm_mul_ps(s, v2);

        __m128 o0 = _mm_fmadd_ps(c2, _mm_shuffle_ps(c, c, 0x00),
                    _mm_fmadd_ps(c1, _mm_shuffle_ps(b, b, 0x00),
                                 _mm_mul_ps(c0, _mm_shuffle_ps(a, a, 0x00))));
        __m128 o1 = _mm_fmadd_ps(c2, _mm_shuffle_ps(c, c, 0x55),
                    _mm_fmadd_ps(c1, _mm_shuffle_ps(b, b, 0x55),
                                 _mm_mul_ps(c0, _mm_shuffle_ps(a, a, 0x55))));
        __m128 o2 = _mm_fmadd_ps(c2, _mm_shuffle_ps(c, c, 0xAA),
                    _mm_fmadd_ps(c1, _mm_shuffle_ps(b, b, 0xAA),
                                 _mm_mul_ps(c0, _mm_shuffle_ps(a, a, 0xAA))));
        __m128 o3 = _mm_fmadd_ps(c2, _mm_shuffle_ps(c, c, 0xFF),
                    _mm_fmadd_ps(c1, _mm_shuffle_ps(b, b, 0xFF),
                    _mm_fmadd_ps(c0, _mm_shuffle_ps(a, a, 0xFF), c3)));

        e9_ls_st_f(ls, di + 0u,  o0);
        e9_ls_st_f(ls, di + 16u, o1);
        e9_ls_st_f(ls, di + 32u, o2);
        e9_ls_st_f(ls, di + 48u, o3);
    }

    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(K + 2);
    return 1;
}

static inline int spu_nk_e9D68_80B8(spu_context* ctx) {
    return spu_nk_e9D68_80B8_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Kernel 2: e9D68::00008248 -> 00008340
 *   Computes K joints: dst[i] = transpose(P * (J[i] * scale(V[i])))
 *   Wave 30: keep only p0, p1, p2 (3 XMM regs instead of 12 pre-splatted) so
 *   all loop live values fit in architectural XMM regs with 0 spills.
 *   Returns 1 if handled, 0 to fall back to lifted.
 * ============================================================================ */
__attribute__((noinline)) static int spu_nk_e9D68_8248_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata(ls, 1), 0)) return 0;

    int32_t K = (int32_t)r3_in._u32[0] >> 16;
    if (__builtin_expect(K < 1 || K > 2048, 0)) return 0;

    u128 r5 = spu_rotqbyi(r3_in, 4);
    u128 r7 = spu_rotqbyi(r3_in, 2);
    u128 r9 = spu_rotqbyi(r3_in, 6);
    uint32_t src1_addr = (spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0]) & 0x3FFF0u;
    uint32_t pmat_addr = (spu_andhi(r5,    -16)._u32[0] + spu_rotqby(r4_in, r5)._u32[0])    & 0x3FFF0u;
    uint32_t src2_addr = (spu_andhi(r7,    -16)._u32[0] + spu_rotqby(r4_in, r7)._u32[0])    & 0x3FFF0u;
    uint32_t dst_addr  = (spu_andhi(r9,    -16)._u32[0] + spu_rotqby(r4_in, r9)._u32[0])    & 0x3FFF0u;

    uint32_t span64 = (uint32_t)K * 64u;
    uint32_t span48 = (uint32_t)K * 48u;
    if (__builtin_expect(src1_addr + span64 > 0x40000u ||
                         src2_addr + span48 > 0x40000u ||
                         dst_addr  + span64 > 0x40000u, 0)) return 0;
    if (dst_addr != src1_addr && dst_addr < src1_addr + span64 && src1_addr < dst_addr + span64) return 0;
    if (dst_addr < src2_addr + span48 && src2_addr < dst_addr + span64) return 0;
    if (dst_addr < pmat_addr + 48u    && pmat_addr < dst_addr + span64) return 0;

    __m128 p0 = e9_ls_ld_f(ls, pmat_addr + 0u);
    __m128 p1 = e9_ls_ld_f(ls, pmat_addr + 16u);
    __m128 p2 = e9_ls_ld_f(ls, pmat_addr + 32u);

    const __m128 z_mask = _mm_castsi128_ps(_mm_setr_epi32(0, 0, 0, -1));
    const __m128 ones = _mm_set1_ps(1.0f);
    const __m128 row3 = _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f);

    for (int32_t i = 0; i < K; i++) {
        uint32_t s1 = src1_addr + (uint32_t)i * 64u;
        uint32_t s2 = src2_addr + (uint32_t)i * 48u;
        uint32_t di = dst_addr  + (uint32_t)i * 64u;

        __m128 s = _mm_blend_ps(e9_ls_ld_f(ls, s1 + 48u), ones, 0x8);
        __m128 a = _mm_mul_ps(e9_ls_ld_f(ls, s1 + 0u), s);
        __m128 b = _mm_mul_ps(s, e9_ls_ld_f(ls, s1 + 16u));
        __m128 c = _mm_mul_ps(s, e9_ls_ld_f(ls, s1 + 32u));

        __m128 j0 = e9_ls_ld_f(ls, s2 + 0u);
        __m128 j1 = e9_ls_ld_f(ls, s2 + 16u);
        __m128 j2 = e9_ls_ld_f(ls, s2 + 32u);

        __m128 q0 = _mm_fmadd_ps(j2, _mm_shuffle_ps(a, a, 0xAA),
                    _mm_fmadd_ps(j1, _mm_shuffle_ps(a, a, 0x55),
                    _mm_fmadd_ps(j0, _mm_shuffle_ps(a, a, 0x00), _mm_and_ps(a, z_mask))));
        __m128 q1 = _mm_fmadd_ps(j2, _mm_shuffle_ps(b, b, 0xAA),
                    _mm_fmadd_ps(j1, _mm_shuffle_ps(b, b, 0x55),
                    _mm_fmadd_ps(j0, _mm_shuffle_ps(b, b, 0x00), _mm_and_ps(b, z_mask))));
        __m128 q2 = _mm_fmadd_ps(j2, _mm_shuffle_ps(c, c, 0xAA),
                    _mm_fmadd_ps(j1, _mm_shuffle_ps(c, c, 0x55),
                    _mm_fmadd_ps(j0, _mm_shuffle_ps(c, c, 0x00), _mm_and_ps(c, z_mask))));

        __m128 t0 = _mm_fmadd_ps(_mm_shuffle_ps(p0, p0, 0xAA), q2,
                    _mm_fmadd_ps(_mm_shuffle_ps(p0, p0, 0x55), q1,
                    _mm_fmadd_ps(_mm_shuffle_ps(p0, p0, 0x00), q0, _mm_and_ps(p0, z_mask))));
        __m128 t1 = _mm_fmadd_ps(_mm_shuffle_ps(p1, p1, 0xAA), q2,
                    _mm_fmadd_ps(_mm_shuffle_ps(p1, p1, 0x55), q1,
                    _mm_fmadd_ps(_mm_shuffle_ps(p1, p1, 0x00), q0, _mm_and_ps(p1, z_mask))));
        __m128 t2 = _mm_fmadd_ps(_mm_shuffle_ps(p2, p2, 0xAA), q2,
                    _mm_fmadd_ps(_mm_shuffle_ps(p2, p2, 0x55), q1,
                    _mm_fmadd_ps(_mm_shuffle_ps(p2, p2, 0x00), q0, _mm_and_ps(p2, z_mask))));

        __m128 o0, o1, o2, o3;
        e9_transpose4(t0, t1, t2, row3, &o0, &o1, &o2, &o3);

        e9_ls_st_f(ls, di + 0u,  o0);
        e9_ls_st_f(ls, di + 16u, o1);
        e9_ls_st_f(ls, di + 32u, o2);
        e9_ls_st_f(ls, di + 48u, o3);
    }

    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(K + 2);
    return 1;
}

static inline int spu_nk_e9D68_8248(spu_context* ctx) {
    return spu_nk_e9D68_8248_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Kernel 3: e9D68::00009C18 -> 00009D40
 *   Edge-Anim Local-to-World Forward Kinematics (4-joint SoA hierarchy walk).
 *   Wave 30:
 *     - Raw 128-bit l_sc -> w_sc copy (kills 8 vpshufb/iter)
 *     - _mm_slli_epi32(hv, 31) scale-reset flag (1 insn)
 *     - Stream w_r0 -> w_r1 -> w_r2 when ((po|co) & 0x3F) == 0 (provably disjoint
 *       mod-64 residues), freeing 8 XMM regs and cutting inner-loop spills massively;
 *       cold noinline tail helper handles arbitrary unaligned overlap bit-exactly.
 * ============================================================================ */
static inline __attribute__((always_inline)) void e9_9C18_quat_to_mat(
    uint8_t* __restrict ls, uint32_t l_q, uint32_t l_t, uint32_t w_sc,
    uint32_t lo0, uint32_t lo1, uint32_t lo2, uint32_t lo3,
    uint32_t po0, uint32_t po1, uint32_t po2, uint32_t po3,
    __m128 flag,
    __m128* m00, __m128* m01, __m128* m02,
    __m128* m10, __m128* m11, __m128* m12,
    __m128* m20, __m128* m21, __m128* m22,
    __m128* stx, __m128* sty, __m128* stz)
{
    const __m128 ones = _mm_set1_ps(1.0f);

    __m128 qx, qy, qz, qw;
    e9_transpose4(
        e9_ls_ld_f(ls, l_q + lo0), e9_ls_ld_f(ls, l_q + lo1),
        e9_ls_ld_f(ls, l_q + lo2), e9_ls_ld_f(ls, l_q + lo3),
        &qx, &qy, &qz, &qw);

    __m128 tx, ty, tz, tw_unused;
    e9_transpose4(
        e9_ls_ld_f(ls, l_t + lo0), e9_ls_ld_f(ls, l_t + lo1),
        e9_ls_ld_f(ls, l_t + lo2), e9_ls_ld_f(ls, l_t + lo3),
        &tx, &ty, &tz, &tw_unused);

    __m128 psx, psy, psz, psw_unused;
    e9_transpose4(
        e9_ls_ld_f(ls, w_sc + po0), e9_ls_ld_f(ls, w_sc + po1),
        e9_ls_ld_f(ls, w_sc + po2), e9_ls_ld_f(ls, w_sc + po3),
        &psx, &psy, &psz, &psw_unused);

    __m128 esx = _mm_blendv_ps(psx, ones, flag);
    __m128 esy = _mm_blendv_ps(psy, ones, flag);
    __m128 esz = _mm_blendv_ps(psz, ones, flag);

    *stx = _mm_mul_ps(tx, psx);
    *sty = _mm_mul_ps(psy, ty);
    *stz = _mm_mul_ps(tz, psz);

    /* Exact operand order matches 00009C18 / 00009D40 for 100.000% bit-exactness. */
    __m128 xx = _mm_mul_ps(qx, qx);
    __m128 xz = _mm_mul_ps(qx, qz);
    __m128 xy = _mm_mul_ps(qy, qx);
    __m128 yy = _mm_mul_ps(qy, qy);
    __m128 yz = _mm_mul_ps(qz, qy);

    __m128 zz_p_xx = _mm_fmadd_ps(qz, qz, xx);
    __m128 yy_p_xx = _mm_fmadd_ps(qy, qy, xx);
    __m128 zz_p_yy = _mm_fmadd_ps(qz, qz, yy);

    __m128 xz_p_wy = _mm_fmadd_ps(qy, qw, xz);
    __m128 xz_m_wy = _mm_fnmadd_ps(qy, qw, xz);
    __m128 xy_m_wz = _mm_fnmadd_ps(qw, qz, xy);
    __m128 xy_p_wz = _mm_fmadd_ps(qz, qw, xy);
    __m128 yz_m_wx = _mm_fnmadd_ps(qx, qw, yz);
    __m128 yz_p_wx = _mm_fmadd_ps(qx, qw, yz);

    __m128 e2x = _mm_add_ps(esx, esx);
    __m128 e2y = _mm_add_ps(esy, esy);
    __m128 e2z = _mm_add_ps(esz, esz);

    *m00 = _mm_fnmadd_ps(e2x, zz_p_yy, esx);
    *m01 = _mm_mul_ps(e2x, xy_m_wz);
    *m02 = _mm_mul_ps(e2x, xz_p_wy);
    *m10 = _mm_mul_ps(e2y, xy_p_wz);
    *m11 = _mm_fnmadd_ps(zz_p_xx, e2y, esy);
    *m12 = _mm_mul_ps(yz_m_wx, e2y);
    *m20 = _mm_mul_ps(e2z, xz_m_wy);
    *m21 = _mm_mul_ps(e2z, yz_p_wx);
    *m22 = _mm_fnmadd_ps(e2z, yy_p_xx, esz);
}

/* Cold fallback for blocks where parent/child offsets are not 64-byte aligned
 * (preserves exact load-all-p0-p1-p2-before-any-write ordering). */
__attribute__((noinline)) static void e9_9C18_tail_slow(
    uint8_t* __restrict ls, uint32_t hier_addr, uint32_t local_base, uint32_t world_base,
    int32_t b, int32_t count)
{
    uint32_t w_r0 = world_base;
    uint32_t w_r1 = world_base + 16u;
    uint32_t w_r2 = world_base + 32u;
    uint32_t w_sc = world_base + 48u;
    uint32_t l_sc = local_base - 48u;
    uint32_t l_q  = local_base - 32u;
    uint32_t l_t  = local_base - 16u;

    for (; b < count; b++) {
        __m128i hv = e9_ls_ld_i(ls, hier_addr + (uint32_t)b * 16u);
        uint32_t w0 = (uint32_t)_mm_extract_epi32(hv, 0);
        uint32_t w1 = (uint32_t)_mm_extract_epi32(hv, 1);
        uint32_t w2 = (uint32_t)_mm_extract_epi32(hv, 2);
        uint32_t w3 = (uint32_t)_mm_extract_epi32(hv, 3);

        /* SPU rotmi is logical (unsigned) right shift! */
        uint32_t lo0 = (w0 >> 16) + (w0 >> 15);
        uint32_t lo1 = (w1 >> 16) + (w1 >> 15);
        uint32_t lo2 = (w2 >> 16) + (w2 >> 15);
        uint32_t lo3 = (w3 >> 16) + (w3 >> 15);

        uint32_t po0 = e9_rotl32(w0, 2u), po1 = e9_rotl32(w1, 2u);
        uint32_t po2 = e9_rotl32(w2, 2u), po3 = e9_rotl32(w3, 2u);
        uint32_t co0 = e9_rotl32(po0, 16u), co1 = e9_rotl32(po1, 16u);
        uint32_t co2 = e9_rotl32(po2, 16u), co3 = e9_rotl32(po3, 16u);

        __m128 flag = _mm_castsi128_ps(_mm_slli_epi32(hv, 31));
        __m128 m00, m01, m02, m10, m11, m12, m20, m21, m22, stx, sty, stz;
        e9_9C18_quat_to_mat(ls, l_q, l_t, w_sc, lo0, lo1, lo2, lo3, po0, po1, po2, po3, flag,
                            &m00, &m01, &m02, &m10, &m11, &m12, &m20, &m21, &m22, &stx, &sty, &stz);

        __m128 p0x, p0y, p0z, p0w, p1x, p1y, p1z, p1w, p2x, p2y, p2z, p2w;
        e9_transpose4(e9_ls_ld_f(ls, w_r0 + po0), e9_ls_ld_f(ls, w_r0 + po1),
                      e9_ls_ld_f(ls, w_r0 + po2), e9_ls_ld_f(ls, w_r0 + po3),
                      &p0x, &p0y, &p0z, &p0w);
        e9_transpose4(e9_ls_ld_f(ls, w_r1 + po0), e9_ls_ld_f(ls, w_r1 + po1),
                      e9_ls_ld_f(ls, w_r1 + po2), e9_ls_ld_f(ls, w_r1 + po3),
                      &p1x, &p1y, &p1z, &p1w);
        e9_transpose4(e9_ls_ld_f(ls, w_r2 + po0), e9_ls_ld_f(ls, w_r2 + po1),
                      e9_ls_ld_f(ls, w_r2 + po2), e9_ls_ld_f(ls, w_r2 + po3),
                      &p2x, &p2y, &p2z, &p2w);

        __m128i sc0 = e9_ls_ld_raw(ls, l_sc + lo0);
        __m128i sc1 = e9_ls_ld_raw(ls, l_sc + lo1);
        __m128i sc2 = e9_ls_ld_raw(ls, l_sc + lo2);
        __m128i sc3 = e9_ls_ld_raw(ls, l_sc + lo3);
        e9_ls_st_raw(ls, w_sc + co0, sc0);
        e9_ls_st_raw(ls, w_sc + co1, sc1);
        e9_ls_st_raw(ls, w_sc + co2, sc2);
        e9_ls_st_raw(ls, w_sc + co3, sc3);

        {
            __m128 rx = _mm_fmadd_ps(p0z, m20, _mm_fmadd_ps(p0y, m10, _mm_mul_ps(p0x, m00)));
            __m128 ry = _mm_fmadd_ps(p0z, m21, _mm_fmadd_ps(p0y, m11, _mm_mul_ps(p0x, m01)));
            __m128 rz = _mm_fmadd_ps(p0z, m22, _mm_fmadd_ps(p0y, m12, _mm_mul_ps(m02, p0x)));
            __m128 rw = _mm_fmadd_ps(p0z, stz, _mm_fmadd_ps(p0y, sty, _mm_fmadd_ps(p0x, stx, p0w)));
            __m128 o0, o1, o2, o3;
            e9_transpose4(rx, ry, rz, rw, &o0, &o1, &o2, &o3);
            e9_ls_st_f(ls, w_r0 + co0, o0); e9_ls_st_f(ls, w_r0 + co2, o2);
            e9_ls_st_f(ls, w_r0 + co1, o1); e9_ls_st_f(ls, w_r0 + co3, o3);
        }
        {
            __m128 rx = _mm_fmadd_ps(p1z, m20, _mm_fmadd_ps(p1y, m10, _mm_mul_ps(p1x, m00)));
            __m128 ry = _mm_fmadd_ps(p1z, m21, _mm_fmadd_ps(p1y, m11, _mm_mul_ps(m01, p1x)));
            __m128 rz = _mm_fmadd_ps(p1z, m22, _mm_fmadd_ps(p1y, m12, _mm_mul_ps(m02, p1x)));
            __m128 rw = _mm_fmadd_ps(p1z, stz, _mm_fmadd_ps(p1y, sty, _mm_fmadd_ps(stx, p1x, p1w)));
            __m128 o0, o1, o2, o3;
            e9_transpose4(rx, ry, rz, rw, &o0, &o1, &o2, &o3);
            e9_ls_st_f(ls, w_r1 + co0, o0); e9_ls_st_f(ls, w_r1 + co2, o2);
            e9_ls_st_f(ls, w_r1 + co1, o1); e9_ls_st_f(ls, w_r1 + co3, o3);
        }
        {
            __m128 rx = _mm_fmadd_ps(p2z, m20, _mm_fmadd_ps(p2y, m10, _mm_mul_ps(p2x, m00)));
            __m128 ry = _mm_fmadd_ps(p2z, m21, _mm_fmadd_ps(p2y, m11, _mm_mul_ps(p2x, m01)));
            __m128 rz = _mm_fmadd_ps(p2z, m22, _mm_fmadd_ps(p2y, m12, _mm_mul_ps(p2x, m02)));
            __m128 rw = _mm_fmadd_ps(p2z, stz, _mm_fmadd_ps(p2y, sty, _mm_fmadd_ps(p2x, stx, p2w)));
            __m128 o0, o1, o2, o3;
            e9_transpose4(rx, ry, rz, rw, &o0, &o1, &o2, &o3);
            e9_ls_st_f(ls, w_r2 + co0, o0); e9_ls_st_f(ls, w_r2 + co2, o2);
            e9_ls_st_f(ls, w_r2 + co1, o1); e9_ls_st_f(ls, w_r2 + co3, o3);
        }
    }
}

__attribute__((noinline)) static int spu_nk_e9D68_9C18_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata(ls, 0), 0)) return 0;

    int32_t count = (int32_t)r3_in._u32[0] >> 16;
    if (__builtin_expect(count < 1 || count > 1024, 0)) return 0;

    u128 r5_in = spu_rotqbyi(r3_in, 2);
    uint32_t desc_addr = (spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0]) & 0x3FFF0u;
    uint32_t hier_addr = (spu_andhi(r5_in, -16)._u32[0] + spu_rotqby(r4_in, r5_in)._u32[0]) & 0x3FFF0u;

    uint32_t local_base = e9_ls_ld_be32(ls, desc_addr + 0u);
    uint32_t world_base = e9_ls_ld_be32(ls, desc_addr + 16u);

    /* Write sentinel identity transform at world_base (matching 00009C18 prologue) */
    uint32_t w_r0 = world_base;
    uint32_t w_r1 = world_base + 16u;
    uint32_t w_r2 = world_base + 32u;
    uint32_t w_sc = world_base + 48u;
    e9_ls_st_f(ls, w_r0, _mm_setr_ps(1.0f, 0.0f, 0.0f, 0.0f));
    e9_ls_st_f(ls, w_r1, _mm_setr_ps(0.0f, 1.0f, 0.0f, 0.0f));
    e9_ls_st_f(ls, w_r2, _mm_setr_ps(0.0f, 0.0f, 1.0f, 0.0f));
    e9_ls_st_f(ls, w_sc, _mm_setr_ps(1.0f, 1.0f, 1.0f, 1.0f));

    uint32_t l_sc = local_base - 48u;
    uint32_t l_q  = local_base - 32u;
    uint32_t l_t  = local_base - 16u;

    for (int32_t b = 0; b < count; b++) {
        __m128i hv = e9_ls_ld_i(ls, hier_addr + (uint32_t)b * 16u);
        uint32_t w0 = (uint32_t)_mm_extract_epi32(hv, 0);
        uint32_t w1 = (uint32_t)_mm_extract_epi32(hv, 1);
        uint32_t w2 = (uint32_t)_mm_extract_epi32(hv, 2);
        uint32_t w3 = (uint32_t)_mm_extract_epi32(hv, 3);

        /* Fast path proof: when all parent/child offsets are 64B-aligned, w_r0/w_r1/w_r2/w_sc
         * occupy 4 pairwise-disjoint mod-64 residues for any world_base. Copying l_sc -> w_sc
         * first (load-all-4 then store-all-4) clears all l_sc reads and w_sc writes before
         * streaming w_r0 -> w_r1 -> w_r2, freeing 8 live XMM registers. */
        if (__builtin_expect(((w0 | w1 | w2 | w3) & 0x000C000Cu) != 0u, 0)) {
            e9_9C18_tail_slow(ls, hier_addr, local_base, world_base, b, count);
            break;
        }

        /* SPU rotmi is logical (unsigned) right shift! */
        uint32_t lo0 = (w0 >> 16) + (w0 >> 15);
        uint32_t lo1 = (w1 >> 16) + (w1 >> 15);
        uint32_t lo2 = (w2 >> 16) + (w2 >> 15);
        uint32_t lo3 = (w3 >> 16) + (w3 >> 15);

        uint32_t po0 = e9_rotl32(w0, 2u), po1 = e9_rotl32(w1, 2u);
        uint32_t po2 = e9_rotl32(w2, 2u), po3 = e9_rotl32(w3, 2u);
        uint32_t co0 = e9_rotl32(po0, 16u), co1 = e9_rotl32(po1, 16u);
        uint32_t co2 = e9_rotl32(po2, 16u), co3 = e9_rotl32(po3, 16u);

        __m128 flag = _mm_castsi128_ps(_mm_slli_epi32(hv, 31));
        __m128 m00, m01, m02, m10, m11, m12, m20, m21, m22, stx, sty, stz;
        e9_9C18_quat_to_mat(ls, l_q, l_t, w_sc, lo0, lo1, lo2, lo3, po0, po1, po2, po3, flag,
                            &m00, &m01, &m02, &m10, &m11, &m12, &m20, &m21, &m22, &stx, &sty, &stz);

        /* Raw 128-bit copy of 4 local scales -> child world+48 (0 vpshufb!).
         * Placed after quat_to_mat (lower XMM spill pressure than inside quat_to_mat). */
        __m128i sc0 = e9_ls_ld_raw(ls, l_sc + lo0);
        __m128i sc1 = e9_ls_ld_raw(ls, l_sc + lo1);
        __m128i sc2 = e9_ls_ld_raw(ls, l_sc + lo2);
        __m128i sc3 = e9_ls_ld_raw(ls, l_sc + lo3);
        e9_ls_st_raw(ls, w_sc + co0, sc0);
        e9_ls_st_raw(ls, w_sc + co1, sc1);
        e9_ls_st_raw(ls, w_sc + co2, sc2);
        e9_ls_st_raw(ls, w_sc + co3, sc3);

        /* Stream world_row0 = p0 * [m | st], write in exact order (0, 2, 1, 3) */
        {
            __m128 px, py, pz, pw, o0, o1, o2, o3;
            e9_transpose4(e9_ls_ld_f(ls, w_r0 + po0), e9_ls_ld_f(ls, w_r0 + po1),
                          e9_ls_ld_f(ls, w_r0 + po2), e9_ls_ld_f(ls, w_r0 + po3),
                          &px, &py, &pz, &pw);
            e9_transpose4(
                _mm_fmadd_ps(pz, m20, _mm_fmadd_ps(py, m10, _mm_mul_ps(px, m00))),
                _mm_fmadd_ps(pz, m21, _mm_fmadd_ps(py, m11, _mm_mul_ps(px, m01))),
                _mm_fmadd_ps(pz, m22, _mm_fmadd_ps(py, m12, _mm_mul_ps(m02, px))),
                _mm_fmadd_ps(pz, stz, _mm_fmadd_ps(py, sty, _mm_fmadd_ps(px, stx, pw))),
                &o0, &o1, &o2, &o3);
            e9_ls_st_f(ls, w_r0 + co0, o0); e9_ls_st_f(ls, w_r0 + co2, o2);
            e9_ls_st_f(ls, w_r0 + co1, o1); e9_ls_st_f(ls, w_r0 + co3, o3);
        }

        /* Stream world_row1 = p1 * [m | st], write in exact order (0, 2, 1, 3) */
        {
            __m128 px, py, pz, pw, o0, o1, o2, o3;
            e9_transpose4(e9_ls_ld_f(ls, w_r1 + po0), e9_ls_ld_f(ls, w_r1 + po1),
                          e9_ls_ld_f(ls, w_r1 + po2), e9_ls_ld_f(ls, w_r1 + po3),
                          &px, &py, &pz, &pw);
            e9_transpose4(
                _mm_fmadd_ps(pz, m20, _mm_fmadd_ps(py, m10, _mm_mul_ps(px, m00))),
                _mm_fmadd_ps(pz, m21, _mm_fmadd_ps(py, m11, _mm_mul_ps(m01, px))),
                _mm_fmadd_ps(pz, m22, _mm_fmadd_ps(py, m12, _mm_mul_ps(m02, px))),
                _mm_fmadd_ps(pz, stz, _mm_fmadd_ps(py, sty, _mm_fmadd_ps(stx, px, pw))),
                &o0, &o1, &o2, &o3);
            e9_ls_st_f(ls, w_r1 + co0, o0); e9_ls_st_f(ls, w_r1 + co2, o2);
            e9_ls_st_f(ls, w_r1 + co1, o1); e9_ls_st_f(ls, w_r1 + co3, o3);
        }

        /* Stream world_row2 = p2 * [m | st], write in exact order (0, 2, 1, 3) */
        {
            __m128 px, py, pz, pw, o0, o1, o2, o3;
            e9_transpose4(e9_ls_ld_f(ls, w_r2 + po0), e9_ls_ld_f(ls, w_r2 + po1),
                          e9_ls_ld_f(ls, w_r2 + po2), e9_ls_ld_f(ls, w_r2 + po3),
                          &px, &py, &pz, &pw);
            e9_transpose4(
                _mm_fmadd_ps(pz, m20, _mm_fmadd_ps(py, m10, _mm_mul_ps(px, m00))),
                _mm_fmadd_ps(pz, m21, _mm_fmadd_ps(py, m11, _mm_mul_ps(px, m01))),
                _mm_fmadd_ps(pz, m22, _mm_fmadd_ps(py, m12, _mm_mul_ps(px, m02))),
                _mm_fmadd_ps(pz, stz, _mm_fmadd_ps(py, sty, _mm_fmadd_ps(px, stx, pw))),
                &o0, &o1, &o2, &o3);
            e9_ls_st_f(ls, w_r2 + co0, o0); e9_ls_st_f(ls, w_r2 + co2, o2);
            e9_ls_st_f(ls, w_r2 + co1, o1); e9_ls_st_f(ls, w_r2 + co3, o3);
        }
    }

    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(count + 1);
    return 1;
}

static inline int spu_nk_e9D68_9C18(spu_context* ctx) {
    return spu_nk_e9D68_9C18_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Kernel 4: e9D68::0000C7A0 -> 0000C880 (2.53% of w2)
 *   4-lane cubic spline curve evaluator + conditional additive blend.
 *   Preserves exact 3-stage pipeline read/write ordering (old_dst_{t-2} read
 *   before stage1(t)/stage2(t-1), out_{t-2} written after) so even arbitrary
 *   aliasing between in_off, out_off, slots, knots, and coeffs is 100.000%
 *   bit-exact. Only skips the two dummy writes to 0xE470 (0xDEADBEEF sink).
 * ============================================================================ */
typedef struct {
    __m128 u;
    __m128 c0, c1, c2, c3;
} e9_c7_s2;

static inline __attribute__((always_inline)) __m128 e9_c7_gather_w0(
    const uint8_t* __restrict ls, uint32_t dst_base, __m128i offs)
{
    uint32_t w0 = e9_ls_ld_be32(ls, dst_base + (uint32_t)_mm_extract_epi32(offs, 0));
    uint32_t w1 = e9_ls_ld_be32(ls, dst_base + (uint32_t)_mm_extract_epi32(offs, 1));
    uint32_t w2 = e9_ls_ld_be32(ls, dst_base + (uint32_t)_mm_extract_epi32(offs, 2));
    uint32_t w3 = e9_ls_ld_be32(ls, dst_base + (uint32_t)_mm_extract_epi32(offs, 3));
    return spu__xfq(_mm_castsi128_ps(_mm_setr_epi32((int)w0, (int)w1, (int)w2, (int)w3)));
}

__attribute__((noinline)) static int spu_nk_e9D68_C7A0_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata_c7a0(ls), 0)) return 0;

    int32_t N = (int32_t)r3_in._u32[0] >> 16;
    if (__builtin_expect(N < 1 || N > 4096, 0)) return 0;
    int32_t K = (int32_t)(int16_t)(r3_in._u32[1] & 0xFFFFu);
    if (__builtin_expect(K < 0 || K > 1024, 0)) return 0;

    u128 r5_in = spu_rotqbyi(r3_in, 2);
    uint32_t desc_addr = (spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0]) & 0x3FFF0u;
    uint32_t base      = (uint32_t)(spu_andhi(r5_in, -16)._u32[0] + spu_rotqby(r4_in, r5_in)._u32[0]);
    uint32_t dst_base  = e9_ls_ld_be32(ls, desc_addr + 0x20u);

    uint32_t stride = (r3_in._u32[0] >> 14) & ~3u;
    uint32_t p0 = base;
    uint32_t p1 = p0 + stride;
    uint32_t p2 = p1 + stride;
    uint32_t p3 = p2 + stride;
    uint32_t p4 = p3 + ((K > 1) ? stride : 0u);
    uint32_t p5 = p4 + ((K > 2) ? stride : 0u);
    uint32_t ctable_base = p5 + ((K > 3) ? stride : 0u);
    uint32_t cstep = (uint32_t)K << 6;
    uint32_t clan  = (uint32_t)K << 4;
    __m128i c_off = _mm_setr_epi32(
        (int)ctable_base,
        (int)(ctable_base + clan),
        (int)(ctable_base + clan * 2u),
        (int)(ctable_base + clan * 3u));
    const __m128i cstep_v = _mm_set1_epi32((int)cstep);
    const __m128  k_7fff = _mm_castsi128_ps(_mm_set1_epi32(0x7F7FFFFF));
    const __m128  zero_f = _mm_setzero_ps();
    const __m128i mask_off = _mm_set1_epi32(0x3FFFC);
    const __m128i mask_1   = _mm_set1_epi32(1);
    const __m128i mask_2   = _mm_set1_epi32(2);
    const __m128i three    = _mm_set1_epi32(3);

    /* Guard: if group 0 has flag2 set (bit 1), it reads caller's stale ctx->gpr[30]. */
    __m128i slots0_peek = e9_ls_ld_i(ls, p0);
    if (__builtin_expect(!_mm_testz_si128(slots0_peek, mask_2), 0)) return 0;

    int32_t B = (N + 3) >> 2;
    typedef struct {
        __m128i slots;
        __m128  val, t0, k0, k1, k2;
    } c7_s1_t;

    __m128i slots_prev2;
    c7_s1_t s1_prev1;
    e9_c7_s2 s2_prev2;
    __m128 prev_r30 = zero_f;

    /* Helper macro: read stage 1 for group `off` (skipping unused knot loads when K <= 1..3) */
    #define E9_C7_DO_S1(dst_s1, off_val) do { \
        uint32_t _off = (off_val); \
        (dst_s1).slots = e9_ls_ld_i(ls, p0 + _off); \
        __m128 _t0 = e9_ls_ld_f(ls, p1 + _off); \
        __m128 _t1 = e9_ls_ld_f(ls, p2 + _off); \
        (dst_s1).t0 = _t0; \
        (dst_s1).k0 = (K > 1) ? e9_ls_ld_f(ls, p3 + _off) : k_7fff; \
        (dst_s1).k1 = (K > 2) ? e9_ls_ld_f(ls, p4 + _off) : k_7fff; \
        (dst_s1).k2 = (K > 3) ? e9_ls_ld_f(ls, p5 + _off) : k_7fff; \
        __m128 _raw = e9_c7_gather_w0(ls, dst_base, _mm_srli_epi32((dst_s1).slots, 16)); \
        __m128 _mlo = _mm_cmpgt_ps(_t0, _raw); \
        __m128 _mhi = _mm_cmpgt_ps(_raw, _t1); \
        (dst_s1).val = _mm_blendv_ps(_mm_blendv_ps(_raw, _t0, _mlo), _t1, _mhi); \
    } while (0)

    /* Helper macro: execute stage 2 on `in_s1` with current `c_off` */
    #define E9_C7_DO_S2(dst_s2, in_s1) do { \
        __m128 _c0 = _mm_cmpgt_ps((in_s1).k0, (in_s1).val); \
        __m128 _c1 = _mm_cmpgt_ps((in_s1).k1, (in_s1).val); \
        __m128 _c2 = _mm_cmpgt_ps((in_s1).k2, (in_s1).val); \
        __m128i _seg = _mm_add_epi32(three, _mm_add_epi32(_mm_castps_si128(_c2), \
                       _mm_add_epi32(_mm_castps_si128(_c0), _mm_castps_si128(_c1)))); \
        __m128i _caddr = _mm_add_epi32(_mm_slli_epi32(_seg, 4), c_off); \
        c_off = _mm_add_epi32(c_off, cstep_v); \
        __m128 _knot = _mm_blendv_ps(_mm_blendv_ps(_mm_blendv_ps((in_s1).k2, (in_s1).k1, _c2), (in_s1).k0, _c1), (in_s1).t0, _c0); \
        (dst_s2).u = spu__xfq(_mm_sub_ps((in_s1).val, _knot)); \
        e9_transpose4( \
            e9_ls_ld_f(ls, (uint32_t)_mm_extract_epi32(_caddr, 0)), \
            e9_ls_ld_f(ls, (uint32_t)_mm_extract_epi32(_caddr, 1)), \
            e9_ls_ld_f(ls, (uint32_t)_mm_extract_epi32(_caddr, 2)), \
            e9_ls_ld_f(ls, (uint32_t)_mm_extract_epi32(_caddr, 3)), \
            &(dst_s2).c0, &(dst_s2).c1, &(dst_s2).c2, &(dst_s2).c3); \
    } while (0)

    /* Helper macro: stage 3 load old_dst (run before stage1/stage2 to preserve exact LS ordering) */
    #define E9_C7_DO_S3_LOAD(in_slots, out_offs, old_dst) do { \
        (out_offs) = _mm_and_si128((in_slots), mask_off); \
        (old_dst) = e9_c7_gather_w0(ls, dst_base, (out_offs)); \
    } while (0)

    /* Helper macro: stage 3 compute cubic + blend + scatter write */
    #define E9_C7_DO_S3_WRITE(in_slots, in_s2, out_offs, old_dst) do { \
        __m128 _f1 = _mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128((in_slots), mask_1), mask_1)); \
        __m128 _f2 = _mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128((in_slots), mask_2), mask_2)); \
        __m128 _acc = _mm_add_ps(spu__xfq(_mm_and_ps(prev_r30, _f2)), spu__xfq(_mm_and_ps((old_dst), _f1))); \
        __m128 _h = _mm_fmadd_ps((in_s2).u, (in_s2).c0, (in_s2).c1); \
        _h = _mm_fmadd_ps(_h, (in_s2).u, (in_s2).c2); \
        _h = _mm_fmadd_ps(_h, (in_s2).u, (in_s2).c3); \
        prev_r30 = _mm_add_ps(_h, _acc); \
        __m128i _be = _mm_shuffle_epi8(_mm_castps_si128(prev_r30), e9_bswap_mask()); \
        e9_ls_st_raw(ls, dst_base + (uint32_t)_mm_extract_epi32((out_offs), 0), _be); \
        e9_ls_st_raw(ls, dst_base + (uint32_t)_mm_extract_epi32((out_offs), 1), _mm_bsrli_si128(_be, 4)); \
        e9_ls_st_raw(ls, dst_base + (uint32_t)_mm_extract_epi32((out_offs), 2), _mm_bsrli_si128(_be, 8)); \
        e9_ls_st_raw(ls, dst_base + (uint32_t)_mm_extract_epi32((out_offs), 3), _mm_bsrli_si128(_be, 12)); \
    } while (0)

    if (B == 1) {
        c7_s1_t s1_0;
        e9_c7_s2 s2_0;
        __m128i oo; __m128 od;
        E9_C7_DO_S1(s1_0, 0u);
        E9_C7_DO_S2(s2_0, s1_0);
        E9_C7_DO_S3_LOAD(s1_0.slots, oo, od);
        E9_C7_DO_S3_WRITE(s1_0.slots, s2_0, oo, od);
    } else {
        /* Prologue matches iter 0 & iter 1 (dummy 0xE470 writes omitted) */
        c7_s1_t s1_0;
        E9_C7_DO_S1(s1_0, 0u);
        slots_prev2 = s1_0.slots;
        E9_C7_DO_S1(s1_prev1, 16u);
        E9_C7_DO_S2(s2_prev2, s1_0);

        for (int32_t t = 2; t < B; t++) {
            __m128i oo; __m128 od;
            c7_s1_t s1_cur;
            e9_c7_s2 s2_prev1;
            E9_C7_DO_S3_LOAD(slots_prev2, oo, od);
            E9_C7_DO_S1(s1_cur, (uint32_t)t * 16u);
            E9_C7_DO_S2(s2_prev1, s1_prev1);
            E9_C7_DO_S3_WRITE(slots_prev2, s2_prev2, oo, od);
            slots_prev2 = s1_prev1.slots;
            s1_prev1 = s1_cur;
            s2_prev2 = s2_prev1;
        }

        /* Drain last 2 groups */
        {
            __m128i oo; __m128 od;
            e9_c7_s2 s2_last;
            E9_C7_DO_S3_LOAD(slots_prev2, oo, od);
            E9_C7_DO_S2(s2_last, s1_prev1);
            E9_C7_DO_S3_WRITE(slots_prev2, s2_prev2, oo, od);
            E9_C7_DO_S3_LOAD(s1_prev1.slots, oo, od);
            E9_C7_DO_S3_WRITE(s1_prev1.slots, s2_last, oo, od);
        }
    }

    #undef E9_C7_DO_S1
    #undef E9_C7_DO_S2
    #undef E9_C7_DO_S3_LOAD
    #undef E9_C7_DO_S3_WRITE

    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(B + 2);
    return 1;
}

static inline int spu_nk_e9D68_C7A0(spu_context* ctx) {
    return spu_nk_e9D68_C7A0_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Wave 32 shared helpers for integer/byte/float Edge-Anim kernels
 * ============================================================================ */
static inline __attribute__((always_inline)) __m128i e9_u128_ld(u128 v) {
    __m128i x;
    memcpy(&x, &v, 16);
    return x;
}

static inline __attribute__((always_inline)) u128 e9_u128_st(__m128i x) {
    u128 v;
    memcpy(&v, &x, 16);
    return v;
}

static inline __attribute__((always_inline)) __m128i e9_fsm_nibble(uint32_t nib) {
    static const __attribute__((aligned(16))) uint32_t k_fsm[16][4] = {
        { 0u,          0u,          0u,          0u          },
        { 0u,          0u,          0u,          0xFFFFFFFFu },
        { 0u,          0u,          0xFFFFFFFFu, 0u          },
        { 0u,          0u,          0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0u,          0xFFFFFFFFu, 0u,          0u          },
        { 0u,          0xFFFFFFFFu, 0u,          0xFFFFFFFFu },
        { 0u,          0xFFFFFFFFu, 0xFFFFFFFFu, 0u          },
        { 0u,          0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0xFFFFFFFFu, 0u,          0u,          0u          },
        { 0xFFFFFFFFu, 0u,          0u,          0xFFFFFFFFu },
        { 0xFFFFFFFFu, 0u,          0xFFFFFFFFu, 0u          },
        { 0xFFFFFFFFu, 0u,          0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0xFFFFFFFFu, 0xFFFFFFFFu, 0u,          0u          },
        { 0xFFFFFFFFu, 0xFFFFFFFFu, 0u,          0xFFFFFFFFu },
        { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u          },
        { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
    };
    return _mm_load_si128((const __m128i*)k_fsm[nib & 0xFu]);
}

/* SPU shufb via exact spu_shufb helper when mask changes dynamically. */
static inline __attribute__((always_inline)) __m128i e9_shufb_v(__m128i a, __m128i b, __m128i c) {
    return e9_u128_ld(spu_shufb(e9_u128_st(a), e9_u128_st(b), e9_u128_st(c)));
}

static inline __attribute__((always_inline)) __m128i e9_selb_v(__m128i a, __m128i b, __m128i m) {
    return _mm_or_si128(_mm_and_si128(b, m), _mm_andnot_si128(m, a));
}

/* Raw-BE masked quadword copy: dst[dq] = selb(dst[dq], src[sq], fsm(nib)).
 * Skipping nib == 0 is 100% safe even under arbitrary aliasing. */
static inline __attribute__((always_inline)) void e9_copy_qw_fsm(
    uint8_t* __restrict ls, uint32_t dst_addr, uint32_t src_addr, uint32_t nib)
{
    nib &= 0xFu;
    if (nib == 0u) return;
    uint32_t da = dst_addr & 0x3FFF0u;
    uint32_t sa = src_addr & 0x3FFF0u;
    __m128i sv = _mm_load_si128((const __m128i*)(ls + sa));
    if (nib == 0xFu) {
        _mm_store_si128((__m128i*)(ls + da), sv);
    } else {
        /* Raw BE word order matches SPU word order: bit 3 -> offset +0, bit 0 -> offset +12 */
        __m128i m = e9_fsm_nibble(nib);
        __m128i dv = _mm_load_si128((const __m128i*)(ls + da));
        _mm_store_si128((__m128i*)(ls + da), e9_selb_v(dv, sv, m));
    }
}

/* ============================================================================
 * Kernel 6: e9D68::00007CC0 -> 00007D00 (35,350,208 PGO block counts — #1 in ovl 209!)
 *   Joint bitmask scanner & packed-index table builder.
 *   Replaces ~40 SPU ops/iter with scalar popcount/clz + direct 64-bit bitmask
 *   shift and raw 128-bit LS stores. Preserves exact iter-0 pipeline state
 *   (reads ctx->gpr[20,21,24]) and writes back all modified GPRs (r2..r32).
 * ============================================================================ */
static inline __attribute__((always_inline)) int e9_check_rodata_7cc0(const uint8_t* ls) {
    static const uint8_t k_e830[16] = {
        0x00,0x00,0x00,0x00, 0xFF,0xFF,0xFF,0x03, 0xFF,0x03,0x03,0x02, 0x03,0x02,0x01,0x01
    };
    static const uint8_t k_e630[16] = {
        0x80,0x1C,0x80,0x0C, 0x80,0x18,0x80,0x08, 0x80,0x14,0x80,0x04, 0x80,0x10,0x80,0x00
    };
    static const uint8_t k_e5a0[16] = {
        0x02,0x03,0x06,0x07, 0x0A,0x0B,0x0E,0x0F, 0x12,0x13,0x16,0x17, 0x1A,0x1B,0x1E,0x1F
    };
    static const uint8_t k_e4f0[16] = {
        0x04,0x05,0x06,0x07, 0x10,0x11,0x12,0x13, 0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80
    };
    __m128i d = _mm_or_si128(
        _mm_or_si128(
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE830u)), _mm_loadu_si128((const __m128i*)k_e830)),
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE630u)), _mm_loadu_si128((const __m128i*)k_e630))),
        _mm_or_si128(
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE5A0u)), _mm_loadu_si128((const __m128i*)k_e5a0)),
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE4F0u)), _mm_loadu_si128((const __m128i*)k_e4f0))));
    return _mm_testz_si128(d, d);
}

__attribute__((noinline)) static int spu_nk_e9D68_7CC0(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    if (__builtin_expect(!e9_check_rodata_7cc0(ls), 0)) return 0;

    static const __attribute__((aligned(16))) uint32_t k_r8[4]  = { 0x801C800Cu, 0x80188008u, 0x80148004u, 0x80108000u };
    static const __attribute__((aligned(16))) uint32_t k_r6_rot[16][4] = {
        { 0x00000000u, 0xFFFFFF03u, 0xFF030302u, 0x03020101u },
        { 0x000000FFu, 0xFFFF03FFu, 0x03030203u, 0x02010100u },
        { 0x0000FFFFu, 0xFF03FF03u, 0x03020302u, 0x01010000u },
        { 0x00FFFFFFu, 0x03FF0303u, 0x02030201u, 0x01000000u },
        { 0xFFFFFF03u, 0xFF030302u, 0x03020101u, 0x00000000u },
        { 0xFFFF03FFu, 0x03030203u, 0x02010100u, 0x000000FFu },
        { 0xFF03FF03u, 0x03020302u, 0x01010000u, 0x0000FFFFu },
        { 0x03FF0303u, 0x02030201u, 0x01000000u, 0x00FFFFFFu },
        { 0xFF030302u, 0x03020101u, 0x00000000u, 0xFFFFFF03u },
        { 0x03030203u, 0x02010100u, 0x000000FFu, 0xFFFF03FFu },
        { 0x03020302u, 0x01010000u, 0x0000FFFFu, 0xFF03FF03u },
        { 0x02030201u, 0x01000000u, 0x00FFFFFFu, 0x03FF0303u },
        { 0x03020101u, 0x00000000u, 0xFFFFFF03u, 0xFF030302u },
        { 0x02010100u, 0x000000FFu, 0xFFFF03FFu, 0x03030203u },
        { 0x01010000u, 0x0000FFFFu, 0xFF03FF03u, 0x03020302u },
        { 0x01000000u, 0x00FFFFFFu, 0x03FF0303u, 0x02030201u },
    };
    static const __attribute__((aligned(16))) uint32_t k_r17_rot[16][4] = {
        { 0x04040404u, 0xFFFFFF07u, 0xFF070706u, 0x07060505u },
        { 0x040404FFu, 0xFFFF07FFu, 0x07070607u, 0x06050504u },
        { 0x0404FFFFu, 0xFF07FF07u, 0x07060706u, 0x05050404u },
        { 0x04FFFFFFu, 0x07FF0707u, 0x06070605u, 0x05040404u },
        { 0xFFFFFF07u, 0xFF070706u, 0x07060505u, 0x04040404u },
        { 0xFFFF07FFu, 0x07070607u, 0x06050504u, 0x040404FFu },
        { 0xFF07FF07u, 0x07060706u, 0x05050404u, 0x0404FFFFu },
        { 0x07FF0707u, 0x06070605u, 0x05040404u, 0x04FFFFFFu },
        { 0xFF070706u, 0x07060505u, 0x04040404u, 0xFFFFFF07u },
        { 0x07070607u, 0x06050504u, 0x040404FFu, 0xFFFF07FFu },
        { 0x07060706u, 0x05050404u, 0x0404FFFFu, 0xFF07FF07u },
        { 0x06070605u, 0x05040404u, 0x04FFFFFFu, 0x07FF0707u },
        { 0x07060505u, 0x04040404u, 0xFFFFFF07u, 0xFF070706u },
        { 0x06050504u, 0x040404FFu, 0xFFFF07FFu, 0x07070607u },
        { 0x05050404u, 0x0404FFFFu, 0xFF07FF07u, 0x07060706u },
        { 0x05040404u, 0x04FFFFFFu, 0x07FF0707u, 0x06070605u },
    };
    static const __attribute__((aligned(16))) uint32_t k_r10_rot[16][4] = {
        { 0x02030607u, 0x0A0B0E0Fu, 0x12131617u, 0x1A1B1E1Fu },
        { 0x0306070Au, 0x0B0E0F12u, 0x1316171Au, 0x1B1E1F02u },
        { 0x06070A0Bu, 0x0E0F1213u, 0x16171A1Bu, 0x1E1F0203u },
        { 0x070A0B0Eu, 0x0F121316u, 0x171A1B1Eu, 0x1F020306u },
        { 0x0A0B0E0Fu, 0x12131617u, 0x1A1B1E1Fu, 0x02030607u },
        { 0x0B0E0F12u, 0x1316171Au, 0x1B1E1F02u, 0x0306070Au },
        { 0x0E0F1213u, 0x16171A1Bu, 0x1E1F0203u, 0x06070A0Bu },
        { 0x0F121316u, 0x171A1B1Eu, 0x1F020306u, 0x070A0B0Eu },
        { 0x12131617u, 0x1A1B1E1Fu, 0x02030607u, 0x0A0B0E0Fu },
        { 0x1316171Au, 0x1B1E1F02u, 0x0306070Au, 0x0B0E0F12u },
        { 0x16171A1Bu, 0x1E1F0203u, 0x06070A0Bu, 0x0E0F1213u },
        { 0x171A1B1Eu, 0x1F020306u, 0x070A0B0Eu, 0x0F121316u },
        { 0x1A1B1E1Fu, 0x02030607u, 0x0A0B0E0Fu, 0x12131617u },
        { 0x1B1E1F02u, 0x0306070Au, 0x0B0E0F12u, 0x1316171Au },
        { 0x1E1F0203u, 0x06070A0Bu, 0x0E0F1213u, 0x16171A1Bu },
        { 0x1F020306u, 0x070A0B0Eu, 0x0F121316u, 0x171A1B1Eu },
    };
    static const __attribute__((aligned(16))) uint32_t k_r14_shr[16][4] = {
        { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00FFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x0000FFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x000000FFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x00FFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x0000FFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x000000FFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0xFFFFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0x00FFFFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0x0000FFFFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0x000000FFu, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0x00000000u, 0xFFFFFFFFu },
        { 0x00000000u, 0x00000000u, 0x00000000u, 0x00FFFFFFu },
        { 0x00000000u, 0x00000000u, 0x00000000u, 0x0000FFFFu },
        { 0x00000000u, 0x00000000u, 0x00000000u, 0x000000FFu },
    };
    const __m128i r8_v   = _mm_load_si128((const __m128i*)k_r8);
    const __m128i r14_v  = _mm_set1_epi32(-1);
    const __m128i r2_v   = _mm_set1_epi32(32767);
    const __m128i bswap  = e9_bswap_mask();
    const __m128i r9_shuf = _mm_setr_epi8(0,1,0,1, 0,1,0,1, 0,1,0,1, 0,1,0,1); /* spu_ilh(0x203) on host-endian word 0 */
    const __m128i r11_shuf = _mm_setr_epi8(0,-1,0,-1, 0,-1,0,-1, 0,-1,0,-1, 0,-1,0,-1);
    const __m128i k_r4_rev = _mm_setr_epi8(12,13,14,15, 8,9,10,11, 4,5,6,7, 0,1,2,3);
    const __m128i k_r26_shuf = _mm_setr_epi8(15,-1,-1,-1, 11,12,13,14, 7,8,9,10, 3,4,5,6);
    const __m128i k_pop_lut = _mm_setr_epi8(0,1,1,2, 1,2,2,3, 1,2,2,3, 2,3,3,4);
    const __m128i k_0f = _mm_set1_epi8(0x0F);
    const __m128i k_03 = _mm_set1_epi8(0x03);
    const __m128i k_zero = _mm_setzero_si128();
    static const int8_t k_shl_win[32] = {
        -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1,
         0, 1, 2, 3,  4, 5, 6, 7,  8, 9,10,11, 12,13,14,15
    };

    u128 r3 = ctx->gpr[3];
    __m128i r4_rev = _mm_shuffle_epi8(e9_u128_ld(ctx->gpr[4]), k_r4_rev);
    __m128i r5_v = e9_u128_ld(ctx->gpr[5]);
    __m128i r20 = e9_u128_ld(ctx->gpr[20]);
    __m128i r21 = e9_u128_ld(ctx->gpr[21]);
    __m128i r24 = e9_u128_ld(ctx->gpr[24]);
    __m128i r15 = r14_v;
    __m128i r16 = k_zero;
    __m128i r18 = k_zero;
    __m128i r19 = k_zero;
    __m128i r13 = k_zero;
    __m128i r22 = e9_u128_ld(ctx->gpr[22]);
    __m128i r23 = e9_u128_ld(ctx->gpr[23]);
    __m128i r25 = k_zero;
    __m128i r26 = k_zero;
    __m128i r27 = k_zero;
    __m128i r28 = k_zero;
    __m128i r29 = k_zero;
    __m128i r30 = k_zero;
    __m128i r31 = k_zero;
    __m128i r32 = k_zero;

    uint32_t prev_r15_0 = 0xFFFFFFFFu;
    uint32_t prev_r15_1 = 0xFFFFFFFFu;
    uint32_t iters = 0u;
    uint16_t base_hw = 0u;
    uint32_t prev_shift = 0u;

    for (;;) {
        iters++;
        /* Branchless gbb(clgtbi(r4, 0)): r4_rev puts SPU byte 15 at lane 0, SPU byte 0 at lane 15 */
        uint32_t gbb = (~(uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(r4_rev, k_zero))) & 0xFFFFu;
        uint32_t b0 = (uint32_t)_mm_extract_epi8(r4_rev, 15);
        r26 = _mm_shuffle_epi8(r4_rev, k_r26_shuf);

        uint32_t r5_w0 = (uint32_t)_mm_cvtsi128_si32(r5_v);
        uint32_t r5_neg = (0u - (r5_w0 & 15u)) & 0x1Fu;
        uint32_t r28_w0_pre = (b0 >> 1) & 7u; /* rotmi(shlqbii(r4, 4), -29) */

        r24 = _mm_add_epi32(r24, r8_v);
        /* r19_new = spu_shufb(r19, r19, r9) = broadcast prev_shift (halfword) */
        __m128i r19_hw = _mm_set1_epi32((int)((prev_shift << 16) | prev_shift));
        r29 = _mm_and_si128(r26, _mm_set1_epi32(240));
        r20 = e9_shufb_v(r21, r20, r24);
        /* r24 = rotqby(r10, 0 - (r5 & 15)) — strictly bytes 0x02..0x1F (no 0x80/0xC0/0xE0) */
        __m128i r24_rot = _mm_load_si128((const __m128i*)k_r10_rot[r5_neg & 15u]);
        __m128i r24_idx = _mm_xor_si128(r24_rot, k_03);
        uint32_t pc_hi = (uint32_t)__builtin_popcount(b0 & 0xF0u);
        uint32_t r28_cnt = pc_hi << 2;
        /* r29 = shlqbii(r19_hw, 3) */
        r29 = _mm_slli_epi16(r19_hw, 3);
        uint32_t clz_in = 32767u & gbb;
        uint32_t shift_bytes = (clz_in ? (uint32_t)__builtin_clz(clz_in) : 32u) - 16u;
        prev_r15_0 = prev_r15_1;
        prev_r15_1 = gbb;
        r15 = _mm_setr_epi32((int)prev_r15_0, (int)prev_r15_1, 0, 0);

        __m128i r25_ah = _mm_add_epi16(r20, r16);
        uint32_t r30_w0 = b0 >> 5;
        r31 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r5_w0 & 0x3FFF0u))), bswap);
        r28 = _mm_set1_epi32((int)r28_cnt); /* only word 0 used by shufb(r28, r28, r11) */
        r27 = _mm_load_si128((const __m128i*)k_r14_shr[r5_w0 & 15u]);
        r19 = _mm_setr_epi32((int)shift_bytes, 16, 16, 16);
        r32 = _mm_blendv_epi8(_mm_shuffle_epi8(r22, r24_idx), _mm_shuffle_epi8(r23, r24_idx), _mm_slli_epi16(r24_rot, 3));
        /* r22 = mpyhhu(r25_ah, 0x00300000), r23 = mpyui(r25_ah, 48); 48*x = (x<<5)+(x<<4) */
        {
            __m128i hi16 = _mm_srli_epi32(r25_ah, 16);
            __m128i lo16 = _mm_and_si128(r25_ah, _mm_set1_epi32(0xFFFF));
            r22 = _mm_add_epi32(_mm_slli_epi32(hi16, 5), _mm_slli_epi32(hi16, 4));
            r23 = _mm_add_epi32(_mm_slli_epi32(lo16, 5), _mm_slli_epi32(lo16, 4));
        }
        r20 = _mm_load_si128((const __m128i*)k_r17_rot[r28_w0_pre]);
        /* Branchless shift r4 left by shift_bytes (1..16) */
        r4_rev = _mm_shuffle_epi8(r4_rev, _mm_loadu_si128((const __m128i*)(k_shl_win + (16u - shift_bytes))));
        uint32_t r21_sh = (r30_w0 - r28_cnt) & 15u;
        r24 = _mm_shuffle_epi8(_mm_set1_epi32((int)r28_cnt), r11_shuf);
        r25 = e9_selb_v(r31, r32, r27);
        _mm_store_si128((__m128i*)(ls + ((r5_w0 + 0x10u) & 0x3FFF0u)), _mm_shuffle_epi8(r32, bswap));
        base_hw = (uint16_t)(base_hw + (uint16_t)(prev_shift << 3));
        r16 = _mm_set1_epi16((int16_t)base_hw);
        r21 = _mm_load_si128((const __m128i*)k_r6_rot[r21_sh]);
        _mm_store_si128((__m128i*)(ls + (r5_w0 & 0x3FFF0u)), _mm_shuffle_epi8(r25, bswap));

        /* Exact 2-stage delay: r5 += prev_r18; r18 = prev_r13 << 1; r13 = cntb(r26) */
        r5_v = _mm_add_epi32(r18, r5_v);
        r18 = _mm_slli_epi32(r13, 1); /* safe: each byte of cntb is in 0..8 */
        r13 = _mm_add_epi8(
            _mm_shuffle_epi8(k_pop_lut, _mm_and_si128(r26, k_0f)),
            _mm_shuffle_epi8(k_pop_lut, _mm_and_si128(_mm_srli_epi16(r26, 4), k_0f)));
        prev_shift = shift_bytes;

        if (prev_r15_0 == 0u) break;
    }

    /* Final epilogue from 00007D00 (lines after branch) */
    uint32_t r3_w0 = r3._u32[0];
    int16_t s3_0 = (int16_t)(r3._u16[0]);
    int16_t s3_2 = (int16_t)(r3._u16[2]);
    int16_t s3_4 = (int16_t)(r3._u16[4]);
    int16_t s3_6 = (int16_t)(r3._u16[6]);
    __m128i r2_end = _mm_setr_epi32((int32_t)s3_0 * 48, (int32_t)s3_2 * 48, (int32_t)s3_4 * 48, (int32_t)s3_6 * 48);
    uint32_t r5_w0 = (uint32_t)_mm_cvtsi128_si32(r5_v);
    uint32_t r3_neg = (0u - (r5_w0 & 15u)) & 0x1Fu;
    __m128i r6_end = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r5_w0 & 0x3FFF0u))), bswap);
    __m128i r3_end = _mm_load_si128((const __m128i*)k_r14_shr[r5_w0 & 15u]);
    r2_end = _mm_shuffle_epi8(r2_end, r9_shuf);
    r2_end = e9_selb_v(r6_end, r2_end, r3_end);
    _mm_store_si128((__m128i*)(ls + (r5_w0 & 0x3FFF0u)), _mm_shuffle_epi8(r2_end, bswap));
    (void)r3_w0; (void)r2_v; (void)r29; (void)r30; (void)r3_neg;

    /* Write back modified GPRs (matches lifted 00007D00 exit state exactly) */
    ctx->gpr[2]  = e9_u128_st(r2_end);
    ctx->gpr[3]  = e9_u128_st(r3_end);
    ctx->gpr[4]  = e9_u128_st(_mm_shuffle_epi8(r4_rev, k_r4_rev));
    ctx->gpr[5]  = e9_u128_st(r5_v);
    ctx->gpr[6]  = e9_u128_st(r6_end);
    ctx->gpr[13] = e9_u128_st(r13);
    ctx->gpr[15] = e9_u128_st(r15);
    ctx->gpr[16] = e9_u128_st(r16);
    ctx->gpr[18] = e9_u128_st(r18);
    ctx->gpr[19] = e9_u128_st(r19);
    ctx->gpr[20] = e9_u128_st(r20);
    ctx->gpr[21] = e9_u128_st(r21);
    ctx->gpr[22] = e9_u128_st(r22);
    ctx->gpr[23] = e9_u128_st(r23);
    ctx->gpr[24] = e9_u128_st(r24);
    ctx->gpr[25] = e9_u128_st(r25);
    ctx->gpr[26] = e9_u128_st(r26);
    ctx->gpr[27] = e9_u128_st(r27);
    ctx->gpr[28] = e9_u128_st(r28);
    ctx->gpr[31] = e9_u128_st(r31);
    ctx->gpr[32] = e9_u128_st(r32);
    ctx->pc = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(iters + 1u);
    return 1;
}

/* ============================================================================
 * Kernel 7: e9D68::00006598 -> 00006600 (Op 8, 4,772,346 PGO block counts!)
 *   128-byte-stride LS copy. Uses AVX2 32-byte loop when __AVX2__ is defined,
 *   SSE4.1 16-byte loop otherwise. Exact fallback for count==0, non-16B counts,
 *   overlap, or LS wrap.
 * ============================================================================ */
__attribute__((noinline)) static int spu_nk_e9D68_6598_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0)
{
    uint32_t count = r3_in._u32[0] >> 16;
    if (__builtin_expect(count == 0u, 0)) {
        ctx->pc = r0._u32[0] & SPU_LS_MASK;
        ctx->steps += 1u;
        return 1;
    }
    if (__builtin_expect((count & 15u) != 0u || count > 0x3FFF0u, 0)) return 0;

    u128 r5 = spu_rotqbyi(r3_in, 2);
    uint32_t src = (spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0]) & 0x3FFF0u;
    uint32_t dst = (spu_andhi(r5,    -16)._u32[0] + spu_rotqby(r4_in, r5)._u32[0])    & 0x3FFF0u;

    if (__builtin_expect(src + count > 0x40000u || dst + count > 0x40000u, 0)) return 0;
    if (__builtin_expect(dst != src && dst < src + count && src < dst + count, 0)) return 0;

    if (dst != src) {
        uint8_t* __restrict d = ctx->ls + dst;
        const uint8_t* __restrict s = ctx->ls + src;
        uint32_t i = 0u;
#ifdef __AVX2__
        for (; i + 32u <= count; i += 32u) {
            _mm256_storeu_si256((__m256i*)(d + i), _mm256_loadu_si256((const __m256i*)(s + i)));
        }
#endif
        for (; i < count; i += 16u) {
            _mm_store_si128((__m128i*)(d + i), _mm_load_si128((const __m128i*)(s + i)));
        }
    }

    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(((count + 127u) >> 7) + 1u);
    return 1;
}

static inline int spu_nk_e9D68_6598(spu_context* ctx) {
    return spu_nk_e9D68_6598_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0]);
}

/* ============================================================================
 * Kernel 8: e9D68::0000D170 -> 0000D200 (Op 10, 1,815,487 PGO block counts!)
 *   Masked 128-byte-stride copy using 4-bit fsm masks from a descriptor stream.
 *   Skips zero-mask quadwords and does direct 128-bit stores for 0xF masks.
 *   Preserves exact iteration order even under arbitrary aliasing.
 * ============================================================================ */
static inline __attribute__((always_inline)) int e9_check_rodata_d170(const uint8_t* ls) {
    static const uint8_t k_e820[16] = {
        0x00,0x00,0x00,0x10, 0x00,0x20,0x00,0x30, 0x00,0x40,0x00,0x50, 0x00,0x60,0x00,0x70
    };
    __m128i d = _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE820u)),
                              _mm_loadu_si128((const __m128i*)k_e820));
    return _mm_testz_si128(d, d);
}

__attribute__((noinline)) static int spu_nk_e9D68_D170_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata_d170(ls), 0)) return 0;

    static const uint16_t k_base[8] = { 0x00u, 0x10u, 0x20u, 0x30u, 0x40u, 0x50u, 0x60u, 0x70u };
    uint32_t count = r3_in._u32[0] >> 16;
    uint16_t clamp_hw = (uint16_t)((count - 16u) & 112u); /* 0x00, 0x10, ..., 0x70 */
    uint16_t sh_off[8];
    for (int i = 0; i < 8; i++) sh_off[i] = (k_base[i] > clamp_hw) ? clamp_hw : k_base[i];

    u128 r7_in = spu_rotqbyi(r3_in, 2);
    u128 r9_in = spu_rotqbyi(r3_in, 4);
    uint32_t mask_ptr = spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0];
    uint32_t src_base = spu_andhi(r7_in, -16)._u32[0] + spu_rotqby(r4_in, r7_in)._u32[0];
    uint32_t dst_base = spu_andhi(r9_in, -16)._u32[0] + spu_rotqby(r4_in, r9_in)._u32[0];
    uint32_t r15 = src_base + count - 129u;

    /* Pre-check iteration bound before mutating LS (guarantee atomic return 0). */
    uint32_t span = (src_base > r15) ? 0u : (r15 - src_base);
    if (__builtin_expect(span > 0x40000u, 0)) return 0;

    uint32_t r7 = src_base;
    uint32_t mp = mask_ptr;
    uint32_t iters = 0u;
    const __m128i bswap = e9_bswap_mask();
    __m128i r14 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (mp & 0x3FFF0u))), bswap);

    for (;;) {
        iters++;
        int is_last = (r7 > r15);
        const uint16_t* so = is_last ? sh_off : k_base;
        uint32_t w0 = (uint32_t)_mm_extract_epi32(r14, 0);
        uint32_t w1 = (uint32_t)_mm_extract_epi32(r14, 1);
        uint32_t w2 = (uint32_t)_mm_extract_epi32(r14, 2);
        uint32_t w3 = (uint32_t)_mm_extract_epi32(r14, 3);
        uint32_t ws[8] = { w0 >> 16, w0, w1 >> 16, w1, w2 >> 16, w2, w3 >> 16, w3 };

        /* Preserve exact load-all-8-then-write-all-8 semantics if dst overlaps src. */
        uint32_t sa[8], da[8], nb[8];
        __m128i sv[8];
        for (int i = 0; i < 8; i++) {
            nb[i] = ws[i] & 0xFu;
            sa[i] = (r7 + so[i]) & 0x3FFF0u;
            da[i] = (dst_base + (ws[i] & 0xFFF0u)) & 0x3FFF0u;
            if (nb[i] != 0u) sv[i] = _mm_load_si128((const __m128i*)(ls + sa[i]));
        }
        mp += 16u;
        r7 += 128u;
        r14 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (mp & 0x3FFF0u))), bswap);
        __m128i dv[8];
        int da_dup[8] = {0};
        for (int i = 0; i < 8; i++) {
            for (int j = 0; j < i; j++) {
                if (da[j] == da[i] && nb[j] != 0u) { da_dup[i] = 1; break; }
            }
            uint32_t n = nb[i];
            if ((n != 0u && n != 0xFu) || (n == 0u && da_dup[i])) {
                dv[i] = _mm_load_si128((const __m128i*)(ls + da[i]));
            }
        }
        for (int i = 0; i < 8; i++) {
            uint32_t n = nb[i];
            if (n == 0u) {
                if (__builtin_expect(da_dup[i], 0))
                    _mm_store_si128((__m128i*)(ls + da[i]), dv[i]);
                continue;
            }
            if (n == 0xFu) {
                _mm_store_si128((__m128i*)(ls + da[i]), sv[i]);
            } else {
                _mm_store_si128((__m128i*)(ls + da[i]), e9_selb_v(dv[i], sv[i], e9_fsm_nibble(n)));
            }
        }
        if (is_last) break;
    }

    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(iters + 1u);
    return 1;
}

static inline int spu_nk_e9D68_D170(spu_context* ctx) {
    return spu_nk_e9D68_D170_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Kernel 9: e9D68::00007F18 -> 00007F80 (Op 37, 1,607,456 PGO block counts!)
 *   clz-skipping reverse masked 64-byte (4-quadword) copy. Zero rodata deps!
 * ============================================================================ */
__attribute__((noinline)) static int spu_nk_e9D68_7F18_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0)
{
    uint8_t* __restrict ls = ctx->ls;
    u128 r5_in = spu_rotqbyi(r3_in, 2);
    uint32_t r9 = r3_in._u32[0] >> 16;
    uint32_t r6 = (r3_in._u32[0] >> 22) & 0xFFFFFFFCu; /* rotmi(r3, -22) & -4 */
    uint32_t tbl_base = spu_andhi(r5_in, -16)._u32[0] + spu_rotqby(r4_in, r5_in)._u32[0];
    uint32_t tbl_off = ((r3_in._u32[0] & 0xFF0000u) + 0x000F0000u) >> 14; /* rotmi(ahi(andhi(r3,255),15),-14) */
    uint32_t r2 = tbl_base;
    uint32_t r3 = (spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0]) - r6;

    u128 sh_v = spu_splat_u32(128u - r9);
    u128 mask_v = spu_shlqbi(spu_shlqbybi(spu_fsmbi(0xFFFF), sh_v), sh_v);
    u128 r0_tbl = e9_u128_st(e9_ls_ld_i(ls, tbl_base + tbl_off));
    u128 r4 = spu_andc(mask_v, r0_tbl);

    uint64_t r4_hi = ((uint64_t)r4._u32[0] << 32) | (uint64_t)r4._u32[1];
    uint64_t r4_lo = ((uint64_t)r4._u32[2] << 32) | (uint64_t)r4._u32[3];
    const __m128i bswap = e9_bswap_mask();
    __m128i r7_be = _mm_load_si128((const __m128i*)(ls + (r3 & 0x3FFF0u)));
    uint32_t iters = 0u;

    for (;;) {
        iters++;
        /* r0 = gbb(clgtbi(andc(r4, 0xC000_mask), 0)) — clears bytes 0 and 1! */
        uint64_t hi_masked = r4_hi & 0x0000FFFFFFFFFFFFULL;
        uint32_t gbb = 0u;
        if (hi_masked) {
            if (hi_masked & 0x0000FF0000000000ULL) gbb |= 1u << 13;
            if (hi_masked & 0x000000FF00000000ULL) gbb |= 1u << 12;
            if (hi_masked & 0x00000000FF000000ULL) gbb |= 1u << 11;
            if (hi_masked & 0x0000000000FF0000ULL) gbb |= 1u << 10;
            if (hi_masked & 0x000000000000FF00ULL) gbb |= 1u << 9;
            if (hi_masked & 0x00000000000000FFULL) gbb |= 1u << 8;
        }
        if (r4_lo) {
            if (r4_lo & 0xFF00000000000000ULL) gbb |= 1u << 7;
            if (r4_lo & 0x00FF000000000000ULL) gbb |= 1u << 6;
            if (r4_lo & 0x0000FF0000000000ULL) gbb |= 1u << 5;
            if (r4_lo & 0x000000FF00000000ULL) gbb |= 1u << 4;
            if (r4_lo & 0x00000000FF000000ULL) gbb |= 1u << 3;
            if (r4_lo & 0x0000000000FF0000ULL) gbb |= 1u << 2;
            if (r4_lo & 0x000000000000FF00ULL) gbb |= 1u << 1;
            if (r4_lo & 0x00000000000000FFULL) gbb |= 1u << 0;
        }
        uint32_t w0 = (uint32_t)(r4_hi >> 32);
        uint32_t n0 = (w0 >> 28) & 0xFu;
        uint32_t n1 = (w0 >> 24) & 0xFu;
        uint32_t n2 = (w0 >> 20) & 0xFu;
        uint32_t n3 = (w0 >> 16) & 0xFu;

        __m128i s0 = r7_be;
        __m128i s1 = _mm_load_si128((const __m128i*)(ls + ((r3 + 0x10u) & 0x3FFF0u)));
        __m128i s2 = _mm_load_si128((const __m128i*)(ls + ((r3 + 0x20u) & 0x3FFF0u)));
        __m128i s3 = _mm_load_si128((const __m128i*)(ls + ((r3 + 0x30u) & 0x3FFF0u)));
        __m128i d0 = _mm_load_si128((const __m128i*)(ls + (r2 & 0x3FFF0u)));
        __m128i d1 = _mm_load_si128((const __m128i*)(ls + ((r2 + 0x10u) & 0x3FFF0u)));
        __m128i d2 = _mm_load_si128((const __m128i*)(ls + ((r2 + 0x20u) & 0x3FFF0u)));
        __m128i d3 = _mm_load_si128((const __m128i*)(ls + ((r2 + 0x30u) & 0x3FFF0u)));

        uint32_t lz = gbb ? (uint32_t)__builtin_clz(gbb) : 32u;
        uint32_t step = lz << 5;
        uint32_t sh = lz - 16u;
        uint32_t r2_old = r2;
        r3 = (r3 - 512u) + step;
        r2 = (r2 - 512u) + step;

        if (sh >= 16u) {
            r4_hi = 0ULL; r4_lo = 0ULL;
        } else if (sh >= 8u) {
            uint32_t s = (sh - 8u) * 8u;
            r4_hi = r4_lo << s;
            r4_lo = 0ULL;
        } else {
            uint32_t s = sh * 8u;
            r4_hi = (r4_hi << s) | (r4_lo >> (64u - s));
            r4_lo = r4_lo << s;
        }

        if (n0) _mm_store_si128((__m128i*)(ls + (r2_old & 0x3FFF0u)),          e9_selb_v(d0, s0, e9_fsm_nibble(n0)));
        r7_be = _mm_load_si128((const __m128i*)(ls + (r3 & 0x3FFF0u)));
        if (n1) _mm_store_si128((__m128i*)(ls + ((r2_old + 0x10u) & 0x3FFF0u)), e9_selb_v(d1, s1, e9_fsm_nibble(n1)));
        if (n2) _mm_store_si128((__m128i*)(ls + ((r2_old + 0x20u) & 0x3FFF0u)), e9_selb_v(d2, s2, e9_fsm_nibble(n2)));
        if (n3) _mm_store_si128((__m128i*)(ls + ((r2_old + 0x30u) & 0x3FFF0u)), e9_selb_v(d3, s3, e9_fsm_nibble(n3)));

        if (gbb == 0u) break;
    }

    (void)bswap;
    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(iters + 1u);
    return 1;
}

static inline int spu_nk_e9D68_7F18(spu_context* ctx) {
    return spu_nk_e9D68_7F18_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0]);
}

/* ============================================================================
 * Kernel 10: e9D68::0000D068 -> 0000D0C0 (Op 45, 1,787,886 PGO block counts!)
 *   2-at-a-time joint gather + shuffle. Preserves exact iter-0 pipeline
 *   values (reads ctx->gpr[14..19]).
 * ============================================================================ */
static inline __attribute__((always_inline)) int e9_check_rodata_d068(const uint8_t* ls) {
    static const uint8_t k_e490[16] = {
        0x00,0x01,0x02,0x03, 0x10,0x11,0x12,0x13, 0x04,0x05,0x06,0x07, 0x14,0x15,0x16,0x17
    };
    static const uint8_t k_e750[16] = {
        0x00,0x01,0x02,0x03, 0x04,0x05,0x06,0x07, 0x08,0x09,0x0A,0x0B, 0x1C,0x1D,0x1E,0x1F
    };
    __m128i d = _mm_or_si128(
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE490u)), _mm_loadu_si128((const __m128i*)k_e490)),
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE750u)), _mm_loadu_si128((const __m128i*)k_e750)));
    return _mm_testz_si128(d, d);
}

__attribute__((noinline)) static int spu_nk_e9D68_D068_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata_d068(ls), 0)) return 0;

    uint32_t count = r3_in._u32[0] >> 16;
    if (__builtin_expect(count == 0u || (count & 1u) != 0u || count > 4096u, 0)) return 0;
    uint32_t r2 = count + 2u; /* matches ai(r2, 2) before loop entry */

    u128 r5_in = spu_rotqbyi(r3_in, 2);
    uint32_t desc_addr = spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0];
    uint32_t r4 = spu_andhi(r5_in, -16)._u32[0] + spu_rotqby(r4_in, r5_in)._u32[0];
    const __m128i bswap = e9_bswap_mask();
    const __m128i r8_v = _mm_setr_epi32(0x00010203, 0x10111213, 0x04050607, 0x14151617);
    const __m128i r6_v = e9_u128_ld(spu_cdd(spu_il(0), 8));
    const uint32_t r9 = 0xE750u;

    uint32_t r7 = e9_ls_ld_be32(ls, desc_addr + 0x20u);
    uint32_t r3 = e9_ls_ld_be32(ls, desc_addr + 0x0u);
    uint32_t r5 = r4 + (count << 3);
    uint32_t r11 = r7 + 16u;
    uint32_t r12 = r7 + 32u;

    __m128i r10 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r4 & 0x3FFF0u))), bswap);
    __m128i r13 = _mm_srli_si128(r10, 8);
    __m128i r14 = e9_u128_ld(ctx->gpr[14]);
    __m128i r15 = e9_u128_ld(ctx->gpr[15]);
    __m128i r16 = e9_u128_ld(ctx->gpr[16]);
    __m128i r17 = e9_u128_ld(ctx->gpr[17]);
    __m128i r18 = e9_u128_ld(ctx->gpr[18]);
    __m128i r19 = e9_u128_ld(ctx->gpr[19]);
    uint32_t iters = 0u;

    for (;;) {
        iters++;
        uint32_t r10_w0 = (uint32_t)_mm_extract_epi32(r10, 0);
        uint32_t r10_w1 = (uint32_t)_mm_extract_epi32(r10, 1);
        uint32_t r13_w0 = (uint32_t)_mm_extract_epi32(r13, 0);
        uint32_t r13_w1 = (uint32_t)_mm_extract_epi32(r13, 1);

        r14 = e9_shufb_v(r14, r15, r8_v);
        r17 = e9_shufb_v(r17, r18, r8_v);
        r10 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r4 & 0x3FFF0u))), bswap);
        r2 -= 2u;
        r18 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((r10_w1 + r5) & 0x3FFF0u))), bswap);
        r4 += 16u;
        __m128i r22 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((r13_w1 + r5) & 0x3FFF0u))), bswap);
        uint32_t r20_w0 = r10_w1 >> 14;
        r15 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (((r10_w0 >> 16) + r9) & 0x3FFF0u))), bswap);
        uint32_t r21_w0 = r13_w1 >> 14;
        __m128i r23 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (((r13_w0 >> 16) + r9) & 0x3FFF0u))), bswap);
        r16 = e9_shufb_v(r16, r14, r6_v);
        r17 = e9_shufb_v(r19, r17, r6_v);
        r13 = _mm_srli_si128(r10, 8);
        uint32_t nr10_w0 = (uint32_t)_mm_extract_epi32(r10, 0);
        uint32_t nr13_w0 = (uint32_t)_mm_extract_epi32(r13, 0);
        r14 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((nr10_w0 + r7) & 0x3FFF0u))), bswap);
        r16 = e9_shufb_v(r16, r18, r15);
        r19 = e9_shufb_v(r17, r22, r23);
        r15 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((nr10_w0 + r11) & 0x3FFF0u))), bswap);
        r17 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((nr13_w0 + r7) & 0x3FFF0u))), bswap);
        r18 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((nr13_w0 + r11) & 0x3FFF0u))), bswap);
        _mm_store_si128((__m128i*)(ls + ((r20_w0 + r3) & 0x3FFF0u)), _mm_shuffle_epi8(r16, bswap));
        _mm_store_si128((__m128i*)(ls + ((r21_w0 + r3) & 0x3FFF0u)), _mm_shuffle_epi8(r19, bswap));
        r16 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((nr10_w0 + r12) & 0x3FFF0u))), bswap);
        r19 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((nr13_w0 + r12) & 0x3FFF0u))), bswap);
        if (r2 == 0u) break;
    }

    ctx->gpr[14] = e9_u128_st(r14);
    ctx->gpr[15] = e9_u128_st(r15);
    ctx->gpr[16] = e9_u128_st(r16);
    ctx->gpr[17] = e9_u128_st(r17);
    ctx->gpr[18] = e9_u128_st(r18);
    ctx->gpr[19] = e9_u128_st(r19);
    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(iters + 1u);
    return 1;
}

static inline int spu_nk_e9D68_D068(spu_context* ctx) {
    return spu_nk_e9D68_D068_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Kernel 11: e9D68::00005948 -> 000059C0 (Op 22, 3,104,927 PGO block counts!)
 *   Packed 16-bit integer-to-float vector/scale decompression (48B -> 8x16B).
 *   Preserves exact iter-0 pipeline values (reads ctx->gpr[20..25]).
 * ============================================================================ */
static inline __attribute__((always_inline)) int e9_check_rodata_5948(const uint8_t* ls) {
    static const uint8_t k_e570[16] = {
        0x00,0x01,0x80,0x80, 0x02,0x03,0x80,0x80, 0x04,0x05,0x80,0x80, 0x06,0x07,0x80,0x80
    };
    static const uint8_t k_e4c0[16] = {
        0x00,0x01,0x02,0x03, 0x04,0x05,0x06,0x07, 0x1C,0x1D,0x1E,0x1F, 0x80,0x80,0x80,0x80
    };
    static const uint8_t k_e530[16] = {
        0x0C,0x0D,0x0E,0x0F, 0x1C,0x1D,0x1E,0x1F, 0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80
    };
    __m128i d = _mm_or_si128(
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE570u)), _mm_loadu_si128((const __m128i*)k_e570)),
        _mm_or_si128(
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE4C0u)), _mm_loadu_si128((const __m128i*)k_e4c0)),
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE530u)), _mm_loadu_si128((const __m128i*)k_e530))));
    return _mm_testz_si128(d, d);
}

__attribute__((noinline)) static int spu_nk_e9D68_5948_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata_5948(ls), 0)) return 0;

    u128 r7_in = spu_rotqbyi(r3_in, 2);
    uint32_t desc_addr = spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0];
    uint32_t r4 = spu_andhi(r7_in, -16)._u32[0] + spu_rotqby(r4_in, r7_in)._u32[0];
    uint32_t cnt = r3_in._u32[0] >> 16;
    uint32_t r2 = r4 + (cnt << 1);
    if (__builtin_expect((int32_t)r2 > (int32_t)r4 && (uint32_t)(r2 - r4) > 65536u, 0)) return 0;

    const __m128i bswap = e9_bswap_mask();
    const __m128i m_w_mask = _mm_setr_epi32(-1, -1, -1, 0); /* fsmbi(0xFFF0) */
    const __m128  f_scale = _mm_castsi128_ps(_mm_set1_epi32(0x77800000));
    const __m128i c_7000  = _mm_set1_epi32(0x70000000);
    /* Precomputed SSSE3 shuffle masks for the 6 unpacks from 3 raw BE quadwords (48B)! */
    const __m128i s_e570 = _mm_setr_epi8(1,0,-1,-1, 3,2,-1,-1, 5,4,-1,-1, 7,6,-1,-1);
    const __m128i s_e570_p8 = _mm_setr_epi8(9,8,-1,-1, 11,10,-1,-1, 13,12,-1,-1, 15,14,-1,-1);
    const __m128i s_e4c0 = _mm_setr_epi8(0,1,2,3, 4,5,6,7, 28,29,30,31, -1,-1,-1,-1);
    const __m128i s_e530 = _mm_setr_epi8(12,13,14,15, 28,29,30,31, -1,-1,-1,-1, -1,-1,-1,-1);
    const __m128i sh_0 = _mm_setr_epi8(3,2,-1,-1, 1,0,-1,-1, 7,6,-1,-1, 5,4,-1,-1);
    const __m128i sh_1_a = _mm_setr_epi8(11,10,-1,-1, 9,8,-1,-1, 15,14,-1,-1, 13,12,-1,-1);
    const __m128i sh_1_b = _mm_setr_epi8(-1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1);
    (void)s_e570; (void)s_e570_p8; (void)s_e4c0; (void)s_e530; (void)sh_0; (void)sh_1_a; (void)sh_1_b;

    const __m128i r5_v  = _mm_setr_epi32(0x00018080, 0x02038080, 0x04058080, 0x06078080);
    const __m128i r8_v  = _mm_setr_epi32(0x02038282, 0x04058282, 0x06078282, 0x08098282);
    const __m128i r11_v = _mm_setr_epi32(0x08098080, 0x0A0B8080, 0x0C0D8080, 0x10118080); /* wait: verify exact r11/r14/r15 */
    const __m128i r14_v = _mm_setr_epi32(0x0A0B8282, 0x0C0D8282, 0x0E0F8282, 0x10118282);
    const __m128i r15_v = _mm_setr_epi32(0x0A0B8282, 0x0E0F8282, 0x10118282, 0x12138282);
    /* Compute exact r8, r11, r14, r15 identically to 00005948 prologue: */
    const u128 p_r5  = e9_u128_st(r5_v);
    const u128 p_r7  = spu_orbi(p_r5, 8);
    const u128 p_r8i = spu_ilh(0x202);
    const u128 p_r11i = spu_rotqbii(p_r8i, 3);
    const u128 p_r14 = spu_a(p_r7, p_r8i);
    const u128 p_r0  = spu_shlqbyi(p_r11i, 4);
    const u128 p_r8a = spu_a(p_r8i, p_r5);
    const u128 p_r11 = spu_rotqbyi(p_r14, 4);
    const u128 p_r15 = spu_or(p_r8a, p_r0);
    const u128 p_r8  = spu_rotqbyi(p_r8a, 4);
    const __m128i mr5  = e9_u128_ld(p_r5);
    const __m128i mr7  = e9_u128_ld(p_r7);
    const __m128i mr8  = e9_u128_ld(p_r8);
    const __m128i mr11 = e9_u128_ld(p_r11);
    const __m128i mr14 = e9_u128_ld(p_r14);
    const __m128i mr15 = e9_u128_ld(p_r15);
    const __m128i mr13 = _mm_setr_epi32(0x00010203, 0x04050607, 0x1C1D1E1F, 0x80808080);
    const __m128i mr19 = _mm_setr_epi32(0x0C0D0E0F, 0x1C1D1E1F, 0x80808080, 0x80808080);
    (void)r8_v; (void)r11_v; (void)r14_v; (void)r15_v;

    uint32_t r3 = e9_ls_ld_be32(ls, desc_addr + 0x20u);
    uint32_t r16 = r2;
    __m128i r12 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r4 & 0x3FFF0u))), bswap);
    __m128i r20 = e9_u128_ld(ctx->gpr[20]);
    __m128i r21 = e9_u128_ld(ctx->gpr[21]);
    __m128i r22 = e9_u128_ld(ctx->gpr[22]);
    __m128i r23 = e9_u128_ld(ctx->gpr[23]);
    __m128i r24 = e9_u128_ld(ctx->gpr[24]);
    __m128i r25 = e9_u128_ld(ctx->gpr[25]);
    uint32_t iters = 0u;

    for (;;) {
        iters++;
        int keep_going = ((int32_t)r2 > (int32_t)r4);
        /* r20..r25: clear exponent top 3 bits (bits 30..28) -> guaranteed finite, multiply by 2^112. */
        __m128 f20 = _mm_mul_ps(_mm_castsi128_ps(_mm_andnot_si128(c_7000, r20)), f_scale);
        __m128 f21 = _mm_mul_ps(_mm_castsi128_ps(_mm_andnot_si128(c_7000, r21)), f_scale);
        __m128 f22 = _mm_mul_ps(_mm_castsi128_ps(_mm_andnot_si128(c_7000, r22)), f_scale);
        __m128 f23 = _mm_mul_ps(_mm_castsi128_ps(_mm_andnot_si128(c_7000, r23)), f_scale);
        __m128 f24 = _mm_mul_ps(_mm_castsi128_ps(_mm_andnot_si128(c_7000, r24)), f_scale);
        __m128 f25 = _mm_mul_ps(_mm_castsi128_ps(_mm_andnot_si128(c_7000, r25)), f_scale);

        __m128i p20 = _mm_castps_si128(f20);
        __m128i p21 = _mm_castps_si128(f21);
        __m128i p22 = _mm_castps_si128(f22);
        __m128i p23 = _mm_castps_si128(f23);
        __m128i p24 = _mm_castps_si128(f24);
        __m128i p25 = _mm_castps_si128(f25);

        __m128i r26 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r16 & 0x3FFF0u))), bswap);
        __m128i r27 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((r16 + 0x10u) & 0x3FFF0u))), bswap);
        __m128i r28 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((r16 + 0x20u) & 0x3FFF0u))), bswap);
        r16 += 48u;

        uint32_t w0 = (uint32_t)_mm_extract_epi32(r12, 0);
        uint32_t w1 = (uint32_t)_mm_extract_epi32(r12, 1);
        uint32_t w2 = (uint32_t)_mm_extract_epi32(r12, 2);
        uint32_t w3 = (uint32_t)_mm_extract_epi32(r12, 3);
        uint32_t o0 = r3 + ((w3 << 16) | (w0 >> 16));             /* r29 = rotqbyi(r12, -2) */
        uint32_t o1 = r3 + w1;                                     /* r30 = rotqbyi(r12, 4)  */
        uint32_t o2 = r3 + (w1 >> 16);                             /* r39 = rotmi(r30, -16)  */
        uint32_t o3 = r3 + w0;                                     /* r12                    */
        uint32_t o4 = r3 + ((w1 << 16) | (w2 >> 16));             /* r31 = rotqbyi(r12, 6)  */
        uint32_t o5 = r3 + w2;                                     /* r35 = rotqbyi(r12, 8)  */
        uint32_t o6 = r3 + ((w2 << 16) | (w3 >> 16));             /* r36 = rotqbyi(r12, 10) */
        uint32_t o7 = r3 + w3;                                     /* r38 = rotqbyi(r12, 12) */

        __m128i out3 = _mm_setr_epi32(_mm_extract_epi32(p20, 3), _mm_extract_epi32(p22, 3), _mm_extract_epi32(p21, 3), 0);
        __m128i out5 = _mm_setr_epi32(_mm_extract_epi32(p23, 3), _mm_extract_epi32(p25, 3), _mm_extract_epi32(p24, 3), 0);
        (void)mr13; (void)mr19;

        _mm_store_si128((__m128i*)(ls + (o0 & 0x3FFF0u)), _mm_shuffle_epi8(_mm_and_si128(p20, m_w_mask), bswap));
        _mm_store_si128((__m128i*)(ls + (o1 & 0x3FFF0u)), _mm_shuffle_epi8(_mm_and_si128(p22, m_w_mask), bswap));
        _mm_store_si128((__m128i*)(ls + (o2 & 0x3FFF0u)), _mm_shuffle_epi8(_mm_and_si128(p21, m_w_mask), bswap));
        _mm_store_si128((__m128i*)(ls + (o3 & 0x3FFF0u)), _mm_shuffle_epi8(out3, bswap));
        _mm_store_si128((__m128i*)(ls + (o4 & 0x3FFF0u)), _mm_shuffle_epi8(_mm_and_si128(p23, m_w_mask), bswap));
        _mm_store_si128((__m128i*)(ls + (o5 & 0x3FFF0u)), _mm_shuffle_epi8(out5, bswap));
        _mm_store_si128((__m128i*)(ls + (o6 & 0x3FFF0u)), _mm_shuffle_epi8(_mm_and_si128(p24, m_w_mask), bswap));
        r12 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r4 & 0x3FFF0u))), bswap);
        _mm_store_si128((__m128i*)(ls + (o7 & 0x3FFF0u)), _mm_shuffle_epi8(_mm_and_si128(p25, m_w_mask), bswap));

        r20 = _mm_srai_epi32(e9_shufb_v(r26, r26, mr5),  3);
        r21 = _mm_srai_epi32(e9_shufb_v(r26, r27, mr11), 3);
        r22 = _mm_srai_epi32(e9_shufb_v(r26, r27, mr15), 3);
        r23 = _mm_srai_epi32(e9_shufb_v(r27, r27, mr7),  3);
        r24 = _mm_srai_epi32(e9_shufb_v(r28, r28, mr8),  3);
        r25 = _mm_srai_epi32(e9_shufb_v(r28, r28, mr14), 3);
        r4 += 16u;
        if (!keep_going) break;
    }

    ctx->gpr[20] = e9_u128_st(r20);
    ctx->gpr[21] = e9_u128_st(r21);
    ctx->gpr[22] = e9_u128_st(r22);
    ctx->gpr[23] = e9_u128_st(r23);
    ctx->gpr[24] = e9_u128_st(r24);
    ctx->gpr[25] = e9_u128_st(r25);
    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(iters + 1u);
    return 1;
}

static inline int spu_nk_e9D68_5948(spu_context* ctx) {
    return spu_nk_e9D68_5948_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Kernel 12: e9D68::00005DE8 -> 00005E80 (Op 24, 5,857,692 PGO block counts!)
 *   Edge-Anim quantized quaternion decompression (2x4 packed quats per iter).
 *   Preserves exact pipeline state (reads ctx->gpr[28..39]), exact operand
 *   order, and exact spu_frsqest/spu_fi reciprocal-sqrt refinement.
 * ============================================================================ */
static inline __attribute__((always_inline)) int e9_check_rodata_5de8(const uint8_t* ls) {
    static const uint8_t k_e5e0[16] = {
        0x80,0x80,0x00,0x01, 0x80,0x80,0x06,0x07, 0x80,0x80,0x0C,0x0D, 0x80,0x80,0x12,0x13
    };
    static const uint8_t k_e590[16] = {
        0x02,0x03,0x04,0x05, 0x08,0x09,0x0A,0x0B, 0x0E,0x0F,0x10,0x11, 0x14,0x15,0x16,0x17
    };
    static const uint8_t k_e690[16] = {
        0x0C,0x0D,0x0E,0x0F, 0x04,0x05,0x06,0x07, 0x08,0x09,0x0A,0x0B, 0x00,0x01,0x02,0x03
    };
    static const uint8_t k_e6a0[16] = {
        0x00,0x01,0x02,0x03, 0x0C,0x0D,0x0E,0x0F, 0x08,0x09,0x0A,0x0B, 0x04,0x05,0x06,0x07
    };
    static const uint8_t k_e6b0[16] = {
        0x00,0x01,0x02,0x03, 0x04,0x05,0x06,0x07, 0x0C,0x0D,0x0E,0x0F, 0x08,0x09,0x0A,0x0B
    };
    static const uint8_t k_e6c0[16] = {
        0x00,0x01,0x02,0x03, 0x04,0x05,0x06,0x07, 0x08,0x09,0x0A,0x0B, 0x0C,0x0D,0x0E,0x0F
    };
    if (!e9_check_rodata(ls, 0)) return 0;
    __m128i d = _mm_or_si128(
        _mm_or_si128(
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE5E0u)), _mm_loadu_si128((const __m128i*)k_e5e0)),
            _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE590u)), _mm_loadu_si128((const __m128i*)k_e590))),
        _mm_or_si128(
            _mm_or_si128(
                _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE690u)), _mm_loadu_si128((const __m128i*)k_e690)),
                _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE6A0u)), _mm_loadu_si128((const __m128i*)k_e6a0))),
            _mm_or_si128(
                _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE6B0u)), _mm_loadu_si128((const __m128i*)k_e6b0)),
                _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE6C0u)), _mm_loadu_si128((const __m128i*)k_e6c0)))));
    return _mm_testz_si128(d, d);
}

static inline __attribute__((always_inline)) __m128i e9_5de8_perm_ld(uint32_t off) {
    static const __attribute__((aligned(16))) uint32_t k_perm[4][4] = {
        { 0x0C0D0E0Fu, 0x04050607u, 0x08090A0Bu, 0x00010203u },
        { 0x00010203u, 0x0C0D0E0Fu, 0x08090A0Bu, 0x04050607u },
        { 0x00010203u, 0x04050607u, 0x0C0D0E0Fu, 0x08090A0Bu },
        { 0x00010203u, 0x04050607u, 0x08090A0Bu, 0x0C0D0E0Fu },
    };
    return _mm_load_si128((const __m128i*)k_perm[(off >> 4) & 3u]);
}

__attribute__((noinline)) static int spu_nk_e9D68_5DE8_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata_5de8(ls), 0)) return 0;

    u128 r5_in = spu_rotqbyi(r3_in, 2);
    uint32_t desc_addr = spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0];
    uint32_t r4 = spu_andhi(r5_in, -16)._u32[0] + spu_rotqby(r4_in, r5_in)._u32[0];
    uint32_t cnt = r3_in._u32[0] >> 16;
    uint32_t r7 = r4 + (cnt << 1);
    if (__builtin_expect((int32_t)r7 > (int32_t)r4 && (uint32_t)(r7 - r4) > 65536u, 0)) return 0;

    const __m128i bswap = e9_bswap_mask();
    const __m128i r10_v = _mm_setr_epi32(0x00010203, 0x10111213, 0x04050607, 0x14151617);
    const __m128i r5_v  = _mm_setr_epi32(0x08090A0B, 0x0C0D0E0F, 0x10111213, 0x14151617);
    const __m128i r13_v = e9_u128_ld(spu_orbi(e9_u128_st(r10_v), 8));
    const __m128i r14_v = _mm_setr_epi32(0x04050607, 0x14151617, 0x00010203, 0x10111213); /* rotqbyi(r10, 8) */
    const __m128i r20_v = e9_u128_ld(spu_rotqbyi(e9_u128_st(r13_v), 8));
    const __m128i r9_v  = _mm_setr_epi32(0x80800001, 0x80800607, 0x80800C0D, 0x80801213);
    const __m128i r11_v = _mm_setr_epi32(0x02030405, 0x08090A0B, 0x0E0F1011, 0x14151617);
    const __m128i r22_v = _mm_add_epi32(r9_v,  _mm_set1_epi32(0x08080808));
    const __m128i r8_v  = _mm_add_epi32(r11_v, _mm_set1_epi32(0x08080808));
    const __m128i r12_v = _mm_set1_epi32(0x7FFF);
    const __m128i r18_v = _mm_setr_epi32(0, 0, -1, -1); /* fsmbi(0xFF) */
    const __m128  r17_v = _mm_set1_ps(1.0f);            /* 0x3F800000 */
    const __m128  r19_v = _mm_set1_ps(0.5f);            /* 0x3F000000 */
    const __m128  r25_v = _mm_castsi128_ps(_mm_set1_epi32((int)0xBF3504F3u));
    const __m128  r26_v = _mm_castsi128_ps(_mm_set1_epi32(0x37B504F3));
    const __m128  r27_v = _mm_castsi128_ps(_mm_set1_epi32(0x383504F3));

    const uint32_t r2 = 0xE690u;
    const uint32_t r3 = e9_ls_ld_be32(ls, desc_addr + 0x20u);
    uint32_t r15 = r7;
    __m128i r21 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r4 & 0x3FFF0u))), bswap);
    __m128i r23 = r21;
    __m128i r24 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r15 & 0x3FFF0u))), bswap);

    __m128i r28 = e9_u128_ld(ctx->gpr[28]);
    __m128i r29 = e9_u128_ld(ctx->gpr[29]);
    __m128i r30 = e9_u128_ld(ctx->gpr[30]);
    __m128i r31 = e9_u128_ld(ctx->gpr[31]);
    __m128i r32 = e9_u128_ld(ctx->gpr[32]);
    __m128i r33 = e9_u128_ld(ctx->gpr[33]);
    __m128i r34 = e9_u128_ld(ctx->gpr[34]);
    __m128i r35 = e9_u128_ld(ctx->gpr[35]);
    __m128i r36 = e9_u128_ld(ctx->gpr[36]);
    __m128i r37 = e9_u128_ld(ctx->gpr[37]);
    __m128i r38 = e9_u128_ld(ctx->gpr[38]);
    __m128i r39 = e9_u128_ld(ctx->gpr[39]);
    uint32_t iters = 0u;

    /* Ensure iter 0 matches lifted r2/r32..r33 lookup even if caller left arbitrary values. */
    for (;;) {
        iters++;
        int keep_going = ((int32_t)r7 > (int32_t)r4);
        r28 = e9_u128_ld(spu_fi(e9_u128_st(r29), e9_u128_st(r28)));

        __m128i r40 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((r15 + 0x10u) & 0x3FFF0u))), bswap);
        __m128i r41 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((r15 + 0x20u) & 0x3FFF0u))), bswap);
        uint32_t r21_w0 = (uint32_t)_mm_extract_epi32(r21, 0);
        uint32_t r21_w1 = (uint32_t)_mm_extract_epi32(r21, 1);
        uint32_t r21_w2 = (uint32_t)_mm_extract_epi32(r21, 2);
        uint32_t r21_w3 = (uint32_t)_mm_extract_epi32(r21, 3);
        __m128i r45_save = r38;
        r15 += 48u;

        __m128 f29 = spu__xfq(_mm_castsi128_ps(r29));
        __m128 f28 = spu__xfq(_mm_castsi128_ps(r28));
        __m128 f30 = spu__xfq(_mm_castsi128_ps(r30));
        __m128 f31 = spu__xfq(_mm_castsi128_ps(r31));
        __m128 f21 = _mm_mul_ps(f31, f30);
        __m128 f38 = _mm_mul_ps(f29, f28);
        __m128 f49 = _mm_mul_ps(r19_v, f30);
        __m128 f51 = _mm_mul_ps(f28, r19_v);

        __m128i r47 = e9_shufb_v(r24, r40, r11_v);
        __m128i r48 = e9_shufb_v(r40, r41, r8_v);
        __m128i r50 = e9_shufb_v(r24, r40, r9_v);
        __m128i r40_s = e9_shufb_v(r40, r41, r22_v);
        r24 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r15 & 0x3FFF0u))), bswap);

        f21 = _mm_fnmadd_ps(f30, f21, r17_v);
        f38 = _mm_fnmadd_ps(f38, f28, r17_v);

        /* Load 8 permutation masks (matching r2 + r32/r33 byte offsets verbatim). */
        uint32_t m32_0 = (uint32_t)_mm_extract_epi32(r32, 0);
        uint32_t m32_1 = (uint32_t)_mm_extract_epi32(r32, 1);
        uint32_t m32_2 = (uint32_t)_mm_extract_epi32(r32, 2);
        uint32_t m32_3 = (uint32_t)_mm_extract_epi32(r32, 3);
        uint32_t m33_0 = (uint32_t)_mm_extract_epi32(r33, 0);
        uint32_t m33_1 = (uint32_t)_mm_extract_epi32(r33, 1);
        uint32_t m33_2 = (uint32_t)_mm_extract_epi32(r33, 2);
        uint32_t m33_3 = (uint32_t)_mm_extract_epi32(r33, 3);
        __m128i pm0 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((r2 + m32_0) & 0x3FFF0u))), bswap);
        __m128i pm1 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((r2 + m32_1) & 0x3FFF0u))), bswap);
        __m128i pm2 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((r2 + m32_2) & 0x3FFF0u))), bswap);
        __m128i pm3 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((r2 + m32_3) & 0x3FFF0u))), bswap);
        __m128i pm4 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((r2 + m33_0) & 0x3FFF0u))), bswap);
        __m128i pm5 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((r2 + m33_1) & 0x3FFF0u))), bswap);
        __m128i pm6 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((r2 + m33_2) & 0x3FFF0u))), bswap);
        __m128i pm7 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + ((r2 + m33_3) & 0x3FFF0u))), bswap);

        __m128 c41 = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(r47, 2), r12_v));
        __m128 c52 = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(r48, 2), r12_v));
        __m128 c55 = _mm_cvtepi32_ps(_mm_srli_epi32(r47, 17));
        __m128 c29 = _mm_cvtepi32_ps(_mm_srli_epi32(r48, 17));
        __m128 c50 = _mm_cvtepi32_ps(r50);
        __m128 c35 = _mm_cvtepi32_ps(r40_s);

        f21 = _mm_fmadd_ps(f49, f21, f30);
        f28 = _mm_fmadd_ps(f51, f38, f28);
        f38 = _mm_fmadd_ps(c41, r27_v, r25_v);
        f31 = _mm_mul_ps(f31, f21);
        f28 = _mm_mul_ps(f29, f28);
        __m128 f39 = _mm_fmadd_ps(r27_v, c52, r25_v);
        __m128 f36 = _mm_fmadd_ps(c55, r27_v, r25_v);
        __m128 f37 = _mm_fmadd_ps(c29, r27_v, r25_v);
        __m128 f34 = _mm_fmadd_ps(c50, r26_v, r25_v);
        __m128 f35 = _mm_fmadd_ps(c35, r26_v, r25_v);

        r21 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r4 & 0x3FFF0u))), bswap);
        r4 += 16u;

        __m128i i34 = _mm_castps_si128(spu__xfq(_mm_castsi128_ps(r34)));
        __m128i i35 = _mm_castps_si128(spu__xfq(_mm_castsi128_ps(r35)));
        __m128i i36 = _mm_castps_si128(spu__xfq(_mm_castsi128_ps(r36)));
        __m128i i37 = _mm_castps_si128(spu__xfq(_mm_castsi128_ps(r37)));
        __m128i i31 = _mm_castps_si128(f31);
        __m128i i45 = r45_save;
        __m128i i57 = _mm_castps_si128(spu__xfq(_mm_castsi128_ps(r39)));
        __m128i i28 = _mm_castps_si128(f28);
        /* Use raw r34..r39 bit patterns for exact bit-copy transpose (matching shufb)! */
        i34 = r34; i35 = r35; i36 = r36; i37 = r37; i57 = r39;

        __m128i r52 = e9_shufb_v(i34, i36, r10_v);
        __m128i t34 = e9_shufb_v(i34, i36, r13_v);
        __m128i r51 = e9_shufb_v(i35, i37, r10_v);
        __m128i r58 = e9_shufb_v(i35, i37, r13_v);
        __m128i t40 = e9_shufb_v(i45, i31, r14_v);
        __m128i t31 = e9_shufb_v(i45, i31, r20_v);
        __m128i t45 = e9_shufb_v(i57, i28, r14_v);
        __m128i t28 = e9_shufb_v(i57, i28, r20_v);

        __m128i r55 = e9_shufb_v(r52, t40, r5_v);
        __m128i r60 = e9_shufb_v(t34, t31, r5_v);
        __m128i s52 = e9_shufb_v(r51, t45, r5_v);
        __m128i r61 = e9_shufb_v(r58, t28, r5_v);

        __m128i o0 = e9_shufb_v(e9_selb_v(r52, t40, r18_v), e9_selb_v(r52, t40, r18_v), pm0);
        __m128i o1 = e9_shufb_v(r55, r55, pm1);
        __m128i o2 = e9_shufb_v(e9_selb_v(t34, t31, r18_v), e9_selb_v(t34, t31, r18_v), pm2);
        __m128i o3 = e9_shufb_v(r60, r60, pm3);
        __m128i o4 = e9_shufb_v(e9_selb_v(r51, t45, r18_v), e9_selb_v(r51, t45, r18_v), pm4);
        __m128i o5 = e9_shufb_v(s52, s52, pm5);
        __m128i o6 = e9_shufb_v(e9_selb_v(r58, t28, r18_v), e9_selb_v(r58, t28, r18_v), pm6);
        __m128i o7 = e9_shufb_v(r61, r61, pm7);

        uint32_t d_w0 = (uint32_t)_mm_extract_epi32(r23, 0);
        uint32_t d_w1 = (uint32_t)_mm_extract_epi32(r23, 1);
        uint32_t d_w2 = (uint32_t)_mm_extract_epi32(r23, 2);
        uint32_t d_w3 = (uint32_t)_mm_extract_epi32(r23, 3);
        _mm_store_si128((__m128i*)(ls + ((r3 + (r21_w0 >> 16)) & 0x3FFF0u)), _mm_shuffle_epi8(o0, bswap));
        _mm_store_si128((__m128i*)(ls + ((r3 + d_w0)           & 0x3FFF0u)), _mm_shuffle_epi8(o1, bswap));
        _mm_store_si128((__m128i*)(ls + ((r3 + (r21_w1 >> 16)) & 0x3FFF0u)), _mm_shuffle_epi8(o2, bswap));
        _mm_store_si128((__m128i*)(ls + ((r3 + d_w1)           & 0x3FFF0u)), _mm_shuffle_epi8(o3, bswap));
        _mm_store_si128((__m128i*)(ls + ((r3 + (r21_w2 >> 16)) & 0x3FFF0u)), _mm_shuffle_epi8(o4, bswap));
        _mm_store_si128((__m128i*)(ls + ((r3 + d_w2)           & 0x3FFF0u)), _mm_shuffle_epi8(o5, bswap));
        _mm_store_si128((__m128i*)(ls + ((r3 + (r21_w3 >> 16)) & 0x3FFF0u)), _mm_shuffle_epi8(o6, bswap));
        _mm_store_si128((__m128i*)(ls + ((r3 + d_w3)           & 0x3FFF0u)), _mm_shuffle_epi8(o7, bswap));

        __m128 n29 = _mm_fnmadd_ps(f38, f38, r17_v);
        __m128 n57 = _mm_fnmadd_ps(f39, f39, r17_v);
        n29 = _mm_fnmadd_ps(f36, f36, n29);
        n57 = _mm_fnmadd_ps(f37, f37, n57);
        r31 = _mm_castps_si128(_mm_fnmadd_ps(f34, f34, n29));
        r29 = _mm_castps_si128(_mm_fnmadd_ps(f35, f35, n57));

        r32 = _mm_slli_epi32(_mm_and_si128(r47, _mm_set1_epi32(3)), 4);
        r33 = _mm_slli_epi32(_mm_and_si128(r48, _mm_set1_epi32(3)), 4);
        r34 = _mm_castps_si128(f34);
        r35 = _mm_castps_si128(f35);
        r36 = _mm_castps_si128(f36);
        r37 = _mm_castps_si128(f37);
        r38 = _mm_castps_si128(f38);
        r39 = _mm_castps_si128(f39);
        u128 r30_u = spu_frsqest(e9_u128_st(r31));
        u128 r28_u = spu_frsqest(e9_u128_st(r29));
        r30 = e9_u128_ld(spu_fi(e9_u128_st(r31), r30_u));
        r28 = e9_u128_ld(r28_u);
        r23 = r21;
        if (!keep_going) break;
    }

    ctx->gpr[28] = e9_u128_st(r28);
    ctx->gpr[29] = e9_u128_st(r29);
    ctx->gpr[30] = e9_u128_st(r30);
    ctx->gpr[31] = e9_u128_st(r31);
    ctx->gpr[32] = e9_u128_st(r32);
    ctx->gpr[33] = e9_u128_st(r33);
    ctx->gpr[34] = e9_u128_st(r34);
    ctx->gpr[35] = e9_u128_st(r35);
    ctx->gpr[36] = e9_u128_st(r36);
    ctx->gpr[37] = e9_u128_st(r37);
    ctx->gpr[38] = e9_u128_st(r38);
    ctx->gpr[39] = e9_u128_st(r39);
    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(iters + 1u);
    return 1;
}

static inline int spu_nk_e9D68_5DE8(spu_context* ctx) {
    return spu_nk_e9D68_5DE8_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Kernel 13: e9D68::00009978 -> 00009A40 (Op 16, 4,933,920 PGO block counts!)
 *   4-lane quaternion SLERP / blend (exact 3-stage pipeline with e9_transpose4
 *   and exact spu_frsqest/spu_fi).
 * ============================================================================ */
static inline __attribute__((always_inline)) int e9_check_rodata_9978(const uint8_t* ls) {
    static const uint8_t k_e7d0[16] = {
        0x3F,0xC9,0x0F,0xDB, 0xBE,0x2A,0xA8,0xEB, 0x3C,0x08,0x38,0xB4, 0xB9,0x42,0x6D,0x4D
    };
    static const uint8_t k_e7e0[16] = {
        0x3E,0x2A,0xAA,0xAB, 0x3D,0x99,0x99,0x9A, 0x3D,0x0F,0x5C,0x29, 0x3D,0x8B,0xAB,0x9D
    };
    if (!e9_check_rodata(ls, 0)) return 0;
    __m128i d = _mm_or_si128(
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE7D0u)), _mm_loadu_si128((const __m128i*)k_e7d0)),
        _mm_xor_si128(_mm_load_si128((const __m128i*)(ls + 0xE7E0u)), _mm_loadu_si128((const __m128i*)k_e7e0)));
    return _mm_testz_si128(d, d);
}

__attribute__((noinline)) static int spu_nk_e9D68_9978_args(
    spu_context* ctx, u128 r3_in, u128 r4_in, u128 r0, int check_ro)
{
    uint8_t* __restrict ls = ctx->ls;
    if (check_ro && __builtin_expect(!e9_check_rodata_9978(ls), 0)) return 0;

    u128 r7_in = spu_rotqbyi(r3_in, 2);
    uint32_t desc_addr = spu_andhi(r3_in, -16)._u32[0] + spu_rotqby(r4_in, r3_in)._u32[0];
    uint32_t r4 = spu_andhi(r7_in, -16)._u32[0] + spu_rotqby(r4_in, r7_in)._u32[0];
    int32_t cnt = (int32_t)(int16_t)(r3_in._u32[1] & 0xFFFFu);
    uint32_t r2_step = (r3_in._u32[0] >> 11) & 0xFFFFFFE0u; /* rotmi(r3, -11) & -32 */

    uint32_t d0_base = e9_ls_ld_be32(ls, desc_addr + 0x0u);
    uint32_t r12_out = e9_ls_ld_be32(ls, desc_addr + 0x20u);
    /* r5 is a full 128-bit float quadword at desc_addr + 0x40 */
    uint32_t r3_ptr0 = (uint32_t)(d0_base + cnt);
    uint32_t r3_ptr1 = r4;
    uint32_t r3_w1   = r4;
    uint32_t r2_end  = r3_ptr0 + r2_step + 128u;
    if (__builtin_expect((int32_t)r2_end > (int32_t)r3_ptr0 && (uint32_t)(r2_end - r3_ptr0) > 0x20000u, 0)) return 0;

    const __m128i bswap = e9_bswap_mask();
    const __m128 r17_v = _mm_castsi128_ps(_mm_set1_epi32(0x3F800000)); /* 1.0f */
    const __m128 r16_v = _mm_castsi128_ps(_mm_set1_epi32(0x3F000000)); /* 0.5f */
    const __m128 r26_v = _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u));
    const __m128 r28_v = _mm_castsi128_ps(_mm_set1_epi32(0x34000000));
    const __m128 r20_v = _mm_sub_ps(r28_v, r17_v);
    const __m128 r17_c = _mm_castsi128_ps(_mm_set1_epi32(0x3E2AAAAB)); /* 0xE7E0 w0 */
    const __m128 r19_c = _mm_castsi128_ps(_mm_set1_epi32(0x3D99999A)); /* 0xE7E0 w1 */
    const __m128 r21_c = _mm_castsi128_ps(_mm_set1_epi32(0x3D0F5C29)); /* 0xE7E0 w2 */
    const __m128 r8_c  = _mm_castsi128_ps(_mm_set1_epi32(0x3D8BAB9D)); /* 0xE7E0 w3 */
    const __m128 r9_c  = _mm_castsi128_ps(_mm_set1_epi32(0x3FC90FDB)); /* 0xE7D0 w0 (pi/2) */
    const __m128 r13_c = _mm_castsi128_ps(_mm_set1_epi32((int)0xBE2AA8EBu)); /* 0xE7D0 w1 */
    const __m128 r14_c = _mm_castsi128_ps(_mm_set1_epi32(0x3C0838B4)); /* 0xE7D0 w2 */
    const __m128 r15_c = _mm_castsi128_ps(_mm_set1_epi32((int)0xB9426D4Du)); /* 0xE7D0 w3 */
    const __m128 zero_f = _mm_setzero_ps();
    const __m128 r5_w  = e9_ls_ld_f(ls, desc_addr + 0x40u);

    __m128i r30 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r4 & 0x3FFF0u))), bswap);
    __m128 r31 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[31])));
    __m128 r32 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[32])));
    __m128 r33 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[33])));
    __m128 r34 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[34])));
    __m128 r35 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[35])));
    __m128 r36 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[36])));
    __m128 r37 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[37])));
    __m128 r38 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[38])));
    __m128 r39 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[39])));
    __m128 r40 = spu__xfq(_mm_castsi128_ps(e9_u128_ld(ctx->gpr[40])));
    __m128 r41 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[41]));
    __m128 r42 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[42]));
    __m128 r43 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[43]));
    __m128 r44 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[44]));
    __m128 r45 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[45]));
    __m128 r46 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[46]));
    __m128 r47 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[47]));
    __m128 r48 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[48]));
    __m128 r49 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[49]));
    __m128 r50 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[50]));
    __m128 r51 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[51]));
    __m128 r52 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[52]));
    __m128 r53 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[53]));
    __m128 r54 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[54]));
    __m128 r55 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[55]));
    __m128 r56 = _mm_castsi128_ps(e9_u128_ld(ctx->gpr[56]));
    uint32_t iters = 0u;

    for (;;) {
        iters++;
        int keep_going = ((int32_t)r2_end > (int32_t)r3_ptr0);
        __m128 m57 = _mm_cmpgt_ps(r33, r34);
        __m128 r65 = _mm_castsi128_ps(e9_u128_ld(spu_fi(
            e9_u128_st(_mm_castps_si128(r33)),
            spu_frsqest(e9_u128_st(_mm_castps_si128(r33))))));

        __m128 nr58 = r52;
        __m128 nr52 = r41;
        __m128 t41  = _mm_fmadd_ps(r15_c, r39, r14_c);
        __m128 t34  = _mm_blendv_ps(r33, r34, m57);
        __m128 t61  = _mm_fmadd_ps(r40, r15_c, r14_c);
        __m128 t63  = _mm_fmadd_ps(t34, r8_c, r21_c);
        __m128 t67  = _mm_blendv_ps(zero_f, r9_c, m57);

        __m128 q59 = e9_ls_ld_f(ls, r3_ptr0 + 0x00u);
        __m128 q60 = e9_ls_ld_f(ls, r3_ptr0 + 0x20u);
        __m128 q62 = e9_ls_ld_f(ls, r3_ptr0 + 0x40u);
        __m128 q64 = e9_ls_ld_f(ls, r3_ptr0 + 0x60u);
        __m128 q66 = e9_ls_ld_f(ls, r3_ptr0 + 0x10u);
        __m128 q68 = e9_ls_ld_f(ls, r3_ptr0 + 0x30u);
        __m128 q69 = e9_ls_ld_f(ls, r3_ptr0 + 0x50u);
        __m128 q70 = e9_ls_ld_f(ls, r3_ptr0 + 0x70u);

        __m128 p0x, p0y, p0z, p0w, p1x, p1y, p1z, p1w;
        e9_transpose4(q59, q60, q62, q64, &p0x, &p0y, &p0z, &p0w);
        e9_transpose4(q66, q68, q69, q70, &p1x, &p1y, &p1z, &p1w);

        __m128 s_a0 = _mm_fmadd_ps(t41, r39, r13_c);
        __m128 s_b0 = _mm_fmadd_ps(t61, r40, r13_c);
        __m128 s_f37 = _mm_mul_ps(r35, r37);
        __m128 s_f35 = _mm_mul_ps(r38, r35);
        __m128 s_f45 = _mm_fmadd_ps(t63, t34, r19_c);
        __m128 s_f71 = _mm_mul_ps(r65, r33);
        s_a0 = _mm_mul_ps(s_a0, r39);
        s_b0 = _mm_mul_ps(s_b0, r40);
        __m128 s_f61 = _mm_mul_ps(r65, r16_v);
        __m128 s_f76 = _mm_fmadd_ps(s_f45, t34, r17_c);
        s_f71 = _mm_fnmadd_ps(s_f71, r65, r17_v);

        s_f37 = _mm_fmadd_ps(s_f37, s_a0, s_f37);
        s_f35 = _mm_fmadd_ps(s_f35, s_b0, s_f35);
        __m128 nr34 = _mm_fmadd_ps(s_f76, t34, r17_v);
        __m128 nr35 = _mm_fmadd_ps(s_f71, s_f61, r65);
        __m128 nr36 = _mm_xor_ps(s_f35, r36);

        __m128 nr41 = r45, nr38 = r49, nr49 = r53, nr75 = r42, nr42 = r46, nr73 = r50, nr50 = r54, nr43_in = r43;
        __m128 nr52b = _mm_mul_ps(nr52, s_f37);
        __m128 nr61b = _mm_mul_ps(nr75, s_f37);
        __m128 nr39b = _mm_mul_ps(nr43_in, s_f37);
        __m128 nr37b = _mm_mul_ps(s_f37, r48);
        nr43_in = r47;

        __m128 dot = _mm_mul_ps(p1x, p0x);
        dot = _mm_fmadd_ps(p1y, p0y, dot);
        dot = _mm_fmadd_ps(p1z, p0z, dot);
        __m128 next_r31 = _mm_fmadd_ps(p0w, p1w, dot);

        __m128 nr33 = _mm_mul_ps(nr35, r33);
        __m128 o_x = _mm_fmadd_ps(nr38, nr36, nr52b);
        __m128 o_y = _mm_fmadd_ps(nr73, nr36, nr61b);
        __m128 o_z = _mm_fmadd_ps(r55,  nr36, nr39b);
        __m128 o_w = _mm_fmadd_ps(r56,  nr36, nr37b);

        __m128 next_r32_a = _mm_blendv_ps(nr33, r32, m57);
        __m128 next_r32 = _mm_fmadd_ps(nr34, next_r32_a, t67);

        __m128i r64_raw = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + (r3_ptr1 & 0x3FFF0u))), bswap);

        __m128 out0, out1, out2, out3;
        e9_transpose4(o_x, o_y, o_z, o_w, &out0, &out1, &out2, &out3);

        uint32_t w0 = (uint32_t)_mm_extract_epi32(r30, 0);
        uint32_t w1 = (uint32_t)_mm_extract_epi32(r30, 1);
        uint32_t w3_9 = (uint32_t)_mm_extract_epi32(r30, 3);
        _mm_store_si128((__m128i*)(ls + ((r12_out + ((w3_9 << 16) | (w0 >> 16))) & 0x3FFF0u)), _mm_shuffle_epi8(_mm_castps_si128(out0), bswap));
        _mm_store_si128((__m128i*)(ls + ((r12_out + w0)                          & 0x3FFF0u)), _mm_shuffle_epi8(_mm_castps_si128(out1), bswap));
        _mm_store_si128((__m128i*)(ls + ((r12_out + ((w0 << 16) | (w1 >> 16)))   & 0x3FFF0u)), _mm_shuffle_epi8(_mm_castps_si128(out2), bswap));
        _mm_store_si128((__m128i*)(ls + ((r12_out + w1)                          & 0x3FFF0u)), _mm_shuffle_epi8(_mm_castps_si128(out3), bswap));

        /* Advance pipeline registers in exact order matching 00009A40 */
        r55 = r51; r51 = p1z;
        r48 = r44; r44 = p0w;
        r56 = nr58;
        r52 = p1w; r41 = nr41; r38 = nr38; r49 = nr49; r42 = nr42; r50 = nr50; r43 = nr43_in;
        r45 = p0x; r46 = p0y; r47 = p0z; r53 = p1x; r54 = p1y;

        r36 = _mm_and_ps(r31, r26_v);
        r37 = _mm_fnmadd_ps(next_r32, r5_w, next_r32);
        __m128 next_r38_f = _mm_mul_ps(next_r32, r5_w);
        __m128 next_r62 = _mm_fnmadd_ps(next_r31, next_r31, r17_v);
        __m128 next_r32_abs = _mm_or_ps(next_r31, r26_v);
        __m128 next_r34_f = _mm_mul_ps(next_r31, next_r31);
        __m128 m_small = _mm_cmpgt_ps(r20_v, next_r32_abs);
        r39 = _mm_mul_ps(r37, r37);
        r40 = _mm_mul_ps(next_r38_f, next_r38_f);
        r33 = _mm_blendv_ps(next_r62, r28_v, m_small);
        r31 = next_r31;
        r32 = next_r32_abs;
        r34 = next_r34_f;
        r35 = nr35;
        r38 = next_r38_f;

        /* Advance pointers: r30 = rotqby(r64_raw, r3_ptr1), r3_ptr1 = r3_w1, r3_w1 += 8, r3_ptr0 += 128 */
        r30 = e9_u128_ld(spu_rotqby(e9_u128_st(r64_raw), spu_splat_u32(r3_ptr1)));
        r3_ptr1 = r3_w1;
        r3_w1   += 8u;
        r3_ptr0 += 128u;
        if (!keep_going) break;
    }

    ctx->gpr[31] = e9_u128_st(_mm_castps_si128(r31));
    ctx->gpr[32] = e9_u128_st(_mm_castps_si128(r32));
    ctx->gpr[33] = e9_u128_st(_mm_castps_si128(r33));
    ctx->gpr[34] = e9_u128_st(_mm_castps_si128(r34));
    ctx->gpr[35] = e9_u128_st(_mm_castps_si128(r35));
    ctx->gpr[36] = e9_u128_st(_mm_castps_si128(r36));
    ctx->gpr[37] = e9_u128_st(_mm_castps_si128(r37));
    ctx->gpr[38] = e9_u128_st(_mm_castps_si128(r38));
    ctx->gpr[39] = e9_u128_st(_mm_castps_si128(r39));
    ctx->gpr[40] = e9_u128_st(_mm_castps_si128(r40));
    ctx->gpr[41] = e9_u128_st(_mm_castps_si128(r41));
    ctx->gpr[42] = e9_u128_st(_mm_castps_si128(r42));
    ctx->gpr[43] = e9_u128_st(_mm_castps_si128(r43));
    ctx->gpr[44] = e9_u128_st(_mm_castps_si128(r44));
    ctx->gpr[45] = e9_u128_st(_mm_castps_si128(r45));
    ctx->gpr[46] = e9_u128_st(_mm_castps_si128(r46));
    ctx->gpr[47] = e9_u128_st(_mm_castps_si128(r47));
    ctx->gpr[48] = e9_u128_st(_mm_castps_si128(r48));
    ctx->gpr[49] = e9_u128_st(_mm_castps_si128(r49));
    ctx->gpr[50] = e9_u128_st(_mm_castps_si128(r50));
    ctx->gpr[51] = e9_u128_st(_mm_castps_si128(r51));
    ctx->gpr[52] = e9_u128_st(_mm_castps_si128(r52));
    ctx->gpr[53] = e9_u128_st(_mm_castps_si128(r53));
    ctx->gpr[54] = e9_u128_st(_mm_castps_si128(r54));
    ctx->gpr[55] = e9_u128_st(_mm_castps_si128(r55));
    ctx->gpr[56] = e9_u128_st(_mm_castps_si128(r56));
    ctx->gpr[0] = r0;
    ctx->pc = r0._u32[0] & SPU_LS_MASK;
    ctx->steps += (uint64_t)(iters + 1u);
    return 1;
}

static inline int spu_nk_e9D68_9978(spu_context* ctx) {
    return spu_nk_e9D68_9978_args(ctx, ctx->gpr[3], ctx->gpr[4], ctx->gpr[0], 1);
}

/* ============================================================================
 * Kernel 5: e9D68::0000D674 (8.42M PGO block counts!)
 *   Native Edge-Anim bytecode dispatcher + super-dispatch loop.
 *   Wave 32: expanded from 5 opcodes to 12 opcodes
 *     {8, 10, 16, 22, 24, 37, 40, 45, 49, 55, 56, 61}
 *   so all hot ops run in-loop without trampolining through SPU_IBF_SITE.
 * ============================================================================ */
static inline int spu_nk_e9D68_D674(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    uint32_t pc = ctx->gpr[81]._u32[0];
    const __m128i bswap = e9_bswap_mask();
    const u128 r0_d674 = spu_ila(0xD674u);
    static const uint64_t k_nat_ops =
        (1ULL << 8)  | (1ULL << 10) | (1ULL << 16) | (1ULL << 22) |
        (1ULL << 24) | (1ULL << 37) | (1ULL << 40) | (1ULL << 45) |
        (1ULL << 49) | (1ULL << 55) | (1ULL << 56) | (1ULL << 61);

    for (uint32_t iters = 0; iters < 256u; iters++) {
        uint32_t q  = pc & 0x3FFF0u;
        uint32_t o  = pc & 15u;
        uint32_t b0 = ls[q + o];
        uint32_t b1 = ls[q + ((o + 1u) & 15u)];
        uint32_t r83 = pc + 2u;
        uint32_t r81_next = r83 + (b0 << 1);
        uint32_t bad_b0 = (b0 > 8u) ? 0xFFFFFFFFu : 0u;
        uint32_t bad_b1 = (b1 > 61u) ? 0xFFFFFFFFu : 0u;
        uint32_t target;
        if (__builtin_expect((bad_b0 | bad_b1) != 0u, 0)) {
            target = 0xDD60u;
        } else {
            uint32_t raw_t;
            memcpy(&raw_t, ls + (0xE850u + (b1 << 2)), 4);
            target = __builtin_bswap32(raw_t);
        }

        uint32_t r83m = r83 & 0x3FFFFu;
        __m128i pay_v;
        if (__builtin_expect(r83m <= 0x3FFF0u, 1)) {
            pay_v = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(ls + r83m)), bswap);
        } else {
            uint8_t tmp[16];
            for (uint32_t i = 0; i < 16u; i++) tmp[i] = ls[(r83m + i) & 0x3FFFFu];
            pay_v = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)tmp), bswap);
        }
        __m128i r4_v = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(ls + 0xE9D0u)), bswap);

        /* Single-instruction bitmask rejects all 50 non-native opcodes immediately.
         * Exact target compare still guards against runtime 0xE850 table patching. */
        if (__builtin_expect(iters < 255u && ((bad_b0 | bad_b1) == 0u) && (((k_nat_ops >> b1) & 1ULL) != 0ULL), 0)) {
            u128 payload; memcpy(&payload, &pay_v, 16);
            u128 r4; memcpy(&r4, &r4_v, 16);
            int done = 0;
            if (target == 0x9C18u)      done = spu_nk_e9D68_9C18_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0x5DE8u) done = spu_nk_e9D68_5DE8_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0x9978u) done = spu_nk_e9D68_9978_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0x6598u) done = spu_nk_e9D68_6598_args(ctx, payload, r4, r0_d674);
            else if (target == 0x5948u) done = spu_nk_e9D68_5948_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0xC7A0u) done = spu_nk_e9D68_C7A0_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0xD170u) done = spu_nk_e9D68_D170_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0xD068u) done = spu_nk_e9D68_D068_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0x7F18u) done = spu_nk_e9D68_7F18_args(ctx, payload, r4, r0_d674);
            else if (target == 0x8248u) done = spu_nk_e9D68_8248_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0x80B8u) done = spu_nk_e9D68_80B8_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0x4040u) done = 1;
            if (done) {
                pc = r81_next;
                ctx->steps++;
                continue;
            }
        }

        ctx->gpr[0]  = r0_d674;
        _mm_storeu_si128((__m128i*)&ctx->gpr[2], pay_v);
        _mm_storeu_si128((__m128i*)&ctx->gpr[3], pay_v);
        _mm_storeu_si128((__m128i*)&ctx->gpr[4], r4_v);
        ctx->gpr[7]  = spu_ila(0xDD60u);
        ctx->gpr[8]  = spu_splat_u32(bad_b0);
        ctx->gpr[9]  = spu_splat_u32(bad_b1);
        ctx->gpr[81] = spu_splat_u32(r81_next);
        ctx->gpr[82] = spu_splat_u32(b1);
        ctx->gpr[83] = spu_splat_u32(r83);
        ctx->gpr[84] = spu_splat_u32(target);
        ctx->pc = target;
        ctx->steps++;
        return 1;
    }
    return 0;
}

#else
static inline int spu_nk_e9D68_80B8(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_8248(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_9C18(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_C7A0(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_7CC0(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_6598(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_D170(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_7F18(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_D068(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_5948(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_5DE8(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_9978(spu_context* ctx) { (void)ctx; return 0; }
static inline int spu_nk_e9D68_D674(spu_context* ctx) { (void)ctx; return 0; }
#endif

#endif /* PS3RECOMP_SPU_E9D68_VM_H */
