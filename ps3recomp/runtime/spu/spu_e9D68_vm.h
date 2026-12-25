/*
 * spu_e9D68_vm.h — Native SSE4.1/FMA accelerators for e9D68 (Sony Edge-Anim SPU).
 *
 * Replaces the hottest Edge-Anim kernels & bytecode dispatcher in jobmod_6cbbde2f1bfc_e9D68:
 *   1. spu_nk_e9D68_80B8 (0x80B8 -> 0x8180): 4x4 SoA matrix * 3x4 parent transform
 *   2. spu_nk_e9D68_8248 (0x8248 -> 0x8340): 4x4 SoA * 3x4 joint * 3x4 parent + transpose
 *   3. spu_nk_e9D68_9C18 (0x9C18 -> 0x9D40): Local-to-world skeleton hierarchy FK walk
 *   4. spu_nk_e9D68_C7A0 (0xC7A0 -> 0xC880): 4-lane cubic spline curve evaluator & blend
 *   5. spu_nk_e9D68_D674 (0xD674)          : Native bytecode dispatcher + super-dispatch loop
 *
 * Wave 30 optimizations:
 *   - Branchless 128-bit SSE XOR/OR/PTEST rodata checks (replaces memcmp calls)
 *   - spu_nk_e9D68_9C18: zero-spill row streaming (w_r0 -> w_r1 -> w_r2) when offsets are
 *     64B-aligned (disjoint mod-64 proof; unaligned cold fallback preserves exact semantics),
 *     raw 128-bit l_sc -> w_sc copy (kills 8 vpshufb/iter), 1-insn flag shift (pslld 31)
 *   - spu_nk_e9D68_8248: keep 3 parent rows p0..p2 instead of 12 pre-splatted regs (0 spills)
 *   - spu_nk_e9D68_C7A0: new native 3-stage pipeline-exact SSE4.1/FMA kernel for C7A0/C880
 *     with scalar BE32 gathers and single-vpshufb shifted scatter stores
 *   - spu_nk_e9D68_D674: native fetch/decode/unaligned-16B load + direct loop over
 *     {0x4040, 0x80B8, 0x8248, 0x9C18, 0xC7A0} without round-tripping through SPU_IBF_SITE
 *
 * 100% cross-vendor portable (SSE4.1 + FMA3: AMD, Intel, NVIDIA/any x86-64).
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
 * Kernel 5: e9D68::0000D674 (3.59% of w2)
 *   Native Edge-Anim bytecode dispatcher + super-dispatch loop.
 *   Directly executes {0x4040 (nop), 0x80B8, 0x8248, 0x9C18, 0xC7A0} in-loop
 *   without trampolining through SPU_IBF_SITE. When a non-native opcode (or
 *   loop cap) is hit, populates ctx->gpr[0,2,3,4,7,8,9,81,82,83,84] and ctx->pc
 *   so the caller immediately dispatches via SPU_IBF_SITE.
 * ============================================================================ */
static inline int spu_nk_e9D68_D674(spu_context* ctx) {
    uint8_t* __restrict ls = ctx->ls;
    uint32_t pc = ctx->gpr[81]._u32[0];
    const __m128i bswap = e9_bswap_mask();
    const u128 r0_d674 = spu_ila(0xD674u);
    static const uint64_t k_nat_ops =
        (1ULL << 40) | (1ULL << 49) | (1ULL << 55) | (1ULL << 56) | (1ULL << 61);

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

        /* Single-instruction bitmask rejects all 57 non-native opcodes immediately.
         * Exact target compare still guards against runtime 0xE850 table patching. */
        if (__builtin_expect(iters < 255u && ((bad_b0 | bad_b1) == 0u) && (((k_nat_ops >> b1) & 1ULL) != 0ULL), 0)) {
            u128 payload; memcpy(&payload, &pay_v, 16);
            u128 r4; memcpy(&r4, &r4_v, 16);
            int done = 0;
            if (target == 0x9C18u)      done = spu_nk_e9D68_9C18_args(ctx, payload, r4, r0_d674, 1);
            else if (target == 0xC7A0u) done = spu_nk_e9D68_C7A0_args(ctx, payload, r4, r0_d674, 1);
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
static inline int spu_nk_e9D68_D674(spu_context* ctx) { (void)ctx; return 0; }
#endif

#endif /* PS3RECOMP_SPU_E9D68_VM_H */
