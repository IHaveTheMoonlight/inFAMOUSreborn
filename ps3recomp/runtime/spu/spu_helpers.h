/*
 * ps3recomp - SPU instruction semantics helpers
 *
 * Pure-C, header-only implementation of the per-instruction semantics used
 * by lifter-generated code. Extracted from spu_lifter.py so the helpers
 * have one source of truth and can be unit-tested directly (see
 * runtime/spu/tests/test_spu_helpers.c).
 *
 * Each helper is `static inline u128 spu_<mnemonic>(...)`. Naming, lane
 * widths and big-endian conventions match runtime/spu/spu_context.h.
 */

#ifndef SPU_HELPERS_H
#define SPU_HELPERS_H

#include "spu_context.h"
#include <string.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Portable always-inline + alignment markers. */
#if defined(_MSC_VER) && !defined(__clang__)
#  define SPU__ALIGN16 __declspec(align(16))
#  define SPU__AI static __forceinline
#else
#  define SPU__ALIGN16 __attribute__((aligned(16)))
#  if defined(__GNUC__) || defined(__clang__)
#    define SPU__AI static inline __attribute__((always_inline))
#  else
#    define SPU__AI static inline
#  endif
#endif

/* Rare scalar fallbacks: keep them out of the always-inlined fast path so a
 * hot lifted loop does not carry an inlined scalar loop + call frame at every
 * site. */
#if defined(__GNUC__) || defined(__clang__)
#  define SPU__COLD static __attribute__((noinline, cold, unused))
#elif defined(_MSC_VER)
#  define SPU__COLD static __declspec(noinline)
#else
#  define SPU__COLD static
#endif

#ifdef _MSC_VER
#include <intrin.h>
SPU__AI int spu_clz32(uint32_t x) {
    unsigned long idx = 0;
    _BitScanReverse(&idx, x);
    return x ? 31 - (int)idx : 32;
}
#else
SPU__AI int spu_clz32(uint32_t x) { return x ? __builtin_clz(x) : 32; }
#endif

/* Architectural SPU barrier -- the lifted `sync`/`dsync`/`syncc` emission.
 * SPU ISA v1.2 §13 (+ the per-instruction pages): order all earlier LS and
 * channel accesses before later ones; LS must be consistent "if it were\n * observed by another entity" (Table 13-6 is exactly this runtime's
 * host-thread producer -> SPU consumer handoff). A no-op is neither a
 * compiler nor a CPU barrier -- MSVC at /O2 may reorder plain LS accesses
 * across an empty statement (the PPU twin of this bug is LESSONS #11d). A
 * full fence: the locked exchange forces total order and is opaque to the
 * optimizer. */
#ifdef _MSC_VER
SPU__AI void spu_arch_fence(void) { long spu_fence_tmp = 0; _InterlockedExchange(&spu_fence_tmp, 1); }
#else
SPU__AI void spu_arch_fence(void) { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
#endif

/* SPU byte position -> our _u8 index.
 * Our u128 is HOST-NATIVE little-endian (_u32[i]=SPU word i as a value via
 * spu_ls_read128's big-endian load), so within each 4-byte word the _u8[]
 * bytes are reversed vs SPU big-endian byte order. Any op defined in terms of
 * SPU *byte positions* (quadword byte rotates/shifts, gen-controls, shuffle
 * insertion) must map SPU byte P to our index W(P). Word-aligned operations
 * are unaffected (W is identity modulo the within-word reversal). */
#define SPU_W(P) (((P) & ~3) | (3 - ((P) & 3)))


/* v30b (FPS): byte-permute helpers as ONE pshufb with a precomputed control.
 * The scalar versions (kept as *_ref, used when SSSE3 is unavailable and by the
 * equivalence test _xfer/test_helpers_simd.c) moved 16 bytes one at a time
 * through the SPU_W index map -- rotqby/rotqbyi/shlqbyi alone are ~1/4 of the
 * lifted job modules' quadword ops (every unaligned scalar load), and cwd/cbd
 * (every scalar store) rebuilt a 16-byte control in a loop. Bit-exact vs the
 * reference for every shift / position (exhaustive test). */

/* SIMD capability tiers. SPU__SSE2 = full-width SSE2 integer/float ops;
 * SPU__SIMD = SSSE3 (pshufb) or newer; SPU__NEON = ARM64/ARM NEON (core
 * vector ops below); SPU__FSIMD is defined with SPU__SSE2 or SPU__NEON
 * below for the floating-point section. Every tier has an exact portable
 * scalar fallback. */
#if defined(__SSE2__) || defined(_M_X64)
#  include <emmintrin.h>
#  define SPU__SSE2 1
#else
#  define SPU__SSE2 0
#endif
#if defined(__SSSE3__) || defined(__SSE4_1__) || defined(__AVX__)
#  include <tmmintrin.h>
#  define SPU__SIMD 1
#else
#  define SPU__SIMD 0
#endif
#if defined(__SSE4_1__)
#  include <smmintrin.h>
#endif
#if defined(__FMA__) || defined(__AVX2__)
#  include <immintrin.h>
#endif
/* ARM64 / ARM NEON tier.  Lane order matches the little-endian u128 union
 * layout (lane 0 = _u32[0] = SPU word 0), exactly like the SSE lane mapping. */
#if defined(__aarch64__) || defined(__ARM_NEON)
#  include <arm_neon.h>
#  define SPU__NEON 1
#else
#  define SPU__NEON 0
#endif

#if SPU__NEON
SPU__AI uint8x16_t spu__nvld(u128 a) { uint8x16_t v; memcpy(&v, &a, 16); return v; }
SPU__AI u128 spu__nvst(uint8x16_t v) { u128 r; memcpy(&r, &v, 16); return r; }
SPU__AI uint32x4_t spu__nld_u32(u128 a) { return vreinterpretq_u32_u8(spu__nvld(a)); }
SPU__AI int32x4_t  spu__nld_s32(u128 a) { return vreinterpretq_s32_u8(spu__nvld(a)); }
SPU__AI uint16x8_t spu__nld_u16(u128 a) { return vreinterpretq_u16_u8(spu__nvld(a)); }
SPU__AI int16x8_t  spu__nld_s16(u128 a) { return vreinterpretq_s16_u8(spu__nvld(a)); }
SPU__AI int8x16_t  spu__nld_s8(u128 a)  { return vreinterpretq_s8_u8(spu__nvld(a)); }
SPU__AI float32x4_t spu__nld_f32(u128 a){ return vreinterpretq_f32_u8(spu__nvld(a)); }
SPU__AI u128 spu__nst_u32(uint32x4_t v) { return spu__nvst(vreinterpretq_u8_u32(v)); }
SPU__AI u128 spu__nst_s32(int32x4_t v)  { return spu__nvst(vreinterpretq_u8_s32(v)); }
SPU__AI u128 spu__nst_f32(float32x4_t v){ return spu__nvst(vreinterpretq_u8_f32(v)); }
SPU__AI u128 spu__nst_u16(uint16x8_t v) { return spu__nvst(vreinterpretq_u8_u16(v)); }
SPU__AI u128 spu__nst_s16(int16x8_t v)  { return spu__nvst(vreinterpretq_u8_s16(v)); }
SPU__AI u128 spu__nst_u8(uint8x16_t v)  { return spu__nvst(v); }
/* Halfword lane selectors used by the 16x16->32 multiplies (host LE:
 * even lane = low halfword of each 32-bit word). */
SPU__AI int32x4_t spu__nmul_even_s16(int16x8_t a, int16x8_t b) {
    const int16x8_t p = vuzp1q_s16(a, b);
    return vmull_s16(vget_low_s16(p), vget_high_s16(p));
}
SPU__AI uint32x4_t spu__nmul_even_u16(uint16x8_t a, uint16x8_t b) {
    const uint16x8_t p = vuzp1q_u16(a, b);
    return vmull_u16(vget_low_u16(p), vget_high_u16(p));
}
SPU__AI int32x4_t spu__nmul_odd_s16(int16x8_t a, int16x8_t b) {
    const int16x8_t p = vuzp2q_s16(a, b);
    return vmull_s16(vget_low_s16(p), vget_high_s16(p));
}
SPU__AI uint32x4_t spu__nmul_odd_u16(uint16x8_t a, uint16x8_t b) {
    const uint16x8_t p = vuzp2q_u16(a, b);
    return vmull_u16(vget_low_u16(p), vget_high_u16(p));
}
SPU__AI uint32x4_t spu__ncarry1(uint32x4_t x, uint32x4_t s) {
    return vshrq_n_u32(vcltq_u32(s, x), 31);
}
SPU__AI uint32_t spu__nsum_u32(uint32x4_t v) {
#if defined(__aarch64__)
    return vaddvq_u32(v);
#else
    const uint32x2_t s = vadd_u32(vget_low_u32(v), vget_high_u32(v));
    return vget_lane_u32(vpadd_u32(s, s), 0);
#endif
}
SPU__AI uint32_t spu__nsum_u16(uint16x8_t v) {
#if defined(__aarch64__)
    return vaddvq_u16(v);
#else
    uint16x4_t s = vadd_u16(vget_low_u16(v), vget_high_u16(v));
    s = vpadd_u16(s, s);
    s = vpadd_u16(s, s);
    return vget_lane_u16(s, 0);
#endif
}
#endif

#if SPU__SIMD || SPU__NEON
static const SPU__ALIGN16 uint8_t spu__t_rot[16][16] = {
    {0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,0x09,0x0A,0x0B,0x0C,0x0D,0x0E,0x0F},
    {0x07,0x00,0x01,0x02,0x0B,0x04,0x05,0x06,0x0F,0x08,0x09,0x0A,0x03,0x0C,0x0D,0x0E},
    {0x06,0x07,0x00,0x01,0x0A,0x0B,0x04,0x05,0x0E,0x0F,0x08,0x09,0x02,0x03,0x0C,0x0D},
    {0x05,0x06,0x07,0x00,0x09,0x0A,0x0B,0x04,0x0D,0x0E,0x0F,0x08,0x01,0x02,0x03,0x0C},
    {0x04,0x05,0x06,0x07,0x08,0x09,0x0A,0x0B,0x0C,0x0D,0x0E,0x0F,0x00,0x01,0x02,0x03},
    {0x0B,0x04,0x05,0x06,0x0F,0x08,0x09,0x0A,0x03,0x0C,0x0D,0x0E,0x07,0x00,0x01,0x02},
    {0x0A,0x0B,0x04,0x05,0x0E,0x0F,0x08,0x09,0x02,0x03,0x0C,0x0D,0x06,0x07,0x00,0x01},
    {0x09,0x0A,0x0B,0x04,0x0D,0x0E,0x0F,0x08,0x01,0x02,0x03,0x0C,0x05,0x06,0x07,0x00},
    {0x08,0x09,0x0A,0x0B,0x0C,0x0D,0x0E,0x0F,0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07},
    {0x0F,0x08,0x09,0x0A,0x03,0x0C,0x0D,0x0E,0x07,0x00,0x01,0x02,0x0B,0x04,0x05,0x06},
    {0x0E,0x0F,0x08,0x09,0x02,0x03,0x0C,0x0D,0x06,0x07,0x00,0x01,0x0A,0x0B,0x04,0x05},
    {0x0D,0x0E,0x0F,0x08,0x01,0x02,0x03,0x0C,0x05,0x06,0x07,0x00,0x09,0x0A,0x0B,0x04},
    {0x0C,0x0D,0x0E,0x0F,0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,0x09,0x0A,0x0B},
    {0x03,0x0C,0x0D,0x0E,0x07,0x00,0x01,0x02,0x0B,0x04,0x05,0x06,0x0F,0x08,0x09,0x0A},
    {0x02,0x03,0x0C,0x0D,0x06,0x07,0x00,0x01,0x0A,0x0B,0x04,0x05,0x0E,0x0F,0x08,0x09},
    {0x01,0x02,0x03,0x0C,0x05,0x06,0x07,0x00,0x09,0x0A,0x0B,0x04,0x0D,0x0E,0x0F,0x08},
};
static const SPU__ALIGN16 uint8_t spu__t_shl[16][16] = {
    {0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,0x09,0x0A,0x0B,0x0C,0x0D,0x0E,0x0F},
    {0x07,0x00,0x01,0x02,0x0B,0x04,0x05,0x06,0x0F,0x08,0x09,0x0A,0x80,0x0C,0x0D,0x0E},
    {0x06,0x07,0x00,0x01,0x0A,0x0B,0x04,0x05,0x0E,0x0F,0x08,0x09,0x80,0x80,0x0C,0x0D},
    {0x05,0x06,0x07,0x00,0x09,0x0A,0x0B,0x04,0x0D,0x0E,0x0F,0x08,0x80,0x80,0x80,0x0C},
    {0x04,0x05,0x06,0x07,0x08,0x09,0x0A,0x0B,0x0C,0x0D,0x0E,0x0F,0x80,0x80,0x80,0x80},
    {0x0B,0x04,0x05,0x06,0x0F,0x08,0x09,0x0A,0x80,0x0C,0x0D,0x0E,0x80,0x80,0x80,0x80},
    {0x0A,0x0B,0x04,0x05,0x0E,0x0F,0x08,0x09,0x80,0x80,0x0C,0x0D,0x80,0x80,0x80,0x80},
    {0x09,0x0A,0x0B,0x04,0x0D,0x0E,0x0F,0x08,0x80,0x80,0x80,0x0C,0x80,0x80,0x80,0x80},
    {0x08,0x09,0x0A,0x0B,0x0C,0x0D,0x0E,0x0F,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80},
    {0x0F,0x08,0x09,0x0A,0x80,0x0C,0x0D,0x0E,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80},
    {0x0E,0x0F,0x08,0x09,0x80,0x80,0x0C,0x0D,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80},
    {0x0D,0x0E,0x0F,0x08,0x80,0x80,0x80,0x0C,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80},
    {0x0C,0x0D,0x0E,0x0F,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80},
    {0x80,0x0C,0x0D,0x0E,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80},
    {0x80,0x80,0x0C,0x0D,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80},
    {0x80,0x80,0x80,0x0C,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80},
};
static const SPU__ALIGN16 uint8_t spu__t_shr[16][16] = {
    {0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,0x09,0x0A,0x0B,0x0C,0x0D,0x0E,0x0F},
    {0x01,0x02,0x03,0x80,0x05,0x06,0x07,0x00,0x09,0x0A,0x0B,0x04,0x0D,0x0E,0x0F,0x08},
    {0x02,0x03,0x80,0x80,0x06,0x07,0x00,0x01,0x0A,0x0B,0x04,0x05,0x0E,0x0F,0x08,0x09},
    {0x03,0x80,0x80,0x80,0x07,0x00,0x01,0x02,0x0B,0x04,0x05,0x06,0x0F,0x08,0x09,0x0A},
    {0x80,0x80,0x80,0x80,0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,0x09,0x0A,0x0B},
    {0x80,0x80,0x80,0x80,0x01,0x02,0x03,0x80,0x05,0x06,0x07,0x00,0x09,0x0A,0x0B,0x04},
    {0x80,0x80,0x80,0x80,0x02,0x03,0x80,0x80,0x06,0x07,0x00,0x01,0x0A,0x0B,0x04,0x05},
    {0x80,0x80,0x80,0x80,0x03,0x80,0x80,0x80,0x07,0x00,0x01,0x02,0x0B,0x04,0x05,0x06},
    {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07},
    {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x01,0x02,0x03,0x80,0x05,0x06,0x07,0x00},
    {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02,0x03,0x80,0x80,0x06,0x07,0x00,0x01},
    {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x03,0x80,0x80,0x80,0x07,0x00,0x01,0x02},
    {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x00,0x01,0x02,0x03},
    {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x01,0x02,0x03,0x80},
    {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02,0x03,0x80,0x80},
    {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x03,0x80,0x80,0x80},
};
SPU__AI u128 spu__pshufb(u128 a, const uint8_t* ctl) {
#if SPU__NEON
    const uint8x16_t A = spu__nvld(a);
    uint8x16_t C; memcpy(&C, ctl, 16);
    return spu__nvst(vqtbl1q_u8(A, C));
#elif SPU__SSE2
    const __m128i A = _mm_loadu_si128((const __m128i*)&a);
    const __m128i r = _mm_shuffle_epi8(A, _mm_load_si128((const __m128i*)ctl));
    u128 o; _mm_storeu_si128((__m128i*)&o, r); return o;
#else
    (void)ctl; return a;
#endif
}
#endif /* SPU__SIMD || SPU__NEON */

#if SPU__NEON
/* NEON-only lookup constants (16-byte aligned for vld1q). */
static const SPU__ALIGN16 uint8_t spu__t_shufb_lut[16] = {
    0,0,0,0,0,0,0,0,0,0,0,0,0xFF,0xFF,0x80,0x80
};
static const SPU__ALIGN16 uint32_t spu__t_fsm_bits[4] = { 8u, 4u, 2u, 1u };
static const SPU__ALIGN16 uint32_t spu__t_gb_sh[4] = { 3u, 2u, 1u, 0u };
static const SPU__ALIGN16 uint32_t spu__t_gbb_sh[4] = { 12u, 8u, 4u, 0u };
static const SPU__ALIGN16 uint16_t spu__t_fsmh_bits[8] = {
    0x40,0x80,0x10,0x20,0x04,0x08,0x01,0x02
};
static const SPU__ALIGN16 uint16_t spu__t_gbh_w[8] = {
    64,128,16,32,4,8,1,2
};
static const SPU__ALIGN16 uint8_t spu__t_fsmb_bits[16] = {
    0x10,0x20,0x40,0x80, 0x01,0x02,0x04,0x08,
    0x10,0x20,0x40,0x80, 0x01,0x02,0x04,0x08
};
#endif

/* Insertion-control tables are plain data: usable by both the SIMD pshufb
 * path and the portable scalar fallback (no scalar mask-building loop). */
static const SPU__ALIGN16 uint8_t spu__t_cbd[16][16] = {
    {0x13,0x12,0x11,0x03,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x03,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x03,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x03,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x03,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x03,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x03,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x03,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x03,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x03,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x03,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x03,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x03},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x03,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x03,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x03,0x1E,0x1D,0x1C},
};
static const SPU__ALIGN16 uint8_t spu__t_chd[16][16] = {
    {0x13,0x12,0x03,0x02,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x03,0x02,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x03,0x02,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x03,0x02,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x03,0x02,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x03,0x02,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x03,0x02,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x03,0x02,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x03,0x02,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x03,0x02,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x03,0x02,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x03,0x02,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x03,0x02},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x03,0x02},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x03,0x02,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x03,0x02,0x1D,0x1C},
};
static const SPU__ALIGN16 uint8_t spu__t_cwd[16][16] = {
    {0x03,0x02,0x01,0x00,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x03,0x02,0x01,0x00,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x03,0x02,0x01,0x00,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x03,0x02,0x01,0x00,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x03,0x02,0x01,0x00,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x03,0x02,0x01,0x00,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x03,0x02,0x01,0x00,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x03,0x02,0x01,0x00,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x03,0x02,0x01,0x00,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x03,0x02,0x01,0x00,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x03,0x02,0x01,0x00,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x03,0x02,0x01,0x00,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x03,0x02,0x01,0x00},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x03,0x02,0x01,0x00},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x03,0x02,0x01,0x00},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x1B,0x1A,0x19,0x18,0x03,0x02,0x01,0x00},
};
static const SPU__ALIGN16 uint8_t spu__t_cdd[16][16] = {
    {0x03,0x02,0x01,0x00,0x07,0x06,0x05,0x04,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x03,0x02,0x01,0x00,0x07,0x06,0x05,0x04,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x03,0x02,0x01,0x00,0x07,0x06,0x05,0x04,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x03,0x02,0x01,0x00,0x07,0x06,0x05,0x04,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x03,0x02,0x01,0x00,0x07,0x06,0x05,0x04,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x03,0x02,0x01,0x00,0x07,0x06,0x05,0x04,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x03,0x02,0x01,0x00,0x07,0x06,0x05,0x04,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x03,0x02,0x01,0x00,0x07,0x06,0x05,0x04,0x1B,0x1A,0x19,0x18,0x1F,0x1E,0x1D,0x1C},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x03,0x02,0x01,0x00,0x07,0x06,0x05,0x04},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x03,0x02,0x01,0x00,0x07,0x06,0x05,0x04},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x03,0x02,0x01,0x00,0x07,0x06,0x05,0x04},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x03,0x02,0x01,0x00,0x07,0x06,0x05,0x04},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x03,0x02,0x01,0x00,0x07,0x06,0x05,0x04},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x03,0x02,0x01,0x00,0x07,0x06,0x05,0x04},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x03,0x02,0x01,0x00,0x07,0x06,0x05,0x04},
    {0x13,0x12,0x11,0x10,0x17,0x16,0x15,0x14,0x03,0x02,0x01,0x00,0x07,0x06,0x05,0x04},
};

#if SPU__SSE2
SPU__AI __m128i spu__ld128(u128 a) { return _mm_loadu_si128((const __m128i*)&a); }
SPU__AI u128 spu__st128(__m128i v) { u128 r; _mm_storeu_si128((__m128i*)&r, v); return r; }
#endif
SPU__AI u128 spu__ldtbl(const uint8_t* t) {
#if SPU__NEON
    return spu__nvst(vld1q_u8(t));
#elif SPU__SSE2
    return spu__st128(_mm_load_si128((const __m128i*)t));
#else
    u128 o; memcpy(&o, t, 16); return o;
#endif
}
SPU__AI uint32_t spu__w0(u128 a) {
#if SPU__SSE2
    return (uint32_t)_mm_cvtsi128_si32(spu__ld128(a));
#else
    return a._u32[0];
#endif
}

/* ---- constructors ---- */
SPU__AI u128 spu_splat_u32(uint32_t v) {
#if SPU__NEON
    return spu__nst_u32(vdupq_n_u32(v));
#elif SPU__SSE2
    return spu__st128(_mm_set1_epi32((int)v));
#else
    u128 r; r._u32[0]=v; r._u32[1]=v; r._u32[2]=v; r._u32[3]=v; return r;
#endif
}
SPU__AI u128 spu_pref_u32(uint32_t v) {
#if SPU__NEON
    /* Lane 0 = v, upper lanes zero (GPR pair friendly on AArch64). */
    const uint64x2_t r = vcombine_u64(vcreate_u64((uint64_t)v), vcreate_u64(0));
    return spu__nst_u32(vreinterpretq_u32_u64(r));
#elif SPU__SSE2
    return spu__st128(_mm_cvtsi32_si128((int)v));
#else
    u128 r; r._u32[0]=v; r._u32[1]=0; r._u32[2]=0; r._u32[3]=0; return r;
#endif
}
/* Link register value for brsl/bisl/bisled: the SPU writes the return address
 * into the PREFERRED word (word 0) and ZEROS the other three slots (matches
 * RPCS3 v128::from32r, SPUInterpreter.cpp BRSL). Splatting it (the old bug)
 * corrupts any code that saves/reloads/operates on the full 128-bit link. */
SPU__AI u128 spu_link(uint32_t addr) { return spu_pref_u32(addr); }
/* An SPU instruction the lifter could not translate. It emits a bare comment,
 * so an unsupported opcode on a live path silently does NOTHING and the guest
 * computes garbage from there on -- which surfaces much later as a wild DMA or
 * atomic address with no hint of where it came from. Most of these are data
 * embedded in .text that never executes; this fires only if one actually runs.
 * One line per site. */
static inline void spu_unsupported(uint32_t pc, const char* mnemonic)
{
    static int warned;
    if (warned < 64) {
        warned++;
        fprintf(stderr, "[spu] UNSUPPORTED %s at LS 0x%05X -- executed, "
                        "result is wrong from here\n", mnemonic, pc);
        fflush(stderr);
    }
}
/* Preferred-slot scalar: value in word 0, remaining slots ZERO. CBEA's scalar
 * channel convention -- rchcnt returns the count this way (RPCS3 measured
 * {1,0,0,0} where the old splat gave {1,1,1,1}). Same bug class as spu_link. */
SPU__AI u128 spu_splat_u16(uint16_t v) {
#if SPU__NEON
    return spu__nst_u16(vdupq_n_u16(v));
#elif SPU__SSE2
    return spu__st128(_mm_set1_epi16((short)v));
#else
    const uint64_t x = (uint64_t)v * 0x0001000100010001ull;
    u128 r; r._u64[0] = x; r._u64[1] = x; return r;
#endif
}
SPU__AI u128 spu_splat_u8(uint8_t v) {
#if SPU__NEON
    return spu__nst_u8(vdupq_n_u8(v));
#elif SPU__SSE2
    return spu__st128(_mm_set1_epi8((char)v));
#else
    const uint64_t x = (uint64_t)v * 0x0101010101010101ull;
    u128 r; r._u64[0] = x; r._u64[1] = x; return r;
#endif
}
SPU__AI u128 spu_zero(void) {
#if SPU__NEON
    return spu__nst_u8(vdupq_n_u8(0));
#elif SPU__SSE2
    return spu__st128(_mm_setzero_si128());
#else
    u128 r; r._u64[0]=0; r._u64[1]=0; return r;
#endif
}

/* ---- integer arithmetic (SIMD) ---- */
#if SPU__NEON
SPU__AI u128 spu_a(u128 a, u128 b)  { return spu__nst_u32(vaddq_u32(spu__nld_u32(a), spu__nld_u32(b))); }
SPU__AI u128 spu_sf(u128 a, u128 b) { return spu__nst_u32(vsubq_u32(spu__nld_u32(b), spu__nld_u32(a))); }
SPU__AI u128 spu_ah(u128 a, u128 b) { return spu__nst_u16(vaddq_u16(spu__nld_u16(a), spu__nld_u16(b))); }
SPU__AI u128 spu_sfh(u128 a, u128 b){ return spu__nst_u16(vsubq_u16(spu__nld_u16(b), spu__nld_u16(a))); }
SPU__AI u128 spu_ai(u128 a, int32_t imm)  { return spu__nst_u32(vaddq_u32(spu__nld_u32(a), vdupq_n_u32((uint32_t)imm))); }
SPU__AI u128 spu_ahi(u128 a, int32_t imm) { return spu__nst_u16(vaddq_u16(spu__nld_u16(a), vdupq_n_u16((uint16_t)imm))); }
SPU__AI u128 spu_sfi(u128 a, int32_t imm) { return spu__nst_u32(vsubq_u32(vdupq_n_u32((uint32_t)imm), spu__nld_u32(a))); }
SPU__AI u128 spu_sfhi(u128 a, int32_t imm){ return spu__nst_u16(vsubq_u16(vdupq_n_u16((uint16_t)imm), spu__nld_u16(a))); }
SPU__AI u128 spu_addx(u128 a, u128 b, u128 t) {
    const uint32x4_t A = spu__nld_u32(a), B = spu__nld_u32(b), T = spu__nld_u32(t);
    return spu__nst_u32(vaddq_u32(vaddq_u32(A, B), vandq_u32(T, vdupq_n_u32(1))));
}
SPU__AI u128 spu_sfx(u128 a, u128 b, u128 t) {
    const uint32x4_t A = spu__nld_u32(a), B = spu__nld_u32(b), T = spu__nld_u32(t);
    const uint32x4_t na = veorq_u32(A, vdupq_n_u32(0xFFFFFFFFu));
    return spu__nst_u32(vaddq_u32(vaddq_u32(B, na), vandq_u32(T, vdupq_n_u32(1))));
}
#elif SPU__SSE2
SPU__AI u128 spu_a(u128 a, u128 b)   { return spu__st128(_mm_add_epi32(spu__ld128(a), spu__ld128(b))); }
SPU__AI u128 spu_sf(u128 a, u128 b)  { return spu__st128(_mm_sub_epi32(spu__ld128(b), spu__ld128(a))); }
SPU__AI u128 spu_ah(u128 a, u128 b)  { return spu__st128(_mm_add_epi16(spu__ld128(a), spu__ld128(b))); }
SPU__AI u128 spu_sfh(u128 a, u128 b) { return spu__st128(_mm_sub_epi16(spu__ld128(b), spu__ld128(a))); }
SPU__AI u128 spu_ai(u128 a, int32_t imm)  { return spu__st128(_mm_add_epi32(spu__ld128(a), _mm_set1_epi32(imm))); }
SPU__AI u128 spu_ahi(u128 a, int32_t imm) { return spu__st128(_mm_add_epi16(spu__ld128(a), _mm_set1_epi16((short)(uint16_t)imm))); }
SPU__AI u128 spu_sfi(u128 a, int32_t imm) { return spu__st128(_mm_sub_epi32(_mm_set1_epi32(imm), spu__ld128(a))); }
SPU__AI u128 spu_sfhi(u128 a, int32_t imm){ return spu__st128(_mm_sub_epi16(_mm_set1_epi16((short)(uint16_t)imm), spu__ld128(a))); }
SPU__AI u128 spu_addx(u128 a, u128 b, u128 t) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b), T = spu__ld128(t);
    return spu__st128(_mm_add_epi32(_mm_add_epi32(A, B), _mm_and_si128(T, _mm_set1_epi32(1))));
}
SPU__AI u128 spu_sfx(u128 a, u128 b, u128 t) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b), T = spu__ld128(t);
    const __m128i na = _mm_xor_si128(A, _mm_set1_epi32(-1));
    return spu__st128(_mm_add_epi32(_mm_add_epi32(B, na), _mm_and_si128(T, _mm_set1_epi32(1))));
}
#else
SPU__AI u128 spu_a(u128 a, u128 b)  { u128 r; r._u32[0]=a._u32[0]+b._u32[0]; r._u32[1]=a._u32[1]+b._u32[1]; r._u32[2]=a._u32[2]+b._u32[2]; r._u32[3]=a._u32[3]+b._u32[3]; return r; }
SPU__AI u128 spu_sf(u128 a, u128 b) { u128 r; r._u32[0]=b._u32[0]-a._u32[0]; r._u32[1]=b._u32[1]-a._u32[1]; r._u32[2]=b._u32[2]-a._u32[2]; r._u32[3]=b._u32[3]-a._u32[3]; return r; }
SPU__AI u128 spu_ah(u128 a, u128 b) { u128 r; for(int i=0;i<8;i++) r._u16[i]=(uint16_t)(a._u16[i]+b._u16[i]); return r; }
SPU__AI u128 spu_sfh(u128 a, u128 b){ u128 r; for(int i=0;i<8;i++) r._u16[i]=(uint16_t)(b._u16[i]-a._u16[i]); return r; }
SPU__AI u128 spu_ai(u128 a, int32_t imm) { u128 r; for(int i=0;i<4;i++) r._u32[i]=a._u32[i]+(uint32_t)imm; return r; }
SPU__AI u128 spu_ahi(u128 a, int32_t imm){ u128 r; for(int i=0;i<8;i++) r._u16[i]=(uint16_t)(a._u16[i]+(uint16_t)imm); return r; }
SPU__AI u128 spu_sfi(u128 a, int32_t imm) { u128 r; for(int i=0;i<4;i++) r._u32[i]=(uint32_t)imm-a._u32[i]; return r; }
SPU__AI u128 spu_sfhi(u128 a, int32_t imm){ u128 r; for(int i=0;i<8;i++) r._u16[i]=(uint16_t)((uint16_t)imm-a._u16[i]); return r; }
SPU__AI u128 spu_addx(u128 a, u128 b, u128 t) { u128 r; for(int i=0;i<4;i++) r._u32[i]=a._u32[i]+b._u32[i]+(t._u32[i]&1); return r; }
SPU__AI u128 spu_sfx(u128 a, u128 b, u128 t) { u128 r; for(int i=0;i<4;i++) r._u32[i]=b._u32[i]+~a._u32[i]+(t._u32[i]&1u); return r; }
#endif

/* ---- multiply (low halfword of each word x ... -> 32-bit, per SPU mpy) ----
 * Sub-lane indexing assumes a little-endian host (matches the recompiler's
 * target). The "low halfword of word i" in SPU BE semantics is _s16[2i] on
 * an LE host (NOT _s16[2i+1], which would be correct on a BE host). */
#if SPU__NEON
SPU__AI u128 spu_mpy(u128 a, u128 b) {
    return spu__nst_s32(spu__nmul_even_s16(spu__nld_s16(a), spu__nld_s16(b)));
}
/* mpya: 16x16 signed multiply of low halves + add rc (per word, RRR form). */
SPU__AI u128 spu_mpya(u128 a, u128 b, u128 c) {
    const int32x4_t p = spu__nmul_even_s16(spu__nld_s16(a), spu__nld_s16(b));
    return spu__nst_s32(vaddq_s32(p, spu__nld_s32(c)));
}
SPU__AI u128 spu_mpyi(u128 a, int32_t imm) {
    const int16x8_t bi = vdupq_n_s16((int16_t)imm);
    return spu__nst_s32(spu__nmul_even_s16(spu__nld_s16(a), bi));
}
#elif SPU__SSE2
/* 16x16->32 products of one halfword per word using only SSE2 (no pmulld).
 * mullo/mulhi_epu16 give both halves of every 16x16 product; masking/shifting
 * the wanted lane straight into place replaces the 3-op unpack+shuffle. */
SPU__AI __m128i spu__mulu16lo(__m128i a, __m128i b) {
    const __m128i lo = _mm_mullo_epi16(a, b);
    const __m128i hi = _mm_mulhi_epu16(a, b);
    return _mm_or_si128(_mm_and_si128(lo, _mm_set1_epi32(0xFFFF)),
                        _mm_slli_epi32(hi, 16));
}
SPU__AI __m128i spu__mulu16hi(__m128i a, __m128i b) {
    const __m128i lo = _mm_mullo_epi16(a, b);
    const __m128i hi = _mm_mulhi_epu16(a, b);
    return _mm_or_si128(_mm_srli_epi32(lo, 16),
                        _mm_and_si128(hi, _mm_set1_epi32((int)0xFFFF0000u)));
}
SPU__AI u128 spu_mpy(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    return spu__st128(_mm_madd_epi16(_mm_and_si128(A, _mm_set1_epi32(0xFFFF)), B));
}
/* mpya: 16x16 signed multiply of low halves + add rc (per word, RRR form). */
SPU__AI u128 spu_mpya(u128 a, u128 b, u128 c) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b), C = spu__ld128(c);
    return spu__st128(_mm_add_epi32(_mm_madd_epi16(_mm_and_si128(A, _mm_set1_epi32(0xFFFF)), B), C));
}
SPU__AI u128 spu_mpyi(u128 a, int32_t imm) {
    const __m128i A = spu__ld128(a);
    return spu__st128(_mm_madd_epi16(A, _mm_set1_epi32((int)(uint32_t)(uint16_t)(int16_t)imm)));
}
#else
SPU__AI u128 spu_mpy(u128 a, u128 b)  { u128 r; for(int i=0;i<4;i++) r._s32[i]=(int32_t)a._s16[i*2]*(int32_t)b._s16[i*2]; return r; }
/* mpya: 16x16 signed multiply of low halves + add rc (per word, RRR form). */
SPU__AI u128 spu_mpya(u128 a, u128 b, u128 c) { u128 r; for(int i=0;i<4;i++) r._s32[i]=(int32_t)a._s16[i*2]*(int32_t)b._s16[i*2]+c._s32[i]; return r; }
SPU__AI u128 spu_mpyi(u128 a, int32_t imm) { u128 r; for(int i=0;i<4;i++) r._s32[i]=(int32_t)a._s16[i*2]*(int16_t)imm; return r; }
#endif
/* sfx: extended subtract rb-ra-1+carry; carry-in = low bit of old rt (RT is 3rd src). */
/* FI decodes the base and step fields produced by the hardware estimate
 * instructions; its second operand is not an ordinary reciprocal float. */
SPU__AI float spu_fi_scalar(uint32_t ra, uint32_t rb) {
    uint32_t exp = (rb >> 23) & 0xFFu;
    uint32_t base_bits = rb & 0xFFFFFC00u;
    float base; memcpy(&base, &base_bits, sizeof base);
    uint32_t step_frac = rb & 0x3FFu;
    float step;
    if (__builtin_expect(exp >= 14u && exp <= 244u, 1)) {
        uint32_t sb = (exp - 13u) << 23;
        float scale; memcpy(&scale, &sb, sizeof scale);
        step = (float)step_frac * scale;
    } else {
        step = ldexpf((float)step_frac, (int)exp - 127 - 13);
    }
    if (base < 0.0f) step = -step;
    float y = (float)(ra & 0x7FFFFu) * (1.0f / 524288.0f);
#if SPU__NEON
    float32x4_t vp = vmulq_f32(vdupq_n_f32(step), vdupq_n_f32(y));
#if defined(__GNUC__) || defined(__clang__)
    __asm__("" : "+w"(vp));
#endif
    return vgetq_lane_f32(vsubq_f32(vdupq_n_f32(base), vp), 0);
#elif SPU__SSE2
    return _mm_cvtss_f32(_mm_sub_ss(_mm_set_ss(base), _mm_mul_ss(_mm_set_ss(step), _mm_set_ss(y))));
#else
    return base - step * y;
#endif
}
SPU__AI u128 spu_fi_ref(u128 a, u128 b) {
    u128 r;
    for (int i = 0; i < 4; i++) {
        r._f32[i] = spu_fi_scalar(a._u32[i], b._u32[i]);
    }
    return r;
}
#if SPU__NEON || SPU__SSE2
SPU__COLD u128 spu__fi_ref_cold(u128 a, u128 b) { return spu_fi_ref(a, b); }
#endif
#if SPU__NEON
/* Vector fast path for the normal estimate exponent range [14,244] (all
 * step/y intermediates are exact there); cold/odd exponents use the scalar
 * reference. The multiply/subtract are kept separate to match the reference
 * rounding under every rounding mode and FMA-contraction setting. */
SPU__AI u128 spu_fi(u128 a, u128 b) {
    const uint32x4_t A = spu__nld_u32(a), B = spu__nld_u32(b);
    const uint32x4_t eb = vandq_u32(B, vdupq_n_u32(0x7F800000u));
    const uint32x4_t bad = vorrq_u32(
        vsubq_u32(eb, vdupq_n_u32(14u << 23)),
        vsubq_u32(vdupq_n_u32(244u << 23), eb));
#if defined(__aarch64__)
    if (__builtin_expect(vminvq_s32(vreinterpretq_s32_u32(bad)) < 0, 0)) return spu__fi_ref_cold(a, b);
#else
    const int32x2_t mn = vpmin_s32(vget_low_s32(vreinterpretq_s32_u32(bad)),
                                   vget_high_s32(vreinterpretq_s32_u32(bad)));
    if (__builtin_expect(vget_lane_s32(vpmin_s32(mn, mn), 0) < 0, 0)) return spu__fi_ref_cold(a, b);
#endif
    const float32x4_t base = vreinterpretq_f32_u32(vandq_u32(B, vdupq_n_u32(0xFFFFFC00u)));
    const float32x4_t p2 = vreinterpretq_f32_u32(vandq_u32(
        vsubq_u32(B, vdupq_n_u32(13u << 23)), vdupq_n_u32(0xFF800000u)));
    const float32x4_t step = vmulq_f32(
        vcvtq_f32_s32(vreinterpretq_s32_u32(vandq_u32(B, vdupq_n_u32(0x3FFu)))), p2);
    const float32x4_t y = vmulq_f32(
        vcvtq_f32_s32(vreinterpretq_s32_u32(vandq_u32(A, vdupq_n_u32(0x7FFFFu)))),
        vdupq_n_f32(1.0f / 524288.0f));
    float32x4_t prod = vmulq_f32(step, y);
#if defined(__GNUC__) || defined(__clang__)
    __asm__("" : "+w"(prod));
#endif
    return spu__nst_f32(vsubq_f32(base, prod));
}
#elif SPU__SSE2
/* Vector fast path for the normal estimate exponent range [14,244] (all
 * step/y intermediates are exact there); cold/odd exponents use the scalar
 * reference. The multiply/subtract are kept separate to match the reference
 * rounding under every MXCSR mode and FMA-contraction setting. */
SPU__AI u128 spu_fi(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    const __m128i eb = _mm_and_si128(B, _mm_set1_epi32(0x7F800000));
    const __m128i bad = _mm_or_si128(
        _mm_sub_epi32(eb, _mm_set1_epi32(14 << 23)),
        _mm_sub_epi32(_mm_set1_epi32(244 << 23), eb));
    if (__builtin_expect(_mm_movemask_ps(_mm_castsi128_ps(bad)) != 0, 0)) return spu__fi_ref_cold(a, b);
    const __m128 base = _mm_castsi128_ps(_mm_and_si128(B, _mm_set1_epi32((int)0xFFFFFC00u)));
    const __m128 p2 = _mm_castsi128_ps(_mm_and_si128(
        _mm_sub_epi32(B, _mm_set1_epi32(13 << 23)),
        _mm_set1_epi32((int)0xFF800000u)));
    const __m128 step = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(B, _mm_set1_epi32(0x3FF))), p2);
    const __m128 y = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(A, _mm_set1_epi32(0x7FFFF))), _mm_set1_ps(1.0f / 524288.0f));
    __m128 prod = _mm_mul_ps(step, y);
#if defined(__GNUC__) || defined(__clang__)
    /* Keep the round-separated product opaque: blocks FMA contraction and
     * sign-folding into the subtract under directed MXCSR modes. */
    __asm__("" : "+x"(prod));
#endif
    return spu__st128(_mm_castps_si128(_mm_sub_ps(base, prod)));
}
#else
SPU__AI u128 spu_fi(u128 a, u128 b) { return spu_fi_ref(a, b); }
#endif
#if SPU__NEON
SPU__AI u128 spu_mpyu(u128 a, u128 b) {
    return spu__nst_u32(spu__nmul_even_u16(spu__nld_u16(a), spu__nld_u16(b)));
}
#elif defined(__SSE4_1__)
SPU__AI u128 spu_mpyu(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    const __m128i m = _mm_set1_epi32(0xFFFF);
    return spu__st128(_mm_mullo_epi32(_mm_and_si128(A, m), _mm_and_si128(B, m)));
}
#elif SPU__SSE2
SPU__AI u128 spu_mpyu(u128 a, u128 b) { return spu__st128(spu__mulu16lo(spu__ld128(a), spu__ld128(b))); }
#else
SPU__AI u128 spu_mpyu(u128 a, u128 b) { u128 r; for(int i=0;i<4;i++) r._u32[i]=(uint32_t)a._u16[i*2]*(uint32_t)b._u16[i*2]; return r; }
#endif

/* ---- bitwise logic (whole 128 bits) ---- */
#if SPU__NEON
SPU__AI u128 spu_and(u128 a, u128 b) { return spu__nst_u32(vandq_u32(spu__nld_u32(a), spu__nld_u32(b))); }
SPU__AI u128 spu_or(u128 a, u128 b)  { return spu__nst_u32(vorrq_u32(spu__nld_u32(a), spu__nld_u32(b))); }
SPU__AI u128 spu_xor(u128 a, u128 b) { return spu__nst_u32(veorq_u32(spu__nld_u32(a), spu__nld_u32(b))); }
SPU__AI u128 spu_nand(u128 a, u128 b){ return spu__nst_u32(vmvnq_u32(vandq_u32(spu__nld_u32(a), spu__nld_u32(b)))); }
SPU__AI u128 spu_nor(u128 a, u128 b) { return spu__nst_u32(vmvnq_u32(vorrq_u32(spu__nld_u32(a), spu__nld_u32(b)))); }
SPU__AI u128 spu_andc(u128 a, u128 b){ return spu__nst_u32(vbicq_u32(spu__nld_u32(a), spu__nld_u32(b))); }
SPU__AI u128 spu_orc(u128 a, u128 b) { return spu__nst_u32(vorrq_u32(spu__nld_u32(a), vmvnq_u32(spu__nld_u32(b)))); }
SPU__AI u128 spu_andi(u128 a, int32_t imm){ return spu__nst_u32(vandq_u32(spu__nld_u32(a), vdupq_n_u32((uint32_t)imm))); }
SPU__AI u128 spu_ori(u128 a, int32_t imm) { return spu__nst_u32(vorrq_u32(spu__nld_u32(a), vdupq_n_u32((uint32_t)imm))); }
SPU__AI u128 spu_xori(u128 a, int32_t imm){ return spu__nst_u32(veorq_u32(spu__nld_u32(a), vdupq_n_u32((uint32_t)imm))); }
#elif SPU__SSE2
SPU__AI u128 spu_and(u128 a, u128 b) { return spu__st128(_mm_and_si128(spu__ld128(a), spu__ld128(b))); }
SPU__AI u128 spu_or(u128 a, u128 b)  { return spu__st128(_mm_or_si128(spu__ld128(a), spu__ld128(b))); }
SPU__AI u128 spu_xor(u128 a, u128 b) { return spu__st128(_mm_xor_si128(spu__ld128(a), spu__ld128(b))); }
SPU__AI u128 spu_nand(u128 a, u128 b){ return spu__st128(_mm_xor_si128(_mm_and_si128(spu__ld128(a), spu__ld128(b)), _mm_set1_epi32(-1))); }
SPU__AI u128 spu_nor(u128 a, u128 b) { return spu__st128(_mm_xor_si128(_mm_or_si128(spu__ld128(a), spu__ld128(b)), _mm_set1_epi32(-1))); }
SPU__AI u128 spu_andc(u128 a, u128 b){ return spu__st128(_mm_andnot_si128(spu__ld128(b), spu__ld128(a))); }
SPU__AI u128 spu_orc(u128 a, u128 b) { return spu__st128(_mm_or_si128(spu__ld128(a), _mm_xor_si128(spu__ld128(b), _mm_set1_epi32(-1)))); }
SPU__AI u128 spu_andi(u128 a, int32_t imm){ return spu__st128(_mm_and_si128(spu__ld128(a), _mm_set1_epi32(imm))); }
SPU__AI u128 spu_ori(u128 a, int32_t imm) { return spu__st128(_mm_or_si128(spu__ld128(a), _mm_set1_epi32(imm))); }
SPU__AI u128 spu_xori(u128 a, int32_t imm){ return spu__st128(_mm_xor_si128(spu__ld128(a), _mm_set1_epi32(imm))); }
#else
SPU__AI u128 spu_and(u128 a, u128 b) { u128 r; r._u64[0]=a._u64[0]&b._u64[0]; r._u64[1]=a._u64[1]&b._u64[1]; return r; }
SPU__AI u128 spu_or(u128 a, u128 b)  { u128 r; r._u64[0]=a._u64[0]|b._u64[0]; r._u64[1]=a._u64[1]|b._u64[1]; return r; }
SPU__AI u128 spu_xor(u128 a, u128 b) { u128 r; r._u64[0]=a._u64[0]^b._u64[0]; r._u64[1]=a._u64[1]^b._u64[1]; return r; }
SPU__AI u128 spu_nand(u128 a, u128 b){ u128 r; r._u64[0]=~(a._u64[0]&b._u64[0]); r._u64[1]=~(a._u64[1]&b._u64[1]); return r; }
SPU__AI u128 spu_nor(u128 a, u128 b) { u128 r; r._u64[0]=~(a._u64[0]|b._u64[0]); r._u64[1]=~(a._u64[1]|b._u64[1]); return r; }
SPU__AI u128 spu_andc(u128 a, u128 b){ u128 r; r._u64[0]=a._u64[0]&~b._u64[0]; r._u64[1]=a._u64[1]&~b._u64[1]; return r; }
SPU__AI u128 spu_orc(u128 a, u128 b) { u128 r; r._u64[0]=a._u64[0]|~b._u64[0]; r._u64[1]=a._u64[1]|~b._u64[1]; return r; }
SPU__AI u128 spu_andi(u128 a, int32_t imm){ u128 r; for(int i=0;i<4;i++) r._u32[i]=a._u32[i]&(uint32_t)imm; return r; }
SPU__AI u128 spu_ori(u128 a, int32_t imm) { u128 r; for(int i=0;i<4;i++) r._u32[i]=a._u32[i]|(uint32_t)imm; return r; }
SPU__AI u128 spu_xori(u128 a, int32_t imm){ u128 r; for(int i=0;i<4;i++) r._u32[i]=a._u32[i]^(uint32_t)imm; return r; }
#endif

/* ---- count leading zeros / population count per byte ---- */
#if SPU__NEON
SPU__AI u128 spu_clz(u128 a) { return spu__nst_u32(vclzq_u32(spu__nld_u32(a))); }
#elif defined(__SSE4_1__)
SPU__AI u128 spu_clz(u128 a) {
    /* Exact 16-bit split -> IEEE float32 exponent (16 bits < 24-bit mantissa: zero rounding
     * in all 4 MXCSR modes including FTZ/DAZ). Zero GPR roundtrips, zero LUTs. */
    const __m128i A = spu__ld128(a);
    const __m128i hi = _mm_srli_epi32(A, 16);
    const __m128i nz = _mm_cmpeq_epi32(hi, _mm_setzero_si128());
    const __m128i v = _mm_blendv_epi8(hi, A, nz);
    const __m128i exp = _mm_srli_epi32(_mm_castps_si128(_mm_cvtepi32_ps(v)), 23);
    const __m128i base = _mm_sub_epi32(_mm_set1_epi32(142), _mm_slli_epi32(nz, 4));
    return spu__st128(_mm_min_epu32(_mm_sub_epi32(base, exp), _mm_set1_epi32(32)));
}
#elif SPU__SSE2
SPU__AI u128 spu_clz(u128 a) {
    const __m128i A = spu__ld128(a), zero = _mm_setzero_si128();
    const __m128i hi = _mm_srli_epi32(A, 16);
    const __m128i nz = _mm_cmpeq_epi32(hi, zero);
    const __m128i v = _mm_or_si128(_mm_and_si128(nz, A), _mm_andnot_si128(nz, hi));
    const __m128i exp = _mm_srli_epi32(_mm_castps_si128(_mm_cvtepi32_ps(v)), 23);
    const __m128i base = _mm_sub_epi32(_mm_set1_epi32(142), _mm_slli_epi32(nz, 4));
    const __m128i r = _mm_sub_epi32(base, exp);
    const __m128i over = _mm_cmpgt_epi32(r, _mm_set1_epi32(31));
    return spu__st128(_mm_or_si128(_mm_and_si128(over, _mm_set1_epi32(32)),
                                   _mm_andnot_si128(over, r)));
}
#else
SPU__AI u128 spu_clz(u128 a)  { u128 r; for(int i=0;i<4;i++) r._u32[i]=(uint32_t)spu_clz32(a._u32[i]); return r; }
#endif
SPU__AI u128 spu_cntb_ref(u128 a) { u128 r; for(int i=0;i<16;i++){ uint8_t v=a._u8[i],c=0; while(v){c+=v&1;v>>=1;} r._u8[i]=c; } return r; }
SPU__AI uint32_t spu__cntb_u32(uint32_t x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (x + (x >> 4)) & 0x0F0F0F0Fu;
}
#if SPU__NEON
SPU__AI u128 spu_cntb(u128 a) { return spu__nst_u8(vcntq_u8(spu__nvld(a))); }
#elif SPU__SIMD
SPU__AI u128 spu_cntb(u128 a){
    const __m128i A = spu__ld128(a);
    const __m128i lut = _mm_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);
    const __m128i m = _mm_set1_epi8(0x0F);
    const __m128i r = _mm_add_epi8(_mm_shuffle_epi8(lut, _mm_and_si128(A, m)),
                                   _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(A, 4), m)));
    return spu__st128(r);
}
#elif SPU__SSE2
SPU__AI u128 spu_cntb(u128 a) {
    __m128i x = spu__ld128(a);
    x = _mm_sub_epi32(x, _mm_and_si128(_mm_srli_epi32(x, 1), _mm_set1_epi32(0x55555555)));
    x = _mm_add_epi32(_mm_and_si128(x, _mm_set1_epi32(0x33333333)),
                      _mm_and_si128(_mm_srli_epi32(x, 2), _mm_set1_epi32(0x33333333)));
    x = _mm_and_si128(_mm_add_epi32(x, _mm_srli_epi32(x, 4)), _mm_set1_epi32(0x0F0F0F0F));
    return spu__st128(x);
}
#else
SPU__AI u128 spu_cntb(u128 a) {
    u128 r;
    for (int i = 0; i < 4; i++) r._u32[i] = spu__cntb_u32(a._u32[i]);
    return r;
}
#endif

/* ---- compares: all-ones / all-zeros per lane ---- */
#if SPU__NEON
SPU__AI u128 spu_ceq(u128 a, u128 b)  { return spu__nst_u32(vceqq_u32(spu__nld_u32(a), spu__nld_u32(b))); }
SPU__AI u128 spu_ceqh(u128 a, u128 b) { return spu__nst_u16(vceqq_u16(spu__nld_u16(a), spu__nld_u16(b))); }
SPU__AI u128 spu_ceqb(u128 a, u128 b) { return spu__nst_u8(vceqq_u8(spu__nvld(a), spu__nvld(b))); }
SPU__AI u128 spu_cgt(u128 a, u128 b)  { return spu__nst_u32(vcgtq_s32(spu__nld_s32(a), spu__nld_s32(b))); }
SPU__AI u128 spu_cgth(u128 a, u128 b) { return spu__nst_u16(vcgtq_s16(spu__nld_s16(a), spu__nld_s16(b))); }
SPU__AI u128 spu_cgtb(u128 a, u128 b) { return spu__nst_u8(vcgtq_s8(spu__nld_s8(a), spu__nld_s8(b))); }
SPU__AI u128 spu_clgt(u128 a, u128 b) { return spu__nst_u32(vcgtq_u32(spu__nld_u32(a), spu__nld_u32(b))); }
SPU__AI u128 spu_clgth(u128 a, u128 b){ return spu__nst_u16(vcgtq_u16(spu__nld_u16(a), spu__nld_u16(b))); }
SPU__AI u128 spu_clgtb(u128 a, u128 b){ return spu__nst_u8(vcgtq_u8(spu__nvld(a), spu__nvld(b))); }
SPU__AI u128 spu_ceqi(u128 a, int32_t imm) { return spu__nst_u32(vceqq_u32(spu__nld_u32(a), vdupq_n_u32((uint32_t)imm))); }
SPU__AI u128 spu_cgti(u128 a, int32_t imm) { return spu__nst_u32(vcgtq_s32(spu__nld_s32(a), vdupq_n_s32(imm))); }
SPU__AI u128 spu_clgti(u128 a, int32_t imm) { return spu__nst_u32(vcgtq_u32(spu__nld_u32(a), vdupq_n_u32((uint32_t)imm))); }
#elif SPU__SSE2
SPU__AI u128 spu_ceq(u128 a, u128 b)  { return spu__st128(_mm_cmpeq_epi32(spu__ld128(a), spu__ld128(b))); }
SPU__AI u128 spu_ceqh(u128 a, u128 b) { return spu__st128(_mm_cmpeq_epi16(spu__ld128(a), spu__ld128(b))); }
SPU__AI u128 spu_ceqb(u128 a, u128 b) { return spu__st128(_mm_cmpeq_epi8(spu__ld128(a), spu__ld128(b))); }
SPU__AI u128 spu_cgt(u128 a, u128 b)  { return spu__st128(_mm_cmpgt_epi32(spu__ld128(a), spu__ld128(b))); }
SPU__AI u128 spu_cgth(u128 a, u128 b) { return spu__st128(_mm_cmpgt_epi16(spu__ld128(a), spu__ld128(b))); }
SPU__AI u128 spu_cgtb(u128 a, u128 b) { return spu__st128(_mm_cmpgt_epi8(spu__ld128(a), spu__ld128(b))); }
SPU__AI u128 spu_clgt(u128 a, u128 b) {
    const __m128i s = _mm_set1_epi32((int)0x80000000u);
    return spu__st128(_mm_cmpgt_epi32(_mm_xor_si128(spu__ld128(a), s), _mm_xor_si128(spu__ld128(b), s)));
}
SPU__AI u128 spu_clgth(u128 a, u128 b) {
    const __m128i s = _mm_set1_epi16((short)0x8000);
    return spu__st128(_mm_cmpgt_epi16(_mm_xor_si128(spu__ld128(a), s), _mm_xor_si128(spu__ld128(b), s)));
}
SPU__AI u128 spu_clgtb(u128 a, u128 b) {
    const __m128i s = _mm_set1_epi8((char)0x80);
    return spu__st128(_mm_cmpgt_epi8(_mm_xor_si128(spu__ld128(a), s), _mm_xor_si128(spu__ld128(b), s)));
}
SPU__AI u128 spu_ceqi(u128 a, int32_t imm) { return spu__st128(_mm_cmpeq_epi32(spu__ld128(a), _mm_set1_epi32(imm))); }
SPU__AI u128 spu_cgti(u128 a, int32_t imm) { return spu__st128(_mm_cmpgt_epi32(spu__ld128(a), _mm_set1_epi32(imm))); }
SPU__AI u128 spu_clgti(u128 a, int32_t imm) {
    const __m128i A = spu__ld128(a);
    return spu__st128(_mm_cmpgt_epi32(
        _mm_xor_si128(A, _mm_set1_epi32((int)0x80000000u)),
        _mm_set1_epi32((int)((uint32_t)imm ^ 0x80000000u))));
}
#else
SPU__AI u128 spu_ceq(u128 a, u128 b)  { u128 r; for(int i=0;i<4;i++) r._u32[i]=(a._u32[i]==b._u32[i])?0xFFFFFFFFu:0; return r; }
SPU__AI u128 spu_ceqh(u128 a, u128 b) { u128 r; for(int i=0;i<8;i++) r._u16[i]=(a._u16[i]==b._u16[i])?0xFFFFu:0; return r; }
SPU__AI u128 spu_ceqb(u128 a, u128 b) { u128 r; for(int i=0;i<16;i++) r._u8[i]=(a._u8[i]==b._u8[i])?0xFFu:0; return r; }
SPU__AI u128 spu_cgt(u128 a, u128 b)  { u128 r; for(int i=0;i<4;i++) r._u32[i]=(a._s32[i]>b._s32[i])?0xFFFFFFFFu:0; return r; }
SPU__AI u128 spu_cgth(u128 a, u128 b) { u128 r; for(int i=0;i<8;i++) r._u16[i]=(a._s16[i]>b._s16[i])?0xFFFFu:0; return r; }
SPU__AI u128 spu_cgtb(u128 a, u128 b) { u128 r; for(int i=0;i<16;i++) r._u8[i]=(a._s8[i]>b._s8[i])?0xFFu:0; return r; }
SPU__AI u128 spu_clgt(u128 a, u128 b) { u128 r; for(int i=0;i<4;i++) r._u32[i]=(a._u32[i]>b._u32[i])?0xFFFFFFFFu:0; return r; }
SPU__AI u128 spu_clgth(u128 a, u128 b){ u128 r; for(int i=0;i<8;i++) r._u16[i]=(a._u16[i]>b._u16[i])?0xFFFFu:0; return r; }
SPU__AI u128 spu_clgtb(u128 a, u128 b){ u128 r; for(int i=0;i<16;i++) r._u8[i]=(a._u8[i]>b._u8[i])?0xFFu:0; return r; }
SPU__AI u128 spu_ceqi(u128 a, int32_t imm) { u128 r; for(int i=0;i<4;i++) r._u32[i]=(a._s32[i]==imm)?0xFFFFFFFFu:0; return r; }
SPU__AI u128 spu_cgti(u128 a, int32_t imm) { u128 r; for(int i=0;i<4;i++) r._u32[i]=(a._s32[i]>imm)?0xFFFFFFFFu:0; return r; }
SPU__AI u128 spu_clgti(u128 a, int32_t imm){ u128 r; for(int i=0;i<4;i++) r._u32[i]=(a._u32[i]>(uint32_t)imm)?0xFFFFFFFFu:0; return r; }
#endif

/* ---- select / shuffle ---- */
SPU__AI u128 spu_selb(u128 a, u128 b, u128 c) {
#if SPU__NEON
    const uint8x16_t A = spu__nvld(a), B = spu__nvld(b), C = spu__nvld(c);
    return spu__nvst(vbslq_u8(C, B, A));
#elif defined(__AVX512VL__)
    return spu__st128(_mm_ternarylogic_epi32(spu__ld128(a), spu__ld128(b), spu__ld128(c), 0xD8));
#elif SPU__SSE2
    const __m128i A = spu__ld128(a), B = spu__ld128(b), C = spu__ld128(c);
    return spu__st128(_mm_or_si128(_mm_andnot_si128(C, A), _mm_and_si128(B, C)));
#else
    u128 r;
    r._u64[0]=(a._u64[0]&~c._u64[0])|(b._u64[0]&c._u64[0]);
    r._u64[1]=(a._u64[1]&~c._u64[1])|(b._u64[1]&c._u64[1]);
    return r;
#endif
}
/* shufb special selectors per Cell BE ISA:
 *   sel & 0xE0 == 0xE0 -> 0x80
 *   sel & 0xC0 == 0xC0 -> 0xFF
 *   sel & 0xC0 == 0x80 -> 0x00
 *   otherwise           -> concat{a,b}[sel & 0x1F] */
SPU__AI u128 spu_shufb_ref(u128 a, u128 b, u128 c) {
    /* shufb is defined on SPU byte positions. Our u128 is host-native LE, so SPU
     * byte P lives at _u8[SPU_W(P)]; map every access (the concat source, the
     * control, and the result) through SPU_W so a control supplied as an immediate
     * (ila/il) or an LS-loaded constant -- already in true SPU byte order -- is
     * interpreted correctly. The cbd/chd/cwd/cdd generators below produce true
     * SPU-byte-order selectors to match. */
    u128 r;
    for (int t = 0; t < 16; t++) {
        const uint8_t s = c._u8[SPU_W(t)];
        uint8_t v;
        if      ((s & 0xE0) == 0xE0) v = 0x80;
        else if ((s & 0xC0) == 0xC0) v = 0xFF;
        else if ((s & 0xC0) == 0x80) v = 0x00;
        else if ((s & 0x10) == 0)    v = a._u8[SPU_W(s & 0x0F)];
        else                         v = b._u8[SPU_W(s & 0x0F)];
        r._u8[SPU_W(t)] = v;
    }
    return r;
}
#if SPU__NEON
/* vqtbl2q_u8 version: table A|B (bytes 0..15 select A, 16..31 select B),
 * index = (selector & 0x1F) ^ 3 (SPU_W within-word byte reversal), zeroed
 * for selector >= 0x80, plus the high-nibble special LUT (FF/80). Bit-exact
 * with spu_shufb_ref for every control byte. */
SPU__AI u128 spu_shufb(u128 a, u128 b, u128 c) {
    const uint8x16_t A = spu__nvld(a), B = spu__nvld(b), C = spu__nvld(c);
    uint8x16x2_t ab; ab.val[0] = A; ab.val[1] = B;
    const uint8x16_t idx = veorq_u8(vandq_u8(C, vdupq_n_u8(0x1F)), vdupq_n_u8(0x03));
    const uint8x16_t valid = vcltq_u8(C, vdupq_n_u8(0x80));
    uint8x16_t r = vandq_u8(vqtbl2q_u8(ab, idx), valid);
    const uint8x16_t lut = vld1q_u8(spu__t_shufb_lut);
    r = vorrq_u8(r, vqtbl1q_u8(lut, vshrq_n_u8(C, 4)));
    return spu__nvst(r);
}
#elif SPU__SIMD
/* pshufb version: one of the hottest SPU ops (~11% of GH3's FMOD mixer task
 * as the byte loop). SPU byte P lives at host byte SPU_W(P), i.e. the bytes
 * of each 32-bit word reversed, so swap into SPU order, select, swap back.
 * v131: no byte swaps. Swapping a, b, c into SPU order and the result back cancels for the control
 * (SPU_W is an involution: result host byte h is decided by control host byte h), and SPU byte j of
 * a register is host byte j^3, so the selector's low nibble indexes a/b directly after ^3. Bit 4
 * (b vs a) is moved to bit 7 for blendv by a 16-bit shift left by 3 (only each byte's bit 7 is
 * read). pshufb zeroes the 10x/110/111 bytes (bit 7 set, kept by the ^3), and a 16-entry LUT on the
 * high nibble ORs in 0x00 / 0xFF / 0x80. Everything that depends only on c hoists out of loops when
 * the control is loop-invariant (the usual case). tests/test_spu_shufb.c + v131 harness: identical
 * to spu_shufb_ref for every control byte value. */
SPU__AI u128 spu_shufb(u128 a, u128 b, u128 c) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b), C = spu__ld128(c);
    const __m128i i = _mm_xor_si128(C, _mm_set1_epi8(0x03));
    const __m128i pa = _mm_shuffle_epi8(A, i);
    const __m128i pb = _mm_shuffle_epi8(B, i);
    const __m128i mask = _mm_slli_epi16(C, 3);
#if defined(__SSE4_1__)
    __m128i r = _mm_blendv_epi8(pa, pb, mask);
#else
    const __m128i sel = _mm_cmpgt_epi8(_mm_setzero_si128(), mask);
    __m128i r = _mm_or_si128(_mm_andnot_si128(sel, pa), _mm_and_si128(pb, sel));
#endif
    const __m128i lut = _mm_setr_epi8(0,0,0,0, 0,0,0,0, 0,0,0,0, (char)0xFF,(char)0xFF,(char)0x80,(char)0x80);
    r = _mm_or_si128(r, _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(C, 4), _mm_set1_epi8(0x0F))));
    return spu__st128(r);
}
#else
SPU__AI u128 spu_shufb(u128 a, u128 b, u128 c) { return spu_shufb_ref(a, b, c); }
#endif

/* ---- shift / rotate immediate (word lanes) ---- */
#if SPU__NEON
SPU__AI u128 spu_shli(u128 a, int sh)  { return spu__nst_u32(vshlq_u32(spu__nld_u32(a), vdupq_n_s32(sh & 0x3F))); }
SPU__AI u128 spu_shlhi(u128 a, int sh) { return spu__nst_u16(vshlq_u16(spu__nld_u16(a), vdupq_n_s16(sh & 0x1F))); }
SPU__AI u128 spu_roti(u128 a, int sh)  {
    const int s = sh & 31;
    const uint32x4_t A = spu__nld_u32(a);
    return spu__nst_u32(vorrq_u32(vshlq_u32(A, vdupq_n_s32(s)),
                                  vshlq_u32(A, vdupq_n_s32(s - 32))));
}
SPU__AI u128 spu_rothi(u128 a, int sh) {
    const int s = sh & 15;
    const uint16x8_t A = spu__nld_u16(a);
    return spu__nst_u16(vorrq_u16(vshlq_u16(A, vdupq_n_s16(s)),
                                  vshlq_u16(A, vdupq_n_s16(s - 16))));
}
SPU__AI u128 spu_rotmi(u128 a, int i7)  {
    const int sh = (0 - i7) & 0x3F;
    return spu__nst_u32(vshlq_u32(spu__nld_u32(a), vdupq_n_s32(-sh)));
}
SPU__AI u128 spu_rotmai(u128 a, int i7) {
    const int sh = (0 - i7) & 0x3F;
    return spu__nst_s32(vshlq_s32(spu__nld_s32(a), vdupq_n_s32(-sh)));
}
SPU__AI u128 spu_rotmhi(u128 a, int i7) {
    const int sh = (0 - i7) & 0x1F;
    return spu__nst_u16(vshlq_u16(spu__nld_u16(a), vdupq_n_s16(-sh)));
}
#elif SPU__SSE2
SPU__AI u128 spu_shli(u128 a, int sh)  { return spu__st128(_mm_sll_epi32(spu__ld128(a), _mm_cvtsi32_si128(sh & 0x3F))); }
SPU__AI u128 spu_shlhi(u128 a, int sh) { return spu__st128(_mm_sll_epi16(spu__ld128(a), _mm_cvtsi32_si128(sh & 0x1F))); }
SPU__AI u128 spu_roti(u128 a, int sh)  {
    const int s = sh & 31;
    const __m128i A = spu__ld128(a);
    return spu__st128(_mm_or_si128(_mm_sll_epi32(A, _mm_cvtsi32_si128(s)),
                                   _mm_srl_epi32(A, _mm_cvtsi32_si128(32 - s))));
}
SPU__AI u128 spu_rothi(u128 a, int sh) {
    const int s = sh & 15;
    const __m128i A = spu__ld128(a);
    return spu__st128(_mm_or_si128(_mm_sll_epi16(A, _mm_cvtsi32_si128(s)),
                                   _mm_srl_epi16(A, _mm_cvtsi32_si128(16 - s))));
}
SPU__AI u128 spu_rotmi(u128 a, int i7)  { return spu__st128(_mm_srl_epi32(spu__ld128(a), _mm_cvtsi32_si128((0 - i7) & 0x3F))); }
SPU__AI u128 spu_rotmai(u128 a, int i7) { return spu__st128(_mm_sra_epi32(spu__ld128(a), _mm_cvtsi32_si128((0 - i7) & 0x3F))); }
SPU__AI u128 spu_rotmhi(u128 a, int i7) { return spu__st128(_mm_srl_epi16(spu__ld128(a), _mm_cvtsi32_si128((0 - i7) & 0x1F))); }
#else
SPU__AI u128 spu_shli(u128 a, int sh)  { u128 r; sh&=0x3F; for(int i=0;i<4;i++) r._u32[i]=(sh>31)?0:(a._u32[i]<<sh); return r; }
SPU__AI u128 spu_shlhi(u128 a, int sh) { u128 r; sh&=0x1F; for(int i=0;i<8;i++) r._u16[i]=(sh>15)?0:(uint16_t)(a._u16[i]<<sh); return r; }
SPU__AI u128 spu_roti(u128 a, int sh)  { u128 r; sh&=31; for(int i=0;i<4;i++) r._u32[i]=(a._u32[i]<<sh)|(a._u32[i]>>((32-sh)&31)); return r; }
SPU__AI u128 spu_rothi(u128 a, int sh) { u128 r; sh&=15; for(int i=0;i<8;i++) r._u16[i]=(uint16_t)((a._u16[i]<<sh)|(a._u16[i]>>((16-sh)&15))); return r; }
SPU__AI u128 spu_rotmi(u128 a, int i7)  { u128 r; int sh=(0-i7)&0x3F; for(int i=0;i<4;i++) r._u32[i]=(sh>31)?0:(a._u32[i]>>sh); return r; }
SPU__AI u128 spu_rotmai(u128 a, int i7) { u128 r; int sh=(0-i7)&0x3F; for(int i=0;i<4;i++) r._s32[i]=(sh>31)?(a._s32[i]>>31):(a._s32[i]>>sh); return r; }
SPU__AI u128 spu_rotmhi(u128 a, int i7) { u128 r; int sh=(0-i7)&0x1F; for(int i=0;i<8;i++) r._u16[i]=(sh>15)?0:(uint16_t)(a._u16[i]>>sh); return r; }
#endif
/* SSE2-only quadword byte shifts/rotates: decompose the byte count into
 * q = sh/4 whole 32-bit words (shuffled with immediate dword moves) and
 * r = sh%4 bytes within each word (uniform-count 32-bit shifts, which SSE2
 * has). Matches the pshufb tables bit for bit; used when SSSE3 is absent. */
#if SPU__SSE2 && !SPU__SIMD && !SPU__NEON
SPU__AI __m128i spu__qshl_bytes_sse2(__m128i A, int sh) {
    if (sh >= 16) return _mm_setzero_si128();
    const int q = sh >> 2, r = sh & 3;
    __m128i base, next;
    switch (q) {
    case 0: base = A; next = _mm_srli_si128(A, 4); break;
    case 1: base = _mm_srli_si128(A, 4); next = _mm_srli_si128(A, 8); break;
    case 2: base = _mm_srli_si128(A, 8); next = _mm_srli_si128(A, 12); break;
    default: base = _mm_srli_si128(A, 12); next = _mm_setzero_si128(); break;
    }
    if (r == 0) return base;
    return _mm_or_si128(_mm_sll_epi32(base, _mm_cvtsi32_si128(8 * r)),
                        _mm_srl_epi32(next, _mm_cvtsi32_si128(32 - 8 * r)));
}
SPU__AI __m128i spu__qshr_bytes_sse2(__m128i A, int sh) {
    if (sh >= 16) return _mm_setzero_si128();
    const int q = sh >> 2, r = sh & 3;
    __m128i base, prev;
    switch (q) {
    case 0: base = A; prev = _mm_slli_si128(A, 4); break;
    case 1: base = _mm_slli_si128(A, 4); prev = _mm_slli_si128(A, 8); break;
    case 2: base = _mm_slli_si128(A, 8); prev = _mm_slli_si128(A, 12); break;
    default: base = _mm_slli_si128(A, 12); prev = _mm_setzero_si128(); break;
    }
    if (r == 0) return base;
    return _mm_or_si128(_mm_srl_epi32(base, _mm_cvtsi32_si128(8 * r)),
                        _mm_sll_epi32(prev, _mm_cvtsi32_si128(32 - 8 * r)));
}
SPU__AI __m128i spu__qrot_bytes_sse2(__m128i A, int sh) {
    sh &= 15;
    const int q = sh >> 2, r = sh & 3;
    __m128i B;
    switch (q) {
    case 0: B = A; break;
    case 1: B = _mm_shuffle_epi32(A, _MM_SHUFFLE(0, 3, 2, 1)); break;
    case 2: B = _mm_shuffle_epi32(A, _MM_SHUFFLE(1, 0, 3, 2)); break;
    default: B = _mm_shuffle_epi32(A, _MM_SHUFFLE(2, 1, 0, 3)); break;
    }
    if (r == 0) return B;
    const __m128i next = _mm_shuffle_epi32(B, _MM_SHUFFLE(0, 3, 2, 1));
    return _mm_or_si128(_mm_sll_epi32(B, _mm_cvtsi32_si128(8 * r)),
                        _mm_srl_epi32(next, _mm_cvtsi32_si128(32 - 8 * r)));
}
#endif

SPU__AI u128 spu_shlqbyi_ref(u128 a, int sh) { u128 r=spu_zero(); sh&=0x1F; for(int i=0;i<16;i++){ int s=i+sh; if(s<16) r._u8[SPU_W(i)]=a._u8[SPU_W(s)]; } return r; }
#if SPU__SSE2 && !SPU__SIMD && !SPU__NEON
SPU__AI u128 spu_shlqbyi(u128 a, int sh) {
    return spu__st128(spu__qshl_bytes_sse2(spu__ld128(a), sh & 0x1F));
}
#elif SPU__SIMD || SPU__NEON
SPU__AI u128 spu_shlqbyi(u128 a, int sh){
    sh &= 0x1F;
    if (sh >= 16) return spu_zero();
#if defined(__GNUC__) || defined(__clang__)
    if (__builtin_constant_p(sh) && (sh & 3) == 0) {
#if SPU__NEON
        const uint8x16_t A = spu__nvld(a);
        const uint8x16_t Z = vdupq_n_u8(0);
        const uint8x16_t r = (sh == 0) ? A : (sh == 4) ? vextq_u8(A, Z, 4) : (sh == 8) ? vextq_u8(A, Z, 8) : vextq_u8(A, Z, 12);
        return spu__nvst(r);
#elif SPU__SSE2
        const __m128i A = spu__ld128(a);
        const __m128i r = (sh == 0) ? A : (sh == 4) ? _mm_srli_si128(A, 4) : (sh == 8) ? _mm_srli_si128(A, 8) : _mm_srli_si128(A, 12);
        return spu__st128(r);
#endif
    }
#endif
    return spu__pshufb(a, spu__t_shl[sh]);
}
#else
#define spu_shlqbyi spu_shlqbyi_ref
#endif
SPU__AI u128 spu_rotqbyi_ref(u128 a, int sh) { u128 r; sh&=0x0F; for(int i=0;i<16;i++) r._u8[SPU_W(i)]=a._u8[SPU_W((i+sh)&0x0F)]; return r; }
#if SPU__SSE2 && !SPU__SIMD && !SPU__NEON
SPU__AI u128 spu_rotqbyi(u128 a, int sh) {
    return spu__st128(spu__qrot_bytes_sse2(spu__ld128(a), sh & 0x0F));
}
#elif SPU__SIMD || SPU__NEON
SPU__AI u128 spu_rotqbyi(u128 a, int sh){
    sh &= 0x0F;
#if defined(__GNUC__) || defined(__clang__)
    if (__builtin_constant_p(sh) && (sh & 3) == 0) {
#if SPU__NEON
        const uint8x16_t A = spu__nvld(a);
        const uint8x16_t r = (sh == 0) ? A : (sh == 4) ? vextq_u8(A, A, 4) : (sh == 8) ? vextq_u8(A, A, 8) : vextq_u8(A, A, 12);
        return spu__nvst(r);
#elif SPU__SSE2
        const __m128i A = spu__ld128(a);
        const __m128i r = (sh == 0) ? A : (sh == 4) ? _mm_shuffle_epi32(A, _MM_SHUFFLE(0,3,2,1))
                  : (sh == 8) ? _mm_shuffle_epi32(A, _MM_SHUFFLE(1,0,3,2)) : _mm_shuffle_epi32(A, _MM_SHUFFLE(2,1,0,3));
        return spu__st128(r);
#endif
    }
#endif
    return spu__pshufb(a, spu__t_rot[sh]);
}
#else
#define spu_rotqbyi spu_rotqbyi_ref
#endif
/* Bit-level quadword shifts/rotates operate on the WHOLE 128-bit big-endian
 * value. Our _u64[0]/_u64[1] are word-SCRAMBLED (host-LE: _u64[0] = word0 |
 * word1<<32, but SPU's MS half is word0<<32 | word1), so native shifts on them
 * corrupt any bits crossing a 32-bit boundary. Assemble the logical hi/lo halves
 * with _u32[0] as most-significant, shift, then disassemble. */
#if SPU__NEON
SPU__AI u128 spu__qshl_bits(u128 a, int sh, int rot) {
    const uint8x16_t A8 = spu__nvld(a);
    const uint32x4_t A = vreinterpretq_u32_u8(A8);
    const uint8x16_t next = rot ? vextq_u8(A8, A8, 4) : vextq_u8(A8, vdupq_n_u8(0), 4);
    const uint32x4_t N = vreinterpretq_u32_u8(next);
    return spu__nst_u32(vorrq_u32(vshlq_u32(A, vdupq_n_s32(sh)),
                                  vshlq_u32(N, vdupq_n_s32(sh - 32))));
}
SPU__AI u128 spu__qshr_bits(u128 a, int sh) {
    const uint8x16_t A8 = spu__nvld(a);
    const uint32x4_t A = vreinterpretq_u32_u8(A8);
    const uint32x4_t P = vreinterpretq_u32_u8(vextq_u8(vdupq_n_u8(0), A8, 12));
    return spu__nst_u32(vorrq_u32(vshlq_u32(A, vdupq_n_s32(-sh)),
                                  vshlq_u32(P, vdupq_n_s32(32 - sh))));
}
SPU__AI u128 spu_shlqbii(u128 a, int sh) { return spu__qshl_bits(a, sh & 7, 0); }
SPU__AI u128 spu_rotqbii(u128 a, int sh) { return spu__qshl_bits(a, sh & 7, 1); }
SPU__AI u128 spu_shlqbi(u128 a, u128 b)  { return spu__qshl_bits(a, (int)(uint32_t)b._u32[0] & 7, 0); }
SPU__AI u128 spu_rotqbi(u128 a, u128 b)  { return spu__qshl_bits(a, (int)(uint32_t)b._u32[0] & 7, 1); }
SPU__AI u128 spu_rotqmbii(u128 a, int i7) { return spu__qshr_bits(a, (0 - i7) & 7); }
SPU__AI u128 spu_rotqmbi(u128 a, u128 b)  { return spu__qshr_bits(a, (0 - (int)b._u32[0]) & 7); }
#elif SPU__SSE2
SPU__AI u128 spu__qshl_bits(u128 a, int sh, int rot) {
    const __m128i A = spu__ld128(a);
    const __m128i N = rot ? _mm_shuffle_epi32(A, _MM_SHUFFLE(0, 3, 2, 1)) : _mm_srli_si128(A, 4);
    const __m128i c1 = _mm_cvtsi32_si128(sh), c2 = _mm_cvtsi32_si128(32 - sh);
    return spu__st128(_mm_or_si128(_mm_sll_epi32(A, c1), _mm_srl_epi32(N, c2)));
}
SPU__AI u128 spu__qshr_bits(u128 a, int sh) {
    const __m128i A = spu__ld128(a);
    const __m128i P = _mm_slli_si128(A, 4);
    const __m128i c1 = _mm_cvtsi32_si128(sh), c2 = _mm_cvtsi32_si128(32 - sh);
    return spu__st128(_mm_or_si128(_mm_srl_epi32(A, c1), _mm_sll_epi32(P, c2)));
}
SPU__AI u128 spu_shlqbii(u128 a, int sh) { return spu__qshl_bits(a, sh & 7, 0); }
SPU__AI u128 spu_rotqbii(u128 a, int sh) { return spu__qshl_bits(a, sh & 7, 1); }
SPU__AI u128 spu_shlqbi(u128 a, u128 b)  { return spu__qshl_bits(a, (int)(uint32_t)b._u32[0] & 7, 0); }
SPU__AI u128 spu_rotqbi(u128 a, u128 b)  { return spu__qshl_bits(a, (int)(uint32_t)b._u32[0] & 7, 1); }
SPU__AI u128 spu_rotqmbii(u128 a, int i7) { return spu__qshr_bits(a, (0 - i7) & 7); }
SPU__AI u128 spu_rotqmbi(u128 a, u128 b)  { return spu__qshr_bits(a, (0 - (int)b._u32[0]) & 7); }
#else
SPU__AI u128 spu_shlqbii(u128 a, int sh) { sh&=7; if(!sh) return a;
    uint64_t hi=((uint64_t)a._u32[0]<<32)|a._u32[1], lo=((uint64_t)a._u32[2]<<32)|a._u32[3];
    uint64_t nhi=(hi<<sh)|(lo>>(64-sh)), nlo=(lo<<sh);
    u128 r; r._u32[0]=(uint32_t)(nhi>>32); r._u32[1]=(uint32_t)nhi; r._u32[2]=(uint32_t)(nlo>>32); r._u32[3]=(uint32_t)nlo; return r; }
SPU__AI u128 spu_rotqbii(u128 a, int sh) { sh&=7; if(!sh) return a;
    uint64_t hi=((uint64_t)a._u32[0]<<32)|a._u32[1], lo=((uint64_t)a._u32[2]<<32)|a._u32[3];
    uint64_t nhi=(hi<<sh)|(lo>>(64-sh)), nlo=(lo<<sh)|(hi>>(64-sh));
    u128 r; r._u32[0]=(uint32_t)(nhi>>32); r._u32[1]=(uint32_t)nhi; r._u32[2]=(uint32_t)(nlo>>32); r._u32[3]=(uint32_t)nlo; return r; }
SPU__AI u128 spu_shlqbi(u128 a, u128 b){ int sh=b._u32[0]&7; if(!sh) return a;
    uint64_t hi=((uint64_t)a._u32[0]<<32)|a._u32[1], lo=((uint64_t)a._u32[2]<<32)|a._u32[3];
    uint64_t nhi=(hi<<sh)|(lo>>(64-sh)), nlo=(lo<<sh);
    u128 r; r._u32[0]=(uint32_t)(nhi>>32); r._u32[1]=(uint32_t)nhi; r._u32[2]=(uint32_t)(nlo>>32); r._u32[3]=(uint32_t)nlo; return r; }
SPU__AI u128 spu_rotqbi(u128 a, u128 b){ int sh=b._u32[0]&7; if(!sh) return a;
    uint64_t hi=((uint64_t)a._u32[0]<<32)|a._u32[1], lo=((uint64_t)a._u32[2]<<32)|a._u32[3];
    uint64_t nhi=(hi<<sh)|(lo>>(64-sh)), nlo=(lo<<sh)|(hi>>(64-sh));
    u128 r; r._u32[0]=(uint32_t)(nhi>>32); r._u32[1]=(uint32_t)nhi; r._u32[2]=(uint32_t)(nlo>>32); r._u32[3]=(uint32_t)nlo; return r; }
SPU__AI u128 spu_rotqmbii(u128 a, int i7) { int sh=(0-i7)&7; if(!sh) return a;
    uint64_t hi=((uint64_t)a._u32[0]<<32)|a._u32[1], lo=((uint64_t)a._u32[2]<<32)|a._u32[3];
    uint64_t nlo=(lo>>sh)|(hi<<(64-sh)), nhi=(hi>>sh);
    u128 r; r._u32[0]=(uint32_t)(nhi>>32); r._u32[1]=(uint32_t)nhi; r._u32[2]=(uint32_t)(nlo>>32); r._u32[3]=(uint32_t)nlo; return r; }
SPU__AI u128 spu_rotqmbi(u128 a, u128 b) { int sh=(0-(int)b._u32[0])&7; if(!sh) return a;
    uint64_t hi=((uint64_t)a._u32[0]<<32)|a._u32[1], lo=((uint64_t)a._u32[2]<<32)|a._u32[3];
    uint64_t nlo=(lo>>sh)|(hi<<(64-sh)), nhi=(hi>>sh);
    u128 r; r._u32[0]=(uint32_t)(nhi>>32); r._u32[1]=(uint32_t)nhi; r._u32[2]=(uint32_t)(nlo>>32); r._u32[3]=(uint32_t)nlo; return r; }
#endif

/* ---- single-precision float (4 lanes) ----
 * v52 SPU_XFLOAT (approximate extended range, RPCS3's default "approximate xfloat"):
 * SPU single precision has NO Inf/NaN -- exponent 255 is just a bigger normal number
 * (up to ~6.8e38), and frest(0) / overflow produce such values on purpose. On x86 they
 * are Inf/NaN, and 0 * "max" = NaN poisons whole results (inFamous: NaN in SPU-skinned
 * character vertices, missing limb segments). Operands with exponent 255 are clamped to
 * +-FLT_MAX before every float op, so 0 * max = 0 as on the SPU. g_spu_xfloat=0 (env
 * SPU_XFLOAT=0) restores raw x86 semantics. */
extern int g_spu_xfloat;
#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
/* Optional weak reference: standalone helper tests need not define the runtime
 * global, while the real runtime's strong definition resolves normally. */
static int spu__weak_g_spu_xfloat __attribute__((weakref("g_spu_xfloat")));
SPU__AI int spu__xfloat_on(void) {
    const int* p = &spu__weak_g_spu_xfloat;
    return p ? *p : 1;
}
#else
SPU__AI int spu__xfloat_on(void) { return g_spu_xfloat; }
#endif
SPU__AI float spu_xf(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    const uint32_t inf = (uint32_t)0 - (uint32_t)((u & 0x7F800000u) == 0x7F800000u);
    const uint32_t cl = (u & 0x80000000u) | 0x7F7FFFFFu;
    u = (u & ~inf) | (cl & inf);
    float y; memcpy(&y, &u, 4);
    return y;
}
/* v63 (FPS): the single-precision ops as ONE packed SSE op each instead of a 4-lane scalar
 * loop (+ a branchy per-lane xfloat clamp). Bit-identical: same IEEE ops, same MXCSR, the
 * xfloat clamp is the same mask/blend; fma/fms/fnms use vfmadd/vfmsub/vfnmadd (single
 * rounding, exactly fmaf) when the TU has FMA (lifted SPU sources: -mfma), else fmaf. */
#if SPU__NEON
#define SPU__FSIMD 1
SPU__AI float32x4_t spu__fld(u128 a) { return spu__nld_f32(a); }
SPU__AI u128 spu__fst(float32x4_t v) { return spu__nst_f32(v); }
/* Exact per-lane spu_xf for spu_xfv (honours g_spu_xfloat as the scalar helper). */
SPU__AI float32x4_t spu__xfvq(float32x4_t v)
{
    const uint32x4_t i = vreinterpretq_u32_f32(v);
    const uint32x4_t e = vdupq_n_u32(0x7F800000u);
    const uint32x4_t m = vceqq_u32(vandq_u32(i, e), e);
    const uint32x4_t cl = vorrq_u32(vandq_u32(i, vdupq_n_u32(0x80000000u)),
                                    vdupq_n_u32(0x7F7FFFFFu));
    return vreinterpretq_f32_u32(vbslq_u32(m, cl, i));
}
#if defined(SPU_XFLOAT_RUNTIME)
extern uint32_t g_spu_xflim[8];
SPU__AI float32x4_t spu__xfq(float32x4_t v)
{
    uint32x4_t x = vreinterpretq_u32_f32(v);
    x = vminq_u32(x, vld1q_u32(&g_spu_xflim[0]));
    x = vreinterpretq_u32_s32(vminq_s32(vreinterpretq_s32_u32(x),
                                        vreinterpretq_s32_u32(vld1q_u32(&g_spu_xflim[4]))));
    return vreinterpretq_f32_u32(x);
}
#else
/* v171-style compile-time clamp limits (same two integer mins as the SSE4.1 path). */
SPU__AI float32x4_t spu__xfq(float32x4_t v)
{
    uint32x4_t x = vreinterpretq_u32_f32(v);
    x = vminq_u32(x, vdupq_n_u32(0xFF7FFFFFu));
    x = vreinterpretq_u32_s32(vminq_s32(vreinterpretq_s32_u32(x), vdupq_n_s32(0x7F7FFFFF)));
    return vreinterpretq_f32_u32(x);
}
#endif
SPU__AI u128 spu_xfv(u128 a) {
    if (!spu__xfloat_on()) return a;
    return spu__fst(spu__xfvq(spu__fld(a)));
}
SPU__AI u128 spu_fa(u128 a, u128 b) { return spu__fst(vaddq_f32(spu__xfq(spu__fld(a)), spu__xfq(spu__fld(b)))); }
SPU__AI u128 spu_fs(u128 a, u128 b) { return spu__fst(vsubq_f32(spu__xfq(spu__fld(a)), spu__xfq(spu__fld(b)))); }
SPU__AI u128 spu_fm(u128 a, u128 b) { return spu__fst(vmulq_f32(spu__xfq(spu__fld(a)), spu__xfq(spu__fld(b)))); }
#if defined(__ARM_FEATURE_FMA)
SPU__AI u128 spu_fma(u128 a, u128 b, u128 c)  { return spu__fst(vfmaq_f32(spu__xfq(spu__fld(c)), spu__xfq(spu__fld(a)), spu__xfq(spu__fld(b)))); }
SPU__AI u128 spu_fms(u128 a, u128 b, u128 c)  { return spu__fst(vfmaq_f32(vnegq_f32(spu__xfq(spu__fld(c))), spu__xfq(spu__fld(a)), spu__xfq(spu__fld(b)))); }
SPU__AI u128 spu_fnms(u128 a, u128 b, u128 c) { return spu__fst(vfmaq_f32(spu__xfq(spu__fld(c)), vnegq_f32(spu__xfq(spu__fld(a))), spu__xfq(spu__fld(b)))); }
#else
SPU__AI u128 spu_fma(u128 a, u128 b, u128 c)  { u128 r; a=spu__fst(spu__xfq(spu__fld(a))); b=spu__fst(spu__xfq(spu__fld(b))); c=spu__fst(spu__xfq(spu__fld(c))); for(int i=0;i<4;i++) r._f32[i]=fmaf(a._f32[i], b._f32[i], c._f32[i]); return r; }
SPU__AI u128 spu_fms(u128 a, u128 b, u128 c)  { u128 r; a=spu__fst(spu__xfq(spu__fld(a))); b=spu__fst(spu__xfq(spu__fld(b))); c=spu__fst(spu__xfq(spu__fld(c))); for(int i=0;i<4;i++) r._f32[i]=fmaf(a._f32[i], b._f32[i], -c._f32[i]); return r; }
SPU__AI u128 spu_fnms(u128 a, u128 b, u128 c) { u128 r; a=spu__fst(spu__xfq(spu__fld(a))); b=spu__fst(spu__xfq(spu__fld(b))); c=spu__fst(spu__xfq(spu__fld(c))); for(int i=0;i<4;i++) r._f32[i]=fmaf(a._f32[i], -b._f32[i], c._f32[i]); return r; }
#endif
#elif SPU__SSE2
#define SPU__FSIMD 1
SPU__AI __m128 spu__fld(u128 a) { return _mm_castsi128_ps(spu__ld128(a)); }
SPU__AI u128 spu__fst(__m128 v) { return spu__st128(_mm_castps_si128(v)); }
/* Exact per-lane spu_xf for spu_xfv (honours g_spu_xfloat as the scalar helper). */
SPU__AI __m128 spu__xfvq(__m128 v)
{
    const __m128i i = _mm_castps_si128(v);
    const __m128i e = _mm_set1_epi32(0x7F800000);
    const __m128i m = _mm_cmpeq_epi32(_mm_and_si128(i, e), e);
    const __m128i cl = _mm_or_si128(_mm_and_si128(i, _mm_set1_epi32((int)0x80000000u)),
                                    _mm_set1_epi32(0x7F7FFFFF));
    return _mm_castsi128_ps(_mm_or_si128(_mm_and_si128(m, cl), _mm_andnot_si128(m, i)));
}
#if defined(__SSE4_1__)
/* v131 (FPS): the same clamp as two unsigned/signed integer mins against per-run limits instead of a
 * mask/blend behind an `if (g_spu_xfloat)` branch. Every float op in a lifted kernel used to carry that
 * branch (clang does not unswitch the big SPU loops), which also cost spills around each op.
 * Positive bits 0x7F800000..0x7FFFFFFF -> 0x7F7FFFFF (signed min), negative 0xFF800000..0xFFFFFFFF ->
 * 0xFF7FFFFF (unsigned min), everything else unchanged == the blend version bit for bit (exhaustively
 * tested over all 2^32 patterns). g_spu_xflim = {0xFF7FFFFF x4, 0x7F7FFFFF x4}, or all-pass limits
 * {0xFFFFFFFF x4, 0x7FFFFFFF x4} when SPU_XFLOAT=0 (spu_interp.c keeps it in sync with g_spu_xfloat). */
extern uint32_t g_spu_xflim[8];
#if defined(SPU_XFLOAT_RUNTIME)
SPU__AI __m128 spu__xfq(__m128 v)
{
    __m128i x = _mm_castps_si128(v);
    x = _mm_min_epu32(x, _mm_loadu_si128((const __m128i*)&g_spu_xflim[0]));
    x = _mm_min_epi32(x, _mm_loadu_si128((const __m128i*)&g_spu_xflim[4]));
    return _mm_castsi128_ps(x);
}
#else
/* v171 (FPS): compile-time clamp limits. The limits used to be reloaded from the global g_spu_xflim for every
 * operand of every float op (the compiler cannot keep them in registers across the lifted code's LS stores --
 * possible aliasing), only so SPU_XFLOAT=0 could switch the clamp off at run time -- and that mode breaks the
 * game anyway (skinning, audio). Constants let clang keep both limits in registers
 * through the whole SIMD loop. Same instructions, same results. -DSPU_XFLOAT_RUNTIME restores the old form. */
SPU__AI __m128 spu__xfq(__m128 v)
{
    __m128i x = _mm_castps_si128(v);
    x = _mm_min_epu32(x, _mm_set1_epi32(0xFF7FFFFF));
    x = _mm_min_epi32(x, _mm_set1_epi32(0x7F7FFFFF));
    return _mm_castsi128_ps(x);
}
#endif
#else
SPU__AI __m128 spu__xfq(__m128 v) { return spu__xfloat_on() ? spu__xfvq(v) : v; }
#endif
SPU__AI u128 spu_xfv(u128 a) {
    if (!spu__xfloat_on()) return a;
    return spu__fst(spu__xfvq(spu__fld(a)));
}
SPU__AI u128 spu_fa(u128 a, u128 b) { return spu__fst(_mm_add_ps(spu__xfq(spu__fld(a)), spu__xfq(spu__fld(b)))); }
SPU__AI u128 spu_fs(u128 a, u128 b) { return spu__fst(_mm_sub_ps(spu__xfq(spu__fld(a)), spu__xfq(spu__fld(b)))); }
SPU__AI u128 spu_fm(u128 a, u128 b) { return spu__fst(_mm_mul_ps(spu__xfq(spu__fld(a)), spu__xfq(spu__fld(b)))); }
#if defined(__FMA__)
SPU__AI u128 spu_fma(u128 a, u128 b, u128 c)  { return spu__fst(_mm_fmadd_ps (spu__xfq(spu__fld(a)), spu__xfq(spu__fld(b)), spu__xfq(spu__fld(c)))); }
SPU__AI u128 spu_fms(u128 a, u128 b, u128 c)  { return spu__fst(_mm_fmsub_ps (spu__xfq(spu__fld(a)), spu__xfq(spu__fld(b)), spu__xfq(spu__fld(c)))); }
SPU__AI u128 spu_fnms(u128 a, u128 b, u128 c) { return spu__fst(_mm_fnmadd_ps(spu__xfq(spu__fld(a)), spu__xfq(spu__fld(b)), spu__xfq(spu__fld(c)))); }
#else
SPU__AI u128 spu_fma(u128 a, u128 b, u128 c)  { u128 r; a=spu__fst(spu__xfq(spu__fld(a))); b=spu__fst(spu__xfq(spu__fld(b))); c=spu__fst(spu__xfq(spu__fld(c))); for(int i=0;i<4;i++) r._f32[i]=fmaf(a._f32[i], b._f32[i], c._f32[i]); return r; }
SPU__AI u128 spu_fms(u128 a, u128 b, u128 c)  { u128 r; a=spu__fst(spu__xfq(spu__fld(a))); b=spu__fst(spu__xfq(spu__fld(b))); c=spu__fst(spu__xfq(spu__fld(c))); for(int i=0;i<4;i++) r._f32[i]=fmaf(a._f32[i], b._f32[i], -c._f32[i]); return r; }
SPU__AI u128 spu_fnms(u128 a, u128 b, u128 c) { u128 r; a=spu__fst(spu__xfq(spu__fld(a))); b=spu__fst(spu__xfq(spu__fld(b))); c=spu__fst(spu__xfq(spu__fld(c))); for(int i=0;i<4;i++) r._f32[i]=fmaf(a._f32[i], -b._f32[i], c._f32[i]); return r; }
#endif
#else
#define SPU__FSIMD 0
SPU__AI u128 spu_xfv(u128 a) { if (spu__xfloat_on()) for (int i = 0; i < 4; i++) a._f32[i] = spu_xf(a._f32[i]); return a; }
SPU__AI u128 spu_fa(u128 a, u128 b) { u128 r; a=spu_xfv(a); b=spu_xfv(b); for(int i=0;i<4;i++) r._f32[i]=a._f32[i]+b._f32[i]; return r; }
SPU__AI u128 spu_fs(u128 a, u128 b) { u128 r; a=spu_xfv(a); b=spu_xfv(b); for(int i=0;i<4;i++) r._f32[i]=a._f32[i]-b._f32[i]; return r; }
SPU__AI u128 spu_fm(u128 a, u128 b) { u128 r; a=spu_xfv(a); b=spu_xfv(b); for(int i=0;i<4;i++) r._f32[i]=a._f32[i]*b._f32[i]; return r; }
SPU__AI u128 spu_fma(u128 a, u128 b, u128 c)  { u128 r; a=spu_xfv(a); b=spu_xfv(b); c=spu_xfv(c); for(int i=0;i<4;i++) r._f32[i]=fmaf(a._f32[i], b._f32[i], c._f32[i]); return r; }
SPU__AI u128 spu_fms(u128 a, u128 b, u128 c)  { u128 r; a=spu_xfv(a); b=spu_xfv(b); c=spu_xfv(c); for(int i=0;i<4;i++) r._f32[i]=fmaf(a._f32[i], b._f32[i], -c._f32[i]); return r; }
SPU__AI u128 spu_fnms(u128 a, u128 b, u128 c) { u128 r; a=spu_xfv(a); b=spu_xfv(b); c=spu_xfv(c); for(int i=0;i<4;i++) r._f32[i]=fmaf(a._f32[i], -b._f32[i], c._f32[i]); return r; }
#endif

/* v63: exact 2^e for the RI8 scales below (was a libm exp2() call per instruction). */
SPU__AI double spu__p2(int e) { uint64_t u = (uint64_t)(1023 + e) << 52; double d; memcpy(&d, &u, 8); return d; }
#if SPU__NEON || SPU__SSE2
/* Untaken fast-path cases (NaN lanes / unusual RI8): out of line so the
 * inlined conversion helpers stay small and register-light. */
SPU__COLD u128 spu__cflts_ref(u128 a, int i8) {
    u128 r; double f = spu__p2(173 - i8); a = spu_xfv(a);
    for (int i = 0; i < 4; i++) {
        double v = (double)a._f32[i] * f;
        if (v > 2147483647.0) v = 2147483647.0;
        if (v < -2147483648.0) v = -2147483648.0;
        r._s32[i] = (int32_t)v;
    }
    return r;
}
SPU__COLD u128 spu__cfltu_ref(u128 a, int i8) {
    u128 r; double f = spu__p2(173 - i8); a = spu_xfv(a);
    for (int i = 0; i < 4; i++) {
        double v = (double)a._f32[i] * f;
        if (v < 0) v = 0;
        if (v > 4294967295.0) v = 4294967295.0;
        r._u32[i] = (uint32_t)v;
    }
    return r;
}
#endif
/* RI8 scale: float-to-int uses 2^(173-i8), int-to-float 2^(i8-155).
 * The canonical immediates 173 and 155 are identity conversions.
 * Vector fast paths keep the exact double-width scale + truncation of the
 * scalar reference; conversion NaN lanes fall back to the scalar loop because
 * the C cast result there is implementation-defined. */
SPU__AI u128 spu_cflts(u128 a, int i8) {
#if SPU__NEON
    float32x4_t A = spu__nld_f32(a);
    if (spu__xfloat_on()) A = spu__xfvq(A);
    if (__builtin_expect(vminvq_u32(vceqq_f32(A, A)) == 0xFFFFFFFFu, 1)) {
        const float64x2_t sc = vdupq_n_f64(spu__p2(173 - i8));
        const float64x2_t mx = vdupq_n_f64(2147483647.0);
        const float64x2_t mn = vdupq_n_f64(-2147483648.0);
        const float64x2_t d0 = vmaxq_f64(vminq_f64(vmulq_f64(vcvt_f64_f32(vget_low_f32(A)), sc), mx), mn);
        const float64x2_t d1 = vmaxq_f64(vminq_f64(vmulq_f64(vcvt_f64_f32(vget_high_f32(A)), sc), mx), mn);
        return spu__nst_s32(vcombine_s32(vmovn_s64(vcvtq_s64_f64(d0)),
                                         vmovn_s64(vcvtq_s64_f64(d1))));
    }
#elif SPU__FSIMD
    __m128 A = spu__fld(a);
    if (spu__xfloat_on()) A = spu__xfvq(A);
    if (__builtin_expect(_mm_movemask_ps(_mm_cmpunord_ps(A, A)) == 0, 1)) {
        const double sc = spu__p2(173 - i8);
#if defined(__AVX2__)
        __m256d d = _mm256_mul_pd(_mm256_cvtps_pd(A), _mm256_set1_pd(sc));
        d = _mm256_max_pd(_mm256_min_pd(d, _mm256_set1_pd(2147483647.0)),
                          _mm256_set1_pd(-2147483648.0));
        return spu__st128(_mm256_cvttpd_epi32(d));
#else
        const __m128d mx = _mm_set1_pd(2147483647.0), mn = _mm_set1_pd(-2147483648.0);
        __m128d d0 = _mm_mul_pd(_mm_cvtps_pd(A), _mm_set1_pd(sc));
        __m128d d1 = _mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(A, A)), _mm_set1_pd(sc));
        d0 = _mm_max_pd(_mm_min_pd(d0, mx), mn);
        d1 = _mm_max_pd(_mm_min_pd(d1, mx), mn);
        return spu__st128(_mm_unpacklo_epi64(_mm_cvttpd_epi32(d0), _mm_cvttpd_epi32(d1)));
#endif
    }
#endif
#if SPU__NEON || SPU__SSE2
    return spu__cflts_ref(a, i8);
#else
    u128 r; double f=spu__p2(173-i8); a=spu_xfv(a);
    for(int i=0;i<4;i++){ double v=(double)a._f32[i]*f; if(v>2147483647.0)v=2147483647.0; if(v<-2147483648.0)v=-2147483648.0; r._s32[i]=(int32_t)v; } return r;
#endif
}
SPU__AI u128 spu_cfltu(u128 a, int i8) {
#if SPU__NEON
    float32x4_t A = spu__nld_f32(a);
    if (spu__xfloat_on()) A = spu__xfvq(A);
    if (__builtin_expect(vminvq_u32(vceqq_f32(A, A)) == 0xFFFFFFFFu, 1)) {
        const float64x2_t sc = vdupq_n_f64(spu__p2(173 - i8));
        const float64x2_t mx = vdupq_n_f64(4294967295.0);
        const float64x2_t z = vdupq_n_f64(0.0);
        const float64x2_t d0 = vmaxq_f64(vminq_f64(vmulq_f64(vcvt_f64_f32(vget_low_f32(A)), sc), mx), z);
        const float64x2_t d1 = vmaxq_f64(vminq_f64(vmulq_f64(vcvt_f64_f32(vget_high_f32(A)), sc), mx), z);
        return spu__nst_u32(vcombine_u32(vmovn_u64(vcvtq_u64_f64(d0)),
                                         vmovn_u64(vcvtq_u64_f64(d1))));
    }
#elif SPU__FSIMD
    __m128 A = spu__fld(a);
    if (spu__xfloat_on()) A = spu__xfvq(A);
    if (__builtin_expect(_mm_movemask_ps(_mm_cmpunord_ps(A, A)) == 0, 1)) {
        const double sc = spu__p2(173 - i8);
#if defined(__AVX2__)
        __m256d d = _mm256_mul_pd(_mm256_cvtps_pd(A), _mm256_set1_pd(sc));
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
        __m128d d0 = _mm_mul_pd(_mm_cvtps_pd(A), _mm_set1_pd(sc));
        __m128d d1 = _mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(A, A)), _mm_set1_pd(sc));
        d0 = _mm_max_pd(_mm_min_pd(d0, mx), z);
        d1 = _mm_max_pd(_mm_min_pd(d1, mx), z);
        const __m128d h0 = _mm_cmpge_pd(d0, p231), h1 = _mm_cmpge_pd(d1, p231);
        __m128i r0 = _mm_cvttpd_epi32(_mm_sub_pd(d0, _mm_and_pd(h0, p231)));
        __m128i r1 = _mm_cvttpd_epi32(_mm_sub_pd(d1, _mm_and_pd(h1, p231)));
        /* Pack each double-lane all-ones mask's sign bit straight into the
         * two low dword sign positions (no cvtpd/and/slli round-trip). */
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
#endif
#if SPU__NEON || SPU__SSE2
    return spu__cfltu_ref(a, i8);
#else
    u128 r; double f=spu__p2(173-i8); a=spu_xfv(a);
    for(int i=0;i<4;i++){ double v=(double)a._f32[i]*f; if(v<0)v=0; if(v>4294967295.0)v=4294967295.0; r._u32[i]=(uint32_t)v; } return r;
#endif
}
SPU__AI u128 spu_csflt(u128 a, int i8) {
#if SPU__NEON
    const int32x4_t A = spu__nld_s32(a);
    const float64x2_t sc = vdupq_n_f64(spu__p2(i8 - 155));
    const float64x2_t d0 = vmulq_f64(vcvtq_f64_s64(vmovl_s32(vget_low_s32(A))), sc);
    const float64x2_t d1 = vmulq_f64(vcvtq_f64_s64(vmovl_s32(vget_high_s32(A))), sc);
    return spu__nst_f32(vcombine_f32(vcvt_f32_f64(d0), vcvt_f32_f64(d1)));
#elif SPU__FSIMD
#if defined(__AVX2__)
    const __m256d d = _mm256_mul_pd(_mm256_cvtepi32_pd(spu__ld128(a)), _mm256_set1_pd(spu__p2(i8 - 155)));
    return spu__fst(_mm256_cvtpd_ps(d));
#else
    const __m128i A = spu__ld128(a);
    const __m128d sc = _mm_set1_pd(spu__p2(i8 - 155));
    const __m128 lo = _mm_cvtpd_ps(_mm_mul_pd(_mm_cvtepi32_pd(A), sc));
    const __m128 hi = _mm_cvtpd_ps(_mm_mul_pd(_mm_cvtepi32_pd(_mm_shuffle_epi32(A, _MM_SHUFFLE(1,0,3,2))), sc));
    return spu__fst(_mm_movelh_ps(lo, hi));
#endif
#else
    u128 r; double f=spu__p2(i8-155);
    for(int i=0;i<4;i++) r._f32[i]=(float)((double)a._s32[i]*f);
    return r;
#endif
}
SPU__AI u128 spu_cuflt(u128 a, int i8) {
#if SPU__NEON
    const uint32x4_t A = spu__nld_u32(a);
    const float64x2_t sc = vdupq_n_f64(spu__p2(i8 - 155));
    const float64x2_t d0 = vmulq_f64(vcvtq_f64_u64(vmovl_u32(vget_low_u32(A))), sc);
    const float64x2_t d1 = vmulq_f64(vcvtq_f64_u64(vmovl_u32(vget_high_u32(A))), sc);
    return spu__nst_f32(vcombine_f32(vcvt_f32_f64(d0), vcvt_f32_f64(d1)));
#elif SPU__FSIMD
    const __m128i A = spu__ld128(a);
#if defined(__AVX2__)
    __m256d d = _mm256_cvtepi32_pd(A);
    d = _mm256_add_pd(d, _mm256_and_pd(_mm256_cmp_pd(d, _mm256_setzero_pd(), _CMP_LT_OQ),
                                        _mm256_set1_pd(4294967296.0)));
    return spu__fst(_mm256_cvtpd_ps(_mm256_mul_pd(d, _mm256_set1_pd(spu__p2(i8 - 155)))));
#else
    const __m128d z = _mm_setzero_pd(), two32 = _mm_set1_pd(4294967296.0);
    const __m128d sc = _mm_set1_pd(spu__p2(i8 - 155));
    __m128d d0 = _mm_cvtepi32_pd(A);
    __m128d d1 = _mm_cvtepi32_pd(_mm_shuffle_epi32(A, _MM_SHUFFLE(1,0,3,2)));
    d0 = _mm_add_pd(d0, _mm_and_pd(_mm_cmplt_pd(d0, z), two32));
    d1 = _mm_add_pd(d1, _mm_and_pd(_mm_cmplt_pd(d1, z), two32));
    return spu__fst(_mm_movelh_ps(_mm_cvtpd_ps(_mm_mul_pd(d0, sc)), _mm_cvtpd_ps(_mm_mul_pd(d1, sc))));
#endif
#else
    u128 r; double f=spu__p2(i8-155);
    for(int i=0;i<4;i++) r._f32[i]=(float)((double)a._u32[i]*f);
    return r;
#endif
}
SPU__AI u128 spu_fceq(u128 a, u128 b) {
#if SPU__NEON
    float32x4_t A = spu__fld(a), B = spu__fld(b);
    if (spu__xfloat_on()) { A = spu__xfvq(A); B = spu__xfvq(B); }
    return spu__nst_u32(vceqq_f32(A, B));
#elif SPU__FSIMD
    __m128 A = spu__fld(a), B = spu__fld(b);
    if (spu__xfloat_on()) { A = spu__xfvq(A); B = spu__xfvq(B); }
    return spu__fst(_mm_cmpeq_ps(A, B));
#else
    u128 r; a=spu_xfv(a); b=spu_xfv(b); for(int i=0;i<4;i++) r._u32[i]=(a._f32[i]==b._f32[i])?0xFFFFFFFFu:0; return r;
#endif
}
SPU__AI u128 spu_fcgt(u128 a, u128 b) {
#if SPU__NEON
    float32x4_t A = spu__fld(a), B = spu__fld(b);
    if (spu__xfloat_on()) { A = spu__xfvq(A); B = spu__xfvq(B); }
    return spu__nst_u32(vcgtq_f32(A, B));
#elif SPU__FSIMD
    __m128 A = spu__fld(a), B = spu__fld(b);
    if (spu__xfloat_on()) { A = spu__xfvq(A); B = spu__xfvq(B); }
    return spu__fst(_mm_cmpgt_ps(A, B));
#else
    u128 r; a=spu_xfv(a); b=spu_xfv(b); for(int i=0;i<4;i++) r._u32[i]=(a._f32[i]>b._f32[i])?0xFFFFFFFFu:0; return r;
#endif
}

/* ---- SPU double-precision (2 doubles/reg; dword i = words 2i(high),2i+1(low)).
 * Reassemble via _u32 -- our u128 is host-LE, so a naive _f64[i] would SWAP the
 * two words. Semantics from RPCS3 SPUInterpreter (DFASM / DFMA / FESD / FRDS). ---- */
/* SPU DP is IEEE round-to-nearest with denormals; SPU SP runs with MXCSR =
 * truncate + FTZ/DAZ (SPU_FLOAT_MODE). Switch per DP op HERE so lifted code and
 * the interpreter agree (2026-10-04: lifted WWS jobs call these directly). */
#if SPU__SSE2
#define SPU__DP_BEGIN { unsigned _spu_dpc = _mm_getcsr(); _mm_setcsr(_spu_dpc & ~0xE040u);
#define SPU__DP_END   _mm_setcsr(_spu_dpc); }
#else
#define SPU__DP_BEGIN {
#define SPU__DP_END   }
#endif
SPU__AI double spu__dget(u128 r, int i) {
    uint64_t u = ((uint64_t)r._u32[i*2] << 32) | r._u32[i*2+1];
    double d; memcpy(&d, &u, sizeof d); return d;
}
SPU__AI void spu__dset(u128* r, int i, double d) {
    uint64_t u; memcpy(&u, &d, sizeof u);
    r->_u32[i*2] = (uint32_t)(u >> 32); r->_u32[i*2+1] = (uint32_t)u;
}
#if SPU__NEON
SPU__AI float64x2_t spu__dld(u128 a) { return vreinterpretq_f64_u32(vrev64q_u32(spu__nld_u32(a))); }
SPU__AI u128 spu__dst(float64x2_t d) { return spu__nst_u32(vrev64q_u32(vreinterpretq_u32_f64(d))); }
#elif SPU__SSE2
SPU__AI __m128d spu__dld(u128 a) {
    const __m128i x = spu__ld128(a);
    return _mm_castsi128_pd(_mm_shuffle_epi32(x, _MM_SHUFFLE(2, 3, 0, 1)));
}
SPU__AI u128 spu__dst(__m128d d) {
    const __m128i x = _mm_castpd_si128(d);
    return spu__st128(_mm_shuffle_epi32(x, _MM_SHUFFLE(2, 3, 0, 1)));
}
#endif
/* Double arithmetic keeps the exact scalar expression/rounding sequence (mixed
 * NaN payloads and double-FMA contraction follow the original reference);
 * the add/sub/mul forms are lane-identical packed ops on the DP rounding mode. */
SPU__AI u128 spu_dfa(u128 a, u128 b) {
#if SPU__NEON
    return spu__dst(vaddq_f64(spu__dld(a), spu__dld(b)));
#elif SPU__SSE2
    u128 r; SPU__DP_BEGIN r = spu__dst(_mm_add_pd(spu__dld(a), spu__dld(b))); SPU__DP_END return r;
#else
    u128 r; SPU__DP_BEGIN for(int i=0;i<2;i++) spu__dset(&r,i, spu__dget(a,i)+spu__dget(b,i)); SPU__DP_END return r;
#endif
}
SPU__AI u128 spu_dfs(u128 a, u128 b) {
#if SPU__NEON
    return spu__dst(vsubq_f64(spu__dld(a), spu__dld(b)));
#elif SPU__SSE2
    u128 r; SPU__DP_BEGIN r = spu__dst(_mm_sub_pd(spu__dld(a), spu__dld(b))); SPU__DP_END return r;
#else
    u128 r; SPU__DP_BEGIN for(int i=0;i<2;i++) spu__dset(&r,i, spu__dget(a,i)-spu__dget(b,i)); SPU__DP_END return r;
#endif
}
SPU__AI u128 spu_dfm(u128 a, u128 b) {
#if SPU__NEON
    return spu__dst(vmulq_f64(spu__dld(a), spu__dld(b)));
#elif SPU__SSE2
    u128 r; SPU__DP_BEGIN r = spu__dst(_mm_mul_pd(spu__dld(a), spu__dld(b))); SPU__DP_END return r;
#else
    u128 r; SPU__DP_BEGIN for(int i=0;i<2;i++) spu__dset(&r,i, spu__dget(a,i)*spu__dget(b,i)); SPU__DP_END return r;
#endif
}
/* double FMA family: c = rt (accumulator, 3-register). Kept scalar so mixed
 * NaN payloads and double-FMA contraction match the original reference. */
SPU__AI u128 spu_dfma(u128 a, u128 b, u128 t) { u128 r; SPU__DP_BEGIN for(int i=0;i<2;i++) spu__dset(&r,i, spu__dget(a,i)*spu__dget(b,i)+spu__dget(t,i)); SPU__DP_END return r; }
SPU__AI u128 spu_dfms(u128 a, u128 b, u128 t) { u128 r; SPU__DP_BEGIN for(int i=0;i<2;i++) spu__dset(&r,i, spu__dget(a,i)*spu__dget(b,i)-spu__dget(t,i)); SPU__DP_END return r; }
SPU__AI u128 spu_dfnms(u128 a, u128 b, u128 t) { u128 r; SPU__DP_BEGIN for(int i=0;i<2;i++) spu__dset(&r,i, spu__dget(t,i)-spu__dget(a,i)*spu__dget(b,i)); SPU__DP_END return r; }
SPU__AI u128 spu_dfnma(u128 a, u128 b, u128 t) { u128 r; SPU__DP_BEGIN for(int i=0;i<2;i++) spu__dset(&r,i, -(spu__dget(a,i)*spu__dget(b,i)+spu__dget(t,i))); SPU__DP_END return r; }
/* double compares -> per-lane 64-bit mask (RPCS3 stubs these; sane impl here). */
#if SPU__NEON
SPU__AI u128 spu_dfceq(u128 a, u128 b)  { return spu__dst(vreinterpretq_f64_u64(vceqq_f64(spu__dld(a), spu__dld(b)))); }
SPU__AI u128 spu_dfcmeq(u128 a, u128 b) {
    const uint64x2_t am = vdupq_n_u64(0x7FFFFFFFFFFFFFFFull);
    const float64x2_t x = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(spu__dld(a)), am));
    const float64x2_t y = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(spu__dld(b)), am));
    return spu__dst(vreinterpretq_f64_u64(vceqq_f64(x, y)));
}
SPU__AI u128 spu_dfcgt(u128 a, u128 b)  { return spu__dst(vreinterpretq_f64_u64(vcgtq_f64(spu__dld(a), spu__dld(b)))); }
SPU__AI u128 spu_dfcmgt(u128 a, u128 b) {
    const uint64x2_t am = vdupq_n_u64(0x7FFFFFFFFFFFFFFFull);
    const float64x2_t x = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(spu__dld(a)), am));
    const float64x2_t y = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(spu__dld(b)), am));
    return spu__dst(vreinterpretq_f64_u64(vcgtq_f64(x, y)));
}
/* Singles occupy preferred words 0 and 2 when converting doubleword lanes. */
SPU__AI u128 spu_fesd(u128 a) {
    const uint32x4_t A = spu__nld_u32(a);
    const float32x2_t f = vreinterpret_f32_u32(vget_low_u32(vuzp1q_u32(A, A)));
    return spu__dst(vcvt_f64_f32(f));
}
SPU__AI u128 spu_frds(u128 a) {
    const uint32x2_t b = vreinterpret_u32_f32(vcvt_f32_f64(spu__dld(a)));
    const uint32x2_t z = vdup_n_u32(0);
    return spu__nst_u32(vcombine_u32(vzip1_u32(b, z), vzip2_u32(b, z)));
}
#elif SPU__SSE2
SPU__AI u128 spu_dfceq(u128 a, u128 b)  { return spu__dst(_mm_cmpeq_pd(spu__dld(a), spu__dld(b))); }
SPU__AI u128 spu_dfcmeq(u128 a, u128 b) {
    const __m128d am = _mm_castsi128_pd(_mm_set_epi32(0x7FFFFFFF, -1, 0x7FFFFFFF, -1));
    return spu__dst(_mm_cmpeq_pd(_mm_and_pd(spu__dld(a), am), _mm_and_pd(spu__dld(b), am)));
}
SPU__AI u128 spu_dfcgt(u128 a, u128 b)  { return spu__dst(_mm_cmpgt_pd(spu__dld(a), spu__dld(b))); }
SPU__AI u128 spu_dfcmgt(u128 a, u128 b) {
    const __m128d am = _mm_castsi128_pd(_mm_set_epi32(0x7FFFFFFF, -1, 0x7FFFFFFF, -1));
    return spu__dst(_mm_cmpgt_pd(_mm_and_pd(spu__dld(a), am), _mm_and_pd(spu__dld(b), am)));
}
/* Singles occupy preferred words 0 and 2 when converting doubleword lanes. */
SPU__AI u128 spu_fesd(u128 a) {
    const __m128i A = spu__ld128(a);
    const __m128 f = _mm_castsi128_ps(_mm_shuffle_epi32(A, _MM_SHUFFLE(3, 1, 2, 0)));
    return spu__dst(_mm_cvtps_pd(f));
}
SPU__AI u128 spu_frds(u128 a) {
    const __m128 f = _mm_cvtpd_ps(spu__dld(a));
    return spu__st128(_mm_castps_si128(_mm_unpacklo_ps(f, _mm_setzero_ps())));
}
#else
SPU__AI u128 spu_dfceq(u128 a, u128 b)  { u128 r; for(int i=0;i<2;i++){ uint64_t m=(spu__dget(a,i)==spu__dget(b,i))?~0ull:0ull; r._u32[i*2]=(uint32_t)(m>>32); r._u32[i*2+1]=(uint32_t)m; } return r; }
SPU__AI u128 spu_dfcmeq(u128 a, u128 b) { u128 r; for(int i=0;i<2;i++){ double x=spu__dget(a,i),y=spu__dget(b,i); if(x<0)x=-x; if(y<0)y=-y; uint64_t m=(x==y)?~0ull:0ull; r._u32[i*2]=(uint32_t)(m>>32); r._u32[i*2+1]=(uint32_t)m; } return r; }
SPU__AI u128 spu_dfcgt(u128 a, u128 b)  { u128 r; for(int i=0;i<2;i++){ uint64_t m=(spu__dget(a,i)>spu__dget(b,i))?~0ull:0ull; r._u32[i*2]=(uint32_t)(m>>32); r._u32[i*2+1]=(uint32_t)m; } return r; }
SPU__AI u128 spu_dfcmgt(u128 a, u128 b) { u128 r; for(int i=0;i<2;i++){ double x=spu__dget(a,i),y=spu__dget(b,i); if(x<0)x=-x; if(y<0)y=-y; uint64_t m=(x>y)?~0ull:0ull; r._u32[i*2]=(uint32_t)(m>>32); r._u32[i*2+1]=(uint32_t)m; } return r; }
/* Singles occupy preferred words 0 and 2 when converting doubleword lanes. */
SPU__AI u128 spu_fesd(u128 a) { u128 r; memset(&r,0,sizeof r); for(int i=0;i<2;i++) spu__dset(&r,i,(double)a._f32[i*2]); return r; }
SPU__AI u128 spu_frds(u128 a) { u128 r; memset(&r,0,sizeof r); for(int i=0;i<2;i++) r._f32[i*2]=(float)spu__dget(a,i); return r; }
#endif
/* mpyhhu: high-16 x high-16 of each word, unsigned, full 32-bit product. */
#if SPU__NEON
SPU__AI u128 spu_mpyhhu(u128 a, u128 b) {
    return spu__nst_u32(spu__nmul_odd_u16(spu__nld_u16(a), spu__nld_u16(b)));
}
#elif defined(__SSE4_1__)
SPU__AI u128 spu_mpyhhu(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    return spu__st128(_mm_mullo_epi32(_mm_srli_epi32(A, 16), _mm_srli_epi32(B, 16)));
}
#elif SPU__SSE2
SPU__AI u128 spu_mpyhhu(u128 a, u128 b) {
    return spu__st128(spu__mulu16hi(spu__ld128(a), spu__ld128(b)));
}
#else
SPU__AI u128 spu_mpyhhu(u128 a, u128 b){ u128 r; for(int i=0;i<4;i++) r._u32[i]=(uint32_t)a._u16[2*i+1]*(uint32_t)b._u16[2*i+1]; return r; }
#endif
/* cgx: extended carry-generate, carry-in = low bit of old rt (RPCS3 CGX). */
#if SPU__NEON
SPU__AI u128 spu_cgx(u128 a, u128 b, u128 t) {
    const uint32x4_t A = spu__nld_u32(a), B = spu__nld_u32(b), T = spu__nld_u32(t);
    const uint32x4_t one = vdupq_n_u32(1);
    const uint32x4_t s1 = vaddq_u32(A, B);
    const uint32x4_t c1 = spu__ncarry1(A, s1);
    const uint32x4_t s2 = vaddq_u32(s1, vandq_u32(T, one));
    const uint32x4_t c2 = spu__ncarry1(s1, s2);
    return spu__nst_u32(vorrq_u32(c1, c2));
}
#elif SPU__SSE2
SPU__AI __m128i spu__carry1(__m128i x, __m128i s) {
#if defined(__SSE4_1__)
    return _mm_add_epi32(_mm_cmpeq_epi32(_mm_min_epu32(s, x), x), _mm_set1_epi32(1));
#else
    const __m128i sg = _mm_set1_epi32((int)0x80000000u);
    return _mm_and_si128(_mm_cmpgt_epi32(_mm_xor_si128(x, sg), _mm_xor_si128(s, sg)),
                         _mm_set1_epi32(1));
#endif
}
SPU__AI u128 spu_cgx(u128 a, u128 b, u128 t) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b), T = spu__ld128(t);
    const __m128i one = _mm_set1_epi32(1);
    const __m128i s1 = _mm_add_epi32(A, B);
    const __m128i c1 = spu__carry1(A, s1);
    const __m128i s2 = _mm_add_epi32(s1, _mm_and_si128(T, one));
    const __m128i c2 = spu__carry1(s1, s2);
    return spu__st128(_mm_or_si128(c1, c2));
}
#else
SPU__AI u128 spu_cgx(u128 a, u128 b, u128 t){ u128 r; for(int i=0;i<4;i++) r._u32[i]=(uint32_t)(((uint64_t)(t._u32[i]&1u)+a._u32[i]+b._u32[i])>>32); return r; }
#endif

/* ---- remaining SPU ISA ops (RPCS3 SPUInterpreter: EQV/ABSDB/AVGB/MPYHHA/
 * MPYHHAU/DFCGT/DFCMGT/XORBI/DFTSV). Completes the lifter's opcode coverage. ---- */
#if SPU__NEON
SPU__AI u128 spu_eqv(u128 a, u128 b) {
    return spu__nst_u32(vmvnq_u32(veorq_u32(spu__nld_u32(a), spu__nld_u32(b))));
}
SPU__AI u128 spu_xorbi(u128 a, int32_t imm) {
    return spu__nst_u8(veorq_u8(spu__nvld(a), vdupq_n_u8((uint8_t)imm)));
}
SPU__AI u128 spu_absdb(u128 a, u128 b) {
    return spu__nst_u8(vabdq_u8(spu__nvld(a), spu__nvld(b)));
}
SPU__AI u128 spu_avgb(u128 a, u128 b) {
    return spu__nst_u8(vrhaddq_u8(spu__nvld(a), spu__nvld(b)));
}
/* mpyhha/mpyhhau: high-16 x high-16, ACCUMULATE into rt (3-register). */
SPU__AI u128 spu_mpyhha(u128 a, u128 b, u128 t) {
    const int32x4_t p = spu__nmul_odd_s16(spu__nld_s16(a), spu__nld_s16(b));
    return spu__nst_s32(vaddq_s32(p, spu__nld_s32(t)));
}
SPU__AI u128 spu_mpyhhau(u128 a, u128 b, u128 t) {
    const uint32x4_t p = spu__nmul_odd_u16(spu__nld_u16(a), spu__nld_u16(b));
    return spu__nst_u32(vaddq_u32(p, spu__nld_u32(t)));
}
#elif SPU__SSE2
SPU__AI u128 spu_eqv(u128 a, u128 b) {
    return spu__st128(_mm_xor_si128(_mm_xor_si128(spu__ld128(a), spu__ld128(b)), _mm_set1_epi32(-1)));
}
SPU__AI u128 spu_xorbi(u128 a, int32_t imm) {
    return spu__st128(_mm_xor_si128(spu__ld128(a), _mm_set1_epi8((char)(uint8_t)imm)));
}
SPU__AI u128 spu_absdb(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    return spu__st128(_mm_or_si128(_mm_subs_epu8(A, B), _mm_subs_epu8(B, A)));
}
SPU__AI u128 spu_avgb(u128 a, u128 b) {
    return spu__st128(_mm_avg_epu8(spu__ld128(a), spu__ld128(b)));
}
/* mpyhha/mpyhhau: high-16 x high-16, ACCUMULATE into rt (3-register). */
SPU__AI u128 spu_mpyhha(u128 a, u128 b, u128 t) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b), T = spu__ld128(t);
    return spu__st128(_mm_add_epi32(T, _mm_madd_epi16(_mm_and_si128(A, _mm_set1_epi32((int)0xFFFF0000u)), B)));
}
#if defined(__SSE4_1__)
SPU__AI u128 spu_mpyhhau(u128 a, u128 b, u128 t) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b), T = spu__ld128(t);
    return spu__st128(_mm_add_epi32(T, _mm_mullo_epi32(_mm_srli_epi32(A, 16), _mm_srli_epi32(B, 16))));
}
#else
SPU__AI u128 spu_mpyhhau(u128 a, u128 b, u128 t) {
    return spu__st128(_mm_add_epi32(spu__ld128(t),
                                    spu__mulu16hi(spu__ld128(a), spu__ld128(b))));
}
#endif
#else
SPU__AI u128 spu_eqv(u128 a, u128 b)   { u128 r; for(int i=0;i<4;i++) r._u32[i]=~(a._u32[i]^b._u32[i]); return r; }
SPU__AI u128 spu_xorbi(u128 a, int32_t imm){ u128 r; for(int i=0;i<16;i++) r._u8[i]=(uint8_t)(a._u8[i]^(uint8_t)imm); return r; }
SPU__AI u128 spu_absdb(u128 a, u128 b)  { u128 r; for(int i=0;i<16;i++){ uint8_t x=a._u8[i],y=b._u8[i]; r._u8[i]=(uint8_t)(x>y?x-y:y-x); } return r; }
SPU__AI u128 spu_avgb(u128 a, u128 b)   { u128 r; for(int i=0;i<16;i++) r._u8[i]=(uint8_t)(((uint32_t)a._u8[i]+(uint32_t)b._u8[i]+1u)>>1); return r; }
SPU__AI u128 spu_mpyhha(u128 a, u128 b, u128 t)  { u128 r; for(int i=0;i<4;i++) r._s32[i]=t._s32[i]+(int32_t)a._s16[2*i+1]*(int32_t)b._s16[2*i+1]; return r; }
SPU__AI u128 spu_mpyhhau(u128 a, u128 b, u128 t) { u128 r; for(int i=0;i<4;i++) r._u32[i]=t._u32[i]+(uint32_t)a._u16[2*i+1]*(uint32_t)b._u16[2*i+1]; return r; }
#endif
/* dftsv: double test special value -- RPCS3 stubs (fatal); 0 = no special.
 * Both words of each doubleword receive the same all-ones/all-zeros result;
 * the four exponent/fraction classes are mutually exclusive so they can be
 * ORed in parallel across the two lanes. */
#if SPU__NEON
SPU__AI uint32x4_t spu__dftsv_neon(uint32x4_t A, int32_t imm) {
    /* Duplicate each doubleword's high/low word across its 32-bit lane pair. */
    const uint32x4_t hi = vtrn1q_u32(A, A);   /* [hi0,hi0,hi1,hi1] */
    const uint32x4_t lo = vtrn2q_u32(A, A);   /* [lo0,lo0,lo1,lo1] */
    const uint32x4_t zero = vdupq_n_u32(0);
    const uint32x4_t e = vandq_u32(vshrq_n_u32(hi, 20), vdupq_n_u32(0x7FF));
    const uint32x4_t frac = vorrq_u32(vandq_u32(hi, vdupq_n_u32(0xFFFFF)), lo);
    const uint32x4_t frac_ne = vmvnq_u32(vceqq_u32(frac, zero));
    const uint32x4_t e_max = vceqq_u32(e, vdupq_n_u32(0x7FF));
    const uint32x4_t e_zero = vceqq_u32(e, zero);
    const uint32x4_t neg = vcltq_s32(vreinterpretq_s32_u32(hi), vdupq_n_s32(0));
    const uint32x4_t b_nan  = vandq_u32(e_max, frac_ne);
    const uint32x4_t b_inf  = vbicq_u32(e_max, frac_ne);
    const uint32x4_t b_den  = vandq_u32(e_zero, frac_ne);
    const uint32x4_t b_zero = vbicq_u32(e_zero, frac_ne);
    uint32x4_t hit = vandq_u32(b_nan, vdupq_n_u32((uint32_t)imm & 0x40u));
    hit = vorrq_u32(hit, vandq_u32(b_inf,
        vbslq_u32(neg, vdupq_n_u32((uint32_t)imm & 0x10u), vdupq_n_u32((uint32_t)imm & 0x20u))));
    hit = vorrq_u32(hit, vandq_u32(b_zero,
        vbslq_u32(neg, vdupq_n_u32((uint32_t)imm & 0x04u), vdupq_n_u32((uint32_t)imm & 0x08u))));
    hit = vorrq_u32(hit, vandq_u32(b_den,
        vbslq_u32(neg, vdupq_n_u32((uint32_t)imm & 0x01u), vdupq_n_u32((uint32_t)imm & 0x02u))));
    return vmvnq_u32(vceqq_u32(hit, zero));
}
#elif SPU__SSE2
SPU__AI __m128i spu__dftsv_sse(__m128i A, int32_t imm) {
    const __m128i hi = _mm_shuffle_epi32(A, _MM_SHUFFLE(2, 2, 0, 0));
    const __m128i lo = _mm_shuffle_epi32(A, _MM_SHUFFLE(3, 3, 1, 1));
    const __m128i zero = _mm_setzero_si128();
    const __m128i ones = _mm_set1_epi32(-1);
    const __m128i e = _mm_and_si128(_mm_srli_epi32(hi, 20), _mm_set1_epi32(0x7FF));
    const __m128i frac = _mm_or_si128(_mm_and_si128(hi, _mm_set1_epi32(0xFFFFF)), lo);
    const __m128i frac_ne = _mm_xor_si128(_mm_cmpeq_epi32(frac, zero), ones);
    const __m128i e_max = _mm_cmpeq_epi32(e, _mm_set1_epi32(0x7FF));
    const __m128i e_zero = _mm_cmpeq_epi32(e, zero);
    const __m128i neg = _mm_srai_epi32(hi, 31);
    const __m128i b_nan  = _mm_and_si128(e_max, frac_ne);
    const __m128i b_inf  = _mm_andnot_si128(frac_ne, e_max);
    const __m128i b_den  = _mm_and_si128(e_zero, frac_ne);
    const __m128i b_zero = _mm_andnot_si128(frac_ne, e_zero);
    const __m128i nan_sel = _mm_set1_epi32(imm & 0x40);
    const __m128i inf_sel = _mm_or_si128(_mm_and_si128(neg, _mm_set1_epi32(imm & 0x10)),
                                         _mm_andnot_si128(neg, _mm_set1_epi32(imm & 0x20)));
    const __m128i zero_sel = _mm_or_si128(_mm_and_si128(neg, _mm_set1_epi32(imm & 0x04)),
                                          _mm_andnot_si128(neg, _mm_set1_epi32(imm & 0x08)));
    const __m128i den_sel = _mm_or_si128(_mm_and_si128(neg, _mm_set1_epi32(imm & 0x01)),
                                         _mm_andnot_si128(neg, _mm_set1_epi32(imm & 0x02)));
    const __m128i hit = _mm_or_si128(
        _mm_or_si128(_mm_and_si128(b_nan, nan_sel), _mm_and_si128(b_inf, inf_sel)),
        _mm_or_si128(_mm_and_si128(b_zero, zero_sel), _mm_and_si128(b_den, den_sel)));
    return _mm_xor_si128(_mm_cmpeq_epi32(hit, zero), ones);
}
#endif
SPU__AI u128 spu_dftsv(u128 a, int32_t imm) {
#if SPU__NEON
    return spu__nst_u32(spu__dftsv_neon(spu__nld_u32(a), imm));
#elif SPU__SSE2
    return spu__st128(spu__dftsv_sse(spu__ld128(a), imm));
#else
    u128 r;
    for (int i = 0; i < 2; i++) {
        const uint64_t v = ((uint64_t)a._u32[i*2] << 32) | a._u32[i*2 + 1];
        const int neg = (int)(v >> 63);
        const uint64_t e = (v >> 52) & 0x7FFu;
        const uint64_t f = v & 0xFFFFFFFFFFFFFull;
        int hit = 0;
        if (e == 0x7FF && f)      hit = (imm & 0x40) != 0;
        else if (e == 0x7FF)      hit = (imm & (neg ? 0x10 : 0x20)) != 0;
        else if (e == 0 && !f)    hit = (imm & (neg ? 0x04 : 0x08)) != 0;
        else if (e == 0)          hit = (imm & (neg ? 0x01 : 0x02)) != 0;
        const uint32_t m = hit ? ~0u : 0u;
        r._u32[i*2] = m; r._u32[i*2 + 1] = m;
    }
    return r;
#endif
}

/* ---- Phase 2: register-variable shifts/rotates ---- */
/* Branchless scalar shift/rotate lane primitives (no shift-by-width UB). */
SPU__AI uint32_t spu__shl32(uint32_t v, uint32_t sh) {
    sh &= 0x3F;
    const uint32_t mask = (sh >> 5) - 1u;
    return (v << (sh & 31)) & mask;
}
SPU__AI uint32_t spu__shr32(uint32_t v, uint32_t sh) {
    sh &= 0x3F;
    const uint32_t mask = (sh >> 5) - 1u;
    return (v >> (sh & 31)) & mask;
}
SPU__AI uint32_t spu__sra32(uint32_t v, uint32_t sh) {
    sh &= 0x3F;
    const uint32_t r = (uint32_t)((int32_t)v >> (sh & 31));
    const uint32_t mask = 0u - (sh >> 5);
    const uint32_t sign = (uint32_t)((int32_t)v >> 31);
    return (r & ~mask) | (sign & mask);
}
SPU__AI uint32_t spu__rot32(uint32_t v, uint32_t sh) {
    sh &= 31;
    return (v << sh) | (v >> ((32 - sh) & 31));
}
SPU__AI uint16_t spu__shl16(uint16_t v, uint32_t sh) {
    sh &= 0x1F;
    const uint16_t mask = (uint16_t)((sh >> 4) - 1u);
    return (uint16_t)((uint16_t)(v << (sh & 15)) & mask);
}
SPU__AI uint16_t spu__rot16(uint16_t v, uint32_t sh) {
    sh &= 15;
    return (uint16_t)((v << sh) | (v >> ((16 - sh) & 15)));
}
SPU__AI uint16_t spu__sra16(uint16_t v, uint32_t sh) {
    sh &= 0x1F;
    const uint16_t r = (uint16_t)((int16_t)v >> (sh & 15));
    const uint16_t mask = (uint16_t)(0u - (sh >> 4));
    const uint16_t sign = (uint16_t)((int16_t)v >> 15);
    return (uint16_t)((r & ~mask) | (sign & mask));
}
#if SPU__SIMD
/* Exact per-halfword 2^idx (0 when idx >= 16 or negative in low byte). */
SPU__AI __m128i spu__pow2_h16(__m128i idx) {
    const __m128i lut = _mm_setr_epi8(1,2,4,8,16,32,64,(char)128, 0,0,0,0,0,0,0,0);
    const __m128i sh = _mm_or_si128(idx, _mm_cmpgt_epi8(idx, _mm_set1_epi8(15)));
    const __m128i lo = _mm_and_si128(_mm_shuffle_epi8(lut, sh), _mm_set1_epi16(0x00FF));
    const __m128i hi = _mm_slli_epi16(_mm_shuffle_epi8(lut, _mm_xor_si128(sh, _mm_set1_epi8(8))), 8);
    return _mm_or_si128(lo, hi);
}
#if defined(__SSE4_1__)
SPU__AI __m128i spu__vsel(__m128i a, __m128i b, __m128i m) { return _mm_blendv_epi8(a, b, m); }
#else
SPU__AI __m128i spu__vsel(__m128i a, __m128i b, __m128i m) {
    return _mm_or_si128(_mm_andnot_si128(m, a), _mm_and_si128(b, m));
}
#endif
/* Per-32-bit-lane variable shifts (SSSE3): byte shift via pshufb with a
 * generated in-lane control, then 0..7-bit shift via 16-bit multiply. Handles
 * count >= 32 exactly as zero / sign-fill. */
SPU__AI __m128i spu__vshl32_sse(__m128i A, __m128i N) {
    N = _mm_and_si128(N, _mm_set1_epi32(0x3F));
    const __m128i id = _mm_setr_epi8(0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15);
    const __m128i jv = _mm_setr_epi8(0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3);
    const __m128i rep = _mm_setr_epi8(0,0,0,0, 4,4,4,4, 8,8,8,8, 12,12,12,12);
    const __m128i qrep = _mm_shuffle_epi8(_mm_srli_epi32(N, 3), rep);
    const __m128i neg = _mm_cmpgt_epi8(qrep, jv);
    const __m128i ctl = _mm_or_si128(_mm_andnot_si128(neg, _mm_sub_epi8(id, qrep)),
                                     _mm_and_si128(neg, _mm_set1_epi8((char)0x80)));
    const __m128i X = _mm_shuffle_epi8(A, ctl);
    const __m128i krep = _mm_shuffle_epi8(_mm_and_si128(N, _mm_set1_epi32(7)), rep);
    const __m128i lut = _mm_setr_epi8(1,2,4,8,16,32,64,(char)128, 0,0,0,0,0,0,0,0);
    const __m128i p = _mm_and_si128(_mm_shuffle_epi8(lut, krep), _mm_set1_epi16(0x00FF));
    const __m128i lo = _mm_mullo_epi16(X, p);
    const __m128i hi = _mm_mulhi_epu16(X, p);
    return _mm_or_si128(lo, _mm_slli_epi32(hi, 16));
}
SPU__AI __m128i spu__vshr32_sse(__m128i A, __m128i N) {
    N = _mm_and_si128(N, _mm_set1_epi32(0x3F));
    const __m128i id = _mm_setr_epi8(0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15);
    const __m128i jv = _mm_setr_epi8(0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3);
    const __m128i rep = _mm_setr_epi8(0,0,0,0, 4,4,4,4, 8,8,8,8, 12,12,12,12);
    const __m128i qrep = _mm_shuffle_epi8(_mm_srli_epi32(N, 3), rep);
    const __m128i lim = _mm_sub_epi8(_mm_set1_epi8(3), qrep);
    const __m128i bad = _mm_cmpgt_epi8(jv, lim);
    const __m128i ctl = _mm_or_si128(_mm_andnot_si128(bad, _mm_add_epi8(id, qrep)),
                                     _mm_and_si128(bad, _mm_set1_epi8((char)0x80)));
    const __m128i X = _mm_shuffle_epi8(A, ctl);
    const __m128i krep = _mm_shuffle_epi8(_mm_and_si128(N, _mm_set1_epi32(7)), rep);
    /* 2^(16-k) for k=1..7 as a 16-bit lane (0 for k=0): one pshufb + shift. */
    const __m128i rev = _mm_slli_epi16(_mm_shuffle_epi8(
        _mm_setr_epi8(0,(char)0x80,0x40,0x20,0x10,0x08,0x04,0x02, 0,0,0,0,0,0,0,0),
        krep), 8);
    const __m128i tor = _mm_mulhi_epu16(X, rev);
    const __m128i carry = _mm_mullo_epi16(_mm_srli_epi32(X, 16), rev);
    const __m128i res = _mm_or_si128(tor, carry);
    const __m128i z = _mm_cmpeq_epi16(krep, _mm_setzero_si128());
    return spu__vsel(res, X, z);
}
SPU__AI __m128i spu__vsra32_sse(__m128i A, __m128i N) {
    N = _mm_and_si128(N, _mm_set1_epi32(0x3F));
    const __m128i id = _mm_setr_epi8(0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15);
    const __m128i jv = _mm_setr_epi8(0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3);
    const __m128i rep = _mm_setr_epi8(0,0,0,0, 4,4,4,4, 8,8,8,8, 12,12,12,12);
    const __m128i qrep = _mm_shuffle_epi8(_mm_srli_epi32(N, 3), rep);
    const __m128i lim = _mm_sub_epi8(_mm_set1_epi8(3), qrep);
    const __m128i bad = _mm_cmpgt_epi8(jv, lim);
    const __m128i ctl = _mm_or_si128(_mm_andnot_si128(bad, _mm_add_epi8(id, qrep)),
                                     _mm_and_si128(bad, _mm_set1_epi8((char)0x80)));
    const __m128i sg = _mm_srai_epi32(A, 31);
    const __m128i X = _mm_or_si128(_mm_shuffle_epi8(A, ctl), _mm_and_si128(bad, sg));
    const __m128i krep = _mm_shuffle_epi8(_mm_and_si128(N, _mm_set1_epi32(7)), rep);
    const __m128i rev = _mm_slli_epi16(_mm_shuffle_epi8(
        _mm_setr_epi8(0,(char)0x80,0x40,0x20,0x10,0x08,0x04,0x02, 0,0,0,0,0,0,0,0),
        krep), 8);
    const __m128i tor = _mm_mulhi_epu16(X, rev);
    const __m128i carry = _mm_mullo_epi16(_mm_srli_epi32(X, 16), rev);
    __m128i res = _mm_or_si128(tor, carry);
    /* Top k bits of each word: ~(2^(16-k)-1) in the high halfword. */
    const __m128i top = _mm_slli_epi32(_mm_sub_epi16(_mm_setzero_si128(), rev), 16);
    res = _mm_or_si128(res, _mm_and_si128(top, sg));
    const __m128i z = _mm_cmpeq_epi16(krep, _mm_setzero_si128());
    return spu__vsel(res, X, z);
}
/* Per-32-bit-lane rotate left by 0..31 (count masked, as SPU rot). One byte
 * pshufb for the 0..3 byte part, then a 16-bit multiply by 2^(s&7) gives both
 * the in-word shift and its wraparound carry; no separate left/right shift. */
SPU__AI __m128i spu__vrot32_sse(__m128i A, __m128i S) {
    const __m128i s = _mm_and_si128(S, _mm_set1_epi32(31));
    const __m128i rep = _mm_setr_epi8(0,0,0,0, 4,4,4,4, 8,8,8,8, 12,12,12,12);
    const __m128i qrep = _mm_shuffle_epi8(_mm_srli_epi32(s, 3), rep);
    const __m128i base = _mm_setr_epi8(0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3);
    const __m128i ctl = _mm_or_si128(rep, _mm_and_si128(_mm_sub_epi8(base, qrep), _mm_set1_epi8(3)));
    const __m128i X = _mm_shuffle_epi8(A, ctl);
    const __m128i brep = _mm_shuffle_epi8(_mm_and_si128(s, _mm_set1_epi32(7)), rep);
    const __m128i lut = _mm_setr_epi8(1,2,4,8,16,32,64,(char)128, 0,0,0,0,0,0,0,0);
    const __m128i p = _mm_and_si128(_mm_shuffle_epi8(lut, brep), _mm_set1_epi16(0x00FF));
    const __m128i lo = _mm_mullo_epi16(X, p);
    const __m128i hi = _mm_mulhi_epu16(X, p);
    const __m128i sw = _mm_shuffle_epi8(hi, _mm_setr_epi8(2,3,0,1, 6,7,4,5, 10,11,8,9, 14,15,12,13));
    return _mm_or_si128(lo, sw);
}
#endif /* SPU__SIMD */
/* SSE2-only per-lane variable shifts/rotates: SSSE3 uses pshufb tables +
 * 16-bit power-of-two multiplies instead. Without per-lane shifts in SSE2,
 * the scalar loops compile to dozens/hundreds of GPR insert/extract ops; a
 * bit-sliced sequence of uniform immediate shifts (each gated by the matching
 * bit of the lane count) is exact for every lane and stays in registers. */
#if SPU__SSE2 && !SPU__SIMD
#define SPU__SE2_BIT16(N, K) _mm_srai_epi16(_mm_slli_epi16((N), 15 - (K)), 15)
#define SPU__SE2_SEL(X, Y, M) _mm_or_si128(_mm_andnot_si128((M), (X)), _mm_and_si128((M), (Y)))
SPU__AI __m128i spu__vshl16_sse2(__m128i A, __m128i N) {
    const __m128i n = _mm_and_si128(N, _mm_set1_epi16(0x1F));
    __m128i x = A;
    x = SPU__SE2_SEL(x, _mm_slli_epi16(x, 1), SPU__SE2_BIT16(n, 0));
    x = SPU__SE2_SEL(x, _mm_slli_epi16(x, 2), SPU__SE2_BIT16(n, 1));
    x = SPU__SE2_SEL(x, _mm_slli_epi16(x, 4), SPU__SE2_BIT16(n, 2));
    x = SPU__SE2_SEL(x, _mm_slli_epi16(x, 8), SPU__SE2_BIT16(n, 3));
    return _mm_andnot_si128(SPU__SE2_BIT16(n, 4), x);
}
SPU__AI __m128i spu__vshr16_sse2(__m128i A, __m128i N) {
    const __m128i n = _mm_and_si128(N, _mm_set1_epi16(0x1F));
    __m128i x = A;
    x = SPU__SE2_SEL(x, _mm_srli_epi16(x, 1), SPU__SE2_BIT16(n, 0));
    x = SPU__SE2_SEL(x, _mm_srli_epi16(x, 2), SPU__SE2_BIT16(n, 1));
    x = SPU__SE2_SEL(x, _mm_srli_epi16(x, 4), SPU__SE2_BIT16(n, 2));
    x = SPU__SE2_SEL(x, _mm_srli_epi16(x, 8), SPU__SE2_BIT16(n, 3));
    return _mm_andnot_si128(SPU__SE2_BIT16(n, 4), x);
}
SPU__AI __m128i spu__vsra16_sse2(__m128i A, __m128i N) {
    const __m128i n = _mm_and_si128(N, _mm_set1_epi16(0x1F));
    __m128i x = A;
    x = SPU__SE2_SEL(x, _mm_srai_epi16(x, 1), SPU__SE2_BIT16(n, 0));
    x = SPU__SE2_SEL(x, _mm_srai_epi16(x, 2), SPU__SE2_BIT16(n, 1));
    x = SPU__SE2_SEL(x, _mm_srai_epi16(x, 4), SPU__SE2_BIT16(n, 2));
    x = SPU__SE2_SEL(x, _mm_srai_epi16(x, 8), SPU__SE2_BIT16(n, 3));
    return SPU__SE2_SEL(x, _mm_srai_epi16(A, 15), SPU__SE2_BIT16(n, 4));
}
SPU__AI __m128i spu__vrot16_sse2(__m128i A, __m128i N) {
    const __m128i n = _mm_and_si128(N, _mm_set1_epi16(0x0F));
    __m128i x = A, r;
    r = _mm_or_si128(_mm_slli_epi16(x, 1), _mm_srli_epi16(x, 15));
    x = SPU__SE2_SEL(x, r, SPU__SE2_BIT16(n, 0));
    r = _mm_or_si128(_mm_slli_epi16(x, 2), _mm_srli_epi16(x, 14));
    x = SPU__SE2_SEL(x, r, SPU__SE2_BIT16(n, 1));
    r = _mm_or_si128(_mm_slli_epi16(x, 4), _mm_srli_epi16(x, 12));
    x = SPU__SE2_SEL(x, r, SPU__SE2_BIT16(n, 2));
    r = _mm_or_si128(_mm_slli_epi16(x, 8), _mm_srli_epi16(x, 8));
    return SPU__SE2_SEL(x, r, SPU__SE2_BIT16(n, 3));
}
#undef SPU__SE2_BIT16
#undef SPU__SE2_SEL
#endif /* SPU__SSE2 && !SPU__SIMD */
#if SPU__NEON
SPU__AI u128 spu_shlh(u128 a, u128 b) {
    const uint16x8_t N = vandq_u16(spu__nld_u16(b), vdupq_n_u16(0x1F));
    return spu__nst_u16(vshlq_u16(spu__nld_u16(a), vreinterpretq_s16_u16(N)));
}
SPU__AI u128 spu_roth(u128 a, u128 b) {
    const uint16x8_t A = spu__nld_u16(a);
    const uint16x8_t s = vandq_u16(spu__nld_u16(b), vdupq_n_u16(0x0F));
    const int16x8_t sv = vreinterpretq_s16_u16(s);
    return spu__nst_u16(vorrq_u16(vshlq_u16(A, sv),
                                  vshlq_u16(A, vsubq_s16(sv, vdupq_n_s16(16)))));
}
#elif SPU__SIMD
SPU__AI u128 spu_shlh(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    return spu__st128(_mm_mullo_epi16(A, spu__pow2_h16(_mm_and_si128(B, _mm_set1_epi16(0x1F)))));
}
SPU__AI u128 spu_roth(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    const __m128i p = spu__pow2_h16(_mm_and_si128(B, _mm_set1_epi16(0x0F)));
    return spu__st128(_mm_or_si128(_mm_mullo_epi16(A, p), _mm_mulhi_epu16(A, p)));
}
#elif SPU__SSE2
SPU__AI u128 spu_shlh(u128 a, u128 b) {
    return spu__st128(spu__vshl16_sse2(spu__ld128(a), spu__ld128(b)));
}
SPU__AI u128 spu_roth(u128 a, u128 b) {
    return spu__st128(spu__vrot16_sse2(spu__ld128(a), spu__ld128(b)));
}
#else
SPU__AI u128 spu_shlh(u128 a, u128 b)  { u128 r; for(int i=0;i<8;i++) r._u16[i]=spu__shl16(a._u16[i], b._u16[i]); return r; }
SPU__AI u128 spu_roth(u128 a, u128 b)  { u128 r; for(int i=0;i<8;i++) r._u16[i]=spu__rot16(a._u16[i], b._u16[i]); return r; }
#endif
#if SPU__NEON
SPU__AI u128 spu_shl(u128 a, u128 b) {
    const uint32x4_t N = vandq_u32(spu__nld_u32(b), vdupq_n_u32(0x3F));
    return spu__nst_u32(vshlq_u32(spu__nld_u32(a), vreinterpretq_s32_u32(N)));
}
SPU__AI u128 spu_rot(u128 a, u128 b) {
    const uint32x4_t A = spu__nld_u32(a);
    const uint32x4_t s = vandq_u32(spu__nld_u32(b), vdupq_n_u32(31));
    const uint32x4_t c = vandq_u32(vsubq_u32(vdupq_n_u32(32), s), vdupq_n_u32(31));
    return spu__nst_u32(vorrq_u32(vshlq_u32(A, vreinterpretq_s32_u32(s)),
                                  vshlq_u32(A, vreinterpretq_s32_u32(vsubq_u32(vdupq_n_u32(0), c)))));
}
#elif defined(__AVX2__)
SPU__AI u128 spu_shl(u128 a, u128 b) {
    return spu__st128(_mm_sllv_epi32(spu__ld128(a),
        _mm_and_si128(spu__ld128(b), _mm_set1_epi32(0x3F))));
}
SPU__AI u128 spu_rot(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    const __m128i s = _mm_and_si128(B, _mm_set1_epi32(31));
    const __m128i c = _mm_sub_epi32(_mm_set1_epi32(32), s);
    return spu__st128(_mm_or_si128(_mm_sllv_epi32(A, s), _mm_srlv_epi32(A, c)));
}
#elif SPU__SIMD
SPU__AI u128 spu_shl(u128 a, u128 b) {
    return spu__st128(spu__vshl32_sse(spu__ld128(a), spu__ld128(b)));
}
SPU__AI u128 spu_rot(u128 a, u128 b) {
    return spu__st128(spu__vrot32_sse(spu__ld128(a), spu__ld128(b)));
}
#else
SPU__AI u128 spu_shl(u128 a, u128 b) {
    u128 r;
    r._u32[0] = spu__shl32(a._u32[0], b._u32[0]);
    r._u32[1] = spu__shl32(a._u32[1], b._u32[1]);
    r._u32[2] = spu__shl32(a._u32[2], b._u32[2]);
    r._u32[3] = spu__shl32(a._u32[3], b._u32[3]);
    return r;
}
SPU__AI u128 spu_rot(u128 a, u128 b) {
    u128 r;
    r._u32[0] = spu__rot32(a._u32[0], b._u32[0]);
    r._u32[1] = spu__rot32(a._u32[1], b._u32[1]);
    r._u32[2] = spu__rot32(a._u32[2], b._u32[2]);
    r._u32[3] = spu__rot32(a._u32[3], b._u32[3]);
    return r;
}
#endif
SPU__AI u128 spu_shlqby_ref(u128 a, u128 b){ int sh=(int)(uint32_t)b._u32[0]&0x1F; u128 r; if(sh>=16) return spu_zero();
    for(int i=0;i<16;i++){ int s=i+sh; r._u8[SPU_W(i)]=(s<16)?a._u8[SPU_W(s)]:0; } return r; }
#if SPU__SIMD || SPU__NEON
SPU__AI u128 spu_shlqby(u128 a, u128 b){ int sh=(int)(uint32_t)b._u32[0]&0x1F; return sh>=16 ? spu_zero() : spu__pshufb(a, spu__t_shl[sh]); }
#elif SPU__SSE2
SPU__AI u128 spu_shlqby(u128 a, u128 b){ int sh=(int)(uint32_t)b._u32[0]&0x1F; return spu__st128(spu__qshl_bytes_sse2(spu__ld128(a), sh)); }
#else
#define spu_shlqby spu_shlqby_ref
#endif
SPU__AI u128 spu_rotqby_ref(u128 a, u128 b){ int sh=(int)(uint32_t)b._u32[0]&0x0F; u128 r; for(int i=0;i<16;i++) r._u8[SPU_W(i)]=a._u8[SPU_W((i+sh)&0x0F)]; return r; }
#if SPU__SIMD || SPU__NEON
SPU__AI u128 spu_rotqby(u128 a, u128 b){ return spu__pshufb(a, spu__t_rot[(int)(uint32_t)b._u32[0]&0x0F]); }
#elif SPU__SSE2
SPU__AI u128 spu_rotqby(u128 a, u128 b){ int sh=(int)(uint32_t)b._u32[0]&0x0F; return spu__st128(spu__qrot_bytes_sse2(spu__ld128(a), sh)); }
#else
#define spu_rotqby spu_rotqby_ref
#endif
SPU__AI u128 spu_shlqbybi_ref(u128 a, u128 b){ int sh=((int)(uint32_t)b._u32[0]>>3)&0x1F; u128 r; if(sh>=16) return spu_zero();
    for(int i=0;i<16;i++){ int s=i+sh; r._u8[SPU_W(i)]=(s<16)?a._u8[SPU_W(s)]:0; } return r; }
#if SPU__SIMD || SPU__NEON
SPU__AI u128 spu_shlqbybi(u128 a, u128 b){ int sh=((int)(uint32_t)b._u32[0]>>3)&0x1F; return sh>=16 ? spu_zero() : spu__pshufb(a, spu__t_shl[sh]); }
#elif SPU__SSE2
SPU__AI u128 spu_shlqbybi(u128 a, u128 b){ int sh=((int)(uint32_t)b._u32[0]>>3)&0x1F; return spu__st128(spu__qshl_bytes_sse2(spu__ld128(a), sh)); }
#else
#define spu_shlqbybi spu_shlqbybi_ref
#endif
SPU__AI u128 spu_rotqbybi_ref(u128 a, u128 b){ int sh=((int)(uint32_t)b._u32[0]>>3)&0x0F; u128 r; for(int i=0;i<16;i++) r._u8[SPU_W(i)]=a._u8[SPU_W((i+sh)&0x0F)]; return r; }
#if SPU__SIMD || SPU__NEON
SPU__AI u128 spu_rotqbybi(u128 a, u128 b){ return spu__pshufb(a, spu__t_rot[((int)(uint32_t)b._u32[0]>>3)&0x0F]); }
#elif SPU__SSE2
SPU__AI u128 spu_rotqbybi(u128 a, u128 b){ int sh=((int)(uint32_t)b._u32[0]>>3)&0x0F; return spu__st128(spu__qrot_bytes_sse2(spu__ld128(a), sh)); }
#else
#define spu_rotqbybi spu_rotqbybi_ref
#endif

/* ---- Phase 2: rotmahi ---- */
#if SPU__NEON
SPU__AI u128 spu_rotmahi(u128 a, int i7) {
    const int sh = (0 - i7) & 0x1F;
    return spu__nst_s16(vshlq_s16(spu__nld_s16(a), vdupq_n_s16(-sh)));
}
#elif SPU__SSE2
SPU__AI u128 spu_rotmahi(u128 a, int i7) { return spu__st128(_mm_sra_epi16(spu__ld128(a), _mm_cvtsi32_si128((0 - i7) & 0x1F))); }
#else
SPU__AI u128 spu_rotmahi(u128 a, int i7) { u128 r; int sh=(0-i7)&0x1F; for(int i=0;i<8;i++) r._s16[i]=(sh>15)?(a._s16[i]>>15):(a._s16[i]>>sh); return r; }
#endif

/* ---- Phase 2: byte/half immediate compares ---- */
#if SPU__NEON
SPU__AI u128 spu_ceqbi(u128 a, int32_t imm)  { return spu__nst_u8(vceqq_u8(spu__nvld(a), vdupq_n_u8((uint8_t)imm))); }
SPU__AI u128 spu_ceqhi(u128 a, int32_t imm)  { return spu__nst_u16(vceqq_u16(spu__nld_u16(a), vdupq_n_u16((uint16_t)imm))); }
SPU__AI u128 spu_clgtbi(u128 a, int32_t imm) { return spu__nst_u8(vcgtq_u8(spu__nvld(a), vdupq_n_u8((uint8_t)imm))); }
SPU__AI u128 spu_clgthi(u128 a, int32_t imm) { return spu__nst_u16(vcgtq_u16(spu__nld_u16(a), vdupq_n_u16((uint16_t)imm))); }
SPU__AI u128 spu_cgthi(u128 a, int32_t imm)  { return spu__nst_u16(vcgtq_s16(spu__nld_s16(a), vdupq_n_s16((int16_t)imm))); }
SPU__AI u128 spu_cgtbi(u128 a, int32_t imm)  { return spu__nst_u8(vcgtq_s8(spu__nld_s8(a), vdupq_n_s8((int8_t)imm))); }
#elif SPU__SSE2
SPU__AI u128 spu_ceqbi(u128 a, int32_t imm)  { return spu__st128(_mm_cmpeq_epi8(spu__ld128(a), _mm_set1_epi8((char)(uint8_t)imm))); }
SPU__AI u128 spu_ceqhi(u128 a, int32_t imm)  { return spu__st128(_mm_cmpeq_epi16(spu__ld128(a), _mm_set1_epi16((short)(uint16_t)imm))); }
SPU__AI u128 spu_clgtbi(u128 a, int32_t imm) {
    const __m128i sg = _mm_set1_epi8((char)0x80);
    return spu__st128(_mm_cmpgt_epi8(_mm_xor_si128(spu__ld128(a), sg),
                                      _mm_set1_epi8((char)((uint8_t)imm ^ 0x80u))));
}
SPU__AI u128 spu_clgthi(u128 a, int32_t imm) {
    const __m128i sg = _mm_set1_epi16((short)0x8000);
    return spu__st128(_mm_cmpgt_epi16(_mm_xor_si128(spu__ld128(a), sg),
                                       _mm_set1_epi16((short)(uint16_t)((uint16_t)imm ^ 0x8000u))));
}
SPU__AI u128 spu_cgthi(u128 a, int32_t imm)  { return spu__st128(_mm_cmpgt_epi16(spu__ld128(a), _mm_set1_epi16((short)(uint16_t)imm))); }
SPU__AI u128 spu_cgtbi(u128 a, int32_t imm)  { return spu__st128(_mm_cmpgt_epi8(spu__ld128(a), _mm_set1_epi8((char)(int8_t)imm))); }
#else
SPU__AI u128 spu_ceqbi(u128 a, int32_t imm)  { u128 r; uint8_t v=(uint8_t)imm; for(int i=0;i<16;i++) r._u8[i]=(a._u8[i]==v)?0xFFu:0; return r; }
SPU__AI u128 spu_ceqhi(u128 a, int32_t imm)  { u128 r; int16_t v=(int16_t)imm; for(int i=0;i<8;i++) r._u16[i]=(a._s16[i]==v)?0xFFFFu:0; return r; }
SPU__AI u128 spu_clgtbi(u128 a, int32_t imm) { u128 r; uint8_t v=(uint8_t)imm; for(int i=0;i<16;i++) r._u8[i]=(a._u8[i]>v)?0xFFu:0; return r; }
SPU__AI u128 spu_clgthi(u128 a, int32_t imm) { u128 r; uint16_t v=(uint16_t)imm; for(int i=0;i<8;i++) r._u16[i]=(a._u16[i]>v)?0xFFFFu:0; return r; }
SPU__AI u128 spu_cgthi(u128 a, int32_t imm)  { u128 r; int16_t v=(int16_t)imm; for(int i=0;i<8;i++) r._u16[i]=(a._s16[i]>v)?0xFFFFu:0; return r; }
SPU__AI u128 spu_cgtbi(u128 a, int32_t imm)  { u128 r; int8_t v=(int8_t)imm; for(int i=0;i<16;i++) r._u8[i]=(a._s8[i]>v)?0xFFu:0; return r; }
#endif

/* ---- Phase 2: misc one-offs ---- */
SPU__AI u128 spu_fscrrd(u128 a) { (void)a; return spu_zero(); }
#if SPU__NEON
SPU__AI u128 spu_gb(u128 a) {
    const uint32x4_t bits = vandq_u32(spu__nld_u32(a), vdupq_n_u32(1));
    const uint32x4_t sh = vld1q_u32(spu__t_gb_sh);
    return spu_pref_u32(spu__nsum_u32(vshlq_u32(bits, vreinterpretq_s32_u32(sh))));
}
SPU__AI u128 spu_gbh(u128 a) {
    const uint16x8_t bits = vandq_u16(spu__nld_u16(a), vdupq_n_u16(1));
    return spu_pref_u32(spu__nsum_u16(vmulq_u16(bits, vld1q_u16(spu__t_gbh_w))));
}
SPU__AI u128 spu_gbb(u128 a) {
    const uint32x4_t x = vandq_u32(spu__nld_u32(a), vdupq_n_u32(0x01010101u));
    const uint32x4_t n = vandq_u32(
        vorrq_u32(vorrq_u32(x, vshrq_n_u32(x, 7)),
                  vorrq_u32(vshrq_n_u32(x, 14), vshrq_n_u32(x, 21))),
        vdupq_n_u32(0xFu));
    const uint32x4_t sh = vld1q_u32(spu__t_gbb_sh);
    return spu_pref_u32(spu__nsum_u32(vshlq_u32(n, vreinterpretq_s32_u32(sh))));
}
#elif SPU__SSE2
SPU__AI u128 spu_gb(u128 a) {
    const __m128i A = spu__ld128(a);
    const int v = _mm_movemask_ps(_mm_castsi128_ps(
        _mm_slli_epi32(_mm_shuffle_epi32(A, _MM_SHUFFLE(0, 1, 2, 3)), 31)));
    return spu_pref_u32((uint32_t)v);
}
#if SPU__SIMD
SPU__AI u128 spu_gbh(u128 a) {
    const __m128i A = spu__ld128(a);
    const __m128i sel = _mm_setr_epi8(12,14,8,10,4,6,0,2, -1,-1,-1,-1,-1,-1,-1,-1);
    const int v = _mm_movemask_epi8(_mm_slli_epi16(_mm_shuffle_epi8(A, sel), 7));
    return spu_pref_u32((uint32_t)v);
}
#else
SPU__AI u128 spu_gbh(u128 a) {
    /* SSE2: weight each halfword LSB directly into its output bit and reduce
     * with pmaddwd (no scalar movemask bit-compaction chain). */
    const __m128i A = spu__ld128(a);
    const __m128i bits = _mm_and_si128(A, _mm_set1_epi16(1));
    const __m128i w = _mm_setr_epi16(64, 128, 16, 32, 4, 8, 1, 2);
    __m128i t = _mm_madd_epi16(bits, w);
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, _MM_SHUFFLE(1, 0, 3, 2)));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, _MM_SHUFFLE(2, 3, 0, 1)));
    return spu_pref_u32((uint32_t)_mm_cvtsi128_si32(t));
}
#endif
SPU__AI u128 spu_gbb(u128 a) {
    const __m128i A = spu__ld128(a);
    const int v = _mm_movemask_epi8(_mm_slli_epi16(
        _mm_shuffle_epi32(A, _MM_SHUFFLE(0, 1, 2, 3)), 7));
    return spu_pref_u32((uint32_t)v);
}
#else
SPU__AI u128 spu_gb(u128 a) {
    const uint32_t v = ((a._u32[0]&1)<<3)|((a._u32[1]&1)<<2)|((a._u32[2]&1)<<1)|(a._u32[3]&1);
    return spu_pref_u32(v);
}
SPU__AI u128 spu_gbh(u128 a) {
    /* gather LSB of each SPU halfword H into bit (7-H). SPU halfword H maps to
     * our _u16[H^1] (the within-word halfword swap of the value layout). */
    const uint32_t v = ((uint32_t)(a._u16[1]&1)<<7) | ((uint32_t)(a._u16[0]&1)<<6) |
                       ((uint32_t)(a._u16[3]&1)<<5) | ((uint32_t)(a._u16[2]&1)<<4) |
                       ((uint32_t)(a._u16[5]&1)<<3) | ((uint32_t)(a._u16[4]&1)<<2) |
                       ((uint32_t)(a._u16[7]&1)<<1) | (uint32_t)(a._u16[6]&1);
    return spu_pref_u32(v);
}
/* gather LSB of each SPU byte i into bit (15-i); exact inverse of spu_fsmb.
 * SPU byte i lives at our _u8[SPU_W(i)] (byte-reversed within each word). */
SPU__AI u128 spu_gbb(u128 a) {
    u128 r;
    for (int w = 0; w < 4; w++) {
        uint32_t x = a._u32[w] & 0x01010101u;
        uint32_t n = ((x * 0x01020408u) >> 24) & 0xFu;
        r._u32[w] = n;
    }
    uint32_t v = (r._u32[0] << 12) | (r._u32[1] << 8) | (r._u32[2] << 4) | r._u32[3];
    return spu_pref_u32(v & 0xFFFFu);
}
#endif
#if SPU__NEON
SPU__AI u128 spu_cg(u128 a, u128 b) {
    const uint32x4_t A = spu__nld_u32(a), B = spu__nld_u32(b);
    return spu__nst_u32(spu__ncarry1(A, vaddq_u32(A, B)));
}
SPU__AI u128 spu_bg(u128 a, u128 b) {
    const uint32x4_t A = spu__nld_u32(a), B = spu__nld_u32(b);
    return spu__nst_u32(vshrq_n_u32(vcgeq_u32(B, A), 31));
}
#elif SPU__SSE2
SPU__AI u128 spu_cg(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    return spu__st128(spu__carry1(A, _mm_add_epi32(A, B)));
}
SPU__AI u128 spu_bg(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
#if defined(__SSE4_1__)
    return spu__st128(_mm_srli_epi32(_mm_cmpeq_epi32(_mm_min_epu32(A, B), A), 31));
#else
    const __m128i sg = _mm_set1_epi32((int)0x80000000u);
    const __m128i gt = _mm_cmpgt_epi32(_mm_xor_si128(A, sg), _mm_xor_si128(B, sg));
    return spu__st128(_mm_andnot_si128(gt, _mm_set1_epi32(1)));
#endif
}
#else
SPU__AI u128 spu_cg(u128 a, u128 b)   { u128 r; for(int i=0;i<4;i++) r._u32[i]=(uint32_t)(((uint64_t)a._u32[i]+(uint64_t)b._u32[i])>>32); return r; }
/* Borrow generate: carry-out of (b + ~a + 1) == (b >= a unsigned ? 1 : 0).
 * The subtract-side sibling of cg; pairs with sf/sfx for extended subtraction. */
SPU__AI u128 spu_bg(u128 a, u128 b)   { u128 r; for(int i=0;i<4;i++) r._u32[i]=(uint32_t)(((uint64_t)b._u32[i]+(uint64_t)(~a._u32[i])+1u)>>32); return r; }
#endif
/* sumb: sum the 4 bytes of each word. Per CBEA, RT halfword 2i (the HIGH half of
 * word i) = sum of RB's 4 bytes of word i; halfword 2i+1 (LOW half) = sum of RA's
 * 4 bytes of word i. Computed on word VALUES so byte order is irrelevant. */
#if SPU__NEON
SPU__AI u128 spu_sumb(u128 a, u128 b) {
    const uint32x4_t sa = vpaddlq_u16(vpaddlq_u8(spu__nvld(a)));
    const uint32x4_t sb = vpaddlq_u16(vpaddlq_u8(spu__nvld(b)));
    return spu__nst_u32(vorrq_u32(sa, vshlq_n_u32(sb, 16)));
}
#elif SPU__SIMD
SPU__AI u128 spu_sumb(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    const __m128i ones8 = _mm_set1_epi8(1);
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m128i sa = _mm_madd_epi16(_mm_maddubs_epi16(A, ones8), ones16);
    const __m128i sb = _mm_madd_epi16(_mm_maddubs_epi16(B, ones8), ones16);
    return spu__st128(_mm_or_si128(sa, _mm_slli_epi32(sb, 16)));
}
#elif SPU__SSE2
SPU__AI __m128i spu__sumb4_sse2(__m128i X) {
    const __m128i m = _mm_set1_epi32(0x00FF00FF);
    const __m128i t = _mm_add_epi16(_mm_and_si128(X, m),
                                    _mm_and_si128(_mm_srli_epi16(X, 8), m));
    return _mm_madd_epi16(t, _mm_set1_epi16(1));
}
SPU__AI u128 spu_sumb(u128 a, u128 b) {
    const __m128i sa = spu__sumb4_sse2(spu__ld128(a));
    const __m128i sb = spu__sumb4_sse2(spu__ld128(b));
    return spu__st128(_mm_or_si128(sa, _mm_slli_epi32(sb, 16)));
}
#else
SPU__AI u128 spu_sumb(u128 a, u128 b) {
    u128 r;
    for(int i=0;i<4;i++) {
        uint32_t wa=a._u32[i], wb=b._u32[i];
        uint32_t sa=((wa>>24)&0xFF)+((wa>>16)&0xFF)+((wa>>8)&0xFF)+(wa&0xFF);
        uint32_t sb=((wb>>24)&0xFF)+((wb>>16)&0xFF)+((wb>>8)&0xFF)+(wb&0xFF);
        r._u32[i]=(sb<<16)|sa;
    }
    return r;
}
#endif
/* LE host: high half of word i = _s16[2i+1], low half = _s16[2i]. */
#if SPU__NEON
SPU__AI u128 spu_mpyh(u128 a, u128 b) {
    const int16x8_t A = spu__nld_s16(a), B = spu__nld_s16(b);
    const int16x4_t ao = vget_low_s16(vuzp2q_s16(A, A));
    const int16x4_t be = vget_low_s16(vuzp1q_s16(B, B));
    const int32x4_t p = vmull_s16(ao, be);
    return spu__nst_u32(vshlq_n_u32(vreinterpretq_u32_s32(p), 16));
}
SPU__AI u128 spu_mpyhh(u128 a, u128 b) {
    return spu__nst_s32(spu__nmul_odd_s16(spu__nld_s16(a), spu__nld_s16(b)));
}
SPU__AI u128 spu_mpys(u128 a, u128 b) {
    const int32x4_t p = spu__nmul_even_s16(spu__nld_s16(a), spu__nld_s16(b));
    return spu__nst_s32(vshrq_n_s32(p, 16));
}
#elif SPU__SSE2
SPU__AI u128 spu_mpyh(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    return spu__st128(_mm_slli_epi32(_mm_mullo_epi16(_mm_srli_epi32(A, 16), B), 16));
}
SPU__AI u128 spu_mpyhh(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    return spu__st128(_mm_madd_epi16(_mm_and_si128(A, _mm_set1_epi32((int)0xFFFF0000u)), B));
}
SPU__AI u128 spu_mpys(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    return spu__st128(_mm_srai_epi32(_mm_madd_epi16(_mm_and_si128(A, _mm_set1_epi32(0xFFFF)), B), 16));
}
#else
SPU__AI u128 spu_mpyh(u128 a, u128 b) { u128 r; for(int i=0;i<4;i++) r._s32[i]=((int32_t)a._s16[2*i+1] * (int32_t)b._s16[2*i]) << 16; return r; }
SPU__AI u128 spu_mpyhh(u128 a, u128 b){ u128 r; for(int i=0;i<4;i++) r._s32[i]=(int32_t)a._s16[2*i+1] * (int32_t)b._s16[2*i+1]; return r; }
SPU__AI u128 spu_mpys(u128 a, u128 b) { u128 r; for(int i=0;i<4;i++){ int32_t p=(int32_t)a._s16[2*i]*(int32_t)b._s16[2*i]; r._s32[i]=(int16_t)(p>>16); } return r; }
#endif
#if SPU__NEON
SPU__AI u128 spu_mpyui(u128 a, int32_t imm) {
    const uint16x8_t bi = vdupq_n_u16((uint16_t)imm);
    return spu__nst_u32(spu__nmul_even_u16(spu__nld_u16(a), bi));
}
#elif defined(__SSE4_1__)
SPU__AI u128 spu_mpyui(u128 a, int32_t imm) {
    const __m128i A = _mm_and_si128(spu__ld128(a), _mm_set1_epi32(0xFFFF));
    return spu__st128(_mm_mullo_epi32(A, _mm_set1_epi32((int)(uint32_t)(uint16_t)imm)));
}
#elif SPU__SSE2
SPU__AI u128 spu_mpyui(u128 a, int32_t imm) {
    return spu__st128(spu__mulu16lo(spu__ld128(a),
        _mm_set1_epi32((int)(uint32_t)(uint16_t)imm)));
}
#else
SPU__AI u128 spu_mpyui(u128 a, int32_t imm) { u128 r; for(int i=0;i<4;i++) r._u32[i]=(uint32_t)a._u16[2*i]*(uint32_t)(uint16_t)imm; return r; }
#endif
SPU__AI u128 spu_fcmeq(u128 a, u128 b) {
#if SPU__NEON
    float32x4_t A = spu__fld(a), B = spu__fld(b);
    if (spu__xfloat_on()) { A = spu__xfvq(A); B = spu__xfvq(B); }
    const uint32x4_t m = vdupq_n_u32(0x7FFFFFFFu);
    A = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(A), m));
    B = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(B), m));
    return spu__nst_u32(vceqq_f32(A, B));
#elif SPU__FSIMD
    __m128 A = spu__fld(a), B = spu__fld(b);
    if (spu__xfloat_on()) { A = spu__xfvq(A); B = spu__xfvq(B); }
    const __m128i m = _mm_set1_epi32(0x7FFFFFFF);
    A = _mm_and_ps(A, _mm_castsi128_ps(m));
    B = _mm_and_ps(B, _mm_castsi128_ps(m));
    return spu__fst(_mm_cmpeq_ps(A, B));
#else
    u128 r; a=spu_xfv(a); b=spu_xfv(b); for(int i=0;i<4;i++){ float fa=fabsf(a._f32[i]),fb=fabsf(b._f32[i]); r._u32[i]=(fa==fb)?0xFFFFFFFFu:0; } return r;
#endif
}
SPU__AI u128 spu_fcmgt(u128 a, u128 b) {
#if SPU__NEON
    float32x4_t A = spu__fld(a), B = spu__fld(b);
    if (spu__xfloat_on()) { A = spu__xfvq(A); B = spu__xfvq(B); }
    const uint32x4_t m = vdupq_n_u32(0x7FFFFFFFu);
    A = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(A), m));
    B = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(B), m));
    return spu__nst_u32(vcgtq_f32(A, B));
#elif SPU__FSIMD
    __m128 A = spu__fld(a), B = spu__fld(b);
    if (spu__xfloat_on()) { A = spu__xfvq(A); B = spu__xfvq(B); }
    const __m128i m = _mm_set1_epi32(0x7FFFFFFF);
    A = _mm_and_ps(A, _mm_castsi128_ps(m));
    B = _mm_and_ps(B, _mm_castsi128_ps(m));
    return spu__fst(_mm_cmpgt_ps(A, B));
#else
    u128 r; a=spu_xfv(a); b=spu_xfv(b); for(int i=0;i<4;i++){ float fa=fabsf(a._f32[i]),fb=fabsf(b._f32[i]); r._u32[i]=(fa>fb)?0xFFFFFFFFu:0; } return r;
#endif
}
static const uint32_t spu_frest_fraction_lut[32] = {
    0x7FFBE0, 0x7F87A6, 0x70EF72, 0x708B40, 0x638B12, 0x633AEA, 0x5792C4, 0x574AA0,
    0x4CCA7E, 0x4C9262, 0x430A44, 0x42D62A, 0x3A2E12, 0x39FDFA, 0x3215E4, 0x31F1D2,
    0x2AA9BE, 0x2A85AC, 0x23D59A, 0x23BD8E, 0x1D8576, 0x1D8576, 0x17AD5A, 0x17AD5A,
    0x124543, 0x124543, 0x0D392D, 0x0D392D, 0x08851A, 0x08851A, 0x041D07, 0x041D07
};

static const uint32_t spu_frsqest_fraction_lut[64] = {
    0x350160, 0x34E954, 0x2F993D, 0x2F993D, 0x2AA523, 0x2AA523, 0x26190D, 0x26190D,
    0x21E4F9, 0x21E4F9, 0x1E00E9, 0x1E00E9, 0x1A5CD9, 0x1A5CD9, 0x16F8CB, 0x16F8CB,
    0x13CCC0, 0x13CCC0, 0x10CCB3, 0x10CCB3, 0x0E00AA, 0x0E00AA, 0x0B58A1, 0x0B58A1,
    0x08D498, 0x08D498, 0x067491, 0x067491, 0x043089, 0x043089, 0x020C83, 0x020C83,
    0x7FFDF4, 0x7FD1DE, 0x7859C8, 0x783DBA, 0x71559C, 0x71559C, 0x6AE57C, 0x6AE57C,
    0x64F561, 0x64F561, 0x5F7149, 0x5F7149, 0x5A4D33, 0x5A4D33, 0x55811F, 0x55811F,
    0x51050F, 0x51050F, 0x4CC8FE, 0x4CC8FE, 0x48D0F0, 0x48D0F0, 0x4510E4, 0x4510E4,
    0x4180D7, 0x4180D7, 0x3E24CC, 0x3E24CC, 0x3AF4C3, 0x3AF4C3, 0x37E8BA, 0x37E8BA
};

#if SPU__SIMD || SPU__NEON
/* Byte-planar copies of the estimate fraction LUTs for vector-table lookup
 * (pshufb on x86, vqtbl2/vqtbl4 on NEON) instead of four scalar table loads. */
static const SPU__ALIGN16 uint8_t spu__t_idx_bcast[16] = {
    0,0,0,0, 4,4,4,4, 8,8,8,8, 12,12,12,12
};
static const SPU__ALIGN16 uint8_t spu__t_frest_b0[32] = {
    0xE0,0xA6,0x72,0x40,0x12,0xEA,0xC4,0xA0,0x7E,0x62,0x44,0x2A,0x12,0xFA,0xE4,0xD2,
    0xBE,0xAC,0x9A,0x8E,0x76,0x76,0x5A,0x5A,0x43,0x43,0x2D,0x2D,0x1A,0x1A,0x07,0x07,
};
static const SPU__ALIGN16 uint8_t spu__t_frest_b1[32] = {
    0xFB,0x87,0xEF,0x8B,0x8B,0x3A,0x92,0x4A,0xCA,0x92,0x0A,0xD6,0x2E,0xFD,0x15,0xF1,
    0xA9,0x85,0xD5,0xBD,0x85,0x85,0xAD,0xAD,0x45,0x45,0x39,0x39,0x85,0x85,0x1D,0x1D,
};
static const SPU__ALIGN16 uint8_t spu__t_frest_b2[32] = {
    0x7F,0x7F,0x70,0x70,0x63,0x63,0x57,0x57,0x4C,0x4C,0x43,0x42,0x3A,0x39,0x32,0x31,
    0x2A,0x2A,0x23,0x23,0x1D,0x1D,0x17,0x17,0x12,0x12,0x0D,0x0D,0x08,0x08,0x04,0x04,
};
static const SPU__ALIGN16 uint8_t spu__t_frsqest_b0[64] = {
    0x60,0x54,0x3D,0x3D,0x23,0x23,0x0D,0x0D,0xF9,0xF9,0xE9,0xE9,0xD9,0xD9,0xCB,0xCB,
    0xC0,0xC0,0xB3,0xB3,0xAA,0xAA,0xA1,0xA1,0x98,0x98,0x91,0x91,0x89,0x89,0x83,0x83,
    0xF4,0xDE,0xC8,0xBA,0x9C,0x9C,0x7C,0x7C,0x61,0x61,0x49,0x49,0x33,0x33,0x1F,0x1F,
    0x0F,0x0F,0xFE,0xFE,0xF0,0xF0,0xE4,0xE4,0xD7,0xD7,0xCC,0xCC,0xC3,0xC3,0xBA,0xBA,
};
static const SPU__ALIGN16 uint8_t spu__t_frsqest_b1[64] = {
    0x01,0xE9,0x99,0x99,0xA5,0xA5,0x19,0x19,0xE4,0xE4,0x00,0x00,0x5C,0x5C,0xF8,0xF8,
    0xCC,0xCC,0xCC,0xCC,0x00,0x00,0x58,0x58,0xD4,0xD4,0x74,0x74,0x30,0x30,0x0C,0x0C,
    0xFD,0xD1,0x59,0x3D,0x55,0x55,0xE5,0xE5,0xF5,0xF5,0x71,0x71,0x4D,0x4D,0x81,0x81,
    0x05,0x05,0xC8,0xC8,0xD0,0xD0,0x10,0x10,0x80,0x80,0x24,0x24,0xF4,0xF4,0xE8,0xE8,
};
static const SPU__ALIGN16 uint8_t spu__t_frsqest_b2[64] = {
    0x35,0x34,0x2F,0x2F,0x2A,0x2A,0x26,0x26,0x21,0x21,0x1E,0x1E,0x1A,0x1A,0x16,0x16,
    0x13,0x13,0x10,0x10,0x0E,0x0E,0x0B,0x0B,0x08,0x08,0x06,0x06,0x04,0x04,0x02,0x02,
    0x7F,0x7F,0x78,0x78,0x71,0x71,0x6A,0x6A,0x64,0x64,0x5F,0x5F,0x5A,0x5A,0x55,0x55,
    0x51,0x51,0x4C,0x4C,0x48,0x48,0x45,0x45,0x41,0x41,0x3E,0x3E,0x3A,0x3A,0x37,0x37,
};
#if SPU__SIMD
SPU__AI __m128i spu__tbl32_byte_sse(const uint8_t* t, __m128i ib, __m128i sel) {
    const __m128i lo = _mm_and_si128(ib, _mm_set1_epi8(0x0F));
    const __m128i a = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)t), lo);
    const __m128i b = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(t + 16)), lo);
    return spu__vsel(a, b, sel);
}
SPU__AI __m128i spu__tbl64_byte_sse(const uint8_t* t, __m128i ib, __m128i m4, __m128i m5) {
    const __m128i lo = _mm_and_si128(ib, _mm_set1_epi8(0x0F));
    const __m128i r0 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)t), lo);
    const __m128i r1 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(t + 16)), lo);
    const __m128i r2 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(t + 32)), lo);
    const __m128i r3 = _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(t + 48)), lo);
    return spu__vsel(spu__vsel(r0, r1, m4), spu__vsel(r2, r3, m4), m5);
}
#if defined(__SSE4_1__)
SPU__AI __m128i spu__lut4_u32_sse(const uint32_t* t, __m128i idx) {
    __m128i r = _mm_cvtsi32_si128((int)t[(uint32_t)_mm_cvtsi128_si32(idx)]);
    r = _mm_insert_epi32(r, (int)t[(uint32_t)_mm_extract_epi32(idx, 1)], 1);
    r = _mm_insert_epi32(r, (int)t[(uint32_t)_mm_extract_epi32(idx, 2)], 2);
    r = _mm_insert_epi32(r, (int)t[(uint32_t)_mm_extract_epi32(idx, 3)], 3);
    return r;
}
#endif
SPU__AI __m128i spu__bytes_to_u32_sse(__m128i b0, __m128i b1, __m128i b2) {
    __m128i r = _mm_and_si128(b0, _mm_set1_epi32(0x000000FF));
    r = _mm_or_si128(r, _mm_and_si128(b1, _mm_set1_epi32(0x0000FF00)));
    r = _mm_or_si128(r, _mm_and_si128(b2, _mm_set1_epi32(0x00FF0000)));
    return r;
}
SPU__AI __m128i spu__frest_sse(__m128i A) {
    const __m128i idx = _mm_and_si128(_mm_srli_epi32(A, 18), _mm_set1_epi32(0x1F));
#if defined(__AVX2__)
    const __m128i fr = _mm_i32gather_epi32((const int*)spu_frest_fraction_lut, idx, 4);
#elif defined(__SSE4_1__)
    const __m128i fr = spu__lut4_u32_sse(spu_frest_fraction_lut, idx);
#else
    const __m128i ib = _mm_shuffle_epi8(idx, _mm_load_si128((const __m128i*)spu__t_idx_bcast));
    const __m128i sel = _mm_cmpeq_epi8(_mm_and_si128(ib, _mm_set1_epi8(0x10)), _mm_set1_epi8(0x10));
    const __m128i fr = spu__bytes_to_u32_sse(
        spu__tbl32_byte_sse(spu__t_frest_b0, ib, sel),
        spu__tbl32_byte_sse(spu__t_frest_b1, ib, sel),
        spu__tbl32_byte_sse(spu__t_frest_b2, ib, sel));
#endif
    const __m128i sign = _mm_and_si128(A, _mm_set1_epi32((int)0x80000000u));
    const __m128i ex = _mm_and_si128(_mm_srli_epi32(A, 23), _mm_set1_epi32(0xFF));
#if defined(__SSE4_1__)
    /* max(253, ex) - ex = 253-ex for ex<=253 and 0 for ex=254/255. */
    const __m128i rexp = _mm_sub_epi32(_mm_max_epu32(ex, _mm_set1_epi32(253)), ex);
#else
    const __m128i big = _mm_cmpgt_epi32(ex, _mm_set1_epi32(252));
    const __m128i rexp = _mm_andnot_si128(big, _mm_sub_epi32(_mm_set1_epi32(253), ex));
#endif
    const __m128i norm = _mm_or_si128(sign, _mm_or_si128(_mm_slli_epi32(rexp, 23), fr));
    const __m128i z = _mm_cmpeq_epi32(ex, _mm_setzero_si128());
    return spu__vsel(norm, _mm_or_si128(sign, _mm_set1_epi32(0x7FFFFFFF)), z);
}
SPU__AI __m128i spu__frsqest_sse(__m128i A) {
    const __m128i idx = _mm_and_si128(_mm_srli_epi32(A, 18), _mm_set1_epi32(0x3F));
#if defined(__AVX2__)
    const __m128i fr = _mm_i32gather_epi32((const int*)spu_frsqest_fraction_lut, idx, 4);
#elif defined(__SSE4_1__)
    const __m128i fr = spu__lut4_u32_sse(spu_frsqest_fraction_lut, idx);
#else
    const __m128i ib = _mm_shuffle_epi8(idx, _mm_load_si128((const __m128i*)spu__t_idx_bcast));
    const __m128i m4 = _mm_cmpeq_epi8(_mm_and_si128(ib, _mm_set1_epi8(0x10)), _mm_set1_epi8(0x10));
    const __m128i m5 = _mm_cmpeq_epi8(_mm_and_si128(ib, _mm_set1_epi8(0x20)), _mm_set1_epi8(0x20));
    const __m128i fr = spu__bytes_to_u32_sse(
        spu__tbl64_byte_sse(spu__t_frsqest_b0, ib, m4, m5),
        spu__tbl64_byte_sse(spu__t_frsqest_b1, ib, m4, m5),
        spu__tbl64_byte_sse(spu__t_frsqest_b2, ib, m4, m5));
#endif
    const __m128i ex = _mm_and_si128(_mm_srli_epi32(A, 23), _mm_set1_epi32(0xFF));
    __m128i rexp = _mm_sub_epi32(_mm_set1_epi32(190),
        _mm_srli_epi32(_mm_add_epi32(ex, _mm_set1_epi32(1)), 1));
    rexp = spu__vsel(rexp, _mm_set1_epi32(0xFF), _mm_cmpeq_epi32(ex, _mm_setzero_si128()));
    return _mm_or_si128(_mm_slli_epi32(rexp, 23), fr);
}
#elif SPU__NEON
SPU__AI uint8x16_t spu__tbl32_byte_neon(const uint8_t* t, uint8x16_t ib) {
    uint8x16x2_t tab; tab.val[0] = vld1q_u8(t); tab.val[1] = vld1q_u8(t + 16);
    return vqtbl2q_u8(tab, ib);
}
SPU__AI uint8x16_t spu__tbl64_byte_neon(const uint8_t* t, uint8x16_t ib) {
    uint8x16x4_t tab;
    tab.val[0] = vld1q_u8(t); tab.val[1] = vld1q_u8(t + 16);
    tab.val[2] = vld1q_u8(t + 32); tab.val[3] = vld1q_u8(t + 48);
    return vqtbl4q_u8(tab, ib);
}
SPU__AI uint32x4_t spu__frest_neon(uint32x4_t A) {
    const uint32x4_t idx = vandq_u32(vshrq_n_u32(A, 18), vdupq_n_u32(0x1F));
    const uint8x16_t ib = vqtbl1q_u8(vreinterpretq_u8_u32(idx), vld1q_u8(spu__t_idx_bcast));
    uint32x4_t r = vandq_u32(vreinterpretq_u32_u8(spu__tbl32_byte_neon(spu__t_frest_b0, ib)), vdupq_n_u32(0x000000FF));
    r = vorrq_u32(r, vandq_u32(vreinterpretq_u32_u8(spu__tbl32_byte_neon(spu__t_frest_b1, ib)), vdupq_n_u32(0x0000FF00)));
    r = vorrq_u32(r, vandq_u32(vreinterpretq_u32_u8(spu__tbl32_byte_neon(spu__t_frest_b2, ib)), vdupq_n_u32(0x00FF0000)));
    const uint32x4_t sign = vandq_u32(A, vdupq_n_u32(0x80000000u));
    const uint32x4_t ex = vandq_u32(vshrq_n_u32(A, 23), vdupq_n_u32(0xFF));
    const uint32x4_t big = vcgtq_s32(vreinterpretq_s32_u32(ex), vdupq_n_s32(252));
    const uint32x4_t rexp = vbicq_u32(vsubq_u32(vdupq_n_u32(253), ex), big);
    const uint32x4_t norm = vorrq_u32(sign, vorrq_u32(vshlq_n_u32(rexp, 23), r));
    return vbslq_u32(vceqq_u32(ex, vdupq_n_u32(0)), vorrq_u32(sign, vdupq_n_u32(0x7FFFFFFF)), norm);
}
SPU__AI uint32x4_t spu__frsqest_neon(uint32x4_t A) {
    const uint32x4_t idx = vandq_u32(vshrq_n_u32(A, 18), vdupq_n_u32(0x3F));
    const uint8x16_t ib = vqtbl1q_u8(vreinterpretq_u8_u32(idx), vld1q_u8(spu__t_idx_bcast));
    uint32x4_t r = vandq_u32(vreinterpretq_u32_u8(spu__tbl64_byte_neon(spu__t_frsqest_b0, ib)), vdupq_n_u32(0x000000FF));
    r = vorrq_u32(r, vandq_u32(vreinterpretq_u32_u8(spu__tbl64_byte_neon(spu__t_frsqest_b1, ib)), vdupq_n_u32(0x0000FF00)));
    r = vorrq_u32(r, vandq_u32(vreinterpretq_u32_u8(spu__tbl64_byte_neon(spu__t_frsqest_b2, ib)), vdupq_n_u32(0x00FF0000)));
    const uint32x4_t ex = vandq_u32(vshrq_n_u32(A, 23), vdupq_n_u32(0xFF));
    uint32x4_t rexp = vsubq_u32(vdupq_n_u32(190),
        vshrq_n_u32(vaddq_u32(ex, vdupq_n_u32(1)), 1));
    rexp = vbslq_u32(vceqq_u32(ex, vdupq_n_u32(0)), vdupq_n_u32(0xFF), rexp);
    return vorrq_u32(vshlq_n_u32(rexp, 23), r);
}
#endif
#endif /* SPU__SIMD || SPU__NEON */
SPU__AI u128 spu_frsqest(u128 a) {
#if SPU__NEON
    return spu__nst_u32(spu__frsqest_neon(spu__nld_u32(a)));
#elif SPU__SIMD
    return spu__st128(spu__frsqest_sse(spu__ld128(a)));
#else
    u128 r;
    for (int i = 0; i < 4; i++) {
        const uint32_t bits = a._u32[i];
        const uint32_t exp = (bits >> 23) & 0xFFu;
        const uint32_t frac_idx = (bits >> 18) & 0x3Fu;
        const uint32_t rexp = (exp == 0u) ? 0xFFu : (190u - (exp + 1u) / 2u);
        const uint32_t fraction = spu_frsqest_fraction_lut[frac_idx];
        r._u32[i] = (rexp << 23) | (fraction & 0x7FFFFFu);
    }
    return r;
#endif
}
/* frest: reciprocal estimate (refined by the following spu_fi Newton step).
 * Full-precision 1/x is exact after fi and >= HW-estimate accuracy. */
SPU__AI u128 spu_frest(u128 a) {
#if SPU__NEON
    return spu__nst_u32(spu__frest_neon(spu__nld_u32(a)));
#elif SPU__SIMD
    return spu__st128(spu__frest_sse(spu__ld128(a)));
#else
    u128 r;
    for (int i = 0; i < 4; i++) {
        const uint32_t bits = a._u32[i];
        const uint32_t sign = bits & 0x80000000u;
        const uint32_t exp  = (bits >> 23) & 0xFFu;
        const uint32_t frac_idx = (bits >> 18) & 0x1Fu;
        const uint32_t big = (uint32_t)-(int32_t)(exp >= 253u);
        const uint32_t rexp = (~big) & (253u - exp);
        const uint32_t fraction = spu_frest_fraction_lut[frac_idx];
        const uint32_t norm = sign | (rexp << 23) | (fraction & 0x7FFFFFu);
        /* exp == 0: zero or denormal operand -> sign|0x7FFFFFFF (ISA p.215). */
        const uint32_t z = (uint32_t)-(int32_t)(exp == 0u);
        r._u32[i] = (norm & ~z) | ((sign | 0x7FFFFFFFu) & z);
    }
    return r;
#endif
}

/* ---- Phase 3: sign extension ----
 * LE host: low sub-lane = _u8[2i] / _s16[2i] / _s32[2i] (the byte/half/word
 * at the *lower* storage address). Same caveat as the mpy family. */
#if SPU__NEON
SPU__AI u128 spu_xsbh(u128 a) {
    const int16x8_t A = spu__nld_s16(a);
    return spu__nst_u16(vreinterpretq_u16_s16(vshrq_n_s16(vshlq_n_s16(A, 8), 8)));
}
SPU__AI u128 spu_xshw(u128 a) {
    const int32x4_t A = spu__nld_s32(a);
    return spu__nst_s32(vshrq_n_s32(vshlq_n_s32(A, 16), 16));
}
/* xswd: rt.doubleword[d] = sign_extend_64(ra.word[2d+1]) -- the ODD word of
 * each doubleword, because that is the low half in big-endian order. */
SPU__AI u128 spu_xswd(u128 a) {
    const int32x4_t A = spu__nld_s32(a);
    const int32x2_t odd = vget_low_s32(vuzp2q_s32(A, A));
    const int32x4_t v = vcombine_s32(odd, odd);
    const int32x4_t sg = vshrq_n_s32(v, 31);
    return spu__nst_s32(vzip1q_s32(sg, v));
}
#elif SPU__SSE2
SPU__AI u128 spu_xsbh(u128 a) { return spu__st128(_mm_srai_epi16(_mm_slli_epi16(spu__ld128(a), 8), 8)); }
SPU__AI u128 spu_xshw(u128 a) { return spu__st128(_mm_srai_epi32(_mm_slli_epi32(spu__ld128(a), 16), 16)); }
/* xswd: rt.doubleword[d] = sign_extend_64(ra.word[2d+1]) -- the ODD word of
 * each doubleword, because that is the low half in big-endian order. */
SPU__AI u128 spu_xswd(u128 a) {
    const __m128i A = spu__ld128(a);
    const __m128i v = _mm_shuffle_epi32(A, _MM_SHUFFLE(3, 3, 1, 1));
    const __m128i sg = _mm_srai_epi32(v, 31);
    const __m128i lo = _mm_unpacklo_epi32(sg, v);
    const __m128i hi = _mm_unpackhi_epi32(sg, v);
    return spu__st128(_mm_unpacklo_epi64(lo, hi));
}
#else
SPU__AI u128 spu_xsbh(u128 a) { u128 r; for(int i=0;i<8;i++) r._s16[i] = (int8_t)a._u8[2*i]; return r; }
SPU__AI u128 spu_xshw(u128 a) { u128 r; for(int i=0;i<4;i++) r._s32[i] = (int16_t)a._s16[2*i]; return r; }
SPU__AI u128 spu_xswd(u128 a) {
    u128 r;
    for (int d = 0; d < 2; d++) {
        const int32_t v = (int32_t)a._u32[2*d + 1];
        r._u32[2*d]     = (uint32_t)(v >> 31);
        r._u32[2*d + 1] = (uint32_t)v;
    }
    return r;
}
#endif

/* ---- Phase 3: OR across ---- */
#if SPU__NEON
SPU__AI u128 spu_orx(u128 a) {
    const uint32x4_t A = spu__nld_u32(a);
    const uint32x2_t t = vorr_u32(vget_low_u32(A), vget_high_u32(A));
    const uint32x2_t u = vorr_u32(t, vrev64_u32(t));
    return spu_pref_u32(vget_lane_u32(u, 0));
}
#elif SPU__SSE2
SPU__AI u128 spu_orx(u128 a) {
    const __m128i A = spu__ld128(a);
    __m128i t = _mm_or_si128(A, _mm_shuffle_epi32(A, _MM_SHUFFLE(1, 0, 3, 2)));
    t = _mm_or_si128(t, _mm_shuffle_epi32(t, _MM_SHUFFLE(2, 3, 0, 1)));
    /* Keep lane 0 in the vector domain (preferred word only, rest zero).
     * A memory-operand pand beats pxor+pblendw on SSE4.1 (one uop, no zero reg). */
    return spu__st128(_mm_and_si128(t, _mm_set_epi32(0, 0, 0, -1)));
}
#else
SPU__AI u128 spu_orx(u128 a) {
    return spu_pref_u32(a._u32[0] | a._u32[1] | a._u32[2] | a._u32[3]);
}
#endif

/* ---- Phase 3: form-select mask from bits ---- */
SPU__AI uint32_t spu__expand_nibble(uint32_t n) {
    /* bit i of the low nibble -> 0xFF in byte i */
    uint32_t x = (n & 0xFu) * 0x00204081u;
    x &= 0x01010101u;
    return x * 0xFFu;
}
#if SPU__NEON
SPU__AI u128 spu_fsm(u128 a) {
    const uint32x4_t bits = vld1q_u32(spu__t_fsm_bits);
    const uint32x4_t v = vandq_u32(vdupq_n_u32(spu__w0(a)), bits);
    return spu__nst_u32(vceqq_u32(v, bits));
}
SPU__AI u128 spu_fsmh(u128 a) {
    const uint16x8_t bits = vld1q_u16(spu__t_fsmh_bits);
    const uint16x8_t m = vreinterpretq_u16_u8(vdupq_n_u8((uint8_t)(spu__w0(a) & 0xFFu)));
    return spu__nst_u16(vceqq_u16(vandq_u16(m, bits), bits));
}
SPU__AI u128 spu__fsmb_u32(uint32_t v) {
    const uint8x16_t b0 = vdupq_n_u8((uint8_t)v);
    const uint8x16_t b1 = vdupq_n_u8((uint8_t)(v >> 8));
    const uint8x16_t m = vcombine_u8(vget_low_u8(b1), vget_low_u8(b0));
    const uint8x16_t bits = vld1q_u8(spu__t_fsmb_bits);
    return spu__nst_u8(vceqq_u8(vandq_u8(m, bits), bits));
}
SPU__AI u128 spu_fsmb(u128 a) { return spu__fsmb_u32(a._u32[0]); }
SPU__AI u128 spu_fsmbi(int32_t imm) { return spu__fsmb_u32((uint32_t)imm & 0xFFFFu); }
#elif SPU__SIMD
SPU__AI u128 spu_fsm(u128 a) {
    const __m128i A = spu__ld128(a);
    const __m128i bits = _mm_setr_epi32(8, 4, 2, 1);
    const __m128i v = _mm_and_si128(_mm_shuffle_epi32(A, 0), bits);
    return spu__st128(_mm_cmpeq_epi32(v, bits));
}
SPU__AI u128 spu_fsmh(u128 a) {
    const __m128i A = spu__ld128(a);
    const __m128i bits = _mm_setr_epi16(0x40,0x80, 0x10,0x20, 0x04,0x08, 0x01,0x02);
    const __m128i m = _mm_shuffle_epi8(A, _mm_set1_epi16(0x0000));
    return spu__st128(_mm_cmpeq_epi16(_mm_and_si128(m, bits), bits));
}
SPU__AI u128 spu__fsmb_u32(uint32_t v) {
    const __m128i m = _mm_shuffle_epi8(_mm_cvtsi32_si128((int)v),
        _mm_setr_epi8(1,1,1,1, 1,1,1,1, 0,0,0,0, 0,0,0,0));
    const __m128i bits = _mm_setr_epi8(0x10,0x20,0x40,(char)0x80, 0x01,0x02,0x04,0x08,
                                       0x10,0x20,0x40,(char)0x80, 0x01,0x02,0x04,0x08);
    return spu__st128(_mm_cmpeq_epi8(_mm_and_si128(m, bits), bits));
}
SPU__AI u128 spu_fsmb(u128 a) {
    const __m128i A = spu__ld128(a);
    const __m128i m = _mm_shuffle_epi8(A, _mm_setr_epi8(1,1,1,1, 1,1,1,1, 0,0,0,0, 0,0,0,0));
    const __m128i bits = _mm_setr_epi8(0x10,0x20,0x40,(char)0x80, 0x01,0x02,0x04,0x08,
                                       0x10,0x20,0x40,(char)0x80, 0x01,0x02,0x04,0x08);
    return spu__st128(_mm_cmpeq_epi8(_mm_and_si128(m, bits), bits));
}
SPU__AI u128 spu_fsmbi(int32_t imm) { return spu__fsmb_u32((uint32_t)imm & 0xFFFFu); }
#elif SPU__SSE2
SPU__AI u128 spu_fsm(u128 a) {
    const __m128i A = spu__ld128(a);
    const __m128i bits = _mm_setr_epi32(8, 4, 2, 1);
    const __m128i v = _mm_and_si128(_mm_shuffle_epi32(A, 0), bits);
    return spu__st128(_mm_cmpeq_epi32(v, bits));
}
SPU__AI u128 spu_fsmh(u128 a) {
    const __m128i A = spu__ld128(a);
    const __m128i bits = _mm_setr_epi16(0x40,0x80, 0x10,0x20, 0x04,0x08, 0x01,0x02);
    /* Broadcast host byte 0 of word 0 to all 16 bytes without pshufb. */
    __m128i m = _mm_shufflelo_epi16(A, _MM_SHUFFLE(0, 0, 0, 0));
    m = _mm_and_si128(m, _mm_set1_epi16(0x00FF));
    m = _mm_mullo_epi16(m, _mm_set1_epi16(0x0101));
    m = _mm_shuffle_epi32(m, 0);
    return spu__st128(_mm_cmpeq_epi16(_mm_and_si128(m, bits), bits));
}
/* m = [word0.byte1 x8, word0.byte0 x8], same byte selection as the pshufb
 * control [1 x8, 0 x8]. */
SPU__AI __m128i spu__fsmb_m_sse2(__m128i X) {
    const __m128i b1 = _mm_and_si128(_mm_srli_epi32(X, 8), _mm_set1_epi32(0xFF));
    const __m128i b0 = _mm_and_si128(X, _mm_set1_epi32(0xFF));
    const __m128i r1 = _mm_shufflelo_epi16(
        _mm_mullo_epi16(b1, _mm_set1_epi16(0x0101)), _MM_SHUFFLE(0, 0, 0, 0));
    const __m128i r0 = _mm_shufflelo_epi16(
        _mm_mullo_epi16(b0, _mm_set1_epi16(0x0101)), _MM_SHUFFLE(0, 0, 0, 0));
    return _mm_unpacklo_epi64(r1, r0);
}
SPU__AI u128 spu__fsmb_sse2(__m128i X) {
    const __m128i m = spu__fsmb_m_sse2(X);
    const __m128i bits = _mm_setr_epi8(0x10,0x20,0x40,(char)0x80, 0x01,0x02,0x04,0x08,
                                       0x10,0x20,0x40,(char)0x80, 0x01,0x02,0x04,0x08);
    return spu__st128(_mm_cmpeq_epi8(_mm_and_si128(m, bits), bits));
}
SPU__AI u128 spu__fsmb_u32(uint32_t v) {
    return spu__fsmb_sse2(_mm_cvtsi32_si128((int)v));
}
SPU__AI u128 spu_fsmb(u128 a) { return spu__fsmb_sse2(spu__ld128(a)); }
SPU__AI u128 spu_fsmbi(int32_t imm) { return spu__fsmb_u32((uint32_t)imm & 0xFFFFu); }
#else
SPU__AI u128 spu_fsm(u128 a) {
    const uint32_t v = a._u32[0] & 0xFu;
    u128 r;
    r._u32[0] = 0u - ((v >> 3) & 1u);
    r._u32[1] = 0u - ((v >> 2) & 1u);
    r._u32[2] = 0u - ((v >> 1) & 1u);
    r._u32[3] = 0u - (v & 1u);
    return r;
}
SPU__AI u128 spu_fsmh(u128 a) {
    const uint32_t v = a._u32[0] & 0xFFu;
    u128 r;
    for (int i = 0; i < 8; i++)
        r._u16[i ^ 1] = (uint16_t)(0u - ((v >> (7 - i)) & 1u));
    return r;
}
SPU__AI u128 spu__fsmb_u32(uint32_t v) {
    u128 r;
    r._u32[0] = spu__expand_nibble(v >> 12);
    r._u32[1] = spu__expand_nibble(v >> 8);
    r._u32[2] = spu__expand_nibble(v >> 4);
    r._u32[3] = spu__expand_nibble(v);
    return r;
}
SPU__AI u128 spu_fsmb(u128 a) { return spu__fsmb_u32(a._u32[0]); }
SPU__AI u128 spu_fsmbi(int32_t imm) { return spu__fsmb_u32((uint32_t)imm & 0xFFFFu); }
#endif

/* ---- Phase 3: constant generators (insertion shuffle patterns) ---- */
SPU__AI u128 spu_cbd_pos_ref(int pos) {
    u128 r; for(int t=0;t<16;t++) r._u8[SPU_W(t)] = (uint8_t)(0x10 + t);
    r._u8[SPU_W(pos & 0xF)] = 0x03;                 /* a's preferred byte = SPU byte 3 */
    return r;
}
SPU__AI u128 spu_cbd_pos(int pos){ return spu__ldtbl(spu__t_cbd[pos&0xF]); }
SPU__AI u128 spu_chd_pos_ref(int pos) {
    u128 r; for(int t=0;t<16;t++) r._u8[SPU_W(t)] = (uint8_t)(0x10 + t);
    int p = (pos & 0xF) & ~1;                       /* SPU halfword byte positions p, p+1 */
    r._u8[SPU_W(p)]   = 0x02;                        /* a SPU byte 2 (hi byte of preferred hw) */
    r._u8[SPU_W(p+1)] = 0x03;                        /* a SPU byte 3 (lo byte) */
    return r;
}
SPU__AI u128 spu_chd_pos(int pos){ return spu__ldtbl(spu__t_chd[pos&0xF]); }
SPU__AI u128 spu_cwd_pos_ref(int pos) {
    u128 r; for(int t=0;t<16;t++) r._u8[SPU_W(t)] = (uint8_t)(0x10 + t);
    int p = (pos & 0xF) & ~3;
    for(int k=0;k<4;k++) r._u8[SPU_W(p+k)] = (uint8_t)k;   /* a SPU bytes 0..3 (preferred word) */
    return r;
}
SPU__AI u128 spu_cwd_pos(int pos){ return spu__ldtbl(spu__t_cwd[pos&0xF]); }
SPU__AI u128 spu_cdd_pos_ref(int pos) {
    u128 r; for(int t=0;t<16;t++) r._u8[SPU_W(t)] = (uint8_t)(0x10 + t);
    int p = (pos & 0xF) & ~7;
    for(int k=0;k<8;k++) r._u8[SPU_W(p+k)] = (uint8_t)k;   /* a SPU bytes 0..7 (preferred dword) */
    return r;
}
SPU__AI u128 spu_cdd_pos(int pos){ return spu__ldtbl(spu__t_cdd[pos&0xF]); }
SPU__AI u128 spu_cbd(u128 a, int i7){ return spu_cbd_pos((int)(spu__w0(a) + (uint32_t)i7)); }
SPU__AI u128 spu_chd(u128 a, int i7){ return spu_chd_pos((int)(spu__w0(a) + (uint32_t)i7)); }
SPU__AI u128 spu_cwd(u128 a, int i7){ return spu_cwd_pos((int)(spu__w0(a) + (uint32_t)i7)); }
SPU__AI u128 spu_cdd(u128 a, int i7){ return spu_cdd_pos((int)(spu__w0(a) + (uint32_t)i7)); }
SPU__AI u128 spu_cbx(u128 a, u128 b){ return spu_cbd_pos((int)(spu__w0(a) + spu__w0(b))); }
SPU__AI u128 spu_chx(u128 a, u128 b){ return spu_chd_pos((int)(spu__w0(a) + spu__w0(b))); }
SPU__AI u128 spu_cwx(u128 a, u128 b){ return spu_cwd_pos((int)(spu__w0(a) + spu__w0(b))); }
SPU__AI u128 spu_cdx(u128 a, u128 b){ return spu_cdd_pos((int)(spu__w0(a) + spu__w0(b))); }

/* ---- Phase 3: rotate-and-mask family ---- */
#if SPU__NEON
SPU__AI u128 spu_rotm(u128 a, u128 b) {
    const uint32x4_t A = spu__nld_u32(a), B = spu__nld_u32(b);
    const uint32x4_t n = vandq_u32(vsubq_u32(vdupq_n_u32(0), B), vdupq_n_u32(0x3F));
    return spu__nst_u32(vshlq_u32(A, vreinterpretq_s32_u32(vsubq_u32(vdupq_n_u32(0), n))));
}
SPU__AI u128 spu_rotma(u128 a, u128 b) {
    const int32x4_t A = spu__nld_s32(a);
    const uint32x4_t B = spu__nld_u32(b);
    const uint32x4_t n = vandq_u32(vsubq_u32(vdupq_n_u32(0), B), vdupq_n_u32(0x3F));
    return spu__nst_s32(vshlq_s32(A, vreinterpretq_s32_u32(vsubq_u32(vdupq_n_u32(0), n))));
}
#elif defined(__AVX2__)
SPU__AI u128 spu_rotm(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    const __m128i n = _mm_and_si128(_mm_sub_epi32(_mm_setzero_si128(), B), _mm_set1_epi32(0x3F));
    return spu__st128(_mm_srlv_epi32(A, n));
}
SPU__AI u128 spu_rotma(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    const __m128i n = _mm_and_si128(_mm_sub_epi32(_mm_setzero_si128(), B), _mm_set1_epi32(0x3F));
    return spu__st128(_mm_srav_epi32(A, n));
}
#elif SPU__SIMD
SPU__AI u128 spu_rotm(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    const __m128i n = _mm_and_si128(_mm_sub_epi32(_mm_setzero_si128(), B), _mm_set1_epi32(0x3F));
    return spu__st128(spu__vshr32_sse(A, n));
}
SPU__AI u128 spu_rotma(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    const __m128i n = _mm_and_si128(_mm_sub_epi32(_mm_setzero_si128(), B), _mm_set1_epi32(0x3F));
    return spu__st128(spu__vsra32_sse(A, n));
}
#else
SPU__AI u128 spu_rotm(u128 a, u128 b) {
    u128 r;
    r._u32[0] = spu__shr32(a._u32[0], (uint32_t)(0u - b._u32[0]));
    r._u32[1] = spu__shr32(a._u32[1], (uint32_t)(0u - b._u32[1]));
    r._u32[2] = spu__shr32(a._u32[2], (uint32_t)(0u - b._u32[2]));
    r._u32[3] = spu__shr32(a._u32[3], (uint32_t)(0u - b._u32[3]));
    return r;
}
SPU__AI u128 spu_rotma(u128 a, u128 b) {
    u128 r;
    r._u32[0] = spu__sra32(a._u32[0], (uint32_t)(0u - b._u32[0]));
    r._u32[1] = spu__sra32(a._u32[1], (uint32_t)(0u - b._u32[1]));
    r._u32[2] = spu__sra32(a._u32[2], (uint32_t)(0u - b._u32[2]));
    r._u32[3] = spu__sra32(a._u32[3], (uint32_t)(0u - b._u32[3]));
    return r;
}
#endif
#if SPU__NEON
SPU__AI u128 spu_rothm(u128 a, u128 b) {
    const uint16x8_t A = spu__nld_u16(a), B = spu__nld_u16(b);
    const uint16x8_t sh = vandq_u16(vsubq_u16(vdupq_n_u16(0), B), vdupq_n_u16(0x1F));
    return spu__nst_u16(vshlq_u16(A, vreinterpretq_s16_u16(vsubq_u16(vdupq_n_u16(0), sh))));
}
SPU__AI u128 spu_rothma(u128 a, u128 b) {
    const int16x8_t A = spu__nld_s16(a);
    const uint16x8_t B = spu__nld_u16(b);
    const uint16x8_t sh = vandq_u16(vsubq_u16(vdupq_n_u16(0), B), vdupq_n_u16(0x1F));
    return spu__nst_s16(vshlq_s16(A, vreinterpretq_s16_u16(vsubq_u16(vdupq_n_u16(0), sh))));
}
#elif SPU__SSE2 && !SPU__SIMD
SPU__AI u128 spu_rothm(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    const __m128i n = _mm_sub_epi16(_mm_setzero_si128(), B);
    return spu__st128(spu__vshr16_sse2(A, n));
}
SPU__AI u128 spu_rothma(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    const __m128i n = _mm_sub_epi16(_mm_setzero_si128(), B);
    return spu__st128(spu__vsra16_sse2(A, n));
}
#elif SPU__SIMD
SPU__AI u128 spu_rothm(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    const __m128i sh = _mm_and_si128(_mm_sub_epi16(_mm_setzero_si128(), B), _mm_set1_epi16(0x1F));
    const __m128i p = spu__pow2_h16(_mm_sub_epi16(_mm_set1_epi16(16), sh));
    __m128i r = _mm_mulhi_epu16(A, p);
    const __m128i z = _mm_cmpeq_epi16(sh, _mm_setzero_si128());
#if defined(__SSE4_1__)
    r = _mm_blendv_epi8(r, A, z);
#else
    r = _mm_or_si128(_mm_andnot_si128(z, r), _mm_and_si128(z, A));
#endif
    return spu__st128(r);
}
SPU__AI u128 spu_rothma(u128 a, u128 b) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b);
    const __m128i sh = _mm_and_si128(_mm_sub_epi16(_mm_setzero_si128(), B), _mm_set1_epi16(0x1F));
    const __m128i p = spu__pow2_h16(_mm_sub_epi16(_mm_set1_epi16(16), sh));
    const __m128i sgn = _mm_srai_epi16(A, 15);
    __m128i r = _mm_sub_epi16(_mm_mulhi_epu16(A, p), _mm_and_si128(sgn, p));
    const __m128i gt = _mm_cmpgt_epi16(sh, _mm_set1_epi16(15));
    const __m128i z = _mm_cmpeq_epi16(sh, _mm_setzero_si128());
#if defined(__SSE4_1__)
    r = _mm_blendv_epi8(r, sgn, gt);
    r = _mm_blendv_epi8(r, A, z);
#else
    r = _mm_or_si128(_mm_andnot_si128(gt, r), _mm_and_si128(gt, sgn));
    r = _mm_or_si128(_mm_andnot_si128(z, r), _mm_and_si128(z, A));
#endif
    return spu__st128(r);
}
#else
SPU__AI uint16_t spu__shr16(uint16_t v, uint32_t sh) {
    sh &= 0x1F;
    const uint16_t mask = (uint16_t)((sh >> 4) - 1u);
    return (uint16_t)((v >> (sh & 15)) & mask);
}
SPU__AI u128 spu_rothm(u128 a, u128 b)  { u128 r; for(int i=0;i<8;i++) { uint32_t sh=(uint32_t)(uint16_t)(0 - b._u16[i]) & 0x1F; r._u16[i]=(sh>15)?0:(uint16_t)(a._u16[i]>>sh); } return r; }
SPU__AI u128 spu_rothma(u128 a, u128 b) { u128 r; for(int i=0;i<8;i++) r._u16[i]=spu__sra16(a._u16[i], (uint32_t)(uint16_t)(0 - b._u16[i])); return r; }
#endif
SPU__AI u128 spu_rothmi(u128 a, int i7) {
#if SPU__NEON
    const int sh = (0 - i7) & 0x1F;
    return spu__nst_u16(vshlq_u16(spu__nld_u16(a), vdupq_n_s16(-sh)));
#elif SPU__SSE2
    return spu__st128(_mm_srl_epi16(spu__ld128(a), _mm_cvtsi32_si128((0 - i7) & 0x1F)));
#else
    u128 r; for(int i=0;i<8;i++) r._u16[i]=spu__shr16(a._u16[i], (uint32_t)(uint16_t)(0 - i7));
    return r;
#endif
}
SPU__AI u128 spu_rotqmby_ref(u128 a, u128 b)   { int sh=(0-(int)(uint32_t)b._u32[0])&0x1F; u128 r=spu_zero(); if(sh>=16) return r; for(int i=0;i<16;i++){ int s=i-sh; if(s>=0) r._u8[SPU_W(i)]=a._u8[SPU_W(s)]; } return r; }
#if SPU__SIMD || SPU__NEON
SPU__AI u128 spu_rotqmby(u128 a, u128 b){ int sh=(0-(int)(uint32_t)b._u32[0])&0x1F; return sh>=16 ? spu_zero() : spu__pshufb(a, spu__t_shr[sh]); }
#elif SPU__SSE2
SPU__AI u128 spu_rotqmby(u128 a, u128 b){ int sh=(0-(int)(uint32_t)b._u32[0])&0x1F; return spu__st128(spu__qshr_bytes_sse2(spu__ld128(a), sh)); }
#else
#define spu_rotqmby spu_rotqmby_ref
#endif
SPU__AI u128 spu_rotqmbybi_ref(u128 a, u128 b) { int sh=(0-((int)(uint32_t)b._u32[0]>>3))&0x1F; u128 r=spu_zero(); if(sh>=16) return r; for(int i=0;i<16;i++){ int s=i-sh; if(s>=0) r._u8[SPU_W(i)]=a._u8[SPU_W(s)]; } return r; }
#if SPU__SIMD || SPU__NEON
SPU__AI u128 spu_rotqmbybi(u128 a, u128 b){ int sh=(0-((int)(uint32_t)b._u32[0]>>3))&0x1F; return sh>=16 ? spu_zero() : spu__pshufb(a, spu__t_shr[sh]); }
#elif SPU__SSE2
SPU__AI u128 spu_rotqmbybi(u128 a, u128 b){ int sh=(0-((int)(uint32_t)b._u32[0]>>3))&0x1F; return spu__st128(spu__qshr_bytes_sse2(spu__ld128(a), sh)); }
#else
#define spu_rotqmbybi spu_rotqmbybi_ref
#endif
SPU__AI u128 spu_rotqmbyi_ref(u128 a, int i7)  { int sh=(0-i7)&0x1F; u128 r=spu_zero(); if(sh>=16) return r; for(int i=0;i<16;i++){ int s=i-sh; if(s>=0) r._u8[SPU_W(i)]=a._u8[SPU_W(s)]; } return r; }
#if SPU__SSE2 && !SPU__SIMD && !SPU__NEON
SPU__AI u128 spu_rotqmbyi(u128 a, int i7) {
    return spu__st128(spu__qshr_bytes_sse2(spu__ld128(a), (0 - i7) & 0x1F));
}
#elif SPU__SIMD || SPU__NEON
SPU__AI u128 spu_rotqmbyi(u128 a, int i7){
    int sh = (0 - i7) & 0x1F;
    if (sh >= 16) return spu_zero();
#if defined(__GNUC__) || defined(__clang__)
    if (__builtin_constant_p(sh) && (sh & 3) == 0) {
#if SPU__NEON
        const uint8x16_t A = spu__nvld(a);
        const uint8x16_t Z = vdupq_n_u8(0);
        const uint8x16_t r = (sh == 0) ? A : (sh == 4) ? vextq_u8(Z, A, 12) : (sh == 8) ? vextq_u8(Z, A, 8) : vextq_u8(Z, A, 4);
        return spu__nvst(r);
#elif SPU__SSE2
        const __m128i A = spu__ld128(a);
        const __m128i r = (sh == 0) ? A : (sh == 4) ? _mm_slli_si128(A, 4) : (sh == 8) ? _mm_slli_si128(A, 8) : _mm_slli_si128(A, 12);
        return spu__st128(r);
#endif
    }
#endif
    return spu__pshufb(a, spu__t_shr[sh]);
}
#else
#define spu_rotqmbyi spu_rotqmbyi_ref
#endif

/* ---- Phase 3: halfword/byte immediate logic ---- */
#if SPU__NEON
SPU__AI u128 spu_andhi(u128 a, int32_t imm) { return spu__nst_u16(vandq_u16(spu__nld_u16(a), vdupq_n_u16((uint16_t)imm))); }
SPU__AI u128 spu_andbi(u128 a, int32_t imm) { return spu__nst_u8(vandq_u8(spu__nvld(a), vdupq_n_u8((uint8_t)imm))); }
SPU__AI u128 spu_orhi(u128 a, int32_t imm)  { return spu__nst_u16(vorrq_u16(spu__nld_u16(a), vdupq_n_u16((uint16_t)imm))); }
SPU__AI u128 spu_orbi(u128 a, int32_t imm)  { return spu__nst_u8(vorrq_u8(spu__nvld(a), vdupq_n_u8((uint8_t)imm))); }
SPU__AI u128 spu_xorhi(u128 a, int32_t imm) { return spu__nst_u16(veorq_u16(spu__nld_u16(a), vdupq_n_u16((uint16_t)imm))); }
#elif SPU__SSE2
SPU__AI u128 spu_andhi(u128 a, int32_t imm) { return spu__st128(_mm_and_si128(spu__ld128(a), _mm_set1_epi16((short)(uint16_t)imm))); }
SPU__AI u128 spu_andbi(u128 a, int32_t imm) { return spu__st128(_mm_and_si128(spu__ld128(a), _mm_set1_epi8((char)(uint8_t)imm))); }
SPU__AI u128 spu_orhi(u128 a, int32_t imm)  { return spu__st128(_mm_or_si128(spu__ld128(a), _mm_set1_epi16((short)(uint16_t)imm))); }
SPU__AI u128 spu_orbi(u128 a, int32_t imm)  { return spu__st128(_mm_or_si128(spu__ld128(a), _mm_set1_epi8((char)(uint8_t)imm))); }
SPU__AI u128 spu_xorhi(u128 a, int32_t imm) { return spu__st128(_mm_xor_si128(spu__ld128(a), _mm_set1_epi16((short)(uint16_t)imm))); }
#else
SPU__AI u128 spu_andhi(u128 a, int32_t imm) { u128 r; uint16_t v=(uint16_t)imm; for(int i=0;i<8;i++) r._u16[i]=a._u16[i]&v; return r; }
SPU__AI u128 spu_andbi(u128 a, int32_t imm) { u128 r; uint8_t  v=(uint8_t)imm;  for(int i=0;i<16;i++) r._u8[i]=a._u8[i]&v;   return r; }
SPU__AI u128 spu_orhi(u128 a, int32_t imm)  { u128 r; uint16_t v=(uint16_t)imm; for(int i=0;i<8;i++) r._u16[i]=a._u16[i]|v; return r; }
SPU__AI u128 spu_orbi(u128 a, int32_t imm)  { u128 r; uint8_t  v=(uint8_t)imm;  for(int i=0;i<16;i++) r._u8[i]=a._u8[i]|v;   return r; }
SPU__AI u128 spu_xorhi(u128 a, int32_t imm) { u128 r; uint16_t v=(uint16_t)imm; for(int i=0;i<8;i++) r._u16[i]=a._u16[i]^v; return r; }
#endif

/* ---- Phase 3: borrow-generate extended ---- */
#if SPU__NEON
SPU__AI u128 spu_bgx(u128 a, u128 b, u128 t) {
    const uint32x4_t A = spu__nld_u32(a), B = spu__nld_u32(b), T = spu__nld_u32(t);
    const uint32x4_t na = vmvnq_u32(A);
    const uint32x4_t one = vdupq_n_u32(1);
    const uint32x4_t s1 = vaddq_u32(na, B);
    const uint32x4_t c1 = spu__ncarry1(na, s1);
    const uint32x4_t s2 = vaddq_u32(s1, vandq_u32(T, one));
    const uint32x4_t c2 = spu__ncarry1(s1, s2);
    return spu__nst_u32(vorrq_u32(c1, c2));
}
#elif SPU__SSE2
SPU__AI u128 spu_bgx(u128 a, u128 b, u128 t) {
    const __m128i A = spu__ld128(a), B = spu__ld128(b), T = spu__ld128(t);
    const __m128i na = _mm_xor_si128(A, _mm_set1_epi32(-1));
    const __m128i one = _mm_set1_epi32(1);
    const __m128i s1 = _mm_add_epi32(na, B);
    const __m128i c1 = spu__carry1(na, s1);
    const __m128i s2 = _mm_add_epi32(s1, _mm_and_si128(T, one));
    const __m128i c2 = spu__carry1(s1, s2);
    return spu__st128(_mm_or_si128(c1, c2));
}
#else
SPU__AI u128 spu_bgx(u128 a, u128 b, u128 t) {
    u128 r;
    for(int i=0;i<4;i++) {
        uint64_t s = (uint64_t)b._u32[i] + (uint64_t)(~a._u32[i]) + (uint64_t)(t._u32[i]&1);
        r._u32[i] = (uint32_t)(s >> 32);
    }
    return r;
}
#endif

/* ---- Phase 3: mfspr stub ---- */
SPU__AI u128 spu_mfspr(u128 a) { (void)a; return spu_zero(); }

/* ---- immediate loaders ---- */
SPU__AI u128 spu_il(int32_t imm)   { return spu_splat_u32((uint32_t)imm); }
SPU__AI u128 spu_ila(uint32_t i18) { return spu_splat_u32(i18 & 0x3FFFF); }
SPU__AI u128 spu_ilh(uint16_t imm) { return spu_splat_u16(imm); }
SPU__AI u128 spu_ilhu(uint16_t imm){ return spu_splat_u32((uint32_t)imm << 16); }
SPU__AI u128 spu_iohl(u128 a, uint16_t imm) {
#if SPU__NEON
    return spu__nst_u32(vorrq_u32(spu__nld_u32(a), vdupq_n_u32((uint32_t)imm)));
#elif SPU__SSE2
    return spu__st128(_mm_or_si128(spu__ld128(a), _mm_set1_epi32((int)(uint32_t)imm)));
#else
    u128 r; for(int i=0;i<4;i++) r._u32[i]=a._u32[i]|(uint32_t)imm; return r;
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* SPU_HELPERS_H */
