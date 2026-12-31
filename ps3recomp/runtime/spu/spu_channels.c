/*
 * ps3recomp - SPU channel + indirect-branch runtime glue
 *
 * Implements the externs the SPU lifter (tools/spu_lifter.py) emits:
 *   - spu_rdch / spu_rchcnt / spu_wrch : SPU channel access. MFC channels are
 *     routed to the DMA engine (spu_dma.h); mailboxes, signal notification,
 *     events and the decrementer use the spu_context channel fields.
 *   - spu_indirect_branch : resolves ctx->pc to a lifted spu_func_* via a
 *     registry that generated code populates by calling spu_recomp_register().
 *
 * The MFC engine state is kept per spu_context here (spu_context.h does not
 * embed one), in a small lazily-populated registry.
 */

#define SPU_CHANNELS_IMPL 1   /* v182b: no inline spu_wrch macro in its own TU (spu_context.h) */
#include "../../libs/video/rsx_getenv_cache.h"   /* cached getenv(): SPU hot paths called getenv per PM run (2026-10-04) */
/* Defined before spu_dma.h: its block-scope extern declaration then keeps this
 * internal linkage, so this TU's hot-path calls still inline. */
#if defined(_MSC_VER) && !defined(__clang__)
#define SPU_CH_ALIGN64 __declspec(align(64))
static inline int spu_ch_load_int(const int* p) { return *(const volatile int*)p; }
static inline void spu_ch_store_int(int* p, int v) { *(volatile int*)p = v; }
static inline uint32_t spu_ch_load_u32(const volatile uint32_t* p) { return *p; }
static inline int spu_ch_load_int_v(const volatile int* p) { return *p; }
static inline long spu_ch_load_long_acq(const volatile long* p) { long v = *p; _ReadWriteBarrier(); return v; }
static inline uint32_t spu_ch_bswap32(uint32_t x) { return _byteswap_ulong(x); }
#else
#define SPU_CH_ALIGN64 __attribute__((aligned(64)))
static inline int spu_ch_load_int(const int* p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
static inline void spu_ch_store_int(int* p, int v) { __atomic_store_n(p, v, __ATOMIC_RELAXED); }
static inline uint32_t spu_ch_load_u32(const volatile uint32_t* p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
static inline int spu_ch_load_int_v(const volatile int* p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
static inline long spu_ch_load_long_acq(const volatile long* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static inline uint32_t spu_ch_bswap32(uint32_t x) { return __builtin_bswap32(x); }
#endif

static int s_spu_fast_runtime = -1;
static __attribute__((noinline)) int spu_fast_runtime_init(void)
{
    const char* e = getenv("PS3_FAST_RUNTIME");
    int v = (e && e[0] && e[0] != '0') ? 1 : 0;
    spu_ch_store_int(&s_spu_fast_runtime, v);
    return v;
}
static inline int spu_fast_runtime(void)
{
    int v = spu_ch_load_int(&s_spu_fast_runtime);
    if (__builtin_expect(v < 0, 0)) v = spu_fast_runtime_init();
    return v;
}
#include "spu_dma.h"
#include "spu_coherency.h" /* lock-line lock + PPU-write coherence bitmap */
/* spu_coherency.c internal: clears ctx's reservation and its bit in ea's stripe
 * mask; caller holds ea's stripe lock. */
#ifdef __cplusplus
extern "C"
#endif
void spu_coh_release_locked(spu_context* ctx, uint32_t ea);
/* Pass-7 combined PUTLLC/PUTLLUC lock tails (spu_coherency.c). */
#ifdef __cplusplus
extern "C" {
#endif
void spu_coh_putllc_unlock(spu_context* ctx, uint32_t ea, int ok);
void spu_coh_putlluc_unlock(spu_context* ctx, uint32_t ea);
#ifdef __cplusplus
}
#endif
#include "spu_helpers.h"   /* spu_splat_u32 / spu_ls_read128 (SMC microstep) */
#include "spu_lockstep.h"
#include "spu_interp.h"    /* spu_lifted_fn / spu_lifted_lookup -- defined below */
#include "spu_laneprof.h"  /* v96a [LANEPROF] */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <setjmp.h>
#define SPU_FASTJMP_DEFINE 1   /* v157: this TU defines spu_fj_set / spu_fj_jump */
#include "spu_fastjmp.h"
#ifndef _WIN32
#include <pthread.h>
#include <sched.h>
#include <time.h>
#endif
#include <xmmintrin.h>
/* Full host store fence without the compiler's stack-memory lock-or form
 * used for __atomic_thread_fence (keeps a stack-memory fence out of the PUT
 * fast paths). Hardware-independent: x86 mfence, ARM64 dmb ish, generic
 * atomic fence elsewhere. */
static inline __attribute__((always_inline)) void spu_seq_cst_fence(void)
{
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    _mm_mfence();
#elif defined(__aarch64__) || defined(_M_ARM64)
#  if defined(_MSC_VER) && !defined(__clang__)
    _ReadWriteBarrier();
    __dmb(0xB);   /* inner shareable full barrier */
#  else
    __asm__ __volatile__("dmb ish" ::: "memory");
#  endif
#else
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}
#if defined(__AVX2__)
#include <immintrin.h>
static inline int spu_line_eq_128(const uint8_t* a, const uint8_t* b)
{
    __m256i d0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(const void*)(a +  0)),
                                  _mm256_loadu_si256((const __m256i*)(const void*)(b +  0)));
    __m256i d1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(const void*)(a + 32)),
                                  _mm256_loadu_si256((const __m256i*)(const void*)(b + 32)));
    __m256i d2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(const void*)(a + 64)),
                                  _mm256_loadu_si256((const __m256i*)(const void*)(b + 64)));
    __m256i d3 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(const void*)(a + 96)),
                                  _mm256_loadu_si256((const __m256i*)(const void*)(b + 96)));
    __m256i any = _mm256_or_si256(_mm256_or_si256(d0, d1), _mm256_or_si256(d2, d3));
    return _mm256_testz_si256(any, any);
}
static inline void spu_line_copy_128(uint8_t* dst, const uint8_t* src)
{
    __m256i v0 = _mm256_loadu_si256((const __m256i*)(const void*)(src +  0));
    __m256i v1 = _mm256_loadu_si256((const __m256i*)(const void*)(src + 32));
    __m256i v2 = _mm256_loadu_si256((const __m256i*)(const void*)(src + 64));
    __m256i v3 = _mm256_loadu_si256((const __m256i*)(const void*)(src + 96));
    _mm256_storeu_si256((__m256i*)(void*)(dst +  0), v0);
    _mm256_storeu_si256((__m256i*)(void*)(dst + 32), v1);
    _mm256_storeu_si256((__m256i*)(void*)(dst + 64), v2);
    _mm256_storeu_si256((__m256i*)(void*)(dst + 96), v3);
}
/* Single read of src, written to both dst1 (LS) and dst2 (resv_line). */
static inline void spu_line_copy_128_x2(uint8_t* dst1, uint8_t* dst2, const uint8_t* src)
{
    __m256i v0 = _mm256_loadu_si256((const __m256i*)(const void*)(src +  0));
    __m256i v1 = _mm256_loadu_si256((const __m256i*)(const void*)(src + 32));
    __m256i v2 = _mm256_loadu_si256((const __m256i*)(const void*)(src + 64));
    __m256i v3 = _mm256_loadu_si256((const __m256i*)(const void*)(src + 96));
    _mm256_storeu_si256((__m256i*)(void*)(dst1 +  0), v0);
    _mm256_storeu_si256((__m256i*)(void*)(dst1 + 32), v1);
    _mm256_storeu_si256((__m256i*)(void*)(dst1 + 64), v2);
    _mm256_storeu_si256((__m256i*)(void*)(dst1 + 96), v3);
    _mm256_storeu_si256((__m256i*)(void*)(dst2 +  0), v0);
    _mm256_storeu_si256((__m256i*)(void*)(dst2 + 32), v1);
    _mm256_storeu_si256((__m256i*)(void*)(dst2 + 64), v2);
    _mm256_storeu_si256((__m256i*)(void*)(dst2 + 96), v3);
}
/* Compare src == snap once; on match, store snap from YMM regs to dst without reloading. */
static inline __attribute__((always_inline)) int spu_line_eq_and_copy_128_if_eq(uint8_t* dst, const uint8_t* src, const uint8_t* snap)
{
    __m256i r0 = _mm256_loadu_si256((const __m256i*)(const void*)(snap +  0));
    __m256i r1 = _mm256_loadu_si256((const __m256i*)(const void*)(snap + 32));
    __m256i r2 = _mm256_loadu_si256((const __m256i*)(const void*)(snap + 64));
    __m256i r3 = _mm256_loadu_si256((const __m256i*)(const void*)(snap + 96));
    __m256i d0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(const void*)(src +  0)), r0);
    __m256i d1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(const void*)(src + 32)), r1);
    __m256i d2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(const void*)(src + 64)), r2);
    __m256i d3 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(const void*)(src + 96)), r3);
    __m256i any = _mm256_or_si256(_mm256_or_si256(d0, d1), _mm256_or_si256(d2, d3));
    if (!_mm256_testz_si256(any, any)) return 0;
    _mm256_storeu_si256((__m256i*)(void*)(dst +  0), r0);
    _mm256_storeu_si256((__m256i*)(void*)(dst + 32), r1);
    _mm256_storeu_si256((__m256i*)(void*)(dst + 64), r2);
    _mm256_storeu_si256((__m256i*)(void*)(dst + 96), r3);
    return 1;
}
/* Fused PUTLLC check: verify mem == snap, and on match compute changed-word mask(ls, snap)
 * reusing the already-loaded snap YMM registers (saves 4x 256-bit loads per PUTLLC). */
static inline __attribute__((always_inline)) uint64_t spu_line_eq_diff32_128(
    const uint8_t* mem, const uint8_t* ls, const uint8_t* snap)
{
    __m256i r0 = _mm256_loadu_si256((const __m256i*)(const void*)(snap +  0));
    __m256i r1 = _mm256_loadu_si256((const __m256i*)(const void*)(snap + 32));
    __m256i r2 = _mm256_loadu_si256((const __m256i*)(const void*)(snap + 64));
    __m256i r3 = _mm256_loadu_si256((const __m256i*)(const void*)(snap + 96));
    __m256i d0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(const void*)(mem +  0)), r0);
    __m256i d1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(const void*)(mem + 32)), r1);
    __m256i d2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(const void*)(mem + 64)), r2);
    __m256i d3 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(const void*)(mem + 96)), r3);
    __m256i any = _mm256_or_si256(_mm256_or_si256(d0, d1), _mm256_or_si256(d2, d3));
    if (!_mm256_testz_si256(any, any)) return 0u;
    uint32_t m0 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(
        _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(ls +  0)), r0)));
    uint32_t m1 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(
        _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(ls + 32)), r1)));
    uint32_t m2 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(
        _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(ls + 64)), r2)));
    uint32_t m3 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(
        _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(ls + 96)), r3)));
    const uint32_t diff = ~(m0 | (m1 << 8) | (m2 << 16) | (m3 << 24));
    return 1ull | ((uint64_t)diff << 1);
}
#elif defined(__SSE2__)
#include <emmintrin.h>
#if defined(__SSE4_1__)
#include <smmintrin.h>
#endif
static inline int spu_line_eq_128(const uint8_t* a, const uint8_t* b)
{
    __m128i x0 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(a +   0)),
                               _mm_loadu_si128((const __m128i*)(const void*)(b +   0)));
    __m128i x1 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(a +  16)),
                               _mm_loadu_si128((const __m128i*)(const void*)(b +  16)));
    __m128i x2 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(a +  32)),
                               _mm_loadu_si128((const __m128i*)(const void*)(b +  32)));
    __m128i x3 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(a +  48)),
                               _mm_loadu_si128((const __m128i*)(const void*)(b +  48)));
    __m128i x4 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(a +  64)),
                               _mm_loadu_si128((const __m128i*)(const void*)(b +  64)));
    __m128i x5 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(a +  80)),
                               _mm_loadu_si128((const __m128i*)(const void*)(b +  80)));
    __m128i x6 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(a +  96)),
                               _mm_loadu_si128((const __m128i*)(const void*)(b +  96)));
    __m128i x7 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(a + 112)),
                               _mm_loadu_si128((const __m128i*)(const void*)(b + 112)));
    __m128i any = _mm_or_si128(
        _mm_or_si128(_mm_or_si128(x0, x1), _mm_or_si128(x2, x3)),
        _mm_or_si128(_mm_or_si128(x4, x5), _mm_or_si128(x6, x7)));
#if defined(__SSE4_1__)
    return _mm_testz_si128(any, any);
#else
    return _mm_movemask_epi8(_mm_cmpeq_epi8(any, _mm_setzero_si128())) == 0xFFFF;
#endif
}
static inline void spu_line_copy_128(uint8_t* dst, const uint8_t* src)
{
    __m128i v0 = _mm_loadu_si128((const __m128i*)(const void*)(src +   0));
    __m128i v1 = _mm_loadu_si128((const __m128i*)(const void*)(src +  16));
    __m128i v2 = _mm_loadu_si128((const __m128i*)(const void*)(src +  32));
    __m128i v3 = _mm_loadu_si128((const __m128i*)(const void*)(src +  48));
    __m128i v4 = _mm_loadu_si128((const __m128i*)(const void*)(src +  64));
    __m128i v5 = _mm_loadu_si128((const __m128i*)(const void*)(src +  80));
    __m128i v6 = _mm_loadu_si128((const __m128i*)(const void*)(src +  96));
    __m128i v7 = _mm_loadu_si128((const __m128i*)(const void*)(src + 112));
    _mm_storeu_si128((__m128i*)(void*)(dst +   0), v0);
    _mm_storeu_si128((__m128i*)(void*)(dst +  16), v1);
    _mm_storeu_si128((__m128i*)(void*)(dst +  32), v2);
    _mm_storeu_si128((__m128i*)(void*)(dst +  48), v3);
    _mm_storeu_si128((__m128i*)(void*)(dst +  64), v4);
    _mm_storeu_si128((__m128i*)(void*)(dst +  80), v5);
    _mm_storeu_si128((__m128i*)(void*)(dst +  96), v6);
    _mm_storeu_si128((__m128i*)(void*)(dst + 112), v7);
}
static inline void spu_line_copy_128_x2(uint8_t* dst1, uint8_t* dst2, const uint8_t* src)
{
    __m128i v0 = _mm_loadu_si128((const __m128i*)(const void*)(src +   0));
    __m128i v1 = _mm_loadu_si128((const __m128i*)(const void*)(src +  16));
    __m128i v2 = _mm_loadu_si128((const __m128i*)(const void*)(src +  32));
    __m128i v3 = _mm_loadu_si128((const __m128i*)(const void*)(src +  48));
    __m128i v4 = _mm_loadu_si128((const __m128i*)(const void*)(src +  64));
    __m128i v5 = _mm_loadu_si128((const __m128i*)(const void*)(src +  80));
    __m128i v6 = _mm_loadu_si128((const __m128i*)(const void*)(src +  96));
    __m128i v7 = _mm_loadu_si128((const __m128i*)(const void*)(src + 112));
    _mm_storeu_si128((__m128i*)(void*)(dst1 +   0), v0);
    _mm_storeu_si128((__m128i*)(void*)(dst1 +  16), v1);
    _mm_storeu_si128((__m128i*)(void*)(dst1 +  32), v2);
    _mm_storeu_si128((__m128i*)(void*)(dst1 +  48), v3);
    _mm_storeu_si128((__m128i*)(void*)(dst1 +  64), v4);
    _mm_storeu_si128((__m128i*)(void*)(dst1 +  80), v5);
    _mm_storeu_si128((__m128i*)(void*)(dst1 +  96), v6);
    _mm_storeu_si128((__m128i*)(void*)(dst1 + 112), v7);
    _mm_storeu_si128((__m128i*)(void*)(dst2 +   0), v0);
    _mm_storeu_si128((__m128i*)(void*)(dst2 +  16), v1);
    _mm_storeu_si128((__m128i*)(void*)(dst2 +  32), v2);
    _mm_storeu_si128((__m128i*)(void*)(dst2 +  48), v3);
    _mm_storeu_si128((__m128i*)(void*)(dst2 +  64), v4);
    _mm_storeu_si128((__m128i*)(void*)(dst2 +  80), v5);
    _mm_storeu_si128((__m128i*)(void*)(dst2 +  96), v6);
    _mm_storeu_si128((__m128i*)(void*)(dst2 + 112), v7);
}
static inline __attribute__((always_inline)) int spu_line_eq_and_copy_128_if_eq(uint8_t* dst, const uint8_t* src, const uint8_t* snap)
{
    __m128i r0 = _mm_loadu_si128((const __m128i*)(const void*)(snap +   0));
    __m128i r1 = _mm_loadu_si128((const __m128i*)(const void*)(snap +  16));
    __m128i r2 = _mm_loadu_si128((const __m128i*)(const void*)(snap +  32));
    __m128i r3 = _mm_loadu_si128((const __m128i*)(const void*)(snap +  48));
    __m128i r4 = _mm_loadu_si128((const __m128i*)(const void*)(snap +  64));
    __m128i r5 = _mm_loadu_si128((const __m128i*)(const void*)(snap +  80));
    __m128i r6 = _mm_loadu_si128((const __m128i*)(const void*)(snap +  96));
    __m128i r7 = _mm_loadu_si128((const __m128i*)(const void*)(snap + 112));
    __m128i x0 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(src +   0)), r0);
    __m128i x1 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(src +  16)), r1);
    __m128i x2 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(src +  32)), r2);
    __m128i x3 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(src +  48)), r3);
    __m128i x4 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(src +  64)), r4);
    __m128i x5 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(src +  80)), r5);
    __m128i x6 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(src +  96)), r6);
    __m128i x7 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(src + 112)), r7);
    __m128i any = _mm_or_si128(
        _mm_or_si128(_mm_or_si128(x0, x1), _mm_or_si128(x2, x3)),
        _mm_or_si128(_mm_or_si128(x4, x5), _mm_or_si128(x6, x7)));
#if defined(__SSE4_1__)
    if (!_mm_testz_si128(any, any)) return 0;
#else
    if (_mm_movemask_epi8(_mm_cmpeq_epi8(any, _mm_setzero_si128())) != 0xFFFF) return 0;
#endif
    _mm_storeu_si128((__m128i*)(void*)(dst +   0), r0);
    _mm_storeu_si128((__m128i*)(void*)(dst +  16), r1);
    _mm_storeu_si128((__m128i*)(void*)(dst +  32), r2);
    _mm_storeu_si128((__m128i*)(void*)(dst +  48), r3);
    _mm_storeu_si128((__m128i*)(void*)(dst +  64), r4);
    _mm_storeu_si128((__m128i*)(void*)(dst +  80), r5);
    _mm_storeu_si128((__m128i*)(void*)(dst +  96), r6);
    _mm_storeu_si128((__m128i*)(void*)(dst + 112), r7);
    return 1;
}
static inline __attribute__((always_inline)) uint64_t spu_line_eq_diff32_128(
    const uint8_t* mem, const uint8_t* ls, const uint8_t* snap)
{
    __m128i r0 = _mm_loadu_si128((const __m128i*)(const void*)(snap +   0));
    __m128i r1 = _mm_loadu_si128((const __m128i*)(const void*)(snap +  16));
    __m128i r2 = _mm_loadu_si128((const __m128i*)(const void*)(snap +  32));
    __m128i r3 = _mm_loadu_si128((const __m128i*)(const void*)(snap +  48));
    __m128i r4 = _mm_loadu_si128((const __m128i*)(const void*)(snap +  64));
    __m128i r5 = _mm_loadu_si128((const __m128i*)(const void*)(snap +  80));
    __m128i r6 = _mm_loadu_si128((const __m128i*)(const void*)(snap +  96));
    __m128i r7 = _mm_loadu_si128((const __m128i*)(const void*)(snap + 112));
    __m128i x0 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(mem +   0)), r0);
    __m128i x1 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(mem +  16)), r1);
    __m128i x2 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(mem +  32)), r2);
    __m128i x3 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(mem +  48)), r3);
    __m128i x4 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(mem +  64)), r4);
    __m128i x5 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(mem +  80)), r5);
    __m128i x6 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(mem +  96)), r6);
    __m128i x7 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(const void*)(mem + 112)), r7);
    __m128i any = _mm_or_si128(
        _mm_or_si128(_mm_or_si128(x0, x1), _mm_or_si128(x2, x3)),
        _mm_or_si128(_mm_or_si128(x4, x5), _mm_or_si128(x6, x7)));
#if defined(__SSE4_1__)
    if (!_mm_testz_si128(any, any)) return 0u;
#else
    if (_mm_movemask_epi8(_mm_cmpeq_epi8(any, _mm_setzero_si128())) != 0xFFFF) return 0u;
#endif
    uint32_t m0 = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_loadu_si128((const __m128i*)(const void*)(ls +   0)), r0)));
    uint32_t m1 = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_loadu_si128((const __m128i*)(const void*)(ls +  16)), r1)));
    uint32_t m2 = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_loadu_si128((const __m128i*)(const void*)(ls +  32)), r2)));
    uint32_t m3 = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_loadu_si128((const __m128i*)(const void*)(ls +  48)), r3)));
    uint32_t m4 = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_loadu_si128((const __m128i*)(const void*)(ls +  64)), r4)));
    uint32_t m5 = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_loadu_si128((const __m128i*)(const void*)(ls +  80)), r5)));
    uint32_t m6 = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_loadu_si128((const __m128i*)(const void*)(ls +  96)), r6)));
    uint32_t m7 = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_loadu_si128((const __m128i*)(const void*)(ls + 112)), r7)));
    const uint32_t diff = ~(m0 | (m1 << 4) | (m2 << 8) | (m3 << 12) | (m4 << 16) | (m5 << 20) | (m6 << 24) | (m7 << 28));
    return 1ull | ((uint64_t)diff << 1);
}
#elif defined(__aarch64__) && !defined(__AARCH64EB__) && \
      (defined(__ARM_NEON) || defined(__ARM_NEON__))
#include <arm_neon.h>
static inline int spu_line_eq_128(const uint8_t* a, const uint8_t* b)
{
    uint8x16_t x0 = veorq_u8(vld1q_u8(a +  0), vld1q_u8(b +  0));
    uint8x16_t x1 = veorq_u8(vld1q_u8(a + 16), vld1q_u8(b + 16));
    uint8x16_t x2 = veorq_u8(vld1q_u8(a + 32), vld1q_u8(b + 32));
    uint8x16_t x3 = veorq_u8(vld1q_u8(a + 48), vld1q_u8(b + 48));
    uint8x16_t x4 = veorq_u8(vld1q_u8(a + 64), vld1q_u8(b + 64));
    uint8x16_t x5 = veorq_u8(vld1q_u8(a + 80), vld1q_u8(b + 80));
    uint8x16_t x6 = veorq_u8(vld1q_u8(a + 96), vld1q_u8(b + 96));
    uint8x16_t x7 = veorq_u8(vld1q_u8(a + 112), vld1q_u8(b + 112));
    uint8x16_t any = vorrq_u8(
        vorrq_u8(vorrq_u8(x0, x1), vorrq_u8(x2, x3)),
        vorrq_u8(vorrq_u8(x4, x5), vorrq_u8(x6, x7)));
    return vmaxvq_u8(any) == 0;
}
static inline void spu_line_copy_128(uint8_t* dst, const uint8_t* src)
{
    uint8x16_t v0 = vld1q_u8(src +   0);
    uint8x16_t v1 = vld1q_u8(src +  16);
    uint8x16_t v2 = vld1q_u8(src +  32);
    uint8x16_t v3 = vld1q_u8(src +  48);
    uint8x16_t v4 = vld1q_u8(src +  64);
    uint8x16_t v5 = vld1q_u8(src +  80);
    uint8x16_t v6 = vld1q_u8(src +  96);
    uint8x16_t v7 = vld1q_u8(src + 112);
    vst1q_u8(dst +   0, v0);
    vst1q_u8(dst +  16, v1);
    vst1q_u8(dst +  32, v2);
    vst1q_u8(dst +  48, v3);
    vst1q_u8(dst +  64, v4);
    vst1q_u8(dst +  80, v5);
    vst1q_u8(dst +  96, v6);
    vst1q_u8(dst + 112, v7);
}
static inline void spu_line_copy_128_x2(uint8_t* dst1, uint8_t* dst2, const uint8_t* src)
{
    uint8x16_t v0 = vld1q_u8(src +   0);
    uint8x16_t v1 = vld1q_u8(src +  16);
    uint8x16_t v2 = vld1q_u8(src +  32);
    uint8x16_t v3 = vld1q_u8(src +  48);
    uint8x16_t v4 = vld1q_u8(src +  64);
    uint8x16_t v5 = vld1q_u8(src +  80);
    uint8x16_t v6 = vld1q_u8(src +  96);
    uint8x16_t v7 = vld1q_u8(src + 112);
    vst1q_u8(dst1 +   0, v0);
    vst1q_u8(dst1 +  16, v1);
    vst1q_u8(dst1 +  32, v2);
    vst1q_u8(dst1 +  48, v3);
    vst1q_u8(dst1 +  64, v4);
    vst1q_u8(dst1 +  80, v5);
    vst1q_u8(dst1 +  96, v6);
    vst1q_u8(dst1 + 112, v7);
    vst1q_u8(dst2 +   0, v0);
    vst1q_u8(dst2 +  16, v1);
    vst1q_u8(dst2 +  32, v2);
    vst1q_u8(dst2 +  48, v3);
    vst1q_u8(dst2 +  64, v4);
    vst1q_u8(dst2 +  80, v5);
    vst1q_u8(dst2 +  96, v6);
    vst1q_u8(dst2 + 112, v7);
}
static inline __attribute__((always_inline)) int spu_line_eq_and_copy_128_if_eq(uint8_t* dst, const uint8_t* src, const uint8_t* snap)
{
    uint8x16_t r0 = vld1q_u8(snap +   0);
    uint8x16_t r1 = vld1q_u8(snap +  16);
    uint8x16_t r2 = vld1q_u8(snap +  32);
    uint8x16_t r3 = vld1q_u8(snap +  48);
    uint8x16_t r4 = vld1q_u8(snap +  64);
    uint8x16_t r5 = vld1q_u8(snap +  80);
    uint8x16_t r6 = vld1q_u8(snap +  96);
    uint8x16_t r7 = vld1q_u8(snap + 112);
    uint8x16_t x0 = veorq_u8(vld1q_u8(src +   0), r0);
    uint8x16_t x1 = veorq_u8(vld1q_u8(src +  16), r1);
    uint8x16_t x2 = veorq_u8(vld1q_u8(src +  32), r2);
    uint8x16_t x3 = veorq_u8(vld1q_u8(src +  48), r3);
    uint8x16_t x4 = veorq_u8(vld1q_u8(src +  64), r4);
    uint8x16_t x5 = veorq_u8(vld1q_u8(src +  80), r5);
    uint8x16_t x6 = veorq_u8(vld1q_u8(src +  96), r6);
    uint8x16_t x7 = veorq_u8(vld1q_u8(src + 112), r7);
    uint8x16_t any = vorrq_u8(
        vorrq_u8(vorrq_u8(x0, x1), vorrq_u8(x2, x3)),
        vorrq_u8(vorrq_u8(x4, x5), vorrq_u8(x6, x7)));
    if (vmaxvq_u8(any) != 0) return 0;
    vst1q_u8(dst +   0, r0);
    vst1q_u8(dst +  16, r1);
    vst1q_u8(dst +  32, r2);
    vst1q_u8(dst +  48, r3);
    vst1q_u8(dst +  64, r4);
    vst1q_u8(dst +  80, r5);
    vst1q_u8(dst +  96, r6);
    vst1q_u8(dst + 112, r7);
    return 1;
}
static inline uint32_t spu_neon_eq4_bits(uint32x4_t eq)
{
    return (uint32_t)(vgetq_lane_u32(eq, 0) & 1u) |
           ((uint32_t)(vgetq_lane_u32(eq, 1) & 1u) << 1) |
           ((uint32_t)(vgetq_lane_u32(eq, 2) & 1u) << 2) |
           ((uint32_t)(vgetq_lane_u32(eq, 3) & 1u) << 3);
}
static inline __attribute__((always_inline)) uint64_t spu_line_eq_diff32_128(
    const uint8_t* mem, const uint8_t* ls, const uint8_t* snap)
{
    uint8x16_t r0 = vld1q_u8(snap +   0);
    uint8x16_t r1 = vld1q_u8(snap +  16);
    uint8x16_t r2 = vld1q_u8(snap +  32);
    uint8x16_t r3 = vld1q_u8(snap +  48);
    uint8x16_t r4 = vld1q_u8(snap +  64);
    uint8x16_t r5 = vld1q_u8(snap +  80);
    uint8x16_t r6 = vld1q_u8(snap +  96);
    uint8x16_t r7 = vld1q_u8(snap + 112);
    uint8x16_t x0 = veorq_u8(vld1q_u8(mem +   0), r0);
    uint8x16_t x1 = veorq_u8(vld1q_u8(mem +  16), r1);
    uint8x16_t x2 = veorq_u8(vld1q_u8(mem +  32), r2);
    uint8x16_t x3 = veorq_u8(vld1q_u8(mem +  48), r3);
    uint8x16_t x4 = veorq_u8(vld1q_u8(mem +  64), r4);
    uint8x16_t x5 = veorq_u8(vld1q_u8(mem +  80), r5);
    uint8x16_t x6 = veorq_u8(vld1q_u8(mem +  96), r6);
    uint8x16_t x7 = veorq_u8(vld1q_u8(mem + 112), r7);
    uint8x16_t any = vorrq_u8(
        vorrq_u8(vorrq_u8(x0, x1), vorrq_u8(x2, x3)),
        vorrq_u8(vorrq_u8(x4, x5), vorrq_u8(x6, x7)));
    if (vmaxvq_u8(any) != 0) return 0u;
    const uint32_t m0 = spu_neon_eq4_bits(vceqq_u32(vld1q_u32((const uint32_t*)(const void*)(ls +   0)), vreinterpretq_u32_u8(r0)));
    const uint32_t m1 = spu_neon_eq4_bits(vceqq_u32(vld1q_u32((const uint32_t*)(const void*)(ls +  16)), vreinterpretq_u32_u8(r1)));
    const uint32_t m2 = spu_neon_eq4_bits(vceqq_u32(vld1q_u32((const uint32_t*)(const void*)(ls +  32)), vreinterpretq_u32_u8(r2)));
    const uint32_t m3 = spu_neon_eq4_bits(vceqq_u32(vld1q_u32((const uint32_t*)(const void*)(ls +  48)), vreinterpretq_u32_u8(r3)));
    const uint32_t m4 = spu_neon_eq4_bits(vceqq_u32(vld1q_u32((const uint32_t*)(const void*)(ls +  64)), vreinterpretq_u32_u8(r4)));
    const uint32_t m5 = spu_neon_eq4_bits(vceqq_u32(vld1q_u32((const uint32_t*)(const void*)(ls +  80)), vreinterpretq_u32_u8(r5)));
    const uint32_t m6 = spu_neon_eq4_bits(vceqq_u32(vld1q_u32((const uint32_t*)(const void*)(ls +  96)), vreinterpretq_u32_u8(r6)));
    const uint32_t m7 = spu_neon_eq4_bits(vceqq_u32(vld1q_u32((const uint32_t*)(const void*)(ls + 112)), vreinterpretq_u32_u8(r7)));
    const uint32_t diff = ~(m0 | (m1 << 4) | (m2 << 8) | (m3 << 12) |
                            (m4 << 16) | (m5 << 20) | (m6 << 24) | (m7 << 28));
    return 1ull | ((uint64_t)diff << 1);
}
#else
static inline int spu_line_eq_128(const uint8_t* a, const uint8_t* b)
{
    return memcmp(a, b, MFC_ATOMIC_LINE) == 0;
}
static inline void spu_line_copy_128(uint8_t* dst, const uint8_t* src)
{
    memcpy(dst, src, MFC_ATOMIC_LINE);
}
static inline void spu_line_copy_128_x2(uint8_t* dst1, uint8_t* dst2, const uint8_t* src)
{
    memcpy(dst1, src, MFC_ATOMIC_LINE);
    memcpy(dst2, src, MFC_ATOMIC_LINE);
}
static inline __attribute__((always_inline)) int spu_line_eq_and_copy_128_if_eq(uint8_t* dst, const uint8_t* src, const uint8_t* snap)
{
    if (memcmp(src, snap, MFC_ATOMIC_LINE) != 0) return 0;
    memcpy(dst, snap, MFC_ATOMIC_LINE);
    return 1;
}
static inline uint32_t spu_line_diff_mask32_128(const uint8_t* a, const uint8_t* b)
{
    uint32_t mask = 0;
    for (int i = 0; i < 32; i++) {
        uint32_t va, vb;
        memcpy(&va, a + i * 4, 4);
        memcpy(&vb, b + i * 4, 4);
        if (va != vb) mask |= (1u << i);
    }
    return mask;
}
static inline __attribute__((always_inline)) uint64_t spu_line_eq_diff32_128(
    const uint8_t* mem, const uint8_t* ls, const uint8_t* snap)
{
    if (memcmp(mem, snap, MFC_ATOMIC_LINE) != 0) return 0u;
    const uint32_t diff = spu_line_diff_mask32_128(ls, snap);
    return 1ull | ((uint64_t)diff << 1);
}
#endif
/* Out-of-line large DMA copy: keeps the branchy >128 B paths out of every
 * channel fast path/loop frame (<=128 B stays inline via spu_dma_copy). */
static __attribute__((noinline)) void spu_ch_dma_copy_large(uint8_t* d, const uint8_t* s, uint32_t n)
{
    if (__builtin_expect((n & 15u) == 0u, 1)) {
#if defined(SPU_DMA_COPY_OLD)
        spu_dma_copy(d, s, n);
#else
        spu_dma_copy_large(d, s, n);   /* n > 128 (caller's <=128 path is inline) */
#endif
        return;
    }
    uint32_t off = 0u;
    while (off + 16u <= n) {
        uint64_t a, b;
        __builtin_memcpy(&a, s + off, 8);
        __builtin_memcpy(&b, s + off + 8, 8);
        __builtin_memcpy(d + off, &a, 8);
        __builtin_memcpy(d + off + 8, &b, 8);
        off += 16u;
    }
    if (off < n) {
        uint64_t a, b;
        __builtin_memcpy(&a, s + n - 16u, 8);
        __builtin_memcpy(&b, s + n - 8u, 8);
        __builtin_memcpy(d + n - 16u, &a, 8);
        __builtin_memcpy(d + n - 8u, &b, 8);
    }
}
/* Inline DMA copy for the validated channel fast paths. <=128 B stays inline
 * (the common MFC/list case); anything larger tail-calls the shared helper. */
static inline __attribute__((always_inline)) void spu_ch_dma_copy(uint8_t* d, const uint8_t* s, uint32_t n)
{
    if (__builtin_expect(n <= 128u, 1)) {
        spu_dma_copy(d, s, n);
        return;
    }
    spu_ch_dma_copy_large(d, s, n);
}
/* Exact 16-byte-multiple spans <=128 B (the overwhelming DMA size class):
 * selecting a constant size lets spu_dma_copy fold each branch to straight-line
 * SIMD moves, so the hot path never reaches its out-of-line overlap helper and
 * needs no callee-saved frame across a copy call. */
static inline __attribute__((always_inline)) void spu_ch_dma_copy_aligned128(
    uint8_t* d, const uint8_t* s, uint32_t n)
{
    if (n <= 32u) {
        if (n == 16u) spu_dma_copy(d, s, 16u);
        else          spu_dma_copy(d, s, 32u);
    } else if (n <= 64u) {
        if (n == 48u) spu_dma_copy(d, s, 48u);
        else          spu_dma_copy(d, s, 64u);
    } else if (n <= 96u) {
        if (n == 80u) spu_dma_copy(d, s, 80u);
        else          spu_dma_copy(d, s, 96u);
    } else {
        if (n == 112u) spu_dma_copy(d, s, 112u);
        else          spu_dma_copy(d, s, 128u);
    }
}
/* Out-of-line arbitrary-size copy for the GET/DMA-list fast paths: keeps the
 * overlap/scalar-tail branches from inflating their hot loop frames. */
static __attribute__((noinline)) void spu_ch_dma_copy_irregular(
    uint8_t* d, const uint8_t* s, uint32_t n)
{
    spu_ch_dma_copy(d, s, n);
}
/* Single-line reservation bitmap test, same semantics as spu_dma.h's
 * spu_coh_range_reserved_fast specialized for a0 == a1. The hot plain PUT and
 * list PUT paths check one line at a time, so keep the multi-line 64-bit scan
 * out of line instead of inlining it into every fast loop/function frame. */
static inline __attribute__((always_inline)) int spu_ch_line_reserved_fast(uint32_t line_ea)
{
    extern volatile int s_coh_armed;
    extern unsigned char s_coh_bitmap[];
    if (__builtin_expect(!__atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED), 0)) return 0;
    const uint32_t line = line_ea >> 7;
    return (int)((__atomic_load_n(&s_coh_bitmap[line >> 3], __ATOMIC_RELAXED) >> (line & 7u)) & 1u);
}
static __attribute__((noinline)) int spu_ch_range_reserved_multi(uint32_t a0, uint32_t a1)
{
    extern volatile int s_coh_armed;
    if (__builtin_expect(!__atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED), 0)) return 0;
    return spu_coh_range_reserved_armed_fast(a0, a1);
}
static inline __attribute__((always_inline)) int spu_ch_range_reserved_fast(uint32_t a0, uint32_t a1)
{
    if (__builtin_expect(a0 == a1, 1)) return spu_ch_line_reserved_fast(a0);
    return spu_ch_range_reserved_multi(a0, a1);
}

#ifndef SPU_PM_TLS
#ifdef _MSC_VER
#define SPU_PM_TLS __declspec(thread)
#else
#define SPU_PM_TLS _Thread_local
#endif
#endif
#ifndef _WIN32
#include <sched.h>   /* sched_yield */
#endif
#include <time.h>
#include "../platform/win32_compat.h"

/* ---------------------------------------------------------------------------
 * Cached channel configuration / diagnostic flags (single word).
 *
 * spu_wrch, spu_rdch and spu_rchcnt used to each keep their own lazy init for
 * SPU_WRCH_FAST / SPU_RDCH_FAST / SPU_CHHIST / SPU_POLLTRACE / SPU_WHOPOLLS,
 * and the slow channel paths re-checked SPU_CHHIST, SPU_DBG_MBOX,
 * SPU_MBOXTRACE, SPU_CH_BLOCK and the atomic trace envs one by one on every
 * channel operation. All of those are env-derived and immutable for the life
 * of the process, so parse them once into this bitmask. Normal channel ops
 * then test the single cached word instead of running several cold checks.
 *
 * SPU_WRCH_FAST=0 / SPU_RDCH_FAST=0 and SPU_CHHIST / SPU_POLLTRACE map to
 * the same effective fast-path bits as before; the diagnostic bits keep the
 * exact getenv() presence/value semantics of the old per-site statics.
 * -----------------------------------------------------------------------*/
enum {
    SPU_CH_CFG_READY           = 1u << 0,
    SPU_CH_CFG_WRCH_FAST       = 1u << 1,   /* SPU_WRCH_FAST != "0" && !SPU_CHHIST */
    SPU_CH_CFG_RDCH_FAST       = 1u << 2,   /* SPU_RDCH_FAST != "0" && !CHHIST && !POLLTRACE */
    SPU_CH_CFG_LLAR_FAST       = 1u << 3,   /* SPU_LLAR_FAST != "0" */
    SPU_CH_CFG_PUTLLC_DIFF_OFF = 1u << 4,   /* SPU_PUTLLC_DIFF == "0" */
    SPU_CH_CFG_CHHIST          = 1u << 5,   /* SPU_CHHIST set */
    SPU_CH_CFG_POLLTRACE       = 1u << 6,   /* SPU_POLLTRACE set */
    SPU_CH_CFG_WHOPOLLS        = 1u << 7,   /* SPU_WHOPOLLS set */
    SPU_CH_CFG_DBG_MBOX        = 1u << 8,   /* SPU_DBG_MBOX set */
    SPU_CH_CFG_MBOXTRACE       = 1u << 9,   /* SPU_MBOXTRACE set */
    SPU_CH_CFG_CH_BLOCK        = 1u << 10,  /* SPU_CH_BLOCK set */
    SPU_CH_CFG_ATOMTRACE       = 1u << 11,  /* SPU_ATOMTRACE set */
    SPU_CH_CFG_ATOM_EA         = 1u << 12,  /* SPU_ATOM_EA set */
    SPU_CH_CFG_PUTLLC_WHY      = 1u << 13,  /* SPU_PUTLLC_WHY set */
    SPU_CH_CFG_LLARWATCH       = 1u << 14,  /* SPU_LLARWATCH set */
    SPU_CH_CFG_CRI_CHAIN       = 1u << 15,  /* YDKJ_CRI_CHAIN set */
    SPU_CH_CFG_TAGPROBE        = 1u << 16,  /* SPU_TAGPROBE set */
    SPU_CH_CFG_FAST_RUNTIME    = 1u << 17,  /* PS3_FAST_RUNTIME truthy */
    SPU_CH_CFG_SPIN_BACKOFF    = 1u << 18,  /* SPU_SPIN_BACKOFF != "0" */

    SPU_CH_CFG_RDCH_DIAG       = SPU_CH_CFG_CHHIST | SPU_CH_CFG_POLLTRACE,
    SPU_CH_CFG_RCHCNT_DIAG     = SPU_CH_CFG_WHOPOLLS | SPU_CH_CFG_CHHIST | SPU_CH_CFG_POLLTRACE,
    SPU_CH_CFG_MBOX_DIAG       = SPU_CH_CFG_DBG_MBOX | SPU_CH_CFG_MBOXTRACE,
    SPU_CH_CFG_ATOM_DIAG       = SPU_CH_CFG_POLLTRACE | SPU_CH_CFG_ATOMTRACE |
                                 SPU_CH_CFG_ATOM_EA | SPU_CH_CFG_PUTLLC_WHY |
                                 SPU_CH_CFG_LLARWATCH,
};
SPU_CH_ALIGN64 static int s_spu_ch_cfg = 0;
static int s_spu_chhist_n = 0;    /* SPU_CHHIST report stride (default 2000) */
static int s_spu_whopolls_n = 0;  /* SPU_WHOPOLLS report stride (default 4000000) */
static int s_spu_atomtrace_cap = 0;
static uint32_t s_spu_atom_ea_addr = 0;
static uint32_t s_spu_llarwatch_ea = 0;

static __attribute__((noinline)) uint32_t spu_ch_cfg_init(void)
{
    uint32_t cfg = SPU_CH_CFG_READY;
    const char* e;
    e = getenv("SPU_CHHIST");
    if (e) {
        cfg |= SPU_CH_CFG_CHHIST;
        int v = atoi(e);
        s_spu_chhist_n = (v > 0) ? v : 2000;
    }
    if (getenv("SPU_POLLTRACE")) cfg |= SPU_CH_CFG_POLLTRACE;
    e = getenv("SPU_WHOPOLLS");
    if (e) {
        cfg |= SPU_CH_CFG_WHOPOLLS;
        int v = atoi(e);
        s_spu_whopolls_n = (v > 0) ? v : 4000000;
    }
    if (getenv("SPU_DBG_MBOX"))  cfg |= SPU_CH_CFG_DBG_MBOX;
    if (getenv("SPU_MBOXTRACE")) cfg |= SPU_CH_CFG_MBOXTRACE;
    if (getenv("SPU_CH_BLOCK"))  cfg |= SPU_CH_CFG_CH_BLOCK;
    e = getenv("SPU_ATOMTRACE");
    if (e) {
        cfg |= SPU_CH_CFG_ATOMTRACE;
        int v = atoi(e);
        s_spu_atomtrace_cap = (v > 1) ? v : 40;
    }
    e = getenv("SPU_ATOM_EA");
    if (e) {
        cfg |= SPU_CH_CFG_ATOM_EA;
        s_spu_atom_ea_addr = (uint32_t)strtoul(e, 0, 16) & ~127u;
    }
    if (getenv("SPU_PUTLLC_WHY")) cfg |= SPU_CH_CFG_PUTLLC_WHY;
    e = getenv("SPU_LLARWATCH");
    if (e) {
        cfg |= SPU_CH_CFG_LLARWATCH;
        s_spu_llarwatch_ea = (uint32_t)strtoul(e, 0, 16) & ~127u;
    }
    if (getenv("YDKJ_CRI_CHAIN")) cfg |= SPU_CH_CFG_CRI_CHAIN;
    if (getenv("SPU_TAGPROBE")) cfg |= SPU_CH_CFG_TAGPROBE;

    e = getenv("SPU_WRCH_FAST");
    const int wf = !((e && *e == '0') || (cfg & SPU_CH_CFG_CHHIST));
    if (wf) cfg |= SPU_CH_CFG_WRCH_FAST;
    e = getenv("SPU_RDCH_FAST");
    const int rf = !((e && *e == '0') || (cfg & SPU_CH_CFG_RDCH_DIAG));
    if (rf) cfg |= SPU_CH_CFG_RDCH_FAST;
    e = getenv("SPU_LLAR_FAST");
    const int lf = (e && *e == '0') ? 0 : 1;
    if (lf) cfg |= SPU_CH_CFG_LLAR_FAST;
    e = getenv("SPU_PUTLLC_DIFF");
    const int pd = (e && *e == '0') ? 1 : 0;
    if (pd) cfg |= SPU_CH_CFG_PUTLLC_DIFF_OFF;
    if (spu_fast_runtime()) cfg |= SPU_CH_CFG_FAST_RUNTIME;
    e = getenv("SPU_SPIN_BACKOFF");
    if (!(e && *e == '0')) cfg |= SPU_CH_CFG_SPIN_BACKOFF;

    /* Publish the derived fast-path gate before the config word: a thread that
     * sees a ready cfg word must also see g_spu_wrch_fast_pub already updated. */
    spu_ch_store_int(&g_spu_wrch_fast_pub, wf);
    spu_ch_store_int(&s_spu_ch_cfg, (int)cfg);
    fprintf(stderr, "[SPU] v98f wrch fast path for MFC parameter channels: %s (SPU_WRCH_FAST=0 off)\n",
            wf ? "ON" : "OFF");
    fprintf(stderr, "[spu] v215 GETLLAR re-poll fast path: %s (SPU_LLAR_FAST=0 / ABX 0x400000 = off)\n",
            lf ? "ON" : "off");
    fprintf(stderr, "[spu] PUTLLC commit: %s (v31e)\n",
            pd ? "128-byte memcpy (old)" : "word-wise CAS of changed words");
    return cfg;
}

static inline uint32_t spu_ch_cfg_get(void)
{
    uint32_t cfg = (uint32_t)spu_ch_load_int(&s_spu_ch_cfg);
    if (__builtin_expect(cfg == 0u, 0)) cfg = spu_ch_cfg_init();
    return cfg;
}

static inline int spu_fast_runtime_cfg(uint32_t cfg)
{
    return (cfg & SPU_CH_CFG_FAST_RUNTIME) != 0u;
}

#ifdef __cplusplus
extern "C" {
#endif

/* The SPU decrementer ticks at the PS3 timebase, 79.8 MHz -- the same clock
 * sys_time_get_timebase_frequency reports to the PPU. Titles calibrate real
 * delays against it, so the rate has to be right, not merely non-zero. */
#define SPU_DECREMENTER_HZ  79800000ull

/* Wave 27 / Wave 45A: 100% cross-vendor (AMD/Intel) invariant-TSC clock for SPU_RdDec/WrDec
 * on both Windows (replaces QPC) and Linux (replaces ~1215 ns HPET CLOCK_MONOTONIC!).
 * Checks CPUID 0x80000007 EDX bit 8 (Invariant TSC) dynamically; falls back if unavailable. */
#if (defined(_WIN32) || defined(__linux__)) && (defined(__x86_64__) || defined(_M_X64)) && defined(__SIZEOF_INT128__)
static SPU_CH_ALIGN64 int s_spu_tsc_state = 0; /* 0=uninit, 1=initing, 2=tsc_ok, 3=fallback */
static uint64_t s_spu_tsc_mult = 0;            /* (ns << 32) / tsc_ticks */
static __attribute__((noinline)) void spu_tsc_init(void)
{
    int expected = 0;
    if (!__atomic_compare_exchange_n(&s_spu_tsc_state, &expected, 1, 0,
                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        while (__atomic_load_n(&s_spu_tsc_state, __ATOMIC_ACQUIRE) == 1) {
#ifdef _WIN32
            Sleep(0);
#else
            sched_yield();
#endif
        }
        return;
    }
    const char* e = getenv("SPU_TSC_CLOCK");
    if (e && *e == '0') { __atomic_store_n(&s_spu_tsc_state, 3, __ATOMIC_RELEASE); return; }
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0x80000000u));
    if (eax >= 0x80000007u) {
        __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0x80000007u));
    } else edx = 0;
    if (!(edx & (1u << 8))) {
        __atomic_store_n(&s_spu_tsc_state, 3, __ATOMIC_RELEASE);
        return;
    }
    double ns = 0.0;
    uint64_t dt = 0;
#ifdef _WIN32
    LARGE_INTEGER freq, q0, q1;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&q0);
    uint64_t t0 = __builtin_ia32_rdtsc();
    Sleep(5);
    QueryPerformanceCounter(&q1);
    uint64_t t1 = __builtin_ia32_rdtsc();
    uint64_t dq = (uint64_t)(q1.QuadPart - q0.QuadPart);
    dt = t1 - t0;
    if (dq > 0 && freq.QuadPart > 0)
        ns = (double)dq * 1000000000.0 / (double)freq.QuadPart;
#else
    struct timespec q0, q1, sl;
    sl.tv_sec = 0; sl.tv_nsec = 5000000L;
    clock_gettime(CLOCK_MONOTONIC, &q0);
    uint64_t t0 = __builtin_ia32_rdtsc();
    nanosleep(&sl, NULL);
    clock_gettime(CLOCK_MONOTONIC, &q1);
    uint64_t t1 = __builtin_ia32_rdtsc();
    int64_t dn = (int64_t)(q1.tv_sec - q0.tv_sec) * 1000000000LL + (int64_t)(q1.tv_nsec - q0.tv_nsec);
    dt = t1 - t0;
    if (dn > 0) ns = (double)dn;
#endif
    if (ns > 0.0 && dt > 100000ull) {
        uint64_t mult = (uint64_t)(ns * 4294967296.0 / (double)dt + 0.5);
        if (mult > 0) {
            s_spu_tsc_mult = mult;
            __atomic_store_n(&s_spu_tsc_state, 2, __ATOMIC_RELEASE);
            fprintf(stderr, "[SPU] Wave 27 invariant-TSC decrementer clock ON (%.3f GHz, 0 syscalls; SPU_TSC_CLOCK=0 off)\n",
                    (double)dt / ns);
            return;
        }
    }
    __atomic_store_n(&s_spu_tsc_state, 3, __ATOMIC_RELEASE);
}
#endif

static inline uint64_t spu_host_ns(void)
{
#if (defined(_WIN32) || defined(__linux__)) && (defined(__x86_64__) || defined(_M_X64)) && defined(__SIZEOF_INT128__)
    int st = __atomic_load_n(&s_spu_tsc_state, __ATOMIC_ACQUIRE);
    if (__builtin_expect(st == 2, 1)) {
        return (uint64_t)(((unsigned __int128)__builtin_ia32_rdtsc() * s_spu_tsc_mult) >> 32);
    }
    if (st == 0) {
        spu_tsc_init();
        if (__atomic_load_n(&s_spu_tsc_state, __ATOMIC_ACQUIRE) == 2)
            return (uint64_t)(((unsigned __int128)__builtin_ia32_rdtsc() * s_spu_tsc_mult) >> 32);
    }
#endif
#ifdef _WIN32
    static LARGE_INTEGER s_freq;
    LARGE_INTEGER c;
    if (!s_freq.QuadPart) QueryPerformanceFrequency(&s_freq);
    QueryPerformanceCounter(&c);
#if defined(__SIZEOF_INT128__) && !defined(SPU_HOST_NS_OLD)
    /* v182c: one 64x64->128 multiply by a 32.32 fixed-point ns-per-count factor instead of three 64-bit
     * divides (SPU_RdDec reads were ~1 % of the audio SPU thread). Exact for the usual 10 MHz QPC
     * (factor 100 << 32); otherwise within 1 ns. -DSPU_HOST_NS_OLD = old. */
    static uint64_t s_mult;
    if (!s_mult) s_mult = (1000000000ull << 32) / (uint64_t)s_freq.QuadPart;   /* 4.29e18 fits in u64; no 128-bit divide (no __udivti3 under MSVC) */
    return (uint64_t)(((unsigned __int128)(uint64_t)c.QuadPart * s_mult) >> 32);
#else
    /* Split the divide to keep the multiply from overflowing: QPC counters are
     * large enough that (count * 1e9) wraps a u64 within hours of uptime. */
    return (uint64_t)(c.QuadPart / s_freq.QuadPart) * 1000000000ull
         + (uint64_t)(c.QuadPart % s_freq.QuadPart) * 1000000000ull
           / (uint64_t)s_freq.QuadPart;
#endif
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}

/* ---------------------------------------------------------------------------
 * Clean SPU job abort (longjmp). The `br .` halt idiom and other terminal
 * spins can't be escaped by setting a status flag (lifted code never checks
 * it), so spu_halt() longjmps back to spu_run_with_halt() in the dispatcher.
 * -----------------------------------------------------------------------*/
#if defined(_MSC_VER)
#  define SPU_TLS __declspec(thread)
#else
#  define SPU_TLS __thread
#endif
/* Called after an SPU atomic commits a 128-byte line, with the lock-line lock
 * released. cellSpurs sets it so a PPU blocked in cellSpursEventFlagWait wakes
 * when a task sets the flag, instead of on its next 2 ms poll. */
void (*g_spu_line_commit_hook)(uint32_t line) = 0;
/* SPU_LS_WATCH=0x1BE80[,0x927D80...]: watch up to 4 16-byte LS lines (reads
 * and writes) in every SPU image. See spu_ls_watch_hit2 for the fast path. */
#define SPU_WATCH_MAX 4
int g_spu_ls_watch_n = -1;
static unsigned s_spu_ls_watch[SPU_WATCH_MAX];
unsigned* spu_ls_watch_list(int* out_n)
{
    if (g_spu_ls_watch_n < 0) {
        int n = 0; const char* e = getenv("SPU_LS_WATCH");
        while (e && *e && n < SPU_WATCH_MAX) {
            s_spu_ls_watch[n++] = (unsigned)strtoul(e, (char**)&e, 0) & ~0xFu;
            while (*e == ',' || *e == ' ') e++;
        }
        g_spu_ls_watch_n = n;
    }
    *out_n = g_spu_ls_watch_n;
    return s_spu_ls_watch;
}
void spu_ls_watch_slow(uint32_t lsa, int is_write, const uint8_t* p, uint32_t pc, uint32_t lr)
{
    int n; spu_ls_watch_list(&n);
    if (!n) return;
    uint32_t a = lsa & (SPU_LS_MASK & ~0xFu);
    for (int i = 0; i < g_spu_ls_watch_n; i++) {
        if (s_spu_ls_watch[i] == a) {
            fprintf(stderr, "[spu-watch %s 0x%05X pc=0x%05X lr=0x%05X] "
                "%02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X\n",
                is_write ? "WR" : "rd", a, pc, lr,
                p[0],p[1],p[2],p[3], p[4],p[5],p[6],p[7],
                p[8],p[9],p[10],p[11], p[12],p[13],p[14],p[15]);
            fflush(stderr);
            break;
        }
    }
}

static SPU_TLS jmp_buf s_spu_halt_env;
static SPU_TLS int     s_spu_halt_armed = 0;

/* v156/v157 SPU_FAST_HALT (default 1; 0 = CRT setjmp/longjmp): the halt landing pad used the CRT
 * setjmp/longjmp. Under clang-cl (MSVC x64 ABI) that longjmp is a "safe" one: RtlUnwindEx walks every host
 * frame between spu_halt and spu_run_with_halt. play156 [LANEPROF] "halt": w2 2.9%, w3 5.8%, w4 9.6% of lane
 * time -- every PM run ends in spu_halt (exit-to-kernel), and ~36% of a w2 idle run (the run that notices the
 * next job of a serial chain) was this unwind. Nothing between the two frames needs unwinding (C runtime +
 * lifted C, no __try/__finally, no C++ objects).
 * v156 used clang's __builtin_setjmp/__builtin_longjmp and crashed at boot on Win64 (bisect156 T2): that pair
 * restores rbp from llvm.frameaddress, which on Win64 is rbp minus the SEH frame offset. v157 uses its own
 * register save/restore (spu_fastjmp.h: rbx rbp rdi rsi r12-r15 rsp rip xmm6-15 mxcsr x87cw = what the CRT
 * longjmp restores, minus the unwind). Landing code (case 1 / case 2) unchanged. Off automatically with a
 * user-mode CET shadow stack. Mode is per armed frame (nest-safe). spu_drain.c's irq frames use the same pair
 * (SPU_FAST_IRQJMP). */
#define SPU_HAVE_FAST_HALT SPU_HAVE_FASTJMP
#if SPU_HAVE_FAST_HALT
static SPU_TLS spu_fjbuf s_spu_halt_bjb;       /* fast-pad buffer of the armed frame (fast mode) */
#endif
static SPU_TLS int     s_spu_halt_fastmode = 0; /* the armed frame used the fast pad */
static int s_spu_fast_halt = -1;               /* -1 = not initialised, 0 off, 1 on */
static int s_spu_fastjmp_ok = -1;              /* the non-unwinding pair may be used in this process */
int spu_fastjmp_ok(void)
{
    int ok = s_spu_fastjmp_ok;
    if (ok >= 0) return ok;
    ok = 0;
#if SPU_HAVE_FASTJMP
    ok = 1;
#ifdef _WIN32
    {   /* ProcessUserShadowStackPolicy (15): DWORD flags, bit 0 = EnableUserShadowStack */
        typedef BOOL (WINAPI *GPMP)(HANDLE, int, PVOID, SIZE_T);
        HMODULE k = GetModuleHandleA("kernel32.dll");
        GPMP g = k ? (GPMP)GetProcAddress(k, "GetProcessMitigationPolicy") : NULL;
        DWORD fl = 0;
        if (g && g(GetCurrentProcess(), 15, &fl, sizeof fl) && (fl & 1u)) {
            ok = 0;
            fprintf(stderr, "[spu] v157 CET shadow stack active -- non-unwinding jumps off, CRT longjmp kept\n");
        }
    }
#endif
#endif
    s_spu_fastjmp_ok = ok;
    return ok;
}
static int spu_fast_halt_init(void)
{
    int on = 0;
#if SPU_HAVE_FAST_HALT
    const char* e = getenv("SPU_FAST_HALT");
    on = (e && *e == '0') ? 0 : 1;
    if (on && !spu_fastjmp_ok()) on = 0;
    fprintf(stderr, "[spu] v157 fast halt pad (own register restore, no SEH unwind per PM run): %s (SPU_FAST_HALT=0 off)\n",
            on ? "ON" : "off");
#else
    fprintf(stderr, "[spu] v157 fast halt pad: off (needs clang x64)\n");
#endif
    s_spu_fast_halt = on;
    return on;
}
/* Leave the armed spu_run_with_halt frame with `code` (1 = halt, 2 = restart dispatch). */
#if defined(_MSC_VER)
__declspec(noreturn)
#else
__attribute__((noreturn))
#endif
static void spu_halt_jump(int code)
{
#if SPU_HAVE_FAST_HALT
    if (s_spu_halt_fastmode) spu_fj_jump(&s_spu_halt_bjb, code);
#endif
    longjmp(s_spu_halt_env, code);
}

/* A non-local return replaces the old host call chain without changing
 * any architectural registers, local store, or pending guest work. */
void spu_restart_dispatch(spu_context* ctx)
{
    g_spu_trampoline_fn = 0;
    if (s_spu_halt_armed) spu_halt_jump(2);
    fprintf(stderr, "[spu] non-local return outside execution driver at 0x%05X\n", ctx->pc);
    ctx->status = SPU_STATUS_STOPPED_BY_HALT;
}

/* SPU->PPU outbound-mailbox delivery hook. The SPU writing WrOutMbox /
 * WrOutIntrMbox must wake PPU code blocked on the SPURS event queue bound to
 * the SPU thread group (e.g. cellSpursInitialize). lv2_register.c installs a
 * handler that maps spu_group_id -> connected event queue and pushes an event.
 * NULL until installed (plain SPU jobs with no PPU listener stay a no-op). */
int (*g_spu_user_event_hook)(spu_context*, uint32_t) = NULL;
/* Real sys_spu_thread_receive_event for lifted raw SPU threads (see spu_stop).
 * Blocks until an event arrives on the queue bound to `spuq_key`; fills
 * out[0..3] = {status, data1, data2, data3}. Returns 0 when served, nonzero
 * when this thread is not handled (caller keeps the legacy behaviour). */
int (*g_spu_recv_event_hook)(spu_context*, uint32_t spuq_key, uint32_t out[4]) = NULL;
void (*g_spu_out_mbox_hook)(uint32_t group_id, uint32_t spu_id,
                            int is_intr, uint32_t value) = 0;

/* Every MFC PUT an SPU completes, if anyone is listening. Installed by the GCM
 * layer (libs/video/cellGcmSys.c), which needs it to find the RSX pushbuffer:
 * a title whose SPUs build the command stream never tells libgcm where that
 * stream is, so the only evidence is the DMA that writes it. NULL until
 * installed, so a title with no SPU-built FIFO pays nothing. */
void (*g_spu_put_hook)(uint32_t ea, uint32_t size) = 0;

void spu_halt(spu_context* ctx)
{
    /* Register/context dump at halt-asserts: the WWS job's parameter guard
     * (heqi 0x1650 in job_wws_7BD900) checks (r12 bit0) & (r9 16-aligned) &
     * (r15 != 0) -- job descriptor/ABI values our execute path must supply.
     * Dump the low registers + the job's parameter area so a firing assert
     * names exactly which input is wrong. */
    { static int _n = 0;
      if (_n < 6 && ctx->status == SPU_STATUS_STOPPED_BY_HALT) { _n++;
        fprintf(stderr, "[spu-halt] img=%d pc=0x%05X regs:", ctx->image_id,
                ctx->pc & SPU_LS_MASK);
        for (int r = 3; r <= 16; r++)
            fprintf(stderr, " r%d=%08X", r, ctx->gpr[r]._u32[0]);
        fprintf(stderr, " r80=%08X r85=%08X\n",
                ctx->gpr[80]._u32[0], ctx->gpr[85]._u32[0]);
        fflush(stderr);
      } }
    if (s_spu_halt_armed) { s_spu_halt_armed = 0; g_spu_lp.halt_t0 = g_spu_lp.on ? __rdtsc() : 0; spu_halt_jump(1); }
}

/* Diagnostic: dump the taskset-policy scheduler's working tables (LS 0x2700..)
 * at func_00000E60 entry, to reverse why it computes "no runnable task". Env
 * YDKJ_E60. Called from the lifted taskset policy. */
void spu_dbg_e60(spu_context* ctx)
{
    static int s_e = -1; if (s_e < 0) s_e = getenv("YDKJ_E60") ? 1 : 0;
    if (!s_e) return;
    static int _d = 0; if (_d++ >= 6) return;
    const uint8_t* L = ctx->ls;
    #define RD(o) (((uint32_t)L[(o)]<<24)|((uint32_t)L[(o)+1]<<16)|((uint32_t)L[(o)+2]<<8)|L[(o)+3])
    fprintf(stderr, "[E60] r20=%08X r24=%08X | run2700=%08X ready2710=%08X pend2720=%08X en2730=%08X sig2740=%08X wait2750=%08X x2770=%08X\n",
            ctx->gpr[20]._u32[0], ctx->gpr[24]._u32[0],
            RD(0x2700), RD(0x2710), RD(0x2720), RD(0x2730), RD(0x2740), RD(0x2750), RD(0x2770));
    #undef RD
    fflush(stderr);
}

/* SPU `stop` / stop-and-signal. A real SPU stop HALTS the core; the previous
 * lifted emission only did `status=...; return;`, which unwound ONE frame and
 * let the caller's service loop keep running -- so a SPURS policy doing
 * stop-and-signal in a loop spun millions of times instead of yielding. Halt the
 * host SPU thread (longjmp to spu_run_with_halt) so the job stops AT the stop,
 * with ctx->status + the outbound mailbox value available for the dispatcher to
 * service. Env YDKJ_STOP_NOHALT restores the old (looping) behavior for A/B. */
/* Set while the calling host thread is running a lifted raw SPU THREAD
 * (sys_spu_thread_group_start -> spu_lifted_thread_run), as opposed to a
 * SPURS job or policy module. See the stop 0x110 case in spu_stop. */
#ifdef _MSC_VER
__declspec(thread) int g_spu_in_lifted_raw_thread = 0;
#else
_Thread_local int g_spu_in_lifted_raw_thread = 0;
#endif

void spu_stop(spu_context* ctx)
{
    /* stop 0x110 is sys_spu_thread_receive_event: on lv2 the SPU thread SLEEPS
     * until an event arrives on its bound queue. A lifted raw thread here has
     * no path that ever delivers one -- this runtime services those requests
     * by re-running the image in the interpreter (spu_dispatch_frame_by_queue)
     * -- and resume-by-return re-executed the same `wrch; stop` block forever:
     * inFamous' Bink decoder thread spun ~10^7 times a second for the whole
     * session, pinning a host core. Park it instead, as the hardware would.
     * SPU_RECV_SPIN=1 restores the old behaviour. */
    /* SPU_LIFTED_RECV (2026-10-03): a REAL sys_spu_thread_receive_event for a
     * lifted raw SPU thread. lv2 (lv2_register.c) installs g_spu_recv_event_hook
     * when the mode is on; it pops the spuq key from the out-mailbox, blocks
     * this host thread on the event queue bound to that key, and returns the
     * event. The reply goes into the in-mailbox exactly as lv2 does it
     * ({CELL_OK, data1, data2, data3}), and execution continues at stop+4.
     * The lifter ends a block at a stop and emits nothing after it, so the few
     * instructions between the stop and the next lifted entry (inFamous' RAD
     * worker: 0xFB80..0xFBA8, read the reply and `br` to the lifted 0xFB70) run
     * in the interpreter, which hands back at the first lifted entry; the
     * dispatcher then carries on from there. This replaces the per-request
     * interpreted re-run (spu_dispatch_frame_by_queue) for such a thread: the
     * decode runs as native lifted code, on the SPU's own host thread. */
    if (ctx->stop_code == 0x110u && g_spu_in_lifted_raw_thread && g_spu_recv_event_hook) {
        uint32_t key = ctx->ch_out_mbox.count ? spu_channel_read(&ctx->ch_out_mbox) : 0;
        uint32_t ev[4] = {0, 0, 0, 0};
        int hrc = g_spu_recv_event_hook(ctx, key, ev);
        if (hrc == 0) {
            /* The stop instruction is the last one of the current lifted block,
             * which starts at ctx->pc. Find it to get the resume address. */
            uint32_t at = ctx->pc & SPU_LS_MASK, cont = 0;
            for (int i = 0; i < 64; i++, at = (at + 4) & SPU_LS_MASK) {
                if (spu_ls_read32(ctx, at) == 0x00000110u) { cont = (at + 4) & SPU_LS_MASK; break; }
            }
            if (cont) {
                ctx->rcv_evt[0] = ev[0];
                ctx->rcv_evt[1] = ev[1];
                ctx->rcv_evt[2] = ev[2];
                ctx->rcv_evt[3] = ev[3];
                ctx->rcv_evt_n = 4; ctx->rcv_evt_i = 0;
                ctx->status = SPU_STATUS_RUNNING;
                uint32_t next = cont;
                if (!spu_lifted_lookup(ctx, cont)) {
                    /* Interpret until the first lifted entry (rejoin), or a stop. */
                    uint32_t r = spu_interp_run_until(ctx, cont, 0);
                    if (ctx->status != SPU_STATUS_RUNNING) {
                        static int _w = 0; if ((_w < 4 && _w++ < 4))
                            fprintf(stderr, "[SPU-RECV] tid=0x%X continuation from 0x%05X stopped "
                                    "(status=0x%X stop=0x%X pc=0x%05X) -- halting\n",
                                    ctx->spu_id, cont, ctx->status, ctx->stop_code, ctx->pc);
                        spu_halt(ctx);
                        return;
                    }
                    next = r & SPU_LS_MASK;
                }
                ctx->pc = next;
                g_spu_trampoline_fn = spu_indirect_branch;
                return;
            }
            fprintf(stderr, "[SPU-RECV] tid=0x%X no stop 0x110 found after pc=0x%05X\n",
                    ctx->spu_id, ctx->pc);
        }
        /* hrc != 0: the hook says this thread is not served (no queue / the
         * mode is off for it); fall through to the old parking behaviour. */
    }
    if (ctx->stop_code == 0x110u && g_spu_in_lifted_raw_thread) {
        static int s_spin = -1;
        if (s_spin < 0) s_spin = getenv("SPU_RECV_SPIN") ? 1 : 0;
        if (!s_spin) {
            fprintf(stderr, "[SPU] tid=0x%X receive_event (stop 0x110) with no event "
                    "source -> parking the lifted thread\n", ctx->spu_id);
            fflush(stderr);
            for (;;) Sleep(1000);
        }
    }
    /* A lifted `stop` sets status and RETURNS to its caller -- for a SPURS
     * policy this is stop-and-signal: it returns up into the kernel/policy
     * service loop, which continues (i.e. the SPU "resumes" past the stop). That
     * resume-by-return behavior is correct; the previous spin was caused by the
     * lack of (a) a PPU listener for the outbound mailbox and (b) mailbox
     * backpressure -- both handled in the channel write path, not here. So by
     * default DO NOT halt. Env YDKJ_STOP_HALT forces a hard halt (longjmp) for
     * A/B experiments (it makes the kernel terminate, which the game restarts). */
    static int s_halt = -1;
    if (s_halt < 0) s_halt = getenv("YDKJ_STOP_HALT") ? 1 : 0;
    ctx->status = SPU_STATUS_STOPPED_BY_STOP;
    if (s_halt) spu_halt(ctx);
}

/* Run a lifted SPU entry with a halt landing pad. Returns 1 if the job halted
 * (via spu_halt), 0 if it returned normally. */
int spu_run_with_halt(void (*entry)(spu_context*), spu_context* ctx)
{
    int halted = 0;
    /* Job-args probe: image-1 (the WWS job binary) entries arrive at the crt
     * with r3/r4 zeroed in SOME runs while the jm2 runner sets them -- count
     * and stamp every image-1 run here to find the argless caller. */
    if (ctx->image_id == 1) {
        static int _n = 0;
        if (_n < 12) { _n++;
            fprintf(stderr, "[rwh] #%d img=1 ctx=%p r3=%08X r4=%08X entry=%p\n",
                    _n, (void*)ctx, ctx->gpr[3]._u32[0], ctx->gpr[4]._u32[0],
                    (void*)entry);
            fflush(stderr); }
    }
    /* Also discard any saved register file keyed to this context pointer:
     * contexts are stack locals, so the address recurs and a stale save from
     * an earlier run would be restored over this job's arguments. */
    { extern void spu_irq_regs_forget(spu_context*); spu_irq_regs_forget(ctx); }
    ctx->steps = 0;   /* fresh run: step 0 is the entry */
    /* The host stack is empty here by definition, so no lifted caller frame
     * is live. A persistent context (a SPURS policy module re-entered every
     * scheduling quantum) otherwise carries the depth its last quantum
     * halted at: two frames per quantum for an idle job manager, and the
     * recursion guard halted the SPU at 2000 after a few minutes of idling. */
    ctx->host_depth = 0;
    ctx->irq_frame = 0;
    ctx->drain_ret_pc = 0;
    /* Nest-safe: a job run synchronously from inside another SPU's execution
     * re-enters here on the same host thread. The halt target is per-thread,
     * so save the outer one and put it back on the way out -- otherwise the
     * outer run's next halt longjmps into this (by then dead) frame, and a
     * stack-local job context skips its coherency unregister (GH3: crashes in
     * spu_coh_notify_write on a freed stack). */
    jmp_buf outer_env; const int outer_armed = s_spu_halt_armed;
    const int outer_fast = s_spu_halt_fastmode;   /* v156 */
#if SPU_HAVE_FAST_HALT
    spu_fjbuf outer_bjb;                          /* v157 */
#endif
    if (outer_armed) { memcpy(outer_env, s_spu_halt_env, sizeof(jmp_buf));
#if SPU_HAVE_FAST_HALT
        outer_bjb = s_spu_halt_bjb;
#endif
    }
    s_spu_halt_armed = 1;
    g_spu_trampoline_fn = 0;                        /* no stale transfer pending */
    /* Lockstep gate (env SPU_LOCKSTEP, default off): join the round-robin
     * ring and BLOCK until this ctx holds the run token, so only one lifted SPU
     * executes at a time. No-op when unarmed. The thread-local halt env above
     * makes a token pause/resume mid-run safe. */
    yz_lockstep_register(ctx);
    extern int spu_irq_live_mark(void); extern void spu_irq_live_reset(int);
    const int irq_live_mark = spu_irq_live_mark();
    /* SPU single-precision arithmetic truncates (round toward zero) and treats
     * denormal inputs/results as zero. x86 SSE defaults to round-to-nearest with
     * denormals, so lifted/interpreted fa/fm/fma/csflt... could differ by one ulp
     * -- enough to break integer-via-float idioms (inFamous' WWS batch job
     * computes LS offsets with cuflt/fm/fnms/cfltu). MXCSR is per host thread:
     * set RZ + FTZ + DAZ for the SPU run, restore after (nested runs included).
     * SPU_FLOAT_MODE=0 keeps the host default. */
    static int s_fmode = -1;
    if (s_fmode < 0) { const char* e = getenv("SPU_FLOAT_MODE"); s_fmode = (e && *e == '0') ? 0 : 1; }
    const unsigned int saved_csr = _mm_getcsr();
    if (s_fmode) _mm_setcsr((saved_csr & ~0x6000u) | 0x6000u | 0x8000u | 0x0040u);
    /* v156: fast halt pad (see spu_fast_halt_init); the frame's mode is fixed before it is armed. */
    int fast_halt = s_spu_fast_halt;
    if (__builtin_expect(fast_halt < 0, 0)) fast_halt = spu_fast_halt_init();
    s_spu_halt_fastmode = fast_halt;
    int jr;
#if SPU_HAVE_FAST_HALT
    if (fast_halt) jr = spu_fj_set(&s_spu_halt_bjb);   /* v157: own non-unwinding pair (1 halt, 2 restart) */
    else
#endif
    jr = setjmp(s_spu_halt_env);
    switch (jr) {
    case 1:
        spu_irq_live_reset(irq_live_mark);   /* frames armed in this run are dead */
        halted = 1;
        if (g_spu_lp.halt_t0) { spu_lp_raw_end(g_spu_lp.halt_t0, LP_HALT); g_spu_lp.halt_t0 = 0; }   /* v96a: longjmp cost */
        g_spu_lp.depth = 0;
        g_spu_trampoline_fn = 0;
        break;
    case 2:
        /* A one-way guest stack reset invalidates every lifted host caller.
         * Re-enter its target with the same guest state on the driver stack. */
        ctx->host_depth = 0;
        /* The host stack is empty again, so every armed interrupt frame is
         * dead. Leaving ctx->irq_frame pointing at one made a later iret
         * longjmp into a stale jmp_buf (random host-stack corruption; seen as
         * the MFC claim lock left write-locked with no owner -> both SPURS
         * kernel threads deadlocked in mfc_for, intro freeze ~1 run in 4). */
        ctx->irq_frame = 0;
        ctx->drain_ret_pc = 0;
        spu_irq_live_reset(irq_live_mark);
        g_spu_trampoline_fn = 0;
        spu_indirect_branch(ctx);
        SPU_DRAIN(ctx);
        break;
    default:
        /* SPU_DRAIN trampoline model: the top-level entry runs until its first
         * cross-function tail transfer, which sets g_spu_trampoline_fn and
         * returns; the drain loop re-enters each queued target until the SPU
         * halts (stop -> longjmp) or the trampoline empties. Nested brsl/bisl
         * calls drain inside their own call brackets (see the lifter). */
        entry(ctx);
        { static int _e = 0;
          if (getenv("SPU_ARGWATCH") && _e < 8) { _e++;
              fprintf(stderr, "[argwatch] after entry(): img=%d pc=0x%05X "
                      "r2=0x%08X r3=0x%08X r4=0x%08X\n", ctx->image_id,
                      (uint32_t)ctx->pc & SPU_LS_MASK, ctx->gpr[2]._u32[0],
                      ctx->gpr[3]._u32[0], ctx->gpr[4]._u32[0]);
              fflush(stderr); } }
        SPU_DRAIN(ctx);
    }
    spu_irq_live_reset(irq_live_mark);
    if (s_fmode) _mm_setcsr(saved_csr);
    yz_lockstep_unregister(ctx);   /* leave the ring; hand the token onward */
    s_spu_halt_armed = outer_armed;
    s_spu_halt_fastmode = outer_fast;
    if (outer_armed) { memcpy(s_spu_halt_env, outer_env, sizeof(jmp_buf));
#if SPU_HAVE_FAST_HALT
        s_spu_halt_bjb = outer_bjb;
#endif
    }
    return halted;
}

/* ===========================================================================
 * Per-context MFC engine registry
 *
 * One MFC engine per live SPU context, in a small table. A thread group starts
 * all of its threads at once and each one arrives here on its first DMA, so the
 * table is written concurrently by as many host threads as the group has.
 *
 * Two rules keep that safe without putting a lock on the lookup, which every
 * MFC channel access goes through:
 *
 *   - A slot's owner field is written only by the thread that owns the context
 *     in it: the claim below, and the release when that context is done. Every
 *     reader is comparing the field against ITS OWN context pointer, so a read
 *     that races a claim either matches (its own slot, which only it can have
 *     written) or does not, and can never be handed another context's engine.
 *   - Choosing which free slot to claim is done under a lock. It used to be a
 *     scan followed by a store, and two threads that scanned before either
 *     stored both took the same slot and then shared one engine's queue and tag
 *     state -- one SPU's tag wait satisfied by the other SPU's transfer.
 * ===========================================================================*/
/* 64, not 8: SPURS policy-module contexts are persistent, one per (workload,
 * virtual SPU), and never release their slot. inFamous alone has 5 WWS
 * workloads x 2 SPUs + Bink + tasks + jobs; with 8 slots the overflow contexts
 * SHARED the fallback engine's tag_completed bits, so one lane's parked DMA
 * list (tag 5 incomplete) kept the other lane's interrupt handler spinning in
 * its tag-5 wait (PM 0x23C0/0x2330) forever -- both SPURS kernel threads stuck,
 * every other workload starved (intro freeze ~1 run in 4). */
/* 2026-10-04: 64 -> 256. inFamous' cutscene adds CTaskMgr workloads 11-14: 13 WWS
 * workloads x 5 lanes = 65 persistent PM contexts on 0x7CF100 alone ->
 * '[SPU] more than 64 contexts...' -> shared fallback engine -> cutscene freeze. */
#define SPU_MAX_CONTEXTS 256

/* v187: 64-byte aligned slots. A slot is 528 bytes, so neighbouring lanes' engines shared cache lines: one lane's
 * queue_count / tag_completed writes (every DMA) sat next to the next slot's ctx word, which mfc_for() reads on
 * every channel op of that other lane. */
typedef struct {
    spu_context* volatile ctx;
    mfc_engine   mfc;
} __attribute__((aligned(64))) spu_mfc_slot;

static spu_mfc_slot s_mfc_slots[SPU_MAX_CONTEXTS];
static SRWLOCK      s_mfc_claim_lock = SRWLOCK_INIT;
/* Per-thread one-entry slot-pointer cache: mfc_for runs on every MFC channel
 * op that needs engine state. File-scope so the rchcnt fast leaf can read it
 * without pulling mfc_for's cold slow call into its frame. */
static SPU_TLS spu_mfc_slot* t_mfc_slot = NULL;

static __attribute__((noinline)) mfc_engine* mfc_for_slow(spu_context* ctx, spu_mfc_slot** cache)
{
    for (int i = 0; i < SPU_MAX_CONTEXTS; i++)
        if (s_mfc_slots[i].ctx == ctx) {
            if (ctx != NULL) *cache = &s_mfc_slots[i];
            return &s_mfc_slots[i].mfc;
        }

    /* No slot yet: take one. The engine is initialized before the slot is
     * published, so it is never visible to anyone in a half-reset state. */
    mfc_engine* e = NULL;
    AcquireSRWLockExclusive(&s_mfc_claim_lock);
    for (int i = 0; i < SPU_MAX_CONTEXTS && !e; i++) {
        if (s_mfc_slots[i].ctx != NULL) continue;
        mfc_engine_init(&s_mfc_slots[i].mfc);
        s_mfc_slots[i].ctx = ctx;
        if (ctx != NULL) *cache = &s_mfc_slots[i];
        e = &s_mfc_slots[i].mfc;
    }
    if (!e) {
        /* Out of slots: fall back to a shared engine (correct for single-SPU).
         * Reachable only with more than SPU_MAX_CONTEXTS contexts running at
         * the same time, which is more SPUs than the machine has -- and the
         * sharing is silent, so say it once. Its one-time init is inside the
         * lock as well, or two threads arriving together would each memset an
         * engine the other is already using. */
        static mfc_engine fallback;
        static int fallback_init = 0;
        if (!fallback_init) {
            mfc_engine_init(&fallback);
            fallback_init = 1;
            fprintf(stderr, "[SPU] more than %d contexts hold an MFC engine at "
                    "once; the rest share one\n", SPU_MAX_CONTEXTS);
            fflush(stderr);
        }
        e = &fallback;
    }
    ReleaseSRWLockExclusive(&s_mfc_claim_lock);
    return e;
}

static inline mfc_engine* mfc_for(spu_context* ctx)
{
    /* Per-thread one-entry slot-pointer cache: mfc_for runs on every MFC
     * channel op that needs engine state. Checking s->ctx == ctx validates
     * ownership against slot release/reuse (ctx != NULL guards against
     * matching a cleared slot). */
    spu_mfc_slot* s = t_mfc_slot;
    if (__builtin_expect(s != NULL && ctx != NULL && s->ctx == ctx, 1))
        return &s->mfc;
    return mfc_for_slow(ctx, &t_mfc_slot);
}

/* Give the slot `ctx` holds back to the table, called when its context is done.
 * Slots used to be claimed and never released, so a title with more SPU
 * contexts over its life than there are slots ran the rest of them on the
 * shared fallback engine -- and by then it is not a fresh engine but whatever
 * tag and queue state the previous owners left in it.
 *
 * Only the owner calls this, and only after its SPU has stopped, so the engine
 * is idle. The next claimant re-initializes it. A context that never issued a
 * DMA holds no slot and this is a scan that finds nothing. */
void spu_mfc_release(spu_context* ctx)
{
    if (!ctx) return;
    AcquireSRWLockExclusive(&s_mfc_claim_lock);
    for (int i = 0; i < SPU_MAX_CONTEXTS; i++) {
        if (s_mfc_slots[i].ctx != ctx) continue;
        s_mfc_slots[i].ctx = NULL;
        break;
    }
    ReleaseSRWLockExclusive(&s_mfc_claim_lock);
}

/* ===========================================================================
 * Atomic reservation (GETLLAR / PUTLLC / PUTLLUC) -- real lock-line semantics
 *
 * Multiple SPU kernel threads (the SPURS workload runtime runs several SPUs on
 * one shared lock-free queue) issue GETLLAR/PUTLLC on the SAME 128-byte lines.
 * Without honoring the reservation, two SPUs both "claim" the same slot and the
 * queue corrupts (observed: the 2nd claim returns garbage [1,1,1,1] -> the SPU
 * traps). PUTLLC must FAIL when the line changed since GETLLAR. We implement the
 * compare-and-swap under one global lock across all SPU host threads.
 * ===========================================================================*/
extern uint8_t* vm_base;

/* The spinlock guarding all atomic line ops now lives in spu_coherency.c as
 * spu_lockline_lock/unlock. It used to be a file-static here, which serialized
 * SPU against SPU but left the PPU free to store into a line in the middle of
 * a PUTLLC's compare-and-commit -- the update the SPU was about to make would
 * be written over, and the SPU would never learn the line had changed. Same
 * lock, same critical sections, now shared with the PPU store paths. */

/* v31e PUTLLC commit (SPU_PUTLLC_DIFF=0 -> old 128-byte memcpy).
 *
 * The freeze since v31: a CTaskMgr job list stuck on a "wait for dependency
 * counter == 0" command whose counter read 0x0001_0805 forever -- a lost decrement.
 * The PPU's stwcx. (ppu_loader.cpp) takes spu_lockline_lock only if an SPU holds a
 * reservation on the line WHEN IT CHECKS; a PPU thread preempted between that check
 * and its CAS lets an SPU GETLLAR + PUTLLC run in between, and the PUTLLC's memcpy
 * then wrote the SPU's stale copy of the counter word over the PPU's decrement.
 * Real hardware cannot lose that store (the PPU store would kill the reservation).
 *
 * So commit only the words this SPU changed, each with a CAS from the value it
 * reserved. Words the SPU did not touch are never written (a racing PPU store to
 * them survives). If a changed word no longer holds the reserved value, someone
 * wrote it since the memcmp: undo the words already committed and fail the PUTLLC,
 * exactly as a lost reservation would. Caller holds spu_lockline_lock. */
/* v31f DEP_TRACE (default on; DEP_TRACE=0 off): every write that changes a 32-bit word whose
 * old or new low half is the WWS dependency tag 0x0805 (DEP_TAG=<hex> to change) goes into
 * a 64k-entry ring with the writer (kind + SPU pc / PPU lr + tid/image). The freeze dump
 * (HANG_ROWDUMP, ppu_loader.cpp) prints the history of the stuck counter, which names the
 * write path whose update was lost. Kinds: 1 SPU PUTLLC, 2 SPU PUTLLUC, 3 SPU DMA PUT,
 * 4 PPU stwcx., 5 PPU plain store (out-of-line vm_write; inline stores bypass this). */
typedef struct { uint32_t ea, oldv, newv, kind, pc, who; uint64_t seq; uint32_t job, tid; } DepEv;
/* v32: per-EA history (the global ring scrolls past a counter that has been stuck for
 * minutes) + job-descriptor GET tracking: every SPU GET of 0x40..0x100 bytes is noted
 * per EA (count, last thread), and the GETting thread remembers it as its current job,
 * so each dependency decrement is attributed to the job descriptor it finished. */
#define DEP_BYEA_N 65536
#define DEP_BYEA_K 32
typedef struct { volatile uint32_t ea; volatile long n; DepEv ev[DEP_BYEA_K]; } DepByEa;
static DepByEa s_dep_byea[DEP_BYEA_N];
typedef struct { volatile uint32_t ea; volatile long gets, decs; uint32_t last_tid; uint64_t last_seq; } DepJob;
#define DEP_JOB_N 65536
static DepJob s_dep_job[DEP_JOB_N];
static SPU_THREAD_LOCAL uint32_t t_dep_cur_job;
/* v132 ABX 0x10: set at every policy-module entry (spurs_policy.c) -> the GETLLAR identical-poll backoff below starts
 * from zero for the new run instead of carrying a 2000/50000-poll streak from earlier idle runs of this thread. */
SPU_THREAD_LOCAL int g_spu_bo_reset;
extern volatile int g_abx;   /* v132 factorial A/B bits (ppu_loader.cpp) */
static volatile long long g_dep_jobseq;
static inline uint32_t dep_tid(void) {
#ifdef _WIN32
    return (uint32_t)GetCurrentThreadId();
#else
    return (uint32_t)(uintptr_t)pthread_self();
#endif
}
void dep_job_get(uint32_t ea, uint32_t size)
{
    if (size < 0x40u || size > 0x100u || (ea & 0xFu)) return;
    extern int dep_trace_on(void);
    if (!dep_trace_on()) return;
    t_dep_cur_job = ea;
    DepJob* j = &s_dep_job[(ea >> 4) & (DEP_JOB_N - 1)];
    if (j->ea != ea) { j->ea = ea; j->gets = 0; j->decs = 0; }
    __atomic_fetch_add(&j->gets, 1, __ATOMIC_RELAXED);
    j->last_tid = dep_tid(); j->last_seq = (uint64_t)__atomic_fetch_add(&g_dep_jobseq, 1, __ATOMIC_RELAXED);
}
void dep_dump_job(uint32_t ea, int idx)
{
    DepJob* j = &s_dep_job[(ea >> 4) & (DEP_JOB_N - 1)];
    if (j->ea != ea) { fprintf(stderr, "[depjob]   job[%02X] %08X: NEVER FETCHED by an SPU\n", idx, ea); return; }
    fprintf(stderr, "[depjob]   job[%02X] %08X: fetched %ld x, decrements attributed %ld, last fetch #%llu by thread %08X%s\n",
            idx, ea, j->gets, j->decs, (unsigned long long)j->last_seq, j->last_tid,
            j->decs == 0 ? "   <-- NO DECREMENT" : "");
}
#define DEP_RING (1 << 20)   /* v31g: 1M events (32 MB): the w6-w14 lists all write these */
static DepEv g_dep_ring[DEP_RING];
static volatile long long g_dep_seq = 0;
static int s_dep_on = -1; static uint32_t s_dep_tag = 0x0005, s_dep_mask = 0xF0FF;   /* v31g: tag = (wid << 8) | 05 */
int g_dep_trace_enabled = 0;   /* fast inline gate for ppu_stwcx32 / ppu_stdcx64 */
int dep_trace_on(void)
{
    /* v32: default OFF (it costs every SPU atomic / PUT / PPU store); DEP_TRACE=1 for freeze hunts */
    if (s_dep_on < 0) { const char* e = getenv("DEP_TRACE"); s_dep_on = (e && *e == '1') ? 1 : 0;
        g_dep_trace_enabled = s_dep_on;
        const char* t = getenv("DEP_TAG"); if (t) { s_dep_tag = (uint32_t)strtoul(t, 0, 16) & 0xFFFFu; s_dep_mask = 0xFFFF; }
        fprintf(stderr, "[dep] dependency-counter write trace %s (low16 & %04X == %04X, v31g)\n", s_dep_on ? "ON" : "off", s_dep_mask, s_dep_tag); }
    return s_dep_on;
}
/* old/new are GUEST (big-endian-decoded) values. */
void dep_note(uint32_t ea, uint32_t oldv, uint32_t newv, uint32_t kind, uint32_t pc, uint32_t who)
{
    if (oldv == newv) return;
    if (!dep_trace_on()) return;
    if ((oldv & s_dep_mask) != s_dep_tag && (newv & s_dep_mask) != s_dep_tag) return;
    /* v32: CTaskMgr counters only: `CCCC w05` with wid 5..14 and a small count on both
     * sides (junk words like 0x00000005 flooded the per-EA table). */
    if (s_dep_mask == 0xF0FF) {
        uint32_t wo = (oldv >> 8) & 0xF, wn = (newv >> 8) & 0xF;
        if ((oldv & 0xFFFF) != (newv & 0xFFFF) && (oldv & 0xFF) == 5 && (newv & 0xFF) == 5) { /* tag changed: keep */ }
        else if (!((wn >= 5 && wn <= 14) || (wo >= 5 && wo <= 14))) return;
        if ((oldv >> 16) > 0x400 && (newv >> 16) > 0x400) return;
    }
    long long q = __atomic_fetch_add(&g_dep_seq, 1, __ATOMIC_RELAXED);
    DepEv* e = &g_dep_ring[q & (DEP_RING - 1)];
    e->ea = ea; e->oldv = oldv; e->newv = newv; e->kind = kind; e->pc = pc; e->who = who; e->seq = (uint64_t)q;
    e->job = (kind <= 3) ? t_dep_cur_job : 0; e->tid = dep_tid();
    { uint32_t h = (ea >> 2) * 2654435761u;
      for (int probe = 0; probe < 16; probe++) {   /* open addressing, no eviction */
          DepByEa* b = &s_dep_byea[(h + probe) & (DEP_BYEA_N - 1)];
          uint32_t cur = b->ea;
          if (cur == 0) { if (!__atomic_compare_exchange_n(&b->ea, &cur, ea, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE) && cur != ea) continue; }
          else if (cur != ea) continue;
          long i = __atomic_fetch_add(&b->n, 1, __ATOMIC_RELAXED);
          b->ev[i % DEP_BYEA_K] = *e;
          break;
      } }
    /* a decrement of the counter (high half down by one) by an SPU: credit the job */
    if (kind <= 3 && t_dep_cur_job && (newv >> 16) + 1 == (oldv >> 16)) {
        DepJob* j = &s_dep_job[(t_dep_cur_job >> 4) & (DEP_JOB_N - 1)];
        if (j->ea == t_dep_cur_job) __atomic_fetch_add(&j->decs, 1, __ATOMIC_RELAXED);
    }
}
/* Raw (big-endian in memory) helper for 4-byte-aligned spans: note every changed word. */
void dep_note_span(uint32_t ea, const uint8_t* oldraw, const uint8_t* newraw, uint32_t size,
                   uint32_t kind, uint32_t pc, uint32_t who)
{
    if (s_dep_on == 0 || (s_dep_on < 0 && !dep_trace_on())) return;
    uint32_t a = ea & ~3u, end = ea + size;
    if (a < ea) a += 4;
    for (; a + 4 <= end; a += 4) {
        uint32_t o, n; memcpy(&o, oldraw + (a - ea), 4); memcpy(&n, newraw + (a - ea), 4);
        if (o == n) continue;
        o = __builtin_bswap32(o); n = __builtin_bswap32(n);
        dep_note(a, o, n, kind, pc, who);
    }
}
static const char* dep_kind(uint32_t k)
{
    return k == 1 ? "SPU-PUTLLC" : k == 2 ? "SPU-PUTLLUC" : k == 3 ? "SPU-PUT" : k == 4 ? "PPU-stwcx" : k == 5 ? "PPU-store" : k == 6 ? "HLE-memcpy" : k == 7 ? "PPU-store8/16" : "?";
}
/* Print the recorded history of one word (called from the hang dump). */
void dep_dump_ea(uint32_t ea)
{
    long long n = g_dep_seq; long long lo = n > DEP_RING ? n - DEP_RING : 0; int shown = 0;
    /* v31h: print the LAST 160 events (the end of the history is what matters) */
    long long first = n; int cnt = 0;
    for (long long q = n - 1; q >= lo && cnt < 160; q--) {
        DepEv* e = &g_dep_ring[q & (DEP_RING - 1)];
        if (e->ea == ea && e->seq == (uint64_t)q) { first = q; cnt++; }
    }
    fprintf(stderr, "[dep] history of 0x%08X (last %d writes; %lld events recorded in total, ring keeps %d):\n", ea, cnt, n, DEP_RING);
    for (long long q = first; q < n; q++) {
        DepEv* e = &g_dep_ring[q & (DEP_RING - 1)];
        if (e->ea != ea || e->seq != (uint64_t)q) continue;
        ++shown;
        fprintf(stderr, "[dep]   #%lld %-11s %08X -> %08X  pc/lr=%08X who=%08X\n",
                q, dep_kind(e->kind), e->oldv, e->newv, e->pc, e->who);
    }
    if (!shown) fprintf(stderr, "[dep]   (no recorded writes)\n");
    { DepByEa* b = 0; uint32_t h = (ea >> 2) * 2654435761u;
      for (int probe = 0; probe < 16; probe++) { DepByEa* c = &s_dep_byea[(h + probe) & (DEP_BYEA_N - 1)]; if (c->ea == ea) { b = c; break; } }
      if (b) {
          long n2 = b->n, k0 = n2 > DEP_BYEA_K ? n2 - DEP_BYEA_K : 0;
          fprintf(stderr, "[dep] per-EA history of 0x%08X (%ld writes in total, last %ld):\n", ea, n2, n2 - k0);
          for (long k = k0; k < n2; k++) {
              DepEv* e = &b->ev[k % DEP_BYEA_K];
              fprintf(stderr, "[dep]   #%llu %-13s %08X -> %08X  pc/lr=%08X who=%08X job=%08X thr=%08X\n",
                      (unsigned long long)e->seq, dep_kind(e->kind), e->oldv, e->newv, e->pc, e->who, e->job, e->tid);
          }
      } else fprintf(stderr, "[dep] per-EA history of 0x%08X: none\n", ea); }
}

SPU_CH_ALIGN64 volatile long g_spu_putllc_conflicts = 0;

static inline __attribute__((always_inline)) int spu_putllc_commit_diff_fast(
    uint8_t* mem, const uint8_t* ls, const uint8_t* old, uint32_t diff)
{
    if (__builtin_expect(diff == 0u, 0)) return 1;
    uint32_t* m = (uint32_t*)(void*)mem;
    /* Single-word fast path (ticket locks, refcounts, queue head/tail, flags):
     * one LOCK CMPXCHG, zero stack array, zero loop. */
    if (__builtin_expect((diff & (diff - 1u)) == 0u, 1)) {
        const int i = __builtin_ctz(diff);
        uint32_t nw, ow;
        memcpy(&nw, ls + i * 4, 4);
        memcpy(&ow, old + i * 4, 4);
        if (__atomic_compare_exchange_n(&m[i], &ow, nw, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
            return 1;
        __atomic_add_fetch(&g_spu_putllc_conflicts, 1, __ATOMIC_RELAXED);
        return 0;
    }
    uint32_t done_mask = 0u;
    uint32_t rem = diff;
    while (rem != 0u) {
        const int i = __builtin_ctz(rem);
#if defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__)
        if ((i & 1) == 0 && ((rem >> i) & 3u) == 3u) {
            /* Both halves of aligned 64-bit slot (i, i+1) changed: single 64-bit CAS
             * cuts LOCK CMPXCHG count in half while remaining strictly stronger. */
            uint64_t nw64, ow64;
            memcpy(&nw64, ls + i * 4, 8);
            memcpy(&ow64, old + i * 4, 8);
            if (__atomic_compare_exchange_n((uint64_t*)(void*)(mem + i * 4), &ow64, nw64, 0,
                                            __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                done_mask |= (3u << i);
                rem &= ~(3u << i);
                continue;
            }
            break;
        }
#endif
        uint32_t nw, ow;
        memcpy(&nw, ls + i * 4, 4);
        memcpy(&ow, old + i * 4, 4);
        if (__atomic_compare_exchange_n(&m[i], &ow, nw, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            done_mask |= (1u << i);
            rem &= rem - 1u;
            continue;
        }
        break;
    }
    if (__builtin_expect(rem == 0u, 1)) return 1;
    /* Conflict: roll back each committed 32-bit word individually so a racing
     * PPU store to one half of a paired 64-bit slot survives while the other restores. */
    for (uint32_t r = done_mask; r != 0u; r &= r - 1u) {
        const int k = __builtin_ctz(r);
        uint32_t nw2, ow2;
        memcpy(&nw2, ls + k * 4, 4);
        memcpy(&ow2, old + k * 4, 4);
        __atomic_compare_exchange_n(&m[k], &nw2, ow2, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    }
    __atomic_add_fetch(&g_spu_putllc_conflicts, 1, __ATOMIC_RELAXED);
    return 0;
}

static inline int spu_putllc_commit_diff(
    uint8_t* mem, const uint8_t* ls, const uint8_t* old, uint32_t diff,
    uint32_t lea, uint32_t pc, uint32_t who, int fast)
{
    if (__builtin_expect(diff == 0u, 0)) return 1;
    if (__builtin_expect(fast != 0, 1))
        return spu_putllc_commit_diff_fast(mem, ls, old, diff);
    uint32_t* m = (uint32_t*)(void*)mem;

    int done[32], nd = 0;
    for (uint32_t rem = diff; rem != 0; rem &= rem - 1u) {
        const int i = __builtin_ctz(rem);
        uint32_t nw, ow;
        memcpy(&nw, ls + i * 4, 4); memcpy(&ow, old + i * 4, 4);
        uint32_t e = ow;
        /* The reservation-line stripe lock already supplies ordering.  The CAS
         * only has to make the final race check indivisible with the store. */
        if (__atomic_compare_exchange_n(&m[i], &e, nw, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            done[nd++] = i;
            dep_note(lea + i * 4, __builtin_bswap32(ow), __builtin_bswap32(nw), 1, pc, who);
            continue;
        }
        /* conflict: roll back what we wrote, report failure */
        for (int k = 0; k < nd; k++) {
            uint32_t nw2, ow2; memcpy(&nw2, ls + done[k] * 4, 4); memcpy(&ow2, old + done[k] * 4, 4);
            __atomic_compare_exchange_n(&m[done[k]], &nw2, ow2, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
        }
        long c = __atomic_add_fetch(&g_spu_putllc_conflicts, 1, __ATOMIC_RELAXED);
        if (c <= 20 || (c % 1000) == 0)
            fprintf(stderr, "[spu] PUTLLC conflict #%ld: word %d of line changed under the commit (%08X -> %08X, mem now %08X) -> PUTLLC fails, SPU retries\n",
                    c, i, __builtin_bswap32(ow), __builtin_bswap32(nw), __builtin_bswap32(e));
        return 0;
    }
    /* Words untouched by this SPU but changed since the memcmp were left alone:
     * count them -- each one is a store the old memcpy would have destroyed. */
    { static long s_saved = 0;
      for (uint32_t rem = ~diff; rem != 0; rem &= rem - 1u) {
          const int i = __builtin_ctz(rem);
          uint32_t ow, mw; memcpy(&ow, old + i * 4, 4);
          mw = __atomic_load_n(&m[i], __ATOMIC_RELAXED);
          if (mw != ow) { long c = __atomic_add_fetch(&s_saved, 1, __ATOMIC_RELAXED);
              if (c <= 20 || (c % 1000) == 0)
                  fprintf(stderr, "[spu] PUTLLC saved a racing store #%ld: word %d %08X -> %08X kept (old memcpy would have reverted it)\n",
                          c, i, __builtin_bswap32(ow), __builtin_bswap32(mw)); }
      } }
    return 1;
}

/* Total PUTLLC attempts (all SPUs). The PM flow trace (spurs_policy.c) reads
 * the delta across one policy run to find the run that performed a claim. */
SPU_CH_ALIGN64 volatile unsigned g_spu_putllc_count = 0;
/* PUTLLCs that hit the WATCHED sync line (g_barrier_sync_watch) -- isolates the
 * work-run on the stalled job queue from the dozen idle jobmanager instances. */
SPU_CH_ALIGN64 volatile unsigned g_spu_putllc_sync_hit = 0;

/* Lowest LS address treated as "not job code". Jobs load at 0 and
 * their stacks top out well below this; a branch at or above it with no
 * lifted code is a runaway, not a service call. */
#define SPU_JM2_KERNEL_BASE 0x15000u

/* Link-register value handed to a SPURS job so its final `bi $r0` lands
 * somewhere we recognise. The real job manager passes a return address into
 * itself; we have no manager, so we pass this and treat arriving here as job
 * completion. Chosen above the context/descriptor we park near the top of LS. */
#define SPU_JOB_RETURN_LS   0x3FF00u
static int s_spu_jobret_log_n = 0;   /* shared cap for the job-return diagnostic */

static __attribute__((noinline, cold)) void spu_atom_ea_dump(
    spu_context* ctx, uint32_t cmd, uint32_t ea, const uint8_t* ls)
{
    static int _n = 0, s_cap = -1;
    /* SPU_ATOM_EA_MAX=<n>: lines to print (default 48, 0 = unlimited). */
    if (s_cap < 0) { const char* m = getenv("SPU_ATOM_EA_MAX"); s_cap = m ? atoi(m) : 48; }
    if (!s_cap || (_n < s_cap && _n++ < s_cap)) {
        const uint8_t* r = vm_base + (ea & ~127u);
        static int s_af = -1;
        if (s_af < 0) { const char* f = getenv("SPU_ATOM_FULL"); s_af = f ? (atoi(f) > 1 ? 2 : 1) : 0; }
        char buf[1024]; int p = 0;
        p += snprintf(buf + p, sizeof buf - p,
                      "[atom-ea] cmd=0x%X img=%d pc=0x%05X lr=0x%05X ea=0x%08X",
                      cmd, ctx->image_id, (uint32_t)ctx->pc & SPU_LS_MASK,
                      ctx->gpr[0]._u32[0] & SPU_LS_MASK, ea);
        int nb = s_af == 2 ? 128 : s_af ? 64 : 8;
        p += snprintf(buf + p, sizeof buf - p, " RAM=");
        for (int i = 0; i < nb && p < (int)sizeof buf - 4; i++)
            p += snprintf(buf + p, sizeof buf - p, "%02X%s", r[i], (i % 4 == 3) ? " " : "");
        if (cmd == MFC_PUTLLC_CMD) {
            p += snprintf(buf + p, sizeof buf - p, " STORE=");
            for (int i = 0; i < nb && p < (int)sizeof buf - 4; i++)
                p += snprintf(buf + p, sizeof buf - p, "%02X%s", ls[i], (i % 4 == 3) ? " " : "");
        }
        fprintf(stderr, "%s\n", buf); fflush(stderr);
    }
}

/* Shared per-thread GETLLAR re-poll backoff state. Keyed by (ctx*, ea); the
 * unchanged fast path can trust the key because every write to resv_line is
 * followed by the slow helper updating this state. */
typedef struct {
    spu_context* ctx;
    uint32_t ea;
    uint32_t same;
    uint8_t line[MFC_ATOMIC_LINE];
} spu_llb_tls_t;
static SPU_THREAD_LOCAL spu_llb_tls_t t_llb;

static inline int spu_getllar_backoff_on(uint32_t cfg)
{
    extern volatile int g_ab_mask;   /* v66 PS3_AB: bit5 flips the backoff */
    const int v = (cfg & SPU_CH_CFG_SPIN_BACKOFF) != 0u;
    return v ^ ((spu_ch_load_int_v(&g_ab_mask) >> 5) & 1);
}

static __attribute__((noinline)) void spu_getllar_backoff_thresholds(spu_context* ctx, uint32_t ea)
{
    static int s_fw = -1;
    if (__builtin_expect(s_fw < 0, 0)) {
        const char* e3 = getenv("SPU_TASK_FASTWAKE"); s_fw = (e3 && *e3 == '0') ? 0 : 1;
        fprintf(stderr, "[SPU] v110 task fast wake: %s (SPU_TASK_FASTWAKE)\n", s_fw ? "ON" : "off");
    }
    extern
#if defined(_MSC_VER)
    __declspec(thread)
#else
    __thread
#endif
    int g_spu_async_task_tls;
    extern volatile int g_v242a_llspin;
    uint32_t cv_at = (s_fw && g_spu_async_task_tls) ? 256u : 50000u;
    extern volatile unsigned g_v242a_ll_cv, g_v242a_ll_y;
    uint32_t y_at = 2000u;
    if (g_v242a_llspin) { if (cv_at > g_v242a_ll_cv) cv_at = g_v242a_ll_cv; y_at = g_v242a_ll_y; }
    static int s_hot = -1;
    if (__builtin_expect(s_hot < 0, 0)) {
        const char* e4 = getenv("SPU_TASK_HOT_US"); s_hot = e4 ? atoi(e4) : 2000; if (s_hot < 0) s_hot = 0;
        fprintf(stderr, "[SPU] v116 task hot polling window: %d us (SPU_TASK_HOT_US)\n", s_hot);
    }
    extern long long spu_task_last_change_us(int set);
    if (s_hot && g_spu_async_task_tls && spu_task_last_change_us(0) + s_hot > spu_task_last_change_us(-1)) {
        YieldProcessor();
    } else if (t_llb.same >= cv_at) {
        static int s_bs = -1;
        if (__builtin_expect(s_bs < 0, 0)) { const char* e2 = getenv("SPU_SPIN_BACKOFF_SLEEP"); s_bs = (e2 && *e2 == '1') ? 1 : 0; }
        uint64_t lpb = spu_lp_raw_begin();   /* v96a */
        if (s_bs || !ctx->resv_valid) Sleep(1);
        else {
            AcquireSRWLockExclusive((SRWLOCK*)&ctx->ch_wait_lock);
            if (ctx->resv_valid && spu_line_eq_128(vm_base + ea, t_llb.line))
                SleepConditionVariableSRW((CONDITION_VARIABLE*)&ctx->ch_wait_cv,
                                          (SRWLOCK*)&ctx->ch_wait_lock, 1, 0);
            ReleaseSRWLockExclusive((SRWLOCK*)&ctx->ch_wait_lock);
        }
        spu_lp_raw_end(lpb, LP_BACKOFF);
    } else if (t_llb.same >= y_at) {
        uint64_t lpb = spu_lp_raw_begin();
        SwitchToThread();
        spu_lp_raw_end(lpb, LP_BACKOFF);
    }
}

static inline void spu_getllar_backoff_common(spu_context* ctx, uint32_t ea, int fast)
{
    if (__builtin_expect(g_spu_bo_reset, 0)) { g_spu_bo_reset = 0; t_llb.same = 0; }   /* v132 */
    int same;
    if (fast)
        same = (t_llb.ctx == ctx && t_llb.ea == ea) ||
               (t_llb.ea == ea && spu_line_eq_128(t_llb.line, ctx->resv_line));
    else
        same = (t_llb.ea == ea && spu_line_eq_128(t_llb.line, ctx->resv_line));
    if (__builtin_expect(same, 1)) {
        if (t_llb.ctx != ctx) t_llb.ctx = ctx;
        if (t_llb.same < 0xFFFFFFF0u) t_llb.same++;
        { extern SPU_THREAD_LOCAL unsigned long long g_spu_spin_polls; g_spu_spin_polls++; }
        extern
#if defined(_MSC_VER)
        __declspec(thread)
#else
        __thread
#endif
        int g_spu_async_task_tls;
        extern volatile int g_v242a_llspin;
        if (__builtin_expect(t_llb.same < 2000u && !g_spu_async_task_tls && !g_v242a_llspin, 1))
            return;
        spu_getllar_backoff_thresholds(ctx, ea);
    } else {
        t_llb.ctx = ctx; t_llb.ea = ea; t_llb.same = 0;
        spu_line_copy_128(t_llb.line, ctx->resv_line);
        extern
#if defined(_MSC_VER)
        __declspec(thread)
#else
        __thread
#endif
        int g_spu_async_task_tls;
        if (__builtin_expect(g_spu_async_task_tls != 0, 0)) {
            extern long long spu_task_last_change_us(int set);
            extern void ps3_ftl(int, uint32_t, uint32_t);
            spu_task_last_change_us(1);
            ps3_ftl(2, ea, 0);
        }
    }
}

/* Out of line so the reservation path can tail-call it after unlocking: the
 * first-reserve path should not carry backoff diagnostics/TLS-copy code or a
 * stack protector frame from the fallback clock. */
static __attribute__((noinline)) void spu_getllar_backoff(spu_context* ctx, uint32_t ea, uint32_t cfg)
{
    if (!spu_getllar_backoff_on(cfg)) { t_llb.ctx = NULL; return; }
    spu_getllar_backoff_common(ctx, ea, 0);
}

static __attribute__((noinline)) void spu_getllar_backoff_fast_miss(spu_context* ctx, uint32_t ea)
{
    spu_getllar_backoff_common(ctx, ea, 1);
}

static inline __attribute__((always_inline)) void spu_getllar_backoff_fast(spu_context* ctx, uint32_t ea, uint32_t cfg)
{
    if (!spu_getllar_backoff_on(cfg)) return;
    /* Repeated GETLLAR poll on the same ctx/ea: stay in this leaf path with
     * no TLS line compare/copy and no out-of-line frame until the spin
     * thresholds actually trip. Mismatches and threshold trips go out of line. */
    if (__builtin_expect(!g_spu_bo_reset && t_llb.ctx == ctx && t_llb.ea == ea, 1)) {
        if (t_llb.same < 0xFFFFFFF0u) t_llb.same++;
        { extern SPU_THREAD_LOCAL unsigned long long g_spu_spin_polls; g_spu_spin_polls++; }
        extern
#if defined(_MSC_VER)
        __declspec(thread)
#else
        __thread
#endif
        int g_spu_async_task_tls;
        extern volatile int g_v242a_llspin;
        if (__builtin_expect(t_llb.same < 2000u && !g_spu_async_task_tls && !g_v242a_llspin, 1))
            return;
        spu_getllar_backoff_thresholds(ctx, ea);
        return;
    }
    spu_getllar_backoff_fast_miss(ctx, ea);
}

/* Returns 1 if `ea` (128-byte aligned) lies on an already-committed 64 KB guest page.
 * Because `ea` is 128-byte aligned, [ea, ea+127] never crosses a 64 KB boundary. */
static inline int spu_atomic_ea_committed_fast(uint32_t ea)
{
    extern uint8_t g_vm_page_bitmap[65536 / 8];
    const uint32_t pg = ea >> 16;
    return vm_base != NULL && ((g_vm_page_bitmap[pg >> 3] >> (pg & 7u)) & 1u) != 0u;
}

static __attribute__((noinline, cold)) void spu_putllc_why_fail(spu_context* ctx, uint32_t ea, int reason)
{
    if ((spu_ch_cfg_get() & SPU_CH_CFG_PUTLLC_WHY) == 0u) return;
    static unsigned long long n_noresv, n_ea, n_line, total;
    if (reason == 0)      n_noresv++;
    else if (reason == 1) n_ea++;
    else                  n_line++;
    if ((++total % 500000) == 0) {
        fprintf(stderr, "[putllc-why] %llu fails: no-reservation=%llu"
                        " ea-mismatch=%llu line-changed=%llu"
                        " (last ea=0x%08X img=%d resv_ea=0x%08X getllar=%llu)\n",
                total, n_noresv, n_ea, n_line, ea, ctx->image_id,
                ctx->resv_ea, (unsigned long long)ctx->dbg_getllar);
        fflush(stderr);
    }
}

/* Split atomic fast helpers keep the overwhelmingly hot repeated-GETLLAR poll
 * (SPURS lock-free queue spin) in its own leaf frame, away from the PUTLLC
 * commit diff/CAS locals and the PUTLLUC diagnostic hooks. */
static __attribute__((noinline)) void spu_atomic_getllar_reserve_fast(
    spu_context* ctx, uint32_t ea, uint32_t cfg)
{
    if (__builtin_expect(spu_ch_load_int_v(&g_yz_lockstep_on) == 1, 0)) yz_lockstep_tick(ctx);
    spu_lockline_lock_ea(ea);
    spu_coh_reserve(ctx, ea);
    /* Recompute ls/mem after the calls so only ctx/ea/cfg stay live across
     * them (smaller callee-saved frame on the reservation path). */
    uint8_t* const ls = ctx->ls + (ctx->mfc_lsa & SPU_LS_MASK);
    uint8_t* const mem = vm_base + ea;
    spu_line_copy_128_x2(ls, ctx->resv_line, mem);
    ctx->resv_ea = ea;
    __atomic_store_n(&ctx->resv_valid, 1, __ATOMIC_RELEASE);
    ctx->atomic_stat = 4;
    spu_lockline_unlock_ea(ea);
    spu_getllar_backoff(ctx, ea, cfg);
}

static __attribute__((noinline)) void spu_atomic_getllar_tick_fast(
    spu_context* ctx, uint32_t ea, uint32_t cfg)
{
    yz_lockstep_tick(ctx);
    ctx->atomic_stat = 4;
    spu_getllar_backoff_fast(ctx, ea, cfg);
}

static __attribute__((noinline)) void spu_atomic_getllar_fast(
    spu_context* ctx, uint32_t ea, uint32_t cfg)
{
    if (__builtin_expect(
            __atomic_load_n(&ctx->resv_valid, __ATOMIC_ACQUIRE) &&
            ctx->resv_ea == ea &&
            (cfg & SPU_CH_CFG_LLAR_FAST) != 0u &&
            !(spu_ch_load_int_v(&g_abx) & 0x400000), 1)) {
        uint8_t* const mem = vm_base + ea;
        uint8_t* const ls = ctx->ls + (ctx->mfc_lsa & SPU_LS_MASK);
        if (spu_line_eq_and_copy_128_if_eq(ls, mem, ctx->resv_line)) {
            if (__builtin_expect(spu_ch_load_int_v(&g_yz_lockstep_on) == 1, 0)) {
                spu_atomic_getllar_tick_fast(ctx, ea, cfg);
                return;
            }
            ctx->atomic_stat = 4;
            spu_getllar_backoff_fast(ctx, ea, cfg);
            return;
        }
    }
    spu_atomic_getllar_reserve_fast(ctx, ea, cfg);
}

static __attribute__((noinline)) void spu_atomic_putllc_fast(
    spu_context* ctx, uint32_t ea)
{
    /* If no live reservation exists, no peer notify can be in flight for it:
     * fail immediately without taking the stripe lock. */
    if (__builtin_expect(!__atomic_load_n(&ctx->resv_valid, __ATOMIC_ACQUIRE), 0)) {
        ctx->atomic_stat = 1;
        return;
    }
    spu_lockline_lock_ea(ea);
    int ok = 0;
    if (__builtin_expect(ctx->resv_valid && ctx->resv_ea == ea, 1)) {
        uint8_t* const ls = ctx->ls + (ctx->mfc_lsa & SPU_LS_MASK);
        uint8_t* const mem = vm_base + ea;
        const uint64_t ed = spu_line_eq_diff32_128(mem, ls, ctx->resv_line);
        if (__builtin_expect(ed != 0u, 1))
            ok = spu_putllc_commit_diff_fast(mem, ls, ctx->resv_line, (uint32_t)(ed >> 1));
    }
    spu_coh_putllc_unlock(ctx, ea, ok);
    if (ok) {
        extern unsigned char g_rsx_watch_pg[]; extern void rsx_watch_on_write(uint32_t, uint32_t);
        if (__builtin_expect(g_rsx_watch_pg[ea >> 12] == 1u, 0)) rsx_watch_on_write(ea, 128u);
        if (__builtin_expect(g_spu_line_commit_hook != NULL, 0))
            g_spu_line_commit_hook(ea);
        extern volatile uint32_t g_ftl_line; extern void ps3_ftl(int, uint32_t, uint32_t);
        if (__builtin_expect(g_ftl_line + 1u > 1u && ea == g_ftl_line, 0))
            ps3_ftl(4, ea, MFC_PUTLLC_CMD);
    }
}
/* SPU_PUTLLC_DIFF=0 diagnostic mode: old unconditional 128-byte memcpy after
 * the line compare. Out of line so the default CAS path checks no mode flag
 * while holding the stripe lock. */
static __attribute__((noinline)) void spu_atomic_putllc_memcpy_fast(
    spu_context* ctx, uint32_t ea)
{
    if (__builtin_expect(!__atomic_load_n(&ctx->resv_valid, __ATOMIC_ACQUIRE), 0)) {
        ctx->atomic_stat = 1;
        return;
    }
    spu_lockline_lock_ea(ea);
    int ok = 0;
    if (__builtin_expect(ctx->resv_valid && ctx->resv_ea == ea, 1)) {
        uint8_t* const ls = ctx->ls + (ctx->mfc_lsa & SPU_LS_MASK);
        uint8_t* const mem = vm_base + ea;
        if (spu_line_eq_128(mem, ctx->resv_line)) {
            if (__builtin_expect(g_dep_trace_enabled != 0, 0))
                dep_note_span(ea, mem, ls, 128, 1, ctx->pc, (uint32_t)ctx->image_id << 16);
            spu_line_copy_128(mem, ls);
            ok = 1;
        }
    }
    spu_coh_putllc_unlock(ctx, ea, ok);
    if (ok) {
        extern unsigned char g_rsx_watch_pg[]; extern void rsx_watch_on_write(uint32_t, uint32_t);
        if (__builtin_expect(g_rsx_watch_pg[ea >> 12] == 1u, 0)) rsx_watch_on_write(ea, 128u);
        if (__builtin_expect(g_spu_line_commit_hook != NULL, 0))
            g_spu_line_commit_hook(ea);
        extern volatile uint32_t g_ftl_line; extern void ps3_ftl(int, uint32_t, uint32_t);
        if (__builtin_expect(g_ftl_line + 1u > 1u && ea == g_ftl_line, 0))
            ps3_ftl(4, ea, MFC_PUTLLC_CMD);
    }
}

static __attribute__((noinline)) void spu_atomic_putlluc_fast(
    spu_context* ctx, uint32_t ea)
{
    spu_lockline_lock_ea(ea);
    uint8_t* const ls = ctx->ls + (ctx->mfc_lsa & SPU_LS_MASK);
    uint8_t* const mem = vm_base + ea;
    spu_line_copy_128(mem, ls);
    spu_coh_putlluc_unlock(ctx, ea);
    { extern unsigned char g_rsx_watch_pg[]; extern void rsx_watch_on_write(uint32_t, uint32_t);
      if (__builtin_expect(g_rsx_watch_pg[ea >> 12] == 1u, 0)) rsx_watch_on_write(ea, 128u); }
    if (__builtin_expect(g_spu_line_commit_hook != NULL, 0))
        g_spu_line_commit_hook(ea);
    { extern volatile uint32_t g_ftl_line; extern void ps3_ftl(int, uint32_t, uint32_t);
      if (__builtin_expect(g_ftl_line + 1u > 1u && ea == g_ftl_line, 0))
          ps3_ftl(4, ea, MFC_PUTLLUC_CMD); }
}

/* Shared lean atomic fast path called directly from spu_wrch_mfc_atomic_dispatch when no
 * LANEPROF, barrier watch, or atomic diagnostic env var is active. Inlined (single call site)
 * to drop one call frame per GETLLAR/PUTLLC/PUTLLUC. Returns 1 if handled. */
static inline __attribute__((always_inline)) int spu_mfc_atomic_fast(spu_context* ctx, uint32_t cmd, uint32_t cfg)
{
    const uint32_t ea = ctx->mfc_eal & ~(uint32_t)(MFC_ATOMIC_LINE - 1);
    uint8_t* const vm = vm_base;
    {
        extern uint8_t g_vm_page_bitmap[65536 / 8];
        const uint32_t pg = ea >> 16;
        if (__builtin_expect(vm == NULL ||
                             ((g_vm_page_bitmap[pg >> 3] >> (pg & 7u)) & 1u) == 0u, 0))
            return 0;
    }
    if (__builtin_expect(cmd == MFC_GETLLAR_CMD, 1)) {
        spu_atomic_getllar_fast(ctx, ea, cfg);
        return 1;
    }
    if (cmd == MFC_PUTLLC_CMD) {
        if (__builtin_expect((cfg & SPU_CH_CFG_PUTLLC_DIFF_OFF) != 0u, 0))
            spu_atomic_putllc_memcpy_fast(ctx, ea);
        else
            spu_atomic_putllc_fast(ctx, ea);
        return 1;
    }
    if ((cmd & ~0x08u) == MFC_PUTLLUC_CMD) {
        spu_atomic_putlluc_fast(ctx, ea);
        return 1;
    }
    return 0;
}

/* Returns 1 if `cmd` is an atomic line op and was handled here, else 0. */
static int spu_mfc_atomic(spu_context* ctx, uint32_t cmd)
{
    /* Classify FIRST. Every MFC_Cmd write lands here, and only the switch at
     * the bottom used to filter -- so the uncommitted-EA guard below reported
     * ORDINARY DMA as `[spu-atomic]`. A plain put (0x20) to a garbage EA read
     * as an atomic spin, which is a genuinely misleading place to start
     * debugging from. Non-atomic commands belong to the DMA engine. */
    if (cmd != MFC_GETLLAR_CMD && cmd != MFC_PUTLLC_CMD &&
        cmd != MFC_PUTLLUC_CMD && cmd != MFC_PUTQLLUC_CMD)
        return 0;
    const uint32_t cfg = spu_ch_cfg_get();

    uint32_t ea  = ctx->mfc_eal & ~(uint32_t)(MFC_ATOMIC_LINE - 1);
    uint32_t lsa = ctx->mfc_lsa & SPU_LS_MASK;
    uint8_t* ls  = &ctx->ls[lsa];
    uint8_t* mem = vm_base + ea;

    if (__builtin_expect((cfg & SPU_CH_CFG_ATOM_DIAG) != 0u, 0)) {
        if (cfg & SPU_CH_CFG_POLLTRACE) {
            static uint64_t s_n = 0; static uint32_t s_lastea = 0;
            if ((++s_n % 2000000) == 0 || ea != s_lastea) {
                if ((s_n % 2000000) == 0)
                    fprintf(stderr, "[atomcnt] %llu atomic ops; last cmd=0x%X ea=0x%08X\n",
                            (unsigned long long)s_n, cmd, ea);
                s_lastea = ea;
            }
        }
        if (s_spu_atomtrace_cap) {
            static int _a=0;
            if ((_a < s_spu_atomtrace_cap && _a++ < s_spu_atomtrace_cap))
                fprintf(stderr, "[atom] cmd=0x%02X ea=0x%08X (img=%d)\n", cmd, ea, ctx->image_id);
        }
        if ((cfg & SPU_CH_CFG_ATOMTRACE) &&
            ctx->image_id==22 && cmd==0xD0 && mfc_ea_range_committed(ea,16)) {
            static int _c=0; if((_c < 24 && _c++ < 24)){
              uint8_t* m=vm_base+ea;
              #define BW(o) (((uint32_t)m[o]<<24)|((uint32_t)m[o+1]<<16)|((uint32_t)m[o+2]<<8)|m[o+3])
              fprintf(stderr,"[cri-atom] GETLLAR ea=0x%08X line[0..0x30]: %08X %08X %08X %08X | %08X %08X %08X %08X | %08X %08X %08X %08X\n",
                ea, BW(0),BW(4),BW(8),BW(0xC), BW(0x10),BW(0x14),BW(0x18),BW(0x1C), BW(0x20),BW(0x24),BW(0x28),BW(0x2C));
              #undef BW
            } }
        if ((cfg & (SPU_CH_CFG_CRI_CHAIN | SPU_CH_CFG_ATOMTRACE)) ==
             (SPU_CH_CFG_CRI_CHAIN | SPU_CH_CFG_ATOMTRACE) &&
            ea >= 0x0F000000u && ea < 0x0F001900u) {
            static int _t=0; if (vm_base && (_t < 24 && _t++ < 24)) {
                uint8_t* t = vm_base + 0x0F000000u;
                #define TW(o) (((uint32_t)t[o]<<24)|((uint32_t)t[o+1]<<16)|((uint32_t)t[o+2]<<8)|t[o+3])
                fprintf(stderr, "[tset] %s run=%08X rdy=%08X pnd=%08X ena=%08X sig=%08X wait=%08X | wid=%08X last=%02X\n",
                        cmd==0xD0?"GET":cmd==0xB4?"PUT":"?", TW(0x00), TW(0x10), TW(0x20), TW(0x30), TW(0x40), TW(0x50), TW(0x74), t[0x73]);
                #undef TW
            }
        }
    }

    /* Guard atomic line ops against an uncommitted/garbage EA. Because `ea` is
     * 128-byte aligned, checking its single 64 KB page bitmap bit suffices on the hot path. */
    if (__builtin_expect(!spu_atomic_ea_committed_fast(ea) && !mfc_ea_range_committed(ea, MFC_ATOMIC_LINE), 0)) {
        static int s_w = 0;
        if ((s_w < 16 && s_w++ < 16))
            fprintf(stderr, "[spu-atomic] cmd=0x%X ea=0x%08X pc=0x%05X img=%d uncommitted -- skipped\n",
                    cmd, ea, (uint32_t)ctx->pc & SPU_LS_MASK, ctx->image_id);
        if (cmd == MFC_GETLLAR_CMD) {
            memset(ls, 0, MFC_ATOMIC_LINE);
            ctx->resv_ea = ea; __atomic_store_n(&ctx->resv_valid, 0, __ATOMIC_RELEASE); ctx->atomic_stat = 4;
        } else {
            ctx->atomic_stat = 1;   /* PUTLLC failure (line "moved") */
        }
        return 1;
    }

    if (__builtin_expect((cfg & SPU_CH_CFG_ATOM_DIAG) != 0u, 0)) {
        if (cfg & SPU_CH_CFG_ATOM_EA) {
            static int s_ae_done = 0;
            const uint32_t s_aea = s_spu_atom_ea_addr;
            if (!s_ae_done) {
                s_ae_done = 1;
                if (s_aea) { extern uint32_t g_barrier_sync_watch;
                    g_barrier_sync_watch = s_aea; }
            }
            if (s_aea && ea == s_aea)
                spu_atom_ea_dump(ctx, cmd, ea, ls);
        }
    }
    /* Bink sync-line atomic trace (armed by the PPU-side producer probe). */
    { extern uint32_t g_barrier_sync_watch;
      uint32_t b = g_barrier_sync_watch;
      if (__builtin_expect(b != 0, 0) && ea >= (b & ~127u) && ea < ((b + 0xC0 + 127) & ~127u)) {
          static int _n = 0;
          if ((_n < 64 && _n++ < 64))
              fprintf(stderr, "[sync-atomic] %s img=%d pc=0x%05X ea=0x%08X\n",
                      cmd == MFC_GETLLAR_CMD ? "GETLLAR" :
                      cmd == MFC_PUTLLC_CMD ? "PUTLLC" : "PUTLLUC",
                      ctx->image_id, (uint32_t)ctx->pc, ea);
      } }
    switch (cmd) {
    case MFC_GETLLAR_CMD:
        /* v215 SPU_LLAR_FAST: fused compare+copy reuses the loaded snapshot YMM registers. */
        if ((cfg & SPU_CH_CFG_LLAR_FAST) != 0u && !(g_abx & 0x400000) &&
            __atomic_load_n(&ctx->resv_valid, __ATOMIC_ACQUIRE) && ctx->resv_ea == ea &&
            spu_line_eq_and_copy_128_if_eq(ls, mem, ctx->resv_line)) {
            if (__builtin_expect(g_yz_lockstep_on == 1, 0)) yz_lockstep_tick(ctx);
            if (__builtin_expect(g_spu_lp.on, 0)) { g_spu_lp.llar++; g_spu_lp.llar_rep++; }
            ctx->atomic_stat = 4;
            if (__builtin_expect(!spu_fast_runtime_cfg(cfg), 0)) ctx->dbg_getllar++;
            spu_getllar_backoff_fast(ctx, ea, cfg);
            return 1;
        }
        if (__builtin_expect(g_yz_lockstep_on == 1, 0)) yz_lockstep_tick(ctx);
        spu_lockline_lock_ea(ea);
        spu_coh_reserve(ctx, ea);

        /* ONE read of guest memory, written directly to both LS and resv_line. */
        spu_line_copy_128_x2(ls, ctx->resv_line, mem);
        if (__builtin_expect(g_spu_lp.on, 0)) {   /* v96a [LANEPROF]: is this lane re-polling a line nothing changed? */
            static SPU_THREAD_LOCAL uint32_t t_pea[4]; static SPU_THREAD_LOCAL uint8_t t_pln[4][MFC_ATOMIC_LINE];
            static SPU_THREAD_LOCAL unsigned t_pnext;
            int k = 0; while (k < 4 && t_pea[k] != ea + 1u) k++;
            g_spu_lp.llar++;
            if (k < 4) { if (spu_line_eq_128(t_pln[k], ctx->resv_line)) g_spu_lp.llar_rep++; }
            else { k = (int)(t_pnext++ & 3u); t_pea[k] = ea + 1u; }
            spu_line_copy_128(t_pln[k], ctx->resv_line);
        }
        ctx->resv_ea = ea;
        __atomic_store_n(&ctx->resv_valid, 1, __ATOMIC_RELEASE);
        ctx->atomic_stat = 4;
        if (__builtin_expect(!spu_fast_runtime_cfg(cfg), 0)) {
            ctx->dbg_getllar++;
            static SPU_THREAD_LOCAL uint32_t t_ea; static SPU_THREAD_LOCAL unsigned long t_n;
            if (ea != t_ea) { t_ea = ea; t_n = 0; }
            else if (++t_n == 4000000) {
                const uint8_t* m = vm_base + ea;
                fprintf(stderr, "[spu-spin] img=%d pc=0x%05X lr=0x%05X GETLLAR ea=0x%08X x4M; line:"
                                " %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X\n",
                        ctx->image_id, (unsigned)(ctx->pc & SPU_LS_MASK), ctx->gpr[0]._u32[0] & SPU_LS_MASK, ea,
                        m[0],m[1],m[2],m[3], m[4],m[5],m[6],m[7], m[8],m[9],m[10],m[11], m[12],m[13],m[14],m[15]);
            }
        }
        spu_lockline_unlock_ea(ea);
        spu_getllar_backoff(ctx, ea, cfg);
        if (__builtin_expect((cfg & SPU_CH_CFG_ATOM_DIAG) != 0u, 0)) {
            if ((cfg & SPU_CH_CFG_LLARWATCH) && ea == s_spu_llarwatch_ea) {
                static unsigned long ln;
                { static uint32_t seen[8]; static unsigned long cnt[8]; static int ns;
                  int f = -1;
                  for (int z = 0; z < ns; z++) if (seen[z] == lsa) { f = z; break; }
                  if (f < 0 && ns < 8) { f = ns; seen[ns] = lsa; cnt[ns] = 0; ns++; }
                  if (f >= 0) cnt[f]++;
                  if ((ln % 4096) == 0) {
                      fprintf(stderr, "[llar-lsa] %lu GETLLARs on 0x%08X;", ln, ea);
                      for (int z = 0; z < ns; z++)
                          fprintf(stderr, " lsa=0x%05X x%lu", seen[z], cnt[z]);
                      fprintf(stderr, "\n"); fflush(stderr);
                  } }
                if (++ln <= 8 || (ln % 256) == 0) {
                    const uint8_t* q = (const uint8_t*)ls;
                    const uint32_t landed = ((uint32_t)q[0] << 24) | ((uint32_t)q[1] << 16)
                                          | ((uint32_t)q[2] << 8) | q[3];
                    const uint8_t* m8 = (const uint8_t*)mem;
                    const uint32_t frommem = ((uint32_t)m8[0] << 24) | ((uint32_t)m8[1] << 16)
                                           | ((uint32_t)m8[2] << 8) | m8[3];
                    const uint8_t* mir = ctx->ls + 0x10800u;
                    const uint32_t mirw = ((uint32_t)mir[0] << 24) | ((uint32_t)mir[1] << 16)
                                        | ((uint32_t)mir[2] << 8) | mir[3];
                    fprintf(stderr, "[llar] n=%lu spu%u pc=0x%05X lsa=0x%05X"
                                    " ea=0x%08X mem=0x%08X landed=0x%08X"
                                    " mirror[0x10800]=0x%08X r90=0x%08X\n",
                            ln, (unsigned)(ctx->spu_id & 7u),
                            (uint32_t)ctx->pc & SPU_LS_MASK, lsa, ea,
                            frommem, landed, mirw, ctx->gpr[90]._u32[0]);
                    fflush(stderr);
                }
            }
        }
        return 1;

    case MFC_PUTLLC_CMD: {
        const int fast = spu_fast_runtime_cfg(cfg);
        if (__builtin_expect(!fast, 0)) g_spu_putllc_count++;
        { extern uint32_t g_barrier_sync_watch;
          uint32_t b = g_barrier_sync_watch;
          if (__builtin_expect(b != 0u, 0) && ea == (b & ~127u)) g_spu_putllc_sync_hit++; }
        if (__builtin_expect(fast && !(cfg & SPU_CH_CFG_ATOM_DIAG) &&
                             !__atomic_load_n(&ctx->resv_valid, __ATOMIC_ACQUIRE), 0)) {
            ctx->atomic_stat = 1;
            return 1;
        }
        spu_lockline_lock_ea(ea);
        int committed = 0;
        if (ctx->resv_valid && ctx->resv_ea == ea) {
            if (__builtin_expect((cfg & SPU_CH_CFG_PUTLLC_DIFF_OFF) != 0u, 0)) {
                if (spu_line_eq_128(mem, ctx->resv_line)) {
                    if (__builtin_expect(!fast, 0)) {
                        extern void spu_lockguard_check(spu_context*, uint32_t, const uint8_t*, uint32_t, const char*);
                        uint32_t put_who = ((uint32_t)ctx->image_id << 16) |
                            (((uint32_t)ctx->ls[0x1C8] << 24 | (uint32_t)ctx->ls[0x1C9] << 16 |
                              (uint32_t)ctx->ls[0x1CA] << 8 | ctx->ls[0x1CB]) & 0xFFFF);
                        spu_lockguard_check(ctx, ea, ls, MFC_ATOMIC_LINE, "PUTLLC");
                        dep_note_span(ea, mem, ls, 128, 1, ctx->pc, put_who);
                    }
                    spu_line_copy_128(mem, ls);
                    committed = 1;
                }
            } else {
                const uint64_t ed = spu_line_eq_diff32_128(mem, ls, ctx->resv_line);
                if (ed != 0u) {
                    const uint32_t diff = (uint32_t)(ed >> 1);
                    uint32_t put_who = 0u;
                    if (__builtin_expect(!fast, 0)) {
                        extern void spu_lockguard_check(spu_context*, uint32_t, const uint8_t*, uint32_t, const char*);
                        spu_lockguard_check(ctx, ea, ls, MFC_ATOMIC_LINE, "PUTLLC");
                        put_who = ((uint32_t)ctx->image_id << 16) |
                            (((uint32_t)ctx->ls[0x1C8] << 24 | (uint32_t)ctx->ls[0x1C9] << 16 |
                              (uint32_t)ctx->ls[0x1CA] << 8 | ctx->ls[0x1CB]) & 0xFFFF);
                    }
                    committed = spu_putllc_commit_diff(mem, ls, ctx->resv_line, diff, ea, ctx->pc, put_who, fast);
                } else if (__builtin_expect((cfg & SPU_CH_CFG_ATOM_DIAG) != 0u, 0)) {
                    spu_putllc_why_fail(ctx, ea, 2);
                }
            }
        } else if (__builtin_expect((cfg & SPU_CH_CFG_ATOM_DIAG) != 0u, 0)) {
            spu_putllc_why_fail(ctx, ea, !ctx->resv_valid ? 0 : 1);
        }
        /* Clear our own reservation + active bit FIRST so spu_coh_notify_write skips self. */
        __atomic_store_n(&ctx->resv_valid, 0, __ATOMIC_RELEASE);
        spu_coh_release_locked(ctx, ea);
        if (committed) {
            if (__builtin_expect((cfg & SPU_CH_CFG_PUTLLC_WHY) != 0u, 0)) {
                static unsigned long long n;
                if ((++n % 100000) == 1) {
                    uint32_t w[8] = {0,0,0,0,0,0,0,0};
                    for (int _i = 0; _i < 8; _i++) {
                        uint32_t t = 0;
                        memcpy(&t, (const unsigned char*)ctx->ls + ((lsa + _i*4) & SPU_LS_MASK), 4);
                        w[_i] = __builtin_bswap32(t);
                    }
                    fprintf(stderr, "[putllc-ok] %llu: img=%d ctx=%p ea=0x%08X"
                                    " line=%08X %08X %08X %08X %08X %08X %08X %08X\n",
                            n, ctx->image_id, (void*)ctx, ea,
                            w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
                }
            }
            spu_coh_notify_write(ea);
            ctx->atomic_stat = 0;
        } else {
            ctx->atomic_stat = 1;
        }
        { extern uint32_t g_barrier_sync_watch;
          uint32_t b = g_barrier_sync_watch;
          if (__builtin_expect(b != 0u, 0) && ea >= (b & ~127u) && ea < ((b + 0xC0 + 127) & ~127u)) {
              static int _n = 0;
              if ((_n < 96 && _n++ < 96) && ctx->atomic_stat == 0) {
                  uint32_t sn = ((uint32_t)ctx->ls[0x1C8]<<24)|((uint32_t)ctx->ls[0x1C9]<<16)|
                                ((uint32_t)ctx->ls[0x1CA]<<8)|ctx->ls[0x1CB];
                  const uint8_t* r = vm_base + b + 0x70;
                  fprintf(stderr, "[sync-atomic] PUTLLC-OK spuNum=%u ea=+0x%X lanes@row3={%u %u %u %u %u %u %u}\n",
                          sn, ea - b,
                          (r[2]<<8)|r[3],(r[4]<<8)|r[5],(r[6]<<8)|r[7],(r[8]<<8)|r[9],
                          (r[10]<<8)|r[11],(r[12]<<8)|r[13],(r[14]<<8)|r[15]);
              }
          } }
        if (__builtin_expect((cfg & SPU_CH_CFG_ATOM_DIAG) != 0u, 0)) {
            if ((cfg & SPU_CH_CFG_ATOM_EA) && s_spu_atom_ea_addr &&
                ea == s_spu_atom_ea_addr)
                fprintf(stderr, "[atom-ea] PUTLLC %s lr=0x%05X ea=0x%08X\n",
                        ctx->atomic_stat ? "FAIL" : "OK",
                        ctx->gpr[0]._u32[0] & SPU_LS_MASK, ea);
        }
        spu_lockline_unlock_ea(ea);
        if (ctx->atomic_stat == 0 && __builtin_expect(g_spu_line_commit_hook != NULL, 0))
            g_spu_line_commit_hook(ea);
        { extern volatile uint32_t g_ftl_line; extern void ps3_ftl(int, uint32_t, uint32_t);
          if (ctx->atomic_stat == 0 && __builtin_expect(g_ftl_line + 1u > 1u && ea == g_ftl_line, 0))
              ps3_ftl(4, ea, MFC_PUTLLC_CMD); }
        return 1;
    }

    case MFC_PUTLLUC_CMD:
    case MFC_PUTQLLUC_CMD:
        spu_lockline_lock_ea(ea);
        if (__builtin_expect(!spu_fast_runtime_cfg(cfg), 0)) {
            extern void spu_lockguard_check(spu_context*, uint32_t, const uint8_t*, uint32_t, const char*);
            spu_lockguard_check(ctx, ea, ls, MFC_ATOMIC_LINE, "PUTLLUC");
            dep_note_span(ea, mem, ls, MFC_ATOMIC_LINE, 2, ctx->pc, (uint32_t)ctx->image_id << 16);
        }
        spu_line_copy_128(mem, ls);                    /* unconditional store */
        spu_coh_notify_write(ea);
        __atomic_store_n(&ctx->resv_valid, 0, __ATOMIC_RELEASE);
        ctx->atomic_stat = 2;                          /* PUTLLUC complete */
        spu_coh_release_locked(ctx, ea);
        spu_lockline_unlock_ea(ea);
        { extern unsigned char g_rsx_watch_pg[]; extern void rsx_watch_on_write(uint32_t, uint32_t);
          if (__builtin_expect(g_rsx_watch_pg[ea >> 12] == 1u, 0)) rsx_watch_on_write(ea, 128u); }
        if (__builtin_expect(g_spu_line_commit_hook != NULL, 0))
            g_spu_line_commit_hook(ea);
        { extern volatile uint32_t g_ftl_line; extern void ps3_ftl(int, uint32_t, uint32_t);
          if (__builtin_expect(g_ftl_line + 1u > 1u && ea == g_ftl_line, 0))
              ps3_ftl(4, ea, MFC_PUTLLUC_CMD); }
        return 1;

    default:
        return 0;
    }
}

static inline int channel_is_mfc(uint32_t ch)
{
    return (ch - MFC_LSA <= (uint32_t)(MFC_RdAtomicStat - MFC_LSA)) ||
           ch == MFC_WrMSSyncReq || ch == MFC_RdTagMask;
}

/* ===========================================================================
 * Channel write
 * ===========================================================================*/
static inline u128 spu_ch_ret_u32(uint32_t v)
{
    /* Avoids GCC union-to-stack materialization and 4B->8B STLF stalls (~18 cyc/call on Zen 2). */
    u128 r;
    const uint64_t z = 0;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    const uint64_t lo = (uint64_t)v << 32;
#else
    const uint64_t lo = (uint64_t)v;
#endif
    memcpy(&r, &lo, 8);
    memcpy(((uint8_t*)&r) + 8, &z, 8);
    return r;
}

static void spu_wrch_impl(spu_context* ctx, uint32_t channel, u128 value);
static __attribute__((noinline, cold)) void spu_list_stall_park_slow(
    spu_context* ctx, uint32_t next_elem_lsa, uint32_t remaining,
    uint32_t dest_lsa, uint32_t base_cmd)
{
    const uint32_t t = ctx->mfc_tag & 0x1Fu;
    mfc_engine* mfc = mfc_for(ctx);
    mfc->tag_completed &= ~(1u << t);
    ctx->list_stall_elem_lsa[t]  = next_elem_lsa & SPU_LS_MASK;
    ctx->list_stall_remaining[t] = remaining;
    ctx->list_stall_dest_lsa[t]  = dest_lsa;
    ctx->list_stall_ea_base[t]   = 0ull;
    ctx->list_stall_cmd[t]       = base_cmd;
    ctx->list_stall_mask |= (1u << t);
    ctx->list_stall_stat |= (1u << t);
    __atomic_fetch_or(&ctx->event_status, 0x2u, __ATOMIC_SEQ_CST);
    { extern void* volatile g_sn_defer_ctx;
      extern volatile unsigned g_sn_defer;
      extern unsigned spu_sn_defer_ticks(void);
      unsigned d = spu_sn_defer_ticks();
      if (d) { g_sn_defer_ctx = (void*)ctx; g_sn_defer = d; } }
    spu_ch_wake(ctx);
}

static void spu_wrch_impl(spu_context* ctx, uint32_t channel, u128 value);
static __attribute__((noinline)) void spu_wrch_slow(spu_context* ctx, uint32_t channel, u128 value)
{
    if (__builtin_expect(g_spu_lp.on, 0)) {
        uint64_t t0 = spu_lp_begin();
        spu_wrch_impl(ctx, channel, value);
        if (__builtin_expect(t0 != 0, 0)) {
            int cat = LP_WRCH;
            if (channel == MFC_Cmd) {
                uint32_t c = value._u32[0];
                cat = (c == MFC_GETLLAR_CMD || c == MFC_PUTLLC_CMD || c == MFC_PUTLLUC_CMD || c == MFC_PUTQLLUC_CMD) ? LP_ATOM : LP_DMA;
            }
            spu_lp_end(t0, cat);
        } else spu_lp_end(0, 0);
        return;
    }
    spu_wrch_impl(ctx, channel, value);
}
/* Cold channel-write diagnostics: called only when the cached config word has
 * the corresponding bit set, so the normal write path pays one branch. */
static __attribute__((noinline, cold)) void spu_wrch_chhist(uint32_t channel)
{
    static unsigned long long w[128]; static unsigned long long n;
    w[channel & 127]++;
    if ((++n % (unsigned long long)s_spu_chhist_n) == 0) {
        fprintf(stderr, "[chw] %llu writes:%c", n, 10);
        for (int i = 0; i < 128; i++) if (w[i])
            fprintf(stderr, "   wrch ch%-3d %llu%c", i, w[i], 10);
    }
}
static __attribute__((noinline, cold)) void spu_wrch_mbox_diag_out(
    spu_context* ctx, uint32_t v, uint32_t cfg)
{
    if (cfg & SPU_CH_CFG_DBG_MBOX) {
        static unsigned long _n = 0;
        if (++_n <= 24)
            fprintf(stderr, "[spu-outmbox] spu=%X wrote 0x%08X depth=%u\n",
                    ctx->spu_id, v, (unsigned)ctx->ch_out_mbox.count);
    }
    if (cfg & SPU_CH_CFG_MBOXTRACE)
        fprintf(stderr, "[spu-mbox] OUT  grp=0x%X spu=0x%X val=0x%08X\n",
                ctx->spu_group_id, ctx->spu_id, v);
}
static __attribute__((noinline, cold)) void spu_wrch_mbox_diag_intr(
    spu_context* ctx, uint32_t v)
{
    fprintf(stderr, "[spu-mbox] INTR grp=0x%X spu=0x%X val=0x%08X\n",
            ctx->spu_group_id, ctx->spu_id, v);
}
static __attribute__((noinline)) void spu_wrch_mfc_list_fast(spu_context* ctx, uint32_t v, uint32_t cfg);
/* Wave 53B: does [m_lsa, m_lsa+sz) intersect any resident code overlay span?
 * One predictable branch when no code overlay is resident (the common case);
 * otherwise lets data DMAs elsewhere in LS stay on the inline SIMD fast path. */
static inline __attribute__((always_inline)) int spu_rc_overlaps_lsa(
    const spu_context* ctx, uint32_t m_lsa, uint32_t sz)
{
    if (__builtin_expect(
            (ctx->resident_code[0].image_id | ctx->resident_code[1].image_id |
             ctx->resident_code[2].image_id | ctx->resident_code[3].image_id) == 0u, 1))
        return 0;
    const uint32_t end = m_lsa + sz;
    for (unsigned i = 0; i < 4u; i++) {
        if (!ctx->resident_code[i].image_id) continue;
        const uint32_t base = ctx->resident_code[i].lsa;
        const uint32_t rend = base + ctx->resident_code[i].size;
        if (m_lsa < rend && end > base) return 1;
    }
    return 0;
}
/* Cold variant for the DMA-list loop: rc_any is already known nonzero, and keeping
 * the resident-code scan out of line shrinks the hot loop's register pressure. */
static __attribute__((noinline, cold)) int spu_rc_overlaps_lsa_any(
    const spu_context* ctx, uint32_t m_lsa, uint32_t sz)
{
    const uint32_t end = m_lsa + sz;
    for (unsigned i = 0; i < 4u; i++) {
        if (!ctx->resident_code[i].image_id) continue;
        const uint32_t base = ctx->resident_code[i].lsa;
        const uint32_t rend = base + ctx->resident_code[i].size;
        if (m_lsa < rend && end > base) return 1;
    }
    return 0;
}
/* Tail continuations for the channel-command fast dispatcher. Keeping every
 * branch that needs a returning call in one of these helpers leaves
 * spu_wrch_mfc_cmd_fast call-free on its hot GET/PUT path. */
static __attribute__((noinline)) void spu_wrch_mfc_cmd_slow(spu_context* ctx, uint32_t v)
{
    spu_wrch_slow(ctx, MFC_Cmd, spu_ch_ret_u32(v));
}
static __attribute__((noinline)) void spu_put_post_copy_slow(
    spu_context* ctx, uint32_t ea, uint32_t sz, uint32_t a0, uint32_t a1, int need_notify)
{
    if (need_notify) spu_coh_notify_span_slow(ctx, a0, a1);
    void (*const put_hook)(uint32_t, uint32_t) = g_spu_put_hook;
    if (put_hook != NULL) put_hook(ea, sz);
}
/* Single-line tail: keeps only ctx/a0/need_notify live across the copy, and
 * reloads the transfer EA/size from ctx (unchanged by the channel op). */
static __attribute__((noinline)) void spu_put_post_copy_line_slow(
    spu_context* ctx, uint32_t a0, int need_notify)
{
    if (need_notify) spu_coh_notify_span_slow(ctx, a0, a0);
    void (*const put_hook)(uint32_t, uint32_t) = g_spu_put_hook;
    if (put_hook != NULL) put_hook(ctx->mfc_eal, ctx->mfc_size);
}
/* Wave 45A: lean MFC_Cmd fast path (no redundant wf/ab_mask/channel checks, u32 arg only,
 * GETL/PUTL outlined to keep GET/PUT/atomic tight in Zen 2's 32 KiB L1i).
 * Wave 57C: GET/PUT share one hoisted validation block (bounds, eah/list-stall,
 * vm_base, fast-runtime gates) instead of duplicating it in both branches.
 * Pass 4: plain GET/PUT, atomic, and list paths are separate tail-called
 * helpers, so the top dispatcher is call-free (all edges are tail jumps) and
 * GETLLAR/PUTLLC/PUTLLUC execute without a dispatcher call/prologue. */
/* Pass 5: GET and PUT bodies are separate tail-called helpers so each keeps
 * its own smaller frame/code footprint (the GET path has no coherence fence,
 * the PUT path has no overlay validation). Shared validation stays in the
 * tiny leaf dispatcher below, which needs no frame. */
/* Non-multiple-of-16 GET/PUT spans take spu_dma_copy's out-of-line overlap
 * helper, which forces the leaf exact-size paths to preserve context
 * callee-saved registers across a call. Tail-call these helpers instead so the
 * validated 16-byte-multiple spans stay frame-free straight-line SIMD moves. */
static __attribute__((noinline)) void spu_wrch_mfc_plain_get_irregular_fast(
    spu_context* ctx)
{
    const uint32_t m_lsa = ctx->mfc_lsa & SPU_LS_MASK;
    const uint32_t ea = ctx->mfc_eal;
    const uint32_t sz = ctx->mfc_size;
    spu_ch_dma_copy_irregular(ctx->ls + m_lsa, vm_base + ea, sz);
}
static __attribute__((noinline)) void spu_wrch_mfc_plain_get_fast(
    spu_context* ctx, uint32_t v)
{
    extern uint8_t g_vm_page_bitmap[65536 / 8];
    extern int g_spu_ovl_fast_skip;
    extern volatile int g_occ_live;
    const uint32_t m_lsa = ctx->mfc_lsa & SPU_LS_MASK;
    const uint32_t ea = ctx->mfc_eal;
    const uint32_t sz = ctx->mfc_size;
    if (__builtin_expect(
            (sz < 512u || m_lsa >= 0x8000u) &&
            !spu_rc_overlaps_lsa(ctx, m_lsa, sz) &&
            !(ctx->image_id == 2 && m_lsa == 0xC00u) &&
            ((g_spu_ovl_fast_skip ^ 1) | g_occ_live) == 0, 1) &&
        __builtin_expect(mfc_pg_range_ok(g_vm_page_bitmap, ea, sz), 1)) {
        if (__builtin_expect((sz & 15u) != 0u, 0)) {
            spu_wrch_mfc_plain_get_irregular_fast(ctx);
            return;
        }
        if (__builtin_expect(sz <= 128u, 1))
            spu_ch_dma_copy_aligned128(ctx->ls + m_lsa, vm_base + ea, sz);
        else
            spu_ch_dma_copy_large(ctx->ls + m_lsa, vm_base + ea, sz);
        return;
    }
    spu_wrch_mfc_cmd_slow(ctx, v);
}

/* Single-line PUT span with a non-multiple-of-16 size: same copy/fence/notify
 * tail as the fast path, kept out of line so the exact-size path needs no
 * callee-saved frame. */
static __attribute__((noinline)) void spu_wrch_mfc_plain_put_line_irregular_fast(
    spu_context* ctx, uint32_t a0)
{
    const uint32_t ea = ctx->mfc_eal;
    const uint32_t sz = ctx->mfc_size;
    const uint32_t m_lsa = ctx->mfc_lsa & SPU_LS_MASK;
    spu_dma_copy(vm_base + ea, ctx->ls + m_lsa, sz);
    spu_seq_cst_fence();
    const int need_notify = spu_ch_line_reserved_fast(a0);
    if (__builtin_expect(need_notify | (g_spu_put_hook != NULL), 0))
        spu_put_post_copy_line_slow(ctx, a0, need_notify);
}
static __attribute__((noinline)) void spu_wrch_mfc_plain_put_span_fast(
    spu_context* ctx, uint32_t v)
{
    extern uint8_t g_vm_page_bitmap[65536 / 8];
    {
        const uint32_t ea = ctx->mfc_eal;
        const uint32_t sz = ctx->mfc_size;
        const uint32_t a0 = ea & ~127u;
        const uint32_t a1 = (ea + sz - 1u) & ~127u;
        if (__builtin_expect(!spu_ch_range_reserved_multi(a0, a1), 1)) {
            const uint32_t cea = ctx->mfc_eal;
            const uint32_t csz = ctx->mfc_size;
            if (__builtin_expect(mfc_pg_range_ok(g_vm_page_bitmap, cea, csz), 1)) {
                const uint32_t m_lsa = ctx->mfc_lsa & SPU_LS_MASK;
                if (__builtin_expect((csz & 15u) == 0u, 1))
                    spu_ch_dma_copy_aligned128(vm_base + cea, ctx->ls + m_lsa, csz);
                else
                    spu_ch_dma_copy_irregular(vm_base + cea, ctx->ls + m_lsa, csz);
                spu_seq_cst_fence();
                const uint32_t ea2 = ctx->mfc_eal;
                const uint32_t sz2 = ctx->mfc_size;
                const uint32_t b0 = ea2 & ~127u;
                const uint32_t b1 = (ea2 + sz2 - 1u) & ~127u;
                const int need_notify = spu_ch_range_reserved_multi(b0, b1);
                if (__builtin_expect(need_notify | (g_spu_put_hook != NULL), 0)) {
                    const uint32_t ea3 = ctx->mfc_eal;
                    const uint32_t sz3 = ctx->mfc_size;
                    spu_put_post_copy_slow(ctx, ea3, sz3, ea3 & ~127u,
                                           (ea3 + sz3 - 1u) & ~127u, need_notify);
                }
                return;
            }
        }
    }
    spu_wrch_mfc_cmd_slow(ctx, v);
}
/* Pass-8: >128 B PUT spans always occupy at least two lines and use the
 * out-of-line large-copy loop; keep them out of the <=128 B cross-line helper
 * so neither path carries the other's frame or spills. Reloading EA/size from
 * ctx after the copy keeps only ctx/v live across the helper call. */
static __attribute__((noinline)) void spu_wrch_mfc_plain_put_large_fast(
    spu_context* ctx, uint32_t v)
{
    extern uint8_t g_vm_page_bitmap[65536 / 8];
    {
        const uint32_t ea = ctx->mfc_eal;
        const uint32_t sz = ctx->mfc_size;
        const uint32_t a0 = ea & ~127u;
        const uint32_t a1 = (ea + sz - 1u) & ~127u;
        if (__builtin_expect(!spu_ch_range_reserved_multi(a0, a1), 1)) {
            const uint32_t cea = ctx->mfc_eal;
            const uint32_t csz = ctx->mfc_size;
            if (__builtin_expect(mfc_pg_range_ok(g_vm_page_bitmap, cea, csz), 1)) {
                const uint32_t m_lsa = ctx->mfc_lsa & SPU_LS_MASK;
                spu_ch_dma_copy_large(vm_base + cea, ctx->ls + m_lsa, csz);
                spu_seq_cst_fence();
                const uint32_t ea2 = ctx->mfc_eal;
                const uint32_t sz2 = ctx->mfc_size;
                const uint32_t b0 = ea2 & ~127u;
                const uint32_t b1 = (ea2 + sz2 - 1u) & ~127u;
                const int need_notify = spu_ch_range_reserved_multi(b0, b1);
                if (__builtin_expect(need_notify | (g_spu_put_hook != NULL), 0)) {
                    const uint32_t ea3 = ctx->mfc_eal;
                    const uint32_t sz3 = ctx->mfc_size;
                    spu_put_post_copy_slow(ctx, ea3, sz3, ea3 & ~127u,
                                           (ea3 + sz3 - 1u) & ~127u, need_notify);
                }
                return;
            }
        }
    }
    spu_wrch_mfc_cmd_slow(ctx, v);
}
static __attribute__((noinline)) void spu_wrch_mfc_plain_put_fast(
    spu_context* ctx, uint32_t v, uint32_t cfg)
{
    extern uint8_t g_vm_page_bitmap[65536 / 8];
    extern uint32_t g_barrier_sync_watch;
    const uint32_t ea = ctx->mfc_eal;
    const uint32_t sz = ctx->mfc_size;
    if (__builtin_expect(g_barrier_sync_watch == 0u && spu_fast_runtime_cfg(cfg), 1)) {
        const uint32_t a0 = ea & ~127u;
        const uint32_t a1 = (ea + sz - 1u) & ~127u;
        /* The sz > 128 clause is implied by a0 == a1 (plain_fast already
         * validated ea + sz <= 2^32), but keeping it lets the compiler fold
         * the inlined spu_dma_copy's n <= 128 check here. */
        if (__builtin_expect(a0 != a1 || sz > 128u, 0)) {
            if (sz > 128u) spu_wrch_mfc_plain_put_large_fast(ctx, v);
            else spu_wrch_mfc_plain_put_span_fast(ctx, v);
            return;
        }
        /* Single-line span: a 128 B line never crosses a 64 KB page, so the
         * range check reduces to the line's own page bit (size 1 lets the
         * compiler fold away pg1 and keep this path free of an extra
         * callee-saved register). */
        if (__builtin_expect(!spu_ch_line_reserved_fast(a0), 1) &&
            __builtin_expect(mfc_pg_range_ok(g_vm_page_bitmap, a0, 1u), 1)) {
            if (__builtin_expect((sz & 15u) != 0u, 0)) {
                spu_wrch_mfc_plain_put_line_irregular_fast(ctx, a0);
                return;
            }
            const uint32_t m_lsa = ctx->mfc_lsa & SPU_LS_MASK;
            spu_ch_dma_copy_aligned128(vm_base + ea, ctx->ls + m_lsa, sz);
            spu_seq_cst_fence();
            const int need_notify = spu_ch_line_reserved_fast(a0);
            if (__builtin_expect(need_notify | (g_spu_put_hook != NULL), 0))
                spu_put_post_copy_line_slow(ctx, a0, need_notify);
            return;
        }
    }
    spu_wrch_mfc_cmd_slow(ctx, v);
}
static __attribute__((noinline)) void spu_wrch_mfc_plain_fast(
    spu_context* ctx, uint32_t v, uint32_t cfg)
{
    extern int g_spu_dma_fast;
    extern int g_spu_ls_watch_n;
    const uint32_t m_lsa = ctx->mfc_lsa & SPU_LS_MASK;
    const uint32_t ea = ctx->mfc_eal;
    const uint32_t sz = ctx->mfc_size;
    if (__builtin_expect(
            (sz - 1u) < 16384u &&
            (uint32_t)(ea - 0x10000u) <= (0xFFFF0000u - sz) &&
            (ea >> 28) != 0xCu &&
            m_lsa + sz <= SPU_LS_SIZE &&
            (ctx->mfc_eah | ctx->list_stall_mask) == 0u &&
            vm_base != NULL &&
            ((g_spu_dma_fast ^ 1) | g_spu_ls_watch_n) == 0, 1)) {
        if ((v - 0x40u) <= 2u)
            spu_wrch_mfc_plain_get_fast(ctx, v);
        else
            spu_wrch_mfc_plain_put_fast(ctx, v, cfg);
        return;
    }
    spu_wrch_mfc_cmd_slow(ctx, v);
}
/* Wave 30: lean atomic line ops bypassing spu_wrch_impl &
 * spu_mfc_atomic diagnostics. Separate tail-called helper keeps the plain
 * DMA path free of its callee-saved frame. */
static __attribute__((noinline)) void spu_wrch_mfc_atomic_dispatch(
    spu_context* ctx, uint32_t v, uint32_t cfg)
{
    extern uint32_t g_barrier_sync_watch;
    if (__builtin_expect(!(cfg & SPU_CH_CFG_ATOM_DIAG) &&
                         spu_fast_runtime_cfg(cfg) &&
                         g_barrier_sync_watch == 0u, 1)) {
        if (spu_mfc_atomic_fast(ctx, v, cfg)) return;
    }
    spu_wrch_mfc_cmd_slow(ctx, v);
}
static __attribute__((noinline)) void spu_wrch_mfc_cmd_fast(
    spu_context* ctx, uint32_t v, uint32_t cfg)
{
    if (__builtin_expect(!g_spu_lp.on, 1)) {
        if (((v - 0x20u) & ~0x20u) <= 2u) {
            spu_wrch_mfc_plain_fast(ctx, v, cfg);
            return;
        }
        if ((v & 0x80u) != 0u) {
            spu_wrch_mfc_atomic_dispatch(ctx, v, cfg);
            return;
        }
        if (((v - 0x24u) & ~0x20u) <= 2u) {
            spu_wrch_mfc_list_fast(ctx, v, cfg);
            return;
        }
    }
    spu_wrch_mfc_cmd_slow(ctx, v);
}

/* Wave 57C: prefetch the next DMA-list element's guest line while the current
 * element copies, so multi-element scatter/gather lists overlap L2/L3 misses.
 * The range checks mirror the per-element fast-path validation; prefetch is a
 * hint and never faults, so an uncommitted/unmapped next EA is harmless. */
static inline __attribute__((always_inline)) void spu_list_prefetch_next(
    const uint8_t* ep, uint32_t i, uint32_t num_elements, const uint8_t* vm)
{
    if (i + 1u < num_elements) {
        uint32_t nsf_be, neal_be;
        __builtin_memcpy(&nsf_be, ep + 8, 4);
        __builtin_memcpy(&neal_be, ep + 12, 4);
        const uint32_t nsf = __builtin_bswap32(nsf_be);
        const uint32_t neal = __builtin_bswap32(neal_be);
        const uint32_t nsz = nsf & 0x7FFFu;
        if (__builtin_expect(nsz != 0u && nsz <= 16384u &&
                             (uint32_t)(neal - 0x10000u) <= (0xFFFF0000u - nsz) &&
                             (neal >> 28) != 0xCu, 1)) {
            __builtin_prefetch((const void*)(vm + neal), 0, 3);
            if (nsz > 64u)
                __builtin_prefetch((const void*)(vm + neal + 64u), 0, 3);
        }
    }
}
/* Pass 5: split the GETL and PUTL loops into their own tail-called helpers.
 * Each keeps a single copy of the inline DMA copy (instead of both loops
 * sharing one large frame), while the shared validation stays in the leaf
 * dispatcher below. */
/* Rare per-element DMA fallback for the list fast loops. Out of line so the
 * inlined mfc_do_transfer fast/legacy validation machinery does not bloat the
 * vector-copy loops or spill their invariants. */
static __attribute__((noinline, cold)) int spu_list_elem_fallback(
    spu_context* ctx, uint32_t transfer_lsa, uint32_t eal, uint32_t xfer_size, uint32_t base_cmd)
{
    return mfc_do_transfer(ctx, transfer_lsa, (uint64_t)eal, xfer_size, base_cmd);
}
static __attribute__((noinline)) void spu_wrch_mfc_list_get_fast(
    spu_context* ctx, uint32_t v)
{
    extern uint8_t g_vm_page_bitmap[65536 / 8];
    extern int g_spu_dmastat_enabled;
    const uint32_t list_lsa = ctx->mfc_eal & SPU_LS_MASK;
    const uint32_t num_elements = ctx->mfc_size >> 3;
    const int dmastat = __builtin_expect(g_spu_dmastat_enabled, 0);
    if (__builtin_expect(dmastat, 0)) g_spu_dmastat.n_list++;
    if (__builtin_expect(num_elements == 0u, 0)) return;
    const int rc_any = (ctx->resident_code[0].image_id | ctx->resident_code[1].image_id |
                        ctx->resident_code[2].image_id | ctx->resident_code[3].image_id) != 0;
    uint32_t dest_lsa = ctx->mfc_lsa & SPU_LS_MASK;
    const uint32_t base_cmd = v & ~0x04u;
    uint8_t* const ls_base = ctx->ls;
    uint8_t* const vm = vm_base;
    const uint8_t* const pg_bm = g_vm_page_bitmap;
    const int img_is_2 = (ctx->image_id == 2);
    const uint8_t* ep = ls_base + list_lsa;
    for (uint32_t i = 0; i < num_elements; i++, ep += 8u) {
        spu_list_prefetch_next(ep, i, num_elements, vm);
        uint32_t sf_be, eal_be;
        __builtin_memcpy(&sf_be, ep, 4);
        __builtin_memcpy(&eal_be, ep + 4, 4);
        const uint32_t size_and_flags = __builtin_bswap32(sf_be);
        const uint32_t eal = __builtin_bswap32(eal_be);
        const uint32_t xfer_size = size_and_flags & 0x7FFFu;
        const int stall_notify = (int)(size_and_flags >> 31);
        if (xfer_size) {
            const uint32_t transfer_lsa = ((dest_lsa & ~15u) | (eal & 15u)) & SPU_LS_MASK;
            int done = 0;
            if (__builtin_expect(
                    xfer_size <= 16384u &&
                    transfer_lsa + xfer_size <= SPU_LS_SIZE &&
                    (uint32_t)(eal - 0x10000u) <= (0xFFFF0000u - xfer_size) &&
                    (eal >> 28) != 0xCu &&
                    (xfer_size < 512u || transfer_lsa >= 0x8000u) &&
                    !(img_is_2 && transfer_lsa == 0xC00u) &&
                    (!rc_any || !spu_rc_overlaps_lsa_any(ctx, transfer_lsa, xfer_size)) &&
                    mfc_pg_range_ok(pg_bm, eal, xfer_size), 1)) {
                if (__builtin_expect((xfer_size & 15u) == 0u, 1)) {
                    if (__builtin_expect(xfer_size <= 128u, 1))
                        spu_ch_dma_copy_aligned128(ls_base + transfer_lsa, vm + eal, xfer_size);
                    else
                        spu_ch_dma_copy_large(ls_base + transfer_lsa, vm + eal, xfer_size);
                } else {
                    spu_ch_dma_copy_irregular(ls_base + transfer_lsa, vm + eal, xfer_size);
                }
                if (__builtin_expect(dmastat, 0)) {
                    g_spu_dmastat.n_get++;
                    g_spu_dmastat.b_get += xfer_size;
                }
                done = 1;
            }
            if (__builtin_expect(!done, 0)) {
                if (spu_list_elem_fallback(ctx, transfer_lsa, eal, xfer_size, base_cmd) != 0)
                    return;
            }
            dest_lsa = (dest_lsa & ~15u) + ((xfer_size + 15u) & ~15u);
        }
        if (__builtin_expect(stall_notify != 0, 0)) {
            spu_list_stall_park_slow(ctx, list_lsa + (i + 1u) * 8u,
                                     num_elements - i - 1u, dest_lsa, base_cmd);
            return;
        }
    }
}
static __attribute__((noinline)) void spu_wrch_mfc_list_put_fast(
    spu_context* ctx, uint32_t v)
{
    extern uint8_t g_vm_page_bitmap[65536 / 8];
    extern int g_spu_dmastat_enabled;
    extern void (*g_spu_put_hook)(uint32_t ea, uint32_t size);
    const uint32_t list_lsa = ctx->mfc_eal & SPU_LS_MASK;
    const uint32_t num_elements = ctx->mfc_size >> 3;
    const int dmastat = __builtin_expect(g_spu_dmastat_enabled, 0);
    if (__builtin_expect(dmastat, 0)) g_spu_dmastat.n_list++;
    if (__builtin_expect(num_elements == 0u, 0)) return;
    uint32_t dest_lsa = ctx->mfc_lsa & SPU_LS_MASK;
    const uint32_t base_cmd = v & ~0x04u;
    uint8_t* const ls_base = ctx->ls;
    uint8_t* const vm = vm_base;
    const uint8_t* const pg_bm = g_vm_page_bitmap;
    void (*const put_hook)(uint32_t, uint32_t) = g_spu_put_hook;
    const uint8_t* ep = ls_base + list_lsa;
    for (uint32_t i = 0; i < num_elements; i++, ep += 8u) {
        spu_list_prefetch_next(ep, i, num_elements, vm);
        uint32_t sf_be, eal_be;
        __builtin_memcpy(&sf_be, ep, 4);
        __builtin_memcpy(&eal_be, ep + 4, 4);
        const uint32_t size_and_flags = __builtin_bswap32(sf_be);
        const uint32_t eal = __builtin_bswap32(eal_be);
        const uint32_t xfer_size = size_and_flags & 0x7FFFu;
        const int stall_notify = (int)(size_and_flags >> 31);
        if (xfer_size) {
            const uint32_t transfer_lsa = ((dest_lsa & ~15u) | (eal & 15u)) & SPU_LS_MASK;
            int done = 0;
            if (__builtin_expect(
                    xfer_size <= 16384u &&
                    transfer_lsa + xfer_size <= SPU_LS_SIZE &&
                    (uint32_t)(eal - 0x10000u) <= (0xFFFF0000u - xfer_size) &&
                    (eal >> 28) != 0xCu &&
                    mfc_pg_range_ok(pg_bm, eal, xfer_size), 1)) {
                const uint32_t a0 = eal & ~127u;
                const uint32_t a1 = (eal + xfer_size - 1u) & ~127u;
                if (__builtin_expect(!spu_ch_range_reserved_fast(a0, a1), 1)) {
                    if (__builtin_expect((xfer_size & 15u) == 0u, 1)) {
                        if (__builtin_expect(xfer_size <= 128u, 1))
                            spu_ch_dma_copy_aligned128(vm + eal, ls_base + transfer_lsa, xfer_size);
                        else
                            spu_ch_dma_copy_large(vm + eal, ls_base + transfer_lsa, xfer_size);
                    } else {
                        spu_ch_dma_copy_irregular(vm + eal, ls_base + transfer_lsa, xfer_size);
                    }
                    spu_seq_cst_fence();
                    if (__builtin_expect(spu_ch_range_reserved_fast(a0, a1), 0))
                        spu_coh_notify_span_slow(ctx, a0, a1);
                    if (__builtin_expect(dmastat, 0)) {
                        g_spu_dmastat.n_put++;
                        g_spu_dmastat.b_put += xfer_size;
                    }
                    if (__builtin_expect(put_hook != NULL, 0))
                        put_hook(eal, xfer_size);
                    done = 1;
                }
            }
            if (__builtin_expect(!done, 0)) {
                if (spu_list_elem_fallback(ctx, transfer_lsa, eal, xfer_size, base_cmd) != 0)
                    return;
            }
            dest_lsa = (dest_lsa & ~15u) + ((xfer_size + 15u) & ~15u);
        }
        if (__builtin_expect(stall_notify != 0, 0)) {
            spu_list_stall_park_slow(ctx, list_lsa + (i + 1u) * 8u,
                                     num_elements - i - 1u, dest_lsa, base_cmd);
            return;
        }
    }
}
static __attribute__((noinline)) void spu_wrch_mfc_list_fast(spu_context* ctx, uint32_t v, uint32_t cfg)
{
    extern int g_spu_dma_fast;
    extern int g_spu_ovl_fast_skip;
    extern volatile int g_occ_live;
    extern int g_spu_ls_watch_n;
    extern uint32_t g_barrier_sync_watch;
    extern int g_v246c_dmapf;
    const int is_get = (v >= 0x44u);
    const uint32_t list_lsa = ctx->mfc_eal & SPU_LS_MASK;
    const uint32_t num_elements = ctx->mfc_size >> 3;
    if (__builtin_expect(
            (ctx->mfc_eah | ctx->list_stall_mask | g_barrier_sync_watch) == 0u &&
            ctx->mfc_size <= SPU_LS_SIZE &&
            list_lsa + (num_elements << 3) <= SPU_LS_SIZE &&
            vm_base != NULL &&
            ((g_spu_dma_fast ^ 1) | g_spu_ls_watch_n | g_v246c_dmapf) == 0 &&
            spu_fast_runtime_cfg(cfg) &&
            (!is_get || (((g_spu_ovl_fast_skip ^ 1) | g_occ_live) == 0)), 1)) {
        if (is_get)
            spu_wrch_mfc_list_get_fast(ctx, v);
        else
            spu_wrch_mfc_list_put_fast(ctx, v);
        return;
    }
    spu_wrch_mfc_cmd_slow(ctx, v);
}

#include <stddef.h>
typedef char spu_mfc_params_contig_check[
    (offsetof(spu_context, mfc_eah)      == offsetof(spu_context, mfc_lsa) + 4 &&
     offsetof(spu_context, mfc_eal)      == offsetof(spu_context, mfc_lsa) + 8 &&
     offsetof(spu_context, mfc_size)     == offsetof(spu_context, mfc_lsa) + 12 &&
     offsetof(spu_context, mfc_tag)      == offsetof(spu_context, mfc_lsa) + 16 &&
     offsetof(spu_context, mfc_tag_mask) == offsetof(spu_context, mfc_lsa) + 20) ? 1 : -1];

void spu_wrch(spu_context* ctx, uint32_t channel, u128 value);
static __attribute__((noinline)) void spu_wrch_cfg0(spu_context* ctx, uint32_t channel, u128 value)
{
    spu_ch_cfg_init();
    spu_wrch(ctx, channel, value);
}
static __attribute__((noinline)) void spu_wrch_tag_update_ev(
    spu_context* ctx, u128 value, uint32_t cfg)
{
    const uint32_t v = value._u32[0];
    /* Tag-status event enabled (or a parked list): still handle the
     * synchronous status update + EVENT producer here when no list is
     * stalled and the legacy SPU_TAGPROBE diagnostic is off. */
    if (__builtin_expect(ctx->list_stall_mask == 0u &&
                         !(cfg & SPU_CH_CFG_TAGPROBE), 1)) {
        ctx->mfc_tag_status = mfc_for(ctx)->tag_completed & ctx->mfc_tag_mask;
        if (v != 0 && (ctx->event_mask & 0x1u) != 0) {
            ctx->event_status |= 0x1u;
            spu_ch_wake(ctx);
        }
        return;
    }
    spu_wrch_slow(ctx, MFC_WrTagUpdate, value);
}
static __attribute__((noinline)) void spu_wrch_outmbox_raw(spu_context* ctx, uint32_t v)
{
    while (ctx->ch_out_mbox.count >= SPU_MBOX_DEPTH && ctx->status != SPU_STATUS_STOPPED)
        Sleep(0);
    spu_channel_write(&ctx->ch_out_mbox, v);
}
static __attribute__((noinline)) void spu_wrch_outintr_fast(spu_context* ctx, uint32_t v)
{
    if (g_spu_user_event_hook && g_spu_user_event_hook(ctx, v)) return;
    spu_channel_write(&ctx->ch_out_intr_mbox, v);
    if (g_spu_out_mbox_hook) g_spu_out_mbox_hook(ctx->spu_group_id, ctx->spu_id, 1, v);
}
static __attribute__((noinline)) void spu_wrch_dec_fast(spu_context* ctx, uint32_t v)
{
    ctx->decrementer = v;
    ctx->dec_base_ns = spu_host_ns();
}

/* Wave 45A: push-free, jump-table-free leaf dispatcher for MFC parameter channels.
 * MFC_LSA..MFC_TagID (16..20) and MFC_WrTagMask (22) are contiguous uint32_t fields,
 * handled by a single branchless indexed store (eliminates GCC's indirect jump-table
 * mispredicts: ~46 ns -> ~2.5 ns). Every branch needing a returning call tail-calls
 * an out-of-line helper so the outbound dispatcher needs no callee-saved prologue. */
void spu_wrch(spu_context* ctx, uint32_t channel, u128 value)
{
    extern volatile int g_ab_mask;
    const uint32_t cfg = (uint32_t)spu_ch_load_int(&s_spu_ch_cfg);
    if (__builtin_expect(cfg == 0u, 0)) {
        spu_wrch_cfg0(ctx, channel, value);
        return;
    }
    if (__builtin_expect((cfg & SPU_CH_CFG_WRCH_FAST) != 0u &&
                         !(spu_ch_load_int_v(&g_ab_mask) & 1), 1)) {
        const uint32_t v = value._u32[0];
        const uint32_t idx = channel - MFC_LSA;
        if (__builtin_expect(idx <= 6u, 1)) {
            if (idx == 5u) {
                /* MFC_Cmd */
                spu_wrch_mfc_cmd_fast(ctx, v, cfg);
                return;
            }
            const uint32_t slot = idx - (uint32_t)(idx == 6u);
            /* 0xFFFFFFFF + (is_tag << 5) completes to 0x1F for MFC_TagID. */
            const uint32_t mask = 0xFFFFFFFFu + ((uint32_t)(idx == 4u) << 5);
            (&ctx->mfc_lsa)[slot] = v & mask;
            return;
        }
        if (channel >= SPU_WrOutMbox) {
            /* Outbound mailbox writes are one of the most frequent channel ops in
             * SPU workers. Handle the plain (non-diagnostic, non-LANEPROF) case here
             * instead of paying the slow frame + per-channel cold diagnostics; the
             * raw-SPU backpressure loop is kept identical. One TLS read covers both
             * mailbox channels below. */
            const int lp_on = g_spu_lp.on;
            if (channel == SPU_WrOutMbox) {
                if (__builtin_expect(!(cfg & SPU_CH_CFG_MBOX_DIAG) && !lp_on, 1)) {
                    if (__builtin_expect(ctx->ls != ctx->ls_store, 0)) {
                        spu_wrch_outmbox_raw(ctx, v);
                        return;
                    }
                    spu_channel_write(&ctx->ch_out_mbox, v);
                    return;
                }
            } else if (channel == SPU_WrOutIntrMbox) {
                if (__builtin_expect(!(cfg & SPU_CH_CFG_MBOXTRACE) && !lp_on, 1)) {
                    if (__builtin_expect(g_spu_user_event_hook == NULL &&
                                         g_spu_out_mbox_hook == NULL, 1)) {
                        spu_channel_write(&ctx->ch_out_intr_mbox, v);
                        return;
                    }
                    spu_wrch_outintr_fast(ctx, v);
                    return;
                }
            }
        } else if (channel == MFC_WrTagUpdate) {
            if (__builtin_expect((ctx->list_stall_mask | (ctx->event_mask & 1u)) == 0u, 1)) {
                ctx->mfc_tag_status = ctx->mfc_tag_mask;
                return;
            }
            spu_wrch_tag_update_ev(ctx, value, cfg);
            return;
        } else if (channel <= SPU_WrEventAck) {
            /* Wave 52: pm_wwsjob::2BF0 writes SPU_WrEventMask on every policy-module run
             * (~3.1M/10s on w3 alone, plus w0/w6/w9/w10). Avoid spu_wrch_slow/impl frame. */
            if (channel == SPU_WrEventMask) {
                ctx->event_mask = v;
                return;
            }
            if (channel == SPU_WrEventAck) {
                __atomic_fetch_and(&ctx->event_status, ~v, __ATOMIC_SEQ_CST);
                return;
            }
        } else if (channel >= SPU_WrDec && channel <= SPU_WrSRR0) {
            if (channel == SPU_WrSRR0) {
                ctx->srr0 = v;
                return;
            }
            if (channel == SPU_WrDec) {
                spu_wrch_dec_fast(ctx, v);
                return;
            }
        }
    }
    /* Do NOT use __attribute__((musttail)) here: under Windows x64 ABI + ThinLTO
     * (clang-cl), u128 is passed by hidden pointer, and LLVM's inliner + musttail
     * drops the copy of `value` into the caller temporary when inlining spu_wrch,
     * passing uninitialized stack memory to spu_wrch_slow (e.g. SPU_WrEventAck). */
    spu_wrch_slow(ctx, channel, value);
}
static void spu_wrch_impl(spu_context* ctx, uint32_t channel, u128 value)
{
    const uint32_t cfg = spu_ch_cfg_get();
    /* SPU_CHHIST=1: which channels a job actually touches, and how often. A
     * worker that never issues an MFC command is either not being handed its
     * work descriptor or is waiting on a channel we never satisfy; the channel
     * mix distinguishes those. */
    if (__builtin_expect((cfg & SPU_CH_CFG_CHHIST) != 0u, 0))
        spu_wrch_chhist(channel);
    uint32_t v = value._u32[0];  /* channel writes use the preferred slot */

    if (__builtin_expect(channel == MFC_Cmd, 1)) {
        /* All atomic line ops (GETLLAR=0xD0, PUTLLC=0xB4, PUTLLUC=0xB0, PUTQLLUC=0xB8)
         * have bit 7 set; plain DMA commands do not. Skip spu_mfc_atomic's frame on DMA. */
        if (__builtin_expect((v & 0x80u) != 0, 0) && spu_mfc_atomic(ctx, v))
            return;
        mfc_submit(mfc_for(ctx), ctx, v);
        return;
    }
    if (__builtin_expect(channel == MFC_WrTagUpdate, 1)) {
        mfc_channel_write(mfc_for(ctx), ctx, MFC_WrTagUpdate, v);
        /* MFC tag-status-update EVENT producer (channel-stall milestone). Our
         * DMA completes synchronously, so the instant the program arms tag
         * notification (MFC_WrTagUpdate with a non-zero mode = any/all), the
         * tags in MFC_WrTagMask are already complete -- pend the tag event
         * (bit 0, MFC_TAG_STATUS_UPDATE_EVENT) when the SPU has it enabled, and
         * wake any host thread blocked in rdch SPU_RdEventStat. This is the
         * long-missing producer for event_status (previously only ever cleared
         * via WrEventAck -> RdEventStat waits could never complete). */
        if (v != 0 && __builtin_expect((ctx->event_mask & 0x1u) != 0, 0)) {
            ctx->event_status |= 0x1u;
            spu_ch_wake(ctx);
        }
        return;
    }
    if (channel_is_mfc(channel)) {
        mfc_channel_write(mfc_for(ctx), ctx, channel, v);
        return;
    }

    switch (channel) {
    case SPU_WrOutMbox:
        /* A raw SPU's outbound mailbox is one entry deep and wrch stalls while
         * it is full. Buffering instead let two replies queue up, and a PPU
         * that tests bit 0 of the count -- Tornado Outbreak's boot handshake,
         * func_000D5A10 -- read count 2 as empty and spun forever (an
         * intermittent boot hang). Raw SPUs only: their reader is the PPU
         * polling the MMIO window, whereas SPURS-thread mailboxes are drained
         * by paths that do not wake a stalled writer. A raw SPU's local store
         * is the guest window, not its own buffer. */
        if (ctx->ls != ctx->ls_store)
            while (ctx->ch_out_mbox.count >= SPU_MBOX_DEPTH && ctx->status != SPU_STATUS_STOPPED)
                Sleep(0);
        spu_channel_write(&ctx->ch_out_mbox, v);
        /* SPU_DBG_MBOX=1: depth after the write. The image-1 SPUs publish their
         * LS work buffer here (LS 0x11D4) and then poll it, and the guest sets
         * class-2 mask 0x3 -- which excludes the plain-mailbox bit 0x10 -- so
         * this write raises no interrupt and the PPU must POLL to see it. If the
         * depth climbs and stays, nobody is polling and the message is stranded.
         * That is the difference between "the PPU is slow" and "the PPU never
         * looks", which no other probe here distinguishes. */
        if (__builtin_expect((cfg & SPU_CH_CFG_MBOX_DIAG) != 0u, 0))
            spu_wrch_mbox_diag_out(ctx, v, cfg);
        /* Plain mailbox data is consumed by the following interrupt request. */
        break;
    case SPU_WrOutIntrMbox:
        if (__builtin_expect((cfg & SPU_CH_CFG_MBOXTRACE) != 0u, 0))
            spu_wrch_mbox_diag_intr(ctx, v);
        if (g_spu_user_event_hook && g_spu_user_event_hook(ctx, v)) break;
        spu_channel_write(&ctx->ch_out_intr_mbox, v);
        if (g_spu_out_mbox_hook) g_spu_out_mbox_hook(ctx->spu_group_id, ctx->spu_id, 1, v);
        break;
    case SPU_WrDec:          ctx->decrementer = v;
                             ctx->dec_base_ns = spu_host_ns();              break;
    case SPU_WrEventMask:    ctx->event_mask = v;                           break; /* WrEventMask */
    case SPU_WrEventAck:
        /* Under the lock-line lock, because every producer of the LR bit sets
         * it under that lock: the PPU coherent store, and a peer SPU's PUTLLC,
         * PUTLLUC or plain PUT. A bare read-modify-write here can read
         * event_status, have a concurrent |= SPU_EVENT_LR land in between, and
         * write the stale value back. The edge is then gone, and an SPU that
         * has just acknowledged the events it read goes back to sleep believing
         * it still holds a reservation it has already lost, which is the parked
         * SPURS kernel this whole mechanism exists to wake. */
        /* v32d: atomic, no lock */
        __atomic_fetch_and(&ctx->event_status, ~v, __ATOMIC_SEQ_CST);
        
        break;
    case SPU_WrSRR0:         ctx->srr0 = v;                                 break;
    default:
        /* Unknown / unhandled channel write -- ignore (matches a no-op SPU). */
        break;
    }
}

/* ===========================================================================
 * Channel-stall contract (faithful-adopt, from canersaka's fork).
 *
 * A blocking spu_rdch on an empty read channel parks the SPU host thread on a
 * per-SPU CV until a producer (mailbox/signal write, event raise) calls
 * spu_ch_wake -- never fabricating a value. Under SPU_LOCKSTEP the wait
 * releases the run token first (block_begin) so a peer SPU that must post the
 * awaited data is never blocked on this ctx. A 10 ms re-poll is the missed-wake
 * safety net. Opt-in (env SPU_CH_BLOCK=1), default OFF while the producers
 * (mailbox/signal writes, MFC tag-status event raise) are being wired -- until
 * then blocking a read whose producer is missing would hang, so default stays
 * legacy non-blocking with zero regression, exactly like the lockstep gate.
 * ===========================================================================*/
/* Set by runtime/spu/spu_raw.c once a raw SPU exists. A raw SPU runs on its own
 * host thread against a PPU that pokes its mailboxes by MMIO, so an empty
 * RdInMbox must PARK, not fabricate a zero -- there is no scheduler above it to
 * retry. Off unless a raw SPU is actually created, so no other port changes. */
int g_spu_force_ch_block = 0;

static inline int spu_ch_block_active(uint32_t cfg)
{
    return ((cfg & SPU_CH_CFG_CH_BLOCK) != 0u) | (g_spu_force_ch_block != 0);
}

static int yz_ch_block(void)
{
    return spu_ch_block_active(spu_ch_cfg_get());
}

/* Would rdch complete right now? Plain reads + the 10 ms re-poll cover cross-
 * thread visibility (x86 TSO + the wait syscall's barrier); the s43 atomics are
 * a later refinement. */
/* MFC_LLR_LOST_EVENT (0x400) -- the only producer for it.
 *
 * The SPU "wait until another processor touches this variable" idiom is: GETLLAR
 * the 128-byte line, set the event mask to Lr, then block in
 * `rdch SPU_RdEventStat` until the reservation is lost. Nothing ever raised that
 * bit, so an SPU using it waited forever -- ps1_netemu's GPU core (SPU 4) parks
 * at pc=0x0A5E8 with evmask=0x400 exactly here while the PPU spins waiting on the
 * SPU. Deadlock, and the reason the PS1 core never starts.
 *
 * Losing a reservation means the reserved line changed, and GETLLAR already
 * snapshots it, so compare against that snapshot rather than hooking every store.
 * ponytail: polled, not store-hooked -- one 128-byte memcmp per 10 ms poll on an
 * already-blocked SPU, and nothing at all on the PPU store path. The ceiling is
 * one poll of wake latency, and an A-B-A write that restores the same bytes
 * between polls is missed; hook the writers if either ever matters.
 */
static __attribute__((noinline, cold)) void spu_resv_lost_poll_slow(spu_context* ctx)
{
    if (!vm_base || ctx->resv_ea == 0) return;
    if (!spu_line_eq_128(vm_base + ctx->resv_ea, ctx->resv_line)) {
        ctx->resv_valid = 0;
        spu_coh_release(ctx);
        ctx->event_status |= 0x400u;
    }
}
static inline void spu_resv_lost_poll(spu_context* ctx)
{
    if (__builtin_expect(!(ctx->event_mask & 0x400u) || !ctx->resv_valid, 1)) return;
    spu_resv_lost_poll_slow(ctx);
}

static int spu_ch_ready(spu_context* ctx, uint32_t channel)
{
    if (channel == SPU_RdEventStat) spu_resv_lost_poll(ctx);
    switch (channel) {
    case SPU_RdInMbox:      return ctx->rcv_evt_n != 0 || ctx->ch_in_mbox.count != 0;
    case SPU_RdSigNotify1:  return ctx->ch_sig_notify[0].count != 0;
    case SPU_RdSigNotify2:  return ctx->ch_sig_notify[1].count != 0;
    case SPU_RdEventStat:   return (ctx->event_status & ctx->event_mask) != 0;
    default:                return 1;   /* non-blocking channels: always ready */
    }
}

/* Signal the per-SPU wait CV so a blocked spu_rdch re-checks its predicate.
 * MUST be called by every producer AFTER it makes a read predicate true. */
/* v116: microsecond clock + per-thread "last change seen" stamp for the async task hot window.
 * set=1 stamps now, set=0 returns the stamp, set=-1 returns now. */
long long spu_task_last_change_us(int set)
{
    static SPU_THREAD_LOCAL long long t_last;
    if (set == 0) return t_last;
    long long now = (long long)(spu_host_ns() / 1000ull);
    if (set == 1) t_last = now;
    return now;
}
void spu_ch_wake(spu_context* ctx)
{
    if (!ctx) return;
    /* No waiter has ever published a wait block on this CV: skip the wake
     * entirely (the default non-blocking channel mode never creates one, and
     * LR events on parked SPURS workers are the common notify path). */
    if (__builtin_expect(__atomic_load_n((void**)&ctx->ch_wait_cv, __ATOMIC_ACQUIRE) == NULL, 1))
        return;
    WakeAllConditionVariable((CONDITION_VARIABLE*)&ctx->ch_wait_cv);
}

/* Block the calling SPU host thread until `channel` is readable. */
static void spu_ch_wait(spu_context* ctx, uint32_t channel, const char* op)
{
    if (!yz_ch_block() || spu_ch_ready(ctx, channel)) return;

    { static unsigned long bn = 0; unsigned long n = ++bn;
      if (n <= 50 || (n % 512) == 0)
        fprintf(stderr, "[ch-block] spu=%X pc=0x%05X op=%s ch=%u evstat=0x%X evmask=0x%X\n",
                ctx->spu_id, ctx->pc & SPU_LS_MASK, op, channel,
                ctx->event_status, ctx->event_mask); }

    ctx->status = SPU_STATUS_WAITING_CHANNEL;
    yz_lockstep_block_begin(ctx);          /* release the run token before the OS wait */
    {
        unsigned long long start = GetTickCount64(), next_hb = 2000;
        while (!spu_ch_ready(ctx, channel)) {
            AcquireSRWLockExclusive((SRWLOCK*)&ctx->ch_wait_lock);
            if (!spu_ch_ready(ctx, channel))
                SleepConditionVariableSRW((CONDITION_VARIABLE*)&ctx->ch_wait_cv,
                                          (SRWLOCK*)&ctx->ch_wait_lock, 10, 0);
            ReleaseSRWLockExclusive((SRWLOCK*)&ctx->ch_wait_lock);
            unsigned long long waited = GetTickCount64() - start;
            if (waited >= next_hb) {
                fprintf(stderr, "[ch-wait] spu=%X pc=0x%05X ch=%u waited=%llums evstat=0x%X evmask=0x%X resv[valid=%d ea=0x%08X]\n",
                        ctx->spu_id, ctx->pc & SPU_LS_MASK, channel, waited,
                        ctx->event_status, ctx->event_mask,
                        ctx->resv_valid, ctx->resv_ea);
                fflush(stderr);
                next_hb = ((waited / 2000) + 1) * 2000;
            }
        }
    }
    yz_lockstep_block_end(ctx);            /* rejoin the rotation, reacquire the token */
    ctx->status = SPU_STATUS_RUNNING;
}

/* ===========================================================================
 * Channel read (returns value in the preferred word slot)
 * ===========================================================================*/
static u128 spu_rdch_impl(spu_context* ctx, uint32_t channel);
static __attribute__((noinline)) u128 spu_rdch_slow(spu_context* ctx, uint32_t channel)
{
    if (__builtin_expect(g_spu_lp.on, 0)) {
        uint64_t t0 = spu_lp_begin();
        u128 r = spu_rdch_impl(ctx, channel);
        spu_lp_end(t0, LP_RDCH);
        return r;
    }
    return spu_rdch_impl(ctx, channel);
}
static __attribute__((noinline, cold)) void spu_rdch_chhist(uint32_t channel)
{
    static unsigned long long r[128]; static unsigned long long n;
    r[channel & 127]++;
    if ((++n % (unsigned long long)s_spu_chhist_n) == 0) {
        fprintf(stderr, "[chr] %llu reads:%c", n, 10);
        for (int i = 0; i < 128; i++) if (r[i])
            fprintf(stderr, "   rdch ch%-3d %llu%c", i, r[i], 10);
    }
}
static __attribute__((noinline, cold)) void spu_rdch_polltrace(uint32_t channel)
{
    static uint64_t s_c[10] = {0}; static uint64_t s_tot = 0;
    int b = (channel==SPU_RdInMbox)?0:(channel==SPU_RdSigNotify1)?1:(channel==SPU_RdSigNotify2)?2:
            (channel==SPU_RdDec)?3:(channel==SPU_RdEventStat)?4:(channel==SPU_RdEventMask)?5:
            (channel==MFC_RdTagStat)?6:(channel==MFC_RdAtomicStat)?7:(channel==SPU_RdMachStat)?8:9;
    s_c[b]++;
    if ((++s_tot % 2000000) == 0)
        fprintf(stderr, "[rdch] InMbox=%llu Sig1=%llu Sig2=%llu Dec=%llu EvStat=%llu EvMask=%llu TagStat=%llu AtomStat=%llu MachStat=%llu other=%llu\n",
                (unsigned long long)s_c[0],(unsigned long long)s_c[1],(unsigned long long)s_c[2],(unsigned long long)s_c[3],
                (unsigned long long)s_c[4],(unsigned long long)s_c[5],(unsigned long long)s_c[6],(unsigned long long)s_c[7],
                (unsigned long long)s_c[8],(unsigned long long)s_c[9]);
}
/* v96a [LANEPROF]: time channel reads of policy-module runs.
 * Wave 45A: push-free leaf for fast MFC/decrementer reads; tail-calls spu_rdch_slow. */
u128 spu_rdch(spu_context* ctx, uint32_t channel);
static __attribute__((noinline)) u128 spu_rdch_cfg0(spu_context* ctx, uint32_t channel)
{
    spu_ch_cfg_init();
    return spu_rdch(ctx, channel);
}
static __attribute__((noinline)) u128 spu_rddec_slow(spu_context* ctx, uint32_t cfg)
{
    (void)cfg;
    uint64_t now = spu_host_ns();
    if (__builtin_expect(!ctx->dec_base_ns, 0)) ctx->dec_base_ns = now;
    uint64_t elapsed = now - ctx->dec_base_ns;
    uint32_t ticks = (uint32_t)((elapsed * 798ull) / 10000ull);
    return spu_ch_ret_u32(ctx->decrementer - ticks);
}
static __attribute__((noinline)) u128 spu_rdch_eventstat_slow(spu_context* ctx, uint32_t cfg)
{
    spu_resv_lost_poll_slow(ctx);
    if (!spu_ch_block_active(cfg) || (ctx->event_status & ctx->event_mask) != 0u)
        return spu_ch_ret_u32(ctx->event_status);
    return spu_rdch_slow(ctx, SPU_RdEventStat);
}

/* Tail-call the out-of-line slow helpers under clang on non-Windows targets:
 * otherwise clang merges their full-width u128 return into the fast paths'
 * zero-high-half epilogue and emits an unconditional `push %rax` stack-
 * alignment frame on every rdch. The Win64/ThinLTO indirect-return hazard
 * noted below only applies to clang-cl, so keep the attribute off Windows. */
#if defined(__clang__) && !defined(_WIN32) && !defined(_MSC_VER)
#  define SPU_RDCH_TAIL(expr) __attribute__((musttail)) return expr
#else
#  define SPU_RDCH_TAIL(expr) return expr
#endif
u128 spu_rdch(spu_context* ctx, uint32_t channel)
{
    /* MFC status reads only touch spu_context fields (mfc_channel_read ignores mfc).
     * Skip LANEPROF rdtsc, spu_ch_wait, channel_is_mfc and mfc_for when no trace is active. */
    const uint32_t cfg = (uint32_t)spu_ch_load_int(&s_spu_ch_cfg);
    if (__builtin_expect(cfg == 0u, 0)) SPU_RDCH_TAIL(spu_rdch_cfg0(ctx, channel));
    if (__builtin_expect((cfg & SPU_CH_CFG_RDCH_FAST) != 0u, 1)) {
        /* Split the fast reads into small channel ranges instead of one dense
         * 8..27 if-chain, so both GCC and clang keep this a direct compare tree
         * instead of an indirect jump table. MFC/decrementer reads stay ahead
         * of the TLS LANEPROF load. */
        if (channel >= MFC_RdTagStat && channel <= MFC_RdAtomicStat) {
            if (channel == MFC_RdTagStat)          return spu_ch_ret_u32(ctx->mfc_tag_status);
            if (channel == MFC_RdAtomicStat)       return spu_ch_ret_u32(ctx->atomic_stat);
            if (channel == MFC_RdListStallStat) {
                uint32_t m = ctx->list_stall_stat;
                ctx->list_stall_stat = 0;
                return spu_ch_ret_u32(m);
            }
        } else if (channel >= SPU_RdDec && channel <= MFC_RdTagMask) {
            if (channel == MFC_RdTagMask)          return spu_ch_ret_u32(ctx->mfc_tag_mask);
            if (channel == SPU_RdDec) {
#if (defined(_WIN32) || defined(__linux__)) && (defined(__x86_64__) || defined(_M_X64)) && defined(__SIZEOF_INT128__)
                if (__builtin_expect(__atomic_load_n(&s_spu_tsc_state, __ATOMIC_ACQUIRE) == 2, 1)) {
                    const uint64_t now = (uint64_t)(((unsigned __int128)__builtin_ia32_rdtsc() * s_spu_tsc_mult) >> 32);
                    if (__builtin_expect(!ctx->dec_base_ns, 0)) ctx->dec_base_ns = now;
                    const uint64_t elapsed = now - ctx->dec_base_ns;
                    const uint32_t ticks = (uint32_t)((elapsed * 798ull) / 10000ull);
                    return spu_ch_ret_u32(ctx->decrementer - ticks);
                }
#endif
                SPU_RDCH_TAIL(spu_rddec_slow(ctx, cfg));
            }
        } else {
            /* SPU_RdEventStat and the producer-fed mailbox/signal reads were still
             * taking the slow frame even with no diagnostics active. Keep the
             * LANEPROF and empty-blocking cases on the old path; already-ready reads
             * (including raw SPU threads with forced channel blocking) stay here.
             * One TLS read covers the three producer-fed reads below. */
            const int lp_on = g_spu_lp.on;
            if (channel == SPU_RdEventStat) {
                if (__builtin_expect(!lp_on, 1)) {
                    if (__builtin_expect((ctx->event_mask & 0x400u) != 0u && ctx->resv_valid != 0, 0))
                        SPU_RDCH_TAIL(spu_rdch_eventstat_slow(ctx, cfg));
                    if (__builtin_expect(!spu_ch_block_active(cfg) ||
                                         (ctx->event_status & ctx->event_mask) != 0u, 1))
                        return spu_ch_ret_u32(ctx->event_status);
                }
            } else if (channel == SPU_RdInMbox) {
                if (__builtin_expect(!lp_on &&
                    (!spu_ch_block_active(cfg) ||
                     ctx->rcv_evt_n > 0 || ctx->ch_in_mbox.count != 0), 1)) {
                    uint32_t v;
                    if (ctx->rcv_evt_n > 0) { v = ctx->rcv_evt[ctx->rcv_evt_i++]; ctx->rcv_evt_n--; }
                    else v = spu_channel_read(&ctx->ch_in_mbox);
                    return spu_ch_ret_u32(v);
                }
            } else if (channel == SPU_RdSigNotify1 || channel == SPU_RdSigNotify2) {
                if (__builtin_expect(!lp_on &&
                    (!spu_ch_block_active(cfg) ||
                     ctx->ch_sig_notify[channel - SPU_RdSigNotify1].count != 0), 1))
                    return spu_ch_ret_u32(spu_channel_read(&ctx->ch_sig_notify[channel - SPU_RdSigNotify1]));
            }
        }
    }
    /* Win64 keeps the plain tail call: do NOT use __attribute__((musttail))
     * here (same clang-cl indirect u128 return-value + ThinLTO inliner hazard
     * as spu_wrch above); SPU_RDCH_TAIL is empty there. */
    SPU_RDCH_TAIL(spu_rdch_slow(ctx, channel));
}
static u128 spu_rdch_impl(spu_context* ctx, uint32_t channel)
{
    const uint32_t cfg = spu_ch_cfg_get();
    if (__builtin_expect((cfg & SPU_CH_CFG_CHHIST) != 0u, 0))
        spu_rdch_chhist(channel);
    /* Block (never fabricate) on an empty producer-fed read channel (opt-in
     * SPU_CH_BLOCK). RdEventStat now has a producer (the MFC tag-status event
     * raise above), but only block it when the SPU has actually enabled events
     * (event_mask != 0) -- a masked-off read must return 0 immediately, not
     * park forever. RdInMbox/RdSigNotify park on their PPU producers. */
    if (__builtin_expect(spu_ch_block_active(cfg), 0)) {
        if (channel == SPU_RdInMbox || channel == SPU_RdSigNotify1 || channel == SPU_RdSigNotify2)
            spu_ch_wait(ctx, channel, "rdch");
        else if (channel == SPU_RdEventStat && ctx->event_mask != 0)
            spu_ch_wait(ctx, channel, "rdch");
    }

    uint32_t v = 0;

    if (__builtin_expect((cfg & SPU_CH_CFG_POLLTRACE) != 0u, 0))
        spu_rdch_polltrace(channel);

    if (channel_is_mfc(channel)) {
        v = mfc_channel_read(NULL, ctx, channel);
        return spu_ch_ret_u32(v);
    }

    switch (channel) {
    case SPU_RdInMbox:
        if (ctx->rcv_evt_n > 0) { v = ctx->rcv_evt[ctx->rcv_evt_i++]; ctx->rcv_evt_n--; }
        else v = spu_channel_read(&ctx->ch_in_mbox);
        break;
    case SPU_RdSigNotify1:  v = spu_channel_read(&ctx->ch_sig_notify[0]); break;
    case SPU_RdSigNotify2:  v = spu_channel_read(&ctx->ch_sig_notify[1]); break;
    /* The decrementer must actually DECREMENT. Returning the latched WrDec
     * value verbatim makes every `rdch $ch8` deadline poll spin forever: the
     * elapsed-time term is always zero, so the deadline never passes. LBP's
     * wwsjob SPURS policy module hangs on exactly that at LS 0x2D68:
     *
     *     2d6c:  lqa   $2, 0x1530     ; deadline
     *     2d74:  rdch  $5, $ch8       ; now  <- always read 0
     *     2d78:  sf    $6, $2, $5     ; now - deadline
     *     2d80:  cgti  $5, $6, 0
     *     2d88:  binz  $2, $0         ; leave once it goes positive
     *
     * It never leaves, never reaches its first DMA, and blocks the workload.
     * Wraparound on subtract is deliberate -- it is what hardware does, and the
     * `cgti > 0` test above is written to tolerate it. */
    case SPU_RdDec: {
        /* Never armed by a WrDec: stamp the base on first read rather than
         * measuring from epoch 0, which would subtract the host's entire
         * uptime and hand back a wild value to code that has every right to
         * read the decrementer before writing it. */
        if (!ctx->dec_base_ns) ctx->dec_base_ns = spu_host_ns();
        uint64_t elapsed = spu_host_ns() - ctx->dec_base_ns;
        /* v159: split so elapsed * 79.8e6 cannot overflow 64 bits (it did after ~231 s without a WrDec). */
        /* v182c: 79.8 MHz / 1 GHz = 798/10000 exactly -> one multiply + a constant divide (no overflow for
         * 266 days of elapsed time); same floor() result as the split form. */
        uint32_t ticks   = (uint32_t)((elapsed * 798ull) / 10000ull);
        v = ctx->decrementer - ticks;
        break;
    }
    case SPU_RdEventMask:   v = ctx->event_mask;                        break;
    case SPU_RdEventStat:   spu_resv_lost_poll(ctx); v = ctx->event_status; break;
    case SPU_RdMachStat:    v = (ctx->status == SPU_STATUS_RUNNING) ? 1 : 0; break;
    case SPU_RdSRR0:        v = ctx->srr0;                              break;
    default:
        v = 0;
        break;
    }
    return spu_ch_ret_u32(v);
}

/* ===========================================================================
 * Channel count (rchcnt) -- how many entries can be read/written right now
 * ===========================================================================*/
static __attribute__((noinline, cold)) void spu_rchcnt_diag(
    spu_context* ctx, uint32_t channel, uint32_t cfg)
{
    /* SPU_WHOPOLLS=<n>: rchcnt/park accounting PER SPU, printed every n calls
     * with the pc each SPU is sitting at.
     *
     * SPU_CHHIST sums every SPU into one histogram, which is exactly the wrong
     * shape for a deadlock: it showed rchcnt ch0/ch4 climbing past 1.7 billion
     * while MFC_WrTagUpdate (ch23) stayed frozen, i.e. somebody polls forever
     * and somebody else stopped doing DMA -- without saying whether that is one
     * SPU or two. The freeze under investigation is the PPU-side spin in
     * func_000D2298 waiting for spu4 to advance a counter at 0x002DF008, so
     * which SPU is parked, and on what, is the whole question. */
    if ((cfg & SPU_CH_CFG_WHOPOLLS) != 0u) {
        const int s_w = s_spu_whopolls_n;
        if (s_w) { static unsigned long long c[8][40]; static unsigned long long n;
          static uint32_t lastpc[8], lastst[8], lastmask[8];
          static uint32_t lastsig[8][2], lastmb[8], lastrea[8];
          static int lastrv[8], lastrd[8];
          static uint32_t lastline[8][8], lastls[8][8];
          static uint32_t lastlsa[8], lastr90[8];
          const unsigned sp = (unsigned)(ctx->spu_id & 7u);
          if (channel < 40u) c[sp][channel]++;
          lastpc[sp] = (uint32_t)ctx->pc & SPU_LS_MASK;
          lastst[sp] = ctx->event_status; lastmask[sp] = ctx->event_mask;
          lastsig[sp][0] = ctx->ch_sig_notify[0].count;
          lastsig[sp][1] = ctx->ch_sig_notify[1].count;
          lastmb[sp] = ctx->ch_in_mbox.count;
          lastrv[sp] = ctx->resv_valid; lastrea[sp] = ctx->resv_ea;
          lastlsa[sp] = ctx->mfc_lsa & SPU_LS_MASK;
          lastr90[sp] = ctx->gpr[90]._u32[0];
          lastrd[sp] = (ctx->resv_valid && vm_base && ctx->resv_ea)
                     ? (memcmp(vm_base + ctx->resv_ea, ctx->resv_line, 128) != 0)
                     : -1;
          { static int s_ld2 = -2; static uint32_t s_lo2;
            if (s_ld2 == -2) { const char* e5 = getenv("SPU_LSDUMP");
                               s_ld2 = e5 ? 1 : 0;
                               s_lo2 = e5 ? (uint32_t)strtoul(e5,0,16) : 0u; }
            if (s_ld2 && ctx->ls)
                for (int z = 0; z < 8; z++) {
                    const uint8_t* l8 = ctx->ls + ((s_lo2 + z * 4) & SPU_LS_MASK);
                    lastls[sp][z] = ((uint32_t)l8[0] << 24) | ((uint32_t)l8[1] << 16)
                                  | ((uint32_t)l8[2] << 8) | l8[3];
                } }
          for (int z = 0; z < 8; z++) {
              const uint8_t* b8 = ctx->resv_line + z * 4;
              lastline[sp][z] = ((uint32_t)b8[0] << 24) | ((uint32_t)b8[1] << 16)
                              | ((uint32_t)b8[2] << 8) | b8[3];
          }
          if ((++n % (unsigned long long)s_w) == 0) {
              fprintf(stderr, "[whopolls] %llu rchcnt calls\n", n);
              for (unsigned q = 0; q < 8; q++) {
                  int any = 0;
                  for (unsigned k = 0; k < 40; k++) if (c[q][k]) any = 1;
                  if (!any) continue;
                  /* The channel state each poll is actually testing. Counts
                   * alone cannot say whether a poll returns 0 or 1, and that is
                   * the difference between "the SPU is not being told" and "the
                   * SPU is told and ignores it". */
                  fprintf(stderr, "   spu%u pc=0x%05X ev[st=%08X mask=%08X]"
                                  " sig[%u %u] inmbox=%u", q, lastpc[q],
                          lastst[q], lastmask[q], lastsig[q][0], lastsig[q][1],
                          lastmb[q]);
                  /* The reservation is the other half of an evmask=0x400 wait:
                   * spu_resv_lost_poll returns immediately unless resv_valid,
                   * so a cleared reservation is indistinguishable from "nobody
                   * wrote the line" in event_status alone -- and they are
                   * different bugs. diff says whether the line has actually
                   * changed under the snapshot right now. */
                  /* mfc_lsa and r90 alongside the reservation. GETLLAR
                   * copies the line to &ls[mfc_lsa] and to resv_line from the
                   * same source, so a snapshot that disagrees with the local
                   * store can only mean mfc_lsa was not what the SPU asked for
                   * -- and the SPU computes both that LSA and the address its
                   * compare reads from r90. Printing the two together is what
                   * decides it. */
                  fprintf(stderr, " resv[v=%d ea=0x%08X diff=%d]"
                                  " mfc_lsa=0x%05X r90=0x%08X",
                          lastrv[q], lastrea[q], lastrd[q],
                          lastlsa[q], lastr90[q]);
                  /* And the line itself. "The reservation is intact and the
                   * line has not changed" still does not say what the SPU is
                   * waiting FOR; the words do. Snapshot side, so it is exactly
                   * what the SPU last read. */
                  /* SPU_LSDUMP=<hex LS offset>: 8 words of this SPU's local
                   * store. The reserved line says what the SPU can SEE; its LS
                   * says what it BELIEVES. For the spu4 deadlock those are the
                   * two numbers to compare -- its consumed counter is staged at
                   * LS 0x10888 (the counter PUT's lsa 0x10880, +8). */
                  { static int s_ld = -2; static uint32_t s_lo;
                    if (s_ld == -2) { const char* e4 = getenv("SPU_LSDUMP");
                                      s_ld = e4 ? 1 : 0;
                                      s_lo = e4 ? (uint32_t)strtoul(e4,0,16) : 0u; }
                    if (s_ld) {
                        fprintf(stderr, " ls[0x%05X:", s_lo);
                        for (int z = 0; z < 8; z++)
                            fprintf(stderr, " %08X", lastls[q][z]);
                        fprintf(stderr, "]");
                    } }
                  if (lastrv[q]) {
                      fprintf(stderr, " line[");
                      for (int z = 0; z < 8; z++)
                          fprintf(stderr, "%s%08X", z ? " " : "", lastline[q][z]);
                      fprintf(stderr, "]");
                  }
                  for (unsigned k = 0; k < 40; k++) if (c[q][k])
                      fprintf(stderr, " ch%u=%llu", k, c[q][k]);
                  fprintf(stderr, "\n");
              }
              fflush(stderr);
          } }
    }
    /* SPU_CHHIST also covers rchcnt. It used to instrument only wrch/rdch,
     * which is the one place a parked persistent worker is guaranteed NOT to
     * appear: park_on_empty_inmbox halts from inside THIS function, so a
     * worker that polls rchcnt and parks produced a completely empty channel
     * histogram and read as 'never touches a channel'. */
    if ((cfg & SPU_CH_CFG_CHHIST) != 0u) {
        static unsigned long long c[128]; static unsigned long long n;
        c[channel & 127]++;
        if ((++n % (unsigned long long)s_spu_chhist_n) == 0) {
            fprintf(stderr, "[chc] %llu rchcnt:%c", n, 10);
            for (int i = 0; i < 128; i++) if (c[i])
                fprintf(stderr, "   rchcnt ch%-3d %llu%c", i, c[i], 10);
            fflush(stderr);
        }
    }
    if ((cfg & SPU_CH_CFG_POLLTRACE) != 0u) {
        static uint64_t s_cnt[8] = {0}; static uint64_t s_total = 0;
        int b = (channel==SPU_RdInMbox)?0:(channel==SPU_RdEventStat)?1:(channel==SPU_RdSigNotify1)?2:
                (channel==SPU_RdSigNotify2)?3:(channel==MFC_RdTagStat)?4:(channel==SPU_WrOutMbox)?5:
                (channel==SPU_WrOutIntrMbox)?6:7;
        s_cnt[b]++;
        if ((++s_total % 2000000) == 0)
            fprintf(stderr, "[pollcnt] InMbox=%llu EvStat=%llu Sig1=%llu Sig2=%llu TagStat=%llu OutMbox=%llu OutIntr=%llu other=%llu (ch last=%u)\n",
                    (unsigned long long)s_cnt[0],(unsigned long long)s_cnt[1],(unsigned long long)s_cnt[2],
                    (unsigned long long)s_cnt[3],(unsigned long long)s_cnt[4],(unsigned long long)s_cnt[5],
                    (unsigned long long)s_cnt[6],(unsigned long long)s_cnt[7], channel);
    }
}

/* Channels with a non-default rchcnt answer; every other channel (including
 * MFC_RdTagStat / MFC_RdTagMask / SPU_RdDec / SPU_RdEventMask and out-of-range
 * ids) reports "ready" = 1. Checking this mask first keeps the extremely
 * common default poll at one branch instead of walking the whole if-chain. */
#define SPU_RCHCNT_SPECIAL_MASK \
    ((1u << SPU_RdEventStat) | (1u << SPU_RdSigNotify1) | (1u << SPU_RdSigNotify2) | \
     (1u << MFC_Cmd) | (1u << MFC_RdListStallStat) | (1u << SPU_WrOutMbox) | \
     (1u << SPU_RdInMbox) | (1u << SPU_WrOutIntrMbox))

static __attribute__((noinline, cold)) uint32_t spu_rchcnt_eventstat_slow(spu_context* ctx)
{
    spu_resv_lost_poll_slow(ctx);
    return (ctx->event_status & ctx->event_mask) != 0;
}
static __attribute__((noinline, cold)) uint32_t spu_rchcnt_inmbox_park_slow(spu_context* ctx)
{
    extern void spu_halt(spu_context*);
    spu_halt(ctx);
    return (uint32_t)ctx->rcv_evt_n + ctx->ch_in_mbox.count;
}
static __attribute__((noinline)) uint32_t spu_rchcnt_mfc_cmd_slow(spu_context* ctx)
{
    return MFC_QUEUE_DEPTH - mfc_for_slow(ctx, &t_mfc_slot)->queue_count;
}
static inline __attribute__((always_inline)) uint32_t spu_rchcnt_special(
    spu_context* ctx, uint32_t channel)
{
    /* Split at 28 so the hot mailbox polls (ch28-30) form a tiny branch chain
     * and the compiler does not merge the whole special set into a 31-entry
     * indirect jump table. Cold call-outs tail-return, keeping this a leaf. */
    if (channel >= SPU_WrOutMbox) {
        if (channel == SPU_RdInMbox) {
            /* Synchronous persistent-worker park: after its handshake the SPU polls
             * the inbound mailbox for PPU commands; if empty and parking is armed,
             * halt (longjmp out of spu_run_with_halt) instead of spinning forever. */
            if (__builtin_expect(ctx->park_on_empty_inmbox && ctx->rcv_evt_n == 0 &&
                                 ctx->ch_in_mbox.count == 0, 0))
                return spu_rchcnt_inmbox_park_slow(ctx);
            return (uint32_t)ctx->rcv_evt_n + ctx->ch_in_mbox.count;
        }
        if (channel == SPU_WrOutMbox)
            return ctx->ch_out_mbox.count >= SPU_MBOX_DEPTH
                 ? 0u : (uint32_t)(SPU_MBOX_DEPTH - ctx->ch_out_mbox.count);
        return ctx->ch_out_intr_mbox.count >= SPU_INTR_MBOX_DEPTH
             ? 0u : (uint32_t)(SPU_INTR_MBOX_DEPTH - ctx->ch_out_intr_mbox.count);
    }
    if (channel > 12u) {
        if (channel == MFC_Cmd) {
            spu_mfc_slot* s = t_mfc_slot;
            if (__builtin_expect(ctx != NULL && s != NULL && s->ctx == ctx, 1))
                return MFC_QUEUE_DEPTH - s->mfc.queue_count;
            return spu_rchcnt_mfc_cmd_slow(ctx);
        }
        return ctx->list_stall_stat ? 1 : 0;  /* MFC_RdListStallStat */
    }
    if (channel == SPU_RdEventStat) {
        if (__builtin_expect((ctx->event_mask & 0x400u) != 0u && ctx->resv_valid != 0, 0))
            return spu_rchcnt_eventstat_slow(ctx);
        return (ctx->event_status & ctx->event_mask) != 0;
    }
    if (channel == SPU_RdSigNotify1)
        return ctx->ch_sig_notify[0].count;
    return ctx->ch_sig_notify[1].count;  /* SPU_RdSigNotify2 */
}

static __attribute__((noinline, cold)) uint32_t spu_rchcnt_init_or_diag(
    spu_context* ctx, uint32_t channel, uint32_t cfg)
{
    if (cfg == 0u) cfg = spu_ch_cfg_init();
    if ((cfg & SPU_CH_CFG_RCHCNT_DIAG) != 0u) spu_rchcnt_diag(ctx, channel, cfg);
    if (channel > 31u || ((SPU_RCHCNT_SPECIAL_MASK >> channel) & 1u) == 0u)
        return 1;
    return spu_rchcnt_special(ctx, channel);
}

/* Wave 45A: push-free, YMM-free leaf (~100 B instead of 3.3 KiB + vzeroupper). */
uint32_t spu_rchcnt(spu_context* ctx, uint32_t channel)
{
    const uint32_t cfg = (uint32_t)spu_ch_load_int(&s_spu_ch_cfg);
    if (__builtin_expect((cfg == 0u) | ((cfg & SPU_CH_CFG_RCHCNT_DIAG) != 0u), 0))
        return spu_rchcnt_init_or_diag(ctx, channel, cfg);
    if (__builtin_expect(channel > 31u || ((SPU_RCHCNT_SPECIAL_MASK >> channel) & 1u) == 0u, 1))
        return 1;  /* MFC_RdTagStat and default: channel ready */
    return spu_rchcnt_special(ctx, channel);
}

/* ===========================================================================
 * Indirect-branch dispatch + function registry
 * ===========================================================================*/
typedef void (*spu_fn)(spu_context*);

typedef struct {
    uint32_t addr;
    spu_fn   fn;
    int      image_id;   /* which recompiled image this function belongs to */
} spu_reg_entry;

/* One entry per lifted SPU function across EVERY registered image, and a game
 * that lifts its whole SPU workload set has a lot of them: Yakuza: Dead Souls
 * registers ~170k (cri_audio alone is ~35k, gs_task ~9k, the job binaries ~11k).
 * At 65536 the registry silently truncated every image registered past the cap
 * -- and the SPURS job-chain policy, the job binaries and the Edge geometry
 * task (gs_task) register LAST, so their functions were dropped wholesale and
 * every indirect branch into them fell through to a branch-to-0. Size it for
 * the real workload; the overflow is now loud (see spu_register_function). */
#define SPU_FN_REGISTRY_MAX 262144
static spu_reg_entry s_registry[SPU_FN_REGISTRY_MAX];
static uint32_t s_registry_count = 0;

/* Accessor for the sampling profiler in ppu_loader.cpp. Its address->function
 * map is built from the PPU table alone, which leaves the SPU-lifted bodies as
 * unowned gaps -- and an [entry, next_entry) extent then charges every SPU
 * sample to whichever PPU function happens to precede it. That produced a
 * confident and completely wrong "99% of guest time in one PPU function".
 * Handing the SPU host pointers over lets the map cover both, so the gaps are
 * real entries and the extents mean something. */
/* v95: the register-cached twins (spu_rc_map) are listed after the registry proper, so sampled
 * rc code is attributed to its own LS function too (built on first use; profiler init only). */
static spu_fn spu_rc_map(spu_fn f);
static void** s_rc_list_fn; static uint32_t* s_rc_list_ls; static uint32_t s_rc_list_n; static int s_rc_list_built;
static void spu_rc_list_build(void)
{
    if (s_rc_list_built) return;
    s_rc_list_built = 1;
    s_rc_list_fn = (void**)malloc(sizeof(void*) * (s_registry_count + 1));
    s_rc_list_ls = (uint32_t*)malloc(sizeof(uint32_t) * (s_registry_count + 1));
    if (!s_rc_list_fn || !s_rc_list_ls) return;
    for (uint32_t i = 0; i < s_registry_count; i++) {
        spu_fn r = spu_rc_map(s_registry[i].fn);
        if (r && r != s_registry[i].fn) { s_rc_list_fn[s_rc_list_n] = (void*)r; s_rc_list_ls[s_rc_list_n++] = s_registry[i].addr; }
    }
}
uint32_t spu_registry_size(void) { spu_rc_list_build(); return s_registry_count + s_rc_list_n; }

int spu_registry_entry(uint32_t i, void** host, uint32_t* ls_addr)
{
    if (i >= s_registry_count) {
        i -= s_registry_count;
        if (i >= s_rc_list_n) return 0;
        if (host) *host = s_rc_list_fn[i];
        if (ls_addr) *ls_addr = s_rc_list_ls[i];
        return 1;
    }
    if (host)    *host    = (void*)s_registry[i].fn;
    if (ls_addr) *ls_addr = s_registry[i].addr;
    return 1;
}

/* Hash index over the registry. spu_lookup runs on EVERY guest indirect
 * branch -- with the Bink decoder live that is millions of dispatches per
 * second, and the old linear scan (~950 binkspu entries walked per branch)
 * dominated movie playback. Buckets chain in REGISTRATION ORDER (tail
 * append) so the first-registered-match-wins semantics of the linear scan
 * are preserved exactly; the image-id wildcard rules stay in the bucket
 * walk, which is 1-3 entries (same LS addr across overlapping images).
 * Registration is startup-single-threaded; lookups treat the index as
 * read-only. Chain links store index+1 so zero-init means "empty". */
#define SPU_FN_HASH_SIZE 131072   /* power of two, ~= MAX/2 -> load factor ~2 */
static uint32_t s_hash_head[SPU_FN_HASH_SIZE];
static uint32_t s_hash_tail[SPU_FN_HASH_SIZE];
static uint32_t s_hash_next[SPU_FN_REGISTRY_MAX];

static inline uint32_t spu_fn_hash(uint32_t addr)
{
    return ((addr >> 2) * 2654435761u) & (SPU_FN_HASH_SIZE - 1);
}

/* Image currently being registered. SPURS images (kernel/policy/job) overlap in
 * LS, so each registers under a distinct id via spu_begin_image() before calling
 * its (prefixed) spu_recomp_register(). Single-image callers leave it 0. */
static int s_reg_image = 0;
void spu_begin_image(int image_id) { s_reg_image = image_id; }

/* v98f: one bit per LS word: some image registered a lifted function there. The fast interpreter
 * loop (spu_interp.c) tests it before its per-step rejoin lookup; the registry is append-only. */
uint8_t g_spu_fn_bitmap[0x40000 / 32];
SPU_CH_ALIGN64 volatile uint32_t g_spu_fn_reg_gen;   /* v98f: bumped after every registration (interpreter decode-cache flags) */
void spu_register_function(uint32_t addr, spu_fn fn)
{
    if (addr < 0x40000u) g_spu_fn_bitmap[addr >> 5] |= (uint8_t)(1u << ((addr >> 2) & 7));
#if defined(_MSC_VER) && !defined(__clang__)
    _InterlockedIncrement((volatile long*)&g_spu_fn_reg_gen);
#else
    __atomic_add_fetch(&g_spu_fn_reg_gen, 1u, __ATOMIC_RELEASE);
#endif
    if (s_registry_count >= SPU_FN_REGISTRY_MAX) {
        /* Silent truncation here dropped whole late-registered SPU images and
         * cost a multi-round hunt (the branch-to-0 looked like a lifter/overlay
         * bug). Never again: say so, once, loudly, with the number to raise the
         * cap to. */
        static int warned = 0;
        if (!warned) {
            warned = 1;
            fprintf(stderr,
                    "[spu] FATAL: SPU function registry full at %u entries "
                    "(SPU_FN_REGISTRY_MAX=%u) -- image %d function 0x%05X and all "
                    "later registrations DROPPED. Raise SPU_FN_REGISTRY_MAX.\n",
                    s_registry_count, (unsigned)SPU_FN_REGISTRY_MAX,
                    s_reg_image, addr);
            fflush(stderr);
        }
        return;
    }
    uint32_t i = s_registry_count;
    s_registry[i].addr = addr;
    s_registry[i].fn = fn;
    s_registry[i].image_id = s_reg_image;
    s_registry_count = i + 1;
    uint32_t h = spu_fn_hash(addr);
    s_hash_next[i] = 0;
    if (s_hash_head[h] == 0)
        s_hash_head[h] = i + 1;
    else
        s_hash_next[s_hash_tail[h] - 1] = i + 1;
    s_hash_tail[h] = i + 1;
}

/* Report a CROSS-IMAGE match: the registry served a function some other image
 * registered at this address, because one side's image_id was the 0 wildcard.
 *
 * This is a real hazard, reported with evidence by @canersaka (#59): SPURS job
 * chains load job binaries into descriptor-assigned LS slots, so the same binary
 * can sit at different addresses on different rounds. If the lift was fixed-base
 * and the exact match misses, the wildcard can serve ANOTHER image's function at
 * that address -- the job then runs the wrong program end to end, returns
 * cleanly, and the only symptom is something three layers downstream that never
 * happens. Their words: one log line would have saved a day.
 *
 * Logging, not refusing. Refusing the wildcard outright was measured and does
 * NOT survive contact: a dormant task image can register spans overlapping the
 * resident kernel's low LS range, so a legitimate service-to-kernel yield gets
 * falsely rejected. Telling resident from dormant needs residency tracking the
 * registry does not have. So this reports and keeps going.
 *
 * Deduped per (addr, from, to): spu_lookup runs millions of times a second, and
 * a substitution that repeats every dispatch would bury the log it is meant to
 * make readable. */
static void spu_report_cross_image(uint32_t addr, int want, int got)
{
    enum { SEEN_MAX = 64 };
    static struct { uint32_t addr; int want, got; } seen[SEEN_MAX];
    static unsigned n_seen = 0;
    for (unsigned i = 0; i < n_seen; i++)
        if (seen[i].addr == addr && seen[i].want == want && seen[i].got == got)
            return;
    if (n_seen < SEEN_MAX) {
        seen[n_seen].addr = addr; seen[n_seen].want = want; seen[n_seen].got = got;
        n_seen++;
    }
    fprintf(stderr,
            "[spu] CROSS-IMAGE dispatch: LS 0x%05X requested by image %d, served "
            "by image %d's function (id-0 wildcard). If this job was loaded at a "
            "runtime-chosen base, it may be running the WRONG program -- see "
            "issue #59.\n", addr, want, got);
}

/* v95 (FPS): register-cached lifted SPU code. Each spu/<image>/spu_recomp_rc.c (generated by
 * ps3recomp/tools/spu_regcache.py) is a second copy of the image's lifted functions that keeps the
 * SPU registers in host locals between runtime calls, with ctx->gpr exact at every call, channel op,
 * transfer and return -- so the two copies are interchangeable at any of those boundaries. Each rc
 * TU hands the runtime its (original fn, rc fn) pairs from a constructor; spu_lookup and the
 * policy-module entry serve the rc twin when it is on. SPU_REGCACHE=0 -> original code only;
 * SPU_REGCACHE=ab with PS3_AB -> rc in even A/B phases, original in odd ones ([ABFPS] per phase). */
#define SPU_RC_MAXT 96
static const void* const* s_rc_tab[SPU_RC_MAXT];
static unsigned s_rc_tabn[SPU_RC_MAXT];
static unsigned s_rc_ntab;
static const void** s_rc_hash;          /* [2*size]: key = original fn, value = rc fn */
static uint32_t s_rc_mask;
static volatile long s_rc_state;        /* 0 = not built, 1 = building, 2 = ready */
static int s_rc_mode = -1;              /* 0 off, 1 on, 2 A/B */
static unsigned long s_rc_npairs;
void spu_rc_add_pairs(const void* const* pairs, unsigned n)
{
    if (s_rc_ntab < SPU_RC_MAXT) { s_rc_tab[s_rc_ntab] = pairs; s_rc_tabn[s_rc_ntab] = n; s_rc_ntab++; }
}
static inline uint32_t spu_rc_slot(const void* f)
{
    uint64_t x = (uint64_t)(uintptr_t)f; x ^= x >> 29; x *= 0x9E3779B97F4A7C15ull;
    return (uint32_t)(x >> 32);
}
static void spu_rc_build(void)
{
    unsigned long total = 0;
    for (unsigned t = 0; t < s_rc_ntab; t++) total += s_rc_tabn[t];
    uint32_t size = 1024; while (size < 2 * total) size <<= 1;
    const void** h = (const void**)calloc((size_t)size * 2, sizeof(void*));
    if (h) {
        for (unsigned t = 0; t < s_rc_ntab; t++)
            for (unsigned i = 0; i < s_rc_tabn[t]; i++) {
                const void* k = s_rc_tab[t][2 * i]; const void* v = s_rc_tab[t][2 * i + 1];
                if (!k || !v) continue;
                uint32_t j = spu_rc_slot(k) & (size - 1);
                while (h[2 * j] && h[2 * j] != k) j = (j + 1) & (size - 1);
                h[2 * j] = k; h[2 * j + 1] = v;
            }
        s_rc_npairs = total;
    }
    s_rc_mask = size - 1;
    s_rc_hash = h;
}
static void spu_rc_init(void)
{
#if defined(__GNUC__) || defined(__clang__)
    long exp = 0;
    if (__atomic_compare_exchange_n(&s_rc_state, &exp, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        const char* e = getenv("SPU_REGCACHE");
        int mode = (e && *e == '0') ? 0 : (e && (*e == 'a' || *e == 'A')) ? 2 : 1;
        if (mode == 2) { const char* ab = getenv("PS3_AB"); if (!ab || *ab == '0' || !*ab) mode = 1; }
        /* the rc copy's LS accessors carry no diagnostic hooks: serve the original code when one is on */
        if (getenv("SPU_LS_WATCH") || getenv("SPU_LS_LOWREAD") || getenv("SPU_SMC_WATCH")) mode = 0;
        if (!s_rc_ntab) mode = 0;
        if (mode) spu_rc_build();
        if (!s_rc_hash) mode = 0;
        s_rc_mode = mode;
        fprintf(stderr, "[SPU] v95 register-cached lifted SPU code: %s (%lu fn pairs from %u images; SPU_REGCACHE=0 off, =ab A/B)\n",
                mode == 0 ? "OFF" : mode == 1 ? "ON" : "A/B (even PS3_AB phases on)", s_rc_npairs, s_rc_ntab);
        fflush(stderr);
        __atomic_store_n(&s_rc_state, 2, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&s_rc_state, __ATOMIC_ACQUIRE) != 2) { }
    }
#else
    if (InterlockedCompareExchange(&s_rc_state, 1, 0) == 0) {
        const char* e = getenv("SPU_REGCACHE");
        int mode = (e && *e == '0') ? 0 : (e && (*e == 'a' || *e == 'A')) ? 2 : 1;
        if (mode == 2) { const char* ab = getenv("PS3_AB"); if (!ab || *ab == '0' || !*ab) mode = 1; }
        if (getenv("SPU_LS_WATCH") || getenv("SPU_LS_LOWREAD") || getenv("SPU_SMC_WATCH")) mode = 0;
        if (!s_rc_ntab) mode = 0;
        if (mode) spu_rc_build();
        if (!s_rc_hash) mode = 0;
        s_rc_mode = mode;
        fprintf(stderr, "[SPU] v95 register-cached lifted SPU code: %s (%lu fn pairs from %u images)\n",
                mode == 0 ? "OFF" : mode == 1 ? "ON" : "A/B", s_rc_npairs, s_rc_ntab);
        InterlockedExchange(&s_rc_state, 2);
    } else {
        while (s_rc_state != 2) { }
    }
#endif
}
/* 1 when the rc copy should be served right now. */
int spu_rc_active(void)
{
    if (__builtin_expect(s_rc_state != 2, 0)) spu_rc_init();
    if (s_rc_mode != 2) return s_rc_mode;
    extern volatile int g_ab_mask;
    return (g_ab_mask & 1) == 0;
}
/* The rc twin of an original lifted function (or f itself when it has none). */
static spu_fn spu_rc_map(spu_fn f)
{
    if (!f) return f;
    if (__builtin_expect(s_rc_state != 2, 0)) spu_rc_init();
    if (!s_rc_hash) return f;
    uint32_t j = spu_rc_slot((const void*)f) & s_rc_mask;
    for (;;) {
        const void* k = s_rc_hash[2 * j];
        if (!k) return f;
        if (k == (const void*)f) return (spu_fn)s_rc_hash[2 * j + 1];
        j = (j + 1) & s_rc_mask;
    }
}
spu_fn spu_rc_select(spu_fn f) { return spu_rc_active() ? spu_rc_map(f) : f; }

/* v28b (FPS): per-thread direct-mapped cache in front of the registry chain walk.
 * The 21 WWS job modules all lift at LS 0x4000+, so chains at those addresses hold
 * one entry per image and every dispatch compared image ids down the chain. The
 * registry is append-only and a new entry lands at its chain's TAIL, so a cached
 * HIT can never be shadowed later; misses are not cached. SPU_LOOKUP_CACHE=0 -> off. */
#define SPU_LK_N 2048
/* v143: misses are cached too, tagged with the registry generation (g_spu_fn_reg_gen, bumped on every
 * registration), so a later registration invalidates them. play142 profile: the dispatcher tries the
 * resident overlay first and every PM-code dispatch (pc < 0x4000) MISSED there -> a chain walk each time. */
static SPU_THREAD_LOCAL struct { uint32_t addr; int img; spu_fn fn; int rc; uint32_t gen; int valid; } t_spu_lk[SPU_LK_N];
extern volatile uint32_t g_spu_fn_reg_gen;
static spu_fn spu_lookup_slow(uint32_t addr, int image_id);
spu_fn spu_lookup(uint32_t addr, int image_id)
{
    static int s_on = -1;
    if (s_on < 0) { const char* e = getenv("SPU_LOOKUP_CACHE"); s_on = (e && *e == '0') ? 0 : 1; }
    const int rc = (s_rc_state == 2 && s_rc_mode == 1) ? 1 : spu_rc_active();   /* v95: serve the register-cached twin (v183: inline common case) */
    if (!s_on) { spu_fn f0 = spu_lookup_slow(addr, image_id); return rc ? spu_rc_map(f0) : f0; }
    uint32_t k = ((addr >> 2) ^ ((uint32_t)image_id * 0x9E3779B1u)) & (SPU_LK_N - 1);
    const uint32_t gen = g_spu_fn_reg_gen;
    if (t_spu_lk[k].valid && t_spu_lk[k].addr == addr && t_spu_lk[k].img == image_id && t_spu_lk[k].rc == rc &&
        (t_spu_lk[k].fn || t_spu_lk[k].gen == gen))
        return t_spu_lk[k].fn;
    spu_fn f = spu_lookup_slow(addr, image_id);
    if (f && rc) f = spu_rc_map(f);
    t_spu_lk[k].addr = addr; t_spu_lk[k].img = image_id; t_spu_lk[k].fn = f; t_spu_lk[k].rc = rc;
    t_spu_lk[k].gen = gen; t_spu_lk[k].valid = 1;
    return f;
}
static spu_fn spu_lookup_slow(uint32_t addr, int image_id)
{
    /* Match the context's active image; image_id 0 (context or entry) matches
     * any, for back-compat with single-image contexts. */
    for (uint32_t n = s_hash_head[spu_fn_hash(addr)]; n; n = s_hash_next[n - 1]) {
        const spu_reg_entry* e = &s_registry[n - 1];
        if (e->addr == addr &&
            (image_id == 0 || e->image_id == 0 || e->image_id == image_id)) {
            /* One compare on the return path; the report itself is rare. */
            if (e->image_id != image_id)
                spu_report_cross_image(addr, image_id, e->image_id);
            return e->fn;
        }
    }
    return NULL;
}

/* Which image registered a function at this LS address, or -1 if none did.
 *
 * Deliberately NOT spu_lookup(addr, 0): that call means "dispatch here in a
 * context with no image", so it reports a cross-image substitution for every
 * hit in a real image. This is a question about the registry, not a dispatch,
 * and it runs once per SPU thread start. First match wins, in registration
 * order, so it agrees with which function spu_lookup would actually serve. */
int spu_image_of_function(uint32_t addr)
{
    for (uint32_t n = s_hash_head[spu_fn_hash(addr)]; n; n = s_hash_next[n - 1]) {
        const spu_reg_entry* e = &s_registry[n - 1];
        if (e->addr == addr) return e->image_id;
    }
    return -1;
}

/* Does a lifted function exist at this LS address (any image)? Lets the lv2
 * layer decide between real SPU execution and the PPU-fallback paths. */
int spu_have_function(uint32_t addr)
{
    return spu_image_of_function(addr) >= 0;
}

/* The pure interpreter's fast-path "is this LSA already lifted?" probe
 * (spu_interp.c, rejoin path). It IS the registry lookup, so overlay eviction and
 * self-modifying-code invalidation are honored automatically. Lived in
 * spu_fn_registry.c before the registry was consolidated into this TU. */
spu_lifted_fn spu_lifted_lookup(const spu_context* ctx, uint32_t lsa)
{
    return (spu_lifted_fn)spu_lookup(lsa, ctx ? ctx->image_id : 0);
}

/* ---- Swappable code overlays (see spu_context.resident_ovl) --------------
 * A title registers each runtime-streamed overlay's SOURCE content EA with
 * the image id its lifted functions were registered under. The MFC GET path
 * marks that overlay resident in the streaming context; dispatch retries a
 * primary-image miss against the resident overlay's registry. */
typedef struct { uint32_t src_ea; int image_id; uint8_t sig[16]; int has_sig; uint32_t span; } spu_ovl_src;
/* 6 FMOD codec/DSP overlays + up to 89 WWS job-code modules (all stream into
 * the same job code buffer at LS 0x4000, dispatched by content signature). */
#define SPU_OVL_SRC_MAX 128
static spu_ovl_src s_ovl_src[SPU_OVL_SRC_MAX];
static int s_ovl_src_count = 0;
/* v156 SPU_OVL_FILTER (default 1; 0 = old): spu_overlay_note_get runs after EVERY DMA GET (play155 [DMASTAT]:
 * up to 3.4 M GET/s, avg ~800 B) and walked all registered overlay sources, a 16-byte memcmp per signature entry
 * for every GET >= 512 B (inFamous: 19 job-module signatures). These two summaries let it return early when no
 * entry can match: no EA-keyed entry registered, and either the GET is < 512 B (signatures need >= 512) or the
 * first word of the data is not the first word of any signature (bitmap; false positives just run the loop). */
static int s_ovl_n_ea = 0;               /* entries keyed by source EA (has_sig == 0) */
static int s_ovl_n_sig = 0;              /* entries keyed by 16-byte signature (has_sig == 1) */
static uint32_t s_ovl_ea_min = 0xFFFFFFFFu;
static uint32_t s_ovl_ea_max = 0u;
static uint32_t s_ovl_sigbits[128];      /* 4096-bit filter over the first word of every signature */
static int s_ovl_filter = -1;
int g_spu_ovl_fast_skip = 0;             /* 1 when size < 512 && no resident_code can skip spu_overlay_note_get */
static inline uint32_t spu_ovl_sigbit(const uint8_t* p) { uint32_t w; memcpy(&w, p, 4); return (w * 0x9E3779B1u) >> 20; }

void spu_overlay_register_source(uint32_t content_ea, int image_id)
{
    if (s_ovl_src_count < SPU_OVL_SRC_MAX) {
        s_ovl_src[s_ovl_src_count].src_ea = content_ea;
        s_ovl_src[s_ovl_src_count].image_id = image_id;
        s_ovl_src[s_ovl_src_count].has_sig = 0;
        if (content_ea < s_ovl_ea_min) s_ovl_ea_min = content_ea;
        if (content_ea > s_ovl_ea_max) s_ovl_ea_max = content_ea;
        g_spu_ovl_fast_skip = 0;         /* EA-keyed overlay registered: disable <512B inline skip */
        s_ovl_n_ea++;                    /* v156: before the entry becomes visible */
        s_ovl_src_count++;
    }
}

/* Register a bounded code image that may coexist with other streamed images.
 * Its functions must be translated at the local-store addresses used by the title. */
void spu_overlay_register_region(uint32_t content_ea, uint32_t span, int image_id)
{
    if (!span || span > SPU_LS_SIZE || s_ovl_src_count >= SPU_OVL_SRC_MAX) return;
    spu_overlay_register_source(content_ea, image_id);
    s_ovl_src[s_ovl_src_count - 1].span = span;
}

/* Register one-way runtime entries that replace the guest call stack.
 * Matching the resolved function, not just its LS address, avoids affecting
 * unrelated overlays using the same address. Registration precedes execution. */
static struct { uint32_t entry; int image_id; } s_stack_reset[16];
static unsigned s_stack_reset_count;
void spu_register_stack_reset_entry(uint32_t entry, int image_id)
{
    if (s_stack_reset_count < 16) {
        s_stack_reset[s_stack_reset_count].entry = entry & SPU_LS_MASK;
        s_stack_reset[s_stack_reset_count++].image_id = image_id;
        g_spu_stack_reset_n = s_stack_reset_count;   /* v30: inline gate in spu_tlc */
        spu_xfer_fast_refresh();
    }
}

/* Also called before direct trampoline transfers: generated calls can enter
 * a stack-switching routine without going through spu_indirect_branch. */
void spu_check_stack_reset(spu_context* ctx, void (*fn)(spu_context*))
{
    if (!ctx->host_depth || !s_spu_halt_armed || ctx->policy_mode) return;
    for (unsigned i = 0; i < s_stack_reset_count; ++i)
        if (ctx->pc == s_stack_reset[i].entry &&
            (fn == spu_lookup_slow(ctx->pc, s_stack_reset[i].image_id) ||          /* v95: either copy */
             fn == spu_rc_map(spu_lookup_slow(ctx->pc, s_stack_reset[i].image_id)))) {
            g_spu_trampoline_fn = 0;
            spu_halt_jump(2);
        }
}

/* SPURS taskset TASK entries (see spu_context.resident_task). A taskset can hold
 * several tasks whose lifts share the SAME LS base -- the co-resident task-code
 * region -- so no LS address identifies which task owns it. The title registers
 * each task's ELF ENTRY point with the image id its functions were registered
 * under; spu_indirect_branch adopts that image the moment the policy branches
 * into the entry from outside the region. This is what lets each such task be
 * registered under its own real image id instead of the id-0 wildcard, so a
 * dormant co-resident task can no longer shadow the one the policy launched. */
#define SPU_TASK_ENTRY_MAX 16
static struct { uint32_t entry; int image_id; } s_task_entry[SPU_TASK_ENTRY_MAX];
static int s_task_entry_count = 0;
void spu_taskset_register_task_entry(uint32_t entry, int image_id)
{
    if (s_task_entry_count < SPU_TASK_ENTRY_MAX) {
        s_task_entry[s_task_entry_count].entry = entry & SPU_LS_MASK;
        s_task_entry[s_task_entry_count].image_id = image_id;
        s_task_entry_count++;
    }
}
static int spu_taskset_task_image(uint32_t entry)
{
    for (int i = 0; i < s_task_entry_count; i++)
        if (s_task_entry[i].entry == entry) return s_task_entry[i].image_id;
    return 0;
}
/* Resume PCs and even fresh entry PCs overlap between task ELFs. The
 * taskset policy's TaskInfo identifies which ELF it has actually loaded. */
static struct { uint32_t elf_ea; int image_id, policy_image_id; }
    s_task_elf[SPU_TASK_ENTRY_MAX];
static int s_task_elf_count;
void spu_taskset_register_task_elf(uint32_t elf_ea, int image_id, int policy_image_id)
{
    if (s_task_elf_count < SPU_TASK_ENTRY_MAX) {
        s_task_elf[s_task_elf_count].elf_ea = elf_ea & ~7u;
        s_task_elf[s_task_elf_count].image_id = image_id;
        s_task_elf[s_task_elf_count++].policy_image_id = policy_image_id;
    }
}
static int spu_taskset_resident_image(const spu_context* ctx)
{
    const uint8_t* p = ctx->ls + 0x2794; /* SpursTasksetContext.taskInfo.elf */
    uint32_t elf = (((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
                    ((uint32_t)p[2] << 8) | p[3]) & ~7u;
    for (int i = 0; i < s_task_elf_count; ++i)
        if (s_task_elf[i].elf_ea == elf &&
            s_task_elf[i].policy_image_id == ctx->resident_ovl)
            return s_task_elf[i].image_id;
    return 0;
}
/* Lowest LS address of the shared task-code region: the taskset tasks all lift
 * at LS 0x3000 (below it is the SPURS kernel/policy/context, 0x290..0x2FFF). */
#define SPU_TASKSET_TASK_LO 0x3000u

/* Content-signature variant: FMOD COPIES codec overlays to the heap before
 * streaming them into the swap slot, so the source EA is unknowable ahead of
 * time -- match the first 16 bytes of the streamed content instead. */
void spu_overlay_register_sig(const uint8_t sig[16], int image_id)
{
    if (s_ovl_src_count < SPU_OVL_SRC_MAX) {
        s_ovl_src[s_ovl_src_count].src_ea = 0;
        s_ovl_src[s_ovl_src_count].image_id = image_id;
        memcpy(s_ovl_src[s_ovl_src_count].sig, sig, 16);
        s_ovl_src[s_ovl_src_count].has_sig = 1;
        { uint32_t b = spu_ovl_sigbit(sig); s_ovl_sigbits[b >> 5] |= 1u << (b & 31); }   /* v156 */
        s_ovl_n_sig++;
        s_ovl_src_count++;
    }
}

/* Called from the MFC GET path after the copy: ls points at the JUST-COPIED
 * bytes. EA match first (exact, cheap), then content signature for sizeable
 * chunks (overlay bodies are >= 0x500 bytes). */
/* SPU_DUMP_OVL=<dir>[,<lsa>]: write out every distinct code body streamed into
 * LS <lsa> (default 0x5000, the job code buffer), so job bodies the title
 * keeps in its own data can be lifted. A body larger than one DMA arrives as
 * consecutive GETs (contiguous EA and LS); those are appended to the same
 * file. One file per source EA: ovl_<ea>.bin. */
static void spu_ovl_dump(spu_context* ctx, uint32_t ea, uint32_t lsa, const uint8_t* ls, uint32_t size)
{
    static int s_on = -1; static char s_dir[400]; static uint32_t s_lsa = 0x5000;
    if (s_on < 0) { const char* e = getenv("SPU_DUMP_OVL"); s_on = e && *e;
        if (s_on) { snprintf(s_dir, sizeof s_dir, "%s", e);
                    char* c = strchr(s_dir, ','); if (c) { *c = 0; s_lsa = (uint32_t)strtoul(c + 1, 0, 0); } } }
    if (!s_on) return;
    static uint32_t s_seen[256]; static unsigned s_n;
    static SPU_TLS uint32_t t_src, t_next_ea, t_next_lsa;
    FILE* f = NULL; char path[512];
    if (lsa == s_lsa && size >= 256) {
        for (unsigned i = 0; i < s_n; i++) if (s_seen[i] == ea) { t_src = 0; return; }
        if (s_n < 256) s_seen[s_n++] = ea;
        t_src = ea;
        snprintf(path, sizeof path, "%s/ovl_%08X.bin", s_dir, ea);
        f = fopen(path, "wb");
        fprintf(stderr, "[spu-ovl-dump] img=%d body ea=0x%08X size=%u -> %s\n", ctx->image_id, ea, size, path);
    } else if (t_src && ea == t_next_ea && lsa == t_next_lsa) {
        snprintf(path, sizeof path, "%s/ovl_%08X.bin", s_dir, t_src);
        f = fopen(path, "ab");
    } else { t_src = 0; return; }
    if (f) { fwrite(ls, 1, size, f); fclose(f); }
    t_next_ea = ea + size; t_next_lsa = lsa + size;
}

/* SPU_LOCKGUARD=<hex ea>: the word at that EA is a ticket lock (serving,next
 * halfwords). Log any SPU write that moves either halfword by anything other
 * than 0 or +1 -- a stale whole-line store rolling the lock back. `src` is the
 * new bytes for [ea, ea+size). */
void spu_lockguard_check(spu_context* ctx, uint32_t ea, const uint8_t* src, uint32_t size, const char* what)
{
    static int64_t s_g = -2;
    if (s_g == -2) { const char* e = getenv("SPU_LOCKGUARD"); s_g = e ? (int64_t)strtoul(e, 0, 16) : -1; }
    if (s_g < 0 || !vm_base) return;
    uint32_t g = (uint32_t)s_g;
    if (g < ea || g + 4 > ea + size) return;
    const uint8_t* o = vm_base + g; const uint8_t* n = src + (g - ea);
    unsigned os = (o[0] << 8) | o[1], on = (o[2] << 8) | o[3];
    unsigned ns = (n[0] << 8) | n[1], nn = (n[2] << 8) | n[3];
    int bad = !(ns == os || ns == ((os + 1) & 0xFFFF)) || !(nn == on || nn == ((on + 1) & 0xFFFF));
    if (bad) { static int c; if ((c < 32 && c++ < 32))
        fprintf(stderr, "[lockguard] %s img=%d pc=0x%05X ea=0x%08X size=%u: %04X/%04X -> %04X/%04X\n",
                what, ctx ? ctx->image_id : -1, ctx ? (unsigned)(ctx->pc & SPU_LS_MASK) : 0u,
                ea, size, os, on, ns, nn); }
}

/* v163 inFamous visibility job (jobmod_50f371dc382d, overlay 205) probe. The WWS PM fetches each job's
 * DMA list element by element; element 0 = 0x70 param block (+0x20 plane count, +0x24 0x2400, +0x34 0x00914F80),
 * element 1 = the view's plane list (32 B per plane: {nx,ny,nz,d, is_node, skip, 0, 0}; inside = n.p - d >= 0).
 * Views: 4 planes = A, 6 = shadow cascades, >6 = MAIN camera: planes 0..3 frustum, 4.. occlusion plane tree.
 *   OCC_DIAG=1 : count main-view jobs whose plane count != fetched size/32, log the first 32 + stats every 5 s.
 *   g_occ_live (OCC_OFF=<n> start value, F4 in the game window cycles 0 -> 1 -> 2 -> 0):
 *     0 normal; 1 tree planes 4.. neutralised to n=0, d=+1e30; 2 the same with d=-1e30. Flags/skips/count untouched.
 *   (v163b changed the COUNT to 4 instead -> the game hung at world load; never do that.)  */
volatile int g_occ_live = 0;    /* v167: 0 by default (OCC_OFF read by the probe's first call) */
static int s_occ_diag = -1;
static SPU_THREAD_LOCAL spu_context* t_occ_ctx;
static SPU_THREAD_LOCAL int t_occ_pending;
static SPU_THREAD_LOCAL uint32_t t_occ_n;
static volatile long s_occ_jobs, s_occ_mis, s_occ_short, s_occ_mod;
static void spu_occ_probe(spu_context* ctx, uint32_t ea, const uint8_t* ls, uint32_t size)
{
    if (s_occ_diag < 0) {
        const char* e = getenv("OCC_DIAG"); int d = (e && *e == '1');
        { e = getenv("OCC_OFF"); if (e && !g_occ_live) { g_occ_live = atoi(e); if (g_occ_live < 0 || g_occ_live > 2) g_occ_live = 0; } }
        s_occ_diag = d;
        fprintf(stderr, "[occ] v163c job-205 main-view probe: diag %s, start mode %d (0 normal, 1 tree planes d=+1e30, 2 d=-1e30; F4 cycles)\n",
                d ? "ON" : "off", g_occ_live);
    }
    if (!s_occ_diag && !g_occ_live) { t_occ_pending = 0; return; }
    #define OCC_BE32(p) (((uint32_t)(p)[0] << 24) | ((uint32_t)(p)[1] << 16) | ((uint32_t)(p)[2] << 8) | (p)[3])
    if (size == 0x70 && OCC_BE32(ls + 0x24) == 0x2400u && OCC_BE32(ls + 0x34) == 0x00914F80u) {
        t_occ_ctx = ctx; t_occ_pending = 1; t_occ_n = OCC_BE32(ls + 0x20);
        return;
    }
    if (!t_occ_pending || t_occ_ctx != ctx) return;
    t_occ_pending = 0;
    uint32_t n = t_occ_n;
    if (n <= 6 || (size & 31)) return;                      /* A / shadow views, or not a plane list */
    long jobs = __sync_add_and_fetch(&s_occ_jobs, 1);
    if (n != size / 32) {
        long k = __sync_add_and_fetch(&s_occ_mis, 1);
        if (n > size / 32) __sync_add_and_fetch(&s_occ_short, 1);
        if (s_occ_diag && k <= 32)
            fprintf(stderr, "[occ] MISMATCH main view: count %u planes, fetched 0x%X B = %u planes (ea 0x%08X) job #%ld\n",
                    n, size, size / 32, ea, jobs);
    }
    int mode = g_occ_live;
    if (mode == 1 || mode == 2) {
        uint32_t m = n < size / 32 ? n : size / 32;
        uint8_t* p = (uint8_t*)ls;
        const uint32_t dbits = mode == 1 ? 0x7149F2CAu : 0xF149F2CAu;   /* +-1e30f */
        for (uint32_t i = 4; i < m; i++) {
            uint8_t* q = p + 32 * i;
            memset(q, 0, 12);
            q[12] = (uint8_t)(dbits >> 24); q[13] = (uint8_t)(dbits >> 16); q[14] = (uint8_t)(dbits >> 8); q[15] = (uint8_t)dbits;
        }
        __sync_add_and_fetch(&s_occ_mod, 1);
    }
    if (s_occ_diag) {
        static volatile long long s_t0; extern unsigned long long ps3_ms_now(void);
        unsigned long long now = ps3_ms_now();
        if (!s_t0) s_t0 = (long long)now;
        if (now - (unsigned long long)s_t0 >= 5000) {
            s_t0 = (long long)now;
            fprintf(stderr, "[occ] stats: main-view jobs %ld, count!=size %ld (count>size %ld), neutralised %ld, mode %d; last n=%u size=0x%X\n",
                    s_occ_jobs, s_occ_mis, s_occ_short, s_occ_mod, g_occ_live, n, size);
        }
    }
    #undef OCC_BE32
}

void spu_overlay_note_get(spu_context* ctx, uint32_t ea, const uint8_t* ls, uint32_t size)
{
    uint32_t lsa = (uint32_t)(ls - ctx->ls);
    /* v167: this runs after EVERY SPU GET (~3.8 M/s in the city); the two diagnostics are off in normal play,
     * so one predictable branch skips both (bit0 = occlusion probe env, bit1 = SPU_DUMP_OVL; F4 sets g_occ_live). */
    { static int s_nd = -1;
      if (__builtin_expect(s_nd != 0 || g_occ_live > 0, 0)) {
          if (s_nd < 0) { const char* e1 = getenv("OCC_DIAG"); const char* e2 = getenv("OCC_OFF"); const char* e3 = getenv("SPU_DUMP_OVL");
                          s_nd = (((e1 && *e1 == '1') || (e2 && *e2 > '0')) ? 1 : 0) | ((e3 && *e3) ? 2 : 0); }
          if ((s_nd & 1) || g_occ_live > 0) spu_occ_probe(ctx, ea, ls, size);
          if (s_nd & 2) spu_ovl_dump(ctx, ea, lsa, ls, size);
      }
      if (__builtin_expect(s_ovl_filter < 0, 0)) {
          const char* e = getenv("SPU_OVL_FILTER");
          s_ovl_filter = (e && *e == '0') ? 0 : 1;
          fprintf(stderr, "[spu] v156 overlay GET filter: %s (SPU_OVL_FILTER=0 off)\n", s_ovl_filter ? "ON" : "off");
      }
      if (__builtin_expect(g_spu_ovl_fast_skip == 0 && s_nd == 0 && s_ovl_filter == 1 && s_ovl_n_ea == 0, 0))
          g_spu_ovl_fast_skip = 1;
    }
    if (__builtin_expect((ctx->resident_code[0].image_id | ctx->resident_code[1].image_id |
                          ctx->resident_code[2].image_id | ctx->resident_code[3].image_id) != 0, 0)) {
        for (unsigned slot = 0; slot < 4; ++slot) {
            if (!ctx->resident_code[slot].image_id) continue;
            uint32_t base = ctx->resident_code[slot].lsa;
            uint32_t end = base + ctx->resident_code[slot].size;
            if (lsa < end && lsa + size > base &&
                (lsa < base || ea != ctx->resident_code[slot].source_ea + (lsa - base)))
                ctx->resident_code[slot].image_id = 0;
        }
    }
    /* v156 / Wave 30: O(1) EA min/max range guard + 4096-bit signature bloom filter */
    int ea_possible = (s_ovl_n_ea != 0 && ea >= s_ovl_ea_min && ea <= s_ovl_ea_max);
    int sig_possible = (s_ovl_n_sig != 0 && size >= 512);
    if (__builtin_expect(s_ovl_filter != 0, 1)) {
        if (sig_possible) {
            const uint32_t b = spu_ovl_sigbit(ls);
            sig_possible = ((s_ovl_sigbits[b >> 5] >> (b & 31)) & 1u) != 0u;
        }
        if (__builtin_expect(!ea_possible && !sig_possible, 1)) return;
    } else {
        ea_possible = (s_ovl_n_ea != 0);
    }
    uint64_t l0 = 0, l1 = 0;
    if (sig_possible) { memcpy(&l0, ls, 8); memcpy(&l1, ls + 8, 8); }
    for (int i = 0; i < s_ovl_src_count; i++) {
        const spu_ovl_src* o = &s_ovl_src[i];
        int hit;
        if (o->has_sig) {
            if (!sig_possible) continue;
            uint64_t s0, s1; memcpy(&s0, o->sig, 8); memcpy(&s1, o->sig + 8, 8);
            hit = (l0 == s0 && l1 == s1);
        } else {
            if (!ea_possible) continue;
            hit = (o->src_ea == ea);
        }
        if (hit) {
            if (o->span) {
                if (lsa + o->span > SPU_LS_SIZE) return;
                for (unsigned slot = 0; slot < 4; ++slot) {
                    if (ctx->resident_code[slot].image_id && ctx->resident_code[slot].lsa != lsa)
                        continue;
                    ctx->resident_code[slot].lsa = lsa;
                    ctx->resident_code[slot].size = o->span;
                    ctx->resident_code[slot].source_ea = ea;
                    ctx->resident_code[slot].image_id = o->image_id;
                    return;
                }
                fprintf(stderr, "[spu-ovl] no free resident code span for image %d\n", o->image_id);
                return;
            }
            if (ctx->resident_ovl != o->image_id) {
                ctx->resident_ovl = o->image_id;
                { static int _n = 0; if ((_n < 32 && _n++ < 32))
                    fprintf(stderr, "[spu-ovl] img=%d streamed overlay src=0x%08X "
                            "-> LS 0x%05X size=%u -> resident ovl image %d%s\n",
                            ctx->image_id, ea, (uint32_t)(ls - ctx->ls), size,
                            ctx->resident_ovl, o->has_sig ? " (sig match)" : ""); }
            }
            return;
        }
    }
}

/* 2026-10-04 (inFamous): WWS job modules are lifted (spu/jobmod_*, image ids 200+,
 * lifted at base 0x4000). Re-identify the module in the job code buffer on EVERY
 * dispatch into it -- the PM streams a different module into the same buffer per
 * job, and a resident-overlay lookup would otherwise run the PREVIOUS module's lift
 * at the new module's addresses. Called from ALL dispatch paths (full resolver,
 * spu_dispatch_mt fast path, drain resume). inFamous' PM is image 1, LBP's image 2.
 * WWS_JOB_LIFTED=0 -> always interpret job code. */
int g_wws_job_lifted = -1;
/* v183: the one-entry module-header cache moved to file scope so the inline fast check below can read it.
 * Wave 57C: one TLS struct so the fast check pays a single TLS lookup instead of three. */
typedef struct {
    spu_context* ctx;
    uint64_t hdr[2];
    int img;
} spu_wws_ovl_cache_t;
static SPU_THREAD_LOCAL spu_wws_ovl_cache_t t_ovlc;
void spu_wws_job_refresh_ovl(spu_context* ctx, uint32_t pc);
/* v183 (FPS): perf184 w2 lane (the PPU waits on it 22 % of the frame): spu_wws_job_refresh_ovl 5.3 % -- it runs on
 * every indirect branch into job code and its prologue (8 pushes + a /GS cookie, for the cold getenv/log paths)
 * cost more than the work. This inline check returns only in the cases where the function would change nothing:
 * not image 1/2 or pc outside job code, or (lifted, code buffer at 0x4000, same ctx + same 16-byte module header
 * as the cached one, and that cached overlay already resident). Anything else -> the full function, unchanged.
 * -DSPU_REFRESH_OVL_OUTLINE = old. */
static inline __attribute__((always_inline)) void spu_wws_job_refresh_ovl_fast(spu_context* ctx, uint32_t pc)
{
#if !defined(SPU_REFRESH_OVL_OUTLINE)
    if ((ctx->image_id != 1 && ctx->image_id != 2) || pc < 0x4000 || pc >= 0x3E000) return;
    if (__builtin_expect(g_wws_job_lifted > 0, 1)) {
        const uint8_t* ls = ctx->ls;
        uint32_t cb_be;
        memcpy(&cb_be, ls + 0x1320, 4);
        const uint32_t cb = spu_ch_bswap32(cb_be);
        if (cb == 0x4000 && t_ovlc.ctx == ctx) {
            uint64_t h0, h1; memcpy(&h0, &ls[cb], 8); memcpy(&h1, &ls[cb + 8], 8);
            if (t_ovlc.hdr[0] == h0 && t_ovlc.hdr[1] == h1 && t_ovlc.img == ctx->resident_ovl) return;
        }
    }
#endif
    spu_wws_job_refresh_ovl(ctx, pc);
}
void spu_wws_job_refresh_ovl(spu_context* ctx, uint32_t pc)
{
    if ((ctx->image_id != 1 && ctx->image_id != 2) || pc < 0x4000 || pc >= 0x3E000) return;
    if (g_wws_job_lifted < 0) { const char* e = getenv("WWS_JOB_LIFTED"); g_wws_job_lifted = (e && *e == '0') ? 0 : 1;
        fprintf(stderr, "[spu-ovl] lifted WWS job modules: %s\n", g_wws_job_lifted ? "ON" : "OFF (WWS_JOB_LIFTED=0)"); }
    uint32_t cb = ((uint32_t)ctx->ls[0x1320] << 24) | ((uint32_t)ctx->ls[0x1321] << 16) |
                  ((uint32_t)ctx->ls[0x1322] << 8) | ctx->ls[0x1323];
    int img = 0;
    if (g_wws_job_lifted && cb == 0x4000) {
        /* One-entry per-thread cache: same context + same 16-byte module header
         * as last time -> same overlay, skip the signature scan (this runs on
         * every dispatch into job code). */
        /* v169: two inline 64-bit compares instead of a memcmp call (prof166: 4.8% of the w2 lane is this function,
         * which runs on every indirect branch into job code). */
        uint64_t h0, h1;   /* v183: t_ovlc is file-scope now (spu_wws_job_refresh_ovl_fast) */ memcpy(&h0, &ctx->ls[cb], 8); memcpy(&h1, &ctx->ls[cb + 8], 8);
        if (t_ovlc.ctx == ctx && t_ovlc.hdr[0] == h0 && t_ovlc.hdr[1] == h1) img = t_ovlc.img;
        else {
            extern int spu_overlay_match_sig(const uint8_t hdr[16]);
            img = spu_overlay_match_sig(&ctx->ls[cb]);
            if (img < 200) img = 0;
            /* v163 WWS_JOB_INTERP=205,218 (overlay ids, see jobmods_manifest.json: 200 + index):
             * interpret just these modules (A/B a single lifted job against the interpreter). */
            { static int s_ji = -1; static uint64_t s_jm;
              if (s_ji < 0) { const char* e = getenv("WWS_JOB_INTERP"); s_jm = 0;
                  while (e && *e) { long v = strtol(e, (char**)&e, 10); if (v >= 200 && v < 264) s_jm |= 1ull << (v - 200);
                                    while (*e && (*e < '0' || *e > '9')) e++; }
                  s_ji = s_jm ? 1 : 0;
                  if (s_ji) fprintf(stderr, "[spu-ovl] v163 WWS_JOB_INTERP mask 0x%016llX (ids 200+bit) -> interpreted\n", (unsigned long long)s_jm); }
              if (s_ji && img >= 200 && img < 264 && ((s_jm >> (img - 200)) & 1)) img = 0; }
            t_ovlc.ctx = ctx; t_ovlc.hdr[0] = h0; t_ovlc.hdr[1] = h1; t_ovlc.img = img;
        }
    }
    if (img != ctx->resident_ovl && (img || ctx->resident_ovl >= 200)) {
        static int _n = 0; if ((_n < 64 && _n++ < 64))
            fprintf(stderr, "[spu-ovl] WWS job code @0x%05X: overlay %d -> %d (pc=0x%05X)\n",
                    cb, ctx->resident_ovl, img, pc);
        ctx->resident_ovl = img;
        spu_lp_ovl_switch(img);
    }
}

/* Match a 16-byte module header against the registered content signatures.
 * Returns the overlay image id, or 0 if none. Used by the WWS job-code dispatch
 * path: the job manager streams a module into the code buffer via a DMA LIST
 * (per-element GETs the single-transfer note_get hook doesn't see as one >=512
 * chunk), so resident_ovl is set at branch-in time by matching the buffer head. */
int spu_overlay_match_sig(const uint8_t hdr[16])
{
    if (__builtin_expect(s_ovl_n_sig == 0, 0)) return 0;
    const uint32_t b = spu_ovl_sigbit(hdr);
    if (!((s_ovl_sigbits[b >> 5] >> (b & 31)) & 1u)) return 0;
    uint64_t h0, h1;
    memcpy(&h0, hdr, 8);
    memcpy(&h1, hdr + 8, 8);
    for (int i = 0; i < s_ovl_src_count; i++) {
        const spu_ovl_src* o = &s_ovl_src[i];
        if (o->has_sig) {
            uint64_t s0, s1;
            memcpy(&s0, o->sig, 8);
            memcpy(&s1, o->sig + 8, 8);
            if (h0 == s0 && h1 == s1) return o->image_id;
        }
    }
    return 0;
}

/* HLE of the taskset Policy Module's task-syscall entry (LS 0xA70). A SPURS task
 * (e.g. the cri_mpv task, image 22) reads syscallAddr from its SpursTasksetContext
 * (LS 0x27C4) and branches to it to perform a task syscall (EXIT/YIELD/WAIT/POLL).
 * The real kernel has the PM code resident at 0xA70; we don't, so we plant 0xA70 as
 * syscallAddr (in the cri dispatch) and INTERCEPT a branch to it here to HLE the
 * syscall. num = r3&0xF (0x10 bit = the "2" variant), args in r4. Adopted from the
 * JonathanDC64/ps3recomp fork (aaea4158) which uses this to run SPURS tasks clean. */
/* Write the event bits a PPU-side Set owed this wait object into guest memory,
 * at object+0x00 (events) and every object+0x30 slot (pendingRecv).
 *
 * Called from the WAIT_SIGNAL handler immediately before control returns to the
 * guest. Doing it at Set time loses a race: the guest reads object+0x30 the
 * instant it resumes, and a task that took the latched-wake path was never
 * parked for the Set to target. Here the guest demonstrably has not read yet.
 *
 * ponytail: fills all 16 slots rather than the one the guest picked -- the slot
 * index is derived from state we do not model, and a wrong slot delivers
 * nothing. Narrow it if a title ever cares which slot fired. */
static void spu_ef_deliver_owed(spu_context* ctx, uint32_t wobj)
{
    (void)ctx;
    static int s_od = -1;
    if (s_od < 0) s_od = getenv("SPURS_EF_OBJ_DELIVER") ? 1 : 0;
    if (!s_od || !wobj || !vm_base) return;
    extern uint16_t spu_ef_bits_take(uint32_t);
    uint16_t bits = spu_ef_bits_take(wobj);
    if (!bits) return;
    uint8_t* m = vm_base + wobj;
    m[0] = (uint8_t)(bits >> 8); m[1] = (uint8_t)bits;          /* +0x00 events */
    for (uint32_t s = 0; s < 16; s++) {                          /* +0x30 slots */
        m[0x30 + 2*s]     = (uint8_t)(bits >> 8);
        m[0x30 + 2*s + 1] = (uint8_t)bits;
    }
    { static int _n = 0; if ((_n < 8 && _n++ < 8))
        fprintf(stderr, "[spu] delivered owed bits=0x%04X to object 0x%08X \n",
                (unsigned)bits, wobj); }
}

void spu_spurs_taskset_syscall(spu_context* ctx)   /* non-static: also called by the pure interpreter (spu_interp.c) */
{
    uint32_t raw = ctx->gpr[3]._u32[0];
    uint32_t num = raw & 0x0F;
    /* SPU_SYSCALL_IMG=<n>: every syscall of image n, uncapped (the 24-line
     * budget is spent by FMOD's WAIT_SIGNAL loop long before a later task). */
    static int s_si = -2;
    if (s_si == -2) { const char* e = getenv("SPU_SYSCALL_IMG"); s_si = e ? atoi(e) : -1; }
    { static int _n = 0; if ((_n < 24 && _n++ < 24) || ctx->image_id == s_si)
        fprintf(stderr, "[spu] SPURS taskset syscall num=%u (raw=0x%X args=0x%08X) image=%d link/r0=0x%05X wobj@2FDC=0x%02X%02X%02X%02X\n",
                num, raw, ctx->gpr[4]._u32[0], ctx->image_id, ctx->gpr[0]._u32[0] & SPU_LS_MASK,
                ctx->ls[0x2FDC], ctx->ls[0x2FDD], ctx->ls[0x2FDE], ctx->ls[0x2FDF]); }
    /* The task-API argument is passed in LOCAL STORE at 0x2FD0, not in r4: the
     * caller does shufb(arg,...) -> stqd 0x2FD0 and only then sets r3 = number
     * (see func_00026DE0 / func_000272AC in image 22). Logging r4 shows caller
     * leftovers and hides what the task actually asked for. */
    { static int s_sa = -1; if (s_sa < 0) s_sa = getenv("YDKJ_SYSCALL_ARG") ? 1 : 0;
      if (s_sa) { static int _n = 0; if ((_n < 40 && _n++ < 40)) {
        const uint8_t* a = &ctx->ls[0x2FD0];
        fprintf(stderr, "[spu] syscall num=%u LS[0x2FD0]=%02X%02X%02X%02X %02X%02X%02X%02X"
                        " %02X%02X%02X%02X %02X%02X%02X%02X img=%d\n",
                num, a[0],a[1],a[2],a[3], a[4],a[5],a[6],a[7],
                a[8],a[9],a[10],a[11], a[12],a[13],a[14],a[15], ctx->image_id);
        fflush(stderr); } } }
    /* NOTE (YDKJ cri_mpv): the cri task's BOOTSTRAP (func_00003040) calls the
     * task-API syscall and EXPECTS IT TO RETURN, then branches to the real task
     * entry (0x3050). Halting on num=0 here kills the task at bootstrap before it
     * runs. So for image 22 we DON'T halt on num=0 -- we return so the bootstrap
     * continues to the decode entry. (A genuine end-of-task EXIT would re-enter and
     * spin; if that happens, gate a real halt after the task has done work.)
     * For non-cri images keep the fork's EXIT=halt semantics. Env YDKJ_CRI_EXIT_HALT
     * forces the old halt behaviour for comparison. */
    /* The cri bootstrap calls EXIT once and EXPECTS IT TO RETURN, then branches to
     * the real task entry -- so image 22 cannot halt on the first one. But a task
     * that has since done work and calls EXIT again means it: returning there makes
     * it re-enter and spin (observed: 6x num=0 from link 0x26E18 once the task is
     * woken). Honour the first call, halt on the rest. Each task runs on its own
     * host thread, so a thread-local count is per task. */
    static _Thread_local int s_exit_seen = 0;
    if (num == 0 && ctx->image_id == 22 && !getenv("YDKJ_CRI_EXIT_HALT")) {
        if (s_exit_seen++ == 0) { ctx->gpr[3]._u32[0] = 0; return; }   /* bootstrap */
        { static int _n = 0; if ((_n < 8 && _n++ < 8))
            fprintf(stderr, "[spu] cri task EXIT #%d -- halting (was spinning)\n",
                    s_exit_seen); }
        ctx->status = SPU_STATUS_STOPPED_BY_STOP;
        spu_halt(ctx);
        return;
    }
    if (num == 0 && (ctx->image_id != 22 || getenv("YDKJ_CRI_EXIT_HALT"))) {
        ctx->status = SPU_STATUS_STOPPED_BY_STOP;
        spu_halt(ctx);          /* longjmp out to spu_run_with_halt; post-run writes exit code */
        return;
    }
    /* WAIT_SIGNAL(2): REAL semantics (RPCS3 spursTasksetProcessSyscall) --
     * consume the task's bit in the guest taskset's `signalled` bitset, or
     * SLEEP this task's host thread until _cellSpursSendSignal /
     * cellSpursEventFlagSet delivers one (the FMOD mixer's flag-A wait path:
     * the task registers its wait slot in the flag struct with atomics, then
     * syscalls WAIT_SIGNAL; the PPU-side Set satisfies the slot and signals).
     * Returning "success" here without waiting made the task spin on empty
     * work state forever -- the LBP boot deadlock. taskset/taskId come from
     * the SpursTasksetContext this runtime planted at LS 0x2700. */
    if (num == 2) {
        uint32_t ts  = ((uint32_t)ctx->ls[0x27BC] << 24) | ((uint32_t)ctx->ls[0x27BD] << 16) |
                       ((uint32_t)ctx->ls[0x27BE] << 8)  |  (uint32_t)ctx->ls[0x27BF];
        uint32_t tid = ((uint32_t)ctx->ls[0x27D4] << 24) | ((uint32_t)ctx->ls[0x27D5] << 16) |
                       ((uint32_t)ctx->ls[0x27D6] << 8)  |  (uint32_t)ctx->ls[0x27D7];
        /* The guest names its wait OBJECT in the task-API argument at LS 0x2FD0
         * (low nibble is flags). It reads its received event bits from
         * object+0x30, so this is both who to wake and where to deliver. */
        uint32_t wobj = (((uint32_t)ctx->ls[0x2FDC] << 24) |
                         ((uint32_t)ctx->ls[0x2FDD] << 16) |
                         ((uint32_t)ctx->ls[0x2FDE] << 8)  |
                          (uint32_t)ctx->ls[0x2FDF]) & ~0xFu;
        /* SPURS_EF_SPU_REPLY=1 -- DIAGNOSTIC BISECT, NOT A FIX.
         *
         * The guest task is supposed to set its SPU->PPU flag (object+0x100)
         * when a work cycle completes; it never does, so the PPU blocks on that
         * flag forever and can never enqueue the next unit of work. That is a
         * cycle: we cannot see what the PPU would do next without breaking it.
         *
         * On RE-ENTRY to WAIT_SIGNAL for the same object the previous cycle has
         * finished, so set the flag on the task`s behalf and watch where the PPU
         * goes. This FABRICATES guest state -- the repo`s own history says faked
         * success is the most expensive kind of bug (see the unresolved-NID note
         * in ppu_hle.cpp), so it stays opt-in and must never become the default.
         * If the PPU advances, the answer is what the task must do to earn it. */
        { static int s_rp = -1;
          if (s_rp < 0) { const char* e = getenv("SPURS_EF_SPU_REPLY");
                          s_rp = e ? atoi(e) : 0; }   /* 2 = reply on EVERY entry */
          if (s_rp && wobj) {
              static uint32_t seen[8]; static int seen_n = 0;
              int again = 0;
              for (int i = 0; i < seen_n; i++) if (seen[i] == wobj) { again = 1; break; }
              if (s_rp >= 2) again = 1;   /* force: answer "would the PPU move at all?" */
              if (!again) { if (seen_n < 8) seen[seen_n++] = wobj; }
              else {
                  extern void spurs_ef_set_from_spu(uint32_t, uint16_t);
                  spurs_ef_set_from_spu(wobj + 0x100u, 1);
                  static int _n = 0;
                  if ((_n < 8 && _n++ < 8))
                      fprintf(stderr, "[spu] SPU-REPLY: set flag 0x%08X for object "
                                      "0x%08X (cycle complete)\n", wobj + 0x100u, wobj);
              }
          } }

        if (ts) {
            extern int spu_taskset_wait_signal(uint32_t, uint32_t);
            /* Park = OS-level wait on this SPU's host thread. Under the lockstep
             * gate the thread HOLDS the global run token here; parking without
             * releasing it starves every other lifted SPU (observed: FMOD task 1
             * parks in WAIT_SIGNAL holding the token -> the mixer never runs
             * again -> the PPU audio pump blocks forever on flag 0x94F600). */
            /* Publish that this task is parked so a PPU-side event-flag Set can
             * reach it even though it registered no wait slot in the flag. */
            extern void spu_taskset_parked_add(uint32_t, uint32_t, uint32_t);
            extern void spu_taskset_parked_del(uint32_t, uint32_t);
            extern int spu_taskset_consume_wake(uint32_t);
            if (spu_taskset_consume_wake(ts)) {   /* a Set beat us to the park */
                spu_ef_deliver_owed(ctx, wobj);
                ctx->gpr[3]._u32[0] = 0;
                return;
            }
            yz_lockstep_block_begin(ctx);
            { extern
#if defined(_MSC_VER)
              __declspec(thread)
#else
              __thread
#endif
              uint32_t g_spu_wait_obj_tls;
              g_spu_wait_obj_tls = wobj; }
            spu_taskset_parked_add(ts, tid, wobj);
            spu_taskset_wait_signal(ts, tid);
            spu_taskset_parked_del(ts, tid);
            yz_lockstep_block_end(ctx);
            spu_ef_deliver_owed(ctx, wobj);
        }
        ctx->gpr[3]._u32[0] = 0;
        return;
    }
    /* EXIT(0, cri bootstrap)/YIELD(1)/POLL(3)/RECV_WKL_FLAG(4):
     * report success and resume (return -> lifted caller continues at its link). */
    ctx->gpr[3]._u32[0] = 0;
}

/* ---------------------------------------------------------------------------
 * Micro-interpreter for RUNTIME-GENERATED stub code (SMC).
 *
 * The WWS jobmanager's interrupt handler GENERATES a register save/restore
 * stub above the static image (LS 0x3FEC0: a chain of stqd/lqd plus a `bi`
 * terminator, written at interrupt entry) and calls it. No lift can exist for
 * bytes that only come into being at runtime, so when the indirect dispatch
 * finds no registered function we interpret the LIVE LS bytes directly for
 * the small instruction set such stubs use, and exit back into lifted code at
 * the first branch (trampoline re-dispatch). Returns 1 if it executed to a
 * branch, 0 on an unknown opcode (caller falls through to BRANCH-TO-0). */
/* WWS job trap skip (WWS_JOB_TRAP_SKIP, default on).
 *
 * A WWS policy module calls each staged job with `bisl $0,$5` (inFamous PM
 * LS 0x3254; link 0x3258) inside a drain bracket whose return pc is that link.
 * Staged job code is not lifted -- it runs in the interpreter. When a job hits
 * one of its own assertion traps (`stop 0x0`; inFamous' BatchJobList job does
 * at LS 0xDD64, its "bad command" handler) the whole SPURS kernel quantum died
 * with it and the batch could never complete: the PPU spun on the loading
 * screen forever. Snapshot the register file at job entry; on a job trap,
 * restore it and return to the PM's link as if the job had finished. The
 * batch completes (that job's output is missing/garbage) and the game moves
 * on. Each skip is logged as [wws-job] TRAP. */
extern uint32_t g_spu_interp_last_pc;
typedef struct { spu_context* ctx; int in_job; uint32_t link; uint32_t entry; u128 gpr[128]; uint8_t pm_ls[0x3800]; } wws_job_snap;
static wws_job_snap s_wws_snap[128];   /* was 32; 75+ PM contexts in the cutscene */
static SPU_THREAD_LOCAL wws_job_snap* t_wws_snap_hit;
static wws_job_snap* wws_snap_for(spu_context* ctx, int create)
{
    wws_job_snap* c = t_wws_snap_hit;
    if (c && c->ctx == ctx) return c;
    for (int i = 0; i < 128; i++)
        if (s_wws_snap[i].ctx == ctx) { t_wws_snap_hit = &s_wws_snap[i]; return &s_wws_snap[i]; }
    if (!create) { t_wws_snap_hit = 0; return 0; }
    for (int i = 0; i < 128; i++)
        if (!s_wws_snap[i].ctx &&
            __sync_bool_compare_and_swap(&s_wws_snap[i].ctx, (spu_context*)0, ctx)) {
            t_wws_snap_hit = &s_wws_snap[i];
            return &s_wws_snap[i];
        }
    t_wws_snap_hit = 0;
    return 0;
}
static int wws_trap_skip_enabled(void)
{
    static int s = -1;
    if (s < 0) { const char* e = getenv("WWS_JOB_TRAP_SKIP"); s = (e && *e == '0') ? 0 : 1; }
    return s;
}
static void wws_job_maybe_snapshot(spu_context* ctx, uint32_t pc)
{
    if (!ctx->policy_mode || !wws_trap_skip_enabled()) return;
    /* The lifted `bisl $0,$5` sets r0 = link and dispatches BEFORE entering its
     * drain bracket, so drain_ret_pc is not the link yet: key on r0. */
    uint32_t link = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
    if (pc < 0x3700 || pc >= 0x3E000 || link < 0xA00 || link >= 0x3700) return;
    wws_job_snap* s = wws_snap_for(ctx, 1);
    if (!s) return;
    /* A fresh top-level job entry runs on the PM's stack pointer; anything
     * deeper (r1 below the snapshot's) is the job itself calling around. */
    if (s->in_job && ctx->gpr[1]._u32[0] < s->gpr[1]._u32[0]) return;
    memcpy(s->gpr, ctx->gpr, sizeof s->gpr);
    /* Also the PM's own local store (vector at LS 0, kernel context, PM code
     * and data, up to the job area): a trapping job with bad buffer pointers
     * has typically been storing through r3 = 0 into exactly that range. */
    memcpy(s->pm_ls, ctx->ls, sizeof s->pm_ls);
    s->link = link; s->entry = pc; s->in_job = 1;
    /* WWS_JOB_DUMPFILE=<n>: for the first n job entries that pass the
     * WWS_JOBDUMP_SPURS filter, write the whole LS + register file + the main
     * memory windows the inFamous batch jobs DMA from, so a job can be
     * replayed offline in the interpreter (wwsjob_<k>_ls.bin, _regs.bin,
     * _mem_41700000.bin, _mem_48C00000.bin). */
    {   static int s_df = -2; if (s_df == -2) { const char* e = getenv("WWS_JOB_DUMPFILE"); s_df = e ? atoi(e) : 0; }
        static uint32_t s_dff = 1; if (s_dff == 1) { const char* e = getenv("WWS_JOBDUMP_SPURS"); s_dff = e ? (uint32_t)strtoul(e, 0, 16) : 0; }
        const uint32_t sp_ea = ((uint32_t)ctx->ls[0x133C] << 24) | ((uint32_t)ctx->ls[0x133D] << 16) |
                               ((uint32_t)ctx->ls[0x133E] << 8) | ctx->ls[0x133F];
        if (s_df > 0 && (!s_dff || sp_ea == s_dff)) {
            static int k = 0; s_df--; k++;
            extern uint8_t* vm_base;
            char fn[96]; FILE* f;
            snprintf(fn, sizeof fn, "wwsjob_%d_ls.bin", k);   if ((f = fopen(fn, "wb"))) { fwrite(ctx->ls, 1, SPU_LS_SIZE, f); fclose(f); }
            snprintf(fn, sizeof fn, "wwsjob_%d_regs.bin", k); if ((f = fopen(fn, "wb"))) { fwrite(ctx->gpr, 1, sizeof ctx->gpr, f); fclose(f); }
            /* 64 KB windows only (Windows commits guest memory in 64 KB
             * granules; reading a whole MB could touch an uncommitted page). */
            const uint32_t win[3] = { 0x41720000u, 0x48C00000u, 0x48CF0000u };
            for (int w = 0; w < 3; w++) {
                snprintf(fn, sizeof fn, "wwsjob_%d_mem_%08X.bin", k, win[w]);
                if ((f = fopen(fn, "wb"))) { fwrite(vm_base + win[w], 1, 0x10000, f); fclose(f); }
            }
            fprintf(stderr, "[wws-jobdump] wrote wwsjob_%d_*.bin (entry 0x%05X)\n", k, pc);
        }
    }
    /* WWS_JOBDUMP=<n>: dump the job-manager state the job is about to use, at
     * the first n job entries: loadCommands (LS 0xC00), logicalToBufferNum
     * (0x11B0), bufferSetArray (0xDF0), job code base (0x1320) + args. */
    { static int s_jd = -2; if (s_jd == -2) { const char* e = getenv("WWS_JOBDUMP"); s_jd = e ? atoi(e) : 0; }
      static uint32_t s_jf = 1; if (s_jf == 1) { const char* e = getenv("WWS_JOBDUMP_SPURS"); s_jf = e ? (uint32_t)strtoul(e, 0, 16) : 0; }
      const uint32_t spurs_in_ls = ((uint32_t)ctx->ls[0x133C] << 24) | ((uint32_t)ctx->ls[0x133D] << 16) |
                                   ((uint32_t)ctx->ls[0x133E] << 8) | ctx->ls[0x133F];
      if (s_jd > 0 && (!s_jf || spurs_in_ls == s_jf)) { s_jd--;
        const uint8_t* L = ctx->ls;
        #define Q(o) L[(o)],L[(o)+1],L[(o)+2],L[(o)+3],L[(o)+4],L[(o)+5],L[(o)+6],L[(o)+7],L[(o)+8],L[(o)+9],L[(o)+10],L[(o)+11],L[(o)+12],L[(o)+13],L[(o)+14],L[(o)+15]
        #define QF "%02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X"
        fprintf(stderr, "[wws-jobdump] ctx=%p entry=0x%05X link=0x%05X r1=%05X r3=%08X.%08X r4=%08X.%08X r5=%08X r6=%08X\n",
                (void*)ctx, pc, link, ctx->gpr[1]._u32[0], ctx->gpr[3]._u32[0], ctx->gpr[3]._u32[1],
                ctx->gpr[4]._u32[0], ctx->gpr[4]._u32[1], ctx->gpr[5]._u32[0], ctx->gpr[6]._u32[0]);
        for (uint32_t o = 0xC00; o < 0xC60; o += 16) fprintf(stderr, "[wws-jobdump]  C%03X " QF "\n", o & 0xFFF, Q(o));
        for (uint32_t o = 0x11B0; o < 0x11F0; o += 16) fprintf(stderr, "[wws-jobdump] %05X " QF "\n", o, Q(o));
        for (uint32_t o = 0xDF0; o < 0xE30; o += 16) fprintf(stderr, "[wws-jobdump] %05X " QF "\n", o, Q(o));
        for (uint32_t o = 0x1290; o < 0x1350; o += 16) fprintf(stderr, "[wws-jobdump] %05X " QF "\n", o, Q(o));
        for (uint32_t o = 0x1400; o < 0x1450; o += 16) fprintf(stderr, "[wws-jobdump] %05X " QF "\n", o, Q(o));
        #undef Q
        #undef QF
        fflush(stderr); } }
}

/* WWS_SKIP_JOBS=<spursEA hex>:<wid>[,...]: return every staged job of that
 * workload straight to the PM as finished, without running it. A bring-up
 * lever for a batch whose jobs cannot run correctly yet (inFamous'
 * BatchJobList = 7CF100:2, whose job writes its output over its own command
 * stream): the batch's bookkeeping completes, the PPU's wait is satisfied, and
 * we get to see what comes next. The job's output is simply missing. */
static int wws_job_skip_match(spu_context* ctx)
{
    static int s_n = -1; static uint32_t s_ea[8], s_wid[8];
    if (s_n < 0) {
        s_n = 0;
        const char* e = getenv("WWS_SKIP_JOBS");
        while (e && *e && s_n < 8) {
            char* end; s_ea[s_n] = (uint32_t)strtoul(e, &end, 16);
            if (*end != ':') break;
            s_wid[s_n] = (uint32_t)strtoul(end + 1, &end, 0); s_n++;
            e = (*end == ',') ? end + 1 : 0;
        }
    }
    if (!s_n) return 0;
    const uint8_t* L = ctx->ls;
    uint32_t ea  = ((uint32_t)L[0x133C] << 24) | ((uint32_t)L[0x133D] << 16) | ((uint32_t)L[0x133E] << 8) | L[0x133F];
    uint32_t wid = ((uint32_t)L[0x1340] << 8) | L[0x1341];
    for (int i = 0; i < s_n; i++) if (s_ea[i] == ea && s_wid[i] == wid) return 1;
    return 0;
}

static int spu_smc_microstep(spu_context* ctx)
{
    wws_job_maybe_snapshot(ctx, ctx->pc & SPU_LS_MASK & ~3u);
    {   wws_job_snap* js = ctx->policy_mode ? wws_snap_for(ctx, 0) : 0;
        if (js && js->in_job && (ctx->pc & SPU_LS_MASK) == js->entry &&
            (ctx->gpr[0]._u32[0] & SPU_LS_MASK) == js->link && wws_job_skip_match(ctx)) {
            static int _n = 0;
            if ((_n < 16 && _n++ < 16))
                fprintf(stderr, "[wws-job] SKIP (WWS_SKIP_JOBS) job entry 0x%05X -> PM link 0x%05X\n",
                        js->entry, js->link);
            js->in_job = 0;
            ctx->pc = js->link;
            g_spu_trampoline_fn = spu_indirect_branch;
            return 1;
        }
    }
    uint32_t pc = ctx->pc & SPU_LS_MASK & ~3u;
    { static int s_dbg = -1; if (s_dbg < 0) s_dbg = getenv("SPU_SMC_DBG") ? 8 : 0;
      if (s_dbg > 0) { s_dbg--;
        fprintf(stderr, "[smc-dbg] img=%d pc=0x%05X r76=%08X r77=%08X r78=%08X r79=%08X\n[smc-dbg] LS:",
                ctx->image_id, pc, ctx->gpr[76]._u32[0], ctx->gpr[77]._u32[0], ctx->gpr[78]._u32[0], ctx->gpr[79]._u32[0]);
        for (uint32_t o = 0; o < 0x40; o += 4) { uint32_t a = (pc + o) & SPU_LS_MASK;
            fprintf(stderr, " %02X%02X%02X%02X", ctx->ls[a], ctx->ls[a+1], ctx->ls[a+2], ctx->ls[a+3]); }
        fprintf(stderr, "\n"); } }
    for (int steps = 0; steps < 4096; steps++) {
        uint32_t w = ((uint32_t)ctx->ls[pc] << 24) | ((uint32_t)ctx->ls[pc+1] << 16) |
                     ((uint32_t)ctx->ls[pc+2] << 8) | ctx->ls[pc+3];
        uint32_t op11 = w >> 21, op9 = w >> 23, op8 = w >> 24, op7 = w >> 25;
        uint32_t rt = w & 0x7F, ra = (w >> 7) & 0x7F, rb = (w >> 14) & 0x7F;
        int32_t  i10 = (int32_t)(w << 8) >> 22;               /* bits 14-23 sext */
        int32_t  i16 = (int32_t)(int16_t)((w >> 7) & 0xFFFF);
        (void)rb;

        if (op11 == 0x1A8 || op11 == 0x1A9 || op11 == 0x1AA || op11 == 0x1AB) {
            /* bi / bisl / iret / bisled (+E/D interrupt bits) */
            if (op11 == 0x1AB &&                       /* bisled: only on event */
                (ctx->event_status & ctx->event_mask) == 0) { pc += 4; continue; }
            if (w & 0x40000) ctx->int_enable = 1;
            else if (w & 0x80000) ctx->int_enable = 0;
            uint32_t tgt = (op11 == 0x1AA) ? ctx->srr0
                                           : ctx->gpr[ra]._u32[0];
            if (op11 == 0x1A9 || op11 == 0x1AB)
                ctx->gpr[rt] = spu_splat_u32(pc + 4);
            ctx->pc = tgt & SPU_LS_MASK & ~3u;
            g_spu_trampoline_fn = spu_indirect_branch;
            return 1;
        }
        if (op11 >= 0x128 && op11 <= 0x12B) {
            /* biz / binz / bihz / bihnz rt,ra (+E/D bits, taken-only) */
            uint32_t cv = ctx->gpr[rt]._u32[0];
            int taken;
            switch (op11) {
            case 0x128: taken = (cv == 0); break;                     /* biz  */
            case 0x129: taken = (cv != 0); break;                     /* binz */
            case 0x12A: taken = ((cv & 0xFFFF) == 0); break;          /* bihz */
            default:    taken = ((cv & 0xFFFF) != 0); break;          /* bihnz*/
            }
            if (!taken) { pc += 4; continue; }
            if (w & 0x40000) ctx->int_enable = 1;
            else if (w & 0x80000) ctx->int_enable = 0;
            ctx->pc = ctx->gpr[ra]._u32[0] & SPU_LS_MASK & ~3u;
            g_spu_trampoline_fn = spu_indirect_branch;
            return 1;
        }
        if (op9 == 0x064 || op9 == 0x060 || op9 == 0x066 || op9 == 0x062) {
            /* br / bra / brsl / brasl */
            uint32_t tgt = (op9 == 0x060 || op9 == 0x062)
                         ? ((uint32_t)i16 << 2)
                         : (pc + ((uint32_t)i16 << 2));
            if (op9 == 0x066 || op9 == 0x062)
                ctx->gpr[rt] = spu_splat_u32(pc + 4);
            ctx->pc = tgt & SPU_LS_MASK & ~3u;
            g_spu_trampoline_fn = spu_indirect_branch;
            return 1;
        }
        if (op9 == 0x040 || op9 == 0x042 || op9 == 0x044 || op9 == 0x046) {
            /* brz / brnz / brhz / brhnz rt,label (relative) */
            uint32_t cv = ctx->gpr[rt]._u32[0];
            int taken;
            switch (op9) {
            case 0x040: taken = (cv == 0); break;
            case 0x042: taken = (cv != 0); break;
            case 0x044: taken = ((cv & 0xFFFF) == 0); break;
            default:    taken = ((cv & 0xFFFF) != 0); break;
            }
            if (!taken) { pc += 4; continue; }
            ctx->pc = (pc + ((uint32_t)i16 << 2)) & SPU_LS_MASK & ~3u;
            g_spu_trampoline_fn = spu_indirect_branch;
            return 1;
        }
        if (op8 == 0x24) {                                    /* stqd rt,i10(ra) */
            uint32_t a = (ctx->gpr[ra]._u32[0] + ((uint32_t)i10 << 4)) & SPU_LS_MASK & ~15u;
            spu_ls_write128(ctx, a, ctx->gpr[rt]);
            pc += 4; continue;
        }
        if (op8 == 0x34) {                                    /* lqd rt,i10(ra) */
            uint32_t a = (ctx->gpr[ra]._u32[0] + ((uint32_t)i10 << 4)) & SPU_LS_MASK & ~15u;
            ctx->gpr[rt] = spu_ls_read128(ctx, a);
            pc += 4; continue;
        }
        if (op9 == 0x041 || op9 == 0x061) {                   /* stqa / lqa (abs) */
            /* LSA = I16 << 2 (ISA: I16 || 0b00). This was << 4, which sent
             * inFamous' WWS interrupt handler's `lqa $77,0xA40` (its stub
             * template) to LS 0x2900 and its register saves 4x too high. */
            uint32_t a = (((w >> 7) & 0xFFFF) << 2) & SPU_LS_MASK & ~15u;
            if (op9 == 0x041) spu_ls_write128(ctx, a, ctx->gpr[rt]);
            else              ctx->gpr[rt] = spu_ls_read128(ctx, a);
            pc += 4; continue;
        }
        if (op9 == 0x047 || op9 == 0x067) {                   /* stqr / lqr (rel) */
            uint32_t a = (pc + ((uint32_t)i16 << 2)) & SPU_LS_MASK & ~15u;
            if (op9 == 0x047) spu_ls_write128(ctx, a, ctx->gpr[rt]);
            else              ctx->gpr[rt] = spu_ls_read128(ctx, a);
            pc += 4; continue;
        }
        if (op11 == 0x144 || op11 == 0x1C4) {                 /* stqx / lqx rt,ra,rb (v132) */
            /* inFamous' WWS policy-module interrupt handler (img 1, LS 0xA2C..) builds its save/restore stubs with an
             * stqx loop; without these two the microstep handed every interrupt (twice) to the full interpreter.
             * SPU_SMC_STQX=0 -> old behaviour. */
            static int s_on = -1;
            if (s_on < 0) { const char* e = getenv("SPU_SMC_STQX"); s_on = !(e && *e == '0'); }
            if (s_on) {
                uint32_t a = (ctx->gpr[ra]._u32[0] + ctx->gpr[rb]._u32[0]) & SPU_LS_MASK & ~15u;
                if (op11 == 0x144) spu_ls_write128(ctx, a, ctx->gpr[rt]);
                else               ctx->gpr[rt] = spu_ls_read128(ctx, a);
                pc += 4; continue;
            }
        }
        if (op8 == 0x44) {                                    /* xori rt,ra,i10 */
            /* Runtime-generated job stubs toggle their own instruction words.
             * Use the signed RI10 immediate, just like statically lifted xori. */
            ctx->gpr[rt] = spu_xori(ctx->gpr[ra], i10);
            pc += 4; continue;
        }
        if (op8 == 0x1C) {                                    /* ai rt,ra,i10 */
            u128 r = ctx->gpr[ra];
            for (int k = 0; k < 4; k++) r._u32[k] += (uint32_t)i10;
            ctx->gpr[rt] = r; pc += 4; continue;
        }
        if (op11 == 0x040 || op11 == 0x0C0) {                 /* sf / a (word) */
            u128 x = ctx->gpr[ra], y = ctx->gpr[rb], r;
            for (int k = 0; k < 4; k++)
                r._u32[k] = (op11 == 0x040) ? y._u32[k] - x._u32[k]
                                            : x._u32[k] + y._u32[k];
            ctx->gpr[rt] = r; pc += 4; continue;
        }
        if (op9 == 0x081) { ctx->gpr[rt] = spu_splat_u32((uint32_t)i16); pc += 4; continue; }  /* il  */
        if (op9 == 0x082) { ctx->gpr[rt] = spu_splat_u32(((w >> 7) & 0xFFFF) << 16); pc += 4; continue; } /* ilhu */
        if (op9 == 0x0C1) { u128 r = ctx->gpr[rt];            /* iohl */
            for (int k = 0; k < 4; k++) r._u32[k] |= (w >> 7) & 0xFFFF;
            ctx->gpr[rt] = r; pc += 4; continue; }
        if (op7 == 0x21)  { ctx->gpr[rt] = spu_splat_u32((w >> 7) & 0x3FFFF); pc += 4; continue; } /* ila */
        if (op11 == 0x201 || op11 == 0x001) { pc += 4; continue; }  /* nop/lnop */
        if (op11 == 0x002 || op11 == 0x003) { pc += 4; continue; }  /* sync/dsync */
        /* Branch hints, all no-ops for execution: hbr is the 11-bit-opcode RR
         * form (0x1AC), hbra and hbrr are the 7-bit-opcode RI18 form (0x08,
         * 0x09) -- the same op7 group as ila (0x21) above, NOT op9. Testing
         * op9 here never matched either (hbrr 0x12033296 has op9 0x24), so a
         * runtime-generated stub carrying a branch hint decoded to UNKNOWN,
         * the microstep bailed, and the SPU fell into branch-to-0. */
        /* sagemono reached the same fix independently in #166, from a different
         * witness (hbrr 0x1200048C rather than 0x12033296). Same line, same
         * diagnosis, arrived at separately -- which is about as good as
         * corroboration gets for a decode bug. */
        if (op11 == 0x1AC || op7 == 0x08 || op7 == 0x09) { pc += 4; continue; } /* hbr/hbra/hbrr */

        /* Hand off to the real interpreter rather than giving up.
         *
         * This microstepper knows a dozen opcodes -- enough for the
         * runtime-generated stubs it was written for -- and spu_interp.c is a
         * full, selftested SPU interpreter that was already sitting here
         * unused on this path. Bailing on the first ordinary instruction is
         * strictly worse than running it.
         *
         * It matters for overlay code: a SPURS job policy module DMAs its job
         * bodies into local store and branches to them, so there is no lifted
         * body to find and the fallback IS the execution path. Guitar Hero
         * III`s job kernel dies here on an `ilh` at LS 0x6638 -- a perfectly
         * ordinary instruction the interpreter handles -- and with it the
         * decompression job it was running never completes. */
        { static int _n = 0;
          if ((_n < 8 && _n++ < 8))
              fprintf(stderr, "[spu-smc] microstep img=%d pc=0x%05X word 0x%08X not in the"
                      " microstep set -- handing to the interpreter (steps=%d)\n",
                      ctx->image_id, pc, w, steps); }
        /* v132 SPU_FRAG_DUMP=<dir>: code the interpreter is about to run (no lifted body: inFamous w2 BatchJobList
         * plugin blobs DMA'd into job data buffers, ~75-80% of w2's lane time, and the main thread's per-frame hidden
         * job wait is on w2). Dumps the whole LS + registers once per distinct (image, pc, FNV-64 of 2 KB at pc), and
         * counts hits per fragment ([frag] summary every ~10 s) so the hot ones can be lifted offline behind a content
         * hash check. Diagnostic only; off when unset. */
        { static int s_fd = -1; static char s_dir[260];
          if (s_fd < 0) { const char* e = getenv("SPU_FRAG_DUMP"); s_fd = (e && *e) ? 1 : 0; if (s_fd) snprintf(s_dir, sizeof s_dir, "%s", e); }
          if (s_fd) {
              enum { FR_MAX = 512 };
              static volatile long s_lk; static int s_n; static unsigned long long s_last;
              static struct { int img; uint32_t pc; uint64_t h; volatile long hits; } s_seen[FR_MAX];
              uint64_t h = 1469598103934665603ull; uint32_t n = (SPU_LS_SIZE - pc) < 0x800u ? (SPU_LS_SIZE - pc) : 0x800u;
              for (uint32_t i = 0; i < n; i++) h = (h ^ ctx->ls[pc + i]) * 1099511628211ull;
              while (InterlockedExchange(&s_lk, 1)) YieldProcessor();
              int k = -1;
              for (int i = 0; i < s_n; i++) if (s_seen[i].pc == pc && s_seen[i].h == h && s_seen[i].img == ctx->image_id) { k = i; break; }
              if (k < 0 && s_n < FR_MAX) {
                  k = s_n++; s_seen[k].img = ctx->image_id; s_seen[k].pc = pc; s_seen[k].h = h; s_seen[k].hits = 0;
                  char fn[400]; snprintf(fn, sizeof fn, "%s/frag_i%d_%05X_%016llX.bin", s_dir, ctx->image_id, pc, (unsigned long long)h);
                  FILE* f = fopen(fn, "wb");
                  if (f) { fwrite(ctx->ls, 1, SPU_LS_SIZE, f); fwrite(ctx->gpr, 1, sizeof ctx->gpr, f); fclose(f); }
                  fprintf(stderr, "[frag] new #%d img=%d ovl=%d pc=0x%05X lr=0x%05X r3=%08X hash=%016llX%s\n", k, ctx->image_id,
                          ctx->resident_ovl, pc, ctx->gpr[0]._u32[0] & SPU_LS_MASK, ctx->gpr[3]._u32[0], (unsigned long long)h,
                          f ? "" : " (dump FAILED: does the folder exist?)");
              }
              if (k >= 0) s_seen[k].hits++;
              unsigned long long now = GetTickCount64();
              if (!s_last) s_last = now;
              if (now - s_last >= 10000) { s_last = now;
                  char b[1200]; int q = snprintf(b, sizeof b, "[frag] 10s: %d fragments; hits:", s_n);
                  for (int i = 0; i < s_n && q < (int)sizeof b - 40; i++) if (s_seen[i].hits) q += snprintf(b + q, sizeof b - q, " #%d=%ld", i, s_seen[i].hits);
                  fprintf(stderr, "%s\n", b);
                  for (int i = 0; i < s_n; i++) s_seen[i].hits = 0; }
              InterlockedExchange(&s_lk, 0);
          } }
        ctx->pc = pc;
        /* Stop at the drain's return point too: it sits mid-function, so it is
         * no lifted entry, and a job's return would otherwise run on through
         * the caller's code (GH3's song-freeze; see drain_ret_pc). */
        {
            uint32_t rj = spu_interp_run_until(ctx, pc, ctx->drain_ret_pc);
            /* The interpreter stops AT a lifted entry (or the drain return pc)
             * and hands back that pc -- but it never queued the transfer. With
             * no trampoline pending the run loop simply ended there, status
             * still RUNNING: inFamous' WWS job-manager interrupt handler
             * (vector 0xA2C, unlifted prologue -> brnz into lifted 0xA60) died
             * on every stall-and-notify, so the Load->Run advance never ran
             * and the loading screen froze forever. Queue the rejoin; a drain
             * bracket sees pc == its return pc and returns as before.
             * SPU_SMC_REJOIN=0 restores the old behaviour. */
            static int s_rj = -1;
            if (s_rj < 0) { const char* e = getenv("SPU_SMC_REJOIN"); s_rj = (e && *e == '0') ? 0 : 1; }
            if (s_rj && rj && ctx->status == SPU_STATUS_RUNNING && !g_spu_trampoline_fn) {
                ctx->pc = rj & SPU_LS_MASK;
                g_spu_trampoline_fn = spu_indirect_branch;
            }
            {   wws_job_snap* js = ctx->policy_mode ? wws_snap_for(ctx, 0) : 0;
                if (js && js->in_job) {
                    if (rj && (rj & SPU_LS_MASK) == js->link && ctx->status == SPU_STATUS_RUNNING)
                        js->in_job = 0;                    /* job returned normally */
                    else if (!rj && ctx->stop_code == 0 &&
                             (ctx->status & (SPU_STATUS_STOPPED_BY_STOP | SPU_STATUS_STOPPED_BY_HALT))) {
                        static int _n = 0;
                        if ((_n < 32 && _n++ < 32))
                            fprintf(stderr, "[wws-job] TRAP img=%d job entry 0x%05X stopped (stop 0x0) at 0x%05X lr=0x%05X"
                                    " -- skipping the job, back to PM link 0x%05X\n", ctx->image_id, js->entry,
                                    g_spu_interp_last_pc & SPU_LS_MASK, ctx->gpr[0]._u32[0] & SPU_LS_MASK, js->link);
                        memcpy(ctx->gpr, js->gpr, sizeof js->gpr);
                        memcpy(ctx->ls, js->pm_ls, sizeof js->pm_ls);
                        js->in_job = 0;
                        ctx->status = SPU_STATUS_RUNNING;
                        ctx->pc = js->link;
                        g_spu_trampoline_fn = spu_indirect_branch;
                        return 1;
                    }
                }
            }
            return rj ? 1 : 0;
        }
    }
    { static int _n = 0; if ((_n < 4 && _n++ < 4))
        fprintf(stderr, "[spu-smc] microstep img=%d runaway (4096 steps from 0x%05X)\n",
                ctx->image_id, ctx->pc & SPU_LS_MASK); }
    return 0;
}

void spu_wws_jobapi_trace(spu_context* ctx)
{
    /* WWS_JOBAPI=<n>: log the first n calls a staged WWS job makes into the
     * PM's JobApi table (LS 0x1360: 0x1700 0x2F30 0x1770 0x17C8 0x17D0 0x17F0
     * 0x1AE8 0x1B08 0x1A88) with args r3-r6, and each call's return r3/r4. */
    { static int s_ja = -2; if (s_ja == -2) { const char* e = getenv("WWS_JOBAPI"); s_ja = e ? atoi(e) : 0; }
      static SPU_TLS uint32_t ja_ret = 0, ja_fn = 0;
      static uint32_t s_jaf = 1; if (s_jaf == 1) { const char* e = getenv("WWS_JOBDUMP_SPURS"); s_jaf = e ? (uint32_t)strtoul(e, 0, 16) : 0; }
      if (s_ja > 0 && ctx->policy_mode &&
          (!s_jaf || (((uint32_t)ctx->ls[0x133C] << 24) | ((uint32_t)ctx->ls[0x133D] << 16) |
                      ((uint32_t)ctx->ls[0x133E] << 8) | ctx->ls[0x133F]) == s_jaf)) {
          uint32_t p = ctx->pc & SPU_LS_MASK;
          if (ja_ret && p == ja_ret) {
              fprintf(stderr, "[jobapi]   <- 0x%04X returns r3=%08X.%08X.%08X.%08X r4=%08X.%08X\n", ja_fn,
                      ctx->gpr[3]._u32[0], ctx->gpr[3]._u32[1], ctx->gpr[3]._u32[2], ctx->gpr[3]._u32[3],
                      ctx->gpr[4]._u32[0], ctx->gpr[4]._u32[1]);
              ja_ret = 0;
          }
          if ((p == 0x1700 || p == 0x2F30 || p == 0x1770 || p == 0x17C8 || p == 0x17D0 || p == 0x17F0 ||
               p == 0x1AE8 || p == 0x1B08 || p == 0x1A88) &&
              (ctx->gpr[0]._u32[0] & SPU_LS_MASK) >= 0x3700) {
              s_ja--;
              fprintf(stderr, "[jobapi] -> 0x%04X from 0x%05X r3=%08X.%08X.%08X.%08X r4=%08X.%08X r5=%08X r6=%08X\n", p,
                      ctx->gpr[0]._u32[0] & SPU_LS_MASK,
                      ctx->gpr[3]._u32[0], ctx->gpr[3]._u32[1], ctx->gpr[3]._u32[2], ctx->gpr[3]._u32[3],
                      ctx->gpr[4]._u32[0], ctx->gpr[4]._u32[1], ctx->gpr[5]._u32[0], ctx->gpr[6]._u32[0]);
              ja_ret = ctx->gpr[0]._u32[0] & SPU_LS_MASK; ja_fn = p;
          }
      } }
}

/* v156 SPU_IB_FAST (default 1; 0 = old): lean dispatch for the common indirect branch -- a target with a lifted
 * function in the context's image / resident overlay and nothing special about the branch. The w2 profile
 * (play148b) had ~12% of BatchJobList lane time in this resolver (spu_indirect_branch 3.2, spu_lookup 4.1,
 * refresh_ovl 2.8, check_stack_reset 1.1, jobapi_trace 1.0, irq restore): ~20 lazily initialised env probes, two
 * cross-TU calls, two registry lookups per branch. The fast path takes ONLY the branches where the full resolver
 * would do exactly this: irq restore not armed, not one of the special PCs (kernel exit/select 0x9C0/0x9D0,
 * taskset syscall 0xA70, 0xA00, 0x4A40, job return 0x3FF00, LS 0), not the resolver-only image, no taskset
 * task registry and no resident task / resident code span, no diagnostic env. Then the same refresh_ovl, the
 * same lookup order (resident overlay, then image), the same stack-reset check and the same musttail. The
 * (pc, image, overlay) -> fn result is memoised per thread, validated by the registry generation (append-only
 * registry, any registration invalidates) and the regcache mode. A miss (no lifted fn: plugins, interpreter,
 * stop, job-module signature match ...) runs the full resolver from the top, unchanged. */
#include "spu_ibf.h"   /* v177: g_spu_ibf */
SPU_CH_ALIGN64 static int s_ib_fast = -1;
#define SPU_IB_N 2048
static SPU_THREAD_LOCAL struct { uint32_t pc; int img, ovl, rc; uint32_t gen; spu_fn fn; } t_ib[SPU_IB_N];
/* Wave 19a + Wave 34: 1024-entry per-thread WWS plugin dispatch cache inside spu_indirect_branch!
 * Validated directly by 32 bytes at pc + 32 bytes at frag_delta via inline AVX2/SSE2 (zero CRT
 * memcmp overhead, zero false invalidations from data DMAs!). */
#define SPU_IB_PLUG_N 1024
static inline int spu_eq32_fast(const void* a, const void* b)
{
#if defined(__AVX2__)
    __m256i x = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)a),
                                 _mm256_loadu_si256((const __m256i*)b));
    return _mm256_testz_si256(x, x);
#elif defined(__SSE4_1__)
    __m128i x0 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)a),
                               _mm_loadu_si128((const __m128i*)b));
    __m128i x1 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)a + 1),
                               _mm_loadu_si128((const __m128i*)b + 1));
    __m128i x = _mm_or_si128(x0, x1);
    return _mm_testz_si128(x, x);
#elif defined(__SSE2__)
    const __m128i* pa = (const __m128i*)a;
    const __m128i* pb = (const __m128i*)b;
    __m128i x0 = _mm_xor_si128(_mm_loadu_si128(pa), _mm_loadu_si128(pb));
    __m128i x1 = _mm_xor_si128(_mm_loadu_si128(pa + 1), _mm_loadu_si128(pb + 1));
    return _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_or_si128(x0, x1), _mm_setzero_si128())) == 0xFFFF;
#else
    return memcmp(a, b, 32) == 0;
#endif
}
static SPU_THREAD_LOCAL struct {
    uint32_t pc;
    uint32_t gen;
    uint32_t frag_delta;
    int abx;
    spu_fn fn;
    uint8_t b32[32];
    uint8_t h32[32];
} t_ib_plug[SPU_IB_PLUG_N];
static __attribute__((noinline)) int spu_ib_fast_init(void)   /* v183: keep its getenv code out of the hot entry */
{
    const char* e = getenv("SPU_IB_FAST");
    int on = (e && *e == '0') ? 0 : 1;
    /* diagnostics that observe the fn-found path of the full resolver */
    static const char* const diag[] = { "SPU_IBCOV", "SPU_POLLTRACE", "SPU_JOBTRACE", "WWS_JOBAPI", "SPU_JOBEXEC",
                                        "LBP_HLE_JOBDONE", "YDKJ_POLTRACE", "SPU_IRQTRACE", "SPURS_PM_TRACE" };
    const char* why = 0;
    for (unsigned i = 0; on && i < sizeof diag / sizeof diag[0]; i++) { const char* v = getenv(diag[i]); if (v && *v) { on = 0; why = diag[i]; } }
    fprintf(stderr, "[spu] v156 lean indirect-branch dispatch: %s%s%s (SPU_IB_FAST=0 off)\n", on ? "ON" : "off",
            why ? " -- diagnostic env set: " : "", why ? why : "");
    spu_ch_store_int(&s_ib_fast, on);
    { const char* f = getenv("SPU_IBF");   /* v177 in-module computed-branch dispatch (spu_ibf.h / tools/spu_ibfast.py) */
      g_spu_ibf = (on && !(f && *f == '0')) ? 1 : 0;
      fprintf(stderr, "[spu] v177 in-module computed-branch dispatch: %s (SPU_IBF=0 off)\n", g_spu_ibf ? "ON" : "off"); }
    return on;
}

/* v176 SPU_IBSTAT=1 (diagnostic): per-thread histogram of indirect-branch targets (image, resident overlay, pc),
 * top 16 printed every 4M branches per thread -> which dispatches feed the w2 lane's resolver cost. */
#define SPU_IBS_N 2048
static SPU_THREAD_LOCAL struct { uint32_t key; uint64_t n; } t_ibs[SPU_IBS_N];
static SPU_THREAD_LOCAL uint64_t t_ibs_tot;
static void spu_ibstat_note(spu_context* ctx)
{
    const uint32_t pc = ctx->pc & SPU_LS_MASK;
    const uint32_t key = ((uint32_t)(ctx->image_id & 0x3F) << 26) | ((uint32_t)(ctx->resident_ovl & 0xFF) << 18) | pc;
    uint32_t h = (key * 0x9E3779B1u) >> 21;
    for (int i = 0; i < 64; i++, h = (h + 1) & (SPU_IBS_N - 1)) {
        if (t_ibs[h].n == 0) { t_ibs[h].key = key; t_ibs[h].n = 1; break; }
        if (t_ibs[h].key == key) { t_ibs[h].n++; break; }
    }
    if ((++t_ibs_tot & ((1u << 22) - 1)) == 0) {
        int top[16]; for (int k = 0; k < 16; k++) top[k] = -1;
        for (int i = 0; i < SPU_IBS_N; i++) {
            if (!t_ibs[i].n) continue;
            int k = 15; if (top[k] >= 0 && t_ibs[top[k]].n >= t_ibs[i].n) continue;
            top[k] = i;
            while (k > 0 && (top[k-1] < 0 || t_ibs[top[k-1]].n < t_ibs[top[k]].n)) { int t = top[k]; top[k] = top[k-1]; top[k-1] = t; k--; }
        }
        char line[1600]; int o = 0;
        for (int k = 0; k < 16 && top[k] >= 0; k++)
            o += snprintf(line + o, sizeof line - o, " %u/%u/%05X:%.1f%%", t_ibs[top[k]].key >> 26, (t_ibs[top[k]].key >> 18) & 0xFF,
                          t_ibs[top[k]].key & 0x3FFFF, 100.0 * (double)t_ibs[top[k]].n / (double)t_ibs_tot);
        fprintf(stderr, "[IBSTAT] tid %lu: %llu indirect branches; top img/ovl/pc:%s\n",
                (unsigned long)GetCurrentThreadId(), (unsigned long long)t_ibs_tot, line);
    }
}
/* v183 (FPS): the lean resolver path used to pay the whole function's frame (6 pushes + a 0x248-byte stack frame
 * for the cold diagnostic paths' buffers) on every indirect branch (perf184 w2: spu_indirect_branch 5.5 %). The
 * entry now holds only the lean path; everything else is spu_ib_resolve_full, reached by a tail call with
 * the context unchanged -- same code, same order. -DSPU_IB_ONE_FN = old single function. */
#if !defined(SPU_IB_ONE_FN)
static __attribute__((noinline)) void spu_ib_resolve_full(spu_context* ctx);
#endif
/* v184 (FPS): the lean resolver as a function that RETURNS the target instead of jumping to it, for the drain
 * loop's resume path (spu_drain.c): it used to run refresh_ovl + spu_lookup itself only to learn that a lifted
 * function exists, then queue spu_indirect_branch, which ran both again (perf186 w2: refresh_ovl 2.3 % + lookup
 * 3.5 % left after v183, mostly this path). Same conditions and cache as the lean path in spu_indirect_branch;
 * NULL = not resolvable here (the caller then does exactly what it did before). Masks ctx->pc like the resolver. */
static SPU_THREAD_LOCAL spu_context* t_ib_miss_ctx;
static SPU_THREAD_LOCAL uint32_t t_ib_miss_pc;
static inline spu_fn spu_ib_lean_miss(spu_context* ctx)
{
    t_ib_miss_ctx = ctx;
    t_ib_miss_pc = ctx->pc;
    return NULL;
}
static inline __attribute__((always_inline)) int spu_is_special_pc(uint32_t pc)
{
    /* 0x4A40 (WWS job entry) is only special for the LBP_HLE_JOBDONE / SPU_JOBEXEC
     * diagnostics, which disable the lean path in spu_ib_fast_init; when the lean
     * path is active it can dispatch 0x4A40 like any other lifted target. */
    return __builtin_expect(
        ((pc & 0xFu) == 0u) && (pc < 0xA80u || pc == SPU_JOB_RETURN_LS), 0);
}
static inline int spu_pm_trace_on(void)
{
    static int s_t = -1;
    int t = spu_ch_load_int(&s_t);
    if (__builtin_expect(t < 0, 0)) {
        t = getenv("SPURS_PM_TRACE") ? 1 : 0;
        spu_ch_store_int(&s_t, t);
    }
    return t;
}
static inline __attribute__((always_inline)) uint32_t spu_ib_slot(uint32_t pc, int img, int ovl)
{
    uint32_t h = ((pc >> 2) * 0x9E3779B1u) ^ ((uint32_t)img * 0x85EBCA6Bu) ^
                 ((uint32_t)ovl * 0xC2B2AE35u);
    return (h ^ (h >> 11)) & (SPU_IB_N - 1);
}
spu_fn spu_ib_lean_resolve(spu_context* ctx)
{
    ctx->pc &= SPU_LS_MASK;
    int ibf = spu_ch_load_int(&s_ib_fast);
    if (__builtin_expect(ibf < 0, 0)) ibf = spu_ib_fast_init();
    if (__builtin_expect(ibf <= 0, 0)) return NULL;
    const uint32_t pc = ctx->pc;
    if (__builtin_expect(
            ctx->irq_saved || spu_is_special_pc(pc) ||
            ctx->image_id == SPU_RESOLVER_ONLY_IMAGE_ID || ctx->resident_task ||
            (s_task_elf_count | s_task_entry_count) ||
            (ctx->resident_code[0].image_id | ctx->resident_code[1].image_id |
             ctx->resident_code[2].image_id | ctx->resident_code[3].image_id), 0))
        return spu_ib_lean_miss(ctx);
    spu_wws_job_refresh_ovl_fast(ctx, pc);
    const int img = ctx->image_id, ovl = ctx->resident_ovl;
    const int rc = (spu_ch_load_long_acq(&s_rc_state) == 2 && s_rc_mode == 1) ? 1 : spu_rc_active();
    const uint32_t gen = spu_ch_load_u32(&g_spu_fn_reg_gen);
    const uint32_t k = spu_ib_slot(pc, img, ovl);
    if (t_ib[k].pc == pc && t_ib[k].gen == gen && t_ib[k].img == img &&
        t_ib[k].ovl == ovl && t_ib[k].rc == rc)
        return t_ib[k].fn;
    {
        const int abx = g_abx;
        if (__builtin_expect((abx & 0x10) != 0 && pc + 32u <= SPU_LS_SIZE, 1)) {
            const uint32_t kp = ((pc >> 2) ^ (pc >> 10)) & (SPU_IB_PLUG_N - 1);
            if (t_ib_plug[kp].pc == pc && t_ib_plug[kp].fn &&
                t_ib_plug[kp].gen == gen && t_ib_plug[kp].abx == abx &&
                spu_eq32_fast(ctx->ls + pc, t_ib_plug[kp].b32) &&
                (t_ib_plug[kp].frag_delta == 0u ||
                 spu_eq32_fast(ctx->ls + t_ib_plug[kp].frag_delta, t_ib_plug[kp].h32))) {
                extern SPU_THREAD_LOCAL uint32_t g_spu_frag_delta;
                g_spu_frag_delta = t_ib_plug[kp].frag_delta;
                return t_ib_plug[kp].fn;
            }
        }
    }
    spu_fn fn = ovl ? spu_lookup(pc, ovl) : NULL;
    if (!fn) fn = spu_lookup(pc, img);
    if (fn) { t_ib[k].pc = pc; t_ib[k].img = img; t_ib[k].ovl = ovl; t_ib[k].gen = gen; t_ib[k].rc = rc; t_ib[k].fn = fn; }
    else { t_ib_miss_ctx = ctx; t_ib_miss_pc = pc; }
    return fn;
}
void spu_indirect_branch(spu_context* ctx)
{
    { static int s_ibs = -1;   /* v176 SPU_IBSTAT */
      int ibs = spu_ch_load_int(&s_ibs);
      if (__builtin_expect(ibs != 0, 0)) {
          if (ibs < 0) { ibs = getenv("SPU_IBSTAT") ? 1 : 0; spu_ch_store_int(&s_ibs, ibs); }
          if (ibs) spu_ibstat_note(ctx);
      } }
    /* Real SPU bi/bisl mask the target to the 256 KB local store; the high bits
     * of a computed pointer (e.g. a packed handle like 0x7a028803) are ignored.
     * Without this, any indirect branch through such a value fails the lookup
     * and falls into branch-to-0. All lifted funcs live below SPU_LS_SIZE, so
     * masking is a no-op for already-valid targets. */
    ctx->pc &= SPU_LS_MASK;
    const int lean_miss = (t_ib_miss_ctx == ctx && t_ib_miss_pc == ctx->pc);
    if (__builtin_expect(t_ib_miss_ctx != NULL, 0)) t_ib_miss_ctx = NULL;
    /* Wave 53B: SPURS policy module service addresses (selectWorkload / exitToKernel)
     * are 16-aligned special PCs (< 0xA80) that used to fall out of the lean path into
     * spu_ib_resolve_full on every poll/exit. Handle the hot policy cases inline; the
     * diagnostic/trace modes (SPURS_PM_TRACE, !spu_fast_runtime) still take the full
     * resolver so their output is unchanged. */
    if (__builtin_expect(ctx->policy_mode && !ctx->irq_saved &&
                         (ctx->pc == SPURS_PM_SELECT_WORKLOAD_LS ||
                          ctx->pc == SPURS_PM_EXIT_TO_KERNEL_LS), 0) &&
        __builtin_expect(spu_fast_runtime() && !spu_pm_trace_on(), 1)) {
        if (ctx->pc == SPURS_PM_SELECT_WORKLOAD_LS) {
            extern SPU_PM_TLS volatile unsigned g_spurs_pm_polls;
            unsigned n = ++g_spurs_pm_polls;
            if (__builtin_expect(n == 1u, 0)) {
                extern SPU_PM_TLS void (*g_spurs_pm_poll_hook)(void);
                void (*h)(void) = g_spurs_pm_poll_hook;
                if (h) { g_spurs_pm_poll_hook = 0; h(); }
            }
            ctx->gpr[3] = spu_make_preferred_u32(0);
            ctx->pc = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
            return;
        }
        if (ctx->pc == SPURS_PM_EXIT_TO_KERNEL_LS) {
            extern SPU_PM_TLS volatile unsigned g_spurs_pm_exited;
            g_spurs_pm_exited = 1;
            ctx->status = SPU_STATUS_STOPPED_BY_STOP;
            spu_halt(ctx);
            return;
        }
    }
    /* v156 lean path (see spu_ib_fast_init). If the caller already ran
     * spu_ib_lean_resolve and it missed for this same target, don't repeat the
     * same pre-pass/cache lookups -- go straight to the full resolver. */
    int ibf = spu_ch_load_int(&s_ib_fast);
    if (__builtin_expect(ibf < 0, 0)) ibf = spu_ib_fast_init();
    /* Wave 57C: SPU_JOB_RETURN_LS is every SPURS job's final `bi $r0`. When the
     * lean resolver is active (diagnostic envs off) and no IRQ restore is
     * pending, the full resolver would run its taskset/overlay/lookup prelude
     * only to halt at the job-return check; take the same terminal path now. */
    if (__builtin_expect(ibf > 0 && ctx->pc == SPU_JOB_RETURN_LS &&
                         !ctx->policy_mode && !ctx->irq_saved, 0)) {
        if ((s_spu_jobret_log_n < 4 && s_spu_jobret_log_n++ < 4))
            fprintf(stderr, "[spurs-job] img=%d returned to the job manager \n",
                    ctx->image_id);
        spu_halt(ctx);
        return;
    }
    if (!lean_miss && __builtin_expect(ibf > 0, 1)) {
        const uint32_t pc = ctx->pc;
        if (__builtin_expect(
                !ctx->irq_saved && !spu_is_special_pc(pc) &&
                ctx->image_id != SPU_RESOLVER_ONLY_IMAGE_ID && !ctx->resident_task &&
                !(s_task_elf_count | s_task_entry_count) &&
                !(ctx->resident_code[0].image_id | ctx->resident_code[1].image_id |
                  ctx->resident_code[2].image_id | ctx->resident_code[3].image_id), 1)) {
            spu_wws_job_refresh_ovl_fast(ctx, pc);   /* v183 (same image/pc gate inside) */
            const int img = ctx->image_id, ovl = ctx->resident_ovl;
            const int rc = (spu_ch_load_long_acq(&s_rc_state) == 2 && s_rc_mode == 1) ? 1 : spu_rc_active();   /* v183: inline common case */
            const uint32_t gen = spu_ch_load_u32(&g_spu_fn_reg_gen);
            const uint32_t k = spu_ib_slot(pc, img, ovl);
            spu_fn fn;
            if (t_ib[k].pc == pc && t_ib[k].gen == gen && t_ib[k].img == img &&
                t_ib[k].ovl == ovl && t_ib[k].rc == rc) {
                fn = t_ib[k].fn;
            } else {
                /* Wave 19a: check 256-entry per-thread WWS plugin cache BEFORE double spu_lookup / spu_ib_resolve_full! */
                const int abx = g_abx;
                if (__builtin_expect((abx & 0x10) != 0 && pc + 32u <= SPU_LS_SIZE, 1)) {
                    const uint32_t kp = ((pc >> 2) ^ (pc >> 10)) & (SPU_IB_PLUG_N - 1);
                    if (t_ib_plug[kp].fn && t_ib_plug[kp].pc == pc &&
                        t_ib_plug[kp].gen == gen && t_ib_plug[kp].abx == abx &&
                        spu_eq32_fast(ctx->ls + pc, t_ib_plug[kp].b32) &&
                        (t_ib_plug[kp].frag_delta == 0u ||
                         spu_eq32_fast(ctx->ls + t_ib_plug[kp].frag_delta, t_ib_plug[kp].h32))) {
                        extern SPU_THREAD_LOCAL uint32_t g_spu_frag_delta;
                        g_spu_frag_delta = t_ib_plug[kp].frag_delta;
                        fn = t_ib_plug[kp].fn;
                        if (s_stack_reset_count && ctx->host_depth && !ctx->policy_mode)
                            spu_check_stack_reset(ctx, fn);
#if defined(__clang__)
                        __attribute__((musttail)) return fn(ctx);
#else
                        fn(ctx);
                        return;
#endif
                    }
                }
                fn = ovl ? spu_lookup(pc, ovl) : NULL;
                if (!fn) fn = spu_lookup(pc, img);
                if (fn) { t_ib[k].pc = pc; t_ib[k].img = img; t_ib[k].ovl = ovl; t_ib[k].gen = gen; t_ib[k].rc = rc; t_ib[k].fn = fn; }
            }
            if (fn) {
                if (s_stack_reset_count && ctx->host_depth && !ctx->policy_mode)
                    spu_check_stack_reset(ctx, fn);
#if defined(__clang__)
                __attribute__((musttail)) return fn(ctx);
#else
                fn(ctx);
                return;
#endif
            }
        }
    }
#if !defined(SPU_IB_ONE_FN)
#  if defined(__clang__)
    __attribute__((musttail)) return spu_ib_resolve_full(ctx);
#  else
    spu_ib_resolve_full(ctx);
    return;
#  endif
}
static __attribute__((noinline)) void spu_ib_resolve_full(spu_context* ctx)
{
#endif
    /* Interrupt-return register restore (see spu_drain.c spu_irq_regs_save):
     * the WWS handler's save/restore shim lives at unlifted top-of-LS, so we
     * enforce the preserve-all-registers hardware contract here -- the first
     * interrupts-enabled dispatch at the saved srr0 is the irete. */
    if (__builtin_expect(ctx->irq_saved, 0)) {
        extern int spu_irq_regs_maybe_restore(spu_context*);
        if (spu_irq_regs_maybe_restore(ctx)) {
            static int s_it = -1; if (s_it < 0) s_it = getenv("SPU_IRQTRACE") ? 1 : 0;
            static int _r = 0;
            if (s_it && (_r < 200 && _r++ < 200))
                fprintf(stderr, "[irq] IRET restore at srr0=0x%05X\n", ctx->pc & SPU_LS_MASK);
        }
    }
    /* SPURS kernel services (policy-module runs only): the HLE kernel plants
     * these two reserved addresses as exitToKernelAddr / selectWorkloadAddr in
     * the SpursKernelContext (spurs_policy.c). */
    if (ctx->policy_mode) {
        extern SPU_PM_TLS volatile unsigned g_spurs_pm_polls, g_spurs_pm_exited;
        if (ctx->pc == SPURS_PM_EXIT_TO_KERNEL_LS) {
            /* Module exit: the workload returned to the kernel (drained/yield).
             * Print gated: fires once per policy run = thousands/sec. */
            g_spurs_pm_exited = 1;
            { static int s_t = -1; if (s_t < 0) s_t = getenv("SPURS_PM_TRACE") ? 1 : 0;
              if (s_t) { static unsigned long _n = 0; unsigned long n = ++_n;
                if (n <= 64 || (n & 0xFFF) == 0)
                    fprintf(stderr, "[spurs-pm] exit-to-kernel#%lu (r3=0x%08X polls=%u)\n",
                            n, ctx->gpr[3]._u32[0], g_spurs_pm_polls); } }
            ctx->status = SPU_STATUS_STOPPED_BY_STOP;
            spu_halt(ctx);
            return;
        }
        if (ctx->pc == SPURS_PM_SELECT_WORKLOAD_LS) {
            /* cellSpursModulePoll: report "no contention — keep running".
             * (One virtual SPU per workload here, so nothing ever preempts.) */
            unsigned n = ++g_spurs_pm_polls;
            if (n == 1) {   /* v31 SPURS_PAR_KICK: wake the other lanes now */
                extern SPU_PM_TLS void (*g_spurs_pm_poll_hook)(void);
                void (*h)(void) = g_spurs_pm_poll_hook;
                if (h) { g_spurs_pm_poll_hook = 0; h(); }
            }
            /* g_spurs_pm_polls is reset per PM run, so `n <= 4` logged EVERY poll
             * (2026-10-04). Gate on a run-global count instead. */
            static unsigned long s_pall = 0; unsigned long na = ++s_pall;
            if (!spu_fast_runtime() && (na <= 16 || (na % 65536) == 0))
                fprintf(stderr, "[spurs-pm] poll #%u (r3=0x%08X) -> continue\n",
                        n, ctx->gpr[3]._u32[0]);
            ctx->gpr[3] = spu_make_preferred_u32(0);
            ctx->pc = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
            return;
        }
    }
    /* Synthetic HLE tasks have no resident taskset policy at 0xA70. Real
     * tasksets use the SAME syscall address, so the API table alone is not
     * evidence that this is an HLE context. LLE tasks must enter Sony's policy
     * to yield/select workloads instead of parking an entire SPU host thread.
     * Image 22 is the legacy standalone HLE CRI task runner. */
    if (ctx->pc == SPURS_TASKSET_PM_SYSCALL_LS) {
        uint32_t sc = ((uint32_t)ctx->ls[0x27C4] << 24) | ((uint32_t)ctx->ls[0x27C5] << 16)
                    | ((uint32_t)ctx->ls[0x27C6] << 8)  | ctx->ls[0x27C7];
        /* A task dispatched standalone (no policy module in this local store)
         * runs on the SpursTasksetContext spu_workload.c plants, whose
         * syscallAddr is this address; nothing is lifted at 0xA70 for it, so
         * the only alternative to the HLE is the synthesised-stop exit below
         * -- which is how LBP's audio tasks (images 6/7) ended on their first
         * syscall and left the loading thread waiting on their event flag. */
        int lifted = spu_lookup(SPURS_TASKSET_PM_SYSCALL_LS, ctx->image_id) ||
            (ctx->resident_task && spu_lookup(SPURS_TASKSET_PM_SYSCALL_LS, ctx->resident_task)) ||
            (ctx->resident_ovl  && spu_lookup(SPURS_TASKSET_PM_SYSCALL_LS, ctx->resident_ovl));
        int standalone = !ctx->policy_mode && sc == SPURS_TASKSET_PM_SYSCALL_LS && !lifted;
        if (ctx->image_id == 22 || standalone ||
            (ctx->policy_mode && sc == SPURS_TASKSET_PM_SYSCALL_LS)) {
            spu_spurs_taskset_syscall(ctx);
            ctx->pc = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
            return;
        }
    }
    /* YDKJ_CRI_R4: the taskset policy entry (LS 0xA00, image 23) writes r4 into
     * SpursTasksetContext.taskset @LS 0x27B8 (per RPCS3 cellSpursSpu.cpp). Our
     * kernel->policy handoff doesn't convey the taskset EA, so the policy DMAs
     * the taskset from garbage -> waiting!=0 -> wrong resume path -> savedContextLr=0.
     * Inject r4 = taskset EA (0x0F000000) at the policy entry dispatch (this is the
     * exact point before the entry reads r4, after the kernel's arg setup). */
    if (ctx->image_id == SPU_RESOLVER_ONLY_IMAGE_ID && !getenv("YDKJ_NO_CRI_R4")) {
        static int s_r4 = -1; if (s_r4 < 0) s_r4 = getenv("YDKJ_CRI_CHAIN") ? 1 : 0;
        if (s_r4) {
            /* Force ctxt->taskset @LS 0x27B8 = the REAL game taskset EA on every
             * image-23 branch, so the policy's atomic reads + context-EA computation
             * use the actual taskset (the r4 handoff sets it to garbage 0x0000FFFF via
             * a path we can't intercept). Was hardcoded 0x0F000000, which mismatched
             * the game's real taskset (0x45F1B000) -> policy DMA'd garbage. */
            extern uint32_t g_ydkj_real_taskset_ea;
            uint32_t ts = g_ydkj_real_taskset_ea ? g_ydkj_real_taskset_ea : 0x0F000000u;
            ctx->ls[0x27B8]=0x00; ctx->ls[0x27B9]=0x00; ctx->ls[0x27BA]=0x00; ctx->ls[0x27BB]=0x00;
            ctx->ls[0x27BC]=(uint8_t)(ts>>24); ctx->ls[0x27BD]=(uint8_t)(ts>>16); ctx->ls[0x27BE]=(uint8_t)(ts>>8); ctx->ls[0x27BF]=(uint8_t)ts;
            if (ctx->pc == 0xA00u) { static int _n=0; if ((_n < 4 && _n++ < 4))
                fprintf(stderr, "[cri-r4] policy entry pc=0xA00: forced ctxt->taskset LS[0x27B8]=0x0F000000\n"); }
        }
    }
    /* SPU_IBCOV: image-3 (Bink SPU) PC-page coverage. Track which 0x1000-byte LS
     * pages the task's indirect branches land in; dump the set periodically. If
     * coverage stays in the kernel/wait region (~0x13xxx) the decode routine never
     * runs; if it spans a wide high range, decode executes but doesn't output. */
    { static int s_cov = -1; if (s_cov < 0) s_cov = getenv("SPU_IBCOV") ? 1 : 0;
      if (s_cov && ctx->image_id == 3) {
        static uint8_t pages[64] = {0};   /* 64 pages * 0x1000 = 256KB LS */
        static uint64_t hits = 0;
        uint32_t pg = (ctx->pc & 0x3FFFF) >> 12;
        int newp = 0;
        if (pg < 64 && !pages[pg]) { pages[pg] = 1; newp = 1; }
        ++hits;
        if (newp || (hits % 200000) == 0) {
            char line[400]; int p = snprintf(line, sizeof line, "[ibcov3] hits=%llu tgt=0x%05X pages:", (unsigned long long)hits, ctx->pc & 0x3FFFF);
            for (int i = 0; i < 64; i++) if (pages[i]) p += snprintf(line+p, sizeof(line)-p, " 0x%X", i<<12);
            fprintf(stderr, "%s\n", line); }
      } }
    { static int s_t = -1; if (s_t < 0) s_t = getenv("SPU_POLLTRACE") ? 1 : 0;
      if (s_t) { static uint64_t s_n = 0; static uint32_t s_last = 0; static uint64_t s_run = 0;
        if (ctx->pc == s_last) s_run++; else { s_last = ctx->pc; s_run = 1; }
        if ((++s_n % 2000000) == 0)
          fprintf(stderr, "[ibranch] %llu indirect branches; current target=0x%05X run=%llu\n",
                  (unsigned long long)s_n, ctx->pc, (unsigned long long)s_run); } }
    /* Policy-entry trace: the SPURS policy at LS 0xA00 branches on
     * r8 = word at LS[r6] (must be 32 for the path that sets the dispatch ptr
     * LS[0x780]). Log r3..r6 + the word the kernel handed it, to see why the
     * wrong branch is taken. Env YDKJ_POLTRACE. */
    if (ctx->pc == 0xA00u) {
        static int64_t pt=-2; if (pt==-2){ const char* e=getenv("YDKJ_POLTRACE"); pt=e?1:0; }
        if (pt) { static int _p=0; if ((_p < 8 && _p++ < 8)) {
            /* re-lifted policy entry uses r80 (kernel-set context base): r44=LS[r80+0xC0] */
            uint32_t r80=ctx->gpr[80]._u32[0] & SPU_LS_MASK;
            const uint8_t* q = ctx->ls + ((r80+0xC0)&SPU_LS_MASK);
            uint32_t ctxw = ((uint32_t)q[0]<<24)|((uint32_t)q[1]<<16)|((uint32_t)q[2]<<8)|q[3];
            fprintf(stderr, "[POLTRACE] policy@0xA00 r3=%08X r4=%08X r80=%08X  LS[r80+0xC0]=%08X\n",
                ctx->gpr[3]._u32[0], ctx->gpr[4]._u32[0], r80, ctxw);
            fflush(stderr);
        } }
    }
    /* Resolve both fresh launches and mid-function resumes from TaskInfo.
     * A scheduler call temporarily leaves the task region, but its return PC
     * is usually not an ELF entry. Prefer the policy's selected ELF so tasks
     * sharing an entry address cannot shadow one another. Keep the legacy
     * entry-only mapping for runners that have not registered ELF metadata. */
    if (ctx->pc < SPU_TASKSET_TASK_LO) {
        ctx->resident_task = 0;
    } else if (s_task_elf_count | s_task_entry_count) {
        int ti = spu_taskset_resident_image(ctx);
        if (ti && !ctx->resident_task && ctx->host_depth &&
            s_spu_halt_armed && !ctx->policy_mode) {
            /* The policy restored a task's guest registers and branches to
             * its saved PC. Its host frames still belong to the scheduler or
             * an earlier task invocation; none can satisfy this task's return.
             * Resume at depth zero so SPU_RET follows the restored guest link. */
            ctx->resident_task = ti;
            g_spu_trampoline_fn = 0;
            spu_halt_jump(2);
        }
        if (!ti && !ctx->resident_task) ti = spu_taskset_task_image(ctx->pc);
        if (ti) ctx->resident_task = ti;
    }
    /* The launched task owns the shared task-code region: resolve it there FIRST
     * so a co-resident task at the same LS base cannot shadow it. (resident_task
     * is 0 outside the region, so this only ever fires for genuine task code.) */
    spu_fn fn = NULL;
    int code_owner = 0;
    if (ctx->resident_code[0].image_id | ctx->resident_code[1].image_id |
        ctx->resident_code[2].image_id | ctx->resident_code[3].image_id) {
        for (unsigned slot = 0; slot < 4; ++slot) {
            if (ctx->resident_code[slot].image_id && ctx->pc >= ctx->resident_code[slot].lsa &&
                ctx->pc - ctx->resident_code[slot].lsa < ctx->resident_code[slot].size) {
                code_owner = ctx->resident_code[slot].image_id;
                fn = spu_lookup(ctx->pc, code_owner);
                break;
            }
        }
    }
    if (!code_owner && ctx->resident_task)
        fn = spu_lookup(ctx->pc, ctx->resident_task);
    spu_wws_job_refresh_ovl_fast(ctx, ctx->pc & SPU_LS_MASK);
    /* Resident overlay next: streamed code overwrote that LS range, so its lift
     * is the truth there -- the base image's stale bytes at the same addresses
     * may also be registered (historical junk lifts) and must lose. */
    if (!code_owner && !fn && ctx->resident_ovl) fn = spu_lookup(ctx->pc, ctx->resident_ovl);
    if (!code_owner && !fn) fn = spu_lookup(ctx->pc, ctx->image_id);
    /* The job returned through the link register we planted: it is finished.
     * Its outermost frame ends in `bi $r0`, and r0 was 0 -- so without this the
     * return landed on LS 0, which is the job's OWN entry, and it ran a second
     * lap with dead registers: re-reading its parameters through a now-zero
     * context pointer and spinning on a DMA to what were really its own
     * opcodes. The work is already done by the time it returns. */
    if (!ctx->policy_mode && ctx->pc == SPU_JOB_RETURN_LS) {
        if ((s_spu_jobret_log_n < 4 && s_spu_jobret_log_n++ < 4))
            fprintf(stderr, "[spurs-job] img=%d returned to the job manager \n",
                    ctx->image_id);
        spu_halt(ctx);
        return;
    }
    /* Branch into high LS with no lifted code there.
     *
     * This was added believing the jobs called a resident SPURS job-manager
     * kernel at 0x16100 / 0x18160 / 0x1A100. That was WRONG. Those "absolute
     * branches" were the disassembler decoding ASCII as instructions: the
     * bytes behind one of them are 30 2C 20 43, i.e. "0, C" from the string
     * "ch0, F:0:400, 100, Channel 0 level, %". Every job embeds the same
     * parameter-description text, which is why the same phantom target
     * appeared in 9 of 12 unrelated images and looked like a shared ABI.
     *
     * The guard is kept because branching into unlifted high local store is
     * still an error worth stopping at rather than executing whatever is
     * there -- but it is a backstop, not a kernel interface. */
    /* SPU exit: the CRT does not branch to a `stop` in the image -- it BUILDS one
     * in memory and jumps to it. ps1_netemu's GPU core ends with
     *
     *     ori $r80,$r3,0 / andi $r80,$r80,255 / iohl $r80,0x2000
     *     stqd $r80,0x10($r1) / sync / ai $r3,$r1,16 / bi $r3
     *
     * i.e. `stop (0x2000 | status)` assembled onto the stack and executed there.
     * That target is a stack address with no lifted code, so the unlifted-branch
     * guard below called a clean exit "branched into unlifted LS 0x3FFB0 -- ending
     * the job" and reported stop_code 0, which reads as a runaway and sent a long
     * chase after phantom memory corruption. Decode the target word instead: a
     * `stop` is opcode 0 in the top 11 bits, so this is unambiguous. */
    if (!fn) {
        uint32_t p0 = ctx->pc & SPU_LS_MASK;
        if (p0 + 3 < SPU_LS_SIZE) {
            uint32_t w = ((uint32_t)ctx->ls[p0] << 24) | ((uint32_t)ctx->ls[p0+1] << 16) |
                         ((uint32_t)ctx->ls[p0+2] << 8) | ctx->ls[p0+3];
            if ((w >> 21) == 0u) {                 /* stop / stopd */
                ctx->stop_code = w & 0x3FFFu;
                static int _n = 0;
                if ((_n < 8 && _n++ < 8))
                    fprintf(stderr, "[spu] img=%d exit: synthesised stop 0x%04X at LS 0x%05X\n",
                            ctx->image_id, ctx->stop_code, p0);
                spu_halt(ctx);
                return;
            }
        }
    }

    if (!fn && !ctx->policy_mode && ctx->pc >= SPU_JM2_KERNEL_BASE) {
        static uint32_t seen[16]; static int n_seen = 0;
        int known = 0;
        for (int i = 0; i < n_seen; i++) if (seen[i] == ctx->pc) { known = 1; break; }
        if (!known && n_seen < 16) {
            seen[n_seen++] = ctx->pc;
            fprintf(stderr, "[spu] img=%d branched into unlifted LS 0x%05X "
                    "(lr=0x%05X) -- ending the job\n",
                    ctx->image_id, ctx->pc, ctx->gpr[0]._u32[0] & SPU_LS_MASK);
            { extern unsigned spu_recent_pcs(uint32_t*, unsigned);   /* v171: g_spu_pch is off by default */
              uint32_t rp[8]; unsigned rn = spu_recent_pcs(rp, 8);
              fprintf(stderr, "      last dispatched PCs (oldest first):");
              for (unsigned q = 0; q < rn; q++) fprintf(stderr, " 0x%05X", rp[q]);
              fprintf(stderr, "%c", 10); }
            /* Is there real code at the target, or is the pc garbage? Eight
             * words at the target and at the return address separate "the lift
             * missed a function" from "this branch should never have happened". */
            { uint32_t a[2]; a[0] = ctx->pc & SPU_LS_MASK;
              a[1] = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
              for (int k = 0; k < 2; k++) {
                  fprintf(stderr, "      LS[0x%05X]:", a[k]);
                  for (uint32_t o = 0; o < 32 && a[k] + o + 3 < SPU_LS_SIZE; o += 4)
                      fprintf(stderr, " %02X%02X%02X%02X",
                              ctx->ls[a[k]+o], ctx->ls[a[k]+o+1],
                              ctx->ls[a[k]+o+2], ctx->ls[a[k]+o+3]);
                  fprintf(stderr, "\n");
              } }
            fflush(stderr);
        }
        /* SPU_INTERP_UNLIFTED=1: if real code is present at the target, run it
         * through the interpreter instead of ending the job. No lift can exist
         * for a module the title loads at runtime -- You Don't Know Jack's FMOD
         * mixer relocates a DSP plugin into local store and calls it -- and the
         * interpreter rejoins the compiled path as soon as it reaches a lifted
         * address, which is what the plugin's return does. Opt-in so titles
         * that reach here on a genuinely bad pc keep the loud stop. */
        { uint32_t p = ctx->pc & SPU_LS_MASK;
          uint32_t w0 = ((uint32_t)ctx->ls[p] << 24) | ((uint32_t)ctx->ls[p+1] << 16) |
                        ((uint32_t)ctx->ls[p+2] << 8) | ctx->ls[p+3];
          static int s_iu = -1;
          if (s_iu < 0) { const char* e = getenv("SPU_INTERP_UNLIFTED"); s_iu = e ? 1 : 0; }
          if (s_iu && w0) {
              static int _n = 0;
              if ((_n < 8 && _n++ < 8))
                  fprintf(stderr, "[spu] img=%d interpreting unlifted LS 0x%05X "
                          "(runtime-loaded code)\n", ctx->image_id, p);
              spu_interp_run(ctx, p);
              return;
          } }
        spu_halt(ctx);
        return;
    }
    /* WWS job-code overlay match: the PM (image 2) streams a job module into the
     * code buffer (base = LS[0x1320]) and branches to base+entryOffset. Its 16-byte
     * ila header identifies which of the 89 lifted job modules it is; match it and
     * mark that overlay resident so the module's lifted functions dispatch. The
     * module arrives via a DMA LIST, so the single-GET note_get hook never fired. */
    if (!fn && ctx->image_id == 2 && ctx->pc >= 0x4000 && ctx->pc < 0x3E000) {
        uint32_t codeBase = ((uint32_t)ctx->ls[0x1320] << 24) | ((uint32_t)ctx->ls[0x1321] << 16) |
                            ((uint32_t)ctx->ls[0x1322] << 8) | ctx->ls[0x1323];
        if (codeBase + 16 <= SPU_LS_SIZE) {
            extern int spu_overlay_match_sig(const uint8_t hdr[16]);
            int img = spu_overlay_match_sig(&ctx->ls[codeBase]);
            if (img) {
                if (ctx->resident_ovl != img) {
                    ctx->resident_ovl = img;
                    static int _n = 0; if ((_n < 32 && _n++ < 32))
                        fprintf(stderr, "[spu-ovl] WWS job module resident: codeBase=0x%05X "
                                "pc=0x%05X -> overlay image %d\n", codeBase, ctx->pc & SPU_LS_MASK, img);
                }
                fn = spu_lookup(ctx->pc, img);
            }
        }
    }
    /* WWS job-code fallback: the jobmanager PM (image 2) stages each job's
     * code into an LS buffer and branches into it. The staged blobs are
     * lifted as their own images at their LS residence addresses (image 1 =
     * job_wws_7BD900 at the 0x14400-region buffer); the PM's own table can
     * never contain them. On a policy-module miss inside the job-buffer
     * range, retry against the job image before falling to the interpreter. */
    /* WWS job-code fallback -- but ONLY when real code is staged at the target.
     * A PM job whose code buffer is empty (the {0xA400,0} null-code placeholder)
     * must NOT resolve to image-1's unrelated function that happens to share the
     * file offset: that ran garbage, the job did no work, and its ring slot
     * never advanced -> the loader's job ring deadlocked. An empty buffer falls
     * through to the null-job handling below. */
    if (!fn && ctx->image_id == 2 && ctx->policy_mode &&
        ctx->pc >= 0x4000 && ctx->pc < 0x3E000) {
        uint32_t w0 = ((uint32_t)ctx->ls[ctx->pc] << 24) | ((uint32_t)ctx->ls[ctx->pc+1] << 16) |
                      ((uint32_t)ctx->ls[ctx->pc+2] << 8) | ctx->ls[ctx->pc+3];
        if (w0 != 0)
            fn = spu_lookup(ctx->pc, 1);
    }
    /* Null-code PM job (empty buffer): return control to the dispatcher's own
     * host-call bracket so its post-job continuation runs the completion
     * bookkeeping -- exactly as a real job that did nothing and returned.
     * (Falling to the SMC microstep would log a spurious BRANCH-TO-0 on the
     * 0x00000000 word; this is the same outcome, quiet.) */
    if (!fn && ctx->image_id == 2 && ctx->policy_mode &&
        ctx->pc >= 0x4000 && ctx->pc < 0x3E000 &&
        ((uint32_t)ctx->ls[ctx->pc] | ctx->ls[ctx->pc+1] |
         ctx->ls[ctx->pc+2] | ctx->ls[ctx->pc+3]) == 0) {
        static int _n = 0;
        if ((_n < 8 && _n++ < 8)) {
            /* Ground-truth dump of the WWS code-buffer resolution at dispatch
             * (wwsjob-rosetta offsets). jobEntry = lsaJobCodeBuffer + [buf+0x10];
             * lsaJobCodeBuffer = Gbt_bufferPageNum<<10 from the RunJob command.
             * If the code buffer really is 0x4000 but empty -> the code LOAD is
             * the bug; if lsaJobCodeBuffer should be 0x14400 -> the RunJob
             * buffer-set resolution is. Dump both + the bufferSetArray rows. */
            uint32_t lsaCode = (uint32_t)ctx->ls[0x1330]<<24 | ctx->ls[0x1331]<<16 |
                               ctx->ls[0x1332]<<8 | ctx->ls[0x1333];
            uint32_t runJob  = (uint32_t)ctx->ls[0x12E0]<<24 | ctx->ls[0x12E1]<<16 |
                               ctx->ls[0x12E2]<<8 | ctx->ls[0x12E3];
            const uint8_t* bs = ctx->ls + 0xDF0;   /* g_WwsJob_bufferSetArray */
            fprintf(stderr, "[pm-jobres] pc=0x%05X lsaJobCodeBuffer(0x1330)=0x%08X "
                    "runJobNum(0x12E0)=0x%08X code@14400:%02X%02X%02X%02X\n"
                    "           bufferSetArray[0xDF0]: %02X%02X%02X%02X %02X%02X%02X%02X "
                    "%02X%02X%02X%02X %02X%02X%02X%02X\n",
                    ctx->pc & SPU_LS_MASK, lsaCode, runJob,
                    ctx->ls[0x14400],ctx->ls[0x14401],ctx->ls[0x14402],ctx->ls[0x14403],
                    bs[0],bs[1],bs[2],bs[3], bs[4],bs[5],bs[6],bs[7],
                    bs[8],bs[9],bs[10],bs[11], bs[12],bs[13],bs[14],bs[15]);
        }
        return;   /* enclosing SPU_DRAIN bracket resumes the dispatcher */
    }
    /* JOB-BODY EXECUTION probe: the WWS job manager enters a staged job via
     * `bie pJobCode` (changeloadtorunjob.spu), an INDIRECT branch to
     * lsaJobCodeBuffer + entryOffset. A successful dispatch with the pc inside
     * the job code buffer and a jobmod overlay resident (image ids 200+) is the
     * proof the lifted job module actually runs. Env SPU_JOBEXEC=1. */
    /* SPU_JOBTRACE=1: log EVERY dispatcher entry while a job module (overlay
     * id >= 200) is resident -- the job's cross-function control-flow trail.
     * The pm-flow drain hook can't see a job that performs no channel ops
     * (LBP's frozen job runs as a complete no-op: entry, no DMAs, return);
     * this names its early-out path instead. */
    { static int s_ja_on = -1;
      if (__builtin_expect(s_ja_on != 0, 0)) {
          if (s_ja_on < 0) s_ja_on = getenv("WWS_JOBAPI") ? 1 : 0;
          if (s_ja_on) { extern void spu_wws_jobapi_trace(spu_context*); spu_wws_jobapi_trace(ctx); }
      } }
    { static int s_jt = -1;
      if (s_jt < 0) { const char* e = getenv("SPU_JOBTRACE"); s_jt = e ? 1 : 0; }
      if (s_jt && ctx->resident_ovl >= 200) { static int _n = 0;
        uint32_t p = ctx->pc & SPU_LS_MASK;
        /* Full trail, but only start logging once the job body proper begins
         * (pc in the job code buffer >= 0x4000) so the cap isn't spent on the
         * PM code the job calls back into -- and keep logging thereafter. */
        static int _armed = 0;
        if (p >= 0x4000) _armed = 1;
        if (_armed && (_n < 1500 && _n++ < 1500)) {
            fprintf(stderr, "[jobtrace] pc=0x%05X lr=0x%05X%s",
                    p, ctx->gpr[0]._u32[0] & SPU_LS_MASK,
                    fn ? "" : " (no lift)");
            /* JobApi entries: args r3-r5. Post-job return 0x3308: result r3 +
             * the job's saved GetBufferTag result r80. */
            if (p == 0x2F30 || p == 0x1700 || p == 0x1770 || p == 0x17C8)
                fprintf(stderr, " args r3=%08X.%08X r4=%08X r5=%08X",
                        ctx->gpr[3]._u32[0], ctx->gpr[3]._u32[1],
                        ctx->gpr[4]._u32[0], ctx->gpr[5]._u32[0]);
            if (p == 0x3308 || p == 0x3258)
                fprintf(stderr, " r3=%08X.%08X.%08X.%08X r80=%08X.%08X",
                        ctx->gpr[3]._u32[0], ctx->gpr[3]._u32[1],
                        ctx->gpr[3]._u32[2], ctx->gpr[3]._u32[3],
                        ctx->gpr[80]._u32[0], ctx->gpr[80]._u32[1]);
            /* Mid-GetBufferTag: r8 = the set/buf id bytes computed at 0x2F30
             * entry; if wrong here, something clobbered it ACROSS the
             * GetLogicalBuffer call (interrupt delivery?). */
            if (p == 0x2F6C)
                fprintf(stderr, " r8=%08X r10=%08X r13=%08X r15=%08X int=%d",
                        ctx->gpr[8]._u32[0], ctx->gpr[10]._u32[0],
                        ctx->gpr[13]._u32[0], ctx->gpr[15]._u32[0],
                        ctx->int_enable);
            if (p == 0x3030)   /* final BufferTag in r7 (result) */
                fprintf(stderr, " BufferTag r7=%08X.%08X",
                        ctx->gpr[7]._u32[0], ctx->gpr[7]._u32[1]);
            fprintf(stderr, "\n");
        }
      } }
    /* LBP_HLE_JOBDONE=1: HLE the WWS job COMPLETION. Our lifted SPURS PM never
     * reaches the store/DecrementDependency phase (the multi-SPU barrier never
     * converges), so a job's completion word -- passed by the PPU as param[4],
     * an EA in the 0x470Axxxx pool, embedded in the job's command list at LS
     * ~0xC00 -- is never written, and the PPU JobManagerWorker (guest-fn
     * 0x521BD4) spins on it forever (loading freeze). When a job body actually
     * dispatches (overlay >=200, entry 0x4A40), scan its staged command list
     * for the completion EA and write it nonzero, unblocking the worker. This
     * fakes ONLY the done-signal (not the job's data DMA), so it tests how far
     * the boot gets once loading stops deadlocking. */
    if (ctx->pc == 0x4A40 && ctx->resident_ovl >= 200) {
        static int s_hd = -1;
        if (s_hd < 0) { const char* e = getenv("LBP_HLE_JOBDONE"); s_hd = e ? 1 : 0; }
        if (s_hd) {
            extern uint8_t* vm_base;
            int wrote = 0;
            for (uint32_t o = 0xC00; o + 4 <= 0xE80 && wrote < 4; o += 4) {
                uint32_t w = (ctx->ls[o]<<24)|(ctx->ls[o+1]<<16)|(ctx->ls[o+2]<<8)|ctx->ls[o+3];
                if ((w & 0xFFFF0000u) == 0x470A0000u && vm_base) {
                    /* write nonzero to the completion word in main RAM (BE) */
                    if (vm_base[w]==0 && vm_base[w+1]==0 && vm_base[w+2]==0 && vm_base[w+3]==0) {
                        vm_base[w+3] = 1;
                        static int _n = 0; if ((_n < 24 && _n++ < 24))
                            fprintf(stderr, "[hle-jobdone] wrote completion 0x%08X=1 (job overlay %d)\n",
                                    w, ctx->resident_ovl);
                        wrote++;
                    }
                }
            }
        }
    }
    if (fn && ctx->pc >= 0x4000 && ctx->resident_ovl >= 200) {
        static int s_je = -1;
        if (s_je < 0) { const char* e = getenv("SPU_JOBEXEC"); s_je = e ? 1 : 0; }
        if (s_je) { static int _n = 0; if ((_n < 24 && _n++ < 24))
            fprintf(stderr, "[jobexec] DISPATCH job code pc=0x%05X overlay=%d "
                    "runJobNum=0x%02X%02X%02X%02X\n",
                    ctx->pc & SPU_LS_MASK, ctx->resident_ovl,
                    ctx->ls[0x12E0], ctx->ls[0x12E1], ctx->ls[0x12E2], ctx->ls[0x12E3]);
          /* SPU_JOBEXEC_DUMP=<path>: write the full 256KB LS the first time a job
           * entry (pc==codeBuffer+entryOffset) dispatches, to diff vs the RPCS3
           * oracle SPU4 dump (why our job bails where the oracle's runs). */
          static int s_dumped = 0;
          if (!s_dumped && ctx->pc == 0x4A40) {
              const char* dp = getenv("SPU_JOBEXEC_DUMP");
              if (dp) { FILE* f = fopen(dp, "wb");
                  if (f) { fwrite(ctx->ls, 1, SPU_LS_SIZE, f); fclose(f);
                      fprintf(stderr, "[jobexec] dumped LS at job entry -> %s\n", dp); }
                  s_dumped = 1; } } }
    }
    /* v133 ABX 0x10: the WWS plugin blobs (position-independent SPU code DMA'd into job buffers at a new LS address
     * for every job; inFamous w2 BatchJobList spent 75-80% of its lane time interpreting them) are lifted as
     * relocatable C (infamous-recomp/spu/wwsplug, tools/plug_lift.py). Recognised by content (blob header + the
     * function's own bytes); anything else still goes to the interpreter. */
    if (!fn && (g_abx & 0x10)) {
        extern spu_fn spu_plug_lookup(spu_context* ctx, uint32_t pc);
        fn = spu_plug_lookup(ctx, ctx->pc);
        if (fn && ctx->pc + 32u <= SPU_LS_SIZE) {
            extern SPU_THREAD_LOCAL uint32_t g_spu_frag_delta;
            const uint32_t pc = ctx->pc & SPU_LS_MASK;
            const uint32_t fd = g_spu_frag_delta & SPU_LS_MASK;
            if (fd + 32u <= SPU_LS_SIZE) {
                const uint32_t kp = ((pc >> 2) ^ (pc >> 10)) & (SPU_IB_PLUG_N - 1);
                t_ib_plug[kp].pc = pc;
                t_ib_plug[kp].gen = g_spu_fn_reg_gen;
                t_ib_plug[kp].frag_delta = fd;
                t_ib_plug[kp].abx = g_abx;
                t_ib_plug[kp].fn = fn;
                memcpy(t_ib_plug[kp].b32, ctx->ls + pc, 32);
                if (fd != 0u) memcpy(t_ib_plug[kp].h32, ctx->ls + fd, 32);
            }
        }
    }
    if (fn) {
        spu_check_stack_reset(ctx, fn);
        /* MUSTTAIL: a guest loop that iterates through an indirect branch (the
         * Bink decoder's per-command dispatch does) must not grow the host
         * stack -- a plain call here leaked a resolver+callee frame per
         * iteration and blew the thread stack ~4k iterations into the first
         * really-decoding movie frame (silent 0x80000001 death). */
#if defined(__clang__)
        __attribute__((musttail)) return fn(ctx);
#else
        fn(ctx);
        return;
#endif
    }
    /* wwsjob JOB-CODE entry probe: the PM stages each job's code into a
     * buffer above its static image (0x3700..) and branches into it. No lift
     * exists at those pcs (the code arrives at runtime), so the branch lands
     * here. Log the entry + leading bytes -- the bytes identify WHICH job
     * blob was staged (match against lifted job images for dispatch). */
    /* Staged-job "return to kernel": a jm2-protocol job binary ends by
     * jumping to LS 0 (the jm2 kernel's home on real hardware). Inside the
     * wwsjob PM's LS, address 0 holds the interrupt VECTOR instead -- letting
     * the jump proceed runs the interrupt handler as the job's continuation
     * and wedges the pipeline (lanes freeze mid-queue). The PM called the job
     * with a return link in r0 (0x31C8 sets 0x3258); route the kernel-return
     * there: the PM resumes its post-job flow, which is exactly what the jm2
     * kernel hand-back does on hardware. */
    if (ctx->image_id == 2 && ctx->policy_mode && ctx->pc == 0 &&
        (ctx->gpr[0]._u32[0] & SPU_LS_MASK) >= 0xA00 &&
        (ctx->gpr[0]._u32[0] & SPU_LS_MASK) < 0x3700) {
        static int _n = 0;
        if ((_n < 8 && _n++ < 8))
            fprintf(stderr, "[wws-jobret] staged job returned to kernel (LS 0); "
                    "resuming PM at link 0x%05X\n", ctx->gpr[0]._u32[0] & SPU_LS_MASK);
        ctx->pc = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
        spu_indirect_branch(ctx);      /* re-dispatch at the rewritten pc */
        return;
    }

    /* A SPURS *job* that branches back to LS 0 has RETURNED TO THE JOB MANAGER.
     * That is how a jm2 job signals completion: its crt tail-jumps to the
     * resident manager, which on hardware loads the next job and sets up r3/r4
     * afresh. We load the job at LS 0 and have no manager, so the jump lands on
     * the job's OWN entry and it runs a second lap -- with dead registers.
     *
     * Tokyo Jungle showed exactly that: lap one is correct at every step and
     * does the real work, then the crt jumps to 0 and lap two re-reads its
     * parameters through a now-zero context pointer (hence the reads of LS 0x20
     * and the DMA addresses that were really its own opcodes) and spins forever.
     * The work was already finished before the jump; the second lap is noise.
     *
     * The initial entry is called directly, not through here, so any arrival at
     * LS 0 in this path is a re-entry. Treat it as job end. */
    if (!ctx->policy_mode && ctx->pc == 0 && ctx->image_id > 0) {
        static int _n = 0;
        if ((_n < 8 && _n++ < 8))
            fprintf(stderr, "[spurs-job] img=%d returned to the job manager "
                    "(branch to LS 0) -- job complete\n", ctx->image_id);
        spu_halt(ctx);
        return;
    }
    if (ctx->image_id == 2 &&
        ((ctx->pc >= 0x3700 && ctx->pc < 0x3FE80) ||
         (ctx->pc < 0xA00 && ctx->pc != SPURS_PM_EXIT_TO_KERNEL_LS &&
          ctx->pc != SPURS_PM_SELECT_WORKLOAD_LS))) {
        static int _n = 0;
        if (_n < 12) {
            _n++;
            const uint8_t* p = ctx->ls + (ctx->pc & SPU_LS_MASK);
            fprintf(stderr, "[wws-jobentry] pc=0x%05X lr=0x%05X bytes:"
                    " %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X\n",
                    ctx->pc & SPU_LS_MASK, ctx->gpr[0]._u32[0] & SPU_LS_MASK,
                    p[0],p[1],p[2],p[3], p[4],p[5],p[6],p[7],
                    p[8],p[9],p[10],p[11], p[12],p[13],p[14],p[15]);
            /* Companion state: the OTHER load target (the real 0x100-byte
             * loads land at 0x14400 -- possibly the actual job code, with the
             * entry computed from the wrong slot's base) + the job records
             * the entry math reads (0x1320 base block, 0x1440 batch record). */
            { const uint8_t* q = ctx->ls + 0x14400;
              const uint8_t* r1 = ctx->ls + 0x1320;
              const uint8_t* r2 = ctx->ls + 0x1440;
              fprintf(stderr, "[wws-jobentry]   LS14400: %02X%02X%02X%02X %02X%02X%02X%02X"
                      "  LS1320: %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X"
                      "  LS1440: %02X%02X%02X%02X %02X%02X%02X%02X\n",
                      q[0],q[1],q[2],q[3], q[4],q[5],q[6],q[7],
                      r1[0],r1[1],r1[2],r1[3], r1[4],r1[5],r1[6],r1[7],
                      r1[8],r1[9],r1[10],r1[11], r1[12],r1[13],r1[14],r1[15],
                      r2[0],r2[1],r2[2],r2[3], r2[4],r2[5],r2[6],r2[7]); }
            fflush(stderr);
        }
    }
    /* No lifted function at this PC: it may be RUNTIME-GENERATED code (the
     * WWS jobmanager writes a save/restore stub above its static
     * image and calls it). Interpret the live LS bytes; on success the next
     * branch re-enters lifted code via the trampoline. */
    { /* SPU_MISS_STATS=1 (2026-10-04): which branch targets miss the lifted tables
       * and fall into the interpreter, and how much host time that costs. On
       * inFamous the lifted WWS job modules land here constantly (lift gaps) --
       * the top entries are exactly the function entries lift_jobmods.py needs. */
      static int on = -1;
      if (on < 0) on = getenv("SPU_MISS_STATS") ? 1 : 0;
      if (on) {
          extern void spu_miss_stats_record(int img, int ovl, uint32_t pc, double ms);
          extern double spu_miss_now_ms(void);
          int img = ctx->image_id, ovl = ctx->resident_ovl; uint32_t mpc = ctx->pc & SPU_LS_MASK;
          { /* Which job module (if any) holds this pc? Scan down for the module
             * header magic C0DEC0DE at header+0x14 (headers are 16-aligned). */
            static int s_hdr_logged = 0;
            if (s_hdr_logged < 40) {
                uint32_t hb = 0;
                for (uint32_t a = (mpc & ~15u); a >= 0x1000 && mpc - a < 0x20000u; a -= 16) {
                    const uint8_t* q = ctx->ls + a + 0x20;
                    if (q[0] == 0xC0 && q[1] == 0xDE && q[2] == 0xC0 && q[3] == 0xDE) { hb = a; break; }
                }
                static uint32_t seen[64]; static int ns = 0; int known = 0;
                uint32_t key = (mpc << 4) ^ (uint32_t)ovl;
                for (int i = 0; i < ns; i++) if (seen[i] == key) known = 1;
                if (!known && ns < 64) {
                    seen[ns++] = key; s_hdr_logged++;
                    extern int spu_overlay_match_sig(const uint8_t hdr[16]);
                    int sig = hb ? spu_overlay_match_sig(&ctx->ls[hb]) : 0;
                    uint32_t cb = ((uint32_t)ctx->ls[0x1320] << 24) | ((uint32_t)ctx->ls[0x1321] << 16) |
                                  ((uint32_t)ctx->ls[0x1322] << 8) | ctx->ls[0x1323];
                    fprintf(stderr, "[spu-miss-hdr] pc=0x%05X ovl=%d codeBase(LS1320)=0x%05X module header at 0x%05X%s sig-> image %d (pc-hdr=0x%X) bytes:",
                            mpc, ovl, cb, hb, hb ? "" : " (none found)", sig, hb ? mpc - hb : 0);
                    for (uint32_t o = 0; o < 32 && mpc + o < SPU_LS_SIZE; o++) fprintf(stderr, "%02X", ctx->ls[mpc + o]);
                    fprintf(stderr, "\n");
                }
            } }
          double t0 = spu_miss_now_ms();
          int r = spu_smc_microstep(ctx);
          spu_miss_stats_record(img, ovl, mpc, spu_miss_now_ms() - t0);
          if (r) return;
      } else if (spu_smc_microstep(ctx))
          return;
    }
    /* Cap the unresolved-branch log PER IMAGE: a global cap let one noisy
     * image (the FMOD mixer's overlay calls) exhaust it and silently hide
     * every other image's misses -- LBP's loading jobs skipped their command
     * handlers for a whole session without a single log line. */
    { enum { BT0_MAX_IMG = 64, BT0_PER_IMG = 12 };
      static int _bt0[BT0_MAX_IMG];
      unsigned img = (ctx->image_id >= 0 && ctx->image_id < BT0_MAX_IMG)
                     ? (unsigned)ctx->image_id : 0;
      if ((_bt0[img] < BT0_PER_IMG && _bt0[img]++ < BT0_PER_IMG))
        fprintf(stderr, "[SPU] BRANCH-TO-0 unresolved pc=0x%05X image=%d lr=0x%05X\n",
                ctx->pc, ctx->image_id, ctx->gpr[0]._u32[0] & SPU_LS_MASK); }
    /* One-shot: the FMOD null-handler DSP node carries a PPU descriptor EA at
     * node+0x14 (observed 0x93C3C0). Dump it to identify which plugin/unit
     * type never got its SPU code streamed (env SPU_DSPDESC=<hex ea>). */
    { static int _d = -1; static uint32_t _ea = 0;
      if (_d < 0) { const char* e = getenv("SPU_DSPDESC");
        _ea = e ? (uint32_t)strtoul(e, 0, 16) : 0; _d = _ea ? 1 : 0; }
      if (_d == 1) { _d = 2;
        extern uint8_t* vm_base;
        fprintf(stderr, "[dspdesc] RAM[0x%08X]:", _ea);
        for (int k = 0; k < 0x60; k += 4)
            fprintf(stderr, " %02X%02X%02X%02X", vm_base[_ea+k], vm_base[_ea+k+1],
                    vm_base[_ea+k+2], vm_base[_ea+k+3]);
        fprintf(stderr, "\n"); fflush(stderr); } }
    /* SPU_MISS_DUMP_IMG=<n>: reserve the deep-dump budget for image n's misses
     * (the global 2-shot budget was always consumed by an earlier image's
     * misses, hiding the one under investigation). Unset = old behavior. */
    { static int s_img = -2; static uint32_t s_pcmin = 0;
      if (s_img == -2) { const char* e = getenv("SPU_MISS_DUMP_IMG"); s_img = e ? atoi(e) : -1;
        const char* p = getenv("SPU_MISS_DUMP_PCMIN"); s_pcmin = p ? (uint32_t)strtoul(p,0,0) : 0; }
      static int _n=0;
      uint32_t misspc = ctx->pc & SPU_LS_MASK;
      if ((s_img < 0 || ctx->image_id == s_img) && misspc >= s_pcmin && (_n < 2 && _n++ < 2)) {
        fprintf(stderr, "[SPU] branch-to-0 lr=0x%05X r1=0x%05X\n",
                ctx->gpr[0]._u32[0] & SPU_LS_MASK, ctx->gpr[1]._u32[0] & SPU_LS_MASK);
#ifdef _WIN32
        void* frames[24]; unsigned short fn = RtlCaptureStackBackTrace(0, 24, frames, NULL);
        char* base = (char*)GetModuleHandleA(NULL);
        fprintf(stderr, "[SPU] host bt RVAs:");
        for (unsigned short i = 0; i < fn; i++)
            fprintf(stderr, " 0x%zX", (size_t)((char*)frames[i] - base));
        fprintf(stderr, "\n");
#endif
        /* State-diff oracle: dump full LS + all GPRs at the branch-to-0 so it can
         * be compared byte-for-byte against the RPCS3 savestate LS of the same
         * (cri_mpv) task. Path from YDKJ_SPU_LSDUMP, else ./recomp_spu_ls.bin. */
        const char* dp = getenv("YDKJ_SPU_LSDUMP");
        if (!dp || !*dp) dp = "recomp_spu_ls.bin";
        FILE* lf = fopen(dp, "wb");
        if (lf) { fwrite(ctx->ls, 1, SPU_LS_SIZE, lf); fclose(lf);
                  fprintf(stderr, "[SPU] dumped 256KB LS -> %s\n", dp); }
        fprintf(stderr, "[SPU] image_id=%d  GPR dump (r0..r127, hi64:lo64 of each quadword, preferred slot = _u32[0]):\n", ctx->image_id);
        for (int g = 0; g < 128; g++) {
            fprintf(stderr, " r%-3d=%08X %08X %08X %08X", g,
                    ctx->gpr[g]._u32[0], ctx->gpr[g]._u32[1],
                    ctx->gpr[g]._u32[2], ctx->gpr[g]._u32[3]);
            if ((g & 1) == 1) fprintf(stderr, "\n");
        }
        fprintf(stderr, "\n");
        /* echo the dispatch chain values the way func_00026DE0 computes them */
        { uint32_t bec0 = ctx->ls[0xBEC0]<<24 | ctx->ls[0xBEC1]<<16 | ctx->ls[0xBEC2]<<8 | ctx->ls[0xBEC3];
          fprintf(stderr, "[SPU] LS[0xBEC0].w0=0x%08X  LS[0x2d4e0:16]=%02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X\n",
            bec0,
            ctx->ls[0x2d4e0],ctx->ls[0x2d4e1],ctx->ls[0x2d4e2],ctx->ls[0x2d4e3],
            ctx->ls[0x2d4e4],ctx->ls[0x2d4e5],ctx->ls[0x2d4e6],ctx->ls[0x2d4e7],
            ctx->ls[0x2d4e8],ctx->ls[0x2d4e9],ctx->ls[0x2d4ea],ctx->ls[0x2d4eb],
            ctx->ls[0x2d4ec],ctx->ls[0x2d4ed],ctx->ls[0x2d4ee],ctx->ls[0x2d4ef]); }
    } }
    ctx->status = SPU_STATUS_STOPPED_BY_HALT;
}

/* ===========================================================================
 * Execution trace (for §3 validation: diff vs RPCS3 SPU interpreter)
 *
 * When the lifter is invoked with --trace, every emitted instruction is
 * surrounded by spu_trace_pc(ctx, PC) before execution and spu_trace_rt(
 * ctx, RT) after, for instructions whose destination is the rt slot. The
 * output is one line per event:
 *
 *     <PC-5hex>                          - PC about to execute
 *       r<rt> <hi-64hex> <lo-64hex>      - register written, post-state
 *
 * Direct to stderr by default; call spu_trace_init(path) once at startup
 * to redirect to a file. The format is intentionally minimal and stable
 * so a small converter can line it up against an RPCS3.log SPU trace.
 * ===========================================================================*/
static FILE* s_trace_fp = NULL;

void spu_trace_init(const char* path)
{
    if (!path || !*path) { s_trace_fp = stderr; return; }
    s_trace_fp = fopen(path, "w");
    if (!s_trace_fp) s_trace_fp = stderr;
}

/* Bounded by design: a --trace lift emits one call PER INSTRUCTION, so an image
 * that spins (a persistent SPURS policy module polling its job queue never
 * returns) would otherwise write stderr until the disk fills. The cap keeps the
 * useful part -- the entry path plus enough revolutions to show what the loop
 * tests -- and the tail IS the loop. SPU_TRACE_MAX=0 restores unbounded.
 * SPU_TRACE_FILE redirects off stderr so the trace does not interleave with the
 * boot log. */
/* Trace output is OPT-IN at runtime: a --trace lift bakes the calls into the
 * generated C forever, so a trace-lifted image shipped in a title build (LBP's
 * job kernel, kept from the WWS verification) would otherwise spew the
 * per-instruction log into every boot. Enable with SPU_TRACE=1 (stderr) or
 * SPU_TRACE_FILE=<path>. */
static long long s_trace_left = -1;     /* -1 uninit, -2 unbounded, 0 off */
/* Set when spu_trace_pc suppressed its line (gates below): the paired
 * spu_trace_rt call for the same instruction must also stay silent. */
static SPU_THREAD_LOCAL int s_trace_suppress;

void spu_trace_pc(spu_context* ctx, uint32_t pc)
{
    (void)ctx;
    /* SPU_TRACE_AT_WALL=1: hold the trace until the PPU's job-barrier probe
     * arms g_barrier_sync_watch, so the budget covers the post-ticket claim/
     * stage pass instead of boot-time idle polling. */
    { static int s_aw = -1;
      if (s_aw < 0) s_aw = getenv("SPU_TRACE_AT_WALL") ? 1 : 0;
      if (s_aw) { extern uint32_t g_barrier_sync_watch;
                  if (!g_barrier_sync_watch) { s_trace_suppress = 1; return; } } }
    /* SPU_TRACE_FLOWCTX=1: trace ONLY the run the SPURS_PM_FLOW tracer armed
     * (the stalled queue's spu0 dispatch) -- post-wall idle dispatches of the
     * other 13 jobmanager wids otherwise exhaust the budget in under a second. */
    { static int s_fc = -1;
      if (s_fc < 0) s_fc = getenv("SPU_TRACE_FLOWCTX") ? 1 : 0;
      if (s_fc) { extern void* volatile g_pm_flow_ctx;
                  if (g_pm_flow_ctx != (void*)ctx) { s_trace_suppress = 1; return; } } }
    /* SPU_TRACE_IMG=<n>: trace only contexts running image n (e.g. 1 = the
     * WWS job binary, to catch the crt corrupting the job's r3/r4 args). */
    { static int64_t s_ti = -2;
      if (s_ti == -2) { const char* e = getenv("SPU_TRACE_IMG");
                        s_ti = e ? atoll(e) : -1; }
      if (s_ti >= 0 && ctx->image_id != (int)s_ti) { s_trace_suppress = 1; return; } }
    s_trace_suppress = 0;
    if (s_trace_left < 0) {
        if (s_trace_left == -1) {
            const char* p = getenv("SPU_TRACE_FILE");
            if ((!p || !*p) && !getenv("SPU_TRACE")) { s_trace_left = 0; return; }
            if (p && *p && !s_trace_fp) spu_trace_init(p);
            const char* m = getenv("SPU_TRACE_MAX");
            s_trace_left = (m && *m) ? atoll(m) : 200000;
            if (s_trace_left == 0) s_trace_left = -2;   /* -2 = unbounded */
        }
    }
    if (!s_trace_fp) s_trace_fp = stderr;
    if (s_trace_left == 0) return;
    if (s_trace_left > 0 && --s_trace_left == 0) {
        fprintf(s_trace_fp, "-- SPU_TRACE_MAX reached; trace stopped --\n");
        fflush(s_trace_fp);
        return;
    }
    fprintf(s_trace_fp, "%05X\n", pc & SPU_LS_MASK);
}

void spu_trace_rt(spu_context* ctx, uint32_t rt)
{
    if (s_trace_suppress) return;          /* paired _pc line was gated out */
    if (s_trace_left == 0) return;         /* tracing off/stopped (see _pc) */
    if (!s_trace_fp) s_trace_fp = stderr;
    u128 v = ctx->gpr[rt & 0x7F];
    fprintf(s_trace_fp, "  r%-3u %016llX %016llX\n",
            (unsigned)(rt & 0x7F),
            (unsigned long long)v._u64[0],
            (unsigned long long)v._u64[1]);
}

#ifdef __cplusplus
}
#endif

/* ---- SPU_MISS_STATS support ------------------------------------------------ */
#include <time.h>
double spu_miss_now_ms(void)
{
#ifdef _WIN32
    static LARGE_INTEGER f; if (!f.QuadPart) QueryPerformanceFrequency(&f);
    LARGE_INTEGER n; QueryPerformanceCounter(&n);
    return (double)n.QuadPart * 1000.0 / (double)f.QuadPart;
#elif defined(CLOCK_MONOTONIC_COARSE)
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC_COARSE, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
#endif
}
static struct { uint64_t key; unsigned long n; double ms; } s_miss[512];
static volatile long s_miss_lock = 0;   /* tiny spinlock: diagnostics only */
static double s_miss_last;
void spu_miss_stats_record(int img, int ovl, uint32_t pc, double ms)
{
    uint64_t key = ((uint64_t)(uint32_t)img << 40) | ((uint64_t)(uint32_t)ovl << 20) | pc;
    while (__sync_lock_test_and_set(&s_miss_lock, 1)) { }
    unsigned h = (unsigned)((key * 0x9E3779B97F4A7C15ull) >> 55);
    for (unsigned i = 0; i < 512; i++) {
        unsigned k = (h + i) & 511;
        if (s_miss[k].n == 0 || s_miss[k].key == key) {
            s_miss[k].key = key; s_miss[k].n++; s_miss[k].ms += ms; break;
        }
    }
    double now = spu_miss_now_ms();
    if (s_miss_last == 0) s_miss_last = now;
    if (now - s_miss_last >= 10000.0) {
        s_miss_last = now;
        /* top 25 by host ms */
        int idx[25]; int ni = 0;
        for (int t = 0; t < 25; t++) {
            int best = -1;
            for (int k = 0; k < 512; k++) {
                if (!s_miss[k].n) continue;
                int used = 0; for (int q = 0; q < ni; q++) if (idx[q] == k) used = 1;
                if (used) continue;
                if (best < 0 || s_miss[k].ms > s_miss[best].ms) best = k;
            }
            if (best < 0) break;
            idx[ni++] = best;
        }
        fprintf(stderr, "[spu-miss] --- top interpreter fallbacks, last 10 s (img/ovl/pc: count, host ms) (abx 0x%02X) ---\n", g_abx);
        for (int q = 0; q < ni; q++) {
            uint64_t k = s_miss[idx[q]].key;
            fprintf(stderr, "[spu-miss]   img=%u ovl=%u pc=0x%05X  n=%lu  ms=%.1f\n",
                    (unsigned)(k >> 40), (unsigned)((k >> 20) & 0xFFFFF), (unsigned)(k & 0xFFFFF),
                    s_miss[idx[q]].n, s_miss[idx[q]].ms);
        }
        fflush(stderr);
        memset(s_miss, 0, sizeof(s_miss));
    }
    __sync_lock_release(&s_miss_lock);
}

/* v30c: GETLLARs that re-read an unchanged line (= polling/waiting, not compute); per host thread. */
SPU_THREAD_LOCAL unsigned long long g_spu_spin_polls = 0;
volatile int g_v242a_llspin = 0;                                  /* v242A V242A_LLSPIN, set by cellSpurs.c (0 = old) */
volatile unsigned g_v242a_ll_cv = 50000u, g_v242a_ll_y = 2000u;   /* v242A thresholds (cellSpurs.c sets them) */
SPU_THREAD_LOCAL spu_laneprof_tls g_spu_lp;   /* v96a [LANEPROF] */

/* v102 SPU_DMA_FAST (spu_dma.h mfc_do_transfer_fast / mfc_submit): on unless SPU_DMA_FAST=0 or
 * any env the old path's probes act on is set (those keep the old path for the whole run). */
int g_spu_dma_fast = -1;
int g_spu_dma_fast_ab = 4;
int g_spu_dmastat_enabled = 0;
int spu_dma_fast_init(void)
{
    static const char* const dbg[] = {
        "SPU_DMA_WATCH", "SPU_DMA_RANGE", "SPU_DMA_LAX", "SPU_DMACHK", "SPU_GETHIST", "SPU_PUTHIST",
        "SPU_MFC_TRACE", "SPU_DMA_SKIP_DUMP", "SPU_STACKEA_WATCH", "SPU_DMATRACE_ALL", "SPU_DMATRACE",
        "SPU_DMATRACE_RAW", "YDKJ_DMA_IMG", "SPU_DUMP_GET", "SPU_DSP_IMAGE_EA", "LBP_SKIP_NULL_DMA",
        "SPU_OVL_DIAG", "SPU_GET_COHERENT", "SPU_SMC_WATCH", "SPU_LS_WATCH", "SPU_LOCKGUARD", "DEP_TRACE",
        "SPU_POISON_DMA", "SPU_CMDHIST", "SPU_WATCHEA", "SPU_WATCHLSA", "SPU_ROWCOV", "SPU_VRAMPC",
        "SPU_H2LSRC", "SPU_PUTEA", "SPU_CMDDUMP", "SPU_DUMP_OVL", 0 };
    int on = 1; const char* why = "";
    { const char* e = getenv("SPU_DMA_FAST"); if (e && *e == '0') { on = 0; why = " (SPU_DMA_FAST=0)"; } }
    for (int i = 0; on && dbg[i]; i++) { const char* v = getenv(dbg[i]); if (v && *v) { on = 0; why = dbg[i]; } }
    { const char* e = getenv("SPU_DMA_FAST_AB"); if (e && *e) g_spu_dma_fast_ab = atoi(e); }
    { const char* e = getenv("PS3_TELEM"); g_spu_dmastat_enabled = e && *e == '1'; }
    static volatile long s_logged = 0;
    if (__sync_bool_compare_and_swap(&s_logged, 0, 1))
        fprintf(stderr, "[SPU] v102 DMA fast path (no per-transfer probes, no POISON-DMA scan): %s%s%s; PS3_AB phase %d = old path\n",
                on ? "ON" : "off", on ? "" : " -- ", why, g_spu_dma_fast_ab);
    g_spu_dma_fast = on;
    return on;
}
/* v246C V246C_DMAPF (spu_dma.h): GET prefetch; 0/unset = old path. */
int g_v246c_dmapf = -1;
int g_v246c_dmapf_phase = -1;
int g_v246c_dmapf_d = 4;
SPU_THREAD_LOCAL v246c_pf_tls g_v246c_pf;
int v246c_dmapf_init(void)
{
    int f = 0, ph = -1, d = 4;
    { const char* e = getenv("V246C_DMAPF"); if (e && *e) f = atoi(e) & 3; }
    { const char* e = getenv("V246C_DMAPF_PHASE"); if (e && *e) ph = atoi(e) & 1; }
    { const char* e = getenv("V246C_DMAPF_D"); if (e && *e) { d = atoi(e); if (d < 1) d = 1; if (d > 16) d = 16; } }
    g_v246c_dmapf_phase = ph; g_v246c_dmapf_d = d;
    static volatile long s_logged = 0;
    if (__sync_bool_compare_and_swap(&s_logged, 0, 1))
        fprintf(stderr, "[v246C] DMA GET prefetch V246C_DMAPF=%d (1 list lookahead D=%d, 2 single-GET stride), A/B parity %d\n",
                f, d, ph);
    g_v246c_dmapf = f;
    return f;
}
/* [DMASTAT]: per-thread counters (spu_dma.h) folded into globals every 16k transfers; the thread
 * whose fold crosses a 10 s boundary prints. Fast path only. */
SPU_THREAD_LOCAL spu_dmastat_tls g_spu_dmastat;
static volatile long long s_ds[8];
static volatile long long s_ds_t0 = 0;
void spu_dmastat_flush(void)
{
    spu_dmastat_tls* t = &g_spu_dmastat;
    unsigned long long v[8] = { t->n_get, t->n_put, t->b_get, t->b_put, t->n_small, t->n_resv, t->n_list, 0 };
    for (int i = 0; i < 7; i++) __sync_fetch_and_add(&s_ds[i], (long long)v[i]);
    t->n_get = t->n_put = t->b_get = t->b_put = t->n_small = t->n_resv = t->n_list = 0;
    extern unsigned long long ps3_ms_now(void);
    long long now = (long long)ps3_ms_now(), t0 = s_ds_t0;
    if (!t0) { __sync_bool_compare_and_swap(&s_ds_t0, 0, now); return; }
    if (now - t0 < 10000 || !__sync_bool_compare_and_swap(&s_ds_t0, t0, now)) return;
    long long g[7];
    for (int i = 0; i < 7; i++) g[i] = __sync_fetch_and_and(&s_ds[i], 0);
    const double s = (now - t0) / 1000.0;
    fprintf(stderr, "[DMASTAT] %.0fs: %.0fk GET/s (%.0f MB/s, avg %.0f B), %.0fk PUT/s (%.0f MB/s, avg %.0f B), "
                    "%.0f%% <= 128 B, %.0fk PUT/s on reserved lines, %.1fk list cmds/s (v102 fast path)\n",
            s, g[0] / s / 1000.0, g[2] / s / 1048576.0, g[0] ? (double)g[2] / g[0] : 0.0,
            g[1] / s / 1000.0, g[3] / s / 1048576.0, g[1] ? (double)g[3] / g[1] : 0.0,
            (g[0] + g[1]) ? 100.0 * g[4] / (double)(g[0] + g[1]) : 0.0, g[5] / s / 1000.0, g[6] / s / 1000.0);
}
