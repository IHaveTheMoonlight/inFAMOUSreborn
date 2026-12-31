/* ppu_memory_v243.h -- v243A lean guest accessors for the lifted PPU code (2026-10-20).
 * Included ONLY by TUs rewritten by ps3recomp/tools/ppu_memacc_v243.py (CMake PORT_PPU_MEMLEAN=AB), right after
 * ppu_recomp.h. Nothing else includes it, so with the option OFF no file changes and nothing recompiles. */
#pragma once
/* ---- v243A: lean guest accessors (guest memory model) ------------------------------------------------
 * Used ONLY by lifted functions compiled inside V243A_LEAN_BEGIN / V243A_LEAN_END (twins made by
 * ps3recomp/tools/ppu_memacc_v243.py), and those run only while g_v243a_sel says so: the dispatcher picks the lean
 * copy only after v243a_lean_try() (spu_coherency.c) has verified that the runtime is in the STANDARD fast mode,
 * i.e. the v96b limits of this header have exactly these values and can no longer change:
 *   g_ppu_ld_lim = ~0 (ppu_vm_size 0: the whole 4 GB + guard is reserved), g_ppu_ld32_lim = 0xE0000000,
 *   g_ppu_st_lim2 = g_ppu_vst_lim2 = 0xFFFFF000, g_ppu_st32_lim2 = 0xDFFFF000, PS3_NULL_SWEEP unset.
 * Under those values the old inline predicates reduce to:
 *   ld8/16/64: always inline (no test at all)          ld32: x <= 0xDFFFFFFC && x != INJECT+0x2008 (immediates)
 *   st8/16/64/stvx: 0x1000 <= x <= 0xFFFFFFF8 (stvx: aligned x <= 0xFFFFFFF0) && no SPU reservation on x's line
 *   st32: 0x1000 <= x <= 0xDFFFFFFC && x != INJECT+0x2000 && no reservation
 * The store tests are folded into ONE byte per 128-byte guest line, g_v243a_stflag[x >> 7]:
 *   bit0 = an SPU reserved the line (mirror of s_coh_bitmap, set by spu_coh_reserve / the enable scan),
 *   bit1 = out of line for every store width (lines 0..31 = null page, the last line = 4 GB wrap),
 *   bit2 = out of line for 32-bit stores (lines >= 0xE0000000, the line of 0xDFFFFFFC, the GCM FIFO-put line).
 * Every address the old predicate sends out of line is flagged; some extra in-range addresses (rest of the flagged
 * lines) go out of line too, where vm_write* in VM_FAST mode does exactly the plain store -> identical results.
 * The store into the guest is the same movbe; the slow call is the same ppu_slow_* / vm_write* call. */
#ifdef __cplusplus
extern "C" {
#endif
extern unsigned char g_v243a_stflag[];
extern volatile int  g_v243a_sel;      /* -1 pending, 0 old code, 1 lean in even PS3_AB phases, 2 odd, 3 always */
void v243a_lean_try(void);
extern volatile int  g_ab_phase;     /* ppu_loader.cpp: PS3_AB phase counter */
#ifdef __cplusplus
}
#endif
#if defined(__cplusplus)
#ifndef PPU_V16_TMP_DEFINED
#define PPU_V16_TMP_DEFINED
struct alignas(16) ppu__v16_tmp { uint64_t lo, hi; };
typedef struct ppu__v16_tmp ppu__v16_tmp_t;
#endif
#elif !defined(PPU_V16_TMP_DEFINED)
#define PPU_V16_TMP_DEFINED
#if defined(_MSC_VER)
typedef __declspec(align(16)) struct ppu__v16_tmp { uint64_t lo, hi; } ppu__v16_tmp_t;
#else
typedef struct ppu__v16_tmp { uint64_t lo, hi; } __attribute__((aligned(16))) ppu__v16_tmp_t;
#endif
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#include <stdlib.h>
#define PPU_V243_BSWAP16(v) _byteswap_ushort((uint16_t)(v))
#define PPU_V243_BSWAP32(v) _byteswap_ulong((uint32_t)(v))
#define PPU_V243_BSWAP64(v) _byteswap_uint64((uint64_t)(v))
#define PPU_V243_LIKELY(x)  (x)
#define PPU_V243_RESTRICT   __restrict
#else
#define PPU_V243_BSWAP16(v) __builtin_bswap16((uint16_t)(v))
#define PPU_V243_BSWAP32(v) __builtin_bswap32((uint32_t)(v))
#define PPU_V243_BSWAP64(v) __builtin_bswap64((uint64_t)(v))
#define PPU_V243_LIKELY(x)  __builtin_expect(!!(x), 1)
#define PPU_V243_RESTRICT   __restrict__
#endif
/* Keep every lean accessor inlined so string store flag loads can CSE across
 * consecutive accesses to the same 128-byte line in the large lifted TUs. */
#ifndef PPU_V243_FORCEINLINE
#  if defined(_MSC_VER)
#    define PPU_V243_FORCEINLINE __forceinline
#  elif defined(__GNUC__) || defined(__clang__)
#    define PPU_V243_FORCEINLINE inline __attribute__((always_inline))
#  else
#    define PPU_V243_FORCEINLINE inline
#  endif
#endif
#ifndef PPU_V243_NOINLINE
#  if defined(_MSC_VER)
#    define PPU_V243_NOINLINE __declspec(noinline)
#  elif defined(__GNUC__) || defined(__clang__)
#    define PPU_V243_NOINLINE __attribute__((noinline, cold))
#  else
#    define PPU_V243_NOINLINE
#  endif
#endif
static PPU_V243_FORCEINLINE int ppu__v243a_pick(void) {
    int s = g_v243a_sel;
    if (PPU_V243_LIKELY(s == 3)) return 1;   /* default: lean always, no g_ab_phase load */
    /* s in {1,2} selects the even/odd phase twin; every other value is off
     * (-1/0) or invalid.  The unsigned range test folds the old s>0 guard
     * into the phase-api compare and avoids a second branch. */
    uint32_t k = (uint32_t)(s - 1);
    return k < 2u && (((uint32_t)g_ab_phase ^ k) & 1u) == 0u;
}
#define V243A_PICK() ppu__v243a_pick()
static PPU_V243_FORCEINLINE uint8_t ppu__ld8L(uint8_t* b, uint32_t x) { return b[x]; }
static PPU_V243_FORCEINLINE uint16_t ppu__ld16L(uint8_t* b, uint32_t x) { uint16_t v; memcpy(&v, b + x, 2); return PPU_V243_BSWAP16(v); }
static PPU_V243_FORCEINLINE uint32_t ppu__ld32L(uint8_t* b, uint32_t x) {
    if (PPU_V243_LIKELY(x <= 0xDFFFFFFCu && x != PPU_INJECT_BASE_C + 0x2008u)) {
        uint32_t v; memcpy(&v, b + x, 4); return PPU_V243_BSWAP32(v); }
    return PPU_SLOW_R(32, x);
}
static PPU_V243_FORCEINLINE uint64_t ppu__ld64L(uint8_t* b, uint32_t x) { uint64_t v; memcpy(&v, b + x, 8); return PPU_V243_BSWAP64(v); }
/* Marking b restrict lets consecutive stores to the same 128-byte guest line CSE
 * g_v243a_stflag[x >> 7] instead of treating guest-RAM stores as potentially aliasing the flag table. */
static PPU_V243_FORCEINLINE void ppu__st8L(uint8_t* PPU_V243_RESTRICT b, uint32_t x, uint8_t v) {
    if (PPU_V243_LIKELY(!(g_v243a_stflag[x >> 7] & 3u))) { b[x] = v; return; }
    PPU_SLOW_W(8, x, v);
}
static PPU_V243_FORCEINLINE void ppu__st16L(uint8_t* PPU_V243_RESTRICT b, uint32_t x, uint16_t v) {
    if (PPU_V243_LIKELY(!(g_v243a_stflag[x >> 7] & 3u))) { uint16_t w = PPU_V243_BSWAP16(v); memcpy(b + x, &w, 2); return; }
    PPU_SLOW_W(16, x, v);
}
static PPU_V243_FORCEINLINE void ppu__st32L(uint8_t* PPU_V243_RESTRICT b, uint32_t x, uint32_t v) {
    if (PPU_V243_LIKELY(!(g_v243a_stflag[x >> 7] & 7u))) { uint32_t w = PPU_V243_BSWAP32(v); memcpy(b + x, &w, 4); return; }
    PPU_SLOW_W(32, x, v);
}
static PPU_V243_FORCEINLINE void ppu__st64L(uint8_t* PPU_V243_RESTRICT b, uint32_t x, uint64_t v) {
    if (PPU_V243_LIKELY(!(g_v243a_stflag[x >> 7] & 3u))) { uint64_t w = PPU_V243_BSWAP64(v); memcpy(b + x, &w, 8); return; }
    PPU_SLOW_W(64, x, v);
}
/* Out-of-line cold half of stvx16: owns the 16-byte staging copy so neither the
 * local buffer nor a stack-protector canary is materialised in the caller (the
 * hot path then has no stack frame at all).  The two 64-bit halves are passed by
 * value and preserve the raw source bytes on every host endianness. */
static PPU_V243_NOINLINE void ppu__stvx16L_slow_(uint32_t x, uint64_t lo, uint64_t hi) {
    ppu__v16_tmp_t tmp;
    tmp.lo = lo;
    tmp.hi = hi;
    PPU_SLOW_STVX(x, &tmp);
}
static PPU_V243_FORCEINLINE void ppu__stvx16L(uint8_t* PPU_V243_RESTRICT b, uint32_t ea, const void* src) {
    uint32_t x = ea & ~0xFu;
    if (PPU_V243_LIKELY(!(g_v243a_stflag[x >> 7] & 3u))) { memcpy(b + x, src, 16); return; }
    uint64_t lo, hi;
    memcpy(&lo, src, 8);
    memcpy(&hi, (const uint8_t*)src + 8, 8);
    ppu__stvx16L_slow_(x, lo, hi);
}
/* ---- end v243A block ---- */
