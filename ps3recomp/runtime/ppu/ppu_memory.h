/*
 * ps3recomp - PPU memory access for recompiled code
 *
 * All PS3 memory is big-endian.  These functions translate a 32-bit PS3
 * virtual address to a host pointer via vm_base, then perform a load or
 * store with the appropriate byte swap.
 *
 * Atomic operations (lwarx/stwcx) are emulated with C11 atomics.
 */

#ifndef PPU_MEMORY_H
#define PPU_MEMORY_H

#include "../../include/ps3emu/endian.h"
#include "ppu_context.h"

#include <stdint.h>
#include <string.h>
#if !defined(__GNUC__) && !defined(__clang__) && !defined(_MSC_VER)
#  include <stdatomic.h>
#elif !defined(__cplusplus) && !defined(_MSC_VER)
#  include <stdatomic.h>
#elif defined(_MSC_VER) && !defined(__clang__) && !defined(__GNUC__)
#  include <intrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------------------
 * Base pointer -- set by the VM manager at startup.
 *
 * Host pointer to the beginning of the PS3 32-bit address space mapping.
 * All guest address translation is:  host_ptr = vm_base + guest_addr
 * -----------------------------------------------------------------------*/
extern uint8_t* vm_base;

/* ---------------------------------------------------------------------------
 * Address translation
 * -----------------------------------------------------------------------*/
/* Translate a guest pointer PARAMETER to a host pointer, preserving NULL.
 *
 * HLE entry points receive pointer arguments as raw 32-bit GUEST addresses
 * (ppu_hle.cpp passes the PPC register through untouched), so dereferencing
 * one directly hits whatever host address happens to share that number. That
 * is the most common bug in libs/ -- cellFsRead read an entire sound bank to
 * an untranslated address this way. Fifteen files had each pasted their own
 * copy of this macro; this is the one definition.
 *
 * NOTE this gives you a host pointer to BIG-ENDIAN memory. It is right for
 * byte buffers and for structs of u8, but a u32/u64/float field still needs
 * the vm_read and vm_write accessors below (or an explicit swap) -- the cast
 * alone does not fix endianness.
 */
#ifndef GUEST_PTR
#define GUEST_PTR(p, T) ((T)((p) ? (void*)(vm_base + (uint32_t)(uintptr_t)(p)) : (void*)0))
#endif

static PPU_FORCEINLINE void* vm_translate(uint32_t addr)
{
    return (void*)(vm_base + addr);
}

static PPU_FORCEINLINE uint8_t* vm_ptr8(uint32_t addr)  { return (uint8_t*)vm_translate(addr); }
static PPU_FORCEINLINE uint16_t* vm_ptr16(uint32_t addr) { return (uint16_t*)vm_translate(addr); }
static PPU_FORCEINLINE uint32_t* vm_ptr32(uint32_t addr) { return (uint32_t*)vm_translate(addr); }
static PPU_FORCEINLINE uint64_t* vm_ptr64(uint32_t addr) { return (uint64_t*)vm_translate(addr); }

/* ---------------------------------------------------------------------------
 * Loads -- read from big-endian guest memory, return host-endian value.
 * -----------------------------------------------------------------------*/
static PPU_FORCEINLINE uint8_t vm_read8(uint32_t addr)
{
    return *vm_ptr8(addr);
}

static PPU_FORCEINLINE uint16_t vm_read16(uint32_t addr)
{
    uint16_t raw;
    memcpy(&raw, vm_ptr8(addr), sizeof(raw));
    return ps3_bswap16(raw);
}

static PPU_FORCEINLINE uint32_t vm_read32(uint32_t addr)
{
    uint32_t raw;
    memcpy(&raw, vm_ptr8(addr), sizeof(raw));
    return ps3_bswap32(raw);
}

static PPU_FORCEINLINE uint64_t vm_read64(uint32_t addr)
{
    uint64_t raw;
    memcpy(&raw, vm_ptr8(addr), sizeof(raw));
    return ps3_bswap64(raw);
}

static PPU_FORCEINLINE float vm_read_f32(uint32_t addr)
{
    uint32_t raw;
    memcpy(&raw, vm_ptr8(addr), sizeof(raw));
    raw = ps3_bswap32(raw);
    float result;
    memcpy(&result, &raw, sizeof(result));
    return result;
}

static PPU_FORCEINLINE double vm_read_f64(uint32_t addr)
{
    uint64_t raw;
    memcpy(&raw, vm_ptr8(addr), sizeof(raw));
    raw = ps3_bswap64(raw);
    double result;
    memcpy(&result, &raw, sizeof(result));
    return result;
}

/* ---------------------------------------------------------------------------
 * Stores -- write host-endian value into big-endian guest memory.
 * -----------------------------------------------------------------------*/
/* PPU reservation: a plain store to a reserved word must break other threads'
 * reservations (real-PPC granule semantics). g_resv_store_active gates it so the
 * default path is one predictable branch. Defined in ppu_loader.cpp. */
#ifdef __cplusplus
extern "C" {
#endif
extern int  g_resv_store_active;
void        ppu_resv_break_store(uint64_t ea);

/* PPU <-> SPU lock-line coherence (runtime/spu/spu_coherency.c). A PPU store to
 * a 128-byte line an SPU has reserved with GETLLAR has to serialize through the
 * SPU lock-line lock -- otherwise it can land inside a PUTLLC's compare and be
 * written straight back over -- and has to raise SPU_EVENT_LR, which is how an
 * SPURS idle service parked in `rdch SPU_RdEventStat` learns work was posted.
 * Declared here rather than pulling spu_coherency.h into every HLE module.
 *
 * spu_coh_is_reserved is a load of a global that stays zero until an SPU
 * reserves its first line, so the ordinary store pays one predictable branch.
 * The inline writers below read that bitmap directly instead of calling across
 * TUs (the call forced every HLE/lib store to spill its argument registers);
 * on ELF the symbols are weak so stand-alone tests that only stub
 * spu_coh_is_reserved still link and fall back to the exact slow path. */
int         spu_coh_is_reserved(uint32_t addr);
void        spu_lockline_lock(void);
void        spu_lockline_unlock(void);
void        spu_coh_notify_write(uint32_t addr);
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
extern unsigned char s_coh_bitmap[];
#if !defined(SPU_COHERENCY_H)
/* Give s_coh_armed a weak definition in every TU instead of a weak unresolved
 * reference.  The strong definition in spu_coherency.c overrides it; a
 * stand-alone test that stubs only spu_coh_is_reserved gets the sentinel -1,
 * which routes the probes below back to that stub exactly as the old
 * "address == 0" fallback did -- without a GOT address load and null test on
 * every PPU store in the normal build.  spu_coherency.c never stores a
 * negative value (0 = idle, 1 = armed). */
__attribute__((weak)) volatile int s_coh_armed = -1;
/* Not compiled into spu_coherency.c itself: keep the definitions strong there. */
#pragma weak s_coh_bitmap
#else
extern volatile int s_coh_armed;
#endif
#endif
#ifdef __cplusplus
}
#endif

#ifndef PPU_MEM_UNLIKELY
#if defined(__clang__) || defined(__GNUC__)
#define PPU_MEM_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define PPU_MEM_UNLIKELY(x) (x)
#endif
#endif

#ifndef PPU_MEM_NOINLINE
#if defined(__clang__) || defined(__GNUC__)
#define PPU_MEM_NOINLINE __attribute__((noinline, cold))
#elif defined(_MSC_VER)
#define PPU_MEM_NOINLINE __declspec(noinline)
#else
#define PPU_MEM_NOINLINE
#endif
#endif

#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
/* Bitmap bit for `addr`'s 128-byte line; requires the weak symbols to be
 * present (checked by callers) and the armed gate to be on. */
static PPU_FORCEINLINE int ppu_mem_coh_bit_(uint32_t addr)
{
    uint32_t line = addr >> 7;
    return (int)((__atomic_load_n(&s_coh_bitmap[line >> 3], __ATOMIC_RELAXED)
                  >> (line & 7u)) & 1u);
}
#endif

/* Inline SPU reservation bitmap probe (exact).  Falls back to the exported
 * spu_coh_is_reserved() when the bitmap symbols are not linked (weak ELF
 * build, e.g. a unit test with a stub).  Kept force-inline so the ordinary
 * store is a load + branch instead of a cross-TU call. */
static PPU_FORCEINLINE int ppu_mem_coh_is_(uint32_t addr)
{
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
    int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    /* Armed is 1 for essentially the whole run; fold the idle and weak-sentinel
     * exits into one predicted-not-taken branch on the hot path. */
    if (PPU_MEM_UNLIKELY(armed <= 0)) {
#if !defined(SPU_COHERENCY_H)
        if (PPU_MEM_UNLIKELY(armed < 0))   /* weak sentinel: no spu_coherency linked */
            return spu_coh_is_reserved(addr);
#endif
        return 0;
    }
    return ppu_mem_coh_bit_(addr);
#else
    return spu_coh_is_reserved(addr);
#endif
}

/* Same probe for single-store gates whose slow path rechecks the exact
 * condition.  Returning 1 when the weak bitmap symbols are absent simply
 * routes the store through that exact slow path, so the inline fast path
 * needs no fallback call (and therefore no argument spills on Clang). */
static PPU_FORCEINLINE int ppu_mem_coh_maybe_(uint32_t addr)
{
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
    int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (PPU_MEM_UNLIKELY(armed <= 0)) {
#if !defined(SPU_COHERENCY_H)
        if (PPU_MEM_UNLIKELY(armed < 0))   /* weak sentinel: fall back to exact slow path */
            return 1;
#endif
        return 0;
    }
    return ppu_mem_coh_bit_(addr);
#else
    return spu_coh_is_reserved(addr);
#endif
}

/* Per-line probe for block paths after an armed/fallback decision is already
 * known, or for notify loops where the first line is guaranteed reserved. */
static PPU_FORCEINLINE int ppu_mem_coh_line_direct_(uint32_t addr)
{
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
#if !defined(SPU_COHERENCY_H)
    if (PPU_MEM_UNLIKELY(__atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED) < 0))
        return spu_coh_is_reserved(addr);
#endif
    return ppu_mem_coh_bit_(addr);
#else
    return spu_coh_is_reserved(addr);
#endif
}

#define VM_WRITE_COH(addr, src, n)                                            \
    do {                                                                      \
        if (PPU_MEM_UNLIKELY(ppu_mem_coh_is_((uint32_t)(addr)))) {             \
            spu_lockline_lock();                                              \
            memcpy(vm_ptr8((uint32_t)(addr)), (src), (n));                    \
            spu_coh_notify_write((uint32_t)(addr));                           \
            spu_lockline_unlock();                                            \
        } else {                                                              \
            memcpy(vm_ptr8((uint32_t)(addr)), (src), (n));                    \
        }                                                                     \
    } while (0)

/* ---------------------------------------------------------------------------
 * Write-watch hook for the INLINE writers.
 *
 * PPU_WWATCH (ppu_loader.cpp) logs stores to a watched address along with the guest
 * function responsible. Recompiled guest code calls the extern vm_write* family
 * there, so it is covered -- but everything in libs/ uses the inline family
 * below, and those stores were invisible to it. That makes "nothing writes this
 * address" a claim the watch cannot actually support, which is exactly the sort
 * of thing worth not being wrong about: an HLE writing a zero looks identical
 * to nobody writing at all.
 *
 * Cost is two compares against a pair that stay 0 unless PPU_WWATCH is set, on the
 * HLE path only -- guest stores never reach here.
 * -----------------------------------------------------------------------*/
extern uint32_t g_ww_lo, g_ww_hi;
void ps3_ww_report_inline(uint32_t addr, uint64_t val, int width);

#define PS3_WW_CHECK(a, v, w)                                                 \
    do {                                                                      \
        if (PPU_MEM_UNLIKELY(g_ww_hi != 0u)) {                                \
            uint32_t _ww_a = (uint32_t)(a);                                   \
            if (_ww_a >= g_ww_lo && _ww_a < g_ww_hi)                          \
                ps3_ww_report_inline(_ww_a, (uint64_t)(v), (w));              \
        }                                                                     \
    } while (0)

/* Cold path of the inline writers: write-watch, SPU lock-line coherence and,
 * for 32/64-bit stores, the PPU reservation break.  Kept out of line so the
 * inline fast path is just its gates plus the plain store.  The gates
 * short-circuit cheap globals first so the cross-TU coherence check is skipped
 * entirely while a diagnostic watch or reservation mode is active. */
static PPU_MEM_NOINLINE void vm_write8_slow_(uint32_t addr, uint8_t val)
{
    PS3_WW_CHECK(addr, val, 1);
    if (PPU_MEM_UNLIKELY(spu_coh_is_reserved(addr))) {
        spu_lockline_lock();
        *vm_ptr8(addr) = val;
        spu_coh_notify_write(addr);
        spu_lockline_unlock();
    } else {
        *vm_ptr8(addr) = val;
    }
}

static PPU_MEM_NOINLINE void vm_write16_slow_(uint32_t addr, uint16_t val)
{
    PS3_WW_CHECK(addr, val, 2);
    uint16_t raw = ps3_bswap16(val);
    if (PPU_MEM_UNLIKELY(spu_coh_is_reserved(addr))) {
        spu_lockline_lock();
        memcpy(vm_ptr8(addr), &raw, sizeof(raw));
        spu_coh_notify_write(addr);
        spu_lockline_unlock();
    } else {
        memcpy(vm_ptr8(addr), &raw, sizeof(raw));
    }
}

static PPU_MEM_NOINLINE void vm_write32_slow_(uint32_t addr, uint32_t val)
{
    PS3_WW_CHECK(addr, val, 4);
    uint32_t raw = ps3_bswap32(val);
    if (PPU_MEM_UNLIKELY(spu_coh_is_reserved(addr))) {
        spu_lockline_lock();
        memcpy(vm_ptr8(addr), &raw, sizeof(raw));
        spu_coh_notify_write(addr);
        spu_lockline_unlock();
    } else {
        memcpy(vm_ptr8(addr), &raw, sizeof(raw));
    }
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0))
        ppu_resv_break_store(addr);
}

static PPU_MEM_NOINLINE void vm_write64_slow_(uint32_t addr, uint64_t val)
{
    PS3_WW_CHECK(addr, val, 8);
    uint64_t raw = ps3_bswap64(val);
    if (PPU_MEM_UNLIKELY(spu_coh_is_reserved(addr))) {
        spu_lockline_lock();
        memcpy(vm_ptr8(addr), &raw, sizeof(raw));
        spu_coh_notify_write(addr);
        spu_lockline_unlock();
    } else {
        memcpy(vm_ptr8(addr), &raw, sizeof(raw));
    }
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0))
        ppu_resv_break_store(addr);
}

static PPU_FORCEINLINE void vm_write8(uint32_t addr, uint8_t val)
{
    if (PPU_MEM_UNLIKELY(g_ww_hi != 0u || ppu_mem_coh_maybe_(addr))) {
        vm_write8_slow_(addr, val);
        return;
    }
    *vm_ptr8(addr) = val;
}

static PPU_FORCEINLINE void vm_write16(uint32_t addr, uint16_t val)
{
    if (PPU_MEM_UNLIKELY(g_ww_hi != 0u || ppu_mem_coh_maybe_(addr))) {
        vm_write16_slow_(addr, val);
        return;
    }
    uint16_t raw = ps3_bswap16(val);
    memcpy(vm_ptr8(addr), &raw, sizeof(raw));
}

static PPU_FORCEINLINE void vm_write32(uint32_t addr, uint32_t val)
{
    if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u ||
                         ppu_mem_coh_maybe_(addr))) {
        vm_write32_slow_(addr, val);
        return;
    }
    uint32_t raw = ps3_bswap32(val);
    memcpy(vm_ptr8(addr), &raw, sizeof(raw));
}

static PPU_FORCEINLINE void vm_write64(uint32_t addr, uint64_t val)
{
    if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u ||
                         ppu_mem_coh_maybe_(addr))) {
        vm_write64_slow_(addr, val);
        return;
    }
    uint64_t raw = ps3_bswap64(val);
    memcpy(vm_ptr8(addr), &raw, sizeof(raw));
}

static PPU_FORCEINLINE void vm_write_f32(uint32_t addr, float val)
{
    uint32_t tmp;
    memcpy(&tmp, &val, sizeof(tmp));
    vm_write32(addr, tmp);
}

static PPU_FORCEINLINE void vm_write_f64(uint32_t addr, double val)
{
    uint64_t tmp;
    memcpy(&tmp, &val, sizeof(tmp));
    vm_write64(addr, tmp);
}

/* ---------------------------------------------------------------------------
 * Block copies (for string / bulk data movement)
 * -----------------------------------------------------------------------*/
static PPU_FORCEINLINE void vm_memcpy_from(void* host_dst, uint32_t guest_src, size_t len)
{
    memcpy(host_dst, vm_ptr8(guest_src), len);
}

/* A block store is a store to every 128-byte line it touches, so it breaks
 * an SPU reservation on any of them the same way vm_write32 does on one:
 * under the lock-line lock, with the lost-reservation event raised per line.
 * Only the lines that are reserved are notified, and a block that touches
 * none takes the plain path. */
static PPU_FORCEINLINE int vm_block_first_reserved(uint32_t guest_dst, size_t len, uint32_t* first_hit)
{
    if (len == 0) return 0;
    uint32_t first = guest_dst & ~127u;
    uint32_t last  = (uint32_t)(guest_dst + (len - 1)) & ~127u;
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
    /* Check the armed gate once instead of once per line: a multi-line copy
     * in the common SPU-idle case exits without touching the bitmap, and the
     * armed case skips the volatile reload (which cannot be CSE'd) per line. */
    int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (PPU_MEM_UNLIKELY(armed <= 0)) {
#if !defined(SPU_COHERENCY_H)
        if (PPU_MEM_UNLIKELY(armed < 0)) {
            for (uint32_t line = first; ; line += 128u) {
                if (PPU_MEM_UNLIKELY(spu_coh_is_reserved(line))) {
                    if (first_hit) *first_hit = line;
                    return 1;
                }
                if (line == last) break;
            }
            return 0;
        }
#endif
        return 0;
    }
    for (uint32_t line = first; ; line += 128u) {
        if (PPU_MEM_UNLIKELY(ppu_mem_coh_bit_(line))) {
            if (first_hit) *first_hit = line;
            return 1;
        }
        if (line == last) break;
    }
    return 0;
#else
    for (uint32_t line = first; ; line += 128u) {
        if (PPU_MEM_UNLIKELY(spu_coh_is_reserved(line))) {
            if (first_hit) *first_hit = line;
            return 1;
        }
        if (line == last) break;
    }
    return 0;
#endif
}

static PPU_FORCEINLINE int vm_block_reserved(uint32_t guest_dst, size_t len)
{
    return vm_block_first_reserved(guest_dst, len, NULL);
}

static PPU_FORCEINLINE void vm_block_notify_from(uint32_t first_hit, uint32_t guest_dst, size_t len)
{
    uint32_t last = (uint32_t)(guest_dst + (len - 1)) & ~127u;
    /* Lines are marked and never unmarked, so first_hit is guaranteed reserved. */
    spu_coh_notify_write(first_hit);
    if (first_hit == last) return;
    for (uint32_t line = first_hit + 128u; ; line += 128u) {
        if (PPU_MEM_UNLIKELY(ppu_mem_coh_line_direct_(line))) spu_coh_notify_write(line);
        if (line == last) break;
    }
}

static PPU_FORCEINLINE void vm_block_notify(uint32_t guest_dst, size_t len)
{
    uint32_t first = guest_dst & ~127u;
    uint32_t last  = (uint32_t)(guest_dst + (len - 1)) & ~127u;
    for (uint32_t line = first; ; line += 128u) {
        if (PPU_MEM_UNLIKELY(ppu_mem_coh_line_direct_(line))) spu_coh_notify_write(line);
        if (line == last) break;
    }
}

static PPU_MEM_NOINLINE void vm_memcpy_to_reserved_(uint32_t guest_dst, const void* host_src,
                                                   size_t len, uint32_t first_hit)
{
    spu_lockline_lock();
    memcpy(vm_ptr8(guest_dst), host_src, len);
    vm_block_notify_from(first_hit, guest_dst, len);
    spu_lockline_unlock();
}

static PPU_MEM_NOINLINE void vm_memset_reserved_(uint32_t guest_dst, int val,
                                                 size_t len, uint32_t first_hit)
{
    spu_lockline_lock();
    memset(vm_ptr8(guest_dst), val, len);
    vm_block_notify_from(first_hit, guest_dst, len);
    spu_lockline_unlock();
}

static PPU_FORCEINLINE void vm_memcpy_to(uint32_t guest_dst, const void* host_src, size_t len)
{
    if (len == 0) return;   /* empty block: skip the libc tail call */
    uint32_t first_hit = 0;
    if (PPU_MEM_UNLIKELY(vm_block_first_reserved(guest_dst, len, &first_hit))) {
        vm_memcpy_to_reserved_(guest_dst, host_src, len, first_hit);
        return;
    }
    memcpy(vm_ptr8(guest_dst), host_src, len);
}

static PPU_FORCEINLINE void vm_memset(uint32_t guest_dst, int val, size_t len)
{
    if (len == 0) return;   /* empty block: skip the libc tail call */
    uint32_t first_hit = 0;
    if (PPU_MEM_UNLIKELY(vm_block_first_reserved(guest_dst, len, &first_hit))) {
        vm_memset_reserved_(guest_dst, val, len, first_hit);
        return;
    }
    memset(vm_ptr8(guest_dst), val, len);
}

/* ---------------------------------------------------------------------------
 * Atomic operations -- lwarx / stwcx emulation
 *
 * PowerPC reservation-based atomics:
 *   lwarx  rD, rA, rB   -- Load word and reserve (sets reservation)
 *   stwcx. rS, rA, rB   -- Store word conditional (clears reservation)
 *                           Sets CR0 EQ bit on success.
 *
 * We emulate this using portable atomic compare-and-swap on the host
 * (__atomic_* on GCC/Clang for both C and C++, _Interlocked* on MSVC, C11 otherwise).
 * -----------------------------------------------------------------------*/

static PPU_FORCEINLINE uint32_t ppu_mem_atomic_load32_acq_(uint32_t* p)
{
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#elif defined(_MSC_VER)
    return (uint32_t)_InterlockedOr((volatile long*)p, 0);
#else
    return atomic_load_explicit((_Atomic(uint32_t)*)p, memory_order_acquire);
#endif
}

static PPU_FORCEINLINE uint64_t ppu_mem_atomic_load64_acq_(uint64_t* p)
{
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#elif defined(_MSC_VER) && defined(_M_X64)
    return (uint64_t)_InterlockedOr64((volatile __int64*)p, 0);
#else
    return atomic_load_explicit((_Atomic(uint64_t)*)p, memory_order_acquire);
#endif
}

static PPU_FORCEINLINE int ppu_mem_atomic_cas32_(uint32_t* p, uint32_t* expected, uint32_t desired)
{
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_compare_exchange_n(p, expected, desired, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
#elif defined(_MSC_VER)
    uint32_t exp = *expected;
    uint32_t prev = (uint32_t)_InterlockedCompareExchange((volatile long*)p, (long)desired, (long)exp);
    *expected = prev;
    return prev == exp;
#else
    return atomic_compare_exchange_strong_explicit(
        (_Atomic(uint32_t)*)p, expected, desired,
        memory_order_acq_rel, memory_order_acquire);
#endif
}

static PPU_FORCEINLINE int ppu_mem_atomic_cas64_(uint64_t* p, uint64_t* expected, uint64_t desired)
{
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_compare_exchange_n(p, expected, desired, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
#elif defined(_MSC_VER) && defined(_M_X64)
    uint64_t exp = *expected;
    uint64_t prev = (uint64_t)_InterlockedCompareExchange64((volatile __int64*)p, (__int64)desired, (__int64)exp);
    *expected = prev;
    return prev == exp;
#else
    return atomic_compare_exchange_strong_explicit(
        (_Atomic(uint64_t)*)p, expected, desired,
        memory_order_acq_rel, memory_order_acquire);
#endif
}

/* Coherent store-conditional commits run on an SPU-reserved line: rare, so
 * keep the lock-line serialization out of line and out of the hot stwcx body. */
static PPU_MEM_NOINLINE int ppu_mem_cas32_coh_(uint32_t* atom, uint32_t expected,
                                                uint32_t desired, uint32_t addr)
{
    spu_lockline_lock();
    int ok = ppu_mem_atomic_cas32_(atom, &expected, desired);
    if (ok) spu_coh_notify_write(addr);
    spu_lockline_unlock();
    return ok;
}

static PPU_MEM_NOINLINE int ppu_mem_cas64_coh_(uint64_t* atom, uint64_t expected,
                                                uint64_t desired, uint32_t addr)
{
    spu_lockline_lock();
    int ok = ppu_mem_atomic_cas64_(atom, &expected, desired);
    if (ok) spu_coh_notify_write(addr);
    spu_lockline_unlock();
    return ok;
}

static PPU_FORCEINLINE void ppu_mem_cr0_eq_so_(ppu_context* ctx, int eq)
{
    uint32_t cr0 = ((uint32_t)(eq != 0) << 1) | ((ctx->xer >> 31) & 1u);
    ctx->cr = (ctx->cr & 0x0FFFFFFFu) | (cr0 << 28);
}

static PPU_FORCEINLINE uint32_t ppu_lwarx(ppu_context* ctx, uint32_t addr)
{
    uint32_t raw = ppu_mem_atomic_load32_acq_(vm_ptr32(addr));

    ctx->reserve_addr  = addr;
    ctx->reserve_value = raw;
    ctx->reserve_valid = 1;

    return ps3_bswap32(raw);
}

static PPU_FORCEINLINE int ppu_stwcx(ppu_context* ctx, uint32_t addr, uint32_t val)
{
    if (PPU_MEM_UNLIKELY(!ctx->reserve_valid || ctx->reserve_addr != addr)) {
        /* No reservation or address mismatch -- fail */
        ppu_mem_cr0_eq_so_(ctx, 0);
        ctx->reserve_valid = 0;
        return 0;
    }

    uint32_t expected = (uint32_t)ctx->reserve_value;
    uint32_t desired  = ps3_bswap32(val);
    uint32_t* atom = vm_ptr32(addr);

    /* On a line an SPU has reserved, commit under the lock-line lock and notify
     * -- the same serialization the coherent stores above use, so a PPU commit
     * can never land inside an SPU PUTLLC's compare/commit window (nor the
     * reverse), and the reserving SPU gets its lost-reservation event. */
    int ok;
    if (PPU_MEM_UNLIKELY(ppu_mem_coh_is_(addr))) {
        ok = ppu_mem_cas32_coh_(atom, expected, desired, addr);
    } else {
        ok = ppu_mem_atomic_cas32_(atom, &expected, desired);
    }

    ctx->reserve_valid = 0;
    ppu_mem_cr0_eq_so_(ctx, ok);
    return ok;
}

/* 64-bit variants: ldarx / stdcx. */
static PPU_FORCEINLINE uint64_t ppu_ldarx(ppu_context* ctx, uint32_t addr)
{
    uint64_t raw = ppu_mem_atomic_load64_acq_(vm_ptr64(addr));

    ctx->reserve_addr  = addr;
    ctx->reserve_value = raw;
    ctx->reserve_valid = 1;

    return ps3_bswap64(raw);
}

static PPU_FORCEINLINE int ppu_stdcx(ppu_context* ctx, uint32_t addr, uint64_t val)
{
    if (PPU_MEM_UNLIKELY(!ctx->reserve_valid || ctx->reserve_addr != addr)) {
        ppu_mem_cr0_eq_so_(ctx, 0);
        ctx->reserve_valid = 0;
        return 0;
    }

    uint64_t expected = ctx->reserve_value;
    uint64_t desired  = ps3_bswap64(val);
    uint64_t* atom = vm_ptr64(addr);

    int ok;
    if (PPU_MEM_UNLIKELY(ppu_mem_coh_is_(addr))) {
        ok = ppu_mem_cas64_coh_(atom, expected, desired, addr);
    } else {
        ok = ppu_mem_atomic_cas64_(atom, &expected, desired);
    }

    ctx->reserve_valid = 0;
    ppu_mem_cr0_eq_so_(ctx, ok);
    return ok;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* PPU_MEMORY_H */
