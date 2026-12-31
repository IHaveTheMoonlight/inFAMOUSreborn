/*
 * ps3recomp - sys_interrupt HLE implementation
 *
 * Stub. Tags and interrupt threads are tracked but no real
 * interrupts fire. SPU interrupt use cases (SPURS, DMA completion)
 * are handled elsewhere.
 */

#include "sys_interrupt.h"
#include "../../runtime/ps3_log.h"          /* ps3_log_verbose: gate per-call trace logs */
#include <stdio.h>
#include <string.h>
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_read/vm_write: guest EA -> host */

#ifdef _MSC_VER
#  include <windows.h>
#  include <intrin.h>
#  define INTR_NOINLINE __declspec(noinline)
#  define INTR_LIKELY(x)   (x)
#  define INTR_UNLIKELY(x) (x)
#  define INTR_ALIGN64 __declspec(align(64))
static __forceinline u32 intr_load_rlx32(const volatile u32* p) { return *p; }
static __forceinline void intr_store_rlx32(volatile u32* p, u32 v) { *p = v; }
static __forceinline u32 intr_load_acq32(const volatile u32* p) {
    u32 v = *p;
    _ReadBarrier();
    return v;
}
static __forceinline u32 intr_fetch_and32(volatile u32* p, u32 v) {
    return (u32)InterlockedAnd((volatile LONG*)p, (LONG)v);
}
static __forceinline int intr_cas32(volatile u32* p, u32 expected, u32 desired, u32* prev) {
    const u32 old = (u32)InterlockedCompareExchange((volatile LONG*)p, (LONG)desired,
                                                    (LONG)expected);
    *prev = old;
    return old == expected;
}
#else
#  define INTR_NOINLINE __attribute__((noinline))
#  define INTR_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define INTR_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define INTR_ALIGN64 __attribute__((aligned(64)))
static inline u32 intr_load_rlx32(const volatile u32* p) {
    return __atomic_load_n(p, __ATOMIC_RELAXED);
}
static inline void intr_store_rlx32(volatile u32* p, u32 v) {
    __atomic_store_n(p, v, __ATOMIC_RELAXED);
}
static inline u32 intr_load_acq32(const volatile u32* p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
static inline u32 intr_fetch_and32(volatile u32* p, u32 v) {
    return __atomic_fetch_and(p, v, __ATOMIC_ACQ_REL);
}
static inline int intr_cas32(volatile u32* p, u32 expected, u32 desired, u32* prev) {
    u32 old = expected;
    /* Failure only refreshes the bitmap snapshot for retry; success carries
     * the release/acquire ordering for the claimed slot's state. */
    const int ok = __atomic_compare_exchange_n(p, &old, desired, 0,
                                               __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
    *prev = old;
    return ok;
}
#endif

static inline int intr_first_free_bit(u32 mask)
{
#if defined(_MSC_VER)
    unsigned long idx;
    if (!_BitScanForward(&idx, (unsigned long)mask)) return 32;
    return (int)idx;
#elif defined(__GNUC__) || defined(__clang__)
    return mask ? __builtin_ctz(mask) : 32;
#else
    if (!mask) return 32;
    int i = 0;
    while (!(mask & 1u)) { mask >>= 1; i++; }
    return i;
#endif
}

/* Internal state. In-use bits are tracked in bitmasks so allocation and
 * teardown avoid walking the slot tables and are atomic across host threads. */
#define INTR_THREAD_MASK ((1u << SYS_INTERRUPT_THREAD_MAX) - 1u)

typedef struct {
    u32 classId;
} IntTag;

typedef struct {
    sys_interrupt_tag_t tag;
    u64 intrthread;
    u64 arg;
} IntThread;

static IntTag s_tags[SYS_INTERRUPT_TAG_MAX];
static IntThread s_threads[SYS_INTERRUPT_THREAD_MAX];
static INTR_ALIGN64 u32 s_tag_inuse = 0;
static INTR_ALIGN64 u32 s_thread_inuse = 0;

/* Cache the verbose logging switch (one-time env/console probe). */
static INTR_ALIGN64 u32 s_intr_verbose = 0xFFFFFFFFu;

static INTR_NOINLINE int intr_verbose_init(void)
{
    int v = ps3_log_verbose() ? 1 : 0;
    intr_store_rlx32(&s_intr_verbose, (u32)v);
    return v;
}

static inline int intr_log_verbose(void)
{
    u32 v = intr_load_rlx32(&s_intr_verbose);
    if (INTR_UNLIKELY(v == 0xFFFFFFFFu))
        v = (u32)intr_verbose_init();
    return (int)v;
}

static INTR_NOINLINE void intr_log_tag_create(u32 classId)
{
    printf("[sys_interrupt] tag_create(class=%u)\n", classId);
}

static INTR_NOINLINE void intr_log_tag_destroy(sys_interrupt_tag_t tag)
{
    printf("[sys_interrupt] tag_destroy(%u)\n", tag);
}

static INTR_NOINLINE void intr_log_thread_establish(sys_interrupt_tag_t tag)
{
    printf("[sys_interrupt] thread_establish(tag=%u)\n", tag);
}

static INTR_NOINLINE void intr_log_thread_disestablish(sys_interrupt_thread_handle_t handle)
{
    printf("[sys_interrupt] thread_disestablish(%u)\n", handle);
}

/* Tags */

s32 sys_interrupt_tag_create(sys_interrupt_tag_t* tag, u32 intrtag, u32 classId)
{
    (void)intrtag;
    if (INTR_UNLIKELY(intr_log_verbose()))
        intr_log_tag_create(classId);

    if (!tag) return (s32)CELL_INTERRUPT_ERROR_INVAL;

    u32 mask = intr_load_rlx32(&s_tag_inuse);
    for (;;) {
        const u32 free_mask = ~mask;
        if (INTR_UNLIKELY(!free_mask))
            return (s32)CELL_INTERRUPT_ERROR_OVERFLOW;
        const int i = intr_first_free_bit(free_mask);
        const u32 bit = 1u << i;
        u32 prev;
        if (intr_cas32(&s_tag_inuse, mask, mask | bit, &prev)) {
            s_tags[i].classId = classId;
            vm_write32((u32)(uintptr_t)tag, (u32)i);
            return CELL_OK;
        }
        mask = prev;
    }
}

s32 sys_interrupt_tag_destroy(sys_interrupt_tag_t tag)
{
    if (INTR_UNLIKELY(intr_log_verbose()))
        intr_log_tag_destroy(tag);
    if (tag >= SYS_INTERRUPT_TAG_MAX)
        return (s32)CELL_INTERRUPT_ERROR_NOT_FOUND;

    const u32 bit = 1u << tag;
    const u32 old = intr_fetch_and32(&s_tag_inuse, ~bit);
    if (!(old & bit))
        return (s32)CELL_INTERRUPT_ERROR_NOT_FOUND;
    return CELL_OK;
}

/* Interrupt threads */

s32 sys_interrupt_thread_establish(sys_interrupt_thread_handle_t* handle,
                                     sys_interrupt_tag_t tag,
                                     u64 intrthread, u64 arg)
{
    if (INTR_UNLIKELY(intr_log_verbose()))
        intr_log_thread_establish(tag);

    if (!handle) return (s32)CELL_INTERRUPT_ERROR_INVAL;
    if (tag >= SYS_INTERRUPT_TAG_MAX ||
        !(intr_load_acq32(&s_tag_inuse) & (1u << tag)))
        return (s32)CELL_INTERRUPT_ERROR_NOT_FOUND;

    u32 mask = intr_load_rlx32(&s_thread_inuse);
    for (;;) {
        const u32 free_mask = ~mask & INTR_THREAD_MASK;
        if (INTR_UNLIKELY(!free_mask))
            return (s32)CELL_INTERRUPT_ERROR_OVERFLOW;
        const int i = intr_first_free_bit(free_mask);
        const u32 bit = 1u << i;
        u32 prev;
        if (intr_cas32(&s_thread_inuse, mask, mask | bit, &prev)) {
            s_threads[i].tag = tag;
            s_threads[i].intrthread = intrthread;
            s_threads[i].arg = arg;
            vm_write32((u32)(uintptr_t)handle, (u32)i);
            return CELL_OK;
        }
        mask = prev;
    }
}

s32 sys_interrupt_thread_disestablish(sys_interrupt_thread_handle_t handle)
{
    if (INTR_UNLIKELY(intr_log_verbose()))
        intr_log_thread_disestablish(handle);
    if (handle >= SYS_INTERRUPT_THREAD_MAX)
        return (s32)CELL_INTERRUPT_ERROR_NOT_FOUND;

    const u32 bit = 1u << handle;
    const u32 old = intr_fetch_and32(&s_thread_inuse, ~bit);
    if (!(old & bit))
        return (s32)CELL_INTERRUPT_ERROR_NOT_FOUND;
    return CELL_OK;
}

s32 sys_interrupt_thread_eoi(void)
{
    /* End of interrupt — no-op in HLE (leaf return keeps the hot EOI entry minimal). */
    return CELL_OK;
}
