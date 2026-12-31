/*
 * ps3recomp - sys_vm virtual memory syscalls (implementation)
 *
 * sys_vm gives a process a demand-paged virtual region backed by a smaller
 * physical commitment (vsize virtual / psize physical, paged by the OS).
 * Our guest space is one flat host reservation, so committing the whole
 * vsize satisfies the contract exactly: every page is always resident and
 * the paging-control syscalls (touch/lock/flush/...) are trivially done.
 *
 * Call contract verified against the Yakuza EBOOT itself (func_00072510):
 *   r3 = vsize   (the game rounds it up to a 32 MB multiple first)
 *   r4 = psize   (the game rounds it up to a 64 KB multiple first)
 *   r5 = cid     (memory container, 0xFFFFFFFF = none)
 *   r6 = flag    (page size: SYS_MEMORY_PAGE_SIZE_64K = 0x200)
 *   r7 = policy  (1 = auto recommended)
 *   r8 = guest u32* that receives the mapped base address
 * The game reads the u32 back, passes it to sys_vm_touch (306) and uses it
 * as a heap arena base. RPCS3's sys_vm.cpp used as a read-only cross-check.
 *
 * sys_vm_test (311) and sys_vm_get_statistics (312) are intentionally NOT
 * registered: both write result structs whose layout we have not verified
 * from a primary source, and the default table handler logs any call loudly
 * instead of corrupting memory with a guessed layout.
 */

#include "sys_vm.h"
#include "../ps3_log.h"
#include <stdio.h>
#include <stdlib.h>   /* getenv */
#include <string.h>
#include <limits.h>

#if defined(_MSC_VER)
#  include <intrin.h>
#  define VM_ALIGN128 __declspec(align(128))
#  define VM_NOINLINE __declspec(noinline)
#  define VM_BSWAP32(x) _byteswap_ulong((unsigned long)(x))
#  define VM_LOAD_RLX32(p)      (*(const volatile int32_t*)(p))
#  define VM_STORE_RLX32(p, v)  (*(volatile int32_t*)(p) = (int32_t)(v))
#else
#  define VM_ALIGN128 __attribute__((aligned(128)))
#  define VM_NOINLINE __attribute__((noinline))
#  define VM_BSWAP32(x) __builtin_bswap32((uint32_t)(x))
#  define VM_LOAD_RLX32(p)      __atomic_load_n((p), __ATOMIC_RELAXED)
#  define VM_STORE_RLX32(p, v)  __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#endif

/* Cached mirror of ps3_log_verbose() (one-time env resolution, TSan-clean). */
static VM_ALIGN128 int s_vm_verbose = -1;
static VM_NOINLINE int vm_log_verbose_slow(void)
{
    const char* e = getenv("PS3_VERBOSE");
    int v;
    if (e) v = (e[0] && e[0] != '0') ? 1 : 0;
    else   v = !PS3_ISATTY_STDERR();
    VM_STORE_RLX32(&s_vm_verbose, v);
    return v;
}
static VM_NOINLINE int vm_log_verbose(void)
{
    int v = VM_LOAD_RLX32(&s_vm_verbose);
    if (VM_UNLIKELY(v < 0)) return vm_log_verbose_slow();
    return v;
}

/* Cold trace helpers keep formatting out of the map/unmap frames. */
static VM_NOINLINE void vm_trace_map(uint32_t vsize, uint32_t psize, uint32_t base)
{
    if (!vm_log_verbose()) return;
    fprintf(stderr, "[sys_vm] memory_map(vsize=0x%X, psize=0x%X) -> 0x%08X\n",
            vsize, psize, base);
}
static VM_NOINLINE void vm_trace_unmap(uint32_t addr)
{
    if (!vm_log_verbose()) return;
    fprintf(stderr, "[sys_vm] unmap(0x%08X)\n", addr);
}

/* ---------------------------------------------------------------------------
 * Globals
 * -----------------------------------------------------------------------*/
VM_ALIGN128 sys_vm_map_info g_sys_vm_maps[SYS_VM_MAX];

/* Mutable VM bookkeeping grouped on one 128B-isolated line, away from the
 * direct-bucket table, the verbose cache and the lock (avoids 128B
 * adjacent-line prefetch false sharing between lock-free readers and writers). */
typedef struct vm_state {
    uint32_t bump_ptr;   /* next free byte in the sys_vm window */
    int active_count;
    int slot_hint;
} vm_state;
static VM_ALIGN128 vm_state s_vm_state = { SYS_VM_REGION_BASE, 0, 0 };

/* Direct bucket -> slot+1 lookup. Every mapping base is 32 MB aligned (the
 * bump pointer starts aligned and advances by validated vsize multiples), so
 * an exact-base query lands in one bucket. Own 128B line, away from the
 * mutable state above and the lock below. */
#define SYS_VM_BUCKETS ((SYS_VM_REGION_END - SYS_VM_REGION_BASE) / SYS_VM_VSIZE_ALIGN)
static VM_ALIGN128 uint8_t s_vm_lookup[SYS_VM_BUCKETS];

/* An offset into the VM window is valid iff it is an exact multiple of the
 * 32 MB mapping granularity below SYS_VM_REGION_END, i.e. its set bits are a
 * subset of the bucket index field. One mask test rejects both misalignment
 * and out-of-window addresses instead of two dependent branches. */
#define SYS_VM_OFFSET_VALID_MASK (~((uint32_t)((SYS_VM_BUCKETS - 1u) * SYS_VM_VSIZE_ALIGN)))

#ifdef _WIN32
static VM_ALIGN128 SRWLOCK s_vm_lock = SRWLOCK_INIT;
static void vm_lock(void)   { AcquireSRWLockExclusive(&s_vm_lock); }
static void vm_unlock(void) { ReleaseSRWLockExclusive(&s_vm_lock); }
#else
#  include <pthread.h>
static VM_ALIGN128 pthread_mutex_t s_vm_lock = PTHREAD_MUTEX_INITIALIZER;
static void vm_lock(void)   { pthread_mutex_lock(&s_vm_lock); }
static void vm_unlock(void) { pthread_mutex_unlock(&s_vm_lock); }
#endif

static inline void write_be32(uint32_t addr, uint32_t val)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    val = VM_BSWAP32(val);
#endif
    memcpy(vm_to_host(addr), &val, sizeof(val));
}

/* Validate a slot's active flag and base address in one 64-bit load; the
 * first two fields are adjacent, so this avoids touching the record twice on
 * the direct-bucket hot path. */
static inline int vm_map_matches_locked(int slot, uint32_t addr)
{
    uint64_t head;
    memcpy(&head, &g_sys_vm_maps[slot], sizeof(head));
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    return head == (((uint64_t)addr << 32) | 1u);
#else
    return head == (((uint64_t)1u << 32) | addr);
#endif
}

/* Fallback keeps directly-populated table entries visible. Outlined so the
 * hot direct-bucket path does not inline an unrolled 8-slot scan. */
static VM_NOINLINE int vm_scan_map_slot_locked(uint32_t addr)
{
    /* One packed active+addr word per slot test instead of two field loads. */
    for (int i = 0; i < SYS_VM_MAX; i++) {
        if (vm_map_matches_locked(i, addr))
            return i;
    }
    return -1;
}

/* Returns the map slot index, or -1. If the direct bucket answered the query,
 * *out_bucket receives its index; otherwise it is set to UINT32_MAX. */
static inline int find_map_slot_locked(uint32_t addr, uint32_t* out_bucket)
{
    *out_bucket = UINT32_MAX;
    uint32_t off = addr - SYS_VM_REGION_BASE;
    if (VM_LIKELY((off & SYS_VM_OFFSET_VALID_MASK) == 0)) {
        uint32_t b = off / SYS_VM_VSIZE_ALIGN;
        uint8_t v = s_vm_lookup[b];
        if (VM_LIKELY(v != 0)) {
            int slot = (int)v - 1;
            if (VM_LIKELY(vm_map_matches_locked(slot, addr))) {
                *out_bucket = b;
                return slot;
            }
        }
    }
    /* An empty table has no directly-populated entries to fall back to; keep
     * that behavior without charging the hot direct-bucket hit for the test. */
    if (VM_UNLIKELY(s_vm_state.active_count == 0)) return -1;
    return vm_scan_map_slot_locked(addr);
}

static inline sys_vm_map_info* find_map_locked(uint32_t addr)
{
    uint32_t bucket;
    int slot = find_map_slot_locked(addr, &bucket);
    return slot >= 0 ? &g_sys_vm_maps[slot] : NULL;
}

/* ---------------------------------------------------------------------------
 * sys_vm_memory_map (300) / sys_vm_memory_map_different (313)
 *
 * r3 = vsize, r4 = psize, r5 = cid, r6 = flag, r7 = policy
 * r8 = pointer to receive mapped base address (u32*)
 * -----------------------------------------------------------------------*/
int64_t sys_vm_memory_map(ppu_context* ctx)
{
    uint32_t vsize    = LV2_ARG_U32(ctx, 0);
    uint32_t psize    = LV2_ARG_U32(ctx, 1);
    uint32_t addr_out = LV2_ARG_PTR(ctx, 5);

    if (VM_UNLIKELY(vsize == 0 || psize == 0 ||
        (vsize & (SYS_VM_VSIZE_ALIGN - 1u)) != 0 ||
        (psize & (SYS_VM_PSIZE_ALIGN - 1u)) != 0 ||
        vsize > (SYS_VM_REGION_END - SYS_VM_REGION_BASE)))
        return (int64_t)(int32_t)CELL_EINVAL;

    vm_lock();

    if (VM_UNLIKELY(vsize > (SYS_VM_REGION_END - s_vm_state.bump_ptr))) {
        vm_unlock();
        return (int64_t)(int32_t)CELL_ENOMEM;
    }

    int slot = -1;
    int start = s_vm_state.slot_hint;
    for (int n = 0; n < SYS_VM_MAX; n++) {
        int i = (start + n) & (SYS_VM_MAX - 1);
        if (!g_sys_vm_maps[i].active) { slot = i; break; }
    }
    if (VM_UNLIKELY(slot < 0)) {
        vm_unlock();
        return (int64_t)(int32_t)CELL_ENOMEM;
    }
    s_vm_state.slot_hint = (slot + 1) & (SYS_VM_MAX - 1);

    uint32_t base = s_vm_state.bump_ptr;
    s_vm_state.bump_ptr += vsize;
    sys_vm_map_info* m = &g_sys_vm_maps[slot];
    m->addr   = base;
    m->vsize  = vsize;
    m->psize  = psize;
    m->active = 2;   /* reserve slot + range while committing (hidden from lookups) */

    vm_unlock();

    /* mprotect/VirtualAlloc can be slow on large mappings; keep it outside
     * the global VM lock so unrelated unmap/append/return calls do not stall. */
    if (vm_commit(base, vsize) != CELL_OK) {
        vm_lock();
        if (m->active == 2)
            m->active = 0;
        /* Shrink the bump cursor only if no later mapping raced past us. */
        if (s_vm_state.bump_ptr == base + vsize)
            s_vm_state.bump_ptr = base;
        vm_unlock();
        return (int64_t)(int32_t)CELL_ENOMEM;
    }
    /* freshly committed pages are already zeroed by the OS */

    vm_lock();
    m->active = 1;   /* publish: fields are already populated */
    s_vm_lookup[(base - SYS_VM_REGION_BASE) / SYS_VM_VSIZE_ALIGN] = (uint8_t)(slot + 1);
    s_vm_state.active_count++;
    vm_unlock();

    if (addr_out != 0)
        write_be32(addr_out, base);

    if (VM_UNLIKELY(VM_LOAD_RLX32(&s_vm_verbose) != 0))
        vm_trace_map(vsize, psize, base);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_vm_unmap (301)
 *
 * r3 = mapped base address
 * -----------------------------------------------------------------------*/
int64_t sys_vm_unmap(ppu_context* ctx)
{
    uint32_t addr = LV2_ARG_U32(ctx, 0);

    vm_lock();
    uint32_t bucket;
    int slot = find_map_slot_locked(addr, &bucket);
    if (VM_UNLIKELY(slot < 0)) {
        vm_unlock();
        return (int64_t)(int32_t)CELL_EINVAL;
    }
    sys_vm_map_info* m = &g_sys_vm_maps[slot];

    /* Keep the pages committed: stale guest pointers into the region then
     * read zeros/old data instead of faulting the whole process. The window
     * is bump-allocated, so the range is never handed out again. The lookup
     * that produced this slot already validated bucket -> slot+1, so the
     * direct-bucket case needs only the clear. */
    if (bucket != UINT32_MAX)
        s_vm_lookup[bucket] = 0;
    m->active = 0;
    s_vm_state.active_count--;
    s_vm_state.slot_hint = slot;
    vm_unlock();

    if (VM_UNLIKELY(VM_LOAD_RLX32(&s_vm_verbose) != 0))
        vm_trace_unmap(addr);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_vm_append_memory (302) / sys_vm_return_memory (303)
 *
 * r3 = mapped base address, r4 = size
 * Adjusts the physical backing of a mapping. All our pages are always
 * committed, so this is pure bookkeeping.
 * -----------------------------------------------------------------------*/
int64_t sys_vm_append_memory(ppu_context* ctx)
{
    uint32_t addr = LV2_ARG_U32(ctx, 0);
    uint32_t size = LV2_ARG_U32(ctx, 1);

    if (VM_UNLIKELY(size == 0 || (size & (SYS_VM_PSIZE_ALIGN - 1u)) != 0))
        return (int64_t)(int32_t)CELL_EINVAL;

    vm_lock();
    sys_vm_map_info* m = find_map_locked(addr);
    if (VM_UNLIKELY(!m || size > (UINT32_MAX - m->psize))) {
        vm_unlock();
        return (int64_t)(int32_t)CELL_EINVAL;
    }

    m->psize += size;
    vm_unlock();
    return CELL_OK;
}

int64_t sys_vm_return_memory(ppu_context* ctx)
{
    uint32_t addr = LV2_ARG_U32(ctx, 0);
    uint32_t size = LV2_ARG_U32(ctx, 1);

    if (VM_UNLIKELY(size == 0 || (size & (SYS_VM_PSIZE_ALIGN - 1u)) != 0))
        return (int64_t)(int32_t)CELL_EINVAL;

    vm_lock();
    sys_vm_map_info* m = find_map_locked(addr);
    if (VM_UNLIKELY(!m || size > m->psize)) {
        vm_unlock();
        return (int64_t)(int32_t)CELL_EINVAL;
    }

    m->psize -= size;
    vm_unlock();
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Paging-control hints (304-310): lock/unlock/touch/flush/invalidate/
 * store/sync. With every page permanently committed these are satisfied
 * by doing nothing.
 * -----------------------------------------------------------------------*/
int64_t sys_vm_advisory_nop(ppu_context* ctx)
{
    (void)ctx;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Registration
 * -----------------------------------------------------------------------*/
void sys_vm_init(lv2_syscall_table* tbl)
{
    vm_lock();
    memset(g_sys_vm_maps, 0, sizeof(g_sys_vm_maps));
    memset(s_vm_lookup, 0, sizeof(s_vm_lookup));
    s_vm_state.bump_ptr = SYS_VM_REGION_BASE;
    s_vm_state.active_count = 0;
    s_vm_state.slot_hint = 0;
    vm_unlock();

    lv2_syscall_register(tbl, SYS_VM_MEMORY_MAP,           sys_vm_memory_map);
    lv2_syscall_register(tbl, SYS_VM_MEMORY_MAP_DIFFERENT, sys_vm_memory_map);
    lv2_syscall_register(tbl, SYS_VM_UNMAP,                sys_vm_unmap);
    lv2_syscall_register(tbl, SYS_VM_APPEND_MEMORY,        sys_vm_append_memory);
    lv2_syscall_register(tbl, SYS_VM_RETURN_MEMORY,        sys_vm_return_memory);
    lv2_syscall_register(tbl, SYS_VM_LOCK,                 sys_vm_advisory_nop);
    lv2_syscall_register(tbl, SYS_VM_UNLOCK,               sys_vm_advisory_nop);
    lv2_syscall_register(tbl, SYS_VM_TOUCH,                sys_vm_advisory_nop);
    lv2_syscall_register(tbl, SYS_VM_FLUSH,                sys_vm_advisory_nop);
    lv2_syscall_register(tbl, SYS_VM_INVALIDATE,           sys_vm_advisory_nop);
    lv2_syscall_register(tbl, SYS_VM_STORE,                sys_vm_advisory_nop);
    lv2_syscall_register(tbl, SYS_VM_SYNC,                 sys_vm_advisory_nop);
    /* 311 sys_vm_test / 312 sys_vm_get_statistics intentionally left on the
     * default handler (loud ENOSYS log) until their out-struct layouts are
     * verified from a primary source. */
}
