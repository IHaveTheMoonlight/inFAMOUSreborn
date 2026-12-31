/*
 * ps3recomp - Memory management syscalls (implementation)
 */

#include "sys_memory.h"
#include "../ps3_log.h"
#include <stdio.h>
#include <stdlib.h>   /* getenv */
#include <string.h>

#if defined(_MSC_VER)
#  include <intrin.h>
#  define MEM_ALIGN128 __declspec(align(128))
#  define MEM_NOINLINE __declspec(noinline)
#  define MEM_ALWAYS_INLINE __forceinline
#  define MEM_LIKELY(x)   (x)
#  define MEM_UNLIKELY(x) (x)
#  define MEM_LOAD_RLX32(p)      (*(const volatile int32_t*)(p))
#  define MEM_STORE_RLX32(p, v)  (*(volatile int32_t*)(p) = (int32_t)(v))
#  define MEM_LOAD_RLX_U32(p)    (*(const volatile uint32_t*)(p))
#  define MEM_STORE_RLX_U32(p,v) (*(volatile uint32_t*)(p) = (uint32_t)(v))
#  define MEM_LOAD_RLX_U64(p)    (*(const volatile uint64_t*)(p))
#  define MEM_STORE_RLX_U64(p,v) (*(volatile uint64_t*)(p) = (uint64_t)(v))
#  define MEM_LOAD_RLX_U8(p)     (*(const volatile uint8_t*)(p))
#  define MEM_STORE_RLX_U8(p,v)  (*(volatile uint8_t*)(p) = (uint8_t)(v))
#  define MEM_FADD_RET_RLX_U32(p,v) ((uint32_t)InterlockedExchangeAdd((volatile LONG*)(p), (LONG)(v)))
#  define MEM_FENCE_ACQ()         do { _ReadWriteBarrier(); MemoryBarrier(); } while (0)
#  define MEM_FENCE_REL()         do { _ReadWriteBarrier(); MemoryBarrier(); } while (0)
#else
#  define MEM_ALIGN128 __attribute__((aligned(128)))
#  define MEM_NOINLINE __attribute__((noinline))
#  define MEM_ALWAYS_INLINE inline __attribute__((always_inline))
#  define MEM_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define MEM_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define MEM_LOAD_RLX32(p)       __atomic_load_n((p), __ATOMIC_RELAXED)
#  define MEM_STORE_RLX32(p, v)   __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  define MEM_LOAD_RLX_U32(p)     __atomic_load_n((p), __ATOMIC_RELAXED)
#  define MEM_STORE_RLX_U32(p,v)  __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  define MEM_LOAD_RLX_U64(p)     __atomic_load_n((p), __ATOMIC_RELAXED)
#  define MEM_STORE_RLX_U64(p,v)  __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  define MEM_LOAD_RLX_U8(p)      __atomic_load_n((p), __ATOMIC_RELAXED)
#  define MEM_STORE_RLX_U8(p,v)   __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  define MEM_FADD_RET_RLX_U32(p,v) ((uint32_t)__atomic_fetch_add((p), (v), __ATOMIC_RELAXED))
#  define MEM_FENCE_ACQ()         __atomic_thread_fence(__ATOMIC_ACQUIRE)
#  define MEM_FENCE_REL()         __atomic_thread_fence(__ATOMIC_RELEASE)
#endif

/* Cached mirror of ps3_log_verbose() (one-time env resolution, TSan-clean). */
static MEM_ALIGN128 int s_mem_verbose = -1;
static MEM_NOINLINE int mem_log_verbose_slow(void)
{
    const char* e = getenv("PS3_VERBOSE");
    int v;
    if (e) v = (e[0] && e[0] != '0') ? 1 : 0;
    else   v = !PS3_ISATTY_STDERR();
    MEM_STORE_RLX32(&s_mem_verbose, v);
    return v;
}
static inline int mem_log_verbose(void)
{
    int v = MEM_LOAD_RLX32(&s_mem_verbose);
    if (MEM_UNLIKELY(v < 0)) return mem_log_verbose_slow();
    return v;
}

/* Cold trace helpers keep formatting and diagnostics out of the syscall
 * frames; every call site is gated on the cached verbose flag. */
static MEM_NOINLINE void mem_trace_alloc(uint32_t size, uint32_t flags)
{
    fprintf(stderr, "[sys_memory] allocate(size=0x%X, flags=0x%X)\n", size, flags);
}
static MEM_NOINLINE void mem_trace_alloc_done(uint32_t addr)
{
    fprintf(stderr, "[sys_memory] allocate -> 0x%08X\n", addr);
}
static MEM_NOINLINE void mem_trace_user_size(void)
{
    fprintf(stderr, "[sys_memory] get_user_memory_size()\n");
}
static MEM_NOINLINE void mem_trace_mmapper_alloc(uint32_t size, uint32_t addr)
{
    static uint32_t n = 0;
    if (MEM_FADD_RET_RLX_U32(&n, 1u) < 4u)
        fprintf(stderr, "[sys_memory] mmapper_allocate_memory size=0x%X -> 0x%08X\n",
                size, addr);
}

/* ---------------------------------------------------------------------------
 * Globals
 * -----------------------------------------------------------------------*/
MEM_ALIGN128 sys_mem_alloc_info       g_sys_mem_allocs[SYS_MEMORY_ALLOC_MAX];
MEM_ALIGN128 sys_mem_container_info   g_sys_mem_containers[SYS_MEMORY_CONTAINER_MAX];
MEM_ALIGN128 sys_mmapper_shared_info  g_sys_mmapper_shared[SYS_MMAPPER_SHARED_MAX];

/* Bump allocator for main memory pool.
 * Starts after a reasonable offset to avoid the low addresses used by ELF. */
MEM_ALIGN128 uint32_t g_sys_mem_bump_ptr = 0;

/* Total user memory size (default 213 MB, after kernel reservation) */
#define SYS_MEM_USER_TOTAL  (213 * 1024 * 1024)

/* Guest window handed out by sys_memory_allocate / sys_mmapper.
 * 0x40000000+ matches where the real lv2 places these allocations (verified
 * against an RPCS3 boot log of Yakuza: Dead Souls); the window is outside
 * the pre-committed main region, so pages are committed on demand. */
#define SYS_MEM_ALLOC_BASE  0x40000000u
#define SYS_MEM_ALLOC_END   0x50000000u

static MEM_ALIGN128 uint32_t s_total_allocated = 0;

/* All writers hold bump_lock, so the published total can use a plain relaxed
 * store instead of a locked read-modify-write; lock-free readers already load
 * it relaxed. */
static inline void mem_total_add_locked(uint32_t size)
{
    MEM_STORE_RLX_U32(&s_total_allocated,
                      MEM_LOAD_RLX_U32(&s_total_allocated) + size);
}

static inline void mem_total_sub_locked(uint32_t size)
{
    MEM_STORE_RLX_U32(&s_total_allocated,
                      MEM_LOAD_RLX_U32(&s_total_allocated) - size);
}

/* O(1) allocation lookup hash map + high-water mark + MRU slot cache.
 * Protected by bump_lock() so free/get_page_attribute/allocate are TSan-clean. */
#define MEM_HASH_SIZE 2048u
#define MEM_HASH_MASK (MEM_HASH_SIZE - 1u)
#if defined(_MSC_VER)
#  define MEM_BSWAP32(x) _byteswap_ulong((unsigned long)(x))
#else
#  define MEM_BSWAP32(x) __builtin_bswap32((uint32_t)(x))
#endif
typedef struct mem_hash_entry {
    uint32_t addr;
    uint32_t slot_plus1;  /* 0 = empty, else 1..MAX */
} mem_hash_entry;
static MEM_ALIGN128 mem_hash_entry s_alloc_hash[MEM_HASH_SIZE];

/* Slot-search cursors share one aligned line, isolated from the lock-free MRU
 * snapshot and page map that readers load without bump_lock. */
typedef struct mem_alloc_cursor {
    int hwm;
    int hint;
    int last_slot;
} mem_alloc_cursor;
static MEM_ALIGN128 mem_alloc_cursor s_alloc_cursor = { 0, 0, -1 };

/* Single 64-bit snapshot of the MRU allocation so the common get_page_attribute
 * query (page size of the last-used allocation) is answered without taking
 * bump_lock or packing/unpacking address and size fields:
 *   bit  0       1 for 1 MB pages, 0 for 64 KB pages
 *   bits 1..31   allocation base address (all bases are at least 64 KB aligned)
 *   bits 32..63  allocation size
 * 0 means "no usable snapshot" and queries fall back to the page map / locked
 * table, which also covers directly-populated records. The snapshot carries
 * its own result (no dependent fields), so writers are serialized by
 * bump_lock and readers take one aligned relaxed load. */
static MEM_ALIGN128 uint64_t s_mru_snap = 0;

static inline void mem_mru_publish_packed(uint32_t addr, uint32_t size,
                                          uint64_t one_mb_bit)
{
    uint64_t packed = (uint64_t)addr | ((uint64_t)size << 32) | one_mb_bit;
    MEM_STORE_RLX_U64(&s_mru_snap, packed);
}

static inline void mem_mru_publish(uint32_t addr, uint32_t size, uint32_t page_size)
{
    uint64_t packed = 0;
    if (size != 0 && (addr & 1u) == 0 &&
        (page_size == 0x10000u || page_size == 0x100000u)) {
        packed = (uint64_t)addr | ((uint64_t)size << 32) |
                 ((page_size == 0x100000u) ? 1ull : 0ull);
    }
    MEM_STORE_RLX_U64(&s_mru_snap, packed);
}

static inline int mem_mru_lookup(uint32_t addr, uint32_t* page_size)
{
    uint64_t v = MEM_LOAD_RLX_U64(&s_mru_snap);
    if (MEM_UNLIKELY(v == 0)) return 0;
    uint32_t base = (uint32_t)v & ~1u;
    uint32_t size = (uint32_t)(v >> 32);
    if (addr - base >= size) return 0;
    *page_size = ((uint32_t)v & 1u) ? 0x100000u : 0x10000u;
    return 1;
}

/* Direct one-byte-per-64KB map of allocation page sizes. Any address inside
 * a tracked allocation is resolved with a single indexed load and no lock,
 * instead of probing the hash at up to three base candidates when the query
 * is not for the most recent allocation. 0 = untracked, 1 = 64 KB, 2 = 1 MB.
 * Updated under bump_lock; each entry is an atomic byte (relaxed), so
 * lock-free queries stay TSan-clean without per-byte store-release loops. */
#define MEM_PAGE_MAP_N  ((SYS_MEM_ALLOC_END - SYS_MEM_ALLOC_BASE) >> 16)
static MEM_ALIGN128 uint8_t s_page_map[MEM_PAGE_MAP_N];

/* Loop-heavy map fill is outlined so allocate() keeps a compact hot frame and
 * one shared copy of the fill loop. */
static MEM_NOINLINE void mem_page_map_set_locked(uint32_t addr, uint32_t size, uint32_t page_size)
{
    if (size == 0 || (addr & 0xFFFFu) != 0 || (size & 0xFFFFu) != 0 ||
        addr < SYS_MEM_ALLOC_BASE || addr >= SYS_MEM_ALLOC_END ||
        (page_size != 0x10000u && page_size != 0x100000u))
        return;
    uint32_t count = size >> 16;
    uint32_t max   = (SYS_MEM_ALLOC_END - addr) >> 16;
    if (count > max) count = max;
    uint32_t idx = (addr - SYS_MEM_ALLOC_BASE) >> 16;
    uint8_t kind = (page_size == 0x100000u) ? 2u : 1u;
    for (uint32_t i = 0; i < count; i++)
        MEM_STORE_RLX_U8(&s_page_map[idx + i], kind);
}

static MEM_NOINLINE void mem_page_map_clear_locked(uint32_t addr, uint32_t size)
{
    if (size == 0 || (addr & 0xFFFFu) != 0 || (size & 0xFFFFu) != 0 ||
        addr < SYS_MEM_ALLOC_BASE || addr >= SYS_MEM_ALLOC_END)
        return;
    uint32_t count = size >> 16;
    uint32_t max   = (SYS_MEM_ALLOC_END - addr) >> 16;
    if (count > max) count = max;
    uint32_t idx = (addr - SYS_MEM_ALLOC_BASE) >> 16;
    for (uint32_t i = 0; i < count; i++)
        MEM_STORE_RLX_U8(&s_page_map[idx + i], 0);
}

static inline int mem_page_map_lookup(uint32_t addr, uint32_t* page_size)
{
    uint32_t off = addr - SYS_MEM_ALLOC_BASE;
    if (off >= (SYS_MEM_ALLOC_END - SYS_MEM_ALLOC_BASE)) return 0;
    uint8_t kind = MEM_LOAD_RLX_U8(&s_page_map[off >> 16]);
    if (MEM_UNLIKELY(kind == 0)) return 0;
    *page_size = (kind == 2u) ? 0x100000u : 0x10000u;
    return 1;
}

static MEM_ALWAYS_INLINE void mem_set_mru_locked(int slot)
{
    s_alloc_cursor.last_slot = slot;
    if (slot >= 0 && slot < SYS_MEMORY_ALLOC_MAX) {
        const sys_mem_alloc_info* m = &g_sys_mem_allocs[slot];
        mem_mru_publish(m->addr, m->size, m->page_size);
    } else {
        mem_mru_publish(0, 0, 0);
    }
}

static inline uint32_t mem_hash_addr(uint32_t addr)
{
    addr ^= addr >> 16;
    addr *= 0x7feb352du;
    addr ^= addr >> 15;
    addr *= 0x846ca68bu;
    addr ^= addr >> 16;
    return addr & MEM_HASH_MASK;
}

/* Entries are 8 bytes; fetch both fields in one 64-bit load instead of
 * re-reading the slot word on the probe path. */
static inline mem_hash_entry mem_hash_get(uint32_t pos)
{
    mem_hash_entry e;
    memcpy(&e, &s_alloc_hash[pos], sizeof(e));
    return e;
}

static MEM_NOINLINE void mem_hash_insert(uint32_t addr, int slot)
{
    uint32_t h = mem_hash_addr(addr);
    for (uint32_t i = 0; i < MEM_HASH_SIZE; i++) {
        uint32_t s = (h + i) & MEM_HASH_MASK;
        mem_hash_entry e = mem_hash_get(s);
        if (e.slot_plus1 == 0) {
            s_alloc_hash[s].addr = addr;
            s_alloc_hash[s].slot_plus1 = (uint32_t)(slot + 1);
            return;
        }
        if (e.addr == addr) {
            s_alloc_hash[s].slot_plus1 = (uint32_t)(slot + 1);
            return;
        }
    }
}

typedef struct mem_hash_match {
    int slot;
    uint32_t pos;
} mem_hash_match;

static MEM_NOINLINE mem_hash_match mem_hash_find_match(uint32_t addr)
{
    uint32_t h = mem_hash_addr(addr);
    for (uint32_t i = 0; i < MEM_HASH_SIZE; i++) {
        uint32_t s = (h + i) & MEM_HASH_MASK;
        mem_hash_entry e = mem_hash_get(s);
        if (e.slot_plus1 == 0) break;
        if (e.addr == addr) {
            mem_hash_match m = { (int)(e.slot_plus1 - 1), s };
            return m;
        }
    }
    mem_hash_match miss = { -1, 0 };
    return miss;
}

static inline int mem_hash_find(uint32_t addr)
{
    return mem_hash_find_match(addr).slot;
}

/* Backward-shift erase keeps every probe chain contiguous, so repeated
 * allocate/free churn never turns the table into tombstones that make missing
 * probes walk all 2048 entries. */
static MEM_NOINLINE void mem_hash_erase_pos(uint32_t pos)
{
    uint32_t hole = pos;
    uint32_t cur = (hole + 1u) & MEM_HASH_MASK;
    while (s_alloc_hash[cur].slot_plus1 != 0) {
        uint32_t home = mem_hash_addr(s_alloc_hash[cur].addr);
        if (((hole - home) & MEM_HASH_MASK) < ((cur - home) & MEM_HASH_MASK)) {
            s_alloc_hash[hole] = s_alloc_hash[cur];
            hole = cur;
        }
        cur = (cur + 1u) & MEM_HASH_MASK;
    }
    s_alloc_hash[hole].slot_plus1 = 0;
}

static void mem_hash_remove(uint32_t addr, int slot)
{
    mem_hash_match m = mem_hash_find_match(addr);
    if (m.slot == slot)
        mem_hash_erase_pos(m.pos);
}

/* Keep vm_commit()'s mprotect/VirtualAlloc and host-page-size resolution out
 * of every syscall frame; all allocation and mapping paths share one copy. */
static MEM_NOINLINE int32_t mem_commit_region(uint32_t addr, uint32_t size)
{
    return vm_commit(addr, size);
}

/* Guest threads are real host threads; serialize the bump allocator. */
#ifdef _WIN32
static MEM_ALIGN128 SRWLOCK s_bump_lock = SRWLOCK_INIT;
static void bump_lock(void)   { AcquireSRWLockExclusive(&s_bump_lock); }
static void bump_unlock(void) { ReleaseSRWLockExclusive(&s_bump_lock); }
#else
#include <pthread.h>
static MEM_ALIGN128 pthread_mutex_t s_bump_mtx = PTHREAD_MUTEX_INITIALIZER;
static void bump_lock(void)   { pthread_mutex_lock(&s_bump_mtx); }
static void bump_unlock(void) { pthread_mutex_unlock(&s_bump_mtx); }
#endif

/* Cold rollback for a failed vm_commit() on a freshly-inserted allocation.
 * Outlined so the allocate hot path carries no rollback bookkeeping. */
static MEM_NOINLINE void mem_alloc_commit_failed(uint32_t alloc_addr,
                                                 uint32_t size, int slot)
{
    bump_lock();
    mem_hash_remove(alloc_addr, slot);
    if (s_alloc_cursor.last_slot == slot) mem_set_mru_locked(-1);
    mem_page_map_clear_locked(alloc_addr, size);
    mem_total_sub_locked(size);
    g_sys_mem_allocs[slot].active = 0;
    bump_unlock();
}

/* Fallback scan for a record inserted directly into g_sys_mem_allocs
 * (bypassing the hash). Only reached when the hash probe misses, so keep it
 * out of the free() fast frame. */
static MEM_NOINLINE int mem_free_direct_scan_locked(uint32_t addr)
{
    for (int i = 0; i < SYS_MEMORY_ALLOC_MAX; i++) {
        if (g_sys_mem_allocs[i].active && g_sys_mem_allocs[i].addr == addr) {
            if (s_alloc_cursor.last_slot == i) mem_set_mru_locked(-1);
            mem_page_map_clear_locked(g_sys_mem_allocs[i].addr,
                                      g_sys_mem_allocs[i].size);
            mem_total_sub_locked(g_sys_mem_allocs[i].size);
            g_sys_mem_allocs[i].active = 0;
            return 1;
        }
    }
    return 0;
}

static inline void write_be32(uint32_t addr, uint32_t val)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    val = MEM_BSWAP32(val);
#endif
    memcpy(vm_to_host(addr), &val, 4);
}

static inline void write_be32x2(uint32_t addr, uint32_t v0, uint32_t v1)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    uint64_t out = (uint64_t)MEM_BSWAP32(v0) |
                   ((uint64_t)MEM_BSWAP32(v1) << 32);
    memcpy(vm_to_host(addr), &out, sizeof(out));
#else
    uint32_t out[2] = { v0, v1 };
    memcpy(vm_to_host(addr), out, sizeof(out));
#endif
}

/* get_page_attribute's 24-byte output has only one variable word, so write it
 * as three fixed 64-bit stores instead of building/bswapping a stack array. */
static inline void mem_write_page_attr(uint32_t addr, uint32_t page_size)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    const uint64_t w0 = 0x0000040000000000ull;
    const uint64_t w1 = 0x0800000000000000ull;
    const uint64_t w2 = (uint64_t)MEM_BSWAP32(page_size);
#else
    const uint64_t w0 = 0x0000000000040000ull;
    const uint64_t w1 = 0x0000000000000008ull;
    const uint64_t w2 = (uint64_t)page_size << 32;
#endif
    uint8_t* p = (uint8_t*)vm_to_host(addr);
    memcpy(p,      &w0, sizeof(w0));
    memcpy(p + 8,  &w1, sizeof(w1));
    memcpy(p + 16, &w2, sizeof(w2));
}

/* ---------------------------------------------------------------------------
 * sys_memory_allocate
 *
 * r3 = size
 * r4 = flags (page size)
 * r5 = pointer to receive allocated address (u32*)
 * -----------------------------------------------------------------------*/
int64_t sys_memory_allocate(ppu_context* ctx)
{
    uint32_t size      = LV2_ARG_U32(ctx, 0);
    uint32_t flags     = LV2_ARG_U32(ctx, 1);
    uint32_t addr_out  = LV2_ARG_PTR(ctx, 2);

    if (MEM_UNLIKELY(mem_log_verbose()))
        mem_trace_alloc(size, flags);

    /* Determine alignment based on page size flags */
    uint32_t alignment;
    if (flags & SYS_MEMORY_PAGE_SIZE_1M) {
        alignment = 0x100000; /* 1 MB */
    } else {
        alignment = 0x10000;  /* 64 KB */
    }

    size = VM_ALIGN_UP(size, alignment);

    if (size == 0)
        return (int64_t)(int32_t)CELL_EINVAL;

    bump_lock();

    /* Initialize bump pointer on first call */
    if (g_sys_mem_bump_ptr == 0)
        g_sys_mem_bump_ptr = SYS_MEM_ALLOC_BASE;

    /* Align bump pointer */
    g_sys_mem_bump_ptr = VM_ALIGN_UP(g_sys_mem_bump_ptr, alignment);

    /* Check if we have room */
    if (g_sys_mem_bump_ptr + size > SYS_MEM_ALLOC_END) {
        bump_unlock();
        return (int64_t)(int32_t)CELL_ENOMEM;
    }

    /* Find a free allocation slot starting from hint cursor */
    int slot = -1;
    int start = s_alloc_cursor.hint;
    for (int n = 0; n < SYS_MEMORY_ALLOC_MAX; n++) {
        int i = (start + n) & (SYS_MEMORY_ALLOC_MAX - 1);
        if (!g_sys_mem_allocs[i].active) { slot = i; break; }
    }
    if (slot < 0) {
        bump_unlock();
        return (int64_t)(int32_t)CELL_ENOMEM;
    }
    s_alloc_cursor.hint = (slot + 1) & (SYS_MEMORY_ALLOC_MAX - 1);
    if (slot + 1 > s_alloc_cursor.hwm) s_alloc_cursor.hwm = slot + 1;

    uint32_t alloc_addr = g_sys_mem_bump_ptr;
    g_sys_mem_bump_ptr += size;
    mem_total_add_locked(size);

    sys_mem_alloc_info* a = &g_sys_mem_allocs[slot];
    a->active       = 1;       /* claim the slot before unlocking */
    a->addr         = alloc_addr;
    a->size         = size;
    a->container_id = 0;
    a->page_size    = alignment;  /* 0x100000 (1M) or 0x10000 (64K) */
    mem_hash_insert(alloc_addr, slot);
    /* Fresh bump allocations always satisfy the snapshot's eligibility
     * (even 64 KB-aligned base, non-zero size, valid page size), so publish
     * without re-reading and re-validating the record. */
    s_alloc_cursor.last_slot = slot;
    mem_mru_publish_packed(alloc_addr, size,
                           (alignment == 0x100000u) ? 1ull : 0ull);
    mem_page_map_set_locked(alloc_addr, size, alignment);

    bump_unlock();

    /* Commit the pages (window is outside the pre-committed main region);
     * fresh commits are already zeroed by the OS */
    if (MEM_UNLIKELY(mem_commit_region(alloc_addr, size) != CELL_OK)) {
        mem_alloc_commit_failed(alloc_addr, size, slot);
        return (int64_t)(int32_t)CELL_ENOMEM;
    }

    if (MEM_UNLIKELY(mem_log_verbose()))
        mem_trace_alloc_done(alloc_addr);

    if (addr_out != 0) {
        write_be32(addr_out, alloc_addr);
    }

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_memory_free
 *
 * r3 = address
 * -----------------------------------------------------------------------*/
int64_t sys_memory_free(ppu_context* ctx)
{
    uint32_t addr = LV2_ARG_U32(ctx, 0);

    bump_lock();
    mem_hash_match match = mem_hash_find_match(addr);
    int slot = match.slot;
    if (slot >= 0) {
        sys_mem_alloc_info* m = &g_sys_mem_allocs[slot];
        if (m->active && m->addr == addr) {
            if (s_alloc_cursor.last_slot == slot) mem_set_mru_locked(-1);
            mem_hash_erase_pos(match.pos);
            mem_page_map_clear_locked(m->addr, m->size);
            mem_total_sub_locked(m->size);
            m->active = 0;
            bump_unlock();
            return CELL_OK;
        }
    }
    /* Fallback scan in case an allocation was inserted directly into g_sys_mem_allocs */
    if (mem_free_direct_scan_locked(addr)) {
        bump_unlock();
        return CELL_OK;
    }
    bump_unlock();

    return (int64_t)(int32_t)CELL_EINVAL;
}

/* ---------------------------------------------------------------------------
 * sys_memory_get_user_memory_size
 *
 * r3 = pointer to output struct: { u32 total, u32 available }
 * -----------------------------------------------------------------------*/
static inline void mem_write_user_size(uint32_t out_addr)
{
    if (out_addr != 0) {
        /* Lock-free relaxed read: s_total_allocated is maintained atomically
         * under bump_lock, so this hot query never contends on the mutex. */
        uint32_t used = MEM_LOAD_RLX_U32(&s_total_allocated);
        uint32_t total = SYS_MEM_USER_TOTAL;
        uint32_t avail = total - used;
        write_be32x2(out_addr, total, avail);
    }
}

/* Cold path for the first call (cache == -1) and PS3_VERBOSE runs. Kept out
 * of line so the steady-state query is a leaf function with no stack frame. */
static MEM_NOINLINE int64_t mem_user_size_verbose(uint32_t out_addr)
{
    if (mem_log_verbose())
        mem_trace_user_size();
    mem_write_user_size(out_addr);
    return CELL_OK;
}

int64_t sys_memory_get_user_memory_size(ppu_context* ctx)
{
    uint32_t out_addr = LV2_ARG_PTR(ctx, 0);

    if (MEM_UNLIKELY(MEM_LOAD_RLX32(&s_mem_verbose) != 0))
        return mem_user_size_verbose(out_addr);
    mem_write_user_size(out_addr);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_memory_get_page_attribute (syscall 351 / 0x15F)
 *
 * r3 = address to query
 * r4 = pointer to sys_page_attribute_t:
 *        +0x00 attribute   (u64)
 *        +0x08 access_right(u64)
 *        +0x10 page_size   (u32)   <- the field titles actually check
 *        +0x14 pad         (u32)
 *
 * Was unimplemented (fell through to the return-0 stub), so the output struct
 * was never filled -> callers reading page_size got stack garbage. Dantelion2's
 * graphics init (func_009F6D40) queries a 1MB-page buffer and only proceeds to
 * construct a sub-object when page_size == 0x100000; the stub made it take the
 * failure path, leaving that sub-object NULL -> later null-deref crash.
 * -----------------------------------------------------------------------*/
/* Slow resolver for addresses not covered by the lock-free MRU/page-map
 * mirrors (directly-populated records, older allocations, or concurrent churn).
 * Kept noinline and reached only from the cold branch so the common query path
 * stays a leaf function. */
static MEM_NOINLINE int64_t mem_page_attribute_slow(uint32_t addr, uint32_t attr_out)
{
    uint32_t page_size = 0x10000;  /* default 64K */
    bump_lock();
    int hit = 0;
    if (s_alloc_cursor.last_slot >= 0) {
        const sys_mem_alloc_info* m = &g_sys_mem_allocs[s_alloc_cursor.last_slot];
        if (m->active && addr >= m->addr && addr < m->addr + m->size) {
            page_size = m->page_size ? m->page_size : 0x10000;
            hit = 1;
        }
    }
    if (!hit) {
        uint32_t a1 = addr & ~0xFFFFFu;
        uint32_t a2 = addr & ~0xFFFFu;
        int s = mem_hash_find(addr);
        if (s < 0 && a1 != addr) s = mem_hash_find(a1);
        if (s < 0 && a2 != addr && a2 != a1) s = mem_hash_find(a2);
        if (s >= 0) {
            const sys_mem_alloc_info* m = &g_sys_mem_allocs[s];
            if (m->active && addr >= m->addr && addr < m->addr + m->size) {
                page_size = m->page_size ? m->page_size : 0x10000;
                mem_set_mru_locked(s);
                hit = 1;
            }
        }
    }
    if (!hit) {
        int limit = (s_alloc_cursor.hwm > 0) ? s_alloc_cursor.hwm : SYS_MEMORY_ALLOC_MAX;
        for (int i = 0; i < limit; i++) {
            const sys_mem_alloc_info* m = &g_sys_mem_allocs[i];
            if (m->active && addr >= m->addr && addr < m->addr + m->size) {
                page_size = m->page_size ? m->page_size : 0x10000;
                mem_set_mru_locked(i);
                break;
            }
        }
    }
    bump_unlock();

    if (attr_out != 0) {
        /* layout: attribute (u64), access_right (u64), page_size (u32), pad (u32) */
        mem_write_page_attr(attr_out, page_size);
    }
    return CELL_OK;
}

/* Report the page size of the allocation containing addr.
 * Fast path: MRU snapshot -> direct page map; both are lock-free and keep this
 * function a leaf. The locked hash/hwm fallback is out of line. */
int64_t sys_memory_get_page_attribute(ppu_context* ctx)
{
    uint32_t addr     = LV2_ARG_U32(ctx, 0);
    uint32_t attr_out = LV2_ARG_PTR(ctx, 1);
    /* Both the fast and slow paths always return CELL_OK; with no output
     * buffer there is nothing to resolve. */
    if (MEM_UNLIKELY(attr_out == 0))
        return CELL_OK;

    uint32_t page_size = 0x10000;

    if (MEM_LIKELY(mem_mru_lookup(addr, &page_size) ||
                   mem_page_map_lookup(addr, &page_size))) {
        mem_write_page_attr(attr_out, page_size);
        return CELL_OK;
    }
    return mem_page_attribute_slow(addr, attr_out);
}

/* ---------------------------------------------------------------------------
 * sys_memory_container_create
 *
 * r3 = pointer to receive container ID (u32*)
 * r4 = size
 * -----------------------------------------------------------------------*/
int64_t sys_memory_container_create(ppu_context* ctx)
{
    uint32_t id_out_addr = LV2_ARG_PTR(ctx, 0);
    uint32_t size        = LV2_ARG_U32(ctx, 1);

    int slot = -1;
    for (int i = 0; i < SYS_MEMORY_CONTAINER_MAX; i++) {
        if (!g_sys_mem_containers[i].active) { slot = i; break; }
    }
    if (slot < 0)
        return (int64_t)(int32_t)CELL_EAGAIN;

    sys_mem_container_info* c = &g_sys_mem_containers[slot];
    c->active     = 1;
    c->total_size = size;
    c->used_size  = 0;

    uint32_t container_id = (uint32_t)(slot + 1);
    if (id_out_addr != 0) {
        write_be32(id_out_addr, container_id);
    }

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_memory_container_destroy
 *
 * r3 = container_id
 * -----------------------------------------------------------------------*/
int64_t sys_memory_container_destroy(ppu_context* ctx)
{
    uint32_t container_id = LV2_ARG_U32(ctx, 0);

    if (container_id == 0 || container_id > SYS_MEMORY_CONTAINER_MAX)
        return (int64_t)(int32_t)CELL_ESRCH;

    sys_mem_container_info* c = &g_sys_mem_containers[container_id - 1];
    if (!c->active)
        return (int64_t)(int32_t)CELL_ESRCH;

    c->active = 0;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_memory_container_get_size
 *
 * r3 = container_id
 * r4 = pointer to output struct: { u32 total, u32 used }
 * -----------------------------------------------------------------------*/
int64_t sys_memory_container_get_size(ppu_context* ctx)
{
    uint32_t container_id = LV2_ARG_U32(ctx, 0);
    uint32_t out_addr     = LV2_ARG_PTR(ctx, 1);

    if (container_id == 0 || container_id > SYS_MEMORY_CONTAINER_MAX)
        return (int64_t)(int32_t)CELL_ESRCH;

    sys_mem_container_info* c = &g_sys_mem_containers[container_id - 1];
    if (!c->active)
        return (int64_t)(int32_t)CELL_ESRCH;

    if (out_addr != 0) {
        write_be32x2(out_addr, c->total_size, c->used_size);
    }

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_mmapper_allocate_address
 *
 * r3 = size
 * r4 = flags
 * r5 = alignment
 * r6 = pointer to receive address (u32*)
 * -----------------------------------------------------------------------*/
int64_t sys_mmapper_allocate_address(ppu_context* ctx)
{
    uint32_t size      = LV2_ARG_U32(ctx, 0);
    /* uint32_t flags  = LV2_ARG_U32(ctx, 1); */
    uint32_t alignment = LV2_ARG_U32(ctx, 2);
    uint32_t addr_out  = LV2_ARG_PTR(ctx, 3);

    if (alignment == 0) alignment = 0x10000;
    size = VM_ALIGN_UP(size, alignment);

    bump_lock();

    if (g_sys_mem_bump_ptr == 0)
        g_sys_mem_bump_ptr = SYS_MEM_ALLOC_BASE;

    g_sys_mem_bump_ptr = VM_ALIGN_UP(g_sys_mem_bump_ptr, alignment);

    if (g_sys_mem_bump_ptr + size > SYS_MEM_ALLOC_END) {
        bump_unlock();
        return (int64_t)(int32_t)CELL_ENOMEM;
    }

    uint32_t alloc_addr = g_sys_mem_bump_ptr;
    g_sys_mem_bump_ptr += size;

    bump_unlock();

    /* Commit the reserved region */
    (void)mem_commit_region(alloc_addr, size);

    if (addr_out != 0) {
        write_be32(addr_out, alloc_addr);
    }

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_mmapper_free_address
 *
 * r3 = address
 * -----------------------------------------------------------------------*/
int64_t sys_mmapper_free_address(ppu_context* ctx)
{
    /* uint32_t addr = LV2_ARG_U32(ctx, 0); */
    (void)ctx;
    /* In our bump allocator we don't actually free, just acknowledge */
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_mmapper_allocate_shared_memory
 *
 * r3 = key
 * r4 = size
 * r5 = flags
 * r6 = pointer to receive shared mem ID (u32*)
 * -----------------------------------------------------------------------*/
int64_t sys_mmapper_allocate_shared_memory(ppu_context* ctx)
{
    uint64_t key      = LV2_ARG_U64(ctx, 0);
    uint32_t size     = LV2_ARG_U32(ctx, 1);
    /* uint32_t flags = LV2_ARG_U32(ctx, 2); */
    uint32_t id_out   = LV2_ARG_PTR(ctx, 3);

    int slot = -1;
    for (int i = 0; i < SYS_MMAPPER_SHARED_MAX; i++) {
        if (!g_sys_mmapper_shared[i].active) { slot = i; break; }
    }
    if (slot < 0)
        return (int64_t)(int32_t)CELL_EAGAIN;

    sys_mmapper_shared_info* s = &g_sys_mmapper_shared[slot];
    s->active = 1;
    s->size   = VM_ALIGN_UP(size, VM_PAGE_SIZE);
    s->key    = key;
    s->addr   = 0;

    uint32_t shm_id = (uint32_t)(slot + 1);
    if (id_out != 0) {
        write_be32(id_out, shm_id);
    }

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_mmapper_allocate_memory (lv2 341)
 *
 * r3 = pointer to receive the allocated address (u32*)
 * r4 = size
 *
 * The ABI here was read off the caller rather than a header. GT5P's PDI device
 * worker calls this the moment it starts -- func_00941808 loads r3 with a
 * pointer and r4 with 0x300000, issues the syscall, retries on any non-zero
 * result, and on success immediately does `lwz r29, 0(r29)`, reading back
 * through the pointer it passed in r3.
 *
 * Answering CELL_OK without writing anything is the worst of both worlds: the
 * worker believes it has three megabytes, reads a null buffer back, and exits
 * on the spot -- which leaves the packed-filesystem device with no worker at
 * all and stalls asset loading. Answering an error is worse still, because the
 * caller retries forever.
 *
 * The flat VM has no distinction between reserving and mapping, so this hands
 * back committed guest memory directly and sys_mmapper_allocate_memory_from_
 * container below accepts it as already mapped.
 * -----------------------------------------------------------------------*/
int64_t sys_mmapper_allocate_memory(ppu_context* ctx)
{
    uint32_t addr_out = LV2_ARG_PTR(ctx, 0);
    uint32_t size     = LV2_ARG_U32(ctx, 1);

    if (size == 0)
        return (int64_t)(int32_t)CELL_EINVAL;

    size = VM_ALIGN_UP(size, VM_PAGE_SIZE);

    bump_lock();
    if (g_sys_mem_bump_ptr == 0)
        g_sys_mem_bump_ptr = SYS_MEM_ALLOC_BASE;
    g_sys_mem_bump_ptr = VM_ALIGN_UP(g_sys_mem_bump_ptr, VM_PAGE_SIZE);
    if (g_sys_mem_bump_ptr + size > SYS_MEM_ALLOC_END) {
        bump_unlock();
        return (int64_t)(int32_t)CELL_ENOMEM;
    }
    uint32_t addr = g_sys_mem_bump_ptr;
    g_sys_mem_bump_ptr += size;
    bump_unlock();

    (void)mem_commit_region(addr, size);

    if (addr_out != 0)
        write_be32(addr_out, addr);

    if (MEM_UNLIKELY(mem_log_verbose()))
        mem_trace_mmapper_alloc(size, addr);

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_mmapper_allocate_memory_from_container (lv2 342)
 *
 * The same allocation charged to a container. GT5P calls it straight after 341
 * with the address 341 handed back, so with a flat VM there is nothing further
 * to do -- the memory is already committed and addressable.
 * -----------------------------------------------------------------------*/
int64_t sys_mmapper_allocate_memory_from_container(ppu_context* ctx)
{
    (void)ctx;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * sys_mmapper_map_shared_memory
 *
 * r3 = address (where to map)
 * r4 = shared mem ID
 * r5 = flags
 * -----------------------------------------------------------------------*/
int64_t sys_mmapper_map_shared_memory(ppu_context* ctx)
{
    uint32_t addr   = LV2_ARG_U32(ctx, 0);
    uint32_t shm_id = LV2_ARG_U32(ctx, 1);
    /* uint32_t flags = LV2_ARG_U32(ctx, 2); */

    if (shm_id == 0 || shm_id > SYS_MMAPPER_SHARED_MAX)
        return (int64_t)(int32_t)CELL_ESRCH;

    sys_mmapper_shared_info* s = &g_sys_mmapper_shared[shm_id - 1];
    if (!s->active)
        return (int64_t)(int32_t)CELL_ESRCH;

    /* Commit the memory at the specified address */
    int32_t rc = mem_commit_region(addr, s->size);
    if (rc != CELL_OK)
        return (int64_t)(int32_t)rc;

    s->addr = addr;
    memset(vm_to_host(addr), 0, s->size);

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Registration
 * -----------------------------------------------------------------------*/
void sys_memory_init(lv2_syscall_table* tbl)
{
    memset(g_sys_mem_allocs,     0, sizeof(g_sys_mem_allocs));
    memset(g_sys_mem_containers, 0, sizeof(g_sys_mem_containers));
    memset(g_sys_mmapper_shared, 0, sizeof(g_sys_mmapper_shared));
    memset(s_alloc_hash,         0, sizeof(s_alloc_hash));
    memset(s_page_map,           0, sizeof(s_page_map));
    g_sys_mem_bump_ptr = 0;
    MEM_STORE_RLX_U32(&s_total_allocated, 0);
    s_alloc_cursor.hwm        = 0;
    s_alloc_cursor.hint       = 0;
    s_alloc_cursor.last_slot  = -1;
    memset(&s_mru_snap, 0, sizeof(s_mru_snap));

    lv2_syscall_register(tbl, SYS_MEMORY_ALLOCATE,             sys_memory_allocate);
    lv2_syscall_register(tbl, SYS_MEMORY_FREE,                 sys_memory_free);
    lv2_syscall_register(tbl, SYS_MEMORY_GET_USER_MEMORY_SIZE, sys_memory_get_user_memory_size);
    lv2_syscall_register(tbl, SYS_MEMORY_GET_PAGE_ATTRIBUTE,   sys_memory_get_page_attribute);
    lv2_syscall_register(tbl, SYS_MEMORY_CONTAINER_CREATE,     sys_memory_container_create);
    lv2_syscall_register(tbl, SYS_MEMORY_CONTAINER_DESTROY,    sys_memory_container_destroy);
    lv2_syscall_register(tbl, SYS_MEMORY_CONTAINER_GET_SIZE,   sys_memory_container_get_size);
    lv2_syscall_register(tbl, SYS_MMAPPER_ALLOCATE_ADDRESS,    sys_mmapper_allocate_address);
    lv2_syscall_register(tbl, SYS_MMAPPER_FREE_ADDRESS,        sys_mmapper_free_address);
    lv2_syscall_register(tbl, SYS_MMAPPER_ALLOCATE_SHARED_MEMORY, sys_mmapper_allocate_shared_memory);
    lv2_syscall_register(tbl, SYS_MMAPPER_MAP_SHARED_MEMORY,  sys_mmapper_map_shared_memory);
    lv2_syscall_register(tbl, 341, sys_mmapper_allocate_memory);
    lv2_syscall_register(tbl, 342, sys_mmapper_allocate_memory_from_container);
}
