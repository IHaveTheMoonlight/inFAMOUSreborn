/*
 * ps3recomp - cellSheap HLE implementation
 *
 * Simple bump allocator backed by a user-supplied buffer.
 * Uses a block tracking table for free/query support.
 */

#include "cellSheap.h"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "../../runtime/ppu/ppu_memory.h"   /* vm_write*: guest EA -> host, byte-swapped */
#include "../guest_struct.h"   /* GUEST_EA, guest_struct_load/store */

/* Internal state */

typedef struct {
    u8* base;
    u32 totalSize;
    u32 alignMask;  /* alignment - 1; offset is always kept aligned to it */
    u32 offset;     /* bump pointer offset from base */
    u32 blockCount;
    u32 in_use;
} SheapState;

/* Keep the small headers apart from the block table: both array strides are
 * then powers of two (32 and 2048 bytes), so indexing is shifts instead of
 * multiplies on every allocate/free. Pointers stay sorted by bump address. */
static SheapState s_heaps[CELL_SHEAP_MAX];
static uintptr_t s_blockPtrs[CELL_SHEAP_MAX][CELL_SHEAP_BLOCK_MAX];

static inline u32 sheap_align_up(u32 val, u32 alignMask)
{
    return (val + alignMask) & ~alignMask;
}

static PPU_MEM_NOINLINE void sheap_trace_initialize(void)
{
    puts("[cellSheap] Initialize()");
}

static PPU_MEM_NOINLINE void sheap_trace_finalize(u32 handle)
{
    printf("[cellSheap] Finalize(%u)\n", handle);
}

/* Portable noinline without moving the shared query body to the cold section. */
#if defined(_MSC_VER)
#define SHEAP_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define SHEAP_NOINLINE __attribute__((noinline))
#else
#define SHEAP_NOINLINE
#endif

/* API */

s32 cellSheapInitialize(const CellSheapAttr* attr, CellSheapHandle* handle)
{
    sheap_trace_initialize();

    /* CellSheapAttr is { void* heapBase; u32 heapSize; u32 align; ... } --
     * the base is a 4-byte EA to the guest and 8 bytes to us, so every
     * field after it is at a different offset. Read by guest offset. */
    u32 attr_ea   = GUEST_EA(attr);
    u32 heap_base = 0, heap_size = 0, attr_algn = 0;
    if (attr_ea) {
        const uint64_t base_size = vm_read64(attr_ea);
        heap_base = (u32)(base_size >> 32);
        heap_size = (u32)base_size;
        attr_algn = vm_read32(attr_ea + 8);
    }

    if (PPU_MEM_UNLIKELY(!attr || !handle || !heap_base || heap_size == 0))
        return (s32)CELL_SHEAP_ERROR_INVAL;

    u32 alignment = attr_algn;
    if (alignment == 0) alignment = 16;
    if (PPU_MEM_UNLIKELY(alignment & (alignment - 1)))
        return (s32)CELL_SHEAP_ERROR_ALIGN;

    for (int i = 0; i < CELL_SHEAP_MAX; i++) {
        SheapState* h = &s_heaps[i];
        if (!h->in_use) {
            h->in_use = 1u;
            h->base = vm_base + heap_base;
            h->totalSize = heap_size;
            h->alignMask = alignment - 1u;
            h->offset = 0;
            h->blockCount = 0;
            vm_write32((u32)(uintptr_t)handle, (u32)i);
            return CELL_OK;
        }
    }
    return (s32)CELL_SHEAP_ERROR_NOMEM;
}

s32 cellSheapFinalize(CellSheapHandle handle)
{
    sheap_trace_finalize(handle);
    if (PPU_MEM_UNLIKELY(handle >= CELL_SHEAP_MAX || !s_heaps[handle].in_use))
        return (s32)CELL_SHEAP_ERROR_INVAL;
    s_heaps[handle].in_use = 0;
    return CELL_OK;
}

void* cellSheapAllocate(CellSheapHandle handle, u32 size)
{
    if (PPU_MEM_UNLIKELY(handle >= CELL_SHEAP_MAX || !s_heaps[handle].in_use))
        return NULL;

    SheapState* h = &s_heaps[handle];
    /* offset starts at 0 and only advances by aligned sizes, so it stays aligned. */
    const u32 aligned_offset = h->offset;
    const u32 aligned_size = sheap_align_up(size, h->alignMask);

    if (PPU_MEM_UNLIKELY(aligned_size > h->totalSize - aligned_offset))
        return NULL;

    const u32 count = h->blockCount;
    if (PPU_MEM_UNLIKELY(count >= CELL_SHEAP_BLOCK_MAX))
        return NULL;

    void* ptr = h->base + aligned_offset;
    s_blockPtrs[handle][count] = (uintptr_t)ptr;
    h->blockCount = count + 1u;
    h->offset = aligned_offset + aligned_size;

    return ptr;
}

/* Out-of-order frees are rare; keep the binary search, memmove and their
 * register/stack setup out of the LIFO fast path. */
static PPU_MEM_NOINLINE s32 sheap_free_slow(SheapState* h, uintptr_t* blocks,
                                            u32 count, uintptr_t target)
{
    u32 lo = 0;
    u32 hi = count;

    while (lo < hi) {
        const u32 mid = lo + ((hi - lo) >> 1);
        if (blocks[mid] < target)
            lo = mid + 1u;
        else
            hi = mid;
    }
    if (lo < count && blocks[lo] == target) {
        const u32 tail = count - lo - 1u;
        if (tail == 1u) {
            blocks[lo] = blocks[lo + 1u];
        } else if (tail > 1u) {
            memmove(&blocks[lo], &blocks[lo + 1u],
                    (size_t)tail * sizeof(blocks[0]));
        }
        h->blockCount = count - 1u;
        return CELL_OK;
    }
    return (s32)CELL_SHEAP_ERROR_INVAL;
}

s32 cellSheapFree(CellSheapHandle handle, void* ptr)
{
    if (PPU_MEM_UNLIKELY(handle >= CELL_SHEAP_MAX || !s_heaps[handle].in_use ||
                         !ptr))
        return (s32)CELL_SHEAP_ERROR_INVAL;

    SheapState* const h = &s_heaps[handle];
    uintptr_t* const blocks = s_blockPtrs[handle];
    const u32 count = h->blockCount;
    const uintptr_t target = (uintptr_t)ptr;

    /* LIFO free is the common case: last table entry, no shifting needed. */
    if (count > 0 && blocks[count - 1u] == target) {
        h->blockCount = count - 1u;
        return CELL_OK;
    }
    return sheap_free_slow(h, blocks, count, target);
}

/* Tail-called store slow path keeps the common query frameless. */
static PPU_MEM_NOINLINE s32 sheap_store_max_slow(u32 ea, u32 free_bytes)
{
    vm_write32_slow_(ea, free_bytes);
    return CELL_OK;
}

static inline s32 sheap_query_max_impl(CellSheapHandle handle, u32* maxFree)
{
    if (PPU_MEM_UNLIKELY(handle >= CELL_SHEAP_MAX || !s_heaps[handle].in_use ||
                         !maxFree))
        return (s32)CELL_SHEAP_ERROR_INVAL;

    const SheapState* h = &s_heaps[handle];
    /* offset never exceeds totalSize, so the subtraction cannot wrap. */
    const u32 free_bytes = h->totalSize - h->offset;
    const u32 ea = (u32)(uintptr_t)maxFree;
    if (PPU_MEM_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                         ppu_mem_coh_maybe_(ea)))
        return sheap_store_max_slow(ea, free_bytes);
    const u32 raw = ps3_bswap32(free_bytes);
    memcpy(vm_ptr8(ea), &raw, sizeof(raw));
    return CELL_OK;
}

SHEAP_NOINLINE s32 cellSheapQueryMax(CellSheapHandle handle, u32* maxFree)
{
    return sheap_query_max_impl(handle, maxFree);
}

s32 cellSheapQueryFree(CellSheapHandle handle, u32* freeBytes)
{
    /* Same as QueryMax for bump allocator; tail-call the shared query body. */
    return cellSheapQueryMax(handle, freeBytes);
}
