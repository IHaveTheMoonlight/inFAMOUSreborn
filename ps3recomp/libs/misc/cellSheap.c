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
    int in_use;
    u8* base;
    u32 totalSize;
    u32 alignMask;  /* alignment - 1; offset is always kept aligned to it */
    u32 offset;     /* bump pointer offset from base */
    int blockCount;
    /* Pointers stay sorted by bump address; sizes mirror the same index. */
    uintptr_t blockPtrs[CELL_SHEAP_BLOCK_MAX];
    u32 blockSizes[CELL_SHEAP_BLOCK_MAX];
} SheapState;

static SheapState s_heaps[CELL_SHEAP_MAX];

static inline u32 sheap_align_up(u32 val, u32 alignMask)
{
    return (val + alignMask) & ~alignMask;
}

static PPU_MEM_NOINLINE void sheap_trace_initialize(void)
{
    printf("[cellSheap] Initialize()\n");
}

static PPU_MEM_NOINLINE void sheap_trace_finalize(u32 handle)
{
    printf("[cellSheap] Finalize(%u)\n", handle);
}

/* API */

s32 cellSheapInitialize(const CellSheapAttr* attr, CellSheapHandle* handle)
{
    sheap_trace_initialize();

    /* CellSheapAttr is { void* heapBase; u32 heapSize; u32 align; ... } --
     * the base is a 4-byte EA to the guest and 8 bytes to us, so every
     * field after it is at a different offset. Read by guest offset. */
    u32 attr_ea   = GUEST_EA(attr);
    u32 heap_base = attr_ea ? vm_read32(attr_ea + 0) : 0;
    u32 heap_size = attr_ea ? vm_read32(attr_ea + 4) : 0;
    u32 attr_algn = attr_ea ? vm_read32(attr_ea + 8) : 0;

    if (PPU_MEM_UNLIKELY(!attr || !handle || !heap_base || heap_size == 0))
        return (s32)CELL_SHEAP_ERROR_INVAL;

    u32 alignment = attr_algn;
    if (alignment == 0) alignment = 16;
    if (PPU_MEM_UNLIKELY(alignment & (alignment - 1)))
        return (s32)CELL_SHEAP_ERROR_ALIGN;

    for (int i = 0; i < CELL_SHEAP_MAX; i++) {
        SheapState* h = &s_heaps[i];
        if (!h->in_use) {
            h->in_use = 1;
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
    const u32 alignMask = h->alignMask;
    /* offset starts at 0 and only advances by aligned sizes, so it stays aligned. */
    const u32 aligned_offset = h->offset;
    const u32 aligned_size = sheap_align_up(size, alignMask);

    if (aligned_offset + aligned_size > h->totalSize)
        return NULL;

    const int count = h->blockCount;
    if (PPU_MEM_UNLIKELY(count >= CELL_SHEAP_BLOCK_MAX))
        return NULL;

    void* ptr = h->base + aligned_offset;
    h->blockPtrs[count] = (uintptr_t)ptr;
    h->blockSizes[count] = aligned_size;
    h->blockCount = count + 1;
    h->offset = aligned_offset + aligned_size;

    return ptr;
}

s32 cellSheapFree(CellSheapHandle handle, void* ptr)
{
    if (PPU_MEM_UNLIKELY(handle >= CELL_SHEAP_MAX || !s_heaps[handle].in_use ||
                         !ptr))
        return (s32)CELL_SHEAP_ERROR_INVAL;

    SheapState* h = &s_heaps[handle];
    const int count = h->blockCount;
    const uintptr_t target = (uintptr_t)ptr;

    /* LIFO free is the common case: last table entry, no shifting needed. */
    if (count > 0 && h->blockPtrs[count - 1] == target) {
        h->blockCount = count - 1;
        return CELL_OK;
    }

    int lo = 0;
    int hi = count;

    while (lo < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (h->blockPtrs[mid] < target)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < count && h->blockPtrs[lo] == target) {
        const int tail = count - lo - 1;
        if (tail == 1) {
            h->blockPtrs[lo] = h->blockPtrs[lo + 1];
            h->blockSizes[lo] = h->blockSizes[lo + 1];
        } else if (tail > 1) {
            memmove(&h->blockPtrs[lo], &h->blockPtrs[lo + 1],
                    (size_t)tail * sizeof(h->blockPtrs[0]));
            memmove(&h->blockSizes[lo], &h->blockSizes[lo + 1],
                    (size_t)tail * sizeof(h->blockSizes[0]));
        }
        h->blockCount = count - 1;
        return CELL_OK;
    }
    return (s32)CELL_SHEAP_ERROR_INVAL;
}

static inline s32 sheap_query_max_impl(CellSheapHandle handle, u32* maxFree)
{
    if (PPU_MEM_UNLIKELY(handle >= CELL_SHEAP_MAX || !s_heaps[handle].in_use ||
                         !maxFree))
        return (s32)CELL_SHEAP_ERROR_INVAL;

    const SheapState* h = &s_heaps[handle];
    const u32 offset = h->offset;
    vm_write32((u32)(uintptr_t)maxFree,
               (offset < h->totalSize) ? h->totalSize - offset : 0);
    return CELL_OK;
}

s32 cellSheapQueryMax(CellSheapHandle handle, u32* maxFree)
{
    return sheap_query_max_impl(handle, maxFree);
}

s32 cellSheapQueryFree(CellSheapHandle handle, u32* freeBytes)
{
    /* Same as QueryMax for bump allocator */
    return sheap_query_max_impl(handle, freeBytes);
}
