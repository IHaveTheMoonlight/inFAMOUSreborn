/*
 * ps3recomp - cellOvis HLE implementation
 *
 * Stub. Init/term work, overlay creation succeeds as no-op.
 */

#include "cellOvis.h"
#include <stdio.h>
#include "../../runtime/ppu/ppu_memory.h"   /* vm_write*: guest EA -> host, byte-swapped */

/* Internal state */

/* Keep the init flag and handle counter in one cache line. */
static struct {
    u32 next_handle;
    int initialized;
} s_ovis = { 1u, 0 };

static PPU_MEM_NOINLINE void ovis_trace_init(void)
{
    puts("[cellOvis] Init()");
}

static PPU_MEM_NOINLINE void ovis_trace_term(void)
{
    puts("[cellOvis] Term()");
}

/* API */

s32 cellOvisInit(void)
{
    ovis_trace_init();
    if (PPU_MEM_UNLIKELY(s_ovis.initialized))
        return (s32)CELL_OVIS_ERROR_ALREADY_INITIALIZED;
    s_ovis.initialized = 1;
    s_ovis.next_handle = 1;
    return CELL_OK;
}

s32 cellOvisTerm(void)
{
    ovis_trace_term();
    s_ovis.initialized = 0;
    return CELL_OK;
}

s32 cellOvisGetOverlayTableSize(const char* filePath, u32* tableSize)
{
    (void)filePath;
    if (PPU_MEM_UNLIKELY(!s_ovis.initialized | !tableSize))
        return (s32)(!s_ovis.initialized ? CELL_OVIS_ERROR_NOT_INITIALIZED
                                         : CELL_OVIS_ERROR_INVALID_ARGUMENT);
    vm_write32((u32)(uintptr_t)tableSize, (u32)0);
    return CELL_OK;
}

s32 cellOvisCreateOverlay(const void* table, u32 tableSize, CellOvisHandle* handle)
{
    (void)table; (void)tableSize;
    if (PPU_MEM_UNLIKELY(!s_ovis.initialized | !handle))
        return (s32)(!s_ovis.initialized ? CELL_OVIS_ERROR_NOT_INITIALIZED
                                         : CELL_OVIS_ERROR_INVALID_ARGUMENT);
    vm_write32((u32)(uintptr_t)handle, (u32)s_ovis.next_handle++);
    return CELL_OK;
}

s32 cellOvisDestroyOverlay(CellOvisHandle handle)
{
    (void)handle;
    if (PPU_MEM_UNLIKELY(!s_ovis.initialized)) return (s32)CELL_OVIS_ERROR_NOT_INITIALIZED;
    return CELL_OK;
}

s32 cellOvisInvalidateOverlay(CellOvisHandle handle)
{
    (void)handle;
    if (PPU_MEM_UNLIKELY(!s_ovis.initialized)) return (s32)CELL_OVIS_ERROR_NOT_INITIALIZED;
    return CELL_OK;
}
