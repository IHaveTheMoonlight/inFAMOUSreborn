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

static PPU_MEM_NOINLINE s32 ovis_arg_error(int initialized)
{
    return (s32)(initialized ? CELL_OVIS_ERROR_INVALID_ARGUMENT
                             : CELL_OVIS_ERROR_NOT_INITIALIZED);
}

/* Guest 32-bit store: successful calls stay frameless while slow
 * diagnostics keep the exact vm_write32 side effects. */
static inline s32 ovis_store32(u32 ea, u32 val)
{
    if (PPU_MEM_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                         ppu_mem_coh_maybe_(ea))) {
        vm_write32_slow_(ea, val);
        return CELL_OK;
    }
    const u32 raw = ps3_bswap32(val);
    memcpy(vm_ptr8(ea), &raw, sizeof(raw));
    return CELL_OK;
}

/* Portable noinline without cold placement: Destroy and Invalidate share the
 * exact same initialized check, so Invalidate tail-jumps to one body. */
#if defined(_MSC_VER)
#define OVIS_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define OVIS_NOINLINE __attribute__((noinline))
#else
#define OVIS_NOINLINE
#endif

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
        return ovis_arg_error(s_ovis.initialized);
    return ovis_store32((u32)(uintptr_t)tableSize, 0u);
}

s32 cellOvisCreateOverlay(const void* table, u32 tableSize, CellOvisHandle* handle)
{
    (void)table; (void)tableSize;
    if (PPU_MEM_UNLIKELY(!s_ovis.initialized | !handle))
        return ovis_arg_error(s_ovis.initialized);
    const u32 next = s_ovis.next_handle++;
    return ovis_store32((u32)(uintptr_t)handle, next);
}

OVIS_NOINLINE s32 cellOvisDestroyOverlay(CellOvisHandle handle)
{
    (void)handle;
    if (PPU_MEM_UNLIKELY(!s_ovis.initialized)) return (s32)CELL_OVIS_ERROR_NOT_INITIALIZED;
    return CELL_OK;
}

s32 cellOvisInvalidateOverlay(CellOvisHandle handle)
{
    return cellOvisDestroyOverlay(handle);
}
