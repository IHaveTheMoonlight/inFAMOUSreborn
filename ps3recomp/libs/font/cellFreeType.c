/*
 * ps3recomp - cellFreeType HLE implementation
 *
 * Minimal wrapper around FreeType2 library.
 * Reports FreeType 2.4.12 (the version shipped with PS3 firmware 4.x).
 */

#include "cellFreeType.h"
#include <stdio.h>
#include <stdlib.h>   /* getenv -- cached one-time below */
#include <string.h>
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_write*: guest EA -> host */

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables per-call logs.
 * The getenv probe is kept out of line so API entry points only pay one
 * relaxed load and a predicted-not-taken branch. */
static int s_freetype_verbose = -1;
static PPU_MEM_NOINLINE int freetype_trace_probe(void)
{
    const char* e = getenv("PS3_VERBOSE");
    int v = (e && e[0] && e[0] != '0') ? 1 : 0;
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&s_freetype_verbose, v, __ATOMIC_RELAXED);
#else
    s_freetype_verbose = v;
#endif
    return v;
}

static inline int freetype_trace_on(void)
{
#if defined(__GNUC__) || defined(__clang__)
    int v = __atomic_load_n(&s_freetype_verbose, __ATOMIC_RELAXED);
    if (PPU_MEM_UNLIKELY(v < 0))
        v = freetype_trace_probe();
    return v;
#else
    int v = s_freetype_verbose;
    if (PPU_MEM_UNLIKELY(v < 0))
        v = freetype_trace_probe();
    return v;
#endif
}

/* Cold trace helpers keep formatting/code size out of the hot frames. */
static PPU_MEM_NOINLINE void freetype_trace_init(void)
{
    printf("[cellFreeType] Init()\n");
}
static PPU_MEM_NOINLINE void freetype_trace_end(void)
{
    printf("[cellFreeType] End()\n");
}

/* Internal state */

static int s_initialized = 0;
static CellFreeTypeLibrary s_lib = 0;

/* API */

s32 cellFreeTypeInit(const CellFreeTypeConfig* config, CellFreeTypeLibrary* lib)
{
    (void)config;
    if (PPU_MEM_UNLIKELY(freetype_trace_on()))
        freetype_trace_init();

    if (s_initialized)
        return (s32)CELL_FREETYPE_ERROR_ALREADY_INITIALIZED;

    s_initialized = 1;
    s_lib = 1;
    if (lib) vm_write32((u32)(uintptr_t)lib, s_lib);
    return CELL_OK;
}

s32 cellFreeTypeEnd(CellFreeTypeLibrary lib)
{
    (void)lib;
    if (PPU_MEM_UNLIKELY(freetype_trace_on()))
        freetype_trace_end();
    s_initialized = 0;
    s_lib = 0;
    return CELL_OK;
}

/* PS3 firmware 4.x ships FreeType 2.4.12; pre-swapped BE struct bytes. */
static const u8 k_freetype_version_be[12] = {
    0, 0, 0, 2u,  0, 0, 0, 4u,  0, 0, 0, 12u
};

static PPU_MEM_NOINLINE void freetype_version_store_slow(u32 ea)
{
    if (g_ww_hi && ea < g_ww_hi &&
        (u64)ea + sizeof(k_freetype_version_be) > g_ww_lo) {
        PS3_WW_CHECK(ea + 0u, 2u, 4);
        PS3_WW_CHECK(ea + 4u, 4u, 4);
        PS3_WW_CHECK(ea + 8u, 12u, 4);
    }
    if (vm_block_reserved(ea, sizeof(k_freetype_version_be)))
        vm_memcpy_to(ea, k_freetype_version_be, sizeof(k_freetype_version_be));
    else
        memcpy(vm_ptr8(ea), k_freetype_version_be, sizeof(k_freetype_version_be));
    if (g_resv_store_active > 0) {
        ppu_resv_break_store(ea + 0u);
        ppu_resv_break_store(ea + 4u);
        ppu_resv_break_store(ea + 8u);
    }
}

s32 cellFreeTypeGetVersion(CellFreeTypeVersion* version)
{
    if (!version) return (s32)CELL_FREETYPE_ERROR_INVALID_ARGUMENT;

    u32 ea = (u32)(uintptr_t)version;
    if (PPU_MEM_UNLIKELY((g_ww_hi && ea < g_ww_hi &&
                          (u64)ea + sizeof(k_freetype_version_be) > g_ww_lo) ||
                         g_resv_store_active > 0 ||
                         vm_block_reserved(ea, sizeof(k_freetype_version_be)))) {
        freetype_version_store_slow(ea);
        return CELL_OK;
    }
    memcpy(vm_ptr8(ea), k_freetype_version_be, sizeof(k_freetype_version_be));
    return CELL_OK;
}

s32 cellFreeTypeGetLibrary(CellFreeTypeLibrary* lib)
{
    if (!lib) return (s32)CELL_FREETYPE_ERROR_INVALID_ARGUMENT;
    if (!s_initialized) return (s32)CELL_FREETYPE_ERROR_NOT_INITIALIZED;
    vm_write32((u32)(uintptr_t)lib, s_lib);
    return CELL_OK;
}
