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

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables per-call logs. */
static int s_freetype_verbose = -1;
static inline int freetype_trace_on(void)
{
#if defined(__GNUC__) || defined(__clang__)
    int v = __atomic_load_n(&s_freetype_verbose, __ATOMIC_RELAXED);
    if (PPU_MEM_UNLIKELY(v < 0)) {
        const char* e = getenv("PS3_VERBOSE");
        v = (e && e[0] && e[0] != '0') ? 1 : 0;
        __atomic_store_n(&s_freetype_verbose, v, __ATOMIC_RELAXED);
    }
    return v;
#else
    int v = s_freetype_verbose;
    if (v < 0) {
        const char* e = getenv("PS3_VERBOSE");
        v = (e && e[0] && e[0] != '0') ? 1 : 0;
        s_freetype_verbose = v;
    }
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

static inline void freetype_store_words_be(u8* dst, const u32* words, u32 n)
{
    for (u32 i = 0; i < n; i++) {
        u32 raw = ps3_bswap32(words[i]);
        memcpy(dst + (size_t)i * 4u, &raw, 4u);
    }
}

/* Batch-store big-endian guest words (nwords <= 8 per chunk), preserving
 * WWATCH, SPU coherence and PPU reservation semantics. */
static void freetype_store_words(u32 ea, const u32* words, u32 nwords)
{
    if (!ea || !nwords) return;
    while (nwords > 0u) {
        u32 chunk = nwords > 8u ? 8u : nwords;
        size_t len = (size_t)chunk * 4u;
        if (PPU_MEM_UNLIKELY(g_ww_hi && ea < g_ww_hi &&
                             (u64)ea + (u64)len > g_ww_lo)) {
            for (u32 i = 0; i < chunk; i++)
                PS3_WW_CHECK(ea + i * 4u, words[i], 4);
        }
        if (PPU_MEM_UNLIKELY(vm_block_reserved(ea, len))) {
            u8 be[32];
            freetype_store_words_be(be, words, chunk);
            vm_memcpy_to(ea, be, len);
        } else {
            freetype_store_words_be(vm_ptr8(ea), words, chunk);
        }
        if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
            for (u32 i = 0; i < chunk; i++)
                ppu_resv_break_store(ea + i * 4u);
        }
        ea += chunk * 4u;
        words += chunk;
        nwords -= chunk;
    }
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

s32 cellFreeTypeGetVersion(CellFreeTypeVersion* version)
{
    if (!version) return (s32)CELL_FREETYPE_ERROR_INVALID_ARGUMENT;

    /* PS3 firmware 4.x ships FreeType 2.4.12 */
    u32 words[3] = { 2u, 4u, 12u }; /* major, minor, patch */
    freetype_store_words((u32)(uintptr_t)version, words, 3u);
    return CELL_OK;
}

s32 cellFreeTypeGetLibrary(CellFreeTypeLibrary* lib)
{
    if (!lib) return (s32)CELL_FREETYPE_ERROR_INVALID_ARGUMENT;
    if (!s_initialized) return (s32)CELL_FREETYPE_ERROR_NOT_INITIALIZED;
    vm_write32((u32)(uintptr_t)lib, s_lib);
    return CELL_OK;
}
