/*
 * ps3recomp - cellResc HLE implementation
 *
 * Resolution scaling stub. Since the recompiled game renders through
 * the host GPU, actual rescaling is handled by the host graphics API.
 * This module tracks state so game code that queries RESC works correctly.
 */

#include "cellResc.h"
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_write*: translate + byte-swap */
#include "../../runtime/ps3_log.h"
#include "ps3emu/guest_call.h"   /* ps3_invoke_guest: handlers are guest OPDs */
#include <stdio.h>
#include <string.h>

#if defined(_MSC_VER)
#  include <intrin.h>
#  define RESC_LIKELY(x)   (x)
#  define RESC_UNLIKELY(x) (x)
#  define RESC_NOINLINE    __declspec(noinline)
#  define RESC_NOINLINE_ONLY __declspec(noinline)
#  define RESC_ALIGN64     __declspec(align(64))
#  define RESC_LOAD_RLX32(p)    (*(const volatile int32_t*)(p))
#  define RESC_STORE_RLX32(p,v) (*(volatile int32_t*)(p) = (int32_t)(v))
#else
#  define RESC_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define RESC_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define RESC_NOINLINE    __attribute__((noinline, cold))
#  define RESC_NOINLINE_ONLY __attribute__((noinline))
#  if defined(__GNUC__) || defined(__clang__)
#    define RESC_ALIGN64 __attribute__((aligned(64)))
#  else
#    define RESC_ALIGN64
#  endif
#  define RESC_LOAD_RLX32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#  define RESC_STORE_RLX32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#endif

static int32_t s_resc_verbose = -1;
static inline int resc_log_verbose(void)
{
    int32_t v = RESC_LOAD_RLX32(&s_resc_verbose);
    if (RESC_UNLIKELY(v < 0)) {
        const char* e = getenv("PS3_VERBOSE");
        if (e) v = (e[0] && e[0] != '0') ? 1 : 0;
        else   v = !PS3_ISATTY_STDERR();
        RESC_STORE_RLX32(&s_resc_verbose, v);
    }
    return v;
}

/* Hot call sites only test the cached flag; environment probing and printf
 * formatting stay in outlined cold helpers. */
static inline int resc_log_maybe(void)
{
    return RESC_LOAD_RLX32(&s_resc_verbose) != 0;
}

static RESC_NOINLINE void resc_log_set_display_mode(u32 displayMode)
{
    if (!resc_log_verbose()) return;
    printf("[cellResc] SetDisplayMode(0x%x)\n", displayMode);
}

static RESC_NOINLINE void resc_log_set_buffer_address(void)
{
    if (!resc_log_verbose()) return;
    printf("[cellResc] SetBufferAddress()\n");
}

static RESC_NOINLINE void resc_log_set_src(s32 index)
{
    if (!resc_log_verbose()) return;
    printf("[cellResc] SetSrc(index=%d)\n", index);
}

static RESC_NOINLINE void resc_log_set_src_detail(s32 index, const CellRescSrc* s)
{
    if (!resc_log_verbose()) return;
    printf("[cellResc] SetSrc(%d): offset=0x%X pitch=%u %ux%u fmt=%u\n", index,
           s->offset, s->pitch, s->width, s->height, s->format);
}

static RESC_NOINLINE void resc_log_set_dsts(u32 displayMode)
{
    if (!resc_log_verbose()) return;
    printf("[cellResc] SetDsts(mode=0x%x)\n", displayMode);
}

static RESC_NOINLINE void resc_log_set_flip_handler(u32 opd)
{
    if (!resc_log_verbose()) return;
    printf("[cellResc] SetFlipHandler(opd=0x%08X)\n", opd);
}

static RESC_NOINLINE void resc_log_set_vblank_handler(u32 opd)
{
    if (!resc_log_verbose()) return;
    printf("[cellResc] SetVBlankHandler(opd=0x%08X)\n", opd);
}

static RESC_NOINLINE void resc_log_set_pal_ratio(float ratio)
{
    if (!resc_log_verbose()) return;
    printf("[cellResc] SetPalInterpolateDropFlexRatio(%.2f)\n", ratio);
}

static RESC_NOINLINE void resc_log_interlace_table(u32 tableLen, s32 depth)
{
    if (!resc_log_verbose()) return;
    printf("[cellResc] CreateInterlaceTable(len=%u, depth=%d)\n", tableLen, depth);
}

static RESC_NOINLINE void resc_log_adjust_aspect(float horizontal, float vertical)
{
    if (!resc_log_verbose()) return;
    printf("[cellResc] AdjustAspectRatio(h=%.2f, v=%.2f)\n", horizontal, vertical);
}

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

static int s_initialized = 0;
static CellRescInitConfig s_config;
static u32 s_display_mode = CELL_RESC_1280x720;
static RESC_ALIGN64 CellRescSrc s_src[8]; /* up to 8 color buffers */
static RESC_ALIGN64 CellRescDsts s_dsts[4]; /* one per display mode */
/* Guest OPD addresses, not host function pointers: what a title passes is a
 * guest function descriptor, and calling it as a host pointer is a crash
 * waiting for the first title that sets one. Invoked through ps3_invoke_guest,
 * the same way cellGcmSetFlipHandler's is. */
static u32 s_flip_handler_opd = 0;
static u32 s_vblank_handler_opd = 0;
static u32 s_flip_target = 0;   /* display buffer the next convert-and-flip presents */
static s32 s_flip_status = 0;
static u64 s_last_flip_time = 0;
static float s_aspect_h = 1.0f;
static float s_aspect_v = 1.0f;
static float s_pal_ratio = 0.5f;
static int s_flip_log_count = 0;

/* Claim a pending flip without overwriting a status changed concurrently. */
static inline int resc_try_clear_flip_status(void)
{
#if defined(_MSC_VER)
    return _InterlockedCompareExchange((volatile long*)&s_flip_status, 0, 1) == 1;
#else
    int32_t expected = 1;
    return __atomic_compare_exchange_n(&s_flip_status, &expected, 0, 0,
                                       __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
#endif
}

static RESC_NOINLINE void resc_log_convert_and_flip(s32 index, u32 nbuf)
{
    s_flip_log_count++;
    printf("[cellResc] SetConvertAndFlip(src=%d) -> flip, %u display buffer(s)\n",
           index, nbuf);
}

static RESC_NOINLINE void resc_log_init(void)
{
    printf("[cellResc] Init()\n");
}

static RESC_NOINLINE void resc_log_exit(void)
{
    printf("[cellResc] Exit()\n");
}

/* Single-exit cold logging wrappers. Keeping the log (and its argument spills)
 * behind one outlined tail call lets the hot API body stay a leaf function
 * with no stack frame even with verbose logging enabled. */
static RESC_NOINLINE s32 resc_set_src_logged(s32 index, s32 rc)
{
    resc_log_set_src(index);
    if (rc == CELL_OK)
        resc_log_set_src_detail(index, &s_src[index]);
    return rc;
}

static RESC_NOINLINE s32 resc_create_interlace_table_logged(u32 tableLen,
                                                             s32 depth,
                                                             s32 rc)
{
    resc_log_interlace_table(tableLen, depth);
    return rc;
}

/* Inline SetDsts body shared by the hot entry point and its cold verbose arm.
 * Keeping the log call behind the cold wrapper lets GCC keep the hot entry
 * frame-free instead of reserving the helper call's stack slot up front. */
static inline s32 resc_set_dsts_apply(u32 displayMode, const CellRescDsts* dsts)
{
    if (RESC_UNLIKELY(!s_initialized))
        return (s32)CELL_RESC_ERROR_NOT_INITIALIZED;

    if (RESC_UNLIKELY(!dsts))
        return (s32)CELL_RESC_ERROR_BAD_ARGUMENT;

    /* Map display mode to index */
    int idx = 0;
    if (displayMode & CELL_RESC_720x576) idx = 1;
    else if (displayMode & CELL_RESC_1280x720) idx = 2;
    else if (displayMode & CELL_RESC_1920x1080) idx = 3;

    s_dsts[idx] = *GUEST_PTR(dsts, const CellRescDsts*);
    return CELL_OK;
}

static RESC_NOINLINE s32 resc_set_dsts_logged(u32 displayMode,
                                              const CellRescDsts* dsts)
{
    resc_log_set_dsts(displayMode);
    return resc_set_dsts_apply(displayMode, dsts);
}

/* Guest callback invocation (8 register args) is outlined so its outgoing
 * argument area stays out of the flip hot paths. */
static RESC_NOINLINE_ONLY void resc_invoke_guest_opd(u32 opd)
{
    ps3_invoke_guest(opd, 1, 0, 0, 0, 0, 0, 0, 0);
}

/* Complete an auto-completed flip and fire whichever guest callbacks are
 * registered. Outlined so the common no-handler GetFlipStatus path stays a
 * leaf with no stack frame; the live status load also keeps this a tail call. */
static RESC_NOINLINE_ONLY s32 resc_flip_status_callbacks(void)
{
    if (s_flip_handler_opd)
        resc_invoke_guest_opd(s_flip_handler_opd);
    if (s_vblank_handler_opd)
        resc_invoke_guest_opd(s_vblank_handler_opd);
    return RESC_LOAD_RLX32(&s_flip_status);
}

/* Fast guest stores that tail-call the existing vm_write slow path only when
 * write-watch, reservations or SPU coherence actually need it. */
static RESC_NOINLINE s32 resc_store32_slow_ok(u32 ea, u32 val)
{
    vm_write32_slow_(ea, val);
    return CELL_OK;
}

static inline void resc_store32_direct(u32 ea, u32 val)
{
    const u32 raw = ps3_bswap32(val);
    memcpy(vm_ptr8(ea), &raw, sizeof(raw));
}

static inline s32 resc_store32_ok(u32 ea, u32 val)
{
    if (RESC_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                      ppu_mem_coh_maybe_(ea)))
        return resc_store32_slow_ok(ea, val);
    resc_store32_direct(ea, val);
    return CELL_OK;
}

static RESC_NOINLINE s32 resc_store64_slow_ok(u32 ea, u64 val)
{
    vm_write64_slow_(ea, val);
    return CELL_OK;
}

static inline s32 resc_store64_ok(u32 ea, u64 val)
{
    if (RESC_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                      ppu_mem_coh_maybe_(ea)))
        return resc_store64_slow_ok(ea, val);
    const u64 raw = ps3_bswap64(val);
    memcpy(vm_ptr8(ea), &raw, sizeof(raw));
    return CELL_OK;
}

/* Single-armed-load coherence probe for multi-store fast paths: hoists the
 * armed/weak-sentinel decision out of the per-pointer probes so the hot path
 * carries one coherence gate instead of three duplicated expansions. */
static inline int resc_coh_maybe_any3(u32 a, u32 b, u32 c)
{
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
    const int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (RESC_UNLIKELY(armed <= 0)) {
#if !defined(SPU_COHERENCY_H)
        if (RESC_UNLIKELY(armed < 0))
            return 1;
#endif
        return 0;
    }
    /* Branchless OR: keeps GCC from tail-duplicating the three guest stores
     * down each pointer's coherence arm. Probing address 0 for a NULL out
     * pointer is harmless (the slow arm still skips NULL). */
    return ppu_mem_coh_bit_(a) |
           ppu_mem_coh_bit_(b) |
           ppu_mem_coh_bit_(c);
#else
    return ppu_mem_coh_maybe_(a) |
           ppu_mem_coh_maybe_(b) |
           ppu_mem_coh_maybe_(c);
#endif
}

/* Out-of-line slow arm for the three independent buffer-size outputs: the
 * common no-watch/no-reservation/no-coherence case stores all three directly
 * without a stack frame. */
static RESC_NOINLINE s32 resc_get_buffer_size_slow(u32* colorBufSize,
                                                    u32* vertexBufSize,
                                                    u32* fragmentBufSize)
{
    /* Entry gate already proved at least one hook/coherence condition; the
     * slow writer rechecks per address and skips syncing when none is needed. */
    if (colorBufSize)
        vm_write32_slow_((uint32_t)(uintptr_t)colorBufSize, 1920 * 1080 * 4);
    if (vertexBufSize)
        vm_write32_slow_((uint32_t)(uintptr_t)vertexBufSize, 64 * 1024);
    if (fragmentBufSize)
        vm_write32_slow_((uint32_t)(uintptr_t)fragmentBufSize, 256 * 1024);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

s32 cellRescInit(const CellRescInitConfig* initConfig)
{
    resc_log_init();

    if (s_initialized)
        return (s32)CELL_RESC_ERROR_REINITIALIZED;

    if (!initConfig)
        return (s32)CELL_RESC_ERROR_BAD_ARGUMENT;

    s_config = *GUEST_PTR(initConfig, const CellRescInitConfig*);
    memset(s_src, 0, sizeof(s_src));
    memset(s_dsts, 0, sizeof(s_dsts));
    s_flip_handler_opd = 0;
    s_vblank_handler_opd = 0;
    s_flip_target = 0;
    s_flip_status = 0;
    s_last_flip_time = 0;
    s_aspect_h = 1.0f;
    s_aspect_v = 1.0f;
    s_initialized = 1;
    return CELL_OK;
}

void cellRescExit(void)
{
    resc_log_exit();
    s_initialized = 0;
}

s32 cellRescSetDisplayMode(u32 displayMode)
{
    if (RESC_UNLIKELY(resc_log_maybe()))
        resc_log_set_display_mode(displayMode);

    if (RESC_UNLIKELY(!s_initialized))
        return (s32)CELL_RESC_ERROR_NOT_INITIALIZED;

    s_display_mode = displayMode;
    return CELL_OK;
}

s32 cellRescGetNumColorBuffers(u32 displayMode, u32 palTemporalMode, u32* numBufs)
{
    (void)displayMode;

    if (RESC_UNLIKELY(!numBufs))
        return (s32)CELL_RESC_ERROR_BAD_ARGUMENT;

    /* PAL interpolation modes (2..4) need 6 buffers, others need 2 */
    u32 count = ((palTemporalMode - CELL_RESC_PAL_60_INTERPOLATE) <=
                 (CELL_RESC_PAL_60_INTERPOLATE_DROP_FLEXIBLE -
                  CELL_RESC_PAL_60_INTERPOLATE)) ? 6u : 2u;
    return resc_store32_ok((uint32_t)(uintptr_t)numBufs, count);
}

s32 cellRescGetBufferSize(u32* colorBufSize, u32* vertexBufSize, u32* fragmentBufSize)
{
    if (RESC_UNLIKELY(!s_initialized))
        return (s32)CELL_RESC_ERROR_NOT_INITIALIZED;

    const u32 color_ea = (u32)(uintptr_t)colorBufSize;
    const u32 vertex_ea = (u32)(uintptr_t)vertexBufSize;
    const u32 fragment_ea = (u32)(uintptr_t)fragmentBufSize;
    if (RESC_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                      resc_coh_maybe_any3(color_ea, vertex_ea, fragment_ea)))
        return resc_get_buffer_size_slow(colorBufSize, vertexBufSize,
                                         fragmentBufSize);

    /* Provide reasonable buffer sizes for state tracking. Resolve vm_base once
     * for all three stores instead of reloading it on each branch. */
    u8* const base = vm_base;
    if (color_ea) {
        const u32 raw = ps3_bswap32(1920 * 1080 * 4); /* RGBA 1080p */
        memcpy(base + color_ea, &raw, sizeof(raw));
    }
    if (vertex_ea) {
        const u32 raw = ps3_bswap32(64 * 1024); /* 64KB vertex buffer */
        memcpy(base + vertex_ea, &raw, sizeof(raw));
    }
    if (fragment_ea) {
        const u32 raw = ps3_bswap32(256 * 1024); /* 256KB fragment shader */
        memcpy(base + fragment_ea, &raw, sizeof(raw));
    }

    return CELL_OK;
}

s32 cellRescSetBufferAddress(void* colorBuf, void* vertexBuf, void* fragmentBuf)
{
    (void)colorBuf;
    (void)vertexBuf;
    (void)fragmentBuf;

    if (RESC_UNLIKELY(resc_log_maybe()))
        resc_log_set_buffer_address();

    if (RESC_UNLIKELY(!s_initialized))
        return (s32)CELL_RESC_ERROR_NOT_INITIALIZED;

    /* In host-GPU mode we don't use these buffers directly */
    return CELL_OK;
}

s32 cellRescSetSrc(s32 index, const CellRescSrc* src)
{
    s32 rc;
    if (RESC_UNLIKELY(!s_initialized)) {
        rc = (s32)CELL_RESC_ERROR_NOT_INITIALIZED;
    } else if (RESC_UNLIKELY(!src || (u32)index >= 8u)) {
        rc = (s32)CELL_RESC_ERROR_BAD_ARGUMENT;
    } else {
        /* Decoded to host order: the guest struct is big-endian. Read the whole
         * 16-byte struct as two words instead of four separate address
         * translations, then write the host struct as two words as well. */
        const u32 ea = (u32)(uintptr_t)src;
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        u32 raw[4];
        memcpy(raw, vm_ptr8(ea), sizeof(raw));
        const u32 wh = ps3_bswap32(raw[2]);
        const u32 fmt = ps3_bswap32(raw[0]);
        const u32 pitch = ps3_bswap32(raw[1]);
        const u32 offset = ps3_bswap32(raw[3]);
        s_src[index].format = fmt;
        s_src[index].pitch  = pitch;
        s_src[index].width  = (u16)(wh >> 16);
        s_src[index].height = (u16)(wh & 0xFFFFu);
        s_src[index].offset = offset;
#else
        u64 lo_raw, hi_raw;
        memcpy(&lo_raw, vm_ptr8(ea), sizeof(lo_raw));
        memcpy(&hi_raw, vm_ptr8(ea) + 8, sizeof(hi_raw));
        /* Big-endian format||pitch word becomes (format << 32) | pitch after one
         * bswap64; rotate halves into the little-endian host order pitch||format. */
        const u64 lo_swapped = ps3_bswap64(lo_raw);
        const u64 lo = (lo_swapped >> 32) | (lo_swapped << 32);
        const u32 wh = ps3_bswap32((u32)hi_raw);
        const u32 offset = ps3_bswap32((u32)(hi_raw >> 32));
        /* Host struct is format, pitch, width, height, offset (4/4/2/2/4, no
         * padding): compose two 64-bit words for the 16-byte destination. */
        const u32 wh_host = (wh >> 16) | (wh << 16);
        const u64 hi = (u64)wh_host | ((u64)offset << 32);
        u8* dst = (u8*)&s_src[index];
        memcpy(dst, &lo, sizeof(lo));
        memcpy(dst + 8, &hi, sizeof(hi));
#endif
        rc = CELL_OK;
    }

    if (RESC_UNLIKELY(resc_log_maybe()))
        return resc_set_src_logged(index, rc);
    return rc;
}

s32 cellRescSetDsts(u32 displayMode, const CellRescDsts* dsts)
{
    if (RESC_UNLIKELY(resc_log_maybe()))
        return resc_set_dsts_logged(displayMode, dsts);
    return resc_set_dsts_apply(displayMode, dsts);
}

s32 cellRescSetConvertAndFlip(s32 index)
{
    if (RESC_UNLIKELY(!s_initialized))
        return (s32)CELL_RESC_ERROR_NOT_INITIALIZED;

    /* This is a real flip, not bookkeeping. A title that presents through RESC
     * -- Virtua Fighter 5 does -- renders into an off-screen surface and asks
     * RESC to scale it into a display buffer and show it. Tracking a counter
     * here and returning CELL_OK meant no flip ever reached cellGcm, so the
     * title's frame loop never closed: nothing retired, and it kept appending
     * to a command buffer it could never reclaim.
     *
     * ponytail: the convert half is deliberately not emitted -- the backend
     * already presents at the output resolution, so RESC's scale is a no-op for
     * us. What must happen is the flip. Rotate through the display buffers the
     * title registered, the way RESC's own double/triple buffering does. Emit a
     * real conversion draw if a title ever needs RESC's PAL/interlace modes
     * rather than a plain scale. */
    extern s32 cellGcmSetFlipCommand(u32 bufferId);
    extern u32 cellGcm_display_buffer_count(void);
    u32 nbuf = cellGcm_display_buffer_count();
    if (RESC_LIKELY(nbuf != 0)) {
        u32 idx = s_flip_target;
        if (RESC_UNLIKELY(idx >= nbuf)) idx %= nbuf;
        cellGcmSetFlipCommand(idx);
        idx++;
        if (idx >= nbuf) idx = 0;
        s_flip_target = idx;
    }

    RESC_STORE_RLX32(&s_flip_status, 0);      /* flip complete */
    s_last_flip_time++;

    if (RESC_UNLIKELY(s_flip_log_count < 4))
        resc_log_convert_and_flip(index, nbuf);

    if (RESC_UNLIKELY(s_flip_handler_opd))
        resc_invoke_guest_opd(s_flip_handler_opd);

    return CELL_OK;
}

s32 cellRescSetFlipHandler(void (*handler)(u32))
{
    s_flip_handler_opd = (u32)(uintptr_t)handler;
    if (RESC_UNLIKELY(resc_log_maybe()))
        resc_log_set_flip_handler(s_flip_handler_opd);
    return CELL_OK;
}

s32 cellRescSetVBlankHandler(void (*handler)(u32))
{
    s_vblank_handler_opd = (u32)(uintptr_t)handler;
    if (RESC_UNLIKELY(resc_log_maybe()))
        resc_log_set_vblank_handler(s_vblank_handler_opd);
    return CELL_OK;
}

s32 cellRescGetDisplayMode(u32* displayMode)
{
    if (RESC_UNLIKELY(!displayMode))
        return (s32)CELL_RESC_ERROR_BAD_ARGUMENT;

    return resc_store32_ok((uint32_t)(uintptr_t)displayMode, s_display_mode);
}

s32 cellRescGetLastFlipTime(u64* time)
{
    if (RESC_UNLIKELY(!time))
        return (s32)CELL_RESC_ERROR_BAD_ARGUMENT;

    return resc_store64_ok((uint32_t)(uintptr_t)time, s_last_flip_time);
}

void cellRescResetFlipStatus(void)
{
    RESC_STORE_RLX32(&s_flip_status, 1); /* waiting for next flip */
}

s32 cellRescGetFlipStatus(void)
{
    /* Auto-complete pending flips when polled, so games don't stall
     * waiting for events in the null renderer. */
    s32 status = RESC_LOAD_RLX32(&s_flip_status);
    if (RESC_LIKELY(status != 1))
        return status;
    if (RESC_UNLIKELY(!resc_try_clear_flip_status()))
        return RESC_LOAD_RLX32(&s_flip_status);
    s_last_flip_time++;
    if (RESC_UNLIKELY((s_flip_handler_opd | s_vblank_handler_opd) != 0u))
        return resc_flip_status_callbacks();
    return RESC_LOAD_RLX32(&s_flip_status);
}

s32 cellRescSetPalInterpolateDropFlexRatio(float ratio)
{
    if (RESC_UNLIKELY(resc_log_maybe()))
        resc_log_set_pal_ratio(ratio);
    s_pal_ratio = ratio;
    return CELL_OK;
}

s32 cellRescCreateInterlaceTable(void* buf, float ea, u32 tableLen, s32 depth)
{
    (void)ea;

    s32 rc = CELL_OK;
    if (RESC_UNLIKELY(!buf)) {
        rc = (s32)CELL_RESC_ERROR_BAD_ARGUMENT;
    } else {
        /* Fill with simple linear interpolation weights (double reciprocal matches float div) */
        float* table = (float*)buf;
        const double inv = 1.0 / (double)(tableLen > 1 ? tableLen - 1 : 1);
        for (u32 i = 0; i < tableLen; i++)
            table[i] = (float)((double)i * inv);
    }

    if (RESC_UNLIKELY(resc_log_maybe()))
        return resc_create_interlace_table_logged(tableLen, depth, rc);
    return rc;
}

s32 cellRescAdjustAspectRatio(float horizontal, float vertical)
{
    if (RESC_UNLIKELY(resc_log_maybe()))
        resc_log_adjust_aspect(horizontal, vertical);

    if (RESC_UNLIKELY(!s_initialized))
        return (s32)CELL_RESC_ERROR_NOT_INITIALIZED;

    s_aspect_h = horizontal;
    s_aspect_v = vertical;
    return CELL_OK;
}
