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
#  define RESC_LIKELY(x)   (x)
#  define RESC_UNLIKELY(x) (x)
#  define RESC_LOAD_RLX32(p)    (*(const volatile int32_t*)(p))
#  define RESC_STORE_RLX32(p,v) (*(volatile int32_t*)(p) = (int32_t)(v))
#else
#  define RESC_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define RESC_UNLIKELY(x) __builtin_expect(!!(x), 0)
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

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

static int s_initialized = 0;
static CellRescInitConfig s_config;
static u32 s_display_mode = CELL_RESC_1280x720;
static CellRescSrc s_src[8]; /* up to 8 color buffers */
static CellRescDsts s_dsts[4]; /* one per display mode */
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

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

s32 cellRescInit(const CellRescInitConfig* initConfig)
{
    printf("[cellResc] Init()\n");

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
    printf("[cellResc] Exit()\n");
    s_initialized = 0;
}

s32 cellRescSetDisplayMode(u32 displayMode)
{
    if (RESC_UNLIKELY(resc_log_verbose()))
        printf("[cellResc] SetDisplayMode(0x%x)\n", displayMode);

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
    u32 count = (palTemporalMode >= CELL_RESC_PAL_60_INTERPOLATE &&
                 palTemporalMode <= CELL_RESC_PAL_60_INTERPOLATE_DROP_FLEXIBLE) ? 6u : 2u;
    vm_write32((uint32_t)(uintptr_t)numBufs, count);
    return CELL_OK;
}

s32 cellRescGetBufferSize(u32* colorBufSize, u32* vertexBufSize, u32* fragmentBufSize)
{
    if (RESC_UNLIKELY(!s_initialized))
        return (s32)CELL_RESC_ERROR_NOT_INITIALIZED;

    /* Provide reasonable buffer sizes for state tracking */
    if (colorBufSize)
        vm_write32((uint32_t)(uintptr_t)colorBufSize, 1920 * 1080 * 4); /* RGBA 1080p */
    if (vertexBufSize)
        vm_write32((uint32_t)(uintptr_t)vertexBufSize, 64 * 1024); /* 64KB vertex buffer */
    if (fragmentBufSize)
        vm_write32((uint32_t)(uintptr_t)fragmentBufSize, 256 * 1024); /* 256KB fragment shader */

    return CELL_OK;
}

s32 cellRescSetBufferAddress(void* colorBuf, void* vertexBuf, void* fragmentBuf)
{
    (void)colorBuf;
    (void)vertexBuf;
    (void)fragmentBuf;

    if (RESC_UNLIKELY(resc_log_verbose()))
        printf("[cellResc] SetBufferAddress()\n");

    if (RESC_UNLIKELY(!s_initialized))
        return (s32)CELL_RESC_ERROR_NOT_INITIALIZED;

    /* In host-GPU mode we don't use these buffers directly */
    return CELL_OK;
}

s32 cellRescSetSrc(s32 index, const CellRescSrc* src)
{
    if (RESC_UNLIKELY(resc_log_verbose()))
        printf("[cellResc] SetSrc(index=%d)\n", index);

    if (RESC_UNLIKELY(!s_initialized))
        return (s32)CELL_RESC_ERROR_NOT_INITIALIZED;

    if (RESC_UNLIKELY(!src || index < 0 || index >= 8))
        return (s32)CELL_RESC_ERROR_BAD_ARGUMENT;

    /* Decoded to host order: the guest struct is big-endian. */
    const u32 ea = (u32)(uintptr_t)src;
    const u32 wh = vm_read32(ea + 8);
    s_src[index].format = vm_read32(ea + 0);
    s_src[index].pitch  = vm_read32(ea + 4);
    s_src[index].width  = (u16)(wh >> 16);
    s_src[index].height = (u16)(wh & 0xFFFFu);
    s_src[index].offset = vm_read32(ea + 12);
    if (RESC_UNLIKELY(resc_log_verbose()))
        printf("[cellResc] SetSrc(%d): offset=0x%X pitch=%u %ux%u fmt=%u\n", index,
               s_src[index].offset, s_src[index].pitch, s_src[index].width,
               s_src[index].height, s_src[index].format);
    return CELL_OK;
}

s32 cellRescSetDsts(u32 displayMode, const CellRescDsts* dsts)
{
    if (RESC_UNLIKELY(resc_log_verbose()))
        printf("[cellResc] SetDsts(mode=0x%x)\n", displayMode);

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

    s_flip_status = 0;      /* flip complete */
    s_last_flip_time++;

    { static int n = 0;
      if (RESC_UNLIKELY(n < 4)) {
          n++;
          printf("[cellResc] SetConvertAndFlip(src=%d) -> flip, %u display buffer(s)\n",
                 index, nbuf);
      } }

    if (RESC_UNLIKELY(s_flip_handler_opd))
        ps3_invoke_guest(s_flip_handler_opd, 1, 0, 0, 0, 0, 0, 0, 0);

    return CELL_OK;
}

s32 cellRescSetFlipHandler(void (*handler)(u32))
{
    s_flip_handler_opd = (u32)(uintptr_t)handler;
    if (RESC_UNLIKELY(resc_log_verbose()))
        printf("[cellResc] SetFlipHandler(opd=0x%08X)\n", s_flip_handler_opd);
    return CELL_OK;
}

s32 cellRescSetVBlankHandler(void (*handler)(u32))
{
    s_vblank_handler_opd = (u32)(uintptr_t)handler;
    if (RESC_UNLIKELY(resc_log_verbose()))
        printf("[cellResc] SetVBlankHandler(opd=0x%08X)\n", s_vblank_handler_opd);
    return CELL_OK;
}

s32 cellRescGetDisplayMode(u32* displayMode)
{
    if (RESC_UNLIKELY(!displayMode))
        return (s32)CELL_RESC_ERROR_BAD_ARGUMENT;

    vm_write32((uint32_t)(uintptr_t)displayMode, s_display_mode);
    return CELL_OK;
}

s32 cellRescGetLastFlipTime(u64* time)
{
    if (RESC_UNLIKELY(!time))
        return (s32)CELL_RESC_ERROR_BAD_ARGUMENT;

    vm_write64((uint32_t)(uintptr_t)time, s_last_flip_time);
    return CELL_OK;
}

void cellRescResetFlipStatus(void)
{
    s_flip_status = 1; /* waiting for next flip */
}

s32 cellRescGetFlipStatus(void)
{
    /* Auto-complete pending flips when polled, so games don't stall
     * waiting for events in the null renderer. */
    if (s_flip_status == 1) {
        s_flip_status = 0;
        s_last_flip_time++;
        if (RESC_UNLIKELY(s_flip_handler_opd))
            ps3_invoke_guest(s_flip_handler_opd, 1, 0, 0, 0, 0, 0, 0, 0);
        if (RESC_UNLIKELY(s_vblank_handler_opd))
            ps3_invoke_guest(s_vblank_handler_opd, 1, 0, 0, 0, 0, 0, 0, 0);
    }
    return s_flip_status;
}

s32 cellRescSetPalInterpolateDropFlexRatio(float ratio)
{
    if (RESC_UNLIKELY(resc_log_verbose()))
        printf("[cellResc] SetPalInterpolateDropFlexRatio(%.2f)\n", ratio);
    s_pal_ratio = ratio;
    return CELL_OK;
}

s32 cellRescCreateInterlaceTable(void* buf, float ea, u32 tableLen, s32 depth)
{
    (void)ea;
    (void)depth;

    if (RESC_UNLIKELY(resc_log_verbose()))
        printf("[cellResc] CreateInterlaceTable(len=%u, depth=%d)\n", tableLen, depth);

    if (RESC_UNLIKELY(!buf))
        return (s32)CELL_RESC_ERROR_BAD_ARGUMENT;

    /* Fill with simple linear interpolation weights (double reciprocal matches float div) */
    float* table = (float*)buf;
    const double inv = 1.0 / (double)(tableLen > 1 ? tableLen - 1 : 1);
    for (u32 i = 0; i < tableLen; i++)
        table[i] = (float)((double)i * inv);

    return CELL_OK;
}

s32 cellRescAdjustAspectRatio(float horizontal, float vertical)
{
    if (RESC_UNLIKELY(resc_log_verbose()))
        printf("[cellResc] AdjustAspectRatio(h=%.2f, v=%.2f)\n", horizontal, vertical);

    if (RESC_UNLIKELY(!s_initialized))
        return (s32)CELL_RESC_ERROR_NOT_INITIALIZED;

    s_aspect_h = horizontal;
    s_aspect_v = vertical;
    return CELL_OK;
}
