/*
 * ps3recomp - cellVideoOut HLE implementation
 *
 * Video output configuration: resolution, display mode, device info.
 * Defaults to 1280x720 (720p).
 */

#include "cellVideoOut.h"
#include "ps3emu/endian.h"
#include "../../runtime/ppu/ppu_memory.h"   /* vm_base (guest mem) */
#include "../../runtime/ps3_log.h"
#include <stdio.h>
#include <string.h>
#include <stdint.h>

#if defined(_MSC_VER)
#  define VOUT_LIKELY(x)   (x)
#  define VOUT_UNLIKELY(x) (x)
#  define VOUT_LOAD_RLX32(p)    (*(const volatile int32_t*)(p))
#  define VOUT_STORE_RLX32(p,v) (*(volatile int32_t*)(p) = (int32_t)(v))
#else
#  define VOUT_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define VOUT_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define VOUT_LOAD_RLX32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#  define VOUT_STORE_RLX32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#endif

static int32_t s_vout_verbose = -1;
static inline int vout_log_verbose(void)
{
    int32_t v = VOUT_LOAD_RLX32(&s_vout_verbose);
    if (VOUT_UNLIKELY(v < 0)) {
        const char* e = getenv("PS3_VERBOSE");
        if (e) v = (e[0] && e[0] != '0') ? 1 : 0;
        else   v = !PS3_ISATTY_STDERR();
        VOUT_STORE_RLX32(&s_vout_verbose, v);
    }
    return v;
}

/* The generic HLE adapter passes GUEST addresses for pointer args; translate to
 * a host pointer. (Values written through it stay big-endian via ps3_bswap*.) */
#ifndef GUEST_PTR
#define GUEST_PTR(p, T) ((T)((p) ? (void*)(vm_base + (uint32_t)(uintptr_t)(p)) : (void*)0))
#endif

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

static u8  s_resolution_id  = CELL_VIDEO_OUT_RESOLUTION_720;
static u8  s_color_format   = CELL_VIDEO_OUT_BUFFER_COLOR_FORMAT_X8R8G8B8;
static u8  s_aspect         = CELL_VIDEO_OUT_ASPECT_16_9;
static u32 s_pitch          = 1280 * 4;

static void get_resolution_wh(u32 resId, u16* w, u16* h);

/* ---------------------------------------------------------------------------
 * Configuration
 * -----------------------------------------------------------------------*/

void cellVideoOut_set_resolution(u8 resolutionId)
{
    s_resolution_id = resolutionId;

    /* Update pitch based on resolution (host-endian helper; the public
     * cellVideoOutGetResolution writes guest big-endian now) */
    u16 w, h;
    get_resolution_wh(resolutionId, &w, &h);
    s_pitch = (u32)w * 4;
}

/* ---------------------------------------------------------------------------
 * Helpers
 * -----------------------------------------------------------------------*/

typedef struct VideoOutResEntry {
    u16 w;
    u16 h;
} VideoOutResEntry;

/* L1d-resident LUT (56 bytes, 1 Zen 2 cache line) replacing switch. */
static const VideoOutResEntry s_res_lut[14] = {
    { 1280,  720 }, /* 0: UNDEFINED (default) */
    { 1920, 1080 }, /* 1: 1080 */
    { 1280,  720 }, /* 2: 720 */
    { 1280,  720 }, /* 3: unused */
    {  720,  480 }, /* 4: 480 */
    {  720,  576 }, /* 5: 576 */
    { 1280,  720 }, /* 6: unused */
    { 1280,  720 }, /* 7: unused */
    { 1280,  720 }, /* 8: unused */
    { 1280,  720 }, /* 9: unused */
    { 1600, 1080 }, /* 10: 1600x1080 */
    { 1440, 1080 }, /* 11: 1440x1080 */
    { 1280, 1080 }, /* 12: 1280x1080 */
    {  960, 1080 }, /* 13: 960x1080 */
};

static const CellVideoOutDeviceInfo s_default_device_info = {
    /* portType */       CELL_VIDEO_OUT_OUTPUT_HDMI,
    /* colorSpace */     CELL_VIDEO_OUT_COLOR_SPACE_RGB,
    /* latency */        0,
    /* availableModeCount */ 4,
    /* state */          2, /* connected */
    /* rgbOutputRange */ 1,
    /* reserved */       { 0, 0, 0, 0, 0 },
    /* availableModes */ {
        { CELL_VIDEO_OUT_RESOLUTION_480,  CELL_VIDEO_OUT_SCAN_MODE_PROGRESSIVE, 0, CELL_VIDEO_OUT_ASPECT_16_9, { 0, 0 }, 0 },
        { CELL_VIDEO_OUT_RESOLUTION_576,  CELL_VIDEO_OUT_SCAN_MODE_PROGRESSIVE, 0, CELL_VIDEO_OUT_ASPECT_16_9, { 0, 0 }, 0 },
        { CELL_VIDEO_OUT_RESOLUTION_720,  CELL_VIDEO_OUT_SCAN_MODE_PROGRESSIVE, 0, CELL_VIDEO_OUT_ASPECT_16_9, { 0, 0 }, 0 },
        { CELL_VIDEO_OUT_RESOLUTION_1080, CELL_VIDEO_OUT_SCAN_MODE_PROGRESSIVE, 0, CELL_VIDEO_OUT_ASPECT_16_9, { 0, 0 }, 0 },
    }
};

static inline void get_resolution_wh(u32 resId, u16* w, u16* h)
{
    u32 idx = (resId < 14u) ? resId : 0u;
    *w = s_res_lut[idx].w;
    *h = s_res_lut[idx].h;
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

s32 cellVideoOutGetState(u32 videoOut, u32 deviceIndex, CellVideoOutState* state)
{
    if (VOUT_UNLIKELY(vout_log_verbose()))
        printf("[cellVideoOut] GetState(videoOut=%u, deviceIndex=%u)\n",
               videoOut, deviceIndex);

    if (VOUT_UNLIKELY(!state))
        return CELL_VIDEO_OUT_ERROR_ILLEGAL_PARAMETER;

    if (VOUT_UNLIKELY(videoOut != CELL_VIDEO_OUT_PRIMARY && videoOut != CELL_VIDEO_OUT_SECONDARY))
        return CELL_VIDEO_OUT_ERROR_UNSUPPORTED_VIDEO_OUT;

    u64 w0 = 0, w1 = 0;
    if (VOUT_LIKELY(videoOut == CELL_VIDEO_OUT_PRIMARY)) {
        /* state=0 (ENABLED; PhyreEngine gates RT config on ENABLED), colorSpace=RGB (1) */
        const u8 hdr[8] = { 0, CELL_VIDEO_OUT_COLOR_SPACE_RGB, 0, 0, 0, 0, 0, 0 };
        memcpy(&w0, hdr, 8);
        /* displayMode: resolutionId, scanMode=PROGRESSIVE, conversion=0, aspect=16:9,
         * refreshRates=be16(0x0001) (59.94Hz flag). Build in exact guest byte order. */
        u8 dm[8];
        dm[0] = (u8)s_resolution_id;
        dm[1] = CELL_VIDEO_OUT_SCAN_MODE_PROGRESSIVE;
        dm[2] = 0;
        dm[3] = CELL_VIDEO_OUT_ASPECT_16_9;
        dm[4] = 0;
        dm[5] = 0;
        dm[6] = 0x00;
        dm[7] = 0x01;
        memcpy(&w1, dm, 8);
    }
    u8* dst = vm_base + (uint32_t)(uintptr_t)state;
    memcpy(dst + 0, &w0, 8);
    memcpy(dst + 8, &w1, 8);
    return CELL_OK;
}

s32 cellVideoOutGetResolution(u32 resolutionId, CellVideoOutResolution* resolution)
{
    if (VOUT_UNLIKELY(!resolution))
        return CELL_VIDEO_OUT_ERROR_ILLEGAL_PARAMETER;

    /* The out-struct lives in guest memory: fields are big-endian.
     * (Host-endian writes here fed the game byte-swapped width/height —
     * 0xD002x0xE001 instead of 720x480 — which wrecked its display-buffer
     * setup.) */
    u16 w, h;
    get_resolution_wh(resolutionId, &w, &h);
    resolution = GUEST_PTR(resolution, CellVideoOutResolution*);
    resolution->width  = ps3_bswap16(w);
    resolution->height = ps3_bswap16(h);

    if (VOUT_UNLIKELY(vout_log_verbose()))
        printf("[cellVideoOut] GetResolution(id=%u) -> %ux%u\n", resolutionId, w, h);

    return CELL_OK;
}

s32 cellVideoOutConfigure(u32 videoOut, CellVideoOutConfiguration* config,
                            void* option, u32 waitForEvent)
{
    (void)option;
    (void)waitForEvent;

    if (VOUT_UNLIKELY(vout_log_verbose()))
        printf("[cellVideoOut] Configure(videoOut=%u)\n", videoOut);

    if (VOUT_UNLIKELY(!config))
        return CELL_VIDEO_OUT_ERROR_ILLEGAL_PARAMETER;

    if (VOUT_UNLIKELY(videoOut != CELL_VIDEO_OUT_PRIMARY))
        return CELL_VIDEO_OUT_ERROR_UNSUPPORTED_VIDEO_OUT;

    config = GUEST_PTR(config, CellVideoOutConfiguration*);
    s_resolution_id = config->resolutionId;
    s_color_format  = config->format;
    s_aspect        = config->aspect;

    /* config is a guest BE struct: byte-swap multi-byte reads */
    u32 pitch = ps3_bswap32(config->pitch);
    if (pitch > 0) {
        s_pitch = pitch;
    } else {
        u16 w, h;
        get_resolution_wh(s_resolution_id, &w, &h);
        s_pitch = (u32)w * 4;
    }

    if (VOUT_UNLIKELY(vout_log_verbose()))
        printf("[cellVideoOut] Configure: resId=%u, format=%u, aspect=%u, pitch=%u\n",
               s_resolution_id, s_color_format, s_aspect, s_pitch);

    return CELL_OK;
}

s32 cellVideoOutGetConfiguration(u32 videoOut, CellVideoOutConfiguration* config,
                                   void* option)
{
    (void)option;

    if (VOUT_UNLIKELY(vout_log_verbose()))
        printf("[cellVideoOut] GetConfiguration(videoOut=%u)\n", videoOut);

    if (VOUT_UNLIKELY(!config))
        return CELL_VIDEO_OUT_ERROR_ILLEGAL_PARAMETER;

    if (VOUT_UNLIKELY(videoOut != CELL_VIDEO_OUT_PRIMARY))
        return CELL_VIDEO_OUT_ERROR_UNSUPPORTED_VIDEO_OUT;

    CellVideoOutConfiguration cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.resolutionId = s_resolution_id;
    cfg.format       = s_color_format;
    cfg.aspect       = s_aspect;
    cfg.pitch        = ps3_bswap32(s_pitch);  /* guest BE struct */
    memcpy(vm_base + (uint32_t)(uintptr_t)config, &cfg, sizeof(cfg));

    return CELL_OK;
}

s32 cellVideoOutGetDeviceInfo(u32 videoOut, u32 deviceIndex,
                               CellVideoOutDeviceInfo* info)
{
    if (VOUT_UNLIKELY(vout_log_verbose()))
        printf("[cellVideoOut] GetDeviceInfo(videoOut=%u, deviceIndex=%u)\n",
               videoOut, deviceIndex);

    if (VOUT_UNLIKELY(!info))
        return CELL_VIDEO_OUT_ERROR_ILLEGAL_PARAMETER;

    if (VOUT_UNLIKELY(videoOut != CELL_VIDEO_OUT_PRIMARY))
        return CELL_VIDEO_OUT_ERROR_UNSUPPORTED_VIDEO_OUT;

    memcpy(vm_base + (uint32_t)(uintptr_t)info,
           &s_default_device_info, sizeof(s_default_device_info));

    return CELL_OK;
}

s32 cellVideoOutGetNumberOfDevice(u32 videoOut)
{
    if (VOUT_UNLIKELY(vout_log_verbose()))
        printf("[cellVideoOut] GetNumberOfDevice(videoOut=%u)\n", videoOut);

    return (videoOut == CELL_VIDEO_OUT_PRIMARY) ? 1 : 0;
}

/* Is (resolutionId, aspect) available on this output? Return 1 (available) for
 * the primary output. A 0 here makes the game skip its display-buffer/tile
 * setup, leaving a null render object it later dereferences. */
s32 cellVideoOutGetResolutionAvailability(u32 videoOut, u32 resolutionId,
                                          u32 aspect, u32 option)
{
    (void)aspect; (void)option;
    if (VOUT_UNLIKELY(vout_log_verbose()))
        printf("[cellVideoOut] GetResolutionAvailability(out=%u, res=%u) -> 1\n",
               videoOut, resolutionId);
    return (videoOut == CELL_VIDEO_OUT_PRIMARY) ? 1 : 0;
}
