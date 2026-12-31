/*
 * ps3recomp - cellGem HLE implementation
 *
 * Stub. Init/end work, all queries report no Move controllers connected.
 */

#include "cellGem.h"
#include <stdio.h>
#include <string.h>
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_read/vm_write: guest EA -> host */

/* Internal state */

static int s_initialized = 0;
static u32 s_max_connect = 0;

#if defined(_MSC_VER)
#define GEM_NOINLINE __declspec(noinline)
#define GEM_COLD
#elif defined(__GNUC__) || defined(__clang__)
#define GEM_NOINLINE __attribute__((noinline, cold))
#define GEM_COLD     __attribute__((cold))
#else
#define GEM_NOINLINE
#define GEM_COLD
#endif

#if defined(__GNUC__) || defined(__clang__)
#define GEM_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define GEM_UNLIKELY(x) (x)
#endif

/* Cold trace helpers keep printf formatting out of query/poll paths. */
static GEM_NOINLINE void log_gem_init(void)
{
    printf("[cellGem] Init()\n");
}

static GEM_NOINLINE void log_gem_end(void)
{
    printf("[cellGem] End()\n");
}

/* API */

GEM_COLD s32 cellGemInit(const CellGemAttribute* attr)
{
    log_gem_init();
    if (GEM_UNLIKELY(s_initialized))
        return (s32)CELL_GEM_ERROR_ALREADY_INITIALIZED;
    if (GEM_UNLIKELY(!attr)) return (s32)CELL_GEM_ERROR_INVALID_ARGUMENT;
    s_max_connect = vm_read32((u32)(uintptr_t)attr + 4);   /* maxConnect */
    if (s_max_connect > CELL_GEM_MAX_NUM) s_max_connect = CELL_GEM_MAX_NUM;
    s_initialized = 1;
    return CELL_OK;
}

GEM_COLD s32 cellGemEnd(void)
{
    log_gem_end();
    s_initialized = 0;
    return CELL_OK;
}

s32 cellGemGetInfo(CellGemInfo* info)
{
    if (GEM_UNLIKELY(!s_initialized)) return (s32)CELL_GEM_ERROR_NOT_INITIALIZED;
    if (GEM_UNLIKELY(!info)) return (s32)CELL_GEM_ERROR_INVALID_ARGUMENT;

    u32 info_ea = (u32)(uintptr_t)info;
    /* Publish the whole 40-byte CellGemInfo (maxConnect + zeroed
     * nowConnect/status[]/port[]) through one coherence probe + block copy
     * instead of separate vm_memset and vm_write32 probes. status[] stays
     * DISCONNECTED (0). */
    uint32_t info_words[sizeof(CellGemInfo) / sizeof(uint32_t)] = {0};
    info_words[0] = ps3_bswap32(s_max_connect);
    vm_memcpy_to(info_ea, info_words, sizeof info_words);
    return CELL_OK;
}

s32 cellGemGetState(u32 gemNum, u32 flag, u64 timestamp, CellGemState* state)
{
    (void)gemNum; (void)flag; (void)timestamp;
    if (GEM_UNLIKELY(!s_initialized)) return (s32)CELL_GEM_ERROR_NOT_INITIALIZED;
    if (GEM_UNLIKELY(!state)) return (s32)CELL_GEM_ERROR_INVALID_ARGUMENT;
    return (s32)CELL_GEM_ERROR_NOT_CONNECTED;
}

s32 cellGemIsTrackableHue(u32 hue)
{
    (void)hue;
    if (GEM_UNLIKELY(!s_initialized)) return (s32)CELL_GEM_ERROR_NOT_INITIALIZED;
    return 1; /* any hue is "trackable" */
}

s32 cellGemGetHue(u32 gemNum, u32* hue)
{
    (void)gemNum;
    if (GEM_UNLIKELY(!s_initialized)) return (s32)CELL_GEM_ERROR_NOT_INITIALIZED;
    if (GEM_UNLIKELY(!hue)) return (s32)CELL_GEM_ERROR_INVALID_ARGUMENT;
    return (s32)CELL_GEM_ERROR_NOT_CONNECTED;
}

s32 cellGemTrackHues(const u32* reqHues, u32* resHues)
{
    (void)reqHues; (void)resHues;
    if (GEM_UNLIKELY(!s_initialized)) return (s32)CELL_GEM_ERROR_NOT_INITIALIZED;
    return CELL_OK;
}

s32 cellGemCalibrate(u32 gemNum)
{
    (void)gemNum;
    if (GEM_UNLIKELY(!s_initialized)) return (s32)CELL_GEM_ERROR_NOT_INITIALIZED;
    return (s32)CELL_GEM_ERROR_NOT_CONNECTED;
}

s32 cellGemGetStatusFlags(u32 gemNum, u64* flags)
{
    (void)gemNum;
    if (GEM_UNLIKELY(!s_initialized)) return (s32)CELL_GEM_ERROR_NOT_INITIALIZED;
    if (GEM_UNLIKELY(!flags)) return (s32)CELL_GEM_ERROR_INVALID_ARGUMENT;
    vm_write64((u32)(uintptr_t)flags, 0);
    return CELL_OK;
}

s32 cellGemUpdateStart(const void* cameraFrame, u64 timestamp)
{
    (void)cameraFrame; (void)timestamp;
    if (GEM_UNLIKELY(!s_initialized)) return (s32)CELL_GEM_ERROR_NOT_INITIALIZED;
    return CELL_OK;
}

s32 cellGemUpdateFinish(void)
{
    if (GEM_UNLIKELY(!s_initialized)) return (s32)CELL_GEM_ERROR_NOT_INITIALIZED;
    return CELL_OK;
}

s32 cellGemReset(u32 gemNum)
{
    (void)gemNum;
    if (GEM_UNLIKELY(!s_initialized)) return (s32)CELL_GEM_ERROR_NOT_INITIALIZED;
    return CELL_OK;
}

s32 cellGemEnableMagnetometer(u32 gemNum, s32 enable)
{
    (void)gemNum; (void)enable;
    if (GEM_UNLIKELY(!s_initialized)) return (s32)CELL_GEM_ERROR_NOT_INITIALIZED;
    return CELL_OK;
}

s32 cellGemEnableCameraPitchAngleCorrection(s32 enable)
{
    (void)enable;
    if (GEM_UNLIKELY(!s_initialized)) return (s32)CELL_GEM_ERROR_NOT_INITIALIZED;
    return CELL_OK;
}
