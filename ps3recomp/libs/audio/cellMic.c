/*
 * ps3recomp - cellMic HLE implementation
 *
 * Stub. Init/end work, all queries report no microphone.
 */

#include "cellMic.h"
#include <stdio.h>
#include <stdlib.h>   /* getenv */
#include <string.h>
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_write*: guest EA -> host */

#if defined(__GNUC__) || defined(__clang__)
#  define MIC_LOAD_RLX32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#  define MIC_STORE_RLX32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#else
#  define MIC_LOAD_RLX32(p)    (*(const volatile int*)(p))
#  define MIC_STORE_RLX32(p,v) (*(volatile int*)(p) = (int)(v))
#endif

/* Internal state */

#if defined(_MSC_VER)
  #define MIC_ALIGN64 __declspec(align(64))
  #define MIC_HOT_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
  #define MIC_ALIGN64 __attribute__((aligned(64)))
  #define MIC_HOT_NOINLINE __attribute__((noinline))
#else
  #define MIC_ALIGN64
  #define MIC_HOT_NOINLINE
#endif

/* Init flag and cached opt-in trace flag share one cache line. */
typedef struct {
    int initialized;
    int trace;           /* -1 = unresolved; PS3_VERBOSE truthy enables logs */
    u8 _pad_cacheline[56];   /* 8 -> 64 bytes */
} MicState;
static MIC_ALIGN64 MicState s_state = { 0, -1, { 0 } };   /* trace starts unresolved */
typedef char mic_state_cacheline_check[(sizeof(MicState) == 64) ? 1 : -1];

static PPU_MEM_NOINLINE int mic_trace_resolve(void)
{
    const char* e = getenv("PS3_VERBOSE");
    const int v = (e && e[0] && e[0] != '0') ? 1 : 0;
    MIC_STORE_RLX32(&s_state.trace, v);
    return v;
}
/* Cold trace helpers keep formatting/code size out of the hot API frames. */
static PPU_MEM_NOINLINE void mic_trace_init(void)
{
    printf("[cellMic] Init()\n");
}
static PPU_MEM_NOINLINE void mic_trace_end(void)
{
    printf("[cellMic] End()\n");
}
static PPU_MEM_NOINLINE void mic_trace_open(s32 devNum)
{
    printf("[cellMic] Open(%d) - no device\n", devNum);
}

/* Trace-enabled / first-call paths run entirely out of line so the ordinary
 * PS3_VERBOSE-off API entry has no call and no stack adjustment. */
static PPU_MEM_NOINLINE s32 mic_cold_init(int trace)
{
    if (trace < 0) trace = mic_trace_resolve();
    if (trace) mic_trace_init();
    if (PPU_MEM_UNLIKELY(MIC_LOAD_RLX32(&s_state.initialized)))
        return (s32)CELL_MIC_ERROR_ALREADY_INITIALIZED;
    MIC_STORE_RLX32(&s_state.initialized, 1);
    return CELL_OK;
}
static PPU_MEM_NOINLINE s32 mic_cold_end(int trace)
{
    if (trace < 0) trace = mic_trace_resolve();
    if (trace) mic_trace_end();
    MIC_STORE_RLX32(&s_state.initialized, 0);
    return CELL_OK;
}
static PPU_MEM_NOINLINE s32 mic_cold_open(int trace, s32 devNum)
{
    if (trace < 0) trace = mic_trace_resolve();
    if (trace) mic_trace_open(devNum);
    return (s32)CELL_MIC_ERROR_DEVICE_NOT_FOUND;
}

/* Shared out-of-line guest zero store returning the API status: callers
 * tail-call it so success paths stay frameless and share one coherency path.
 * It sits on the ordinary success path, so keep it out of the cold partition. */
static MIC_HOT_NOINLINE s32 mic_store_zero32_ret(u32 ea, s32 ret)
{
    vm_write32(ea, 0);
    return ret;
}

/* API */

s32 cellMicInit(void)
{
    const int trace = MIC_LOAD_RLX32(&s_state.trace);
    if (PPU_MEM_UNLIKELY(trace != 0))
        return mic_cold_init(trace);
    if (PPU_MEM_UNLIKELY(MIC_LOAD_RLX32(&s_state.initialized)))
        return (s32)CELL_MIC_ERROR_ALREADY_INITIALIZED;
    MIC_STORE_RLX32(&s_state.initialized, 1);
    return CELL_OK;
}

s32 cellMicEnd(void)
{
    const int trace = MIC_LOAD_RLX32(&s_state.trace);
    if (PPU_MEM_UNLIKELY(trace != 0))
        return mic_cold_end(trace);
    MIC_STORE_RLX32(&s_state.initialized, 0);
    return CELL_OK;
}

s32 cellMicOpen(s32 devNum, u32 sampleRate)
{
    (void)sampleRate;
    const int trace = MIC_LOAD_RLX32(&s_state.trace);
    if (PPU_MEM_UNLIKELY(trace != 0))
        return mic_cold_open(trace, devNum);
    return (s32)CELL_MIC_ERROR_DEVICE_NOT_FOUND;
}

s32 cellMicClose(s32 devNum)
{
    (void)devNum;
    return CELL_OK;
}

s32 cellMicStart(s32 devNum)
{
    (void)devNum;
    return (s32)CELL_MIC_ERROR_DEVICE_NOT_FOUND;
}

s32 cellMicStop(s32 devNum)
{
    (void)devNum;
    return CELL_OK;
}

s32 cellMicRead(s32 devNum, void* data, u32 maxBytes, u32* readBytes)
{
    (void)devNum; (void)data; (void)maxBytes;
    if (PPU_MEM_UNLIKELY(!readBytes))
        return (s32)CELL_MIC_ERROR_DEVICE_NOT_FOUND;
    return mic_store_zero32_ret((u32)(uintptr_t)readBytes,
                                (s32)CELL_MIC_ERROR_DEVICE_NOT_FOUND);
}

s32 cellMicGetDeviceAttr(s32 devNum, CellMicDeviceAttr* attr)
{
    (void)devNum;
    if (PPU_MEM_UNLIKELY(!attr)) return (s32)CELL_MIC_ERROR_INVALID_ARGUMENT;
    return (s32)CELL_MIC_ERROR_DEVICE_NOT_FOUND;
}

s32 cellMicIsAttached(s32 devNum)
{
    (void)devNum;
    return 0; /* not attached */
}

s32 cellMicIsOpen(s32 devNum)
{
    (void)devNum;
    return 0; /* not open */
}

s32 cellMicGetType(s32 devNum, s32* type)
{
    /* Identical stub contract to GetSignalState: write zero on a valid
     * out-pointer and report success. */
    (void)devNum;
    if (PPU_MEM_UNLIKELY(!type)) return (s32)CELL_MIC_ERROR_INVALID_ARGUMENT;
    return mic_store_zero32_ret((u32)(uintptr_t)type, CELL_OK);
}

s32 cellMicSetNotifyCallback(CellMicCallback callback, void* arg)
{
    (void)callback; (void)arg;
    if (PPU_MEM_UNLIKELY(!MIC_LOAD_RLX32(&s_state.initialized)))
        return (s32)CELL_MIC_ERROR_NOT_INITIALIZED;
    return CELL_OK;
}

s32 cellMicGetSignalState(s32 devNum, s32* signalState)
{
    (void)devNum;
    if (PPU_MEM_UNLIKELY(!signalState)) return (s32)CELL_MIC_ERROR_INVALID_ARGUMENT;
    return mic_store_zero32_ret((u32)(uintptr_t)signalState, CELL_OK);
}

s32 cellMicSetSignalAttr(s32 devNum, u32 attr, u32 value)
{
    (void)devNum; (void)attr; (void)value;
    return CELL_OK;
}

s32 cellMicGetDeviceGUID(s32 devNum, u64* guid)
{
    (void)devNum;
    if (PPU_MEM_UNLIKELY(!guid)) return (s32)CELL_MIC_ERROR_INVALID_ARGUMENT;
    vm_write64((u32)(uintptr_t)guid, 0);
    return CELL_OK;
}
