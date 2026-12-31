/*
 * ps3recomp - cellVoice HLE implementation
 *
 * Stub. Init/end work, port creation succeeds but no voice
 * data is captured or played. Games handle gracefully.
 */

#include "cellVoice.h"
#include <stdio.h>
#include <stdlib.h>   /* getenv */
#include <string.h>
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_write*: guest EA -> host */

#if defined(__GNUC__) || defined(__clang__)
#  define VOICE_LOAD_RLX32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#  define VOICE_STORE_RLX32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#else
#  define VOICE_LOAD_RLX32(p)    (*(const volatile int*)(p))
#  define VOICE_STORE_RLX32(p,v) (*(volatile int*)(p) = (int)(v))
#endif

/* Internal state */

#if defined(_MSC_VER)
  #define VOICE_ALIGN64 __declspec(align(64))
#elif defined(__GNUC__) || defined(__clang__)
  #define VOICE_ALIGN64 __attribute__((aligned(64)))
#else
  #define VOICE_ALIGN64
#endif

static VOICE_ALIGN64 int s_initialized = 0;
static VOICE_ALIGN64 int s_started = 0;

/* One cache line per port slot so idle port probes touch one line. */
typedef struct {
    int in_use;
    CellVoicePortParam param;
    u8 _pad_cacheline[24];   /* 40 -> 64 bytes */
} VoicePort;

static VOICE_ALIGN64 VoicePort s_ports[CELL_VOICE_PORT_MAX];

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables per-call logs. */
static int s_voice_trace = -1;
static PPU_MEM_NOINLINE int voice_trace_resolve(void)
{
    const char* e = getenv("PS3_VERBOSE");
    const int v = (e && e[0] && e[0] != '0') ? 1 : 0;
    VOICE_STORE_RLX32(&s_voice_trace, v);
    return v;
}
static inline int voice_trace_on(void)
{
    const int v = VOICE_LOAD_RLX32(&s_voice_trace);
    if (PPU_MEM_UNLIKELY(v < 0)) return voice_trace_resolve();
    return v;
}

/* Cold trace helpers keep formatting/code size out of the hot API frames. */
static PPU_MEM_NOINLINE void voice_trace_init(void)
{
    printf("[cellVoice] Init()\n");
}
static PPU_MEM_NOINLINE void voice_trace_end(void)
{
    printf("[cellVoice] End()\n");
}
static PPU_MEM_NOINLINE void voice_trace_start(void)
{
    printf("[cellVoice] Start()\n");
}
static PPU_MEM_NOINLINE void voice_trace_stop(void)
{
    printf("[cellVoice] Stop()\n");
}

/* API */

s32 cellVoiceInit(const CellVoiceInitParam* param)
{
    (void)param;
    if (PPU_MEM_UNLIKELY(voice_trace_on()))
        voice_trace_init();
    if (PPU_MEM_UNLIKELY(VOICE_LOAD_RLX32(&s_initialized)))
        return (s32)CELL_VOICE_ERROR_ALREADY_INITIALIZED;
    memset(s_ports, 0, sizeof(s_ports));
    VOICE_STORE_RLX32(&s_initialized, 1);
    VOICE_STORE_RLX32(&s_started, 0);
    return CELL_OK;
}

s32 cellVoiceEnd(void)
{
    if (PPU_MEM_UNLIKELY(voice_trace_on()))
        voice_trace_end();
    VOICE_STORE_RLX32(&s_initialized, 0);
    VOICE_STORE_RLX32(&s_started, 0);
    return CELL_OK;
}

s32 cellVoiceCreatePort(const CellVoicePortParam* param, CellVoicePortId* portId)
{
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    if (PPU_MEM_UNLIKELY(!param || !portId))
        return (s32)CELL_VOICE_ERROR_INVALID_ARGUMENT;

    for (int i = 0; i < CELL_VOICE_PORT_MAX; i++) {
        if (!s_ports[i].in_use) {
            s_ports[i].in_use = 1;
            s_ports[i].param = *GUEST_PTR(param, const CellVoicePortParam*);
            vm_write32((u32)(uintptr_t)portId, (u32)i);
            return CELL_OK;
        }
    }
    return (s32)CELL_VOICE_ERROR_OUT_OF_MEMORY;
}

s32 cellVoiceDeletePort(CellVoicePortId portId)
{
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    if (PPU_MEM_UNLIKELY(portId >= CELL_VOICE_PORT_MAX || !s_ports[portId].in_use))
        return (s32)CELL_VOICE_ERROR_PORT_NOT_FOUND;
    s_ports[portId].in_use = 0;
    return CELL_OK;
}

s32 cellVoiceConnectIPortToOPort(CellVoicePortId inPortId, CellVoicePortId outPortId)
{
    (void)inPortId; (void)outPortId;
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    return CELL_OK;
}

s32 cellVoiceDisconnectIPortFromOPort(CellVoicePortId inPortId, CellVoicePortId outPortId)
{
    (void)inPortId; (void)outPortId;
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    return CELL_OK;
}

s32 cellVoiceStart(void)
{
    if (PPU_MEM_UNLIKELY(voice_trace_on()))
        voice_trace_start();
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    VOICE_STORE_RLX32(&s_started, 1);
    return CELL_OK;
}

s32 cellVoiceStop(void)
{
    if (PPU_MEM_UNLIKELY(voice_trace_on()))
        voice_trace_stop();
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    VOICE_STORE_RLX32(&s_started, 0);
    return CELL_OK;
}

s32 cellVoiceSetNotifyEventType(u32 eventType, u32 enableFlag)
{
    (void)eventType; (void)enableFlag;
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    return CELL_OK;
}

s32 cellVoiceSetMuteFlag(CellVoicePortId portId, u32 muteFlag)
{
    (void)muteFlag;
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    if (PPU_MEM_UNLIKELY(portId >= CELL_VOICE_PORT_MAX || !s_ports[portId].in_use))
        return (s32)CELL_VOICE_ERROR_PORT_NOT_FOUND;
    return CELL_OK;
}

s32 cellVoiceSetVolume(CellVoicePortId portId, float volume)
{
    (void)volume;
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    if (PPU_MEM_UNLIKELY(portId >= CELL_VOICE_PORT_MAX || !s_ports[portId].in_use))
        return (s32)CELL_VOICE_ERROR_PORT_NOT_FOUND;
    return CELL_OK;
}

s32 cellVoiceGetPortInfo(CellVoicePortId portId, CellVoicePortParam* param)
{
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    if (PPU_MEM_UNLIKELY(portId >= CELL_VOICE_PORT_MAX || !s_ports[portId].in_use))
        return (s32)CELL_VOICE_ERROR_PORT_NOT_FOUND;
    if (PPU_MEM_UNLIKELY(!param))
        return (s32)CELL_VOICE_ERROR_INVALID_ARGUMENT;
    *GUEST_PTR(param, CellVoicePortParam*) = s_ports[portId].param;
    return CELL_OK;
}

s32 cellVoiceWriteToIPort(CellVoicePortId portId, const void* data, u32* size)
{
    (void)data;
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    if (PPU_MEM_UNLIKELY(portId >= CELL_VOICE_PORT_MAX || !s_ports[portId].in_use))
        return (s32)CELL_VOICE_ERROR_PORT_NOT_FOUND;
    /* Accept and discard voice data */
    if (size) vm_write32((u32)(uintptr_t)size, 0);
    return CELL_OK;
}

s32 cellVoiceReadFromOPort(CellVoicePortId portId, void* data, u32* size)
{
    (void)data;
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    if (PPU_MEM_UNLIKELY(portId >= CELL_VOICE_PORT_MAX || !s_ports[portId].in_use))
        return (s32)CELL_VOICE_ERROR_PORT_NOT_FOUND;
    /* No voice data to return */
    if (size) vm_write32((u32)(uintptr_t)size, 0);
    return CELL_OK;
}

s32 cellVoiceSetCallback(CellVoiceEventCallback callback, void* arg)
{
    (void)callback; (void)arg;
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    return CELL_OK;
}
