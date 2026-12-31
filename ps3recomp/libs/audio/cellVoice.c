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
  #define VOICE_HOT_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
  #define VOICE_ALIGN64 __attribute__((aligned(64)))
  #define VOICE_HOT_NOINLINE __attribute__((noinline))
#else
  #define VOICE_ALIGN64
  #define VOICE_HOT_NOINLINE
#endif

/* Hot init/start/port-bitmap state shares one cache line so idle API probes
 * (Read/Write/SetVolume/SetMute) never touch the port array. */
typedef struct {
    int initialized;
    int started;
    u32 ports_used;
    int trace;           /* -1 = unresolved; PS3_VERBOSE truthy enables logs */
    u8 _pad_cacheline[48];   /* 16 -> 64 bytes */
} VoiceState;
static VOICE_ALIGN64 VoiceState s_state = { 0, 0, 0, -1, { 0 } };   /* trace starts unresolved */
typedef char voice_state_cacheline_check[(sizeof(VoiceState) == 64) ? 1 : -1];

/* One cache line per port slot so idle port probes touch one line.  The
 * ports_used bitmask is the authoritative slot state, so no in_use flag. */
typedef struct {
    CellVoicePortParam param;
    u8 _pad_cacheline[28];   /* 36 -> 64 bytes */
} VoicePort;
typedef char voice_port_cacheline_check[(sizeof(VoicePort) == 64) ? 1 : -1];

static VOICE_ALIGN64 VoicePort s_ports[CELL_VOICE_PORT_MAX];

#define VOICE_PORT_MASK ((u32)((1u << CELL_VOICE_PORT_MAX) - 1u))

static inline int voice_port_in_use(CellVoicePortId portId)
{
    /* Shift the mask instead of materialising 1u << portId: the guarded
     * bound keeps the variable shift well-defined and trims every probe. */
    return portId < CELL_VOICE_PORT_MAX &&
           ((s_state.ports_used >> portId) & 1u) != 0u;
}

static inline int voice_first_free_port(u32 used)
{
    const u32 free_mask = ~used & VOICE_PORT_MASK;
    if (!free_mask) return -1;
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(free_mask);
#else
    int i = 0;
    while (!(free_mask & (1u << i))) i++;
    return i;
#endif
}

/* Cached opt-in trace flag shares the hot state cache line (as in cellMic). */
static PPU_MEM_NOINLINE int voice_trace_resolve(void)
{
    const char* e = getenv("PS3_VERBOSE");
    const int v = (e && e[0] && e[0] != '0') ? 1 : 0;
    VOICE_STORE_RLX32(&s_state.trace, v);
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

/* Trace-enabled / first-call paths run out of line so the ordinary
 * PS3_VERBOSE-off API entries are frameless leaf functions. */
static PPU_MEM_NOINLINE s32 voice_cold_init(int trace)
{
    if (trace < 0) trace = voice_trace_resolve();
    if (trace) voice_trace_init();
    if (PPU_MEM_UNLIKELY(VOICE_LOAD_RLX32(&s_state.initialized)))
        return (s32)CELL_VOICE_ERROR_ALREADY_INITIALIZED;
    /* Clearing the usage bitmask is enough: a reserved slot's param copy is
     * always written in full by CreatePort, and GetPortInfo checks the mask. */
    s_state.ports_used = 0;
    VOICE_STORE_RLX32(&s_state.initialized, 1);
    VOICE_STORE_RLX32(&s_state.started, 0);
    return CELL_OK;
}
static PPU_MEM_NOINLINE s32 voice_cold_end(int trace)
{
    if (trace < 0) trace = voice_trace_resolve();
    if (trace) voice_trace_end();
    VOICE_STORE_RLX32(&s_state.initialized, 0);
    VOICE_STORE_RLX32(&s_state.started, 0);
    return CELL_OK;
}
static PPU_MEM_NOINLINE s32 voice_cold_start(int trace)
{
    if (trace < 0) trace = voice_trace_resolve();
    if (trace) voice_trace_start();
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_state.initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    VOICE_STORE_RLX32(&s_state.started, 1);
    return CELL_OK;
}
static PPU_MEM_NOINLINE s32 voice_cold_stop(int trace)
{
    if (trace < 0) trace = voice_trace_resolve();
    if (trace) voice_trace_stop();
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_state.initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    VOICE_STORE_RLX32(&s_state.started, 0);
    return CELL_OK;
}

/* API */

s32 cellVoiceInit(const CellVoiceInitParam* param)
{
    (void)param;
    const int trace = VOICE_LOAD_RLX32(&s_state.trace);
    if (PPU_MEM_UNLIKELY(trace != 0))
        return voice_cold_init(trace);
    if (PPU_MEM_UNLIKELY(VOICE_LOAD_RLX32(&s_state.initialized)))
        return (s32)CELL_VOICE_ERROR_ALREADY_INITIALIZED;
    /* Clearing the usage bitmask is enough: a reserved slot's param copy is
     * always written in full by CreatePort, and GetPortInfo checks the mask. */
    s_state.ports_used = 0;
    VOICE_STORE_RLX32(&s_state.initialized, 1);
    VOICE_STORE_RLX32(&s_state.started, 0);
    return CELL_OK;
}

s32 cellVoiceEnd(void)
{
    const int trace = VOICE_LOAD_RLX32(&s_state.trace);
    if (PPU_MEM_UNLIKELY(trace != 0))
        return voice_cold_end(trace);
    VOICE_STORE_RLX32(&s_state.initialized, 0);
    VOICE_STORE_RLX32(&s_state.started, 0);
    return CELL_OK;
}

s32 cellVoiceCreatePort(const CellVoicePortParam* param, CellVoicePortId* portId)
{
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_state.initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    if (PPU_MEM_UNLIKELY(!param || !portId))
        return (s32)CELL_VOICE_ERROR_INVALID_ARGUMENT;

    /* Snapshot the usage mask once: reserve the slot, copy the guest param,
     * then publish the updated mask without reloading it. */
    const u32 used = s_state.ports_used;
    const int i = voice_first_free_port(used);
    if (PPU_MEM_UNLIKELY(i < 0))
        return (s32)CELL_VOICE_ERROR_OUT_OF_MEMORY;
    s_ports[i].param = *GUEST_PTR(param, const CellVoicePortParam*);
    s_state.ports_used = used | (1u << i);
    vm_write32((u32)(uintptr_t)portId, (u32)i);
    return CELL_OK;
}

s32 cellVoiceDeletePort(CellVoicePortId portId)
{
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_state.initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    if (PPU_MEM_UNLIKELY(!voice_port_in_use(portId)))
        return (s32)CELL_VOICE_ERROR_PORT_NOT_FOUND;
    s_state.ports_used &= ~(1u << portId);
    return CELL_OK;
}

s32 cellVoiceConnectIPortToOPort(CellVoicePortId inPortId, CellVoicePortId outPortId)
{
    (void)inPortId; (void)outPortId;
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_state.initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    return CELL_OK;
}

s32 cellVoiceDisconnectIPortFromOPort(CellVoicePortId inPortId, CellVoicePortId outPortId)
{
    /* Identical init-check stub contract to ConnectIPortToOPort. */
    return cellVoiceConnectIPortToOPort(inPortId, outPortId);
}

s32 cellVoiceStart(void)
{
    const int trace = VOICE_LOAD_RLX32(&s_state.trace);
    if (PPU_MEM_UNLIKELY(trace != 0))
        return voice_cold_start(trace);
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_state.initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    VOICE_STORE_RLX32(&s_state.started, 1);
    return CELL_OK;
}

s32 cellVoiceStop(void)
{
    const int trace = VOICE_LOAD_RLX32(&s_state.trace);
    if (PPU_MEM_UNLIKELY(trace != 0))
        return voice_cold_stop(trace);
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_state.initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    VOICE_STORE_RLX32(&s_state.started, 0);
    return CELL_OK;
}

s32 cellVoiceSetNotifyEventType(u32 eventType, u32 enableFlag)
{
    (void)eventType; (void)enableFlag;
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_state.initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    return CELL_OK;
}

s32 cellVoiceSetMuteFlag(CellVoicePortId portId, u32 muteFlag)
{
    (void)muteFlag;
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_state.initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    if (PPU_MEM_UNLIKELY(!voice_port_in_use(portId)))
        return (s32)CELL_VOICE_ERROR_PORT_NOT_FOUND;
    return CELL_OK;
}

s32 cellVoiceSetVolume(CellVoicePortId portId, float volume)
{
    (void)volume;
    /* Same validation-only contract as SetMuteFlag. */
    return cellVoiceSetMuteFlag(portId, 0u);
}

s32 cellVoiceGetPortInfo(CellVoicePortId portId, CellVoicePortParam* param)
{
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_state.initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    if (PPU_MEM_UNLIKELY(!voice_port_in_use(portId)))
        return (s32)CELL_VOICE_ERROR_PORT_NOT_FOUND;
    if (PPU_MEM_UNLIKELY(!param))
        return (s32)CELL_VOICE_ERROR_INVALID_ARGUMENT;
    *GUEST_PTR(param, CellVoicePortParam*) = s_ports[portId].param;
    return CELL_OK;
}

/* Shared port probe + zero-length reply for the two I/O stubs.  Keeping it
 * out of line lets both exports be tiny shims and share one coherency path;
 * it is on the success path, so it must not be placed in the cold partition. */
static VOICE_HOT_NOINLINE s32 voice_io_stub(CellVoicePortId portId, u32* size)
{
    if (PPU_MEM_UNLIKELY(!VOICE_LOAD_RLX32(&s_state.initialized)))
        return (s32)CELL_VOICE_ERROR_NOT_INITIALIZED;
    if (PPU_MEM_UNLIKELY(!voice_port_in_use(portId)))
        return (s32)CELL_VOICE_ERROR_PORT_NOT_FOUND;
    if (size) vm_write32((u32)(uintptr_t)size, 0);
    return CELL_OK;
}

s32 cellVoiceWriteToIPort(CellVoicePortId portId, const void* data, u32* size)
{
    (void)data;   /* Accept and discard voice data */
    return voice_io_stub(portId, size);
}

s32 cellVoiceReadFromOPort(CellVoicePortId portId, void* data, u32* size)
{
    (void)data;   /* No voice data to return */
    return voice_io_stub(portId, size);
}

s32 cellVoiceSetCallback(CellVoiceEventCallback callback, void* arg)
{
    (void)callback; (void)arg;
    /* Identical init-check contract to SetNotifyEventType. */
    return cellVoiceSetNotifyEventType(0u, 0u);
}
