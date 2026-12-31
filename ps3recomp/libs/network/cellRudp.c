/*
 * ps3recomp - cellRudp HLE implementation
 *
 * Offline stub. Context management works, connect/send return errors.
 */

#include "cellRudp.h"
#include <stdio.h>
#include <stdlib.h>   /* getenv */
#include <string.h>
#include "../../runtime/ppu/ppu_memory.h"   /* vm_write*: guest EA -> host, byte-swapped */

#if defined(__GNUC__) || defined(__clang__)
#  define RUDP_LOAD_RLX32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#  define RUDP_STORE_RLX32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#else
#  define RUDP_LOAD_RLX32(p)    (*(const volatile int*)(p))
#  define RUDP_STORE_RLX32(p,v) (*(volatile int*)(p) = (int)(v))
#endif

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables per-call logs. */
static int s_rudp_trace = -1;
static PPU_MEM_NOINLINE int rudp_trace_resolve(void)
{
    const char* e = getenv("PS3_VERBOSE");
    const int v = (e && e[0] && e[0] != '0') ? 1 : 0;
    RUDP_STORE_RLX32(&s_rudp_trace, v);
    return v;
}
static PPU_FORCEINLINE int rudp_trace_on(void)
{
    const int v = RUDP_LOAD_RLX32(&s_rudp_trace);
    if (PPU_MEM_UNLIKELY(v < 0))
        return rudp_trace_resolve();
    return v;
}

/* Cold trace helpers keep formatting/code size out of the hot frames. */
static PPU_MEM_NOINLINE void rudp_trace_init(void)
{
    printf("[cellRudp] Init()\n");
}
static PPU_MEM_NOINLINE void rudp_trace_end(void)
{
    printf("[cellRudp] End()\n");
}
static PPU_MEM_NOINLINE void rudp_trace_create_context(void)
{
    printf("[cellRudp] CreateContext()\n");
}
static PPU_MEM_NOINLINE void rudp_trace_destroy_context(CellRudpCtxId ctxId)
{
    printf("[cellRudp] DestroyContext(%u)\n", ctxId);
}
static PPU_MEM_NOINLINE void rudp_trace_connect_offline(void)
{
    printf("[cellRudp] Connect() - offline\n");
}

/* Internal state */

static int s_initialized = 0;

typedef struct {
    int in_use;
    s32 state;
    CellRudpEventHandler handler;
    void* handlerArg;
} RudpCtx;

static RudpCtx s_ctx[CELL_RUDP_CTX_MAX];

/* Bounds + single relaxed flag load for the context lookup fast path. */
static PPU_FORCEINLINE RudpCtx* rudp_ctx_get(CellRudpCtxId ctxId)
{
    if (PPU_MEM_UNLIKELY(ctxId >= CELL_RUDP_CTX_MAX))
        return NULL;
    RudpCtx* c = &s_ctx[ctxId];
    if (PPU_MEM_UNLIKELY(!RUDP_LOAD_RLX32(&c->in_use)))
        return NULL;
    return c;
}

/* API */

s32 cellRudpInit(u32 maxContexts)
{
    (void)maxContexts;
    if (PPU_MEM_UNLIKELY(rudp_trace_on()))
        rudp_trace_init();
    if (PPU_MEM_UNLIKELY(RUDP_LOAD_RLX32(&s_initialized)))
        return (s32)CELL_RUDP_ERROR_ALREADY_INITIALIZED;
    memset(s_ctx, 0, sizeof(s_ctx));
    RUDP_STORE_RLX32(&s_initialized, 1);
    return CELL_OK;
}

s32 cellRudpEnd(void)
{
    if (PPU_MEM_UNLIKELY(rudp_trace_on()))
        rudp_trace_end();
    RUDP_STORE_RLX32(&s_initialized, 0);
    return CELL_OK;
}

s32 cellRudpCreateContext(const CellRudpOption* option,
                            CellRudpEventHandler handler,
                            void* arg, CellRudpCtxId* ctxId)
{
    (void)option;
    if (PPU_MEM_UNLIKELY(rudp_trace_on()))
        rudp_trace_create_context();

    if (PPU_MEM_UNLIKELY(!RUDP_LOAD_RLX32(&s_initialized)))
        return (s32)CELL_RUDP_ERROR_NOT_INITIALIZED;
    if (PPU_MEM_UNLIKELY(!ctxId))
        return (s32)CELL_RUDP_ERROR_INVALID_ARGUMENT;

    RudpCtx* c = s_ctx;
    for (u32 i = 0; i < CELL_RUDP_CTX_MAX; i++, c++) {
        if (!RUDP_LOAD_RLX32(&c->in_use)) {
            /* Every field is written below; no full-slot memset needed. */
            c->handler = handler;
            c->handlerArg = arg;
            RUDP_STORE_RLX32(&c->state, CELL_RUDP_STATE_IDLE);
            RUDP_STORE_RLX32(&c->in_use, 1);
            vm_write32((u32)(uintptr_t)ctxId, i);
            return CELL_OK;
        }
    }
    return (s32)CELL_RUDP_ERROR_OUT_OF_MEMORY;
}

s32 cellRudpDestroyContext(CellRudpCtxId ctxId)
{
    if (PPU_MEM_UNLIKELY(rudp_trace_on()))
        rudp_trace_destroy_context(ctxId);
    RudpCtx* c = rudp_ctx_get(ctxId);
    if (PPU_MEM_UNLIKELY(!c))
        return (s32)CELL_RUDP_ERROR_CTX_NOT_FOUND;
    RUDP_STORE_RLX32(&c->in_use, 0);
    return CELL_OK;
}

s32 cellRudpBind(CellRudpCtxId ctxId, u16 port)
{
    (void)port;
    if (PPU_MEM_UNLIKELY(!rudp_ctx_get(ctxId)))
        return (s32)CELL_RUDP_ERROR_CTX_NOT_FOUND;
    return CELL_OK;
}

s32 cellRudpConnect(CellRudpCtxId ctxId, u32 addr, u16 port)
{
    (void)addr; (void)port;
    if (PPU_MEM_UNLIKELY(rudp_trace_on()))
        rudp_trace_connect_offline();
    if (PPU_MEM_UNLIKELY(!rudp_ctx_get(ctxId)))
        return (s32)CELL_RUDP_ERROR_CTX_NOT_FOUND;
    return (s32)CELL_RUDP_ERROR_NOT_CONNECTED;
}

s32 cellRudpClose(CellRudpCtxId ctxId)
{
    RudpCtx* c = rudp_ctx_get(ctxId);
    if (PPU_MEM_UNLIKELY(!c))
        return (s32)CELL_RUDP_ERROR_CTX_NOT_FOUND;
    RUDP_STORE_RLX32(&c->state, CELL_RUDP_STATE_IDLE);
    return CELL_OK;
}

s32 cellRudpSend(CellRudpCtxId ctxId, const void* data, u32 size)
{
    (void)data; (void)size;
    if (PPU_MEM_UNLIKELY(!rudp_ctx_get(ctxId)))
        return (s32)CELL_RUDP_ERROR_CTX_NOT_FOUND;
    return (s32)CELL_RUDP_ERROR_NOT_CONNECTED;
}

s32 cellRudpRecv(CellRudpCtxId ctxId, void* data, u32 size, u32* received)
{
    (void)data; (void)size;
    if (PPU_MEM_UNLIKELY(!rudp_ctx_get(ctxId)))
        return (s32)CELL_RUDP_ERROR_CTX_NOT_FOUND;
    if (received) vm_write32((u32)(uintptr_t)received, (u32)0);
    return (s32)CELL_RUDP_ERROR_NOT_CONNECTED;
}

s32 cellRudpGetState(CellRudpCtxId ctxId, s32* state)
{
    RudpCtx* c = rudp_ctx_get(ctxId);
    if (PPU_MEM_UNLIKELY(!c))
        return (s32)CELL_RUDP_ERROR_CTX_NOT_FOUND;
    if (PPU_MEM_UNLIKELY(!state)) return (s32)CELL_RUDP_ERROR_INVALID_ARGUMENT;
    vm_write32((u32)(uintptr_t)state, (u32)RUDP_LOAD_RLX32(&c->state));
    return CELL_OK;
}

s32 cellRudpFlush(CellRudpCtxId ctxId)
{
    if (PPU_MEM_UNLIKELY(!rudp_ctx_get(ctxId)))
        return (s32)CELL_RUDP_ERROR_CTX_NOT_FOUND;
    return CELL_OK;
}

s32 cellRudpPoll(CellRudpCtxId ctxId, s32 events, s32* revents, u32 timeoutMs)
{
    (void)events; (void)timeoutMs;
    if (PPU_MEM_UNLIKELY(!rudp_ctx_get(ctxId)))
        return (s32)CELL_RUDP_ERROR_CTX_NOT_FOUND;
    if (revents) vm_write32((u32)(uintptr_t)revents, (u32)0);
    return CELL_OK;
}
