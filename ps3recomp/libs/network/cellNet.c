/*
 * ps3recomp - cellNet HLE implementation
 *
 * Network core initialization. On Windows, initializes Winsock.
 * Provides DNS resolver stubs.
 */

#include "cellNet.h"
#include <stdio.h>
#include <stdlib.h>   /* getenv */
#include <string.h>
#include "../../runtime/ppu/ppu_memory.h"   /* vm_write*: guest EA -> host, byte-swapped */

#if defined(__GNUC__) || defined(__clang__)
#  define NET_LOAD_RLX32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#  define NET_STORE_RLX32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#else
#  define NET_LOAD_RLX32(p)    (*(const volatile int*)(p))
#  define NET_STORE_RLX32(p,v) (*(volatile int*)(p) = (int)(v))
#endif

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables per-call logs. */
static int s_net_trace = -1;
static PPU_MEM_NOINLINE int net_trace_resolve(void)
{
    const char* e = getenv("PS3_VERBOSE");
    const int v = (e && e[0] && e[0] != '0') ? 1 : 0;
    NET_STORE_RLX32(&s_net_trace, v);
    return v;
}
static PPU_FORCEINLINE int net_trace_on(void)
{
    const int v = NET_LOAD_RLX32(&s_net_trace);
    if (PPU_MEM_UNLIKELY(v < 0))
        return net_trace_resolve();
    return v;
}

/* Cold trace helpers keep formatting/code size out of the hot frames. */
static PPU_MEM_NOINLINE void net_trace_initialize(void)
{
    printf("[cellNet] Initialize()\n");
}
static PPU_MEM_NOINLINE void net_trace_finalize(void)
{
    printf("[cellNet] Finalize()\n");
}
static PPU_MEM_NOINLINE void net_trace_resolver_create(void)
{
    printf("[cellNet] ResolverCreate()\n");
}
static PPU_MEM_NOINLINE void net_trace_resolver_destroy(u32 resolver_id)
{
    printf("[cellNet] ResolverDestroy(id=%u)\n", resolver_id);
}
static PPU_MEM_NOINLINE void net_trace_resolver_start(u32 resolver_id,
                                                      const char* hostname)
{
    printf("[cellNet] ResolverStartAsynDNS(id=%u, host=%s)\n",
           resolver_id, hostname ? hostname : "(null)");
}
static PPU_MEM_NOINLINE void net_trace_resolved(const char* hostname, u32 resolved)
{
    printf("[cellNet] Resolved %s -> 0x%08X\n", hostname, resolved);
}
static PPU_MEM_NOINLINE void net_trace_resolve_failed(const char* hostname)
{
    printf("[cellNet] DNS lookup failed for %s\n", hostname);
}

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <netdb.h>
#include <arpa/inet.h>
#endif

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

static int s_net_initialized = 0;
static int s_net_pool_initialized = 0;

#define MAX_RESOLVERS 8

#define NET_RES_IN_USE 1u
#define NET_RES_DONE   2u

typedef struct {
    u32 flags;          /* NET_RES_IN_USE | NET_RES_DONE */
    u32 resolved_addr;
} ResolverSlot;

static ResolverSlot s_resolvers[MAX_RESOLVERS];

/* ---------------------------------------------------------------------------
 * Core network init/term
 *
 * cellNetCtlInit, cellNetCtlTerm are implemented in cellNetCtl.c.
 * sys_net_initialize_network_ex, sys_net_finalize_network are in sysNet.c.
 * We do NOT redefine them here to avoid duplicate symbol errors.
 * -----------------------------------------------------------------------*/

s32 cellNetInitialize(void)
{
    if (PPU_MEM_UNLIKELY(net_trace_on()))
        net_trace_initialize();

    if (PPU_MEM_UNLIKELY(NET_LOAD_RLX32(&s_net_initialized)))
        return (s32)CELL_NET_ERROR_ALREADY_INITIALIZED;

    if (!NET_LOAD_RLX32(&s_net_pool_initialized))
        sys_net_initialize_network_ex(NULL);

    memset(s_resolvers, 0, sizeof(s_resolvers));
    NET_STORE_RLX32(&s_net_initialized, 1);
    return CELL_OK;
}

s32 cellNetFinalize(void)
{
    if (PPU_MEM_UNLIKELY(net_trace_on()))
        net_trace_finalize();

    if (PPU_MEM_UNLIKELY(!NET_LOAD_RLX32(&s_net_initialized)))
        return (s32)CELL_NET_ERROR_NOT_INITIALIZED;

    NET_STORE_RLX32(&s_net_initialized, 0);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * DNS resolver
 * -----------------------------------------------------------------------*/

s32 cellNetResolverCreate(u32* resolver_id)
{
    if (PPU_MEM_UNLIKELY(net_trace_on()))
        net_trace_resolver_create();

    if (PPU_MEM_UNLIKELY(!resolver_id))
        return (s32)CELL_NET_ERROR_INVALID_ARG;

    ResolverSlot* slot = s_resolvers;
    for (u32 i = 0; i < MAX_RESOLVERS; i++, slot++) {
        if (!NET_LOAD_RLX32(&slot->flags)) {
            slot->resolved_addr = 0;
            NET_STORE_RLX32(&slot->flags, NET_RES_IN_USE);
            vm_write32((u32)(uintptr_t)resolver_id, i);
            return CELL_OK;
        }
    }
    return (s32)CELL_NET_ERROR_NO_MEMORY;
}

s32 cellNetResolverDestroy(u32 resolver_id)
{
    if (PPU_MEM_UNLIKELY(net_trace_on()))
        net_trace_resolver_destroy(resolver_id);

    if (PPU_MEM_UNLIKELY(resolver_id >= MAX_RESOLVERS))
        return (s32)CELL_NET_ERROR_INVALID_ARG;

    u32 flags = (u32)NET_LOAD_RLX32(&s_resolvers[resolver_id].flags);
    if (PPU_MEM_UNLIKELY(!(flags & NET_RES_IN_USE)))
        return (s32)CELL_NET_ERROR_INVALID_ARG;

    NET_STORE_RLX32(&s_resolvers[resolver_id].flags, flags & ~NET_RES_IN_USE);
    return CELL_OK;
}

s32 cellNetResolverStartAsynDNS(u32 resolver_id, const char* hostname,
                                  u32* addr, u32 timeout)
{
    (void)timeout;

    const int trace = net_trace_on();
    if (PPU_MEM_UNLIKELY(trace))
        net_trace_resolver_start(resolver_id, hostname);

    if (PPU_MEM_UNLIKELY(resolver_id >= MAX_RESOLVERS))
        return (s32)CELL_NET_ERROR_INVALID_ARG;

    u32 flags = (u32)NET_LOAD_RLX32(&s_resolvers[resolver_id].flags);
    if (PPU_MEM_UNLIKELY(!(flags & NET_RES_IN_USE)))
        return (s32)CELL_NET_ERROR_INVALID_ARG;

    if (PPU_MEM_UNLIKELY(!hostname || !addr))
        return (s32)CELL_NET_ERROR_INVALID_ARG;

    /* Synchronous DNS lookup using host resolver */
    static const struct addrinfo s_net_hints = {
        .ai_family = AF_INET, .ai_socktype = SOCK_STREAM
    };
    struct addrinfo* result = NULL;
    int rc = getaddrinfo(hostname, NULL, &s_net_hints, &result);
    if (PPU_MEM_UNLIKELY(rc != 0 || !result)) {
        if (PPU_MEM_UNLIKELY(trace))
            net_trace_resolve_failed(hostname);
        NET_STORE_RLX32(&s_resolvers[resolver_id].flags,
                        (flags & NET_RES_IN_USE) | NET_RES_DONE);
        return (s32)CELL_NET_ERROR_INVALID_ARG;
    }

    struct sockaddr_in* sin = (struct sockaddr_in*)result->ai_addr;
    u32 resolved = sin->sin_addr.s_addr;
    vm_write32((u32)(uintptr_t)addr, resolved);
    s_resolvers[resolver_id].resolved_addr = resolved;
    NET_STORE_RLX32(&s_resolvers[resolver_id].flags,
                    (flags & NET_RES_IN_USE) | NET_RES_DONE);
    freeaddrinfo(result);

    if (PPU_MEM_UNLIKELY(trace))
        net_trace_resolved(hostname, resolved);
    return CELL_OK;
}

s32 cellNetResolverPollDNS(u32 resolver_id, s32* result)
{
    if (PPU_MEM_UNLIKELY(resolver_id >= MAX_RESOLVERS))
        return (s32)CELL_NET_ERROR_INVALID_ARG;

    /* Idle poll: one relaxed flag load covers both in-use and completion. */
    u32 flags = (u32)NET_LOAD_RLX32(&s_resolvers[resolver_id].flags);
    if (PPU_MEM_UNLIKELY(!(flags & NET_RES_IN_USE)))
        return (s32)CELL_NET_ERROR_INVALID_ARG;

    if (result)
        vm_write32((u32)(uintptr_t)result, (flags & NET_RES_DONE) ? 0u : 1u);

    return CELL_OK;
}
