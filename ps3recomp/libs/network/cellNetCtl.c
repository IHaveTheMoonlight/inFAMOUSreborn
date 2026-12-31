/*
 * ps3recomp - cellNetCtl HLE implementation
 *
 * Provides network control state and info queries.  Returns sensible
 * defaults so that games see an active wired network connection.
 */

#include "cellNetCtl.h"
#include "cellSysutil.h"   /* cellSysutilQueueEvent, CELL_SYSUTIL_MAX_CALLBACKS */
#include "../../runtime/ppu/ppu_memory.h"   /* vm_base, vm_write32 (guest mem) */
#include "ps3emu/endian.h" /* ps3_bswap32 -- CellNetCtlInfo/NatInfo integer fields are guest big-endian */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* Portable SIMD selection for fixed response copies/zeroing: x86-64
 * SSE2/SSE4.1/AVX2, ARM64 NEON, or the portable word-wise fallback below. */
#if (defined(__aarch64__) || defined(_M_ARM64)) && \
    (defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64))
#  if defined(_MSC_VER)
#    include <arm64_neon.h>
#  else
#    include <arm_neon.h>
#  endif
#  define NETCTL_HAVE_NEON 1
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#  include <immintrin.h>
#  if defined(__AVX2__)
#    define NETCTL_HAVE_AVX2 1
#  endif
#  if defined(__SSE2__) || defined(_M_X64) || \
      (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#    define NETCTL_HAVE_SSE2 1
#  endif
#endif

static inline void netctl_zero_bytes(void* dst, size_t n)
{
    uint8_t* p = (uint8_t*)dst;
#if defined(NETCTL_HAVE_AVX2)
    {
        const __m256i z = _mm256_setzero_si256();
        while (n >= 32) {
            _mm256_storeu_si256((__m256i*)(void*)p, z);
            p += 32; n -= 32;
        }
    }
#endif
#if defined(NETCTL_HAVE_SSE2)
    {
        const __m128i z = _mm_setzero_si128();
        while (n >= 16) {
            _mm_storeu_si128((__m128i*)(void*)p, z);
            p += 16; n -= 16;
        }
    }
#elif defined(NETCTL_HAVE_NEON)
    {
        const uint8x16_t z = vdupq_n_u8(0);
        while (n >= 16) {
            vst1q_u8(p, z);
            p += 16; n -= 16;
        }
    }
#else
    while (n >= 8) {
        uint64_t z = 0;
        memcpy(p, &z, sizeof(z));
        p += 8; n -= 8;
    }
#endif
    if (n >= 8) {
        uint64_t z = 0;
        memcpy(p, &z, sizeof(z));
        p += 8; n -= 8;
    }
    if (n >= 4) {
        uint32_t z = 0;
        memcpy(p, &z, sizeof(z));
        p += 4; n -= 4;
    }
    if (n) memset(p, 0, n);
}

static PPU_FORCEINLINE void netctl_copy_bytes(void* dst, const void* src,
                                              size_t n)
{
    uint8_t* d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
#if defined(NETCTL_HAVE_AVX2)
    while (n >= 32) {
        _mm256_storeu_si256((__m256i*)(void*)d,
                            _mm256_loadu_si256((const __m256i*)(const void*)s));
        d += 32; s += 32; n -= 32;
    }
#endif
#if defined(NETCTL_HAVE_SSE2)
    while (n >= 16) {
        _mm_storeu_si128((__m128i*)(void*)d,
                         _mm_loadu_si128((const __m128i*)(const void*)s));
        d += 16; s += 16; n -= 16;
    }
#elif defined(NETCTL_HAVE_NEON)
    while (n >= 16) {
        vst1q_u8(d, vld1q_u8(s));
        d += 16; s += 16; n -= 16;
    }
#else
    while (n >= 8) {
        uint64_t t;
        memcpy(&t, s, sizeof(t));
        memcpy(d, &t, sizeof(t));
        d += 8; s += 8; n -= 8;
    }
#endif
    if (n >= 8) {
        uint64_t t;
        memcpy(&t, s, sizeof(t));
        memcpy(d, &t, sizeof(t));
        d += 8; s += 8; n -= 8;
    }
    if (n >= 4) {
        uint32_t t;
        memcpy(&t, s, sizeof(t));
        memcpy(d, &t, sizeof(t));
        d += 4; s += 4; n -= 4;
    }
    if (n) memcpy(d, s, n);
}

static inline void netctl_zero16(void* dst)
{
    uint8_t* p = (uint8_t*)dst;
#if defined(NETCTL_HAVE_SSE2)
    _mm_storeu_si128((__m128i*)(void*)p, _mm_setzero_si128());
#elif defined(NETCTL_HAVE_NEON)
    vst1q_u8(p, vdupq_n_u8(0));
#else
    uint64_t z = 0;
    memcpy(p, &z, sizeof(z));
    memcpy(p + 8, &z, sizeof(z));
#endif
}

/* The generic HLE adapter passes GUEST addresses for pointer args; translate to
 * a host pointer (struct out-params) or write scalars big-endian via vm_write32. */
#define GUEST_PTR(p, T) ((T)((p) ? (void*)(vm_base + (uint32_t)(uintptr_t)(p)) : (void*)0))

#if defined(__GNUC__) || defined(__clang__)
#  define NETCTL_LOAD_RLX32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#  define NETCTL_STORE_RLX32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#else
#  define NETCTL_LOAD_RLX32(p)    (*(const volatile int*)(p))
#  define NETCTL_STORE_RLX32(p,v) (*(volatile int*)(p) = (int)(v))
#endif

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <sys/socket.h>
#include <netdb.h>
#include <unistd.h>
#include <ifaddrs.h>
#endif

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

static int s_netctl_initialized = 0;

/* Offline by default: titles gate their whole online boot path on this state
 * and hang waiting on PSN jobs that can never complete if we claim a live
 * connection. A real console with no link reports Disconnected and games take
 * their offline path (verified against LBP's working RPCS3 boot, where
 * GetState never reported a connection). PS3_NET_ONLINE=1 restores the old
 * fake-connected behaviour for online experiments. */
static int s_netctl_online = -1;
static PPU_MEM_NOINLINE int netctl_online_init_slow(void)
{
    int v = getenv("PS3_NET_ONLINE") ? 1 : 0;
    NETCTL_STORE_RLX32(&s_netctl_online, v);
    return v;
}
static inline int netctl_online(void)
{
    int cached = NETCTL_LOAD_RLX32(&s_netctl_online);
    if (PPU_MEM_UNLIKELY(cached < 0)) return netctl_online_init_slow();
    return cached;
}

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables per-call logs. */
static int s_netctl_trace = -1;
static PPU_MEM_NOINLINE int netctl_trace_init_slow(void)
{
    const char* e = getenv("PS3_VERBOSE");
    int v = (e && e[0] && e[0] != '0') ? 1 : 0;
    NETCTL_STORE_RLX32(&s_netctl_trace, v);
    return v;
}
static inline int netctl_trace_on(void)
{
    int v = NETCTL_LOAD_RLX32(&s_netctl_trace);
    if (PPU_MEM_UNLIKELY(v < 0)) return netctl_trace_init_slow();
    return v;
}

/* Cold trace helpers keep formatting/code size out of the hot frames.  Each
 * re-checks the cached flag itself so hot paths only test the flag and
 * tail-call the cold helper when tracing may be enabled. */
#define NETCTL_TRACE_PENDING() (NETCTL_LOAD_RLX32(&s_netctl_trace) != 0)

static PPU_MEM_NOINLINE void netctl_trace_init(void)
{
    if (netctl_trace_on())
        printf("[cellNetCtl] Init()\n");
}
static PPU_MEM_NOINLINE void netctl_trace_term(void)
{
    if (netctl_trace_on())
        printf("[cellNetCtl] Term()\n");
}
static PPU_MEM_NOINLINE s32 netctl_trace_get_state_cold(int online)
{
    if (netctl_trace_on()) {
        if (online)
            printf("[cellNetCtl] GetState() -> IPObtained\n");
        else
            printf("[cellNetCtl] GetState() -> error NOT_INITIALIZED (offline mode)\n");
    }
    return online ? CELL_OK : CELL_NET_CTL_ERROR_NOT_INITIALIZED;
}
static PPU_MEM_NOINLINE s32 netctl_trace_get_info_ok(s32 code)
{
    if (netctl_trace_on())
        printf("[cellNetCtl] GetInfo(code=%d) -> OK\n", code);
    return CELL_OK;
}
static PPU_MEM_NOINLINE s32 netctl_trace_get_info_unknown(s32 code)
{
    if (netctl_trace_on())
        printf("[cellNetCtl] GetInfo(code=%d) - unknown code\n", code);
    return CELL_NET_CTL_ERROR_INVALID_CODE;
}
static PPU_MEM_NOINLINE s32 netctl_trace_get_nat_info(void)
{
    if (netctl_trace_on())
        printf("[cellNetCtl] GetNatInfo() -> NAT Type 2\n");
    return CELL_OK;
}
static PPU_MEM_NOINLINE s32 netctl_trace_add_handler(s32 hid)
{
    if (netctl_trace_on())
        printf("[cellNetCtl] AddHandler(hid=%d)\n", hid);
    return CELL_OK;
}
static PPU_MEM_NOINLINE s32 netctl_trace_del_handler(s32 hid)
{
    if (netctl_trace_on())
        printf("[cellNetCtl] DelHandler(hid=%d)\n", hid);
    return CELL_OK;
}
static PPU_MEM_NOINLINE void netctl_trace_netstart_load_async(void)
{
    if (netctl_trace_on())
        printf("[cellNetCtl] NetStartDialogLoadAsync() -> auto-connect\n");
}
static PPU_MEM_NOINLINE s32 netctl_trace_netstart_abort_async(void)
{
    if (netctl_trace_on())
        printf("[cellNetCtl] NetStartDialogAbortAsync()\n");
    return CELL_OK;
}
static PPU_MEM_NOINLINE void netctl_trace_netstart_unload_async(void)
{
    if (netctl_trace_on())
        printf("[cellNetCtl] NetStartDialogUnloadAsync() -> result=0 (connected)\n");
}

typedef struct {
    int              in_use;
    cellNetCtlHandler handler;
    void*            arg;
} NetCtlHandlerSlot;

static NetCtlHandlerSlot s_handlers[CELL_NET_CTL_HANDLER_MAX];

/* Zero-padded guest response templates so one 16/8-byte copy fills the field. */
static const u8 k_netctl_mac[8] = { 0x00, 0x04, 0x1F, 0xAB, 0xCD, 0xEF, 0, 0 };
static const char k_netctl_netmask[16] = "255.255.255.0";
static const char k_netctl_route[16] = "192.168.1.1";
static const char k_netctl_dns1[16] = "8.8.8.8";
static const char k_netctl_dns2[16] = "8.8.4.4";
/* Fixed 20-byte big-endian NatInfo: size=20, statuses=0, NAT type 2, no map. */
static const u8 k_netctl_nat_info[20] = {
    0, 0, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0
};

static char* netctl_put_octet(char* p, unsigned v)
{
    if (v >= 100u) {
        unsigned q = v / 100u;
        v -= q * 100u;
        *p++ = (char)('0' + q);
        *p++ = (char)('0' + v / 10u);
        *p++ = (char)('0' + v % 10u);
    } else if (v >= 10u) {
        *p++ = (char)('0' + v / 10u);
        *p++ = (char)('0' + v % 10u);
    } else {
        *p++ = (char)('0' + v);
    }
    return p;
}

static void netctl_format_ipv4(char* buf, size_t buflen, const u8* ip)
{
    if (!buflen) return;
    char tmp[16];
    char* p = netctl_put_octet(tmp, ip[0]); *p++ = '.';
    p = netctl_put_octet(p, ip[1]); *p++ = '.';
    p = netctl_put_octet(p, ip[2]); *p++ = '.';
    p = netctl_put_octet(p, ip[3]);
    size_t n = (size_t)(p - tmp);
    if (n >= buflen) n = buflen - 1;
    memcpy(buf, tmp, n);
    buf[n] = '\0';
}

/* Try to get the host machine's IP address */
static PPU_MEM_NOINLINE int netctl_get_host_ip(char* buf, size_t buflen)
{
#ifdef _WIN32
    WSADATA wsa;
    char hostname[256];
    struct addrinfo hints, *res;
    int ret;

    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0)
        goto fallback;

    if (gethostname(hostname, sizeof(hostname)) != 0) {
        WSACleanup();
        goto fallback;
    }

    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;

    ret = getaddrinfo(hostname, NULL, &hints, &res);
    if (ret != 0 || !res) {
        WSACleanup();
        goto fallback;
    }

    {
        struct sockaddr_in* addr = (struct sockaddr_in*)res->ai_addr;
        netctl_format_ipv4(buf, buflen, (const u8*)&addr->sin_addr);
    }
    freeaddrinfo(res);
    /* Don't WSACleanup here -- we may need it later */
    return 1;
#else
    char hostname[256];
    struct addrinfo hints, *res;
    int ret;

    if (gethostname(hostname, sizeof(hostname)) != 0)
        goto fallback;

    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;

    ret = getaddrinfo(hostname, NULL, &hints, &res);
    if (ret != 0 || !res)
        goto fallback;

    {
        struct sockaddr_in* addr = (struct sockaddr_in*)res->ai_addr;
        netctl_format_ipv4(buf, buflen, (const u8*)&addr->sin_addr);
    }
    freeaddrinfo(res);
    return 1;
#endif

fallback:
    {
        static const u8 k_fallback[4] = { 192, 168, 1, 100 };
        netctl_format_ipv4(buf, buflen, k_fallback);
    }
    return 0;
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

static PPU_MEM_NOINLINE s32 netctl_get_state_cold(u32 state_ea, int online)
{
    if (online < 0) online = netctl_online();
    vm_write32(state_ea, online ? CELL_NET_CTL_STATE_IPObtained
                                : CELL_NET_CTL_STATE_Disconnected);
    return netctl_trace_get_state_cold(online);
}

s32 cellNetCtlInit(void)
{
    if (PPU_MEM_UNLIKELY(NETCTL_TRACE_PENDING()))
        netctl_trace_init();

    if (NETCTL_LOAD_RLX32(&s_netctl_initialized))
        return CELL_NET_CTL_ERROR_NOT_TERMINATED;

    memset(s_handlers, 0, sizeof(s_handlers));
    NETCTL_STORE_RLX32(&s_netctl_initialized, 1);
    return CELL_OK;
}

void cellNetCtlTerm(void)
{
    if (PPU_MEM_UNLIKELY(NETCTL_TRACE_PENDING()))
        netctl_trace_term();

    memset(s_handlers, 0, sizeof(s_handlers));
    NETCTL_STORE_RLX32(&s_netctl_initialized, 0);
}

s32 cellNetCtlGetState(s32* state)
{
    if (PPU_MEM_UNLIKELY(!NETCTL_LOAD_RLX32(&s_netctl_initialized)))
        return CELL_NET_CTL_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!state))
        return CELL_NET_CTL_ERROR_INVALID_ADDR;

    u32 state_ea = (uint32_t)(uintptr_t)state;
    int online = NETCTL_LOAD_RLX32(&s_netctl_online);
    if (PPU_MEM_UNLIKELY(online < 0 ||
                         (g_ww_hi | (u32)g_resv_store_active) != 0u ||
                         ppu_mem_coh_maybe_(state_ea)))
        return netctl_get_state_cold(state_ea, online);

    /* Offline: FAIL the query rather than report state=Disconnected.
     * LBP's connect job (sub_F433C(0)) polls GetState forever until
     * IPObtained and only exits on ret<0 -- and the working RPCS3 boot
     * shows exactly one GetState call failing with NOT_INITIALIZED,
     * after which the game proceeds offline. Still write a sane state
     * for callers that ignore the return value. */
    u32 state_be = ps3_bswap32(online ? CELL_NET_CTL_STATE_IPObtained
                                      : CELL_NET_CTL_STATE_Disconnected);
    memcpy(vm_ptr8(state_ea), &state_be, sizeof(state_be));
    if (PPU_MEM_UNLIKELY(NETCTL_TRACE_PENDING()))
        return netctl_trace_get_state_cold(online);
    return online ? CELL_OK : CELL_NET_CTL_ERROR_NOT_INITIALIZED;
}

static PPU_MEM_NOINLINE s32 netctl_info_invalid(CellNetCtlInfo* info)
{
    netctl_zero_bytes(info, sizeof(CellNetCtlInfo));
    return CELL_NET_CTL_ERROR_INVALID_CODE;
}

static PPU_FORCEINLINE s32 netctl_fill_info_basic(s32 code, CellNetCtlInfo* info)
{
    switch (code)
    {
    case CELL_NET_CTL_INFO_DEVICE:
        info->device = ps3_bswap32((u32)CELL_NET_CTL_DEVICE_WIRED);
        break;

    case CELL_NET_CTL_INFO_ETHER_ADDR:
        /* Fake PS3-like MAC: 00:04:1F:xx:xx:xx (Sony OUI) */
        netctl_copy_bytes(&info->ether_addr, k_netctl_mac,
                          sizeof(info->ether_addr));
        break;

    case CELL_NET_CTL_INFO_MTU:
        info->mtu = ps3_bswap32(1500u);
        break;

    case CELL_NET_CTL_INFO_LINK_TYPE:
        info->link_type = ps3_bswap32((u32)CELL_NET_CTL_LINK_TYPE_1000BASE_FULL);
        break;

    case CELL_NET_CTL_INFO_NETMASK:
        netctl_copy_bytes(info->netmask, k_netctl_netmask, sizeof(info->netmask));
        break;

    case CELL_NET_CTL_INFO_DEFAULT_ROUTE:
        netctl_copy_bytes(info->default_route, k_netctl_route,
                          sizeof(info->default_route));
        break;

    case CELL_NET_CTL_INFO_PRIMARY_DNS:
        netctl_copy_bytes(info->primary_dns, k_netctl_dns1,
                          sizeof(info->primary_dns));
        break;

    case CELL_NET_CTL_INFO_SECONDARY_DNS:
        netctl_copy_bytes(info->secondary_dns, k_netctl_dns2,
                          sizeof(info->secondary_dns));
        break;

    case CELL_NET_CTL_INFO_IP_CONFIG:
        info->ip_config = 0; /* DHCP */
        break;

    case CELL_NET_CTL_INFO_HTTP_PROXY_CONFIG:
        info->http_proxy_config = 0; /* disabled */
        break;

    case CELL_NET_CTL_INFO_UPNP_CONFIG:
        info->upnp_config = ps3_bswap32(1u); /* enabled */
        break;

    default:
        return netctl_info_invalid(info);
    }
    return CELL_OK;
}

static PPU_MEM_NOINLINE s32 netctl_get_info_cold(s32 code, CellNetCtlInfo* info)
{
    s32 ret;
    if (code == CELL_NET_CTL_INFO_LINK) {
        info->link = ps3_bswap32((u32)(netctl_online() ? CELL_NET_CTL_LINK_CONNECTED
                                                       : CELL_NET_CTL_LINK_DISCONNECTED));
        ret = CELL_OK;
    } else if (code == CELL_NET_CTL_INFO_IP_ADDRESS) {
        netctl_zero16(info->ip_address);
        netctl_get_host_ip(info->ip_address, sizeof(info->ip_address));
        ret = CELL_OK;
    } else {
        ret = netctl_fill_info_basic(code, info);
    }
    if (NETCTL_TRACE_PENDING()) {
        if (ret == CELL_OK)
            return netctl_trace_get_info_ok(code);
        if (code != CELL_NET_CTL_INFO_LINK &&
            code != CELL_NET_CTL_INFO_IP_ADDRESS)
            return netctl_trace_get_info_unknown(code);
    }
    return ret;
}

s32 cellNetCtlGetInfo(s32 code, CellNetCtlInfo* info)
{
    if (PPU_MEM_UNLIKELY(!NETCTL_LOAD_RLX32(&s_netctl_initialized)))
        return CELL_NET_CTL_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!info))
        return CELL_NET_CTL_ERROR_INVALID_ADDR;

    info = GUEST_PTR(info, CellNetCtlInfo*);
    if (PPU_MEM_UNLIKELY(code == CELL_NET_CTL_INFO_LINK ||
                         code == CELL_NET_CTL_INFO_IP_ADDRESS ||
                         NETCTL_TRACE_PENDING()))
        return netctl_get_info_cold(code, info);

    return netctl_fill_info_basic(code, info);
}

s32 cellNetCtlGetNatInfo(CellNetCtlNatInfo* natInfo)
{
    if (PPU_MEM_UNLIKELY(!NETCTL_LOAD_RLX32(&s_netctl_initialized)))
        return CELL_NET_CTL_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!natInfo))
        return CELL_NET_CTL_ERROR_INVALID_ADDR;

    natInfo = GUEST_PTR(natInfo, CellNetCtlNatInfo*);
    netctl_copy_bytes(natInfo, k_netctl_nat_info, sizeof(k_netctl_nat_info));

    if (PPU_MEM_UNLIKELY(NETCTL_TRACE_PENDING()))
        return netctl_trace_get_nat_info();
    return CELL_OK;
}

static PPU_MEM_NOINLINE s32 netctl_add_handler_slow(u32 hid_ea, s32 hid)
{
    vm_write32(hid_ea, (uint32_t)hid);
    return netctl_trace_add_handler(hid);
}

s32 cellNetCtlAddHandler(cellNetCtlHandler handler, void* arg, s32* hid)
{
    if (PPU_MEM_UNLIKELY(!NETCTL_LOAD_RLX32(&s_netctl_initialized)))
        return CELL_NET_CTL_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!handler || !hid))
        return CELL_NET_CTL_ERROR_INVALID_ADDR;

    for (s32 i = 0; i < CELL_NET_CTL_HANDLER_MAX; i++) {
        if (!s_handlers[i].in_use) {
            s_handlers[i].in_use  = 1;
            s_handlers[i].handler = handler;
            s_handlers[i].arg     = arg;
            u32 hid_ea = (uint32_t)(uintptr_t)hid;   /* guest out-param */
            if (PPU_MEM_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                                 ppu_mem_coh_maybe_(hid_ea) ||
                                 NETCTL_TRACE_PENDING()))
                return netctl_add_handler_slow(hid_ea, i);
            u32 hid_be = ps3_bswap32((u32)i);
            memcpy(vm_ptr8(hid_ea), &hid_be, sizeof(hid_be));
            return CELL_OK;
        }
    }

    return CELL_NET_CTL_ERROR_HANDLER_MAX;
}

s32 cellNetCtlDelHandler(s32 hid)
{
    if (PPU_MEM_UNLIKELY(!NETCTL_LOAD_RLX32(&s_netctl_initialized)))
        return CELL_NET_CTL_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY((u32)hid >= (u32)CELL_NET_CTL_HANDLER_MAX))
        return CELL_NET_CTL_ERROR_INVALID_ID;

    if (PPU_MEM_UNLIKELY(!s_handlers[hid].in_use))
        return CELL_NET_CTL_ERROR_ID_NOT_FOUND;

    s_handlers[hid].in_use  = 0;
    s_handlers[hid].handler = NULL;
    s_handlers[hid].arg     = NULL;

    if (PPU_MEM_UNLIKELY(NETCTL_TRACE_PENDING()))
        return netctl_trace_del_handler(hid);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Net-start ("connect to PSN") dialog
 *
 * Real hardware shows a system dialog and signals progress asynchronously
 * through the cellSysutil callback queue (LOADED -> FINISHED), after which the
 * game calls UnloadAsync to retrieve the result. In an offline native recomp
 * there is nothing to show and we are already "connected", so we immediately
 * post LOADED + FINISHED to every registered sysutil callback slot and report a
 * successful result on unload. This unblocks the common boot-time "connecting
 * to network" gate without requiring a real PSN session.
 * -----------------------------------------------------------------------*/

static void netstart_broadcast(u32 status)
{
    /* Sysutil events target a specific slot; the game may have registered its
     * callback on any of them, so notify all and let it filter by status. */
    for (int slot = 0; slot < CELL_SYSUTIL_MAX_CALLBACKS; ++slot)
        cellSysutilQueueEvent(slot, status, 0);
}

s32 cellNetCtlNetStartDialogLoadAsync(const CellNetCtlNetStartDialogParam* param)
{
    (void)param;
    if (PPU_MEM_UNLIKELY(NETCTL_TRACE_PENDING()))
        netctl_trace_netstart_load_async();
    netstart_broadcast(CELL_SYSUTIL_NET_CTL_NETSTART_LOADED);
    netstart_broadcast(CELL_SYSUTIL_NET_CTL_NETSTART_FINISHED);
    return CELL_OK;
}

s32 cellNetCtlNetStartDialogAbortAsync(void)
{
    if (PPU_MEM_UNLIKELY(NETCTL_TRACE_PENDING()))
        return netctl_trace_netstart_abort_async();
    return CELL_OK;
}

s32 cellNetCtlNetStartDialogUnloadAsync(CellNetCtlNetStartDialogResult* result)
{
    if (result) {
        result = GUEST_PTR(result, CellNetCtlNetStartDialogResult*);
        result->result = 0;   /* 0 = connected; endian-safe */
    }
    if (PPU_MEM_UNLIKELY(NETCTL_TRACE_PENDING()))
        netctl_trace_netstart_unload_async();
    netstart_broadcast(CELL_SYSUTIL_NET_CTL_NETSTART_UNLOADED);
    return CELL_OK;
}
