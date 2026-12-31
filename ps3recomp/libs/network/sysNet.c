/*
 * ps3recomp - sys_net module implementation
 *
 * The PS3 BSD socket API (libnet) passed through to host sockets: Winsock2 on
 * Windows, POSIX sockets elsewhere. It is OFF by default. ppu_sysprx.cpp's
 * offline model answers every libnet import unless PS3_NET_ONLINE is set, in
 * which case ps3_net_host_register() puts these handlers in front of it.
 *
 * Every pointer argument is a GUEST address, and everything the guest reads
 * back is big-endian: pollfd events, fd_set words, option values, socklen_t.
 * sockaddr_in needs no swap -- its port and address are already in network
 * order in guest memory, which is exactly what the host struct wants.
 *
 * errno is plain BSD (35 = EWOULDBLOCK). Winsock's WSAE* codes are BSD + 10000,
 * so Windows translates by subtraction; Linux numbers differ and get a table.
 */

#ifdef _WIN32
    #define WIN32_LEAN_AND_MEAN
    #include <winsock2.h>
    #include <ws2tcpip.h>
    typedef SOCKET host_socket_t;
    typedef WSAPOLLFD host_pollfd;
    #define HOST_INVALID_SOCKET INVALID_SOCKET
    #define HOST_SOCKET_ERROR   SOCKET_ERROR
    #define host_closesocket    closesocket
    #define host_poll           WSAPoll
#else
    #include <sys/types.h>
    #include <sys/socket.h>
    #include <netinet/in.h>
    #include <netinet/tcp.h>
    #include <netdb.h>
    #include <arpa/inet.h>
    #include <unistd.h>
    #include <fcntl.h>
    #include <errno.h>
    #include <poll.h>
    #include <time.h>
    typedef int host_socket_t;
    typedef struct pollfd host_pollfd;
    #define HOST_INVALID_SOCKET (-1)
    #define HOST_SOCKET_ERROR   (-1)
    #define host_closesocket    close
    #define host_poll           poll
#endif

#include "sysNet.h"
#include "../../runtime/ppu/ppu_context.h"
#include "../../runtime/ppu/ppu_memory.h"
#include "../../include/ps3emu/nid.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

/* Portable SIMD selection for fixed copies, zeroing and 32-bit byte swaps:
 * x86-64 SSE2/SSSE3/SSE4.1/AVX2, ARM64 NEON, or the portable word-wise
 * fallback below. */
#if (defined(__aarch64__) || defined(_M_ARM64)) && \
    (defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64))
#  if defined(_MSC_VER)
#    include <arm64_neon.h>
#  else
#    include <arm_neon.h>
#  endif
#  define SYSNET_HAVE_NEON 1
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#  include <immintrin.h>
#  if defined(__AVX2__)
#    define SYSNET_HAVE_AVX2 1
#  endif
#  if defined(__SSE4_1__) || defined(__SSSE3__)
#    define SYSNET_HAVE_SSSE3 1
#  endif
#  if defined(__SSE2__) || defined(_M_X64) || \
      (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#    define SYSNET_HAVE_SSE2 1
#  endif
#endif

static inline void sysnet_zero128(void* dst)
{
    uint8_t* p = (uint8_t*)dst;
#if defined(SYSNET_HAVE_AVX2)
    const __m256i z = _mm256_setzero_si256();
    _mm256_storeu_si256((__m256i*)(void*)(p +  0), z);
    _mm256_storeu_si256((__m256i*)(void*)(p + 32), z);
    _mm256_storeu_si256((__m256i*)(void*)(p + 64), z);
    _mm256_storeu_si256((__m256i*)(void*)(p + 96), z);
#elif defined(SYSNET_HAVE_SSE2)
    const __m128i z = _mm_setzero_si128();
    _mm_storeu_si128((__m128i*)(void*)(p +   0), z);
    _mm_storeu_si128((__m128i*)(void*)(p +  16), z);
    _mm_storeu_si128((__m128i*)(void*)(p +  32), z);
    _mm_storeu_si128((__m128i*)(void*)(p +  48), z);
    _mm_storeu_si128((__m128i*)(void*)(p +  64), z);
    _mm_storeu_si128((__m128i*)(void*)(p +  80), z);
    _mm_storeu_si128((__m128i*)(void*)(p +  96), z);
    _mm_storeu_si128((__m128i*)(void*)(p + 112), z);
#elif defined(SYSNET_HAVE_NEON)
    const uint8x16_t z = vdupq_n_u8(0);
    vst1q_u8(p +   0, z);
    vst1q_u8(p +  16, z);
    vst1q_u8(p +  32, z);
    vst1q_u8(p +  48, z);
    vst1q_u8(p +  64, z);
    vst1q_u8(p +  80, z);
    vst1q_u8(p +  96, z);
    vst1q_u8(p + 112, z);
#else
    memset(p, 0, 128);
#endif
}

static inline void sysnet_store_be_words(uint8_t* dst, const uint32_t* src,
                                         uint32_t nwords)
{
    uint32_t w = 0;
#if defined(SYSNET_HAVE_AVX2)
    {
        const __m256i sh = _mm256_setr_epi8(
            3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
            3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
        for (; w + 8u <= nwords; w += 8u) {
            __m256i v = _mm256_loadu_si256(
                (const __m256i*)(const void*)(src + w));
            _mm256_storeu_si256((__m256i*)(void*)(dst + (size_t)w * 4u),
                                _mm256_shuffle_epi8(v, sh));
        }
    }
#endif
#if defined(SYSNET_HAVE_SSSE3)
    {
        const __m128i sh = _mm_setr_epi8(
            3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
        for (; w + 4u <= nwords; w += 4u) {
            __m128i v = _mm_loadu_si128(
                (const __m128i*)(const void*)(src + w));
            _mm_storeu_si128((__m128i*)(void*)(dst + (size_t)w * 4u),
                             _mm_shuffle_epi8(v, sh));
        }
    }
#elif defined(SYSNET_HAVE_SSE2)
    {
        for (; w + 4u <= nwords; w += 4u) {
            __m128i v = _mm_loadu_si128(
                (const __m128i*)(const void*)(src + w));
            v = _mm_or_si128(_mm_slli_epi16(v, 8), _mm_srli_epi16(v, 8));
            v = _mm_shufflelo_epi16(v, _MM_SHUFFLE(2, 3, 0, 1));
            v = _mm_shufflehi_epi16(v, _MM_SHUFFLE(2, 3, 0, 1));
            _mm_storeu_si128((__m128i*)(void*)(dst + (size_t)w * 4u), v);
        }
    }
#elif defined(SYSNET_HAVE_NEON)
    {
        for (; w + 4u <= nwords; w += 4u) {
            uint8x16_t v = vld1q_u8((const uint8_t*)(const void*)(src + w));
            vst1q_u8(dst + (size_t)w * 4u, vrev32q_u8(v));
        }
    }
#endif
    for (; w < nwords; w++) {
        uint32_t be = ps3_bswap32(src[w]);
        memcpy(dst + (size_t)w * 4u, &be, sizeof(be));
    }
}

extern void ps3_hle_register_ctx(uint32_t nid, const char* name, void (*fn)(ppu_context*));

#define EA(p) ((uint32_t)(uintptr_t)(p))

/* PS3-only socket types and options */
#define SYS_NET_SOCK_DGRAM_P2P   6
#define SYS_NET_SOCK_STREAM_P2P  10
#define SYS_NET_SO_USECRYPTO     0x1101
#define SYS_NET_SO_USESIGNATURE  0x1102
#define SYS_NET_SO_TYPE          0x1008
#define SYS_NET_SO_REUSEPORT     0x0200
#define SYS_NET_TCP_NODELAY      1
#define SYS_NET_HOST_NOT_FOUND   1

/* ---------------------------------------------------------------------------
 * State
 * -----------------------------------------------------------------------*/

typedef struct {
    host_socket_t host_fd;
    int           in_use;
    int           nonblocking;
} net_socket_slot;

#if defined(_MSC_VER)
    #include <intrin.h>
    static inline uint32_t net_ctz32(uint32_t x)
    {
        unsigned long idx = 0;
        _BitScanForward(&idx, x);
        return (uint32_t)idx;
    }
#else
    static inline uint32_t net_ctz32(uint32_t x)
    {
        return (uint32_t)__builtin_ctz(x);
    }
#endif

#if defined(__GNUC__) || defined(__clang__)
#  define SYSNET_LOAD_RLX32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#  define SYSNET_STORE_RLX32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#else
#  define SYSNET_LOAD_RLX32(p)    (*(const volatile int*)(p))
#  define SYSNET_STORE_RLX32(p,v) (*(volatile int*)(p) = (int)(v))
#endif

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables per-call logs. */
static int s_sysnet_trace = -1;
static PPU_MEM_NOINLINE int sysnet_trace_init_slow(void)
{
    const char* e = getenv("PS3_VERBOSE");
    int v = (e && e[0] && e[0] != '0') ? 1 : 0;
    SYSNET_STORE_RLX32(&s_sysnet_trace, v);
    return v;
}
static inline int sysnet_trace_on(void)
{
    int v = SYSNET_LOAD_RLX32(&s_sysnet_trace);
    if (PPU_MEM_UNLIKELY(v < 0)) return sysnet_trace_init_slow();
    return v;
}

static net_socket_slot s_sockets[SYS_NET_MAX_SOCKETS];
static int s_net_initialized = 0;
static int s_alloc_hint = 1;

/* Guest scratch, allocated on first use through the allocator the runtime
 * handed ps3_net_host_register. */
static unsigned int (*s_alloc)(unsigned int, unsigned int) = NULL;
static uint32_t s_errno_ea = 0, s_h_errno_ea = 0, s_hostent_ea = 0, s_ntoa_ea = 0;
static int32_t  s_errno = 0;   /* ponytail: one errno for every thread, per-thread cells if a title races on it */

/* hostent scratch layout: struct at +0, h_aliases[] at +32, h_addr_list[] at
 * +40, the address at +48, the name at +64. */
#define HOSTENT_SCRATCH 320u

static uint32_t scratch(uint32_t* ea, uint32_t size)
{
    if (!*ea && s_alloc) *ea = s_alloc(size, 16);
    return *ea;
}

static PPU_MEM_NOINLINE int32_t fail(int32_t err)
{
    s_errno = err;
    if (s_errno_ea) vm_write32(s_errno_ea, (uint32_t)err);
    return -1;
}

static PPU_MEM_NOINLINE int32_t host_fail(void)
{
#ifdef _WIN32
    int e = WSAGetLastError();
    /* WSAE* is the BSD value + 10000; a nonblocking connect says WOULDBLOCK
     * where BSD says INPROGRESS, and the caller fixes that one up. */
    if (e >= 10000 && e < 10100) return fail(e - 10000);
    return fail(SYS_NET_EINVAL);
#else
    switch (errno) {
        case EBADF:         return fail(SYS_NET_EBADF);
        case ENOMEM:        return fail(SYS_NET_ENOMEM);
        case EINVAL:        return fail(SYS_NET_EINVAL);
        case EAGAIN:        return fail(SYS_NET_EWOULDBLOCK);
        case EINPROGRESS:   return fail(SYS_NET_EINPROGRESS);
        case EALREADY:      return fail(SYS_NET_EALREADY);
        case ENOTSOCK:      return fail(SYS_NET_ENOTSOCK);
        case EMSGSIZE:      return fail(SYS_NET_EMSGSIZE);
        case EADDRINUSE:    return fail(SYS_NET_EADDRINUSE);
        case EADDRNOTAVAIL: return fail(SYS_NET_EADDRNOTAVAIL);
        case ENETUNREACH:   return fail(SYS_NET_ENETUNREACH);
        case ECONNABORTED:  return fail(SYS_NET_ECONNABORTED);
        case ECONNRESET:    return fail(SYS_NET_ECONNRESET);
        case EISCONN:       return fail(SYS_NET_EISCONN);
        case ENOTCONN:      return fail(SYS_NET_ENOTCONN);
        case ETIMEDOUT:     return fail(SYS_NET_ETIMEDOUT);
        case ECONNREFUSED:  return fail(SYS_NET_ECONNREFUSED);
        case EHOSTUNREACH:  return fail(SYS_NET_EHOSTUNREACH);
        default:            return fail(SYS_NET_EINVAL);
    }
#endif
}

static PPU_MEM_NOINLINE void net_startup_slow(void)
{
#ifdef _WIN32
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
    for (int i = 0; i < SYS_NET_MAX_SOCKETS; i++) {
        s_sockets[i].host_fd = HOST_INVALID_SOCKET;
        s_sockets[i].in_use = 0;
    }
    s_alloc_hint = 1;
    SYSNET_STORE_RLX32(&s_net_initialized, 1);
}

static inline void net_startup(void)
{
    if (PPU_MEM_UNLIKELY(!SYSNET_LOAD_RLX32(&s_net_initialized)))
        net_startup_slow();
}

/* fd 0 is never handed out: titles use 0 as "no socket" in their own tables. */
static int alloc_slot(host_socket_t fd)
{
    int start = s_alloc_hint;
    if ((uint32_t)start - 1u >= (uint32_t)(SYS_NET_MAX_SOCKETS - 1)) start = 1;
    for (int k = 0; k < SYS_NET_MAX_SOCKETS - 1; k++) {
        int i = start + k;
        if (i >= SYS_NET_MAX_SOCKETS) i -= (SYS_NET_MAX_SOCKETS - 1);
        if (!s_sockets[i].in_use) {
            s_sockets[i].host_fd = fd;
            s_sockets[i].in_use = 1;
            s_sockets[i].nonblocking = 0;
            s_alloc_hint = (i + 1 < SYS_NET_MAX_SOCKETS) ? (i + 1) : 1;
            return i;
        }
    }
    return -1;
}

static inline int valid_socket(int32_t s)
{
    return (uint32_t)s - 1u < (uint32_t)(SYS_NET_MAX_SOCKETS - 1) &&
           s_sockets[s].in_use;
}

static int read_sockaddr(uint32_t ea, struct sockaddr_in* out)
{
    const uint8_t* p = GUEST_PTR(ea, const uint8_t*);
    if (!p) return -1;
    memset(out, 0, sizeof(*out));
    out->sin_family = AF_INET;
    memcpy(&out->sin_port, p + 2, 2);   /* network order in both */
    memcpy(&out->sin_addr, p + 4, 4);
    return 0;
}

static void write_sockaddr(uint32_t ea, uint32_t len_ea, const struct sockaddr_in* in)
{
    if (ea) {
        uint8_t* p = vm_ptr8(ea);
        p[0] = 16;
        p[1] = SYS_NET_AF_INET;
        memcpy(p + 2, &in->sin_port, 2);
        memcpy(p + 4, &in->sin_addr, 4);
        memset(p + 8, 0, 8);
    }
    if (len_ea) vm_write32(len_ea, 16);
}

/* Two-digit lookup keeps the four inlined IPv4 octet formatters tiny and
 * division-free for 0..99 (and q=1..2 for the 100..255 lead digit). */
static const char k_dec_pairs[] =
    "00010203040506070809"
    "10111213141516171819"
    "20212223242526272829"
    "30313233343536373839"
    "40414243444546474849"
    "50515253545556575859"
    "60616263646566676869"
    "70717273747576777879"
    "80818283848586878889"
    "90919293949596979899";

static inline char* fmt_u8_dec(char* dst, uint32_t v)
{
    if (v >= 100u) {
        uint32_t q = v / 100u;
        v -= q * 100u;
        *dst++ = (char)('0' + q);
        memcpy(dst, &k_dec_pairs[v * 2u], 2);
        dst += 2;
    } else if (v >= 10u) {
        memcpy(dst, &k_dec_pairs[v * 2u], 2);
        dst += 2;
    } else {
        *dst++ = (char)('0' + v);
    }
    return dst;
}

static void fmt_ipv4_octets(char* buf, uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3)
{
    char* p = fmt_u8_dec(buf, b0); *p++ = '.';
    p = fmt_u8_dec(p, b1); *p++ = '.';
    p = fmt_u8_dec(p, b2); *p++ = '.';
    p = fmt_u8_dec(p, b3); *p = '\0';
}

static const char* ip_str(const struct in_addr* a, char* buf)
{
    const uint8_t* b = (const uint8_t*)a;
    fmt_ipv4_octets(buf, b[0], b[1], b[2], b[3]);
    return buf;
}

/* Cold trace helpers keep formatting/code size out of the hot frames. */
#define SYSNET_TRACE_PENDING() (SYSNET_LOAD_RLX32(&s_sysnet_trace) != 0)

static PPU_MEM_NOINLINE int32_t sysnet_trace_socket(int32_t domain, int32_t type,
                                                    int32_t protocol, int slot)
{
    if (sysnet_trace_on())
        printf("[sys_net] socket(%d, %d, %d) -> %d\n", domain, type, protocol, slot);
    return slot;
}
static PPU_MEM_NOINLINE int32_t sysnet_trace_bind(int32_t s, uint16_t port)
{
    if (sysnet_trace_on())
        printf("[sys_net] bind(%d, port %u)\n", s, port);
    return 0;
}
static PPU_MEM_NOINLINE void sysnet_trace_connect(int32_t s,
                                                  const struct in_addr* addr,
                                                  uint16_t port)
{
    char ip[16];
    printf("[sys_net] connect(%d, %s:%u)\n", s, ip_str(addr, ip), port);
}
static PPU_MEM_NOINLINE void sysnet_trace_setsockopt_sol(int32_t s, int32_t optname)
{
    printf("[sys_net] setsockopt(%d, SOL_SOCKET, 0x%X) ignored\n",
           s, (unsigned)optname);
}
static PPU_MEM_NOINLINE void sysnet_trace_setsockopt_level(int32_t s, int32_t level,
                                                           int32_t optname)
{
    printf("[sys_net] setsockopt(%d, level %d, 0x%X) ignored\n",
           s, level, (unsigned)optname);
}
static PPU_MEM_NOINLINE void sysnet_trace_gethostbyname_failed(const char* host)
{
    printf("[sys_net] gethostbyname('%s') failed\n", host);
}
static PPU_MEM_NOINLINE void sysnet_trace_gethostbyname_ok(const char* host,
                                                           const struct in_addr* addr)
{
    char ip[16];
    printf("[sys_net] gethostbyname('%s') -> %s\n", host, ip_str(addr, ip));
}
static PPU_MEM_NOINLINE void sysnet_trace_registered(unsigned count)
{
    printf("[sys_net] PS3_NET_ONLINE: host sockets registered (%u exports)\n",
           count);
}

/* Strict canonical dotted-quad parser matching POSIX/Winsock inet_pton(AF_INET). */
static int parse_ipv4_strict(const char* s, uint32_t* out_host_be)
{
    if (!s) return 0;
    uint32_t acc = 0;
    const unsigned char* p = (const unsigned char*)s;
    for (int i = 0; i < 4; i++) {
        unsigned int c = *p++;
        if (c < '0' || c > '9') return 0;
        uint32_t v = c - '0';
        if (v != 0) {
            c = *p;
            if (c >= '0' && c <= '9') {
                v = v * 10u + (c - '0');
                p++;
                c = *p;
                if (c >= '0' && c <= '9') {
                    v = v * 10u + (c - '0');
                    p++;
                    if (v > 255u) return 0;
                }
            }
        }
        acc = (acc << 8) | v;
        if (i < 3) {
            if (*p++ != '.') return 0;
        }
    }
    if (*p != '\0') return 0;
    *out_host_be = acc;
    return 1;
}

static void sleep_ms(int ms)
{
    if (ms <= 0) return;
#ifdef _WIN32
    Sleep((DWORD)ms);
#else
    struct timespec ts = { ms / 1000, (long)(ms % 1000) * 1000000L };
    nanosleep(&ts, NULL);
#endif
}

/* MSG_DONTWAIT on a blocking socket. Winsock has no such flag, so both
 * platforms ask poll whether the call would block instead of passing it on.
 * The poll probe stays out of line so the common send/recv frame carries no
 * stack pollfd; only the rare blocking+DONTWAIT case calls it. */
static PPU_MEM_NOINLINE int would_block_poll(const net_socket_slot* slot, short ev)
{
    host_pollfd p;
    p.fd = slot->host_fd;
    p.events = ev;
    p.revents = 0;
    return host_poll(&p, 1, 0) == 0;
}

static int set_nonblocking(host_socket_t fd, int on)
{
#ifdef _WIN32
    u_long mode = on ? 1 : 0;
    return ioctlsocket(fd, FIONBIO, &mode);
#else
    int fl = fcntl(fd, F_GETFL, 0);
    return fcntl(fd, F_SETFL, on ? (fl | O_NONBLOCK) : (fl & ~O_NONBLOCK));
#endif
}

/* ---------------------------------------------------------------------------
 * Init / shutdown
 * -----------------------------------------------------------------------*/

int32_t sys_net_initialize_network_ex(void* param)
{
    (void)param;
    net_startup();
    return CELL_OK;
}

int32_t sys_net_finalize_network(void)
{
    for (int i = 1; i < SYS_NET_MAX_SOCKETS; i++)
        if (s_sockets[i].in_use) {
            host_closesocket(s_sockets[i].host_fd);
            s_sockets[i].in_use = 0;
        }
    s_alloc_hint = 1;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Sockets
 * -----------------------------------------------------------------------*/

int32_t sys_net_bnet_socket(int32_t domain, int32_t type, int32_t protocol)
{
    net_startup();
    if (domain != SYS_NET_AF_INET) return fail(SYS_NET_EINVAL);

    int host_type;
    switch (type) {
        case SYS_NET_SOCK_STREAM:
        case SYS_NET_SOCK_STREAM_P2P: host_type = SOCK_STREAM; break;
        case SYS_NET_SOCK_DGRAM:
        /* ponytail: P2P sockets are plain UDP/TCP here -- no vport multiplexing
         * over one port. Enough while both ends are this runtime; the signaling
         * layer is where real vports would go. */
        case SYS_NET_SOCK_DGRAM_P2P:  host_type = SOCK_DGRAM;  break;
        default: return fail(SYS_NET_EINVAL);
    }

    host_socket_t fd = socket(AF_INET, host_type, (type >= SYS_NET_SOCK_DGRAM_P2P) ? 0 : protocol);
    if (fd == HOST_INVALID_SOCKET) return host_fail();

    int slot = alloc_slot(fd);
    if (slot < 0) {
        host_closesocket(fd);
        return fail(SYS_NET_ENOMEM);
    }
    if (PPU_MEM_UNLIKELY(SYSNET_TRACE_PENDING()))
        return sysnet_trace_socket(domain, type, protocol, slot);
    return slot;
}

int32_t sys_net_bnet_close(int32_t s)
{
    if (PPU_MEM_UNLIKELY(!valid_socket(s))) return fail(SYS_NET_EBADF);
    host_closesocket(s_sockets[s].host_fd);
    s_sockets[s].in_use = 0;
    if (s < s_alloc_hint) s_alloc_hint = s;
    return 0;
}

int32_t sys_net_bnet_bind(int32_t s, const sys_net_sockaddr* addr, uint32_t addrlen)
{
    (void)addrlen;
    struct sockaddr_in a;
    if (PPU_MEM_UNLIKELY(!valid_socket(s))) return fail(SYS_NET_EBADF);
    if (read_sockaddr(EA(addr), &a)) return fail(SYS_NET_EINVAL);
    if (bind(s_sockets[s].host_fd, (struct sockaddr*)&a, sizeof(a)) == HOST_SOCKET_ERROR)
        return host_fail();
    if (PPU_MEM_UNLIKELY(SYSNET_TRACE_PENDING()))
        return sysnet_trace_bind(s, (uint16_t)ntohs(a.sin_port));
    return 0;
}

int32_t sys_net_bnet_listen(int32_t s, int32_t backlog)
{
    if (PPU_MEM_UNLIKELY(!valid_socket(s))) return fail(SYS_NET_EBADF);
    if (listen(s_sockets[s].host_fd, backlog) == HOST_SOCKET_ERROR) return host_fail();
    return 0;
}

int32_t sys_net_bnet_accept(int32_t s, sys_net_sockaddr* addr, uint32_t* addrlen)
{
    struct sockaddr_in a;
    socklen_t len = sizeof(a);
    if (PPU_MEM_UNLIKELY(!valid_socket(s))) return fail(SYS_NET_EBADF);

    host_socket_t fd = accept(s_sockets[s].host_fd, (struct sockaddr*)&a, &len);
    if (fd == HOST_INVALID_SOCKET) return host_fail();

    int slot = alloc_slot(fd);
    if (slot < 0) {
        host_closesocket(fd);
        return fail(SYS_NET_ENOMEM);
    }
    write_sockaddr(EA(addr), EA(addrlen), &a);
    return slot;
}

int32_t sys_net_bnet_connect(int32_t s, const sys_net_sockaddr* addr, uint32_t addrlen)
{
    (void)addrlen;
    struct sockaddr_in a;
    if (PPU_MEM_UNLIKELY(!valid_socket(s))) return fail(SYS_NET_EBADF);
    if (read_sockaddr(EA(addr), &a)) return fail(SYS_NET_EINVAL);

    if (PPU_MEM_UNLIKELY(sysnet_trace_on()))
        sysnet_trace_connect(s, &a.sin_addr, (uint16_t)ntohs(a.sin_port));
    if (connect(s_sockets[s].host_fd, (struct sockaddr*)&a, sizeof(a)) == HOST_SOCKET_ERROR) {
#ifdef _WIN32
        if (WSAGetLastError() == WSAEWOULDBLOCK) return fail(SYS_NET_EINPROGRESS);
#endif
        return host_fail();
    }
    return 0;
}

int32_t sys_net_bnet_shutdown(int32_t s, int32_t how)
{
    if (PPU_MEM_UNLIKELY(!valid_socket(s))) return fail(SYS_NET_EBADF);
    if (shutdown(s_sockets[s].host_fd, how) == HOST_SOCKET_ERROR) return host_fail();
    return 0;
}

/* ---------------------------------------------------------------------------
 * Data transfer
 * -----------------------------------------------------------------------*/

static int host_recv_flags(int32_t flags)
{
    int f = 0;
    if (flags & SYS_NET_MSG_PEEK)    f |= MSG_PEEK;
    if (flags & SYS_NET_MSG_WAITALL) f |= MSG_WAITALL;
    return f;
}

/* The rare blocking-socket + MSG_DONTWAIT path does the whole poll probe and
 * transfer out of line so normal send/recv frames carry no saved arguments. */
static PPU_MEM_NOINLINE int32_t send_dontwait_slow(const net_socket_slot* slot,
                                                   const void* buf, uint32_t len)
{
    if (would_block_poll(slot, POLLOUT)) return fail(SYS_NET_EWOULDBLOCK);
    int n = send(slot->host_fd, GUEST_PTR(EA(buf), const char*), (int)len, 0);
    if (n == HOST_SOCKET_ERROR) return host_fail();
    return n;
}

int32_t sys_net_bnet_send(int32_t s, const void* buf, uint32_t len, int32_t flags)
{
    if (PPU_MEM_UNLIKELY(!valid_socket(s))) return fail(SYS_NET_EBADF);
    const net_socket_slot* slot = &s_sockets[s];
    if (PPU_MEM_UNLIKELY((flags & SYS_NET_MSG_DONTWAIT) && !slot->nonblocking))
        return send_dontwait_slow(slot, buf, len);
    int n = send(slot->host_fd, GUEST_PTR(EA(buf), const char*), (int)len, 0);
    if (n == HOST_SOCKET_ERROR) return host_fail();
    return n;
}

static PPU_MEM_NOINLINE int32_t sendto_dontwait_slow(const net_socket_slot* slot,
                                                     const void* buf, uint32_t len,
                                                     const struct sockaddr_in* a)
{
    if (would_block_poll(slot, POLLOUT)) return fail(SYS_NET_EWOULDBLOCK);
    int n = sendto(slot->host_fd, GUEST_PTR(EA(buf), const char*), (int)len, 0,
                   (const struct sockaddr*)a, sizeof(*a));
    if (n == HOST_SOCKET_ERROR) return host_fail();
    return n;
}

int32_t sys_net_bnet_sendto(int32_t s, const void* buf, uint32_t len, int32_t flags,
                            const sys_net_sockaddr* to, uint32_t tolen)
{
    (void)tolen;
    struct sockaddr_in a;
    if (PPU_MEM_UNLIKELY(!valid_socket(s))) return fail(SYS_NET_EBADF);
    if (!to) return sys_net_bnet_send(s, buf, len, flags);   /* connected socket */
    if (read_sockaddr(EA(to), &a)) return fail(SYS_NET_EINVAL);
    const net_socket_slot* slot = &s_sockets[s];
    if (PPU_MEM_UNLIKELY((flags & SYS_NET_MSG_DONTWAIT) && !slot->nonblocking))
        return sendto_dontwait_slow(slot, buf, len, &a);
    int n = sendto(slot->host_fd, GUEST_PTR(EA(buf), const char*), (int)len, 0,
                   (struct sockaddr*)&a, sizeof(a));
    if (n == HOST_SOCKET_ERROR) return host_fail();
    return n;
}

static PPU_MEM_NOINLINE int32_t recv_dontwait_slow(const net_socket_slot* slot,
                                                   void* buf, uint32_t len,
                                                   int32_t flags)
{
    if (would_block_poll(slot, POLLIN)) return fail(SYS_NET_EWOULDBLOCK);
    int n = recv(slot->host_fd, GUEST_PTR(EA(buf), char*), (int)len,
                 host_recv_flags(flags));
    if (n == HOST_SOCKET_ERROR) return host_fail();
    return n;
}

int32_t sys_net_bnet_recv(int32_t s, void* buf, uint32_t len, int32_t flags)
{
    if (PPU_MEM_UNLIKELY(!valid_socket(s))) return fail(SYS_NET_EBADF);
    const net_socket_slot* slot = &s_sockets[s];
    if (PPU_MEM_UNLIKELY((flags & SYS_NET_MSG_DONTWAIT) && !slot->nonblocking))
        return recv_dontwait_slow(slot, buf, len, flags);
    int n = recv(slot->host_fd, GUEST_PTR(EA(buf), char*), (int)len, host_recv_flags(flags));
    if (n == HOST_SOCKET_ERROR) return host_fail();
    return n;
}

static PPU_MEM_NOINLINE int32_t recvfrom_dontwait_slow(
    const net_socket_slot* slot, void* buf, uint32_t len, int32_t flags,
    sys_net_sockaddr* from, uint32_t* fromlen)
{
    struct sockaddr_in a;
    socklen_t alen = sizeof(a);
    if (would_block_poll(slot, POLLIN)) return fail(SYS_NET_EWOULDBLOCK);
    memset(&a, 0, sizeof(a));
    int n = recvfrom(slot->host_fd, GUEST_PTR(EA(buf), char*), (int)len,
                     host_recv_flags(flags), (struct sockaddr*)&a, &alen);
    if (n == HOST_SOCKET_ERROR) return host_fail();
    write_sockaddr(EA(from), EA(fromlen), &a);
    return n;
}

int32_t sys_net_bnet_recvfrom(int32_t s, void* buf, uint32_t len, int32_t flags,
                              sys_net_sockaddr* from, uint32_t* fromlen)
{
    struct sockaddr_in a;
    socklen_t alen = sizeof(a);
    if (PPU_MEM_UNLIKELY(!valid_socket(s))) return fail(SYS_NET_EBADF);
    const net_socket_slot* slot = &s_sockets[s];
    if (PPU_MEM_UNLIKELY((flags & SYS_NET_MSG_DONTWAIT) && !slot->nonblocking))
        return recvfrom_dontwait_slow(slot, buf, len, flags, from, fromlen);

    memset(&a, 0, sizeof(a));
    int n = recvfrom(slot->host_fd, GUEST_PTR(EA(buf), char*), (int)len,
                     host_recv_flags(flags), (struct sockaddr*)&a, &alen);
    if (n == HOST_SOCKET_ERROR) return host_fail();
    write_sockaddr(EA(from), EA(fromlen), &a);
    return n;
}

/* ---------------------------------------------------------------------------
 * Socket options
 * -----------------------------------------------------------------------*/

/* Timeouts arrive as a PS3 timeval {s64 sec, s64 usec}. */
static int set_timeout(host_socket_t fd, int name, uint32_t val_ea, uint32_t len)
{
    uint64_t us = (len >= 16) ? vm_read64(val_ea) * 1000000ull + vm_read64(val_ea + 8)
                              : (uint64_t)vm_read32(val_ea) * 1000ull;
#ifdef _WIN32
    DWORD ms = (DWORD)(us / 1000);
    return setsockopt(fd, SOL_SOCKET, name, (const char*)&ms, sizeof(ms));
#else
    struct timeval tv = { (time_t)(us / 1000000), (suseconds_t)(us % 1000000) };
    return setsockopt(fd, SOL_SOCKET, name, &tv, sizeof(tv));
#endif
}

int32_t sys_net_bnet_setsockopt(int32_t s, int32_t level, int32_t optname,
                                const void* optval, uint32_t optlen)
{
    uint32_t v_ea = EA(optval);
    if (PPU_MEM_UNLIKELY(!valid_socket(s))) return fail(SYS_NET_EBADF);
    host_socket_t fd = s_sockets[s].host_fd;
    int val = (v_ea && optlen >= 4) ? (int)vm_read32(v_ea) : 0;
    int ret = 0;

    if (level == SYS_NET_SOL_SOCKET) {
        switch (optname) {
            case SYS_NET_SO_NBIO:
                s_sockets[s].nonblocking = val != 0;
                ret = set_nonblocking(fd, val);
                break;
            case SYS_NET_SO_REUSEADDR:
            case SYS_NET_SO_REUSEPORT:
                ret = setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, (const char*)&val, sizeof(val)); break;
            case SYS_NET_SO_KEEPALIVE:
                ret = setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, (const char*)&val, sizeof(val)); break;
            case SYS_NET_SO_BROADCAST:
                ret = setsockopt(fd, SOL_SOCKET, SO_BROADCAST, (const char*)&val, sizeof(val)); break;
            case SYS_NET_SO_SNDBUF:
                ret = setsockopt(fd, SOL_SOCKET, SO_SNDBUF, (const char*)&val, sizeof(val)); break;
            case SYS_NET_SO_RCVBUF:
                ret = setsockopt(fd, SOL_SOCKET, SO_RCVBUF, (const char*)&val, sizeof(val)); break;
            case SYS_NET_SO_SNDTIMEO: ret = set_timeout(fd, SO_SNDTIMEO, v_ea, optlen); break;
            case SYS_NET_SO_RCVTIMEO: ret = set_timeout(fd, SO_RCVTIMEO, v_ea, optlen); break;
            case SYS_NET_SO_LINGER: {
                struct linger l;
                l.l_onoff  = (unsigned short)vm_read32(v_ea);
                l.l_linger = (unsigned short)vm_read32(v_ea + 4);
                ret = setsockopt(fd, SOL_SOCKET, SO_LINGER, (const char*)&l, sizeof(l));
                break;
            }
            /* NP signaling's packet crypto/signature: meaningless off-console. */
            case SYS_NET_SO_USECRYPTO:
            case SYS_NET_SO_USESIGNATURE:
                break;
            default:
                if (PPU_MEM_UNLIKELY(sysnet_trace_on()))
                    sysnet_trace_setsockopt_sol(s, optname);
                break;
        }
    } else if (level == SYS_NET_IPPROTO_TCP && optname == SYS_NET_TCP_NODELAY) {
        ret = setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (const char*)&val, sizeof(val));
    } else {
        /* ponytail: IP-level options (TTL, TOS, multicast) are accepted and
         * dropped; map them when a title's traffic depends on one. */
        if (PPU_MEM_UNLIKELY(sysnet_trace_on()))
            sysnet_trace_setsockopt_level(s, level, optname);
    }
    return ret == HOST_SOCKET_ERROR ? host_fail() : 0;
}

int32_t sys_net_bnet_getsockopt(int32_t s, int32_t level, int32_t optname,
                                void* optval, uint32_t* optlen)
{
    uint32_t v_ea = EA(optval), len_ea = EA(optlen);
    if (PPU_MEM_UNLIKELY(!valid_socket(s))) return fail(SYS_NET_EBADF);
    host_socket_t fd = s_sockets[s].host_fd;
    int val = 0;
    socklen_t hl = sizeof(val);

    if (level == SYS_NET_SOL_SOCKET) {
        switch (optname) {
            case SYS_NET_SO_NBIO: val = s_sockets[s].nonblocking; break;
            case SYS_NET_SO_ERROR:
                if (getsockopt(fd, SOL_SOCKET, SO_ERROR, (char*)&val, &hl) == HOST_SOCKET_ERROR)
                    return host_fail();
#ifdef _WIN32
                if (val >= 10000 && val < 10100) val -= 10000;
#else
                if (val == ECONNREFUSED) val = SYS_NET_ECONNREFUSED;
                else if (val == ETIMEDOUT) val = SYS_NET_ETIMEDOUT;
                else if (val == ECONNRESET) val = SYS_NET_ECONNRESET;
                else if (val == EHOSTUNREACH) val = SYS_NET_EHOSTUNREACH;
#endif
                break;
            case SYS_NET_SO_TYPE:
                if (getsockopt(fd, SOL_SOCKET, SO_TYPE, (char*)&val, &hl) == HOST_SOCKET_ERROR)
                    return host_fail();
                val = (val == SOCK_STREAM) ? SYS_NET_SOCK_STREAM : SYS_NET_SOCK_DGRAM;
                break;
            case SYS_NET_SO_SNDBUF:
            case SYS_NET_SO_RCVBUF:
                if (getsockopt(fd, SOL_SOCKET, optname == SYS_NET_SO_SNDBUF ? SO_SNDBUF : SO_RCVBUF,
                               (char*)&val, &hl) == HOST_SOCKET_ERROR)
                    return host_fail();
                break;
            default: break;   /* everything else reads as 0 */
        }
    }
    if (v_ea) vm_write32(v_ea, (uint32_t)val);
    if (len_ea) vm_write32(len_ea, 4);
    return 0;
}

int32_t sys_net_bnet_getsockname(int32_t s, sys_net_sockaddr* addr, uint32_t* addrlen)
{
    struct sockaddr_in a;
    socklen_t len = sizeof(a);
    if (PPU_MEM_UNLIKELY(!valid_socket(s))) return fail(SYS_NET_EBADF);
    if (getsockname(s_sockets[s].host_fd, (struct sockaddr*)&a, &len) == HOST_SOCKET_ERROR)
        return host_fail();
    write_sockaddr(EA(addr), EA(addrlen), &a);
    return 0;
}

int32_t sys_net_bnet_getpeername(int32_t s, sys_net_sockaddr* addr, uint32_t* addrlen)
{
    struct sockaddr_in a;
    socklen_t len = sizeof(a);
    if (PPU_MEM_UNLIKELY(!valid_socket(s))) return fail(SYS_NET_EBADF);
    if (getpeername(s_sockets[s].host_fd, (struct sockaddr*)&a, &len) == HOST_SOCKET_ERROR)
        return host_fail();
    write_sockaddr(EA(addr), EA(addrlen), &a);
    return 0;
}

/* ---------------------------------------------------------------------------
 * poll / select
 *
 * Both go through one host poll. Guest pollfd is {s32 fd, s16 events,
 * s16 revents}; guest fd_set is 1024 bits in big-endian u32 words, fd n at
 * bit (n % 32) of word (n / 32) -- the BSD fd_mask layout.
 * -----------------------------------------------------------------------*/

#define NET_POLL_MAX 64

/* Host/guest poll event mappings. Invalid fds come back POLLNVAL without
 * reaching the host (WSAPoll rejects the whole call over one bad handle). */
static inline short net_poll_host_events(short ev)
{
    return (short)(((ev & SYS_NET_POLLIN) ? POLLIN : 0) |
                   ((ev & SYS_NET_POLLOUT) ? POLLOUT : 0));
}

static inline short net_poll_guest_revents(short h)
{
    return (short)(((h & POLLIN) ? SYS_NET_POLLIN : 0) |
                   ((h & POLLOUT) ? SYS_NET_POLLOUT : 0) |
                   ((h & POLLERR) ? SYS_NET_POLLERR : 0) |
                   ((h & POLLHUP) ? SYS_NET_POLLHUP : 0) |
                   ((h & POLLNVAL) ? SYS_NET_POLLNVAL : 0));
}

static PPU_MEM_NOINLINE int32_t poll_write_revents_slow(
    uint32_t base, const host_pollfd* hp, const int8_t* hidx,
    uint32_t nfds, int32_t ready)
{
    for (uint32_t i = 0; i < nfds; i++) {
        int k = hidx[i];
        short rv;
        if (k < 0) {
            rv = SYS_NET_POLLNVAL;
        } else {
            rv = net_poll_guest_revents(hp[k].revents);
            ready += (rv != 0);
        }
        vm_write16(base + i * 8u + 6u, (uint16_t)rv);
    }
    return ready;
}

int32_t sys_net_bnet_poll(sys_net_pollfd* fds, uint32_t nfds, int32_t timeout_ms)
{
    host_pollfd hp[NET_POLL_MAX];
    int8_t hidx[NET_POLL_MAX];   /* guest index -> host pollfd index, or -1 */
    uint32_t base = EA(fds);
    if (PPU_MEM_UNLIKELY(nfds > NET_POLL_MAX)) return fail(SYS_NET_EINVAL);
    if (PPU_MEM_UNLIKELY(!base && nfds)) return fail(SYS_NET_EINVAL);
    if (nfds == 0) {
        if (timeout_ms > 0) sleep_ms(timeout_ms);
        return 0;
    }

    const uint8_t* src = vm_ptr8(base);
    int nh = 0, nval = 0;
    for (uint32_t i = 0; i < nfds; i++) {
        uint32_t raw_fd;
        uint16_t raw_ev;
        memcpy(&raw_fd, src + i * 8u, 4);
        memcpy(&raw_ev, src + i * 8u + 4u, 2);
        int32_t gfd_i = (int32_t)ps3_bswap32(raw_fd);
        if (PPU_MEM_UNLIKELY(!valid_socket(gfd_i))) {
            hidx[i] = -1;
            nval++;
            continue;
        }
        short ev = (short)ps3_bswap16(raw_ev);
        hp[nh].fd = s_sockets[gfd_i].host_fd;
        hp[nh].events = net_poll_host_events(ev);
        hp[nh].revents = 0;
        hidx[i] = (int8_t)nh;
        nh++;
    }
    if (PPU_MEM_UNLIKELY(nval)) timeout_ms = 0;
    if (nh == 0) {
        if (timeout_ms > 0) sleep_ms(timeout_ms);
    } else {
        int r = host_poll(hp, (unsigned)nh, timeout_ms);
        if (PPU_MEM_UNLIKELY(r == HOST_SOCKET_ERROR)) return host_fail();
    }

    int ready = nval;
    if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u ||
                         vm_block_reserved(base, nfds * 8u)))
        return poll_write_revents_slow(base, hp, hidx, nfds, ready);

    uint8_t* dst = vm_ptr8(base);
    for (uint32_t i = 0; i < nfds; i++) {
        int k = hidx[i];
        short rv;
        if (k < 0) {
            rv = SYS_NET_POLLNVAL;
        } else {
            rv = net_poll_guest_revents(hp[k].revents);
            ready += (rv != 0);
        }
        uint16_t raw = ps3_bswap16((uint16_t)rv);
        memcpy(dst + i * 8u + 6u, &raw, 2);
    }
    return ready;
}

static inline int fdset_range_reserved(uint32_t ea)
{
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__)) && !defined(SPU_COHERENCY_H)
    int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (PPU_MEM_UNLIKELY(armed <= 0)) {
        if (PPU_MEM_UNLIKELY(armed < 0)) return 1;
        return 0;
    }
    if (PPU_MEM_UNLIKELY(ppu_mem_coh_bit_(ea))) return 1;
    if ((ea & 0x7Fu) != 0u &&
        PPU_MEM_UNLIKELY(ppu_mem_coh_bit_(ea + 127u))) return 1;
    return 0;
#else
    if (ppu_mem_coh_maybe_(ea)) return 1;
    if ((ea & 0x7Fu) != 0u)
        return ppu_mem_coh_maybe_(ea + 127u);
    return 0;
#endif
}

static PPU_MEM_NOINLINE void write_fdset_slow(uint32_t ea, const uint32_t* words,
                                              uint32_t nwords, int any_set)
{
    for (uint32_t w = 0; w < 32; w++) {
        uint32_t v = (w < nwords && any_set && words) ? words[w] : 0u;
        vm_write32(ea + w * 4, v);
    }
}

static void write_fdset(uint32_t ea, const uint32_t* words, uint32_t nwords,
                        int any_set)
{
    if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u ||
                         fdset_range_reserved(ea))) {
        write_fdset_slow(ea, words, nwords, any_set);
        return;
    }
    uint8_t* dst = vm_ptr8(ea);
    sysnet_zero128(dst);
    if (any_set && words) {
        uint32_t n = nwords > 32u ? 32u : nwords;
        sysnet_store_be_words(dst, words, n);
    }
}

int32_t sys_net_bnet_select(int32_t nfds, void* readfds, void* writefds,
                            void* exceptfds, void* timeout)
{
    uint32_t rd = EA(readfds), wr = EA(writefds), ex = EA(exceptfds), tv = EA(timeout);
    host_pollfd hp[NET_POLL_MAX];
    uint16_t meta[NET_POLL_MAX];   /* (guest fd << 2) | requested IN/OUT */
    int n = 0, nh = 0, nval = 0;
    if (nfds > 1024) nfds = 1024;

    uint32_t nwords = (nfds > 0) ? (((uint32_t)nfds + 31u) >> 5) : 0u;
    const uint8_t* rd_p = rd ? vm_ptr8(rd) : NULL;
    const uint8_t* wr_p = wr ? vm_ptr8(wr) : NULL;
    for (uint32_t w = 0; w < nwords; w++) {
        uint32_t rw = 0u, ww = 0u;
        if (rd_p) {
            uint32_t raw;
            memcpy(&raw, rd_p + w * 4u, 4);
            rw = ps3_bswap32(raw);
        }
        if (wr_p) {
            uint32_t raw;
            memcpy(&raw, wr_p + w * 4u, 4);
            ww = ps3_bswap32(raw);
        }
        uint32_t mask = rw | ww;
        if (w + 1 == nwords && (nfds & 31)) {
            uint32_t valid_bits = (1u << (nfds & 31)) - 1u;
            rw &= valid_bits;
            ww &= valid_bits;
            mask &= valid_bits;
        }
        while (mask) {
            uint32_t b = net_ctz32(mask);
            uint32_t bit = 1u << b;
            mask &= mask - 1u;
            if (PPU_MEM_UNLIKELY(n == NET_POLL_MAX)) return fail(SYS_NET_EINVAL);
            int32_t fd = (int32_t)(w * 32u + b);
            n++;
            if (PPU_MEM_UNLIKELY(!valid_socket(fd))) {
                nval++;
                continue;
            }
            short ev = (short)(((rw & bit) ? SYS_NET_POLLIN : 0) |
                               ((ww & bit) ? SYS_NET_POLLOUT : 0));
            hp[nh].fd = s_sockets[fd].host_fd;
            hp[nh].events = net_poll_host_events(ev);
            hp[nh].revents = 0;
            meta[nh] = (uint16_t)(((uint32_t)fd << 2) |
                                  ((ev & SYS_NET_POLLIN) ? 1u : 0u) |
                                  ((ev & SYS_NET_POLLOUT) ? 2u : 0u));
            nh++;
        }
    }

    int timeout_ms = -1;   /* NULL timeval = wait forever */
    if (tv) {
        uint64_t us = vm_read64(tv) * 1000000ull + vm_read64(tv + 8);
        timeout_ms = (int)((us + 999) / 1000);
    }
    if (n == 0) {
        if (timeout_ms > 0) sleep_ms(timeout_ms);
        /* Rewrite the sets to hold only what is ready; nothing can be. */
        if (ex) write_fdset(ex, NULL, nwords, 0);
        if (rd && rd == wr) {
            write_fdset(rd, NULL, nwords, 0);
        } else {
            if (rd) write_fdset(rd, NULL, nwords, 0);
            if (wr) write_fdset(wr, NULL, nwords, 0);
        }
        return 0;
    }
    if (PPU_MEM_UNLIKELY(nval)) timeout_ms = 0;
    if (nh == 0) {
        if (timeout_ms > 0) sleep_ms(timeout_ms);
    } else {
        int r = host_poll(hp, (unsigned)nh, timeout_ms);
        if (PPU_MEM_UNLIKELY(r == HOST_SOCKET_ERROR)) return host_fail();
    }

    uint32_t out_rd[32], out_wr[32];
    memset(out_rd, 0, nwords * sizeof(uint32_t));
    memset(out_wr, 0, nwords * sizeof(uint32_t));
    int any_rd = 0, any_wr = 0, count = 0;
    const short in_ready = SYS_NET_POLLIN | SYS_NET_POLLHUP | SYS_NET_POLLERR;
    for (int k = 0; k < nh; k++) {
        short rv = net_poll_guest_revents(hp[k].revents);
        uint16_t m = meta[k];
        uint32_t fd = m >> 2;
        uint32_t wi = fd >> 5;
        uint32_t bit = 1u << (fd & 31u);
        if ((m & 1u) && (rv & in_ready)) {
            out_rd[wi] |= bit; any_rd = 1; count++;
        }
        if ((m & 2u) && (rv & (SYS_NET_POLLOUT | SYS_NET_POLLERR))) {
            out_wr[wi] |= bit; any_wr = 1; count++;
        }
    }

    /* Rewrite the sets to hold only what is ready; the except set never is. */
    if (ex) write_fdset(ex, out_rd, nwords, 0);
    if (rd && rd == wr) {
        for (uint32_t w = 0; w < nwords; w++) out_rd[w] |= out_wr[w];
        write_fdset(rd, out_rd, nwords, any_rd | any_wr);
    } else {
        if (rd) write_fdset(rd, out_rd, nwords, any_rd);
        if (wr) write_fdset(wr, out_wr, nwords, any_wr);
    }
    return count;
}

/* ---------------------------------------------------------------------------
 * Addresses and DNS
 * -----------------------------------------------------------------------*/

int32_t sys_net_bnet_inet_aton(const char* cp, uint32_t* inp)
{
    uint32_t host_be;
    const char* s = GUEST_PTR(EA(cp), const char*);
    if (!parse_ipv4_strict(s, &host_be)) return 0;
    if (inp) {
        uint32_t net_be = ps3_bswap32(host_be);
        memcpy(vm_ptr8(EA(inp)), &net_be, 4);
    }
    return 1;
}

uint32_t sys_net_bnet_inet_addr(const char* cp)
{
    uint32_t host_be;
    const char* s = GUEST_PTR(EA(cp), const char*);
    if (!parse_ipv4_strict(s, &host_be)) return 0xFFFFFFFFu;   /* INADDR_NONE */
    return host_be;
}

uint32_t sys_net_bnet_inet_ntoa(uint32_t addr)
{
    uint32_t ea = scratch(&s_ntoa_ea, 16);
    if (!ea) return 0;
    fmt_ipv4_octets((char*)vm_ptr8(ea),
                    addr >> 24, (addr >> 16) & 0xFFu,
                    (addr >> 8) & 0xFFu, addr & 0xFFu);
    return ea;
}

uint32_t sys_net_bnet_gethostbyname(const char* name)
{
    const char* host = GUEST_PTR(EA(name), const char*);
    uint32_t h = scratch(&s_hostent_ea, HOSTENT_SCRATCH);
    struct addrinfo hints, *res = NULL;
    if (!host || !h) return 0;

    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    if (getaddrinfo(host, NULL, &hints, &res) != 0 || !res) {
        sysnet_trace_gethostbyname_failed(host);
        if (scratch(&s_h_errno_ea, 4)) vm_write32(s_h_errno_ea, SYS_NET_HOST_NOT_FOUND);
        return 0;
    }
    const struct sockaddr_in* sa = (const struct sockaddr_in*)res->ai_addr;

    memset(vm_ptr8(h), 0, HOSTENT_SCRATCH);
    vm_write32(h + 0,  h + 64);           /* h_name */
    vm_write32(h + 4,  h + 32);           /* h_aliases -> { NULL } */
    vm_write32(h + 8,  SYS_NET_AF_INET);  /* h_addrtype */
    vm_write32(h + 12, 4);                /* h_length */
    vm_write32(h + 16, h + 40);           /* h_addr_list -> { &addr, NULL } */
    vm_write32(h + 40, h + 48);
    memcpy(vm_ptr8(h + 48), &sa->sin_addr, 4);
    memcpy(vm_ptr8(h + 64), host,
           strnlen(host, HOSTENT_SCRATCH - 65));

    if (PPU_MEM_UNLIKELY(sysnet_trace_on()))
        sysnet_trace_gethostbyname_ok(host, &sa->sin_addr);
    freeaddrinfo(res);
    return h;
}

uint32_t sys_net_errno_loc(void)
{
    if (scratch(&s_errno_ea, 4)) vm_write32(s_errno_ea, (uint32_t)s_errno);
    return s_errno_ea;
}

/* ---------------------------------------------------------------------------
 * Registration: libnet export names -> ctx handlers
 * -----------------------------------------------------------------------*/

#define R32(n)  ((uint32_t)ctx->gpr[n])
#define S32(n)  ((int32_t)(uint32_t)ctx->gpr[n])
#define PTR(n)  ((void*)(uintptr_t)(uint32_t)ctx->gpr[n])
#define RET_S(v) (ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)(v))
#define RET_U(v) (ctx->gpr[3] = (uint64_t)(uint32_t)(v))

static void h_socket(ppu_context* ctx)      { RET_S(sys_net_bnet_socket(S32(3), S32(4), S32(5))); }
static void h_close(ppu_context* ctx)       { RET_S(sys_net_bnet_close(S32(3))); }
static void h_bind(ppu_context* ctx)        { RET_S(sys_net_bnet_bind(S32(3), PTR(4), R32(5))); }
static void h_listen(ppu_context* ctx)      { RET_S(sys_net_bnet_listen(S32(3), S32(4))); }
static void h_accept(ppu_context* ctx)      { RET_S(sys_net_bnet_accept(S32(3), PTR(4), PTR(5))); }
static void h_connect(ppu_context* ctx)     { RET_S(sys_net_bnet_connect(S32(3), PTR(4), R32(5))); }
static void h_shutdown(ppu_context* ctx)    { RET_S(sys_net_bnet_shutdown(S32(3), S32(4))); }
static void h_send(ppu_context* ctx)        { RET_S(sys_net_bnet_send(S32(3), PTR(4), R32(5), S32(6))); }
static void h_sendto(ppu_context* ctx)      { RET_S(sys_net_bnet_sendto(S32(3), PTR(4), R32(5), S32(6), PTR(7), R32(8))); }
static void h_recv(ppu_context* ctx)        { RET_S(sys_net_bnet_recv(S32(3), PTR(4), R32(5), S32(6))); }
static void h_recvfrom(ppu_context* ctx)    { RET_S(sys_net_bnet_recvfrom(S32(3), PTR(4), R32(5), S32(6), PTR(7), PTR(8))); }
static void h_setsockopt(ppu_context* ctx)  { RET_S(sys_net_bnet_setsockopt(S32(3), S32(4), S32(5), PTR(6), R32(7))); }
static void h_getsockopt(ppu_context* ctx)  { RET_S(sys_net_bnet_getsockopt(S32(3), S32(4), S32(5), PTR(6), PTR(7))); }
static void h_getsockname(ppu_context* ctx) { RET_S(sys_net_bnet_getsockname(S32(3), PTR(4), PTR(5))); }
static void h_getpeername(ppu_context* ctx) { RET_S(sys_net_bnet_getpeername(S32(3), PTR(4), PTR(5))); }
static void h_poll(ppu_context* ctx)        { RET_S(sys_net_bnet_poll(PTR(3), R32(4), S32(5))); }
static void h_select(ppu_context* ctx)      { RET_S(sys_net_bnet_select(S32(3), PTR(4), PTR(5), PTR(6), PTR(7))); }
static void h_inet_aton(ppu_context* ctx)   { RET_S(sys_net_bnet_inet_aton(PTR(3), PTR(4))); }
static void h_inet_addr(ppu_context* ctx)   { RET_U(sys_net_bnet_inet_addr(PTR(3))); }
static void h_inet_ntoa(ppu_context* ctx)   { RET_U(sys_net_bnet_inet_ntoa(R32(3))); }
static void h_gethostbyname(ppu_context* ctx) { RET_U(sys_net_bnet_gethostbyname(PTR(3))); }
static void h_errno_loc(ppu_context* ctx)   { RET_U(sys_net_errno_loc()); }
static void h_h_errno_loc(ppu_context* ctx) { RET_U(scratch(&s_h_errno_ea, 4)); }
static void h_init(ppu_context* ctx)        { RET_S(sys_net_initialize_network_ex(PTR(3))); }
static void h_finalize(ppu_context* ctx)    { RET_S(sys_net_finalize_network()); }
static void h_ok(ppu_context* ctx)          { RET_S(0); }

void ps3_net_host_register(unsigned int (*guest_alloc)(unsigned int size, unsigned int align))
{
    static const struct { const char* name; void (*fn)(ppu_context*); } tab[] = {
        { "socket", h_socket },           { "socketclose", h_close },
        { "bind", h_bind },               { "listen", h_listen },
        { "accept", h_accept },           { "connect", h_connect },
        { "shutdown", h_shutdown },       { "send", h_send },
        { "sendto", h_sendto },           { "recv", h_recv },
        { "recvfrom", h_recvfrom },       { "setsockopt", h_setsockopt },
        { "getsockopt", h_getsockopt },   { "getsockname", h_getsockname },
        { "getpeername", h_getpeername }, { "socketpoll", h_poll },
        { "socketselect", h_select },     { "inet_aton", h_inet_aton },
        { "inet_addr", h_inet_addr },     { "inet_ntoa", h_inet_ntoa },
        { "gethostbyname", h_gethostbyname },
        { "_sys_net_errno_loc", h_errno_loc },
        { "_sys_net_h_errno_loc", h_h_errno_loc },
        { "sys_net_initialize_network_ex", h_init },
        { "sys_net_finalize_network", h_finalize },
        { "sys_net_free_thread_context", h_ok },
        { "sys_net_abort_resolver", h_ok },
    };
    s_alloc = guest_alloc;
    net_startup();
    for (size_t i = 0; i < sizeof(tab) / sizeof(tab[0]); i++)
        ps3_hle_register_ctx(ps3_compute_nid(tab[i].name), tab[i].name, tab[i].fn);
    sysnet_trace_registered((unsigned)(sizeof(tab) / sizeof(tab[0])));
}
