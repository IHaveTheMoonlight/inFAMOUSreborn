/*
 * ps3recomp - cellHttp HLE implementation
 *
 * Real HTTP client using native sockets (Winsock2 on Windows, POSIX elsewhere).
 * Resolves hostnames, connects via TCP, sends HTTP/1.1 requests, and receives
 * responses with header parsing and body streaming.
 */

#include "cellHttp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../../runtime/ppu/ppu_memory.h"   /* vm_write*: guest EA -> host, byte-swapped */

/* Plain noinline (unlike PPU_MEM_NOINLINE, no cold attribute): keeps helpers
 * out of hot frames without letting compilers propagate coldness into callers. */
#if defined(__GNUC__) || defined(__clang__)
#  define HTTP_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#  define HTTP_NOINLINE __declspec(noinline)
#else
#  define HTTP_NOINLINE
#endif

#if (defined(_M_X64) || defined(__x86_64__)) && \
    (defined(__AVX2__) || defined(__SSE4_1__) || defined(__SSE2__))
  #include <immintrin.h>
  #define HTTP_X86_SIMD 1
#endif

#if (defined(_M_ARM64) || \
     (defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__)))) && \
    !defined(__AARCH64EB__)
  #include <arm_neon.h>
  #define HTTP_NEON 1
#endif

#if defined(HTTP_X86_SIMD) || defined(HTTP_NEON)
  #if defined(_MSC_VER)
    #include <intrin.h>
    #if defined(_M_X64) || defined(_M_IX86)
    static inline u32 http_ctz32(u32 x) { unsigned long i = 0; _BitScanForward(&i, x); return (u32)i; }
    #else
    static inline u32 http_ctz32(u32 x) { u32 n = 0; while ((x & 1u) == 0u) { x >>= 1; n++; } return n; }
    #endif
  #else
    static PPU_FORCEINLINE u32 http_ctz32(u32 x) { return (u32)__builtin_ctz(x); }
  #endif
#endif

#if defined(HTTP_NEON)
static inline u32 http_neon_movemask(uint8x16_t m)
{
    const u64 lo = (u64)vget_lane_u64(vreinterpret_u64_u8(vget_low_u8(m)), 0);
    const u64 hi = (u64)vget_lane_u64(vreinterpret_u64_u8(vget_high_u8(m)), 0);
    const u64 magic = 0x0102040810204080ULL;
    const u32 a = (u32)((((lo & 0x0101010101010101ULL) * magic) >> 56));
    const u32 b = (u32)((((hi & 0x0101010101010101ULL) * magic) >> 56));
    return a | (b << 8);
}
#endif

/* ---------------------------------------------------------------------------
 * Platform socket abstraction
 * -----------------------------------------------------------------------*/
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
typedef SOCKET http_socket_t;
#define HTTP_INVALID_SOCKET INVALID_SOCKET
#define http_closesocket closesocket
#else
#include <sys/socket.h>
#include <netinet/in.h>
#include <netdb.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
typedef int http_socket_t;
#define HTTP_INVALID_SOCKET (-1)
#define http_closesocket close
#endif

/* Guest-EA marshalling: the generic HLE adapter passes PPC r3.. verbatim, so
 * pointer arguments are guest effective addresses, not host pointers. Translate
 * through vm_base before dereferencing. */
extern uint8_t* vm_base;
#define GUEST_PTR(p, T) ((T)((p) ? (void*)(vm_base + (uint32_t)(uintptr_t)(p)) : (void*)0))

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

static int s_http_initialized = 0;
#ifdef _WIN32
static int s_wsa_initialized = 0;
#endif

typedef struct {
    int                  in_use;
    u32                  resolve_timeout;
    u32                  connect_timeout;
    u32                  send_timeout;
    u32                  recv_timeout;
} HttpClientSlot;

/* Custom header key/value pair */
typedef struct {
    char name[128];
    char value[512];
} HttpCustomHeader;

/* Header receive buffer size - enough for typical HTTP response headers */
#define HTTP_HDR_BUF_SIZE 8192

typedef struct {
    int                  in_use;
    CellHttpClientId     client;
    char                 method[16];
    char                 url[1024];
    char                 hostname[256];
    char                 path[512];
    u32                  port;
    s32                  status_code;
    u64                  content_length;
    int                  content_length_known;
    u64                  request_content_length;
    int                  request_content_length_set;
    int                  aborted;

    /* Custom request headers */
    HttpCustomHeader     custom_headers[CELL_HTTP_MAX_CUSTOM_HEADERS];
    u32                  custom_header_count;

    /* Socket and recv state */
    http_socket_t        sock;
    int                  headers_parsed;
    u32                  body_received;
    int                  conn_close;       /* server sent Connection: close */
    int                  eof_reached;

    /* Buffer for accumulating response header bytes */
    char                 hdr_buf[HTTP_HDR_BUF_SIZE];
    u32                  hdr_buf_len;
    /* Leftover body bytes that arrived with the header read */
    char*                body_overflow;
    u32                  body_overflow_len;
} HttpTransSlot;

static HttpClientSlot s_clients[CELL_HTTP_MAX_CLIENTS];
static HttpTransSlot  s_transactions[CELL_HTTP_MAX_TRANSACTIONS];

#if defined(__GNUC__) || defined(__clang__)
#  define HTTP_LOAD_RLX32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#  define HTTP_STORE_RLX32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#else
#  define HTTP_LOAD_RLX32(p)    (*(const volatile int*)(p))
#  define HTTP_STORE_RLX32(p,v) (*(volatile int*)(p) = (int)(v))
#endif

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables per-call logs. */
static int s_http_trace = -1;
static PPU_MEM_NOINLINE int http_trace_resolve(void)
{
    const char* e = getenv("PS3_VERBOSE");
    const int v = (e && e[0] && e[0] != '0') ? 1 : 0;
    HTTP_STORE_RLX32(&s_http_trace, v);
    return v;
}
static PPU_FORCEINLINE int http_trace_on(void)
{
    const int v = HTTP_LOAD_RLX32(&s_http_trace);
    if (PPU_MEM_UNLIKELY(v < 0))
        return http_trace_resolve();
    return v;
}

/* Cold trace helpers keep formatting/code size out of the hot frames. */
static PPU_MEM_NOINLINE void http_trace_init(void* pool, u32 poolSize)
{
    printf("[cellHttp] Init(pool=%p, poolSize=%u)\n", pool, poolSize);
}
#ifdef _WIN32
static PPU_MEM_NOINLINE void http_log_wsastartup_failed(void)
{
    printf("[cellHttp] WSAStartup failed\n");
}
#endif
static PPU_MEM_NOINLINE void http_trace_end(void)
{
    printf("[cellHttp] End()\n");
}
static PPU_MEM_NOINLINE void http_trace_create_client(u32 id)
{
    printf("[cellHttp] CreateClient(id=%u)\n", id);
}
static PPU_MEM_NOINLINE void http_trace_destroy_client(u32 id)
{
    printf("[cellHttp] DestroyClient(id=%u)\n", id);
}
static PPU_MEM_NOINLINE void http_trace_create_transaction(u32 clientId,
                                                            const char* method,
                                                            const char* url,
                                                            u32 transId)
{
    printf("[cellHttp] CreateTransaction(client=%u, %s %s) -> trans=%u\n",
           clientId, method ? method : "(null)", url, transId);
}
static PPU_MEM_NOINLINE void http_trace_destroy_transaction(u32 transId)
{
    printf("[cellHttp] DestroyTransaction(trans=%u)\n", transId);
}
static PPU_MEM_NOINLINE void http_trace_send_aborted(u32 transId)
{
    printf("[cellHttp] SendRequest(trans=%u) - transaction aborted\n", transId);
}
static PPU_MEM_NOINLINE void http_trace_send_request(u32 transId,
                                                      const char* method,
                                                      const char* url,
                                                      u32 size)
{
    printf("[cellHttp] SendRequest(trans=%u, %s %s, bodySize=%u)\n",
           transId, method, url, size);
}
static PPU_MEM_NOINLINE void http_trace_getaddrinfo_failed(const char* hostname,
                                                           int gai)
{
    printf("[cellHttp]   getaddrinfo failed for '%s': %d\n", hostname, gai);
}
static PPU_MEM_NOINLINE void http_trace_socket_failed(void)
{
    printf("[cellHttp]   socket() failed\n");
}
static PPU_MEM_NOINLINE void http_trace_connect_failed(const char* hostname,
                                                       u32 port)
{
    printf("[cellHttp]   connect() failed to %s:%u\n", hostname, port);
}
static PPU_MEM_NOINLINE void http_trace_connected(const char* hostname, u32 port)
{
    printf("[cellHttp]   Connected to %s:%u\n", hostname, port);
}
static PPU_MEM_NOINLINE void http_trace_send_headers_failed(void)
{
    printf("[cellHttp]   Failed to send request headers\n");
}
static PPU_MEM_NOINLINE void http_trace_send_body_failed(void)
{
    printf("[cellHttp]   Failed to send request body\n");
}
static PPU_MEM_NOINLINE void http_trace_request_sent(int req_len, u32 size)
{
    printf("[cellHttp]   Request sent (%d header bytes + %u body bytes)\n",
           req_len, size);
}
static PPU_MEM_NOINLINE void http_trace_recv_aborted(u32 transId)
{
    printf("[cellHttp] RecvResponse(trans=%u) - transaction aborted\n", transId);
}
static PPU_MEM_NOINLINE void http_trace_recv_no_socket(u32 transId)
{
    printf("[cellHttp] RecvResponse(trans=%u) - no socket (send first)\n",
           transId);
}
static PPU_MEM_NOINLINE void http_trace_recv_headers(u32 transId)
{
    printf("[cellHttp] RecvResponse(trans=%u) - reading response headers\n",
           transId);
}
static PPU_MEM_NOINLINE void http_trace_recv_header_failed(int n)
{
    printf("[cellHttp]   recv() failed during header read (n=%d)\n", n);
}
static PPU_MEM_NOINLINE void http_trace_header_overflow(void)
{
    printf("[cellHttp]   Header buffer overflow, no \\r\\n\\r\\n found\n");
}
static PPU_MEM_NOINLINE void http_trace_parse_status_failed(void)
{
    printf("[cellHttp]   Failed to parse status line\n");
}
static PPU_MEM_NOINLINE void http_trace_response_status(s32 status)
{
    printf("[cellHttp]   Response status: %d\n", status);
}
static PPU_MEM_NOINLINE void http_trace_content_length(u64 length)
{
    printf("[cellHttp]   Content-Length: %llu\n",
           (unsigned long long)length);
}
static PPU_MEM_NOINLINE void http_trace_recv_body_error(void)
{
    printf("[cellHttp]   recv() error during body read\n");
}
static PPU_MEM_NOINLINE void http_trace_set_resolve_timeout(u32 transId, u32 usec)
{
    printf("[cellHttp] SetResolveTimeOut(trans=%u, %u us)\n", transId, usec);
}
static PPU_MEM_NOINLINE void http_trace_set_connect_timeout(u32 transId, u32 usec)
{
    printf("[cellHttp] SetConnectTimeOut(trans=%u, %u us)\n", transId, usec);
}
static PPU_MEM_NOINLINE void http_trace_set_send_timeout(u32 transId, u32 usec)
{
    printf("[cellHttp] SetSendTimeOut(trans=%u, %u us)\n", transId, usec);
}
static PPU_MEM_NOINLINE void http_trace_set_recv_timeout(u32 transId, u32 usec)
{
    printf("[cellHttp] SetRecvTimeOut(trans=%u, %u us)\n", transId, usec);
}
static PPU_MEM_NOINLINE void http_trace_set_request_content_length(u32 transId,
                                                                  u64 length)
{
    printf("[cellHttp] SetRequestContentLength(trans=%u, %llu)\n",
           transId, (unsigned long long)length);
}
static PPU_MEM_NOINLINE void http_trace_add_header_too_many(void)
{
    printf("[cellHttp] AddRequestHeader - too many custom headers\n");
}
static PPU_MEM_NOINLINE void http_trace_add_header(u32 transId, const char* name,
                                                   const char* value)
{
    printf("[cellHttp] AddRequestHeader(trans=%u, '%s: %s')\n",
           transId, name, value);
}
static PPU_MEM_NOINLINE void http_trace_abort_transaction(u32 transId)
{
    printf("[cellHttp] AbortTransaction(trans=%u)\n", transId);
}

/* ---------------------------------------------------------------------------
 * Helpers
 * -----------------------------------------------------------------------*/

/* Apply a timeout (in microseconds) to the transaction's socket. */
static HTTP_NOINLINE void http_apply_timeout(http_socket_t sock, int send, u32 usec)
{
    if (sock == HTTP_INVALID_SOCKET)
        return;

#ifdef _WIN32
    /* Winsock SO_RCVTIMEO/SO_SNDTIMEO takes milliseconds as DWORD */
    DWORD ms = usec / 1000;
    if (ms == 0 && usec > 0)
        ms = 1;
    setsockopt(sock, SOL_SOCKET, send ? SO_SNDTIMEO : SO_RCVTIMEO,
               (const char*)&ms, sizeof(ms));
#else
    struct timeval tv;
    tv.tv_sec  = usec / 1000000;
    tv.tv_usec = usec % 1000000;
    setsockopt(sock, SOL_SOCKET, send ? SO_SNDTIMEO : SO_RCVTIMEO,
               &tv, sizeof(tv));
#endif
}

/* Close the socket in a transaction slot if open, reset state. */
static void http_close_slot_socket(HttpTransSlot* t)
{
    if (t->sock != HTTP_INVALID_SOCKET) {
        http_closesocket(t->sock);
        t->sock = HTTP_INVALID_SOCKET;
    }
    t->headers_parsed = 0;
    t->body_received  = 0;
    t->hdr_buf_len    = 0;
    t->conn_close     = 0;
    t->eof_reached    = 0;
    if (t->body_overflow) {
        free(t->body_overflow);
        t->body_overflow = NULL;
    }
    t->body_overflow_len = 0;
}

/* Cold failure cleanup for the response-header receive path. */
static PPU_MEM_NOINLINE s32 http_recv_fail_close(HttpTransSlot* t, u32* received)
{
    http_close_slot_socket(t);
    if (received)
        vm_write32((u32)(uintptr_t)received, (u32)0);
    return CELL_HTTP_ERROR_RECV_FAILED;
}

/* Cold body-read failure path, kept out of the receive loop. */
static PPU_MEM_NOINLINE s32 http_recv_body_failed(u32* received)
{
    if (PPU_MEM_UNLIKELY(http_trace_on()))
        http_trace_recv_body_error();
    if (received)
        vm_write32((u32)(uintptr_t)received, (u32)0);
    return CELL_HTTP_ERROR_RECV_FAILED;
}

/* Bounds + single relaxed flag load for transaction/client lookups. */
static PPU_FORCEINLINE HttpTransSlot* http_trans_lookup(CellHttpTransId transId)
{
    if (PPU_MEM_UNLIKELY(transId >= CELL_HTTP_MAX_TRANSACTIONS))
        return NULL;
    HttpTransSlot* t = &s_transactions[transId];
    if (PPU_MEM_UNLIKELY(!HTTP_LOAD_RLX32(&t->in_use)))
        return NULL;
    return t;
}

static PPU_FORCEINLINE int http_client_active(CellHttpClientId clientId)
{
    if (PPU_MEM_UNLIKELY(clientId >= CELL_HTTP_MAX_CLIENTS))
        return 0;
    return HTTP_LOAD_RLX32(&s_clients[clientId].in_use);
}

/* Send all bytes on a socket, handling partial sends. Returns 0 on success. */
static int http_send_all(http_socket_t sock, const char* data, u32 len)
{
    u32 total = 0;
    while (total < len) {
        int n = send(sock, data + total, (int)(len - total), 0);
        if (n <= 0)
            return -1;
        total += (u32)n;
    }
    return 0;
}

/* Fast bounded string copy without strncpy's full-buffer zero-padding. */
static void http_copy_cstr(char* dst, size_t cap, const char* src)
{
    if (!cap) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t n = strnlen(src, cap - 1);
    memcpy(dst, src, n);
    dst[n] = '\0';
}

/* Bounds-checked append helpers for HTTP request/URL formatting. */
static inline size_t http_buf_append_bytes(char* dst, size_t cap, size_t pos, const char* s, size_t n)
{
    if (pos + 1 >= cap) return pos;
    size_t avail = cap - 1 - pos;
    if (n > avail) n = avail;
    memcpy(dst + pos, s, n);
    return pos + n;
}

static inline size_t http_buf_append_cstr(char* dst, size_t cap, size_t pos, const char* s)
{
    return s ? http_buf_append_bytes(dst, cap, pos, s, strlen(s)) : pos;
}

static inline size_t http_buf_append_u64(char* dst, size_t cap, size_t pos, u64 v)
{
    char tmp[24];
    size_t i = sizeof(tmp);
    do {
        tmp[--i] = (char)('0' + (v % 10u));
        v /= 10u;
    } while (v != 0u);
    return http_buf_append_bytes(dst, cap, pos, tmp + i, sizeof(tmp) - i);
}

/* Cold truncated-decimal prefix writer (buffer ends mid-number). */
static PPU_MEM_NOINLINE void http_buf_append_u32_prefix(char* p, size_t room,
                                                         u32 v, u32 div)
{
    for (size_t k = 0; k < room; k++) {
        p[k] = (char)('0' + (v / div) % 10u);
        div /= 10u;
    }
}

/* Decimal append without a local array, keeping callers canary-free. */
static HTTP_NOINLINE size_t http_buf_append_u32(char* dst, size_t cap,
                                                 size_t pos, u32 v)
{
    if (pos + 1 >= cap)
        return pos;
    const size_t room = cap - 1 - pos;
    char* p = dst + pos;
    u32 x = v;
    u32 k = 0;
    u32 div = 1;
    do {
        if (k < room)
            p[k] = (char)('0' + (x % 10u));
        x /= 10u;
        if (x != 0u)
            div *= 10u;
        k++;
    } while (x != 0u);
    if (k <= room) {
        for (u32 a = 0, b = k - 1u; a < b; a++, b--) {
            const char t = p[a];
            p[a] = p[b];
            p[b] = t;
        }
        return pos + k;
    }
    http_buf_append_u32_prefix(p, room, v, div);
    return pos + room;
}

/* Find "\r\n\r\n" in a buffer, return pointer to start of body or NULL. */
static HTTP_NOINLINE const char* http_find_header_end(const char* buf, u32 len)
{
    if (len < 4)
        return NULL;
    const u32 limit = len - 3;
    u32 i = 0;

#if defined(HTTP_X86_SIMD) && defined(__AVX2__)
    {
        const __m256i cr256 = _mm256_set1_epi8('\r');
        const __m256i lf256 = _mm256_set1_epi8('\n');
        /* Two vectors cover 64 bytes; mask the full CRLFCRLF pattern across
         * them, then overlap-advance by 61 bytes so no start position is
         * skipped and no inner candidate loop is needed. */
        while (i + 64u <= limit) {
            const __m256i v0 = _mm256_loadu_si256(
                (const __m256i*)(buf + i));
            const __m256i v1 = _mm256_loadu_si256(
                (const __m256i*)(buf + i + 32));
            const u64 cr = (u64)(u32)_mm256_movemask_epi8(
                               _mm256_cmpeq_epi8(v0, cr256)) |
                           ((u64)(u32)_mm256_movemask_epi8(
                               _mm256_cmpeq_epi8(v1, cr256)) << 32);
            const u64 lf = (u64)(u32)_mm256_movemask_epi8(
                               _mm256_cmpeq_epi8(v0, lf256)) |
                           ((u64)(u32)_mm256_movemask_epi8(
                               _mm256_cmpeq_epi8(v1, lf256)) << 32);
            const u64 pat = cr & (lf >> 1) & (cr >> 2) & (lf >> 3) &
                            ((1ULL << 61) - 1ULL);
            if (pat) {
                const u32 off = (u32)pat
                    ? http_ctz32((u32)pat)
                    : 32u + http_ctz32((u32)(pat >> 32));
                return buf + i + off + 4;
            }
            i += 61u;
        }
        while (i + 32u <= limit) {
            const __m256i v = _mm256_loadu_si256(
                (const __m256i*)(buf + i));
            const u32 cr = (u32)_mm256_movemask_epi8(
                _mm256_cmpeq_epi8(v, cr256));
            const u32 lf = (u32)_mm256_movemask_epi8(
                _mm256_cmpeq_epi8(v, lf256));
            const u32 pat = cr & (lf >> 1) & (cr >> 2) & (lf >> 3) &
                            0x1FFFFFFFu;
            if (pat)
                return buf + i + http_ctz32(pat) + 4;
            i += 29u;
        }
    }
#endif
#if defined(HTTP_X86_SIMD)
    {
        const __m128i cr128 = _mm_set1_epi8('\r');
        const __m128i lf128 = _mm_set1_epi8('\n');
        /* Two vectors cover 32 bytes; mask all 29 complete candidate start
         * positions, then overlap-advance by 29 bytes. */
        while (i + 32u <= limit) {
            const __m128i v0 = _mm_loadu_si128((const __m128i*)(buf + i));
            const __m128i v1 = _mm_loadu_si128((const __m128i*)(buf + i + 16));
            const u32 cr = (u32)_mm_movemask_epi8(
                               _mm_cmpeq_epi8(v0, cr128)) |
                           ((u32)_mm_movemask_epi8(
                               _mm_cmpeq_epi8(v1, cr128)) << 16);
            const u32 lf = (u32)_mm_movemask_epi8(
                               _mm_cmpeq_epi8(v0, lf128)) |
                           ((u32)_mm_movemask_epi8(
                               _mm_cmpeq_epi8(v1, lf128)) << 16);
            const u32 pat = cr & (lf >> 1) & (cr >> 2) & (lf >> 3) &
                            0x1FFFFFFFu;
            if (pat)
                return buf + i + http_ctz32(pat) + 4;
            i += 29u;
        }
        while (i + 16u <= limit) {
            const __m128i v = _mm_loadu_si128((const __m128i*)(buf + i));
            const u32 cr = (u32)_mm_movemask_epi8(
                _mm_cmpeq_epi8(v, cr128));
            const u32 lf = (u32)_mm_movemask_epi8(
                _mm_cmpeq_epi8(v, lf128));
            const u32 pat = cr & (lf >> 1) & (cr >> 2) & (lf >> 3) & 0x1FFFu;
            if (pat)
                return buf + i + http_ctz32(pat) + 4;
            i += 13u;
        }
    }
#endif
#if defined(HTTP_NEON)
    {
        const uint8x16_t cr128 = vdupq_n_u8('\r');
        const uint8x16_t lf128 = vdupq_n_u8('\n');
        while (i + 32u <= limit) {
            const uint8x16_t v0 = vld1q_u8((const u8*)(buf + i));
            const uint8x16_t v1 = vld1q_u8((const u8*)(buf + i + 16));
            const u32 cr = http_neon_movemask(vceqq_u8(v0, cr128)) |
                           (http_neon_movemask(vceqq_u8(v1, cr128)) << 16);
            const u32 lf = http_neon_movemask(vceqq_u8(v0, lf128)) |
                           (http_neon_movemask(vceqq_u8(v1, lf128)) << 16);
            const u32 pat = cr & (lf >> 1) & (cr >> 2) & (lf >> 3) &
                            0x1FFFFFFFu;
            if (pat)
                return buf + i + http_ctz32(pat) + 4;
            i += 29u;
        }
        while (i + 16u <= limit) {
            const uint8x16_t v = vld1q_u8((const u8*)(buf + i));
            const u32 cr = http_neon_movemask(vceqq_u8(v, cr128));
            const u32 lf = http_neon_movemask(vceqq_u8(v, lf128));
            const u32 pat = cr & (lf >> 1) & (cr >> 2) & (lf >> 3) & 0x1FFFu;
            if (pat)
                return buf + i + http_ctz32(pat) + 4;
            i += 13u;
        }
    }
#endif
    while (i < limit) {
        const char* p = (const char*)memchr(buf + i, '\r', (size_t)(limit - i));
        if (!p) return NULL;
        if (p[1] == '\n' && p[2] == '\r' && p[3] == '\n')
            return p + 4;
        i = (u32)(p - buf) + 1u;
    }
    return NULL;
}

static PPU_FORCEINLINE unsigned char http_ascii_lower(unsigned char c)
{
    return (c >= 'A' && c <= 'Z') ? (unsigned char)(c + 32) : c;
}

/* Length-bounded case-insensitive substring search (no NUL terminator needed). */
static HTTP_NOINLINE const char* http_memcasestr(const char* hay, u32 hay_len,
                                   const char* needle, u32 needle_len)
{
    if (!hay || !needle) return NULL;
    if (needle_len == 0) return hay;
    if (hay_len < needle_len) return NULL;

    const u32 limit = hay_len - needle_len + 1u;
    const unsigned char f0_lo = http_ascii_lower((unsigned char)needle[0]);
    const unsigned char f0_hi = (f0_lo >= 'a' && f0_lo <= 'z') ? (unsigned char)(f0_lo - 32) : f0_lo;
    u32 i = 0;

#if defined(HTTP_X86_SIMD) && defined(__AVX2__)
    {
        const __m256i v_lo = _mm256_set1_epi8((char)f0_lo);
        const __m256i v_hi = _mm256_set1_epi8((char)f0_hi);
        while (i + 32u <= limit) {
            const __m256i v = _mm256_loadu_si256((const __m256i*)(hay + i));
            const __m256i eq = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_lo),
                                               _mm256_cmpeq_epi8(v, v_hi));
            u32 mask = (u32)_mm256_movemask_epi8(eq);
            while (mask) {
                const u32 pos = i + http_ctz32(mask);
                u32 k = 1u;
                for (; k < needle_len; k++) {
                    if (http_ascii_lower((unsigned char)hay[pos + k]) !=
                        http_ascii_lower((unsigned char)needle[k]))
                        break;
                }
                if (k == needle_len) return hay + pos;
                mask &= mask - 1u;
            }
            i += 32u;
        }
    }
#endif
#if defined(HTTP_X86_SIMD)
    {
        const __m128i v_lo = _mm_set1_epi8((char)f0_lo);
        const __m128i v_hi = _mm_set1_epi8((char)f0_hi);
        while (i + 16u <= limit) {
            const __m128i v = _mm_loadu_si128((const __m128i*)(hay + i));
            const __m128i eq = _mm_or_si128(_mm_cmpeq_epi8(v, v_lo),
                                            _mm_cmpeq_epi8(v, v_hi));
            u32 mask = (u32)_mm_movemask_epi8(eq);
            while (mask) {
                const u32 pos = i + http_ctz32(mask);
                u32 k = 1u;
                for (; k < needle_len; k++) {
                    if (http_ascii_lower((unsigned char)hay[pos + k]) !=
                        http_ascii_lower((unsigned char)needle[k]))
                        break;
                }
                if (k == needle_len) return hay + pos;
                mask &= mask - 1u;
            }
            i += 16u;
        }
    }
#endif
#if defined(HTTP_NEON)
    {
        const uint8x16_t v_lo = vdupq_n_u8((u8)f0_lo);
        const uint8x16_t v_hi = vdupq_n_u8((u8)f0_hi);
        while (i + 16u <= limit) {
            const uint8x16_t v = vld1q_u8((const u8*)(hay + i));
            const uint8x16_t eq = vorrq_u8(vceqq_u8(v, v_lo),
                                           vceqq_u8(v, v_hi));
            u32 mask = http_neon_movemask(eq);
            while (mask) {
                const u32 pos = i + http_ctz32(mask);
                u32 k = 1u;
                for (; k < needle_len; k++) {
                    if (http_ascii_lower((unsigned char)hay[pos + k]) !=
                        http_ascii_lower((unsigned char)needle[k]))
                        break;
                }
                if (k == needle_len) return hay + pos;
                mask &= mask - 1u;
            }
            i += 16u;
        }
    }
#endif
    for (; i < limit; i++) {
        unsigned char c = (unsigned char)hay[i];
        if (c != f0_lo && c != f0_hi) continue;
        u32 k = 1u;
        for (; k < needle_len; k++) {
            if (http_ascii_lower((unsigned char)hay[i + k]) !=
                http_ascii_lower((unsigned char)needle[k]))
                break;
        }
        if (k == needle_len) return hay + i;
    }
    return NULL;
}

static PPU_FORCEINLINE int http_memcaseeq_lower(const char* hay, const char* needle, u32 n)
{
    for (u32 i = 0; i < n; i++) {
        if (http_ascii_lower((unsigned char)hay[i]) != (unsigned char)needle[i])
            return 0;
    }
    return 1;
}

#if defined(HTTP_X86_SIMD) && defined(__AVX2__)
/* Case-insensitive "con" candidate mask: both response fields start with it.
 * OR 0x20 folds ASCII case for letters, so one compare per byte suffices. */
static inline u32 http_find_con_mask256(const char* p)
{
    const __m256i bit = _mm256_set1_epi8(0x20);
    const __m256i v0 = _mm256_or_si256(
        _mm256_loadu_si256((const __m256i*)p), bit);
    const __m256i v1 = _mm256_or_si256(
        _mm256_loadu_si256((const __m256i*)(p + 1)), bit);
    const __m256i v2 = _mm256_or_si256(
        _mm256_loadu_si256((const __m256i*)(p + 2)), bit);
    const __m256i c = _mm256_cmpeq_epi8(v0, _mm256_set1_epi8('c'));
    const __m256i o = _mm256_cmpeq_epi8(v1, _mm256_set1_epi8('o'));
    const __m256i n = _mm256_cmpeq_epi8(v2, _mm256_set1_epi8('n'));
    return (u32)_mm256_movemask_epi8(
        _mm256_and_si256(_mm256_and_si256(c, o), n));
}
#endif

#if defined(HTTP_X86_SIMD)
static inline u32 http_find_con_mask128(const char* p)
{
    const __m128i bit = _mm_set1_epi8(0x20);
    const __m128i v0 = _mm_or_si128(_mm_loadu_si128((const __m128i*)p), bit);
    const __m128i v1 = _mm_or_si128(_mm_loadu_si128((const __m128i*)(p + 1)), bit);
    const __m128i v2 = _mm_or_si128(_mm_loadu_si128((const __m128i*)(p + 2)), bit);
    const __m128i c = _mm_cmpeq_epi8(v0, _mm_set1_epi8('c'));
    const __m128i o = _mm_cmpeq_epi8(v1, _mm_set1_epi8('o'));
    const __m128i n = _mm_cmpeq_epi8(v2, _mm_set1_epi8('n'));
    return (u32)_mm_movemask_epi8(_mm_and_si128(_mm_and_si128(c, o), n));
}
#endif

#if defined(HTTP_NEON)
static inline u32 http_find_con_mask_neon(const char* p)
{
    const uint8x16_t bit = vdupq_n_u8(0x20);
    const uint8x16_t v0 = vorrq_u8(vld1q_u8((const u8*)p), bit);
    const uint8x16_t v1 = vorrq_u8(vld1q_u8((const u8*)(p + 1)), bit);
    const uint8x16_t v2 = vorrq_u8(vld1q_u8((const u8*)(p + 2)), bit);
    const uint8x16_t c = vceqq_u8(v0, vdupq_n_u8('c'));
    const uint8x16_t o = vceqq_u8(v1, vdupq_n_u8('o'));
    const uint8x16_t n = vceqq_u8(v2, vdupq_n_u8('n'));
    return http_neon_movemask(vandq_u8(vandq_u8(c, o), n));
}
#endif

static PPU_FORCEINLINE void http_find_fields_at(const char* buf, u32 len, u32 pos,
                                                const char** cl, const char** conn)
{
    if (pos + 3u >= len)
        return;
    if (http_ascii_lower((unsigned char)buf[pos + 1]) != 'o' ||
        http_ascii_lower((unsigned char)buf[pos + 2]) != 'n')
        return;
    const unsigned char c3 = http_ascii_lower((unsigned char)buf[pos + 3]);
    if (!*cl && c3 == 't' && pos + 15u <= len &&
        http_memcaseeq_lower(buf + pos, "content-length:", 15))
        *cl = buf + pos;
    if (!*conn && c3 == 'n' && pos + 11u <= len &&
        http_memcaseeq_lower(buf + pos, "connection:", 11))
        *conn = buf + pos;
}

/* Find the first case-insensitive "content-length:" and "connection:" in one
 * SIMD pass over the header block, preserving the substring-search semantics
 * of the old two full-buffer scans. */
static HTTP_NOINLINE void http_find_response_fields(const char* buf, u32 len,
                                      const char** cl_out, const char** conn_out)
{
    const char* cl = NULL;
    const char* conn = NULL;
    *cl_out = NULL;
    *conn_out = NULL;
    if (!buf || len < 11u)
        return;

    u32 i = 0;

#if defined(HTTP_X86_SIMD) && defined(__AVX2__)
    while (i + 34u <= len) {
        u32 mask = http_find_con_mask256(buf + i);
        while (mask) {
            const u32 pos = i + http_ctz32(mask);
            http_find_fields_at(buf, len, pos, &cl, &conn);
            if (cl && conn) {
                *cl_out = cl;
                *conn_out = conn;
                return;
            }
            mask &= mask - 1u;
        }
        i += 32u;
    }
#endif
#if defined(HTTP_X86_SIMD)
    while (i + 18u <= len) {
        u32 mask = http_find_con_mask128(buf + i);
        while (mask) {
            const u32 pos = i + http_ctz32(mask);
            http_find_fields_at(buf, len, pos, &cl, &conn);
            if (cl && conn) {
                *cl_out = cl;
                *conn_out = conn;
                return;
            }
            mask &= mask - 1u;
        }
        i += 16u;
    }
#endif
#if defined(HTTP_NEON)
    while (i + 18u <= len) {
        u32 mask = http_find_con_mask_neon(buf + i);
        while (mask) {
            const u32 pos = i + http_ctz32(mask);
            http_find_fields_at(buf, len, pos, &cl, &conn);
            if (cl && conn) {
                *cl_out = cl;
                *conn_out = conn;
                return;
            }
            mask &= mask - 1u;
        }
        i += 16u;
    }
#endif
    for (; i < len; i++) {
        unsigned char c = (unsigned char)buf[i];
        if (c != 'c' && c != 'C')
            continue;
        http_find_fields_at(buf, len, i, &cl, &conn);
        if (cl && conn)
            break;
    }
    *cl_out = cl;
    *conn_out = conn;
}

/* Cold status-line fallback for non-canonical numeric forms. */
static PPU_MEM_NOINLINE int http_parse_status_line_slow(const char* buf, u32 len,
                                                         s32* out_status)
{
    char tmp[64];
    const u32 n = len < 63u ? len : 63u;
    memcpy(tmp, buf, n);
    tmp[n] = '\0';
    int major = 0, minor = 0, status = 0;
    if (sscanf(tmp, "HTTP/%d.%d %d", &major, &minor, &status) < 3)
        return -1;
    *out_status = (s32)status;
    return 0;
}

/* Parse "HTTP/major.minor status" directly without sscanf or copying hdr_buf. */
static int http_parse_status_line(const char* buf, u32 len, s32* out_status)
{
    if (len < 9 || memcmp(buf, "HTTP/", 5) != 0)
        return -1;
    u32 p = 5;
    if (p >= len || (unsigned char)(buf[p] - '0') > 9u) return -1;
    while (p < len && (unsigned char)(buf[p] - '0') <= 9u) p++;
    if (p >= len || buf[p++] != '.') return -1;
    if (p >= len || (unsigned char)(buf[p] - '0') > 9u) return -1;
    while (p < len && (unsigned char)(buf[p] - '0') <= 9u) p++;
    while (p < len && (buf[p] == ' ' || buf[p] == '\t')) p++;
    if (p >= len || (unsigned char)(buf[p] - '0') > 9u)
        return http_parse_status_line_slow(buf, len, out_status);
    s32 status = 0;
    while (p < len && (unsigned char)(buf[p] - '0') <= 9u) {
        status = status * 10 + (buf[p] - '0');
        p++;
    }
    *out_status = status;
    return 0;
}

/* Cold decimal fallback for overflowing/non-numeric Content-Length values. */
static PPU_MEM_NOINLINE u64 http_parse_u64_slow(const char* p, const char* end)
{
    char tmp[64];
    size_t n = (size_t)(end - p);
    if (n > 63) n = 63;
    memcpy(tmp, p, n);
    tmp[n] = '\0';
    return (u64)strtoull(tmp, NULL, 10);
}

static u64 http_parse_u64_len(const char* p, const char* end)
{
    while (p < end && (*p == ' ' || *p == '\t')) p++;
    if (p < end && (unsigned char)(*p - '0') <= 9u) {
        u64 val = 0;
        const u64 max_div10 = (~(u64)0) / 10u;
        while (p < end && (unsigned char)(*p - '0') <= 9u) {
            u64 d = (u64)(*p - '0');
            if (val > max_div10 || (val == max_div10 && d > 5u))
                return http_parse_u64_slow(p, end);
            val = val * 10u + d;
            p++;
        }
        return val;
    }
    return http_parse_u64_slow(p, end);
}

/* Cold move of already-read body bytes out of the header buffer. */
static PPU_MEM_NOINLINE void http_stash_body_overflow(HttpTransSlot* t,
                                                       const char* hdr_end,
                                                       u32 leftover)
{
    t->body_overflow = (char*)malloc(leftover);
    if (t->body_overflow) {
        memcpy(t->body_overflow, hdr_end, leftover);
        t->body_overflow_len = leftover;
    }
}

/* Parse the response headers that have been accumulated in hdr_buf.
 * Extracts status code, Content-Length, Connection: close.
 * Returns 0 on success, -1 on parse failure. */
static HTTP_NOINLINE int http_parse_response_headers(HttpTransSlot* t, const char* hdr_end,
                                       int trace)
{
    u32 hdr_len = (u32)(hdr_end - t->hdr_buf);
    if (hdr_len >= HTTP_HDR_BUF_SIZE)
        hdr_len = HTTP_HDR_BUF_SIZE - 1;

    s32 status = 0;
    if (http_parse_status_line(t->hdr_buf, hdr_len, &status) != 0) {
        if (trace)
            http_trace_parse_status_failed();
        return -1;
    }
    t->status_code = status;
    if (trace)
        http_trace_response_status(status);

    const char* buf_end = t->hdr_buf + hdr_len;

    /* Content-Length and Connection: close. */
    const char* cl = NULL;
    const char* conn = NULL;
    http_find_response_fields(t->hdr_buf, hdr_len, &cl, &conn);

    t->content_length_known = 0;
    if (cl) {
        t->content_length = http_parse_u64_len(cl + 15, buf_end);
        t->content_length_known = 1;
        if (trace)
            http_trace_content_length(t->content_length);
    }

    t->conn_close = 0;
    if (conn) {
        conn += 11;
        while (conn < buf_end && *conn == ' ') conn++;
        if (http_memcasestr(conn, (u32)(buf_end - conn), "close", 5))
            t->conn_close = 1;
    }

    /* Store leftover body bytes */
    u32 total_in_buf = t->hdr_buf_len;
    u32 body_start   = (u32)(hdr_end - t->hdr_buf);
    u32 leftover     = total_in_buf - body_start;
    if (leftover > 0)
        http_stash_body_overflow(t, hdr_end, leftover);

    t->headers_parsed = 1;
    return 0;
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

s32 cellHttpInit(void* pool, u32 poolSize)
{
    if (PPU_MEM_UNLIKELY(http_trace_on()))
        http_trace_init(pool, poolSize);

    if (HTTP_LOAD_RLX32(&s_http_initialized))
        return CELL_HTTP_ERROR_ALREADY_INITIALIZED;

#ifdef _WIN32
    if (!HTTP_LOAD_RLX32(&s_wsa_initialized)) {
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            http_log_wsastartup_failed();
            return CELL_HTTP_ERROR_UNKNOWN;
        }
        HTTP_STORE_RLX32(&s_wsa_initialized, 1);
    }
#endif

    memset(s_clients, 0, sizeof(s_clients));
    memset(s_transactions, 0, sizeof(s_transactions));

    /* Ensure all sockets are marked invalid */
    for (u32 i = 0; i < CELL_HTTP_MAX_TRANSACTIONS; i++) {
        s_transactions[i].sock = HTTP_INVALID_SOCKET;
    }

    HTTP_STORE_RLX32(&s_http_initialized, 1);
    return CELL_OK;
}

s32 cellHttpEnd(void)
{
    if (PPU_MEM_UNLIKELY(http_trace_on()))
        http_trace_end();

    if (!HTTP_LOAD_RLX32(&s_http_initialized))
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    /* Close any open sockets */
    for (u32 i = 0; i < CELL_HTTP_MAX_TRANSACTIONS; i++) {
        if (HTTP_LOAD_RLX32(&s_transactions[i].in_use))
            http_close_slot_socket(&s_transactions[i]);
    }

    memset(s_clients, 0, sizeof(s_clients));
    memset(s_transactions, 0, sizeof(s_transactions));

    /* Re-invalidate sockets after memset */
    for (u32 i = 0; i < CELL_HTTP_MAX_TRANSACTIONS; i++) {
        s_transactions[i].sock = HTTP_INVALID_SOCKET;
    }

    HTTP_STORE_RLX32(&s_http_initialized, 0);

#ifdef _WIN32
    if (HTTP_LOAD_RLX32(&s_wsa_initialized)) {
        WSACleanup();
        HTTP_STORE_RLX32(&s_wsa_initialized, 0);
    }
#endif

    return CELL_OK;
}

s32 cellHttpCreateClient(CellHttpClientId* clientId)
{
    if (PPU_MEM_UNLIKELY(!HTTP_LOAD_RLX32(&s_http_initialized)))
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!clientId))
        return CELL_HTTP_ERROR_INVALID_PARAMETER;

    /* clientId is a raw GUEST effective address (the generic HLE adapter passes
     * r3 verbatim); translate it before writing or we fault on a host pointer. */
    CellHttpClientId* clientId_h = GUEST_PTR(clientId, CellHttpClientId*);

    for (u32 i = 0; i < CELL_HTTP_MAX_CLIENTS; i++) {
        if (!HTTP_LOAD_RLX32(&s_clients[i].in_use)) {
            s_clients[i].resolve_timeout = 30000000; /* 30s default */
            s_clients[i].connect_timeout = 30000000;
            s_clients[i].send_timeout    = 120000000;
            s_clients[i].recv_timeout    = 120000000;
            HTTP_STORE_RLX32(&s_clients[i].in_use, 1);
            *clientId_h = i;
            if (PPU_MEM_UNLIKELY(http_trace_on()))
                http_trace_create_client(i);
            return CELL_OK;
        }
    }

    return CELL_HTTP_ERROR_NO_MEMORY;
}

s32 cellHttpDestroyClient(CellHttpClientId clientId)
{
    if (PPU_MEM_UNLIKELY(!HTTP_LOAD_RLX32(&s_http_initialized)))
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (!http_client_active(clientId))
        return CELL_HTTP_ERROR_NOT_FOUND;

    /* Destroy all transactions belonging to this client */
    for (u32 i = 0; i < CELL_HTTP_MAX_TRANSACTIONS; i++) {
        if (HTTP_LOAD_RLX32(&s_transactions[i].in_use) &&
            s_transactions[i].client == clientId) {
            http_close_slot_socket(&s_transactions[i]);
            HTTP_STORE_RLX32(&s_transactions[i].in_use, 0);
        }
    }

    HTTP_STORE_RLX32(&s_clients[clientId].in_use, 0);
    if (PPU_MEM_UNLIKELY(http_trace_on()))
        http_trace_destroy_client(clientId);
    return CELL_OK;
}

s32 cellHttpCreateTransaction(CellHttpTransId* transId, CellHttpClientId clientId,
                              const char* method, const CellHttpUri* uri)
{
    if (PPU_MEM_UNLIKELY(!HTTP_LOAD_RLX32(&s_http_initialized)))
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!method || !uri || !transId))
        return CELL_HTTP_ERROR_INVALID_PARAMETER;

    /* CellHttpUri is { const char* scheme, hostname, path, username,
     * password; u32 port; } -- five 4-byte EAs then the port, twenty bytes
     * to the guest against forty to us, so nothing but scheme lines up if
     * you cast. Pull each field out by guest offset. */
    u32 uri_ea = (u32)(uintptr_t)uri;
    u32 ea_scheme   = vm_read32(uri_ea +  0);
    u32 ea_hostname = vm_read32(uri_ea +  4);
    u32 ea_path     = vm_read32(uri_ea +  8);
    u32 uri_port    = vm_read32(uri_ea + 20);
    const char* uri_scheme   = ea_scheme   ? (const char*)(vm_base + ea_scheme)   : NULL;
    const char* uri_hostname = ea_hostname ? (const char*)(vm_base + ea_hostname) : NULL;
    const char* uri_path     = ea_path     ? (const char*)(vm_base + ea_path)     : NULL;
    method = GUEST_PTR(method, const char*);

    if (!http_client_active(clientId))
        return CELL_HTTP_ERROR_NOT_FOUND;

    for (u32 i = 0; i < CELL_HTTP_MAX_TRANSACTIONS; i++) {
        if (!HTTP_LOAD_RLX32(&s_transactions[i].in_use)) {
            HttpTransSlot* t = &s_transactions[i];

            t->client                     = clientId;
            t->status_code                = 0;
            t->content_length             = 0;
            t->content_length_known       = 0;
            t->request_content_length     = 0;
            t->request_content_length_set = 0;
            t->aborted                    = 0;
            t->custom_header_count        = 0;
            t->sock                       = HTTP_INVALID_SOCKET;
            t->headers_parsed             = 0;
            t->body_received              = 0;
            t->conn_close                 = 0;
            t->eof_reached                = 0;
            t->hdr_buf_len                = 0;
            t->body_overflow              = NULL;
            t->body_overflow_len          = 0;

            http_copy_cstr(t->method, sizeof(t->method), method);
            http_copy_cstr(t->hostname, sizeof(t->hostname),
                           uri_hostname ? uri_hostname : "unknown");
            http_copy_cstr(t->path, sizeof(t->path),
                           uri_path ? uri_path : "/");
            t->port = uri_port ? uri_port : 80;

            size_t upos = 0;
            upos = http_buf_append_cstr(t->url, sizeof(t->url), upos,
                                        uri_scheme ? uri_scheme : "http");
            upos = http_buf_append_bytes(t->url, sizeof(t->url), upos, "://", 3);
            upos = http_buf_append_cstr(t->url, sizeof(t->url), upos, t->hostname);
            upos = http_buf_append_bytes(t->url, sizeof(t->url), upos, ":", 1);
            upos = http_buf_append_u32(t->url, sizeof(t->url), upos, t->port);
            upos = http_buf_append_cstr(t->url, sizeof(t->url), upos, t->path);
            t->url[upos] = '\0';

            HTTP_STORE_RLX32(&t->in_use, 1);
            vm_write32((u32)(uintptr_t)transId, (u32)i);
            if (PPU_MEM_UNLIKELY(http_trace_on()))
                http_trace_create_transaction(clientId, method, t->url, i);
            return CELL_OK;
        }
    }

    return CELL_HTTP_ERROR_NO_MEMORY;
}

s32 cellHttpDestroyTransaction(CellHttpTransId transId)
{
    if (PPU_MEM_UNLIKELY(!HTTP_LOAD_RLX32(&s_http_initialized)))
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    HttpTransSlot* t = http_trans_lookup(transId);
    if (!t)
        return CELL_HTTP_ERROR_NOT_FOUND;

    http_close_slot_socket(t);
    HTTP_STORE_RLX32(&t->in_use, 0);
    if (PPU_MEM_UNLIKELY(http_trace_on()))
        http_trace_destroy_transaction(transId);
    return CELL_OK;
}

s32 cellHttpSendRequest(CellHttpTransId transId, const void* buf, u32 size,
                        u32* sent)
{
    if (PPU_MEM_UNLIKELY(!HTTP_LOAD_RLX32(&s_http_initialized)))
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    HttpTransSlot* t = http_trans_lookup(transId);
    if (!t)
        return CELL_HTTP_ERROR_NOT_FOUND;

    const int trace = PPU_MEM_UNLIKELY(http_trace_on());
    if (PPU_MEM_UNLIKELY(HTTP_LOAD_RLX32(&t->aborted))) {
        if (trace)
            http_trace_send_aborted(transId);
        return CELL_HTTP_ERROR_ABORTED;
    }

    if (trace)
        http_trace_send_request(transId, t->method, t->url, size);

    /* Close any previously open socket (re-send scenario) */
    http_close_slot_socket(t);

    /* ---- Resolve hostname ---- */
    char port_str[16];
    size_t plen = http_buf_append_u64(port_str, sizeof(port_str), 0, t->port);
    port_str[plen] = '\0';

    static const struct addrinfo s_http_hints = {
        .ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM,
        .ai_protocol = IPPROTO_TCP
    };
    struct addrinfo* result = NULL;
    int gai = getaddrinfo(t->hostname, port_str, &s_http_hints, &result);
    if (gai != 0 || !result) {
        if (trace)
            http_trace_getaddrinfo_failed(t->hostname, gai);
        if (result) freeaddrinfo(result);
        if (sent) vm_write32((u32)(uintptr_t)sent, (u32)0);
        return CELL_HTTP_ERROR_CONNECTION_FAILED;
    }

    /* ---- Create socket and connect ---- */
    http_socket_t sock = socket(result->ai_family, result->ai_socktype,
                                result->ai_protocol);
    if (sock == HTTP_INVALID_SOCKET) {
        if (trace)
            http_trace_socket_failed();
        freeaddrinfo(result);
        if (sent) vm_write32((u32)(uintptr_t)sent, (u32)0);
        return CELL_HTTP_ERROR_CONNECTION_FAILED;
    }

    /* Apply timeouts from the owning client */
    HttpClientSlot* c = &s_clients[t->client];
    http_apply_timeout(sock, 1, c->send_timeout);
    http_apply_timeout(sock, 0, c->recv_timeout);

    if (connect(sock, result->ai_addr, (int)result->ai_addrlen) != 0) {
        if (trace)
            http_trace_connect_failed(t->hostname, t->port);
        http_closesocket(sock);
        freeaddrinfo(result);
        if (sent) vm_write32((u32)(uintptr_t)sent, (u32)0);
        return CELL_HTTP_ERROR_CONNECTION_FAILED;
    }

    freeaddrinfo(result);
    if (trace)
        http_trace_connected(t->hostname, t->port);

    /* ---- Format HTTP request ---- */
    char req_buf[4096];
    size_t rpos = 0;
    rpos = http_buf_append_cstr(req_buf, sizeof(req_buf), rpos, t->method);
    rpos = http_buf_append_bytes(req_buf, sizeof(req_buf), rpos, " ", 1);
    rpos = http_buf_append_cstr(req_buf, sizeof(req_buf), rpos, t->path);
    rpos = http_buf_append_bytes(req_buf, sizeof(req_buf), rpos, " HTTP/1.1\r\nHost: ", 17);
    rpos = http_buf_append_cstr(req_buf, sizeof(req_buf), rpos, t->hostname);
    rpos = http_buf_append_bytes(req_buf, sizeof(req_buf), rpos, "\r\n", 2);

    /* Content-Length header if body provided or explicitly set */
    if (size > 0) {
        rpos = http_buf_append_bytes(req_buf, sizeof(req_buf), rpos, "Content-Length: ", 16);
        rpos = http_buf_append_u64(req_buf, sizeof(req_buf), rpos, size);
        rpos = http_buf_append_bytes(req_buf, sizeof(req_buf), rpos, "\r\n", 2);
    } else if (t->request_content_length_set) {
        rpos = http_buf_append_bytes(req_buf, sizeof(req_buf), rpos, "Content-Length: ", 16);
        rpos = http_buf_append_u64(req_buf, sizeof(req_buf), rpos, t->request_content_length);
        rpos = http_buf_append_bytes(req_buf, sizeof(req_buf), rpos, "\r\n", 2);
    }

    /* Append custom headers */
    for (u32 i = 0; i < t->custom_header_count; i++) {
        rpos = http_buf_append_cstr(req_buf, sizeof(req_buf), rpos, t->custom_headers[i].name);
        rpos = http_buf_append_bytes(req_buf, sizeof(req_buf), rpos, ": ", 2);
        rpos = http_buf_append_cstr(req_buf, sizeof(req_buf), rpos, t->custom_headers[i].value);
        rpos = http_buf_append_bytes(req_buf, sizeof(req_buf), rpos, "\r\n", 2);
    }

    /* End of headers */
    rpos = http_buf_append_bytes(req_buf, sizeof(req_buf), rpos, "\r\n", 2);
    req_buf[rpos] = '\0';
    int req_len = (int)rpos;

    /* ---- Send header ---- */
    if (http_send_all(sock, req_buf, (u32)req_len) != 0) {
        if (trace)
            http_trace_send_headers_failed();
        http_closesocket(sock);
        if (sent) vm_write32((u32)(uintptr_t)sent, (u32)0);
        return CELL_HTTP_ERROR_SEND_FAILED;
    }

    /* ---- Send body if provided ---- */
    if (buf && size > 0) {
        if (http_send_all(sock, (const char*)buf, size) != 0) {
            if (trace)
                http_trace_send_body_failed();
            http_closesocket(sock);
            if (sent) vm_write32((u32)(uintptr_t)sent, (u32)0);
            return CELL_HTTP_ERROR_SEND_FAILED;
        }
    }

    if (trace)
        http_trace_request_sent(req_len, size);

    /* Store socket for recv */
    t->sock           = sock;
    t->headers_parsed = 0;
    t->body_received  = 0;
    t->hdr_buf_len    = 0;
    t->eof_reached    = 0;
    t->body_overflow  = NULL;
    t->body_overflow_len = 0;

    if (sent)
        vm_write32((u32)(uintptr_t)sent, (u32)size);

    return CELL_OK;
}

s32 cellHttpRecvResponse(CellHttpTransId transId, void* buf, u32 size,
                         u32* received)
{
    if (PPU_MEM_UNLIKELY(!HTTP_LOAD_RLX32(&s_http_initialized)))
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    HttpTransSlot* t = http_trans_lookup(transId);
    if (!t)
        return CELL_HTTP_ERROR_NOT_FOUND;

    if (PPU_MEM_UNLIKELY(HTTP_LOAD_RLX32(&t->aborted))) {
        if (PPU_MEM_UNLIKELY(http_trace_on()))
            http_trace_recv_aborted(transId);
        if (received) vm_write32((u32)(uintptr_t)received, (u32)0);
        return CELL_HTTP_ERROR_ABORTED;
    }

    if (PPU_MEM_UNLIKELY(t->sock == HTTP_INVALID_SOCKET)) {
        if (PPU_MEM_UNLIKELY(http_trace_on()))
            http_trace_recv_no_socket(transId);
        if (received) vm_write32((u32)(uintptr_t)received, (u32)0);
        return CELL_HTTP_ERROR_CONNECTION_FAILED;
    }

    /* ---- Parse response headers on first call ---- */
    if (!t->headers_parsed) {
        const int trace = PPU_MEM_UNLIKELY(http_trace_on());
        if (trace)
            http_trace_recv_headers(transId);

        /* Read until we find \r\n\r\n (incremental scan avoids O(N^2) rescans). */
        while (t->hdr_buf_len < HTTP_HDR_BUF_SIZE - 1) {
            u32 prev_len = t->hdr_buf_len;
            int n = recv(t->sock, t->hdr_buf + prev_len,
                         (int)(HTTP_HDR_BUF_SIZE - 1 - prev_len), 0);
            if (n <= 0) {
                if (trace)
                    http_trace_recv_header_failed(n);
                return http_recv_fail_close(t, received);
            }
            t->hdr_buf_len = prev_len + (u32)n;

            u32 scan_off = (prev_len >= 3u) ? (prev_len - 3u) : 0u;
            const char* hdr_end = http_find_header_end(t->hdr_buf + scan_off,
                                                       t->hdr_buf_len - scan_off);
            if (hdr_end) {
                if (http_parse_response_headers(t, hdr_end, trace) != 0)
                    return http_recv_fail_close(t, received);
                break;
            }
        }

        if (!t->headers_parsed) {
            if (trace)
                http_trace_header_overflow();
            return http_recv_fail_close(t, received);
        }
    }

    /* ---- Return body data ---- */
    /* Idle poll: no buffer, complete content-length body, or peer EOF all
     * mean no data this call. Check them together to share one exit path. */
    if (!buf || size == 0 ||
        (t->content_length_known && t->body_received >= t->content_length) ||
        t->eof_reached) {
        if (received) vm_write32((u32)(uintptr_t)received, (u32)0);
        return CELL_OK;
    }

    u32 filled = 0;

    /* First drain any leftover body bytes from the header read */
    if (t->body_overflow && t->body_overflow_len > 0) {
        u32 copy = t->body_overflow_len;
        if (copy > size)
            copy = size;
        void* dst = GUEST_PTR(buf, void*);
        if (dst) memcpy(dst, t->body_overflow, copy);
        filled += copy;
        t->body_received += copy;

        if (copy < t->body_overflow_len) {
            /* Still have overflow remaining */
            u32 remain = t->body_overflow_len - copy;
            memmove(t->body_overflow, t->body_overflow + copy, remain);
            t->body_overflow_len = remain;
        } else {
            free(t->body_overflow);
            t->body_overflow = NULL;
            t->body_overflow_len = 0;
        }
    }

    /* Read more from socket if caller wants more. Cache content-length state
     * locally; it only changes on peer EOF, which breaks out of the loop. */
    u32 body_rec = t->body_received;
    int cl_known = t->content_length_known;
    u64 clen = t->content_length;
    while (filled < size) {
        /* If content-length known, don't read past it */
        u32 want = size - filled;
        if (cl_known) {
            const u64 remaining = clen - body_rec;
            if (remaining == 0)
                break;
            if (want > remaining)
                want = (u32)remaining;
        }

        if (want == 0)
            break;

        int n = recv(t->sock, (char*)buf + filled, (int)want, 0);
        if (n < 0) {
            /* Error - if we already have some data, return it */
            if (filled > 0)
                break;
            return http_recv_body_failed(received);
        }
        if (n == 0) {
            /* Connection closed by peer */
            t->eof_reached = 1;
            if (!cl_known) {
                /* For Connection: close responses, EOF is normal end */
                clen = body_rec;
                cl_known = 1;
                t->content_length = clen;
                t->content_length_known = 1;
            }
            break;
        }

        filled += (u32)n;
        body_rec += (u32)n;
    }
    t->body_received = body_rec;

    if (received)
        vm_write32((u32)(uintptr_t)received, (u32)filled);

    return CELL_OK;
}

s32 cellHttpGetResponseContentLength(CellHttpTransId transId, u64* length)
{
    if (PPU_MEM_UNLIKELY(!HTTP_LOAD_RLX32(&s_http_initialized)))
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    HttpTransSlot* t = http_trans_lookup(transId);
    if (!t)
        return CELL_HTTP_ERROR_NOT_FOUND;

    if (PPU_MEM_UNLIKELY(!length))
        return CELL_HTTP_ERROR_INVALID_PARAMETER;

    vm_write64((u32)(uintptr_t)length, (u64)t->content_length);
    return CELL_OK;
}

s32 cellHttpGetStatusCode(CellHttpTransId transId, s32* code)
{
    if (PPU_MEM_UNLIKELY(!HTTP_LOAD_RLX32(&s_http_initialized)))
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    HttpTransSlot* t = http_trans_lookup(transId);
    if (!t)
        return CELL_HTTP_ERROR_NOT_FOUND;

    if (PPU_MEM_UNLIKELY(!code))
        return CELL_HTTP_ERROR_INVALID_PARAMETER;

    vm_write32((u32)(uintptr_t)code, (u32)t->status_code);
    return CELL_OK;
}

s32 cellHttpSetResolveTimeOut(CellHttpTransId transId, u32 usec)
{
    if (PPU_MEM_UNLIKELY(!HTTP_LOAD_RLX32(&s_http_initialized)))
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    HttpTransSlot* t = http_trans_lookup(transId);
    if (!t)
        return CELL_HTTP_ERROR_NOT_FOUND;

    HttpClientSlot* c = &s_clients[t->client];
    c->resolve_timeout = usec;
    if (PPU_MEM_UNLIKELY(http_trace_on()))
        http_trace_set_resolve_timeout(transId, usec);
    return CELL_OK;
}

s32 cellHttpSetConnectTimeOut(CellHttpTransId transId, u32 usec)
{
    if (PPU_MEM_UNLIKELY(!HTTP_LOAD_RLX32(&s_http_initialized)))
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    HttpTransSlot* t = http_trans_lookup(transId);
    if (!t)
        return CELL_HTTP_ERROR_NOT_FOUND;

    HttpClientSlot* c = &s_clients[t->client];
    c->connect_timeout = usec;
    if (PPU_MEM_UNLIKELY(http_trace_on()))
        http_trace_set_connect_timeout(transId, usec);
    return CELL_OK;
}

s32 cellHttpSetSendTimeOut(CellHttpTransId transId, u32 usec)
{
    if (PPU_MEM_UNLIKELY(!HTTP_LOAD_RLX32(&s_http_initialized)))
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    HttpTransSlot* t = http_trans_lookup(transId);
    if (!t)
        return CELL_HTTP_ERROR_NOT_FOUND;

    HttpClientSlot* c = &s_clients[t->client];
    c->send_timeout = usec;

    /* Apply immediately if socket is already open */
    if (t->sock != HTTP_INVALID_SOCKET)
        http_apply_timeout(t->sock, 1, usec);

    if (PPU_MEM_UNLIKELY(http_trace_on()))
        http_trace_set_send_timeout(transId, usec);
    return CELL_OK;
}

s32 cellHttpSetRecvTimeOut(CellHttpTransId transId, u32 usec)
{
    if (PPU_MEM_UNLIKELY(!HTTP_LOAD_RLX32(&s_http_initialized)))
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    HttpTransSlot* t = http_trans_lookup(transId);
    if (!t)
        return CELL_HTTP_ERROR_NOT_FOUND;

    HttpClientSlot* c = &s_clients[t->client];
    c->recv_timeout = usec;

    /* Apply immediately if socket is already open */
    if (t->sock != HTTP_INVALID_SOCKET)
        http_apply_timeout(t->sock, 0, usec);

    if (PPU_MEM_UNLIKELY(http_trace_on()))
        http_trace_set_recv_timeout(transId, usec);
    return CELL_OK;
}

s32 cellHttpSetRequestContentLength(CellHttpTransId transId, u64 length)
{
    if (PPU_MEM_UNLIKELY(!HTTP_LOAD_RLX32(&s_http_initialized)))
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    HttpTransSlot* t = http_trans_lookup(transId);
    if (!t)
        return CELL_HTTP_ERROR_NOT_FOUND;

    t->request_content_length     = length;
    t->request_content_length_set = 1;
    if (PPU_MEM_UNLIKELY(http_trace_on()))
        http_trace_set_request_content_length(transId, length);
    return CELL_OK;
}

s32 cellHttpAddRequestHeader(CellHttpTransId transId, const char* name,
                             const char* value)
{
    if (PPU_MEM_UNLIKELY(!HTTP_LOAD_RLX32(&s_http_initialized)))
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    HttpTransSlot* t = http_trans_lookup(transId);
    if (!t)
        return CELL_HTTP_ERROR_NOT_FOUND;

    if (PPU_MEM_UNLIKELY(!name || !value))
        return CELL_HTTP_ERROR_INVALID_PARAMETER;

    if (t->custom_header_count >= CELL_HTTP_MAX_CUSTOM_HEADERS) {
        if (PPU_MEM_UNLIKELY(http_trace_on()))
            http_trace_add_header_too_many();
        return CELL_HTTP_ERROR_NO_BUFFER;
    }

    HttpCustomHeader* h = &t->custom_headers[t->custom_header_count];
    const char* hname = GUEST_PTR(name, const char*);
    const char* hval  = GUEST_PTR(value, const char*);
    if (!hname || !hval)
        return CELL_HTTP_ERROR_INVALID_PARAMETER;
    http_copy_cstr(h->name, sizeof(h->name), hname);
    http_copy_cstr(h->value, sizeof(h->value), hval);
    t->custom_header_count++;

    if (PPU_MEM_UNLIKELY(http_trace_on()))
        http_trace_add_header(transId, h->name, h->value);
    return CELL_OK;
}

s32 cellHttpAbortTransaction(CellHttpTransId transId)
{
    if (PPU_MEM_UNLIKELY(!HTTP_LOAD_RLX32(&s_http_initialized)))
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    HttpTransSlot* t = http_trans_lookup(transId);
    if (!t)
        return CELL_HTTP_ERROR_NOT_FOUND;

    HTTP_STORE_RLX32(&t->aborted, 1);
    http_close_slot_socket(t);
    if (PPU_MEM_UNLIKELY(http_trace_on()))
        http_trace_abort_transaction(transId);
    return CELL_OK;
}
