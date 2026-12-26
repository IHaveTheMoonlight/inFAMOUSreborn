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

#if (defined(_M_X64) || defined(__x86_64__)) && (defined(__AVX2__) || defined(__SSE4_1__))
  #include <immintrin.h>
  #if defined(_MSC_VER)
    #include <intrin.h>
    static inline u32 http_ctz32(u32 x) { unsigned long i = 0; _BitScanForward(&i, x); return (u32)i; }
  #else
    static inline u32 http_ctz32(u32 x) { return (u32)__builtin_ctz(x); }
  #endif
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

/* ---------------------------------------------------------------------------
 * Helpers
 * -----------------------------------------------------------------------*/

/* Apply a timeout (in microseconds) to the transaction's socket. */
static void http_apply_timeout(http_socket_t sock, int send, u32 usec)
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
static size_t http_buf_append_bytes(char* dst, size_t cap, size_t pos, const char* s, size_t n)
{
    if (pos + 1 >= cap) return pos;
    size_t avail = cap - 1 - pos;
    if (n > avail) n = avail;
    memcpy(dst + pos, s, n);
    return pos + n;
}

static size_t http_buf_append_cstr(char* dst, size_t cap, size_t pos, const char* s)
{
    return s ? http_buf_append_bytes(dst, cap, pos, s, strlen(s)) : pos;
}

static size_t http_buf_append_u64(char* dst, size_t cap, size_t pos, u64 v)
{
    char tmp[24];
    size_t i = sizeof(tmp);
    do {
        tmp[--i] = (char)('0' + (v % 10u));
        v /= 10u;
    } while (v != 0u);
    return http_buf_append_bytes(dst, cap, pos, tmp + i, sizeof(tmp) - i);
}

/* Find "\r\n\r\n" in a buffer, return pointer to start of body or NULL. */
static const char* http_find_header_end(const char* buf, u32 len)
{
    if (len < 4)
        return NULL;
    const u32 limit = len - 3;
    u32 i = 0;

#if (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX2__)
    const __m256i cr256 = _mm256_set1_epi8('\r');
    while (i + 32 <= limit) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(buf + i));
        u32 mask = (u32)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, cr256));
        while (mask) {
            u32 pos = i + http_ctz32(mask);
            if (buf[pos + 1] == '\n' && buf[pos + 2] == '\r' && buf[pos + 3] == '\n')
                return buf + pos + 4;
            mask &= mask - 1u;
        }
        i += 32;
    }
#endif
#if (defined(_M_X64) || defined(__x86_64__)) && (defined(__AVX2__) || defined(__SSE4_1__))
    const __m128i cr128 = _mm_set1_epi8('\r');
    while (i + 16 <= limit) {
        __m128i v = _mm_loadu_si128((const __m128i*)(buf + i));
        u32 mask = (u32)_mm_movemask_epi8(_mm_cmpeq_epi8(v, cr128));
        while (mask) {
            u32 pos = i + http_ctz32(mask);
            if (buf[pos + 1] == '\n' && buf[pos + 2] == '\r' && buf[pos + 3] == '\n')
                return buf + pos + 4;
            mask &= mask - 1u;
        }
        i += 16;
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

static inline unsigned char http_ascii_lower(unsigned char c)
{
    return (c >= 'A' && c <= 'Z') ? (unsigned char)(c + 32) : c;
}

/* Length-bounded case-insensitive substring search (no NUL terminator needed). */
static const char* http_memcasestr(const char* hay, u32 hay_len,
                                   const char* needle, u32 needle_len)
{
    if (!hay || !needle) return NULL;
    if (needle_len == 0) return hay;
    if (hay_len < needle_len) return NULL;

    const u32 limit = hay_len - needle_len + 1u;
    const unsigned char f0_lo = http_ascii_lower((unsigned char)needle[0]);
    const unsigned char f0_hi = (f0_lo >= 'a' && f0_lo <= 'z') ? (unsigned char)(f0_lo - 32) : f0_lo;
    u32 i = 0;

#if (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX2__)
    const __m256i v_lo = _mm256_set1_epi8((char)f0_lo);
    const __m256i v_hi = _mm256_set1_epi8((char)f0_hi);
    while (i + 32 <= limit) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(hay + i));
        __m256i eq = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_lo),
                                     _mm256_cmpeq_epi8(v, v_hi));
        u32 mask = (u32)_mm256_movemask_epi8(eq);
        while (mask) {
            u32 pos = i + http_ctz32(mask);
            u32 k = 1u;
            for (; k < needle_len; k++) {
                if (http_ascii_lower((unsigned char)hay[pos + k]) !=
                    http_ascii_lower((unsigned char)needle[k]))
                    break;
            }
            if (k == needle_len) return hay + pos;
            mask &= mask - 1u;
        }
        i += 32;
    }
#elif (defined(_M_X64) || defined(__x86_64__)) && defined(__SSE4_1__)
    const __m128i v_lo = _mm_set1_epi8((char)f0_lo);
    const __m128i v_hi = _mm_set1_epi8((char)f0_hi);
    while (i + 16 <= limit) {
        __m128i v = _mm_loadu_si128((const __m128i*)(hay + i));
        __m128i eq = _mm_or_si128(_mm_cmpeq_epi8(v, v_lo),
                                  _mm_cmpeq_epi8(v, v_hi));
        u32 mask = (u32)_mm_movemask_epi8(eq);
        while (mask) {
            u32 pos = i + http_ctz32(mask);
            u32 k = 1u;
            for (; k < needle_len; k++) {
                if (http_ascii_lower((unsigned char)hay[pos + k]) !=
                    http_ascii_lower((unsigned char)needle[k]))
                    break;
            }
            if (k == needle_len) return hay + pos;
            mask &= mask - 1u;
        }
        i += 16;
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
    if (p >= len || (unsigned char)(buf[p] - '0') > 9u) {
        char tmp[64];
        u32 n = len < 63u ? len : 63u;
        memcpy(tmp, buf, n);
        tmp[n] = '\0';
        int major = 0, minor = 0, status = 0;
        if (sscanf(tmp, "HTTP/%d.%d %d", &major, &minor, &status) < 3) return -1;
        *out_status = (s32)status;
        return 0;
    }
    s32 status = 0;
    while (p < len && (unsigned char)(buf[p] - '0') <= 9u) {
        status = status * 10 + (buf[p] - '0');
        p++;
    }
    *out_status = status;
    return 0;
}

static u64 http_parse_u64_len(const char* p, const char* end)
{
    while (p < end && (*p == ' ' || *p == '\t')) p++;
    if (p < end && (unsigned char)(*p - '0') <= 9u) {
        u64 val = 0;
        const u64 max_div10 = (~(u64)0) / 10u;
        while (p < end && (unsigned char)(*p - '0') <= 9u) {
            u64 d = (u64)(*p - '0');
            if (val > max_div10 || (val == max_div10 && d > 5u)) {
                char tmp[64];
                size_t n = (size_t)(end - p);
                if (n > 63) n = 63;
                memcpy(tmp, p, n); tmp[n] = '\0';
                return (u64)strtoull(tmp, NULL, 10);
            }
            val = val * 10u + d;
            p++;
        }
        return val;
    }
    char tmp[64];
    size_t n = (size_t)(end - p);
    if (n > 63) n = 63;
    memcpy(tmp, p, n);
    tmp[n] = '\0';
    return (u64)strtoull(tmp, NULL, 10);
}

/* Parse the response headers that have been accumulated in hdr_buf.
 * Extracts status code, Content-Length, Connection: close.
 * Returns 0 on success, -1 on parse failure. */
static int http_parse_response_headers(HttpTransSlot* t, const char* hdr_end)
{
    u32 hdr_len = (u32)(hdr_end - t->hdr_buf);
    if (hdr_len >= HTTP_HDR_BUF_SIZE)
        hdr_len = HTTP_HDR_BUF_SIZE - 1;

    s32 status = 0;
    if (http_parse_status_line(t->hdr_buf, hdr_len, &status) != 0) {
        printf("[cellHttp]   Failed to parse status line\n");
        return -1;
    }
    t->status_code = status;
    printf("[cellHttp]   Response status: %d\n", status);

    const char* buf_end = t->hdr_buf + hdr_len;

    /* Content-Length */
    t->content_length_known = 0;
    const char* cl = http_memcasestr(t->hdr_buf, hdr_len, "content-length:", 15);
    if (cl) {
        t->content_length = http_parse_u64_len(cl + 15, buf_end);
        t->content_length_known = 1;
        printf("[cellHttp]   Content-Length: %llu\n",
               (unsigned long long)t->content_length);
    }

    /* Connection: close */
    t->conn_close = 0;
    const char* conn = http_memcasestr(t->hdr_buf, hdr_len, "connection:", 11);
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
    if (leftover > 0) {
        t->body_overflow = (char*)malloc(leftover);
        if (t->body_overflow) {
            memcpy(t->body_overflow, hdr_end, leftover);
            t->body_overflow_len = leftover;
        }
    }

    t->headers_parsed = 1;
    return 0;
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

s32 cellHttpInit(void* pool, u32 poolSize)
{
    printf("[cellHttp] Init(pool=%p, poolSize=%u)\n", pool, poolSize);

    if (s_http_initialized)
        return CELL_HTTP_ERROR_ALREADY_INITIALIZED;

#ifdef _WIN32
    if (!s_wsa_initialized) {
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            printf("[cellHttp] WSAStartup failed\n");
            return CELL_HTTP_ERROR_UNKNOWN;
        }
        s_wsa_initialized = 1;
    }
#endif

    memset(s_clients, 0, sizeof(s_clients));
    memset(s_transactions, 0, sizeof(s_transactions));

    /* Ensure all sockets are marked invalid */
    for (u32 i = 0; i < CELL_HTTP_MAX_TRANSACTIONS; i++) {
        s_transactions[i].sock = HTTP_INVALID_SOCKET;
    }

    s_http_initialized = 1;
    return CELL_OK;
}

s32 cellHttpEnd(void)
{
    printf("[cellHttp] End()\n");

    if (!s_http_initialized)
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    /* Close any open sockets */
    for (u32 i = 0; i < CELL_HTTP_MAX_TRANSACTIONS; i++) {
        if (s_transactions[i].in_use)
            http_close_slot_socket(&s_transactions[i]);
    }

    memset(s_clients, 0, sizeof(s_clients));
    memset(s_transactions, 0, sizeof(s_transactions));

    /* Re-invalidate sockets after memset */
    for (u32 i = 0; i < CELL_HTTP_MAX_TRANSACTIONS; i++) {
        s_transactions[i].sock = HTTP_INVALID_SOCKET;
    }

    s_http_initialized = 0;

#ifdef _WIN32
    if (s_wsa_initialized) {
        WSACleanup();
        s_wsa_initialized = 0;
    }
#endif

    return CELL_OK;
}

s32 cellHttpCreateClient(CellHttpClientId* clientId)
{
    if (!s_http_initialized)
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (!clientId)
        return CELL_HTTP_ERROR_INVALID_PARAMETER;

    /* clientId is a raw GUEST effective address (the generic HLE adapter passes
     * r3 verbatim); translate it before writing or we fault on a host pointer. */
    CellHttpClientId* clientId_h = GUEST_PTR(clientId, CellHttpClientId*);

    for (u32 i = 0; i < CELL_HTTP_MAX_CLIENTS; i++) {
        if (!s_clients[i].in_use) {
            s_clients[i].in_use = 1;
            s_clients[i].resolve_timeout = 30000000; /* 30s default */
            s_clients[i].connect_timeout = 30000000;
            s_clients[i].send_timeout    = 120000000;
            s_clients[i].recv_timeout    = 120000000;
            *clientId_h = i;
            printf("[cellHttp] CreateClient(id=%u)\n", i);
            return CELL_OK;
        }
    }

    return CELL_HTTP_ERROR_NO_MEMORY;
}

s32 cellHttpDestroyClient(CellHttpClientId clientId)
{
    if (!s_http_initialized)
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (clientId >= CELL_HTTP_MAX_CLIENTS || !s_clients[clientId].in_use)
        return CELL_HTTP_ERROR_NOT_FOUND;

    /* Destroy all transactions belonging to this client */
    for (u32 i = 0; i < CELL_HTTP_MAX_TRANSACTIONS; i++) {
        if (s_transactions[i].in_use && s_transactions[i].client == clientId) {
            http_close_slot_socket(&s_transactions[i]);
            s_transactions[i].in_use = 0;
        }
    }

    s_clients[clientId].in_use = 0;
    printf("[cellHttp] DestroyClient(id=%u)\n", clientId);
    return CELL_OK;
}

s32 cellHttpCreateTransaction(CellHttpTransId* transId, CellHttpClientId clientId,
                              const char* method, const CellHttpUri* uri)
{
    if (!s_http_initialized)
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (!method || !uri || !transId)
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

    if (clientId >= CELL_HTTP_MAX_CLIENTS || !s_clients[clientId].in_use)
        return CELL_HTTP_ERROR_NOT_FOUND;

    for (u32 i = 0; i < CELL_HTTP_MAX_TRANSACTIONS; i++) {
        if (!s_transactions[i].in_use) {
            HttpTransSlot* t = &s_transactions[i];

            t->in_use                     = 1;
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
            upos = http_buf_append_u64(t->url, sizeof(t->url), upos, t->port);
            upos = http_buf_append_cstr(t->url, sizeof(t->url), upos, t->path);
            t->url[upos] = '\0';

            vm_write32((u32)(uintptr_t)transId, (u32)i);
            printf("[cellHttp] CreateTransaction(client=%u, %s %s) -> trans=%u\n",
                   clientId, method ? method : "(null)", t->url, i);
            return CELL_OK;
        }
    }

    return CELL_HTTP_ERROR_NO_MEMORY;
}

s32 cellHttpDestroyTransaction(CellHttpTransId transId)
{
    if (!s_http_initialized)
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (transId >= CELL_HTTP_MAX_TRANSACTIONS || !s_transactions[transId].in_use)
        return CELL_HTTP_ERROR_NOT_FOUND;

    http_close_slot_socket(&s_transactions[transId]);
    s_transactions[transId].in_use = 0;
    printf("[cellHttp] DestroyTransaction(trans=%u)\n", transId);
    return CELL_OK;
}

s32 cellHttpSendRequest(CellHttpTransId transId, const void* buf, u32 size,
                        u32* sent)
{
    if (!s_http_initialized)
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (transId >= CELL_HTTP_MAX_TRANSACTIONS || !s_transactions[transId].in_use)
        return CELL_HTTP_ERROR_NOT_FOUND;

    HttpTransSlot* t = &s_transactions[transId];

    if (t->aborted) {
        printf("[cellHttp] SendRequest(trans=%u) - transaction aborted\n", transId);
        return CELL_HTTP_ERROR_ABORTED;
    }

    printf("[cellHttp] SendRequest(trans=%u, %s %s, bodySize=%u)\n",
           transId, t->method, t->url, size);

    /* Close any previously open socket (re-send scenario) */
    http_close_slot_socket(t);

    /* ---- Resolve hostname ---- */
    char port_str[16];
    size_t plen = http_buf_append_u64(port_str, sizeof(port_str), 0, t->port);
    port_str[plen] = '\0';

    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    struct addrinfo* result = NULL;
    int gai = getaddrinfo(t->hostname, port_str, &hints, &result);
    if (gai != 0 || !result) {
        printf("[cellHttp]   getaddrinfo failed for '%s': %d\n", t->hostname, gai);
        if (result) freeaddrinfo(result);
        if (sent) vm_write32((u32)(uintptr_t)sent, (u32)0);
        return CELL_HTTP_ERROR_CONNECTION_FAILED;
    }

    /* ---- Create socket and connect ---- */
    http_socket_t sock = socket(result->ai_family, result->ai_socktype,
                                result->ai_protocol);
    if (sock == HTTP_INVALID_SOCKET) {
        printf("[cellHttp]   socket() failed\n");
        freeaddrinfo(result);
        if (sent) vm_write32((u32)(uintptr_t)sent, (u32)0);
        return CELL_HTTP_ERROR_CONNECTION_FAILED;
    }

    /* Apply timeouts from the owning client */
    HttpClientSlot* c = &s_clients[t->client];
    http_apply_timeout(sock, 1, c->send_timeout);
    http_apply_timeout(sock, 0, c->recv_timeout);

    if (connect(sock, result->ai_addr, (int)result->ai_addrlen) != 0) {
        printf("[cellHttp]   connect() failed to %s:%u\n", t->hostname, t->port);
        http_closesocket(sock);
        freeaddrinfo(result);
        if (sent) vm_write32((u32)(uintptr_t)sent, (u32)0);
        return CELL_HTTP_ERROR_CONNECTION_FAILED;
    }

    freeaddrinfo(result);
    printf("[cellHttp]   Connected to %s:%u\n", t->hostname, t->port);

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
        printf("[cellHttp]   Failed to send request headers\n");
        http_closesocket(sock);
        if (sent) vm_write32((u32)(uintptr_t)sent, (u32)0);
        return CELL_HTTP_ERROR_SEND_FAILED;
    }

    /* ---- Send body if provided ---- */
    if (buf && size > 0) {
        if (http_send_all(sock, (const char*)buf, size) != 0) {
            printf("[cellHttp]   Failed to send request body\n");
            http_closesocket(sock);
            if (sent) vm_write32((u32)(uintptr_t)sent, (u32)0);
            return CELL_HTTP_ERROR_SEND_FAILED;
        }
    }

    printf("[cellHttp]   Request sent (%d header bytes + %u body bytes)\n",
           req_len, size);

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
    if (!s_http_initialized)
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (transId >= CELL_HTTP_MAX_TRANSACTIONS || !s_transactions[transId].in_use)
        return CELL_HTTP_ERROR_NOT_FOUND;

    HttpTransSlot* t = &s_transactions[transId];

    if (t->aborted) {
        printf("[cellHttp] RecvResponse(trans=%u) - transaction aborted\n", transId);
        if (received) vm_write32((u32)(uintptr_t)received, (u32)0);
        return CELL_HTTP_ERROR_ABORTED;
    }

    if (t->sock == HTTP_INVALID_SOCKET) {
        printf("[cellHttp] RecvResponse(trans=%u) - no socket (send first)\n",
               transId);
        if (received) vm_write32((u32)(uintptr_t)received, (u32)0);
        return CELL_HTTP_ERROR_CONNECTION_FAILED;
    }

    /* ---- Parse response headers on first call ---- */
    if (!t->headers_parsed) {
        printf("[cellHttp] RecvResponse(trans=%u) - reading response headers\n",
               transId);

        /* Read until we find \r\n\r\n (incremental scan avoids O(N^2) rescans). */
        while (t->hdr_buf_len < HTTP_HDR_BUF_SIZE - 1) {
            u32 prev_len = t->hdr_buf_len;
            int n = recv(t->sock, t->hdr_buf + prev_len,
                         (int)(HTTP_HDR_BUF_SIZE - 1 - prev_len), 0);
            if (n <= 0) {
                printf("[cellHttp]   recv() failed during header read (n=%d)\n", n);
                http_close_slot_socket(t);
                if (received) vm_write32((u32)(uintptr_t)received, (u32)0);
                return CELL_HTTP_ERROR_RECV_FAILED;
            }
            t->hdr_buf_len = prev_len + (u32)n;

            u32 scan_off = (prev_len >= 3u) ? (prev_len - 3u) : 0u;
            const char* hdr_end = http_find_header_end(t->hdr_buf + scan_off,
                                                       t->hdr_buf_len - scan_off);
            if (hdr_end) {
                if (http_parse_response_headers(t, hdr_end) != 0) {
                    http_close_slot_socket(t);
                    if (received) vm_write32((u32)(uintptr_t)received, (u32)0);
                    return CELL_HTTP_ERROR_RECV_FAILED;
                }
                break;
            }
        }

        if (!t->headers_parsed) {
            printf("[cellHttp]   Header buffer overflow, no \\r\\n\\r\\n found\n");
            http_close_slot_socket(t);
            if (received) vm_write32((u32)(uintptr_t)received, (u32)0);
            return CELL_HTTP_ERROR_RECV_FAILED;
        }
    }

    /* ---- Return body data ---- */
    if (!buf || size == 0) {
        if (received) vm_write32((u32)(uintptr_t)received, (u32)0);
        return CELL_OK;
    }

    /* Check if we've already received all expected body bytes */
    if (t->content_length_known && t->body_received >= t->content_length) {
        if (received) vm_write32((u32)(uintptr_t)received, (u32)0);
        return CELL_OK;
    }

    if (t->eof_reached) {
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

    /* Read more from socket if caller wants more */
    while (filled < size) {
        /* If content-length known, don't read past it */
        u32 want = size - filled;
        if (t->content_length_known) {
            u64 remaining = t->content_length - t->body_received;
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
            printf("[cellHttp]   recv() error during body read\n");
            if (received) vm_write32((u32)(uintptr_t)received, (u32)0);
            return CELL_HTTP_ERROR_RECV_FAILED;
        }
        if (n == 0) {
            /* Connection closed by peer */
            t->eof_reached = 1;
            if (!t->content_length_known) {
                /* For Connection: close responses, EOF is normal end */
                t->content_length = t->body_received;
                t->content_length_known = 1;
            }
            break;
        }

        filled += (u32)n;
        t->body_received += (u32)n;
    }

    if (received)
        vm_write32((u32)(uintptr_t)received, (u32)filled);

    return CELL_OK;
}

s32 cellHttpGetResponseContentLength(CellHttpTransId transId, u64* length)
{
    if (!s_http_initialized)
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (transId >= CELL_HTTP_MAX_TRANSACTIONS || !s_transactions[transId].in_use)
        return CELL_HTTP_ERROR_NOT_FOUND;

    if (!length)
        return CELL_HTTP_ERROR_INVALID_PARAMETER;

    vm_write64((u32)(uintptr_t)length, (u64)s_transactions[transId].content_length);
    return CELL_OK;
}

s32 cellHttpGetStatusCode(CellHttpTransId transId, s32* code)
{
    if (!s_http_initialized)
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (transId >= CELL_HTTP_MAX_TRANSACTIONS || !s_transactions[transId].in_use)
        return CELL_HTTP_ERROR_NOT_FOUND;

    if (!code)
        return CELL_HTTP_ERROR_INVALID_PARAMETER;

    vm_write32((u32)(uintptr_t)code, (u32)s_transactions[transId].status_code);
    return CELL_OK;
}

s32 cellHttpSetResolveTimeOut(CellHttpTransId transId, u32 usec)
{
    if (!s_http_initialized)
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (transId >= CELL_HTTP_MAX_TRANSACTIONS || !s_transactions[transId].in_use)
        return CELL_HTTP_ERROR_NOT_FOUND;

    HttpTransSlot* t = &s_transactions[transId];
    HttpClientSlot* c = &s_clients[t->client];
    c->resolve_timeout = usec;
    printf("[cellHttp] SetResolveTimeOut(trans=%u, %u us)\n", transId, usec);
    return CELL_OK;
}

s32 cellHttpSetConnectTimeOut(CellHttpTransId transId, u32 usec)
{
    if (!s_http_initialized)
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (transId >= CELL_HTTP_MAX_TRANSACTIONS || !s_transactions[transId].in_use)
        return CELL_HTTP_ERROR_NOT_FOUND;

    HttpTransSlot* t = &s_transactions[transId];
    HttpClientSlot* c = &s_clients[t->client];
    c->connect_timeout = usec;
    printf("[cellHttp] SetConnectTimeOut(trans=%u, %u us)\n", transId, usec);
    return CELL_OK;
}

s32 cellHttpSetSendTimeOut(CellHttpTransId transId, u32 usec)
{
    if (!s_http_initialized)
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (transId >= CELL_HTTP_MAX_TRANSACTIONS || !s_transactions[transId].in_use)
        return CELL_HTTP_ERROR_NOT_FOUND;

    HttpTransSlot* t = &s_transactions[transId];
    HttpClientSlot* c = &s_clients[t->client];
    c->send_timeout = usec;

    /* Apply immediately if socket is already open */
    if (t->sock != HTTP_INVALID_SOCKET)
        http_apply_timeout(t->sock, 1, usec);

    printf("[cellHttp] SetSendTimeOut(trans=%u, %u us)\n", transId, usec);
    return CELL_OK;
}

s32 cellHttpSetRecvTimeOut(CellHttpTransId transId, u32 usec)
{
    if (!s_http_initialized)
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (transId >= CELL_HTTP_MAX_TRANSACTIONS || !s_transactions[transId].in_use)
        return CELL_HTTP_ERROR_NOT_FOUND;

    HttpTransSlot* t = &s_transactions[transId];
    HttpClientSlot* c = &s_clients[t->client];
    c->recv_timeout = usec;

    /* Apply immediately if socket is already open */
    if (t->sock != HTTP_INVALID_SOCKET)
        http_apply_timeout(t->sock, 0, usec);

    printf("[cellHttp] SetRecvTimeOut(trans=%u, %u us)\n", transId, usec);
    return CELL_OK;
}

s32 cellHttpSetRequestContentLength(CellHttpTransId transId, u64 length)
{
    if (!s_http_initialized)
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (transId >= CELL_HTTP_MAX_TRANSACTIONS || !s_transactions[transId].in_use)
        return CELL_HTTP_ERROR_NOT_FOUND;

    s_transactions[transId].request_content_length     = length;
    s_transactions[transId].request_content_length_set = 1;
    printf("[cellHttp] SetRequestContentLength(trans=%u, %llu)\n",
           transId, (unsigned long long)length);
    return CELL_OK;
}

s32 cellHttpAddRequestHeader(CellHttpTransId transId, const char* name,
                             const char* value)
{
    if (!s_http_initialized)
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (transId >= CELL_HTTP_MAX_TRANSACTIONS || !s_transactions[transId].in_use)
        return CELL_HTTP_ERROR_NOT_FOUND;

    if (!name || !value)
        return CELL_HTTP_ERROR_INVALID_PARAMETER;

    HttpTransSlot* t = &s_transactions[transId];
    if (t->custom_header_count >= CELL_HTTP_MAX_CUSTOM_HEADERS) {
        printf("[cellHttp] AddRequestHeader - too many custom headers\n");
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

    printf("[cellHttp] AddRequestHeader(trans=%u, '%s: %s')\n",
           transId, h->name, h->value);
    return CELL_OK;
}

s32 cellHttpAbortTransaction(CellHttpTransId transId)
{
    if (!s_http_initialized)
        return CELL_HTTP_ERROR_NOT_INITIALIZED;

    if (transId >= CELL_HTTP_MAX_TRANSACTIONS || !s_transactions[transId].in_use)
        return CELL_HTTP_ERROR_NOT_FOUND;

    HttpTransSlot* t = &s_transactions[transId];
    t->aborted = 1;
    http_close_slot_socket(t);
    printf("[cellHttp] AbortTransaction(trans=%u)\n", transId);
    return CELL_OK;
}
