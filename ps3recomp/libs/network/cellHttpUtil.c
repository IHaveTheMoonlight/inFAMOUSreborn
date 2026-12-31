/*
 * ps3recomp - cellHttpUtil HLE implementation
 *
 * URL parsing, percent-encoding, and Base64 codec. Pure C, no
 * external dependencies.
 */

#include "cellHttpUtil.h"
#include <stdio.h>
#include <string.h>
#include <ctype.h>
#include "../../runtime/ppu/ppu_memory.h"   /* vm_write*: guest EA -> host, byte-swapped */
#include <stddef.h>   /* offsetof */

/* Optional guarded SIMD paths for URI/escape/Base64 scans. Every build keeps
 * an exact scalar fallback, and non-little-endian targets stay scalar. */
#if (defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)) && \
    (defined(__AVX2__) || defined(__SSE4_1__) || defined(__SSE2__))
#  include <immintrin.h>
#  define HTTP_UTIL_X86_SIMD 1
#endif
#if (defined(_M_ARM64) || \
     (defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__)))) && \
    !defined(__AARCH64EB__)
#  include <arm_neon.h>
#  define HTTP_UTIL_NEON 1
#endif

#if defined(HTTP_UTIL_X86_SIMD) || defined(HTTP_UTIL_NEON)
#  if defined(_MSC_VER)
#    include <intrin.h>
#    if defined(_M_X64) || defined(_M_IX86)
static inline u32 http_util_ctz32(u32 x)
{
    unsigned long i = 0;
    _BitScanForward(&i, x);
    return (u32)i;
}
#    else
static inline u32 http_util_ctz32(u32 x)
{
    u32 n = 0;
    while ((x & 1u) == 0u) { x >>= 1; n++; }
    return n;
}
#    endif
#  else
static inline u32 http_util_ctz32(u32 x) { return (u32)__builtin_ctz(x); }
#  endif
#endif

#if defined(HTTP_UTIL_NEON)
/* Compress one 0x00/0xFF byte per lane into a 16-bit lane mask. */
static inline u32 http_util_neon_movemask(uint8x16_t m)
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
 * Internal helpers
 * -----------------------------------------------------------------------*/

static const char s_hex[] = "0123456789ABCDEF";

#if (defined(HTTP_UTIL_X86_SIMD) && \
     (defined(__SSSE3__) || defined(__AVX2__))) || defined(HTTP_UTIL_NEON)
/* Nibble classifier for the RFC 3986 unreserved set: for each low nibble,
 * bits 0..7 mark the high nibbles that complete an unreserved byte. High
 * nibbles 8..15 match no bit, so their lookup entry stays zero. */
static const u8 s_uri_ok_lo[16] = {
    0xA8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8,
    0xF8, 0xF8, 0xF0, 0x50, 0x50, 0x54, 0xD4, 0x70
};
static const u8 s_uri_ok_bit[16] = {
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
};
#endif

/* RFC 3986 unreserved character table. */
static const u8 s_uri_unreserved[256] = {
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   1,   1,   0,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   0,   0,   0,   0,   0,   0,
      0,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   0,   0,   0,   0,   1,
      0,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   0,   0,   0,   1,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
};

/* Hex digit value table (-1 for non-hex bytes). */
static const s8 s_hex_val[256] = {
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
      0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  10,  11,  12,  13,  14,  15,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  10,  11,  12,  13,  14,  15,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
};

/* Offset of the first NUL or one delimiter byte. */
static inline u32 http_util_scan_stop1(const char* s, unsigned char a)
{
    u32 i = 0;
#if defined(HTTP_UTIL_X86_SIMD) || defined(HTTP_UTIL_NEON)
#  if defined(HTTP_UTIL_X86_SIMD) && defined(__AVX2__)
    while (((uintptr_t)(s + i) & 31u) != 0u) {
        const unsigned char ch = (unsigned char)s[i];
        if (!ch || ch == a)
            return i;
        i++;
    }
    {
        const __m256i va = _mm256_set1_epi8((char)a);
        const __m256i vz = _mm256_setzero_si256();
        for (;;) {
            const __m256i v = _mm256_load_si256((const __m256i*)(s + i));
            const __m256i eq = _mm256_or_si256(_mm256_cmpeq_epi8(v, va),
                                               _mm256_cmpeq_epi8(v, vz));
            const u32 mask = (u32)_mm256_movemask_epi8(eq);
            if (mask)
                return i + http_util_ctz32(mask);
            i += 32u;
        }
    }
#  elif defined(HTTP_UTIL_X86_SIMD)
    while (((uintptr_t)(s + i) & 15u) != 0u) {
        const unsigned char ch = (unsigned char)s[i];
        if (!ch || ch == a)
            return i;
        i++;
    }
    {
        const __m128i va = _mm_set1_epi8((char)a);
        const __m128i vz = _mm_setzero_si128();
        for (;;) {
            const __m128i v = _mm_load_si128((const __m128i*)(s + i));
            const __m128i eq = _mm_or_si128(_mm_cmpeq_epi8(v, va),
                                            _mm_cmpeq_epi8(v, vz));
            const u32 mask = (u32)_mm_movemask_epi8(eq);
            if (mask)
                return i + http_util_ctz32(mask);
            i += 16u;
        }
    }
#  else
    while (((uintptr_t)(s + i) & 15u) != 0u) {
        const unsigned char ch = (unsigned char)s[i];
        if (!ch || ch == a)
            return i;
        i++;
    }
    {
        const uint8x16_t va = vdupq_n_u8((u8)a);
        const uint8x16_t vz = vdupq_n_u8(0);
        for (;;) {
            const uint8x16_t v = vld1q_u8((const u8*)(s + i));
            const uint8x16_t eq = vorrq_u8(vceqq_u8(v, va), vceqq_u8(v, vz));
            const u32 mask = http_util_neon_movemask(eq);
            if (mask)
                return i + http_util_ctz32(mask);
            i += 16u;
        }
    }
#  endif
#else
    for (;;) {
        const unsigned char ch = (unsigned char)s[i];
        if (!ch || ch == a)
            return i;
        i++;
    }
#endif
}

/* Exact scheme checks without a strcmp call or byte loop. */
static inline int http_util_scheme_http(const char* s)
{
    return s[0] == 'h' && s[1] == 't' && s[2] == 't' && s[3] == 'p' &&
           s[4] == '\0';
}
static inline int http_util_scheme_https(const char* s)
{
    return s[0] == 'h' && s[1] == 't' && s[2] == 't' && s[3] == 'p' &&
           s[4] == 's' && s[5] == '\0';
}

/* Offset of the first NUL or either of two delimiter bytes. */
static inline u32 http_util_scan_stop2(const char* s, unsigned char a,
                                       unsigned char b)
{
    u32 i = 0;
#if defined(HTTP_UTIL_X86_SIMD) || defined(HTTP_UTIL_NEON)
#  if defined(HTTP_UTIL_X86_SIMD) && defined(__AVX2__)
    while (((uintptr_t)(s + i) & 31u) != 0u) {
        const unsigned char ch = (unsigned char)s[i];
        if (!ch || ch == a || ch == b)
            return i;
        i++;
    }
    {
        const __m256i va = _mm256_set1_epi8((char)a);
        const __m256i vb = _mm256_set1_epi8((char)b);
        const __m256i vz = _mm256_setzero_si256();
        for (;;) {
            const __m256i v = _mm256_load_si256((const __m256i*)(s + i));
            const __m256i eq = _mm256_or_si256(
                _mm256_cmpeq_epi8(v, va),
                _mm256_or_si256(_mm256_cmpeq_epi8(v, vb),
                                _mm256_cmpeq_epi8(v, vz)));
            const u32 mask = (u32)_mm256_movemask_epi8(eq);
            if (mask)
                return i + http_util_ctz32(mask);
            i += 32u;
        }
    }
#  elif defined(HTTP_UTIL_X86_SIMD)
    while (((uintptr_t)(s + i) & 15u) != 0u) {
        const unsigned char ch = (unsigned char)s[i];
        if (!ch || ch == a || ch == b)
            return i;
        i++;
    }
    {
        const __m128i va = _mm_set1_epi8((char)a);
        const __m128i vb = _mm_set1_epi8((char)b);
        const __m128i vz = _mm_setzero_si128();
        for (;;) {
            const __m128i v = _mm_load_si128((const __m128i*)(s + i));
            const __m128i eq = _mm_or_si128(
                _mm_cmpeq_epi8(v, va),
                _mm_or_si128(_mm_cmpeq_epi8(v, vb), _mm_cmpeq_epi8(v, vz)));
            const u32 mask = (u32)_mm_movemask_epi8(eq);
            if (mask)
                return i + http_util_ctz32(mask);
            i += 16u;
        }
    }
#  else
    while (((uintptr_t)(s + i) & 15u) != 0u) {
        const unsigned char ch = (unsigned char)s[i];
        if (!ch || ch == a || ch == b)
            return i;
        i++;
    }
    {
        const uint8x16_t va = vdupq_n_u8((u8)a);
        const uint8x16_t vb = vdupq_n_u8((u8)b);
        const uint8x16_t vz = vdupq_n_u8(0);
        for (;;) {
            const uint8x16_t v = vld1q_u8((const u8*)(s + i));
            const uint8x16_t eq = vorrq_u8(
                vorrq_u8(vceqq_u8(v, va), vceqq_u8(v, vb)),
                vceqq_u8(v, vz));
            const u32 mask = http_util_neon_movemask(eq);
            if (mask)
                return i + http_util_ctz32(mask);
            i += 16u;
        }
    }
#  endif
#else
    for (;;) {
        const unsigned char ch = (unsigned char)s[i];
        if (!ch || ch == a || ch == b)
            return i;
        i++;
    }
#endif
}

/* Offset of the first NUL or one of three delimiter bytes. */
static inline u32 http_util_scan_stop3(const char* s, unsigned char a,
                                       unsigned char b, unsigned char c)
{
    u32 i = 0;
#if defined(HTTP_UTIL_X86_SIMD) || defined(HTTP_UTIL_NEON)
    /* Align to the vector width with scalar bytes first so every vector load
     * stays inside the page containing the string. */
#  if defined(HTTP_UTIL_X86_SIMD) && defined(__AVX2__)
    while (((uintptr_t)(s + i) & 31u) != 0u) {
        const unsigned char ch = (unsigned char)s[i];
        if (!ch || ch == a || ch == b || ch == c)
            return i;
        i++;
    }
    {
        const __m256i va = _mm256_set1_epi8((char)a);
        const __m256i vb = _mm256_set1_epi8((char)b);
        const __m256i vc = _mm256_set1_epi8((char)c);
        const __m256i vz = _mm256_setzero_si256();
        for (;;) {
            const __m256i v = _mm256_load_si256((const __m256i*)(s + i));
            const __m256i eq = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(v, va),
                                _mm256_cmpeq_epi8(v, vb)),
                _mm256_or_si256(_mm256_cmpeq_epi8(v, vc),
                                _mm256_cmpeq_epi8(v, vz)));
            const u32 mask = (u32)_mm256_movemask_epi8(eq);
            if (mask)
                return i + http_util_ctz32(mask);
            i += 32u;
        }
    }
#  elif defined(HTTP_UTIL_X86_SIMD)
    while (((uintptr_t)(s + i) & 15u) != 0u) {
        const unsigned char ch = (unsigned char)s[i];
        if (!ch || ch == a || ch == b || ch == c)
            return i;
        i++;
    }
    {
        const __m128i va = _mm_set1_epi8((char)a);
        const __m128i vb = _mm_set1_epi8((char)b);
        const __m128i vc = _mm_set1_epi8((char)c);
        const __m128i vz = _mm_setzero_si128();
        for (;;) {
            const __m128i v = _mm_load_si128((const __m128i*)(s + i));
            const __m128i eq = _mm_or_si128(
                _mm_or_si128(_mm_cmpeq_epi8(v, va), _mm_cmpeq_epi8(v, vb)),
                _mm_or_si128(_mm_cmpeq_epi8(v, vc), _mm_cmpeq_epi8(v, vz)));
            const u32 mask = (u32)_mm_movemask_epi8(eq);
            if (mask)
                return i + http_util_ctz32(mask);
            i += 16u;
        }
    }
#  else
    while (((uintptr_t)(s + i) & 15u) != 0u) {
        const unsigned char ch = (unsigned char)s[i];
        if (!ch || ch == a || ch == b || ch == c)
            return i;
        i++;
    }
    {
        const uint8x16_t va = vdupq_n_u8((u8)a);
        const uint8x16_t vb = vdupq_n_u8((u8)b);
        const uint8x16_t vc = vdupq_n_u8((u8)c);
        const uint8x16_t vz = vdupq_n_u8(0);
        for (;;) {
            const uint8x16_t v = vld1q_u8((const u8*)(s + i));
            const uint8x16_t eq = vorrq_u8(
                vorrq_u8(vceqq_u8(v, va), vceqq_u8(v, vb)),
                vorrq_u8(vceqq_u8(v, vc), vceqq_u8(v, vz)));
            const u32 mask = http_util_neon_movemask(eq);
            if (mask)
                return i + http_util_ctz32(mask);
            i += 16u;
        }
    }
#  endif
#else
    for (;;) {
        const unsigned char ch = (unsigned char)s[i];
        if (!ch || ch == a || ch == b || ch == c)
            return i;
        i++;
    }
#endif
}

/* ---------------------------------------------------------------------------
 * URL parsing
 * -----------------------------------------------------------------------*/

s32 cellHttpUtilParseUri(CellHttpUtilUri* uri, const char* url,
                          void* pool, u32 poolSize, u32* required)
{
    (void)pool;
    (void)poolSize;
    (void)required;

    if (!uri || !url)
        return (s32)CELL_HTTP_UTIL_ERROR_INVALID_PARAM;

    /* CellHttpUtilUri is seven char arrays and a trailing u32: the guest
     * layout is identical to ours, so the strings can be written straight
     * through the translated pointer and only `port` needs a byte swap.
     * It is parsed into a local and stored once at the end. */
    u32 uri_ea = (u32)(uintptr_t)uri;
    u32 port = 0;
    uri = GUEST_PTR(uri, CellHttpUtilUri*);
    url = GUEST_PTR(url, const char*);

    memset(uri, 0, sizeof(CellHttpUtilUri));

    const char* p = url;

    /* Scheme (http, https, etc.): scan straight to the first "://" instead
     * of a second full-string strstr pass. */
    const char* colon = NULL;
    {
        const char* q = p;
        for (;;) {
            const u32 k = http_util_scan_stop1(q, ':');
            if (q[k] != ':')
                break;
            if (q[k + 1] == '/' && q[k + 2] == '/') {
                colon = q + k;
                break;
            }
            q += k + 1u;
        }
    }
    if (colon) {
        u32 scheme_len = (u32)(colon - p);
        if (scheme_len >= sizeof(uri->scheme))
            scheme_len = sizeof(uri->scheme) - 1;
        memcpy(uri->scheme, p, scheme_len);
        uri->scheme[scheme_len] = '\0';
        p = colon + 3;
    }

    /* User info (user:pass@). Scan to the first '@' or '/' once: a colon
     * only matters when it precedes that '@' and no '/' precedes it. */
    const char* at = NULL;
    const char* user_colon = NULL;
    {
        const char* q = p;
        for (;;) {
            const u32 k = http_util_scan_stop3(q, '@', '/', ':');
            const char ch = q[k];
            if (ch == ':') {
                if (!user_colon)
                    user_colon = q + k;
                q += k + 1;
                continue;
            }
            if (ch == '@')
                at = q + k;
            break;
        }
    }
    if (at) {
        if (user_colon) {
            u32 ulen = (u32)(user_colon - p);
            if (ulen >= sizeof(uri->username)) ulen = sizeof(uri->username) - 1;
            memcpy(uri->username, p, ulen);
            uri->username[ulen] = '\0';

            u32 plen = (u32)(at - user_colon - 1);
            if (plen >= sizeof(uri->password)) plen = sizeof(uri->password) - 1;
            memcpy(uri->password, user_colon + 1, plen);
            uri->password[plen] = '\0';
        } else {
            u32 ulen = (u32)(at - p);
            if (ulen >= sizeof(uri->username)) ulen = sizeof(uri->username) - 1;
            memcpy(uri->username, p, ulen);
            uri->username[ulen] = '\0';
        }
        p = at + 1;
    }

    /* Hostname and port: remember the last colon in the host section while
     * finding its end in a single SIMD-terminated pass. */
    const char* host_start = p;
    const char* host_end = host_start +
        http_util_scan_stop3(host_start, '/', '?', '#');
    const char* port_colon = NULL;
    for (const char* q = host_end; q > host_start; ) {
        if (*--q == ':') {
            port_colon = q;
            break;
        }
    }

    if (port_colon) {
        u32 hlen = (u32)(port_colon - host_start);
        if (hlen >= sizeof(uri->hostname)) hlen = sizeof(uri->hostname) - 1;
        memcpy(uri->hostname, host_start, hlen);
        uri->hostname[hlen] = '\0';

        port = 0;
        for (const char* c = port_colon + 1; c < host_end; c++)
            port = port * 10 + (*c - '0');
    } else {
        u32 hlen = (u32)(host_end - host_start);
        if (hlen >= sizeof(uri->hostname)) hlen = sizeof(uri->hostname) - 1;
        memcpy(uri->hostname, host_start, hlen);
        uri->hostname[hlen] = '\0';

        /* Default ports */
        if (http_util_scheme_https(uri->scheme))
            port = 443;
        else if (http_util_scheme_http(uri->scheme))
            port = 80;
    }

    p = host_end;

    /* Path */
    if (*p == '/') {
        const char* path_end = p + http_util_scan_stop2(p, '?', '#');
        u32 plen = (u32)(path_end - p);
        if (plen >= sizeof(uri->path)) plen = sizeof(uri->path) - 1;
        memcpy(uri->path, p, plen);
        uri->path[plen] = '\0';
        p = path_end;
    } else {
        uri->path[0] = '/';
        uri->path[1] = '\0';
    }

    /* Query */
    if (*p == '?') {
        p++;
        const size_t qlen = (size_t)http_util_scan_stop1(p, '#');
        const char* q_end = p + qlen;
        size_t qcopy = qlen;
        if (qcopy >= sizeof(uri->query)) qcopy = sizeof(uri->query) - 1;
        memcpy(uri->query, p, qcopy);
        uri->query[qcopy] = '\0';
        p = q_end;
    }

    /* Fragment */
    if (*p == '#') {
        p++;
        const size_t fcap = sizeof(uri->fragment) - 1;
        const size_t flen = strnlen(p, fcap);
        memcpy(uri->fragment, p, flen);
        uri->fragment[flen] = '\0';
    }

    vm_write32(uri_ea + (u32)offsetof(CellHttpUtilUri, port), port);
    return CELL_OK;
}

/* Bounded append with snprintf-compatible "total would-be length" accounting. */
static void http_build_append(char* dst, u32 cap, u32* pos, u32* total,
                              const char* src, size_t len)
{
    if (cap > 1u && *pos < cap - 1u) {
        u32 room = cap - 1u - *pos;
        u32 n = (len < room) ? (u32)len : room;
        memcpy(dst + *pos, src, n);
        *pos += n;
    }
    *total += (u32)len;
}

static void http_build_append_u32(char* dst, u32 cap, u32* pos, u32* total,
                                  u32 v)
{
    char tmp[10];
    size_t i = sizeof(tmp);
    do {
        tmp[--i] = (char)('0' + (v % 10u));
        v /= 10u;
    } while (v != 0u);
    http_build_append(dst, cap, pos, total, tmp + i, sizeof(tmp) - i);
}

s32 cellHttpUtilBuildUri(char* urlBuf, u32 urlBufSize,
                          const CellHttpUtilUri* uri, u32* written)
{
    if (!urlBuf || !uri)
        return (s32)CELL_HTTP_UTIL_ERROR_INVALID_PARAM;

    u32 port = vm_read32((u32)(uintptr_t)uri + (u32)offsetof(CellHttpUtilUri, port));
    urlBuf = GUEST_PTR(urlBuf, char*);
    uri    = GUEST_PTR(uri, const CellHttpUtilUri*);

    u32 pos = 0, total = 0;
    const char* scheme = uri->scheme[0] ? uri->scheme : "http";
    http_build_append(urlBuf, urlBufSize, &pos, &total, scheme, strlen(scheme));
    http_build_append(urlBuf, urlBufSize, &pos, &total, "://", 3);
    http_build_append(urlBuf, urlBufSize, &pos, &total, uri->hostname,
                      strlen(uri->hostname));

    /* Append port if non-default */
    u32 default_port = http_util_scheme_https(uri->scheme) ? 443u : 80u;
    if (port && port != default_port) {
        http_build_append(urlBuf, urlBufSize, &pos, &total, ":", 1);
        http_build_append_u32(urlBuf, urlBufSize, &pos, &total, port);
    }

    /* Path */
    const char* path = uri->path[0] ? uri->path : "/";
    http_build_append(urlBuf, urlBufSize, &pos, &total, path, strlen(path));

    /* Query */
    if (uri->query[0]) {
        http_build_append(urlBuf, urlBufSize, &pos, &total, "?", 1);
        http_build_append(urlBuf, urlBufSize, &pos, &total, uri->query,
                          strlen(uri->query));
    }

    /* Fragment */
    if (uri->fragment[0]) {
        http_build_append(urlBuf, urlBufSize, &pos, &total, "#", 1);
        http_build_append(urlBuf, urlBufSize, &pos, &total, uri->fragment,
                          strlen(uri->fragment));
    }

    if (urlBufSize)
        urlBuf[pos] = '\0';

    if (written)
        vm_write32((u32)(uintptr_t)written, (u32)total);

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * URL encoding / decoding
 * -----------------------------------------------------------------------*/

#if defined(HTTP_UTIL_NEON)
/* Unsigned range test via wrapping subtract + compare: (u8)(v - lo) <= width. */
static inline uint8x16_t http_util_range128_neon(uint8x16_t v, u8 lo, u8 hi)
{
    const uint8x16_t d = vsubq_u8(v, vdupq_n_u8(lo));
    const uint8x16_t width = vdupq_n_u8((u8)(hi - lo));
    return vcleq_u8(d, width);
}
#endif

#if defined(HTTP_UTIL_X86_SIMD) || defined(HTTP_UTIL_NEON)
/* Short exact copy that never calls libc; keeps the escape vector loop free
 * of calls so its character-class constants stay live across iterations. */
static inline void http_escape_copy(char* dst, const u8* src, u32 n)
{
    while (n >= 4u) {
        memcpy(dst, src, 4);
        dst += 4;
        src += 4;
        n -= 4u;
    }
    while (n--) {
        *dst++ = (char)*src++;
    }
}

/* Emit one vector chunk using its precomputed unreserved-character mask.
 * Processing the whole chunk from one mask avoids reloading and re-testing
 * the same vector once per escaped byte while preserving scalar output
 * truncation at the exact same byte on NO_BUFFER. */
static inline s32 http_escape_emit_chunk(char* out, u32 outSize, u32* pos,
                                         const u8* src, u32 unreserved_mask,
                                         u32 width)
{
    const u32 full = (width == 32u) ? 0xFFFFFFFFu : 0xFFFFu;
    u32 bit = 0;
    while (bit < width) {
        const u32 inv = (~unreserved_mask) & full & (~0u << bit);
        const u32 k = inv ? http_util_ctz32(inv) : width;
        if (k > bit) {
            const u32 run = k - bit;
            const u32 avail = (*pos < outSize) ? (outSize - *pos) : 0u;
            if (run > avail) {
                if (avail)
                    http_escape_copy(out + *pos, src + bit, avail);
                *pos += avail;
                return (s32)CELL_HTTP_UTIL_ERROR_NO_BUFFER;
            }
            http_escape_copy(out + *pos, src + bit, run);
            *pos += run;
        }
        if (k >= width)
            break;
        if (*pos + 3u > outSize)
            return (s32)CELL_HTTP_UTIL_ERROR_NO_BUFFER;
        const u8 c = src[k];
        out[*pos]      = '%';
        out[*pos + 1u] = s_hex[(c >> 4) & 0xF];
        out[*pos + 2u] = s_hex[c & 0xF];
        *pos += 3u;
        bit = k + 1u;
    }
    return CELL_OK;
}

#if defined(HTTP_UTIL_X86_SIMD)
/* Opaque vector constants stop GCC from rematerializing splats inside hot
 * loops when register pressure is high; values stay live (or spill) instead.
 * Clang instead spills every opaque constant to the stack and reloads it per
 * iteration, so leave its constants visible for memory-operand folding. */
static inline __m128i http_util_opaque128(__m128i v)
{
#if defined(__GNUC__) && !defined(__clang__)
    __asm__ volatile("" : "+x"(v));
#else
    (void)v;
#endif
    return v;
}
#if defined(__AVX2__)
static inline __m256i http_util_opaque256(__m256i v)
{
#if defined(__GNUC__) && !defined(__clang__)
    __asm__ volatile("" : "+x"(v));
#else
    (void)v;
#endif
    return v;
}
#endif
#endif
#endif /* HTTP_UTIL_X86_SIMD || HTTP_UTIL_NEON */

#if defined(HTTP_UTIL_X86_SIMD) && (defined(__SSSE3__) || defined(__AVX2__))
/* Classify 16 bytes with two nibble-table shuffles. Returns 0xFF per invalid
 * (escaped) byte and 0x00 per unreserved byte. */
static PPU_FORCEINLINE __m128i http_util_uri_bad128(
    __m128i v, __m128i lut_lo, __m128i lut_bit, __m128i m0f, __m128i zero)
{
    const __m128i lo = _mm_and_si128(v, m0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), m0f);
    const __m128i cls = _mm_shuffle_epi8(lut_lo, lo);
    const __m128i bit = _mm_shuffle_epi8(lut_bit, hi);
    return _mm_cmpeq_epi8(_mm_and_si128(cls, bit), zero);
}
#if defined(__AVX2__)
static PPU_FORCEINLINE __m256i http_util_uri_bad256(
    __m256i v, __m256i lut_lo, __m256i lut_bit, __m256i m0f, __m256i zero)
{
    const __m256i lo = _mm256_and_si256(v, m0f);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f);
    const __m256i cls = _mm256_shuffle_epi8(lut_lo, lo);
    const __m256i bit = _mm256_shuffle_epi8(lut_bit, hi);
    return _mm256_cmpeq_epi8(_mm256_and_si256(cls, bit), zero);
}
#endif
#endif

/* Host-pointer core, shared by the guest entry point and by
 * cellHttpUtilFormUrlEncode.
 *
 * FormUrlEncode used to call cellHttpUtilEscapeUri directly, which is an HLE
 * ENTRY POINT: it translates its arguments as guest EAs. Two of the three
 * pointers it was handed were already host pointers (out, and the address of a
 * local u32 for `written`), so translating them a second time sent the escaped
 * output and its length somewhere else entirely. An entry point cannot be
 * called from inside the library it lives in. */
typedef struct {
    s32 rc;
    u32 len;
} HttpUriEscapeResult;

static inline HttpUriEscapeResult http_escape_fail(s32 rc)
{
    HttpUriEscapeResult r;
    r.rc = rc;
    r.len = 0;
    return r;
}

static inline HttpUriEscapeResult http_escape_ok(u32 len)
{
    HttpUriEscapeResult r;
    r.rc = CELL_OK;
    r.len = len;
    return r;
}

/* Returns the length in a register pair so callers never need an address-
 * taken local (which would force a stack canary under -fstack-protector). */
static HttpUriEscapeResult http_escape_uri_host(char* out, u32 outSize,
                                                 const u8* src, u32 srcSize)
{
    if (!out || !src)
        return http_escape_fail((s32)CELL_HTTP_UTIL_ERROR_INVALID_PARAM);

    u32 pos = 0;
    u32 i = 0;

#if defined(HTTP_UTIL_X86_SIMD) && defined(__AVX2__)
    {
        const __m256i k_zero = _mm256_setzero_si256();
        const __m256i k_m0f = http_util_opaque256(_mm256_set1_epi8(0x0F));
        const __m256i k_lutlo = http_util_opaque256(
            _mm256_broadcastsi128_si256(
                _mm_loadu_si128((const __m128i*)s_uri_ok_lo)));
        const __m256i k_lutbit = http_util_opaque256(
            _mm256_broadcastsi128_si256(
                _mm_loadu_si128((const __m128i*)s_uri_ok_bit)));
        while (i + 32u <= srcSize && pos + 32u <= outSize) {
            const __m256i v = _mm256_loadu_si256((const __m256i*)(src + i));
            const __m256i bad = http_util_uri_bad256(v, k_lutlo, k_lutbit,
                                                     k_m0f, k_zero);
            const u32 badmask = (u32)_mm256_movemask_epi8(bad);
            if (badmask != 0) {
                const s32 rc = http_escape_emit_chunk(out, outSize, &pos,
                                                      src + i, ~badmask, 32u);
                if (rc != CELL_OK)
                    return http_escape_fail(rc);
                i += 32u;
                continue;
            }
            _mm256_storeu_si256((__m256i*)(out + pos), v);
            i += 32u;
            pos += 32u;
        }
    }
#endif
#if defined(HTTP_UTIL_X86_SIMD) && (defined(__SSSE3__) || defined(__AVX2__))
    {
        const __m128i k_zero = _mm_setzero_si128();
        const __m128i k_m0f  = http_util_opaque128(_mm_set1_epi8(0x0F));
        const __m128i k_lutlo = http_util_opaque128(
            _mm_loadu_si128((const __m128i*)s_uri_ok_lo));
        const __m128i k_lutbit = http_util_opaque128(
            _mm_loadu_si128((const __m128i*)s_uri_ok_bit));
        while (i + 16u <= srcSize && pos + 16u <= outSize) {
            const __m128i v = _mm_loadu_si128((const __m128i*)(src + i));
            const __m128i bad = http_util_uri_bad128(v, k_lutlo, k_lutbit,
                                                     k_m0f, k_zero);
            const u32 badmask = (u32)_mm_movemask_epi8(bad);
            if (badmask != 0) {
                const s32 rc = http_escape_emit_chunk(out, outSize, &pos,
                                                      src + i, ~badmask, 16u);
                if (rc != CELL_OK)
                    return http_escape_fail(rc);
                i += 16u;
                continue;
            }
            _mm_storeu_si128((__m128i*)(out + pos), v);
            i += 16u;
            pos += 16u;
        }
    }
#elif defined(HTTP_UTIL_X86_SIMD)
    {
        const __m128i k_zero = _mm_setzero_si128();
        const __m128i k_bit  = http_util_opaque128(_mm_set1_epi8(0x20));
        const __m128i k_lod  = http_util_opaque128(_mm_set1_epi8('0'));
        const __m128i k_wd   = http_util_opaque128(_mm_set1_epi8(9));
        const __m128i k_loa  = http_util_opaque128(_mm_set1_epi8('a'));
        const __m128i k_wa   = http_util_opaque128(_mm_set1_epi8(25));
        const __m128i k_dash = http_util_opaque128(_mm_set1_epi8('-'));
        const __m128i k_dot  = http_util_opaque128(_mm_set1_epi8('.'));
        const __m128i k_und  = http_util_opaque128(_mm_set1_epi8('_'));
        const __m128i k_til  = http_util_opaque128(_mm_set1_epi8('~'));
        while (i + 16u <= srcSize && pos + 16u <= outSize) {
            const __m128i v = _mm_loadu_si128((const __m128i*)(src + i));
            const __m128i d = _mm_sub_epi8(v, k_lod);
            const __m128i a = _mm_sub_epi8(_mm_or_si128(v, k_bit), k_loa);
            __m128i ok = _mm_or_si128(
                _mm_cmpeq_epi8(_mm_subs_epu8(d, k_wd), k_zero),
                _mm_cmpeq_epi8(_mm_subs_epu8(a, k_wa), k_zero));
            ok = _mm_or_si128(ok, _mm_cmpeq_epi8(v, k_dash));
            ok = _mm_or_si128(ok, _mm_cmpeq_epi8(v, k_dot));
            ok = _mm_or_si128(ok, _mm_cmpeq_epi8(v, k_und));
            ok = _mm_or_si128(ok, _mm_cmpeq_epi8(v, k_til));
            const u32 m = (u32)_mm_movemask_epi8(ok);
            if (m != 0xFFFFu) {
                const s32 rc = http_escape_emit_chunk(out, outSize, &pos,
                                                      src + i, m, 16u);
                if (rc != CELL_OK)
                    return http_escape_fail(rc);
                i += 16u;
                continue;
            }
            _mm_storeu_si128((__m128i*)(out + pos), v);
            i += 16u;
            pos += 16u;
        }
    }
#endif
#if defined(HTTP_UTIL_NEON)
    {
        const uint8x16_t k_zero = vdupq_n_u8(0);
        const uint8x16_t k_m0f  = vdupq_n_u8(0x0F);
        const uint8x16_t k_lutlo = vld1q_u8(s_uri_ok_lo);
        const uint8x16_t k_lutbit = vld1q_u8(s_uri_ok_bit);
        while (i + 16u <= srcSize && pos + 16u <= outSize) {
            const uint8x16_t v = vld1q_u8(src + i);
            const uint8x16_t lo = vandq_u8(v, k_m0f);
            const uint8x16_t hi = vandq_u8(vshrq_n_u8(v, 4), k_m0f);
            const uint8x16_t cls = vqtbl1q_u8(k_lutlo, lo);
            const uint8x16_t bit = vqtbl1q_u8(k_lutbit, hi);
            const uint8x16_t bad = vceqq_u8(vandq_u8(cls, bit), k_zero);
            const u32 badmask = http_util_neon_movemask(bad);
            if (badmask != 0) {
                const s32 rc = http_escape_emit_chunk(out, outSize, &pos,
                                                      src + i, ~badmask, 16u);
                if (rc != CELL_OK)
                    return http_escape_fail(rc);
                i += 16u;
                continue;
            }
            vst1q_u8((u8*)(out + pos), v);
            i += 16u;
            pos += 16u;
        }
    }
#endif
    for (; i < srcSize; i++) {
        const u8 c = src[i];
        if (s_uri_unreserved[c]) {
            if (pos >= outSize)
                return http_escape_fail((s32)CELL_HTTP_UTIL_ERROR_NO_BUFFER);
            out[pos++] = (char)c;
        } else {
            if (pos + 3 > outSize)
                return http_escape_fail((s32)CELL_HTTP_UTIL_ERROR_NO_BUFFER);
            out[pos++] = '%';
            out[pos++] = s_hex[(c >> 4) & 0xF];
            out[pos++] = s_hex[c & 0xF];
        }
    }

    if (pos < outSize)
        out[pos] = '\0';

    return http_escape_ok(pos);
}

s32 cellHttpUtilEscapeUri(char* out, u32 outSize,
                           const u8* src, u32 srcSize, u32* written)
{
    const HttpUriEscapeResult r = http_escape_uri_host(
        GUEST_PTR(out, char*), outSize, GUEST_PTR(src, const u8*), srcSize);
    if (r.rc == CELL_OK && written)
        vm_write32((u32)(uintptr_t)written, r.len);
    return r.rc;
}

s32 cellHttpUtilUnescapeUri(u8* out, u32 outSize,
                             const char* src, u32* required)
{
    src = GUEST_PTR(src, const char*);
    out = GUEST_PTR(out, u8*);
    if (!src)
        return (s32)CELL_HTTP_UTIL_ERROR_INVALID_PARAM;
    if (!out && !required)
        return (s32)CELL_HTTP_UTIL_ERROR_INVALID_PARAM;

    u32 pos = 0;
    const char* p = src;
    for (;;) {
        const u32 run = http_util_scan_stop1(p, '%');
        if (run) {
            if (out) {
                const u32 avail = (pos < outSize) ? outSize - pos : 0u;
                if (run > avail) {
                    if (avail)
                        memcpy(out + pos, p, avail);
                    pos += avail;
                    return (s32)CELL_HTTP_UTIL_ERROR_NO_BUFFER;
                }
                memcpy(out + pos, p, run);
            }
            pos += run;
            p += run;
        }
        if (*p == '\0')
            break;

        if (out && pos >= outSize)
            return (s32)CELL_HTTP_UTIL_ERROR_NO_BUFFER;

        u8 decoded = '%';
        u32 step = 1;
        if (p[1] != '\0' && p[2] != '\0') {
            const int hi = s_hex_val[(u8)p[1]];
            const int lo = s_hex_val[(u8)p[2]];
            if (hi >= 0 && lo >= 0) {
                decoded = (u8)((hi << 4) | lo);
                step = 3;
            }
        }

        if (out)
            out[pos] = decoded;
        pos++;
        p += step;
    }

    if (required)
        vm_write32((u32)(uintptr_t)required, (u32)pos);

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Form URL encoding
 * -----------------------------------------------------------------------*/

s32 cellHttpUtilFormUrlEncode(char* out, u32 outSize,
                               const char* key, const char* value, u32* written)
{
    if (!out || !key || !value)
        return (s32)CELL_HTTP_UTIL_ERROR_INVALID_PARAM;

    out   = GUEST_PTR(out, char*);
    key   = GUEST_PTR(key, const char*);
    value = GUEST_PTR(value, const char*);

    /* Encode key */
    HttpUriEscapeResult r = http_escape_uri_host(
        out, outSize, (const u8*)key, (u32)strlen(key));
    if (r.rc != CELL_OK) return r.rc;
    u32 pos = r.len;

    /* = */
    if (pos >= outSize)
        return (s32)CELL_HTTP_UTIL_ERROR_NO_BUFFER;
    out[pos++] = '=';

    /* Encode value */
    r = http_escape_uri_host(out + pos, outSize - pos, (const u8*)value,
                              (u32)strlen(value));
    if (r.rc != CELL_OK) return r.rc;
    pos += r.len;

    if (pos < outSize)
        out[pos] = '\0';

    if (written)
        vm_write32((u32)(uintptr_t)written, (u32)pos);

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Base64
 * -----------------------------------------------------------------------*/

static const char s_b64_table[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/* Base64 character value table (-1 for invalid characters). */
static const s8 s_b64_val[256] = {
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  62,  -1,  -1,  -1,  63,
     52,  53,  54,  55,  56,  57,  58,  59,  60,  61,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,   0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,  14,
     15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  -1,  -1,  -1,  -1,  -1,
     -1,  26,  27,  28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  38,  39,  40,
     41,  42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
};

#if defined(HTTP_UTIL_X86_SIMD) && (defined(__SSSE3__) || defined(__AVX2__))
static inline __m128i http_util_load12(const u8* p)
{
    const __m128i lo = _mm_loadl_epi64((const __m128i*)p);
    u32 hi;
    memcpy(&hi, p + 8, 4);
    return _mm_unpacklo_epi64(lo, _mm_cvtsi32_si128((int)hi));
}

#if defined(__AVX2__)
/* Load two contiguous 12-byte Base64 input groups into the two 128-bit lanes.
 * One 16-byte load covers bytes 0..15 and an 8-byte load covers bytes 16..23;
 * lane1 is assembled from bytes 12..15 of the first load plus bytes 16..23. */
static inline __m256i http_util_load24_avx2(const u8* p)
{
    const __m128i lo = _mm_loadu_si128((const __m128i*)p);
    const __m128i hi = _mm_loadl_epi64((const __m128i*)(p + 16));
    const __m128i lane1 = _mm_alignr_epi8(hi, lo, 12);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), lane1, 1);
}
#endif

typedef struct {
    __m128i shuf;
    __m128i m0fc0, mul_hi, m003f, mul_lo;
    __m128i c25, c51, c61, c63;
    __m128i c6, c75, c15, c3, c65;
} HttpB64EncSsse3Consts;

static inline HttpB64EncSsse3Consts http_util_b64_enc_consts_ssse3(void)
{
    HttpB64EncSsse3Consts k;
    k.shuf = http_util_opaque128(_mm_set_epi8(
        10, 11, 9, 10, 7, 8, 6, 7, 4, 5, 3, 4, 1, 2, 0, 1));
    k.m0fc0 = http_util_opaque128(_mm_set1_epi32(0x0fc0fc00));
    k.mul_hi = http_util_opaque128(_mm_set1_epi32(0x04000040));
    k.m003f = http_util_opaque128(_mm_set1_epi32(0x003f03f0));
    k.mul_lo = http_util_opaque128(_mm_set1_epi32(0x01000010));
    k.c25 = http_util_opaque128(_mm_set1_epi8(25));
    k.c51 = http_util_opaque128(_mm_set1_epi8(51));
    k.c61 = http_util_opaque128(_mm_set1_epi8(61));
    k.c63 = http_util_opaque128(_mm_set1_epi8(63));
    k.c6  = http_util_opaque128(_mm_set1_epi8(6));
    k.c75 = http_util_opaque128(_mm_set1_epi8(75));
    k.c15 = http_util_opaque128(_mm_set1_epi8(15));
    k.c3  = http_util_opaque128(_mm_set1_epi8(3));
    k.c65 = http_util_opaque128(_mm_set1_epi8(65));
    return k;
}

static PPU_FORCEINLINE __m128i http_util_b64_encode16(
    __m128i input, const HttpB64EncSsse3Consts* k)
{
    input = _mm_shuffle_epi8(input, k->shuf);
    const __m128i t0 = _mm_and_si128(input, k->m0fc0);
    const __m128i t1 = _mm_mulhi_epu16(t0, k->mul_hi);
    const __m128i t2 = _mm_and_si128(input, k->m003f);
    const __m128i t3 = _mm_mullo_epi16(t2, k->mul_lo);
    const __m128i idx = _mm_or_si128(t1, t3);

    const __m128i ge26 = _mm_cmpgt_epi8(idx, k->c25);
    const __m128i ge52 = _mm_cmpgt_epi8(idx, k->c51);
    const __m128i ge62 = _mm_cmpgt_epi8(idx, k->c61);
    const __m128i eq63 = _mm_cmpeq_epi8(idx, k->c63);
    __m128i off = k->c65;
    off = _mm_add_epi8(off, _mm_and_si128(ge26, k->c6));
    off = _mm_sub_epi8(off, _mm_and_si128(ge52, k->c75));
    off = _mm_sub_epi8(off, _mm_and_si128(ge62, k->c15));
    off = _mm_add_epi8(off, _mm_and_si128(eq63, k->c3));
    return _mm_add_epi8(idx, off);
}

static inline void http_util_store12(void* dst, __m128i v)
{
    _mm_storel_epi64((__m128i*)dst, v);
    const u32 tail = (u32)_mm_cvtsi128_si32(_mm_srli_si128(v, 8));
    memcpy((char*)dst + 8, &tail, 4);
}
#endif

#if defined(HTTP_UTIL_X86_SIMD) && !(defined(__SSSE3__) || defined(__AVX2__))
/* Pure SSE2 12-byte -> 16-char encoder: four 24-bit groups are loaded as
 * dwords, split into 6-bit lanes, then shifted into the Base64 alphabet. */
static inline u32 http_util_bswap32(u32 v)
{
#if defined(_MSC_VER)
    return (u32)_byteswap_ulong(v);
#else
    return __builtin_bswap32(v);
#endif
}

typedef struct {
    __m128i m3f, m3f00, m3f0000, m3f000000;
    __m128i c25, c51, c61, c63;
    __m128i c6, c75, c15, c3, c65;
} HttpB64EncSse2Consts;

static inline HttpB64EncSse2Consts http_util_b64_enc_consts_sse2(void)
{
    HttpB64EncSse2Consts k;
    k.m3f       = http_util_opaque128(_mm_set1_epi32(0x3F));
    k.m3f00     = http_util_opaque128(_mm_set1_epi32(0x3F00));
    k.m3f0000   = http_util_opaque128(_mm_set1_epi32(0x003F0000));
    k.m3f000000 = http_util_opaque128(_mm_set1_epi32(0x3F000000));
    k.c25 = http_util_opaque128(_mm_set1_epi8(25));
    k.c51 = http_util_opaque128(_mm_set1_epi8(51));
    k.c61 = http_util_opaque128(_mm_set1_epi8(61));
    k.c63 = http_util_opaque128(_mm_set1_epi8(63));
    k.c6  = http_util_opaque128(_mm_set1_epi8(6));
    k.c75 = http_util_opaque128(_mm_set1_epi8(75));
    k.c15 = http_util_opaque128(_mm_set1_epi8(15));
    k.c3  = http_util_opaque128(_mm_set1_epi8(3));
    k.c65 = http_util_opaque128(_mm_set1_epi8(65));
    return k;
}

static PPU_FORCEINLINE __m128i http_util_b64_encode16_sse2(
    const u8* p, const HttpB64EncSse2Consts* k)
{
    u32 w0, w1, w2, w3;
    memcpy(&w0, p, 4);
    memcpy(&w1, p + 3, 4);
    memcpy(&w2, p + 6, 4);
    memcpy(&w3, p + 8, 4);
    w0 = http_util_bswap32(w0 & 0x00FFFFFFu);
    w1 = http_util_bswap32(w1 & 0x00FFFFFFu);
    w2 = http_util_bswap32(w2 & 0x00FFFFFFu);
    w3 = http_util_bswap32(w3 >> 8);
    const __m128i x = _mm_set_epi32(
        (int)(w3 >> 8), (int)(w2 >> 8), (int)(w1 >> 8), (int)(w0 >> 8));
    const __m128i idx = _mm_or_si128(
        _mm_and_si128(_mm_srli_epi32(x, 18), k->m3f),
        _mm_or_si128(
            _mm_and_si128(_mm_srli_epi32(x, 4), k->m3f00),
            _mm_or_si128(
                _mm_and_si128(_mm_slli_epi32(x, 10), k->m3f0000),
                _mm_and_si128(_mm_slli_epi32(x, 24), k->m3f000000))));

    const __m128i ge26 = _mm_cmpgt_epi8(idx, k->c25);
    const __m128i ge52 = _mm_cmpgt_epi8(idx, k->c51);
    const __m128i ge62 = _mm_cmpgt_epi8(idx, k->c61);
    const __m128i eq63 = _mm_cmpeq_epi8(idx, k->c63);
    __m128i off = k->c65;
    off = _mm_add_epi8(off, _mm_and_si128(ge26, k->c6));
    off = _mm_sub_epi8(off, _mm_and_si128(ge52, k->c75));
    off = _mm_sub_epi8(off, _mm_and_si128(ge62, k->c15));
    off = _mm_add_epi8(off, _mm_and_si128(eq63, k->c3));
    return _mm_add_epi8(idx, off);
}
#endif

#if defined(HTTP_UTIL_X86_SIMD) && defined(__AVX2__)
typedef struct {
    __m256i shuf;
    __m256i m0fc0, mul_hi, m003f, mul_lo;
    __m256i c25, c51, c61, c63;
    __m256i c6, c75, c15, c3, c65;
} HttpB64EncAvx2Consts;

static inline HttpB64EncAvx2Consts http_util_b64_enc_consts_avx2(void)
{
    HttpB64EncAvx2Consts k;
    k.shuf = http_util_opaque256(_mm256_broadcastsi128_si256(
        _mm_set_epi8(10, 11, 9, 10, 7, 8, 6, 7,
                     4, 5, 3, 4, 1, 2, 0, 1)));
    k.m0fc0 = http_util_opaque256(_mm256_set1_epi32(0x0fc0fc00));
    k.mul_hi = http_util_opaque256(_mm256_set1_epi32(0x04000040));
    k.m003f = http_util_opaque256(_mm256_set1_epi32(0x003f03f0));
    k.mul_lo = http_util_opaque256(_mm256_set1_epi32(0x01000010));
    k.c25 = http_util_opaque256(_mm256_set1_epi8(25));
    k.c51 = http_util_opaque256(_mm256_set1_epi8(51));
    k.c61 = http_util_opaque256(_mm256_set1_epi8(61));
    k.c63 = http_util_opaque256(_mm256_set1_epi8(63));
    k.c6  = http_util_opaque256(_mm256_set1_epi8(6));
    k.c75 = http_util_opaque256(_mm256_set1_epi8(75));
    k.c15 = http_util_opaque256(_mm256_set1_epi8(15));
    k.c3  = http_util_opaque256(_mm256_set1_epi8(3));
    k.c65 = http_util_opaque256(_mm256_set1_epi8(65));
    return k;
}

static PPU_FORCEINLINE __m256i http_util_b64_encode32(
    __m256i input, const HttpB64EncAvx2Consts* k)
{
    input = _mm256_shuffle_epi8(input, k->shuf);
    const __m256i t0 = _mm256_and_si256(input, k->m0fc0);
    const __m256i t1 = _mm256_mulhi_epu16(t0, k->mul_hi);
    const __m256i t2 = _mm256_and_si256(input, k->m003f);
    const __m256i t3 = _mm256_mullo_epi16(t2, k->mul_lo);
    const __m256i idx = _mm256_or_si256(t1, t3);

    const __m256i ge26 = _mm256_cmpgt_epi8(idx, k->c25);
    const __m256i ge52 = _mm256_cmpgt_epi8(idx, k->c51);
    const __m256i ge62 = _mm256_cmpgt_epi8(idx, k->c61);
    const __m256i eq63 = _mm256_cmpeq_epi8(idx, k->c63);
    __m256i off = k->c65;
    off = _mm256_add_epi8(off, _mm256_and_si256(ge26, k->c6));
    off = _mm256_sub_epi8(off, _mm256_and_si256(ge52, k->c75));
    off = _mm256_sub_epi8(off, _mm256_and_si256(ge62, k->c15));
    off = _mm256_add_epi8(off, _mm256_and_si256(eq63, k->c3));
    return _mm256_add_epi8(idx, off);
}
#endif

#if defined(HTTP_UTIL_NEON)
static inline uint8x16_t http_util_b64_encode16_neon(uint8x16_t in)
{
    static const u8 shuf[16] = {
        1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10
    };
    const uint8x16_t v = vqtbl1q_u8(in, vld1q_u8(shuf));
    const uint32x4_t d = vreinterpretq_u32_u8(v);
    const uint32x4_t c0 = vandq_u32(vshrq_n_u32(d, 10), vdupq_n_u32(0x3F));
    const uint32x4_t c1 = vandq_u32(vshrq_n_u32(d, 4), vdupq_n_u32(0x3F));
    const uint32x4_t c2 = vorrq_u32(
        vandq_u32(vshlq_n_u32(d, 2), vdupq_n_u32(0x3C)),
        vandq_u32(vshrq_n_u32(d, 22), vdupq_n_u32(0x03)));
    const uint32x4_t c3 = vandq_u32(vshrq_n_u32(d, 16), vdupq_n_u32(0x3F));
    const uint32x4_t o = vorrq_u32(
        c0, vorrq_u32(vshlq_n_u32(c1, 8),
            vorrq_u32(vshlq_n_u32(c2, 16), vshlq_n_u32(c3, 24))));
    const uint8x16_t idx = vreinterpretq_u8_u32(o);

    const uint8x16_t ge26 = vcgeq_u8(idx, vdupq_n_u8(26));
    const uint8x16_t ge52 = vcgeq_u8(idx, vdupq_n_u8(52));
    const uint8x16_t ge62 = vcgeq_u8(idx, vdupq_n_u8(62));
    const uint8x16_t eq63 = vceqq_u8(idx, vdupq_n_u8(63));
    uint8x16_t off = vdupq_n_u8(65);
    off = vaddq_u8(off, vandq_u8(ge26, vdupq_n_u8(6)));
    off = vsubq_u8(off, vandq_u8(ge52, vdupq_n_u8(75)));
    off = vsubq_u8(off, vandq_u8(ge62, vdupq_n_u8(15)));
    off = vaddq_u8(off, vandq_u8(eq63, vdupq_n_u8(3)));
    return vaddq_u8(idx, off);
}
#endif

#if defined(HTTP_UTIL_X86_SIMD) && (defined(__SSSE3__) || defined(__AVX2__))
/* Nibble tables for Base64 decoding: validity is the same bitmask scheme as
 * the URI tables, while value = low_nibble + high_nibble_offset with '/' fixed
 * up by -3 (its low nibble shares 0x2F with no other valid character). */
static const u8 s_b64_ok_lo[16] = {
    0xA8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8, 0xF8,
    0xF8, 0xF8, 0xF0, 0x54, 0x50, 0x50, 0x50, 0x54
};
static const u8 s_b64_ok_bit[16] = {
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
};
static const u8 s_b64_high_off[16] = {
    0, 0, 51, 52, 0xFF, 15, 25, 41,
    0, 0, 0, 0, 0, 0, 0, 0
};

typedef struct {
    __m128i zero, m0f, oklo, okbit, hoff, slash, three;
} HttpB64DecLut128Consts;

static inline HttpB64DecLut128Consts http_util_b64_dec_lut128_consts(void)
{
    HttpB64DecLut128Consts k;
    k.zero = _mm_setzero_si128();
    k.m0f = http_util_opaque128(_mm_set1_epi8(0x0F));
    k.oklo = http_util_opaque128(
        _mm_loadu_si128((const __m128i*)s_b64_ok_lo));
    k.okbit = http_util_opaque128(
        _mm_loadu_si128((const __m128i*)s_b64_ok_bit));
    k.hoff = http_util_opaque128(
        _mm_loadu_si128((const __m128i*)s_b64_high_off));
    k.slash = http_util_opaque128(_mm_set1_epi8('/'));
    k.three = http_util_opaque128(_mm_set1_epi8(3));
    return k;
}

static PPU_FORCEINLINE __m128i http_util_b64_map16_lut(
    __m128i c, __m128i* bad_out, const HttpB64DecLut128Consts* k)
{
    const __m128i low = _mm_and_si128(c, k->m0f);
    const __m128i high = _mm_and_si128(_mm_srli_epi16(c, 4), k->m0f);
    const __m128i cls = _mm_shuffle_epi8(k->oklo, low);
    const __m128i bit = _mm_shuffle_epi8(k->okbit, high);
    *bad_out = _mm_cmpeq_epi8(_mm_and_si128(cls, bit), k->zero);
    __m128i val = _mm_add_epi8(low, _mm_shuffle_epi8(k->hoff, high));
    const __m128i sl = _mm_cmpeq_epi8(c, k->slash);
    val = _mm_sub_epi8(val, _mm_and_si128(sl, k->three));
    return val;
}
#endif

#if defined(HTTP_UTIL_X86_SIMD) && !(defined(__SSSE3__) || defined(__AVX2__))
typedef struct {
    __m128i zero, loA, w25, loa, lod, w9;
    __m128i plus, slash, subLower, add4, m62, m63;
} HttpB64DecMapConsts;

static inline HttpB64DecMapConsts http_util_b64_dec_map_consts(void)
{
    HttpB64DecMapConsts k;
    k.zero = _mm_setzero_si128();
    k.loA = http_util_opaque128(_mm_set1_epi8('A'));
    k.w25 = http_util_opaque128(_mm_set1_epi8(25));
    k.loa = http_util_opaque128(_mm_set1_epi8('a'));
    k.lod = http_util_opaque128(_mm_set1_epi8('0'));
    k.w9  = http_util_opaque128(_mm_set1_epi8(9));
    k.plus = http_util_opaque128(_mm_set1_epi8('+'));
    k.slash = http_util_opaque128(_mm_set1_epi8('/'));
    k.subLower = http_util_opaque128(_mm_set1_epi8(71));
    k.add4 = http_util_opaque128(_mm_set1_epi8(4));
    k.m62 = http_util_opaque128(_mm_set1_epi8(62));
    k.m63 = http_util_opaque128(_mm_set1_epi8(63));
    return k;
}

static PPU_FORCEINLINE __m128i http_util_b64_map16(
    __m128i c, __m128i* valid_out, const HttpB64DecMapConsts* k)
{
    const __m128i upper = _mm_cmpeq_epi8(
        _mm_subs_epu8(_mm_sub_epi8(c, k->loA), k->w25), k->zero);
    const __m128i lower = _mm_cmpeq_epi8(
        _mm_subs_epu8(_mm_sub_epi8(c, k->loa), k->w25), k->zero);
    const __m128i digit = _mm_cmpeq_epi8(
        _mm_subs_epu8(_mm_sub_epi8(c, k->lod), k->w9), k->zero);
    const __m128i plus = _mm_cmpeq_epi8(c, k->plus);
    const __m128i slash = _mm_cmpeq_epi8(c, k->slash);
    const __m128i valid = _mm_or_si128(
        _mm_or_si128(upper, lower),
        _mm_or_si128(digit, _mm_or_si128(plus, slash)));
    __m128i val = _mm_and_si128(upper, _mm_sub_epi8(c, k->loA));
    val = _mm_or_si128(val, _mm_and_si128(
        lower, _mm_sub_epi8(c, k->subLower)));
    val = _mm_or_si128(val, _mm_and_si128(
        digit, _mm_add_epi8(c, k->add4)));
    val = _mm_or_si128(val, _mm_and_si128(plus, k->m62));
    val = _mm_or_si128(val, _mm_and_si128(slash, k->m63));
    *valid_out = valid;
    return val;
}
#endif

#if defined(HTTP_UTIL_X86_SIMD) && defined(__AVX2__)
typedef struct {
    __m256i zero, m0f, oklo, okbit, hoff, slash, three;
    __m256i madd1, madd2, packshuf, perm;
} HttpB64DecAvx2Consts;

static inline HttpB64DecAvx2Consts http_util_b64_dec_avx2_consts(void)
{
    HttpB64DecAvx2Consts k;
    k.zero = _mm256_setzero_si256();
    k.m0f = http_util_opaque256(_mm256_set1_epi8(0x0F));
    k.oklo = http_util_opaque256(_mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i*)s_b64_ok_lo)));
    k.okbit = http_util_opaque256(_mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i*)s_b64_ok_bit)));
    k.hoff = http_util_opaque256(_mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i*)s_b64_high_off)));
    k.slash = http_util_opaque256(_mm256_set1_epi8('/'));
    k.three = http_util_opaque256(_mm256_set1_epi8(3));
    k.madd1 = http_util_opaque256(_mm256_set1_epi32(0x01400140));
    k.madd2 = http_util_opaque256(_mm256_set1_epi32(0x00011000));
    k.packshuf = http_util_opaque256(_mm256_broadcastsi128_si256(
        _mm_setr_epi8(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 15, 15, 15, 15)));
    k.perm = http_util_opaque256(_mm256_setr_epi32(0, 1, 2, 4, 5, 6, 7, 7));
    return k;
}

static PPU_FORCEINLINE __m256i http_util_b64_map32(
    __m256i c, __m256i* bad_out, const HttpB64DecAvx2Consts* k)
{
    const __m256i low = _mm256_and_si256(c, k->m0f);
    const __m256i high = _mm256_and_si256(_mm256_srli_epi16(c, 4), k->m0f);
    const __m256i cls = _mm256_shuffle_epi8(k->oklo, low);
    const __m256i bit = _mm256_shuffle_epi8(k->okbit, high);
    *bad_out = _mm256_cmpeq_epi8(_mm256_and_si256(cls, bit), k->zero);
    __m256i val = _mm256_add_epi8(low, _mm256_shuffle_epi8(k->hoff, high));
    const __m256i sl = _mm256_cmpeq_epi8(c, k->slash);
    val = _mm256_sub_epi8(val, _mm256_and_si256(sl, k->three));
    return val;
}

static PPU_FORCEINLINE __m256i http_util_b64_pack32(
    __m256i idx, const HttpB64DecAvx2Consts* k)
{
    const __m256i t0 = _mm256_maddubs_epi16(idx, k->madd1);
    const __m256i t1 = _mm256_madd_epi16(t0, k->madd2);
    return _mm256_shuffle_epi8(t1, k->packshuf);
}

static inline void http_util_store24_avx2(
    u8* dst, __m256i packed, const HttpB64DecAvx2Consts* k)
{
    const __m256i r = _mm256_permutevar8x32_epi32(packed, k->perm);
    _mm_storeu_si128((__m128i*)dst, _mm256_castsi256_si128(r));
    _mm_storel_epi64((__m128i*)(dst + 16), _mm256_extracti128_si256(r, 1));
}

static inline void http_util_store48_avx2(
    u8* dst, __m256i packed0, __m256i packed1, const HttpB64DecAvx2Consts* k)
{
    const __m256i r0 = _mm256_permutevar8x32_epi32(packed0, k->perm);
    const __m256i r1 = _mm256_permutevar8x32_epi32(packed1, k->perm);
    const __m128i hi0 = _mm256_extracti128_si256(r0, 1);
    const __m128i lo1 = _mm256_castsi256_si128(r1);
    const __m128i hi1 = _mm256_extracti128_si256(r1, 1);
    _mm_storeu_si128((__m128i*)dst, _mm256_castsi256_si128(r0));
    _mm_storeu_si128((__m128i*)(dst + 16), _mm_unpacklo_epi64(hi0, lo1));
    _mm_storeu_si128((__m128i*)(dst + 32), _mm_alignr_epi8(hi1, lo1, 8));
}
#endif

#if defined(HTTP_UTIL_NEON)
static inline uint8x16_t http_util_b64_map16_neon(uint8x16_t c,
                                                   uint8x16_t* valid_out)
{
    const uint8x16_t upper = http_util_range128_neon(c, 'A', 'Z');
    const uint8x16_t lower = http_util_range128_neon(c, 'a', 'z');
    const uint8x16_t digit = http_util_range128_neon(c, '0', '9');
    const uint8x16_t plus = vceqq_u8(c, vdupq_n_u8('+'));
    const uint8x16_t slash = vceqq_u8(c, vdupq_n_u8('/'));
    const uint8x16_t valid = vorrq_u8(
        vorrq_u8(upper, lower),
        vorrq_u8(digit, vorrq_u8(plus, slash)));
    uint8x16_t val = vbslq_u8(upper, vsubq_u8(c, vdupq_n_u8('A')),
                              vdupq_n_u8(0));
    val = vbslq_u8(lower, vsubq_u8(c, vdupq_n_u8(71)), val);
    val = vbslq_u8(digit, vaddq_u8(c, vdupq_n_u8(4)), val);
    val = vbslq_u8(plus, vdupq_n_u8(62), val);
    val = vbslq_u8(slash, vdupq_n_u8(63), val);
    *valid_out = valid;
    return val;
}

/* Pack 16 sextets into 12 output bytes; gather compacts the four 24-bit
 * results stored in the low three bytes of each 32-bit lane. */
static inline uint8x16_t http_util_b64_pack16_neon(uint8x16_t idx)
{
    const uint32x4_t d = vreinterpretq_u32_u8(idx);
    const uint32x4_t o0 = vorrq_u32(
        vandq_u32(vshlq_n_u32(d, 2), vdupq_n_u32(0x000000FCu)),
        vandq_u32(vshrq_n_u32(d, 12), vdupq_n_u32(0x00000003u)));
    const uint32x4_t o1 = vorrq_u32(
        vandq_u32(vshrq_n_u32(d, 4), vdupq_n_u32(0x000000F0u)),
        vandq_u32(vshrq_n_u32(d, 18), vdupq_n_u32(0x0000000Fu)));
    const uint32x4_t o2 = vorrq_u32(
        vandq_u32(vshrq_n_u32(d, 10), vdupq_n_u32(0x000000C0u)),
        vandq_u32(vshrq_n_u32(d, 24), vdupq_n_u32(0x0000003Fu)));
    const uint32x4_t packed = vorrq_u32(o0,
        vorrq_u32(vshlq_n_u32(o1, 8), vshlq_n_u32(o2, 16)));
    static const u8 gather[16] = {
        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0, 0, 0, 0
    };
    return vqtbl1q_u8(vreinterpretq_u8_u32(packed), vld1q_u8(gather));
}

static inline void http_util_store12_neon(u8* dst, uint8x16_t v)
{
    vst1_u8(dst, vget_low_u8(v));
    const u32 tail = vget_lane_u32(vreinterpret_u32_u8(vget_high_u8(v)), 0);
    memcpy(dst + 8, &tail, 4);
}
#endif

#if defined(HTTP_UTIL_X86_SIMD) && (defined(__SSSE3__) || defined(__AVX2__))
static inline __m128i http_util_b64_pack16(__m128i idx)
{
    const __m128i t0 = _mm_maddubs_epi16(idx, _mm_set1_epi32(0x01400140));
    const __m128i t1 = _mm_madd_epi16(t0, _mm_set1_epi32(0x00011000));
    return _mm_shuffle_epi8(t1, _mm_setr_epi8(
        2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 15, 15, 15, 15));
}
#endif

#if defined(HTTP_UTIL_X86_SIMD) && \
    !(defined(__SSSE3__) || defined(__AVX2__))
/* Pure SSE2 pack: two pmaddwd stages assemble four 24-bit results into
 * 32-bit lanes; the caller reorders and stores the three bytes per lane. */
static inline __m128i http_util_b64_pack16_sse2(__m128i idx)
{
    const __m128i zero = _mm_setzero_si128();
    const __m128i weights = _mm_set1_epi32(0x00010040);
    const __m128i lo = _mm_madd_epi16(
        _mm_unpacklo_epi8(idx, zero), weights);
    const __m128i hi = _mm_madd_epi16(
        _mm_unpackhi_epi8(idx, zero), weights);
    const __m128i xlo = _mm_or_si128(
        _mm_slli_epi32(_mm_shuffle_epi32(lo, _MM_SHUFFLE(2, 0, 2, 0)), 12),
        _mm_shuffle_epi32(lo, _MM_SHUFFLE(3, 1, 3, 1)));
    const __m128i xhi = _mm_or_si128(
        _mm_slli_epi32(_mm_shuffle_epi32(hi, _MM_SHUFFLE(2, 0, 2, 0)), 12),
        _mm_shuffle_epi32(hi, _MM_SHUFFLE(3, 1, 3, 1)));
    return _mm_unpacklo_epi64(xlo, xhi);
}

/* Convert four 24-bit lanes to output byte order and store exactly 12 bytes
 * as three dwords, avoiding a stack buffer and scalar byte loop. */
static inline void http_util_store12_sse2_packed(u8* dst, __m128i packed)
{
    const u32 a0 = http_util_bswap32(
        (u32)_mm_cvtsi128_si32(packed)) >> 8;
    const u32 a1 = http_util_bswap32(
        (u32)_mm_cvtsi128_si32(_mm_srli_si128(packed, 4))) >> 8;
    const u32 a2 = http_util_bswap32(
        (u32)_mm_cvtsi128_si32(_mm_srli_si128(packed, 8))) >> 8;
    const u32 a3 = http_util_bswap32(
        (u32)_mm_cvtsi128_si32(_mm_srli_si128(packed, 12))) >> 8;
    const u32 w0 = a0 | (a1 << 24);
    const u32 w1 = (a1 >> 8) | (a2 << 16);
    const u32 w2 = (a2 >> 16) | (a3 << 8);
    memcpy(dst, &w0, 4);
    memcpy(dst + 4, &w1, 4);
    memcpy(dst + 8, &w2, 4);
}
#endif

s32 cellHttpUtilBase64Encode(char* out, u32 outSize,
                              const u8* data, u32 dataSize, u32* written)
{
    if (!out || !data)
        return (s32)CELL_HTTP_UTIL_ERROR_INVALID_PARAM;

    u32 needed = ((dataSize + 2) / 3) * 4;
    if (needed >= outSize)
        return (s32)CELL_HTTP_UTIL_ERROR_NO_BUFFER;

    u32 pos = 0;
    u32 i = 0;
#if defined(HTTP_UTIL_X86_SIMD) && defined(__AVX2__)
    {
        const HttpB64EncAvx2Consts kenc = http_util_b64_enc_consts_avx2();
        while (i + 48u <= dataSize && pos + 64u <= outSize) {
            const __m256i in0 = http_util_load24_avx2(data + i);
            const __m256i in1 = http_util_load24_avx2(data + i + 24);
            _mm256_storeu_si256((__m256i*)(out + pos),
                                http_util_b64_encode32(in0, &kenc));
            _mm256_storeu_si256((__m256i*)(out + pos + 32),
                                http_util_b64_encode32(in1, &kenc));
            i += 48u;
            pos += 64u;
        }
        while (i + 24u <= dataSize && pos + 32u <= outSize) {
            const __m256i in = http_util_load24_avx2(data + i);
            _mm256_storeu_si256((__m256i*)(out + pos),
                                http_util_b64_encode32(in, &kenc));
            i += 24u;
            pos += 32u;
        }
    }
#endif
#if defined(HTTP_UTIL_X86_SIMD) && (defined(__SSSE3__) || defined(__AVX2__))
    {
        const HttpB64EncSsse3Consts kenc = http_util_b64_enc_consts_ssse3();
        while (i + 16u <= dataSize && pos + 16u <= outSize) {
            const __m128i in = _mm_loadu_si128((const __m128i*)(data + i));
            _mm_storeu_si128((__m128i*)(out + pos),
                             http_util_b64_encode16(in, &kenc));
            i += 12u;
            pos += 16u;
        }
        if (i + 12u <= dataSize && pos + 16u <= outSize) {
            const __m128i in = http_util_load12(data + i);
            _mm_storeu_si128((__m128i*)(out + pos),
                             http_util_b64_encode16(in, &kenc));
            i += 12u;
            pos += 16u;
        }
    }
#endif
#if defined(HTTP_UTIL_X86_SIMD) && !(defined(__SSSE3__) || defined(__AVX2__))
    {
        const HttpB64EncSse2Consts kenc = http_util_b64_enc_consts_sse2();
        while (i + 12u <= dataSize && pos + 16u <= outSize) {
            const __m128i res = http_util_b64_encode16_sse2(data + i, &kenc);
            _mm_storeu_si128((__m128i*)(out + pos), res);
            i += 12u;
            pos += 16u;
        }
    }
#endif
#if defined(HTTP_UTIL_NEON)
    /* Full-width loads are safe while 16 bytes remain; lanes 12..15 are
     * ignored by the shuffle. Only the final 12..15-byte chunk needs a copy. */
    while (i + 16u <= dataSize && pos + 16u <= outSize) {
        const uint8x16_t res = http_util_b64_encode16_neon(
            vld1q_u8(data + i));
        vst1q_u8((u8*)(out + pos), res);
        i += 12u;
        pos += 16u;
    }
    while (i + 12u <= dataSize && pos + 16u <= outSize) {
        u8 tmp[16];
        memset(tmp, 0, sizeof(tmp));
        memcpy(tmp, data + i, 12);
        const uint8x16_t res = http_util_b64_encode16_neon(vld1q_u8(tmp));
        vst1q_u8((u8*)(out + pos), res);
        i += 12u;
        pos += 16u;
    }
#endif
    for (; i + 3 <= dataSize; i += 3) {
        u32 n = ((u32)data[i] << 16) |
                ((u32)data[i + 1] << 8) |
                (u32)data[i + 2];
        out[pos + 0] = s_b64_table[(n >> 18) & 0x3F];
        out[pos + 1] = s_b64_table[(n >> 12) & 0x3F];
        out[pos + 2] = s_b64_table[(n >> 6) & 0x3F];
        out[pos + 3] = s_b64_table[n & 0x3F];
        pos += 4;
    }
    if (i < dataSize) {
        u32 n = ((u32)data[i]) << 16;
        if (i + 1 < dataSize) n |= ((u32)data[i + 1]) << 8;
        if (i + 2 < dataSize) n |= data[i + 2];

        out[pos + 0] = s_b64_table[(n >> 18) & 0x3F];
        out[pos + 1] = s_b64_table[(n >> 12) & 0x3F];
        out[pos + 2] = (i + 1 < dataSize) ? s_b64_table[(n >> 6) & 0x3F] : '=';
        out[pos + 3] = (i + 2 < dataSize) ? s_b64_table[n & 0x3F] : '=';
        pos += 4;
    }

    out[pos] = '\0';
    if (written)
        vm_write32((u32)(uintptr_t)written, (u32)pos);

    return CELL_OK;
}

s32 cellHttpUtilBase64Decode(u8* out, u32 outSize,
                              const char* encoded, u32 encodedLen, u32* written)
{
    if (!out || !encoded)
        return (s32)CELL_HTTP_UTIL_ERROR_INVALID_PARAM;

    u32 pos = 0;
    u32 i = 0;
#if defined(HTTP_UTIL_X86_SIMD) && (defined(__SSSE3__) || defined(__AVX2__))
    const HttpB64DecLut128Consts klut = http_util_b64_dec_lut128_consts();
#elif defined(HTTP_UTIL_X86_SIMD)
    const HttpB64DecMapConsts kdec = http_util_b64_dec_map_consts();
#endif
#if defined(HTTP_UTIL_X86_SIMD) && defined(__AVX2__)
    const HttpB64DecAvx2Consts kdec32 = http_util_b64_dec_avx2_consts();
#endif
    while (i < encodedLen) {
#if defined(HTTP_UTIL_X86_SIMD) && defined(__AVX2__)
        if (i + 64u <= encodedLen && pos + 48u <= outSize) {
            __m256i bad0, bad1;
            const __m256i c0 = _mm256_loadu_si256(
                (const __m256i*)(encoded + i));
            const __m256i c1 = _mm256_loadu_si256(
                (const __m256i*)(encoded + i + 32));
            const __m256i idx0 = http_util_b64_map32(c0, &bad0, &kdec32);
            const __m256i idx1 = http_util_b64_map32(c1, &bad1, &kdec32);
            if ((u32)_mm256_movemask_epi8(
                    _mm256_or_si256(bad0, bad1)) == 0u) {
                const __m256i packed0 = http_util_b64_pack32(idx0, &kdec32);
                const __m256i packed1 = http_util_b64_pack32(idx1, &kdec32);
                http_util_store48_avx2(out + pos, packed0, packed1, &kdec32);
                pos += 48u;
                i += 64u;
                continue;
            }
        }
        if (i + 32u <= encodedLen && pos + 24u <= outSize) {
            __m256i bad;
            const __m256i c = _mm256_loadu_si256(
                (const __m256i*)(encoded + i));
            const __m256i idx = http_util_b64_map32(c, &bad, &kdec32);
            if ((u32)_mm256_movemask_epi8(bad) == 0u) {
                const __m256i packed = http_util_b64_pack32(idx, &kdec32);
                http_util_store24_avx2(out + pos, packed, &kdec32);
                pos += 24u;
                i += 32u;
                continue;
            }
        }
#endif
#if defined(HTTP_UTIL_X86_SIMD) && (defined(__SSSE3__) || defined(__AVX2__))
        if (i + 16u <= encodedLen && pos + 12u <= outSize) {
            __m128i bad;
            const __m128i c = _mm_loadu_si128(
                (const __m128i*)(encoded + i));
            const __m128i idx = http_util_b64_map16_lut(c, &bad, &klut);
            if ((u32)_mm_movemask_epi8(bad) == 0u) {
                http_util_store12(out + pos, http_util_b64_pack16(idx));
                pos += 12u;
                i += 16u;
                continue;
            }
        }
#elif defined(HTTP_UTIL_X86_SIMD)
        if (i + 16u <= encodedLen && pos + 12u <= outSize) {
            __m128i valid;
            const __m128i c = _mm_loadu_si128(
                (const __m128i*)(encoded + i));
            const __m128i idx = http_util_b64_map16(c, &valid, &kdec);
            if ((u32)_mm_movemask_epi8(valid) == 0xFFFFu) {
                http_util_store12_sse2_packed(
                    (u8*)(out + pos), http_util_b64_pack16_sse2(idx));
                pos += 12u;
                i += 16u;
                continue;
            }
        }
#endif
#if defined(HTTP_UTIL_NEON)
        if (i + 32u <= encodedLen && pos + 24u <= outSize) {
            uint8x16_t valid0, valid1;
            const uint8x16_t c0 = vld1q_u8((const u8*)(encoded + i));
            const uint8x16_t c1 = vld1q_u8((const u8*)(encoded + i + 16));
            const uint8x16_t idx0 = http_util_b64_map16_neon(c0, &valid0);
            const uint8x16_t idx1 = http_util_b64_map16_neon(c1, &valid1);
            if (vminvq_u8(vandq_u8(valid0, valid1)) == 0xFFu) {
                http_util_store12_neon((u8*)(out + pos),
                    http_util_b64_pack16_neon(idx0));
                http_util_store12_neon((u8*)(out + pos + 12),
                    http_util_b64_pack16_neon(idx1));
                pos += 24u;
                i += 32u;
                continue;
            }
        }
        if (i + 16u <= encodedLen && pos + 12u <= outSize) {
            uint8x16_t valid;
            const uint8x16_t c = vld1q_u8((const u8*)(encoded + i));
            const uint8x16_t idx = http_util_b64_map16_neon(c, &valid);
            if (vminvq_u8(valid) == 0xFFu) {
                http_util_store12_neon((u8*)(out + pos),
                    http_util_b64_pack16_neon(idx));
                pos += 12u;
                i += 16u;
                continue;
            }
        }
#endif
        int a = (i < encodedLen) ? s_b64_val[(u8)encoded[i]] : 0;
        int b = (i + 1 < encodedLen) ? s_b64_val[(u8)encoded[i + 1]] : 0;
        int c = (i + 2 < encodedLen) ? s_b64_val[(u8)encoded[i + 2]] : -1;
        int d = (i + 3 < encodedLen) ? s_b64_val[(u8)encoded[i + 3]] : -1;

        if (a < 0 || b < 0)
            return (s32)CELL_HTTP_UTIL_ERROR_PARSE_FAILED;

        u32 triple = ((u32)a << 18) | ((u32)b << 12);
        if (c >= 0) triple |= ((u32)c << 6);
        if (d >= 0) triple |= (u32)d;

        if (pos >= outSize) return (s32)CELL_HTTP_UTIL_ERROR_NO_BUFFER;
        out[pos++] = (u8)((triple >> 16) & 0xFF);

        if (c >= 0 && pos < outSize)
            out[pos++] = (u8)((triple >> 8) & 0xFF);

        if (d >= 0 && pos < outSize)
            out[pos++] = (u8)(triple & 0xFF);

        i += 4u;
    }

    if (written)
        vm_write32((u32)(uintptr_t)written, (u32)pos);

    return CELL_OK;
}
