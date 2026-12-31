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

/* ---------------------------------------------------------------------------
 * Internal helpers
 * -----------------------------------------------------------------------*/

static const char s_hex[] = "0123456789ABCDEF";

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
    port = 0;

    const char* p = url;

    /* Scheme (http, https, etc.) */
    const char* colon = strstr(p, "://");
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
    for (const char* q = p; *q; q++) {
        if (*q == '@') {
            at = q;
            break;
        }
        if (*q == '/')
            break;
        if (*q == ':' && !user_colon)
            user_colon = q;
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
     * finding its end in a single pass. */
    const char* host_start = p;
    const char* host_end = p;
    const char* port_colon = NULL;
    while (*host_end && *host_end != '/' && *host_end != '?' && *host_end != '#') {
        if (*host_end == ':')
            port_colon = host_end;
        host_end++;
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
        if (strcmp(uri->scheme, "https") == 0)
            port = 443;
        else if (strcmp(uri->scheme, "http") == 0)
            port = 80;
    }

    p = host_end;

    /* Path */
    if (*p == '/') {
        const char* path_end = p;
        while (*path_end && *path_end != '?' && *path_end != '#')
            path_end++;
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
        size_t qlen = strcspn(p, "#");
        const char* q_end = p + qlen;
        if (qlen >= sizeof(uri->query)) qlen = sizeof(uri->query) - 1;
        memcpy(uri->query, p, qlen);
        uri->query[qlen] = '\0';
        p = q_end;
    }

    /* Fragment */
    if (*p == '#') {
        p++;
        size_t flen = 0;
        const size_t fcap = sizeof(uri->fragment) - 1;
        while (flen < fcap && p[flen])
            flen++;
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
    u32 default_port = (strcmp(uri->scheme, "https") == 0) ? 443u : 80u;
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

/* Host-pointer core, shared by the guest entry point and by
 * cellHttpUtilFormUrlEncode.
 *
 * FormUrlEncode used to call cellHttpUtilEscapeUri directly, which is an HLE
 * ENTRY POINT: it translates its arguments as guest EAs. Two of the three
 * pointers it was handed were already host pointers (out, and the address of a
 * local u32 for `written`), so translating them a second time sent the escaped
 * output and its length somewhere else entirely. An entry point cannot be
 * called from inside the library it lives in. */
static s32 http_escape_uri_host(char* out, u32 outSize,
                                const u8* src, u32 srcSize, u32* written)
{
    if (!out || !src)
        return (s32)CELL_HTTP_UTIL_ERROR_INVALID_PARAM;

    u32 pos = 0;
    for (u32 i = 0; i < srcSize; i++) {
        const u8 c = src[i];
        if (s_uri_unreserved[c]) {
            if (pos >= outSize)
                return (s32)CELL_HTTP_UTIL_ERROR_NO_BUFFER;
            out[pos++] = (char)c;
        } else {
            if (pos + 3 > outSize)
                return (s32)CELL_HTTP_UTIL_ERROR_NO_BUFFER;
            out[pos++] = '%';
            out[pos++] = s_hex[(c >> 4) & 0xF];
            out[pos++] = s_hex[c & 0xF];
        }
    }

    if (pos < outSize)
        out[pos] = '\0';

    if (written)
        *written = pos;

    return CELL_OK;
}

s32 cellHttpUtilEscapeUri(char* out, u32 outSize,
                           const u8* src, u32 srcSize, u32* written)
{
    u32 n = 0;
    s32 rc = http_escape_uri_host(GUEST_PTR(out, char*), outSize,
                                  GUEST_PTR(src, const u8*), srcSize, &n);
    if (rc == CELL_OK && written)
        vm_write32((u32)(uintptr_t)written, n);
    return rc;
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

    u32 srcSize = (u32)strlen(src);
    u32 pos = 0;
    for (u32 i = 0; i < srcSize; i++) {
        if (out && pos >= outSize)
            return (s32)CELL_HTTP_UTIL_ERROR_NO_BUFFER;

        const u8 c = (u8)src[i];
        u8 decoded;
        if (c == '%' && i + 2 < srcSize) {
            int hi = s_hex_val[(u8)src[i + 1]];
            int lo = s_hex_val[(u8)src[i + 2]];
            if (hi >= 0 && lo >= 0) {
                decoded = (u8)((hi << 4) | lo);
                i += 2;
            } else {
                decoded = c;
            }
        } else {
            decoded = c;
        }

        if (out)
            out[pos] = decoded;
        pos++;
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

    u32 key_esc_len = outSize;
    u32 pos = 0;

    /* Encode key */
    s32 rc = http_escape_uri_host(out, outSize, (const u8*)key,
                                    (u32)strlen(key), &key_esc_len);
    if (rc != CELL_OK) return rc;
    pos = key_esc_len;

    /* = */
    if (pos >= outSize)
        return (s32)CELL_HTTP_UTIL_ERROR_NO_BUFFER;
    out[pos++] = '=';

    /* Encode value */
    u32 val_esc_len = outSize - pos;
    rc = http_escape_uri_host(out + pos, outSize - pos, (const u8*)value,
                                (u32)strlen(value), &val_esc_len);
    if (rc != CELL_OK) return rc;
    pos += val_esc_len;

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
    for (u32 i = 0; i < encodedLen; i += 4) {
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
    }

    if (written)
        vm_write32((u32)(uintptr_t)written, (u32)pos);

    return CELL_OK;
}
