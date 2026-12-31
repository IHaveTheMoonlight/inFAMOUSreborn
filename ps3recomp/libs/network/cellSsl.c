/*
 * ps3recomp - cellSsl HLE implementation
 *
 * Stub SSL module. Init/End lifecycle works, certificate functions
 * return empty data, and RNG uses host OS entropy.
 */

#include "cellSsl.h"
#include "../../runtime/ppu/ppu_memory.h"   /* vm_write32 -- out-params are guest EAs */
#include <stdio.h>
#include <stdlib.h>   /* getenv */
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#  define SSL_LOAD_RLX32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#  define SSL_STORE_RLX32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#else
#  define SSL_LOAD_RLX32(p)    (*(const volatile int*)(p))
#  define SSL_STORE_RLX32(p,v) (*(volatile int*)(p) = (int)(v))
#endif

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables per-call logs. */
static int s_ssl_trace = -1;
static PPU_MEM_NOINLINE int ssl_trace_resolve(void)
{
    const char* e = getenv("PS3_VERBOSE");
    const int v = (e && e[0] && e[0] != '0') ? 1 : 0;
    SSL_STORE_RLX32(&s_ssl_trace, v);
    return v;
}
static PPU_FORCEINLINE int ssl_trace_on(void)
{
    const int v = SSL_LOAD_RLX32(&s_ssl_trace);
    if (PPU_MEM_UNLIKELY(v < 0))
        return ssl_trace_resolve();
    return v;
}

/* Cold trace helpers keep formatting/code size out of the hot frames. */
static PPU_MEM_NOINLINE void ssl_trace_init(u32 poolSize)
{
    printf("[cellSsl] Init(poolSize=%u)\n", poolSize);
}
static PPU_MEM_NOINLINE void ssl_trace_end(void)
{
    printf("[cellSsl] End()\n");
}
static PPU_MEM_NOINLINE void ssl_trace_cert_loader(u64 flags)
{
    printf("[cellSsl] CertificateLoader(flags=0x%llX)\n",
           (unsigned long long)flags);
}
static PPU_MEM_NOINLINE void ssl_trace_cert_serial(void)
{
    printf("[cellSsl] CertGetSerialNumber()\n");
}
static PPU_MEM_NOINLINE void ssl_trace_cert_public_key(void)
{
    printf("[cellSsl] CertGetPublicKey()\n");
}

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
#else
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/random.h>
#endif
#endif

/* Cold fallback fill when no host entropy source is available. */
static PPU_MEM_NOINLINE void ssl_fill_pseudo(u8* buf, u32 size)
{
    for (u32 i = 0; i < size; i++)
        buf[i] = (u8)(i * 37 + 13);
}

#ifndef _WIN32
/* Cold /dev/urandom + pseudo fallback kept out of the getrandom hot path. */
static PPU_MEM_NOINLINE void ssl_fill_fallback(u8* buf, u32 filled, u32 size)
{
    const int fd = open("/dev/urandom", O_RDONLY);
    if (fd >= 0) {
        ssize_t ignored = read(fd, buf + filled, (size_t)(size - filled));
        (void)ignored;
        close(fd);
    } else {
        ssl_fill_pseudo(buf + filled, size - filled);
    }
}
#endif

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

static int s_ssl_initialized = 0;

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

s32 cellSslInit(void* pool, u32 poolSize)
{
    (void)pool;
    if (PPU_MEM_UNLIKELY(ssl_trace_on()))
        ssl_trace_init(poolSize);

    if (PPU_MEM_UNLIKELY(SSL_LOAD_RLX32(&s_ssl_initialized)))
        return (s32)CELL_SSL_ERROR_ALREADY_INITIALIZED;

    SSL_STORE_RLX32(&s_ssl_initialized, 1);
    return CELL_OK;
}

s32 cellSslEnd(void)
{
    if (PPU_MEM_UNLIKELY(ssl_trace_on()))
        ssl_trace_end();

    if (PPU_MEM_UNLIKELY(!SSL_LOAD_RLX32(&s_ssl_initialized)))
        return (s32)CELL_SSL_ERROR_NOT_INITIALIZED;

    SSL_STORE_RLX32(&s_ssl_initialized, 0);
    return CELL_OK;
}

s32 cellSslCertificateLoader(u64 flags, char* buffer, u32 size, u32* required)
{
    (void)buffer; (void)size;
    if (PPU_MEM_UNLIKELY(ssl_trace_on()))
        ssl_trace_cert_loader(flags);
    if (required)
        vm_write32((uint32_t)(uintptr_t)required, 0);  /* required is a guest EA -> write guest mem, not host deref */
    return CELL_OK;
}

s32 cellSslCertGetSerialNumber(CellSslCertId certId, u8* serial, u32* serialSize)
{
    (void)certId;
    if (PPU_MEM_UNLIKELY(ssl_trace_on()))
        ssl_trace_cert_serial();

    if (PPU_MEM_UNLIKELY(!serial || !serialSize))
        return (s32)CELL_SSL_ERROR_INVALID_ARG;

    /* Fake serial number */
    if (vm_read32((u32)(uintptr_t)serialSize) >= 4) {
        static const u8 serial_id[4] = { 0x01, 0x00, 0x00, 0x01 };
        memcpy(serial, serial_id, sizeof(serial_id));
        vm_write32((u32)(uintptr_t)serialSize, 4);
    }
    return CELL_OK;
}

s32 cellSslCertGetPublicKey(CellSslCertId certId, u8* key, u32* keySize)
{
    (void)certId;
    (void)key;
    if (PPU_MEM_UNLIKELY(ssl_trace_on()))
        ssl_trace_cert_public_key();

    if (keySize)
        vm_write32((u32)(uintptr_t)keySize, (u32)0);

    return CELL_OK;
}

s32 cellSslCertGetNotBefore(CellSslCertId certId, u64* time)
{
    (void)certId;
    if (PPU_MEM_UNLIKELY(!time)) return (s32)CELL_SSL_ERROR_INVALID_ARG;
    vm_write64((u32)(uintptr_t)time, (u64)0);
    return CELL_OK;
}

s32 cellSslCertGetNotAfter(CellSslCertId certId, u64* time)
{
    (void)certId;
    if (PPU_MEM_UNLIKELY(!time)) return (s32)CELL_SSL_ERROR_INVALID_ARG;
    vm_write64((u32)(uintptr_t)time, (u64)0xFFFFFFFFFFFFFFFFULL);
    return CELL_OK;
}

s32 cellSslGetRandomNumber(u8* buf, u32 size)
{
    if (PPU_MEM_UNLIKELY(!buf || size == 0))
        return (s32)CELL_SSL_ERROR_INVALID_ARG;

#ifdef _WIN32
    NTSTATUS status = BCryptGenRandom(NULL, buf, size,
                                       BCRYPT_USE_SYSTEM_PREFERRED_RNG);
    if (PPU_MEM_UNLIKELY(status != 0)) {
        /* Fallback: fill with pseudo-random */
        ssl_fill_pseudo(buf, size);
    }
#else
#if defined(__linux__)
    u32 got = 0;
    while (got < size) {
        const ssize_t r = getrandom(buf + got, (size_t)(size - got), 0);
        if (PPU_MEM_UNLIKELY(r <= 0)) {
            if (r < 0 && errno == EINTR)
                continue;
            break;
        }
        got += (u32)r;
    }
    u32 filled = got;
#else
    u32 filled = 0;
#endif
    if (PPU_MEM_UNLIKELY(filled < size))
        ssl_fill_fallback(buf, filled, size);
#endif

    return CELL_OK;
}
