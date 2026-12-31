/*
 * ps3recomp - cellVideoOut HLE implementation
 *
 * Video output configuration: resolution, display mode, device info.
 * Defaults to 1280x720 (720p).
 */

#include "cellVideoOut.h"
#include "ps3emu/endian.h"
#include "../../runtime/ppu/ppu_memory.h"   /* vm_base (guest mem) */
#include "../../runtime/ps3_log.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* Portable SIMD selection for the fixed 268-byte device-info copy: x86-64
 * SSE2/AVX2, ARM64 NEON, or the portable word-wise fallback below. */
#if (defined(__aarch64__) || defined(_M_ARM64)) && \
    (defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64))
#  if defined(_MSC_VER)
#    include <arm64_neon.h>
#  else
#    include <arm_neon.h>
#  endif
#  define VOUT_HAVE_NEON 1
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#  include <immintrin.h>
#  if defined(__AVX2__)
#    define VOUT_HAVE_AVX2 1
#  endif
#  if defined(__SSE2__) || defined(_M_X64) || \
      (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#    define VOUT_HAVE_SSE2 1
#  endif
#endif

#if defined(_MSC_VER)
#  define VOUT_LIKELY(x)   (x)
#  define VOUT_UNLIKELY(x) (x)
#  define VOUT_NOINLINE    __declspec(noinline)
#  define VOUT_ALIGN64     __declspec(align(64))
#  define VOUT_LOAD_RLX32(p)    (*(const volatile int32_t*)(p))
#  define VOUT_STORE_RLX32(p,v) (*(volatile int32_t*)(p) = (int32_t)(v))
#  define VOUT_LOAD_RLX_U32(p)    (*(const volatile u32*)(p))
#  define VOUT_STORE_RLX_U32(p,v) (*(volatile u32*)(p) = (u32)(v))
#else
#  define VOUT_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define VOUT_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define VOUT_NOINLINE    __attribute__((noinline, cold))
#  if defined(__GNUC__) || defined(__clang__)
#    define VOUT_ALIGN64 __attribute__((aligned(64)))
#  else
#    define VOUT_ALIGN64
#  endif
#  define VOUT_LOAD_RLX32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#  define VOUT_STORE_RLX32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  define VOUT_LOAD_RLX_U32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#  define VOUT_STORE_RLX_U32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#endif

static int32_t s_vout_verbose = -1;
static inline int vout_log_verbose(void)
{
    int32_t v = VOUT_LOAD_RLX32(&s_vout_verbose);
    if (VOUT_UNLIKELY(v < 0)) {
        const char* e = getenv("PS3_VERBOSE");
        if (e) v = (e[0] && e[0] != '0') ? 1 : 0;
        else   v = !PS3_ISATTY_STDERR();
        VOUT_STORE_RLX32(&s_vout_verbose, v);
    }
    return v;
}

/* Hot call sites only test the cached flag; the one-time getenv()/isatty()
 * probe and the printf live out of line so the query functions stay compact. */
static inline int vout_log_maybe(void)
{
    return VOUT_LOAD_RLX32(&s_vout_verbose) != 0;
}

static VOUT_NOINLINE s32 vout_log_state(u32 videoOut, u32 deviceIndex, s32 result)
{
    if (vout_log_verbose())
        printf("[cellVideoOut] GetState(videoOut=%u, deviceIndex=%u)\n",
               videoOut, deviceIndex);
    return result;
}

static VOUT_NOINLINE s32 vout_log_resolution(u32 resolutionId, u16 w, u16 h)
{
    if (vout_log_verbose())
        printf("[cellVideoOut] GetResolution(id=%u) -> %ux%u\n",
               resolutionId, (u32)w, (u32)h);
    return CELL_OK;
}

static VOUT_NOINLINE s32 vout_log_get_configuration(u32 videoOut, s32 result)
{
    if (vout_log_verbose())
        printf("[cellVideoOut] GetConfiguration(videoOut=%u)\n", videoOut);
    return result;
}

static VOUT_NOINLINE s32 vout_log_device_info(u32 videoOut, u32 deviceIndex,
                                               s32 result)
{
    if (vout_log_verbose())
        printf("[cellVideoOut] GetDeviceInfo(videoOut=%u, deviceIndex=%u)\n",
               videoOut, deviceIndex);
    return result;
}

static VOUT_NOINLINE s32 vout_log_device_count(u32 videoOut, s32 result)
{
    if (vout_log_verbose())
        printf("[cellVideoOut] GetNumberOfDevice(videoOut=%u)\n", videoOut);
    return result;
}

static VOUT_NOINLINE s32 vout_log_resolution_availability(u32 videoOut,
                                                          u32 resolutionId,
                                                          s32 result)
{
    if (vout_log_verbose())
        printf("[cellVideoOut] GetResolutionAvailability(out=%u, res=%u) -> 1\n",
               videoOut, resolutionId);
    return result;
}

/* The generic HLE adapter passes GUEST addresses for pointer args; translate to
 * a host pointer. (Values written through it stay big-endian via ps3_bswap*.) */
#ifndef GUEST_PTR
#define GUEST_PTR(p, T) ((T)((p) ? (void*)(vm_base + (uint32_t)(uintptr_t)(p)) : (void*)0))
#endif

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

/* Packed display-config bytes in guest order: resolutionId | format<<8 |
 * aspect<<16. GetConfiguration/GetState read all three with one relaxed load
 * and Configure updates them with one store instead of three. */
static u32 s_display_fields =
    (u32)CELL_VIDEO_OUT_RESOLUTION_720 |
    ((u32)CELL_VIDEO_OUT_BUFFER_COLOR_FORMAT_X8R8G8B8 << 8) |
    ((u32)CELL_VIDEO_OUT_ASPECT_16_9 << 16);
static u32 s_pitch          = 1280 * 4;

static void get_resolution_wh(u32 resId, u16* w, u16* h);

/* ---------------------------------------------------------------------------
 * Configuration
 * -----------------------------------------------------------------------*/

void cellVideoOut_set_resolution(u8 resolutionId)
{
    const u32 fields = (VOUT_LOAD_RLX_U32(&s_display_fields) & ~0xFFu) |
                        (u32)resolutionId;
    VOUT_STORE_RLX_U32(&s_display_fields, fields);

    /* Update pitch based on resolution (host-endian helper; the public
     * cellVideoOutGetResolution writes guest big-endian now) */
    u16 w, h;
    get_resolution_wh(resolutionId, &w, &h);
    VOUT_STORE_RLX_U32(&s_pitch, (u32)w * 4);
}

/* ---------------------------------------------------------------------------
 * Helpers
 * -----------------------------------------------------------------------*/

/* L1d-resident LUT (56 bytes, 1 cache line) replacing switch. Aligned so it
 * never straddles two lines. Entries pack width (high 16) and height (low 16),
 * so GetResolution can swap the whole pair with one bswap32 and a single guest
 * store. */
static VOUT_ALIGN64 const u32 s_res_lut[14] = {
    (1280u << 16) |  720u, /* 0: UNDEFINED (default) */
    (1920u << 16) | 1080u, /* 1: 1080 */
    (1280u << 16) |  720u, /* 2: 720 */
    (1280u << 16) |  720u, /* 3: unused */
    ( 720u << 16) |  480u, /* 4: 480 */
    ( 720u << 16) |  576u, /* 5: 576 */
    (1280u << 16) |  720u, /* 6: unused */
    (1280u << 16) |  720u, /* 7: unused */
    (1280u << 16) |  720u, /* 8: unused */
    (1280u << 16) |  720u, /* 9: unused */
    (1600u << 16) | 1080u, /* 10: 1600x1080 */
    (1440u << 16) | 1080u, /* 11: 1440x1080 */
    (1280u << 16) | 1080u, /* 12: 1280x1080 */
    ( 960u << 16) | 1080u, /* 13: 960x1080 */
};

typedef char vout_device_info_size_must_be_268[
    (sizeof(CellVideoOutDeviceInfo) == 268u) ? 1 : -1];

static VOUT_ALIGN64 const CellVideoOutDeviceInfo s_default_device_info = {
    /* portType */       CELL_VIDEO_OUT_OUTPUT_HDMI,
    /* colorSpace */     CELL_VIDEO_OUT_COLOR_SPACE_RGB,
    /* latency */        0,
    /* availableModeCount */ 4,
    /* state */          2, /* connected */
    /* rgbOutputRange */ 1,
    /* reserved */       { 0, 0, 0, 0, 0 },
    /* availableModes */ {
        { CELL_VIDEO_OUT_RESOLUTION_480,  CELL_VIDEO_OUT_SCAN_MODE_PROGRESSIVE, 0, CELL_VIDEO_OUT_ASPECT_16_9, { 0, 0 }, 0 },
        { CELL_VIDEO_OUT_RESOLUTION_576,  CELL_VIDEO_OUT_SCAN_MODE_PROGRESSIVE, 0, CELL_VIDEO_OUT_ASPECT_16_9, { 0, 0 }, 0 },
        { CELL_VIDEO_OUT_RESOLUTION_720,  CELL_VIDEO_OUT_SCAN_MODE_PROGRESSIVE, 0, CELL_VIDEO_OUT_ASPECT_16_9, { 0, 0 }, 0 },
        { CELL_VIDEO_OUT_RESOLUTION_1080, CELL_VIDEO_OUT_SCAN_MODE_PROGRESSIVE, 0, CELL_VIDEO_OUT_ASPECT_16_9, { 0, 0 }, 0 },
    }
};

/* Fixed 268-byte guest copy of the default device info: nonzero header+mounts
 * occupy the first 48 bytes; the remaining 220 bytes are zero. One overlapping
 * vector store at the end covers the 12-byte tail, so no scalar store loop or
 * tail memcpy is emitted. */
static inline void vout_store_default_device_info(u8* dst)
{
    const u8* src = (const u8*)&s_default_device_info;
#if defined(VOUT_HAVE_AVX2)
    _mm256_storeu_si256((__m256i*)(void*)dst,
                        _mm256_load_si256((const __m256i*)(const void*)src));
    _mm_storeu_si128((__m128i*)(void*)(dst + 32),
                     _mm_load_si128((const __m128i*)(const void*)(src + 32)));
    {
        const __m256i z = _mm256_setzero_si256();
        _mm256_storeu_si256((__m256i*)(void*)(dst +  48), z);
        _mm256_storeu_si256((__m256i*)(void*)(dst +  80), z);
        _mm256_storeu_si256((__m256i*)(void*)(dst + 112), z);
        _mm256_storeu_si256((__m256i*)(void*)(dst + 144), z);
        _mm256_storeu_si256((__m256i*)(void*)(dst + 176), z);
        _mm256_storeu_si256((__m256i*)(void*)(dst + 208), z);
        _mm256_storeu_si256((__m256i*)(void*)(dst + 236), z);
    }
#elif defined(VOUT_HAVE_SSE2)
    _mm_storeu_si128((__m128i*)(void*)dst,
                     _mm_load_si128((const __m128i*)(const void*)src));
    _mm_storeu_si128((__m128i*)(void*)(dst + 16),
                     _mm_load_si128((const __m128i*)(const void*)(src + 16)));
    _mm_storeu_si128((__m128i*)(void*)(dst + 32),
                     _mm_load_si128((const __m128i*)(const void*)(src + 32)));
    {
        const __m128i z = _mm_setzero_si128();
        for (u32 off = 48; off < 252; off += 16)
            _mm_storeu_si128((__m128i*)(void*)(dst + off), z);
        _mm_storeu_si128((__m128i*)(void*)(dst + 252), z);
    }
#elif defined(VOUT_HAVE_NEON)
    vst1q_u8(dst,      vld1q_u8(src));
    vst1q_u8(dst + 16, vld1q_u8(src + 16));
    vst1q_u8(dst + 32, vld1q_u8(src + 32));
    {
        const uint8x16_t z = vdupq_n_u8(0);
        for (u32 off = 48; off < 252; off += 16)
            vst1q_u8(dst + off, z);
        vst1q_u8(dst + 252, z);
    }
#else
    u64 lo, hi;
#define VOUT_COPY16(off) \
    memcpy(&lo, src + (off) + 0, sizeof(lo)); \
    memcpy(&hi, src + (off) + 8, sizeof(hi)); \
    memcpy(dst + (off) + 0, &lo, sizeof(lo)); \
    memcpy(dst + (off) + 8, &hi, sizeof(hi))
    VOUT_COPY16(0);   VOUT_COPY16(16);  VOUT_COPY16(32);  VOUT_COPY16(48);
    VOUT_COPY16(64);  VOUT_COPY16(80);  VOUT_COPY16(96);  VOUT_COPY16(112);
    VOUT_COPY16(128); VOUT_COPY16(144); VOUT_COPY16(160); VOUT_COPY16(176);
    VOUT_COPY16(192); VOUT_COPY16(208); VOUT_COPY16(224); VOUT_COPY16(240);
#undef VOUT_COPY16
    u64 tail8;
    memcpy(&tail8, src + 256, sizeof(tail8));
    memcpy(dst + 256, &tail8, sizeof(tail8));
    u32 tail4;
    memcpy(&tail4, src + 264, sizeof(tail4));
    memcpy(dst + 264, &tail4, sizeof(tail4));
#endif
}

static inline u32 get_resolution_packed(u32 resId)
{
    u32 idx = (resId < 14u) ? resId : 0u;
    return s_res_lut[idx];
}

static inline void get_resolution_wh(u32 resId, u16* w, u16* h)
{
    const u32 wh = get_resolution_packed(resId);
    *w = (u16)(wh >> 16);
    *h = (u16)wh;
}

/* Shared implementation of Configure. The out-values are only populated for
 * the cold verbose wrapper; passing NULL from the hot entry point lets the
 * compiler fold every branch away. */
static inline s32 vout_configure_apply(u32 videoOut,
                                       CellVideoOutConfiguration* config,
                                       u32* out_resolutionId,
                                       u32* out_colorFormat,
                                       u32* out_aspect,
                                       u32* out_pitch)
{
    if (VOUT_UNLIKELY(!config))
        return CELL_VIDEO_OUT_ERROR_ILLEGAL_PARAMETER;
    if (VOUT_UNLIKELY(videoOut != CELL_VIDEO_OUT_PRIMARY))
        return CELL_VIDEO_OUT_ERROR_UNSUPPORTED_VIDEO_OUT;

    config = GUEST_PTR(config, CellVideoOutConfiguration*);
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    const u32 resolutionId = config->resolutionId;
    const u32 colorFormat  = config->format;
    const u32 aspect       = config->aspect;
    const u32 fields       = resolutionId | (colorFormat << 8) | (aspect << 16);
    const u32 pitch_raw    = config->pitch;
#else
    /* config is a guest BE struct: on little-endian hosts read the three
     * leading byte fields as one word and the pitch at +12 (memcpy keeps the
     * unaligned guest reads safe). */
    const u8* cfgp = (const u8*)config;
    u32 head;
    u32 pitch_raw;
    memcpy(&head, cfgp, sizeof(head));          /* resolutionId, format, aspect, reserved */
    memcpy(&pitch_raw, cfgp + 12, sizeof(pitch_raw));
    const u32 fields       = head & 0x00FFFFFFu;
    const u32 resolutionId = fields & 0xFFu;
    const u32 colorFormat  = (fields >> 8) & 0xFFu;
    const u32 aspect       = (fields >> 16) & 0xFFu;
#endif

    VOUT_STORE_RLX_U32(&s_display_fields, fields);

    u32 pitch = ps3_bswap32(pitch_raw);
    if (VOUT_UNLIKELY(pitch == 0)) {
        u16 w, h;
        get_resolution_wh(resolutionId, &w, &h);
        pitch = (u32)w * 4;
    }
    VOUT_STORE_RLX_U32(&s_pitch, pitch);

    if (out_resolutionId) *out_resolutionId = resolutionId;
    if (out_colorFormat)  *out_colorFormat  = colorFormat;
    if (out_aspect)       *out_aspect       = aspect;
    if (out_pitch)        *out_pitch        = pitch;
    return CELL_OK;
}

/* Cold verbose arm: keeps every logging call (and its printf argument frame)
 * out of Configure's hot path for both GCC and Clang. */
static VOUT_NOINLINE s32 vout_configure_logged(u32 videoOut,
                                               CellVideoOutConfiguration* config)
{
    u32 resolutionId = 0, colorFormat = 0, aspect = 0, pitch = 0;
    const s32 rc = vout_configure_apply(videoOut, config,
                                        &resolutionId, &colorFormat,
                                        &aspect, &pitch);
    if (vout_log_verbose()) {
        printf("[cellVideoOut] Configure(videoOut=%u)\n", videoOut);
        if (rc == CELL_OK)
            printf("[cellVideoOut] Configure: resId=%u, format=%u, aspect=%u, pitch=%u\n",
                   resolutionId, colorFormat, aspect, pitch);
    }
    return rc;
}

/* ---------------------------------------------------------------------------
 * API implementations
 * ----------------------------------------------------------------------- */

s32 cellVideoOutGetState(u32 videoOut, u32 deviceIndex, CellVideoOutState* state)
{
    s32 result;
    if (VOUT_UNLIKELY(!state)) {
        result = CELL_VIDEO_OUT_ERROR_ILLEGAL_PARAMETER;
    } else if (VOUT_LIKELY(videoOut == CELL_VIDEO_OUT_PRIMARY)) {
        /* PRIMARY (0) is the default; SECONDARY (1) is the only other valid
         * output. Test PRIMARY first so the common path is one compare.
         * state=0 (ENABLED; PhyreEngine gates RT config on ENABLED),
         * colorSpace=RGB; displayMode: resolutionId, scanMode=PROGRESSIVE,
         * conversion=0, aspect=16:9, refreshRates=be16(0x0001) (59.94Hz flag).
         * Pack both 8-byte halves so every compiler emits two wide guest
         * stores instead of byte stores. */
        u8* dst = vm_base + (uint32_t)(uintptr_t)state;
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        static const u8 hdr[8] = { 0, CELL_VIDEO_OUT_COLOR_SPACE_RGB, 0, 0, 0, 0, 0, 0 };
        u8 dm[8];
        dm[0] = (u8)VOUT_LOAD_RLX_U32(&s_display_fields);
        dm[1] = CELL_VIDEO_OUT_SCAN_MODE_PROGRESSIVE;
        dm[2] = 0;
        dm[3] = CELL_VIDEO_OUT_ASPECT_16_9;
        dm[4] = 0;
        dm[5] = 0;
        dm[6] = 0x00;
        dm[7] = 0x01;
        memcpy(dst + 0, hdr, sizeof(hdr));
        memcpy(dst + 8, dm, sizeof(dm));
#else
        const u64 hdr = (u64)(u32)CELL_VIDEO_OUT_COLOR_SPACE_RGB << 8;
        const u64 dm = (u64)(u8)VOUT_LOAD_RLX_U32(&s_display_fields)
                     | ((u64)CELL_VIDEO_OUT_SCAN_MODE_PROGRESSIVE << 8)
                     | ((u64)CELL_VIDEO_OUT_ASPECT_16_9 << 24)
                     | (1ull << 56);
        memcpy(dst + 0, &hdr, sizeof(hdr));
        memcpy(dst + 8, &dm, sizeof(dm));
#endif
        result = CELL_OK;
    } else if (videoOut == CELL_VIDEO_OUT_SECONDARY) {
        u8* dst = vm_base + (uint32_t)(uintptr_t)state;
        memset(dst, 0, sizeof(CellVideoOutState));
        result = CELL_OK;
    } else {
        result = CELL_VIDEO_OUT_ERROR_UNSUPPORTED_VIDEO_OUT;
    }

    if (VOUT_UNLIKELY(vout_log_maybe()))
        return vout_log_state(videoOut, deviceIndex, result);
    return result;
}

s32 cellVideoOutGetResolution(u32 resolutionId, CellVideoOutResolution* resolution)
{
    if (VOUT_UNLIKELY(!resolution))
        return CELL_VIDEO_OUT_ERROR_ILLEGAL_PARAMETER;

    /* The out-struct lives in guest memory: fields are big-endian.
     * (Host-endian writes here fed the game byte-swapped width/height —
     * 0xD002x0xE001 instead of 720x480 — which wrecked its display-buffer
     * setup.) Pack width/height into one word and store it in one shot. */
    const u32 packed = get_resolution_packed(resolutionId);
    const u32 guest_wh = ps3_bswap32(packed);
    u8* dst = vm_base + (uint32_t)(uintptr_t)resolution;
    memcpy(dst, &guest_wh, sizeof(guest_wh));

    if (VOUT_UNLIKELY(vout_log_maybe()))
        return vout_log_resolution(resolutionId,
                                   (u16)(packed >> 16), (u16)packed);
    return CELL_OK;
}

s32 cellVideoOutConfigure(u32 videoOut, CellVideoOutConfiguration* config,
                            void* option, u32 waitForEvent)
{
    (void)option;
    (void)waitForEvent;

    if (VOUT_UNLIKELY(vout_log_maybe()))
        return vout_configure_logged(videoOut, config);
    return vout_configure_apply(videoOut, config, NULL, NULL, NULL, NULL);
}

s32 cellVideoOutGetConfiguration(u32 videoOut, CellVideoOutConfiguration* config,
                                   void* option)
{
    (void)option;

    s32 result;
    if (VOUT_UNLIKELY(!config)) {
        result = CELL_VIDEO_OUT_ERROR_ILLEGAL_PARAMETER;
    } else if (VOUT_UNLIKELY(videoOut != CELL_VIDEO_OUT_PRIMARY)) {
        result = CELL_VIDEO_OUT_ERROR_UNSUPPORTED_VIDEO_OUT;
    } else {
        /* Guest config is 16 bytes: three u8 fields, nine zero reserved bytes,
         * and a big-endian pitch. Pack into two words so it stores without a
         * local aggregate/stack-protector frame. */
        const u32 fields = VOUT_LOAD_RLX_U32(&s_display_fields);
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        const u64 lo = ((u64)(u8)fields << 56)
                     | ((u64)(u8)(fields >> 8) << 48)
                     | ((u64)(u8)(fields >> 16) << 40);
        const u64 hi = (u64)VOUT_LOAD_RLX_U32(&s_pitch);
#else
        const u64 lo = (u64)(fields & 0x00FFFFFFu);
        const u64 hi = (u64)ps3_bswap32(VOUT_LOAD_RLX_U32(&s_pitch)) << 32;
#endif
        u8* dst = vm_base + (uint32_t)(uintptr_t)config;
        memcpy(dst, &lo, sizeof(lo));
        memcpy(dst + 8, &hi, sizeof(hi));
        result = CELL_OK;
    }

    if (VOUT_UNLIKELY(vout_log_maybe()))
        return vout_log_get_configuration(videoOut, result);
    return result;
}

s32 cellVideoOutGetDeviceInfo(u32 videoOut, u32 deviceIndex,
                               CellVideoOutDeviceInfo* info)
{
    s32 result;
    if (VOUT_UNLIKELY(!info)) {
        result = CELL_VIDEO_OUT_ERROR_ILLEGAL_PARAMETER;
    } else if (VOUT_UNLIKELY(videoOut != CELL_VIDEO_OUT_PRIMARY)) {
        result = CELL_VIDEO_OUT_ERROR_UNSUPPORTED_VIDEO_OUT;
    } else {
        /* Copy the fixed 268-byte guest device info with the target's widest
         * portable vector path so the hot path stays a leaf; the SIMD helper
         * falls back to unrolled word copies on other targets. */
        u8* dst = vm_base + (uint32_t)(uintptr_t)info;
        vout_store_default_device_info(dst);
        result = CELL_OK;
    }

    if (VOUT_UNLIKELY(vout_log_maybe()))
        return vout_log_device_info(videoOut, deviceIndex, result);
    return result;
}

s32 cellVideoOutGetNumberOfDevice(u32 videoOut)
{
    const s32 result = (videoOut == CELL_VIDEO_OUT_PRIMARY) ? 1 : 0;
    if (VOUT_UNLIKELY(vout_log_maybe()))
        return vout_log_device_count(videoOut, result);
    return result;
}

/* Is (resolutionId, aspect) available on this output? Return 1 (available) for
 * the primary output. A 0 here makes the game skip its display-buffer/tile
 * setup, leaving a null render object it later dereferences. */
s32 cellVideoOutGetResolutionAvailability(u32 videoOut, u32 resolutionId,
                                          u32 aspect, u32 option)
{
    (void)aspect; (void)option;
    const s32 result = (videoOut == CELL_VIDEO_OUT_PRIMARY) ? 1 : 0;
    if (VOUT_UNLIKELY(vout_log_maybe()))
        return vout_log_resolution_availability(videoOut, resolutionId, result);
    return result;
}
