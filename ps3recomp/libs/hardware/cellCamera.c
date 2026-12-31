/*
 * ps3recomp - cellCamera HLE: VIRTUAL PlayStation Eye.
 *
 * Reports an EyeToy2 and serves synthetic RAW8 Bayer frames (animated test
 * pattern) so camera-driven titles run without hardware -- the SDK
 * ImageProcessing samples (demosaic/wave/fire) are EyeToy image-effect demos
 * whose whole input is the camera; with the old "no device" stub they exit(1)
 * at boot.
 *
 * Contract implemented (from ImageProcessing/demosaic HqShow.cpp + SDK
 * cell/camera.h):
 *   - cellCameraOpenEx(dev, CellCameraInfoEx*): the app fills format/
 *     resolution/framerate/info_ver/container; the LIBRARY fills buffer
 *     (frame memory it owns), bytesize, width, height, dev_num, guid,
 *     read_mode, pbuf[].
 *   - cellCameraRead(dev, u32* frame, u32* bytesread): 3-arg form; frame data
 *     appears in info->buffer.
 *   - IsAttached/IsAvailable/GetType gate the app's attach-wait loop.
 *
 * The frame buffer lives at a fixed guest EA (like the GCM label window):
 * writes go through vm_base so lifted code reads them back byte-exact.
 */

#include "cellCamera.h"
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include "../../runtime/ppu/ppu_memory.h"   /* inline big-endian guest stores, vm_base */

/* Fixed guest EA for the virtual camera's frame memory (RAW8 VGA = 300KB).
 * 0x032xxxxx sits after the GCM label (0x03000000) / control (0x03002000)
 * windows and below typical title mappings. */
#define CAM_BUFFER_GUEST_EA  0x03200000u
#define CAM_W 640
#define CAM_H 480
#define CAM_SQUARE 96

/* Portable SIMD selection for the static frame base and square overlay:
 * x86-64 SSE2/AVX2, ARM64 NEON, or the portable word-wise fallback below. */
#if (defined(__aarch64__) || defined(_M_ARM64)) && \
    (defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64))
#  if defined(_MSC_VER)
#    include <arm64_neon.h>
#  else
#    include <arm_neon.h>
#  endif
#  define CAM_HAVE_NEON 1
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#  include <immintrin.h>
#  if defined(__AVX2__)
#    define CAM_HAVE_AVX2 1
#  endif
#  if defined(__SSE2__) || defined(_M_X64) || \
      (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#    define CAM_HAVE_SSE2 1
#  endif
#endif

/* SDK enum values (cell/camera.h): CellCameraType EYETOY2 = 2;
 * CellCameraFormat RAW8 = 2; CellCameraResolution VGA = 1. (This header's
 * legacy defines predate the SDK check -- use the SDK values.) */
#define SDK_CAMERA_EYETOY2 2

static int s_initialized = 0;
static int s_open        = 0;
static int s_started     = 0;
static u32 s_frame       = 0;

#if defined(_MSC_VER)
#define CAM_NOINLINE      __declspec(noinline)
#define CAM_COLD_NOINLINE __declspec(noinline)
#define CAM_ALIGN64       __declspec(align(64))
#elif defined(__GNUC__) || defined(__clang__)
#define CAM_NOINLINE      __attribute__((noinline))
#define CAM_COLD_NOINLINE __attribute__((noinline, cold))
#define CAM_ALIGN64       _Alignas(64)
#else
#define CAM_NOINLINE
#define CAM_COLD_NOINLINE
#define CAM_ALIGN64
#endif

#if defined(__GNUC__) || defined(__clang__)
#define CAM_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define CAM_UNLIKELY(x) (x)
#endif

/* Compile-time big-endian guest word for the static CellCameraInfoEx images. */
#define CAM_BE32(x) ((((u32)(x) & 0x000000FFu) << 24) | \
                    (((u32)(x) & 0x0000FF00u) << 8)  | \
                    (((u32)(x) & 0x00FF0000u) >> 8)  | \
                    (((u32)(x) & 0xFF000000u) >> 24))

/* Constant OpenEx fields (all 4-byte, 32-bit guest ABI). The 24-byte head
 * covers buffer..guid at +12..+35; the 12-byte tail covers read_mode/pbuf[]
 * at +44..+55. info_ver/container at +36/+40 stay caller-owned. Storing each
 * contiguous run with one vm_memcpy_to replaces nine separate vm_write32
 * coherence probes. */
static const u32 s_cam_open_head[6] = {
    CAM_BE32(CAM_BUFFER_GUEST_EA),  /* buffer   */
    CAM_BE32(CAM_W * CAM_H),        /* bytesize */
    CAM_BE32(CAM_W),                /* width    */
    CAM_BE32(CAM_H),                /* height   */
    CAM_BE32(0),                    /* dev_num  */
    CAM_BE32(0x00EE7031u),          /* guid     */
};
static const u32 s_cam_open_tail[3] = {
    CAM_BE32(0),                    /* read_mode: direct buffer */
    CAM_BE32(CAM_BUFFER_GUEST_EA),  /* pbuf[0]  */
    CAM_BE32(CAM_BUFFER_GUEST_EA),  /* pbuf[1]  */
};

/* PS3_CAMERA=0 reports no camera attached: camera-optional apps (wave) then
 * fall back to their file-based input, matching RPCS3's no-camera behavior.
 * Default stays attached -- demosaic's whole input is the virtual camera.
 * Cached once so attach-wait polling loops only read a static int. */
static int s_cam_present = -1;

/* One-time environment probe: kept plain noinline (not cold-attributed so
 * the probe body stays out of .text.unlikely) while idle polling is a single
 * relaxed load and predicted-not-taken branch. */
static CAM_NOINLINE int cam_present_probe(void)
{
    const char* e = getenv("PS3_CAMERA");
    int v = (e && e[0] == '0') ? 0 : 1;
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&s_cam_present, v, __ATOMIC_RELAXED);
#else
    s_cam_present = v;
#endif
    return v;
}

static inline int cam_present(void)
{
#if defined(__GNUC__) || defined(__clang__)
    int v = __atomic_load_n(&s_cam_present, __ATOMIC_RELAXED);
#else
    int v = s_cam_present;
#endif
    if (CAM_UNLIKELY(v < 0)) v = cam_present_probe();
    return v;
}

/* Cold trace helpers keep printf formatting out of camera hot/poll paths. */
static CAM_COLD_NOINLINE void log_cam_init(void)
{
    printf("[cellCamera] Init (virtual EyeToy2, RAW8 %ux%u @ guest 0x%08X)\n",
           CAM_W, CAM_H, CAM_BUFFER_GUEST_EA);
}

static CAM_COLD_NOINLINE void log_cam_open(void)
{
    printf("[cellCamera] OpenEx -> virtual frames at 0x%08X\n", CAM_BUFFER_GUEST_EA);
}

static CAM_COLD_NOINLINE void log_cam_first_read(void)
{
    printf("[cellCamera] frame reads begin\n");
}

/* CellCameraInfoEx field offsets (all 4-byte fields, 32-bit guest ABI):
 * format@0 resolution@4 framerate@8 buffer@12 bytesize@16 width@20 height@24
 * dev_num@28 guid@32 info_ver@36 container@40 read_mode@44 pbuf0@48 pbuf1@52 */

s32 cellCameraInit(void)
{
    log_cam_init();
    s_initialized = 1;
    return CELL_OK;
}

s32 cellCameraEnd(void)
{
    s_initialized = 0;
    return CELL_OK;
}

s32 cellCameraOpenEx(s32 devNum, void* info)
{
    (void)devNum;
    u32 ea = (u32)(uintptr_t)info;
    if (CAM_UNLIKELY(!ea)) return (s32)CELL_CAMERA_ERROR_INVALID_ARGUMENT;
    if (CAM_UNLIKELY(!cam_present())) return (s32)CELL_CAMERA_ERROR_DEVICE_NOT_FOUND;
    /* The app requested format/resolution; always serve RAW8 VGA frames. */
    vm_memcpy_to(ea + 12, s_cam_open_head, sizeof s_cam_open_head);
    vm_memcpy_to(ea + 44, s_cam_open_tail, sizeof s_cam_open_tail);
    s_open = 1;
    log_cam_open();
    return CELL_OK;
}

s32 cellCameraOpen(s32 devNum, CellCameraInfo* info)
{
    /* Same library-fills-buffer contract; the Ex tail fields land in memory
     * past the caller's struct only if it really passed an Info (not InfoEx),
     * which no known caller does -- SDK apps use OpenEx. */
    return cellCameraOpenEx(devNum, (void*)info);
}

s32 cellCameraGetBufferSize(s32 devNum, void* info)
{
    (void)devNum; (void)info;
    return CAM_W * CAM_H;   /* RAW8 VGA */
}

s32 cellCameraClose(s32 devNum)
{
    (void)devNum;
    s_open = 0; s_started = 0;
    return CELL_OK;
}

s32 cellCameraReset(s32 devNum) { (void)devNum; return CELL_OK; }

s32 cellCameraStart(s32 devNum)
{
    (void)devNum;
    s_started = 1;
    return CELL_OK;
}

s32 cellCameraStop(s32 devNum)
{
    (void)devNum;
    s_started = 0;
    return CELL_OK;
}

/* Animated RAW8 Bayer test pattern (GRBG):
 *   even rows: G R G R ...
 *   odd  rows: B G B G ...
 * Scene: horizontal/vertical colour gradient + a bright bouncing square, so
 * the demosaiced output is an obviously colourful moving image.
 *
 * The horizontal gradients are constant across frames; templates hold the
 * even-row R / odd-row B bytes with the per-row G lanes left zero. Each row is
 * one 8-byte-wise OR of the green broadcast mask (portable via memcpy), then
 * the square span is overwritten with 250 exactly as the scalar formula. */
static const unsigned char s_cam_row_even[CAM_W] = {
      0u,   0u,   0u,   1u,   0u,   1u,   0u,   2u,   0u,   3u,   0u,   4u,   0u,   5u,   0u,   5u,
      0u,   6u,   0u,   7u,   0u,   8u,   0u,   9u,   0u,   9u,   0u,  10u,   0u,  11u,   0u,  12u,
      0u,  13u,   0u,  13u,   0u,  14u,   0u,  15u,   0u,  16u,   0u,  17u,   0u,  17u,   0u,  18u,
      0u,  19u,   0u,  20u,   0u,  21u,   0u,  21u,   0u,  22u,   0u,  23u,   0u,  24u,   0u,  25u,
      0u,  25u,   0u,  26u,   0u,  27u,   0u,  28u,   0u,  29u,   0u,  29u,   0u,  30u,   0u,  31u,
      0u,  32u,   0u,  33u,   0u,  33u,   0u,  34u,   0u,  35u,   0u,  36u,   0u,  37u,   0u,  37u,
      0u,  38u,   0u,  39u,   0u,  40u,   0u,  41u,   0u,  41u,   0u,  42u,   0u,  43u,   0u,  44u,
      0u,  45u,   0u,  45u,   0u,  46u,   0u,  47u,   0u,  48u,   0u,  49u,   0u,  49u,   0u,  50u,
      0u,  51u,   0u,  52u,   0u,  52u,   0u,  53u,   0u,  54u,   0u,  55u,   0u,  56u,   0u,  56u,
      0u,  57u,   0u,  58u,   0u,  59u,   0u,  60u,   0u,  60u,   0u,  61u,   0u,  62u,   0u,  63u,
      0u,  64u,   0u,  64u,   0u,  65u,   0u,  66u,   0u,  67u,   0u,  68u,   0u,  68u,   0u,  69u,
      0u,  70u,   0u,  71u,   0u,  72u,   0u,  72u,   0u,  73u,   0u,  74u,   0u,  75u,   0u,  76u,
      0u,  76u,   0u,  77u,   0u,  78u,   0u,  79u,   0u,  80u,   0u,  80u,   0u,  81u,   0u,  82u,
      0u,  83u,   0u,  84u,   0u,  84u,   0u,  85u,   0u,  86u,   0u,  87u,   0u,  88u,   0u,  88u,
      0u,  89u,   0u,  90u,   0u,  91u,   0u,  92u,   0u,  92u,   0u,  93u,   0u,  94u,   0u,  95u,
      0u,  96u,   0u,  96u,   0u,  97u,   0u,  98u,   0u,  99u,   0u, 100u,   0u, 100u,   0u, 101u,
      0u, 102u,   0u, 103u,   0u, 103u,   0u, 104u,   0u, 105u,   0u, 106u,   0u, 107u,   0u, 107u,
      0u, 108u,   0u, 109u,   0u, 110u,   0u, 111u,   0u, 111u,   0u, 112u,   0u, 113u,   0u, 114u,
      0u, 115u,   0u, 115u,   0u, 116u,   0u, 117u,   0u, 118u,   0u, 119u,   0u, 119u,   0u, 120u,
      0u, 121u,   0u, 122u,   0u, 123u,   0u, 123u,   0u, 124u,   0u, 125u,   0u, 126u,   0u, 127u,
      0u, 127u,   0u, 128u,   0u, 129u,   0u, 130u,   0u, 131u,   0u, 131u,   0u, 132u,   0u, 133u,
      0u, 134u,   0u, 135u,   0u, 135u,   0u, 136u,   0u, 137u,   0u, 138u,   0u, 139u,   0u, 139u,
      0u, 140u,   0u, 141u,   0u, 142u,   0u, 143u,   0u, 143u,   0u, 144u,   0u, 145u,   0u, 146u,
      0u, 147u,   0u, 147u,   0u, 148u,   0u, 149u,   0u, 150u,   0u, 151u,   0u, 151u,   0u, 152u,
      0u, 153u,   0u, 154u,   0u, 154u,   0u, 155u,   0u, 156u,   0u, 157u,   0u, 158u,   0u, 158u,
      0u, 159u,   0u, 160u,   0u, 161u,   0u, 162u,   0u, 162u,   0u, 163u,   0u, 164u,   0u, 165u,
      0u, 166u,   0u, 166u,   0u, 167u,   0u, 168u,   0u, 169u,   0u, 170u,   0u, 170u,   0u, 171u,
      0u, 172u,   0u, 173u,   0u, 174u,   0u, 174u,   0u, 175u,   0u, 176u,   0u, 177u,   0u, 178u,
      0u, 178u,   0u, 179u,   0u, 180u,   0u, 181u,   0u, 182u,   0u, 182u,   0u, 183u,   0u, 184u,
      0u, 185u,   0u, 186u,   0u, 186u,   0u, 187u,   0u, 188u,   0u, 189u,   0u, 190u,   0u, 190u,
      0u, 191u,   0u, 192u,   0u, 193u,   0u, 194u,   0u, 194u,   0u, 195u,   0u, 196u,   0u, 197u,
      0u, 198u,   0u, 198u,   0u, 199u,   0u, 200u,   0u, 201u,   0u, 202u,   0u, 202u,   0u, 203u,
      0u, 204u,   0u, 205u,   0u, 205u,   0u, 206u,   0u, 207u,   0u, 208u,   0u, 209u,   0u, 209u,
      0u, 210u,   0u, 211u,   0u, 212u,   0u, 213u,   0u, 213u,   0u, 214u,   0u, 215u,   0u, 216u,
      0u, 217u,   0u, 217u,   0u, 218u,   0u, 219u,   0u, 220u,   0u, 221u,   0u, 221u,   0u, 222u,
      0u, 223u,   0u, 224u,   0u, 225u,   0u, 225u,   0u, 226u,   0u, 227u,   0u, 228u,   0u, 229u,
      0u, 229u,   0u, 230u,   0u, 231u,   0u, 232u,   0u, 233u,   0u, 233u,   0u, 234u,   0u, 235u,
      0u, 236u,   0u, 237u,   0u, 237u,   0u, 238u,   0u, 239u,   0u, 240u,   0u, 241u,   0u, 241u,
      0u, 242u,   0u, 243u,   0u, 244u,   0u, 245u,   0u, 245u,   0u, 246u,   0u, 247u,   0u, 248u,
      0u, 249u,   0u, 249u,   0u, 250u,   0u, 251u,   0u, 252u,   0u, 253u,   0u, 253u,   0u, 254u,
};
static const unsigned char s_cam_row_odd[CAM_W] = {
    255u,   0u, 255u,   0u, 254u,   0u, 253u,   0u, 252u,   0u, 252u,   0u, 251u,   0u, 250u,   0u,
    249u,   0u, 248u,   0u, 248u,   0u, 247u,   0u, 246u,   0u, 245u,   0u, 244u,   0u, 244u,   0u,
    243u,   0u, 242u,   0u, 241u,   0u, 240u,   0u, 240u,   0u, 239u,   0u, 238u,   0u, 237u,   0u,
    236u,   0u, 236u,   0u, 235u,   0u, 234u,   0u, 233u,   0u, 232u,   0u, 232u,   0u, 231u,   0u,
    230u,   0u, 229u,   0u, 228u,   0u, 228u,   0u, 227u,   0u, 226u,   0u, 225u,   0u, 224u,   0u,
    224u,   0u, 223u,   0u, 222u,   0u, 221u,   0u, 220u,   0u, 220u,   0u, 219u,   0u, 218u,   0u,
    217u,   0u, 216u,   0u, 216u,   0u, 215u,   0u, 214u,   0u, 213u,   0u, 212u,   0u, 212u,   0u,
    211u,   0u, 210u,   0u, 209u,   0u, 208u,   0u, 208u,   0u, 207u,   0u, 206u,   0u, 205u,   0u,
    204u,   0u, 204u,   0u, 203u,   0u, 202u,   0u, 201u,   0u, 201u,   0u, 200u,   0u, 199u,   0u,
    198u,   0u, 197u,   0u, 197u,   0u, 196u,   0u, 195u,   0u, 194u,   0u, 193u,   0u, 193u,   0u,
    192u,   0u, 191u,   0u, 190u,   0u, 189u,   0u, 189u,   0u, 188u,   0u, 187u,   0u, 186u,   0u,
    185u,   0u, 185u,   0u, 184u,   0u, 183u,   0u, 182u,   0u, 181u,   0u, 181u,   0u, 180u,   0u,
    179u,   0u, 178u,   0u, 177u,   0u, 177u,   0u, 176u,   0u, 175u,   0u, 174u,   0u, 173u,   0u,
    173u,   0u, 172u,   0u, 171u,   0u, 170u,   0u, 169u,   0u, 169u,   0u, 168u,   0u, 167u,   0u,
    166u,   0u, 165u,   0u, 165u,   0u, 164u,   0u, 163u,   0u, 162u,   0u, 161u,   0u, 161u,   0u,
    160u,   0u, 159u,   0u, 158u,   0u, 157u,   0u, 157u,   0u, 156u,   0u, 155u,   0u, 154u,   0u,
    153u,   0u, 153u,   0u, 152u,   0u, 151u,   0u, 150u,   0u, 150u,   0u, 149u,   0u, 148u,   0u,
    147u,   0u, 146u,   0u, 146u,   0u, 145u,   0u, 144u,   0u, 143u,   0u, 142u,   0u, 142u,   0u,
    141u,   0u, 140u,   0u, 139u,   0u, 138u,   0u, 138u,   0u, 137u,   0u, 136u,   0u, 135u,   0u,
    134u,   0u, 134u,   0u, 133u,   0u, 132u,   0u, 131u,   0u, 130u,   0u, 130u,   0u, 129u,   0u,
    128u,   0u, 127u,   0u, 126u,   0u, 126u,   0u, 125u,   0u, 124u,   0u, 123u,   0u, 122u,   0u,
    122u,   0u, 121u,   0u, 120u,   0u, 119u,   0u, 118u,   0u, 118u,   0u, 117u,   0u, 116u,   0u,
    115u,   0u, 114u,   0u, 114u,   0u, 113u,   0u, 112u,   0u, 111u,   0u, 110u,   0u, 110u,   0u,
    109u,   0u, 108u,   0u, 107u,   0u, 106u,   0u, 106u,   0u, 105u,   0u, 104u,   0u, 103u,   0u,
    102u,   0u, 102u,   0u, 101u,   0u, 100u,   0u,  99u,   0u,  99u,   0u,  98u,   0u,  97u,   0u,
     96u,   0u,  95u,   0u,  95u,   0u,  94u,   0u,  93u,   0u,  92u,   0u,  91u,   0u,  91u,   0u,
     90u,   0u,  89u,   0u,  88u,   0u,  87u,   0u,  87u,   0u,  86u,   0u,  85u,   0u,  84u,   0u,
     83u,   0u,  83u,   0u,  82u,   0u,  81u,   0u,  80u,   0u,  79u,   0u,  79u,   0u,  78u,   0u,
     77u,   0u,  76u,   0u,  75u,   0u,  75u,   0u,  74u,   0u,  73u,   0u,  72u,   0u,  71u,   0u,
     71u,   0u,  70u,   0u,  69u,   0u,  68u,   0u,  67u,   0u,  67u,   0u,  66u,   0u,  65u,   0u,
     64u,   0u,  63u,   0u,  63u,   0u,  62u,   0u,  61u,   0u,  60u,   0u,  59u,   0u,  59u,   0u,
     58u,   0u,  57u,   0u,  56u,   0u,  55u,   0u,  55u,   0u,  54u,   0u,  53u,   0u,  52u,   0u,
     51u,   0u,  51u,   0u,  50u,   0u,  49u,   0u,  48u,   0u,  48u,   0u,  47u,   0u,  46u,   0u,
     45u,   0u,  44u,   0u,  44u,   0u,  43u,   0u,  42u,   0u,  41u,   0u,  40u,   0u,  40u,   0u,
     39u,   0u,  38u,   0u,  37u,   0u,  36u,   0u,  36u,   0u,  35u,   0u,  34u,   0u,  33u,   0u,
     32u,   0u,  32u,   0u,  31u,   0u,  30u,   0u,  29u,   0u,  28u,   0u,  28u,   0u,  27u,   0u,
     26u,   0u,  25u,   0u,  24u,   0u,  24u,   0u,  23u,   0u,  22u,   0u,  21u,   0u,  20u,   0u,
     20u,   0u,  19u,   0u,  18u,   0u,  17u,   0u,  16u,   0u,  16u,   0u,  15u,   0u,  14u,   0u,
     13u,   0u,  12u,   0u,  12u,   0u,  11u,   0u,  10u,   0u,   9u,   0u,   8u,   0u,   8u,   0u,
      7u,   0u,   6u,   0u,   5u,   0u,   4u,   0u,   4u,   0u,   3u,   0u,   2u,   0u,   1u,   0u,
};

/* The gradient background depends only on the static row templates and row
 * index, so build it once into a host cache line-aligned buffer and let each
 * frame copy it into guest memory with libc's tuned memcpy. Keeps the cold
 * gradient math out of the per-frame path and is byte-identical to filling
 * every row directly. */
static CAM_ALIGN64 unsigned char s_cam_base[CAM_W * CAM_H];
static int s_cam_base_ready = 0;

static CAM_COLD_NOINLINE void cam_build_base(void)
{
    unsigned char* dst = s_cam_base;
    /* One even/odd row pair per iteration: wide template load + byte-lane
     * green broadcast OR, no per-row stack array/memcpy. 255/480 reduces to
     * 17/32, so the gradient is a multiply/shift (exact integer floor). */
    for (int y = 0; y < CAM_H; y += 2) {
        unsigned char* row0 = dst + (unsigned)y * CAM_W;
        unsigned char* row1 = row0 + CAM_W;
        const uint32_t g0 = ((uint32_t)y * 17u) >> 5;
        const uint32_t g1 = ((uint32_t)(y + 1) * 17u) >> 5;
        const uint64_t gm0 = (uint64_t)g0 * 0x0001000100010001ULL;
        const uint64_t gm1 = (uint64_t)g1 * 0x0100010001000100ULL;
#if defined(CAM_HAVE_AVX2)
        const __m256i vgm0 = _mm256_set1_epi64x((long long)gm0);
        const __m256i vgm1 = _mm256_set1_epi64x((long long)gm1);
        for (int off = 0; off < CAM_W; off += 32) {
            const __m256i e = _mm256_or_si256(
                _mm256_loadu_si256((const __m256i*)(const void*)(s_cam_row_even + off)), vgm0);
            const __m256i o = _mm256_or_si256(
                _mm256_loadu_si256((const __m256i*)(const void*)(s_cam_row_odd + off)), vgm1);
            _mm256_storeu_si256((__m256i*)(void*)(row0 + off), e);
            _mm256_storeu_si256((__m256i*)(void*)(row1 + off), o);
        }
#elif defined(CAM_HAVE_SSE2)
        const __m128i vgm0 = _mm_set1_epi64x((long long)gm0);
        const __m128i vgm1 = _mm_set1_epi64x((long long)gm1);
        for (int off = 0; off < CAM_W; off += 16) {
            const __m128i e = _mm_or_si128(
                _mm_loadu_si128((const __m128i*)(const void*)(s_cam_row_even + off)), vgm0);
            const __m128i o = _mm_or_si128(
                _mm_loadu_si128((const __m128i*)(const void*)(s_cam_row_odd + off)), vgm1);
            _mm_storeu_si128((__m128i*)(void*)(row0 + off), e);
            _mm_storeu_si128((__m128i*)(void*)(row1 + off), o);
        }
#elif defined(CAM_HAVE_NEON)
        const uint8x16_t vgm0 = vreinterpretq_u8_u64(vdupq_n_u64(gm0));
        const uint8x16_t vgm1 = vreinterpretq_u8_u64(vdupq_n_u64(gm1));
        for (int off = 0; off < CAM_W; off += 16) {
            vst1q_u8(row0 + off, vorrq_u8(vld1q_u8(s_cam_row_even + off), vgm0));
            vst1q_u8(row1 + off, vorrq_u8(vld1q_u8(s_cam_row_odd + off), vgm1));
        }
#else
        for (int off = 0; off < CAM_W; off += 16) {
            uint64_t e0, e1, o0, o1;
            memcpy(&e0, s_cam_row_even + off, sizeof e0);
            memcpy(&e1, s_cam_row_even + off + 8, sizeof e1);
            memcpy(&o0, s_cam_row_odd + off, sizeof o0);
            memcpy(&o1, s_cam_row_odd + off + 8, sizeof o1);
            e0 |= gm0; e1 |= gm0;
            o0 |= gm1; o1 |= gm1;
            memcpy(row0 + off, &e0, sizeof e0);
            memcpy(row0 + off + 8, &e1, sizeof e1);
            memcpy(row1 + off, &o0, sizeof o0);
            memcpy(row1 + off + 8, &o1, sizeof o1);
        }
#endif
    }
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&s_cam_base_ready, 1, __ATOMIC_RELEASE);
#else
    s_cam_base_ready = 1;
#endif
}

static CAM_NOINLINE void cam_fill_frame(void)
{
    if (CAM_UNLIKELY(!vm_base)) return;
    unsigned char* dst = vm_base + CAM_BUFFER_GUEST_EA;
    int ready;
#if defined(__GNUC__) || defined(__clang__)
    ready = __atomic_load_n(&s_cam_base_ready, __ATOMIC_ACQUIRE);
#else
    ready = s_cam_base_ready;
#endif
    if (CAM_UNLIKELY(!ready)) cam_build_base();
    memcpy(dst, s_cam_base, sizeof s_cam_base);
    u32 t = s_frame;
    const u32 bx = (t * 5u) % (u32)(CAM_W - CAM_SQUARE);
    const u32 by = (t * 3u) % (u32)(CAM_H - CAM_SQUARE);
    /* Square overlay after the background copy: same byte span, wide stores
     * in a compact fixed-trip loop so both compilers keep one small body. */
    unsigned char* sq = dst + by * CAM_W + bx;
#if defined(CAM_HAVE_AVX2)
    {
        const __m256i v = _mm256_set1_epi8((char)0xFA);
        unsigned char* p = sq;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (int y = 0; y < CAM_SQUARE; y += 2) {
            _mm256_storeu_si256((__m256i*)(void*)(p + 0), v);
            _mm256_storeu_si256((__m256i*)(void*)(p + 32), v);
            _mm256_storeu_si256((__m256i*)(void*)(p + 64), v);
            unsigned char* p1 = p + CAM_W;
            _mm256_storeu_si256((__m256i*)(void*)(p1 + 0), v);
            _mm256_storeu_si256((__m256i*)(void*)(p1 + 32), v);
            _mm256_storeu_si256((__m256i*)(void*)(p1 + 64), v);
            p = p1 + CAM_W;
        }
    }
#elif defined(CAM_HAVE_SSE2)
    {
        const __m128i v = _mm_set1_epi8((char)0xFA);
        unsigned char* p = sq;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (int y = 0; y < CAM_SQUARE; y += 2) {
            for (int off = 0; off < CAM_SQUARE; off += 16) {
                _mm_storeu_si128((__m128i*)(void*)(p + off), v);
                _mm_storeu_si128((__m128i*)(void*)(p + CAM_W + off), v);
            }
            p += CAM_W * 2;
        }
    }
#elif defined(CAM_HAVE_NEON)
    {
        const uint8x16_t v = vdupq_n_u8(250u);
        unsigned char* p = sq;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (int y = 0; y < CAM_SQUARE; y += 2) {
            for (int off = 0; off < CAM_SQUARE; off += 16) {
                vst1q_u8(p + off, v);
                vst1q_u8(p + CAM_W + off, v);
            }
            p += CAM_W * 2;
        }
    }
#else
    for (int y = 0; y < CAM_SQUARE; y++) {
        memset(sq + (unsigned)y * CAM_W, 250, (size_t)CAM_SQUARE);
    }
#endif
}

static int s_read_logged = 0;

/* 3-arg read (libcamera's real signature):
 * cellCameraRead(dev, u32* frame_num, u32* bytes_read). */
s32 cellCameraRead(s32 devNum, u32* frame_num, u32* bytes_read)
{
    (void)devNum;
    if (CAM_UNLIKELY(!s_started)) return (s32)CELL_CAMERA_ERROR_NOT_STARTED;
    s_frame++;
    if (CAM_UNLIKELY(!s_read_logged)) {
        s_read_logged = 1;
        log_cam_first_read();
    }
    cam_fill_frame();
    u32 fea = (u32)(uintptr_t)frame_num;
    u32 bea = (u32)(uintptr_t)bytes_read;
    if (fea) vm_write32(fea, s_frame);
    if (bea) vm_write32(bea, CAM_W * CAM_H);
    return CELL_OK;
}

s32 cellCameraReadEx(s32 devNum, CellCameraReadInfo* info)
{
    (void)devNum;
    if (CAM_UNLIKELY(!s_started)) return (s32)CELL_CAMERA_ERROR_NOT_STARTED;
    s_frame++;
    cam_fill_frame();
    u32 ea = (u32)(uintptr_t)info;
    if (ea) {
        vm_write32(ea + 0, s_frame);          /* frame     */
        vm_write32(ea + 4, CAM_W * CAM_H);    /* bytesread */
    }
    return CELL_OK;
}

s32 cellCameraIsAvailable(s32 devNum) { (void)devNum; return cam_present(); }
s32 cellCameraIsAttached(s32 devNum)  { (void)devNum; return cam_present(); }
s32 cellCameraIsOpen(s32 devNum)      { (void)devNum; return s_open; }
s32 cellCameraIsStarted(s32 devNum)   { (void)devNum; return s_started; }

s32 cellCameraGetType(s32 devNum, s32* type)
{
    (void)devNum;
    u32 ea = (u32)(uintptr_t)type;
    if (CAM_UNLIKELY(!ea)) return (s32)CELL_CAMERA_ERROR_INVALID_ARGUMENT;
    /* TYPE_UNKNOWN (0) routes camera-optional apps (wave) to their
     * file-based input when PS3_CAMERA=0. */
    vm_write32(ea, cam_present() ? SDK_CAMERA_EYETOY2 : 0);
    return CELL_OK;
}

s32 cellCameraSetAttribute(s32 devNum, s32 attrib, u32 arg1, u32 arg2)
{
    (void)devNum; (void)attrib; (void)arg1; (void)arg2;
    return CELL_OK;
}

s32 cellCameraGetAttribute(s32 devNum, s32 attrib, u32* arg1, u32* arg2)
{
    (void)devNum; (void)attrib;
    u32 a1 = (u32)(uintptr_t)arg1, a2 = (u32)(uintptr_t)arg2;
    if (a1) vm_write32(a1, 128);   /* e.g. GAIN mid-scale */
    if (a2) vm_write32(a2, 0);
    return CELL_OK;
}

s32 cellCameraSetNotifyCallback(s32 devNum, CellCameraCallback cb, void* arg)
{
    (void)devNum; (void)cb; (void)arg;
    return CELL_OK;
}

s32 cellCameraRemoveNotifyCallback(s32 devNum)
{
    (void)devNum;
    return CELL_OK;
}
