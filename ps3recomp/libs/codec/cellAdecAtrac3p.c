/*
 * ps3recomp - cellAdecAtrac3p HLE implementation
 *
 * ATRAC3plus audio decoder.
 * Stub — decode produces silence (zero-filled PCM buffers).
 * Proper decoding would require an ATRAC3+ codec library.
 */

#include "cellAdecAtrac3p.h"
#include <stdio.h>
#include <string.h>
#include "../../runtime/ppu/ppu_memory.h"   /* vm_write*: guest EA -> host, byte-swapped */
#include "../guest_struct.h"   /* GUEST_EA, guest_struct_load/store */

#if (defined(_M_X64) || defined(__x86_64__) || defined(__i386__)) && defined(__AVX2__)
  #include <immintrin.h>
  #define ATRAC3P_SIMD_SSSE3 1
#elif (defined(_M_X64) || defined(__x86_64__) || defined(__i386__)) && defined(__SSSE3__)
  #include <tmmintrin.h>
  #define ATRAC3P_SIMD_SSSE3 1
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
  #include <emmintrin.h>
  #define ATRAC3P_SIMD_SSE2 1
#endif
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
  #include <arm_neon.h>
  #define ATRAC3P_SIMD_NEON 1
#endif

/* Internal state */

#define ATRAC3P_MAX_HANDLES 8

typedef struct {
    int  in_use;
    u32  channels;
    u32  sampleRate;
    u32  frameBytes;
} Atrac3pSlot;

static Atrac3pSlot s_slots[ATRAC3P_MAX_HANDLES];
static u32 s_slots_used;

static inline int atrac3p_ctz32(u32 v)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(v);
#else
    int n = 0;
    if ((v & 0xFFFFu) == 0u) { n += 16; v >>= 16; }
    if ((v & 0xFFu) == 0u)   { n += 8;  v >>= 8;  }
    if ((v & 0xFu) == 0u)    { n += 4;  v >>= 4;  }
    if ((v & 0x3u) == 0u)    { n += 2;  v >>= 2;  }
    if ((v & 0x1u) == 0u)    { n += 1; }
    return n;
#endif
}

static PPU_MEM_NOINLINE void atrac3p_log_open(void)
{
    printf("[cellAdecAtrac3p] Open()\n");
}

static PPU_MEM_NOINLINE void atrac3p_log_close(CellAdecAtrac3pHandle handle)
{
    printf("[cellAdecAtrac3p] Close(%u)\n", handle);
}

static inline int atrac3p_alloc(void)
{
    const u32 free_mask = ~s_slots_used & ((1u << ATRAC3P_MAX_HANDLES) - 1u);
    return free_mask ? atrac3p_ctz32(free_mask) : -1;
}

#if !defined(ATRAC3P_SIMD_SSSE3) && !defined(ATRAC3P_SIMD_SSE2) && \
    !defined(ATRAC3P_SIMD_NEON)
static inline void atrac3p_put_be32(u8* dst, u32 v)
{
    const u32 raw = ps3_bswap32(v);
    memcpy(dst, &raw, 4);
}
#endif

/* Cold per-word path: issue the four stores directly, without a local word
 * array in either the caller or this helper (drops the stack canary). */
static PPU_MEM_NOINLINE void atrac3p_write_pcm_info_slow(u32 ea, u32 ch, u32 sr)
{
    vm_write32(ea + 0u,  ch);
    vm_write32(ea + 4u,  sr);
    vm_write32(ea + 8u,  CELL_ADEC_ATRAC3P_SAMPLES_PER_FRAME);
    vm_write32(ea + 12u, 16u);
}

#if defined(__clang__) || defined(__GNUC__)
  #define ATRAC3P_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
  #define ATRAC3P_NOINLINE __declspec(noinline)
#else
  #define ATRAC3P_NOINLINE
#endif

/* Write the 16-byte CellAdecAtrac3pPcmInfo block. Common path is one guarded
 * 16-byte store with byte-swapped words; watch/reservation/coherence paths
 * keep the exact per-word vm_write32 sequence. Out of line so Decode and
 * GetPcmInfo keep the range scan out of their hot frames. */
static ATRAC3P_NOINLINE void atrac3p_write_pcm_info(u32 ea, const Atrac3pSlot* s)
{
    const u32 ch = s->channels;
    const u32 sr = s->sampleRate;
    if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u ||
                         vm_block_first_reserved(ea, 16u, NULL))) {
        atrac3p_write_pcm_info_slow(ea, ch, sr);
        return;
    }
    u8* dst = vm_ptr8(ea);
#if defined(ATRAC3P_SIMD_SSSE3)
    const __m128i shuf = _mm_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4, 11,10, 9, 8, 15,14,13,12);
    const __m128i v = _mm_setr_epi32((int)ch, (int)sr,
                                     CELL_ADEC_ATRAC3P_SAMPLES_PER_FRAME, 16);
    _mm_storeu_si128((__m128i*)(void*)dst, _mm_shuffle_epi8(v, shuf));
#elif defined(ATRAC3P_SIMD_SSE2)
    __m128i v = _mm_setr_epi32((int)ch, (int)sr,
                               CELL_ADEC_ATRAC3P_SAMPLES_PER_FRAME, 16);
    v = _mm_or_si128(_mm_slli_epi16(v, 8), _mm_srli_epi16(v, 8));
    v = _mm_shufflelo_epi16(v, _MM_SHUFFLE(2,3,0,1));
    v = _mm_shufflehi_epi16(v, _MM_SHUFFLE(2,3,0,1));
    _mm_storeu_si128((__m128i*)(void*)dst, v);
#elif defined(ATRAC3P_SIMD_NEON)
    uint32x4_t v = vdupq_n_u32(0);
    v = vsetq_lane_u32(ch, v, 0);
    v = vsetq_lane_u32(sr, v, 1);
    v = vsetq_lane_u32(CELL_ADEC_ATRAC3P_SAMPLES_PER_FRAME, v, 2);
    v = vsetq_lane_u32(16u, v, 3);
    vst1q_u8(dst, vrev32q_u8(vreinterpretq_u8_u32(v)));
#else
    atrac3p_put_be32(dst + 0,  ch);
    atrac3p_put_be32(dst + 4,  sr);
    atrac3p_put_be32(dst + 8,  CELL_ADEC_ATRAC3P_SAMPLES_PER_FRAME);
    atrac3p_put_be32(dst + 12, 16u);
#endif
}

static PPU_MEM_NOINLINE void atrac3p_zero_guest_slow(u32 ea, u32 n)
{
    u32 o = 0;
    for (; o + 4u <= n; o += 4u)
        vm_write32(ea + o, 0);
    for (; o < n; o++)
        vm_write8(ea + o, 0);
}

/* Silence PCM output through the same block gate as the other decoders:
 * plain memset when no watch/reservation/coherence hooks are active, exact
 * per-word stores otherwise. */
static inline void atrac3p_zero_guest(u32 ea, u32 n)
{
    if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u ||
                         vm_block_first_reserved(ea, n, NULL))) {
        atrac3p_zero_guest_slow(ea, n);
        return;
    }
    memset(vm_ptr8(ea), 0, n);
}

/* API */

s32 cellAdecAtrac3pOpen(const CellAdecAtrac3pConfig* config, CellAdecAtrac3pHandle* handle)
{
    atrac3p_log_open();
    if (!handle) return (s32)CELL_ADEC_ATRAC3P_ERROR_INVALID_ARGUMENT;

    int slot = atrac3p_alloc();
    if (slot < 0) return (s32)CELL_ADEC_ATRAC3P_ERROR_OUT_OF_MEMORY;

    s_slots[slot].in_use = 1;
    s_slots_used |= (1u << slot);
    if (config) {
        const u32 cfg = GUEST_EA(config);
        s_slots[slot].channels   = vm_read32(cfg + (u32)offsetof(CellAdecAtrac3pConfig, channels));
        s_slots[slot].sampleRate = vm_read32(cfg + (u32)offsetof(CellAdecAtrac3pConfig, sampleRate));
    } else {
        s_slots[slot].channels   = CELL_ADEC_ATRAC3P_CHANNELS_STEREO;
        s_slots[slot].sampleRate = CELL_ADEC_ATRAC3P_SRATE_48000;
    }
    s_slots[slot].frameBytes = CELL_ADEC_ATRAC3P_SAMPLES_PER_FRAME *
                               s_slots[slot].channels * 2u;

    vm_write32((u32)(uintptr_t)handle, (CellAdecAtrac3pHandle)slot);
    return CELL_OK;
}

s32 cellAdecAtrac3pClose(CellAdecAtrac3pHandle handle)
{
    atrac3p_log_close(handle);
    if (handle >= ATRAC3P_MAX_HANDLES || !s_slots[handle].in_use)
        return (s32)CELL_ADEC_ATRAC3P_ERROR_INVALID_ARGUMENT;

    s_slots[handle].in_use = 0;
    s_slots_used &= ~(1u << handle);
    return CELL_OK;
}

s32 cellAdecAtrac3pDecode(CellAdecAtrac3pHandle handle, const void* au, u32 auSize,
                           void* pcmOut, u32 pcmBufSize, CellAdecAtrac3pPcmInfo* info)
{
    (void)au; (void)auSize;

    if (handle >= ATRAC3P_MAX_HANDLES || !s_slots[handle].in_use)
        return (s32)CELL_ADEC_ATRAC3P_ERROR_INVALID_ARGUMENT;
    if (!pcmOut) return (s32)CELL_ADEC_ATRAC3P_ERROR_INVALID_ARGUMENT;

    Atrac3pSlot* s = &s_slots[handle];
    const u32 frameBytes = s->frameBytes;

    if (pcmBufSize < frameBytes)
        return (s32)CELL_ADEC_ATRAC3P_ERROR_INVALID_ARGUMENT;

    /* Output silence */
    atrac3p_zero_guest((u32)(uintptr_t)pcmOut, frameBytes);

    if (info) {
        const u32 ea = GUEST_EA(info);
        if (ea)
            atrac3p_write_pcm_info(ea, s);
    }
    return CELL_OK;
}

s32 cellAdecAtrac3pReset(CellAdecAtrac3pHandle handle)
{
    if (handle >= ATRAC3P_MAX_HANDLES || !s_slots[handle].in_use)
        return (s32)CELL_ADEC_ATRAC3P_ERROR_INVALID_ARGUMENT;
    return CELL_OK;
}

s32 cellAdecAtrac3pGetPcmInfo(CellAdecAtrac3pHandle handle, CellAdecAtrac3pPcmInfo* info)
{
    if (handle >= ATRAC3P_MAX_HANDLES || !s_slots[handle].in_use)
        return (s32)CELL_ADEC_ATRAC3P_ERROR_INVALID_ARGUMENT;
    if (!info) return (s32)CELL_ADEC_ATRAC3P_ERROR_INVALID_ARGUMENT;

    const u32 ea = GUEST_EA(info);
    if (ea)
        atrac3p_write_pcm_info(ea, &s_slots[handle]);
    return CELL_OK;
}
