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
} Atrac3pSlot;

static Atrac3pSlot s_slots[ATRAC3P_MAX_HANDLES];

static PPU_MEM_NOINLINE void atrac3p_log_open(void)
{
    printf("[cellAdecAtrac3p] Open()\n");
}

static PPU_MEM_NOINLINE void atrac3p_log_close(CellAdecAtrac3pHandle handle)
{
    printf("[cellAdecAtrac3p] Close(%u)\n", handle);
}

static int atrac3p_alloc(void)
{
    for (int i = 0; i < ATRAC3P_MAX_HANDLES; i++) {
        if (!s_slots[i].in_use) return i;
    }
    return -1;
}

/* Write the 16-byte CellAdecAtrac3pPcmInfo block. Common path is one guarded
 * 16-byte store with byte-swapped words; watch/reservation/coherence paths
 * keep the exact per-word vm_write32 sequence. */
static inline void atrac3p_write_pcm_info(u32 ea, const Atrac3pSlot* s)
{
    const u32 words[4] = { s->channels, s->sampleRate,
                           CELL_ADEC_ATRAC3P_SAMPLES_PER_FRAME, 16u };
    if (PPU_MEM_UNLIKELY(g_ww_hi != 0u || g_resv_store_active > 0 ||
                         vm_block_first_reserved(ea, 16u, NULL))) {
        for (u32 i = 0; i < 4u; i++)
            vm_write32(ea + i * 4u, words[i]);
        return;
    }
    u8* dst = vm_ptr8(ea);
#if defined(ATRAC3P_SIMD_SSSE3)
    const __m128i shuf = _mm_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4, 11,10, 9, 8, 15,14,13,12);
    const __m128i v = _mm_loadu_si128((const __m128i*)(const void*)words);
    _mm_storeu_si128((__m128i*)(void*)dst, _mm_shuffle_epi8(v, shuf));
#elif defined(ATRAC3P_SIMD_SSE2)
    __m128i v = _mm_loadu_si128((const __m128i*)(const void*)words);
    v = _mm_or_si128(_mm_slli_epi16(v, 8), _mm_srli_epi16(v, 8));
    v = _mm_or_si128(_mm_slli_epi32(v, 16), _mm_srli_epi32(v, 16));
    _mm_storeu_si128((__m128i*)(void*)dst, v);
#elif defined(ATRAC3P_SIMD_NEON)
    const uint32x4_t v = vld1q_u32((const uint32_t*)(const void*)words);
    const uint8x16_t b = vrev32q_u8(vreinterpretq_u8_u32(v));
    vst1q_u32((uint32_t*)(void*)dst, vreinterpretq_u32_u8(b));
#else
    for (u32 i = 0; i < 4u; i++) {
        const u32 raw = ps3_bswap32(words[i]);
        memcpy(dst + i * 4u, &raw, 4);
    }
#endif
}

/* API */

s32 cellAdecAtrac3pOpen(const CellAdecAtrac3pConfig* config, CellAdecAtrac3pHandle* handle)
{
    atrac3p_log_open();
    if (!handle) return (s32)CELL_ADEC_ATRAC3P_ERROR_INVALID_ARGUMENT;

    int slot = atrac3p_alloc();
    if (slot < 0) return (s32)CELL_ADEC_ATRAC3P_ERROR_OUT_OF_MEMORY;

    s_slots[slot].in_use = 1;
    if (config) {
        const u32 cfg = GUEST_EA(config);
        s_slots[slot].channels   = vm_read32(cfg + (u32)offsetof(CellAdecAtrac3pConfig, channels));
        s_slots[slot].sampleRate = vm_read32(cfg + (u32)offsetof(CellAdecAtrac3pConfig, sampleRate));
    } else {
        s_slots[slot].channels   = CELL_ADEC_ATRAC3P_CHANNELS_STEREO;
        s_slots[slot].sampleRate = CELL_ADEC_ATRAC3P_SRATE_48000;
    }

    vm_write32((u32)(uintptr_t)handle, (CellAdecAtrac3pHandle)slot);
    return CELL_OK;
}

s32 cellAdecAtrac3pClose(CellAdecAtrac3pHandle handle)
{
    atrac3p_log_close(handle);
    if (handle >= ATRAC3P_MAX_HANDLES || !s_slots[handle].in_use)
        return (s32)CELL_ADEC_ATRAC3P_ERROR_INVALID_ARGUMENT;

    s_slots[handle].in_use = 0;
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
    u32 frameBytes = CELL_ADEC_ATRAC3P_SAMPLES_PER_FRAME * s->channels * 2; /* 16-bit PCM */

    if (pcmBufSize < frameBytes)
        return (s32)CELL_ADEC_ATRAC3P_ERROR_INVALID_ARGUMENT;

    /* Output silence */
    memset(vm_base + (u32)(uintptr_t)pcmOut, 0, frameBytes);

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
