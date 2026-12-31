/*
 * ps3recomp - cellAdec HLE implementation
 *
 * Stub audio decoder. Accepts AU data and delivers AUDONE callbacks.
 * Actual decoding (AAC, ATRAC3+, etc.) requires integration with
 * an audio codec library (e.g., FFmpeg).
 */

#include "cellAdec.h"
#include <stdio.h>
#include <stdlib.h>   /* getenv -- an implicit decl returns int, truncating the pointer */
#include <string.h>
#include "../../runtime/ppu/ppu_memory.h"   /* vm_write*: guest EA -> host, byte-swapped */
#include "../../runtime/ppu/ppu_context.h" /* g_active_ctx -> the guest lr */
#include "../guest_struct.h"   /* GUEST_EA, guest_struct_load/store */
#include "ps3emu/guest_call.h" /* g_ps3_guest_caller -- cbFunc is a GUEST OPD */
#include "../../runtime/memory/vm.h"     /* VM_HLE_INJECT_BASE */

#if (defined(_M_X64) || defined(__x86_64__) || defined(__i386__)) && defined(__AVX2__)
  #include <immintrin.h>
  #define ADEC_SIMD_SSSE3 1
#elif (defined(_M_X64) || defined(__x86_64__) || defined(__i386__)) && defined(__SSSE3__)
  #include <tmmintrin.h>
  #define ADEC_SIMD_SSSE3 1
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
  #include <emmintrin.h>
  #define ADEC_SIMD_SSE2 1
#endif
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
  #include <arm_neon.h>
  #define ADEC_SIMD_NEON 1
#endif

/* CellAdecPcmItem as the guest reads it, from RPCS3 Modules/cellAdec.h:339.
 * ps1_netemu copies the whole thing out with six 8-byte loads from offsets
 * 0x00..0x28 (at 0x000ED964), and that copy is what confirms these offsets
 * rather than a guess about padding: auInfo lands at 0x18, not 0x14, because it
 * contains a u64. The block must be 0x30 readable GUEST bytes. */
#define PCMITEM_PCM_HANDLE   0x00u
#define PCMITEM_STATUS       0x04u
#define PCMITEM_START_ADDR   0x08u
#define PCMITEM_SIZE         0x0Cu
#define PCMITEM_BSI_INFO     0x10u
#define PCMITEM_AU_START     0x18u
#define PCMITEM_AU_SIZE      0x1Cu
#define PCMITEM_AU_PTS_HI    0x20u
#define PCMITEM_AU_PTS_LO    0x24u
#define PCMITEM_AU_USERDATA  0x28u
#define PCMITEM_BYTES        0x30u

/* ponytail: one fixed-size silence buffer per handle, 1024 stereo float samples
 * -- the ATRAC3 frame this title (codecType 5) decodes. The ceiling is that it
 * is SILENCE and always this size; wire a real decoder in here when the audio
 * itself matters, without changing the guest-visible contract. */
#define ADEC_PCM_SAMPLES  1024u
#define ADEC_PCM_BYTES    (ADEC_PCM_SAMPLES * 2u * 4u)

/* Guest-visible scratch, in the HLE inject window rather than from the guest's
 * own heap. Taking 8 KB out of that heap in cellAdecOpen stalled the title
 * before it even reached cellAdecStartSeq -- ps1_netemu allocates its own
 * buffers from the same bump allocator, and perturbing it is not worth it for
 * two fixed-size blocks whose lifetime is the whole process.
 *
 * +0x40000 is clear of everything else in the window: labels +0x0000, control
 * +0x2000, callback +0x2F00, the offset tables +0x3000/+0x5000, and sys_rsx's
 * device/driver-info/reports pages at +0x30000/+0x31000/+0x38000. */
#define ADEC_SCRATCH_BASE   (VM_HLE_INJECT_BASE + 0x40000u)
#define ADEC_SCRATCH_STRIDE 0x4000u
#define ADEC_ITEM_EA(h)     (ADEC_SCRATCH_BASE + (u32)(h) * ADEC_SCRATCH_STRIDE)
#define ADEC_PCM_OFFSET     0x100u
#define ADEC_PCM_EA(h)      (ADEC_ITEM_EA(h) + ADEC_PCM_OFFSET)
/* The codec info block the PcmItem's bsiInfo points to, in the gap between
 * the 0x30-byte item and the PCM buffer. */
#define ADEC_BSI_OFFSET     0x40u
#define ADEC_BSI_EA(h)      (ADEC_ITEM_EA(h) + ADEC_BSI_OFFSET)
#define ADEC_BSI_BYTES      0x40u
/* The whole per-handle scratch span from the item through the end of PCM is
 * one contiguous block, so one range gate and one clear cover item/bsi/pcm. */
#define ADEC_SCRATCH_SPAN   (ADEC_PCM_OFFSET + ADEC_PCM_BYTES)
#define ADEC_ZERO_SPAN      (ADEC_SCRATCH_SPAN - ADEC_BSI_OFFSET)

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/
#define MAX_ADEC 4

typedef struct {
    int in_use;
    u32 codecType;
    u32 cbFunc;         /* guest EA of the callback's OPD */
    u32 cbArg;          /* guest EA handed back to it     */
    int seqStarted;
    u32 itemEa;         /* guest EA of the 0x30-byte CellAdecPcmItem */
    u32 pcmEa;          /* guest EA of the PCM buffer it points at    */
    int hasPcm;
    u32 auCount;        /* total AUs decoded */
} AdecSlot;

static AdecSlot s_adec[MAX_ADEC];
static u32 s_adec_used_mask;

static inline int adec_ctz32(u32 v)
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

/* Lazy one-time switches/counters.  Hot entry points only test the cached
 * counters; environment probing and formatted diagnostics stay out of line. */
static int s_adec_notify_logs;
static int s_adec_decode_au_logs;
static int s_adec_getpcm_logs;
static int s_adec_getpcm_item_logs;
static int s_adec_who = -1;   /* -1 unprobed, -2 disabled, else log count */

static PPU_MEM_NOINLINE void adec_log_notify(CellAdecHandle handle, u32 msg_type,
                                             s32 msg_data, const AdecSlot* a)
{
    s_adec_notify_logs++;
    printf("[cellAdec] notify h=%u msg=%u data=0x%X cb=0x%08X arg=0x%08X caller=%d\n",
           handle, msg_type, (unsigned)msg_data, a->cbFunc, a->cbArg,
           g_ps3_guest_caller ? 1 : 0);
}

static PPU_MEM_NOINLINE void adec_log_open(u32 codec_type, u32 cb_ea, u32 handle_ea)
{
    printf("[cellAdec] Open(codecType=%u, cb=0x%08X, handle=0x%08X)\n",
           codec_type, cb_ea, handle_ea);
}

static PPU_MEM_NOINLINE void adec_log_open_ok(u32 handle, u32 item_ea, u32 pcm_ea)
{
    printf("[cellAdec] Open -> handle=%u item=0x%08X pcm=0x%08X\n",
           handle, item_ea, pcm_ea);
}

static PPU_MEM_NOINLINE void adec_log_close(CellAdecHandle handle)
{
    printf("[cellAdec] Close(handle=%u)\n", handle);
}

static PPU_MEM_NOINLINE void adec_log_startseq(CellAdecHandle handle)
{
    printf("[cellAdec] StartSeq(handle=%u)\n", handle);
}

static PPU_MEM_NOINLINE void adec_log_endseq(CellAdecHandle handle)
{
    int n = s_adec_who;
    if (n == -1) {
        n = getenv("ADEC_WHO") ? 0 : -2;
        s_adec_who = n;
    }
    if (n >= 0 && n < 8) {
        s_adec_who = n + 1;
        /* The guest lr, not a host backtrace. ppu_guest_caller maps host
         * frames to the nearest lifted function, and here it landed on
         * func_00013040 -- a single `blr`, so plainly a mis-attribution.
         * lr is written by the `bl` to the import stub, so it is exactly
         * (call site + 4) for a call like this one. */
        extern PPU_THREAD_LOCAL ppu_context* g_active_ctx;
        printf("[cellAdec] EndSeq from guest lr=0x%08X tid=%llu\n",
               g_active_ctx ? (u32)g_active_ctx->lr : 0u,
               g_active_ctx ? (unsigned long long)g_active_ctx->thread_id : 0ull);
    }
    printf("[cellAdec] EndSeq(handle=%u)\n", handle);
}

static PPU_MEM_NOINLINE void adec_log_decode_au(CellAdecHandle handle, u32 au)
{
    printf("[cellAdec] DecodeAu(handle=%u, addr=0x%X, size=%u)\n",
           handle,
           vm_read32(au + (u32)offsetof(CellAdecAuInfo, startAddr)),
           vm_read32(au + (u32)offsetof(CellAdecAuInfo, size)));
}

static PPU_MEM_NOINLINE void adec_log_getpcm(CellAdecHandle handle, u32 out)
{
    s_adec_getpcm_logs++;
    printf("[cellAdec] GetPcm(handle=%u out=0x%08X)\n", handle, out);
}

static PPU_MEM_NOINLINE void adec_log_getpcm_item(CellAdecHandle handle, u32 item_out)
{
    s_adec_getpcm_item_logs++;
    printf("[cellAdec] GetPcmItem(handle=%u out=0x%08X hasPcm=%d)\n",
           handle, item_out,
           handle < MAX_ADEC ? s_adec[handle].hasPcm : -1);
}

static PPU_MEM_NOINLINE void adec_zero_guest_slow(u32 ea, u32 n)
{
    for (u32 o = 0; o < n; o += 4)
        vm_write32(ea + o, 0);
}

/* Bulk-zero guest memory on the common path; diagnostics, write-watch and
 * reservations keep the exact per-word vm_write32 side effects. */
static inline void adec_zero_guest(u32 ea, u32 n)
{
    if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u ||
                         vm_block_first_reserved(ea, n, NULL))) {
        adec_zero_guest_slow(ea, n);
        return;
    }
    memset(vm_ptr8(ea), 0, n);
}

/* Write host-order words as big-endian guest bytes. Called only after the
 * fast-path gate has ruled out write-watch, reservations and lock-line hits.
 * Scalar/scalar-vector forms build the value directly in registers instead of
 * round-tripping a stack array, so the entry points carry no stack canary. */
static inline void adec_put_be32(u8* dst, u32 v)
{
    const u32 raw = ps3_bswap32(v);
    memcpy(dst, &raw, 4);
}

#if !defined(ADEC_SIMD_SSSE3) && !defined(ADEC_SIMD_NEON)
/* Two adjacent big-endian words in one 64-bit byte swap (one bswapq/rev + one
 * store on the common targets instead of two swaps and two stores). */
static inline void adec_put_be32x2(u8* dst, u32 w0, u32 w1)
{
    const u64 raw = ps3_bswap64(((u64)w0 << 32) | (u64)w1);
    memcpy(dst, &raw, 8);
}
#endif

static inline void adec_put_be32x4(u8* dst, u32 w0, u32 w1, u32 w2, u32 w3)
{
#if defined(ADEC_SIMD_SSSE3)
    const __m128i shuf = _mm_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4, 11,10, 9, 8, 15,14,13,12);
    const __m128i v = _mm_setr_epi32((int)w0, (int)w1, (int)w2, (int)w3);
    _mm_storeu_si128((__m128i*)(void*)dst, _mm_shuffle_epi8(v, shuf));
#elif defined(ADEC_SIMD_SSE2)
    /* Without pshufb, two 64-bit byte swaps are shorter than the 5-op SSE2
     * vector byte swap and still compile to two stores. */
    adec_put_be32x2(dst + 0, w0, w1);
    adec_put_be32x2(dst + 8, w2, w3);
#elif defined(ADEC_SIMD_NEON)
    uint32x4_t v = vdupq_n_u32(0);
    v = vsetq_lane_u32(w0, v, 0);
    v = vsetq_lane_u32(w1, v, 1);
    v = vsetq_lane_u32(w2, v, 2);
    v = vsetq_lane_u32(w3, v, 3);
    vst1q_u8(dst, vrev32q_u8(vreinterpretq_u8_u32(v)));
#else
    adec_put_be32x2(dst + 0, w0, w1);
    adec_put_be32x2(dst + 8, w2, w3);
#endif
}

/* Slow path for DecodeAu's PcmItem/PCM/BSI writes, kept out of line so the
 * common path does not carry the per-word write-watch/reservation sequence. */
static PPU_MEM_NOINLINE void adec_write_pcm_slow(CellAdecHandle handle, u32 it,
                                                 u32 pcm, u32 bsi, u32 au)
{
    adec_zero_guest(pcm, ADEC_PCM_BYTES);

    vm_write32(it + PCMITEM_PCM_HANDLE, (u32)handle);
    vm_write32(it + PCMITEM_STATUS,     0);              /* CELL_OK */
    vm_write32(it + PCMITEM_START_ADDR, pcm);
    vm_write32(it + PCMITEM_SIZE,       ADEC_PCM_BYTES);
    adec_zero_guest(bsi, ADEC_BSI_BYTES);
    vm_write32(bsi + 0x14, ADEC_PCM_BYTES);
    vm_write32(it + PCMITEM_BSI_INFO,   bsi);
    /* Echo the AU back, which is what a real decoder does -- the guest
     * matches returned PCM against the AU it submitted. */
    vm_write32(it + PCMITEM_AU_START,
               vm_read32(au + (u32)offsetof(CellAdecAuInfo, startAddr)));
    vm_write32(it + PCMITEM_AU_SIZE,
               vm_read32(au + (u32)offsetof(CellAdecAuInfo, size)));
    vm_write32(it + PCMITEM_AU_PTS_HI,       vm_read32(au + 0x08));
    vm_write32(it + PCMITEM_AU_PTS_LO,       vm_read32(au + 0x0C));
    vm_write32(it + PCMITEM_AU_USERDATA,     vm_read32(au + 0x10));
    vm_write32(it + PCMITEM_AU_USERDATA + 4, vm_read32(au + 0x14));
}

#if defined(__clang__) || defined(__GNUC__)
  #define ADEC_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
  #define ADEC_NOINLINE __declspec(noinline)
#else
  #define ADEC_NOINLINE
#endif

/* Logged startup notifies stay in their own cold helper so the ordinary hot
 * notify path has no callee-saved spills around the log call (Clang). */
static ADEC_NOINLINE void adec_notify_logged(CellAdecHandle handle, u32 msg_type,
                                             s32 msg_data, const AdecSlot* a)
{
    adec_log_notify(handle, msg_type, msg_data, a);
    if (!a->cbFunc || !g_ps3_guest_caller) return;
    g_ps3_guest_caller(a->cbFunc, (u64)handle, (u64)msg_type,
                       (u64)(s64)msg_data, (u64)a->cbArg, 0, 0, 0, 0);
}

/* Fire one guest callback.
 *
 * The guest's cbFunc is a guest EA naming an OPD, so it goes through the
 * recompiled code's dispatcher. It used to be cast to a host function pointer
 * and called directly, which jumped to the guest address as host code:
 *
 *     [CRASH] code=0xC0000005 rip=00000000001B5F00
 *     [CRASH] last HLE NID (cellAdecDecodeAu)
 *
 * 0x1B5F00 is the guest OPD. That crash is what this function exists to stop.
 *
 * ponytail: dispatched SYNCHRONOUSLY on the caller's thread rather than from a
 * decoder thread as lv2 does. The ceiling is a guest callback that blocks
 * waiting on the thread that called DecodeAu -- give this its own thread if a
 * title ever deadlocks here. */
static ADEC_NOINLINE void adec_notify(CellAdecHandle handle, u32 msg_type, s32 msg_data)
{
    /* Both callers validate handle before the first notify; a guest callback
     * can close the slot, so only the in_use recheck is still needed. */
    const AdecSlot* a = &s_adec[handle];
    if (!a->in_use) return;
    if (PPU_MEM_UNLIKELY(s_adec_notify_logs < 4)) {
        adec_notify_logged(handle, msg_type, msg_data, a);
        return;
    }
    if (!a->cbFunc || !g_ps3_guest_caller) return;
    g_ps3_guest_caller(a->cbFunc, (u64)handle, (u64)msg_type,
                       (u64)(s64)msg_data, (u64)a->cbArg, 0, 0, 0, 0);
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

/* Cold per-word fallback for QueryAttr: keeps the watch/write-watch slow
 * stores out of the entry point's fast frame. One loop shares the per-word
 * watch/reservation sequence instead of expanding it three times. */
static const u32 k_adec_attr_words[3] = {
    0x40000u,    /* workMemSize: 256 KB */
    0x00010000u, /* adecVerUpper */
    0u           /* adecVerLower */
};

static PPU_MEM_NOINLINE void adec_query_attr_slow(u32 ea)
{
    for (u32 i = 0; i < 3u; i++)
        vm_write32(ea + i * 4u, k_adec_attr_words[i]);
}

/* cellAdecQueryAttr: how much work memory the decoder wants, before Open.
 * CellAdecAttr (guest, big-endian): +0 u32 workMemSize, +4 u32 adecVerUpper,
 * +8 u32 adecVerLower. Decoding is host-side and never touches the buffer;
 * see cellVdecQueryAttr. */
s32 cellAdecQueryAttr(const CellAdecType* type, void* attr)
{
    u32 ea = (u32)(uintptr_t)attr;
    if (!type || !ea)
        return (s32)CELL_ADEC_ERROR_ARG;
    if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u ||
                         vm_block_first_reserved(ea, 12u, NULL))) {
        adec_query_attr_slow(ea);
        return CELL_OK;
    }
    u8* const dst = vm_ptr8(ea);
    adec_put_be32(dst + 0x0, 0x40000u);
    adec_put_be32(dst + 0x4, 0x00010000u);
    adec_put_be32(dst + 0x8, 0u);
    return CELL_OK;
}

/* cellAdecOpen(type, res, cb, handle) -- FOUR arguments.
 *
 * This took five, splitting the guest's CellAdecCb struct into cbFunc + cbArg,
 * which pushed `handle` off r6 onto r7. r7 held whatever happened to be there, so
 * the null check failed and every Open returned CELL_ADEC_ERROR_ARG. ps1_netemu
 * opens a decoder for CD-DA/XA audio inside its CD-ROM constructor and gives up on
 * the error -- so the disc was never mounted and the emulator sat in its run loop
 * with nothing to run. Signature confirmed against RPCS3 (Modules/cellAdec.cpp).
 *
 * cb is a guest pointer to { u32 cbFunc; u32 cbArg; }. */
s32 cellAdecOpen(const CellAdecType* type, const CellAdecResource* res,
                 const CellAdecCb* cb, CellAdecHandle* handle)
{
    (void)res;

    u32 codec_type = type ? vm_read32(GUEST_EA(type)) : 0;   /* audioCodecType */
    u32 cb_ea      = (u32)(uintptr_t)cb;
    u32 handle_ea  = (u32)(uintptr_t)handle;
    adec_log_open(codec_type, cb_ea, handle_ea);

    if (!type || !handle_ea)
        return (s32)CELL_ADEC_ERROR_ARG;

    const u32 free_mask = ~s_adec_used_mask & ((1u << MAX_ADEC) - 1u);
    if (free_mask) {
        const int i = adec_ctz32(free_mask);
        u32 cb_func = 0, cb_arg = 0;
        if (cb_ea) {
            cb_func = vm_read32(cb_ea + 0);
            cb_arg  = vm_read32(cb_ea + 4);
        }
        /* The PcmItem is handed to the guest BY POINTER, so it cannot live
         * in host memory -- returning &host_struct is what crashed here
         * once already. */
        const u32 item_ea = ADEC_ITEM_EA(i);
        const u32 pcm_ea  = ADEC_PCM_EA(i);
        s_adec[i] = (AdecSlot){
            .in_use = 1, .codecType = codec_type,
            .cbFunc = cb_func, .cbArg = cb_arg,
            .itemEa = item_ea, .pcmEa = pcm_ea,
        };
        s_adec_used_mask |= (1u << i);
        vm_write32(handle_ea, (u32)i);
        adec_log_open_ok((u32)i, item_ea, pcm_ea);
        return CELL_OK;
    }
    return (s32)CELL_ADEC_ERROR_BUSY;
}

s32 cellAdecClose(CellAdecHandle handle)
{
    adec_log_close(handle);

    if (handle < MAX_ADEC && s_adec[handle].in_use) {
        s_adec[handle].in_use = 0;
        s_adec_used_mask &= ~(1u << handle);
        return CELL_OK;
    }
    return (s32)CELL_ADEC_ERROR_ARG;
}

s32 cellAdecStartSeq(CellAdecHandle handle, void* param)
{
    (void)param;
    adec_log_startseq(handle);

    if (handle >= MAX_ADEC || !s_adec[handle].in_use)
        return (s32)CELL_ADEC_ERROR_ARG;

    s_adec[handle].seqStarted = 1;
    return CELL_OK;
}

s32 cellAdecEndSeq(CellAdecHandle handle)
{
    /* ADEC_WHO=1: name the guest function driving this. The title calls EndSeq
     * hundreds of times against a single StartSeq, and the image has eight
     * EndSeq call sites -- the backtrace says which one. */
    adec_log_endseq(handle);

    if (handle >= MAX_ADEC || !s_adec[handle].in_use)
        return (s32)CELL_ADEC_ERROR_ARG;

    s_adec[handle].seqStarted = 0;

    adec_notify(handle, CELL_ADEC_MSG_TYPE_SEQDONE, CELL_OK);

    return CELL_OK;
}

s32 cellAdecDecodeAu(CellAdecHandle handle, const CellAdecAuInfo* auInfo)
{
    if (handle >= MAX_ADEC || !s_adec[handle].in_use)
        return (s32)CELL_ADEC_ERROR_ARG;
    if (!auInfo)
        return (s32)CELL_ADEC_ERROR_ARG;

    AdecSlot* a = &s_adec[handle];
    const u32 au = GUEST_EA(auInfo);

    if (PPU_MEM_UNLIKELY(s_adec_decode_au_logs < 32)) {
        s_adec_decode_au_logs++;
        adec_log_decode_au(handle, au);
    }

    /* Step 1: report the AU consumed. msgData is the AU INFO ADDRESS, not a
     * status -- see RPCS3 Modules/cellAdec.cpp:1345. A decoder that tracks its
     * outstanding AUs by address gets a null back if this is CELL_OK. */
    adec_notify(handle, CELL_ADEC_MSG_TYPE_AUDONE, (s32)GUEST_EA(auInfo));

    /* Step 2: Generate PCMOUT callback with dummy PCM info.
     * Without FFmpeg, we produce silence. But games that check for
     * decode completion via callbacks will proceed correctly. */
    a->auCount++;
    {
        const u32 it = a->itemEa;
        const u32 pcm = a->pcmEa;
        /* itemEa/bsi/pcm are one fixed contiguous scratch block per handle. */
        const u32 bsi = it + ADEC_BSI_OFFSET;
        if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u ||
                             vm_block_first_reserved(it, ADEC_SCRATCH_SPAN, NULL))) {
            /* bsiInfo must point at a codec info block, not be null. Resistance:
             * Fall of Man sizes each AC3 block from bsiInfo+0x14; with a null
             * pointer that read address 0x14 and came back 0, so its ring buffer
             * never filled, it never started its audio port, and its movie player
             * waited forever. ponytail: only that output-size word is filled; the
             * rest of the block is zero until a title reads another field. */
            adec_write_pcm_slow(handle, it, pcm, bsi, au);
        } else {
            u8* const itp = vm_ptr8(it);
            u8* const bsip = vm_ptr8(bsi);
            memset(bsip, 0, ADEC_ZERO_SPAN);
            adec_put_be32x4(itp, (u32)handle, 0u, pcm, ADEC_PCM_BYTES);
            adec_put_be32(bsip + 0x14, ADEC_PCM_BYTES);
            adec_put_be32(itp + PCMITEM_BSI_INFO, bsi);
            /* The AU echo is already big-endian guest memory: copying the
             * six raw words is a byte-for-byte match for the read/swap/write
             * slow path, without six swaps on the hot path. */
            memcpy(itp + PCMITEM_AU_START, vm_ptr8(au), 24u);
        }
    }
    a->hasPcm = 1;

    adec_notify(handle, CELL_ADEC_MSG_TYPE_PCMOUT, CELL_OK);

    return CELL_OK;
}

s32 cellAdecGetPcm(CellAdecHandle handle, void* outBuffer)
{
    if (PPU_MEM_UNLIKELY(s_adec_getpcm_logs < 6))
        adec_log_getpcm(handle, GUEST_EA(outBuffer));
    if (handle >= MAX_ADEC || !s_adec[handle].in_use)
        return (s32)CELL_ADEC_ERROR_ARG;

    if (!s_adec[handle].hasPcm)
        return (s32)CELL_ADEC_ERROR_EMPTY;

    /* outBuffer is the GUEST's buffer. Leaving it untouched hands the title
     * whatever happened to be there, which it then plays. */
    { const u32 out = GUEST_EA(outBuffer);
      if (out) adec_zero_guest(out, ADEC_PCM_BYTES); }

    s_adec[handle].hasPcm = 0;
    return CELL_OK;
}

s32 cellAdecGetPcmItem(CellAdecHandle handle, const CellAdecPcmItem** pcmItem)
{
    if (PPU_MEM_UNLIKELY(s_adec_getpcm_item_logs < 6))
        adec_log_getpcm_item(handle, GUEST_EA(pcmItem));
    if (handle >= MAX_ADEC || !s_adec[handle].in_use)
        return (s32)CELL_ADEC_ERROR_ARG;

    if (!s_adec[handle].hasPcm)
        return (s32)CELL_ADEC_ERROR_EMPTY;

    /* pcmItem is a GUEST CellAdecPcmItem**. Writing &host_struct here put a
     * HOST address into guest memory; the guest dereferenced it and died on a
     * wild address (rip 0x870D0E, fault 0xCFFDFFF0). Write the guest EA. */
    if (pcmItem)
        vm_write32(GUEST_EA(pcmItem), s_adec[handle].itemEa);

    return CELL_OK;
}
