/*
 * ps3recomp - cellVdec HLE implementation
 *
 * Stub video decoder. Accepts AU data and delivers AUDONE callbacks
 * but does not perform actual H.264/MPEG-2 decoding. Games that
 * require video playback will need an FFmpeg/libav integration here.
 */

#include "cellVdec.h"
#include <stdio.h>
#include <stdlib.h>   /* getenv */
#include <string.h>
#include "../guest_struct.h"   /* GUEST_EA, vm_read/vm_write: guest EA -> host */
#include "ps3emu/guest_call.h" /* g_ps3_guest_caller -- cbFunc is a GUEST OPD */
#include "../../runtime/memory/vm.h"     /* VM_HLE_INJECT_BASE */

#if defined(__GNUC__) || defined(__clang__)
  #define VDEC_NOINLINE __attribute__((noinline))
#else
  #define VDEC_NOINLINE
#endif

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/
#define MAX_VDEC 4

typedef struct {
    int in_use;
    u32 codecType;
    u32 cbFunc;         /* guest EA of the callback's OPD */
    u32 cbArg;          /* guest EA handed back to it     */
    int seqStarted;
    CellVdecPicItem lastPic;
    int hasPic;
    u32 auCount;        /* total AUs decoded */
    u16 width;          /* configured resolution (0 = use default) */
    u16 height;
} VdecSlot;

static VdecSlot s_vdec[MAX_VDEC];

/* Per-handle 16 KiB store scratch (pattern fill / odd-width UYVY row / pic
 * item). Keeping it in BSS instead of on the helper stacks removes 16 KiB
 * stack frames, stack-clash probes and stack-protector canaries from the
 * picture and pic-item paths while keeping concurrent handles independent. */
static u32 s_vdec_scratch[MAX_VDEC][4096];

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables per-call logs.
 * Resolving the env var is outlined so hot entry frames only test one int. */
static int s_vdec_verbose = -1;

static PPU_MEM_NOINLINE int vdec_trace_resolve(void)
{
    const char* e = getenv("PS3_VERBOSE");
    const int v = (e && e[0] && e[0] != '0') ? 1 : 0;
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&s_vdec_verbose, v, __ATOMIC_RELAXED);
#else
    s_vdec_verbose = v;
#endif
    return v;
}

static inline int vdec_trace_on(void)
{
#if defined(__GNUC__) || defined(__clang__)
    const int v = __atomic_load_n(&s_vdec_verbose, __ATOMIC_RELAXED);
#else
    const int v = s_vdec_verbose;
#endif
    if (PPU_MEM_UNLIKELY(v < 0))
        return vdec_trace_resolve();
    return v;
}

/* Cold trace helpers keep formatting/code size out of the hot frames. */
static PPU_MEM_NOINLINE void vdec_trace_open_req(u32 codec_type)
{
    printf("[cellVdec] Open(codecType=%u)\n", codec_type);
}
static PPU_MEM_NOINLINE void vdec_trace_open_done(u32 handle)
{
    printf("[cellVdec] Open -> handle=%u\n", handle);
}
static PPU_MEM_NOINLINE void vdec_trace_handle(const char* op, u32 handle)
{
    printf("[cellVdec] %s(handle=%u)\n", op, handle);
}
static PPU_MEM_NOINLINE void vdec_trace_decode_au(u32 handle, u32 addr,
                                                  u32 size, u64 pts)
{
    printf("[cellVdec] DecodeAu(handle=%u, addr=0x%X, size=%u, pts=%llu)\n",
           handle, addr, size, (unsigned long long)pts);
}
static PPU_MEM_NOINLINE void vdec_trace_framerate(u32 handle, u32 code)
{
    printf("[cellVdec] SetFrameRate(handle=%u, code=%u)\n", handle, code);
}

/* Batch-store big-endian guest words (same WWATCH, SPU coherency and
 * reservation semantics as the per-word vm_write* path, at a fraction of
 * the cost for the 0x100-byte pic item and black-frame rows). */
static void vdec_store_be(u32 ea, const u8* be, size_t nbytes)
{
    if (!nbytes)
        return;
    if (PPU_MEM_UNLIKELY(g_ww_hi && ea < g_ww_hi && (u64)ea + nbytes > g_ww_lo)) {
        for (size_t off = 0; off < nbytes; off += 4u) {
            u32 raw;
            memcpy(&raw, be + off, 4);
            PS3_WW_CHECK(ea + (u32)off, ps3_bswap32(raw), 4);
        }
    }
    vm_memcpy_to(ea, be, nbytes);
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        for (size_t off = 0; off < nbytes; off += 4u)
            ppu_resv_break_store(ea + (u32)off);
    }
}

static inline void vdec_put_be32(u8* be, size_t off, u32 v)
{
    const u32 w = ps3_bswap32(v);
    memcpy(be + off, &w, 4);
}

static inline void vdec_put_be64(u8* be, size_t off, u64 v)
{
    const u64 w = ps3_bswap64(v);
    memcpy(be + off, &w, 8);
}

/* Fill a 4-byte-aligned guest range with one repeated byte, keeping the
 * same WWATCH, SPU coherency and PPU reservation semantics as vdec_store_be
 * but without materialising a row buffer or paying per-row store overhead. */
static void vdec_store_fill(u32 ea, u8 val, size_t nbytes)
{
    if (!nbytes)
        return;
    if (PPU_MEM_UNLIKELY(g_ww_hi && ea < g_ww_hi && (u64)ea + nbytes > g_ww_lo)) {
        const u32 v = (u32)val * 0x01010101u;
        for (size_t off = 0; off < nbytes; off += 4u)
            PS3_WW_CHECK(ea + (u32)off, v, 4);
    }
    vm_memset(ea, val, nbytes);
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        for (size_t off = 0; off < nbytes; off += 4u)
            ppu_resv_break_store(ea + (u32)off);
    }
}

/* Fill a 4-byte-aligned guest range with a repeated big-endian 32-bit word.
 * Streams a pre-repeated scratch block so a whole contiguous plane is one
 * sequence of large block stores instead of per-row stores; WWATCH and
 * reservation breaks are still reported word-for-word in byte order. The
 * caller supplies the handle's scratch block so this helper carries no 16 KiB
 * stack frame. */
static VDEC_NOINLINE void vdec_store_pattern32(u32 ea, u32 word, size_t nbytes,
                                                u8* scratch)
{
    if (!nbytes)
        return;
    if (PPU_MEM_UNLIKELY(g_ww_hi && ea < g_ww_hi && (u64)ea + nbytes > g_ww_lo)) {
        for (size_t off = 0; off < nbytes; off += 4u)
            PS3_WW_CHECK(ea + (u32)off, word, 4);
    }
    if (nbytes < 4u)
        return;
    const u32 be = ps3_bswap32(word);
    const u64 pair = ((u64)be << 32) | (u64)be;
    /* Round the scratch fill up to a whole pattern word so a short final
     * tail can reuse the same block with a single store loop below. */
    const size_t fill = (nbytes < 16384u)
        ? ((nbytes + 3u) & ~(size_t)3u)
        : 16384u;
    size_t off = 0;
    for (; off + 32u <= fill; off += 32u) {
        memcpy(scratch + off,        &pair, 8u);
        memcpy(scratch + off + 8u,   &pair, 8u);
        memcpy(scratch + off + 16u,  &pair, 8u);
        memcpy(scratch + off + 24u,  &pair, 8u);
    }
    for (; off + 8u <= fill; off += 8u)
        memcpy(scratch + off, &pair, 8u);
    if (fill & 4u)
        memcpy(scratch + (fill & ~(size_t)7u), &be, 4u);
    off = 0;
    while (off < nbytes) {
        size_t len = nbytes - off;
        if (len > 16384u)
            len = 16384u;
        vm_memcpy_to(ea + (u32)off, scratch, len);
        off += len;
    }
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        for (size_t r = 0; r < nbytes; r += 4u)
            ppu_resv_break_store(ea + (u32)r);
    }
}

/* Outlined odd-width UYVY fallback: builds one repeated row once and stores
 * it per scanline in the handle's scratch block. */
static VDEC_NOINLINE void vdec_store_uyvy_rows(u32 dst, u32 rowlen, u32 nwords,
                                                 u32 h, u32 be_pattern,
                                                 u32* row_words)
{
    for (u32 x = 0; x < nwords; x++)
        row_words[x] = be_pattern;
    const u8* row = (const u8*)row_words;
    const size_t store_bytes = (size_t)nwords * 4u;
    for (u32 y = 0; y < h; y++)
        vdec_store_be(dst + (u64)y * rowlen, row, store_bytes);
}

/* Deliver a vdec message to the guest callback (handle, msgType, msgData,
 * cbArg). It is a guest OPD, so it goes through g_ps3_guest_caller; this used
 * to call it as a host function pointer, which crashes the first time a
 * title's callback is reached.
 * ponytail: synchronous on the caller's thread, like adec_notify; give it a
 * decoder thread if a title's callback ever blocks on the DecodeAu caller. */
static void vdec_notify(CellVdecHandle handle, u32 msg_type, s32 msg_data)
{
    if (PPU_MEM_UNLIKELY(handle >= MAX_VDEC || !s_vdec[handle].in_use)) return;
    const VdecSlot* v = &s_vdec[handle];
    if (PPU_MEM_UNLIKELY(!v->cbFunc || !g_ps3_guest_caller)) return;
    g_ps3_guest_caller(v->cbFunc, (u64)handle, (u64)msg_type,
                       (u64)(s64)msg_data, (u64)v->cbArg, 0, 0, 0, 0);
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

/* cellVdecQueryAttr: how much work memory the decoder wants, before Open.
 * CellVdecAttr (guest, big-endian): +0 u32 memSize, +4 u8 cmdDepth,
 * +8 u32 decoderVerUpper, +0xC u32 decoderVerLower.
 * Decoding is host-side, so the guest's buffer is never touched; memSize only
 * has to be something the title can allocate. cmdDepth sizes the title's own
 * AU queue, so it must not be 0. Unimplemented, the call left the struct
 * unfilled and a movie player (Resistance: Fall of Man) gave up and retried
 * forever. */
s32 cellVdecQueryAttr(const CellVdecType* type, void* attr)
{
    u32 ea = (u32)(uintptr_t)attr;
    if (!type || !ea)
        return (s32)CELL_VDEC_ERROR_ARG;
    vm_write32(ea + 0x0, 0x100000);   /* memSize: 1 MB */
    vm_write8 (ea + 0x4, 4);          /* cmdDepth */
    vm_write32(ea + 0x8, 0x00010000); /* decoderVerUpper */
    vm_write32(ea + 0xC, 0);          /* decoderVerLower */
    return CELL_OK;
}

/* cellVdecOpen(type, res, cb, handle) -- FOUR arguments, like cellAdecOpen.
 * cb is a guest pointer to { u32 cbFunc; u32 cbArg; }. Declared with five,
 * `handle` came from r7 instead of r6: the handle was written somewhere
 * random and the title's own handle stayed 0 (Resistance: Fall of Man opened
 * handle 1, then called StartSeq(0)); four Opens later every call was BUSY. */
s32 cellVdecOpen(const CellVdecType* type, const CellVdecResource* res,
                  const CellVdecCb* cb, CellVdecHandle* handle)
{
    (void)res;
    u32 cb_ea = (u32)(uintptr_t)cb;

    u32 codec_type = type ? vm_read32(GUEST_EA(type)) : 0;   /* codecType */
    if (PPU_MEM_UNLIKELY(vdec_trace_on()))
        vdec_trace_open_req(codec_type);

    if (!type || !handle)
        return (s32)CELL_VDEC_ERROR_ARG;

    for (int i = 0; i < MAX_VDEC; i++) {
        if (!s_vdec[i].in_use) {
            memset(&s_vdec[i], 0, sizeof(VdecSlot));
            s_vdec[i].in_use = 1;
            s_vdec[i].codecType = codec_type;
            s_vdec[i].cbFunc = cb_ea ? vm_read32(cb_ea + 0) : 0;
            s_vdec[i].cbArg  = cb_ea ? vm_read32(cb_ea + 4) : 0;
            vm_write32((u32)(uintptr_t)handle, (u32)i);
            if (PPU_MEM_UNLIKELY(vdec_trace_on()))
                vdec_trace_open_done((u32)i);
            return CELL_OK;
        }
    }
    return (s32)CELL_VDEC_ERROR_BUSY;
}

s32 cellVdecClose(CellVdecHandle handle)
{
    if (PPU_MEM_UNLIKELY(vdec_trace_on()))
        vdec_trace_handle("Close", handle);

    if (handle >= MAX_VDEC || !s_vdec[handle].in_use)
        return (s32)CELL_VDEC_ERROR_ARG;

    s_vdec[handle].in_use = 0;
    return CELL_OK;
}

s32 cellVdecStartSeq(CellVdecHandle handle)
{
    if (PPU_MEM_UNLIKELY(vdec_trace_on()))
        vdec_trace_handle("StartSeq", handle);

    if (handle >= MAX_VDEC || !s_vdec[handle].in_use)
        return (s32)CELL_VDEC_ERROR_ARG;

    s_vdec[handle].seqStarted = 1;
    return CELL_OK;
}

s32 cellVdecEndSeq(CellVdecHandle handle)
{
    if (PPU_MEM_UNLIKELY(vdec_trace_on()))
        vdec_trace_handle("EndSeq", handle);

    if (handle >= MAX_VDEC || !s_vdec[handle].in_use)
        return (s32)CELL_VDEC_ERROR_ARG;

    s_vdec[handle].seqStarted = 0;

    /* Notify sequence done */
    vdec_notify(handle, CELL_VDEC_MSG_TYPE_SEQDONE, CELL_OK);

    return CELL_OK;
}

s32 cellVdecDecodeAu(CellVdecHandle handle, s32 mode, const CellVdecAuInfo* auInfo)
{
    (void)mode;

    if (handle >= MAX_VDEC || !s_vdec[handle].in_use)
        return (s32)CELL_VDEC_ERROR_ARG;
    if (!auInfo)
        return (s32)CELL_VDEC_ERROR_ARG;

    VdecSlot* v = &s_vdec[handle];

    /* CellVdecAuInfo mixes u32 and u64, so read each guest field directly:
     * big-endian u64s are high word first, and vm_read64 swaps the halves as
     * one load. Reading in place avoids the temporary 32-byte word array (and
     * the stack canary it pulled into this hot entry frame). */
    const u32 au_ea = GUEST_EA(auInfo);
    CellVdecAuInfo au;
    au.startAddr = vm_read32(au_ea + 0u);
    au.size      = vm_read32(au_ea + 4u);
    au.pts       = vm_read64(au_ea + 8u);
    au.dts       = vm_read64(au_ea + 16u);
    au.userData  = vm_read64(au_ea + 24u);

    if (PPU_MEM_UNLIKELY(vdec_trace_on()))
        vdec_trace_decode_au(handle, au.startAddr, au.size, au.pts);

    /* Step 1: Report AU consumed */
    vdec_notify(handle, CELL_VDEC_MSG_TYPE_AUDONE, CELL_OK);

    /* Step 2: Generate a dummy PICOUT callback.
     * Without FFmpeg, we can't actually decode video. But games expect the
     * PICOUT callback to fire for each AU, so we generate a placeholder
     * picture. Games that only check for completion (not pixel data) will
     * proceed correctly. */
    v->auCount++;
    CellVdecPicItem* p = &v->lastPic;
    p->codecType = v->codecType;
    p->startAddr = au.startAddr;
    p->size      = au.size;
    p->auNum     = v->auCount;
    p->pts       = au.pts;
    p->dts       = au.dts;
    p->userData  = au.userData;
    p->status    = 0; /* OK */
    p->picFmt    = CELL_VDEC_PIC_FMT_YUV420P;
    p->width     = v->width ? v->width : 1280;
    p->height    = v->height ? v->height : 720;
    v->hasPic    = 1;

    vdec_notify(handle, CELL_VDEC_MSG_TYPE_PICOUT, CELL_OK);

    return CELL_OK;
}

/* Guest-resident pic items. cellVdecGetPicItem hands the title a POINTER to a
 * CellVdecPicItem, so it has to live in guest memory, big-endian; writing
 * &host_struct through the guest's out-pointer crashed Resistance: Fall of Man
 * inside its PICOUT callback. One 0x100-byte block per decoder after cellAdec's
 * scratch (VM_HLE_INJECT_BASE + 0x40000..0x50000): the item at +0, the codec
 * info it points to at +0x80.
 *
 * Guest CellVdecPicItem: +0x00 codecType, +0x04 startAddr, +0x08 size,
 * +0x0C u8 auNum, +0x10 auPts[2] {upper,lower}, +0x20 auDts[2],
 * +0x30 u64 auUserData[2], +0x40 status, +0x44 attr (0 normal, 1 skipped),
 * +0x48 picInfo. CellVdecAvcInfo and CellVdecMpeg2Info both begin with
 * u16 horizontalSize, u16 verticalSize; the rest of the info block is zero. */
#define VDEC_ITEM_EA(h)  (VM_HLE_INJECT_BASE + 0x50000u + (u32)(h) * 0x100u)
#define VDEC_INFO_EA(h)  (VDEC_ITEM_EA(h) + 0x80u)

static void vdec_write_item(CellVdecHandle handle)
{
    const VdecSlot* v = &s_vdec[handle];
    const CellVdecPicItem* p = &v->lastPic;
    const u32 it = VDEC_ITEM_EA(handle), info = VDEC_INFO_EA(handle);
    u8* be = (u8*)s_vdec_scratch[handle];
    memset(be, 0, 0x100);
    /* Adjacent BE u32 fields pack into one 64-bit swap+store. */
    vdec_put_be64(be, 0x00, ((u64)v->codecType << 32) | (u64)p->startAddr);
    vdec_put_be64(be, 0x08, ((u64)p->size << 32) | 0x01000000ULL); /* u8 auNum = 1 */
    vdec_put_be64(be, 0x10, p->pts);                   /* auPts[0] */
    vdec_put_be64(be, 0x18, ~0ULL);                    /* auPts[1] sentinel */
    vdec_put_be64(be, 0x20, p->dts);                   /* auDts[0] */
    vdec_put_be64(be, 0x28, ~0ULL);
    vdec_put_be64(be, 0x30, p->userData);              /* auUserData[0] */
    vdec_put_be32(be, 0x48, info);                     /* picInfo */
    vdec_put_be32(be, 0x80, ((u32)p->width << 16) | (u32)p->height);
    vdec_store_be(it, be, 0x100u);
}

/* cellVdecGetPicItem(handle, &item): the NEXT picture's item, without
 * consuming it; cellVdecGetPicture is what takes it off the queue. */
s32 cellVdecGetPicItem(CellVdecHandle handle, const CellVdecPicItem** picItem)
{
    u32 out = (u32)(uintptr_t)picItem;
    if (handle >= MAX_VDEC || !s_vdec[handle].in_use || !out)
        return (s32)CELL_VDEC_ERROR_ARG;
    if (!s_vdec[handle].hasPic)
        return (s32)CELL_VDEC_ERROR_EMPTY;
    vdec_write_item(handle);
    vm_write32(out, VDEC_ITEM_EA(handle));
    return CELL_OK;
}

/* cellVdecGetPicture(handle, format, outBuff): copy the next picture out in
 * the requested format and consume it. format is a guest CellVdecPicFormat
 * { u32 formatType; u32 colorMatrixType; u8 alpha; }; formatType 0 ARGB32,
 * 1 RGBA32, 2 UYVY422, 3 YUV420 planar.
 * ponytail: there is no H.264/MPEG-2 decoder behind this, so the picture is
 * black at the item's size (1280x720 unless set). Real frames need a decoder;
 * titles that only pace playback on PICOUT/GetPicture run as they should. */
s32 cellVdecGetPicture(CellVdecHandle handle, const void* format, void* outBuff)
{
    u32 fmt_ea = (u32)(uintptr_t)format, dst = (u32)(uintptr_t)outBuff;
    if (handle >= MAX_VDEC || !s_vdec[handle].in_use || !fmt_ea)
        return (s32)CELL_VDEC_ERROR_ARG;
    VdecSlot* v = &s_vdec[handle];
    if (!v->hasPic)
        return (s32)CELL_VDEC_ERROR_EMPTY;
    v->hasPic = 0;
    if (!dst)
        return CELL_OK;                                /* a skip: consume only */

    u32 type  = vm_read32(fmt_ea + 0);
    u8  alpha = vm_read8(fmt_ea + 8);
    u32 w = v->lastPic.width, h = v->lastPic.height;
    u8* const scratch = (u8*)s_vdec_scratch[handle];
    switch (type) {
    case 0: case 1: {                                  /* ARGB32 / RGBA32 */
        const u32 rowlen = w * 4u;
        const u32 pattern = (type == 0) ? (u32)alpha : ((u32)alpha << 24);
        if (pattern == 0) {
            vdec_store_fill(dst, 0, (size_t)rowlen * (size_t)h);
            return CELL_OK;
        }
        vdec_store_pattern32(dst, pattern, (size_t)rowlen * (size_t)h,
                             scratch);
        return CELL_OK; }
    case 2: {                                          /* UYVY: U Y V Y */
        const u32 rowlen = w * 2u;
        const u32 nwords = rowlen >> 2;
        const size_t store_bytes = (size_t)nwords * 4u;
        if (store_bytes == (size_t)rowlen) {
            vdec_store_pattern32(dst, 0x10801080u,
                                 store_bytes * (size_t)h, scratch);
            return CELL_OK;
        }
        vdec_store_uyvy_rows(dst, rowlen, nwords, h, ps3_bswap32(0x10801080u),
                             s_vdec_scratch[handle]);
        return CELL_OK; }
    default: {                                         /* YUV420 planar */
        const u32 lwords = w >> 2;
        const size_t luma_bytes = (size_t)lwords * 4u;
        if (luma_bytes == (size_t)w) {
            vdec_store_fill(dst, 0x10, (size_t)w * (size_t)h);
        } else {
            for (u32 y = 0; y < h; y++)
                vdec_store_fill(dst + (u64)y * w, 0x10, luma_bytes);
        }
        const u32 cw = w / 2u;
        const u32 cwords = cw >> 2;
        const size_t chroma_bytes = (size_t)cwords * 4u;
        const u32 c = dst + w * h;
        if (chroma_bytes == (size_t)cw) {
            vdec_store_fill(c, 0x80, (size_t)cw * (size_t)h);
        } else {
            for (u32 y = 0; y < h; y++)
                vdec_store_fill(c + (u64)y * cw, 0x80, chroma_bytes);
        }
        return CELL_OK; }
    }
}

s32 cellVdecSetFrameRate(CellVdecHandle handle, u32 frameRateCode)
{
    if (PPU_MEM_UNLIKELY(vdec_trace_on()))
        vdec_trace_framerate(handle, frameRateCode);

    if (handle >= MAX_VDEC || !s_vdec[handle].in_use)
        return (s32)CELL_VDEC_ERROR_ARG;

    return CELL_OK;
}
