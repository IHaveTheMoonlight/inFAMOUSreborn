/*
 * ps3recomp - cellDmux HLE implementation
 *
 * Stub demuxer that accepts PAMF data and reports AU-found callbacks.
 * Without real MPEG-TS parsing, this provides the API surface games
 * expect while the video pipeline is built out.
 */

#include "cellDmux.h"
#include <stdio.h>
#include <string.h>
#include "../../runtime/ppu/ppu_memory.h"   /* vm_write*: guest EA -> host, byte-swapped */
#include "../guest_struct.h"   /* GUEST_EA, guest_struct_load/store */

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

typedef struct {
    int in_use;
    CellDmuxCbMsg cbFunc;
    void* cbArg;
    u32 streamType;
    /* Stream data tracking for demux processing */
    u32 streamAddr;
    u32 streamSize;
    u64 userData;
    u32 auSeqNo;        /* running AU sequence counter */
    u32 esMask;         /* enabled ES slots belonging to this demuxer */
} DmuxSlot;

typedef struct {
    int in_use;
    u32 dmuxId;
    CellDmuxEsFilterId filterId;
    CellDmuxCbEsMsg esCbFunc;
    void* esCbArg;
    CellDmuxAuInfo currentAu;
    int hasAu;
} DmuxEsSlot;

static DmuxSlot s_dmux[CELL_DMUX_MAX_HANDLES];
static DmuxEsSlot s_es[CELL_DMUX_MAX_ES];
static u32 s_dmux_used_mask;
static u32 s_es_used_mask;

static inline int dmux_ctz32(u32 v)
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

/* Per-call trace logs (SetStream/AU_FOUND/Reset/Flush/Disable) are capped on
 * the hot paths; lifecycle logs stay unconditional. */
static int s_dmux_set_stream_logs;
static int s_dmux_au_found_logs;
static int s_dmux_reset_logs;
static int s_dmux_flush_logs;
static int s_dmux_disable_logs;
#define DMUX_HOT_LOG_CAP 32

/* Cold diagnostic helpers: keep printf formatting/stack out of the dispatch
 * and AU-retrieval hot paths. */
static PPU_MEM_NOINLINE void dmux_log_open(u32 stream_type)
{
    printf("[cellDmux] Open(streamType=%u)\n", stream_type);
}

static PPU_MEM_NOINLINE void dmux_log_open_ok(u32 handle)
{
    printf("[cellDmux] Open -> handle=%u\n", handle);
}

static PPU_MEM_NOINLINE void dmux_log_close(CellDmuxHandle handle)
{
    printf("[cellDmux] Close(handle=%u)\n", handle);
}

static PPU_MEM_NOINLINE void dmux_log_enable_es(CellDmuxHandle handle, u32 major, u32 minor)
{
    printf("[cellDmux] EnableEs(dmux=%u, major=%u, minor=%u)\n", handle, major, minor);
}

static PPU_MEM_NOINLINE void dmux_log_disable_es(CellDmuxEsHandle esHandle)
{
    printf("[cellDmux] DisableEs(es=%u)\n", esHandle);
}

static PPU_MEM_NOINLINE void dmux_log_set_stream(CellDmuxHandle handle, u32 addr,
                                                 u32 size, b8 discontinuity)
{
    printf("[cellDmux] SetStream(handle=%u, addr=0x%X, size=%u, discont=%d)\n",
           handle, addr, size, discontinuity);
}

static PPU_MEM_NOINLINE void dmux_log_au_found(int es, u32 addr, u32 size, u64 pts)
{
    printf("[cellDmux] ES %d: AU_FOUND (addr=0x%X, size=%u, pts=%llu)\n",
           es, addr, size, (unsigned long long)pts);
}

static PPU_MEM_NOINLINE void dmux_log_reset_stream(CellDmuxHandle handle)
{
    printf("[cellDmux] ResetStream(handle=%u)\n", handle);
}

static PPU_MEM_NOINLINE void dmux_log_flush_es(CellDmuxEsHandle esHandle)
{
    printf("[cellDmux] FlushEs(es=%u)\n", esHandle);
}

static inline void dmux_clear_has_au(u32 mask)
{
    while (mask) {
        const int i = dmux_ctz32(mask);
        mask &= mask - 1u;
        s_es[i].hasAu = 0;
    }
}

/* ---------------------------------------------------------------------------
 * Demuxer lifecycle
 * -----------------------------------------------------------------------*/

s32 cellDmuxOpen(const CellDmuxType* type, const CellDmuxResource* res,
                  CellDmuxCbMsg cbFunc, void* cbArg, CellDmuxHandle* handle)
{
    (void)res;

    const u32 stream_type = type ? vm_read32(GUEST_EA(type)) : 0;
    dmux_log_open(stream_type);

    if (!type || !handle)
        return (s32)CELL_DMUX_ERROR_ARG;

    const u32 free_mask = ~s_dmux_used_mask &
                          ((1u << CELL_DMUX_MAX_HANDLES) - 1u);
    if (free_mask) {
        const int i = dmux_ctz32(free_mask);
        DmuxSlot* const dmux = &s_dmux[i];
        dmux->in_use = 1;
        dmux->cbFunc = cbFunc;
        dmux->cbArg = cbArg;
        dmux->streamType = stream_type;
        dmux->streamAddr = 0;
        dmux->streamSize = 0;
        dmux->userData = 0;
        dmux->auSeqNo = 0;
        dmux->esMask = 0;
        s_dmux_used_mask |= (1u << i);
        vm_write32((u32)(uintptr_t)handle, (u32)i);
        dmux_log_open_ok((u32)i);
        return CELL_OK;
    }
    return (s32)CELL_DMUX_ERROR_BUSY;
}

s32 cellDmuxClose(CellDmuxHandle handle)
{
    dmux_log_close(handle);

    if (handle >= CELL_DMUX_MAX_HANDLES || !s_dmux[handle].in_use)
        return (s32)CELL_DMUX_ERROR_ARG;

    /* Close associated ES handles via this dmux's own bitmask. */
    DmuxSlot* dmux = &s_dmux[handle];
    u32 mask = dmux->esMask;
    u32 closed = 0;
    while (mask) {
        const int i = dmux_ctz32(mask);
        mask &= mask - 1u;
        if (s_es[i].in_use && s_es[i].dmuxId == handle) {
            s_es[i].in_use = 0;
            closed |= (1u << i);
        }
    }
    s_es_used_mask &= ~closed;

    dmux->esMask = 0;
    dmux->in_use = 0;
    s_dmux_used_mask &= ~(1u << handle);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * ES management
 * -----------------------------------------------------------------------*/

s32 cellDmuxEnableEs(CellDmuxHandle handle, const CellDmuxEsFilterId* esFilterId,
                      const CellDmuxEsResource* esRes,
                      CellDmuxCbEsMsg esCbFunc, void* esCbArg,
                      CellDmuxEsHandle* esHandle)
{
    (void)esRes;

    /* One word read covers both filter bytes; the big-endian first word holds
     * major in its top byte and minor in the next, matching the old two reads
     * while also being the exact host word copied into filterId below. */
    const u32 fid = esFilterId ? vm_read32(GUEST_EA(esFilterId)) : 0u;
    const u32 major = fid >> 24;
    const u32 minor = (fid >> 16) & 0xFFu;
    dmux_log_enable_es(handle, major, minor);

    if (handle >= CELL_DMUX_MAX_HANDLES || !s_dmux[handle].in_use)
        return (s32)CELL_DMUX_ERROR_ARG;
    if (!esFilterId || !esHandle)
        return (s32)CELL_DMUX_ERROR_ARG;

    const u32 free_mask = ~s_es_used_mask & ((1u << CELL_DMUX_MAX_ES) - 1u);
    if (free_mask) {
        const int i = dmux_ctz32(free_mask);
        DmuxEsSlot* const es = &s_es[i];
        es->in_use = 1;
        es->dmuxId = handle;
        memcpy(&es->filterId, &fid, sizeof(es->filterId));
        es->esCbFunc = esCbFunc;
        es->esCbArg = esCbArg;
        es->hasAu = 0;
        s_es_used_mask |= (1u << i);
        s_dmux[handle].esMask |= (1u << i);
        vm_write32((u32)(uintptr_t)esHandle, (u32)i);
        return CELL_OK;
    }
    return (s32)CELL_DMUX_ERROR_BUSY;
}

static inline s32 dmux_disable_es_core(CellDmuxEsHandle esHandle)
{
    if (esHandle >= CELL_DMUX_MAX_ES || !s_es[esHandle].in_use)
        return (s32)CELL_DMUX_ERROR_ARG;

    const u32 dmux_id = s_es[esHandle].dmuxId;
    if (dmux_id < CELL_DMUX_MAX_HANDLES)
        s_dmux[dmux_id].esMask &= ~(1u << esHandle);
    s_es[esHandle].in_use = 0;
    s_es_used_mask &= ~(1u << esHandle);
    return CELL_OK;
}

s32 cellDmuxDisableEs(CellDmuxEsHandle esHandle)
{
    const s32 rc = dmux_disable_es_core(esHandle);
    if (PPU_MEM_UNLIKELY(s_dmux_disable_logs < DMUX_HOT_LOG_CAP)) {
        s_dmux_disable_logs++;
        dmux_log_disable_es(esHandle);
    }
    return rc;
}

/* ---------------------------------------------------------------------------
 * Data feeding
 * -----------------------------------------------------------------------*/

s32 cellDmuxSetStream(CellDmuxHandle handle, u32 streamAddr, u32 streamSize,
                       b8 discontinuity, u64 userData)
{
    if (PPU_MEM_UNLIKELY(s_dmux_set_stream_logs < DMUX_HOT_LOG_CAP)) {
        s_dmux_set_stream_logs++;
        dmux_log_set_stream(handle, streamAddr, streamSize, discontinuity);
    }

    if (handle >= CELL_DMUX_MAX_HANDLES || !s_dmux[handle].in_use)
        return (s32)CELL_DMUX_ERROR_ARG;

    DmuxSlot* dmux = &s_dmux[handle];

    /* Track the stream data */
    dmux->streamAddr = streamAddr;
    dmux->streamSize = streamSize;
    dmux->userData = userData;

    if (discontinuity) {
        /* On discontinuity, reset AU sequence and clear pending AUs */
        dmux->auSeqNo = 0;
        dmux_clear_has_au(dmux->esMask);
    }

    /*
     * Synthesize one AU per enabled ES from the entire stream buffer.
     * Real demux would parse PES/MPEG-TS headers; here we present the
     * whole input as a single Access Unit per elementary stream, which
     * is sufficient for games that simply shuttle data through the
     * demux -> vdec/adec pipeline.
     */
    u32 active = dmux->esMask;
    while (active) {
        const u32 i = (u32)dmux_ctz32(active);

        DmuxEsSlot* es = &s_es[i];
        const u32 seq = dmux->auSeqNo;

        /* Fill in AU info — treat entire stream as one AU */
        es->currentAu.auAddr = streamAddr;
        es->currentAu.auSize = streamSize;
        es->currentAu.pts    = (u64)seq * 3003; /* ~29.97 fps tick */
        es->currentAu.dts    = es->currentAu.pts;
        es->currentAu.userData = userData;
        es->currentAu.isRap  = (seq == 0) ? 1 : 0;
        es->currentAu.reserved = 0;
        es->hasAu = 1;

        if (PPU_MEM_UNLIKELY(s_dmux_au_found_logs < DMUX_HOT_LOG_CAP)) {
            s_dmux_au_found_logs++;
            dmux_log_au_found((int)i, streamAddr, streamSize, es->currentAu.pts);
        }

        /* Fire AU_FOUND callback */
        if (es->esCbFunc)
            es->esCbFunc(handle, i,
                         CELL_DMUX_ES_MSG_TYPE_AU_FOUND,
                         0, es->esCbArg);
        /* Reload after the callback: it may disable/re-enable an ES. The
         * cursor excludes lower indices already visited this call, exactly
         * like the old loop counter, without a seen bitmask. */
        active = dmux->esMask & (~0u << (i + 1u));
    }

    dmux->auSeqNo++;

    /* Signal demux completion after all ES callbacks have fired */
    if (dmux->cbFunc)
        dmux->cbFunc(handle, CELL_DMUX_MSG_TYPE_DEMUX_DONE,
                     0, dmux->cbArg);

    return CELL_OK;
}

static inline s32 dmux_reset_stream_core(CellDmuxHandle handle)
{
    if (handle >= CELL_DMUX_MAX_HANDLES || !s_dmux[handle].in_use)
        return (s32)CELL_DMUX_ERROR_ARG;

    DmuxSlot* dmux = &s_dmux[handle];
    /* Clear pending AUs from all ES handles and reset stream tracking */
    dmux_clear_has_au(dmux->esMask);
    dmux->streamAddr = 0;
    dmux->streamSize = 0;
    dmux->auSeqNo = 0;

    return CELL_OK;
}

s32 cellDmuxResetStream(CellDmuxHandle handle)
{
    const s32 rc = dmux_reset_stream_core(handle);
    if (PPU_MEM_UNLIKELY(s_dmux_reset_logs < DMUX_HOT_LOG_CAP)) {
        s_dmux_reset_logs++;
        dmux_log_reset_stream(handle);
    }
    return rc;
}

s32 cellDmuxResetStreamAndWaitDone(CellDmuxHandle handle)
{
    return cellDmuxResetStream(handle);
}

/* ---------------------------------------------------------------------------
 * AU retrieval
 * -----------------------------------------------------------------------*/

s32 cellDmuxGetAu(CellDmuxEsHandle esHandle, CellDmuxAuInfo** auInfo, u32* auInfoNum)
{
    if (esHandle >= CELL_DMUX_MAX_ES || !s_es[esHandle].in_use)
        return (s32)CELL_DMUX_ERROR_ARG;

    if (!s_es[esHandle].hasAu)
        return (s32)CELL_DMUX_ERROR_EMPTY;

    if (auInfo)
        *auInfo = &s_es[esHandle].currentAu;
    if (auInfoNum)
        vm_write32((u32)(uintptr_t)auInfoNum, (u32)1);

    return CELL_OK;
}

s32 cellDmuxPeekAu(CellDmuxEsHandle esHandle, CellDmuxAuInfo** auInfo, u32* auInfoNum)
{
    return cellDmuxGetAu(esHandle, auInfo, auInfoNum);
}

s32 cellDmuxReleaseAu(CellDmuxEsHandle esHandle)
{
    if (esHandle >= CELL_DMUX_MAX_ES || !s_es[esHandle].in_use)
        return (s32)CELL_DMUX_ERROR_ARG;

    s_es[esHandle].hasAu = 0;
    return CELL_OK;
}

s32 cellDmuxFlushEs(CellDmuxEsHandle esHandle)
{
    if (PPU_MEM_UNLIKELY(s_dmux_flush_logs < DMUX_HOT_LOG_CAP)) {
        s_dmux_flush_logs++;
        dmux_log_flush_es(esHandle);
    }

    if (esHandle >= CELL_DMUX_MAX_ES || !s_es[esHandle].in_use)
        return (s32)CELL_DMUX_ERROR_ARG;

    DmuxEsSlot* es = &s_es[esHandle];
    es->hasAu = 0;

    if (es->esCbFunc)
        es->esCbFunc(es->dmuxId, esHandle,
                     CELL_DMUX_ES_MSG_TYPE_FLUSH_DONE,
                     0, es->esCbArg);

    return CELL_OK;
}
