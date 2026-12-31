/*
 * ps3recomp - cellMouse HLE implementation
 *
 * Mouse input. Tracks mouse state from host events and provides data
 * in PS3 CellMouseData format.
 *
 * The host input layer should call cellMouse_moveEvent(), cellMouse_buttonEvent(),
 * and cellMouse_wheelEvent() when mouse events occur.
 */

#include "cellMouse.h"
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "../../runtime/ppu/ppu_memory.h"   /* inline vm_write* / vm_memcpy_to: cellPad.c idiom */

#if defined(_MSC_VER)
#define MOUSE_NOINLINE __declspec(noinline)
#define MOUSE_FORCEINLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define MOUSE_NOINLINE __attribute__((noinline))
#define MOUSE_FORCEINLINE inline __attribute__((always_inline))
#else
#define MOUSE_NOINLINE
#define MOUSE_FORCEINLINE inline
#endif

/* HLE struct args are GUEST EAs -- write through the vm accessors. */
static inline void mouse_put_be16(u8* p, u16 v)
{
    const u16 be = ps3_bswap16(v);
    memcpy(p, &be, sizeof(be));
}

static inline void mouse_put_be32(u8* p, u32 v)
{
    const u32 be = ps3_bswap32(v);
    memcpy(p, &be, sizeof(be));
}

/* Store two already-byte-swapped 32-bit guest words as one 64-bit host store
 * (the second word lands after the first in guest byte order). */
static MOUSE_FORCEINLINE void mouse_store_words8(u8* dst, u32 raw0, u32 raw1)
{
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    const uint64_t raw = ((uint64_t)raw0 << 32) | (uint64_t)raw1;
#else
    const uint64_t raw = (uint64_t)raw0 | ((uint64_t)raw1 << 32);
#endif
    memcpy(dst, &raw, 8u);
}

/* One batched guest store for a prepared big-endian block.  Watched ranges
 * fall back to per-word writers (preserving PPU_WWATCH store widths); normal
 * stores take one range coherence check instead of one per field. */
static inline void mouse_vm_write_packed(u32 ea, const u8* buf, u32 n)
{
    if (PPU_MEM_UNLIKELY(g_ww_hi && ea < g_ww_hi && (u64)ea + n > g_ww_lo)) {
        u32 off = 0;
        for (; off + 4u <= n; off += 4u) {
            u32 raw;
            memcpy(&raw, buf + off, 4);
            vm_write32(ea + off, ps3_bswap32(raw));
        }
        for (; off + 2u <= n; off += 2u) {
            u16 raw;
            memcpy(&raw, buf + off, 2);
            vm_write16(ea + off, ps3_bswap16(raw));
        }
        if (off < n) vm_write8(ea + off, buf[off]);
        return;
    }
    vm_memcpy_to(ea, buf, n);
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        for (u32 off = 0; off + 4u <= n; off += 4u)
            ppu_resv_break_store(ea + off);
    }
}

/* Fast reservation probe for a small guest store: exact when the SPU bitmap
 * is armed, and route-to-slow on the weak-sentinel standalone build without
 * pulling a cross-TU call into the hot paths. */
static MOUSE_FORCEINLINE int mouse_block_maybe_reserved(u32 ea, u32 n)
{
    const u32 last = (ea + (n - 1u)) & ~127u;
    for (u32 line = ea & ~127u; ; line += 128u) {
        if (PPU_MEM_UNLIKELY(ppu_mem_coh_maybe_(line))) return 1;
        if (line == last) return 0;
    }
}

/* Cold gate shared by the direct guest writers: PPU_WWATCH overlap, an active
 * reservation-break regime and SPU-reserved lines all take the exact slow path. */
static MOUSE_FORCEINLINE int mouse_write_needs_slow(u32 ea, u32 n)
{
    return PPU_MEM_UNLIKELY((g_ww_hi && ea < g_ww_hi && (u64)ea + n > g_ww_lo) ||
                            g_resv_store_active > 0 ||
                            mouse_block_maybe_reserved(ea, n));
}

/* Slow 4-byte zero store: watched ranges keep the 32-bit watch width, and
 * reserved lines serialize through the lock-line lock. */
static MOUSE_NOINLINE void mouse_write_zero4_slow(u32 ea)
{
    if (PPU_MEM_UNLIKELY(g_ww_hi && ea < g_ww_hi && (u64)ea + 4u > g_ww_lo)) {
        vm_write32(ea, 0);
        return;
    }
    u8* const dst = vm_ptr8(ea);
    uint32_t first_hit = 0;
    const int reserved = PPU_MEM_UNLIKELY(vm_block_first_reserved(ea, 4u, &first_hit));
    if (reserved) spu_lockline_lock();
    const u32 raw = 0;
    memcpy(dst, &raw, 4u);
    if (reserved) {
        vm_block_notify_from(first_hit, ea, 4u);
        spu_lockline_unlock();
    }
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) ppu_resv_break_store(ea);
}

static MOUSE_FORCEINLINE void mouse_write_zero4_fast(u32 ea)
{
    const u32 raw = 0;
    memcpy(vm_ptr8(ea), &raw, 4u);
}

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

/* One 8-byte guest-shaped sample (6 data bytes + 2 zero pad bytes) so the
 * data-list fast path can move a whole CellMouseDataList entry with one store. */
typedef struct {
    CellMouseData d;
    u16 pad;
} MouseRingSample;

typedef struct {
    int  connected;
    u32  mode;          /* relative or absolute */
    u8   buttons;       /* current button state */
    /* Accumulated delta since last GetData */
    s32  acc_dx;
    s32  acc_dy;
    s32  acc_wheel;
    int  updated;
    /* Ring buffer for data list mode */
    MouseRingSample ring[CELL_MOUSE_MAX_DATA_LIST_NUM];
    u32  ring_write;
    u32  ring_count;
} MousePortState;

static int            s_mouse_initialized = 0;
static u32            s_mouse_max_connect = 0;
static MousePortState s_mouse_ports[CELL_MOUSE_MAX_MICE];


static MOUSE_NOINLINE void log_mouse_init(u32 max_connect)
{
    printf("[cellMouse] Init(max_connect=%u)\n", max_connect);
}

static MOUSE_NOINLINE void log_mouse_end(void)
{
    printf("[cellMouse] End()\n");
}

static MOUSE_NOINLINE void log_mouse_tablet(u32 port_no, u32 mode)
{
    printf("[cellMouse] SetTabletMode(port=%u, mode=%u)\n", port_no, mode);
}

static inline s32 mouse_clamp_s8(s32 v)
{
    return v > 127 ? 127 : (v < -128 ? -128 : v);
}

/* ---------------------------------------------------------------------------
 * Host event injection
 * -----------------------------------------------------------------------*/

void cellMouse_moveEvent(u32 port, s8 dx, s8 dy)
{
    if (!s_mouse_initialized || port >= CELL_MOUSE_MAX_MICE)
        return;

    MousePortState* ms = &s_mouse_ports[port];
    ms->connected = 1;

    ms->acc_dx += dx;
    ms->acc_dy += dy;
    ms->updated = 1;
}

void cellMouse_buttonEvent(u32 port, u8 button_mask, int pressed)
{
    if (!s_mouse_initialized || port >= CELL_MOUSE_MAX_MICE)
        return;

    MousePortState* ms = &s_mouse_ports[port];
    ms->connected = 1;

    if (pressed)
        ms->buttons |= button_mask;
    else
        ms->buttons &= ~button_mask;
    ms->updated = 1;
}

void cellMouse_wheelEvent(u32 port, s8 wheel)
{
    if (!s_mouse_initialized || port >= CELL_MOUSE_MAX_MICE)
        return;

    MousePortState* ms = &s_mouse_ports[port];
    ms->connected = 1;

    ms->acc_wheel += wheel;
    ms->updated = 1;
}

/* Push a snapshot into the ring buffer */
static inline void mouse_push_ring(MousePortState* ms)
{
    MouseRingSample s;
    s.d.update  = ms->updated ? 1 : 0;
    s.d.buttons = ms->buttons;

    /* Clamp accumulated deltas to s8 range */
    s.d.x_axis = (s8)mouse_clamp_s8(ms->acc_dx);
    s.d.y_axis = (s8)mouse_clamp_s8(ms->acc_dy);
    s.d.wheel  = (s8)mouse_clamp_s8(ms->acc_wheel);
    s.d.tilt   = 0;
    s.pad      = 0;

    const u32 idx = ms->ring_write & (CELL_MOUSE_MAX_DATA_LIST_NUM - 1);
    ms->ring[idx] = s;
    ms->ring_write++;
    if (ms->ring_count < CELL_MOUSE_MAX_DATA_LIST_NUM)
        ms->ring_count++;
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

s32 cellMouseInit(u32 max_connect)
{
    log_mouse_init(max_connect);

    if (s_mouse_initialized)
        return CELL_MOUSE_ERROR_ALREADY_INITIALIZED;

    if (max_connect == 0 || max_connect > CELL_MOUSE_MAX_MICE)
        return CELL_MOUSE_ERROR_INVALID_PARAMETER;

    s_mouse_initialized = 1;
    s_mouse_max_connect = max_connect;
    memset(s_mouse_ports, 0, sizeof(s_mouse_ports));

    /* No mouse is connected until the host says one is (cellMouse_moveEvent
     * and friends set ports[n].connected). This used to assert port 0 was
     * always present, which reports hardware that is not there: a title is
     * then entitled to open a mouse-driven path and wait on input that can
     * never arrive. Report what actually exists -- an unplugged port is a
     * perfectly normal thing for a title to see. */

    return CELL_OK;
}

s32 cellMouseEnd(void)
{
    log_mouse_end();

    if (!s_mouse_initialized)
        return CELL_MOUSE_ERROR_UNINITIALIZED;

    s_mouse_initialized = 0;
    return CELL_OK;
}

/* Guest CellMouseData layout (big-endian, 8 bytes): +0 update u8, +1 buttons
 * u8, +2 x_axis s8, +3 y_axis s8, +4 wheel s8, +5 tilt s8, +6..7 pad. The
 * arg is a GUEST EA -- write via vm accessors (see cellMouseGetInfo below);
 * dereferencing it as a host pointer is an instant AV. */
/* Pack the two big-endian host words straight into the guest 8-byte sample
 * (no stack bounce); PPU_WWATCH keeps its two word stores. */
static MOUSE_NOINLINE void mouse_write_words_slow(u32 dst_ea, u32 w0, u32 w1)
{
    if (PPU_MEM_UNLIKELY(g_ww_hi && dst_ea < g_ww_hi && (u64)dst_ea + 8u > g_ww_lo)) {
        vm_write32(dst_ea, w0);
        vm_write32(dst_ea + 4u, w1);
        return;
    }
    u8* const dst = vm_ptr8(dst_ea);
    uint32_t first_hit = 0;
    const int reserved = PPU_MEM_UNLIKELY(vm_block_first_reserved(dst_ea, 8u, &first_hit));
    if (reserved) spu_lockline_lock();
    const u32 raw0 = ps3_bswap32(w0);
    const u32 raw1 = ps3_bswap32(w1);
    mouse_store_words8(dst, raw0, raw1);
    if (reserved) {
        vm_block_notify_from(first_hit, dst_ea, 8u);
        spu_lockline_unlock();
    }
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        ppu_resv_break_store(dst_ea);
        ppu_resv_break_store(dst_ea + 4u);
    }
}

static MOUSE_FORCEINLINE void mouse_write_words_fast(u32 dst_ea, u32 w0, u32 w1)
{
    u8* const dst = vm_ptr8(dst_ea);
    const u32 raw0 = ps3_bswap32(w0);
    const u32 raw1 = ps3_bswap32(w1);
    memcpy(dst, &raw0, 4u);
    memcpy(dst + 4u, &raw1, 4u);
}

static MOUSE_NOINLINE s32 mouse_getdata_slow(MousePortState* ms, u32 dst_ea,
                                             u32 w0, u32 w1, s32 ret, int reset)
{
    mouse_write_words_slow(dst_ea, w0, w1);
    if (reset) {
        ms->acc_dx = 0;
        ms->acc_dy = 0;
        ms->acc_wheel = 0;
        ms->updated = 0;
    }
    return ret;
}

s32 cellMouseGetData(u32 port_no, CellMouseData* data)
{
    const u32 dst_ea = (u32)(uintptr_t)data;

    if (!s_mouse_initialized)
        return CELL_MOUSE_ERROR_UNINITIALIZED;

    if (port_no >= s_mouse_max_connect || !data)
        return CELL_MOUSE_ERROR_INVALID_PARAMETER;

    MousePortState* ms = &s_mouse_ports[port_no];
    u32 w0 = 0, w1 = 0;
    s32 ret = CELL_OK;
    int reset = 0;

    if (PPU_MEM_UNLIKELY(!ms->connected)) {
        ret = CELL_MOUSE_ERROR_NO_DEVICE;
    } else if (ms->updated) {
        /* Clamp accumulated deltas to s8 range */
        const s8 dx = (s8)mouse_clamp_s8(ms->acc_dx);
        const s8 dy = (s8)mouse_clamp_s8(ms->acc_dy);
        const s8 wh = (s8)mouse_clamp_s8(ms->acc_wheel);
        w0 = ((u32)1 << 24) | ((u32)ms->buttons << 16) |
             ((u32)(u8)dx << 8) | (u32)(u8)dy;
        w1 = (u32)(u8)wh << 24;
        reset = 1;
    } else {
        /* Idle poll: no accumulated motion, only the retained button state. */
        w0 = (u32)ms->buttons << 16;
    }

    if (PPU_MEM_UNLIKELY(mouse_write_needs_slow(dst_ea, 8u)))
        return mouse_getdata_slow(ms, dst_ea, w0, w1, ret, reset);

    mouse_write_words_fast(dst_ea, w0, w1);
    if (reset) {
        /* Reset accumulated state after the guest sample lands. */
        ms->acc_dx = 0;
        ms->acc_dy = 0;
        ms->acc_wheel = 0;
        ms->updated = 0;
    }
    return ret;
}

static MOUSE_NOINLINE s32 mouse_write_zero4_slow_ret(u32 ea, MousePortState* ms,
                                                      int clear_ring_write, s32 ret)
{
    mouse_write_zero4_slow(ea);
    if (clear_ring_write) ms->ring_write = 0;
    return ret;
}

/* Cold DataList writer: builds the packet in a stack buffer and routes it
 * through the generic watch/lock-line/reservation writer, then clears the ring
 * exactly as the fast path does. */
static MOUSE_NOINLINE s32 mouse_datalist_write_slow(MousePortState* ms, u32 ea,
                                                     u32 start, u32 count)
{
    u8 out[4 + CELL_MOUSE_MAX_DATA_LIST_NUM * 8];
    mouse_put_be32(out, count);
    for (u32 i = 0; i < count; i++) {
        const u32 idx = (start + i) & (CELL_MOUSE_MAX_DATA_LIST_NUM - 1);
        const CellMouseData* d = &ms->ring[idx].d;
        u8* p = out + 4 + i * 8;
        p[0] = d->update; p[1] = d->buttons; p[2] = (u8)d->x_axis;
        p[3] = (u8)d->y_axis; p[4] = (u8)d->wheel; p[5] = 0; p[6] = 0; p[7] = 0;
    }
    mouse_vm_write_packed(ea, out, 4u + count * 8u);
    ms->ring_count = 0;
    ms->ring_write = 0;
    return CELL_OK;
}

/* Guest CellMouseDataList layout: +0x00 list_num u32, +0x04 CellMouseData[8]. */
s32 cellMouseGetDataList(u32 port_no, CellMouseDataList* data)
{
    u32 ea = (unsigned int)(uintptr_t)data;

    if (!s_mouse_initialized)
        return CELL_MOUSE_ERROR_UNINITIALIZED;

    if (port_no >= s_mouse_max_connect || !data)
        return CELL_MOUSE_ERROR_INVALID_PARAMETER;

    MousePortState* ms = &s_mouse_ports[port_no];

    if (PPU_MEM_UNLIKELY(!ms->connected)) {
        if (PPU_MEM_UNLIKELY(mouse_write_needs_slow(ea, 4u)))
            return mouse_write_zero4_slow_ret(ea, ms, 0, CELL_MOUSE_ERROR_NO_DEVICE);
        mouse_write_zero4_fast(ea);
        return CELL_MOUSE_ERROR_NO_DEVICE;
    }

    /* Push current state into ring if there's pending data */
    if (ms->updated) {
        mouse_push_ring(ms);
        ms->acc_dx = 0;
        ms->acc_dy = 0;
        ms->acc_wheel = 0;
        ms->updated = 0;
    }

    if (ms->ring_count == 0) {
        if (PPU_MEM_UNLIKELY(mouse_write_needs_slow(ea, 4u)))
            return mouse_write_zero4_slow_ret(ea, ms, 1, CELL_OK);
        mouse_write_zero4_fast(ea);
        ms->ring_write = 0;
        return CELL_OK;   /* idle poll: empty queue already written */
    }

    const u32 count = ms->ring_count;
    u32 start = 0;
    if (ms->ring_write > CELL_MOUSE_MAX_DATA_LIST_NUM)
        start = ms->ring_write - CELL_MOUSE_MAX_DATA_LIST_NUM;
    const u32 total = 4u + count * 8u;

    if (PPU_MEM_UNLIKELY(mouse_write_needs_slow(ea, total)))
        return mouse_datalist_write_slow(ms, ea, start, count);

    /* Write the header and pre-packed 8-byte samples directly into guest memory. */
    u8* const dst = vm_ptr8(ea);
    const u32 be_count = ps3_bswap32(count);
    memcpy(dst, &be_count, 4u);
    for (u32 i = 0; i < count; i++) {
        const u32 idx = (start + i) & (CELL_MOUSE_MAX_DATA_LIST_NUM - 1);
        memcpy(dst + 4u + i * 8u, &ms->ring[idx], 8u);
    }

    /* Clear ring */
    ms->ring_count = 0;
    ms->ring_write = 0;

    return CELL_OK;
}

/* CellMouseInfo lives in GUEST memory and is BIG-ENDIAN. Layout is the SDK's
 * (cell/mouse/mouse_codes.h, CELL_MAX_MICE = 127):
 *   +0x000 u32 max_connect
 *   +0x004 u32 now_connect
 *   +0x008 u32 info
 *   +0x00C u16 vendor_id[127]    (ends +0x10A)
 *   +0x10A u16 product_id[127]   (ends +0x208)
 *   +0x208 u8  status[127]       (ends +0x287 -- 647 bytes total)
 *
 * This took a CellMouseInfo* and memset/assigned through it, which dereferences
 * the raw guest EA as a host pointer (instant AV), and the local struct declares
 * u32 arrays where hardware has u16/u16/u8, so even a translated pointer would
 * lay the fields out wrong. Neither showed up because the NID was never
 * registered: gen_hle_nids.py was handed the PRX name "sys_io", but the file is
 * cellMouse.c, so it warned once into the build noise and left every mouse NID
 * unresolved -- and the dispatcher's unresolved path answers CELL_OK, so LBP
 * polled a mouse that silently never existed.
 */
#define MOUSE_INFO_VENDOR    0x00Cu
#define MOUSE_INFO_PRODUCT   0x10Au
#define MOUSE_INFO_STATUS    0x208u
#define MOUSE_INFO_SIZE      0x287u

static MOUSE_FORCEINLINE void mouse_build_info(u8* out)
{
    memset(out, 0, MOUSE_INFO_SIZE);
    mouse_put_be32(out + 0, s_mouse_max_connect);

    /* Init accepts max_connect 1..CELL_MOUSE_MAX_MICE (2), so unroll the two
     * possible port slots without the 127/table bounds checks. */
    u32 connected = 0;
    if (s_mouse_ports[0].connected) {
        out[MOUSE_INFO_STATUS + 0] = CELL_MOUSE_STATUS_CONNECTED;
        mouse_put_be16(out + MOUSE_INFO_VENDOR  + 0, 0x054C); /* Sony */
        mouse_put_be16(out + MOUSE_INFO_PRODUCT + 0, 0x0001);
        connected = 1;
    }
    if (s_mouse_max_connect > 1u && s_mouse_ports[1].connected) {
        out[MOUSE_INFO_STATUS + 1] = CELL_MOUSE_STATUS_CONNECTED;
        mouse_put_be16(out + MOUSE_INFO_VENDOR  + 2, 0x054C);
        mouse_put_be16(out + MOUSE_INFO_PRODUCT + 2, 0x0001);
        connected++;
    }
    mouse_put_be32(out + 4, connected);
}

static MOUSE_NOINLINE s32 mouse_write_info_slow(u32 info_ea)
{
    u8 out[MOUSE_INFO_SIZE];
    mouse_build_info(out);
    mouse_vm_write_packed(info_ea, out, MOUSE_INFO_SIZE);
    return CELL_OK;
}

s32 cellMouseGetInfo(u32 info_ea)
{
    if (!s_mouse_initialized)
        return CELL_MOUSE_ERROR_UNINITIALIZED;

    if (!info_ea)
        return CELL_MOUSE_ERROR_INVALID_PARAMETER;

    if (PPU_MEM_UNLIKELY(mouse_write_needs_slow(info_ea, MOUSE_INFO_SIZE)))
        return mouse_write_info_slow(info_ea);
    mouse_build_info(vm_ptr8(info_ea));
    return CELL_OK;
}

s32 cellMouseSetTabletMode(u32 port_no, u32 mode)
{
    log_mouse_tablet(port_no, mode);

    if (!s_mouse_initialized)
        return CELL_MOUSE_ERROR_UNINITIALIZED;

    if (port_no >= CELL_MOUSE_MAX_MICE)
        return CELL_MOUSE_ERROR_INVALID_PARAMETER;

    s_mouse_ports[port_no].mode = mode;
    return CELL_OK;
}

s32 cellMouseClearBuf(u32 port_no)
{
    if (!s_mouse_initialized)
        return CELL_MOUSE_ERROR_UNINITIALIZED;

    if (port_no >= CELL_MOUSE_MAX_MICE)
        return CELL_MOUSE_ERROR_INVALID_PARAMETER;

    MousePortState* ms = &s_mouse_ports[port_no];
    ms->acc_dx = 0;
    ms->acc_dy = 0;
    ms->acc_wheel = 0;
    ms->updated = 0;
    ms->ring_count = 0;
    ms->ring_write = 0;

    return CELL_OK;
}
