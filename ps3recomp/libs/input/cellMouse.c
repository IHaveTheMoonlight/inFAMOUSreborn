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

/* Fast 4-byte zero store for the disconnected/idle list poll paths. */
static inline void mouse_write_zero4(u32 ea)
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

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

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
    CellMouseData ring[CELL_MOUSE_MAX_DATA_LIST_NUM];
    u32  ring_write;
    u32  ring_count;
} MousePortState;

static int            s_mouse_initialized = 0;
static u32            s_mouse_max_connect = 0;
static MousePortState s_mouse_ports[CELL_MOUSE_MAX_MICE];

#if defined(_MSC_VER)
#define MOUSE_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define MOUSE_NOINLINE __attribute__((noinline))
#else
#define MOUSE_NOINLINE
#endif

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
    CellMouseData d;
    d.update  = ms->updated ? 1 : 0;
    d.buttons = ms->buttons;

    /* Clamp accumulated deltas to s8 range */
    d.x_axis = (s8)mouse_clamp_s8(ms->acc_dx);
    d.y_axis = (s8)mouse_clamp_s8(ms->acc_dy);
    d.wheel  = (s8)mouse_clamp_s8(ms->acc_wheel);
    d.tilt   = 0;

    const u32 idx = ms->ring_write & (CELL_MOUSE_MAX_DATA_LIST_NUM - 1);
    ms->ring[idx] = d;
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
static inline void mouse_write_data(unsigned long long ea, u8 update, u8 buttons,
                                    s8 x, s8 y, s8 wheel)
{
    /* Pack the 8 big-endian bytes in registers and write them straight to the
     * guest buffer (no stack bounce); PPU_WWATCH keeps its two word stores. */
    const u32 dst_ea = (u32)ea;
    const u32 w0 = ((u32)update << 24) | ((u32)buttons << 16) |
                   ((u32)(u8)x << 8) | (u32)(u8)y;
    const u32 w1 = (u32)(u8)wheel << 24;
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
    memcpy(dst, &raw0, 4u);
    memcpy(dst + 4u, &raw1, 4u);
    if (reserved) {
        vm_block_notify_from(first_hit, dst_ea, 8u);
        spu_lockline_unlock();
    }
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        ppu_resv_break_store(dst_ea);
        ppu_resv_break_store(dst_ea + 4u);
    }
}

s32 cellMouseGetData(u32 port_no, CellMouseData* data)
{
    unsigned long long ea = (unsigned int)(uintptr_t)data;

    if (!s_mouse_initialized)
        return CELL_MOUSE_ERROR_UNINITIALIZED;

    if (port_no >= s_mouse_max_connect || !data)
        return CELL_MOUSE_ERROR_INVALID_PARAMETER;

    MousePortState* ms = &s_mouse_ports[port_no];

    if (!ms->connected) {
        mouse_write_data(ea, 0, 0, 0, 0, 0);
        return CELL_MOUSE_ERROR_NO_DEVICE;
    }

    if (!ms->updated) {
        /* Idle poll: no accumulated motion, only the retained button state. */
        mouse_write_data(ea, 0, ms->buttons, 0, 0, 0);
        return CELL_OK;
    }

    /* Clamp accumulated deltas to s8 range */
    const s8 dx = (s8)mouse_clamp_s8(ms->acc_dx);
    const s8 dy = (s8)mouse_clamp_s8(ms->acc_dy);
    const s8 wh = (s8)mouse_clamp_s8(ms->acc_wheel);

    mouse_write_data(ea, 1, ms->buttons, dx, dy, wh);

    /* Reset accumulated state */
    ms->acc_dx = 0;
    ms->acc_dy = 0;
    ms->acc_wheel = 0;
    ms->updated = 0;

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

    if (!ms->connected) {
        mouse_write_zero4(ea);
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
        mouse_write_zero4(ea);
        ms->ring_write = 0;
        return CELL_OK;   /* idle poll: empty queue already written */
    }

    u8 out[4 + CELL_MOUSE_MAX_DATA_LIST_NUM * 8];
    mouse_put_be32(out, ms->ring_count);

    u32 start = 0;
    if (ms->ring_write > CELL_MOUSE_MAX_DATA_LIST_NUM)
        start = ms->ring_write - CELL_MOUSE_MAX_DATA_LIST_NUM;

    for (u32 i = 0; i < ms->ring_count; i++) {
        u32 idx = (start + i) & (CELL_MOUSE_MAX_DATA_LIST_NUM - 1);
        const CellMouseData* d = &ms->ring[idx];
        u8* p = out + 4 + i * 8;
        p[0] = d->update; p[1] = d->buttons; p[2] = (u8)d->x_axis;
        p[3] = (u8)d->y_axis; p[4] = (u8)d->wheel; p[5] = 0; p[6] = 0; p[7] = 0;
    }
    mouse_vm_write_packed(ea, out, 4 + ms->ring_count * 8);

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
#define MOUSE_INFO_MAX_MICE  127u

s32 cellMouseGetInfo(u32 info_ea)
{
    if (!s_mouse_initialized)
        return CELL_MOUSE_ERROR_UNINITIALIZED;

    if (!info_ea)
        return CELL_MOUSE_ERROR_INVALID_PARAMETER;

    u8 out[MOUSE_INFO_SIZE];
    memset(out, 0, sizeof out);
    mouse_put_be32(out + 0, s_mouse_max_connect);

    u32 connected = 0;
    for (u32 i = 0; i < s_mouse_max_connect && i < MOUSE_INFO_MAX_MICE
                    && i < CELL_MOUSE_MAX_MICE; i++) {
        if (!s_mouse_ports[i].connected)
            continue;
        out[MOUSE_INFO_STATUS + i] = CELL_MOUSE_STATUS_CONNECTED;
        mouse_put_be16(out + MOUSE_INFO_VENDOR  + i * 2, 0x054C); /* Sony */
        mouse_put_be16(out + MOUSE_INFO_PRODUCT + i * 2, 0x0001);
        connected++;
    }
    mouse_put_be32(out + 4, connected);

    mouse_vm_write_packed((u32)info_ea, out, MOUSE_INFO_SIZE);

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
