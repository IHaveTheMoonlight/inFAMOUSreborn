/*
 * ps3recomp - cellKb HLE implementation
 *
 * Keyboard input. Tracks key state from host keyboard events and provides
 * data in PS3 CellKbData format.
 *
 * The host input layer (SDL2 event loop, etc.) should call cellKb_keyEvent()
 * whenever a key is pressed or released.
 */

#include "cellKb.h"
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include "../../runtime/ppu/ppu_memory.h"   /* inline vm_write* / vm_memcpy_to: cellPad.c idiom */

#if defined(_MSC_VER)
#define KB_NOINLINE __declspec(noinline)
#define KB_FORCEINLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define KB_NOINLINE __attribute__((noinline))
#define KB_FORCEINLINE inline __attribute__((always_inline))
#else
#define KB_NOINLINE
#define KB_FORCEINLINE inline
#endif

/* HLE args are GUEST effective addresses; guest structs are BIG-ENDIAN. Write
 * through the vm accessors (cellPad.c idiom) -- dereferencing the "pointer"
 * as host memory faults (LBP: cellKbGetInfo memset at guest-stack EA
 * 0x0FEFF814 crashed the boot right after the loading phase). */
static inline void kb_put_be32(u8* p, u32 v)
{
    const u32 be = ps3_bswap32(v);
    memcpy(p, &be, 4u);
}

/* Byte-swap count host-order u16 keycodes in place to guest big-endian.  The
 * simple loop auto-vectorizes to SSE2/SSE4.1/AVX2 or NEON swaps on every
 * optimizing compiler and stays a correct portable scalar loop elsewhere.
 * Kept out of line so the two slow builders share one compact kernel. */
static KB_NOINLINE void kb_bswap16_inplace(u8* p, u32 count)
{
    for (u32 i = 0; i < count; i++) {
        u16 w;
        memcpy(&w, p + (size_t)i * 2u, 2u);
        w = ps3_bswap16(w);
        memcpy(p + (size_t)i * 2u, &w, 2u);
    }
}

/* One batched guest store for a prepared big-endian packet: one coherence
 * check/lock-line notification instead of one per field/keycode.  PPU_WWATCH
 * is a cold diagnostic path, so route watched ranges through the per-word
 * writers to keep its exact store widths; reservation breaks are applied per
 * 32-bit store after the copy. */
static inline void kb_vm_write_packed(u32 ea, const u8* buf, u32 n)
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

/* Cold half of the 12-byte big-endian header write: watched ranges keep the
 * exact per-word writers, SPU-reserved lines take the lock-line path, and
 * reservation breaks preserve one notification per 32-bit store. */
static KB_NOINLINE s32 kb_vm_write_be3_slow(u32 ea, u32 w0, u32 w1, u32 w2, s32 ret)
{
    if (PPU_MEM_UNLIKELY(g_ww_hi && ea < g_ww_hi && (u64)ea + 12u > g_ww_lo)) {
        vm_write32(ea, w0);
        vm_write32(ea + 4u, w1);
        vm_write32(ea + 8u, w2);
        return ret;
    }
    u8* const dst = vm_ptr8(ea);
    uint32_t first_hit = 0;
    const int reserved = PPU_MEM_UNLIKELY(vm_block_first_reserved(ea, 12u, &first_hit));
    if (reserved) spu_lockline_lock();
    const u32 b0 = ps3_bswap32(w0);
    const u32 b1 = ps3_bswap32(w1);
    const u32 b2 = ps3_bswap32(w2);
    memcpy(dst, &b0, 4u);
    memcpy(dst + 4u, &b1, 4u);
    memcpy(dst + 8u, &b2, 4u);
    if (reserved) {
        vm_block_notify_from(first_hit, ea, 12u);
        spu_lockline_unlock();
    }
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        ppu_resv_break_store(ea);
        ppu_resv_break_store(ea + 4u);
        ppu_resv_break_store(ea + 8u);
    }
    return ret;
}

/* Fast reservation probe for a <=128-byte store: exact when the SPU bitmap
 * is armed (armed gate loaded once for every line in the range), and
 * route-to-slow on the weak-sentinel standalone build without pulling a
 * cross-TU call into the hot writer. */
static KB_FORCEINLINE int kb_block_maybe_reserved(u32 ea, u32 n)
{
    const u32 first = ea & ~127u;
    const u32 last = (ea + n - 1u) & ~127u;
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
    const int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (PPU_MEM_UNLIKELY(armed <= 0)) {
#if !defined(SPU_COHERENCY_H)
        if (PPU_MEM_UNLIKELY(armed < 0)) return 1;
#endif
        return 0;
    }
    for (u32 line = first; ; line += 128u) {
        if (PPU_MEM_UNLIKELY(ppu_mem_coh_bit_(line))) return 1;
        if (line == last) return 0;
    }
#else
    for (u32 line = first; ; line += 128u) {
        if (PPU_MEM_UNLIKELY(spu_coh_is_reserved(line))) return 1;
        if (line == last) return 0;
    }
#endif
}

static KB_FORCEINLINE int kb_write_needs_slow(u32 ea, u32 n)
{
    return PPU_MEM_UNLIKELY((g_ww_hi && ea < g_ww_hi && (u64)ea + n > g_ww_lo) ||
                            g_resv_store_active > 0 ||
                            kb_block_maybe_reserved(ea, n));
}

/* Direct 12-byte big-endian header write for the idle/steady-state GetData
 * paths (led, mkey, len=0): one coherence probe, no stack staging buffer; the
 * caller tail-calls this leaf and the rare watch/reservation states tail-call
 * the slow half. */
static KB_FORCEINLINE s32 kb_vm_write_be3(u32 ea, u32 w0, u32 w1, u32 w2, s32 ret)
{
    if (PPU_MEM_UNLIKELY((g_ww_hi && ea < g_ww_hi && (u64)ea + 12u > g_ww_lo) ||
                         g_resv_store_active > 0 ||
                         kb_block_maybe_reserved(ea, 12u)))
        return kb_vm_write_be3_slow(ea, w0, w1, w2, ret);
    u8* const dst = vm_ptr8(ea);
    const u32 b0 = ps3_bswap32(w0);
    const u32 b1 = ps3_bswap32(w1);
    const u32 b2 = ps3_bswap32(w2);
    memcpy(dst, &b0, 4u);
    memcpy(dst + 4u, &b1, 4u);
    memcpy(dst + 8u, &b2, 4u);
    return ret;
}

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

#define KB_MAX_TRACKED_KEYS 256

typedef struct {
    int  connected;
    u32  rmode;         /* CELL_KB_RMODE_INPUTCHAR or CELL_KB_RMODE_PACKET */
    u32  codetype;      /* CELL_KB_CODETYPE_RAW or CELL_KB_CODETYPE_ASCII */
    u32  mkey;          /* Current modifier flags */
    u32  led;           /* Current LED flags */
    uint64_t key_bits[KB_MAX_TRACKED_KEYS / 64]; /* one bit per pressed key */
    s32  key_count;     /* Number of set entries in key_bits (idle fast path) */
    /* Ring buffer for key events (PACKET mode) */
    u16  event_buf[CELL_KB_MAX_KEYCODES];
    s32  event_count;
} KbPortState;

static int         s_kb_initialized = 0;
static u32         s_kb_max_connect = 0;
static KbPortState s_kb_ports[CELL_KB_MAX_KEYBOARDS];

static KB_NOINLINE void log_kb_init(u32 max_connect)
{
    printf("[cellKb] Init(max_connect=%u)\n", max_connect);
}

static KB_NOINLINE void log_kb_end(void)
{
    printf("[cellKb] End()\n");
}

static KB_NOINLINE void log_kb_rmode(u32 port_no, u32 rmode)
{
    printf("[cellKb] SetReadMode(port=%u, rmode=%u)\n", port_no, rmode);
}

static KB_NOINLINE void log_kb_codetype(u32 port_no, u32 codetype)
{
    printf("[cellKb] SetCodeType(port=%u, codetype=%u)\n", port_no, codetype);
}

static inline int kb_ctz64(uint64_t v)
{
#if defined(_MSC_VER)
    unsigned long idx;
#if defined(_M_X64) || defined(_M_ARM64)
    _BitScanForward64(&idx, v);
    return (int)idx;
#else
    if (_BitScanForward(&idx, (unsigned long)v)) return (int)idx;
    _BitScanForward(&idx, (unsigned long)(v >> 32));
    return (int)idx + 32;
#endif
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(v);
#else
    int n = 0;
    while (!(v & 1u)) { v >>= 1; n++; }
    return n;
#endif
}

/* ---------------------------------------------------------------------------
 * Host key event injection
 * -----------------------------------------------------------------------*/

void cellKb_keyEvent(u32 port, u16 keycode, int pressed)
{
    if (!s_kb_initialized || port >= CELL_KB_MAX_KEYBOARDS)
        return;

    KbPortState* kb = &s_kb_ports[port];
    kb->connected = 1;

    if (keycode < KB_MAX_TRACKED_KEYS) {
        uint64_t* const word = &kb->key_bits[keycode >> 6];
        const uint64_t mask = (uint64_t)1 << (keycode & 63);
        const uint64_t old = *word;
        if (pressed) {
            if (!(old & mask)) {
                *word = old | mask;
                kb->key_count++;
            }
        } else if (old & mask) {
            *word = old & ~mask;
            kb->key_count--;
        }
    }

    /* Update modifier flags (0xE0..0xE7 map to bits 0..7 in order). */
    const u32 mod = (u32)keycode - 0xE0u;
    if (mod < 8u) {
        const u32 mflag = 1u << mod;
        if (pressed) kb->mkey |= mflag;
        else         kb->mkey &= ~mflag;
    }

    /* In packet mode, buffer the keycode on press */
    if (kb->rmode == CELL_KB_RMODE_PACKET && pressed) {
        if (kb->event_count < CELL_KB_MAX_KEYCODES) {
            kb->event_buf[kb->event_count++] = keycode;
        }
    }
}

/* ---------------------------------------------------------------------------
 * Keycode conversion: RAW (USB HID) to ASCII
 * -----------------------------------------------------------------------*/

/* 128-entry LUT per shift state: every unmapped byte maps to itself, matching
 * the original per-range branch fallback.  raw >= 0x80 always falls back. */
static const u8 s_kb_ascii_lut[2][128] = {
    {
        0, 1, 2, 3, 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l',
        'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z',
        '1', '2', '3', '4', '5', '6', '7', '8', '9', '0', '\n', 0x1B, '\b', '\t', ' ',
        45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
        64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
        80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
        96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
        112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127
    },
    {
        0, 1, 2, 3, 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L',
        'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
        '!', '@', '#', '$', '%', '^', '&', '*', '(', ')', '\n', 0x1B, '\b', '\t', ' ',
        45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
        64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
        80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
        96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
        112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127
    }
};

static inline u16 kb_raw_to_ascii(u16 raw, u32 mkey)
{
    if (raw < 128u) {
        const u32 shifted = (mkey & (CELL_KB_MKEY_L_SHIFT | CELL_KB_MKEY_R_SHIFT)) != 0;
        return (u16)s_kb_ascii_lut[shifted][raw];
    }
    return raw; /* fallback */
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

s32 cellKbInit(u32 max_connect)
{
    log_kb_init(max_connect);

    if (s_kb_initialized)
        return CELL_KB_ERROR_ALREADY_INITIALIZED;

    if (max_connect == 0 || max_connect > CELL_KB_MAX_KEYBOARDS)
        return CELL_KB_ERROR_INVALID_PARAMETER;

    s_kb_initialized = 1;
    s_kb_max_connect = max_connect;
    memset(s_kb_ports, 0, sizeof(s_kb_ports));

    /* Assume keyboard 0 is always connected on the host */
    s_kb_ports[0].connected = 1;
    s_kb_ports[0].rmode = CELL_KB_RMODE_INPUTCHAR;
    s_kb_ports[0].codetype = CELL_KB_CODETYPE_ASCII;

    return CELL_OK;
}

s32 cellKbEnd(void)
{
    log_kb_end();

    if (!s_kb_initialized)
        return CELL_KB_ERROR_UNINITIALIZED;

    s_kb_initialized = 0;
    return CELL_OK;
}

/* Guest CellKbData layout (big-endian): +0x00 led u32, +0x04 mkey u32,
 * +0x08 len s32, +0x0C keycode[62] u16. */

static KB_NOINLINE s32 kb_getdata_packet_slow(KbPortState* kb, u32 ea,
                                              u32 led, u32 mkey, s32 n)
{
    u8 out[12 + CELL_KB_MAX_KEYCODES * 2];
    kb_put_be32(out + 0x00, led);
    kb_put_be32(out + 0x04, mkey);
    kb_put_be32(out + 0x08, (u32)n);
    const int ascii = (kb->codetype == CELL_KB_CODETYPE_ASCII);
    const s32 lim = n > CELL_KB_MAX_KEYCODES ? CELL_KB_MAX_KEYCODES : n;
    u32 total = 12;
    if (n > 0) {
        for (s32 i = 0; i < lim; i++) {
            u16 code = kb->event_buf[i];
            if (ascii) code = kb_raw_to_ascii(code, mkey);
            memcpy(out + total, &code, 2u);
            total += 2;
        }
        kb_bswap16_inplace(out + 12, (u32)lim);
        /* Clear event buffer after reading */
        kb->event_count = 0;
    }
    kb_vm_write_packed(ea, out, total);
    return CELL_OK;
}

static KB_NOINLINE s32 kb_getdata_keys_slow(KbPortState* kb, u32 ea,
                                            u32 led, u32 mkey)
{
    u8 out[12 + CELL_KB_MAX_KEYCODES * 2];
    kb_put_be32(out + 0x00, led);
    kb_put_be32(out + 0x04, mkey);
    const int ascii = (kb->codetype == CELL_KB_CODETYPE_ASCII);
    s32 count = 0;
    u32 total = 12;
    for (int w = 0; w < KB_MAX_TRACKED_KEYS / 64 && count < CELL_KB_MAX_KEYCODES; w++) {
        uint64_t bits = kb->key_bits[w];
        while (bits && count < CELL_KB_MAX_KEYCODES) {
            const int bit = kb_ctz64(bits);
            bits &= bits - 1;
            u16 code = (u16)((w << 6) + bit);
            if (ascii) code = kb_raw_to_ascii(code, mkey);
            memcpy(out + total, &code, 2u);
            total += 2;
            count++;
        }
    }
    kb_bswap16_inplace(out + 12, (u32)count);
    kb_put_be32(out + 0x08, (u32)count);
    kb_vm_write_packed(ea, out, total);
    return CELL_OK;
}

/* Non-idle GetData modes (buffered events / held-key list) live behind one
 * cold entry so the steady-state call below stays a flat tail-call leaf. */
static KB_NOINLINE s32 kb_getdata_active_slow(KbPortState* kb, u32 out_ea)
{
    const u32 led = kb->led;
    const u32 mkey = kb->mkey;
    if (kb->rmode == CELL_KB_RMODE_PACKET) {
        const s32 n = kb->event_count;
        if (n != 0) return kb_getdata_packet_slow(kb, out_ea, led, mkey, n);
    } else if (kb->key_count != 0) {
        return kb_getdata_keys_slow(kb, out_ea, led, mkey);
    }
    return kb_vm_write_be3(out_ea, led, mkey, 0, CELL_OK);
}

s32 cellKbGetData(u32 port_no, CellKbData* data)
{
    unsigned long long ea = (unsigned int)(uintptr_t)data;

    if (!s_kb_initialized)
        return CELL_KB_ERROR_UNINITIALIZED;

    if (port_no >= s_kb_max_connect || !data)
        return CELL_KB_ERROR_INVALID_PARAMETER;

    KbPortState* kb = &s_kb_ports[port_no];
    const u32 out_ea = (u32)ea;

    if (PPU_MEM_UNLIKELY(!kb->connected))
        return kb_vm_write_be3(out_ea, 0, 0, 0, CELL_KB_ERROR_NO_DEVICE);
    const u32 led = kb->led;
    const u32 mkey = kb->mkey;
    if (kb->rmode == CELL_KB_RMODE_PACKET) {
        /* Return buffered key events */
        if (PPU_MEM_UNLIKELY(kb->event_count != 0))
            return kb_getdata_active_slow(kb, out_ea);
    } else if (PPU_MEM_UNLIKELY(kb->key_count != 0)) {
        /* INPUTCHAR mode: report currently held keys */
        return kb_getdata_active_slow(kb, out_ea);
    }
    return kb_vm_write_be3(out_ea, led, mkey, 0, CELL_OK);
}

/* Guest CellKbInfo layout (big-endian): +0x00 max_connect u32, +0x04
 * now_connect u32, +0x08 info u32, +0x0C status[] u8 PER KEYBOARD (bytes,
 * not u32s -- SDK/RPCS3 layout). */
static KB_FORCEINLINE void kb_build_info(u8* out)
{
    const u32 max_connect = s_kb_max_connect;     /* Init allows 1 or 2 */
    const int on0 = s_kb_ports[0].connected != 0;
    kb_put_be32(out + 0x00, max_connect);
    kb_put_be32(out + 0x08, 0);                    /* system info flags */
    out[0x0C] = (u8)(on0 ? CELL_KB_STATUS_CONNECTED : 0);

    u32 connected = (u32)on0;
    if (max_connect > 1u) {
        const int on1 = s_kb_ports[1].connected != 0;
        out[0x0D] = (u8)(on1 ? CELL_KB_STATUS_CONNECTED : 0);
        connected += (u32)on1;
    }
    kb_put_be32(out + 0x04, connected);            /* now_connect */
}

static KB_NOINLINE s32 kb_write_info_slow(u32 ea)
{
    u8 out[12 + CELL_KB_MAX_KEYBOARDS];
    kb_build_info(out);
    kb_vm_write_packed(ea, out, 12u + s_kb_max_connect);
    return CELL_OK;
}

s32 cellKbGetInfo(CellKbInfo* info)
{
    u32 ea = (unsigned int)(uintptr_t)info;

    if (!s_kb_initialized)
        return CELL_KB_ERROR_UNINITIALIZED;

    if (!info)
        return CELL_KB_ERROR_INVALID_PARAMETER;

    const u32 total = 12u + s_kb_max_connect;
    if (PPU_MEM_UNLIKELY(kb_write_needs_slow(ea, total)))
        return kb_write_info_slow(ea);
    kb_build_info(vm_ptr8(ea));
    return CELL_OK;
}

s32 cellKbSetReadMode(u32 port_no, u32 rmode)
{
    log_kb_rmode(port_no, rmode);

    if (!s_kb_initialized)
        return CELL_KB_ERROR_UNINITIALIZED;

    if (port_no >= CELL_KB_MAX_KEYBOARDS)
        return CELL_KB_ERROR_INVALID_PARAMETER;

    if (rmode != CELL_KB_RMODE_INPUTCHAR && rmode != CELL_KB_RMODE_PACKET)
        return CELL_KB_ERROR_INVALID_PARAMETER;

    s_kb_ports[port_no].rmode = rmode;
    return CELL_OK;
}

s32 cellKbSetCodeType(u32 port_no, u32 codetype)
{
    log_kb_codetype(port_no, codetype);

    if (!s_kb_initialized)
        return CELL_KB_ERROR_UNINITIALIZED;

    if (port_no >= CELL_KB_MAX_KEYBOARDS)
        return CELL_KB_ERROR_INVALID_PARAMETER;

    if (codetype != CELL_KB_CODETYPE_RAW && codetype != CELL_KB_CODETYPE_ASCII)
        return CELL_KB_ERROR_INVALID_PARAMETER;

    s_kb_ports[port_no].codetype = codetype;
    return CELL_OK;
}

s32 cellKbClearBuf(u32 port_no)
{
    if (!s_kb_initialized)
        return CELL_KB_ERROR_UNINITIALIZED;

    if (port_no >= CELL_KB_MAX_KEYBOARDS)
        return CELL_KB_ERROR_INVALID_PARAMETER;

    memset(s_kb_ports[port_no].key_bits, 0, sizeof(s_kb_ports[port_no].key_bits));
    s_kb_ports[port_no].key_count = 0;
    s_kb_ports[port_no].event_count = 0;
    return CELL_OK;
}
