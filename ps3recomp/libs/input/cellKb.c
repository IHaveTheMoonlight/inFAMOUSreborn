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

/* HLE args are GUEST effective addresses; guest structs are BIG-ENDIAN. Write
 * through the vm accessors (cellPad.c idiom) -- dereferencing the "pointer"
 * as host memory faults (LBP: cellKbGetInfo memset at guest-stack EA
 * 0x0FEFF814 crashed the boot right after the loading phase). */
extern void vm_write8 (unsigned long long a, unsigned char  v);
extern void vm_write16(unsigned long long a, unsigned short v);
extern void vm_write32(unsigned long long a, unsigned int   v);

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

#if defined(_MSC_VER)
#define KB_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define KB_NOINLINE __attribute__((noinline))
#else
#define KB_NOINLINE
#endif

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

static u16 kb_raw_to_ascii(u16 raw, u32 mkey)
{
    int shifted = (mkey & (CELL_KB_MKEY_L_SHIFT | CELL_KB_MKEY_R_SHIFT)) != 0;

    /* Letters A-Z */
    if (raw >= CELL_KEYC_A && raw <= CELL_KEYC_Z) {
        u16 base = (u16)('a' + (raw - CELL_KEYC_A));
        if (shifted) base = (u16)(base - 32);
        return base;
    }
    /* Numbers 1-9,0 */
    if (raw >= CELL_KEYC_1 && raw <= CELL_KEYC_9) {
        if (shifted) {
            const char shifted_nums[] = "!@#$%^&*(";
            return (u16)shifted_nums[raw - CELL_KEYC_1];
        }
        return (u16)('1' + (raw - CELL_KEYC_1));
    }
    if (raw == CELL_KEYC_0) return shifted ? (u16)')' : (u16)'0';
    if (raw == CELL_KEYC_ENTER) return (u16)'\n';
    if (raw == CELL_KEYC_ESCAPE) return (u16)0x1B;
    if (raw == CELL_KEYC_BS) return (u16)'\b';
    if (raw == CELL_KEYC_TAB) return (u16)'\t';
    if (raw == CELL_KEYC_SPACE) return (u16)' ';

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
s32 cellKbGetData(u32 port_no, CellKbData* data)
{
    unsigned long long ea = (unsigned int)(uintptr_t)data;

    if (!s_kb_initialized)
        return CELL_KB_ERROR_UNINITIALIZED;

    if (port_no >= s_kb_max_connect || !data)
        return CELL_KB_ERROR_INVALID_PARAMETER;

    KbPortState* kb = &s_kb_ports[port_no];

    if (!kb->connected) {
        vm_write32(ea + 0x00, 0);
        vm_write32(ea + 0x04, 0);
        vm_write32(ea + 0x08, 0);
        return CELL_KB_ERROR_NO_DEVICE;
    }

    vm_write32(ea + 0x00, kb->led);
    vm_write32(ea + 0x04, kb->mkey);

    const int ascii = (kb->codetype == CELL_KB_CODETYPE_ASCII);
    const u32 mkey = kb->mkey;

    if (kb->rmode == CELL_KB_RMODE_PACKET) {
        /* Return buffered key events */
        const s32 n = kb->event_count;
        vm_write32(ea + 0x08, (u32)n);
        if (n > 0) {
            const u32 key_base = ea + 0x0C;
            for (s32 i = 0; i < n && i < CELL_KB_MAX_KEYCODES; i++) {
                u16 code = kb->event_buf[i];
                if (ascii) code = kb_raw_to_ascii(code, mkey);
                vm_write16(key_base + (u32)i * 2, code);
            }
            /* Clear event buffer after reading */
            kb->event_count = 0;
        }
    } else {
        /* INPUTCHAR mode: report currently held keys */
        if (kb->key_count == 0) {
            vm_write32(ea + 0x08, 0);
        } else {
            const u32 key_base = ea + 0x0C;
            s32 count = 0;
            for (int w = 0; w < KB_MAX_TRACKED_KEYS / 64 && count < CELL_KB_MAX_KEYCODES; w++) {
                uint64_t bits = kb->key_bits[w];
                while (bits && count < CELL_KB_MAX_KEYCODES) {
                    const int bit = kb_ctz64(bits);
                    bits &= bits - 1;
                    u16 code = (u16)((w << 6) + bit);
                    if (ascii) code = kb_raw_to_ascii(code, mkey);
                    vm_write16(key_base + (u32)count * 2, code);
                    count++;
                }
            }
            vm_write32(ea + 0x08, (u32)count);
        }
    }

    return CELL_OK;
}

/* Guest CellKbInfo layout (big-endian): +0x00 max_connect u32, +0x04
 * now_connect u32, +0x08 info u32, +0x0C status[] u8 PER KEYBOARD (bytes,
 * not u32s -- SDK/RPCS3 layout). */
s32 cellKbGetInfo(CellKbInfo* info)
{
    unsigned long long ea = (unsigned int)(uintptr_t)info;

    if (!s_kb_initialized)
        return CELL_KB_ERROR_UNINITIALIZED;

    if (!info)
        return CELL_KB_ERROR_INVALID_PARAMETER;

    vm_write32(ea + 0x00, s_kb_max_connect);
    vm_write32(ea + 0x08, 0);                      /* system info flags */

    u32 connected = 0;
    for (u32 i = 0; i < s_kb_max_connect; i++) {
        int on = s_kb_ports[i].connected;
        vm_write8(ea + 0x0C + i, on ? CELL_KB_STATUS_CONNECTED : 0);
        if (on) connected++;
    }
    vm_write32(ea + 0x04, connected);              /* now_connect */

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
