/*
 * ps3recomp - cellKey2char HLE implementation
 *
 * Maps HID keyboard scancodes to ASCII/Unicode characters.
 * Implements US-101 layout; other layouts return the same mapping
 * (sufficient for most recompiled games).
 */

#include "cellKey2char.h"
#include <stdio.h>
#include <string.h>
#include "../../runtime/ppu/ppu_memory.h"   /* vm_write*: guest EA -> host, byte-swapped */

/* ---------------------------------------------------------------------------
 * HID usage codes (subset used for key-to-char mapping)
 * -----------------------------------------------------------------------*/
#define HID_KEY_A          0x04
#define HID_KEY_Z          0x1D
#define HID_KEY_1          0x1E
#define HID_KEY_0          0x27
#define HID_KEY_ENTER      0x28
#define HID_KEY_ESCAPE     0x29
#define HID_KEY_BACKSPACE  0x2A
#define HID_KEY_TAB        0x2B
#define HID_KEY_SPACE      0x2C
#define HID_KEY_MINUS      0x2D
#define HID_KEY_EQUAL      0x2E
#define HID_KEY_LBRACKET   0x2F
#define HID_KEY_RBRACKET   0x30
#define HID_KEY_BACKSLASH  0x31
#define HID_KEY_SEMICOLON  0x33
#define HID_KEY_QUOTE      0x34
#define HID_KEY_GRAVE      0x35
#define HID_KEY_COMMA      0x36
#define HID_KEY_PERIOD     0x37
#define HID_KEY_SLASH      0x38

/* Modifier key bits */
#define MKEY_L_CTRL        0x01
#define MKEY_L_SHIFT       0x02
#define MKEY_R_CTRL        0x10
#define MKEY_R_SHIFT       0x20
#define MKEY_SHIFT         (MKEY_L_SHIFT | MKEY_R_SHIFT)

/* LED bits */
#define LED_CAPS_LOCK      0x02

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/
#define MAX_K2C_HANDLES 4

typedef struct {
    int  in_use;
    s32  mode; /* 0 = normal, 1 = dead-key compose */
} K2CContext;

/* One extra permanently-zero slot lets the query paths clamp an invalid handle
 * with a cmov instead of taking a bounds branch before indexing. */
static K2CContext s_contexts[MAX_K2C_HANDLES + 1];

/* US-101 layout tables, indexed by [HID usage - HID_KEY_A][mode].
 * mode = shift | (caps << 1), so the hot path is one lea and one load
 * with no bit-twiddling to apply Caps Lock. */
#define K2C_ALPHA_ROW(lo, up) { (u16)(lo), (u16)(up), (u16)(up), (u16)(lo) }
#define K2C_KEY_ROW(norm, shift) { (u16)(norm), (u16)(shift), \
                                   (u16)(norm), (u16)(shift) }

static const u16 s_k2c_map[HID_KEY_SLASH - HID_KEY_A + 1][4] = {
    /* 0x04 - 0x1D: a-z / A-Z */
    K2C_ALPHA_ROW('a', 'A'), K2C_ALPHA_ROW('b', 'B'),
    K2C_ALPHA_ROW('c', 'C'), K2C_ALPHA_ROW('d', 'D'),
    K2C_ALPHA_ROW('e', 'E'), K2C_ALPHA_ROW('f', 'F'),
    K2C_ALPHA_ROW('g', 'G'), K2C_ALPHA_ROW('h', 'H'),
    K2C_ALPHA_ROW('i', 'I'), K2C_ALPHA_ROW('j', 'J'),
    K2C_ALPHA_ROW('k', 'K'), K2C_ALPHA_ROW('l', 'L'),
    K2C_ALPHA_ROW('m', 'M'), K2C_ALPHA_ROW('n', 'N'),
    K2C_ALPHA_ROW('o', 'O'), K2C_ALPHA_ROW('p', 'P'),
    K2C_ALPHA_ROW('q', 'Q'), K2C_ALPHA_ROW('r', 'R'),
    K2C_ALPHA_ROW('s', 'S'), K2C_ALPHA_ROW('t', 'T'),
    K2C_ALPHA_ROW('u', 'U'), K2C_ALPHA_ROW('v', 'V'),
    K2C_ALPHA_ROW('w', 'W'), K2C_ALPHA_ROW('x', 'X'),
    K2C_ALPHA_ROW('y', 'Y'), K2C_ALPHA_ROW('z', 'Z'),
    /* 0x1E - 0x27: 1-9, 0 / ! @ # $ % ^ & * ( ) */
    K2C_KEY_ROW('1', '!'), K2C_KEY_ROW('2', '@'),
    K2C_KEY_ROW('3', '#'), K2C_KEY_ROW('4', '$'),
    K2C_KEY_ROW('5', '%'), K2C_KEY_ROW('6', '^'),
    K2C_KEY_ROW('7', '&'), K2C_KEY_ROW('8', '*'),
    K2C_KEY_ROW('9', '('), K2C_KEY_ROW('0', ')'),
    /* 0x28 - 0x2C: Enter, Escape, Backspace, Tab, Space */
    K2C_KEY_ROW('\n', '\n'), K2C_KEY_ROW(0x1B, 0x1B),
    K2C_KEY_ROW(0x08, 0x08), K2C_KEY_ROW('\t', '\t'),
    K2C_KEY_ROW(' ', ' '),
    /* 0x2D - 0x38: - = [ ] \ # ; ' ` , . / / _ + { } | ~ : " ~ < > ? */
    K2C_KEY_ROW('-', '_'), K2C_KEY_ROW('=', '+'),
    K2C_KEY_ROW('[', '{'), K2C_KEY_ROW(']', '}'),
    K2C_KEY_ROW('\\', '|'), K2C_KEY_ROW('#', '~'),
    K2C_KEY_ROW(';', ':'), K2C_KEY_ROW('\'', '"'),
    K2C_KEY_ROW('`', '~'), K2C_KEY_ROW(',', '<'),
    K2C_KEY_ROW('.', '>'), K2C_KEY_ROW('/', '?')
};

static PPU_MEM_NOINLINE void k2c_trace_open(u32 arrangement)
{
    printf("[cellKey2char] Open(arrangement=%u)\n", arrangement);
}

static PPU_MEM_NOINLINE void k2c_trace_close(CellKey2CharHandle handle)
{
    printf("[cellKey2char] Close(handle=%u)\n", handle);
}

static PPU_MEM_NOINLINE s32 k2c_arg_error(int handle_ok)
{
    return (s32)(handle_ok ? CELL_K2C_ERROR_INVALID_PARAMETER
                           : CELL_K2C_ERROR_INVALID_HANDLE);
}

/* Guest 32-bit store with a tail-called slow path, so successful key and
 * mode queries keep no stack frame around the rare watch/reservation arm. */
static PPU_MEM_NOINLINE s32 k2c_store32_ok(u32 ea, u32 val)
{
    vm_write32_slow_(ea, val);
    return CELL_OK;
}

static inline s32 k2c_store32(u32 ea, u32 val)
{
    if (PPU_MEM_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                         ppu_mem_coh_maybe_(ea)))
        return k2c_store32_ok(ea, val);
    const u32 raw = ps3_bswap32(val);
    memcpy(vm_ptr8(ea), &raw, sizeof(raw));
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

s32 cellKey2CharOpen(u32 arrangement, CellKey2CharHandle* handle)
{
    k2c_trace_open(arrangement);

    if (PPU_MEM_UNLIKELY(!handle))
        return (s32)CELL_K2C_ERROR_INVALID_PARAMETER;

    for (int i = 0; i < MAX_K2C_HANDLES; i++) {
        K2CContext* c = &s_contexts[i];
        if (!c->in_use) {
            c->in_use = 1;
            c->mode = 0;
            vm_write32((u32)(uintptr_t)handle, (u32)i);
            return CELL_OK;
        }
    }

    return (s32)CELL_K2C_ERROR_FATAL;
}

s32 cellKey2CharClose(CellKey2CharHandle handle)
{
    k2c_trace_close(handle);

    if (PPU_MEM_UNLIKELY(handle >= MAX_K2C_HANDLES || !s_contexts[handle].in_use))
        return (s32)CELL_K2C_ERROR_INVALID_HANDLE;

    s_contexts[handle].in_use = 0;
    return CELL_OK;
}

s32 cellKey2CharKeyCodeToChar(CellKey2CharHandle handle,
                               u32 mkey, u32 led, u16 rawcode,
                               u16* charCode, u32* charNum)
{
    const u32 slot = handle < MAX_K2C_HANDLES ? handle : MAX_K2C_HANDLES;
    const int handle_ok = s_contexts[slot].in_use;
    if (PPU_MEM_UNLIKELY(!handle_ok || !charCode || !charNum))
        return k2c_arg_error(handle_ok);

    const u32 idx = (u32)rawcode - HID_KEY_A;
    u32 count = 1u;
    if (PPU_MEM_UNLIKELY(idx > (HID_KEY_SLASH - HID_KEY_A))) {
        count = 0u;
    } else {
        const u32 mode = ((mkey & MKEY_SHIFT) != 0) | (led & LED_CAPS_LOCK);
        /* Every in-range scancode maps to a non-zero character. */
        charCode[0] = s_k2c_map[idx][mode];
    }
    return k2c_store32((u32)(uintptr_t)charNum, count);
}

s32 cellKey2CharSetMode(CellKey2CharHandle handle, s32 mode)
{
    if (PPU_MEM_UNLIKELY(handle >= MAX_K2C_HANDLES || !s_contexts[handle].in_use))
        return (s32)CELL_K2C_ERROR_INVALID_HANDLE;

    s_contexts[handle].mode = mode;
    return CELL_OK;
}

s32 cellKey2CharGetMode(CellKey2CharHandle handle, s32* mode)
{
    const u32 slot = handle < MAX_K2C_HANDLES ? handle : MAX_K2C_HANDLES;
    const K2CContext* const c = &s_contexts[slot];
    const int handle_ok = c->in_use;
    if (PPU_MEM_UNLIKELY(!handle_ok || !mode))
        return k2c_arg_error(handle_ok);

    return k2c_store32((u32)(uintptr_t)mode, (u32)c->mode);
}
