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
    u32  arrangement;
    s32  mode; /* 0 = normal, 1 = dead-key compose */
} K2CContext;

static K2CContext s_contexts[MAX_K2C_HANDLES];

/* US-101 layout tables, indexed by HID usage - HID_KEY_A (0x04..0x38).
 * Bit 15 marks A-Z so Caps Lock can toggle bit 5 without a range branch. */
#define K2C_ALPHA 0x8000u
#define K2C_LETTER(c) ((u16)(K2C_ALPHA | (u8)(c)))

static const u16 s_k2c_map[2][HID_KEY_SLASH - HID_KEY_A + 1] = {
    {
        /* 0x04 - 0x1D: a-z */
        K2C_LETTER('a'), K2C_LETTER('b'), K2C_LETTER('c'), K2C_LETTER('d'),
        K2C_LETTER('e'), K2C_LETTER('f'), K2C_LETTER('g'), K2C_LETTER('h'),
        K2C_LETTER('i'), K2C_LETTER('j'), K2C_LETTER('k'), K2C_LETTER('l'),
        K2C_LETTER('m'), K2C_LETTER('n'), K2C_LETTER('o'), K2C_LETTER('p'),
        K2C_LETTER('q'), K2C_LETTER('r'), K2C_LETTER('s'), K2C_LETTER('t'),
        K2C_LETTER('u'), K2C_LETTER('v'), K2C_LETTER('w'), K2C_LETTER('x'),
        K2C_LETTER('y'), K2C_LETTER('z'),
        /* 0x1E - 0x27: 1-9, 0 */
        '1', '2', '3', '4', '5', '6', '7', '8', '9', '0',
        /* 0x28 - 0x2C: Enter, Escape, Backspace, Tab, Space */
        '\n', 0x1B, 0x08, '\t', ' ',
        /* 0x2D - 0x38: - = [ ] \ # ; ' ` , . / */
        '-', '=', '[', ']', '\\', '#', ';', '\'', '`', ',', '.', '/'
    },
    {
        /* 0x04 - 0x1D: A-Z */
        K2C_LETTER('A'), K2C_LETTER('B'), K2C_LETTER('C'), K2C_LETTER('D'),
        K2C_LETTER('E'), K2C_LETTER('F'), K2C_LETTER('G'), K2C_LETTER('H'),
        K2C_LETTER('I'), K2C_LETTER('J'), K2C_LETTER('K'), K2C_LETTER('L'),
        K2C_LETTER('M'), K2C_LETTER('N'), K2C_LETTER('O'), K2C_LETTER('P'),
        K2C_LETTER('Q'), K2C_LETTER('R'), K2C_LETTER('S'), K2C_LETTER('T'),
        K2C_LETTER('U'), K2C_LETTER('V'), K2C_LETTER('W'), K2C_LETTER('X'),
        K2C_LETTER('Y'), K2C_LETTER('Z'),
        /* 0x1E - 0x27: ! @ # $ % ^ & * ( ) */
        '!', '@', '#', '$', '%', '^', '&', '*', '(', ')',
        /* 0x28 - 0x2C: Enter, Escape, Backspace, Tab, Space */
        '\n', 0x1B, 0x08, '\t', ' ',
        /* 0x2D - 0x38: _ + { } | ~ : " ~ < > ? */
        '_', '+', '{', '}', '|', '~', ':', '"', '~', '<', '>', '?'
    }
};

static PPU_MEM_NOINLINE void k2c_trace_open(u32 arrangement)
{
    printf("[cellKey2char] Open(arrangement=%u)\n", arrangement);
}

static PPU_MEM_NOINLINE void k2c_trace_close(CellKey2CharHandle handle)
{
    printf("[cellKey2char] Close(handle=%u)\n", handle);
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
            c->arrangement = arrangement;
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
    if (PPU_MEM_UNLIKELY(handle >= MAX_K2C_HANDLES ||
                         !s_contexts[handle].in_use ||
                         !charCode || !charNum))
        return (s32)((handle >= MAX_K2C_HANDLES || !s_contexts[handle].in_use)
                     ? CELL_K2C_ERROR_INVALID_HANDLE
                     : CELL_K2C_ERROR_INVALID_PARAMETER);

    const u32 idx = (u32)rawcode - HID_KEY_A;
    if (PPU_MEM_UNLIKELY(idx > (HID_KEY_SLASH - HID_KEY_A))) {
        vm_write32((u32)(uintptr_t)charNum, 0);
        return CELL_OK;
    }

    const u32 shift = (mkey & MKEY_SHIFT) != 0;
    const u32 caps  = (led & LED_CAPS_LOCK) != 0;
    const u32 entry = s_k2c_map[shift][idx];
    /* Caps Lock flips A-Z case (bit 5), never symbols/digits. */
    const u32 out = (entry & 0x7FFFu) ^ (((entry >> 15) & caps) << 5);

    if (out)
        charCode[0] = (u16)out;
    vm_write32((u32)(uintptr_t)charNum, out != 0);
    return CELL_OK;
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
    if (PPU_MEM_UNLIKELY(handle >= MAX_K2C_HANDLES || !s_contexts[handle].in_use))
        return (s32)CELL_K2C_ERROR_INVALID_HANDLE;

    if (PPU_MEM_UNLIKELY(!mode))
        return (s32)CELL_K2C_ERROR_INVALID_PARAMETER;

    vm_write32((u32)(uintptr_t)mode, (u32)s_contexts[handle].mode);
    return CELL_OK;
}
