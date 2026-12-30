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

/* US-101 layout tables */
static const char s_unshifted_symbols[] = {
    /* 0x2D - 0x38: - = [ ] \ # ; ' ` , . / */
    '-', '=', '[', ']', '\\', '#', ';', '\'', '`', ',', '.', '/'
};

static const char s_shifted_symbols[] = {
    '_', '+', '{', '}', '|', '~', ':', '"', '~', '<', '>', '?'
};

static const char s_shifted_numbers[] = {
    '!', '@', '#', '$', '%', '^', '&', '*', '(', ')'
};

static const char s_unshifted_numbers[] = {
    '1', '2', '3', '4', '5', '6', '7', '8', '9', '0'
};

/* HID 0x28 - 0x2C: Enter, Escape, Backspace, Tab, Space */
static const u16 s_special_chars[] = {
    '\n', 0x1B, 0x08, '\t', ' '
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
    if (PPU_MEM_UNLIKELY(handle >= MAX_K2C_HANDLES || !s_contexts[handle].in_use))
        return (s32)CELL_K2C_ERROR_INVALID_HANDLE;

    if (PPU_MEM_UNLIKELY(!charCode || !charNum))
        return (s32)CELL_K2C_ERROR_INVALID_PARAMETER;

    const int shift = (mkey & MKEY_SHIFT) != 0;
    const int caps  = (led & LED_CAPS_LOCK) != 0;
    const u32 code = rawcode;
    u32 out = 0;
    u32 count = 0;

    if (code >= HID_KEY_A && code <= HID_KEY_Z) {
        /* Letters A-Z (HID 0x04 - 0x1D) */
        char base = (char)('a' + (code - HID_KEY_A));
        if (shift ^ caps) /* XOR: shift or caps but not both */
            base = (char)(base - 32); /* to uppercase */
        out = (u16)base;
        count = 1;
    } else if (code >= HID_KEY_1 && code <= HID_KEY_0) {
        /* Numbers 1-9, 0 (HID 0x1E - 0x27) */
        const u32 idx = code - HID_KEY_1;
        out = (u16)(shift ? s_shifted_numbers[idx] : s_unshifted_numbers[idx]);
        count = 1;
    } else if (code >= HID_KEY_ENTER && code <= HID_KEY_SPACE) {
        out = s_special_chars[code - HID_KEY_ENTER];
        count = 1;
    } else if (code >= HID_KEY_MINUS && code <= HID_KEY_SLASH) {
        /* Symbol keys (0x2D - 0x38) */
        const u32 idx = code - HID_KEY_MINUS;
        if (idx < sizeof(s_unshifted_symbols)) {
            out = shift ? (u16)s_shifted_symbols[idx]
                        : (u16)s_unshifted_symbols[idx];
            count = 1;
        }
    }

    if (count)
        charCode[0] = (u16)out;
    vm_write32((u32)(uintptr_t)charNum, count);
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
