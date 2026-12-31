/*
 * ps3recomp - cellOskDialog HLE implementation
 *
 * Provides an on-screen keyboard stub.  When a game requests text input,
 * the prompt is logged and an empty string (or configurable default) is
 * returned immediately.  In a full implementation this would show an
 * actual input dialog.
 */

#include "cellOskDialog.h"
#include <stdio.h>
#include <string.h>
#include "../../runtime/ppu/ppu_memory.h"   /* vm_write*: guest EA -> host, byte-swapped */
#include "../guest_struct.h"   /* GUEST_EA, vm_read/vm_write: guest EA -> host */

#if defined(__GNUC__) || defined(__clang__)
#define OSK_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define OSK_NOINLINE __declspec(noinline)
#else
#define OSK_NOINLINE
#endif

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

static int  s_osk_initialized = 0;
static int  s_osk_loaded = 0;
static char s_default_response[CELL_OSK_MAX_TEXT_LENGTH + 1] = "";

/* Stored input result (UTF-16) */
static CellOskDialogChar s_result_text[CELL_OSK_MAX_TEXT_LENGTH + 1];
static u32               s_result_length = 0;

/* Convert narrow string to UTF-16LE (simple ASCII subset) */
static u32 osk_ascii_to_utf16(const char* src, CellOskDialogChar* dst,
                               u32 maxChars)
{
    u32 i;
    for (i = 0; i < maxChars && src[i] != '\0'; i++)
        dst[i] = (CellOskDialogChar)src[i];
    dst[i] = 0;
    return i;
}

/* Convert UTF-16LE to narrow string for logging (ASCII subset) */
static void osk_utf16_to_ascii(const CellOskDialogChar* src, char* dst,
                                u32 maxChars)
{
    u32 i;
    for (i = 0; i < maxChars && src[i] != 0; i++)
        dst[i] = (src[i] < 128) ? (char)src[i] : '?';
    dst[i] = '\0';
}

/* ---------------------------------------------------------------------------
 * Configuration
 * -----------------------------------------------------------------------*/

/* ---------------------------------------------------------------------------
 * Guest struct access
 *
 * CellOskDialogInputFieldInfo is { CellOskDialogChar* message;
 * CellOskDialogChar* init_text; u32 limit_length; } and
 * CellOskDialogCallbackReturnParam is { s32 result; u32 numCharsResultString;
 * CellOskDialogChar* pResultString; }. Both lead with (or contain) pointers,
 * which the guest stores in four bytes and we in eight, so a cast misplaces
 * every field after the first. The strings are UTF-16 and big-endian, so the
 * code units come across one at a time too.
 * -----------------------------------------------------------------------*/
enum {
    OSKIF_O_MESSAGE = 0, OSKIF_O_INIT_TEXT = 4, OSKIF_O_LIMIT_LENGTH = 8,
    OSKRET_O_RESULT = 0, OSKRET_O_NUMCHARS = 4, OSKRET_O_PRESULTSTRING = 8
};

/* Copy a NUL-terminated big-endian UTF-16 string out of guest memory. */
static u32 osk_guest_utf16(u32 ea, CellOskDialogChar* dst, u32 max)
{
    if (!ea)
        return 0;
    const u8* src = vm_ptr8(ea);
    u32 n = 0;
    /* Four code units per 64-bit load/swap, then a 32-bit and scalar tail. */
    while (n + 3u < max) {
        uint64_t raw;
        memcpy(&raw, src + (size_t)n * 2u, sizeof(raw));
        const uint64_t be = ps3_bswap64(raw);
        const u16 c0 = (u16)(be >> 48);
        if (!c0)
            goto done;
        dst[n++] = c0;
        const u16 c1 = (u16)(be >> 32);
        if (!c1)
            goto done;
        dst[n++] = c1;
        const u16 c2 = (u16)(be >> 16);
        if (!c2)
            goto done;
        dst[n++] = c2;
        const u16 c3 = (u16)be;
        if (!c3)
            goto done;
        dst[n++] = c3;
    }
    while (n + 1u < max) {
        uint32_t raw;
        memcpy(&raw, src + (size_t)n * 2u, sizeof(raw));
        const uint32_t be = ps3_bswap32(raw);
        const u16 c0 = (u16)(be >> 16);
        if (!c0)
            goto done;
        dst[n++] = c0;
        const u16 c1 = (u16)be;
        if (!c1)
            goto done;
        dst[n++] = c1;
    }
    if (n < max) {
        u16 raw;
        memcpy(&raw, src + (size_t)n * 2u, sizeof(raw));
        const u16 c = ps3_bswap16(raw);
        if (c)
            dst[n++] = c;
    }
done:
    dst[n] = 0;
    return n;
}

/* Cold trace helpers keep formatting and stack buffers out of hot frames. */
static PPU_MEM_NOINLINE void osk_trace_init(void)
{
    puts("[cellOskDialog] Init()");
}

static PPU_MEM_NOINLINE void osk_trace_end(void)
{
    puts("[cellOskDialog] End()");
}

static PPU_MEM_NOINLINE void osk_trace_unload(void)
{
    puts("[cellOskDialog] UnloadAsync()");
}

static PPU_MEM_NOINLINE void osk_trace_abort(void)
{
    puts("[cellOskDialog] Abort()");
}

static PPU_MEM_NOINLINE void osk_trace_key_layout(u32 layout)
{
    printf("[cellOskDialog] SetInitialKeyLayout(%u)\n", layout);
}

static PPU_MEM_NOINLINE void osk_trace_layout_mode(u32 mode)
{
    printf("[cellOskDialog] SetLayoutMode(%u)\n", mode);
}

static PPU_MEM_NOINLINE void osk_trace_prompt(u32 message_ea)
{
    if (!message_ea) {
        printf("[cellOskDialog] LoadAsync - (no prompt)\n");
        return;
    }
    static CellOskDialogChar host_msg[CELL_OSK_MAX_TEXT_LENGTH + 1];
    static char prompt[256];
    osk_guest_utf16(message_ea, host_msg, CELL_OSK_MAX_TEXT_LENGTH);
    osk_utf16_to_ascii(host_msg, prompt, sizeof(prompt) - 1);
    printf("[cellOskDialog] LoadAsync - Prompt: \"%s\"\n", prompt);
}

static PPU_MEM_NOINLINE void osk_trace_initial_text(const CellOskDialogChar* host_init)
{
    static char init[256];
    osk_utf16_to_ascii(host_init, init, sizeof(init) - 1);
    printf("[cellOskDialog] Initial text: \"%s\"\n", init);
}

static PPU_MEM_NOINLINE void osk_trace_default_response(const char* response)
{
    printf("[cellOskDialog] Returning default response: \"%s\"\n", response);
}

/* Swap bytes within each 16-bit lane, four units per 64-bit store.  Keep one
 * out-of-line copy so the reserved, weak and guarded store arms share it and
 * can tail-jump here; compilers may still vectorize the loop. */
static OSK_NOINLINE void osk_put_guest_utf16(
    u8* dst, const CellOskDialogChar* src, u32 count)
{
    u32 i = 0;
    for (; i + 4u <= count; i += 4u) {
        uint64_t raw;
        memcpy(&raw, src + i, sizeof(raw));
        raw = ((raw & 0x00FF00FF00FF00FFull) << 8) |
              ((raw & 0xFF00FF00FF00FF00ull) >> 8);
        memcpy(dst + (size_t)i * 2u, &raw, sizeof(raw));
    }
    for (; i < count; i++) {
        const u16 be = ps3_bswap16(src[i]);
        memcpy(dst + (size_t)i * 2u, &be, sizeof(be));
    }
}

static PPU_MEM_NOINLINE void osk_store_guest_utf16_watch(
    u32 ea, const CellOskDialogChar* src, u32 count)
{
    for (u32 i = 0; i < count; i++)
        PS3_WW_CHECK(ea + i * 2u, src[i], 2);
}

static PPU_MEM_NOINLINE void osk_store_guest_utf16_reserved(
    u32 ea, const CellOskDialogChar* src, u32 count, uint32_t first_hit)
{
    spu_lockline_lock();
    osk_put_guest_utf16(vm_ptr8(ea), src, count);
    vm_block_notify_from(first_hit, ea,
                         (size_t)count * sizeof(CellOskDialogChar));
    spu_lockline_unlock();
}

#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(SPU_COHERENCY_H)
static OSK_NOINLINE void osk_store_guest_utf16_weak(
    u32 ea, const CellOskDialogChar* src, u32 count)
{
    u32 first_hit = 0;
    if (PPU_MEM_UNLIKELY(vm_block_first_reserved(
            ea, (size_t)count * sizeof(CellOskDialogChar), &first_hit))) {
        osk_store_guest_utf16_reserved(ea, src, count, first_hit);
        return;
    }
    osk_put_guest_utf16(vm_ptr8(ea), src, count);
}
#endif

/* Bulk store once WWATCH overlap has already been ruled out.  The ELF armed
 * gate and bitmap scan are inline; cold weak/reserved arms tail-call helpers
 * so the common no-watch, no-reservation path keeps no stack frame.  Keep a
 * single guest-store site so the compiler does not duplicate the swap loop
 * for the idle and armed-scan branches. */
static OSK_NOINLINE void osk_store_guest_utf16_guarded(
    u32 ea, const CellOskDialogChar* src, u32 count)
{
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
    const int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (PPU_MEM_UNLIKELY(armed <= 0)) {
#if !defined(SPU_COHERENCY_H)
        if (PPU_MEM_UNLIKELY(armed < 0)) {
            osk_store_guest_utf16_weak(ea, src, count);
            return;
        }
#endif
    } else {
        const size_t nbytes = (size_t)count * sizeof(CellOskDialogChar);
        const uint32_t first = ea & ~127u;
        const uint32_t last = (uint32_t)(ea + (nbytes - 1u)) & ~127u;
        for (uint32_t line = first; ; line += 128u) {
            if (PPU_MEM_UNLIKELY(ppu_mem_coh_bit_(line))) {
                osk_store_guest_utf16_reserved(ea, src, count, line);
                return;
            }
            if (line == last)
                break;
        }
    }
#else
    const size_t nbytes = (size_t)count * sizeof(CellOskDialogChar);
    u32 first_hit = 0;
    if (PPU_MEM_UNLIKELY(vm_block_first_reserved(ea, nbytes, &first_hit))) {
        osk_store_guest_utf16_reserved(ea, src, count, first_hit);
        return;
    }
#endif
    osk_put_guest_utf16(vm_ptr8(ea), src, count);
}

static OSK_NOINLINE void osk_store_guest_utf16_watch_guard(
    u32 ea, const CellOskDialogChar* src, u32 count)
{
    osk_store_guest_utf16_watch(ea, src, count);
    osk_store_guest_utf16_guarded(ea, src, count);
}

/* Bulk-store big-endian UTF-16 while preserving WWATCH and SPU coherency. */
static OSK_NOINLINE void osk_store_guest_utf16(u32 ea,
                                               const CellOskDialogChar* src,
                                               u32 count)
{
    if (count == 0)
        return;
    const size_t nbytes = (size_t)count * sizeof(CellOskDialogChar);
    if (PPU_MEM_UNLIKELY(g_ww_hi && ea < g_ww_hi &&
                         (u64)ea + (u64)nbytes > g_ww_lo)) {
        osk_store_guest_utf16_watch_guard(ea, src, count);
        return;
    }
    osk_store_guest_utf16_guarded(ea, src, count);
}

/* Cold arm for the callback struct writes when diagnostics, watch or
 * coherence hooks are active.  The guarded inline writers are exact no-ops
 * when no hook applies, so routing both fields straight through the shared
 * slow writer avoids re-probing the duplicate coherence bitmap here. */
static OSK_NOINLINE s32 osk_write_guest_result_slow(
    u32 res_ea, u32 result_code)
{
    vm_write32_slow_(res_ea + OSKRET_O_RESULT, result_code);
    vm_write32_slow_(res_ea + OSKRET_O_NUMCHARS, s_result_length);
    const u32 str_ea = vm_read32(res_ea + OSKRET_O_PRESULTSTRING);
    if (str_ea && s_result_length > 0) {
        osk_store_guest_utf16(str_ea, s_result_text, s_result_length + 1u);
    }
    return CELL_OK;
}

/* Probe two guest addresses with one armed-gate load.  Both stores share the
 * same coherence bitmap and the gate is stable for the whole call, so the
 * duplicate volatile reload and GOT load in two ppu_mem_coh_maybe_ calls are
 * redundant on the common GetSize/result paths. */
static PPU_FORCEINLINE int osk_coh_maybe2_(u32 a, u32 b)
{
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
    const int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (PPU_MEM_UNLIKELY(armed <= 0)) {
#if !defined(SPU_COHERENCY_H)
        if (PPU_MEM_UNLIKELY(armed < 0))
            return 1;
#endif
        return 0;
    }
    return ppu_mem_coh_bit_(a) || ppu_mem_coh_bit_(b);
#else
    return spu_coh_is_reserved(a) || spu_coh_is_reserved(b);
#endif
}

/* Push the stored UTF-16 result into the guest callback struct. */
static OSK_NOINLINE s32 osk_write_guest_result(
    CellOskDialogCallbackReturnParam* result, u32 result_code)
{
    const u32 res_ea = GUEST_EA(result);
    if (PPU_MEM_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                         osk_coh_maybe2_(res_ea,
                                         res_ea + OSKRET_O_NUMCHARS)))
        return osk_write_guest_result_slow(res_ea, result_code);

    const u32 len = s_result_length;
    const uint64_t pair = ((uint64_t)result_code << 32) | (uint64_t)len;
    const uint64_t pair_raw = ps3_bswap64(pair);
    u8* const base = vm_base;
    /* result and numCharsResultString are adjacent guest u32 fields. */
    memcpy(base + res_ea + OSKRET_O_RESULT, &pair_raw, sizeof(pair_raw));
    u32 str_raw;
    memcpy(&str_raw, base + res_ea + OSKRET_O_PRESULTSTRING, sizeof(str_raw));
    const u32 str_ea = ps3_bswap32(str_raw);
    if (str_ea && len > 0) {
        /* Include the NUL terminator, as the old per-unit loop did. */
        osk_store_guest_utf16(str_ea, s_result_text, len + 1u);
    }
    return CELL_OK;
}

/* Guest 32-bit stores with a shared slow writer keep GetSize frameless. */
static OSK_NOINLINE s32 osk_store_size_slow(u32 width_ea, u32 height_ea)
{
    vm_write32_slow_(width_ea, 640u);
    vm_write32_slow_(height_ea, 240u);
    return CELL_OK;
}

void cellOskDialogSetDefaultResponse(const char* text)
{
    if (!text)
        return;
    const char* src = GUEST_PTR(text, const char*);
    strncpy(s_default_response, src, CELL_OSK_MAX_TEXT_LENGTH);
    s_default_response[CELL_OSK_MAX_TEXT_LENGTH] = '\0';
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

s32 cellOskDialogInit(u32 container)
{
    (void)container;
    osk_trace_init();

    if (PPU_MEM_UNLIKELY(s_osk_initialized))
        return CELL_OSK_ERROR_ALREADY_INITIALIZED;

    s_osk_initialized = 1;
    s_osk_loaded = 0;
    return CELL_OK;
}

s32 cellOskDialogEnd(void)
{
    osk_trace_end();

    if (PPU_MEM_UNLIKELY(!s_osk_initialized))
        return CELL_OSK_ERROR_NOT_INITIALIZED;

    s_osk_initialized = 0;
    s_osk_loaded = 0;
    return CELL_OK;
}

static PPU_MEM_NOINLINE s32 osk_load_error(int initialized)
{
    return initialized ? CELL_OSK_ERROR_DIALOG_ALREADY_LOADED
                       : CELL_OSK_ERROR_NOT_INITIALIZED;
}

s32 cellOskDialogLoadAsync(u32 container,
                           const CellOskDialogParam* dialogParam,
                           const CellOskDialogInputFieldInfo* inputFieldInfo)
{
    (void)container; (void)dialogParam;

    const int initialized = s_osk_initialized;
    if (PPU_MEM_UNLIKELY(!initialized || s_osk_loaded))
        return osk_load_error(initialized);

    s_osk_loaded = 1;

    const u32 info_ea = GUEST_EA(inputFieldInfo);
    /* message and init_text are adjacent 4-byte EAs at offsets 0 and 4. */
    const uint64_t msg_init = info_ea ? vm_read64(info_ea) : 0;
    const u32 message_ea = (u32)(msg_init >> 32);
    const u32 init_ea    = (u32)msg_init;

    static CellOskDialogChar host_init[CELL_OSK_MAX_TEXT_LENGTH + 1];
    u32 init_len = osk_guest_utf16(init_ea, host_init, CELL_OSK_MAX_TEXT_LENGTH);

    /* Log the prompt if available */
    osk_trace_prompt(message_ea);

    if (init_ea)
        osk_trace_initial_text(host_init);

    /* Prepare the result: use default response or empty string.  Both
     * branches write s_result_text[s_result_length] = 0 themselves. */
    if (s_default_response[0] != '\0') {
        s_result_length = osk_ascii_to_utf16(s_default_response, s_result_text,
                                              CELL_OSK_MAX_TEXT_LENGTH);
        osk_trace_default_response(s_default_response);
    } else if (init_ea) {
        /* Copy initial text as the response */
        memcpy(s_result_text, host_init,
               (init_len + 1) * sizeof(CellOskDialogChar));
        s_result_length = init_len;
    } else {
        s_result_length = 0;
    }

    return CELL_OK;
}

s32 cellOskDialogUnloadAsync(CellOskDialogCallbackReturnParam* result)
{
    if (PPU_MEM_UNLIKELY(!s_osk_initialized || !s_osk_loaded)) {
        return !s_osk_initialized ? CELL_OSK_ERROR_NOT_INITIALIZED
                                  : CELL_OSK_ERROR_DIALOG_NOT_LOADED;
    }

    osk_trace_unload();

    if (result)
        (void)osk_write_guest_result(
            result, CELL_OSK_DIALOG_INPUT_FIELD_RESULT_OK);

    s_osk_loaded = 0;
    return CELL_OK;
}

s32 cellOskDialogGetSize(u32* width, u32* height)
{
    if (PPU_MEM_UNLIKELY(!width || !height))
        return CELL_OSK_ERROR_INVALID_PARAMETER;

    /* Standard PS3 OSK dimensions */
    const u32 width_ea = (u32)(uintptr_t)width;
    const u32 height_ea = (u32)(uintptr_t)height;
    if (PPU_MEM_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                         osk_coh_maybe2_(width_ea, height_ea)))
        return osk_store_size_slow(width_ea, height_ea);
    const u32 w_raw = ps3_bswap32(640u);
    const u32 h_raw = ps3_bswap32(240u);
    u8* const base = vm_base;
    memcpy(base + width_ea, &w_raw, sizeof(w_raw));
    memcpy(base + height_ea, &h_raw, sizeof(h_raw));
    return CELL_OK;
}

s32 cellOskDialogAbort(void)
{
    osk_trace_abort();

    if (PPU_MEM_UNLIKELY(!s_osk_loaded))
        return CELL_OSK_ERROR_DIALOG_NOT_LOADED;

    s_osk_loaded = 0;
    return CELL_OK;
}

s32 cellOskDialogSetInitialInputDevice(u32 device)
{
    (void)device;
    return CELL_OK;
}

s32 cellOskDialogSetInitialKeyLayout(u32 layout)
{
    (void)layout;
    osk_trace_key_layout(layout);
    return CELL_OK;
}

s32 cellOskDialogSetLayoutMode(u32 mode)
{
    (void)mode;
    osk_trace_layout_mode(mode);
    return CELL_OK;
}

s32 cellOskDialogSetSeparateWindowOption(u32 option)
{
    (void)option;
    return CELL_OK;
}

s32 cellOskDialogGetInputText(CellOskDialogCallbackReturnParam* result)
{
    if (PPU_MEM_UNLIKELY(!s_osk_initialized || !result)) {
        return !s_osk_initialized ? CELL_OSK_ERROR_NOT_INITIALIZED
                                  : CELL_OSK_ERROR_INVALID_PARAMETER;
    }

    const u32 code = (s_result_length > 0)
                   ? CELL_OSK_DIALOG_INPUT_FIELD_RESULT_OK
                   : CELL_OSK_DIALOG_INPUT_FIELD_RESULT_NO_INPUT_TEXT;
    return osk_write_guest_result(result, code);
}
