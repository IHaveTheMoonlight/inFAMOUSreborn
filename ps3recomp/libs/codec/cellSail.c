/*
 * ps3recomp - cellSail HLE implementation
 *
 * Stub. Player lifecycle and state management work.
 * No actual media playback occurs — games typically show
 * a black screen for cutscenes, which is acceptable for
 * initial recompilation testing.
 */

#include "ps3emu/guest_call.h"
#include "cellSail.h"
#include "../../runtime/ppu/ppu_memory.h"   /* vm_read32 / vm_write32 */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>   /* getenv -- Clang errors on the implicit declaration MSVC allows */
#include "../guest_struct.h"   /* GUEST_EA, guest_struct_load/store */

/* Hot helper outliner: keeps the three-notify playback sequence out of every
 * player entry frame (Clang otherwise inlines it and spills four registers). */
#if defined(__clang__) || defined(__GNUC__)
  #define SAIL_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
  #define SAIL_NOINLINE __declspec(noinline)
#else
  #define SAIL_NOINLINE
#endif

/* Internal state */

static int s_initialized = 0;

typedef struct {
    int in_use;
    s32 state;
    CellSailPlayerCallback callback;
    void* callbackArg;
} SailPlayer;

typedef struct {
    SailPlayer slots[CELL_SAIL_PLAYER_MAX];
    u32 used_mask;
} SailPlayerTable;
static SailPlayerTable s_players;

/* Players registered by cellSailPlayerInitialize2, keyed by the guest struct EA
 * the title passed as `pSelf`. Declared here because the adapter setters below
 * need it -- they take that same pointer, not an index into s_players[]. */
/* in_use is mirrored by s_sail_in_use_mask and the allocator EA is only
 * logged at init, so the live record is exactly four 32-bit fields. */
typedef struct {
    u32 self_ea, callback_ea, arg_ea;
    int state;
} SailAdapterPlayer;
static SailAdapterPlayer s_sail_players[CELL_SAIL_PLAYER_MAX];
static u32 s_sail_in_use_mask = 0;
static SailAdapterPlayer* s_sail_player_hint;

static inline int sail_ctz32(u32 v)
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

/* PS3_NO_SAIL is a startup switch: probe it once and keep the result. */
static int s_sail_no_sail = -1;
static inline int sail_no_sail(void)
{
    int v = s_sail_no_sail;
    if (PPU_MEM_UNLIKELY(v < 0)) {
        v = getenv("PS3_NO_SAIL") ? 1 : 0;
        s_sail_no_sail = v;
    }
    return v != 0;
}

/* Copy a NUL-terminated guest string using libc vectorized memchr + memcpy. */
static size_t sail_read_guest_str(u32 ea, char* dst, size_t cap)
{
    if (!cap) return 0;
    if (!ea) { dst[0] = '\0'; return 0; }
    const char* src = (const char*)(vm_base + ea);
    const void* nul = memchr(src, '\0', cap - 1);
    size_t n = nul ? (size_t)((const char*)nul - src) : (cap - 1);
    memcpy(dst, src, n);
    dst[n] = '\0';
    return n;
}

/* Write exactly maxLen bytes (source up to its NUL, then zero padding).
 * Slow path keeps byte-granular watch/coherence/reservation side effects. */
static PPU_MEM_NOINLINE void sail_write_guest_str_slow(u32 ea, const char* src,
                                                       u32 maxLen)
{
    u32 i = 0;
    while (i + 1u < maxLen && src[i]) {
        vm_write8(ea + i, (u8)src[i]);
        i++;
    }
    while (i < maxLen) {
        vm_write8(ea + i, 0u);
        i++;
    }
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        for (u32 o = 0; o < maxLen; o += 4u)
            ppu_resv_break_store(ea + o);
    }
}

static inline void sail_write_guest_str(u32 ea, const char* src, u32 maxLen)
{
    if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u ||
                         vm_block_first_reserved(ea, maxLen, NULL))) {
        sail_write_guest_str_slow(ea, src, maxLen);
        return;
    }
    char* dst = (char*)vm_ptr8(ea);
    strncpy(dst, src, maxLen - 1u);
    dst[maxLen - 1u] = '\0';
}

/* Cold diagnostic/trace helpers (kept out of the hot entry points). */
static PPU_MEM_NOINLINE void sail_log_init(void)
{
    printf("[cellSail] Init()\n");
}

static PPU_MEM_NOINLINE void sail_log_term(void)
{
    printf("[cellSail] Term()\n");
}

static PPU_MEM_NOINLINE void sail_log_player_create(void)
{
    printf("[cellSail] PlayerCreate()\n");
}

static PPU_MEM_NOINLINE void sail_log_player_destroy(CellSailPlayerHandle handle)
{
    printf("[cellSail] PlayerDestroy(%u)\n", handle);
}

static PPU_MEM_NOINLINE void sail_log_player_boot(CellSailPlayerHandle handle)
{
    printf("[cellSail] PlayerBoot(%u)\n", handle);
}

/* Bounded view of a guest string for printf precision: no 512-byte stack
 * copy and no stack canary in the cold logging helpers. */
static inline const char* sail_guest_str_view(u32 ea, int* len)
{
    if (!ea) { *len = 0; return ""; }
    const char* src = (const char*)(vm_base + ea);
    const void* nul = memchr(src, '\0', 511u);
    *len = nul ? (int)((const char*)nul - src) : 511;
    return src;
}

static PPU_MEM_NOINLINE void sail_log_open_stream(CellSailPlayerHandle handle, u32 path_ea,
                                                  int has_path)
{
    const char* path = "null";
    int len = 4;
    if (has_path) path = sail_guest_str_view(path_ea, &len);
    printf("[cellSail] PlayerOpenStream(%u, \"%.*s\") - stub\n", handle, len, path);
}

static PPU_MEM_NOINLINE void sail_log_player_start(CellSailPlayerHandle handle)
{
    printf("[cellSail] PlayerStart(%u)\n", handle);
}

static PPU_MEM_NOINLINE void sail_log_player_stop(CellSailPlayerHandle handle)
{
    printf("[cellSail] PlayerStop(%u)\n", handle);
}

static PPU_MEM_NOINLINE void sail_log_repeat_mode(CellSailPlayerHandle handle, s32 repeatMode)
{
    printf("[cellSail] SetRepeatMode(%u, %d)\n", handle, repeatMode);
}

static PPU_MEM_NOINLINE void sail_log_create_descriptor(CellSailPlayerHandle handle,
                                                        s32 streamType, u32 uri_ea,
                                                        int has_uri)
{
    const char* uri = "null";
    int len = 4;
    if (has_uri) uri = sail_guest_str_view(uri_ea, &len);
    printf("[cellSail] CreateDescriptor(player=%u, type=%d, uri=\"%.*s\")\n", handle,
           streamType, len, uri);
}

static PPU_MEM_NOINLINE void sail_log_add_descriptor(CellSailPlayerHandle handle,
                                                     CellSailDescriptorHandle desc)
{
    printf("[cellSail] AddDescriptor(player=%u, desc=%u)\n", handle, desc);
}

static PPU_MEM_NOINLINE void sail_log_create_database(CellSailDescriptorHandle desc)
{
    printf("[cellSail] DescriptorCreateDatabase(desc=%u)\n", desc);
}

static PPU_MEM_NOINLINE void sail_log_player_init2(u32 self_ea, u32 alloc_ea, u32 cb_ea)
{
    printf("[cellSail] PlayerInitialize2(self=0x%08X alloc=0x%08X cb=0x%08X)\n",
           self_ea, alloc_ea, cb_ea);
}

static PPU_MEM_NOINLINE void sail_log_no_sail(void)
{
    printf("[cellSail] PS3_NO_SAIL -- reporting player creation failure\n");
}

static PPU_MEM_NOINLINE void sail_log_sound_adapter_init(u32 self_ea, u32 funcs_ea)
{
    printf("[cellSail] SoundAdapterInitialize(self=0x%08X funcs=0x%08X)\n",
           self_ea, funcs_ea);
}

static PPU_MEM_NOINLINE void sail_log_graphics_adapter_init(u32 self_ea, u32 funcs_ea)
{
    printf("[cellSail] GraphicsAdapterInitialize(self=0x%08X funcs=0x%08X)\n",
           self_ea, funcs_ea);
}

static PPU_MEM_NOINLINE void sail_log_graphics_format(u32 self_ea, u32 format)
{
    printf("[cellSail] GraphicsAdapterSetPreferredFormat(self=0x%08X fmt=0x%08X)\n",
           self_ea, format);
}

static PPU_MEM_NOINLINE void sail_log_mem_allocator_init(u32 alloc_ea, u32 funcs_ea)
{
    printf("[cellSail] MemAllocatorInitialize(allocator=0x%08X funcs=0x%08X)\n",
           alloc_ea, funcs_ea);
}

/* A CellSailPlayer is a GUEST POINTER, not a small integer handle.
 *
 * Every player entry point below used to validate its first argument as an
 * index (`handle >= CELL_SAIL_PLAYER_MAX`) into the handle-keyed s_players[]
 * table, which rejects every real call: a guest pointer is always larger than
 * the table. cellSailPlayerInitialize2 has always registered the player by its
 * `pSelf` EA, so the two halves of this file disagreed about what a handle is.
 *
 * That is not a harmless error return. Tokyo Jungle sets its sound adapter
 * during audio init; on failure it abandons the path, closes a resource it
 * never opened ("sgxResClose unknown ID (0)"), terminates its SGX sound system
 * and then blocks forever joining an audio thread that will not exit.
 *
 * One lookup, used by all of them, so the disagreement cannot come back. */
static SAIL_NOINLINE SailAdapterPlayer* sail_player_slot_slow(u32 self_ea)
{
    u32 mask = s_sail_in_use_mask;
    while (mask) {
        const int i = sail_ctz32(mask);
        mask &= mask - 1u;
        if (s_sail_players[i].self_ea == self_ea) {
            s_sail_player_hint = &s_sail_players[i];
            return &s_sail_players[i];
        }
    }
    return NULL;
}

/* Hot lookup: the last-used player hits without a scan, so player entry
 * points collapse to leaf frames; the miss scan stays out of line. */
static inline SailAdapterPlayer* sail_player_slot(u32 self_ea)
{
    SailAdapterPlayer* const hint = s_sail_player_hint;
    if (hint && hint->self_ea == self_ea)
        return hint;
    return sail_player_slot_slow(self_ea);
}

/* Lifecycle */

s32 cellSailInit(void)
{
    sail_log_init();
    if (s_initialized)
        return (s32)CELL_SAIL_ERROR_ALREADY_INITIALIZED;
    memset(&s_players, 0, sizeof(s_players));
    s_initialized = 1;
    return CELL_OK;
}

s32 cellSailTerm(void)
{
    sail_log_term();
    s_initialized = 0;
    return CELL_OK;
}

/* Player management */

s32 cellSailPlayerCreate(const CellSailPlayerAttribute* attr,
                           const CellSailPlayerResource* resource,
                           CellSailPlayerCallback callback,
                           void* callbackArg,
                           CellSailPlayerHandle* handle)
{
    (void)attr; (void)resource;
    sail_log_player_create();

    if (!s_initialized) return (s32)CELL_SAIL_ERROR_NOT_INITIALIZED;
    if (!handle) return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;

    const u32 free_mask = ~s_players.used_mask &
                          ((1u << CELL_SAIL_PLAYER_MAX) - 1u);
    if (free_mask) {
        const int i = sail_ctz32(free_mask);
        s_players.slots[i] = (SailPlayer){
            .in_use = 1,
            .state = CELL_SAIL_PLAYER_STATE_INITIALIZED,
            .callback = callback,
            .callbackArg = callbackArg,
        };
        s_players.used_mask |= (1u << i);
        vm_write32((u32)(uintptr_t)handle, (u32)i);   /* guest out-param */
        return CELL_OK;
    }
    return (s32)CELL_SAIL_ERROR_OUT_OF_MEMORY;
}

s32 cellSailPlayerDestroy(CellSailPlayerHandle handle)
{
    sail_log_player_destroy(handle);
    SailAdapterPlayer* const p = sail_player_slot((u32)handle);
    if (!p)
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    p->state = CELL_SAIL_PLAYER_STATE_CLOSED;
    s_sail_in_use_mask &= ~(1u << (u32)(p - s_sail_players));
    if (s_sail_player_hint == p)
        s_sail_player_hint = NULL;
    return CELL_OK;
}

/* CellSailEvent is {be32 major; be32 minor} -- one 64-bit register, major in
 * the high half. Async player calls report completion as major=2
 * (CALL_COMPLETED) with minor = the CellSailPlayerCall id that finished; a
 * title that drives SAIL asynchronously blocks until its handler sees that.
 * We run every call synchronously, so notify right after each one. */
#define SAIL_EV_CALL_COMPLETED 2
enum { SAIL_CALL_BOOT = 1, SAIL_CALL_OPEN_STREAM = 2, SAIL_CALL_CLOSE_STREAM = 3,
       SAIL_CALL_START = 10, SAIL_CALL_STOP = 11 };

static SAIL_NOINLINE void sail_notify(SailAdapterPlayer* p, u32 major, u32 minor, u64 arg0)
{
    /* Callers only pass a slot they just resolved, so only the guest hook and
     * callback presence need testing. */
    if (!g_ps3_guest_caller) return;
    const u32 cb = p->callback_ea;
    if (!cb) return;
    g_ps3_guest_caller(cb, p->arg_ea,
                       ((u64)major << 32) | minor, arg0, 0, 0, 0, 0, 0);
}

/* The player also reports every state it passes through: major=3
 * (PLAYER_STATE_CHANGED), minor 0, arg0 = the new state in the SDK's
 * numbering -- not the CELL_SAIL_PLAYER_STATE_* values in cellSail.h, which
 * are this file's own bookkeeping. Midway Arcade Origins maps arg0 through a
 * nine-entry table (CLOSED=2, OPENED=4, RUNNING=6, ...) and opens nothing until
 * boot has reported CLOSED; without these events it boots the player and then
 * waits on a black screen for good. */
#define SAIL_EV_STATE_CHANGED 3
enum { SAIL_ST_BOOT_TRANSITION = 1, SAIL_ST_CLOSED = 2, SAIL_ST_OPEN_TRANSITION = 3,
       SAIL_ST_OPENED = 4, SAIL_ST_START_TRANSITION = 5, SAIL_ST_RUNNING = 6,
       SAIL_ST_STOP_TRANSITION = 7, SAIL_ST_CLOSE_TRANSITION = 8 };

/* One synchronous call: transition state, completion, settled state. */
static SAIL_NOINLINE void sail_call(SailAdapterPlayer* p, u32 call, u32 via, u32 to)
{
    sail_notify(p, SAIL_EV_STATE_CHANGED, 0, via);
    sail_notify(p, SAIL_EV_CALL_COMPLETED, call, 0);
    sail_notify(p, SAIL_EV_STATE_CHANGED, 0, to);
}

s32 cellSailPlayerBoot(CellSailPlayerHandle handle, u64 userParam)
{
    (void)userParam;
    sail_log_player_boot(handle);
    SailAdapterPlayer* const p = sail_player_slot((u32)handle);
    if (!p)
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    p->state = CELL_SAIL_PLAYER_STATE_RUNNING;
    sail_call(p, SAIL_CALL_BOOT, SAIL_ST_BOOT_TRANSITION, SAIL_ST_CLOSED);
    return CELL_OK;
}

s32 cellSailPlayerOpenStream(CellSailPlayerHandle handle, const char* path)
{
    /* path is a GUEST address; printing it as a host char* faulted here the
     * same way it did in CreateDescriptor. Copy it out of guest memory. */
    sail_log_open_stream(handle, (u32)(uintptr_t)path, path != NULL);
    SailAdapterPlayer* const p = sail_player_slot((u32)handle);
    if (!p)
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    /* Stub: don't actually open anything */
    sail_call(p, SAIL_CALL_OPEN_STREAM, SAIL_ST_OPEN_TRANSITION, SAIL_ST_OPENED);
    return CELL_OK;
}

s32 cellSailPlayerCloseStream(CellSailPlayerHandle handle)
{
    SailAdapterPlayer* const p = sail_player_slot((u32)handle);
    if (!p)
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    sail_call(p, SAIL_CALL_CLOSE_STREAM, SAIL_ST_CLOSE_TRANSITION, SAIL_ST_CLOSED);
    return CELL_OK;
}

s32 cellSailPlayerStart(CellSailPlayerHandle handle)
{
    sail_log_player_start(handle);
    SailAdapterPlayer* const p = sail_player_slot((u32)handle);
    if (!p)
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    /* Immediately signal finished since we don't play anything */
    p->state = CELL_SAIL_PLAYER_STATE_FINISHED;
    sail_call(p, SAIL_CALL_START, SAIL_ST_START_TRANSITION, SAIL_ST_RUNNING);
    /* Nothing decodes the stream, so it has already ended: a finished stream
     * drops the player back to OPENED, which is what a title waiting out a
     * movie (Midway's logo AVIs) watches for. */
    sail_notify(p, SAIL_EV_STATE_CHANGED, 0, SAIL_ST_STOP_TRANSITION);
    sail_notify(p, SAIL_EV_STATE_CHANGED, 0, SAIL_ST_OPENED);
    return CELL_OK;
}

s32 cellSailPlayerStop(CellSailPlayerHandle handle)
{
    sail_log_player_stop(handle);
    SailAdapterPlayer* const p = sail_player_slot((u32)handle);
    if (!p)
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    p->state = CELL_SAIL_PLAYER_STATE_FINISHED;
    sail_call(p, SAIL_CALL_STOP, SAIL_ST_STOP_TRANSITION, SAIL_ST_OPENED);
    return CELL_OK;
}

s32 cellSailPlayerPause(CellSailPlayerHandle handle)
{
    SailAdapterPlayer* const p = sail_player_slot((u32)handle);
    if (!p)
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    p->state = CELL_SAIL_PLAYER_STATE_PAUSE;
    return CELL_OK;
}

s32 cellSailPlayerGetState(CellSailPlayerHandle handle, s32* state)
{
    const SailAdapterPlayer* const p = sail_player_slot((u32)handle);
    if (!p)
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    if (!state) return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    vm_write32((u32)(uintptr_t)state, (u32)p->state);
    return CELL_OK;
}

s32 cellSailPlayerGetStreamNum(CellSailPlayerHandle handle, u32* streamNum)
{
    if (!sail_player_slot((u32)handle))
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    if (!streamNum) return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    vm_write32((u32)(uintptr_t)streamNum, 0);   /* no streams in stub */
    return CELL_OK;
}

s32 cellSailPlayerGetStreamInfo(CellSailPlayerHandle handle, u32 streamIndex,
                                  CellSailStreamInfo* info)
{
    (void)streamIndex;
    if (!sail_player_slot((u32)handle))
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    if (!info) return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    return (s32)CELL_SAIL_ERROR_NOT_FOUND;
}

/* r3 is a CellSailPlayer* -- a GUEST POINTER, the same `pSelf` that
 * cellSailPlayerInitialize2 registered -- not a small integer handle. Validating
 * it as an index (`handle >= CELL_SAIL_PLAYER_MAX`) rejects every real call,
 * because a guest pointer is always larger than the table size.
 *
 * That is not a harmless error return: Tokyo Jungle sets its sound adapter
 * during audio init, and on failure abandons the whole path -- it closes a
 * resource it never opened ("sgxResClose unknown ID (0)"), terminates its SGX
 * sound system, and then blocks forever joining an audio thread that is not
 * going to exit. Look the player up the way Initialize2 stored it. */
s32 cellSailPlayerSetSoundAdapter(CellSailPlayerHandle handle, u32 index, void* adapter)
{
    (void)index; (void)adapter;
    return sail_player_slot((u32)handle) ? CELL_OK : (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
}

/* r3 is a CellSailPlayer* -- a GUEST POINTER, the same `pSelf` that
 * cellSailPlayerInitialize2 registered -- not a small integer handle. Validating
 * it as an index (`handle >= CELL_SAIL_PLAYER_MAX`) rejects every real call,
 * because a guest pointer is always larger than the table size.
 *
 * That is not a harmless error return: Tokyo Jungle sets its sound adapter
 * during audio init, and on failure abandons the whole path -- it closes a
 * resource it never opened ("sgxResClose unknown ID (0)"), terminates its SGX
 * sound system, and then blocks forever joining an audio thread that is not
 * going to exit. Look the player up the way Initialize2 stored it. */
s32 cellSailPlayerSetGraphicsAdapter(CellSailPlayerHandle handle, u32 index, void* adapter)
{
    (void)index; (void)adapter;
    return sail_player_slot((u32)handle) ? CELL_OK : (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
}

s32 cellSailPlayerCancel(CellSailPlayerHandle handle)
{
    SailAdapterPlayer* const p = sail_player_slot((u32)handle);
    if (!p)
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    p->state = CELL_SAIL_PLAYER_STATE_FINISHED;
    return CELL_OK;
}

s32 cellSailPlayerIsPaused(CellSailPlayerHandle handle)
{
    const SailAdapterPlayer* const p = sail_player_slot((u32)handle);
    if (!p)
        return 0;
    return (p->state == CELL_SAIL_PLAYER_STATE_PAUSE) ? 1 : 0;
}

s32 cellSailPlayerSetRepeatMode(CellSailPlayerHandle handle, s32 repeatMode, void* command)
{
    (void)command;
    sail_log_repeat_mode(handle, repeatMode);
    if (!sail_player_slot((u32)handle))
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    /* Real ABI returns the (now-set) repeat mode in r3, not an error code. */
    return repeatMode;
}

/* ---------------------------------------------------------------------------
 * Descriptor management
 * -----------------------------------------------------------------------*/

#define MAX_DESCRIPTORS 16

typedef struct {
    int in_use;
    s32 streamType;
    CellSailPlayerHandle player;
    char uri[512];
} SailDescriptor;

static SailDescriptor s_descs[MAX_DESCRIPTORS];
static u32 s_descs_used_mask;

static inline int sail_alloc_desc(void)
{
    const u32 free_mask = ~s_descs_used_mask &
                          ((1u << MAX_DESCRIPTORS) - 1u);
    return free_mask ? sail_ctz32(free_mask) : -1;
}

s32 cellSailPlayerCreateDescriptor(CellSailPlayerHandle handle,
                                     s32 streamType, void* mediaInfo,
                                     char* uri,
                                     CellSailDescriptorHandle* desc)
{
    (void)mediaInfo;

    /* uri is a GUEST address. Printing it as a host char* faulted the moment
     * the title opened a movie -- the log line stopped mid-token at
     * 'uri="' and the process died with 0xC0000005. Copy it out of guest
     * memory first. The descriptor has always had a uri[512] field; nothing
     * ever filled it, so the URI was discarded even when it did not crash. */
    const u32 uri_ea = (u32)(uintptr_t)uri;
    sail_log_create_descriptor(handle, streamType, uri_ea, uri != NULL);
    if (!desc) return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;

    const int slot = sail_alloc_desc();
    if (slot >= 0) {
        s_descs[slot].in_use = 1;
        s_descs[slot].streamType = streamType;
        s_descs[slot].player = handle;
        sail_read_guest_str(uri_ea, s_descs[slot].uri, sizeof(s_descs[slot].uri));
        s_descs_used_mask |= (1u << slot);
        vm_write32((u32)(uintptr_t)desc, (u32)slot);   /* guest out-param */
        return CELL_OK;
    }
    return (s32)CELL_SAIL_ERROR_OUT_OF_MEMORY;
}

s32 cellSailPlayerDestroyDescriptor(CellSailPlayerHandle handle,
                                      CellSailDescriptorHandle desc)
{
    (void)handle;
    if (desc >= MAX_DESCRIPTORS || !s_descs[desc].in_use)
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    s_descs[desc].in_use = 0;
    s_descs_used_mask &= ~(1u << desc);
    return CELL_OK;
}

s32 cellSailPlayerAddDescriptor(CellSailPlayerHandle handle,
                                  CellSailDescriptorHandle desc)
{
    (void)handle;
    sail_log_add_descriptor(handle, desc);
    if (desc >= MAX_DESCRIPTORS || !s_descs[desc].in_use)
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    return CELL_OK;
}

s32 cellSailPlayerRemoveDescriptor(CellSailPlayerHandle handle,
                                     CellSailDescriptorHandle desc)
{
    (void)handle;
    if (desc >= MAX_DESCRIPTORS || !s_descs[desc].in_use)
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    return CELL_OK;
}

s32 cellSailDescriptorCreateDatabase(CellSailDescriptorHandle desc,
                                       void* dbAddr, u32 dbSize, u64 arg)
{
    (void)dbAddr; (void)dbSize; (void)arg;
    sail_log_create_database(desc);
    if (desc >= MAX_DESCRIPTORS || !s_descs[desc].in_use)
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    return CELL_OK;
}

s32 cellSailDescriptorDestroyDatabase(CellSailDescriptorHandle desc)
{
    if (desc >= MAX_DESCRIPTORS || !s_descs[desc].in_use)
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    return CELL_OK;
}

s32 cellSailDescriptorGetStreamType(CellSailDescriptorHandle desc, s32* type)
{
    if (desc >= MAX_DESCRIPTORS || !s_descs[desc].in_use || !type)
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    vm_write32((u32)(uintptr_t)type, (u32)s_descs[desc].streamType);
    return CELL_OK;
}

s32 cellSailDescriptorSetAutoSelection(CellSailDescriptorHandle desc, s32 enable)
{
    (void)enable;
    if (desc >= MAX_DESCRIPTORS || !s_descs[desc].in_use)
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    return CELL_OK;
}

s32 cellSailDescriptorGetUri(CellSailDescriptorHandle desc, char* uri, u32 maxLen)
{
    if (desc >= MAX_DESCRIPTORS || !s_descs[desc].in_use || !uri || maxLen == 0)
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    sail_write_guest_str((u32)(uintptr_t)uri, s_descs[desc].uri, maxLen);
    return CELL_OK;
}

/* Memory allocator */

/* cellSailPlayerInitialize2(pSelf, pAllocator, pCallback, pUserParam,
 *                          pAttribute, pResource)  -- NID 0x23654375
 *
 * This was unimplemented, so it took the generic "return success and touch
 * nothing" path. That is the worst answer for an initialiser: the guest
 * believes its player struct is set up and reads whatever happened to be in
 * that memory. Tokyo Jungle then dereferenced one of those stale words and
 * faulted reading guest 0x10F000B4, well past the end of main memory.
 *
 * The struct fields are not documented here, and guessing offsets to write
 * would just trade one wrong value for another. What IS safe and sufficient is
 * to ZERO it: every pointer the guest reads out is then NULL, which callers
 * check, instead of a garbage address that faults. The handles we were given
 * are kept on our side, keyed by the struct EA, so no guest layout is assumed.
 */
#define SAIL_PLAYER_CLEAR   0x200u   /* well clear of the caller's next object */
#define SAIL_ADAPTER_CLEAR  0x100u


static PPU_MEM_NOINLINE void sail_zero_guest_slow(u32 ea, u32 n)
{
    if (g_ww_hi && ea < g_ww_hi && (u64)ea + n > g_ww_lo) {
        for (u32 i = 0; i < n; i += 4)
            PS3_WW_CHECK(ea + i, 0u, 4);
    }
    vm_memset(ea, 0, n);
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        for (u32 i = 0; i < n; i += 4)
            ppu_resv_break_store(ea + i);
    }
}

static inline void sail_zero_guest(u32 ea, u32 n)
{
    if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u ||
                         vm_block_first_reserved(ea, n, NULL))) {
        sail_zero_guest_slow(ea, n);
        return;
    }
    memset(vm_ptr8(ea), 0, n);
}

s32 cellSailPlayerInitialize2(u32 pSelf, u32 pAllocator, u32 pCallback,
                              u32 pUserParam, u32 pAttribute, u32 pResource)
{
    (void)pAttribute; (void)pResource;
    sail_log_player_init2(pSelf, pAllocator, pCallback);
    if (!pSelf) return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;

    /* PS3_NO_SAIL=1: report that the player cannot be created. On hardware
     * this call spawns the SAIL player's own worker threads, and a title that
     * then waits for one of them to signal readiness will wait forever against
     * a stub that spawns nothing. Failing cleanly lets a title take its
     * "no video" path instead of deadlocking during setup. */
    if (sail_no_sail()) {
        sail_log_no_sail();
        return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    }

    sail_zero_guest(pSelf, SAIL_PLAYER_CLEAR);

    const u32 free_mask = ~s_sail_in_use_mask &
                          ((1u << CELL_SAIL_PLAYER_MAX) - 1u);
    if (free_mask) {
        const int i = sail_ctz32(free_mask);
        s_sail_players[i].self_ea     = pSelf;
        s_sail_players[i].callback_ea = pCallback;
        s_sail_players[i].arg_ea      = pUserParam;
        s_sail_in_use_mask |= (1u << i);
        s_sail_player_hint = &s_sail_players[i];
    }
    return CELL_OK;
}

/* cellSailSoundAdapterInitialize(pSelf, pCallbacks, pArg) -- NID 0x3D0D3B72.
 * Same reasoning: zero it rather than leave the guest reading stale memory. */
s32 cellSailSoundAdapterInitialize(u32 pSelf, u32 pCallbacks, u32 pArg)
{
    (void)pArg;
    sail_log_sound_adapter_init(pSelf, pCallbacks);
    if (!pSelf) return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    sail_zero_guest(pSelf, SAIL_ADAPTER_CLEAR);
    return CELL_OK;
}

/* cellSailGraphicsAdapterInitialize(pSelf, pCallbacks, pArg)
 *
 * The video-side twin of cellSailSoundAdapterInitialize, and it was missing --
 * so the import returned whatever was in r3 and the guest read an adapter it
 * believed was initialised. Same treatment as the sound adapter: zero the guest
 * struct so every pointer the title reads back is NULL (which callers check)
 * rather than a stale address that faults or is silently followed. */
s32 cellSailGraphicsAdapterInitialize(u32 pSelf, u32 pCallbacks, u32 pArg)
{
    (void)pArg;
    sail_log_graphics_adapter_init(pSelf, pCallbacks);
    if (!pSelf) return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    sail_zero_guest(pSelf, SAIL_ADAPTER_CLEAR);
    return CELL_OK;
}

/* cellSailGraphicsAdapterSetPreferredFormat(pSelf, pFormat)
 *
 * Records nothing: we do not decode video, so there is no format to honour.
 * It must still answer CELL_OK for a valid adapter, because a title that reads
 * an error here concludes its graphics adapter is unusable. */
s32 cellSailGraphicsAdapterSetPreferredFormat(u32 pSelf, u32 pFormat)
{
    sail_log_graphics_format(pSelf, pFormat);
    if (!pSelf) return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    return CELL_OK;
}

static PPU_MEM_NOINLINE void sail_copy8_reserved(u32 dst_ea, u64 raw,
                                                 u32 first_hit)
{
    spu_lockline_lock();
    memcpy(vm_ptr8(dst_ea), &raw, 8u);
    vm_block_notify_from(first_hit, dst_ea, 8u);
    spu_lockline_unlock();
}

/* Reserved fast-path copy: read the source before taking the lock line, like
 * the original inlined sequence. Kept out of line; the value travels in a
 * register instead of a stack array, so no stack canary is needed. */
static PPU_MEM_NOINLINE void sail_copy8_reserved_from(u32 dst_ea, u32 src_ea,
                                                      u32 first_hit)
{
    u64 raw;
    memcpy(&raw, vm_ptr8(src_ea), 8u);
    sail_copy8_reserved(dst_ea, raw, first_hit);
}

/* Watched/reserved/coherent copy path, kept out of line so the common entry
 * has no local buffer / stack canary and just the gate + one 8-byte copy. */
static PPU_MEM_NOINLINE void sail_mem_allocator_copy_slow(u32 alloc_ea, u32 funcs_ea)
{
    u64 raw;
    memcpy(&raw, vm_ptr8(funcs_ea), 8u);
    if (g_ww_hi && alloc_ea < g_ww_hi && (u64)alloc_ea + 8u > g_ww_lo) {
        PS3_WW_CHECK(alloc_ea + 0, vm_read32(funcs_ea + 0), 4);
        PS3_WW_CHECK(alloc_ea + 4, vm_read32(funcs_ea + 4), 4);
    }
    uint32_t first_hit = 0;
    if (PPU_MEM_UNLIKELY(vm_block_first_reserved(alloc_ea, 8u, &first_hit))) {
        sail_copy8_reserved(alloc_ea, raw, first_hit);
    } else {
        memcpy(vm_ptr8(alloc_ea), &raw, 8u);
    }
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        ppu_resv_break_store(alloc_ea + 0);
        ppu_resv_break_store(alloc_ea + 4);
    }
}

s32 cellSailMemAllocatorInitialize(CellSailMemAllocator* allocator,
                                     CellSailMemAllocatorFuncs* pFuncs)
{
    /* Both parameters are GUEST addresses, and both structs live in GUEST
     * memory with 32-bit big-endian pointers. Dereferencing them as host
     * structs was wrong twice over: the address was never translated, and the
     * host struct has 64-bit fields, so even the offsets did not line up. The
     * values stored here are guest OPD addresses that SAIL calls back into. */
    u32 alloc_ea = (u32)(uintptr_t)allocator;
    u32 funcs_ea = (u32)(uintptr_t)pFuncs;
    sail_log_mem_allocator_init(alloc_ea, funcs_ea);
    if (!alloc_ea) return (s32)CELL_SAIL_ERROR_INVALID_ARGUMENT;
    if (funcs_ea) {
        if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u)) {
            sail_mem_allocator_copy_slow(alloc_ea, funcs_ea);
        } else {
            uint32_t first_hit = 0;
            if (PPU_MEM_UNLIKELY(vm_block_first_reserved(alloc_ea, 8u, &first_hit))) {
                sail_copy8_reserved_from(alloc_ea, funcs_ea, first_hit);
            } else {
                memcpy(vm_ptr8(alloc_ea), vm_ptr8(funcs_ea), 8u);
            }
        }
    }
    return CELL_OK;
}
