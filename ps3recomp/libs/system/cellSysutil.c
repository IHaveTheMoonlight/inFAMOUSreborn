/*
 * ps3recomp - cellSysutil HLE implementation
 *
 * System callbacks, parameter queries, BGM control, system cache,
 * and disc game check.
 */

#include "cellSysutil.h"
#include "ps3emu/guest_call.h"
#include "ps3emu/endian.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* Guest-memory stores — out-params from the recompiled title are guest VM
 * addresses, not host pointers. */
extern void vm_write8(uint64_t addr, uint8_t v);
extern void vm_write16(uint64_t addr, uint16_t v);
extern void vm_write32(uint64_t addr, uint32_t v);
extern void vm_write64(uint64_t addr, uint64_t v);
extern uint8_t* vm_base;

/* Batched aligned stores skip the per-word checked writers only when the
 * whole range sits in one idle 128-byte line. This mirrors the gate in
 * ppu_memory.h without pulling its force-inlined slow writers into this TU. */
extern uint32_t g_ww_hi;
extern int g_resv_store_active;
extern int spu_coh_is_reserved(uint32_t addr);
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
extern unsigned char s_coh_bitmap[];
#pragma weak s_coh_bitmap
__attribute__((weak)) volatile int s_coh_armed = -1;
static inline int sysutil_store_slow_gate(uint32_t ea)
{
    const uint32_t extra = g_ww_hi | (uint32_t)g_resv_store_active;
    int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (armed > 0) {
        const uint32_t line = ea >> 7;
        const uint32_t bit = (uint32_t)((__atomic_load_n(&s_coh_bitmap[line >> 3],
                                                         __ATOMIC_RELAXED)
                                        >> (line & 7u)) & 1u);
        return (int)(extra | bit);
    }
    return extra != 0u || armed < 0;
}
#else
static inline int sysutil_store_slow_gate(uint32_t ea)
{
    return g_ww_hi != 0u || g_resv_store_active != 0 || spu_coh_is_reserved(ea);
}
#endif

/* ---------------------------------------------------------------------------
 * Guest callback dispatch hook (set by the game's host code at startup).
 * -----------------------------------------------------------------------*/
ps3_guest_caller_fn g_ps3_guest_caller = NULL;

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
static SRWLOCK s_completion_lock = SRWLOCK_INIT;
#define COMPLETION_LOCK() AcquireSRWLockExclusive(&s_completion_lock)
#define COMPLETION_UNLOCK() ReleaseSRWLockExclusive(&s_completion_lock)
#define COMPLETION_TLS __declspec(thread)
#define SYSUTIL_ALIGN64 __declspec(align(64))
#define SYSUTIL_NOINLINE __declspec(noinline)
#define SYSUTIL_COLD
#define SYSUTIL_NOSTACKPROTECTOR
#define SYSUTIL_LIKELY(x)   (x)
#define SYSUTIL_UNLIKELY(x) (x)
static __forceinline int32_t sysutil_load_acq32(const volatile int32_t* p) { int32_t v = *p; _ReadBarrier(); return v; }
static __forceinline void sysutil_store_rel32(volatile int32_t* p, int32_t v) { _WriteBarrier(); *p = v; }
#define SYSUTIL_LOAD_ACQ32(p)    sysutil_load_acq32((const volatile int32_t*)(p))
#define SYSUTIL_STORE_REL32(p,v) sysutil_store_rel32((volatile int32_t*)(p), (int32_t)(v))
#define SYSUTIL_LOAD_RLX32(p)    (*(const volatile int32_t*)(p))
#define SYSUTIL_STORE_RLX32(p,v) (*(volatile int32_t*)(p) = (int32_t)(v))
#define SYSUTIL_FETCH_OR32(p,v)  ((int32_t)_InterlockedOr((volatile long*)(p), (long)(v)))
#define SYSUTIL_FETCH_AND32(p,v) ((int32_t)_InterlockedAnd((volatile long*)(p), (long)(v)))
#else
#include <pthread.h>
static pthread_mutex_t s_completion_lock = PTHREAD_MUTEX_INITIALIZER;
#define COMPLETION_LOCK() pthread_mutex_lock(&s_completion_lock)
#define COMPLETION_UNLOCK() pthread_mutex_unlock(&s_completion_lock)
#define COMPLETION_TLS _Thread_local
#define SYSUTIL_ALIGN64 __attribute__((aligned(64)))
#define SYSUTIL_NOINLINE __attribute__((noinline))
#define SYSUTIL_COLD    __attribute__((cold))
#define SYSUTIL_LIKELY(x)   __builtin_expect(!!(x), 1)
#define SYSUTIL_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define SYSUTIL_LOAD_ACQ32(p)    __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define SYSUTIL_STORE_REL32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#define SYSUTIL_LOAD_RLX32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#define SYSUTIL_STORE_RLX32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#define SYSUTIL_FETCH_OR32(p,v)  __atomic_fetch_or((p), (v), __ATOMIC_RELEASE)
#define SYSUTIL_FETCH_AND32(p,v) __atomic_fetch_and((p), (v), __ATOMIC_ACQ_REL)
#  if defined(__has_attribute)
#    if __has_attribute(no_stack_protector)
#      define SYSUTIL_NOSTACKPROTECTOR __attribute__((no_stack_protector))
#    endif
#  endif
#  ifndef SYSUTIL_NOSTACKPROTECTOR
#    define SYSUTIL_NOSTACKPROTECTOR
#  endif
#endif

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

typedef struct {
    /* Stored as a guest OPD address rather than a host function pointer:
     * the recompiled game passes its OPD addr through Register, and the
     * dispatcher hook resolves the OPD when actually invoking. The
     * CellSysutilCallback typedef maps to a pointer, so we cast through
     * uintptr_t at the API boundary. */
    uint32_t            guest_opd;
    uint32_t            userdata;     /* guest pointer; opaque to the runtime */
    int                 registered;
} SysutilCallbackSlot;

static SysutilCallbackSlot s_callbacks[CELL_SYSUTIL_MAX_CALLBACKS];

/* ---------------------------------------------------------------------------
 * Sysutil event queue.
 *
 * The OS would deliver events asynchronously (XMB open/close, drawing
 * begin/end, save-data complete, etc.). Games drain them by calling
 * cellSysutilCheckCallback periodically. We accept queued events from
 * the host side via cellSysutilQueueEvent() and drain them here.
 * -----------------------------------------------------------------------*/

typedef struct {
    int      slot;
    uint32_t status;
    uint32_t param;
} SysutilEvent;

#define SYSUTIL_EVENT_QUEUE_SIZE 32
#define SYSUTIL_EVENT_QUEUE_MASK (SYSUTIL_EVENT_QUEUE_SIZE - 1)
static SysutilEvent s_event_queue[SYSUTIL_EVENT_QUEUE_SIZE];
/* Producer writes tail, consumer writes head: keep them off one shared line. */
static SYSUTIL_ALIGN64 int32_t s_event_head = 0;  /* next read */
static SYSUTIL_ALIGN64 int32_t s_event_tail = 0;  /* next write */

/* Dialog and other one-shot completions carry their own OPD, rather than a
 * registered sysutil slot. Detach one batch before invoking guest code so a
 * callback may safely enqueue another completion for the next poll. */

#define SYSUTIL_PENDING_COMPLETION 1
#define SYSUTIL_PENDING_EVENT      2
#define SYSUTIL_PENDING_FIRST_POLL 4

/* Single cache-line pending mask keeps the idle CheckCallback poll to one
 * atomic load. Bits are published with release semantics and cleared only by
 * the consumer that owns the associated queue. */
static SYSUTIL_ALIGN64 int32_t s_pending_mask = SYSUTIL_PENDING_FIRST_POLL;

static SYSUTIL_NOINLINE SYSUTIL_COLD void sysutil_log_queue_full(uint32_t status)
{
    printf("[cellSysutil] event queue full — dropping status=0x%X\n", status);
}

void cellSysutilQueueEvent(int slot, uint32_t status, uint32_t param)
{
    int32_t tail = SYSUTIL_LOAD_RLX32(&s_event_tail);
    int32_t next = (tail + 1) & SYSUTIL_EVENT_QUEUE_MASK;
    if (next == SYSUTIL_LOAD_RLX32(&s_event_head)) {
        sysutil_log_queue_full(status);
        return;
    }
    s_event_queue[tail].slot   = slot;
    s_event_queue[tail].status = status;
    s_event_queue[tail].param  = param;
    SYSUTIL_STORE_REL32(&s_event_tail, next);
    SYSUTIL_FETCH_OR32(&s_pending_mask, SYSUTIL_PENDING_EVENT);
}

typedef struct GuestCompletion {
    struct GuestCompletion* next;
    u32 opd;
    u64 args[8];
} GuestCompletion;
static GuestCompletion* s_completion_head;
static GuestCompletion* s_completion_tail;

static inline s32 sysutil_completion_link(GuestCompletion* item)
{
    COMPLETION_LOCK();
    if (s_completion_tail) s_completion_tail->next = item;
    else s_completion_head = item;
    s_completion_tail = item;
    /* The consumer clears this bit under the same lock, so while we hold it
     * an already-set bit stays set and still covers this item. */
    if (!(SYSUTIL_LOAD_RLX32(&s_pending_mask) & SYSUTIL_PENDING_COMPLETION))
        SYSUTIL_FETCH_OR32(&s_pending_mask, SYSUTIL_PENDING_COMPLETION);
    COMPLETION_UNLOCK();
    return CELL_OK;
}

s32 cellSysutilQueueGuestCallbackArgs(u32 opd, const u64 args[8])
{
    if (!opd) return CELL_OK;
    GuestCompletion* item = malloc(sizeof(*item));
    if (!item) return (s32)CELL_ENOMEM;
    item->next = NULL; item->opd = opd; memcpy(item->args, args, sizeof(item->args));
    return sysutil_completion_link(item);
}

s32 cellSysutilQueueGuestCallback(u32 opd, u64 arg0, u64 arg1)
{
    if (!opd) return CELL_OK;
    GuestCompletion* item = malloc(sizeof(*item));
    if (!item) return (s32)CELL_ENOMEM;
    item->next = NULL; item->opd = opd;
    item->args[0] = arg0; item->args[1] = arg1;
    item->args[2] = 0; item->args[3] = 0; item->args[4] = 0;
    item->args[5] = 0; item->args[6] = 0; item->args[7] = 0;
    return sysutil_completion_link(item);
}

static SYSUTIL_NOINLINE void drain_guest_completions_slow(void)
{
    static COMPLETION_TLS int draining;
    if (SYSUTIL_UNLIKELY(draining || !g_ps3_guest_caller)) return;
    draining = 1;
    COMPLETION_LOCK();
    GuestCompletion* item = s_completion_head;
    s_completion_head = s_completion_tail = NULL;
    SYSUTIL_FETCH_AND32(&s_pending_mask, ~SYSUTIL_PENDING_COMPLETION);
    COMPLETION_UNLOCK();
    while (item) {
        GuestCompletion* next = item->next;
        g_ps3_guest_caller(item->opd, item->args[0], item->args[1], item->args[2],
            item->args[3], item->args[4], item->args[5], item->args[6], item->args[7]);
        free(item);
        item = next;
    }
    draining = 0;
}

static s32 s_bgm_enabled = 1;
static s32 s_bgm_status = CELL_SYSUTIL_BGMPLAYBACK_STATUS_STOP;
static char s_cache_path[CELL_SYSCACHE_PATH_MAX];
static int s_cache_mounted = 0;

static void (*s_disc_change_cb)(void*) = NULL;
static void* s_disc_change_arg = NULL;

/* ---------------------------------------------------------------------------
 * Core callbacks & params
 * -----------------------------------------------------------------------*/

static SYSUTIL_NOINLINE SYSUTIL_COLD void sysutil_log_register(s32 slot, uint32_t func_addr)
{
    printf("[cellSysutil] RegisterCallback(slot=%d, func=0x%08X)\n",
           slot, func_addr);
}

static SYSUTIL_NOINLINE SYSUTIL_COLD void sysutil_log_unregister(s32 slot)
{
    printf("[cellSysutil] UnregisterCallback(slot=%d)\n", slot);
}

static SYSUTIL_NOINLINE SYSUTIL_COLD void sysutil_log_unknown_param_int(s32 id)
{
    printf("[cellSysutil] GetSystemParamInt: unknown id 0x%04X\n", id);
}

static SYSUTIL_NOINLINE SYSUTIL_COLD void sysutil_log_unknown_param_str(s32 id)
{
    printf("[cellSysutil] GetSystemParamString: unknown id 0x%04X\n", id);
}

s32 cellSysutilRegisterCallback(s32 slot, CellSysutilCallback func, void* userdata)
{
    /* `func` and `userdata` are guest VM addresses; reinterpret without
     * touching them. NULL func means "unregister this slot" — some games
     * (notably flOw) call Register with func=NULL as a clear-on-poll. */
    uint32_t func_addr     = (uint32_t)(uintptr_t)func;
    uint32_t userdata_addr = (uint32_t)(uintptr_t)userdata;

    sysutil_log_register(slot, func_addr);

    if (slot < 0 || slot >= CELL_SYSUTIL_MAX_CALLBACKS)
        return CELL_SYSUTIL_ERROR_NUM;

    if (func_addr == 0) {
        /* Treat as Unregister — matches observed game behaviour. */
        s_callbacks[slot].guest_opd  = 0;
        s_callbacks[slot].userdata   = 0;
        s_callbacks[slot].registered = 0;
        return CELL_OK;
    }

    s_callbacks[slot].guest_opd  = func_addr;
    s_callbacks[slot].userdata   = userdata_addr;
    s_callbacks[slot].registered = 1;

    return CELL_OK;
}

s32 cellSysutilUnregisterCallback(s32 slot)
{
    sysutil_log_unregister(slot);

    if (slot < 0 || slot >= CELL_SYSUTIL_MAX_CALLBACKS)
        return CELL_SYSUTIL_ERROR_NUM;

    s_callbacks[slot].guest_opd  = 0;
    s_callbacks[slot].userdata   = 0;
    s_callbacks[slot].registered = 0;

    return CELL_OK;
}

/* Whether the title actually pumps sysutil. cellMsgDialog needs to know: it
 * defers a dialog answer to this pump (which is where hardware delivers it) and
 * must not defer into a pump that never runs. */
static int s_pump_seen = 0;
int cellSysutil_pump_seen(void) { return s_pump_seen; }

static SYSUTIL_NOINLINE SYSUTIL_COLD void sysutil_log_first_pump(void)
{
    printf("[cellSysutil] CheckCallback: the title pumps sysutil%c", 10);
}

/* Drain the event queue, dispatching each event into guest code via the
 * registered ps3_guest_caller hook. Standard PS3 sysutil callback signature is:
 *   void cb(uint64_t status, uint64_t param, void* userdata)
 * which maps to PPC r3=status, r4=param, r5=userdata; r6 is unused.
 *
 * Stops when the queue empties OR when no guest caller is installed (in which
 * case we drop pending events to avoid stalling). */
static SYSUTIL_NOINLINE void dispatch_events_slow(void)
{
    static COMPLETION_TLS int event_draining;
    if (SYSUTIL_UNLIKELY(event_draining)) return;
    event_draining = 1;
    for (;;) {
        /* Clear before sampling tail: a producer that enqueues after this
         * clear publishes the bit again, and one that enqueued before it is
         * covered by the tail load below. Each consumed event already
         * published head with release semantics. */
        SYSUTIL_FETCH_AND32(&s_pending_mask, ~SYSUTIL_PENDING_EVENT);
        int32_t head = SYSUTIL_LOAD_RLX32(&s_event_head);
        int32_t tail = SYSUTIL_LOAD_ACQ32(&s_event_tail);
        while (SYSUTIL_LIKELY(head != tail)) {
            SysutilEvent e = s_event_queue[head];
            head = (head + 1) & SYSUTIL_EVENT_QUEUE_MASK;
            SYSUTIL_STORE_REL32(&s_event_head, head);

            if (SYSUTIL_LIKELY(e.slot >= 0 && e.slot < CELL_SYSUTIL_MAX_CALLBACKS)) {
                const SysutilCallbackSlot* cb = &s_callbacks[e.slot];
                if (cb->registered && cb->guest_opd && g_ps3_guest_caller) {
                    g_ps3_guest_caller(cb->guest_opd,
                                       (uint64_t)e.status,
                                       (uint64_t)e.param,
                                       (uint64_t)cb->userdata,
                                       0, 0, 0, 0, 0);
                }
            }
        }
        if (SYSUTIL_LIKELY(SYSUTIL_LOAD_ACQ32(&s_event_tail) == head)) {
            event_draining = 0;
            return;
        }
    }
}

static SYSUTIL_NOINLINE s32 sysutil_check_slow(int32_t pending)
{
    if (pending & SYSUTIL_PENDING_COMPLETION)
        drain_guest_completions_slow();
    /* No cellMsgDialog_pump() here: #155 replaced that mechanism with
     * drain_guest_completions() above, deferring a dialog answer to this poll
     * instead of pumping it separately. #156 branched before #155 landed, so its
     * context still names the old call. */
    if (SYSUTIL_UNLIKELY(pending & SYSUTIL_PENDING_FIRST_POLL)) {
        int32_t old = SYSUTIL_FETCH_AND32(&s_pending_mask, ~SYSUTIL_PENDING_FIRST_POLL);
        if (old & SYSUTIL_PENDING_FIRST_POLL) {
            s_pump_seen = 1;
            sysutil_log_first_pump();
        }
    }
    if (SYSUTIL_LOAD_RLX32(&s_pending_mask) & SYSUTIL_PENDING_EVENT)
        dispatch_events_slow();
    return CELL_OK;
}

s32 cellSysutilCheckCallback(void)
{
    /* Give a no-button dialog the title has left open past its grace period
     * its dismissal. Done before the drain so the callback it queues is
     * delivered on this same poll. */
    { extern void cellMsgDialog_tick(void); cellMsgDialog_tick(); }
    const int32_t pending = SYSUTIL_LOAD_ACQ32(&s_pending_mask);
    if (SYSUTIL_UNLIKELY(pending != 0))
        return sysutil_check_slow(pending);
    return CELL_OK;
}

/* v243K (from PR #25): the PS3 system language the game reads -- PS3_LANG, a name (english, british, french, german,
 * spanish, italian, dutch, polish, portuguese, russian, ...) or the CELL_SYSUTIL_LANG_ number; default English (US).
 * inFamous has no language menu: its spoken dialogue, text and subtitles follow this. The title's hook (inFamous:
 * infamous_lang.h) runs when the game reads it. */
#ifdef _MSC_VER
__declspec(selectany) void (*g_sysutil_lang_hook)(int) = NULL;
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((weak)) void (*g_sysutil_lang_hook)(int) = NULL;
#else
void (*g_sysutil_lang_hook)(int) = NULL;
#endif
static int sysutil_lang_eq(const char* a, const char* b)
{
    for (; *a && *b; a++, b++) { char x = *a, y = *b; if (x >= 'A' && x <= 'Z') x += 32; if (y >= 'A' && y <= 'Z') y += 32; if (x != y) return 0; }
    return *a == *b;
}
static SYSUTIL_NOINLINE SYSUTIL_COLD void sysutil_log_lang(s32 resolved, const char* env)
{
    printf("[cellSysutil] system language %d (PS3_LANG=%s)\n",
           (int)resolved, (env && *env) ? env : "not set");
}

static int32_t s_sysutil_lang = -1;
static SYSUTIL_NOINLINE SYSUTIL_COLD SYSUTIL_NOSTACKPROTECTOR s32 sysutil_lang_resolve(void)
{
    static const struct { const char* n; s32 v; } k[] = {
        { "japanese", 0 }, { "english", 1 }, { "english_us", 1 }, { "french", 2 }, { "spanish", 3 }, { "german", 4 },
        { "italian", 5 }, { "dutch", 6 }, { "portuguese", 7 }, { "portuguese_pt", 7 }, { "russian", 8 }, { "korean", 9 },
        { "chinese_t", 10 }, { "chinese_s", 11 }, { "finnish", 12 }, { "swedish", 13 }, { "danish", 14 }, { "norwegian", 15 },
        { "polish", 16 }, { "portuguese_br", 17 }, { "english_gb", 18 }, { "british", 18 }, { "turkish", 19 } };
    s32 resolved = CELL_SYSUTIL_LANG_ENGLISH_US;
    const char* e = getenv("PS3_LANG");
    if (e && *e) {
        char* end = NULL;
        const long n = strtol(e, &end, 10);
        if (end && end != e && !*end && n >= 0 && n <= 19) resolved = (s32)n;
        else for (size_t i = 0; i < sizeof k / sizeof k[0]; i++) if (sysutil_lang_eq(e, k[i].n)) { resolved = k[i].v; break; }
    }
    SYSUTIL_STORE_REL32(&s_sysutil_lang, resolved);
    sysutil_log_lang(resolved, e);
    return resolved;
}
/* Keep the env scan out of the hot parameter query so the common cached lookup
 * stays a single load + branch with no stack protector/spills. */
static inline s32 sysutil_lang_from_env(void)
{
    const int32_t cached = SYSUTIL_LOAD_RLX32(&s_sysutil_lang);
    if (SYSUTIL_LIKELY(cached >= 0)) return (s32)cached;
    return sysutil_lang_resolve();
}

/* value_ea is a GUEST address, and it is spelt as one. It used to be declared
 * s32* and immediately cast back to a guest EA, with a comment explaining that
 * dereferencing it as a host pointer faults -- true, and no help to a caller
 * who reads the declaration instead of the body. A host that translated the
 * argument first, which is what a pointer parameter asks for, handed this the
 * address of a host stack local; the cast truncated it to 32 bits and
 * vm_write32 stored four bytes at whatever guest address that spelt. It varies
 * with stack layout, so it lands somewhere different every run and nowhere
 * near the guest's variable, and nothing on the way says a word.
 *
 * A u32 cannot be passed a host pointer by accident. */
s32 cellSysutilGetSystemParamInt(s32 id, u32 value_ea)
{
    if (!value_ea)
        return CELL_SYSUTIL_ERROR_VALUE;

    s32 v = 0;
    switch (id) {
    case CELL_SYSUTIL_SYSTEMPARAM_ID_LANG:
        v = sysutil_lang_from_env(); if (g_sysutil_lang_hook) g_sysutil_lang_hook((int)v);   /* v243K: PS3_LANG (Settings menu > Language) */
        break;
    case CELL_SYSUTIL_SYSTEMPARAM_ID_ENTER_BUTTON_ASSIGN:
        v = CELL_SYSUTIL_ENTER_BUTTON_ASSIGN_CROSS;
        break;
    case CELL_SYSUTIL_SYSTEMPARAM_ID_DATE_FORMAT:    v = 0; break; /* YYYYMMDD */
    case CELL_SYSUTIL_SYSTEMPARAM_ID_TIME_FORMAT:    v = 0; break; /* 24-hour */
    case CELL_SYSUTIL_SYSTEMPARAM_ID_TIMEZONE:       v = 0; break; /* UTC */
    case CELL_SYSUTIL_SYSTEMPARAM_ID_SUMMERTIME:     v = 0; break; /* No DST */
    case CELL_SYSUTIL_SYSTEMPARAM_ID_GAME_PARENTAL_LEVEL:           v = 0; break;
    case CELL_SYSUTIL_SYSTEMPARAM_ID_GAME_PARENTAL_LEVEL0_RESTRICT: v = 0; break;
    case CELL_SYSUTIL_SYSTEMPARAM_ID_CURRENT_USER_HAS_NP_ACCOUNT:   v = 1; break;
    case CELL_SYSUTIL_SYSTEMPARAM_ID_CAMERA_PLFREQ:  v = 0; break; /* 60Hz */
    case CELL_SYSUTIL_SYSTEMPARAM_ID_PAD_RUMBLE:     v = 1; break; /* Rumble on */
    case CELL_SYSUTIL_SYSTEMPARAM_ID_KEYBOARD_TYPE:  v = 0; break; /* US/101 */
    case CELL_SYSUTIL_SYSTEMPARAM_ID_PAD_AUTOOFF:    v = 0; break; /* Disabled */
    default:
        sysutil_log_unknown_param_int(id);
        v = 0;
        break;
    }

    vm_write32(value_ea, (uint32_t)v);
    return CELL_OK;
}

/* buf_ea is a GUEST address, for the same reason and with the same history as
 * the Int form above: the body always treated it as one, and only the
 * declaration said otherwise. */
static SYSUTIL_NOINLINE void sysutil_write_param_string(u32 buf_ea, u32 bufsize,
                                                        const char* s, u32 len)
{
    const u32 limit = bufsize - 1u;
    const u32 n = (len < limit) ? len : limit;
    u32 i = 0;
    /* Coalesce four guest bytes into one big-endian word store and the tail
     * into a big-endian halfword where possible. */
    for (; i + 4u <= n; i += 4u) {
        const uint32_t w = ((uint32_t)(uint8_t)s[i]     << 24) |
                           ((uint32_t)(uint8_t)s[i + 1] << 16) |
                           ((uint32_t)(uint8_t)s[i + 2] <<  8) |
                            (uint32_t)(uint8_t)s[i + 3];
        vm_write32(buf_ea + i, w);
    }
    if (i + 2u <= n) {
        const uint16_t h = (uint16_t)(((uint16_t)(uint8_t)s[i] << 8) |
                                       (uint16_t)(uint8_t)s[i + 1]);
        vm_write16(buf_ea + i, h);
        i += 2u;
    }
    if (i < n)
        vm_write8(buf_ea + i, (uint8_t)s[i]);
    vm_write8(buf_ea + n, 0);
}

static SYSUTIL_NOINLINE SYSUTIL_COLD void sysutil_write_nickname_slow(u32 ea)
{
    vm_write64(ea + 0u, 0x7073337265636f6du); /* "ps3recom" */
    vm_write32(ea + 8u, 0x705f7573u);         /* "p_us" */
    vm_write16(ea + 12u, 0x6572u);            /* "er" */
    vm_write8(ea + 14u, 0u);
}

static SYSUTIL_NOINLINE SYSUTIL_COLD void sysutil_write_username_slow(u32 ea)
{
    vm_write32(ea, 0x55736572u);              /* "User" */
    vm_write8(ea + 4u, 0u);
}

s32 cellSysutilGetSystemParamString(s32 id, u32 buf_ea, u32 bufsize)
{
    if (!buf_ea || bufsize == 0)
        return CELL_SYSUTIL_ERROR_VALUE;

    switch (id) {
    case CELL_SYSUTIL_SYSTEMPARAM_ID_NICKNAME:
        if (SYSUTIL_LIKELY(bufsize >= 15u && (buf_ea & 7u) == 0u)) {
            /* 8-byte alignment + (ea & 127) <= 112 keeps all 15 bytes in one
             * 128-byte line, so one gate covers the whole batched store. */
            if (SYSUTIL_LIKELY((buf_ea & 127u) <= 112u &&
                               !sysutil_store_slow_gate(buf_ea))) {
                const uint64_t w0 = ps3_bswap64(0x7073337265636f6dull); /* "ps3recom" */
                const uint32_t w1 = ps3_bswap32(0x705f7573u);           /* "p_us" */
                const uint16_t w2 = ps3_bswap16(0x6572u);               /* "er" */
                uint8_t* p = vm_base + buf_ea;
                memcpy(p + 0u, &w0, sizeof(w0));
                memcpy(p + 8u, &w1, sizeof(w1));
                memcpy(p + 12u, &w2, sizeof(w2));
                p[14] = 0u;
            } else {
                sysutil_write_nickname_slow(buf_ea);
            }
        } else {
            sysutil_write_param_string(buf_ea, bufsize, "ps3recomp_user",
                                       (u32)(sizeof("ps3recomp_user") - 1));
        }
        break;
    case CELL_SYSUTIL_SYSTEMPARAM_ID_CURRENT_USERNAME:
        if (SYSUTIL_LIKELY(bufsize >= 5u)) {
            if (SYSUTIL_LIKELY((buf_ea & 127u) <= 123u &&
                               !sysutil_store_slow_gate(buf_ea))) {
                const uint32_t w = ps3_bswap32(0x55736572u); /* "User" */
                uint8_t* p = vm_base + buf_ea;
                memcpy(p, &w, sizeof(w));
                p[4] = 0u;
            } else {
                sysutil_write_username_slow(buf_ea);
            }
        } else {
            sysutil_write_param_string(buf_ea, bufsize, "User",
                                       (u32)(sizeof("User") - 1));
        }
        break;
    default:
        sysutil_log_unknown_param_str(id);
        vm_write8(buf_ea, 0);
        break;
    }

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * BGM playback control
 * -----------------------------------------------------------------------*/

s32 cellSysutilEnableBgmPlayback(void)
{
    printf("[cellSysutil] EnableBgmPlayback()\n");
    s_bgm_enabled = 1;
    return CELL_OK;
}

s32 cellSysutilDisableBgmPlayback(void)
{
    printf("[cellSysutil] DisableBgmPlayback()\n");
    s_bgm_enabled = 0;
    s_bgm_status = CELL_SYSUTIL_BGMPLAYBACK_STATUS_STOP;
    return CELL_OK;
}

static SYSUTIL_NOINLINE void sysutil_bgm_status_unaligned(u32 ea, u32 status)
{
    vm_write32(ea, (uint32_t)(uint8_t)status << 24);
    for (uint32_t o = 4; o < 0x28; o += 4)
        vm_write32(ea + o, 0);
}

static SYSUTIL_NOINLINE SYSUTIL_COLD void sysutil_bgm_status_aligned_slow(u32 ea, u32 status)
{
    vm_write64(ea, (uint64_t)(uint8_t)status << 56);
    for (uint32_t o = 8; o < 0x28; o += 8)
        vm_write64(ea + o, 0);
}

s32 cellSysutilGetBgmPlaybackStatus(s32* status)
{
    /* `status` is a GUEST address (YDKJ's "FMOD BGM status query thread" passes its
     * own stack, e.g. 0xD011FF00) -- the old `*status = ...` dereferenced it as a
     * HOST pointer and segfaulted (same bug the GetSystemParamInt comment above
     * describes). It is also NOT an s32 out-param: the real API fills a
     * CellSysutilBgmPlaybackStatus (guest, big-endian):
     *   +0x00 u8  playerState        +0x01 u8 reserved[7]
     *   +0x08 char contentId[16]     +0x18 u8 reserved2[8]
     *   +0x20 s32 currentFadeRatio   +0x24 u8 reserved3[4]     (0x28 bytes)
     */
    uint32_t out_ea = (uint32_t)(uintptr_t)status;
    if (!out_ea)
        return CELL_SYSUTIL_ERROR_VALUE;

    /* playerState is byte 0 (the MSB of the big-endian word at +0). */
    if (SYSUTIL_LIKELY((out_ea & 7u) == 0u)) {
        /* 40 bytes stay within one 128-byte line when the 8-aligned offset
         * is <= 88; one coherence/watch/reservation gate then covers all five
         * 64-bit stores. The slow path keeps the exact per-qword stores. */
        if (SYSUTIL_LIKELY((out_ea & 127u) <= 88u &&
                           !sysutil_store_slow_gate(out_ea))) {
            const uint64_t first = ps3_bswap64((uint64_t)(uint8_t)s_bgm_status << 56);
            const uint64_t zero = 0u;
            uint8_t* p = vm_base + out_ea;
            memcpy(p + 0u, &first, sizeof(first));
            memcpy(p + 8u, &zero, sizeof(zero));
            memcpy(p + 16u, &zero, sizeof(zero));
            memcpy(p + 24u, &zero, sizeof(zero));
            memcpy(p + 32u, &zero, sizeof(zero));
        } else {
            sysutil_bgm_status_aligned_slow(out_ea, (u32)(uint8_t)s_bgm_status);
        }
    } else {
        sysutil_bgm_status_unaligned(out_ea, (u32)(uint8_t)s_bgm_status);
    }
    return CELL_OK;
}

s32 cellSysutilSetBgmPlaybackExtraParam(void* param)
{
    (void)param;
    printf("[cellSysutil] SetBgmPlaybackExtraParam()\n");
    return CELL_OK;
}

s32 cellSysutilEnableBgmPlaybackEx(s32 param)
{
    (void)param;
    printf("[cellSysutil] EnableBgmPlaybackEx(%d)\n", param);
    s_bgm_enabled = 1;
    return CELL_OK;
}

s32 cellSysutilDisableBgmPlaybackEx(void)
{
    printf("[cellSysutil] DisableBgmPlaybackEx()\n");
    s_bgm_enabled = 0;
    s_bgm_status = CELL_SYSUTIL_BGMPLAYBACK_STATUS_STOP;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * System cache
 * -----------------------------------------------------------------------*/

SYSUTIL_NOSTACKPROTECTOR s32 cellSysCacheMount(char* param)
{
    /* The argument is a GUEST EA of CellSysCacheParam:
     *   +0x00 char cacheId[32]       (IN)
     *   +0x20 char getCachePath[136] (OUT)
     *   +0xA8 void* reserved
     * The old code strncpy'd through the raw EA as a host char* -> host AV
     * (LBP: write fault at 0xD00109F0, a guest thread-stack address). */
    uint32_t ea = (uint32_t)(uintptr_t)param;
    if (!ea)
        return CELL_EINVAL;

    char cache_id[33];
    memcpy(cache_id, vm_base + ea, 32);
    cache_id[32] = '\0';
    printf("[cellSysutil] SysCacheMount(id='%s')\n", cache_id);

    snprintf(s_cache_path, CELL_SYSCACHE_PATH_MAX, "/dev_hdd1/cache/%s", cache_id);
    size_t n = strlen(s_cache_path);
    if (n > 135) n = 135;
    memcpy(vm_base + ea + 0x20, s_cache_path, n);
    vm_base[ea + 0x20 + n] = '\0';
    s_cache_mounted = 1;

    return CELL_OK;   /* CELL_SYSCACHE_RET_OK_CLEARED */
}

s32 cellSysCacheClear(void)
{
    printf("[cellSysutil] SysCacheClear()\n");
    s_cache_mounted = 0;
    s_cache_path[0] = '\0';
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Disc game check
 * -----------------------------------------------------------------------*/

static int32_t s_disc_boot = -1;
static SYSUTIL_NOINLINE SYSUTIL_COLD int sysutil_disc_boot_init(void)
{
    const char* e = getenv("PS3_DISCGAME_BOOT");
    int v = e ? atoi(e) : 1;
    SYSUTIL_STORE_REL32(&s_disc_boot, v);
    return v;
}
static inline int sysutil_disc_boot_enabled(void)
{
    int v = SYSUTIL_LOAD_ACQ32(&s_disc_boot);
    if (SYSUTIL_UNLIKELY(v < 0)) v = sysutil_disc_boot_init();
    return v;
}

/* cellDiscGameGetBootDiscInfo(CellDiscGameSystemFileParam* getParam)
 *
 * ONE argument, not three. This was declared (u32* type, char* titleId, u32
 * size), so the adapter handed it whatever r4 and r5 happened to hold at the
 * call -- and it wrote a title-id string through r4. In GT5P r4 still holds an
 * unrelated global the guest loaded for the cellDiscGameRegisterDiscChangeCallback
 * call two instructions earlier, so every boot stamped a string into 0x01025510.
 *
 * The real shape is a single out-struct the caller pre-zeroes (this title zeroes
 * 0x20 bytes of it) whose first field is titleId[CELL_DISCGAME_SYSP_TITLEID_SIZE].
 * The return code is what carries disc-vs-HDD: CELL_OK means booted from disc,
 * CELL_DISCGAME_ERROR_NOT_DISCBOOT (0x8002BD02) means not -- GT5P branches on
 * exactly those two values and ignores everything else.
 */
s32 cellDiscGameGetBootDiscInfo(void* getParam)
{
    uint32_t ea = (uint32_t)(uintptr_t)getParam;
    printf("[cellSysutil] DiscGameGetBootDiscInfo(param=0x%08X)\n", ea);

    if (ea) {
        extern const char* cellGame_get_title_id(void);
        const char* tid = cellGame_get_title_id();
        if (!tid || !tid[0]) tid = "GAME00000";
        size_t n = strlen(tid);
        if (n > CELL_DISCGAME_SYSP_TITLEID_SIZE - 1)
            n = CELL_DISCGAME_SYSP_TITLEID_SIZE - 1;
        memcpy(vm_base + ea, tid, n);
        vm_base[ea + n] = '\0';
    }

    /* PS3_DISCGAME_BOOT=0 reports NOT_DISCBOOT instead, for a title that is
     * genuinely installed to HDD. Disc is the default because that is the tree
     * cellFs actually serves. */
    if (!sysutil_disc_boot_enabled()) {
        printf("[cellSysutil]   -> NOT_DISCBOOT\n");
        return (s32)CELL_DISCGAME_ERROR_NOT_DISCBOOT;
    }
    printf("[cellSysutil]   -> disc boot, titleId='%s'\n",
           (const char*)(vm_base + ea));
    return CELL_OK;
}

s32 cellDiscGameRegisterDiscChangeCallback(void (*callback)(void*), void* arg)
{
    printf("[cellSysutil] DiscGameRegisterDiscChangeCallback()\n");
    s_disc_change_cb = callback;
    s_disc_change_arg = arg;
    return CELL_OK;
}

s32 cellDiscGameUnregisterDiscChangeCallback(void)
{
    printf("[cellSysutil] DiscGameUnregisterDiscChangeCallback()\n");
    s_disc_change_cb = NULL;
    s_disc_change_arg = NULL;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Misc utilities
 * -----------------------------------------------------------------------*/

s32 cellSysutilGetLicenseArea(void)
{
    /* Return 'A' for America */
    return 'A';
}

s32 cellSysutilIsMeetingApp(void)
{
    return 0; /* Not a meeting app */
}
