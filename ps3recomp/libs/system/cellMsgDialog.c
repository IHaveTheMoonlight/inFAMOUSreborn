/*
 * ps3recomp - cellMsgDialog HLE implementation
 *
 * Prints dialog messages to stdout and queues callbacks for sysutil polling.
 * On Windows, ports may opt into the in-game D3D12 dialog overlay with
 * MSGDIALOG_NATIVE=1 (rsx_ui_overlay.c).  This supplies the firmware UI that a
 * static port does not otherwise have, while leaving automated/headless users
 * unchanged.  This file must NEVER open a blocking Windows MessageBox: an OS
 * prompt is invisible/uncontrollable in fullscreen and freezes the title.
 */

#include "cellMsgDialog.h"
#include "cellSysutil.h"
#include "ps3emu/guest_call.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "../../runtime/platform/win32_compat.h"   /* GetTickCount64 on POSIX too */
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_read/vm_write: guest EA -> host */

#ifdef _MSC_VER
#  include <windows.h>
#  include <intrin.h>
#  define DIALOG_NOINLINE __declspec(noinline)
#  define DIALOG_COLD     __declspec(noinline)
#  define DIALOG_LIKELY(x)   (x)
#  define DIALOG_UNLIKELY(x) (x)
#  define DIALOG_ALIGN64 __declspec(align(64))
static __forceinline int32_t dialog_load_acq32(const volatile int32_t* p) {
    int32_t v = *p;
    _ReadBarrier();
    return v;
}
static __forceinline void dialog_store_rel32(volatile int32_t* p, int32_t v) {
    _WriteBarrier();
    *p = v;
}
static __forceinline int32_t dialog_load_rlx32(const volatile int32_t* p) { return *p; }
static __forceinline void dialog_store_rlx32(volatile int32_t* p, int32_t v) { *p = v; }
#else
#  define DIALOG_NOINLINE __attribute__((noinline))
#  define DIALOG_COLD     __attribute__((noinline, cold))
#  define DIALOG_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define DIALOG_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define DIALOG_ALIGN64 __attribute__((aligned(64)))
static inline int32_t dialog_load_acq32(const volatile int32_t* p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
static inline void dialog_store_rel32(volatile int32_t* p, int32_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}
static inline int32_t dialog_load_rlx32(const volatile int32_t* p) {
    return __atomic_load_n(p, __ATOMIC_RELAXED);
}
static inline void dialog_store_rlx32(volatile int32_t* p, int32_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELAXED);
}
#endif
#if defined(__GNUC__) || defined(__clang__)
#  define DIALOG_UNUSED __attribute__((unused))
#else
#  define DIALOG_UNUSED
#endif

/* Keep monotonic-clock stack/timekeeping out of the hot tick/open frames.
 * The helper is only invoked when a deadline or overlay age is actually
 * needed, not on every dialog-open poll. */
static DIALOG_NOINLINE ULONGLONG dialog_now_ms(void)
{
    return GetTickCount64();
}

/* Pointer parameters here are GUEST addresses, and the dialog callback is a
 * guest OPD -- the HLE ABI adapter passes both straight through as guest
 * values. Printing msgString as a host char* faulted the moment Tokyo Jungle
 * opened its data-install prompt, and calling s_callback as a host function
 * pointer would jump into the middle of guest memory. */
extern uint8_t* vm_base;

static inline const char* guest_cstr(const void* p)
{
    uint32_t ea = (uint32_t)(uintptr_t)p;
    return (ea && vm_base) ? (const char*)(vm_base + ea) : NULL;
}

static DIALOG_NOINLINE void dialog_copy_str(char* dst, size_t cap, const char* src)
{
    if (!cap) return;
    const size_t max = cap - 1;
    size_t n = 0;
    while (n < max && src[n]) {
        dst[n] = src[n];
        n++;
    }
    dst[n] = '\0';
}

/* Do not run a completion before Open2 returns: games establish their
 * dialog wait state after opening, then consume the result on a sysutil poll. */
static inline s32 queue_dialog_callback(CellMsgDialogCallback cb, int32_t result,
                                        void* userdata)
{
    return cellSysutilQueueGuestCallback((u32)(uintptr_t)cb,
        (u64)(int64_t)result, (u64)(uintptr_t)userdata);
}

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

/* Kept on its own cache line: cellMsgDialog_tick() checks this single flag
 * on every sysutil poll and must exit with one atomic load when idle. */
static DIALOG_ALIGN64 int32_t s_dialog_open = 0;
static DIALOG_ALIGN64 CellMsgDialogCallback s_callback = NULL;
static void*                 s_userdata    = NULL;
static CellMsgDialogType     s_type        = 0;

static inline int dialog_is_open(void)
{
    return dialog_load_acq32(&s_dialog_open) != 0;
}

static inline void dialog_set_open(int open)
{
    dialog_store_rel32(&s_dialog_open, open ? 1 : 0);
}

/* Deadline for auto-dismissing a no-button dialog; 0 = not armed.
 *
 * A BUTTON_TYPE_NONE dialog waits for the title to take it down (see
 * cellMsgDialogOpen2), which is right for a progress notice the title closes
 * itself -- Virtua Fighter 5 Aborts its "Checking game data" notice when the
 * check finishes. It is wrong for the notice at the END of that check:
 * "Check complete." is a no-button dialog the title expects a PERSON to
 * dismiss, and with nobody there the title waits on it forever.
 *
 * Both arrive as type 0x01, so nothing in the type distinguishes them, and
 * guessing from the message text would be the same fragile trick the yes/no
 * answer already has to use. A grace period needs no guess: the title gets
 * first refusal on closing its own dialog, and only one it has left up beyond
 * the deadline is dismissed for it. MSGDIALOG_AUTODISMISS_MS tunes it; 0 waits
 * forever, which is the behaviour to pick if a title turns out to hold a
 * legitimate notice open longer than the default. */
static ULONGLONG s_nobutton_deadline = 0;

/* In-game dialog (libs/video/rsx_ui_overlay.c): with MSGDIALOG_NATIVE=1 an OK or YES/NO
 * dialog is drawn into the game's frame. Open2 returns at once (as on hardware), the title
 * keeps running and polling sysutil, and cellMsgDialog_tick queues the callback when the
 * player answers. uiov_dialog_poll() lets controller input be read from the sysutil poll as
 * well as the render thread, so a title that stops presenting frames while its modal dialog
 * is up still gets answered instead of freezing on the dimmed backdrop. */
extern int  uiov_dialog_available(void);
extern void uiov_dialog_open(const char* msg, int kind, int default_no);
extern int  uiov_dialog_result(void);
extern void uiov_dialog_close(void);
extern void uiov_dialog_poll(void);
extern int  uiov_dialog_was_drawn(void);
#ifdef _WIN32
static int  s_overlay = 0;               /* the open dialog is the in-game one */
static char s_overlay_msg[2048];
static ULONGLONG s_overlay_open_ms = 0;

static inline int dialog_overlay_active(void) { return s_overlay != 0; }
static DIALOG_COLD void dialog_close_overlay_active(void)
{
    uiov_dialog_close();
    s_overlay = 0;
}
#else
/* MSGDIALOG_NATIVE only selects the in-game overlay on Windows.  On POSIX
 * the overlay state is compile-time 0, so open/close/tick carry no overlay
 * branch or call at all. */
static inline int dialog_overlay_active(void) { return 0; }
static inline void dialog_close_overlay_active(void) { }
#endif

/* Shared Close/Abort teardown: both stop the dialog, drop any overlay and
 * queue the title callback with their respective button result. */
static DIALOG_NOINLINE s32 dialog_dismiss(s32 result)
{
    if (!dialog_is_open())
        return CELL_MSGDIALOG_ERROR_DIALOG_NOT_OPENED;

    dialog_set_open(0);
    s_nobutton_deadline = 0;
    if (dialog_overlay_active())
        dialog_close_overlay_active();

    if (s_callback) {
        CellMsgDialogCallback cb = s_callback;
        s_callback = NULL;
        return queue_dialog_callback(cb, result, s_userdata);
    }
    return CELL_OK;
}

static int32_t s_nobutton_grace_ms = -1;
static DIALOG_COLD unsigned nobutton_grace_ms_init(void)
{
    const char* e = getenv("MSGDIALOG_AUTODISMISS_MS");
    int ms = e ? atoi(e) : 2000;
    if (ms < 0) ms = 0;
    dialog_store_rlx32(&s_nobutton_grace_ms, ms);
    return (unsigned)ms;
}
static inline unsigned nobutton_grace_ms(void)
{
    int32_t ms = dialog_load_rlx32(&s_nobutton_grace_ms);
    if (DIALOG_UNLIKELY(ms < 0))
        return nobutton_grace_ms_init();
    return (unsigned)ms;
}


/* Progress bar state */
#define MAX_PROGRESS_BARS 2

typedef struct {
    u32  value;
    char message[256];
} ProgressBarState;

static ProgressBarState s_progress[MAX_PROGRESS_BARS];

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

/* All needles passed here are lowercase ASCII words.  OR-ing bit 5 folds
 * 'A'..'Z' onto 'a'..'z' and leaves lowercase letters and spaces unchanged;
 * bytes >= 0x80 keep the high bit and can never match an ASCII needle. */
static inline unsigned char ascii_fold(unsigned char c)
{
    return (unsigned char)(c | 0x20u);
}

static DIALOG_COLD void dialog_log_already_open(void)
{
    printf("[cellMsgDialog] WARNING: dialog already open, closing previous\n");
}

static DIALOG_NOINLINE int ascii_contains_ci(const char* msg, const char* needle, size_t n)
{
    if (!msg) return 0;
    if (!n) return msg[0] != '\0';
    const unsigned char first = (unsigned char)needle[0];
    for (const char* p = msg; *p; p++) {
        if (ascii_fold((unsigned char)*p) != first) continue;
        size_t i = 1;
        while (i < n && p[i] &&
               (unsigned char)ascii_fold((unsigned char)p[i]) == (unsigned char)needle[i])
            i++;
        if (i == n) return 1;
    }
    return 0;
}

/* Does this yes/no prompt offer to ABORT something the title is doing?
 * Case-insensitive substring match on the words a title uses for it. Only
 * consulted when MSGDIALOG_ANSWER is unset; the call site explains why the
 * dialog's own type field cannot answer this. */
static int msg_offers_to_abort(const char* msg)
{
    return ascii_contains_ci(msg, "cancel", 6) ||
           ascii_contains_ci(msg, "quit",   4) ||
           ascii_contains_ci(msg, "abort",  5);
}

/* inFamous asks this immediately before ListLoad2.  Blanket-YES used to save
 * the current world over the selected slot and then load those same bytes, so
 * Load appeared to do nothing even though the savedata callbacks and file I/O
 * all succeeded.  A headless runtime must preserve the slot the player chose. */
static int msg_offers_save_before_load(const char* msg)
{
    return ascii_contains_ci(msg, "save before loading", 19);
}

/* Cache MSGDIALOG_NATIVE once: 0 = off, non-zero = in-game overlay.  The old
 * "box" mode (a blocking Win32 MessageBox) is deliberately gone: an OS prompt
 * can end up hidden behind the fullscreen game and stalls the PPU thread. */
static int32_t s_native_dialog_mode = -1;
static DIALOG_COLD int native_dialog_mode_init(void)
{
    const char* e = getenv("MSGDIALOG_NATIVE");
    int mode = (!e || !e[0] || e[0] == '0') ? 0 : 1;
    dialog_store_rlx32(&s_native_dialog_mode, mode);
    return mode;
}
static DIALOG_UNUSED int native_dialog_mode(void)
{
    int32_t mode = dialog_load_rlx32(&s_native_dialog_mode);
    if (DIALOG_UNLIKELY(mode < 0))
        return native_dialog_mode_init();
    return (int)mode;
}

static DIALOG_UNUSED int native_dialogs_enabled(void)
{
#ifdef _WIN32
    return native_dialog_mode() != 0;
#else
    return 0;
#endif
}

static int32_t s_nobutton_waits = -1;
static DIALOG_COLD int nobutton_waits_init(void)
{
    int v = getenv("MSGDIALOG_NOBUTTON_WAITS") ? 1 : 0;
    dialog_store_rlx32(&s_nobutton_waits, v);
    return v;
}
static inline int nobutton_waits_enabled(void)
{
    int32_t v = dialog_load_rlx32(&s_nobutton_waits);
    if (DIALOG_UNLIKELY(v < 0))
        return nobutton_waits_init();
    return (int)v;
}

static int32_t s_dialog_answer_forced = -1;
static DIALOG_COLD int dialog_answer_forced_init(void)
{
    const char* e = getenv("MSGDIALOG_ANSWER");
    int forced;
    if      (e && (e[0] == 'n' || e[0] == 'N')) forced = 1;   /* always NO */
    else if (e && (e[0] == 'a' || e[0] == 'A')) forced = 2;   /* heuristic */
    else                                        forced = 0;   /* always YES (default) */
    dialog_store_rlx32(&s_dialog_answer_forced, forced);
    return forced;
}
static inline int dialog_answer_forced(void)
{
    int32_t forced = dialog_load_rlx32(&s_dialog_answer_forced);
    if (DIALOG_UNLIKELY(forced < 0))
        return dialog_answer_forced_init();
    return (int)forced;
}

/* Pick the answer a headless / auto-dismissed dialog reports.  Never opens an
 * OS prompt: the port's UI is the in-game overlay or nothing at all. */
static s32 auto_answer_dialog(CellMsgDialogType type, const char* msg)
{
    const u32 button_type = type & 0x00000030;

    if (button_type == CELL_MSGDIALOG_TYPE_BUTTON_TYPE_YESNO) {
        /* MSGDIALOG_ANSWER=no answers every yes/no prompt NO instead. The
         * auto-answer is a guess about what the title wants, and yes is not
         * always the boot-friendliest one: a "use game data?" prompt
         * answered yes sends the title down an install/cache path a port may
         * have nothing behind, where no just plays from disc. A knob costs
         * less than a rebuild to try the other branch. */
        /* MSGDIALOG_ANSWER=auto answers whichever button lets the title
         * CONTINUE -- NO for a prompt that offers to abort something, YES
         * otherwise:
         *
         *   "Do you want to use game data?"               -> YES
         *   "Are you sure you want to cancel checking the
         *    game data?"                                  -> NO
         *   "Do you want to cancel the load operation?"   -> NO
         *
         * That is what a person would answer, and it stops the runtime
         * cancelling a title's own work. It is NOT the default, and that is
         * a measurement rather than a preference.
         *
         * Virtua Fighter 5 asks the last two during its boot. Answered YES
         * it cancels its own game-data check and then its own load, which
         * sounds unambiguously bad -- but cancelling the check is how that
         * title gets ON with its boot here, and answering NO instead leaves
         * it reopening the check forever. Over five minutes, =auto executes
         * 0 draw groups; the default YES executes 12,829 and reaches
         * cellSaveDataFixedLoad2. So the destructive answer is currently
         * the one that works, which means something downstream of a
         * COMPLETED check is missing, and being right about the button is
         * worth less than the title booting until that is found.
         *
         * The dialog TYPE cannot decide this either way: both VF5 prompts
         * arrive as 0x11 with the default cursor on YES, because on
         * hardware the cursor only says where the highlight starts and a
         * person reads the sentence. So =auto keys on the text, English
         * words only, and a localised build falls through to YES. */
        const int forced = dialog_answer_forced();   /* 0 = force YES, 1 = force NO, 2 = auto */
        const int preserve_save = msg_offers_save_before_load(msg);
        /* preserve_save already forces NO and selects its own suffix, so the
         * abort-word scan is unnecessary on that path. */
        const int auto_no = (forced == 2 && !preserve_save)
                          ? msg_offers_to_abort(msg) : 0;
        int no_ = preserve_save || ((forced == 2) ? auto_no : forced);
        printf("[cellMsgDialog] Auto-responding: %s%s\n", no_ ? "NO" : "YES",
               preserve_save ? " (preserve selected save before load)" :
               (auto_no ? " (prompt offers to abort)" : ""));
        return no_ ? CELL_MSGDIALOG_BUTTON_NO : CELL_MSGDIALOG_BUTTON_YES;
    }
    if (button_type == CELL_MSGDIALOG_TYPE_BUTTON_TYPE_OK) {
        printf("[cellMsgDialog] Auto-responding: OK\n");
        return CELL_MSGDIALOG_BUTTON_OK;
    }
    printf("[cellMsgDialog] Auto-responding: NONE (no buttons)\n");
    return CELL_MSGDIALOG_BUTTON_NONE;
}

/* Open a dialog from a host-side string (Open2 resolves the guest EA first;
 * OpenErrorCode formats its own message). */
static s32 dialog_open_impl(CellMsgDialogType type, const char* msg,
                            CellMsgDialogCallback callback, void* userdata)
{
    if (!msg) msg = "";
    printf("[cellMsgDialog] Open(type=0x%08X, msg='%s')\n",
           type, msg);

    if (dialog_is_open())
        dialog_log_already_open();
    if (dialog_overlay_active())
        dialog_close_overlay_active();

    s_callback    = callback;
    s_userdata    = userdata;
    s_type        = type;
    s_nobutton_deadline = 0;
    memset(s_progress, 0, sizeof(s_progress));
    dialog_set_open(1);

    /* Print the message so developers can see it */
    if (msg[0]) {
        printf("========================================\n");
        printf("[DIALOG] %s\n", msg);
        printf("========================================\n");
    }

    /* Determine button type and auto-respond */
    u32 button_type = type & 0x00000030;
    int has_progress = (type & 0x0000F000) != 0;
    const int msg_empty = msg[0] == '\0';

    /* A BUTTON_TYPE_NONE dialog is an informational notice with no buttons: on
     * hardware it stays on screen until the TITLE takes it down with
     * cellMsgDialogClose/Abort, and only then does its callback fire. We used
     * to queue that callback immediately, which told the title its own notice
     * had already been dismissed.
     *
     * Virtua Fighter 5 shows what that costs. It puts up "Checking game data.
     * This may take several minutes" (type 0x01 -- SE_NORMAL, BUTTON_TYPE_NONE),
     * we instantly reported it closed, the title read that as the player
     * backing out and asked "Are you sure you want to cancel checking the game
     * data?", and on being told no it reopened the notice -- 26 times in a
     * 260-second boot, which is where the boot time was going.
     *
     * So a no-button dialog waits, exactly like the progress bar already did.
     * Close() still queues BUTTON_NONE and Abort() still queues BUTTON_ESCAPE,
     * so the title gets its callback -- when it asks for it. */
    /* OFF BY DEFAULT, and that is a deliberate retreat rather than a doubt
     * about the diagnosis. Holding the no-button dialog open is what hardware
     * does and it removes VF5's check loop completely (26 reopenings -> 1).
     * It then stalls the title HARDER than the bug did: it stops flipping
     * altogether at ~3,300 frames, where the old behaviour looped noisily but
     * still reached its logo sequence. Dismissing the leftover "Check
     * complete." after a grace period does not help, as NONE or as ESCAPE, and
     * neither does absorbing the title's own Close/Abort afterwards -- all
     * three were built and measured. So there is a third thing VF5 needs after
     * its game-data check that we do not do, and the loop was hiding it.
     *
     * Correct-but-hangs is worse than wrong-but-boots for a title people are
     * trying to run, so this waits behind MSGDIALOG_NOBUTTON_WAITS=1 until the
     * stall behind it is understood. */
    int stays_open = 1;
    if (!has_progress)
        stays_open = button_type == CELL_MSGDIALOG_TYPE_BUTTON_TYPE_NONE &&
                     !msg_empty && nobutton_waits_enabled();

    if (!stays_open) {
#ifdef _WIN32
        const int interactive = !msg_empty &&
            (button_type == CELL_MSGDIALOG_TYPE_BUTTON_TYPE_OK ||
             button_type == CELL_MSGDIALOG_TYPE_BUTTON_TYPE_YESNO);
        if (native_dialogs_enabled() && interactive && uiov_dialog_available()) {
            dialog_copy_str(s_overlay_msg, sizeof s_overlay_msg, msg);
            uiov_dialog_open(s_overlay_msg, button_type == CELL_MSGDIALOG_TYPE_BUTTON_TYPE_YESNO ? 2 : 1,
                             (type & CELL_MSGDIALOG_TYPE_DEFAULT_CURSOR_NO) ? 1 : 0);
            s_overlay = 1;
            s_overlay_open_ms = dialog_now_ms();
            printf("[cellMsgDialog] shown in-game; waiting for the player\n");
            return CELL_OK;                  /* s_dialog_open stays 1; the tick delivers the answer */
        }
#endif
        s32 result = auto_answer_dialog(type, msg);

        /* Close and queue the callback; never enter guest code here. */
        dialog_set_open(0);
        if (s_callback) {
            CellMsgDialogCallback cb = s_callback;
            s_callback = NULL;
            return queue_dialog_callback(cb, result, s_userdata);
        }
    } else {
        printf("[cellMsgDialog] %s dialog opened (waits for Close/Abort)\n",
               has_progress ? "Progress bar" : "No-button");
        const unsigned grace = has_progress ? 0u : nobutton_grace_ms();
        s_nobutton_deadline = grace ? dialog_now_ms() + grace : 0;
    }

    return CELL_OK;
}

s32 cellMsgDialogOpen2(CellMsgDialogType type, const char* msgString,
                        CellMsgDialogCallback callback, void* userdata,
                        void* extParam)
{
    (void)extParam;
    const char* msg = guest_cstr(msgString);
    return dialog_open_impl(type, msg ? msg : "", callback, userdata);
}

/* cellMsgDialogOpen -- the pre-3.40 entry point, identical arguments and
 * behaviour to Open2 (RPCS3 forwards it the same way). Registering only Open2
 * meant a title on the older API got the unresolved-NID default and then waited
 * forever for a callback that could never fire. Virtua Fighter 5 opens one
 * during boot and stops dead there. */
s32 cellMsgDialogOpen(CellMsgDialogType type, const char* msgString,
                      CellMsgDialogCallback callback, void* userdata,
                      void* extParam)
{
    return cellMsgDialogOpen2(type, msgString, callback, userdata, extParam);
}

/* cellMsgDialogOpenErrorCode -- the title's "show a system error" entry point.
 * Without this registration the NID dispatcher faked CELL_OK and never
 * delivered the callback, leaving the title (e.g. Load Game with no save data)
 * waiting forever behind a black transition overlay. Present the error as a
 * normal OK dialog so it is dismissable with Cross/A or Circle/B. */
s32 cellMsgDialogOpenErrorCode(u32 errorCode, CellMsgDialogCallback callback,
                               void* userdata, void* extParam)
{
    (void)extParam;
    char msg[160];
    snprintf(msg, sizeof msg,
             "An error has occurred.\n\nError code: 0x%08X", errorCode);
    printf("[cellMsgDialog] OpenErrorCode(0x%08X)\n", errorCode);
    CellMsgDialogType type = CELL_MSGDIALOG_TYPE_SE_TYPE_ERROR |
                             CELL_MSGDIALOG_TYPE_BUTTON_TYPE_OK |
                             CELL_MSGDIALOG_TYPE_BG_VISIBLE;
    return dialog_open_impl(type, msg, callback, userdata);
}

s32 cellMsgDialogClose(float delayMs)
{
    printf("[cellMsgDialog] Close(delay=%.1f ms)\n", delayMs);
    return dialog_dismiss(CELL_MSGDIALOG_BUTTON_NONE);
}

s32 cellMsgDialogAbort(void)
{
    printf("[cellMsgDialog] Abort()\n");
    return dialog_dismiss(CELL_MSGDIALOG_BUTTON_ESCAPE);
}

s32 cellMsgDialogProgressBarSetMsg(u32 progressBarIndex, const char* msgString)
{
    if (progressBarIndex >= MAX_PROGRESS_BARS)
        return CELL_MSGDIALOG_ERROR_PARAM;

    if (!dialog_is_open())
        return CELL_MSGDIALOG_ERROR_DIALOG_NOT_OPENED;

    if (msgString) {
        const char* gmsg = guest_cstr(msgString);
        if (gmsg)
            dialog_copy_str(s_progress[progressBarIndex].message,
                            sizeof(s_progress[progressBarIndex].message), gmsg);
        printf("[cellMsgDialog] ProgressBar[%u] msg='%s'\n",
               progressBarIndex, gmsg ? gmsg : "<null>");
    }

    return CELL_OK;
}

s32 cellMsgDialogProgressBarReset(u32 progressBarIndex)
{
    if (progressBarIndex >= MAX_PROGRESS_BARS)
        return CELL_MSGDIALOG_ERROR_PARAM;

    if (!dialog_is_open())
        return CELL_MSGDIALOG_ERROR_DIALOG_NOT_OPENED;

    ProgressBarState* pb = &s_progress[progressBarIndex];
    pb->value = 0;
    printf("[cellMsgDialog] ProgressBar[%u] reset to 0%%\n", progressBarIndex);

    return CELL_OK;
}

s32 cellMsgDialogProgressBarInc(u32 progressBarIndex, u32 delta)
{
    if (progressBarIndex >= MAX_PROGRESS_BARS)
        return CELL_MSGDIALOG_ERROR_PARAM;

    if (!dialog_is_open())
        return CELL_MSGDIALOG_ERROR_DIALOG_NOT_OPENED;

    ProgressBarState* pb = &s_progress[progressBarIndex];
    if (delta >= 100u - pb->value)
        pb->value = 100;
    else
        pb->value += delta;

    printf("[cellMsgDialog] ProgressBar[%u] = %u%%\n",
           progressBarIndex, pb->value);

    return CELL_OK;
}


/* Called from cellSysutilCheckCallback each time the title polls sysutil.
 * Dismisses a no-button dialog the title has left open past its grace period;
 * see s_nobutton_deadline for why this cannot be decided at open time. */
#ifdef _WIN32
static DIALOG_NOINLINE void cellMsgDialog_tick_overlay(void)
{
    /* Poll controller/keyboard here too: a title that stops presenting
     * frames while its modal dialog is up still pumps sysutil, so this is
     * what lets the player dismiss the dialog instead of freezing on the
     * dimmed backdrop. */
    uiov_dialog_poll();
    int r = uiov_dialog_result();
    if (!r && !uiov_dialog_was_drawn() &&
        dialog_now_ms() - s_overlay_open_ms > 2000) {
        /* The overlay never rendered (no font/renderer): auto-answer rather
         * than popping a blocking Windows MessageBox or stalling forever. */
        printf("[cellMsgDialog] overlay never drawn -> auto-answering\n");
        uiov_dialog_close();
        s_overlay = 0; dialog_set_open(0);
        s32 result = auto_answer_dialog(s_type, s_overlay_msg);
        if (s_callback) {
            CellMsgDialogCallback cb = s_callback;
            s_callback = NULL;
            queue_dialog_callback(cb, result, s_userdata);
        }
        return;
    }
    if (!r) return;
    uiov_dialog_close();
    s_overlay = 0; dialog_set_open(0);
    const u32 bt = s_type & 0x00000030;
    s32 result = (bt == CELL_MSGDIALOG_TYPE_BUTTON_TYPE_YESNO)
               ? (r == 2 ? CELL_MSGDIALOG_BUTTON_NO : CELL_MSGDIALOG_BUTTON_YES)
               : CELL_MSGDIALOG_BUTTON_OK;
    printf("[cellMsgDialog] in-game answer: %s\n",
           result == CELL_MSGDIALOG_BUTTON_YES ? "YES" : result == CELL_MSGDIALOG_BUTTON_NO ? "NO" : "OK");
    if (s_callback) {
        CellMsgDialogCallback cb = s_callback;
        s_callback = NULL;
        queue_dialog_callback(cb, result, s_userdata);
    }
}
#endif /* _WIN32 */

static DIALOG_NOINLINE void cellMsgDialog_tick_nobutton(void)
{
    if (dialog_now_ms() < s_nobutton_deadline) return;
    s_nobutton_deadline = 0;
    dialog_set_open(0);
    printf("[cellMsgDialog] no-button dialog auto-dismissed after %u ms\n",
           nobutton_grace_ms());
    if (s_callback) {
        CellMsgDialogCallback cb = s_callback;
        s_callback = NULL;
        queue_dialog_callback(cb, CELL_MSGDIALOG_BUTTON_NONE, s_userdata);
    }
}

void cellMsgDialog_tick(void)
{
    /* Relaxed is enough for the idle fast exit: if a concurrent open is not
     * observed yet, the next poll picks it up; the slow path rechecks with
     * acquire before touching dialog state. */
    if (DIALOG_LIKELY(dialog_load_rlx32(&s_dialog_open) == 0)) return;
    if (!dialog_is_open()) return;
    /* An open progress dialog with no overlay/deadline needs no work: stay
     * out of the slower helpers until there is something to advance. */
#ifdef _WIN32
    if (s_overlay) {
        cellMsgDialog_tick_overlay();
        return;
    }
#endif
    if (s_nobutton_deadline)
        cellMsgDialog_tick_nobutton();
}
