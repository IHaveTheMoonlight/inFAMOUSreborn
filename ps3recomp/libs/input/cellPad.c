/*
 * ps3recomp - cellPad HLE implementation
 *
 * Reads real gamepad input from the host and translates to PS3 pad format.
 *
 * Backend selection:
 *   - Windows default: XInput (no extra dependencies)
 *   - Everywhere else / if PS3RECOMP_PAD_USE_SDL2 is defined: SDL2 GameController
 *
 * Define PS3RECOMP_PAD_USE_SDL2 to force SDL2 backend on Windows.
 */

#include <time.h>
#include "cellPad.h"
#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../../runtime/platform/win32_compat.h"   /* GetTickCount64 on POSIX */
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_write*: guest EA -> host */
#ifdef PS3RECOMP_SDL3
#include "pad_sdl3.h"           /* PlayStation / Steam controllers through SDL3 (pad_sdl3.c) */
#endif
static volatile int s_kbm_enter_down = 0;       /* VK_RETURN currently held in focused window */

/* ---------------------------------------------------------------------------
 * Backend selection
 * -----------------------------------------------------------------------*/

#if defined(PS3RECOMP_PAD_USE_SDL2)
  #define PAD_BACKEND_SDL2  1
  #define PAD_BACKEND_XINPUT 0
#elif defined(_WIN32)
  #define PAD_BACKEND_SDL2  0
  #define PAD_BACKEND_XINPUT 1
#else
  #define PAD_BACKEND_SDL2  1
  #define PAD_BACKEND_XINPUT 0
#endif

#if PAD_BACKEND_XINPUT
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <xinput.h>
  #if defined(_MSC_VER)
    #pragma comment(lib, "xinput.lib")
  #endif
#endif

#if PAD_BACKEND_SDL2
  #include <SDL2/SDL.h>
#endif

#if defined(_MSC_VER)
  #define PAD_ALIGN64  __declspec(align(64))
  #define PAD_NOINLINE __declspec(noinline)
  #define PAD_FORCEINLINE __forceinline
  #define PAD_LIKELY(x)   (x)
  #define PAD_UNLIKELY(x) (x)
#elif defined(__GNUC__) || defined(__clang__)
  #define PAD_ALIGN64  __attribute__((aligned(64)))
  #define PAD_NOINLINE __attribute__((noinline))
  #define PAD_FORCEINLINE inline __attribute__((always_inline))
  #define PAD_LIKELY(x)   __builtin_expect(!!(x), 1)
  #define PAD_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
  #define PAD_ALIGN64
  #define PAD_NOINLINE
  #define PAD_FORCEINLINE inline
  #define PAD_LIKELY(x)   (x)
  #define PAD_UNLIKELY(x) (x)
#endif

#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
  #include <arm_neon.h>
  #define PAD_NEON 1
#elif (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX2__)
  #include <immintrin.h>
  #define PAD_AVX2  1
  #define PAD_SSSE3 1
#elif (defined(_M_X64) || defined(__x86_64__)) && defined(__SSE4_1__)
  #include <smmintrin.h>
  #define PAD_SSSE3 1
#elif (defined(_M_X64) || defined(__x86_64__)) && defined(__SSSE3__)
  #include <tmmintrin.h>
  #define PAD_SSSE3 1
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
  #include <emmintrin.h>
  #define PAD_SSE2 1
#endif

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

#define PAD_MAX_HOST_PORTS  4  /* XInput supports max 4; SDL may support more */

typedef struct {
    int  connected;
    u16  buttons;           /* CELL_PAD_CTRL_* bitmask */
    u8   analog_lx;         /* 0-255, center=128 */
    u8   analog_ly;
    u8   analog_rx;
    u8   analog_ry;
    u8   trigger_l2;        /* 0-255 */
    u8   trigger_r2;        /* 0-255 */
    /* Pressure-sensitive face buttons (0-255) */
    u8   press_right;
    u8   press_left;
    u8   press_up;
    u8   press_down;
    u8   press_triangle;
    u8   press_circle;
    u8   press_cross;
    u8   press_square;
    u8   press_l1;
    u8   press_r1;
} PadHostState;

/* Read-mostly pad configuration (isolated from poll-thread writer lines). */
PAD_ALIGN64 static int  s_pad_initialized = 0;
static u32              s_max_connect = 0;
static u32              s_port_setting[CELL_PAD_MAX_PORT_NUM];

/* Written by host poll thread (~250 Hz), read by main PPU thread. */
PAD_ALIGN64 static PadHostState s_host_state[PAD_MAX_HOST_PORTS];

/* Optional title-owned filter.  The generic runtime only exposes the completed
 * host-endian pad packet; a port can install a filter without teaching the
 * shared input backend about game-specific controls.  Called before pressure
 * words are derived so injected digital buttons receive matching pressure. */
void (*g_pad_filter)(u32 port, u16* buttons, s32 len) = NULL;
/* Per-port "a report has arrived since your last read" flag; see cellPadGetData. */
PAD_ALIGN64 static int s_data_fresh[PAD_MAX_HOST_PORTS];
/* Press latch (2026-10-04): every button seen down by ANY host poll since the
 * guest's last delivered packet. A title that reads the pad once per frame at a
 * low frame rate (inFamous: ~4 reads/s at 4 fps) otherwise never sees a normal
 * key tap that starts and ends between two reads -- "Press Start" ignored. */
PAD_ALIGN64 static volatile long s_latch[PAD_MAX_HOST_PORTS];

/* Branchless digital button -> pressure-byte (0 or 255) fill.
 *
 * The ten pressure bytes are contiguous and only depend on the d-pad nibble,
 * the face-button nibble and the L1/R1 pair, so a few tiny shared LUTs replace
 * ten test/set/neg/store sequences with three small copies.  Byte arrays keep
 * the table endian-neutral on every host. */
static const u8 s_pad_press_dpad[16][4] = {
    { 0x00, 0x00, 0x00, 0x00 }, { 0x00, 0x00, 0xFF, 0x00 },
    { 0xFF, 0x00, 0x00, 0x00 }, { 0xFF, 0x00, 0xFF, 0x00 },
    { 0x00, 0x00, 0x00, 0xFF }, { 0x00, 0x00, 0xFF, 0xFF },
    { 0xFF, 0x00, 0x00, 0xFF }, { 0xFF, 0x00, 0xFF, 0xFF },
    { 0x00, 0xFF, 0x00, 0x00 }, { 0x00, 0xFF, 0xFF, 0x00 },
    { 0xFF, 0xFF, 0x00, 0x00 }, { 0xFF, 0xFF, 0xFF, 0x00 },
    { 0x00, 0xFF, 0x00, 0xFF }, { 0x00, 0xFF, 0xFF, 0xFF },
    { 0xFF, 0xFF, 0x00, 0xFF }, { 0xFF, 0xFF, 0xFF, 0xFF }
};
static const u8 s_pad_press_face[16][4] = {
    { 0x00, 0x00, 0x00, 0x00 }, { 0xFF, 0x00, 0x00, 0x00 },
    { 0x00, 0xFF, 0x00, 0x00 }, { 0xFF, 0xFF, 0x00, 0x00 },
    { 0x00, 0x00, 0xFF, 0x00 }, { 0xFF, 0x00, 0xFF, 0x00 },
    { 0x00, 0xFF, 0xFF, 0x00 }, { 0xFF, 0xFF, 0xFF, 0x00 },
    { 0x00, 0x00, 0x00, 0xFF }, { 0xFF, 0x00, 0x00, 0xFF },
    { 0x00, 0xFF, 0x00, 0xFF }, { 0xFF, 0xFF, 0x00, 0xFF },
    { 0x00, 0x00, 0xFF, 0xFF }, { 0xFF, 0x00, 0xFF, 0xFF },
    { 0x00, 0xFF, 0xFF, 0xFF }, { 0xFF, 0xFF, 0xFF, 0xFF }
};
static const u8 s_pad_press_shoulder[4][2] = {
    { 0x00, 0x00 }, { 0xFF, 0x00 }, { 0x00, 0xFF }, { 0xFF, 0xFF }
};

static inline void pad_fill_press_from_buttons(PadHostState* hs, u16 btns)
{
    if (!btns) {
        /* Zero the 10 contiguous pressure bytes (press_right .. press_r1). */
        memset(&hs->press_right, 0, 10);
        return;
    }
    memcpy(&hs->press_right, s_pad_press_dpad[(btns >> 4) & 0xFu], 4u);
    memcpy(&hs->press_triangle, s_pad_press_face[(btns >> 12) & 0xFu], 4u);
    memcpy(&hs->press_l1, s_pad_press_shoulder[(btns >> 10) & 0x3u], 2u);
}
#ifdef _WIN32
  #define PAD_LATCH_OR(p, v)      InterlockedOr(&s_latch[p], (long)(v))
  #define PAD_LATCH_TAKE(p)       ((u16)InterlockedExchange(&s_latch[p], 0))
  #define PAD_LATCH_CLEAR(p, m)   ((u16)InterlockedAnd(&s_latch[p], ~(long)(m)))
  #define PAD_LATCH_PEEK(p)       ((u16)s_latch[p])
  #define PAD_FRESH_LOAD(p)       (*(volatile int*)&s_data_fresh[p])
  #define PAD_FRESH_STORE(p, v)   (*(volatile int*)&s_data_fresh[p] = (v))
#else
  #define PAD_LATCH_OR(p, v)      __atomic_fetch_or(&s_latch[p], (long)(v), __ATOMIC_ACQ_REL)
  #define PAD_LATCH_TAKE(p)       ((u16)__atomic_exchange_n(&s_latch[p], 0, __ATOMIC_ACQ_REL))
  #define PAD_LATCH_CLEAR(p, m)   ((u16)__atomic_fetch_and(&s_latch[p], ~(long)(m), __ATOMIC_ACQ_REL))
  #define PAD_LATCH_PEEK(p)       ((u16)__atomic_load_n(&s_latch[p], __ATOMIC_RELAXED))
  #define PAD_FRESH_LOAD(p)       __atomic_load_n(&s_data_fresh[p], __ATOMIC_ACQUIRE)
  #define PAD_FRESH_STORE(p, v)   __atomic_store_n(&s_data_fresh[p], (v), __ATOMIC_RELEASE)
#endif

#if PAD_BACKEND_SDL2
static SDL_GameController* s_sdl_controllers[PAD_MAX_HOST_PORTS];
static int s_sdl_inited = 0;
#endif

/* v219 PAD_FILE stick hold (bench driver): lx, ly, rx, ry */
static unsigned char g_pf_stick[4] = {128, 128, 128, 128};
volatile unsigned g_pad_file_held = 0;   /* v219: PAD_FILE mask being held (rsx_ui_overlay.c dialogs/menu) */
static int g_pf_stick_on = 0;

/* ---------------------------------------------------------------------------
 * XInput backend
 * -----------------------------------------------------------------------*/

#if PAD_BACKEND_XINPUT

/* Deadzone for analog sticks (same as XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE) */
#define PAD_STICK_DEADZONE  7849
#define PAD_TRIGGER_THRESHOLD 30

static u8 pad_xinput_stick_to_u8(short raw, short deadzone)
{
    extern int blood_hybrid_pad_stick_to_u8(int, int, u8*);
    u8 b_out = 128;
    if (blood_hybrid_pad_stick_to_u8((int)raw, (int)deadzone, &b_out))
        return b_out;

    const int r = (int)raw;
    const int dz = (int)deadzone;
    if (PAD_LIKELY(dz == PAD_STICK_DEADZONE)) {
        /* Exact branchless multiply-shift for deadzone=7849 (range=24918):
         * 0 diffs across all 65,536 short inputs [-32768, 32767]. */
        const int ad = (r > 7849) ? (r - 7849) : ((r < -7849) ? (-r - 7849) : 0);
        const int q = (int)(((uint64_t)(uint32_t)ad * 21890234ull) >> 32);
        const int val = (r < 0) ? (128 - q) : (128 + q);
        return (u8)(val < 0 ? 0 : (val > 255 ? 255 : val));
    }
    if (dz >= 0 && dz < 32767) {
        const int d = (r > dz) ? (r - dz) : ((r < -dz) ? (r + dz) : 0);
        const int val = ((d * 127) / (32767 - dz)) + 128;
        return (u8)(val < 0 ? 0 : (val > 255 ? 255 : val));
    }

    float normalized;
    if (raw > deadzone)
        normalized = (float)(raw - deadzone) / (float)(32767 - deadzone);
    else if (raw < -deadzone)
        normalized = (float)(raw + deadzone) / (float)(32767 - deadzone);
    else
        normalized = 0.0f;

    /* Map -1.0..1.0 to 0..255 with center at 128 */
    int val = (int)(normalized * 127.0f) + 128;
    if (val < 0) val = 0;
    if (val > 255) val = 255;
    return (u8)val;
}

/* Branchless 48-byte (single cache line) nibble LUT for XInput -> PS3 buttons. */
static inline u16 pad_xinput_map_buttons(u16 w)
{
    if (!w) return 0;
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
    _Static_assert(XINPUT_GAMEPAD_DPAD_UP == 0x0001 && XINPUT_GAMEPAD_DPAD_DOWN == 0x0002 &&
                   XINPUT_GAMEPAD_DPAD_LEFT == 0x0004 && XINPUT_GAMEPAD_DPAD_RIGHT == 0x0008 &&
                   XINPUT_GAMEPAD_START == 0x0010 && XINPUT_GAMEPAD_BACK == 0x0020 &&
                   XINPUT_GAMEPAD_LEFT_THUMB == 0x0040 && XINPUT_GAMEPAD_RIGHT_THUMB == 0x0080 &&
                   XINPUT_GAMEPAD_LEFT_SHOULDER == 0x0100 && XINPUT_GAMEPAD_RIGHT_SHOULDER == 0x0200 &&
                   XINPUT_GAMEPAD_A == 0x1000 && XINPUT_GAMEPAD_B == 0x2000 &&
                   XINPUT_GAMEPAD_X == 0x4000 && XINPUT_GAMEPAD_Y == 0x8000,
                   "XInput button bit layout changed");
#endif
    static const u8 s_dpad[16] = {
        0x00, 0x10, 0x40, 0x50, 0x80, 0x90, 0xC0, 0xD0,
        0x20, 0x30, 0x60, 0x70, 0xA0, 0xB0, 0xE0, 0xF0
    };
    static const u8 s_sys[16] = {
        0x00, 0x08, 0x01, 0x09, 0x02, 0x0A, 0x03, 0x0B,
        0x04, 0x0C, 0x05, 0x0D, 0x06, 0x0E, 0x07, 0x0F
    };
    static const u8 s_face[16] = {
        0x00, 0x40, 0x20, 0x60, 0x80, 0xC0, 0xA0, 0xE0,
        0x10, 0x50, 0x30, 0x70, 0x90, 0xD0, 0xB0, 0xF0
    };
    return (u16)((u16)s_dpad[w & 0xFu] |
                 (u16)s_sys[(w >> 4) & 0xFu] |
                 (u16)((w & 0x0300u) << 2) |
                 (u16)((u16)s_face[(w >> 12) & 0xFu] << 8));
}

/* Keyboard fallback for port 0.
 *
 * The only backend here is XInput, so on a machine with no controller plugged
 * in a title gets a pad that is reported present and never presses anything --
 * it can be watched but not played. That is what The Simpsons Arcade Game hit:
 * it reached its attract loop and no input existed to start a game.
 *
 * Only fills in for port 0, only when XInput found nothing there, so a real
 * controller always wins and nothing changes for a port that has one. Keys are
 * read only while a window of THIS process is in the foreground, so typing in
 * another application does not drive the game. Set PAD_NO_KEYBOARD=1 to
 * disable it entirely.
 *
 * Arrows = d-pad, Z/X/A/S = cross/circle/square/triangle, Q/W = L1/R1,
 * 1/2 = L2/R2, Enter = START, Tab = SELECT. The left stick mirrors the d-pad
 * so a title that reads the stick instead is playable too. */

#ifdef _WIN32
/* High-resolution timestamp for the 1 ms win32k input snapshots below.
 * GetTickCount64 can tick every 15.6 ms, which would hold a cached key state
 * long enough to swallow a short tap; QPC stays user-mode and cheap. */
static int      s_pad_qpc_ready = 0;
static LONGLONG s_pad_qpc_per_ms = 1;
static LONGLONG pad_qpc_now(void)
{
    if (PAD_UNLIKELY(!s_pad_qpc_ready)) {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        const LONGLONG per_ms = f.QuadPart / 1000;
        s_pad_qpc_per_ms = per_ms > 0 ? per_ms : 1;
        s_pad_qpc_ready = 1;
    }
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return t.QuadPart;
}

static HWND pad_host_window_focused_hwnd_at(LONGLONG qpc)
{
    /* The guest polls ports 0..6 back-to-back. Cache the focus result for
     * <1 ms so tight repeats do not each cross into win32k, while an actual
     * focus change is still observed on the very next poll. */
    static LONGLONG s_cache_qpc = 0;
    static HWND     s_cache_hwnd = NULL;
    static int      s_cache_valid = 0;
    static HWND     s_fg_hwnd = NULL;
    static HWND     s_fg_result = NULL;
    static int      s_fg_valid = 0;

    if (s_cache_valid && qpc - s_cache_qpc < s_pad_qpc_per_ms)
        return s_cache_hwnd;

    HWND fg = GetForegroundWindow();
    HWND result = NULL;
    if (fg) {
        if (PAD_LIKELY(s_fg_valid && fg == s_fg_hwnd)) {
            result = s_fg_result;   /* same foreground HWND: skip pid/class queries */
        } else {
            DWORD pid = 0;
            GetWindowThreadProcessId(fg, &pid);
            if (pid == GetCurrentProcessId()) {
                /* Native Windows dialogs belong to this process, but must not capture the mouse. */
                char class_name[64];
                if (GetClassNameA(fg, class_name, (int)sizeof class_name) &&
                    lstrcmpA(class_name, "ps3recomp_d3d12") == 0)
                    result = fg;
            }
            if (result) {
                s_fg_hwnd = fg;
                s_fg_result = result;
                s_fg_valid = 1;
            } else {
                s_fg_valid = 0;
            }
        }
    } else {
        s_fg_valid = 0;
    }
    s_cache_qpc = qpc;
    s_cache_hwnd = result;
    s_cache_valid = 1;
    return result;
}

static HWND pad_host_window_focused_hwnd(void)
{
    return pad_host_window_focused_hwnd_at(pad_qpc_now());
}

static int pad_host_window_focused(void)
{
    return pad_host_window_focused_hwnd() != NULL;
}

/* v150 KEYBOARD + MOUSE (PAD_KBM, default 1; 0 = the old key map below).
 *   W/A/S/D = left stick (walk), hold Shift = run (full deflection)
 *   mouse   = right stick (camera), left click = R1 (shoot), right click = L1 (aim)
 *   Space = Cross (jump), F = Square, E = Triangle, C = Circle, R = R2, Q = L2,
 *   Ctrl = d-pad up (Precision), middle click = R3, V = L3, Enter = START, Tab = SELECT.
 *   On the map, mouse motion / WASD pan and the mouse wheel zooms.
 *   Hold Alt to free the mouse pointer. (Esc still closes the window.)
 * The pointer is hidden and re-centred while the game window has focus; mouse motion becomes a
 * right-stick deflection that decays over ~30 ms, with a small offset past the game's stick dead zone.
 * Tuning: PAD_MOUSE_SENS (default 6), PAD_MOUSE_INVERT_Y=1, PAD_MOUSE_DZ (default 22),
 * PAD_KBM_WALK (walk deflection 0..127, default 64). Merged into port 0 when a controller is present. */
static int pad_kbm_on(void);
static int pad_envi(const char* n, int d);
/* v193: which device the player used last -- read by the renderer to show keyboard/mouse or controller button
 * prompts (rsx_d3d12_backend.c KBM GLYPHS). 1 = keyboard/mouse, 0 = controller, -1 = nothing yet. */
volatile int g_input_kbm = -1;
static PAD_NOINLINE void pad_note_device_log(int kbm)
{
    static int n = 0;
    if (n < 40 && n++ < 40) {
        printf("[cellPad] v193 input device -> %s (button prompts follow)\n",
               kbm ? "keyboard/mouse" : "controller");
        fflush(stdout);
    }
}
static void pad_note_device(int kbm)
{
    if (g_input_kbm != kbm) {
        g_input_kbm = kbm;
        pad_note_device_log(kbm);
    }
}
volatile int g_pad_mouse_captured = 0;   /* read by the D3D12 window proc (WM_SETCURSOR) */
/* v153 RAW MOUSE: the D3D12 window registers for WM_INPUT and adds the device's raw counts here (no Windows
 * pointer acceleration, no counts lost between GetCursorPos and SetCursorPos, no clamping at the screen edge
 * on a fast flick). Used instead of the cursor delta once the first raw packet arrives; PAD_RAWINPUT=0 = off. */
volatile long g_pad_raw_mdx = 0, g_pad_raw_mdy = 0, g_pad_raw_wheel = 0;
volatile int  g_pad_raw_ok = 0;
/* v151 DIRECT MOUSE (PAD_MOUSE_DIRECT, default 1): v150 fed the mouse through the right-stick BYTES, so the game's
 * dead zone, response curve and the stick's full-deflection speed limit applied ("feels like a controller").
 * Now the poll thread only accumulates raw pixel deltas; once per game frame the lifted pad update
 * (func_00152EFC, right after func_001523C0 converts the right stick -- hook at lr 0x153968) calls
 * ps3_pad_mouse_inject(), which writes the stick FLOATS the camera reads (ctrl+0x10 x, +0x14 y [+ = up],
 * +0x18 / +0x1F4 magnitude) from mouse VELOCITY (pixels per second), linear, no dead zone, and allowed past 1.0
 * (PAD_MOUSE_MAX, default 4) so fast flicks turn faster than a stick can. PAD_MOUSE_SPEED = pixels/s that equal
 * a full stick (default 600; lower = faster). Controller right stick still works when the mouse is still. */
static volatile int s_pad_xinput_merged = 0;   /* v165 diag: a controller owns port 0 (keys/mouse merged) */
static volatile long s_mdx = 0, s_mdy = 0;   /* accumulated pixels since the last game frame */
/* v152: the game's stick getter (func_00152240) squares the stick (out = v*|v|), so v151's linear velocity turned
 * slow moves into almost nothing and fast ones into a lot ("has to catch up"). We now write sign(v)*sqrt(|v|),
 * which the getter squares back to v: camera speed is linear in mouse speed. And the camera adds a damped spring
 * offset (camera obj +0x250 offset, +0x260 velocity, func_00073AB8 loc_00074190) that eases the view after a turn;
 * while the mouse is moving it is cleared every frame (ps3_pad_mouse_cam_spring) so the view stops where the mouse
 * stops. PAD_MOUSE_LINEAR=0 / PAD_MOUSE_NOSPRING=0 turn either off. */
static volatile unsigned long long s_mouse_active_ms = 0;
static volatile int s_pad_kbm_map_active = 0;
static int pad_mouse_direct(void)
{
    static int v = -1;
    if (v < 0) { const char* e = getenv("PAD_MOUSE_DIRECT"); v = (e && *e == '0') ? 0 : 1; }
    return v;
}
/* v236 MOUSE -> LEFT STICK WHEN NOTHING READS THE RIGHT STICK (PAD_MOUSE_LSTICK, default 1; 0 = off).
 * The Sasha boss "struggle" (GrappleGame: "Use the left stick to aim at the target, press X repeatedly") aims with the
 * LEFT stick only and the camera is scripted, so the mouse did nothing and WASD (8 digital directions at full or walk
 * deflection) could not hold the reticle on the target. Detection is generic, no struggle-specific address: the game
 * reads the right stick only through func_00152240(ctrl, which=1, ..) from its two camera updates (lr 0x73FEC =
 * third-person camera, only when the stick is deflected; lr 0x856F0 = per-stick "control kind" camera). Hand patches
 * there call ps3_pad_rstick_read(). When the mouse writes a clear right-stick deflection for PAD_MOUSE_LSTICK_FRAMES
 * (6) mouse frames in a row and no camera read it, the mouse also drives the LEFT stick floats (ctrl+0x04 x, +0x08 y
 * [+ = up], +0x0C / +0x19C magnitude; velocity like mouse look, |v| <= 1, x PAD_MOUSE_LSTICK_GAIN). The first camera
 * read of the right stick, 2 s without mouse motion, or the pause menu end it. WASD / a controller stick still win.
 * Log: [mouse-lstick] on enter / leave + read counts per site and the 0x856F0 control kinds seen. */
static volatile LONG s_rs_reads = 0, s_rs_n73 = 0, s_rs_n85 = 0;
static volatile LONG s_rs_kind[8];
static volatile int s_kbm_lstick_keys = 0;      /* WASD is moving the left stick this poll (pad_poll_kbm) */
void ps3_pad_rstick_read(u32 site, u32 which, u32 kind)
{
    if (!which) return;
    InterlockedIncrement(&s_rs_reads);
    if (site == 0x73FECu) InterlockedIncrement(&s_rs_n73);
    else { InterlockedIncrement(&s_rs_n85); InterlockedIncrement(&s_rs_kind[kind < 7u ? kind : 7u]); }
}
static PAD_NOINLINE void pad_lstick_init_log(int on, int need, float gain)
{
    printf("[mouse-lstick] v236 mouse drives the left stick when no camera reads the right stick: %s (frames %d, gain %.2f)\n",
           on ? "ON" : "off", need, gain);
    fflush(stdout);
}
static PAD_NOINLINE void pad_lstick_log(const char* what)
{
    static int s_nlog = 0;
    if (s_nlog < 60) {
        s_nlog++;
        printf("[mouse-lstick] v236 %s | right-stick reads: 3rd-person cam %ld, kind cam %ld (kinds 0:%ld 1:%ld 2:%ld 3:%ld 4:%ld)\n", what,
               (long)s_rs_n73, (long)s_rs_n85, (long)s_rs_kind[0], (long)s_rs_kind[1],
               (long)s_rs_kind[2], (long)s_rs_kind[3], (long)s_rs_kind[4]);
        fflush(stdout);
    }
}
static void pad_mouse_lstick(u32 ctrl, long dx, long dy, double dt, int captured)
{
    static int on = -1, need = 6; static float gain = 1.0f, spd = 450.0f;
    if (on < 0) { on = pad_envi("PAD_MOUSE_LSTICK", 1); need = pad_envi("PAD_MOUSE_LSTICK_FRAMES", 6); if (need < 2) need = 2;
                  const char* e = getenv("PAD_MOUSE_LSTICK_GAIN"); if (e && *e) gain = (float)atof(e); if (gain <= 0.0f) gain = 1.0f;
                  e = getenv("PAD_MOUSE_SPEED"); if (e && *e) spd = (float)atof(e); if (spd < 10.0f) spd = 10.0f;
                  pad_lstick_init_log(on, need, gain); }
    if (!on) return;
    static LONG s_judge = -1;          /* s_rs_reads right after the last clear mouse frame, -1 = nothing to judge */
    static int s_unread = 0, s_active = 0;
    static float s_lx = 0.0f, s_ly = 0.0f;
    static unsigned long long s_last_move = 0;
    extern int (*volatile g_uiov_paused_fn)(void);
    const unsigned long long now = GetTickCount64();
    const int paused = g_uiov_paused_fn ? g_uiov_paused_fn() : 0;
    const int moved = captured && (dx || dy);
    const LONG reads = s_rs_reads;
#define LSTICK_LOG(what) pad_lstick_log(what)
    if (s_judge >= 0 && reads != s_judge) {            /* a camera consumed the right stick since the last mouse frame */
        if (s_active) LSTICK_LOG("off (a camera reads the right stick again)");
        s_active = 0; s_unread = 0; s_judge = -1;
    }
    if (paused || !captured) { if (s_active) LSTICK_LOG(paused ? "off (paused)" : "off (mouse released)");
                               s_active = 0; s_unread = 0; s_judge = -1; s_lx = s_ly = 0.0f; return; }
    float tx = 0.0f, ty = 0.0f;
    if (moved) {
        s_last_move = now;
        tx = (float)((double)dx / dt) / spd;
        ty = -(float)((double)dy / dt) / spd;           /* mouse up -> stick up (+) */
        if (s_judge >= 0 && !s_active && ++s_unread >= need) { s_active = 1; s_lx = s_ly = 0.0f; LSTICK_LOG("ON (mouse moves, nothing reads the right stick)"); }
        /* judge only clear deflections (the 3rd-person camera skips its read below a small magnitude) */
        s_judge = (sqrtf(tx * tx + ty * ty) >= 0.25f) ? reads : -1;
        if (s_judge < 0 && !s_active) s_unread = 0;
    } else if (s_active && now - s_last_move > 2000) {
        LSTICK_LOG("off (mouse idle 2 s)"); s_active = 0; s_unread = 0; s_judge = -1;
    }
    if (!s_active) return;
    /* light smoothing so frames without a mouse packet do not drop the stick to zero */
    s_lx = s_lx * 0.35f + tx * gain * 0.65f;
    s_ly = s_ly * 0.35f + ty * gain * 0.65f;
    float m = sqrtf(s_lx * s_lx + s_ly * s_ly);
    if (m > 1.0f) { s_lx /= m; s_ly /= m; m = 1.0f; }
    if (m < 0.002f) { s_lx = s_ly = 0.0f; return; }    /* still: leave the converted stick (controller) alone */
    if (s_kbm_lstick_keys) return;                     /* WASD wins */
    { union { u32 u; float f; } cx; cx.u = vm_read32(ctrl + 0x0C);
      if (cx.f > 0.2f) return; }                       /* a controller stick is already deflected: it wins */
    union { float f; u32 u; } ux, uy, um;
    ux.f = s_lx; uy.f = s_ly; um.f = m;
    vm_write32(ctrl + 0x04, ux.u);
    vm_write32(ctrl + 0x08, uy.u);
    vm_write32(ctrl + 0x0C, um.u);
    vm_write32(ctrl + 0x19C, um.u);
#undef LSTICK_LOG
}
static PAD_NOINLINE void pad_mouse_look_init_log(float speed, float max_speed)
{
    printf("[cellPad] v151 direct mouse look: full stick = %.0f px/s, cap %.1f\n", speed, max_speed);
    fflush(stdout);
}
static PAD_NOINLINE void pad_mouse_diag(u32 ctrl, long dx, long dy, float x, float y)
{
    /* v165 MOUSEDIAG (default on, rate-limited): what the stick conversion left in the floats, what the mouse
     * writes, the game's look-invert flags ([[toc-0x7DC0]-0x7FB4]+0xB0 x / +0xB1 y, read by func_00152240) and
     * whether a controller is merged into port 0 -- for the 'mouse inverted after using the gamepad' report. */
    static unsigned long long s_mt = 0;
    static int s_n = 0, s_inv_prev = -1;
    const u32 pool = vm_read32(0x0078BFC0u - 0x7DC0u), g = pool ? vm_read32(pool - 0x7FB4u) : 0;
    const int inv = g ? (int)((vm_read8(g + 0xB0) ? 1 : 0) | (vm_read8(g + 0xB1) ? 2 : 0)) : -1;
    union { u32 u; float f; } px, py; px.u = vm_read32(ctrl + 0x10); py.u = vm_read32(ctrl + 0x14);
    const unsigned long long now = GetTickCount64();
    if (inv != s_inv_prev) {
        printf("[mousediag] game look-invert flags now x=%d y=%d (was %d)\n",
               inv & 1, (inv >> 1) & 1, s_inv_prev);
        fflush(stdout);
        s_inv_prev = inv;
    }
    if (now - s_mt >= 250 && s_n < 400) {
        s_mt = now; s_n++;
        printf("[mousediag] dx %ld dy %ld -> write x %.3f y %.3f | stick conv x %.3f y %.3f | pad bytes rx %u ry %u | ctrl merged %d | inv x%d y%d | raw %d\n",
               dx, dy, x, y, px.f, py.f, (unsigned)s_host_state[0].analog_rx, (unsigned)s_host_state[0].analog_ry,
               s_pad_xinput_merged, inv & 1, (inv >> 1) & 1, g_pad_raw_ok);
        fflush(stdout);
    }
}
void ps3_pad_mouse_inject(u32 ctrl)
{
    if (!pad_kbm_on() || !pad_mouse_direct() || !ctrl) return;
    if (s_pad_kbm_map_active) {
        InterlockedExchange(&s_mdx, 0);
        InterlockedExchange(&s_mdy, 0);
        return;                         /* map consumes the mouse as the left stick */
    }
    if (vm_read32(ctrl + 0x20) != 0) return;               /* pad port 0 only */
    static LARGE_INTEGER s_f, s_t0; LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    if (!s_f.QuadPart) { QueryPerformanceFrequency(&s_f); s_t0 = t; return; }
    double dt = (double)(t.QuadPart - s_t0.QuadPart) / (double)s_f.QuadPart;
    s_t0 = t;
    const long dx = InterlockedExchange(&s_mdx, 0), dy = InterlockedExchange(&s_mdy, 0);
    pad_mouse_lstick(ctrl, dx, dy, dt < 0.004 ? 0.004 : (dt > 0.1 ? 0.1 : dt), g_pad_mouse_captured);   /* v236 */
    if (!g_pad_mouse_captured || (dx == 0 && dy == 0)) return;
    if (dt < 0.004) dt = 0.004;
    if (dt > 0.1) dt = 0.1;
    static float s_speed = -1.0f, s_max = 8.0f; static int s_inv = 0;
    { extern volatile int g_ui_mouse_speed; if (g_ui_mouse_speed > 0 && s_speed > 0.0f) s_speed = (float)g_ui_mouse_speed; }   /* v194 */
    if (s_speed < 0.0f) { const char* e = getenv("PAD_MOUSE_SPEED"); s_speed = e ? (float)atof(e) : 450.0f; if (s_speed < 10.0f) s_speed = 10.0f;
                          e = getenv("PAD_MOUSE_MAX"); if (e) s_max = (float)atof(e); if (s_max < 1.0f) s_max = 1.0f;
                          s_inv = pad_envi("PAD_MOUSE_INVERT_Y", 0);
                          pad_mouse_look_init_log(s_speed, s_max); }
    float x = (float)((double)dx / dt) / s_speed;
    float y = -(float)((double)dy / dt) / s_speed;             /* mouse down -> look down (stick y + = up) */
    if (s_inv) y = -y;
    float m = sqrtf(x * x + y * y);
    if (m > s_max) { x *= s_max / m; y *= s_max / m; m = s_max; }
    s_mouse_active_ms = GetTickCount64();
    {
        static int s_lin = -1;
        if (s_lin < 0) s_lin = pad_envi("PAD_MOUSE_LINEAR", 1);
        if (s_lin) {                                           /* pre-compensate the getter's v*|v| */
            x = (x >= 0 ? 1.0f : -1.0f) * sqrtf(fabsf(x));
            y = (y >= 0 ? 1.0f : -1.0f) * sqrtf(fabsf(y));
            m = sqrtf(m);
        }
    }
    union { float f; u32 u; } cx, cy, cm;
    cx.f = x; cy.f = y; cm.f = m;
    { static int s_md = -1;
      if (s_md < 0) s_md = pad_envi("PAD_MOUSE_DIAG", 1);
      if (s_md) pad_mouse_diag(ctrl, dx, dy, x, y); }
    vm_write32(ctrl + 0x10, cx.u);
    vm_write32(ctrl + 0x14, cy.u);
    vm_write32(ctrl + 0x18, cm.u);
    vm_write32(ctrl + 0x1F4, cm.u);
}
/* v153 RAW TURN: the real cause of the "drift / has to catch up" feel. The camera (func_00073AB8) does not turn at
 * stick * rate: it keeps a turn VELOCITY (vr29 -> cam+0x1D0) and moves it toward stick * rate by at most a fixed
 * step per frame (func_00382AE8 = clamp the change's length), i.e. turn ACCELERATION -- the view speeds up after
 * the mouse starts and keeps sliding after it stops. While the mouse is driving the camera that clamp is skipped
 * (velocity = target every frame) and the stick axis snap (pure horizontal / vertical within a few degrees of an
 * axis, loc_00075CB0 / loc_00075D18) is off, so the view turns exactly with the mouse and stops with it.
 * Controller stick unchanged. PAD_MOUSE_RAWTURN=0 = off. */
static PAD_NOINLINE void pad_rawturn_log(int on)
{
    printf("[cellPad] v153 mouse raw turn (no turn acceleration / axis snap): %s\n", on ? "ON" : "off");
    fflush(stdout);
}
int ps3_pad_mouse_raw_turn(void)
{
    static int on = -1;
    if (on < 0) { on = pad_envi("PAD_MOUSE_RAWTURN", 1); pad_rawturn_log(on); }
    if (!on || !g_pad_mouse_captured || !pad_kbm_on() || !pad_mouse_direct()) return 0;
    return (GetTickCount64() - s_mouse_active_ms) < 400;
}
void ps3_pad_mouse_cam_spring(u32 cam)
{
    static int on = -1;
    if (on < 0) on = pad_envi("PAD_MOUSE_NOSPRING", 1);
    if (!on || !cam || !pad_kbm_on() || !pad_mouse_direct()) return;
    if (GetTickCount64() - s_mouse_active_ms > 120) return;    /* only while the mouse is turning the camera */
    for (u32 o = 0; o < 0x30; o += 4) vm_write32(cam + 0x240 + o, 0);   /* v153: + the 0x240 spring */
}
static PAD_NOINLINE void pad_kbm_init_log(int on)
{
    printf("[cellPad] v150 keyboard+mouse controls %s (PAD_KBM)\n", on ? "ON" : "off");
    fflush(stdout);
}
static int pad_kbm_on(void)
{
    static int v = -1;
    if (v < 0) { const char* e = getenv("PAD_KBM"); v = (e && *e == '0') ? 0 : 1;
                 pad_kbm_init_log(v); }
    return v;
}
static int pad_envi(const char* n, int d) { const char* e = getenv(n); return e && *e ? atoi(e) : d; }
static u8 pad_axis(float v)   /* v in -127..127 -> 0..255, 128 = centre */
{
    if (v > 127.0f) v = 127.0f;
    if (v < -127.0f) v = -127.0f;
    int r = 128 + (int)(v >= 0 ? v + 0.5f : v - 0.5f);
    if (r < 0) r = 0;
    if (r > 255) r = 255;
    return (u8)r;
}

/* Per-~1 ms win32k input snapshot for pad_poll_kbm: tight back-to-back polls
 * (ports 0..6, guest+host poll races) reuse the same key/cursor/client-rect
 * samples instead of repeating syscalls. New samples are taken as soon as the
 * QPC timestamp advances by 1 ms, so input stays responsive. */
static LONGLONG s_kbm_cache_qpc = 0;
static int      s_kbm_cache_valid = 0;
static u32      s_kbm_key_gen = 0;
/* One packed entry per VK: (snapshot generation << 1) | key-down. */
static u32      s_kbm_key_vk_cache[256];
static POINT    s_kbm_cursor_pos;
static int      s_kbm_cursor_ok = 0, s_kbm_cursor_valid = 0;
static RECT     s_kbm_client_rect;
static HWND     s_kbm_client_hwnd = NULL;
static int      s_kbm_client_ok = 0, s_kbm_client_valid = 0;

static inline int pad_kbm_kd(int vk)
{
    const unsigned idx = (unsigned)vk & 0xFFu;
    const u32 gen = s_kbm_key_gen;
    const u32 entry = s_kbm_key_vk_cache[idx];
    if ((entry >> 1) != gen) {
        const u32 next = (gen << 1) | (u32)((GetAsyncKeyState(vk) & 0x8000) != 0);
        s_kbm_key_vk_cache[idx] = next;
        return (int)(next & 1u);
    }
    return (int)(entry & 1u);
}

static int pad_kbm_cursor(POINT* p)
{
    if (!s_kbm_cursor_valid) {
        s_kbm_cursor_valid = 1;
        s_kbm_cursor_ok = GetCursorPos(&s_kbm_cursor_pos) ? 1 : 0;
    }
    if (!s_kbm_cursor_ok) return 0;
    *p = s_kbm_cursor_pos;
    return 1;
}

static int pad_kbm_client_rect(HWND fg, RECT* rc)
{
    if (!s_kbm_client_valid || s_kbm_client_hwnd != fg) {
        s_kbm_client_valid = 1;
        s_kbm_client_hwnd = fg;
        s_kbm_client_ok = GetClientRect(fg, &s_kbm_client_rect) ? 1 : 0;
    }
    if (!s_kbm_client_ok) return 0;
    *rc = s_kbm_client_rect;
    return 1;
}

static PAD_NOINLINE void pad_kbm_active_log(int merge)
{
    printf("[cellPad] v150 keyboard/mouse input active on port 0%s\n",
           merge ? " (merged with controller)" : "");
    fflush(stdout);
}
static PAD_NOINLINE void pad_kb_merge_log(u16 btns)
{
    printf("[cellPad] keyboard merged into XInput port 0 (first key 0x%04X)\n", btns);
    fflush(stdout);
}
static PAD_NOINLINE void pad_kb_fallback_log(void)
{
    printf("[cellPad] keyboard fallback active on port 0 (no XInput device)\n");
    fflush(stdout);
}

static void pad_poll_kbm(int merge)
{
    PadHostState* hs = &s_host_state[0];
    static float s_mx = 0.0f, s_my = 0.0f;
    static int s_sens = -1, s_inv = 0, s_dz = 0, s_walk = 0;
    if (s_sens < 0) { s_sens = pad_envi("PAD_MOUSE_SENS", 6); s_inv = pad_envi("PAD_MOUSE_INVERT_Y", 0);
                      s_dz = pad_envi("PAD_MOUSE_DZ", 22); s_walk = pad_envi("PAD_KBM_WALK", 64); }
    const unsigned long long input_now = GetTickCount64();
    const LONGLONG qpc_now = pad_qpc_now();
    if (!s_kbm_cache_valid || qpc_now - s_kbm_cache_qpc >= s_pad_qpc_per_ms) {
        s_kbm_cache_qpc = qpc_now;
        s_kbm_cache_valid = 1;
        s_kbm_key_gen = (s_kbm_key_gen + 1u) & 0x7FFFFFFFu;
        if (PAD_UNLIKELY(s_kbm_key_gen == 0)) {
            memset(s_kbm_key_vk_cache, 0, sizeof s_kbm_key_vk_cache);
            s_kbm_key_gen = 1;
        }
        s_kbm_cursor_valid = 0;
        s_kbm_client_valid = 0;
    }
    HWND fg = pad_host_window_focused_hwnd_at(qpc_now);
    /* Idle raw-input accumulators are already zero: skip the locked exchange
     * in that common case (a concurrent add simply lands in the next poll). */
    const long raw_dx_v = g_pad_raw_mdx, raw_dy_v = g_pad_raw_mdy, raw_wheel_v = g_pad_raw_wheel;
    const long raw_dx = raw_dx_v ? InterlockedExchange(&g_pad_raw_mdx, 0) : 0;
    const long raw_dy = raw_dy_v ? InterlockedExchange(&g_pad_raw_mdy, 0) : 0;
    const long raw_wheel = raw_wheel_v ? InterlockedExchange(&g_pad_raw_wheel, 0) : 0;
    if (!fg) {
        s_pad_kbm_map_active = 0;
        s_kbm_enter_down = 0;
        g_pad_mouse_captured = 0;
        s_mx = s_my = 0.0f;
        if (!merge) {
            hs->buttons = 0;
            hs->analog_lx = hs->analog_ly = 128;
            hs->analog_rx = hs->analog_ry = 128;
            hs->trigger_l2 = hs->trigger_r2 = 0;
            hs->connected = 1;
        }
        return;
    }
#define KD(vk) pad_kbm_kd(vk)
    /* Keys queried more than once per poll (or always mapped) are sampled first. */
    const int k_esc  = KD(VK_ESCAPE);
    const int k_tab  = KD(VK_TAB);
    const int k_c    = KD('C');
    const int k_lmb  = KD(VK_LBUTTON);
    const int k_rmb  = KD(VK_RBUTTON);
    const int k_mmb  = KD(VK_MBUTTON);
    /* v155 MENU MODE: Esc = Start (opens/closes the pause menu) and frees the mouse pointer (visible, not
     * recentred, mouse buttons not mapped) until Esc again or a left click in the game window. */
    static int s_menu_free = 0, s_esc_prev = 0, s_lmb_block = 0;
    {
        extern volatile int g_uiov_menu_open;   /* v194: Esc belongs to the settings menu while it is open */
        if (k_esc && !s_esc_prev && !g_uiov_menu_open) s_menu_free = !s_menu_free;
        s_esc_prev = k_esc;
        if (s_menu_free && k_lmb) {
            POINT cp; RECT cr;
            if (pad_kbm_cursor(&cp) && ScreenToClient(fg, &cp) && pad_kbm_client_rect(fg, &cr) &&
                cp.x >= 0 && cp.y >= 0 && cp.x < cr.right && cp.y < cr.bottom) {
                s_menu_free = 0; s_lmb_block = 1;   /* the recapturing click is not a shot */
            }
        }
        if (s_lmb_block && !k_lmb) s_lmb_block = 0;
    }
    /* v196 MENU KEYS: while the game is paused (pause menu and its pages; g_uiov_paused_fn = stubs.cpp probe)
     * W/A/S/D = d-pad, Enter = Cross, Backspace = Circle. Decided per key press: a key already held when the
     * pause started keeps its old meaning until released (Enter that opened the menu does not select Powers,
     * W held while running does not scroll the list). Esc stays Start (close the pause menu). */
    extern int (*volatile g_uiov_paused_fn)(void);
    static int s_mk_mode[5];   /* W A S D Enter: 0 up, 1 game/map meaning, 2 menu meaning */
    const int paused_now = g_uiov_paused_fn ? g_uiov_paused_fn() : 0;

    /* Restore mouse-look when leaving the pause menu, even if the
     * closing Esc press was missed while a native dialog had focus. */
    static int s_was_paused = 0;
    if (s_was_paused && !paused_now)
        s_menu_free = 0;
    s_was_paused = paused_now;
    /* Tab opens the world map. The pause probe takes 300 ms to notice that simulation stopped, so retain a
     * short pending window after the key press. Circle/Esc and a second Tab close it immediately; if the game
     * never pauses, the pending state expires instead of hijacking normal mouse-look. */
    static int s_map_mode = 0, s_tab_prev = 0;
    static unsigned long long s_map_pending_until = 0;
    if (k_tab && !s_tab_prev) {
        s_map_mode = !s_map_mode;
        s_map_pending_until = s_map_mode ? input_now + 1500 : 0;
    }
    s_tab_prev = k_tab;
    if (s_map_mode && (k_c || k_esc || KD(VK_BACK))) s_map_mode = 0;
    if (s_map_mode && !paused_now && input_now >= s_map_pending_until) s_map_mode = 0;
    const int map_now = s_map_mode && (paused_now || input_now < s_map_pending_until);
    s_pad_kbm_map_active = map_now;
    static const int mk_vk[5] = { 'W', 'A', 'S', 'D', VK_RETURN };
    for (int i = 0; i < 5; i++) {
        if (!KD(mk_vk[i])) s_mk_mode[i] = 0;
        else if (!s_mk_mode[i]) s_mk_mode[i] = (paused_now && !map_now) ? 2 : 1;
    }
    s_kbm_enter_down = (s_mk_mode[4] != 0);
#define MK_GAME(i) (s_mk_mode[i] == 1)
#define MK_MENU(i) (s_mk_mode[i] == 2)
    u16 btns = 0;
    if (MK_MENU(0)) btns |= CELL_PAD_CTRL_UP;
    if (MK_MENU(1)) btns |= CELL_PAD_CTRL_LEFT;
    if (MK_MENU(2)) btns |= CELL_PAD_CTRL_DOWN;
    if (MK_MENU(3)) btns |= CELL_PAD_CTRL_RIGHT;
    if (MK_MENU(4)) btns |= CELL_PAD_CTRL_CROSS;
    if (paused_now && KD(VK_BACK)) btns |= CELL_PAD_CTRL_CIRCLE;
    if (KD(VK_CONTROL)) btns |= CELL_PAD_CTRL_UP;       /* Precision power/mode */
    if (paused_now && !map_now && KD(VK_UP)) btns |= CELL_PAD_CTRL_UP; /* menu navigation only */
    if (KD(VK_DOWN))    btns |= CELL_PAD_CTRL_DOWN;
    if (KD(VK_LEFT))    btns |= CELL_PAD_CTRL_LEFT;
    if (KD(VK_RIGHT))   btns |= CELL_PAD_CTRL_RIGHT;
    if (KD(VK_SPACE))   btns |= CELL_PAD_CTRL_CROSS;
    if (k_c)            btns |= CELL_PAD_CTRL_CIRCLE;
    if (KD('F'))        btns |= CELL_PAD_CTRL_SQUARE;
    if (KD('E'))        btns |= CELL_PAD_CTRL_TRIANGLE;
    if (!s_menu_free && k_rmb) btns |= CELL_PAD_CTRL_L1;
    if (!s_menu_free && !s_lmb_block && k_lmb) btns |= CELL_PAD_CTRL_R1;
    if (KD('Q'))        btns |= CELL_PAD_CTRL_L2;
    if (KD('R'))        btns |= CELL_PAD_CTRL_R2;
    if (KD('V'))        btns |= CELL_PAD_CTRL_L3;
    if (!s_menu_free && k_mmb) btns |= CELL_PAD_CTRL_R3;
    if (MK_GAME(4) || k_esc) btns |= CELL_PAD_CTRL_START;   /* v155: Esc = Start (pause) */
    if (k_tab)          btns |= CELL_PAD_CTRL_SELECT;
    /* left stick */
    float lx = 0.0f, ly = 0.0f;
    if (MK_GAME(1)) lx -= 1.0f;
    if (MK_GAME(3)) lx += 1.0f;
    if (MK_GAME(0)) ly -= 1.0f;   /* PS3: up = 0 */
    if (MK_GAME(2)) ly += 1.0f;
#undef MK_GAME
#undef MK_MENU
    const int keyboard_moving = (lx != 0.0f || ly != 0.0f);
    s_kbm_lstick_keys = keyboard_moving;   /* v236 */
    if (keyboard_moving) {
        const float mag = KD(VK_SHIFT) ? 127.0f : (float)s_walk;
        const float n = (lx != 0.0f && ly != 0.0f) ? 0.70710678f : 1.0f;
        lx *= mag * n; ly *= mag * n;
    }
    /* mouse -> right stick (never warps/locks the host cursor) */
    const int alt = KD(VK_MENU);
#undef KD
    static int   s_prev_valid = 0;
    static POINT s_prev_p = { 0, 0 };
    int have_mouse = 0;
    extern volatile int g_uiov_menu_open;   /* v194: settings menu open -> free the mouse pointer */
    const int direct = pad_mouse_direct();
    if (fg && !alt && !s_menu_free && !g_uiov_menu_open) {
        RECT rc;
        if (pad_kbm_client_rect(fg, &rc) && rc.right > 8 && rc.bottom > 8) {
            /* Raw device deltas do not need the cursor position; only fall back
             * to GetCursorPos for the legacy cursor-delta path. */
            const int use_raw = g_pad_raw_ok && direct;
            POINT p = { 0, 0 };
            if (use_raw || pad_kbm_cursor(&p)) {
                const long pdx = (use_raw || !s_prev_valid) ? 0 : (long)(p.x - s_prev_p.x);
                const long pdy = (use_raw || !s_prev_valid) ? 0 : (long)(p.y - s_prev_p.y);
                if (use_raw) {
                    s_prev_valid = 0;
                } else {
                    s_prev_p = p;
                    s_prev_valid = 1;
                }
                if (g_pad_mouse_captured && direct) {
                    if (map_now) {
                        const float dx = (float)(use_raw ? raw_dx : pdx);
                        const float dy = (float)(use_raw ? raw_dy : pdy);
                        s_mx = s_mx * 0.6f + dx * (float)s_sens;
                        s_my = s_my * 0.6f + (s_inv ? -dy : dy) * (float)s_sens;
                    } else if (use_raw) {   /* v153: raw device counts */
                        if (raw_dx) InterlockedExchangeAdd(&s_mdx, raw_dx);
                        if (raw_dy) InterlockedExchangeAdd(&s_mdy, raw_dy);
                        s_mx = s_my = 0.0f;
                    } else {
                        if (pdx) InterlockedExchangeAdd(&s_mdx, pdx);
                        if (pdy) InterlockedExchangeAdd(&s_mdy, pdy);
                        s_mx = s_my = 0.0f;
                    }
                } else if (g_pad_mouse_captured) {
                    const float dx = (float)pdx, dy = (float)pdy;
                    s_mx = s_mx * 0.6f + dx * (float)s_sens;
                    s_my = s_my * 0.6f + (s_inv ? -dy : dy) * (float)s_sens;
                } else { s_mx = s_my = 0.0f; }
                g_pad_mouse_captured = 1;
                have_mouse = 1;
            }
        }
    }
    if (!have_mouse) { g_pad_mouse_captured = 0; s_prev_valid = 0; s_mx = s_my = 0.0f; }
    float rx = 0.0f, ry = 0.0f;
    if (s_mx > 0.5f || s_mx < -0.5f) rx = (s_mx > 0 ? 1.0f : -1.0f) * (float)s_dz + s_mx;
    if (s_my > 0.5f || s_my < -0.5f) ry = (s_my > 0 ? 1.0f : -1.0f) * (float)s_dz + s_my;
    const int mouse_motion = (rx != 0.0f || ry != 0.0f);
    static float s_map_zoom = 0.0f;
    static unsigned long long s_map_zoom_until = 0;
    if (map_now && raw_wheel) {
        s_map_zoom = raw_wheel > 0 ? -127.0f : 127.0f;
        s_map_zoom_until = input_now + 100;
    }
    if (!map_now || input_now >= s_map_zoom_until) s_map_zoom = 0.0f;
    if (map_now) {
        if (mouse_motion) { lx = rx; ly = ry; }
        rx = 0.0f; ry = s_map_zoom;             /* wheel -> right-stick vertical zoom */
    }
    const int map_panning = map_now && mouse_motion;
    const int moving = keyboard_moving || map_panning;
    const int looking = (!map_now && mouse_motion) || (map_now && ry != 0.0f);
    /* v193: keyboard/mouse activity -> keyboard/mouse prompts (raw mouse jitter of a few counts is ignored) */
    { const long am = (raw_dx < 0 ? -raw_dx : raw_dx) + (raw_dy < 0 ? -raw_dy : raw_dy);
      const int clicks = k_lmb || k_rmb || k_mmb;
      if (btns || moving || am > 3 || clicks) pad_note_device(1);
      else if (g_input_kbm < 0 && !merge) pad_note_device(1); }

    if (merge) {   /* a controller owns port 0: add the keys, take the sticks only while used */
        hs->buttons |= btns;
        if (moving)  { hs->analog_lx = pad_axis(lx); hs->analog_ly = pad_axis(ly); }
        if (looking) { hs->analog_rx = pad_axis(rx); hs->analog_ry = pad_axis(ry); }
        if (btns & CELL_PAD_CTRL_L2) hs->trigger_l2 = 255;
        if (btns & CELL_PAD_CTRL_R2) hs->trigger_r2 = 255;
    } else {
        hs->buttons = btns;
        hs->connected = 1;
        hs->analog_lx = pad_axis(lx); hs->analog_ly = pad_axis(ly);
        hs->analog_rx = pad_axis(rx); hs->analog_ry = pad_axis(ry);
        hs->trigger_l2 = (u8)((btns & CELL_PAD_CTRL_L2) ? 255 : 0);
        hs->trigger_r2 = (u8)((btns & CELL_PAD_CTRL_R2) ? 255 : 0);
    }
    pad_fill_press_from_buttons(hs, hs->buttons);
    { static int said = 0;
      if (PAD_UNLIKELY(!said && (btns || moving || looking))) { said = 1; pad_kbm_active_log(merge); } }
}

static void pad_poll_keyboard(int merge)
{
    static int off = -1;
    if (off < 0) off = getenv("PAD_NO_KEYBOARD") ? 1 : 0;
    if (off) return;
    if (pad_kbm_on()) { pad_poll_kbm(merge); return; }

    PadHostState* hs = &s_host_state[0];
    const int focused = pad_host_window_focused();
    if (merge && !focused) return;
    if (!focused) {
        /* Release everything on focus loss, or a key held while alt-tabbing
         * would stay down forever. */
        hs->buttons = 0;
        hs->analog_lx = hs->analog_ly = 128;
        hs->analog_rx = hs->analog_ry = 128;
        hs->connected = 1;
        return;
    }

    static const struct { int vk; u16 btn; } map[] = {
        { VK_UP,     CELL_PAD_CTRL_UP },      { VK_DOWN,  CELL_PAD_CTRL_DOWN },
        { VK_LEFT,   CELL_PAD_CTRL_LEFT },    { VK_RIGHT, CELL_PAD_CTRL_RIGHT },
        { 'Z',       CELL_PAD_CTRL_CROSS },   { 'X',      CELL_PAD_CTRL_CIRCLE },
        { 'A',       CELL_PAD_CTRL_SQUARE },  { 'S',      CELL_PAD_CTRL_TRIANGLE },
        { 'Q',       CELL_PAD_CTRL_L1 },      { 'W',      CELL_PAD_CTRL_R1 },
        { '1',       CELL_PAD_CTRL_L2 },      { '2',      CELL_PAD_CTRL_R2 },
        { VK_RETURN, CELL_PAD_CTRL_START },   { VK_TAB,   CELL_PAD_CTRL_SELECT },
    };

    u16 btns = 0;
    for (unsigned i = 0; i < sizeof map / sizeof map[0]; i++)
        if (GetAsyncKeyState(map[i].vk) & 0x8000) btns |= map[i].btn;

    if (merge) {
        /* A controller (or a virtual one: Steam Input, DS4Windows...) owns port 0;
         * OR the keys in instead of ignoring them -- the user pressed Enter on
         * inFamous and nothing happened because XInput reported a device. */
        hs->buttons |= btns;
        if (btns) { static int said2 = 0; if (PAD_UNLIKELY(!said2)) { said2 = 1; pad_kb_merge_log(btns); } }
        return;
    }
    hs->buttons   = btns;
    hs->connected = 1;
    hs->analog_lx = (u8)((btns & CELL_PAD_CTRL_LEFT) ? 0 :
                         (btns & CELL_PAD_CTRL_RIGHT) ? 255 : 128);
    hs->analog_ly = (u8)((btns & CELL_PAD_CTRL_UP) ? 0 :
                         (btns & CELL_PAD_CTRL_DOWN) ? 255 : 128);
    hs->analog_rx = hs->analog_ry = 128;
    hs->trigger_l2 = (u8)((btns & CELL_PAD_CTRL_L2) ? 255 : 0);
    hs->trigger_r2 = (u8)((btns & CELL_PAD_CTRL_R2) ? 255 : 0);

    { static int said = 0;
      if (PAD_UNLIKELY(!said && btns)) { said = 1; pad_kb_fallback_log(); } }
}
#endif

/* v221B PAD_XI_REPROBE_MS (default 1000; 0 = old): XInputGetState on an EMPTY slot is a device enumeration
 * (tens to hundreds of us each -- Microsoft's guidance is to re-check empty slots only every few seconds), and the
 * 250 Hz poll thread probed all 4 slots every 4 ms: pad_thread_main used ~21 % of a P-core in the b027 bench.
 * A slot whose last XInputGetState failed is now re-probed only every PAD_XI_REPROBE_MS; in between it reports
 * "not connected" exactly as a failed probe does. Connected slots are read every poll as before. Only effect:
 * a controller plugged in mid-game is picked up up to 1 s later. ABX 0x100 = old (probe every poll). */
static unsigned long long pad_now_ms(void);
extern volatile int g_abx;
static PAD_NOINLINE void pad_xinput_reprobe_log(int ms)
{
    printf("[cellPad] v221B empty XInput slots re-probed every %d ms (PAD_XI_REPROBE_MS; 0 = every poll; ABX 0x100 = every poll)\n", ms);
    fflush(stdout);
}
static void pad_poll_xinput(void)
{
    static int reprobe_ms = -1;
    static unsigned long long next_probe[PAD_MAX_HOST_PORTS];
    if (PAD_UNLIKELY(reprobe_ms < 0)) {
        const char* e = getenv("PAD_XI_REPROBE_MS");
        reprobe_ms = (e && *e) ? atoi(e) : 1000;
        if (reprobe_ms < 0) reprobe_ms = 0;
        pad_xinput_reprobe_log(reprobe_ms);
    }
    const int backoff = reprobe_ms > 0 && !(g_abx & 0x100);
    /* All slots connected is the common case: don't read the clock at all
     * unless a probe was deferred or just failed. */
    unsigned long long now = 0;
    int now_known = 0;
    for (int i = 0; i < PAD_MAX_HOST_PORTS; i++) {
        if (backoff && next_probe[i]) {
            if (!now_known) { now = pad_now_ms(); now_known = 1; }
            if (now < next_probe[i]) {   /* v221B: empty slot, not due yet */
                s_host_state[i].connected = 0;
                continue;
            }
        }
        XINPUT_STATE state;   /* XInputGetState fills the whole struct on success */
        if (XInputGetState((DWORD)i, &state) != ERROR_SUCCESS) {
            s_host_state[i].connected = 0;
            if (backoff) {
                if (!now_known) { now = pad_now_ms(); now_known = 1; }
                next_probe[i] = now + (unsigned long long)reprobe_ms;   /* v221B */
            } else {
                next_probe[i] = 0;
            }
            continue;
        }
        next_probe[i] = 0;   /* v221B: connected -> read every poll */

        PadHostState* const h = &s_host_state[i];
        h->connected = 1;
        XINPUT_GAMEPAD* gp = &state.Gamepad;

        /* Map XInput buttons to PS3 CELL_PAD_CTRL_* (branchless 48B nibble LUT) */
        u16 btns = pad_xinput_map_buttons(gp->wButtons);
        if (gp->bLeftTrigger > PAD_TRIGGER_THRESHOLD)     btns |= CELL_PAD_CTRL_L2;
        if (gp->bRightTrigger > PAD_TRIGGER_THRESHOLD)    btns |= CELL_PAD_CTRL_R2;

        h->buttons = btns;
        /* v193: controller activity -> controller prompts (sticks past ~37 %, so drift does not flip it) */
        { const int st = (gp->sThumbLX > 12000 || gp->sThumbLX < -12000 || gp->sThumbLY > 12000 || gp->sThumbLY < -12000 ||
                          gp->sThumbRX > 12000 || gp->sThumbRX < -12000 || gp->sThumbRY > 12000 || gp->sThumbRY < -12000);
          if (btns || st) pad_note_device(0);
          else if (g_input_kbm < 0) pad_note_device(0); }

        /* Analog sticks. PS3 Y axis is inverted vs XInput (up = 0). Reflect about
         * 128 (256 - x), NOT 255 - x: the latter turns a centered stick into 127,
         * whose bits (0x7F) alias SELECT+START and can make the guest self-exit.
         * (via sagemono, PR #42) */
        h->analog_lx = pad_xinput_stick_to_u8(gp->sThumbLX, PAD_STICK_DEADZONE);
        h->analog_ly = (u8)(256 - pad_xinput_stick_to_u8(gp->sThumbLY, PAD_STICK_DEADZONE));
        h->analog_rx = pad_xinput_stick_to_u8(gp->sThumbRX, PAD_STICK_DEADZONE);
        h->analog_ry = (u8)(256 - pad_xinput_stick_to_u8(gp->sThumbRY, PAD_STICK_DEADZONE));

        /* Triggers */
        h->trigger_l2 = gp->bLeftTrigger;
        h->trigger_r2 = gp->bRightTrigger;

        /* Pressure-sensitive buttons: XInput has digital only, so 0 or 255 */
        pad_fill_press_from_buttons(h, btns);
    }
}

static void pad_init_backend(void)
{
    /* XInput needs no explicit init */
}

static void pad_shutdown_backend(void)
{
    /* XInput needs no explicit shutdown */
}

#endif /* PAD_BACKEND_XINPUT */

#if defined(PS3RECOMP_SDL3) && PAD_BACKEND_XINPUT
/* PlayStation / Steam controllers (pad_sdl3.c) take the host ports XInput left empty, in connection order.
 * s_sdl_slot[port] = their pad_sdl3 index, for rumble (-1 = not an SDL pad). */
static int s_sdl_slot[PAD_MAX_HOST_PORTS] = { -1, -1, -1, -1 };
static int pad_is_wine_sdl_xinput(void)
{
    static int v = -1;
    if (v < 0) {
        const char* p1 = getenv("PROTON_PREFER_SDL");
        const char* p2 = getenv("PROTON_DISABLE_HIDRAW");
        const int env_on = (p1 && *p1 == '1') || (p2 && *p2 && *p2 != '0');
        HMODULE ntdll = GetModuleHandleA("ntdll.dll");
        const int is_wine = ntdll && GetProcAddress(ntdll, "wine_get_version") != NULL;
        v = (is_wine && env_on) ? 1 : 0;
    }
    return v;
}
static void pad_merge_sdl3(void)
{
    static int s_prev_ns = 0;
    PadSdlPad sp[PAD_MAX_HOST_PORTS];
    const int ns = pad_sdl3_get(sp, PAD_MAX_HOST_PORTS);
    if (ns == 0) {
        /* No SDL3 gamepads (common with XInput-only setups): clear slots and
         * skip the port merge loops entirely. */
        s_prev_ns = 0;
        for (int i = 0; i < PAD_MAX_HOST_PORTS; i++) s_sdl_slot[i] = -1;
        return;
    }
    if (ns > s_prev_ns) {
        /* Newly connected PlayStation/SDL3 controller: switch prompts to controller immediately
         * (cellPadInit runs an initial KBM poll before pad_thread_start launches SDL3). */
        pad_note_device(0);
    }
    s_prev_ns = ns;

    int xinput_cnt = 0;
    for (int i = 0; i < PAD_MAX_HOST_PORTS; i++) {
        s_sdl_slot[i] = -1;
        if (s_host_state[i].connected) xinput_cnt++;
    }

    /* Under Wine/Proton with PROTON_PREFER_SDL=1 (or PROTON_DISABLE_HIDRAW=1), Wine maps the same
     * physical DualSense/DualShock to BOTH XInput (via Linux SDL) and DirectInput (seen by SDL3).
     * Keep XInput as port 0 (full BT+USB support + rumble), merge any SDL3-only extras (touchpad
     * click -> SELECT), and skip duplicating the same controller onto port 1. */
    if (pad_is_wine_sdl_xinput() && xinput_cnt > 0 && ns > 0) {
        int lim = xinput_cnt < ns ? xinput_cnt : ns;
        for (int i = 0; i < lim; i++) {
            if (sp[i].touchpad_pressed) {
                s_host_state[i].buttons |= CELL_PAD_CTRL_SELECT;
                pad_note_device(0);
            }
        }
        int k = lim;
        for (int i = 0; i < PAD_MAX_HOST_PORTS && k < ns; i++) {
            if (s_host_state[i].connected) continue;
            const PadSdlPad* p = &sp[k];
            PadHostState* h = &s_host_state[i];
            const u16 b = p->buttons;
            h->connected = 1; h->buttons = b;
            h->analog_lx = p->lx; h->analog_ly = p->ly; h->analog_rx = p->rx; h->analog_ry = p->ry;
            h->trigger_l2 = p->l2; h->trigger_r2 = p->r2;
            pad_fill_press_from_buttons(h, b);
            s_sdl_slot[i] = k++;
        }
        return;
    }

    int k = 0;
    for (int i = 0; i < PAD_MAX_HOST_PORTS; i++) {
        if (s_host_state[i].connected || k >= ns) continue;
        const PadSdlPad* p = &sp[k];
        PadHostState* h = &s_host_state[i];
        const u16 b = p->buttons;
        h->connected = 1; h->buttons = b;
        h->analog_lx = p->lx; h->analog_ly = p->ly; h->analog_rx = p->rx; h->analog_ry = p->ry;
        h->trigger_l2 = p->l2; h->trigger_r2 = p->r2;
        pad_fill_press_from_buttons(h, b);
        /* controller activity -> controller prompts (sticks past ~37 %, like the XInput path) */
        const int moved = p->lx < 80 || p->lx > 176 || p->ly < 80 || p->ly > 176 || p->rx < 80 || p->rx > 176 || p->ry < 80 || p->ry > 176;
        if (b || moved) pad_note_device(0);
        else if (g_input_kbm < 0) pad_note_device(0);
        s_sdl_slot[i] = k++;
    }
}
#endif

/* ---------------------------------------------------------------------------
 * SDL2 backend
 * -----------------------------------------------------------------------*/

#if PAD_BACKEND_SDL2

static inline u8 pad_sdl_axis_to_u8(int raw)
{
    /* SDL axis: -32768..32767 -> 0..255 with center at 128.
     * Exact branchless clamp + multiply-shift (255/65535 == 1/257). */
    const uint32_t x = (raw <= -32768) ? 0u : ((raw >= 32767) ? 65535u : (uint32_t)(raw + 32768));
    return (u8)(((uint64_t)x * 0xFF00FF01ull) >> 40);
}

static inline u8 pad_sdl_trigger_to_u8(int raw)
{
    /* SDL trigger: 0..32767 -> 0..255. Exact branchless div by 32767. */
    const uint32_t x = (raw <= 0) ? 0u : ((raw >= 32767) ? 32767u : (uint32_t)raw);
    const uint32_t n = x * 255u;
    return (u8)((n + 1u + (n >> 15)) >> 15);
}

static void pad_poll_sdl2(void)
{
    SDL_GameControllerUpdate();

    for (int i = 0; i < PAD_MAX_HOST_PORTS; i++) {
        if (!s_sdl_controllers[i]) {
            /* Try to open newly connected controllers */
            if (SDL_IsGameController(i)) {
                s_sdl_controllers[i] = SDL_GameControllerOpen(i);
            }
        }

        SDL_GameController* gc = s_sdl_controllers[i];
        if (!gc || !SDL_GameControllerGetAttached(gc)) {
            s_host_state[i].connected = 0;
            if (gc) {
                SDL_GameControllerClose(gc);
                s_sdl_controllers[i] = NULL;
            }
            continue;
        }

        s_host_state[i].connected = 1;

        u16 btns = 0;
        if (SDL_GameControllerGetButton(gc, SDL_CONTROLLER_BUTTON_BACK))          btns |= CELL_PAD_CTRL_SELECT;
        if (SDL_GameControllerGetButton(gc, SDL_CONTROLLER_BUTTON_LEFTSTICK))     btns |= CELL_PAD_CTRL_L3;
        if (SDL_GameControllerGetButton(gc, SDL_CONTROLLER_BUTTON_RIGHTSTICK))    btns |= CELL_PAD_CTRL_R3;
        if (SDL_GameControllerGetButton(gc, SDL_CONTROLLER_BUTTON_START))         btns |= CELL_PAD_CTRL_START;
        if (SDL_GameControllerGetButton(gc, SDL_CONTROLLER_BUTTON_DPAD_UP))       btns |= CELL_PAD_CTRL_UP;
        if (SDL_GameControllerGetButton(gc, SDL_CONTROLLER_BUTTON_DPAD_RIGHT))    btns |= CELL_PAD_CTRL_RIGHT;
        if (SDL_GameControllerGetButton(gc, SDL_CONTROLLER_BUTTON_DPAD_DOWN))     btns |= CELL_PAD_CTRL_DOWN;
        if (SDL_GameControllerGetButton(gc, SDL_CONTROLLER_BUTTON_DPAD_LEFT))     btns |= CELL_PAD_CTRL_LEFT;
        if (SDL_GameControllerGetButton(gc, SDL_CONTROLLER_BUTTON_LEFTSHOULDER))  btns |= CELL_PAD_CTRL_L1;
        if (SDL_GameControllerGetButton(gc, SDL_CONTROLLER_BUTTON_RIGHTSHOULDER)) btns |= CELL_PAD_CTRL_R1;
        if (SDL_GameControllerGetButton(gc, SDL_CONTROLLER_BUTTON_Y))             btns |= CELL_PAD_CTRL_TRIANGLE;
        if (SDL_GameControllerGetButton(gc, SDL_CONTROLLER_BUTTON_B))             btns |= CELL_PAD_CTRL_CIRCLE;
        if (SDL_GameControllerGetButton(gc, SDL_CONTROLLER_BUTTON_A))             btns |= CELL_PAD_CTRL_CROSS;
        if (SDL_GameControllerGetButton(gc, SDL_CONTROLLER_BUTTON_X))             btns |= CELL_PAD_CTRL_SQUARE;

        /* Triggers via axis */
        int lt = SDL_GameControllerGetAxis(gc, SDL_CONTROLLER_AXIS_TRIGGERLEFT);
        int rt = SDL_GameControllerGetAxis(gc, SDL_CONTROLLER_AXIS_TRIGGERRIGHT);
        if (lt > 3000) btns |= CELL_PAD_CTRL_L2;
        if (rt > 3000) btns |= CELL_PAD_CTRL_R2;

        s_host_state[i].buttons = btns;

        /* Analog sticks */
        s_host_state[i].analog_lx = pad_sdl_axis_to_u8(SDL_GameControllerGetAxis(gc, SDL_CONTROLLER_AXIS_LEFTX));
        s_host_state[i].analog_ly = pad_sdl_axis_to_u8(SDL_GameControllerGetAxis(gc, SDL_CONTROLLER_AXIS_LEFTY));
        s_host_state[i].analog_rx = pad_sdl_axis_to_u8(SDL_GameControllerGetAxis(gc, SDL_CONTROLLER_AXIS_RIGHTX));
        s_host_state[i].analog_ry = pad_sdl_axis_to_u8(SDL_GameControllerGetAxis(gc, SDL_CONTROLLER_AXIS_RIGHTY));

        /* Triggers */
        s_host_state[i].trigger_l2 = pad_sdl_trigger_to_u8(lt);
        s_host_state[i].trigger_r2 = pad_sdl_trigger_to_u8(rt);

        /* Pressure: SDL has digital buttons, so 0 or 255 */
        pad_fill_press_from_buttons(&s_host_state[i], btns);
    }
}

static void pad_init_backend(void)
{
    if (!s_sdl_inited) {
        if (SDL_WasInit(SDL_INIT_GAMECONTROLLER) == 0) {
            SDL_InitSubSystem(SDL_INIT_GAMECONTROLLER);
        }
        s_sdl_inited = 1;
    }
    memset(s_sdl_controllers, 0, sizeof(s_sdl_controllers));

    /* Open any controllers already connected */
    int num = SDL_NumJoysticks();
    for (int i = 0; i < num && i < PAD_MAX_HOST_PORTS; i++) {
        if (SDL_IsGameController(i)) {
            s_sdl_controllers[i] = SDL_GameControllerOpen(i);
        }
    }
}

static void pad_shutdown_backend(void)
{
    for (int i = 0; i < PAD_MAX_HOST_PORTS; i++) {
        if (s_sdl_controllers[i]) {
            SDL_GameControllerClose(s_sdl_controllers[i]);
            s_sdl_controllers[i] = NULL;
        }
    }
}

#endif /* PAD_BACKEND_SDL2 */

/* ---------------------------------------------------------------------------
 * Poll dispatcher
 * -----------------------------------------------------------------------*/

/* Re-poll the host at most every PAD_POLL_INTERVAL_MS; serve cached state in
 * between.
 *
 * XInputGetState is a driver call, and on a slot with nothing plugged in it is
 * an expensive one: measured at 97.6 us for a sweep of the 7 host ports on a
 * machine with no controller attached. cellPadGetData ran that sweep on EVERY
 * call, and a guest that polls the pad from a spin loop -- The Simpsons Arcade
 * Game does, in its input stage -- therefore spends its whole main thread
 * inside the input driver.
 *
 * 4 ms is 250 Hz, well above the 60 Hz a title can actually observe (and above
 * a real DualShock 3's own report rate), so no game can tell the difference,
 * including one sampling for button-press edges. */
#define PAD_POLL_INTERVAL_MS 4

static unsigned long long pad_now_ms(void)
{
#ifdef _WIN32
    return (unsigned long long)GetTickCount64();
#elif defined(CLOCK_MONOTONIC_COARSE)
    /* 1 ms resolution on Linux (matches PAD_POLL_INTERVAL_MS=4), pure vDSO (~5 ns vs ~1200 ns). */
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_COARSE, &ts);
    return (unsigned long long)ts.tv_sec * 1000ull +
           (unsigned long long)ts.tv_nsec / 1000000ull;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (unsigned long long)ts.tv_sec * 1000ull +
           (unsigned long long)ts.tv_nsec / 1000000ull;
#endif
}

/* v179 (FPS): when the host poll thread runs, guest calls (cellPadGetData & co., on the game's MAIN thread) only read
 * the state it keeps fresh -- the XInput/keyboard sweep cost the main thread ~8 % of its time (perf179 profile:
 * pad_poll_backend under the frame loop). PAD_GUEST_POLL=1 = old behaviour (guest calls sweep too). */
static volatile long s_pad_thread_live = 0;
static PAD_NOINLINE void pad_poll_backend_do(void);
static PAD_NOINLINE int pad_guest_poll_init(void)
{
    const char* e = getenv("PAD_GUEST_POLL");
    return (e && *e == '1') ? 1 : 0;
}
static inline void pad_poll_backend(void)
{
    static int gp = -1;
    if (PAD_UNLIKELY(gp < 0)) gp = pad_guest_poll_init();
    /* Common case (host poll thread owns the backend): return with a
     * not-taken branch instead of a taken one out of this inline fast path. */
    if (PAD_UNLIKELY(gp || !s_pad_thread_live)) pad_poll_backend_do();
}
#ifdef _WIN32
static PAD_NOINLINE void pad_cost_log(unsigned long long c_n, unsigned long long c_xi,
                                      unsigned long long c_kb, long long cf_freq,
                                      double win, unsigned abx)
{
    const double us = 1e6 / (double)cf_freq;
    fprintf(stderr, "[PADCOST] v221B %.0f polls/s; controller sweep %.1f us/poll, keyboard+mouse %.1f us/poll = %.2f %% of a core (abx 0x%X)\n",
            c_n / win, c_xi * us / (double)c_n, c_kb * us / (double)c_n,
            100.0 * (double)(c_xi + c_kb) / (double)cf_freq / win, abx);
}
#endif
static PAD_NOINLINE void pad_poll_backend_do(void)
{
    /* Benign race: two threads may poll in the same tick. That costs one extra
     * sweep, never a missed or stale-forever read. */
    static unsigned long long s_last_ms = 0;
    unsigned long long now = pad_now_ms();
    if (s_last_ms && now - s_last_ms < PAD_POLL_INTERVAL_MS) return;
    s_last_ms = now;
    const int nports = s_max_connect < PAD_MAX_HOST_PORTS ? (int)s_max_connect : PAD_MAX_HOST_PORTS;
    /* A real pad streams reports at roughly this rate whether or not anything
     * changed, and libpad buffers them; a fresh sweep is a fresh report for
     * every port. cellPadGetData hands each one out exactly once. */
    for (int _i = 0; _i < nports; _i++) PAD_FRESH_STORE(_i, 1);

#ifdef _WIN32
    /* v221B PAD_COST=1: [PADCOST] every 10 s = polls/s and us per poll in the controller sweep and the keyboard/
     * mouse part (host poll thread cost; bench diagnostics). */
    static int cost = -1; static LARGE_INTEGER cf, c0; static unsigned long long c_n, c_xi, c_kb;
    if (PAD_UNLIKELY(cost < 0)) { const char* e = getenv("PAD_COST"); cost = (e && *e == '1'); QueryPerformanceFrequency(&cf); QueryPerformanceCounter(&c0); }
    LARGE_INTEGER t0 = {0}, t1 = {0}, t2 = {0}; if (PAD_UNLIKELY(cost)) QueryPerformanceCounter(&t0);
#endif
#if PAD_BACKEND_XINPUT
    pad_poll_xinput();
#ifdef PS3RECOMP_SDL3
    pad_merge_sdl3();   /* PlayStation / Steam controllers into the ports XInput left empty */
#endif
#elif PAD_BACKEND_SDL2
    pad_poll_sdl2();
#endif
#ifdef _WIN32
    if (PAD_UNLIKELY(cost)) QueryPerformanceCounter(&t1);
    s_pad_xinput_merged = s_host_state[0].connected;
    pad_poll_keyboard(s_host_state[0].connected);
    if (PAD_UNLIKELY(cost)) {
        QueryPerformanceCounter(&t2);
        c_n++; c_xi += (unsigned long long)(t1.QuadPart - t0.QuadPart); c_kb += (unsigned long long)(t2.QuadPart - t1.QuadPart);
        const double win = (double)(t2.QuadPart - c0.QuadPart) / (double)cf.QuadPart;
        if (win >= 10.0) {
            pad_cost_log(c_n, c_xi, c_kb, cf.QuadPart, win, (unsigned)g_abx);
            c_n = c_xi = c_kb = 0; c0 = t2;
        }
    }
#endif
    for (int _i = 0; _i < nports; _i++) {
        const u16 b = s_host_state[_i].buttons;
        if (b && (PAD_LATCH_PEEK(_i) & b) != b) PAD_LATCH_OR(_i, b);
    }
}

/* Host-side poller: samples the controller/keyboard every PAD_POLL_INTERVAL_MS
 * independently of how often the guest reads, feeding the press latch.
 * PAD_NO_THREAD=1 disables it (polling then happens only inside GetData). */
#ifdef _WIN32
static volatile LONG s_pad_thread_run = 0;
static HANDLE s_pad_thread = NULL;
static DWORD WINAPI pad_thread_main(LPVOID arg)
{
    (void)arg;
    InterlockedExchange(&s_pad_thread_live, 1);   /* v179 */
    while (s_pad_thread_run) {
#ifdef PS3RECOMP_SDL3
        pad_sdl3_update();   /* SDL3 gamepads: every SDL call happens on this thread */
#endif
        pad_poll_backend_do();
        Sleep(PAD_POLL_INTERVAL_MS);
    }
    return 0;
}
static int pad_no_thread_enabled(void)
{
    static int v = -1;
    if (v < 0) v = getenv("PAD_NO_THREAD") ? 1 : 0;
    return v;
}
static PAD_NOINLINE void pad_thread_start_log(int started)
{
    printf("[cellPad] host poll thread %s (every %d ms, presses latched until read)\n",
           started ? "started" : "FAILED", PAD_POLL_INTERVAL_MS);
    fflush(stdout);
}
static void pad_thread_start(void)
{
    if (s_pad_thread || pad_no_thread_enabled()) return;
    s_pad_thread_run = 1;
    s_pad_thread = CreateThread(NULL, 0, pad_thread_main, NULL, 0, NULL);
    pad_thread_start_log(s_pad_thread != NULL);
}
static void pad_thread_stop(void)
{
    if (!s_pad_thread) return;
    s_pad_thread_run = 0;
    InterlockedExchange(&s_pad_thread_live, 0);   /* v179 */
    WaitForSingleObject(s_pad_thread, 200);
    CloseHandle(s_pad_thread);
    s_pad_thread = NULL;
}
#else
static void pad_thread_start(void) {}
static void pad_thread_stop(void) {}
#endif

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

static PAD_NOINLINE void pad_log_init(u32 max_connect)
{
    printf("[cellPad] Init(max_connect=%u)\n", max_connect);
}
static PAD_NOINLINE void pad_log_end(void)
{
    printf("[cellPad] End()\n");
}
static PAD_NOINLINE void pad_log_port_setting(u32 port_no, u32 port_setting)
{
    printf("[cellPad] SetPortSetting(port=%u, setting=0x%X)\n", port_no, port_setting);
}

s32 cellPadInit(u32 max_connect)
{
    pad_log_init(max_connect);

    if (s_pad_initialized)
        return CELL_PAD_ERROR_ALREADY_OPENED;

    /* The bound is the 127-slot pad table, not the 7 ports: larger requests
     * are accepted and clamped. Resistance: Fall of Man asks for 8; rejected,
     * the library stayed closed, every GetInfo failed and the title never
     * polled the pad -- stuck on "Press the START button". */
    if (max_connect == 0 || max_connect > 127)
        return CELL_PAD_ERROR_INVALID_PARAMETER;

    s_pad_initialized = 1;
    s_max_connect = max_connect > CELL_PAD_MAX_PORT_NUM ? CELL_PAD_MAX_PORT_NUM : max_connect;
    memset(s_port_setting, 0, sizeof(s_port_setting));
    memset(s_host_state, 0, sizeof(s_host_state));

    pad_init_backend();

    /* Do an initial poll to detect connected controllers */
    pad_poll_backend();
    pad_thread_start();

    return CELL_OK;
}

s32 cellPadEnd(void)
{
    pad_log_end();

    if (!s_pad_initialized)
        return CELL_PAD_ERROR_NOT_OPENED;

    pad_thread_stop();
    pad_shutdown_backend();

    s_pad_initialized = 0;
    s_max_connect = 0;
    return CELL_OK;
}

void cellPad_poll(void)
{
    if (s_pad_initialized) {
        pad_poll_backend();
    }
}

/* HLE args are GUEST effective addresses; guest structs are BIG-ENDIAN. The
 * vm_write helpers from ppu_memory.h translate + byte-swap. (cellPad was
 * written for host pointers and was never actually invoked until its NIDs
 * were fixed.) These used to be redeclared here with a 64-bit address
 * parameter, which conflicts with the header now that it is included. */

#ifdef _WIN32
/* v219 MEMCMD=<path> -- bench/debug memory tool (main thread, between game frames, checked every 100 ms).
 * The file holds ONE command; it is executed, its output appended to <path>.out (and stdout), and the file emptied.
 * Used to find Cole's position in guest RAM and teleport him (city bench), Cheat-Engine style:
 *   init <lo> <hi>          candidates = every 4-aligned big-endian float in [lo,hi] (|v| >= 0.5) in committed guest RAM
 *   changed | same | inc | dec   keep candidates whose value changed / stayed / grew / shrank since the last step
 *   list <n>                print the count and the first n candidates (addr value)
 *   nbr <addr> [n]          dump n (default 16) floats starting at addr
 *   find3 <x> <y> <z> <eps> every address holding 3 consecutive floats within eps of x y z (max 256)
 *   poke <addr> <v>         write a float;  poke3 <addr> <x> <y> <z>
 *   tp <x> <y> <z> <eps> <tx> <ty> <tz> [frames]   find3 + write tx ty tz to every hit, re-written for [frames] polls
 *   tpd <x> <y> <z> <eps> <dx> <dy> <dz> [frames]  same, target = found position + d (keeps the other copies consistent) */
static u32*  s_mc_addr = NULL; static float* s_mc_val = NULL; static size_t s_mc_n = 0, s_mc_cap = 0;
static u32   s_mc_hold_addr[256]; static float s_mc_hold_v[256][3]; static int s_mc_hold_n = 0, s_mc_hold_frames = 0;
static u32   s_mc_hf_addr = 0; static float s_mc_hf_v = 0; static int s_mc_hf_polls = 0;   /* trainer hunt: holdf */
static FILE* s_mc_out = NULL;
static PAD_NOINLINE void mc_log(const char* fmt, ...)
{
    char b[512]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap);
    fputs(b, stdout); fflush(stdout);
    if (s_mc_out) { fputs(b, s_mc_out); fflush(s_mc_out); }
}
static float mc_rd(u32 a) { u32 r; memcpy(&r, vm_base + a, 4); r = _byteswap_ulong(r); float f; memcpy(&f, &r, 4); return f; }
static void  mc_wr(u32 a, float f) { u32 r; memcpy(&r, &f, 4); vm_write32(a, r); }
/* walk committed, readable guest pages in [0x00010000, 0xC0000000) */
typedef void (*mc_range_fn)(u32 lo, u32 hi, void* ctx);
static void mc_ranges(mc_range_fn fn, void* ctx)
{
    unsigned long long a = 0x00010000ull;
    while (a < 0xC0000000ull) {
        MEMORY_BASIC_INFORMATION mi;
        if (!VirtualQuery(vm_base + a, &mi, sizeof mi)) break;
        unsigned long long end = (unsigned long long)((uint8_t*)mi.BaseAddress - vm_base) + mi.RegionSize;
        if (end > 0xC0000000ull) end = 0xC0000000ull;
        const DWORD ok = PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE;
        if (mi.State == MEM_COMMIT && (mi.Protect & ok) && !(mi.Protect & PAGE_GUARD)) fn((u32)a, (u32)(end - 1), ctx);
        if (end <= a) break;
        a = end;
    }
}
typedef struct { float lo, hi; } mc_init_ctx;
static void mc_push(u32 a, float v)
{
    if (s_mc_n == s_mc_cap) {
        size_t nc = s_mc_cap ? s_mc_cap * 2 : (1u << 20);
        if (nc > (size_t)96 << 20) return;   /* cap 96M candidates */
        u32* na = (u32*)realloc(s_mc_addr, nc * 4); float* nv = (float*)realloc(s_mc_val, nc * 4);
        if (!na || !nv) return;
        s_mc_addr = na; s_mc_val = nv; s_mc_cap = nc;
    }
    s_mc_addr[s_mc_n] = a; s_mc_val[s_mc_n] = v; s_mc_n++;
}
static void mc_init_fn(u32 lo, u32 hi, void* c)
{
    mc_init_ctx* x = (mc_init_ctx*)c;
    for (unsigned long long a = lo; a + 3 <= hi; a += 4) {
        float v = mc_rd((u32)a);
        if (v == v && v >= x->lo && v <= x->hi && fabsf(v) >= 0.5f) mc_push((u32)a, v);
    }
}
typedef struct { float x, y, z, eps; u32 hits[256]; int n; } mc_find_ctx;
static void mc_find_fn(u32 lo, u32 hi, void* c)
{
    mc_find_ctx* x = (mc_find_ctx*)c;
    for (unsigned long long a = lo; a + 11 <= hi; a += 4) {
        float v = mc_rd((u32)a);
        if (!(fabsf(v - x->x) <= x->eps)) continue;   /* NaN-safe: NaN never matches */
        if (!(fabsf(mc_rd((u32)a + 4) - x->y) <= x->eps) || !(fabsf(mc_rd((u32)a + 8) - x->z) <= x->eps)) continue;
        if (x->n < 256) x->hits[x->n++] = (u32)a;
    }
}
/* Research: "joints <radius>" lists blocks of bone matrices (orthonormal 3x3 + translation within
 * <radius> cm of Cole's position) -- 4x4 with the translation in floats 12..14 (row-vector) or 3,7,11 (column),
 * and 3x4 rows (translation in 3,7,11). Consecutive hits at a fixed stride = one skeleton's pose buffer. */
static volatile u32 s_mc_jflat_addr; static volatile int s_mc_jflat_n; static volatile float s_mc_jflat_z;
static DWORD WINAPI mc_jflat_thread(LPVOID unused)
{   /* research: overwrite continuously so the write wins whatever the producer/consumer timing is */
    (void)unused;
    for (;;) {
        const int n = s_mc_jflat_n; const u32 a = s_mc_jflat_addr; const float z = s_mc_jflat_z;
        if (n <= 0) { Sleep(5); continue; }
        for (int jf = 0; jf < n; jf++) mc_wr(a + 64u * (u32)jf + 56u, z);
    }
    return 0;
}
typedef struct { float px, py, pz, r; u32 hits[2048]; u8 kind[2048]; int n; } mc_joint_ctx;
static int mc_unit3(float a, float b, float c) { const float l = a * a + b * b + c * c; return l > 0.81f && l < 1.21f; }
static void mc_joint_fn(u32 lo, u32 hi, void* cv)
{
    mc_joint_ctx* x = (mc_joint_ctx*)cv;
    for (unsigned long long a = (lo + 15ull) & ~15ull; a + 64 <= hi; a += 16) {
        float m[16];
        const float t0 = mc_rd((u32)a + 48), t1 = mc_rd((u32)a + 52), t2 = mc_rd((u32)a + 56);
        const float c0 = mc_rd((u32)a + 12), c1 = mc_rd((u32)a + 28), c2 = mc_rd((u32)a + 44);
        int kind = 0;
        if (fabsf(t0 - x->px) <= x->r && fabsf(t1 - x->py) <= x->r && fabsf(t2 - x->pz) <= x->r) kind = 1;
        else if (fabsf(c0 - x->px) <= x->r && fabsf(c1 - x->py) <= x->r && fabsf(c2 - x->pz) <= x->r) kind = 2;
        if (!kind) continue;
        for (int i = 0; i < 12; i++) m[i] = mc_rd((u32)a + 4 * i);
        if (!mc_unit3(m[0], m[1], m[2]) || !mc_unit3(m[4], m[5], m[6]) || !mc_unit3(m[8], m[9], m[10])) continue;
        if (fabsf(m[0] * m[4] + m[1] * m[5] + m[2] * m[6]) > 0.1f) continue;
        if (x->n < 2048) { x->hits[x->n] = (u32)a; x->kind[x->n] = (u8)kind; x->n++; }
    }
}
static int mc_still_readable(u32 a)
{
    MEMORY_BASIC_INFORMATION mi;
    return VirtualQuery(vm_base + a, &mi, sizeof mi) && mi.State == MEM_COMMIT && !(mi.Protect & (PAGE_NOACCESS | PAGE_GUARD));
}

/* v219 MEMCMD goto autopilot: "goto <tx> <ty> <tol> <timeout_s> [zmax]" steers Cole's left stick toward a world point,
 * closed-loop on the player position global (default 0x00915430 = x y z, cm, Z up; "posaddr <a>" to change).
 * The stick is camera-relative, so the camera yaw is estimated online from the measured velocity vs the stick
 * direction (starts at 0 = camera facing +y/north, the hideout spawn view). Stalled > 1 s -> CROSS (jump/climb),
 * every 3rd stall CIRCLE (let go of a ledge). At the target but above zmax (roof, pillar): CIRCLE until below.
 * "stop" ends it. Never touches the right stick (camera). */
static u32   s_gt_pos = 0x00915430u;
static int   s_gt_on = 0; static float s_gt_tx, s_gt_ty, s_gt_tol, s_gt_zmax = 1e9f; static unsigned long long s_gt_end = 0;
static float s_gt_theta = 0.0f, s_gt_phis = 0.0f; static float s_gt_px = 0, s_gt_py = 0;
static unsigned long long s_gt_ts = 0, s_gt_stall = 0, s_gt_log = 0, s_gt_btn_until = 0, s_gt_steady = 0;
static int   s_gt_nstall = 0; static unsigned s_mc_btn = 0;
static float mc_wrap(float a) { while (a > 3.14159265f) a -= 6.2831853f; while (a < -3.14159265f) a += 6.2831853f; return a; }
static PAD_NOINLINE void mc_goto_tick(void)
{
    if (!s_gt_on) return;
    const unsigned long long now = GetTickCount64();
    const float x = mc_rd(s_gt_pos), y = mc_rd(s_gt_pos + 4), z = mc_rd(s_gt_pos + 8);
    const float dx = s_gt_tx - x, dy = s_gt_ty - y, dist = sqrtf(dx * dx + dy * dy);
    s_mc_btn = now < s_gt_btn_until ? s_mc_btn : 0;
    if (dist <= s_gt_tol && z > s_gt_zmax && now < s_gt_end && x == x) {   /* above the target (roof / pillar): let go */
        g_pf_stick[0] = g_pf_stick[1] = 128; g_pf_stick_on = 1;
        if (now >= s_gt_btn_until + 600) { s_mc_btn = 0x2000u; s_gt_btn_until = now + 200; }
        if (now - s_gt_log >= 1000) { s_gt_log = now; mc_log("[goto] over target at z %.0f > %.0f -> CIRCLE\n", z, s_gt_zmax); }
        return;
    }
    if (dist <= s_gt_tol || now >= s_gt_end || !(x == x)) {
        s_gt_on = 0; s_mc_btn = 0;
        g_pf_stick[0] = g_pf_stick[1] = 128; g_pf_stick_on = 0;   /* release to the real pad (was stuck at centre) */
        mc_log("[goto] %s at %.0f %.0f %.0f (dist %.0f, theta %.0f deg)\n", dist <= s_gt_tol ? "ARRIVED" : "TIMEOUT", x, y, z, dist, s_gt_theta * 57.2958f);
        return;
    }
    if (!s_gt_ts) { s_gt_ts = now; s_gt_px = x; s_gt_py = y; s_gt_stall = now; s_gt_steady = now; }
    if (now - s_gt_ts >= 250) {
        const float dt = (float)(now - s_gt_ts) / 1000.0f, vx = (x - s_gt_px) / dt, vy = (y - s_gt_py) / dt;
        const float sp = sqrtf(vx * vx + vy * vy);
        if (sp > 150.0f && now - s_gt_steady >= 250 && now >= s_gt_btn_until) {     /* learn the camera yaw */
            const float th = mc_wrap(atan2f(vy, vx) - s_gt_phis);
            s_gt_theta = mc_wrap(s_gt_theta + 0.5f * mc_wrap(th - s_gt_theta));
        }
        if (sp > 60.0f) s_gt_stall = now;
        else if (now - s_gt_stall > 1000) {
            s_gt_nstall++; s_gt_stall = now;
            s_mc_btn = (s_gt_nstall % 3 == 0) ? 0x2000u : 0x4000u; s_gt_btn_until = now + 200;
            mc_log("[goto] stalled at %.0f %.0f %.0f -> %s\n", x, y, z, s_mc_btn == 0x2000u ? "CIRCLE" : "CROSS");
        }
        s_gt_ts = now; s_gt_px = x; s_gt_py = y;
    }
    const float phis = mc_wrap(atan2f(dy, dx) - s_gt_theta);
    if (fabsf(mc_wrap(phis - s_gt_phis)) > 0.35f) s_gt_steady = now;   /* big steer change: wait before learning */
    s_gt_phis = phis;
    int lx = 128 + (int)(127.0f * cosf(phis)), ly = 128 - (int)(127.0f * sinf(phis));
    g_pf_stick[0] = (unsigned char)(lx < 0 ? 0 : lx > 255 ? 255 : lx);
    g_pf_stick[1] = (unsigned char)(ly < 0 ? 0 : ly > 255 ? 255 : ly);
    g_pf_stick[2] = g_pf_stick[3] = 128; g_pf_stick_on = 1;
    if (now - s_gt_log >= 1000) { s_gt_log = now;
        mc_log("[goto] pos %.0f %.0f %.0f dist %.0f theta %.0f stick %d %d\n", x, y, z, dist, s_gt_theta * 57.2958f, lx, ly); }
}
static PAD_NOINLINE void mc_exec(char* line)
{
    char cmd[16] = {0}; double p[8] = {0}; unsigned addr = 0;
    int n = sscanf(line, "%15s", cmd);
    if (n < 1) return;
    mc_log("[memcmd] > %s", line); if (!strchr(line, '\n')) mc_log("\n");
    if (!strcmp(cmd, "init")) {
        mc_init_ctx c; c.lo = -1e9f; c.hi = 1e9f;
        sscanf(line, "%*s %lf %lf", &p[0], &p[1]); c.lo = (float)p[0]; c.hi = (float)p[1];
        s_mc_n = 0; mc_ranges(mc_init_fn, &c);
        mc_log("[memcmd] init: %zu candidates\n", s_mc_n);
    } else if (!strcmp(cmd, "changed") || !strcmp(cmd, "same") || !strcmp(cmd, "inc") || !strcmp(cmd, "dec")) {
        const int m = cmd[0] == 'c' ? 0 : cmd[0] == 's' ? 1 : cmd[0] == 'i' ? 2 : 3;
        size_t k = 0;
        for (size_t i = 0; i < s_mc_n; i++) {
            const u32 a = s_mc_addr[i];
            if (((i & 4095) == 0) && !mc_still_readable(a)) continue;
            const float v = mc_rd(a), o = s_mc_val[i];
            const int keep = m == 0 ? (v != o) : m == 1 ? (v == o) : m == 2 ? (v > o) : (v < o);
            if (keep && v == v) { s_mc_addr[k] = a; s_mc_val[k] = v; k++; }
        }
        s_mc_n = k; mc_log("[memcmd] %s: %zu candidates\n", cmd, s_mc_n);
    } else if (!strcmp(cmd, "list")) {
        int cnt = 32; sscanf(line, "%*s %d", &cnt);
        mc_log("[memcmd] %zu candidates\n", s_mc_n);
        for (size_t i = 0; i < s_mc_n && (int)i < cnt; i++) mc_log("[memcmd]   0x%08X %.4f\n", s_mc_addr[i], mc_rd(s_mc_addr[i]));
    } else if (!strcmp(cmd, "nbr")) {
        int cnt = 16; sscanf(line, "%*s %x %d", (int*)&addr, &cnt);
        addr &= ~3u;
        for (int i = 0; i < cnt; i++) mc_log("[memcmd]   0x%08X +%03X %.4f (0x%08X)\n", addr + 4 * i, 4 * i, mc_rd(addr + 4 * i), vm_read32(addr + 4 * i));
    } else if (!strcmp(cmd, "poke")) {
        sscanf(line, "%*s %x %lf", (int*)&addr, &p[0]); mc_wr(addr, (float)p[0]);
        mc_log("[memcmd] poke 0x%08X = %.4f\n", addr, mc_rd(addr));
    } else if (!strcmp(cmd, "holdf")) {   /* holdf <hexEA> <f32> <polls>: write one float now and on every pad poll (= every game frame)
                                            * for <polls> more frames; "holdf 0 0 0" stops. Trainer velocity test (+0xE20..) */
        int n = 0; sscanf(line, "%*s %x %lf %d", (int*)&addr, &p[0], &n);
        s_mc_hf_addr = addr; s_mc_hf_v = (float)p[0]; s_mc_hf_polls = addr ? n : 0;
        if (addr) mc_wr(addr, s_mc_hf_v);
        mc_log("[memcmd] holdf 0x%08X = %.4f for %d frames\n", addr, addr ? mc_rd(addr) : 0.0f, s_mc_hf_polls);
    } else if (!strcmp(cmd, "poke3")) {
        sscanf(line, "%*s %x %lf %lf %lf", (int*)&addr, &p[0], &p[1], &p[2]);
        for (int k = 0; k < 3; k++) mc_wr(addr + 4 * k, (float)p[k]);
        mc_log("[memcmd] poke3 0x%08X = %.3f %.3f %.3f\n", addr, mc_rd(addr), mc_rd(addr + 4), mc_rd(addr + 8));
    } else if (!strcmp(cmd, "find3") || !strcmp(cmd, "tp") || !strcmp(cmd, "tpd")) {
        int frames = 1;
        int got = sscanf(line, "%*s %lf %lf %lf %lf %lf %lf %lf %d", &p[0], &p[1], &p[2], &p[3], &p[4], &p[5], &p[6], &frames);
        static mc_find_ctx c; memset(&c, 0, sizeof c);
        c.x = (float)p[0]; c.y = (float)p[1]; c.z = (float)p[2]; c.eps = got >= 4 ? (float)p[3] : 0.01f;
        mc_ranges(mc_find_fn, &c);
        mc_log("[memcmd] find3 %.3f %.3f %.3f eps %.3f: %d hits\n", c.x, c.y, c.z, c.eps, c.n);
        s_mc_hold_n = 0;
        for (int i = 0; i < c.n; i++) {
            const u32 a = c.hits[i];
            float v[3] = { mc_rd(a), mc_rd(a + 4), mc_rd(a + 8) };
            mc_log("[memcmd]   0x%08X %.3f %.3f %.3f\n", a, v[0], v[1], v[2]);
            if (cmd[0] == 't' && got >= 7) {
                float t[3];
                for (int k = 0; k < 3; k++) t[k] = cmd[2] == 'd' ? v[k] + (float)p[4 + k] : (float)p[4 + k];
                for (int k = 0; k < 3; k++) mc_wr(a + 4 * k, t[k]);
                s_mc_hold_addr[s_mc_hold_n] = a; memcpy(s_mc_hold_v[s_mc_hold_n], t, sizeof t); s_mc_hold_n++;
            }
        }
        s_mc_hold_frames = cmd[0] == 't' ? (frames > 0 ? frames : 1) - 1 : 0;
        if (cmd[0] == 't') mc_log("[memcmd] teleported %d copies (held %d more polls)\n", s_mc_hold_n, s_mc_hold_frames);
    } else if (!strcmp(cmd, "joints")) {
        static mc_joint_ctx c; memset(&c, 0, sizeof c);
        double r = 250; sscanf(line, "%*s %lf", &r);
        c.px = mc_rd(0x00915430u); c.py = mc_rd(0x00915434u); c.pz = mc_rd(0x00915438u); c.r = (float)r;
        mc_ranges(mc_joint_fn, &c);
        mc_log("[memcmd] joints near %.1f %.1f %.1f r %.0f: %d hits\n", c.px, c.py, c.pz, c.r, c.n);
        for (int i = 0; i < c.n; i++) {
            const u32 a = c.hits[i]; const int k = c.kind[i];
            const float tx = k == 1 ? mc_rd(a + 48) : mc_rd(a + 12), ty = k == 1 ? mc_rd(a + 52) : mc_rd(a + 28), tz = k == 1 ? mc_rd(a + 56) : mc_rd(a + 44);
            mc_log("[memcmd]   0x%08X %s d=(%.1f %.1f %.1f) r0=(%.3f %.3f %.3f)\n", a, k == 1 ? "rowT" : "colT",
                   tx - c.px, ty - c.py, tz - c.pz, mc_rd(a), mc_rd(a + 4), mc_rd(a + 8));
        }
    } else if (!strcmp(cmd, "jflat")) {   /* jflat <addr> <count> <z>: every poll, force each 64-byte matrix's z */
        double zv = 0; s_mc_jflat_n = 0;
        { unsigned ja = 0; int jn = 0; sscanf(line, "%*s %x %d %lf", &ja, &jn, &zv); s_mc_jflat_n = 0; s_mc_jflat_addr = ja; s_mc_jflat_z = (float)zv; s_mc_jflat_n = jn; }
        { static int started = 0; if (!started) { started = 1; CreateThread(NULL, 0, mc_jflat_thread, NULL, 0, NULL); } }
        mc_log("[memcmd] jflat 0x%08X x%d z=%.1f\n", s_mc_jflat_addr, s_mc_jflat_n, s_mc_jflat_z);
    } else if (!strcmp(cmd, "dump")) {   /* dump <addr> <bytes> <file>: raw guest bytes (big-endian) to a file */
        unsigned n = 0; char fn[400] = {0};
        sscanf(line, "%*s %x %x %399s", (int*)&addr, &n, fn);
        FILE* f = fn[0] ? fopen(fn, "wb") : NULL;
        if (f && n && n <= (64u << 20)) { fwrite(vm_base + addr, 1, n, f); fclose(f); mc_log("[memcmd] dump 0x%08X +0x%X -> %s\n", addr, n, fn); }
        else { if (f) fclose(f); mc_log("[memcmd] dump failed\n"); }
    } else if (!strcmp(cmd, "dumpall")) {   /* dumpall <prefix>: every committed guest range except RSX VRAM ->
                                              * <prefix>.idx (start size per line) + <prefix>.bin (concatenated) */
        char pre[400] = {0};
        sscanf(line, "%*s %399s", pre);
        if (!pre[0]) { mc_log("[memcmd] dumpall needs a prefix\n"); return; }
        char fn[420]; snprintf(fn, sizeof fn, "%s.bin", pre);
        FILE* bin = fopen(fn, "wb");
        snprintf(fn, sizeof fn, "%s.idx", pre);
        FILE* idx = fopen(fn, "w");
        unsigned long long total = 0; int nr = 0;
        if (bin && idx) {
            unsigned long long a = 0x00010000ull;
            while (a < 0xF0000000ull) {
                MEMORY_BASIC_INFORMATION mi;
                if (!VirtualQuery(vm_base + a, &mi, sizeof mi)) break;
                unsigned long long end = (unsigned long long)((uint8_t*)mi.BaseAddress - vm_base) + mi.RegionSize;
                if (end > 0xF0000000ull) end = 0xF0000000ull;
                const DWORD ok = PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE;
                const int vram = a >= 0x10000000ull && a < 0x20000000ull;
                if (mi.State == MEM_COMMIT && (mi.Protect & ok) && !(mi.Protect & PAGE_GUARD) && !vram) {
                    fwrite(vm_base + a, 1, (size_t)(end - a), bin);
                    fprintf(idx, "%08llX %llX\n", a, end - a);
                    total += end - a; nr++;
                }
                if (end <= a) break;
                a = end;
            }
        }
        if (bin) fclose(bin);
        if (idx) fclose(idx);
        mc_log("[memcmd] dumpall %s: %d ranges, %llu MB\n", pre, nr, total >> 20);
    } else if (!strcmp(cmd, "wwatch")) {   /* wwatch <hexEA> [hexlen]: aim the PPU_WWATCH store watch live (needs PPU_WWATCH
                                             * set at launch); hits go to stderr as [ww] with the writing guest function */
        extern volatile uint32_t g_ww_live, g_ww_live_len; extern volatile long g_ww_live_gen; extern uint32_t g_ww_lo, g_ww_hi;
        unsigned len = 0x20; sscanf(line, "%*s %x %x", (int*)&addr, &len);
        if (len < 0x20) len = 0x20;
        g_ww_live_len = len; g_ww_live = addr; g_ww_lo = addr & ~15u; g_ww_hi = (addr & ~15u) + len; g_ww_live_gen++;
        mc_log("[memcmd] wwatch 0x%08X +0x%X%s\n", addr, len, getenv("PPU_WWATCH") ? "" : "  (PPU_WWATCH was not set at launch: lifted stores bypass the watch!)");
    } else if (!strcmp(cmd, "goto")) {
        double t[5] = {0, 0, 150, 60, 1e9};
        sscanf(line, "%*s %lf %lf %lf %lf %lf", &t[0], &t[1], &t[2], &t[3], &t[4]);
        s_gt_zmax = (float)t[4];
        s_gt_tx = (float)t[0]; s_gt_ty = (float)t[1]; s_gt_tol = (float)t[2];
        s_gt_end = GetTickCount64() + (unsigned long long)(t[3] * 1000.0); s_gt_ts = 0; s_gt_nstall = 0; s_gt_on = 1;
        mc_log("[goto] -> %.0f %.0f (tol %.0f, %.0f s) from %.0f %.0f %.0f\n", s_gt_tx, s_gt_ty, s_gt_tol, t[3], mc_rd(s_gt_pos), mc_rd(s_gt_pos + 4), mc_rd(s_gt_pos + 8));
    } else if (!strcmp(cmd, "theta")) {
        double t = 0; sscanf(line, "%*s %lf", &t); s_gt_theta = (float)(t / 57.2958); mc_log("[goto] theta = %.0f deg\n", t);
    } else if (!strcmp(cmd, "stop")) {
        s_gt_on = 0; s_mc_btn = 0; g_pf_stick[0] = g_pf_stick[1] = 128; g_pf_stick_on = 0; mc_log("[goto] stopped, sticks released\n");
    } else if (!strcmp(cmd, "posaddr")) {
        sscanf(line, "%*s %x", &s_gt_pos); mc_log("[goto] position at 0x%08X\n", s_gt_pos);
    } else if (!strcmp(cmd, "pos")) {
        mc_log("[memcmd] pos %.1f %.1f %.1f\n", mc_rd(s_gt_pos), mc_rd(s_gt_pos + 4), mc_rd(s_gt_pos + 8));
    } else mc_log("[memcmd] unknown command\n");
}
static PAD_NOINLINE void pad_memcmd_poll(void)
{
    static int on = -1; static char path[512]; static unsigned long long next = 0;
    if (on < 0) { const char* e = getenv("MEMCMD"); on = (e && *e) ? 1 : 0;
                  if (on) { snprintf(path, sizeof path, "%s", e); char op[520]; snprintf(op, sizeof op, "%s.out", e); s_mc_out = fopen(op, "ab");
                            printf("[memcmd] v219 memory tool on (%s)\n", path); fflush(stdout); } }
    if (!on) return;
    if (s_mc_hf_polls > 0) { s_mc_hf_polls--; mc_wr(s_mc_hf_addr, s_mc_hf_v); }
    if (s_mc_hold_frames > 0) { s_mc_hold_frames--;
        for (int i = 0; i < s_mc_hold_n; i++) for (int k = 0; k < 3; k++) mc_wr(s_mc_hold_addr[i] + 4 * k, s_mc_hold_v[i][k]); }
    mc_goto_tick();
    const unsigned long long now = GetTickCount64();
    if (now < next) return;
    next = now + 100;
    FILE* f = fopen(path, "rb");
    if (!f) return;
    char buf[256]; buf[0] = 0;
    const int got = fgets(buf, sizeof buf, f) != NULL;
    fclose(f);
    if (!got || !buf[0] || buf[0] == '\n' || buf[0] == '\r') return;
    { FILE* w = fopen(path, "wb"); if (w) fclose(w); }
    for (char* q = buf; *q; q++) if (*q == '\r') *q = ' ';
    mc_exec(buf);
}
#else
static void pad_memcmd_poll(void) {}
static unsigned s_mc_btn = 0;
#endif

/* rsx_ui_trainer.h: set by the title (e.g. the inFamous trainer), NULL = nothing. */
void (*volatile g_pad_title_tick_fn)(void) = 0;
/* Intro FMV skip hook: set by the title (stubs.cpp); called on Enter/Start while an intro FMV is open. */
int (*volatile g_pad_intro_skip_fn)(void) = 0;
extern volatile int g_fs_intro_fmv_open;
/* rsx_ui_trainer.h: port 0 as the game last received it (left stick x,y 0..255; digital DIGITAL2<<8 | DIGITAL1). */
volatile unsigned char g_pad_title_lstick[2] = {128, 128};
volatile unsigned g_pad_title_digital = 0;

/* Portable SIMD byte-swap helpers for big-endian guest struct writes. */
static inline void pad_bswap16_to_buf(u8* dst, const u16* src, u32 count)
{
    u32 i = 0;
#if defined(PAD_NEON)
    for (; i + 8u <= count; i += 8u) {
        uint16x8_t v = vld1q_u16(src + i);
        vst1q_u8(dst + (size_t)i * 2u, vrev16q_u8(vreinterpretq_u8_u16(v)));
    }
    for (; i + 4u <= count; i += 4u) {
        uint16x4_t v = vld1_u16(src + i);
        vst1_u8(dst + (size_t)i * 2u, vrev16_u8(vreinterpret_u8_u16(v)));
    }
#endif
#if defined(PAD_AVX2)
    const __m256i shuf16 = _mm256_setr_epi8(
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
    for (; i + 16u <= count; i += 16u) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(src + i));
        _mm256_storeu_si256((__m256i*)(dst + (size_t)i * 2u), _mm256_shuffle_epi8(v, shuf16));
    }
#endif
#if defined(PAD_SSSE3)
    const __m128i shuf16_128 = _mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
    for (; i + 8u <= count; i += 8u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(src + i));
        _mm_storeu_si128((__m128i*)(dst + (size_t)i * 2u), _mm_shuffle_epi8(v, shuf16_128));
    }
#endif
#if defined(PAD_SSE2)
    for (; i + 8u <= count; i += 8u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(src + i));
        v = _mm_or_si128(_mm_slli_epi16(v, 8), _mm_srli_epi16(v, 8));
        _mm_storeu_si128((__m128i*)(dst + (size_t)i * 2u), v);
    }
#endif
    for (; i + 4u <= count; i += 4u) {
        uint64_t v;
        memcpy(&v, src + i, sizeof(v));
        v = ((v & 0x00FF00FF00FF00FFULL) << 8) | ((v & 0xFF00FF00FF00FF00ULL) >> 8);
        memcpy(dst + (size_t)i * 2u, &v, sizeof(v));
    }
    for (; i < count; i++) {
        u16 w = ps3_bswap16(src[i]);
        memcpy(dst + (size_t)i * 2u, &w, 2);
    }
}

static inline void pad_bswap32_to_buf(u8* dst, const u32* src, u32 count)
{
    u32 i = 0;
#if defined(PAD_NEON)
    for (; i + 4u <= count; i += 4u) {
        uint32x4_t v = vld1q_u32(src + i);
        vst1q_u8(dst + (size_t)i * 4u, vrev32q_u8(vreinterpretq_u8_u32(v)));
    }
#endif
#if defined(PAD_AVX2)
    const __m256i shuf32 = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    for (; i + 8u <= count; i += 8u) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(src + i));
        _mm256_storeu_si256((__m256i*)(dst + (size_t)i * 4u), _mm256_shuffle_epi8(v, shuf32));
    }
#endif
#if defined(PAD_SSSE3)
    const __m128i shuf32_128 = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    for (; i + 4u <= count; i += 4u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(src + i));
        _mm_storeu_si128((__m128i*)(dst + (size_t)i * 4u), _mm_shuffle_epi8(v, shuf32_128));
    }
#endif
#if defined(PAD_SSE2)
    for (; i + 4u <= count; i += 4u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(src + i));
        v = _mm_or_si128(_mm_slli_epi16(v, 8), _mm_srli_epi16(v, 8));
        v = _mm_shufflelo_epi16(v, _MM_SHUFFLE(2, 3, 0, 1));
        v = _mm_shufflehi_epi16(v, _MM_SHUFFLE(2, 3, 0, 1));
        _mm_storeu_si128((__m128i*)(dst + (size_t)i * 4u), v);
    }
#endif
    for (; i < count; i++) {
        u32 w = ps3_bswap32(src[i]);
        memcpy(dst + (size_t)i * 4u, &w, 4);
    }
}

/* Fast reservation probe for a small guest store: exact when the SPU bitmap
 * is armed, and route-to-slow on the weak-sentinel standalone build without
 * pulling cross-TU calls into the hot writers. */
static PAD_FORCEINLINE int pad_block_maybe_reserved(u32 ea, u32 n)
{
    const u32 last = (ea + (n - 1u)) & ~127u;
    for (u32 line = ea & ~127u; ; line += 128u) {
        if (PPU_MEM_UNLIKELY(ppu_mem_coh_maybe_(line))) return 1;
        if (line == last) return 0;
    }
}

/* Cold half of the batched big-endian struct writer: watched ranges, active
 * reservation-break mode and SPU-reserved lines keep their exact semantics. */
static PAD_NOINLINE void pad_vm_write_be32_struct_slow(u32 ea, const u32* host_words, u32 nwords)
{
    const size_t nbytes = (size_t)nwords * 4u;
    if (PPU_MEM_UNLIKELY(g_ww_hi && ea < g_ww_hi && (u64)ea + nbytes > g_ww_lo)) {
        for (u32 i = 0; i < nwords; i++)
            PS3_WW_CHECK(ea + i * 4u, host_words[i], 4);
    }
    u8* dst = vm_ptr8(ea);
    uint32_t first_hit = 0;
    const int reserved = PPU_MEM_UNLIKELY(vm_block_first_reserved(ea, nbytes, &first_hit));
    if (reserved) spu_lockline_lock();
    pad_bswap32_to_buf(dst, host_words, nwords);
    if (reserved) {
        vm_block_notify_from(first_hit, ea, nbytes);
        spu_lockline_unlock();
    }
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) {
        for (u32 i = 0; i < nwords; i++)
            ppu_resv_break_store(ea + i * 4u);
    }
}

/* Batch-write a host-prepared big-endian struct directly into guest memory
 * with one coherence check and one lock-line notification instead of a staging
 * buffer plus a second copy, while preserving PPU_WWATCH and reservation-break
 * behavior when active. */
static PAD_FORCEINLINE void pad_vm_write_be32_struct(u32 ea, const u32* host_words, u32 nwords)
{
    const size_t nbytes = (size_t)nwords * 4u;
    if (PPU_MEM_UNLIKELY((g_ww_hi && ea < g_ww_hi && (u64)ea + nbytes > g_ww_lo) ||
                         g_resv_store_active > 0 ||
                         pad_block_maybe_reserved(ea, (u32)nbytes))) {
        pad_vm_write_be32_struct_slow(ea, host_words, nwords);
        return;
    }
    pad_bswap32_to_buf(vm_ptr8(ea), host_words, nwords);
}

/* Zero an even byte count (<= 132) with fixed-size blocks so the compiler
 * emits vector/word stores instead of a slow inlined rep stos for guest-tail
 * zeroing. */
static PAD_FORCEINLINE void pad_zero_tail(u8* d, u32 nbytes)
{
    if (nbytes >= 64) { memset(d, 0, 64); d += 64; nbytes -= 64; }
    if (nbytes >= 64) { memset(d, 0, 64); d += 64; nbytes -= 64; }
    if (nbytes >= 32) { memset(d, 0, 32); d += 32; nbytes -= 32; }
    if (nbytes >= 16) { memset(d, 0, 16); d += 16; nbytes -= 16; }
    if (nbytes >= 8)  { uint64_t z = 0; memcpy(d, &z, 8); d += 8; nbytes -= 8; }
    if (nbytes >= 4)  { uint32_t z = 0; memcpy(d, &z, 4); d += 4; nbytes -= 4; }
    if (nbytes >= 2)  { uint16_t z = 0; memcpy(d, &z, 2); d += 2; nbytes -= 2; }
    if (nbytes) *d = 0;
}

/* Marshal the fixed-size CellPadData packet directly to guest memory (one
 * big-endian length word + 64 big-endian u16 slots, unused tail zeroed) with
 * the same SPU lock-line coherence and reservation-break semantics as
 * vm_memcpy_to, without a 132-byte stack bounce buffer. */
static PAD_NOINLINE void pad_pack_pad_packet_slow(u8* dst, u32 be_len, const u16* buttons, u32 active_codes)
{
    memcpy(dst, &be_len, 4u);
    switch (active_codes) {
    case 20u:  /* PRESS_ON */
        pad_bswap16_to_buf(dst + 4u, buttons, 20u);
        pad_zero_tail(dst + 4u + 40u, (CELL_PAD_MAX_CODES - 20u) * 2u);
        break;
    case 24u:  /* SENSOR_ON */
        pad_bswap16_to_buf(dst + 4u, buttons, 24u);
        pad_zero_tail(dst + 4u + 48u, (CELL_PAD_MAX_CODES - 24u) * 2u);
        break;
    case CELL_PAD_MAX_CODES:  /* title filter expanded the packet to all slots */
        pad_bswap16_to_buf(dst + 4u, buttons, CELL_PAD_MAX_CODES);
        break;
    default:
        if (active_codes)
            pad_bswap16_to_buf(dst + 4u, buttons, active_codes);
        if (active_codes < CELL_PAD_MAX_CODES)
            pad_zero_tail(dst + 4u + (size_t)active_codes * 2u,
                          (CELL_PAD_MAX_CODES - active_codes) * 2u);
        break;
    }
}

static PAD_FORCEINLINE void pad_pack_pad_packet(u8* dst, u32 be_len, const u16* buttons, u32 active_codes)
{
    if (PAD_LIKELY(active_codes == 8u)) {   /* default digital + analog packet */
        memcpy(dst, &be_len, 4u);
        pad_bswap16_to_buf(dst + 4u, buttons, 8u);
        pad_zero_tail(dst + 4u + 16u, (CELL_PAD_MAX_CODES - 8u) * 2u);
        return;
    }
    pad_pack_pad_packet_slow(dst, be_len, buttons, active_codes);
}

static PAD_FORCEINLINE void pad_vm_write_pad_packet(u32 ea, s32 len, const u16* buttons, u32 active_codes)
{
    const size_t total = 4u + (size_t)CELL_PAD_MAX_CODES * 2u;
    const u32 be_len = ps3_bswap32((u32)len);
    u8* dst = vm_ptr8(ea);
    uint32_t first_hit = 0;
    const int reserved = PPU_MEM_UNLIKELY(vm_block_first_reserved(ea, total, &first_hit));
    if (reserved) spu_lockline_lock();
    pad_pack_pad_packet(dst, be_len, buttons, active_codes);
    if (reserved) {
        vm_block_notify_from(first_hit, ea, total);
        spu_lockline_unlock();
    }
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) ppu_resv_break_store(ea);
}

/* Cold half of the fast default-setting packet writer: SPU-reserved lines
 * serialize via the lock-line lock, and active reservation-break mode breaks
 * the packet's first word exactly as the common path does. */
static PAD_NOINLINE void pad_vm_write_pad_packet_default_slow(u32 ea, s32 len,
                                                              u32 w1, u32 w2, u32 w3)
{
    const size_t total = 4u + (size_t)CELL_PAD_MAX_CODES * 2u;
    const u32 be_len = ps3_bswap32((u32)len);
    const u32 w0 = ps3_bswap32(0x00000074u);
    u8* const dst = vm_ptr8(ea);
    uint32_t first_hit = 0;
    const int reserved = PPU_MEM_UNLIKELY(vm_block_first_reserved(ea, total, &first_hit));
    if (reserved) spu_lockline_lock();
    memcpy(dst, &be_len, 4u);
    memcpy(dst + 4u, &w0, 4u);
    memcpy(dst + 8u, &w1, 4u);
    memcpy(dst + 12u, &w2, 4u);
    memcpy(dst + 16u, &w3, 4u);
    pad_zero_tail(dst + 20u, (CELL_PAD_MAX_CODES - 8u) * 2u);
    if (reserved) {
        vm_block_notify_from(first_hit, ea, total);
        spu_lockline_unlock();
    }
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) ppu_resv_break_store(ea);
}

static PAD_FORCEINLINE void pad_vm_write_pad_packet_default(u32 ea, s32 len,
                                                            u16 d1, u16 d2,
                                                            u8 rx, u8 ry, u8 lx, u8 ly)
{
    const size_t total = 4u + (size_t)CELL_PAD_MAX_CODES * 2u;
    const u32 w1 = ps3_bswap32(((u32)d1 << 16) | (u32)d2);
    const u32 w2 = ps3_bswap32(((u32)rx << 16) | (u32)ry);
    const u32 w3 = ps3_bswap32(((u32)lx << 16) | (u32)ly);
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0 ||
                         pad_block_maybe_reserved(ea, (u32)total))) {
        pad_vm_write_pad_packet_default_slow(ea, len, w1, w2, w3);
        return;
    }
    const u32 be_len = ps3_bswap32((u32)len);
    const u32 w0 = ps3_bswap32(0x00000074u);
    u8* const dst = vm_ptr8(ea);
    memcpy(dst, &be_len, 4u);
    memcpy(dst + 4u, &w0, 4u);
    memcpy(dst + 8u, &w1, 4u);
    memcpy(dst + 12u, &w2, 4u);
    memcpy(dst + 16u, &w3, 4u);
    pad_zero_tail(dst + 20u, (CELL_PAD_MAX_CODES - 8u) * 2u);
}

static inline void pad_vm_zero_pad_packet(u32 ea)
{
    const size_t total = 4u + (size_t)CELL_PAD_MAX_CODES * 2u;
    u8* dst = vm_ptr8(ea);
    uint32_t first_hit = 0;
    const int reserved = PPU_MEM_UNLIKELY(vm_block_first_reserved(ea, total, &first_hit));
    if (reserved) spu_lockline_lock();
    pad_zero_tail(dst, (u32)total);
    if (reserved) {
        vm_block_notify_from(first_hit, ea, total);
        spu_lockline_unlock();
    }
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0)) ppu_resv_break_store(ea);
}

/* PPU_WWATCH cold logging for the all-zero (disconnected / invalid port)
 * packet: same 4-byte length word and 2-byte slot widths as the general path. */
static PAD_NOINLINE void pad_zero_packet_watch(u32 ea)
{
    PS3_WW_CHECK(ea + 0, 0u, 4);
    for (u32 i = 0; i < CELL_PAD_MAX_CODES; i++)
        PS3_WW_CHECK(ea + 4u + i * 2u, 0u, 2);
}

/* Disconnected / out-of-host-table port: the whole CellPadData is zeros
 * (len=0, no active codes), independent of env overrides and fresh/latch
 * state.  Keep it out of the struct-building outlined path so polling every
 * absent port costs a compact guarded zero-fill instead of a canary frame. */
static PAD_NOINLINE s32 pad_getdata_zero_packet(u32 ea)
{
    const u32 packet_bytes = 4u + (u32)CELL_PAD_MAX_CODES * 2u;
    if (PPU_MEM_UNLIKELY(g_ww_hi && ea < g_ww_hi && (u64)ea + packet_bytes > g_ww_lo))
        pad_zero_packet_watch(ea);
    pad_vm_zero_pad_packet(ea);
    return CELL_OK;
}

/* Consolidated env-var bitmask for cellPadGetData so normal gameplay pays a
 * single branch instead of 8 separate static-int env checks per poll. */
enum {
    PAD_ENV_YDKJ_INJECT   = 1u << 0,
    PAD_ENV_AUTOPRESS     = 1u << 1,
    PAD_ENV_SCRIPT        = 1u << 2,
    PAD_ENV_FILE          = 1u << 3,
    PAD_ENV_STICK         = 1u << 4,
    PAD_ENV_SWEEP         = 1u << 5,
    PAD_ENV_ALWAYS_CHANGE = 1u << 6,
    PAD_ENV_MEMCMD        = 1u << 7,
    PAD_ENV_INITED        = 1u << 31,
    /* Scripted/bench overrides handled by pad_apply_env_overrides (YDKJ is
     * handled separately before the connected-port check). */
    PAD_ENV_OVERRIDE_MASK = PAD_ENV_AUTOPRESS | PAD_ENV_SCRIPT |
                            PAD_ENV_FILE | PAD_ENV_STICK |
                            PAD_ENV_SWEEP | PAD_ENV_MEMCMD
};
static u32 s_pad_env_flags = 0;

static PAD_NOINLINE u32 pad_init_env_flags(void)
{
    u32 f = PAD_ENV_INITED;
    if (getenv("YDKJ_INJECT_PAD")) { f |= PAD_ENV_YDKJ_INJECT; }
    if (getenv("PAD_AUTOPRESS"))   { f |= PAD_ENV_AUTOPRESS; }
    { const char* e = getenv("PAD_SCRIPT"); if (e && *e) f |= PAD_ENV_SCRIPT; }
    { const char* e = getenv("PAD_FILE");   if (e && *e) f |= PAD_ENV_FILE; }
    if (getenv("PAD_STICK"))       { f |= PAD_ENV_STICK; }
    { const char* e = getenv("PAD_SWEEP");  if (e && atoi(e) > 0) f |= PAD_ENV_SWEEP; }
    if (getenv("PAD_ALWAYS_CHANGE")) { f |= PAD_ENV_ALWAYS_CHANGE; }
    { const char* e = getenv("MEMCMD");     if (e && *e) f |= PAD_ENV_MEMCMD; }
    s_pad_env_flags = f;
    return f;
}

/* YDKJ_INJECT_PAD: the game's wait loop polls the pad (cellPadSetActDirect /
 * GetData) -- if it's parked on a "press button" prompt after loading, no
 * host input means it waits forever. Inject a real button PULSE (CROSS+START+
 * CIRCLE) so it advances. Legit input simulation, not forged pixels.
 * NOTE: cache getenv() -- this runs on every poll from multiple threads, and the
 * uncached version crashed deterministically (varying fault address = race). Every
 * other probe in this tree uses the cached `static int x=-1` pattern; match it. */
static PAD_NOINLINE void pad_ydkj_inject(u32 port_no)
{
    static int  s_inj   = -1;
    static u16  s_btn   = 0x0008u;   /* default START */
    static long s_delay = 3000;
    if (s_inj < 0) {
        s_inj = 1;
        const char* be = getenv("YDKJ_PAD_BTN");   if (be) s_btn   = (u16)strtoul(be,0,0);
        const char* de = getenv("YDKJ_PAD_DELAY"); if (de) s_delay = strtol(de,0,0);
    }
    static long _pc = 0; _pc++;
    static int     s_armed = 0;
    static clock_t s_t0    = 0;
    if (!s_armed) {
        if ((_pc & 0xFF) == 0) {
            if (!s_t0) s_t0 = clock();
            else if ((double)(clock() - s_t0) / (double)CLOCKS_PER_SEC >= (double)s_delay) s_armed = 1;
        }
        return;
    }
    u16 btn = s_btn; long delay = 0;
    /* Delay past init, then a single clean pulse every ~180 calls (press 15, release 165). */
    if (_pc > delay) {
        long ph = (_pc - delay) % 180;
        if (ph < 15) s_host_state[port_no].buttons |= btn;
        else         s_host_state[port_no].buttons &= ~btn;
        s_host_state[port_no].connected = 1;
    }
}

static PAD_NOINLINE void pad_script_log_summary(int n_ev)
{
    printf("[cellPad] PAD_SCRIPT: %d event(s)\n", n_ev);
}
static PAD_NOINLINE void pad_script_log_press(double t, unsigned mask)
{
    printf("[cellPad] PAD_SCRIPT t=%.1fs press 0x%04X\n", t, mask);
}
static PAD_NOINLINE void pad_file_log_sticks(const int sv[4])
{
    printf("[cellPad] PAD_FILE sticks %d %d %d %d\n", sv[0], sv[1], sv[2], sv[3]);
    fflush(stdout);
}
static PAD_NOINLINE void pad_file_log_press(unsigned m)
{
    printf("[cellPad] PAD_FILE press 0x%04X\n", m);
    fflush(stdout);
}
static PAD_NOINLINE void pad_sweep_log(int k, const unsigned char s[4])
{
    fprintf(stderr, "[PADSWEEP] step %d: l=(%u,%u) r=(%u,%u)\n",
            k, s[0], s[1], s[2], s[3]);
}

static PAD_NOINLINE void pad_apply_env_overrides(u32 port_no, u32 env_flags,
                                                 PadHostState* hs, CellPadData* data)
{
    /* PAD_AUTOPRESS */
    if (env_flags & PAD_ENV_AUTOPRESS) {
        static unsigned s_apn = 0;
        if (port_no == 0) {
            unsigned ph = s_apn++ % 240;
            if (ph < 12)
                data->button[CELL_PAD_BTN_OFFSET_DIGITAL2] |= 0x40;   /* CROSS */
            else if (ph >= 120 && ph < 132)
                data->button[CELL_PAD_BTN_OFFSET_DIGITAL1] |= 0x08;   /* START */
        }
    }

    /* PAD_SCRIPT */
    if (env_flags & PAD_ENV_SCRIPT) {
        static int s_sc = -1;
        static struct { double t; unsigned mask; } ev[32]; static int n_ev = 0;
        static unsigned long long t0 = 0;
        if (s_sc < 0) {
            s_sc = 1; t0 = GetTickCount64();
            const char* p = getenv("PAD_SCRIPT");
            while (p && *p && n_ev < 32) {
                double t = strtod(p, (char**)&p);
                if (*p == ':') p++;
                unsigned m = (unsigned)strtoul(p, (char**)&p, 0);
                ev[n_ev].t = t; ev[n_ev].mask = m; n_ev++;
                while (*p == ',' || *p == ' ') p++;
            }
            pad_script_log_summary(n_ev);
        }
        if (port_no == 0) {
            double now = (double)(GetTickCount64() - t0) / 1000.0;
            static int fired[32], held[32];
            for (int i = 0; i < n_ev; i++) {
                if (!fired[i] && now >= ev[i].t) { fired[i] = 1; held[i] = 40; }
                if (held[i] > 0) {
                    held[i]--;
                    data->button[CELL_PAD_BTN_OFFSET_DIGITAL1] |= (u16)(ev[i].mask & 0xFF);
                    data->button[CELL_PAD_BTN_OFFSET_DIGITAL2] |= (u16)((ev[i].mask >> 8) & 0xFF);
                    static int said[32];
                    if (!said[i]) { said[i] = 1;
                        pad_script_log_press(ev[i].t, ev[i].mask); }
                }
            }
        }
    }

    if ((env_flags & PAD_ENV_MEMCMD) && port_no == 0) pad_memcmd_poll();

    /* PAD_FILE */
    if ((env_flags & PAD_ENV_FILE) && port_no == 0) {
        static int s_pf = -1; static char pf_path[512];
        static unsigned held_mask = 0; static int held_n = 0;
        if (s_pf < 0) { const char* e = getenv("PAD_FILE");
                        s_pf = (e && *e) ? 1 : 0;
                        if (s_pf) { strncpy(pf_path, e, sizeof pf_path - 1); pf_path[sizeof pf_path - 1] = 0; } }
        static unsigned long long pf_next = 0; const unsigned long long pf_now = GetTickCount64();
        if (held_n <= 0 && pf_now >= pf_next) {
            pf_next = pf_now + 50;
            FILE* f = fopen(pf_path, "rb");
            if (f) {
                char buf[96]; buf[0] = 0; int took = 0;
                if (fgets(buf, sizeof buf, f)) {
                    char* rest;
                    unsigned m = (unsigned)strtoul(buf, &rest, 0);
                    int n = (int)strtol(rest, &rest, 0);
                    int sv[4], ns = sscanf(rest, "%d %d %d %d", &sv[0], &sv[1], &sv[2], &sv[3]);
                    if (ns == 4) { for (int k = 0; k < 4; k++) g_pf_stick[k] = (unsigned char)(sv[k] < 0 ? 0 : sv[k] > 255 ? 255 : sv[k]);
                                   g_pf_stick_on = 1; took = 1;
                                   pad_file_log_sticks(sv); }
                    if (m) { held_mask = m; held_n = n > 0 ? n : 40; took = 1;
                             pad_file_log_press(m); }
                }
                fclose(f);
                if (took) { FILE* w = fopen(pf_path, "wb"); if (w) fclose(w); }
            }
        }
        g_pad_file_held = held_n > 0 ? held_mask : 0;
        if (held_n > 0) { held_n--;
            data->button[CELL_PAD_BTN_OFFSET_DIGITAL1] |= (u16)(held_mask & 0xFF);
            data->button[CELL_PAD_BTN_OFFSET_DIGITAL2] |= (u16)((held_mask >> 8) & 0xFF); }
    }

    /* PAD_STICK */
    if (env_flags & PAD_ENV_STICK) {
        static int s_st = -1;
        static unsigned char s_v[4] = {128,128,128,128};
        static double s_from = 0, s_until = 1e30; static unsigned long long s_t0 = 0;
        if (s_st < 0) { const char* e = getenv("PAD_STICK");
            s_st = 1;
            if (e) { int a=128,b=128,c=128,d=128;
                     s_t0 = GetTickCount64();
                     sscanf(e, "%d,%d,%d,%d,%lf,%lf", &a,&b,&c,&d,&s_from,&s_until);
                     s_v[0]=(unsigned char)a; s_v[1]=(unsigned char)b;
                     s_v[2]=(unsigned char)c; s_v[3]=(unsigned char)d; } }
        const double el = (double)(GetTickCount64() - s_t0) / 1000.0;
        if (el >= s_from && el < s_until) {
            hs->analog_lx = s_v[0]; hs->analog_ly = s_v[1];
            hs->analog_rx = s_v[2]; hs->analog_ry = s_v[3];
            hs->connected = 1;
        }
    }

    /* PAD_SWEEP */
    if (env_flags & PAD_ENV_SWEEP) {
        static int sw = -1; static clock_t t0 = 0;
        if (sw < 0) { const char* e = getenv("PAD_SWEEP");
                      sw = e ? atoi(e) : 0; if (sw < 0) sw = 0; }
        if (sw) {
            static const unsigned char steps[9][4] = {
                {128,128,128,128},
                {128,  0,128,128}, {128,255,128,128},
                {  0,128,128,128}, {255,128,128,128},
                {128,128,128,  0}, {128,128,128,255},
                {128,128,  0,128}, {128,128,255,128},
            };
            if (!t0) t0 = clock();
            long el = (long)((double)(clock() - t0) / (double)CLOCKS_PER_SEC);
            int k = (int)((el / (sw > 0 ? sw : 1)) % 9);
            hs->analog_lx = steps[k][0]; hs->analog_ly = steps[k][1];
            hs->analog_rx = steps[k][2]; hs->analog_ry = steps[k][3];
            hs->connected = 1;
            { static int lastk = -1;
              if (k != lastk) { lastk = k;
                pad_sweep_log(k, steps[k]); } }
        }
    }
}

static unsigned long long s_pad_hb_n = 0, s_pad_hb_t = 0;
static PAD_NOINLINE void pad_getdata_heartbeat_slow(unsigned long long n)
{
    const unsigned long long now = pad_now_ms();
    if (!s_pad_hb_t) s_pad_hb_t = now;
    else if (now - s_pad_hb_t >= 10000) {
        s_pad_hb_t = now;
        printf("[cellPad] heartbeat: %llu GetData calls so far, port0 buttons=0x%04X connected=%d\n",
               n, (unsigned)s_host_state[0].buttons, s_host_state[0].connected);
        fflush(stdout);
    }
}
static PAD_NOINLINE void pad_getdata_log_start(u32 port_no)
{
    printf("[cellPad] GetData polling begins (port %u)\n", port_no);
}
static PAD_NOINLINE void pad_latched_press_log(u16 eff_btns)
{
    static int said = 0;
    if (said < 5) {
        said++;
        printf("[cellPad] delivered a latched press 0x%04X (released before this read)\n", eff_btns);
        fflush(stdout);
    }
}

/* Intro FMV skip state, shared with the outlined slow path. */
static int s_pad_intro_prev = 0;
static int s_pad_intro_req = 0;
static int s_pad_intro_was_open = 0;
static unsigned long long s_pad_intro_suppress_until = 0;
static PAD_NOINLINE void pad_intro_skip_apply(u16* d1p, u16* d2p, int intro_open, int want_skip)
{
    if (intro_open) {
        if (want_skip && !s_pad_intro_prev)
            s_pad_intro_req = 1;
        if (s_pad_intro_req && g_pad_intro_skip_fn) {
            if (g_pad_intro_skip_fn()) {
                s_pad_intro_req = 0;
                s_pad_intro_suppress_until = pad_now_ms() + 300ULL;
            }
        }
        if (want_skip || s_pad_intro_req) {
            *d1p &= (u16)~(CELL_PAD_CTRL_START & 0xFFu);
            *d2p &= (u16)~((CELL_PAD_CTRL_CROSS >> 8) & 0xFFu);
        }
    } else {
        if (PAD_UNLIKELY(s_pad_intro_was_open && s_pad_intro_req))
            s_pad_intro_suppress_until = pad_now_ms() + 300ULL;
        s_pad_intro_req = 0;
        if (PAD_UNLIKELY(s_pad_intro_suppress_until != 0ULL)) {
            if (pad_now_ms() < s_pad_intro_suppress_until) {
                *d1p &= (u16)~(CELL_PAD_CTRL_START & 0xFFu);
                *d2p &= (u16)~((CELL_PAD_CTRL_CROSS >> 8) & 0xFFu);
            } else {
                s_pad_intro_suppress_until = 0ULL;
            }
        }
    }
}

static PAD_NOINLINE s32 pad_getdata_outlined(u32 port_no, u32 env_flags, u32 ea, int gate)
{
    /* Build only the populated prefix in _d; tail bytes of be_buf are zeroed once.
     * cellPadGetData routes disconnected / out-of-range ports to the all-zero
     * packet path first, so this builder only sees a valid host-table port. */
    CellPadData _d; CellPadData* data = &_d;
    u32 active_codes;
    u16 latched_used = 0;

    /* port 0 is always a valid (virtual) pad; s_host_state[0] is neutral if no
     * physical device, which yields no-buttons-pressed data below. */
    {
    PadHostState* hs = &s_host_state[port_no];
    /* An in-game system dialog (libs/video/rsx_ui_overlay.c) owns the pad while it is up, as on
     * hardware: the title sees a neutral pad, and the press that answered the dialog (held, or
     * latched) never reaches it. */
    int pad_gate_block = 0;
    {
      static PadHostState s_neutral = {
          .connected = 1,
          .analog_lx = 128, .analog_ly = 128, .analog_rx = 128, .analog_ry = 128
      };
      if (PAD_UNLIKELY(gate)) {
          if (PAD_LATCH_PEEK(port_no)) (void)PAD_LATCH_TAKE(port_no);
          if (gate == 1) { s_neutral.connected = hs->connected; hs = &s_neutral; pad_gate_block = 1; }
      } }
    u32 setting = s_port_setting[port_no];

    /* Determine data length and populated button[] prefix based on port settings */
    s32 len = CELL_PAD_LEN_CHANGE_DEFAULT;
    active_codes = 8u;
    if (setting & CELL_PAD_SETTING_SENSOR_ON) {
        len = CELL_PAD_LEN_CHANGE_SENSOR_ON;
        active_codes = 24u;
    } else if (setting & CELL_PAD_SETTING_PRESS_ON) {
        len = CELL_PAD_LEN_CHANGE_PRESS_ON;
        active_codes = 20u;
    }
    if (PAD_UNLIKELY(g_pad_filter != NULL)) {
        memset(data->button + active_codes, 0,
               (size_t)(CELL_PAD_MAX_CODES - active_codes) * sizeof(u16));
        active_codes = CELL_PAD_MAX_CODES;
    }
    if (setting & CELL_PAD_SETTING_SENSOR_ON) {
        /* Zero pressure slots when SENSOR_ON is set without PRESS_ON. */
        if (!(setting & CELL_PAD_SETTING_PRESS_ON))
            memset(data->button + 8, 0, 12u * sizeof(u16));
    }

    data->len = len;
    /* button[0] is reserved and 0 on hardware; button[1] carries the pad mode
     * in its high nibble (0x7) and len/2 in its low one. GH3 drops any packet
     * whose button[0] is non-zero -- with len (8) there, every press was
     * received and thrown away, and "Press any button" never advanced. */
    data->button[0] = 0;
    data->button[1] = (u16)(0x70 | ((len / 2) & 0xF));

    /* Digital buttons. hs->buttons packs both halves into one 16-bit mask
     * (SELECT=bit0..LEFT=bit7 = DIGITAL1; L2=bit8..SQUARE=bit15 = DIGITAL2). */
    latched_used = pad_gate_block ? 0 : PAD_LATCH_PEEK(port_no);
    u16 eff_btns = (u16)(hs->buttons | latched_used);
    data->button[CELL_PAD_BTN_OFFSET_DIGITAL1] = (u16)(eff_btns & 0xFF);
    data->button[CELL_PAD_BTN_OFFSET_DIGITAL2] = (u16)((eff_btns >> 8) & 0xFF);
    if (PAD_UNLIKELY(eff_btns && !hs->buttons))
        pad_latched_press_log(eff_btns);

    if (PAD_UNLIKELY(env_flags & PAD_ENV_OVERRIDE_MASK))
        pad_apply_env_overrides(port_no, env_flags, hs, data);

    /* Title per-frame hook (rsx_ui_trainer.h): the game's main PPU thread inside an HLE call, between frames. */
    if (port_no == 0 && PAD_UNLIKELY(g_pad_title_tick_fn)) g_pad_title_tick_fn();

    data->button[CELL_PAD_BTN_OFFSET_ANALOG_RIGHT_X] = hs->analog_rx;
    data->button[CELL_PAD_BTN_OFFSET_ANALOG_RIGHT_Y] = hs->analog_ry;
    data->button[CELL_PAD_BTN_OFFSET_ANALOG_LEFT_X]  = hs->analog_lx;
    data->button[CELL_PAD_BTN_OFFSET_ANALOG_LEFT_Y]  = hs->analog_ly;
    if (port_no == 0 && PAD_UNLIKELY(g_pf_stick_on)) {   /* v219 PAD_FILE stick hold */
        data->button[CELL_PAD_BTN_OFFSET_ANALOG_LEFT_X]  = g_pf_stick[0];
        data->button[CELL_PAD_BTN_OFFSET_ANALOG_LEFT_Y]  = g_pf_stick[1];
        data->button[CELL_PAD_BTN_OFFSET_ANALOG_RIGHT_X] = g_pf_stick[2];
        data->button[CELL_PAD_BTN_OFFSET_ANALOG_RIGHT_Y] = g_pf_stick[3];
    }
    if (port_no == 0 && PAD_UNLIKELY(s_mc_btn)) {   /* v219 MEMCMD goto: jump / let go */
        data->button[CELL_PAD_BTN_OFFSET_DIGITAL1] |= (u16)(s_mc_btn & 0xFF);
        data->button[CELL_PAD_BTN_OFFSET_DIGITAL2] |= (u16)((s_mc_btn >> 8) & 0xFF);
    }

    if (PAD_UNLIKELY(g_pad_filter))
        g_pad_filter(port_no, data->button, data->len);
    /* Intro FMV skip (splash_*.bik / infamous_logo*.bik): pressing Enter (or Start)
     * invokes the title's clean movie-stop hook and suppresses leaking the keypress
     * into the immediately following autosave dialog or title screen. */
    if (port_no == 0) {
        const int intro_open = (g_fs_intro_fmv_open > 0);
        const int want_skip = (s_kbm_enter_down != 0) ||
                              ((data->button[CELL_PAD_BTN_OFFSET_DIGITAL1] & CELL_PAD_CTRL_START) != 0);
        if (PAD_UNLIKELY(intro_open || s_pad_intro_was_open || s_pad_intro_req ||
                         s_pad_intro_suppress_until != 0ULL)) {
            pad_intro_skip_apply(&data->button[CELL_PAD_BTN_OFFSET_DIGITAL1],
                                 &data->button[CELL_PAD_BTN_OFFSET_DIGITAL2],
                                 intro_open, want_skip);
        }
        s_pad_intro_was_open = intro_open;
        s_pad_intro_prev = want_skip;
    }
    if (port_no == 0) {
        g_pad_title_lstick[0] = (unsigned char)data->button[CELL_PAD_BTN_OFFSET_ANALOG_LEFT_X];
        g_pad_title_lstick[1] = (unsigned char)data->button[CELL_PAD_BTN_OFFSET_ANALOG_LEFT_Y];
        g_pad_title_digital = (((unsigned)data->button[CELL_PAD_BTN_OFFSET_DIGITAL2] & 0xFFu) << 8) |
                              ((unsigned)data->button[CELL_PAD_BTN_OFFSET_DIGITAL1] & 0xFFu);
    }

    /* Pressure-sensitive buttons (only meaningful if PRESS_ON) */
    if (setting & CELL_PAD_SETTING_PRESS_ON) {
        data->button[CELL_PAD_BTN_OFFSET_PRESS_RIGHT]    = hs->press_right;
        data->button[CELL_PAD_BTN_OFFSET_PRESS_LEFT]     = hs->press_left;
        data->button[CELL_PAD_BTN_OFFSET_PRESS_UP]       = hs->press_up;
        data->button[CELL_PAD_BTN_OFFSET_PRESS_DOWN]     = hs->press_down;
        data->button[CELL_PAD_BTN_OFFSET_PRESS_TRIANGLE] = hs->press_triangle;
        data->button[CELL_PAD_BTN_OFFSET_PRESS_CIRCLE]   = hs->press_circle;
        data->button[CELL_PAD_BTN_OFFSET_PRESS_CROSS]    = hs->press_cross;
        data->button[CELL_PAD_BTN_OFFSET_PRESS_SQUARE]   = hs->press_square;
        data->button[CELL_PAD_BTN_OFFSET_PRESS_L1]       = hs->press_l1;
        data->button[CELL_PAD_BTN_OFFSET_PRESS_R1]       = hs->press_r1;
        data->button[CELL_PAD_BTN_OFFSET_PRESS_L2]       = hs->trigger_l2;
        data->button[CELL_PAD_BTN_OFFSET_PRESS_R2]       = hs->trigger_r2;
        const u16 d1 = data->button[CELL_PAD_BTN_OFFSET_DIGITAL1];
        const u16 d2 = data->button[CELL_PAD_BTN_OFFSET_DIGITAL2];
        if (d1) {
            if (d1 & 0x20) data->button[CELL_PAD_BTN_OFFSET_PRESS_RIGHT] = 255;
            if (d1 & 0x80) data->button[CELL_PAD_BTN_OFFSET_PRESS_LEFT]  = 255;
            if (d1 & 0x10) data->button[CELL_PAD_BTN_OFFSET_PRESS_UP]    = 255;
            if (d1 & 0x40) data->button[CELL_PAD_BTN_OFFSET_PRESS_DOWN]  = 255;
        }
        if (d2) {
            if (d2 & 0x10) data->button[CELL_PAD_BTN_OFFSET_PRESS_TRIANGLE] = 255;
            if (d2 & 0x20) data->button[CELL_PAD_BTN_OFFSET_PRESS_CIRCLE]   = 255;
            if (d2 & 0x40) data->button[CELL_PAD_BTN_OFFSET_PRESS_CROSS]    = 255;
            if (d2 & 0x80) data->button[CELL_PAD_BTN_OFFSET_PRESS_SQUARE]   = 255;
            if (d2 & 0x04) data->button[CELL_PAD_BTN_OFFSET_PRESS_L1]       = 255;
            if (d2 & 0x08) data->button[CELL_PAD_BTN_OFFSET_PRESS_R1]       = 255;
            if (d2 & 0x01) data->button[CELL_PAD_BTN_OFFSET_PRESS_L2]       = 255;
            if (d2 & 0x02) data->button[CELL_PAD_BTN_OFFSET_PRESS_R2]       = 255;
        }
    }

    /* Sensor data (only meaningful if SENSOR_ON) */
    if (setting & CELL_PAD_SETTING_SENSOR_ON) {
        data->button[CELL_PAD_BTN_OFFSET_SENSOR_X] = 512;
        data->button[CELL_PAD_BTN_OFFSET_SENSOR_Y] = 399; /* gravity */
        data->button[CELL_PAD_BTN_OFFSET_SENSOR_Z] = 512;
        data->button[CELL_PAD_BTN_OFFSET_SENSOR_G] = 512;
    }
    }  /* end connected block */

    {
        if (!(env_flags & PAD_ENV_ALWAYS_CHANGE) && port_no < PAD_MAX_HOST_PORTS && data->len) {
            if (!PAD_FRESH_LOAD(port_no)) data->len = 0;   /* nothing new: end the drain */
            else                          PAD_FRESH_STORE(port_no, 0);
        }
        /* Clear only the latched bits delivered in this packet; avoid atomic RMW when idle. */
        if (port_no < PAD_MAX_HOST_PORTS && data->len && latched_used)
            (void)PAD_LATCH_CLEAR(port_no, latched_used);
    }
    {
        const u32 packet_bytes = 4u + (u32)CELL_PAD_MAX_CODES * 2u;
        if (PPU_MEM_UNLIKELY(g_ww_hi && ea < g_ww_hi && (u64)ea + packet_bytes > g_ww_lo)) {
            PS3_WW_CHECK(ea + 0, (u32)data->len, 4);
            for (u32 _i = 0; _i < CELL_PAD_MAX_CODES; _i++) {
                u16 hv = (_i < active_codes) ? data->button[_i] : 0u;
                PS3_WW_CHECK(ea + 4 + _i * 2u, hv, 2);
            }
        }
        pad_vm_write_pad_packet(ea, data->len, data->button, active_codes);
    }
    return CELL_OK;
}

s32 cellPadGetData(u32 port_no, CellPadData* data_guest)
{
    { static int _once = 0;
      if (PAD_UNLIKELY(!_once)) { _once = 1; pad_getdata_log_start(port_no); } }
    if (PAD_UNLIKELY(!s_pad_initialized))
        return CELL_PAD_ERROR_NOT_OPENED;

    if (PAD_UNLIKELY(port_no >= s_max_connect || !data_guest))
        return CELL_PAD_ERROR_INVALID_PARAMETER;

    u32 env_flags = s_pad_env_flags;
    if (PAD_UNLIKELY(!env_flags))
        env_flags = pad_init_env_flags();

    /* Sample the clock only every 1024 polls for the 10 s heartbeat log. */
    if (PAD_UNLIKELY(((++s_pad_hb_n & 0x3FFu) == 0) || !s_pad_hb_t))
        pad_getdata_heartbeat_slow(s_pad_hb_n);

    /* Poll fresh state */
    pad_poll_backend();

    if (PAD_UNLIKELY((env_flags & PAD_ENV_YDKJ_INJECT) != 0 && port_no < PAD_MAX_HOST_PORTS))
        pad_ydkj_inject(port_no);

    const u32 ea = (u32)(uintptr_t)data_guest;
    if (PAD_UNLIKELY(port_no >= PAD_MAX_HOST_PORTS ||
                     (!s_host_state[port_no].connected && port_no != 0)))
        return pad_getdata_zero_packet(ea);

    extern int uiov_pad_gate(void);
    const int gate = uiov_pad_gate();
    const u32 packet_bytes = 4u + (u32)CELL_PAD_MAX_CODES * 2u;
    const int wwatch = PPU_MEM_UNLIKELY(g_ww_hi && ea < g_ww_hi &&
                                        (u64)ea + packet_bytes > g_ww_lo);
    const int port0 = (port_no == 0);
    if (PAD_LIKELY(gate == 0 &&
                   s_port_setting[port_no] == 0 &&
                   (env_flags & ~(u32)(PAD_ENV_INITED | PAD_ENV_ALWAYS_CHANGE)) == 0 &&
                   g_pad_filter == NULL &&
                   !wwatch &&
                   (!port0 || (g_fs_intro_fmv_open <= 0 && !s_pad_intro_was_open &&
                               !s_pad_intro_req && s_pad_intro_suppress_until == 0ULL &&
                               s_kbm_enter_down == 0 && !g_pf_stick_on && s_mc_btn == 0)))) {
        /* Common gameplay packet: default setting, no script/diagnostic hook,
         * no dialog gate and no active intro-FMV skip state. */
        PadHostState* const hs = &s_host_state[port_no];
        const u16 latched_used = PAD_LATCH_PEEK(port_no);
        const u16 eff_btns = (u16)(hs->buttons | latched_used);
        const u16 d1 = (u16)(eff_btns & 0xFF);
        const u16 d2 = (u16)((eff_btns >> 8) & 0xFF);
        if (PAD_UNLIKELY(eff_btns && !hs->buttons))
            pad_latched_press_log(eff_btns);

        /* Title per-frame hook runs before the analog sample, as in the slow path. */
        if (port0 && PAD_UNLIKELY(g_pad_title_tick_fn)) g_pad_title_tick_fn();
        const u8 lx = hs->analog_lx, ly = hs->analog_ly;
        const u8 rx = hs->analog_rx, ry = hs->analog_ry;
        if (port0) {
            /* Keep the intro-skip edge detector armed even when the FMV is closed. */
            s_pad_intro_prev = (d1 & CELL_PAD_CTRL_START) != 0;
            g_pad_title_lstick[0] = lx;
            g_pad_title_lstick[1] = ly;
            g_pad_title_digital = ((unsigned)d2 << 8) | (unsigned)d1;
        }

        s32 len = CELL_PAD_LEN_CHANGE_DEFAULT;
        if (!(env_flags & PAD_ENV_ALWAYS_CHANGE)) {
            if (!PAD_FRESH_LOAD(port_no)) len = 0;
            else                         PAD_FRESH_STORE(port_no, 0);
        }
        if (len && latched_used)
            (void)PAD_LATCH_CLEAR(port_no, latched_used);

        pad_vm_write_pad_packet_default(ea, len, d1, d2, rx, ry, lx, ly);
        return CELL_OK;
    }
    return pad_getdata_outlined(port_no, env_flags, ea, gate);
}

/* cellPadGetInfo (v1 API, NID 0x3AAAD464) — used by PSL1GHT's ioPadGetInfo.
 * Layout (RPCS3 cellPad.h CellPadInfo, all big-endian):
 *   +0x00 u32 max_connect        +0x04 u32 now_connect   +0x08 u32 system_info
 *   +0x0C u16 vendor_id[127]     +0x10A u16 product_id[127] +0x208 u8 status[127]
 *   (CELL_MAX_PADS / PSL1GHT MAX_PADS = 127 -- NOT 7; see below)
 * Leaving this unimplemented let the guest read stack garbage as pad state and
 * run off into the weeds before ever reaching gcm init. */
/* Present a virtual pad on port 0 when nothing physical is attached, the
 * same as cellPadGetInfo2 does.
 *
 * The two entry points disagreed: GetInfo2 carried the fallback and GetInfo
 * did not, so which one a title imports decided whether it believed a
 * controller existed. The Orange Box's chooser imports GetInfo (v1) and
 * never GetInfo2, so it saw zero pads, opened "SIXAXIS wireless controller
 * not detected", took the auto-OK, and opened it again -- forever, before
 * it ever finished booting. Both entry points describe the same hardware
 * and have to answer the same way. */
static PAD_FORCEINLINE u32 pad_info_connected(void)
{
    u32 connected = 0;
    for (u32 i = 0; i < s_max_connect && i < PAD_MAX_HOST_PORTS; i++)
        if (s_host_state[i].connected || i == 0) connected++;
    return connected;
}

static PAD_FORCEINLINE int pad_info_port_on(u32 i)
{
    return (i < s_max_connect && i < PAD_MAX_HOST_PORTS &&
            (s_host_state[i].connected || i == 0));
}

static PAD_NOINLINE s32 pad_getinfo_slow(u32 gaddr)
{
    vm_write32(gaddr + 0x00, s_max_connect);
    vm_write32(gaddr + 0x04, pad_info_connected());
    vm_write32(gaddr + 0x08, 0);                       /* system_info */
    /* CellPadInfo (v1) sizes its arrays by CELL_MAX_PADS = 127, not by the 7
     * ports: vendor_id[127] @0x0C, product_id[127] @0x10A, status[127] @0x208.
     * Packed for 7 ports, status landed at 0x28 and GH3 -- which reads
     * info+0x208+port -- saw port 0 disconnected and never polled the pad. */
    for (u32 i = 0; i < CELL_PAD_MAX_PORT_NUM; i++) {
        const int on = pad_info_port_on(i);
        vm_write16(gaddr + 0x00C + i * 2, on ? 0x054C : 0);   /* vendor: Sony  */
        vm_write16(gaddr + 0x10A + i * 2, on ? 0x0268 : 0);   /* product: DS3  */
        vm_write8(gaddr + 0x208 + i, on ? CELL_PAD_STATUS_CONNECTED : 0);
    }
    return CELL_OK;
}

static PAD_FORCEINLINE void pad_getinfo_fast(u32 gaddr)
{
    u8* const dst = vm_ptr8(gaddr);
    const u32 w0 = ps3_bswap32(s_max_connect);
    const u32 w1 = ps3_bswap32(pad_info_connected());
    const u32 w2 = 0;
    memcpy(dst + 0x00, &w0, 4u);
    memcpy(dst + 0x04, &w1, 4u);
    memcpy(dst + 0x08, &w2, 4u);
    for (u32 i = 0; i < CELL_PAD_MAX_PORT_NUM; i++) {
        const int on = pad_info_port_on(i);
        const u16 vendor = ps3_bswap16(on ? 0x054C : 0);
        const u16 product = ps3_bswap16(on ? 0x0268 : 0);
        memcpy(dst + 0x00C + i * 2, &vendor, 2u);
        memcpy(dst + 0x10A + i * 2, &product, 2u);
        dst[0x208 + i] = (u8)(on ? CELL_PAD_STATUS_CONNECTED : 0);
    }
}

s32 cellPadGetInfo(CellPadInfo2* info)
{
    uint32_t gaddr = (uint32_t)(uintptr_t)info;
    if (!s_pad_initialized)
        return CELL_PAD_ERROR_NOT_OPENED;
    if (!gaddr)
        return CELL_PAD_ERROR_INVALID_PARAMETER;

    pad_poll_backend();

    if (PPU_MEM_UNLIKELY((g_ww_hi && gaddr < g_ww_hi && (u64)gaddr + 0x287u > g_ww_lo) ||
                         g_resv_store_active > 0 ||
                         pad_block_maybe_reserved(gaddr, 0x287u)))
        return pad_getinfo_slow(gaddr);
    pad_getinfo_fast(gaddr);
    return CELL_OK;
}

static const u32 s_pad_info2_default[sizeof(CellPadInfo2) / 4] = {
    CELL_PAD_MAX_PORT_NUM, 1u, 0u,
    CELL_PAD_STATUS_CONNECTED, CELL_PAD_STATUS_DISCONNECTED, CELL_PAD_STATUS_DISCONNECTED,
    CELL_PAD_STATUS_DISCONNECTED, CELL_PAD_STATUS_DISCONNECTED, CELL_PAD_STATUS_DISCONNECTED,
    CELL_PAD_STATUS_DISCONNECTED,
    0u, 0u, 0u, 0u, 0u, 0u, 0u,
    CELL_PAD_CAPABILITY_PS3_CONFORMITY | CELL_PAD_CAPABILITY_PRESS_MODE |
    CELL_PAD_CAPABILITY_SENSOR_MODE | CELL_PAD_CAPABILITY_HP_ANALOG_STICK |
    CELL_PAD_CAPABILITY_ACTUATOR,
    0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u
};

static PAD_NOINLINE s32 pad_getinfo2_slow(u32 ea)
{
    /* Build in a local host struct, then copy to guest memory big-endian.
     * Fill every port slot exactly once (no memset + reconnect overwrite):
     * slots past max_connect or past the host port table are all-zero. */
    CellPadInfo2 _in;
    _in.max_connect = s_max_connect;
    _in.system_info = 0;
    u32 connected = 0;
    for (u32 i = 0; i < CELL_PAD_MAX_PORT_NUM; i++) {
        const int present = (i < s_max_connect && i < PAD_MAX_HOST_PORTS &&
                             (s_host_state[i].connected || i == 0));
        _in.port_status[i]       = present ? CELL_PAD_STATUS_CONNECTED
                                           : CELL_PAD_STATUS_DISCONNECTED;
        _in.port_setting[i]      = present ? s_port_setting[i] : 0u;
        _in.device_capability[i] = present ? (CELL_PAD_CAPABILITY_PS3_CONFORMITY
                                             | CELL_PAD_CAPABILITY_PRESS_MODE
                                             | CELL_PAD_CAPABILITY_SENSOR_MODE
                                             | CELL_PAD_CAPABILITY_HP_ANALOG_STICK
                                             | CELL_PAD_CAPABILITY_ACTUATOR)
                                           : 0u;
        _in.device_type[i]       = present ? CELL_PAD_DEV_TYPE_STANDARD : 0u;
        connected += (u32)present;
    }
    _in.now_connect = connected;

    /* copy to guest big-endian (CellPadInfo2 is all u32 fields) */
    pad_vm_write_be32_struct(ea, (const u32*)&_in,
                             (u32)(sizeof(CellPadInfo2) / 4));
    return CELL_OK;
}

s32 cellPadGetInfo2(CellPadInfo2* info_guest)
{
    if (!s_pad_initialized)
        return CELL_PAD_ERROR_NOT_OPENED;

    if (!info_guest)
        return CELL_PAD_ERROR_INVALID_PARAMETER;

    /* Poll to get latest connection state */
    pad_poll_backend();

    const u32 ea = (u32)(uintptr_t)info_guest;
    if (PAD_LIKELY(s_max_connect == CELL_PAD_MAX_PORT_NUM &&
                   !s_host_state[1].connected && !s_host_state[2].connected &&
                   !s_host_state[3].connected && s_port_setting[0] == 0)) {
        /* Common virtual-pad-only state: constant big-endian host image, no
         * stack struct or per-port build loop. */
        pad_vm_write_be32_struct(ea, s_pad_info2_default,
                                 (u32)(sizeof(CellPadInfo2) / 4));
        return CELL_OK;
    }
    return pad_getinfo2_slow(ea);
}

/* cellPadPeriphGetInfo -- the peripheral-class view of the pad ports (NID
 * 0x4CC9B68D). LBP polls this during boot; leaving it unresolved returned
 * CELL_OK with the caller's CellPadPeriphInfo left as uninitialised stack
 * garbage, so the game read junk port_status/pclass_type for all 7 ports.
 *
 * Layout (SDK cell/pad/pad_codes.h) -- all u32, so the whole struct marshals
 * big-endian in one sweep like cellPadGetInfo2:
 *   max_connect, now_connect, system_info,
 *   port_status[7], port_setting[7], device_capability[7],
 *   device_type[7], pclass_type[7], pclass_profile[7]
 * We report a standard DUALSHOCK-class pad (pclass_type STANDARD = 0, no
 * profile bits) mirroring the ports cellPadGetInfo2 already reports. */
static PAD_NOINLINE void pad_log_periph(u32 max_connect, u32 now_connect)
{
    static int n = 0;
    if (n < 2 && n++ < 2)
        printf("[cellPad] PeriphGetInfo(max=%u now=%u) -> STANDARD class\n",
               max_connect, now_connect);
}

/* Constant host-endian image of the common virtual-pad-only view (same rule
 * as cellPadGetInfo2's s_pad_info2_default, extended with the two zero
 * peripheral-class arrays). */
static const u32 s_pad_periph_default[sizeof(CellPadPeriphInfo) / 4] = {
    CELL_PAD_MAX_PORT_NUM, 1u, 0u,
    CELL_PAD_STATUS_CONNECTED, CELL_PAD_STATUS_DISCONNECTED, CELL_PAD_STATUS_DISCONNECTED,
    CELL_PAD_STATUS_DISCONNECTED, CELL_PAD_STATUS_DISCONNECTED, CELL_PAD_STATUS_DISCONNECTED,
    CELL_PAD_STATUS_DISCONNECTED,
    0u, 0u, 0u, 0u, 0u, 0u, 0u,
    CELL_PAD_CAPABILITY_PS3_CONFORMITY | CELL_PAD_CAPABILITY_PRESS_MODE |
    CELL_PAD_CAPABILITY_SENSOR_MODE | CELL_PAD_CAPABILITY_HP_ANALOG_STICK |
    CELL_PAD_CAPABILITY_ACTUATOR,
    0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u
};

/* Cold builder for the non-default port layouts: keeps the stack struct and
 * canary out of the common virtual-pad-only entry point. */
static PAD_NOINLINE void pad_periph_getinfo_slow(u32 ea)
{
    CellPadPeriphInfo _in;
    memset(&_in, 0, sizeof(CellPadPeriphInfo));
    _in.max_connect = s_max_connect;
    _in.system_info = 0;

    u32 connected = 0;
    for (u32 i = 0; i < s_max_connect && i < CELL_PAD_MAX_PORT_NUM; i++) {
        /* Same virtual-pad-on-port-0 rule as cellPadGetInfo2, so both views of
         * the ports agree (a game that cross-checks them must see one truth). */
        if ((i < PAD_MAX_HOST_PORTS && s_host_state[i].connected) || i == 0) {
            _in.port_status[i]       = CELL_PAD_STATUS_CONNECTED;
            _in.port_setting[i]      = s_port_setting[i];
            _in.device_capability[i] = CELL_PAD_CAPABILITY_PS3_CONFORMITY
                                     | CELL_PAD_CAPABILITY_PRESS_MODE
                                     | CELL_PAD_CAPABILITY_SENSOR_MODE
                                     | CELL_PAD_CAPABILITY_HP_ANALOG_STICK
                                     | CELL_PAD_CAPABILITY_ACTUATOR;
            _in.device_type[i]       = CELL_PAD_DEV_TYPE_STANDARD;
            _in.pclass_type[i]       = CELL_PAD_PCLASS_TYPE_STANDARD;
            _in.pclass_profile[i]    = 0;
            connected++;
        } else {
            _in.port_status[i] = CELL_PAD_STATUS_DISCONNECTED;
        }
    }
    _in.now_connect = connected;

    pad_vm_write_be32_struct(ea, (const u32*)&_in, (u32)(sizeof(CellPadPeriphInfo) / 4));
    pad_log_periph(_in.max_connect, connected);
}

s32 cellPadPeriphGetInfo(CellPadPeriphInfo* info_guest)
{
    if (!s_pad_initialized)
        return CELL_PAD_ERROR_NOT_OPENED;
    if (!info_guest)
        return CELL_PAD_ERROR_INVALID_PARAMETER;

    pad_poll_backend();

    const u32 ea = (u32)(uintptr_t)info_guest;
    if (PAD_LIKELY(s_max_connect == CELL_PAD_MAX_PORT_NUM &&
                   !s_host_state[1].connected && !s_host_state[2].connected &&
                   !s_host_state[3].connected && s_port_setting[0] == 0)) {
        pad_vm_write_be32_struct(ea, s_pad_periph_default,
                                 (u32)(sizeof(CellPadPeriphInfo) / 4));
        pad_log_periph(CELL_PAD_MAX_PORT_NUM, 1u);
        return CELL_OK;
    }
    pad_periph_getinfo_slow(ea);
    return CELL_OK;
}

s32 cellPadSetPortSetting(u32 port_no, u32 port_setting)
{
    pad_log_port_setting(port_no, port_setting);

    if (!s_pad_initialized)
        return CELL_PAD_ERROR_NOT_OPENED;

    if (port_no >= CELL_PAD_MAX_PORT_NUM)
        return CELL_PAD_ERROR_INVALID_PARAMETER;

    s_port_setting[port_no] = port_setting;
    return CELL_OK;
}

/* cellPadInfoPressMode (NID 0x0E2DFAAD) / cellPadSetPressMode (NID 0xF83F8182)
 *
 * Press mode makes the digital buttons report an analog 0..255 pressure in the
 * extended part of CellPadData. A DS3 supports it, and the virtual pad reported
 * by cellPadGetInfo/GetInfo2 already advertises CELL_PAD_CAPABILITY_PRESS_MODE,
 * so these have to agree with that claim rather than fall through to the
 * unresolved-NID path.
 *
 * Info returns 1 when the port supports press mode; Set toggles it, recorded in
 * the same s_port_setting word cellPadSetPortSetting uses so a title that reads
 * the setting back sees what it asked for. */
s32 cellPadInfoPressMode(u32 port_no)
{
    if (!s_pad_initialized)
        return CELL_PAD_ERROR_NOT_OPENED;
    if (port_no >= CELL_PAD_MAX_PORT_NUM)
        return CELL_PAD_ERROR_INVALID_PARAMETER;
    return 1;                                  /* supported */
}

s32 cellPadSetPressMode(u32 port_no, u32 mode)
{
    if (!s_pad_initialized)
        return CELL_PAD_ERROR_NOT_OPENED;
    if (port_no >= CELL_PAD_MAX_PORT_NUM)
        return CELL_PAD_ERROR_INVALID_PARAMETER;
    if (mode)
        s_port_setting[port_no] |= CELL_PAD_SETTING_PRESS_ON;
    else
        s_port_setting[port_no] &= ~(u32)CELL_PAD_SETTING_PRESS_ON;
    return CELL_OK;
}

s32 cellPadGetCapabilityInfo(u32 port_no, CellPadCapabilityInfo* info)
{
    if (!s_pad_initialized)
        return CELL_PAD_ERROR_NOT_OPENED;

    if (port_no >= CELL_PAD_MAX_PORT_NUM || !info)
        return CELL_PAD_ERROR_INVALID_PARAMETER;

    /* Report standard DualShock 3 capabilities */
    static const u32 s_standard_caps[CELL_PAD_MAX_CODES] = {
        CELL_PAD_CAPABILITY_PS3_CONFORMITY
        | CELL_PAD_CAPABILITY_PRESS_MODE
        | CELL_PAD_CAPABILITY_SENSOR_MODE
        | CELL_PAD_CAPABILITY_HP_ANALOG_STICK
        | CELL_PAD_CAPABILITY_ACTUATOR
    };

    pad_vm_write_be32_struct((u32)(uintptr_t)info, s_standard_caps, CELL_PAD_MAX_CODES);

    return CELL_OK;
}

s32 cellPadSetActDirect(u32 port_no, CellPadActParam* param)
{
    if (!s_pad_initialized)
        return CELL_PAD_ERROR_NOT_OPENED;

    if (port_no >= CELL_PAD_MAX_PORT_NUM || !param)
        return CELL_PAD_ERROR_INVALID_PARAMETER;

    param = GUEST_PTR(param, CellPadActParam*);
#if defined(PS3RECOMP_SDL3) && PAD_BACKEND_XINPUT
    if (!pad_rumble_enabled()) return CELL_OK;   /* PAD_RUMBLE=0 */
    if (port_no < PAD_MAX_HOST_PORTS && s_sdl_slot[port_no] >= 0) {   /* a PlayStation / Steam controller */
        pad_sdl3_rumble(s_sdl_slot[port_no], param->motor[CELL_PAD_ACTUATOR_PARAM_SMALL], param->motor[CELL_PAD_ACTUATOR_PARAM_LARGE]);
        return CELL_OK;
    }
#endif

#if PAD_BACKEND_XINPUT
    /* Map to XInput vibration */
    if (port_no < PAD_MAX_HOST_PORTS && s_host_state[port_no].connected) {
        XINPUT_VIBRATION vib;
        vib.wLeftMotorSpeed  = (WORD)(param->motor[CELL_PAD_ACTUATOR_PARAM_LARGE] * 257);
        vib.wRightMotorSpeed = (WORD)(param->motor[CELL_PAD_ACTUATOR_PARAM_SMALL] * 257);
        XInputSetState((DWORD)port_no, &vib);
    }
#endif

#if PAD_BACKEND_SDL2
    if (port_no < PAD_MAX_HOST_PORTS && s_sdl_controllers[port_no]) {
        SDL_GameControllerRumble(
            s_sdl_controllers[port_no],
            (Uint16)(param->motor[CELL_PAD_ACTUATOR_PARAM_LARGE] * 257),
            (Uint16)(param->motor[CELL_PAD_ACTUATOR_PARAM_SMALL] * 257),
            100 /* duration ms */
        );
    }
#endif

    return CELL_OK;
}

s32 cellPadClearBuf(u32 port_no)
{
    if (PAD_UNLIKELY(!s_pad_initialized))
        return CELL_PAD_ERROR_NOT_OPENED;

    if (PAD_UNLIKELY(port_no >= CELL_PAD_MAX_PORT_NUM))
        return CELL_PAD_ERROR_INVALID_PARAMETER;

    /* Nothing to clear in our implementation -- state is polled fresh */
    return CELL_OK;
}

#ifndef _WIN32
void ps3_pad_mouse_inject(u32 ctrl) { (void)ctrl; }   /* v151: KBM is Windows-only */
void ps3_pad_rstick_read(u32 site, u32 which, u32 kind) { (void)site; (void)which; (void)kind; }   /* v236 */
void ps3_pad_mouse_cam_spring(u32 cam) { (void)cam; }
int  ps3_pad_mouse_raw_turn(void) { return 0; }
#endif
