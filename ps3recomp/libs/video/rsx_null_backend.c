/*
 * ps3recomp - Null RSX Backend (Win32 window + color clear)
 *
 * Implements rsx_backend callbacks using a simple Win32 GDI window.
 * No GPU rendering — just clears to the RSX clear color and presents.
 * Used for debugging command buffer flow before a real backend exists.
 */

#include "rsx_null_backend.h"
#include <stdio.h>
#include <string.h>
#include "../../runtime/ps3_log.h"

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

typedef struct {
    HWND     hwnd;
    HDC      hdc;
    u32      width;
    u32      height;

    /* Current clear color (ARGB -> COLORREF) */
    COLORREF clear_color;

    /* Frame counter */
    u64      frame_count;
    u64      last_fps_time;
    u32      fps;

    int      window_closed;

    /* Title-bar stats: base caption, and frames/time at the last refresh. */
    char     title[128];
    u64      title_frames;
    ULONGLONG title_time;
} NullBackendState;

static NullBackendState s_state;

/* ---------------------------------------------------------------------------
 * Win32 window procedure
 * -----------------------------------------------------------------------*/

static int s_present_suppressed = 0;

static LRESULT CALLBACK null_wndproc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp)
{
    switch (msg) {
    case WM_CLOSE:
        s_state.window_closed = 1;
        DestroyWindow(hwnd);
        return 0;

    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;

    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC hdc = BeginPaint(hwnd, &ps);

        /* Fill with current clear color */
        HBRUSH brush = CreateSolidBrush(s_state.clear_color);
        RECT rc;
        GetClientRect(hwnd, &rc);
        FillRect(hdc, &rc, brush);
        DeleteObject(brush);

        /* Draw debug overlay text */
        SetBkMode(hdc, TRANSPARENT);
        SetTextColor(hdc, RGB(255, 255, 255));
        char buf[128];
        snprintf(buf, sizeof(buf), "ps3recomp null backend | %u FPS | frame %llu",
                 s_state.fps, (unsigned long long)s_state.frame_count);
        TextOutA(hdc, 10, 10, buf, (int)strlen(buf));

        char buf2[64];
        snprintf(buf2, sizeof(buf2), "Clear: #%06X",
                 (unsigned)(s_state.clear_color & 0xFFFFFF));
        TextOutA(hdc, 10, 30, buf2, (int)strlen(buf2));

        EndPaint(hwnd, &ps);
        return 0;
    }

    case WM_KEYDOWN:
        if (wp == VK_ESCAPE) {
            s_state.window_closed = 1;
            DestroyWindow(hwnd);
        }
        return 0;
    }

    return DefWindowProcA(hwnd, msg, wp, lp);
}

/* ---------------------------------------------------------------------------
 * Backend callbacks
 * -----------------------------------------------------------------------*/

static int null_init(void* ud, u32 width, u32 height)
{
    (void)ud;
    printf("[RSX null] init(%ux%u)\n", width, height);
    return 0;
}

static void null_shutdown(void* ud)
{
    (void)ud;
    printf("[RSX null] shutdown\n");
}

static void null_begin_frame(void* ud)
{
    (void)ud;
}

static void null_end_frame(void* ud)
{
    (void)ud;
    s_state.frame_count++;

    /* Compute FPS every second */
    ULONGLONG now = GetTickCount64();
    if (now - s_state.last_fps_time >= 1000) {
        /* Simple: just use frame_count delta. For first second, estimate. */
        s_state.fps = (u32)(s_state.frame_count -
                           (s_state.frame_count > 60 ? s_state.frame_count - 60 : 0));
        s_state.last_fps_time = now;
    }
}

static void null_present(void* ud, u32 buffer_id)
{
    /* The live draw engine presents through its own swap chain on this HWND;
     * leaving the GDI blit running underneath would fight it for the window. */
    if (s_present_suppressed) return;
    (void)ud;
    (void)buffer_id;

    /* Trigger a repaint */
    if (s_state.hwnd)
        InvalidateRect(s_state.hwnd, NULL, FALSE);
}

static void null_clear(void* ud, u32 flags, u32 color, float depth, u8 stencil)
{
    (void)ud;
    (void)flags;
    (void)depth;
    (void)stencil;

    /* Convert RSX ARGB to Win32 COLORREF (BGR) */
    u8 r = (color >> 16) & 0xFF;
    u8 g = (color >> 8) & 0xFF;
    u8 b = color & 0xFF;
    s_state.clear_color = RGB(r, g, b);
}

static void null_set_render_target(void* ud, const rsx_state* state)
{
    (void)ud;
    if (ps3_log_verbose()) printf("[RSX null] set_render_target(format=0x%X, %ux%u)\n",
           state->surface_format, state->surface_clip_w, state->surface_clip_h);
}

static void null_set_viewport(void* ud, const rsx_state* state)
{
    (void)ud;
    if (ps3_log_verbose()) printf("[RSX null] set_viewport(%u,%u %ux%u)\n",
           state->viewport_x, state->viewport_y,
           state->viewport_w, state->viewport_h);
}

static void null_draw_arrays(void* ud, u32 primitive, u32 first, u32 count)
{
    (void)ud;
    static int s_draw_log_count = 0;
    if (s_draw_log_count < 20) {
        printf("[RSX null] draw_arrays(prim=%u, first=%u, count=%u)\n",
               primitive, first, count);
        s_draw_log_count++;
    }
}

static void null_draw_indexed(void* ud, u32 primitive, u32 offset, u32 count)
{
    (void)ud;
    static int s_draw_log_count = 0;
    if (s_draw_log_count < 20) {
        printf("[RSX null] draw_indexed(prim=%u, offset=%u, count=%u)\n",
               primitive, offset, count);
        s_draw_log_count++;
    }
}

/* ---------------------------------------------------------------------------
 * Backend registration
 * -----------------------------------------------------------------------*/

static rsx_backend s_null_backend = {
    .userdata          = &s_state,
    .init              = null_init,
    .shutdown          = null_shutdown,
    .begin_frame       = null_begin_frame,
    .end_frame         = null_end_frame,
    .present           = null_present,
    .set_render_target = null_set_render_target,
    .set_viewport      = null_set_viewport,
    .set_blend         = NULL,
    .set_depth_stencil = NULL,
    .clear             = null_clear,
    .draw_arrays       = null_draw_arrays,
    .draw_indexed      = null_draw_indexed,
    .bind_texture      = NULL,
};

/* ---------------------------------------------------------------------------
 * Public API
 * -----------------------------------------------------------------------*/

int rsx_null_backend_init(u32 width, u32 height, const char* title)
{
    memset(&s_state, 0, sizeof(s_state));
    s_state.width = width;
    s_state.height = height;
    s_state.clear_color = RGB(0, 0, 64); /* dark blue default */

    /* Register window class */
    WNDCLASSEXA wc = {0};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = null_wndproc;
    wc.hInstance = GetModuleHandle(NULL);
    wc.hCursor = LoadCursor(NULL, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
    wc.lpszClassName = "ps3recomp_null";
    RegisterClassExA(&wc);

    /* Compute window size from client area */
    RECT wr = {0, 0, (LONG)width, (LONG)height};
    AdjustWindowRect(&wr, WS_OVERLAPPEDWINDOW, FALSE);

    s_state.hwnd = CreateWindowExA(
        0, "ps3recomp_null",
        title ? title : "ps3recomp",
        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        CW_USEDEFAULT, CW_USEDEFAULT,
        wr.right - wr.left, wr.bottom - wr.top,
        NULL, NULL, GetModuleHandle(NULL), NULL);

    if (!s_state.hwnd) {
        printf("[RSX null] ERROR: CreateWindow failed (%lu)\n", GetLastError());
        return -1;
    }

    s_state.hdc = GetDC(s_state.hwnd);
    s_state.last_fps_time = GetTickCount64();
    snprintf(s_state.title, sizeof(s_state.title), "%s", title ? title : "ps3recomp");
    s_state.title_time = s_state.last_fps_time;

    /* Keep the display awake, as any PC game does. With the monitor asleep a
     * vsync'd Present crawls (~4 fps); guest frames stretch to 250 ms and GH3's
     * Havok step takes huge timesteps, which is how an unattended run stalled
     * in the intro movie while an attended one did not. */
    SetThreadExecutionState(ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED);

    /* Register as the active RSX backend */
    rsx_set_backend(&s_null_backend);

    printf("[RSX null] Window created: %ux%u\n", width, height);
    return 0;
}

void rsx_null_backend_shutdown(void)
{
    if (s_state.hwnd) {
        ReleaseDC(s_state.hwnd, s_state.hdc);
        DestroyWindow(s_state.hwnd);
        s_state.hwnd = NULL;
    }
    rsx_set_backend(NULL);
    printf("[RSX null] Backend shut down after %llu frames\n",
           (unsigned long long)s_state.frame_count);
}

int rsx_null_backend_pump_messages(void)
{
    MSG msg;
    while (PeekMessageA(&msg, NULL, 0, 0, PM_REMOVE)) {
        if (msg.message == WM_QUIT)
            return -1;
        TranslateMessage(&msg);
        DispatchMessageA(&msg);
    }
    /* RPCS3-style caption, once a second: guest FPS (flips), draws in the last
     * live-draw frame, window size. Here on the window's own thread, so the
     * WM_SETTEXT never blocks the renderer. */
    ULONGLONG now = GetTickCount64();
    if (s_state.hwnd && now - s_state.title_time >= 1000) {
        extern u32 rsx_live_draw_get_last_draws(void);
        extern double rsx_live_draw_get_present_fps(void);
        /* Live draw owns presentation (and end_frame never runs) when enabled. */
        double fps = rsx_live_draw_get_present_fps();
        if (fps <= 0.0)
            fps = (s_state.frame_count - s_state.title_frames) * 1000.0 /
                  (double)(now - s_state.title_time);
        char tb[256];
        snprintf(tb, sizeof(tb), "%s | FPS: %.2f | draws: %u | %ux%u", s_state.title, fps,
                 rsx_live_draw_get_last_draws(), s_state.width, s_state.height);
        SetWindowTextA(s_state.hwnd, tb);
        s_state.title_frames = s_state.frame_count;
        s_state.title_time = now;
    }
    return s_state.window_closed ? -1 : 0;
}

/* Ported from caner (canersaka) Yakuza-Dead-Souls-EX: the live NV4097->D3D12
 * engine binds its swap chain to this window and then owns presentation, so it
 * needs the HWND and a way to silence the GDI present underneath it. */
void* rsx_null_backend_get_hwnd(void)
{
    return (void*)s_state.hwnd;
}

void rsx_null_backend_suppress_present(int on)
{
    s_present_suppressed = on;
}

#else /* !_WIN32 */

/* ---------------------------------------------------------------------------
 * Headless software backend
 *
 * No window and no GPU: the RSX target is a plain u32 framebuffer in host
 * memory, and triangles are filled on the CPU. That is enough to answer the
 * one question this backend exists to answer -- did the guest's command
 * stream actually reach a backend and produce the pixels it asked for -- on
 * any platform, including a CI runner with no display and no GPU driver.
 *
 * Linux has no real backend yet (Metal is Apple-only, D3D12 Windows-only), so
 * without this ps3recomp_host cannot be built or run there at all and the
 * whole cellGcm -> RSX -> backend bridge goes unexercised on the platform.
 *
 * ponytail: flat-shaded triangles from the first vertex's colour, no blending,
 * no stencil, no clipping beyond the framebuffer bounds, and the viewport is
 * the whole target. It is a correctness probe, not a renderer. Anything more
 * belongs in a real backend.
 *
 * It does keep a depth buffer, because draw ORDER is one of the things the
 * probe has to be able to answer: without one it draws in submission order and
 * cannot tell a working depth test from a missing one.
 * -----------------------------------------------------------------------*/

#include "rsx_vertex_fetch.h"
#include "rsx_texture_layout.h"
#include <stdlib.h>

#if defined(__GNUC__) || defined(__clang__)
#define NULLSW_COLD __attribute__((noinline, cold))
#else
#define NULLSW_COLD
#endif

typedef struct {
    u32* fb;                /* width * height, 0x00RRGGBB          */
    float* depth;           /* width * height, window z in [0,1]   */
    u32  width, height;
    size_t pixel_count;     /* width * height, fixed at init           */
    size_t center_idx;      /* (height/2)*width + width/2, fixed at init */
    u32  clear_argb;        /* last NV4097_SET_COLOR_CLEAR_VALUE   */
    u32  last_present;      /* centre pixel of the last presented frame */
    int  presented;
    const rsx_state* state; /* live state, for the draw path       */

    /* One decoded texture unit. The point is not to be a sampler but to
     * prove the shared RSX texture path end to end -- layout, deswizzle,
     * channel order -- on a platform with no GPU at all. */
    u8*  tex;               /* decoded RGBA rows, tex_pitch * tex_h  */
    size_t tex_cap;         /* allocated capacity of tex             */
    u8*  tex_tmp;           /* reusable scratch buffer for narrow fmts */
    size_t tex_tmp_cap;     /* allocated capacity of tex_tmp         */
    u32  tex_w, tex_h, tex_pitch;
    int  tex_ready;

    /* Debug switches, read once at init instead of on the draw/present paths. */
    int  uva_attr;          /* NULLSW_UVATTR, default 8 */
    int  dump_every;        /* NULLSW_DUMP, 0 = disabled */
} NullSoftState;

static NullSoftState s_soft;
static int s_dump_written;

/* Explicit 4-wide unroll: clear() fills the whole target at the start of a
 * frame, and these loops otherwise rely on the compiler recognising the
 * store pattern under every target tuning. */
static void nullsw_fill_u32(u32* p, size_t n, u32 v)
{
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        p[i + 0] = v; p[i + 1] = v; p[i + 2] = v; p[i + 3] = v;
    }
    for (; i < n; i++) p[i] = v;
}

static void nullsw_fill_f32(float* p, size_t n, float v)
{
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        p[i + 0] = v; p[i + 1] = v; p[i + 2] = v; p[i + 3] = v;
    }
    for (; i < n; i++) p[i] = v;
}

static void nullsw_clear(void* ud, u32 flags, u32 color, float depth, u8 stencil)
{
    (void)ud; (void)stencil;                      /* no stencil buffer here */
    s_soft.clear_argb = color;
    if (!(flags & (0x01u | 0xF0u))) return;       /* no depth or colour bits */
    const size_t n = s_soft.pixel_count;
    /* CLEAR_SURFACE bits: 0x01 depth, 0x02 stencil, 0xF0 the four colour
     * channels. rsx_commands.c decoded `depth` out of ZSTENCIL_CLEAR_VALUE's
     * top 24 bits, so it is already the [0,1] value to store. */
    if (s_soft.depth && (flags & 0x01u)) {
        float* const dp = s_soft.depth;
        if (depth == 0.0f) {
            memset(dp, 0, n * sizeof(float));
        } else {
            nullsw_fill_f32(dp, n, depth);
        }
    }
    if (!s_soft.fb || !(flags & 0xF0u)) return;   /* colour bits only */
    u32* const fb = s_soft.fb;
    const u32 rgb = color & 0x00FFFFFFu;
    if (rgb == 0u) {
        memset(fb, 0, n * sizeof(u32));
    } else {
        nullsw_fill_u32(fb, n, rgb);
    }
}

static void nullsw_set_render_target(void* ud, const rsx_state* state)
{
    (void)ud; s_soft.state = state;
}

static void nullsw_set_vertex_attribs(void* ud, const rsx_state* state)
{
    (void)ud; s_soft.state = state;
}

/* NDC -> framebuffer pixels, plus the window z the depth test compares. The
 * guest's clip-space position is divided by w (1.0 for the identity-transform
 * case) and mapped over the whole target; see the ponytail note above about
 * the viewport. z/w is already the [0,1] depth on this hardware, as it is in
 * D3D and Metal, so it needs no remapping. */
static inline void ndc_to_px(const float p[4], float* sx, float* sy, float* sz)
{
    float w = (p[3] != 0.0f) ? p[3] : 1.0f;
    *sx = ( p[0] / w * 0.5f + 0.5f) * (float)s_soft.width;
    *sy = (-p[1] / w * 0.5f + 0.5f) * (float)s_soft.height;
    *sz = p[2] / w;
}

static inline u32 colour_of(const float c[4])
{
    float r = c[0] < 0 ? 0 : (c[0] > 1 ? 1 : c[0]);
    float g = c[1] < 0 ? 0 : (c[1] > 1 ? 1 : c[1]);
    float b = c[2] < 0 ? 0 : (c[2] > 1 ? 1 : c[2]);
    return ((u32)(r * 255.0f + 0.5f) << 16) |
           ((u32)(g * 255.0f + 0.5f) <<  8) |
            (u32)(b * 255.0f + 0.5f);
}

/* Decode the bound guest texture once, through the same rsx_texture_layout /
 * rsx_texture_decode the D3D12 backend uses. Only unit 0 is kept: this exists
 * to check that path produces the right pixels, not to be a texture cache. */
static void nullsw_bind_texture(void* ud, u32 unit, const rsx_texture_state* t)
{
    (void)ud;
    if (unit != 0 || !t) return;

    /* CONTROL0 bit 31 is the unit enable. A disabled unit unbinds. */
    if (!(t->control0 & 0x80000000u) || !t->offset) { s_soft.tex_ready = 0; return; }

    u32 w = (t->image_rect >> 16) & 0xFFFFu;
    u32 h =  t->image_rect        & 0xFFFFu;
    if (!w || !h || w > 4096u || h > 4096u) { s_soft.tex_ready = 0; return; }

    /* SET_TEXTURE_FORMAT as a title writes it: bits [1:0] are the location
     * (1 = local, 2 = main), [15:8] the format byte with its LN/UN flags.
     * The offset is a plain RSX offset. This used to read the format byte
     * from the low bits and a location flag from bit 31 of the offset --
     * a convention only this backend and the host harness shared; the
     * D3D12 backend, which has met real titles, decodes the register. */
    u32 ea = cellGcmResolveLocated((t->format & 3u) == 1u, t->offset);
    if (!vm_base || ea == 0xFFFFFFFFu) { s_soft.tex_ready = 0; return; }
    const u32 fmt = (t->format >> 8) & 0xFFu;

    rsx_tex_layout tl;
    rsx_texture_layout(fmt, w, h, &tl);
    if (tl.compressed) { s_soft.tex_ready = 0; return; }   /* no BC decode here */

    const u32 pitch = w * 4u;
    const size_t need = (size_t)pitch * h;
    if (need > s_soft.tex_cap) {
        u8* buf = (u8*)realloc(s_soft.tex, need);
        if (!buf) { s_soft.tex_ready = 0; return; }
        s_soft.tex = buf;
        s_soft.tex_cap = need;
    }
    u8* const buf = s_soft.tex;

    if (tl.fmt == RSX_TEXFMT_R8G8B8A8) {
        const int rgba = rsx_texture_argb_is_rgba();
        if (!rsx_texture_decode_fast32(buf, pitch, vm_base + ea, w, h, &tl, rgba))
            rsx_texture_decode(buf, pitch, vm_base + ea, w, h, &tl, rgba);
    } else {
        /* Narrower formats decode to their own width; splay them to RGBA so
         * sampling below has one layout to read. */
        const u32 srcp = tl.row_bytes;
        const size_t tneed = (size_t)srcp * h;
        if (tneed > s_soft.tex_tmp_cap) {
            u8* tmp = (u8*)realloc(s_soft.tex_tmp, tneed);
            if (!tmp) { s_soft.tex_ready = 0; return; }
            s_soft.tex_tmp = tmp;
            s_soft.tex_tmp_cap = tneed;
        }
        u8* const tmp = s_soft.tex_tmp;
        rsx_texture_decode(tmp, srcp, vm_base + ea, w, h, &tl, 0);
        const u32 bpt = tl.bytes_per_texel;
        /* Specialise the row splay on the texel width so the inner loop has no
         * per-pixel format branches. */
        if (bpt <= 1u) {
            for (u32 y = 0; y < h; y++) {
                const u8* sp = tmp + (size_t)y * srcp;
                u8* dp = buf + (size_t)y * pitch;
                for (u32 x = 0; x < w; x++, sp++) {
                    const u8 r = sp[0];
                    dp[0] = r; dp[1] = r; dp[2] = r; dp[3] = 255;
                    dp += 4;
                }
            }
        } else if (bpt == 2u) {
            for (u32 y = 0; y < h; y++) {
                const u8* sp = tmp + (size_t)y * srcp;
                u8* dp = buf + (size_t)y * pitch;
                for (u32 x = 0; x < w; x++, sp += 2) {
                    const u8 r = sp[0], g = sp[1];
                    dp[0] = r; dp[1] = g; dp[2] = r; dp[3] = 255;
                    dp += 4;
                }
            }
        } else if (bpt == 3u) {
            for (u32 y = 0; y < h; y++) {
                const u8* sp = tmp + (size_t)y * srcp;
                u8* dp = buf + (size_t)y * pitch;
                for (u32 x = 0; x < w; x++, sp += 3) {
                    dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2]; dp[3] = 255;
                    dp += 4;
                }
            }
        } else {
            for (u32 y = 0; y < h; y++) {
                const u8* sp = tmp + (size_t)y * srcp;
                u8* dp = buf + (size_t)y * pitch;
                for (u32 x = 0; x < w; x++, sp += bpt) {
                    dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2]; dp[3] = 255;
                    dp += 4;
                }
            }
        }
    }

    s_soft.tex_w = w; s_soft.tex_h = h; s_soft.tex_pitch = pitch;
    s_soft.tex_ready = 1;
}

/* Nearest-neighbour point sample, wrapping. No filtering, no mip levels, no
 * addressing modes: the guest UVs in the harness land inside [0,1). */
static inline u32 sample_tex_fast(const u8* tex, u32 tw, u32 th, u32 tp, float u, float v, int pot_w, int pot_h)
{
    long sx = (long)(u * (float)tw);
    long sy = (long)(v * (float)th);
    if (pot_w) {
        sx &= (long)(tw - 1u);
    } else if ((unsigned long)sx >= (unsigned long)tw) {
        sx %= (long)tw; if (sx < 0) sx += (long)tw;
    }
    if (pot_h) {
        sy &= (long)(th - 1u);
    } else if ((unsigned long)sy >= (unsigned long)th) {
        sy %= (long)th; if (sy < 0) sy += (long)th;
    }
    const u8* px = tex + (size_t)sy * tp + (size_t)sx * 4u;
    return ((u32)px[0] << 16) | ((u32)px[1] << 8) | (u32)px[2];
}

/* Power-of-two fast path: both axes wrap with a single mask, and the caller
 * has hoisted the size checks out of the pixel loop. */
static inline u32 sample_tex_pot(const u8* tex, u32 tw, u32 th, u32 tp, float u, float v)
{
    const u32 sx = (u32)(long)(u * (float)tw) & (tw - 1u);
    const u32 sy = (u32)(long)(v * (float)th) & (th - 1u);
    const u8* px = tex + (size_t)sy * tp + (size_t)sx * 4u;
    return ((u32)px[0] << 16) | ((u32)px[1] << 8) | (u32)px[2];
}

/* Bounding-box scan with incremental edge functions; fills when a pixel centre
 * is on the same side of all three edges, so winding does not matter. */
static void fill_triangle(const float a[4], const float b[4], const float c[4],
                          u32 rgb, const float* uv0, const float* uv1,
                          const float* uv2, int textured)
{
    float ax, ay, az, bx, by, bz, cx, cy, cz;
    ndc_to_px(a, &ax, &ay, &az);
    ndc_to_px(b, &bx, &by, &bz);
    ndc_to_px(c, &cx, &cy, &cz);

    const float area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if (area == 0.0f) return;                       /* degenerate */
    const float sign = (area < 0.0f) ? -1.0f : 1.0f;
    const float inv = sign / area;                  /* positive barycentric scale */

    const u32 width = s_soft.width;
    const u32 height = s_soft.height;

    /* Bounding box. Plain casts truncate toward zero rather than flooring,
     * which only differs for negative coordinates -- and those clamp to 0 on
     * the next line anyway. +1 on the max side covers the truncation. Keeps
     * this file off libm. */
    const float lox = ax < bx ? (ax < cx ? ax : cx) : (bx < cx ? bx : cx);
    const float hix = ax > bx ? (ax > cx ? ax : cx) : (bx > cx ? bx : cx);
    const float loy = ay < by ? (ay < cy ? ay : cy) : (by < cy ? by : cy);
    const float hiy = ay > by ? (ay > cy ? ay : cy) : (by > cy ? by : cy);

    long x0 = (long)lox,       y0 = (long)loy;
    long x1 = (long)hix + 1,   y1 = (long)hiy + 1;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > (long)width)  x1 = (long)width;
    if (y1 > (long)height) y1 = (long)height;
    if (x0 >= x1 || y0 >= y1) return;

    /* Depth writes need the test enabled, exactly as on the hardware: with
     * SET_DEPTH_TEST_ENABLE off the RSX writes no depth whatever the mask
     * says, and both real backends express that the same way. */
    const rsx_state* dst = s_soft.state;
    u32* const fb = s_soft.fb;
    float* const depth_buf = s_soft.depth;
    const int ztest  = depth_buf && dst && dst->depth_test_enable;
    const int zwrite = ztest && dst->depth_mask;
    const u32 zfunc  = dst ? dst->depth_func : 0u;

    const int use_tex = textured && s_soft.tex_ready;

    /* Sign-normalized edge equations: positive area => inside iff w0,w1,w2 >= 0 */
    const float e0x = (bx - ax) * sign, e0y = (by - ay) * sign;
    const float e1x = (cx - bx) * sign, e1y = (cy - by) * sign;
    const float e2x = (ax - cx) * sign, e2y = (ay - cy) * sign;
    const float dw0_dx = -e0y, dw1_dx = -e1y, dw2_dx = -e2y;
    const float dw0_dy =  e0x, dw1_dy =  e1x, dw2_dy =  e2x;

    const float px0 = (float)x0 + 0.5f;
    const float py0 = (float)y0 + 0.5f;
    float w0_row = e0x * (py0 - ay) - e0y * (px0 - ax);
    float w1_row = e1x * (py0 - by) - e1y * (px0 - bx);
    float w2_row = e2x * (py0 - cy) - e2y * (px0 - cx);

    /* Hoist barycentric scale into edge weights for z and uv interpolation */
    const float azs = az * inv, bzs = bz * inv, czs = cz * inv;
    const float dz_dx = dw1_dx * azs + dw2_dx * bzs + dw0_dx * czs;
    const float dz_dy = dw1_dy * azs + dw2_dy * bzs + dw0_dy * czs;
    float z_row = w1_row * azs + w2_row * bzs + w0_row * czs;

    /* The depth comparison is selected once per triangle rather than once per
     * covered pixel: the inner loop then has a plain float compare instead of
     * a switch, while every comparison keeps the exact C operator (and NaN
     * behaviour) the NV4097 GL enum decoding used (0x200 NEVER .. 0x207 ALWAYS,
     * anything unrecognised ALWAYS). NEVER rejects every pixel up front.
     * ZT is a compile-time literal so a no-depth draw never advances z, and a
     * textured power-of-two draw samples without the wrap branches. */
    #define RASTER_DISPATCH(RUN) do {                                      \
        if (!ztest) { RUN(1, 0); }                                         \
        else switch (zfunc) {                                              \
        case 0x0200u: return;                                              \
        case 0x0201u: RUN(z <  z_ptr_row[x], 1); break;                    \
        case 0x0202u: RUN(z == z_ptr_row[x], 1); break;                    \
        case 0x0203u: RUN(z <= z_ptr_row[x], 1); break;                    \
        case 0x0204u: RUN(z >  z_ptr_row[x], 1); break;                    \
        case 0x0205u: RUN(z != z_ptr_row[x], 1); break;                    \
        case 0x0206u: RUN(z >= z_ptr_row[x], 1); break;                    \
        default:      RUN(1, 1);                 break;                    \
        }                                                                  \
    } while (0)

    if (!use_tex) {
        #define RASTER_UNTEXT(COND, ZT) do {                               \
            for (long y = y0; y < y1; y++) {                               \
                u32* const fb_row = fb + (size_t)y * width;                \
                float* const z_ptr_row = (ZT)                              \
                    ? (depth_buf + (size_t)y * width) : NULL;              \
                float w0 = w0_row, w1 = w1_row, w2 = w2_row;               \
                float z = z_row;                                           \
                for (long x = x0; x < x1; x++) {                           \
                    if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f && (COND)) {\
                        if ((ZT) && zwrite) z_ptr_row[x] = z;              \
                        fb_row[x] = rgb;                                   \
                    }                                                      \
                    w0 += dw0_dx; w1 += dw1_dx; w2 += dw2_dx;              \
                    if (ZT) z += dz_dx;                                    \
                }                                                          \
                w0_row += dw0_dy; w1_row += dw1_dy; w2_row += dw2_dy;      \
                if (ZT) z_row += dz_dy;                                    \
            }                                                              \
        } while (0)
        RASTER_DISPATCH(RASTER_UNTEXT);
        #undef RASTER_UNTEXT
        return;
    }

    /* Texture state is only read on the textured path, so an untextured
     * triangle does not pay for the bound texture's size checks or UVs. */
    const u8* const tex = s_soft.tex;
    const u32 tw = s_soft.tex_w, th = s_soft.tex_h, tp = s_soft.tex_pitch;
    const int pot_w = (tw & (tw - 1u)) == 0u;
    const int pot_h = (th & (th - 1u)) == 0u;
    const float u0 = uv0[0], u1 = uv1[0], u2 = uv2[0];
    const float v0 = uv0[1], v1 = uv1[1], v2 = uv2[1];

    const float u0s = u0 * inv, u1s = u1 * inv, u2s = u2 * inv;
    const float v0s = v0 * inv, v1s = v1 * inv, v2s = v2 * inv;
    const float du_dx = dw1_dx * u0s + dw2_dx * u1s + dw0_dx * u2s;
    const float dv_dx = dw1_dx * v0s + dw2_dx * v1s + dw0_dx * v2s;
    const float du_dy = dw1_dy * u0s + dw2_dy * u1s + dw0_dy * u2s;
    const float dv_dy = dw1_dy * v0s + dw2_dy * v1s + dw0_dy * v2s;
    float u_row = w1_row * u0s + w2_row * u1s + w0_row * u2s;
    float v_row = w1_row * v0s + w2_row * v1s + w0_row * v2s;

    #define SAMPLE_ANY(uu, vv) sample_tex_fast(tex, tw, th, tp, (uu), (vv), pot_w, pot_h)
    #define SAMPLE_POT(uu, vv) sample_tex_pot(tex, tw, th, tp, (uu), (vv))
    #define RASTER_TEXTURED(COND, ZT, SAMPLE) do {                         \
        for (long y = y0; y < y1; y++) {                                   \
            u32* const fb_row = fb + (size_t)y * width;                    \
            float* const z_ptr_row = (ZT)                                  \
                ? (depth_buf + (size_t)y * width) : NULL;                  \
            float w0 = w0_row, w1 = w1_row, w2 = w2_row;                   \
            float z = z_row, u = u_row, v = v_row;                         \
            for (long x = x0; x < x1; x++) {                               \
                if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f && (COND)) {    \
                    if ((ZT) && zwrite) z_ptr_row[x] = z;                  \
                    fb_row[x] = SAMPLE(u, v);                              \
                }                                                          \
                w0 += dw0_dx; w1 += dw1_dx; w2 += dw2_dx;                  \
                if (ZT) z += dz_dx;                                        \
                u += du_dx; v += dv_dx;                                    \
            }                                                              \
            w0_row += dw0_dy; w1_row += dw1_dy; w2_row += dw2_dy;          \
            if (ZT) z_row += dz_dy;                                        \
            u_row += du_dy; v_row += dv_dy;                                \
        }                                                                  \
    } while (0)
    #define RASTER_TEX_RUN(SAMPLE) do {                                    \
        RASTER_DISPATCH_SAMPLE(RASTER_TEXTURED, SAMPLE);                   \
    } while (0)
    #define RASTER_DISPATCH_SAMPLE(RUN, SAMPLE) do {                       \
        if (!ztest) { RUN(1, 0, SAMPLE); }                                 \
        else switch (zfunc) {                                              \
        case 0x0200u: return;                                              \
        case 0x0201u: RUN(z <  z_ptr_row[x], 1, SAMPLE); break;            \
        case 0x0202u: RUN(z == z_ptr_row[x], 1, SAMPLE); break;            \
        case 0x0203u: RUN(z <= z_ptr_row[x], 1, SAMPLE); break;            \
        case 0x0204u: RUN(z >  z_ptr_row[x], 1, SAMPLE); break;            \
        case 0x0205u: RUN(z != z_ptr_row[x], 1, SAMPLE); break;            \
        case 0x0206u: RUN(z >= z_ptr_row[x], 1, SAMPLE); break;            \
        default:      RUN(1, 1, SAMPLE);                 break;            \
        }                                                                  \
    } while (0)
    if (pot_w && pot_h) RASTER_TEX_RUN(SAMPLE_POT);
    else                RASTER_TEX_RUN(SAMPLE_ANY);
    #undef RASTER_TEX_RUN
    #undef RASTER_DISPATCH_SAMPLE
    #undef RASTER_TEXTURED
    #undef SAMPLE_POT
    #undef SAMPLE_ANY
    #undef RASTER_DISPATCH
}

/* Map sequence position -> guest vertex index, expanding the primitives the
 * hardware has and a triangle list does not. Returns the triangle count and
 * writes 3 indices per triangle through `emit`. */
static void draw_prim(u32 prim, u32 first, u32 count)
{
    const rsx_state* st = s_soft.state;
    if (!st || !s_soft.fb || count < 3) return;

    /* Position is attribute 0 and diffuse colour attribute 3 -- the same slots
     * the D3D12 and Metal fallback paths assume. */
    /* Texture coordinates are attribute 8 (texcoord0), the slot the D3D12 and
     * Metal fetch paths also read. A draw is textured when a texture is bound
     * AND that attribute is actually supplied. */
    const int textured = s_soft.tex_ready && (st->vertex_attribs[8].enabled || st->imm_active);
    /* NULLSW_UVATTR=<n>: which attribute carries the texcoords (inFamous'
     * immediate-mode movie quad uses attribute 1). Cached at init. */
    const int uva = s_soft.uva_attr;

    /* A fetched vertex: position and (when textured) texcoords. Reused
     * across the triangles of a strip/fan/quad so a shared vertex is fetched
     * from guest memory once instead of once per triangle. */
    typedef struct { float p[4]; float uv[4]; } NullSwVtx;
    #define FETCH_V(v, vi) do {                                          \
        rsx_fetch_attrib(st, 0, (vi), (v).p);                            \
        if (textured) rsx_fetch_attrib(st, uva, (vi), (v).uv);           \
    } while (0)
    #define EMIT_V(v0, v1, v2, col)                                       \
        fill_triangle((v0).p, (v1).p, (v2).p, colour_of(col),             \
                      (v0).uv, (v1).uv, (v2).uv, textured)
    #define TRI(i0, i1, i2) do {                                        \
        float p0[4], p1[4], p2[4], col[4], uv[3][4];                    \
        rsx_fetch_attrib(st, 0, (i0), p0);                              \
        rsx_fetch_attrib(st, 0, (i1), p1);                              \
        rsx_fetch_attrib(st, 0, (i2), p2);                              \
        rsx_fetch_attrib(st, 3, (i0), col);                             \
        if (textured) {                                                 \
            rsx_fetch_attrib(st, uva, (i0), uv[0]);                     \
            rsx_fetch_attrib(st, uva, (i1), uv[1]);                     \
            rsx_fetch_attrib(st, uva, (i2), uv[2]);                     \
        }                                                               \
        fill_triangle(p0, p1, p2, colour_of(col), uv[0], uv[1], uv[2],  \
                      textured);                                        \
    } while (0)

    switch (prim) {
    case RSX_PRIMITIVE_TRIANGLES:
        for (u32 i = 0; i + 2 < count; i += 3)
            TRI(first + i, first + i + 1, first + i + 2);
        break;
    case RSX_PRIMITIVE_TRIANGLE_STRIP: {
        NullSwVtx v[3];
        FETCH_V(v[0], first);
        FETCH_V(v[1], first + 1);
        int ia = 0, ib = 1, ic = 2;
        for (u32 i = 0; i + 2 < count; i++) {
            FETCH_V(v[ic], first + i + 2);
            float col[4];
            rsx_fetch_attrib(st, 3, first + i, col);
            if (i & 1u) EMIT_V(v[ia], v[ic], v[ib], col);
            else        EMIT_V(v[ia], v[ib], v[ic], col);
            const int t = ia; ia = ib; ib = ic; ic = t;
        }
        break;
    }
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_POLYGON: {
        NullSwVtx v0, va, vb;
        FETCH_V(v0, first);
        FETCH_V(va, first + 1);
        float col[4];
        rsx_fetch_attrib(st, 3, first, col);
        NullSwVtx* prev = &va;
        NullSwVtx* next = &vb;
        for (u32 i = 1; i + 1 < count; i++) {
            FETCH_V(*next, first + i + 1);
            EMIT_V(v0, *prev, *next, col);
            NullSwVtx* t = prev; prev = next; next = t;
        }
        break;
    }
    case RSX_PRIMITIVE_QUADS:
        for (u32 i = 0; i + 3 < count; i += 4) {
            NullSwVtx v0, v1, v2, v3;
            FETCH_V(v0, first + i);
            FETCH_V(v1, first + i + 1);
            FETCH_V(v2, first + i + 2);
            FETCH_V(v3, first + i + 3);
            float col[4];
            rsx_fetch_attrib(st, 3, first + i, col);
            EMIT_V(v0, v1, v2, col);
            EMIT_V(v0, v2, v3, col);
        }
        break;
    case RSX_PRIMITIVE_QUAD_STRIP: {
        NullSwVtx v[4];
        FETCH_V(v[0], first);
        FETCH_V(v[1], first + 1);
        for (u32 i = 0; i + 3 < count; i += 2) {
            const u32 a = i & 3u, b = (i + 1u) & 3u;
            const u32 c = (i + 2u) & 3u, d = (i + 3u) & 3u;
            FETCH_V(v[c], first + i + 2);
            FETCH_V(v[d], first + i + 3);
            float col[4];
            rsx_fetch_attrib(st, 3, first + i, col);
            EMIT_V(v[a], v[b], v[d], col);
            EMIT_V(v[a], v[d], v[c], col);
        }
        break;
    }
    default:
        break;   /* points and lines contribute no coverage here */
    }
    #undef EMIT_V
    #undef FETCH_V
    #undef TRI
}

/* Cold path of present(): dump the software framebuffer as a BMP. Kept out
 * of line so the normal present path is only a few instructions. */
static NULLSW_COLD void nullsw_dump_bmp(u32 presented)
{
    if (s_dump_written >= 40) return;
    char name[64];
    snprintf(name, sizeof name, "nullsw_%05u.bmp", (unsigned)presented);
    FILE* f = fopen(name, "wb");
    if (!f) return;
    u32 w = s_soft.width, h = s_soft.height, rowb = w * 3, rowp = (rowb + 3) & ~3u;
    u32 fsz = 54 + rowp * h;
    u8 hd[54] = {'B','M'};
    hd[2]=(u8)fsz; hd[3]=(u8)(fsz>>8); hd[4]=(u8)(fsz>>16); hd[5]=(u8)(fsz>>24);
    hd[10]=54; hd[14]=40;
    hd[18]=(u8)w; hd[19]=(u8)(w>>8); hd[22]=(u8)h; hd[23]=(u8)(h>>8);
    hd[26]=1; hd[28]=24;
    fwrite(hd, 1, 54, f);
    u8* row = (u8*)calloc(1, rowp);
    if (row) {
        for (u32 y = 0; y < h; y++) {
            const u32* src = s_soft.fb + (size_t)(h - 1 - y) * w;
            for (u32 x = 0; x < w; x++) {
                row[x*3+0] = (u8)src[x]; row[x*3+1] = (u8)(src[x] >> 8); row[x*3+2] = (u8)(src[x] >> 16);
            }
            fwrite(row, 1, rowp, f);
        }
        free(row);
    }
    fclose(f);
    s_dump_written++;
}

static void nullsw_draw_arrays(void* ud, u32 primitive, u32 first, u32 count)
{
    (void)ud;
    draw_prim(primitive, first, count);
}

static void nullsw_draw_indexed(void* ud, u32 primitive, u32 offset, u32 count)
{
    /* ponytail: index buffers are not read; the probe's geometry is
     * non-indexed. A backend that needs them reads them for real. */
    (void)ud; (void)primitive; (void)offset; (void)count;
}

static void nullsw_present(void* ud, u32 buffer_id)
{
    (void)ud; (void)buffer_id;
    if (!s_soft.fb) return;
    s_soft.last_present = s_soft.fb[s_soft.center_idx];
    const u32 presented = ++s_soft.presented;
    /* NULLSW_DUMP=<every N presents>: write the software framebuffer as
     * nullsw_<n>.bmp (at most 40 files), so a headless run can be looked at. */
    const int every = s_soft.dump_every;
    if (every > 0 && s_dump_written < 40 &&
        (presented % (u32)every) == 0)
        nullsw_dump_bmp(presented);
}

static rsx_backend s_nullsw_backend = {
    .userdata          = &s_soft,
    .set_render_target = nullsw_set_render_target,
    .set_vertex_attribs= nullsw_set_vertex_attribs,
    .clear             = nullsw_clear,
    .bind_texture      = nullsw_bind_texture,
    .draw_arrays       = nullsw_draw_arrays,
    .draw_indexed      = nullsw_draw_indexed,
    .present           = nullsw_present,
};

int rsx_null_backend_init(u32 width, u32 height, const char* title)
{
    memset(&s_soft, 0, sizeof(s_soft));
    s_soft.width  = width  ? width  : 1280;
    s_soft.height = height ? height : 720;
    const char* uva_env = getenv("NULLSW_UVATTR");
    s_soft.uva_attr = uva_env ? atoi(uva_env) : 8;
    const char* dump_env = getenv("NULLSW_DUMP");
    s_soft.dump_every = dump_env ? atoi(dump_env) : 0;
    const size_t n = (size_t)s_soft.width * (size_t)s_soft.height;
    s_soft.pixel_count = n;
    s_soft.center_idx = (size_t)(s_soft.height / 2u) * s_soft.width +
                        s_soft.width / 2u;
    s_soft.fb = (u32*)calloc(n, sizeof(u32));
    if (!s_soft.fb) return -1;
    /* The far plane, not calloc's zero: zero is the NEAR plane, so a guest
     * that enables the depth test before its first depth clear would draw
     * nothing at all under LESS. */
    float* const dp = (float*)malloc(n * sizeof(float));
    if (!dp) { free(s_soft.fb); s_soft.fb = NULL; return -1; }
    s_soft.depth = dp;
    nullsw_fill_f32(dp, n, 1.0f);
    rsx_set_backend(&s_nullsw_backend);
    printf("[RSX null] headless software backend %ux%u (%s)\n",
           s_soft.width, s_soft.height, title ? title : "");
    return 0;
}

void rsx_null_backend_shutdown(void)
{
    rsx_set_backend(NULL);
    free(s_soft.fb);      s_soft.fb      = NULL;
    free(s_soft.depth);   s_soft.depth   = NULL;
    free(s_soft.tex);     s_soft.tex     = NULL; s_soft.tex_cap = 0;
    free(s_soft.tex_tmp); s_soft.tex_tmp = NULL; s_soft.tex_tmp_cap = 0;
    s_soft.tex_ready = 0;
}

/* Headless has no event queue and no window to close. */
int rsx_null_backend_pump_messages(void) { return 0; }

void rsx_null_backend_present(void) { nullsw_present(NULL, 0); }
void* rsx_null_backend_get_hwnd(void) { return 0; }
void  rsx_null_backend_suppress_present(int on) { (void)on; }

u32 rsx_null_backend_debug_color(void) { return s_soft.clear_argb; }

u32 rsx_null_backend_readback_center(void)
{
    /* 0 means "nothing presented yet", so give a presented black pixel a
     * non-zero alpha the way a real drawable readback would. */
    return s_soft.presented ? (0xFF000000u | s_soft.last_present) : 0u;
}

u32 rsx_null_backend_guest_draws(void) { return 0; }

#endif /* _WIN32 */
