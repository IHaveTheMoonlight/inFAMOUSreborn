#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <chrono>
#include <mutex>
#include <thread>
#include "../ps3recomp/runtime/ppu/ppu_store_observer.h"

#if defined(__GNUC__) || defined(__clang__)
#  define ICP_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define ICP_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define ICP_NOINLINE    __attribute__((noinline))
#  define ICP_ALWAYS_INLINE inline __attribute__((always_inline))
#  define icp_bswap32(x)  __builtin_bswap32(x)
#elif defined(_MSC_VER)
#  include <stdlib.h>
#  define ICP_LIKELY(x)   (x)
#  define ICP_UNLIKELY(x) (x)
#  define ICP_NOINLINE    __declspec(noinline)
#  define ICP_ALWAYS_INLINE __forceinline
#  define icp_bswap32(x)  _byteswap_ulong(x)
#else
#  define ICP_LIKELY(x)   (x)
#  define ICP_UNLIKELY(x) (x)
#  define ICP_NOINLINE
#  define ICP_ALWAYS_INLINE inline
static inline uint32_t icp_bswap32(uint32_t x) {
    return ((x & 0xFFu) << 24) | ((x & 0xFF00u) << 8) | ((x >> 8) & 0xFF00u) | (x >> 24);
}
#endif
// v150: F7 cap toggle + high-resolution waitable timer for jitter-free frame pacing under Wine/Windows
// (declared by hand: no <windows.h> in this header because stubs.cpp includes it).
#ifdef _WIN32
#include <immintrin.h>
extern "C" {
__declspec(dllimport) short __stdcall GetAsyncKeyState(int vKey);
__declspec(dllimport) void* __stdcall CreateWaitableTimerExW(void* sa, const wchar_t* name, unsigned long flags, unsigned long access);
__declspec(dllimport) int __stdcall SetWaitableTimer(void* hTimer, const int64_t* dueTime, long period, void* compRoutine, void* arg, int resume);
__declspec(dllimport) unsigned long __stdcall WaitForSingleObject(void* hHandle, unsigned long ms);
}
static inline bool icp_f7_down() { return (GetAsyncKeyState(0x76) & 0x8000) != 0; }
static ICP_NOINLINE void icp_sleep_until_hr(int64_t rem_us) {
    /* Under Wine/Proton, std::this_thread::sleep_for uses coarse Sleep() which oversleeps 2-5 ms,
     * causing 20+ >20ms stutters per 300 frames at 60 FPS. Use a per-thread HIGH_RESOLUTION
     * waitable timer for waits > 500 us (leaving only a 400 us PAUSE-spin margin) so main yields
     * its CPU core to SPU workers during the wait while hitting sub-0.1 ms wake precision. */
    if (rem_us <= 500) return;
    static thread_local void* t_cap_tm = nullptr;
    static thread_local bool t_cap_tm_init = false;
    if (!t_cap_tm_init) {
        t_cap_tm_init = true;
        t_cap_tm = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002UL /*HIGH_RESOLUTION*/, 0x001F0003UL);
    }
    const int64_t sleep_us = rem_us - 400;
    if (t_cap_tm) {
        int64_t due = -(sleep_us * 10LL); /* 100ns units, negative = relative */
        if (SetWaitableTimer(t_cap_tm, &due, 0, nullptr, nullptr, 0)) {
            WaitForSingleObject(t_cap_tm, 0xFFFFFFFFUL);
            return;
        }
    }
    if (rem_us > 2000) std::this_thread::sleep_for(std::chrono::microseconds(rem_us - 1500));
}
static inline void icp_spin_pause() { _mm_pause(); _mm_pause(); _mm_pause(); _mm_pause(); }
#else
static inline bool icp_f7_down() { return false; }
static ICP_NOINLINE void icp_sleep_until_hr(int64_t rem_us) {
    if (rem_us > 2500) std::this_thread::sleep_for(std::chrono::microseconds(rem_us - 2000));
}
static inline void icp_spin_pause() { std::this_thread::yield(); }
#endif

extern "C" uint8_t* vm_base;
extern "C" volatile int g_ui_fps_cap;   // v194 settings menu (rsx_ui_overlay.c): -2 unset, 0 off, else fps
extern "C" void (*volatile g_ps3_fz_title_dump)(const char*);
// SPU coherency bitmap (spu_coherency.c). A marked 128-byte line makes the lifted
// code's inline stores fall back to vm_write32, the only place the observer runs.
extern "C" unsigned char s_coh_bitmap[];
extern "C" volatile int s_coh_armed;

namespace infamous_clock_probe {
// BCES00220: [TOC 0x78BFC0-0x7F08]=0x76959C,
// [0x76959C-0x7FF8]=0x7BC650. func_00078AA0 updates this clock.
constexpr uint32_t base = 0x7BC650;
using Clock = std::chrono::steady_clock;
static Clock::time_point start;
struct Change { uint32_t bits = 0, lr = 0; double time = 0; bool seen = false; };
static Change changes[16];
static std::mutex lock;
static uint32_t word(uint32_t addr)
{
    if (ICP_LIKELY((addr & 3u) == 0u)) {
        const volatile uint32_t* p = reinterpret_cast<const volatile uint32_t*>(vm_base + addr);
        return icp_bswap32(*p);
    }
    const volatile uint8_t* p = vm_base + addr;
    return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3];
}
static float number(uint32_t bits) { float f; std::memcpy(&f, &bits, 4); return f; }
static double elapsed() { return std::chrono::duration<double>(Clock::now() - start).count(); }
static bool stopped(uint32_t bits)
{
    // Zero, near zero (|f| < 0.01: a slow-motion ramp's floor) or not finite.
    return (bits & 0x7f800000U) == 0x7f800000U || (bits & 0x7fffffffU) < 0x3c23d70aU;
}
static ICP_NOINLINE void observe_log_transition(double now, unsigned channel, uint32_t old, uint32_t value, uint32_t lr)
{
    std::fprintf(stderr, "[SIM-SCALE] t=%.3f channel=%u %g -> %g bits=%08X callerLR=%08X\n",
                 now, channel, number(old), number(value), value, lr);
}
static ICP_NOINLINE void observe(uint32_t addr, uint32_t value, uint32_t lr)
{
    const uint32_t off = addr - (base + 0x34u);
    if (ICP_LIKELY(off >= 0x40u || (off & 3u))) return;
    uint32_t old = word(addr);
    if (old == value) return;
    unsigned channel = off >> 2;
    double now = elapsed();
    { std::lock_guard<std::mutex> guard(lock); changes[channel] = {value, lr, now, true}; }
    if (stopped(old) != stopped(value)) observe_log_transition(now, channel, old, value, lr);
}
static ICP_NOINLINE void dump(const char* why)
{
    // Diagnostic snapshots can straddle a guest update; they never modify it.
    uint32_t w[0x90 / 4];
    for (unsigned i = 0; i < sizeof(w)/sizeof(w[0]); ++i) w[i] = word(base + i*4);
    Change saved[16];
    { std::lock_guard<std::mutex> guard(lock); std::memcpy(saved, changes, sizeof saved); }
    std::fprintf(stderr,
        "[SIM-CLOCK] t=%.3f %s base=%08X raw_dt=%g | "
        "timer0 ticks=%u dt=%g scale=%g | timer1 ticks=%u dt=%g scale=%g | "
        "timer2 ticks=%u dt=%g scale=%g | ramp start=%d in=%d out=%d end=%d target=%g | lastTB=%08X%08X\n",
        elapsed(), why, base, number(w[0]), w[1], number(w[2]), number(w[4]),
        w[5], number(w[6]), number(w[8]), w[9], number(w[10]), number(w[12]),
        (int32_t)w[29], (int32_t)w[30], (int32_t)w[31], (int32_t)w[32], number(w[33]), w[34], w[35]);
    char line[1600];
    size_t used = (size_t)std::snprintf(line, sizeof line, "[SIM-FACTORS]");
    for (unsigned i = 0; i < 16 && used < sizeof(line) - 90; ++i) {
        const Change& c = saved[i];
        used += (size_t)std::snprintf(line + used, sizeof(line) - used,
            " %u=%g(last=%08X lr=%08X t=%.2f%s)", i, number(w[13+i]),
            c.bits, c.lr, c.time, c.seen ? "" : " unseen");
    }
    std::fprintf(stderr, "%s\n", line);
}
// v148 INFAMOUS_FPS_CAP=<fps> (default off): pace the game's frame to at most <fps> by sleeping on the main
// thread when func_00078AA0 (the once-per-frame clock update, only caller 0x192E2C) stores the frame's raw dt
// (clock +0x00). The game measures dt from the timebase itself, so a capped run is simply a slower-framing run -- game
// speed is unchanged. When capped (e.g. 60 fps test mode), we also measure true active frame work time (excluding
// cap-sleep) so [FPSCAP] reports the exact extrapolated uncapped FPS ceiling (mean / p50 / p95 / headroom).
static Clock::duration cap_period{0};
static Clock::time_point cap_next{}, cap_win{}, cap_work_start{};
static unsigned cap_frames = 0, cap_slept_frames = 0, cap_work_n = 0;
static double cap_slept_ms = 0, cap_work_sum_ms = 0;
static float cap_work_samples[1024];
static bool sim_on = false;
static bool cap_on = false;
static bool cap_key = false, cap_active = true;   // v150: INFAMOUS_FPS_CAP_KEY=1 -> F7 toggles the cap live
static bool cap_env_forced = false;               // explicit INFAMOUS_FPS_CAP=<fps> overrides settings.ini UI_FPS_CAP=0
static int cap_ui_seen = -3;
static int cap_steady = -1;                       // cached steady menu cap (>=0), -1 = run settings logic
static void cap_select_p50_p95(float* a, unsigned n, float* p50_out, float* p95_out)
{
    const unsigned i50 = n / 2;
    const unsigned i95 = (n * 95) / 100;
    std::nth_element(a, a + i95, a + n);
    *p95_out = a[i95];
    if (i50 < i95) {
        std::nth_element(a, a + i50, a + i95);
        *p50_out = a[i50];
    } else {
        *p50_out = a[i50];
    }
}
static ICP_NOINLINE void cap_log_settings_unlimited()
{
    std::fprintf(stderr, "[FPSCAP] v194 settings: Unlimited (uncapped)\n");
}
static ICP_NOINLINE void cap_log_settings_fps(int uc)
{
    std::fprintf(stderr, "[FPSCAP] v194 settings: %d fps cap\n", uc);
}
static ICP_NOINLINE void cap_log_f7(bool on)
{
    std::fprintf(stderr, "[FPSCAP] v150 F7 -> cap %s\n", on ? "ON" : "OFF");
}
static ICP_NOINLINE void cap_report_10s(Clock::time_point after_sleep)
{
    const double s = std::chrono::duration<double>(after_sleep - cap_win).count();
    const double cap_hz = 1.0 / std::chrono::duration<double>(cap_period).count();
    const double budget_ms = 1000.0 / cap_hz;
    const unsigned sn = cap_work_n < 1024 ? cap_work_n : 1024;
    if (cap_work_n > 0 && sn > 0) {
        float fp50 = 0.0f, fp95 = 0.0f;
        cap_select_p50_p95(cap_work_samples, sn, &fp50, &fp95);
        const double w_mean = cap_work_sum_ms / (double)cap_work_n;
        const double w_p50  = (double)fp50;
        const double w_p95  = (double)fp95;
        const double ext_mean = w_mean > 0.01 ? (1000.0 / w_mean) : 0.0;
        const double ext_p50  = w_p50  > 0.01 ? (1000.0 / w_p50)  : 0.0;
        const double headroom = budget_ms > 0.0 ? (100.0 * (budget_ms - w_mean) / budget_ms) : 0.0;
        std::fprintf(stderr,
            "[FPSCAP] v148 10s: %.2f fps (cap %.1f), %u of %u frames waited, %.2f ms avg wait | "
            "work %.2f ms (p50 %.2f, p95 %.2f) -> extrapolated uncapped: %.1f fps (p50 %.1f fps, headroom %.1f%%)\n",
            cap_frames / s, cap_hz, cap_slept_frames, cap_frames,
            cap_slept_frames ? cap_slept_ms / cap_slept_frames : 0.0,
            w_mean, w_p50, w_p95, ext_mean, ext_p50, headroom);
    } else {
        std::fprintf(stderr, "[FPSCAP] v148 10s: %.2f fps (cap %.1f), %u of %u frames waited, %.2f ms avg wait\n",
            cap_frames / s, cap_hz, cap_slept_frames, cap_frames,
            cap_slept_frames ? cap_slept_ms / cap_slept_frames : 0.0);
    }
    cap_win = after_sleep; cap_frames = cap_slept_frames = cap_work_n = 0;
    cap_slept_ms = 0; cap_work_sum_ms = 0;
}
static Clock::time_point cap_pace_inner(bool want_end, Clock::time_point pre_now)
{
    {   // v194: the settings menu's Frame Rate Limit wins over F7 / the launcher,
        // unless INFAMOUS_FPS_CAP=<fps> was explicitly forced for a capped test run
        // and the user has not interactively changed the in-game menu since startup.
        const int uc = g_ui_fps_cap;
        static int cur = -3;
        if (uc >= 0) {
            /* Steady setting: cached menu cap matches the active cap, the forced env
             * override is absent and the UI has already been sampled. */
            if (ICP_LIKELY(uc == cap_steady)) {
                if (uc == 0) return want_end ? pre_now : Clock::time_point{};
                goto paced;
            }
            /* Forced env cap with an unchanged menu value: the settings block below
             * is a no-op and cap_steady is already -1. */
            if (ICP_LIKELY(cap_env_forced && uc == cap_ui_seen)) {
                cap_steady = -1;
                goto paced;
            }
            if (cap_ui_seen == -3) cap_ui_seen = uc;
            const bool user_changed = (uc != cap_ui_seen);
            if (user_changed) { cap_env_forced = false; cap_ui_seen = uc; }
            if (!cap_env_forced) {
                if (uc == 0) {
                    if (cur != 0) {
                        cur = 0;
                        cap_work_start = Clock::time_point{};
                        cap_log_settings_unlimited();
                    }
                    cap_steady = 0;
                    return want_end ? pre_now : Clock::time_point{};
                }
                if (uc != cur) {
                    cur = uc;
                    cap_period = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1.0 / uc));
                    cap_next = Clock::time_point{};
                    cap_work_start = Clock::time_point{};
                    cap_log_settings_fps(uc);
                }
                cap_steady = uc;
                goto paced;
            }
            cap_steady = -1;
        }
    }
    if (cap_key && !cap_env_forced) {
        static bool was = false;
        const bool down = icp_f7_down();
        if (down && !was) {
            cap_active = !cap_active; cap_next = Clock::time_point{}; cap_work_start = Clock::time_point{};
            cap_log_f7(cap_active);
        }
        was = down;
        if (!cap_active) return want_end ? pre_now : Clock::time_point{};
    }
    cap_steady = -1;
paced:
    /* When ADAPT_LOD is active its begin() sample is the frame's pacing start, so
     * the per-frame path needs only one steady_clock read. */
    const Clock::time_point now = want_end ? pre_now : Clock::now();
    if (cap_win == Clock::time_point{}) cap_win = now;
    if (cap_work_start != Clock::time_point{}) {
        const double wms = std::chrono::duration<double, std::milli>(now - cap_work_start).count();
        if (wms > 0.05 && wms < 250.0) {
            cap_work_sum_ms += wms;
            if (cap_work_n < 1024) cap_work_samples[cap_work_n] = (float)wms;
            cap_work_n++;
        }
    }
    Clock::time_point after_sleep = now;
    if (cap_next == Clock::time_point{} || now > cap_next + cap_period) cap_next = now;   // first frame / after a hitch: resync cleanly
    else if (now < cap_next) {
        const Clock::duration rem = cap_next - now;
        if (rem > std::chrono::microseconds(500)) {
            const int64_t rem_us = std::chrono::duration_cast<std::chrono::microseconds>(rem).count();
            icp_sleep_until_hr(rem_us);
        }
        Clock::time_point t = Clock::now();
        while (t < cap_next) { icp_spin_pause(); t = Clock::now(); }
        after_sleep = t;
        cap_slept_frames++; cap_slept_ms += std::chrono::duration<double, std::milli>(rem).count();
    }
    cap_work_start = after_sleep;
    cap_next += cap_period;
    cap_frames++;
    if (ICP_UNLIKELY(after_sleep - cap_win >= std::chrono::seconds(10))) {
        cap_report_10s(after_sleep);
        /* The report formats/logs after after_sleep; sample the real end time
         * on that rare frame so its work is not charged to the next frame. */
        return want_end ? Clock::now() : Clock::time_point{};
    }
    return want_end ? after_sleep : Clock::time_point{};
}
// v237B ADAPT_LOD (default 0 = off): ADAPTIVE draw distance. Measures the game's frame WORK time at the per-frame clock
// update (interval from the end of the previous cap_pace to the start of this one = frame interval minus any frame-cap
// sleep), keeps an EMA (ADAPT_LOD_TAU frames, default 30) and moves a factor g_v237_lodf in [ADAPT_LOD_MIN /
// LOD_CLASS_SCALE, 1] that the world-cull job hook (spu/jobmod_50f371dc382d_e3D90/lodx_v231.h) multiplies into each
// job's LOD switch table: below ADAPT_LOD_LO_FPS (default 58) the draw distance slides toward ADAPT_LOD_MIN (default 1 =
// original game), above ADAPT_LOD_HI_FPS (default 64) it slides back to the full LOD_CLASS_SCALE; in between it holds
// (hysteresis). A full sweep takes ADAPT_LOD_SEC (default 2) seconds of out-of-band frames (no flicker / pop thrash).
// ADAPT_LOD_PHASE=0|1: active only on that parity of the PS3_AB phase (in-run A/B). F5 still forces the original table.
// g_v237_lodf == 1 is exactly the pre-v237 path. Log: [LODADAPT] every 10 s.
extern "C" volatile float g_v237_lodf;
extern "C" volatile int g_ab_phase;
namespace lodadapt {
static int on = -1, phase = -1;
static float fmin = 1.f, cur = 1.f, kscale = 1.f;
static double ema = 0, lo_ms = 15.63, hi_ms = 17.24, sweep_ms = 2000, alpha = 1.0 / 30;
static Clock::time_point last_end{}, win{};
static double st_sum = 0, st_ms = 0; static unsigned st_n = 0, st_lo = 0, st_hi = 0, st_act = 0;
static double envd(const char* n, double d) { const char* e = std::getenv(n); return (e && *e) ? std::atof(e) : d; }
static ICP_NOINLINE void init()
{
    const char* e = std::getenv("ADAPT_LOD");
    on = (e && *e == '1') ? 1 : 0;
    if (!on) return;
    const char* k = std::getenv("LOD_CLASS_SCALE");
    kscale = k ? (float)std::atof(k) : 1.f;
    if (!(kscale >= 0.25f && kscale <= 20.f)) kscale = 1.f;
    const double mins = envd("ADAPT_LOD_MIN", 1.0);
    fmin = (float)(mins / kscale);
    if (!(fmin > 0.05f) || fmin >= 1.f) { on = 0; std::fprintf(stderr, "[LODADAPT] v237B off: LOD_CLASS_SCALE %.2f <= ADAPT_LOD_MIN %.2f\n", kscale, mins); return; }
    const double lf = envd("ADAPT_LOD_LO_FPS", 58.0), hf = envd("ADAPT_LOD_HI_FPS", 64.0);
    hi_ms = 1000.0 / (lf > 5 ? lf : 58.0); lo_ms = 1000.0 / (hf > lf ? hf : lf + 1.0);
    const double sec = envd("ADAPT_LOD_SEC", 2.0); sweep_ms = (sec > 0.1 ? sec : 2.0) * 1000.0;
    const double tau = envd("ADAPT_LOD_TAU", 30.0); alpha = 1.0 / (tau >= 1.0 ? tau : 1.0);
    const char* p = std::getenv("ADAPT_LOD_PHASE"); phase = (p && (*p == '0' || *p == '1')) ? *p - '0' : -1;
    std::fprintf(stderr, "[LODADAPT] v237B adaptive draw distance ON: scale %.2f..%.2f, lower below %.1f fps (%.2f ms), raise above %.1f fps (%.2f ms), sweep %.1f s, tau %.0f frames, phase %d\n",
                 kscale * fmin, kscale, 1000.0 / hi_ms, hi_ms, 1000.0 / lo_ms, lo_ms, sweep_ms / 1000.0, 1.0 / alpha, phase);
}
static ICP_NOINLINE void report(Clock::time_point now)
{
    std::fprintf(stderr, "[LODADAPT] 10s: %u frames %.2f ms avg work, ema %.2f ms, phase %d %s, mean scale %.3f (x%.3f), at min %.0f%%, at full %.0f%%\n",
                 st_n, st_ms / st_n, ema, g_ab_phase, st_act ? "active" : "inactive", kscale * st_sum / st_n, st_sum / st_n,
                 100.0 * st_lo / st_n, 100.0 * st_hi / st_n);
    win = now; st_sum = st_ms = 0; st_n = st_lo = st_hi = st_act = 0;
}
static ICP_NOINLINE void begin(Clock::time_point now)
{
    if (win == Clock::time_point{}) win = now;
    if (last_end != Clock::time_point{}) {
        const double ms = std::chrono::duration<double, std::milli>(now - last_end).count();
        if (ms > 0 && ms < 250.0) {   // loading / pause gaps are not frames
            const double s = ms < 2.0 * hi_ms ? ms : 2.0 * hi_ms;   // one hitch must not swing the EMA
            ema = (ema <= 0) ? s : ema + (s - ema) * alpha;
            const bool act = phase < 0 || (g_ab_phase & 1) == phase;
            float c = cur;
            if (!act) c = 1.f;
            else {
                const float step = (float)((1.0 - fmin) * s / sweep_ms);
                if (ema > hi_ms) { c -= step; if (c < fmin) c = fmin; }
                else if (ema < lo_ms) { c += step; if (c > 1.f) c = 1.f; }
            }
            cur = c; g_v237_lodf = c;
            st_sum += c; st_ms += ms; st_n++; st_lo += c <= fmin; st_hi += c >= 1.f; st_act += act;
        }
    }
    if (ICP_UNLIKELY(now - win >= std::chrono::seconds(10) && st_n)) report(now);
}
static void end(Clock::time_point t) { last_end = t; }
static inline bool active()
{
    int v = on;
    if (ICP_UNLIKELY(v < 0)) { init(); v = on; }
    return v > 0;
}
}
static ICP_NOINLINE void cap_pace_slow()
{
    const bool lod_on = lodadapt::active();
    Clock::time_point begin_now{};
    if (ICP_UNLIKELY(lod_on)) { begin_now = Clock::now(); lodadapt::begin(begin_now); }
    const Clock::time_point end = cap_pace_inner(lod_on, begin_now);
    if (ICP_UNLIKELY(lod_on)) lodadapt::end(end);
}
/* Inline gate: ADAPT_LOD resolved off and the menu cap steady unlimited.
 * Anything else (first init, capped frames, ADAPT_LOD, F7) takes the slow body.
 * Inlining into the store observers removes a jump on every raw-dt store. */
static ICP_ALWAYS_INLINE void cap_pace()
{
    if (ICP_LIKELY(lodadapt::on == 0 && g_ui_fps_cap == 0 && cap_steady == 0)) return;
    cap_pace_slow();
}
/* Cap-only observer: the observer range is narrowed to the raw-dt word, so
 * clock-field stores never pay for the SIM factor probe. Installed only while
 * cap_on is true, so the per-store fast path only validates the address. */
static void observe_cap(uint32_t addr, uint32_t value, uint32_t lr)
{
    (void)value; (void)lr;
    if (ICP_LIKELY(addr == base)) cap_pace();
}
static void observe_all(uint32_t addr, uint32_t value, uint32_t lr)
{
    if (ICP_UNLIKELY(addr == base && cap_on)) cap_pace();
    observe(addr, value, lr);   /* this observer is installed only when sim_on is set */
}
static void mark_line(uint32_t a)
{
    uint32_t line = a >> 7;
    s_coh_bitmap[line >> 3] |= (unsigned char)(1u << (line & 7));
}
static void init()
{
    const char* e = std::getenv("INFAMOUS_SIM_TRACE");
    const char* cap = std::getenv("INFAMOUS_FPS_CAP");
    double cap_fps = cap ? std::atof(cap) : 0.0;
    if (cap && cap_fps >= 5.0 && cap_fps <= 1000.0) {
        cap_env_forced = true;
    }
    { const char* k = std::getenv("INFAMOUS_FPS_CAP_KEY");
      if (k && *k == '1') { cap_key = true; cap_active = cap_env_forced; if (!(cap_fps >= 5.0 && cap_fps <= 1000.0)) cap_fps = 30.0;
                            std::fprintf(stderr, "[FPSCAP] v150 F7 toggles a %.0f fps cap (starts %s)\n", cap_fps, cap_active ? "ON" : "OFF"); } }
    sim_on = e && !std::strcmp(e, "1");
    if (!sim_on && !(cap_fps >= 5.0 && cap_fps <= 1000.0)) return;
    if (word(0x7840B8) != 0x76959C || word(0x7615A4) != base) {
        std::fprintf(stderr, "[SIM-CLOCK] disabled: ELF clock layout differs from BCES00220\n");
        return;
    }
    start = Clock::now();
    if (cap_fps >= 5.0 && cap_fps <= 1000.0) {
        cap_period = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1.0 / cap_fps));
        cap_on = (cap_period.count() > 0);
        if (cap_on) {
            mark_line(base);   // the raw-dt store must leave the inline fast path to reach the observer
            s_coh_armed = 1;
            if (sim_on) g_ppu_store_observer = {base, 0x74, observe_all};
            else        g_ppu_store_observer = {base, 4, observe_cap};   /* observe_cap assumes cap_on */
        }
        std::fprintf(stderr, "[FPSCAP] v148 frame cap %.1f fps (INFAMOUS_FPS_CAP; paced at the per-frame clock update)\n", cap_fps);
    }
    if (!sim_on) return;
    // Inline stores bypass vm_write32 unless their line is marked (bits are sticky).
    for (uint32_t a : {base + 0x34, base + 0x70}) {
        uint32_t line = a >> 7;
        s_coh_bitmap[line >> 3] |= (unsigned char)(1u << (line & 7));
    }
    s_coh_armed = 1;
    g_ppu_store_observer = {base, 0x74, observe_all};   // v148: + raw dt (FPS cap); observe() filters to the factors
    g_ps3_fz_title_dump = dump;
    std::fprintf(stderr, "[SIM-CLOCK] read-only timer probe enabled; F8 includes timers and factor callers\n");
    std::thread([] {
        // World timer (all 16 factors) vs. the factor-0-only timer: if the
        // latter advances and the former does not, the simulation is frozen.
        uint32_t world = word(base + 4), real = word(base + 0x24);
        bool frozen = false;
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(5));
            uint32_t w2 = word(base + 4), r2 = word(base + 0x24);
            bool now_frozen = w2 == world && r2 != real;
            if (now_frozen != frozen)
                std::fprintf(stderr, "[SIM-FROZEN] t=%.3f %s: world ticks %u->%u, real ticks %u->%u\n",
                             elapsed(), now_frozen ? "WORLD CLOCK STOPPED" : "world clock running again",
                             world, w2, real, r2);
            frozen = now_frozen; world = w2; real = r2;
            dump(frozen ? "periodic FROZEN" : "periodic");
        }
    }).detach();
}
}
