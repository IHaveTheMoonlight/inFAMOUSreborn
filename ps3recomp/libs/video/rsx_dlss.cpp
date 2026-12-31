/* Temporal upscaling for the D3D12 backend: NVIDIA DLSS (DLAA + upscaling, DLSS=1) or AMD FSR 3.1 / FSR 4 (FSR=1,
 * through the AMD FSR API: FSR 4 on Radeon RX 7000 / 9000, FSR 3.1 on every other GPU). Both get the same inputs from
 * here; see rsx_dlss.h for what the backend hands over and the env switches.
 *
 * Per presented gameplay frame:
 *   1. copy the finished back buffer into colour_in (DLSS needs a shader-readable input),
 *   2. compute pass: scene depth -> R32F copy for DLSS + per-pixel motion vectors (camera reprojection),
 *   3. DLSS evaluate (DLAA: input size == output size) -> out,
 *   4. copy out back into the back buffer.
 * The port's overlay is drawn after this, so the FPS counter and menus never go through DLSS. */
#include <windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#if defined(__SSE4_1__)
#include <smmintrin.h>
#endif
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#include <arm_neon.h>
#endif

#ifdef PS3RECOMP_NGX
#include "nvsdk_ngx.h"
#include "nvsdk_ngx_defs.h"
#include "nvsdk_ngx_params.h"
#include "nvsdk_ngx_helpers_d3d.h"
#endif
#ifdef PS3RECOMP_FFX
#include "api/include/ffx_api.h"
#include "api/include/dx12/ffx_api_dx12.h"
#include "upscalers/include/ffx_upscale.h"
#include "framegeneration/include/ffx_framegeneration.h"
#include "framegeneration/include/dx12/ffx_api_framegeneration_dx12.h"
#include <dxgi1_6.h>
#endif
#include "rsx_dlss.h"
#include "rsx_getenv_cache.h"   /* getenv() literals cached once per translation unit */

#ifdef _MSC_VER
#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "d3dcompiler.lib")
#  define DLSS_INLINE __forceinline
#  define DLSS_NOINLINE __declspec(noinline)
#  define DLSS_COLD
#  define DLSS_LIKELY(x)   (x)
#  define DLSS_UNLIKELY(x) (x)
#else
#  define DLSS_INLINE inline __attribute__((always_inline))
#  define DLSS_NOINLINE __attribute__((noinline))
#  define DLSS_COLD __attribute__((cold))
#  define DLSS_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define DLSS_UNLIKELY(x) __builtin_expect(!!(x), 0)
#endif

namespace {

/* ---------------------------------------------------------------- configuration */
struct Cfg {
    int mode = 0;            /* 0 off, 1 on */
    int up = 0;              /* DLSS_MODE: 0 DLAA, 1 Quality, 2 Balanced, 3 Performance, 4 Ultra Performance */
    int jitter = 1, mv = 1, mvfix = 1, debug_mv = 0, probe = 0;
    float mipbias = -1.0f, jsign = 1.0f;
    int mipbias_set = 0;     /* DLSS_MIPBIAS given (else log2(render / output) - 1) */
    int preset = 0;          /* NVSDK_NGX_DLSS_Hint_Render_Preset value, 0 = default */
    int backend = 0;         /* 0 NVIDIA DLSS (NGX), 1 AMD FSR (FSR API) */
    float fsr_sharp = 0.0f;  /* FSR_SHARPNESS: FSR's own sharpening (RCAS), 0 off .. 1 */
    char fsr_ver[16] = {0};  /* FSR_VERSION: pick the FSR provider whose name contains this ("3.1", "4"), else the best */
    int fg = 0;              /* FSR_FG=1: AMD FSR frame generation (with DLSS or FSR upscaling) */
};
/* share of the output size each mode renders at: NVIDIA's ratios (DLSS_MODE) and AMD's (FSR_MODE: 1.5x/1.7x/2x/3x) */
const float kModeRatio[5] = { 1.0f, 0.6667f, 0.58f, 0.5f, 0.3333f };
const char* const kModeName[5] = { "DLAA", "Quality", "Balanced", "Performance", "Ultra Performance" };
const float kFsrRatio[5] = { 1.0f, 1.0f / 1.5f, 1.0f / 1.7f, 0.5f, 1.0f / 3.0f };
const char* const kFsrName[5] = { "Native AA", "Quality", "Balanced", "Performance", "Ultra Performance" };
Cfg g;
std::atomic<int> s_cfg_state{0};            /* 0 unloaded, 1 loading, 2 ready */
/* Hot hook predicates in one atomic word: one acquire load serves every
 * per-draw / per-frame fast check. */
enum : uint32_t {
    kHotLoaded    = 1u << 0,
    kHotActive    = 1u << 1,   /* (s_ngx_ok || s_ffx_ok) && !s_failed */
    kHotUpscaling = 1u << 2,   /* active && output != render size */
    kHotHooks     = 1u << 3,   /* g.mode || g.probe */
    kHotJitter    = 1u << 4,   /* active && g.jitter && render size known */
    kHotCam       = 1u << 5    /* active && g.mv */
};
std::atomic<uint32_t> s_hot_bits{0};
std::atomic<uint64_t> s_mip_bias_cached{0}; /* high 32 = ready flag, low 32 = float bits */
inline float ratio_of(int m) { return g.backend ? kFsrRatio[m] : kModeRatio[m]; }
inline const char* name_of(int m) { return g.backend ? kFsrName[m] : kModeName[m]; }
#define TAG (g.backend ? "[FSR]" : "[DLSS]")

inline uint32_t float_bits(float v) { uint32_t b; memcpy(&b, &v, sizeof b); return b; }
inline float bits_float(uint32_t b) { float v; memcpy(&v, &b, sizeof v); return v; }

void publish_hot();
DLSS_NOINLINE DLSS_COLD void cfg_load_slow();

inline void cfg_load()
{
    if (DLSS_UNLIKELY(s_cfg_state.load(std::memory_order_acquire) != 2)) cfg_load_slow();
}

void cfg_load_slow()
{
    int expected = 0;
    if (!s_cfg_state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
        while (s_cfg_state.load(std::memory_order_acquire) != 2) { }
        return;
    }
    /* v243K: the in-game Settings menu stores one UPSCALER=<off|dlaa|dlss_quality|dlss_balanced|dlss_performance|
     * fsr_native|fsr_quality|fsr_balanced|fsr_performance> (settings.ini); explicit DLSS / FSR env still wins. */
    {   const char* u = getenv("UPSCALER");
        /* These are rewritten by _putenv_s below; read the live environment directly. */
        const char* d0 = (getenv)("DLSS"); const char* f0 = (getenv)("FSR");
        if (u && *u && !(d0 && *d0) && !(f0 && *f0)) {
            const char* m = strchr(u, '_');
            if (!_stricmp(u, "dlaa") || !_strnicmp(u, "dlss", 4)) {
                _putenv_s("DLSS", "1"); d0 = "1";
                if (m) _putenv_s("DLSS_MODE", m + 1);
            } else if (!_strnicmp(u, "fsr", 3)) {
                _putenv_s("FSR", "1"); f0 = "1";
                if (m && _stricmp(m + 1, "native")) _putenv_s("FSR_MODE", m + 1);
            }
        }
        const char* e = d0;
        if (e && *e && *e != '0' && _stricmp(e, "off") != 0) g.mode = 1;
        if ((e = getenv("DLSS_JITTER")) && *e == '0') g.jitter = 0;
        if ((e = getenv("DLSS_MV")) && *e == '0') g.mv = 0;
        if ((e = getenv("DLSS_MVFIX")) && *e == '0') g.mvfix = 0;
        if ((e = getenv("DLSS_DEBUG")) && _stricmp(e, "mv") == 0) g.debug_mv = 1;
        if (e && _stricmp(e, "depth") == 0) g.debug_mv = 2;
        if (e && _stricmp(e, "warp") == 0) g.debug_mv = 3;
        if (e && _stricmp(e, "nowarp") == 0) g.debug_mv = 4;
        if (e && _stricmp(e, "zcheck") == 0) g.debug_mv = 5;
        if ((e = getenv("DLSS_MIPBIAS")) && *e) { g.mipbias = (float)atof(e); g.mipbias_set = 1; }
        if ((e = (getenv)("DLSS_MODE")) && *e) {
            if (!_stricmp(e, "quality")) g.up = 1;
            else if (!_stricmp(e, "balanced")) g.up = 2;
            else if (!_stricmp(e, "performance")) g.up = 3;
            else if (!_stricmp(e, "ultra") || !_stricmp(e, "ultraperformance")) g.up = 4;
        }
        if ((e = getenv("DLSS_JSIGN")) && *e == '-') g.jsign = -1.0f;
        if ((e = getenv("DLSS_PROBE")) && *e) { const int pv = atoi(e); g.probe = pv > 0 ? pv : 1; }
        if ((e = getenv("DLSS_PRESET")) && *e) {
            const char c = (char)toupper((unsigned char)*e);
            if (c >= 'A' && c <= 'O') g.preset = c - 'A' + 1;   /* A = 1 ... K = 11 (nvsdk_ngx_defs.h) */
        }
        e = f0;
        if (e && *e && *e != '0' && _stricmp(e, "off") != 0) {
            g.mode = 1; g.backend = 1; g.up = 0;
            if ((e = (getenv)("FSR_MODE")) && *e) {
                if (!_stricmp(e, "quality")) g.up = 1;
                else if (!_stricmp(e, "balanced")) g.up = 2;
                else if (!_stricmp(e, "performance")) g.up = 3;
                else if (!_stricmp(e, "ultra") || !_stricmp(e, "ultraperformance")) g.up = 4;
            }
            if ((e = getenv("FSR_SHARPNESS")) && *e) { g.fsr_sharp = (float)atof(e); if (g.fsr_sharp < 0) g.fsr_sharp = 0; if (g.fsr_sharp > 1) g.fsr_sharp = 1; }
            if ((e = getenv("FSR_VERSION")) && *e) { strncpy(g.fsr_ver, e, sizeof g.fsr_ver - 1); g.fsr_ver[sizeof g.fsr_ver - 1] = '\0'; }
        }
        if ((e = getenv("FSR_FG")) && *e && *e != '0' && _stricmp(e, "off") != 0) g.fg = 1;
    }
    publish_hot();
    s_cfg_state.store(2, std::memory_order_release);
}

/* ---------------------------------------------------------------- NGX state */
ID3D12Device* s_dev = nullptr;
int s_ngx_ok = 0, s_ffx_ok = 0, s_failed = 0;
#ifdef PS3RECOMP_NGX
NVSDK_NGX_Parameter* s_params = nullptr;
NVSDK_NGX_Handle* s_feature = nullptr;
#endif
#ifdef PS3RECOMP_FFX
/* AMD FSR API (amd_fidelityfx_loader_dx12.dll, loaded at run time; it loads amd_fidelityfx_upscaler_dx12.dll) */
PfnFfxCreateContext p_ffxCreate = nullptr;
PfnFfxDestroyContext p_ffxDestroy = nullptr;
PfnFfxQuery p_ffxQuery = nullptr;
PfnFfxDispatch p_ffxDispatch = nullptr;
PfnFfxConfigure p_ffxConfigure = nullptr;
ffxContext s_ffx = nullptr;
/* frame generation: AMD's swap chain proxy (wraps the port's swap chain) + the generation context */
ffxContext s_fg_sc = nullptr, s_fg = nullptr;
IDXGISwapChain4* s_fg_swap = nullptr;
ID3D12Resource* s_hudless = nullptr;        /* this frame's upscaled image before the HUD went on (output size) */
D3D12_RESOURCE_STATES s_hudless_st = D3D12_RESOURCE_STATE_COPY_DEST;
int s_hudless_ok = 0;                       /* s_hudless holds this frame's HUD-less image */
uint64_t s_fg_frame = 0;
float s_cam_pos[3] = {0, 0, 0};             /* the camera's position, summed from its per-frame moves */
const char* s_fg_provider = "?";

/* amd_fidelityfx_loader_dx12.dll next to the exe, else in ..\\..\\fsr-sdk\\Kits\\FidelityFX\\signedbin (FSR_DLL_DIR overrides). That
 * folder also goes on the DLL search path: the loader loads the effect DLLs by name. */
int ffx_load()
{
    static int done = 0, ok = 0;
    if (done) return ok;
    done = 1;
    wchar_t exe_dir[MAX_PATH], dir[MAX_PATH], path[MAX_PATH + 64];
    GetModuleFileNameW(nullptr, exe_dir, MAX_PATH);
    if (wchar_t* sl = wcsrchr(exe_dir, L'\\')) *sl = 0;
    const char* fd = getenv("FSR_DLL_DIR");
    if (fd && *fd) MultiByteToWideChar(CP_ACP, 0, fd, -1, dir, MAX_PATH);
    else _snwprintf(dir, MAX_PATH, L"%ls\\..\\..\\fsr-sdk\\Kits\\FidelityFX\\signedbin", exe_dir);
    HMODULE h = nullptr;
    _snwprintf(path, MAX_PATH + 64, L"%ls\\amd_fidelityfx_loader_dx12.dll", exe_dir);
    if (GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES) h = LoadLibraryW(path);
    if (!h) {
        SetDllDirectoryW(dir);
        _snwprintf(path, MAX_PATH + 64, L"%ls\\amd_fidelityfx_loader_dx12.dll", dir);
        h = LoadLibraryW(path);
    }
    if (h) {
        p_ffxCreate = (PfnFfxCreateContext)(void*)GetProcAddress(h, "ffxCreateContext");
        p_ffxDestroy = (PfnFfxDestroyContext)(void*)GetProcAddress(h, "ffxDestroyContext");
        p_ffxQuery = (PfnFfxQuery)(void*)GetProcAddress(h, "ffxQuery");
        p_ffxDispatch = (PfnFfxDispatch)(void*)GetProcAddress(h, "ffxDispatch");
        p_ffxConfigure = (PfnFfxConfigure)(void*)GetProcAddress(h, "ffxConfigure");
    }
    ok = h && p_ffxCreate && p_ffxDestroy && p_ffxQuery && p_ffxDispatch && p_ffxConfigure;
    if (!ok) fprintf(stderr, "[FSR] amd_fidelityfx_loader_dx12.dll not found or incomplete (next to the exe or in %ls)%c", dir, 10);
    return ok;
}
#endif
#if defined(PS3RECOMP_NGX) || defined(PS3RECOMP_FFX)
uint32_t s_feat_w = 0, s_feat_h = 0;
#endif
uint32_t s_render_w = 0, s_render_h = 0;   /* the size the game renders at */
uint32_t s_out_w = 0, s_out_h = 0;         /* the size DLSS writes (the backbuffer); larger when upscaling */
uint32_t s_jphases = 16;                   /* jitter sequence length: 8 x (output / render)^2, at least 16 */
inline bool upscaling() { return s_out_w != s_render_w || s_out_h != s_render_h; }

/* Everything the per-draw / per-frame entry points need, sunk into one cached
 * atomic word (plus the mip bias): when DLSS/FSR is off or has failed, each
 * hook is one load + bit test. */
void publish_hot()
{
    if (s_cfg_state.load(std::memory_order_relaxed) == 0) return;
    const int active = ((s_ngx_ok || s_ffx_ok) && !s_failed) ? 1 : 0;
    uint32_t bits = kHotLoaded;
    if (active) {
        bits |= kHotActive;
        if (upscaling()) bits |= kHotUpscaling;
        if (g.jitter && s_render_w && s_render_h) bits |= kHotJitter;
        if (g.mv) bits |= kHotCam;
    }
    if (g.mode || g.probe) bits |= kHotHooks;
    const float mb = (g.mode && !s_failed) ? g.mipbias : 0.0f;
    s_hot_bits.store(bits, std::memory_order_release);
    s_mip_bias_cached.store(((uint64_t)1u << 32) | (uint64_t)float_bits(mb),
                            std::memory_order_release);
}
DLSS_INLINE int active_fast()
{
    return (s_hot_bits.load(std::memory_order_acquire) & kHotActive) != 0u ? 1 : 0;
}
DLSS_INLINE int upscaling_fast()
{
    return (s_hot_bits.load(std::memory_order_acquire) & kHotUpscaling) != 0u ? 1 : 0;
}
DLSS_INLINE uint32_t hot_bits_ready()
{
    uint32_t bits = s_hot_bits.load(std::memory_order_acquire);
    if (DLSS_UNLIKELY((bits & kHotLoaded) == 0u)) {
        cfg_load();
        bits = s_hot_bits.load(std::memory_order_acquire);
    }
    return bits;
}
DLSS_INLINE int hooks_on_fast() { return (hot_bits_ready() & kHotHooks) != 0u ? 1 : 0; }
DLSS_INLINE float mip_bias_fast()
{
    uint64_t v = s_mip_bias_cached.load(std::memory_order_acquire);
    if (DLSS_UNLIKELY((uint32_t)(v >> 32) == 0u)) {
        cfg_load();
        v = s_mip_bias_cached.load(std::memory_order_acquire);
    }
    return bits_float((uint32_t)v);
}

DLSS_NOINLINE DLSS_COLD void fail(const char* what, long long code)
{
    fprintf(stderr, "%s %s failed (0x%llX) -- %s off for this run%c", TAG, what, (unsigned long long)code, g.backend ? "FSR" : "DLSS", 10);
    s_failed = 1;
    publish_hot();
}

/* ---------------------------------------------------------------- jitter (Halton 2,3; s_jphases phases, precomputed) */
float halton(int i, int b)
{
    float f = 1.0f, r = 0.0f;
    while (i > 0) { f /= (float)b; r += f * (float)(i % b); i /= b; }
    return r;
}
float s_halton_px[64][2];
float s_halton_ndc[64][2];
int s_halton_ready = 0;
uint32_t s_ndc_w = 0, s_ndc_h = 0;
float s_ndc_jx = 0.0f, s_ndc_jy = 0.0f;  /* current phase's NDC jitter, cached for per-draw use */
uint32_t s_rec_jidx = 0;                 /* presented frames handed off so far (record side) */
uint32_t s_rec_jphase = 0;               /* s_rec_jidx % s_jphases, updated once per presented frame */
void init_halton_px()
{
    if (s_halton_ready) return;
    for (int i = 0; i < 64; i++) {
        s_halton_px[i][0] = halton(i + 1, 2) - 0.5f;
        s_halton_px[i][1] = halton(i + 1, 3) - 0.5f;
    }
    s_halton_ready = 1;
}
void ensure_jitter_ndc()
{
    init_halton_px();
    if (s_ndc_w != s_render_w || s_ndc_h != s_render_h) {
        const float fw = (float)s_render_w, fh = (float)s_render_h;
        for (int i = 0; i < 64; i++) {
            s_halton_ndc[i][0] = 2.0f * s_halton_px[i][0] / fw;
            s_halton_ndc[i][1] = -2.0f * s_halton_px[i][1] / fh;
        }
        s_ndc_w = s_render_w;
        s_ndc_h = s_render_h;
    }
    s_ndc_jx = s_halton_ndc[s_rec_jphase][0];
    s_ndc_jy = s_halton_ndc[s_rec_jphase][1];
}
inline void jitter_px_idx(uint32_t idx, float* jx, float* jy)
{
    if (DLSS_UNLIKELY(!s_halton_ready)) init_halton_px();
    *jx = s_halton_px[idx][0];
    *jy = s_halton_px[idx][1];
}

/* ---------------------------------------------------------------- per-batch state (record -> exec) */
struct Batch {
    float jx = 0, jy = 0;                /* jitter in render pixels */
    uint32_t qualifying = 0;             /* jittered draws in the frame */
    uint32_t last_q = 0xFFFFFFFFu;       /* record index of the batch's last main-scene draw */
    uint32_t composite = 0xFFFFFFFFu;    /* record index of the full-screen draw that puts the finished scene on the
                                          * display buffer (after it: only the HUD) */
    uint32_t zeta = 0;                   /* main depth surface (guest offset) */
    int cam_valid = 0; float cam[16] = {0};   /* camera-relative world -> D3D clip, row-major */
    int delta_valid = 0; float delta[3] = {0}; /* camera movement since the previous presented frame */
};
Batch s_rec, s_exec;
float s_prev_cam[16]; int s_prev_cam_valid = 0;

struct ZetaVotes {
    struct Entry { uint32_t off, count; };
    Entry inline_e[16] = {};
    uint32_t inline_n = 0;
    std::vector<Entry> overflow;
    void add(uint32_t off) {
        /* the main depth surface is almost always the first entry */
        if (inline_n != 0u && inline_e[0].off == off) { inline_e[0].count++; return; }
        for (uint32_t i = 1; i < inline_n; i++)
            if (inline_e[i].off == off) { inline_e[i].count++; return; }
        if (inline_n < 16) { inline_e[inline_n++] = { off, 1u }; return; }
        add_overflow(off);
    }
    DLSS_NOINLINE DLSS_COLD void add_overflow(uint32_t off) {
        for (auto& e : overflow)
            if (e.off == off) { e.count++; return; }
        overflow.push_back({ off, 1u });
    }
    uint32_t best() const {
        uint32_t bn = 0, bz = 0;
        for (uint32_t i = 0; i < inline_n; i++)
            if (inline_e[i].count > bn) { bn = inline_e[i].count; bz = inline_e[i].off; }
        for (const auto& e : overflow)
            if (e.count > bn) { bn = e.count; bz = e.off; }
        return bz;
    }
    void clear() { inline_n = 0; if (!overflow.empty()) overflow.clear(); }
};
ZetaVotes s_zeta_votes;

/* ---------------------------------------------------------------- camera (record side)
 * inFamous renders camera-relative. Its scene vertex programs compute
 *     r   = c256 * v.x + c257 * v.y + c258 * v.z + c259      object -> camera-relative world (columns)
 *     pos = c263 * r.x + c264 * r.y + c265 * r.z + c266 * r.w   projection x camera rotation (columns)
 * so the camera matrix is the most common c263..c266 of the frame's scene draws, and the camera's movement between
 * two frames is how far every STATIC object's c259 (its position relative to the camera) shifted: t_prev - t_cur.
 * Objects are matched across frames by program, material, vertex count and orientation (c256..c258); the shift
 * most of them agree on wins, so moving cars and people do not disturb it. */
inline uint64_t mix64(uint64_t h)
{
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27; h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}
inline uint64_t rotl64(uint64_t x, unsigned r)
{
    return (x << r) | (x >> (64u - r));
}
inline uint64_t load_u64(const float* p)
{
    uint64_t v;
    memcpy(&v, p, sizeof v);
    return v;
}
/* Bitwise 64-byte equality (matches memcmp == 0, including -0.0 vs +0.0 and
 * NaN payloads) without a libc call on Clang. Guarded SIMD paths with a
 * portable 64-bit fallback for every other target. */
DLSS_INLINE int raw_eq64(const float* a, const float* b)
{
#if defined(__AVX2__)
    const __m256 x0 = _mm256_xor_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b));
    const __m256 x1 = _mm256_xor_ps(_mm256_loadu_ps(a + 8), _mm256_loadu_ps(b + 8));
    const __m256i z = _mm256_castps_si256(_mm256_or_ps(x0, x1));
    return _mm256_testz_si256(z, z) != 0;
#elif defined(__SSE4_1__)
    const __m128 x0 = _mm_xor_ps(_mm_loadu_ps(a + 0), _mm_loadu_ps(b + 0));
    const __m128 x1 = _mm_xor_ps(_mm_loadu_ps(a + 4), _mm_loadu_ps(b + 4));
    const __m128 x2 = _mm_xor_ps(_mm_loadu_ps(a + 8), _mm_loadu_ps(b + 8));
    const __m128 x3 = _mm_xor_ps(_mm_loadu_ps(a + 12), _mm_loadu_ps(b + 12));
    const __m128i z = _mm_castps_si128(_mm_or_ps(_mm_or_ps(x0, x1), _mm_or_ps(x2, x3)));
    return _mm_testz_si128(z, z) != 0;
#elif defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__)
    const __m128 x0 = _mm_xor_ps(_mm_loadu_ps(a + 0), _mm_loadu_ps(b + 0));
    const __m128 x1 = _mm_xor_ps(_mm_loadu_ps(a + 4), _mm_loadu_ps(b + 4));
    const __m128 x2 = _mm_xor_ps(_mm_loadu_ps(a + 8), _mm_loadu_ps(b + 8));
    const __m128 x3 = _mm_xor_ps(_mm_loadu_ps(a + 12), _mm_loadu_ps(b + 12));
    const __m128i z = _mm_castps_si128(_mm_or_ps(_mm_or_ps(x0, x1), _mm_or_ps(x2, x3)));
    return _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(z, _mm_setzero_si128()))) == 15;
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    const uint32x4_t x0 = veorq_u32(vreinterpretq_u32_f32(vld1q_f32(a + 0)),
                                    vreinterpretq_u32_f32(vld1q_f32(b + 0)));
    const uint32x4_t x1 = veorq_u32(vreinterpretq_u32_f32(vld1q_f32(a + 4)),
                                    vreinterpretq_u32_f32(vld1q_f32(b + 4)));
    const uint32x4_t x2 = veorq_u32(vreinterpretq_u32_f32(vld1q_f32(a + 8)),
                                    vreinterpretq_u32_f32(vld1q_f32(b + 8)));
    const uint32x4_t x3 = veorq_u32(vreinterpretq_u32_f32(vld1q_f32(a + 12)),
                                    vreinterpretq_u32_f32(vld1q_f32(b + 12)));
    const uint32x4_t z = vorrq_u32(vorrq_u32(x0, x1), vorrq_u32(x2, x3));
    return vmaxvq_u32(z) == 0;
#else
    return ((load_u64(a + 0) ^ load_u64(b + 0)) | (load_u64(a + 2) ^ load_u64(b + 2)) |
            (load_u64(a + 4) ^ load_u64(b + 4)) | (load_u64(a + 6) ^ load_u64(b + 6)) |
            (load_u64(a + 8) ^ load_u64(b + 8)) | (load_u64(a + 10) ^ load_u64(b + 10)) |
            (load_u64(a + 12) ^ load_u64(b + 12)) | (load_u64(a + 14) ^ load_u64(b + 14))) == 0;
#endif
}
/* Eight words in four independent lanes: one multiply round per lane, then
 * mix64 gives the final avalanche for the low-bit table index. */
DLSS_INLINE uint64_t hash_fnv8(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3,
                               uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7)
{
    const uint64_t seed = 1469598103934665603ULL, prime = 1099511628211ULL;
    const uint64_t h0 = ((seed ^ a0) * prime) ^ rotl64(a1, 13);
    const uint64_t h1 = ((seed ^ a2) * prime) ^ rotl64(a3, 29);
    const uint64_t h2 = ((seed ^ a4) * prime) ^ rotl64(a5, 43);
    const uint64_t h3 = ((seed ^ a6) * prime) ^ rotl64(a7, 59);
    return mix64((h0 + rotl64(h1, 23)) ^ (rotl64(h2, 41) + rotl64(h3, 59)));
}
inline uint64_t hash_cam64(const float* c263)
{
    return hash_fnv8(load_u64(c263 + 0),  load_u64(c263 + 2),
                     load_u64(c263 + 4),  load_u64(c263 + 6),
                     load_u64(c263 + 8),  load_u64(c263 + 10),
                     load_u64(c263 + 12), load_u64(c263 + 14));
}
inline uint64_t hash_obj60(const float* c256, uint32_t vs_hash, uint32_t fp_addr, uint32_t vcount)
{
    return hash_fnv8(load_u64(c256 + 0), load_u64(c256 + 2),
                     load_u64(c256 + 4), load_u64(c256 + 6),
                     load_u64(c256 + 8), load_u64(c256 + 10),
                     (uint64_t)vs_hash | ((uint64_t)fp_addr << 32),
                     (uint64_t)vcount);
}

struct CamSlot {
    uint64_t h = 0;
    uint32_t gen = 0, n = 0;
    float raw[16] = {};
    float zs = 0, zo = 0;
};
struct CamTable {
    std::vector<CamSlot> slots;
    CamSlot* last = nullptr;
    size_t count = 0;
    uint32_t gen = 1;
    DLSS_NOINLINE DLSS_COLD void grow() {
        const size_t ncap = slots.empty() ? 64u : slots.size() * 2u;
        std::vector<CamSlot> ns(ncap);
        const size_t mask = ncap - 1u;
        for (const auto& s : slots) {
            if (s.gen != gen) continue;
            size_t i = (size_t)s.h & mask;
            while (ns[i].gen == gen) i = (i + 1u) & mask;
            ns[i] = s;
        }
        slots.swap(ns);
        last = nullptr;
    }
    DLSS_INLINE bool touch(const float* c263) {
        CamSlot* const s = last;
        if (DLSS_LIKELY(s != nullptr) && raw_eq64(s->raw, c263)) {
            s->n++;
            return true;
        }
        return false;
    }
    DLSS_NOINLINE DLSS_COLD void add_slow(const float* c263, float zs, float zo) {
        if ((count + 1u) * 2u > slots.size()) grow();
        const uint64_t h = hash_cam64(c263);
        const size_t mask = slots.size() - 1u;
        size_t i = (size_t)h & mask;
        for (;;) {
            CamSlot& s = slots[i];
            if (s.gen != gen) {
                s.h = h; s.gen = gen; s.n = 1;
                memcpy(s.raw, c263, 64);
                s.zs = zs; s.zo = zo;
                count++;
                last = &s;
                return;
            }
            if (s.h == h && raw_eq64(s.raw, c263)) {
                s.n++;
                last = &s;
                return;
            }
            i = (i + 1u) & mask;
        }
    }
    void clear() {
        count = 0; last = nullptr;
        if (++gen == 0) { gen = 1; for (auto& s : slots) s.gen = 0; }
    }
};
CamTable s_cam_votes;

struct ObjSlot {
    uint64_t key = 0;
    float t[3] = {};
    uint32_t n = 0, gen = 0;
};
struct ObjTable {
    std::vector<ObjSlot> slots;
    size_t count = 0, mask = 0, limit = 0;   /* cached capacity mask / grow threshold */
    uint32_t gen = 1;
    DLSS_NOINLINE DLSS_COLD void grow() {
        const size_t ncap = slots.empty() ? 512u : slots.size() * 2u;
        std::vector<ObjSlot> ns(ncap);
        const size_t nmask = ncap - 1u;
        for (const auto& s : slots) {
            if (s.gen != gen) continue;
            size_t i = (size_t)s.key & nmask;
            while (ns[i].gen == gen) i = (i + 1u) & nmask;
            ns[i] = s;
        }
        slots.swap(ns);
        mask = nmask;
        limit = ncap / 2u;
    }
    void add(uint64_t key, float x, float y, float z) {
        if (count >= limit) grow();
        size_t i = (size_t)key & mask;
        for (;;) {
            ObjSlot& s = slots[i];
            if (s.gen != gen) {
                s.key = key; s.t[0] = x; s.t[1] = y; s.t[2] = z; s.n = 1; s.gen = gen;
                count++;
                return;
            }
            if (s.key == key) { s.n++; return; }
            i = (i + 1u) & mask;
        }
    }
    void swap(ObjTable& o) {
        slots.swap(o.slots); std::swap(count, o.count);
        std::swap(mask, o.mask); std::swap(limit, o.limit); std::swap(gen, o.gen);
    }
    void clear() {
        count = 0;
        if (++gen == 0) { gen = 1; for (auto& s : slots) s.gen = 0; }
    }
};
DLSS_INLINE const ObjSlot* find_obj_slot(const ObjSlot* slots, size_t mask, uint32_t gen, uint64_t key)
{
    size_t i = (size_t)key & mask;
    for (;;) {
        const ObjSlot& s = slots[i];
        if (s.gen != gen) return nullptr;
        if (s.key == key) return &s;
        i = (i + 1u) & mask;
    }
}
ObjTable s_obj_cur, s_obj_prev;
std::vector<float> s_obj_dx, s_obj_dy, s_obj_dz;
int s_obj_prev_valid = 0;

void cam_note(const rsx_dlss_draw_info* di)
{
    if (!di->cuse || !di->consts) return;
    const uint32_t cu8 = di->cuse[8];
    const float* c = di->consts;
    if ((cu8 & 0x00000780u) == 0x00000780u) {              /* c263..c266 */
        const float* const m = c + 263 * 4;
        if (DLSS_UNLIKELY(!s_cam_votes.touch(m)))
            s_cam_votes.add_slow(m, di->posscale[2], di->posoffset[2]);
    }
    if ((cu8 & 0x0000000Fu) == 0x0000000Fu && float_bits(c[259 * 4 + 3]) == 0x3F800000u) {  /* c256..c259 */
        const uint64_t h = hash_obj60(c + 256 * 4, di->vs_hash, di->fp_addr, di->vcount);
        s_obj_cur.add(h, c[259 * 4 + 0], c[259 * 4 + 1], c[259 * 4 + 2]);
    }
}

/* Row-major 4x4 transpose (columns -> rows) for the camera matrix. */
DLSS_INLINE void transpose4x4(float* dst, const float* src)
{
#if defined(__AVX2__) || defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__)
    const __m128 r0 = _mm_loadu_ps(src + 0);
    const __m128 r1 = _mm_loadu_ps(src + 4);
    const __m128 r2 = _mm_loadu_ps(src + 8);
    const __m128 r3 = _mm_loadu_ps(src + 12);
    const __m128 t0 = _mm_unpacklo_ps(r0, r1);
    const __m128 t1 = _mm_unpackhi_ps(r0, r1);
    const __m128 t2 = _mm_unpacklo_ps(r2, r3);
    const __m128 t3 = _mm_unpackhi_ps(r2, r3);
    _mm_storeu_ps(dst + 0, _mm_movelh_ps(t0, t2));
    _mm_storeu_ps(dst + 4, _mm_movehl_ps(t2, t0));
    _mm_storeu_ps(dst + 8, _mm_movelh_ps(t1, t3));
    _mm_storeu_ps(dst + 12, _mm_movehl_ps(t3, t1));
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    const float32x4_t r0 = vld1q_f32(src + 0);
    const float32x4_t r1 = vld1q_f32(src + 4);
    const float32x4_t r2 = vld1q_f32(src + 8);
    const float32x4_t r3 = vld1q_f32(src + 12);
    const float32x4x2_t t0 = vtrnq_f32(r0, r1);
    const float32x4x2_t t1 = vtrnq_f32(r2, r3);
    vst1q_f32(dst + 0, vcombine_f32(vget_low_f32(t0.val[0]), vget_low_f32(t1.val[0])));
    vst1q_f32(dst + 4, vcombine_f32(vget_low_f32(t0.val[1]), vget_low_f32(t1.val[1])));
    vst1q_f32(dst + 8, vcombine_f32(vget_high_f32(t0.val[0]), vget_high_f32(t1.val[0])));
    vst1q_f32(dst + 12, vcombine_f32(vget_high_f32(t0.val[1]), vget_high_f32(t1.val[1])));
#else
    for (int r = 0; r < 4; r++)
        for (int k = 0; k < 4; k++) dst[r * 4 + k] = src[k * 4 + r];
#endif
}

DLSS_NOINLINE DLSS_COLD void log_cam_finish(int cam_valid, int delta_valid, const float* delta,
                                            size_t bn, size_t nd)
{
    fprintf(stderr, "[DLSS] camera: %s, moved %s (%.2f %.2f %.2f cm; %zu of %zu matched objects agree)%c",
            cam_valid ? "found" : "NOT found", delta_valid ? "ok" : "UNKNOWN",
            delta[0], delta[1], delta[2], bn, nd, 10);
}

/* The frame's camera and its movement since the previous presented frame. */
DLSS_NOINLINE void cam_finish(Batch& b)
{
    b.cam_valid = 0; b.delta_valid = 0;
    const CamSlot* best = nullptr; uint32_t total = 0;
    const uint32_t cgen = s_cam_votes.gen;
    for (const auto& s : s_cam_votes.slots) {
        if (s.gen != cgen) continue;
        total += s.n;
        if (!best || s.n > best->n) best = &s;
    }
    if (best && best->n >= 20 && best->n * 4 >= total) {
        /* columns c263..c266 -> row-major rows; z lane through the draw's viewport epilogue */
        transpose4x4(b.cam, best->raw);
        for (int k = 0; k < 4; k++) b.cam[8 + k] = best->zs * b.cam[8 + k] + best->zo * b.cam[12 + k];   /* GL z -> D3D z */
        b.cam_valid = 1;
    }
    if (s_obj_prev_valid && s_obj_cur.count >= 8u && s_obj_prev.count >= 8u) {   /* nd < 8 cannot vote */
        const size_t cap = s_obj_cur.count;
        s_obj_dx.resize(cap); s_obj_dy.resize(cap); s_obj_dz.resize(cap);
        float* const dx = s_obj_dx.data();
        float* const dy = s_obj_dy.data();
        float* const dz = s_obj_dz.data();
        size_t nd = 0;
        const uint32_t ogen = s_obj_cur.gen;
        const ObjSlot* const pslots = s_obj_prev.slots.data();
        const size_t pmask = s_obj_prev.mask;
        const uint32_t pgen = s_obj_prev.gen;
        for (const auto& kv : s_obj_cur.slots) {
            if (kv.gen != ogen || kv.n != 1) continue;         /* instanced copies are ambiguous */
            const ObjSlot* it = find_obj_slot(pslots, pmask, pgen, kv.key);
            if (!it || it->n != 1) continue;
            dx[nd] = it->t[0] - kv.t[0];
            dy[nd] = it->t[1] - kv.t[1];
            dz[nd] = it->t[2] - kv.t[2];
            nd++;
        }
        s_obj_dx.resize(nd); s_obj_dy.resize(nd); s_obj_dz.resize(nd);
        if (nd >= 8) {   /* the shift most matched objects agree on (within 0.5 cm) */
            const float* __restrict px = s_obj_dx.data();
            const float* __restrict py = s_obj_dy.data();
            const float* __restrict pz = s_obj_dz.data();
            const size_t step = nd > 400 ? nd / 400 : 1;
            size_t bi = 0, bn = 0;
            for (size_t i = 0; i < nd; i += step) {
                const float rx = px[i], ry = py[i], rz = pz[i];
                size_t n = 0, j = 0;
#if defined(__AVX2__)
                const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
                const __m256 half = _mm256_set1_ps(0.5f);
                const __m256 vrx = _mm256_set1_ps(rx), vry = _mm256_set1_ps(ry), vrz = _mm256_set1_ps(rz);
                __m256i vcnt = _mm256_setzero_si256();
                for (; j + 8 <= nd; j += 8) {
                    const __m256 mx = _mm256_cmp_ps(_mm256_and_ps(_mm256_sub_ps(_mm256_loadu_ps(px + j), vrx), absm), half, _CMP_LT_OQ);
                    const __m256 my = _mm256_cmp_ps(_mm256_and_ps(_mm256_sub_ps(_mm256_loadu_ps(py + j), vry), absm), half, _CMP_LT_OQ);
                    const __m256 mz = _mm256_cmp_ps(_mm256_and_ps(_mm256_sub_ps(_mm256_loadu_ps(pz + j), vrz), absm), half, _CMP_LT_OQ);
                    vcnt = _mm256_sub_epi32(vcnt, _mm256_castps_si256(_mm256_and_ps(_mm256_and_ps(mx, my), mz)));
                }
                if (j != 0) {
                    __m128i c = _mm_add_epi32(_mm256_castsi256_si128(vcnt), _mm256_extracti128_si256(vcnt, 1));
                    c = _mm_add_epi32(c, _mm_srli_si128(c, 8));
                    c = _mm_add_epi32(c, _mm_srli_si128(c, 4));
                    n = (size_t)_mm_cvtsi128_si32(c);
                }
#elif defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__)
                const __m128 absm = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
                const __m128 half = _mm_set1_ps(0.5f);
                const __m128 vrx = _mm_set1_ps(rx), vry = _mm_set1_ps(ry), vrz = _mm_set1_ps(rz);
                __m128i vcnt = _mm_setzero_si128();
                for (; j + 4 <= nd; j += 4) {
                    const __m128 mx = _mm_cmplt_ps(_mm_and_ps(_mm_sub_ps(_mm_loadu_ps(px + j), vrx), absm), half);
                    const __m128 my = _mm_cmplt_ps(_mm_and_ps(_mm_sub_ps(_mm_loadu_ps(py + j), vry), absm), half);
                    const __m128 mz = _mm_cmplt_ps(_mm_and_ps(_mm_sub_ps(_mm_loadu_ps(pz + j), vrz), absm), half);
                    vcnt = _mm_sub_epi32(vcnt, _mm_castps_si128(_mm_and_ps(_mm_and_ps(mx, my), mz)));
                }
                if (j != 0) {
                    vcnt = _mm_add_epi32(vcnt, _mm_srli_si128(vcnt, 8));
                    vcnt = _mm_add_epi32(vcnt, _mm_srli_si128(vcnt, 4));
                    n = (size_t)_mm_cvtsi128_si32(vcnt);
                }
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
                const float32x4_t half = vdupq_n_f32(0.5f);
                const float32x4_t vrx = vdupq_n_f32(rx), vry = vdupq_n_f32(ry), vrz = vdupq_n_f32(rz);
                uint32x4_t vcnt = vdupq_n_u32(0);
                const uint32x4_t ones = vdupq_n_u32(1);
                for (; j + 4 <= nd; j += 4) {
                    const uint32x4_t mx = vcltq_f32(vabsq_f32(vsubq_f32(vld1q_f32(px + j), vrx)), half);
                    const uint32x4_t my = vcltq_f32(vabsq_f32(vsubq_f32(vld1q_f32(py + j), vry)), half);
                    const uint32x4_t mz = vcltq_f32(vabsq_f32(vsubq_f32(vld1q_f32(pz + j), vrz)), half);
                    vcnt = vaddq_u32(vcnt, vandq_u32(vandq_u32(vandq_u32(mx, my), mz), ones));
                }
                n = (size_t)vaddvq_u32(vcnt);
#endif
                for (; j < nd; j++)
                    if (fabsf(px[j] - rx) < 0.5f && fabsf(py[j] - ry) < 0.5f && fabsf(pz[j] - rz) < 0.5f) n++;
                if (n > bn) { bn = n; bi = i; }
                if (bn == nd) break;   /* all objects agree: no later candidate can beat it */
            }
            if (bn >= 6 && bn * 3 >= nd) {
                double s[3] = {0, 0, 0}; size_t n = 0;
                const float rx = px[bi], ry = py[bi], rz = pz[bi];
                for (size_t j = 0; j < nd; j++)
                    if (fabsf(px[j] - rx) < 0.5f && fabsf(py[j] - ry) < 0.5f && fabsf(pz[j] - rz) < 0.5f) {
                        s[0] += px[j]; s[1] += py[j]; s[2] += pz[j]; n++; }
                for (int k = 0; k < 3; k++) b.delta[k] = (float)(s[k] / (double)n);
                b.delta_valid = 1;
            }
            static int nlog = 0, nlog_next = 600;
            const int do_log = nlog < 12 || nlog == nlog_next;
            if (nlog == nlog_next) nlog_next += 600;
            nlog++;
            if (do_log) log_cam_finish(b.cam_valid, b.delta_valid, b.delta, bn, nd);
        }
    }
    s_obj_prev.swap(s_obj_cur); s_obj_cur.clear();
    s_obj_prev_valid = 1;
    s_cam_votes.clear();
}

/* ---------------------------------------------------------------- probe (one gameplay frame's constants) */
struct ProbeConst { int idx; float v[4]; };
struct ProbeDraw { rsx_dlss_draw_info di; int q; std::vector<ProbeConst> c; };
std::vector<ProbeDraw> s_pd;
std::map<int, std::string> s_pvs;
uint32_t s_pframe = 0xFFFFFFFFu; uint32_t s_pq = 0; int s_pstate = 0, s_pskip = 0;

DLSS_NOINLINE DLSS_COLD void probe_write()
{
    FILE* f = fopen("dlss_probe.txt", "w");
    if (!f) return;
    fprintf(f, "# DLSS probe: frame %u, %zu draws (q = qualifies for jitter)\n", s_pframe, s_pd.size());
    for (size_t i = 0; i < s_pd.size(); i++) {
        const ProbeDraw& p = s_pd[i]; const rsx_dlss_draw_info& d = p.di;
        fprintf(f, "d %zu vs=%d h=%08X q=%d rt=%X %ux%u z=%X %ux%u vp=%u,%u,%u,%u dt=%d dm=%d ct=%X mrt=%u bl=%d fp=%X vc=%u ps=%g,%g,%g po=%g,%g,%g\n",
                i, d.vs_idx, d.vs_hash, p.q, d.rt_off, d.rt_w, d.rt_h, d.zeta_off, d.zw, d.zh, d.vp_x, d.vp_y, d.vp_w, d.vp_h,
                d.depth_test, d.depth_mask, d.color_target, d.mrt, d.blend, d.fp_addr, d.vcount,
                d.posscale[0], d.posscale[1], d.posscale[2], d.posoffset[0], d.posoffset[1], d.posoffset[2]);
        for (const auto& c : p.c)
            fprintf(f, " c%d=%.9g,%.9g,%.9g,%.9g\n", c.idx, c.v[0], c.v[1], c.v[2], c.v[3]);
    }
    fclose(f);
    for (const auto& v : s_pvs) {
        char name[64]; snprintf(name, sizeof name, "dlss_probe_vs_%d.hlsl", v.first);
        FILE* h = fopen(name, "w");
        if (h) { fwrite(v.second.data(), 1, v.second.size(), h); fclose(h); }
    }
    fprintf(stderr, "[DLSS] probe: wrote dlss_probe.txt (%zu draws) and %zu vertex programs%c", s_pd.size(), s_pvs.size(), 10);
}

DLSS_NOINLINE DLSS_COLD void probe_draw(const rsx_dlss_draw_info* di, int q)
{
    if (di->frame != s_pframe) {
        if (s_pstate == 1 && !s_pd.empty()) { probe_write(); s_pstate = 2; s_pd.clear(); }
        else if (s_pstate == 0 && s_pq >= 300) { if (--s_pskip <= 0) s_pstate = 1; }
        s_pframe = di->frame; s_pq = 0;
    }
    s_pq += (uint32_t)q;
    if (s_pstate != 1 || s_pd.size() >= 60000) return;
    ProbeDraw p; p.di = *di; p.q = q;
    p.di.vs_src = nullptr; p.di.cuse = nullptr; p.di.consts = nullptr;
    if (di->cuse && di->consts) {
        for (int w = 0; w < 16; w++) {
            uint32_t bits = di->cuse[w];
            while (bits) {
#if defined(__GNUC__) || defined(__clang__)
                const int b = __builtin_ctz(bits);
                bits &= bits - 1u;
#else
                int b = 0; while (!(bits & (1u << b))) b++;
                bits &= ~(1u << b);
#endif
                const int i = (w << 5) + b;
                const float* fv = di->consts + i * 4;
                p.c.push_back({ i, { fv[0], fv[1], fv[2], fv[3] } });
            }
        }
    }
    s_pd.push_back(std::move(p));
    if (di->vs_src && di->vs_idx >= 0 && !s_pvs.count(di->vs_idx)) s_pvs[di->vs_idx] = di->vs_src;
}

/* ---------------------------------------------------------------- GPU resources */
/* s_in = DLSS's colour input: the scene right after the composite (no HUD), or failing that the finished frame.
 * s_hud = the finished frame (with the HUD), used to put the HUD back over DLSS's output unchanged. */
ID3D12Resource *s_in = nullptr, *s_out = nullptr, *s_mv = nullptr, *s_dz = nullptr, *s_hud = nullptr;
D3D12_RESOURCE_STATES s_in_st, s_out_st, s_mv_st, s_dz_st, s_hud_st;
ID3D12Resource* s_pdz = nullptr;           /* last frame's s_dz: checks the camera's motion vectors */
ID3D12Resource* s_prev = nullptr;          /* DLSS_DEBUG=warp/nowarp only: last frame's s_in */
D3D12_RESOURCE_STATES s_prev_st, s_pdz_st;
float s_prev_jx = 0.0f, s_prev_jy = 0.0f;
ID3D12Resource* s_zcopy = nullptr;       /* the scene depth, copied right after the last scene draw */
ID3D12Resource* s_srv_for = nullptr;     /* depth SRV currently written to descriptor slot 0 */
D3D12_RESOURCE_STATES s_zcopy_st;
uint32_t s_zc_w = 0, s_zc_h = 0;
int s_zsnap = 0;                          /* scene depth taken since the last DLAA frame */
int s_csnap = 0;                          /* pre-HUD scene colour taken (into s_in) since the last DLAA frame */
uint32_t s_res_w = 0, s_res_h = 0;
ID3D12DescriptorHeap* s_heap = nullptr;   /* 0 depth SRV, 1-3 UAV mv/dz/out, 4-7 SRV scene/hud/prev/prev depth */
UINT s_heap_inc = 0;
ID3D12RootSignature* s_rs = nullptr;
ID3D12PipelineState *s_pso_mv = nullptr, *s_pso_dbg = nullptr, *s_pso_merge = nullptr, *s_pso_blit = nullptr;

void release(ID3D12Resource*& r) { if (r) { r->Release(); r = nullptr; } }

ID3D12Resource* make_tex(DXGI_FORMAT fmt, uint32_t w, uint32_t h, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st)
{
    D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; rd.Width = w; rd.Height = h;
    rd.DepthOrArraySize = 1; rd.MipLevels = 1; rd.Format = fmt; rd.SampleDesc.Count = 1; rd.Flags = fl;
    ID3D12Resource* r = nullptr;
    if (FAILED(s_dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)))) return nullptr;
    return r;
}

/* Shared by all passes. Constants: ic = inverse of this frame's camera, pv = last frame's camera x the camera move;
 * dims = render size, this frame's jitter (px); opt.x = 0 no vectors, 1 camera only, 2 camera + fallback;
 * opt.zw = last frame's jitter; outd.xy = output size (= dims.xy unless upscaling). pz = last frame's depth. */
#define DLSS_HLSL_COMMON \
    "cbuffer K : register(b0) { float4 ic0, ic1, ic2, ic3; float4 pv0, pv1, pv2, pv3; float4 dims; float4 opt; float4 outd; };\n" \
    "Texture2D<float> pz : register(t4);\n" \
    /* relative distance error of a predicted last-frame depth zq against last frame's depth at pixel position pos, \
       best of the 2x2 texels around it (1 - z is proportional to 1 / distance here): .x its size (-1 = off-screen  \
       last frame), .y signed: > 0 = last frame had something nearer there (this point was hidden behind it) */ \
    "float2 zerr(float2 pos, float zq) {\n" \
    "  if (pos.x < 0 || pos.y < 0 || pos.x >= dims.x || pos.y >= dims.y) return float2(-1, 0);\n" \
    "  int2 i = (int2)floor(pos - 0.5);\n" \
    "  const int2 imax = int2(dims.xy) - 1;\n" \
    "  const int2 i0 = clamp(i, int2(0, 0), imax);\n" \
    "  const int2 i1 = clamp(i + int2(1, 1), int2(0, 0), imax);\n" \
    "  float2 b = float2(1e9, 0);\n" \
    "  float zp0 = pz.Load(int3(i0.x, i0.y, 0));\n" \
    "  float s0 = (zq - zp0) / max(1.0 - zp0, 1e-7);\n" \
    "  float a0 = abs(s0);\n" \
    "  if (a0 < b.x) b = float2(a0, s0);\n" \
    "  float zp1 = pz.Load(int3(i1.x, i0.y, 0));\n" \
    "  float s1 = (zq - zp1) / max(1.0 - zp1, 1e-7);\n" \
    "  float a1 = abs(s1);\n" \
    "  if (a1 < b.x) b = float2(a1, s1);\n" \
    "  float zp2 = pz.Load(int3(i0.x, i1.y, 0));\n" \
    "  float s2 = (zq - zp2) / max(1.0 - zp2, 1e-7);\n" \
    "  float a2 = abs(s2);\n" \
    "  if (a2 < b.x) b = float2(a2, s2);\n" \
    "  float zp3 = pz.Load(int3(i1.x, i1.y, 0));\n" \
    "  float s3 = (zq - zp3) / max(1.0 - zp3, 1e-7);\n" \
    "  float a3 = abs(s3);\n" \
    "  if (a3 < b.x) b = float2(a3, s3);\n" \
    "  return b;\n" \
    "}\n" \
    /* camera reprojection of the pixel id (depth z): .xy motion (px, last frame - this frame, unjittered), .z the  \
       depth it had last frame, .w 0 if it was behind the camera. The sample at a pixel centre was rasterized with  \
       the jitter added, so its unjittered position is centre - jitter. */ \
    "float4 reproj_pc(float2 pc, float z) {\n" \
    "  float4 p = float4(pc.x / dims.x * 2.0 - 1.0, 1.0 - pc.y / dims.y * 2.0, z, 1.0);\n" \
    "  float4 w = float4(dot(ic0, p), dot(ic1, p), dot(ic2, p), dot(ic3, p));\n" \
    "  float4 q = float4(dot(pv0, w), dot(pv1, w), dot(pv2, w), dot(pv3, w));\n" \
    "  if (q.w <= 1e-6) return float4(0, 0, z, 0);\n" \
    "  float2 n = q.xy / q.w;\n" \
    "  return float4(float2((n.x * 0.5 + 0.5) * dims.x, (0.5 - n.y * 0.5) * dims.y) - pc, q.z / q.w, 1);\n" \
    "}\n" \
    "float4 reproj(uint2 id, float z) {\n" \
    "  return reproj_pc((float2(id) + 0.5) - dims.zw, z);\n" \
    "}\n" \
    /* the vector to use: the camera's, unless this point would have been in front of what last frame shows there  \
       (so it moved) while 'moved with the camera' (zero motion, same depth) fits -- the player character the camera \
       follows. Where last frame had something nearer in front, the point is newly visible and the camera's vector \
       is right. .z: 0 camera (fits), 1 zero motion, 2 camera (nothing fits: animated/moving), 3 camera (newly visible) */ \
    "float3 pick(uint2 id, float z) {\n" \
    "  float2 pc = (float2(id) + 0.5) - dims.zw;\n" \
    "  float4 r = reproj_pc(pc, z);\n" \
    "  if (r.w == 0) return float3(0, 0, 2);\n" \
    "  if (z >= 1.0 || opt.x < 1.5) return float3(r.xy, 0);\n" \
    "  float2 ec = zerr(pc + r.xy + opt.zw, r.z);\n" \
    "  if (ec.x < 0.02) return float3(r.xy, 0);\n" \
    "  if (ec.y > 0.0) return float3(r.xy, 3);\n" \
    "  float2 e0 = zerr(pc + opt.zw, z);\n" \
    "  if (e0.x >= 0.0 && e0.x < 0.005 && e0.x * 4.0 < ec.x) return float3(0, 0, 1);\n" \
    "  return float3(r.xy, 2);\n" \
    "}\n"

const char* kCS =
    DLSS_HLSL_COMMON
    "Texture2D<float> zt : register(t0);\n"
    "RWTexture2D<float2> mv : register(u0);\n"
    "RWTexture2D<float> dz : register(u1);\n"
    "[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) {\n"
    "  if (id.x >= (uint)dims.x || id.y >= (uint)dims.y) return;\n"
    "  float z = zt.Load(int3(id.xy, 0));\n"
    "  dz[id.xy] = z;\n"
    "  if (opt.x > 0.5) mv[id.xy] = pick(id.xy, z).xy;\n"
    "  else mv[id.xy] = float2(0, 0);\n"
    "}\n";

/* DLSS_DEBUG=mv: motion vectors as colour (red = x, green = y, 8 px = full); DLSS_DEBUG=depth: the depth DLSS
 * gets (bright = near); DLSS_DEBUG=warp: |this frame - last frame fetched along the motion vectors| x4 (black where
 * the vectors are right), nowarp: the same without the vectors, for comparison; zcheck: which vector each pixel got
 * (green = the camera's, consistent with last frame's depth; cyan = zero motion, an object moving with the camera;
 * red = nothing fits, e.g. an animated character; orange = newly visible; blue = sky). Written over DLSS's output,
 * which is the output size: each output pixel shows the render pixel under it. */
const char* kCSDbg =
    DLSS_HLSL_COMMON
    "RWTexture2D<float2> mv : register(u0);\n"
    "RWTexture2D<float> dz : register(u1);\n"
    "RWTexture2D<unorm float4> o : register(u2);\n"
    "Texture2D<float4> sc : register(t1);\n"
    "Texture2D<float4> pr : register(t3);\n"
    "float4 ld(int2 i) { return pr.Load(int3(clamp(i, int2(0, 0), int2(dims.xy) - 1), 0)); }\n"
    "[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) {\n"
    "  if (id.x >= (uint)outd.x || id.y >= (uint)outd.y) return;\n"
    "  const uint2 r = min(uint2(float2(id.xy) * dims.xy / outd.xy), uint2(dims.xy) - 1);\n"
    "  if (opt.y > 4.5) {\n"
    "    float z = dz[r];\n"
    "    if (z >= 1.0) { o[id.xy] = float4(0, 0, 0.4, 1); return; }\n"
    "    const float3 cols[4] = { float3(0, 1, 0), float3(0, 0.8, 1), float3(1, 0, 0), float3(1, 0.6, 0) };\n"
    "    float3 c = opt.x > 0.5 ? cols[(int)pick(r, z).z] : float3(1, 0, 1);\n"
    "    float lum = dot(sc.Load(int3(r, 0)).rgb, float3(0.3, 0.5, 0.2));\n"
    "    o[id.xy] = float4(c * (0.35 + 0.65 * lum), 1);\n"
    "    return;\n"
    "  }\n"
    "  if (opt.y > 2.5) {\n"
    /* this pixel's sample, unjittered, moved by its vector, re-jittered with last frame's jitter (opt.zw) */
    "    float2 m = opt.y > 3.5 ? float2(0, 0) : mv[r];\n"
    "    float2 q = float2(r) + m - dims.zw + opt.zw;\n"
    "    float2 qf = floor(q); int2 i = (int2)qf; float2 f = q - qf;\n"
    "    float4 p = lerp(lerp(ld(i), ld(i + int2(1, 0)), f.x), lerp(ld(i + int2(0, 1)), ld(i + int2(1, 1)), f.x), f.y);\n"
    "    o[id.xy] = float4(saturate(abs(sc.Load(int3(r, 0)).rgb - p.rgb) * 4.0), 1);\n"
    "    return;\n"
    "  }\n"
    "  if (opt.y > 1.5) { float z = dz[r]; float v = saturate((1.0 - z) * 200.0); o[id.xy] = float4(v, v, z >= 1.0 ? 1 : v, 1); return; }\n"
    "  float2 m = mv[r];\n"
    "  o[id.xy] = float4(saturate(0.5 + m.x / 16.0), saturate(0.5 + m.y / 16.0), saturate(length(m) / 32.0), 1);\n"
    "}\n";

/* Puts the HUD back: wherever the finished frame differs from the pre-HUD scene, the HUD (or a dialog) drew there,
 * so that pixel is taken from the finished frame instead of DLSS's output. Both are render size and DLSS's output is
 * the output size: each output pixel blends the 2x2 render pixels under it, so when upscaling the HUD is enlarged
 * smoothly and its edges fade into the DLSS image. At the same size this is exactly a per-pixel replace. */
const char* kCSMerge =
    DLSS_HLSL_COMMON
    "Texture2D<float4> sc : register(t1);\n"
    "Texture2D<float4> hu : register(t2);\n"
    "RWTexture2D<unorm float4> o : register(u2);\n"
    "[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) {\n"
    "  if (id.x >= (uint)outd.x || id.y >= (uint)outd.y) return;\n"
    "  float2 p = (float2(id.xy) + 0.5) * dims.xy / outd.xy - 0.5;\n"
    "  float2 pf = floor(p); int2 i = (int2)pf;\n"
    "  float fx = p.x - pf.x, fy = p.y - pf.y;\n"
    "  const float wx0 = 1.0 - fx, wx1 = fx, wy0 = 1.0 - fy, wy1 = fy;\n"
    "  const int2 imax = int2(dims.xy) - 1;\n"
    "  const int2 i0 = clamp(i, int2(0, 0), imax);\n"
    "  const int2 i1 = clamp(i + int2(1, 1), int2(0, 0), imax);\n"
    "  const float w00 = wx0 * wy0, w10 = wx1 * wy0, w01 = wx0 * wy1, w11 = wx1 * wy1;\n"
    "  float a = 0.0; float3 c = 0.0; float4 s, h;\n"
    "  s = sc.Load(int3(i0.x, i0.y, 0)); h = hu.Load(int3(i0.x, i0.y, 0));\n"
    "  a += any(abs(s.rgb - h.rgb) > 0.5 / 255.0) ? w00 : 0.0; c += w00 * h.rgb;\n"
    "  s = sc.Load(int3(i1.x, i0.y, 0)); h = hu.Load(int3(i1.x, i0.y, 0));\n"
    "  a += any(abs(s.rgb - h.rgb) > 0.5 / 255.0) ? w10 : 0.0; c += w10 * h.rgb;\n"
    "  s = sc.Load(int3(i0.x, i1.y, 0)); h = hu.Load(int3(i0.x, i1.y, 0));\n"
    "  a += any(abs(s.rgb - h.rgb) > 0.5 / 255.0) ? w01 : 0.0; c += w01 * h.rgb;\n"
    "  s = sc.Load(int3(i1.x, i1.y, 0)); h = hu.Load(int3(i1.x, i1.y, 0));\n"
    "  a += any(abs(s.rgb - h.rgb) > 0.5 / 255.0) ? w11 : 0.0; c += w11 * h.rgb;\n"
    "  if (a > 0.0) o[id.xy] = float4(a >= 1.0 ? c : lerp(o[id.xy].rgb, c, a), 1);\n"
    "}\n";

/* Upscaling, on frames DLSS does not run (menus, loading screens, videos): the finished frame (render size) enlarged
 * to the output size, bilinear. */
const char* kCSBlit =
    DLSS_HLSL_COMMON
    "Texture2D<float4> hu : register(t2);\n"
    "RWTexture2D<unorm float4> o : register(u2);\n"
    "[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) {\n"
    "  if (id.x >= (uint)outd.x || id.y >= (uint)outd.y) return;\n"
    "  float2 p = (float2(id.xy) + 0.5) * dims.xy / outd.xy - 0.5;\n"
    "  float2 pf = floor(p); int2 i = (int2)pf;\n"
    "  float fx = p.x - pf.x, fy = p.y - pf.y;\n"
    "  const float wx0 = 1.0 - fx, wx1 = fx, wy0 = 1.0 - fy, wy1 = fy;\n"
    "  const int2 imax = int2(dims.xy) - 1;\n"
    "  const int2 i0 = clamp(i, int2(0, 0), imax);\n"
    "  const int2 i1 = clamp(i + int2(1, 1), int2(0, 0), imax);\n"
    "  const float w00 = wx0 * wy0, w10 = wx1 * wy0, w01 = wx0 * wy1, w11 = wx1 * wy1;\n"
    "  float3 c = 0.0;\n"
    "  c += w00 * hu.Load(int3(i0.x, i0.y, 0)).rgb;\n"
    "  c += w10 * hu.Load(int3(i1.x, i0.y, 0)).rgb;\n"
    "  c += w01 * hu.Load(int3(i0.x, i1.y, 0)).rgb;\n"
    "  c += w11 * hu.Load(int3(i1.x, i1.y, 0)).rgb;\n"
    "  o[id.xy] = float4(c, 1);\n"
    "}\n";

int build_pipeline()
{
    if (s_pso_mv) return 1;
    /* root: [0] 44 constants b0, [1] SRV t0, [2] UAVs u0..u2, [3] SRVs t1..t4 */
    D3D12_DESCRIPTOR_RANGE r0 = {}; r0.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; r0.NumDescriptors = 1;
    D3D12_DESCRIPTOR_RANGE r1 = {}; r1.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; r1.NumDescriptors = 3;
    D3D12_DESCRIPTOR_RANGE r2 = {}; r2.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; r2.NumDescriptors = 4; r2.BaseShaderRegister = 1;
    D3D12_ROOT_PARAMETER p[4] = {};
    p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; p[0].Constants.Num32BitValues = 44;
    p[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[1].DescriptorTable.NumDescriptorRanges = 1;
    p[1].DescriptorTable.pDescriptorRanges = &r0; p[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[2].DescriptorTable.NumDescriptorRanges = 1;
    p[2].DescriptorTable.pDescriptorRanges = &r1; p[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[3].DescriptorTable.NumDescriptorRanges = 1;
    p[3].DescriptorTable.pDescriptorRanges = &r2; p[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC rsd = {}; rsd.NumParameters = 4; rsd.pParameters = p;
    ID3DBlob *sig = nullptr, *err = nullptr;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err))) {
        if (err) { fprintf(stderr, "[DLSS] root signature: %s%c", (const char*)err->GetBufferPointer(), 10); err->Release(); }
        return 0;
    }
    HRESULT hr = s_dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&s_rs));
    sig->Release();
    if (FAILED(hr)) return 0;
    const char* srcs[4] = { kCS, kCSDbg, kCSMerge, kCSBlit };
    const char* names[4] = { "dlss_mv", "dlss_dbg", "dlss_merge", "dlss_blit" };
    ID3D12PipelineState** outs[4] = { &s_pso_mv, &s_pso_dbg, &s_pso_merge, &s_pso_blit };
    for (int k = 0; k < 4; k++) {
        ID3DBlob *cs = nullptr; err = nullptr;
        if (FAILED(D3DCompile(srcs[k], strlen(srcs[k]), names[k], nullptr, nullptr, "main", "cs_5_0",
                              D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &cs, &err))) {
            if (err) { fprintf(stderr, "[DLSS] shader: %s%c", (const char*)err->GetBufferPointer(), 10); err->Release(); }
            return 0;
        }
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = s_rs; pd.CS.pShaderBytecode = cs->GetBufferPointer(); pd.CS.BytecodeLength = cs->GetBufferSize();
        hr = s_dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(outs[k]));
        cs->Release();
        if (FAILED(hr)) return 0;
    }
    D3D12_DESCRIPTOR_HEAP_DESC hd = {}; hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV; hd.NumDescriptors = 8;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(s_dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&s_heap)))) return 0;
    s_heap_inc = s_dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    return 1;
}

/* Buffers at the render size (DLSS's inputs, the HUD snapshots, last frame's depth) and DLSS's output at the
 * output size (the backbuffer). */
uint32_t s_res_ow = 0, s_res_oh = 0;
int ensure_resources()
{
    const uint32_t w = s_render_w, h = s_render_h, ow = s_out_w, oh = s_out_h;
    if (!w || !h || !ow || !oh) return 0;
    if (s_in && s_res_w == w && s_res_h == h && s_res_ow == ow && s_res_oh == oh) return 1;
    release(s_in); release(s_out); release(s_mv); release(s_dz); release(s_hud); release(s_prev); release(s_pdz);
    s_csnap = 0;
    if (g.debug_mv == 3 || g.debug_mv == 4) {
        s_prev = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, w, h, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        s_prev_st = D3D12_RESOURCE_STATE_COPY_DEST;
    }
    s_pdz = make_tex(DXGI_FORMAT_R32_FLOAT, w, h, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    s_pdz_st = D3D12_RESOURCE_STATE_COPY_DEST;
    s_in  = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, w, h, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    s_hud = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, w, h, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    s_out = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, ow, oh, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s_mv  = make_tex(DXGI_FORMAT_R16G16_FLOAT, w, h, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s_dz  = make_tex(DXGI_FORMAT_R32_FLOAT, w, h, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (!s_in || !s_out || !s_mv || !s_dz || !s_hud || !s_pdz) return 0;
    s_in_st = s_hud_st = D3D12_RESOURCE_STATE_COPY_DEST; s_out_st = s_mv_st = s_dz_st = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    s_res_w = w; s_res_h = h; s_res_ow = ow; s_res_oh = oh;
    {   /* slots 4, 5: the pre-HUD scene and the finished frame, read by the merge */
        D3D12_CPU_DESCRIPTOR_HANDLE c = s_heap->GetCPUDescriptorHandleForHeapStart();
        D3D12_SHADER_RESOURCE_VIEW_DESC sv = {};
        sv.Format = DXGI_FORMAT_R8G8B8A8_UNORM; sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; sv.Texture2D.MipLevels = 1;
        c.ptr += 4 * (SIZE_T)s_heap_inc; s_dev->CreateShaderResourceView(s_in, &sv, c);
        c.ptr += s_heap_inc;             s_dev->CreateShaderResourceView(s_hud, &sv, c);
        c.ptr += s_heap_inc;             s_dev->CreateShaderResourceView(s_prev, &sv, c);   /* null views when off */
        sv.Format = DXGI_FORMAT_R32_FLOAT;
        c.ptr += s_heap_inc;             s_dev->CreateShaderResourceView(s_pdz, &sv, c);
    }
    /* fixed UAV descriptors: slots 1..3 = mv, dz, out (slot 0 = the scene depth SRV, rewritten per frame) */
    D3D12_CPU_DESCRIPTOR_HANDLE c = s_heap->GetCPUDescriptorHandleForHeapStart();
    D3D12_UNORDERED_ACCESS_VIEW_DESC u = {}; u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    u.Format = DXGI_FORMAT_R16G16_FLOAT; c.ptr += s_heap_inc; s_dev->CreateUnorderedAccessView(s_mv, nullptr, &u, c);
    u.Format = DXGI_FORMAT_R32_FLOAT;    c.ptr += s_heap_inc; s_dev->CreateUnorderedAccessView(s_dz, nullptr, &u, c);
    u.Format = DXGI_FORMAT_R8G8B8A8_UNORM; c.ptr += s_heap_inc; s_dev->CreateUnorderedAccessView(s_out, nullptr, &u, c);
    fprintf(stderr, "[DLSS] buffers ready: render %ux%u, output %ux%u%c", w, h, ow, oh, 10);
    return 1;
}

void barrier(ID3D12GraphicsCommandList* cl, ID3D12Resource* r, D3D12_RESOURCE_STATES& cur, D3D12_RESOURCE_STATES to)
{
    if (cur == to) return;
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = cur; b.Transition.StateAfter = to;
    cl->ResourceBarrier(1, &b);
    cur = to;
}
void uav_barrier(ID3D12GraphicsCommandList* cl, ID3D12Resource* r)
{
    D3D12_RESOURCE_BARRIER b = {}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; b.UAV.pResource = r;
    cl->ResourceBarrier(1, &b);
}

/* 4x4 inverse (row-major, general; 2x2 sub-determinant factorization) */
int invert4(const float* m, float* o)
{
    const float s0 = m[0]*m[5]  - m[4]*m[1];
    const float s1 = m[0]*m[6]  - m[4]*m[2];
    const float s2 = m[0]*m[7]  - m[4]*m[3];
    const float s3 = m[1]*m[6]  - m[5]*m[2];
    const float s4 = m[1]*m[7]  - m[5]*m[3];
    const float s5 = m[2]*m[7]  - m[6]*m[3];

    const float c5 = m[10]*m[15] - m[14]*m[11];
    const float c4 = m[9]*m[15]  - m[13]*m[11];
    const float c3 = m[9]*m[14]  - m[13]*m[10];
    const float c2 = m[8]*m[15]  - m[12]*m[11];
    const float c1 = m[8]*m[14]  - m[12]*m[10];
    const float c0 = m[8]*m[13]  - m[12]*m[9];

    const double det = (double)s0*c5 - (double)s1*c4 + (double)s2*c3
                     + (double)s3*c2 - (double)s4*c1 + (double)s5*c0;
    if (!(fabs(det) > 1e-30)) return 0;
    const float id = (float)(1.0 / det);

    o[0]  = ( m[5]*c5  - m[6]*c4  + m[7]*c3)  * id;
    o[1]  = (-m[1]*c5  + m[2]*c4  - m[3]*c3)  * id;
    o[2]  = ( m[13]*s5 - m[14]*s4 + m[15]*s3) * id;
    o[3]  = (-m[9]*s5  + m[10]*s4 - m[11]*s3) * id;

    o[4]  = (-m[4]*c5  + m[6]*c2  - m[7]*c1)  * id;
    o[5]  = ( m[0]*c5  - m[2]*c2  + m[3]*c1)  * id;
    o[6]  = (-m[12]*s5 + m[14]*s2 - m[15]*s1) * id;
    o[7]  = ( m[8]*s5  - m[10]*s2 + m[11]*s1) * id;

    o[8]  = ( m[4]*c4  - m[5]*c2  + m[7]*c0)  * id;
    o[9]  = (-m[0]*c4  + m[1]*c2  - m[3]*c0)  * id;
    o[10] = ( m[12]*s4 - m[13]*s2 + m[15]*s0) * id;
    o[11] = (-m[8]*s4  + m[9]*s2  - m[11]*s0) * id;

    o[12] = (-m[4]*c3  + m[5]*c1  - m[6]*c0)  * id;
    o[13] = ( m[0]*c3  - m[1]*c1  + m[2]*c0)  * id;
    o[14] = (-m[12]*s3 + m[13]*s1 - m[14]*s0) * id;
    o[15] = ( m[8]*s3  - m[9]*s1  + m[10]*s0) * id;
    return 1;
}

/* The upscaler: render size in, output size out. Quality mode = the user's DLSS_MODE / FSR_MODE when upscaling, else
 * DLAA / Native AA (also when upscaling was asked for but the render size ended up equal to the output, e.g. clamped
 * at 720p). */
int s_feat_mode = 0;
#ifdef PS3RECOMP_FFX
void ffx_message(uint32_t type, const wchar_t* m)
{
    static int n = 0;
    if (n < 40) { n++; fprintf(stderr, "[FSR] %s: %ls%c", type == FFX_API_MESSAGE_TYPE_ERROR ? "error" : "warning", m, 10); }
}
const char* s_ffx_provider = "?";
int ffx_create()
{
    const int mode = upscaling() ? (g.up ? g.up : 1) : 0;
    if (s_ffx && s_feat_w == s_render_w && s_feat_h == s_render_h && s_feat_mode == mode) return 1;
    if (s_ffx) { p_ffxDestroy(&s_ffx, nullptr); s_ffx = nullptr; }
    ffxCreateBackendDX12Desc be = {};
    be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12; be.device = s_dev;
    ffxCreateContextDescUpscaleVersion ver = {};
    ver.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION; ver.version = FFX_UPSCALER_VERSION;
    ver.header.pNext = &be.header;
    ffxCreateContextDescUpscale cd = {};
    cd.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE; cd.header.pNext = &ver.header;
    /* the game's colour is the finished, tone-mapped 8-bit image; depth is standard (0 near, 1 far) */
    cd.flags = FFX_UPSCALE_ENABLE_AUTO_EXPOSURE | FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE;
    cd.maxRenderSize.width = s_render_w; cd.maxRenderSize.height = s_render_h;
    cd.maxUpscaleSize.width = s_out_w; cd.maxUpscaleSize.height = s_out_h;
    cd.fpMessage = ffx_message;
    /* FSR_VERSION: a specific provider (by name, e.g. "3.1"), otherwise the loader's best one for this GPU */
    ffxOverrideVersion ov = {};
    {
        uint64_t cnt = 0;
        ffxQueryDescGetVersions q = {};
        q.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS; q.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
        q.device = s_dev; q.outputCount = &cnt;
        if (p_ffxQuery(nullptr, &q.header) == FFX_API_RETURN_OK && cnt > 0 && cnt < 32) {
            uint64_t ids[32] = {0}; const char* names[32] = {0};
            q.versionIds = ids; q.versionNames = names;
            if (p_ffxQuery(nullptr, &q.header) == FFX_API_RETURN_OK) {
                static int logged = 0;
                for (uint64_t i = 0; i < cnt && !logged; i++) fprintf(stderr, "[FSR] provider %llu: %s%c", (unsigned long long)i, names[i] ? names[i] : "?", 10);
                logged = 1;
                if (g.fsr_ver[0])
                    for (uint64_t i = 0; i < cnt; i++)
                        if (names[i] && strstr(names[i], g.fsr_ver)) {
                            ov.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION; ov.versionId = ids[i];
                            ov.header.pNext = cd.header.pNext; cd.header.pNext = &ov.header;
                            fprintf(stderr, "[FSR] FSR_VERSION=%s: using %s%c", g.fsr_ver, names[i], 10);
                            break;
                        }
            }
        }
    }
    const ffxReturnCode_t r = p_ffxCreate(&s_ffx, &cd.header, nullptr);
    if (r != FFX_API_RETURN_OK || !s_ffx) { fail("FSR context creation", r); s_ffx = nullptr; return 0; }
    ffxQueryGetProviderVersion pv = {};
    pv.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
    if (p_ffxQuery(&s_ffx, &pv.header) == FFX_API_RETURN_OK && pv.versionName) s_ffx_provider = pv.versionName;
    s_feat_w = s_render_w; s_feat_h = s_render_h; s_feat_mode = mode;
    fprintf(stderr, "[FSR] %s %ux%u -> %ux%u created (provider %s, sharpening %.2f)%c", kFsrName[mode], s_render_w, s_render_h,
            s_out_w, s_out_h, s_ffx_provider, g.fsr_sharp, 10);
    return 1;
}
#endif
#ifdef PS3RECOMP_NGX
int ngx_create(ID3D12GraphicsCommandList* cl)
{
    const int mode = upscaling() ? (g.up ? g.up : 1) : 0;
    if (s_feature && s_feat_w == s_render_w && s_feat_h == s_render_h && s_feat_mode == mode) return 1;
    if (s_feature) { NVSDK_NGX_D3D12_ReleaseFeature(s_feature); s_feature = nullptr; }
    static const NVSDK_NGX_PerfQuality_Value pq[5] = { NVSDK_NGX_PerfQuality_Value_DLAA, NVSDK_NGX_PerfQuality_Value_MaxQuality,
        NVSDK_NGX_PerfQuality_Value_Balanced, NVSDK_NGX_PerfQuality_Value_MaxPerf, NVSDK_NGX_PerfQuality_Value_UltraPerformance };
    NVSDK_NGX_DLSS_Create_Params cp = {};
    cp.Feature.InWidth = s_render_w; cp.Feature.InHeight = s_render_h;
    cp.Feature.InTargetWidth = s_out_w; cp.Feature.InTargetHeight = s_out_h;
    cp.Feature.InPerfQualityValue = pq[mode];
    cp.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_MVLowRes | NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;
    if (g.preset) {   /* DLSS_PRESET: the same model for whichever mode is in use */
        NVSDK_NGX_Parameter_SetUI(s_params, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA, (unsigned)g.preset);
        NVSDK_NGX_Parameter_SetUI(s_params, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality, (unsigned)g.preset);
        NVSDK_NGX_Parameter_SetUI(s_params, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced, (unsigned)g.preset);
        NVSDK_NGX_Parameter_SetUI(s_params, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance, (unsigned)g.preset);
        NVSDK_NGX_Parameter_SetUI(s_params, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance, (unsigned)g.preset);
    }
    NVSDK_NGX_Result r = NGX_D3D12_CREATE_DLSS_EXT(cl, 1, 1, &s_feature, s_params, &cp);
    if (NVSDK_NGX_FAILED(r)) { fail("DLSS feature creation", r); s_feature = nullptr; return 0; }
    s_feat_w = s_render_w; s_feat_h = s_render_h; s_feat_mode = mode;
    fprintf(stderr, "[DLSS] %s %ux%u -> %ux%u created (preset %s)%c", kModeName[mode], s_render_w, s_render_h,
            s_out_w, s_out_h, g.preset ? "set" : "default", 10);
    return 1;
}
#endif
int create_feature(ID3D12GraphicsCommandList* cl)
{
#ifdef PS3RECOMP_FFX
    if (g.backend) return ffx_create();
#endif
#ifdef PS3RECOMP_NGX
    if (!g.backend) return ngx_create(cl);
#endif
    (void)cl;
    return 0;
}

#ifdef PS3RECOMP_FFX
/* FSR also wants the camera's near / far planes and vertical field of view. The camera matrix (camera-relative world
 * -> D3D clip, row-major) is projection x rotation: its w row is the unit view direction (times w's scale), its z row
 * a * w-direction + b, its y row the vertical focal length. depth = (a d + b) / (lw d) -> 0 at near, 1 at far. */
void cam_planes(const float* m, float* nearp, float* farp, float* fov)
{
    const float lw = sqrtf(m[12] * m[12] + m[13] * m[13] + m[14] * m[14]);
    const float ly = sqrtf(m[4] * m[4] + m[5] * m[5] + m[6] * m[6]);
    if (lw < 1e-6f || ly < 1e-6f) return;
    const float a = (m[8] * m[12] + m[9] * m[13] + m[10] * m[14]) / lw, b = m[11];
    if (fabsf(a) > 1e-9f && fabsf(lw - a) > 1e-9f) {
        const float n = -b / a, f = b / (lw - a);
        if (n > 0.0f && f > n) { *nearp = n; *farp = f; }
    }
    *fov = 2.0f * atanf(lw / ly);
}
#endif

} // namespace

/* ======================================================================= C API */
extern "C" {

float rsx_dlss_render_ratio(void)
{
    cfg_load();
    return (g.mode && g.up > 0 && g.up < 5) ? ratio_of(g.up) : 1.0f;
}

void rsx_dlss_device_init(ID3D12Device* dev, uint32_t render_w, uint32_t render_h, uint32_t out_w, uint32_t out_h)
{
    cfg_load();
    s_render_w = render_w; s_render_h = render_h;
    s_out_w = out_w ? out_w : render_w; s_out_h = out_h ? out_h : render_h;
    {   /* NVIDIA's guidance: texture LOD bias log2(render / output) - 1, and 8 x (output / render)^2 jitter phases */
        const float ratio = s_out_w ? (float)s_render_w / (float)s_out_w : 1.0f;
        if (!g.mipbias_set) g.mipbias = log2f(ratio) - 1.0f;
        const float ph = 8.0f / (ratio * ratio);
        s_jphases = ph > 64.0f ? 64u : ph < 16.0f ? 16u : (uint32_t)ceilf(ph);
        s_rec_jphase = s_rec_jidx % s_jphases;
        if (s_render_w && s_render_h) ensure_jitter_ndc();
    }
    publish_hot();
    if (g.probe) { s_pskip = g.probe; fprintf(stderr, "[DLSS] probe armed: frame after %d gameplay frames%c", g.probe, 10); }
    if (!g.mode || !dev || s_ngx_ok || s_ffx_ok || s_failed) return;
    s_dev = dev;
    if (g.backend) {
#ifdef PS3RECOMP_FFX
        if (!ffx_load()) { fprintf(stderr, "[FSR] -- off%c", 10); s_failed = 1; publish_hot(); return; }
        s_ffx_ok = 1;
        publish_hot();
        fprintf(stderr, "[FSR] ready: %s, render %ux%u -> output %ux%u, jitter %s (%u phases), motion vectors %s, mip bias %+.2f%c",
                kFsrName[upscaling() ? (g.up ? g.up : 1) : 0], s_render_w, s_render_h, s_out_w, s_out_h,
                g.jitter ? "on" : "off", s_jphases, g.mv ? "on" : "off", g.mipbias, 10);
#else
        fprintf(stderr, "[FSR] FSR=1, but this build has no AMD FSR (no fsr-sdk folder at build time) -- off%c", 10);
        s_failed = 1;
        publish_hot();
#endif
        return;
    }
#ifndef PS3RECOMP_NGX
    fprintf(stderr, "[DLSS] DLSS=1, but this build has no NVIDIA DLSS (no dlss-sdk folder at build time) -- off%c", 10);
    s_failed = 1;
    publish_hot();
    return;
#else
    /* NGX logs + scratch next to the game (cwd = infamous-recomp); the DLSS model DLL is looked up next to the
     * exe and in ..\..\dlss-sdk\lib\Windows_x86_64\rel (DLSS_DLL_DIR overrides). */
    static wchar_t data_dir[MAX_PATH], dll_dir[MAX_PATH], exe_dir[MAX_PATH];
    GetCurrentDirectoryW(MAX_PATH, data_dir);
    GetModuleFileNameW(nullptr, exe_dir, MAX_PATH);
    if (wchar_t* s = wcsrchr(exe_dir, L'\\')) *s = 0;
    const char* dd = getenv("DLSS_DLL_DIR");
    if (dd && *dd) MultiByteToWideChar(CP_ACP, 0, dd, -1, dll_dir, MAX_PATH);
    else _snwprintf(dll_dir, MAX_PATH, L"%ls\\..\\..\\dlss-sdk\\lib\\Windows_x86_64\\rel", exe_dir);
    static const wchar_t* paths[2]; paths[0] = dll_dir; paths[1] = exe_dir;
    NVSDK_NGX_FeatureCommonInfo fi = {};
    fi.PathListInfo.Path = paths; fi.PathListInfo.Length = 2;
    fi.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_OFF;
    NVSDK_NGX_Result r = NVSDK_NGX_D3D12_Init_with_ProjectID("7c3a1e52-2f4b-4d6e-9a8c-1b5d0f2e6a93",
        NVSDK_NGX_ENGINE_TYPE_CUSTOM, "1.0", data_dir, dev, &fi, NVSDK_NGX_Version_API);
    if (NVSDK_NGX_FAILED(r)) { fail("NGX init", r); return; }
    r = NVSDK_NGX_D3D12_GetCapabilityParameters(&s_params);
    if (NVSDK_NGX_FAILED(r) || !s_params) { fail("NGX capability query", r); return; }
    int avail = 0, need_drv = 0; unsigned drv_maj = 0, drv_min = 0;
    NVSDK_NGX_Parameter_GetI(s_params, NVSDK_NGX_Parameter_SuperSampling_Available, &avail);
    NVSDK_NGX_Parameter_GetI(s_params, NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver, &need_drv);
    NVSDK_NGX_Parameter_GetUI(s_params, NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMajor, &drv_maj);
    NVSDK_NGX_Parameter_GetUI(s_params, NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMinor, &drv_min);
    if (!avail) {
        fprintf(stderr, "[DLSS] DLSS is not available on this system%s (min driver %u.%u) -- off%c",
                need_drv ? ": the graphics driver is too old" : "", drv_maj, drv_min, 10);
        s_failed = 1; publish_hot(); return;
    }
    s_ngx_ok = 1;
    publish_hot();
    fprintf(stderr, "[DLSS] NGX ready: %s, render %ux%u -> output %ux%u, jitter %s (%u phases), motion vectors %s, mip bias %+.2f%c",
            kModeName[upscaling() ? (g.up ? g.up : 1) : 0], s_render_w, s_render_h, s_out_w, s_out_h,
            g.jitter ? "on" : "off", s_jphases, g.mv ? "on" : "off", g.mipbias, 10);
#endif
}

int rsx_dlss_active(void) { return active_fast(); }
int rsx_dlss_upscaling(void) { return upscaling_fast(); }
int rsx_dlss_probe_on(void) { cfg_load(); return g.probe && s_pstate < 2; }
float rsx_dlss_mip_bias(void) { return mip_bias_fast(); }

int rsx_dlss_draw_qualifies(int depth_test, uint32_t zeta_off, uint32_t zw, uint32_t zh, uint32_t rt_off,
                            uint32_t rt_w, uint32_t rt_h, uint32_t vp_w, uint32_t vp_h, uint32_t guest_w, uint32_t guest_h)
{
    /* Early-out form: rejected draws skip the size/viewport XORs and no callee
     * saved registers are needed for the five stack-passed arguments. */
    if (DLSS_UNLIKELY(!depth_test || !zeta_off || !rt_off)) return 0;  /* off-screen scene with depth only */
    if (DLSS_UNLIKELY(((zw ^ guest_w) | (zh ^ guest_h) |
                       (rt_w ^ guest_w) | (rt_h ^ guest_h)) != 0u)) return 0;
    if (DLSS_LIKELY(vp_w == 0u || vp_h == 0u ||
                    (((vp_w ^ guest_w) | (vp_h ^ guest_h)) == 0u))) return 1;   /* no sub-viewport passes */
    return 0;
}

void rsx_dlss_jitter_ndc(float* dx, float* dy)
{
    if (DLSS_UNLIKELY((s_hot_bits.load(std::memory_order_acquire) & kHotJitter) == 0u)) return;
    /* ensure_jitter_ndc() ran for this render size before kHotJitter was set;
     * the phase's NDC pair is cached so this per-draw hook is just two adds. */
    *dx += s_ndc_jx;                          /* geometry moves +jx px right ...  */
    *dy += s_ndc_jy;                          /* ... and +jy px down (NDC y is up) */
}

void rsx_dlss_note_draw(const rsx_dlss_draw_info* di, int qualifies)
{
    if (!di) return;
    if (DLSS_UNLIKELY(g.probe != 0 && s_pstate < 2)) probe_draw(di, qualifies);
    if (!qualifies) {
        /* The composite: after the frame's scene, the first opaque full-screen triangle/quad on the display buffer
         * without depth test. In inFamous it applies the post-processing; everything after it is the HUD. */
        if (s_rec.qualifying && s_rec.composite == 0xFFFFFFFFu && di->rt_off == 0 && !di->blend && !di->depth_test &&
            di->vcount >= 3 && di->vcount <= 6 && di->vp_w == di->guest_w && di->vp_h == di->guest_h)
            s_rec.composite = di->rec_index;
        return;
    }
    s_rec.qualifying++;
    s_rec.last_q = di->rec_index;
    s_rec.composite = 0xFFFFFFFFu;   /* the scene went on after a candidate */
    s_zeta_votes.add(di->zeta_off);
    if (s_hot_bits.load(std::memory_order_acquire) & kHotCam) cam_note(di);
}

/* v243K: 1 when DLSS / FSR or the probe is configured; the backend skips all per-draw hooks otherwise. */
int rsx_dlss_hooks_on(void) { return hooks_on_fast(); }

void rsx_dlss_handoff(int present)
{
    const uint32_t hot = hot_bits_ready();
    if ((hot & kHotHooks) == 0u) return;   /* v243K: nothing was recorded */
    if (present && (hot & kHotCam) != 0u) cam_finish(s_rec);
    s_exec = s_rec;
    s_exec.zeta = s_zeta_votes.best();
    if ((hot & kHotJitter) != 0u) jitter_px_idx(s_rec_jphase, &s_exec.jx, &s_exec.jy);
    else s_exec.jx = s_exec.jy = 0.0f;
    s_rec.last_q = 0xFFFFFFFFu;          /* record indices restart with the next batch */
    s_rec.composite = 0xFFFFFFFFu;
    if (present) {
        s_rec_jidx++;
        if (++s_rec_jphase >= s_jphases) s_rec_jphase = 0;
        s_ndc_jx = s_halton_ndc[s_rec_jphase][0];
        s_ndc_jy = s_halton_ndc[s_rec_jphase][1];
        /* Only the live record fields need clearing: jx/jy/zeta are overwritten
         * by the next handoff, and cam/delta are gated by their valid flags. */
        s_rec.qualifying = 0;
        s_rec.cam_valid = 0;
        s_rec.delta_valid = 0;
        s_zeta_votes.clear();
    }
}

uint32_t rsx_dlss_exec_zeta(void) { return s_exec.zeta; }
uint32_t rsx_dlss_exec_last_scene_draw(void) { return active_fast() ? s_exec.last_q : 0xFFFFFFFFu; }
uint32_t rsx_dlss_exec_composite_draw(void) { return active_fast() ? s_exec.composite : 0xFFFFFFFFu; }

/* The render-size colour snapshots must match the render size DLSS was set up for. */
static int capture_ok(ID3D12Resource* src, const char* what)
{
    const D3D12_RESOURCE_DESC d = src->GetDesc();
    if (d.Format != DXGI_FORMAT_R8G8B8A8_UNORM) {
        static int n = 0; if (n < 2) { n++; fprintf(stderr, "[DLSS] %s format %d is not RGBA8 -- not used%c", what, (int)d.Format, 10); }
        return 0;
    }
    if ((uint32_t)d.Width != s_render_w || d.Height != s_render_h) {
        static int n = 0; if (n < 2) { n++; fprintf(stderr, "[DLSS] %s is %ux%u, not the render size %ux%u -- not used%c", what,
                                               (uint32_t)d.Width, d.Height, s_render_w, s_render_h, 10); }
        return 0;
    }
    return build_pipeline() && ensure_resources();
}

void rsx_dlss_capture_color(ID3D12GraphicsCommandList* cl, ID3D12Resource* src, uint32_t* state)
{
    if (!active_fast() || !cl || !src || !state) return;
    if (!capture_ok(src, "display buffer")) return;
    D3D12_RESOURCE_STATES st = (D3D12_RESOURCE_STATES)*state;
    const D3D12_RESOURCE_STATES orig = st;
    barrier(cl, src, st, D3D12_RESOURCE_STATE_COPY_SOURCE);
    barrier(cl, s_in, s_in_st, D3D12_RESOURCE_STATE_COPY_DEST);
    cl->CopyResource(s_in, src);
    barrier(cl, src, st, orig);
    *state = (uint32_t)st;
    s_csnap = 1;
}

static int s_fsnap = 0;   /* upscaling: the finished frame (render size, with the HUD) taken into s_hud for this present */
void rsx_dlss_capture_finished(ID3D12GraphicsCommandList* cl, ID3D12Resource* src)
{
    if (!upscaling_fast() || !cl || !src) return;
    if (!capture_ok(src, "finished frame")) return;
    barrier(cl, s_hud, s_hud_st, D3D12_RESOURCE_STATE_COPY_DEST);
    cl->CopyResource(s_hud, src);   /* src: COPY_SOURCE (the caller's) */
    s_fsnap = 1;
}

void rsx_dlss_capture_depth(ID3D12GraphicsCommandList* cl, ID3D12Resource* z, uint32_t* zstate)
{
    if (!active_fast() || !cl || !z || !zstate) return;
    const D3D12_RESOURCE_DESC d = z->GetDesc();
    if (!s_zcopy || s_zc_w != (uint32_t)d.Width || s_zc_h != d.Height) {
        release(s_zcopy);
        s_srv_for = nullptr;
        s_zcopy = make_tex(DXGI_FORMAT_R24G8_TYPELESS, (uint32_t)d.Width, d.Height, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                           D3D12_RESOURCE_STATE_DEPTH_WRITE);
        if (!s_zcopy) { fail("depth snapshot buffer", 0); return; }
        s_zcopy_st = D3D12_RESOURCE_STATE_DEPTH_WRITE; s_zc_w = (uint32_t)d.Width; s_zc_h = d.Height;
    }
    D3D12_RESOURCE_STATES st = (D3D12_RESOURCE_STATES)*zstate;
    const D3D12_RESOURCE_STATES orig = st;
    barrier(cl, z, st, D3D12_RESOURCE_STATE_COPY_SOURCE);
    barrier(cl, s_zcopy, s_zcopy_st, D3D12_RESOURCE_STATE_COPY_DEST);
    cl->CopyResource(s_zcopy, z);
    barrier(cl, z, st, orig);
    *zstate = (uint32_t)st;
    s_zsnap = 1;
}

} // extern "C"

namespace {
int s_hist_ok = 0;   /* DLSS history belongs to an unbroken run of gameplay frames */
int s_last_reset = 1; float s_last_dt = 16.6f;   /* this frame's upscaler reset flag and frame time, for frame generation */

DLSS_NOINLINE DLSS_COLD void log_first_upscaler_frame(uint32_t qualifying, uint32_t zeta,
                                                      uint32_t w, uint32_t h, uint32_t ow, uint32_t oh)
{
    fprintf(stderr, "%s first %s frame (%u jittered draws, depth 0x%X, %ux%u -> %ux%u)%c",
            TAG, name_of(s_feat_mode), qualifying, zeta, w, h, ow, oh, 10);
}
#ifdef PS3RECOMP_FFX
DLSS_NOINLINE DLSS_COLD void log_first_fsr_camera(float nearp, float farp, float fov)
{
    fprintf(stderr, "[FSR] camera: near %.3f, far %.1f, vertical fov %.1f deg%c", nearp, farp, fov * 57.29578f, 10);
}
#endif

void bind_compute(ID3D12GraphicsCommandList* cl, const float* k)
{
    ID3D12DescriptorHeap* heaps[] = { s_heap };
    cl->SetDescriptorHeaps(1, heaps);
    cl->SetComputeRootSignature(s_rs);
    cl->SetComputeRoot32BitConstants(0, 44, k, 0);
    D3D12_GPU_DESCRIPTOR_HANDLE g0 = s_heap->GetGPUDescriptorHandleForHeapStart(), g1 = g0, g4 = g0;
    g1.ptr += s_heap_inc; g4.ptr += 4 * (UINT64)s_heap_inc;
    cl->SetComputeRootDescriptorTable(1, g0);
    cl->SetComputeRootDescriptorTable(2, g1);
    cl->SetComputeRootDescriptorTable(3, g4);
}

void out_to_backbuffer(ID3D12GraphicsCommandList* cl, ID3D12Resource* bb)
{
    D3D12_RESOURCE_STATES bb_st = D3D12_RESOURCE_STATE_RENDER_TARGET;
    barrier(cl, s_out, s_out_st, D3D12_RESOURCE_STATE_COPY_SOURCE);
    barrier(cl, bb, bb_st, D3D12_RESOURCE_STATE_COPY_DEST);
    cl->CopyResource(bb, s_out);
    barrier(cl, bb, bb_st, D3D12_RESOURCE_STATE_RENDER_TARGET);
}

/* Upscaling without DLSS this frame: the finished frame enlarged into the backbuffer. */
DLSS_NOINLINE void upscale_fallback(ID3D12GraphicsCommandList* cl, ID3D12Resource* bb)
{
    if (!s_fsnap || !build_pipeline() || !ensure_resources()) return;
    float k[44] = {0};
    k[32] = (float)s_render_w; k[33] = (float)s_render_h; k[40] = (float)s_out_w; k[41] = (float)s_out_h;
    barrier(cl, s_hud, s_hud_st, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier(cl, s_out, s_out_st, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    bind_compute(cl, k);
    cl->SetPipelineState(s_pso_blit);
    cl->Dispatch((s_out_w + 7) / 8, (s_out_h + 7) / 8, 1);
    uav_barrier(cl, s_out);
    out_to_backbuffer(cl, bb);
}

/* One DLSS frame into the backbuffer. Returns 0 when DLSS did not run (nothing written to the backbuffer). */
DLSS_NOINLINE int dlss_frame(ID3D12GraphicsCommandList* cl, ID3D12Resource* bb)
{
    const bool up = upscaling();
    const uint32_t w = s_render_w, h = s_render_h, ow = s_out_w, oh = s_out_h;
    if (s_exec.qualifying < 50) { s_hist_ok = 0; s_zsnap = 0; return 0; }   /* menus, loading screens, video */
    if (!s_zsnap || !s_zcopy) {
        static int n = 0; if (n < 3) { n++; fprintf(stderr, "[DLSS] no scene depth snapshot this frame -- skipped%c", 10); }
        s_hist_ok = 0; return 0;
    }
    if (up && !s_fsnap) { s_hist_ok = 0; return 0; }   /* no finished frame to merge the HUD from */
    s_zsnap = 0;
    ID3D12Resource* const zs = s_zcopy;
    if (!build_pipeline() || !ensure_resources()) { fail("DLSS resources", 0); return 0; }
    if (!create_feature(cl)) return 0;

    /* 1. colour: the pre-HUD scene (taken right after the composite) + the finished frame for the HUD merge; without
     *    that snapshot, the finished frame itself (the HUD then goes through DLSS too). DLAA takes the finished frame
     *    from the backbuffer; upscaling took it from the display buffer (rsx_dlss_capture_finished). */
    const int merge = s_csnap;
    s_csnap = 0;
    if (up) {
        if (!merge) {
            barrier(cl, s_hud, s_hud_st, D3D12_RESOURCE_STATE_COPY_SOURCE);
            barrier(cl, s_in, s_in_st, D3D12_RESOURCE_STATE_COPY_DEST);
            cl->CopyResource(s_in, s_hud);
            static int n = 0; if (n < 3) { n++; fprintf(stderr, "[DLSS] no pre-HUD snapshot this frame -- HUD included%c", 10); }
        }
        barrier(cl, s_hud, s_hud_st, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    } else {
        D3D12_RESOURCE_STATES bb_st = D3D12_RESOURCE_STATE_RENDER_TARGET;
        barrier(cl, bb, bb_st, D3D12_RESOURCE_STATE_COPY_SOURCE);
        if (merge) {
            barrier(cl, s_hud, s_hud_st, D3D12_RESOURCE_STATE_COPY_DEST);
            cl->CopyResource(s_hud, bb);
            barrier(cl, s_hud, s_hud_st, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        } else {
            barrier(cl, s_in, s_in_st, D3D12_RESOURCE_STATE_COPY_DEST);
            cl->CopyResource(s_in, bb);
            static int n = 0; if (n < 3) { n++; fprintf(stderr, "[DLSS] no pre-HUD snapshot this frame -- HUD included%c", 10); }
        }
        barrier(cl, bb, bb_st, D3D12_RESOURCE_STATE_RENDER_TARGET);
    }
    barrier(cl, s_in, s_in_st, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    /* 2. depth copy + motion vectors (render size) */
    barrier(cl, zs, s_zcopy_st, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier(cl, s_mv, s_mv_st, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier(cl, s_dz, s_dz_st, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    {   /* the previous frame's command list may still read this descriptor: rewrite it only for a new surface */
        if (s_srv_for != zs) {
            D3D12_SHADER_RESOURCE_VIEW_DESC sv = {};
            sv.Format = DXGI_FORMAT_R24_UNORM_X8_TYPELESS; sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; sv.Texture2D.MipLevels = 1;
            s_dev->CreateShaderResourceView(zs, &sv, s_heap->GetCPUDescriptorHandleForHeapStart());
            s_srv_for = zs;
        }
    }
    float k[44];
    int mv_on = 0, cut = 0;
    if (g.mv) {
        const float* d = s_exec.delta;
        if (!s_exec.cam_valid || !s_exec.delta_valid || d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > 1000.0f * 1000.0f) cut = 1;
        float inv[16];
        if (!cut && s_prev_cam_valid && s_hist_ok && invert4(s_exec.cam, inv)) {
            /* previous camera x translate(delta): camera-relative position now -> camera-relative position then */
            float pv[16]; memcpy(pv, s_prev_cam, 64);
            for (int r = 0; r < 4; r++) pv[r * 4 + 3] += s_prev_cam[r * 4 + 0] * d[0] + s_prev_cam[r * 4 + 1] * d[1] + s_prev_cam[r * 4 + 2] * d[2];
            memcpy(k, inv, 64); memcpy(k + 16, pv, 64); mv_on = 1;
        }
    }
    if (!mv_on) memset(k, 0, 32 * sizeof(float));
    k[32] = (float)w; k[33] = (float)h; k[34] = s_exec.jx; k[35] = s_exec.jy;
    k[36] = mv_on ? (g.mvfix ? 2.0f : 1.0f) : 0.0f; k[37] = (float)g.debug_mv; k[38] = s_prev_jx; k[39] = s_prev_jy;
    k[40] = (float)ow; k[41] = (float)oh; k[42] = 0.0f; k[43] = 0.0f;
    barrier(cl, s_pdz, s_pdz_st, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);   /* last frame's depth */
    bind_compute(cl, k);
    cl->SetPipelineState(s_pso_mv);
    cl->Dispatch((w + 7) / 8, (h + 7) / 8, 1);
    uav_barrier(cl, s_mv); uav_barrier(cl, s_dz);
    barrier(cl, s_mv, s_mv_st, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier(cl, s_dz, s_dz_st, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    /* 3. the upscaler (DLSS or FSR): render size in, output size out. Both take motion vectors in render pixels,
     *    pointing from this frame to the last one, and the jitter in pixels as applied to the projection. */
    barrier(cl, s_out, s_out_st, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    const int reset = (s_hist_ok && !cut) ? 0 : 1;   /* new run of gameplay frames, or a camera cut */
    float dt_ms;
    {   static LARGE_INTEGER f, t0; LARGE_INTEGER t; QueryPerformanceCounter(&t);
        if (!f.QuadPart) QueryPerformanceFrequency(&f);
        dt_ms = t0.QuadPart ? (float)((double)(t.QuadPart - t0.QuadPart) * 1000.0 / (double)f.QuadPart) : 16.6f;
        t0 = t; }
#ifdef PS3RECOMP_FFX
    if (g.backend) {
        float nearp = 10.0f, farp = 100000.0f, fov = 1.0f;
        if (s_exec.cam_valid) cam_planes(s_exec.cam, &nearp, &farp, &fov);
        { static int n = 0; if (DLSS_UNLIKELY(n == 0)) { n = 1; log_first_fsr_camera(nearp, farp, fov); } }
        ffxDispatchDescUpscale d = {};
        d.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
        d.commandList = cl;
        d.color = ffxApiGetResourceDX12(s_in, FFX_API_RESOURCE_STATE_COMPUTE_READ);
        d.depth = ffxApiGetResourceDX12(s_dz, FFX_API_RESOURCE_STATE_COMPUTE_READ);
        d.motionVectors = ffxApiGetResourceDX12(s_mv, FFX_API_RESOURCE_STATE_COMPUTE_READ);
        d.output = ffxApiGetResourceDX12(s_out, FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
        d.jitterOffset.x = g.jsign * s_exec.jx; d.jitterOffset.y = g.jsign * s_exec.jy;
        d.motionVectorScale.x = 1.0f; d.motionVectorScale.y = 1.0f;
        d.renderSize.width = w; d.renderSize.height = h;
        d.upscaleSize.width = ow; d.upscaleSize.height = oh;
        d.enableSharpening = g.fsr_sharp > 0.0f; d.sharpness = g.fsr_sharp;
        d.frameTimeDelta = dt_ms; d.preExposure = 1.0f; d.reset = reset != 0;
        d.cameraNear = nearp; d.cameraFar = farp; d.cameraFovAngleVertical = fov;
        d.viewSpaceToMetersFactor = 0.01f;   /* the game works in centimetres */
        d.flags = FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_SRGB;
        const ffxReturnCode_t r = p_ffxDispatch(&s_ffx, &d.header);
        if (r != FFX_API_RETURN_OK) {
            static int n = 0; if (n < 5) { n++; fprintf(stderr, "[FSR] dispatch failed (%u)%c", (unsigned)r, 10); }
            s_hist_ok = 0;
            return 0;
        }
    }
#endif
#ifdef PS3RECOMP_NGX
    if (!g.backend) {
        NVSDK_NGX_D3D12_DLSS_Eval_Params ep = {};
        ep.Feature.pInColor = s_in; ep.Feature.pInOutput = s_out;
        ep.pInDepth = s_dz; ep.pInMotionVectors = s_mv;
        ep.InJitterOffsetX = g.jsign * s_exec.jx; ep.InJitterOffsetY = g.jsign * s_exec.jy;
        ep.InRenderSubrectDimensions.Width = w; ep.InRenderSubrectDimensions.Height = h;
        ep.InReset = reset;
        ep.InMVScaleX = 1.0f; ep.InMVScaleY = 1.0f;
        ep.InFrameTimeDeltaInMsec = dt_ms;
        NVSDK_NGX_Result r = NGX_D3D12_EVALUATE_DLSS_EXT(cl, s_feature, s_params, &ep);
        if (NVSDK_NGX_FAILED(r)) {
            static int n = 0; if (n < 5) { n++; fprintf(stderr, "[DLSS] evaluate failed (0x%X)%c", (unsigned)r, 10); }
            s_hist_ok = 0;
            return 0;
        }
    }
#endif
#ifdef PS3RECOMP_FFX
    s_hudless_ok = 0;
    if (s_fg && merge) {   /* frame generation: the upscaled image before the HUD, so it can keep the HUD undistorted */
        if (!s_hudless) {
            s_hudless = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, ow, oh, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            s_hudless_st = D3D12_RESOURCE_STATE_COPY_DEST;
        }
        if (s_hudless) {
            barrier(cl, s_out, s_out_st, D3D12_RESOURCE_STATE_COPY_SOURCE);
            barrier(cl, s_hudless, s_hudless_st, D3D12_RESOURCE_STATE_COPY_DEST);
            cl->CopyResource(s_hudless, s_out);
            barrier(cl, s_hudless, s_hudless_st, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            barrier(cl, s_out, s_out_st, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            s_hudless_ok = 1;
        }
    }
#endif
    if (merge || g.debug_mv) bind_compute(cl, k);   /* the upscaler left its own heaps and state on the list */
    if (merge) {   /* 3b. the HUD back on top (output size; enlarged smoothly when upscaling) */
        cl->SetPipelineState(s_pso_merge);
        uav_barrier(cl, s_out);
        cl->Dispatch((ow + 7) / 8, (oh + 7) / 8, 1);
        uav_barrier(cl, s_out);
    }
    if (g.debug_mv) {   /* motion vectors / depth / reprojection error over the image */
        cl->SetPipelineState(s_pso_dbg);
        barrier(cl, s_mv, s_mv_st, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        barrier(cl, s_dz, s_dz_st, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if (s_prev) barrier(cl, s_prev, s_prev_st, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        uav_barrier(cl, s_out);
        cl->Dispatch((ow + 7) / 8, (oh + 7) / 8, 1);
        uav_barrier(cl, s_out);
        if (s_prev) {   /* this frame's input becomes the next one's "last frame" */
            barrier(cl, s_prev, s_prev_st, D3D12_RESOURCE_STATE_COPY_DEST);
            barrier(cl, s_in, s_in_st, D3D12_RESOURCE_STATE_COPY_SOURCE);
            cl->CopyResource(s_prev, s_in);
        }
    }
    /* this frame's depth and jitter become the next one's "last frame" */
    barrier(cl, s_pdz, s_pdz_st, D3D12_RESOURCE_STATE_COPY_DEST);
    barrier(cl, s_dz, s_dz_st, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cl->CopyResource(s_pdz, s_dz);
    s_prev_jx = s_exec.jx; s_prev_jy = s_exec.jy;
    s_last_reset = reset; s_last_dt = dt_ms;

    /* 4. out -> back buffer */
    out_to_backbuffer(cl, bb);

    if (s_exec.cam_valid) { memcpy(s_prev_cam, s_exec.cam, 64); s_prev_cam_valid = 1; } else s_prev_cam_valid = 0;
    s_hist_ok = 1;
    { static int n = 0; if (DLSS_UNLIKELY(n == 0)) { n = 1; log_first_upscaler_frame(s_exec.qualifying, s_exec.zeta, w, h, ow, oh); } }
    return 1;
}
} // namespace

#ifdef PS3RECOMP_FFX
namespace {
ffxReturnCode_t fg_dispatch(ffxDispatchDescFrameGeneration* params, void* ctx)
{
    return p_ffxDispatch((ffxContext*)ctx, &params->header);
}

/* Once per presented frame, before Present: frame generation runs for gameplay frames the upscaler handled (it has
 * their depth and motion vectors), and is off for menus, loading screens and videos. */
void fg_frame(ID3D12GraphicsCommandList* cl, int ran)
{
    if (!s_fg || !s_fg_swap) return;
    s_fg_frame++;
    const int on = ran && s_dz && s_mv;
    ffxConfigureDescFrameGeneration c = {};
    c.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
    c.swapChain = s_fg_swap;
    c.frameGenerationCallback = fg_dispatch; c.frameGenerationCallbackUserContext = &s_fg;
    c.frameGenerationEnabled = on != 0;
    c.allowAsyncWorkloads = false;
    if (on && s_hudless_ok) c.HUDLessColor = ffxApiGetResourceDX12(s_hudless, FFX_API_RESOURCE_STATE_COMPUTE_READ);
    c.generationRect.left = 0; c.generationRect.top = 0; c.generationRect.width = (int32_t)s_out_w; c.generationRect.height = (int32_t)s_out_h;
    c.frameID = s_fg_frame;
    ffxReturnCode_t r = p_ffxConfigure(&s_fg, &c.header);
    if (r != FFX_API_RETURN_OK) { static int n = 0; if (n < 5) { n++; fprintf(stderr, "[FSR] frame generation configure failed (%u)%c", (unsigned)r, 10); } return; }
    if (!on) return;

    /* the generation inputs: this frame's depth and motion vectors (render size), jitter and camera */
    barrier(cl, s_dz, s_dz_st, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier(cl, s_mv, s_mv_st, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    float nearp = 10.0f, farp = 100000.0f, fov = 1.0f;
    if (s_exec.cam_valid) cam_planes(s_exec.cam, &nearp, &farp, &fov);
    if (s_exec.delta_valid) for (int i = 0; i < 3; i++) s_cam_pos[i] += s_exec.delta[i];
    ffxDispatchDescFrameGenerationPrepareV2 d = {};
    d.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_V2;
    d.frameID = s_fg_frame; d.flags = 0; d.commandList = cl;
    d.renderSize.width = s_render_w; d.renderSize.height = s_render_h;
    d.jitterOffset.x = g.jsign * s_exec.jx; d.jitterOffset.y = g.jsign * s_exec.jy;
    d.motionVectorScale.x = 1.0f; d.motionVectorScale.y = 1.0f;
    d.frameTimeDelta = s_last_dt; d.reset = s_last_reset != 0;
    d.cameraNear = nearp; d.cameraFar = farp; d.cameraFovAngleVertical = fov; d.viewSpaceToMetersFactor = 0.01f;
    d.depth = ffxApiGetResourceDX12(s_dz, FFX_API_RESOURCE_STATE_COMPUTE_READ);
    d.motionVectors = ffxApiGetResourceDX12(s_mv, FFX_API_RESOURCE_STATE_COMPUTE_READ);
    if (s_exec.cam_valid) {   /* camera axes from the camera matrix rows (right, up, forward), position from its moves */
        const float* m = s_exec.cam;
        const float* rows[3] = { m, m + 4, m + 12 };
        float* outs[3] = { d.cameraRight, d.cameraUp, d.cameraForward };
        for (int k = 0; k < 3; k++) {
            const float l = sqrtf(rows[k][0] * rows[k][0] + rows[k][1] * rows[k][1] + rows[k][2] * rows[k][2]);
            for (int i = 0; i < 3; i++) outs[k][i] = l > 1e-9f ? rows[k][i] / l : 0.0f;
        }
        for (int i = 0; i < 3; i++) d.cameraPosition[i] = s_cam_pos[i];
    }
    r = p_ffxDispatch(&s_fg, &d.header);
    if (r != FFX_API_RETURN_OK) { static int n = 0; if (n < 5) { n++; fprintf(stderr, "[FSR] frame generation prepare failed (%u)%c", (unsigned)r, 10); } }
    { static int n = 0; if (DLSS_UNLIKELY(n == 0)) { n = 1; fprintf(stderr, "[FSR] frame generation running (%s, HUD-less image %s)%c", s_fg_provider, s_hudless_ok ? "yes" : "no", 10); } }
}
} // namespace
#endif

/* FSR_FG=1: right after the port created its swap chain (before it takes the back buffers), replace it with AMD's
 * frame generation swap chain and create the generation context. *swap3 is the port's IDXGISwapChain3 and must be
 * its only reference: AMD's proxy releases it and makes a new swap chain on the same window. Returns 1 when the
 * swap chain was replaced (*swap3 is then the proxy). */
extern "C" int rsx_dlss_wrap_swapchain(void** swap3, ID3D12CommandQueue* queue)
{
    cfg_load();
#ifdef PS3RECOMP_FFX
    if (!g.fg) return 0;
    if (!active_fast()) { fprintf(stderr, "[FSR] frame generation needs DLSS or FSR on (their depth and motion vectors) -- off%c", 10); return 0; }
    if (!swap3 || !*swap3 || !queue || !ffx_load()) return 0;
    IDXGISwapChain3* sc3 = (IDXGISwapChain3*)*swap3;
    IDXGISwapChain4* sc4 = nullptr;
    if (FAILED(sc3->QueryInterface(IID_PPV_ARGS(&sc4))) || !sc4) return 0;
    sc3->Release();   /* sc4 now holds the only reference */
    *swap3 = nullptr;
    ffxCreateContextDescFrameGenerationSwapChainVersionDX12 v = {};
    v.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_VERSION_DX12;
    v.version = FFX_FRAMEGENERATION_SWAPCHAIN_DX12_VERSION;
    ffxCreateContextDescFrameGenerationSwapChainWrapDX12 w = {};
    w.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_WRAP_DX12; w.header.pNext = &v.header;
    w.swapchain = &sc4; w.gameQueue = queue;
    ffxReturnCode_t r = p_ffxCreate(&s_fg_sc, &w.header, nullptr);
    int wrapped = r == FFX_API_RETURN_OK && sc4;
    if (!wrapped) fprintf(stderr, "[FSR] frame generation swap chain failed (%u) -- frame generation off%c", (unsigned)r, 10);
    if (!sc4) return -1;   /* no swap chain left at all */
    IDXGISwapChain3* out = nullptr;
    if (FAILED(sc4->QueryInterface(IID_PPV_ARGS(&out))) || !out) { sc4->Release(); return -1; }
    *swap3 = out;
    if (!wrapped) { sc4->Release(); s_fg_sc = nullptr; return 0; }
    s_fg_swap = sc4;   /* kept for ffxConfigure (one reference) */

    ffxCreateBackendDX12Desc be = {};
    be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12; be.device = s_dev;
    ffxCreateContextDescFrameGenerationVersion fv = {};
    fv.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_VERSION; fv.version = FFX_FRAMEGENERATION_VERSION;
    fv.header.pNext = &be.header;
    ffxCreateContextDescFrameGenerationHudless hl = {};
    hl.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_HUDLESS; hl.hudlessBackBufferFormat = FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM;
    hl.header.pNext = &fv.header;
    ffxCreateContextDescFrameGeneration fd = {};
    fd.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION; fd.header.pNext = &hl.header;
    fd.flags = 0;
    fd.displaySize.width = s_out_w; fd.displaySize.height = s_out_h;
    fd.maxRenderSize.width = s_render_w; fd.maxRenderSize.height = s_render_h;
    fd.backBufferFormat = FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM;
    r = p_ffxCreate(&s_fg, &fd.header, nullptr);
    if (r != FFX_API_RETURN_OK || !s_fg) {
        fprintf(stderr, "[FSR] frame generation context failed (%u) -- the swap chain stays, generation off%c", (unsigned)r, 10);
        s_fg = nullptr;
        return 1;
    }
    ffxQueryGetProviderVersion pv = {};
    pv.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
    if (p_ffxQuery(&s_fg, &pv.header) == FFX_API_RETURN_OK && pv.versionName) s_fg_provider = pv.versionName;
    fprintf(stderr, "[FSR] frame generation ready: provider %s, %ux%u output, render up to %ux%u%c", s_fg_provider, s_out_w, s_out_h,
            s_render_w, s_render_h, 10);
    return 1;
#else
    (void)swap3; (void)queue;
    if (g.fg) fprintf(stderr, "[FSR] FSR_FG=1, but this build has no AMD FSR (no fsr-sdk folder at build time) -- off%c", 10);
    return 0;
#endif
}

extern "C" void rsx_dlss_frame_end(ID3D12GraphicsCommandList* cl, ID3D12Resource* bb, uint32_t w, uint32_t h,
                                   ID3D12Resource* zeta, uint32_t zeta_state)
{
    if (!active_fast() || !cl || !bb || !w || !h) return;
    (void)zeta; (void)zeta_state;   /* the frame-end depth is the HUD's; the snapshot holds the scene */
    if (w != s_out_w || h != s_out_h) {
        static int n = 0; if (n < 3) { n++; fprintf(stderr, "[DLSS] backbuffer %ux%u is not the output size %ux%u -- skipped%c", w, h, s_out_w, s_out_h, 10); }
        return;
    }
    const int ran = dlss_frame(cl, bb);
    if (!ran && upscaling()) upscale_fallback(cl, bb);   /* the backbuffer always gets the frame */
    s_fsnap = 0;
#ifdef PS3RECOMP_FFX
    fg_frame(cl, ran);
#endif
}
