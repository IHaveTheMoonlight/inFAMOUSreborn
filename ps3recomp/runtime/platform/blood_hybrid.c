/*
 * ps3recomp - Native In-Process Pure-Blood Engine Bridge
 *
 * Loads `ps3_blood_bridge.dll` (Windows/Proton) or `libps3_blood_bridge.so`
 * (Linux) directly in-process and calls compiled Pure-Blood machine code with
 * ZERO Winsock TCP sockets, ZERO RPC serialization, and ZERO global lock on
 * hot audio/shader/RTC paths!
 */
#include "ps3emu/blood_hybrid.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
typedef HMODULE bh_lib_t;
#define bh_sym(lib, name) ((void*)GetProcAddress((lib), (name)))
#else
#include <dlfcn.h>
#include <pthread.h>
typedef void* bh_lib_t;
#define bh_sym(lib, name) dlsym((lib), (name))
#endif

static const char* const s_mod_keys[BLOOD_MOD_COUNT] = {
    "nid_db",
    "rsx_vp_shader",
    "rsx_fp_shader",
    "sfo_crypto",
    "fps_overlay_cfg",
    "hle_fs",
    "hle_system",
    "hle_spurs",
    "hle_audio",
    "hle_input",
    "hle_codec_font",
    "syscalls_lv2",
    "rsx_renderer",
    "ppu_spu_cpu"
};

/* Native Blood C-ABI function pointers (from ps3_blood_bridge.h) */
typedef uint32_t (*fn_blood_ver_t)(void);
typedef int32_t  (*fn_blood_thread_t)(void);
typedef int32_t  (*fn_blood_trap_t)(void);
typedef uint32_t (*fn_blood_compute_nid_t)(const uint8_t*, size_t);
typedef int32_t  (*fn_blood_resolve_nid_t)(uint32_t, uint8_t*, size_t);
typedef int32_t  (*fn_blood_sha1_t)(const uint8_t*, size_t, uint8_t*, size_t);
typedef int32_t  (*fn_blood_vp_inputs_t)(const uint8_t*, size_t, uint32_t*, size_t, uint32_t*, size_t);
typedef int32_t  (*fn_blood_vp_hlsl_t)(const uint8_t*, size_t, uint32_t, uint32_t, uint8_t*, size_t);
typedef int32_t  (*fn_blood_fp_hlsl_ex_t)(const uint8_t*, size_t, uint32_t, uint32_t, uint32_t, uint8_t*, size_t, uint32_t*, size_t);
typedef int32_t  (*fn_blood_audio_mix_t)(const uint8_t*, size_t, uint32_t, float, float*, size_t, uint32_t);
typedef void     (*fn_blood_audio_acc_t)(float*, size_t, const float*, size_t);
typedef uint64_t (*fn_blood_audio_clamp_t)(float*, size_t);
typedef int32_t  (*fn_blood_rtc_leap_t)(int32_t);
typedef int32_t  (*fn_blood_rtc_dim_t)(int32_t, int32_t);
typedef int32_t  (*fn_blood_rtc_dow_t)(int32_t, int32_t, int32_t);
typedef uint64_t (*fn_blood_rtc_u2t_t)(int64_t);
typedef int64_t  (*fn_blood_rtc_t2u_t)(uint64_t);
typedef int32_t  (*fn_blood_rtc_t2dt_t)(uint64_t, uint32_t*, size_t);
typedef uint64_t (*fn_blood_rtc_dt2t_t)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
typedef int32_t  (*fn_blood_vfs_norm_t)(const uint8_t*, size_t, const uint8_t*, size_t, const uint8_t*, size_t, uint8_t, uint8_t*, size_t);
typedef uint8_t  (*fn_blood_pad_stick_t)(int32_t, int32_t);
typedef int32_t  (*fn_blood_spurs_ef_match_t)(uint16_t, uint16_t, uint32_t);
typedef uint16_t (*fn_blood_spurs_ef_recv_t)(uint16_t, uint16_t, uint32_t);
typedef int32_t  (*fn_blood_lv2_ef_match_t)(uint64_t, uint64_t, uint32_t);
typedef uint64_t (*fn_blood_lv2_us2ticks_t)(uint64_t);
typedef int32_t  (*fn_blood_png_info_t)(const uint8_t*, size_t, uint32_t*, size_t);
typedef int32_t  (*fn_blood_png_rgba_t)(const uint8_t*, size_t, uint32_t, uint8_t*, size_t, uint32_t*, size_t);
typedef int32_t  (*fn_blood_jpg_info_t)(const uint8_t*, size_t, uint32_t*, size_t);
typedef int32_t  (*fn_blood_jpg_rgba_t)(const uint8_t*, size_t, uint32_t, uint8_t*, size_t, uint32_t*, size_t);
typedef uint32_t (*fn_blood_mod_count_t)(void);
typedef uint64_t (*fn_blood_rsx_hash_rs_t)(const uint32_t*, size_t, uint64_t);
typedef uint32_t (*fn_blood_rsx_topo_cnt_t)(uint32_t, uint32_t, const uint32_t*, size_t);
typedef int32_t  (*fn_blood_rsx_topo_exp_t)(uint32_t, uint32_t, const uint32_t*, size_t, const uint32_t*, size_t, uint32_t*, size_t);
typedef int32_t  (*fn_blood_rsx_part_sz_t)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t*, size_t);
typedef uint32_t (*fn_blood_rsx_sfmt_t)(uint32_t);
typedef uint32_t (*fn_blood_rsx_log2c_t)(uint32_t);
typedef uint32_t (*fn_blood_rsx_swz_off_t)(uint32_t, uint32_t, uint32_t, uint32_t);
typedef int32_t  (*fn_blood_rsx_tlay_t)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t*, size_t);
typedef uint32_t (*fn_blood_rsx_cube_st_t)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
typedef int32_t  (*fn_blood_rsx_tdec_t)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const uint8_t*, size_t, uint8_t*, size_t, uint32_t);
typedef uint32_t (*fn_blood_rsx_vattr_sz_t)(uint32_t, uint32_t);
typedef uint32_t (*fn_blood_rsx_velem_i_t)(uint32_t, uint32_t, uint32_t, uint32_t);
typedef int32_t  (*fn_blood_rsx_vdec_t)(uint32_t, uint32_t, const uint8_t*, size_t, float*, size_t);
typedef uint32_t (*fn_blood_rsx_tpitch_t)(uint32_t);
typedef uint8_t  (*fn_blood_ppu_lflags_t)(uint32_t, uint32_t, uint32_t);
typedef int32_t  (*fn_blood_ppu_fst_t)(uint32_t, uint32_t, uint32_t, uint32_t);
typedef int32_t  (*fn_blood_ppu_fld32_t)(uint32_t, uint32_t);
typedef uint64_t (*fn_blood_ppu_rlwinm_t)(uint32_t, uint32_t, uint32_t, uint32_t);
typedef uint64_t (*fn_blood_ppu_cntlzw_t)(uint32_t);
typedef uint32_t (*fn_blood_spu_mfc_cls_t)(uint32_t);
typedef int32_t  (*fn_blood_spu_ch_mfc_t)(uint32_t);
typedef int32_t  (*fn_blood_spu_shufb_t)(const uint8_t*, size_t, const uint8_t*, size_t, const uint8_t*, size_t, uint8_t*, size_t);

static bh_lib_t               s_dll = NULL;
static fn_blood_ver_t         s_fn_ver = NULL;
static fn_blood_thread_t      s_fn_thread_enter = NULL;
static fn_blood_trap_t        s_fn_last_trap = NULL;
static fn_blood_compute_nid_t s_fn_compute_nid = NULL;
static fn_blood_resolve_nid_t s_fn_resolve_nid = NULL;
static fn_blood_sha1_t        s_fn_sha1 = NULL;
static fn_blood_vp_inputs_t   s_fn_vp_inputs = NULL;
static fn_blood_vp_hlsl_t     s_fn_vp_hlsl = NULL;
static fn_blood_fp_hlsl_ex_t  s_fn_fp_hlsl_ex = NULL;
static fn_blood_audio_mix_t   s_fn_audio_mix = NULL;
static fn_blood_audio_acc_t   s_fn_audio_acc = NULL;
static fn_blood_audio_clamp_t s_fn_audio_clamp = NULL;
static fn_blood_rtc_leap_t    s_fn_rtc_leap = NULL;
static fn_blood_rtc_dim_t     s_fn_rtc_dim = NULL;
static fn_blood_rtc_dow_t     s_fn_rtc_dow = NULL;
static fn_blood_rtc_u2t_t     s_fn_rtc_u2t = NULL;
static fn_blood_rtc_t2u_t     s_fn_rtc_t2u = NULL;
static fn_blood_rtc_t2dt_t    s_fn_rtc_t2dt = NULL;
static fn_blood_rtc_dt2t_t    s_fn_rtc_dt2t = NULL;
static fn_blood_vfs_norm_t    s_fn_vfs_norm = NULL;
static fn_blood_pad_stick_t   s_fn_pad_stick = NULL;
static fn_blood_spurs_ef_match_t s_fn_spurs_ef_match = NULL;
static fn_blood_spurs_ef_recv_t  s_fn_spurs_ef_recv = NULL;
static fn_blood_lv2_ef_match_t   s_fn_lv2_ef_match = NULL;
static fn_blood_lv2_us2ticks_t   s_fn_lv2_us2ticks = NULL;
static fn_blood_png_info_t       s_fn_png_info = NULL;
static fn_blood_png_rgba_t       s_fn_png_rgba = NULL;
static fn_blood_jpg_info_t       s_fn_jpg_info = NULL;
static fn_blood_jpg_rgba_t       s_fn_jpg_rgba = NULL;
static fn_blood_mod_count_t      s_fn_mod_count = NULL;
static fn_blood_rsx_hash_rs_t    s_fn_rsx_hash_rs = NULL;
static fn_blood_rsx_topo_cnt_t   s_fn_rsx_topo_cnt = NULL;
static fn_blood_rsx_topo_exp_t   s_fn_rsx_topo_exp = NULL;
static fn_blood_rsx_part_sz_t    s_fn_rsx_part_sz = NULL;
static fn_blood_rsx_sfmt_t       s_fn_rsx_sfmt = NULL;
static fn_blood_rsx_log2c_t      s_fn_rsx_log2c = NULL;
static fn_blood_rsx_swz_off_t    s_fn_rsx_swz_off = NULL;
static fn_blood_rsx_tlay_t       s_fn_rsx_tlay = NULL;
static fn_blood_rsx_cube_st_t    s_fn_rsx_cube_st = NULL;
static fn_blood_rsx_tdec_t       s_fn_rsx_tdec = NULL;
static fn_blood_rsx_vattr_sz_t   s_fn_rsx_vattr_sz = NULL;
static fn_blood_rsx_velem_i_t    s_fn_rsx_velem_i = NULL;
static fn_blood_rsx_vdec_t       s_fn_rsx_vdec = NULL;
static fn_blood_rsx_tpitch_t     s_fn_rsx_tpitch = NULL;
static fn_blood_ppu_lflags_t     s_fn_ppu_lflags = NULL;
static fn_blood_ppu_fst_t        s_fn_ppu_fst = NULL;
static fn_blood_ppu_fld32_t      s_fn_ppu_fld32 = NULL;
static fn_blood_ppu_rlwinm_t     s_fn_ppu_rlwinm = NULL;
static fn_blood_ppu_cntlzw_t     s_fn_ppu_cntlzw = NULL;
static fn_blood_spu_mfc_cls_t    s_fn_spu_mfc_cls = NULL;
static fn_blood_spu_ch_mfc_t     s_fn_spu_ch_mfc = NULL;
static fn_blood_spu_shufb_t      s_fn_spu_shufb = NULL;

static volatile int s_inited = 0;
static int s_loaded = 0;
static int s_mod_on[BLOOD_MOD_COUNT];
static u32 s_total_blood_ui_mods = 0;
static u32 s_total_ui_mods = 18;

static volatile unsigned long long s_calls_total = 0;
static volatile unsigned long long s_calls_fs = 0;
static volatile unsigned long long s_calls_input = 0;
static volatile unsigned long long s_calls_spurs = 0;
static volatile unsigned long long s_calls_lv2 = 0;
static volatile unsigned long long s_calls_codec = 0;
static volatile unsigned long long s_calls_rsx = 0;
static volatile unsigned long long s_calls_cpu = 0;
static volatile unsigned long long s_calls_vp = 0;
static volatile unsigned long long s_calls_fp = 0;
static volatile unsigned long long s_calls_nid = 0;
static volatile unsigned long long s_calls_audio = 0;
static volatile unsigned long long s_calls_rtc = 0;
static volatile unsigned long long s_fallbacks = 0;

/* Lock-free per-thread Blood runtime registration (called once per foreign thread) */
static _Thread_local int s_tls_blood_ready = 0;

static inline void bh_ensure_thread(void) {
    if (__builtin_expect(!s_tls_blood_ready, 0)) {
        s_tls_blood_ready = 1;
        if (s_fn_thread_enter) (void)s_fn_thread_enter();
    }
}

#ifdef _WIN32
static CRITICAL_SECTION s_init_lock;
static volatile LONG s_init_lock_state = 0;
static void bh_init_lock(void) {
    if (s_init_lock_state != 2) {
        if (InterlockedCompareExchange(&s_init_lock_state, 1, 0) == 0) {
            InitializeCriticalSection(&s_init_lock);
            s_init_lock_state = 2;
        } else {
            while (s_init_lock_state != 2) Sleep(0);
        }
    }
    EnterCriticalSection(&s_init_lock);
}
static void bh_init_unlock(void) { LeaveCriticalSection(&s_init_lock); }
#else
static pthread_mutex_t s_init_lock = PTHREAD_MUTEX_INITIALIZER;
static void bh_init_lock(void) { pthread_mutex_lock(&s_init_lock); }
static void bh_init_unlock(void) { pthread_mutex_unlock(&s_init_lock); }
#endif

static u32 read_le32(const u8* p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

static void parse_modules_env(const char* env_list) {
    if (!env_list || !*env_list) return;
    for (int i = 0; i < BLOOD_MOD_COUNT; i++) s_mod_on[i] = 0;
    const char* p = env_list;
    while (*p) {
        const char* c = strchr(p, ',');
        size_t len = c ? (size_t)(c - p) : strlen(p);
        for (int i = 0; i < BLOOD_MOD_COUNT; i++) {
            if (strlen(s_mod_keys[i]) == len && memcmp(p, s_mod_keys[i], len) == 0) {
                s_mod_on[i] = 1;
            }
        }
        if (!c) break;
        p = c + 1;
    }
}

static void load_modules_ini_file(const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof line, f)) {
        if (line[0] == ';' || line[0] == '#' || line[0] == '[') continue;
        char* eq = strchr(line, '=');
        if (!eq) continue;
        *eq = 0;
        char* k = line;
        char* v = eq + 1;
        v[strcspn(v, "\r\n \t")] = 0;
        while (*k == ' ' || *k == '\t') k++;
        for (int i = 0; i < BLOOD_MOD_COUNT; i++) {
            if (strcmp(k, s_mod_keys[i]) == 0) {
                s_mod_on[i] = (strcmp(v, "blood") == 0) ? 1 : 0;
            }
        }
    }
    fclose(f);
}

static bh_lib_t bh_load_native_dll(void) {
#ifdef _WIN32
    bh_lib_t lib = LoadLibraryA("ps3_blood_bridge.dll");
    if (lib) return lib;
    char exe_path[MAX_PATH];
    DWORD n = GetModuleFileNameA(NULL, exe_path, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        char* slash = strrchr(exe_path, '\\');
        if (!slash) slash = strrchr(exe_path, '/');
        if (slash) {
            *(slash + 1) = '\0';
            char full[MAX_PATH + 64];
            snprintf(full, sizeof full, "%sps3_blood_bridge.dll", exe_path);
            lib = LoadLibraryA(full);
            if (lib) return lib;
        }
    }
    return NULL;
#else
    bh_lib_t lib = dlopen("./libps3_blood_bridge.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = dlopen("libps3_blood_bridge.so", RTLD_NOW | RTLD_LOCAL);
    return lib;
#endif
}

void blood_hybrid_init(void) {
    if (s_inited) return;
    bh_init_lock();
    if (s_inited) { bh_init_unlock(); return; }

    /* Defaults matching blood_modules.blood (all Ready native Blood modules ON) */
    for (int i = 0; i < BLOOD_MOD_COUNT; i++) s_mod_on[i] = 0;
    s_mod_on[BLOOD_MOD_NID_DB]        = 1;
    s_mod_on[BLOOD_MOD_RSX_VP_SHADER] = 1;
    s_mod_on[BLOOD_MOD_RSX_FP_SHADER] = 1;
    s_mod_on[BLOOD_MOD_SFO_CRYPTO]    = 1;
    s_mod_on[BLOOD_MOD_FPS_OVERLAY]   = 1;
    s_mod_on[BLOOD_MOD_HLE_FS]        = 1;
    s_mod_on[BLOOD_MOD_HLE_SYSTEM]    = 1;
    s_mod_on[BLOOD_MOD_HLE_SPURS]     = 1;
    s_mod_on[BLOOD_MOD_HLE_AUDIO]     = 1;
    s_mod_on[BLOOD_MOD_HLE_INPUT]     = 1;
    s_mod_on[BLOOD_MOD_HLE_CODEC]     = 1;
    s_mod_on[BLOOD_MOD_SYSCALLS]      = 1;
    s_mod_on[BLOOD_MOD_RSX_RENDERER]  = 1;
    s_mod_on[BLOOD_MOD_PPU_SPU_CPU]   = 1;

    const char* ini_env = getenv("BLOOD_MODULES_INI");
    if (ini_env && *ini_env) load_modules_ini_file(ini_env);
    else {
        load_modules_ini_file("blood_modules.ini");
        load_modules_ini_file("..\\..\\blood_modules.ini");
    }
    const char* env_list = getenv("BLOOD_MODULES");
    if (env_list && *env_list) parse_modules_env(env_list);

    s_dll = bh_load_native_dll();
    if (s_dll) {
        s_fn_ver          = (fn_blood_ver_t)bh_sym(s_dll, "blood_bridge_version");
        s_fn_thread_enter = (fn_blood_thread_t)bh_sym(s_dll, "blood_thread_enter");
        s_fn_last_trap    = (fn_blood_trap_t)bh_sym(s_dll, "blood_last_trap_code");
        s_fn_compute_nid  = (fn_blood_compute_nid_t)bh_sym(s_dll, "blood_compute_ps3_nid");
        s_fn_resolve_nid  = (fn_blood_resolve_nid_t)bh_sym(s_dll, "blood_resolve_nid_name");
        s_fn_sha1         = (fn_blood_sha1_t)bh_sym(s_dll, "blood_sha1_hash");
        s_fn_vp_inputs    = (fn_blood_vp_inputs_t)bh_sym(s_dll, "blood_rsx_vp_analyze_inputs");
        s_fn_vp_hlsl      = (fn_blood_vp_hlsl_t)bh_sym(s_dll, "blood_rsx_vp_decompile_hlsl");
        s_fn_fp_hlsl_ex   = (fn_blood_fp_hlsl_ex_t)bh_sym(s_dll, "blood_rsx_fp_decompile_hlsl_ex");
        s_fn_audio_mix    = (fn_blood_audio_mix_t)bh_sym(s_dll, "blood_audio_mix_port_be_f32");
        s_fn_audio_acc    = (fn_blood_audio_acc_t)bh_sym(s_dll, "blood_audio_accumulate_f32x4");
        s_fn_audio_clamp  = (fn_blood_audio_clamp_t)bh_sym(s_dll, "blood_audio_clamp_f32x4");
        s_fn_rtc_leap     = (fn_blood_rtc_leap_t)bh_sym(s_dll, "blood_rtc_is_leap_year");
        s_fn_rtc_dim      = (fn_blood_rtc_dim_t)bh_sym(s_dll, "blood_rtc_get_days_in_month");
        s_fn_rtc_dow      = (fn_blood_rtc_dow_t)bh_sym(s_dll, "blood_rtc_get_day_of_week");
        s_fn_rtc_u2t      = (fn_blood_rtc_u2t_t)bh_sym(s_dll, "blood_rtc_unix_to_tick");
        s_fn_rtc_t2u      = (fn_blood_rtc_t2u_t)bh_sym(s_dll, "blood_rtc_tick_to_unix");
        s_fn_rtc_t2dt     = (fn_blood_rtc_t2dt_t)bh_sym(s_dll, "blood_rtc_tick_to_datetime");
        s_fn_rtc_dt2t     = (fn_blood_rtc_dt2t_t)bh_sym(s_dll, "blood_rtc_datetime_to_tick");
        s_fn_vfs_norm     = (fn_blood_vfs_norm_t)bh_sym(s_dll, "blood_vfs_join_normalize_path");
        s_fn_pad_stick    = (fn_blood_pad_stick_t)bh_sym(s_dll, "blood_pad_stick_to_u8");
        s_fn_spurs_ef_match = (fn_blood_spurs_ef_match_t)bh_sym(s_dll, "blood_spurs_event_flag_match");
        s_fn_spurs_ef_recv  = (fn_blood_spurs_ef_recv_t)bh_sym(s_dll, "blood_spurs_event_flag_received");
        s_fn_lv2_ef_match   = (fn_blood_lv2_ef_match_t)bh_sym(s_dll, "blood_lv2_event_flag_match");
        s_fn_lv2_us2ticks   = (fn_blood_lv2_us2ticks_t)bh_sym(s_dll, "blood_lv2_timebase_us_to_ticks");
        s_fn_png_info       = (fn_blood_png_info_t)bh_sym(s_dll, "blood_png_decode_info");
        s_fn_png_rgba       = (fn_blood_png_rgba_t)bh_sym(s_dll, "blood_png_decode_rgba");
        s_fn_jpg_info       = (fn_blood_jpg_info_t)bh_sym(s_dll, "blood_jpg_decode_info");
        s_fn_jpg_rgba       = (fn_blood_jpg_rgba_t)bh_sym(s_dll, "blood_jpg_decode_rgba");
        s_fn_mod_count      = (fn_blood_mod_count_t)bh_sym(s_dll, "blood_bridge_module_count");
        s_fn_rsx_hash_rs    = (fn_blood_rsx_hash_rs_t)bh_sym(s_dll, "blood_rsx_hash_render_state");
        s_fn_rsx_topo_cnt   = (fn_blood_rsx_topo_cnt_t)bh_sym(s_dll, "blood_rsx_topology_index_count");
        s_fn_rsx_topo_exp   = (fn_blood_rsx_topo_exp_t)bh_sym(s_dll, "blood_rsx_expand_topology_indices");
        s_fn_rsx_part_sz    = (fn_blood_rsx_part_sz_t)bh_sym(s_dll, "blood_rsx_particle_size");
        s_fn_rsx_sfmt       = (fn_blood_rsx_sfmt_t)bh_sym(s_dll, "blood_rsx_surface_format_from_rsx");
        s_fn_rsx_log2c      = (fn_blood_rsx_log2c_t)bh_sym(s_dll, "blood_rsx_log2_ceil");
        s_fn_rsx_swz_off    = (fn_blood_rsx_swz_off_t)bh_sym(s_dll, "blood_rsx_swizzle_offset");
        s_fn_rsx_tlay       = (fn_blood_rsx_tlay_t)bh_sym(s_dll, "blood_rsx_texture_layout_pitched");
        s_fn_rsx_cube_st    = (fn_blood_rsx_cube_st_t)bh_sym(s_dll, "blood_rsx_texture_cube_face_stride");
        s_fn_rsx_tdec       = (fn_blood_rsx_tdec_t)bh_sym(s_dll, "blood_rsx_texture_decode");
        s_fn_rsx_vattr_sz   = (fn_blood_rsx_vattr_sz_t)bh_sym(s_dll, "blood_rsx_vertex_attrib_size");
        s_fn_rsx_velem_i    = (fn_blood_rsx_velem_i_t)bh_sym(s_dll, "blood_rsx_vertex_element_index");
        s_fn_rsx_vdec       = (fn_blood_rsx_vdec_t)bh_sym(s_dll, "blood_rsx_vertex_decode_element");
        s_fn_rsx_tpitch     = (fn_blood_rsx_tpitch_t)bh_sym(s_dll, "blood_rsx_get_tiled_pitch_size");
        s_fn_ppu_lflags     = (fn_blood_ppu_lflags_t)bh_sym(s_dll, "blood_ppu_mem_line_flags");
        s_fn_ppu_fst        = (fn_blood_ppu_fst_t)bh_sym(s_dll, "blood_ppu_mem_is_fast_store");
        s_fn_ppu_fld32      = (fn_blood_ppu_fld32_t)bh_sym(s_dll, "blood_ppu_mem_is_fast_load32");
        s_fn_ppu_rlwinm     = (fn_blood_ppu_rlwinm_t)bh_sym(s_dll, "blood_ppu_rlwinm");
        s_fn_ppu_cntlzw     = (fn_blood_ppu_cntlzw_t)bh_sym(s_dll, "blood_ppu_cntlzw");
        s_fn_spu_mfc_cls    = (fn_blood_spu_mfc_cls_t)bh_sym(s_dll, "blood_spu_mfc_classify");
        s_fn_spu_ch_mfc     = (fn_blood_spu_ch_mfc_t)bh_sym(s_dll, "blood_spu_channel_is_mfc");
        s_fn_spu_shufb      = (fn_blood_spu_shufb_t)bh_sym(s_dll, "blood_spu_shufb");
        if (s_fn_ver) {
            bh_ensure_thread();
            uint32_t ver = s_fn_ver();
            s_loaded = (ver >= 1u);
        }
    }

    /* Count host-side Blood modules (launcher, desktop, settings, doctor) + active runtime modules */
    u32 cnt = 4;
    for (int i = 0; i < BLOOD_MOD_COUNT; i++) if (s_mod_on[i]) cnt++;
    s_total_blood_ui_mods = cnt;

    if (s_loaded) {
        fprintf(stderr, "[BLOOD-NATIVE] Loaded ps3_blood_bridge.dll in-process (v%u, ZERO TCP shims, %u/%u modules in Pure Blood)\n",
                s_fn_ver ? s_fn_ver() : 0u, s_total_blood_ui_mods, s_total_ui_mods);
    } else {
#ifdef _WIN32
        fprintf(stderr, "[BLOOD-NATIVE] ps3_blood_bridge.dll not found (err=%lu) -> Legacy fallback\n",
                (unsigned long)GetLastError());
#else
        fprintf(stderr, "[BLOOD-NATIVE] ps3_blood_bridge.dll not found -> Legacy fallback\n");
#endif
    }

    s_inited = 1;
    bh_init_unlock();
}

void blood_hybrid_shutdown(void) {
    if (s_loaded) {
        fprintf(stderr, "[BLOOD-NATIVE] Summary: total=%llu (VP=%llu FP=%llu NID=%llu AUD=%llu RTC=%llu FS=%llu PAD=%llu SPURS=%llu LV2=%llu CODEC=%llu RSX=%llu CPU=%llu fallbacks=%llu)\n",
                s_calls_total, s_calls_vp, s_calls_fp, s_calls_nid, s_calls_audio, s_calls_rtc, s_calls_fs, s_calls_input, s_calls_spurs, s_calls_lv2, s_calls_codec, s_calls_rsx, s_calls_cpu, s_fallbacks);
    }
}

int blood_hybrid_enabled(blood_module_id mod) {
    if (__builtin_expect(!s_inited, 0)) blood_hybrid_init();
    if (mod < 0 || mod >= BLOOD_MOD_COUNT) return 0;
    return s_loaded && s_mod_on[mod];
}

int blood_hybrid_connected(void) {
    if (__builtin_expect(!s_inited, 0)) blood_hybrid_init();
    return s_loaded;
}

int blood_hybrid_hud_badge(char* out, size_t out_cap) {
    if (!out || out_cap < 16) return 0;
    if (__builtin_expect(!s_inited, 0)) blood_hybrid_init();
    if (!s_loaded) {
        snprintf(out, out_cap, "HYBRID (LEGACY)");
        return 1;
    }
    snprintf(out, out_cap, "BLOOD %u/%u NATIVE | VP:%llu FP:%llu AUD:%llu",
             s_total_blood_ui_mods, s_total_ui_mods, s_calls_vp, s_calls_fp, s_calls_audio);
    return 1;
}

int blood_hybrid_resolve_nid(u32 nid, char* out_name, size_t out_cap) {
    if (!blood_hybrid_enabled(BLOOD_MOD_NID_DB) || !s_fn_resolve_nid || !out_name || out_cap < 2) return 0;
    bh_ensure_thread();
    int32_t n = s_fn_resolve_nid(nid, (uint8_t*)out_name, out_cap);
    if (n <= 0) return 0;
    s_calls_total++;
    s_calls_nid++;
    return 1;
}

int blood_hybrid_compute_nid(const char* name, u32* out_nid) {
    if (!blood_hybrid_enabled(BLOOD_MOD_SFO_CRYPTO) || !s_fn_compute_nid || !name || !out_nid) return 0;
    bh_ensure_thread();
    size_t len = strlen(name);
    if (len == 0) return 0;
    uint32_t nid = s_fn_compute_nid((const uint8_t*)name, len);
    if (s_fn_last_trap && s_fn_last_trap() != 0) return 0;
    *out_nid = nid;
    s_calls_total++;
    return 1;
}

int blood_hybrid_sha1(const u8* data, u32 len, u8 out20[20]) {
    if (!blood_hybrid_enabled(BLOOD_MOD_SFO_CRYPTO) || !s_fn_sha1 || !data || !out20) return 0;
    bh_ensure_thread();
    int32_t n = s_fn_sha1(data, (size_t)len, out20, 20u);
    if (n != 20) return 0;
    s_calls_total++;
    return 1;
}

static u64 bh_fnv1a64(const u8* p, u32 n) {
    u64 h = 14695981039346656037ULL;
    for (u32 i = 0; i < n; i++) {
        h ^= (u64)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static u32 bh_vp_ucode_bytes(const u8* ucode, u32 max_bytes) {
    u32 send_bytes = 0;
    for (u32 off = 0; off + 16u <= max_bytes && off < 16384u; off += 16u) {
        u32 d3 = read_le32(ucode + off + 12u);
        send_bytes = off + 16u;
        if (d3 & 1u) break;
    }
    return send_bytes;
}

typedef struct {
    u64 hash;
    u32 len;
    u32 input_mask;
    int instrs;
    int exact;
} BhVpInputsCache;

static BhVpInputsCache s_vp_in_cache[256];

int blood_hybrid_vp_analyze_inputs(const u8* ucode, u32 max_bytes,
                                   u32* out_input_mask, int* out_exact) {
    if (!blood_hybrid_enabled(BLOOD_MOD_RSX_VP_SHADER) || !s_fn_vp_inputs || !ucode || max_bytes < 16) return -1;
    u32 send_bytes = bh_vp_ucode_bytes(ucode, max_bytes);
    if (send_bytes < 16u) return -1;

    u64 h = bh_fnv1a64(ucode, send_bytes);
    u32 slot = (u32)((h ^ (h >> 32)) & 255u);
    if (s_vp_in_cache[slot].instrs > 0 &&
        s_vp_in_cache[slot].hash == h &&
        s_vp_in_cache[slot].len == send_bytes) {
        if (out_input_mask) *out_input_mask = s_vp_in_cache[slot].input_mask;
        if (out_exact) *out_exact = s_vp_in_cache[slot].exact;
        return s_vp_in_cache[slot].instrs;
    }

    bh_ensure_thread();
    uint32_t mask = 0, exact = 0;
    int32_t instrs = s_fn_vp_inputs(ucode, (size_t)send_bytes, &mask, 1u, &exact, 1u);
    if (instrs <= 0) return -1;
    s_vp_in_cache[slot].hash = h;
    s_vp_in_cache[slot].len = send_bytes;
    s_vp_in_cache[slot].input_mask = mask;
    s_vp_in_cache[slot].instrs = (int)instrs;
    s_vp_in_cache[slot].exact = (int)exact;
    if (out_input_mask) *out_input_mask = mask;
    if (out_exact) *out_exact = (int)exact;
    s_calls_total++;
    return (int)instrs;
}

int blood_hybrid_vp_decompile(const u8* ucode, u32 max_bytes,
                              u32 vtex_mask, u32 branch_base,
                              char* out, u32 out_size) {
    if (!blood_hybrid_enabled(BLOOD_MOD_RSX_VP_SHADER) || !s_fn_vp_hlsl ||
        !ucode || !out || out_size < 64 || max_bytes < 16)
        return -1;
    u32 send_bytes = bh_vp_ucode_bytes(ucode, max_bytes);
    if (send_bytes < 16u) return -1;

    bh_ensure_thread();
    int32_t instrs = s_fn_vp_hlsl(ucode, (size_t)send_bytes, vtex_mask, branch_base,
                                  (uint8_t*)out, (size_t)out_size);
    if (instrs <= 0) return -1;
    s_calls_total++;
    s_calls_vp++;
    return (int)instrs;
}

static u32 bh_fp_ucode_bytes(const u8* ucode, u32 max_bytes) {
    u32 cap = max_bytes > 8192u ? 8192u : max_bytes;
    u32 off = 0;
    while (off + 16u <= cap) {
        u32 w0 = ((u32)ucode[off + 2] << 24) | ((u32)ucode[off + 3] << 16) |
                 ((u32)ucode[off + 0] << 8)  |  (u32)ucode[off + 1];
        u32 w1 = ((u32)ucode[off + 6] << 24) | ((u32)ucode[off + 7] << 16) |
                 ((u32)ucode[off + 4] << 8)  |  (u32)ucode[off + 5];
        u32 w2 = ((u32)ucode[off + 10] << 24) | ((u32)ucode[off + 11] << 16) |
                 ((u32)ucode[off + 8]  << 8)  |  (u32)ucode[off + 9];
        u32 w3 = ((u32)ucode[off + 14] << 24) | ((u32)ucode[off + 15] << 16) |
                 ((u32)ucode[off + 12] << 8)  |  (u32)ucode[off + 13];
        off += 16u;
        if (((w1 & 3u) == 2u) || ((w2 & 3u) == 2u) || ((w3 & 3u) == 2u)) {
            if (off + 16u > cap) break;
            off += 16u;
        }
        if (w0 & 1u) break;
    }
    return off >= 16u ? off : cap;
}

int blood_hybrid_fp_decompile(const u8* ucode, u32 max_bytes,
                              u32 ctrl, u32 tex_cube_mask, int buffered,
                              char* out, u32 out_size, u32* out_const_count) {
    if (!blood_hybrid_enabled(BLOOD_MOD_RSX_FP_SHADER) || !s_fn_fp_hlsl_ex ||
        !ucode || !out || out_size < 64 || max_bytes < 16)
        return -1;
    u32 send_bytes = bh_fp_ucode_bytes(ucode, max_bytes);
    uint32_t kcount = 0;

    bh_ensure_thread();
    int32_t instrs = s_fn_fp_hlsl_ex(ucode, (size_t)send_bytes, ctrl,
                                     tex_cube_mask & 0xFFFFu, buffered ? 1u : 0u,
                                     (uint8_t*)out, (size_t)out_size, &kcount, 1u);
    if (instrs <= 0) return -1;
    if (out_const_count) *out_const_count = kcount;
    s_calls_total++;
    s_calls_fp++;
    return (int)instrs;
}

/* --- Native Blood HLE Audio SIMD Mixer (lock-free, zero alloc) --- */

int blood_hybrid_audio_mix_port_be_f32(const float* src_be, u32 nch, float level,
                                       float* dst_stereo, u32 nsamples) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_AUDIO) || !s_fn_audio_mix || !src_be || !dst_stereo)
        return 0;
    bh_ensure_thread();
    int32_t r = s_fn_audio_mix((const uint8_t*)src_be, (size_t)nsamples * (size_t)nch * 4u,
                               nch, level, dst_stereo, (size_t)nsamples * 2u, nsamples);
    if (r <= 0) return 0;
    s_calls_total++;
    s_calls_audio++;
    return 1;
}

int blood_hybrid_audio_accumulate_f32x4(float* acc, const float* src, u32 count) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_AUDIO) || !s_fn_audio_acc || !acc || !src)
        return 0;
    bh_ensure_thread();
    s_fn_audio_acc(acc, (size_t)count, src, (size_t)count);
    return 1;
}

int blood_hybrid_audio_clamp_f32x4(float* buf, u32 count) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_AUDIO) || !s_fn_audio_clamp || !buf)
        return 0;
    bh_ensure_thread();
    (void)s_fn_audio_clamp(buf, (size_t)count);
    return 1;
}

/* --- Native Blood HLE System RTC (lock-free, zero alloc) --- */

int blood_hybrid_rtc_is_leap_year(int year, int* out_leap) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_SYSTEM) || !s_fn_rtc_leap || !out_leap) return 0;
    bh_ensure_thread();
    *out_leap = (int)s_fn_rtc_leap((int32_t)year);
    s_calls_total++;
    s_calls_rtc++;
    return 1;
}

int blood_hybrid_rtc_get_days_in_month(int year, int month, int* out_days) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_SYSTEM) || !s_fn_rtc_dim || !out_days) return 0;
    bh_ensure_thread();
    *out_days = (int)s_fn_rtc_dim((int32_t)year, (int32_t)month);
    s_calls_total++;
    s_calls_rtc++;
    return 1;
}

int blood_hybrid_rtc_get_day_of_week(int year, int month, int day, int* out_dow) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_SYSTEM) || !s_fn_rtc_dow || !out_dow) return 0;
    bh_ensure_thread();
    *out_dow = (int)s_fn_rtc_dow((int32_t)year, (int32_t)month, (int32_t)day);
    s_calls_total++;
    s_calls_rtc++;
    return 1;
}

int blood_hybrid_rtc_unix_to_tick(s64 unix_sec, u64* out_tick) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_SYSTEM) || !s_fn_rtc_u2t || !out_tick) return 0;
    bh_ensure_thread();
    *out_tick = (u64)s_fn_rtc_u2t((int64_t)unix_sec);
    s_calls_total++;
    s_calls_rtc++;
    return 1;
}

int blood_hybrid_rtc_tick_to_unix(u64 tick, s64* out_unix) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_SYSTEM) || !s_fn_rtc_t2u || !out_unix) return 0;
    bh_ensure_thread();
    *out_unix = (s64)s_fn_rtc_t2u((uint64_t)tick);
    s_calls_total++;
    s_calls_rtc++;
    return 1;
}

int blood_hybrid_rtc_tick_to_datetime(u64 tick, u16* y, u16* mo, u16* d,
                                      u16* h, u16* mi, u16* s, u32* us) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_SYSTEM) || !s_fn_rtc_t2dt) return 0;
    bh_ensure_thread();
    uint32_t f[7] = {0};
    if (s_fn_rtc_t2dt((uint64_t)tick, f, 7u) != 0) return 0;
    if (y)  *y  = (u16)f[0];
    if (mo) *mo = (u16)f[1];
    if (d)  *d  = (u16)f[2];
    if (h)  *h  = (u16)f[3];
    if (mi) *mi = (u16)f[4];
    if (s)  *s  = (u16)f[5];
    if (us) *us = (u32)f[6];
    s_calls_total++;
    s_calls_rtc++;
    return 1;
}

int blood_hybrid_rtc_datetime_to_tick(u16 y, u16 mo, u16 d, u16 h, u16 mi,
                                      u16 s, u32 us, u64* out_tick) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_SYSTEM) || !s_fn_rtc_dt2t || !out_tick) return 0;
    bh_ensure_thread();
    *out_tick = (u64)s_fn_rtc_dt2t(y, mo, d, h, mi, s, us);
    s_calls_total++;
    s_calls_rtc++;
    return 1;
}

int blood_hybrid_vfs_join_normalize_path(const char* root, const char* host_rel,
                                         const char* rem, char sep,
                                         char* out_buf, size_t out_cap) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_FS) || !s_fn_vfs_norm || !root || !host_rel || !rem || !out_buf || out_cap == 0)
        return 0;
    bh_ensure_thread();
    int32_t rc = s_fn_vfs_norm((const uint8_t*)root, strlen(root),
                               (const uint8_t*)host_rel, strlen(host_rel),
                               (const uint8_t*)rem, strlen(rem),
                               (uint8_t)sep, (uint8_t*)out_buf, out_cap);
    if (rc < 0) return 0;
    s_calls_total++;
    s_calls_fs++;
    return 1;
}

int blood_hybrid_pad_stick_to_u8(int raw, int deadzone, u8* out_u8) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_INPUT) || !s_fn_pad_stick || !out_u8) return 0;
    bh_ensure_thread();
    *out_u8 = s_fn_pad_stick((int32_t)raw, (int32_t)deadzone);
    s_calls_total++;
    s_calls_input++;
    return 1;
}

int blood_hybrid_spurs_eflag_match(u16 current, u16 pattern, u32 mode, int* out_match) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_SPURS) || !s_fn_spurs_ef_match || !out_match) return 0;
    bh_ensure_thread();
    *out_match = (int)s_fn_spurs_ef_match((uint16_t)current, (uint16_t)pattern, (uint32_t)mode);
    s_calls_total++;
    s_calls_spurs++;
    return 1;
}

int blood_hybrid_spurs_eflag_received(u16 current, u16 pattern, u32 mode, u16* out_recv) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_SPURS) || !s_fn_spurs_ef_recv || !out_recv) return 0;
    bh_ensure_thread();
    *out_recv = (u16)s_fn_spurs_ef_recv((uint16_t)current, (uint16_t)pattern, (uint32_t)mode);
    s_calls_total++;
    s_calls_spurs++;
    return 1;
}

int blood_hybrid_lv2_eflag_match(u64 pattern, u64 bitpat, u32 mode, int* out_match) {
    if (!blood_hybrid_enabled(BLOOD_MOD_SYSCALLS) || !s_fn_lv2_ef_match || !out_match) return 0;
    bh_ensure_thread();
    *out_match = (int)s_fn_lv2_ef_match((uint64_t)pattern, (uint64_t)bitpat, (uint32_t)mode);
    s_calls_total++;
    s_calls_lv2++;
    return 1;
}

int blood_hybrid_lv2_us_to_ticks(u64 usec, u64* out_ticks) {
    if (!blood_hybrid_enabled(BLOOD_MOD_SYSCALLS) || !s_fn_lv2_us2ticks || !out_ticks) return 0;
    bh_ensure_thread();
    *out_ticks = (u64)s_fn_lv2_us2ticks((uint64_t)usec);
    s_calls_total++;
    s_calls_lv2++;
    return 1;
}

int blood_hybrid_png_decode_info(const u8* data, u32 len, u32* w, u32* h,
                                 u32* color_type, u32* bit_depth) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_CODEC) || !s_fn_png_info || !data || len < 24u)
        return 0;
    bh_ensure_thread();
    uint32_t whcb[4] = {0};
    if (s_fn_png_info(data, (size_t)len, whcb, 4u) != 0) return 0;
    if (w) *w = whcb[0];
    if (h) *h = whcb[1];
    if (color_type) *color_type = whcb[2];
    if (bit_depth) *bit_depth = whcb[3];
    s_calls_total++;
    s_calls_codec++;
    return 1;
}

int blood_hybrid_png_decode_rgba(const u8* data, u32 len, u32 desired_channels,
                                 u8* out_pixels, u32 out_cap, u32* w, u32* h) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_CODEC) || !s_fn_png_rgba || !data || !out_pixels || !out_cap)
        return 0;
    bh_ensure_thread();
    uint32_t wh[2] = {0};
    int32_t rc = s_fn_png_rgba(data, (size_t)len, desired_channels, out_pixels, (size_t)out_cap, wh, 2u);
    if (rc <= 0) return 0;
    if (w) *w = wh[0];
    if (h) *h = wh[1];
    s_calls_total++;
    s_calls_codec++;
    return 1;
}

int blood_hybrid_jpg_decode_info(const u8* data, u32 len, u32* w, u32* h, u32* comps) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_CODEC) || !s_fn_jpg_info || !data || len < 4u)
        return 0;
    bh_ensure_thread();
    uint32_t whc[3] = {0};
    if (s_fn_jpg_info(data, (size_t)len, whc, 3u) != 0) return 0;
    if (w) *w = whc[0];
    if (h) *h = whc[1];
    if (comps) *comps = whc[2];
    s_calls_total++;
    s_calls_codec++;
    return 1;
}

int blood_hybrid_jpg_decode_rgba(const u8* data, u32 len, u32 desired_channels,
                                 u8* out_pixels, u32 out_cap, u32* w, u32* h) {
    if (!blood_hybrid_enabled(BLOOD_MOD_HLE_CODEC) || !s_fn_jpg_rgba || !data || !out_pixels || !out_cap)
        return 0;
    bh_ensure_thread();
    uint32_t wh[2] = {0};
    int32_t rc = s_fn_jpg_rgba(data, (size_t)len, desired_channels, out_pixels, (size_t)out_cap, wh, 2u);
    if (rc <= 0) return 0;
    if (w) *w = wh[0];
    if (h) *h = wh[1];
    s_calls_total++;
    s_calls_codec++;
    return 1;
}

u32 blood_hybrid_bridge_module_count(void) {
    if (__builtin_expect(!s_inited, 0)) blood_hybrid_init();
    if (!s_loaded || !s_fn_mod_count) return s_total_blood_ui_mods;
    bh_ensure_thread();
    return (u32)s_fn_mod_count();
}

int blood_hybrid_rsx_hash_render_state(const u32 fields29[29], u64 seed, u64* out_hash) {
    if (!blood_hybrid_enabled(BLOOD_MOD_RSX_RENDERER) || !s_fn_rsx_hash_rs || !fields29 || !out_hash) return 0;
    bh_ensure_thread();
    *out_hash = (u64)s_fn_rsx_hash_rs(fields29, 29u, (uint64_t)seed);
    s_calls_total++; s_calls_rsx++;
    return 1;
}

int blood_hybrid_rsx_topology_index_count(u32 primitive, u32 source_refs,
                                          const u32* cuts, u32 cut_count, u32* out_count) {
    static const uint32_t k_dummy = 0;
    if (!blood_hybrid_enabled(BLOOD_MOD_RSX_RENDERER) || !s_fn_rsx_topo_cnt || !out_count) return 0;
    bh_ensure_thread();
    *out_count = (u32)s_fn_rsx_topo_cnt(primitive, source_refs, cuts ? cuts : &k_dummy, cuts ? (size_t)cut_count : 0u);
    s_calls_total++; s_calls_rsx++;
    return 1;
}

int blood_hybrid_rsx_expand_topology_indices(u32 primitive, u32 source_refs,
                                             const u32* cuts, u32 cut_count,
                                             const u32* occ_to_unique, u32 occ_len,
                                             u32* out_indices, u32 out_cap, int* out_written) {
    static const uint32_t k_dummy = 0;
    if (!blood_hybrid_enabled(BLOOD_MOD_RSX_RENDERER) || !s_fn_rsx_topo_exp || !out_indices) return 0;
    bh_ensure_thread();
    int32_t n = s_fn_rsx_topo_exp(primitive, source_refs,
                                  cuts ? cuts : &k_dummy, cuts ? (size_t)cut_count : 0u,
                                  occ_to_unique ? occ_to_unique : &k_dummy, occ_to_unique ? (size_t)occ_len : 0u,
                                  out_indices, (size_t)out_cap);
    if (n < 0) return 0;
    if (out_written) *out_written = (int)n;
    s_calls_total++; s_calls_rsx++;
    return 1;
}

int blood_hybrid_rsx_particle_size(u32* w, u32* h, int enabled, u32 display_w, u32 display_h) {
    if (!blood_hybrid_enabled(BLOOD_MOD_RSX_RENDERER) || !s_fn_rsx_part_sz || !w || !h) return 0;
    bh_ensure_thread();
    uint32_t wh[2] = { *w, *h };
    if (s_fn_rsx_part_sz(*w, *h, enabled ? 1u : 0u, display_w, display_h, wh, 2u) != 0) return 0;
    *w = wh[0]; *h = wh[1];
    s_calls_total++; s_calls_rsx++;
    return 1;
}

int blood_hybrid_rsx_surface_format_from_rsx(u32 color_format, u32* out_fmt) {
    if (!blood_hybrid_enabled(BLOOD_MOD_RSX_RENDERER) || !s_fn_rsx_sfmt || !out_fmt) return 0;
    bh_ensure_thread();
    *out_fmt = (u32)s_fn_rsx_sfmt(color_format);
    s_calls_total++; s_calls_rsx++;
    return 1;
}

int blood_hybrid_rsx_log2_ceil(u32 v, u32* out_log2) {
    if (!blood_hybrid_enabled(BLOOD_MOD_RSX_RENDERER) || !s_fn_rsx_log2c || !out_log2) return 0;
    bh_ensure_thread();
    *out_log2 = (u32)s_fn_rsx_log2c(v);
    s_calls_total++; s_calls_rsx++;
    return 1;
}

int blood_hybrid_rsx_swizzle_offset(u32 x, u32 y, u32 log2w, u32 log2h, u32* out_off) {
    if (!blood_hybrid_enabled(BLOOD_MOD_RSX_RENDERER) || !s_fn_rsx_swz_off || !out_off) return 0;
    bh_ensure_thread();
    *out_off = (u32)s_fn_rsx_swz_off(x, y, log2w, log2h);
    s_calls_total++; s_calls_rsx++;
    return 1;
}

int blood_hybrid_rsx_texture_layout_pitched(u32 rsx_fmt, u32 w, u32 h, u32 pitch, u32 out11[11]) {
    if (!blood_hybrid_enabled(BLOOD_MOD_RSX_RENDERER) || !s_fn_rsx_tlay || !out11) return 0;
    bh_ensure_thread();
    if (s_fn_rsx_tlay(rsx_fmt, w, h, pitch, out11, 11u) != 0) return 0;
    s_calls_total++; s_calls_rsx++;
    return 1;
}

int blood_hybrid_rsx_texture_cube_face_stride(u32 rsx_fmt, u32 w, u32 h, u32 levels, u32 pitch, u32* out_stride) {
    if (!blood_hybrid_enabled(BLOOD_MOD_RSX_RENDERER) || !s_fn_rsx_cube_st || !out_stride) return 0;
    bh_ensure_thread();
    *out_stride = (u32)s_fn_rsx_cube_st(rsx_fmt, w, h, levels, pitch);
    s_calls_total++; s_calls_rsx++;
    return 1;
}

int blood_hybrid_rsx_texture_decode(u32 rsx_fmt, u32 w, u32 h, u32 pitch, int argb_as_rgba,
                                    const u8* src, size_t src_len, u8* dst, size_t dst_len, u32 dst_pitch) {
    if (!blood_hybrid_enabled(BLOOD_MOD_RSX_RENDERER) || !s_fn_rsx_tdec || !src || !dst) return 0;
    bh_ensure_thread();
    if (s_fn_rsx_tdec(rsx_fmt, w, h, pitch, argb_as_rgba ? 1u : 0u, src, src_len, dst, dst_len, dst_pitch) != 0) return 0;
    s_calls_total++; s_calls_rsx++;
    return 1;
}

int blood_hybrid_rsx_vertex_attrib_size(u32 vtype, u32 num_components, u32* out_size) {
    if (!blood_hybrid_enabled(BLOOD_MOD_RSX_RENDERER) || !s_fn_rsx_vattr_sz || !out_size) return 0;
    bh_ensure_thread();
    *out_size = (u32)s_fn_rsx_vattr_sz(vtype, num_components);
    s_calls_total++; s_calls_rsx++;
    return 1;
}

int blood_hybrid_rsx_vertex_element_index(u32 vertex_id, u32 base_index, u32 frequency, int modulo, u32* out_idx) {
    if (!blood_hybrid_enabled(BLOOD_MOD_RSX_RENDERER) || !s_fn_rsx_velem_i || !out_idx) return 0;
    bh_ensure_thread();
    *out_idx = (u32)s_fn_rsx_velem_i(vertex_id, base_index, frequency, modulo ? 1u : 0u);
    s_calls_total++; s_calls_rsx++;
    return 1;
}

int blood_hybrid_rsx_vertex_decode_element(u32 vtype, u32 size, const u8* src, size_t src_len, float out4[4]) {
    if (!blood_hybrid_enabled(BLOOD_MOD_RSX_RENDERER) || !s_fn_rsx_vdec || !src || !out4) return 0;
    bh_ensure_thread();
    if (s_fn_rsx_vdec(vtype, size, src, src_len, out4, 4u) != 0) return 0;
    s_calls_total++; s_calls_rsx++;
    return 1;
}

int blood_hybrid_rsx_get_tiled_pitch_size(u32 size, u32* out_pitch) {
    if (!blood_hybrid_enabled(BLOOD_MOD_RSX_RENDERER) || !s_fn_rsx_tpitch || !out_pitch) return 0;
    bh_ensure_thread();
    *out_pitch = (u32)s_fn_rsx_tpitch(size);
    s_calls_total++; s_calls_rsx++;
    return 1;
}

int blood_hybrid_ppu_mem_line_flags(u32 addr, u32 fifo_put_addr, int spu_reserved, u8* out_flags) {
    if (!blood_hybrid_enabled(BLOOD_MOD_PPU_SPU_CPU) || !s_fn_ppu_lflags || !out_flags) return 0;
    bh_ensure_thread();
    *out_flags = (u8)s_fn_ppu_lflags(addr, fifo_put_addr, spu_reserved ? 1u : 0u);
    s_calls_total++; s_calls_cpu++;
    return 1;
}

int blood_hybrid_ppu_mem_is_fast_store(u32 addr, u32 width_bytes, u32 fifo_put_addr, int spu_reserved, int* out_fast) {
    if (!blood_hybrid_enabled(BLOOD_MOD_PPU_SPU_CPU) || !s_fn_ppu_fst || !out_fast) return 0;
    bh_ensure_thread();
    *out_fast = (int)s_fn_ppu_fst(addr, width_bytes, fifo_put_addr, spu_reserved ? 1u : 0u);
    s_calls_total++; s_calls_cpu++;
    return 1;
}

int blood_hybrid_ppu_mem_is_fast_load32(u32 addr, u32 fifo_get_addr, int* out_fast) {
    if (!blood_hybrid_enabled(BLOOD_MOD_PPU_SPU_CPU) || !s_fn_ppu_fld32 || !out_fast) return 0;
    bh_ensure_thread();
    *out_fast = (int)s_fn_ppu_fld32(addr, fifo_get_addr);
    s_calls_total++; s_calls_cpu++;
    return 1;
}

int blood_hybrid_ppu_rlwinm(u32 v, u32 sh, u32 mb, u32 me, u64* out_val) {
    if (!blood_hybrid_enabled(BLOOD_MOD_PPU_SPU_CPU) || !s_fn_ppu_rlwinm || !out_val) return 0;
    bh_ensure_thread();
    *out_val = (u64)s_fn_ppu_rlwinm(v, sh, mb, me);
    s_calls_total++; s_calls_cpu++;
    return 1;
}

int blood_hybrid_ppu_cntlzw(u32 v, u64* out_val) {
    if (!blood_hybrid_enabled(BLOOD_MOD_PPU_SPU_CPU) || !s_fn_ppu_cntlzw || !out_val) return 0;
    bh_ensure_thread();
    *out_val = (u64)s_fn_ppu_cntlzw(v);
    s_calls_total++; s_calls_cpu++;
    return 1;
}

int blood_hybrid_spu_mfc_classify(u32 cmd, u32* out_flags) {
    if (!blood_hybrid_enabled(BLOOD_MOD_PPU_SPU_CPU) || !s_fn_spu_mfc_cls || !out_flags) return 0;
    bh_ensure_thread();
    *out_flags = (u32)s_fn_spu_mfc_cls(cmd);
    s_calls_total++; s_calls_cpu++;
    return 1;
}

int blood_hybrid_spu_channel_is_mfc(u32 ch, int* out_is_mfc) {
    if (!blood_hybrid_enabled(BLOOD_MOD_PPU_SPU_CPU) || !s_fn_spu_ch_mfc || !out_is_mfc) return 0;
    bh_ensure_thread();
    *out_is_mfc = (int)s_fn_spu_ch_mfc(ch);
    s_calls_total++; s_calls_cpu++;
    return 1;
}

int blood_hybrid_spu_shufb(const u8 a16[16], const u8 b16[16], const u8 pat16[16], u8 out16[16]) {
    if (!blood_hybrid_enabled(BLOOD_MOD_PPU_SPU_CPU) || !s_fn_spu_shufb || !a16 || !b16 || !pat16 || !out16) return 0;
    bh_ensure_thread();
    if (s_fn_spu_shufb(a16, 16u, b16, 16u, pat16, 16u, out16, 16u) != 0) return 0;
    s_calls_total++; s_calls_cpu++;
    return 1;
}

void blood_hybrid_note_fallback(blood_module_id mod, const char* reason) {
    s_fallbacks++;
    if (s_fallbacks <= 16) {
        const char* k = (mod >= 0 && mod < BLOOD_MOD_COUNT) ? s_mod_keys[mod] : "?";
        fprintf(stderr, "[BLOOD-NATIVE] fallback on %s (%s) -> Legacy C++\n", k, reason ? reason : "error");
    }
}
