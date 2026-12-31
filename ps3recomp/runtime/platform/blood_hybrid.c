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
#include <intrin.h>
typedef HMODULE bh_lib_t;
#define bh_sym(lib, name) ((void*)GetProcAddress((lib), (name)))
#else
#include <dlfcn.h>
#include <pthread.h>
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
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
typedef uint64_t (*fn_blood_rsx_vbatch_t)(uint32_t, uint32_t, uint32_t, const uint8_t*, size_t, uint64_t, float*, size_t);
typedef uint32_t (*fn_blood_rsx_tc_up_t)(uint32_t, uint32_t, const uint32_t*, size_t, float*, size_t, uint32_t*, size_t);
typedef uint32_t (*fn_blood_rsx_tpitch_t)(uint32_t);
typedef uint8_t  (*fn_blood_ppu_lflags_t)(uint32_t, uint32_t, uint32_t);
typedef int32_t  (*fn_blood_ppu_fst_t)(uint32_t, uint32_t, uint32_t, uint32_t);
typedef int32_t  (*fn_blood_ppu_fld32_t)(uint32_t, uint32_t);
typedef uint64_t (*fn_blood_ppu_rlwinm_t)(uint32_t, uint32_t, uint32_t, uint32_t);
typedef uint64_t (*fn_blood_ppu_cntlzw_t)(uint32_t);
typedef uint32_t (*fn_blood_spu_mfc_cls_t)(uint32_t);
typedef int32_t  (*fn_blood_spu_ch_mfc_t)(uint32_t);
typedef int32_t  (*fn_blood_spu_shufb_t)(const uint8_t*, size_t, const uint8_t*, size_t, const uint8_t*, size_t, uint8_t*, size_t);
typedef int32_t  (*fn_blood_spu_ec2c0_f620_t)(uint8_t*, size_t, uint32_t, uint32_t, const uint8_t*, size_t, uint32_t*, size_t);
typedef int32_t  (*fn_blood_ppu_47b898_t)(const uint8_t*, size_t, uint32_t, uint32_t);
typedef uint32_t (*fn_blood_ppu_0041d028_t)(const uint8_t*, size_t, uint32_t);
typedef int32_t  (*fn_blood_ppu_004bcb70_t)(uint8_t*, size_t, uint32_t, uint32_t);
typedef int32_t  (*fn_blood_spu_28f0_t)(uint8_t*, size_t, uint32_t*, size_t);
typedef int32_t  (*fn_blood_spu_2930_t)(uint32_t, uint32_t, uint32_t*, size_t);
typedef int32_t  (*fn_blood_rsx_vtx_bswap_t)(const uint8_t*, size_t, uint8_t*, size_t, uint64_t);
typedef uint64_t (*fn_blood_rsx_cnt_keys_t)(const uint32_t*, size_t, const uint32_t*, size_t, uint64_t);
typedef int32_t  (*fn_blood_spu_4210_sort_t)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t, uint32_t);
typedef int64_t  (*fn_blood_spu_5334_cull_t)(const float*, size_t, const float*, size_t, const uint8_t*, size_t, uint8_t*, size_t, uint64_t);
typedef int32_t  (*fn_blood_ppu_drawlist_sort_t)(uint8_t*, size_t, uint32_t, uint32_t, uint32_t, uint32_t);
typedef int32_t  (*fn_blood_ppu_spurs_stamp_t)(uint8_t*, size_t, uint32_t, uint32_t, uint32_t);
typedef uint64_t (*fn_blood_ppu_spurs_scan_t)(const uint8_t*, size_t, uint32_t, uint32_t, uint32_t);
typedef int32_t  (*fn_blood_ppu_spurs_topo_t)(uint8_t*, size_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
typedef int32_t  (*fn_blood_spu_e3d90_walk_t)(uint8_t*, size_t, const uint8_t*, size_t, uint32_t*, size_t);
typedef void     (*fn_blood_rsx_vcb_mark_t)(uint32_t*, size_t, uint32_t, uint32_t, uint32_t);
typedef uint32_t (*fn_blood_rsx_vcb_diff_t)(const uint8_t*, size_t, uint8_t*, size_t, const uint32_t*, size_t, const uint32_t*, size_t);
typedef uint32_t (*fn_blood_rsx_vcb_copy_t)(const uint8_t*, size_t, uint8_t*, size_t, const uint32_t*, size_t);
typedef int32_t  (*fn_blood_rsx_gcm_bswap_t)(const uint8_t*, size_t, uint32_t*, size_t, uint64_t);
typedef uint32_t (*fn_blood_rsx_gcm_tc_t)(const uint8_t*, size_t, uint32_t, uint32_t, float*, size_t);
typedef uint32_t (*fn_blood_rsx_gcm_scan_t)(const uint8_t*, size_t, uint32_t, uint32_t, uint32_t*, size_t, uint32_t);
typedef uint32_t (*fn_blood_ppu_scene_drain_t)(uint8_t*, size_t, uint32_t, uint32_t, uint32_t*, size_t, uint32_t);
typedef uint32_t (*fn_blood_ppu_scene_walk_t)(uint8_t*, size_t, uint32_t, uint32_t, uint32_t, uint32_t*, size_t, uint32_t);
typedef uint32_t (*fn_blood_ppu_scene_dist_t)(const uint8_t*, size_t, float, float, float, float, const uint32_t*, size_t, uint32_t, uint32_t, uint8_t*, size_t);
typedef int32_t  (*fn_blood_spu_edf40_loop_t)(uint8_t*, size_t, const uint8_t*, size_t, uint32_t*, size_t);
typedef uint64_t (*fn_blood_fast_kernel_addr_t)(uint32_t);
typedef uint32_t (*fn_blood_fast_kernel_count_t)(void);
typedef int32_t  (*fn_blood_zlib_inflate_fast_t)(const uint8_t*, size_t, uint32_t, uint8_t*, size_t, uint32_t, uint32_t*, size_t);
typedef int32_t  (*fn_blood_lz4_decomp_fast_t)(const uint8_t*, size_t, uint32_t, uint8_t*, size_t, uint32_t, uint32_t*, size_t);
typedef uint32_t (*fn_blood_crc32c_fast_t)(const uint8_t*, size_t, uint32_t, uint32_t);
typedef int32_t  (*fn_blood_sha256_fast_t)(const uint8_t*, size_t, uint32_t, uint8_t*, size_t);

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
static fn_blood_rsx_vbatch_t     s_fn_rsx_vbatch = NULL;
static fn_blood_rsx_tc_up_t      s_fn_rsx_tc_up = NULL;
static fn_blood_rsx_tpitch_t     s_fn_rsx_tpitch = NULL;
static fn_blood_ppu_lflags_t     s_fn_ppu_lflags = NULL;
static fn_blood_ppu_fst_t        s_fn_ppu_fst = NULL;
static fn_blood_ppu_fld32_t      s_fn_ppu_fld32 = NULL;
static fn_blood_ppu_rlwinm_t     s_fn_ppu_rlwinm = NULL;
static fn_blood_ppu_cntlzw_t     s_fn_ppu_cntlzw = NULL;
static fn_blood_spu_mfc_cls_t    s_fn_spu_mfc_cls = NULL;
static fn_blood_spu_ch_mfc_t     s_fn_spu_ch_mfc = NULL;
static fn_blood_spu_shufb_t      s_fn_spu_shufb = NULL;
static fn_blood_spu_ec2c0_f620_t s_fn_spu_ec2c0_f620 = NULL;
static fn_blood_ppu_47b898_t     s_fn_ppu_47b898 = NULL;
static fn_blood_ppu_0041d028_t   s_fn_ppu_0041d028 = NULL;
static fn_blood_ppu_004bcb70_t   s_fn_ppu_004bcb70 = NULL;
static fn_blood_spu_28f0_t       s_fn_spu_28f0 = NULL;
static fn_blood_spu_2930_t       s_fn_spu_2930 = NULL;
static fn_blood_rsx_vtx_bswap_t  s_fn_rsx_vtx_bswap = NULL;
static fn_blood_rsx_cnt_keys_t   s_fn_rsx_cnt_keys = NULL;
static fn_blood_spu_4210_sort_t       s_fn_spu_4210_sort = NULL;
static fn_blood_spu_5334_cull_t       s_fn_spu_5334_cull = NULL;
static fn_blood_ppu_drawlist_sort_t   s_fn_ppu_drawlist_sort = NULL;
static fn_blood_ppu_spurs_stamp_t     s_fn_ppu_spurs_stamp = NULL;
static fn_blood_ppu_spurs_scan_t      s_fn_ppu_spurs_scan = NULL;
static fn_blood_ppu_spurs_topo_t      s_fn_ppu_spurs_topo = NULL;
static fn_blood_spu_e3d90_walk_t      s_fn_spu_e3d90_walk = NULL;
static fn_blood_rsx_vcb_mark_t        s_fn_rsx_vcb_mark = NULL;
static fn_blood_rsx_vcb_diff_t        s_fn_rsx_vcb_diff = NULL;
static fn_blood_rsx_vcb_copy_t        s_fn_rsx_vcb_copy = NULL;
static fn_blood_rsx_gcm_bswap_t       s_fn_rsx_gcm_bswap = NULL;
static fn_blood_rsx_gcm_tc_t          s_fn_rsx_gcm_tc = NULL;
static fn_blood_rsx_gcm_scan_t        s_fn_rsx_gcm_scan = NULL;
static fn_blood_ppu_scene_drain_t     s_fn_ppu_scene_drain = NULL;
static fn_blood_ppu_scene_walk_t      s_fn_ppu_scene_walk = NULL;
static fn_blood_ppu_scene_dist_t      s_fn_ppu_scene_dist = NULL;
static fn_blood_spu_edf40_loop_t      s_fn_spu_edf40_loop = NULL;
static fn_blood_spu_edf40_loop_t      s_fn_spu_edf40_10318_fused = NULL;
static fn_blood_spu_edf40_loop_t      s_fn_spu_edf40_102e0_fused = NULL;
static fn_blood_spu_edf40_loop_t      s_fn_spu_edf40_loop_fast = NULL;
static fn_blood_spu_edf40_loop_t      s_fn_spu_edf40_10318_fast = NULL;
static fn_blood_spu_edf40_loop_t      s_fn_spu_edf40_102e0_fast = NULL;
static fn_blood_ppu_drawlist_sort_t   s_fn_ppu_drawlist_sort_fast = NULL;
static fn_blood_spu_e3d90_walk_t      s_fn_spu_e3d90_walk_fast = NULL;

#if defined(_MSC_VER)
#define BH_ALIGN64 __declspec(align(64))
#elif defined(__GNUC__) || defined(__clang__)
#define BH_ALIGN64 _Alignas(64)
#else
#define BH_ALIGN64
#endif

#define BH_FAST_TABLE_MAX_SLOTS 16u
#define BH_FAST_TABLE_SLOTS (BLOOD_FTBL_COUNT * BH_FAST_TABLE_MAX_SLOTS)
/* 16 pointers = 128 bytes/table; 64-byte base alignment gives every table
 * cache-line-aligned rows, so a dispatch load touches one line. Kept flat so
 * a dispatch bounds-checks and indexes with the same linear slot number. */
static BH_ALIGN64 void*    s_fast_tables[BH_FAST_TABLE_SLOTS];
static BH_ALIGN64 uint32_t s_fast_table_counts[BLOOD_FTBL_COUNT];
static BH_ALIGN64 uint32_t s_fast_kernel_total = 0u;

typedef struct {
    const char*     addr_sym;
    const char*     count_sym;
    uint32_t        fixed_count;
    blood_module_id mod;
} BhFastTableDesc;

static const BhFastTableDesc s_fast_table_descs[BLOOD_FTBL_COUNT] = {
    { "blood_fast_kernel_addr",                  NULL,                                       5u,  BLOOD_MOD_PPU_SPU_CPU  },
    { "blood_audio_fast_kernel_addr",            "blood_audio_fast_kernel_count",            0u,  BLOOD_MOD_HLE_AUDIO    },
    { "blood_spu_fast_kernel_addr",              "blood_spu_fast_kernel_count",              0u,  BLOOD_MOD_PPU_SPU_CPU  },
    { "blood_rsx_fast_kernel_addr",              "blood_rsx_fast_kernel_count",              0u,  BLOOD_MOD_RSX_RENDERER },
    { "blood_vmcore_fast_kernel_addr",           "blood_vmcore_fast_kernel_count",           0u,  BLOOD_MOD_PPU_SPU_CPU  },
    { "blood_rsx_post_fast_kernel_addr",         "blood_rsx_post_fast_kernel_count",         0u,  BLOOD_MOD_RSX_RENDERER },
    { "blood_ppu_hot_fast_kernel_addr",          "blood_ppu_hot_fast_kernel_count",          0u,  BLOOD_MOD_PPU_SPU_CPU  },
    { "blood_shsys_fast_kernel_addr",            "blood_shsys_fast_kernel_count",            0u,  BLOOD_MOD_RSX_VP_SHADER},
    { "blood_rsx_cull_fast_kernel_addr",         "blood_rsx_cull_fast_kernel_count",         0u,  BLOOD_MOD_RSX_RENDERER },
    { "blood_rsx_mem_fast_kernel_addr",          "blood_rsx_mem_fast_kernel_count",          0u,  BLOOD_MOD_RSX_RENDERER },
    { "blood_rsx_mesh_fast_kernel_addr",         "blood_rsx_mesh_fast_kernel_count",         0u,  BLOOD_MOD_RSX_RENDERER },
    { "blood_tile_vmx_fast_kernel_addr",         "blood_tile_vmx_fast_kernel_count",         0u,  BLOOD_MOD_RSX_RENDERER },
    { "blood_rsx_tiled_fast_kernel_addr",        "blood_rsx_tiled_fast_kernel_count",        0u,  BLOOD_MOD_RSX_RENDERER },
    { "blood_rsx_vfx_fast_kernel_addr",          "blood_rsx_vfx_fast_kernel_count",          0u,  BLOOD_MOD_RSX_RENDERER },
    { "blood_vdec_fast_kernel_addr",             "blood_vdec_fast_kernel_count",             0u,  BLOOD_MOD_HLE_CODEC    },
    { "blood_rsx_fx_fast_kernel_addr",           "blood_rsx_fx_fast_kernel_count",           0u,  BLOOD_MOD_RSX_RENDERER },
    { "blood_tlb_tan_fast_kernel_addr",          "blood_tlb_tan_fast_kernel_count",          0u,  BLOOD_MOD_PPU_SPU_CPU  },
    { "blood_atlas_aud_fast_kernel_addr",        "blood_atlas_aud_fast_kernel_count",        0u,  BLOOD_MOD_RSX_RENDERER },
    { "blood_pbr_mblur_fast_kernel_addr",        "blood_pbr_mblur_fast_kernel_count",        0u,  BLOOD_MOD_RSX_RENDERER },
    { "blood_rsx_env_fast_kernel_addr",          "blood_rsx_env_fast_kernel_count",          0u,  BLOOD_MOD_RSX_RENDERER },
    { "blood_cpu_dbg_fast_kernel_addr",          "blood_cpu_dbg_fast_kernel_count",          0u,  BLOOD_MOD_PPU_SPU_CPU  },
    { "blood_depth_bitops_fast_kernel_addr",     "blood_depth_bitops_fast_kernel_count",     0u,  BLOOD_MOD_RSX_RENDERER },
    { "blood_math_fxaa_fast_kernel_addr",        "blood_math_fxaa_fast_kernel_count",        0u,  BLOOD_MOD_RSX_RENDERER },
    { "blood_spurs_fast_kernel_addr",            "blood_spurs_fast_kernel_count",            0u,  BLOOD_MOD_HLE_SPURS    },
    { "blood_fs_sys_plat_fast_kernel_addr",      "blood_fs_sys_plat_fast_kernel_count",      0u,  BLOOD_MOD_HLE_FS       },
    { "blood_game_fast_kernel_addr",             "blood_game_fast_kernel_count",             0u,  BLOOD_MOD_PPU_SPU_CPU  },
    { "blood_rsx_post2_fast_kernel_addr",        "blood_rsx_post2_fast_kernel_count",        0u,  BLOOD_MOD_RSX_RENDERER },
    { "blood_lifter_telem_fast_kernel_addr",     "blood_lifter_telem_fast_kernel_count",     0u,  BLOOD_MOD_PPU_SPU_CPU  },
    { "blood_net_crypto_fast_kernel_addr",       "blood_net_crypto_fast_kernel_count",       0u,  BLOOD_MOD_SFO_CRYPTO   },
    { "blood_pad_crc_ola_fast_kernel_addr",      "blood_pad_crc_ola_fast_kernel_count",      0u,  BLOOD_MOD_HLE_INPUT    },
    { "blood_game_fx_fast_kernel_addr",          "blood_game_fx_fast_kernel_count",          0u,  BLOOD_MOD_PPU_SPU_CPU  },
    { "blood_rsx_post3_fast_kernel_addr",        "blood_rsx_post3_fast_kernel_count",        0u,  BLOOD_MOD_RSX_RENDERER },
    { "blood_skin_oct_fast_kernel_addr",         "blood_skin_oct_fast_kernel_count",         0u,  BLOOD_MOD_RSX_RENDERER },
    { "blood_vm_slab_ring_fast_kernel_addr",     "blood_vm_slab_ring_fast_kernel_count",     0u,  BLOOD_MOD_PPU_SPU_CPU  },
    { "blood_dither_aud_fast_kernel_addr",       "blood_dither_aud_fast_kernel_count",       0u,  BLOOD_MOD_RSX_RENDERER }
};

static int s_inited = 0;
static int s_loaded = 0;
static int s_diag_on = 0;
static int s_mod_on[BLOOD_MOD_COUNT];
static int s_mod_active[BLOOD_MOD_COUNT];
static u32 s_total_blood_ui_mods = 0;
static u32 s_total_ui_mods = 18;
static BH_ALIGN64 unsigned long long s_fallbacks = 0;

/* Compiler/CPU atomic helpers (zero overhead on x86-64; MSVC compatible) */
#ifdef _MSC_VER
#include <intrin.h>
#define bh_atomic_load_int_acq(p)      (*(volatile int*)(p))
#define bh_atomic_store_int_rel(p, v)  do { _WriteBarrier(); *(volatile int*)(p) = (v); } while (0)
#define bh_atomic_load_u32_acq(p)      (*(volatile uint32_t*)(p))
#define bh_atomic_store_u32_rel(p, v)  do { _WriteBarrier(); *(volatile uint32_t*)(p) = (v); } while (0)
#define bh_atomic_load_u64_rlx(p)      (*(volatile unsigned long long*)(p))
#define bh_atomic_store_u64_rlx(p, v)  (*(volatile unsigned long long*)(p) = (v))
#define bh_atomic_fetch_add_int(p, d)  ((int)InterlockedExchangeAdd((volatile LONG*)(p), (LONG)(d)))
#define bh_atomic_fetch_add_u64(p, d)  ((unsigned long long)InterlockedExchangeAdd64((volatile LONGLONG*)(p), (LONGLONG)(d)))
#define bh_cas_u32(p, expected, des)   (InterlockedCompareExchange((volatile LONG*)(p), (LONG)(des), (LONG)(expected)) == (LONG)(expected))
#define bh_atomic_load_ptr_acq(p)      (*(void* volatile*)(p))
#define bh_atomic_store_ptr_rel(p, v)  do { _WriteBarrier(); *(void* volatile*)(p) = (void*)(v); } while (0)
#else
#define bh_atomic_load_int_acq(p)      __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define bh_atomic_store_int_rel(p, v)  __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#define bh_atomic_load_u32_acq(p)      __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define bh_atomic_store_u32_rel(p, v)  __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#define bh_atomic_load_u64_rlx(p)      __atomic_load_n((p), __ATOMIC_RELAXED)
#define bh_atomic_store_u64_rlx(p, v)  __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#define bh_atomic_fetch_add_int(p, d)  __atomic_fetch_add((p), (d), __ATOMIC_RELAXED)
#define bh_atomic_fetch_add_u64(p, d)  __atomic_fetch_add((p), (d), __ATOMIC_RELAXED)
#define bh_cas_u32(p, expected, des)   __sync_bool_compare_and_swap((p), (expected), (des))
#define bh_atomic_load_ptr_acq(p)      __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define bh_atomic_store_ptr_rel(p, v)  __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#endif

/* Cold-path outlining keeps init, diagnostics and fallback logs out of the
 * hot wrapper bodies. */
#if defined(_MSC_VER)
#define BH_NOINLINE      __declspec(noinline)
#define BH_COLD_NOINLINE __declspec(noinline)
#define BH_HOT
#elif defined(__GNUC__) || defined(__clang__)
#define BH_NOINLINE      __attribute__((noinline))
#define BH_COLD_NOINLINE __attribute__((noinline, cold))
#define BH_HOT           __attribute__((hot))
#else
#define BH_NOINLINE
#define BH_COLD_NOINLINE
#define BH_HOT
#endif

/* Hot wrappers pass address-taken scratch to the trusted native bridge; omit
 * per-call stack-protector prologue/epilogue checks here while preserving the
 * exact call/output-copy semantics. */
#if defined(_MSC_VER)
#define BH_NOSSP __declspec(safebuffers)
#elif defined(__GNUC__) || defined(__clang__)
#define BH_NOSSP __attribute__((no_stack_protector))
#else
#define BH_NOSSP
#endif

/* Portable SIMD selection for the 116-byte NID cache-line name copy:
 * x86-64 SSE2/AVX2, ARM64 NEON, or the portable C fallback below. */
#if (defined(__aarch64__) || defined(_M_ARM64)) && \
    (defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64))
#  if defined(_MSC_VER)
#    include <arm64_neon.h>
#  else
#    include <arm_neon.h>
#  endif
#  define BH_HAVE_NEON 1
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#  include <immintrin.h>
#  if defined(__AVX2__)
#    define BH_HAVE_AVX2 1
#  endif
#  if defined(__SSE2__) || defined(_M_X64) || \
      (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#    define BH_HAVE_SSE2 1
#  endif
#endif

/* Keep the per-thread stat-slot pointer in the static TLS block on ELF targets
 * so registered wrappers read it with one %fs-relative load instead of a
 * general-dynamic __tls_get_addr call. On Windows use native TLS (instead of
 * MinGW/GCC emutls or a general-dynamic accessor) for the same single-load
 * fast path under Wine/Proton. macOS/Mach-O keeps the default _Thread_local. */
#if defined(_WIN32) && (defined(_MSC_VER) || defined(__GNUC__) || defined(__clang__))
#define BH_TLS_STATS_DECL static __declspec(thread) BhStatSlot* s_tls_stats = NULL
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__ELF__)
#define BH_TLS_STATS_DECL static _Thread_local BhStatSlot* s_tls_stats \
    __attribute__((tls_model("initial-exec"))) = NULL
#else
#define BH_TLS_STATS_DECL static _Thread_local BhStatSlot* s_tls_stats = NULL
#endif

/* Cache-line-isolated per-thread call counters (eliminates cross-core false sharing
 * and lost increments; doubles as the single TLS handle for Blood thread registration). */
enum {
    BH_CAT_OTHER = 0,
    BH_CAT_VP,
    BH_CAT_FP,
    BH_CAT_NID,
    BH_CAT_AUDIO,
    BH_CAT_RTC,
    BH_CAT_FS,
    BH_CAT_INPUT,
    BH_CAT_SPURS,
    BH_CAT_LV2,
    BH_CAT_CODEC,
    BH_CAT_RSX,
    BH_CAT_CPU,
    BH_CAT_COUNT
};

#define BH_MAX_STAT_SLOTS 64

typedef struct {
    unsigned long long calls[BH_CAT_COUNT];
    unsigned long long _pad[3]; /* pad 104B -> 128B (2 full cache lines) */
} BhStatSlot;

static BH_ALIGN64 BhStatSlot s_stat_slots[BH_MAX_STAT_SLOTS];
static BH_ALIGN64 BhStatSlot s_stat_overflow;
static int s_stat_slot_count = 0;

/* Single TLS pointer: NULL before thread registration, private slot for threads 0..63,
 * or &s_stat_overflow for threads 64+. */
BH_TLS_STATS_DECL;

static BH_COLD_NOINLINE BhStatSlot* bh_register_thread_slow(void) {
    fn_blood_thread_t enter_fn = (fn_blood_thread_t)bh_atomic_load_ptr_acq((void* const*)&s_fn_thread_enter);
    if (enter_fn) (void)enter_fn();
    int idx = bh_atomic_fetch_add_int(&s_stat_slot_count, 1);
    BhStatSlot* slot = (idx >= 0 && idx < BH_MAX_STAT_SLOTS) ? &s_stat_slots[idx] : &s_stat_overflow;
    s_tls_stats = slot;
    return slot;
}

/* Registered threads pay one TLS load + one predicted-not-taken branch and no
 * atomics or locks; only the first call on a new thread enters the slow path. */
static inline BhStatSlot* bh_ensure_thread_slot(void) {
    BhStatSlot* slot = s_tls_stats;
    if (__builtin_expect(!slot, 0)) slot = bh_register_thread_slow();
    return slot;
}

static inline void bh_ensure_thread(void) {
    if (__builtin_expect(!s_tls_stats, 0)) (void)bh_register_thread_slow();
}

static inline void bh_stat_inc(BhStatSlot* slot, int cat) {
    if (__builtin_expect(slot != &s_stat_overflow, 1)) {
        unsigned long long v = slot->calls[cat];
        bh_atomic_store_u64_rlx(&slot->calls[cat], v + 1ULL);
    } else {
        (void)bh_atomic_fetch_add_u64(&slot->calls[cat], 1ULL);
    }
}

/* Entire diagnostic path (TLS reload + slot increment) is outlined cold so
 * BLOOD_DIAG-off wrappers pay only one predicted-not-taken branch. */
static BH_COLD_NOINLINE void bh_stat_note(int cat) {
    BhStatSlot* slot = bh_ensure_thread_slot();
    bh_stat_inc(slot, cat);
}

static inline void bh_stat_inc_if_diag(int cat) {
    if (__builtin_expect(s_diag_on, 0)) bh_stat_note(cat);
}

/* Leaf cache-hit epilogue: register the thread and record diag stats only
 * when needed, outlined as a cold helper so the hit path needs no stack
 * alignment frame and only one combined branch. */
static BH_COLD_NOINLINE int bh_done_slow(int cat) {
    bh_ensure_thread();
    bh_stat_inc_if_diag(cat);
    return 1;
}

static inline int bh_done(int cat) {
    const uintptr_t tls = (uintptr_t)s_tls_stats;
    if (__builtin_expect((tls == 0u) | (s_diag_on != 0), 0))
        return bh_done_slow(cat);
    return 1;
}

static BH_NOINLINE void bh_collect_stats(unsigned long long out_cats[BH_CAT_COUNT], unsigned long long* out_total) {
    memset(out_cats, 0, sizeof(unsigned long long) * BH_CAT_COUNT);
    int n = bh_atomic_load_int_acq(&s_stat_slot_count);
    if (n > BH_MAX_STAT_SLOTS) n = BH_MAX_STAT_SLOTS;
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < BH_CAT_COUNT; c++) {
            out_cats[c] += bh_atomic_load_u64_rlx(&s_stat_slots[i].calls[c]);
        }
    }
    for (int c = 0; c < BH_CAT_COUNT; c++) {
        out_cats[c] += bh_atomic_load_u64_rlx(&s_stat_overflow.calls[c]);
    }
    if (out_total) {
        unsigned long long tot = 0;
        for (int c = 0; c < BH_CAT_COUNT; c++) tot += out_cats[c];
        *out_total = tot;
    }
}

/* Cold wrapper-dispatch fallback: lazily performs one-time init and reloads the
 * published symbol pointer. Outlined so hot wrappers only carry the fast load. */
static BH_COLD_NOINLINE void* bh_get_fn_slow(void* const* slot) {
    if (!bh_atomic_load_int_acq(&s_inited)) {
        blood_hybrid_init();
        return bh_atomic_load_ptr_acq(slot);
    }
    return NULL;
}

/* Single-load fast-path symbol lookup: symbols are published only when s_loaded && s_mod_on[mod],
 * avoiding blood_hybrid_enabled(), s_inited, s_loaded, and s_mod_on checks on every hot call. */
#define BH_GET_FN_RET(var, fn_type, fail_ret)                                       \
    fn_type fn = (fn_type)bh_atomic_load_ptr_acq((void* const*)&(var));             \
    if (__builtin_expect(!fn, 0)) {                                                 \
        fn = (fn_type)bh_get_fn_slow((void* const*)&(var));                         \
        if (!fn) return (fail_ret);                                                 \
    }

#define BH_GET_FN(var, fn_type) BH_GET_FN_RET(var, fn_type, 0)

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
    u32 v;
    memcpy(&v, p, 4);
    return v;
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

static BH_NOSSP void load_modules_ini_file(const char* path) {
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

static int bh_cpu_has_avx2_fma(void) {
#if defined(__x86_64__) || defined(_M_X64)
#ifdef _WIN32
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    if (info[0] < 7) return 0;
    __cpuid(info, 1);
    /* OSXSAVE (bit 27), AVX (bit 28), FMA (bit 12) */
    if ((info[2] & ((1 << 27) | (1 << 28) | (1 << 12))) != ((1 << 27) | (1 << 28) | (1 << 12)))
        return 0;
    if ((_xgetbv(0) & 6ULL) != 6ULL) return 0;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0; /* AVX2 */
#else
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid_max(0, NULL) || __get_cpuid_max(0, NULL) < 7) return 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return 0;
    if ((ecx & ((1u << 27) | (1u << 28) | (1u << 12))) != ((1u << 27) | (1u << 28) | (1u << 12)))
        return 0;
    unsigned int xcr_lo = 0, xcr_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr_lo), "=d"(xcr_hi) : "c"(0));
    if ((xcr_lo & 6u) != 6u) return 0;
    __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);
    return (ebx & (1u << 5)) != 0; /* AVX2 */
#endif
#else
    return 1;
#endif
}

static bh_lib_t bh_load_native_dll(void) {
    if (!bh_cpu_has_avx2_fma()) return NULL;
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

static BH_NOINLINE void bh_resolve_fast_tables(void) {
    uint32_t total_fast = 0u;
    memset(s_fast_tables, 0, sizeof s_fast_tables);
    memset(s_fast_table_counts, 0, sizeof s_fast_table_counts);
    for (int t = 0; t < BLOOD_FTBL_COUNT; t++) {
        const BhFastTableDesc* desc = &s_fast_table_descs[t];
        if (!s_mod_on[desc->mod]) continue;
        fn_blood_fast_kernel_addr_t addr_fn =
            (fn_blood_fast_kernel_addr_t)bh_sym(s_dll, desc->addr_sym);
        if (!addr_fn) continue;
        uint32_t n = desc->fixed_count;
        if (desc->count_sym) {
            fn_blood_fast_kernel_count_t cnt_fn =
                (fn_blood_fast_kernel_count_t)bh_sym(s_dll, desc->count_sym);
            n = cnt_fn ? cnt_fn() : 0u;
        }
        if (n > BH_FAST_TABLE_MAX_SLOTS) n = BH_FAST_TABLE_MAX_SLOTS;
        uint32_t resolved = 0u;
        for (uint32_t s = 0u; s < n; s++) {
            uint64_t p = addr_fn(s);
            if (p != 0u) {
                s_fast_tables[(size_t)t * BH_FAST_TABLE_MAX_SLOTS + s] = (void*)(uintptr_t)p;
                resolved++;
            }
        }
        s_fast_table_counts[t] = resolved;
        total_fast += resolved;
    }
    bh_atomic_store_u32_rel(&s_fast_kernel_total, total_fast);
}

BH_NOINLINE void blood_hybrid_init(void) {
    if (bh_atomic_load_int_acq(&s_inited)) return;
    bh_init_lock();
    if (bh_atomic_load_int_acq(&s_inited)) { bh_init_unlock(); return; }

    const char* diag_env = getenv("BLOOD_DIAG");
    s_diag_on = (diag_env && diag_env[0] == '1') ? 1 : 0;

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

    uint32_t bridge_ver = 0u;
    s_dll = bh_load_native_dll();
    if (s_dll) {
        fn_blood_ver_t ver_fn = (fn_blood_ver_t)bh_sym(s_dll, "blood_bridge_version");
        fn_blood_thread_t enter_fn = (fn_blood_thread_t)bh_sym(s_dll, "blood_thread_enter");
        bh_atomic_store_ptr_rel(&s_fn_ver, ver_fn);
        bh_atomic_store_ptr_rel(&s_fn_thread_enter, enter_fn);
        bh_atomic_store_ptr_rel(&s_fn_last_trap, bh_sym(s_dll, "blood_last_trap_code"));
        bh_atomic_store_ptr_rel(&s_fn_mod_count, bh_sym(s_dll, "blood_bridge_module_count"));
        if (ver_fn) {
            bh_ensure_thread();
            bridge_ver = ver_fn();
            s_loaded = (bridge_ver >= 1u);
        }
        /* Publish module-specific function pointers ONLY when that module is active,
         * so hot wrappers skip blood_hybrid_enabled()/s_loaded/s_mod_on checks. */
        #define BH_PUB(dst, sym, mod) \
            bh_atomic_store_ptr_rel(&(dst), (s_loaded && s_mod_on[(mod)]) ? bh_sym(s_dll, (sym)) : NULL)

        BH_PUB(s_fn_resolve_nid,   "blood_resolve_nid_name",             BLOOD_MOD_NID_DB);
        BH_PUB(s_fn_compute_nid,   "blood_compute_ps3_nid",              BLOOD_MOD_SFO_CRYPTO);
        BH_PUB(s_fn_sha1,          "blood_sha1_hash",                    BLOOD_MOD_SFO_CRYPTO);
        BH_PUB(s_fn_vp_inputs,     "blood_rsx_vp_analyze_inputs",        BLOOD_MOD_RSX_VP_SHADER);
        BH_PUB(s_fn_vp_hlsl,       "blood_rsx_vp_decompile_hlsl",        BLOOD_MOD_RSX_VP_SHADER);
        BH_PUB(s_fn_fp_hlsl_ex,    "blood_rsx_fp_decompile_hlsl_ex",     BLOOD_MOD_RSX_FP_SHADER);
        BH_PUB(s_fn_audio_mix,     "blood_audio_mix_port_be_f32",        BLOOD_MOD_HLE_AUDIO);
        BH_PUB(s_fn_audio_acc,     "blood_audio_accumulate_f32x4",       BLOOD_MOD_HLE_AUDIO);
        BH_PUB(s_fn_audio_clamp,   "blood_audio_clamp_f32x4",            BLOOD_MOD_HLE_AUDIO);
        BH_PUB(s_fn_rtc_leap,      "blood_rtc_is_leap_year",             BLOOD_MOD_HLE_SYSTEM);
        BH_PUB(s_fn_rtc_dim,       "blood_rtc_get_days_in_month",        BLOOD_MOD_HLE_SYSTEM);
        BH_PUB(s_fn_rtc_dow,       "blood_rtc_get_day_of_week",          BLOOD_MOD_HLE_SYSTEM);
        BH_PUB(s_fn_rtc_u2t,       "blood_rtc_unix_to_tick",             BLOOD_MOD_HLE_SYSTEM);
        BH_PUB(s_fn_rtc_t2u,       "blood_rtc_tick_to_unix",             BLOOD_MOD_HLE_SYSTEM);
        BH_PUB(s_fn_rtc_t2dt,      "blood_rtc_tick_to_datetime",         BLOOD_MOD_HLE_SYSTEM);
        BH_PUB(s_fn_rtc_dt2t,      "blood_rtc_datetime_to_tick",         BLOOD_MOD_HLE_SYSTEM);
        BH_PUB(s_fn_vfs_norm,      "blood_vfs_join_normalize_path",      BLOOD_MOD_HLE_FS);
        BH_PUB(s_fn_pad_stick,     "blood_pad_stick_to_u8",              BLOOD_MOD_HLE_INPUT);
        BH_PUB(s_fn_spurs_ef_match,"blood_spurs_event_flag_match",       BLOOD_MOD_HLE_SPURS);
        BH_PUB(s_fn_spurs_ef_recv, "blood_spurs_event_flag_received",    BLOOD_MOD_HLE_SPURS);
        BH_PUB(s_fn_lv2_ef_match,  "blood_lv2_event_flag_match",         BLOOD_MOD_SYSCALLS);
        BH_PUB(s_fn_lv2_us2ticks,  "blood_lv2_timebase_us_to_ticks",     BLOOD_MOD_SYSCALLS);
        BH_PUB(s_fn_png_info,      "blood_png_decode_info",              BLOOD_MOD_HLE_CODEC);
        BH_PUB(s_fn_png_rgba,      "blood_png_decode_rgba",              BLOOD_MOD_HLE_CODEC);
        BH_PUB(s_fn_jpg_info,      "blood_jpg_decode_info",              BLOOD_MOD_HLE_CODEC);
        BH_PUB(s_fn_jpg_rgba,      "blood_jpg_decode_rgba",              BLOOD_MOD_HLE_CODEC);
        BH_PUB(s_fn_rsx_hash_rs,   "blood_rsx_hash_render_state",        BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_topo_cnt,  "blood_rsx_topology_index_count",     BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_topo_exp,  "blood_rsx_expand_topology_indices",  BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_part_sz,   "blood_rsx_particle_size",            BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_sfmt,      "blood_rsx_surface_format_from_rsx",  BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_log2c,     "blood_rsx_log2_ceil",                BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_swz_off,   "blood_rsx_swizzle_offset",           BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_tlay,      "blood_rsx_texture_layout_pitched",   BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_cube_st,   "blood_rsx_texture_cube_face_stride", BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_tdec,      "blood_rsx_texture_decode",           BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_vattr_sz,  "blood_rsx_vertex_attrib_size",       BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_velem_i,   "blood_rsx_vertex_element_index",     BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_vdec,      "blood_rsx_vertex_decode_element",    BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_vbatch,    "blood_rsx_vertex_decode_batch",      BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_tc_up,     "blood_rsx_tc_packet_upload",         BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_tpitch,    "blood_rsx_get_tiled_pitch_size",     BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_ppu_lflags,    "blood_ppu_mem_line_flags",           BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_ppu_fst,       "blood_ppu_mem_is_fast_store",        BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_ppu_fld32,     "blood_ppu_mem_is_fast_load32",       BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_ppu_rlwinm,    "blood_ppu_rlwinm",                   BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_ppu_cntlzw,    "blood_ppu_cntlzw",                   BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_spu_mfc_cls,   "blood_spu_mfc_classify",             BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_spu_ch_mfc,    "blood_spu_channel_is_mfc",           BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_spu_shufb,     "blood_spu_shufb",                    BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_spu_ec2c0_f620,"blood_spu_eC2C0_F620",               BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_ppu_47b898,    "blood_ppu_47B898_table_search",      BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_ppu_0041d028,  "blood_ppu_0041D028",                 BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_ppu_004bcb70,  "blood_ppu_004BCB70",                 BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_spu_28f0,      "blood_spu_28F0",                     BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_spu_2930,      "blood_spu_2930",                     BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_rsx_vtx_bswap, "blood_rsx_vtx_bswap_unpack",         BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_cnt_keys,  "blood_rsx_count_key_transitions",    BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_spu_4210_sort,      "blood_spu_e3D90_4210_sort",          BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_spu_5334_cull,      "blood_spu_5334_qaabb_cull",          BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_ppu_drawlist_sort,  "blood_ppu_drawlist_sort",            BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_ppu_spurs_stamp,    "blood_ppu_spurs_stamp_and_zero_done",BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_ppu_spurs_scan,     "blood_ppu_spurs_scan_done_window",   BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_ppu_spurs_topo,     "blood_ppu_spurs_topo_pack_chain",    BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_spu_e3d90_walk,     "blood_spu_e3d90_walk_all",           BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_rsx_vcb_mark,       "blood_rsx_vcb_mark_dirty_range",     BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_vcb_diff,       "blood_rsx_vcb_diff_and_copy_masked", BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_vcb_copy,       "blood_rsx_vcb_copy_used_consts",           BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_gcm_bswap,      "blood_rsx_gcm_bswap_u32_batch",            BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_gcm_tc,         "blood_rsx_gcm_upload_transform_consts_be", BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_rsx_gcm_scan,       "blood_rsx_gcm_prescan_packets",            BLOOD_MOD_RSX_RENDERER);
        BH_PUB(s_fn_ppu_scene_drain,    "blood_ppu_scene_bucket_drain",             BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_ppu_scene_walk,     "blood_ppu_scene_intrusive_unlink_walk",    BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_ppu_scene_dist,     "blood_ppu_scene_sphere_dist_batch",        BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_spu_edf40_loop,     "blood_spu_edf40_stream_loop",              BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_spu_edf40_10318_fused, "blood_spu_edf40_10318_fused",           BLOOD_MOD_PPU_SPU_CPU);
        BH_PUB(s_fn_spu_edf40_102e0_fused, "blood_spu_edf40_102e0_fused",           BLOOD_MOD_PPU_SPU_CPU);
        #undef BH_PUB

        /* Resolve the zero-firewall signal-safe @c_fn entries once; fall back
         * cleanly to the @export trap-firewall symbols if unavailable. */
        if (s_loaded && s_mod_on[BLOOD_MOD_PPU_SPU_CPU]) {
            fn_blood_fast_kernel_addr_t fast_addr =
                (fn_blood_fast_kernel_addr_t)bh_sym(s_dll, "blood_fast_kernel_addr");
            void* fast_loop = NULL;
            void* fast_10318 = NULL;
            void* fast_102e0 = NULL;
            void* fast_drawlist = NULL;
            void* fast_e3d90 = NULL;
            if (fast_addr) {
                uint64_t a0 = fast_addr(0u);
                uint64_t a1 = fast_addr(1u);
                uint64_t a2 = fast_addr(2u);
                uint64_t a3 = fast_addr(3u);
                uint64_t a4 = fast_addr(4u);
                if (a0 != 0u) fast_loop = (void*)(uintptr_t)a0;
                if (a1 != 0u) fast_10318 = (void*)(uintptr_t)a1;
                if (a2 != 0u) fast_102e0 = (void*)(uintptr_t)a2;
                if (a3 != 0u) fast_drawlist = (void*)(uintptr_t)a3;
                if (a4 != 0u) fast_e3d90 = (void*)(uintptr_t)a4;
            }
            bh_atomic_store_ptr_rel(&s_fn_spu_edf40_loop_fast,
                fast_loop ? fast_loop : (void*)s_fn_spu_edf40_loop);
            bh_atomic_store_ptr_rel(&s_fn_spu_edf40_10318_fast,
                fast_10318 ? fast_10318 : (void*)s_fn_spu_edf40_10318_fused);
            bh_atomic_store_ptr_rel(&s_fn_spu_edf40_102e0_fast,
                fast_102e0 ? fast_102e0 : (void*)s_fn_spu_edf40_102e0_fused);
            bh_atomic_store_ptr_rel(&s_fn_ppu_drawlist_sort_fast,
                fast_drawlist ? fast_drawlist : (void*)s_fn_ppu_drawlist_sort);
            bh_atomic_store_ptr_rel(&s_fn_spu_e3d90_walk_fast,
                fast_e3d90 ? fast_e3d90 : (void*)s_fn_spu_e3d90_walk);
        }

        /* Resolve all zero-firewall @c_fn(signal_safe: true) fast-kernel bridge tables once. */
        if (s_loaded) {
            bh_resolve_fast_tables();
        }
    }

    /* Count host-side Blood modules (launcher, desktop, settings, doctor) + active runtime modules */
    u32 cnt = 4;
    for (int i = 0; i < BLOOD_MOD_COUNT; i++) {
        int active = (s_loaded && s_mod_on[i]) ? 1 : 0;
        s_mod_active[i] = active;
        if (s_mod_on[i]) cnt++;
    }
    s_total_blood_ui_mods = cnt;

    if (s_loaded) {
        fprintf(stderr, "[BLOOD-NATIVE] Loaded ps3_blood_bridge in-process (v%u, %u/%u subsystems, %u zero-firewall kernels)\n",
                bridge_ver, s_total_blood_ui_mods, s_total_ui_mods,
                (unsigned)bh_atomic_load_u32_acq(&s_fast_kernel_total));
    } else {
#ifdef _WIN32
        fprintf(stderr, "[BLOOD-NATIVE] ps3_blood_bridge.dll not found (err=%lu) -> Legacy fallback\n",
                (unsigned long)GetLastError());
#else
        fprintf(stderr, "[BLOOD-NATIVE] ps3_blood_bridge.dll not found -> Legacy fallback\n");
#endif
    }

    bh_atomic_store_int_rel(&s_inited, 1);
    bh_init_unlock();
}

BH_NOINLINE BH_NOSSP void blood_hybrid_shutdown(void) {
    if (s_loaded) {
        unsigned long long c[BH_CAT_COUNT], total = 0;
        bh_collect_stats(c, &total);
        fprintf(stderr, "[BLOOD-NATIVE] Summary: total=%llu (VP=%llu FP=%llu NID=%llu AUD=%llu RTC=%llu FS=%llu PAD=%llu SPURS=%llu LV2=%llu CODEC=%llu RSX=%llu CPU=%llu fallbacks=%llu)\n",
                total, c[BH_CAT_VP], c[BH_CAT_FP], c[BH_CAT_NID], c[BH_CAT_AUDIO], c[BH_CAT_RTC],
                c[BH_CAT_FS], c[BH_CAT_INPUT], c[BH_CAT_SPURS], c[BH_CAT_LV2], c[BH_CAT_CODEC],
                c[BH_CAT_RSX], c[BH_CAT_CPU], bh_atomic_load_u64_rlx(&s_fallbacks));
    }
}

int blood_hybrid_enabled(blood_module_id mod) {
    if (__builtin_expect(!bh_atomic_load_int_acq(&s_inited), 0)) blood_hybrid_init();
    if ((unsigned)mod >= (unsigned)BLOOD_MOD_COUNT) return 0;
    return s_mod_active[mod];
}

int blood_hybrid_connected(void) {
    if (__builtin_expect(!bh_atomic_load_int_acq(&s_inited), 0)) blood_hybrid_init();
    return s_loaded;
}

int blood_hybrid_hud_badge(char* out, size_t out_cap) {
    (void)out;
    (void)out_cap;
    return 0;
}

/* Lock-free per-slot seqlock cache for resolved PS3 NID names (avoids rebuilding
 * ps3_nid_db.NidDatabase.builtin() on repeated lookups). */
typedef struct {
    uint32_t seq;
    uint32_t nid;
    uint32_t len;
    char name[116];
} BhNidCacheSlot;

static BH_ALIGN64 BhNidCacheSlot s_nid_cache[512];

/* Fixed 116-byte cache-line name copy: overlapping tail stores cover the
 * non-multiple-of-vector remainder without a scalar/libcall tail. */
static inline void bh_copy_nid_name(char out_name[116], const BhNidCacheSlot* e)
{
#if defined(BH_HAVE_AVX2)
    const __m256i a = _mm256_loadu_si256((const __m256i*)(const void*)(e->name + 0));
    const __m256i b = _mm256_loadu_si256((const __m256i*)(const void*)(e->name + 32));
    const __m256i c = _mm256_loadu_si256((const __m256i*)(const void*)(e->name + 64));
    const __m256i d = _mm256_loadu_si256((const __m256i*)(const void*)(e->name + 84));
    _mm256_storeu_si256((__m256i*)(void*)(out_name + 0), a);
    _mm256_storeu_si256((__m256i*)(void*)(out_name + 32), b);
    _mm256_storeu_si256((__m256i*)(void*)(out_name + 64), c);
    _mm256_storeu_si256((__m256i*)(void*)(out_name + 84), d);
#elif defined(BH_HAVE_SSE2)
    const __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(e->name + 0));
    const __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(e->name + 16));
    const __m128i c = _mm_loadu_si128((const __m128i*)(const void*)(e->name + 32));
    const __m128i d = _mm_loadu_si128((const __m128i*)(const void*)(e->name + 48));
    const __m128i f = _mm_loadu_si128((const __m128i*)(const void*)(e->name + 64));
    const __m128i g = _mm_loadu_si128((const __m128i*)(const void*)(e->name + 80));
    const __m128i h = _mm_loadu_si128((const __m128i*)(const void*)(e->name + 96));
    const __m128i i = _mm_loadu_si128((const __m128i*)(const void*)(e->name + 100));
    _mm_storeu_si128((__m128i*)(void*)(out_name + 0), a);
    _mm_storeu_si128((__m128i*)(void*)(out_name + 16), b);
    _mm_storeu_si128((__m128i*)(void*)(out_name + 32), c);
    _mm_storeu_si128((__m128i*)(void*)(out_name + 48), d);
    _mm_storeu_si128((__m128i*)(void*)(out_name + 64), f);
    _mm_storeu_si128((__m128i*)(void*)(out_name + 80), g);
    _mm_storeu_si128((__m128i*)(void*)(out_name + 96), h);
    _mm_storeu_si128((__m128i*)(void*)(out_name + 100), i);
#elif defined(BH_HAVE_NEON)
    const uint8x16_t a = vld1q_u8((const uint8_t*)(const void*)(e->name + 0));
    const uint8x16_t b = vld1q_u8((const uint8_t*)(const void*)(e->name + 16));
    const uint8x16_t c = vld1q_u8((const uint8_t*)(const void*)(e->name + 32));
    const uint8x16_t d = vld1q_u8((const uint8_t*)(const void*)(e->name + 48));
    const uint8x16_t f = vld1q_u8((const uint8_t*)(const void*)(e->name + 64));
    const uint8x16_t g = vld1q_u8((const uint8_t*)(const void*)(e->name + 80));
    const uint8x16_t h = vld1q_u8((const uint8_t*)(const void*)(e->name + 96));
    const uint8x16_t i = vld1q_u8((const uint8_t*)(const void*)(e->name + 100));
    vst1q_u8((uint8_t*)(void*)(out_name + 0), a);
    vst1q_u8((uint8_t*)(void*)(out_name + 16), b);
    vst1q_u8((uint8_t*)(void*)(out_name + 32), c);
    vst1q_u8((uint8_t*)(void*)(out_name + 48), d);
    vst1q_u8((uint8_t*)(void*)(out_name + 64), f);
    vst1q_u8((uint8_t*)(void*)(out_name + 80), g);
    vst1q_u8((uint8_t*)(void*)(out_name + 96), h);
    vst1q_u8((uint8_t*)(void*)(out_name + 100), i);
#else
    memcpy(out_name, e->name, sizeof(e->name));
#endif
}

/* Cold miss/cache-fill path: outlined so a cache hit is a leaf probe with a
 * single direct copy (speculative copy + post-validation recheck) and no
 * stack temporary/canary or callee-saved spills. */
static BH_COLD_NOINLINE BH_NOSSP int bh_resolve_nid_miss(u32 nid, char* out_name, size_t out_cap,
                                                BhNidCacheSlot* e) {
    fn_blood_resolve_nid_t fn =
        (fn_blood_resolve_nid_t)bh_atomic_load_ptr_acq((void* const*)&s_fn_resolve_nid);
    if (!fn) {
        fn = (fn_blood_resolve_nid_t)bh_get_fn_slow((void* const*)&s_fn_resolve_nid);
        if (!fn) return 0;
    }
    bh_ensure_thread();
    int32_t n = fn(nid, (uint8_t*)out_name, out_cap);
    if (n <= 0) return 0;
    if ((size_t)n < sizeof(e->name)) {
        uint32_t seq = bh_atomic_load_u32_acq(&e->seq);
        if ((seq & 1u) == 0u && bh_cas_u32(&e->seq, seq, seq + 1u)) {
            e->nid = nid;
            e->len = (uint32_t)n;
            memcpy(e->name, out_name, (size_t)n);
            e->name[n] = '\0';
            bh_atomic_store_u32_rel(&e->seq, seq + 2u);
        }
    }
    bh_stat_inc_if_diag(BH_CAT_NID);
    return 1;
}

/* Rare caller buffers smaller than a full cache-line name: keep the
 * variable-length copy libcall out of the hot function's register allocation. */
static BH_COLD_NOINLINE BH_NOSSP int bh_resolve_nid_small(u32 nid, char* out_name, size_t out_cap,
                                                 BhNidCacheSlot* e) {
    uint32_t s0 = bh_atomic_load_u32_acq(&e->seq);
    if ((s0 & 1u) == 0u && s0 != 0u && e->nid == nid) {
        uint32_t clen = e->len;
        if (clen > 0u && clen < sizeof(e->name) && (size_t)clen + 1u <= out_cap) {
            memcpy(out_name, e->name, (size_t)clen + 1u);
            if (bh_atomic_load_u32_acq(&e->seq) == s0) {
                bh_ensure_thread();
                bh_stat_inc_if_diag(BH_CAT_NID);
                return 1;
            }
        }
    }
    return bh_resolve_nid_miss(nid, out_name, out_cap, e);
}

int blood_hybrid_resolve_nid(u32 nid, char* out_name, size_t out_cap) {
    if (!out_name || out_cap < 2) return 0;

    uint32_t slot = (nid ^ (nid >> 9) ^ (nid >> 18)) & 511u;
    BhNidCacheSlot* e = &s_nid_cache[slot];
    uint32_t s0 = bh_atomic_load_u32_acq(&e->seq);
    if (__builtin_expect((s0 & 1u) == 0u && s0 != 0u && e->nid == nid, 1)) {
        if (__builtin_expect(out_cap >= sizeof(e->name), 1)) {
            /* Fixed-size inline copy (callers size name buffers >= 116);
             * length validation is only needed by the small-buffer fallback,
             * since every committed cache fill has a valid length. */
            bh_copy_nid_name(out_name, e);
            if (bh_atomic_load_u32_acq(&e->seq) == s0)
                return bh_done(BH_CAT_NID);
        } else {
            return bh_resolve_nid_small(nid, out_name, out_cap, e);
        }
    }
    return bh_resolve_nid_miss(nid, out_name, out_cap, e);
}

int blood_hybrid_compute_nid(const char* name, u32* out_nid) {
    if (!name || !out_nid) return 0;
    BH_GET_FN(s_fn_compute_nid, fn_blood_compute_nid_t);
    size_t len = strlen(name);
    if (len == 0) return 0;
    bh_ensure_thread();
    uint32_t nid = fn((const uint8_t*)name, len);
    /* Blood cdylib traps always return 0; skip the extra cross-DSO TLS call on non-zero NIDs. */
    if (__builtin_expect(nid == 0u, 0)) {
        fn_blood_trap_t trap_fn = (fn_blood_trap_t)bh_atomic_load_ptr_acq((void* const*)&s_fn_last_trap);
        if (trap_fn && trap_fn() != 0) return 0;
    }
    *out_nid = nid;
    bh_stat_inc_if_diag(BH_CAT_OTHER);
    return 1;
}

int blood_hybrid_sha1(const u8* data, u32 len, u8 out20[20]) {
    if (!data || !out20) return 0;
    BH_GET_FN(s_fn_sha1, fn_blood_sha1_t);
    bh_ensure_thread();
    int32_t n = fn(data, (size_t)len, out20, 20u);
    if (n != 20) return 0;
    bh_stat_inc_if_diag(BH_CAT_OTHER);
    return 1;
}

/* Fused VP ucode length scan + FNV-1a cache key: walks 16-byte blocks once,
 * hashing both 8-byte words in the block and stopping on the same end marker
 * as bh_vp_ucode_bytes, so the cache probe reads the ucode only once. */
static u64 bh_vp_scan_hash(const u8* ucode, u32 max_bytes, u32* out_send_bytes) {
    u64 h = 14695981039346656037ULL;
    const u32 cap = max_bytes < 16384u ? max_bytes : 16384u;
    u32 off = 0u;
    while (off + 16u <= cap) {
        u64 w0, w1;
        memcpy(&w0, ucode + off, 8);
        memcpy(&w1, ucode + off + 8, 8);
        h ^= w0;
        h *= 1099511628211ULL;
        h ^= w1;
        h *= 1099511628211ULL;
        /* Byte 12 lives in the already-loaded w1 on little-endian hosts. */
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        const int end = (read_le32(ucode + off + 12u) & 1u) != 0;
#else
        const int end = ((w1 >> 32) & 1u) != 0;
#endif
        off += 16u;
        if (__builtin_expect(end, 0)) break;
    }
    *out_send_bytes = off;
    return h;
}

static u32 bh_vp_ucode_bytes(const u8* ucode, u32 max_bytes) {
    const u32 cap = max_bytes < 16384u ? max_bytes : 16384u;
    u32 send_bytes = 0;
    for (u32 off = 0; off + 16u <= cap; off += 16u) {
        send_bytes = off + 16u;
        if (read_le32(ucode + off + 12u) & 1u) break;
    }
    return send_bytes;
}

typedef struct {
    uint32_t seq;
    u32 len;
    u64 hash;
    u32 input_mask;
    int instrs;
    int exact;
    u32 _pad[8]; /* 32B -> 64B cache-line-isolated cache slot */
} BhVpInputsCache;

static BH_ALIGN64 BhVpInputsCache s_vp_in_cache[256];

/* Cold VP analyze miss/cache-fill path: outlined so the hit probe is a leaf
 * scan+probe with no bridge call, fn register or stack canary. Also handles
 * lazy init/symbol resolution so the hot path never loads the bridge slot. */
static BH_COLD_NOINLINE BH_NOSSP int bh_vp_analyze_miss(const u8* ucode, u32 send_bytes, u64 h,
                                               BhVpInputsCache* e,
                                               u32* out_input_mask, int* out_exact) {
    fn_blood_vp_inputs_t fn =
        (fn_blood_vp_inputs_t)bh_atomic_load_ptr_acq((void* const*)&s_fn_vp_inputs);
    if (!fn) {
        fn = (fn_blood_vp_inputs_t)bh_get_fn_slow((void* const*)&s_fn_vp_inputs);
        if (!fn) return -1;
    }
    bh_ensure_thread();
    uint32_t mask = 0, exact = 0;
    int32_t instrs = fn(ucode, (size_t)send_bytes, &mask, 1u, &exact, 1u);
    if (instrs <= 0) return -1;
    uint32_t seq = bh_atomic_load_u32_acq(&e->seq);
    if ((seq & 1u) == 0u && bh_cas_u32(&e->seq, seq, seq + 1u)) {
        e->hash = h;
        e->len = send_bytes;
        e->input_mask = mask;
        e->instrs = (int)instrs;
        e->exact = (int)exact;
        bh_atomic_store_u32_rel(&e->seq, seq + 2u);
    }
    if (out_input_mask) *out_input_mask = mask;
    if (out_exact) *out_exact = (int)exact;
    bh_stat_inc_if_diag(BH_CAT_OTHER);
    return (int)instrs;
}

int blood_hybrid_vp_analyze_inputs(const u8* ucode, u32 max_bytes,
                                   u32* out_input_mask, int* out_exact) {
    if (!ucode || max_bytes < 16) return -1;
    u32 send_bytes = 0u;
    u64 h = bh_vp_scan_hash(ucode, max_bytes, &send_bytes);
    if (send_bytes < 16u) return -1;

    u32 slot = (u32)((h ^ (h >> 32)) & 255u);
    BhVpInputsCache* e = &s_vp_in_cache[slot];
    uint32_t s0 = bh_atomic_load_u32_acq(&e->seq);
    if (__builtin_expect((s0 & 1u) == 0u && s0 != 0u, 1)) {
        u64 eh = e->hash;
        u32 elen = e->len;
        if (__builtin_expect(eh == h && elen == send_bytes, 1)) {
            /* Committed fills always have instrs > 0; copy outputs before the
             * seqlock recheck confirms the snapshot is stable. */
            int einstrs = e->instrs;
            u32 emask = e->input_mask;
            int eexact = e->exact;
            if (bh_atomic_load_u32_acq(&e->seq) == s0) {
                if (out_input_mask) *out_input_mask = emask;
                if (out_exact) *out_exact = eexact;
                return einstrs;
            }
        }
    }
    return bh_vp_analyze_miss(ucode, send_bytes, h, e, out_input_mask, out_exact);
}

int blood_hybrid_vp_decompile(const u8* ucode, u32 max_bytes,
                              u32 vtex_mask, u32 branch_base,
                              char* out, u32 out_size) {
    if (!ucode || !out || out_size < 64 || max_bytes < 16)
        return -1;
    BH_GET_FN_RET(s_fn_vp_hlsl, fn_blood_vp_hlsl_t, -1);
    u32 send_bytes = bh_vp_ucode_bytes(ucode, max_bytes);
    if (send_bytes < 16u) return -1;

    bh_ensure_thread();
    int32_t instrs = fn(ucode, (size_t)send_bytes, vtex_mask, branch_base,
                        (uint8_t*)out, (size_t)out_size);
    if (instrs <= 0) return -1;
    bh_stat_inc_if_diag(BH_CAT_VP);
    return (int)instrs;
}

static u32 bh_fp_ucode_bytes(const u8* ucode, u32 max_bytes) {
    const u32 cap = max_bytes > 8192u ? 8192u : max_bytes;
    u32 off = 0;
    while (off + 16u <= cap) {
        const u8* p = ucode + off;
        /* Only the low bits of the swapped-endian words are tested:
         * w1/w2/w3 & 3 == p[5]/p[9]/p[13] & 3, w0 & 1 == p[1] & 1. */
        const int w0_end = (p[1] & 1u) != 0;
        const unsigned skip = ((((unsigned)p[5] ^ 2u) |
                                ((unsigned)p[9] ^ 2u) |
                                ((unsigned)p[13] ^ 2u)) & 3u) == 0u;
        off += 16u;
        if (skip) {
            if (off + 16u > cap) break;
            off += 16u;
        }
        if (w0_end) break;
    }
    return off >= 16u ? off : cap;
}

BH_NOSSP int blood_hybrid_fp_decompile(const u8* ucode, u32 max_bytes,
                              u32 ctrl, u32 tex_cube_mask, int buffered,
                              char* out, u32 out_size, u32* out_const_count) {
    if (!ucode || !out || out_size < 64 || max_bytes < 16)
        return -1;
    BH_GET_FN_RET(s_fn_fp_hlsl_ex, fn_blood_fp_hlsl_ex_t, -1);
    u32 send_bytes = bh_fp_ucode_bytes(ucode, max_bytes);
    uint32_t kcount = 0;

    bh_ensure_thread();
    int32_t instrs = fn(ucode, (size_t)send_bytes, ctrl,
                        tex_cube_mask & 0xFFFFu, buffered ? 1u : 0u,
                        (uint8_t*)out, (size_t)out_size, &kcount, 1u);
    if (instrs <= 0) return -1;
    if (out_const_count) *out_const_count = kcount;
    bh_stat_inc_if_diag(BH_CAT_FP);
    return (int)instrs;
}

/* --- Native Blood HLE Audio SIMD Mixer (lock-free, zero alloc) --- */

int blood_hybrid_audio_mix_port_be_f32(const float* src_be, u32 nch, float level,
                                       float* dst_stereo, u32 nsamples) {
    if (!src_be || !dst_stereo) return 0;
    BH_GET_FN(s_fn_audio_mix, fn_blood_audio_mix_t);
    bh_ensure_thread();
    int32_t r = fn((const uint8_t*)src_be, (size_t)nsamples * (size_t)nch * 4u,
                   nch, level, dst_stereo, (size_t)nsamples * 2u, nsamples);
    if (r <= 0) return 0;
    bh_stat_inc_if_diag(BH_CAT_AUDIO);
    return 1;
}

int blood_hybrid_audio_accumulate_f32x4(float* acc, const float* src, u32 count) {
    if (!acc || !src) return 0;
    BH_GET_FN(s_fn_audio_acc, fn_blood_audio_acc_t);
    bh_ensure_thread();
    fn(acc, (size_t)count, src, (size_t)count);
    return 1;
}

int blood_hybrid_audio_clamp_f32x4(float* buf, u32 count) {
    if (!buf) return 0;
    BH_GET_FN(s_fn_audio_clamp, fn_blood_audio_clamp_t);
    bh_ensure_thread();
    (void)fn(buf, (size_t)count);
    return 1;
}

/* --- Native Blood HLE System RTC (lock-free, zero alloc) --- */

int blood_hybrid_rtc_is_leap_year(int year, int* out_leap) {
    if (!out_leap) return 0;
    BH_GET_FN(s_fn_rtc_leap, fn_blood_rtc_leap_t);
    bh_ensure_thread();
    *out_leap = (int)fn((int32_t)year);
    bh_stat_inc_if_diag(BH_CAT_RTC);
    return 1;
}

int blood_hybrid_rtc_get_days_in_month(int year, int month, int* out_days) {
    if (!out_days) return 0;
    BH_GET_FN(s_fn_rtc_dim, fn_blood_rtc_dim_t);
    bh_ensure_thread();
    *out_days = (int)fn((int32_t)year, (int32_t)month);
    bh_stat_inc_if_diag(BH_CAT_RTC);
    return 1;
}

int blood_hybrid_rtc_get_day_of_week(int year, int month, int day, int* out_dow) {
    if (!out_dow) return 0;
    BH_GET_FN(s_fn_rtc_dow, fn_blood_rtc_dow_t);
    bh_ensure_thread();
    *out_dow = (int)fn((int32_t)year, (int32_t)month, (int32_t)day);
    bh_stat_inc_if_diag(BH_CAT_RTC);
    return 1;
}

int blood_hybrid_rtc_unix_to_tick(s64 unix_sec, u64* out_tick) {
    if (!out_tick) return 0;
    BH_GET_FN(s_fn_rtc_u2t, fn_blood_rtc_u2t_t);
    bh_ensure_thread();
    *out_tick = (u64)fn((int64_t)unix_sec);
    bh_stat_inc_if_diag(BH_CAT_RTC);
    return 1;
}

int blood_hybrid_rtc_tick_to_unix(u64 tick, s64* out_unix) {
    if (!out_unix) return 0;
    BH_GET_FN(s_fn_rtc_t2u, fn_blood_rtc_t2u_t);
    bh_ensure_thread();
    *out_unix = (s64)fn((uint64_t)tick);
    bh_stat_inc_if_diag(BH_CAT_RTC);
    return 1;
}

BH_NOSSP int blood_hybrid_rtc_tick_to_datetime(u64 tick, u16* y, u16* mo, u16* d,
                                      u16* h, u16* mi, u16* s, u32* us) {
    BH_GET_FN(s_fn_rtc_t2dt, fn_blood_rtc_t2dt_t);
    bh_ensure_thread();
    uint32_t f[7];
    if (fn((uint64_t)tick, f, 7u) != 0) return 0;
    if (y)  *y  = (u16)f[0];
    if (mo) *mo = (u16)f[1];
    if (d)  *d  = (u16)f[2];
    if (h)  *h  = (u16)f[3];
    if (mi) *mi = (u16)f[4];
    if (s)  *s  = (u16)f[5];
    if (us) *us = (u32)f[6];
    bh_stat_inc_if_diag(BH_CAT_RTC);
    return 1;
}

int blood_hybrid_rtc_datetime_to_tick(u16 y, u16 mo, u16 d, u16 h, u16 mi,
                                      u16 s, u32 us, u64* out_tick) {
    if (!out_tick) return 0;
    BH_GET_FN(s_fn_rtc_dt2t, fn_blood_rtc_dt2t_t);
    bh_ensure_thread();
    *out_tick = (u64)fn(y, mo, d, h, mi, s, us);
    bh_stat_inc_if_diag(BH_CAT_RTC);
    return 1;
}

int blood_hybrid_vfs_join_normalize_path(const char* root, const char* host_rel,
                                         const char* rem, char sep,
                                         char* out_buf, size_t out_cap) {
    if (!root || !host_rel || !rem || !out_buf || out_cap == 0) return 0;
    BH_GET_FN(s_fn_vfs_norm, fn_blood_vfs_norm_t);
    bh_ensure_thread();
    int32_t rc = fn((const uint8_t*)root, strlen(root),
                    (const uint8_t*)host_rel, strlen(host_rel),
                    (const uint8_t*)rem, strlen(rem),
                    (uint8_t)sep, (uint8_t*)out_buf, out_cap);
    if (rc < 0) return 0;
    bh_stat_inc_if_diag(BH_CAT_FS);
    return 1;
}

int blood_hybrid_pad_stick_to_u8(int raw, int deadzone, u8* out_u8) {
    if (!out_u8) return 0;
    BH_GET_FN(s_fn_pad_stick, fn_blood_pad_stick_t);
    bh_ensure_thread();
    *out_u8 = fn((int32_t)raw, (int32_t)deadzone);
    bh_stat_inc_if_diag(BH_CAT_INPUT);
    return 1;
}

int blood_hybrid_spurs_eflag_match(u16 current, u16 pattern, u32 mode, int* out_match) {
    if (!out_match) return 0;
    BH_GET_FN(s_fn_spurs_ef_match, fn_blood_spurs_ef_match_t);
    bh_ensure_thread();
    *out_match = (int)fn((uint16_t)current, (uint16_t)pattern, (uint32_t)mode);
    bh_stat_inc_if_diag(BH_CAT_SPURS);
    return 1;
}

int blood_hybrid_spurs_eflag_received(u16 current, u16 pattern, u32 mode, u16* out_recv) {
    if (!out_recv) return 0;
    BH_GET_FN(s_fn_spurs_ef_recv, fn_blood_spurs_ef_recv_t);
    bh_ensure_thread();
    *out_recv = (u16)fn((uint16_t)current, (uint16_t)pattern, (uint32_t)mode);
    bh_stat_inc_if_diag(BH_CAT_SPURS);
    return 1;
}

int blood_hybrid_lv2_eflag_match(u64 pattern, u64 bitpat, u32 mode, int* out_match) {
    if (!out_match) return 0;
    BH_GET_FN(s_fn_lv2_ef_match, fn_blood_lv2_ef_match_t);
    bh_ensure_thread();
    *out_match = (int)fn((uint64_t)pattern, (uint64_t)bitpat, (uint32_t)mode);
    bh_stat_inc_if_diag(BH_CAT_LV2);
    return 1;
}

int blood_hybrid_lv2_us_to_ticks(u64 usec, u64* out_ticks) {
    if (!out_ticks) return 0;
    BH_GET_FN(s_fn_lv2_us2ticks, fn_blood_lv2_us2ticks_t);
    bh_ensure_thread();
    *out_ticks = (u64)fn((uint64_t)usec);
    bh_stat_inc_if_diag(BH_CAT_LV2);
    return 1;
}

BH_NOSSP int blood_hybrid_png_decode_info(const u8* data, u32 len, u32* w, u32* h,
                                 u32* color_type, u32* bit_depth) {
    if (!data || len < 24u) return 0;
    BH_GET_FN(s_fn_png_info, fn_blood_png_info_t);
    bh_ensure_thread();
    uint32_t whcb[4];
    if (fn(data, (size_t)len, whcb, 4u) != 0) return 0;
    if (w) *w = whcb[0];
    if (h) *h = whcb[1];
    if (color_type) *color_type = whcb[2];
    if (bit_depth) *bit_depth = whcb[3];
    bh_stat_inc_if_diag(BH_CAT_CODEC);
    return 1;
}

BH_NOSSP int blood_hybrid_png_decode_rgba(const u8* data, u32 len, u32 desired_channels,
                                 u8* out_pixels, u32 out_cap, u32* w, u32* h) {
    if (!data || !out_pixels || !out_cap) return 0;
    BH_GET_FN(s_fn_png_rgba, fn_blood_png_rgba_t);
    bh_ensure_thread();
    uint32_t wh[2];
    int32_t rc = fn(data, (size_t)len, desired_channels, out_pixels, (size_t)out_cap, wh, 2u);
    if (rc <= 0) return 0;
    if (w) *w = wh[0];
    if (h) *h = wh[1];
    bh_stat_inc_if_diag(BH_CAT_CODEC);
    return 1;
}

BH_NOSSP int blood_hybrid_jpg_decode_info(const u8* data, u32 len, u32* w, u32* h, u32* comps) {
    if (!data || len < 4u) return 0;
    BH_GET_FN(s_fn_jpg_info, fn_blood_jpg_info_t);
    bh_ensure_thread();
    uint32_t whc[3];
    if (fn(data, (size_t)len, whc, 3u) != 0) return 0;
    if (w) *w = whc[0];
    if (h) *h = whc[1];
    if (comps) *comps = whc[2];
    bh_stat_inc_if_diag(BH_CAT_CODEC);
    return 1;
}

BH_NOSSP int blood_hybrid_jpg_decode_rgba(const u8* data, u32 len, u32 desired_channels,
                                 u8* out_pixels, u32 out_cap, u32* w, u32* h) {
    if (!data || !out_pixels || !out_cap) return 0;
    BH_GET_FN(s_fn_jpg_rgba, fn_blood_jpg_rgba_t);
    bh_ensure_thread();
    uint32_t wh[2];
    int32_t rc = fn(data, (size_t)len, desired_channels, out_pixels, (size_t)out_cap, wh, 2u);
    if (rc <= 0) return 0;
    if (w) *w = wh[0];
    if (h) *h = wh[1];
    bh_stat_inc_if_diag(BH_CAT_CODEC);
    return 1;
}

u32 blood_hybrid_bridge_module_count(void) {
    if (__builtin_expect(!bh_atomic_load_int_acq(&s_inited), 0)) blood_hybrid_init();
    fn_blood_mod_count_t fn = (fn_blood_mod_count_t)bh_atomic_load_ptr_acq((void* const*)&s_fn_mod_count);
    if (!s_loaded || !fn) return s_total_blood_ui_mods;
    bh_ensure_thread();
    return (u32)fn();
}

int blood_hybrid_rsx_hash_render_state(const u32 fields29[29], u64 seed, u64* out_hash) {
    if (!fields29 || !out_hash) return 0;
    BH_GET_FN(s_fn_rsx_hash_rs, fn_blood_rsx_hash_rs_t);
    bh_ensure_thread();
    *out_hash = (u64)fn(fields29, 29u, (uint64_t)seed);
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_topology_index_count(u32 primitive, u32 source_refs,
                                          const u32* cuts, u32 cut_count, u32* out_count) {
    if (!out_count) return 0;
    BH_GET_FN(s_fn_rsx_topo_cnt, fn_blood_rsx_topo_cnt_t);
    bh_ensure_thread();
    *out_count = (u32)fn(primitive, source_refs, cuts, cuts ? (size_t)cut_count : 0u);
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_expand_topology_indices(u32 primitive, u32 source_refs,
                                             const u32* cuts, u32 cut_count,
                                             const u32* occ_to_unique, u32 occ_len,
                                             u32* out_indices, u32 out_cap, int* out_written) {
    if (!out_indices) return 0;
    BH_GET_FN(s_fn_rsx_topo_exp, fn_blood_rsx_topo_exp_t);
    bh_ensure_thread();
    int32_t n = fn(primitive, source_refs,
                   cuts, cuts ? (size_t)cut_count : 0u,
                   occ_to_unique, occ_to_unique ? (size_t)occ_len : 0u,
                   out_indices, (size_t)out_cap);
    if (n < 0) return 0;
    if (out_written) *out_written = (int)n;
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

BH_NOSSP int blood_hybrid_rsx_particle_size(u32* w, u32* h, int enabled, u32 display_w, u32 display_h) {
    if (!w || !h) return 0;
    BH_GET_FN(s_fn_rsx_part_sz, fn_blood_rsx_part_sz_t);
    bh_ensure_thread();
    uint32_t wh[2];
    if (fn(*w, *h, enabled ? 1u : 0u, display_w, display_h, wh, 2u) != 0) return 0;
    *w = wh[0]; *h = wh[1];
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_surface_format_from_rsx(u32 color_format, u32* out_fmt) {
    if (!out_fmt) return 0;
    BH_GET_FN(s_fn_rsx_sfmt, fn_blood_rsx_sfmt_t);
    bh_ensure_thread();
    *out_fmt = (u32)fn(color_format);
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_log2_ceil(u32 v, u32* out_log2) {
    if (!out_log2) return 0;
    BH_GET_FN(s_fn_rsx_log2c, fn_blood_rsx_log2c_t);
    bh_ensure_thread();
    *out_log2 = (u32)fn(v);
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_swizzle_offset(u32 x, u32 y, u32 log2w, u32 log2h, u32* out_off) {
    if (!out_off) return 0;
    BH_GET_FN(s_fn_rsx_swz_off, fn_blood_rsx_swz_off_t);
    bh_ensure_thread();
    *out_off = (u32)fn(x, y, log2w, log2h);
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_texture_layout_pitched(u32 rsx_fmt, u32 w, u32 h, u32 pitch, u32 out11[11]) {
    if (!out11) return 0;
    BH_GET_FN(s_fn_rsx_tlay, fn_blood_rsx_tlay_t);
    bh_ensure_thread();
    if (fn(rsx_fmt, w, h, pitch, out11, 11u) != 0) return 0;
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_texture_cube_face_stride(u32 rsx_fmt, u32 w, u32 h, u32 levels, u32 pitch, u32* out_stride) {
    if (!out_stride) return 0;
    BH_GET_FN(s_fn_rsx_cube_st, fn_blood_rsx_cube_st_t);
    bh_ensure_thread();
    *out_stride = (u32)fn(rsx_fmt, w, h, levels, pitch);
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_texture_decode(u32 rsx_fmt, u32 w, u32 h, u32 pitch, int argb_as_rgba,
                                    const u8* src, size_t src_len, u8* dst, size_t dst_len, u32 dst_pitch) {
    if (!src || !dst) return 0;
    BH_GET_FN(s_fn_rsx_tdec, fn_blood_rsx_tdec_t);
    bh_ensure_thread();
    if (fn(rsx_fmt, w, h, pitch, argb_as_rgba ? 1u : 0u, src, src_len, dst, dst_len, dst_pitch) != 0) return 0;
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_vertex_attrib_size(u32 vtype, u32 num_components, u32* out_size) {
    if (!out_size) return 0;
    BH_GET_FN(s_fn_rsx_vattr_sz, fn_blood_rsx_vattr_sz_t);
    bh_ensure_thread();
    *out_size = (u32)fn(vtype, num_components);
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_vertex_element_index(u32 vertex_id, u32 base_index, u32 frequency, int modulo, u32* out_idx) {
    if (!out_idx) return 0;
    BH_GET_FN(s_fn_rsx_velem_i, fn_blood_rsx_velem_i_t);
    bh_ensure_thread();
    *out_idx = (u32)fn(vertex_id, base_index, frequency, modulo ? 1u : 0u);
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_vertex_decode_element(u32 vtype, u32 size, const u8* src, size_t src_len, float out4[4]) {
    if (!src || !out4) return 0;
    BH_GET_FN(s_fn_rsx_vdec, fn_blood_rsx_vdec_t);
    bh_ensure_thread();
    /* blood_rsx_vertex_decode_element returns 1 on Some(vec4), 0 on None, -1 on short out4. */
    if (fn(vtype, size, src, src_len, out4, 4u) != 1) return 0;
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_vertex_decode_batch(u32 vtype, u32 size, u32 stride,
                                         const u8* src, size_t src_len,
                                         u64 count, float* dst, size_t dst_len,
                                         u64* out_decoded) {
    if (!src || !dst) return 0;
    BH_GET_FN(s_fn_rsx_vbatch, fn_blood_rsx_vbatch_t);
    bh_ensure_thread();
    uint64_t decoded = (uint64_t)fn(vtype, size, stride, src, src_len,
                                    (uint64_t)count, dst, dst_len);
    if (decoded == 0u) return 0;
    if (out_decoded) *out_decoded = (u64)decoded;
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_tc_packet_upload(u32 method, u32 count, const u32* words,
                                      float* constants, u32 state4[4]) {
    if (!words || !constants || !state4) return 0;
    BH_GET_FN(s_fn_rsx_tc_up, fn_blood_rsx_tc_up_t);
    bh_ensure_thread();
    if (fn(method, count, words, (size_t)count, constants, 2048u, state4, 4u) == 0u)
        return 0;
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_get_tiled_pitch_size(u32 size, u32* out_pitch) {
    if (!out_pitch) return 0;
    BH_GET_FN(s_fn_rsx_tpitch, fn_blood_rsx_tpitch_t);
    bh_ensure_thread();
    *out_pitch = (u32)fn(size);
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_ppu_mem_line_flags(u32 addr, u32 fifo_put_addr, int spu_reserved, u8* out_flags) {
    if (!out_flags) return 0;
    BH_GET_FN(s_fn_ppu_lflags, fn_blood_ppu_lflags_t);
    bh_ensure_thread();
    *out_flags = (u8)fn(addr, fifo_put_addr, spu_reserved ? 1u : 0u);
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_ppu_mem_is_fast_store(u32 addr, u32 width_bytes, u32 fifo_put_addr, int spu_reserved, int* out_fast) {
    if (!out_fast) return 0;
    BH_GET_FN(s_fn_ppu_fst, fn_blood_ppu_fst_t);
    bh_ensure_thread();
    *out_fast = (int)fn(addr, width_bytes, fifo_put_addr, spu_reserved ? 1u : 0u);
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_ppu_mem_is_fast_load32(u32 addr, u32 fifo_get_addr, int* out_fast) {
    if (!out_fast) return 0;
    BH_GET_FN(s_fn_ppu_fld32, fn_blood_ppu_fld32_t);
    bh_ensure_thread();
    *out_fast = (int)fn(addr, fifo_get_addr);
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_ppu_rlwinm(u32 v, u32 sh, u32 mb, u32 me, u64* out_val) {
    if (!out_val) return 0;
    BH_GET_FN(s_fn_ppu_rlwinm, fn_blood_ppu_rlwinm_t);
    bh_ensure_thread();
    *out_val = (u64)fn(v, sh, mb, me);
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_ppu_cntlzw(u32 v, u64* out_val) {
    if (!out_val) return 0;
    BH_GET_FN(s_fn_ppu_cntlzw, fn_blood_ppu_cntlzw_t);
    bh_ensure_thread();
    *out_val = (u64)fn(v);
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_spu_mfc_classify(u32 cmd, u32* out_flags) {
    if (!out_flags) return 0;
    BH_GET_FN(s_fn_spu_mfc_cls, fn_blood_spu_mfc_cls_t);
    bh_ensure_thread();
    *out_flags = (u32)fn(cmd);
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_spu_channel_is_mfc(u32 ch, int* out_is_mfc) {
    if (!out_is_mfc) return 0;
    BH_GET_FN(s_fn_spu_ch_mfc, fn_blood_spu_ch_mfc_t);
    bh_ensure_thread();
    *out_is_mfc = (int)fn(ch);
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_spu_shufb(const u8 a16[16], const u8 b16[16], const u8 pat16[16], u8 out16[16]) {
    if (!a16 || !b16 || !pat16 || !out16) return 0;
    BH_GET_FN(s_fn_spu_shufb, fn_blood_spu_shufb_t);
    bh_ensure_thread();
    if (fn(a16, 16u, b16, 16u, pat16, 16u, out16, 16u) != 0) return 0;
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

BH_NOSSP int blood_hybrid_spu_eC2C0_F620(u8* ls, size_t ls_len, u32 addr, u32 size_bytes,
                                const u8 pat16[16], u32 out_state[2]) {
    if (!ls || !pat16) return 0;
    BH_GET_FN(s_fn_spu_ec2c0_f620, fn_blood_spu_ec2c0_f620_t);
    bh_ensure_thread();
    uint32_t dummy[2] = { 0u, 0u };
    int32_t rc = fn(ls, ls_len, addr, size_bytes, pat16, 16u,
                    out_state ? out_state : dummy, 2u);
    if (rc <= 0) return 0;
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_ppu_47B898_table_search(const u8* data_be, size_t data_len,
                                         u32 count, u32 needle, int* out_idx) {
    if (!data_be || !out_idx) return 0;
    BH_GET_FN(s_fn_ppu_47b898, fn_blood_ppu_47b898_t);
    bh_ensure_thread();
    *out_idx = (int)fn(data_be, data_len, count, needle);
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_ppu_0041D028(const u8 slot16[16], u32 target, u32* out_done) {
    if (!slot16 || !out_done) return 0;
    BH_GET_FN(s_fn_ppu_0041d028, fn_blood_ppu_0041d028_t);
    bh_ensure_thread();
    *out_done = (u32)fn(slot16, 16u, target);
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_ppu_004BCB70(u8* dst, size_t dst_len, u32 count, u32 val, int* out_written) {
    if (!dst) return 0;
    BH_GET_FN(s_fn_ppu_004bcb70, fn_blood_ppu_004bcb70_t);
    bh_ensure_thread();
    int32_t rc = fn(dst, dst_len, count, val);
    if (rc < 0) return 0;
    if (out_written) *out_written = (int)rc;
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

BH_NOSSP int blood_hybrid_spu_28F0(u8 ls16[16], u32 out_words[8], int* out_tag) {
    if (!ls16 || !out_tag) return 0;
    BH_GET_FN(s_fn_spu_28f0, fn_blood_spu_28f0_t);
    bh_ensure_thread();
    uint32_t dummy[8] = { 0u };
    *out_tag = (int)fn(ls16, 16u, out_words ? out_words : dummy, 8u);
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_spu_2930(u32 start_bit, u32 bit_len, u32 out8[8]) {
    if (!out8) return 0;
    BH_GET_FN(s_fn_spu_2930, fn_blood_spu_2930_t);
    bh_ensure_thread();
    if (fn(start_bit, bit_len, out8, 8u) != 0) return 0;
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_rsx_vtx_bswap_unpack(const u8* src_be, size_t src_len,
                                      u8* dst_le, size_t dst_len, u64 vec4_count) {
    if (!src_be || !dst_le) return 0;
    BH_GET_FN(s_fn_rsx_vtx_bswap, fn_blood_rsx_vtx_bswap_t);
    bh_ensure_thread();
    if (fn(src_be, src_len, dst_le, dst_len, vec4_count) != 0) return 0;
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_count_key_transitions(const u32* lo, size_t lo_len,
                                           const u32* hi, size_t hi_len,
                                           u64 init_prev, u64* out_count) {
    static const uint32_t k_empty = 0u;
    if (!out_count || hi_len < lo_len) return 0;
    if (lo_len > 0u && (!lo || !hi)) return 0;
    BH_GET_FN(s_fn_rsx_cnt_keys, fn_blood_rsx_cnt_keys_t);
    bh_ensure_thread();
    *out_count = (u64)fn(lo ? lo : &k_empty, lo_len, hi ? hi : &k_empty, hi_len, init_prev);
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

BH_NOSSP int blood_hybrid_spu_e3D90_4210_sort(const u8* in_records, size_t in_len,
                                     u8* out_payloads, size_t out_len,
                                     u8 hdr240[240], u32 count) {
    uint8_t dummy_in = 0u;
    uint8_t dummy_out = 0u;
    if (!hdr240) return 0;
    if (count > 0u && (!in_records || !out_payloads)) return 0;
    BH_GET_FN(s_fn_spu_4210_sort, fn_blood_spu_4210_sort_t);
    bh_ensure_thread();
    if (fn(in_records ? in_records : &dummy_in, in_len,
           out_payloads ? out_payloads : &dummy_out, out_len,
           hdr240, 240u, count) != 0) {
        return 0;
    }
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

BH_NOSSP int blood_hybrid_spu_5334_qaabb_cull(const float planes16[16], const float mat16[16],
                                     const u8* qaabb_bytes, size_t qaabb_len,
                                     u8* vis_out, size_t vis_len, u64 count,
                                     u64* out_visible) {
    uint8_t dummy_q = 0u;
    uint8_t dummy_v = 0u;
    if (!planes16 || !mat16 || !out_visible) return 0;
    if (count > 0u && (!qaabb_bytes || !vis_out)) return 0;
    BH_GET_FN(s_fn_spu_5334_cull, fn_blood_spu_5334_cull_t);
    bh_ensure_thread();
    int64_t vis = fn(planes16, 16u, mat16, 16u,
                     qaabb_bytes ? qaabb_bytes : &dummy_q, qaabb_len,
                     vis_out ? vis_out : &dummy_v, vis_len, count);
    if (vis < 0) return 0;
    *out_visible = (u64)vis;
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_ppu_drawlist_sort(u8* vm, size_t vm_len, u32 list_ea, u32 count, u32 depth_in, u32 size_in) {
    if (!vm || vm_len == 0u) return 0;
    BH_GET_FN(s_fn_ppu_drawlist_sort_fast, fn_blood_ppu_drawlist_sort_t);
    bh_ensure_thread();
    if (fn(vm, vm_len, list_ea, count, depth_in, size_in) != 0) return 0;
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_ppu_spurs_stamp_and_zero_done(u8* vm, size_t vm_len, u32 ptrs_ea, u32 done_ea, u32 job_count) {
    if (!vm || vm_len == 0u) return 0;
    BH_GET_FN(s_fn_ppu_spurs_stamp, fn_blood_ppu_spurs_stamp_t);
    bh_ensure_thread();
    if (fn(vm, vm_len, ptrs_ea, done_ea, job_count) != 0) return 0;
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_ppu_spurs_scan_done_window(const u8* vm, size_t vm_len, u32 done_ea, u32 start_idx, u32 job_count, u64* out_window) {
    if (!vm || vm_len == 0u || !out_window) return 0;
    BH_GET_FN(s_fn_ppu_spurs_scan, fn_blood_ppu_spurs_scan_t);
    bh_ensure_thread();
    *out_window = (u64)fn(vm, vm_len, done_ea, start_idx, job_count);
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_ppu_spurs_topo_pack_chain(u8* vm, size_t vm_len, u32 slot_jobs_ea, u32 state_ea, u32 ids_ea, u32 ptrs_ea, u32 stack_ea, u32 job_count) {
    if (!vm || vm_len == 0u) return 0;
    BH_GET_FN(s_fn_ppu_spurs_topo, fn_blood_ppu_spurs_topo_t);
    bh_ensure_thread();
    if (fn(vm, vm_len, slot_jobs_ea, state_ea, ids_ea, ptrs_ea, stack_ea, job_count) != 0) return 0;
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_spu_e3d90_walk_all(u8* ls, size_t ls_len, const u8* vm, size_t vm_len, u32* out_state, size_t state_len) {
    if (!ls || !vm || !out_state || state_len < 6u) return 0;
    BH_GET_FN(s_fn_spu_e3d90_walk_fast, fn_blood_spu_e3d90_walk_t);
    bh_ensure_thread();
    if (fn(ls, ls_len, vm, vm_len, out_state, state_len) != 0) return 0;
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_rsx_vcb_mark_dirty_range(u32* hist_masks, size_t masks_len, u32 hist_count, u32 rlo, u32 rhi) {
    if (!hist_masks || masks_len == 0u) return 0;
    BH_GET_FN(s_fn_rsx_vcb_mark, fn_blood_rsx_vcb_mark_t);
    bh_ensure_thread();
    fn(hist_masks, masks_len, hist_count, rlo, rhi);
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_vcb_diff_and_copy_masked(const u8* src, size_t src_len, u8* dst, size_t dst_len, const u32 dirty_mask16[16], const u32 used_mask16[16], u32* out_changed) {
    if (!src || !dst || !dirty_mask16 || !used_mask16 || !out_changed) return 0;
    BH_GET_FN(s_fn_rsx_vcb_diff, fn_blood_rsx_vcb_diff_t);
    bh_ensure_thread();
    *out_changed = (u32)fn(src, src_len, dst, dst_len, dirty_mask16, 16u, used_mask16, 16u);
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_vcb_copy_used_consts(const u8* src, size_t src_len, u8* dst, size_t dst_len, const u32 used_mask16[16], u32* out_copied) {
    if (!src || !dst || !used_mask16 || !out_copied) return 0;
    BH_GET_FN(s_fn_rsx_vcb_copy, fn_blood_rsx_vcb_copy_t);
    bh_ensure_thread();
    *out_copied = (u32)fn(src, src_len, dst, dst_len, used_mask16, 16u);
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_gcm_bswap_u32_batch(const u8* src_be, size_t src_len, u32* dst_le, size_t dst_len, u64 count) {
    if (!src_be || !dst_le) return 0;
    BH_GET_FN(s_fn_rsx_gcm_bswap, fn_blood_rsx_gcm_bswap_t);
    bh_ensure_thread();
    if (fn(src_be, src_len, dst_le, dst_len, count) < 0) return 0;
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_gcm_upload_transform_consts_be(const u8* src_be, size_t src_len, u32 start_slot, u32 word_count, float* dst_f32, size_t dst_len, u32* out_slots) {
    if (!src_be || !dst_f32 || !out_slots) return 0;
    BH_GET_FN(s_fn_rsx_gcm_tc, fn_blood_rsx_gcm_tc_t);
    bh_ensure_thread();
    *out_slots = (u32)fn(src_be, src_len, start_slot, word_count, dst_f32, dst_len);
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_rsx_gcm_prescan_packets(const u8* fifo_be, size_t fifo_len, u32 start_off, u32 end_off, u32* out_cmds, size_t out_len, u32 max_cmds, u32* out_count) {
    if (!fifo_be || !out_cmds || !out_count) return 0;
    BH_GET_FN(s_fn_rsx_gcm_scan, fn_blood_rsx_gcm_scan_t);
    bh_ensure_thread();
    *out_count = (u32)fn(fifo_be, fifo_len, start_off, end_off, out_cmds, out_len, max_cmds);
    bh_stat_inc_if_diag(BH_CAT_RSX);
    return 1;
}

int blood_hybrid_ppu_scene_bucket_drain(u8* vm, size_t vm_len, u32 buckets_ea, u32 bucket_count, u32* out_ptrs, size_t out_len, u32 max_out, u32* out_drained) {
    if (!vm || !out_ptrs || !out_drained) return 0;
    BH_GET_FN(s_fn_ppu_scene_drain, fn_blood_ppu_scene_drain_t);
    bh_ensure_thread();
    *out_drained = (u32)fn(vm, vm_len, buckets_ea, bucket_count, out_ptrs, out_len, max_out);
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_ppu_scene_intrusive_unlink_walk(u8* vm, size_t vm_len, u32 list_head_ea, u32 next_off, u32 prev_off, u32* out_nodes, size_t out_len, u32 max_nodes, u32* out_count) {
    if (!vm || !out_nodes || !out_count) return 0;
    BH_GET_FN(s_fn_ppu_scene_walk, fn_blood_ppu_scene_walk_t);
    bh_ensure_thread();
    *out_count = (u32)fn(vm, vm_len, list_head_ea, next_off, prev_off, out_nodes, out_len, max_nodes);
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_ppu_scene_sphere_dist_batch(const u8* vm, size_t vm_len, float ref_x, float ref_y, float ref_z, float max_dist_sq, const u32* obj_ptrs, size_t ptrs_len, u32 pos_off, u32 count, u8* out_pass_mask, size_t mask_len, u32* out_passed) {
    if (!vm || !obj_ptrs || !out_pass_mask || !out_passed) return 0;
    BH_GET_FN(s_fn_ppu_scene_dist, fn_blood_ppu_scene_dist_t);
    bh_ensure_thread();
    *out_passed = (u32)fn(vm, vm_len, ref_x, ref_y, ref_z, max_dist_sq, obj_ptrs, ptrs_len, pos_off, count, out_pass_mask, mask_len);
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_spu_edf40_stream_loop(u8* ls, size_t ls_len, const u8* vm, size_t vm_len, u32* regs, size_t regs_len, int* out_exit) {
    if (!ls || !vm || !regs || regs_len < 24u || !out_exit) return 0;
    BH_GET_FN(s_fn_spu_edf40_loop_fast, fn_blood_spu_edf40_loop_t);
    bh_ensure_thread();
    *out_exit = (int)fn(ls, ls_len, vm, vm_len, regs, regs_len);
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_spu_edf40_10318_fused(u8* ls, size_t ls_len, const u8* vm, size_t vm_len, u32* regs, size_t regs_len, int* out_exit) {
    if (!ls || !vm || !regs || regs_len < 24u || !out_exit) return 0;
    BH_GET_FN(s_fn_spu_edf40_10318_fast, fn_blood_spu_edf40_loop_t);
    bh_ensure_thread();
    *out_exit = (int)fn(ls, ls_len, vm, vm_len, regs, regs_len);
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

int blood_hybrid_spu_edf40_102e0_fused(u8* ls, size_t ls_len, const u8* vm, size_t vm_len, u32* regs, size_t regs_len, int* out_exit) {
    if (!ls || !vm || !regs || regs_len < 24u || !out_exit) return 0;
    BH_GET_FN(s_fn_spu_edf40_102e0_fast, fn_blood_spu_edf40_loop_t);
    bh_ensure_thread();
    *out_exit = (int)fn(ls, ls_len, vm, vm_len, regs, regs_len);
    bh_stat_inc_if_diag(BH_CAT_CPU);
    return 1;
}

u32 blood_hybrid_fast_kernel_total(void) {
    if (__builtin_expect(!bh_atomic_load_int_acq(&s_inited), 0)) blood_hybrid_init();
    return (u32)bh_atomic_load_u32_acq(&s_fast_kernel_total);
}

u32 blood_hybrid_fast_table_count(blood_fast_table_id tbl) {
    if (__builtin_expect(!bh_atomic_load_int_acq(&s_inited), 0)) blood_hybrid_init();
    if ((unsigned)tbl >= (unsigned)BLOOD_FTBL_COUNT) return 0u;
    return (u32)s_fast_table_counts[tbl];
}

static BH_COLD_NOINLINE void* bh_fast_kernel_ptr_slow(blood_fast_table_id tbl, u32 slot) {
    if (!bh_atomic_load_int_acq(&s_inited)) blood_hybrid_init();
    if ((unsigned)tbl >= (unsigned)BLOOD_FTBL_COUNT || slot >= BH_FAST_TABLE_MAX_SLOTS)
        return NULL;
    return s_fast_tables[(size_t)(uint32_t)tbl * BH_FAST_TABLE_MAX_SLOTS + slot];
}

/* Inline core shared by the exported dispatcher and the local convenience
 * wrappers: a single combined range branch, plain table load, one null check. */
static inline void* bh_fast_kernel_ptr_inline(blood_fast_table_id tbl, u32 slot) {
    const uint64_t idx = ((uint64_t)(uint32_t)tbl << 4) + (uint64_t)slot;
    if (__builtin_expect(idx < (uint64_t)BH_FAST_TABLE_SLOTS, 1)) {
        void* fn = s_fast_tables[idx];
        if (__builtin_expect(fn != NULL, 1)) return fn;
    }
    return bh_fast_kernel_ptr_slow(tbl, slot);
}

BH_HOT void* blood_hybrid_fast_kernel_ptr(blood_fast_table_id tbl, u32 slot) {
    /* Resolved-table hot path: no atomics and no init check once populated. */
    return bh_fast_kernel_ptr_inline(tbl, slot);
}

static inline int bh_zlib_fast_call(fn_blood_zlib_inflate_fast_t fn,
                                    const u8* src, u32 src_len,
                                    u8* dst, u32 dst_cap, u32* out_written) {
    uint32_t w = 0u;
    int32_t rc = fn(src, (size_t)src_len, src_len, dst, (size_t)dst_cap, dst_cap, &w, 1u);
    if (rc < 0) return 0;
    *out_written = (u32)w;
    return 1;
}

static BH_COLD_NOINLINE BH_NOSSP int bh_zlib_fast_slow(const u8* src, u32 src_len,
                                              u8* dst, u32 dst_cap, u32* out_written) {
    fn_blood_zlib_inflate_fast_t fn =
        (fn_blood_zlib_inflate_fast_t)bh_fast_kernel_ptr_slow(BLOOD_FTBL_NET_CRYPTO, 1u);
    if (!fn) return 0;
    return bh_zlib_fast_call(fn, src, src_len, dst, dst_cap, out_written);
}

BH_NOSSP int blood_hybrid_zlib_inflate_stream_fast(const u8* src, u32 src_len,
                                          u8* dst, u32 dst_cap, u32* out_written) {
    if (!src || !dst || !out_written) return 0;
    fn_blood_zlib_inflate_fast_t fn =
        (fn_blood_zlib_inflate_fast_t)s_fast_tables[(size_t)BLOOD_FTBL_NET_CRYPTO * BH_FAST_TABLE_MAX_SLOTS + 1u];
    if (__builtin_expect(!fn, 0)) return bh_zlib_fast_slow(src, src_len, dst, dst_cap, out_written);
    return bh_zlib_fast_call(fn, src, src_len, dst, dst_cap, out_written);
}

static inline int bh_lz4_fast_call(fn_blood_lz4_decomp_fast_t fn,
                                   const u8* src, u32 src_len,
                                   u8* dst, u32 dst_cap, u32* out_written) {
    uint32_t w = 0u;
    int32_t rc = fn(src, (size_t)src_len, src_len, dst, (size_t)dst_cap, dst_cap, &w, 1u);
    if (rc < 0) return 0;
    *out_written = (u32)w;
    return 1;
}

static BH_COLD_NOINLINE BH_NOSSP int bh_lz4_fast_slow(const u8* src, u32 src_len,
                                             u8* dst, u32 dst_cap, u32* out_written) {
    fn_blood_lz4_decomp_fast_t fn =
        (fn_blood_lz4_decomp_fast_t)bh_fast_kernel_ptr_slow(BLOOD_FTBL_NET_CRYPTO, 2u);
    if (!fn) return 0;
    return bh_lz4_fast_call(fn, src, src_len, dst, dst_cap, out_written);
}

BH_NOSSP int blood_hybrid_lz4_decompress_block_fast(const u8* src, u32 src_len,
                                           u8* dst, u32 dst_cap, u32* out_written) {
    if (!src || !dst || !out_written) return 0;
    fn_blood_lz4_decomp_fast_t fn =
        (fn_blood_lz4_decomp_fast_t)s_fast_tables[(size_t)BLOOD_FTBL_NET_CRYPTO * BH_FAST_TABLE_MAX_SLOTS + 2u];
    if (__builtin_expect(!fn, 0)) return bh_lz4_fast_slow(src, src_len, dst, dst_cap, out_written);
    return bh_lz4_fast_call(fn, src, src_len, dst, dst_cap, out_written);
}

static BH_COLD_NOINLINE int bh_crc32c_fast_slow(const u8* data, u32 len,
                                                u32 init_crc, u32* out_crc) {
    fn_blood_crc32c_fast_t fn =
        (fn_blood_crc32c_fast_t)bh_fast_kernel_ptr_slow(BLOOD_FTBL_PAD_CRC_OLA, 6u);
    if (!fn) return 0;
    *out_crc = (u32)fn(data, (size_t)len, len, init_crc);
    return 1;
}

int blood_hybrid_crc32c_fast(const u8* data, u32 len, u32 init_crc, u32* out_crc) {
    if (!data || !out_crc) return 0;
    fn_blood_crc32c_fast_t fn =
        (fn_blood_crc32c_fast_t)s_fast_tables[(size_t)BLOOD_FTBL_PAD_CRC_OLA * BH_FAST_TABLE_MAX_SLOTS + 6u];
    if (__builtin_expect(!fn, 0)) return bh_crc32c_fast_slow(data, len, init_crc, out_crc);
    *out_crc = (u32)fn(data, (size_t)len, len, init_crc);
    return 1;
}

static BH_COLD_NOINLINE int bh_sha256_fast_slow(const u8* data, u32 len, u8 out_digest32[32]) {
    fn_blood_sha256_fast_t fn =
        (fn_blood_sha256_fast_t)bh_fast_kernel_ptr_slow(BLOOD_FTBL_RSX_CULL, 11u);
    if (!fn) return 0;
    return fn(data, (size_t)len, len, out_digest32, 32u) >= 0 ? 1 : 0;
}

int blood_hybrid_sha256_fast(const u8* data, u32 len, u8 out_digest32[32]) {
    if (!data || !out_digest32) return 0;
    fn_blood_sha256_fast_t fn =
        (fn_blood_sha256_fast_t)s_fast_tables[(size_t)BLOOD_FTBL_RSX_CULL * BH_FAST_TABLE_MAX_SLOTS + 11u];
    if (__builtin_expect(!fn, 0)) return bh_sha256_fast_slow(data, len, out_digest32);
    return fn(data, (size_t)len, len, out_digest32, 32u) >= 0 ? 1 : 0;
}

static BH_COLD_NOINLINE void bh_log_fallback(blood_module_id mod, const char* reason) {
    const char* k = ((unsigned)mod < (unsigned)BLOOD_MOD_COUNT) ? s_mod_keys[mod] : "?";
    fprintf(stderr, "[BLOOD-NATIVE] fallback on %s (%s) -> Legacy C++\n", k, reason ? reason : "error");
}

void blood_hybrid_note_fallback(blood_module_id mod, const char* reason) {
    unsigned long long n = bh_atomic_fetch_add_u64(&s_fallbacks, 1ULL) + 1ULL;
    if (__builtin_expect(n <= 16ULL, 0)) bh_log_fallback(mod, reason);
}
