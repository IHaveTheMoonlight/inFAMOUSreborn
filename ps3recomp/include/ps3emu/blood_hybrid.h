/*
 * ps3recomp - Native In-Process Pure-Blood Subsystem Bridge
 *
 * Loads compiled Pure-Blood machine code directly in-process via
 * `ps3_blood_bridge.dll` (Windows / Proton) or `libps3_blood_bridge.so`
 * (Linux), eliminating the Winsock TCP loopback RPC shim and routing
 * live subsystems directly into native Blood with zero IPC overhead:
 *   - PS3 NID Database & SHA-1 Crypto   (ps3_nid_db, ps3_core)
 *   - RSX NV40 VP & FP -> HLSL          (ps3_rsx_shaders)
 *   - HLE Audio BE->LE 7.1/Stereo SIMD  (ps3_hle_audio)
 *   - HLE System RTC & PARAM.SFO        (ps3_hle_system)
 *   - Hot Native Recompiled Kernels     (infamous_recompiled)
 *
 * Controlled by `blood_modules.ini` / `BLOOD_MODULES`.
 */
#ifndef PS3RECOMP_BLOOD_HYBRID_H
#define PS3RECOMP_BLOOD_HYBRID_H

#include "ps3emu/ps3types.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum blood_module_id {
    BLOOD_MOD_NID_DB        = 0,
    BLOOD_MOD_RSX_VP_SHADER = 1,
    BLOOD_MOD_RSX_FP_SHADER = 2,
    BLOOD_MOD_SFO_CRYPTO    = 3,
    BLOOD_MOD_FPS_OVERLAY   = 4,
    BLOOD_MOD_HLE_FS        = 5,
    BLOOD_MOD_HLE_SYSTEM    = 6,
    BLOOD_MOD_HLE_SPURS     = 7,
    BLOOD_MOD_HLE_AUDIO     = 8,
    BLOOD_MOD_HLE_INPUT     = 9,
    BLOOD_MOD_HLE_CODEC     = 10,
    BLOOD_MOD_SYSCALLS      = 11,
    BLOOD_MOD_RSX_RENDERER  = 12,
    BLOOD_MOD_PPU_SPU_CPU   = 13,
    BLOOD_MOD_COUNT         = 14
} blood_module_id;

/* Initialize registry from blood_modules.ini / BLOOD_MODULES and load
 * ps3_blood_bridge.dll directly in-process (zero TCP/IPC shims). */
void blood_hybrid_init(void);

/* Print summary statistics on shutdown. */
void blood_hybrid_shutdown(void);

/* Non-zero if this subsystem is configured for `blood` AND the native Blood
 * library is loaded and ready in-process. */
int blood_hybrid_enabled(blood_module_id mod);

/* Non-zero if the native Blood library is loaded in-process. */
int blood_hybrid_connected(void);

/* Format compact status text for the in-game FPS/telemetry overlay. */
int blood_hybrid_hud_badge(char* out, size_t out_cap);

/* Native Blood: resolve a PS3 NID -> "module::name" via ps3_nid_db. */
int blood_hybrid_resolve_nid(u32 nid, char* out_name, size_t out_cap);

/* Native Blood: compute PS3 SHA-1 NID via ps3_core.compute_ps3_nid. */
int blood_hybrid_compute_nid(const char* name, u32* out_nid);

/* Native Blood: compute SHA-1 digest via ps3_core.sha1_digest. */
int blood_hybrid_sha1(const u8* data, u32 len, u8 out20[20]);

/* Native Blood: analyze NV40 VP inputs via ps3_rsx_shaders. */
int blood_hybrid_vp_analyze_inputs(const u8* ucode, u32 max_bytes,
                                   u32* out_input_mask, int* out_exact);

/* Native Blood: decompile NV40 VP -> HLSL via ps3_rsx_shaders. */
int blood_hybrid_vp_decompile(const u8* ucode, u32 max_bytes,
                              u32 vtex_mask, u32 branch_base,
                              char* out, u32 out_size);

/* Native Blood: decompile NV40 FP -> HLSL via ps3_rsx_shaders. */
int blood_hybrid_fp_decompile(const u8* ucode, u32 max_bytes,
                              u32 ctrl, u32 tex_cube_mask, int buffered,
                              char* out, u32 out_size, u32* out_const_count);

/* Native Blood HLE Audio SIMD Mixer (ps3_hle_audio). */
int blood_hybrid_audio_mix_port_be_f32(const float* src_be, u32 nch, float level,
                                       float* dst_stereo, u32 nsamples);
int blood_hybrid_audio_accumulate_f32x4(float* acc, const float* src, u32 count);
int blood_hybrid_audio_clamp_f32x4(float* buf, u32 count);

/* Native Blood HLE System RTC (ps3_hle_system). */
int blood_hybrid_rtc_is_leap_year(int year, int* out_leap);
int blood_hybrid_rtc_get_days_in_month(int year, int month, int* out_days);
int blood_hybrid_rtc_get_day_of_week(int year, int month, int day, int* out_dow);
int blood_hybrid_rtc_unix_to_tick(s64 unix_sec, u64* out_tick);
int blood_hybrid_rtc_tick_to_unix(u64 tick, s64* out_unix);
int blood_hybrid_rtc_tick_to_datetime(u64 tick, u16* y, u16* mo, u16* d,
                                      u16* h, u16* mi, u16* s, u32* us);
int blood_hybrid_rtc_datetime_to_tick(u16 y, u16 mo, u16 d, u16 h, u16 mi,
                                      u16 s, u32 us, u64* out_tick);

/* Native Blood HLE Filesystem VFS path join & normalize (ps3_hle_fs, Module #12). */
int blood_hybrid_vfs_join_normalize_path(const char* root, const char* host_rel,
                                         const char* rem, char sep,
                                         char* out_buf, size_t out_cap);

/* Native Blood HLE Input analog stick deadzone & scaling (ps3_hle_input, Module #13). */
int blood_hybrid_pad_stick_to_u8(int raw, int deadzone, u8* out_u8);

/* Native Blood HLE SPURS EventFlag matcher (ps3_hle_spurs, Module #14). */
int blood_hybrid_spurs_eflag_match(u16 current, u16 pattern, u32 mode, int* out_match);
int blood_hybrid_spurs_eflag_received(u16 current, u16 pattern, u32 mode, u16* out_recv);

/* Native Blood LV2 Kernel EventFlag & Timebase (ps3_syscalls, Module #15). */
int blood_hybrid_lv2_eflag_match(u64 pattern, u64 bitpat, u32 mode, int* out_match);
int blood_hybrid_lv2_us_to_ticks(u64 usec, u64* out_ticks);

/* Native Blood HLE Codec PNG/JPEG Decoders (ps3_hle_codec, Module #16). */
int blood_hybrid_png_decode_info(const u8* data, u32 len, u32* w, u32* h,
                                 u32* color_type, u32* bit_depth);
int blood_hybrid_png_decode_rgba(const u8* data, u32 len, u32 desired_channels,
                                 u8* out_pixels, u32 out_cap, u32* w, u32* h);
int blood_hybrid_jpg_decode_info(const u8* data, u32 len, u32* w, u32* h, u32* comps);
int blood_hybrid_jpg_decode_rgba(const u8* data, u32 len, u32 desired_channels,
                                 u8* out_pixels, u32 out_cap, u32* w, u32* h);

/* Native Blood bridge metadata */
u32 blood_hybrid_bridge_module_count(void);

/* Native Blood RSX Renderer & Texture/Vertex Core (ps3_rsx_backend + ps3_rsx_core, Module #17). */
int blood_hybrid_rsx_hash_render_state(const u32 fields29[29], u64 seed, u64* out_hash);
int blood_hybrid_rsx_topology_index_count(u32 primitive, u32 source_refs,
                                          const u32* cuts, u32 cut_count, u32* out_count);
int blood_hybrid_rsx_expand_topology_indices(u32 primitive, u32 source_refs,
                                             const u32* cuts, u32 cut_count,
                                             const u32* occ_to_unique, u32 occ_len,
                                             u32* out_indices, u32 out_cap, int* out_written);
int blood_hybrid_rsx_particle_size(u32* w, u32* h, int enabled, u32 display_w, u32 display_h);
int blood_hybrid_rsx_surface_format_from_rsx(u32 color_format, u32* out_fmt);
int blood_hybrid_rsx_log2_ceil(u32 v, u32* out_log2);
int blood_hybrid_rsx_swizzle_offset(u32 x, u32 y, u32 log2w, u32 log2h, u32* out_off);
int blood_hybrid_rsx_texture_layout_pitched(u32 rsx_fmt, u32 w, u32 h, u32 pitch, u32 out11[11]);
int blood_hybrid_rsx_texture_cube_face_stride(u32 rsx_fmt, u32 w, u32 h, u32 levels, u32 pitch, u32* out_stride);
int blood_hybrid_rsx_texture_decode(u32 rsx_fmt, u32 w, u32 h, u32 pitch, int argb_as_rgba,
                                    const u8* src, size_t src_len, u8* dst, size_t dst_len, u32 dst_pitch);
int blood_hybrid_rsx_vertex_attrib_size(u32 vtype, u32 num_components, u32* out_size);
int blood_hybrid_rsx_vertex_element_index(u32 vertex_id, u32 base_index, u32 frequency, int modulo, u32* out_idx);
int blood_hybrid_rsx_vertex_decode_element(u32 vtype, u32 size, const u8* src, size_t src_len, float out4[4]);
int blood_hybrid_rsx_vertex_decode_batch(u32 vtype, u32 size, u32 stride,
                                         const u8* src, size_t src_len,
                                         u64 count, float* dst, size_t dst_len,
                                         u64* out_decoded);
int blood_hybrid_rsx_tc_packet_upload(u32 method, u32 count, const u32* words,
                                      float* constants, u32 state4[4]);
int blood_hybrid_rsx_get_tiled_pitch_size(u32 size, u32* out_pitch);

/* Native Blood PPU & SPU CPU Core (ps3_ppu + ps3_spu, Module #18). */
int blood_hybrid_ppu_mem_line_flags(u32 addr, u32 fifo_put_addr, int spu_reserved, u8* out_flags);
int blood_hybrid_ppu_mem_is_fast_store(u32 addr, u32 width_bytes, u32 fifo_put_addr, int spu_reserved, int* out_fast);
int blood_hybrid_ppu_mem_is_fast_load32(u32 addr, u32 fifo_get_addr, int* out_fast);
int blood_hybrid_ppu_rlwinm(u32 v, u32 sh, u32 mb, u32 me, u64* out_val);
int blood_hybrid_ppu_cntlzw(u32 v, u64* out_val);
int blood_hybrid_spu_mfc_classify(u32 cmd, u32* out_flags);
int blood_hybrid_spu_channel_is_mfc(u32 ch, int* out_is_mfc);
int blood_hybrid_spu_shufb(const u8 a16[16], const u8 b16[16], const u8 pat16[16], u8 out16[16]);

/* Native Blood Recompiled Kernel Exports (setjmp-free @overflow(wrap)). */
int blood_hybrid_spu_eC2C0_F620(u8* ls, size_t ls_len, u32 addr, u32 size_bytes,
                                const u8 pat16[16], u32 out_state[2]);
int blood_hybrid_ppu_47B898_table_search(const u8* data_be, size_t data_len,
                                         u32 count, u32 needle, int* out_idx);
int blood_hybrid_ppu_0041D028(const u8 slot16[16], u32 target, u32* out_done);
int blood_hybrid_ppu_004BCB70(u8* dst, size_t dst_len, u32 count, u32 val, int* out_written);
int blood_hybrid_spu_28F0(u8 ls16[16], u32 out_words[8], int* out_tag);
int blood_hybrid_spu_2930(u32 start_bit, u32 bit_len, u32 out8[8]);
int blood_hybrid_rsx_vtx_bswap_unpack(const u8* src_be, size_t src_len,
                                      u8* dst_le, size_t dst_len, u64 vec4_count);
int blood_hybrid_rsx_count_key_transitions(const u32* lo, size_t lo_len,
                                           const u32* hi, size_t hi_len,
                                           u64 init_prev, u64* out_count);
int blood_hybrid_spu_e3D90_4210_sort(const u8* in_records, size_t in_len,
                                     u8* out_payloads, size_t out_len,
                                     u8 hdr240[240], u32 count);
int blood_hybrid_spu_5334_qaabb_cull(const float planes16[16], const float mat16[16],
                                     const u8* qaabb_bytes, size_t qaabb_len,
                                     u8* vis_out, size_t vis_len, u64 count,
                                     u64* out_visible);

/* Native Blood Subsystem Exports (Draw-List Introsort, SPURS Dispatch, e3D90 Walk, RSX VCB). */
int blood_hybrid_ppu_drawlist_sort(u8* vm, size_t vm_len, u32 list_ea, u32 count, u32 depth_in, u32 size_in);
int blood_hybrid_ppu_spurs_stamp_and_zero_done(u8* vm, size_t vm_len, u32 ptrs_ea, u32 done_ea, u32 job_count);
int blood_hybrid_ppu_spurs_scan_done_window(const u8* vm, size_t vm_len, u32 done_ea, u32 start_idx, u32 job_count, u64* out_window);
int blood_hybrid_ppu_spurs_topo_pack_chain(u8* vm, size_t vm_len, u32 slot_jobs_ea, u32 state_ea, u32 ids_ea, u32 ptrs_ea, u32 stack_ea, u32 job_count);
int blood_hybrid_spu_e3d90_walk_all(u8* ls, size_t ls_len, const u8* vm, size_t vm_len, u32* out_state, size_t state_len);
int blood_hybrid_rsx_vcb_mark_dirty_range(u32* hist_masks, size_t masks_len, u32 hist_count, u32 rlo, u32 rhi);
int blood_hybrid_rsx_vcb_diff_and_copy_masked(const u8* src, size_t src_len, u8* dst, size_t dst_len, const u32 dirty_mask16[16], const u32 used_mask16[16], u32* out_changed);
int blood_hybrid_rsx_vcb_copy_used_consts(const u8* src, size_t src_len, u8* dst, size_t dst_len, const u32 used_mask16[16], u32* out_copied);
int blood_hybrid_rsx_gcm_bswap_u32_batch(const u8* src_be, size_t src_len, u32* dst_le, size_t dst_len, u64 count);
int blood_hybrid_rsx_gcm_upload_transform_consts_be(const u8* src_be, size_t src_len, u32 start_slot, u32 word_count, float* dst_f32, size_t dst_len, u32* out_slots);
int blood_hybrid_rsx_gcm_prescan_packets(const u8* fifo_be, size_t fifo_len, u32 start_off, u32 end_off, u32* out_cmds, size_t out_len, u32 max_cmds, u32* out_count);
int blood_hybrid_ppu_scene_bucket_drain(u8* vm, size_t vm_len, u32 buckets_ea, u32 bucket_count, u32* out_ptrs, size_t out_len, u32 max_out, u32* out_drained);
int blood_hybrid_ppu_scene_intrusive_unlink_walk(u8* vm, size_t vm_len, u32 list_head_ea, u32 next_off, u32 prev_off, u32* out_nodes, size_t out_len, u32 max_nodes, u32* out_count);
int blood_hybrid_ppu_scene_sphere_dist_batch(const u8* vm, size_t vm_len, float ref_x, float ref_y, float ref_z, float max_dist_sq, const u32* obj_ptrs, size_t ptrs_len, u32 pos_off, u32 count, u8* out_pass_mask, size_t mask_len, u32* out_passed);
int blood_hybrid_spu_edf40_stream_loop(u8* ls, size_t ls_len, const u8* vm, size_t vm_len, u32* regs, size_t regs_len, int* out_exit);
int blood_hybrid_spu_edf40_10318_fused(u8* ls, size_t ls_len, const u8* vm, size_t vm_len, u32* regs, size_t regs_len, int* out_exit);
int blood_hybrid_spu_edf40_102e0_fused(u8* ls, size_t ls_len, const u8* vm, size_t vm_len, u32* regs, size_t regs_len, int* out_exit);

/* Zero-firewall @c_fn(signal_safe: true) fast-kernel bridge tables (Blood 0.0.28). */
typedef enum blood_fast_table_id {
    BLOOD_FTBL_CORE_HOT      = 0,
    BLOOD_FTBL_AUDIO         = 1,
    BLOOD_FTBL_SPU           = 2,
    BLOOD_FTBL_RSX           = 3,
    BLOOD_FTBL_VMCORE        = 4,
    BLOOD_FTBL_RSX_POST      = 5,
    BLOOD_FTBL_PPU_HOT       = 6,
    BLOOD_FTBL_SHSYS         = 7,
    BLOOD_FTBL_RSX_CULL      = 8,
    BLOOD_FTBL_RSX_MEM       = 9,
    BLOOD_FTBL_RSX_MESH      = 10,
    BLOOD_FTBL_TILE_VMX      = 11,
    BLOOD_FTBL_RSX_TILED     = 12,
    BLOOD_FTBL_RSX_VFX       = 13,
    BLOOD_FTBL_VDEC          = 14,
    BLOOD_FTBL_RSX_FX        = 15,
    BLOOD_FTBL_TLB_TAN       = 16,
    BLOOD_FTBL_ATLAS_AUD     = 17,
    BLOOD_FTBL_PBR_MBLUR     = 18,
    BLOOD_FTBL_RSX_ENV       = 19,
    BLOOD_FTBL_CPU_DBG       = 20,
    BLOOD_FTBL_DEPTH_BITOPS  = 21,
    BLOOD_FTBL_MATH_FXAA     = 22,
    BLOOD_FTBL_SPURS         = 23,
    BLOOD_FTBL_FS_SYS_PLAT   = 24,
    BLOOD_FTBL_GAME_SIM      = 25,
    BLOOD_FTBL_RSX_POST2     = 26,
    BLOOD_FTBL_LIFTER_TELEM  = 27,
    BLOOD_FTBL_NET_CRYPTO    = 28,
    BLOOD_FTBL_PAD_CRC_OLA   = 29,
    BLOOD_FTBL_GAME_FX       = 30,
    BLOOD_FTBL_RSX_POST3     = 31,
    BLOOD_FTBL_SKIN_OCT      = 32,
    BLOOD_FTBL_VM_SLAB_RING  = 33,
    BLOOD_FTBL_DITHER_AUD    = 34,
    BLOOD_FTBL_COUNT         = 35
} blood_fast_table_id;

/* Total resolved zero-firewall @c_fn kernel slots across all active bridge tables. */
u32 blood_hybrid_fast_kernel_total(void);
/* Number of resolved zero-firewall slots in a specific bridge table. */
u32 blood_hybrid_fast_table_count(blood_fast_table_id tbl);
/* Raw C function pointer for a resolved zero-firewall kernel slot (NULL if unavailable). */
void* blood_hybrid_fast_kernel_ptr(blood_fast_table_id tbl, u32 slot);

/* Direct zero-firewall C-ABI convenience wrappers for key portable kernels. */
int blood_hybrid_zlib_inflate_stream_fast(const u8* src, u32 src_len,
                                          u8* dst, u32 dst_cap, u32* out_written);
int blood_hybrid_lz4_decompress_block_fast(const u8* src, u32 src_len,
                                           u8* dst, u32 dst_cap, u32* out_written);
int blood_hybrid_crc32c_fast(const u8* data, u32 len, u32 init_crc, u32* out_crc);
int blood_hybrid_sha256_fast(const u8* data, u32 len, u8 out_digest32[32]);

/* Record a fallback when a Blood-decompiled shader fails D3DCompile. */
void blood_hybrid_note_fallback(blood_module_id mod, const char* reason);

#ifdef __cplusplus
}
#endif

#endif /* PS3RECOMP_BLOOD_HYBRID_H */
