/*
 * ps3recomp - cellSysmodule HLE stub implementation
 */

#include "cellSysmodule.h"
#include "../../runtime/ps3_log.h"
#include <stdio.h>

#ifdef _MSC_VER
#  include <windows.h>
#  include <intrin.h>
#  define SYSMOD_COLD     __declspec(noinline)
#  define SYSMOD_NOINLINE __declspec(noinline)
#  define SYSMOD_LIKELY(x)   (x)
#  define SYSMOD_UNLIKELY(x) (x)
#  define SYSMOD_ALIGN64 __declspec(align(64))
static __forceinline u32 sysmodule_load_rlx32(const volatile u32* p) { return *p; }
static __forceinline void sysmodule_store_rlx32(volatile u32* p, u32 v) { *p = v; }
static __forceinline u32 sysmodule_fetch_or32(volatile u32* p, u32 v) {
    return (u32)InterlockedOr((volatile LONG*)p, (LONG)v);
}
static __forceinline u32 sysmodule_fetch_and32(volatile u32* p, u32 v) {
    return (u32)InterlockedAnd((volatile LONG*)p, (LONG)v);
}
#else
#  define SYSMOD_COLD     __attribute__((noinline, cold))
#  define SYSMOD_NOINLINE __attribute__((noinline))
#  define SYSMOD_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define SYSMOD_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define SYSMOD_ALIGN64 __attribute__((aligned(64)))
static inline u32 sysmodule_load_rlx32(const volatile u32* p) {
    return __atomic_load_n(p, __ATOMIC_RELAXED);
}
static inline void sysmodule_store_rlx32(volatile u32* p, u32 v) {
    __atomic_store_n(p, v, __ATOMIC_RELAXED);
}
static inline u32 sysmodule_fetch_or32(volatile u32* p, u32 v) {
    /* The bitmap itself is the whole state: relaxed RMW keeps every bit
     * update atomic and ordered on the single object. */
    return __atomic_fetch_or(p, v, __ATOMIC_RELAXED);
}
static inline u32 sysmodule_fetch_and32(volatile u32* p, u32 v) {
    return __atomic_fetch_and(p, v, __ATOMIC_RELAXED);
}
#endif

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

/* Track which modules have been "loaded". IDs come in two ranges: 0x00xx
 * (core) and 0xF0xx (extended: NP_TROPHY=0xF035, GIFDEC=0xF010, ...). The old
 * `id >= MAX_ID -> ERROR_UNKNOWN` check rejected every 0xF0xx load — LBP's
 * trophy-module load failed at boot. Map both ranges into one compact table. */
#define SYSMODULE_BITMAP_WORDS ((2 * CELL_SYSMODULE_MAX_ID + 31) / 32)
static SYSMOD_ALIGN64 u32 s_module_loaded_bits[SYSMODULE_BITMAP_WORDS];

/* Resolve a module id to its bitmap word and bit mask in one step. The two
 * valid ranges map to slots 0..0x1FF with one subtract and one bounds check
 * (anything in the 0x01xx..0xEFxx gap underflows to a huge slot). Returns 0
 * for an unknown id (neither the core 0x00xx nor the 0xF0xx range). */
static inline u32 sysmodule_lookup(u16 id, u32* word_index)
{
    u32 slot = id;
    if (id >= CELL_SYSMODULE_MAX_ID)
        slot = (u32)id - (0xF000u - CELL_SYSMODULE_MAX_ID);
    if (SYSMOD_UNLIKELY(slot >= 2u * CELL_SYSMODULE_MAX_ID)) return 0;
    *word_index = slot >> 5;
    return 1u << (slot & 31u);
}

static SYSMOD_COLD const char* sysmodule_id_to_name(u16 id)
{
    switch (id) {
    case CELL_SYSMODULE_NET:           return "CELL_SYSMODULE_NET";
    case CELL_SYSMODULE_HTTP:          return "CELL_SYSMODULE_HTTP";
    case CELL_SYSMODULE_HTTP_UTIL:     return "CELL_SYSMODULE_HTTP_UTIL";
    case CELL_SYSMODULE_SSL:           return "CELL_SYSMODULE_SSL";
    case CELL_SYSMODULE_HTTPS:         return "CELL_SYSMODULE_HTTPS";
    case CELL_SYSMODULE_VDEC:          return "CELL_SYSMODULE_VDEC";
    case CELL_SYSMODULE_ADEC:          return "CELL_SYSMODULE_ADEC";
    case CELL_SYSMODULE_DMUX:          return "CELL_SYSMODULE_DMUX";
    case CELL_SYSMODULE_VPOST:         return "CELL_SYSMODULE_VPOST";
    case CELL_SYSMODULE_RTC:           return "CELL_SYSMODULE_RTC";
    case CELL_SYSMODULE_SPURS:         return "CELL_SYSMODULE_SPURS";
    case CELL_SYSMODULE_OVIS:          return "CELL_SYSMODULE_OVIS";
    case CELL_SYSMODULE_SHEAP:         return "CELL_SYSMODULE_SHEAP";
    case CELL_SYSMODULE_SYNC:          return "CELL_SYSMODULE_SYNC";
    case CELL_SYSMODULE_SYNC2:         return "CELL_SYSMODULE_SYNC2";
    case CELL_SYSMODULE_FS:            return "CELL_SYSMODULE_FS";
    case CELL_SYSMODULE_JPGDEC:        return "CELL_SYSMODULE_JPGDEC";
    case CELL_SYSMODULE_GCM_SYS:       return "CELL_SYSMODULE_GCM_SYS";
    case CELL_SYSMODULE_AUDIO:         return "CELL_SYSMODULE_AUDIO";
    case CELL_SYSMODULE_PAMF:          return "CELL_SYSMODULE_PAMF";
    case CELL_SYSMODULE_ATRAC3PLUS:    return "CELL_SYSMODULE_ATRAC3PLUS";
    case CELL_SYSMODULE_NETCTL:        return "CELL_SYSMODULE_NETCTL";
    case CELL_SYSMODULE_SYSUTIL:       return "CELL_SYSMODULE_SYSUTIL";
    case CELL_SYSMODULE_SYSUTIL_NP:    return "CELL_SYSMODULE_SYSUTIL_NP";
    case CELL_SYSMODULE_IO:            return "CELL_SYSMODULE_IO";
    case CELL_SYSMODULE_PNGDEC:        return "CELL_SYSMODULE_PNGDEC";
    case CELL_SYSMODULE_FONT:          return "CELL_SYSMODULE_FONT";
    case CELL_SYSMODULE_FREETYPE:      return "CELL_SYSMODULE_FREETYPE";
    case CELL_SYSMODULE_USBD:          return "CELL_SYSMODULE_USBD";
    case CELL_SYSMODULE_SAIL:          return "CELL_SYSMODULE_SAIL";
    case CELL_SYSMODULE_L10N:          return "CELL_SYSMODULE_L10N";
    case CELL_SYSMODULE_RESC:          return "CELL_SYSMODULE_RESC";
    case CELL_SYSMODULE_SYSUTIL_SAVEDATA: return "CELL_SYSMODULE_SYSUTIL_SAVEDATA";
    case CELL_SYSMODULE_SYSUTIL_GAME:  return "CELL_SYSMODULE_SYSUTIL_GAME";
    case CELL_SYSMODULE_FIBER:         return "CELL_SYSMODULE_FIBER";
    case CELL_SYSMODULE_GEM:           return "CELL_SYSMODULE_GEM";
    case CELL_SYSMODULE_CAMERA:        return "CELL_SYSMODULE_CAMERA";
    case CELL_SYSMODULE_LV2DBG:        return "CELL_SYSMODULE_LV2DBG";
    case CELL_SYSMODULE_SYSUTIL_USERINFO: return "CELL_SYSMODULE_SYSUTIL_USERINFO";
    case CELL_SYSMODULE_SYSUTIL_NP2:   return "CELL_SYSMODULE_SYSUTIL_NP2";
    case CELL_SYSMODULE_SYSUTIL_GAME_EXEC: return "CELL_SYSMODULE_SYSUTIL_GAME_EXEC";
    case CELL_SYSMODULE_SYSUTIL_NP_TROPHY: return "CELL_SYSMODULE_SYSUTIL_NP_TROPHY";
    case CELL_SYSMODULE_MIC:           return "CELL_SYSMODULE_MIC";
    case CELL_SYSMODULE_FONTFT:        return "CELL_SYSMODULE_FONTFT";
    case CELL_SYSMODULE_AVCONF_EXT:    return "CELL_SYSMODULE_AVCONF_EXT";
    case CELL_SYSMODULE_USBPSPCM:      return "CELL_SYSMODULE_USBPSPCM";
    default:                           return "UNKNOWN";
    }
}

/* Cache the verbose logging switch (one-time env/console probe). */
static SYSMOD_ALIGN64 u32 s_sysmodule_verbose = 0xFFFFFFFFu;

static SYSMOD_COLD int sysmodule_verbose_init(void)
{
    int v = ps3_log_verbose() ? 1 : 0;
    sysmodule_store_rlx32(&s_sysmodule_verbose, (u32)v);
    return v;
}

static SYSMOD_COLD void sysmodule_log_load(u16 id)
{
    printf("[cellSysmodule] LoadModule(id=0x%04X '%s')\n",
           id, sysmodule_id_to_name(id));
}

static SYSMOD_COLD void sysmodule_log_unload(u16 id)
{
    printf("[cellSysmodule] UnloadModule(id=0x%04X '%s')\n",
           id, sysmodule_id_to_name(id));
}

static SYSMOD_COLD void sysmodule_log_is_loaded(u16 id)
{
    printf("[cellSysmodule] IsLoaded(id=0x%04X '%s')\n",
           id, sysmodule_id_to_name(id));
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

/* NID: 0x26A6E12B */
/* NID: 0x63FF6FF9 -- library init/teardown are no-ops in HLE. */
s32 cellSysmoduleInitialize(void) { return CELL_OK; }
s32 cellSysmoduleFinalize(void)   { return CELL_OK; }

static SYSMOD_NOINLINE s32 sysmodule_load_impl(u16 id)
{
    u32 word;
    const u32 bit = sysmodule_lookup(id, &word);
    if (SYSMOD_UNLIKELY(!bit))
        return CELL_SYSMODULE_ERROR_UNKNOWN;

    sysmodule_fetch_or32(&s_module_loaded_bits[word], bit);
    return CELL_OK;  /* Already loaded also returns CELL_OK (some games treat DUPLICATED as fatal) */
}

static SYSMOD_NOINLINE s32 sysmodule_unload_impl(u16 id)
{
    u32 word;
    const u32 bit = sysmodule_lookup(id, &word);
    if (SYSMOD_UNLIKELY(!bit))
        return CELL_SYSMODULE_ERROR_UNKNOWN;

    const u32 old = sysmodule_fetch_and32(&s_module_loaded_bits[word], ~bit);
    if (!(old & bit))
        return CELL_SYSMODULE_ERROR_UNLOADED;

    return CELL_OK;
}

static SYSMOD_NOINLINE s32 sysmodule_is_loaded_impl(u16 id)
{
    u32 word;
    const u32 bit = sysmodule_lookup(id, &word);
    if (SYSMOD_UNLIKELY(!bit))
        return CELL_SYSMODULE_ERROR_UNKNOWN;

    /* The loaded bit is the whole state: a relaxed atomic load already gives
     * coherence without paying an acquire barrier on ARM. */
    return (sysmodule_load_rlx32(&s_module_loaded_bits[word]) & bit)
         ? CELL_OK : CELL_SYSMODULE_ERROR_UNLOADED;
}

/* Verbose logging is off in normal runs.  Keep init/logging in cold
 * tail-called wrappers so the cached-verbose==0 path stays a leaf with no
 * prologue spills. */
/* Cold wrappers resolve the uninitialized sentinel (0xFFFFFFFF) in place so the
 * logging-enabled path pays no extra call/ret, and reuse the switch value the
 * fast-path caller already loaded instead of reloading it. */
static SYSMOD_COLD s32 sysmodule_load_slow(u16 id, u32 raw_verbose)
{
    const int verbose = (raw_verbose == 0xFFFFFFFFu)
                      ? sysmodule_verbose_init() : (int)raw_verbose;
    if (verbose)
        sysmodule_log_load(id);
    return sysmodule_load_impl(id);
}

static SYSMOD_COLD s32 sysmodule_unload_slow(u16 id, u32 raw_verbose)
{
    const int verbose = (raw_verbose == 0xFFFFFFFFu)
                      ? sysmodule_verbose_init() : (int)raw_verbose;
    if (verbose)
        sysmodule_log_unload(id);
    return sysmodule_unload_impl(id);
}

static SYSMOD_COLD s32 sysmodule_is_loaded_slow(u16 id, u32 raw_verbose)
{
    const int verbose = (raw_verbose == 0xFFFFFFFFu)
                      ? sysmodule_verbose_init() : (int)raw_verbose;
    if (verbose)
        sysmodule_log_is_loaded(id);
    return sysmodule_is_loaded_impl(id);
}

s32 cellSysmoduleLoadModule(u16 id)
{
    const u32 verbose = sysmodule_load_rlx32(&s_sysmodule_verbose);
    if (SYSMOD_UNLIKELY(verbose != 0))
        return sysmodule_load_slow(id, verbose);
    return sysmodule_load_impl(id);
}

/* NID: 0x112A5EE9 */
s32 cellSysmoduleUnloadModule(u16 id)
{
    const u32 verbose = sysmodule_load_rlx32(&s_sysmodule_verbose);
    if (SYSMOD_UNLIKELY(verbose != 0))
        return sysmodule_unload_slow(id, verbose);
    return sysmodule_unload_impl(id);
}

/* NID: 0x5A59E258 */
s32 cellSysmoduleIsLoaded(u16 id)
{
    const u32 verbose = sysmodule_load_rlx32(&s_sysmodule_verbose);
    if (SYSMOD_UNLIKELY(verbose != 0))
        return sysmodule_is_loaded_slow(id, verbose);
    return sysmodule_is_loaded_impl(id);
}
