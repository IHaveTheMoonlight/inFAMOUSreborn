/*
 * ps3recomp - PPU HLE bridge (NID -> host function dispatch)
 *
 * Connects the recompiled game's firmware imports to our HLE C libraries.
 * The game calls an imported function through its import stub; the lifter
 * emits `ps3_hle_call(<NID>, ctx)` for those addresses (see ppu_lifter.py
 * --imports). This resolves the NID to a registered HLE handler and marshals
 * the PPC calling convention into a native C call.
 *
 * PPC64 ELFv1 integer/pointer ABI: arguments in r3..r10 (gpr[3..10]), return
 * value in r3. The generic adapter casts the handler to a uint64-in/uint64-out
 * function and passes the 8 GPR argument slots; this covers the large majority
 * of cellXxx APIs (integer args/handles, s32 return). Functions that take or
 * return *pointers* need host<->guest address translation and so require a
 * per-function wrapper -- the generic path passes the raw value through.
 *
 * Compiled as C++ (matches the lifted output). Game-agnostic.
 */
#include "ppu_recomp.h"   /* ppu_context */
#include "ps3emu/nid.h"   /* ps3_nid_table, ps3_nid_entry */
#include "ps3emu/blood_hybrid.h"
#include "ps3emu/milestone.h" /* ps3_msf -- boot milestone log */
#include <stdlib.h>       /* getenv */
#include <stdint.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>   /* v213 HLESTAT: QueryPerformanceCounter */
#include <intrin.h>
#endif
#include <time.h>
#include <stdio.h>
#include <stdlib.h>       /* getenv, atoi (boot trace) */
#include "../platform/win32_compat.h"   /* Win32 timing / interlocked shims on POSIX */
#ifndef _WIN32
/* Host cycle counter for HLESTAT; Windows gets it from <intrin.h> above. */
static inline unsigned long long hle_rdtsc(void)
{
#if defined(__x86_64__) || defined(__i386__)
    uint32_t lo, hi;
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
    return ((unsigned long long)hi << 32) | lo;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (unsigned long long)ts.tv_sec * 1000000000ull + (unsigned long long)ts.tv_nsec;
#endif
}
#define __rdtsc hle_rdtsc
#endif

/* Single flat NID -> handler table (all modules share it; resolution is by
 * NID which is globally unique). Sized for the firmware import surface. */
#define HLE_NID_CAP 4096
static ps3_nid_entry  g_hle_storage[HLE_NID_CAP];
static ps3_nid_table  g_hle_nids;
static int            g_hle_inited = 0;

/* Unified read-mostly config & fast-dispatch gate (initialized once by hle_cfg_init).
 * Kept on its own cache line, completely isolated from g_last_hle_name / g_icall_main. */
/* v2 direct-lookup NID cache: power-of-two 2-way sets, one 64-byte cache line
 * per set (2 entries + their name pointers fit in one line, no open-addressed
 * linear probing). Two-choice cuckoo placement at rebuild time keeps every
 * registered firmware NID (~1.2k) in its primary or alternate set, so lookup
 * checks the primary line first and only probes the alternate line for
 * displaced entries. Includes the watchdog name inline, halving the random
 * cache-line touches of the old entry+names split array. */
#define HLE_HT_BITS    11u
#define HLE_HT_SETS    (1u << HLE_HT_BITS)   /* 2048 sets (128 KB / table) */
#define HLE_HT_WAYS    2u
#define HLE_HT_SHIFT   (32u - HLE_HT_BITS)   /* 21: top bits of Knuth multiplicative hash */
#define HLE_HT_H2_MUL  0xB55A4F09u           /* independent alternate-bucket hash */
struct HleFastEntry {
    uint32_t    nid;
    uint32_t    kind;   /* 0 = empty, 1 = generic, 2 = ctx leaf, 3 = ctx full, 4 = force slow path */
    void*       fn;
    const char* name;   /* inline so the hot path touches one cache line */
};
static_assert(sizeof(HleFastEntry) == 24, "HleFastEntry must stay 24 bytes");
struct alignas(64) HleFastSet {
    HleFastEntry e[HLE_HT_WAYS];
};
static_assert(sizeof(HleFastSet) == 64, "one HleFastSet must be exactly one cache line");
struct alignas(64) HleFastTable {
    HleFastSet sets[HLE_HT_SETS];
};
static_assert(sizeof(HleFastTable) == HLE_HT_SETS * sizeof(HleFastSet),
              "HleFastTable must stay a flat set array");
static HleFastTable s_hle_ht_buf[2];

/* Hot read-only dispatch cache line (never written after startup / rebuild).
 * The table index + generation + fast mode are published together in one
 * 64-bit atomic so a racing rebuild can never pair a new generation with the
 * old table pointer (or vice versa) during a lookup:
 *   bits 0..1 = fast mode (0 off, 1 table, 2 table + direct lwmutex)
 *   bit  2    = active HleFastTable buffer index (0/1)
 *   bits 32..63 = table generation (unique per published build) */
alignas(64) static uint64_t      s_hle_ht_pub     = 0;
static int                       s_fz_off         = 0;
static int                       s_nospill        = 0;
static int                       s_inflight_on    = 1;
static int                       s_ab_active      = 0;   /* 1 iff PS3_AB=1 (avoids reading g_abx line when off) */

/* Cold init / diag / trace state on a separate cache line. */
alignas(64) static int           s_hle_cfg_inited = 0;
static int                       s_hle_ht_dirty   = 1;
static int                       s_hle_cfg_lock   = 0;
static int                       s_hle_ht_lock    = 0;
static int                       s_hle_has_prx    = 0;
static int                       s_gcm_trace_done = 0;
static int                       s_gcm_trace_g    = 0;
static int                       s_cache_on       = 1;
static int                       s_cache_verify   = 0;
static int                       s_msf_off        = 1;
static int                       s_ptrcheck       = 0;
static int                       s_tunerfix       = 0;
static int                       s_exit_chain     = 0;
static int                       s_hle_diag_any   = 0;
static int                       s_bt_every       = 0;
static int                       s_trace          = 0;
static long long                 s_trace_at       = 0;
static long long                 s_trace_tid      = -1;
static time_t                    s_trace_t0       = 0;
static long                      s_ha             = 0;
static int                       s_hangdump_on    = 0;
static const char*               s_force_hle_env  = nullptr;  /* YDKJ_FORCE_HLE (NULL/empty = off) */
static uint32_t                  s_cri_evflag_ea = 0x006B4600u;
static int                       s_reentry_iso    = 1;         /* YDKJ_NO_REENTRY_ISO=1 disables */
static int                       s_spurs_trace    = 0;         /* SPURS_TRACE != NULL */
static int                       s_forceattr      = 0;         /* YDKJ_FORCEATTR */
static int                       s_guestinit      = 0;         /* YDKJ_GUESTINIT */
static int                       s_guestinit_cri  = 0;         /* YDKJ_GUESTINIT_CRI */
static int                       s_evflag_dir     = 0;         /* YDKJ_EVFLAG_DIR: 0 off, else 1 or 3 */
static int                       s_evflag_init    = 0;         /* YDKJ_EVFLAG_INIT */
static int                       s_cri_create_ok  = 0;         /* YDKJ_CRI_CREATE_OK */
static int                       s_flow_spurskernel = 0;       /* FLOW_SPURSKERNEL */
static int                       s_savedata       = 0;         /* YDKJ_SAVEDATA */
static int                       s_netoffline     = 0;         /* YDKJ_NETOFFLINE */

static void hle_ht_clear_fast(void)
{
    uint64_t old = __atomic_load_n(&s_hle_ht_pub, __ATOMIC_RELAXED);
    for (;;) {
        if ((old & 3u) == 0u) return;
        const uint64_t neu = old & ~3ull;
        if (__atomic_compare_exchange_n(&s_hle_ht_pub, &old, neu, 0,
                                        __ATOMIC_RELEASE, __ATOMIC_RELAXED))
            return;
    }
}

extern "C" void ps3_hle_register(uint32_t nid, const char* name, void* handler)
{
    if (!g_hle_inited) { ps3_nid_table_init(&g_hle_nids, g_hle_storage, HLE_NID_CAP); g_hle_inited = 1; }
    ps3_nid_table_add(&g_hle_nids, nid, name, handler);
    __atomic_store_n(&s_hle_ht_dirty, 1, __ATOMIC_RELEASE);
    hle_ht_clear_fast();
}

extern "C" uint32_t ps3_hle_count(void) { return g_hle_inited ? g_hle_nids.count : 0; }

/* Context-aware handlers: functions that need the full ppu_context (to read
 * args beyond the generic ABI, set registers like r13, touch memory, etc.).
 * Registered separately and dispatched before the generic table. */
typedef void (*hle_ctx_fn)(ppu_context*);
#define HLE_CTX_CAP 256
static struct { uint32_t nid; hle_ctx_fn fn; const char* name; uint8_t leaf; } g_ctx[HLE_CTX_CAP];
static uint32_t g_ctx_count = 0;
/* v98b FREEZE watchdog: nid -> registered ctx-handler name (watchdog thread only, not hot). */
extern "C" const char* ps3_hle_ctx_name(uint32_t nid)
{ for (uint32_t i = 0; i < g_ctx_count; i++) if (g_ctx[i].nid == nid) return g_ctx[i].name; return nullptr; }
extern "C" void ps3_fz_enter(ppu_context* ctx, uint32_t kind, uint32_t num, void* save);
extern "C" void ps3_fz_exit(ppu_context* ctx, const void* save);

static void hle_register_ctx_internal(uint32_t nid, const char* name, hle_ctx_fn fn, uint8_t leaf)
{
    if (g_ctx_count < HLE_CTX_CAP) {
        g_ctx[g_ctx_count].nid  = nid;
        g_ctx[g_ctx_count].fn   = fn;
        g_ctx[g_ctx_count].name = name ? name : "?";   /* named in the milestone log */
        g_ctx[g_ctx_count].leaf = leaf;
        g_ctx_count++;
        __atomic_store_n(&s_hle_ht_dirty, 1, __ATOMIC_RELEASE);
        hle_ht_clear_fast();
    }
}

extern "C" void ps3_hle_register_ctx(uint32_t nid, const char* name, hle_ctx_fn fn)
{
    hle_register_ctx_internal(nid, name, fn, 0u);
}

/* Leaf ctx handler: guaranteed not to re-enter guest code, modify ctx->gpr[2],
 * or clobber the caller's [sp+0x28] TOC slot, allowing the fast path to omit
 * the redundant post-call TOC reload and second guest store. */
extern "C" void ps3_hle_register_ctx_leaf(uint32_t nid, const char* name, hle_ctx_fn fn)
{
    hle_register_ctx_internal(nid, name, fn, 1u);
}

/* Is this NID implemented here? Lets a host boot harness that owns its own
 * import table decide, per import, whether to dispatch into these libraries or
 * fall back to its own stub -- without calling ps3_hle_call and getting an
 * "unresolved NID" error it cannot distinguish from a real failure. */
extern "C" int ps3_hle_has(uint32_t nid)
{
    for (uint32_t i = 0; i < g_ctx_count; i++)
        if (g_ctx[i].nid == nid) return 1;
    if (!g_hle_inited) return 0;
    ps3_nid_entry* e = ps3_nid_table_find(&g_hle_nids, nid);
    return (e && e->handler) ? 1 : 0;
}

/* Generic PPC integer/pointer ABI adapter. */
typedef uint64_t (*hle_generic)(uint64_t, uint64_t, uint64_t, uint64_t,
                                uint64_t, uint64_t, uint64_t, uint64_t);

/* Host VM store (defined in ppu_loader.cpp) — used for the TOC save below. */
#include "ppu_store_observer.h"
extern "C" uint8_t*      vm_base;
extern "C" uint64_t      g_ppu_st_lim2;
extern "C" unsigned char s_coh_bitmap[];
void vm_write64(uint64_t addr, uint64_t val);

#ifdef _WIN32
extern "C" unsigned char g_v243a_stflag[];
extern "C" volatile int  g_v243a_sel;
extern "C" unsigned char g_rsx_watch_pg[];
extern "C" void          rsx_watch_on_write(uint32_t ea, uint32_t size);
#else
extern "C" __attribute__((weak)) unsigned char g_v243a_stflag[];
extern "C" __attribute__((weak)) volatile int  g_v243a_sel;
extern "C" __attribute__((weak)) unsigned char g_rsx_watch_pg[];
extern "C" __attribute__((weak)) void          rsx_watch_on_write(uint32_t ea, uint32_t size);
#endif

#ifdef _MSC_VER
#define HLE_NOINLINE __declspec(noinline)
#define HLE_FORCEINLINE __forceinline
#else
#define HLE_NOINLINE __attribute__((noinline))
#define HLE_FORCEINLINE inline __attribute__((always_inline))
#endif

#ifdef _WIN32
static const int s_hle_rsx_watch_on = 1;
static const int s_hle_v243_present = 1;
#else
static const int s_hle_rsx_watch_on =
    (g_rsx_watch_pg != nullptr && rsx_watch_on_write != nullptr) ? 1 : 0;
static const int s_hle_v243_present =
    (g_v243a_stflag != nullptr && &g_v243a_sel != nullptr) ? 1 : 0;
#endif
/* g_v243a_sel only transitions -1 -> {0,1,2,3} once (v243a_lean_try). Remember
 * the first observed enabled state so the hot HLE store gate is one load/branch
 * instead of re-testing the weak-symbol flag and selector every call. */
static int s_hle_v243_ready = 0;
static HLE_FORCEINLINE int hle_v243_store_ready(void)
{
    if (__builtin_expect(__atomic_load_n(&s_hle_v243_ready, __ATOMIC_RELAXED), 1))
        return 1;
    if (s_hle_v243_present &&
        __atomic_load_n(&g_v243a_sel, __ATOMIC_RELAXED) == 3) {
        __atomic_store_n(&s_hle_v243_ready, 1, __ATOMIC_RELAXED);
        return 1;
    }
    return 0;
}
static inline void hle_rsx_watch_check(uint32_t ea, uint32_t size)
{
    if (__builtin_expect(!s_hle_rsx_watch_on, 0)) return;
    if (!size) return;
    const uint32_t p0 = ea >> 12;
    const uint32_t p1 = (uint32_t)(((uint64_t)ea + size - 1u) >> 12);
    if (__builtin_expect(g_rsx_watch_pg[p0] == 1u || (p1 != p0 && g_rsx_watch_pg[p1] == 1u), 0))
        rsx_watch_on_write(ea, size);
}

/* Cold half of the shared guest 64-bit store: flagged lines, non-lean mode,
 * or non-standard VM limits. Kept out of line so the HLE dispatch hot paths
 * inline the v243 lean store with no call and no extra frame. */
HLE_NOINLINE static void hle_vm_write64_slow(uint64_t a, uint64_t v)
{
    const uint32_t x = (uint32_t)a;
    if (__builtin_expect(hle_v243_store_ready(), 1)) {
        vm_write64(a, v);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        hle_rsx_watch_check(x, 8u);
        return;
    }
    if (__builtin_expect((uint64_t)(uint32_t)(x - 0x1000u) + 8u <= g_ppu_st_lim2 &&
                         (x & 127u) <= 120u, 1)) {
        const uint32_t line = x >> 7;
        if (__builtin_expect(((s_coh_bitmap[line >> 3] >> (line & 7u)) & 1u) == 0u, 1)) {
            const uint64_t be = __builtin_bswap64(v);
            memcpy(vm_base + x, &be, 8);
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            hle_rsx_watch_check(x, 8u);
            return;
        }
    }
    vm_write64(a, v);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    hle_rsx_watch_check(x, 8u);
}

static HLE_FORCEINLINE void hle_vm_write64_fast(uint64_t a, uint64_t v)
{
    const uint32_t x = (uint32_t)a;
    if (__builtin_expect(hle_v243_store_ready(), 1)) {
        /* g_v243a_stflag bit0 = SPU reservation, bit1 = null/wrap/RSX-watch-armed page. */
        if (__builtin_expect((x & 127u) <= 120u && !(g_v243a_stflag[x >> 7] & 3u), 1)) {
            const uint64_t be = __builtin_bswap64(v);
            memcpy(vm_base + x, &be, 8);
            return;
        }
    }
    hle_vm_write64_slow(a, v);
}

/* Breadcrumb for the crash reporter: the last firmware import dispatched, so a
 * host AV inside an HLE handler names the culprit NID/function. Isolated on its
 * own cache line and only written when HLESTAT is enabled so cross-thread HLE
 * calls never bounce g_abx / g_hlestat_on / fast-path config globals. */
extern "C" {
alignas(64) uint32_t    g_last_hle_nid  = 0;
const char*             g_last_hle_name = "";
}

/* Which HLE each guest thread is currently INSIDE, indexed by ctx->thread_id.
 *
 * g_last_hle_name is a single global, so with several threads calling it names
 * whoever called most recently -- useless for "what is thread N wedged in".
 * A thread blocked in a host wait also leaves a stale CTR behind (Tokyo
 * Jungle's main thread reports CTR=sys_lwmutex_unlock long after that call
 * returned), so the CTR the watchdog prints is not the answer either. This is:
 * set on entry, cleared on every exit path by the guard below. */
#define PS3_HLE_INFLIGHT_MAX 64
extern "C" { const char* g_hle_inflight[PS3_HLE_INFLIGHT_MAX] = { nullptr }; }

/* Real-PRX bridge: a loaded system PRX (libsre = cellSpurs/cellSync) may export
 * this NID. If so, dispatch into the REAL recompiled Sony code (its OPD -> our
 * indirect dispatcher -> the registered lifted libsre function) instead of the
 * HLE stub. prx_resolve_export returns 0 when no PRX exports the NID, so this is
 * a no-op when no PRX is loaded. */
extern "C" uint32_t prx_resolve_export(uint32_t nid);
extern "C" uint32_t prx_export_registry_count(void);
extern "C" void     ps3_indirect_call(ppu_context* ctx);
extern "C" uint32_t vm_read32(uint64_t a);
extern "C" uint64_t vm_read64(uint64_t a);
extern "C" void     vm_write32(uint64_t a, uint32_t v);
extern "C" uint64_t ppu_guest_call(uint32_t opd,
                                    uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3,
                                    uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7);
/* Weak on POSIX: builds that don't link cellGcmSys.c (test harnesses) get a null and skip. */
#ifdef _WIN32
extern "C" void ppu_gcm_pump(void);
extern "C" volatile long g_gcm_user_pending;
extern "C" void hle_sys_lwmutex_lock_fast(ppu_context* ctx);
extern "C" void hle_sys_lwmutex_unlock_fast(ppu_context* ctx);
#else
extern "C" __attribute__((weak)) void ppu_gcm_pump(void);
extern "C" __attribute__((weak)) volatile long g_gcm_user_pending;
extern "C" __attribute__((weak)) void hle_sys_lwmutex_lock_fast(ppu_context* ctx);
extern "C" __attribute__((weak)) void hle_sys_lwmutex_unlock_fast(ppu_context* ctx);
#endif

#ifdef _WIN32
static const int s_hle_gcm_pump_on = 1;
#else
static const int s_hle_gcm_pump_on =
    (ppu_gcm_pump != nullptr && &g_gcm_user_pending != nullptr) ? 1 : 0;
#endif
static inline void hle_gcm_pump_if_pending(void)
{
    if (__builtin_expect(!s_hle_gcm_pump_on, 0)) return;
    if (__builtin_expect(__atomic_load_n(&g_gcm_user_pending, __ATOMIC_RELAXED) != 0, 0))
        ppu_gcm_pump();
}
/* The SPURS SPU kernel spawn hook, whose real definition is per-port
 * (flow_spurs_kernel.c). This used to be a weak extern DECLARATION written at
 * block scope inside ps3_hle_call, guarded by a test of its own address -- so
 * it read exactly like an optional hook and was not one. A weak attribute on a
 * block-scope declaration does not make the symbol weak, and a weak reference
 * with no definition anywhere is an undefined symbol on Mach-O regardless. Any
 * build without that per-port file failed to link, which is every build except
 * one, and it went unnoticed because nothing else had ever linked this
 * scaffold. A weak DEFINITION is the shape that works, and it is the one
 * ppu_hle_register_all at the bottom of this file already uses: the port's
 * strong definition overrides it, and everyone else gets the no-op. */
extern "C" void flow_spurs_kernel_spawn_postinit(void) __attribute__((weak));
extern "C" void flow_spurs_kernel_spawn_postinit(void) {}
#include "../platform/win32_backtrace.h"   /* RtlCaptureStackBackTrace / GetModuleHandleA on POSIX */

/* An unresolved NID is a firmware import we never registered. Returning
 * CELL_OK "so the game keeps going" is the single biggest source of
 * days-long debugging in this project: the title reads back untouched
 * out-params and proceeds on fabricated state, then deadlocks or crashes
 * far from the actual gap. The unregistered mouse (a phantom device polled
 * forever) and six whole modules whose names never matched a source file
 * all reached the game this way.
 *
 * So: report every DISTINCT unresolved NID exactly once (not a global
 * first-40 cap that hides everything after the 40th unique import), count
 * how often each is hit, and make the fabricated return an explicit CHOICE
 * rather than the silent default.
 *
 * The default stays CELL_OK, because faking is currently LOAD-BEARING: LBP
 * calls cellFsSdataOpen (0xB1840B53, its encrypted data file) and cellHttpsInit
 * (0x522180BC) during early boot and shuts down cleanly if either fails, so
 * PS3_HLE_UNRESOLVED=fail dies at 144 log lines vs ~148,000. The days-long
 * debugging was never caused by the fake per se -- it was caused by the fake
 * being SILENT (a global first-40-line cap hid every import past the 40th). So
 * the fix is visibility: report each DISTINCT unresolved NID once, with a hit
 * count, always. `fail` remains available to A/B which missing import is
 * load-bearing -- run it and read the two or three NIDs it reports.
 *
 *   PS3_HLE_UNRESOLVED = ok   (default): r3 = CELL_OK, reported once per NID.
 *                        = fail: r3 = CELL_ERROR_ERROR, to find load-bearing
 *                                imports (expect an early, clean shutdown).
 */
[[maybe_unused]] static void ps3_hle_unresolved(uint32_t nid, ppu_context* ctx)
{
    enum { CELL_ERROR_ERROR = (int)0x8001003Fu };  /* generic CELL failure */
    static int s_fake = -1;
    if (s_fake < 0) {
        const char* m = getenv("PS3_HLE_UNRESOLVED");
        s_fake = (m && (m[0]=='f' || m[0]=='F')) ? 0 : 1;   /* "fail" -> error, else fake */
    }
    /* First-seen set: report each NID once, then count silently. Linear scan
     * over a small array -- the count of DISTINCT unresolved NIDs a title hits
     * is tens, not thousands (the log-flooders are all the SAME NID). */
    static uint32_t seen[512];
    static uint32_t hits[512];
    static uint32_t n_seen = 0;
    uint32_t i = 0;
    for (; i < n_seen; i++) if (seen[i] == nid) break;
    if (i == n_seen && n_seen < 512) { seen[n_seen] = nid; hits[n_seen] = 0; n_seen++; }
    uint32_t count = (i < 512) ? ++hits[i] : 0;
    (void)count;
    if (count == 1) {
        char blood_name[128] = {0};
        if (blood_hybrid_resolve_nid(nid, blood_name, sizeof blood_name)) {
            fprintf(stderr, "[hle] UNRESOLVED NID 0x%08X (%s via Pure-Blood ps3_nid_db) -> faking %s\n",
                    nid, blood_name, s_fake ? "CELL_OK" : "CELL_ERROR_ERROR");
        } else {
            fprintf(stderr, "[hle] UNRESOLVED NID 0x%08X -> faking %s "
                            "(unregistered import%s)\n",
                    nid, s_fake ? "CELL_OK" : "CELL_ERROR_ERROR",
                    s_fake ? "; PS3_HLE_UNRESOLVED=fail to find load-bearing ones"
                           : "");
        }
    }

    ctx->gpr[3] = s_fake ? 0u : (uint64_t)(uint32_t)CELL_ERROR_ERROR;
}

extern "C" void ppu_prof_stamp(void* ctx, unsigned lr);
extern "C" uint32_t ppu_prof_resolve_host(void* ra);
/* v96b (FPS): two per-call linear/binary searches of ps3_hle_call, cached.
 * 1) host return address -> guest function (a binary search over every lifted
 *    function, ~15 dependent probes, on EVERY HLE call just for the profiler
 *    breadcrumb): the table is fixed once built, so the answer per address is too.
 *    Key = low 32 bits of the address (unique inside the exe image).
 * 2) nid -> first matching g_ctx[] index. g_ctx is append-only and the dispatch
 *    takes the FIRST match, so a found index never changes; a miss is remembered
 *    together with g_ctx_count and re-scanned when that grows.
 * Entries are single 64-bit words (atomic on x64); a torn/raced slot only costs a
 * re-scan. PS3_HLE_CACHE=0 = always scan. */
extern "C" volatile int g_abx;   /* ppu_loader.cpp (in-run A/B bits) */
extern "C" {
alignas(64) int                         g_hlestat_on = -1;
alignas(64) volatile unsigned long long g_icall_main = 0;
}

static inline int hle_fast_cfg_allowed(void)
{
    return s_hle_cfg_inited &&
           !g_hlestat_on &&
           !s_hle_diag_any &&
           s_msf_off &&
           s_cache_on &&
           !s_cache_verify &&
           !s_ptrcheck &&
           !s_tunerfix &&
           !s_hle_has_prx;
}

static inline int hle_is_special_nid(uint32_t nid, int gcm_done)
{
    if (nid == 0u || nid == 0xE6F2C1E7u /*sys_process_exit*/ || nid == 0xE0998DBFu /*TUNERFIX*/)
        return 1;
    if (!gcm_done && (nid == 0xD0B1D189u /*cellGcmSetTile*/ || nid == 0xDC09357Eu /*SetDisplayBuffer*/))
        return 1;
    return 0;
}

static inline int hle_ht_set_has(const HleFastTable* tab, uint32_t h, uint32_t nid)
{
    const HleFastSet* set = &tab->sets[h];
    return set->e[0].nid == nid || set->e[1].nid == nid;
}

static inline int hle_ht_put_empty(HleFastTable* tab, uint32_t h, uint32_t nid,
                                   uint32_t kind, void* fn, const char* name)
{
    HleFastSet* set = &tab->sets[h];
    for (uint32_t w = 0; w < HLE_HT_WAYS; w++) {
        HleFastEntry* slot = &set->e[w];
        if (slot->kind == 0) {
            slot->nid = nid;
            slot->kind = kind;
            slot->fn = fn;
            slot->name = name ? name : "?";
            return 1;
        }
    }
    return 0;
}

static inline void hle_ht_insert(HleFastTable* tab, uint32_t nid, uint32_t kind, void* fn, const char* name)
{
    const uint32_t h1 = (nid * 2654435761u) >> HLE_HT_SHIFT;
    const uint32_t h2 = (nid * HLE_HT_H2_MUL) >> HLE_HT_SHIFT;
    if (hle_ht_set_has(tab, h1, nid) || (h2 != h1 && hle_ht_set_has(tab, h2, nid)))
        return;   /* first match wins */
    if (hle_ht_put_empty(tab, h1, nid, kind, fn, name)) return;
    if (h2 != h1 && hle_ht_put_empty(tab, h2, nid, kind, fn, name)) return;

    /* Both candidate sets are full (rare at ~1.2k NIDs in 4096 slots): cuckoo
     * displacement during cold rebuild. Every displaced key is swapped into one
     * of its own two hash sets, keeping the lookup invariant intact. */
    uint32_t cnid = nid, ckind = kind;
    void* cfn = fn;
    const char* cname = name;
    uint32_t rng = nid * 2654435761u;
    if (!rng) rng = 1u;
    for (int kick = 0; kick < 128; kick++) {
        const uint32_t ch1 = (cnid * 2654435761u) >> HLE_HT_SHIFT;
        const uint32_t ch2 = (cnid * HLE_HT_H2_MUL) >> HLE_HT_SHIFT;
        if (hle_ht_put_empty(tab, ch1, cnid, ckind, cfn, cname)) return;
        if (ch2 != ch1 && hle_ht_put_empty(tab, ch2, cnid, ckind, cfn, cname)) return;
        const uint32_t bh = (rng & 1u) ? ch1 : ch2;
        const uint32_t bw = (rng >> 1) & 1u;
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        HleFastEntry victim = tab->sets[bh].e[bw];
        HleFastEntry* dst = &tab->sets[bh].e[bw];
        dst->nid = cnid;
        dst->kind = ckind;
        dst->fn = cfn;
        dst->name = cname ? cname : "?";
        cnid = victim.nid;
        ckind = victim.kind;
        cfn = victim.fn;
        cname = victim.name;
        if (ckind == 0) return;
    }
    /* Pathological load: the carried entry falls back to the exact slow path. */
}

static HLE_FORCEINLINE const HleFastEntry* hle_ht_lookup(const HleFastTable* tab, uint32_t nid)
{
    const uint32_t h1 = (nid * 2654435761u) >> HLE_HT_SHIFT;
    const HleFastSet* set = &tab->sets[h1];
    if (__builtin_expect(set->e[0].nid == nid, 1)) return &set->e[0];
    if (set->e[1].nid == nid) return &set->e[1];
    const uint32_t h2 = (nid * HLE_HT_H2_MUL) >> HLE_HT_SHIFT;
    if (h2 == h1) return nullptr;
    set = &tab->sets[h2];
    if (set->e[0].nid == nid) return &set->e[0];
    if (set->e[1].nid == nid) return &set->e[1];
    return nullptr;
}

/* L1-resident per-thread NID cache in front of the 128 KB shared table. Hot
 * imports repeat a handful of NIDs (event/sync/fs helpers) while the shared
 * table's random sets usually live in L2. Four fully-associative entries packed
 * into 32 bytes each (128 bytes total, two cache lines) are keyed by
 * (nid, published generation) using the generation embedded in the table
 * itself, so a rebuild or double-buffer flip invalidates them without a global
 * flush. Recent hits move to way 0, keeping the common repeating NID a single
 * compare away. */
#define HLE_NID_CACHE_WAYS 4u
struct HleFastCacheEntry {
    uint64_t key;     /* (generation << 32) | nid, compared in one load */
    uint32_t kind;
    uint32_t pad;
    void*    fn;
    const char* name;
};
static_assert(sizeof(HleFastCacheEntry) == 32, "HleFastCacheEntry must stay compact");
alignas(64) static thread_local HleFastCacheEntry s_hle_nid_cache[HLE_NID_CACHE_WAYS];
/* Non-way-0 hits (promoted to way 0) and shared-table misses. Out of line so
 * the hot dispatch only compares way 0 and stays frameless/spill-free. */
HLE_NOINLINE static const HleFastCacheEntry* hle_ht_lookup_cached(const HleFastTable* tab,
                                                                 uint32_t gen, uint32_t nid)
{
    HleFastCacheEntry* const c = s_hle_nid_cache;
    const uint64_t key = ((uint64_t)gen << 32) | nid;
    if (c[1].key == key) {
        HleFastCacheEntry t = c[1]; c[1] = c[0]; c[0] = t;
        return &c[0];
    }
    if (c[2].key == key) {
        HleFastCacheEntry t = c[2]; c[2] = c[0]; c[0] = t;
        return &c[0];
    }
    if (c[3].key == key) {
        HleFastCacheEntry t = c[3]; c[3] = c[0]; c[0] = t;
        return &c[0];
    }
    const HleFastEntry* e = hle_ht_lookup(tab, nid);
    if (!e) return nullptr;
    c[3] = c[2];
    c[2] = c[1];
    c[1] = c[0];
    c[0].key  = key;
    c[0].kind = e->kind;
    c[0].fn   = e->fn;
    c[0].name = e->name;
    return &c[0];
}

HLE_NOINLINE static void hle_fast_rebuild(void)
{
    if (__atomic_exchange_n(&s_hle_ht_lock, 1, __ATOMIC_ACQUIRE) != 0)
        return;
    __atomic_store_n(&s_hle_ht_dirty, 0, __ATOMIC_SEQ_CST);
    const uint32_t ctx_n = g_ctx_count;
    const uint32_t nid_n = g_hle_inited ? g_hle_nids.count : 0u;
    const int has_prx = (prx_export_registry_count() != 0);
    s_hle_has_prx = has_prx;
    const int gcm_done = __atomic_load_n(&s_gcm_trace_done, __ATOMIC_ACQUIRE);

    const uint64_t old_pub = __atomic_load_n(&s_hle_ht_pub, __ATOMIC_RELAXED);
    const uint32_t next_idx = ((uint32_t)old_pub >> 2 & 1u) ^ 1u;
    const uint32_t next_gen = (uint32_t)(old_pub >> 32) + 1u;
    HleFastTable* next = &s_hle_ht_buf[next_idx];
    memset(next->sets, 0, sizeof(next->sets));

    int lwm_lock_seen = 0, lwm_lock_exact = 0;
    int lwm_unlock_seen = 0, lwm_unlock_exact = 0;
    for (uint32_t i = 0; i < ctx_n; i++) {
        const uint32_t nid = g_ctx[i].nid;
        if (nid == 0x1573DC3Fu && !lwm_lock_seen) {
            lwm_lock_seen = 1;
            lwm_lock_exact = (g_ctx[i].fn != nullptr &&
                              (void*)g_ctx[i].fn == (void*)hle_sys_lwmutex_lock_fast);
        } else if (nid == 0x1BC200F4u && !lwm_unlock_seen) {
            lwm_unlock_seen = 1;
            lwm_unlock_exact = (g_ctx[i].fn != nullptr &&
                                (void*)g_ctx[i].fn == (void*)hle_sys_lwmutex_unlock_fast);
        }
        if (hle_is_special_nid(nid, gcm_done)) continue;
        const uint32_t kind = !g_ctx[i].fn ? 4u : (g_ctx[i].leaf ? 2u : 3u);
        hle_ht_insert(next, nid, kind, (void*)g_ctx[i].fn, g_ctx[i].name);
    }
    for (uint32_t i = 0; i < nid_n; i++) {
        const uint32_t nid = g_hle_nids.entries[i].nid;
        if (hle_is_special_nid(nid, gcm_done)) continue;
        void* fn = g_hle_nids.entries[i].handler;
        const uint32_t kind = fn ? 1u : 4u;
        hle_ht_insert(next, nid, kind, fn, g_hle_nids.entries[i].name);
    }

    const uint32_t nid_n2 = g_hle_inited ? g_hle_nids.count : 0u;
    if (!__atomic_load_n(&s_hle_ht_dirty, __ATOMIC_ACQUIRE) &&
        g_ctx_count == ctx_n && nid_n2 == nid_n) {
        const int allow = hle_fast_cfg_allowed();
        const int lwm_direct = (lwm_lock_exact && lwm_unlock_exact);
        const uint64_t mode = (uint64_t)(allow ? (lwm_direct ? 2u : 1u) : 0u);
        const uint64_t pub = ((uint64_t)next_gen << 32) | ((uint64_t)next_idx << 2) | mode;
        __atomic_store_n(&s_hle_ht_pub, pub, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&s_hle_ht_lock, 0, __ATOMIC_RELEASE);
}

HLE_NOINLINE static void hle_cfg_init(void)
{
    while (__atomic_exchange_n(&s_hle_cfg_lock, 1, __ATOMIC_ACQUIRE) != 0) {}
    if (!s_hle_cfg_inited) {
        const char* e;
        e = getenv("HLESTAT");              g_hlestat_on   = (e && *e == '1') ? 1 : 0;
        e = getenv("PS3_HLE_CACHE");        s_cache_on     = (e && *e == '0') ? 0 : 1;
        e = getenv("PS3_HLE_CACHE_VERIFY"); s_cache_verify = (e && *e == '1') ? 1 : 0;
        e = getenv("FREEZE_DUMP");          s_fz_off       = (e && *e == '0') ? 1 : 0;
        e = getenv("PS3_MILESTONE_OUT");    s_msf_off      = (e && *e) ? 0 : 1;
        e = getenv("FLOW_NOSPILL");         s_nospill      = e ? 1 : 0;
        e = getenv("PS3_HLE_PTRCHECK");     s_ptrcheck     = e ? 1 : 0;
        e = getenv("YDKJ_TUNERFIX");        s_tunerfix     = e ? 1 : 0;
        e = getenv("PS3_EXIT_CHAIN");       s_exit_chain   = e ? 1 : 0;
        e = getenv("INFAMOUS_HANGDUMP");    s_hangdump_on  = e ? 1 : 0;
        e = getenv("PS3_AB");               s_ab_active    = (e && *e == '1') ? 1 : 0;
        s_inflight_on = (!s_fz_off || s_hangdump_on) ? 1 : 0;
        e = getenv("HLE_BT_EVERY");         s_bt_every     = e ? atoi(e) : 0;
        e = getenv("PS3_HLE_TRACE");        s_trace        = e ? atoi(e) : 0;
        e = getenv("PS3_HLE_TRACE_AT");     s_trace_at     = e ? atoll(e) : 0;
        e = getenv("PS3_HLE_TRACE_TID");    s_trace_tid    = e ? atoll(e) : -1;
        if (s_trace > 0) s_trace_t0 = time(NULL);
        e = getenv("PS3_HLE_ARGS");         s_ha           = e ? (long)strtoul(e, 0, 16) : 0;
        e = getenv("YDKJ_FORCE_HLE");       s_force_hle_env = (e && *e) ? e : nullptr;
        e = getenv("YDKJ_CRI_EVFLAG");      s_cri_evflag_ea = e ? (uint32_t)strtoul(e, 0, 16) : 0x006B4600u;
        e = getenv("YDKJ_NO_REENTRY_ISO");  s_reentry_iso   = (e && e[0] == '1') ? 0 : 1;
        e = getenv("SPURS_TRACE");          s_spurs_trace   = e ? 1 : 0;
        e = getenv("YDKJ_FORCEATTR");       s_forceattr     = e ? 1 : 0;
        e = getenv("YDKJ_GUESTINIT");       s_guestinit     = e ? 1 : 0;
        e = getenv("YDKJ_GUESTINIT_CRI");   s_guestinit_cri = e ? 1 : 0;
        e = getenv("YDKJ_EVFLAG_DIR");      s_evflag_dir    = e ? (e[0] == '1' ? 1 : 3) : 0;
        e = getenv("YDKJ_EVFLAG_INIT");     s_evflag_init   = e ? 1 : 0;
        e = getenv("YDKJ_CRI_CREATE_OK");   s_cri_create_ok = e ? 1 : 0;
        e = getenv("FLOW_SPURSKERNEL");     s_flow_spurskernel = e ? 1 : 0;
        e = getenv("YDKJ_SAVEDATA");        s_savedata      = e ? 1 : 0;
        e = getenv("YDKJ_NETOFFLINE");      s_netoffline    = e ? 1 : 0;
        s_hle_diag_any = (s_bt_every > 0 || s_trace > 0 || s_ha != 0) ? 1 : 0;
        s_hle_has_prx  = (prx_export_registry_count() != 0);
        if (s_cache_verify || !s_cache_on) {
            fprintf(stderr, "[HLE] v221B NID lookup cache: %s%s (ABX 0x100 / PS3_HLE_CACHE=0 = linear scan)\n",
                    s_cache_on ? "ON" : "off", s_cache_verify ? " + VERIFY" : "");
        }
        __atomic_store_n(&s_hle_cfg_inited, 1, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&s_hle_cfg_lock, 0, __ATOMIC_RELEASE);
}

#define HLE_RA_SET_BITS    9u
#define HLE_RA_SETS        (1u << HLE_RA_SET_BITS)     /* 512 sets */
#define HLE_RA_WAYS        2u                          /* 1024 entries (8 KB) */
#define HLE_RA_SHIFT       (32u - HLE_RA_SET_BITS)     /* 23 */
static inline int hle_cache_on(void) { return s_cache_on; }
/* guest_addr:32 | host_ra_lo32:32, 2-way set-associative (one 16-byte line). */
alignas(64) static uint64_t s_hle_ra_cache[HLE_RA_SETS][HLE_RA_WAYS];
HLE_NOINLINE static uint32_t hle_resolve_host_miss(void* ra)
{
    const uint32_t k = (uint32_t)(uintptr_t)ra;
    const uint32_t s = (k * 2654435761u) >> HLE_RA_SHIFT;
    const uint64_t e0 = __atomic_load_n(&s_hle_ra_cache[s][0], __ATOMIC_RELAXED);
    const uint32_t g = ppu_prof_resolve_host(ra);
    if (__builtin_expect(k != 0, 1)) {
        const uint64_t v = ((uint64_t)g << 32) | k;
        if (e0 == 0) __atomic_store_n(&s_hle_ra_cache[s][0], v, __ATOMIC_RELAXED);
        else         __atomic_store_n(&s_hle_ra_cache[s][1], v, __ATOMIC_RELAXED);
    }
    return g;
}
static inline uint32_t hle_resolve_host_cached_fast(void* ra)
{
    const uint32_t k = (uint32_t)(uintptr_t)ra;
    const uint32_t s = (k * 2654435761u) >> HLE_RA_SHIFT;
    const uint64_t e0 = __atomic_load_n(&s_hle_ra_cache[s][0], __ATOMIC_RELAXED);
    if (__builtin_expect((uint32_t)e0 == k, 1)) return (uint32_t)(e0 >> 32);
    const uint64_t e1 = __atomic_load_n(&s_hle_ra_cache[s][1], __ATOMIC_RELAXED);
    if (__builtin_expect((uint32_t)e1 == k, 1)) return (uint32_t)(e1 >> 32);
    return hle_resolve_host_miss(ra);
}
static uint32_t hle_resolve_host_cached(void* ra)
{
    if (!hle_cache_on()) return ppu_prof_resolve_host(ra);
    const uint32_t k = (uint32_t)(uintptr_t)ra;
    const uint32_t s = (k * 2654435761u) >> HLE_RA_SHIFT;
    const uint64_t e0 = __atomic_load_n(&s_hle_ra_cache[s][0], __ATOMIC_RELAXED);
    if (__builtin_expect(e0 && (uint32_t)e0 == k, 1)) return (uint32_t)(e0 >> 32);
    const uint64_t e1 = __atomic_load_n(&s_hle_ra_cache[s][1], __ATOMIC_RELAXED);
    if (__builtin_expect(e1 && (uint32_t)e1 == k, 1)) return (uint32_t)(e1 >> 32);
    return hle_resolve_host_miss(ra);
}
static uint32_t hle_ctx_first(uint32_t nid)   /* start index for the g_ctx scan */
{
    alignas(64) static uint64_t c[1024];   /* nid:32 | count_at_miss:16 | index+1:16 */
    const uint32_t n = g_ctx_count;
    if (__builtin_expect(!hle_cache_on(), 0)) return 0;
    const uint32_t h = (nid * 2654435761u) >> 22;
    const uint64_t e = __atomic_load_n(&c[h], __ATOMIC_RELAXED);
    if (__builtin_expect(e && (uint32_t)(e >> 32) == nid, 1)) {
        const uint32_t i1 = (uint32_t)e & 0xFFFFu;
        if (i1) return i1 - 1;
        if (((uint32_t)e >> 16) == n) return n;            /* known miss at this count */
    }
    for (uint32_t i = 0; i < n; i++)
        if (g_ctx[i].nid == nid) { __atomic_store_n(&c[h], ((uint64_t)nid << 32) | (i + 1), __ATOMIC_RELAXED); return i; }
    __atomic_store_n(&c[h], ((uint64_t)nid << 32) | ((uint64_t)(n & 0xFFFFu) << 16), __ATOMIC_RELAXED);
    return n;
}
/* v221B HLE_NID_CACHE: exact (same entry returned). ABX 0x100 = old linear scan (in-run A/B); PS3_HLE_CACHE=0 disables it too. */
static inline int hle_nid_verify(void) { return s_cache_verify; }
static ps3_nid_entry* hle_nid_cached(uint32_t nid)
{
    if (!g_hle_inited) return nullptr;
    if (__builtin_expect((s_ab_active && (g_abx & 0x100)) || !hle_cache_on(), 0))
        return ps3_nid_table_find(&g_hle_nids, nid);
    alignas(64) static uint64_t c[2048];
    const uint32_t n = g_hle_nids.count;
    const uint32_t h = (nid * 2654435761u) >> 21;
    const uint64_t e = __atomic_load_n(&c[h], __ATOMIC_RELAXED);
    if (__builtin_expect(e && (uint32_t)(e >> 32) == nid, 1)) {
        const uint32_t i1 = (uint32_t)e & 0xFFFFu;
        ps3_nid_entry* const hit = i1 && i1 <= n ? &g_hle_nids.entries[i1 - 1]
                                 : (!i1 && (((uint32_t)e >> 16) & 0xFFFFu) == (n & 0xFFFFu)) ? nullptr   /* known miss at this count */
                                 : (ps3_nid_entry*)(uintptr_t)1;                                        /* stale: re-scan */
        if (hit != (ps3_nid_entry*)(uintptr_t)1) {
            if (__builtin_expect(hle_nid_verify(), 0)) {   /* PS3_HLE_CACHE_VERIFY=1: compare every hit with the scan */
                static volatile long n_chk = 0, n_bad = 0; const long c2 = _InterlockedIncrement(&n_chk);
                if (ps3_nid_table_find(&g_hle_nids, nid) != hit) { const long b = _InterlockedIncrement(&n_bad);
                    if (b <= 16) fprintf(stderr, "[HLE] v221B NID cache VERIFY MISMATCH nid 0x%08X (%ld of %ld)\n", nid, b, c2); }
                if ((c2 & 0xFFFFF) == 0) fprintf(stderr, "[HLE] v221B NID cache verify: %ld checks, %ld mismatches\n", c2, (long)n_bad);
            }
            return hit;
        }
    }
    ps3_nid_entry* r = ps3_nid_table_find(&g_hle_nids, nid);
    __atomic_store_n(&c[h], ((uint64_t)nid << 32) | (r ? (uint64_t)((uint32_t)(r - g_hle_nids.entries) + 1u)
                                                       : ((uint64_t)(n & 0xFFFFu) << 16)), __ATOMIC_RELAXED);
    return r;
}
/* v221B HLE_TRIM: skip ps3_fz_enter/exit when FREEZE_DUMP=0 and ps3_msf when PS3_MILESTONE_OUT is unset/empty.
 * Exact. ABX 0x100 = old (call them anyway). */
static inline int hle_fz_needed(void)  { return !s_fz_off  || (s_ab_active && (g_abx & 0x100)); }
static inline int hle_msf_needed(void) { return !s_msf_off || (s_ab_active && (g_abx & 0x100)); }
#define HLE_MSF(...) do { if (hle_msf_needed()) ps3_msf(__VA_ARGS__); } while (0)

HLE_NOINLINE static void hle_dump_exit_chain(ppu_context* ctx)
{
    uint32_t sp = (uint32_t)ctx->gpr[1];
    fprintf(stderr, "[exit-chain] code=0x%X lr=0x%08X sp=0x%08X\n", (uint32_t)ctx->gpr[3], (uint32_t)ctx->lr, sp);
    /* Scan the guest stack for words in the lifted code range — saved return
     * addresses; a lifted func name IS its guest addr. (back-chain LR slots are
     * 0 under the DRAIN/fragment model, so scan instead of walk.) */
    { uint32_t prev=0; int found=0; char b[1600]; int p=snprintf(b,sizeof b,"[exit-chain] codeptrs:");
      for(uint32_t a=sp; a<sp+0x3000 && a<0x0FF00000u && found<60; a+=4){ uint32_t v=vm_read32(a);
        if(((v>=0x00010000u&&v<0x00900000u)||(v>=0x30000000u&&v<0x30100000u)) && v!=0x008969A8u){
          if(v!=prev){ p+=snprintf(b+p,sizeof(b)-p," %08X",v); prev=v; found++; } } }
      fprintf(stderr,"%s\n",b); }
#ifdef _WIN32
    { void* bt[40]; unsigned short fr=RtlCaptureStackBackTrace(0,40,bt,0);
      char* mb=(char*)GetModuleHandleA(0); char line[1100]; int p=snprintf(line,sizeof line,"[exit-chain] HOST-bt rva:");
      for(int i=0;i<fr;i++) p+=snprintf(line+p,sizeof(line)-p," %llX",(unsigned long long)((char*)bt[i]-mb));
      fprintf(stderr,"%s\n",line); }
#endif
}

extern "C" {
    void ppu_dump_guest_stack(ppu_context*, const char*);
    void ppu_dump_bctrl_ring(uint32_t, const char*);
    void ppu_guest_callstack(const char*);
    extern uint32_t g_ydkj_real_spurs_ea;
    extern uint32_t g_ydkj_real_taskset_ea;
}

/* Cold PRX diagnostics / YDKJ experiment hooks, outlined so the per-call HLE
 * dispatch in ps3_hle_call_impl_ra stays compact in I-cache. All switches were
 * cached once in hle_cfg_init (no getenv on the dispatch path). */
HLE_NOINLINE static void hle_prx_pre_call_diag(uint32_t nid, ppu_context* ctx, uint32_t code)
{
    if (__builtin_expect(s_spurs_trace, 0)) {
        fprintf(stderr, "[SPURSTRACE] nid=0x%08X -> libsre code=0x%08X  r3=0x%08X r4=0x%08X r5=0x%08X r6=0x%08X lr=0x%08X\n",
            nid, code, (uint32_t)ctx->gpr[3],(uint32_t)ctx->gpr[4],(uint32_t)ctx->gpr[5],(uint32_t)ctx->gpr[6],(uint32_t)ctx->lr);
        /* CRI task-arg trace: _cellSpursTaskAttributeInitialize (0xB8474EFF) carries the
         * CellSpursTaskArgument (16B). Dump all 8 arg regs + the r9/r10 targets so we can
         * find which game value becomes the task's r3 (wrong vs the RPCS3 dump). */
        if (nid==0xB8474EFFu) {
            fprintf(stderr,"[TASKARG] 0xB8474EFF r3..r10= %08X %08X %08X %08X %08X %08X %08X %08X (lr=0x%08X)\n",
                (uint32_t)ctx->gpr[3],(uint32_t)ctx->gpr[4],(uint32_t)ctx->gpr[5],(uint32_t)ctx->gpr[6],
                (uint32_t)ctx->gpr[7],(uint32_t)ctx->gpr[8],(uint32_t)ctx->gpr[9],(uint32_t)ctx->gpr[10],(uint32_t)ctx->lr);
            for (int rr=9; rr<=10; rr++){ uint32_t p=(uint32_t)ctx->gpr[rr];
                if (p>=0x10000 && p<0x0F000000u){ fprintf(stderr,"[TASKARG]   r%d@0x%08X:",rr,p);
                    for(int k=0;k<0x20;k+=4) fprintf(stderr," %08X",
                        (vm_base[p+k]<<24)|(vm_base[p+k+1]<<16)|(vm_base[p+k+2]<<8)|vm_base[p+k+3]);
                    fprintf(stderr,"\n"); } } }
        /* Dump the struct state at the failing task-attach calls: libsre 0x300158C4
         * (nid 0x87630976) STATs unless struct+0xC==0xFF & +0xE in{1,3}; 0x30015AA4
         * (0x22AAB31D) validates the same struct. Show what our recomp left there. */
        if (nid==0x87630976u || nid==0x22AAB31Du) {
            ppu_guest_callstack(nid==0x87630976u?"CREATE-nid":"INIT-nid");
            uint32_t s3=(uint32_t)ctx->gpr[3];
            #define _RW(o) ((vm_base[s3+(o)]<<24)|(vm_base[s3+(o)+1]<<16)|(vm_base[s3+(o)+2]<<8)|vm_base[s3+(o)+3])
            /* Full task-descriptor dump: +0xC state(need FF), +0xE type, +0x74/+0x7C
             * handles (the helper 0x3000b140 does an atomic on *(+0x74)+0xda8 -> if 0,
             * garbage), +0x4/+0x7 stamp preconds. */
            fprintf(stderr, "  [state] struct@0x%08X:", s3);
            for (uint32_t o=0; o<0x80; o+=16) {
                fprintf(stderr, " |+%02X:", o);
                for (uint32_t k=0;k<16;k+=4) fprintf(stderr, "%08X ", _RW(o+k));
            }
            fprintf(stderr, "\n    +0C=%02X(need FF) +0E=%02X +74=%08X +7C=%08X\n",
                vm_base[s3+0xC], vm_base[s3+0xE], _RW(0x74), _RW(0x7C));
            /* The helper 0x3000b140 does a bitmap atomic on taskset(+0x74)+0xda8 --
             * the task-slot free bitmap CreateTaskset should have initialized. Dump it. */
            uint32_t ts = _RW(0x74);
            if (ts >= 0x40000000u && ts < 0x50000000u) {
                #define _RT(o) ((vm_base[ts+(o)]<<24)|(vm_base[ts+(o)+1]<<16)|(vm_base[ts+(o)+2]<<8)|vm_base[ts+(o)+3])
                fprintf(stderr, "    taskset@0x%08X +0xda8 slot-bitmap: %08X %08X %08X %08X | +0x00:%08X +0x08:%08X\n",
                    ts, _RT(0xda8), _RT(0xdac), _RT(0xdb0), _RT(0xdb4), _RT(0x00), _RT(0x08));
                #undef _RT
            }
            #undef _RW
        }
    }
    /* YDKJ_FORCEATTR (test): the create-task nid 0x87630976 (libsre 0x300158C4)
     * STATs because the task-attr struct(r3)+0xC != 0xFF -- the game runs create
     * before the attr-init (0x22AAB31D) that stamps it (a game-side vtable ordering
     * mis-lift). Force +0xC=0xFF here to test whether the task then creates + the
     * workload attaches + the cri decode runs (papering the ordering to probe the
     * NEXT gate). */
    if (nid==0x87630976u && s_forceattr) {
        uint32_t s3=(uint32_t)ctx->gpr[3];
        if (vm_base[s3+0xC]!=0xFF) { vm_base[s3+0xC]=0xFF;
            static int _f=0; if((_f < 4 && _f++ < 4)) fprintf(stderr,"[FORCEATTR] forced struct 0x%08X +0xC=0xFF before create-task\n",s3); }
    }
    /* YDKJ_GUESTINIT: the create-task (0x87630976) runs BEFORE the game's own
     * init of its task descriptor (r3), so descriptor+0xC != 0xFF -> STAT. Eagerly
     * invoke the REAL init (0x22AAB31D) on the descriptor first via the guest-caller
     * (ppu_guest_call runs it in a scratch ctx, so the create's args survive). This
     * does the FULL init incl. the task-slot alloc syscall -- unlike the raw +0xC
     * force (FORCEATTR) that hung -- then create proceeds against a valid descriptor. */
    if (nid==0x87630976u && s_guestinit) {
        uint32_t desc=(uint32_t)ctx->gpr[3];
        /* YDKJ_GUESTINIT_CRI: scope the eager-init to the CRI/movie create only
         * (taskset r4=0x40131000); leave the audio create (r4=0x4000C900) to its
         * tolerated STAT so the legal screen still renders while we test the movie. */
        uint32_t _ts=(uint32_t)ctx->gpr[4];
        if (s_guestinit_cri && _ts!=0x40131000u) { /* skip audio */ }
        else if (vm_base[desc+0xC]!=0xFF) {
            uint32_t iopd = prx_resolve_export(0x22AAB31Du);
            static int _g=0; if((_g < 6 && _g++ < 6)) fprintf(stderr,"[GUESTINIT] pre-init descriptor 0x%08X via 0x22AAB31D (opd=0x%08X) before create-task\n", desc, iopd);
            if (iopd) { ppu_guest_call(iopd, desc, 1, 8, 0x398, 0, 0, 0, 0);
                if(_g<=6) fprintf(stderr,"[GUESTINIT] after pre-init: descriptor 0x%08X +0xC=0x%02X\n", desc, vm_base[desc+0xC]); }
        }
    }
    /* CRI_ATTR: the real task-add libsre_func_30012310 (nid 0x1D46FEDF) STATs
     * 0x80410902 unless *(u32*)(r5+0)==1 -- r5 is the task-attribute struct the
     * game builds on the stack. Dump it to see how the game left it. */
    if (nid==0x1D46FEDFu && s_spurs_trace) {
        uint32_t a5=(uint32_t)ctx->gpr[5], a4=(uint32_t)ctx->gpr[4];
        #define _RD(b,o) ((vm_base[(b)+(o)]<<24)|(vm_base[(b)+(o)+1]<<16)|(vm_base[(b)+(o)+2]<<8)|vm_base[(b)+(o)+3])
        static int _a=0; if((_a < 2 && _a++ < 2)) fprintf(stderr,
            "[CRI_ATTR] task-add r3(taskset)=0x%08X r4=0x%08X r5(attr)=0x%08X r6(elf)=0x%08X\n"
            "           attr[0..0x1C]= %08X %08X %08X %08X %08X %08X %08X %08X  (attr[0] must be 1)\n",
            (uint32_t)ctx->gpr[3],a4,a5,(uint32_t)ctx->gpr[6],
            _RD(a5,0),_RD(a5,4),_RD(a5,8),_RD(a5,0xC),_RD(a5,0x10),_RD(a5,0x14),_RD(a5,0x18),_RD(a5,0x1C));
        #undef _RD
    }
    /* cellSpursEventFlagAttachLv2EventQueue (0x22AAB31D) validates the
     * event flag at r3 and returns CELL_SPURS_CORE_ERROR_PERM (0x80410909)
     * unless the direction byte at +0xE is 1 (SPU2PPU) or 3 (ANY2ANY) --
     * the check is plainly visible in lifted libsre at 0x30015AB4.
     *
     * YDKJ attaches a flag that _cellSpursEventFlagInitialize (0x5EF96465)
     * never ran on: the title imports that NID but never calls it, so +0xE
     * holds whatever the allocation left. Those four PERMs are why the
     * title shuts the taskset down without ever creating a task, which is
     * why no workload is ever READY and the SPU kernel has nothing to run.
     *
     * Logged whenever SPURS_TRACE is on. YDKJ_EVFLAG_DIR=<1|3> stamps a
     * valid direction to find the NEXT gate -- a probe, not a fix: the real
     * answer is to make the title's own event-flag init run. */
    if (nid == 0x22AAB31Du) {
        uint32_t ef = (uint32_t)ctx->gpr[3];
        if (vm_base && ef) {
            uint8_t dir = vm_base[ef + 0xE];
            static int _el = 0;
            if (s_spurs_trace && _el < 8) { _el++;
                fprintf(stderr, "[EVFLAG] attach flag=0x%08X +0C=%02X +0D=%02X "
                                "+0E=%02X (needs 1 or 3)\n",
                        ef, vm_base[ef+0xC], vm_base[ef+0xD], dir);
                fflush(stderr); }
            const int ed = s_evflag_dir;
            /* YDKJ_EVFLAG_INIT=1: run Sony's OWN initializer on the flag
             * rather than stamping bytes. Stamping +0xE only walks to the
             * next zero field -- it turned PERM (0x80410909) into
             * NULL_POINTER (0x80410911) -- because these flags are wholly
             * uninitialised, not one byte short.
             *
             * _cellSpursEventFlagInitialize (0x5EF96465, libsre 0x30015758)
             * is imported by the title and exported by libsre, but never
             * called: r3=spurs, r4=taskset, r5=eventFlag, r6=clearMode,
             * r7=direction (five args: r3..r7, confirmed from libsre 0x30015760). Same eager-init trick as
             * YDKJ_GUESTINIT above. Direction from YDKJ_EVFLAG_DIR (3 =
             * ANY2ANY by default; 1 = SPU2PPU).
             *
             * MEASURED: this does write the struct (+0C=FF +0D=00 +0E=03),
             * but it makes things WORSE, and the reason is informative.
             * 0x22AAB31D is itself the claim step: it lwarx's the byte at
             * +0xC, returns STAT if it is already 0xFF, and otherwise
             * stamps 0xFF to claim the flag. Pre-running 0x5EF96465 sets
             * +0xC=0xFF first, so the claim then sees its own stamp.
             *
             * Error walk, direction-stamp only vs eager-init:
             *   nothing      -> 0x80410909 PERM          (+0xE == 0)
             *   DIR only     -> 0x80410911 NULL_POINTER  (a later field is 0)
             *   eager init   -> 0x8041090F STAT          (self-inflicted)
             * So DIR-only is the furthest, and the real gap is that the
             * title never fills +0xD/+0xE and the pointer field the claim
             * dereferences. That code is title-side, not libsre. */
            if (s_evflag_init && dir != 1 && dir != 3) {
                uint32_t iopd = prx_resolve_export(0x5EF96465u);
                uint32_t want = (ed == 1) ? 1u : 3u;
                static int _ei = 0;
                if (iopd) {
                    if ((_ei < 6 && _ei++ < 6)) {
                        fprintf(stderr, "[EVFLAG] eager _cellSpursEventFlagInitialize"
                                        " flag=0x%08X spurs=0x%08X taskset=0x%08X dir=%u\n",
                                ef, g_ydkj_real_spurs_ea, g_ydkj_real_taskset_ea, want);
                        fflush(stderr); }
                    ppu_guest_call(iopd, g_ydkj_real_spurs_ea, g_ydkj_real_taskset_ea,
                                   ef, 0, want, 0, 0, 0);
                    if (_ei <= 6) {
                        fprintf(stderr, "[EVFLAG] after init: +0C=%02X +0D=%02X +0E=%02X\n",
                                vm_base[ef+0xC], vm_base[ef+0xD], vm_base[ef+0xE]);
                        fflush(stderr); }
                } else if ((_ei < 2 && _ei++ < 2)) {
                    fprintf(stderr, "[EVFLAG] 0x5EF96465 not resolvable via the PRX registry\n");
                }
            }
            if (ed && dir != 1 && dir != 3) {
                vm_base[ef + 0xE] = (uint8_t)(ed == 1 ? 1 : 3);
                static int _es = 0;
                if ((_es < 4 && _es++ < 4)) {
                    fprintf(stderr, "[EVFLAG] stamped +0E=%u on 0x%08X\n",
                            vm_base[ef+0xE], ef);
                    fflush(stderr); }
            }
        }
    }
}

HLE_NOINLINE static void hle_prx_post_call_diag(uint32_t nid, ppu_context* ctx, uint32_t cap_ts)
{
    fprintf(stderr, "[SPURSTRACE] nid=0x%08X RETURNED r3=0x%08X\n",
        nid, (uint32_t)ctx->gpr[3]);
    /* After a create-task (0x87630976), scan the taskset TaskInfo array to see
     * WHICH taskId the real libsre create actually populated (elf!=0). Our
     * CRI_INTERP dispatch hardcodes task 0; if create used a different slot we'd
     * read task 0's empty elf=0. cap_ts was the r4 taskset before the call. */
    /* YDKJ_CRI_CREATE_OK: the cri caller func_00331DA4 checks create's return
     * and BAILS on the STAT (0x8041090F) -> it never calls the ELF-carrying init
     * (0x22AAB31D, r6=0x004F5F80 = movie image 22) that actually sets up the task.
     * Force ONLY create's return value to success -- leave the descriptor pristine
     * (unlike FORCEATTR/GUESTINIT, which mutate +0xC and make the real ELF-init
     * STAT as already-init) -- so the game proceeds to the ELF-init on a clean
     * descriptor. Scoped to the cri taskset (0x40131000). */
    if (nid==0x87630976u && cap_ts==0x40131000u && (uint32_t)ctx->gpr[3]==0x8041090Fu
        && s_cri_create_ok) {
        ctx->gpr[3]=0; static int _co=0;
        if((_co < 2 && _co++ < 2)) fprintf(stderr,"[CRI_CREATE_OK] forced cri create return 0 (descriptor pristine) so ELF-init can run\n");
    }
    if (nid==0x87630976u && cap_ts) {
        fprintf(stderr,"[TSDUMP] taskset 0x%08X after create (r3=0x%08X): ready=%08X.%08X run=%08X.%08X\n",
            cap_ts,(uint32_t)ctx->gpr[3],
            vm_read32(cap_ts+0x10),vm_read32(cap_ts+0x14),
            vm_read32(cap_ts+0x00),vm_read32(cap_ts+0x04));
        for (uint32_t t=0;t<16;t++){ uint32_t ti=cap_ts+0x80+t*48;
            uint64_t elf=vm_read64(ti+0x10);
            if (elf) fprintf(stderr,"[TSDUMP]   task %u: elf=0x%llX args=%08X %08X %08X %08X ctx=0x%llX\n",
                t,(unsigned long long)elf,vm_read32(ti+0),vm_read32(ti+4),vm_read32(ti+8),vm_read32(ti+12),
                (unsigned long long)vm_read64(ti+0x18)); }
    }
}

HLE_NOINLINE static int hle_force_hle_bypass(uint32_t nid, ppu_context* ctx)
{
    char want[16]; snprintf(want, sizeof want, "%08X", nid);
    /* case-insensitive substring match on the 8-hex-digit NID */
    for (const char* p2 = s_force_hle_env; *p2; p2++) {
        int k = 0;
        while (k < 8 && p2[k] &&
               (p2[k] == want[k] ||
                (p2[k] >= 'a' && p2[k] - 32 == want[k]))) k++;
        if (k == 8) {
            /* CRI exception: cellSpursEventFlagInitialize (0x5EF96465) is
             * force-HLE'd because libsre's version STAT'd and tripped CRI's
             * CellSpursTaskset.cc:423 assertion -- but that was before the
             * taskset/attr fixes. The HLE stub does NOT stamp the eventFlag's
             * +0xC=0xFF magic that the create-task pre-check (0x300158C4) then
             * requires, so the CRI create STATs. Route ONLY the cri event flag
             * (r4 == YDKJ_CRI_EVFLAG, default 0x006B4600) to real libsre so it
             * stamps +0xC=0xFF and the create passes; keep the audio flags on
             * the HLE stub (their create STAT is tolerated -- routing them makes
             * the game wait for the audio SPU task we don't dispatch -> hang). */
            if (nid == 0x5EF96465u) {
                const uint32_t crif = s_cri_evflag_ea;
                static int _cd=0; if(s_spurs_trace && (_cd < 4 && _cd++ < 4)) fprintf(stderr,
                    "[EVFLAG] 0x5EF96465 r3=0x%08X r4=0x%08X r5=0x%08X r6=0x%08X\n",
                    (uint32_t)ctx->gpr[3],(uint32_t)ctx->gpr[4],(uint32_t)ctx->gpr[5],(uint32_t)ctx->gpr[6]);
                /* the eventFlag EA can be r3/r4/r5 depending on the (public vs _internal)
                 * variant behind this NID; the cri flag is a unique address so match any. */
                if ((uint32_t)ctx->gpr[3] == crif || (uint32_t)ctx->gpr[4] == crif ||
                    (uint32_t)ctx->gpr[5] == crif) {
                    static int _c=0; if((_c < 2 && _c++ < 2)) fprintf(stderr,
                        "[FORCE-HLE] cri eventflag 0x%08X -> REAL libsre (stamps +0xC=0xFF)\n", crif);
                    return 0;   /* keep opd (libsre); do NOT force HLE */
                }
            }
            static int _n = 0;
            if ((_n < 8 && _n++ < 8))
                fprintf(stderr, "[FORCE-HLE] nid=0x%08X: bypassing libsre, using HLE\n", nid);
            return 1;   /* fall through to the HLE handler */
        }
    }
    return 0;
}

HLE_NOINLINE static int hle_savedata_autoload_once(ppu_context* ctx)
{
    if (!s_savedata) return 0;
    static int _once=0;
    if (!(_once < 2 && _once++ < 2)) return 0;
    uint32_t statCb=(uint32_t)ctx->gpr[8];               /* statCallback OPD */
    uint32_t SC=0x02000000u, SG=0x02000100u, SS=0x02000900u; /* scratch structs */
    for(uint32_t a=0x02000000u;a<0x02001000u;a+=4) vm_write32(a,0);
    /* CellSaveDataStatGet: hddFreeSizeKB@0, isNewData@4, dir@8(dirStat), getParam@0x40 */
    vm_write32(SG+0x00, 0x100000);   /* hddFreeSizeKB */
    vm_write32(SG+0x04, 1);          /* isNewData = 1 (no existing save) */
    /* copy dirName ("BLUS30569-AUTO-") into dir.dirName @ 0x08+0x18=0x20 */
    { uint32_t src=(uint32_t)ctx->gpr[5]; for(int i=0;i<31;i++){ uint32_t w=vm_read32((src+i)&~3u); uint8_t b=(w>>((3-((src+i)&3))*8))&0xFF; vm_write32((SG+0x20+i)&~3u, (vm_read32((SG+0x20+i)&~3u) & ~(0xFFu<<((3-((SG+0x20+i)&3))*8))) | ((uint32_t)b<<((3-((SG+0x20+i)&3))*8))); if(!b)break; } }
    fprintf(stderr,"[SAVEDATA-HLE] cellSaveDataAutoLoad2: calling game statCallback OPD=0x%08X (isNewData=1)\n",statCb);
    uint64_t r=ppu_guest_call(statCb, SC, SG, SS, 0, 0, 0, 0, 0);
    int32_t cbres=(int32_t)vm_read32(SC+0x00);
    fprintf(stderr,"[SAVEDATA-HLE] statCallback returned r3=0x%llX cbResult->result=%d -> returning OK\n",(unsigned long long)r,cbres);
    ctx->gpr[3]=0; /* CELL_SAVEDATA_RET_OK */
    return 1;
}

HLE_NOINLINE static void hle_savedata_dump(ppu_context* ctx, uint32_t nid)
{
    static int _sd=0; if((_sd < 3 && _sd++ < 3)){
        uint32_t r7=(uint32_t)ctx->gpr[7], r8=(uint32_t)ctx->gpr[8];
        uint32_t r7c=r7?vm_read32(r7):0, r8c=r8?vm_read32(r8):0;
        fprintf(stderr,"[SAVEDATA] nid=0x%08X r3=0x%08X r4=0x%08X r5=0x%08X r6=0x%08X r7(statCb OPD)=0x%08X->code=func_%08X r8(fileCb OPD)=0x%08X->code=func_%08X r9=0x%08X r10=0x%08X\n",
            nid,(uint32_t)ctx->gpr[3],(uint32_t)ctx->gpr[4],(uint32_t)ctx->gpr[5],(uint32_t)ctx->gpr[6],r7,r7c,r8,r8c,(uint32_t)ctx->gpr[9],(uint32_t)ctx->gpr[10]);
        /* if r4 is a dirName string, dump it */
        uint32_t r4=(uint32_t)ctx->gpr[4]; if(r4>0x10000&&r4<0x10000000){ char nm[32]; for(int i=0;i<31;i++){uint32_t b=vm_read32((r4+i)&~3u); nm[i]=(char)((b>>((3-((r4+i)&3))*8))&0xFF); if(!nm[i])break;} nm[31]=0; fprintf(stderr,"[SAVEDATA]   r4 dirName='%s'\n",nm); } }
}

HLE_NOINLINE static int hle_netoffline_fail(uint32_t nid)
{
    if (!s_netoffline) return 0;
    switch(nid){
    case 0x139A9E9Bu: case 0x9FB6228Eu: case 0x05893E7Cu:
    case 0x52AAC4FAu: case 0x9638F766u: case 0x522180BCu:
        return 1;
    }
    return 0;
}

HLE_NOINLINE static void hle_log_unresolved_once(uint32_t nid)
{
    static int logged = 0;
    if (logged < 40) { fprintf(stderr, "[hle] unresolved NID 0x%08X\n", nid); logged++; }
}

/* Outlined HLE_TRACE / PS3_HLE_ARGS diagnostics: keeps the slow dispatch's
 * cold branch bodies out of line and avoids stack-local buffers there. */
HLE_NOINLINE static void hle_call_trace_diag(uint32_t nid, ppu_context* ctx)
{
    if (s_trace > 0 && (!s_trace_at || time(NULL) - s_trace_t0 >= s_trace_at) &&
        (s_trace_tid < 0 || (long long)ctx->thread_id == s_trace_tid)) {
        s_trace--;
        fprintf(stderr, "[HLETRACE] tid=%llu nid=0x%08X r3=0x%08X r4=0x%08X r5=0x%08X lr=0x%08X\n",
                (unsigned long long)ctx->thread_id, nid,
                (uint32_t)ctx->gpr[3], (uint32_t)ctx->gpr[4],
                (uint32_t)ctx->gpr[5], (uint32_t)ctx->lr);
    }
    if (s_ha && nid == (uint32_t)s_ha) {
        static int _n = 0;
        if ((_n < 6 && _n++ < 6))
            fprintf(stderr, "[hle-args] nid=0x%08X r3=0x%08X r4=0x%08X r5=0x%08X r6=0x%08X "
                            "r7=0x%08X r8=0x%08X r9=0x%08X r10=0x%08X lr=0x%08X\n",
                    nid, (uint32_t)ctx->gpr[3], (uint32_t)ctx->gpr[4], (uint32_t)ctx->gpr[5],
                    (uint32_t)ctx->gpr[6], (uint32_t)ctx->gpr[7], (uint32_t)ctx->gpr[8],
                    (uint32_t)ctx->gpr[9], (uint32_t)ctx->gpr[10], (uint32_t)ctx->lr);
    }
}

/* Outlined HLE_BT_EVERY backtrace: owns the tag buffer so the slow dispatch
 * carries no stack array / stack-protector canary on its common path. */
HLE_NOINLINE static void hle_call_bt_trace(uint32_t nid, ppu_context* ctx)
{
    static unsigned n[8] = {0};
    unsigned t = (unsigned)ctx->thread_id & 7;
    if ((n[t]++ % (unsigned)s_bt_every) == 0) {
        char tag[64];
        snprintf(tag, sizeof tag, "hle#%u tid=%llu nid=0x%08X", n[t] - 1u,
                 (unsigned long long)ctx->thread_id, nid);
        ppu_dump_guest_stack(ctx, tag);
        ppu_dump_bctrl_ring((uint32_t)ctx->thread_id, tag);
    }
}

HLE_NOINLINE static void ps3_hle_call_impl_ra(uint32_t nid, ppu_context* ctx, void* caller_ra)
{
    if (__builtin_expect(!__atomic_load_n(&s_hle_cfg_inited, __ATOMIC_ACQUIRE), 0))
        hle_cfg_init();
    if (__builtin_expect(s_hle_diag_any && s_bt_every > 0 && ctx, 0))
        hle_call_bt_trace(nid, ctx);

    const int nospill = s_nospill;
    const int rec_inflight = s_inflight_on && ctx;
    struct _TocGuard { ppu_context* c; uint64_t toc, sp; int nospill, rec_inflight;
        ~_TocGuard(){ c->gpr[2] = toc;
                      if (!nospill) hle_vm_write64_fast(sp + 0x28, toc);
                      if (rec_inflight) {
                          unsigned t = (unsigned)c->thread_id;
                          if (t < PS3_HLE_INFLIGHT_MAX) g_hle_inflight[t] = nullptr;
                      } }
    } _tg{ ctx, ctx->gpr[2], ctx->gpr[1], nospill, rec_inflight };
    /* v98b FREEZE watchdog: which import this thread is inside, since when, with which args. */
    struct _FzGuard { ppu_context* c; uint64_t sv[6]; int on; ~_FzGuard() { if (on) ps3_fz_exit(c, sv); } } _fzg{ ctx, {0}, hle_fz_needed() };   /* v221B: on */
    if (__builtin_expect(_fzg.on, 0)) ps3_fz_enter(ctx, 2, nid, _fzg.sv);
    hle_gcm_pump_if_pending();

    if (__builtin_expect(nid == 0xE0998DBFu && s_tunerfix, 0)) {
        ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)0x8001112E;
        static int _tn = 0; if ((_tn < 3 && _tn++ < 3))
            fprintf(stderr, "[TUNERFIX] sysPrxForUser 0xE0998DBF -> 0x8001112E (profiler not loaded)\n");
        return;
    }
    /* Guest-PC breadcrumb for the sampling profiler (see lv2_syscall). */
    ppu_prof_stamp(ctx, hle_resolve_host_cached(caller_ra));
    if (__builtin_expect(g_hlestat_on > 0, 0)) {
        g_last_hle_nid = nid;
        g_last_hle_name = "(unimplemented)";
    }

    if (__builtin_expect(s_hle_diag_any, 0))
        hle_call_trace_diag(nid, ctx);

    /* sys_process_exit (abort path): dump the guest back-chain so we see WHO aborted. */
    if (__builtin_expect(nid == 0xE6F2C1E7u, 0) && ((uint32_t)ctx->gpr[3] != 0 || s_exit_chain)) {
        hle_dump_exit_chain(ctx);
    }
    /* PPC64 ELFv1 cross-module ABI TOC save (skipped when FLOW_NOSPILL is set). */
    if (!nospill) hle_vm_write64_fast(ctx->gpr[1] + 0x28, ctx->gpr[2]);

    /* Real libsre (loaded PRX) takes priority over the HLE stub -- EXCEPT for NIDs
     * listed in YDKJ_FORCE_HLE (comma-separated hex). Some LLE entry points fail
     * against our partially-modelled SPURS state and the CALLER ASSERTS on it:
     * YDKJ's CRI calls _cellSpursEventFlagInitialize (0x5EF96465), libsre returns
     * 0x80410910 (CELL_SPURS_TASK_ERROR_STAT), and CRI's own
     * "CellSpursTaskset.cc:423: ret == CELL_OK -- assertion failed" kills its
     * taskset init => the movie decode task is never created. Forcing the HLE
     * (which succeeds) lets the caller proceed. */
    {
        uint32_t opd = prx_resolve_export(nid);
        if (opd) {
            if (__builtin_expect(s_force_hle_env != nullptr, 0) &&
                hle_force_hle_bypass(nid, ctx))
                opd = 0;   /* fall through to the HLE handler below */
        }
        if (opd) {
            uint32_t code = vm_read32(opd);
            uint32_t toc  = vm_read32(opd + 4);
            if (__builtin_expect(s_spurs_trace || nid == 0x22AAB31Du ||
                                 (nid == 0x87630976u && (s_forceattr || s_guestinit)), 0))
                hle_prx_pre_call_diag(nid, ctx, code);
            const uint32_t cap_ts = (nid==0x87630976u) ? (uint32_t)ctx->gpr[4] : 0; /* taskset EA before the call clobbers r4 */
            ctx->gpr[2] = toc;            /* libsre's own TOC */
            ctx->ctr    = code;
            /* FLOW_REENTRY_ISO: the libsre fn re-enters lifted guest code at the PPU
             * caller's r1; if it (or a frameless mid-entry inside it) runs at an
             * overlapping frame, its stores clobber the caller's live frame (the
             * deserializer this-ptr corruption). Drop r1 to a fresh guard slice so the
             * re-entered frame can never overlap the caller. Args are in regs (ABI);
             * results go via r3 / guest pointers, so isolating the frame is safe. */
            /* Default ON: without isolation the libsre fn runs at the caller's r1 and
             * its prologue `std r2,40(r1)` clobbers the caller's reserved TOC slot at
             * 0x28(r1) -> caller reloads r2=0 -> null TOC -> func_002B03AC spin -> no
             * draws. Isolating r1 to a fresh slice keeps the caller frame intact.
             * Opt out with YDKJ_NO_REENTRY_ISO=1. */
            if (__builtin_expect(s_reentry_iso, 1)) {
                uint64_t _sr1=ctx->gpr[1]; ctx->gpr[1]=(ctx->gpr[1]-0x1000)&~0xFull;
                ps3_indirect_call(ctx); ctx->gpr[1]=_sr1;
            } else {
                ps3_indirect_call(ctx);
            }       /* -> registered lifted libsre fn; r3=ret */
            /* A real PRX serving this import is a different implementation of it,
             * so it gets its own prefix rather than reading as the HLE stub. */
            HLE_MSF("prx:0x%08X", nid);   /* v221B */
            if (__builtin_expect(s_spurs_trace, 0))
                hle_prx_post_call_diag(nid, ctx, cap_ts);
            /* cellSpursInitialize (0xACFC8DBC) just returned -> the CellSpurs
             * instance is now populated; spawn the lifted SPURS SPU kernel against
             * it (flОw libsre never calls group_start; spawning during init reads
             * an empty context and recurses to a stack overflow). Defined weak
             * at the top of this file, so a build without flow_spurs_kernel.c
             * links and this call is a no-op. */
            if (__builtin_expect(nid == 0xACFC8DBCu && s_flow_spurskernel, 0))
                flow_spurs_kernel_spawn_postinit();
            return;
        }
    }

    for (uint32_t i = hle_ctx_first(nid); i < g_ctx_count; i++)
        if (g_ctx[i].nid == nid) {
            HLE_MSF("hle:%s", g_ctx[i].name);   /* v221B */
            /* Record the name here too. This loop dispatches every
             * ps3_hle_register_ctx handler -- which is the whole sysPrxForUser
             * and CRT surface: spinlocks, lwmutex, thread and fs ops -- and it
             * returned without touching g_last_hle_name or the in-flight slot.
             * So for a title wedged anywhere in that surface the watchdog named
             * whichever TABLE handler ran last instead, with total confidence.
             *
             * Guitar Hero III wedges in sys_spinlock_unlock and was reported as
             * "cellPadInit", which for a game that needs a guitar controller is
             * a very convincing wrong answer to chase. */
            if (__builtin_expect(g_hlestat_on > 0, 0)) g_last_hle_name = g_ctx[i].name;
            if (rec_inflight) {
                unsigned t = (unsigned)ctx->thread_id;
                if (t < PS3_HLE_INFLIGHT_MAX) g_hle_inflight[t] = g_ctx[i].name;
            }
            g_ctx[i].fn(ctx);
            return;
        }

    ps3_nid_entry* e = hle_nid_cached(nid);   /* v221B (was: g_hle_inited ? ps3_nid_table_find(&g_hle_nids, nid) : nullptr) */
    if (!e || !e->handler) {
        /* Recorded before the diagnostic paths below, several of which return
         * early. An import moving between resolved and unresolved is exactly the
         * kind of change the gate exists to catch. */
        HLE_MSF("hle:unresolved:0x%08X", nid);   /* v221B */
        /* YDKJ_TUNERFIX: sysPrxForUser 0xE0998DBF is the profiler-presence query called
         * by libsre _cellSpursIsLaunchedFromTuner (0x3000D318). On a normal (non-tuner)
         * run it must return 0x8001112E ("profiler not loaded"); an unresolved-NID error
         * instead trips the usertrace.c:123 assert AND makes the fn return "launched=1",
         * so the caller does tuner/trace setup that fails with CELL_SPURS_CORE_ERROR_STAT
         * -> the SPURS task workload never attaches -> no movie decode. Return not-loaded. */
        if (nid == 0xE0998DBFu && s_tunerfix) {
            ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)0x8001112E;
            static int _tn = 0; if ((_tn < 3 && _tn++ < 3))
                fprintf(stderr, "[TUNERFIX] sysPrxForUser 0xE0998DBF -> 0x8001112E (profiler not loaded)\n");
            return;
        }
        hle_log_unresolved_once(nid);
        /* cellSaveData call-shape capture: dump r3-r10 + resolve r7/r8 as OPD
         * callbacks (statCallback/fileCallback) to learn the cellSaveDataAutoLoad2
         * protocol so it can be implemented. */
        /* YDKJ_SAVEDATA: minimal cellSaveDataAutoLoad2 (NID 0xCDC6AEFD). The game
         * auto-loads its "BLUS30569-AUTO-" save; unimplemented = null completion =
         * state never transitions. Implement the no-save/new-user path: invoke the
         * game's statCallback (r8 OPD) with a CellSaveDataStatGet{isNewData=1}, honor
         * its result, return CELL_SAVEDATA_RET_OK(0). Legit HLE (real first-run behavior). */
        if (__builtin_expect(nid == 0xCDC6AEFDu, 0) && hle_savedata_autoload_once(ctx))
            return;
        if (__builtin_expect(nid == 0xCDC6AEFDu || nid == 0x27CB8BC2u, 0))
            hle_savedata_dump(ctx, nid);
        /* YDKJ_NETOFFLINE: unresolved network NIDs (sys_net/cellHttp/cellSysutil)
         * default r3=0 (fake success) -> the game stores a NULL handle as an object
         * and later virtual-calls it -> the 0xC708C708 null-vtable crash. Return a
         * negative error instead so the game's online-content check takes its
         * graceful OFFLINE-FAILURE path and proceeds with the local Persistent.zip. */
        if (__builtin_expect(hle_netoffline_fail(nid), 0)) {
            ctx->gpr[3] = 0x80010002u; /* generic failure (net unavailable) */
            return;
        }
        ctx->gpr[3] = 0;   /* CELL_OK-ish so the game keeps going */
        return;
    }
    if (__builtin_expect(g_hlestat_on > 0, 0)) g_last_hle_name = e->name;
    HLE_MSF("hle:%s", e->name);   /* v221B */
    if (rec_inflight) {
        unsigned t = (unsigned)ctx->thread_id;
        if (t < PS3_HLE_INFLIGHT_MAX) g_hle_inflight[t] = e->name;
    }
    if (__builtin_expect(!s_gcm_trace_done &&
                         (nid == 0xD0B1D189u /*cellGcmSetTile*/ || nid == 0xDC09357Eu /*SetDisplayBuffer*/), 0)) {
        const int g = __atomic_fetch_add(&s_gcm_trace_g, 1, __ATOMIC_RELAXED);
        if (g < 8) {
            fprintf(stderr, "[hle-trace] %s lr=0x%08X cia=0x%08X r3..r8=%08X %08X %08X %08X %08X %08X\n",
                    e->name, (uint32_t)ctx->lr, (uint32_t)ctx->cia,
                    (uint32_t)ctx->gpr[3],(uint32_t)ctx->gpr[4],(uint32_t)ctx->gpr[5],
                    (uint32_t)ctx->gpr[6],(uint32_t)ctx->gpr[7],(uint32_t)ctx->gpr[8]);
            if (g == 7) {
                __atomic_store_n(&s_gcm_trace_done, 1, __ATOMIC_RELEASE);
                __atomic_store_n(&s_hle_ht_dirty, 1, __ATOMIC_RELEASE);
                hle_ht_clear_fast();
            }
        }
    }
    hle_generic fn = (hle_generic)e->handler;
    uint64_t r = fn(ctx->gpr[3], ctx->gpr[4], ctx->gpr[5], ctx->gpr[6],
                    ctx->gpr[7], ctx->gpr[8], ctx->gpr[9], ctx->gpr[10]);
    ctx->gpr[3] = r;   /* PPC return value */
    /* PS3_HLE_PTRCHECK: catch truncated host pointers leaked by HLE handlers. */
    if (__builtin_expect(s_ptrcheck, 0)) {
        uint32_t rv = (uint32_t)r;
        if (rv >= 0x10000000u && (rv & 0xFFFF0000u) != 0x80010000u && (rv & 0xFFFF0000u) != 0x80020000u) {
            static int _n = 0;
            if (_n < 40 && _n++ < 40)
                fprintf(stderr, "[PTRLEAK] NID 0x%08X %s returned 0x%08X (out-of-guest-RAM host ptr?)\n",
                        nid, e->name ? e->name : "?", rv);
        }
    }
}

extern "C" void ps3_hle_call_impl(uint32_t nid, ppu_context* ctx)
{
    ps3_hle_call_impl_ra(nid, ctx, __builtin_return_address(0));
}

/* Populated by the generated registration unit (gen_hle_nids.py). Weak so a
 * build without it still links (no HLE registered -> imports log + return 0). */
extern "C" void ppu_hle_register_all(void) __attribute__((weak));
extern "C" void ppu_hle_register_all(void) {}

extern "C" void ppu_hle_init(void)
{
    ppu_hle_register_all();
    hle_cfg_init();
    hle_fast_rebuild();

    /* The generated registration unit is per-game and easy to leave out: the
     * weak stub above means a build without it links and starts, then fails
     * later and somewhere else. Say so here, once, at the point where it is
     * still obvious what to do about it. */
    if (ps3_hle_count() == 0) {
        fprintf(stderr,
            "\n[ps3] WARNING: no HLE handlers are registered.\n"
            "  ppu_hle_register_all() is the weak do-nothing stub, so every firmware\n"
            "  import will return 0 and the first indirect call through one lands on\n"
            "  the import stub's own instruction word (a bare address like 0x39800000\n"
            "  is `li r12,0`, not a function).\n"
            "  Generate the table and add it to the build:\n"
            "      python tools/gen_hle_nids.py --all --out src/gen/ppu_hle_nids.cpp\n"
            "  See docs/GETTING_STARTED.md.\n\n");
        fflush(stderr);
    }
}

/* v213 HLESTAT=1 (research): main-thread (tid 1) HLE calls per NID -- count and inclusive time -- every 10 s as
 * [HLESTAT], plus the main thread's indirect-call count (ppu_loader.cpp g_icall_main). Off = single fast-gate load. */
static struct { uint32_t nid; const char* name; unsigned long long n, cyc; } s_hs[512];
HLE_NOINLINE static void hle_stat_record(uint32_t nid, unsigned long long dt)
{
    unsigned h = (nid * 2654435761u) >> 23;
    for (unsigned k = 0; k < 512; k++, h = (h + 1) & 511) {
        if (s_hs[h].nid == nid || s_hs[h].nid == 0) {
            if (!s_hs[h].nid) { s_hs[h].nid = nid; }
            if (!s_hs[h].name && g_last_hle_name) s_hs[h].name = g_last_hle_name;
            s_hs[h].n++; s_hs[h].cyc += dt; break; }
    }
    static unsigned long long s_last = 0, s_hz = 0;
    const unsigned long long now = __rdtsc();
    if (!s_hz) { LARGE_INTEGER f, q0, q1; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&q0);
        const unsigned long long c0 = __rdtsc(); do QueryPerformanceCounter(&q1); while (q1.QuadPart - q0.QuadPart < f.QuadPart / 50);
        s_hz = (__rdtsc() - c0) * (unsigned long long)f.QuadPart / (unsigned long long)(q1.QuadPart - q0.QuadPart); s_last = now; }
    if (now - s_last > 10 * s_hz) {
        const double win = (double)(now - s_last) / (double)s_hz; s_last = now;
        unsigned long long tn = 0, tc = 0; int idx[512]; int m = 0;
        for (int i = 0; i < 512; i++) if (s_hs[i].n) { tn += s_hs[i].n; tc += s_hs[i].cyc; idx[m++] = i; }
        for (int a = 0; a < m; a++) for (int b = a + 1; b < m; b++) if (s_hs[idx[b]].cyc > s_hs[idx[a]].cyc) { int t = idx[a]; idx[a] = idx[b]; idx[b] = t; }
        fprintf(stderr, "[HLESTAT] main thread, %.1f s: %llu HLE calls (%.0f/s), %.1f%% of wall inside them; %llu indirect calls (%.0f/s)\n",
                win, tn, tn / win, 100.0 * (double)tc / (double)s_hz / win, g_icall_main, g_icall_main / win);
        for (int a = 0; a < m && a < 18; a++) { const int i = idx[a];
            fprintf(stderr, "[HLESTAT]   0x%08X %-28s %8.0f/s  avg %6.2f us  %5.2f%% of wall\n", s_hs[i].nid, s_hs[i].name ? s_hs[i].name : "?",
                    s_hs[i].n / win, 1e6 * (double)s_hs[i].cyc / (double)s_hz / (double)s_hs[i].n, 100.0 * (double)s_hs[i].cyc / (double)s_hz / win); }
        for (int i = 0; i < 512; i++) { s_hs[i].n = 0; s_hs[i].cyc = 0; }
        g_icall_main = 0;
    }
}

HLE_NOINLINE static void ps3_hle_call_slow(uint32_t nid, ppu_context* ctx, void* caller_ra)
{
    if (__builtin_expect(!__atomic_load_n(&s_hle_cfg_inited, __ATOMIC_ACQUIRE), 0))
        hle_cfg_init();
    if (__builtin_expect(__atomic_load_n(&s_hle_ht_dirty, __ATOMIC_ACQUIRE) && hle_fast_cfg_allowed(), 0))
        hle_fast_rebuild();
    if (__builtin_expect(g_hlestat_on > 0 && ctx && ctx->thread_id == 1, 0)) {
        const unsigned long long t0 = __rdtsc();
        ps3_hle_call_impl_ra(nid, ctx, caller_ra);
        hle_stat_record(nid, __rdtsc() - t0);
        return;
    }
    ps3_hle_call_impl_ra(nid, ctx, caller_ra);
}

/* Out-of-line freeze-watchdog wrappers keep uint64_t fz_sv[6] (and stack canary /
 * 48-byte frame overhead) out of ps3_hle_call when FREEZE_DUMP=0. */
HLE_NOINLINE static void ps3_hle_call_lwm_fz(uint32_t nid, ppu_context* ctx, void* ra)
{
    uint64_t fz_sv[6];
    ps3_fz_enter(ctx, 2, nid, fz_sv);
    hle_gcm_pump_if_pending();
    ppu_prof_stamp(ctx, hle_resolve_host_cached_fast(ra));
    if (!s_nospill) hle_vm_write64_fast(ctx->gpr[1] + 0x28, ctx->gpr[2]);
    const unsigned t = (unsigned)ctx->thread_id;
    const int rec_inflight = s_inflight_on && (t < PS3_HLE_INFLIGHT_MAX);
    if (nid == 0x1573DC3Fu) {
        if (rec_inflight) g_hle_inflight[t] = "sys_lwmutex_lock";
        hle_sys_lwmutex_lock_fast(ctx);
    } else {
        if (rec_inflight) g_hle_inflight[t] = "sys_lwmutex_unlock";
        hle_sys_lwmutex_unlock_fast(ctx);
    }
    if (rec_inflight) g_hle_inflight[t] = nullptr;
    ps3_fz_exit(ctx, fz_sv);
}

/* Cold kind-3 (full ctx) post-call TOC restore, split out so the generic and
 * leaf dispatch tails keep toc/sp out of callee-saved registers across calls. */
HLE_NOINLINE static void hle_call_ctx_full(ppu_context* ctx, void* fn_ptr,
                                           uint64_t toc, uint64_t sp, int spill)
{
    ((hle_ctx_fn)fn_ptr)(ctx);
    ctx->gpr[2] = toc;
    if (spill) hle_vm_write64_fast(sp + 0x28, toc);
}

HLE_NOINLINE static void ps3_hle_call_ent_fz(uint32_t nid, ppu_context* ctx, void* ra,
                                             uint32_t kind, void* fn_ptr, const char* name)
{
    uint64_t fz_sv[6];
    ps3_fz_enter(ctx, 2, nid, fz_sv);
    hle_gcm_pump_if_pending();
    ppu_prof_stamp(ctx, hle_resolve_host_cached_fast(ra));
    const uint64_t toc = ctx->gpr[2];
    const uint64_t sp  = ctx->gpr[1];
    const int spill = !s_nospill;
    if (spill) hle_vm_write64_fast(sp + 0x28, toc);
    const unsigned t = (unsigned)ctx->thread_id;
    const int rec_inflight = s_inflight_on && (t < PS3_HLE_INFLIGHT_MAX);
    if (rec_inflight) g_hle_inflight[t] = name;
    if (__builtin_expect(kind == 3u, 0)) {
        hle_call_ctx_full(ctx, fn_ptr, toc, sp, spill);
    } else if (__builtin_expect(kind == 1u, 1)) {
        hle_generic fn = (hle_generic)fn_ptr;
        ctx->gpr[3] = fn(ctx->gpr[3], ctx->gpr[4], ctx->gpr[5], ctx->gpr[6],
                         ctx->gpr[7], ctx->gpr[8], ctx->gpr[9], ctx->gpr[10]);
    } else {
        ((hle_ctx_fn)fn_ptr)(ctx);
    }
    if (rec_inflight) g_hle_inflight[t] = nullptr;
    ps3_fz_exit(ctx, fz_sv);
}

/* Common FLOW_NOSPILL lwmutex fast path (NID checked by the caller).
 * Out of line so ps3_hle_call's dispatcher stays frameless and tail-calls it. */
HLE_NOINLINE static void ps3_hle_call_lwm_fast_path(uint32_t nid, ppu_context* ctx, void* ra)
{
    hle_gcm_pump_if_pending();
    ppu_prof_stamp(ctx, hle_resolve_host_cached_fast(ra));
    if (!s_nospill) hle_vm_write64_fast(ctx->gpr[1] + 0x28, ctx->gpr[2]);
    const unsigned t = (unsigned)ctx->thread_id;
    const int rec_inflight = s_inflight_on && (t < PS3_HLE_INFLIGHT_MAX);
    if (nid == 0x1573DC3Fu) {
        if (rec_inflight) g_hle_inflight[t] = "sys_lwmutex_lock";
        hle_sys_lwmutex_lock_fast(ctx);
    } else {
        if (rec_inflight) g_hle_inflight[t] = "sys_lwmutex_unlock";
        hle_sys_lwmutex_unlock_fast(ctx);
    }
    if (rec_inflight) g_hle_inflight[t] = nullptr;
}

/* Hot FREEZE_DUMP=0 handler tail, out of line so ps3_hle_call stays frameless
 * on every fast path and only pays the dispatcher's registers for a call. */
HLE_NOINLINE static void ps3_hle_call_fast(ppu_context* ctx, void* ra, uint32_t kind,
                                           void* fn_ptr, const char* name)
{
    hle_gcm_pump_if_pending();
    ppu_prof_stamp(ctx, hle_resolve_host_cached_fast(ra));
    const uint64_t toc = ctx->gpr[2];
    const uint64_t sp  = ctx->gpr[1];
    const int spill = !s_nospill;
    if (spill) hle_vm_write64_fast(sp + 0x28, toc);
    const unsigned t = (unsigned)ctx->thread_id;
    const int rec_inflight = s_inflight_on && (t < PS3_HLE_INFLIGHT_MAX);
    if (rec_inflight) g_hle_inflight[t] = name;
    if (__builtin_expect(kind == 3u, 0)) {
        hle_call_ctx_full(ctx, fn_ptr, toc, sp, spill);
    } else if (__builtin_expect(kind == 1u, 1)) {
        hle_generic fn = (hle_generic)fn_ptr;
        ctx->gpr[3] = fn(ctx->gpr[3], ctx->gpr[4], ctx->gpr[5], ctx->gpr[6],
                         ctx->gpr[7], ctx->gpr[8], ctx->gpr[9], ctx->gpr[10]);
    } else {
        ((hle_ctx_fn)fn_ptr)(ctx);
    }
    if (rec_inflight) g_hle_inflight[t] = nullptr;
}

/* L1-cache miss / non-way-0 tail of ps3_hle_call. Out of line so the common
 * way-0 hit in ps3_hle_call is a frameless tail-jump with no spills. */
HLE_NOINLINE static void ps3_hle_call_cached(uint32_t nid, ppu_context* ctx, void* ra, uint64_t pub)
{
    const HleFastTable* tab = &s_hle_ht_buf[(pub >> 2) & 1u];
    const HleFastCacheEntry* e = hle_ht_lookup_cached(tab, (uint32_t)(pub >> 32), nid);
    if (__builtin_expect(e == nullptr, 0)) {
        ps3_hle_call_slow(nid, ctx, ra);
        return;
    }
    const uint32_t kind = e->kind;
    if (__builtin_expect((kind - 1u) > 2u, 0)) {   /* empty (0) or force-slow (4) */
        ps3_hle_call_slow(nid, ctx, ra);
        return;
    }
    void* const fn_ptr = e->fn;
    const char* const name = e->name;
    if (__builtin_expect(!s_fz_off, 0)) {
        ps3_hle_call_ent_fz(nid, ctx, ra, kind, fn_ptr, name);
        return;
    }
    ps3_hle_call_fast(ctx, ra, kind, fn_ptr, name);
}

extern "C" void ps3_hle_call(uint32_t nid, ppu_context* ctx)
{
    void* const ra = __builtin_return_address(0);
    const uint64_t pub = __atomic_load_n(&s_hle_ht_pub, __ATOMIC_ACQUIRE);
    const uint32_t fm = (uint32_t)pub & 3u;
    if (__builtin_expect(fm == 0 || !ctx, 0)) {
        ps3_hle_call_slow(nid, ctx, ra);
        return;
    }
    if (__builtin_expect(s_ab_active && (g_abx & 0x100) != 0, 0)) {
        ps3_hle_call_slow(nid, ctx, ra);
        return;
    }
    if (fm == 2 && (nid == 0x1573DC3Fu || nid == 0x1BC200F4u)) {
        if (__builtin_expect(!s_fz_off, 0)) {
            ps3_hle_call_lwm_fz(nid, ctx, ra);
            return;
        }
        ps3_hle_call_lwm_fast_path(nid, ctx, ra);
        return;
    }
    const uint64_t key = ((uint64_t)(uint32_t)(pub >> 32) << 32) | nid;
    if (__builtin_expect(s_hle_nid_cache[0].key != key, 0)) {
        ps3_hle_call_cached(nid, ctx, ra, pub);
        return;
    }
    const uint32_t kind = s_hle_nid_cache[0].kind;
    if (__builtin_expect((kind - 1u) > 2u, 0)) {   /* empty (0) or force-slow (4) */
        ps3_hle_call_slow(nid, ctx, ra);
        return;
    }
    void* const fn_ptr = s_hle_nid_cache[0].fn;
    const char* const name = s_hle_nid_cache[0].name;
    if (__builtin_expect(!s_fz_off, 0)) {
        ps3_hle_call_ent_fz(nid, ctx, ra, kind, fn_ptr, name);
        return;
    }
    ps3_hle_call_fast(ctx, ra, kind, fn_ptr, name);
}
