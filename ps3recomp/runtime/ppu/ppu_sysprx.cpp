/*
 * ps3recomp - sysPrxForUser CRT (boot-critical HLE)
 *
 * The first firmware functions a PS3 program calls at startup come from
 * sysPrxForUser (the libc/CRT bridge). Some need the full ppu_context (e.g.
 * sys_initialize_tls sets the thread pointer r13), so they register as
 * context-aware handlers (ps3_hle_register_ctx) rather than through the generic
 * integer-ABI table.
 *
 * NIDs are computed from the names (ps3_compute_nid), so this stays correct
 * without hand-written NID literals.
 */
#include "ppu_recomp.h"     /* ppu_context */
#include "ppu_store_observer.h"
#include "ps3emu/nid.h"     /* ps3_compute_nid */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* win32_compat.h is <windows.h> on Windows (CRITICAL_SECTION for the real
 * lwmutex exclusion) and the POSIX shims elsewhere -- Sleep, DWORD, QPC. */
#include "../platform/win32_compat.h"
#include "../memory/vm.h"   /* VM_HLE_INJECT_BASE -- not platform-specific */

#ifdef _MSC_VER
#define LWM_NOINLINE __declspec(noinline)
#define LWM_FORCEINLINE __forceinline
#else
#define LWM_NOINLINE __attribute__((noinline))
#define LWM_FORCEINLINE inline __attribute__((always_inline))
#endif

extern "C" uint8_t*      vm_base;
extern "C" uint64_t      g_ppu_ld32_lim;
extern "C" uint64_t      g_ppu_st_lim2;
extern "C" uint64_t      g_ppu_st32_lim2;
extern "C" unsigned char s_coh_bitmap[];
extern "C" uint32_t      ppu_hle_inject_base;
extern "C" void ps3_hle_register_ctx(uint32_t nid, const char* name, void (*fn)(ppu_context*));
extern "C" void ps3_hle_register_ctx_leaf(uint32_t nid, const char* name, void (*fn)(ppu_context*));
extern "C" uint32_t vm_read32(uint64_t a);
extern "C" uint64_t vm_read64(uint64_t a);
extern "C" void     vm_write32(uint64_t a, uint32_t v);
extern "C" void     vm_write64(uint64_t a, uint64_t v);

/* Guest sys_lwmutex_t field offsets (shared by the helpers below and the CRT
 * handlers): +0x00 owner, +0x04 waiter, +0x08 attribute, +0x0C recur, ... */
#define LWM_OWNER  0x00
#define LWM_ATTR   0x08
#define LWM_RECUR  0x0C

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

#ifdef _WIN32
static const int s_lwm_rsx_watch_on = 1;
static const int s_lwm_v243_present = 1;
#else
static const int s_lwm_rsx_watch_on =
    (g_rsx_watch_pg != nullptr && rsx_watch_on_write != nullptr) ? 1 : 0;
static const int s_lwm_v243_present =
    (g_v243a_stflag != nullptr && &g_v243a_sel != nullptr) ? 1 : 0;
#endif
/* g_v243a_sel is a one-way selector (-1 -> fixed mode set); once 3 is observed
 * it stays 3 for the process lifetime. Cache that observation so the lwmutex
 * store gates pay one load/branch instead of two loads and two branches. */
static int s_lwm_v243_ready = 0;
static LWM_FORCEINLINE int lwm_lean_store_ready(void)
{
    if (__builtin_expect(__atomic_load_n(&s_lwm_v243_ready, __ATOMIC_RELAXED), 1))
        return 1;
    if (s_lwm_v243_present &&
        __atomic_load_n(&g_v243a_sel, __ATOMIC_RELAXED) == 3) {
        __atomic_store_n(&s_lwm_v243_ready, 1, __ATOMIC_RELAXED);
        return 1;
    }
    return 0;
}
static inline void lwm_rsx_watch_check(uint32_t ea, uint32_t size)
{
    if (__builtin_expect(!s_lwm_rsx_watch_on, 0)) return;
    if (!size) return;
    const uint32_t p0 = ea >> 12;
    const uint32_t p1 = (uint32_t)(((uint64_t)ea + size - 1u) >> 12);
    if (__builtin_expect(g_rsx_watch_pg[p0] == 1u || (p1 != p0 && g_rsx_watch_pg[p1] == 1u), 0))
        rsx_watch_on_write(ea, size);
}

static LWM_FORCEINLINE int lwm_vm_read32_try(uint32_t x, uint32_t* out)
{
    if (__builtin_expect((uint64_t)x + 4u <= g_ppu_ld32_lim &&
                         x != ppu_hle_inject_base + 0x2008u, 1)) {
        uint32_t v;
        memcpy(&v, vm_base + x, 4);
        *out = __builtin_bswap32(v);
        return 1;
    }
    return 0;
}
static inline uint32_t lwm_vm_read32(uint32_t x)
{
    uint32_t v;
    if (__builtin_expect(lwm_vm_read32_try(x, &v), 1)) return v;
    return vm_read32(x);
}

/* Cold half of the shared guest 8-byte store (sys_ppu_thread_get_id): flagged
 * lines or non-standard mode. Out of line so the fast handler is a leaf. */
LWM_NOINLINE static void lwm_vm_write64_slow(uint32_t x, uint64_t v)
{
    if (lwm_lean_store_ready()) { vm_write64(x, v); return; }
    if (__builtin_expect((uint64_t)(uint32_t)(x - 0x1000u) + 8u <= g_ppu_st_lim2 &&
                         (x & 127u) <= 120u, 1)) {
        const uint32_t line = x >> 7;
        if (__builtin_expect(((s_coh_bitmap[line >> 3] >> (line & 7u)) & 1u) == 0u, 1)) {
            const uint64_t be = __builtin_bswap64(v);
            memcpy(vm_base + x, &be, 8);
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            lwm_rsx_watch_check(x, 8u);
            return;
        }
    }
    vm_write64(x, v);
}

/* Same fast store gate for an 8-byte guest value (sys_ppu_thread_get_id):
 * stflag bit0 = SPU reservation, bit1 = null/wrap/RSX-watch-armed line. Falls
 * back to the exact vm_write64 for any flagged line or non-standard mode. */
static LWM_FORCEINLINE void lwm_vm_write64(uint32_t x, uint64_t v)
{
    if (__builtin_expect(lwm_lean_store_ready(), 1)) {
        if (__builtin_expect((x & 127u) <= 120u && !(g_v243a_stflag[x >> 7] & 3u), 1)) {
            const uint64_t be = __builtin_bswap64(v);
            memcpy(vm_base + x, &be, 8);
            return;
        }
    }
    lwm_vm_write64_slow(x, v);
}

/* Read owner (+0x00) and recursive_count (+0x0C) with one shared bounds test
 * when both words pass the fast-load gate; fall back per-word otherwise. */
static inline void lwm_vm_read_pair(uint32_t x, uint32_t* owner, uint32_t* recur)
{
    /* Both injected special words lie inside [base+0x1FFC, base+0x2008];
     * conservatively sending that 13-byte span to the exact per-word path
     * folds two address compares into one range test. */
    const uint32_t inject_off = x - (ppu_hle_inject_base + 0x1FFCu);
    if (__builtin_expect((uint64_t)x + (LWM_RECUR + 4u) <= g_ppu_ld32_lim &&
                         inject_off > 12u, 1)) {
        uint32_t o, r;
        memcpy(&o, vm_base + x, 4);
        memcpy(&r, vm_base + x + LWM_RECUR, 4);
        *owner = __builtin_bswap32(o);
        *recur = __builtin_bswap32(r);
        return;
    }
    *owner = lwm_vm_read32(x);
    *recur = lwm_vm_read32(x + LWM_RECUR);
}

/* Cold half of the shared guest 32-bit store: exact vm_write32 fallback. */
LWM_NOINLINE static void lwm_vm_write32_slow(uint32_t x, uint32_t v)
{
    vm_write32(x, v);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    lwm_rsx_watch_check(x, 4u);
}

static LWM_FORCEINLINE void lwm_vm_write32(uint32_t x, uint32_t v)
{
    if (__builtin_expect(lwm_lean_store_ready(), 1)) {
        if (__builtin_expect((x & 127u) <= 124u &&
                             !(g_v243a_stflag[x >> 7] & 7u) &&
                             (uint32_t)(x - g_ppu_store_observer.begin) >= g_ppu_store_observer.size, 1)) {
            const uint32_t be = __builtin_bswap32(v);
            memcpy(vm_base + x, &be, 4);
            return;
        }
        lwm_vm_write32_slow(x, v);
        return;
    }
    if (__builtin_expect((uint64_t)(uint32_t)(x - 0x1000u) + 4u <= g_ppu_st32_lim2 &&
                         x != ppu_hle_inject_base + 0x2000u &&
                         (x & 127u) <= 124u &&
                         (uint32_t)(x - g_ppu_store_observer.begin) >= g_ppu_store_observer.size, 1)) {
        const uint32_t line = x >> 7;
        if (__builtin_expect(((s_coh_bitmap[line >> 3] >> (line & 7u)) & 1u) == 0u, 1)) {
            const uint32_t be = __builtin_bswap32(v);
            memcpy(vm_base + x, &be, 4);
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            lwm_rsx_watch_check(x, 4u);
            return;
        }
    }
    lwm_vm_write32_slow(x, v);
}

/* Cold half of the pair store: non-lean/flagged lines, unaligned pairs, or an
 * active store observer. Kept out of line so lock/unlock/wait inline the hot
 * v243 two-word store with no call and no extra frame. */
LWM_NOINLINE static void lwm_vm_write_pair_slow(uint32_t lwm, uint32_t owner, uint32_t recur)
{
    if (__builtin_expect((lwm & 127u) <= 112u && g_ppu_store_observer.size == 0u, 1)) {
        if (__builtin_expect(lwm_lean_store_ready(), 1)) {
            if (__builtin_expect(!(g_v243a_stflag[lwm >> 7] & 7u), 1)) {
                const uint32_t be_own = __builtin_bswap32(owner);
                const uint32_t be_rec = __builtin_bswap32(recur);
                memcpy(vm_base + lwm + 0x00, &be_own, 4);
                memcpy(vm_base + lwm + 0x0C, &be_rec, 4);
                return;
            }
            vm_write32(lwm + 0x00, owner);
            vm_write32(lwm + 0x0C, recur);
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            lwm_rsx_watch_check(lwm, 16u);
            return;
        }
        if (__builtin_expect((uint64_t)(uint32_t)(lwm - 0x1000u) + 16u <= g_ppu_st32_lim2 &&
                             (uint32_t)(lwm - (ppu_hle_inject_base + 0x2000u)) >= 16u, 1)) {
            const uint32_t line = lwm >> 7;
            if (__builtin_expect(((s_coh_bitmap[line >> 3] >> (line & 7u)) & 1u) == 0u, 1)) {
                const uint32_t be_own = __builtin_bswap32(owner);
                const uint32_t be_rec = __builtin_bswap32(recur);
                memcpy(vm_base + lwm + 0x00, &be_own, 4);
                memcpy(vm_base + lwm + 0x0C, &be_rec, 4);
                __atomic_thread_fence(__ATOMIC_SEQ_CST);
                lwm_rsx_watch_check(lwm, 16u);
                return;
            }
        }
    }
    lwm_vm_write32(lwm + 0x00, owner);
    lwm_vm_write32(lwm + 0x0C, recur);
}

/* Write guest sys_lwmutex_t {+0x00 owner, +0x0C recur} with a single line/page/watch gate
 * when both words lie in the same 128-byte line (always true for aligned lwmutexes). */
static LWM_FORCEINLINE int lwm_vm_write_pair_try(uint32_t lwm, uint32_t owner, uint32_t recur)
{
    if (__builtin_expect((lwm & 127u) <= 112u && g_ppu_store_observer.size == 0u, 1)) {
        if (__builtin_expect(lwm_lean_store_ready(), 1)) {
            if (__builtin_expect(!(g_v243a_stflag[lwm >> 7] & 7u), 1)) {
                uint8_t* const b = vm_base;
                const uint32_t be_own = __builtin_bswap32(owner);
                const uint32_t be_rec = __builtin_bswap32(recur);
                memcpy(b + lwm + 0x00, &be_own, 4);
                memcpy(b + lwm + 0x0C, &be_rec, 4);
                return 1;
            }
        }
    }
    return 0;
}
static LWM_FORCEINLINE void lwm_vm_write_pair(uint32_t lwm, uint32_t owner, uint32_t recur)
{
    if (__builtin_expect(lwm_vm_write_pair_try(lwm, owner, recur), 1)) return;
    lwm_vm_write_pair_slow(lwm, owner, recur);
}

/* Bulk zero of an aligned guest word range (network fd_sets): on the lean
 * standard store path, zero each 128-byte line with one host store block
 * (compiler/libc vectorizes across SSE2/AVX2/NEON) after the same stflag and
 * observer gates as lwm_vm_write32; any flagged/odd chunk falls back to the
 * exact baseline vm_write32 loop. */
LWM_NOINLINE static void lwm_zero_guest_words(uint32_t ea, uint32_t bytes)
{
    uint32_t cur = ea;
    const uint32_t end = ea + bytes;
    if (__builtin_expect(((ea | bytes) & 3u) == 0u && lwm_lean_store_ready() &&
                         g_ppu_store_observer.size == 0u, 1)) {
        while (cur != end) {
            const uint32_t off = cur & 127u;
            if (off > 124u) break;
            uint32_t chunk = 128u - off;
            if (chunk > end - cur) chunk = end - cur;
            if (__builtin_expect(g_v243a_stflag[cur >> 7] & 7u, 0)) break;
            memset(vm_base + cur, 0, chunk);
            cur += chunk;
        }
        if (cur == end) return;
    }
    for (; cur != end; cur += 4u) vm_write32(cur, 0);
}

/* Simple bump allocator for TLS areas, in a free vm region below the stack. */
static uint32_t s_tls_next = 0x0E000000u;

/* sys_initialize_tls(u64 main_thread_id, u32 tls_seg_addr, u32 tls_seg_size,
 *                     u32 tls_mem_size) -- set up the main thread's TLS block
 * and point r13 (the PPC64 thread pointer) at it. TLS variables are accessed
 * at r13 - 0x7000 (the static TLS block bias). */
static void sys_initialize_tls(ppu_context* ctx)
{
    uint32_t seg_addr = (uint32_t)ctx->gpr[4];
    uint32_t seg_size = (uint32_t)ctx->gpr[5];
    uint32_t mem_size = (uint32_t)ctx->gpr[6];

    uint32_t block = s_tls_next;
    uint32_t total = ((mem_size + 0x7000u + 0x1000u) + 0xFFFu) & ~0xFFFu;
    s_tls_next += total;

    if (seg_addr && seg_size) memcpy(vm_base + block, vm_base + seg_addr, seg_size);
    if (mem_size > seg_size)  memset(vm_base + block + seg_size, 0, mem_size - seg_size);

    ctx->gpr[13] = block + 0x7000u;   /* thread pointer; TLS data at r13-0x7000 */
    ctx->gpr[3]  = 0;                  /* CELL_OK */
    fprintf(stderr, "[crt] sys_initialize_tls: block 0x%08X, r13=0x%08X (seg 0x%X+%u, mem %u)\n",
            block, (uint32_t)ctx->gpr[13], seg_addr, seg_size, mem_size);
}

/* sys_time_get_system_time() -> microseconds since boot, REAL time.
 * This was a fake counter advancing 1 ms PER CALL ("so callers see time
 * progress") -- so any guest clock built on it ran at call-rate, not
 * wall-time. LBP's Bink movie clock (sysGetSystemTime import 0x8461E528
 * lands here) paced the intro at ~1/10th speed: video decoded at <1 fps,
 * the audio preload threshold took forever to fill (movie stayed silent),
 * and every frontend animation timed off it crawled. */
static void sys_time_get_system_time(ppu_context* ctx)
{
#ifdef _WIN32
    static LARGE_INTEGER s_freq, s_base;
    if (__builtin_expect(!s_freq.QuadPart, 0)) { QueryPerformanceFrequency(&s_freq); QueryPerformanceCounter(&s_base); }
    LARGE_INTEGER now; QueryPerformanceCounter(&now);
    const uint64_t dt = (uint64_t)(now.QuadPart - s_base.QuadPart);
    const uint64_t fq = (uint64_t)s_freq.QuadPart;
    ctx->gpr[3] = __builtin_expect(fq == 10000000ull, 1) ? (dt / 10ull) : (dt * 1000000ull / fq);
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    ctx->gpr[3] = (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)ts.tv_nsec / 1000ull;
#endif
}

/* sys_process_is_stack(u32 addr) -> 1 if addr is in the stack region. We model
 * a single stack just below the TLS region; good enough for boot checks. */
static void sys_process_is_stack(ppu_context* ctx)
{
    uint32_t a = (uint32_t)ctx->gpr[3];
    ctx->gpr[3] = (a >= 0x0E000000u && a < 0x10000000u) ? 1 : 0;
}

/* ---------------------------------------------------------------------------
 * Lightweight mutex (sys_lwmutex) — sysPrxForUser.
 *
 * The CRT guards global/singleton initialization with lwmutexes. If create is
 * a no-op that never initializes the structure, the guarded init is skipped
 * and the protected registry is left with null function pointers (the early
 * boot then spins calling a null vtable entry). We model the structure for
 * real; locking is a no-op owner stamp (the boot is single-threaded).
 *
 * sys_lwmutex_t (big-endian, 24 bytes):
 *   +0x00 owner (u32)   +0x04 waiter (u32)   +0x08 attribute (u32)
 *   +0x0C recursive_count (u32)   +0x10 sleep_queue (u32)   +0x14 pad
 * sys_lwmutex_attribute_t: +0x00 protocol  +0x04 recursive  +0x08 name[8]
 * -----------------------------------------------------------------------*/
/* Owner id = ctx->thread_id, which is nonzero for every thread since main
 * registers as id 1 (ppu_thread_register_main). The old 0->1 fallback made
 * main alias the FIRST CREATED thread: each passed the other's recursive
 * re-lock check, both "owned" the lock, and (LBP) main + bringup emitted GCM
 * concurrently -- fences vanished mid-ring. A zero id now means an
 * unregistered context (bug); stamp a sentinel that matches no real thread. */
#define LWM_SELF(ctx) ((uint32_t)(ctx)->thread_id ? (uint32_t)(ctx)->thread_id : 0x7FFFFFFEu)

#if 1
static HANDLE lwm_sem(uint32_t addr);   /* fwd (defined below) */
struct LwmSlot; static struct LwmSlot* lwm_slot(uint32_t addr); static int lwm_fast(void);
static void lwm_word_reset(struct LwmSlot* sl);   /* v96b fwd */
#endif
static int lwm_count_on(void)
{
    static int s_on = -1;
    if (__builtin_expect(s_on < 0, 0)) s_on = getenv("LWM_COUNT") ? 1 : 0;
    return s_on;
}
static void sys_lwmutex_create(ppu_context* ctx)
{
    uint32_t lwm  = (uint32_t)ctx->gpr[3];
    uint32_t attr = (uint32_t)ctx->gpr[4];
    if (__builtin_expect(lwm_count_on(), 0)) {
        static long long _n=0; _n++;
        if (_n<=24 || (_n%50000)==0)
            fprintf(stderr, "[LWM] create #%lld lwm=0x%08X attr=0x%08X\n", _n, lwm, attr);
    }
    uint32_t protocol = attr ? lwm_vm_read32(attr + 0) : 0;
    lwm_vm_write32(lwm + 0x00, 0);          /* owner */
    lwm_vm_write32(lwm + 0x04, 0);          /* waiter */
    lwm_vm_write32(lwm + LWM_ATTR, protocol);
    lwm_vm_write32(lwm + LWM_RECUR, 0);     /* recursive_count */
    lwm_vm_write32(lwm + 0x10, 0);          /* sleep_queue */
    lwm_vm_write32(lwm + 0x14, 0);
#if 1 /* lwmutex/lwcond: real on every host (win32_compat.h shims the Win32 sync API off Windows) */
    /* A recreate at a reused address must not inherit a locked slot (e.g. the
     * previous holder exited while holding). Force the semaphore signaled;
     * over-release of an already-free sem fails harmlessly at max count 1. */
    if (lwm_fast()) { struct LwmSlot* sl = lwm_slot(lwm); if (sl) lwm_word_reset(sl); }
    else { HANDLE s = lwm_sem(lwm); if (s) ReleaseSemaphore(s, 1, NULL); }
#endif
    ctx->gpr[3] = 0;
}
/* REAL mutual exclusion. The old no-op ("boot is single-threaded") corrupted
 * every lwmutex-protected structure once LBP spun up its worker/loader threads --
 * notably the dlmalloc mspace behind the game's big-allocator, whose tree then
 * fell apart and reported OOM on a tiny request with 100+ MB free.
 *
 * Backed by a binary SEMAPHORE, not a CRITICAL_SECTION: a CS may only be
 * released by its owning thread, but guest code passes lwmutex ownership
 * between threads (LBP's job system) and threads exit while holding -- one
 * cross-thread unlock silently failed and the still-owned CS parked the next
 * locker forever (the Network-node hang). A semaphore releases from any
 * thread. Recursion is handled explicitly via the guest owner/recur fields
 * we stamp (only the holder ever writes owner=self, so the re-lock check is
 * race-free). Keyed by guest address in an open-addressed table. */
#if 1 /* lwmutex/lwcond: real on every host (win32_compat.h shims the Win32 sync API off Windows) */
#define LWM_HASH 65536u
/* Cache-line-isolated slots so distinct lwmutexes never false-share state/waiters.
 * Hot fields (addr, state, waiters, sem) live in the first 24 bytes of the line. */
static struct alignas(64) LwmSlot {
    volatile LONG addr;
    volatile LONG state;   /* v96b fast lock word: 0 free, 1 held, 2 held + maybe waiters */
    volatile LONG waiters; /* v98b: threads blocked in lock / lwcond re-lock (fair handoff) */
    HANDLE        sem;
    volatile LONG holder;
    volatile long long acq_us;
    volatile long long acq_fences;
    volatile unsigned long long acq_cpu_us;
} g_lwm[LWM_HASH];
static_assert(sizeof(LwmSlot) == 64, "LwmSlot must fit cleanly in one 64-byte cache line");

extern "C" { extern volatile long long g_gcm_ref_pub_count;    /* cellGcmSys.c */
             unsigned long long ppu_thread_cpu_us(unsigned tid);   /* sys_ppu_thread.c */
             unsigned ppu_thread_prof_pc(unsigned tid); }
alignas(64) static volatile LONG g_lwm_tab_lock = 0;

/* Unified lwmutex config, initialized once (in ppu_sysprx_register or on first slow call)
 * and isolated on its own cache line so hot lock/unlock paths do one acquire load. */
struct alignas(64) LwmConfig {
    int      fast_plain; /* 1 iff inited && fast && !trace && !trace_ea */
    int      inited;
    int      fast;       /* PS3_LWM_FAST != "0" (default 1) */
    int      fair;       /* PS3_LWM_FAIR != "0" (default 1) */
    int      trace;      /* PS3_LWMUTEX_TRACE != NULL (default 0) */
    uint32_t trace_ea;   /* hex from LWM_TRACE_EA (default 0) */
    int      lock;
};
static LwmConfig g_lwm_cfg;

LWM_NOINLINE static void lwm_cfg_init_slow(void)
{
    while (__atomic_exchange_n(&g_lwm_cfg.lock, 1, __ATOMIC_ACQUIRE) != 0) YieldProcessor();
    if (!__atomic_load_n(&g_lwm_cfg.inited, __ATOMIC_RELAXED)) {
        const char* ef = getenv("PS3_LWM_FAST");
        const int fast = (ef && *ef == '0') ? 0 : 1;
        const char* er = getenv("PS3_LWM_FAIR");
        const int fair = (er && *er == '0') ? 0 : 1;
        const int trace = getenv("PS3_LWMUTEX_TRACE") ? 1 : 0;
        const char* ee = getenv("LWM_TRACE_EA");
        const uint32_t trace_ea = ee ? (uint32_t)strtoul(ee, 0, 16) : 0u;
        g_lwm_cfg.fast     = fast;
        g_lwm_cfg.fair     = fair;
        g_lwm_cfg.trace    = trace;
        g_lwm_cfg.trace_ea = trace_ea;
        fprintf(stderr, "[LWM] user-space lwmutex fast path: %s (v96b; PS3_LWM_FAST=0 = semaphores)\n",
                fast ? "ON" : "off");
        if (fast) {
            fprintf(stderr, "[LWM] v98b fair lwmutex handoff: %s (PS3_LWM_FAIR=0 = v96b barging)\n",
                    fair ? "ON" : "off");
        }
        __atomic_store_n(&g_lwm_cfg.inited, 1, __ATOMIC_RELEASE);
        __atomic_store_n(&g_lwm_cfg.fast_plain, (fast && !trace && !trace_ea) ? 1 : 0, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&g_lwm_cfg.lock, 0, __ATOMIC_RELEASE);
}

static inline void lwm_cfg_ensure(void)
{
    if (__builtin_expect(!__atomic_load_n(&g_lwm_cfg.inited, __ATOMIC_ACQUIRE), 0))
        lwm_cfg_init_slow();
}

/* PS3_LWMUTEX_TRACE=1: reconstruct the lwmutex lock-convoy that stalls LBP's loader.
 * Records, per mutex, the acquiring tid + a QPC microsecond timestamp; on a
 * contended block it logs who holds it and for how long; on unlock it flags a
 * long hold. The leaf holder (the one blocked on a non-lwmutex wait) is the
 * convoy root. Default OFF. */
static long long lwm_now_us(void){
#ifdef _WIN32
    static LARGE_INTEGER freq={0}; if(!freq.QuadPart) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER c; QueryPerformanceCounter(&c);
    return (long long)(c.QuadPart*1000000ll/freq.QuadPart);
#else
    return 0;
#endif
}
static struct LwmSlot* lwm_slot(uint32_t addr);
static HANDLE lwm_sem(uint32_t addr)
{
    struct LwmSlot* sl = lwm_slot(addr);
    return sl ? sl->sem : nullptr;
}
static struct LwmSlot* lwm_slot(uint32_t addr)
{
    if (!addr) return nullptr;
    lwm_cfg_ensure();
    uint32_t h = (addr * 2654435761u) & (LWM_HASH - 1);
    for (uint32_t i = 0; i < LWM_HASH; i++) {
        uint32_t idx = (h + i) & (LWM_HASH - 1);
        LONG cur = __atomic_load_n(&g_lwm[idx].addr, __ATOMIC_ACQUIRE);
        if ((uint32_t)cur == addr) return &g_lwm[idx];
        if (cur == 0) {
            while (_InterlockedExchange(&g_lwm_tab_lock, 1)) YieldProcessor();
            struct LwmSlot* r = nullptr;
            if (g_lwm[idx].addr == 0) {
                /* Skip unused kernel semaphore allocation when the user-space lock word is active. */
                g_lwm[idx].sem = g_lwm_cfg.fast ? nullptr : CreateSemaphoreA(NULL, 1, 1, NULL);
                g_lwm[idx].state = 0;                                /* free (v96b fast lock) */
                __atomic_store_n(&g_lwm[idx].addr, (LONG)addr, __ATOMIC_RELEASE); /* publish AFTER init */
                r = &g_lwm[idx];
            } else if ((uint32_t)g_lwm[idx].addr == addr) {
                r = &g_lwm[idx];
            }
            _InterlockedExchange(&g_lwm_tab_lock, 0);
            if (r) return r;
            /* someone else claimed this slot for a different addr -> keep probing */
        }
    }
    return nullptr;   /* table full (raise LWM_HASH) */
}
/* Per-thread direct-mapped cache of immutable addr -> LwmSlot* mappings (slots in g_lwm are
 * never freed, moved, or reassigned). 64 entries (1 KB) stay L1D-resident with zero sharing. */
struct LwmCacheEnt { uint32_t addr; struct LwmSlot* sl; };
alignas(64) static thread_local LwmCacheEnt g_lwm_tls_cache[64];
/* Pure L1 hit test (caller guarantees addr != 0; a matching entry always has a
 * non-null slot because lwm_slot_fast only stores successful lookups). */
static LWM_FORCEINLINE int lwm_tls_hit(uint32_t addr, struct LwmSlot** out)
{
    const LwmCacheEnt& ce = g_lwm_tls_cache[(addr * 2654435761u) >> 26];
    if (__builtin_expect(ce.addr == addr, 1)) {
        *out = ce.sl;
        return 1;
    }
    return 0;
}
static inline struct LwmSlot* lwm_slot_fast(uint32_t addr)
{
    if (__builtin_expect(!addr, 0)) return nullptr;
    LwmCacheEnt& ce = g_lwm_tls_cache[(addr * 2654435761u) >> 26];
    if (__builtin_expect(ce.addr == addr, 1)) return ce.sl;
    struct LwmSlot* sl = lwm_slot(addr);
    if (sl) { ce.addr = addr; ce.sl = sl; }
    return sl;
}
/* v96b (FPS): user-space lwmutex fast path. The semaphore model cost two kernel calls
 * per uncontended lock/unlock pair (WaitForSingleObject(s, 0) + ReleaseSemaphore), ~3%
 * of the main thread in the city. Same semantics on a lock word (Drepper's futex mutex,
 * WaitOnAddress): no owner (any thread may release, like the semaphore), releasing a
 * free lock is a no-op (like the max-count-1 semaphore), timed waits honoured.
 * Chosen ONCE per run (both models must never mix on one mutex): PS3_LWM_FAST=0 keeps
 * the semaphores. Not switchable by PS3_AB for the same reason. */
#ifdef _WIN32
#  pragma comment(lib, "Synchronization.lib")
#endif
static inline int lwm_fast(void) { lwm_cfg_ensure(); return g_lwm_cfg.fast; }
static inline bool lwm_word_trylock(struct LwmSlot* sl)
{
    LONG expected = 0;
    return __atomic_compare_exchange_n(&sl->state, &expected, 1, 0,
                                       __ATOMIC_ACQUIRE, __ATOMIC_RELAXED);
}
static bool lwm_word_lock(struct LwmSlot* sl, DWORD ms)   /* false = timed out */
{
    /* Callers arrive here after a failed trylock; only retry the locked CAS
     * when the lock word is visibly free (avoids a redundant RMW while held). */
    if (__builtin_expect(__atomic_load_n(&sl->state, __ATOMIC_RELAXED) == 0, 0) &&
        lwm_word_trylock(sl)) return true;
    const ULONGLONG t0 = (ms == INFINITE) ? 0 : GetTickCount64();
    LONG c = _InterlockedExchange(&sl->state, 2);
    while (c != 0) {
        DWORD w = INFINITE;
        if (ms != INFINITE) {
            const ULONGLONG el = GetTickCount64() - t0;
            if (el >= ms) return false;
            w = (DWORD)(ms - el);
        }
        LONG cmp = 2;
        WaitOnAddress(&sl->state, &cmp, sizeof(LONG), w);
        c = _InterlockedExchange(&sl->state, 2);
    }
    return true;
}
static inline void lwm_word_unlock(struct LwmSlot* sl)
{
    if (__builtin_expect(__atomic_exchange_n(&sl->state, 0, __ATOMIC_RELEASE) == 2, 0))
        WakeByAddressSingle((PVOID)&sl->state);
}
/* v98b PS3_LWM_FAIR (default 1; 0 = v96b barging): lv2 hands a contended lwmutex to a sleeping waiter on
 * unlock. The v96b lock word let the unlocker take it straight back: the Linux smoke shows FIOS' HDD
 * mediathreads (tid 10-12, prio 99) blocked 2-4 s at a time (28 s of lwmutex waiting per 10 s) on
 * 0x405C59F8 while the fios scheduler (tid 13) unlocks and re-locks it in a loop -> streaming starves.
 * Now a locker that finds the word FREE while others sleep on it gives a woken waiter up to ~1-2 ms to take
 * it first (<= ~1-2 ms). Only the fast (word) model needs it: an NT semaphore release satisfies the waiter directly. */
static void lwm_yield_to_waiter(struct LwmSlot* sl)
{
    for (int i = 0; i < 256 + 192; i++) {   /* ~256 pauses, then up to 192 yields (~1-2 ms worst case) */
        if (__atomic_load_n(&sl->state, __ATOMIC_RELAXED) != 0 ||
            __atomic_load_n(&sl->waiters, __ATOMIC_RELAXED) <= 0) return;   /* a waiter took it / nobody waits */
        if (i < 256) YieldProcessor(); else SwitchToThread();
    }
}
static void lwm_word_reset(struct LwmSlot* sl)   /* create at a reused address: force free */
{
    _InterlockedExchange(&sl->state, 0);
#ifdef _WIN32
    WakeByAddressAll((PVOID)&sl->state);
#else
    WakeByAddressSingle((PVOID)&sl->state);   /* the POSIX shim's wake is a broadcast */
#endif
}
#else /* unreachable */
static void* lwm_sem(uint32_t) { return nullptr; }
#endif
/* Contention-probe window flag: 0 by default (prints stay bounded). A title's
 * diagnostic code may set it around a suspect wait to uncap the [LWM-BLOCK]
 * logging during that window only (park hunts: gate on state, not counts). */
/* LWM_TRACE_EA=<hexEA>: log every lock (incl. recursive) and unlock of that
 * one mutex with the resulting recursion count and the caller's guest code
 * pointers -- pairs pushes with pops to find the lock whose release never
 * comes. Diagnostic only. */
static inline uint32_t lwm_trace_ea(void){ lwm_cfg_ensure(); return g_lwm_cfg.trace_ea; }
LWM_NOINLINE static void lwm_trace_log(ppu_context* ctx, uint32_t lwm, const char* what, uint32_t recur)
{
    uint32_t sp = (uint32_t)ctx->gpr[1];
    char b[600]; int p = snprintf(b, sizeof b, "[LWM-TR] tid=%llu %s lwm=0x%08X recur=%u code:",
                                  (unsigned long long)ctx->thread_id, what, lwm, recur);
    uint32_t prev = 0; int found = 0;
    for (uint32_t a = sp; a < sp + 0x800 && found < 8; a += 4) {
        uint32_t v = vm_read32(a);
        if (v >= 0x00010000u && v < 0x00700000u && !(v & 3) && v != prev) {
            p += snprintf(b + p, sizeof(b) - p, " %08X", v); prev = v; found++; }
    }
    fprintf(stderr, "%s\n", b);
}
volatile int g_nd_inpump = 0;
static volatile LONG s_lwm_slow_bl = 0;
static volatile LONG s_lwm_cont_bl = 0;
LWM_NOINLINE static LONG lwm_block_log(ppu_context* ctx, volatile LONG* seq, uint32_t lwm,
                                       struct LwmSlot* sl, uint64_t timeout_us)
{
    const LONG b = InterlockedIncrement(seq);
    if (g_nd_inpump || b <= 40)
        fprintf(stderr, "[LWM-BLOCK] tid=%llu lwm=0x%08X owner=%u recur=%u tmo=%lluus\n",
            (unsigned long long)ctx->thread_id, lwm, vm_read32(lwm + LWM_OWNER),
            vm_read32(lwm + LWM_RECUR), (unsigned long long)timeout_us);
    if (g_lwm_cfg.trace) {
        const LONG h = sl->holder;
        const long long held = h ? (lwm_now_us() - sl->acq_us) : 0;
        fprintf(stderr, "[LWM-CONVOY] tid=%llu BLOCKs lwm=0x%08X -> held-by-tid=%ld for %lldus (guest-owner=%u)\n",
            (unsigned long long)ctx->thread_id, lwm, (long)h, held, vm_read32(lwm + LWM_OWNER));
        fflush(stderr);
    }
    return b;
}
LWM_NOINLINE static void lwm_got_log(ppu_context* ctx, uint32_t lwm)
{
    fprintf(stderr, "[LWM-GOT] tid=%llu lwm=0x%08X\n",
            (unsigned long long)ctx->thread_id, lwm);
}
LWM_NOINLINE static void sys_lwmutex_lock_slow(ppu_context* ctx)
{
    uint32_t lwm = (uint32_t)ctx->gpr[3];
    uint32_t self = LWM_SELF(ctx);
    /* lv2 ABI: r4 = timeout in microseconds, 0 = infinite. The real kernel
     * returns ETIMEDOUT (0x8001000B) when the wait expires; games rely on that
     * (e.g. LBP's resource loader locks with a 2s timeout in a retry loop so a
     * contended lock yields to other threads instead of hard-blocking). We had
     * been ignoring r4 and always waiting INFINITE, which defeats that pattern. */
    uint64_t timeout_us = ctx->gpr[4];
#if 1 /* lwmutex/lwcond: real on every host (win32_compat.h shims the Win32 sync API off Windows) */
    lwm_cfg_ensure();
    struct LwmSlot* sl = lwm_slot_fast(lwm); HANDLE s = sl ? sl->sem : nullptr;
    if (sl && (g_lwm_cfg.fast || s)) {
        /* Recursive re-lock by the current holder: bump the count, no wait.
         * Only the holder ever stamps owner=self, so this check is race-free. */
        if (vm_read32(lwm + LWM_OWNER) == self && vm_read32(lwm + LWM_RECUR) > 0) {
            lwm_vm_write32(lwm + LWM_RECUR, vm_read32(lwm + LWM_RECUR) + 1);
            if (lwm_trace_ea() == lwm) lwm_trace_log(ctx, lwm, "relock", vm_read32(lwm + LWM_RECUR));
            ctx->gpr[3] = 0;
            return;
        }
        if (g_lwm_cfg.fast && __atomic_load_n(&sl->waiters, __ATOMIC_RELAXED) > 0 && g_lwm_cfg.fair)
            lwm_yield_to_waiter(sl);   /* v98b */
        if (g_lwm_cfg.fast ? !lwm_word_trylock(sl) : WaitForSingleObject(s, 0) != WAIT_OBJECT_0) {
            /* Contended: log who we're stuck behind (owner stamped at acquire),
             * then block. Bounded diagnostics for park hunts; uncapped while the
             * probe window is open (g_nd_inpump). */
            LONG _b = 41;
            if (__builtin_expect(g_nd_inpump || __atomic_load_n(&s_lwm_slow_bl, __ATOMIC_RELAXED) < 40 ||
                                 g_lwm_cfg.trace, 0))
                _b = lwm_block_log(ctx, &s_lwm_slow_bl, lwm, sl, timeout_us);
            long long _blk_start = g_lwm_cfg.trace ? lwm_now_us() : 0;
            DWORD ms = INFINITE;
            if (timeout_us) { uint64_t m = (timeout_us + 999) / 1000; ms = m > 0xFFFFFFFEull ? 0xFFFFFFFEu : (DWORD)m; }
            InterlockedIncrement(&sl->waiters);   /* v98b */
            DWORD wr = g_lwm_cfg.fast ? (lwm_word_lock(sl, ms) ? WAIT_OBJECT_0 : WAIT_TIMEOUT)
                                      : WaitForSingleObject(s, ms);
            InterlockedDecrement(&sl->waiters);
            if (wr == WAIT_TIMEOUT) {           /* honor the timeout: ETIMEDOUT, no acquire */
                if (g_lwm_cfg.trace) fprintf(stderr, "[LWM-CONVOY] tid=%llu TIMED-OUT on lwm=0x%08X after %lldus (ETIMEDOUT, retry)\n",
                    (unsigned long long)ctx->thread_id, lwm, lwm_now_us() - _blk_start);
                ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)0x8001000Bu;
                return;
            }
            if (g_lwm_cfg.trace) fprintf(stderr, "[LWM-CONVOY] tid=%llu ACQUIRED lwm=0x%08X after waiting %lldus\n",
                (unsigned long long)ctx->thread_id, lwm, lwm_now_us() - _blk_start);
            if (g_nd_inpump || _b <= 40) lwm_got_log(ctx, lwm);
        }
    }
    if (g_lwm_cfg.trace && sl) { sl->holder = (LONG)self; sl->acq_us = lwm_now_us(); sl->acq_fences = g_gcm_ref_pub_count; sl->acq_cpu_us = ppu_thread_cpu_us(self); }
#endif
    lwm_vm_write_pair(lwm, self, 1u);
    if (g_lwm_cfg.trace_ea == lwm) lwm_trace_log(ctx, lwm, "lock", 1);
    ctx->gpr[3] = 0;   // CELL_OK
}
LWM_NOINLINE static void sys_lwmutex_lock_contended(ppu_context* ctx, struct LwmSlot* sl,
                                                    uint32_t lwm, uint32_t self)
{
    /* Recursive re-lock by the current holder: bump the count, no wait. */
    const uint32_t owner = lwm_vm_read32(lwm + LWM_OWNER);
    if (owner == self) {
        const uint32_t recur = lwm_vm_read32(lwm + LWM_RECUR);
        if (recur > 0u) {
            lwm_vm_write32(lwm + LWM_RECUR, recur + 1u);
            ctx->gpr[3] = 0;
            return;
        }
    }
    if (__atomic_load_n(&sl->waiters, __ATOMIC_RELAXED) > 0) {
        if (g_lwm_cfg.fair) lwm_yield_to_waiter(sl);   /* v98b */
    } else {
        /* Brief adaptive spin avoids a kernel sleep/wake on short micro-contention
         * when no other thread is queued. Skipped whenever waiters > 0 to keep handoff fair. */
        for (int spin = 0; spin < 16; spin++) {
            YieldProcessor();
            if (__atomic_load_n(&sl->waiters, __ATOMIC_RELAXED) > 0) {
                if (g_lwm_cfg.fair) lwm_yield_to_waiter(sl);
                break;
            }
            if (__atomic_load_n(&sl->state, __ATOMIC_RELAXED) == 0 && lwm_word_trylock(sl)) {
                lwm_vm_write_pair(lwm, self, 1u);
                ctx->gpr[3] = 0;
                return;
            }
        }
    }
    if (!lwm_word_trylock(sl)) {
        const uint64_t timeout_us = ctx->gpr[4];
        LONG _b = 41;
        if (__builtin_expect(g_nd_inpump || __atomic_load_n(&s_lwm_cont_bl, __ATOMIC_RELAXED) < 40, 0))
            _b = lwm_block_log(ctx, &s_lwm_cont_bl, lwm, sl, timeout_us);
        DWORD ms = INFINITE;
        if (timeout_us) { uint64_t m = (timeout_us + 999) / 1000; ms = m > 0xFFFFFFFEull ? 0xFFFFFFFEu : (DWORD)m; }
        InterlockedIncrement(&sl->waiters);   /* v98b */
        const bool got = lwm_word_lock(sl, ms);
        InterlockedDecrement(&sl->waiters);
        if (!got) {           /* honor the timeout: ETIMEDOUT, no acquire */
            ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)0x8001000Bu;
            return;
        }
        if (g_nd_inpump || _b <= 40) lwm_got_log(ctx, lwm);
    }
    lwm_vm_write_pair(lwm, self, 1u);
    ctx->gpr[3] = 0;   // CELL_OK
}
/* Cold tails for hle_sys_lwmutex_lock_fast: all calls on the uncontended fast
 * path are tail jumps, keeping that path a frame-free leaf. */
LWM_NOINLINE static void lwm_lock_no_slot_end(ppu_context* ctx, uint32_t lwm, uint32_t self)
{
    lwm_vm_write_pair(lwm, self, 1u);
    ctx->gpr[3] = 0;
}
LWM_NOINLINE static void lwm_lock_pair_slow_end(ppu_context* ctx, uint32_t lwm, uint32_t self)
{
    lwm_vm_write_pair_slow(lwm, self, 1u);
    ctx->gpr[3] = 0;
}
LWM_NOINLINE static void lwm_lock_cache_miss(ppu_context* ctx, uint32_t lwm, uint32_t self);
static LWM_FORCEINLINE void lwm_lock_with_slot(ppu_context* ctx, uint32_t lwm, uint32_t self,
                                               struct LwmSlot* sl)
{
    /* Invariant: whenever sl->state == 0, owner == 0 and recur == 0 (all unlock/reset paths
     * clear guest owner/recur before releasing sl->state). Skip guest owner/recur reads when free. */
    if (__builtin_expect(__atomic_load_n(&sl->waiters, __ATOMIC_RELAXED) == 0, 1)) {
        if (__builtin_expect(lwm_word_trylock(sl), 1)) {
            if (__builtin_expect(lwm_vm_write_pair_try(lwm, self, 1u), 1)) {
                ctx->gpr[3] = 0;
                return;
            }
            lwm_lock_pair_slow_end(ctx, lwm, self);
            return;
        }
    }
    sys_lwmutex_lock_contended(ctx, sl, lwm, self);
}
LWM_NOINLINE static void lwm_lock_cache_miss(ppu_context* ctx, uint32_t lwm, uint32_t self)
{
    struct LwmSlot* sl = lwm_slot_fast(lwm);
    if (!sl) { lwm_lock_no_slot_end(ctx, lwm, self); return; }
    lwm_lock_with_slot(ctx, lwm, self, sl);
}
/* Direct fast-path entry called by ps3_hle_call (NID 0x1573DC3F) and registered in g_ctx. */
extern "C" void hle_sys_lwmutex_lock_fast(ppu_context* ctx)
{
    if (__builtin_expect(__atomic_load_n(&g_lwm_cfg.fast_plain, __ATOMIC_ACQUIRE) != 1, 0)) {
        sys_lwmutex_lock_slow(ctx);
        return;
    }
    const uint32_t lwm  = (uint32_t)ctx->gpr[3];
    const uint32_t self = LWM_SELF(ctx);
    if (__builtin_expect(lwm == 0u, 0)) {
        lwm_lock_no_slot_end(ctx, lwm, self);
        return;
    }
    struct LwmSlot* sl;
    if (__builtin_expect(!lwm_tls_hit(lwm, &sl), 0)) {
        lwm_lock_cache_miss(ctx, lwm, self);
        return;
    }
    lwm_lock_with_slot(ctx, lwm, self, sl);
}
/* Cold tails for sys_lwmutex_trylock: the uncontended fast path stays a
 * frame-free leaf with only the CAS + guest pair store inlined. */
LWM_NOINLINE static void lwm_trylock_contended(ppu_context* ctx, uint32_t lwm, uint32_t self)
{
    if (lwm_vm_read32(lwm + LWM_OWNER) == self) {
        const uint32_t recur = lwm_vm_read32(lwm + LWM_RECUR);
        if (recur > 0u) {
            lwm_vm_write32(lwm + LWM_RECUR, recur + 1u);
            ctx->gpr[3] = 0;
            return;
        }
    }
    ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)0x8001000Bu;   /* EBUSY */
}
static LWM_FORCEINLINE void lwm_trylock_with_slot(ppu_context* ctx, uint32_t lwm,
                                                  uint32_t self, struct LwmSlot* sl)
{
    if (__builtin_expect(lwm_word_trylock(sl), 1)) {
        if (__builtin_expect(lwm_vm_write_pair_try(lwm, self, 1u), 1)) {
            ctx->gpr[3] = 0;
            return;
        }
        lwm_lock_pair_slow_end(ctx, lwm, self);
        return;
    }
    lwm_trylock_contended(ctx, lwm, self);
}
LWM_NOINLINE static void lwm_trylock_cache_miss(ppu_context* ctx, uint32_t lwm, uint32_t self)
{
    struct LwmSlot* sl = lwm_slot_fast(lwm);
    if (!sl) { lwm_lock_no_slot_end(ctx, lwm, self); return; }
    lwm_trylock_with_slot(ctx, lwm, self, sl);
}
LWM_NOINLINE static void sys_lwmutex_trylock_slow(ppu_context* ctx)
{
    const uint32_t lwm  = (uint32_t)ctx->gpr[3];
    const uint32_t self = LWM_SELF(ctx);
#if 1 /* lwmutex/lwcond: real on every host (win32_compat.h shims the Win32 sync API off Windows) */
    lwm_cfg_ensure();
    struct LwmSlot* sl = lwm_slot_fast(lwm); HANDLE s = sl ? sl->sem : nullptr;
    if (sl && (g_lwm_cfg.fast || s)) {
        if (vm_read32(lwm + LWM_OWNER) == self && vm_read32(lwm + LWM_RECUR) > 0) {
            lwm_vm_write32(lwm + LWM_RECUR, vm_read32(lwm + LWM_RECUR) + 1);
            ctx->gpr[3] = 0;
            return;
        }
        if (g_lwm_cfg.fast ? !lwm_word_trylock(sl) : WaitForSingleObject(s, 0) != WAIT_OBJECT_0) { ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)0x8001000Bu; return; } // EBUSY
    }
    if (g_lwm_cfg.trace && sl) { sl->holder = (LONG)self; sl->acq_us = lwm_now_us(); sl->acq_fences = g_gcm_ref_pub_count; sl->acq_cpu_us = ppu_thread_cpu_us(self); }
#endif
    lwm_vm_write_pair(lwm, self, 1u);
    ctx->gpr[3] = 0;
}
static void sys_lwmutex_trylock(ppu_context* ctx)
{
    if (__builtin_expect(__atomic_load_n(&g_lwm_cfg.fast_plain, __ATOMIC_ACQUIRE) != 1, 0)) {
        sys_lwmutex_trylock_slow(ctx);
        return;
    }
    const uint32_t lwm  = (uint32_t)ctx->gpr[3];
    const uint32_t self = LWM_SELF(ctx);
    struct LwmSlot* sl = nullptr;
    if (__builtin_expect(lwm == 0u || !lwm_tls_hit(lwm, &sl), 0)) {
        lwm_trylock_cache_miss(ctx, lwm, self);
        return;
    }
    lwm_trylock_with_slot(ctx, lwm, self, sl);
}
LWM_NOINLINE static void lwm_trace_release(ppu_context* ctx, struct LwmSlot* sl, uint32_t lwm)
{
    if (!sl->holder) return;
    long long held = lwm_now_us() - sl->acq_us;
    if (held > 100000) {
        long long fences = g_gcm_ref_pub_count - sl->acq_fences;
        unsigned long long cpu_now = ppu_thread_cpu_us((unsigned)sl->holder);
        long long cpu_delta = (cpu_now && sl->acq_cpu_us) ? (long long)(cpu_now - sl->acq_cpu_us) : -1;
        fprintf(stderr, "[LWM-CONVOY] tid=%ld RELEASES lwm=0x%08X after holding %lldus (LONG HOLD) fences=%lld cpu=%lldus (%.0f%% cpu-bound) last-hle-from=0x%08X\n",
            (long)sl->holder, lwm, held, fences, cpu_delta,
            cpu_delta >= 0 ? 100.0 * (double)cpu_delta / (double)held : -1.0,
            ppu_thread_prof_pc((unsigned)sl->holder));
        /* Name the critical section: the unlocker IS the holder, so its
         * guest stack right now is the exit of the long-held region.
         * Back-chain LR slots are 0 under the DRAIN/fragment model, so
         * scan the stack for words in the lifted code range instead
         * (saved return addresses; a lifted func name IS its guest
         * addr). Same idiom as [exit-chain] in ppu_hle.cpp. */
        uint32_t sp = (uint32_t)ctx->gpr[1];
        char b[1600]; int p = snprintf(b, sizeof b, "[LWM-CONVOY]   holder-bt sp=0x%08X codeptrs:", sp);
        uint32_t prev = 0; int found = 0;
        for (uint32_t a = sp; a < sp + 0x3000 && found < 48; a += 4) {
            uint32_t v = vm_read32(a);
            if (v >= 0x00010000u && v < 0x00900000u && v != prev) {
                p += snprintf(b + p, sizeof(b) - p, " %08X", v); prev = v; found++; }
        }
        fprintf(stderr, "%s\n", b); fflush(stderr);
    }
    sl->holder = 0;
}

LWM_NOINLINE static void sys_lwmutex_unlock_slow(ppu_context* ctx)
{
    lwm_cfg_ensure();
    uint32_t lwm = (uint32_t)ctx->gpr[3];
    uint32_t rc = vm_read32(lwm + LWM_RECUR);
    if (g_lwm_cfg.trace_ea == lwm) lwm_trace_log(ctx, lwm, "unlock", rc ? rc - 1 : 0);
    if (rc > 1) {                       /* recursive hold: count down, keep the lock */
        lwm_vm_write32(lwm + LWM_RECUR, rc - 1);
        ctx->gpr[3] = 0;
        return;
    }
    lwm_vm_write_pair(lwm, 0u, 0u);
#if 1 /* lwmutex/lwcond: real on every host (win32_compat.h shims the Win32 sync API off Windows) */
    struct LwmSlot* sl = lwm_slot_fast(lwm); HANDLE s = sl ? sl->sem : nullptr;
    if (__builtin_expect(g_lwm_cfg.trace && sl != nullptr, 0))
        lwm_trace_release(ctx, sl, lwm);
    /* Semaphore release works from ANY thread (unlike a CS) -- guest code
     * hands lwmutex ownership across threads. Over-release (unlock of a free
     * mutex) fails harmlessly at the max count of 1. */
    if (sl && (g_lwm_cfg.fast || s)) { if (g_lwm_cfg.fast) lwm_word_unlock(sl); else ReleaseSemaphore(s, 1, NULL); }
#endif
    ctx->gpr[3] = 0;
}
/* Cold tails for hle_sys_lwmutex_unlock_fast. */
LWM_NOINLINE static void lwm_unlock_recursive(ppu_context* ctx, uint32_t lwm, uint32_t rc)
{
    lwm_vm_write32(lwm + LWM_RECUR, rc - 1u);
    ctx->gpr[3] = 0;
}
LWM_NOINLINE static void lwm_unlock_wake_end(ppu_context* ctx, struct LwmSlot* sl)
{
    WakeByAddressSingle((PVOID)&sl->state);
    ctx->gpr[3] = 0;
}
LWM_NOINLINE static void lwm_unlock_pair_slow_end(ppu_context* ctx, uint32_t lwm, struct LwmSlot* sl)
{
    lwm_vm_write_pair_slow(lwm, 0u, 0u);
    if (sl) lwm_word_unlock(sl);
    ctx->gpr[3] = 0;
}
static LWM_FORCEINLINE void lwm_unlock_with_rc(ppu_context* ctx, uint32_t lwm,
                                               struct LwmSlot* sl, uint32_t rc)
{
    if (__builtin_expect(rc > 1u, 0)) {   /* recursive hold: count down, keep the lock */
        lwm_unlock_recursive(ctx, lwm, rc);
        return;
    }
    if (__builtin_expect(!lwm_vm_write_pair_try(lwm, 0u, 0u), 0)) {
        lwm_unlock_pair_slow_end(ctx, lwm, sl);
        return;
    }
    if (sl != nullptr &&
        __builtin_expect(__atomic_exchange_n(&sl->state, 0, __ATOMIC_RELEASE) == 2, 0)) {
        lwm_unlock_wake_end(ctx, sl);
        return;
    }
    ctx->gpr[3] = 0;
}
LWM_NOINLINE static void lwm_unlock_cache_miss(ppu_context* ctx, uint32_t lwm)
{
    /* Start the slot cache lookup before guest memory accesses so OoO overlaps them. */
    struct LwmSlot* sl = lwm_slot_fast(lwm);
    uint32_t rc;
    if (!lwm_vm_read32_try(lwm + LWM_RECUR, &rc)) rc = vm_read32(lwm + LWM_RECUR);
    lwm_unlock_with_rc(ctx, lwm, sl, rc);
}
LWM_NOINLINE static void lwm_unlock_read_slow(ppu_context* ctx, uint32_t lwm, struct LwmSlot* sl)
{
    lwm_unlock_with_rc(ctx, lwm, sl, vm_read32(lwm + LWM_RECUR));
}
/* Direct fast-path entry called by ps3_hle_call (NID 0x1BC200F4) and registered in g_ctx. */
extern "C" void hle_sys_lwmutex_unlock_fast(ppu_context* ctx)
{
    if (__builtin_expect(__atomic_load_n(&g_lwm_cfg.fast_plain, __ATOMIC_ACQUIRE) != 1, 0)) {
        sys_lwmutex_unlock_slow(ctx);
        return;
    }
    const uint32_t lwm = (uint32_t)ctx->gpr[3];
    /* Start the slot cache lookup before guest memory accesses so OoO overlaps them. */
    struct LwmSlot* sl = nullptr;
    if (lwm != 0u && __builtin_expect(!lwm_tls_hit(lwm, &sl), 0)) {
        lwm_unlock_cache_miss(ctx, lwm);
        return;
    }
    uint32_t rc;
    if (__builtin_expect(lwm_vm_read32_try(lwm + LWM_RECUR, &rc), 1)) {
        lwm_unlock_with_rc(ctx, lwm, sl, rc);
    } else {
        lwm_unlock_read_slow(ctx, lwm, sl);
    }
}

/* sys_lwcond (sysPrxForUser) — guest-side condition variable, paired with an
 * lwmutex. The CRT and (newly) libsre's cellSpurs create/wait/signal these. Like
 * sys_lwmutex above, model it directly in guest memory so the args stay GUEST
 * EAs (the generic adapter would pass them raw and the C sysPrxForUser impl
 * deref'd them as host pointers -> AV during cellSpurs init). A no-op wait is
 * adequate here: the CRT/SPURS paths that reach us use these for one-shot init
 * handshakes, not long-term blocking. PS3 guest pointers are 32-bit, so the
 * ABI layout is exactly 8 bytes: +0x00 lwmutex EA (be32), +0x04 queue id.
 * Writing a be64 pointer here used to leave +0x00 zero and overrun the object,
 * causing SDK wrappers to report every condition variable as invalid. */
static void sys_lwcond_create(ppu_context* ctx)
{
    static uint32_t s_lwcond_id = 0x4C000000u;
    static unsigned s_lwcond_create_count = 0;
    uint32_t lwcond  = (uint32_t)ctx->gpr[3];
    uint32_t lwmutex = (uint32_t)ctx->gpr[4];
    vm_write32(lwcond + 0x00, lwmutex);
    vm_write32(lwcond + 0x04, ++s_lwcond_id);
    if ((s_lwcond_create_count < 32 && s_lwcond_create_count++ < 32)) {
        fprintf(stderr,
                "[LWCOND] create cond=0x%08X mutex=0x%08X queue=0x%08X tid=%llu lr=0x%08X\n",
                lwcond, lwmutex, s_lwcond_id,
                (unsigned long long)ctx->thread_id, (uint32_t)ctx->lr);
    }
    ctx->gpr[3] = 0;
}
/* REAL lwcond (2026-10-03). The old model -- signal = no-op, wait = release,
 * Sleep(1), reacquire -- is only correct for callers that re-check their
 * predicate in a loop. inFamous' SP Movie Player does NOT: func_0018621C sets
 * player+0x48 = 1 ("need texture pool"), waits ONCE, then proceeds if +0x48 is
 * still non-zero. With a 1 ms spurious wake it always proceeded before the main
 * thread had handed over the pool (-> the movie-pool race / stall), and its
 * "done, return the pool" handshake (+0x48 = 3) broke the same way.
 *
 * Now: waiters block until signal/signal_all/signal_to, or the guest timeout
 * (r4, usec, 0 = infinite -> ETIMEDOUT 0x8001000B like lv2). Safety net: an
 * untimed wait still wakes after PS3_LWCOND_MAX_MS (default 3000, 0 = never)
 * and logs it, so an HLE path that wakes guests some other way degrades to the
 * old poll behaviour instead of a hard hang. Strict waiting applies only to the
 * call sites selected by lwc_strict() below; everything else keeps the old poll. */
#include <mutex>
#include <condition_variable>
#include <unordered_map>
#include <chrono>
#include <atomic>
namespace {
struct LwcState { int waiters = 0; int pending = 0; };
/* Old model (LWCOND_PER_OBJ=0, PS3_AB phase LWCOND_AB): ONE host mutex + ONE condvar for every lwcond,
 * so every signal notify_all'ed every waiter of every lwcond in the process. */
std::mutex g_lwc_m;
std::condition_variable g_lwc_cv;
std::unordered_map<uint32_t, LwcState> g_lwc;
/* v103C per-object model (LWCOND_PER_OBJ=1, default): the same waiters/pending bookkeeping, but kept
 * in one of LWC_NB buckets selected by the lwcond EA, each with its own mutex + condvar. A signal only
 * wakes the waiters of its bucket (in practice: of its own lwcond). Semantics are unchanged: register
 * as a waiter before dropping the lwmutex, pending <= waiters, non-strict waits still return after
 * the poll cap (LWCOND_POLL_MS, default 1 ms = the old behaviour FIOS relies on), strict waits as before. */
enum { LWC_NB = 256 };
struct alignas(64) LwcBucket {
    std::mutex m;
    std::condition_variable cv;
    std::unordered_map<uint32_t, LwcState> map;
    int waiting_conds = 0;
    /* Validated one-entry hint for the map under m: hot waits/signals target the
     * same lwcond repeatedly and skip the hash/bucket walk. */
    uint32_t  last_cond = 0;
    LwcState* last_state = nullptr;
    alignas(64) std::atomic<int> waiters{0};   /* isolated from m/cv/map to prevent false sharing on signal */
};
LwcBucket g_lwcb[LWC_NB];
inline LwcBucket& lwc_bucket(uint32_t cond) { return g_lwcb[(uint32_t)((cond >> 3) * 2654435761u) >> 24]; }
/* Old model map hint, protected by g_lwc_m. */
uint32_t  g_lwc_last_cond = 0;
LwcState* g_lwc_last_state = nullptr;

static inline LwcState* lwc_find_map_locked(std::unordered_map<uint32_t, LwcState>& map,
                                            uint32_t& hint_cond, LwcState*& hint_state,
                                            uint32_t cond)
{
    if (hint_state && hint_cond == cond) return hint_state;
    auto it = map.find(cond);
    if (it == map.end()) return nullptr;
    hint_cond = cond;
    hint_state = &it->second;
    return hint_state;
}
static inline LwcState& lwc_get_map_locked(std::unordered_map<uint32_t, LwcState>& map,
                                           uint32_t& hint_cond, LwcState*& hint_state,
                                           uint32_t cond)
{
    if (hint_state && hint_cond == cond) return *hint_state;
    LwcState& st = map[cond];
    hint_cond = cond;
    hint_state = &st;
    return st;
}
static inline LwcState* lwc_find_bucket_locked(LwcBucket& b, uint32_t cond)
{
    return lwc_find_map_locked(b.map, b.last_cond, b.last_state, cond);
}
static inline LwcState& lwc_get_bucket_locked(LwcBucket& b, uint32_t cond)
{
    return lwc_get_map_locked(b.map, b.last_cond, b.last_state, cond);
}
static inline void lwc_erase_bucket_locked(LwcBucket& b, uint32_t cond)
{
    auto it = b.map.find(cond);
    if (it == b.map.end() || it->second.waiters != 0) return;
    if (b.last_state == &it->second) { b.last_state = nullptr; b.last_cond = 0; }
    b.map.erase(it);
}
std::atomic<long> g_lwc_old_waiters{0};   /* waiters currently parked in the OLD structure (phase switches) */
/* [LWCOND-STAT] counters (every 10 s) */
std::atomic<long long> s_lws_wait{0}, s_lws_strict{0}, s_lws_sig_wake{0}, s_lws_tmo_wake{0}, s_lws_poll_wake{0},
    s_lws_wait_us{0}, s_lws_sig{0}, s_lws_sig_nowaiter{0}, s_lws_relock_us{0}, s_lws_old{0};
std::atomic<long long> s_lws_t0{0};
struct LwsSite { std::atomic<uint32_t> lr{0}; std::atomic<long long> waits{0}, sig{0}, poll{0}, mus{0}; };   /* v241C: mus = main-thread (tid 1) wait us */
LwsSite s_lws_site[16];
/* One-time cached lwcond env/diagnostic configuration (no getenv on waits/signals). */
struct LwcRuntimeCfg {
    int       inited;
    int       lock;
    int       lws;            /* PS3_TELEM == "1" */
    int       per_obj_env;    /* LWCOND_PER_OBJ != "0" (default 1) */
    int       ab_phase;       /* LWCOND_AB (default 5) */
    int       ab_long_phase;  /* LWCOND_AB_LONG (default 6) */
    long long poll_us;        /* LWCOND_POLL_MS (default 1.0 ms, floor 0.05) */
    long long poll_long_us;   /* LWCOND_POLL_LONG_MS (default 20.0 ms, floor 0.05) */
    int       poll_logged;    /* one-time v103C announcement */
    long      max_ms;         /* PS3_LWCOND_MAX_MS (default 3000) */
    int       trace;          /* PS3_LWCOND_TRACE */
    int       poll_sleep;     /* PS3_LWCOND_POLL_SLEEP == "1" */
    /* 1 iff initialized && lws==0 && trace==0 && per_obj_env. Published with
     * release after the other fields; the signal fast path acquire-loads only
     * this one word instead of separately checking inited + fast_wake. */
    std::atomic<int> fast_wake{0};
};
alignas(64) static LwcRuntimeCfg g_lwc_rt_cfg;
LWM_NOINLINE static void lwc_rt_cfg_init_slow()
{
    while (__atomic_exchange_n(&g_lwc_rt_cfg.lock, 1, __ATOMIC_ACQUIRE) != 0) YieldProcessor();
    if (!__atomic_load_n(&g_lwc_rt_cfg.inited, __ATOMIC_RELAXED)) {
        const char* e;
        e = getenv("PS3_TELEM");             g_lwc_rt_cfg.lws           = (e && *e == '1') ? 1 : 0;
        e = getenv("LWCOND_PER_OBJ");        g_lwc_rt_cfg.per_obj_env   = (e && *e == '0') ? 0 : 1;
        e = getenv("LWCOND_AB");             g_lwc_rt_cfg.ab_phase      = e ? atoi(e) : 5;
        e = getenv("LWCOND_AB_LONG");        g_lwc_rt_cfg.ab_long_phase = e ? atoi(e) : 6;
        e = getenv("LWCOND_POLL_MS");
        double ms = e ? atof(e) : 1.0; if (ms < 0.05) ms = 0.05;
        g_lwc_rt_cfg.poll_us = (long long)(ms * 1000.0);
        e = getenv("LWCOND_POLL_LONG_MS");
        double ml = e ? atof(e) : 20.0; if (ml < 0.05) ml = 0.05;
        g_lwc_rt_cfg.poll_long_us = (long long)(ml * 1000.0);
        e = getenv("PS3_LWCOND_MAX_MS");     g_lwc_rt_cfg.max_ms        = e ? atol(e) : 3000;
        e = getenv("PS3_LWCOND_TRACE");      g_lwc_rt_cfg.trace         = e ? atoi(e) : 0;
        e = getenv("PS3_LWCOND_POLL_SLEEP"); g_lwc_rt_cfg.poll_sleep    = (e && *e == '1') ? 1 : 0;
        g_lwc_rt_cfg.fast_wake.store((!g_lwc_rt_cfg.lws && !g_lwc_rt_cfg.trace &&
                                      g_lwc_rt_cfg.per_obj_env) ? 1 : 0,
                                     std::memory_order_release);
        __atomic_store_n(&g_lwc_rt_cfg.inited, 1, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&g_lwc_rt_cfg.lock, 0, __ATOMIC_RELEASE);
}
static inline LwcRuntimeCfg& lwc_rt_cfg()
{
    if (__builtin_expect(!__atomic_load_n(&g_lwc_rt_cfg.inited, __ATOMIC_ACQUIRE), 0))
        lwc_rt_cfg_init_slow();
    return g_lwc_rt_cfg;
}
}
extern "C" volatile int g_ab_mask;
namespace {
bool lwc_per_obj() { const LwcRuntimeCfg& c = lwc_rt_cfg(); return c.per_obj_env && g_ab_mask != c.ab_phase; }
LWM_NOINLINE static void lwc_poll_log_once(const LwcRuntimeCfg& c)
{
    if (__atomic_exchange_n(&g_lwc_rt_cfg.poll_logged, 1, __ATOMIC_RELAXED) == 0) {
        fprintf(stderr, "[LWCOND] v103C per-lwcond waits: %s (LWCOND_PER_OBJ; PS3_AB phase %d = old global condvar), non-strict poll cap %.2f ms "
                        "(LWCOND_POLL_MS; PS3_AB phase %d = %.2f ms LWCOND_POLL_LONG_MS)\n",
                c.per_obj_env ? "ON" : "off", c.ab_phase, c.poll_us / 1000.0, c.ab_long_phase, c.poll_long_us / 1000.0);
    }
}
static inline long long lwc_poll_us_cfg(const LwcRuntimeCfg& c)
{
    if (__builtin_expect(!c.poll_logged, 0)) lwc_poll_log_once(c);
    return (c.per_obj_env && g_ab_mask == c.ab_long_phase) ? c.poll_long_us : c.poll_us;
}
long long lwc_poll_us()
{
    return lwc_poll_us_cfg(lwc_rt_cfg());
}
/* v156: per-call-site poll cap for NON-strict waits (LWCOND_SITE_POLL=<hex lr>:<ms>[,...]; default
 * "524824:16"; "0" or empty = off = every site uses LWCOND_POLL_MS as before). A non-strict wait still
 * returns as soon as it is signalled and still honours a shorter guest timeout; only the "wake anyway
 * and let the guest re-check" interval changes, and only upwards (max of the two caps).
 * lr 0x524824 = the ~14 idle pool workers of func_005246C0: 250 ms guest timeout, ~0 signals, so with
 * the 1 ms cap each one woke ~1000x/s and ran an empty work pass (~145k waits / 10 s in play155,
 * [LWCOND-STAT]), every pass several HLE calls (lwmutex lock/unlock, the shared ppu_gcm_pump atomics).
 * FIOS (lr 0x442B80) is NOT in the default list: it relies on the 1 ms poll. */
struct LwcSitePoll { int n = 0; uint32_t lr[8] = {0}; long long us[8] = {0}; };
LWM_NOINLINE static LwcSitePoll lwc_site_poll_init()
{
    LwcSitePoll c;
    const char* e = getenv("LWCOND_SITE_POLL");
    if (!e) e = "524824:16";
    const char* q = e;
    while (*q && c.n < 8) {
        char* end = nullptr;
        unsigned long a = strtoul(q, &end, 16);
        if (end == q) break;
        q = end;
        double ms = 0;
        if (*q == ':') { ms = strtod(q + 1, &end); if (end == q + 1) break; q = end; }
        if (a && ms > 0) { c.lr[c.n] = (uint32_t)a; c.us[c.n] = (long long)(ms * 1000.0); c.n++; }
        while (*q == ',' || *q == ' ') q++;
    }
    char b[300]; int p = snprintf(b, sizeof b, "[LWCOND] v156 per-site poll cap: %s", c.n ? "ON" : "off");
    for (int i = 0; i < c.n && p < (int)sizeof b - 40; i++)
        p += snprintf(b + p, sizeof b - p, " lr 0x%08X %.1f ms", c.lr[i], c.us[i] / 1000.0);
    fprintf(stderr, "%s (LWCOND_SITE_POLL=<lr:ms,...>, 0 = off)\n", b);
    return c;
}
const LwcSitePoll& lwc_site_poll_cfg()
{
    static const LwcSitePoll cfg = lwc_site_poll_init();
    return cfg;
}
long long lwc_site_poll_us(uint32_t lr, long long cap_us)
{
    const LwcSitePoll& c = lwc_site_poll_cfg();
    for (int i = 0; i < c.n; i++)
        if (c.lr[i] == lr) return c.us[i] > cap_us ? c.us[i] : cap_us;
    return cap_us;
}
long long lwc_now_us()
{
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}
LwsSite* lws_site(uint32_t lr)
{
    for (int i = 0; i < 16; i++) {
        uint32_t cur = s_lws_site[i].lr.load(std::memory_order_relaxed);
        if (cur == lr) return &s_lws_site[i];
        if (cur == 0) { uint32_t z = 0; if (s_lws_site[i].lr.compare_exchange_strong(z, lr) || z == lr) return &s_lws_site[i]; }
    }
    return nullptr;
}
LWM_NOINLINE static void lws_report()
{
    long long now = lwc_now_us(), t0 = s_lws_t0.load();
    if (t0 == 0) { s_lws_t0.compare_exchange_strong(t0, now); return; }
    if (now - t0 < 10000000 || !s_lws_t0.compare_exchange_strong(t0, now)) return;
    long long w = s_lws_wait.exchange(0), st = s_lws_strict.exchange(0), sw = s_lws_sig_wake.exchange(0),
              tw = s_lws_tmo_wake.exchange(0), pw = s_lws_poll_wake.exchange(0), us = s_lws_wait_us.exchange(0),
              sg = s_lws_sig.exchange(0), sn = s_lws_sig_nowaiter.exchange(0), rl = s_lws_relock_us.exchange(0), od = s_lws_old.exchange(0);
    char b[900]; int p = snprintf(b, sizeof b,
        "[LWCOND-STAT] 10s: %lld waits (%lld strict, %lld in old model), signalled wakes %lld, guest-timeout wakes %lld, poll/fallback wakes %lld, "
        "avg wait %.0f us, lwmutex re-lock avg %.1f us; %lld signals (%lld with no waiter); per-obj %s poll %.2f ms (ab %d) | top sites:",
        w, st, od, sw, tw, pw, w ? (double)us / w : 0.0, w ? (double)rl / w : 0.0, sg, sn, lwc_per_obj() ? "ON" : "off", lwc_poll_us() / 1000.0, g_ab_mask);
    for (int i = 0; i < 16 && p < (int)sizeof b - 100; i++) {
        uint32_t lr = s_lws_site[i].lr.load(); if (!lr) break;
        long long sw2 = s_lws_site[i].waits.exchange(0), ss = s_lws_site[i].sig.exchange(0), sp = s_lws_site[i].poll.exchange(0);
        const long long mu = s_lws_site[i].mus.exchange(0);   /* v241C */
        if (sw2) p += snprintf(b + p, sizeof b - p, " lr %08X %lld w/%lld sig/%lld poll", lr, sw2, ss, sp);
        if (sw2 && mu) p += snprintf(b + p, sizeof b - p, "(main %lld ms)", mu / 1000);
    }
    fprintf(stderr, "%s\n", b);
}
/* Which waits block for real. Default: NONE (old poll model everywhere), because
 * other code (FIOS' timed waits, at least) still depends on the 1 ms wake and
 * stalled completely when every wait was strict (2026-10-03 Windows run).
 * PS3_LWCOND_STRICT_LR=<hex lr>[,...]: strict only for waits called from these
 *   guest return addresses (inFamous sets 18631C,18638C = SP Movie Player).
 * PS3_LWCOND_STRICT=1: strict for every wait (debug; currently stalls FIOS).
 * PS3_LWCOND_POLL=1: never strict. */
static int      s_lwc_strict_mode = -1;   /* -1 uninit, 0 never, 1 LR list, 2 all */
static uint32_t s_lwc_strict_lr[16];
static int      s_lwc_strict_nlr = 0;
LWM_NOINLINE static int lwc_strict_init()
{
    const char* e = getenv("PS3_LWCOND_STRICT");
    const int all = (e && *e && *e != '0') ? 1 : 0;
    e = getenv("PS3_LWCOND_POLL");
    const int never = (e && *e && *e != '0') ? 1 : 0;
    int nlr = 0;
    if (const char* el = getenv("PS3_LWCOND_STRICT_LR")) {
        const char* q = el;
        while (*q && nlr < 16) {
            char* end = nullptr;
            unsigned long v = strtoul(q, &end, 16);
            if (end == q) break;
            s_lwc_strict_lr[nlr++] = (uint32_t)v;
            q = end;
            while (*q == ',' || *q == ' ') q++;
        }
        fprintf(stderr, "[LWCOND] strict waits at %d call site(s) (PS3_LWCOND_STRICT_LR=%s)\n", nlr, el);
    }
    s_lwc_strict_nlr = nlr;
    const int mode = never ? 0 : (all ? 2 : 1);
    __atomic_store_n(&s_lwc_strict_mode, mode, __ATOMIC_RELEASE);
    return mode;
}
bool lwc_strict(uint32_t lr)
{
    /* Cached once; this exact LR match is the inFAMOUS movie-pool strict handshake. */
    int mode = __atomic_load_n(&s_lwc_strict_mode, __ATOMIC_ACQUIRE);
    if (__builtin_expect(mode < 0, 0)) mode = lwc_strict_init();
    if (mode == 0) return false;
    if (mode == 2) return true;
    for (int i = 0; i < s_lwc_strict_nlr; i++) if (s_lwc_strict_lr[i] == lr) return true;
    return false;
}
LWM_NOINLINE static void lwc_wake_trace(const LwcRuntimeCfg& lc, uint32_t cond, int w,
                                        ppu_context* ctx, const char* what)
{
    static long n = 0;
    if (n++ < lc.trace)
        fprintf(stderr, "[LWCOND] %s cond=0x%08X waiters=%d tid=%llu lr=0x%08X\n", what, cond, w,
                (unsigned long long)ctx->thread_id, (uint32_t)ctx->lr);
}
LWM_NOINLINE static void lwc_wait_safety_log(ppu_context* ctx, uint32_t lwcond, long max_ms)
{
    static long nto = 0;
    if (nto < 40 && nto++ < 40)
        fprintf(stderr, "[LWCOND] wait cond=0x%08X tid=%llu lr=0x%08X: no signal in %ld ms -> waking anyway (safety)\n",
                lwcond, (unsigned long long)ctx->thread_id, (uint32_t)ctx->lr, max_ms);
}
LWM_NOINLINE static void lwc_wake_slow(uint32_t cond, bool all, ppu_context* ctx, const char* what,
                                       bool fence)
{
    const LwcRuntimeCfg& lc = lwc_rt_cfg();
    const bool lws = lc.lws != 0;
    const bool per_obj = lc.per_obj_env && g_ab_mask != lc.ab_phase;
    int w = 0;
    if (__builtin_expect(lws, 0)) s_lws_sig++;
    if (fence) {
        /* Dekker StoreLoad fence: orders any guest predicate store (even when signalled
         * without holding the paired lwmutex) before the lock-free waiter count check. */
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    LwcBucket& b = lwc_bucket(cond);
    if (__builtin_expect(b.waiters.load(std::memory_order_relaxed) > 0, 0)) {   /* v103C per-object structure */
        std::lock_guard<std::mutex> g(b.m);
        LwcState* stp = lwc_find_bucket_locked(b, cond);
        int bw = stp ? stp->waiters : 0;
        if (bw > 0) {
            if (all) {
                stp->pending = bw;
                b.cv.notify_all();
            } else {
                if (stp->pending < bw) stp->pending++;
                if (b.waiting_conds == 1) b.cv.notify_one();
                else                      b.cv.notify_all();
            }
        }
        w += bw;
    }
    /* old structure: in the old model (LWCOND_PER_OBJ=0 / its A/B phase) or while waiters that
     * started in it are still parked there (phase switch) */
    if (__builtin_expect(!per_obj || g_lwc_old_waiters.load(std::memory_order_relaxed) > 0, 0)) {
        std::lock_guard<std::mutex> g(g_lwc_m);
        LwcState* stp = lwc_find_map_locked(g_lwc, g_lwc_last_cond, g_lwc_last_state, cond);
        int ow = stp ? stp->waiters : 0;
        if (ow > 0) {
            if (all) stp->pending = ow;
            else if (stp->pending < ow) stp->pending++;
            g_lwc_cv.notify_all();
        }
        w += ow;
    }
    if (lws && w == 0) s_lws_sig_nowaiter++;
    if (__builtin_expect(lc.trace != 0, 0)) lwc_wake_trace(lc, cond, w, ctx, what);
}

/* Common signal path: no waiters, per-object model, no tracing. Keeps the
 * StoreLoad fence and the lock-free waiter checks, returning:
 *   2 = handled (no wake needed), 1 = call slow path without another fence,
 *   0 = call slow path with the StoreLoad fence (also covers cold cfg init). */
static inline int lwc_wake_try(uint32_t cond)
{
    const LwcRuntimeCfg& lc = g_lwc_rt_cfg;
    /* fast_wake is 0 both before init and when the fast mode is disabled, and
     * either way the caller takes the slow path; one acquire load replaces the
     * separate inited + fast_wake checks. */
    if (__builtin_expect(lc.fast_wake.load(std::memory_order_acquire) == 0 ||
                         g_ab_mask == lc.ab_phase, 0))
        return 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const LwcBucket& b = lwc_bucket(cond);
    if (__builtin_expect(b.waiters.load(std::memory_order_relaxed) > 0 ||
                         g_lwc_old_waiters.load(std::memory_order_relaxed) > 0, 0))
        return 1;
    return 2;
}
LWM_NOINLINE static void lwc_wake_slow_and_finish(uint32_t cond, bool all, ppu_context* ctx,
                                                  const char* what, bool fence)
{
    lwc_wake_slow(cond, all, ctx, what, fence);
    ctx->gpr[3] = 0;
}
/* Cold strict-wait arm of sys_lwcond_wait (selected only for configured call
 * sites or PS3_LWCOND_STRICT=1). Outlined so the default non-strict poll/wait
 * path stays compact with a smaller frame and fewer spills. */
LWM_NOINLINE static int lwc_wait_strict(ppu_context* ctx, uint32_t lwcond, uint32_t lwmutex,
                                        uint64_t timeout_us, bool lws, LwsSite* site,
                                        const LwcRuntimeCfg& lc, bool use_obj, int fast,
                                        struct LwmSlot* sl, HANDLE s)
{
    if (lws) s_lws_strict++;
    LwcBucket& bk = lwc_bucket(lwcond);
    std::mutex& M = use_obj ? bk.m : g_lwc_m;
    std::condition_variable& CV = use_obj ? bk.cv : g_lwc_cv;
    std::unique_lock<std::mutex> lk(M);
    LwcState& st = use_obj ? lwc_get_bucket_locked(bk, lwcond)
                           : lwc_get_map_locked(g_lwc, g_lwc_last_cond, g_lwc_last_state, lwcond);
    st.waiters++;
    if (use_obj) {
        if (st.waiters == 1) bk.waiting_conds++;
        bk.waiters.fetch_add(1, std::memory_order_seq_cst);
    } else {
        g_lwc_old_waiters.fetch_add(1, std::memory_order_seq_cst);
    }
    lwm_vm_write_pair(lwmutex, 0u, 0u);
    if (fast) lwm_word_unlock(sl); else ReleaseSemaphore(s, 1, NULL);
    const long max_ms = lc.max_ms;
    bool guest_tmo = timeout_us != 0;
    long long lim_ms = guest_tmo ? (long long)((timeout_us + 999) / 1000) : (long long)max_ms;
    auto pred = [&]{ return st.pending > 0; };
    bool got;
    if (!guest_tmo && max_ms <= 0) { CV.wait(lk, pred); got = true; }
    else got = CV.wait_for(lk, std::chrono::milliseconds(lim_ms), pred);
    if (got) st.pending--;
    st.waiters--;
    if (use_obj && st.waiters == 0) bk.waiting_conds--;
    if (st.pending > st.waiters) st.pending = st.waiters;
    if (use_obj) bk.waiters.fetch_sub(1, std::memory_order_release);
    else         g_lwc_old_waiters.fetch_sub(1, std::memory_order_release);
    lk.unlock();
    if (got) { if (lws) s_lws_sig_wake++; if (site) site->sig++; }
    else if (guest_tmo) { if (lws) s_lws_tmo_wake++; }
    else { if (lws) s_lws_poll_wake++; if (site) site->poll++; }
    if (!got) {
        if (guest_tmo) return (int)0x8001000Bu;   /* ETIMEDOUT */
        lwc_wait_safety_log(ctx, lwcond, max_ms);
    }
    return 0;
}
} /* namespace */
static void sys_lwcond_destroy(ppu_context* ctx)
{
    uint32_t cond = (uint32_t)ctx->gpr[3];
    { std::lock_guard<std::mutex> g(g_lwc_m); auto it = g_lwc.find(cond);
      if (it != g_lwc.end() && it->second.waiters == 0) {
          if (g_lwc_last_state == &it->second) { g_lwc_last_state = nullptr; g_lwc_last_cond = 0; }
          g_lwc.erase(it);
      } }
    { LwcBucket& b = lwc_bucket(cond); std::lock_guard<std::mutex> g(b.m);
      lwc_erase_bucket_locked(b, cond); }
    ctx->gpr[3] = 0;
}
static void sys_lwcond_signal(ppu_context* ctx)
{
    const uint32_t cond = (uint32_t)ctx->gpr[3];
    const int r = lwc_wake_try(cond);
    if (__builtin_expect(r == 2, 1)) { ctx->gpr[3] = 0; return; }
    lwc_wake_slow_and_finish(cond, false, ctx, "signal", r == 0);
}
static void sys_lwcond_signal_all(ppu_context* ctx)
{
    const uint32_t cond = (uint32_t)ctx->gpr[3];
    const int r = lwc_wake_try(cond);
    if (__builtin_expect(r == 2, 1)) { ctx->gpr[3] = 0; return; }
    lwc_wake_slow_and_finish(cond, true, ctx, "signal_all", r == 0);
}
static void sys_lwcond_signal_to(ppu_context* ctx)
{
    const uint32_t cond = (uint32_t)ctx->gpr[3];
    const int r = lwc_wake_try(cond);
    if (__builtin_expect(r == 2, 1)) { ctx->gpr[3] = 0; return; }
    lwc_wake_slow_and_finish(cond, false, ctx, "signal_to", r == 0);
}
/* Release the paired lwmutex, block until signalled (see above), reacquire.
 * Registers as a waiter BEFORE dropping the guest mutex so a signal sent by the
 * next holder cannot be lost. Handles recursive holds by saving the count.
 * v103C: the waiter bookkeeping lives in the lwcond's bucket (per-object) unless LWCOND_PER_OBJ=0 or
 * the PS3_AB phase LWCOND_AB (default 5) selects the old global structure. */
static void sys_lwcond_wait(ppu_context* ctx)
{
    uint32_t lwcond  = (uint32_t)ctx->gpr[3];
    uint32_t lwmutex = lwm_vm_read32(lwcond + 0x00);
    uint64_t timeout_us = ctx->gpr[4];
    const uint32_t lr = (uint32_t)ctx->lr;
    const uint64_t tid = ctx->thread_id;
    int rc_ret = 0;
#if 1 /* lwmutex/lwcond: real on every host (win32_compat.h shims the Win32 sync API off Windows) */
    lwm_cfg_ensure();
    const int fast = g_lwm_cfg.fast;
    const int fair = g_lwm_cfg.fair;
    struct LwmSlot* sl = lwm_slot_fast(lwmutex); HANDLE s = sl ? sl->sem : nullptr;
    if (sl && (fast || s)) {
        uint32_t own, rc;
        lwm_vm_read_pair(lwmutex, &own, &rc);
        const LwcRuntimeCfg& lc = lwc_rt_cfg();
        const bool lws = lc.lws != 0;
        if (__builtin_expect(lws, 0)) lws_report();
        const long long t_w0 = lws ? lwc_now_us() : 0;
        LwsSite* site = lws ? lws_site(lr) : nullptr;
        if (site) site->waits++;
        if (lws) s_lws_wait++;
        /* v28 (FPS): the non-strict "poll" wait used a blind Sleep(1) -- a signalled
         * waiter still slept its full 1-2 ms, and every signal->wake hop on the
         * frame's critical path paid it. Now it waits on the same condvar the
         * strict path uses, with a 1 ms cap: an unsignalled wait behaves exactly
         * as before (wake after ~1 ms and re-check, which FIOS relies on), a
         * signalled one wakes immediately. PS3_LWCOND_POLL_SLEEP=1 -> old Sleep(1). */
        const int s_poll_sleep = lc.poll_sleep;
        const bool strict = lwc_strict(lr);
        const bool use_obj = lc.per_obj_env && g_ab_mask != lc.ab_phase;
        if (lws && !use_obj) { s_lws_old++; }
        if (!strict && s_poll_sleep) {
            lwm_vm_write_pair(lwmutex, 0u, 0u);
            if (fast) lwm_word_unlock(sl); else ReleaseSemaphore(s, 1, NULL);
            Sleep(1);
            if (lws) s_lws_poll_wake++;
            if (site) site->poll++;
        } else if (!strict) {
            LwcBucket& bk = lwc_bucket(lwcond);
            std::mutex& M = use_obj ? bk.m : g_lwc_m;
            std::condition_variable& CV = use_obj ? bk.cv : g_lwc_cv;
            std::unique_lock<std::mutex> lk(M);
            LwcState& st = use_obj ? lwc_get_bucket_locked(bk, lwcond)
                                   : lwc_get_map_locked(g_lwc, g_lwc_last_cond, g_lwc_last_state, lwcond);
            st.waiters++;
            if (use_obj) {
                if (st.waiters == 1) bk.waiting_conds++;
                bk.waiters.fetch_add(1, std::memory_order_seq_cst);
            } else {
                g_lwc_old_waiters.fetch_add(1, std::memory_order_seq_cst);
            }
            lwm_vm_write_pair(lwmutex, 0u, 0u);
            if (fast) lwm_word_unlock(sl); else ReleaseSemaphore(s, 1, NULL);
            long long cap_us = use_obj ? lwc_site_poll_us(lr, lwc_poll_us_cfg(lc)) : 1000;   /* v156 per-site cap */
            const bool guest_cap = timeout_us && (long long)timeout_us < cap_us;
            if (guest_cap) cap_us = (long long)timeout_us;
            bool got = CV.wait_for(lk, std::chrono::microseconds(cap_us),
                                   [&]{ return st.pending > 0; });
            if (got) st.pending--;
            st.waiters--;
            if (use_obj && st.waiters == 0) bk.waiting_conds--;
            if (st.pending > st.waiters) st.pending = st.waiters;
            if (use_obj) bk.waiters.fetch_sub(1, std::memory_order_release);
            else         g_lwc_old_waiters.fetch_sub(1, std::memory_order_release);
            lk.unlock();
            if (got) { if (lws) s_lws_sig_wake++; if (site) site->sig++; }
            else if (guest_cap) { if (lws) s_lws_tmo_wake++; }
            else { if (lws) s_lws_poll_wake++; if (site) site->poll++; }
        } else {
            rc_ret = lwc_wait_strict(ctx, lwcond, lwmutex, timeout_us, lws, site, lc,
                                     use_obj, fast, sl, s);
        }
        const long long t_w1 = lws ? lwc_now_us() : 0;
        if (lws) s_lws_wait_us += t_w1 - t_w0;
        if (site && tid == 1) site->mus += t_w1 - t_w0;   /* v241C: main-thread share per site */
        if (fast && __atomic_load_n(&sl->waiters, __ATOMIC_RELAXED) > 0 && fair) lwm_yield_to_waiter(sl);   /* v98b */
        InterlockedIncrement(&sl->waiters);
        if (fast) lwm_word_lock(sl, INFINITE); else WaitForSingleObject(s, INFINITE);
        InterlockedDecrement(&sl->waiters);
        if (lws) s_lws_relock_us += lwc_now_us() - t_w1;
        lwm_vm_write_pair(lwmutex, own, rc ? rc : 1u);
    }
#endif
    ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)rc_ret;
}

/* sys_ppu_thread_get_id(vm::ptr<u64> id) -> *id = calling thread's real id.
 * The old fixed "1" broke every am-I-the-designated-thread check in
 * multithreaded titles (LBP's job system routes work by thread identity, so
 * its queues were never serviced and network-init parked forever). */
static void sys_ppu_thread_get_id(ppu_context* ctx)
{
    uint32_t p = (uint32_t)ctx->gpr[3];
    /* Every registered thread has a nonzero id (main = 1 via
     * ppu_thread_register_main); 0 = unregistered scratch ctx, report the same
     * never-a-real-thread sentinel the lwmutex owner stamps use. Set r3 before
     * the store so the cold store tail is a sibling call (no frame/canary). */
    ctx->gpr[3] = 0;
    if (p) lwm_vm_write64(p, ctx->thread_id ? (uint64_t)ctx->thread_id : 0x7FFFFFFEull);
}

/* sys_mmapper_allocate_memory(u32 size, u64 flags, vm::ptr<u32> mem_id) ->
 * hand back a unique opaque id; the backing is the flat VM, so the later
 * search_and_map just needs a non-zero id to track. */
/* id -> size so sys_mmapper_search_and_map (lv2 337) can lay blocks out
 * without overlap. Ids are dense from 0x1000. */
static uint32_t s_mm_sizes[256];
static uint32_t s_mmapper_next_id = 0x1000;
extern "C" uint32_t ps3_mmapper_block_size(uint32_t mem_id)
{
    uint32_t i = mem_id - 0x1000u;
    return (i < 256) ? s_mm_sizes[i] : 0;
}

static uint32_t mmapper_new_id(uint32_t size)
{
    uint32_t id = s_mmapper_next_id++;
    if (id - 0x1000u < 256) s_mm_sizes[id - 0x1000u] = size;
    return id;
}

static inline int memtrace_on(void)
{
    static int s_on = -1;
    if (__builtin_expect(s_on < 0, 0)) s_on = getenv("PS3_MEMTRACE") ? 1 : 0;
    return s_on;
}

static void sys_mmapper_allocate_memory(ppu_context* ctx)
{
    uint32_t size       = (uint32_t)ctx->gpr[3];
    uint32_t mem_id_ptr = (uint32_t)ctx->gpr[5];
    uint32_t id         = mmapper_new_id(size);
    if (__builtin_expect(memtrace_on(), 0))
        fprintf(stderr, "[mmapper] allocate_memory(size=0x%X flags=0x%llX id_ptr=0x%X) -> id 0x%X\n",
                size, (unsigned long long)ctx->gpr[4], mem_id_ptr, id);
    if (mem_id_ptr) vm_write32(mem_id_ptr, id);
    ctx->gpr[3] = 0;
}
/* sys_mmapper_allocate_memory_from_container(u32 size, u32 container, u64 flags,
 * vm::ptr<u32> mem_id) -> id in *r6. flОw's CRT uses this for its heap/mutex pool;
 * it was previously UNregistered (CRT saw failure -> "not enough memory"). */
static void sys_mmapper_allocate_memory_from_container(ppu_context* ctx)
{
    uint32_t size = (uint32_t)ctx->gpr[3];
    uint32_t mem_id_ptr = (uint32_t)ctx->gpr[6];
    uint32_t id = mmapper_new_id(size);
    if (__builtin_expect(memtrace_on(), 0))
        fprintf(stderr, "[mmapper] alloc_from_container(size=0x%X cid=0x%X flags=0x%llX id_ptr=0x%X) -> id 0x%X\n",
                size, (uint32_t)ctx->gpr[4], (unsigned long long)ctx->gpr[5], mem_id_ptr, id);
    if (mem_id_ptr) vm_write32(mem_id_ptr, id);
    ctx->gpr[3] = 0;
}

/* A handful of CRT helpers the early boot tends to hit; accept and continue. */
static void crt_ok(ppu_context* ctx) { ctx->gpr[3] = 0; }
static void sys_lwmutex_destroy_counted(ppu_context* ctx)
{
    if (__builtin_expect(lwm_count_on(), 0)) {
        static long long _n=0; _n++;
        if (_n<=24 || (_n%50000)==0)
            fprintf(stderr, "[LWM] destroy #%lld lwm=0x%08X r4=0x%08X r5=0x%08X\n", _n,
                    (uint32_t)ctx->gpr[3], (uint32_t)ctx->gpr[4], (uint32_t)ctx->gpr[5]);
    }
    ctx->gpr[3] = 0;
}

/* Real preemptive thread create/exit live in the lv2 syscall layer
 * (syscalls/sys_ppu_thread.c) and spawn a host thread that runs the guest
 * entry through the recompiled code. The CRT also reaches them as
 * sysPrxForUser import NIDs (gen_hle_nids can't see them — they're not defined
 * in the sysPrxForUser lib), so bridge the NIDs to the same implementation.
 * Without this the CRT's thread/static-init runs through an uninitialised
 * object table and calls heap addresses as function pointers. */
extern "C" int64_t sys_ppu_thread_create(ppu_context* ctx);
extern "C" int64_t sys_ppu_thread_exit(ppu_context* ctx);
/* The ctx-aware dispatch (ppu_hle.cpp) does NOT propagate a handler return value
 * into gpr[3] -- each ctx handler must set gpr[3] itself. sys_ppu_thread_create
 * signals success by *returning* CELL_OK(0) (it never writes gpr[3]), so we must
 * store that return into gpr[3]. Otherwise gpr[3] is left as the incoming out-ptr
 * (&tid, nonzero) and the guest wrapper reads it as "create failed" -- e.g. LBP's
 * sub_52613C does `v6 = (ret==0); return v6 ? tid : 0`, so a nonzero ret makes it
 * hand back 0 and the caller's init (sub_C1484 / KdConvert) bails. */
static void hle_ppu_thread_create(ppu_context* ctx) { ctx->gpr[3] = sys_ppu_thread_create(ctx); }
static void hle_ppu_thread_exit(ppu_context* ctx)   { ctx->gpr[3] = sys_ppu_thread_exit(ctx); }

/* _cellGcmInitBody (NID 0x15BAE46B) -- the GCM init every PS3 game calls via the
 * cellGcmInit() SDK macro. cellGcmSys.c provides the layout-correct core
 * (cellGcmSetupContext) but needs the owning vm to allocate the guest
 * CellGcmContextData and write the game's context-out pointer; supply those as
 * callbacks. Without this the game's GCM context stays null -> null deref. */
typedef unsigned int (*CellGcmGuestAlloc)(unsigned int, unsigned int);
typedef void (*CellGcmGuestWrite32)(unsigned int, unsigned int);
extern "C" unsigned int cellGcmSetupContext(unsigned int ctx_out_addr,
    unsigned int cmdSize, unsigned int ioSize, unsigned int ioAddress,
    CellGcmGuestAlloc galloc, CellGcmGuestWrite32 gwrite32);

static unsigned int gcm_guest_alloc(unsigned int size, unsigned int align)
{
    /* Bump from a small scratch region below the main stack (0x0FF00000) and
     * above the TLS image -- a few control structs, never freed. */
    static unsigned int bump = 0x0F800000u;
    if (align < 16) align = 16;
    bump = (bump + align - 1) & ~(align - 1);
    unsigned int a = bump;
    bump += (size + 15u) & ~15u;
    return a;
}
static void gcm_guest_write32(unsigned int addr, unsigned int val) { vm_write32(addr, val); }

/* FIFO command-buffer-full callback. cellGcmSetupContext points the guest
 * context's callback OPD at GCM_FIFO_CALLBACK_SENTINEL_EA; the title's inline
 * gcmReserve calls context->callback(context, count) on ring wrap, which the
 * indirect dispatcher routes here. r3 = guest context EA.
 *
 * Derived from VM_HLE_INJECT_BASE, the same base libs/video/cellGcmSys.c
 * builds the OPD from. This was a second hardcoded copy of the address, and
 * moving the injected block out of guest-allocatable memory updated only one
 * of them: the OPD then pointed at an EA with no registered function, the
 * garbage-vcall guard no-opped the callback, the FIFO never recycled and the
 * title stopped flipping. One definition, one place. */
#define GCM_FIFO_CALLBACK_SENTINEL_EA (VM_HLE_INJECT_BASE + 0x2F00u)
extern "C" void cellGcm_fifo_recycle(unsigned int ctx_ea);
extern "C" void ppu_register_function(uint64_t addr, void (*fn)(ppu_context*));
static void hle_gcm_callback(ppu_context* ctx)
{
    cellGcm_fifo_recycle((unsigned int)ctx->gpr[3]);   /* r3 = context EA */
    ctx->gpr[3] = 0;                                   /* CELL_OK */
}

static void hle_cellGcmInitBody(ppu_context* ctx)
{
    uint32_t ctx_out = (uint32_t)ctx->gpr[3];
    uint32_t cmdSize = (uint32_t)ctx->gpr[4];
    uint32_t ioSize  = (uint32_t)ctx->gpr[5];
    uint32_t ioAddr  = (uint32_t)ctx->gpr[6];
    fprintf(stderr, "[HLE] _cellGcmInitBody(ctx_out=0x%08X, cmdSize=0x%X, ioSize=0x%X, ioAddr=0x%X)\n",
            ctx_out, cmdSize, ioSize, ioAddr);
    cellGcmSetupContext(ctx_out, cmdSize, ioSize, ioAddr, gcm_guest_alloc, gcm_guest_write32);
    ctx->gpr[3] = 0;   /* CELL_OK */
}

/* --- sys_net offline model ---------------------------------------------
 * LBP's net-services tick (sub_11A864) drains its UDP socket with
 * non-blocking recvfrom until it returns -1 (empty socket = EWOULDBLOCK on
 * real firmware). These NIDs were unresolved, and the unresolved default of
 * r3=0 reads as "received a 0-byte packet": the drain loop spins forever
 * while holding the net-manager lwmutex, wedging the whole boot at the
 * Network init node. Model the offline truth instead: no data, no sockets --
 * every receive/poll would-block. errno lives in a guest scratch cell since
 * _sys_net_errno_loc returns a POINTER the game dereferences. */
#define SYS_NET_EWOULDBLOCK_V 35
extern "C" void ps3_net_host_register(unsigned int (*guest_alloc)(unsigned int, unsigned int));
static uint32_t g_net_errno_ea = 0;
static void hle_net_errno_loc(ppu_context* ctx)
{
    if (!g_net_errno_ea) g_net_errno_ea = gcm_guest_alloc(4, 4);
    vm_write32(g_net_errno_ea, SYS_NET_EWOULDBLOCK_V);
    ctx->gpr[3] = g_net_errno_ea;
}
static void hle_net_wouldblock(ppu_context* ctx)
{
    if (g_net_errno_ea) vm_write32(g_net_errno_ea, SYS_NET_EWOULDBLOCK_V);
    ctx->gpr[3] = (uint64_t)(int64_t)(int32_t)-1;
}
static void hle_net_zero(ppu_context* ctx) { ctx->gpr[3] = 0; }
/* select/poll: nothing is ever ready offline -- but a real select BLOCKS for
 * the caller's timeout before saying so. Returning instantly turned LBP's
 * 30Hz net pump (sub_3A5548: select(1, r/w/e sets, {0s, 33333us})) into a
 * 100%-CPU busy-spin that also dominated the guest-PC profiler, masquerading
 * as a boot hang. Honor the timeout and clear the fd sets (1024-bit each). */
static void hle_net_select(ppu_context* ctx)
{
    uint32_t rd = (uint32_t)ctx->gpr[4], wr = (uint32_t)ctx->gpr[5];
    uint32_t ex = (uint32_t)ctx->gpr[6], tv = (uint32_t)ctx->gpr[7];
    uint64_t us = 10000;              /* NULL timeout = block forever: tick at 10ms instead */
    if (tv) us = vm_read64(tv) * 1000000ull + vm_read64(tv + 8);   /* {s64 sec, s64 usec} BE */
    if (us > 100000) us = 100000;     /* cap so shutdown stays responsive */
    if (us) Sleep((DWORD)((us + 999) / 1000));
    const uint32_t sets[3] = { rd, wr, ex };
    for (int s = 0; s < 3; s++)
        if (sets[s]) lwm_zero_guest_words(sets[s], 128u);
    ctx->gpr[3] = 0;                  /* 0 fds ready */
}
static void hle_net_poll(ppu_context* ctx)
{
    uint32_t fds  = (uint32_t)ctx->gpr[3];
    uint32_t nfds = (uint32_t)ctx->gpr[4];
    int32_t  ms   = (int32_t)(uint32_t)ctx->gpr[5];
    if (ms < 0 || ms > 100) ms = (ms < 0) ? 10 : 100;   /* -1 = infinite: tick at 10ms */
    if (ms) Sleep((DWORD)ms);
    for (uint32_t i = 0; i < nfds && i < 64; i++)       /* pollfd = {s32 fd, s16 ev, s16 rev} */
        if (fds) vm_write32(fds + i * 8 + 4, vm_read32(fds + i * 8 + 4) & 0xFFFF0000u);
    ctx->gpr[3] = 0;                  /* 0 fds ready */
}
/* Distinct small fds: the unresolved default handed EVERY socket() call fd 0,
 * making all sockets alias one id in the game's tables. */
static void hle_net_socket(ppu_context* ctx) { static uint32_t s_fd = 3; ctx->gpr[3] = s_fd++; }
/* sendto: report the full length as sent (packets vanish into the void, matching
 * the RPCS3-offline oracle where broadcasts go out and nothing answers). */
static void hle_net_sendto(ppu_context* ctx) { ctx->gpr[3] = (uint32_t)ctx->gpr[5]; }

/* _sys_spu_image_import (sysPrxForUser NID 0xEBE5F72F) -- the user-space wrapper
 * libsre calls during cellSpursInitialize to load the SPURS SPU kernel into the
 * sys_spu_image struct. Previously UNRESOLVED -> returned 0 -> libsre proceeded
 * with an EMPTY image (entry=0) -> the 5 SPURS SPU threads ran nothing -> PPU
 * busy-waits on an SPU completion that never comes -> 0 GCM draws
 * (prx/spu_kernel/README.txt step 1). Parses the SPU ELF at r4 into the image
 * struct at r3.
 *
 * The ELF-parse (segment/entry layout below) is lifted directly from sagemono's
 * sys_spu_image_import SYSCALL handler in PR #57 (fix/spu-image-import); this is
 * the sysPrxForUser LIBRARY counterpart libsre actually calls. Credit: sagemono
 * (PR #57) for the import implementation + SPU-image syscall-number fix.
 * Self-verifying: no-op unless r4 points to an ELF (so a wrong NID guess is safe).
 * sys_spu_image { u32 type; u32 entry; sys_spu_segment* segs; int nsegs; }
 * sys_spu_segment{ int type; u32 ls_start; int size; u64 src_pa }  (0x18, src@0x10) */
/* Last SPU image parsed below: where its loadable bytes live, which local
 * store address they start at, and how far they span. Read by the SPU DMA
 * path (SPU_DSP_IMAGE_EA in spu_dma.h) to recover a section load whose
 * source address the title lost between import and use. */
extern "C" {
uint32_t g_spu_image_src_ea = 0, g_spu_image_ls_start = 0,
         g_spu_image_span = 0;
}

/* img_ea -> the EA of the SPU ELF it was parsed from. Small and fixed: a title
 * has a handful of images, and a repeat import of the same descriptor replaces
 * its entry. */
#define SPU_IMG_SRC_MAX 32
static struct { uint32_t img, src; } s_spu_img_src[SPU_IMG_SRC_MAX];

extern "C" void ps3_spu_image_record(uint32_t img_ea, uint32_t src_ea)
{
    if (!img_ea || !src_ea) return;
    for (int i = 0; i < SPU_IMG_SRC_MAX; i++)
        if (s_spu_img_src[i].img == img_ea || s_spu_img_src[i].img == 0) {
            s_spu_img_src[i].img = img_ea; s_spu_img_src[i].src = src_ea; return;
        }
}

extern "C" uint32_t ps3_spu_image_source_ea(uint32_t img_ea)
{
    for (int i = 0; i < SPU_IMG_SRC_MAX; i++)
        if (s_spu_img_src[i].img == img_ea) return s_spu_img_src[i].src;
    return 0;
}

extern "C" void spu_raw_note_image(uint32_t src_ea, uint32_t entry);  /* runtime/spu/spu_raw.c */

static void hle_sys_spu_image_import(ppu_context* ctx)
{
    uint32_t img_ea = (uint32_t)ctx->gpr[3];
    uint32_t src_ea = (uint32_t)ctx->gpr[4];
    fprintf(stderr, "[HLE] _sys_spu_image_import(img=0x%08X src=0x%08X r5=0x%08X r6=0x%08X)\n",
            img_ea, src_ea, (uint32_t)ctx->gpr[5], (uint32_t)ctx->gpr[6]);
    if (!img_ea || !src_ea || !vm_base) { ctx->gpr[3] = 0; return; }
    const uint8_t* e = vm_base + src_ea;
    if (!(e[0]==0x7F && e[1]=='E' && e[2]=='L' && e[3]=='F')) {
        fprintf(stderr, "[HLE] _sys_spu_image_import: src not an ELF -> no-op\n");
        fflush(stderr); ctx->gpr[3] = 0; return;
    }
    uint16_t machine = (uint16_t)((e[0x12] << 8) | e[0x13]);   /* 23 = SPU */
    uint32_t entry   = vm_read32(src_ea + 0x18);
    uint32_t phoff   = vm_read32(src_ea + 0x1C);
    uint16_t phentsz = (uint16_t)((e[0x2A] << 8) | e[0x2B]); if (!phentsz) phentsz = 0x20;
    uint16_t phnum   = (uint16_t)((e[0x2C] << 8) | e[0x2D]);
    static uint32_t s_seg_bump = 0x0D000000u;
    uint32_t segs_ea = s_seg_bump; int nsegs = 0;
    for (uint16_t i = 0; i < phnum && nsegs < 32; i++) {
        uint32_t ph = phoff + (uint32_t)i * phentsz;
        if (vm_read32(src_ea + ph + 0x00) != 1) continue;      /* PT_LOAD */
        uint32_t p_off = vm_read32(src_ea + ph + 0x04);
        uint32_t p_va  = vm_read32(src_ea + ph + 0x08);
        uint32_t p_fsz = vm_read32(src_ea + ph + 0x10);
        uint32_t p_msz = vm_read32(src_ea + ph + 0x14);
        uint32_t seg = segs_ea + (uint32_t)nsegs * 0x18;       /* COPY */
        vm_write32(seg + 0x00, 1); vm_write32(seg + 0x04, p_va);
        vm_write32(seg + 0x08, p_fsz);
        /* src is the u64 at +0x10; its low word, which every 32-bit reader
         * takes, is +0x14 -- but LBP's FMOD mixer reads the u32 at +0x10 as
         * the DMA source (it DMA'd its DSP overlay from EA 0 and jumped into
         * zeroed LS), so write both, as the lv2 syscall path already does. */
        vm_write32(seg + 0x10, src_ea + p_off);
        vm_write32(seg + 0x14, src_ea + p_off); nsegs++;
        if (p_msz > p_fsz && nsegs < 32) {                     /* BSS tail -> FILL 0 */
            seg = segs_ea + (uint32_t)nsegs * 0x18;
            vm_write32(seg + 0x00, 2); vm_write32(seg + 0x04, p_va + p_fsz);
            vm_write32(seg + 0x08, p_msz - p_fsz);
            vm_write32(seg + 0x10, 0); vm_write32(seg + 0x14, 0); nsegs++;
        }
    }
    s_seg_bump += (uint32_t)nsegs * 0x18;
    if (s_seg_bump >= 0x0E000000u) s_seg_bump = 0x0D000000u;
    /* Remember where this image's loadable bytes live, for the SPU-side
     * recovery in spu_dma.h (SPU_DSP_IMAGE_EA). The segments are contiguous in
     * the source image, so segment 0's address plus the span from its ls_start
     * to the end of the last segment describes the whole thing. */
    if (nsegs > 0) {
        uint32_t last = segs_ea + (uint32_t)(nsegs - 1) * 0x18;
        g_spu_image_src_ea   = vm_read32(segs_ea + 0x14);
        g_spu_image_ls_start = vm_read32(segs_ea + 0x04);
        g_spu_image_span     = vm_read32(last + 0x04) - g_spu_image_ls_start;
    }
    /* Remember which ELF this descriptor was parsed from. sys_spu_thread_group_
     * start only gets the DESCRIPTOR, but the workload registry is keyed by a
     * fingerprint of the ELF's own bytes -- without this the raw SPU path has no
     * way to ask whether the image it is about to run was lifted. */
    ps3_spu_image_record(img_ea, src_ea);
    /* ...and ask that question now, while the ELF is still identified. A raw SPU
     * is started by an MMIO store to its run-control register, with no syscall in
     * between, so this import is the last point at which the image can be matched
     * to a lifted entry (runtime/spu/spu_raw.c). No-op for a SPU-thread image. */
    spu_raw_note_image(src_ea, entry);
    vm_write32(img_ea + 0x00, 0);                              /* type = USER */
    vm_write32(img_ea + 0x04, entry);
    vm_write32(img_ea + 0x08, nsegs ? segs_ea : 0);
    vm_write32(img_ea + 0x0C, (uint32_t)nsegs);
    fprintf(stderr, "[HLE] _sys_spu_image_import -> entry=0x%05X nsegs=%d machine=%u (SPU=23)\n",
            entry, nsegs, machine);
    /* SPU_IMAGE_DIAG=1: r6 is a caller-supplied guest buffer that differs on
     * every call, which this handler ignores -- it points the segments at the
     * source image instead. Show the segments written and what the caller's
     * buffer holds, to establish whether the caller expects it to be filled. */
    static int s_spu_image_diag = -1;
    if (__builtin_expect(s_spu_image_diag < 0, 0))
        s_spu_image_diag = getenv("SPU_IMAGE_DIAG") ? 1 : 0;
    if (__builtin_expect(s_spu_image_diag, 0)) {
        for (int i = 0; i < nsegs; i++) {
            uint32_t s = segs_ea + (uint32_t)i * 0x18;
            fprintf(stderr, "        seg[%d] type=%u ls=0x%05X size=%u src=0x%08X%08X\n",
                    i, vm_read32(s + 0x00), vm_read32(s + 0x04), vm_read32(s + 0x08),
                    vm_read32(s + 0x10), vm_read32(s + 0x14));
        }
        uint32_t r6 = (uint32_t)ctx->gpr[6];
        if (r6 && r6 < 0xD0000000u) {
            /* Scan a window around the caller's buffer for the DSP descriptor
             * the SPU later reads: its first word is 0x0052E1E8 and it carries
             * the image's {entry, size, ls_start, size} at +0x150. Finding it
             * at a fixed offset says r6 IS that descriptor. */
            for (int32_t o = -0x400; o <= 0x400; o += 4) {
                uint32_t a = (uint32_t)((int32_t)r6 + o);
                if (vm_read32(a) == 0x0052E1E8u)
                    fprintf(stderr, "        descriptor marker 0x0052E1E8 at r6%+d (0x%08X)\n", o, a);
                if (vm_read32(a) == 0x00000248u && vm_read32(a + 4) == 0x00002CB0u)
                    fprintf(stderr, "        image quad {248,2CB0,80,2CB0} at r6%+d (0x%08X) "
                            "=> descriptor+0x150, descriptor=0x%08X, its +0x140=%08X %08X %08X %08X\n",
                            o, a, a - 0x150,
                            vm_read32(a - 0x10), vm_read32(a - 0xC),
                            vm_read32(a - 8), vm_read32(a - 4));
            }
        }
    }
    fflush(stderr);
    ctx->gpr[3] = 0;
}

/* ---- sys_spinlock_* (sysPrxForUser) -------------------------------------
 *
 * A sys_spinlock_t is one 32-bit word in guest memory and nothing else -- the
 * real firmware spins on it with lwarx/stwcx. The guest only ever touches that
 * word through these four calls, so a host test-and-set on the same address is
 * exactly equivalent and stays correct across the title's own threads.
 *
 * Stored big-endian, so a guest that peeks at the word still reads 1.
 *
 * ABI: initialize / lock / unlock return void; trylock returns CELL_OK or
 * EBUSY. Found via Virtua Fighter 5, which locks with trylock in a retry loop
 * and was the first title to import the family -- the three NIDs were unnamed
 * in the database until compute_nid() was brute-forced over the sysPrxForUser
 * export list.
 */
#define SPINLOCK_BE1  0x01000000u          /* be32(1) */

static inline volatile long* spin_word(uint32_t ea)
{
    return (volatile long*)(vm_base + ea);
}

/* Test-and-set, not compare-and-swap: writing "locked" over an already-locked
 * word is idempotent, so a plain atomic exchange is enough -- and _Interlocked-
 * Exchange is the one RMW the POSIX shim in win32_compat.h already provides. */
static inline int spin_try(uint32_t ea)
{
    return _InterlockedExchange(spin_word(ea), (long)SPINLOCK_BE1) == 0;
}

static void sys_spinlock_initialize(ppu_context* ctx)
{
    uint32_t ea = (uint32_t)ctx->gpr[3];
    if (ea) _InterlockedExchange(spin_word(ea), 0);
}

/* Who currently holds each locked word, so a spin that never ends can name the
 * holder instead of just burning a core in silence.
 *
 * A spinlock has no timeout and no failure return, so a lock that is never
 * released is invisible: the thread sits in Sleep(0) at 100% of a core, a
 * sampling profiler attributes every sample to ntdll, and NOTHING says which
 * address or which holder. Guitar Hero III deadlocks exactly this way during
 * its heap bring-up and presented as "all threads idle in ntdll" while pinning
 * a core -- two facts that only make sense together once the lock is named.
 *
 * Small fixed table, linear scan: contention here is rare by construction (a
 * guest spinlock section is a few instructions), and a miss just means the
 * report says "unknown" rather than being wrong. */
#define SPIN_OWNER_MAX 64u
static struct alignas(64) { uint32_t ea; unsigned long tid; } s_spin_owner[SPIN_OWNER_MAX];

static inline uint32_t spin_owner_idx(uint32_t ea)
{
    return (ea * 2654435761u) >> 26;
}
/* Cache the host tid per thread so the hot spinlock paths pay a TLS load and
 * not a syscall/slow-call frame; first-touch lookup is outlined. */
static thread_local DWORD s_spin_tid = 0;
LWM_NOINLINE static void spin_note_acquire_slow(uint32_t ea)
{
    const DWORD tid = GetCurrentThreadId();
    s_spin_tid = tid;
    const uint32_t idx = spin_owner_idx(ea);
    __atomic_store_n(&s_spin_owner[idx].ea, ea, __ATOMIC_RELAXED);
    __atomic_store_n(&s_spin_owner[idx].tid, (unsigned long)tid, __ATOMIC_RELAXED);
}
static inline void spin_note_acquire(uint32_t ea)
{
    const DWORD tid = s_spin_tid;
    if (__builtin_expect(tid == 0, 0)) {
        spin_note_acquire_slow(ea);
        return;
    }
    const uint32_t idx = spin_owner_idx(ea);
    __atomic_store_n(&s_spin_owner[idx].ea, ea, __ATOMIC_RELAXED);
    __atomic_store_n(&s_spin_owner[idx].tid, (unsigned long)tid, __ATOMIC_RELAXED);
}
static inline void spin_note_release(uint32_t ea)
{
    const uint32_t idx = spin_owner_idx(ea);
    if (__atomic_load_n(&s_spin_owner[idx].ea, __ATOMIC_RELAXED) == ea) {
        __atomic_store_n(&s_spin_owner[idx].ea, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&s_spin_owner[idx].tid, 0ul, __ATOMIC_RELAXED);
    }
}
static unsigned long spin_owner_of(uint32_t ea)
{
    const uint32_t idx = spin_owner_idx(ea);
    return (__atomic_load_n(&s_spin_owner[idx].ea, __ATOMIC_RELAXED) == ea)
         ? __atomic_load_n(&s_spin_owner[idx].tid, __ATOMIC_RELAXED) : 0ul;
}

static void sys_spinlock_lock(ppu_context* ctx)
{
    uint32_t ea = (uint32_t)ctx->gpr[3];
    if (!ea) return;
    /* ponytail: spin briefly, then hand the core back. On real hardware the
     * holder runs to completion in a few instructions; here it is a host thread
     * the OS can deschedule mid-section, so busy-waiting a whole quantum is the
     * wrong trade. Swap in a futex if a title ever shows real contention here. */
    for (unsigned n = 0; !spin_try(ea); n++) {
        if (n < 64) YieldProcessor();
        else        Sleep(0);
        /* Report once per stuck lock, well past any legitimate section. */
        if (n == 200000) {
            unsigned long owner = spin_owner_of(ea);
            unsigned long me    = GetCurrentThreadId();
            static int reported = 0;
            if ((reported < 8 && reported++ < 8))
                fprintf(stderr,
                        "[spinlock] STUCK on 0x%08X after 200k spins: guest lr=0x%08X, "
                        "held by tid %lu, this is tid %lu%s\n",
                        ea, (uint32_t)ctx->lr, owner, me,
                        (owner && owner == me)
                          ? "  <== SELF-DEADLOCK: this thread already holds it"
                          : (owner ? "" : "  (holder unknown -- released without us seeing it?)"));
        }
    }
    spin_note_acquire(ea);
}

static void sys_spinlock_trylock(ppu_context* ctx)
{
    uint32_t ea = (uint32_t)ctx->gpr[3];
    int got = (ea && spin_try(ea));
    ctx->gpr[3] = got
                ? 0                                            /* CELL_OK */
                : (uint64_t)(int64_t)(int32_t)0x8001000Au;     /* EBUSY   */
    if (got) spin_note_acquire(ea);
}

static void sys_spinlock_unlock(ppu_context* ctx)
{
    uint32_t ea = (uint32_t)ctx->gpr[3];
    if (!ea) return;
    spin_note_release(ea);
    /* Release store synchronizes-with waiter's acquire XCHG without paying a full locked RMW on unlock. */
    __atomic_store_n(spin_word(ea), 0, __ATOMIC_RELEASE);
}

extern "C" void ppu_sysprx_register(void)
{
    lwm_cfg_ensure();
    ps3_hle_register_ctx(0x15BAE46Bu, "_cellGcmInitBody", hle_cellGcmInitBody);
    ps3_hle_register_ctx(0xEBE5F72Fu, "_sys_spu_image_import", hle_sys_spu_image_import);

    /* PS3_NET_ONLINE: real host sockets (libs/network/sysNet.c). Registered
     * first because the first registration of a NID wins, so these shadow the
     * offline model below; without the variable nothing changes. */
    if (getenv("PS3_NET_ONLINE")) ps3_net_host_register(gcm_guest_alloc);
    /* sys_net offline model (NIDs from PSL1GHT libnet exports). Covers every
     * sys_net NID LBP imports so none fall to the unresolved-NID default. */
    ps3_hle_register_ctx(0x6005CDE1u, "_sys_net_errno_loc",     hle_net_errno_loc);
    ps3_hle_register_ctx(0x1F953B9Fu, "sys_net_bnet_recvfrom",  hle_net_wouldblock);
    ps3_hle_register_ctx(0xFBA04F37u, "sys_net_bnet_recv",      hle_net_wouldblock);
    ps3_hle_register_ctx(0xC9D09C34u, "sys_net_bnet_recvmsg",   hle_net_wouldblock);
    ps3_hle_register_ctx(0x051EE3EEu, "sys_net_bnet_poll",      hle_net_poll);
    ps3_hle_register_ctx(0x3F09E20Au, "sys_net_bnet_select",    hle_net_select);
    ps3_hle_register_ctx(0x139A9E9Bu, "netInitializeNetworkEx", hle_net_zero);   /* lib init ok */
    ps3_hle_register_ctx(0x9C056962u, "netSocket",              hle_net_socket);
    ps3_hle_register_ctx(0xB0A59804u, "netBind",                hle_net_zero);
    ps3_hle_register_ctx(0x88F03575u, "netSetSockOpt",          hle_net_zero);
    ps3_hle_register_ctx(0x9647570Bu, "netSendTo",              hle_net_sendto);
    ps3_hle_register_ctx(0x6DB6E8CDu, "netClose",               hle_net_zero);
    ps3_hle_register_ctx(0x71F4C717u, "netGetHostByName",       hle_net_zero);   /* NULL: DNS down */
    ps3_hle_register_ctx(0xB68D5625u, "netFinalizeNetwork",     hle_net_zero);
    ps3_hle_register_ctx(0xFDB8F926u, "netFreethreadContext",   hle_net_zero);
    /* Route the GCM command-buffer-full callback (invoked indirectly via the
     * context OPD) into cellGcm_fifo_recycle so the FIFO ring recycles on wrap. */
    ppu_register_function(GCM_FIFO_CALLBACK_SENTINEL_EA, hle_gcm_callback);
    ps3_hle_register_ctx(ps3_compute_nid("sys_initialize_tls"),       "sys_initialize_tls",       sys_initialize_tls);
    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_time_get_system_time"), "sys_time_get_system_time", sys_time_get_system_time);
    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_process_is_stack"),     "sys_process_is_stack",     sys_process_is_stack);
    /* Atexit registration: nothing to do at boot, just succeed. */
    ps3_hle_register_ctx_leaf(ps3_compute_nid("_sys_process_atexitspawn"), "_sys_process_atexitspawn", crt_ok);
    ps3_hle_register_ctx_leaf(ps3_compute_nid("_sys_process_at_Exitspawn"),"_sys_process_at_Exitspawn",crt_ok);

    /* Lightweight mutex family (guards global/singleton init in the CRT). */
    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_lwmutex_create"),  "sys_lwmutex_create",  sys_lwmutex_create);
    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_lwmutex_destroy"), "sys_lwmutex_destroy", sys_lwmutex_destroy_counted);
    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_lwmutex_lock"),    "sys_lwmutex_lock",    hle_sys_lwmutex_lock_fast);
    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_lwmutex_unlock"),  "sys_lwmutex_unlock",  hle_sys_lwmutex_unlock_fast);
    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_lwmutex_trylock"), "sys_lwmutex_trylock", sys_lwmutex_trylock);

    /* Spinlocks. One guest word each, no kernel object; see the block above. */
    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_spinlock_initialize"), "sys_spinlock_initialize", sys_spinlock_initialize);
    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_spinlock_lock"),       "sys_spinlock_lock",       sys_spinlock_lock);
    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_spinlock_trylock"),    "sys_spinlock_trylock",    sys_spinlock_trylock);
    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_spinlock_unlock"),     "sys_spinlock_unlock",     sys_spinlock_unlock);

    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_lwcond_create"),     "sys_lwcond_create",     sys_lwcond_create);
    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_lwcond_destroy"),    "sys_lwcond_destroy",    sys_lwcond_destroy);
    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_lwcond_signal"),     "sys_lwcond_signal",     sys_lwcond_signal);
    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_lwcond_signal_all"), "sys_lwcond_signal_all", sys_lwcond_signal_all);
    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_lwcond_signal_to"),  "sys_lwcond_signal_to",  sys_lwcond_signal_to);
    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_lwcond_wait"),       "sys_lwcond_wait",       sys_lwcond_wait);

    /* Thread id + memory manager (high-frequency boot imports). The flat VM
     * means map/unmap/free are no-ops: the memory already exists everywhere. */
    ps3_hle_register_ctx_leaf(ps3_compute_nid("sys_ppu_thread_get_id"),      "sys_ppu_thread_get_id",      sys_ppu_thread_get_id);
    ps3_hle_register_ctx(ps3_compute_nid("sys_ppu_thread_create"),      "sys_ppu_thread_create",      hle_ppu_thread_create);
    ps3_hle_register_ctx(ps3_compute_nid("sys_ppu_thread_exit"),        "sys_ppu_thread_exit",        hle_ppu_thread_exit);
    ps3_hle_register_ctx(ps3_compute_nid("sys_mmapper_allocate_memory"), "sys_mmapper_allocate_memory", sys_mmapper_allocate_memory);
    ps3_hle_register_ctx(ps3_compute_nid("sys_mmapper_allocate_memory_from_container"), "sys_mmapper_allocate_memory_from_container", sys_mmapper_allocate_memory_from_container);
    ps3_hle_register_ctx(ps3_compute_nid("sys_mmapper_map_memory"),     "sys_mmapper_map_memory",     crt_ok);
    ps3_hle_register_ctx(ps3_compute_nid("sys_mmapper_unmap_memory"),   "sys_mmapper_unmap_memory",   crt_ok);
    ps3_hle_register_ctx(ps3_compute_nid("sys_mmapper_free_memory"),    "sys_mmapper_free_memory",    crt_ok);
}
