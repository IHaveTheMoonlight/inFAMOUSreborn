/*
 * ps3recomp - cellGcmSys HLE module implementation
 *
 * Manages RSX initialization, display buffer registration, flip control,
 * command buffer control, tile/zcull configuration, IO memory mapping,
 * report/label areas, and address-to-offset translation.
 *
 * Actual rendering is handled elsewhere -- this module just tracks state.
 */

#include "rsx_live_draw.h"
#include "rsx_draw_engine.h"
#include "cellGcmSys.h"
#include "../../runtime/platform/win32_compat.h"
#include "../../runtime/ppu/ppu_memory.h"   /* vm_write32 (translate + byte-swap, OOB-safe) */
#include "../../runtime/memory/vm.h"    /* VM_HLE_INJECT_BASE */
#include "rsx_commands.h"                    /* rsx_state, rsx_process_command_buffer */
#include "../../include/ps3emu/guest_call.h" /* g_ps3_guest_caller for direct handler dispatch */
#include "../../include/ps3emu/hz_stats.h"   /* v225A guest frame cadence for [SPIKE] */
#include "ps3emu/blood_hybrid.h"

/* Guest EA of the GCM context (begin/end/current/callback) the title writes its
 * command stream into; recorded by cellGcmSetupContext, drained by the RSX. */
static u32 s_gcm_context_ea = 0;
#include <stdio.h>
#include <string.h>
#include <time.h>   /* v50 semaphore acquire timeout */
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#include <arm_neon.h>
#define GCM_TC_NEON 1
#elif (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX2__)   /* v242B: AVX2 builds (SSE4.1 fallback below for PORT_CPU_COMPAT) */
#include <immintrin.h>   /* v221C TC_VEC */
#define GCM_TC_VEC_X86 1
#define GCM_TC_SSE41_X86 1
#elif (defined(_M_X64) || defined(__x86_64__)) && defined(__SSE4_1__)
#include <smmintrin.h>
#define GCM_TC_SSE41_X86 1
#elif defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#define GCM_TC_SSE2_X86 1
#endif
#if defined(GCM_TC_NEON) || defined(GCM_TC_SSE41_X86) || defined(GCM_TC_SSE2_X86)
#define GCM_TC_VECTOR 1
#endif
#if defined(__GNUC__) || defined(__clang__)
#define GCM_PREFETCH_R(ptr) __builtin_prefetch((ptr), 0, 1)
#define GCM_FORCEINLINE     __attribute__((always_inline)) inline
#define GCM_NOINLINE        __attribute__((noinline))
#define GCM_COLD            __attribute__((cold))
#define GCM_MAYBE_UNUSED    __attribute__((unused))
#define GCM_RESTRICT        __restrict__
#define GCM_ATOMIC_LOAD_RELX_U32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#define GCM_ATOMIC_LOAD_ACQ_U32(p)     __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define GCM_ATOMIC_STORE_REL_U32(p, v) __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#define GCM_ATOMIC_LOAD_ACQ_PTR(p)     __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define GCM_FENCE_ACQ()                __atomic_thread_fence(__ATOMIC_ACQUIRE)
#define GCM_FENCE_REL()                __atomic_thread_fence(__ATOMIC_RELEASE)
#else
#define GCM_PREFETCH_R(ptr) ((void)0)
#define GCM_FORCEINLINE     __forceinline
#define GCM_NOINLINE        __declspec(noinline)
#define GCM_COLD
#define GCM_MAYBE_UNUSED
#define GCM_RESTRICT        __restrict
static inline u32 gcm_msvc_load_acq_u32(volatile u32* p) { u32 v = *p; _ReadBarrier(); return v; }
static inline void gcm_msvc_store_rel_u32(volatile u32* p, u32 v) { _WriteBarrier(); *p = v; }
#define GCM_ATOMIC_LOAD_RELX_U32(p)    (*(p))
#define GCM_ATOMIC_LOAD_ACQ_U32(p)     gcm_msvc_load_acq_u32(p)
#define GCM_ATOMIC_STORE_REL_U32(p, v) gcm_msvc_store_rel_u32((p), (v))
#define GCM_ATOMIC_LOAD_ACQ_PTR(p)     (*(p))
#define GCM_FENCE_ACQ()                _ReadWriteBarrier()
#define GCM_FENCE_REL()                _ReadWriteBarrier()
#endif
#if defined(_MSC_VER)
#define GCM_CACHELINE_ALIGN __declspec(align(64))
#elif defined(__GNUC__) || defined(__clang__)
#define GCM_CACHELINE_ALIGN __attribute__((aligned(64)))
#else
#define GCM_CACHELINE_ALIGN
#endif
#if defined(__GNUC__) || defined(__clang__)
#define GCM_ATOMIC_LOAD_RELX_I64(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#define GCM_ATOMIC_LOAD_ACQ_I64(p)     __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define GCM_ATOMIC_STORE_RELX_I64(p, v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#define GCM_ATOMIC_STORE_REL_I64(p, v)  __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#define GCM_ATOMIC_ADD_RELX_U64(p, v)  __atomic_fetch_add((p), (v), __ATOMIC_RELAXED)
#define GCM_ATOMIC_XCHG_RELX_U64(p, v) __atomic_exchange_n((p), (v), __ATOMIC_RELAXED)
#else
#define GCM_ATOMIC_LOAD_RELX_I64(p)    (*(p))
#define GCM_ATOMIC_LOAD_ACQ_I64(p)     (*(p))
#define GCM_ATOMIC_STORE_RELX_I64(p, v) (*(p) = (v))
#define GCM_ATOMIC_STORE_REL_I64(p, v)  (*(p) = (v))
#define GCM_ATOMIC_ADD_RELX_U64(p, v)  InterlockedExchangeAdd64((volatile LONG64*)(p), (LONGLONG)(v))
#define GCM_ATOMIC_XCHG_RELX_U64(p, v) InterlockedExchange64((volatile LONG64*)(p), (LONGLONG)(v))
#endif
#if (defined(GCM_TC_SSE41_X86) || defined(GCM_TC_SSE2_X86) || defined(GCM_TC_NEON)) && (defined(__GNUC__) || defined(__clang__))
/* __builtin_prefetch is a T0 prefetch (locality 3) and also compiles inside
 * GCM_WALK_TARGET functions under -mavx2, where _mm_prefetch's always_inline
 * target check rejects the no-avx target attribute on some GCC versions. */
#define GCM_PREFETCH_T0(ptr) __builtin_prefetch((ptr), 0, 3)
#elif defined(GCM_TC_SSE41_X86) || defined(GCM_TC_SSE2_X86)
#define GCM_PREFETCH_T0(ptr) _mm_prefetch((const char*)(ptr), _MM_HINT_T0)
#else
#define GCM_PREFETCH_T0(ptr) GCM_PREFETCH_R(ptr)
#endif

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

static inline u32 gcm_read_be32_direct(const u8* p)
{
    u32 raw;
    memcpy(&raw, p, sizeof(raw));
    return ps3_bswap32(raw);
}

/* ---------------------------------------------------------------------------
 * Timestamp helpers (same pattern as sys_timer)
 * -----------------------------------------------------------------------*/

#ifdef _WIN32
static LARGE_INTEGER s_qpc_freq;
static int           s_qpc_init = 0;

static void ensure_qpc_init(void)
{
    if (!s_qpc_init) {
        QueryPerformanceFrequency(&s_qpc_freq);
        s_qpc_init = 1;
    }
}

static GCM_NOINLINE u64 get_timestamp_ns(void)
{
    LARGE_INTEGER now;
    ensure_qpc_init();
    QueryPerformanceCounter(&now);
    /* Convert to nanoseconds: (count * 1e9) / freq */
    return (u64)((double)now.QuadPart * 1000000000.0 / (double)s_qpc_freq.QuadPart);
}
#else
/* Outlined so the timespec/stack-canary frame lives in one helper instead of
 * being duplicated into every report/flip/timestamp caller. */
static GCM_NOINLINE u64 get_timestamp_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (u64)ts.tv_sec * 1000000000ULL + (u64)ts.tv_nsec;
}
#endif

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

static int  s_gcm_initialized = 0;
static u32  s_flip_mode   = CELL_GCM_DISPLAY_VSYNC;
static u32  s_flip_status = CELL_GCM_FLIP_STATUS_DONE;

/* Count of guest flip requests (SetFlipCommand / SetPrepareFlip). The present
 * loop uses this as the frame boundary: presenting only when a flip arrived
 * keeps partially-drained frames off screen (the ticker otherwise presents on
 * a fixed 16ms clock, and a drain that catches the guest mid-frame -- e.g.
 * while it's blocked in the FIFO-wrap recycle callback -- would show a
 * clear+few-draws frame as a visible flicker). */
static volatile u32 s_flip_request_count = 0;

u32 cellGcm_flip_request_count(void)
{
    return s_flip_request_count;
}
static u32  s_debug_level = CELL_GCM_DEBUG_LEVEL0;

/* Cached diagnostic/environment knobs consulted on hot FIFO / flip / label
 * paths. Each entry used to call getenv() per poll or per flip; capture them
 * once into a single bitmask instead. The top bit marks "initialized" so the
 * common case is one atomic load + test. */
enum {
    GCM_DIAG_FLIP_DBG        = 1u << 0,
    GCM_DIAG_YDKJ_FIX        = 1u << 1,
    GCM_DIAG_RECDBG          = 1u << 2,
    GCM_DIAG_FLIPCOUNT       = 1u << 3,
    GCM_DIAG_FRAME_DRAWS     = 1u << 4,
    GCM_DIAG_FLIPCB_ONTICK   = 1u << 5,
    GCM_DIAG_FLIP_ORDERED    = 1u << 6,
    GCM_DIAG_FLIP_NEEDS_FIFO = 1u << 7,
    GCM_DIAG_A2O_DBG         = 1u << 8,
    GCM_DIAG_A2O_FAILDBG     = 1u << 9,
    GCM_DIAG_FIFO_KICK       = 1u << 10,
    GCM_DIAG_BLINKDBG        = 1u << 11,
    GCM_DIAG_INIT            = 1u << 31
};
static volatile u32 s_gcm_diag_mask = 0;
static int s_a2o_dbg_cap = 0;
static GCM_NOINLINE u32 gcm_diag_mask_init(void)
{
    u32 m = GCM_DIAG_INIT;
    if (getenv("FLIP_DBG"))          m |= GCM_DIAG_FLIP_DBG;
    if (getenv("YDKJ_HANDLERFIX"))   m |= GCM_DIAG_YDKJ_FIX;
    if (getenv("GCM_RECDBG"))        m |= GCM_DIAG_RECDBG;
    if (getenv("GCM_FLIPCOUNT"))     m |= GCM_DIAG_FLIPCOUNT;
    if (getenv("FRAME_DRAWS"))       m |= GCM_DIAG_FRAME_DRAWS;
    if (getenv("GCM_FLIPCB_ONTICK")) m |= GCM_DIAG_FLIPCB_ONTICK;
    { const char* e = getenv("GCM_FLIP_ORDERED");
      if (!(e && *e == '0')) m |= GCM_DIAG_FLIP_ORDERED; }
    { const char* e = getenv("GCM_FLIP_NEEDS_FIFO");
      if (e && atoi(e) != 0) m |= GCM_DIAG_FLIP_NEEDS_FIFO; }
    { const char* e = getenv("A2O_DBG");
      if (e) { const int c = atoi(e); if (c > 0) { s_a2o_dbg_cap = c; m |= GCM_DIAG_A2O_DBG; } } }
    if (getenv("A2O_FAILDBG"))       m |= GCM_DIAG_A2O_FAILDBG;
    { const char* e = getenv("GCM_FIFO_KICK");
      if (!(e && *e == '0')) m |= GCM_DIAG_FIFO_KICK; }
    if (getenv("CELLMARK_BLINKDBG")) m |= GCM_DIAG_BLINKDBG;
    GCM_ATOMIC_STORE_REL_U32(&s_gcm_diag_mask, m);
    return m;
}
static GCM_FORCEINLINE u32 gcm_diag_mask(void)
{
    const u32 m = GCM_ATOMIC_LOAD_ACQ_U32(&s_gcm_diag_mask);
    if (__builtin_expect(!(m & GCM_DIAG_INIT), 0)) return gcm_diag_mask_init();
    return m;
}

/* Display buffers */
static CellGcmDisplayInfo s_display_buffers[CELL_GCM_MAX_DISPLAY_BUFFER_NUM];
static int s_display_buffer_set[CELL_GCM_MAX_DISPLAY_BUFFER_NUM];
/* Bit i mirrors s_display_buffer_set[i]; lets the per-draw display query
 * iterate only registered buffers instead of probing all eight slots. */
static u32 s_display_buffer_mask = 0;
static u32 s_current_display_buffer_id = 0;
/* Set by the flip (guest thread, at a get==put frame boundary); consumed by
 * the ticker, which presents the accumulated batch BEFORE draining further --
 * presenting on a raw flip-count change raced the drain and showed empty or
 * mixed batches (wave: black flashes, layout flicker). */
static GCM_CACHELINE_ALIGN volatile int s_flip_pending = 0;
/* A flip _cellGcmSetFlipCommand queued in the FIFO: | bufferId, bit 8 = ours. */
#define GCM_FLIP_MARKER 0xFEAD0100u
#define GCM_FLIP_NOTE 0xFEAE0100u     /* v62: see gcm_flip_note_into_fifo */
volatile u32 g_gcm_fifo_flip_off = 0;
/* ponytail: fixed headroom, far above one frame's commands (Simpsons ~10 KB);
 * derive it from the observed per-frame volume if a title outgrows it. */
#define GCM_FLIP_WRAP_BYTES 0x40000u

int cellGcm_take_flip_pending(void)
{
    int v = s_flip_pending;
    s_flip_pending = 0;
    return v;
}


/* Configuration */
static GCM_CACHELINE_ALIGN CellGcmConfig s_config;
/* Offset pages (1MB) known to be LOCAL-memory-derived (set by
 * cellGcmAddressToOffset when the guest converts a localAddress-range EA). */
static u8 s_local_offset_page[4096];

/* Command buffer control */
static CellGcmControl s_control;

/* Offset table storage
 *
 * set_offset_table/clear_offset_table keep these two host arrays in step with
 * the IO mappings, and that part was always fine. What was not: the tables
 * cellGcmGetOffsetTable hands out are indexed BY THE GUEST --
 * ioAddress[ea >> 20] and eaAddress[io >> 20] -- and it handed over 64-bit host
 * pointers through a struct whose guest form is two 4-byte fields, so the title
 * got two truncated addresses pointing at nothing it could read.
 *
 * The guest-visible copy lives in the reserved GCM window alongside the label
 * and control blocks, published on each call. 4096 pages covers the 4 GiB
 * address space at 1 MiB granularity, 8 KiB a side, and this is not a hot path.
 * 0xFFFF means "not mapped", as it does in the host tables. */
/* Default home for the HLE-visible GCM window; a port overrides it before
 * running guest code when its title claims this address range. */
uint32_t ppu_hle_inject_base = 0x20000000u;

static u16 s_io_address_table[65536];
static u16 s_ea_address_table[65536];
/* Guest-window mirror of the offset tables; republished only when a mapping
 * actually changes (cellGcmGetOffsetTable used to rewrite all 8192 entries on
 * every call). */
static int s_offset_table_pub_dirty = 1;

#define GCM_OFFSET_TABLE_PAGES   4096u                 /* 4 GiB / 1 MiB       */
#define GCM_OFFSET_TABLE_IO_ADDR (VM_HLE_INJECT_BASE + 0x3000u)           /* ea >> 20  -> io>>20 */
#define GCM_OFFSET_TABLE_EA_ADDR (VM_HLE_INJECT_BASE + 0x5000u)           /* io >> 20  -> ea>>20 */

/* Local memory bump allocator */
static u32 s_local_mem_allocated = 0;  /* next free offset in local memory */

/* IO memory mapping table */
typedef struct IoMapping {
    u32 ea;         /* effective address in main memory */
    u32 io;         /* IO offset (RSX-visible) */
    u32 size;       /* size of mapping */
    int active;     /* 1 if this slot is in use */
} IoMapping;

static IoMapping s_io_mappings[CELL_GCM_MAX_IO_MAPPINGS];
static int s_io_mapping_count = 0;
volatile u32 g_gcm_iomap_gen = 1;   /* Wave 23: bumped on every IO map change so DRW/FP caches skip pointer re-verification */

/* Callback handlers — these are GUEST OPD addresses passed by the
 * recompiled game, not host function pointers. Stored as uint32_t and
 * invoked through g_ps3_guest_caller (see ps3emu/guest_call.h). */

/* Handler mask exported for the RSX event delivery path. Bit layout matches
 * the RPCS3 SYS_RSX_EVENT enum (vblank=0x02, flip=0x04, user_cmd=0x80).
 * The runner's vblank tick reads this to decide which events to send to
 * the libgcm interrupt thread. Updated by Set*Handler below.
 *
 * If g_gcm_driver_info_ea is non-zero, the mask is also written to
 * driver_info + 0x12C0 so the game's own libgcm interrupt path can read it
 * directly from guest memory. The runner sets g_gcm_driver_info_ea during
 * RSX context allocation. */
uint32_t g_gcm_handler_mask = 0;
uint32_t g_gcm_driver_info_ea = 0;

static u32 s_flip_handler_opd     = 0;

/* GCM_FLIPCB_ONTICK=1: fire the guest flip handler only when the flip
 * completes (cellGcmTickFlip), not also when it is requested. */
static GCM_FORCEINLINE int gcm_flipcb_on_tick_only(void)
{
    return (gcm_diag_mask() & GCM_DIAG_FLIPCB_ONTICK) ? 1 : 0;
}

static u32 s_vblank_handler_opd   = 0;
static u32 s_user_handler_opd     = 0;
static u32 s_second_v_handler_opd = 0;
/* YDKJ_HANDLERFIX: the handler OPD's code word (*(opd)) gets clobbered to 0 by a
 * mislifted store, so g_ps3_guest_caller reads code=0 -> "not registered" and the
 * game's per-flip/vblank callback never fires -> render/advance loop stalls. We
 * capture the code at Set*Handler time (OPD still valid) and restore the OPD word
 * before each invocation if it's been clobbered. */
extern u32 vm_read32(unsigned int);
static u32 s_flip_handler_code    = 0;
static u32 s_vblank_handler_code  = 0;
static void ydkj_restore_handler_opd(u32 opd, u32 code) {
    if (!(gcm_diag_mask() & GCM_DIAG_YDKJ_FIX) || !opd || !code) return;
    extern u8* vm_base; if (!vm_base) return;
    if (vm_read32(opd) == 0) {
        u8* p = vm_base + opd; p[0]=(u8)(code>>24); p[1]=(u8)(code>>16); p[2]=(u8)(code>>8); p[3]=(u8)code;
        static int _n=0; if((_n < 6 && _n++ < 6)) fprintf(stderr,"[HANDLERFIX] restored clobbered OPD 0x%08X code=0x%08X\n",opd,code);
    }
}
static void gcm_update_handler_mask(void)
{
    uint32_t m = 0;
    if (s_vblank_handler_opd) m |= 0x02;
    if (s_flip_handler_opd)   m |= 0x04;
    if (s_user_handler_opd)   m |= 0x80;
    g_gcm_handler_mask = m;
    if (g_gcm_driver_info_ea)
        vm_write32(g_gcm_driver_info_ea + 0x12C0, m);
}

/* Legacy host-typed slots kept around for any caller still treating
 * these as host pointers. New code should use the _opd slots. */
static CellGcmFlipHandler    s_flip_handler    = NULL;
static CellGcmVBlankHandler  s_vblank_handler  = NULL;
static CellGcmUserHandler    s_user_handler    = NULL;
static CellGcmSecondVHandler s_second_v_handler = NULL;

/* Flip timing */
static u64 s_last_flip_time = 0;

/* VBlank counter (incremented on each flip as approximation) */
static u32 s_vblank_count = 0;

/* IO map reservation tracking */
static u32 s_io_map_reserved = 0;  /* bytes reserved for IO mapping */

/* Default FIFO mode */
static s32 s_default_fifo_mode = 0;

/* Graphics / queue handlers */
static CellGcmGraphicsHandler s_graphics_handler = NULL;
static CellGcmQueueHandler    s_queue_handler    = NULL;

/* Second V / VBlank frequency */
static u32 s_second_v_frequency = 0;
static u32 s_vblank_frequency   = 0;

/* User command */
#ifdef _WIN32
static volatile LONG s_user_command = 0;
#define GCM_USER_STORE(cmd) InterlockedExchange(&s_user_command, (LONG)(cmd))
/* Pair the pending marker with its cause so a later producer cannot
 * overwrite a cause already claimed by the callback pump. */
static volatile LONG64 s_user_pending = 0;
#define GCM_USER_PENDING_STORE(value) InterlockedExchange64(&s_user_pending, (LONG64)(value))
#define GCM_USER_PENDING_TAKE() ((u64)InterlockedExchange64(&s_user_pending, 0))
#else
#include <stdatomic.h>
static atomic_uint s_user_command = 0;
#define GCM_USER_STORE(cmd) atomic_store(&s_user_command, (cmd))
static _Atomic(u64) s_user_pending = 0;
#define GCM_USER_PENDING_STORE(value) atomic_store(&s_user_pending, (value))
#define GCM_USER_PENDING_TAKE() atomic_exchange(&s_user_pending, 0)
#endif

/* Tile configuration (up to 15 tiles, 8 commonly used) */
static CellGcmTileInfo s_tiles[CELL_GCM_MAX_TILE_COUNT];

/* Zcull configuration (8 zcull regions) */
static CellGcmZcullInfo s_zcull[CELL_GCM_MAX_ZCULL_COUNT];

/* Report data area (256 slots, each 16 bytes) */
static CellGcmReportData s_report_data[CELL_GCM_MAX_REPORT_COUNT];

/* Label area (256 labels, each u32). Labels live in GUEST memory so the
 * recompiled game can poll them via vm_read32; cellGcmGetLabelAddress returns a
 * guest address into this window (16-byte spaced as on hardware). A host array
 * pointer would be read as a guest offset and land out of bounds. */
#define GCM_LABEL_GUEST_BASE  (VM_HLE_INJECT_BASE + 0x0000u)
#define GCM_LABEL_STRIDE      0x10u
static u32 s_labels[CELL_GCM_MAX_LABEL_COUNT];

/* GCM control register (put/get/ref). This MUST live in guest memory: the title
 * takes the pointer from cellGcmGetControlRegister, writes `put` when it kicks
 * the FIFO, and spins reading `get`/`ref` to know the RSX has caught up. A host
 * pointer would be read through vm_base as a guest address and never update, so
 * every FIFO-space / cellGcmFinish wait would hang. Placed just past the 256
 * label slots (0x03000000..0x03001000). Fields are big-endian (vm_write32). */
#define GCM_CONTROL_GUEST_ADDR (VM_HLE_INJECT_BASE + 0x2000u)

/* Synthetic guest code EA for the FIFO command-buffer-full callback. The title's
 * inline gcmReserve calls context->callback(context, count) when `current` nears
 * `end`; we point the context's callback OPD at this EA and register it in the
 * PPU function table (ppu_sysprx.cpp: hle_gcm_callback) so the indirect call
 * routes back into cellGcm_fifo_recycle(). Lives in the injected control page,
 * never real guest code. MUST match GCM_FIFO_CALLBACK_SENTINEL_EA there. */
#define GCM_FIFO_CALLBACK_SENTINEL_EA (VM_HLE_INJECT_BASE + 0x2F00u)

/* EA the ticker's RSX drain has consumed up to. Exposed so the wrap callback can
 * wait for the RSX to catch up before recycling the ring (else the frame's
 * just-written commands are lost). Updated in cellGcm_rsx_process_fifo. */
volatile u32 g_gcm_fifo_drained_ea = 0;

/* The guest variable cellGcmInit's ctx_out pointed at -- the title's own
 * gCellGcmCurrentContext. A title that switches to a command buffer of its own
 * does it by repointing this, and until something reads it back the runtime has
 * no way to notice. GCM_CTXDBG=1 reports it. */
static u32 s_gcm_ctx_out_ea = 0;

/* Set by cellGcm_syscall_bringup: this run reaches RSX through the lv2 sys_rsx_*
 * syscalls (libs/video/sys_rsx.c) rather than through the HLE cellGcm* imports. */
static int s_gcm_syscall_mode = 0;

/* ---------------------------------------------------------------------------
 * Internal helpers
 * -----------------------------------------------------------------------*/

/* Populate the offset table entries for an IO mapping */
static void populate_offset_table(u32 ea, u32 io, u32 size)
{
    /*
     * The offset table uses 1MB pages (20-bit shift).
     * ioAddress[ea >> 20] = io >> 20   (EA -> IO offset)
     * eaAddress[io >> 20] = ea >> 20   (IO offset -> EA)
     */
    /* Round UP: a mapping is described by whole 1MB table entries, so a size
     * that is not a multiple of 1MB still needs its final partial page mapped.
     * Truncating dropped that page -- and dropped the mapping ENTIRELY for any
     * size below 1MB (pages == 0) -- after which cellGcmResolveOffset finds no
     * IO entry and falls back to VRAM, where the guest never wrote anything. */
    u32 pages = (size + 0xFFFFFu) >> 20;  /* number of 1MB pages, rounded up */
    u32 ea_page = ea >> 20;
    u32 io_page = io >> 20;

    for (u32 i = 0; i < pages && (ea_page + i) < 65536 && (io_page + i) < 65536; i++) {
        s_io_address_table[ea_page + i] = (u16)(io_page + i);
        s_ea_address_table[io_page + i] = (u16)(ea_page + i);
    }
    if (pages) s_offset_table_pub_dirty = 1;
}

/* Clear offset table entries for an IO mapping */
static void clear_offset_table(u32 ea, u32 io, u32 size)
{
    u32 pages = size >> 20;
    u32 ea_page = ea >> 20;
    u32 io_page = io >> 20;

    for (u32 i = 0; i < pages && (ea_page + i) < 65536 && (io_page + i) < 65536; i++) {
        s_io_address_table[ea_page + i] = 0xFFFF;
        s_ea_address_table[io_page + i] = 0xFFFF;
    }
    if (pages) s_offset_table_pub_dirty = 1;
}

/* Find an IO mapping by EA */
static IoMapping* find_mapping_by_ea(u32 ea)
{
    for (int i = 0; i < CELL_GCM_MAX_IO_MAPPINGS; i++) {
        if (s_io_mappings[i].active && s_io_mappings[i].ea == ea)
            return &s_io_mappings[i];
    }
    return NULL;
}

/* Find an IO mapping by IO offset */
static IoMapping* find_mapping_by_io(u32 io)
{
    for (int i = 0; i < CELL_GCM_MAX_IO_MAPPINGS; i++) {
        if (s_io_mappings[i].active && s_io_mappings[i].io == io)
            return &s_io_mappings[i];
    }
    return NULL;
}

/* Find a free IO mapping slot */
static IoMapping* find_free_mapping(void)
{
    for (int i = 0; i < CELL_GCM_MAX_IO_MAPPINGS; i++) {
        if (!s_io_mappings[i].active)
            return &s_io_mappings[i];
    }
    return NULL;
}

/* Valid tiled pitch sizes (power-of-two aligned, common RSX values) */
static const u32 s_valid_pitches[] = {
    0x0200, 0x0300, 0x0400, 0x0500, 0x0600, 0x0700, 0x0800,
    0x0A00, 0x0C00, 0x0D00, 0x0E00, 0x1000, 0x1400, 0x1800,
    0x1A00, 0x1C00, 0x2000, 0x2800, 0x3000, 0x3400, 0x3800,
    0x4000, 0x5000, 0x6000, 0x6800, 0x7000, 0x8000, 0xA000,
    0xC000, 0xD000, 0xE000, 0x10000
};
static const int s_valid_pitch_count = sizeof(s_valid_pitches) / sizeof(s_valid_pitches[0]);

/* ---------------------------------------------------------------------------
 * API implementations -- Initialization
 * -----------------------------------------------------------------------*/

/* Tentative definitions for FIFO walker & drain trackers (reset by cellGcmInit). */
static u32 s_fifo_getoff;
static u32 s_last_ring_off;
static u32 s_fifo_calloff;
static u32 s_last_pub_get;
static u32 s_last_drained_off;
static u32 s_last_tex_iogen;
static int s_fifo_burned;
static int s_fifo_stuck;
static u32 s_fifo_stuck_last;
static int s_title_overran;

static inline void GCM_PENDING_RESET_FOR_INIT(void);

/* NID: 0xB2E761D4 */
s32 cellGcmInit(u32 cmdSize, u32 ioSize, u32 ioAddress)
{
    printf("[cellGcmSys] Init(cmdSize=0x%X, ioSize=0x%X, ioAddr=0x%08X)\n",
           cmdSize, ioSize, ioAddress);

    if (s_gcm_initialized) {
        printf("[cellGcmSys] WARNING: already initialized\n");
        return CELL_GCM_ERROR_FAILURE;
    }

    memset(s_display_buffers, 0, sizeof(s_display_buffers));
    memset(s_display_buffer_set, 0, sizeof(s_display_buffer_set));
    s_display_buffer_mask = 0;
    memset(&s_config, 0, sizeof(s_config));
    memset(&s_control, 0, sizeof(s_control));
    memset(s_io_mappings, 0, sizeof(s_io_mappings));
    memset(s_tiles, 0, sizeof(s_tiles));
    memset(s_zcull, 0, sizeof(s_zcull));
    memset(s_report_data, 0, sizeof(s_report_data));
    memset(s_labels, 0, sizeof(s_labels));
    memset(s_io_address_table, 0xFF, sizeof(s_io_address_table));
    memset(s_ea_address_table, 0xFF, sizeof(s_ea_address_table));
    s_offset_table_pub_dirty = 1;

    /*
     * Populate a plausible configuration.
     * In a real implementation these would reflect actual allocated memory.
     */
    s_config.localAddress    = 0xC0000000;  /* typical RSX local mem base */
    s_config.localSize       = 256 * 1024 * 1024;  /* 256 MB */
    s_config.ioAddress       = ioAddress;
    s_config.ioSize          = ioSize;
    s_config.memoryFrequency = 650000000;   /* 650 MHz */
    s_config.coreFrequency   = 500000000;   /* 500 MHz */

    s_local_mem_allocated = 0;
    s_io_mapping_count = 0;
    /* Unmapped = 0xFFFF. The tables are static (zero-initialized), so without
     * this every unmapped EA page silently aliased io page 0 (and vice versa),
     * producing plausible-but-wrong offsets instead of a translation failure. */
    memset(s_io_address_table, 0xFF, sizeof(s_io_address_table));
    memset(s_ea_address_table, 0xFF, sizeof(s_ea_address_table));
    s_offset_table_pub_dirty = 1;
    s_current_display_buffer_id = 0;
    s_flip_handler = NULL;
    s_vblank_handler = NULL;
    s_user_handler = NULL;
    s_second_v_handler = NULL;
    s_last_flip_time = get_timestamp_ns();
    s_flip_status = CELL_GCM_FLIP_STATUS_DONE;
    s_flip_mode = CELL_GCM_DISPLAY_VSYNC;
    s_debug_level = CELL_GCM_DEBUG_LEVEL0;
    s_vblank_count = 0;
    s_io_map_reserved = 0;
    s_default_fifo_mode = 0;
    s_graphics_handler = NULL;
    s_queue_handler = NULL;
    s_second_v_frequency = 0;
    s_vblank_frequency = 0;
    GCM_USER_STORE(0);
    GCM_USER_PENDING_STORE(0);
    GCM_PENDING_RESET_FOR_INIT();
    (void)gcm_diag_mask();   /* publish cached diagnostic flags before hot paths */

    /* Set up the initial IO mapping for the command buffer region */
    if (ioAddress != 0 && ioSize > 0) {
        populate_offset_table(ioAddress, 0, ioSize);

        s_io_mappings[0].ea     = ioAddress;
        s_io_mappings[0].io     = 0;
        s_io_mappings[0].size   = ioSize;
        s_io_mappings[0].active = 1;
        s_io_mapping_count = 1;
    }
    g_gcm_iomap_gen++;

    /* Zero the guest-visible control register (put/get/ref). */
    vm_write32(GCM_CONTROL_GUEST_ADDR + 0, 0);
    vm_write32(GCM_CONTROL_GUEST_ADDR + 4, 0);
    vm_write32(GCM_CONTROL_GUEST_ADDR + 8, 0);
    s_fifo_getoff = 0;
    s_last_ring_off = 0;
    s_fifo_calloff = 0;
    s_last_pub_get = 0;
    s_last_drained_off = 0xFFFFFFFFu;
    s_last_tex_iogen = 0;
    s_fifo_burned = 0;
    s_fifo_stuck = 0;
    s_fifo_stuck_last = 0xFFFFFFFFu;
    s_title_overran = 0;

    /* Watch SPU DMA for pushbuffers. A title that builds its command stream on
     * an SPU never tells libgcm where that stream is, so the write is the only
     * evidence of it -- see gcm_note_spu_put. Costs one NULL check per SPU DMA
     * for titles that do not. */
    { extern void (*g_spu_put_hook)(u32 ea, u32 size);
      void gcm_note_spu_put(u32 ea, u32 size);       /* defined with the walker */
      void gcm_forget_spu_blocks(void);
      gcm_forget_spu_blocks();
      g_spu_put_hook = gcm_note_spu_put; }

    s_gcm_initialized = 1;
    return CELL_OK;
}

/* Reusable _cellGcmInitBody core (NID 0x15BAE46B). See cellGcmSys.h for why the
 * guest vm is injected as callbacks. The CellGcmContextData layout here is the
 * one proven in the shipping Simpsons port (begin@0/end@4/current@8/callback@C);
 * getting it wrong makes the game read `current` as the callback OPD and stall
 * in cellGcmFlush. The command buffer is the start of the game's IO region. */
u32 cellGcmSetupContext(u32 ctx_out_addr, u32 cmdSize, u32 ioSize, u32 ioAddress,
                        CellGcmGuestAlloc galloc, CellGcmGuestWrite32 gwrite32)
{
    if (cmdSize < 0x10000)
        cmdSize = 0x10000;

    /* PSL1GHT's gcmInitBody passes ioAddress = 0, expecting gcm to allocate the
     * IO region itself (the official SDK has the app allocate and pass it).
     * Taking the 0 literally put the FIFO command buffer at guest address 0 --
     * the guest then wrote its command stream over low memory and every offset
     * resolution failed. Allocate a guest region of ioSize instead. */
    if (ioAddress == 0 && galloc)
        ioAddress = galloc(ioSize ? ioSize : 0x100000, 0x100000);

    cellGcmInit(cmdSize, ioSize, ioAddress);

    u32 cmdbuf = ioAddress;                 /* FIFO lives at the IO region start */
    u32 cdata  = galloc ? galloc(16, 16) : 0;
    if (cdata && gwrite32) {
        gwrite32(cdata + 0x0, cmdbuf);              /* begin   */
        gwrite32(cdata + 0x4, cmdbuf + cmdSize);    /* end     */
        gwrite32(cdata + 0x8, cmdbuf);              /* current */
        /* Command-buffer-full callback: a guest OPD {func, toc} routed to
         * hle_gcm_callback -> cellGcm_fifo_recycle. Without a real callback the
         * ring never recycles and the FIFO wedges once `current` reaches `end`. */
        u32 opd = galloc ? galloc(8, 8) : 0;
        if (opd) {
            gwrite32(opd + 0x0, GCM_FIFO_CALLBACK_SENTINEL_EA);  /* func EA */
            gwrite32(opd + 0x4, 0);                              /* toc (unused) */
            gwrite32(cdata + 0xC, opd);                          /* callback OPD */
        } else {
            gwrite32(cdata + 0xC, 0);
        }
        if (ctx_out_addr)
            gwrite32(ctx_out_addr, cdata);          /* *context = &ctxdata */
        s_gcm_ctx_out_ea = ctx_out_addr;   /* the title's gCellGcmCurrentContext */
        s_gcm_context_ea = cdata;                   /* RSX drains commands from here */
    }
    return cdata;
}

s32 cellGcmGetConfiguration(CellGcmConfig* config)
{
    /* `config` is a GUEST address; write the 6 u32 fields big-endian via
     * vm_write32 (a raw *config = s_config faults / is host-endian). The game
     * reads localAddress/localSize from here to lay out VRAM framebuffers. */
    uint32_t cfg = (uint32_t)(uintptr_t)config;
    if (!cfg)
        return CELL_GCM_ERROR_INVALID_VALUE;

    vm_write32(cfg +  0, s_config.localAddress);
    vm_write32(cfg +  4, s_config.ioAddress);
    vm_write32(cfg +  8, s_config.localSize);
    vm_write32(cfg + 12, s_config.ioSize);
    vm_write32(cfg + 16, s_config.memoryFrequency);
    vm_write32(cfg + 20, s_config.coreFrequency);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Command buffer control
 * -----------------------------------------------------------------------*/

/* NID: 0x8572A8E0 */
CellGcmControl* cellGcmGetControlRegister(void)
{
    /* Return the GUEST address of the control register (not &s_control, a host
     * pointer). The recompiled title reads/writes it through vm_base, so it must
     * be a guest EA for put/get/ref to actually flow. */
    return (CellGcmControl*)(uintptr_t)GCM_CONTROL_GUEST_ADDR;
}

/* ---------------------------------------------------------------------------
 * Display / flip
 * -----------------------------------------------------------------------*/

/* NID: 0xDB23E867 */
u32 cellGcmGetCurrentField(void)
{
    /* Returns 0 or 1 for interlaced; always 0 for progressive. */
    return 0;
}

/* NID: 0xA53D12AE */
void cellGcmSetFlipMode(u32 mode)
{
    printf("[cellGcmSys] SetFlipMode(mode=%u)\n", mode);
    s_flip_mode = mode;
}

/* NID: 0xC44D8F34 */
void cellGcmSetWaitFlip(void)
{
    /* Block until the pending flip completes (the present thread marks it done
     * via cellGcmTickFlip, ~once per display refresh). This throttles the title
     * to vsync; without it the guest loops unthrottled and many frames batch
     * into a single host present -> the console text stacks/duplicates. */
#ifdef _WIN32
    __declspec(dllimport) void __stdcall Sleep(unsigned long);
#endif  /* elsewhere: runtime/platform/win32_compat.h */
    if (__builtin_expect(s_flip_status != CELL_GCM_FLIP_STATUS_WAITING, 1))
        return;
    for (int i = 0; i < 64 && s_flip_status == CELL_GCM_FLIP_STATUS_WAITING; i++)
        Sleep(1);
    s_flip_status = CELL_GCM_FLIP_STATUS_DONE;
}

/* NID: 0xDF6476BD. The same wait without libgcm's command-buffer space check;
 * this HLE writes no command, so it is the same call. GH3 makes it ~36 times
 * a boot and got a faked CELL_OK (no wait at all) before this was registered. */
void cellGcmSetWaitFlipUnsafe(void) { cellGcmSetWaitFlip(); }

static GCM_NOINLINE GCM_COLD void gcm_flip_reset_dbg(void)
{
    static int n = 0;
    if (n < 12 && n++ < 12)
        fprintf(stderr, "[FLIP] ResetFlipStatus%c", 10);
}

/* NID: 0x51C9D62B */
void cellGcmResetFlipStatus(void)
{
    if (__builtin_expect((gcm_diag_mask() & GCM_DIAG_FLIP_DBG) != 0, 0))
        gcm_flip_reset_dbg();
    s_flip_status = CELL_GCM_FLIP_STATUS_WAITING;
}

static GCM_NOINLINE GCM_COLD void gcm_flip_status_dbg(u32 status)
{
    static int n = 0;
    if (n < 24 && n++ < 24)
        fprintf(stderr, "[FLIP] GetFlipStatus -> %u (0=DONE 1=WAITING)%c",
                status, 10);
}

static GCM_NOINLINE GCM_COLD u32 gcm_flip_status_cold(u32 status)
{
    const u32 m = gcm_diag_mask();
    if (m & GCM_DIAG_FLIP_DBG) gcm_flip_status_dbg(status);
    return status;
}

/* NID: 0xE315A0B2 */
u32 cellGcmGetFlipStatus(void)
{
    /* Avoid host-calling the guest OPDs directly (they're not valid host
     * function pointers). Use cellGcmTickVBlank() / TickFlip() instead,
     * which dispatch via g_ps3_guest_caller — see below. */
    /* Report the CURRENT status; cellGcmTickFlip (the ticker's 60Hz vblank
     * beat) completes pending flips. The old self-completing version made
     * every wait-for-flip loop exit on its first poll, so titles ran
     * completely unpaced (wave: 95 fps with a fixed-dt simulation). */
    const u32 status = s_flip_status;
    const u32 m = GCM_ATOMIC_LOAD_ACQ_U32(&s_gcm_diag_mask);
    if (__builtin_expect((m & (GCM_DIAG_INIT | GCM_DIAG_FLIP_DBG)) != GCM_DIAG_INIT, 0))
        return gcm_flip_status_cold(status);
    return status;
}

/* Host-side ticks. The game's host driver (e.g. flow main.cpp) calls
 * these periodically so registered guest handlers fire — that's what
 * drives the title-screen state machine for many games. */
#include "ps3emu/guest_call.h"

/* ---------------------------------------------------------------------------
 * Serialized vblank/flip/user handler delivery.
 *
 * Tick producers publish pending work. The runner pumps it at HLE boundaries
 * or on a dedicated callback thread. The pump serializes guest handlers with
 * one another; it does not stop unrelated guest execution on other threads.
 * -----------------------------------------------------------------------*/
/* Exported pending flag read inline by ppu_hle.cpp on every HLE call.
 * Bit layout:
 *   bit 0 (0x1): vblank callback pending
 *   bit 1 (0x2): flip callback pending
 *   bit 2 (0x4): user command pending (s_user_pending != 0)
 *   bit 3 (0x8): force pump (GCM_PUMP_EARLY=0 or GCM_PUMP_DBG=1)
 * Kept on its own 64-byte cache line so guest PPU threads share it cleanly. */
#ifdef _WIN32
#include <windows.h>
__declspec(align(64)) volatile long g_gcm_user_pending = 0;
#define GCM_PENDING_SET(bits)  InterlockedOr(&g_gcm_user_pending, (LONG)(bits))
#define GCM_PENDING_TAKE()     InterlockedAnd(&g_gcm_user_pending, 0x8)
#define GCM_PENDING_CLR(bits)  InterlockedAnd(&g_gcm_user_pending, (LONG)~(bits))
#define GCM_PUMP_LOAD()        (g_gcm_user_pending)
static volatile LONG s_gcm_pumping = 0;
#define GCM_PUMP_TRY_ENTER() (InterlockedCompareExchange(&s_gcm_pumping, 1, 0) == 0)
#define GCM_PUMP_LEAVE()     InterlockedExchange(&s_gcm_pumping, 0)
#else
#include <stdatomic.h>
_Alignas(64) volatile long g_gcm_user_pending = 0;
#define GCM_PENDING_SET(bits)  __atomic_fetch_or(&g_gcm_user_pending, (long)(bits), __ATOMIC_RELEASE)
#define GCM_PENDING_TAKE()     __atomic_fetch_and(&g_gcm_user_pending, 0x8L, __ATOMIC_ACQ_REL)
#define GCM_PENDING_CLR(bits)  __atomic_fetch_and(&g_gcm_user_pending, ~(long)(bits), __ATOMIC_RELEASE)
#define GCM_PUMP_LOAD()        __atomic_load_n(&g_gcm_user_pending, __ATOMIC_RELAXED)
static atomic_flag s_gcm_pumping = ATOMIC_FLAG_INIT;
#define GCM_PUMP_TRY_ENTER() (!atomic_flag_test_and_set_explicit(&s_gcm_pumping, memory_order_acquire))
#define GCM_PUMP_LEAVE()     atomic_flag_clear_explicit(&s_gcm_pumping, memory_order_release)
#endif
static int s_gcm_pump_always = -1;
static int s_gcm_pump_dbg = -1;
static void gcm_pump_init_flags(void)
{
    const char* e = getenv("GCM_PUMP_EARLY");
    const int eo = (e && *e == '0') ? 0 : 1;
    s_gcm_pump_dbg = getenv("GCM_PUMP_DBG") ? 1 : 0;
    s_gcm_pump_always = (!eo || s_gcm_pump_dbg) ? 1 : 0;
    if (s_gcm_pump_always) GCM_PENDING_SET(0x8);
}
static inline void GCM_PENDING_RESET_FOR_INIT(void)
{
    gcm_pump_init_flags();
    long want = s_gcm_pump_always ? 0x8L : 0L;
#ifdef _WIN32
    InterlockedExchange(&g_gcm_user_pending, (LONG)want);
#else
    __atomic_store_n(&g_gcm_user_pending, want, __ATOMIC_RELEASE);
#endif
}

/* Called by the vblank ticker thread. NO guest code -- advance the vblank count
 * and mark a vblank+flip tick pending for the main thread to deliver. */

void cellGcm_request_tick(void)
{
    s_vblank_count++;
    /* GCM_FLIP_NEEDS_FIFO=1: only mark a flip pending once the walker has
     * actually consumed up to `put`.
     *
     * A title's fifo-finish can use flip status as a fast path -- Twisted
     * Metal's reads it first and, if the flip is done, skips waiting for `get`
     * entirely. Completing a flip on the 60 Hz beat regardless of FIFO
     * progress therefore tells it the RSX has caught up when it has not, and
     * it recycles a FIFO block the walker is still inside, overwriting the
     * JUMP out of it. Off by default: a title whose FIFO never drains would
     * stop flipping entirely. */
    if (__builtin_expect((gcm_diag_mask() & GCM_DIAG_FLIP_NEEDS_FIFO) != 0, 0)) {
        u32 put = vm_read32(GCM_CONTROL_GUEST_ADDR + 0);
        GCM_PENDING_SET(s_fifo_getoff == put ? 3 : 1);
        return;
    }
    GCM_PENDING_SET(3);
}

/* Deliver pending handlers on the calling host thread. Serialize the entire
 * claim-and-deliver sequence across threads: an HLE boundary and a host ticker
 * may both pump, and newer causes must not overtake already claimed callbacks.
 * A nonblocking guard also prevents nested callbacks from reentering. Leave
 * pending notifications untouched when another pump is active. */
void ppu_gcm_pump(void)
{
    if (__builtin_expect(s_gcm_pump_always < 0, 0)) gcm_pump_init_flags();
    if (__builtin_expect(!s_gcm_pump_always && GCM_PUMP_LOAD() == 0, 1)) return;
    if (!GCM_PUMP_TRY_ENTER()) return;
    long p = (long)GCM_PENDING_TAKE();
    /* s_user_pending is always published BEFORE bit 2 (0x4) is OR'd into g_gcm_user_pending,
     * so observing bit 2 guarantees the latest command is visible here. */
    u64 user = (p & 0x4) ? GCM_USER_PENDING_TAKE() : 0;
    /* GCM_PUMP_DBG=1: how often each guest handler is actually delivered. */
    if (__builtin_expect(s_gcm_pump_dbg, 0)) {
        static unsigned nv, nf, calls;
        calls++; if (p & 1) nv++; if (p & 2) nf++;
        if ((calls % 20000) == 0)
            fprintf(stderr, "[gcm-pump] calls=%u vblank=%u flip=%u vcount=%u%c",
                    calls, nv, nf, s_vblank_count, 10);
    }
    if ((p & 1) && s_vblank_handler_opd && g_ps3_guest_caller) {
        ydkj_restore_handler_opd(s_vblank_handler_opd, s_vblank_handler_code);
        g_ps3_guest_caller(s_vblank_handler_opd, (uint64_t)s_vblank_count,
                           0, 0, 0, 0, 0, 0, 0);
    }
    if (p & 2) {
        s_flip_status = CELL_GCM_FLIP_STATUS_DONE;
        if (s_flip_handler_opd && g_ps3_guest_caller) {
            ydkj_restore_handler_opd(s_flip_handler_opd, s_flip_handler_code);
            g_ps3_guest_caller(s_flip_handler_opd, 1, 0, 0, 0, 0, 0, 0, 0);
        }
    }
    if (user) {
        u32 cmd = (u32)user;
        if (s_user_handler_opd && g_ps3_guest_caller)
            g_ps3_guest_caller(s_user_handler_opd, (uint64_t)cmd, 0, 0, 0, 0, 0, 0, 0);
    }
    GCM_PUMP_LEAVE();
}

/* Back-compat: the old direct entry points now just mark a tick pending (so any
 * caller other than the ticker still works) -- delivery stays on the main thread. */
void cellGcmTickVBlank(void) { s_vblank_count++; GCM_PENDING_SET(1); }
/* Only deliver a flip completion when a flip is actually outstanding.
 *
 * Ticking unconditionally at 60 Hz fires the guest's flip handler even when
 * the guest never asked for a flip. A title whose handler touches the flip
 * status then livelocks: Tokyo Jungle's main loop is
 *
 *     do { usleep(100); } while (cellGcmGetFlipStatus() != DONE);
 *     cellGcmResetFlipStatus();
 *
 * and its handler runs code that puts the status back to WAITING, so the
 * poll never saw DONE and the game never rendered another frame. On hardware
 * the callback IS the flip interrupt -- no flip, no callback. */
void cellGcmTickFlip(void)
{
    if (s_flip_status == CELL_GCM_FLIP_STATUS_WAITING)
        GCM_PENDING_SET(2);
}

/* Drain the game's GCM FIFO into the RSX backend. Called from the present thread
 * (boot_main vblank_ticker). Not yet active: s_control.put stays 0 because
 * cellGcmGetControlRegister returns a HOST pointer, so the title's put writes
 * don't reach this struct (the control register must live in guest memory for
 * the recompiled code to update it via vm_write). Once that's fixed (+ the title
 * runs past its early self-exit to actually draw), parse get..put here with
 * rsx_process_command_buffer so the game's clears/draws render. */
/* Translate an RSX IO offset to a guest EA via the offset table (1MB pages,
 * populated by cellGcmInit / cellGcmMapMainMemory / MapEaIoAddress). */
static u32 gcm_io2ea(u32 io)
{
    const u32 page = io >> 20;   /* u32 >> 20 is at most 4095: always in table */
    const u16 ea_page = s_ea_address_table[page];
    if (ea_page == 0xFFFF) return 0;
    return ((u32)ea_page << 20) | (io & 0xFFFFFu);
}

/* RSX get pointer (IO offset) + one-deep CALL return slot. The FIFO-wrap
 * recycle path teleports these when it resets a ring without a JUMP command. */
unsigned long long ps3_ms_now(void)
{
#ifdef _WIN32
    return (unsigned long long)GetTickCount64();
#else
    /* Was 0: every Linux [flip] timestamp read "at 0 ms". */
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (unsigned long long)ts.tv_sec * 1000ull + (unsigned long long)(ts.tv_nsec / 1000000);
#endif
}

/* v103A [VRAM-DMA]: SPU DMA that touches RSX local memory (EA 0xC0000000-0xCFFFFFFF), bucketed per 1 MB of
 * local offset, reported every 10 s (first 60 reports, then one per minute). The D3D12 renderer keeps render
 * targets GPU-only: an SPU GET from a render target's offset reads stale guest bytes, an SPU PUT into a texture
 * the renderer cached is only seen if its checksum changes (playbook fact 63). Called from the SPU DMA path
 * (proposal _xfer/proposals/v103_A_spu_dma.diff); VRAM_DMA_LOG=0 turns the report off. inFamous' surfaces:
 * 0x1010000 zeta, 0x13B0000/0x1734000 display, 0x1AB8000/0x1E3C000/0x1F22000/0x2008000/0x2080000/0x21C0000
 * colour targets, 0xF340000 shadow depth. */
static volatile long s_vdma_n[2][256], s_vdma_kb[2][256];
static volatile long long s_vdma_t0 = 0;
void gcm_note_spu_vram_dma(int is_put, unsigned ea, unsigned size, int image_id)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("VRAM_DMA_LOG"); on = (e && *e == '0') ? 0 : 1; }
    if (!on) return;
    unsigned off = ea - 0xC0000000u;
    if (off >= 0x10000000u) return;
    unsigned b = off >> 20, d = is_put ? 1u : 0u;
    __sync_fetch_and_add(&s_vdma_n[d][b], 1);
    __sync_fetch_and_add(&s_vdma_kb[d][b], (long)((size + 1023u) >> 10));
    long long now = (long long)ps3_ms_now(), t0 = s_vdma_t0;
    if (!t0) { __sync_bool_compare_and_swap(&s_vdma_t0, 0, now); return; }
    if (now - t0 < 10000 || !__sync_bool_compare_and_swap(&s_vdma_t0, t0, now)) return;
    static int nrep = 0, skip = 0;
    if (nrep >= 60 && (++skip % 6) != 0) { memset((void*)s_vdma_n, 0, sizeof s_vdma_n); memset((void*)s_vdma_kb, 0, sizeof s_vdma_kb); return; }
    nrep++;
    for (int k = 0; k < 2; k++) {
        long tn = 0, tkb = 0; char buf[640]; int ln = 0;
        for (int i = 0; i < 256; i++) {
            long n = __sync_lock_test_and_set(&s_vdma_n[k][i], 0), kb = __sync_lock_test_and_set(&s_vdma_kb[k][i], 0);
            if (!n) continue;
            tn += n; tkb += kb;
            if (ln < 560) ln += snprintf(buf + ln, sizeof buf - ln, " 0x%03X00000:%ldx/%ldKB", (unsigned)i, n, kb);
        }
        if (tn) fprintf(stderr, "[VRAM-DMA] last %.1f s: SPU %s %ld transfers / %ld KB in RSX local memory (img %d last); per 1 MB of offset:%s%c",
                        (now - t0) / 1000.0, k ? "PUT" : "GET", tn, tkb, image_id, ln ? buf : "", 10);
    }
}

static u32 s_sema_offset = 0;   /* NV406E semaphore offset (label window) */
/* Backlog past which the drain stops honouring one-flip-per-tick and
 * catches up instead. Sized well above a frame's command list so a
 * title that keeps up never sees this path. */
#define GCM_FIFO_CATCHUP_BYTES 0x10000u
/* How close `current` must get to `end` before the runtime will recycle a ring
 * on the title's behalf. One gcmReserve is 8 bytes; a page of slack keeps a
 * title that is merely near the end from being touched. */
#define GCM_RECYCLE_SLACK 0x1000u
/* How far past the ring's start the walker must have read before the runtime
 * will recycle on the title's behalf. The guest resumes writing at `begin`, so
 * this is the amount of already-consumed head room it gets. */
#define GCM_RECYCLE_MARGIN 0x20000u
static u32 gcm_ea2io(u32 ea);   /* defined with the wrap callback below */
static u32 s_fifo_getoff  = 0;
static u32 s_last_ring_off = 0;   /* last offset the walker actually consumed */
static u32 s_fifo_calloff = 0;
static u32 s_last_pub_get = 0xFFFFFFFFu;
static u32 s_last_drained_off = 0xFFFFFFFFu;
static u32 s_last_tex_iogen = 0;
static int s_fifo_burned = 0;
static int s_fifo_stuck = 0;
static u32 s_fifo_stuck_last = 0xFFFFFFFFu;
static int s_title_overran = 0;

/* ---------------------------------------------------------------------------
 * 2D transfer engines (FIFO subchannels != 0).
 *
 * libgcm binds: sub 1/6 = NV0039 (m2mf buffer copy), sub 2 = NV3062 (context
 * surface 2D), sub 3 = NV309E (swizzled surface), sub 4 = NV308A (image from
 * CPU / inline transfer), sub 5 = NV3089 (scaled image).
 *
 * cellGcmSetFragmentProgramParameter patches a fragment program's inline
 * constants by emitting NV3062 (destination surface) + NV308A (COLOR data
 * words) through the FIFO -- it does NOT CPU-write the ucode copy. Without
 * this engine the patched constants stay zero in local memory (demosaic: all
 * its texture-size constants -> UVs scaled by 0 -> uniform output).
 * -----------------------------------------------------------------------*/
extern u32 cellGcmResolveLocated(int local, u32 offset);

static struct {
    u32 dst_dma;      /* NV3062 0x0188 SET_CONTEXT_DMA_IMAGE_DESTIN */
    u32 color_fmt;    /* NV3062 0x0300 SET_COLOR_FORMAT             */
    u32 pitch;        /* NV3062 0x0304 SET_PITCH (dst in bits 16-31) */
    u32 dst_offset;   /* NV3062 0x030C SET_OFFSET_DESTIN            */
    u32 point;        /* NV308A 0x0304 SET_POINT ((y<<16)|x)        */
    u32 size_out;     /* NV308A 0x0308 SET_SIZE_OUT                 */
} s_gcm2d;

static struct {
    u32 src_dma, dst_surf, fmt, op, clip_pt, clip_sz, out_pt, out_sz;
    u32 ds_dx, dt_dy, in_sz, in_fmt, in_off, in_uv;
} s_nv3089;

/* NV309E "swizzled surface" -- the destination object for a scaled-image blit
 * whose target is a swizzled (Morton-ordered) texture rather than a linear
 * surface. Rubber Ducky binds it to the same subchannel this file previously
 * assumed was always NV308A (image-from-CPU), so its SET_OFFSET was being read
 * as an NV308A "point" and the blit destination was never picked up at all.
 * The two are told apart by method 0x0300: NV308A has no such method. */
static struct {
    u32 fmt;        /* 0x0300: (log2h << 24) | (log2w << 16) | format */
    u32 offset;     /* 0x0304: destination offset                     */
    int active;
    int subch;      /* which subchannel NV309E is bound to. Per-subchannel:
                     * this title has NV309E on 4 and NV308A on 5, and a global
                     * flag made 5's NV308A POINT (also 0x0304) be swallowed as
                     * an NV309E offset, breaking every inline transfer. */
} s_nv309e;

/* Execute one NV3089 blit into the currently-bound NV3062 destination surface.
 * Point-sampled: ds/dx and dt/dy are 20.12 fixed point and are 0x100000 (1.0)
 * for the straight uploads this exists for; a scaled blit still lands, just
 * without filtering. */
/* Morton/Z-order offset for an NV309E swizzled surface: interleave the low
 * min(l2w,l2h) bits of x and y, then append the remaining bits of the larger
 * dimension above them. */
static u32 nv309e_swz(u32 x, u32 y, u32 l2w, u32 l2h)
{
    u32 n = l2w < l2h ? l2w : l2h, off = 0;
    for (u32 i = 0; i < n; i++)
        off |= (((x >> i) & 1u) << (2 * i)) | (((y >> i) & 1u) << (2 * i + 1));
    if (l2w > l2h)      off |= (x >> n) << (2 * n);
    else if (l2h > l2w) off |= (y >> n) << (2 * n);
    return off;
}

static void nv3089_blit(void)
{
    u32 out_w = s_nv3089.out_sz & 0xFFFF, out_h = s_nv3089.out_sz >> 16;
    u32 out_x = s_nv3089.out_pt & 0xFFFF, out_y = s_nv3089.out_pt >> 16;
    u32 in_pitch = s_nv3089.in_fmt & 0xFFFF;
    u32 dst_pitch = s_gcm2d.pitch >> 16;
    if (!out_w || !out_h || !in_pitch || !dst_pitch) return;
    /* NV3089_GATE=<file>: log every blit's geometry while <file> exists, so a
     * capture covers the scene of interest instead of the first N since boot. */
    { static const char* gate = (const char*)-1; static unsigned poll; static int open_gate;
      if (gate == (const char*)-1) gate = getenv("NV3089_GATE");
      if (gate) {
          if ((poll++ & 63u) == 0) { FILE* g = fopen(gate, "rb"); open_gate = g != NULL; if (g) fclose(g); }
          if (open_gate) {
              int _sl = (s_nv3089.src_dma != 0xFEED0001u), _dl = (s_gcm2d.dst_dma != 0xFEED0001u);
              printf("[NV3089G] fmt=0x%X out=%ux%u at %u,%u in=%ux%u uv=0x%08X ds=0x%X dt=0x%X src=0x%08X/%u dst=0x%08X/%u swz=%d%c",
                     s_nv3089.fmt & 0xFF, out_w, out_h, out_x, out_y,
                     s_nv3089.in_sz & 0xFFFF, s_nv3089.in_sz >> 16, s_nv3089.in_uv,
                     s_nv3089.ds_dx, s_nv3089.dt_dy,
                     cellGcmResolveLocated(_sl, s_nv3089.in_off), in_pitch,
                     cellGcmResolveLocated(_dl, s_gcm2d.dst_offset), dst_pitch,
                     s_nv309e.active, 10);
          }
      } }
    /* A copy out of a surface the live renderer drew exists only on the GPU;
     * mirror 1:1 blits there too (the guest-memory copy below still runs). */
    if (s_nv3089.ds_dx == 0x100000u && s_nv3089.dt_dy == 0x100000u &&
        rsx_live_draw_enabled()) {
        const u32 u0 = (s_nv3089.in_uv & 0xFFFF) >> 4, v0 = (s_nv3089.in_uv >> 16) >> 4;
        const int sl = (s_nv3089.src_dma != 0xFEED0001u);
        const int dl = (s_gcm2d.dst_dma  != 0xFEED0001u);
        rsx_live_draw_blit(sl ? 0u : 1u, s_nv3089.in_off + v0 * in_pitch + u0 * 4u, in_pitch,
                           dl ? 0u : 1u, s_gcm2d.dst_offset + (s_nv3089.out_pt >> 16) * dst_pitch
                                         + (s_nv3089.out_pt & 0xFFFF) * 4u, dst_pitch,
                           out_w, out_h);
    } else if (rsx_live_draw_enabled()) {
        /* Scaled: a resolve. Copy it on the GPU into the display buffer; fall
         * back to presenting the source when that cannot be done. */
        const u32 sl = s_nv3089.src_dma != 0xFEED0001u ? 0u : 1u;
        const u32 dl = s_gcm2d.dst_dma  != 0xFEED0001u ? 0u : 1u;
        const u32 u0 = (s_nv3089.in_uv & 0xFFFF) >> 4, v0 = (s_nv3089.in_uv >> 16) >> 4;
        const int rok = rsx_live_draw_resolve_blit(sl, s_nv3089.in_off + v0 * in_pitch + u0 * 4u, in_pitch,
                                        s_nv3089.ds_dx, s_nv3089.dt_dy, dl, s_gcm2d.dst_offset,
                                        dst_pitch, out_x, out_y, out_w, out_h);
        if (!rok && s_nv3089.in_uv <= 0x00100010u && !s_nv3089.out_pt)
            rsx_live_draw_note_resolve(sl, s_nv3089.in_off, dl, s_gcm2d.dst_offset);
    }
    /* Only the 32-bit colour formats are handled; anything else would need a
     * per-format converter and is better skipped loudly than written wrong. */
    u32 f = s_nv3089.fmt & 0xFF;
    /* NOTE: format 0x3 appears here as a downsample chain (1024x512 -> 1024x256
     * -> 512x128 -> 256x64 -> 128x32, all into one destination) that builds a
     * mip/blur pyramid, and skipping it leaves that texture empty. Treating it
     * as 4-byte A8R8G8B8 like 7/8/0xD is WRONG -- it floods the scene blue
     * (flat-blue coverage 17k -> 537k pixels), so its pixel layout differs.
     * Decode it properly before enabling; do not just add it to this list. */
    /* NV309E swizzled destination. Colour format 0x3 is A8R8G8B8 in the
     * scaled-image enum; this title uses it to build a mip/blur pyramid into a
     * swizzled texture (1024x512 -> 1024x256 -> ... all through NV309E).
     * Writing it LINEARLY into the NV3062 destination is what flooded the scene
     * blue -- wrong destination and wrong layout. */
    { u32 l2w = (s_nv309e.fmt >> 16) & 0xFF, l2h = (s_nv309e.fmt >> 24) & 0xFF;
      static int en = -1;
      /* On by default: this is the mip/blur pyramid. Without it textures have
       * no mip levels, which shows up as aliased blocky tiles and a noise patch
       * where a minified surface should be, and the shell that samples the
       * pyramid draws untextured. NV309E_BLIT=0 disables. */
      if (en < 0) { const char* e = getenv("NV309E_BLIT"); en = e ? atoi(e) : 1; }
      if (en && f == 3 && s_nv309e.active && s_nv309e.offset &&
          (1u << l2w) == out_w && (1u << l2h) == out_h) {
        int sl = (s_nv3089.src_dma != 0xFEED0001u);
        u32 src2 = cellGcmResolveLocated(sl, s_nv3089.in_off);
        u32 dst2 = cellGcmResolveLocated(1, s_nv309e.offset);
        u32 u0b = s_nv3089.in_uv & 0xFFFF, v0b = s_nv3089.in_uv >> 16;
        /* Copy words verbatim through raw pointers rather than vm_read32/
         * vm_write32: this moves ~500k pixels per blit and several blits run per
         * frame, and the two byte swaps would cancel anyway. */
        { extern u8* vm_base;
          const u8* sbase = vm_base + src2;
          u8* dbase = vm_base + dst2;
          for (u32 y = 0; y < out_h; y++) {
              u64 sv = ((u64)v0b << 8) + (u64)y * s_nv3089.dt_dy;
              const u8* srow = sbase + (u32)(sv >> 20) * in_pitch;
              for (u32 x = 0; x < out_w; x++) {
                  u64 su = ((u64)u0b << 8) + (u64)x * s_nv3089.ds_dx;
                  memcpy(dbase + (u64)nv309e_swz(x, y, l2w, l2h) * 4,
                         srow + (u32)(su >> 20) * 4, 4);
              }
          }
          { extern void rsx_watch_on_write(uint32_t, uint32_t);
            const u32 nbytes = (1u << (l2w + l2h)) * 4u;
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            rsx_watch_on_write(dst2, nbytes); } }
        { static int _n = 0; static int cap = -1;
          if (cap < 0) { const char* e = getenv("NV3089_DBG"); cap = e ? atoi(e) : 0; }
          if (cap && _n < cap) { _n++;
            printf("[NV3089] swizzled %ux%u fmt=0x%X src=0x%08X -> NV309E dst=0x%08X%c",
                   out_w, out_h, f, src2, dst2, 10); } }
        return;
      } }
    /* 0x3 is A8R8G8B8 in the scaled-image format enum. This title uses it for
     * two different things: the swizzled mip/blur pyramid handled above, and
     * (with a LINEAR NV3062 destination) copies of the rendered scene surface
     * into the textures its water and effects sample -- e.g.
     * src=0xCE340000 (the scene) -> dst=0xC3746200, which is the single most
     * sampled blended texture in the frame. Skipping those left every one of
     * those textures empty. Same 4-byte pixel layout as the formats already
     * handled. */
    if (f != 3 /* A8R8G8B8 (scale-format enum) */ &&
        f != 7 /* A8R8G8B8 */ && f != 8 /* X8R8G8B8 */ && f != 0xD /* A8B8G8R8 */) {
        /* Log the GEOMETRY of a skipped blit, not just the format: a full-screen
         * copy from the scene surface to a registered display buffer is the
         * composite this title needs, and is worth telling apart from some
         * incidental small transfer. */
        { int _sl = (s_nv3089.src_dma != 0xFEED0001u);
          int _dl = (s_gcm2d.dst_dma  != 0xFEED0001u);
          printf("[NV3089] SKIPPED fmt=0x%X  %ux%u  src=0x%08X(pitch %u,%s) -> dst=0x%08X(pitch %u,%s) at %u,%u%c",
                 f, out_w, out_h,
                 cellGcmResolveLocated(_sl, s_nv3089.in_off), in_pitch, _sl?"LOCAL":"MAIN",
                 cellGcmResolveLocated(_dl, s_gcm2d.dst_offset), dst_pitch, _dl?"LOCAL":"MAIN",
                 out_x, out_y, 10); }
        static int _w = 0;
        if ((_w < 4 && _w++ < 4)) printf("[NV3089] unsupported colour format 0x%X, blit skipped\n", f);
        return;
    }
    int src_local = (s_nv3089.src_dma != 0xFEED0001u);
    int dst_local = (s_gcm2d.dst_dma  != 0xFEED0001u);
    u32 src = cellGcmResolveLocated(src_local, s_nv3089.in_off);
    u32 dst = cellGcmResolveLocated(dst_local, s_gcm2d.dst_offset);
    u32 u0 = s_nv3089.in_uv & 0xFFFF, v0 = s_nv3089.in_uv >> 16;   /* 12.4 start */
    /* Clip to SET_CLIP_POINT/SIZE (destination coordinates). A title tiling a
     * resolve in 512x512 blocks relies on it to stop at the surface edge:
     * Tornado Outbreak's bottom band is 512 rows tall with 208 left in the
     * display buffer, and writing all 512 ran on into the VRAM after it --
     * where its full-screen quad's vertices were staged, so the quad drew with
     * all-zero positions. A zero clip size means unclipped. */
    u32 cx0 = s_nv3089.clip_pt & 0xFFFF, cy0 = s_nv3089.clip_pt >> 16;
    u32 cx1 = (s_nv3089.clip_sz & 0xFFFF) ? cx0 + (s_nv3089.clip_sz & 0xFFFF) : 0xFFFFFFFFu;
    u32 cy1 = (s_nv3089.clip_sz >> 16)    ? cy0 + (s_nv3089.clip_sz >> 16)    : 0xFFFFFFFFu;
    /* Bytes per pixel from the SDK enums (CELL_GCM_TRANSFER_SCALE_FORMAT_*:
     * 7 = R5G6B5, 8 = Y8 -- not 32-bit as they were once labelled). When the
     * destination surface format agrees it is a plain copy of that width; a
     * real format conversion keeps the old 4-byte copy rather than guess. */
    u32 sbpp = (f == 7) ? 2u : (f == 8) ? 1u : 4u;
    u32 dbpp = (s_gcm2d.color_fmt == 4u /* R5G6B5 */) ? 2u
             : (s_gcm2d.color_fmt == 1u /* Y8 */)     ? 1u : 4u;
    u32 bpp = (sbpp == dbpp) ? sbpp : 4u;
    for (u32 y = 0; y < out_h; y++) {
        u32 dy = out_y + y;
        if (dy < cy0 || dy >= cy1) continue;
        u64 sv = ((u64)v0 << 8) + (u64)y * s_nv3089.dt_dy;         /* 20.12 */
        u32 sy = (u32)(sv >> 20);
        for (u32 x = 0; x < out_w; x++) {
            u32 dx = out_x + x;
            if (dx < cx0 || dx >= cx1) continue;
            u64 su = ((u64)u0 << 8) + (u64)x * s_nv3089.ds_dx;
            u32 sx = (u32)(su >> 20);
            u32 s = src + sy * in_pitch + sx * bpp;
            u32 d = dst + dy * dst_pitch + dx * bpp;
            if (bpp == 4)      vm_write32(d, vm_read32(s));
            else if (bpp == 2) vm_write16(d, vm_read16(s));
            else               vm_write8(d, vm_read8(s));
        }
    }
    if (out_h && dst_pitch) {
        extern void rsx_watch_on_write(uint32_t, uint32_t);
        const u32 blit_ea = dst + out_y * dst_pitch + out_x * bpp;
        const u32 blit_sz = (out_h - 1u) * dst_pitch + out_w * bpp;
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        rsx_watch_on_write(blit_ea, blit_sz);
    }
    { static int _n = 0; static int cap = -1;
      if (cap < 0) { const char* e = getenv("NV3089_DBG"); cap = e ? atoi(e) : 0; }
      if (cap && _n < cap) { _n++;
        printf("[NV3089] %ux%u fmt=0x%X src=0x%08X(pitch %u) -> dst=0x%08X(pitch %u) at %u,%u\n",
               out_w, out_h, f, src, in_pitch, dst, dst_pitch, out_x, out_y); } }
}

static void gcm_2d_method(u32 subch, u32 method, u32 data)
{
    { extern void (*g_rsx_vtx_sync)(void); if (g_rsx_vtx_sync) g_rsx_vtx_sync(); }   /* v33 */
    /* GCM2D_TRACE=1: histogram of (subchannel, method) actually seen. The
     * subchannel a title binds each 2D object to is libgcm-version-specific and
     * SET_OBJECT binds are not tracked, so state landing on an unexpected
     * subchannel is silently dropped -- which looks like a blit using stale
     * destination state rather than like missing state. */
    { static int tr = -1;
      if (tr < 0) { const char* e = getenv("GCM2D_TRACE"); tr = e ? atoi(e) : 0; }
      if (tr) {
          static u8 seen[8][1024]; static u64 n = 0;
          u32 mi = (method >> 2) & 1023;
          if (subch < 8 && !seen[subch][mi]) {
              seen[subch][mi] = 1;
              printf("[GCM2D-TRACE] subch=%u method=0x%04X (first, data=0x%08X)%c",
                     subch, method, data, 10);
          }
          if (++n == 400000ull) {
              printf("[GCM2D-TRACE] --- subchannels used: ");
              for (u32 sc = 0; sc < 8; sc++) {
                  u32 c = 0; for (u32 m = 0; m < 1024; m++) c += seen[sc][m];
                  if (c) printf("%u(%u methods) ", sc, c);
              }
              printf("---%c", 10);
          }
      } }
    /* Subchannel bindings are libgcm-version-specific (SET_OBJECT binds are
     * not tracked): demosaic's SDK emits dest-surface on sub 3 and image-from-
     * CPU on sub 5 (cellGcmSetInlineTransfer: 0x4630C / 0xCA304 / 0xA400
     * headers); other versions use the classic 2 / 4. Accept both. */
    if (subch == 2 || subch == 3) {         /* NV3062 context surface 2D */
        switch (method) {
        case 0x0184: case 0x0188: s_gcm2d.dst_dma = data; return;
        case 0x0300: s_gcm2d.color_fmt  = data; return;
        case 0x0304: s_gcm2d.pitch      = data; return;
        case 0x030C: s_gcm2d.dst_offset = data; return;
        }
        return;
    }
    if (subch == 4 || subch == 5) {         /* NV308A image-from-CPU, or NV309E */
        /* NV309E swizzled-surface state. SET_FORMAT (0x0300) does not exist on
         * NV308A, so seeing it identifies the object bound here. */
        if (method == 0x0300) { s_nv309e.fmt = data; s_nv309e.active = 1;
                                s_nv309e.subch = (int)subch;
            { static int _n = 0; if ((_n < 4 && _n++ < 4))
                printf("[NV309E] format=0x%08X (log2 %ux%u fmt=0x%X)%c", data,
                       1u << ((data >> 16) & 0xFF), 1u << ((data >> 24) & 0xFF),
                       data & 0xFFFF, 10); }
            return; }
        if (method == 0x0304 && s_nv309e.active && s_nv309e.subch == (int)subch) {
            s_nv309e.offset = data; return; }
        switch (method) {
        case 0x0304: s_gcm2d.point    = data; return;
        case 0x0308: s_gcm2d.size_out = data; return;
        case 0x030C: return;                /* SIZE_IN */
        }
        if (method >= 0x0400 && method <= 0x07FC) {
            /* COLOR data word: write into the destination surface. Inline
             * transfers use format Y32 (4 bytes/px, one row per point.y).
             * DMA 0xFEED0000 = local memory, 0xFEED0001 = main memory. */
            u32 idx = (method - 0x0400) >> 2;
            u32 px  = (s_gcm2d.point & 0xFFFF) + idx;
            u32 py  = s_gcm2d.point >> 16;
            u32 dst_pitch = s_gcm2d.pitch >> 16;
            int local = (s_gcm2d.dst_dma != 0xFEED0001u);
            u32 base = cellGcmResolveLocated(local, s_gcm2d.dst_offset);
            { static int _it = 0;
              if ((_it < 6 && _it++ < 6))
                  printf("[GCM2D] inline write dst=0x%08X (off=0x%X dma=0x%X pt=%u,%u pitch=%u) = 0x%08X\n",
                         base + py * dst_pitch + px * 4, s_gcm2d.dst_offset,
                         s_gcm2d.dst_dma, px, py, dst_pitch, data); }
            { const u32 dst_ea = base + py * dst_pitch + px * 4;
              vm_write32(dst_ea, data);
              extern unsigned char g_rsx_watch_pg[]; extern void rsx_watch_on_write(uint32_t, uint32_t);
              __atomic_thread_fence(__ATOMIC_SEQ_CST);
              if (__builtin_expect(g_rsx_watch_pg[dst_ea >> 12] == 1u, 0)) rsx_watch_on_write(dst_ea, 4u); }
            return;
        }
        return;
    }
    /* NV3089 "scaled image from memory" -- the blit PSGL uses to move a texture
     * it has assembled elsewhere into the VRAM the sampler reads. Without it a
     * title's textures stay whatever the destination was before (zero), so
     * geometry renders flat no matter how correct the sampler is.
     *
     * Registers: 0x0184 source DMA, 0x0198 destination surface (the NV3062
     * state above), 0x0300 colour format, 0x0304 operation, 0x0308/0x030C clip
     * point/size, 0x0310/0x0314 out point/size, 0x0318/0x031C ds/dx dt/dy in
     * 20.12 fixed point, 0x0400 in size, 0x0404 (origin<<16)|pitch, 0x0408 in
     * offset, 0x040C in u/v start -- which is also the trigger. */
    if (subch == 6 || subch == 7) {
        switch (method) {
        case 0x0184: s_nv3089.src_dma   = data; return;
        case 0x0198: s_nv3089.dst_surf  = data; return;
        case 0x0300: s_nv3089.fmt       = data; return;
        case 0x0304: s_nv3089.op        = data; return;
        case 0x0308: s_nv3089.clip_pt   = data; return;
        case 0x030C: s_nv3089.clip_sz   = data; return;
        case 0x0310: s_nv3089.out_pt    = data; return;
        case 0x0314: s_nv3089.out_sz    = data; return;
        case 0x0318: s_nv3089.ds_dx     = data; return;
        case 0x031C: s_nv3089.dt_dy     = data; return;
        case 0x0400: s_nv3089.in_sz     = data; return;
        case 0x0404: s_nv3089.in_fmt    = data; return;
        case 0x0408: s_nv3089.in_off    = data; return;
        case 0x040C: s_nv3089.in_uv     = data; nv3089_blit(); return;
        }
        return;
    }
    /* NV0039 / NV309E: not implemented yet -- log first sightings. */
    /* GCM2D_DBG=<N> raises the cap and adds the data word: the fixed 8 showed
     * only that SOMETHING was unhandled, not enough to implement it. */
    static int warned = 0, wcap = -1;
    if (wcap < 0) { const char* e = getenv("GCM2D_DBG"); wcap = e ? atoi(e) : 8; }
    if (warned < wcap) { warned++;
        printf("[GCM2D-UNH] subch %u method 0x%04X data=0x%08X\n", subch, method, data); }
    if (0)
        printf("[cellGcmSys] FIFO subch %u method 0x%04X (unhandled 2D engine)\n",
               subch, method);
}

/* Present gate for the ticker: a flip is ready once the drain has consumed
 * everything up to put. The guest blocks in its own WaitFlip right after
 * flipping, so the FIFO holds EXACTLY the completed frame -- no guest-side
 * blocking needed (the old spin serialized two vsync-class waits per frame
 * and halved the frame rate). Call AFTER draining. */
int cellGcm_take_flip_pending_synced(void)
{
    if (!s_flip_pending) return 0;
    u32 put = vm_read32(GCM_CONTROL_GUEST_ADDR + 0);
    u32 get = vm_read32(GCM_CONTROL_GUEST_ADDR + 4);
    if (get != put) return 0;   /* frame not fully drained yet */
    s_flip_pending = 0;
    return 1;
}

/* ---- fence (SET_REFERENCE) observability ---------------------------------
 * cellGcmFinish waits for ctrl->ref with EQUALITY. On hardware every fence
 * value persists in the register for the RSX-time until the next fence
 * (~a frame), so an equality poll cannot miss it. Our drain consumes a whole
 * backlog in microseconds; publishing only the final value made intermediate
 * fences invisible -- LBP's boot deadlocked with a thread spinning on a fence
 * the counter had already passed (waiting 0x13 while ref climbed 0x51->0x1F4).
 * Queue every fence as it is drained and publish ONE per tick: the GPU work
 * is never throttled (draw/recycle proceed at full speed), only the ref
 * register advances at most one fence per tick, so every value is observable
 * for >= 16 ms, like hardware. (Throttling the DRAIN at fence boundaries
 * instead starved wrap recycles and wedged the backend -- don't.) */
#define GCM_REF_QLEN 4096u
#define GCM_REF_QMASK (GCM_REF_QLEN - 1u)
_Static_assert((GCM_REF_QLEN & GCM_REF_QMASK) == 0u, "GCM_REF_QLEN must be a power of 2");
static u32 s_ref_q[GCM_REF_QLEN];
/* Head and tail live on separate cache lines: the FIFO walker writes tail on
 * every fence while polling guest threads read both and publication writes
 * head. Keeping the two counters apart stops that write traffic from
 * invalidating the line the other side is polling. */
static GCM_CACHELINE_ALIGN volatile u32 s_ref_qhead = 0;
static GCM_CACHELINE_ALIGN volatile u32 s_ref_qtail = 0;   /* single producer (FIFO walker), locked consumer */
static SRWLOCK s_ref_pub_lock = SRWLOCK_INIT;

/* A JUMP/CALL whose target has no IO mapping must not be taken. Taking one
 * teleports the walker into unmapped space, where it can never reach `put`
 * again: the FIFO silently stops being processed, no fences are published, and
 * a title spinning on ctrl->ref waits forever with no indication why. Tokyo
 * Jungle did exactly this -- get left the 1 MB ring for IO 0x00F00000, which it
 * never mapped, while put sat at 0x604. Stop at the bad word and say so. */
static GCM_NOINLINE GCM_COLD void gcm_fifo_bad_branch(const char* kind, u32 target, u32 word)
{
    static int n = 0;
    if ((n < 8 && n++ < 8))
        fprintf(stderr, "[cellGcmSys] FIFO %s to unmapped IO 0x%08X (word 0x%08X) "
                "-- not taken, drain stops here\n", kind, target, word);
}

/* A bad branch nearly always means the walker mis-counted a method batch a few
 * dwords back and is now reading vertex data -- a float 1.0f is 0x3F800000,
 * which decodes as JUMP 0x1F800000. Dump the run-up: the command that consumed
 * the wrong count is in here. */
/* Last words the walker actually consumed, so a bad branch can show the decode
 * chain that led there rather than raw memory around it. */
#define GCM_TRACE_N 64
static u32 s_tr_off[GCM_TRACE_N], s_tr_w[GCM_TRACE_N];
static u32 s_tr_i = 0;

/* A branch we cannot take leaves the walker pointing at whatever it
 * mis-decoded, and it never recovers -- get freezes for the rest of the
 * run and nothing renders. Resynchronise to `put` instead, the same trade
 * the unmapped-get path already makes: the commands between here and put
 * are lost, but the next frame is written from a clean boundary and the
 * FIFO lives. */
static void gcm_ref_push_at(u32 v, u32 getoff);

/* ---- SPU-built pushbuffers ------------------------------------------------
 * Some titles do not build the RSX command stream on the PPU at all. The
 * Orange Box is one: its libgcm context points at a 64 KB buffer in the
 * binary's own .bss that is never mapped into IO space, because that buffer is
 * where the PPU records draw commands for an SPU to consume. CB.SPU reads it
 * and DMAs the real pushbuffer into mapped main memory, then `put` is set past
 * the end of what it wrote.
 *
 * So libgcm is never told where the stream is, and the walker -- which starts
 * at IO 0 and has no JUMP to follow, because the SPU side did the binding --
 * scans tens of megabytes of unrelated memory, NOPs through the zeros (a zero
 * word is a valid NOP) and dies on the first vertex float it meets.
 *
 * The DMA is the only evidence there is, so record it. Each PUT that lands in
 * a mapped IO range is a candidate pushbuffer; the one that ends just short of
 * `put` is the block the RSX is actually being pointed at. */
#define GCM_SPU_BLK_N 16
static struct { u32 io_start, io_end; } s_spu_blk[GCM_SPU_BLK_N];
static int s_spu_blk_w = 0;

/* EA -> IO through the mapping list (range lookup; the by-ea helper is exact). */
static u32 gcm_ea2io_range(u32 ea, u32* room)
{
    for (int i = 0; i < CELL_GCM_MAX_IO_MAPPINGS; i++) {
        IoMapping* m = &s_io_mappings[i];
        if (!m->active || !m->size) continue;
        if (ea >= m->ea && ea < m->ea + m->size) {
            if (room) *room = m->ea + m->size - ea;
            return m->io + (ea - m->ea);
        }
    }
    return 0xFFFFFFFFu;
}

void gcm_forget_spu_blocks(void)
{
    memset(s_spu_blk, 0, sizeof s_spu_blk);
    s_spu_blk_w = 0;
}

/* v220 VC_WSRC diagnostic (rsx_d3d12_backend.c): sees EVERY SPU DMA PUT, including RSX-local and non-IO memory. */
void (*g_vc_put_note)(u32 ea, u32 size) = 0;
void gcm_note_spu_put(u32 ea, u32 size)
{
    if (g_vc_put_note) g_vc_put_note(ea, size);
    if (!size || size > 0x40000u) return;
    u32 room = 0;
    u32 io = gcm_ea2io_range(ea, &room);
    if (io == 0xFFFFFFFFu || size > room) return;   /* not in RSX-visible memory */

    /* Coalesce with the previous block when an SPU emits one buffer in several
     * transfers -- otherwise only the last fragment is remembered and the
     * walker still starts in the middle of the stream. */
    int prev = (s_spu_blk_w + GCM_SPU_BLK_N - 1) % GCM_SPU_BLK_N;
    if (s_spu_blk[prev].io_end == io) { s_spu_blk[prev].io_end = io + size; return; }

    s_spu_blk[s_spu_blk_w].io_start = io;
    s_spu_blk[s_spu_blk_w].io_end   = io + size;
    s_spu_blk_w = (s_spu_blk_w + 1) % GCM_SPU_BLK_N;
}

/* The recorded block the RSX is being pointed at, or 0xFFFFFFFF.
 *
 * `put` sits at or just past the end of the block the title wants executed --
 * the gap is whatever libgcm appended after the SPU's data, a fence and its
 * argument in this title's case. Require the block to END within a small window
 * before `put` and to START before it, so an older double-buffered block (the
 * SPU alternates between two) is not chosen over the current one. */
static u32 gcm_spu_block_for_put(u32 put)
{
    u32 best = 0xFFFFFFFFu, best_end = 0;
    for (int i = 0; i < GCM_SPU_BLK_N; i++) {
        u32 s = s_spu_blk[i].io_start, e = s_spu_blk[i].io_end;
        if (!e || s >= put || e > put) continue;
        if (put - e > 0x40u) continue;              /* too far back to be current */
        if (e >= best_end) { best_end = e; best = s; }
    }
    return best;
}

/* A resync jumps `get` straight to `put`, which is what keeps the FIFO alive
 * when the walker cannot make progress -- but everything in between is
 * dropped, and if a SET_REFERENCE is in there the cellGcmFinish waiting on it
 * never wakes. Tokyo Jungle lost exactly one that way: two fences in the ring
 * (arg 0 at io 0x09A0, arg 1 at io 0x19E8), the walker parked before the
 * second, and the resync to put=0x19F0 stepped straight over it -- ref stayed
 * 0 while the title spun for ref==1 forever.
 *
 * Dropping DRAWS on a resync is survivable: a frame is lost. Dropping a FENCE
 * is not, it deadlocks the title. Sweep the skipped range first. */
static GCM_NOINLINE GCM_COLD u32 gcm_fifo_resync_why(const char* why, u32 getoff, u32 put)
{
    static int n = 0;
    if ((n < 8 && n++ < 8))
        fprintf(stderr, "[cellGcmSys] FIFO resync (%s) 0x%08X -> put 0x%08X\n",
                why, getoff, put);
    /* If an SPU DMA'd a pushbuffer that ends just short of `put`, that is the
     * stream the RSX is being pointed at -- land at its START and walk it,
     * instead of landing on `put` and skipping it. Resyncing to `put` keeps the
     * FIFO alive but drops every command in between, and SET_BEGIN_END is one
     * of them: the draws still arrive, with no primitive type, and are dropped
     * by the backend as prim=0. */
    u32 land = gcm_spu_block_for_put(put);
    if (land == 0xFFFFFFFFu) land = put;
    else { static int b = 0; if ((b < 8 && b++ < 8))
        fprintf(stderr, "[cellGcmSys] resync landing on SPU pushbuffer "
                "0x%08X (put 0x%08X) instead of skipping to put\n", land, put); }

    /* Sweep only the range still being skipped; the walker will consume the
     * fences inside the block itself, and pushing them here too would publish
     * every one twice. */
    u32 from = (getoff <= land) ? getoff : s_last_ring_off;
    if (from < land) {
        unsigned rescued = 0;
        for (u32 io = from; io + 8 <= land; io += 4) {
            u32 ea = gcm_io2ea(io); if (!ea) continue;
            u32 w = vm_read32(ea);
            if ((w >> 29) != 0 || (w & 0x1FFCu) != 0x0050u) continue;
            u32 dea = gcm_io2ea(io + 4); if (!dea) continue;
            gcm_ref_push_at(vm_read32(dea), io);
            rescued++;
        }
        if (rescued) { static int m = 0; if ((m < 8 && m++ < 8))
            fprintf(stderr, "[cellGcmSys] resync rescued %u fence(s) from"
                    " 0x%08X..0x%08X\n", rescued, from, land); }
    }
    return land;
}

static GCM_NOINLINE GCM_COLD void gcm_fifo_dump_around(u32 getoff)
{
    static int d = 0;
    if (!(gcm_diag_mask() & GCM_DIAG_RECDBG) || d++ >= 3) return;
    for (u32 t = 0; t < GCM_TRACE_N; t++) {
        u32 k = (s_tr_i + t) % GCM_TRACE_N;
        if (!s_tr_w[k]) continue;
        u32 w = s_tr_w[k];
        fprintf(stderr, "[FIFOSTEP] io=%08X w=%08X  type=%u method=0x%04X count=%u\n",
                s_tr_off[k], w, w >> 29, w & 0x1FFCu, (w >> 18) & 0x7FFu);
    }
    for (int k = -20; k <= 2; k++) {
        u32 io = getoff + (u32)(k * 4);
        u32 ea = gcm_io2ea(io);
        if (!ea) continue;
        fprintf(stderr, "[FIFODUMP] %+3d io=%08X w=%08X%s\n",
                k, io, vm_read32(ea), k ? "" : "   <-- bad word");
    }
}


static int s_gcm_ref_push_log = 0;
static int s_gcm_ref_pub_log = 0;
static GCM_NOINLINE GCM_COLD void gcm_ref_push_log(u32 v, u32 getoff)
{
    fprintf(stderr, "[refq] drained fence 0x%X at getoff=%08X\n", v, getoff);
}
static void gcm_ref_push_at(u32 v, u32 getoff)
{
    if (__builtin_expect(s_gcm_ref_push_log, 0)) gcm_ref_push_log(v, getoff);
    const u32 t = GCM_ATOMIC_LOAD_RELX_U32(&s_ref_qtail);
    /* Only the slow overflow path needs a fresh head; a stale smaller value
     * merely takes the lock and rechecks it there. */
    if (__builtin_expect(t - GCM_ATOMIC_LOAD_RELX_U32(&s_ref_qhead) >= GCM_REF_QLEN, 0)) {
        /* Overflow: serialize dropping oldest with concurrent ref polls. */
        AcquireSRWLockExclusive(&s_ref_pub_lock);
        const u32 h = GCM_ATOMIC_LOAD_RELX_U32(&s_ref_qhead);
        if (t - h >= GCM_REF_QLEN) {
            GCM_ATOMIC_STORE_REL_U32(&s_ref_qhead, h + 1u);
            static int _o = 0;
            if ((_o < 4 && _o++ < 4)) fprintf(stderr, "[cellGcmSys] fence queue overflow -- oldest dropped\n");
        }
        ReleaseSRWLockExclusive(&s_ref_pub_lock);
    }
    s_ref_q[t & GCM_REF_QMASK] = v;
    GCM_ATOMIC_STORE_REL_U32(&s_ref_qtail, t + 1u);
}

/* Global fence-publication counter: lets the lwmutex convoy trace correlate a
 * long lock hold with the number of paced fence publications inside it (the
 * 200us pacing x hundreds of one-ahead fences = the ~156ms holds). */
volatile long long g_gcm_ref_pub_count = 0;
/* Absolute microseconds from the QPC hardware counter -- the SAME origin in every
 * translation unit, so two probes in different files can be compared directly.
 * That is the whole point: every wrong conclusion about this stall came from
 * comparing orderings instead of times. */
unsigned long long ps3_qpc_us(void)
{
    static LARGE_INTEGER f; if (!f.QuadPart) QueryPerformanceFrequency(&f);
    LARGE_INTEGER n; QueryPerformanceCounter(&n);
    return (unsigned long long)(n.QuadPart / (f.QuadPart / 1000000));
}

static GCM_NOINLINE GCM_COLD void gcm_ref_publish_log(u32 val)
{
    static unsigned long _n = 0;
    if (++_n <= 24)
        fprintf(stderr, "[refpub] t=%lluus #%lu wrote 0x%08X -> readback 0x%08X\n",
                ps3_qpc_us(), _n, val, vm_read32(GCM_CONTROL_GUEST_ADDR + 8));
}
static GCM_FORCEINLINE int gcm_ref_publish_at(u32 h)
{
    const u32 val = s_ref_q[h & GCM_REF_QMASK];
    vm_write32(GCM_CONTROL_GUEST_ADDR + 8, val);
    /* stderr, deliberately: [DRAIN] uses printf and stdout is block-buffered
     * when redirected, so its interleaving with an stderr probe is not a
     * timeline. Same stream = same ordering. */
    if (__builtin_expect(s_gcm_ref_pub_log, 0)) gcm_ref_publish_log(val);
    GCM_ATOMIC_STORE_REL_U32(&s_ref_qhead, h + 1u);
    g_gcm_ref_pub_count++;
    return 1;
}

static int gcm_ref_publish_one(void)
{
    const u32 h = GCM_ATOMIC_LOAD_RELX_U32(&s_ref_qhead);
    if (h == GCM_ATOMIC_LOAD_ACQ_U32(&s_ref_qtail)) return 0;
    return gcm_ref_publish_at(h);
}

/* Read-driven fence publication. cellGcmFinish / FIFO-space waits spin-read the
 * ref register (GCM_CONTROL+8). The 60 Hz present-thread ticker publishes only
 * one queued fence per frame, so when present overruns during heavy boot load
 * the tick rate -- and thus fence publication -- collapses and an equality-
 * waiter stalls seconds per fence (the [finspin] boot crawl; the game is not
 * deadlocked, just starved). Let the spinning reader drive publication too:
 * this is called from vm_read32 on each ref read, advancing one queued fence,
 * globally paced to at most one per millisecond so every value stays visible
 * >= 1 ms to any equality-waiter (no skip-past). Decoupled from present, so a
 * wait makes progress even when the ticker is starved. Idempotent + additive:
 * it only ever publishes fences the ticker would eventually publish anyway. */
/* Serializes the FIFO walker between the 60 Hz present thread and the
 * poll-path below. TryAcquire on the poll path avoids re-entrancy (the walker
 * itself performs guest reads) and never blocks a spinning game thread. */
static SRWLOCK s_gcm_fifo_lock = SRWLOCK_INIT;
static void gcm_rsx_process_fifo_unlocked(void);

/* Kick event: a game thread whose fence wait finds the queue DRY signals the
 * present thread to run the FIFO walker NOW instead of on its next 16 ms
 * tick. A movie frame issues ~46 one-ahead cellGcmFinish waits; paying a
 * 16 ms tick per fence was ~0.75 s/frame (the 2 FPS intro). The walker (and
 * the D3D12 backend it feeds) stays on the present thread -- running it from
 * the polling game thread killed the process silently. */
static HANDLE s_gcm_kick_ev = NULL;
static INIT_ONCE s_gcm_kick_once = INIT_ONCE_STATIC_INIT;
static volatile LONG s_gcm_kick_pending = 0;
static BOOL CALLBACK gcm_kick_init(PINIT_ONCE once, PVOID param, PVOID* context)
{
    (void)once; (void)param; (void)context;
    s_gcm_kick_ev = CreateEventA(NULL, FALSE, FALSE, NULL);
    return s_gcm_kick_ev != NULL;
}
void* cellGcm_fifo_kick_event(void)
{
    InitOnceExecuteOnce(&s_gcm_kick_once, gcm_kick_init, NULL, NULL);
    return (void*)s_gcm_kick_ev;
}

/* The present thread's idle wait. It used to be a flat Sleep(4), which meant
 * the kick above was created, signalled -- and waited on by nobody, so a
 * starved guest still paid the full tick. Waiting here instead costs nothing
 * when no one kicks (the timeout is the old sleep) and drains immediately when
 * someone does. */
/* v28: guest store to the FIFO put register while the present thread idles
 * in cellGcm_fifo_kick_wait -> wake it now (called from ppu_loader vm_write32). */
volatile long g_rsx_idle_wait = 0;
int v243c_rfbound_on(void);                    /* v243C RFBOUND (defined below) */
extern volatile long long g_v243c_st[16];
static volatile long long g_v243c_last_put_qpc;
static int s_v243c_on = -1;
static GCM_NOINLINE GCM_COLD int v243c_rfbound_on_init(void)
{
    const char* e = getenv("RFBOUND");
    const int v = (e && *e == '1') ? 1 : 0;
    s_v243c_on = v;
    return v;
}
static GCM_FORCEINLINE int v243c_rfbound_on_fast(void)
{
    const int v = s_v243c_on;
    if (__builtin_expect(v < 0, 0)) return v243c_rfbound_on_init();
    return v;
}
void cellGcm_put_kick(void)
{
    if (__builtin_expect(v243c_rfbound_on_fast(), 0)) {   /* v243C RFBOUND: guest put stores */
        LARGE_INTEGER q; QueryPerformanceCounter(&q); g_v243c_last_put_qpc = q.QuadPart; g_v243c_st[0]++; }
    /* Keep kicks made BETWEEN the last drain and entering the wait. Testing
     * idle alone lost that notification and added a full 4ms timeout. Coalesce
     * active-period stores so we do not issue a kernel call for every PUT. */
    if (!GCM_ATOMIC_LOAD_RELX_U32(&s_gcm_kick_pending) &&
        !InterlockedExchange(&s_gcm_kick_pending, 1)) {
        HANDLE ev = (HANDLE)GCM_ATOMIC_LOAD_ACQ_PTR(&s_gcm_kick_ev);
        if (__builtin_expect(!ev, 0)) ev = (HANDLE)cellGcm_fifo_kick_event();
        if (ev) SetEvent(ev);
    }
}
void cellGcm_fifo_kick_wait(unsigned ms)
{
    const int on = (gcm_diag_mask() & GCM_DIAG_FIFO_KICK) ? 1 : 0;
    HANDLE ev = NULL;
    if (__builtin_expect(on, 1)) {
        ev = (HANDLE)GCM_ATOMIC_LOAD_ACQ_PTR(&s_gcm_kick_ev);
        if (__builtin_expect(!ev, 0)) ev = (HANDLE)cellGcm_fifo_kick_event();
    }
    if (ev) {
        InterlockedExchange(&s_gcm_kick_pending, 0);
        WaitForSingleObject(ev, ms);
    }
    else    Sleep(ms);
}


/* Serializes fence publication between the present ticker and every guest
 * thread poll-reading the ref register (REFPOLL default-on made this path
 * multi-threaded; the SPSC queue head raced and publication order broke --
 * boot froze with all threads parked on fences that were never published in
 * order). TryAcquire: a contended poll just reads the current ref. */
/* v207: where the FIFO thread is (main.cpp frame_clock + rf_wait_pumping): 0 other, 1 idle kick wait, 2 walking the FIFO,
 * 3 present/hand-off, 4 window pump, 5 waiting for the render thread. [REFPOLL] splits dry polls by it. */
volatile int g_fifo_where = 0;

/* v243C RFBOUND=1 (default off: nothing below runs): wall time the MAIN guest thread spends in its fence poll loops
 * (func_001167C4 usleep(5) on ctrl->ref), split by what the FIFO thread was doing at each poll (g_fifo_where; 6 = the
 * FIFO thread waits for the GPU of frame N-1, set by the backend while RFBOUND is on). Consecutive main-thread polls
 * less than 200 us apart count as waiting. Read per frame by the backend's [RFBOUND] report. */
volatile long long g_v243c_fence_qpc[8];
volatile int g_v243c_fifo_gpuwait = 0;
/* [0] guest put stores, [1] main fence waits begun, [2] FIFO backlog bytes (put - get) at wait start, [3] QPC since the
 * last put store at wait start, [4] QPC the FIFO walker spun in NV406E ACQUIRE (SPU label waits), [5] the part of [4]
 * while the main thread was in a fence wait, [6] ACQUIRE spins, [7] QPC of the main thread's last fence poll,
 * [8] QPC from a put store until the walker drained it (get == put), [9] the walker's time inside the FIFO walk in
 * that window, [10] such windows */
volatile long long g_v243c_st[16];
int v243c_rfbound_on(void)
{
    return v243c_rfbound_on_fast();
}
static volatile long long g_v243c_last_put_qpc = 0;
static GCM_NOINLINE GCM_COLD void v243c_fence_note(void)
{
    extern int ps3_hz_is_main(void);
    if (!ps3_hz_is_main()) return;
    static LARGE_INTEGER f; static LONGLONG last = 0, thr = 0;
    if (!f.QuadPart) { QueryPerformanceFrequency(&f); thr = f.QuadPart / 5000; }   /* 200 us */
    LARGE_INTEGER now; QueryPerformanceCounter(&now);
    if (last && now.QuadPart - last < thr) {
        int w = g_fifo_where & 7;
        if (w == 5 && g_v243c_fifo_gpuwait) w = 6;
        g_v243c_fence_qpc[w] += now.QuadPart - last;
    } else {   /* a new wait begins: how far behind is the walker, how long since the guest published commands? */
        const u32 put = vm_read32(GCM_CONTROL_GUEST_ADDR + 0);
        const u32 back = put - s_fifo_getoff;
        g_v243c_st[1]++;
        if (back < 0x01000000u) g_v243c_st[2] += back;
        if (g_v243c_last_put_qpc) g_v243c_st[3] += now.QuadPart - g_v243c_last_put_qpc;
    }
    last = now.QuadPart;
    g_v243c_st[7] = now.QuadPart;
}
/* v247: ref-poll telemetry is gathered per thread and folded into the shared
 * 10 s counters in batches. The old fast path did two shared-memory RMWs per
 * poll of ctrl->ref, so a spinning PPU thread bounced diagnostic cache lines
 * off every other poller on every iteration. */
#define GCM_REF_STAT_FLUSH 128u
typedef struct {
    unsigned long long polls, queued, depth;   /* dry = polls - queued */
    unsigned long long dry_where[8];
} gcm_ref_poll_tls_t;
static _Thread_local gcm_ref_poll_tls_t t_ref_poll_stats;
static unsigned long long s_rp_polls, s_rp_queued, s_rp_dry, s_rp_depth;
static unsigned long long s_rp_dry_where[8];

static GCM_NOINLINE void gcm_ref_poll_flush_tls(void)
{
    gcm_ref_poll_tls_t* const t = &t_ref_poll_stats;
    const unsigned long long p = t->polls;
    if (!p) return;
    const unsigned long long q = t->queued;
    const unsigned long long d = p - q;
    GCM_ATOMIC_ADD_RELX_U64(&s_rp_polls, p);
    if (q) GCM_ATOMIC_ADD_RELX_U64(&s_rp_queued, q);
    if (d) GCM_ATOMIC_ADD_RELX_U64(&s_rp_dry, d);
    if (t->depth)  GCM_ATOMIC_ADD_RELX_U64(&s_rp_depth, t->depth);
    for (int k = 0; k < 8; k++)
        if (t->dry_where[k]) GCM_ATOMIC_ADD_RELX_U64(&s_rp_dry_where[k], t->dry_where[k]);
    memset(t, 0, sizeof(*t));
}

static LARGE_INTEGER s_ref_poll_freq;
static LONGLONG s_ref_rep_interval = 0;
static LONGLONG s_ref_last_pub;
static LONGLONG s_ref_gap_base = -1, s_ref_gap_ab = -1;
static LONGLONG s_ref_next_rep = 0;

static GCM_NOINLINE void gcm_ref_report_10s(LONGLONG now, LONGLONG min_gap)
{
    extern volatile int g_ab_mask;
    gcm_ref_poll_flush_tls();
    const unsigned long long polls = GCM_ATOMIC_XCHG_RELX_U64(&s_rp_polls, 0ull);
    const unsigned long long queued = GCM_ATOMIC_XCHG_RELX_U64(&s_rp_queued, 0ull);
    const unsigned long long dryc = GCM_ATOMIC_XCHG_RELX_U64(&s_rp_dry, 0ull);
    const unsigned long long depth = GCM_ATOMIC_XCHG_RELX_U64(&s_rp_depth, 0ull);
    unsigned long long wh[8];
    for (int k = 0; k < 8; k++) wh[k] = GCM_ATOMIC_XCHG_RELX_U64(&s_rp_dry_where[k], 0ull);
    fprintf(stderr, "[REFPOLL] 10s: %llu ref polls, %.1f%% with a drained fence queued (mean depth %.2f), %.1f%% dry (FIFO behind); gap %lld us (ab mask %d)%c",
            polls, polls ? 100.0 * queued / polls : 0.0, queued ? (double)depth / queued : 0.0,
            polls ? 100.0 * dryc / polls : 0.0, (long long)(min_gap * 1000000 / s_ref_poll_freq.QuadPart), g_ab_mask, 10);
    { unsigned long long tw = 0; for (int k = 0; k < 8; k++) tw += wh[k]; if (!tw) tw = 1;
      fprintf(stderr, "[REFPOLL] v207 dry polls by FIFO-thread state: walking %.1f%% | render-thread wait %.1f%% | present %.1f%% | idle %.1f%% | pump %.1f%% | other %.1f%%%c",
              100.0 * wh[2] / tw, 100.0 * wh[5] / tw, 100.0 * wh[3] / tw, 100.0 * wh[1] / tw,
              100.0 * wh[4] / tw, 100.0 * wh[0] / tw, 10); }
    s_ref_next_rep = now + s_ref_rep_interval;
}

static GCM_NOINLINE void cellGcm_ref_on_poll_publish(LARGE_INTEGER now, LONGLONG base)
{
    extern volatile int g_ab_mask;
    if (!TryAcquireSRWLockExclusive(&s_ref_pub_lock))
        return;
    if (__builtin_expect(!s_ref_poll_freq.QuadPart, 0)) {
        QueryPerformanceFrequency(&s_ref_poll_freq);
        s_ref_rep_interval = s_ref_poll_freq.QuadPart * 10;
    }
    /* v85: gap configurable (GCM_REF_GAP_US, default 200). inFamous' frame-begin fence wait
     * (func_001167C4, usleep(5) loop on ctrl->ref) is an INEQUALITY wait, so a backlog of
     * queued fences published 200 us apart is pure latency on the main thread. PS3_AB phase
     * mask 1 uses GCM_REF_GAP_AB_US (default 10). [REFPOLL] says which limit applies:
     * "queued" polls = a drained fence was waiting for the pacing gap, "dry" = the FIFO
     * walker had not reached the fence yet. */
    LONGLONG min_gap;
    if (__builtin_expect(base < 0, 0)) {
        const char* e = getenv("GCM_REF_GAP_US"); long us = e ? atol(e) : 10;
        const char* a = getenv("GCM_REF_GAP_AB_US"); long ua = a ? atol(a) : 10;
        const LONGLONG ab = (LONGLONG)ua * s_ref_poll_freq.QuadPart / 1000000;
        const LONGLONG gb = (LONGLONG)us * s_ref_poll_freq.QuadPart / 1000000;
        fprintf(stderr, "[REFPOLL] v85 fence publication gap %ld us (A/B phase 1: %ld us)%c", us, ua, 10);
        GCM_ATOMIC_STORE_RELX_I64(&s_ref_gap_ab, ab);
        GCM_ATOMIC_STORE_REL_I64(&s_ref_gap_base, gb);
        min_gap = (g_ab_mask == 1) ? ab : gb;
    } else {
        min_gap = (g_ab_mask == 1) ? GCM_ATOMIC_LOAD_RELX_I64(&s_ref_gap_ab) : base;
    }
    const u32 h = GCM_ATOMIC_LOAD_RELX_U32(&s_ref_qhead);
    const u32 t = GCM_ATOMIC_LOAD_ACQ_U32(&s_ref_qtail);
    const u32 dep = t - h;
    int dry = 0;
    if (dep) {
        if (now.QuadPart - GCM_ATOMIC_LOAD_RELX_I64(&s_ref_last_pub) >= min_gap && gcm_ref_publish_at(h)) {
            GCM_ATOMIC_STORE_RELX_I64(&s_ref_last_pub, now.QuadPart);
            dry = (dep == 1u);
        }
    } else {
        dry = 1;
    }
    if (__builtin_expect(!s_ref_next_rep, 0)) s_ref_next_rep = now.QuadPart + s_ref_rep_interval;
    else if (__builtin_expect(now.QuadPart >= s_ref_next_rep, 0)) gcm_ref_report_10s(now.QuadPart, min_gap);
    ReleaseSRWLockExclusive(&s_ref_pub_lock);
    if (dry) {
        if (__builtin_expect(GCM_ATOMIC_LOAD_RELX_U32(&s_gcm_kick_pending) == 0u, 0)) {
            HANDLE ev = (HANDLE)GCM_ATOMIC_LOAD_ACQ_PTR(&s_gcm_kick_ev);
            if (ev && !InterlockedExchange(&s_gcm_kick_pending, 1))
                SetEvent(ev);       /* dry: coalesce wakeups to the present thread */
        }
    }
}

static GCM_NOINLINE void cellGcm_ref_on_poll_slow(u32 h0, u32 t0)
{
    /* Pace: leave each published value observable for >= ~200us of spins
     * (equality-waiters at any poll rate see every value; still ~5000/s so
     * loading's fence storms clear in seconds, not minutes). */
    extern volatile int g_ab_mask;

    LARGE_INTEGER now; QueryPerformanceCounter(&now);
    const LONGLONG base = GCM_ATOMIC_LOAD_ACQ_I64(&s_ref_gap_base);
    const u32 dep0 = t0 - h0;
    gcm_ref_poll_tls_t* const ts = &t_ref_poll_stats;
    const unsigned long long np = ++ts->polls;
    if (dep0) { ts->queued++; ts->depth += dep0; }
    else { ts->dry_where[g_fifo_where & 7]++; }
    if (__builtin_expect(np >= GCM_REF_STAT_FLUSH, 0)) gcm_ref_poll_flush_tls();

    /* Fast reject before taking the publication lock: a drained fence is
     * queued but the pacing gap has not elapsed yet. This is the common case
     * while a PPU fence spin polls ctrl->ref; it needs neither the SRW lock
     * nor the full publish path. */
    if (__builtin_expect(base >= 0, 1) && dep0) {
        const LONGLONG min_gap = (g_ab_mask == 1) ? GCM_ATOMIC_LOAD_RELX_I64(&s_ref_gap_ab) : base;
        if (now.QuadPart - GCM_ATOMIC_LOAD_RELX_I64(&s_ref_last_pub) < min_gap)
            return;
    }
    cellGcm_ref_on_poll_publish(now, base);
}

static GCM_NOINLINE GCM_COLD void gcm_ref_kick_wake(void)
{
    if (GCM_ATOMIC_LOAD_RELX_U32(&s_gcm_kick_pending) == 0u) {
        HANDLE ev = (HANDLE)GCM_ATOMIC_LOAD_ACQ_PTR(&s_gcm_kick_ev);
        if (ev && !InterlockedExchange(&s_gcm_kick_pending, 1))
            SetEvent(ev);
    }
}

static GCM_NOINLINE GCM_COLD void gcm_ref_dry_flush(void)
{
    gcm_ref_poll_flush_tls();
    gcm_ref_kick_wake();
}

static GCM_NOINLINE GCM_COLD void gcm_ref_on_poll_rfbound(void)
{
    v243c_fence_note();   /* v243C RFBOUND */
    const u32 h = GCM_ATOMIC_LOAD_RELX_U32(&s_ref_qhead);
    const u32 t = GCM_ATOMIC_LOAD_ACQ_U32(&s_ref_qtail);
    cellGcm_ref_on_poll_slow(h, t);
}

void cellGcm_ref_on_poll(void);

static GCM_NOINLINE GCM_COLD void gcm_ref_on_poll_init(void)
{
    v243c_rfbound_on_init();
    cellGcm_ref_on_poll();
}

void cellGcm_ref_on_poll(void)
{
    const int rf = s_v243c_on;
    if (__builtin_expect(rf != 0, 0)) {
        if (rf < 0) gcm_ref_on_poll_init();
        else        gcm_ref_on_poll_rfbound();
        return;
    }
    /* Common spin state: the fence queue is empty. Skip the SRW lock, QPC
     * read, and shared diagnostic counters; keep the kick fence intact so
     * wakeup ordering is preserved. */
    const u32 h = GCM_ATOMIC_LOAD_RELX_U32(&s_ref_qhead);
    const u32 t = GCM_ATOMIC_LOAD_ACQ_U32(&s_ref_qtail);
    if (__builtin_expect(h == t, 1)) {
        gcm_ref_poll_tls_t* const ts = &t_ref_poll_stats;
        const unsigned long long np = ++ts->polls;
        ts->dry_where[g_fifo_where & 7]++;
        if (__builtin_expect(np >= GCM_REF_STAT_FLUSH, 0)) {
            gcm_ref_dry_flush();
            return;
        }
        if (__builtin_expect(GCM_ATOMIC_LOAD_RELX_U32(&s_gcm_kick_pending) == 0u, 0)) {
            gcm_ref_kick_wake();
            return;
        }
        return;
    }
    cellGcm_ref_on_poll_slow(h, t);
}

/* v221C DCOAL: coalesce the 256-index words of one DRAW_INDEX_ARRAY packet (see the GCM_GEN_FAST loop below). */
unsigned long long g_gcm_dcoal_runs = 0, g_gcm_dcoal_words = 0;   /* read + reset by the D3D12 [DCOAL] report */
static int s_gcm_dcoal_on = -1;
static GCM_NOINLINE GCM_COLD int gcm_dcoal_init(void)
{
    extern volatile int g_rsx_dcoal_ok;   /* rsx_commands.c: set by a back end that takes counts > 256 */
    const char* e = getenv("DCOAL");
    const int on = (e && *e == '0') ? 0 : 1;
    s_gcm_dcoal_on = on;
    fprintf(stderr, "[DCOAL] v221C DRAW_INDEX_ARRAY run coalescing: %s (DCOAL=0 off; ABX 0x100000 = off; back end %s)%c",
            on ? "ON" : "off", g_rsx_dcoal_ok ? "ready" : "NOT ready", 10);
    return on;
}
static GCM_FORCEINLINE int gcm_dcoal_active_abx(const int abx)
{
    extern volatile int g_rsx_dcoal_ok;
    const int on = s_gcm_dcoal_on;
    if (__builtin_expect(on < 0, 0)) return gcm_dcoal_init() && g_rsx_dcoal_ok && !(abx & 0x100000);
    return on && g_rsx_dcoal_ok && !(abx & 0x100000);
}
static int gcm_dcoal_active(void)
{
    extern volatile int g_abx;
    return gcm_dcoal_active_abx(g_abx);
}
void cellGcm_rsx_process_fifo(void)
{
    AcquireSRWLockExclusive(&s_gcm_fifo_lock);
    gcm_rsx_process_fifo_unlocked();
    ReleaseSRWLockExclusive(&s_gcm_fifo_lock);
}

static __attribute__((noinline)) int gcm_fifo_handle_flip_word(u32 w, u32 getoff, u32 put)
{
    if ((w & 0xFFFFFF00u) == GCM_FLIP_NOTE) {   /* v62: flip position marker (no-op for the RSX) */
        u32 id = w & 7u;
        if (s_display_buffer_set[id]) g_gcm_fifo_flip_off = s_display_buffers[id].offset;
        { static int once = 0; if (!once) { once = 1;
            fprintf(stderr, "[GCM] v62 ordered flips: first FIFO flip marker reached (buffer %u)%c", id, 10); } }
        return 0;
    }
    extern s32 cellGcmSetFlipCommand(u32 bufferId);
    { static unsigned long long flips = 0;
      const int dbg = (gcm_diag_mask() & GCM_DIAG_FLIPCOUNT) ? 1 : 0;
      if (dbg && (++flips <= 8ull || (flips % 200ull) == 0))
          fprintf(stderr, "[flipword] %llu FIFO flip words decoded%c", flips, 10); }
    if ((w & 0xFFFFFF00u) == GCM_FLIP_MARKER) {
        s_current_display_buffer_id = w & 7u;
        if (s_display_buffer_set[w & 7u]) g_gcm_fifo_flip_off = s_display_buffers[w & 7u].offset;
        s_flip_pending = 1;
        s_flip_request_count++;
    } else {
        cellGcmSetFlipCommand(w & 0xFFu);
    }
    if (put < getoff || put - getoff < GCM_FIFO_CATCHUP_BYTES)
        return 1;
    return 0;
}

/* Blocking NV406E acquire wait: the common path below only reads the label
 * and checks it already matches, so keep the clock/QPC/yield loop and its
 * static configuration out of gcm_fifo_handle_sema's frame and registers.
 * Returns 1 if the caller must stop draining (label still behind and the
 * timeout has not expired), 0 to continue with the next method. */
static GCM_NOINLINE GCM_COLD int gcm_fifo_handle_sema_wait(u32 getoff, u32 la, u32 v, u32 cur_val)
{
    static LARGE_INTEGER s_sema_freq;
    static LONGLONG s_sema_wait_ticks = 0;
    static LONGLONG s_sema_rf_thr = 0;
    static int blk = -1; static long tmo = 50;
    static u32 w_get = 0xFFFFFFFFu; static clock_t w_t0 = 0;
    static unsigned long n_wait = 0, n_tmo = 0;
    if (__builtin_expect(blk < 0, 0)) {
        const char* e = getenv("GCM_SEMA_ACQUIRE"); blk = e ? atoi(e) : 1;
        const char* t = getenv("GCM_SEMA_TIMEOUT"); if (t && *t) tmo = atol(t);
        fprintf(stderr, "[SEMA] v50 acquire waits %s (timeout %ld ms)%c", blk ? "ON" : "OFF", tmo, 10);
    }
    if (!blk) return 0;
    const clock_t now = clock();
    if (w_get != getoff) {
        w_get = getoff; w_t0 = now; n_wait++;
        if (n_wait <= 6 || (n_wait % 20000) == 0)
            fprintf(stderr, "[SEMA] acquire #%lu waits: label 0x%X has 0x%08X, want 0x%08X (%lu timeouts)%c",
                    n_wait, la, cur_val, v, n_tmo, 10);
    }
    for (int _p = 0; _p < 64; _p++) {
        cur_val = vm_read32(la);
        if (cur_val == v) break;
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
    }
    if (cur_val != v) {
        if (__builtin_expect(!s_sema_freq.QuadPart, 0)) {
            QueryPerformanceFrequency(&s_sema_freq);
            s_sema_wait_ticks = (s_sema_freq.QuadPart * 1500LL) / 1000000LL;
            s_sema_rf_thr = s_sema_freq.QuadPart / 5000LL;
        }
        LARGE_INTEGER a, b;
        QueryPerformanceCounter(&a);
        const LONGLONG limit = a.QuadPart + s_sema_wait_ticks;
        do {
            cur_val = vm_read32(la);
            if (cur_val == v) break;
            SwitchToThread();
            QueryPerformanceCounter(&b);
        } while (b.QuadPart < limit);
        if (__builtin_expect(v243c_rfbound_on_fast(), 0)) {
            QueryPerformanceCounter(&b);
            const long long d = b.QuadPart - a.QuadPart;
            g_v243c_st[4] += d; g_v243c_st[6]++;
            if (a.QuadPart - g_v243c_st[7] < s_sema_rf_thr) g_v243c_st[5] += d;
        }
    }
    if (cur_val == v) { w_get = 0xFFFFFFFFu; return 0; }
    if ((long)(now - w_t0) * 1000L / (long)CLOCKS_PER_SEC < tmo) return 1;
    n_tmo++;
    if (n_tmo <= 8) fprintf(stderr, "[SEMA] acquire timed out after %ld ms: label 0x%X has 0x%08X, want 0x%08X -- skipped%c",
                            tmo, la, cur_val, v, 10);
    w_get = 0xFFFFFFFFu;
    return 0;
}

static GCM_NOINLINE int gcm_fifo_handle_sema(u32 getoff, u32 type, u32 method, u32 count)
{
    const int recdbg = (gcm_diag_mask() & GCM_DIAG_RECDBG) ? 1 : 0;
    u32 cur_page = 0xFFFFFFFFu, cur_ea_base = 0;
    for (u32 i = 0; i < count; i++) {
        const u32 io = getoff + 4u + i * 4u;
        const u32 pg = io >> 20;
        u32 dea;
        if (__builtin_expect(pg == cur_page, 1)) {
            dea = cur_ea_base | (io & 0xFFFFFu);
        } else {
            dea = gcm_io2ea(io);
            if (!dea) break;
            cur_page = pg;
            cur_ea_base = dea & ~0xFFFFFu;
        }
        const u32 m = (type == 0) ? method + i * 4u : method;
        const u32 v = vm_read32(dea);
        const u32 la = GCM_LABEL_GUEST_BASE + (s_sema_offset & 0xFFFFu);
        { static int sn = 0;
          if (__builtin_expect(recdbg && (sn < 12 && sn++ < 12), 0))
              fprintf(stderr, "[SEMA] m=0x%02X v=0x%08X off=0x%X\n", m, v, s_sema_offset); }
        if (m == 0x64u) {
            s_sema_offset = v;
        } else if (m == 0x6Cu) {
            extern void (*g_rsx_vtx_sync)(void);
            if (g_rsx_vtx_sync) g_rsx_vtx_sync();
            vm_write32(la, v);
        } else if (m == 0x68u) {
            extern void rsx_ww_bump(void);
            static unsigned long s_acq = 0;
            u32 cur_val = vm_read32(la);
            if (__builtin_expect(((++s_acq) & 0x3FFFu) == 1, 0))
                fprintf(stderr, "[SEMA] NV406E acquire #%lu: label 0x%X = 0x%08X, want 0x%08X%c", s_acq, la, cur_val, v, 10);
            rsx_ww_bump();
            if (__builtin_expect(cur_val != v, 0) &&
                gcm_fifo_handle_sema_wait(getoff, la, v, cur_val))
                return 1;
        }
    }
    return 0;
}

extern u32 g_rsx_last_reference;

static __attribute__((noinline)) void gcm_fifo_handle_generic_slow(rsx_state* st, u32 getoff, u32 type, u32 subch, u32 method, u32 count)
{
    static int s1_2d = -1;
    if (s1_2d < 0) { const char* e = getenv("GCM_SUBCH1_2D"); s1_2d = e ? atoi(e) : 0; }
    for (u32 i = 0; i < count; i++) {
        u32 dea = gcm_io2ea(getoff + 4u + i * 4u);
        if (!dea) break;
        u32 m = (type == 0) ? method + i * 4u : method;
        u32 v = vm_read32(dea);
        if (subch == 7 && m == 0x0B00u) {
            extern void rsx_raise_user_cmd(u32 arg);
            rsx_raise_user_cmd(v);
            continue;
        }
        const u32 mfull = (subch << 13) | m;
        if (mfull == 0xEB00u || mfull == 0xEB04u) {
            cellGcmQueueUserCommand(v);
        } else if (mfull == 0xE920u || mfull == 0xE924u) {
            cellGcmSetFlipCommand(v & 7u);
        } else if (subch == 0 || (subch == 1 && !s1_2d)) {
            rsx_process_method(st, m, v);
            if (m == 0x50u) gcm_ref_push_at(g_rsx_last_reference, getoff);
            if (m == 0x1800u) {
                const u32 idx = (v & 0xFFFFFFu) / 16u;
                { static int rn = 0; if (rn < 6) { rn++; printf("[GET_REPORT] type=%u idx=%u%c", v >> 24, idx, 10); } }
                if (idx < CELL_GCM_MAX_REPORT_COUNT) {
                    s_report_data[idx].timestamp = get_timestamp_ns();
                    s_report_data[idx].value = (v >> 24) == 1u ? 0xFFFFu : 0u;
                }
            }
        } else {
            gcm_2d_method(subch, m, v);
        }
    }
}

static __attribute__((noinline)) void gcm_fifo_handle_misc_args(rsx_state* st, u32 getoff, u32 type, u32 method, u32 count, const u8* args)
{
    for (u32 i = 0; i < count; i++) {
        const u32 m = (type == 0) ? method + i * 4u : method;
        const u32 d = gcm_read_be32_direct(args + 4u * i);
        rsx_process_method(st, m, d);
        if (m == 0x50u) gcm_ref_push_at(g_rsx_last_reference, getoff);
        else if (m == 0x1800u) {
            const u32 idx = (d & 0xFFFFFFu) / 16u;
            { static int rn = 0; if (rn < 6) { rn++; printf("[GET_REPORT] type=%u idx=%u%c", d >> 24, idx, 10); } }
            if (idx < CELL_GCM_MAX_REPORT_COUNT) {
                s_report_data[idx].timestamp = get_timestamp_ns();
                s_report_data[idx].value = (d >> 24) == 1u ? 0xFFFFu : 0u;
            }
        }
    }
}

static GCM_NOINLINE void gcm_fifo_copy_tconst_scalar(rsx_state* GCM_RESTRICT const st, u32 method, u32 count, const u8* const p)
{
    for (u32 i = 0; i < count; i++) {
        const u32 d = gcm_read_be32_direct(p + 4u * i);
        const u32 m = method + 4u * i;
        if (m == 0x1EFCu) { st->transform_constant_load = d; continue; }
        const u32 reg = (m - 0x1F00u) >> 2;
        const u32 slot = st->transform_constant_load + (reg >> 2), lane = reg & 3u;
        if (slot < RSX_MAX_VERTEX_CONSTANTS) {
            u32 old_bits;
            memcpy(&old_bits, &st->vertex_constants[slot][lane], 4);
            if (old_bits != d) {
                memcpy(&st->vertex_constants[slot][lane], &d, 4);
                if (!st->vertex_constants_dirty) {
                    st->vertex_constants_lo = slot; st->vertex_constants_hi = slot;
                    st->vertex_constants_dirty = 1;
                } else {
                    if (slot < st->vertex_constants_lo) st->vertex_constants_lo = slot;
                    if (slot > st->vertex_constants_hi) st->vertex_constants_hi = slot;
                }
            }
        }
    }
}

#ifdef GCM_TC_VECTOR
#if defined(GCM_TC_NEON)
typedef uint8x16_t gcm_tcv;
static GCM_FORCEINLINE gcm_tcv gcm_tcv_load(const u8* p) { return vld1q_u8((const uint8_t*)p); }
static GCM_FORCEINLINE gcm_tcv gcm_tcv_bswap(gcm_tcv v) { return vrev32q_u8(v); }
static GCM_FORCEINLINE void gcm_tcv_store(u32* p, gcm_tcv v) { vst1q_u8((uint8_t*)p, v); }
static GCM_FORCEINLINE u32 gcm_tcv_eqmask(gcm_tcv a, gcm_tcv b) {
    const uint32x4_t eq = vceqq_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b));
    const uint32x4_t w = {1u, 2u, 4u, 8u};
    return vaddvq_u32(vandq_u32(eq, w));
}
#elif defined(GCM_TC_SSE41_X86)
typedef __m128i gcm_tcv;
static GCM_FORCEINLINE gcm_tcv gcm_tcv_load(const u8* p) { return _mm_loadu_si128((const __m128i*)p); }
static GCM_FORCEINLINE gcm_tcv gcm_tcv_bswap(gcm_tcv v) {
    return _mm_shuffle_epi8(v, _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12));
}
static GCM_FORCEINLINE void gcm_tcv_store(u32* p, gcm_tcv v) { _mm_storeu_si128((__m128i*)p, v); }
static GCM_FORCEINLINE u32 gcm_tcv_eqmask(gcm_tcv a, gcm_tcv b) {
    return (u32)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(a, b)));
}
#else /* GCM_TC_SSE2_X86 */
typedef __m128i gcm_tcv;
static GCM_FORCEINLINE gcm_tcv gcm_tcv_load(const u8* p) { return _mm_loadu_si128((const __m128i*)p); }
static GCM_FORCEINLINE gcm_tcv gcm_tcv_bswap(gcm_tcv v) {
    const __m128i t = _mm_or_si128(_mm_slli_epi16(v, 8), _mm_srli_epi16(v, 8));
    const __m128i lo = _mm_shufflelo_epi16(t, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_shufflehi_epi16(lo, _MM_SHUFFLE(2, 3, 0, 1));
}
static GCM_FORCEINLINE void gcm_tcv_store(u32* p, gcm_tcv v) { _mm_storeu_si128((__m128i*)p, v); }
static GCM_FORCEINLINE u32 gcm_tcv_eqmask(gcm_tcv a, gcm_tcv b) {
    return (u32)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(a, b)));
}
#endif
#endif

static GCM_FORCEINLINE void gcm_fifo_copy_tconst(rsx_state* GCM_RESTRICT const st, u32 method, u32 count, const u8* const p, int drain_tv)
{
#ifdef GCM_TC_VECTOR
    if (__builtin_expect(drain_tv, 1)) {
        u32 i0 = 0, ld = st->transform_constant_load;
        if (method == 0x1EFCu) {
            ld = gcm_read_be32_direct(p);
            st->transform_constant_load = ld;
            if (__builtin_expect(ld >= RSX_MAX_VERTEX_CONSTANTS, 0)) return;
            i0 = 1u;
        } else if (__builtin_expect(ld >= RSX_MAX_VERTEX_CONSTANTS, 0)) {
            return;
        }
        const u32 r0 = (method + 4u * i0 - 0x1F00u) >> 2;
        const u32 base = ld * 4u + r0;
        u32 n = count - i0;
        if (__builtin_expect(base >= RSX_MAX_VERTEX_CONSTANTS * 4u, 0)) return;
        if (__builtin_expect(base + n > RSX_MAX_VERTEX_CONSTANTS * 4u, 0))
            n = RSX_MAX_VERTEX_CONSTANTS * 4u - base;
        if (__builtin_expect(!n, 0)) return;
        u32* const dst = (u32*)&st->vertex_constants[0][0] + base;
        const u8* const sp = p + 4u * i0;
        const u32 s_first = base >> 2;
        const u32 s_last  = (base + n - 1u) >> 2;
        /* Fast path when slots [s_first..s_last] are already inside the dirty range:
         * pure bswap+store with zero old-value loads, compares, or mask tracking. */
        if (st->vertex_constants_dirty &&
            s_first >= st->vertex_constants_lo && s_last <= st->vertex_constants_hi) {
            u32 k = 0;
#ifdef GCM_TC_VEC_X86
            if (n >= 8u) {
                const __m256i sw = _mm256_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
                                                    3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
                for (; k + 8u <= n; k += 8u) {
                    const __m256i nv = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sp + 4u * k)), sw);
                    _mm256_storeu_si256((__m256i*)(dst + k), nv);
                }
            }
#else
            for (; k + 8u <= n; k += 8u) {
                gcm_tcv_store(dst + k, gcm_tcv_bswap(gcm_tcv_load(sp + 4u * k)));
                gcm_tcv_store(dst + k + 4u, gcm_tcv_bswap(gcm_tcv_load(sp + 4u * (k + 4u))));
            }
#endif
            for (; k + 4u <= n; k += 4u)
                gcm_tcv_store(dst + k, gcm_tcv_bswap(gcm_tcv_load(sp + 4u * k)));
            for (; k < n; k++) dst[k] = gcm_read_be32_direct(sp + 4u * k);
            return;
        }

        u32 k = 0;
        u32 first_k = n, last_k = 0;
        u32 first_mask = 0u, last_mask = 0u;
#ifdef GCM_TC_VEC_X86
        if (n >= 8u) {
            const __m256i sw = _mm256_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
                                                3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
            for (; k + 8u <= n; k += 8u) {
                const __m256i nv = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sp + 4u * k)), sw);
                const __m256i ov = _mm256_loadu_si256((const __m256i*)(dst + k));
                const u32 eqm = (u32)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(nv, ov)));
                if (eqm != 0xFFu) {
                    const u32 neq = eqm ^ 0xFFu;
                    _mm256_storeu_si256((__m256i*)(dst + k), nv);
                    if (first_k == n) { first_k = k; first_mask = neq; }
                    last_k = k;
                    last_mask = neq;
                }
            }
        }
#endif
        for (; k + 4u <= n; k += 4u) {
            const gcm_tcv nv = gcm_tcv_bswap(gcm_tcv_load(sp + 4u * k));
            const gcm_tcv ov = gcm_tcv_load((const u8*)(dst + k));
            const u32 eqm = gcm_tcv_eqmask(nv, ov);
            if (eqm != 0xFu) {
                const u32 neq = eqm ^ 0xFu;
                gcm_tcv_store(dst + k, nv);
                if (first_k == n) { first_k = k; first_mask = neq; }
                last_k = k;
                last_mask = neq;
            }
        }
        for (; k < n; k++) {
            const u32 nv = gcm_read_be32_direct(sp + 4u * k);
            if (dst[k] != nv) {
                dst[k] = nv;
                if (first_k == n) { first_k = k; first_mask = 1u; }
                last_k = k;
                last_mask = 1u;
            }
        }
        if (first_k < n) {
            const u32 s0 = (base + first_k + (u32)__builtin_ctz(first_mask)) >> 2;
            const u32 s1 = (base + last_k + (31u - (u32)__builtin_clz(last_mask))) >> 2;
            if (!st->vertex_constants_dirty) {
                st->vertex_constants_lo = s0; st->vertex_constants_hi = s1;
                st->vertex_constants_dirty = 1;
            } else {
                if (s0 < st->vertex_constants_lo) st->vertex_constants_lo = s0;
                if (s1 > st->vertex_constants_hi) st->vertex_constants_hi = s1;
            }
        }
        return;
    }
#else
    (void)drain_tv;
#endif
    gcm_fifo_copy_tconst_scalar(st, method, count, p);
}

/* Zen 2 fast-walker SIMD backend: on GCC/Clang AVX2 builds, pin gcm_fifo_walk_fast
 * to SSE4.1 without AVX (zero YMM registers, zero vzeroupper transitions across
 * draw/begin/ref/cold calls). Non-AVX2 x86/MSVC/clang-cl use portable SSE4.1 _mm_*. */
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
#define GCM_WALK_TARGET __attribute__((target("sse4.1,no-avx")))
typedef char      gcm_v16b __attribute__((vector_size(16)));
typedef int       gcm_v4i  __attribute__((vector_size(16)));
typedef float     gcm_v4f  __attribute__((vector_size(16)));
typedef long long gcm_v2di __attribute__((vector_size(16)));
static GCM_FORCEINLINE GCM_WALK_TARGET u32 gcm_be32_w(const u8* p) {
    u32 raw; __builtin_memcpy(&raw, p, 4); return __builtin_bswap32(raw);
}
static GCM_FORCEINLINE GCM_WALK_TARGET gcm_v16b gcm_loadu16(const void* p) {
    gcm_v16b r; __builtin_memcpy(&r, p, 16); return r;
}
static GCM_FORCEINLINE GCM_WALK_TARGET void gcm_storeu16(void* p, gcm_v16b v) {
    __builtin_memcpy(p, &v, 16);
}
static GCM_FORCEINLINE GCM_WALK_TARGET gcm_v16b gcm_bswap16(gcm_v16b v) {
    static const gcm_v16b sw = {3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12};
    return __builtin_ia32_pshufb128(v, sw);
}
static GCM_FORCEINLINE GCM_WALK_TARGET int gcm_eq16_zero(gcm_v16b a, gcm_v16b b) {
    const gcm_v2di d = (gcm_v2di)(a ^ b);
    return __builtin_ia32_ptestz128(d, d);
}
static GCM_FORCEINLINE GCM_WALK_TARGET int gcm_diff_zero16(gcm_v16b d) {
    return __builtin_ia32_ptestz128((gcm_v2di)d, (gcm_v2di)d);
}
static GCM_FORCEINLINE GCM_WALK_TARGET u32 gcm_cmpeq_mask4(gcm_v16b a, gcm_v16b b) {
    const gcm_v4i eq = ((gcm_v4i)a == (gcm_v4i)b);
    return (u32)__builtin_ia32_movmskps((gcm_v4f)eq);
}
static GCM_FORCEINLINE GCM_WALK_TARGET gcm_v16b gcm_or16(gcm_v16b a, gcm_v16b b) {
    return a | b;
}
static GCM_FORCEINLINE GCM_WALK_TARGET int gcm_zero16(const void* p) {
    return gcm_diff_zero16(gcm_loadu16(p));
}
static GCM_FORCEINLINE GCM_WALK_TARGET GCM_MAYBE_UNUSED int gcm_zero32(const void* p) {
    const u8* const q = (const u8*)p;
    return gcm_diff_zero16(gcm_or16(gcm_loadu16(q), gcm_loadu16(q + 16)));
}
static GCM_FORCEINLINE GCM_WALK_TARGET GCM_MAYBE_UNUSED int gcm_zero64(const void* p) {
    const u8* const q = (const u8*)p;
    const gcm_v16b a = gcm_or16(gcm_loadu16(q),      gcm_loadu16(q + 16));
    const gcm_v16b b = gcm_or16(gcm_loadu16(q + 32), gcm_loadu16(q + 48));
    return gcm_diff_zero16(gcm_or16(a, b));
}
static GCM_FORCEINLINE GCM_WALK_TARGET GCM_MAYBE_UNUSED int gcm_zero128(const void* p) {
    const u8* const q = (const u8*)p;
    const gcm_v16b a = gcm_or16(gcm_loadu16(q),       gcm_loadu16(q + 16));
    const gcm_v16b b = gcm_or16(gcm_loadu16(q + 32),  gcm_loadu16(q + 48));
    const gcm_v16b c = gcm_or16(gcm_loadu16(q + 64),  gcm_loadu16(q + 80));
    const gcm_v16b d = gcm_or16(gcm_loadu16(q + 96),  gcm_loadu16(q + 112));
    return gcm_diff_zero16(gcm_or16(gcm_or16(a, b), gcm_or16(c, d)));
}
#define GCM_HAS_WALK_V16 1
#elif defined(GCM_TC_SSE41_X86)
#define GCM_WALK_TARGET
typedef __m128i gcm_v16b;
static GCM_FORCEINLINE u32 gcm_be32_w(const u8* p) { return gcm_read_be32_direct(p); }
static GCM_FORCEINLINE gcm_v16b gcm_loadu16(const void* p) { return _mm_loadu_si128((const __m128i*)p); }
static GCM_FORCEINLINE void gcm_storeu16(void* p, gcm_v16b v) { _mm_storeu_si128((__m128i*)p, v); }
static GCM_FORCEINLINE gcm_v16b gcm_bswap16(gcm_v16b v) {
    return _mm_shuffle_epi8(v, _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12));
}
static GCM_FORCEINLINE int gcm_eq16_zero(gcm_v16b a, gcm_v16b b) {
    const __m128i d = _mm_xor_si128(a, b);
    return _mm_testz_si128(d, d);
}
static GCM_FORCEINLINE int gcm_diff_zero16(gcm_v16b d) { return _mm_testz_si128(d, d); }
static GCM_FORCEINLINE u32 gcm_cmpeq_mask4(gcm_v16b a, gcm_v16b b) {
    return (u32)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(a, b)));
}
static GCM_FORCEINLINE gcm_v16b gcm_or16(gcm_v16b a, gcm_v16b b) {
    return _mm_or_si128(a, b);
}
static GCM_FORCEINLINE int gcm_zero16(const void* p) {
    return gcm_diff_zero16(gcm_loadu16(p));
}
static GCM_FORCEINLINE int gcm_zero32(const void* p) {
    const u8* const q = (const u8*)p;
    return gcm_diff_zero16(gcm_or16(gcm_loadu16(q), gcm_loadu16(q + 16)));
}
static GCM_FORCEINLINE int gcm_zero64(const void* p) {
    const u8* const q = (const u8*)p;
    const gcm_v16b a = gcm_or16(gcm_loadu16(q),      gcm_loadu16(q + 16));
    const gcm_v16b b = gcm_or16(gcm_loadu16(q + 32), gcm_loadu16(q + 48));
    return gcm_diff_zero16(gcm_or16(a, b));
}
static GCM_FORCEINLINE int gcm_zero128(const void* p) {
    const u8* const q = (const u8*)p;
    const gcm_v16b a = gcm_or16(gcm_loadu16(q),       gcm_loadu16(q + 16));
    const gcm_v16b b = gcm_or16(gcm_loadu16(q + 32),  gcm_loadu16(q + 48));
    const gcm_v16b c = gcm_or16(gcm_loadu16(q + 64),  gcm_loadu16(q + 80));
    const gcm_v16b d = gcm_or16(gcm_loadu16(q + 96),  gcm_loadu16(q + 112));
    return gcm_diff_zero16(gcm_or16(gcm_or16(a, b), gcm_or16(c, d)));
}
#define GCM_HAS_WALK_V16 1
#elif defined(GCM_TC_SSE2_X86)
#define GCM_WALK_TARGET
typedef __m128i gcm_v16b;
static GCM_FORCEINLINE u32 gcm_be32_w(const u8* p) { return gcm_read_be32_direct(p); }
static GCM_FORCEINLINE gcm_v16b gcm_loadu16(const void* p) { return _mm_loadu_si128((const __m128i*)p); }
static GCM_FORCEINLINE void gcm_storeu16(void* p, gcm_v16b v) { _mm_storeu_si128((__m128i*)p, v); }
static GCM_FORCEINLINE gcm_v16b gcm_bswap16(gcm_v16b v) {
    const __m128i t = _mm_or_si128(_mm_slli_epi16(v, 8), _mm_srli_epi16(v, 8));
    const __m128i lo = _mm_shufflelo_epi16(t, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_shufflehi_epi16(lo, _MM_SHUFFLE(2, 3, 0, 1));
}
static GCM_FORCEINLINE int gcm_diff_zero16(gcm_v16b d) {
    return _mm_movemask_epi8(_mm_cmpeq_epi8(d, _mm_setzero_si128())) == 0xFFFF;
}
static GCM_FORCEINLINE int gcm_eq16_zero(gcm_v16b a, gcm_v16b b) {
    return gcm_diff_zero16(_mm_xor_si128(a, b));
}
static GCM_FORCEINLINE u32 gcm_cmpeq_mask4(gcm_v16b a, gcm_v16b b) {
    return (u32)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(a, b)));
}
static GCM_FORCEINLINE gcm_v16b gcm_or16(gcm_v16b a, gcm_v16b b) {
    return _mm_or_si128(a, b);
}
static GCM_FORCEINLINE int gcm_zero16(const void* p) {
    return gcm_diff_zero16(gcm_loadu16(p));
}
static GCM_FORCEINLINE int gcm_zero32(const void* p) {
    const u8* const q = (const u8*)p;
    return gcm_diff_zero16(gcm_or16(gcm_loadu16(q), gcm_loadu16(q + 16)));
}
static GCM_FORCEINLINE int gcm_zero64(const void* p) {
    const u8* const q = (const u8*)p;
    const gcm_v16b a = gcm_or16(gcm_loadu16(q),      gcm_loadu16(q + 16));
    const gcm_v16b b = gcm_or16(gcm_loadu16(q + 32), gcm_loadu16(q + 48));
    return gcm_diff_zero16(gcm_or16(a, b));
}
static GCM_FORCEINLINE int gcm_zero128(const void* p) {
    const u8* const q = (const u8*)p;
    const gcm_v16b a = gcm_or16(gcm_loadu16(q),       gcm_loadu16(q + 16));
    const gcm_v16b b = gcm_or16(gcm_loadu16(q + 32),  gcm_loadu16(q + 48));
    const gcm_v16b c = gcm_or16(gcm_loadu16(q + 64),  gcm_loadu16(q + 80));
    const gcm_v16b d = gcm_or16(gcm_loadu16(q + 96),  gcm_loadu16(q + 112));
    return gcm_diff_zero16(gcm_or16(gcm_or16(a, b), gcm_or16(c, d)));
}
#define GCM_HAS_WALK_V16 1
#elif defined(GCM_TC_NEON)
#define GCM_WALK_TARGET
typedef uint8x16_t gcm_v16b;
static GCM_FORCEINLINE u32 gcm_be32_w(const u8* p) { return gcm_read_be32_direct(p); }
static GCM_FORCEINLINE gcm_v16b gcm_loadu16(const void* p) { return vld1q_u8((const uint8_t*)p); }
static GCM_FORCEINLINE void gcm_storeu16(void* p, gcm_v16b v) { vst1q_u8((uint8_t*)p, v); }
static GCM_FORCEINLINE gcm_v16b gcm_bswap16(gcm_v16b v) { return vrev32q_u8(v); }
static GCM_FORCEINLINE int gcm_diff_zero16(gcm_v16b d) {
    return vmaxvq_u32(vreinterpretq_u32_u8(d)) == 0u;
}
static GCM_FORCEINLINE int gcm_eq16_zero(gcm_v16b a, gcm_v16b b) {
    return gcm_diff_zero16(veorq_u8(a, b));
}
static GCM_FORCEINLINE u32 gcm_cmpeq_mask4(gcm_v16b a, gcm_v16b b) {
    const uint32x4_t eq = vceqq_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b));
    const uint32x4_t w = {1u, 2u, 4u, 8u};
    return vaddvq_u32(vandq_u32(eq, w));
}
static GCM_FORCEINLINE gcm_v16b gcm_or16(gcm_v16b a, gcm_v16b b) { return vorrq_u8(a, b); }
static GCM_FORCEINLINE int gcm_zero16(const void* p) {
    return gcm_diff_zero16(gcm_loadu16(p));
}
static GCM_FORCEINLINE int gcm_zero32(const void* p) {
    const u8* const q = (const u8*)p;
    return gcm_diff_zero16(gcm_or16(gcm_loadu16(q), gcm_loadu16(q + 16)));
}
static GCM_FORCEINLINE int gcm_zero64(const void* p) {
    const u8* const q = (const u8*)p;
    const gcm_v16b a = gcm_or16(gcm_loadu16(q),      gcm_loadu16(q + 16));
    const gcm_v16b b = gcm_or16(gcm_loadu16(q + 32), gcm_loadu16(q + 48));
    return gcm_diff_zero16(gcm_or16(a, b));
}
static GCM_FORCEINLINE int gcm_zero128(const void* p) {
    const u8* const q = (const u8*)p;
    const gcm_v16b a = gcm_or16(gcm_loadu16(q),       gcm_loadu16(q + 16));
    const gcm_v16b b = gcm_or16(gcm_loadu16(q + 32),  gcm_loadu16(q + 48));
    const gcm_v16b c = gcm_or16(gcm_loadu16(q + 64),  gcm_loadu16(q + 80));
    const gcm_v16b d = gcm_or16(gcm_loadu16(q + 96),  gcm_loadu16(q + 112));
    return gcm_diff_zero16(gcm_or16(gcm_or16(a, b), gcm_or16(c, d)));
}
#define GCM_HAS_WALK_V16 1
#else
#define GCM_WALK_TARGET
static GCM_FORCEINLINE u32 gcm_be32_w(const u8* p) { return gcm_read_be32_direct(p); }
static GCM_FORCEINLINE int gcm_zero16(const void* p) {
    u64 a, b;
    __builtin_memcpy(&a, p, 8);
    __builtin_memcpy(&b, (const u8*)p + 8, 8);
    return (a | b) == 0ull;
}
static GCM_FORCEINLINE int gcm_zero32(const void* p) {
    const u8* const q = (const u8*)p;
    u64 a, b, c, d;
    __builtin_memcpy(&a, q, 8);
    __builtin_memcpy(&b, q + 8, 8);
    __builtin_memcpy(&c, q + 16, 8);
    __builtin_memcpy(&d, q + 24, 8);
    return (a | b | c | d) == 0ull;
}
static GCM_FORCEINLINE int gcm_zero64(const void* p) {
    const u8* const q = (const u8*)p;
    u64 a, b, c, d, e, f, g, h;
    __builtin_memcpy(&a, q, 8);
    __builtin_memcpy(&b, q + 8, 8);
    __builtin_memcpy(&c, q + 16, 8);
    __builtin_memcpy(&d, q + 24, 8);
    __builtin_memcpy(&e, q + 32, 8);
    __builtin_memcpy(&f, q + 40, 8);
    __builtin_memcpy(&g, q + 48, 8);
    __builtin_memcpy(&h, q + 56, 8);
    return (a | b | c | d | e | f | g | h) == 0ull;
}
static GCM_FORCEINLINE int gcm_zero128(const void* p) {
    const u8* const q = (const u8*)p;
    u64 a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, t;
    __builtin_memcpy(&a, q,       8);
    __builtin_memcpy(&b, q + 8,   8);
    __builtin_memcpy(&c, q + 16,  8);
    __builtin_memcpy(&d, q + 24,  8);
    __builtin_memcpy(&e, q + 32,  8);
    __builtin_memcpy(&f, q + 40,  8);
    __builtin_memcpy(&g, q + 48,  8);
    __builtin_memcpy(&h, q + 56,  8);
    __builtin_memcpy(&i, q + 64,  8);
    __builtin_memcpy(&j, q + 72,  8);
    __builtin_memcpy(&k, q + 80,  8);
    __builtin_memcpy(&l, q + 88,  8);
    __builtin_memcpy(&m, q + 96,  8);
    __builtin_memcpy(&n, q + 104, 8);
    __builtin_memcpy(&o, q + 112, 8);
    __builtin_memcpy(&t, q + 120, 8);
    return (((a | b) | (c | d)) | ((e | f) | (g | h)) |
            ((i | j) | (k | l)) | ((m | n) | (o | t))) == 0ull;
}
#endif

/* The walker stays SSE4.1/no-AVX (see GCM_WALK_TARGET), but bulk transform
 * constant blocks / zero-run scans are leaf helpers where 32-byte AVX2 halves
 * the copy and compare traffic on AVX2 builds. GCC/Clang get an explicit AVX2
 * target so these helpers may be called from the no-AVX walker; MSVC already
 * compiles this file for /arch:AVX2 when GCM_TC_VEC_X86 is defined. */
#if defined(GCM_TC_VEC_X86)
#  define GCM_TC_BURST_AVX2 1
#  if defined(__GNUC__) || defined(__clang__)
#    define GCM_TC_BURST_TARGET __attribute__((target("avx2")))
#  else
#    define GCM_TC_BURST_TARGET
#  endif
#else
#  define GCM_TC_BURST_TARGET GCM_WALK_TARGET
#endif

#ifdef GCM_HAS_WALK_V16
static GCM_NOINLINE GCM_TC_BURST_TARGET void gcm_fifo_copy_tconst_burst_w(
    rsx_state* GCM_RESTRICT const st, u32 method, u32 count, const u8* const p)
{
    u32 ld, base, n;
    const u8* sp;
    if (method == 0x1EFCu) {
        ld = gcm_be32_w(p);
        st->transform_constant_load = ld;
        if (__builtin_expect(ld >= RSX_MAX_VERTEX_CONSTANTS, 0)) return;
        sp = p + 4u;
        n = count - 1u;
        base = ld * 4u;
    } else {
        ld = st->transform_constant_load;
        if (__builtin_expect(ld >= RSX_MAX_VERTEX_CONSTANTS, 0)) return;
        sp = p;
        n = count;
        base = ld * 4u + ((method - 0x1F00u) >> 2);
    }
    if (__builtin_expect(base >= RSX_MAX_VERTEX_CONSTANTS * 4u, 0)) return;
    if (__builtin_expect(base + n > RSX_MAX_VERTEX_CONSTANTS * 4u, 0))
        n = RSX_MAX_VERTEX_CONSTANTS * 4u - base;
    if (__builtin_expect(!n, 0)) return;
    u32* const dst = (u32*)&st->vertex_constants[0][0] + base;
    const u32 s_first = base >> 2;
    const u32 s_last  = (base + n - 1u) >> 2;
    if (st->vertex_constants_dirty &&
        s_first >= st->vertex_constants_lo && s_last <= st->vertex_constants_hi) {
        if (n == 4u) {
            gcm_storeu16(dst, gcm_bswap16(gcm_loadu16(sp)));
            return;
        }
        u32 k = 0;
#ifdef GCM_TC_BURST_AVX2
        if (n >= 8u) {
            const __m256i sw = _mm256_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
                                                3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
            for (; k + 8u <= n; k += 8u)
                _mm256_storeu_si256((__m256i*)(dst + k),
                    _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sp + 4u * k)), sw));
        }
#else
        for (; k + 8u <= n; k += 8u) {
            gcm_storeu16(dst + k, gcm_bswap16(gcm_loadu16(sp + 4u * k)));
            gcm_storeu16(dst + k + 4u, gcm_bswap16(gcm_loadu16(sp + 4u * (k + 4u))));
        }
#endif
        for (; k + 4u <= n; k += 4u)
            gcm_storeu16(dst + k, gcm_bswap16(gcm_loadu16(sp + 4u * k)));
        const u32 rem = n - k;
        if (rem) {
            dst[k] = gcm_be32_w(sp + 4u * k);
            if (rem > 1u) {
                dst[k + 1u] = gcm_be32_w(sp + 4u * (k + 1u));
                if (rem > 2u) dst[k + 2u] = gcm_be32_w(sp + 4u * (k + 2u));
            }
        }
        return;
    }
    u32 k = 0;
    u32 first_k = n, last_k = 0;
    u32 first_mask = 0u, last_mask = 0u;
#ifdef GCM_TC_BURST_AVX2
    if (n >= 8u) {
        const __m256i sw = _mm256_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
                                            3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
        for (; k + 8u <= n; k += 8u) {
            const __m256i nv = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(sp + 4u * k)), sw);
            const __m256i ov = _mm256_loadu_si256((const __m256i*)(dst + k));
            const u32 eqm = (u32)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(nv, ov)));
            if (__builtin_expect(eqm != 0xFFu, 0)) {
                const u32 neq = eqm ^ 0xFFu;
                /* nv holds the exact old words in every equal lane, so one
                 * 32-byte store is both correct and cheaper than splitting the
                 * changed lanes into two 16-byte halves. */
                _mm256_storeu_si256((__m256i*)(dst + k), nv);
                if (first_k == n) { first_k = k; first_mask = neq; }
                last_k = k; last_mask = neq;
            }
        }
    }
#else
    for (; k + 8u <= n; k += 8u) {
        const gcm_v16b nv0 = gcm_bswap16(gcm_loadu16(sp + 4u * k));
        const gcm_v16b nv1 = gcm_bswap16(gcm_loadu16(sp + 4u * (k + 4u)));
        const gcm_v16b ov0 = gcm_loadu16(dst + k);
        const gcm_v16b ov1 = gcm_loadu16(dst + k + 4u);
        const u32 eq0 = gcm_cmpeq_mask4(nv0, ov0);
        const u32 eq1 = gcm_cmpeq_mask4(nv1, ov1);
        if (__builtin_expect((eq0 & eq1) != 0xFu, 0)) {
            if (eq0 != 0xFu) {
                const u32 neq = eq0 ^ 0xFu;
                gcm_storeu16(dst + k, nv0);
                if (first_k == n) { first_k = k; first_mask = neq; }
                last_k = k; last_mask = neq;
            }
            if (eq1 != 0xFu) {
                const u32 neq = eq1 ^ 0xFu;
                gcm_storeu16(dst + k + 4u, nv1);
                if (first_k == n) { first_k = k + 4u; first_mask = neq; }
                last_k = k + 4u; last_mask = neq;
            }
        }
    }
#endif
    for (; k + 4u <= n; k += 4u) {
        const gcm_v16b nv = gcm_bswap16(gcm_loadu16(sp + 4u * k));
        const gcm_v16b ov = gcm_loadu16(dst + k);
        const u32 eqm = gcm_cmpeq_mask4(nv, ov);
        if (eqm != 0xFu) {
            const u32 neq = eqm ^ 0xFu;
            gcm_storeu16(dst + k, nv);
            if (first_k == n) { first_k = k; first_mask = neq; }
            last_k = k; last_mask = neq;
        }
    }
    const u32 rem = n - k;
    if (rem) {
        const u32 nv0 = gcm_be32_w(sp + 4u * k);
        if (dst[k] != nv0) {
            dst[k] = nv0;
            if (first_k == n) { first_k = k; first_mask = 1u; }
            last_k = k; last_mask = 1u;
        }
        if (rem > 1u) {
            const u32 k1 = k + 1u;
            const u32 nv1 = gcm_be32_w(sp + 4u * k1);
            if (dst[k1] != nv1) {
                dst[k1] = nv1;
                if (first_k == n) { first_k = k1; first_mask = 1u; }
                last_k = k1; last_mask = 1u;
            }
            if (rem > 2u) {
                const u32 k2 = k + 2u;
                const u32 nv2 = gcm_be32_w(sp + 4u * k2);
                if (dst[k2] != nv2) {
                    dst[k2] = nv2;
                    if (first_k == n) { first_k = k2; first_mask = 1u; }
                    last_k = k2; last_mask = 1u;
                }
            }
        }
    }
    if (first_k < n) {
        const u32 s0 = (base + first_k + (u32)__builtin_ctz(first_mask)) >> 2;
        const u32 s1 = (base + last_k + (31u - (u32)__builtin_clz(last_mask))) >> 2;
        if (!st->vertex_constants_dirty) {
            st->vertex_constants_lo = s0; st->vertex_constants_hi = s1;
            st->vertex_constants_dirty = 1;
        } else {
            if (s0 < st->vertex_constants_lo) st->vertex_constants_lo = s0;
            if (s1 > st->vertex_constants_hi) st->vertex_constants_hi = s1;
        }
    }
    return;
}
#endif

static GCM_FORCEINLINE GCM_WALK_TARGET void gcm_fifo_copy_tconst_w(
    rsx_state* GCM_RESTRICT const st, u32 method, u32 count, const u8* const p, int drain_tv)
{
#ifdef GCM_HAS_WALK_V16
    if (__builtin_expect(drain_tv, 1)) {
        if (__builtin_expect(count == 1u && method != 0x1EFCu, 1)) {
            const u32 ld = st->transform_constant_load;
            if (__builtin_expect(ld >= RSX_MAX_VERTEX_CONSTANTS, 0)) return;
            const u32 base1 = ld * 4u + ((method - 0x1F00u) >> 2);
            if (__builtin_expect(base1 >= RSX_MAX_VERTEX_CONSTANTS * 4u, 0)) return;
            u32* const dst1 = (u32*)&st->vertex_constants[0][0] + base1;
            const u32 d = gcm_be32_w(p);
            const u32 slot = base1 >> 2;
            if (__builtin_expect(st->vertex_constants_dirty &&
                (u32)(slot - st->vertex_constants_lo) <=
                (u32)(st->vertex_constants_hi - st->vertex_constants_lo), 1)) {
                *dst1 = d;
                return;
            }
            if (*dst1 != d) {
                *dst1 = d;
                if (!st->vertex_constants_dirty) {
                    st->vertex_constants_lo = slot;
                    st->vertex_constants_hi = slot;
                    st->vertex_constants_dirty = 1;
                } else {
                    if (slot < st->vertex_constants_lo) st->vertex_constants_lo = slot;
                    if (slot > st->vertex_constants_hi) st->vertex_constants_hi = slot;
                }
            }
            return;
        }
        gcm_fifo_copy_tconst_burst_w(st, method, count, p);
        return;
    }
#else
    (void)drain_tv;
#endif
    gcm_fifo_copy_tconst_scalar(st, method, count, p);
}

/* Fast FIFO walker: runs when all debug/override/live-engine flags are off and vm_base != NULL.
 * Keeps getoff, last_ring_off, calloff, base_io, cur_page_ptr, budget, and vm in registers
 * for the entire drain with zero per-packet debug/trace/env/page-lookup overhead. */
enum {
    GCM_MBLK_NONE = 0,
    GCM_MBLK_TEX,       /* 0x1A00..0x1BFC */
    GCM_MBLK_VP,        /* 0x0B80..0x0BFC */
    GCM_MBLK_VOFF,      /* 0x1680..0x16BC */
    GCM_MBLK_VFMT,      /* 0x1740..0x177C */
    GCM_MBLK_TC3,       /* 0x1840..0x187C */
    GCM_MBLK_VD4F,      /* 0x1C00..0x1CFC */
    GCM_MBLK_VP_REC,    /* 0x0A00..0x0A3C */
    GCM_MBLK_SCISSOR,   /* 0x08C0..0x08FC */
    GCM_MBLK_DEPTH,     /* 0x0A40..0x0A7C */
    GCM_MBLK_300,       /* 0x0300..0x037C */
    GCM_MBLK_SURF,      /* 0x0200..0x023C, 0x0280..0x02BC */
    GCM_MBLK_SEMA       /* 0x0040..0x007C */
};

static const u8 s_gcm_mblk[128] = {
    [0x0040u >> 6] = GCM_MBLK_SEMA,
    [0x0200u >> 6] = GCM_MBLK_SURF,
    [0x0280u >> 6] = GCM_MBLK_SURF,
    [0x0300u >> 6] = GCM_MBLK_300,
    [0x0340u >> 6] = GCM_MBLK_300,
    [0x08C0u >> 6] = GCM_MBLK_SCISSOR,
    [0x0A00u >> 6] = GCM_MBLK_VP_REC,
    [0x0A40u >> 6] = GCM_MBLK_DEPTH,
    [0x0B80u >> 6] = GCM_MBLK_VP,
    [0x0BC0u >> 6] = GCM_MBLK_VP,
    [0x1680u >> 6] = GCM_MBLK_VOFF,
    [0x1740u >> 6] = GCM_MBLK_VFMT,
    [0x1840u >> 6] = GCM_MBLK_TC3,
    [0x1A00u >> 6] = GCM_MBLK_TEX,
    [0x1A40u >> 6] = GCM_MBLK_TEX,
    [0x1A80u >> 6] = GCM_MBLK_TEX,
    [0x1AC0u >> 6] = GCM_MBLK_TEX,
    [0x1B00u >> 6] = GCM_MBLK_TEX,
    [0x1B40u >> 6] = GCM_MBLK_TEX,
    [0x1B80u >> 6] = GCM_MBLK_TEX,
    [0x1BC0u >> 6] = GCM_MBLK_TEX,
    [0x1C00u >> 6] = GCM_MBLK_VD4F,
    [0x1C40u >> 6] = GCM_MBLK_VD4F,
    [0x1C80u >> 6] = GCM_MBLK_VD4F,
    [0x1CC0u >> 6] = GCM_MBLK_VD4F,
};

static GCM_NOINLINE GCM_COLD void gcm_fifo_log_unmapped_get(u32 getoff, u32 put)
{
    static u32 last_bad; static int n;
    if (getoff != last_bad || n < 4) {
        last_bad = getoff;
        if (n < 16) { n++; fprintf(stderr, "[cellGcmSys] FIFO get=0x%08X has no IO mapping -- resyncing to put=0x%08X\n", getoff, put); }
    }
}

static GCM_NOINLINE int gcm_fifo_handle_mblk_cold(rsx_state* GCM_RESTRICT const st,
    u32 blk, u32 method, u32 count, const u8* const args,
    u32 last_method, u32 getoff)
{
    switch (blk) {
    case GCM_MBLK_300:
        if (method >= 0x0328u && last_method <= 0x0364u) {
            int chg = 0;
            for (u32 i = 0; i < count; i++) {
                const u32 m = method + i * 4u, d = gcm_read_be32_direct(args + 4u * i);
                switch (m) {
                case 0x0328u: { const int v = d ? 1 : 0; if (st->stencil_test_enable != v) { st->stencil_test_enable = v; chg = 1; } break; }
                case 0x032Cu: if (st->stencil_wmask != d) { st->stencil_wmask = d; chg = 1; } break;
                case 0x0330u: if (st->stencil_func != d) { st->stencil_func = d; chg = 1; } break;
                case 0x0334u: if (st->stencil_ref != d) { st->stencil_ref = d; chg = 1; } break;
                case 0x0338u: if (st->stencil_mask != d) { st->stencil_mask = d; chg = 1; } break;
                case 0x033Cu: if (st->stencil_op_fail != d) { st->stencil_op_fail = d; chg = 1; } break;
                case 0x0340u: if (st->stencil_op_zfail != d) { st->stencil_op_zfail = d; chg = 1; } break;
                case 0x0344u: if (st->stencil_op_zpass != d) { st->stencil_op_zpass = d; chg = 1; } break;
                case 0x0348u: { const int v = d ? 1 : 0; if (st->stencil2_enable != v) { st->stencil2_enable = v; chg = 1; } break; }
                case 0x034Cu: if (st->bstencil_wmask != d) { st->bstencil_wmask = d; chg = 1; } break;
                case 0x0350u: if (st->bstencil_func != d) { st->bstencil_func = d; chg = 1; } break;
                case 0x0354u: if (st->bstencil_ref != d) { st->bstencil_ref = d; chg = 1; } break;
                case 0x0358u: if (st->bstencil_mask != d) { st->bstencil_mask = d; chg = 1; } break;
                case 0x035Cu: if (st->bstencil_op_fail != d) { st->bstencil_op_fail = d; chg = 1; } break;
                case 0x0360u: if (st->bstencil_op_zfail != d) { st->bstencil_op_zfail = d; chg = 1; } break;
                case 0x0364u: if (st->bstencil_op_zpass != d) { st->bstencil_op_zpass = d; chg = 1; } break;
                }
            }
            if (chg) st->stencil_dirty = 1;
            return 0;
        }
        return 1;
    case GCM_MBLK_SURF:
        if ((method >= 0x0200u && last_method <= 0x0220u) ||
            (method >= 0x0280u && last_method <= 0x028Cu)) {
            int chg = 0;
            for (u32 i = 0; i < count; i++) {
                const u32 m = method + i * 4u, d = gcm_read_be32_direct(args + 4u * i);
                switch (m) {
                case NV4097_SET_SURFACE_CLIP_HORIZONTAL: {
                    const u32 sx = d & 0xFFFFu, sw = d >> 16;
                    if (st->surface_clip_x != sx || st->surface_clip_w != sw) { st->surface_clip_x = sx; st->surface_clip_w = sw; chg = 1; }
                    break;
                }
                case NV4097_SET_SURFACE_CLIP_VERTICAL: {
                    const u32 sy = d & 0xFFFFu, sh = d >> 16;
                    if (st->surface_clip_y != sy || st->surface_clip_h != sh) { st->surface_clip_y = sy; st->surface_clip_h = sh; chg = 1; }
                    break;
                }
                case NV4097_SET_SURFACE_FORMAT:        if (st->surface_format != d) { st->surface_format = d; chg = 1; } break;
                case NV4097_SET_SURFACE_PITCH_A:       st->surface_color_pitch[0] = d; break;
                case NV4097_SET_SURFACE_COLOR_AOFFSET: if (st->surface_color_offset[0] != d) { st->surface_color_offset[0] = d; chg = 1; } break;
                case NV4097_SET_SURFACE_ZETA_OFFSET:   if (st->surface_zeta_offset != d) { st->surface_zeta_offset = d; chg = 1; } break;
                case NV4097_SET_SURFACE_COLOR_BOFFSET: if (st->surface_color_offset[1] != d) { st->surface_color_offset[1] = d; chg = 1; } break;
                case NV4097_SET_SURFACE_PITCH_B:       st->surface_color_pitch[1] = d; break;
                case NV4097_SET_SURFACE_COLOR_TARGET:  if (st->color_target != d) { st->color_target = d; chg = 1; } break;
                case NV4097_SET_SURFACE_PITCH_C:       st->surface_color_pitch[2] = d; break;
                case NV4097_SET_SURFACE_PITCH_D:       st->surface_color_pitch[3] = d; break;
                case NV4097_SET_SURFACE_COLOR_COFFSET: if (st->surface_color_offset[2] != d) { st->surface_color_offset[2] = d; chg = 1; } break;
                case NV4097_SET_SURFACE_COLOR_DOFFSET: if (st->surface_color_offset[3] != d) { st->surface_color_offset[3] = d; chg = 1; } break;
                }
            }
            if (chg) st->surface_dirty = 1;
            return 0;
        }
        return 1;
    case GCM_MBLK_SEMA:
        if (__builtin_expect((method - 0x64u) <= 8u, 0))
            return gcm_fifo_handle_sema(getoff, 0u, method, count) ? 2 : 0;
        return 1;
    default:
        break;
    }
    return 1;
}

static GCM_NOINLINE GCM_WALK_TARGET int gcm_fifo_handle_state1_cold(rsx_state* GCM_RESTRICT const st, u32 method, u32 d, u32 getoff)
{
    extern volatile u32 g_rsx_vattr_gen;
    switch (method) {
    case NV4097_SET_BLEND_FUNC_SFACTOR: if (st->blend_sfactor != d) { st->blend_sfactor = d; st->blend_dirty = 1; } return 0;
    case NV4097_SET_BLEND_FUNC_DFACTOR: if (st->blend_dfactor != d) { st->blend_dfactor = d; st->blend_dirty = 1; } return 0;
    case NV4097_SET_BLEND_EQUATION:     if (st->blend_equation != d) { st->blend_equation = d; st->blend_dirty = 1; } return 0;
    case NV4097_SET_DEPTH_FUNC:         if (st->depth_func != d) { st->depth_func = d; st->depth_dirty = 1; } return 0;
    case NV4097_SET_ALPHA_FUNC:         if (st->alpha_func != d) { st->alpha_func = d; st->alpha_dirty = 1; } return 0;
    case NV4097_SET_ALPHA_REF:          if (st->alpha_ref != d) { st->alpha_ref = d; st->alpha_dirty = 1; } return 0;
    case NV4097_SET_CULL_FACE_ENABLE:   st->cull_face_enable = d ? 1 : 0; return 0;
    case NV4097_SET_CULL_FACE:          st->cull_face = d; return 0;
    case NV4097_SET_FRONT_FACE:         st->front_face = d; return 0;
    case NV4097_SET_VERTEX_ATTRIB_OUTPUT_MASK: st->vertex_attrib_output_mask = d; return 0;
    case 0x1FC0u:
        if (st->frequency_divider_op != d) { st->frequency_divider_op = d; g_rsx_vattr_gen++; }
        return 0;
    case NV4097_SET_COLOR_CLEAR_VALUE:    st->color_clear_value = d; return 0;
    case NV4097_SET_ZSTENCIL_CLEAR_VALUE: st->zstencil_clear_value = d; return 0;
    case NV4097_SET_VIEWPORT_HORIZONTAL: {
        const u32 vx = d & 0xFFFFu, vw = d >> 16;
        if (st->viewport_x != vx || st->viewport_w != vw) { st->viewport_x = vx; st->viewport_w = vw; st->viewport_dirty = 1; }
        return 0;
    }
    case NV4097_SET_VIEWPORT_VERTICAL: {
        const u32 vy = d & 0xFFFFu, vh = d >> 16;
        if (st->viewport_y != vy || st->viewport_h != vh) { st->viewport_y = vy; st->viewport_h = vh; st->viewport_dirty = 1; }
        return 0;
    }
    case NV4097_SET_SCISSOR_HORIZONTAL: st->scissor_x = d & 0xFFFFu; st->scissor_w = d >> 16; return 0;
    case NV4097_SET_SCISSOR_VERTICAL:   st->scissor_y = d & 0xFFFFu; st->scissor_h = d >> 16; return 0;
    case NV4097_SET_STENCIL_TEST_ENABLE: { const int v = d ? 1 : 0; if (st->stencil_test_enable != v) { st->stencil_test_enable = v; st->stencil_dirty = 1; } return 0; }
    case 0x032Cu: if (st->stencil_wmask != d) { st->stencil_wmask = d; st->stencil_dirty = 1; } return 0;
    case NV4097_SET_STENCIL_FUNC:     if (st->stencil_func != d) { st->stencil_func = d; st->stencil_dirty = 1; } return 0;
    case NV4097_SET_STENCIL_FUNC_REF: if (st->stencil_ref != d) { st->stencil_ref = d; st->stencil_dirty = 1; } return 0;
    case NV4097_SET_STENCIL_FUNC_MASK: if (st->stencil_mask != d) { st->stencil_mask = d; st->stencil_dirty = 1; } return 0;
    case NV4097_SET_STENCIL_OP_FAIL:  if (st->stencil_op_fail != d) { st->stencil_op_fail = d; st->stencil_dirty = 1; } return 0;
    case NV4097_SET_STENCIL_OP_ZFAIL: if (st->stencil_op_zfail != d) { st->stencil_op_zfail = d; st->stencil_dirty = 1; } return 0;
    case NV4097_SET_STENCIL_OP_ZPASS: if (st->stencil_op_zpass != d) { st->stencil_op_zpass = d; st->stencil_dirty = 1; } return 0;
    case 0x0348u: { const int v = d ? 1 : 0; if (st->stencil2_enable != v) { st->stencil2_enable = v; st->stencil_dirty = 1; } return 0; }
    case 0x034Cu: if (st->bstencil_wmask != d) { st->bstencil_wmask = d; st->stencil_dirty = 1; } return 0;
    case 0x0350u: if (st->bstencil_func != d) { st->bstencil_func = d; st->stencil_dirty = 1; } return 0;
    case 0x0354u: if (st->bstencil_ref != d) { st->bstencil_ref = d; st->stencil_dirty = 1; } return 0;
    case 0x0358u: if (st->bstencil_mask != d) { st->bstencil_mask = d; st->stencil_dirty = 1; } return 0;
    case 0x035Cu: if (st->bstencil_op_fail != d) { st->bstencil_op_fail = d; st->stencil_dirty = 1; } return 0;
    case 0x0360u: if (st->bstencil_op_zfail != d) { st->bstencil_op_zfail = d; st->stencil_dirty = 1; } return 0;
    case 0x0364u: if (st->bstencil_op_zpass != d) { st->bstencil_op_zpass = d; st->stencil_dirty = 1; } return 0;
    case NV4097_SET_SURFACE_CLIP_HORIZONTAL: {
        const u32 sx = d & 0xFFFFu, sw = d >> 16;
        if (st->surface_clip_x != sx || st->surface_clip_w != sw) { st->surface_clip_x = sx; st->surface_clip_w = sw; st->surface_dirty = 1; }
        return 0;
    }
    case NV4097_SET_SURFACE_CLIP_VERTICAL: {
        const u32 sy = d & 0xFFFFu, sh = d >> 16;
        if (st->surface_clip_y != sy || st->surface_clip_h != sh) { st->surface_clip_y = sy; st->surface_clip_h = sh; st->surface_dirty = 1; }
        return 0;
    }
    case NV4097_SET_SURFACE_FORMAT:        if (st->surface_format != d) { st->surface_format = d; st->surface_dirty = 1; } return 0;
    case NV4097_SET_SURFACE_PITCH_A:       st->surface_color_pitch[0] = d; return 0;
    case NV4097_SET_SURFACE_COLOR_AOFFSET: if (st->surface_color_offset[0] != d) { st->surface_color_offset[0] = d; st->surface_dirty = 1; } return 0;
    case NV4097_SET_SURFACE_ZETA_OFFSET:   if (st->surface_zeta_offset != d) { st->surface_zeta_offset = d; st->surface_dirty = 1; } return 0;
    case NV4097_SET_SURFACE_COLOR_BOFFSET: if (st->surface_color_offset[1] != d) { st->surface_color_offset[1] = d; st->surface_dirty = 1; } return 0;
    case NV4097_SET_SURFACE_PITCH_B:       st->surface_color_pitch[1] = d; return 0;
    case NV4097_SET_SURFACE_COLOR_TARGET:  if (st->color_target != d) { st->color_target = d; st->surface_dirty = 1; } return 0;
    case NV4097_SET_SURFACE_PITCH_Z:       st->surface_zeta_pitch = d; return 0;
    case NV4097_SET_SURFACE_PITCH_C:       st->surface_color_pitch[2] = d; return 0;
    case NV4097_SET_SURFACE_PITCH_D:       st->surface_color_pitch[3] = d; return 0;
    case NV4097_SET_SURFACE_COLOR_COFFSET: if (st->surface_color_offset[2] != d) { st->surface_color_offset[2] = d; st->surface_dirty = 1; } return 0;
    case NV4097_SET_SURFACE_COLOR_DOFFSET: if (st->surface_color_offset[3] != d) { st->surface_color_offset[3] = d; st->surface_dirty = 1; } return 0;
    case 0x0064u:
    case 0x0068u:
    case 0x006Cu:
        return gcm_fifo_handle_sema(getoff, 0u, method, 1u) ? 2 : 0;
    default:
        return 1;
    }
}

/* Consume a run of zero NOP words starting at zp (already known to begin with
 * at least one zero word), bounded by avail bytes and budget words. Returns the
 * byte count consumed (multiple of 4). Outlined so the hot walker only keeps a
 * four-byte peek inline instead of carrying the SIMD run-scan register
 * pressure across every non-zero packet. */
#ifdef GCM_TC_BURST_AVX2
static GCM_FORCEINLINE GCM_TC_BURST_TARGET int gcm_zero256(const void* p) {
    const __m256i v = _mm256_loadu_si256((const __m256i*)p);
    return _mm256_testz_si256(v, v);
}
static GCM_FORCEINLINE GCM_TC_BURST_TARGET int gcm_zero512(const void* p) {
    const u8* const q = (const u8*)p;
    const __m256i a = _mm256_loadu_si256((const __m256i*)q);
    const __m256i b = _mm256_loadu_si256((const __m256i*)(q + 32));
    const __m256i o = _mm256_or_si256(a, b);
    return _mm256_testz_si256(o, o);
}
static GCM_FORCEINLINE GCM_TC_BURST_TARGET int gcm_zero1024(const void* p) {
    const u8* const q = (const u8*)p;
    const __m256i a = _mm256_or_si256(_mm256_loadu_si256((const __m256i*)q),
                                      _mm256_loadu_si256((const __m256i*)(q + 32)));
    const __m256i b = _mm256_or_si256(_mm256_loadu_si256((const __m256i*)(q + 64)),
                                      _mm256_loadu_si256((const __m256i*)(q + 96)));
    const __m256i o = _mm256_or_si256(a, b);
    return _mm256_testz_si256(o, o);
}
#endif

static GCM_NOINLINE GCM_TC_BURST_TARGET u32 gcm_fifo_zero_run(const u8* zp, u32 avail, int budget)
{
    const u8* const z0 = zp;
#ifdef GCM_TC_BURST_AVX2
    if (avail >= 32u && budget >= 8 && gcm_zero256(zp)) {
        zp += 32u; avail -= 32u; budget -= 8;
        if (avail >= 64u && budget >= 16 && gcm_zero512(zp)) {
            zp += 64u; avail -= 64u; budget -= 16;
            while (avail >= 128u && budget >= 32 && gcm_zero1024(zp)) {
                zp += 128u; avail -= 128u; budget -= 32;
            }
            while (avail >= 64u && budget >= 16 && gcm_zero512(zp)) {
                zp += 64u; avail -= 64u; budget -= 16;
            }
        }
        while (avail >= 32u && budget >= 8 && gcm_zero256(zp)) {
            zp += 32u; avail -= 32u; budget -= 8;
        }
    }
    while (avail >= 16u && budget >= 4 && gcm_zero16(zp)) {
        zp += 16u; avail -= 16u; budget -= 4;
    }
#else
    if (avail >= 16u && budget >= 4 && gcm_zero16(zp)) {
        zp += 16u; avail -= 16u; budget -= 4;
        if (avail >= 32u && budget >= 8 && gcm_zero32(zp)) {
            zp += 32u; avail -= 32u; budget -= 8;
            if (avail >= 64u && budget >= 16 && gcm_zero64(zp)) {
                zp += 64u; avail -= 64u; budget -= 16;
                while (avail >= 128u && budget >= 32 && gcm_zero128(zp)) {
                    zp += 128u; avail -= 128u; budget -= 32;
                }
                while (avail >= 64u && budget >= 16 && gcm_zero64(zp)) {
                    zp += 64u; avail -= 64u; budget -= 16;
                }
            }
            while (avail >= 32u && budget >= 8 && gcm_zero32(zp)) {
                zp += 32u; avail -= 32u; budget -= 8;
            }
        }
        while (avail >= 16u && budget >= 4 && gcm_zero16(zp)) {
            zp += 16u; avail -= 16u; budget -= 4;
        }
    }
#endif
    while (avail >= 8u && budget >= 2) {
        u64 raw64;
        __builtin_memcpy(&raw64, zp, 8);
        if (raw64 != 0ull) break;
        zp += 8u; avail -= 8u; budget -= 2;
    }
    while (avail >= 4u && budget > 0) {
        u32 raw32;
        __builtin_memcpy(&raw32, zp, 4);
        if (raw32 != 0u) break;
        zp += 4u; avail -= 4u; budget--;
    }
    return (u32)(zp - z0);
}

#if defined(GCM_TC_VEC_X86)
/* VD4F blocks arrive as 4-byte-per-lane attribute tuples; 32-byte compares on
 * AVX2 builds halve the loop count for the common multi-word blocks. */
static GCM_NOINLINE GCM_TC_BURST_TARGET int gcm_fifo_vd4f_merge_avx2(
    u32* const dst, const u8* const args, u32 count)
{
    const __m256i sw = _mm256_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
                                        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    const __m128i sw128 = _mm256_castsi256_si128(sw);
    int chg = 0;
    u32 k = 0;
    for (; k + 16u <= count; k += 16u) {
        const __m256i nv0 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(args + 4u * k)), sw);
        const __m256i nv1 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(args + 4u * (k + 8u))), sw);
        const __m256i ov0 = _mm256_loadu_si256((const __m256i*)(dst + k));
        const __m256i ov1 = _mm256_loadu_si256((const __m256i*)(dst + k + 8u));
        const __m256i d0 = _mm256_xor_si256(nv0, ov0);
        const __m256i d1 = _mm256_xor_si256(nv1, ov1);
        const __m256i any = _mm256_or_si256(d0, d1);
        if (__builtin_expect(!_mm256_testz_si256(any, any), 0)) {
            if (!_mm256_testz_si256(d0, d0)) {
                _mm256_storeu_si256((__m256i*)(dst + k), nv0);
                chg = 1;
            }
            if (!_mm256_testz_si256(d1, d1)) {
                _mm256_storeu_si256((__m256i*)(dst + k + 8u), nv1);
                chg = 1;
            }
        }
    }
    for (; k + 8u <= count; k += 8u) {
        const __m256i nv = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(args + 4u * k)), sw);
        const __m256i ov = _mm256_loadu_si256((const __m256i*)(dst + k));
        const __m256i d = _mm256_xor_si256(nv, ov);
        if (__builtin_expect(!_mm256_testz_si256(d, d), 0)) {
            _mm256_storeu_si256((__m256i*)(dst + k), nv);
            chg = 1;
        }
    }
    if (k + 4u <= count) {
        const __m128i nv = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(args + 4u * k)), sw128);
        const __m128i ov = _mm_loadu_si128((const __m128i*)(dst + k));
        const __m128i x = _mm_xor_si128(nv, ov);
        if (!_mm_testz_si128(x, x)) {
            _mm_storeu_si128((__m128i*)(dst + k), nv);
            chg = 1;
        }
        k += 4u;
    }
    for (; k < count; k++) {
        const u32 d = gcm_read_be32_direct(args + 4u * k);
        if (dst[k] != d) { dst[k] = d; chg = 1; }
    }
    return chg;
}

/* Transform-program blocks are the largest multi-word state stream after the
 * constants; 32-byte AVX2 chunks double the copy/compare throughput for
 * steady-state (!grew) writes. */
static GCM_NOINLINE GCM_TC_BURST_TARGET int gcm_fifo_vp_merge_avx2(
    u8* const dst, const u8* const args, u32 count)
{
    const __m256i sw = _mm256_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
                                        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    const __m128i sw128 = _mm256_castsi256_si128(sw);
    int changed = 0;
    u32 k = 0;
    for (; k + 8u <= count; k += 8u) {
        const __m256i nv = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(args + 4u * k)), sw);
        const __m256i ov = _mm256_loadu_si256((const __m256i*)(dst + 4u * k));
        const __m256i x = _mm256_xor_si256(nv, ov);
        if (__builtin_expect(!_mm256_testz_si256(x, x), 0)) {
            _mm256_storeu_si256((__m256i*)(dst + 4u * k), nv);
            changed = 1;
        }
    }
    if (k + 4u <= count) {
        const __m128i nv = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(args + 4u * k)), sw128);
        const __m128i ov = _mm_loadu_si128((const __m128i*)(dst + 4u * k));
        const __m128i x = _mm_xor_si128(nv, ov);
        if (!_mm_testz_si128(x, x)) {
            _mm_storeu_si128((__m128i*)(dst + 4u * k), nv);
            changed = 1;
        }
        k += 4u;
    }
    for (; k < count; k++) {
        const u32 d = gcm_read_be32_direct(args + 4u * k);
        u32 old;
        memcpy(&old, dst + 4u * k, 4);
        if (old != d) { memcpy(dst + 4u * k, &d, 4); changed = 1; }
    }
    return changed;
}
#endif

static GCM_NOINLINE GCM_WALK_TARGET int gcm_fifo_handle_mblk_fast(
    rsx_state* GCM_RESTRICT const st, u32 method, u32 count, const u8* const args,
    u32 getoff, int drain_tv)
{
    extern volatile u32 g_rsx_vattr_gen;
    extern int g_rsx_tex_b8_maybe;
    const u32 bytes = count << 2;
    const u32 last_method = method + bytes - 4u;
    const u32 mblk = s_gcm_mblk[method >> 6];
#ifndef GCM_HAS_WALK_V16
    (void)drain_tv;
#endif
    switch (mblk) {
                    case GCM_MBLK_VP: {
                        if (__builtin_expect(last_method >= NV4097_SET_TRANSFORM_PROGRAM + 32u * 4u, 0)) goto mblk_unhandled;
                        extern volatile u32 g_rsx_vp_gen;
                        u32 wp = st->vp_ucode_write;
                        if (__builtin_expect(wp + bytes <= sizeof(st->vp_ucode), 1)) {
                            const int grew = (wp + bytes > st->vp_ucode_bytes);
                            u8* const dst = &st->vp_ucode[wp];
                            u32 k = 0;
                            int changed = grew;
#ifdef GCM_TC_VEC_X86
                            if (__builtin_expect(!grew && count >= 8u, 1)) {
                                changed = gcm_fifo_vp_merge_avx2(dst, args, count);
                                k = count;
                            } else
#endif
                            {
#ifdef GCM_HAS_WALK_V16
                                if (!grew) {
                                    for (; k + 4u <= count; k += 4u) {
                                        const gcm_v16b nv = gcm_bswap16(gcm_loadu16(args + 4u * k));
                                        const gcm_v16b ov = gcm_loadu16(dst + 4u * k);
                                        if (!gcm_eq16_zero(nv, ov)) {
                                            gcm_storeu16(dst + 4u * k, nv);
                                            changed = 1;
                                        }
                                    }
                                } else {
                                    for (; k + 4u <= count; k += 4u)
                                        gcm_storeu16(dst + 4u * k, gcm_bswap16(gcm_loadu16(args + 4u * k)));
                                }
#endif
                                for (; k < count; k++) {
                                    const u32 d = gcm_be32_w(args + 4u * k);
                                    if (!grew) {
                                        u32 old; __builtin_memcpy(&old, dst + 4u * k, 4);
                                        if (old != d) { __builtin_memcpy(dst + 4u * k, &d, 4); changed = 1; }
                                    } else {
                                        __builtin_memcpy(dst + 4u * k, &d, 4);
                                    }
                                }
                            }
                            wp += bytes;
                            st->vp_ucode_write = wp;
                            if (grew) st->vp_ucode_bytes = wp;
                            if (changed) { g_rsx_vp_gen++; st->vp_dirty = 1; }
                        } else {
                            int changed = 0;
                            for (u32 i = 0; i < count; i++) {
                                const u32 d = gcm_be32_w(args + 4u * i);
                                if (wp + 4u <= sizeof(st->vp_ucode)) {
                                    u32 old; __builtin_memcpy(&old, &st->vp_ucode[wp], 4);
                                    const int grew = (wp + 4u > st->vp_ucode_bytes);
                                    if (old != d || grew) {
                                        __builtin_memcpy(&st->vp_ucode[wp], &d, 4);
                                        if (grew) st->vp_ucode_bytes = wp + 4u;
                                        changed = 1;
                                    }
                                    wp += 4u;
                                }
                            }
                            st->vp_ucode_write = wp;
                            if (changed) { g_rsx_vp_gen++; st->vp_dirty = 1; }
                        }
                        return 0;
                    }
                    case GCM_MBLK_TEX: {
                        if (__builtin_expect(last_method >= NV4097_SET_TEXTURE_OFFSET + RSX_MAX_TEXTURES * 0x20u, 0)) goto mblk_unhandled;
                        const u32 base0 = method - NV4097_SET_TEXTURE_OFFSET;
                        const u32 unit0 = base0 >> 5;
                        const u32 reg0 = base0 & 0x1Fu;
#ifdef GCM_HAS_WALK_V16
                        if (count == 8u && reg0 == 0u) {
                            rsx_texture_state* const t = &st->textures[unit0];
                            const gcm_v16b nv0 = gcm_bswap16(gcm_loadu16(args));
                            const gcm_v16b nv1 = gcm_bswap16(gcm_loadu16(args + 16));
                            const u32 umask = 1u << unit0;
                            if (st->texture_dirty_mask & umask) {
                                gcm_storeu16(&t->offset, nv0);
                                gcm_storeu16(&t->control1, nv1);
                            } else {
                                const gcm_v16b ov0 = gcm_loadu16(&t->offset);
                                const gcm_v16b ov1 = gcm_loadu16(&t->control1);
                                const int same = gcm_eq16_zero(nv0, ov0) & gcm_eq16_zero(nv1, ov1);
                                if (!same) {
                                    gcm_storeu16(&t->offset, nv0);
                                    gcm_storeu16(&t->control1, nv1);
                                    t->dirty = 1;
                                    st->texture_dirty_mask |= umask;
                                    st->texture_dirty = 1;
                                } else if (__builtin_expect(g_rsx_tex_b8_maybe || ((t->format >> 8) & 0x9Fu) == 0x81u, 0)) {
                                    t->dirty = 1;
                                    st->texture_dirty_mask |= umask;
                                    st->texture_dirty = 1;
                                }
                            }
                            return 0;
                        }
#endif
                        if (reg0 + bytes <= 0x20u) {
                            rsx_texture_state* const t = &st->textures[unit0];
                            u32* const dst = &t->offset + (reg0 >> 2);
                            const u32 umask = 1u << unit0;
                            if (st->texture_dirty_mask & umask) {
                                u32 k = 0;
#ifdef GCM_HAS_WALK_V16
                                for (; k + 4u <= count; k += 4u)
                                    gcm_storeu16(dst + k, gcm_bswap16(gcm_loadu16(args + 4u * k)));
#endif
                                for (; k < count; k++) dst[k] = gcm_be32_w(args + 4u * k);
                            } else {
                                u32 k = 0; int chg = 0;
#ifdef GCM_HAS_WALK_V16
                                for (; k + 4u <= count; k += 4u) {
                                    const gcm_v16b nv = gcm_bswap16(gcm_loadu16(args + 4u * k));
                                    const gcm_v16b ov = gcm_loadu16(dst + k);
                                    if (!gcm_eq16_zero(nv, ov)) { gcm_storeu16(dst + k, nv); chg = 1; }
                                }
#endif
                                for (; k < count; k++) {
                                    const u32 d = gcm_be32_w(args + 4u * k);
                                    if (dst[k] != d) { dst[k] = d; chg = 1; }
                                }
                                if (chg || __builtin_expect(g_rsx_tex_b8_maybe || ((t->format >> 8) & 0x9Fu) == 0x81u, 0)) {
                                    t->dirty = 1; st->texture_dirty_mask |= umask; st->texture_dirty = 1;
                                }
                            }
                        } else {
                            const int b8_maybe = g_rsx_tex_b8_maybe;
                            u32 dmask = 0; u32 i = 0;
                            while (i < count) {
                                const u32 base = (method + (i << 2)) - NV4097_SET_TEXTURE_OFFSET;
                                const u32 unit = base >> 5, reg = base & 0x1Fu;
                                const u32 avail = (0x20u - reg) >> 2, rem = count - i;
                                const u32 take = rem < avail ? rem : avail;
                                rsx_texture_state* const t = &st->textures[unit];
                                u32* const dst = &t->offset + (reg >> 2);
                                const u32 umask = 1u << unit;
                                if (st->texture_dirty_mask & umask) {
                                    for (u32 k = 0; k < take; k++) dst[k] = gcm_be32_w(args + 4u * (i + k));
                                } else {
                                    int uchg = 0;
                                    for (u32 k = 0; k < take; k++) {
                                        const u32 d = gcm_be32_w(args + 4u * (i + k));
                                        if (dst[k] != d) { dst[k] = d; uchg = 1; }
                                    }
                                    if (uchg || __builtin_expect(b8_maybe || ((t->format >> 8) & 0x9Fu) == 0x81u, 0)) {
                                        t->dirty = 1; dmask |= umask;
                                    }
                                }
                                i += take;
                            }
                            if (dmask) { st->texture_dirty_mask |= dmask; st->texture_dirty = 1; }
                        }
                        return 0;
                    }
                    case GCM_MBLK_VOFF: {
                        if (__builtin_expect(last_method >= NV4097_SET_VERTEX_DATA_ARRAY_OFFSET + RSX_MAX_VERTEX_ATTRIBS * 4u, 0)) goto mblk_unhandled;
                        rsx_vertex_attrib* a = &st->vertex_attribs[(method - NV4097_SET_VERTEX_DATA_ARRAY_OFFSET) >> 2];
                        const u8* sp = args;
                        u32 chg = 0;
                        for (u32 i = 0; i < count; i++, a++, sp += 4u) {
                            const u32 d = gcm_be32_w(sp);
                            if (a->offset != d) { a->offset = d; chg = 1; }
                        }
                        if (chg) { st->vertex_dirty = 1; g_rsx_vattr_gen++; }
                        return 0;
                    }
                    case GCM_MBLK_VFMT: {
                        if (__builtin_expect(last_method >= NV4097_SET_VERTEX_DATA_ARRAY_FORMAT + RSX_MAX_VERTEX_ATTRIBS * 4u, 0)) goto mblk_unhandled;
                        rsx_vertex_attrib* a = &st->vertex_attribs[(method - NV4097_SET_VERTEX_DATA_ARRAY_FORMAT) >> 2];
                        const u8* sp = args;
                        u32 chg = 0;
                        for (u32 i = 0; i < count; i++, a++, sp += 4u) {
                            const u32 d = gcm_be32_w(sp);
                            if (a->format != d) {
                                const u32 sz = (d >> 4) & 0xFu;
                                a->type = d & 0xFu; a->size = sz;
                                a->stride = (d >> 8) & 0xFFu; a->frequency = d >> 16;
                                a->enabled = (sz != 0u); a->format = d; chg = 1;
                            }
                        }
                        if (chg) { st->vertex_dirty = 1; g_rsx_vattr_gen++; }
                        return 0;
                    }
                    case GCM_MBLK_TC3: {
                        if (__builtin_expect(last_method >= NV4097_SET_TEXTURE_CONTROL3 + RSX_MAX_TEXTURES * 4u, 0)) goto mblk_unhandled;
                        const u32 unit0 = (method - NV4097_SET_TEXTURE_CONTROL3) >> 2;
                        rsx_texture_state* t = &st->textures[unit0];
                        const u8* sp = args;
                        u32 dmask = 0, bit = 1u << unit0;
                        for (u32 i = 0; i < count; i++, t++, sp += 4u, bit <<= 1) {
                            const u32 d = gcm_be32_w(sp);
                            if (t->control3 != d) { t->control3 = d; t->dirty = 1; dmask |= bit; }
                        }
                        if (dmask) { st->texture_dirty_mask |= dmask; st->texture_dirty = 1; }
                        return 0;
                    }
                    case GCM_MBLK_VD4F: {
                        if (__builtin_expect(last_method >= 0x1C00u + RSX_MAX_VERTEX_ATTRIBS * 16u || st->in_begin_end, 0)) goto mblk_unhandled;
                        u32* const dst = (u32*)&st->vertex_data4f[0][0] + ((method - 0x1C00u) >> 2);
                        u32 chg = 0, k = 0;
#if defined(GCM_TC_VEC_X86)
                        if (__builtin_expect(drain_tv && count >= 8u, 0)) {
                            if (gcm_fifo_vd4f_merge_avx2(dst, args, count)) g_rsx_vattr_gen++;
                            return 0;
                        }
#endif
#ifdef GCM_HAS_WALK_V16
                        if (__builtin_expect(drain_tv, 1)) {
                            for (; k + 4u <= count; k += 4u) {
                                const gcm_v16b nv = gcm_bswap16(gcm_loadu16(args + 4u * k));
                                const gcm_v16b ov = gcm_loadu16(dst + k);
                                if (!gcm_eq16_zero(nv, ov)) { gcm_storeu16(dst + k, nv); chg = 1; }
                            }
                        }
#endif
                        for (; k < count; k++) {
                            const u32 d = gcm_be32_w(args + 4u * k);
                            if (dst[k] != d) { dst[k] = d; chg = 1; }
                        }
                        if (chg) g_rsx_vattr_gen++;
                        return 0;
                    }
                    case GCM_MBLK_VP_REC: {
                        if (method >= 0x0A20u && last_method < 0x0A40u) {
                            u32* const dst = (u32*)&st->viewport_offset[0] + ((method - 0x0A20u) >> 2);
                            for (u32 i = 0; i < count; i++) dst[i] = gcm_be32_w(args + 4u * i);
                            return 0;
                        }
                        if (method >= NV4097_SET_VIEWPORT_HORIZONTAL && last_method <= NV4097_SET_VIEWPORT_VERTICAL) {
                            int chg = 0;
                            for (u32 i = 0; i < count; i++) {
                                const u32 m = method + i * 4u, d = gcm_be32_w(args + 4u * i);
                                if (m == NV4097_SET_VIEWPORT_HORIZONTAL) {
                                    const u32 vx = d & 0xFFFFu, vw = d >> 16;
                                    if (st->viewport_x != vx || st->viewport_w != vw) { st->viewport_x = vx; st->viewport_w = vw; chg = 1; }
                                } else {
                                    const u32 vy = d & 0xFFFFu, vh = d >> 16;
                                    if (st->viewport_y != vy || st->viewport_h != vh) { st->viewport_y = vy; st->viewport_h = vh; chg = 1; }
                                }
                            }
                            if (chg) st->viewport_dirty = 1;
                            return 0;
                        }
                        goto mblk_unhandled;
                    }
                    case GCM_MBLK_DEPTH: {
                        if (method >= NV4097_SET_DEPTH_FUNC && last_method <= NV4097_SET_DEPTH_TEST_ENABLE) {
                            int chg = 0;
                            for (u32 i = 0; i < count; i++) {
                                const u32 m = method + i * 4u, d = gcm_be32_w(args + 4u * i);
                                if (m == NV4097_SET_DEPTH_FUNC) { if (st->depth_func != d) { st->depth_func = d; chg = 1; } }
                                else if (m == NV4097_SET_DEPTH_MASK) { const int v = d ? 1 : 0; if (st->depth_mask != v) { st->depth_mask = v; chg = 1; } }
                                else { const int v = d ? 1 : 0; if (st->depth_test_enable != v) { st->depth_test_enable = v; chg = 1; } }
                            }
                            if (chg) st->depth_dirty = 1;
                            return 0;
                        }
                        goto mblk_unhandled;
                    }
                    case GCM_MBLK_300: {
                        if (method >= NV4097_SET_ALPHA_TEST_ENABLE && last_method <= NV4097_SET_ALPHA_REF) {
                            int chg = 0;
                            for (u32 i = 0; i < count; i++) {
                                const u32 m = method + i * 4u, d = gcm_be32_w(args + 4u * i);
                                if (m == NV4097_SET_ALPHA_TEST_ENABLE) { const int v = d ? 1 : 0; if (st->alpha_test_enable != v) { st->alpha_test_enable = v; chg = 1; } }
                                else if (m == NV4097_SET_ALPHA_FUNC) { if (st->alpha_func != d) { st->alpha_func = d; chg = 1; } }
                                else { if (st->alpha_ref != d) { st->alpha_ref = d; chg = 1; } }
                            }
                            if (chg) st->alpha_dirty = 1;
                            return 0;
                        }
                        if (method >= NV4097_SET_BLEND_ENABLE && last_method <= NV4097_SET_BLEND_FUNC_DFACTOR) {
                            int chg = 0;
                            for (u32 i = 0; i < count; i++) {
                                const u32 m = method + i * 4u, d = gcm_be32_w(args + 4u * i);
                                if (m == NV4097_SET_BLEND_ENABLE) { const int v = d ? 1 : 0; if (st->blend_enable != v) { st->blend_enable = v; chg = 1; } }
                                else if (m == NV4097_SET_BLEND_FUNC_SFACTOR) { if (st->blend_sfactor != d) { st->blend_sfactor = d; chg = 1; } }
                                else { if (st->blend_dfactor != d) { st->blend_dfactor = d; chg = 1; } }
                            }
                            if (chg) st->blend_dirty = 1;
                            return 0;
                        }
                        goto mblk_cold;
                    }
                    case GCM_MBLK_SCISSOR: {
                        if (method >= NV4097_SET_SCISSOR_HORIZONTAL && last_method <= NV4097_SET_SCISSOR_VERTICAL) {
                            for (u32 i = 0; i < count; i++) {
                                const u32 m = method + i * 4u, d = gcm_be32_w(args + 4u * i);
                                if (m == NV4097_SET_SCISSOR_HORIZONTAL) { st->scissor_x = d & 0xFFFFu; st->scissor_w = d >> 16; }
                                else { st->scissor_y = d & 0xFFFFu; st->scissor_h = d >> 16; }
                            }
                            return 0;
                        }
                        goto mblk_unhandled;
                    }
                    default:
                    mblk_cold:
                        if (mblk != GCM_MBLK_NONE) {
                            const int mr = gcm_fifo_handle_mblk_cold(st, mblk, method, count, args, last_method, getoff);
                            if (__builtin_expect(mr == 2, 0)) return 1;
                            if (__builtin_expect(mr == 0, 1)) { return 0; }
                        }
                        break;
                    }
mblk_unhandled:
    gcm_fifo_handle_misc_args(st, getoff, 0u, method, count, args);
    return 0;
}

#ifndef NV4097_NO_OPERATION
#define NV4097_NO_OPERATION 0x00000100u
#endif

enum {
    GCM_WALK_WHY_CAUGHT_UP = 0,
    GCM_WALK_WHY_NO_IO,
    GCM_WALK_WHY_FLIP
};
static const char* const s_gcm_walk_why[] = {
    "caught-up", "no-io-mapping", "flip"
};

/* Returns the remaining budget in the low 32 bits and the stop reason in the
 * high 32 bits, so the caller keeps `getoff`/`budget` and the reason string in
 * registers instead of taking the address of locals (which also pulled a stack
 * canary and a spill slot into every iteration of the hot walker). */
static GCM_NOINLINE GCM_WALK_TARGET u64 gcm_fifo_walk_fast(
    rsx_state* GCM_RESTRICT const st, const u8* const vm,
    u32* const p_getoff, u32* const p_last_ring_off,
    const u32 put, int budget,
    const int drain_tv, const int drain_dcoal)
{
    extern volatile u32 g_rsx_vattr_gen;
    extern int g_rsx_tex_b8_maybe;
    extern void (*g_rsx_vtx_sync)(void);
    extern u32 g_rsx_last_reference;

    _Static_assert(offsetof(rsx_texture_state, offset) == 0, "tex.offset");
    _Static_assert(offsetof(rsx_texture_state, format) == 4, "tex.format");
    _Static_assert(offsetof(rsx_texture_state, address) == 8, "tex.address");
    _Static_assert(offsetof(rsx_texture_state, control0) == 12, "tex.control0");
    _Static_assert(offsetof(rsx_texture_state, control1) == 16, "tex.control1");
    _Static_assert(offsetof(rsx_texture_state, filter) == 20, "tex.filter");
    _Static_assert(offsetof(rsx_texture_state, image_rect) == 24, "tex.image_rect");
    _Static_assert(offsetof(rsx_texture_state, border_color) == 28, "tex.border_color");
    _Static_assert(offsetof(rsx_state, viewport_scale) == offsetof(rsx_state, viewport_offset) + 4u * sizeof(float),
                   "viewport_offset and viewport_scale must be contiguous");

    u32 getoff = *p_getoff;
    u32 last_ring_off = *p_last_ring_off;
    u32 why_code = GCM_WALK_WHY_CAUGHT_UP;
    u32 base_io = 0;
    const u8* cur_page_ptr = NULL;

    while (getoff != put && budget > 0) {
        if (__builtin_expect(!cur_page_ptr || (getoff >> 20) != (base_io >> 20), 0)) {
            const u32 get_page = getoff >> 20;
            const u16 ep = s_ea_address_table[get_page];
            if (__builtin_expect(ep == 0xFFFFu, 0)) {
                gcm_fifo_log_unmapped_get(getoff, put);
                getoff = put;
                why_code = GCM_WALK_WHY_NO_IO;
                break;
            }
            base_io = get_page << 20;
            cur_page_ptr = vm + ((u32)ep << 20);
        }
        u32 seg_end = (put > getoff && (put - base_io) < 0x100000u) ? put : (base_io + 0x100000u);
        for (;;) {
            const size_t get_off = (size_t)(getoff & 0xFFFFFu);
            budget--;
            const u8* const pword = cur_page_ptr + get_off;
            /* Wave 53D: prefetch the next two cache lines. Prefetches never fault
             * and the tail past `put` is still mapped page memory, so issue them
             * unconditionally instead of paying two range tests per packet. */
            GCM_PREFETCH_T0(pword + 64);
            GCM_PREFETCH_R(pword + 128);
            const u32 w = gcm_be32_w(pword);
            /* Bulk-skip runs of empty (all-zero) NOP words. A zero word is a
             * valid zero-count packet and padding between packets often spans
             * many words; count/budget accounting matches the single-word path. */
            if (__builtin_expect(w == 0u, 0) &&
                __builtin_expect(getoff < put, 1)) {
                u32 end = getoff + 4u;
                const u32 lim = (seg_end < put) ? seg_end : put;
                const u8* const zp = pword + 4u;
                const u32 avail = lim - end;
                /* A lone NOP is the common case: one scalar peek handles it
                 * without touching SIMD or calling the run scanner. Only when
                 * the next word is also zero do we hand the run off. */
                if (avail >= 4u && budget > 0) {
                    u32 raw32;
                    __builtin_memcpy(&raw32, zp, 4);
                    if (raw32 == 0u) {
                        const u32 moved = gcm_fifo_zero_run(zp, avail, budget);
                        end += moved;
                        budget -= (int)(moved >> 2);
                    }
                }
                getoff = end;
                last_ring_off = end;
                if (end >= seg_end || budget <= 0) break;
                continue;
            }
            const u32 count = (w >> 18) & 0x7FFu;
            const u32 hdr_tag = w & 0xE003E003u;

            if (__builtin_expect(hdr_tag == 0u, 1)) {
                if (__builtin_expect(count == 0u, 0)) {
                    getoff += 4u;
                    if (getoff - 4u < put) last_ring_off = getoff;
                    if (getoff >= seg_end || budget <= 0) break;
                    continue;
                }
                const u32 method = w & 0x1FFCu;
                const u32 bytes = count << 2;
                const u32 next_off = getoff + 4u + bytes;
                if (__builtin_expect(get_off + 4u + bytes <= 0x100000u, 1)) {
                    const u8* const args = pword + 4u;
                    if (__builtin_expect(method == NV4097_NO_OPERATION, 0)) {
                        getoff = next_off; goto next_pkt_n;
                    }
                    const u32 tc_off = method - 0x1EFCu;
                    if (__builtin_expect(tc_off < 0x84u, 1)) {
                        if (__builtin_expect(bytes <= 0x84u - tc_off, 1)) {
                            if (count == 1u && tc_off == 0u)
                                st->transform_constant_load = gcm_be32_w(args);
                            else
                                gcm_fifo_copy_tconst_w(st, method, count, args, drain_tv);
                            getoff = next_off;
                            goto next_pkt_n;
                        }
                    }
                    if (__builtin_expect(count == 1u, 1)) {
                        const u32 d = gcm_be32_w(args);
                        if (__builtin_expect((method - NV4097_SET_TEXTURE_OFFSET) < RSX_MAX_TEXTURES * 0x20u, 1)) {
                            const u32 tex_off = method - NV4097_SET_TEXTURE_OFFSET;
                            const u32 unit = tex_off >> 5;
                            rsx_texture_state* const t = &st->textures[unit];
                            u32* const slot = &t->offset + ((tex_off >> 2) & 7u);
                            const u32 umask = 1u << unit;
                            if (st->texture_dirty_mask & umask) {
                                *slot = d;
                            } else if (*slot != d) {
                                *slot = d;
                                t->dirty = 1;
                                st->texture_dirty_mask |= umask;
                                st->texture_dirty = 1;
                            } else if (__builtin_expect(g_rsx_tex_b8_maybe || ((t->format >> 8) & 0x9Fu) == 0x81u, 0)) {
                                t->dirty = 1;
                                st->texture_dirty_mask |= umask;
                                st->texture_dirty = 1;
                            }
                            getoff = next_off; goto next_pkt_n;
                        }
                        if (__builtin_expect((method - NV4097_SET_VERTEX_DATA_ARRAY_OFFSET) < RSX_MAX_VERTEX_ATTRIBS * 4u, 1)) {
                            rsx_vertex_attrib* const a = &st->vertex_attribs[(method - NV4097_SET_VERTEX_DATA_ARRAY_OFFSET) >> 2];
                            if (a->offset != d) { a->offset = d; st->vertex_dirty = 1; g_rsx_vattr_gen++; }
                            getoff = next_off; goto next_pkt_n;
                        }
                        if (__builtin_expect((method - NV4097_SET_VERTEX_DATA_ARRAY_FORMAT) < RSX_MAX_VERTEX_ATTRIBS * 4u, 1)) {
                            rsx_vertex_attrib* const a = &st->vertex_attribs[(method - NV4097_SET_VERTEX_DATA_ARRAY_FORMAT) >> 2];
                            if (a->format != d) {
                                const u32 sz = (d >> 4) & 0xFu;
                                a->type = d & 0xFu; a->size = sz;
                                a->stride = (d >> 8) & 0xFFu; a->frequency = d >> 16;
                                a->enabled = (sz != 0u); a->format = d;
                                st->vertex_dirty = 1; g_rsx_vattr_gen++;
                            }
                            getoff = next_off; goto next_pkt_n;
                        }
                        switch (method) {
                        case NV4097_SET_BEGIN_END:
                            if (d == 0u) {
                                if (__builtin_expect(st->imm_count == 0u, 1)) {
                                    st->in_begin_end = 0; getoff = next_off;
                                    goto next_pkt_n;
                                }
                                goto mblk_dispatch;
                            }
                            rsx_begin_draw_fast(st, d); getoff = next_off;
                            goto next_pkt_n;
                        case NV4097_DRAW_INDEX_ARRAY:
                            rsx_draw_index_run(st, d & 0xFFFFFFu, (d >> 24) + 1u);
                            getoff = next_off; goto next_pkt_n;
                        case NV4097_DRAW_ARRAYS:
                            rsx_process_method(st, method, d);
                            getoff = next_off; goto next_pkt_n;
                        case NV4097_SET_INDEX_ARRAY_ADDRESS:
                            st->index_array_offset = d; getoff = next_off; goto next_pkt_n;
                        case NV4097_SET_INDEX_ARRAY_DMA:
                            st->index_array_dma = d; getoff = next_off; goto next_pkt_n;
                        case NV4097_SET_SHADER_PROGRAM:
                            if (st->shader_program != d) { st->shader_program = d; st->fragment_program_addr = d & ~0x3u; st->shader_dirty = 1; }
                            getoff = next_off; goto next_pkt_n;
                        case NV4097_SET_SHADER_CONTROL:
                            if (st->shader_control != d) { st->shader_control = d; st->shader_dirty = 1; }
                            getoff = next_off; goto next_pkt_n;
                        case NV4097_SET_TRANSFORM_PROGRAM_START:
                            if (st->transform_program_start != d) { st->transform_program_start = d; st->vp_dirty = 1; st->shader_dirty = 1; }
                            getoff = next_off; goto next_pkt_n;
                        case NV4097_SET_TRANSFORM_PROGRAM_LOAD:
                            st->vp_ucode_write = d * 16u;
                            if (st->transform_program_load != d) { st->transform_program_load = d; st->shader_dirty = 1; }
                            getoff = next_off; goto next_pkt_n;
                        case NV4097_SET_COLOR_MASK:
                            if (st->color_mask != d) { st->color_mask = d; st->color_mask_dirty = 1; }
                            getoff = next_off; goto next_pkt_n;
                        case NV4097_SET_BLEND_ENABLE: {
                            const int v = d ? 1 : 0;
                            if (st->blend_enable != v) { st->blend_enable = v; st->blend_dirty = 1; }
                            getoff = next_off; goto next_pkt_n;
                        }
                        case NV4097_SET_DEPTH_TEST_ENABLE: {
                            const int v = d ? 1 : 0;
                            if (st->depth_test_enable != v) { st->depth_test_enable = v; st->depth_dirty = 1; }
                            getoff = next_off; goto next_pkt_n;
                        }
                        case NV4097_SET_DEPTH_MASK: {
                            const int v = d ? 1 : 0;
                            if (st->depth_mask != v) { st->depth_mask = v; st->depth_dirty = 1; }
                            getoff = next_off; goto next_pkt_n;
                        }
                        case NV4097_SET_ALPHA_TEST_ENABLE: {
                            const int v = d ? 1 : 0;
                            if (st->alpha_test_enable != v) { st->alpha_test_enable = v; st->alpha_dirty = 1; }
                            getoff = next_off; goto next_pkt_n;
                        }
                        default:
                            break;
                        }
                        if (__builtin_expect(method == 0x0050u, 0)) {
                            if (g_rsx_vtx_sync) g_rsx_vtx_sync();
                            g_rsx_last_reference = d;
                            gcm_ref_push_at(d, getoff);
                            getoff = next_off; goto next_pkt_n;
                        }
                        if (__builtin_expect((method - NV4097_SET_TRANSFORM_PROGRAM) < 32u * 4u, 0)) {
                            extern volatile u32 g_rsx_vp_gen;
                            u32 wp = st->vp_ucode_write;
                            if (__builtin_expect(wp + 4u <= sizeof(st->vp_ucode), 1)) {
                                const int grew = (wp + 4u > st->vp_ucode_bytes);
                                int changed = grew;
                                if (!grew) {
                                    u32 old; __builtin_memcpy(&old, &st->vp_ucode[wp], 4);
                                    if (old != d) { __builtin_memcpy(&st->vp_ucode[wp], &d, 4); changed = 1; }
                                } else {
                                    __builtin_memcpy(&st->vp_ucode[wp], &d, 4);
                                }
                                wp += 4u;
                                st->vp_ucode_write = wp;
                                if (grew) st->vp_ucode_bytes = wp;
                                if (changed) { g_rsx_vp_gen++; st->vp_dirty = 1; }
                            }
                            getoff = next_off; goto next_pkt_n;
                        }
                        if (__builtin_expect((method - 0x1C00u) < RSX_MAX_VERTEX_ATTRIBS * 16u && !st->in_begin_end, 0)) {
                            u32* const dst = (u32*)&st->vertex_data4f[0][0] + ((method - 0x1C00u) >> 2);
                            if (*dst != d) { *dst = d; g_rsx_vattr_gen++; }
                            getoff = next_off; goto next_pkt_n;
                        }
                        const int sr = gcm_fifo_handle_state1_cold(st, method, d, getoff);
                        if (__builtin_expect(sr == 2, 0)) goto stop_sema;
                        if (__builtin_expect(sr == 0, 1)) { getoff = next_off; goto next_pkt_n; }
                        /* Single-word VOFF/VFMT/TC3/VD4F/VP/REC verbs fall through to
                         * the block dispatch below instead of the generic slow path. */
                    } else if (__builtin_expect(method == NV4097_SET_INDEX_ARRAY_ADDRESS && count == 2u, 1)) {
                        st->index_array_offset = gcm_be32_w(args);
                        st->index_array_dma = gcm_be32_w(args + 4u);
                        getoff = next_off; goto next_pkt_n;
                    }

mblk_dispatch:
                    {
                        const int mr = gcm_fifo_handle_mblk_fast(st, method, count, args, getoff, drain_tv);
                        if (__builtin_expect(mr != 0, 0)) goto stop_sema;
                        getoff = next_off;
                        goto next_pkt_n;
                    }
next_pkt_n:
                    if (__builtin_expect(getoff < seg_end && budget > 0, 1)) continue;
                    if (getoff - bytes - 4u < put) last_ring_off = getoff - bytes;
                    break;
                }
                if (getoff < put) last_ring_off = getoff + 4u;
                if (__builtin_expect((method - 0x64u) <= 8u, 0)) {
                    if (gcm_fifo_handle_sema(getoff, 0u, method, count)) goto stop_sema;
                } else {
                    gcm_fifo_handle_generic_slow(st, getoff, 0u, 0u, method, count);
                }
                getoff = next_off;
                break;
            }

            if (__builtin_expect(hdr_tag == 0x40000000u, 1)) {
                if (__builtin_expect(count == 0u, 0)) {
                    getoff += 4u;
                    if (getoff - 4u < put) last_ring_off = getoff;
                    if (getoff >= seg_end || budget <= 0) break;
                    continue;
                }
                const u32 method = w & 0x1FFCu;
                const u32 bytes = count << 2;
                const u32 next_off = getoff + 4u + bytes;
                if (__builtin_expect(method == NV4097_DRAW_INDEX_ARRAY && get_off + 4u + bytes <= 0x100000u, 1)) {
                    const u8* const args = pword + 4u;
                    if (count == 1u) {
                        const u32 d = gcm_be32_w(args);
                        rsx_draw_index_run(st, d & 0xFFFFFFu, (d >> 24) + 1u);
                    } else if (drain_dcoal && st->primitive_type == RSX_PRIMITIVE_TRIANGLES) {
                        u32 i = 0, d = gcm_be32_w(args);
                        for (;;) {
                            const u32 f0 = d & 0xFFFFFFu;
                            u32 lastc = (d >> 24) + 1u, tot = lastc, j = i + 1u, next_d = 0u;
                            int have_next = 0;
                            while (lastc == 256u && j < count) {
                                next_d = gcm_be32_w(args + 4u * j);
                                if ((next_d & 0xFFFFFFu) != f0 + tot) { have_next = 1; break; }
                                lastc = (next_d >> 24) + 1u; tot += lastc; j++;
                            }
                            rsx_draw_index_run(st, f0, tot);
                            if (j > i + 1u) { g_gcm_dcoal_runs++; g_gcm_dcoal_words += (j - i); }
                            if (j >= count) break;
                            i = j; d = have_next ? next_d : gcm_be32_w(args + 4u * i);
                        }
                    } else {
                        for (u32 i = 0; i < count; i++) {
                            const u32 d = gcm_be32_w(args + 4u * i);
                            rsx_draw_index_run(st, d & 0xFFFFFFu, (d >> 24) + 1u);
                        }
                    }
                    getoff = next_off;
                    if (__builtin_expect(getoff < seg_end && budget > 0, 1)) continue;
                    if (getoff - bytes - 4u < put) last_ring_off = getoff - bytes;
                    break;
                }
                if (getoff < put) last_ring_off = getoff + 4u;
                if (__builtin_expect(method == NV4097_NO_OPERATION, 0)) {
                    getoff = next_off;
                    break;
                }
                if (__builtin_expect((method - 0x64u) <= 8u, 0)) {
                    if (gcm_fifo_handle_sema(getoff, 2u, method, count)) goto stop_sema;
                } else if (get_off + 4u + bytes <= 0x100000u) {
                    gcm_fifo_handle_misc_args(st, getoff, 2u, method, count, pword + 4u);
                } else {
                    gcm_fifo_handle_generic_slow(st, getoff, 2u, 0u, method, count);
                }
                getoff = next_off;
                break;
            }

            if (getoff < put) last_ring_off = getoff + 4u;
            if (__builtin_expect((w - 0xFEAD0000u) < 0x00020000u, 0)) {
                if ((w & 0xFFFFFF00u) == GCM_FLIP_NOTE || (w & 0xFFFF0000u) == 0xFEAD0000u) {
                    getoff += 4u;
                    if (gcm_fifo_handle_flip_word(w, getoff, put)) {
                        why_code = GCM_WALK_WHY_FLIP;
                        goto stop_sema;
                    }
                    break;
                }
            }
            const u32 type = w >> 29;
            if (__builtin_expect(type == 1u, 0)) {  /* JUMP */
                const u32 tgt = w & 0x1FFFFFFCu;
                if (__builtin_expect(tgt == getoff, 0)) {
                    if (put != getoff) {
                        s_last_ring_off = last_ring_off;
                        gcm_fifo_dump_around(getoff);
                        getoff = gcm_fifo_resync_why("jump-park", getoff, put);
                    }
                    goto stop_sema;
                }
                const u32 tgt_page = tgt >> 20;
                if (__builtin_expect(tgt_page != (base_io >> 20), 0)) {
                    const u16 ep = s_ea_address_table[tgt_page];
                    if (__builtin_expect(ep == 0xFFFFu, 0)) {
                        s_last_ring_off = last_ring_off;
                        gcm_fifo_bad_branch("JUMP", tgt, w);
                        gcm_fifo_dump_around(getoff);
                        getoff = gcm_fifo_resync_why("unmapped-JUMP", getoff, put);
                        goto stop_sema;
                    }
                    base_io = tgt_page << 20;
                    cur_page_ptr = vm + ((u32)ep << 20);
                    GCM_PREFETCH_R(cur_page_ptr + (tgt - base_io));
                }
                getoff = tgt;
                if (__builtin_expect(getoff == put || budget <= 0, 0)) goto stop_sema;
                seg_end = (put > getoff && (put - base_io) < 0x100000u) ? put : (base_io + 0x100000u);
                continue;
            }
            if (__builtin_expect((w & 3u) == 2u, 0)) {  /* CALL */
                const u32 tgt = w & 0x1FFFFFFCu;
                const u32 tgt_page = tgt >> 20;
                if (__builtin_expect(tgt_page != (base_io >> 20), 0)) {
                    const u16 ep = s_ea_address_table[tgt_page];
                    if (__builtin_expect(ep == 0xFFFFu, 0)) {
                        s_last_ring_off = last_ring_off;
                        gcm_fifo_bad_branch("CALL", tgt, w);
                        getoff = gcm_fifo_resync_why("unmapped-CALL", getoff, put);
                        goto stop_sema;
                    }
                    base_io = tgt_page << 20;
                    cur_page_ptr = vm + ((u32)ep << 20);
                    GCM_PREFETCH_R(cur_page_ptr + (tgt - base_io));
                }
                s_fifo_calloff = getoff + 4u;
                getoff = tgt;
                if (__builtin_expect(getoff == put || budget <= 0, 0)) goto stop_sema;
                seg_end = (put > getoff && (put - base_io) < 0x100000u) ? put : (base_io + 0x100000u);
                continue;
            }
            if (__builtin_expect(w == 0x00020000u, 0)) {  /* RET */
                getoff = s_fifo_calloff;
                s_fifo_calloff = 0u;
                const u32 ret_page = getoff >> 20;
                if (__builtin_expect(ret_page != (base_io >> 20), 0)) {
                    const u16 ep = s_ea_address_table[ret_page];
                    if (__builtin_expect(ep != 0xFFFFu, 1)) {
                        base_io = ret_page << 20;
                        cur_page_ptr = vm + ((u32)ep << 20);
                        GCM_PREFETCH_R(cur_page_ptr + (getoff - base_io));
                    } else {
                        break;
                    }
                }
                if (__builtin_expect(getoff == put || budget <= 0, 0)) goto stop_sema;
                seg_end = (put > getoff && (put - base_io) < 0x100000u) ? put : (base_io + 0x100000u);
                continue;
            }
            if (__builtin_expect(type == 0u || type == 2u, 0)) {
                const u32 subch = (w >> 13) & 7u, method = w & 0x1FFCu;
                if (count) {
                    if (subch == 0u && (method - 0x64u) <= 8u) {
                        if (gcm_fifo_handle_sema(getoff, type, method, count)) goto stop_sema;
                    } else {
                        gcm_fifo_handle_generic_slow(st, getoff, type, subch, method, count);
                    }
                }
                getoff += 4u + (count << 2);
                break;
            }
            getoff += 4u;
            break;
        }
    }

stop_sema:
    *p_getoff = getoff;
    *p_last_ring_off = last_ring_off;
    return ((u64)why_code << 32) | (u32)budget;
}

static int s_gcm_rate_dbg = -1;
static int s_gcm_ctxdbg = -1;
static int s_gcm_draindbg = -1;
static int s_gcm_eq_put = -1;
static int s_gcm_circle_passes = -1;
static int s_w12_fast_static_ok = -1;
static int s_w12_tcf = 0;
#ifdef GCM_TC_VECTOR
static int s_w12_tv = 0;
#endif
static int s_w12_gf = 0;
static int s_w12_direct = 0, s_w12_direct_phase = 0;
static int s_w12_idx = 0, s_w12_idx_phase = 0;
static int s_w12_sp = 0, s_w12_sp_phase = 0;
static int s_w12_sp2 = 0, s_w12_sp2_load_dbg = 0;
static int s_w12_recdbg = 0, s_w12_tf = 0, s_w12_fp_dump = 0, s_w12_vdata_dbg = 0, s_w12_surf_dbg = 0;

static GCM_NOINLINE void gcm_init_drain_flags(void)
{
    s_gcm_rate_dbg = getenv("GCM_RATE") ? 1 : 0;
    s_gcm_ctxdbg = getenv("GCM_CTXDBG") ? 1 : 0;
    s_gcm_draindbg = getenv("GCM_DRAINDBG") ? 1 : 0;
    { const char* e = getenv("GCM_GET_EQ_PUT"); s_gcm_eq_put = e ? atoi(e) : 0; }
    { const char* e = getenv("GCM_FIFO_CIRCLE_PASSES"); s_gcm_circle_passes = e ? atoi(e) : 4; }
    { const char* e = getenv("GCM_TC_FAST"); s_w12_tcf = (e && *e == '0') ? 0 : 1;
      if (getenv("TCONST_DBG") || getenv("SEQ_DBG") || getenv("LOAD_DBG") ||
          getenv("RSX_TRACE") || getenv("TCONST_FIFO") || getenv("GCM_VAL_WATCH") ||
          rsx_live_draw_enabled() || rsx_draw_engine_enabled()) s_w12_tcf = 0; }
#ifdef GCM_TC_VECTOR
    { const char* e = getenv("TC_VEC"); s_w12_tv = (e && *e == '0') ? 0 : 1;
      fprintf(stderr, "[TC_VEC] v221C vectorised transform-constant block store: %s (TC_VEC=0 = off; ABX 0x100000 = off)%c", s_w12_tv ? "ON" : "off", 10); }
#endif
    { const char* e = getenv("GCM_GEN_FAST"); s_w12_gf = (e && *e == '0') ? 0 : 1;
      if (getenv("GCM_SUBCH7") || getenv("GCM_OBJDBG") || getenv("GCM_SUBCH_GATE") || getenv("GCM_VAL_WATCH") ||
          getenv("RSX_LIVE_FEED_DBG") || rsx_live_draw_enabled() || rsx_draw_engine_enabled()) s_w12_gf = 0;
      fprintf(stderr, "[GCM] v180 generic method fast path %s (GCM_GEN_FAST)%c", s_w12_gf ? "ON" : "off", 10); }
    { const char* e = getenv("GCM_FIFO_DIRECT");
      const char* p = getenv("GCM_FIFO_DIRECT_PHASE");
      s_w12_direct = (e && *e == '0') ? 0 : 1;
      s_w12_direct_phase = (p && *p == '1') ? 1 : 0;
      fprintf(stderr, "[GCM] v228 direct mapped FIFO argument reads %s (GCM_FIFO_DIRECT=0 off%s)%c",
              s_w12_direct ? "ON" : "off",
              s_w12_direct_phase ? "; GCM_FIFO_DIRECT_PHASE: even=new, odd=old" : "", 10); }
    { const char* e = getenv("GCM_INDEX_SETUP");
      const char* p = getenv("GCM_INDEX_SETUP_PHASE");
      s_w12_idx = (e && *e == '0') ? 0 : 1;
      s_w12_idx_phase = (p && *p == '1') ? 1 : 0;
      const char* pd = getenv("RSX_PREDISPATCH");
      if (getenv("RSX_TRACE") || getenv("IMM_MTRACE") || getenv("RSX_MHIST") || (pd && *pd == '0')) s_w12_idx = 0;
      fprintf(stderr, "[GCM] v231 paired index-array setup %s (GCM_INDEX_SETUP=0 off%s)%c",
              s_w12_idx ? "ON" : "off", s_w12_idx_phase ? "; phase even=new, odd=old" : "", 10); }
    { const char* e = getenv("GCM_STATE_PACKET");
      const char* p = getenv("GCM_STATE_PACKET_PHASE");
      s_w12_sp = (e && *e == '0') ? 0 : 1;
      s_w12_sp_phase = (p && *p == '1') ? 1 : 0;
      if (getenv("RSX_TRACE") || getenv("IMM_MTRACE") || getenv("RSX_MHIST") ||
          getenv("TCONST_DBG") || getenv("SEQ_DBG")) s_w12_sp = 0;
      fprintf(stderr, "[GCM] v245E state-packet dispatch %s (GCM_STATE_PACKET=0 off%s)%c",
              s_w12_sp ? "ON" : "off", s_w12_sp_phase ? "; phase even=new, odd=old" : "", 10); }
    { const char* e2 = getenv("GCM_STATE_PACKET2");
      s_w12_sp2 = (e2 && *e2 == '0') ? 0 : 1;
      s_w12_sp2_load_dbg = getenv("LOAD_DBG") ? 1 : 0;
      fprintf(stderr, "[GCM] v246B state-packet ranges 2 (transform program, texture control3, vp/scissor/blend/depth/tc_load) %s (GCM_STATE_PACKET2=0 off)%c",
              s_w12_sp2 ? "ON" : "off", 10); }
    s_w12_recdbg = getenv("GCM_RECDBG") ? 1 : 0;
    { const char* tf_e = getenv("TCONST_FIFO"); s_w12_tf = (tf_e && atoi(tf_e) != 0) ? 1 : 0; }
    { const char* fp_e = getenv("FP_DUMP"); s_w12_fp_dump = (fp_e && *fp_e) ? 1 : 0; }
    s_w12_vdata_dbg = getenv("VDATA_DBG") ? 1 : 0;
    s_w12_surf_dbg = (getenv("SURFDBG") || getenv("RTT_DUMP")) ? 1 : 0;
    s_gcm_ref_push_log = getenv("GCM_REFLOG") ? 1 : 0;
    s_gcm_ref_pub_log  = getenv("GCM_REFPUB") ? 1 : 0;
    s_w12_fast_static_ok = (s_w12_direct && s_w12_tcf && s_w12_gf && s_w12_idx &&
                            s_w12_sp && s_w12_sp2 && !s_w12_recdbg && !s_w12_tf &&
                            !s_w12_sp2_load_dbg && !s_w12_fp_dump && !s_w12_vdata_dbg &&
                            !s_w12_surf_dbg) ? 1 : 0;
}

static GCM_NOINLINE u32 gcm_maybe_recycle_title_ring(u32 put, const char* why)
{
    if (!s_gcm_ctx_out_ea) return put;
    const u32 ctx = vm_read32(s_gcm_ctx_out_ea);
    if (!ctx) return put;
    const u32 cur = vm_read32(ctx + 0x8);
    const u32 end = vm_read32(ctx + 0x4);
    if (__builtin_expect(cur < end && (!s_title_overran || cur + GCM_RECYCLE_SLACK < end), 1))
        return put;
    const u32 begin = vm_read32(ctx + 0x0);
    if (!begin || end <= begin) return put;
    const u32 io_begin_chk = gcm_ea2io(begin);
    int head_consumed =
        (io_begin_chk != 0xFFFFFFFFu) &&
        (s_fifo_getoff == put ||
         (s_fifo_getoff > io_begin_chk &&
          s_fifo_getoff - io_begin_chk >= GCM_RECYCLE_MARGIN));
    if (!strcmp(why, "flip") && s_fifo_getoff != put) head_consumed = 0;
    if (cur >= end) { head_consumed = 1; s_title_overran = 1; }
    if (cur >= begin && cur + GCM_RECYCLE_SLACK >= end && head_consumed && s_title_overran) {
        const u32 io_begin = io_begin_chk;
        if (io_begin != 0xFFFFFFFFu) {
            const u32 jmp_at = (cur + 4 <= end) ? cur : end - 4;
            vm_write32(jmp_at, 0x20000000u | io_begin);
            vm_write32(ctx + 0x8, begin);
            vm_write32(GCM_CONTROL_GUEST_ADDR + 0, io_begin);
            s_fifo_getoff = io_begin;
            put = io_begin;
            static int n = 0;
            if ((n < 8 && n++ < 8))
                fprintf(stderr, "[cellGcmSys] recycled the title's own ring "
                        "(ctx=0x%08X begin=0x%08X end=0x%08X) -- its callback "
                        "does not%c", ctx, begin, end, 10);
        }
    }
    return put;
}

/* Debug/override FIFO walker (fast static path disabled). Outlined from the
 * drain entry so the default fast path stays small and keeps its registers:
 * this body is only reached when a diagnostic/live-engine switch or A/B phase
 * selects it. Returns the remaining budget in the low 32 bits and the
 * GCM_WALK_WHY_* stop reason in the high 32 bits, matching gcm_fifo_walk_fast. */
static GCM_NOINLINE u64 gcm_fifo_walk_slow(
    rsx_state* const st, const u32 put, int budget,
    const int drain_abx, const int drain_ab_odd)
{
    u32 why_code = GCM_WALK_WHY_CAUGHT_UP;
    const int drain_tcf = s_w12_tcf;
#ifdef GCM_TC_VECTOR
    const int drain_tv = s_w12_tv && !(drain_abx & 0x100000);
#endif
    const int drain_gf = s_w12_gf && !(drain_abx & 0x2000);
    const int drain_direct = s_w12_direct && (!s_w12_direct_phase || !drain_ab_odd);
    const int drain_idx_setup = s_w12_idx && (!s_w12_idx_phase || !drain_ab_odd);
    const int drain_sp = s_w12_sp && (!s_w12_sp_phase || !drain_ab_odd);
    const int drain_sp2 = s_w12_sp2;
    const int sp2_load_dbg = s_w12_sp2_load_dbg;

    u32 cur_io_page = 0xFFFFFFFFu;
    u32 cur_ea_base = 0;
    const u8* cur_page_ptr = NULL;

    while (s_fifo_getoff != put && budget-- > 0) {
        const u32 get_page = s_fifo_getoff >> 20;
        const u32 get_off = s_fifo_getoff & 0xFFFFFu;
        u32 ea, w;
        if (__builtin_expect(get_page == cur_io_page, 1)) {
            ea = cur_ea_base | get_off;
            w = drain_direct ? gcm_read_be32_direct(cur_page_ptr + get_off) : vm_read32(ea);
        } else {
            ea = gcm_io2ea(s_fifo_getoff);
            if (__builtin_expect(!ea, 0)) {
                /* get is sitting on an IO offset with no mapping -- the title
                 * branched into a region and then unmapped it, or the offset was
                 * never valid. Breaking silently (what this did) leaves get stuck
                 * there FOREVER: it can never reach put, the FIFO stops draining,
                 * no fences publish, and anything waiting on ctrl->ref hangs with
                 * nothing logged. Resynchronise to put instead. Commands between
                 * here and put are lost, which is bad, but a permanently dead FIFO
                 * is worse -- and now it says so. */
                static u32 last_bad; static int n;
                if (s_fifo_getoff != last_bad || n < 4) {
                    last_bad = s_fifo_getoff;
                    if ((n < 16 && n++ < 16))
                        fprintf(stderr, "[cellGcmSys] FIFO get=0x%08X has no IO "
                                "mapping -- resyncing to put=0x%08X\n",
                                s_fifo_getoff, put);
                }
                s_fifo_getoff = put;
                why_code = GCM_WALK_WHY_NO_IO;
                break;
            }
            if (__builtin_expect(vm_base != NULL, 1)) {
                cur_io_page = get_page;
                cur_ea_base = ea & ~0xFFFFFu;
                cur_page_ptr = vm_base + cur_ea_base;
            }
            w = (drain_direct && cur_page_ptr) ? gcm_read_be32_direct(cur_page_ptr + get_off) : vm_read32(ea);
        }
        /* Only remember offsets BELOW put -- those are positions in the
         * ring the title is writing. A park in another region is where the
         * walker gave up, not how far it got through the ring. */
        if (s_fifo_getoff < put) s_last_ring_off = s_fifo_getoff + 4;
        _Static_assert((GCM_TRACE_N & (GCM_TRACE_N - 1u)) == 0, "GCM_TRACE_N must be a power of 2");
        if (__builtin_expect(s_w12_recdbg, 0)) {
            const u32 tr_idx = s_tr_i & (GCM_TRACE_N - 1u);
            s_tr_off[tr_idx] = s_fifo_getoff;
            s_tr_w[tr_idx] = w;
            s_tr_i++;
        }
        u32 type = w >> 29;

        if (__builtin_expect((w & 0xFFFFFF00u) == GCM_FLIP_NOTE, 0)) {   /* v62: flip position marker (no-op for the RSX) */
            u32 id = w & 7u;
            if (s_display_buffer_set[id]) g_gcm_fifo_flip_off = s_display_buffers[id].offset;
            { static int once = 0; if (!once) { once = 1;
                fprintf(stderr, "[GCM] v62 ordered flips: first FIFO flip marker reached (buffer %u)%c", id, 10); } }
            s_fifo_getoff += 4;
            continue;
        }
        if (__builtin_expect((w & 0xFFFF0000u) == 0xFEAD0000u, 0)) {
            /* lv1 driver flip: statically-linked libgcm cellGcmSetFlip writes
             * this word into the FIFO instead of calling any import. Fire the
             * flip (status/count/handler) and STOP this drain so the ticker's
             * flip-gated present shows exactly the completed frame -- draining
             * on would mix the next frame's head into the batch (wave: every
             * frame split across 4 presents, layout flashing/zooming). */
            extern s32 cellGcmSetFlipCommand(u32 bufferId);
            s_fifo_getoff += 4;
            /* Count the flip WORDS the title actually writes into the FIFO,
             * separately from the presents that result. When a title stops
             * appearing on screen the first question is which side stopped:
             * this counter still climbing while presents do not is a runtime
             * problem, both stopping together is the guest's. */
            { static unsigned long long flips = 0;
              const int dbg = (gcm_diag_mask() & GCM_DIAG_FLIPCOUNT) ? 1 : 0;
              ++flips;
              if (dbg && (flips <= 8ull || (flips % 200ull) == 0))
                  fprintf(stderr, "[flipword] %llu FIFO flip words decoded%c",
                          flips, 10); }
            if ((w & 0xFFFFFF00u) == GCM_FLIP_MARKER) {
                /* Queued by _cellGcmSetFlipCommand, which already did the
                 * guest-visible half of the request. */
                s_current_display_buffer_id = w & 7u;
                if (s_display_buffer_set[w & 7u]) g_gcm_fifo_flip_off = s_display_buffers[w & 7u].offset;   /* v62 */
                s_flip_pending = 1;
                s_flip_request_count++;
            } else {
                cellGcmSetFlipCommand(w & 0xFFu);
            }
            /* ...unless the FIFO is badly backlogged. One flip per drain is
             * right while `get` is keeping up with `put`; when it is megabytes
             * behind it is a deadlock, because the title's ring can only be
             * reclaimed as `get` advances. VF5 submits ~5x faster than one
             * flip per drain consumes, so its 4 MB ring fills, its own
             * buffer-full callback can never free space, and AMGL prints
             * "Command Buffer Overflow" forever. Past the threshold keep
             * draining -- the intermediate presents are frames we are too far
             * behind to show anyway. No-op for a title that is keeping up. */
            if (put < s_fifo_getoff ||
                put - s_fifo_getoff < GCM_FIFO_CATCHUP_BYTES)
                { why_code = GCM_WALK_WHY_FLIP; break; }
            continue;
        }

        if (type == 1) {                       /* JUMP: 0x20000000 | offset */
            { const int _rd = (gcm_diag_mask() & GCM_DIAG_RECDBG) ? 1 : 0;
              if (__builtin_expect(_rd != 0, 0))
                  fprintf(stderr, "[JMP] %08X -> %08X (put=%08X)\n",
                          s_fifo_getoff, w & 0x1FFFFFFCu, put); }
            { u32 tgt = w & 0x1FFFFFFCu;
              if (__builtin_expect((tgt >> 20) != cur_io_page && !gcm_io2ea(tgt), 0)) { gcm_fifo_bad_branch("JUMP", tgt, w); gcm_fifo_dump_around(s_fifo_getoff); s_fifo_getoff = gcm_fifo_resync_why("unmapped-JUMP", s_fifo_getoff, put); break; }
              /* A JUMP to its own address is the "park the RSX here" idiom:
               * the title leaves it at the write head so the GPU stops if it
               * catches up, and overwrites it when the next segment is
               * appended. Taking it re-reads the same word forever -- 38.8 M
               * times in one Twisted Metal run, which is the drain burning the
               * CPU the guest needs. Stop this pass instead; the next one
               * re-reads the word, so a patched jump is still followed. */
              if (tgt == s_fifo_getoff) {
                  /* Parked. If the title has meanwhile moved `put` somewhere
                   * else, it has switched to its other segment and left this
                   * park standing -- it only patches a park when it reuses that
                   * block. Waiting for a patch that will not come freezes the
                   * FIFO for the rest of the run, so follow the write head. */
                  if (put != s_fifo_getoff) { gcm_fifo_dump_around(s_fifo_getoff);
                                              s_fifo_getoff = gcm_fifo_resync_why("jump-park", s_fifo_getoff, put); }
                  break;
              }
              s_fifo_getoff = tgt; }
            continue;
        }
        if ((w & 3) == 2) {                    /* CALL: offset | 2 */
            { u32 tgt = w & 0x1FFFFFFCu;
              if (__builtin_expect((tgt >> 20) != cur_io_page && !gcm_io2ea(tgt), 0)) { gcm_fifo_bad_branch("CALL", tgt, w); s_fifo_getoff = gcm_fifo_resync_why("unmapped-CALL", s_fifo_getoff, put); break; }
              s_fifo_calloff = s_fifo_getoff + 4;
              s_fifo_getoff  = tgt; }
            continue;
        }
        if (w == 0x00020000u) {                /* RET */
            s_fifo_getoff = s_fifo_calloff;
            s_fifo_calloff = 0;
            continue;
        }
        if (type == 0 || type == 2) {          /* method (incrementing / NI) */
            u32 count  = (w >> 18) & 0x7FF;
            u32 method = w & 0x1FFCu;
            u32 subch  = (w >> 13) & 7;
            /* v65 FAST PATH: vertex-program constant uploads (SET_TRANSFORM_CONSTANT_LOAD +
             * SET_TRANSFORM_CONSTANT[0..31], 0x1F00-0x1F7C; 0x1F80+ are other methods, e.g. 0x1FC0/0x1FF0) are ~57% of every method in the city (~200k per
             * frame). The generic path below spends ~a dozen debug-switch checks per word and
             * then walks rsx_process_method's if-chain to reach the same 3-line store. Whole
             * incrementing block, one IO page: store straight into the state, exactly as
             * rsx_process_method does. GCM_TC_FAST=0 off (also off with TCONST_DBG/SEQ_DBG). */
            { if (drain_tcf && type == 0 && subch == 0 && count && method >= 0x1EFCu && method + 4u * (count - 1u) < 0x1F80u) {
                  const u32 io0 = s_fifo_getoff + 4u, io1 = s_fifo_getoff + 4u * count;
                  const u32 p0 = io0 >> 20;
                  const u32 ea0 = (p0 == cur_io_page) ? (cur_ea_base | (io0 & 0xFFFFFu)) : gcm_io2ea(io0);
                  if (ea0 && p0 == (io1 >> 20)) {
                      const u8* p = vm_base + ea0;
                      const int tv_now =
#ifdef GCM_TC_VECTOR
                          drain_tv;
#else
                          0;
#endif
                      gcm_fifo_copy_tconst(st, method, count, p, tv_now);
                      s_fifo_getoff += 4u + count * 4u;
                      continue;
                  }
              } }
            /* TCONST_FIFO=1: how the title actually streams vertex constants.
             * NV4097_SET_TRANSFORM_CONSTANT is a 32-register window; if a block
             * arrives NON-INCREMENTING then every dword carries the same method
             * and any handler that derives the constant slot from the method
             * offset writes them all on top of each other. */
            { static int tf = -1;
              if (tf < 0) { const char* e = getenv("TCONST_FIFO"); tf = e ? atoi(e) : 0; }
              if (tf && subch == 0) {
                  static u32 hist[2048]; static u32 tot[2048]; static int dumped = 0;
                  u32 mi = (method >> 2) & 2047;
                  hist[mi]++; tot[mi] += count;
                  static u64 seen = 0;
                  if (++seen == 200000ull && !dumped) { dumped = 1;
                      fprintf(stderr, "[TCFIFO] method histogram (blocks, dwords):%c", 10);
                      for (u32 k = 0; k < 2048; k++) if (hist[k])
                          fprintf(stderr, "[TCFIFO]   0x%04X  %8u blocks %10u dwords%c",
                                  k << 2, hist[k], tot[k], 10);
                  }
              } }
            /* NV406E semaphore: OFFSET(0x64) / ACQUIRE(0x68) / RELEASE(0x6C).
             *
             * These were falling through to rsx_process_method as "unknown method" --
             * i.e. no-ops. A title that syncs with cellGcmSetFlipCommandWithWaitLabel and
             * cellGcmGetLabelAddress (Twisted Metal does both) then waits on a label the
             * RSX is supposed to write and never sees it move, so it never appends its
             * next FIFO segment and the GPU sits on a park forever.
             *
             * RELEASE writes the value; ACQUIRE stops this drain pass without consuming
             * the method, so the next pass re-reads it -- which is what the hardware does
             * while it waits. Semaphore offsets index the same label window
             * cellGcmGetLabelAddress hands out. */
            if (subch == 0 && (method == 0x64u || method == 0x68u || method == 0x6Cu)) {
                int sem_blocked = 0;
                for (u32 i = 0; i < count; i++) {
                    u32 dea = gcm_io2ea(s_fifo_getoff + 4 + i * 4);
                    if (!dea) break;
                    u32 m = (type == 0) ? method + i * 4 : method;
                    u32 v = vm_read32(dea);
                    u32 la = GCM_LABEL_GUEST_BASE + (s_sema_offset & 0xFFFFu);
                    { static int sn = 0; const int rd = (gcm_diag_mask() & GCM_DIAG_RECDBG) ? 1 : 0;
                      if (__builtin_expect(rd && (sn < 12 && sn++ < 12), 0))
                        fprintf(stderr, "[SEMA] m=0x%02X v=0x%08X off=0x%X\n", m, v, s_sema_offset); }
                    if (m == 0x68u) { static unsigned long s_acq = 0; if (((++s_acq) & 0x3FFFu) == 1)   /* v173 diag */
                        fprintf(stderr, "[SEMA] NV406E acquire #%lu: label 0x%X = 0x%08X, want 0x%08X%c", s_acq, la, vm_read32(la), v, 10); }
                    if (m == 0x68u) { extern void rsx_ww_bump(void); rsx_ww_bump(); }   /* v219 VC_WW: SPU-released data */
                    if (m == 0x64u)      s_sema_offset = v;
                    else if (m == 0x6Cu) { extern void (*g_rsx_vtx_sync)(void); if (g_rsx_vtx_sync) g_rsx_vtx_sync(); vm_write32(la, v); }
                    else if (m == 0x68u && vm_read32(la) != v) {
            /* GCM_SEMA_ACQUIRE=1 makes ACQUIRE actually block, which is what
             * the hardware does. Off by default: a title whose label nothing
             * ever writes would wedge the drain permanently, and RELEASE on
             * its own is the half that unblocks a waiting guest. */
            /* v50: default ON with a timeout. inFamous makes the RSX wait on a label
             * that the SPU skinning jobs release; without the wait, characters were
             * drawn from half-skinned vertex buffers (missing knees/forearms, see-
             * through NPC limbs, flicker). Not blocking a thread: this drain pass just
             * stops and the next one re-checks. A label that never arrives within
             * GCM_SEMA_TIMEOUT ms (default 50) is skipped as before, with a log line.
             * GCM_SEMA_ACQUIRE=0 restores the never-wait behaviour. */
            static int blk = -1; static long tmo = 50;
            static u32 w_get = 0xFFFFFFFFu; static clock_t w_t0 = 0;
            static unsigned long n_wait = 0, n_tmo = 0;
            if (blk < 0) { const char* e = getenv("GCM_SEMA_ACQUIRE"); blk = e ? atoi(e) : 1;
                const char* t = getenv("GCM_SEMA_TIMEOUT"); if (t && *t) tmo = atol(t);
                fprintf(stderr, "[SEMA] v50 acquire waits %s (timeout %ld ms)%c", blk ? "ON" : "OFF", tmo, 10); }
            if (blk) {
                clock_t now = clock();
                if (w_get != s_fifo_getoff) { w_get = s_fifo_getoff; w_t0 = now; n_wait++;
                    if (n_wait <= 6 || (n_wait % 20000) == 0)
                        fprintf(stderr, "[SEMA] acquire #%lu waits: label 0x%X has 0x%08X, want 0x%08X (%lu timeouts)%c",
                                n_wait, la, vm_read32(la), v, n_tmo, 10); }
                /* short spin first: 64x pause before syscall SwitchToThread so near-ready SPU
                 * labels release in ~0.3 us instead of a 2-5 us kernel yield */
                { for (int _p = 0; _p < 64; _p++) {
                      if (vm_read32(la) == v) break;
#if defined(__x86_64__) || defined(_M_X64)
                      __builtin_ia32_pause();
#endif
                  }
                  if (vm_read32(la) != v) {
                  LARGE_INTEGER f, a, b; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&a);
                  do { if (vm_read32(la) == v) break; SwitchToThread(); QueryPerformanceCounter(&b); }
                  while ((b.QuadPart - a.QuadPart) * 1000000LL / f.QuadPart < 1500);
                  if (__builtin_expect(v243c_rfbound_on(), 0)) {   /* v243C RFBOUND: walker time spent on SPU labels */
                      QueryPerformanceCounter(&b); const long long d = b.QuadPart - a.QuadPart;
                      g_v243c_st[4] += d; g_v243c_st[6]++;
                      if (a.QuadPart - g_v243c_st[7] < f.QuadPart / 5000) g_v243c_st[5] += d; } } }
                if (vm_read32(la) == v) { w_get = 0xFFFFFFFFu; continue; }
                if ((long)(now - w_t0) * 1000L / (long)CLOCKS_PER_SEC < tmo) { sem_blocked = 1; break; }
                n_tmo++;
                if (n_tmo <= 8) fprintf(stderr, "[SEMA] acquire timed out after %ld ms: label 0x%X = 0x%08X, want 0x%08X -- skipped%c",
                                        tmo, la, vm_read32(la), v, 10);
                w_get = 0xFFFFFFFFu;
            }
        }
                }
                if (sem_blocked) break;
                s_fifo_getoff += 4 + count * 4;
                continue;
            }
            /* v180 GCM_GEN_FAST (default 1; 0 = off): ordinary subchannel-0 method blocks (~150k words/frame in
             * the city after the v65 constant fast path) skip the per-word debug switches below (GCM_SUBCH7,
             * GCM_OBJDBG, GCM_SUBCH_GATE, GCM_VAL_WATCH, live/dispatch engines, RSX_LIVE_FEED_DBG -- any of them
             * set turns this path off) and the per-word IO lookup: one lookup per block when the block's data
             * sits in one 1 MB IO page. Per word it does exactly what the subch-0 branch below does:
             * rsx_process_method, the SET_REFERENCE fence push, the GET_REPORT answer. */
            { if (drain_gf && subch == 0 && count) {
                  const u32 io0 = s_fifo_getoff + 4u, io1 = s_fifo_getoff + 4u * count;
                  const u32 p0 = io0 >> 20;
                  const u32 ea0 = (p0 == cur_io_page) ? (cur_ea_base | (io0 & 0xFFFFFu)) : gcm_io2ea(io0);
                  if (ea0 && p0 == (io1 >> 20)) {
                      const u8* const fifo_args = vm_base + ea0;
                      const int direct_now = drain_direct;
#define GCM_FIFO_ARG(_i) \
    (direct_now ? \
        gcm_read_be32_direct(fifo_args + 4u * (_i)) : \
        vm_read32(ea0 + 4u * (_i)))
                      { if (drain_idx_setup && type == 0 &&
                            method == NV4097_SET_INDEX_ARRAY_ADDRESS && count == 2u) {
                            st->index_array_offset = GCM_FIFO_ARG(0);
                            st->index_array_dma = GCM_FIFO_ARG(1);
                            s_fifo_getoff += 12u;
                            continue;
                        }
                      }
                      { if (drain_sp && type == 0) {
                            if (count == 1u) {
                                /* Wave 23b: O(1) switch for single-word pure-assignment packets (no sequential if-chain!) */
                                switch (method) {
                                case NV4097_SET_BEGIN_END: {
                                    const u32 d = GCM_FIFO_ARG(0);
                                    if (d == 0) {
                                        if (st->imm_count == 0) {
                                            st->in_begin_end = 0;
                                            s_fifo_getoff += 8u;
                                            continue;
                                        }
                                    } else {
                                        static int s_fd_chk = -1;
                                        if (__builtin_expect(s_fd_chk < 0, 0)) {
                                            const char* e = getenv("FP_DUMP");
                                            s_fd_chk = (e && *e) ? 1 : 0;
                                        }
                                        if (__builtin_expect(!s_fd_chk, 1)) {
                                            extern void rsx_begin_draw_fast(rsx_state* state, u32 data);
                                            rsx_begin_draw_fast(st, d);
                                            s_fifo_getoff += 8u;
                                            continue;
                                        }
                                    }
                                    break;
                                }
                                case 0x1824u: { /* NV4097_DRAW_INDEX_ARRAY (1-word fast path) */
                                    const u32 d = GCM_FIFO_ARG(0);
                                    extern void rsx_draw_index_run(rsx_state* state, u32 first, u32 count);
                                    rsx_draw_index_run(st, d & 0xFFFFFFu, ((d >> 24) & 0xFFu) + 1u);
                                    s_fifo_getoff += 8u;
                                    continue;
                                }
                                case NV4097_SET_TRANSFORM_CONSTANT_LOAD:
                                    if (!sp2_load_dbg) {
                                        st->transform_constant_load = GCM_FIFO_ARG(0);
                                        s_fifo_getoff += 8u;
                                        continue;
                                    }
                                    break;
                                case NV4097_SET_SHADER_PROGRAM: {
                                    const u32 d = GCM_FIFO_ARG(0);
                                    st->shader_program = d;
                                    st->fragment_program_addr = d & ~0x3u;
                                    st->shader_dirty = 1;
                                    s_fifo_getoff += 8u;
                                    continue;
                                }
                                case NV4097_SET_SHADER_CONTROL:
                                    st->shader_control = GCM_FIFO_ARG(0);
                                    st->shader_dirty = 1;
                                    s_fifo_getoff += 8u;
                                    continue;
                                case NV4097_SET_TRANSFORM_PROGRAM_START: {
                                    const u32 d = GCM_FIFO_ARG(0);
                                    if (st->transform_program_start != d) st->vp_dirty = 1;
                                    st->transform_program_start = d;
                                    st->shader_dirty = 1;
                                    s_fifo_getoff += 8u;
                                    continue;
                                }
                                case NV4097_SET_TRANSFORM_PROGRAM_LOAD: {
                                    const u32 d = GCM_FIFO_ARG(0);
                                    st->transform_program_load = d;
                                    st->vp_ucode_write = d * 16u;
                                    st->shader_dirty = 1;
                                    s_fifo_getoff += 8u;
                                    continue;
                                }
                                case NV4097_SET_COLOR_MASK:
                                    st->color_mask = GCM_FIFO_ARG(0);
                                    st->color_mask_dirty = 1;
                                    s_fifo_getoff += 8u;
                                    continue;
                                case NV4097_SET_BLEND_EQUATION:
                                    st->blend_equation = GCM_FIFO_ARG(0);
                                    st->blend_dirty = 1;
                                    s_fifo_getoff += 8u;
                                    continue;
                                case NV4097_SET_CULL_FACE_ENABLE:
                                    st->cull_face_enable = GCM_FIFO_ARG(0) ? 1 : 0;
                                    s_fifo_getoff += 8u;
                                    continue;
                                case NV4097_SET_CULL_FACE:
                                    st->cull_face = GCM_FIFO_ARG(0);
                                    s_fifo_getoff += 8u;
                                    continue;
                                case NV4097_SET_FRONT_FACE:
                                    st->front_face = GCM_FIFO_ARG(0);
                                    s_fifo_getoff += 8u;
                                    continue;
                                case NV4097_SET_VERTEX_ATTRIB_OUTPUT_MASK:
                                    st->vertex_attrib_output_mask = GCM_FIFO_ARG(0);
                                    s_fifo_getoff += 8u;
                                    continue;
                                case 0x1FC0u: {
                                    const u32 d = GCM_FIFO_ARG(0);
                                    if (st->frequency_divider_op != d) {
                                        st->frequency_divider_op = d;
                                        { extern volatile u32 g_rsx_vattr_gen; g_rsx_vattr_gen++; }
                                    }
                                    s_fifo_getoff += 8u;
                                    continue;
                                }
                                case NV4097_SET_ALPHA_TEST_ENABLE:
                                    st->alpha_test_enable = GCM_FIFO_ARG(0) ? 1 : 0;
                                    st->alpha_dirty = 1;
                                    s_fifo_getoff += 8u;
                                    continue;
                                case NV4097_SET_ALPHA_FUNC:
                                    st->alpha_func = GCM_FIFO_ARG(0);
                                    st->alpha_dirty = 1;
                                    s_fifo_getoff += 8u;
                                    continue;
                                case NV4097_SET_ALPHA_REF:
                                    st->alpha_ref = GCM_FIFO_ARG(0);
                                    st->alpha_dirty = 1;
                                    s_fifo_getoff += 8u;
                                    continue;
                                case NV4097_SET_BLEND_ENABLE:
                                    st->blend_enable = GCM_FIFO_ARG(0) ? 1 : 0;
                                    st->blend_dirty = 1;
                                    s_fifo_getoff += 8u;
                                    continue;
                                case NV4097_SET_DEPTH_TEST_ENABLE:
                                    st->depth_test_enable = GCM_FIFO_ARG(0) ? 1 : 0;
                                    st->depth_dirty = 1;
                                    s_fifo_getoff += 8u;
                                    continue;
                                case NV4097_SET_DEPTH_MASK:
                                    st->depth_mask = GCM_FIFO_ARG(0) ? 1 : 0;
                                    st->depth_dirty = 1;
                                    s_fifo_getoff += 8u;
                                    continue;
                                case NV4097_SET_DEPTH_FUNC:
                                    st->depth_func = GCM_FIFO_ARG(0);
                                    st->depth_dirty = 1;
                                    s_fifo_getoff += 8u;
                                    continue;
                                default:
                                    break;
                                }
                            }
                            const u32 last_method = method + 4u * (count - 1u);
                            if (method >= NV4097_SET_VERTEX_DATA_ARRAY_OFFSET &&
                                last_method < NV4097_SET_VERTEX_DATA_ARRAY_OFFSET + RSX_MAX_VERTEX_ATTRIBS * 4u) {
                                u32 index = (method - NV4097_SET_VERTEX_DATA_ARRAY_OFFSET) >> 2;
                                int chg = 0;
                                for (u32 i = 0; i < count; i++) {
                                    const u32 d = GCM_FIFO_ARG(i);
                                    if (st->vertex_attribs[index + i].offset != d) {
                                        st->vertex_attribs[index + i].offset = d;
                                        chg = 1;
                                    }
                                }
                                if (chg) {
                                    st->vertex_dirty = 1;
                                    { extern volatile u32 g_rsx_vattr_gen; g_rsx_vattr_gen++; }
                                }
                                s_fifo_getoff += 4u + count * 4u;
                                continue;
                            }
                            if (method >= NV4097_SET_VERTEX_DATA_ARRAY_FORMAT &&
                                last_method < NV4097_SET_VERTEX_DATA_ARRAY_FORMAT + RSX_MAX_VERTEX_ATTRIBS * 4u) {
                                u32 index = (method - NV4097_SET_VERTEX_DATA_ARRAY_FORMAT) >> 2;
                                int chg = 0;
                                for (u32 i = 0; i < count; i++) {
                                    const u32 d = GCM_FIFO_ARG(i);
                                    rsx_vertex_attrib* const a = &st->vertex_attribs[index + i];
                                    if (a->format != d) {
                                        a->type = d & 0xFu;
                                        a->size = (d >> 4) & 0xFu;
                                        a->stride = (d >> 8) & 0xFFu;
                                        a->frequency = (d >> 16) & 0xFFFFu;
                                        a->enabled = (a->size != 0);
                                        a->format = d;
                                        chg = 1;
                                    }
                                }
                                if (chg) {
                                    st->vertex_dirty = 1;
                                    { extern volatile u32 g_rsx_vattr_gen; g_rsx_vattr_gen++; }
                                }
                                s_fifo_getoff += 4u + count * 4u;
                                continue;
                            }
                            if (method >= NV4097_SET_TEXTURE_OFFSET &&
                                last_method < NV4097_SET_TEXTURE_OFFSET + RSX_MAX_TEXTURES * 0x20u) {
                                extern int g_rsx_tex_b8_maybe;
                                u32 dmask = 0;
                                for (u32 i = 0; i < count; i++) {
                                    const u32 m = method + i * 4u;
                                    const u32 base = m - NV4097_SET_TEXTURE_OFFSET;
                                    const u32 unit = base >> 5;
                                    const u32 reg = base & 0x1Fu;
                                    const u32 d = GCM_FIFO_ARG(i);
                                    rsx_texture_state* const t = &st->textures[unit];
                                    u32* slot = &t->offset + (reg >> 2);
                                    if (*slot != d || __builtin_expect(g_rsx_tex_b8_maybe || ((t->format >> 8) & 0x9Fu) == 0x81u, 0)) {
                                        *slot = d;
                                        t->dirty = 1;
                                        dmask |= (1u << unit);
                                    }
                                }
                                if (dmask) {
                                    st->texture_dirty_mask |= dmask;
                                    st->texture_dirty = 1;
                                }
                                s_fifo_getoff += 4u + count * 4u;
                                continue;
                            }
                            /* v246B GCM_STATE_PACKET2=1 (default off; only acts where GCM_STATE_PACKET
                             * is active, so it shares GCM_STATE_PACKET_PHASE: even=new, odd=old): two more
                             * pure-assignment ranges from the perf181 [mhist] histogram.
                             *  - SET_TRANSFORM_PROGRAM 0x0B80..0x0BFC (17.6 % of generic words): the
                             *    rsx_process_method m_transform_program body, verbatim, per word in FIFO
                             *    order (incl. the per-word v64 g_rsx_vp_gen bump and vp_dirty).
                             *  - SET_TEXTURE_CONTROL3 0x1840..0x187C (2.3 %): process_texture_control3.
                             * Packets must lie wholly inside one range; anything else falls through. */
                            { if (drain_sp2) {
                                  if (method >= NV4097_SET_TRANSFORM_PROGRAM &&
                                      last_method < NV4097_SET_TRANSFORM_PROGRAM + 32u * 4u) {
                                      extern volatile u32 g_rsx_vp_gen;
                                      u32 w = st->vp_ucode_write;
                                      const u32 bytes = count * 4u;
                                      if (__builtin_expect(direct_now && w + bytes <= sizeof(st->vp_ucode), 1)) {
                                          const int grew = (w + bytes > st->vp_ucode_bytes);
                                          int changed = grew;
                                          u8* dst = &st->vp_ucode[w];
                                          u32 k = 0;
#ifdef GCM_TC_VEC_X86
                                          const __m256i sw = _mm256_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
                                                                              3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
                                          const __m128i sw128 = _mm256_castsi256_si128(sw);
                                          if (!grew) {
                                              for (; k + 8u <= count; k += 8u) {
                                                  const __m256i nv = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(fifo_args + 4u * k)), sw);
                                                  const __m256i ov = _mm256_loadu_si256((const __m256i*)(dst + 4u * k));
                                                  const __m256i x = _mm256_xor_si256(nv, ov);
                                                  if (__builtin_expect(!_mm256_testz_si256(x, x), 0)) {
                                                      _mm256_storeu_si256((__m256i*)(dst + 4u * k), nv);
                                                      changed = 1;
                                                  }
                                              }
                                          } else {
                                              for (; k + 8u <= count; k += 8u) {
                                                  const __m256i nv = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(fifo_args + 4u * k)), sw);
                                                  _mm256_storeu_si256((__m256i*)(dst + 4u * k), nv);
                                              }
                                          }
                                          if (k + 4u <= count) {
                                              const __m128i nv = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(fifo_args + 4u * k)), sw128);
                                              if (!grew) {
                                                  const __m128i ov = _mm_loadu_si128((const __m128i*)(dst + 4u * k));
                                                  const __m128i x = _mm_xor_si128(nv, ov);
                                                  if (__builtin_expect(!_mm_testz_si128(x, x), 0)) {
                                                      _mm_storeu_si128((__m128i*)(dst + 4u * k), nv);
                                                      changed = 1;
                                                  }
                                              } else {
                                                  _mm_storeu_si128((__m128i*)(dst + 4u * k), nv);
                                              }
                                              k += 4u;
                                          }
#elif defined(GCM_TC_SSE41_X86)
                                          const __m128i sw128 = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
                                          if (!grew) {
                                              for (; k + 4u <= count; k += 4u) {
                                                  const __m128i nv = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(fifo_args + 4u * k)), sw128);
                                                  const __m128i ov = _mm_loadu_si128((const __m128i*)(dst + 4u * k));
                                                  const __m128i x = _mm_xor_si128(nv, ov);
                                                  if (__builtin_expect(!_mm_testz_si128(x, x), 0)) {
                                                      _mm_storeu_si128((__m128i*)(dst + 4u * k), nv);
                                                      changed = 1;
                                                  }
                                              }
                                          } else {
                                              for (; k + 4u <= count; k += 4u) {
                                                  const __m128i nv = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(fifo_args + 4u * k)), sw128);
                                                  _mm_storeu_si128((__m128i*)(dst + 4u * k), nv);
                                              }
                                          }
#endif
                                          for (; k < count; k++) {
                                              const u32 d = gcm_read_be32_direct(fifo_args + 4u * k);
                                              if (!grew) {
                                                  u32 old; memcpy(&old, dst + 4u * k, 4);
                                                  if (old != d) { memcpy(dst + 4u * k, &d, 4); changed = 1; }
                                              } else {
                                                  memcpy(dst + 4u * k, &d, 4);
                                              }
                                          }
                                          w += bytes;
                                          st->vp_ucode_write = w;
                                          if (grew) st->vp_ucode_bytes = w;
                                          if (changed) { g_rsx_vp_gen++; st->vp_dirty = 1; }
                                      } else {
                                          int changed = 0;
                                          for (u32 i = 0; i < count; i++) {
                                              const u32 d = GCM_FIFO_ARG(i);
                                              if (w + 4 <= sizeof(st->vp_ucode)) {
                                                  u32 old; memcpy(&old, &st->vp_ucode[w], 4);
                                                  const int grew = (w + 4 > st->vp_ucode_bytes);
                                                  if (old != d || grew) {
                                                      memcpy(&st->vp_ucode[w], &d, 4);
                                                      if (grew) st->vp_ucode_bytes = w + 4;
                                                      changed = 1;
                                                  }
                                                  w += 4;
                                              }
                                          }
                                          st->vp_ucode_write = w;
                                          if (changed) { g_rsx_vp_gen++; st->vp_dirty = 1; }
                                      }
                                      s_fifo_getoff += 4u + count * 4u;
                                      continue;
                                  }
                                  if (method >= NV4097_SET_TEXTURE_CONTROL3 &&
                                      last_method < NV4097_SET_TEXTURE_CONTROL3 + RSX_MAX_TEXTURES * 4u) {
                                      const u32 unit0 = (method - NV4097_SET_TEXTURE_CONTROL3) >> 2;
                                      u32 dmask = 0;
                                      for (u32 i = 0; i < count; i++) {
                                          const u32 d = GCM_FIFO_ARG(i);
                                          rsx_texture_state* const t = &st->textures[unit0 + i];
                                          if (t->control3 != d) {
                                              t->control3 = d;
                                              t->dirty = 1;
                                              dmask |= (1u << (unit0 + i));
                                          }
                                      }
                                      if (dmask) {
                                          st->texture_dirty_mask |= dmask;
                                          st->texture_dirty = 1;
                                      }
                                      s_fifo_getoff += 4u + count * 4u;
                                      continue;
                                  }
                                  /* Pure-assignment state packets verified against rsx_commands.c (zero callbacks/side effects). */
                                  if (method >= NV4097_SET_VIEWPORT_HORIZONTAL &&
                                      last_method <= NV4097_SET_VIEWPORT_VERTICAL) {
                                      for (u32 i = 0; i < count; i++) {
                                          const u32 m = method + i * 4u;
                                          const u32 d = GCM_FIFO_ARG(i);
                                          if (m == NV4097_SET_VIEWPORT_HORIZONTAL) {
                                              st->viewport_x = d & 0xFFFFu;
                                              st->viewport_w = (d >> 16) & 0xFFFFu;
                                          } else {
                                              st->viewport_y = d & 0xFFFFu;
                                              st->viewport_h = (d >> 16) & 0xFFFFu;
                                          }
                                      }
                                      st->viewport_dirty = 1;
                                      s_fifo_getoff += 4u + count * 4u;
                                      continue;
                                  }
                                  if (method >= NV4097_SET_SCISSOR_HORIZONTAL &&
                                      last_method <= NV4097_SET_SCISSOR_VERTICAL) {
                                      for (u32 i = 0; i < count; i++) {
                                          const u32 m = method + i * 4u;
                                          const u32 d = GCM_FIFO_ARG(i);
                                          if (m == NV4097_SET_SCISSOR_HORIZONTAL) {
                                              st->scissor_x = d & 0xFFFFu;
                                              st->scissor_w = (d >> 16) & 0xFFFFu;
                                          } else {
                                              st->scissor_y = d & 0xFFFFu;
                                              st->scissor_h = (d >> 16) & 0xFFFFu;
                                          }
                                      }
                                      s_fifo_getoff += 4u + count * 4u;
                                      continue;
                                  }
                                  if (method >= NV4097_SET_BLEND_ENABLE &&
                                      last_method <= NV4097_SET_BLEND_FUNC_DFACTOR) {
                                      for (u32 i = 0; i < count; i++) {
                                          const u32 m = method + i * 4u;
                                          const u32 d = GCM_FIFO_ARG(i);
                                          if (m == NV4097_SET_BLEND_ENABLE)            st->blend_enable = d ? 1 : 0;
                                          else if (m == NV4097_SET_BLEND_FUNC_SFACTOR) st->blend_sfactor = d;
                                          else                                         st->blend_dfactor = d;
                                      }
                                      st->blend_dirty = 1;
                                      s_fifo_getoff += 4u + count * 4u;
                                      continue;
                                  }
                                  if (method == NV4097_SET_BLEND_EQUATION && count == 1u) {
                                      st->blend_equation = GCM_FIFO_ARG(0);
                                      st->blend_dirty = 1;
                                      s_fifo_getoff += 8u;
                                      continue;
                                  }
                                  if (method >= NV4097_SET_DEPTH_FUNC &&
                                      last_method <= NV4097_SET_DEPTH_TEST_ENABLE) {
                                      for (u32 i = 0; i < count; i++) {
                                          const u32 m = method + i * 4u;
                                          const u32 d = GCM_FIFO_ARG(i);
                                          if (m == NV4097_SET_DEPTH_FUNC)      st->depth_func = d;
                                          else if (m == NV4097_SET_DEPTH_MASK) st->depth_mask = d ? 1 : 0;
                                          else                                 st->depth_test_enable = d ? 1 : 0;
                                      }
                                      st->depth_dirty = 1;
                                      s_fifo_getoff += 4u + count * 4u;
                                      continue;
                                  }
                              }
                            }
                        }
                      }
                      /* v221C DCOAL (default ON; DCOAL=0 off; ABX 0x100000 = off for the in-run A/B): a NON-incrementing
                       * DRAW_INDEX_ARRAY packet carries one (first, count-1) word per 256 indices of ONE draw (libgcm
                       * splits every indexed draw that way; city: ~16.8k such words/frame vs ~9k draw records). The back
                       * end then paid the whole per-batch path (index read, VCACHE key + hash + memo + hash-table slot +
                       * entry, record merge) once per 256 indices, and 256-index windows of a mesh are often "sparse"
                       * (index span > count) = never cached (vib_build + conversion + GPU copy every frame). Contiguous
                       * arguments whose counts are all 256 (except the last) are handed over as ONE draw_indexed(first,
                       * total); the D3D12 back end cuts it into cacheable chunks itself (d3d12_draw_indexed, v221C) or
                       * re-splits it into the same 256 pieces. No state can change between the words of one packet.
                       * TRIANGLES only (strips/fans keep the per-word behaviour). */
                      if (type == 2 && method == 0x1824u && count == 1u) {
                          const u32 d = GCM_FIFO_ARG(0);
                          extern void rsx_draw_index_run(rsx_state* state, u32 first, u32 count);
                          rsx_draw_index_run(st, d & 0xFFFFFFu, ((d >> 24) & 0xFFu) + 1u);
                          s_fifo_getoff += 8u;
                          continue;
                      }
                      const int dco = (type == 2 && method == 0x1824u && count > 1 && gcm_dcoal_active() &&
                                       st->primitive_type == RSX_PRIMITIVE_TRIANGLES);
                      for (u32 i = 0; i < count; i++) {
                          const u32 m = (type == 0) ? method + i * 4u : method;
                          const u32 d = GCM_FIFO_ARG(i);
                          if (dco && i + 1 < count && ((d >> 24) & 0xFFu) == 0xFFu) {
                              const u32 f0 = d & 0xFFFFFFu; u32 tot = 256u, lastc = 256u, j = i;
                              while (j + 1 < count && lastc == 256u) {
                                  const u32 d2 = GCM_FIFO_ARG(j + 1);
                                  if ((d2 & 0xFFFFFFu) != f0 + tot) break;
                                  lastc = ((d2 >> 24) & 0xFFu) + 1u; tot += lastc; j++;
                              }
                              if (j > i) {
                                  extern void rsx_draw_index_run(rsx_state* state, u32 first, u32 count);
                                  rsx_draw_index_run(st, f0, tot);
                                  g_gcm_dcoal_runs++; g_gcm_dcoal_words += j - i + 1u;
                                  i = j;
                                  continue;
                              }
                          }
                          rsx_process_method(st, m, d);
                          if (m == 0x50) gcm_ref_push_at(g_rsx_last_reference, s_fifo_getoff);
                          else if (m == 0x1800) {
                              const u32 idx = (d & 0xFFFFFFu) / 16u;
                              { static int rn = 0; if ((rn < 6 && rn++ < 6)) printf("[GET_REPORT] type=%u idx=%u%c", d >> 24, idx, 10); }
                              if (idx < CELL_GCM_MAX_REPORT_COUNT) {
                                  s_report_data[idx].timestamp = get_timestamp_ns();
                                  s_report_data[idx].value = (d >> 24) == 1u ? 0xFFFFu : 0u;
                              }
                          }
                      }
#undef GCM_FIFO_ARG
                      s_fifo_getoff += 4 + count * 4;
                      continue;
                  }
              } }
            for (u32 i = 0; i < count; i++) {
                u32 dea = gcm_io2ea(s_fifo_getoff + 4 + i * 4);
                if (!dea) break;
                u32 m = (type == 0) ? method + i * 4 : method;
                /* GCM_SET_USER_COMMAND is method 0xEB00, which this decode
                 * splits into subchannel 7 / method 0x0B00 -- so it was landing
                 * in the 2D engine path and being dropped as unrecognised. It
                 * is not a 2D method at all: it tells the RSX to raise a
                 * USER_CMD interrupt, which is what ps1_netemu's flip path
                 * blocks on. */
                { static int sd = -1; static unsigned long s7 = 0;
                  if (sd < 0) sd = getenv("GCM_SUBCH7") ? 1 : 0;
                  if (sd && subch == 7 && ((s7 < 16 && s7++ < 16)))
                      fprintf(stderr, "[subch7] method=0x%04X data=0x%08X\n",
                              m, vm_read32(dea)); }
                if (subch == 7 && m == 0x0B00u) {
                    extern void rsx_raise_user_cmd(u32 arg);
                    rsx_raise_user_cmd(vm_read32(dea));
                    continue;
                }
                /* GCM_SUBCH1_3D=1: treat subchannel 1 as the 3D object too.
                 * The title issues NV4097 methods on it -- 0x1A80..0x1AC0 is
                 * SET_TEXTURE_OFFSET for units 4-6 -- and the 2D path silently
                 * discards whatever it does not recognise, so that state never
                 * reaches the renderer. SET_OBJECT binds are not tracked, which
                 * is what makes the subchannel-to-engine mapping a guess. */
                /* GCM_OBJDBG=1: log every SET_OBJECT (method 0). The handle a
                 * title binds to a subchannel is what says which engine that
                 * subchannel drives; comparing subchannel 1 against subchannel 0
                 * turns the routing below from a guess into a reading. */
                { static int od = -1;
                  if (od < 0) { const char* e = getenv("GCM_OBJDBG"); od = e ? 1 : 0; }
                  if (od && m == 0) {
                      static unsigned seen[8]; static int have[8];
                      const unsigned h = vm_read32(dea);
                      if (subch < 8 && (!have[subch] || seen[subch] != h)) {
                          have[subch] = 1; seen[subch] = h;
                          printf("[GCM-OBJ] subch=%u SET_OBJECT handle=0x%08X%c",
                                 subch, h, 10); fflush(stdout);
                      } } }
                /* The subchannel is a binding slot, not an engine selector: a
                 * title may bind NV4097 to something other than subchannel 0.
                 * Twisted Metal uses subchannel 1, and caner (canersaka) hit
                 * the same thing in Yakuza Dead Souls, where SPU-built command
                 * lists bind NV4097 elsewhere -- his rsx_live_draw.c masks the
                 * subchannel out of the method for exactly this reason.
                 *
                 * gcm_2d_method only ever handles subchannels 2..7 (NV3062,
                 * NV308A/NV309E, NV3089), so anything arriving on 1 was being
                 * dropped on the floor -- for this title that included
                 * SET_SHADER_PROGRAM, leaving one stale fragment program bound
                 * for every draw in the game. Treat the subchannels the 2D path
                 * does not claim as 3D. GCM_SUBCH1_2D=1 restores the old split.
                 */
                static int s1_2d = -1;
                if (s1_2d < 0) { const char* e = getenv("GCM_SUBCH1_2D"); s1_2d = e ? atoi(e) : 0; }
                /* GCM_SUBCH_GATE=<file>: while <file> exists, log every method on a
                 * non-zero subchannel -- what each binding slot actually carries. */
                { static const char* sg = (const char*)-1; static unsigned poll; static int open_g;
                  if (sg == (const char*)-1) sg = getenv("GCM_SUBCH_GATE");
                  const u32 cm3 = m & 0x1FFCu;
                  /* GCM_VAL_WATCH=<hex>: every FIFO word carrying that value, any method. */
                  { static u32 vw = 1;
                    if (vw == 1) { const char* e = getenv("GCM_VAL_WATCH"); vw = e ? (u32)strtoul(e, 0, 16) : 0; }
                    if (vw && vm_read32(dea) == vw) {
                        static int vn; if ((vn < 64 && vn++ < 64))
                            printf("[valwatch] subch=%u method=0x%04X = 0x%08X get=0x%X%c", subch, m, vw, s_fifo_getoff, 10);
                    } }
                  /* ...and surface offsets (colour 0x210/0x218/0x288/0x28C, zeta 0x214) and texture 1 offset */
                  if (sg && !subch && (cm3 == 0x210 || cm3 == 0x214 || cm3 == 0x218 || cm3 == 0x288 || cm3 == 0x28C ||
                                       cm3 == 0x1A20)) {
                      if ((poll++ & 255u) == 0) { FILE* g = fopen(sg, "rb"); open_g = g != NULL; if (g) fclose(g); }
                      if (open_g) printf("[surfreg] 0x%04X = 0x%08X%c", cm3, vm_read32(dea), 10);
                  }
                  if (sg && subch) {
                      if ((poll++ & 255u) == 0) { FILE* g = fopen(sg, "rb"); open_g = g != NULL; if (g) fclose(g); }
                      if (open_g) printf("[subch] %u 0x%04X = 0x%08X%c", subch, m, vm_read32(dea), 10);
                  } }
                /* Mirror the whole method stream into the live NV4097->D3D12
                 * engine (caner / canersaka). Inert unless RSX_LIVE_DRAW is set.
                 * It wants the raw method with its subchannel bits -- it
                 * canonicalises with & 0x1FFC itself. */
                { static int live = -1;
                  if (live < 0) live = rsx_live_draw_enabled();
                  if (live) rsx_live_draw_method((subch << 13) | m, vm_read32(dea)); }

                /* And into the platform-neutral register-file draw engine,
                 * which is the macOS path under PS3RECOMP_RSX_ENGINE=dispatch.
                 * It wants the raw method with its subchannel bits for the
                 * same reason the live engine does, and masks them itself. */
                { static int eng = -1;
                  if (eng < 0) eng = rsx_draw_engine_enabled();
                  if (eng) rsx_draw_engine_method((subch << 13) | m, vm_read32(dea)); }

                /* RSX_LIVE_FEED_DBG=1: what the FIFO actually carries. Counted
                 * for any run, live engine or not, so the method stream and the
                 * backend's draw callbacks can be compared in one measurement. */
                { static int fdbg = -1;
                  if (fdbg < 0) fdbg = getenv("RSX_LIVE_FEED_DBG") ? 1 : 0;
                  if (fdbg) {
                      static long long n_be = 0, n_va = 0, n_ia = 0, tick = 0;
                      const u32 cm = m & 0x1FFCu;
                      if      (cm == 0x1808u) n_be++;
                      else if (cm == 0x1814u) n_va++;
                      else if (cm == 0x1824u) n_ia++;
                      if (((++tick) % 200000) == 0)
                          printf("[feed] begin_end=%lld draw_arrays=%lld draw_index=%lld\n",
                                 n_be, n_va, n_ia), fflush(stdout);
                  } }

                /* Driver methods (0xE9xx, 0xEBxx) occupy bits 2-15 of the
                 * FIFO word; the standard 11-bit extraction (w & 0x1FFC)
                 * truncates them.  Reconstruct the full address the same way
                 * the draw-engine call above does. */
                { const u32 mfull = (subch << 13) | m;
                if (mfull == 0xEB00u || mfull == 0xEB04u) {
                    cellGcmQueueUserCommand(vm_read32(dea));
                } else if (mfull == 0xE920u || mfull == 0xE924u) {
                    cellGcmSetFlipCommand(vm_read32(dea) & 7u);
                } else if (subch == 0 || (subch == 1 && !s1_2d)) {
                    rsx_process_method(st, m, vm_read32(dea));
                    /* NV406E_SET_REFERENCE: queue the fence value for PACED
                     * publication (gcm_ref_publish below) instead of letting a
                     * later fence in the same batch overwrite it. */
                    if (m == 0x50) gcm_ref_push_at(g_rsx_last_reference, s_fifo_getoff);
                    /* NV4097_GET_REPORT: (type << 24) | offset into the report
                     * area. Sample counts are not measured, so a ZPASS query
                     * reports "visible" -- the conservative answer; reading 0
                     * tells the title every queried object is occluded. */
                    if (m == 0x1800) {
                        const u32 v = vm_read32(dea), idx = (v & 0xFFFFFFu) / 16u;
                        { static int rn = 0; if ((rn < 6 && rn++ < 6)) printf("[GET_REPORT] type=%u idx=%u%c", v >> 24, idx, 10); }
                        if (idx < CELL_GCM_MAX_REPORT_COUNT) {
                            s_report_data[idx].timestamp = get_timestamp_ns();
                            s_report_data[idx].value = (v >> 24) == 1u ? 0xFFFFu : 0u;
                        }
                    }
                } else
                    gcm_2d_method(subch, m, vm_read32(dea));
                }
            }
            s_fifo_getoff += 4 + count * 4;
            continue;
        }
        { static int _uw = 0; if ((_uw < 16 && _uw++ < 16) && getenv("RTT_DUMP"))
            fprintf(stderr, "[FIFOUW] unknown word 0x%08X at getoff 0x%X\n", w, s_fifo_getoff); }
        s_fifo_getoff += 4;                    /* unknown word: skip */
    }
    return ((u64)why_code << 32) | (u32)budget;
}

static void gcm_rsx_process_fifo_unlocked(void)
{
    static rsx_state s_state;
    static int  s_inited = 0;
    extern u32 g_rsx_last_reference;
    extern uint8_t* vm_base;

    if (__builtin_expect(s_w12_fast_static_ok < 0, 0)) gcm_init_drain_flags();
    { static unsigned _n = 0; static unsigned long long _t0 = 0;
      extern unsigned long long ps3_ms_now(void);
      if (__builtin_expect(s_gcm_rate_dbg, 0)) {
          _n++;
          unsigned long long now = ps3_ms_now();
          if (_t0 == 0) _t0 = now;
          if (now - _t0 >= 2000) {
              fprintf(stderr, "[RATE] drains/sec=%.0f\n", _n * 1000.0 / (now - _t0));
              _n = 0; _t0 = now;
          }
      } }

    if (__builtin_expect(!s_gcm_context_ea && !s_gcm_syscall_mode, 0)) return;
    if (__builtin_expect(!s_inited, 0)) { rsx_state_init(&s_state); s_inited = 1; }

    u32 put = vm_read32(GCM_CONTROL_GUEST_ADDR + 0);
    const int v243c_rb = v243c_rfbound_on_fast();

    /* Fast empty-FIFO path: avoid rsx_ww_bump, env checks, walker entry, redundant get/drained writes,
     * and ref-queue lock acquisition when nothing was submitted. */
    if (__builtin_expect(put == s_fifo_getoff && !s_gcm_ctxdbg && !s_gcm_draindbg && !v243c_rb, 0)) {
        const u32 cur_iogen = g_gcm_iomap_gen;
        if (__builtin_expect(cur_iogen != s_last_tex_iogen, 0)) {
            s_last_tex_iogen = cur_iogen;
            s_state.texture_dirty = 1;
            s_state.texture_dirty_mask = 0xFFFFu;
            s_last_drained_off = 0xFFFFFFFFu;
        }
        if (__builtin_expect((s_fifo_burned | s_fifo_stuck) != 0, 0)) {
            s_fifo_burned = 0;
            s_fifo_stuck = 0;
            s_fifo_stuck_last = s_fifo_getoff;
        }
        put = gcm_maybe_recycle_title_ring(put, "caught-up");
        if (__builtin_expect(s_fifo_getoff != s_last_drained_off, 0)) {
            g_gcm_fifo_drained_ea = gcm_io2ea(s_fifo_getoff);
            s_last_drained_off = s_fifo_getoff;
        }
        const u32 pub_get = s_gcm_eq_put ? put : s_fifo_getoff;
        if (__builtin_expect(pub_get != s_last_pub_get, 0)) {
            vm_write32(GCM_CONTROL_GUEST_ADDR + 4, pub_get);
            s_last_pub_get = pub_get;
        }
        if (__builtin_expect(GCM_ATOMIC_LOAD_RELX_U32(&s_ref_qhead) !=
                             GCM_ATOMIC_LOAD_RELX_U32(&s_ref_qtail), 0)) {
            AcquireSRWLockExclusive(&s_ref_pub_lock);
            gcm_ref_publish_one();
            ReleaseSRWLockExclusive(&s_ref_pub_lock);
        }
        return;
    }

    { extern void rsx_ww_bump(void); rsx_ww_bump(); }   /* v219 VC_WW: data behind a new put may be newer than the last poll */
    GCM_FENCE_ACQ();
    /* Wave 32: if any IO mapping changed since the previous drain, force a full texture re-bind
     * so skipping unchanged texture register writes can never leave a stale resolved EA. */
    { const u32 cur_iogen = g_gcm_iomap_gen;
      if (__builtin_expect(cur_iogen != s_last_tex_iogen, 0)) {
          s_last_tex_iogen = cur_iogen;
          s_state.texture_dirty = 1;
          s_state.texture_dirty_mask = 0xFFFFu;
          s_last_drained_off = 0xFFFFFFFFu;
      } }

    if (__builtin_expect(s_gcm_ctxdbg && s_gcm_ctx_out_ea, 0)) {
        static u32 last_ptr = 0xFFFFFFFFu, last_cur = 0xFFFFFFFFu;
        u32 ptr = vm_read32(s_gcm_ctx_out_ea);
        u32 cur = ptr ? vm_read32(ptr + 0x8) : 0;
        if (ptr != last_ptr || cur != last_cur) {
            last_ptr = ptr; last_cur = cur;
            fprintf(stderr, "[CTX] gCellGcmCurrentContext@0x%08X -> 0x%08X  "
                    "begin=%08X end=%08X current=%08X callback=%08X  (ours=0x%08X)\n",
                    s_gcm_ctx_out_ea, ptr,
                    ptr ? vm_read32(ptr + 0x0) : 0, ptr ? vm_read32(ptr + 0x4) : 0,
                    cur, ptr ? vm_read32(ptr + 0xC) : 0, s_gcm_context_ea);
            fflush(stderr);
        }
    }

    u32 start_off = s_fifo_getoff;
    static u32 s_v243c_put = 0xFFFFFFFFu; static int s_v243c_open = 0; static long long s_v243c_t0q = 0, s_v243c_busy = 0;
    LARGE_INTEGER v243c_q0 = {0};
    if (__builtin_expect(v243c_rb, 0)) {
        QueryPerformanceCounter(&v243c_q0);
        if (put != s_v243c_put && put != s_fifo_getoff) {
            if (!s_v243c_open) { s_v243c_open = 1; s_v243c_t0q = g_v243c_last_put_qpc ? g_v243c_last_put_qpc : v243c_q0.QuadPart; s_v243c_busy = 0; }
            s_v243c_put = put;
        }
    }
    if (__builtin_expect(s_gcm_draindbg, 0)) {
        static int n = 0;
        if (n++ % 60 == 0)
            printf("[DRAIN] getoff=%08X put=%08X ref=%08X ctx.current=%08X\n",
                   s_fifo_getoff, put, vm_read32(GCM_CONTROL_GUEST_ADDR + 8),
                   vm_read32(s_gcm_context_ea + 0x8));
    }

    { static int scanned = 0;
      static int s_scanref = -1; if (__builtin_expect(s_scanref < 0, 0)) s_scanref = getenv("GCM_SCANREF") ? 1 : 0;
      if (__builtin_expect(!scanned && s_scanref && put >= 0x19F0, 0)) { scanned = 1;
        unsigned found = 0;
        for (u32 io = 0; io + 8 <= put; io += 4) {
            u32 ea = gcm_io2ea(io); if (!ea) continue;
            u32 w = vm_read32(ea);
            if ((w & 0x1FFCu) == 0x0050u && (w >> 29) == 0) {
                u32 dea = gcm_io2ea(io + 4);
                fprintf(stderr, "[SCANREF] io=%08X w=%08X count=%u arg=%08X\n",
                        io, w, (w >> 18) & 0x7FFu, dea ? vm_read32(dea) : 0xDEADu);
                found++;
            }
        }
        fprintf(stderr, "[SCANREF] %u SET_REFERENCE in 0..%08X\n", found, put);
      } }

    { static int snap = -1;
      if (__builtin_expect(snap < 0, 0)) { const char* e = getenv("GCM_FIFO_SNAP"); snap = e ? atoi(e) : 0; }
      if (__builtin_expect(snap > 0 && put, 0)) {
          snap--;
          fprintf(stderr, "[SNAP] get=%08X put=%08X\n", s_fifo_getoff, put);
          for (int k = 0; k < 16; k++) {
              u32 gio = s_fifo_getoff + (u32)(k * 4), pio = put + (u32)(k * 4);
              u32 gea = gcm_io2ea(gio), pea = gcm_io2ea(pio);
              fprintf(stderr, "[SNAP]  get+%-3d io=%08X w=%08X   put+%-3d io=%08X w=%08X\n",
                      k * 4, gio, gea ? vm_read32(gea) : 0xDEADDEADu,
                      k * 4, pio, pea ? vm_read32(pea) : 0xDEADDEADu);
          }
          fflush(stderr);
      } }

    int budget = 0x100000;
    const char* why;

    extern volatile int g_abx;
    extern volatile int g_ab_phase;
    const int drain_abx = g_abx;
    const int drain_ab_odd = (g_ab_phase & 1);

    u64 walk_res;
    if (__builtin_expect(s_w12_fast_static_ok && !(drain_abx & 0x2000) &&
                         (!((s_w12_direct_phase | s_w12_idx_phase | s_w12_sp_phase) & drain_ab_odd)) &&
                         vm_base != NULL, 1)) {
        const int drain_tv_fast =
#ifdef GCM_TC_VECTOR
            s_w12_tv && !(drain_abx & 0x100000);
#else
            0;
#endif
        walk_res = gcm_fifo_walk_fast(&s_state, vm_base, &s_fifo_getoff,
                                      &s_last_ring_off, put, budget,
                                      drain_tv_fast, gcm_dcoal_active_abx(drain_abx));
    } else {
        walk_res = gcm_fifo_walk_slow(&s_state, put, budget, drain_abx, drain_ab_odd);
    }
    budget = (int)(u32)walk_res;
    why = s_gcm_walk_why[walk_res >> 32];

    /* Walker watchdog. Everything above recovers from a *recognised* stall --
     * a branch we cannot take, a park the title abandoned. A walker that stops
     * for any other reason simply freezes `get` for the rest of the run and
     * nothing renders again, and which of those happens is a race, so the same
     * boot renders one time in five. If `get` has not moved across several
     * passes while `put` is somewhere else, there is work the walker will
     * never reach: resynchronise to the write head. Same trade as the
     * unmapped-get path -- commands are lost, the FIFO lives. */
    /* The stuck-detector above only fires when `get` stops MOVING. A walker
     * going in circles moves plenty -- it just never arrives. Twisted Metal
     * and flOw both write one ring and their JUMPs lead to `put`; VF5 does
     * not. AMGL leaves libgcm's default ring at IO 0 parked on its own JUMP
     * loop and drives the RSX from a second buffer it mapped at IO 0xA00000,
     * so the walker circulates the default ring forever, `get` never reaches
     * `put`, the title's ring is never reclaimed, and AMGL prints "Command
     * Buffer Overflow" until it runs off the end of its own mapping.
     *
     * A drain that burns its ENTIRE word budget without arriving is that
     * signature: no legitimate frame leaves a million words pending, and a
     * genuine burst clears within a tick or two. Circling does not, so
     * require several passes in a row before following the write head.
     *
     * ponytail: consecutive-budget-burn is a heuristic, not a proof. The real
     * fix is knowing which buffer the RSX is bound to -- that needs the
     * SetQueueHandler / context-switch path modelled, not a walker rule. */
    { if (s_gcm_circle_passes && budget <= 0 && s_fifo_getoff != put) {
          if (++s_fifo_burned >= s_gcm_circle_passes) {
              static int n = 0;
              if ((n < 8 && n++ < 8))
                  fprintf(stderr, "[cellGcmSys] FIFO walker circling (get=0x%08X, "
                          "put=0x%08X, full budget burned x%d) -- following the "
                          "write head\n", s_fifo_getoff, put, s_fifo_burned);
              s_fifo_getoff = gcm_fifo_resync_why("circling", s_fifo_getoff, put);
              s_fifo_burned = 0;
          }
      } else s_fifo_burned = 0; }

    { if (s_fifo_getoff == s_fifo_stuck_last && s_fifo_getoff != put) {
          if (++s_fifo_stuck >= 8) { gcm_fifo_dump_around(s_fifo_getoff);
                                     s_fifo_getoff = gcm_fifo_resync_why("stuck-get", s_fifo_getoff, put); s_fifo_stuck = 0; }
      } else { s_fifo_stuck = 0; s_fifo_stuck_last = s_fifo_getoff; } }

    /* Publish progress: get chases put; ref advances at most ONE queued fence
     * per tick (gcm_ref_push/gcm_ref_publish_one above) so every SET_REFERENCE
     * value stays observable to equality-waiters. The wrap recycle path polls
     * the drained EA. */
    if (__builtin_expect(s_gcm_draindbg, 0)) {
        static int n2 = 0;
        if (n2++ % 60 == 0)
            fprintf(stderr, "[DRAINEND] %s: %08X -> %08X (%u bytes), put=%08X\n",
                    why, start_off, s_fifo_getoff, s_fifo_getoff - start_off, put);
    }
    put = gcm_maybe_recycle_title_ring(put, why);

    if (s_fifo_getoff != s_last_drained_off) {
        g_gcm_fifo_drained_ea = gcm_io2ea(s_fifo_getoff);
        s_last_drained_off = s_fifo_getoff;
    }
    { const u32 pub_get = s_gcm_eq_put ? put : s_fifo_getoff;
      if (pub_get != s_last_pub_get) {
          vm_write32(GCM_CONTROL_GUEST_ADDR + 4, pub_get);
          s_last_pub_get = pub_get;
      } }

    if (GCM_ATOMIC_LOAD_RELX_U32(&s_ref_qhead) != GCM_ATOMIC_LOAD_RELX_U32(&s_ref_qtail)) {
        AcquireSRWLockExclusive(&s_ref_pub_lock);                           /* ref */
        gcm_ref_publish_one();
        ReleaseSRWLockExclusive(&s_ref_pub_lock);
    }
    if (__builtin_expect(v243c_rb, 0)) {   /* v243C RFBOUND */
        LARGE_INTEGER q1; QueryPerformanceCounter(&q1);
        s_v243c_busy += q1.QuadPart - v243c_q0.QuadPart;
        if (s_v243c_open && s_fifo_getoff == put) {
            g_v243c_st[8] += q1.QuadPart - s_v243c_t0q; g_v243c_st[9] += s_v243c_busy; g_v243c_st[10]++; s_v243c_open = 0;
        }
    }
}

/* FIFO command-buffer-full callback body. The title's inline gcmReserve calls
 * context->callback(context, count) (routed here via the synthetic OPD) when the
 * ring's `current` nears `end`. Real libgcm flushes, waits for the RSX `get` to
 * pass, then recycles `current` to `begin`. We mirror that: wait (bounded) for
 * the ticker drain to consume everything up to `current`, then reset current to
 * begin. Runs on the guest thread; the ticker owns all rendering, so we only
 * pointer-shuffle here (the drain's own wrap-detect handles s_get). Without this
 * the ring never recycles and the whole pipeline wedges once the FIFO wraps
 * (~200 frames at the 256KB default), which looked like a GPU/driver hang. */
static u32 gcm_ea2io(u32 ea)
{
    const u32 page = ea >> 20;   /* u32 >> 20 is at most 4095: always in table */
    const u16 io_page = s_io_address_table[page];
    if (io_page == 0xFFFF) return 0xFFFFFFFFu;
    return ((u32)io_page << 20) | (ea & 0xFFFFFu);
}

void cellGcm_fifo_recycle(u32 ctx_ea)
{
    if (!ctx_ea) return;
    u32 begin   = vm_read32(ctx_ea + 0x0);
    u32 current = vm_read32(ctx_ea + 0x8);
    if (current <= begin) return;                       /* nothing to recycle */

    if (__builtin_expect((gcm_diag_mask() & GCM_DIAG_BLINKDBG) != 0, 0))
        printf("[RECYCLE] ring wrap: current=0x%08X -> begin=0x%08X\n", current, begin);

    const int s_recdbg = (gcm_diag_mask() & GCM_DIAG_RECDBG) ? 1 : 0;
    if (s_recdbg)
        fprintf(stderr, "[REC>] tid=%lu begin=%08X cur=%08X put=%08X get=%08X drained=%08X\n",
                (unsigned long)GetCurrentThreadId(), begin, current,
                vm_read32(GCM_CONTROL_GUEST_ADDR + 0),
                vm_read32(GCM_CONTROL_GUEST_ADDR + 4),
                g_gcm_fifo_drained_ea);

    /* Do what the SDK's default command-buffer-full callback does: append a
     * JUMP-to-begin at the write head and move `put` to begin. The FIFO walker
     * consumes the tail, follows the jump, and idles at begin; then it's safe
     * for the guest to write from begin (that region was consumed long ago). */
    u32 io_begin = gcm_ea2io(begin);
    if (io_begin != 0xFFFFFFFFu) {
        vm_write32(current, 0x20000000u | io_begin);            /* JUMP begin  */
        /* The jump has to be in guest memory before `put` moves behind the
         * walker's `get`. Program order is not enough on arm64: the walker
         * may observe the new `put`, find `get` != `put`, and read the old
         * word at `current` before the jump lands there. */
        GCM_FENCE_REL();
        vm_write32(GCM_CONTROL_GUEST_ADDR + 0, io_begin);        /* put = begin */
    }

    /* Wait (bounded ~2s) for the walker to consume the tail + take the jump so
     * no commands are lost; a stalled ticker degrades to dropped commands. */
    int spins = 0;
    while (g_gcm_fifo_drained_ea != begin && spins < 2000) { Sleep(1); spins++; }
    if (spins >= 2000) {
        static int warned = 0;
        if ((warned < 4 && warned++ < 4))
            printf("[cellGcmSys] fifo recycle: drain stalled (drained=0x%08X begin=0x%08X)\n",
                   g_gcm_fifo_drained_ea, begin);
    }

    vm_write32(ctx_ea + 0x8, begin);                    /* recycle ring to base */

    if (s_recdbg)
        fprintf(stderr, "[REC<] tid=%lu cur-now=%08X put=%08X get=%08X drained=%08X spins=%d\n",
                (unsigned long)GetCurrentThreadId(), vm_read32(ctx_ea + 0x8),
                vm_read32(GCM_CONTROL_GUEST_ADDR + 0),
                vm_read32(GCM_CONTROL_GUEST_ADDR + 4),
                g_gcm_fifo_drained_ea, spins);
}

/* NID: 0xDC09357E */
s32 cellGcmSetDisplayBuffer(u32 bufferId, u32 offset, u32 pitch,
                            u32 width, u32 height)
{
    printf("[cellGcmSys] SetDisplayBuffer(id=%u, offset=0x%X, pitch=%u, %ux%u)\n",
           bufferId, offset, pitch, width, height);

    if (bufferId >= CELL_GCM_MAX_DISPLAY_BUFFER_NUM)
        return CELL_GCM_ERROR_INVALID_VALUE;

    s_display_buffers[bufferId].offset = offset;
    s_display_buffers[bufferId].pitch  = pitch;
    s_display_buffers[bufferId].width  = width;
    s_display_buffers[bufferId].height = height;
    s_display_buffer_set[bufferId] = 1;
    s_display_buffer_mask |= 1u << bufferId;

    /* Tell the live engine too, or it has no registered scanout to present and
     * falls back to whatever surface happens to be current. Display buffers are
     * always in RSX local memory (location 0). */
    if (rsx_live_draw_enabled())
        rsx_live_draw_set_display_buffer(bufferId, 0, offset, pitch, width, height);
    if (rsx_draw_engine_enabled())
        rsx_draw_engine_set_display_buffer(bufferId, 0, offset, pitch, width, height);

    return CELL_OK;
}

/* Backend query (not a guest API): is this raw RSX offset a registered
 * display buffer? Used to split display draws (-> backbuffer) from
 * offscreen render-to-texture passes. */
int cellGcmOffsetIsDisplay(u32 offset)
{
    u32 mask = s_display_buffer_mask;
    while (mask) {
        const u32 i = (u32)__builtin_ctz(mask);
        if (s_display_buffers[i].offset == offset)
            return 1;
        mask &= mask - 1u;
    }
    return 0;
}

/* NID: 0xEAA52F23 */
/* How many display buffers the title has actually registered. cellResc needs
 * it to know how far to rotate its flip target; nothing else about the set is
 * anyone else's business, so this stays a count rather than exposing the array. */
u32 cellGcm_display_buffer_count(void)
{
    return (u32)__builtin_popcount(s_display_buffer_mask);
}

/* 2026-10-04: VRAM offset of the display buffer most recently flipped (DISPLAY_AS_RT
 * presents THIS buffer, not "the buffer of the frame's last display draw" -- the
 * UI pass lands in the other ping-pong buffer, which then never reached the
 * screen: inFamous lost its "Press Start" prompt). 0 = no flip yet. */
volatile u32 g_gcm_last_flip_off = 0;
/* v62 GCM_FLIP_ORDERED (default 1; 0 = off): g_gcm_last_flip_off is set when the PPU
 * REQUESTS the flip -- which, once the main thread runs a frame ahead of the RSX, is the
 * NEXT frame's buffer when the renderer presents: the screen then showed the ping-pong
 * buffer WITHOUT the UI pass (no 'Press Start', no HUD). cellGcmSetFlipCommand now also
 * drops a one-word marker into the guest command stream (as the real library writes its
 * flip there); the drain sets g_gcm_fifo_flip_off when it reaches it, so the backend
 * presents the buffer of the last flip the RSX has actually executed up to. */
/* ctx_override = 0 selects the default GCM context; otherwise the flip marker
 * is appended to the caller-provided command-buffer context. */
static void gcm_flip_note_into_fifo(u32 ctx_override, u32 bufferId, u32 diag)
{
    const u32 ctx = ctx_override ? ctx_override : s_gcm_context_ea;
    if (!ctx || !(diag & GCM_DIAG_FLIP_ORDERED)) return;
    const u32 end = vm_read32(ctx + 4), cur = vm_read32(ctx + 8);
    /* the default ring keeps its wrap reserve; inFamous flips through small per-buffer
     * contexts (4 KB each, CALLed from the main stream) that only need room for the word */
    const u32 need = (ctx == s_gcm_context_ea) ? GCM_RECYCLE_SLACK : 16u;
    if (!cur || cur + 4 + need > end || gcm_ea2io(cur) == 0xFFFFFFFFu) {
        static int n = 0; if (n < 4) { n++;
            fprintf(stderr, "[GCM] v62 flip marker skipped: ctx=0x%08X cur=0x%08X end=0x%08X io=0x%08X%c",
                    ctx, cur, end, cur ? gcm_ea2io(cur) : 0u, 10); }
        return;
    }
    vm_write32(cur, GCM_FLIP_NOTE | (bufferId & 7u));
    vm_write32(ctx + 8, cur + 4);
}
static s32 gcm_flip_request_diag(u32 bufferId, int in_fifo, u32 diag)
{
    hz_guest_flip();   /* v225A */
    if (bufferId < CELL_GCM_MAX_DISPLAY_BUFFER_NUM && s_display_buffer_set[bufferId])
        g_gcm_last_flip_off = s_display_buffers[bufferId].offset;
    /* FRAME_DRAWS=1: primitive batches per frame. Prints "[world] FIRST BIG FRAME"
     * the first time a frame carries >= 500 batches (inFamous: loading screen = 1,
     * in-world ~1270), then every 50th flip. Cheap, so it is safe to leave on. */
    { const int fd = (diag & GCM_DIAG_FRAME_DRAWS) ? 1 : 0;
      extern volatile unsigned g_rsx_frame_draws;
      extern volatile unsigned g_rsx_frame_verts;
      unsigned d = g_rsx_frame_draws; g_rsx_frame_draws = 0;
      unsigned v = g_rsx_frame_verts; g_rsx_frame_verts = 0;
      extern volatile unsigned g_rsx_frame_xverts; extern volatile unsigned long long g_rsx_frame_pbytes;
      unsigned xv = g_rsx_frame_xverts; g_rsx_frame_xverts = 0;
      unsigned long long pb = g_rsx_frame_pbytes; g_rsx_frame_pbytes = 0;
      if (fd) {
          static unsigned vmax = 0; if (v > vmax) vmax = v;
          extern unsigned long long ps3_ms_now(void);
          static unsigned long long n = 0, t0 = 0; static int big = 0;
          unsigned long long now = ps3_ms_now();
          if (!t0) t0 = now;
          ++n;
          if (d >= 500 && !big) { big = 1;
              fprintf(stderr, "[world] FIRST BIG FRAME: flip %llu at %llu ms, %u draws, %u verts (%u as triangle lists, %llu MB packed)%c",
                      n, now - t0, d, v, xv, pb >> 20, 10); }
          if ((n % 50ull) == 0)
          { fprintf(stderr, "[frame-draws] flip %llu at %llu ms: %u draws, %u verts (max %u in last 50; %u as tri lists, %llu MB packed)%c",
                    n, now - t0, d, v, vmax, xv, pb >> 20, 10); vmax = 0; }
      } }
    /* GCM_FLIPCOUNT=1: every flip, with a timestamp. FLIP_DBG caps at 20 lines,
     * which answers "did it ever flip?" and not "is it still flipping, and how
     * fast?" -- the question that matters when a title stops appearing on
     * screen. Virtua Fighter 5 does not use the in-FIFO 0xFEADxxxx flip word at
     * all (that counter stays at zero for the whole run); it flips through
     * cellGcmSetFlip, so this is where its frame rate actually is. */
    { const int dbg = (diag & GCM_DIAG_FLIPCOUNT) ? 1 : 0;
      if (dbg) {
          extern unsigned long long ps3_ms_now(void);
          static unsigned long long n = 0, t0 = 0;
          unsigned long long now = ps3_ms_now();
          if (!t0) t0 = now;
          ++n;
          if (n <= 400ull || (n % 10ull) == 0)
              fprintf(stderr, "[flip] %llu at %llu ms%c", n, now - t0, 10);
      } }

    /* GCM_FLIP_BT=<n>: dump the flipping thread's guest stack for the flips
     * around n. When a title renders correctly for a while and then stops
     * submitting -- no error, no unresolved import, no overflow -- the only
     * thing separating the last good frame from the first missing one is what
     * the render path was doing on each. This is the window onto that. */
    { static long long at = -2;
      if (at == -2) { const char* e = getenv("GCM_FLIP_BT"); at = e ? atoll(e) : -1; }
      if (at >= 0) {
          static unsigned long long m = 0;
          ++m;
          if ((long long)m >= at - 5 && (long long)m <= at + 5) {
              extern PPU_THREAD_LOCAL ppu_context* g_active_ctx;
              extern void ppu_dump_guest_stack(ppu_context*, const char*);
              if (g_active_ctx) {
                  char tag[48];
                  snprintf(tag, sizeof tag, "flip#%llu", m);
                  ppu_dump_guest_stack(g_active_ctx, tag);
                  { extern void ppu_dump_bctrl_ring(uint32_t, const char*);
                    ppu_dump_bctrl_ring((uint32_t)g_active_ctx->thread_id, tag); }
              }
          }
      } }

    { static int _n=0; if (__builtin_expect((diag & GCM_DIAG_FLIP_DBG) != 0, 0) && (_n < 20 && _n++ < 20))
        fprintf(stderr, "[FLIP] SetFlipCommand(buf=%u) set=%d\n",
                bufferId, bufferId < CELL_GCM_MAX_DISPLAY_BUFFER_NUM ? s_display_buffer_set[bufferId] : -1); }
    if (bufferId >= CELL_GCM_MAX_DISPLAY_BUFFER_NUM)
        return CELL_GCM_ERROR_INVALID_VALUE;

    if (!s_display_buffer_set[bufferId])
        return CELL_GCM_ERROR_INVALID_VALUE;


    /* in_fifo: the flip sits in the command stream as a GCM_FLIP_MARKER, and
     * the drain does this half when it reaches it (see the 0xFEAD case). */
    if (!in_fifo) {
        s_current_display_buffer_id = bufferId;
        s_flip_pending = 1;   /* ticker: present BEFORE the next drain */
        s_flip_request_count++;
    }
    /* Flip requested but not yet shown: a subsequent cellGcmSetWaitFlip blocks
     * until the present thread's cellGcmTickFlip marks it done (vsync). */
    s_flip_status = CELL_GCM_FLIP_STATUS_WAITING;
    s_last_flip_time = get_timestamp_ns();

    /* Invoke via OPD resolution, not a raw call into guest code.
     *
     * On hardware this callback fires when the flip COMPLETES, at vsync --
     * which is what cellGcmTickFlip does. Calling it again here, at request
     * time, is a compatibility wart: some titles need the early edge, but a
     * title that issues its first flip while still initialising then runs its
     * handler against half-built state. Tokyo Jungle faults that way, in
     * func_001F2D3C, dereferencing a singleton it has not constructed yet.
     * GCM_FLIPCB_ONTICK=1 leaves the callback to the tick alone. */
    if (s_flip_handler_opd && g_ps3_guest_caller && !(diag & GCM_DIAG_FLIPCB_ONTICK))
        g_ps3_guest_caller(s_flip_handler_opd, 0, 0, 0, 0, 0, 0, 0, 0);  /* head 0 = primary display */

    return CELL_OK;
}

static s32 gcm_flip_request(u32 bufferId, int in_fifo)
{
    return gcm_flip_request_diag(bufferId, in_fifo, gcm_diag_mask());
}

static s32 gcm_flip_command_ctx(u32 bufferId, u32 ctx_override)
{
    const u32 diag = gcm_diag_mask();
    if (bufferId < CELL_GCM_MAX_DISPLAY_BUFFER_NUM && s_display_buffer_set[bufferId])
        gcm_flip_note_into_fifo(ctx_override, bufferId, diag);   /* v62 */
    return gcm_flip_request_diag(bufferId, 0, diag);
}

s32 cellGcmSetFlipCommand(u32 bufferId)
{
    return gcm_flip_command_ctx(bufferId, 0u);
}

/* The real _cellGcmSetFlipCommand appends the flip to the command buffer, so
 * the RSX flips once it has executed everything queued before it. Firing it
 * at call time instead presented whatever the drain had reached by then --
 * and the title has not even flushed its frame's tail yet: The Simpsons Arcade
 * Game calls it with ctx->current ~2.4 KB past put, so frames showed without
 * their last draws (a dialog, a dimming overlay) for one flip. Write a marker
 * at ctx->current instead; the drain stops at it and fires the flip there,
 * exactly as it does for the 0xFEAD words a statically-linked libgcm emits.
 * Returns 0 when there is no room or ctx is not a mapped command buffer. */
static int gcm_flip_into_fifo(u32 ctx, u32 bufferId)
{
    if (!ctx || bufferId >= CELL_GCM_MAX_DISPLAY_BUFFER_NUM ||
        !s_display_buffer_set[bufferId]) return 0;
    const u32 end = vm_read32(ctx + 4), cur = vm_read32(ctx + 8);
    /* Never near the end: those bytes are the title's reserve before its
     * ring wraps, and the recycle above keys on them. */
    if (cur + 8 + GCM_RECYCLE_SLACK > end || gcm_ea2io(cur) == 0xFFFFFFFFu) return 0;
    vm_write32(cur, GCM_FLIP_MARKER | bufferId);
    /* Wrap here, on the guest thread, once the ring is nearly used -- what the
     * SDK's buffer-full callback does. Otherwise the drain thread recycles it
     * (see "recycled the title's own ring"), rewriting ctx->current and put
     * while the guest may be between advancing current and flushing: put
     * then lands on begin, the guest's closing fence is never executed, and
     * it spins on `ref` for good. Safe when the walker has left the head of
     * the ring well behind, which is the region the guest writes next. */
    const u32 begin = vm_read32(ctx), io_begin = gcm_ea2io(begin);
    if (end - (cur + 4) < GCM_FLIP_WRAP_BYTES && io_begin != 0xFFFFFFFFu &&
        s_fifo_getoff >= io_begin + GCM_RECYCLE_MARGIN) {
        vm_write32(cur + 4, 0x20000000u | io_begin);   /* JUMP -> begin */
        vm_write32(ctx + 8, begin);
        return 1;
    }
    vm_write32(ctx + 8, cur + 4);
    return 1;
}

/* cellGcmSetFlip(context, buffer_id) — immediate flip request. PSL1GHT's
 * gcmSetFlip import (NID 0xDC09357E) lands here; without it vkcube's flip was
 * a no-op, GetFlipStatus never cleared, and init timed out into exit(-1). */
s32 cellGcmSetFlip(void* context, u32 bufferId)
{
    return gcm_flip_command_ctx(bufferId, (u32)(uintptr_t)context);   /* v62: marker goes into THIS context */
}

static s32 gcm_flip_command_with_wait_label(u32 bufferId, u32 labelIndex,
                                            u32 labelValue, u32 ctx_override)
{
    if (labelIndex >= CELL_GCM_MAX_LABEL_COUNT)
        return CELL_GCM_ERROR_INVALID_VALUE;

    /* Wait until the label reaches the expected value (instant in HLE). Labels
     * live in guest memory (see cellGcmGetLabelAddress) so the game can poll. */
    vm_write32(GCM_LABEL_GUEST_BASE + labelIndex * GCM_LABEL_STRIDE, labelValue);

    return gcm_flip_command_ctx(bufferId, ctx_override);
}

/* NID: 0xD01B570F */
s32 cellGcmSetFlipCommandWithWaitLabel(u32 bufferId, u32 labelIndex, u32 labelValue)
{
    return gcm_flip_command_with_wait_label(bufferId, labelIndex, labelValue, 0u);
}

/* NID: 0xA2478CA3 */
s32 cellGcmSetPrepareFlip(void* ctx, u32 bufferId)
{
    (void)ctx;  /* command buffer context -- not used in HLE */

    if (bufferId >= CELL_GCM_MAX_DISPLAY_BUFFER_NUM)
        return CELL_GCM_ERROR_INVALID_VALUE;

    if (!s_display_buffer_set[bufferId])
        return CELL_GCM_ERROR_INVALID_VALUE;

    printf("[cellGcmSys] SetPrepareFlip(bufferId=%u)\n", bufferId);

    s_current_display_buffer_id = bufferId;
    s_flip_status = CELL_GCM_FLIP_STATUS_DONE;
    s_flip_request_count++;
    s_last_flip_time = get_timestamp_ns();

    /* Invoke the guest flip handler via OPD resolution -- s_flip_handler holds
     * the raw guest OPD (e.g. 0x530D70); calling it as a host function pointer
     * jumps into guest code and crashes. See cellGcmSetFlipCommand for why
     * GCM_FLIPCB_ONTICK exists. */
    if (s_flip_handler_opd && g_ps3_guest_caller && !gcm_flipcb_on_tick_only())
        g_ps3_guest_caller(s_flip_handler_opd, 0, 0, 0, 0, 0, 0, 0, 0);

    return CELL_OK;
}

/* NID: 0x1BFAB6EE */
CellGcmDisplayInfo* cellGcmGetDisplayBufferByFlipIndex(u32 index)
{
    u32 id = index % CELL_GCM_MAX_DISPLAY_BUFFER_NUM;
    return &s_display_buffers[id];
}

/* NID: 0x8BADE8BE */
u32 cellGcmGetCurrentDisplayBufferId(void)
{
    return s_current_display_buffer_id;
}

/* NID: 0xD9B7653E */
void cellGcmSetFlipHandler(CellGcmFlipHandler handler)
{
    /* `handler` is a guest OPD address — store as such and remember
     * the legacy host-typed value too for any callers still using
     * the old API style. Real dispatch goes through
     * cellGcmDispatchVBlank()/DispatchFlip() via g_ps3_guest_caller. */
    printf("[cellGcmSys] SetFlipHandler(opd=0x%08X)\n", (unsigned)(size_t)handler);
    s_flip_handler_opd = (u32)(size_t)handler;
    s_flip_handler = handler;
    { u32 c = s_flip_handler_opd ? vm_read32(s_flip_handler_opd) : 0; if (c) s_flip_handler_code = c; }
    gcm_update_handler_mask();
}

/* NID: 0xA547ADDE */
void cellGcmSetVBlankHandler(CellGcmVBlankHandler handler)
{
    printf("[cellGcmSys] SetVBlankHandler(opd=0x%08X)\n", (unsigned)(size_t)handler);
    s_vblank_handler_opd = (u32)(size_t)handler;
    s_vblank_handler = handler;
    { u32 c = s_vblank_handler_opd ? vm_read32(s_vblank_handler_opd) : 0; if (c) s_vblank_handler_code = c; }
    gcm_update_handler_mask();
}

/* NID: 0xF9BFCDA3 */
void cellGcmSetSecondVHandler(CellGcmSecondVHandler handler)
{
    printf("[cellGcmSys] SetSecondVHandler(opd=0x%08X)\n", (unsigned)(size_t)handler);
    s_second_v_handler_opd = (u32)(size_t)handler;
    s_second_v_handler = handler;
}

/* NID: 0x0B4B62D5 */
void cellGcmSetUserHandler(CellGcmUserHandler handler)
{
    printf("[cellGcmSys] SetUserHandler(opd=0x%08X)\n", (unsigned)(size_t)handler);
    s_user_handler_opd = (u32)(size_t)handler;
    s_user_handler = handler;
    gcm_update_handler_mask();
}

/* NID: 0x21AC3697 */
u64 cellGcmGetLastFlipTime(void)
{
    return s_last_flip_time;
}

/* ---------------------------------------------------------------------------
 * Address translation / IO mapping
 * -----------------------------------------------------------------------*/

/* NID: 0x0E6B0DFF */
/* Mirror the host tables into the guest window the title will index. */
static void gcm_publish_offset_tables(void)
{
    for (u32 i = 0; i < GCM_OFFSET_TABLE_PAGES; i++) {
        vm_write16(GCM_OFFSET_TABLE_IO_ADDR + i * 2, s_io_address_table[i]);
        vm_write16(GCM_OFFSET_TABLE_EA_ADDR + i * 2, s_ea_address_table[i]);
    }
}

s32 cellGcmGetOffsetTable(CellGcmOffsetTable* table)
{
    u32 ea = (u32)(uintptr_t)table;
    if (__builtin_expect(!ea, 0))
        return CELL_GCM_ERROR_INVALID_VALUE;

    if (__builtin_expect(s_offset_table_pub_dirty, 1)) {
        gcm_publish_offset_tables();
        s_offset_table_pub_dirty = 0;
    }

    /* The guest struct is two 4-byte EAs, not two host pointers. */
    vm_write32(ea + 0, GCM_OFFSET_TABLE_IO_ADDR);
    vm_write32(ea + 4, GCM_OFFSET_TABLE_EA_ADDR);
    return CELL_OK;
}

/* NID: 0xDB769B32 */
static u32 gcm_io_alloc(u32 size);   /* defined below */

static GCM_NOINLINE GCM_COLD void gcm_a2o_dbg_dump(u32 address)
{
    /* A2O_DBG=<N>: the EA->offset conversions a title asks for. A texture bound
     * at an offset nothing ever writes usually means the offset came from an EA
     * in a space we classified wrongly, and that is only visible here. */
    static int k = 0;
    if (k < s_a2o_dbg_cap) { k++;
        u32 nz = 0;
        for (u32 i = 0; i < 0x400u; i += 13) if (vm_base && vm_base[address + i]) nz++;
        printf("[A2O] ea=0x%08X  (first 1KB nonzero=%u/79)\n", address, nz); }
}

static GCM_NOINLINE GCM_COLD s32 gcm_a2o_slow(u32 address, u32 off_ea)
{
    /* Legacy fallback for initial IO region */
    if (s_config.ioAddress != 0 && address >= s_config.ioAddress &&
        address < s_config.ioAddress + s_config.ioSize) {
        vm_write32(off_ea, address - s_config.ioAddress);
        return CELL_OK;
    }

    /* Auto-map unmapped main memory. On real hardware PSL1GHT pre-maps its
     * whole RSX heap in gcmInitBody, so its libraries never call MapMainMemory
     * before handing an EA to the RSX (Tiny3D's command ring lives in an
     * sys_mmapper region). Mirror that by mapping the 1MB page on first use.
     *
     * The bound used to be a flat `< 0x40000000`, which is not a description of
     * anything -- RSX local memory is already handled at the top of this
     * function against its real base, and the raw-SPU window at 0x30000000 sits
     * *below* the old bound, so it was not keeping that out either. What it did
     * do was exclude titles whose RSX-visible heap lives high: Virtua Fighter 5
     * maps 0x4A900000..0x4B400000 and then hands us 0x4B400040, which fell past
     * 0x40000000, skipped the auto-map, and failed -- 976 times a boot, leaving
     * the title with no offsets to draw with (20 draws in five minutes).
     *
     * So the test is now what it always meant: anything below RSX local memory
     * is main memory. Local is checked first and returns above, so reaching
     * here with an address under localAddress means an unmapped main-memory
     * page, which is exactly the case this fallback exists for. */
    /* NULL is not a buffer. Auto-mapping it costs an IO page and, worse, hands
     * the title a real-looking offset for guest address 0 -- so an EA the title
     * computed as NULL (a failed allocation, an out-param it never filled)
     * silently becomes a valid RSX offset instead of an error it could notice.
     * The Orange Box's chooser asks for exactly this, and the page it burned was
     * the one the following cellGcmMapMainMemory would otherwise have taken. */
    if (address < 0x100000u) {
        printf("[cellGcmSys] AddressToOffset REFUSED: ea 0x%08X is not a mappable "
               "address (page 0)\n", address);
        vm_write32(off_ea, 0);
        return CELL_GCM_ERROR_INVALID_VALUE;
    }

    u32 auto_map_limit = s_config.localAddress ? s_config.localAddress : 0x40000000u;
    if (address < auto_map_limit) {
        u32 ea_page = address & ~0xFFFFFu;
        u32 io      = gcm_io_alloc(0x100000u);
        populate_offset_table(ea_page, io, 0x100000u);
        /* Record it in the mapping list too, not just the offset table.
         *
         * These are two different structures answering two different questions,
         * and only the offset table was being filled in. The FIFO walker
         * resolves io -> ea through the MAPPING LIST (find_io_mapping_by_io),
         * so an auto-mapped range was invisible to it: a JUMP into one reported
         * "no IO mapping", the walker resynced straight to put, and every fence
         * in the skipped range was lost -- which strands a title spinning on
         * ctrl->ref with no way to see why. Both paths have to agree about what
         * is mapped. */
        IoMapping* m = find_free_mapping();
        if (m) {
            m->ea = ea_page; m->io = io; m->size = 0x100000u; m->active = 1;
            s_io_mapping_count++;
            g_gcm_iomap_gen++;
        } else {
            printf("[cellGcmSys] WARNING: auto-map has no free IO mapping slot; "
                   "the FIFO will not be able to walk io 0x%08X\n", io);
        }
        printf("[cellGcmSys] AddressToOffset: auto-mapped ea 0x%08X -> io 0x%08X\n",
               ea_page, io);
        vm_write32(off_ea, io | (address & 0xFFFFFu));
        return CELL_OK;
    }

    printf("[cellGcmSys] WARNING: AddressToOffset failed for 0x%08X\n", address);
    vm_write32(off_ea, 0);
    if (__builtin_expect((gcm_diag_mask() & GCM_DIAG_A2O_FAILDBG) != 0, 0)) {
        static int _n = 0;
        if (_n < 12 && _n++ < 12)
            fprintf(stderr, "[A2O] FAILED ea=0x%08X (not in local or IO space)%c",
                    address, 10);
    }
    return CELL_GCM_ERROR_FAILURE;
}

/* Tail-callable slow store for the two fast translation paths below: the
 * usual vm_write32 slow branch needs no live values afterward, so keeping it
 * out of the public entry avoids a prologue/stack frame on every call. */
static GCM_NOINLINE GCM_COLD s32 gcm_a2o_write_slow(u32 off_ea, u32 val)
{
    /* Volatile keeps the constant return opaque to IPA so callers tail-call
     * this cold path instead of growing a prologue for the hot path. */
    static const volatile s32 ok = CELL_OK;
    vm_write32_slow_(off_ea, val);
    return ok;
}

static GCM_FORCEINLINE s32 gcm_a2o_write(u32 off_ea, u32 val)
{
    if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u ||
                         ppu_mem_coh_maybe_(off_ea))) {
        return gcm_a2o_write_slow(off_ea, val);
    }
    const uint32_t raw = ps3_bswap32(val);
    memcpy(vm_ptr8(off_ea), &raw, sizeof(raw));
    return CELL_OK;
}

/* Fast body of cellGcmAddressToOffset, shared with the cold A2O_DBG path.
 * Kept inline so the public entry is all tail calls/rets: no prologue or
 * callee-saved spills on the hot local/IO translation path. */
static GCM_FORCEINLINE s32 gcm_a2o_core(u32 address, u32 off_ea)
{
    u32 out;
    /* Local memory: offset = address - localBase. Record the offset page as
     * LOCAL-derived so cellGcmResolveOffset can disambiguate it from an IO
     * (main-memory) offset with the same page number -- the two offset spaces
     * overlap, and a title with a large IO region (gcm/cube: 16MB) otherwise
     * gets its VRAM vertex/texture/FP reads resolved into the empty command
     * buffer. */
    const u32 loff = address - s_config.localAddress;
    if (__builtin_expect(loff < s_config.localSize, 1)) {
        const u32 lpage = loff >> 20;
        if (__builtin_expect(!s_local_offset_page[lpage], 0)) {
            s_local_offset_page[lpage] = 1;
            g_gcm_iomap_gen++;
        }
        out = loff;
    } else {
        /* IO-mapped main memory: consult offset table */
        const u32 page = address >> 20;
        const u16 io_page = s_io_address_table[page];
        if (__builtin_expect(io_page == 0xFFFFu, 0))
            return gcm_a2o_slow(address, off_ea);
        out = ((u32)io_page << 20) | (address & 0xFFFFF);
    }
    /* Single shared write path: both translations above used to inline their
     * own coherence check and big-endian store, doubling the hot body. */
    return gcm_a2o_write(off_ea, out);
}

static GCM_NOINLINE GCM_COLD s32 gcm_a2o_dbg_cold(u32 address, u32 off_ea)
{
    if (gcm_diag_mask() & GCM_DIAG_A2O_DBG)
        gcm_a2o_dbg_dump(address);
    return gcm_a2o_core(address, off_ea);
}

s32 cellGcmAddressToOffset(u32 address, u32* offset)
{
    /* `offset` is a GUEST address; write big-endian via vm_write32. */
    const u32 off_ea = (u32)(uintptr_t)offset;
    if (__builtin_expect(!off_ea, 0))
        return CELL_GCM_ERROR_INVALID_VALUE;
    if (__builtin_expect(s_a2o_dbg_cap != 0, 0))
        return gcm_a2o_dbg_cold(address, off_ea);
    return gcm_a2o_core(address, off_ea);
}

/* IO-offset space bump allocator for main-memory mappings. Starts PAST the
 * Init command-buffer region: handing out io 0 (the old s_local_mem_allocated
 * bump, which begins at 0) remapped the FIFO's own io page -- demosaic's
 * cellGcmMapMainMemory(sys heap) got offset 0, io2ea(0) then resolved into its
 * heap (all zeros) and the RSX walker consumed every frame's commands as
 * no-ops (no draws, label fence never written, guest waited forever). */
static u32 s_io_alloc_next = 0;
static u32 gcm_io_alloc(u32 size)
{
    if (s_io_alloc_next == 0)
        s_io_alloc_next = (s_config.ioSize + 0xFFFFFu) & ~0xFFFFFu;
    if (s_io_alloc_next < 0x100000u) s_io_alloc_next = 0x100000u;
    u32 io = s_io_alloc_next;
    s_io_alloc_next += (size + 0xFFFFFu) & ~0xFFFFFu;
    return io;
}

/* NID: 0x2A6FBA9C */
s32 cellGcmMapMainMemory(u32 ea, u32 size, u32* offset)
{
    /* Log the REQUEST before validating it. Every rejection below used to
     * happen before the only printf in this function, so a title whose
     * mapping we refused looked -- in the log -- like a title that never asked.
     * Virtua Fighter 5 then fails cellGcmAddressToOffset ~976 times a boot for
     * addresses immediately past the region it did get, draws 20 times instead
     * of thousands, and never flips; the refusal that would explain it was
     * invisible. Same lesson as the savedata early returns. */
    printf("[cellGcmSys] MapMainMemory(ea=0x%08X, size=0x%X)\n", ea, size);

    if (!offset) {
        printf("[cellGcmSys] MapMainMemory REFUSED: offset out-param is NULL\n");
        return CELL_GCM_ERROR_INVALID_VALUE;
    }
    /* Size and EA must both be 1MB aligned. */
    if (size == 0 || (size & 0xFFFFF) != 0) {
        printf("[cellGcmSys] MapMainMemory REFUSED: size 0x%X is not a non-zero multiple of 1MB\n", size);
        return CELL_GCM_ERROR_INVALID_ALIGNMENT;
    }
    if ((ea & 0xFFFFF) != 0) {
        printf("[cellGcmSys] MapMainMemory REFUSED: ea 0x%08X is not 1MB aligned\n", ea);
        return CELL_GCM_ERROR_INVALID_ALIGNMENT;
    }

    /* Allocate a fresh IO region past the Init command-buffer window. */
    u32 io_offset = gcm_io_alloc(size);

    IoMapping* mapping = find_free_mapping();
    if (!mapping) {
        printf("[cellGcmSys] WARNING: no free IO mapping slots\n");
        return CELL_GCM_ERROR_FAILURE;
    }

    mapping->ea     = ea;
    mapping->io     = io_offset;
    mapping->size   = size;
    mapping->active = 1;
    s_io_mapping_count++;
    g_gcm_iomap_gen++;

    populate_offset_table(ea, io_offset, size);

    vm_write32((uint32_t)(uintptr_t)offset, io_offset);   /* guest out-param */
    return CELL_OK;
}

/* NID: 0x5A41C10F */
s32 cellGcmMapEaIoAddress(u32 ea, u32 io, u32 size)
{
    /* Logged before validation, and every failure path named -- same reason as
     * cellGcmMapMainMemory above. Two of these returned silently AFTER the log
     * line as well, so even a call that got that far could vanish. */
    printf("[cellGcmSys] MapEaIoAddress(ea=0x%08X, io=0x%08X, size=0x%X)\n", ea, io, size);

    if ((ea & 0xFFFFF) != 0 || (io & 0xFFFFF) != 0) {
        printf("[cellGcmSys] MapEaIoAddress REFUSED: ea 0x%08X / io 0x%08X not 1MB aligned\n", ea, io);
        return CELL_GCM_ERROR_INVALID_ALIGNMENT;
    }
    if (size == 0 || (size & 0xFFFFF) != 0) {
        printf("[cellGcmSys] MapEaIoAddress REFUSED: size 0x%X is not a non-zero multiple of 1MB\n", size);
        return CELL_GCM_ERROR_INVALID_ALIGNMENT;
    }
    if (find_mapping_by_ea(ea) != NULL) {
        printf("[cellGcmSys] MapEaIoAddress REFUSED: ea 0x%08X is already mapped\n", ea);
        return CELL_GCM_ERROR_ADDRESS_OVERWRAP;
    }

    IoMapping* mapping = find_free_mapping();
    if (!mapping) {
        printf("[cellGcmSys] MapEaIoAddress REFUSED: no free IO mapping slots\n");
        return CELL_GCM_ERROR_FAILURE;
    }

    mapping->ea     = ea;
    mapping->io     = io;
    mapping->size   = size;
    mapping->active = 1;
    s_io_mapping_count++;
    g_gcm_iomap_gen++;

    populate_offset_table(ea, io, size);

    return CELL_OK;
}

/* NID: 0xDB23E867 (disambiguation by context) */
s32 cellGcmUnmapEaIoAddress(u32 ea)
{
    IoMapping* mapping = find_mapping_by_ea(ea);
    if (!mapping)
        return CELL_GCM_ERROR_FAILURE;

    printf("[cellGcmSys] UnmapEaIoAddress(ea=0x%08X)\n", ea);

    clear_offset_table(mapping->ea, mapping->io, mapping->size);
    mapping->active = 0;
    s_io_mapping_count--;
    g_gcm_iomap_gen++;

    return CELL_OK;
}

/* NID: 0x3B9BD5BD */
s32 cellGcmUnmapIoAddress(u32 io)
{
    IoMapping* mapping = find_mapping_by_io(io);
    if (!mapping)
        return CELL_GCM_ERROR_FAILURE;

    printf("[cellGcmSys] UnmapIoAddress(io=0x%08X)\n", io);

    clear_offset_table(mapping->ea, mapping->io, mapping->size);
    mapping->active = 0;
    s_io_mapping_count--;
    g_gcm_iomap_gen++;

    return CELL_OK;
}

static GCM_NOINLINE GCM_COLD s32 gcm_io_offset_to_address_fail(u32 ea_ea, u32 ioOffset)
{
    printf("[cellGcmSys] WARNING: IoOffsetToAddress failed for 0x%08X\n", ioOffset);
    vm_write32(ea_ea, 0);
    return CELL_GCM_ERROR_FAILURE;
}

/* NID: 0xC47D0812 */
s32 cellGcmIoOffsetToAddress(u32 ioOffset, u32* ea)
{
    uint32_t ea_ea = (uint32_t)(uintptr_t)ea;   /* guest out-param */
    if (__builtin_expect(!ea_ea, 0))
        return CELL_GCM_ERROR_INVALID_VALUE;

    const u32 page = ioOffset >> 20;
    const u16 ea_page = s_ea_address_table[page];
    if (__builtin_expect(ea_page != 0xFFFFu, 1))
        return gcm_a2o_write(ea_ea, ((u32)ea_page << 20) | (ioOffset & 0xFFFFF));

    return gcm_io_offset_to_address_fail(ea_ea, ioOffset);
}

/* Resolve an RSX FIFO offset (from a vertex-array / texture / surface method)
 * to a guest effective address the backend can read via vm_base + addr.
 *
 * An RSX offset refers to either IO-mapped *main* memory or *local* video
 * memory, distinguished on hardware by a per-object location bit that the
 * command stream no longer carries by the time the backend sees it. Resolve by
 * table: if the offset's 1MB page is IO-mapped, it's main memory; otherwise it
 * is local video memory (localAddress + offset). IO mappings are sparse (the
 * command/IO window is a few MB) while local objects sit high in the local
 * heap, so this disambiguates every real case — only offsets inside the small
 * IO window are treated as main. */
u32 cellGcmResolveOffset(u32 offset)
{
    const u32 page = offset >> 20;   /* max 4095: always in the offset tables */
    /* A page the guest derived from a LOCAL EA resolves to VRAM even when the
     * IO table also covers that page number (overlapping offset spaces). */
    if (s_local_offset_page[page])
        return s_config.localAddress + offset;
    const u16 ea_page = s_ea_address_table[page];
    if (ea_page != 0 && ea_page != 0xFFFFu)
        return ((u32)ea_page << 20) | (offset & 0xFFFFF);
    return s_config.localAddress + offset;
}

/* IO-table-first resolve: skip the local-page shortcut and ask the IO offset
 * table, falling back to VRAM only if the page is unmapped. cellGcmResolveOffset
 * prefers local for any page the guest ever derived from a local EA, which is
 * right for a title that really does keep the data in VRAM but wrong for one
 * that builds its textures in main memory on pages whose numbers happen to
 * collide. Returns 0 when the IO table has no mapping, so a caller can tell
 * "not IO-mapped" from "IO-mapped at 0". */
u32 cellGcmResolveIO(u32 offset)
{
    const u32 page = offset >> 20;   /* max 4095: always in the offset table */
    const u16 ea_page = s_ea_address_table[page];
    if (ea_page != 0 && ea_page != 0xFFFFu)
        return ((u32)ea_page << 20) | (offset & 0xFFFFF);
    return 0;
}

/* Location-aware resolve. RSX offsets are TWO overlapping number spaces --
 * LOCAL (VRAM, ea = localAddress + offset) and MAIN (IO-mapped, via the
 * offset table). cellGcmResolveOffset guesses table-first, which breaks when
 * a title's IO region is large enough to cover the same page numbers as its
 * local allocations (gcm/cube: ioSize 16MB, FP ucode at local 0xB90000 --
 * table hit returned the empty command-buffer EA instead of VRAM). Callers
 * that KNOW the location (texture format bits, SET_SHADER_PROGRAM bits) must
 * use this. `local` != 0 -> local memory. */
u32 cellGcmResolveLocated(int local, u32 offset)
{
    if (local)
        return s_config.localAddress + offset;
    return cellGcmResolveOffset(offset);
}

/* ---------------------------------------------------------------------------
 * Label / report / timestamp
 * -----------------------------------------------------------------------*/

/* NID: 0xF80196C1 */
u32* cellGcmGetLabelAddress(u8 index)
{
    /* The u8 parameter spans 0..255, exactly CELL_GCM_MAX_LABEL_COUNT (256)
     * entries, so every index is in range -- no branch in the polling path. */
    _Static_assert(CELL_GCM_MAX_LABEL_COUNT == 256, "label index must cover u8 range");
    return (u32*)(uintptr_t)(GCM_LABEL_GUEST_BASE + ((u32)index * GCM_LABEL_STRIDE));
}

static GCM_NOINLINE GCM_COLD CellGcmReportData* gcm_report_data_range_warn(u32 index)
{
    printf("[cellGcmSys] WARNING: GetReportDataAddress index %u out of range\n", index);
    return NULL;
}

/* NID: 0x8572ADE4 */
CellGcmReportData* cellGcmGetReportDataAddress(u32 index)
{
    if (__builtin_expect(index >= CELL_GCM_MAX_REPORT_COUNT, 0))
        return gcm_report_data_range_warn(index);
    return &s_report_data[index];
}

static int s_gcm_report_log_n = 0;
static GCM_NOINLINE GCM_COLD u32 gcm_get_report_cold(u32 type, u32 index)
{
    s_gcm_report_log_n++;
    printf("[cellGcmSys] GetReport(type=%u, index=%u) -> %u%c", type, index,
           index < CELL_GCM_MAX_REPORT_COUNT ? s_report_data[index].value : 0u, 10);
    if (index >= CELL_GCM_MAX_REPORT_COUNT) return 0;
    return s_report_data[index].value;
}

/* NID: 0x97FC4B73 */
/* NID: 0x99D397AC. The value NV4097_GET_REPORT stored at this index (the
 * walker fills it). Unregistered, every call returned a faked 0. */
u32 cellGcmGetReport(u32 type, u32 index)
{
    if (__builtin_expect(s_gcm_report_log_n < 8, 0))
        return gcm_get_report_cold(type, index);
    if (__builtin_expect(index >= CELL_GCM_MAX_REPORT_COUNT, 0)) return 0;
    return s_report_data[index].value;
}

u64 cellGcmGetTimeStamp(u32 index)
{
    if (__builtin_expect(index >= CELL_GCM_MAX_REPORT_COUNT, 0))
        return 0;

    /*
     * On real hardware this reads the RSX timestamp for a given report index.
     * We return the host timestamp in nanoseconds as a reasonable approximation.
     */
    const u64 ts = get_timestamp_ns();
    s_report_data[index].timestamp = ts;
    return ts;
}

/* ---------------------------------------------------------------------------
 * Tile / Zcull configuration
 * -----------------------------------------------------------------------*/

/* NID: 0x0B4B62D5 */
s32 cellGcmSetTile(u8 index, u8 location, u32 offset, u32 size,
                   u32 pitch, u8 comp, u16 base, u8 bank)
{
    if (index >= CELL_GCM_MAX_TILE_COUNT)
        return CELL_GCM_ERROR_INVALID_VALUE;

    printf("[cellGcmSys] SetTile(index=%u, loc=%u, offset=0x%X, size=0x%X, pitch=%u)\n",
           index, location, offset, size, pitch);

    s_tiles[index].offset = offset;
    s_tiles[index].size   = size;
    s_tiles[index].pitch  = pitch;
    s_tiles[index].format = comp;
    s_tiles[index].base   = base;
    s_tiles[index].bank   = bank;
    s_tiles[index].bound  = 0;

    /* Build tile register value (simplified) */
    s_tiles[index].tile  = (location << 0) | (pitch << 8);
    s_tiles[index].limit = offset + size - 1;

    return CELL_OK;
}

/* NID: 0x06EDEA25 */
s32 cellGcmSetZcull(u8 index, u32 offset, u32 width, u32 height,
                    u32 cullStart, u32 zFormat, u32 aaFormat,
                    u32 zcullDir, u32 zcullFormat,
                    u32 sFunc, u32 sRef, u32 sMask)
{
    if (index >= CELL_GCM_MAX_ZCULL_COUNT)
        return CELL_GCM_ERROR_INVALID_VALUE;

    printf("[cellGcmSys] SetZcull(index=%u, offset=0x%X, %ux%u)\n",
           index, offset, width, height);

    s_zcull[index].offset      = offset;
    s_zcull[index].width       = width;
    s_zcull[index].height      = height;
    s_zcull[index].cullStart   = cullStart;
    s_zcull[index].zFormat     = zFormat;
    s_zcull[index].aaFormat    = aaFormat;
    s_zcull[index].zcullDir    = zcullDir;
    s_zcull[index].zcullFormat = zcullFormat;
    s_zcull[index].sFunc       = sFunc;
    s_zcull[index].sRef        = sRef;
    s_zcull[index].sMask       = sMask;
    s_zcull[index].bound       = 0;

    return CELL_OK;
}

/* NID: 0x2BB1F1E5 */
s32 cellGcmBindTile(u8 index)
{
    if (index >= CELL_GCM_MAX_TILE_COUNT)
        return CELL_GCM_ERROR_INVALID_VALUE;

    printf("[cellGcmSys] BindTile(index=%u)\n", index);
    s_tiles[index].bound = 1;
    return CELL_OK;
}

/* NID: 0x1F61F9D3 */
s32 cellGcmBindZcull(u8 index)
{
    if (index >= CELL_GCM_MAX_ZCULL_COUNT)
        return CELL_GCM_ERROR_INVALID_VALUE;

    printf("[cellGcmSys] BindZcull(index=%u)\n", index);
    s_zcull[index].bound = 1;
    return CELL_OK;
}

/* NID: 0x75843042 */
s32 cellGcmUnbindTile(u8 index)
{
    if (index >= CELL_GCM_MAX_TILE_COUNT)
        return CELL_GCM_ERROR_INVALID_VALUE;

    printf("[cellGcmSys] UnbindTile(index=%u)\n", index);
    s_tiles[index].bound = 0;
    return CELL_OK;
}

/* NID: 0xA093BE1C */
s32 cellGcmUnbindZcull(u8 index)
{
    if (index >= CELL_GCM_MAX_ZCULL_COUNT)
        return CELL_GCM_ERROR_INVALID_VALUE;

    printf("[cellGcmSys] UnbindZcull(index=%u)\n", index);
    s_zcull[index].bound = 0;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Misc
 * -----------------------------------------------------------------------*/

/* NID: 0x107BF789
 * SDK prototype (cell/gcm.h): uint32_t cellGcmGetTiledPitchSize(const uint32_t size)
 * -- returns the pitch BY VALUE in r3 (no out-pointer!). The old signature here
 * took (size, u32* pitch-out) and returned a status code, so every caller got 0
 * / an error code as its "pitch" -- gcm/cube's `bne` on the result then skipped
 * its entire config+framebuffer-alloc block (GetConfiguration never ran, local
 * memory base stayed 0, AddressToOffset(0) auto-mapped a bogus IO alias, and the
 * FIFO teleported into it). Returns 0 only for size > max, like hardware. */
u32 cellGcmGetTiledPitchSize(u32 size)
{
    u32 r = 0;
    if (!blood_hybrid_rsx_get_tiled_pitch_size(size, &r)) {
        /* Smallest valid tiled pitch >= size (RSX supports only specific pitches). */
        if (size) {
            for (int i = 0; i < s_valid_pitch_count; i++) {
                if (s_valid_pitches[i] >= size) { r = s_valid_pitches[i]; break; }
            }
        }
    }
    { static int _n=0; if ((_n < 4 && _n++ < 4)) fprintf(stderr, "[cellGcmSys] GetTiledPitchSize(0x%X) -> 0x%X\n", size, r); }
    return r;
}

/* NID: 0xBC982946 */
void cellGcmSetDebugOutputLevel(u32 level)
{
    printf("[cellGcmSys] SetDebugOutputLevel(level=%u)\n", level);
    s_debug_level = level;
}

/* ---------------------------------------------------------------------------
 * Additional functions needed by Tokyo Jungle
 * -----------------------------------------------------------------------*/

/* Notify data area — similar to report data, 16 bytes per slot */
static u8 s_notify_data[256 * 16];

void* cellGcmGetNotifyDataAddress(u32 index)
{
    if (index >= 256) return NULL;
    return &s_notify_data[index * 16];
}

/* Timestamp location — returns CELL_GCM_LOCATION_LOCAL or MAIN */
/* The Location suffix names an ARGUMENT, not an out-parameter: it is the
 * caller saying which memory the report lives in, CELL_GCM_LOCATION_LOCAL or
 * _MAIN, exactly as cellGcmGetReportDataLocation and
 * cellGcmGetReportDataAddressLocation take it three hundred lines below. This
 * one alone was declared u32* and treated the value as a guest address to
 * write the location INTO, which inverts the parameter and loses the return.
 *
 * A title passing CELL_GCM_LOCATION_MAIN therefore had a 1 taken for an
 * effective address, and vm_write32 stored four bytes at guest address 1.
 * Yakuza: Dead Souls does that during display setup and dies there.
 *
 * It returns the timestamp, like cellGcmGetTimeStamp, whose body this is with
 * a location the report table does not distinguish. */
u64 cellGcmGetTimeStampLocation(u32 index, u32 location)
{
    (void)location;

    if (__builtin_expect(index >= CELL_GCM_MAX_REPORT_COUNT, 0))
        return 0;

    const u64 ts = get_timestamp_ns();
    s_report_data[index].timestamp = ts;
    return ts;
}

/* SetTileInfo — alternative to SetTile with same parameters */
s32 cellGcmSetTileInfo(u8 index, u8 location, u32 offset, u32 size,
                       u32 pitch, u8 comp, u16 base, u8 bank)
{
    /* Delegates to existing SetTile */
    return cellGcmSetTile(index, location, offset, size, pitch, comp, base, bank);
}

/* Default FIFO size — configures command buffer size before init */
static u32 s_default_fifo_size = 0x40000; /* 256KB default */

s32 cellGcmSetDefaultFifoSize(u32 size)
{
    printf("[cellGcmSys] SetDefaultFifoSize(0x%X)\n", size);
    s_default_fifo_size = size;
    return CELL_OK;
}

/* Internal flip commands — called directly by some games */
/* libgcm's internal exports pass the command context FIRST -- taking
 * bufferId as arg1 made the range check eat the context pointer, so the
 * flip counter never advanced (wave: presents free-ran 4x per frame,
 * layout flashing/zooming). */
/* NID 0x21397818 is gcmSetFlipCommand (PSL1GHT libgcm_sys exports.h) -- it
 * was misassigned to cellGcmGetLabelAddress (real NID 0xF80196C1), so every
 * import-based flip (LBP: cellGcmSetFlip -> stub 0x7482FC(ctx, id)) landed
 * in the label getter and no flip was EVER issued: the intro-movie pump ran,
 * drew, "flipped" into the wrong function, and the screen stayed black. */
/* NID: 0x21397818 */
s32 _cellGcmSetFlipCommand(void* ctx, u32 bufferId)
{
    const u32 ctx_ea = (u32)(uintptr_t)ctx;
    if (gcm_flip_into_fifo(ctx_ea, bufferId))
        return gcm_flip_request(bufferId, 1);
    return gcm_flip_command_ctx(bufferId, ctx_ea);   /* v62 */
}

/* NID: 0xD8F88E1A */
s32 _cellGcmSetFlipCommandWithWaitLabel(void* ctx, u32 bufferId,
                                        u32 labelIndex, u32 labelValue)
{
    return gcm_flip_command_with_wait_label(bufferId, labelIndex, labelValue,
                                            (u32)(uintptr_t)ctx);   /* v62 */
}

/* ---------------------------------------------------------------------------
 * Additional functions (RPCS3 parity)
 * -----------------------------------------------------------------------*/

/* FIFO command buffer callback — called when put pointer wraps.
 * In recomp we don't have a real GPU consuming FIFO, so this is a no-op. */
s32 cellGcmCallback(void* context, u32 count)
{
    (void)context;
    (void)count;
    return CELL_OK;
}

/* Map RSX local memory — returns the base address and size of local VRAM */
s32 cellGcmMapLocalMemory(u32* address, u32* size)
{
    if (!address || !size)
        return CELL_GCM_ERROR_INVALID_VALUE;

    /* Guest out-params, like every other pointer parameter in this file. */
    vm_write32((uint32_t)(uintptr_t)address, s_config.localAddress);
    vm_write32((uint32_t)(uintptr_t)size,    s_config.localSize);

    printf("[cellGcmSys] MapLocalMemory(address=0x%08X, size=0x%X)\n",
           s_config.localAddress, s_config.localSize);
    return CELL_OK;
}

/* Shutdown RSX — clear all state */
void cellGcmTerminate(void)
{
    printf("[cellGcmSys] Terminate\n");

    s_gcm_initialized = 0;
    s_flip_mode   = CELL_GCM_DISPLAY_VSYNC;
    s_flip_status = CELL_GCM_FLIP_STATUS_DONE;
    s_debug_level = CELL_GCM_DEBUG_LEVEL0;
    s_vblank_count = 0;
    s_io_map_reserved = 0;
    s_default_fifo_mode = 0;
    GCM_USER_STORE(0);
    GCM_USER_PENDING_STORE(0);
    GCM_PENDING_CLR(0x4);

    memset(s_display_buffers, 0, sizeof(s_display_buffers));
    memset(s_display_buffer_set, 0, sizeof(s_display_buffer_set));
    s_display_buffer_mask = 0;
    memset(&s_config, 0, sizeof(s_config));
    memset(&s_control, 0, sizeof(s_control));
    memset(s_io_mappings, 0, sizeof(s_io_mappings));
    memset(s_tiles, 0, sizeof(s_tiles));
    memset(s_zcull, 0, sizeof(s_zcull));
    memset(s_report_data, 0, sizeof(s_report_data));
    memset(s_labels, 0, sizeof(s_labels));
    memset(s_io_address_table, 0xFF, sizeof(s_io_address_table));
    memset(s_ea_address_table, 0xFF, sizeof(s_ea_address_table));
    s_offset_table_pub_dirty = 1;

    s_flip_handler     = NULL;
    s_vblank_handler   = NULL;
    s_user_handler     = NULL;
    s_second_v_handler = NULL;
    s_graphics_handler = NULL;
    s_queue_handler    = NULL;
    s_local_mem_allocated = 0;
    s_io_mapping_count = 0;
    /* Unmapped = 0xFFFF. The tables are static (zero-initialized), so without
     * this every unmapped EA page silently aliased io page 0 (and vice versa),
     * producing plausible-but-wrong offsets instead of a translation failure. */
    memset(s_io_address_table, 0xFF, sizeof(s_io_address_table));
    memset(s_ea_address_table, 0xFF, sizeof(s_ea_address_table));
    s_offset_table_pub_dirty = 1;
    /* Also reset published/drained trackers when shutting down. */
    s_last_pub_get = 0xFFFFFFFFu;
    s_last_drained_off = 0xFFFFFFFFu;
    s_last_tex_iogen = 0;
    s_fifo_burned = 0;
    s_fifo_stuck = 0;
    s_fifo_stuck_last = 0xFFFFFFFFu;
    s_title_overran = 0;
    s_current_display_buffer_id = 0;
    s_last_flip_time = 0;
}

/* Return remaining IO map space (256MB total IO space minus already mapped) */
u32 cellGcmGetMaxIoMapSize(void)
{
    /* RSX has a 256MB IO address window */
    u32 total_io = 256 * 1024 * 1024;
    u32 used = 0;

    for (int i = 0; i < CELL_GCM_MAX_IO_MAPPINGS; i++) {
        if (s_io_mappings[i].active)
            used += s_io_mappings[i].size;
    }

    return (used < total_io) ? (total_io - used) : 0;
}

/* Reserve IO map space (pre-allocation for future mappings) */
s32 cellGcmReserveIoMapSize(u32 size)
{
    u32 max_size = cellGcmGetMaxIoMapSize();
    if (size > max_size - s_io_map_reserved)
        return CELL_GCM_ERROR_FAILURE;

    s_io_map_reserved += size;
    return CELL_OK;
}

/* Unreserve IO map space */
s32 cellGcmUnreserveIoMapSize(u32 size)
{
    if (size > s_io_map_reserved)
        return CELL_GCM_ERROR_FAILURE;

    s_io_map_reserved -= size;
    return CELL_OK;
}

/* Return incrementing VBlank counter */
u32 cellGcmGetVBlankCount(void)
{
    /* Approximate: increment each time queried (games use this for timing) */
    return s_vblank_count++;
}

static GCM_NOINLINE GCM_COLD CellGcmTileInfo* gcm_tile_get_range_warn(u8 index)
{
    printf("[cellGcmSys] WARNING: GetTileInfo index %u out of range\n", index);
    return NULL;
}

static GCM_NOINLINE GCM_COLD CellGcmZcullInfo* gcm_zcull_get_range_warn(u8 index)
{
    printf("[cellGcmSys] WARNING: GetZcullInfo index %u out of range\n", index);
    return NULL;
}

static GCM_NOINLINE GCM_COLD CellGcmDisplayInfo* gcm_display_get_range_warn(u32 index)
{
    printf("[cellGcmSys] WARNING: GetDisplayInfo index %u out of range\n", index);
    return NULL;
}

/* Return tile info for a given index */
CellGcmTileInfo* cellGcmGetTileInfo(u8 index)
{
    if (__builtin_expect(index >= CELL_GCM_MAX_TILE_COUNT, 0))
        return gcm_tile_get_range_warn(index);
    return &s_tiles[index];
}

/* Return zcull info for a given index */
CellGcmZcullInfo* cellGcmGetZcullInfo(u8 index)
{
    if (__builtin_expect(index >= CELL_GCM_MAX_ZCULL_COUNT, 0))
        return gcm_zcull_get_range_warn(index);
    return &s_zcull[index];
}

/* Return display buffer info by index */
CellGcmDisplayInfo* cellGcmGetDisplayInfo(u32 index)
{
    if (__builtin_expect(index >= CELL_GCM_MAX_DISPLAY_BUFFER_NUM, 0))
        return gcm_display_get_range_warn(index);
    return &s_display_buffers[index];
}

/* Set default FIFO mode (before init) */
void cellGcmInitDefaultFifoMode(s32 mode)
{
    printf("[cellGcmSys] InitDefaultFifoMode(mode=%d)\n", mode);
    s_default_fifo_mode = mode;
}

/* Set command buffer to defaults (reset put/get pointers) */
void cellGcmSetDefaultCommandBuffer(void)
{
    printf("[cellGcmSys] SetDefaultCommandBuffer\n");
    s_control.put = 0;
    s_control.get = 0;
    s_control.ref = 0;

    /* On hardware this re-points gCellGcmCurrentContext at the default context
     * cellGcmInit built. Zeroing a host-side struct is not that: a title that
     * calls it to go back to the big default buffer stays on whatever smaller
     * segment it had switched to.
     *
     * GCM_DEFAULT_CTX_REPOINT=1 does the real thing -- write our context's EA
     * into the guest variable cellGcmInit's ctx_out pointed at, and rewind that
     * context. Off by default because a title managing its own segment chain
     * may hold pointers into the old one; this exists to be measured, not
     * assumed.
     *
     * Measured once now, on Virtua Fighter 5, which is the case this was
     * written for. VF5's AMGL keeps its own command buffers (it repoints
     * gCellGcmCurrentContext at a 512 KB segment of its own inside the 4 MB it
     * maps) and calls this entry to recover when one fills. Getting a host-side
     * struct zeroed instead leaves it on the exhausted segment, so it allocates
     * another, fills that, and asks again:
     *
     *     [AMGL]:[ERROR] Command Buffer Overflow!   x91, 636 calls to here
     *
     * With the repoint: **0 overflows**, and the command packets reaching the
     * draw engine go from 12,756 to 15,097 over the same five minutes. Still
     * one title's evidence, so still opt-in -- but it is no longer unmeasured,
     * and a port whose title manages its own segments should try it. */
    if (getenv("GCM_DEFAULT_CTX_REPOINT") && s_gcm_ctx_out_ea && s_gcm_context_ea) {
        vm_write32(s_gcm_context_ea + 0x8, vm_read32(s_gcm_context_ea + 0x0));
        vm_write32(s_gcm_ctx_out_ea, s_gcm_context_ea);
        printf("[cellGcmSys] SetDefaultCommandBuffer: repointed "
               "gCellGcmCurrentContext@0x%08X -> 0x%08X\n",
               s_gcm_ctx_out_ea, s_gcm_context_ea);
    }
}

/* Debug dump — no-op in recomp */
void cellGcmDumpGraphicsError(void)
{
    printf("[cellGcmSys] DumpGraphicsError (no-op)\n");
}

/* Default command word size: 0x400 (1024) words */
u32 cellGcmGetDefaultCommandWordSize(void)
{
    return 0x400;
}

/* Default segment word size: 0x100 (256) words */
u32 cellGcmGetDefaultSegmentWordSize(void)
{
    return 0x100;
}

/* Immediate flip — perform flip right now */
s32 cellGcmSetFlipImmediate(u32 bufferId)
{
    printf("[cellGcmSys] SetFlipImmediate(bufferId=%u)\n", bufferId);
    return cellGcmSetFlipCommand(bufferId);
}

/* Set flip status directly */
void cellGcmSetFlipStatus(u32 status)
{
    s_flip_status = status;
}

/* Store graphics handler callback */
void cellGcmSetGraphicsHandler(CellGcmGraphicsHandler handler)
{
    printf("[cellGcmSys] SetGraphicsHandler(%p)\n", (void*)(size_t)handler);
    s_graphics_handler = handler;
}

/* Store queue handler callback */
void cellGcmSetQueueHandler(CellGcmQueueHandler handler)
{
    printf("[cellGcmSys] SetQueueHandler(%p)\n", (void*)(size_t)handler);
    s_queue_handler = handler;
}

/* Set second V frequency */
void cellGcmSetSecondVFrequency(u32 freq)
{
    printf("[cellGcmSys] SetSecondVFrequency(%u)\n", freq);
    s_second_v_frequency = freq;
}

/* Set VBlank frequency */
void cellGcmSetVBlankFrequency(u32 freq)
{
    printf("[cellGcmSys] SetVBlankFrequency(%u)\n", freq);
    s_vblank_frequency = freq;
}

/* Store user command value */
void cellGcmSetUserCommand(u32 cmd)
{
    GCM_USER_STORE(cmd);
}

/* Called when a FIFO consumer retires a user-interrupt method. Publishing
 * the cause and pending marker is atomic; guest code runs later in the pump.
 * Like the driver cause register, multiple pending commands coalesce. */
void cellGcmQueueUserCommand(u32 cmd)
{
    GCM_USER_STORE(cmd);
    GCM_USER_PENDING_STORE((1ULL << 32) | cmd);
    GCM_PENDING_SET(0x4);
}

/* Invalidate a tile region (unbind + clear) */
s32 cellGcmSetInvalidateTile(u8 index)
{
    if (index >= CELL_GCM_MAX_TILE_COUNT)
        return CELL_GCM_ERROR_INVALID_VALUE;

    printf("[cellGcmSys] SetInvalidateTile(index=%u)\n", index);

    s_tiles[index].bound = 0;
    memset(&s_tiles[index], 0, sizeof(CellGcmTileInfo));
    return CELL_OK;
}

/* EA IO address remap — stub, sorting not needed in recomp */
void cellGcmSortRemapEaIoAddress(void)
{
    /* No-op: IO address remapping not required for recomp */
}

static GCM_NOINLINE GCM_COLD CellGcmReportData* gcm_report_data_loc_range_warn(u32 index)
{
    printf("[cellGcmSys] WARNING: GetReportDataAddressLocation index %u out of range\n", index);
    return NULL;
}

/* Report data with location parameter */
CellGcmReportData* cellGcmGetReportDataAddressLocation(u32 index, u32 location)
{
    (void)location;  /* We only have one report area */

    if (__builtin_expect(index >= CELL_GCM_MAX_REPORT_COUNT, 0))
        return gcm_report_data_loc_range_warn(index);
    return &s_report_data[index];
}

/* Get report value at index with location */
u32 cellGcmGetReportDataLocation(u32 index, u32 location)
{
    (void)location;

    if (__builtin_expect(index >= CELL_GCM_MAX_REPORT_COUNT, 0))
        return 0;

    return s_report_data[index].value;
}

/* ---------------------------------------------------------------------------
 * VRAM upload registry
 *
 * A title whose texture uploads land at an address that does not match the
 * offset it later programs into SET_TEXTURE_OFFSET leaves the sampler reading
 * untouched memory. Recording what was uploaded lets the texture path find the
 * real bytes by size instead of trusting the offset. Diagnostic bridge: it is
 * a lookup, not a fix for the offset bookkeeping itself.
 * -----------------------------------------------------------------------*/
#define RSX_UPLOAD_LOG 256
static struct { u32 dst, size; int claimed; } s_uploads[RSX_UPLOAD_LOG];
static u32 s_upload_n;

void rsx_note_vram_upload(u32 dst_ea, u32 size)
{
    if (!size) return;
    s_uploads[s_upload_n % RSX_UPLOAD_LOG].dst     = dst_ea;
    s_uploads[s_upload_n % RSX_UPLOAD_LOG].size    = size;
    s_uploads[s_upload_n % RSX_UPLOAD_LOG].claimed = 0;
    s_upload_n++;
}

/* OLDEST unclaimed upload of exactly `want` bytes, claimed on return. Matching
 * by size alone hands every same-sized surface the same image; consuming them in
 * order pairs the Nth bind of a size with the Nth upload of that size, which is
 * the order a title loads and then draws its materials in. Returns 0 if none. */
u32 rsx_find_vram_upload(u32 want)
{
    const u32 total = s_upload_n;
    const u32 n = total < RSX_UPLOAD_LOG ? total : RSX_UPLOAD_LOG;
    const u32 first = total > RSX_UPLOAD_LOG ? total - RSX_UPLOAD_LOG : 0u;
    for (u32 i = 0; i < n; i++) {
        const u32 idx = (first + i) & (RSX_UPLOAD_LOG - 1u);
        if (s_uploads[idx].size == want && !s_uploads[idx].claimed) {
            s_uploads[idx].claimed = 1;
            return s_uploads[idx].dst;
        }
    }
    return 0;
}

/* Let the same pairing repeat next frame. */
void rsx_reset_upload_claims(void)
{
    for (u32 i = 0; i < RSX_UPLOAD_LOG; i++) s_uploads[i].claimed = 0;
}

/* ---------------------------------------------------------------------------
 * sys_rsx_* bridge (libs/video/sys_rsx.c)
 *
 * A PS3 firmware module links libgcm statically and drives RSX through the lv2
 * syscalls instead of importing cellGcmSys, so none of the HLE entry points above
 * ever run. Everything the FIFO walker needs is still here -- it just has to be
 * reachable from the syscall layer. These four accessors are that surface; the
 * walker, the method decoder and rsx_live_draw are untouched.
 * -----------------------------------------------------------------------*/

/* Bring the GCM state up the way cellGcmInit would, minus the IO window (the
 * driver maps that itself with sys_rsx_context_iomap). Returns the guest base of
 * RSX local memory, which is what sys_rsx_memory_allocate hands back. */
u32 cellGcm_syscall_bringup(u32 local_size)
{
    if (!s_gcm_initialized)
        cellGcmInit(0x10000, 0, 0);
    if (local_size)
        s_config.localSize = local_size;
    s_gcm_syscall_mode = 1;
    return s_config.localAddress;
}

/* Guest EA of the put/get/ref triple. The driver gets this as
 * sys_rsx_context_allocate's lpar_dma_control + 0x40 (verified in the image:
 * `lwz r3,0x18(r9)` / `addi r3,r3,64`), so the syscall returns this minus 0x40
 * and the driver's own flushes land exactly where the walker reads. */
u32 cellGcm_control_guest_addr(void) { return GCM_CONTROL_GUEST_ADDR; }

/* sys_rsx_context_iomap / iounmap: the same 1MB-page offset table
 * cellGcmMapEaIoAddress fills, which is what gcm_io2ea() and every offset
 * resolution read. */
void cellGcm_syscall_iomap(u32 ea, u32 io, u32 size)
{
    populate_offset_table(ea, io, size);
    if (s_io_mapping_count < CELL_GCM_MAX_IO_MAPPINGS) {
        s_io_mappings[s_io_mapping_count].ea     = ea;
        s_io_mappings[s_io_mapping_count].io     = io;
        s_io_mappings[s_io_mapping_count].size   = size;
        s_io_mappings[s_io_mapping_count].active = 1;
        s_io_mapping_count++;
    }
    if (!s_config.ioSize) { s_config.ioAddress = ea; s_config.ioSize = size; }
    s_last_drained_off = 0xFFFFFFFFu;
}

void cellGcm_syscall_iounmap(u32 io, u32 size)
{
    const u32 page = io >> 20;
    const u16 ea_page = s_ea_address_table[page];
    u32 ea = (ea_page != 0xFFFFu) ? ((u32)ea_page << 20) : 0;
    if (ea) clear_offset_table(ea, io, size);
    s_last_drained_off = 0xFFFFFFFFu;
}

/* sys_rsx_context_attribute(0x001): the driver's explicit FIFO reset. Move the
 * walker with it -- leaving s_fifo_getoff where it was makes the next drain walk
 * from a stale offset through whatever the driver has since overwritten. */
void cellGcm_syscall_set_fifo(u32 put, u32 get)
{
    vm_write32(GCM_CONTROL_GUEST_ADDR + 0, put);
    vm_write32(GCM_CONTROL_GUEST_ADDR + 4, get);
    s_fifo_getoff  = get;
    s_fifo_calloff = 0;
    s_last_pub_get = get;
    s_last_drained_off = 0xFFFFFFFFu;
}
