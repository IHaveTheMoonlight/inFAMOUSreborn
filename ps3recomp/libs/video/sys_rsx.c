/*
 * ps3recomp - sys_rsx_* : the lv2 RSX syscalls
 *
 * WHY THIS EXISTS
 *
 * Every ps3recomp port so far reaches RSX through the HLE cellGcmSys imports:
 * the title calls cellGcmSetDrawArrays & friends, libs/video/cellGcmSys.c owns
 * the FIFO, its walker decodes the method stream and feeds rsx_live_draw. That
 * only works for a title that *imports* cellGcmSys.
 *
 * A PS3 FIRMWARE module does not. /dev_flash/ps1emu/ps1_netemu.self (the PS1
 * emulator PSOne Classics run under) links libgcm statically -- the library's
 * own debug assertions are still in the image -- and talks to the GPU through
 * the kernel. No import to hook, so the whole HLE layer is bypassed and the
 * live draw engine has nothing to walk.
 *
 * This file is the missing bottom half. It is a thin bridge, not a second RSX:
 * every handler routes into the state cellGcmSys.c already keeps, so the FIFO
 * walker, the NV4097 method decoder, the D3D12 backend and RSX_LIVE_DRAW=1 are
 * all unchanged. The tap point moves down a layer; nothing else moves.
 *
 * THE CONTRACT, AND WHERE IT COMES FROM
 *
 * Derived from ps1_netemu's own .text rather than from documentation, by
 * disassembling each `li r11,N` / `sc` pair and the libgcm wrapper around it.
 * The numbering it uses is:
 *
 *   666 device_open      670 context_allocate   674 context_attribute
 *   667 device_close     671 context_free       675 device_map
 *   668 memory_allocate  672 context_iomap      676 device_unmap
 *   669 memory_free      673 context_iounmap    677 attribute
 *
 * Signatures confirmed against the call sites (wrapper prologue -> syscall arg
 * setup), which is also where the two facts that make this work came from:
 *
 *   - cellGcmInit's real failure was a VERSION CHECK, not a missing syscall:
 *       ld r7,0x88(r1) / lwz r0,0x0(r9) / cmpwi r0,529
 *     i.e. *(u32*)lpar_driver_info must equal 0x211.
 *
 *   - the put/get/ref triple lives at lpar_dma_control + 0x40:
 *       lwz r3,0x18(r9) / addi r3,r3,64
 *     so context_allocate returns (control EA - 0x40) and the driver's own
 *     flushes land exactly where the existing walker reads `put`.
 *
 * Packet ids for context_attribute are likewise only the ones this image
 * actually issues (r4 at each of its 23 call sites): 0x001 0x002 0x003 0x101
 * 0x104 0x106 0x108 0x10A 0x202 0x300 0x301 0x302. The ones that matter for
 * pixels are 0x001 (FIFO) and 0x104 (display buffer); the rest are accepted and
 * logged once each rather than guessed at, because a wrong guess here writes
 * plausible garbage into driver state instead of failing loudly.
 */

#include "../../runtime/syscalls/lv2_syscall_table.h"
#include "../../runtime/ppu/ppu_memory.h"
#include "../../runtime/memory/vm.h"          /* VM_HLE_INJECT_BASE */
#include "../../include/ps3emu/error_codes.h"
#include "cellGcmSys.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../runtime/syscalls/sys_event.h"

/* RsxDriverInfo fields libgcm's interrupt thread depends on. Offsets confirmed
 * against RPCS3's struct RsxDriverInfo (Emu/Cell/lv2/sys_rsx.h).
 *
 * _gcm_intr_thread (OPD 0x1B7768 -> code 0x1A584 in ps1_netemu) does, at
 * 0x1A628:  lwz r3, 0x12D0(r9) ; sc  -- 130 = sys_event_queue_receive. So
 * +0x12D0 IS the queue id it blocks on. Left zero, the thread received on queue
 * 0, returned at once and EXITED; nothing then ran gcm's flip handler, so
 * ps1_netemu's own flip wait at 0x113EB0 (a sys_semaphore_wait that only that
 * handler posts) never woke. That parked the MAIN guest thread -- the one
 * running the R3000 -- so the PS1 core stopped after ~42,000 instructions. */
#define RSX_DI_HANDLERS         0x12C0u   /* mask: which events gcm wants */
#define RSX_DI_HANDLER_QUEUE    0x12D0u   /* event queue id for the ISR   */
#define RSX_DI_USER_CMD_PARAM   0x12CCu   /* arg the USER_CMD handler reads */
#define RSX_DI_HEAD_BASE        0x10B8u   /* head[8], stride 0x40         */
#define RSX_DI_HEAD_STRIDE      0x40u
#define RSX_DI_HEAD_FLIPFLAGS   0x08u
#define RSX_DI_HEAD_LASTQUEUED  0x14u

#define SYS_RSX_EVENT_VBLANK      (1u << 1)
#define SYS_RSX_EVENT_FLIP_BASE   (1u << 3)
#define SYS_RSX_EVENT_QUEUE_BASE  (1u << 5)
#define SYS_RSX_EVENT_USER_CMD    (1u << 7)

/* What ps1_netemu actually registers. Its ISR is a bit -> handler-slot table
 * (handler object = *(TOC-0x6AB4)), read straight out of the image:
 *
 *     0x0001 -> +0x0C   0x0002 -> +0x10   0x0004 -> +0x04
 *     0x0020 -> +0x24   0x0040 -> +0x28   0x0080 -> +0x2C
 *     0x0400 -> +0x14   0x0800 -> +0x18
 *
 * and the mask it publishes at +0x12C0 settles to 0x84. So the only two
 * handlers this firmware ever installs are 0x80 and 0x04 -- and 0x04 is its
 * GRAPHICS ERROR handler, not a flip handler: driving it made the guest print
 *
 *     [RSX dump analysis] unsupported error
 *     graphics error 0 : 00000000 ...
 *
 * and dump its whole RSX state, 60 times a second. It registers NO vblank and
 * NO flip handler, so there is nothing here for a timer to send legitimately,
 * and the ticker that used to live here has been removed. Publishing the queue
 * is still both necessary and correct: without it the ISR thread received on
 * queue 0 and exited outright, and it must instead sit blocked waiting for real
 * events. rsx_send_event stays for whoever wires those up (a genuine flip or
 * user command), with the handler-mask filter that makes it safe. */

/* Our own ipc key for the ISR queue. The guest never looks it up by key -- it
 * only reads the id we publish at +0x12D0. */
#define RSX_ISR_QUEUE_KEY  0x8000000000005250ull


/* ---------------------------------------------------------------------------
 * Guest memory the kernel hands the driver.
 *
 * Placed in the HLE inject window, clear of everything cellGcmSys.c already
 * puts there (labels +0x0000, control +0x2000, callback +0x2F00, the two offset
 * tables +0x3000/+0x5000). The window is at least 16 MB (rsx_commands.c indexes
 * it with a 24-bit offset), so +0x30000 onward is ours.
 * -----------------------------------------------------------------------*/
#define RSX_DEVICE_EA       (VM_HLE_INJECT_BASE + 0x30000u)   /* dev_id 8 page */
#define RSX_DRIVER_INFO_EA  (VM_HLE_INJECT_BASE + 0x31000u)   /* RsxDriverInfo  */
#define RSX_REPORTS_EA      (VM_HLE_INJECT_BASE + 0x38000u)   /* report/label   */
#define RSX_DEVICE_SZ       0x1000u
#define RSX_DRIVER_INFO_SZ  0x7000u
#define RSX_REPORTS_SZ      0x8000u
/* device + driver_info + reports are contiguous in the inject window, so
 * bring-up can zero the whole 64 KiB span with one memset instead of three. */
#define RSX_BRINGUP_ZERO_SZ (RSX_DEVICE_SZ + RSX_DRIVER_INFO_SZ + RSX_REPORTS_SZ)

#define RSX_CONTEXT_ID      0x55555555u
#define RSX_MEM_HANDLE      0x5A5A0001u

/* The driver's version handshake. ps1_netemu's cellGcmInit compares
 * *(u32*)lpar_driver_info against 529 and gives up if it differs, which is what
 * "[GPU] cellGcmInit failed" was. */
#define RSX_DRIVER_VERSION  0x211u
#define RSX_GPU_VERSION     0x5Cu

#if defined(__clang__) || defined(__GNUC__)
#define SYS_RSX_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define SYS_RSX_LIKELY(x)   __builtin_expect(!!(x), 1)
#else
#define SYS_RSX_UNLIKELY(x) (x)
#define SYS_RSX_LIKELY(x)   (x)
#endif

#if defined(_MSC_VER)
#  define SYS_RSX_NOINLINE         __declspec(noinline)
#  define SYS_RSX_COLD             __declspec(noinline)
#  define SYS_RSX_ALIGN64          __declspec(align(64))
#  define SYS_RSX_LOAD_RLX32(p)    (*(const volatile int32_t*)(p))
#  define SYS_RSX_STORE_RLX32(p,v) (*(volatile int32_t*)(p) = (int32_t)(v))
#  define SYS_RSX_LOAD_RLX_U32(p)    (*(const volatile uint32_t*)(p))
#  define SYS_RSX_STORE_RLX_U32(p,v) (*(volatile uint32_t*)(p) = (uint32_t)(v))
#elif defined(__clang__) || defined(__GNUC__)
#  define SYS_RSX_NOINLINE         __attribute__((noinline))
#  define SYS_RSX_COLD             __attribute__((noinline, cold))
#  define SYS_RSX_ALIGN64          __attribute__((aligned(64)))
#  define SYS_RSX_LOAD_RLX32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#  define SYS_RSX_STORE_RLX32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  define SYS_RSX_LOAD_RLX_U32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#  define SYS_RSX_STORE_RLX_U32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#else
#  define SYS_RSX_NOINLINE
#  define SYS_RSX_COLD
#  define SYS_RSX_ALIGN64
#  define SYS_RSX_LOAD_RLX32(p)    (*(const volatile int32_t*)(p))
#  define SYS_RSX_STORE_RLX32(p,v) (*(volatile int32_t*)(p) = (int32_t)(v))
#  define SYS_RSX_LOAD_RLX_U32(p)    (*(const volatile uint32_t*)(p))
#  define SYS_RSX_STORE_RLX_U32(p,v) (*(volatile uint32_t*)(p) = (uint32_t)(v))
#endif

static int32_t s_rsx_dbg = -1;
static inline int rsx_dbg(void)
{
    int32_t v = SYS_RSX_LOAD_RLX32(&s_rsx_dbg);
    if (SYS_RSX_UNLIKELY(v < 0)) {
        v = getenv("SYS_RSX_DBG") ? 1 : 0;
        SYS_RSX_STORE_RLX32(&s_rsx_dbg, v);
    }
    return v != 0;
}

/* Hot paths only test the cached flag; the lazy getenv probe and the formatted
 * diagnostics live out of line. */
static inline int rsx_dbg_maybe(void)
{
    return SYS_RSX_LOAD_RLX32(&s_rsx_dbg) != 0;
}

/* Fast guest stores: callers gate on write-watch/reservation/coherence first
 * and route the slow arm out of line, so these stores never pull a slow-call
 * frame into the hot entry paths. */
static inline void rsx_store32_at(u8* base, u32 ea, u32 val)
{
    const u32 raw = ps3_bswap32(val);
    memcpy(base + ea, &raw, sizeof(raw));
}

static inline void rsx_store64_at(u8* base, u32 ea, u64 val)
{
    const u64 raw = ps3_bswap64(val);
    memcpy(base + ea, &raw, sizeof(raw));
}

/* Single-armed-load coherence gates shared by the multi-store syscall fast
 * paths. Hoist the armed/weak-sentinel check out of the per-address probes. */
static inline int rsx_coh_maybe_any2(u32 a, u32 b)
{
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
    const int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (SYS_RSX_UNLIKELY(armed <= 0)) {
#if !defined(SPU_COHERENCY_H)
        if (SYS_RSX_UNLIKELY(armed < 0))
            return 1;
#endif
        return 0;
    }
    /* Branchless: a NULL output address probes line 0 harmlessly and the slow
     * arm still skips NULL, so the fast path keeps one branchless gate. */
    return ppu_mem_coh_bit_(a) | ppu_mem_coh_bit_(b);
#else
    return ppu_mem_coh_maybe_(a) | ppu_mem_coh_maybe_(b);
#endif
}

static inline int rsx_coh_maybe_any4(u32 a, u32 b, u32 c, u32 d)
{
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
    const int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (SYS_RSX_UNLIKELY(armed <= 0)) {
#if !defined(SPU_COHERENCY_H)
        if (SYS_RSX_UNLIKELY(armed < 0))
            return 1;
#endif
        return 0;
    }
    return ppu_mem_coh_bit_(a) |
           ppu_mem_coh_bit_(b) |
           ppu_mem_coh_bit_(c) |
           ppu_mem_coh_bit_(d);
#else
    return ppu_mem_coh_maybe_(a) |
           ppu_mem_coh_maybe_(b) |
           ppu_mem_coh_maybe_(c) |
           ppu_mem_coh_maybe_(d);
#endif
}

static SYS_RSX_COLD void rsx_log_memory_allocate(u32 size, u32 flags,
                                                 u32 local)
{
    if (!rsx_dbg()) return;
    fprintf(stderr, "[sys_rsx] memory_allocate(size=0x%X flags=0x%X) -> "
                    "local=0x%08X handle=0x%08X\n",
            size, flags, local, RSX_MEM_HANDLE);
}

static SYS_RSX_COLD void rsx_log_iomap(u32 io, u32 ea, u32 size)
{
    if (!rsx_dbg()) return;
    fprintf(stderr, "[sys_rsx] iomap io=0x%08X <- ea=0x%08X size=0x%X\n",
            io, ea, size);
}

static SYS_RSX_COLD void rsx_log_fifo(u32 put, u32 get)
{
    if (!rsx_dbg()) return;
    fprintf(stderr, "[sys_rsx] FIFO put=0x%08X get=0x%08X\n", put, get);
}

static SYS_RSX_COLD void rsx_log_unhandled_packet(u32 pkt, u64 a3,
                                                  u64 a4, u64 a5)
{
    fprintf(stderr, "[sys_rsx] context_attribute packet 0x%03X accepted "
                    "(not emulated) a3=0x%llX a4=0x%llX a5=0x%llX\n",
            pkt, (unsigned long long)a3, (unsigned long long)a4,
            (unsigned long long)a5);
}

static SYS_RSX_COLD void rsx_log_device_map_missing(u64 dev)
{
    if (!rsx_dbg()) return;
    fprintf(stderr, "[sys_rsx] device_map(dev=%llu) -> not present\n",
            (unsigned long long)dev);
}

static SYS_RSX_COLD void rsx_log_device_map_ok(void)
{
    if (!rsx_dbg()) return;
    fprintf(stderr, "[sys_rsx] device_map(dev=8) -> 0x%08X\n", RSX_DEVICE_EA);
}

static SYS_RSX_COLD void rsx_log_isr_queue_fail(void)
{
    fprintf(stderr, "[sys_rsx] could not create the gcm ISR event queue\n");
}

static SYS_RSX_COLD void rsx_log_isr_queue_ok(uint32_t qid)
{
    fprintf(stderr, "[sys_rsx] gcm ISR queue id=%u published at driver_info+0x12D0\n",
            qid);
}

static SYS_RSX_NOINLINE void rsx_log_context_allocate(u32 dma_control,
                                                      u32 ctrl, u64 mode)
{
    fprintf(stderr, "[sys_rsx] context_allocate -> id=0x%08X dma_control=0x%08X "
                    "(ctrl=0x%08X) driver_info=0x%08X reports=0x%08X mode=0x%llX\n",
            RSX_CONTEXT_ID, dma_control, ctrl,
            RSX_DRIVER_INFO_EA, RSX_REPORTS_EA,
            (unsigned long long)mode);
}

/* Bulk-zero freshly allocated HLE inject pages (avoids 16k+ scalar byte-swapped
 * vm_write32 calls during RSX bring-up). Falls back to vm_write32 if reservation
 * tracking is active. */
static void rsx_zero_region(u32 ea, u32 size)
{
    if (SYS_RSX_LIKELY(!g_resv_store_active)) {
        memset(vm_ptr8(ea), 0, size);
        return;
    }
    for (u32 o = 0; o < size; o += 4)
        vm_write32(ea + o, 0);
}

/* ---------------------------------------------------------------------------
 * Device / driver-info pages
 * -----------------------------------------------------------------------*/

/* Slow path for the driver info header when write-watch or PPU reservations
 * are active: each field goes through the slow writer so those hooks see it. */
static SYS_RSX_COLD void rsx_driver_info_header_slow(u32 local_size)
{
    vm_write32_slow_(RSX_DRIVER_INFO_EA + 0x00, RSX_DRIVER_VERSION);
    vm_write32_slow_(RSX_DRIVER_INFO_EA + 0x04, RSX_GPU_VERSION);
    vm_write32_slow_(RSX_DRIVER_INFO_EA + 0x08, local_size);
    vm_write32_slow_(RSX_DRIVER_INFO_EA + 0x0C, 0);              /* hardware channel */
    vm_write32_slow_(RSX_DRIVER_INFO_EA + 0x10, 500000000u);     /* nvcore frequency */
    vm_write32_slow_(RSX_DRIVER_INFO_EA + 0x14, 650000000u);     /* memory frequency */
}

/* Only the fields whose offsets are confirmed. The version at +0 is read by
 * the driver (see the header comment); the rest are the identity/clock fields
 * libgcm reports back through cellGcmGetConfiguration, which are cosmetic here
 * but wrong-looking if left zero. Anything this image reads that is still zero
 * will show up as a specific failure to chase, which is a better outcome than a
 * guessed layout that silently half-works. Batch the six contiguous big-endian
 * words into one 24-byte block store instead of six field stores. */
static inline void rsx_driver_info_header(u32 local_size)
{
    if (SYS_RSX_UNLIKELY(g_ww_hi != 0u || g_resv_store_active > 0 ||
                         ppu_mem_coh_maybe_(RSX_DRIVER_INFO_EA))) {
        rsx_driver_info_header_slow(local_size);
        return;
    }
    const u64 w0 = (u64)ps3_bswap32(RSX_DRIVER_VERSION) |
                   ((u64)ps3_bswap32(RSX_GPU_VERSION) << 32);
    const u64 w1 = (u64)ps3_bswap32(local_size);
    const u64 w2 = (u64)ps3_bswap32(500000000u) |
                   ((u64)ps3_bswap32(650000000u) << 32);
    u8* dst = vm_base + RSX_DRIVER_INFO_EA;
    memcpy(dst, &w0, sizeof(w0));
    memcpy(dst + 8, &w1, sizeof(w1));
    memcpy(dst + 16, &w2, sizeof(w2));
}

/* Idempotent: context_allocate also calls this in case memory_allocate never ran,
 * and re-running it must not wipe the real local size back to a placeholder. */
static int s_di_ready = 0;

static void rsx_isr_queue_bringup(void);

static SYS_RSX_NOINLINE void rsx_driver_info_init(u32 local_size)
{
    if (s_di_ready) return;
    s_di_ready = 1;
    rsx_zero_region(RSX_DEVICE_EA, RSX_BRINGUP_ZERO_SZ);
    rsx_driver_info_header(local_size);
    rsx_isr_queue_bringup();
}

/* ---------------------------------------------------------------------------
 * The gcm interrupt queue and its vblank tick
 * -----------------------------------------------------------------------*/

static uint32_t s_isr_qid = 0;

static unsigned long s_user_cmd_count = 0;

static SYS_RSX_COLD void rsx_log_user_cmd(unsigned long n, uint32_t arg)
{
    uint32_t mask = vm_read32(RSX_DRIVER_INFO_EA + RSX_DI_HANDLERS);
    fprintf(stderr, "[usercmd] #%lu arg=0x%08X handlers=0x%X qid=%u\n",
            n, arg, mask, SYS_RSX_LOAD_RLX_U32(&s_isr_qid));
    fflush(stderr);
}

/* Push one RSX event, filtered by the handler mask gcm publishes at +0x12C0,
 * exactly as rsx::thread::send_event does. Sending an unmasked event is not
 * merely wasteful: gcm's ISR dispatches on the flag bits, so a bit it never
 * asked for reaches a handler slot it never filled in. */
static inline void rsx_send_event_at_base(u8* base, uint32_t di,
                                           uint64_t flags)
{
    uint32_t qid = SYS_RSX_LOAD_RLX_U32(&s_isr_qid);
    if (!qid) return;
    uint32_t mask_raw;
    memcpy(&mask_raw, base + (u32)(di + RSX_DI_HANDLERS), sizeof(mask_raw));
    uint32_t mask = ps3_bswap32(mask_raw);
    flags &= (uint64_t)mask;
    if (!flags) return;
    sys_event_queue_push_by_id(qid, 0, 0, flags, 0);
}

static inline void rsx_send_event_at(uint32_t di, uint64_t flags)
{
    rsx_send_event_at_base(vm_base, di, flags);
}

/* Periodic diagnostic arm of rsx_raise_user_cmd. Keeping it out of line lets
 * the hot path skip both the printf spill frame and the register saves. */
static SYS_RSX_COLD void rsx_raise_user_cmd_logged(uint32_t arg,
                                                   unsigned long n)
{
    const u32 di = RSX_DRIVER_INFO_EA;
    rsx_log_user_cmd(n, arg);
    vm_write32(di + RSX_DI_USER_CMD_PARAM, arg);
    rsx_send_event_at(di, SYS_RSX_EVENT_USER_CMD);
}

/* Slow write-watch/reservation/coherence arm of rsx_raise_user_cmd. Doing the
 * store and the event post here lets the hot path tail-call it without a stack
 * frame or live register spills. */
static SYS_RSX_COLD void rsx_raise_user_cmd_slow(uint32_t arg, u32 di)
{
    vm_write32_slow_(di + RSX_DI_USER_CMD_PARAM, arg);
    rsx_send_event_at(di, SYS_RSX_EVENT_USER_CMD);
}

/* The RSX raises this when the FIFO executes GCM_SET_USER_COMMAND (method
 * 0xEB00): lv2 stashes the method argument where the handler will read it, then
 * posts the event -- exactly what sys_rsx_context_attribute's 0xFEF case does.
 *
 * This is the "user command" the note above left for whoever wired it up. It is
 * not optional for this title: the mask settles to 0x84, and the 0x80 handler
 * ps1_netemu installs is the one that posts the semaphore its flip path blocks
 * on. A dropped 0xEB00 therefore parks the emulator permanently.
 *
 * Called from the FIFO walker in cellGcmSys.c. */
void rsx_raise_user_cmd(uint32_t arg)
{
    unsigned long n = ++s_user_cmd_count;
    /* Periodic, not just the first four: the question that matters is
     * whether these STOP. A freeze parks the R3000 waiting on spu4, spu4
     * waiting for SigNotify2 from the thread that services this event, so
     * "did the last user command arrive before the freeze" is the join
     * between the two halves of the deadlock. */
    if (SYS_RSX_UNLIKELY(n <= 4ul || (n & 255u) == 0)) {
        rsx_raise_user_cmd_logged(arg, n);
        return;
    }
    const u32 di = RSX_DRIVER_INFO_EA;
    const u32 param_ea = di + RSX_DI_USER_CMD_PARAM;
    if (SYS_RSX_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                         ppu_mem_coh_maybe_(param_ea))) {
        rsx_raise_user_cmd_slow(arg, di);
        return;
    }
    u8* const base = vm_base;
    rsx_store32_at(base, param_ea, arg);
    rsx_send_event_at_base(base, di, SYS_RSX_EVENT_USER_CMD);
}

static void rsx_isr_queue_bringup(void)
{
    if (SYS_RSX_LOAD_RLX_U32(&s_isr_qid)) return;
    uint32_t qid = sys_event_queue_create_direct(RSX_ISR_QUEUE_KEY, 0x20);
    if (!qid) {
        rsx_log_isr_queue_fail();
        return;
    }
    SYS_RSX_STORE_RLX_U32(&s_isr_qid, qid);
    vm_write32(RSX_DRIVER_INFO_EA + RSX_DI_HANDLER_QUEUE, qid);
    rsx_log_isr_queue_ok(qid);
}

/* ---------------------------------------------------------------------------
 * Handlers
 * -----------------------------------------------------------------------*/

static int64_t sc_rsx_device_open(ppu_context* ctx)  { (void)ctx; return CELL_OK; }
static int64_t sc_rsx_device_close(ppu_context* ctx) { (void)ctx; return CELL_OK; }

/* Cold slow arm for memory_allocate's two guest stores: routes both through
 * the full vm_write hooks (write-watch, reservation break, SPU coherence) and
 * handles the optional debug log before tail-returning from the syscall. */
static SYS_RSX_COLD int64_t rsx_memory_allocate_slow(u32 h_ea, u32 addr_ea,
                                                     u32 local, u32 size,
                                                     u32 flags)
{
    if (h_ea)    vm_write32_slow_(h_ea, RSX_MEM_HANDLE);
    if (addr_ea) vm_write64_slow_(addr_ea, (uint64_t)local);
    if (SYS_RSX_UNLIKELY(rsx_dbg_maybe()))
        rsx_log_memory_allocate(size, flags, local);
    return CELL_OK;
}

static SYS_RSX_COLD int64_t rsx_memory_allocate_logged(u32 size, u32 flags,
                                                       u32 local)
{
    rsx_log_memory_allocate(size, flags, local);
    return CELL_OK;
}

/* 668: sys_rsx_memory_allocate(u32* handle, u64* addr, u32 size, u32 flags,
 *                              u64 a5, u64 a6, u64 a7)
 * Hands back the base of RSX local memory. cellGcmSys.c owns that address (its
 * cellGcmInit picks it and every local-memory offset resolves against it), so
 * take it from there rather than inventing a second one. */
static int64_t sc_rsx_memory_allocate(ppu_context* ctx)
{
    /* Only size and ctx stay live across the two bring-up calls; the guest
     * output addresses and flags are reloaded from the context afterwards so
     * the syscall does not spill four arguments to the stack. */
    const u32 size = (u32)ctx->gpr[5];
    const u32 local = cellGcm_syscall_bringup(size);
    rsx_driver_info_init(size);

    const u32 h_ea    = (u32)ctx->gpr[3];
    const u32 addr_ea = (u32)ctx->gpr[4];

    if (SYS_RSX_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                         rsx_coh_maybe_any2(h_ea, addr_ea)))
        return rsx_memory_allocate_slow(h_ea, addr_ea, local, size,
                                        (u32)ctx->gpr[6]);

    u8* const base = vm_base;
    if (h_ea)    rsx_store32_at(base, h_ea, RSX_MEM_HANDLE);
    if (addr_ea) rsx_store64_at(base, addr_ea, (uint64_t)local);

    if (SYS_RSX_UNLIKELY(rsx_dbg_maybe()))
        return rsx_memory_allocate_logged(size, (u32)ctx->gpr[6], local);
    return CELL_OK;
}

static int64_t sc_rsx_memory_free(ppu_context* ctx) { (void)ctx; return CELL_OK; }

/* SYS_RSX_DMACTL_OFF is a one-time process configuration; keep the lazy
 * getenv() lookup cached even when the override is negative. */
static int32_t s_rsx_dmactl_off = 0x40;
static int32_t s_rsx_dmactl_off_ready = 0;
static SYS_RSX_NOINLINE int32_t rsx_dmactl_off(void)
{
    if (SYS_RSX_UNLIKELY(!SYS_RSX_LOAD_RLX32(&s_rsx_dmactl_off_ready))) {
        const char* e = getenv("SYS_RSX_DMACTL_OFF");
        int32_t off = e ? (int32_t)strtol(e, NULL, 0) : 0x40;
        SYS_RSX_STORE_RLX32(&s_rsx_dmactl_off, off);
        SYS_RSX_STORE_RLX32(&s_rsx_dmactl_off_ready, 1);
    }
    return SYS_RSX_LOAD_RLX32(&s_rsx_dmactl_off);
}

/* context_allocate is bring-up, but it still runs four guest stores. Keep the
 * coherence/watch/reservation probes in a leaf-ish helper so GCC does not
 * tail-duplicate the four-store sequence across every combination of null
 * output pointers, and let the hot path resolve vm_base once. */
static SYS_RSX_NOINLINE int rsx_context_allocate_needs_slow(ppu_context* ctx)
{
    const u32 id_ea  = (u32)ctx->gpr[3];
    const u32 dma_ea = (u32)ctx->gpr[4];
    const u32 di_ea  = (u32)ctx->gpr[5];
    const u32 rep_ea = (u32)ctx->gpr[6];
    if ((id_ea | dma_ea | di_ea | rep_ea) == 0u)
        return 0;
    if (SYS_RSX_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u))
        return 1;
    return rsx_coh_maybe_any4(id_ea, dma_ea, di_ea, rep_ea);
}

/* Slow arm of context_allocate: route every output through the full slow
 * store hooks (write-watch, reservation break, SPU coherence) in order. */
static SYS_RSX_COLD int64_t rsx_context_allocate_slow(ppu_context* ctx)
{
    /* The driver reads put/get/ref at lpar_dma_control + 0x40, and the FIFO
     * walker reads them at cellGcm_control_guest_addr(). Line the two up here
     * and the driver's ordinary flushes drive the existing walker with no
     * further plumbing. SYS_RSX_DMACTL_OFF overrides the 0x40 if some other
     * firmware revision disagrees. */
    const u32 ctrl = cellGcm_control_guest_addr();
    const u32 dma_control = ctrl - (u32)rsx_dmactl_off();
    const u32 id_ea  = (u32)ctx->gpr[3];
    const u32 dma_ea = (u32)ctx->gpr[4];
    const u32 di_ea  = (u32)ctx->gpr[5];
    const u32 rep_ea = (u32)ctx->gpr[6];

    if (id_ea)  vm_write32_slow_(id_ea, RSX_CONTEXT_ID);
    if (dma_ea) vm_write64_slow_(dma_ea, (uint64_t)dma_control);
    if (di_ea)  vm_write64_slow_(di_ea,  (uint64_t)RSX_DRIVER_INFO_EA);
    if (rep_ea) vm_write64_slow_(rep_ea, (uint64_t)RSX_REPORTS_EA);

    rsx_log_context_allocate(dma_control, ctrl, ctx->gpr[8]);
    return CELL_OK;
}

/* 670: sys_rsx_context_allocate(u32* ctx_id, u64* lpar_dma_control,
 *                               u64* lpar_driver_info, u64* lpar_reports,
 *                               u64 mem_handle, u64 system_mode) */
static int64_t sc_rsx_context_allocate(ppu_context* ctx)
{
    /* memory_allocate always runs first on this path, but do not depend on it. */
    cellGcm_syscall_bringup(0);
    rsx_driver_info_init(0x10000000u);

    if (SYS_RSX_UNLIKELY(rsx_context_allocate_needs_slow(ctx)))
        return rsx_context_allocate_slow(ctx);

    const u32 ctrl = cellGcm_control_guest_addr();
    const u32 dma_control = ctrl - (u32)rsx_dmactl_off();

    const u32 id_ea  = (u32)ctx->gpr[3];
    const u32 dma_ea = (u32)ctx->gpr[4];
    const u32 di_ea  = (u32)ctx->gpr[5];
    const u32 rep_ea = (u32)ctx->gpr[6];

    u8* const base = vm_base;
    if (id_ea)  rsx_store32_at(base, id_ea, RSX_CONTEXT_ID);
    if (dma_ea) rsx_store64_at(base, dma_ea, (uint64_t)dma_control);
    if (di_ea)  rsx_store64_at(base, di_ea,  (uint64_t)RSX_DRIVER_INFO_EA);
    if (rep_ea) rsx_store64_at(base, rep_ea, (uint64_t)RSX_REPORTS_EA);

    rsx_log_context_allocate(dma_control, ctrl, ctx->gpr[8]);
    return CELL_OK;
}

static int64_t sc_rsx_context_free(ppu_context* ctx) { (void)ctx; return CELL_OK; }

/* 672: sys_rsx_context_iomap(u32 ctx, u32 io, u32 ea, u32 size, u64 flags)
 * Arg order taken from the wrapper: cellGcmMapEaIoAddress(ea, io, size) loads
 * r30=r28=ea, r29=io, r31=size and passes r4=r29(io), r5=r28(ea), r6=r31. */
static SYS_RSX_COLD int64_t rsx_context_iomap_dbg(ppu_context* ctx)
{
    const u32 io = (u32)ctx->gpr[4];
    const u32 ea = (u32)ctx->gpr[5];
    const u32 size = (u32)ctx->gpr[6];
    cellGcm_syscall_iomap(ea, io, size);
    rsx_log_iomap(io, ea, size);
    return CELL_OK;
}

static int64_t sc_rsx_context_iomap(ppu_context* ctx)
{
    if (SYS_RSX_UNLIKELY(rsx_dbg_maybe()))
        return rsx_context_iomap_dbg(ctx);
    cellGcm_syscall_iomap((u32)ctx->gpr[5], (u32)ctx->gpr[4],
                          (u32)ctx->gpr[6]);
    return CELL_OK;
}

/* 673: sys_rsx_context_iounmap(u32 ctx, u32 io, u32 size) */
static int64_t sc_rsx_context_iounmap(ppu_context* ctx)
{
    cellGcm_syscall_iounmap((u32)ctx->gpr[4], (u32)ctx->gpr[5]);
    return CELL_OK;
}

/* Seen-set shared by the context_attribute fast path and its cold logger.
 * Accepted packets this firmware sends that we do not emulate are reported
 * once each (up to 32 ids) using a 128-byte L1d bitmap for ids < 1024 plus a
 * small fallback list. */
static SYS_RSX_ALIGN64 u64 s_attr_seen_bits[16];
static SYS_RSX_ALIGN64 u32 s_attr_seen_hi[32];
static int s_attr_seen_n = 0, s_attr_seen_hi_n = 0;

static SYS_RSX_COLD int64_t rsx_context_attribute_other(ppu_context* ctx,
                                                        u32 pkt)
{
    const uint64_t a3 = ctx->gpr[5], a4 = ctx->gpr[6], a5 = ctx->gpr[7];
    if (SYS_RSX_UNLIKELY(s_attr_seen_n >= 32))
        return CELL_OK;
    int is_new = 0;
    if (SYS_RSX_LIKELY(pkt < 1024u)) {
        const u64 bit = 1ull << (pkt & 63u);
        if (!(s_attr_seen_bits[pkt >> 6] & bit)) {
            s_attr_seen_bits[pkt >> 6] |= bit;
            is_new = 1;
        }
    } else {
        int f = 0;
        for (int i = 0; i < s_attr_seen_hi_n; i++)
            if (s_attr_seen_hi[i] == pkt) { f = 1; break; }
        if (!f) { s_attr_seen_hi[s_attr_seen_hi_n++] = pkt; is_new = 1; }
    }
    if (is_new) {
        s_attr_seen_n++;
        rsx_log_unhandled_packet(pkt, a3, a4, a5);
    }
    return CELL_OK;
}

/* Cold debug/log path of the FIFO packet. Doing both calls here keeps the
 * dispatcher free of callee-saved register spills on the hot path. */
static SYS_RSX_COLD int64_t rsx_context_attribute_fifo_dbg(ppu_context* ctx)
{
    const u32 put = (u32)ctx->gpr[5], get = (u32)ctx->gpr[6];
    cellGcm_syscall_set_fifo(put, get);
    rsx_log_fifo(put, get);
    return CELL_OK;
}

/* 674: sys_rsx_context_attribute(u32 ctx, u32 packet_id, u64 a3..a6) */
static int64_t sc_rsx_context_attribute(ppu_context* ctx)
{
    const u32 pkt = (u32)ctx->gpr[4];

    if (SYS_RSX_LIKELY(pkt == 0x001u)) { /* FIFO: a3 = put, a4 = get */
        if (SYS_RSX_UNLIKELY(rsx_dbg_maybe()))
            return rsx_context_attribute_fifo_dbg(ctx);
        cellGcm_syscall_set_fifo((u32)ctx->gpr[5], (u32)ctx->gpr[6]);
        return CELL_OK;
    }

    if (SYS_RSX_UNLIKELY(pkt == 0x104u)) { /* display buffer set */
        /* Packing read off cellGcmSetDisplayBuffer(id, offset, pitch, w, h):
         *   a3 = id & 0xFF
         *   a4 = (width << 32) | height
         *   a5 = (pitch << 32) | offset                                     */
        const uint64_t a3 = ctx->gpr[5], a4 = ctx->gpr[6], a5 = ctx->gpr[7];
        u32 id     = (u32)(a3 & 0xFFu);
        u32 width  = (u32)(a4 >> 32), height = (u32)a4;
        u32 pitch  = (u32)(a5 >> 32), offset = (u32)a5;
        cellGcmSetDisplayBuffer(id, offset, pitch, width, height);
        return CELL_OK;
    }

    /* Repeated accepted-but-unemulated ids skip the cold helper completely. */
    if (SYS_RSX_LIKELY(pkt < 1024u) &&
        SYS_RSX_LIKELY((s_attr_seen_bits[pkt >> 6] &
                        (1ull << (pkt & 63u))) != 0)) {
        return CELL_OK;
    }
    return rsx_context_attribute_other(ctx, pkt);
}

/* Single cold arm for device_map: unknown-device, slow-store and debug-log
 * modes all funnel through one tail call so the hot map path stays a frame-free
 * leaf on both GCC and Clang. */
static SYS_RSX_COLD int64_t rsx_device_map_fallback(u32 a_ea, u32 b_ea,
                                                    uint64_t dev, u32 mode)
{
    if (mode == 0u) {
        if (rsx_dbg_maybe())
            rsx_log_device_map_missing(dev);
        return CELL_EINVAL;
    }
    if (mode == 1u) {
        if (a_ea) vm_write64_slow_(a_ea, (uint64_t)RSX_DEVICE_EA);
        if (b_ea) vm_write64_slow_(b_ea, 0);
    }
    if (SYS_RSX_UNLIKELY(rsx_dbg_maybe()))
        rsx_log_device_map_ok();
    return CELL_OK;
}

/* 675: sys_rsx_device_map(u64* out_addr, u64* out_a2, u64 dev_id)
 * dev_id 8 is the GPU. The image also probes dev_id 9 (map then immediately
 * unmap) and copes with a failure, so report only the device we have. */
static int64_t sc_rsx_device_map(ppu_context* ctx)
{
    const u32 a_ea = (u32)ctx->gpr[3];
    const u32 b_ea = (u32)ctx->gpr[4];
    const uint64_t dev = ctx->gpr[5];

    if (SYS_RSX_UNLIKELY(dev != 8))
        return rsx_device_map_fallback(a_ea, b_ea, dev, 0u);

    if (SYS_RSX_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                         rsx_coh_maybe_any2(a_ea, b_ea)))
        return rsx_device_map_fallback(a_ea, b_ea, dev, 1u);

    u8* const base = vm_base;
    if (a_ea) rsx_store64_at(base, a_ea, (uint64_t)RSX_DEVICE_EA);
    if (b_ea) rsx_store64_at(base, b_ea, 0);

    if (SYS_RSX_UNLIKELY(rsx_dbg_maybe()))
        return rsx_device_map_fallback(a_ea, b_ea, dev, 2u);
    return CELL_OK;
}

static int64_t sc_rsx_device_unmap(ppu_context* ctx) { (void)ctx; return CELL_OK; }
static int64_t sc_rsx_attribute(ppu_context* ctx)    { (void)ctx; return CELL_OK; }

/* ---------------------------------------------------------------------------
 * Registration
 * -----------------------------------------------------------------------*/
void sys_rsx_init(lv2_syscall_table* tbl)
{
    lv2_syscall_register(tbl, 666, sc_rsx_device_open);
    lv2_syscall_register(tbl, 667, sc_rsx_device_close);
    lv2_syscall_register(tbl, 668, sc_rsx_memory_allocate);
    lv2_syscall_register(tbl, 669, sc_rsx_memory_free);
    lv2_syscall_register(tbl, 670, sc_rsx_context_allocate);
    lv2_syscall_register(tbl, 671, sc_rsx_context_free);
    lv2_syscall_register(tbl, 672, sc_rsx_context_iomap);
    lv2_syscall_register(tbl, 673, sc_rsx_context_iounmap);
    lv2_syscall_register(tbl, 674, sc_rsx_context_attribute);
    lv2_syscall_register(tbl, 675, sc_rsx_device_map);
    lv2_syscall_register(tbl, 676, sc_rsx_device_unmap);
    lv2_syscall_register(tbl, 677, sc_rsx_attribute);
}
