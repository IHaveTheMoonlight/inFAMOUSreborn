/* spurs_pm.c -- SPURS taskset Policy Module logic (Option B, phase B3), clean-room
 * reimplementation of the parts of RPCS3 cellSpursSpu.cpp our HLE needs. Operates on
 * the BE shared-memory layout (spurs_taskset.h); guest access goes through the
 * vm_read / vm_write byte-swapping accessors, with explicit hook-checked direct
 * stores on batched paths that have proven no diagnostics/coherence hook is active.
 *
 * This module is the "SPU kernel" that schedules our real lifted leaf task: it selects a
 * ready task and builds the SpursTasksetContext at LS 0x2700, then the dispatcher loads
 * the task's context and runs it. Selection logic cross-referenced vs RPCS3
 * spursTasksetProcessRequest(SELECT_TASK): readyButNotRunning = ready & ~running, scanned
 * round-robin starting after last_scheduled_task; task N occupies bitset bit (127-N).
 */
#include "spurs_taskset.h"
#include <stdint.h>
#include <string.h>
#if defined(_MSC_VER) && !defined(__clang__)
#  include <intrin.h>
#endif

/* Count leading zero bits of a non-zero 64-bit value. Task bit n lives at
 * bit (63 - n) of its big-endian 64-bit half-bitset, so the leading-zero
 * count is directly the task offset of the first matching task. */
static inline int pm_clz64(uint64_t v)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_clzll(v);
#elif defined(_MSC_VER)
    unsigned long idx;
    _BitScanReverse64(&idx, v);
    return 63 - (int)idx;
#else
    int n = 0;
    while ((v & 0x8000000000000000ull) == 0ull) { v <<= 1; n++; }
    return n;
#endif
}

/* Big-endian loads/stores shared by guest memory and LS. The guest-store
 * helpers are used only on paths that already proved no write-watch,
 * reservation or SPU-coherence hook is active; they emit the same bytes as
 * the inline vm_write* fast path without repeating its gate checks. */
static inline uint64_t pm_load_raw64(const uint8_t* p)
{
    uint64_t raw;
    memcpy(&raw, p, sizeof(raw));
    return raw;
}

static inline uint64_t pm_load_be64(const uint8_t* p)
{
    return ps3_bswap64(pm_load_raw64(p));
}

static inline void pm_store_be32(uint8_t* p, uint32_t v)
{
    uint32_t raw = ps3_bswap32(v);
    memcpy(p, &raw, sizeof(raw));
}

static inline void pm_store_be64(uint8_t* p, uint64_t v)
{
    uint64_t raw = ps3_bswap64(v);
    memcpy(p, &raw, sizeof(raw));
}

/* Store a big-endian u64 whose high 32 bits are zero and whose low 32 bits
 * are copied verbatim from src (the guest/LS byte order is already big-endian).
 * One 8-byte store, with no double byte-swap on little-endian hosts. */
static inline void pm_store_be64_low_raw32(uint8_t* p, const uint8_t* src)
{
    uint32_t raw;
    memcpy(&raw, src, sizeof(raw));
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    const uint64_t out = (uint64_t)raw;
#else
    const uint64_t out = (uint64_t)raw << 32;
#endif
    memcpy(p, &out, sizeof(out));
}

/* Select the next task to run: first task that is ready and not running, scanning
 * round-robin from (last_scheduled_task + 1). Returns the taskId (0..127) or -1 if none
 * is runnable. (The wkl_flag_wait_task exclusion is a refinement we add when needed.)
 *
 * Works two 64-bit big-endian half-bitsets at a time: each 64-bit load packs
 * two adjacent 32-bit bitset words, so a full scan takes at most four guest
 * loads and the same MSB-first round-robin order, with no loop overhead. */
int spurs_pm_select_task(uint32_t taskset_ea, uint32_t last_scheduled_task)
{
    const uint8_t* const ready   = vm_ptr8(taskset_ea + CSTS_READY);
    const uint8_t* const running = vm_ptr8(taskset_ea + CSTS_RUNNING);
    const uint32_t start      = (last_scheduled_task + 1u) & 127u;

    /* Mask the raw big-endian pair before swapping: byte swap commutes with
     * bitwise and/not, so each half pays one swap instead of two. */
    if (start < 64u) {
        /* First half: tasks start..63 (MSB-first), then 64..127, then wrap. */
        const uint64_t raw0      = pm_load_raw64(ready);
        uint64_t tail            = 0;
        if (raw0 != 0ull) {
            const uint64_t avail0 = ps3_bswap64(raw0 & ~pm_load_raw64(running));
            const uint64_t head_mask = ~0ull >> start;
            uint64_t c = avail0 & head_mask;
            if (c != 0ull)
                return (int)pm_clz64(c);
            /* start == 0 makes ~head_mask zero, so no separate wrap test. */
            tail = avail0 & ~head_mask;
        }
        const uint64_t raw1 = pm_load_raw64(ready + 8);
        if (raw1 != 0ull) {
            const uint64_t c = ps3_bswap64(raw1 & ~pm_load_raw64(running + 8));
            if (c != 0ull)
                return 64 + (int)pm_clz64(c);
        }
        if (tail != 0ull)
            return (int)pm_clz64(tail);
        return -1;
    }

    /* Second half: tasks start..127 (MSB-first), then 0..63, then wrap. */
    const uint32_t start1    = start - 64u;
    const uint64_t raw1      = pm_load_raw64(ready + 8);
    uint64_t tail            = 0;
    if (raw1 != 0ull) {
        const uint64_t avail1 = ps3_bswap64(raw1 & ~pm_load_raw64(running + 8));
        const uint64_t head_mask = ~0ull >> start1;
        uint64_t c = avail1 & head_mask;
        if (c != 0ull)
            return 64 + (int)pm_clz64(c);
        tail = avail1 & ~head_mask;
    }
    const uint64_t raw0 = pm_load_raw64(ready);
    if (raw0 != 0ull) {
        const uint64_t c = ps3_bswap64(raw0 & ~pm_load_raw64(running));
        if (c != 0ull)
            return (int)pm_clz64(c);
    }
    if (tail != 0ull)
        return 64 + (int)pm_clz64(tail);
    return -1;
}

/* Rare path of mark_running: hooks/reservations active on the taskset header. */
static PPU_MEM_NOINLINE void pm_mark_running_slow(uint32_t taskset_ea, uint32_t taskId)
{
    uint32_t word_off = (taskId >> 5) << 2;
    uint32_t mask = 0x80000000u >> (taskId & 31u);
    uint32_t ready_ea   = taskset_ea + CSTS_READY + word_off;
    uint32_t running_ea = taskset_ea + CSTS_RUNNING + word_off;
    uint32_t last_ea    = taskset_ea + CSTS_LAST_SCHEDULED;
    vm_write32(ready_ea, vm_read32(ready_ea) & ~mask);
    vm_write32(running_ea, vm_read32(running_ea) | mask);
    /* 0x70..0x72 are unrelated header bytes; only byte 0x73 changes. */
    vm_write8(last_ea, (uint8_t)(taskId & 0xFFu));
}

/* Inline reservation probe for the taskset header; weak-symbol-absent builds
 * return 1 so the slow vm_write path handles them via spu_coh_is_reserved. */
static inline int pm_block_reserved(uint32_t guest_dst, size_t len)
{
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__)) && !defined(SPU_COHERENCY_H)
    if (len == 0) return 0;
    /* Negative is the weak-definition sentinel (no spu_coherency linked):
     * report "possibly reserved" so the caller takes the exact slow path. */
    const int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (PPU_MEM_UNLIKELY(armed <= 0))
        return armed < 0;
    /* Callers probe at most 0x74 bytes (< 128), so at most two lines. */
    const uint32_t idx  = guest_dst >> 7;
    const uint32_t last = (uint32_t)(guest_dst + (len - 1)) >> 7;
    if (PPU_MEM_UNLIKELY(((__atomic_load_n(&s_coh_bitmap[idx >> 3],
                                           __ATOMIC_RELAXED)
                           >> (idx & 7u)) & 1u) != 0u))
        return 1;
    if (last != idx &&
        PPU_MEM_UNLIKELY(((__atomic_load_n(&s_coh_bitmap[last >> 3],
                                           __ATOMIC_RELAXED)
                           >> (last & 7u)) & 1u) != 0u))
        return 1;
    return 0;
#else
    return vm_block_first_reserved(guest_dst, len, NULL);
#endif
}

/* Mark a task as the running one: clear ready, set running, record last_scheduled_task.
 * (RPCS3 moves the task ready->running on dispatch.) last_scheduled_task is the byte at
 * CSTS_LAST_SCHEDULED (0x73) = the low byte of the big-endian word at 0x70. */
void spurs_pm_mark_running(uint32_t taskset_ea, uint32_t taskId)
{
    /* All three touched bytes are in the first 0x74 bytes of the taskset.
     * On the common path (no diagnostics/reservation/coherence hook) do the
     * two RMWs and the byte store directly under one hook check. */
    if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u ||
                         pm_block_reserved(taskset_ea,
                                           CSTS_LAST_SCHEDULED + 1u))) {
        pm_mark_running_slow(taskset_ea, taskId);
        return;
    }

    uint32_t word_off = (taskId >> 5) << 2;
    uint32_t mask = 0x80000000u >> (taskId & 31u);
    uint8_t* const vb = vm_base;
    uint8_t* const ready_p   = vb + (uint32_t)(taskset_ea + CSTS_READY + word_off);
    uint8_t* const running_p = vb + (uint32_t)(taskset_ea + CSTS_RUNNING + word_off);
    /* Both RMWs operate in the raw guest byte order, so swap the task mask
     * once and reuse it for the clear and set. */
    const uint32_t raw_mask = ps3_bswap32(mask);
    uint32_t ready_raw, running_raw;
    memcpy(&ready_raw, ready_p, sizeof(ready_raw));
    memcpy(&running_raw, running_p, sizeof(running_raw));
    ready_raw &= ~raw_mask;
    running_raw |= raw_mask;
    memcpy(ready_p, &ready_raw, sizeof(ready_raw));
    memcpy(running_p, &running_raw, sizeof(running_raw));
    *(vb + (uint32_t)(taskset_ea + CSTS_LAST_SCHEDULED)) = (uint8_t)(taskId & 0xFFu);
}

/* Build the SpursTasksetContext at LS 0x2700 for the selected task, and DMA its TaskInfo
 * into LS 0x2780. ls = the SPU local store (256 KB). Returns the task ELF EA (low 3 bits
 * are flags, masked off for loading). */
uint64_t spurs_pm_build_context(uint8_t* ls, uint32_t taskset_ea, uint32_t taskId,
                                uint32_t spuNum, uint32_t dmaTagId)
{
    /* SpursTasksetContext header fields (LS-local, written big-endian like guest mem). */
    /* taskset ptr @0x27B8 (be u64), spuNum @0x27CC, dmaTagId @0x27D0, taskId @0x27D4,
     * tasksetMgmtAddr @0x2FB8, x2FC0 cleared. We write directly into ls[] big-endian. */
    #define LS_BE32(off, v) pm_store_be32(ls + (off), (uint32_t)(v))
    #define LS_BE64(off, v) pm_store_be64(ls + (off), (uint64_t)(v))

    /* Copy the CellSpursTaskset HEADER (first 0x80 bytes: the 6 bitsets, spurs@0x60,
     * args@0x68, wid@0x74, x78@0x78) from the main-memory taskset into LS 0x2700. RPCS3
     * spursTasksetStartTask reads taskset->spurs / taskset->args from LS 0x2700+0x60/0x68
     * to build the leaf's r4 = {args (d0), spurs EA (d1)}; without this the leaf gets a
     * garbage SPURS base and DMAs from a bad address. The STC fields written below sit at
     * offsets >= 0x80 (TaskInfo array region in the union view) so they don't overlap.
     * Guest memory is already big-endian like LS, so a raw byte copy is exact. */
    vm_memcpy_from(ls + STC_BASE, taskset_ea, 0x80u);

    LS_BE64(STC_TASKSET_PTR,  (uint64_t)taskset_ea);
    /* spuNum @0x27CC + dmaTagId @0x27D0 are adjacent; pair them in one store. */
    LS_BE64(STC_SPU_NUM, ((uint64_t)spuNum << 32) | (uint64_t)dmaTagId);
    LS_BE32(STC_TASK_ID,  taskId);
    LS_BE32(STC_TASKSET_MGMT_ADDR, STC_BASE);
    LS_BE64(STC_X2FC0, 0);
    /* Task-syscall path: a SPURS task reads syscallAddr from its context and branches to
     * it (e.g. to EXIT). The real kernel sets it to the PM's in-LS syscall entry (0xA70);
     * we don't have the PM resident, so we set the same address and INTERCEPT a branch to
     * it in spu_indirect_branch (spu_channels.c) to HLE the syscall. Without this the task
     * branches to 0 -> null call -> halt (image=7's NULL_POINTER cascade). kernelMgmtAddr
     * -> the SPURS kernel context (LS 0x100). */
    /* kernelMgmtAddr @0x27C0 + syscallAddr @0x27C4 are adjacent too. */
    LS_BE64(STC_KERNEL_MGMT_ADDR,
            ((uint64_t)0x100u << 32) | (uint64_t)CELL_SPURS_TASKSET_PM_SYSCALL_ADDR);

    /* SPURS KERNEL context (LS 0x100..0x1FF): the SPU task library's fast-path
     * validation reads fields the real kernel + taskset PM populate there.
     * moduleId @0x1E4 must be "TK" (stamped by the taskset PM, RPCS3
     * spursTasksetInit) -- without it every task-API wait (event flag / queue)
     * fails its context check with ERROR_STAT 0x80410909: LBP's binkspu movie
     * IO task spun forever on exactly that, so BinkWait never completed and
     * the intro never produced a frame. Also plant the spurs instance ptr
     * (@0x1C0, read from the taskset header) + spuNum/dmaTagId, which the
     * library reads next to the moduleId. */
    {
        /* Low 32 bits of the be64 spurs pointer copied at LS 0x2760..0x2767.
         * Zero the high half and place the surviving low word in one BE64
         * store (same bytes as a zero word plus a 4-byte copy). */
        pm_store_be64_low_raw32(ls + 0x1C0, ls + STC_BASE + 0x64);
        /* spuNum @0x1C8 + dmaTagId @0x1CC are adjacent. */
        LS_BE64(0x1C8, ((uint64_t)spuNum << 32) | (uint64_t)dmaTagId);
        /* The task library's fast-path check FSMs on the halfword at 0x1E8
         * (ceqh of rotqbyi(LS[0x1E0],6), select-mask bit -> word0); stamp the
         * neighboring slots too -- they are all inside the moduleId/pad area
         * the real PM owns and nothing else reads them. */
        memcpy(ls + 0x1E4, "TKTKTK", 6u);
    }

    /* DMA the selected task's TaskInfo (48 bytes) into LS 0x2780 (the kernel temp area).
     * Guest memory is already big-endian like LS, so copy the whole record verbatim;
     * the ls-pattern field is overwritten below and ELF is decoded from the copied
     * bytes for the return value. */
    uint32_t ti = spurs_taskset_taskinfo_ea(taskset_ea, taskId);
    /* Only args/ELF/context (TI_LS_PATTERN bytes) survive; the pattern field is
     * overwritten with 0xFF below, so don't DMA it in just to overwrite it. */
    vm_memcpy_from(ls + STC_TEMP_TASKINFO, ti, TI_LS_PATTERN);

    /* Force a FULL-COVERAGE ls pattern (TaskInfo +0x20, 128 bits). The real
     * taskset PM computes a precise bitmask of the 2KB LS blocks the task's
     * context occupies, and the SPU task library refuses any blocking wait
     * whose pattern doesn't cover the task's stack (error 0x8041090F). We run
     * each task in its OWN full 256KB local store (never sharing LS between
     * tasks), so every block IS the task's -- an all-ones pattern is the
     * accurate description of our execution model, not a fake. Without it a
     * wait-capable task (LBP's binkspu movie IO) spun forever and the intro
     * movie never decoded a frame. The game's own pattern reaches us mangled
     * anyway (its lsPattern EA arrives unaligned through the attribute ABI). */
    memset(ls + STC_TEMP_TASKINFO + TI_LS_PATTERN, 0xFF, 16u);

    return pm_load_be64(ls + STC_TEMP_TASKINFO + TI_ELF); /* caller masks elf & ~7 */
    #undef LS_BE32
    #undef LS_BE64
}
