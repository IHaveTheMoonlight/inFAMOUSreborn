/* spurs_taskset.c -- build the real CellSpursTaskset shared-memory layout (Option B,
 * phase B2). These functions write the BE structures that the reimplemented PM (B3)
 * and the real lifted leaf task read. Every field/block is encoded big-endian and
 * published through the byte-swapping vm_write* / vm_memset / vm_memcpy_to
 * accessors, with direct byte-swapped stores on paths that have proven no
 * write-watch, reservation-break or SPU-coherence hook applies (see the
 * BIG-ENDIAN WARNING in spurs_taskset.h); no native struct writes. Layout
 * cross-referenced vs RPCS3 cellSpurs.h.
 *
 * Pure layout builders -- unit-tested in tests/test_spurs_taskset_main.c. cellSpurs.c
 * (the PPU create path) and the PM dispatcher call these.
 */
#include "spurs_taskset.h"
#include <stdint.h>
#include <string.h>

/* Big-endian packers using a byte-swapped native store rather than four
 * byte stores per word.  Guest memory and the host are little-endian, and
 * ps3_bswap* matches the vm_read/vm_write accessors everywhere else. */
static inline void ts_put_be32(uint8_t* p, uint32_t v)
{
    uint32_t raw = ps3_bswap32(v);
    memcpy(p, &raw, sizeof(raw));
}

static inline void ts_put_be64(uint8_t* p, uint64_t v)
{
    uint64_t raw = ps3_bswap64(v);
    memcpy(p, &raw, sizeof(raw));
}

static inline uint32_t ts_get_be32(const uint8_t* p)
{
    uint32_t raw;
    memcpy(&raw, p, sizeof(raw));
    return ps3_bswap32(raw);
}

/* Pack two host u32 values into the raw 8 bytes of a big-endian pair with one
 * 64-bit load and one swap (instead of two loads, shifts, ors and a swap).
 * Returns the host-bit value ready for a plain 8-byte memcpy store. */
static inline uint64_t ts_be32x2_raw(const uint32_t* v)
{
    uint64_t raw;
    memcpy(&raw, v, sizeof(raw));
    raw = (raw << 32) | (raw >> 32);
    return ps3_bswap64(raw);
}

/* Inline reservation probes with the weak-symbol fallback kept whole-function
 * (returning 1 routes the rare "weak bitmap absent" test build through the
 * regular vm_write path, which calls spu_coh_is_reserved). No call appears on
 * the common path, so the builders stay leaf functions with no stack frame. */
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__)) && !defined(SPU_COHERENCY_H)
static inline int ts_armed_snapshot(void)
{
    return __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
}

/* Scan 128-byte line indices [guest_dst>>7, (guest_dst+len-1)>>7].
 * Every caller passes len <= 128, so the range touches at most two lines.
 * Bitmap bits are independent bytes; a plain byte load is a relaxed
 * single-byte read on every supported target and avoids Clang's redundant
 * zero-extension of the atomic byte builtin. */
static inline int ts_probe_line(uint32_t idx, const unsigned char* bm)
{
    return (int)((bm[idx >> 3] >> (idx & 7u)) & 1u);
}

static inline int ts_range_reserved(uint32_t guest_dst, size_t len)
{
    const uint32_t idx  = guest_dst >> 7;
    const uint32_t last = (uint32_t)(guest_dst + (len - 1)) >> 7;
    if (PPU_MEM_UNLIKELY(ts_probe_line(idx, s_coh_bitmap)))
        return 1;
    if (last != idx && PPU_MEM_UNLIKELY(ts_probe_line(last, s_coh_bitmap)))
        return 1;
    return 0;
}

static inline int ts_block_reserved_armed(int armed, uint32_t guest_dst, size_t len)
{
    if (len == 0) return 0;
    /* Negative is the weak-definition sentinel: route to the exact slow path. */
    if (PPU_MEM_UNLIKELY(armed <= 0))
        return armed < 0;
    return ts_range_reserved(guest_dst, len);
}
#else
static inline int ts_armed_snapshot(void) { return 0; }
static inline int ts_block_reserved_armed(int armed, uint32_t guest_dst, size_t len)
{
    (void)armed;
    return vm_block_first_reserved(guest_dst, len, NULL);
}
#endif

/* Single-store coherence gate for the exit-handler store, matching the
 * ppu_mem_coh_maybe_ contract (including the weak-symbol sentinel route to the
 * exact slow path) with a single relaxed byte read of the bitmap. */
static PPU_FORCEINLINE int ts_coh_blocked(uint32_t addr)
{
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
    const int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (PPU_MEM_UNLIKELY(armed <= 0)) {
#if !defined(SPU_COHERENCY_H)
        if (PPU_MEM_UNLIKELY(armed < 0)) return 1;
#endif
        return 0;
    }
    const uint32_t line = addr >> 7;
    return (int)((s_coh_bitmap[line >> 3] >> (line & 7u)) & 1u);
#else
    return spu_coh_is_reserved(addr);
#endif
}

/* Cold per-store wrappers for the rare hook/reservation paths. Each keeps one
 * copy of the gated vm_write* inline body instead of duplicating it at every
 * slow-path call site, keeping the cold code compact. */
static PPU_MEM_NOINLINE void ts_gated_write32(uint32_t ea, uint32_t val)
{
    vm_write32(ea, val);
}

static PPU_MEM_NOINLINE void ts_gated_write64(uint32_t ea, uint64_t val)
{
    vm_write64(ea, val);
}

/* Three 32-byte clears: GCC lowers a single 96-byte memset to rep stosq here,
 * while 32-byte chunks stay in vector stores on both GCC and Clang. */
static inline void ts_zero_header(uint8_t* p)
{
    memset(p, 0, 0x20u);
    memset(p + 0x20, 0, 0x20u);
    memset(p + 0x40, 0, 0x20u);
}

/* Rare init path: hooks/reservations are active on either header half. */
static PPU_MEM_NOINLINE void ts_init_slow(uint32_t taskset_ea, uint32_t spurs_ea,
                                          uint64_t args, uint32_t wid, uint32_t size,
                                          uint32_t evf1, uint32_t evf2)
{
    /* Preserve per-store PPU reservation breaks / watch hooks / coherence
     * notifications on the rare diagnostic/atomic paths. */
    /* clear running/ready/pending_ready/enabled/signalled/waiting */
    if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u)) {
        for (uint32_t off = CSTS_RUNNING; off <= CSTS_WAITING; off += 0x10) {
            ts_gated_write64(taskset_ea + off + 0, 0);
            ts_gated_write64(taskset_ea + off + 8, 0);
        }
    } else {
        vm_memset(taskset_ea + CSTS_RUNNING, 0, CSTS_SPURS - CSTS_RUNNING);
    }
    ts_gated_write64(taskset_ea + CSTS_SPURS, (uint64_t)spurs_ea); /* CellSpurs* (be u64) */
    ts_gated_write64(taskset_ea + CSTS_ARGS,  args);
    ts_gated_write32(taskset_ea + CSTS_WID,   wid);
    ts_gated_write64(taskset_ea + CSTS_X78,   0);                  /* on-exit handler EA */
    ts_gated_write32(taskset_ea + CSTS_SIZE_FIELD,     size);
    ts_gated_write32(taskset_ea + CSTS_EVENT_FLAG_ID1, evf1);
    ts_gated_write32(taskset_ea + CSTS_EVENT_FLAG_ID2, evf2);
}

/* Initialize a fresh taskset: clear all task bitsets and write the header fields.
 * spurs_ea = the CellSpurs object EA; args = taskset args doubleword; wid = workload
 * id; size = taskset size; evf1/evf2 = attached event-flag ids (0 if none). */
void spurs_taskset_init(uint32_t taskset_ea, uint32_t spurs_ea, uint64_t args,
                        uint32_t wid, uint32_t size, uint32_t evf1, uint32_t evf2)
{
    /* One reservation gate covers the whole 0x00..0x7F header (bitsets plus
     * spurs/args/wid/x78) and the 0x1890..0x189F tail words. */
    int slow = ((g_ww_hi | (uint32_t)g_resv_store_active) != 0u);
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__)) && !defined(SPU_COHERENCY_H)
    if (!slow) {
        const int armed = ts_armed_snapshot();
        if (armed <= 0) slow = armed < 0;
        else slow = ts_range_reserved(taskset_ea, CSTS_X78 + 8u) ||
                    ts_range_reserved(taskset_ea + CSTS_SIZE_FIELD, 0x10u);
    }
#else
    if (!slow)
        slow = vm_block_first_reserved(taskset_ea, CSTS_X78 + 8u, NULL) ||
               vm_block_first_reserved(taskset_ea + CSTS_SIZE_FIELD, 0x10u, NULL);
#endif
    if (PPU_MEM_UNLIKELY(slow)) {
        ts_init_slow(taskset_ea, spurs_ea, args, wid, size, evf1, evf2);
        return;
    }

    /* Common path: no hooks are active, so publish the header fields with
     * direct big-endian stores (0x70..0x73 stay untouched, as before). Hold
     * the translated header pointer so the stores need no reloads. */
    uint8_t* const p = vm_base + (uint32_t)taskset_ea;
    ts_zero_header(p);
    ts_put_be64(p + CSTS_SPURS, (uint64_t)spurs_ea);
    ts_put_be64(p + CSTS_ARGS,  args);
    ts_put_be32(p + CSTS_WID,   wid);
    ts_put_be64(p + CSTS_X78,   0);
    ts_put_be32(p + CSTS_SIZE_FIELD, size);
    /* Event-flag IDs 1/2 are adjacent; write them as one big-endian u64. */
    ts_put_be64(p + CSTS_EVENT_FLAG_ID1,
                ((uint64_t)evf1 << 32) | (uint64_t)evf2);
}

/* Rare path of add_task: the TaskInfo record was written on the fast path but
 * the ready/enabled words' line is reserved. Only those two RMWs go through
 * vm_write* so the TaskInfo isn't rewritten. */
static PPU_MEM_NOINLINE void ts_add_task_bitset_slow(uint32_t enabled_ea,
                                                     uint32_t ready_ea, uint32_t mask)
{
    ts_gated_write32(enabled_ea, vm_read32(enabled_ea) | mask);
    ts_gated_write32(ready_ea,   vm_read32(ready_ea)   | mask);
}

/* Rare path of add_task: hooks/reservations active on the TaskInfo record.
 * Does the whole registration through vm_write*. */
static PPU_MEM_NOINLINE void ts_add_task_slow(uint32_t taskset_ea, uint32_t taskId,
                                              uint64_t elf_ea, uint64_t context,
                                              const uint32_t arg[4],
                                              const uint32_t ls_pattern[4])
{
    uint32_t ti = spurs_taskset_taskinfo_ea(taskset_ea, taskId);
    if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u)) {
        /* Preserve per-store PPU reservation breaks / watch hooks on the rare
         * diagnostic/atomic paths. */
        for (int i = 0; i < 4; i++)
            ts_gated_write32(ti + TI_ARGS + i * 4, arg ? arg[i] : 0);
        ts_gated_write64(ti + TI_ELF, elf_ea);
        ts_gated_write64(ti + TI_CONTEXT, context);
        for (int i = 0; i < 4; i++)
            ts_gated_write32(ti + TI_LS_PATTERN + i * 4,
                             ls_pattern ? ls_pattern[i] : 0);
    } else {
        /* Reserved line: keep the single coherent block-copy side effects. */
        uint8_t buf[TI_SIZE];
        if (arg) {
            for (int i = 0; i < 4; i++)
                ts_put_be32(buf + TI_ARGS + i * 4, arg[i]);
        } else {
            memset(buf + TI_ARGS, 0, 16u);
        }
        ts_put_be64(buf + TI_ELF, elf_ea);
        ts_put_be64(buf + TI_CONTEXT, context);
        if (ls_pattern) {
            for (int i = 0; i < 4; i++)
                ts_put_be32(buf + TI_LS_PATTERN + i * 4, ls_pattern[i]);
        } else {
            memset(buf + TI_LS_PATTERN, 0, 16u);
        }
        vm_memcpy_to(ti, buf, TI_SIZE);
    }

    uint32_t word_off = (taskId >> 5) << 2;
    uint32_t mask = 0x80000000u >> (taskId & 31u);
    uint32_t enabled_ea = taskset_ea + CSTS_ENABLED + word_off;
    uint32_t ready_ea   = taskset_ea + CSTS_READY   + word_off;
    ts_gated_write32(enabled_ea, vm_read32(enabled_ea) | mask);
    ts_gated_write32(ready_ea,   vm_read32(ready_ea)   | mask);
}

/* Register a task: write task_info[taskId] (args/elf/context/ls_pattern) and mark the
 * task enabled + ready so the PM's SELECT_TASK picks it. arg/ls_pattern may be NULL. */
void spurs_taskset_add_task(uint32_t taskset_ea, uint32_t taskId, uint64_t elf_ea,
                            uint64_t context, const uint32_t arg[4],
                            const uint32_t ls_pattern[4])
{
    uint32_t ti = spurs_taskset_taskinfo_ea(taskset_ea, taskId);
    /* Snapshot hook and reservation gates once so both the TaskInfo and bitset
     * stores use the same direct-store decision. */
    const int hooks = ((g_ww_hi | (uint32_t)g_resv_store_active) != 0u);
    const int armed = ts_armed_snapshot();

    if (PPU_MEM_UNLIKELY(hooks ||
                         ts_block_reserved_armed(armed, ti, TI_SIZE))) {
        ts_add_task_slow(taskset_ea, taskId, elf_ea, context, arg, ls_pattern);
        return;
    }

    /* Common path: write the 48-byte TaskInfo directly in big-endian form
     * without staging through a stack buffer. Adjacent u32 pairs become
     * one byte-swapped u64 store (6 stores instead of 12); the arg and
     * ls-pattern pairs load/shuffle as u64 too. */
    uint8_t* const vb = vm_base;
    uint8_t* const ti_p = vb + (uint32_t)ti;
    uint64_t a0 = 0, a1 = 0;
    if (arg) {
        a0 = ts_be32x2_raw(arg);
        a1 = ts_be32x2_raw(arg + 2);
    }
    memcpy(ti_p + TI_ARGS,     &a0, 8u);
    memcpy(ti_p + TI_ARGS + 8, &a1, 8u);
    ts_put_be64(ti_p + TI_ELF,      elf_ea);
    ts_put_be64(ti_p + TI_CONTEXT,  context);
    uint64_t p0 = 0, p1 = 0;
    if (ls_pattern) {
        p0 = ts_be32x2_raw(ls_pattern);
        p1 = ts_be32x2_raw(ls_pattern + 2);
    }
    memcpy(ti_p + TI_LS_PATTERN,     &p0, 8u);
    memcpy(ti_p + TI_LS_PATTERN + 8, &p1, 8u);

    uint32_t word_off = (taskId >> 5) << 2;
    uint32_t mask = 0x80000000u >> (taskId & 31u);
    uint32_t ready_ea = taskset_ea + CSTS_READY + word_off;
    /* ready/enabled words are 0x20 bytes apart in the same taskset line; probe
     * the whole interval once under the already-snapshotted armed gate. */
    if (PPU_MEM_UNLIKELY(ts_block_reserved_armed(
            armed, ready_ea, CSTS_ENABLED - CSTS_READY + 4u))) {
        ts_add_task_bitset_slow(taskset_ea + CSTS_ENABLED + word_off,
                                ready_ea, mask);
        return;
    }
    uint8_t* const enabled_p = vb + (uint32_t)(taskset_ea + CSTS_ENABLED + word_off);
    uint8_t* const ready_p   = vb + ready_ea;
    ts_put_be32(enabled_p, ts_get_be32(enabled_p) | mask);
    ts_put_be32(ready_p,   ts_get_be32(ready_p)   | mask);
}

/* Set the taskset's on-task-exit handler EA (CellSpursTaskset.x78). */
void spurs_taskset_set_exit_handler(uint32_t taskset_ea, uint64_t handler_ea)
{
    const uint32_t ea = taskset_ea + CSTS_X78;
    if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u ||
                         ts_coh_blocked(ea))) {
        vm_write64_slow_(ea, handler_ea);
        return;
    }
    uint64_t raw = ps3_bswap64(handler_ea);
    memcpy(vm_base + ea, &raw, sizeof(raw));
}
