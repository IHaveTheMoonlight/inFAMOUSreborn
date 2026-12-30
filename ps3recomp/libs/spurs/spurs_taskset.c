/* spurs_taskset.c -- build the real CellSpursTaskset shared-memory layout (Option B,
 * phase B2). These functions write the BE structures that the reimplemented PM (B3)
 * and the real lifted leaf task read. Every field/block is encoded big-endian and
 * published through the byte-swapping vm_write* / vm_memset / vm_memcpy_to
 * accessors (see the BIG-ENDIAN WARNING in spurs_taskset.h); no native struct
 * writes. Layout cross-referenced vs RPCS3 cellSpurs.h.
 *
 * Pure layout builders -- unit-tested in tests/test_spurs_taskset_main.c. cellSpurs.c
 * (the PPU create path) and the PM dispatcher call these.
 */
#include "spurs_taskset.h"
#include <stdint.h>
#include <string.h>

static inline void ts_put_be32(uint8_t* p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static inline void ts_put_be64(uint8_t* p, uint64_t v)
{
    ts_put_be32(p, (uint32_t)(v >> 32));
    ts_put_be32(p + 4, (uint32_t)v);
}

/* Initialize a fresh taskset: clear all task bitsets and write the header fields.
 * spurs_ea = the CellSpurs object EA; args = taskset args doubleword; wid = workload
 * id; size = taskset size; evf1/evf2 = attached event-flag ids (0 if none). */
void spurs_taskset_init(uint32_t taskset_ea, uint32_t spurs_ea, uint64_t args,
                        uint32_t wid, uint32_t size, uint32_t evf1, uint32_t evf2)
{
    /* clear running/ready/pending_ready/enabled/signalled/waiting (each 16 bytes) */
    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0 || g_ww_hi != 0u)) {
        /* Preserve per-store PPU reservation breaks / watch hooks on the rare
         * diagnostic/atomic paths. */
        for (uint32_t off = CSTS_RUNNING; off <= CSTS_WAITING; off += 0x10) {
            vm_write64(taskset_ea + off + 0, 0);
            vm_write64(taskset_ea + off + 8, 0);
        }
    } else {
        vm_memset(taskset_ea + CSTS_RUNNING, 0, CSTS_SPURS - CSTS_RUNNING);
    }
    vm_write64(taskset_ea + CSTS_SPURS, (uint64_t)spurs_ea); /* CellSpurs* (be u64) */
    vm_write64(taskset_ea + CSTS_ARGS,  args);
    vm_write32(taskset_ea + CSTS_WID,   wid);
    vm_write64(taskset_ea + CSTS_X78,   0);                  /* on-exit handler EA */
    vm_write32(taskset_ea + CSTS_SIZE_FIELD,     size);
    vm_write32(taskset_ea + CSTS_EVENT_FLAG_ID1, evf1);
    vm_write32(taskset_ea + CSTS_EVENT_FLAG_ID2, evf2);
}

/* Register a task: write task_info[taskId] (args/elf/context/ls_pattern) and mark the
 * task enabled + ready so the PM's SELECT_TASK picks it. arg/ls_pattern may be NULL. */
void spurs_taskset_add_task(uint32_t taskset_ea, uint32_t taskId, uint64_t elf_ea,
                            uint64_t context, const uint32_t arg[4],
                            const uint32_t ls_pattern[4])
{
    uint32_t ti = spurs_taskset_taskinfo_ea(taskset_ea, taskId);

    if (PPU_MEM_UNLIKELY(g_resv_store_active > 0 || g_ww_hi != 0u)) {
        /* Preserve per-store PPU reservation breaks / watch hooks on the rare
         * diagnostic/atomic paths. */
        for (int i = 0; i < 4; i++) vm_write32(ti + TI_ARGS + i * 4, arg ? arg[i] : 0);
        vm_write64(ti + TI_ELF, elf_ea);
        vm_write64(ti + TI_CONTEXT, context);
        for (int i = 0; i < 4; i++)
            vm_write32(ti + TI_LS_PATTERN + i * 4, ls_pattern ? ls_pattern[i] : 0);
    } else {
        /* Assemble the 48-byte TaskInfo as big-endian bytes and publish it in
         * one coherent block copy rather than 12 separate RMW/write calls. */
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
    vm_write32(enabled_ea, vm_read32(enabled_ea) | mask);
    vm_write32(ready_ea,   vm_read32(ready_ea)   | mask);
}

/* Set the taskset's on-task-exit handler EA (CellSpursTaskset.x78). */
void spurs_taskset_set_exit_handler(uint32_t taskset_ea, uint64_t handler_ea)
{
    vm_write64(taskset_ea + CSTS_X78, handler_ea);
}
