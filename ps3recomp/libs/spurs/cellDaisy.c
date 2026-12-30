/*
 * ps3recomp - cellDaisy HLE implementation
 *
 * SPURS Daisy Chain — lock-free FIFO queues.
 * Stub — pipes accept data and deliver it immediately (no SPU involvement).
 * Uses a simple ring buffer for each pipe.
 */

#include "cellDaisy.h"
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_write*: guest EA -> host pointer */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#if defined(_MSC_VER)
#  define DAISY_UNLIKELY(x) (x)
#  define DAISY_COLD __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#  define DAISY_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define DAISY_COLD __attribute__((noinline, cold))
#else
#  define DAISY_UNLIKELY(x) (x)
#  define DAISY_COLD
#endif

/* Internal state */

typedef struct {
    int  in_use;
    u32  direction;
    u32  entrySize;
    u32  depth;
    u32  head;     /* read index */
    u32  tail;     /* write index */
    u32  count;
    u8*  ring;     /* ring buffer */
} DaisyPipeSlot;

static DaisyPipeSlot s_pipes[CELL_DAISY_MAX_PIPES];

static inline DaisyPipeSlot* daisy_lookup(u32 slot)
{
    if (DAISY_UNLIKELY(slot >= CELL_DAISY_MAX_PIPES))
        return NULL;
    DaisyPipeSlot* p = &s_pipes[slot];
    if (DAISY_UNLIKELY(!p->in_use))
        return NULL;
    return p;
}

/* Handle fields live in big-endian guest memory. */
static inline DaisyPipeSlot* daisy_from_handle(const CellDaisyPipe* handle_ea)
{
    if (DAISY_UNLIKELY(!handle_ea))
        return NULL;
    return daisy_lookup(vm_read32((u32)(uintptr_t)handle_ea));
}

static int daisy_alloc(void)
{
    for (int i = 0; i < CELL_DAISY_MAX_PIPES; i++) {
        if (!s_pipes[i].in_use) return i;
    }
    return -1;
}

/* Diagnostics are off the queue hot path. */
static DAISY_COLD void daisy_log_create(u32 entrySize, u32 depth)
{
    printf("[cellDaisy] CreatePipe(entrySize=%u, depth=%u)\n",
           entrySize, depth);
}

static DAISY_COLD void daisy_log_destroy(u32 slot)
{
    printf("[cellDaisy] DestroyPipe(%u)\n", slot);
}

/* API */

s32 cellDaisyPipeAttributeInitialize(CellDaisyPipeAttribute* attr,
                                     u32 direction, u32 entrySize, u32 depth)
{
    CellDaisyPipeAttribute* host_attr = GUEST_PTR(attr, CellDaisyPipeAttribute*);
    if (DAISY_UNLIKELY(!host_attr)) return (s32)CELL_DAISY_ERROR_INVALID_ARGUMENT;
    if (DAISY_UNLIKELY(entrySize == 0 || depth == 0 || depth > CELL_DAISY_MAX_DEPTH))
        return (s32)CELL_DAISY_ERROR_INVALID_ARGUMENT;

    u32 attr_ea = (u32)(uintptr_t)attr;
    memset(host_attr, 0, sizeof(CellDaisyPipeAttribute));
    vm_write32(attr_ea + 0, direction);
    vm_write32(attr_ea + 4, entrySize);
    vm_write32(attr_ea + 8, depth);
    return CELL_OK;
}

s32 cellDaisyCreatePipe(void* spurs, CellDaisyPipe* pipe,
                        const CellDaisyPipeAttribute* attr,
                        void* buffer, u32 bufferSize)
{
    (void)spurs; (void)buffer; (void)bufferSize;

    u32 direction = 0, entry_size = 0, depth = 0;
    if (attr) {
        u32 attr_ea = (u32)(uintptr_t)attr;
        direction  = vm_read32(attr_ea + 0);
        entry_size = vm_read32(attr_ea + 4);
        depth      = vm_read32(attr_ea + 8);
    }
    daisy_log_create(entry_size, depth);

    if (DAISY_UNLIKELY(!pipe || !attr)) return (s32)CELL_DAISY_ERROR_INVALID_ARGUMENT;

    int slot = daisy_alloc();
    if (DAISY_UNLIKELY(slot < 0)) return (s32)CELL_DAISY_ERROR_OUT_OF_MEMORY;

    DaisyPipeSlot* p = &s_pipes[slot];
    p->in_use = 1;
    p->direction = direction;
    p->entrySize = entry_size;
    p->depth = depth;
    p->head = 0;
    p->tail = 0;
    p->count = 0;

    /* Allocate ring buffer */
    p->ring = (u8*)malloc(entry_size * depth);
    if (DAISY_UNLIKELY(!p->ring)) {
        p->in_use = 0;
        return (s32)CELL_DAISY_ERROR_OUT_OF_MEMORY;
    }
    memset(p->ring, 0, entry_size * depth);

    vm_write32((u32)(uintptr_t)pipe, (u32)slot);
    return CELL_OK;
}

s32 cellDaisyDestroyPipe(CellDaisyPipe* pipe)
{
    DaisyPipeSlot* p = daisy_from_handle(pipe);
    if (DAISY_UNLIKELY(!p)) return (s32)CELL_DAISY_ERROR_INVALID_ARGUMENT;

    u32 slot = (u32)(p - s_pipes);
    daisy_log_destroy(slot);
    free(p->ring);
    memset(p, 0, sizeof(DaisyPipeSlot));
    return CELL_OK;
}

static inline s32 daisy_push_core(CellDaisyPipe* pipe, const void* data)
{
    data = GUEST_PTR(data, const void*);
    if (DAISY_UNLIKELY(!pipe || !data))
        return (s32)CELL_DAISY_ERROR_INVALID_ARGUMENT;

    DaisyPipeSlot* p = daisy_from_handle(pipe);
    if (DAISY_UNLIKELY(!p))
        return (s32)CELL_DAISY_ERROR_INVALID_ARGUMENT;

    u32 count = p->count;
    u32 depth = p->depth;
    if (DAISY_UNLIKELY(count >= depth))
        return (s32)CELL_DAISY_ERROR_QUEUE_FULL;

    u32 entry_size = p->entrySize;
    u32 tail = p->tail;
    memcpy(p->ring + (tail * entry_size), data, entry_size);
    tail++;
    if (DAISY_UNLIKELY(tail == depth)) tail = 0;
    p->tail = tail;
    p->count = count + 1;
    return CELL_OK;
}

s32 cellDaisyPipePush(CellDaisyPipe* pipe, const void* data)
{
    return daisy_push_core(pipe, data);
}

s32 cellDaisyPipeTryPush(CellDaisyPipe* pipe, const void* data)
{
    return daisy_push_core(pipe, data);
}

static inline s32 daisy_pop_core(CellDaisyPipe* pipe, void* data)
{
    data = GUEST_PTR(data, void*);
    if (DAISY_UNLIKELY(!pipe || !data))
        return (s32)CELL_DAISY_ERROR_INVALID_ARGUMENT;

    DaisyPipeSlot* p = daisy_from_handle(pipe);
    if (DAISY_UNLIKELY(!p))
        return (s32)CELL_DAISY_ERROR_INVALID_ARGUMENT;

    u32 count = p->count;
    if (DAISY_UNLIKELY(count == 0))
        return (s32)CELL_DAISY_ERROR_QUEUE_EMPTY;

    u32 entry_size = p->entrySize;
    u32 head = p->head;
    memcpy(data, p->ring + (head * entry_size), entry_size);
    head++;
    if (DAISY_UNLIKELY(head == p->depth)) head = 0;
    p->head = head;
    p->count = count - 1;
    return CELL_OK;
}

s32 cellDaisyPipePop(CellDaisyPipe* pipe, void* data)
{
    return daisy_pop_core(pipe, data);
}

s32 cellDaisyPipeTryPop(CellDaisyPipe* pipe, void* data)
{
    return daisy_pop_core(pipe, data);
}

s32 cellDaisyPipeGetCount(CellDaisyPipe* pipe, u32* count)
{
    if (DAISY_UNLIKELY(!pipe || !count)) return (s32)CELL_DAISY_ERROR_INVALID_ARGUMENT;

    DaisyPipeSlot* p = daisy_from_handle(pipe);
    if (DAISY_UNLIKELY(!p)) return (s32)CELL_DAISY_ERROR_INVALID_ARGUMENT;

    vm_write32((u32)(uintptr_t)count, p->count);
    return CELL_OK;
}

s32 cellDaisyPipeGetFreeCount(CellDaisyPipe* pipe, u32* count)
{
    if (DAISY_UNLIKELY(!pipe || !count)) return (s32)CELL_DAISY_ERROR_INVALID_ARGUMENT;

    DaisyPipeSlot* p = daisy_from_handle(pipe);
    if (DAISY_UNLIKELY(!p)) return (s32)CELL_DAISY_ERROR_INVALID_ARGUMENT;

    vm_write32((u32)(uintptr_t)count, p->depth - p->count);
    return CELL_OK;
}
