/*
 * ps3recomp - cellSpursJq HLE implementation
 *
 * SPURS Job Queue — manages job submission and tracking.
 * Jobs are accepted and immediately marked as complete (no SPU execution).
 * This satisfies games that check for job completion but don't depend
 * on SPU side effects.
 */

#include "cellSpursJq.h"
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_write*: guest EA -> host pointer */
#include <stdio.h>
#include <string.h>
#if defined(_MSC_VER) && !defined(__clang__)
#  include <intrin.h>
#endif

/* Internal state */

typedef struct {
    /* The whole queue fits in one cache line: push and wait touch only this
     * state, and 128-byte alignment keeps queue slots off each other's lines
     * on both 64-byte (x86-64) and 128-byte (ARM64/Apple) cache lines.
     * Completion tracking is a monotonic window instead of a 1 KB ring:
     * job IDs are assigned 1,2,3,... and every pushed job completes
     * immediately, so completedMaxId also equals the total number of jobs
     * completed and the retained window size is min(completedMaxId, MAX_JOBS).
     * The next ID and high-water mark stay adjacent in the same 8-byte word. */
    _Alignas(128) u32 maxJobs;
    u32 in_use;         /* flag read by every lookup */
    u32 nextJobId;
    u32 completedMaxId; /* highest job ID completed */
} JqState;

static JqState s_queues[CELL_SPURS_JQ_MAX_QUEUES];
static u32 s_queues_used;

/* Resolve a queue slot to its state, or NULL when invalid. */
static inline JqState* jq_lookup_slot(u32 slot)
{
    if (PPU_MEM_UNLIKELY(slot >= CELL_SPURS_JQ_MAX_QUEUES)) return NULL;
    JqState* q = &s_queues[slot];
    if (PPU_MEM_UNLIKELY(!q->in_use)) return NULL;
    return q;
}

/* Queue slot for callers that don't need the per-slot state (or only read a
 * late field): validate against the queue-used bitmap instead of touching the
 * slot's cache line, leaving the lookup to a bit test. */
static inline int jq_slot_used(u32 slot)
{
    return slot < CELL_SPURS_JQ_MAX_QUEUES &&
           ((s_queues_used >> slot) & 1u) != 0u;
}

/* Resolve a non-null guest queue-handle pointer to its state. */
static inline JqState* jq_lookup_guest_nonnull(const void* guest_jq)
{
    const u32* jq = (const u32*)(vm_base + (u32)(uintptr_t)guest_jq);
    return jq_lookup_slot(*jq);
}

/* Resolve a guest queue-handle pointer to its state, or NULL when invalid. */
static inline JqState* jq_lookup_guest(const void* guest_jq)
{
    if (PPU_MEM_UNLIKELY(!guest_jq)) return NULL;
    return jq_lookup_guest_nonnull(guest_jq);
}

static inline JqState* jq_lookup_guest_nonnull_used(const void* guest_jq)
{
    const u32 slot = *(const u32*)(vm_base + (u32)(uintptr_t)guest_jq);
    if (PPU_MEM_UNLIKELY(!jq_slot_used(slot))) return NULL;
    return &s_queues[slot];
}

/* Check whether a job ID has completed in the given queue. The retained
 * completion window matches the old ring's eviction behavior exactly, but
 * answers in O(1) with no scan. */
static inline int jq_is_completed(const JqState* q, CellSpursJobId id)
{
    /* With every pushed job completing immediately, the retained IDs are
     * 1..min(completedMaxId, MAX_JOBS). Both bounds fold into unsigned
     * distance checks: dist < completedMaxId rejects id 0 (dist == maxId)
     * and ids above the high-water mark (wrapped dist), while dist < MAX_JOBS
     * enforces the 256-entry window. */
    const u32 max_id = q->completedMaxId;
    const u32 dist = max_id - id;
    const u32 limit = max_id < CELL_SPURS_JQ_MAX_JOBS ? max_id : CELL_SPURS_JQ_MAX_JOBS;
    return dist < limit;
}

/* Record a job as completed. Callers mark jobs complete immediately with
 * strictly increasing IDs, so the new ID is always the high-water mark. */
static inline void jq_mark_completed(JqState* q, CellSpursJobId id)
{
    q->completedMaxId = id;
}

/* Publish both adjacent state words (nextJobId, completedMaxId) as one
 * 8-byte store on the un-gated push path. */
static inline void jq_advance_and_complete(JqState* q, CellSpursJobId id)
{
    const u32 next = id + 1u;
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    const uint64_t pair = ((uint64_t)next << 32) | (uint64_t)id;
#else
    const uint64_t pair = ((uint64_t)id << 32) | (uint64_t)next;
#endif
    memcpy(&q->nextJobId, &pair, sizeof(pair));
}

/* Inline coherence gate for guest stores, matching ppu_mem_coh_maybe_ but
 * reading the one-byte bitmap word directly: the bitmap is updated with
 * atomic byte writes and a single byte load has relaxed semantics on every
 * supported target, and this avoids Clang's redundant zero-extension of
 * __atomic_load_n. The weak-sentinel arm still routes to the exact slow path. */
static PPU_FORCEINLINE int jq_coh_blocked(u32 addr)
{
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
    const int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (PPU_MEM_UNLIKELY(armed <= 0)) {
#if !defined(SPU_COHERENCY_H)
        if (PPU_MEM_UNLIKELY(armed < 0)) return 1;
#endif
        return 0;
    }
    const u32 line = addr >> 7;
    return (int)((s_coh_bitmap[line >> 3] >> (line & 7u)) & 1u);
#else
    return spu_coh_is_reserved(addr);
#endif
}

/* Cold create/destroy diagnostics outlined from the hot paths. */
static PPU_MEM_NOINLINE void jq_trace_create(void)
{
    printf("[cellSpursJq] CreateJobQueue()\n");
}

static PPU_MEM_NOINLINE void jq_trace_destroy(u32 slot)
{
    printf("[cellSpursJq] DestroyJobQueue(%u)\n", slot);
}

/* Cold destroy tail: print the diagnostic, clear the slot, and return OK so
 * the entry point validates without a stack frame and tail-calls this. */
static PPU_MEM_NOINLINE s32 jq_destroy_commit(u32 slot)
{
    jq_trace_destroy(slot);
    s_queues[slot].in_use = 0;
    s_queues_used &= ~(1u << slot);
    return CELL_OK;
}

static inline int jq_ctz32(u32 v)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(v);
#elif defined(_MSC_VER)
    unsigned long idx;
    _BitScanForward(&idx, v);
    return (int)idx;
#else
    int n = 0;
    while ((v & 1u) == 0u) { v >>= 1; n++; }
    return n;
#endif
}

static int jq_alloc(void)
{
    u32 free_mask = ~s_queues_used & ((1u << CELL_SPURS_JQ_MAX_QUEUES) - 1u);
    if (PPU_MEM_UNLIKELY(free_mask == 0u)) return -1;
    return jq_ctz32(free_mask);
}

/* API */

s32 cellSpursJobQueueAttributeInitialize(CellSpursJobQueueAttribute* attr)
{
    attr = GUEST_PTR(attr, CellSpursJobQueueAttribute*);
    if (PPU_MEM_UNLIKELY(!attr)) return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;

    memset(attr, 0, sizeof(*attr));
    attr->maxJobs = 64;
    attr->maxGrab = 1;
    /* Default priority: normal on all SPUs */
    memset(attr->priorities, CELL_SPURS_JQ_PRIORITY_NORMAL, sizeof(attr->priorities));

    return CELL_OK;
}

s32 cellSpursJobQueueAttributeSetMaxGrab(CellSpursJobQueueAttribute* attr, u32 maxGrab)
{
    attr = GUEST_PTR(attr, CellSpursJobQueueAttribute*);
    if (PPU_MEM_UNLIKELY(!attr)) return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;
    attr->maxGrab = maxGrab;
    return CELL_OK;
}

s32 cellSpursCreateJobQueue(void* spurs, CellSpursJobQueue* jq,
                            const CellSpursJobQueueAttribute* attr,
                            void* buffer, u32 bufferSize)
{
    attr = GUEST_PTR(attr, const CellSpursJobQueueAttribute*);
    jq = GUEST_PTR(jq, CellSpursJobQueue*);
    (void)spurs; (void)buffer; (void)bufferSize;
    jq_trace_create();

    if (PPU_MEM_UNLIKELY(!jq || !attr)) return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;

    int slot = jq_alloc();
    if (PPU_MEM_UNLIKELY(slot < 0)) return (s32)CELL_SPURS_JQ_ERROR_OUT_OF_MEMORY;

    /* Every live field is written below; the struct padding is never read,
     * so skip the full cache-line memset on creation. */
    JqState* q = &s_queues[slot];
    q->maxJobs = attr->maxJobs;
    q->in_use = 1;
    q->nextJobId = 1;
    q->completedMaxId = 0;
    s_queues_used |= 1u << (u32)slot;

    *jq = (u32)slot;
    return CELL_OK;
}

s32 cellSpursDestroyJobQueue(CellSpursJobQueue* jq)
{
    if (PPU_MEM_UNLIKELY(!jq)) return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;

    u32 slot = *(const u32*)(vm_base + (u32)(uintptr_t)jq);
    if (PPU_MEM_UNLIKELY(!jq_slot_used(slot)))
        return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;

    return jq_destroy_commit(slot);
}

/* Rare id-store path: a hook/reservation/coherence gate is active. Finish the
 * whole push here and tail-return so the common path needs no stack frame. */
static PPU_MEM_NOINLINE s32 jq_push_id_slow(JqState* q, u32 id_ea, CellSpursJobId jobId)
{
    vm_write32(id_ea, jobId);
    jq_mark_completed(q, jobId);
    return CELL_OK;
}

/* Rare zero-store path for GetCount, kept out of line for the same reason. */
static PPU_MEM_NOINLINE void jq_count_slow(u32 count_ea)
{
    vm_write32(count_ea, 0u);
}

/* Push core for a resolved queue. id_ea is a guest EA written by hand (NULL
 * skips the store); the caller owns the handle translation so Push/PushJob
 * and the port path share this body without duplicate null checks. */
static inline s32 jq_push_state(JqState* q, const void* job,
                                u32 jobSize, u32 tag, u32* id_ea)
{
    (void)job; (void)jobSize; (void)tag;

    /* Pending count is always zero (the job completes immediately); a queue
     * with maxJobs == 0 is the only full case. */
    if (PPU_MEM_UNLIKELY(q->maxJobs == 0u))
        return (s32)CELL_SPURS_JQ_ERROR_QUEUE_FULL;

    const u32 jobId = q->nextJobId;
    u32 ea = (u32)(uintptr_t)id_ea;
    if (id_ea) {
        if (PPU_MEM_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                             jq_coh_blocked(ea))) {
            /* Preserve the slow path's increment-before-store ordering. */
            q->nextJobId = jobId + 1u;
            return jq_push_id_slow(q, ea, jobId);
        }
        uint32_t raw = ps3_bswap32(jobId);
        memcpy(vm_base + ea, &raw, sizeof(raw));
    }

    /*
     * Job is immediately "complete" since we don't execute SPU code,
     * but we now record completion so Wait/TryWait can track it.
     */
    jq_advance_and_complete(q, jobId);

    return CELL_OK;
}

s32 cellSpursJobQueuePush(CellSpursJobQueue* jq, const void* job,
                          u32 jobSize, u32 tag, CellSpursJobId* id)
{
    JqState* q = jq_lookup_guest(jq);
    if (PPU_MEM_UNLIKELY(!q))
        return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;
    return jq_push_state(q, job, jobSize, tag, id);
}

s32 cellSpursJobQueuePushJob(CellSpursJobQueue* jq, const CellSpursJob256* job,
                             u32 tag, CellSpursJobId* id)
{
    JqState* q = jq_lookup_guest(jq);
    if (PPU_MEM_UNLIKELY(!q))
        return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;
    return jq_push_state(q, job, (u32)sizeof(CellSpursJob256), tag, id);
}

s32 cellSpursJobQueuePort2Create(CellSpursJobQueue* jq, CellSpursJobQueuePort* port)
{
    port = GUEST_PTR(port, CellSpursJobQueuePort*);
    jq = GUEST_PTR(jq, CellSpursJobQueue*);
    if (PPU_MEM_UNLIKELY(!jq || !port)) return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;
    *port = *jq; /* Port is just a reference to the queue */
    return CELL_OK;
}

s32 cellSpursJobQueuePort2Destroy(CellSpursJobQueuePort* port)
{
    (void)port;
    return CELL_OK;
}

s32 cellSpursJobQueuePort2PushSync(CellSpursJobQueuePort* port,
                                   const void* job, u32 jobSize,
                                   u32 tag, CellSpursJobId* id)
{
    if (PPU_MEM_UNLIKELY(!port)) return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;
    JqState* q = jq_lookup_guest_nonnull(port);
    if (PPU_MEM_UNLIKELY(!q)) return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;
    return jq_push_state(q, job, jobSize, tag, id);
}

s32 cellSpursJobQueueSendSignal(CellSpursJobQueue* jq, CellSpursJobId id)
{
    (void)jq; (void)id;
    /* No-op: jobs are already complete */
    return CELL_OK;
}

s32 cellSpursJobQueueWait(CellSpursJobQueue* jq, CellSpursJobId id)
{
    const JqState* q = jq_lookup_guest(jq);
    if (PPU_MEM_UNLIKELY(!q))
        return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;

    /* No jobs submitted (or an unknown id) — same error in both cases. */
    if (PPU_MEM_UNLIKELY(!jq_is_completed(q, id)))
        return (s32)CELL_SPURS_JQ_ERROR_JOB_NOT_FOUND;

    return CELL_OK;
}

s32 cellSpursJobQueueTryWait(CellSpursJobQueue* jq, CellSpursJobId id)
{
    const JqState* q = jq_lookup_guest(jq);
    if (PPU_MEM_UNLIKELY(!q))
        return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;

    /* No jobs submitted (or an unknown id) — return BUSY in both cases. */
    if (PPU_MEM_UNLIKELY(!jq_is_completed(q, id)))
        return (s32)CELL_SPURS_JQ_ERROR_BUSY;

    return CELL_OK;
}

s32 cellSpursJobQueueGetCount(CellSpursJobQueue* jq, u32* count)
{
    if (PPU_MEM_UNLIKELY(!jq || !count)) return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;
    const JqState* q = jq_lookup_guest_nonnull_used(jq);
    if (PPU_MEM_UNLIKELY(!q)) return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;

    const u32 ea = (u32)(uintptr_t)count;
    if (PPU_MEM_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                         jq_coh_blocked(ea))) {
        jq_count_slow(ea);
        return CELL_OK;
    }
    const u32 zero = 0u;
    memcpy(vm_base + ea, &zero, sizeof(zero));
    return CELL_OK;
}

s32 cellSpursJobQueueSemaphoreTryAcquire(CellSpursJobQueue* jq)
{
    (void)jq;
    return CELL_OK;
}
