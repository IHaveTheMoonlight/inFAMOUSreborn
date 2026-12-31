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
     * state, and 64-byte alignment keeps queue slots off each other's lines.
     * Completion tracking is a monotonic window instead of a 1 KB ring:
     * job IDs are assigned 1,2,3,... and every pushed job completes
     * immediately, so the remembered IDs are always the contiguous range
     * [completedMaxId - completedCount + 1, completedMaxId]. */
    _Alignas(64) u32 maxJobs;
    u32 nextJobId;
    u32 completedCount; /* retained completion window size (0..MAX_JOBS) */
    u32 completedMaxId; /* highest job ID completed */
    int in_use;
} JqState;

static JqState s_queues[CELL_SPURS_JQ_MAX_QUEUES];
static u32 s_queues_used;

/* Resolve a host queue-handle pointer to its state, or NULL when invalid. */
static inline JqState* jq_lookup_host(const u32* jq)
{
    if (PPU_MEM_UNLIKELY(!jq)) return NULL;
    u32 slot = *jq;
    if (PPU_MEM_UNLIKELY(slot >= CELL_SPURS_JQ_MAX_QUEUES)) return NULL;
    JqState* q = &s_queues[slot];
    if (PPU_MEM_UNLIKELY(!q->in_use)) return NULL;
    return q;
}

/* Check whether a job ID has completed in the given queue. The retained
 * completion window matches the old ring's eviction behavior exactly, but
 * answers in O(1) with no scan. */
static inline int jq_is_completed(const JqState* q, CellSpursJobId id)
{
    /* Job ID 0 is invalid / never assigned. */
    if (id == 0) return 0;
    /* Anything above the high-water mark has never completed. */
    if (id > q->completedMaxId) return 0;
    /* Contiguous retained range: window size 0 means nothing is retained. */
    return (q->completedMaxId - id) < q->completedCount;
}

/* Record a job as completed. Callers mark jobs complete immediately, so the
 * pending count stays zero (the queue is only full for maxJobs == 0). */
static inline void jq_mark_completed(JqState* q, CellSpursJobId id)
{
    /* Saturating increment to MAX_JOBS, branchless. */
    q->completedCount += (q->completedCount < CELL_SPURS_JQ_MAX_JOBS);
    if (id > q->completedMaxId)
        q->completedMaxId = id;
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

    JqState* q = &s_queues[slot];
    memset(q, 0, sizeof(*q));
    q->in_use = 1;
    q->maxJobs = attr->maxJobs;
    q->nextJobId = 1;
    s_queues_used |= 1u << (u32)slot;

    *jq = (u32)slot;
    return CELL_OK;
}

s32 cellSpursDestroyJobQueue(CellSpursJobQueue* jq)
{
    jq = GUEST_PTR(jq, CellSpursJobQueue*);
    if (PPU_MEM_UNLIKELY(!jq)) return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;

    u32 slot = *jq;
    if (PPU_MEM_UNLIKELY(slot >= CELL_SPURS_JQ_MAX_QUEUES || !s_queues[slot].in_use))
        return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;

    jq_trace_destroy(slot);
    s_queues[slot].in_use = 0;
    s_queues_used &= ~(1u << slot);
    return CELL_OK;
}

/* Rare id-store path: a hook/reservation/coherence gate is active. Finish the
 * whole push here and tail-return so the common path needs no stack frame. */
static PPU_MEM_NOINLINE s32 jq_push_id_slow(JqState* q, u32 id_ea, CellSpursJobId jobId)
{
    vm_write32(id_ea, jobId);
    jq_mark_completed(q, jobId);
    return CELL_OK;
}

/* Host-pointer core. cellSpursJobQueuePort2PushSync reads the queue id out of
 * the port into a LOCAL and pushes with its address, so it cannot go through
 * the entry point -- that translates its argument as a guest EA and would
 * resolve a host stack address to a nonsense queue slot. Same shape as
 * cellHttpUtil's escape core. */
static inline s32 jq_push_host(const u32* jq, const void* job,
                               u32 jobSize, u32 tag, u32* id_ea)
{
    (void)job; (void)jobSize; (void)tag;

    JqState* q = jq_lookup_host(jq);
    if (PPU_MEM_UNLIKELY(!q))
        return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;

    /* Pending count is always zero (the job completes immediately); a queue
     * with maxJobs == 0 is the only full case. */
    if (PPU_MEM_UNLIKELY(q->maxJobs == 0u))
        return (s32)CELL_SPURS_JQ_ERROR_QUEUE_FULL;

    u32 jobId = q->nextJobId++;

    if (id_ea) {
        u32 ea = (u32)(uintptr_t)id_ea;
        if (PPU_MEM_UNLIKELY(g_ww_hi != 0u || g_resv_store_active > 0 ||
                             ppu_mem_coh_maybe_(ea)))
            return jq_push_id_slow(q, ea, jobId);
        uint32_t raw = ps3_bswap32(jobId);
        memcpy(vm_ptr8(ea), &raw, sizeof(raw));
    }

    /*
     * Job is immediately "complete" since we don't execute SPU code,
     * but we now record completion so Wait/TryWait can track it.
     */
    jq_mark_completed(q, jobId);

    return CELL_OK;
}

s32 cellSpursJobQueuePush(CellSpursJobQueue* jq, const void* job,
                          u32 jobSize, u32 tag, CellSpursJobId* id)
{
    return jq_push_host(GUEST_PTR(jq, const u32*), job, jobSize, tag, id);
}

s32 cellSpursJobQueuePushJob(CellSpursJobQueue* jq, const CellSpursJob256* job,
                             u32 tag, CellSpursJobId* id)
{
    return jq_push_host(GUEST_PTR(jq, const u32*), job,
                        (u32)sizeof(CellSpursJob256), tag, id);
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
    port = GUEST_PTR(port, CellSpursJobQueuePort*);
    if (PPU_MEM_UNLIKELY(!port)) return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;
    CellSpursJobQueue jq = *port;
    return jq_push_host((const u32*)&jq, job, jobSize, tag, id);
}

s32 cellSpursJobQueueSendSignal(CellSpursJobQueue* jq, CellSpursJobId id)
{
    (void)jq; (void)id;
    /* No-op: jobs are already complete */
    return CELL_OK;
}

s32 cellSpursJobQueueWait(CellSpursJobQueue* jq, CellSpursJobId id)
{
    jq = GUEST_PTR(jq, CellSpursJobQueue*);
    const JqState* q = jq_lookup_host(jq);
    if (PPU_MEM_UNLIKELY(!q))
        return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;

    /* No jobs submitted (or an unknown id) — same error in both cases. */
    if (PPU_MEM_UNLIKELY(!jq_is_completed(q, id)))
        return (s32)CELL_SPURS_JQ_ERROR_JOB_NOT_FOUND;

    return CELL_OK;
}

s32 cellSpursJobQueueTryWait(CellSpursJobQueue* jq, CellSpursJobId id)
{
    jq = GUEST_PTR(jq, CellSpursJobQueue*);
    const JqState* q = jq_lookup_host(jq);
    if (PPU_MEM_UNLIKELY(!q))
        return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;

    /* No jobs submitted (or an unknown id) — return BUSY in both cases. */
    if (PPU_MEM_UNLIKELY(!jq_is_completed(q, id)))
        return (s32)CELL_SPURS_JQ_ERROR_BUSY;

    return CELL_OK;
}

s32 cellSpursJobQueueGetCount(CellSpursJobQueue* jq, u32* count)
{
    jq = GUEST_PTR(jq, CellSpursJobQueue*);
    if (PPU_MEM_UNLIKELY(!jq || !count)) return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;

    const JqState* q = jq_lookup_host(jq);
    if (PPU_MEM_UNLIKELY(!q)) return (s32)CELL_SPURS_JQ_ERROR_INVALID_ARGUMENT;

    vm_write32((u32)(uintptr_t)count, 0u);
    return CELL_OK;
}

s32 cellSpursJobQueueSemaphoreTryAcquire(CellSpursJobQueue* jq)
{
    (void)jq;
    return CELL_OK;
}
