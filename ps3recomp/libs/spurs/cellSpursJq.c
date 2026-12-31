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

/* Internal state */

typedef struct {
    /* Hot scalar block first so push/wait touch one cache line for state and
     * one for the completion ring; 64-byte alignment keeps queue slots from
     * sharing a line with one another. */
    _Alignas(64) u32 maxJobs;
    u32 jobCount;       /* number of pending (not-yet-completed) jobs */
    u32 nextJobId;
    u32 submitCount;    /* total jobs submitted over lifetime */
    u32 completeCount;  /* total jobs completed over lifetime */
    u32 completedHead;  /* next write position in the ring */
    u32 completedCount; /* valid entries in the ring (0..MAX_JOBS) */
    u32 lastCompletedId;
    u32 completedMaxId;
    int in_use;
    /*
     * Per-job completion ring: tracks the last CELL_SPURS_JQ_MAX_JOBS
     * job IDs that have completed.  Wait/TryWait check this.
     */
    u32 completedIds[CELL_SPURS_JQ_MAX_JOBS];
} JqState;

static JqState s_queues[CELL_SPURS_JQ_MAX_QUEUES];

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

/* Check whether a job ID has completed in the given queue */
static inline int jq_is_completed(const JqState* q, CellSpursJobId id)
{
    /* Job ID 0 is invalid / never assigned */
    if (id == 0) return 0;
    /* Most waits target the most recently pushed job. */
    if (id == q->lastCompletedId) return 1;
    if (q->completedCount == 0) return 0;
    /* Job IDs are assigned monotonically; anything above the high-water
     * mark has definitely never completed. */
    if (id > q->completedMaxId) return 0;

    /* Scan newest-to-oldest over the valid portion of the completion ring. */
    u32 pos = (q->completedHead - 1u) & (CELL_SPURS_JQ_MAX_JOBS - 1u);
    for (u32 n = q->completedCount; n != 0; n--) {
        if (q->completedIds[pos] == id)
            return 1;
        pos = (pos - 1u) & (CELL_SPURS_JQ_MAX_JOBS - 1u);
    }
    return 0;
}

/* Record a job as completed. Callers mark jobs complete immediately, so the
 * pending jobCount stays zero (the queue is only full for maxJobs == 0). */
static inline void jq_mark_completed(JqState* q, CellSpursJobId id)
{
    q->completedIds[q->completedHead] = id;
    q->completedHead = (q->completedHead + 1u) & (CELL_SPURS_JQ_MAX_JOBS - 1u);
    if (q->completedCount < CELL_SPURS_JQ_MAX_JOBS)
        q->completedCount++;
    q->lastCompletedId = id;
    if (id > q->completedMaxId)
        q->completedMaxId = id;
    q->completeCount++;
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

static int jq_alloc(void)
{
    for (int i = 0; i < CELL_SPURS_JQ_MAX_QUEUES; i++) {
        if (!s_queues[i].in_use) return i;
    }
    return -1;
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

    if (PPU_MEM_UNLIKELY(q->jobCount >= q->maxJobs))
        return (s32)CELL_SPURS_JQ_ERROR_QUEUE_FULL;

    u32 jobId = q->nextJobId++;
    q->submitCount++;

    if (id_ea) vm_write32((u32)(uintptr_t)id_ea, jobId);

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

    /*
     * If no jobs have ever been submitted, treat as an error —
     * nothing can complete if nothing was pushed.
     */
    if (PPU_MEM_UNLIKELY(q->submitCount == 0))
        return (s32)CELL_SPURS_JQ_ERROR_JOB_NOT_FOUND;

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

    /* No jobs submitted yet — return BUSY */
    if (PPU_MEM_UNLIKELY(q->submitCount == 0))
        return (s32)CELL_SPURS_JQ_ERROR_BUSY;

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

    vm_write32((u32)(uintptr_t)count, q->jobCount);
    return CELL_OK;
}

s32 cellSpursJobQueueSemaphoreTryAcquire(CellSpursJobQueue* jq)
{
    (void)jq;
    return CELL_OK;
}
