/*
 * ps3recomp - counting semaphore for POSIX hosts
 *
 * <semaphore.h> is the obvious tool and the wrong one: Darwin implements
 * sem_init as a stub that fails with ENOSYS (only named semaphores work), and
 * ships no sem_timedwait at all. A mutex and a condition variable give exact
 * semantics, a real timed wait, and one code path on every host -- so the
 * Linux CI run exercises the same lines a Mac executes.
 *
 * The pthread objects live in one heap block behind a pointer, not inline.
 * Some callers embed the semaphore in a guest-visible structure of fixed size
 * (CellSync2Semaphore is 128 bytes), and Darwin's pthread_mutex_t (64 B) plus
 * pthread_cond_t (48 B) do not fit there beside the caller's own fields. The
 * handle is eight bytes everywhere; zero-initialised means "not initialised".
 *
 * Deadlines are absolute CLOCK_REALTIME, matching sem_timedwait, so a caller
 * that computed one for sem_timedwait passes it here unchanged.
 *
 * The count and waiter count are atomic. Wait/trywait decrement count with a
 * CAS without taking the mutex on the uncontended path, and post only takes
 * the mutex and signals when a sleeper is registered. The waiters++/count
 * re-check uses SEQ_CST and pairs with post's SEQ_CST count RMW before its
 * waiters load, so a post racing a waiter that has not yet slept is never
 * lost; the mutex still serialises sleepers and condition signaling.
 */
#ifndef PS3RECOMP_POSIX_SEM_H
#define PS3RECOMP_POSIX_SEM_H

#ifndef _WIN32

#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <time.h>

#if defined(__GNUC__) || defined(__clang__)
#  define PS3_SEM_COLD static __attribute__((noinline, cold, unused))
#else
#  define PS3_SEM_COLD static inline
#endif

typedef struct ps3_sem_impl {
    pthread_mutex_t m;
    pthread_cond_t  c;
    unsigned        count;
    unsigned        waiters;
} ps3_sem_impl;

typedef struct { ps3_sem_impl* p; } ps3_sem_t;

static inline int ps3_sem_init(ps3_sem_t* s, unsigned initial)
{
    ps3_sem_impl* p = (ps3_sem_impl*)calloc(1, sizeof *p);
    if (!p) { errno = ENOMEM; return -1; }
    int rc = pthread_mutex_init(&p->m, NULL);
    if (rc != 0) { free(p); errno = rc; return -1; }
    rc = pthread_cond_init(&p->c, NULL);
    if (rc != 0) { pthread_mutex_destroy(&p->m); free(p); errno = rc; return -1; }
    __atomic_store_n(&p->count, initial, __ATOMIC_RELEASE);
    s->p = p;
    return 0;
}

static inline int ps3_sem_destroy(ps3_sem_t* s)
{
    ps3_sem_impl* p = s->p;
    if (!p) return 0;
    pthread_cond_destroy(&p->c);
    pthread_mutex_destroy(&p->m);
    free(p);
    s->p = NULL;
    return 0;
}

/* Take one unit from a count value the caller already read. A RELAXED gate
 * load is enough to notice a non-zero count; the successful CAS's ACQ_REL
 * supplies the acquire for the take and publishes it. A failed attempt only
 * refreshes the guess for the retry, so no ordering is needed on that leg. */
static inline int ps3_sem_try_dec_val(ps3_sem_impl* p, unsigned c)
{
    while (c != 0u) {
        if (__atomic_compare_exchange_n(&p->count, &c, c - 1u, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
            return 1;
    }
    return 0;
}

/* Try to take one unit without blocking. */
static inline int ps3_sem_try_dec(ps3_sem_impl* p)
{
    return ps3_sem_try_dec_val(p, __atomic_load_n(&p->count, __ATOMIC_RELAXED));
}

/* Same take, but the initial load participates in the SEQ_CST waiters/count
 * handshake with ps3_sem_post. Used by sleepers after waiters++ and after
 * every condition wake/timeout. Once count is non-zero the CAS only needs
 * ACQ_REL: the waiter is already registered, so its increment is what stops
 * post from skipping the signal. */
static inline int ps3_sem_try_dec_seq(ps3_sem_impl* p)
{
    unsigned c = __atomic_load_n(&p->count, __ATOMIC_SEQ_CST);
    while (c != 0u) {
        if (__atomic_compare_exchange_n(&p->count, &c, c - 1u, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
            return 1;
    }
    return 0;
}

PS3_SEM_COLD int ps3_sem_post_slow(ps3_sem_impl* p)
{
    pthread_mutex_lock(&p->m);
    /* Re-check under the mutex: waiters can only leave (or arrive) under it,
     * and a waiter arriving now will see count > 0 without sleeping. */
    if (__atomic_load_n(&p->waiters, __ATOMIC_RELAXED) != 0u)
        pthread_cond_signal(&p->c);
    pthread_mutex_unlock(&p->m);
    int rc = 0;
    __asm__("" : "+r"(rc));     /* keep the return opaque so callers tail-call */
    return rc;
}

static inline int ps3_sem_post(ps3_sem_t* s)
{
    ps3_sem_impl* p = s->p;
    __atomic_fetch_add(&p->count, 1u, __ATOMIC_SEQ_CST);
    if (__builtin_expect(__atomic_load_n(&p->waiters, __ATOMIC_SEQ_CST) == 0u, 1))
        return 0;
    return ps3_sem_post_slow(p);
}

PS3_SEM_COLD int ps3_sem_wait_slow(ps3_sem_impl* p)
{
    pthread_mutex_lock(&p->m);
    /* A relaxed load gates the CAS: the slow path is usually entered with the
     * count already at zero, where a failing locked CAS is pure overhead. */
    unsigned c = __atomic_load_n(&p->count, __ATOMIC_RELAXED);
    if (c != 0u && ps3_sem_try_dec_val(p, c)) {
        pthread_mutex_unlock(&p->m);
        return 0;
    }
    /* Publish ourselves before the SEQ_CST count re-check so a post that does
     * not see the count stolen sees waiters != 0. */
    __atomic_fetch_add(&p->waiters, 1u, __ATOMIC_SEQ_CST);
    for (;;) {
        if (ps3_sem_try_dec_seq(p)) break;
        pthread_cond_wait(&p->c, &p->m);
    }
    __atomic_fetch_sub(&p->waiters, 1u, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&p->m);
    int rc = 0;
    __asm__("" : "+r"(rc));     /* keep the return opaque so callers tail-call */
    return rc;
}

static inline int ps3_sem_wait(ps3_sem_t* s)
{
    ps3_sem_impl* p = s->p;
    if (__builtin_expect(ps3_sem_try_dec(p), 1))
        return 0;
    return ps3_sem_wait_slow(p);
}

PS3_SEM_COLD int ps3_sem_trywait_slow(void)
{
    errno = EAGAIN;
    int rc = -1;
    __asm__("" : "+r"(rc));     /* keep the return opaque so callers tail-call */
    return rc;
}

static inline int ps3_sem_trywait(ps3_sem_t* s)
{
    ps3_sem_impl* p = s->p;
    if (__builtin_expect(ps3_sem_try_dec(p), 1))
        return 0;
    return ps3_sem_trywait_slow();
}

static inline int ps3_sem_getvalue(ps3_sem_t* s, int* value)
{
    ps3_sem_impl* p = s->p;
    *value = (int)__atomic_load_n(&p->count, __ATOMIC_ACQUIRE);
    return 0;
}

PS3_SEM_COLD int ps3_sem_timedwait_slow(ps3_sem_impl* p,
                                        const struct timespec* abs_deadline)
{
    pthread_mutex_lock(&p->m);
    /* As in wait_slow: avoid a failing locked CAS when count is still zero.
     * No waiter is published yet, so the non-SEQ_CST take is safe here. */
    unsigned c = __atomic_load_n(&p->count, __ATOMIC_RELAXED);
    if (c != 0u && ps3_sem_try_dec_val(p, c)) {
        pthread_mutex_unlock(&p->m);
        return 0;
    }
    __atomic_fetch_add(&p->waiters, 1u, __ATOMIC_SEQ_CST);
    int rc = 0;
    int ok = 0;
    for (;;) {
        /* Check count before and after the timeout return: a post that raced
         * the deadline still counts, as before. */
        if (ps3_sem_try_dec_seq(p)) { ok = 1; break; }
        if (rc != 0) break;
        rc = pthread_cond_timedwait(&p->c, &p->m, abs_deadline);
    }
    __atomic_fetch_sub(&p->waiters, 1u, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&p->m);
    if (!ok) { errno = ETIMEDOUT; return -1; }
    return 0;
}

/* Returns 0 on success, -1 with errno = ETIMEDOUT when the deadline passes. */
static inline int ps3_sem_timedwait(ps3_sem_t* s, const struct timespec* abs_deadline)
{
    ps3_sem_impl* p = s->p;
    if (__builtin_expect(ps3_sem_try_dec(p), 1))
        return 0;
    return ps3_sem_timedwait_slow(p, abs_deadline);
}

#endif /* !_WIN32 */
#endif /* PS3RECOMP_POSIX_SEM_H */
