/*
 * Vertices filled in by another core.
 *
 * The GPU thread decodes the game's commands in order and that can't be split, but most
 * of the vertices of a race come from the vertex cache (gx_fifo.c): the cars' go through
 * the kernel (gx_vec_run_kept) and the scenery's are copied, from memory that stays as it
 * is into a place in the batch that is already reserved. Those are jobs here: the GPU
 * thread notes what to do, with its own copy of the matrices and lights, and goes on; a
 * helper (the Vita: core 2, below the mixer's priority) does it. On the Vita the batch is in
 * the graphics chip's memory (gx_gl.c), and a draw is handed to sceGxm before its vertices
 * are there: the chip reads them once the scene has ended, and gx_jobs_drain comes before
 * that (vita/chip_vita.c). A batch that couldn't be put there is copied, also by a job.
 *
 * Jobs are taken in order, by the helper or by the GPU thread when it has to wait for
 * them. The mixer often stops the helper in the middle of a job, for 2 ms (run 105: 110
 * times a second); the GPU thread then does that job again instead of waiting. Doing a job
 * twice, even at the same time, is harmless: each byte is only ever written with its final
 * value. But the helper may still be writing it afterwards, so memory a job reads or
 * writes is given a new use only once the helper has left it (gx_jobs_settle).
 * Only the GPU thread adds jobs and waits.
 *
 * RRE_JOBS=0: everything on the GPU thread. RRE_JOB_CHECK=1 (PC): each job is also done at
 * once, the helper is held up now and then in the middle of one, and the results are
 * compared right before the batch is drawn.
 */
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../hle.h"
#include "gx.h"

#define RING 256 /* power of two */
#define AWAKE_US 3000 /* the helper looks for work this long before it sleeps: a picture's
                       * jobs come with gaps, and waking it takes a call to the system */
#define REDO_US 40    /* a job of the helper's not finished after this is done again */
#define LONG_US 1000  /* a job that takes longer was interrupted (the mixer) */
#define TB_US(n) ((uint64_t)(n) * 81 / 2)

int gx_jobs_on = 1;
GxJobStats gx_job_stats;

static GxJob *ring;
static uint32_t head, claim;   /* jobs added; jobs taken */
static uint32_t done[RING];    /* a slot's last finished job + 1 */
static uint32_t settled;       /* GPU thread: every job before this one is finished */
static uint32_t helper_left;   /* the helper has finished its jobs before this one */
static uint32_t redone;        /* GPU thread: the last job done again + 1; 0: none, or the helper has left it */
static int started, check, sleeping;
static pthread_mutex_t mx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;

static inline void relax(void)
{
#ifdef __arm__
    __asm__ volatile("yield");
#endif
}

static int is_done(uint32_t j)
{
    return (int32_t)(__atomic_load_n(&done[j % RING], __ATOMIC_ACQUIRE) - (j + 1)) >= 0;
}

/* For the helper: a job the GPU thread has taken */
static void wait_one(uint32_t j)
{
    for (int n = 0; !is_done(j); n++) {
        relax();
        if (n > 20000) /* the other thread isn't running */
            usleep(50), n = 0;
    }
}

static void fill(const GxJob *j, uint8_t *d, uint16_t *ix)
{
    if (j->kind == GX_JOB_KEPT) {
        gx_vec_run_kept(&j->vec, j->src, j->nv, d, j->entry);
    } else {
        const size_t st = (size_t)j->stride;
        const uint8_t *v = j->src;
        const int block = (int)(1024 / st);
        /* by way of the stack: the batch is in memory that isn't cached, and the entry
         * there never passes through another value */
        for (int i = 0; i < j->nv; i += block, d += (size_t)block * st, v += (size_t)block * st) {
            uint8_t t[1024] __attribute__((aligned(16)));
            const int n = j->nv - i < block ? j->nv - i : block;
            memcpy(t, v, (size_t)n * st);
            uint8_t *e = t + GX_PACKED_ENTRY;
            if (j->one_slot)
                for (int k = 0; k < n; k++, e += st)
                    *e = (uint8_t)j->entry;
            else
                for (int k = 0; k < n; k++, e += st)
                    *e = j->entries[e[GX_PACKED_SLOT - GX_PACKED_ENTRY] & 63];
            memcpy(d, t, (size_t)n * st);
        }
    }
    const uint16_t b = (uint16_t)j->base, *idx = j->idx;
    for (int i = 0; i < j->ni; i += 256) {
        uint16_t t[256];
        const int n = j->ni - i < 256 ? j->ni - i : 256;
        for (int k = 0; k < n; k++)
            t[k] = (uint16_t)(b + idx[i + k]);
        memcpy(ix + i, t, (size_t)n * 2);
    }
}

static void finish(uint32_t j);
static void run(const GxJob *j, uint32_t n, uint64_t *blocked, int helper)
{
    if (j->kind == GX_JOB_COPY) {
        const uint64_t t0 = ppc_timebase();
        for (uint32_t k = j->first; k != n; k++)
            if (helper)
                wait_one(k);
            else
                finish(k);
        *blocked = ppc_timebase() - t0;
        memcpy(j->d, j->src, j->bytes);
        memcpy(j->ix, j->idx, (size_t)j->ni * 2);
    } else {
        fill(j, j->d, j->ix);
    }
#ifdef __arm__
    __asm__ volatile("dsb" : : : "memory"); /* the reader is the graphics chip */
#endif
}

/* GPU thread: job j, which one of the two has taken, is finished when this returns */
static void finish(uint32_t j)
{
    const uint64_t t0 = ppc_timebase();
    while (!is_done(j)) {
        if (ppc_timebase() - t0 < TB_US(REDO_US)) {
            relax();
            continue;
        }
        uint64_t blocked = 0;
        redone = j + 1; /* the helper holds one job at a time, and later ones later */
        run(&ring[j % RING], j, &blocked, 0);
        __atomic_store_n(&done[j % RING], j + 1, __ATOMIC_RELEASE);
        gx_job_stats.redone++;
    }
}

/* Takes and does the next job, if there is one */
static int take(int helper)
{
    uint32_t c = __atomic_load_n(&claim, __ATOMIC_ACQUIRE);
    do {
        if (c == __atomic_load_n(&head, __ATOMIC_SEQ_CST))
            return 0;
    } while (!__atomic_compare_exchange_n(&claim, &c, c + 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE));
    if (helper && check && c % 7 == 0) {
        const GxJob *j = &ring[c % RING];
        if (j->kind != GX_JOB_COPY && c % 2)
            fill(j, j->d, j->ix); /* so that the one after the pause is written late */
        usleep(100 + c % 5 * 150);
    }
    const uint64_t t0 = ppc_timebase();
    uint64_t blocked = 0;
    const int kind = ring[c % RING].kind; /* the slot may be used again once it is done */
    run(&ring[c % RING], c, &blocked, helper);
    __atomic_store_n(&done[c % RING], c + 1, __ATOMIC_RELEASE);
    if (helper)
        __atomic_store_n(&helper_left, c + 1, __ATOMIC_RELEASE);
    const uint64_t t = ppc_timebase() - t0 - blocked;
    if (helper) {
        gx_job_stats.helped++;
        gx_job_stats.jobs[kind]++;
        gx_job_stats.blocked += blocked;
        if (t > TB_US(LONG_US))
            gx_job_stats.cut++, gx_job_stats.cut_ticks += t;
        else
            gx_job_stats.ticks[kind] += t;
    } else {
        gx_job_stats.own++;
        gx_job_stats.own_blocked += blocked;
    }
    return 1;
}

static void *helper_main(void *arg)
{
    (void)arg;
    rre_host_thread_start(RRE_THREAD_HELPER_CORE2);
    uint64_t t0 = ppc_timebase();
    for (;;) {
        if (take(1)) {
            t0 = ppc_timebase();
            continue;
        }
        if (ppc_timebase() - t0 < TB_US(AWAKE_US)) {
            relax();
            continue;
        }
        pthread_mutex_lock(&mx);
        __atomic_store_n(&sleeping, 1, __ATOMIC_SEQ_CST);
        if (__atomic_load_n(&claim, __ATOMIC_SEQ_CST) == __atomic_load_n(&head, __ATOMIC_SEQ_CST))
            gx_job_stats.sleeps++, pthread_cond_wait(&cv, &mx);
        __atomic_store_n(&sleeping, 0, __ATOMIC_SEQ_CST);
        pthread_mutex_unlock(&mx);
        t0 = ppc_timebase();
    }
    return NULL;
}

static int start(void)
{
    started = 1;
    const char *e = getenv("RRE_JOBS"), *k = getenv("RRE_JOB_CHECK");
    if (e && *e == '0')
        gx_jobs_on = 0;
#ifndef __vita__
    check = k && *k == '1';
#else
    (void)k;
#endif
    if (!gx_jobs_on)
        return 0;
    pthread_t t;
    pthread_attr_t a;
    ring = calloc(RING, sizeof *ring);
    pthread_attr_init(&a);
    pthread_attr_setstacksize(&a, 64 * 1024);
    pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
    if (!ring || pthread_create(&t, &a, helper_main, NULL) != 0) {
        rre_log("gx: no helper for the vertices\n");
        gx_jobs_on = 0;
    }
    pthread_attr_destroy(&a);
    return gx_jobs_on;
}

static void leave(uint32_t until);
GxJob *gx_job_new(int kind)
{
    if (!started)
        start();
    if (!gx_jobs_on)
        return NULL;
    if (head - settled >= RING) /* the slot is the oldest job's */
        gx_jobs_wait(head - RING + 1, GX_WAIT_FULL);
    if (redone && head - (redone - 1) >= RING) /* it is the one the helper is still in */
        leave(head);
    GxJob *j = &ring[head % RING];
    j->kind = kind;
    if (check)
        free(j->ref);
    j->ref = NULL;
    return j;
}

void gx_job_add(GxJob *j)
{
    if (check && j->kind != GX_JOB_COPY) {
        const size_t vb = (size_t)j->nv * (size_t)j->stride;
        uint8_t *r = malloc(vb + (size_t)j->ni * 2 + 64);
        if (r)
            fill(j, r, (uint16_t *)(void *)(r + vb)); /* the stride is a multiple of 4 */
        j->ref = r;
    }
    __atomic_store_n(&head, head + 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&sleeping, __ATOMIC_SEQ_CST)) {
        pthread_mutex_lock(&mx);
        pthread_cond_signal(&cv);
        pthread_mutex_unlock(&mx);
    }
}

uint32_t gx_jobs_added(void) { return head; }

/* The helper isn't in a job before `until` that was done again: its memory can be reused */
static void leave(uint32_t until)
{
    if (!redone)
        return;
    if ((int32_t)(__atomic_load_n(&helper_left, __ATOMIC_ACQUIRE) - redone) < 0) {
        if ((int32_t)(until - redone) < 0)
            return; /* it is a later one */
        const uint64_t t0 = ppc_timebase();
        for (int n = 0; (int32_t)(__atomic_load_n(&helper_left, __ATOMIC_ACQUIRE) - redone) < 0; n++) {
            relax();
            if (n > 20000)
                usleep(50), n = 0;
        }
        gx_job_stats.leave_ticks += ppc_timebase() - t0;
    }
    redone = 0;
}

/* Every job before `until` is finished when this returns; unless why is GX_WAIT_ALL, the
 * helper has also left them */
void gx_jobs_wait(uint32_t until, int why)
{
    if ((int32_t)(until - settled) <= 0) {
        if (why != GX_WAIT_ALL)
            leave(until);
        return;
    }
    uint64_t t0 = ppc_timebase();
    while ((int32_t)(until - __atomic_load_n(&claim, __ATOMIC_ACQUIRE)) > 0 && take(0))
        ;
    uint64_t t1 = ppc_timebase();
    for (; settled != until; settled++)
        finish(settled);
    gx_job_stats.own_ticks += t1 - t0;
    const uint64_t t2 = ppc_timebase();
    gx_job_stats.wait_ticks += t2 - t1;
    gx_job_stats.why[why] += t2 - t0;
    if (why != GX_WAIT_ALL)
        leave(until);
}

void gx_jobs_drain(void) { gx_jobs_wait(head, GX_WAIT_ALL); }

/* As gx_jobs_drain; and what the jobs read and wrote can be reused or freed */
void gx_jobs_settle(void)
{
    gx_jobs_drain();
    leave(head);
}

/* RRE_JOB_CHECK: the jobs from `first` on, all finished, against what was worked out at once */
void gx_jobs_verify(uint32_t first)
{
    static unsigned long long checked, differ;
    if (head - first > RING)
        first = head - RING;
    for (; first != head; first++) {
        const GxJob *j = &ring[first % RING];
        const size_t vb = (size_t)j->nv * (size_t)j->stride;
        if (j->kind == GX_JOB_COPY || !j->ref)
            continue;
        if ((memcmp(j->ref, j->d, vb) || memcmp(j->ref + vb, j->ix, (size_t)j->ni * 2)) && differ++ < 10)
            rre_log("job-check: job %u (kind %d, %d vertices) differs\n", (unsigned)first, j->kind, j->nv);
        if (++checked % 100000 == 0)
            rre_log("job-check: %llu jobs, %llu differ; the helper did %llu, %llu were done again\n", checked, differ,
                    (unsigned long long)gx_job_stats.helped, (unsigned long long)gx_job_stats.redone);
    }
}
