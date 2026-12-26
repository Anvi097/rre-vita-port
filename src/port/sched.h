/*
 * Guest threads and interrupts.
 *
 * Threads: the SDK's own scheduler (SelectThread, run queues, priorities, mutexes)
 * runs as translated code. Only its two context primitives are replaced:
 *   OSSaveContext(ctx)  binds ctx to the host fiber that is running and returns 0
 *   OSLoadContext(ctx)  resumes the fiber bound to ctx, or starts a new fiber at
 *                       ctx->srr0 if none is (a thread's first run)
 * Every guest thread runs on its own host thread ("fiber"), and a baton makes
 * sure only one runs at a time, as on the single-core Gekko. A resumed fiber
 * returns from the OSLoadContext call it blocked in, inside SelectThread, which
 * has the same effect as the SDK's "OSSaveContext returned 1" path.
 *
 * Interrupts: generated code reaches a safe point (ppc_poll) every few thousand
 * function entries or loop iterations. There, if the guest has interrupts enabled,
 * due events are delivered the way the hardware would: VI retrace through
 * __OSDispatchInterrupt, alarms through the decrementer exception callback. The
 * SDK code ends both with OSLoadContext(context), which returns to the safe point.
 */
#ifndef RRE_SCHED_H
#define RRE_SCHED_H

#include <stdint.h>

#include "ppc_runtime.h"

/* Call once before running guest code; main_cpu is the boot thread's CPU state. */
void rre_sched_init(Cpu *main_cpu);

/* The CPU state of the guest thread that is running now. */
Cpu *rre_sched_cpu(void);
double rre_sched_guest_cpu(void); /* PC only: CPU seconds used by guest threads */

/* Statistics for the host's status output. */
typedef struct {
    uint64_t vi_count;        /* VI retrace interrupts delivered */
    uint64_t alarm_count;     /* decrementer exceptions delivered */
    uint32_t fibers_created;  /* guest threads started */
    uint64_t switches;        /* context switches */
    uint64_t idle_us;         /* time slept with no runnable thread */
    /* gaps between event checks (timebase ticks): interrupts, VI and audio wait for
     * the next check, so long gaps make the VI rate drop and the audio run dry */
    uint64_t gap_max, gap_late; /* longest gap; total time beyond 2 ms in gaps longer than that */
    uint32_t gap_fn;            /* function running when the longest gap ended (profiling builds) */
    uint32_t switch_max_us;     /* longest guest thread switch (host thread hand-over) */
    uint64_t switch_us;         /* total time in guest thread switches */
} RreSchedStats;
extern RreSchedStats rre_sched_stats;

/* Set while every guest thread is waiting and the host sleeps (for the profiler). */
extern volatile int rre_guest_idle;

/* Set by the host: run the thread self-test (selftest.c) when the game reaches main. */
extern int rre_selftest;

/* Sleep on a wait queue until it is woken or no other thread has anything to do. */
void rre_sched_sleep(Cpu *c, uint32_t queue, const int *still);
void rre_sched_let_others_run(Cpu *c, uint32_t queue);

#endif
