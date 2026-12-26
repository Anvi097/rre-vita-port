/* Guest threads on host fibers, and interrupt delivery at safe points. See sched.h. */
#include "sched.h"

#include <pthread.h>
#include <setjmp.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "audio.h"
#include "dvd.h"
#include "hle.h"

#ifndef RRE_FIBER_STACK
#ifdef __vita__
#define RRE_FIBER_STACK (1u << 20) /* thread stacks come out of the little RAM vitaGL leaves */
#else
#define RRE_FIBER_STACK (4u << 20)
#endif
#endif
#define POLL_EVERY 2000  /* safe points between event checks */
#define MAX_FIBERS 64

/* Low-memory OS globals */
#define OS_CURRENT_CONTEXT 0x800000D4u
#define OS_CURRENT_THREAD  0x800000E4u
/* OSContext layout */
#define CTX_CR    0x080u
#define CTX_LR    0x084u
#define CTX_CTR   0x088u
#define CTX_XER   0x08Cu
#define CTX_FPR   0x090u
#define CTX_FPSCR 0x194u
#define CTX_SRR0  0x198u
#define CTX_SRR1  0x19Cu
#define CTX_MODE  0x1A0u
#define CTX_GQR   0x1A4u
#define CTX_PSF   0x1C8u
/* Hardware registers */
#define PI_INTSR  0xCC003000u
#define PI_INT_VI 0x00000100u
#define VI_DI0    0xCC002030u

#define MSR_EE 0x8000u
#define TB_HZ  40500000ull
#define VI_PERIOD (TB_HZ * 1001 / 60000) /* NTSC: 59.94 Hz */

typedef struct Fiber {
    Cpu             cpu;        /* register state (unused by the main fiber, see cpup) */
    Cpu            *cpup;       /* the state this fiber's guest code runs on */
    pthread_t       thread;
    pthread_cond_t  cv;
    int             run, dead;
    uint32_t        ctx;        /* guest OSContext this fiber resumes as (0 = none) */
    uint32_t        entry, exit_lr;
    /* innermost exception being delivered on this fiber */
    jmp_buf        *exc_jmp;
    uint32_t        exc_ctx;
#ifdef REC_PROFILE
    int32_t         prof_depth; /* its profiler call chain while it doesn't run */
    uint32_t        prof_stack[REC_PROF_DEPTH];
#endif
} Fiber;

/* The profiler's shadow call stack (ppc_runtime.h) belongs to the running fiber */
static void prof_save(Fiber *f)
{
#ifdef REC_PROFILE
    int32_t d = rec_prof_depth;
    f->prof_depth = d;
    for (int32_t i = 0; i < d && i < REC_PROF_DEPTH; i++)
        f->prof_stack[i] = rec_prof_stack[i];
#else
    (void)f;
#endif
}

static void prof_restore(Fiber *f)
{
#ifdef REC_PROFILE
    int32_t d = f->prof_depth;
    for (int32_t i = 0; i < d && i < REC_PROF_DEPTH; i++)
        rec_prof_stack[i] = f->prof_stack[i];
    rec_prof_depth = d;
    rec_cur_fn = d == 0 ? 0u : rec_prof_stack[(d < REC_PROF_DEPTH ? d : REC_PROF_DEPTH) - 1];
#else
    (void)f;
#endif
}

RreSchedStats rre_sched_stats;
volatile int rre_guest_idle;
volatile const char *rre_host_wait;

static pthread_mutex_t big_lock = PTHREAD_MUTEX_INITIALIZER;
static Fiber           main_fiber;
static Fiber          *cur;
static Fiber          *fibers[MAX_FIBERS];

static uint64_t vi_next, dec_at;
static int      dec_armed, threads_seen;
static uint32_t pending_pi; /* PI_INTSR bits waiting for delivery (atomic: the GPU thread raises some) */
static uint64_t switch_t0;  /* when the running fiber asked for a switch (under big_lock) */
static pthread_cond_t idle_cv = PTHREAD_COND_INITIALIZER; /* wakes an idle guest early */

/* Any host thread may call this. */
void rre_raise_pi(uint32_t bits)
{
    __atomic_fetch_or(&pending_pi, bits, __ATOMIC_SEQ_CST);
    ppc_poll_budget = 0; /* deliver at the next safe point */
    pthread_cond_signal(&idle_cv);
}

Cpu *rre_sched_cpu(void) { return cur->cpup; }

#ifndef __vita__
static double dead_cpu_s; /* CPU time of guest threads that have exited */

/* CPU seconds used by guest threads (PC): for measuring the translated code. */
double rre_sched_guest_cpu(void)
{
    double s = dead_cpu_s; /* no lock: the caller may hold the baton; a stats read may race */
    for (int i = 0; i < MAX_FIBERS; i++) {
        clockid_t cid;
        struct timespec ts;
        if (fibers[i] && pthread_getcpuclockid(fibers[i]->thread, &cid) == 0 && clock_gettime(cid, &ts) == 0)
            s += (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
    }
    return s;
}
#endif

void rre_sched_init(Cpu *main_cpu)
{
    main_fiber.cpup = main_cpu;
    pthread_mutex_lock(&big_lock); /* guest code always runs holding the baton */
    pthread_cond_init(&main_fiber.cv, NULL);
    main_fiber.thread = pthread_self();
    cur = &main_fiber;
    fibers[0] = &main_fiber;
    vi_next = ppc_timebase() + VI_PERIOD;
    ppc_poll_budget = POLL_EVERY;
}

/* ---------------------------------------------------------------- fibers */

static Fiber *fiber_for_ctx(uint32_t ctx)
{
    for (int i = 0; i < MAX_FIBERS; i++)
        if (fibers[i] && fibers[i]->ctx == ctx)
            return fibers[i];
    return NULL;
}

/* Block the calling fiber until it is resumed. Called with big_lock held. */
static void fiber_wait(Fiber *self)
{
    while (!self->run)
        pthread_cond_wait(&self->cv, &big_lock);
    self->run = 0;
    if (self->dead) {
#ifndef __vita__
        struct timespec ts;
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
        dead_cpu_s += (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
#endif
        pthread_cond_destroy(&self->cv);
        free(self);
        pthread_mutex_unlock(&big_lock);
        pthread_exit(NULL);
    }
    cur = self;
    prof_restore(self);
    rre_host_wait = NULL;
    if (switch_t0) { /* time from the switch request until this host thread runs */
        uint64_t us = (ppc_timebase() - switch_t0) * 1000000 / TB_HZ;
        switch_t0 = 0;
        rre_sched_stats.switch_us += us;
        if (us > rre_sched_stats.switch_max_us)
            rre_sched_stats.switch_max_us = (uint32_t)us;
    }
}

static void fiber_switch(Fiber *to)
{
    Fiber *self = cur;
    rre_sched_stats.switches++;
    prof_save(self);
    switch_t0 = ppc_timebase();
    rre_host_wait = "guest thread switch";
    to->run = 1;
    pthread_cond_signal(&to->cv);
    fiber_wait(self);
}

static void fiber_kill(Fiber *f)
{
    if (f == cur || f == &main_fiber)
        return;
    for (int i = 0; i < MAX_FIBERS; i++)
        if (fibers[i] == f)
            fibers[i] = NULL;
    f->ctx = 0;
    f->dead = 1;
    f->run = 1;
    pthread_cond_signal(&f->cv);
}

static void *fiber_main(void *arg)
{
    Fiber *f = arg;
    rre_host_thread_start(RRE_THREAD_GUEST);
    pthread_mutex_lock(&big_lock);
    fiber_wait(f);
    Cpu *c = &f->cpu;
    ppc_call(c, f->entry);      /* the thread function */
    ppc_call(c, f->exit_lr);    /* its return lands in OSExitThread(r3); that never returns */
    rre_log("sched: thread fiber %08X returned from OSExitThread\n", f->ctx);
    abort();
}

/* Load a guest OSContext into a CPU state (a new thread's initial registers). */
static void cpu_from_ctx(Cpu *c, uint32_t ctx)
{
    memset(c, 0, sizeof *c);
    for (int i = 0; i < 32; i++) {
        c->r[i] = RD32(ctx + 4 * i);
        c->f[i].u = RD64(ctx + CTX_FPR + 8 * i);
        uint64_t p = RD64(ctx + CTX_PSF + 8 * i);
        memcpy(&c->ps1[i], &p, 8);
    }
    SETCR(c, RD32(ctx + CTX_CR), 0xFF);
    c->lr = RD32(ctx + CTX_LR);
    c->ctr = RD32(ctx + CTX_CTR);
    uint32_t xer = RD32(ctx + CTX_XER);
    c->xer_so = (xer >> 31) & 1;
    c->xer_ca = (xer >> 29) & 1;
    c->fpscr = RD32(ctx + CTX_FPSCR);
    c->msr = RD32(ctx + CTX_SRR1);
    for (int i = 0; i < 8; i++)
        c->gqr[i] = RD32(ctx + CTX_GQR + 4 * i);
}

static Fiber *fiber_start(uint32_t ctx)
{
    Fiber *f = calloc(1, sizeof *f);
    int slot = -1;
    for (int i = 0; i < MAX_FIBERS && slot < 0; i++)
        if (!fibers[i])
            slot = i;
    if (!f || slot < 0) {
        rre_log("sched: out of fibers\n");
        abort();
    }
    cpu_from_ctx(&f->cpu, ctx);
    f->cpup = &f->cpu;
    f->ctx = ctx;
    f->entry = RD32(ctx + CTX_SRR0);
    f->exit_lr = f->cpu.lr;
    pthread_cond_init(&f->cv, NULL);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, RRE_FIBER_STACK);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    int err = pthread_create(&f->thread, &attr, fiber_main, f);
    if (err != 0) {
        rre_log("sched: pthread_create failed (error %d) for guest thread %u\n", err, (unsigned)slot);
        abort();
    }
    pthread_attr_destroy(&attr);
    fibers[slot] = f;
    rre_sched_stats.fibers_created++;
    /* the context is the first member of OSThread, so ctx is also the thread's address */
    rre_log("sched: thread %08X starts at %08X (stack %08X)\n", ctx, f->entry, f->cpu.r[1]);
    return f;
}

/* u32 OSSaveContext(OSContext *ctx): 0 now; a later OSLoadContext(ctx) resumes this fiber. */
HLE(OSSaveContext)
{
    uint32_t ctx = c->r[3];
    Fiber *old = fiber_for_ctx(ctx);
    if (old && old != cur)
        fiber_kill(old); /* a stale fiber from a thread whose struct was reused */
    cur->ctx = ctx;
    c->r[3] = 0;
}

/* void OSLoadContext(OSContext *ctx) */
HLE(OSLoadContext)
{
    uint32_t ctx = c->r[3];
    if (cur->exc_jmp && ctx == cur->exc_ctx)
        longjmp(*cur->exc_jmp, 1); /* return from the exception being delivered */
    Fiber *f = fiber_for_ctx(ctx);
    if (f == cur)
        return; /* switching to ourselves: carry on */
    if (!f)
        f = fiber_start(ctx);
    fiber_switch(f);
    /* resumed: OSLoadContext(our ctx) was called by another fiber */
}

/* void OSInitContext(OSContext *ctx, u32 pc, u32 sp): also retires any fiber still bound to ctx. */
HLE(OSInitContext)
{
    uint32_t ctx = c->r[3];
    Fiber *old = fiber_for_ctx(ctx);
    if (old)
        fiber_kill(old);
    WR32(ctx + CTX_SRR0, c->r[4]);
    WR32(ctx + 4 * 1, c->r[5]);
    WR32(ctx + CTX_SRR1, 0x9032u); /* EE | ME | IR | DR | RI | FP */
    WR32(ctx + CTX_CR, 0);
    WR32(ctx + CTX_XER, 0);
    WR32(ctx + 4 * 2, c->r[2]);
    WR32(ctx + 4 * 13, c->r[13]);
    for (int i = 3; i < 32; i++)
        if (i != 13)
            WR32(ctx + 4 * (uint32_t)i, 0);
    for (int i = 0; i < 8; i++)
        WR32(ctx + CTX_GQR + 4 * (uint32_t)i, 0);
    c->r[3] = ctx;
    REC_FN_OSClearContext(c); /* tail call in the original */
}

#ifdef REC_TRACE
/* Debug: log the first sleeps on each wait queue, with the caller. */
HLE(OSSleepThread)
{
    static uint32_t logged[64];
    static int n_logged;
    uint32_t q = c->r[3];
    int known = 0;
    for (int i = 0; i < n_logged; i++)
        known |= logged[i] == q;
    if (!known && n_logged < 64) {
        logged[n_logged++] = q;
        rre_log("sched: thread %08X sleeps on queue %08X (called from %08X)\n", RD32(OS_CURRENT_THREAD), q, c->lr);
    }
    HLE_ORIG(OSSleepThread)(c);
}
#endif

/* ---------------------------------------------------------------- events */

/* void PPCMtdec(u32): arm the decrementer (counts down at the timebase rate). */
HLE(PPCMtdec)
{
    dec_at = ppc_timebase() + (uint64_t)(int64_t)(int32_t)c->r[3];
    dec_armed = 1;
}

/* Run an SDK exception handler on the current fiber, as if the hardware took the
 * exception at this safe point, and restore the interrupted state afterwards. */
static void deliver(Cpu *c, uint32_t handler, uint32_t exception)
{
    uint32_t ctx = RD32(OS_CURRENT_CONTEXT);
    if (!ctx)
        return;
    Cpu saved; /* on this fiber's host stack: deliveries on other fibers don't share it */
    jmp_buf jb, *prev_jmp = cur->exc_jmp;
    uint32_t prev_ctx = cur->exc_ctx;
    Fiber *self = cur;
    memcpy(&saved, c, sizeof *c);
#ifdef REC_PROFILE
    int32_t prof_depth = rec_prof_depth; /* longjmp skips the handler's frames' cleanups */
#endif
    self->exc_jmp = &jb;
    self->exc_ctx = ctx;
    if (!setjmp(jb)) {
        c->msr &= ~MSR_EE;
        c->r[1] = (c->r[1] - 0x400) & ~0xFu;
        c->r[3] = exception;
        c->r[4] = ctx;
        c->lr = 0;
        ppc_call(c, handler);
        rre_log("sched: exception handler %08X returned without OSLoadContext\n", handler);
    }
    self->exc_jmp = prev_jmp;
    self->exc_ctx = prev_ctx;
    memcpy(c, &saved, sizeof *c);
#ifdef REC_PROFILE
    rec_prof_depth = prof_depth;
    rec_cur_fn = prof_depth == 0 ? 0u : rec_prof_stack[(prof_depth < REC_PROF_DEPTH ? prof_depth : REC_PROF_DEPTH) - 1];
#endif
}

static uint64_t last_poll; /* when the last event check ended */

/* Sleeps the current thread until every other thread has run out of work, or `queue` is
 * woken as usual if that comes first. Only for a caller that sleeps with a reason to
 * carry on early (the end of a race pass, hle_race.c). */
#define OS_RUN_QUEUE_BITS 0x8062BAC0u /* a bit per priority with a thread ready to run */
static uint32_t idle_wake; /* the wait queue to wake once nothing else can run (0: none) */
void rre_sched_let_others_run(Cpu *c, uint32_t queue)
{
    uint32_t lr = c->lr, ee = c->msr & MSR_EE;
    c->msr &= ~MSR_EE;
    idle_wake = queue;
    c->r[3] = queue;
    REC_FN_OSSleepThread(c);
    idle_wake = 0;
    c->msr |= ee;
    c->lr = lr;
}

/* OSSleepThread, unless *still is 0 by now (what the caller sleeps for has come) */
void rre_sched_sleep(Cpu *c, uint32_t queue, const int *still)
{
    uint32_t lr = c->lr, ee = c->msr & MSR_EE;
    c->msr &= ~MSR_EE;
    if (*still) {
        c->r[3] = queue;
        REC_FN_OSSleepThread(c);
    }
    c->msr |= ee;
    c->lr = lr;
}

static void wake_from_idle(Cpu *c)
{
    Cpu saved; /* the idle loop's registers, as for an interrupt */
    uint32_t q = idle_wake, resched = c->r[13] - 0x5E38u; /* the SDK's Reschedule count */
    memcpy(&saved, c, sizeof *c);
    idle_wake = 0;
    c->msr &= ~MSR_EE;
    c->r[1] = (c->r[1] - 0x400) & ~0xFu;
    c->r[3] = q;
    WR32(resched, RD32(resched) + 1); /* the idle loop picks the thread itself */
    REC_FN_OSWakeupThread(c);
    WR32(resched, RD32(resched) - 1);
    memcpy(c, &saved, sizeof *c);
}

int rre_sched_poll_due(void) { return last_poll && ppc_timebase() - last_poll > TB_HZ / 500; }

static void note_gap(uint64_t now)
{
    if (!last_poll)
        return;
    uint64_t gap = now - last_poll;
    if (gap > rre_sched_stats.gap_max) {
        rre_sched_stats.gap_max = gap;
#ifdef REC_PROFILE
        rre_sched_stats.gap_fn = rec_cur_fn;
#endif
    }
    if (gap > TB_HZ / 500)
        rre_sched_stats.gap_late += gap - TB_HZ / 500;
}

void ppc_poll(Cpu *c)
{
    if (c == &rre_sound_cpu) { /* the sound driver on the mixer's thread: an interrupt handler */
        ppc_poll_budget = 64; /* the check is the game's thread's: let it have it soon */
        return;
    }
    ppc_poll_budget = POLL_EVERY;
    if (rre_gx_out_len)
        rre_gx_submit();
    uint64_t now = ppc_timebase();
    note_gap(now);
    last_poll = now;
    if (RD32(OS_CURRENT_THREAD))
        threads_seen = 1;
    if (!(c->msr & MSR_EE))
        return;

    if (dec_armed && now >= dec_at) {
        dec_armed = 0;
        rre_sched_stats.alarm_count++;
        deliver(c, REC_ADDR_DecrementerExceptionCallback, 8);
    }
    if (now >= vi_next) {
        vi_next += VI_PERIOD;
        if (now > vi_next + 4 * VI_PERIOD)
            vi_next = now + VI_PERIOD; /* fell behind (debugger, slow host): don't replay */
        rre_sched_stats.vi_count++;
        WR16(VI_DI0, RD16(VI_DI0) | 0x8000); /* display interrupt 0 fired */
        pending_pi |= PI_INT_VI;
    }
    /* a background colour conversion takes ~10 ms; past 40 ms, finish it here so
     * it never writes into memory the game has since given to something else */
    if (__atomic_load_n(&rre_movie_yuv_pending, __ATOMIC_ACQUIRE) && now - rre_movie_yuv_t0 > TB_HZ / 25)
        rre_movie_yuv_quiesce();
    rre_dvd_poll(); /* a started DI command completes now and raises its interrupt */
    rre_audio_poll(now);
    /* external interrupts, one source per dispatch (the SDK handles one per exception) */
    uint32_t pend;
    while ((pend = __atomic_load_n(&pending_pi, __ATOMIC_SEQ_CST)) && (c->msr & MSR_EE)) {
        uint32_t bit = pend & -pend;
        __atomic_fetch_and(&pending_pi, ~bit, __ATOMIC_SEQ_CST);
        WR32(PI_INTSR, bit);
        deliver(c, REC_ADDR___OSDispatchInterrupt, 4);
        WR32(PI_INTSR, 0);
    }

    /* Idle: no thread runnable (SelectThread spins with interrupts on). Sleep until the next event. */
    if (idle_wake && threads_seen && !RD32(OS_CURRENT_THREAD) && !RD32(OS_RUN_QUEUE_BITS)) {
        wake_from_idle(c);
    } else if (threads_seen && !RD32(OS_CURRENT_THREAD)) {
        now = ppc_timebase();
        uint64_t next = vi_next;
        if (dec_armed && dec_at < next)
            next = dec_at;
        uint64_t ai = rre_audio_next_event();
        if (ai && ai < next)
            next = ai;
        if (next > now && !__atomic_load_n(&pending_pi, __ATOMIC_SEQ_CST)) {
            uint64_t us = (next - now) * 1000000 / TB_HZ;
            if (us > 20000)
                us = 20000;
            /* sleep with the baton released; rre_raise_pi (e.g. from the GPU thread) wakes us early */
            struct timespec t0, dl;
            clock_gettime(CLOCK_REALTIME, &t0);
            dl = t0;
            dl.tv_nsec += (long)us * 1000;
            dl.tv_sec += dl.tv_nsec / 1000000000;
            dl.tv_nsec %= 1000000000;
            rre_guest_idle = 1;
            pthread_cond_timedwait(&idle_cv, &big_lock, &dl);
            rre_guest_idle = 0;
            struct timespec t1;
            clock_gettime(CLOCK_REALTIME, &t1);
            int64_t slept = (int64_t)(t1.tv_sec - t0.tv_sec) * 1000000 + (t1.tv_nsec - t0.tv_nsec) / 1000;
            rre_sched_stats.idle_us += slept > 0 ? (uint64_t)slept : 0;
        }
        ppc_poll_budget = 0; /* check again right away */
    }
    last_poll = ppc_timebase(); /* handlers and sleep above are not a gap */
    /* One audio frame (5 ms) is mixed per check. After a long stretch without one
     * (the movie's picture decode and colour conversion run 10-20 ms each), catch
     * up at the next safe points instead of a few thousand calls later: the movie
     * delivered only ~70% of its audio on the Vita. */
    uint64_t ai = rre_audio_next_event();
    if (ai && last_poll >= ai)
        ppc_poll_budget = 0;
}
