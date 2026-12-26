/*
 * Thread self-test (rre_pc --selftest): when the game reaches main, drive the
 * SDK's own thread code to check the fiber scheduler before the game runs.
 *
 *  1. create + run + exit: a priority-8 thread whose entry is OSReport runs as
 *     soon as it is resumed (it outranks main's 16), prints, returns into
 *     OSExitThread, and control comes back to main.
 *  2. sleep + wakeup: a thread whose entry is OSSleepThread(Q) blocks, main runs
 *     again, then OSWakeupThread(Q) switches to it; it returns and exits.
 */
#include "hle.h"
#include "sched.h"

int rre_selftest;

#define OSTHREAD_STATE 0x2C8u

static int failures;

static void check(int ok, const char *what)
{
    rre_log("selftest: %-52s %s\n", what, ok ? "ok" : "FAILED");
    failures += !ok;
}

static void run_selftest(Cpu *c)
{
    Cpu saved = *c;
    c->r[1] = (c->r[1] - 0x400) & ~0xFu;

    REC_FN_OSGetArenaHi(c);
    uint32_t base = (c->r[3] - 0x20000u) & ~0xFFFu; /* scratch at the top of the (still empty) arena */
    uint32_t t1 = base, t2 = base + 0x400, q = base + 0x800, str = base + 0x900;
    uint32_t stack1 = base + 0x8000, stack2 = base + 0x10000;
    const char *msg = "selftest: hello from guest thread 1\n";
    for (uint32_t i = 0;; i++) {
        WR8(str + i, (uint8_t)msg[i]);
        if (!msg[i])
            break;
    }

    uint64_t sw0 = rre_sched_stats.switches;

    /* 1: OSCreateThread(t1, OSReport, str, stack, 0x3000, prio 8, detached) */
    c->r[3] = t1, c->r[4] = REC_ADDR_OSReport, c->r[5] = str, c->r[6] = stack1, c->r[7] = 0x3000, c->r[8] = 8,
    c->r[9] = 1;
    REC_FN_OSCreateThread(c);
    check(c->r[3] == 1, "OSCreateThread returns TRUE");
    c->r[3] = t1;
    REC_FN_OSResumeThread(c);
    check(rre_sched_stats.switches - sw0 == 2, "resume runs the thread and it exits back (2 switches)");
    check(RD16(t1 + OSTHREAD_STATE) == 0, "detached thread is gone after exit (state 0)");

    /* 2: a thread that sleeps on q, then gets woken */
    sw0 = rre_sched_stats.switches;
    c->r[3] = q;
    REC_FN_OSInitThreadQueue(c);
    c->r[3] = t2, c->r[4] = REC_ADDR_OSSleepThread, c->r[5] = q, c->r[6] = stack2, c->r[7] = 0x3000, c->r[8] = 8,
    c->r[9] = 1;
    REC_FN_OSCreateThread(c);
    c->r[3] = t2;
    REC_FN_OSResumeThread(c);
    check(rre_sched_stats.switches - sw0 == 2, "sleeping thread hands control back to main");
    check(RD16(t2 + OSTHREAD_STATE) == 4, "it is WAITING on the queue (state 4)");
    c->r[3] = q;
    REC_FN_OSWakeupThread(c);
    check(rre_sched_stats.switches - sw0 == 4, "wakeup switches to it; it exits back to main");
    check(RD16(t2 + OSTHREAD_STATE) == 0, "it has exited (state 0)");

    rre_log("selftest: %s (%u guest threads started so far)\n", failures ? "FAILED" : "all passed",
            rre_sched_stats.fibers_created);
    *c = saved;
}

/* int main(int argc, char **argv): run the self-test first when asked. */
HLE(main)
{
    if (rre_selftest)
        run_selftest(c);
    HLE_ORIG(main)(c);
}
