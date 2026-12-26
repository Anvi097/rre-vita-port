/*
 * Sampling profiler for PC profiling builds (-DRRE_PC_PROFILE=ON: the game is
 * built with REC_PROFILE instead of REC_TRACE, see ppc_runtime.h). A thread
 * samples rec_cur_fn and the shadow call stack every 250 us and, with the run's
 * summary (and every 20 s, counting from the start), logs the functions with the most samples by self and by inclusive
 * time, like the Vita profiler (vita/prof_vita.c). PC timings are not the
 * Vita's, but where translated code spends its time is similar.
 *
 * RRE_PROF_FOCUS=ADDR (hex) also logs self time only for samples taken while
 * ADDR is on the call chain: what a subtree spends its time in.
 * RRE_PROF_FROM=N starts sampling at second N (e.g. to skip the intro movie).
 *
 * rec_cur_fn is the last translated function entered: time in the port's native
 * routines counts as their caller's. RRE_PROF_PC=FILE also samples where the game's
 * main thread really is, and writes a "code-address translated-function" line
 * for each sample (addresses relative to the program's start, as nm prints them) with
 * each report.
 */
#ifdef REC_PROFILE
#define _GNU_SOURCE
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <ucontext.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "../hle.h"
#include "../sched.h"

extern const struct { uint32_t addr; const char *name; } rec_names[];
extern const unsigned rec_name_count;

#define SLOTS 16384 /* power of two */
typedef struct {
    uint32_t addr[SLOTS], count[SLOTS];
} Tally;
static Tally self_t, inc_t, focus_t;
static uint32_t total, idle, outside, focus_n, focus_addr; /* outside: not sleeping, in no translated function */

static void bump(Tally *t, uint32_t a)
{
    uint32_t h = (a >> 2) * 2654435761u;
    for (uint32_t i = 0; i < SLOTS; i++) {
        uint32_t s = (h + i) & (SLOTS - 1);
        if (t->addr[s] == a || !t->addr[s]) {
            t->addr[s] = a;
            t->count[s]++;
            return;
        }
    }
}

static const char *name_of(uint32_t addr)
{
    unsigned lo = 0, hi = rec_name_count;
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        if (rec_names[mid].addr < addr)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < rec_name_count && rec_names[lo].addr == addr ? rec_names[lo].name : "?";
}

static void top(const char *what, const Tally *src, uint32_t of, int n)
{
    static Tally t;
    memcpy(&t, src, sizeof t);
    rre_log("profile: top functions by %s:\n", what);
    for (int k = 0; k < n; k++) {
        int best = -1;
        for (int i = 0; i < SLOTS; i++)
            if (t.count[i] && (best < 0 || t.count[i] > t.count[best]))
                best = i;
        if (best < 0)
            break;
        rre_log("  %5.1f%%  %08X %s\n", of ? 100.0 * t.count[best] / of : 0.0, (unsigned)t.addr[best],
                name_of(t.addr[best]));
        t.count[best] = 0;
    }
}

/* RRE_PROF_PC: a signal handler on the main thread notes where it was interrupted */
#define PCS (1u << 20)
extern const char __executable_start[];
static struct { uint32_t pc, fn; } pcs[PCS];
static volatile uint32_t pc_n;
static const char *pc_file;
static pthread_t main_thread;

static void on_prof(int sig, siginfo_t *si, void *uc)
{
    (void)sig, (void)si;
#ifdef __x86_64__
    if (rre_guest_idle || pc_n >= PCS)
        return;
    uint64_t at = (uint64_t)((ucontext_t *)uc)->uc_mcontext.gregs[REG_RIP] - (uint64_t)(uintptr_t)__executable_start;
    pcs[pc_n].pc = at >> 32 ? 0xFFFFFFFFu : (uint32_t)at; /* a library, the driver, the kernel */
    pcs[pc_n].fn = rec_cur_fn;
    pc_n++;
#else
    (void)uc;
#endif
}

static void write_pcs(void)
{
    FILE *f = pc_file ? fopen(pc_file, "w") : NULL;
    if (!f)
        return;
    for (uint32_t i = 0, n = pc_n; i < n; i++)
        fprintf(f, "%08X %08X\n", (unsigned)pcs[i].pc, (unsigned)pcs[i].fn);
    fclose(f);
}

static void report(void)
{
    write_pcs();
    uint32_t busy = total - idle;
    rre_log("profile: %u samples, %u%% guest idle (%u%% asleep, %u%% outside translated code; %% below are of busy samples)\n",
            total, total ? idle * 100 / total : 0, total ? (idle - outside) * 100 / total : 0,
            total ? outside * 100 / total : 0);
    top("self time", &self_t, busy, 60);
    top("inclusive time", &inc_t, busy, 120);
    if (focus_addr) {
        rre_log("profile: %08X %s is on the call chain in %.1f%% of busy samples\n", focus_addr, name_of(focus_addr),
                busy ? 100.0 * focus_n / busy : 0.0);
        top("self time under the focus (% of the focus samples)", &focus_t, focus_n, 40);
    }
}

static void *sampler(void *arg)
{
    (void)arg;
    const char *e = getenv("RRE_PROF_FOCUS");
    focus_addr = e ? (uint32_t)strtoul(e, NULL, 16) : 0;
    e = getenv("RRE_PROF_FROM");
    /* by the clock: a sleep of 250 us takes longer than that */
    const uint64_t start = ppc_timebase(), from = e ? (uint64_t)atoi(e) * 40500000u : 0;
    for (unsigned tick = 1;; tick++) {
        usleep(250);
        if (ppc_timebase() - start < from)
            continue;
        total++;
        if (pc_file)
            pthread_kill(main_thread, SIGPROF);
        uint32_t a = rec_cur_fn;
        if (rre_guest_idle || !a) {
            idle++;
            outside += !rre_guest_idle;
        } else {
            bump(&self_t, a);
            int32_t d = rec_prof_depth;
            if (d > REC_PROF_DEPTH)
                d = REC_PROF_DEPTH;
            uint32_t seen[REC_PROF_DEPTH];
            int ns = 0, in_focus = 0;
            for (int32_t i = 0; i < d; i++) {
                uint32_t f = rec_prof_stack[i];
                int dup = !f;
                for (int j = 0; j < ns && !dup; j++)
                    dup = seen[j] == f;
                if (!dup) {
                    seen[ns++] = f;
                    bump(&inc_t, f);
                }
                in_focus |= f == focus_addr;
            }
            if (focus_addr && in_focus) {
                focus_n++;
                bump(&focus_t, a);
            }
        }
        if (tick % 80000 == 0)
            report();
    }
    return NULL;
}

void rre_pc_profiler_start(void)
{
    pthread_t t;
    pc_file = getenv("RRE_PROF_PC");
    if (pc_file) {
        struct sigaction sa = {.sa_sigaction = on_prof, .sa_flags = SA_SIGINFO | SA_RESTART};
        sigaction(SIGPROF, &sa, NULL);
        main_thread = pthread_self();
    }
    if (pthread_create(&t, NULL, sampler, NULL) == 0)
        pthread_detach(t);
}
void rre_pc_profiler_report(void) { report(); }
#else
void rre_pc_profiler_start(void) {}
void rre_pc_profiler_report(void) {}
#endif
