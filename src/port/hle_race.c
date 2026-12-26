/*
 * Races: drawing only every Nth pass of the main loop (a setting, off by default).
 *
 * The game's main loop (fn_80020D88) moves a race by exactly 1/60 s per pass,
 * however long the pass took: there is no catching up, so a host that can't make
 * 60 passes a second runs races in slow motion. The step is a constant in the
 * physics code (22 copies of 1/60), so it can't simply be made longer. But a pass
 * that draws nothing is much shorter, and the race doesn't depend on the drawing:
 * with rre_race_draw_every = N, fn_80165E7C (builds the display lists of a race
 * view) runs in one pass out of N.
 *
 * The end of a pass, fn_80130760, waits for a VI, then sends the lists and asks for
 * the display copy, unless the GPU is still busy with the previous picture: then it
 * drops them and the loop goes on. A pass without drawing takes that second path.
 *
 * By default the choice is made as a pass starts drawing (rre_race_adaptive). On
 * the Vita building the lists was 45% of the game thread in races, while only 1
 * picture in 4 was shown (run55): the game dropped the rest at the end of their
 * pass. fn_80130760 sends a picture (fn_801F329C) only when the flag at r13-0x7290
 * says the last one is done; the draw-done callback fn_80130730 sets it. So the
 * time from a send to its callback (the GPU's time for a picture) and the length
 * of a drawn pass are measured, and a pass leaves the drawing out when the last
 * picture is expected to still be on the GPU at the pass's end: its picture would
 * be dropped anyway, and the time saved goes to the race itself. Mistakes either
 * way only cost speed or a picture: the game itself still decides what is sent.
 * At most 8 passes in a row are left out, so a picture is always built now and
 * then (and the estimates stay fresh).
 *
 * The two mistakes don't cost the same. Leaving out a pass whose picture would
 * have been sent delays the next picture by one short (undrawn) pass; drawing one
 * whose picture is dropped wastes a whole drawn pass (about 29 ms on the Vita).
 * With the limit at 3 and an eighth of a pass to spare, the Vita sent 50 of 88
 * drawn pictures (run65): the fourth pass after a send was drawn while the GPU
 * still had a few ms to go, and the draw-done callback reaches the game a little
 * after the GPU is done. So the GPU must be expected done with an eighth of its
 * own time plus an eighth of a pass to spare.
 *
 * Waiting for the picture (rre_race_early): that margin cost more than the mistakes it
 * avoided. An undrawn pass is 10 ms on the Vita, a drawn one 22, a picture 37 on the
 * GPU: the second pass after a send would be ready just as the GPU is done, but the
 * margin left it out and the picture came a pass later, every 50 ms (run99). So a pass
 * is drawn if the GPU is expected done up to rre_race_early microseconds after it, and
 * its end sleeps until the draw-done callback instead of the next VI. Half a VI later
 * it gives up at the next VI, and the picture is dropped as before. The time slept
 * isn't part of the pass's length, or the estimate would feed itself. Pictures with a
 * car reflection have estimates of their own, as they take longer.
 * On the PC with RRE_RACE_SLOW=drawn,undrawn,0,GPU (ms), pictures a second and their
 * age when the GPU is done with them, from the start of their pass:
 *     18,9,0,28    20.4 -> 30.0    46.4 -> 47.8 ms
 *     22,10,0,37   20.0 -> 22.5    59.3 -> 64.5 ms    (3000: 20.2, 9000: 22.6)
 *     26,11,0,42   16.4 -> 19.2    69.5 -> 71.2 ms
 *     30,14,0,50   10.0 -> 10.0    (keeping up decides)
 * with the race at full speed in all of them.
 *
 * The wait for a VI: a pass that comes after a VI has nothing to wait for, but the
 * original waits for the next one all the same: about 8 ms after each drawn pass
 * on the Vita, which slept a tenth of a race while running behind (run81). It is
 * left out when a VI has come since the last pass and the GPU is done with the last
 * picture; if it isn't, the wait can still save the picture just drawn from being
 * dropped. That alone never made up for lost time: a drawn pass takes two VIs, and
 * the short passes after it, one VI each, slept up to a quarter of a race that ran
 * at 90% (run86). So the VIs a race is behind are counted (`behind`) and passes don't
 * wait until it has caught up: 60 passes a second on average. At most
 * rre_race_catch_up VIs are kept, so a race doesn't rush ahead after a long stop. The game's
 * lower-priority threads run only while the main thread waits: each piece of music
 * and each line of speech is loaded by a thread that yields until its disc read is
 * done, in several steps. So the wait is made whenever another thread is ready to
 * run (the SDK's RunQueueBits), but only for as long as one has something to do: they
 * are mostly done within a millisecond or two (they wait for copies to audio memory),
 * and sleeping on until the VI cost 3-4% of a race that was behind (run87). It used to be made only after 15 passes without
 * one, up to a third of a second a step, and the pit's and drivers' speech came
 * late (run83). A limit of 30 stays, as a safety net.
 *
 * Falling behind: once the Vita's graphics chip needed only half of its time (run93),
 * the GPU was nearly always free in time, so more passes were drawn than the game thread
 * had time for: 17 pictures a second, and races at 96%. So a pass is also left out
 * while the race is rre_race_keep_up or more VIs behind (`behind`), at most 5 in a row:
 * each one wins back about a third of a VI, and a race runs at full speed with as many
 * pictures as fit in what is left. It starts below rre_race_catch_up, past which lost
 * VIs are forgotten.
 *
 * Car reflections: every picture starts with a second scene, a 256x256 fish-eye
 * view of the sky, stands and track around the car, copied into the texture the
 * car paint reflects (a sixth of a picture's draws, 860 of about 5000). With
 * rre_race_reflect_every = N it is drawn in one picture out of N; in between the
 * cars keep the last one. Its three parts, called by fn_80165E7C:
 *   fn_80139F08  starts it: a render target (fn_8020D224), its fog and viewport;
 *   fn_80144288  draws the scene into it (render mode 3, two words);
 *   fn_80139F60  queues its alpha copy and sun flare, ends the target (which
 *                queues the colour copy, fn_8020D25C), then sets the main view's
 *                fog and viewport back from the values at 0x80375A78.
 * A picture without it runs only the last step's restore, and the mode stores,
 * so the game's state after the three is what it would have been.
 */
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include "hle.h"
#include "sched.h"

int rre_race_draw_every = 1;
int rre_race_adaptive = 1;
int rre_race_reflect_every = 4;
int rre_race_catch_up = 6;
int rre_race_keep_up = 3;
int rre_race_short_waits = 1;
volatile uint64_t rre_race_short_ticks; /* time in them */
volatile uint64_t rre_race_passes, rre_race_drawn;
volatile uint64_t rre_race_left_out_wrongly; /* left out, yet the GPU was done at the end */
volatile uint64_t rre_race_left_out_late;    /* left out because the race was behind */
volatile uint64_t rre_race_sent;     /* race passes whose picture was sent (not dropped) */
volatile uint32_t rre_race_waits[4]; /* passes that waited for a VI: on time, a picture may still be sent,
                                      * another thread is ready to run, the limit of 30 */
int rre_race_early = 6000;
volatile uint64_t rre_race_pic_ticks, rre_race_age_ticks, rre_race_ages; /* slept for pictures; the pictures' age,
                                                                         * from their pass's start to the GPU's end */
volatile uint64_t rre_race_gpu_us, rre_race_pass_us; /* the estimates, microseconds */

/* Timebase ticks: the last send, the GPU's time for a picture and a drawn pass's
 * length (running averages, 1/4 weight for each new one), the last pass's end */
static uint64_t t_send, t_gpu[2], t_pass[2], t_end; /* [1]: with a reflection */
static uint64_t t_start;  /* when the pass of the picture on the GPU began */
static uint64_t t_slept;  /* this pass slept for the picture before */
static int sent_kind;     /* the picture on the GPU has a reflection */
static int pic_wait;      /* asleep until it is done */
static unsigned reflect_n; /* drawn pictures of this race so far */
static int waiting; /* a picture was sent and its callback hasn't come yet */
static int sent;    /* this pass sent its picture */
static void average(uint64_t *a, uint64_t v)
{
    *a = *a ? (*a * 3 + v) / 4 : v;
}
static uint64_t estimate(const uint64_t *a, int kind)
{
    return a[kind] ? a[kind] : a[!kind];
}
static int reflect_skip;   /* this picture keeps the last reflection */
#define VI_QUEUE(c) ((c)->r[13] + 0xFFFFA2F4u) /* VIWaitForRetrace's queue */
void f_801F329C(Cpu *c)
{
    t_send = ppc_timebase(), waiting = 1, sent = 1;
    t_start = t_end, sent_kind = !reflect_skip;
    o_801F329C(c);
}
void f_80130730(Cpu *c)
{
    if (waiting) {
        uint64_t now = ppc_timebase();
        average(&t_gpu[sent_kind], now - t_send), waiting = 0;
        if (t_start)
            rre_race_age_ticks += now - t_start, rre_race_ages++;
    }
    o_80130730(c);
    if (pic_wait) {
        c->r[3] = VI_QUEUE(c);
        REC_FN_OSWakeupThread(c);
    }
}

/* Whether the last picture will still be on the GPU when this pass would send its own */
static int gpu_busy_then(void)
{
    int next = rre_race_reflect_every <= 1 || reflect_n % (unsigned)rre_race_reflect_every == 0;
    uint64_t gpu = estimate(t_gpu, sent_kind), pass = estimate(t_pass, next);
    if (!waiting || !gpu || !pass)
        return 0;
    if (rre_race_early > 0)
        return t_send + gpu > t_end + pass + (uint64_t)rre_race_early * 81 / 2;
    return t_send + gpu + gpu / 8 > t_end + pass - pass / 8;
}

static int in_race;       /* this pass got to the race's drawing */
static int skip;          /* this pass leaves it out */
static int skip_late;     /* ... because the race is behind, not for the GPU */
static unsigned n;        /* passes of this race so far */
static int left_out;      /* passes left out in a row */
static uint64_t vi_seen;  /* VI count at the end of the last pass */
static int behind;        /* VIs the race has lost and can still catch up */

/* fn_80165E7C: builds a race view. Split screen calls it more than once a pass. */
void f_80165E7C(Cpu *c)
{
    if (!in_race) { /* the pass's first view */
        in_race = 1;
        /* still on the GPU near this pass's end? (with room for the estimates' errors) */
        if (!skip && rre_race_adaptive && n > 1 && left_out < 8 && gpu_busy_then())
            skip = 1;
        else if (!skip && rre_race_adaptive && n > 1 && left_out < 5 && rre_race_keep_up > 0 && behind >= rre_race_keep_up)
            skip = skip_late = 1, rre_race_left_out_late++;
        if (!skip) /* the first picture of a race always draws its reflection */
            reflect_skip = rre_race_reflect_every > 1 && reflect_n++ % (unsigned)rre_race_reflect_every != 0;
    }
    if (!skip)
        o_80165E7C(c);
}

/* The car reflection's three steps (see the top of this file) */
void f_80139F08(Cpu *c)
{
    if (!reflect_skip)
        o_80139F08(c);
}

void f_80144288(Cpu *c)
{
    if (!reflect_skip) {
        o_80144288(c);
        return;
    }
    WR32(c->r[13] - 0x633Cu, 3); /* render mode, as the original sets it */
    WR32(0x804998F0u, 3);
}

static void set_f(Cpu *c, int i, uint32_t a)
{
    uint32_t bits = RD32(a);
    float v;
    memcpy(&v, &bits, 4);
    c->f[i].d = v, c->ps1[i] = v; /* lfs: both halves */
}

void f_80139F60(Cpu *c)
{
    if (!reflect_skip) {
        o_80139F60(c);
        return;
    }
    const uint32_t v = 0x80375A78u; /* the main view's fog and viewport */
    c->r[3] = RD32(v + 0x4Cu), c->r[4] = v;
    for (int i = 1; i <= 3; i++)
        set_f(c, i, v + 0x4Cu + 4u * (uint32_t)i);
    f_801FA684(c);
    c->r[3] = v;
    for (int i = 1; i <= 6; i++)
        set_f(c, i, v + 0x58u + 4u * (uint32_t)i);
    f_801F2FDC(c);
}

/*
 * fn_80154C2C draws a trackside big screen: one of a row of models, 0 with a black
 * panel and 1..n with pictures that change every few seconds. It takes
 *     (time / seconds % n + 1) * (frame count & 1)
 * so the screen is black in every other frame. At the GameCube's 60 pictures a
 * second that reads as a dimmer, TV-like screen; here only some passes are drawn,
 * odd and even as they come, and the screen blinked at random (Phillip Island's
 * grid, Motegi's replay). So it always sees an odd frame count: the picture.
 * RRE_SCREEN_BLINK=1 (PC): as in the game.
 */
void f_80154C2C(Cpu *c)
{
#ifndef __vita__
    static int blink = -1;
    if (blink < 0)
        blink = getenv("RRE_SCREEN_BLINK") != NULL;
    if (blink) {
        o_80154C2C(c);
        return;
    }
#endif
    uint32_t a = RD32(c->r[13] - 0x6700u) + 4, frame = RD32(a);
    WR32(a, frame | 1);
    o_80154C2C(c);
    if (RD32(a) == (frame | 1)) /* not moved on meanwhile */
        WR32(a, frame);
}

#define RUN_QUEUE_BITS 0x8062BAC0u /* the SDK's: a bit per priority with a thread ready to run */
static int in_end;    /* in the end of a race pass: its VI wait may be left out */
static int no_waits;  /* passes since the last one that waited */

#ifndef __vita__
static int slow_wait_every; /* RRE_RACE_SLOW's third number: one pass in N waits as if a thread were ready */
#else
#define slow_wait_every 0
#endif

/* A picture is ready and the last one still on the GPU: sleep until that is done (its
 * callback above wakes the queue), or give up at the first VI after half a VI */
static void wait_for_gpu(Cpu *c)
{
    uint64_t t0 = ppc_timebase();
    while (waiting && ppc_timebase() - t0 < 8 * 40500) {
        pic_wait = 1;
        rre_sched_sleep(c, VI_QUEUE(c), &waiting);
        pic_wait = 0;
    }
    t_slept = ppc_timebase() - t0;
    rre_race_pic_ticks += t_slept;
    rre_race_waits[1]++;
    no_waits = 0;
}

/* VIWaitForRetrace */
void f_8026D60C(Cpu *c)
{
    if (in_end && !skip && waiting && rre_race_early > 0) {
        wait_for_gpu(c);
        if (waiting && rre_sched_stats.vi_count != vi_seen)
            return;
    }
    if (in_end) {
        if ((behind > 0 || rre_sched_stats.vi_count != vi_seen) && (skip || !waiting) && no_waits < 30 &&
            !RD32(RUN_QUEUE_BITS) && !(slow_wait_every && n % (unsigned)slow_wait_every == 0)) {
            no_waits++;
            return;
        }
        /* behind, and here only for the other threads (or the limit): no longer than they need */
        int late = (behind > 0 || rre_sched_stats.vi_count != vi_seen) && (skip || !waiting);
        rre_race_waits[behind <= 0 && rre_sched_stats.vi_count == vi_seen ? 0 : !skip && waiting ? 1 : no_waits < 30 ? 2 : 3]++;
        no_waits = 0;
        if (late && rre_race_short_waits) {
            uint64_t t0 = ppc_timebase();
            rre_sched_let_others_run(c, VI_QUEUE(c));
            rre_race_short_ticks += ppc_timebase() - t0;
            return;
        }
    }
    o_8026D60C(c);
}

/* fn_80130760 as it runs when the GPU is still busy: nothing is sent or shown. */
static void end_pass_undrawn(Cpu *c)
{
    uint32_t lr = c->lr, sp = c->r[1];
    WR32(sp - 16, sp);
    c->r[1] = sp - 16;
    WR32(sp + 4, lr);
    f_801F35A4(c);
    c->r[3] = 1, c->r[4] = 3, c->r[5] = 1;
    f_802870B0(c); /* GXSetZMode */
    c->r[3] = 1;
    f_80287058(c); /* GXSetColorUpdate */
    uint32_t cb = RD32(c->r[13] - 0x6078);
    if (cb)
        c->ctr = c->r[12] = cb, ppc_call(c, cb);
    f_8020BF54(c);
    f_801F74BC(c);
    f_8026D60C(c); /* VIWaitForRetrace (above) */
    f_801F1A34(c);
    f_801F1A74(c);
    f_801F25F0(c);
    f_801FB114(c);
    f_801E8528(c);
    f_801F3584(c);
    f_801E1E04(c);
    c->lr = lr;
    c->r[0] = lr;
    c->r[1] = sp;
}

#ifndef __vita__
/* RRE_RACE_SLOW=drawn,undrawn[,N[,GPU]]: passes take at least that many ms, like the
 * Vita's, and pictures GPU ms on the GPU, 15% more with a reflection, 20% either way */
static double slow_gpu;
void rre_race_draw_done(void) /* on the GPU thread, before it reports a picture done */
{
    static const double vary[8] = {1.0, 1.2, 0.85, 0.95, 1.1, 0.8, 1.05, 0.95};
    static unsigned k;
    if (slow_gpu <= 0 || !waiting)
        return;
    uint64_t ticks = (uint64_t)(slow_gpu * vary[k++ % 8] * (sent_kind ? 1.15 : 1.0) * 40500), t0 = t_send;
    while (ppc_timebase() - t0 < ticks)
        usleep(100);
}
static void slow_pass(Cpu *c)
{
    static double ms[2] = {-1, -1};
    if (ms[0] < 0) {
        const char *e = getenv("RRE_RACE_SLOW");
        ms[0] = ms[1] = 0;
        if (e)
            sscanf(e, "%lf,%lf,%d,%lf", &ms[0], &ms[1], &slow_wait_every, &slow_gpu);
    }
    if (ms[0] <= 0)
        return;
    static uint64_t vi0, idle0, t0, sent0, drawn0, pic0, age0, ages0;
    if (n % 300 == 0) {
        uint64_t vi = rre_sched_stats.vi_count, idle = rre_sched_stats.idle_us, t = ppc_timebase();
        if (n)
            rre_log("race: 300 passes in %u VIs, asleep %u%%, waits %u on time %u picture %u threads %u limit, short ones %.1f ms\n",
                    (unsigned)(vi - vi0), (unsigned)((idle - idle0) * 4050 / (t - t0)), (unsigned)rre_race_waits[0],
                    (unsigned)rre_race_waits[1], (unsigned)rre_race_waits[2], (unsigned)rre_race_waits[3],
                    (double)rre_race_short_ticks / 40500.0);
        if (n)
            rre_log("race: %.1f pictures/s, %u of %u drawn sent, %.1f ms a picture asleep for the GPU, %.1f ms old when done; expected: GPU %.1f, with a reflection %.1f, pass %.1f, %.1f\n",
                    (double)(rre_race_sent - sent0) * 40.5e6 / (double)(t - t0), (unsigned)(rre_race_sent - sent0),
                    (unsigned)(rre_race_drawn - drawn0), (double)(rre_race_pic_ticks - pic0) / 40500.0 / (double)(rre_race_sent - sent0 + 1),
                    (double)(rre_race_age_ticks - age0) / 40500.0 / (double)(rre_race_ages - ages0 + 1),
                    (double)t_gpu[0] / 40500.0, (double)t_gpu[1] / 40500.0, (double)t_pass[0] / 40500.0, (double)t_pass[1] / 40500.0);
        sent0 = rre_race_sent, drawn0 = rre_race_drawn, pic0 = rre_race_pic_ticks, age0 = rre_race_age_ticks, ages0 = rre_race_ages;
        vi0 = vi, idle0 = idle, t0 = t;
    }
    if (ms[skip != 0] > 0 && t_end)
        while (ppc_timebase() - t_end < (uint64_t)(ms[skip != 0] * 40500))
            ppc_poll(c); /* interrupts arrive as they would in the game's own code */
}
#endif

#ifndef __vita__
/* RRE_RACE_DUMP=PREFIX: the game's memory at the end of a race's passes 200, 400, ...
 * 1200, to PREFIX.200 and so on. The attract demos replay recorded driving, one step a
 * pass, so two builds must agree on the physics: tools/recomp/test/race_cmp.py */
static void dump_pass(void)
{
    const char *e = getenv("RRE_RACE_DUMP");
    if (!e || !n || n % 200 || n > 1200)
        return;
    char name[500];
    snprintf(name, sizeof name, "%s.%u", e, n);
    FILE *f = fopen(name, "wb");
    if (f) {
        fwrite(ppc_mem, 1, 0x01800000, f);
        fclose(f);
    }
}
#endif

void f_80130760(Cpu *c)
{
#ifndef __vita__
    if (in_race)
        slow_pass(c), dump_pass();
#endif
    in_end = in_race;
    if (in_race && skip) {
        if (!waiting && !skip_late)
            rre_race_left_out_wrongly++;
        end_pass_undrawn(c);
    } else {
        o_80130760(c);
    }
    in_end = 0;
    uint64_t now = ppc_timebase();
    if (in_race && !skip && t_end)
        average(&t_pass[!reflect_skip], now - t_end - t_slept);
    t_slept = 0;
    t_end = now;
    uint64_t vi = rre_sched_stats.vi_count;
    if (in_race && n > 0) {
        int64_t b = behind + (int64_t)(vi - vi_seen) - 1;
        behind = b < 0 ? 0 : b > rre_race_catch_up ? rre_race_catch_up : (int)b;
    } else {
        behind = 0;
    }
    vi_seen = vi;
    if (in_race) {
        rre_race_passes++;
        rre_race_drawn += !skip;
        rre_race_sent += sent;
        rre_race_gpu_us = estimate(t_gpu, 0) * 2 / 81, rre_race_pass_us = estimate(t_pass, 0) * 2 / 81;
        left_out = skip ? left_out + 1 : 0;
        n++;
        skip = rre_race_draw_every > 1 && n % (unsigned)rre_race_draw_every != 0;
    } else {
        skip = 0; /* the first pass of a race is always drawn */
        n = 0, left_out = 0;
        reflect_n = 0, reflect_skip = 0;
    }
    in_race = 0;
    sent = 0;
    skip_late = 0;
}
