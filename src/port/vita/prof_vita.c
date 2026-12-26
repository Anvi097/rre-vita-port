/*
 * Thread placement and an on-device sampling profiler.
 *
 * Cores: guest code (main thread and guest-thread fibers; only one runs at a time)
 * on core 0, the GPU thread on core 1, audio output and the profiler on core 2.
 *
 * Profiler (builds with REC_PROFILE): translated functions keep rec_cur_fn up to
 * date, and with REC_PROFILE_CHAIN (-DREC_PROFILE_CHAIN=ON) a shadow call stack
 * too (ppc_runtime.h); without it the inclusive list stays empty. A thread on core 2 samples them
 * every millisecond and, every 10 seconds, logs the functions with the most samples
 * by self time (the function running; host code such as HLE functions counts for
 * the translated function that called it) and by inclusive time (anywhere on the
 * call chain: the function and everything it calls).
 */
#include <psp2/kernel/threadmgr.h>
#include <psp2/kernel/processmgr.h>
#include <malloc.h>
#include <stdint.h>
#include <string.h>

#include "../audio.h"
#include "../dvd.h"
#include "../hle.h"
#include "../sched.h"
#include "../gx/gx.h"
#include "vita_host.h"

#define CORE0 0x10000
#define CORE1 0x20000
#define CORE2 0x40000

void rre_host_thread_start(int role)
{
    int core = role == RRE_THREAD_GPU || role == RRE_THREAD_HELPER_CORE1   ? CORE1
               : role == RRE_THREAD_AUDIO || role == RRE_THREAD_HELPER_CORE2 ? CORE2
                                                                            : CORE0;
    sceKernelChangeThreadCpuAffinityMask(0, core);
    /* helpers: below the default priority (a higher number is a lower priority) */
    if (role == RRE_THREAD_HELPER_CORE1 || role == RRE_THREAD_HELPER_CORE2)
        sceKernelChangeThreadPriority(0, 0x10000100 + 16);
}

void rre_vita_pin_main_thread(void) { sceKernelChangeThreadCpuAffinityMask(0, CORE0); }
int rre_vita_core2(void) { return CORE2; }

#ifdef REC_PROFILE
extern const struct { uint32_t addr; const char *name; } rec_names[];
extern const unsigned rec_name_count;

#define SLOTS 8192 /* power of two */
static uint32_t slot_addr[SLOTS], slot_count[SLOTS];
static uint32_t inc_addr[SLOTS], inc_count[SLOTS];
static uint32_t total, idle, outside; /* outside: not sleeping, but in no translated function */
static uint64_t gx_prof_ticks; /* samples taken, for the GPU-thread split */

static const char *name_of(uint32_t addr);

static void bump(uint32_t *addr, uint32_t *count, uint32_t a)
{
    uint32_t h = (a >> 2) * 2654435761u;
    for (uint32_t i = 0; i < SLOTS; i++) {
        uint32_t s = (h + i) & (SLOTS - 1);
        if (addr[s] == a || !addr[s]) {
            addr[s] = a;
            count[s]++;
            return;
        }
    }
}

static void top(const char *what, uint32_t *addr, uint32_t *count, uint32_t busy, int n)
{
    rre_log("profile: top functions by %s time:\n", what);
    for (int k = 0; k < n; k++) {
        int best = -1;
        for (int i = 0; i < SLOTS; i++)
            if (count[i] && (best < 0 || count[i] > count[best]))
                best = i;
        if (best < 0)
            break;
        rre_log("  %5.1f%%  %08X %s\n", busy ? 100.0 * count[best] / busy : 0.0, (unsigned)addr[best],
                name_of(addr[best]));
        count[best] = 0;
    }
    memset(addr, 0, sizeof(uint32_t) * SLOTS);
    memset(count, 0, sizeof(uint32_t) * SLOTS);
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

static void report(void)
{
    rre_log("profile: %u samples, %u%% guest idle (%u%% asleep, %u%% outside translated code; %% below are of busy samples)\n",
            total, total ? idle * 100 / total : 0, total ? (idle - outside) * 100 / total : 0,
            total ? outside * 100 / total : 0);
    uint32_t busy = total - idle;
    top("self", slot_addr, slot_count, busy, 20);
#ifdef REC_PROFILE_CHAIN
    top("inclusive", inc_addr, inc_count, busy, 30);
#endif
    total = idle = outside = 0;
}

/* Every 5 s, from this thread, so it keeps coming if the GPU thread stalls: frames
 * presented, and what the GPU thread is doing and for how long. */
static void status(void)
{
    static uint64_t last_present, last_vi, last_draws, last_tc;
    static const char *stages[] = {"waiting", "decoding", "compiling a shader", "reading back the EFB", "presenting",
                                   "uploading a texture"};
    uint64_t now = ppc_timebase();
    int st = gx_stage;
    static uint64_t last_batches, last_verts, last_states;
    rre_log("status: %llu frames shown (+%llu), VI +%llu, draws +%llu (%llu vertices, %llu states made) in %llu GL calls, texture copies +%llu (%llu on the GPU so far, "
            "%llu not found when sampled, last at %06X), %llu shaders; GPU thread %s for %.1f s, %u KB queued\n",
            (unsigned long long)gx_stats.xfb_copies, (unsigned long long)(gx_stats.xfb_copies - last_present),
            (unsigned long long)(rre_sched_stats.vi_count - last_vi), (unsigned long long)(gx_stats.draws - last_draws),
            (unsigned long long)(gx_stats.verts - last_verts), (unsigned long long)(gx_stats.states - last_states),
            (unsigned long long)(gx_stats.gl_batches - last_batches),
            (unsigned long long)(gx_stats.tex_copies - last_tc), (unsigned long long)gx_stats.gpu_copies,
            (unsigned long long)gx_stats.gpu_copy_missed, (unsigned)gx_stats.gpu_copy_missed_addr,
            (unsigned long long)gx_stats.shaders,
            st >= 0 && st < 6 ? stages[st] : "?", (double)(now - gx_stage_since) / 40.5e6,
            (unsigned)(rre_gpu_queued() >> 10));
    /* Races: main-loop passes (each moves the race by 1/60 s), how many were drawn,
     * and how fast the race ran against real time. Drawn passes beyond the frames
     * shown above were dropped by the game because the GPU was still busy. */
    static uint64_t last_passes, last_drawn, last_race_t, last_wrong, last_sent, last_keep;
    uint64_t passes = rre_race_passes, drawn = rre_race_drawn, wrong = rre_race_left_out_wrongly;
    uint64_t sent = rre_race_sent, late = rre_race_left_out_late;
    if (passes != last_passes && last_race_t)
        rre_log("status: race: %llu passes, %llu drawn, %llu of them sent (%llu left out while the GPU was "
                "already free, %llu to keep up; a picture %.1f ms on the GPU, a drawn pass %.1f ms), "
                "%.1f passes/s (%.0f%% of real speed)\n",
                (unsigned long long)(passes - last_passes), (unsigned long long)(drawn - last_drawn),
                (unsigned long long)(sent - last_sent), (unsigned long long)(wrong - last_wrong),
                (unsigned long long)(late - last_keep),
                (double)rre_race_gpu_us / 1000.0, (double)rre_race_pass_us / 1000.0,
                (double)(passes - last_passes) * 40.5e6 / (double)(now - last_race_t),
                (double)(passes - last_passes) * 40.5e6 / (double)(now - last_race_t) / 59.94 * 100.0);
    static uint32_t last_waits[4];
    static uint64_t last_short;
    uint32_t w4[4];
    for (int i = 0; i < 4; i++)
        w4[i] = rre_race_waits[i] - last_waits[i], last_waits[i] += w4[i];
    if (passes != last_passes)
        rre_log("status: race waits for a VI: %u on time, %u for a picture, %u for another thread, %u at the limit; short waits %.1f ms in all\n",
                (unsigned)w4[0], (unsigned)w4[1], (unsigned)w4[2], (unsigned)w4[3],
                (double)(rre_race_short_ticks - last_short) / 40500.0);
    last_short = rre_race_short_ticks;
    static uint64_t last_pic, last_age, last_ages;
    if (rre_race_ages != last_ages)
        rre_log("status: race pictures: %.1f ms old when done, %.1f ms asleep for the GPU each\n",
                (double)(rre_race_age_ticks - last_age) / 40500.0 / (double)(rre_race_ages - last_ages),
                (double)(rre_race_pic_ticks - last_pic) / 40500.0 / (double)(rre_race_ages - last_ages));
    last_pic = rre_race_pic_ticks, last_age = rre_race_age_ticks, last_ages = rre_race_ages;
    last_passes = passes, last_drawn = drawn, last_race_t = now, last_wrong = wrong, last_sent = sent, last_keep = late;
    char snd[600];
    rre_audio_game_state(snd, sizeof snd);
    static uint64_t last_jw, last_jt, last_df;
    uint64_t jw = rre_audio_stats.join_waits, jt = rre_audio_stats.join_ticks, df = rre_audio_stats.ai_deferred;
    rre_log("status: sound: %s; game waited for the mixer %llu times, %.1f ms in all; frames put off for it at %llu checks\n",
            snd, (unsigned long long)(jw - last_jw), (double)(jt - last_jt) * 1000.0 / 40.5e6,
            (unsigned long long)(df - last_df));
    last_jw = jw, last_jt = jt, last_df = df;
    static GxJobStats lj;
    const GxJobStats jobs = gx_job_stats;
    if (jobs.helped + jobs.own != lj.helped + lj.own)
        rre_log("status: vertex jobs: %llu on the third core, %llu on the GPU thread (%.1f ms), which waited %.1f ms more\n",
                (unsigned long long)(jobs.helped - lj.helped), (unsigned long long)(jobs.own - lj.own),
                (double)(jobs.own_ticks - lj.own_ticks) / 40500.0, (double)(jobs.wait_ticks - lj.wait_ticks) / 40500.0);
#define JMS(f) ((double)(jobs.f - lj.f) / 40500.0)
#define JN(f) ((unsigned long long)(jobs.f - lj.f))
    if (jobs.helped != lj.helped) {
        rre_log("status: vertex helper: lit %llu in %.1f ms, packed %llu in %.1f ms, copies %llu in %.1f ms; interrupted "
                "%llu, %.1f ms; blocked %.1f ms; slept %llu times\n",
                JN(jobs[0]), JMS(ticks[0]), JN(jobs[1]), JMS(ticks[1]), JN(jobs[2]), JMS(ticks[2]), JN(cut), JMS(cut_ticks),
                JMS(blocked), JN(sleeps));
        rre_log("status: vertex waits: at the end %.1f ms, queue full %.1f ms, no room %.1f ms; %.1f ms of it in copies "
                "waiting for the helper; %llu of its jobs done again, %.1f ms for it to leave one\n", JMS(why[0]), JMS(why[1]),
                JMS(why[2]), JMS(own_blocked), JN(redone), JMS(leave_ticks));
    }
#undef JMS
#undef JN
    lj = jobs;
    static RreAudioStats la;
    RreAudioStats a = rre_audio_stats;
    if (a.drv_frames != la.drv_frames)
        rre_log("status: sound driver: %llu frames on the mixer's thread (%.2f ms each), %llu taken back, %llu on the "
                "game's thread; the game waited %llu times, %.1f ms in all\n",
                (unsigned long long)(a.drv_frames - la.drv_frames),
                (double)(a.drv_ticks - la.drv_ticks) / 40500.0 / (double)(a.drv_frames - la.drv_frames),
                (unsigned long long)(a.drv_claims - la.drv_claims), (unsigned long long)(a.drv_inline - la.drv_inline),
                (unsigned long long)(a.drv_waits - la.drv_waits), (double)(a.drv_wait_ticks - la.drv_wait_ticks) / 40500.0);
    la = a;
    /* No VI for a whole period: the game's thread is stuck. Say where. */
    static uint64_t stall_t; /* when the previous status ran */
    if (stall_t && rre_sched_stats.vi_count == last_vi) {
        uint32_t f = rec_cur_fn;
        const char *w = (const char *)rre_host_wait;
        rre_log("status: STALLED: no VI for %.1f s; guest in %08X %s, depth %d; host wait: %s; idle flag %d; "
                "disc reader %d; GPU queue %u KB\n",
                (double)(now - stall_t) / 40.5e6, (unsigned)f, name_of(f), (int)rec_prof_depth, w ? w : "none",
                (int)rre_guest_idle, rre_dvd_reading(), (unsigned)(rre_gpu_queued() >> 10));
    }
    stall_t = now;
    /* GPU thread time split, % of wall time since the last status */
    /* gx_prof counts samples on the Vita (see gx_phase in gx.h) */
    static uint64_t last_prof[GXP_N], last_t, last_ticks;
    double span = last_t ? (double)(gx_prof_ticks - last_ticks) : 0;
    last_ticks = gx_prof_ticks;
    if (span > 0) {
        double p[GXP_N];
        for (int i = 0; i < GXP_N; i++)
            p[i] = (double)(gx_prof[i] - last_prof[i]) * 100.0 / span;
        rre_log("status: GPU thread %% of time: vertices %.0f (loading %.0f), textures %.0f (hashing %.0f, decoding %.0f, "
                "uploading %.0f), GL draws %.0f (packing %.0f, GL calls %.0f), copies %.0f, presenting %.0f, "
                "commands %.0f\n",
                p[GXP_VERTS], p[GXP_VLOAD], p[GXP_TEX], p[GXP_TEX] - p[GXP_TDECODE] - p[GXP_TUPLOAD], p[GXP_TDECODE],
                p[GXP_TUPLOAD], p[GXP_DRAW] - p[GXP_TEX], p[GXP_EMIT], p[GXP_FLUSH], p[GXP_COPY] - p[GXP_PRESENT],
                p[GXP_PRESENT], p[GXP_PARSE]);
    }
    rre_direct_status();
    rre_chip_status(last_t ? (double)(now - last_t) / 40.5e3 : 0, (unsigned)(gx_stats.xfb_copies - last_present));
    static uint64_t last_unused;
    if (gx_stats.gpu_copies_unused != last_unused)
        rre_log("status: %llu texture copies were replaced without being used\n",
                (unsigned long long)(gx_stats.gpu_copies_unused - last_unused));
    last_unused = gx_stats.gpu_copies_unused;
    /* The intro movie: pictures converted for display, and macroblocks rebuilt
     * (512x448 is 896 macroblocks a picture), so its own frame rate is plain */
    static uint64_t last_pics, last_mbs;
    static uint64_t last_bd[2], last_rb[2], last_torn;
    if (rre_movie_pictures != last_pics || rre_movie_mbs != last_mbs) {
        double bd0 = (double)(rre_movie_bands[0] - last_bd[0]), bd1 = (double)(rre_movie_bands[1] - last_bd[1]);
        double rb0 = (double)(rre_movie_mb_rebuilt[0] - last_rb[0]), rb1 = (double)(rre_movie_mb_rebuilt[1] - last_rb[1]);
        rre_log("status: movie: %.1f pictures/s shown, %.1f decoded (%llu macroblocks); helper threads did "
                "%.0f%% of colour conversion bands, %.0f%% of macroblock rebuilds; %llu pictures to the GPU; "
                "%llu decoded in more than 1/30 s, longest %.1f ms\n",
                (double)(rre_movie_pictures - last_pics) / 5.0, (double)(rre_movie_mbs - last_mbs) / 896.0 / 5.0,
                (unsigned long long)(rre_movie_mbs - last_mbs), bd0 + bd1 > 0 ? bd1 * 100.0 / (bd0 + bd1) : 0.0,
                rb0 + rb1 > 0 ? rb1 * 100.0 / (rb0 + rb1) : 0.0,
                (unsigned long long)(gx_stats.tex_rewrites - last_torn), (unsigned long long)rre_movie_slow_pictures,
                (double)rre_movie_longest_tb / 40500.0);
        rre_movie_slow_pictures = 0, rre_movie_longest_tb = 0;
    }
    last_torn = gx_stats.tex_rewrites;
    last_bd[0] = rre_movie_bands[0], last_bd[1] = rre_movie_bands[1];
    last_rb[0] = rre_movie_mb_rebuilt[0], last_rb[1] = rre_movie_mb_rebuilt[1];
    /* where the guest's time goes besides translated code, % of wall time since the
     * last status: the native movie decoder and colour conversion, time beyond 2 ms
     * in long gaps between event checks, and guest thread hand-overs */
    static uint64_t last_slice, last_yuv, last_late, last_sw_us, last_sw, last_mbw, last_yw;
    RreSchedStats *s = &rre_sched_stats;
    double wall = last_t ? (double)(now - last_t) : 0;
    if (wall > 0) {
        uint64_t sw = s->switches - last_sw;
        rre_log("status: guest %% of time: movie slices %.0f (waiting for helpers %.0f), colour conversion %.0f "
                "(waiting %.0f); event checks %.0f%% late "
                "(longest gap %.1f ms, ending in %08X %s); %llu thread switches, %.0f%% of time, longest %u us\n",
                (double)(rre_movie_slice_tb - last_slice) * 100.0 / wall,
                (double)(rre_movie_mb_wait_tb - last_mbw) * 100.0 / wall,
                (double)(rre_movie_yuv_tb - last_yuv) * 100.0 / wall,
                (double)(rre_movie_yuv_wait_tb - last_yw) * 100.0 / wall,
                (double)(s->gap_late - last_late) * 100.0 / wall, (double)s->gap_max / 40.5e3, (unsigned)s->gap_fn,
                name_of(s->gap_fn), (unsigned long long)sw, (double)(s->switch_us - last_sw_us) * 40.5 * 100.0 / wall,
                (unsigned)s->switch_max_us);
    }
    /* disc reads (on the reader thread): count, time from start to completion */
    static uint32_t last_reads;
    static uint64_t last_rd_ticks;
    uint32_t nreads;
    uint64_t nbytes, rd_ticks, rd_long;
    rre_dvd_stats(&nreads, &nbytes);
    rre_dvd_read_times(&rd_ticks, &rd_long);
    if (nreads != last_reads)
        rre_log("status: disc: %u reads, %.0f ms in all, longest %.1f ms\n", nreads - last_reads,
                (double)(rd_ticks - last_rd_ticks) / 40.5e3, (double)rd_long / 40.5e3);
    last_reads = nreads, last_rd_ticks = rd_ticks;
    last_slice = rre_movie_slice_tb, last_yuv = rre_movie_yuv_tb, last_late = s->gap_late;
    last_mbw = rre_movie_mb_wait_tb, last_yw = rre_movie_yuv_wait_tb;
    last_sw_us = s->switch_us, last_sw = s->switches;
    s->gap_max = 0, s->switch_max_us = 0;
    last_pics = rre_movie_pictures, last_mbs = rre_movie_mbs;
    memcpy(last_prof, gx_prof, sizeof last_prof);
    last_batches = gx_stats.gl_batches, last_verts = gx_stats.verts, last_states = gx_stats.states;
    static uint64_t last_vcv, last_vcb, last_vcs, last_v2, last_vck, last_vcn;
    if (gx_stats.vc_verts != last_vcv)
        rre_log("status: vertex cache: %.0f%% of vertices drawn from it (%.0f%% lit afresh; %.0f%% sent, the rest repeats), %llu runs stored, %llu found changed; heap %u MB in use\n",
                (double)(gx_stats.vc_verts - last_vcv) * 100.0 / (double)(gx_stats.verts - last_v2 + 1),
                (double)(gx_stats.vc_kept - last_vck) * 100.0 / (double)(gx_stats.verts - last_v2 + 1),
                (double)(gx_stats.vc_sent - last_vcn) * 100.0 / (double)(gx_stats.vc_verts - last_vcv),
                (unsigned long long)(gx_stats.vc_builds - last_vcb), (unsigned long long)(gx_stats.vc_stale - last_vcs),
                (unsigned)(mallinfo().uordblks >> 20));
    last_vck = gx_stats.vc_kept, last_vcn = gx_stats.vc_sent;
    last_vcv = gx_stats.vc_verts, last_vcb = gx_stats.vc_builds, last_vcs = gx_stats.vc_stale, last_v2 = gx_stats.verts;
    last_t = now;
    last_present = gx_stats.xfb_copies, last_vi = rre_sched_stats.vi_count;
    last_draws = gx_stats.draws, last_tc = gx_stats.tex_copies;
}

static int sampler(SceSize args, void *argp)
{
    (void)args, (void)argp;
    for (unsigned tick = 1;; tick++) {
        sceKernelDelayThread(1000);
        if (tick % 5000 == 0)
            status();
        int ph = gx_phase;
        gx_prof_ticks++;
        rre_chip_sample();
        if (ph >= 0 && ph < GXP_N) {
            gx_prof[ph]++;
            if (ph == GXP_TDECODE || ph == GXP_TUPLOAD)
                gx_prof[GXP_TEX]++, gx_prof[GXP_DRAW]++;
            else if (ph == GXP_TEX)
                gx_prof[GXP_DRAW]++;
            else if (ph == GXP_PRESENT)
                gx_prof[GXP_COPY]++;
            else if (ph == GXP_VLOAD)
                gx_prof[GXP_VERTS]++;
            else if (ph == GXP_FLUSH || ph == GXP_EMIT)
                gx_prof[GXP_DRAW]++;
        }
        total++;
        uint32_t a = rec_cur_fn;
        if (rre_guest_idle || !a) {
            idle++;
            outside += !rre_guest_idle;
        } else {
            bump(slot_addr, slot_count, a);
            /* each function on the chain once (recursion counts once) */
            int32_t d = rec_prof_depth;
            if (d > REC_PROF_DEPTH)
                d = REC_PROF_DEPTH;
            uint32_t seen[REC_PROF_DEPTH];
            int ns = 0;
            for (int32_t i = 0; i < d; i++) {
                uint32_t f = rec_prof_stack[i];
                int dup = !f;
                for (int j = 0; j < ns && !dup; j++)
                    dup = seen[j] == f;
                if (!dup) {
                    seen[ns++] = f;
                    bump(inc_addr, inc_count, f);
                }
            }
        }
        if (total >= 10000)
            report();
    }
    return 0;
}
#endif

void rre_vita_profiler_start(void)
{
#ifdef REC_PROFILE
    SceUID t = sceKernelCreateThread("rre_prof", sampler, 0x10000100 - 10, 0x4000, 0, CORE2, NULL);
    if (t >= 0)
        sceKernelStartThread(t, 0, NULL);
#endif
}
