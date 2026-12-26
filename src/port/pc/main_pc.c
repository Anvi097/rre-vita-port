/*
 * PC host for the recompiled game: boots main.dol's translated code under a
 * debugger-friendly harness.
 *
 *   rre_pc [--sys extracted/GC/sys] [--timeout SECONDS] [--trace-new] [--selftest]
 *
 * --selftest exercises guest threads at main before the game starts (selftest.c).
 * --press / --keys give controller 1 input (see input_pc.c).
 * --trace-new prints every function the first time it runs (a boot log).
 * On a timeout, crash or unimplemented instruction it prints the last 64
 * functions entered, with names, plus thread/interrupt statistics.
 */
#define _GNU_SOURCE /* dladdr, REG_RIP */
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "../boot.h"
#include "../disc.h"
#include "../dvd.h"
#include "../hle.h"
#include "../audio.h"
#include "../gx/gx.h"
#include "../sched.h"
#include "gl_pc.h"
#include "input_pc.h"
#include "png_write.h"

void rre_gx_init(void);
/* Wait until the renderer is up (seconds when it prepares remembered shaders). */
void rre_gx_wait_ready(void);

/* RRE_PROF=1: sample the program counter 1000x per CPU second; on exit write
 * build/port-pc/prof.txt (offsets into the executable, for addr2line). */
#include <dlfcn.h>
#include <sys/time.h>
#include <ucontext.h>
/* call-chain sampler of PC profiling builds (pc/prof_pc.c; does nothing otherwise) */
void rre_pc_profiler_start(void);
void rre_pc_profiler_report(void);
#define PROF_MAX (1 << 20)
static uintptr_t *prof_pc;
static volatile unsigned prof_n;

static void on_prof(int sig, siginfo_t *si, void *uc)
{
    (void)sig, (void)si;
    unsigned i = __atomic_fetch_add(&prof_n, 1, __ATOMIC_RELAXED);
    if (i < PROF_MAX)
        prof_pc[i] = (uintptr_t)((ucontext_t *)uc)->uc_mcontext.gregs[REG_RIP];
}

static void prof_start(void)
{
    if (!getenv("RRE_PROF"))
        return;
    prof_pc = calloc(PROF_MAX, sizeof *prof_pc);
    struct sigaction sa = {0};
    sa.sa_sigaction = on_prof;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigaction(SIGPROF, &sa, NULL);
    struct itimerval it = {{0, 1000}, {0, 1000}};
    setitimer(ITIMER_PROF, &it, NULL);
}

static void prof_dump(void)
{
    if (!prof_pc)
        return;
    struct itimerval off = {{0, 0}, {0, 0}};
    setitimer(ITIMER_PROF, &off, NULL);
    Dl_info di;
    uintptr_t base = dladdr((void *)prof_start, &di) ? (uintptr_t)di.dli_fbase : 0;
    FILE *f = fopen("build/port-pc/prof.txt", "w");
    if (!f)
        return;
    unsigned n = prof_n < PROF_MAX ? prof_n : PROF_MAX;
    for (unsigned i = 0; i < n; i++)
        fprintf(f, "%lx\n", (unsigned long)(prof_pc[i] - base));
    fclose(f);
}

/* --wav FILE: record the mixed audio (32 kHz stereo 16-bit). */
static FILE *wav;
static uint32_t wav_frames;

static void wav_put32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v, p[1] = (uint8_t)(v >> 8), p[2] = (uint8_t)(v >> 16), p[3] = (uint8_t)(v >> 24); }

static void wav_header(void)
{
    uint8_t h[44] = "RIFF....WAVEfmt ....\x01\x00\x02\x00........\x04\x00\x10\x00data....";
    wav_put32(h + 4, 36 + wav_frames * 4);
    wav_put32(h + 16, 16);
    wav_put32(h + 24, 32000);
    wav_put32(h + 28, 32000 * 4);
    wav_put32(h + 40, wav_frames * 4);
    fseek(wav, 0, SEEK_SET);
    fwrite(h, 1, 44, wav);
    fseek(wav, 0, SEEK_END);
}

void rre_audio_output(const int16_t *stereo, int frames)
{
    if (!wav)
        return;
    uint8_t buf[2 * 2 * 160];
    for (int i = 0; i < 2 * frames && i < 320; i++)
        buf[2 * i] = (uint8_t)stereo[i], buf[2 * i + 1] = (uint8_t)((uint16_t)stereo[i] >> 8);
    fwrite(buf, 4, (size_t)frames, wav);
    wav_frames += (uint32_t)frames;
}

static void wav_close(void)
{
    if (!wav)
        return;
    wav_header();
    fclose(wav);
    wav = NULL;
}

static const char *shot_dir = "build/port-pc/frames";
static int shot_every = 60;
static uint64_t shot_from, shot_to = UINT64_MAX; /* --shots-from/--shots-to: only frames in this range */

/* A frame reached the display: save every Nth one, and keep latest.png current. */
void rre_gx_present(void)
{
    char path[512];
    uint64_t n = gx_display.count;
    if (gx_renderer == GX_RENDERER_GL)
        rre_pc_gl_present();
    if (n % 60 == 0) {
        static struct timespec t0;
        struct timespec t;
        clock_gettime(CLOCK_MONOTONIC, &t);
        if (!t0.tv_sec)
            t0 = t;
        struct timespec cpu;
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &cpu);
        rre_log("frame %llu: %.2f s, cpu %.2f s, idle %.2f s, VI %llu, %llu draws (%llu GL calls), %llu triangles, %.1f Mpx, "
                "%llu shaders, %llu texture uploads (%llu evictions, %llu rewrites, %llu checks, %llu missed), %llu texture copies (%llu on the GPU, used %llu times)\n",
                (unsigned long long)n, (double)(t.tv_sec - t0.tv_sec) + (double)(t.tv_nsec - t0.tv_nsec) / 1e9,
                (double)cpu.tv_sec + (double)cpu.tv_nsec / 1e9, (double)rre_sched_stats.idle_us / 1e6,
                (unsigned long long)rre_sched_stats.vi_count, (unsigned long long)gx_stats.draws,
                (unsigned long long)gx_stats.gl_batches, (unsigned long long)gx_stats.tris, (double)gx_stats.pixels / 1e6,
                (unsigned long long)gx_stats.shaders, (unsigned long long)gx_stats.tex_uploads,
                (unsigned long long)gx_stats.tex_evictions, (unsigned long long)gx_stats.tex_rewrites,
                (unsigned long long)gx_stats.tex_checks, (unsigned long long)gx_stats.tex_missed,
                (unsigned long long)gx_stats.tex_copies, (unsigned long long)gx_stats.gpu_copies,
                (unsigned long long)gx_stats.gpu_copy_hits);
    }
    int burst = rre_shot_burst > 0;
    rre_shot_burst -= burst;
    if (burst || (shot_every > 0 && n % (uint64_t)shot_every == 0 && n >= shot_from && n <= shot_to)) {
        snprintf(path, sizeof path, "%s/f%06llu.png", shot_dir, (unsigned long long)n);
        png_write_rgba(path, gx_display.rgba, gx_display.w, gx_display.h);
    }
    if (n % 10 == 0) {
        snprintf(path, sizeof path, "%s/latest.png", shot_dir);
        png_write_rgba(path, gx_display.rgba, gx_display.w, gx_display.h);
    }
}

extern const struct { uint32_t addr; const char *name; } rec_names[];
extern const unsigned rec_name_count;

static int      trace_new;
static uint32_t ring[256];
static uint32_t ring_pos;
static uint64_t enter_count;
static uint8_t *seen;

void rre_log(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    fflush(stdout);
}

static int name_index(uint32_t addr)
{
    unsigned lo = 0, hi = rec_name_count;
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        if (rec_names[mid].addr < addr)
            lo = mid + 1;
        else
            hi = mid;
    }
    return (lo < rec_name_count && rec_names[lo].addr == addr) ? (int)lo : -1;
}
static const char *name_of(uint32_t addr)
{
    int i = name_index(addr);
    return i >= 0 ? rec_names[i].name : "?";
}

/* RRE_CALL_LOG=file: which translated functions run after which in races, for the
 * Vita's code layout (tools/recomp/hot_order.py). Lines: "previous current count". */
#define EDGE_MAX (1u << 18)
static struct { uint32_t from, to; uint64_t n; } *edges;
static uint32_t edge_prev;

static void edge_count(uint32_t addr)
{
    if (rre_race_passes < 200) /* past the start of a race */
        return;
    uint32_t h = ((edge_prev >> 2) * 2654435761u) ^ ((addr >> 2) * 40503u);
    for (uint32_t i = 0; edge_prev && i < EDGE_MAX; i++) {
        uint32_t s = (h + i) & (EDGE_MAX - 1);
        if (!edges[s].n)
            edges[s].from = edge_prev, edges[s].to = addr;
        if (edges[s].from == edge_prev && edges[s].to == addr) {
            edges[s].n++;
            break;
        }
    }
    edge_prev = addr;
}

static void edge_write(void)
{
    FILE *f = edges ? fopen(getenv("RRE_CALL_LOG"), "w") : NULL;
    if (!f)
        return;
    fprintf(f, "# passes %llu\n", (unsigned long long)rre_race_passes);
    for (uint32_t i = 0; i < EDGE_MAX; i++)
        if (edges[i].n)
            fprintf(f, "%08X %08X %llu\n", edges[i].from, edges[i].to, (unsigned long long)edges[i].n);
    fclose(f);
}

/* RRE_CALL_COUNT=FILE: calls of each translated function from race pass 300 to 900 */
static uint32_t call_count[0x2A0000 / 4];
static int call_counting; /* 1: waiting or counting */
#ifdef RRE_GCOV /* built with --coverage: the instructions' counts too */
void __gcov_reset(void);
void __gcov_dump(void);
#endif
static void count_call(uint32_t addr)
{
    if (rre_race_passes < 300)
        return;
#ifdef RRE_GCOV
    static int state;
    if (!state)
        state = 1, __gcov_reset();
    if (rre_race_passes >= 900)
        __gcov_dump();
#endif
    if (rre_race_passes < 900) {
        if (addr - 0x80000000u < sizeof call_count)
            call_count[(addr - 0x80000000u) / 4]++;
        return;
    }
    call_counting = 0;
    FILE *f = fopen(getenv("RRE_CALL_COUNT"), "w");
    for (uint32_t k = 0; f && k < sizeof call_count / 4; k++)
        if (call_count[k])
            fprintf(f, "%08X %u\n", 0x80000000u + k * 4, (unsigned)call_count[k]);
    if (f)
        fclose(f);
}

void rec_trace_enter(uint32_t addr)
{
    if (__builtin_expect(call_counting, 0))
        count_call(addr);
    if (edges)
        edge_count(addr);
    ring[ring_pos++ & 255] = addr;
    enter_count++;
    if (trace_new) {
        int i = name_index(addr);
        if (i >= 0 && !seen[i]) {
            seen[i] = 1;
            rre_log("  [new] %08X %s  (frame %llu)\n", addr, rec_names[i].name,
                    (unsigned long long)rre_sched_stats.vi_count);
        }
    }
}

static void dump_trace(const char *why)
{
    edge_write();
    rre_log("\n=== %s after %llu function entries; last functions entered (oldest first):\n", why,
            (unsigned long long)enter_count);
    unsigned n = ring_pos < 256 ? ring_pos : 256;
    for (unsigned i = ring_pos - n; i != ring_pos; i++)
        rre_log("  %08X %s\n", ring[i & 255], name_of(ring[i & 255]));
    Cpu *c = rre_sched_cpu();
    rre_log("  cpu: lr=%08X r1=%08X r3=%08X r4=%08X msr=%08X  thread=%08X\n", c->lr, c->r[1], c->r[3], c->r[4],
            c->msr, RD32(0x800000E4u));
    const RreSchedStats *s = &rre_sched_stats;
    rre_log("  sched: %llu VI retraces, %llu alarms, %u threads started, %llu switches, idle %.2f s\n",
            (unsigned long long)s->vi_count, (unsigned long long)s->alarm_count, s->fibers_created,
            (unsigned long long)s->switches, (double)s->idle_us / 1e6);
    rre_log("  sched: event checks %.2f s late in all (longest gap %.1f ms), thread switches %.3f s (longest %u us)\n",
            (double)s->gap_late / 40.5e6, (double)s->gap_max / 40.5e3, (double)s->switch_us / 1e6, s->switch_max_us);
    uint32_t dvd_reads;
    uint64_t dvd_bytes;
    rre_dvd_stats(&dvd_reads, &dvd_bytes);
    rre_log("  dvd: %u reads, %.1f MB\n", dvd_reads, (double)dvd_bytes / 1048576.0);
    const GxStats *g = &gx_stats;
    rre_log("  gx: %llu commands, %llu draws, %llu vertices, %llu triangles, %llu unknown, "
            "%llu display copies, %llu texture copies\n",
            (unsigned long long)g->cmds, (unsigned long long)g->draws, (unsigned long long)g->verts,
            (unsigned long long)g->tris, (unsigned long long)g->unknown_cmds, (unsigned long long)g->xfb_copies,
            (unsigned long long)g->tex_copies);
    rre_log("  vertex cache: %llu lit afresh from kept arrays; without repeats all came to %llu\n",
            (unsigned long long)g->vc_kept, (unsigned long long)g->vc_sent);
    rre_log("  vertex cache: %llu of %llu vertices drawn from it, %llu runs stored, %llu found changed; %llu draw states made; %llu texture copies never used\n",
            (unsigned long long)g->vc_verts, (unsigned long long)g->verts, (unsigned long long)g->vc_builds,
            (unsigned long long)g->vc_stale, (unsigned long long)g->states,
            (unsigned long long)g->gpu_copies_unused);
    rre_log("  guest threads: %.2f CPU seconds\n", rre_sched_guest_cpu());
    rre_log("  GPU thread seconds:vertices %.2f (loading %.2f), textures %.2f, GL draws %.2f, copies %.2f, "
            "presenting %.2f; mixer %.2f\n",
            (double)gx_prof[GXP_VERTS] / 40.5e6, (double)gx_prof[GXP_VLOAD] / 40.5e6, (double)gx_prof[GXP_TEX] / 40.5e6,
            (double)(gx_prof[GXP_DRAW] - gx_prof[GXP_TEX]) / 40.5e6,
            (double)(gx_prof[GXP_COPY] - gx_prof[GXP_PRESENT]) / 40.5e6, (double)gx_prof[GXP_PRESENT] / 40.5e6,
            (double)rre_audio_stats.mix_ticks / 40.5e6);
    rre_log("  audio: %llu frames mixed, %llu periods dropped; the game waited for the mixer %llu times, "
            "frames put off for it at %llu checks\n",
            (unsigned long long)rre_audio_stats.frames, (unsigned long long)rre_audio_stats.dropped,
            (unsigned long long)rre_audio_stats.join_waits, (unsigned long long)rre_audio_stats.ai_deferred);
    rre_log("  sound driver: %llu frames on the mixer's thread (%.3f s in all), %llu taken back, %llu on the game's; "
            "the game waited %llu times, %.1f ms in all\n",
            (unsigned long long)rre_audio_stats.drv_frames, (double)rre_audio_stats.drv_ticks / 40.5e6,
            (unsigned long long)rre_audio_stats.drv_claims, (unsigned long long)rre_audio_stats.drv_inline,
            (unsigned long long)rre_audio_stats.drv_waits, (double)rre_audio_stats.drv_wait_ticks / 40500.0);
    rre_log("  texture seconds: decoding %.2f, uploading %.2f; movie: %llu pictures shown, %llu macroblocks "
            "(%.0f pictures)\n",
            (double)gx_prof[GXP_TDECODE] / 40.5e6, (double)gx_prof[GXP_TUPLOAD] / 40.5e6,
            (unsigned long long)rre_movie_pictures, (unsigned long long)rre_movie_mbs, (double)rre_movie_mbs / 896.0);
    rre_log("  movie seconds: slices %.3f, colour conversion %.3f\n", (double)rre_movie_slice_tb / 40.5e6,
            (double)rre_movie_yuv_tb / 40.5e6);
    const RreAudioStats *a = &rre_audio_stats;
    rre_log("  audio: %llu frames mixed (%.1f s), %llu dropped, up to %u voices, %u bad formats\n",
            (unsigned long long)a->frames, (double)a->frames / 200.0, (unsigned long long)a->dropped, a->max_voices,
            a->bad_format);
    wav_close();
    if (rre_race_passes) {
        rre_log("race: %llu passes, %llu drawn, %llu left out while the GPU was already free, %llu to keep up\n", (unsigned long long)rre_race_passes,
                (unsigned long long)rre_race_drawn, (unsigned long long)rre_race_left_out_wrongly,
                (unsigned long long)rre_race_left_out_late);
        rre_log("race: %llu drawn passes sent their picture\n", (unsigned long long)rre_race_sent);
    }
    char snd[600];
    rre_audio_game_state(snd, sizeof snd);
    rre_log("sound: %s\n", snd);
    prof_dump();
    rre_pc_profiler_report();
    if (gx_display.count) {
        char path[512];
        snprintf(path, sizeof path, "%s/latest.png", shot_dir);
        png_write_rgba(path, gx_display.rgba, gx_display.w, gx_display.h);
    }
}

/* Stop the run: every exit goes through here (any host thread may call it). */
void rre_stop(int code)
{
    rre_log("stopped (%d)\n", code);
    rre_input_shutdown();
    fflush(stdout);
    _exit(code);
}

void ppc_unimpl(Cpu *c, uint32_t pc, uint32_t insn)
{
    (void)c;
    rre_log("unimplemented instruction %08X at %08X\n", insn, pc);
    dump_trace("unimplemented instruction");
    rre_stop(2);
}
void ppc_missing(Cpu *c, uint32_t addr)
{
    (void)c;
    rre_log("call to untranslated address %08X\n", addr);
    dump_trace("missing function");
    rre_stop(3);
}
uint64_t ppc_timebase(void)
{
    /* Gekko timebase runs at bus clock / 4 = 40.5 MHz */
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 40500000ull + (uint64_t)ts.tv_nsec * 405 / 10000;
}

static void on_signal(int sig)
{
    dump_trace(sig == SIGALRM ? "timeout" : sig == SIGINT ? "interrupted" : "crash (signal)");
    rre_input_shutdown();
    _exit(sig == SIGALRM ? 124 : 128 + sig);
}

int main(int argc, char **argv)
{
    const char *sys = "extracted/GC/sys";
    int timeout = 10, want_keys = 0;
    gx_renderer = GX_RENDERER_GL; /* default; --renderer sw for the reference renderer */
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--sys") && i + 1 < argc)
            sys = argv[++i];
        else if (!strcmp(argv[i], "--timeout") && i + 1 < argc)
            timeout = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--trace-new"))
            trace_new = 1;
        else if (!strcmp(argv[i], "--selftest"))
            rre_selftest = 1;
        else if (!strcmp(argv[i], "--press") && i + 1 < argc) {
            if (!rre_input_add_press(argv[++i])) {
                fprintf(stderr, "bad --press '%s' (expected e.g. START@300 or A|DOWN@420+30)\n", argv[i]);
                return 1;
            }
        } else if (!strcmp(argv[i], "--keys"))
            want_keys = 1;
        else if (!strcmp(argv[i], "--shots") && i + 1 < argc)
            shot_every = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--shots-from") && i + 1 < argc)
            shot_from = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--shots-to") && i + 1 < argc)
            shot_to = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--shot-dir") && i + 1 < argc)
            shot_dir = argv[++i];
        else if (!strcmp(argv[i], "--wav") && i + 1 < argc) {
            wav = fopen(argv[++i], "wb");
            if (!wav) {
                fprintf(stderr, "can't write %s\n", argv[i]);
                return 1;
            }
            wav_header();
        } else if (!strcmp(argv[i], "--renderer") && i + 1 < argc) {
            const char *r = argv[++i];
            if (!strcmp(r, "gl"))
                gx_renderer = GX_RENDERER_GL;
            else if (!strcmp(r, "sw"))
                gx_renderer = GX_RENDERER_SW;
            else {
                fprintf(stderr, "--renderer: gl or sw\n");
                return 1;
            }
        } else if (!strcmp(argv[i], "--hidden"))
            rre_pc_hidden = 1;
        else {
            fprintf(stderr, "usage: %s [--sys DIR|ISO] [--timeout S] [--trace-new] [--selftest] "
                            "[--press BUTTONS@FRAME[+N]]... [--keys] [--shots EVERY_N_FRAMES] [--shots-from FRAME] [--shots-to FRAME] [--shot-dir DIR] [--wav FILE] "
                            "[--renderer gl|sw] [--hidden]\n",
                    argv[0]);
            return 1;
        }
    }
    seen = calloc(rec_name_count, 1);

    const char *problem = rre_disc_problem(sys);
    if (problem) {
        fprintf(stderr, "%s: %s\n", sys, problem);
        return 1;
    }
    uint32_t entry = rre_boot_load(sys);
    if (!entry)
        return 1;
    if (!rre_dvd_init(sys))
        return 1;
    rre_sched_init(&rre_cpu);
    if (getenv("RRE_CALL_LOG"))
        edges = calloc(EDGE_MAX, sizeof *edges);
    if (getenv("RRE_SCALE"))
        gx_gl_scale = (float)atof(getenv("RRE_SCALE")); /* drawing resolution, as resolution.txt on the Vita */
    gx_gl_filter = getenv("RRE_FILTER"); /* screen filter, as filter.txt on the Vita */
    gx_gl_mipmaps = getenv("RRE_MIPMAPS") && *getenv("RRE_MIPMAPS") == '1'; /* as mipmaps.txt on the Vita */
    if (getenv("RRE_MOVIE_SMOOTH"))
        gx_gl_movie_smooth = atoi(getenv("RRE_MOVIE_SMOOTH")); /* as movies.txt on the Vita */
    gx_gl_dump_prefix = getenv("RRE_DUMP"); /* picture dumps, as dump.txt on the Vita */
    rre_card_dir = getenv("RRE_SAVE_DIR"); /* memory card folder; unset: no card (the checks) */
    if (rre_card_dir) { /* with a card, the game's clock starts at the local date (as the Vita's) */
        time_t now = time(NULL);
        struct tm lt;
        localtime_r(&now, &lt);
        rre_set_guest_date((int64_t)now + lt.tm_gmtoff - 946684800);
    }
    gx_gl_shader_list = getenv("RRE_SHADER_LIST"); /* file; as ux0:data/rre/shaders.bin on the Vita */
    rre_gx_init();
    rre_gx_wait_ready();
    prof_start();
    rre_pc_profiler_start();
    call_counting = getenv("RRE_CALL_COUNT") != NULL;
    const char *rd = getenv("RRE_RACE_DRAW"); /* races: draw 1 pass in N (hle_race.c) */
    if (rd && atoi(rd) >= 1)
        rre_race_draw_every = atoi(rd), rre_race_adaptive = 0;
    const char *rf = getenv("RRE_REFLECT_EVERY"); /* races: car reflections in 1 picture of N */
    if (rf && atoi(rf) >= 1)
        rre_race_reflect_every = atoi(rf);
    const char *cu = getenv("RRE_RACE_CATCH_UP");
    if (cu)
        rre_race_catch_up = atoi(cu);
    const char *ku = getenv("RRE_RACE_KEEP_UP");
    if (ku)
        rre_race_keep_up = atoi(ku);
    const char *st = getenv("RRE_SOUND_THREAD"); /* 0, 1, 2: hle_audio.c */
    if (st)
        rre_sound_thread = atoi(st);
    const char *ea = getenv("RRE_RACE_EARLY"); /* microseconds; 0: as before */
    if (ea)
        rre_race_early = atoi(ea);
    const char *sw = getenv("RRE_RACE_SHORT_WAITS");
    if (sw)
        rre_race_short_waits = atoi(sw);
    {
        char cmd[600];
        snprintf(cmd, sizeof cmd, "mkdir -p '%s'", shot_dir);
        if (system(cmd) != 0)
            rre_log("warning: can't create %s\n", shot_dir);
    }
    if (want_keys)
        rre_input_enable_keys();

    signal(SIGALRM, on_signal);
    signal(SIGSEGV, on_signal);
    signal(SIGBUS, on_signal);
    signal(SIGINT, on_signal);
    if (timeout > 0)
        alarm((unsigned)timeout);

    rre_log("boot: calling entry point %08X (%s)\n", entry, name_of(entry));
    ppc_call(&rre_cpu, entry);
    dump_trace("entry point returned");
    return 0;
}
