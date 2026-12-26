/*
 * PS Vita host: boots the recompiled game from the disc (image or extracted) on the memory card.
 *
 *   ux0:data/rre/ANY.iso the disc, or
 *   ux0:data/rre/sys/    main.dol, boot.bin, bi2.bin, fst.bin, apploader.img and
 *   ux0:data/rre/files/  the disc's files
 *   ux0:data/rre/log.txt this run's log
 *
 * Graphics: vitaGL on the GPU thread (gl_vita.c). Audio: audio_vita.c. Controls:
 * input_vita.c. Needs ur0:data/external/libshacccg.suprx (vitaGL compiles shaders
 * at run time; compiled shaders are cached in ux0:data/shader_cache).
 */
#include <psp2/kernel/processmgr.h>
#include <psp2/kernel/clib.h>
#include <psp2/power.h>
#include <psp2/rtc.h>
#include <psp2/apputil.h>
#include <dirent.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>

#include "../boot.h"
#include "../disc.h"
#include "../dvd.h"
#include "../hle.h"
#include "../audio.h"
#include "../gx/gx.h"
#include "../sched.h"
#include "vita_host.h"

#define DATA_DIR "ux0:data/rre"

/* Memory: guest RAM (32 MB) + ARAM (16 MB) + decoded textures + buffers. vitaGL
 * takes its GPU pools separately. Guest code runs deep call chains: big stacks. */
int _newlib_heap_size_user = 192 * 1024 * 1024;
unsigned int sceUserMainThreadStackSize = 8 * 1024 * 1024;

static FILE *log_file;
static SceUID log_mutex = -1;

void rre_log(const char *fmt, ...)
{
    char small[1024], *buf = small;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(small, sizeof small, fmt, ap);
    va_end(ap);
    if (n >= (int)sizeof small && (buf = malloc((size_t)n + 1)) != NULL) { /* e.g. a shader's source */
        va_start(ap, fmt);
        vsnprintf(buf, (size_t)n + 1, fmt, ap);
        va_end(ap);
    } else if (!buf) {
        buf = small;
    }
    sceClibPrintf("%s", buf); /* visible with a kernel debug-log plugin / vitacompanion */
    if (log_file) {
        if (log_mutex >= 0)
            sceKernelLockMutex(log_mutex, 1, NULL);
        fputs(buf, log_file);
        fflush(log_file);
        if (log_mutex >= 0)
            sceKernelUnlockMutex(log_mutex, 1);
    }
    if (buf != small)
        free(buf);
}

void rre_stop(int code)
{
    rre_log("stopped (%d)\n", code);
    if (log_file)
        fclose(log_file);
    sceKernelExitProcess(code);
    for (;;)
        ;
}

void ppc_unimpl(Cpu *c, uint32_t pc, uint32_t insn)
{
    (void)c;
    rre_log("unimplemented instruction %08X at %08X\n", insn, pc);
    rre_stop(2);
}

void ppc_missing(Cpu *c, uint32_t addr)
{
    (void)c;
    rre_log("call to untranslated address %08X\n", addr);
    rre_stop(3);
}

uint64_t ppc_timebase(void)
{
    /* Gekko timebase: 40.5 MHz; the process clock counts microseconds */
    return (uint64_t)sceKernelGetProcessTimeWide() * 81 / 2;
}

/* A frame reached the display (called on the GPU thread). */
void rre_gx_present(void)
{
    rre_vita_gl_present();
    /* every 120 displayed frames: speed (displayed fps, VI rate: 60 = full speed), audio health */
    uint64_t n = gx_display.count;
    static uint64_t t0, vi0, au0, dr0, un0, ov0, hd0, gpu0, mix0, sk0, fx0;
    if (n % 120 == 0) {
        const RreSchedStats *s = &rre_sched_stats;
        uint64_t t = sceKernelGetProcessTimeWide();
        double dt = t0 ? (double)(t - t0) / 1e6 : 0;
        if (dt > 0)
            rre_log("frame %llu: %.1f fps, VI %.1f/s, audio %.0f%% (%llu dropped, %llu underruns, %llu overflows, %llu held, %llu skips), "
                    "GPU thread %.0f%% busy, mixer %.0f%%, reverb %.1f%%, "
                    "%llu draws, %llu shaders (%llu failed), %llu texture uploads, idle %.1f s\n",
                    (unsigned long long)n, 120.0 / dt, (double)(s->vi_count - vi0) / dt,
                    (double)(rre_audio_stats.frames - au0) / 200.0 / dt * 100.0,
                    (unsigned long long)(rre_audio_stats.dropped - dr0),
                    (unsigned long long)(rre_audio_underruns - un0),
                    (unsigned long long)(rre_audio_overflows - ov0),
                    (unsigned long long)(rre_audio_stats.ai_held - hd0),
                    (unsigned long long)(rre_audio_skips - sk0),
                    (double)(rre_gpu_busy_ticks - gpu0) / 40.5e6 / dt * 100.0,
                    (double)(rre_audio_stats.mix_ticks - mix0) / 40.5e6 / dt * 100.0,
                    (double)(rre_audio_stats.fx_ticks - fx0) / 40.5e6 / dt * 100.0, (unsigned long long)gx_stats.draws,
                    (unsigned long long)gx_stats.shaders, (unsigned long long)gx_stats.shader_failures,
                    (unsigned long long)gx_stats.tex_uploads, (double)s->idle_us / 1e6);
        t0 = t, vi0 = s->vi_count, au0 = rre_audio_stats.frames, dr0 = rre_audio_stats.dropped;
        un0 = rre_audio_underruns, ov0 = rre_audio_overflows, gpu0 = rre_gpu_busy_ticks;
        mix0 = rre_audio_stats.mix_ticks, hd0 = rre_audio_stats.ai_held;
        sk0 = rre_audio_skips, fx0 = rre_audio_stats.fx_ticks;
    }
}

static int file_exists(const char *p)
{
    struct stat st;
    return stat(p, &st) == 0;
}

/* Setting: ux0:data/rre/race_draw_every.txt holds a digit, 1 to 4: draw 1 pass in
 * that many (see hle_race.c). Without the file a pass is left out when the GPU is
 * still busy with the last picture. */
static void read_race_setting(void)
{
    FILE *f = fopen(DATA_DIR "/race_draw_every.txt", "r");
    int n = 0;
    if (f) {
        if (fscanf(f, "%d", &n) != 1 || n < 1 || n > 4) {
            rre_log("race_draw_every.txt: expected a number from 1 to 4, ignored\n");
            n = 0;
        }
        fclose(f);
    }
    if (n)
        rre_race_draw_every = n, rre_race_adaptive = 0;
    if (rre_race_adaptive)
        rre_log("races: drawing when the GPU is free of the last picture\n");
    else
        rre_log("races: drawing 1 pass in %d\n", rre_race_draw_every);
}

/* Setting: ux0:data/rre/sound_thread.txt holds 0 (the game's sound driver stays on
 * the game's thread), 1 (on the mixer's thread in races, the default) or 2 (always). */
static void read_sound_setting(void)
{
    FILE *f = fopen(DATA_DIR "/sound_thread.txt", "r");
    int n = 0;
    if (f) {
        if (fscanf(f, "%d", &n) == 1 && n >= 0 && n <= 2)
            rre_sound_thread = n;
        else
            rre_log("sound_thread.txt: expected 0, 1 or 2, ignored\n");
        fclose(f);
    }
    rre_log("sound driver: %s\n", rre_sound_thread == 0   ? "on the game's thread"
                                  : rre_sound_thread == 1 ? "on the mixer's thread in races"
                                                          : "on the mixer's thread");
}

/* Setting: ux0:data/rre/resolution.txt holds a number, 1 to 3 (quarter steps,
 * such as 1.25): draw at that many times the game's resolution (gx_gl.c). Without
 * the file: 1. */
static void read_resolution_setting(void)
{
    FILE *f = fopen(DATA_DIR "/resolution.txt", "r");
    float n = 0;
    if (f) {
        if (fscanf(f, "%f", &n) != 1 || n < 1 || n > 3) {
            rre_log("resolution.txt: expected a number from 1 to 3, ignored\n");
            n = 0;
        }
        fclose(f);
    }
    if (n)
        gx_gl_scale = n;
}

/* Setting: ux0:data/rre/filter.txt holds "crt" or "none": a filter on
 * the picture as it reaches the screen (gx_gl.c). Without the file: none. */
static void read_filter_setting(void)
{
    static char name[64];
    FILE *f = fopen(DATA_DIR "/filter.txt", "r");
    if (!f)
        return;
    size_t n = fread(name, 1, sizeof name - 1, f);
    fclose(f);
    name[n] = 0;
    for (size_t i = 0; i < n; i++)
        if (name[i] >= 'A' && name[i] <= 'Z')
            name[i] = (char)(name[i] - 'A' + 'a');
    gx_gl_filter = name;
}

/* The game: the extracted disc's sys/ and files/ folders if they are there, else a disc
 * image with any name in DATA_DIR (one that can be used first, else any, for its
 * message). NULL: neither. */
static const char *find_disc(void)
{
    static char best[512];
    if (file_exists(DATA_DIR "/sys/main.dol") && file_exists(DATA_DIR "/files"))
        return DATA_DIR "/sys";
    DIR *d = opendir(DATA_DIR);
    if (!d)
        return NULL;
    struct dirent *e;
    while ((e = readdir(d))) {
        static const char *const ext[] = {".iso", ".gcm", ".rvz", ".ciso", ".gcz", ".wia"};
        const char *dot = strrchr(e->d_name, '.');
        int image = 0;
        for (unsigned i = 0; dot && i < sizeof ext / sizeof ext[0]; i++)
            image |= !strcasecmp(dot, ext[i]);
        if (!image)
            continue;
        char path[512];
        snprintf(path, sizeof path, DATA_DIR "/%s", e->d_name);
        int good = !rre_disc_problem(path);
        if (good || !best[0])
            snprintf(best, sizeof best, "%s", path);
        if (good)
            break;
    }
    closedir(d);
    return best[0] ? best : NULL;
}

/* Setting: ux0:data/rre/mipmaps.txt holding 0 turns off the textures' mip levels
 * (gx_gl.c), which are on without it. */
static void read_mipmap_setting(void)
{
    gx_gl_mipmaps = 1;
    FILE *f = fopen(DATA_DIR "/mipmaps.txt", "r");
    if (!f)
        return;
    int n = 1;
    if (fscanf(f, "%d", &n) == 1 && n == 0)
        gx_gl_mipmaps = 0;
    fclose(f);
}

/* Setting: ux0:data/rre/movies.txt holding 0 shows the movies as the game draws them,
 * without smoothing (gx_gl.c: movie_texture) */
static void read_movie_setting(void)
{
    FILE *f = fopen(DATA_DIR "/movies.txt", "r");
    if (!f)
        return;
    int n = 1;
    if (fscanf(f, "%d", &n) == 1 && n == 0)
        gx_gl_movie_smooth = 0;
    fclose(f);
}

/* Setting: ux0:data/rre/exact_colours.txt (any contents): every pixel in the TEV's
 * whole-number steps, much slower (gx_gl.c) */
static void read_exact_setting(void)
{
    FILE *f = fopen(DATA_DIR "/exact_colours.txt", "r");
    if (!f)
        return;
    fclose(f);
    gx_gl_exact_tev = 1;
}

/* Setting: ux0:data/rre/vitagl_draws.txt (any contents): every draw through vitaGL,
 * slower (draw_vita.c) */
static void read_draws_setting(void)
{
    FILE *f = fopen(DATA_DIR "/vitagl_draws.txt", "r");
    if (!f)
        return;
    fclose(f);
    rre_direct_off = 1;
}

/* Setting: ux0:data/rre/vertex_jobs.txt with a 0: the third core does no part of the
 * drawing (gx_jobs.c) */
static void read_jobs_setting(void)
{
    FILE *f = fopen(DATA_DIR "/vertex_jobs.txt", "r");
    if (!f)
        return;
    if (fgetc(f) == '0') {
        gx_jobs_on = 0;
        rre_log("vertex_jobs.txt: the GPU thread prepares the vertices alone\n");
    }
    fclose(f);
}

/* The filter chosen with Select + L (input_vita.c), for next time */
void rre_vita_filter_changed(int mode)
{
    FILE *f = fopen(DATA_DIR "/filter.txt", "w");
    if (f) {
        fputs(gx_gl_filter_name(mode), f);
        fclose(f);
    }
    rre_log("filter: %s (Select + L)\n", gx_gl_filter_name(mode));
}

/* Each start writes a new log.txt. Keep the last one that got into the game (a
 * start closed while shaders are prepared leaves a few KB) as log-prev.txt, so
 * opening the game again doesn't lose a race's log. */
static void keep_last_log(void)
{
    FILE *f = fopen(DATA_DIR "/log.txt", "r");
    if (!f)
        return;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fclose(f);
    if (size < 30000)
        return;
    remove(DATA_DIR "/log-prev.txt");
    rename(DATA_DIR "/log.txt", DATA_DIR "/log-prev.txt");
}

int main(void)
{
    scePowerSetArmClockFrequency(444);
    scePowerSetBusClockFrequency(222);
    scePowerSetGpuClockFrequency(222);
    scePowerSetGpuXbarClockFrequency(166);

    SceAppUtilInitParam init;
    SceAppUtilBootParam boot;
    memset(&init, 0, sizeof init);
    memset(&boot, 0, sizeof boot);
    sceAppUtilInit(&init, &boot);

    mkdir(DATA_DIR, 0777);
    log_mutex = sceKernelCreateMutex("rre_log", 0, 0, NULL);
    keep_last_log();
    log_file = fopen(DATA_DIR "/log.txt", "w");
    rre_log("rre-vita: R: Racing Evolution (GameCube) for PS Vita, unofficial port\n");

    read_race_setting();
    read_sound_setting();
    read_resolution_setting();
    read_filter_setting();
    read_mipmap_setting();
    read_movie_setting();
    read_exact_setting();
    read_draws_setting();
    read_jobs_setting();
    {
        FILE *f = fopen(DATA_DIR "/dump.txt", "r"); /* picture dumps (gx_gl.c) */
        if (f) {
            fclose(f);
            gx_gl_dump_prefix = DATA_DIR "/dump";
            rre_log("dump.txt: race pictures will be dumped\n");
        }
    }

    const char *sys = find_disc();
    if (!sys) {
        rre_log("no game data in " DATA_DIR "/\n");
        rre_vita_fatal("Game not found.\n\nCopy the ISO of your own disc to\n" DATA_DIR "/");
    }
    rre_log("disc: %s\n", sys);
    const char *problem = rre_disc_problem(sys);
    if (problem) {
        rre_log("disc: %s\n", problem);
        rre_vita_fatal(problem);
    }
    if (!file_exists("ur0:data/external/libshacccg.suprx") && !file_exists("ur0:data/libshacccg.suprx")) {
        rre_log("missing ur0:data/external/libshacccg.suprx\n");
        rre_vita_fatal("libshacccg.suprx not found.\n\nExtract it with ShaRKF00D (needed to compile shaders).");
    }

    uint32_t entry = rre_boot_load(sys);
    if (!entry || !rre_dvd_init(sys))
        rre_vita_fatal("Couldn't load the game. See " DATA_DIR "/log.txt");
    rre_vita_pin_main_thread();
    rre_audio_vita_init();
    rre_vita_profiler_start();
    rre_sched_init(&rre_cpu);
    gx_renderer = GX_RENDERER_GL;
    gx_gl_shader_list = DATA_DIR "/shaders.bin";
    rre_card_dir = DATA_DIR "/save"; /* memory card saves, one GCI file each */
    {
        /* the game's clock starts at the Vita's local date and time, as a
         * GameCube's starts at its own clock's (the date on saves) */
        SceDateTime t;
        if (sceRtcGetCurrentClockLocalTime(&t) >= 0 && t.year >= 2000) {
            int64_t days = 0;
            for (int y = 2000; y < t.year; y++)
                days += sceRtcIsLeapYear(y) ? 366 : 365;
            for (int m = 1; m < t.month; m++)
                days += sceRtcGetDaysInMonth(t.year, m);
            days += t.day - 1;
            rre_set_guest_date(days * 86400 + t.hour * 3600 + t.minute * 60 + t.second);
            rre_log("clock: the game's date is %04d-%02d-%02d %02d:%02d\n", t.year, t.month, t.day, t.hour, t.minute);
        }
    }
    rre_gx_init();
    rre_gx_wait_ready(); /* the game's clock must not run while shaders compile */

    rre_log("boot: calling entry point %08X\n", entry);
    ppc_call(&rre_cpu, entry);
    rre_log("entry point returned\n");
    rre_stop(0);
    return 0;
}
