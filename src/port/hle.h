/*
 * High-level emulation (HLE): replacing translated SDK functions with host code.
 *
 * Every translated function is weak, so defining one with the same name replaces
 * it everywhere, including calls from inside the translated code and indirect
 * calls through ppc_call. Write:
 *
 *     HLE(OSReport) { ... read args from c->r[3..10] / c->f[1..8] ...; c->r[3] = result; }
 *
 * The name must exist in rec_symbols.h (generated), so typos fail to compile.
 */
#ifndef RRE_HLE_H
#define RRE_HLE_H

#include <stdarg.h>
#include <stddef.h>
#include <stddef.h>

#include "ppc_runtime.h"
#include "rec_funcs.h"
#include "rec_symbols.h"

#define HLE(name) void REC_FN_##name(Cpu *c)

/* The original translated body of a function, for overrides that add behaviour:
 *     HLE(GXSetDrawDone) { HLE_ORIG(GXSetDrawDone)(c); ...extra... } */
#define HLE_ORIG(name) REC_ORIG_##name

/* Raise a processor-interface interrupt (PI_INTSR bits, e.g. 0x400 = PE finish).
 * It is delivered at the next safe point where the guest has interrupts enabled. */
void rre_raise_pi(uint32_t bits);
void rre_race_draw_done(void); /* PC: RRE_RACE_SLOW (hle_race.c) */

/* Store to a hardware register directly, bypassing device write semantics (e.g. to
 * set a write-1-to-clear status bit from host code). Guest stores use WR16/WR32. */
void rre_mmio_store(uint32_t a, uint32_t v, int size);

/* ARAM contents (16 MB), allocated on first use. */
uint8_t *rre_aram(void);
#define RRE_ARAM_SIZE 0x01000000u

/* Called at the start of each host thread the port creates, so the host can place
 * it (the Vita pins guest code to core 0 and the GPU thread to core 1). Weak no-op. */
/* Helpers (movie decoding and colour conversion) run on the GPU's and the audio's
 * cores below every other thread: a busy helper must never delay the audio
 * output or the GPU thread (the Vita does not time-slice threads of one priority) */
enum { RRE_THREAD_GUEST, RRE_THREAD_GPU, RRE_THREAD_AUDIO, RRE_THREAD_HELPER_CORE1, RRE_THREAD_HELPER_CORE2 };
void rre_host_thread_start(int role);

/* Time the GPU thread spent decoding and drawing, in timebase ticks (40.5 MHz). */
extern volatile uint64_t rre_gpu_busy_ticks;
extern unsigned rre_gx_out_len; /* bytes of GX commands gathered, and handing them over (hle_gx.c) */
void rre_gx_submit(void);
size_t rre_gpu_queued(void); /* bytes of GX commands waiting for the GPU thread */

/* Log to stdout (PC) or the debug log (Vita). */
void rre_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));

/* Intro movie progress (hle_movie.c): pictures converted for display, and
 * macroblocks rebuilt (intra, predicted and bidirectional) */
extern volatile uint64_t rre_movie_pictures, rre_movie_mbs;
/* host time (timebase ticks) in the native slice decoder and the colour conversion */
extern volatile uint64_t rre_movie_slice_tb, rre_movie_yuv_tb;
/* of those, time the game's thread waited for the helper threads */
extern volatile uint64_t rre_movie_yuv_wait_tb, rre_movie_mb_wait_tb;
/* Work shares: colour conversion bands and rebuilt macroblocks, [0] by the
 * game's thread, [1] by the helper threads */
extern volatile uint64_t rre_movie_bands[2], rre_movie_mb_rebuilt[2];
/* pictures whose decoding took longer than 1/30 s, and the longest (timebase ticks; reset by the status) */
extern volatile uint64_t rre_movie_slow_pictures, rre_movie_longest_tb;
/* What the game's thread is waiting for in host code, if anything (for the stall
 * report: the status thread prints it when no VI comes for a whole period) */
extern volatile const char *rre_host_wait;
/* The movie's colour conversion runs in the background (hle_movie.c): pending,
 * since when (timebase), and a wait for it to finish (game thread) */
extern volatile int rre_movie_yuv_pending;
extern volatile uint64_t rre_movie_yuv_t0;
void rre_movie_yuv_quiesce(void);
/* Has the last event check been more than 2 ms ago? (hle_sched.c; native code
 * that runs long calls ppc_poll itself when it is) */
int rre_sched_poll_due(void);

/* Races (hle_race.c): draw one main-loop pass out of this many (1 = all, as the
 * game does); passes made in races, and those that were drawn. The game may still
 * drop a drawn pass when the GPU is busy. */
/* Start the game's clock at this local date and time, in seconds since 2000-01-01
 * (hle_card.c): the date on saves and anything else the game dates. */
void rre_set_guest_date(int64_t seconds_since_2000);
extern const char *rre_card_dir; /* the memory card's folder (hle_card.c); NULL: no card */
extern int rre_race_draw_every;
extern int rre_race_adaptive; /* races: leave out passes while the GPU is busy (hle_race.c) */
extern volatile uint32_t rre_race_waits[4]; /* hle_race.c */
extern int rre_race_short_waits; /* races behind: wait for other threads only while they have work */
extern volatile uint64_t rre_race_short_ticks;
extern int rre_race_catch_up;      /* races: at most this many lost VIs are made up for */
extern int rre_race_early;         /* races: a picture may be ready this many us before the GPU is (0: as before) */
extern volatile uint64_t rre_race_pic_ticks, rre_race_age_ticks, rre_race_ages;
extern int rre_race_keep_up;       /* races: this many VIs behind, passes leave the drawing out (0: never) */
extern volatile uint64_t rre_race_left_out_late;
extern int rre_race_reflect_every; /* races: draw the car reflections in 1 picture of N */
extern volatile uint64_t rre_race_left_out_wrongly;
extern volatile uint64_t rre_race_sent, rre_race_gpu_us, rre_race_pass_us;
extern volatile uint64_t rre_race_passes, rre_race_drawn;

/* Read a NUL-terminated string from GameCube memory (truncated to n-1 chars). */
void hle_read_str(uint32_t addr, char *out, size_t n);

/* printf-style formatting of a GameCube varargs call: format string at fmt_addr,
 * integer args from GPR first_gpr upwards, floats from f1 upwards. */
void hle_format(Cpu *c, uint32_t fmt_addr, int first_gpr, char *out, size_t n);

#endif
