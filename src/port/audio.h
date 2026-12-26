/* Audio: AI clock and host-side AX DSP mixing (hle_audio.c). */
#ifndef RRE_AUDIO_H
#define RRE_AUDIO_H

#include <stddef.h>
#include <stdint.h>

#include "ppc_runtime.h"

/* Called from the interrupt loop with the current timebase: raises the AI DMA
 * interrupt every 5 ms while the game has AI DMA running. */
void rre_audio_poll(uint64_t now);
/* Timebase of the next AI interrupt, or 0 if AI DMA is off (for idle sleeping). */
uint64_t rre_audio_next_event(void);

/* Provided by the host (weak no-op default): one mixed frame of 32 kHz stereo,
 * interleaved L/R, `frames` sample pairs (160 per 5 ms frame). */
void rre_audio_output(const int16_t *stereo, int frames);

typedef struct {
    uint64_t frames;     /* AX frames mixed */
    uint64_t dropped;    /* AI periods skipped because the host fell behind */
    uint32_t max_voices; /* most voices playing in one frame */
    uint32_t bad_format; /* voices stopped for an unknown sample format */
    uint64_t mix_ticks;  /* time spent mixing (DSP work), timebase ticks */
    uint64_t ai_held;    /* AI periods held back: the previous interrupt not yet handled */
    uint64_t fx_ticks;   /* time in the game's reverb (native), timebase ticks */
    uint64_t fx_calls;
    uint64_t join_waits; /* times the game's thread found the mixer still busy */
    uint64_t join_ticks; /* and how long it waited, timebase ticks */
    uint64_t ai_deferred; /* checks that found a frame due but the mixer busy */
    /* the sound driver on the mixer's thread (hle_audio.c, "The sound driver") */
    uint64_t drv_frames;  /* frames it ran there */
    uint64_t drv_inline;  /* races' frames it did not: the game was inside the sound library */
    uint64_t drv_claims;  /* frames the game's thread took back before they had started */
    uint64_t drv_waits;   /* times the game's thread waited for one */
    uint64_t drv_wait_ticks, drv_ticks; /* how long it waited, and how long the frames took */
} RreAudioStats;
extern RreAudioStats rre_audio_stats;
extern Cpu rre_sound_cpu;    /* the CPU state of the sound driver on the mixer's thread */
extern int rre_sound_thread; /* where that is used: 0 nowhere, 1 in races, 2 always */

/* One line on the game's sound library (effects, music streams) for the status
 * log; the counts are since the previous call. */
void rre_audio_game_state(char *buf, size_t size);

#endif
