/*
 * Audio output: the mixer's 32 kHz stereo frames (hle_audio.c) go through a ring
 * buffer to an output thread that converts them to 48 kHz (resample.c) and feeds
 * sceAudioOut. (A 32 kHz port left the conversion to the system, and the music
 * sounded muffled.) On underrun the thread plays silence; when full, the game's
 * newest frame is dropped, which keeps latency bounded.
 */
#include <psp2/audioout.h>
#include <psp2/kernel/threadmgr.h>
#include <string.h>

#include "../hle.h"
#include "../audio.h"
#include "resample.h"
#include "vita_host.h"

#define GRAIN   RS_IN               /* 32 kHz frames per sceAudioOutOutput call (16 ms) */
#define RING    (GRAIN * 16)        /* frames (256 ms) */
#define REFILL  5                   /* grains buffered before playing again after running dry (80 ms) */

static int16_t ring[RING * 2];
static volatile uint32_t wpos, rpos; /* frame counters; producer / consumer only */
static int port = -1;
volatile unsigned long long rre_audio_underruns, rre_audio_overflows, rre_audio_skips;

void rre_audio_output(const int16_t *stereo, int frames)
{
    if (port < 0)
        return;
    uint32_t w = wpos;
    if (w - rpos + (uint32_t)frames > RING) { /* full: drop this frame rather than block the game */
        rre_audio_overflows++;
        return;
    }
    for (int i = 0; i < frames; i++, w++) {
        ring[(w % RING) * 2] = stereo[2 * i];
        ring[(w % RING) * 2 + 1] = stereo[2 * i + 1];
    }
    __atomic_store_n(&wpos, w, __ATOMIC_RELEASE);
}

static int audio_thread(SceSize args, void *argp)
{
    (void)args, (void)argp;
    static int16_t in[GRAIN * 2], out[RS_OUT * 2];
    /* After running dry, wait for a cushion of REFILL grains (80 ms) before playing
     * again: the game mixes in bursts when it was busy (a movie picture takes
     * 20-40 ms), and playing each grain as soon as it came left none to cover the
     * next burst's wait (a run of short silences). */
    int refill = 1;
    for (;;) {
        uint32_t r = rpos, avail = __atomic_load_n(&wpos, __ATOMIC_ACQUIRE) - r;
        if (avail >= (refill ? (uint32_t)REFILL * GRAIN : (uint32_t)GRAIN)) {
            refill = 0;
            /* far ahead (the game mixed faster than the hardware plays, or this thread
             * was held up): skip one sample in the grain, 0.2%, instead of letting the
             * ring fill and the game's audio be dropped 5 ms at a time */
            int skip = avail >= (uint32_t)(REFILL + 5) * GRAIN ? GRAIN / 2 : -1;
            if (skip >= 0)
                rre_audio_skips++;
            for (int i = 0; i < GRAIN; i++, r++) {
                if (i == skip)
                    r++;
                in[2 * i] = ring[(r % RING) * 2];
                in[2 * i + 1] = ring[(r % RING) * 2 + 1];
            }
            __atomic_store_n(&rpos, r, __ATOMIC_RELEASE);
        } else {
            memset(in, 0, sizeof in);
            if (!refill)
                rre_audio_underruns++; /* ran dry (counted once per silence) */
            refill = 1;
        }
        rre_resample(in, out); /* silence too: the filter's history decays smoothly */
        sceAudioOutOutput(port, out); /* blocks until the hardware takes it */
    }
    return 0;
}

void rre_audio_vita_init(void)
{
    rre_resample_init();
    port = sceAudioOutOpenPort(SCE_AUDIO_OUT_PORT_TYPE_BGM, RS_OUT, 48000, SCE_AUDIO_OUT_MODE_STEREO);
    if (port < 0) {
        rre_log("audio: sceAudioOutOpenPort failed (%08X); no sound\n", (unsigned)port);
        return;
    }
    int vol[2] = {SCE_AUDIO_VOLUME_0DB, SCE_AUDIO_VOLUME_0DB};
    sceAudioOutSetVolume(port, SCE_AUDIO_VOLUME_FLAG_L_CH | SCE_AUDIO_VOLUME_FLAG_R_CH, vol);
    /* above every other thread of ours: it only copies a grain and blocks, and a late
     * grain is heard (the hardware repeats or stretches audio) */
    SceUID t = sceKernelCreateThread("rre_audio", audio_thread, 0x10000100 - 20, 0x10000, 0, rre_vita_core2(), NULL);
    if (t >= 0)
        sceKernelStartThread(t, 0, NULL);
}
