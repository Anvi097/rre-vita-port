/* 32 kHz -> 48 kHz stereo resampler for the audio output (resample.c).
 * Plain C, no Vita calls: resample_test.c checks its response on the PC. */
#ifndef RRE_RESAMPLE_H
#define RRE_RESAMPLE_H

#include <stdint.h>

#define RS_IN   512 /* 32 kHz frames in per call (16 ms) */
#define RS_OUT  768 /* 48 kHz frames out per call */

void rre_resample_init(void);
/* in: RS_IN interleaved L/R frames at 32 kHz; out: RS_OUT frames at 48 kHz.
 * Keeps the last frames of each call as history for the next. */
void rre_resample(const int16_t *in, int16_t *out);

#endif
