/*
 * 32 kHz -> 48 kHz (2:3) for the audio output, with a proper low-pass filter.
 *
 * The game mixes at 32 kHz, as the GameCube does. The Vita's output runs at
 * 48 kHz, and a 32 kHz port is converted by the system with a filter we neither
 * choose nor see; the music sounded muffled. Here: up by 3 (to 96 kHz), a
 * Kaiser-windowed sinc low-pass at 15 kHz, down by 2, as a polyphase filter:
 * each output frame is TAPS input frames times one of three coefficient phases.
 * Flat (within 0.1 dB) to 13 kHz, -1 dB at 14 kHz; images of the 32 kHz signal
 * 74-92 dB down below 14 kHz (vita/resample_test.c, built on the PC).
 */
#include <math.h>
#include <string.h>

#include "resample.h"

#define TAPS   32           /* per phase: 96 at 96 kHz */
#define FC     15000.0      /* cut-off, Hz */
#define BETA   7.0          /* Kaiser window */

static float coef[3][TAPS];
static float hist[2][TAPS - 1 + RS_IN]; /* per channel: TAPS - 1 frames of history, then this call's */

static double bessel_i0(double x)
{
    double s = 1, t = 1;
    for (int k = 1; k < 40; k++) {
        t *= (x / (2 * k)) * (x / (2 * k));
        s += t;
    }
    return s;
}

void rre_resample_init(void)
{
    const int n = 3 * TAPS;
    const double c = (n - 1) / 2.0, f = FC / 96000.0;
    double h[3 * TAPS];
    for (int k = 0; k < n; k++) {
        double x = k - c, r = x / c;
        double s = x == 0 ? 2 * f : sin(2 * M_PI * f * x) / (M_PI * x);
        h[k] = s * bessel_i0(BETA * sqrt(1 - r * r)) / bessel_i0(BETA);
    }
    /* each phase sums to 1: unity gain, no ripple at low frequencies */
    for (int p = 0; p < 3; p++) {
        double sum = 0;
        for (int i = 0; i < TAPS; i++)
            sum += h[p + 3 * i];
        for (int i = 0; i < TAPS; i++)
            coef[p][i] = (float)(h[p + 3 * i] / sum);
    }
    memset(hist, 0, sizeof hist);
}

void rre_resample(const int16_t *in, int16_t *out)
{
    for (int ch = 0; ch < 2; ch++) {
        float *b = hist[ch];
        for (int i = 0; i < RS_IN; i++)
            b[TAPS - 1 + i] = in[2 * i + ch];
        for (int m = 0; m < RS_OUT; m++) {
            int t = 2 * m, p = t % 3;
            const float *x = b + TAPS - 1 + t / 3, *k = coef[p];
            float acc = 0;
            for (int i = 0; i < TAPS; i++)
                acc += k[i] * x[-i];
            int v = (int)lrintf(acc);
            out[2 * m + ch] = (int16_t)(v < -32768 ? -32768 : v > 32767 ? 32767 : v);
        }
        memmove(b, b + RS_IN, (TAPS - 1) * sizeof *b);
    }
}
