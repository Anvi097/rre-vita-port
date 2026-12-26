/* The output resampler's response (resample.c): a sine in, its level out after
 * the filter settles, and the strongest image (32 kHz - f, 32 kHz + f). Fails if
 * the passband is not flat or an image is too strong. */
#include <math.h>
#include <stdio.h>

#include "resample.h"

static double tone_level(const int16_t *y, int n, double f, double sr)
{
    double re = 0, im = 0;
    for (int i = 0; i < n; i++)
        re += y[i] * cos(2 * M_PI * f * i / sr), im += y[i] * sin(2 * M_PI * f * i / sr);
    return 2 * sqrt(re * re + im * im) / n;
}

int main(void)
{
    /* frequency, lowest and highest level allowed (dB), strongest image allowed (dB) */
    static const struct { double f, lo, hi, img; } t[] = {
        {100, -0.2, 0.2, -80},    {1000, -0.1, 0.1, -80},   {4000, -0.1, 0.1, -80},
        {8000, -0.1, 0.1, -80},   {10000, -0.1, 0.1, -80},  {12000, -0.1, 0.1, -75},
        {13000, -0.2, 0.1, -70},  {14000, -1.5, 0.1, -65},
    };
    int fail = 0;
    for (unsigned k = 0; k < sizeof t / sizeof *t; k++) {
        static int16_t in[2 * RS_IN], out[2 * RS_OUT], y[RS_OUT * 8];
        rre_resample_init();
        long ph = 0;
        for (int blk = 0; blk < 10; blk++) {
            for (int i = 0; i < RS_IN; i++, ph++)
                in[2 * i] = in[2 * i + 1] = (int16_t)lrint(16000 * sin(2 * M_PI * t[k].f * ph / 32000.0));
            rre_resample(in, out);
            if (blk >= 2)
                for (int i = 0; i < RS_OUT; i++)
                    y[(blk - 2) * RS_OUT + i] = out[2 * i];
        }
        int n = RS_OUT * 8;
        double lv = 20 * log10(tone_level(y, n, t[k].f, 48000) / 16000), img = -200;
        double fi[] = {32000 - t[k].f, 32000 + t[k].f};
        for (int j = 0; j < 2; j++)
            if (fi[j] < 24000) {
                double l = 20 * log10(tone_level(y, n, fi[j], 48000) / 16000 + 1e-12);
                if (l > img)
                    img = l;
            }
        int ok = lv >= t[k].lo && lv <= t[k].hi && img <= t[k].img;
        fail |= !ok;
        printf("%6.0f Hz: %+6.2f dB, strongest image %6.1f dB%s\n", t[k].f, lv, img, ok ? "" : "  FAIL");
    }
    printf("resample-test: %s\n", fail ? "FAILED" : "ok");
    return fail;
}
