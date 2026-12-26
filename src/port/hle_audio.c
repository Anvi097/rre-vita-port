/*
 * Audio: AI DMA interrupts on a host clock, and the AX DSP's per-frame work done
 * on the host.
 *
 * On hardware the audio interface (AI) DMAs one 5 ms frame (160 stereo samples at
 * 32 kHz) to the DAC and raises an interrupt; AX's handler (__AXOutAiCallback ->
 * __AXOutNewFrame) syncs the voice parameter blocks (PBs) to the DSP's copy, sends
 * the DSP a command list, runs the game's frame callback and prepares the next
 * list. The DSP walks the PBs, decodes and resamples each running voice from ARAM,
 * mixes, and writes the voice state back (state, current address, ADPCM history),
 * which AX copies to the game's PBs on the next sync. Streaming code (ADX, Sofdec)
 * watches those addresses to refill its buffers and to keep time.
 *
 * Here:
 *  - rre_audio_poll raises the AI interrupt every 5 ms of host time while AI DMA
 *    is on; the SDK's own __AIDHandler runs the AX frame.
 *  - __AXOutAiCallback always runs a frame (the DSP is never busy here).
 *  - the DSP mailbox reports every mail as received at once.
 *  - __AXNextFrame runs the original (builds the next command list), then mixes
 *    the frame (dsp_frame) on a mixer thread, which the next __AXSyncPBs waits for:
 *    ADPCM / PCM16 / PCM8, loops, sample-rate conversion,
 *    volume envelope, left/right and aux A/B sends with ramps, per-millisecond PB
 *    updates, and the DSP's aux hand-over: each frame the aux buses go to the
 *    game's buffer for its effect callback and the callback's earlier output is
 *    mixed back in. The low-pass filter and the surround output are not mixed (the
 *    game uses neither: stereo, no voice has the filter on).
 *  - the game's reverb (AXFX ReverbHi) runs natively, on the mixer thread.
 *  - the mixed frame goes to the host: rre_audio_output (weak, a no-op unless the
 *    host provides one).
 */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "audio.h"
#include "hle.h"
#include "sched.h"

#define TB_HZ        40500000ull
#define AI_PERIOD    (TB_HZ / 200) /* 5 ms */
#define DSP_MBOX_HI  0xCC005000u   /* CPU -> DSP mailbox */
#define DSP_MBOX_LO  0xCC005002u
#define DSP_CSR      0xCC00500Au
#define DSP_CSR_W1C  0x00A8u       /* AIDINT, ARINT, DSPINT: write 1 to clear */
#define DSP_AIDINT   0x0008u
#define AI_DMA_CTRL  0xCC005036u   /* bit 15: DMA running */
#define PI_DSP       0x00000040u

#define FRAME        160
#define NVOICES      64
#define PB_SIZE      0xF4

RreAudioStats rre_audio_stats;

__attribute__((weak)) void rre_audio_output(const int16_t *stereo, int frames)
{
    (void)stereo, (void)frames;
}

/* ------------------------------------------------------------ registers */

static void reg16_write(uint32_t a, uint16_t v)
{
    if (a == DSP_CSR) {
        uint16_t old = RD16(DSP_CSR);
        v = (uint16_t)((v & ~DSP_CSR_W1C) | (old & DSP_CSR_W1C & ~v));
        rre_mmio_store(a, v, 2);
        return;
    }
    rre_mmio_store(a, v, 2);
    if (a == DSP_MBOX_LO) /* the DSP takes the mail at once */
        rre_mmio_store(DSP_MBOX_HI, RD16(DSP_MBOX_HI) & 0x7FFF, 2);
}

void rre_dsp_reg_write(uint32_t a, uint32_t v, int size)
{
    if (size == 4) {
        reg16_write(a, (uint16_t)(v >> 16));
        reg16_write(a + 2, (uint16_t)v);
    } else if (size == 2) {
        reg16_write(a, (uint16_t)v);
    } else {
        rre_mmio_store(a, v, size);
    }
}

/* ------------------------------------------------------------ AI clock */

static uint64_t ai_next;
static int mix_busy(void);

void rre_audio_poll(uint64_t now)
{
    if (!(RD16(AI_DMA_CTRL) & 0x8000)) {
        ai_next = 0;
        return;
    }
    if (!ai_next)
        ai_next = now + AI_PERIOD;
    if (now < ai_next)
        return;
    /* The mixer still has the last frame: the frame's __AXSyncPBs would only wait
     * for it (about 2 ms a time when the game catches up on a few frames in a row:
     * 3.5% of a race on the Vita). Let the game run on and start the frame when the
     * mixer is done; it wakes the game for it. The clock stays where it is, so the
     * frames still all come. Past 20 ms, go ahead and wait (mix_join copes). */
    if (mix_busy() && now - ai_next < 4 * AI_PERIOD) {
        rre_audio_stats.ai_deferred++;
        return;
    }
    /* The AI interrupt is a level: while the game has not handled the last one
     * (AIDINT still set: interrupts were masked, or it was not delivered yet), a new
     * one would merge with it and a whole 5 ms frame of audio would never be mixed.
     * Raise it again and keep the clock where it is; the frames are mixed when the
     * game gets to them (the movie lost ~6% of its audio that way on the Vita).
     * If it stays unhandled for 20 ms, carry on as before (never stall the audio). */
    static unsigned held;
    if ((RD16(DSP_CSR) & DSP_AIDINT) && held < 4) {
        held++;
        rre_audio_stats.ai_held++;
        rre_raise_pi(PI_DSP);
        return;
    }
    held = 0;
    ai_next += AI_PERIOD;
    if (now > ai_next + 20 * AI_PERIOD) { /* fell behind 100 ms: drop frames rather than burst */
        rre_audio_stats.dropped += (now - ai_next) / AI_PERIOD;
        ai_next = now + AI_PERIOD;
    }
    rre_mmio_store(DSP_CSR, RD16(DSP_CSR) | DSP_AIDINT, 2);
    rre_raise_pi(PI_DSP);
}

/* While a due frame waits for the mixer, the mixer's wake-up is the event. */
uint64_t rre_audio_next_event(void)
{
    return ai_next && mix_busy() && ppc_timebase() >= ai_next ? 0 : ai_next;
}

/* void __AXOutAiCallback(void): the DSP is always ready, so every AI interrupt is a frame. */
static int drv_start(Cpu *c);
void o_802056BC(Cpu *c);
HLE(__AXOutAiCallback)
{
    if (drv_start(c))
        return;
    c->r[3] = 0;
    REC_FN___AXOutNewFrame(c);
}

/* ------------------------------------------------------------ DSP mixer */

typedef struct {
    uint32_t pb;
    uint16_t state, type, mixer, src_select, loop, format;
    uint32_t loop_addr, end_addr, cur;
    int16_t  coef[16];
    uint16_t pred_scale, loop_pred_scale;
    int16_t  yn1, yn2, loop_yn1, loop_yn2;
    uint32_t ratio, frac;
    int16_t  hist[4];
    uint16_t vol, vl, vr;
    int16_t  vol_delta, vl_delta, vr_delta;
    /* AXPBMIX after main L/R (PB 0x1A..0x35): aux A L, aux A R, aux B L, aux B R,
     * aux B S, main S, aux A S; each a volume and a per-sample delta */
    uint16_t va[7];
    int16_t  va_delta[7];
} Voice;

static uint32_t rd32pb(uint32_t a) { return (uint32_t)RD16(a) << 16 | RD16(a + 2); }

static void voice_load(Voice *v, uint32_t pb)
{
    v->pb = pb;
    v->src_select = RD16(pb + 0x08);
    v->mixer = RD16(pb + 0x0C);
    v->state = RD16(pb + 0x0E);
    v->type = RD16(pb + 0x10);
    v->vl = RD16(pb + 0x12), v->vl_delta = (int16_t)RD16(pb + 0x14);
    v->vr = RD16(pb + 0x16), v->vr_delta = (int16_t)RD16(pb + 0x18);
    for (int i = 0; i < 7; i++)
        v->va[i] = RD16(pb + 0x1A + 4 * i), v->va_delta[i] = (int16_t)RD16(pb + 0x1C + 4 * i);
    v->vol = RD16(pb + 0x64), v->vol_delta = (int16_t)RD16(pb + 0x66);
    v->loop = RD16(pb + 0x6E);
    v->format = RD16(pb + 0x70);
    v->loop_addr = rd32pb(pb + 0x72);
    v->end_addr = rd32pb(pb + 0x76);
    v->cur = rd32pb(pb + 0x7A);
    for (int i = 0; i < 16; i++)
        v->coef[i] = (int16_t)RD16(pb + 0x7E + 2 * i);
    v->pred_scale = RD16(pb + 0xA0);
    v->yn1 = (int16_t)RD16(pb + 0xA2), v->yn2 = (int16_t)RD16(pb + 0xA4);
    v->ratio = rd32pb(pb + 0xA6);
    v->frac = RD16(pb + 0xAA);
    for (int i = 0; i < 4; i++)
        v->hist[i] = (int16_t)RD16(pb + 0xAC + 2 * i);
    v->loop_pred_scale = RD16(pb + 0xB4);
    v->loop_yn1 = (int16_t)RD16(pb + 0xB6), v->loop_yn2 = (int16_t)RD16(pb + 0xB8);
}

static void voice_store(const Voice *v)
{
    uint32_t pb = v->pb;
    WR16(pb + 0x0E, v->state);
    WR16(pb + 0x12, v->vl);
    WR16(pb + 0x16, v->vr);
    for (int i = 0; i < 7; i++)
        WR16(pb + 0x1A + 4 * i, v->va[i]);
    WR16(pb + 0x64, v->vol);
    WR16(pb + 0x7A, (uint16_t)(v->cur >> 16));
    WR16(pb + 0x7C, (uint16_t)v->cur);
    WR16(pb + 0xA0, v->pred_scale);
    WR16(pb + 0xA2, (uint16_t)v->yn1);
    WR16(pb + 0xA4, (uint16_t)v->yn2);
    WR16(pb + 0xAA, (uint16_t)v->frac);
    for (int i = 0; i < 4; i++)
        WR16(pb + 0xAC + 2 * i, (uint16_t)v->hist[i]);
}

static int16_t clamp16(int32_t x) { return (int16_t)(x < -32768 ? -32768 : x > 32767 ? 32767 : x); }

/* Next source sample at the current address; advances, loops or stops the voice. */
static inline __attribute__((always_inline)) int16_t next_sample(Voice *v, const uint8_t *aram)
{
    if (v->state != 1)
        return 0;
    int16_t s;
    switch (v->format) {
    case 0x0000: { /* DSP ADPCM: 8-byte frames, 1 header byte + 14 nibbles; addresses count nibbles */
        if ((v->cur & 15) == 0) {
            v->pred_scale = aram[(v->cur >> 1) & (RRE_ARAM_SIZE - 1)];
            v->cur += 2;
        }
        uint8_t byte = aram[(v->cur >> 1) & (RRE_ARAM_SIZE - 1)];
        int nib = (v->cur & 1) ? (byte & 15) : (byte >> 4);
        if (nib >= 8)
            nib -= 16;
        int idx = (v->pred_scale >> 4) & 7, scale = v->pred_scale & 15;
        int32_t val = ((nib << scale) << 11) + 1024 + v->coef[2 * idx] * v->yn1 + v->coef[2 * idx + 1] * v->yn2;
        s = clamp16(val >> 11);
        v->yn2 = v->yn1;
        v->yn1 = s;
        break;
    }
    case 0x000A: { /* PCM16, addresses count samples */
        uint32_t b = (v->cur * 2) & (RRE_ARAM_SIZE - 2);
        s = (int16_t)(aram[b] << 8 | aram[b + 1]);
        break;
    }
    case 0x0019: /* PCM8 */
        s = (int16_t)((int8_t)aram[v->cur & (RRE_ARAM_SIZE - 1)] << 8);
        break;
    default:
        rre_audio_stats.bad_format++;
        v->state = 0;
        return 0;
    }
    if (v->cur == v->end_addr) {
        if (v->loop) {
            v->cur = v->loop_addr;
            if (v->format == 0) {
                v->pred_scale = v->loop_pred_scale;
                if (v->type != 1) { /* one-shot data loops restore the history; streams keep it */
                    v->yn1 = v->loop_yn1;
                    v->yn2 = v->loop_yn2;
                }
            }
        } else {
            v->state = 0;
        }
    } else {
        v->cur++;
    }
    return s;
}

/* Apply the PB updates scheduled for millisecond `ms` of this frame. */
static void apply_updates(uint32_t pb, int ms)
{
    uint32_t data = rd32pb(pb + 0x4E) & 0x01FFFFFFu;
    uint32_t skip = 0;
    for (int i = 0; i < ms; i++)
        skip += RD16(pb + 0x44 + 2 * i);
    uint32_t n = RD16(pb + 0x44 + 2 * ms);
    for (uint32_t k = 0; k < n; k++) {
        uint32_t e = 0x80000000u | (data + 4 * (skip + k));
        uint16_t off = RD16(e), val = RD16(e + 2);
        if (off < PB_SIZE / 2)
            WR16(pb + 2u * off, val);
    }
}

static uint32_t pb_base;
/* The frame's aux buffers, from AX (guest addresses, 0 = none): where the buses
 * go for the game's effect callback, and the callback's output to mix back */
static uint32_t aux_in[2], aux_out[2];
static int ax_mode; /* AXSetMode: 0 stereo, 1 surround, 2 Dolby Pro Logic II */
static volatile int mix_where = -1; /* voice being mixed, -1 between frames (diagnostics) */

static struct { int on; uint32_t l, r, s, rev; } rv_job; /* the game's reverb, for the next mix (below) */
static void rv_job_run(void);

/* The voices, one sample at a time: the reference for mix_voices_fast
 * (RRE_MIX_CHECK=1 runs both and compares). */
static int mix_voices_ref(const uint8_t *aram, int32_t *mix_l, int32_t *mix_r, int32_t aux[2][3][FRAME])
{
    int active = 0;

    for (int i = 0; i < NVOICES; i++) {
        mix_where = i;
        uint32_t pb = pb_base + (uint32_t)i * PB_SIZE;
        int has_updates = RD16(pb + 0x44) | RD16(pb + 0x46) | RD16(pb + 0x48) | RD16(pb + 0x4A) | RD16(pb + 0x4C);
        if (RD16(pb + 0x0E) != 1 && !has_updates)
            continue;
        Voice v;
        voice_load(&v, pb);
        if (v.state == 1)
            active++;
        for (int ms = 0; ms < 5; ms++) {
            if (has_updates && RD16(pb + 0x44 + 2 * ms)) {
                voice_store(&v);
                apply_updates(pb, ms);
                voice_load(&v, pb);
            }
            if (v.state != 1)
                continue;
            for (int n = ms * 32; n < ms * 32 + 32; n++) {
                /* resample: linear between the last two source samples */
                int32_t s = v.hist[2] + (int32_t)(((int64_t)(v.hist[3] - v.hist[2]) * (int64_t)v.frac) >> 16);
                v.frac += v.ratio;
                for (uint32_t k = v.frac >> 16; k; k--) {
                    v.hist[0] = v.hist[1], v.hist[1] = v.hist[2], v.hist[2] = v.hist[3];
                    v.hist[3] = next_sample(&v, aram);
                }
                v.frac &= 0xFFFF;
                s = (s * (int32_t)v.vol) >> 15;
                v.vol = (uint16_t)(v.vol + v.vol_delta);
                if (v.mixer & 1)
                    mix_l[n] += (s * (int32_t)v.vl) >> 15;
                if (v.mixer & 2)
                    mix_r[n] += (s * (int32_t)v.vr) >> 15;
                if (v.mixer & 8) {
                    v.vl = (uint16_t)(v.vl + v.vl_delta);
                    v.vr = (uint16_t)(v.vr + v.vr_delta);
                    v.va[5] = (uint16_t)(v.va[5] + v.va_delta[5]); /* main S */
                }
                /* aux sends (mixerCtrl as AXSetVoiceMix sets it): A L 0x10, A R 0x20,
                 * A S 0x80, ramps 0x40 (L/R) and 0x100 (S); B L 0x200, B R 0x400,
                 * B S 0x1000, ramps 0x800 and 0x2000 */
                if (v.mixer & 0x3FF0) {
                    if (v.mixer & 0x10)
                        aux[0][0][n] += (s * (int32_t)v.va[0]) >> 15;
                    if (v.mixer & 0x20)
                        aux[0][1][n] += (s * (int32_t)v.va[1]) >> 15;
                    if (v.mixer & 0x80)
                        aux[0][2][n] += (s * (int32_t)v.va[6]) >> 15;
                    if (v.mixer & 0x200)
                        aux[1][0][n] += (s * (int32_t)v.va[2]) >> 15;
                    if (v.mixer & 0x400)
                        aux[1][1][n] += (s * (int32_t)v.va[3]) >> 15;
                    if (v.mixer & 0x1000)
                        aux[1][2][n] += (s * (int32_t)v.va[4]) >> 15;
                    if (v.mixer & 0x40)
                        v.va[0] = (uint16_t)(v.va[0] + v.va_delta[0]), v.va[1] = (uint16_t)(v.va[1] + v.va_delta[1]);
                    if (v.mixer & 0x100)
                        v.va[6] = (uint16_t)(v.va[6] + v.va_delta[6]);
                    if (v.mixer & 0x800)
                        v.va[2] = (uint16_t)(v.va[2] + v.va_delta[2]), v.va[3] = (uint16_t)(v.va[3] + v.va_delta[3]);
                    if (v.mixer & 0x2000)
                        v.va[4] = (uint16_t)(v.va[4] + v.va_delta[4]);
                }
                if (v.state != 1)
                    break;
            }
        }
        voice_store(&v);
        if (has_updates)
            for (int k = 0; k < 5; k++)
                WR16(pb + 0x44 + 2 * k, 0);
    }
    return active;
}

/*
 * The same mix, 32 samples (one PB-update millisecond) at a time: first the
 * voice's resampled, enveloped samples (with the state in locals), then each
 * bus it is sent to in a loop of its own. Integer arithmetic exactly as in
 * mix_voices_ref, so the result is the same to the bit; the per-sample tests of
 * the mixer bits are gone. In races (30+ engine and effect voices) the
 * one-sample-at-a-time mix took 60-77% of the Vita's audio core.
 */
static int gen_block(Voice *v, const uint8_t *aram, int32_t *out)
{
    int16_t h0 = v->hist[0], h1 = v->hist[1], h2 = v->hist[2], h3 = v->hist[3];
    uint32_t frac = v->frac, ratio = v->ratio;
    uint16_t vol = v->vol;
    int16_t vd = v->vol_delta;
    int n = 0;
    while (n < 32) {
        int32_t x = h2 + (int32_t)(((int64_t)(h3 - h2) * (int64_t)frac) >> 16);
        frac += ratio;
        for (uint32_t k = frac >> 16; k; k--) {
            h0 = h1, h1 = h2, h2 = h3;
            h3 = next_sample(v, aram);
        }
        frac &= 0xFFFF;
        out[n++] = (x * (int32_t)vol) >> 15;
        vol = (uint16_t)(vol + vd);
        if (v->state != 1)
            break;
    }
    v->hist[0] = h0, v->hist[1] = h1, v->hist[2] = h2, v->hist[3] = h3;
    v->frac = frac;
    v->vol = vol;
    return n;
}

/* dst[i] += s[i] * gain >> 15, the gain stepping by d after each sample if ramp */
static void bus_add(int32_t *restrict dst, const int32_t *restrict x, int m, uint16_t g, int16_t d, int ramp)
{
    if (!ramp || !d) {
        int32_t G = g;
        for (int i = 0; i < m; i++)
            dst[i] += (x[i] * G) >> 15;
    } else {
        for (int i = 0; i < m; i++) {
            dst[i] += (x[i] * (int32_t)g) >> 15;
            g = (uint16_t)(g + d);
        }
    }
}

static inline uint16_t ramp_by(uint16_t g, int16_t d, int m) { return (uint16_t)(g + d * m); }

static int mix_voices_fast(const uint8_t *aram, int32_t *mix_l, int32_t *mix_r, int32_t aux[2][3][FRAME])
{
    int active = 0;
    int32_t x[32];
    for (int i = 0; i < NVOICES; i++) {
        mix_where = i;
        uint32_t pb = pb_base + (uint32_t)i * PB_SIZE;
        int has_updates = RD16(pb + 0x44) | RD16(pb + 0x46) | RD16(pb + 0x48) | RD16(pb + 0x4A) | RD16(pb + 0x4C);
        if (RD16(pb + 0x0E) != 1 && !has_updates)
            continue;
        Voice v;
        voice_load(&v, pb);
        if (v.state == 1)
            active++;
        for (int ms = 0; ms < 5; ms++) {
            if (has_updates && RD16(pb + 0x44 + 2 * ms)) {
                voice_store(&v);
                apply_updates(pb, ms);
                voice_load(&v, pb);
            }
            if (v.state != 1)
                continue;
            int m = gen_block(&v, aram, x), n0 = ms * 32;
            uint16_t mx = v.mixer;
            if (mx & 1)
                bus_add(mix_l + n0, x, m, v.vl, v.vl_delta, mx & 8);
            if (mx & 2)
                bus_add(mix_r + n0, x, m, v.vr, v.vr_delta, mx & 8);
            if (mx & 8) {
                v.vl = ramp_by(v.vl, v.vl_delta, m);
                v.vr = ramp_by(v.vr, v.vr_delta, m);
                v.va[5] = ramp_by(v.va[5], v.va_delta[5], m); /* main S */
            }
            if (mx & 0x3FF0) {
                if (mx & 0x10)
                    bus_add(aux[0][0] + n0, x, m, v.va[0], v.va_delta[0], mx & 0x40);
                if (mx & 0x20)
                    bus_add(aux[0][1] + n0, x, m, v.va[1], v.va_delta[1], mx & 0x40);
                if (mx & 0x80)
                    bus_add(aux[0][2] + n0, x, m, v.va[6], v.va_delta[6], mx & 0x100);
                if (mx & 0x200)
                    bus_add(aux[1][0] + n0, x, m, v.va[2], v.va_delta[2], mx & 0x800);
                if (mx & 0x400)
                    bus_add(aux[1][1] + n0, x, m, v.va[3], v.va_delta[3], mx & 0x800);
                if (mx & 0x1000)
                    bus_add(aux[1][2] + n0, x, m, v.va[4], v.va_delta[4], mx & 0x2000);
                if (mx & 0x40)
                    v.va[0] = ramp_by(v.va[0], v.va_delta[0], m), v.va[1] = ramp_by(v.va[1], v.va_delta[1], m);
                if (mx & 0x100)
                    v.va[6] = ramp_by(v.va[6], v.va_delta[6], m);
                if (mx & 0x800)
                    v.va[2] = ramp_by(v.va[2], v.va_delta[2], m), v.va[3] = ramp_by(v.va[3], v.va_delta[3], m);
                if (mx & 0x2000)
                    v.va[4] = ramp_by(v.va[4], v.va_delta[4], m);
            }
        }
        voice_store(&v);
        if (has_updates)
            for (int k = 0; k < 5; k++)
                WR16(pb + 0x44 + 2 * k, 0);
    }
    return active;
}

/*
 * RRE_MIX_CHECK=1: mix every frame both ways, from the same PBs, and compare the
 * buses and the PBs written back (then keep the fast result).
 */
static int mix_voices(const uint8_t *aram, int32_t *mix_l, int32_t *mix_r, int32_t aux[2][3][FRAME])
{
    static int check = -1;
    if (check < 0) {
        const char *e = getenv("RRE_MIX_CHECK");
        check = e && *e == '1';
    }
    if (!check)
        return mix_voices_fast(aram, mix_l, mix_r, aux);
    static uint8_t pbs0[NVOICES * PB_SIZE], pbs_ref[NVOICES * PB_SIZE];
    static int32_t ref_l[FRAME], ref_r[FRAME], ref_aux[2][3][FRAME];
    static unsigned long long frames, bad;
    uint8_t *pbs = PPC_PTR(pb_base);
    memcpy(pbs0, pbs, sizeof pbs0);
    memcpy(ref_l, mix_l, sizeof ref_l), memcpy(ref_r, mix_r, sizeof ref_r), memcpy(ref_aux, aux, sizeof ref_aux);
    int a_ref = mix_voices_ref(aram, ref_l, ref_r, ref_aux);
    memcpy(pbs_ref, pbs, sizeof pbs_ref);
    memcpy(pbs, pbs0, sizeof pbs0);
    int a = mix_voices_fast(aram, mix_l, mix_r, aux);
    frames++;
    if (a != a_ref || memcmp(ref_l, mix_l, sizeof ref_l) || memcmp(ref_r, mix_r, sizeof ref_r) ||
        memcmp(ref_aux, aux, sizeof ref_aux) || memcmp(pbs_ref, pbs, sizeof pbs_ref)) {
        if (bad++ < 8)
            rre_log("mix-check: frame %llu differs (voices %d/%d, main %d, aux %d, PBs %d)\n", frames, a, a_ref,
                    !!(memcmp(ref_l, mix_l, sizeof ref_l) | memcmp(ref_r, mix_r, sizeof ref_r)),
                    !!memcmp(ref_aux, aux, sizeof ref_aux), !!memcmp(pbs_ref, pbs, sizeof pbs_ref));
    }
    if (frames % 4000 == 0)
        rre_log("mix-check: %llu frames, %llu differ\n", frames, bad);
    return a;
}

static void dsp_frame(Cpu *c, uint32_t out_addr)
{
    (void)c; /* pb_base is set by __AXNextFrame, on the guest thread */
    if (rv_job.on && aux_out[0] != rv_job.l) { /* the order above must hold */
        static unsigned n;
        if (n++ < 4)
            rre_log("audio: reverb ran on %08X but aux A is read back from %08X\n", rv_job.l, aux_out[0]);
    }
    rv_job_run(); /* the game's reverb on the aux buffer this frame reads back */
    if (!pb_base)
        return;
    const uint8_t *aram = rre_aram();
    int32_t mix_l[FRAME] = {0}, mix_r[FRAME] = {0};
    static int32_t aux[2][3][FRAME]; /* aux A, aux B: L, R, S (mixer thread only) */
    memset(aux, 0, sizeof aux);
    int active = mix_voices(aram, mix_l, mix_r, aux);

    /* The DSP's aux hand-over (AXAux.c): the buses go to the CPU's buffer for its
     * effect callback, and the buffer the callback has processed is added back */
    static int no_aux = -1; /* RRE_NO_AUX=1: leave the effects out (to compare) */
    if (no_aux < 0) {
        const char *e = getenv("RRE_NO_AUX");
        no_aux = e && *e == '1';
    }
    if (ax_mode != 2 && !no_aux)
        for (int b = 0; b < 2; b++) {
            if (aux_in[b] && (aux_in[b] & 0x01FFFFFFu) + 3u * 4u * FRAME <= 0x01800000u)
                for (int ch = 0; ch < 3; ch++)
                    for (int n = 0; n < FRAME; n++)
                        WR32(aux_in[b] + 4u * (uint32_t)(ch * FRAME + n), (uint32_t)aux[b][ch][n]);
            if (aux_out[b] && (aux_out[b] & 0x01FFFFFFu) + 3u * 4u * FRAME <= 0x01800000u)
                for (int n = 0; n < FRAME; n++) {
                    mix_l[n] += (int32_t)RD32(aux_out[b] + 4u * (uint32_t)n);
                    mix_r[n] += (int32_t)RD32(aux_out[b] + 4u * (uint32_t)(FRAME + n));
                }
        }

    mix_where = NVOICES; /* output */
    int16_t out[2 * FRAME];
    for (int n = 0; n < FRAME; n++) {
        out[2 * n] = clamp16(mix_l[n]);
        out[2 * n + 1] = clamp16(mix_r[n]);
    }
    if (out_addr && (out_addr & 0x01FFFFFFu) + sizeof out <= 0x01800000u)
        for (int n = 0; n < 2 * FRAME; n++)
            WR16(out_addr + 2u * (uint32_t)n, (uint16_t)out[n]);
    rre_audio_output(out, FRAME);
    rre_audio_stats.frames++;
    mix_where = -1;
    if ((uint32_t)active > rre_audio_stats.max_voices)
        rre_audio_stats.max_voices = (uint32_t)active;
}

/* ------------------------------------------------------------ AXFX ReverbHi */
/*
 * The game's reverb (on aux A in menus and races) processes the aux buses in place
 * on the CPU, every 5 ms. The translated code took 15-20% of the Vita's CPU time,
 * so this is the SDK's HandleReverb / DoCrossTalk (hand-written paired-single
 * assembly) in C, step for step as the translated code computes it: each
 * operation in double, rounded to single, so the results are bit for bit the
 * same. That includes the SDK's pre-delay bug: the pointer is stored at the delay
 * line + 0x1B8 instead of in the work area, so the pre-delay is one sample.
 * RRE_REVERB_CHECK=1 runs the original on the same state too and compares.
 * The other effects (standard reverb, chorus, delay) run the game's code.
 */
static inline uint8_t *AM(uint32_t a) { return ppc_mem + (a & PPC_RAM_MASK); }
static inline uint32_t ard32(uint32_t a) { uint32_t v; memcpy(&v, AM(a), 4); return __builtin_bswap32(v); }
static inline void awr32(uint32_t a, uint32_t v) { v = __builtin_bswap32(v); memcpy(AM(a), &v, 4); }
static inline double aldf(uint32_t a) { uint32_t v = ard32(a); float f; memcpy(&f, &v, 4); return f; }
static inline void astf(uint32_t a, double d) { float f = (float)d; uint32_t v; memcpy(&v, &f, 4); awr32(a, v); }
static inline double sgl(double d) { return (double)(float)d; }
static inline double i2f(uint32_t w) { return sgl((double)(int32_t)w); }

typedef struct { uint32_t in, out, len, buf; double last; } RvLine;
static void rv_load(RvLine *d, uint32_t a)
{
    d->in = ard32(a), d->out = ard32(a + 4), d->len = ard32(a + 8), d->buf = ard32(a + 12), d->last = aldf(a + 16);
}
static void rv_store(const RvLine *d, uint32_t a)
{
    awr32(a, d->in), awr32(a + 4, d->out), astf(a + 16, d->last);
}
/* one delay-line step: input at in, output from out, both advance and wrap */
static inline double rv_step(RvLine *d, double x, uint32_t len)
{
    astf(d->buf + d->in, x);
    double o = aldf(d->buf + d->out);
    d->in += 4, d->out += 4;
    if (d->in == len)
        d->in = 0;
    if (d->out == len)
        d->out = 0;
    return o;
}

static void reverb_hi_channel(uint32_t sp, uint32_t rv, uint32_t k)
{
    const double v03 = 0.3f, v06 = 0.6f;
    double ap = aldf(rv + 0x168), damp = aldf(rv + 0x1A0), level = aldf(rv + 0x19C);
    double f3 = sgl(level * v06), f4 = sgl(v06 - f3);
    RvLine C[3], P[3];
    double cc[3];
    for (uint32_t i = 0; i < 3; i++) {
        rv_load(&C[i], rv + 0xB4 + (3 * k + i) * 0x14);
        rv_load(&P[i], rv + (3 * k + i) * 0x14);
        cc[i] = aldf(rv + 0x16C + (3 * k + i) * 4);
    }
    double lp = aldf(rv + 0x190 + 4 * k);
    int32_t pdt = (int32_t)ard32(rv + 0x1A4);
    double cur = i2f(ard32(sp));
    for (uint32_t i = 0; i < FRAME; i++) {
        double x = cur;
        if (pdt) {
            uint32_t line = ard32(rv + 0x1AC + 4 * k), p = ard32(rv + 0x1B8 + 4 * k) + 4;
            x = aldf(p - 4);
            astf(p - 4, cur);
            if (p == (uint32_t)(pdt - 1) * 4u + line)
                p = line;
            awr32(line + 0x1B8, p); /* sic */
        }
        /* combs: C[0] and C[1] stored before either is read, as the original does */
        double c0 = sgl(cc[0] * C[0].last + x), c1 = sgl(cc[1] * C[1].last + x);
        astf(C[0].buf + C[0].in, c0);
        astf(C[1].buf + C[1].in, c1);
        double o0 = aldf(C[0].buf + C[0].out), o1 = aldf(C[1].buf + C[1].out);
        for (int j = 0; j < 2; j++) {
            C[j].in += 4, C[j].out += 4;
            if (C[j].in == C[j].len)
                C[j].in = 0;
            if (C[j].out == C[j].len)
                C[j].out = 0;
        }
        C[0].last = o0, C[1].last = o1;
        double sum = sgl(o0 + o1);
        double c2 = sgl(cc[2] * C[2].last + x);
        C[2].last = rv_step(&C[2], c2, C[2].len);
        sum = sgl(sum + C[2].last);
        /* all-passes */
        double t = sgl(ap * P[0].last + sum), y = sgl(-(ap * t - P[0].last));
        P[0].last = rv_step(&P[0], t, P[0].len);
        t = sgl(ap * P[1].last + y), y = sgl(-(ap * t - P[1].last));
        P[1].last = rv_step(&P[1], t, P[1].len);
        y = sgl(y * v03);
        y = sgl(damp * lp + y); /* damping low-pass */
        lp = y;
        t = sgl(ap * P[2].last + y), y = sgl(-(ap * t - P[2].last));
        P[2].last = rv_step(&P[2], t, ard32(rv + (3 * k + 2) * 0x14 + 8));
        double res = sgl(f3 * y + sgl(f4 * cur));
        double next = i + 1 < FRAME ? i2f(ard32(sp + 4 * (i + 1))) : 0.0;
        awr32(sp + 4 * i, (uint32_t)FCTIW(res, 1));
        cur = next;
    }
    for (uint32_t i = 0; i < 3; i++) {
        rv_store(&C[i], rv + 0xB4 + (3 * k + i) * 0x14);
        rv_store(&P[i], rv + (3 * k + i) * 0x14);
    }
    astf(rv + 0x190 + 4 * k, lp);
}

static void crosstalk(uint32_t l, uint32_t r, double cross, double inv)
{
    for (uint32_t i = 0; i < FRAME; i++) {
        double L = i2f(ard32(l + 4 * i)), Rr = i2f(ard32(r + 4 * i));
        double nl = sgl(sgl(L * inv) + sgl(Rr * cross)), nr = sgl(sgl(L * cross) + sgl(Rr * inv));
        awr32(l + 4 * i, (uint32_t)FCTIW(nl, 0));
        awr32(r + 4 * i, (uint32_t)FCTIW(nr, 0));
    }
}

static void reverb_hi_run(uint32_t l, uint32_t r, uint32_t s, uint32_t rev)
{
    if (ard32(rev + 0x1C4) >> 24) /* tempDisableFX */
        return;
    double ct = aldf(rev + 0x1A8);
    if (ct != 0.0) {
        double cross = sgl(0.5 * ct);
        crosstalk(l, r, cross, sgl(1.0 - cross));
    }
    reverb_hi_channel(l, rev, 0);
    reverb_hi_channel(r, rev, 1);
    reverb_hi_channel(s, rev, 2);
}

/* void AXFXReverbHiCallback(AXFX_BUFFERUPDATE *bufferUpdate, AXFX_REVERBHI *reverb) */
static void reverb_hi_native(uint32_t bu, uint32_t rev)
{
    reverb_hi_run(ard32(bu), ard32(bu + 4), ard32(bu + 8), rev);
}

/*
 * The callback runs from __AXProcessAux on the game's thread; the reverb itself
 * runs at the start of the next mix, on the mixer thread. That is the order on
 * the console: AX processes buffer X, turns the ring, and this frame's command
 * list has the DSP read X back. Nothing else reads the aux buffers, and the
 * mixer is idle between __AXSyncPBs and __AXNextFrame, so the job is set while
 * it is idle. Init / Settings / Shutdown change the reverb's memory: they wait
 * for the mixer and run a pending job first. (On the Vita the reverb on the game's
 * thread was 13-15% of its time, and the movie lagged.)
 */
static void rv_job_run(void)
{
    if (!rv_job.on)
        return;
    rv_job.on = 0;
    uint64_t t0 = ppc_timebase();
    reverb_hi_run(rv_job.l, rv_job.r, rv_job.s, rv_job.rev);
    rre_audio_stats.fx_ticks += ppc_timebase() - t0;
}

/* RRE_REVERB_CHECK=1: everything the callback may write, for a compare */
typedef struct { uint32_t a, n; } Span;
static int reverb_spans(uint32_t bu, uint32_t rev, Span *sp)
{
    int n = 0;
    sp[n++] = (Span){rev, 0x1E0};
    for (int i = 0; i < 3; i++)
        sp[n++] = (Span){ard32(bu + 4 * i), 4 * FRAME};
    for (int i = 0; i < 18; i++) {
        uint32_t d = rev + 0x14u * (uint32_t)i;
        sp[n++] = (Span){ard32(d + 12), ard32(d + 8)};
    }
    int32_t pdt = (int32_t)ard32(rev + 0x1A4);
    if (pdt > 0)
        for (int i = 0; i < 3; i++) {
            uint32_t line = ard32(rev + 0x1AC + 4 * i);
            sp[n++] = (Span){line, (uint32_t)pdt * 4};
            sp[n++] = (Span){line + 0x1B8, 4};
        }
    for (int i = 0; i < n; i++)
        if (!PPC_IS_RAM(sp[i].a) || !sp[i].n || sp[i].n > 0x100000 || !PPC_IS_RAM(sp[i].a + sp[i].n - 1))
            return -1;
    return n;
}

HLE(AXFXReverbHiCallback)
{
    static int check = -1;
    if (check < 0) {
        const char *e = getenv("RRE_REVERB_CHECK");
        check = e && *e == '1';
    }
    uint32_t bu = c->r[3], rev = c->r[4];
    uint64_t t0 = ppc_timebase();
    Span sp[40];
    int ns = check ? reverb_spans(bu, rev, sp) : -1;
    if (ns > 0) {
        static unsigned long long calls, bad;
        size_t total = 0;
        for (int i = 0; i < ns; i++)
            total += sp[i].n;
        uint8_t *before = malloc(total), *orig = malloc(total);
        if (before && orig) {
            size_t o = 0;
            for (int i = 0; i < ns; o += sp[i].n, i++)
                memcpy(before + o, AM(sp[i].a), sp[i].n);
            /* (restoring overlapping spans in order is right: they all hold the
             * same bytes before the call) */
            Cpu saved = *c;
            HLE_ORIG(AXFXReverbHiCallback)(c);
            *c = saved;
            o = 0; /* all the results first, then restore (the spans may overlap) */
            for (int i = 0; i < ns; o += sp[i].n, i++)
                memcpy(orig + o, AM(sp[i].a), sp[i].n);
            o = 0;
            for (int i = 0; i < ns; o += sp[i].n, i++)
                memcpy(AM(sp[i].a), before + o, sp[i].n);
            reverb_hi_native(bu, rev);
            o = 0;
            int differ = 0;
            for (int i = 0; i < ns; o += sp[i].n, i++)
                if (memcmp(orig + o, AM(sp[i].a), sp[i].n)) {
                    if (!differ && bad < 8) {
                        uint32_t k = 0;
                        while (k < sp[i].n && orig[o + k] == AM(sp[i].a)[k])
                            k++;
                        rre_log("reverb-check: call %llu: region %d (%08X, %u bytes) differs at +%u\n", calls, i,
                                sp[i].a, sp[i].n, k);
                    }
                    differ = 1;
                    memcpy(AM(sp[i].a), orig + o, sp[i].n); /* keep the game's result */
                }
            bad += differ;
        }
        free(before), free(orig);
        if (++calls % 1000 == 0)
            rre_log("reverb-check: %llu calls, %llu differ\n", calls, bad);
        rre_audio_stats.fx_ticks += ppc_timebase() - t0;
    } else {
        (void)t0;
        rv_job_run(); /* never two (a frame the mixer did not run) */
        rv_job.l = ard32(bu), rv_job.r = ard32(bu + 4), rv_job.s = ard32(bu + 8), rv_job.rev = rev;
        rv_job.on = 1;
    }
    rre_audio_stats.fx_calls++;
}

static void mix_join(void);
static void rv_quiesce(void)
{
    mix_join();
    rv_job_run();
}
HLE(AXFXReverbHiInit)
{
    rv_quiesce();
    HLE_ORIG(AXFXReverbHiInit)(c);
}
HLE(AXFXReverbHiSettings)
{
    rv_quiesce();
    HLE_ORIG(AXFXReverbHiSettings)(c);
}
void o_80276A78(Cpu *c); /* AXFXReverbHiShutdown */
void f_80276A78(Cpu *c)
{
    rv_quiesce();
    o_80276A78(c);
}

/* void AXSetMode(u32 mode) */
HLE(AXSetMode)
{
    ax_mode = (int)c->r[3];
    if (ax_mode == 2)
        rre_log("audio: Dolby Pro Logic II mode; effects are not mixed\n");
    HLE_ORIG(AXSetMode)(c);
}

/*
 * The mix runs on its own host thread, like the DSP runs beside the CPU: it starts
 * when __AXNextFrame has built the frame's command list, and AX only looks at the
 * PBs again in the next frame's __AXSyncPBs, which waits for the mix to finish
 * first. So the game's core doesn't spend its time mixing (about half of it in
 * races on the Vita). RRE_AUDIO_SYNC=1 mixes inline instead.
 */
static pthread_mutex_t mix_mx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t mix_cv = PTHREAD_COND_INITIALIZER;
static int mix_pending, mix_started, mix_sync = -1;
static uint32_t mix_out;

/*
 * The sound driver (__AXOutNewFrame and the game's callback in it, fn_80201704:
 * envelopes, positions, volumes, the DSP's command list) is about a tenth of the
 * game's instructions in a race, all of it on the core that limits the picture
 * rate. In races it runs on the mixer's thread too, right before the frame's mix,
 * as translated code with a CPU state and a stack of its own (rre_sound_cpu).
 *
 * On the GameCube it is an interrupt: the game never sees it half done, and it
 * never starts while the game has interrupts masked. Here:
 *  - only the game's thread starts it (at the AI interrupt), and not while a guest
 *    thread is inside the sound library or AX (snd_depth): then it runs on the
 *    game's thread as before;
 *  - every way into the library and AX (SND_ENTRY below) first waits for a frame
 *    that is running, or takes it over if it has not started yet.
 * A trace of all memory accesses in a demo race showed that the driver shares
 * nothing with the game outside of those functions. The music streams' part
 * (fn_802056BC) can close files and call the game back, so it stays on the game's
 * thread, before the frame, while the driver is idle.
 * RRE_SOUND_THREAD: 0 off, 1 in races (the default), 2 always (for tests).
 */
#define DRV_STACK      0x81FFF000u /* top; above the game's 24 MB */
#define AX_CALLBACK    0xFFFFA468u /* r13: AXRegisterCallback's function */
#define SND_CALLBACK2  0xFFFFA050u /* r13: called by fn_80201704; the game never sets it */
enum { DRV_IDLE, DRV_QUEUED, DRV_RUNNING };
#ifdef REC_PROFILE_CHAIN /* the call chain is kept for one thread only */
int rre_sound_thread = 0;
#else
int rre_sound_thread = 1;
#endif
Cpu rre_sound_cpu;
static int drv_state; /* QUEUED -> RUNNING by the mixer's thread, QUEUED -> IDLE by the game's (taken back) */
static int snd_depth; /* guest threads' calls into the sound library now running */

static int drv_on_mixer(const Cpu *c)
{
    return c == &rre_sound_cpu && __atomic_load_n(&drv_state, __ATOMIC_RELAXED) == DRV_RUNNING;
}

static void drv_frame(void)
{
    uint64_t t0 = ppc_timebase();
    rre_sound_cpu.r[3] = 0;
    REC_FN___AXOutNewFrame(&rre_sound_cpu);
    rre_audio_stats.drv_ticks += ppc_timebase() - t0;
}

/* Game's thread: no driver frame is queued or running after this. */
static void drv_settle(void)
{
    int s = __atomic_load_n(&drv_state, __ATOMIC_ACQUIRE);
    if (__builtin_expect(s == DRV_IDLE, 1))
        return;
    s = DRV_QUEUED;
    if (__atomic_compare_exchange_n(&drv_state, &s, DRV_IDLE, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        rre_audio_stats.drv_claims++;
        drv_frame();
        return;
    }
    uint64_t t0 = ppc_timebase(), now = t0;
    int told = 0;
    while (__atomic_load_n(&drv_state, __ATOMIC_ACQUIRE) != DRV_IDLE) {
        now = ppc_timebase();
        if (now - t0 > TB_HZ / 20000) /* 50 us */
            usleep(50);
        if (now - t0 > TB_HZ && !told) {
            told = 1;
            rre_log("audio: the sound driver has been running for a second (lr %08X)\n", rre_sound_cpu.lr);
        }
    }
    rre_audio_stats.drv_waits++;
    rre_audio_stats.drv_wait_ticks += now - t0;
}

static int mix_busy(void)
{
    return mix_started && !mix_sync &&
           (__atomic_load_n(&drv_state, __ATOMIC_ACQUIRE) != DRV_IDLE || __atomic_load_n(&mix_pending, __ATOMIC_ACQUIRE));
}

static void mix_one(uint32_t out)
{
    uint64_t t0 = ppc_timebase();
    dsp_frame(NULL, out);
    rre_audio_stats.mix_ticks += ppc_timebase() - t0;
}

static void *mix_main(void *arg)
{
    (void)arg;
    rre_host_thread_start(RRE_THREAD_AUDIO);
#ifdef __vita__
    /* flush denormals to zero on this thread: the reverb's tails decay into them,
     * and the VFP takes them slowly (only values below ~1e-38 change) */
    {
        uint32_t f;
        __asm__ volatile("vmrs %0, fpscr" : "=r"(f));
        f |= 1u << 24;
        __asm__ volatile("vmsr fpscr, %0" : : "r"(f));
    }
#endif
    pthread_mutex_lock(&mix_mx);
    for (;;) {
        int drv = DRV_QUEUED;
        drv = __atomic_compare_exchange_n(&drv_state, &drv, DRV_RUNNING, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
        if (!drv && !mix_pending) {
            pthread_cond_wait(&mix_cv, &mix_mx);
            continue;
        }
        pthread_mutex_unlock(&mix_mx);
        if (drv) {
            drv_frame(); /* its __AXNextFrame sets mix_pending and mix_out */
            __atomic_store_n(&drv_state, DRV_IDLE, __ATOMIC_RELEASE);
        }
        mix_one(mix_out);
        pthread_mutex_lock(&mix_mx);
        __atomic_store_n(&mix_pending, 0, __ATOMIC_RELEASE);
        rre_raise_pi(0); /* a frame rre_audio_poll held back can start now */
        if (mix_sync) { /* the guest gave up on this thread */
            pthread_mutex_unlock(&mix_mx);
            return NULL;
        }
    }
    return NULL;
}

/* Wait for the mixer's frame. This never waits for long: the game froze on the
 * Vita at a race start with its thread blocked here, the mixer silent. So poll,
 * wake the mixer again every 2 ms in case a wake-up was lost, and after 300 ms
 * give up on the thread for good and mix inline, logging where the mixer was. */
static uint32_t mix_rewakes;

static void mix_join_wait(void);
static void mix_join(void)
{
    drv_settle();
    if (!mix_started || mix_sync || !__atomic_load_n(&mix_pending, __ATOMIC_ACQUIRE))
        return;
    uint64_t t0 = ppc_timebase();
    mix_join_wait();
    rre_audio_stats.join_ticks += ppc_timebase() - t0;
}
static void mix_join_wait(void)
{
    if (!__atomic_load_n(&mix_pending, __ATOMIC_ACQUIRE))
        return;
    uint64_t t0 = ppc_timebase(), last = t0;
    rre_audio_stats.join_waits++;
    while (__atomic_load_n(&mix_pending, __ATOMIC_ACQUIRE)) {
        uint64_t now = ppc_timebase();
        if (now - last > TB_HZ / 500) {
            last = now;
            pthread_mutex_lock(&mix_mx);
            pthread_cond_signal(&mix_cv);
            pthread_mutex_unlock(&mix_mx);
            if (mix_rewakes++ < 8)
                rre_log("audio: mixer late (%.0f ms), waking it again; it is at voice %d\n",
                        (double)(now - t0) * 1000.0 / TB_HZ, mix_where);
        }
        if (now - t0 > TB_HZ * 3 / 10) {
            rre_log("audio: mixer thread stuck for 300 ms at voice %d (frames mixed %llu); mixing inline from now on\n",
                    mix_where, (unsigned long long)rre_audio_stats.frames);
            mix_sync = 1;
            return;
        }
        usleep(50);
    }
}

HLE(__AXSyncPBs)
{
    if (!drv_on_mixer(c)) /* the mixer's thread has finished it by itself */
        mix_join(); /* the DSP's write-back of the last frame must be in before AX reads it */
    HLE_ORIG(__AXSyncPBs)(c);
}

/* The AI interrupt, on the game's thread: 1 if the mixer's thread does the frame. */
static int drv_start(Cpu *c)
{
    static uint64_t passes;
    static int quiet = 1000; /* frames since the last race pass */
    quiet = rre_race_passes != passes ? 0 : quiet + 1;
    passes = rre_race_passes;
    if (!rre_sound_thread || !mix_started || mix_sync || (rre_sound_thread < 2 && quiet > 40) ||
        RD32(c->r[13] + AX_CALLBACK) != 0x80201704u || RD32(c->r[13] + SND_CALLBACK2))
        return 0;
    if (snd_depth) {
        rre_audio_stats.drv_inline++;
        return 0;
    }
    mix_join();
    if (mix_sync)
        return 0;
    o_802056BC(c);
    rre_sound_cpu = *c; /* r2, r13 and the GQRs */
    rre_sound_cpu.msr &= ~0x8000u;
    rre_sound_cpu.lr = 0;
    rre_sound_cpu.r[1] = DRV_STACK - 0x20;
    rre_audio_stats.drv_frames++;
    pthread_mutex_lock(&mix_mx);
    __atomic_store_n(&drv_state, DRV_QUEUED, __ATOMIC_RELEASE);
    pthread_cond_signal(&mix_cv);
    pthread_mutex_unlock(&mix_mx);
    return 1;
}

/* the music streams: done by drv_start when the driver is on its own CPU state */
void f_802056BC(Cpu *c)
{
    if (c != &rre_sound_cpu)
        o_802056BC(c);
}

/* The ways into the sound library and AX, for every guest thread */
static inline int snd_enter(const Cpu *c)
{
    if (c == &rre_sound_cpu) /* the driver's own calls */
        return 0;
    drv_settle();
    snd_depth++; /* guest threads run one at a time */
    return 1;
}
#define SND_ENTRY(f, o) \
    void o(Cpu *c); \
    void f(Cpu *c) \
    { \
        int in = snd_enter(c); \
        o(c); \
        snd_depth -= in; \
    }
/* the library: what the rest of the game calls, its callbacks, and what its stream
 * threads (fn_802058C8) call; fn_80200720 is below */
SND_ENTRY(f_802001CC, o_802001CC) SND_ENTRY(f_80200244, o_80200244) SND_ENTRY(f_80200498, o_80200498)
SND_ENTRY(f_802004B0, o_802004B0) SND_ENTRY(f_802004EC, o_802004EC) SND_ENTRY(f_802006E0, o_802006E0)
SND_ENTRY(f_802007B4, o_802007B4) SND_ENTRY(f_8020086C, o_8020086C) SND_ENTRY(f_802008EC, o_802008EC)
SND_ENTRY(f_80200A68, o_80200A68) SND_ENTRY(f_80200B40, o_80200B40) SND_ENTRY(f_80200C20, o_80200C20)
SND_ENTRY(f_80200FE8, o_80200FE8) SND_ENTRY(f_802014E8, o_802014E8) SND_ENTRY(f_80201A08, o_80201A08)
SND_ENTRY(f_80202C54, o_80202C54) SND_ENTRY(f_80202C90, o_80202C90) SND_ENTRY(f_80202D68, o_80202D68)
SND_ENTRY(f_80202ECC, o_80202ECC) SND_ENTRY(f_80202F78, o_80202F78) SND_ENTRY(f_80202FB4, o_80202FB4)
SND_ENTRY(f_80203020, o_80203020) SND_ENTRY(f_8020302C, o_8020302C) SND_ENTRY(f_80203158, o_80203158)
SND_ENTRY(f_8020382C, o_8020382C) SND_ENTRY(f_80203950, o_80203950) SND_ENTRY(f_80203A34, o_80203A34)
SND_ENTRY(f_80203D40, o_80203D40) SND_ENTRY(f_8020404C, o_8020404C) SND_ENTRY(f_802041CC, o_802041CC)
SND_ENTRY(f_80204344, o_80204344) SND_ENTRY(f_80204454, o_80204454) SND_ENTRY(f_80204670, o_80204670)
SND_ENTRY(f_80204868, o_80204868) SND_ENTRY(f_80204974, o_80204974) SND_ENTRY(f_80204980, o_80204980)
SND_ENTRY(f_80204CFC, o_80204CFC) SND_ENTRY(f_80204DF4, o_80204DF4) SND_ENTRY(f_80204E38, o_80204E38)
SND_ENTRY(f_80204F20, o_80204F20) SND_ENTRY(f_80204F98, o_80204F98) SND_ENTRY(f_80205038, o_80205038)
SND_ENTRY(f_80205058, o_80205058) SND_ENTRY(f_80205118, o_80205118) SND_ENTRY(f_802051D8, o_802051D8)
/* AX, AXFX: also used by the movies' player */
SND_ENTRY(f_802735AC, o_802735AC) SND_ENTRY(f_802735B8, o_802735B8) SND_ENTRY(f_80273CF4, o_80273CF4)
SND_ENTRY(f_802744C4, o_802744C4) SND_ENTRY(f_80272C28, o_80272C28) SND_ENTRY(f_80272F30, o_80272F30)
SND_ENTRY(f_80272FB0, o_80272FB0) SND_ENTRY(f_802755B0, o_802755B0) SND_ENTRY(f_80275674, o_80275674)
SND_ENTRY(f_802756D0, o_802756D0) SND_ENTRY(f_8027571C, o_8027571C) SND_ENTRY(f_8027582C, o_8027582C)
SND_ENTRY(f_802758D0, o_802758D0) SND_ENTRY(f_80275968, o_80275968) SND_ENTRY(f_80275A00, o_80275A00)
SND_ENTRY(f_8027777C, o_8027777C) SND_ENTRY(f_802777E8, o_802777E8) SND_ENTRY(f_802778A8, o_802778A8)
/* MIX: the movies' player calls it directly */
SND_ENTRY(f_80278AA8, o_80278AA8) SND_ENTRY(f_80279924, o_80279924) SND_ENTRY(f_80279944, o_80279944)
SND_ENTRY(f_8027996C, o_8027996C)

/* void __AXNextFrame(void *sbuffer, void *buffer): build the next command list
 * (original), then do the DSP's work for this frame into buffer. */
HLE(__AXNextFrame)
{
    uint32_t out = c->r[4];
    HLE_ORIG(__AXNextFrame)(c);
    /* the aux buffers this frame's command list names (after __AXProcessAux turned
     * the ring): asked from AX's own getters, into a slot on a scratch frame */
    uint32_t sp = c->r[1], lr = c->lr, ain[2], aout[2];
    void (*get[4])(Cpu *) = {REC_FN___AXGetAuxAInput, REC_FN___AXGetAuxAOutput, REC_FN___AXGetAuxBInput,
                             REC_FN___AXGetAuxBOutput};
    uint32_t *dst[4] = {&ain[0], &aout[0], &ain[1], &aout[1]};
    c->r[1] = sp - 0x20;
    for (int i = 0; i < 4; i++) {
        c->r[3] = sp - 0x10;
        get[i](c);
        *dst[i] = RD32(sp - 0x10);
    }
    c->r[1] = sp, c->lr = lr;
    if (!pb_base) {
        REC_FN___AXGetPBs(c);
        pb_base = c->r[3];
    }
    if (mix_sync < 0) {
        const char *e = getenv("RRE_AUDIO_SYNC");
        mix_sync = e && *e == '1';
    }
    if (!mix_sync && !mix_started) {
        pthread_t t;
        pthread_attr_t a;
        pthread_attr_init(&a);
        pthread_attr_setstacksize(&a, 256 * 1024);
        pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&t, &a, mix_main, NULL) == 0)
            mix_started = 1;
        else
            mix_sync = 1;
        pthread_attr_destroy(&a);
    }
    if (drv_on_mixer(c)) { /* this thread mixes it next */
        memcpy(aux_in, ain, sizeof ain), memcpy(aux_out, aout, sizeof aout);
        mix_out = out;
        __atomic_store_n(&mix_pending, 1, __ATOMIC_RELEASE);
        return;
    }
    if (mix_sync) {
        memcpy(aux_in, ain, sizeof ain), memcpy(aux_out, aout, sizeof aout);
        mix_one(out);
        return;
    }
    mix_join();
    memcpy(aux_in, ain, sizeof ain), memcpy(aux_out, aout, sizeof aout); /* the mixer is idle now */
    if (mix_sync) { /* the join gave up */
        mix_one(out);
        return;
    }
    pthread_mutex_lock(&mix_mx);
    mix_out = out;
    __atomic_store_n(&mix_pending, 1, __ATOMIC_RELEASE);
    pthread_cond_signal(&mix_cv);
    pthread_mutex_unlock(&mix_mx);
}

/*
 * The state of the game's sound library, for the status log. In one Vita run the
 * effects and the music's refills stopped in the menus while the mixer went on
 * looping the last music it had; nothing logged said why.
 *   fn_80200720  the main loop's sound update (effects, then stream refills)
 *   fn_80201704  the AX frame callback (every 5 ms: positions, finished effects)
 *   fn_80201DA8  starts an effect; negative = it could not
 */
void o_80200720(Cpu *c);
void o_80201704(Cpu *c);
void o_80201DA8(Cpu *c);
static volatile uint32_t snd_updates, snd_callbacks, snd_starts, snd_start_fails, snd_start_unwanted, snd_last_error, snd_sda;
void f_80200720(Cpu *c)
{
    snd_sda = c->r[13];
    snd_updates++;
    int in = snd_enter(c);
    o_80200720(c);
    snd_depth -= in;
}
void f_80201704(Cpu *c)
{
    snd_callbacks++;
    o_80201704(c);
}
void f_80201DA8(Cpu *c)
{
    o_80201DA8(c);
    snd_starts++;
    /* the game's own choice: 80000016 the volume is outside the sound's range, 80000017
     * the sound has a chance of not playing (a percentage in its data) and did not */
    if (c->r[3] == 0x80000016u || c->r[3] == 0x80000017u)
        snd_start_unwanted++;
    else if ((int32_t)c->r[3] < 0) {
        snd_start_fails++;
        snd_last_error = c->r[3];
    }
}

void rre_audio_game_state(char *b, size_t size)
{
    static uint32_t l_up, l_cb, l_st, l_fail, l_unw;
    uint32_t up = snd_updates, cb = snd_callbacks, st = snd_starts, fail = snd_start_fails, unw = snd_start_unwanted;
    int effects = 0, n = 0;
    uint32_t groups = 0;
    for (uint32_t i = 0; i < 256; i++)
        effects += RD32(0x804BDE48u + 4 * i) != 0;
    for (uint32_t i = 0; i < 32; i++)
        groups |= (uint32_t)(RD8(0x804B9148u + 32 * i + 0x0C) != 0) << i;
    n = snprintf(b, size, "%u updates, %u callbacks, %d effects on, %u started (%u failed, last %08X, %u not wanted), groups %08X, disc %d;",
                 (unsigned)(up - l_up), (unsigned)(cb - l_cb), effects, (unsigned)(st - l_st), (unsigned)(fail - l_fail),
                 (unsigned)snd_last_error, (unsigned)(unw - l_unw), (unsigned)groups, snd_sda ? (int)RD32(snd_sda + 0xFFFFA080u) : 0);
    l_up = up, l_cb = cb, l_st = st, l_fail = fail, l_unw = unw;
    /* streams: state (3 playing, 4 paused), refill asked for (-1 none), AX voice with
     * its state, position now / last seen / half-way, thread state (0, 8 = ended) */
    for (uint32_t i = 0; i < 3 && n > 0 && (size_t)n < size; i++) {
        uint32_t s = 0x805A9AA0u + 0x114u * i, v = RD32(s + 0x4C);
        int ok = v >= 0x80000000u && v < 0x81800000u - 0x200u;
        n += snprintf(b + n, size - (size_t)n, " [%u refill %d voice %08X/%u pos %X/%X/%X thread %u]", RD16(s + 0x10),
                      (int)RD32(s + 0xB0), (unsigned)v, ok ? RD16(v + 0x146) : 0, ok ? (unsigned)rd32pb(v + 0x1B2) : 0,
                      (unsigned)RD32(s + 0xBC), (unsigned)RD32(s + 0xC0), RD16(0x805AA340u + 0x318u * i + 0x2C8));
    }
}
