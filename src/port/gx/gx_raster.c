/*
 * Software rasterizer for GX: clipping, triangle setup with perspective-correct
 * interpolation, the TEV color combiner, alpha test, depth test, blending, and
 * EFB copies (to the display / XFB and to textures in main memory).
 *
 * BP registers used here:
 *   0x00 GENMODE (texgens, channels, TEV stages, cull)   0x20/0x21 scissor, 0x59 offset
 *   0x22 line/point size      0x28-0x2F TEV order       0x30-0x3F texcoord scale
 *   0x40 Z mode   0x41 blend mode   0x42 constant alpha   0x43 PE control
 *   0x49-0x52 EFB copy        0xC0-0xDF TEV color/alpha env   0xF3 alpha test
 *   0xF6-0xFD konst select / swap tables
 */
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../hle.h"
#include "gx.h"

GxDisplay gx_display;

static uint32_t efb_color[EFB_W * EFB_H]; /* RGBA, R in the low byte */
static uint32_t efb_depth[EFB_W * EFB_H]; /* 24-bit */
static int cull_flip;
static uint64_t pixels_tested;

__attribute__((weak)) void rre_gx_present(void) {}

static void pool_init(void);

void gx_sw_init(void)
{
    for (int i = 0; i < EFB_W * EFB_H; i++)
        efb_depth[i] = 0xFFFFFF;
    gx_display.rgba = calloc(EFB_W * EFB_H, sizeof(uint32_t));
    const char *e = getenv("RRE_GX_CULL_FLIP");
    cull_flip = e && *e == '1';
    pool_init();
}

/* ------------------------------------------------------------ per-draw setup */

#define NATTR 32 /* 2 colors x 4 + 8 texcoords x 3 */

typedef struct {
    float x, y, z, iw;
    float a[NATTR]; /* attributes pre-multiplied by iw */
} SV;

#define INL static inline __attribute__((always_inline))

typedef struct {
    int texmap, texcoord, tex_en, chan;
    uint32_t cenv, aenv;
    int kc, ka;
    int kv[4]; /* konst color (rgb) and alpha selected for this stage */
    /* inputs a,b,c,d as indices into the per-pixel value bank (see shade_pixel) */
    uint8_t cin_e[4], cin_a[4], ain_e[4];
} Stage;

enum { B_PREV, B_C0, B_C1, B_C2, B_TEX, B_RAS, B_KONST, B_ONE, B_HALF, B_ZERO, B_N };

typedef struct {
    int nstages, ntex;
    Stage st[16];
    int swap[4][4];
    GxTexture tex[8];
    int tex_ok[8];
    float tscale[8][2];
    int sc_x0, sc_y0, sc_x1, sc_y1;
    float off_x, off_y;
    int z_en, z_func, z_upd, z_early;
    int alpha_ref[2], alpha_cmp[2], alpha_logic;
    uint32_t blend;
    int dst_alpha_fmt;
    int const_alpha;
    int nattr;
} DrawState;

static DrawState ds;

static int konst_value(int sel, int ch);

static void setup_state(void)
{
    uint32_t gm = gx.bp[0x00];
    ds.ntex = (int)(gm & 15);
    ds.nstages = (int)((gm >> 10) & 15) + 1;
    ds.nattr = 8 + 3 * ds.ntex;
    for (int s = 0; s < ds.nstages; s++) {
        Stage *st = &ds.st[s];
        uint32_t tref = gx.bp[0x28 + s / 2] >> (12 * (s & 1));
        st->texmap = (int)(tref & 7);
        st->texcoord = (int)((tref >> 3) & 7);
        st->tex_en = (int)((tref >> 6) & 1);
        st->chan = (int)((tref >> 7) & 7);
        st->cenv = gx.bp[0xC0 + 2 * s];
        st->aenv = gx.bp[0xC1 + 2 * s];
        uint32_t ks = gx.bp[0xF6 + s / 2];
        st->kc = (int)((ks >> ((s & 1) ? 14 : 4)) & 31);
        st->ka = (int)((ks >> ((s & 1) ? 19 : 9)) & 31);
        for (int i = 0; i < 3; i++)
            st->kv[i] = konst_value(st->kc, i);
        st->kv[3] = konst_value(st->ka, 3);
        for (int k = 0; k < 4; k++) {
            int sel = (int)((st->cenv >> (12 - 4 * k)) & 15);
            static const uint8_t ce[16] = {B_PREV, B_PREV, B_C0, B_C0, B_C1, B_C1, B_C2, B_C2,
                                           B_TEX, B_TEX, B_RAS, B_RAS, B_ONE, B_HALF, B_KONST, B_ZERO};
            st->cin_e[k] = ce[sel];
            st->cin_a[k] = sel < 12 && (sel & 1);
            static const uint8_t ae[8] = {B_PREV, B_C0, B_C1, B_C2, B_TEX, B_RAS, B_KONST, B_ZERO};
            st->ain_e[k] = ae[(st->aenv >> (13 - 3 * k)) & 7];
        }
    }
    for (int i = 0; i < 4; i++) {
        uint32_t a = gx.bp[0xF6 + 2 * i], b = gx.bp[0xF7 + 2 * i];
        ds.swap[i][0] = (int)(a & 3);
        ds.swap[i][1] = (int)((a >> 2) & 3);
        ds.swap[i][2] = (int)(b & 3);
        ds.swap[i][3] = (int)((b >> 2) & 3);
    }
    memset(ds.tex_ok, 0, sizeof ds.tex_ok);
    for (int s = 0; s < ds.nstages; s++) {
        int m = ds.st[s].texmap;
        if (ds.st[s].tex_en && !ds.tex_ok[m])
            ds.tex_ok[m] = gx_texture_get(m, &ds.tex[m]) ? 1 : -1;
    }
    for (int t = 0; t < 8; t++) {
        ds.tscale[t][0] = (float)((gx.bp[0x30 + 2 * t] & 0xFFFF) + 1);
        ds.tscale[t][1] = (float)((gx.bp[0x31 + 2 * t] & 0xFFFF) + 1);
    }
    uint32_t off = gx.bp[0x59];
    ds.off_x = (float)((int)(off & 0x3FF) * 2 - 342);
    ds.off_y = (float)((int)((off >> 10) & 0x3FF) * 2 - 342);
    uint32_t tl = gx.bp[0x20], br = gx.bp[0x21];
    ds.sc_x0 = (int)((tl >> 12) & 0x7FF) - 342 - (int)ds.off_x;
    ds.sc_y0 = (int)(tl & 0x7FF) - 342 - (int)ds.off_y;
    ds.sc_x1 = (int)((br >> 12) & 0x7FF) - 342 - (int)ds.off_x;
    ds.sc_y1 = (int)(br & 0x7FF) - 342 - (int)ds.off_y;
    if (ds.sc_x0 < 0) ds.sc_x0 = 0;
    if (ds.sc_y0 < 0) ds.sc_y0 = 0;
    if (ds.sc_x1 > EFB_W - 1) ds.sc_x1 = EFB_W - 1;
    if (ds.sc_y1 > EFB_H - 1) ds.sc_y1 = EFB_H - 1;
    uint32_t zm = gx.bp[0x40];
    ds.z_en = (int)(zm & 1);
    ds.z_func = (int)((zm >> 1) & 7);
    ds.z_upd = (int)((zm >> 4) & 1);
    ds.z_early = (int)((gx.bp[0x43] >> 6) & 1);
    uint32_t at = gx.bp[0xF3];
    ds.alpha_ref[0] = (int)(at & 255);
    ds.alpha_ref[1] = (int)((at >> 8) & 255);
    ds.alpha_cmp[0] = (int)((at >> 16) & 7);
    ds.alpha_cmp[1] = (int)((at >> 19) & 7);
    ds.alpha_logic = (int)((at >> 22) & 3);
    ds.blend = gx.bp[0x41];
    ds.dst_alpha_fmt = (gx.bp[0x43] & 7) == 1;
    ds.const_alpha = (gx.bp[0x42] & 0x100) ? (int)(gx.bp[0x42] & 255) : -1;
}

/* ------------------------------------------------------------ pixel pipeline */

INL int compare(int func, int a, int b)
{
    switch (func) {
    case 0: return 0;
    case 1: return a < b;
    case 2: return a == b;
    case 3: return a <= b;
    case 4: return a > b;
    case 5: return a != b;
    case 6: return a >= b;
    default: return 1;
    }
}

INL int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

INL int wrap_coord(int c, int size, int mode)
{
    if (mode == 1) {
        c %= size;
        return c < 0 ? c + size : c;
    }
    if (mode == 2) {
        int p = 2 * size;
        c %= p;
        if (c < 0)
            c += p;
        return c < size ? c : p - 1 - c;
    }
    return clampi(c, 0, size - 1);
}

/* floor without a libm call; clamps huge values so the int conversion is defined */
INL int ifloor(float f)
{
    if (!(f > -1e8f && f < 1e8f))
        return f > 0 ? 100000000 : -100000000;
    int i = (int)f;
    return i - (f < (float)i);
}

INL void sample(const GxTexture *t, float s, float tt, int out[4])
{
    if (!t->linear) {
        int x = wrap_coord(ifloor(s), t->w, t->wrap_s), y = wrap_coord(ifloor(tt), t->h, t->wrap_t);
        uint32_t c = t->rgba[y * t->w + x];
        for (int i = 0; i < 4; i++)
            out[i] = (int)((c >> (8 * i)) & 255);
        return;
    }
    s -= 0.5f, tt -= 0.5f;
    int x0 = ifloor(s), y0 = ifloor(tt);
    int wx = (int)((s - (float)x0) * 256), wy = (int)((tt - (float)y0) * 256);
    wx = clampi(wx, 0, 256), wy = clampi(wy, 0, 256);
    int xa = wrap_coord(x0, t->w, t->wrap_s), xb = wrap_coord(x0 + 1, t->w, t->wrap_s);
    int ya = wrap_coord(y0, t->h, t->wrap_t), yb = wrap_coord(y0 + 1, t->h, t->wrap_t);
    uint32_t c00 = t->rgba[ya * t->w + xa], c10 = t->rgba[ya * t->w + xb];
    uint32_t c01 = t->rgba[yb * t->w + xa], c11 = t->rgba[yb * t->w + xb];
    for (int i = 0; i < 4; i++) {
        int sh = 8 * i;
        int top = (int)((c00 >> sh) & 255) * (256 - wx) + (int)((c10 >> sh) & 255) * wx;
        int bot = (int)((c01 >> sh) & 255) * (256 - wx) + (int)((c11 >> sh) & 255) * wx;
        out[i] = (top * (256 - wy) + bot * wy) >> 16;
    }
}

static int konst_value(int sel, int ch)
{
    static const int frac[8] = {255, 223, 191, 159, 128, 96, 64, 32};
    if (sel < 8)
        return frac[sel];
    if (sel >= 12 && sel <= 15)
        return gx.konst[sel - 12][ch];
    if (sel >= 16)
        return gx.konst[(sel - 16) & 3][(sel - 16) >> 2];
    return 0;
}

/* one TEV operation on one component (non-compare mode) */
INL int tev_op(int a, int b, int c, int d, int bias, int sub, int scale, int clamp)
{
    a &= 255, b &= 255, c &= 255;
    c += c >> 7;
    int lerp = (a * (256 - c) + b * c + (sub ? 127 : 128)) >> 8;
    int v = d + (sub ? -lerp : lerp) + (bias == 1 ? 128 : bias == 2 ? -128 : 0);
    v = scale == 3 ? v / 2 : v << scale;
    return clamp ? clampi(v, 0, 255) : clampi(v, -1024, 1023);
}

static int tev_cmp(int mode, int eq, const int a[4], const int b[4], int ch)
{
    uint32_t va, vb;
    switch (mode) {
    case 0: va = (uint32_t)a[0] & 255, vb = (uint32_t)b[0] & 255; break;
    case 1: va = ((uint32_t)a[1] & 255) << 8 | ((uint32_t)a[0] & 255);
            vb = ((uint32_t)b[1] & 255) << 8 | ((uint32_t)b[0] & 255); break;
    case 2: va = ((uint32_t)a[2] & 255) << 16 | ((uint32_t)a[1] & 255) << 8 | ((uint32_t)a[0] & 255);
            vb = ((uint32_t)b[2] & 255) << 16 | ((uint32_t)b[1] & 255) << 8 | ((uint32_t)b[0] & 255); break;
    default: va = (uint32_t)a[ch] & 255, vb = (uint32_t)b[ch] & 255; break;
    }
    return eq ? va == vb : va > vb;
}

INL void blend_pixel(uint32_t *dst, const int src[4])
{
    uint32_t d = *dst, b = ds.blend;
    int dc[4] = {(int)(d & 255), (int)((d >> 8) & 255), (int)((d >> 16) & 255), (int)(d >> 24)};
    int da = ds.dst_alpha_fmt ? dc[3] : 255;
    int out[4];
    if (b & 1) {
        if (b & (1u << 11)) { /* subtract */
            for (int i = 0; i < 4; i++)
                out[i] = clampi(dc[i] - src[i], 0, 255);
        } else {
            int sf = (int)((b >> 8) & 7), df = (int)((b >> 5) & 7);
            for (int i = 0; i < 4; i++) {
                int fs, fd;
                switch (sf) {
                case 0: fs = 0; break; case 1: fs = 255; break;
                case 2: fs = dc[i]; break; case 3: fs = 255 - dc[i]; break;
                case 4: fs = src[3]; break; case 5: fs = 255 - src[3]; break;
                case 6: fs = da; break; default: fs = 255 - da; break;
                }
                switch (df) {
                case 0: fd = 0; break; case 1: fd = 255; break;
                case 2: fd = src[i]; break; case 3: fd = 255 - src[i]; break;
                case 4: fd = src[3]; break; case 5: fd = 255 - src[3]; break;
                case 6: fd = da; break; default: fd = 255 - da; break;
                }
                int t = src[i] * fs + dc[i] * fd + 128; /* (x + 128) / 255 without a divide */
                out[i] = clampi((t + (t >> 8)) >> 8, 0, 255);
            }
        }
    } else if (b & 2) { /* logic op */
        int op = (int)((b >> 12) & 15);
        for (int i = 0; i < 4; i++) {
            int s = src[i], t = dc[i], r;
            switch (op) {
            case 0: r = 0; break; case 1: r = s & t; break; case 2: r = s & ~t; break; case 3: r = s; break;
            case 4: r = ~s & t; break; case 5: r = t; break; case 6: r = s ^ t; break; case 7: r = s | t; break;
            case 8: r = ~(s | t); break; case 9: r = ~(s ^ t); break; case 10: r = ~t; break; case 11: r = s | ~t; break;
            case 12: r = ~s; break; case 13: r = ~s | t; break; case 14: r = ~(s & t); break; default: r = 255; break;
            }
            out[i] = r & 255;
        }
    } else {
        memcpy(out, src, sizeof out);
    }
    if (ds.const_alpha >= 0)
        out[3] = ds.const_alpha;
    uint32_t res = d;
    if (b & 8)
        res = (res & 0xFF000000u) | (uint32_t)out[0] | (uint32_t)out[1] << 8 | (uint32_t)out[2] << 16;
    if (b & 16)
        res = (res & 0x00FFFFFFu) | (uint32_t)out[3] << 24;
    *dst = res;
}

static void shade_pixel(int x, int y, float z, const float *attr)
{
    int idx = y * EFB_W + x;
    uint32_t zi = (uint32_t)clampi((int)z, 0, 0xFFFFFF);
    int early = ds.z_early || !(ds.alpha_cmp[0] != 7 || ds.alpha_cmp[1] != 7);
    if (ds.z_en && early) {
        if (!compare(ds.z_func, (int)zi, (int)efb_depth[idx]))
            return;
    }

    int ras[2][4];
    for (int c = 0; c < 2; c++)
        for (int i = 0; i < 4; i++)
            ras[c][i] = clampi((int)attr[c * 4 + i], 0, 255);

    /* value bank: TEV registers, this stage's texture / rasterized / konst colors, constants */
    int bank[B_N][4];
    for (int r = 0; r < 4; r++)
        for (int i = 0; i < 4; i++)
            bank[r][i] = gx.tevreg[r][i];
    for (int i = 0; i < 4; i++)
        bank[B_ONE][i] = 255, bank[B_HALF][i] = 128, bank[B_ZERO][i] = 0;
    int (*reg)[4] = bank;

    int last_c = 0, last_a = 0;
    for (int s = 0; s < ds.nstages; s++) {
        const Stage *st = &ds.st[s];
        int *tex = bank[B_TEX], *rc = bank[B_RAS], tmp[4];
        if (st->tex_en && ds.tex_ok[st->texmap] == 1 && st->texcoord < ds.ntex) {
            const float *tc = attr + 8 + 3 * st->texcoord;
            float q = tc[2] != 0 ? tc[2] : 1.0f;
            sample(&ds.tex[st->texmap], tc[0] / q * ds.tscale[st->texcoord][0],
                   tc[1] / q * ds.tscale[st->texcoord][1], tmp);
            int sw = (int)((st->aenv >> 2) & 3);
            for (int i = 0; i < 4; i++)
                tex[i] = tmp[ds.swap[sw][i]];
        } else {
            tex[0] = tex[1] = tex[2] = tex[3] = 255;
        }
        if (st->chan <= 1) {
            int sw = (int)(st->aenv & 3);
            for (int i = 0; i < 4; i++)
                rc[i] = ras[st->chan][ds.swap[sw][i]];
        } else {
            rc[0] = rc[1] = rc[2] = rc[3] = 0;
        }
        memcpy(bank[B_KONST], st->kv, sizeof st->kv);

        /* inputs a, b, c, d: rgb in [0..2], the alpha env's input in [3] */
        int cin[4][4];
        uint32_t ce = st->cenv, ae = st->aenv;
        for (int k = 0; k < 4; k++) {
            const int *src = bank[st->cin_e[k]];
            if (st->cin_a[k])
                cin[k][0] = cin[k][1] = cin[k][2] = src[3];
            else
                cin[k][0] = src[0], cin[k][1] = src[1], cin[k][2] = src[2];
            cin[k][3] = bank[st->ain_e[k]][3];
        }

        int out[4];
        int cbias = (int)((ce >> 16) & 3), csub = (int)((ce >> 18) & 1), cclamp = (int)((ce >> 19) & 1);
        int cscale = (int)((ce >> 20) & 3), cdest = (int)((ce >> 22) & 3);
        int abias = (int)((ae >> 16) & 3), asub = (int)((ae >> 18) & 1), aclamp = (int)((ae >> 19) & 1);
        int ascale = (int)((ae >> 20) & 3), adest = (int)((ae >> 22) & 3);
        for (int i = 0; i < 3; i++) {
            if (cbias == 3) {
                int v = cin[3][i] + (tev_cmp(cscale, csub, cin[0], cin[1], i) ? (cin[2][i] & 255) : 0);
                out[i] = cclamp ? clampi(v, 0, 255) : clampi(v, -1024, 1023);
            } else {
                out[i] = tev_op(cin[0][i], cin[1][i], cin[2][i], cin[3][i], cbias, csub, cscale, cclamp);
            }
        }
        if (abias == 3) {
            int ca[4] = {cin[0][0], cin[0][1], cin[0][2], cin[0][3]}, cb[4] = {cin[1][0], cin[1][1], cin[1][2], cin[1][3]};
            int v = cin[3][3] + (tev_cmp(ascale, asub, ca, cb, 3) ? (cin[2][3] & 255) : 0);
            out[3] = aclamp ? clampi(v, 0, 255) : clampi(v, -1024, 1023);
        } else {
            out[3] = tev_op(cin[0][3], cin[1][3], cin[2][3], cin[3][3], abias, asub, ascale, aclamp);
        }
        for (int i = 0; i < 3; i++)
            reg[cdest][i] = out[i];
        reg[adest][3] = out[3];
        last_c = cdest, last_a = adest;
    }

    int col[4] = {reg[last_c][0] & 255, reg[last_c][1] & 255, reg[last_c][2] & 255, reg[last_a][3] & 255};

    /* alpha test */
    int a0 = compare(ds.alpha_cmp[0], col[3], ds.alpha_ref[0]);
    int a1 = compare(ds.alpha_cmp[1], col[3], ds.alpha_ref[1]);
    int pass;
    switch (ds.alpha_logic) {
    case 0: pass = a0 && a1; break;
    case 1: pass = a0 || a1; break;
    case 2: pass = a0 != a1; break;
    default: pass = a0 == a1; break;
    }
    if (!pass) {
        if (ds.z_en && early && ds.z_upd)
            efb_depth[idx] = zi;
        return;
    }
    if (ds.z_en && !early && !compare(ds.z_func, (int)zi, (int)efb_depth[idx]))
        return;
    if (ds.z_en && ds.z_upd)
        efb_depth[idx] = zi;
    blend_pixel(&efb_color[idx], col);
}

/* ------------------------------------------------------------ triangles */

typedef struct {
    const SV *v0, *v1, *v2;
    float inv;
    int minx, maxx, miny, maxy;
} TriJob;

/* Rasterize rows y = miny + first, + step, ...: barycentrics are linear in x
 * along a row, so each row's covered span is solved directly. */
static void raster_rows(const TriJob *j, int first, int step)
{
    const SV *v0 = j->v0, *v1 = j->v1, *v2 = j->v2;
    float inv = j->inv;
    float a0 = (v1->y - v2->y) * inv, a1 = (v2->y - v0->y) * inv, a2 = -(a0 + a1);
    float attr[NATTR];
    uint64_t tested = 0;
    for (int y = j->miny + first; y <= j->maxy; y += step) {
        float py = (float)y + 0.5f;
        float b0 = ((v1->x * v2->y - v2->x * v1->y) + py * (v2->x - v1->x)) * inv;
        float b1 = ((v2->x * v0->y - v0->x * v2->y) + py * (v0->x - v2->x)) * inv;
        float b2 = 1.0f - b0 - b1;
        /* span where a*px + b >= 0 for all three, widened by a pixel for safety */
        float lo = (float)j->minx, hi = (float)j->maxx + 1.0f;
        float as[3] = {a0, a1, a2}, bs[3] = {b0, b1, b2};
        for (int k = 0; k < 3; k++) {
            if (as[k] > 0)
                lo = fmaxf(lo, -bs[k] / as[k] - 1.0f);
            else if (as[k] < 0)
                hi = fminf(hi, -bs[k] / as[k] + 1.0f);
            else if (bs[k] < 0)
                hi = lo - 1;
        }
        int x0 = lo > (float)j->minx ? (int)lo : j->minx;
        int x1 = hi < (float)j->maxx ? (int)hi : j->maxx;
        for (int x = x0; x <= x1; x++) {
            float px = (float)x + 0.5f;
            float w0 = a0 * px + b0, w1 = a1 * px + b1, w2 = a2 * px + b2;
            tested++;
            if (w0 < 0 || w1 < 0 || w2 < 0)
                continue;
            float iw = w0 * v0->iw + w1 * v1->iw + w2 * v2->iw;
            float rw = iw != 0 ? 1.0f / iw : 0;
            for (int i = 0; i < ds.nattr; i++)
                attr[i] = (w0 * v0->a[i] + w1 * v1->a[i] + w2 * v2->a[i]) * rw;
            float z = w0 * v0->z + w1 * v1->z + w2 * v2->z;
            shade_pixel(x, y, z, attr);
        }
    }
    __atomic_fetch_add(&pixels_tested, tested, __ATOMIC_RELAXED);
}

/* Worker pool: big triangles are split by rows (row y goes to thread y % n), so
 * every pixel is still written by exactly one thread, in draw order. */
#define MAX_WORKERS 15
static int nworkers;
static __attribute__((unused)) pthread_t workers[MAX_WORKERS]; /* no pool on the Vita */
static pthread_mutex_t pool_mx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t pool_go = PTHREAD_COND_INITIALIZER, pool_done = PTHREAD_COND_INITIALIZER;
static TriJob pool_job;
static unsigned pool_gen;
static int pool_pending;

static __attribute__((unused)) void *worker_main(void *arg)
{
    int id = (int)(intptr_t)arg;
    unsigned seen = 0;
    pthread_mutex_lock(&pool_mx);
    for (;;) {
        while (pool_gen == seen)
            pthread_cond_wait(&pool_go, &pool_mx);
        seen = pool_gen;
        TriJob j = pool_job;
        pthread_mutex_unlock(&pool_mx);
        raster_rows(&j, id + 1, nworkers + 1);
        pthread_mutex_lock(&pool_mx);
        if (--pool_pending == 0)
            pthread_cond_signal(&pool_done);
    }
    return NULL;
}

static void pool_run(const TriJob *j)
{
    pthread_mutex_lock(&pool_mx);
    pool_job = *j;
    pool_pending = nworkers;
    pool_gen++;
    pthread_cond_broadcast(&pool_go);
    pthread_mutex_unlock(&pool_mx);
    raster_rows(j, 0, nworkers + 1);
    pthread_mutex_lock(&pool_mx);
    while (pool_pending)
        pthread_cond_wait(&pool_done, &pool_mx);
    pthread_mutex_unlock(&pool_mx);
}

static void pool_init(void)
{
#ifndef __vita__
    long n = sysconf(_SC_NPROCESSORS_ONLN) - 1;
    const char *e = getenv("RRE_GX_THREADS");
    if (e)
        n = atoi(e) - 1;
    if (n > MAX_WORKERS)
        n = MAX_WORKERS;
    for (int i = 0; i < n; i++)
        if (pthread_create(&workers[i], NULL, worker_main, (void *)(intptr_t)i) == 0)
            nworkers++;
#endif
}

static void raster_tri(const SV *v0, const SV *v1, const SV *v2)
{
    float area = (v1->x - v0->x) * (v2->y - v0->y) - (v2->x - v0->x) * (v1->y - v0->y);
    if (area == 0 || !isfinite(area))
        return;
    int minx = (int)floorf(fminf(v0->x, fminf(v1->x, v2->x)));
    int maxx = (int)ceilf(fmaxf(v0->x, fmaxf(v1->x, v2->x)));
    int miny = (int)floorf(fminf(v0->y, fminf(v1->y, v2->y)));
    int maxy = (int)ceilf(fmaxf(v0->y, fmaxf(v1->y, v2->y)));
    if (minx < ds.sc_x0) minx = ds.sc_x0;
    if (miny < ds.sc_y0) miny = ds.sc_y0;
    if (maxx > ds.sc_x1) maxx = ds.sc_x1;
    if (maxy > ds.sc_y1) maxy = ds.sc_y1;
    if (minx > maxx || miny > maxy)
        return;
    gx_stats.tris++;

    TriJob j = {v0, v1, v2, 1.0f / area, minx, maxx, miny, maxy};
    if (nworkers > 0 && (maxx - minx + 1) * (maxy - miny + 1) >= 4096)
        pool_run(&j);
    else
        raster_rows(&j, 0, 1);
}

static void to_screen(const GxVert *v, SV *o)
{
    float iw = v->pos[3] != 0 ? 1.0f / v->pos[3] : 0;
    o->x = gx_xf_float(0x101D) + v->pos[0] * iw * gx_xf_float(0x101A) - 342.0f - ds.off_x;
    o->y = gx_xf_float(0x101E) + v->pos[1] * iw * gx_xf_float(0x101B) - 342.0f - ds.off_y;
    o->z = gx_xf_float(0x101F) + v->pos[2] * iw * gx_xf_float(0x101C);
    o->iw = iw;
    for (int c = 0; c < 2; c++)
        for (int i = 0; i < 4; i++)
            o->a[c * 4 + i] = v->color[c][i] * iw;
    for (int t = 0; t < ds.ntex; t++)
        for (int i = 0; i < 3; i++)
            o->a[8 + 3 * t + i] = v->tex[t][i] * iw;
}

static void lerp_vert(const GxVert *a, const GxVert *b, float t, GxVert *o)
{
    const float *pa = (const float *)a, *pb = (const float *)b;
    float *po = (float *)o;
    for (size_t i = 0; i < sizeof(GxVert) / sizeof(float); i++)
        po[i] = pa[i] + (pb[i] - pa[i]) * t;
}

/* distance to each clip plane (>= 0 inside): GX clip space is -w<=x,y<=w, -w<=z<=0 */
static float plane_dist(const GxVert *v, int p)
{
    const float *q = v->pos;
    switch (p) {
    case 0: return q[3] - q[0];
    case 1: return q[3] + q[0];
    case 2: return q[3] - q[1];
    case 3: return q[3] + q[1];
    case 4: return -q[2];
    default: return q[2] + q[3];
    }
}

static void draw_tri(const GxVert *a, const GxVert *b, const GxVert *c)
{
    int cull = (int)((gx.bp[0x00] >> 14) & 3);
    if (cull == 3)
        return;

    GxVert buf[2][12];
    int n = 3, cur = 0;
    buf[0][0] = *a, buf[0][1] = *b, buf[0][2] = *c;
    int need_clip = 0;
    for (int p = 0; p < 6; p++)
        for (int i = 0; i < 3; i++)
            if (plane_dist(&buf[0][i], p) < 0)
                need_clip = 1;
    if (need_clip) {
        for (int p = 0; p < 6 && n >= 3; p++) {
            GxVert *in = buf[cur], *out = buf[cur ^ 1];
            int m = 0;
            for (int i = 0; i < n && m < 11; i++) {
                const GxVert *s = &in[i], *e = &in[(i + 1) % n];
                float ds_ = plane_dist(s, p), de = plane_dist(e, p);
                if (ds_ >= 0)
                    out[m++] = *s;
                if ((ds_ >= 0) != (de >= 0) && m < 11)
                    lerp_vert(s, e, ds_ / (ds_ - de), &out[m++]);
            }
            n = m;
            cur ^= 1;
        }
        if (n < 3)
            return;
    }
    SV sv[12];
    for (int i = 0; i < n; i++)
        to_screen(&buf[cur][i], &sv[i]);
    float area = (sv[1].x - sv[0].x) * (sv[2].y - sv[0].y) - (sv[2].x - sv[0].x) * (sv[1].y - sv[0].y);
    if (cull_flip)
        area = -area;
    if ((cull == 1 && area < 0) || (cull == 2 && area > 0))
        return;
    for (int i = 1; i + 1 < n; i++)
        raster_tri(&sv[0], &sv[i], &sv[i + 1]);
}

/* Lines and points: screen-space quads of the GX line width / point size (1/6 pixel units). */
static void draw_quad_at(const SV *a, const SV *b, float half)
{
    float dx = b->x - a->x, dy = b->y - a->y;
    SV q[4] = {*a, *a, *b, *b};
    if (fabsf(dx) >= fabsf(dy)) { /* x-major: widen vertically */
        q[0].y -= half, q[1].y += half, q[2].y += half, q[3].y -= half;
    } else {
        q[0].x -= half, q[1].x += half, q[2].x += half, q[3].x -= half;
    }
    raster_tri(&q[0], &q[1], &q[2]);
    raster_tri(&q[0], &q[2], &q[3]);
}

static int visible(const GxVert *v)
{
    return v->pos[3] > 0 && plane_dist(v, 4) >= 0 && plane_dist(v, 5) >= 0;
}

static void draw_line(const GxVert *a, const GxVert *b)
{
    if (!visible(a) || !visible(b))
        return;
    SV sa, sb;
    to_screen(a, &sa);
    to_screen(b, &sb);
    float w = (float)(gx.bp[0x22] & 255) / 6.0f;
    draw_quad_at(&sa, &sb, fmaxf(w, 1.0f) * 0.5f);
}

static void draw_point(const GxVert *a)
{
    if (!visible(a))
        return;
    SV s, e;
    to_screen(a, &s);
    float half = fmaxf((float)((gx.bp[0x22] >> 8) & 255) / 6.0f, 1.0f) * 0.5f;
    s.x -= half, e = s, e.x += 2 * half;
    draw_quad_at(&s, &e, half);
}

static void gx_draw_inner(int prim, GxVert *v, int n);

#ifndef REC_TRACE
void gx_sw_draw(int prim, GxVert *v, int n)
{
    gx_draw_inner(prim, v, n);
    gx_stats.pixels = pixels_tested;
}
#else
#include <time.h>

/* PC debug builds: report draws that take over 20 ms, with their geometry. */
void gx_sw_draw(int prim, GxVert *v, int n)
{
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    uint64_t px0 = pixels_tested, tri0 = gx_stats.tris;
    gx_draw_inner(prim, v, n);
    gx_stats.pixels = pixels_tested;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
    static int logged;
    if (ms > 20 && logged < 20) {
        logged++;
        rre_log("gx: slow draw %.1f ms: prim %d, %d verts, %llu tris, %llu px; stages %d texgens %d; "
                "v0 clip (%g %g %g %g) scissor %d,%d-%d,%d\n",
                ms, prim, n, (unsigned long long)(gx_stats.tris - tri0), (unsigned long long)(pixels_tested - px0),
                ds.nstages, ds.ntex, v[0].pos[0], v[0].pos[1], v[0].pos[2], v[0].pos[3], ds.sc_x0, ds.sc_y0,
                ds.sc_x1, ds.sc_y1);
        for (int i = 0; i < n && i < 4; i++) {
            SV s;
            to_screen(&v[i], &s);
            rre_log("    v%d screen (%g, %g, z %g)\n", i, s.x, s.y, s.z);
        }
    }
}
#endif

static void gx_draw_inner(int prim, GxVert *v, int n)
{
    setup_state();
    switch (prim) {
    case 0: case 1: /* quads */
        for (int i = 0; i + 3 < n; i += 4) {
            draw_tri(&v[i], &v[i + 1], &v[i + 2]);
            draw_tri(&v[i], &v[i + 2], &v[i + 3]);
        }
        break;
    case 2:
        for (int i = 0; i + 2 < n; i += 3)
            draw_tri(&v[i], &v[i + 1], &v[i + 2]);
        break;
    case 3:
        for (int i = 2; i < n; i++) {
            if (i & 1)
                draw_tri(&v[i - 1], &v[i - 2], &v[i]);
            else
                draw_tri(&v[i - 2], &v[i - 1], &v[i]);
        }
        break;
    case 4:
        for (int i = 2; i < n; i++)
            draw_tri(&v[0], &v[i - 1], &v[i]);
        break;
    case 5:
        for (int i = 0; i + 1 < n; i += 2)
            draw_line(&v[i], &v[i + 1]);
        break;
    case 6:
        for (int i = 1; i < n; i++)
            draw_line(&v[i - 1], &v[i]);
        break;
    default:
        for (int i = 0; i < n; i++)
            draw_point(&v[i]);
        break;
    }
}

/* ------------------------------------------------------------ EFB copies */

static void efb_pixel(int x, int y, int depth, int out[4])
{
    x = clampi(x, 0, EFB_W - 1), y = clampi(y, 0, EFB_H - 1);
    if (depth) {
        uint32_t z = efb_depth[y * EFB_W + x];
        out[0] = (int)(z >> 16), out[1] = (int)((z >> 8) & 255), out[2] = (int)(z & 255), out[3] = 255;
        return;
    }
    uint32_t c = efb_color[y * EFB_W + x];
    out[0] = (int)(c & 255), out[1] = (int)((c >> 8) & 255), out[2] = (int)((c >> 16) & 255);
    out[3] = (gx.bp[0x43] & 7) == 1 ? (int)(c >> 24) : 255;
}

void gx_sw_efb_copy(uint32_t cmd)
{
    int sx = (int)(gx.bp[0x49] & 0x3FF), sy = (int)((gx.bp[0x49] >> 10) & 0x3FF);
    int w = (int)(gx.bp[0x4A] & 0x3FF) + 1, h = (int)((gx.bp[0x4A] >> 10) & 0x3FF) + 1;
    int to_xfb = (cmd >> 14) & 1;

    if (to_xfb) {
        gx_stats.xfb_copies++;
        int ow = w > EFB_W ? EFB_W : w, oh = h > EFB_H ? EFB_H : h;
        for (int y = 0; y < oh; y++)
            for (int x = 0; x < ow; x++) {
                int c[4];
                efb_pixel(sx + x, sy + y, 0, c);
                gx_display.rgba[y * ow + x] = (uint32_t)c[0] | (uint32_t)c[1] << 8 | (uint32_t)c[2] << 16 | 0xFF000000u;
            }
        gx_display.w = ow;
        gx_display.h = oh;
        gx_display.count++;
        gx_texture_flush_cache();
        rre_gx_present();
    } else {
        gx_stats.tex_copies++;
        gx_encode_efb_copy(cmd, sx, sy, w, h, efb_pixel);
    }

    if (cmd & (1u << 11)) { /* clear the source rectangle */
        uint32_t ar = gx.bp[0x4F], gb = gx.bp[0x50];
        uint32_t clr = (ar & 255) | (gb >> 8 & 255) << 8 | (gb & 255) << 16 | (ar >> 8 & 255) << 24;
        uint32_t z = gx.bp[0x51] & 0xFFFFFF;
        uint32_t mask = ((gx.bp[0x41] & 8) ? 0x00FFFFFFu : 0) | ((gx.bp[0x41] & 16) ? 0xFF000000u : 0);
        int zupd = (gx.bp[0x40] >> 4) & 1;
        for (int y = sy; y < sy + h && y < EFB_H; y++)
            for (int x = sx; x < sx + w && x < EFB_W; x++) {
                uint32_t *p = &efb_color[y * EFB_W + x];
                *p = (*p & ~mask) | (clr & mask);
                if (zupd)
                    efb_depth[y * EFB_W + x] = z;
            }
    }
}
