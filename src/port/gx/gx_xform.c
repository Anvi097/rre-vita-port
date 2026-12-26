/*
 * XF (transform unit): position/normal matrices, projection, the two lighting
 * channels and texture coordinate generation, on the CPU.
 *
 * XF memory: 0x000-0x0FF position/texture matrices (4 floats per row, a matrix
 * index counts rows / 3... i.e. address = index * 4), 0x400-0x45F normal
 * matrices (3x3), 0x500-0x5FF post-transform texture matrices, 0x600-0x67F
 * lights (16 words each). Registers at 0x1000+.
 */
#include <math.h>
#include <stddef.h>
#include <string.h>

#include "gx.h"
#include "gx_vec.h"

#define XF(a) gx_xf_float(a)

/* n floats of XF memory from a; callers keep a + n <= 0x1058 */
static inline void xf_floats(uint32_t a, float *out, int n) { memcpy(out, &gx.xf[a], sizeof(float) * (size_t)n); }

/* base < 0x500 + 64 * 4: in range without a check */
static inline void mtx_row4(uint32_t base, const float v[4], float *out, int rows)
{
    float m[12];
    xf_floats(base, m, 4 * rows);
    for (int r = 0; r < rows; r++)
        out[r] = m[4 * r] * v[0] + m[4 * r + 1] * v[1] + m[4 * r + 2] * v[2] + m[4 * r + 3] * v[3];
}

/* XF register state decoded once per change (gx_xf_reg_gen), not per vertex */
typedef struct {
    int proj, form, type, src, from, post_norm;
    uint32_t post_base;
} TexGen;
static struct {
    uint32_t gen;
    int ortho, nchan, ngen, dual;
    float p[6];
    uint32_t cctrl[2], actrl[2];
    /* per channel, colour (0) and alpha (1): 0 material register, 1 vertex colour
     * (both unlit), 2 lit */
    int mode[2][2], lit_any;
    float mat[2][4];
    uint8_t matb[2][4]; /* mat as bytes (exact: whole numbers 0..255) */
    int color_gen;      /* a texgen among the first ngen reads the colour */
    TexGen tg[8];
} plan;

static void unpack_rgba(uint32_t c, float o[4]);

static void plan_update(void)
{
    plan.gen = gx_xf_reg_gen;
    xf_floats(0x1020, plan.p, 6);
    plan.ortho = gx.xf[0x1026] != 0;
    plan.nchan = (int)(gx.xf[0x1009] & 3);
    plan.lit_any = 0;
    for (int c = 0; c < 2; c++) {
        plan.cctrl[c] = gx.xf[0x100E + c], plan.actrl[c] = gx.xf[0x1010 + c];
        for (int a = 0; a < 2; a++) {
            uint32_t ctrl = a ? plan.actrl[c] : plan.cctrl[c];
            plan.mode[c][a] = (ctrl & 2) ? 2 : (ctrl & 1) ? 1 : 0;
            plan.lit_any |= c < plan.nchan && (ctrl & 2);
        }
        unpack_rgba(gx.xf[0x100C + c], plan.mat[c]);
        for (int i = 0; i < 4; i++)
            plan.matb[c][i] = (uint8_t)(gx.xf[0x100C + c] >> (24 - 8 * i));
    }
    plan.ngen = (int)(gx.xf[0x103F] & 15);
    plan.dual = gx.xf[0x1012] & 1;
    plan.color_gen = 0;
    for (int t = 0; t < 8; t++) {
        uint32_t info = gx.xf[0x1040 + t], post = gx.xf[0x1050 + t];
        TexGen *g = &plan.tg[t];
        g->proj = (info >> 1) & 1, g->form = (info >> 2) & 1, g->type = (info >> 4) & 7, g->src = (info >> 7) & 31;
        g->from = (info >> 12) & 7;
        g->post_norm = (post >> 8) & 1;
        g->post_base = 0x500 + (post & 63) * 4;
        plan.color_gen |= t < plan.ngen && g->type >= 2;
    }
}

/* The OpenGL renderer's float-to-byte conversion of a colour component */
static inline uint8_t to_byte(float x) { return x > 0 ? (x < 255 ? (uint8_t)x : 255) : 0; }

static float clampf(float v, float lo, float hi) { return v < lo ? lo : v > hi ? hi : v; }

static void unpack_rgba(uint32_t c, float o[4])
{
    o[0] = (float)((c >> 24) & 255);
    o[1] = (float)((c >> 16) & 255);
    o[2] = (float)((c >> 8) & 255);
    o[3] = (float)(c & 255);
}

/* One lighting channel component set (rgb when !alpha, else a), per XF channel control. */
static void light_channel(uint32_t ctrl, int chan, int alpha, const float vpos[3], const float n[3],
                          const uint8_t vcol[4], int has_vcol, float out[4])
{
    float mat[4], amb[4], vc[4];
    for (int i = 0; i < 4; i++)
        vc[i] = has_vcol ? (float)vcol[i] : 255.0f;
    /* XF 0x100A/B: ambient colors, 0x100C/D: material colors */
    if (ctrl & 1)
        memcpy(mat, vc, sizeof mat);
    else
        unpack_rgba(gx.xf[0x100C + chan], mat);
    if (!(ctrl & 2)) { /* lighting off: material color */
        if (alpha)
            out[3] = mat[3];
        else
            out[0] = mat[0], out[1] = mat[1], out[2] = mat[2];
        return;
    }
    if (ctrl & 64)
        memcpy(amb, vc, sizeof amb);
    else
        unpack_rgba(gx.xf[0x100A + chan], amb);

    float acc[4] = {amb[0], amb[1], amb[2], amb[3]};
    uint32_t mask = ((ctrl >> 2) & 15) | (((ctrl >> 11) & 15) << 4);
    int dif_fn = (ctrl >> 7) & 3, attn_on = (ctrl >> 10) & 1, spot = (ctrl >> 9) & 1;
    for (int l = 0; l < 8; l++) {
        if (!(mask & (1u << l)))
            continue;
        uint32_t b = 0x600 + 16u * (uint32_t)l;
        float lcol[4], lpos[3] = {XF(b + 10), XF(b + 11), XF(b + 12)}, ldir_[3] = {XF(b + 13), XF(b + 14), XF(b + 15)};
        unpack_rgba(gx.xf[b + 3], lcol);
        float L[3] = {lpos[0] - vpos[0], lpos[1] - vpos[1], lpos[2] - vpos[2]};
        float d2 = L[0] * L[0] + L[1] * L[1] + L[2] * L[2], d = sqrtf(d2);
        float attn = 1.0f;
        if (attn_on && spot) {
            if (d > 0)
                L[0] /= d, L[1] /= d, L[2] /= d;
            float cosv = fmaxf(0.0f, L[0] * ldir_[0] + L[1] * ldir_[1] + L[2] * ldir_[2]);
            float num = fmaxf(0.0f, XF(b + 4) + XF(b + 5) * cosv + XF(b + 6) * cosv * cosv);
            float den = XF(b + 7) + XF(b + 8) * d + XF(b + 9) * d2;
            attn = den != 0 ? num / den : 0;
        } else if (attn_on) { /* specular: dir holds the half-angle vector */
            float len = sqrtf(lpos[0] * lpos[0] + lpos[1] * lpos[1] + lpos[2] * lpos[2]);
            for (int i = 0; i < 3; i++)
                L[i] = len > 0 ? lpos[i] / len : 0;
            float nl = n[0] * L[0] + n[1] * L[1] + n[2] * L[2];
            float nh = fmaxf(0.0f, n[0] * ldir_[0] + n[1] * ldir_[1] + n[2] * ldir_[2]);
            attn = nl >= 0 ? nh : 0;
            float num = fmaxf(0.0f, XF(b + 4) + XF(b + 5) * attn + XF(b + 6) * attn * attn);
            float den = XF(b + 7) + XF(b + 8) * attn + XF(b + 9) * attn * attn;
            attn = den != 0 ? num / den : 0;
        } else if (d > 0) {
            L[0] /= d, L[1] /= d, L[2] /= d;
        }
        float dif = 1.0f;
        float nl = n[0] * L[0] + n[1] * L[1] + n[2] * L[2];
        if (dif_fn == 1)
            dif = nl;
        else if (dif_fn == 2)
            dif = fmaxf(0.0f, nl);
        for (int i = 0; i < 4; i++)
            acc[i] += attn * dif * lcol[i];
    }
    for (int i = 0; i < 4; i++)
        acc[i] = clampf(acc[i], 0, 255) * mat[i] / 255.0f;
    if (alpha)
        out[3] = acc[3];
    else
        out[0] = acc[0], out[1] = acc[1], out[2] = acc[2];
}

void gx_transform_ref(const GxRawVert *in, GxVert *out)
{
    if (plan.gen != gx_xf_reg_gen)
        plan_update();
    uint32_t pm = (uint32_t)in->pnmtx * 4;
    float p[4] = {in->pos[0], in->pos[1], in->pos[2], 1.0f}, v[3];
    mtx_row4(pm, p, v, 3);

    /* projection */
    const float *pp = plan.p;
    if (!plan.ortho) {
        out->pos[0] = pp[0] * v[0] + pp[1] * v[2];
        out->pos[1] = pp[2] * v[1] + pp[3] * v[2];
        out->pos[2] = pp[4] * v[2] + pp[5];
        out->pos[3] = -v[2];
    } else {
        out->pos[0] = pp[0] * v[0] + pp[1];
        out->pos[1] = pp[2] * v[1] + pp[3];
        out->pos[2] = pp[4] * v[2] + pp[5];
        out->pos[3] = 1.0f;
    }

    /* normals (view space) */
    float n[3][3] = {{0, 0, 1}, {0, 1, 0}, {1, 0, 0}};
    if (in->has_nrm && plan.lit_any) { /* only lighting uses them (texgens take the raw ones) */
        float m[9];
        xf_floats(0x400 + ((uint32_t)in->pnmtx & 31) * 3, m, 9);
        for (int k = 0; k < 3; k++)
            for (int r = 0; r < 3; r++)
                n[k][r] = m[3 * r] * in->nrm[k][0] + m[3 * r + 1] * in->nrm[k][1] + m[3 * r + 2] * in->nrm[k][2];
        float len = sqrtf(n[0][0] * n[0][0] + n[0][1] * n[0][1] + n[0][2] * n[0][2]);
        if (len > 0)
            n[0][0] /= len, n[0][1] /= len, n[0][2] /= len;
    }

    /* colors */
    for (int c = 0; c < 2; c++) {
        if (c < plan.nchan) {
            for (int a = 0; a < 2; a++) {
                int m = plan.mode[c][a], lo = a ? 3 : 0, hi = a ? 4 : 3;
                if (m == 2)
                    light_channel(a ? plan.actrl[c] : plan.cctrl[c], c, a, v, n[0], in->color[c], in->has_color[c],
                                  out->color[c]);
                else if (m == 1)
                    for (int i = lo; i < hi; i++)
                        out->color[c][i] = in->has_color[c] ? (float)in->color[c][i] : 255.0f;
                else
                    for (int i = lo; i < hi; i++)
                        out->color[c][i] = plan.mat[c][i];
            }
        } else {
            for (int i = 0; i < 4; i++)
                out->color[c][i] = in->has_color[c] ? in->color[c][i] : 255.0f;
        }
    }

    /* texture coordinates (the renderer reads only the stages it uses, but the
     * unused ones are kept defined) */
    for (int t = 0; t < 8; t++) {
        if (t >= plan.ngen) {
            out->tex[t][0] = out->tex[t][1] = 0;
            out->tex[t][2] = 1;
            continue;
        }
        const TexGen *g = &plan.tg[t];
        int src = g->src;
        float s[4] = {0, 0, 1, 1};
        if (src == 0) {
            s[0] = in->pos[0], s[1] = in->pos[1], s[2] = in->pos[2];
        } else if (src == 1) {
            memcpy(s, in->nrm[0], sizeof(float) * 3);
        } else if (src == 3 || src == 4) {
            memcpy(s, in->nrm[src - 2], sizeof(float) * 3);
        } else if (src >= 5 && src <= 12) {
            s[0] = in->tex[src - 5][0], s[1] = in->tex[src - 5][1], s[2] = 1;
        }
        if (!g->form)
            s[2] = 1;
        float r[3] = {0, 0, 1};
        if (g->type == 0) {
            mtx_row4((uint32_t)in->texmtx[t] * 4, s, r, g->proj ? 3 : 2);
            if (!g->proj)
                r[2] = 1;
        } else if (g->type == 1) { /* emboss: reuse the source texgen (shift ignored) */
            memcpy(r, out->tex[g->from], sizeof r);
        } else { /* color texgen */
            r[0] = out->color[0][0] / 255.0f;
            r[1] = out->color[0][1] / 255.0f;
        }
        if (plan.dual) {
            if (g->post_norm) {
                float len = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
                if (len > 0)
                    r[0] /= len, r[1] /= len, r[2] /= len;
            }
            float q[4] = {r[0], r[1], r[2], 1}, o[3];
            mtx_row4(g->post_base, q, o, 3);
            memcpy(r, o, sizeof r);
        }
        memcpy(out->tex[t], r, sizeof r);
    }
}

/*
 * Lighting for a whole draw: what doesn't depend on the vertex, worked out once and
 * kept until an XF register or light memory changes (gx_xf_reg_gen, gx_xf_light_gen).
 * Covers channels whose lights are all "specular" (attenuation on, not spot), the only
 * kind seen in races; others go through light_channel.
 */
typedef GxLight Light;
typedef GxLitChan LitChan;
static struct {
    uint32_t reg_gen, light_gen;
    int valid;
    LitChan c[2]; /* each channel's colour (lit alpha, not seen in races, goes through light_channel) */
} lit;

/* fmaxf(0, x), a NaN giving 0 too; fmaxf itself is a library call on the Vita */
static inline float max3(const float *c) { float m = c[0] > c[1] ? c[0] : c[1]; return m > c[2] ? m : c[2]; }
static inline float max0(float x) { return x > 0 ? x : 0.0f; }

static void lit_update(void)
{
    lit.reg_gen = gx_xf_reg_gen, lit.light_gen = gx_xf_light_gen, lit.valid = 1;
    for (int c = 0; c < 2; c++) {
        LitChan *q = &lit.c[c];
        uint32_t ctrl = plan.cctrl[c];
        q->n = 0;
        q->fast = ((ctrl >> 10) & 1) && !((ctrl >> 9) & 1);
        if (!(ctrl & 2) || !q->fast)
            continue;
        q->dif_fn = (ctrl >> 7) & 3, q->amb_vtx = (ctrl >> 6) & 1, q->mat_vtx = ctrl & 1;
        unpack_rgba(gx.xf[0x100A + c], q->amb);
        unpack_rgba(gx.xf[0x100C + c], q->mat);
        q->amb_max = q->amb_vtx ? 255.0f : max3(q->amb);
        uint32_t mask = ((ctrl >> 2) & 15) | (((ctrl >> 11) & 15) << 4);
        for (int i = 0; i < 8; i++) {
            if (!(mask & (1u << i)))
                continue;
            uint32_t b = 0x600 + 16u * (uint32_t)i;
            Light *l = &q->l[q->n++];
            float pos[3];
            xf_floats(b + 4, l->a, 3);
            xf_floats(b + 7, l->k, 3);
            xf_floats(b + 10, pos, 3);
            xf_floats(b + 13, l->H, 3);
            unpack_rgba(gx.xf[b + 3], l->col);
            l->col_max = max3(l->col);
            float len = sqrtf(pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2]);
            for (int j = 0; j < 3; j++)
                l->L[j] = len > 0 ? pos[j] / len : 0;
        }
    }
}

/* light_channel's red, green and blue for a LitChan with fast set, as the bytes
 * to_byte gives. Same operations in the same order, but the clamps (two float compares
 * a component, ~15 cycles each on the Cortex-A9) are skipped when they can't act: no
 * light subtracts, and the largest component of everything, added up the same way
 * (rounding keeps order), stays within 255. Out of line, so the unlit path stays small. */
static __attribute__((noinline)) void lit_rgb(const LitChan *q, const float n[3], const uint8_t vc[4], int has,
                                              uint8_t out[4])
{
    float m0 = q->mat[0], m1 = q->mat[1], m2 = q->mat[2], a0 = q->amb[0], a1 = q->amb[1], a2 = q->amb[2];
    float top = q->amb_max;
    if (q->mat_vtx | q->amb_vtx) {
        float c0 = 255, c1 = 255, c2 = 255;
        if (has)
            c0 = (float)vc[0], c1 = (float)vc[1], c2 = (float)vc[2];
        if (q->mat_vtx)
            m0 = c0, m1 = c1, m2 = c2;
        if (q->amb_vtx)
            a0 = c0, a1 = c1, a2 = c2;
    }
    const float n0 = n[0], n1 = n[1], n2 = n[2];
    int plain = 1;
    for (const Light *l = q->l, *end = l + q->n; l < end; l++) {
        float nl = n0 * l->L[0] + n1 * l->L[1] + n2 * l->L[2];
        float nh = n0 * l->H[0] + n1 * l->H[1] + n2 * l->H[2];
        float at = nl >= 0 ? max0(nh) : 0;
        float num = max0(l->a[0] + l->a[1] * at + l->a[2] * at * at);
        float den = l->k[0] + l->k[1] * at + l->k[2] * at * at;
        at = den != 0 ? num / den : 0;
        float f = at * (q->dif_fn == 1 ? nl : q->dif_fn == 2 ? max0(nl) : 1.0f);
        a0 += f * l->col[0], a1 += f * l->col[1], a2 += f * l->col[2];
        top += f * l->col_max;
        plain &= f >= 0;
    }
    if (!(plain && top <= 255)) {
        a0 = clampf(a0, 0, 255), a1 = clampf(a1, 0, 255), a2 = clampf(a2, 0, 255);
        out[0] = to_byte(a0 * m0 / 255.0f);
        out[1] = to_byte(a1 * m1 / 255.0f);
        out[2] = to_byte(a2 * m2 / 255.0f);
        return;
    }
    out[0] = (uint8_t)(a0 * m0 / 255.0f); /* 0..255 already */
    out[1] = (uint8_t)(a1 * m1 / 255.0f);
    out[2] = (uint8_t)(a2 * m2 / 255.0f);
}

/*
 * The same transform for a whole draw, doing only what the renderer reads. On the
 * Vita this is the largest part of the GPU thread in races (~28,000 vertices a frame,
 * ~5 a draw). Costs measured there (log run44), in cycles a vertex: position and
 * colour 155, the first texture coordinate 183 more, its second matrix 42, one light
 * 665. The last two big ones were not arithmetic:
 * - the texture matrix went through a memcpy call per vertex, and vectors through
 *   small arrays written as floats and read back as integers, which makes the
 *   Cortex-A9 wait for the stores. Matrices are now read where they are (nothing can
 *   change XF memory inside a draw) and vectors stay in float registers;
 * - a light's constants (a square root, three divides, colour unpacking) were worked
 *   out again for every vertex, with fmaxf as a library call: see lit_update.
 * Also:
 * - the plan's values are read into locals: with -fno-strict-aliasing every store to
 *   the output made the compiler load them again;
 * - the position matrix is fetched again only when a vertex's index changes;
 * - colours are produced as the bytes the OpenGL renderer sends; unlit ones never go
 *   through float, and are copied whole;
 * - texture coordinates are filled for the stages the renderer reads (ntex).
 * Every value is computed with the same operations as gx_transform_ref, so the
 * results are the same bit for bit: RRE_XF_CHECK=1 compares them (gx_fifo.c).
 */
void gx_transform_draw(const GxRawVert *in, GxVert *out, int n, int ntex, int float_color)
{
    if (plan.gen != gx_xf_reg_gen)
        plan_update();
    const int want_nrm = plan.lit_any;
    if (want_nrm && (!lit.valid || lit.reg_gen != gx_xf_reg_gen || lit.light_gen != gx_xf_light_gen))
        lit_update();
    const int fcol = float_color || plan.color_gen;
    const int ngen = plan.ngen > 8 ? 8 : plan.ngen, ortho = plan.ortho, dual = plan.dual;
    const int nfill = ntex > 8 ? 8 : ntex;
    const float p0 = plan.p[0], p1 = plan.p[1], p2 = plan.p[2], p3 = plan.p[3], p4 = plan.p[4], p5 = plan.p[5];
    const float *const xf = (const float *)gx.xf; /* built with -fno-strict-aliasing */
    int mode[2][2], whole[2]; /* whole: 1 vertex colour, 0 material, for all four; -1 neither */
    for (int c = 0; c < 2; c++) {
        for (int a = 0; a < 2; a++)
            mode[c][a] = c < plan.nchan ? plan.mode[c][a] : 1;
        whole[c] = !fcol && mode[c][0] == mode[c][1] && mode[c][0] != 2 ? mode[c][0] : -1;
    }
    const float *pm = xf, *nm = xf; /* set before first use (cur_pm starts at -1) */
    int cur_pm = -1;
    /* positions on the GPU (gx_xf_gpu_pos): the view-space position is still
     * needed by the general lighting path, so it is worked out only for lit draws */
    const int gpu = gx_xf_gpu_pos, need_v = !gpu || want_nrm;
    for (int k = 0; k < n; k++, in++, out++) {
        if (in->pnmtx != cur_pm) {
            cur_pm = in->pnmtx;
            pm = xf + (uint32_t)cur_pm * 4;
            nm = xf + 0x400 + ((uint32_t)cur_pm & 31) * 3;
        }
        const float x = in->pos[0], y = in->pos[1], z = in->pos[2];
        out->opos[0] = x, out->opos[1] = y, out->opos[2] = z;
        out->pnmtx = cur_pm;
        float v0 = 0, v1 = 0, v2 = 0;
        if (need_v) {
            v0 = pm[0] * x + pm[1] * y + pm[2] * z + pm[3];
            v1 = pm[4] * x + pm[5] * y + pm[6] * z + pm[7];
            v2 = pm[8] * x + pm[9] * y + pm[10] * z + pm[11];
        }
        if (gpu) {
        } else if (!ortho) {
            out->pos[0] = p0 * v0 + p1 * v2;
            out->pos[1] = p2 * v1 + p3 * v2;
            out->pos[2] = p4 * v2 + p5;
            out->pos[3] = -v2;
        } else {
            out->pos[0] = p0 * v0 + p1;
            out->pos[1] = p2 * v1 + p3;
            out->pos[2] = p4 * v2 + p5;
            out->pos[3] = 1.0f;
        }

        float nv[3] = {0, 0, 1};
        if (want_nrm && in->has_nrm) {
            const float a = in->nrm[0][0], b = in->nrm[0][1], c = in->nrm[0][2];
            float n0 = nm[0] * a + nm[1] * b + nm[2] * c;
            float n1 = nm[3] * a + nm[4] * b + nm[5] * c;
            float n2 = nm[6] * a + nm[7] * b + nm[8] * c;
            float len = sqrtf(n0 * n0 + n1 * n1 + n2 * n2);
            if (len > 0)
                n0 /= len, n1 /= len, n2 /= len;
            nv[0] = n0, nv[1] = n1, nv[2] = n2;
        }

        for (int c = 0; c < 2; c++) {
            const uint8_t *vc = in->color[c];
            const int has = in->has_color[c];
            if (whole[c] >= 0) {
                if (!whole[c])
                    memcpy(out->cb[c], plan.matb[c], 4);
                else if (has)
                    memcpy(out->cb[c], vc, 4);
                else
                    memset(out->cb[c], 255, 4);
                continue;
            }
            for (int a = 0; a < 2; a++) {
                int lo = a ? 3 : 0, hi = a ? 4 : 3;
                int m = mode[c][a];
                if (m == 2 && !a && !fcol && lit.c[c].fast) {
                    lit_rgb(&lit.c[c], nv, vc, has, out->cb[c]);
                } else if (m == 2) {
                    const float v[3] = {v0, v1, v2};
                    float l[4];
                    light_channel(a ? plan.actrl[c] : plan.cctrl[c], c, a, v, nv, vc, has, l);
                    for (int i = lo; i < hi; i++) {
                        out->cb[c][i] = to_byte(l[i]);
                        if (fcol)
                            out->color[c][i] = l[i];
                    }
                } else {
                    for (int i = lo; i < hi; i++) {
                        uint8_t b = m == 0 ? plan.matb[c][i] : has ? vc[i] : 255;
                        out->cb[c][i] = b;
                        if (fcol)
                            out->color[c][i] = (float)b;
                    }
                }
            }
        }

        for (int t = 0; t < ngen; t++) {
            const TexGen *g = &plan.tg[t];
            float r0, r1, r2;
            if (g->type == 0) {
                const float *m = xf + (uint32_t)in->texmtx[t] * 4;
                const int src = g->src;
                float s0 = 0, s1 = 0, s2 = 1;
                if (src >= 5 && src <= 12) {
                    s0 = in->tex[src - 5][0], s1 = in->tex[src - 5][1];
                } else if (src == 0) {
                    s0 = x, s1 = y, s2 = z;
                } else if (src == 1 || src == 3 || src == 4) {
                    const float *q = in->nrm[src == 1 ? 0 : src - 2];
                    s0 = q[0], s1 = q[1], s2 = q[2];
                }
                if (!g->form)
                    s2 = 1;
                r0 = m[0] * s0 + m[1] * s1 + m[2] * s2 + m[3];
                r1 = m[4] * s0 + m[5] * s1 + m[6] * s2 + m[7];
                r2 = g->proj ? m[8] * s0 + m[9] * s1 + m[10] * s2 + m[11] : 1.0f;
            } else if (g->type == 1) { /* emboss: the source texgen (shift ignored) */
                r0 = out->tex[g->from][0], r1 = out->tex[g->from][1], r2 = out->tex[g->from][2];
            } else { /* colour texgen */
                r0 = out->color[0][0] / 255.0f, r1 = out->color[0][1] / 255.0f, r2 = 1;
            }
            if (dual) {
                if (g->post_norm) {
                    float len = sqrtf(r0 * r0 + r1 * r1 + r2 * r2);
                    if (len > 0)
                        r0 /= len, r1 /= len, r2 /= len;
                }
                const float *m = xf + g->post_base;
                const float q0 = r0, q1 = r1, q2 = r2;
                r0 = m[0] * q0 + m[1] * q1 + m[2] * q2 + m[3];
                r1 = m[4] * q0 + m[5] * q1 + m[6] * q2 + m[7];
                r2 = m[8] * q0 + m[9] * q1 + m[10] * q2 + m[11];
            }
            out->tex[t][0] = r0, out->tex[t][1] = r1, out->tex[t][2] = r2;
        }
        for (int t = ngen; t < nfill; t++)
            out->tex[t][0] = out->tex[t][1] = 0, out->tex[t][2] = 1;
    }
}

/*
 * Four vertices at a time, from the game's arrays to the batch. Most of the vertices
 * that can't be kept from picture to picture (gx_fifo.c) are the cars': one light, a
 * picture and a reflection, in strips that make runs of 200 or so. One by one, through
 * two intermediate copies, each cost the Vita some 600 cycles.
 *
 * The same formulas as gx_transform_draw, with these differences: divides and square
 * roots are NEON's refined estimates, and the two matrices of a plain texture coordinate
 * are multiplied together first. Texture coordinates come out within a few units in the
 * last place, and a lit colour at most one step away (COL_EPS keeps whole results whole,
 * as when 255 * 255 / 255 would come out a hair under 255).
 */
#define COL_EPS 0.002f

int gx_vec_setup(const GxVecIn *in, GxVecState *st)
{
    if (plan.gen != gx_xf_reg_gen)
        plan_update();
    if (plan.color_gen || plan.ngen < in->ntex)
        return 0;
    st->need_nrm = 0;
    st->in = *in;
    st->nchan = plan.nchan;
    memcpy(st->nm, (const float *)gx.xf + 0x400 + ((uint32_t)in->mtx[0] & 31) * 3, sizeof st->nm);
    for (int c = 0; c < 2; c++) {
        st->mode[c][0] = plan.mode[c][0], st->mode[c][1] = plan.mode[c][1];
        st->lit[c] = c < plan.nchan && plan.mode[c][0] == 2;
        if (c < plan.nchan && plan.mode[c][1] == 2)
            return 0;
        memcpy(&st->matw[c], plan.matb[c], 4);
    }
    if (st->lit[0] | st->lit[1]) {
        if (!in->a[1].base)
            return 0;
        if (!lit.valid || lit.reg_gen != gx_xf_reg_gen || lit.light_gen != gx_xf_light_gen)
            lit_update();
        for (int c = 0; c < 2; c++)
            if (st->lit[c]) {
                const LitChan *q = &lit.c[c];
                if (!q->fast)
                    return 0;
                memcpy(&st->lc[c], q, offsetof(LitChan, l) + (size_t)q->n * sizeof q->l[0]);
            }
        st->need_nrm = 1;
    }
    const float *const xf = (const float *)gx.xf;
    for (int t = 0; t < in->ntex; t++) {
        const TexGen *g = &plan.tg[t];
        const int tex = g->src >= 5 && g->src <= 12;
        if (g->type != 0 || !(tex || (g->src == 1 && in->a[1].base)))
            return 0;
        const float *m = xf + (uint32_t)in->mtx[1 + t] * 4, *p = xf + g->post_base;
        st->tg[t].normal = !tex;
        st->need_nrm |= !tex;
        st->tg[t].attr = tex && in->a[4 + g->src - 5].base ? 4 + g->src - 5 : -1;
        st->tg[t].one = tex || !g->form;
        st->tg[t].norm = plan.dual && g->post_norm;
        st->tg[t].three = g->proj;
        if (!plan.dual || st->tg[t].norm) {
            memcpy(st->tg[t].m, m, sizeof st->tg[t].m);
            if (st->tg[t].norm)
                memcpy(st->tg[t].post, p, sizeof st->tg[t].post);
            continue;
        }
        /* post * m, m's third row being 0 0 0 1 if it isn't used */
        static const float last[4] = {0, 0, 0, 1};
        const float *m2 = g->proj ? m + 8 : last;
        for (int r = 0; r < 3; r++, p += 4)
            for (int k = 0; k < 4; k++)
                st->tg[t].m[4 * r + k] = p[0] * m[k] + p[1] * m[4 + k] + p[2] * m2[k] + (k == 3 ? p[3] : 0);
        st->tg[t].three = 1;
    }
    return 1;
}

static inline v4 vec_row(const float *m, v4 x, v4 y, v4 z, int one)
{
    v4 r = v4_maddn(v4_muln(x, m[0]), y, m[1]);
    if (one)
        return v4_add(r, v4_set(m[2] + m[3]));
    return v4_add(v4_maddn(r, z, m[2]), v4_set(m[3]));
}

/* lit_rgb for four */
static inline v4u vec_light(const LitChan *q, const v4 n[3], v4u vc)
{
    v4 a[3], top = v4_set(255.0f);
    for (int i = 0; i < 3; i++)
        a[i] = q->amb_vtx ? v4_byte(vc, i) : v4_set(q->amb[i]);
    for (const Light *l = q->l, *end = l + q->n; l < end; l++) {
        v4 nl = v4_maddn(v4_maddn(v4_muln(n[0], l->L[0]), n[1], l->L[1]), n[2], l->L[2]);
        v4 nh = v4_maddn(v4_maddn(v4_muln(n[0], l->H[0]), n[1], l->H[1]), n[2], l->H[2]);
        v4 at = v4_if_ge0(nl, v4_max0(nh)), at2 = v4_mul(at, at);
        v4 num = v4_max0(v4_maddn(v4_maddn(v4_set(l->a[0]), at, l->a[1]), at2, l->a[2]));
        v4 f;
        if (l->k[1] == 0 && l->k[2] == 0) {
            f = v4_muln(num, l->k[0] != 0 ? 1.0f / l->k[0] : 0.0f);
        } else {
            v4 den = v4_maddn(v4_maddn(v4_set(l->k[0]), at, l->k[1]), at2, l->k[2]);
            f = v4_if_not0(den, v4_mul(num, v4_recip(den)));
        }
        if (q->dif_fn == 1)
            f = v4_mul(f, nl);
        else if (q->dif_fn == 2)
            f = v4_mul(f, v4_max0(nl));
        for (int i = 0; i < 3; i++)
            a[i] = v4_maddn(a[i], f, l->col[i]);
    }
    v4u o[3];
    for (int i = 0; i < 3; i++) {
        v4 x = v4_min(v4_max0(a[i]), top);
        x = q->mat_vtx ? v4_muln(v4_mul(x, v4_byte(vc, i)), 1.0f / 255.0f) : v4_muln(x, q->mat[i] * (1.0f / 255.0f));
        o[i] = v4_trunc(v4_add(x, v4_set(COL_EPS)));
    }
    return v4u_rgb(o[0], o[1], o[2]);
}

static inline const uint8_t *vec_ptr(const GxVecArray *a, const uint8_t *v)
{
    v += a->off;
    return a->base + (a->wide ? (uint32_t)(v[0] << 8 | v[1]) : v[0]) * a->stride;
}

/*
 * Kept vertices (gx_fifo.c): what the kernel reads of them, in fours: positions as they
 * are sent (64 bytes), then for each attribute there is the normal as three vectors (48),
 * the colours (16 each), the texture coordinates as two vectors (32 each). The cars'
 * arrays never change, only the matrices and the light: reading them through the
 * vertices' indices, scattered in memory and in the wrong byte order, was most of it.
 */
size_t gx_vec_keep_size(const GxVecIn *in, int n)
{
    size_t s = 64 + (in->a[1].base ? 48 : 0);
    for (int i = 2; i < 12; i++)
        if (in->a[i].base)
            s += i < 4 ? 16 : 32;
    return s * (size_t)((n + 3) / 4);
}

void gx_vec_keep(const GxVecIn *in, const uint8_t *const *vp, int n, uint8_t *o)
{
    for (int i = 0; i < n; i += 4) {
        const uint8_t *v[4], *p[4];
        for (int k = 0; k < 4; k++)
            v[k] = vp[i + k < n ? i + k : n - 1];
        for (int k = 0; k < 4; k++, o += 16)
            v4_pos(o, vec_ptr(&in->a[0], v[k]));
        for (int a = 1; a < 12; a++) {
            if (!in->a[a].base)
                continue;
            for (int k = 0; k < 4; k++)
                p[k] = vec_ptr(&in->a[a], v[k]);
            if (a == 2 || a == 3) {
                for (int k = 0; k < 4; k++, o += 4)
                    memcpy(o, p[k], 4);
                continue;
            }
            v4 x[3];
            const int m = a == 1 ? 3 : 2;
            if (m == 3)
                v4_load3(p, x);
            else
                v4_load2(p, x);
            for (int j = 0; j < m; j++, o += 16)
                v4_put(o, x[j]);
        }
    }
}

/* The kernel, from the game's arrays (vp) or from a kept copy (kept) */
static inline __attribute__((always_inline)) void vec_run(const GxVecState *vs, const uint8_t *const *vp,
                                                          const uint8_t *kept, int n, uint8_t *d, uint32_t entry)
{
    const GxVecIn *const in = &vs->in;
    const int ntex = in->ntex, st = 28 + 12 * ntex;
    const float *const nm = vs->nm;
    const v4u entries = v4u_set(entry);
    uint8_t four[4 * (28 + 12 * 8)] __attribute__((aligned(16))); /* d may be in memory that isn't cached */
    const GxVecArray *used[12];
    int nused = 0;
    int at[12], step = 64; /* where each attribute is in a kept four, and its size */
    for (int i = 0; i < 12; i++) {
        at[i] = i ? step : 0;
        if (in->a[i].base) {
            used[nused++] = &in->a[i];
            step += !i ? 0 : i == 1 ? 48 : i < 4 ? 16 : 32;
        }
    }
    for (int i = 0; i < n; i += 4, d += 4 * st, kept += kept ? step : 0) {
        const uint8_t *v[4], *p[4];
        uint8_t *o[4];
        for (int k = 0; k < 4; k++) {
            const int in_run = i + k < n;
            o[k] = four + k * st;
            if (kept)
                continue;
            v[k] = vp[in_run ? i + k : n - 1];
            if (i + k + 8 < n)
                for (int u = 0; u < nused; u++)
                    __builtin_prefetch(vec_ptr(used[u], vp[i + k + 8]));
        }
        if (kept) {
            for (int b = 0; b < step; b += 32) /* two fours ahead */
                __builtin_prefetch(kept + 2 * step + b);
            for (int k = 0; k < 4; k++)
                v4_put(o[k], v4_get(kept + 16 * k));
        } else {
            for (int k = 0; k < 4; k++)
                v4_pos(o[k], vec_ptr(&in->a[0], v[k]));
        }

        const v4 zero = v4_set(0);
        v4 raw[3] = {zero, zero, zero}, nv[3] = {zero, zero, zero};
        if (vs->need_nrm && kept) {
            for (int j = 0; j < 3; j++)
                raw[j] = v4_get(kept + at[1] + 16 * j);
        } else if (vs->need_nrm) {
            for (int k = 0; k < 4; k++)
                p[k] = vec_ptr(&in->a[1], v[k]);
            v4_load3(p, raw);
        }
        if (vs->lit[0] | vs->lit[1]) {
            for (int r = 0; r < 3; r++)
                nv[r] = v4_maddn(v4_maddn(v4_muln(raw[0], nm[3 * r]), raw[1], nm[3 * r + 1]), raw[2], nm[3 * r + 2]);
            v4 l2 = v4_madd(v4_madd(v4_mul(nv[0], nv[0]), nv[1], nv[1]), nv[2], nv[2]);
            v4 inv = v4_if_not0(l2, v4_rsqrt(l2));
            for (int r = 0; r < 3; r++)
                nv[r] = v4_mul(nv[r], inv);
        }
        for (int c = 0; c < 2; c++) {
            v4u vc = v4u_set(0xFFFFFFFFu);
            if (in->a[2 + c].base && kept) {
                vc = v4u_get(kept + at[2 + c]);
            } else if (in->a[2 + c].base) {
                uint32_t w[4];
                for (int k = 0; k < 4; k++)
                    memcpy(&w[k], vec_ptr(&in->a[2 + c], v[k]), 4);
                vc = v4u_load(w);
            }
            if (c < vs->nchan) {
                v4u rgb = vs->lit[c] ? vec_light(&vs->lc[c], nv, vc) : vs->mode[c][0] ? vc : v4u_set(vs->matw[c]);
                vc = v4u_mix(rgb, vs->mode[c][1] ? vc : v4u_set(vs->matw[c]));
            }
            uint8_t *q[4] = {o[0] + 16 + 4 * c, o[1] + 16 + 4 * c, o[2] + 16 + 4 * c, o[3] + 16 + 4 * c};
            v4u_lanes(vc, q);
        }
        uint8_t *q[4] = {o[0] + 24, o[1] + 24, o[2] + 24, o[3] + 24};
        v4u_lanes(entries, q);

        for (int t = 0; t < ntex; t++) {
            v4 s[3] = {v4_set(0), v4_set(0), v4_set(1)};
            if (vs->tg[t].normal) {
                s[0] = raw[0], s[1] = raw[1], s[2] = raw[2];
            } else if (vs->tg[t].attr >= 0 && kept) {
                s[0] = v4_get(kept + at[vs->tg[t].attr]), s[1] = v4_get(kept + at[vs->tg[t].attr] + 16);
            } else if (vs->tg[t].attr >= 0) {
                for (int k = 0; k < 4; k++)
                    p[k] = vec_ptr(&in->a[vs->tg[t].attr], v[k]);
                v4_load2(p, s);
            }
            const int one = vs->tg[t].one;
            const float *m = vs->tg[t].m;
            v4 r0 = vec_row(m, s[0], s[1], s[2], one), r1 = vec_row(m + 4, s[0], s[1], s[2], one);
            v4 r2 = vs->tg[t].three ? vec_row(m + 8, s[0], s[1], s[2], one) : v4_set(1);
            if (vs->tg[t].norm) {
                v4 l2 = v4_madd(v4_madd(v4_mul(r0, r0), r1, r1), r2, r2);
                v4 inv = v4_if_not0(l2, v4_rsqrt(l2));
                r0 = v4_mul(r0, inv), r1 = v4_mul(r1, inv), r2 = v4_mul(r2, inv);
                m = vs->tg[t].post;
                v4 q0 = vec_row(m, r0, r1, r2, 0), q1 = vec_row(m + 4, r0, r1, r2, 0);
                r2 = vec_row(m + 8, r0, r1, r2, 0);
                r0 = q0, r1 = q1;
            }
            v4_store3(o, 28 + 12 * t, r0, r1, r2);
        }
        memcpy(d, four, (size_t)(n - i < 4 ? n - i : 4) * (size_t)st);
    }
}

void gx_vec_run(const GxVecState *vs, const uint8_t *const *vp, int n, uint8_t *d, uint32_t entry)
{
    vec_run(vs, vp, NULL, n, d, entry);
}

__attribute__((nonnull(2))) void gx_vec_run_kept(const GxVecState *vs, const uint8_t *kept, int n, uint8_t *d, uint32_t entry)
{
    vec_run(vs, NULL, kept, n, d, entry);
}

int gx_xform_static_hash(uint64_t *ph, const int mtx[9], int ntex)
{
    if (plan.gen != gx_xf_reg_gen)
        plan_update();
    if (plan.lit_any)
        return 0;
    uint64_t h = gx_hash_word(*ph, (uint32_t)(ntex | plan.ngen << 4 | plan.nchan << 8 | plan.dual << 12));
    for (int c = 0; c < plan.nchan && c < 2; c++) {
        h = gx_hash_word(h, (uint32_t)(plan.mode[c][0] | plan.mode[c][1] << 2));
        if (!plan.mode[c][0] || !plan.mode[c][1])
            h = gx_hash_word(h, gx.xf[0x100C + c]);
    }
    for (int t = 0; t < ntex && t < plan.ngen && t < 8; t++) {
        const TexGen *g = &plan.tg[t];
        if (g->type != 0 || g->src < 5 || g->src > 12)
            return 0;
        h = gx_hash_word(h, (uint32_t)(g->src | g->form << 5 | g->proj << 6 | g->post_norm << 7));
        const uint32_t *m = &gx.xf[(uint32_t)mtx[1 + t] * 4];
        for (int i = 0; i < (g->proj ? 12 : 8); i++)
            h = gx_hash_word(h, m[i]);
        if (plan.dual)
            for (int i = 0; i < 12; i++)
                h = gx_hash_word(h, gx.xf[g->post_base + (uint32_t)i]);
    }
    *ph = h;
    return 1;
}

/*
 * For the OpenGL renderer's vertex shader: what gx_transform_draw and gx_gl.c's
 * clip mapping do to a position, as one matrix. View v = M (x, y, z, 1); the
 * projection gives GX clip X, Y, Z, W from v; the mapping gives GL clip
 * (ax W + bx X, ay W + by Y, az W + bz Z, W). Each is linear in (x, y, z, 1), so
 * each row is a combination of M's rows and (0, 0, 0, 1).
 */
void gx_xform_clip_matrix(int pnmtx, const float map[6], float out[16])
{
    if (plan.gen != gx_xf_reg_gen)
        plan_update();
    const float *m = (const float *)gx.xf + (uint32_t)pnmtx * 4;
    const float p0 = plan.p[0], p1 = plan.p[1], p2 = plan.p[2], p3 = plan.p[3], p4 = plan.p[4], p5 = plan.p[5];
    const float ax = map[0], bx = map[1], ay = map[2], by = map[3], az = map[4], bz = map[5];
    float X[4], Y[4], Z[4], W[4];
    for (int i = 0; i < 4; i++) {
        float e3 = i == 3 ? 1.0f : 0.0f;
        if (!plan.ortho) {
            X[i] = p0 * m[i] + p1 * m[8 + i];
            Y[i] = p2 * m[4 + i] + p3 * m[8 + i];
            W[i] = -m[8 + i];
        } else {
            X[i] = p0 * m[i] + p1 * e3;
            Y[i] = p2 * m[4 + i] + p3 * e3;
            W[i] = e3;
        }
        Z[i] = p4 * m[8 + i] + p5 * e3;
        out[i] = ax * W[i] + bx * X[i];
        out[4 + i] = ay * W[i] + by * Y[i];
        out[8 + i] = az * W[i] + bz * Z[i];
        out[12 + i] = W[i];
    }
}