/*
 * GX command processor: the bytes the game writes to the gather pipe are
 * buffered and decoded here. Register writes update CP/XF/BP state; draw
 * commands are run through the vertex loader (per the vertex descriptor in CP
 * 0x50/0x60 and the vertex attribute format tables in CP 0x70-0x9F) and handed
 * to the transform and rasterizer.
 */
#include <stdlib.h>
#include <string.h>

#include "../hle.h"
#include "gx.h"

GxState gx;
GxStats gx_stats;
uint32_t gx_cp_gen, gx_tex_gen, gx_xf_reg_gen = 1, gx_xf_light_gen;
int gx_xf_gpu_pos;
uint64_t gx_prof[GXP_N];
volatile int8_t gx_phase = -1;

static uint8_t *fifo;
static size_t   fifo_len, fifo_cap;
static uint32_t bp_mask = 0xFFFFFF;

static uint16_t be16(const uint8_t *p) { return (uint16_t)(p[0] << 8 | p[1]); }
static uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3]; }


int gx_renderer = GX_RENDERER_SW;

void gx_init(void)
{
    memset(&gx, 0, sizeof gx);
    gx_sw_init(); /* also sets up gx_display */
    if (gx_renderer == GX_RENDERER_GL && !gx_gl_init()) {
        rre_log("gx: OpenGL renderer unavailable, using the software renderer\n");
        gx_renderer = GX_RENDERER_SW;
    }
}

void gx_draw(int prim, GxVert *v, int n)
{
    if (gx_renderer == GX_RENDERER_GL)
        gx_gl_draw(prim, v, n);
    else
        gx_sw_draw(prim, v, n);
}

void gx_efb_copy(uint32_t cmd)
{
    if (gx_renderer == GX_RENDERER_GL)
        gx_gl_efb_copy(cmd);
    else
        gx_sw_efb_copy(cmd);
}

void gx_fifo_write(uint32_t v, int size)
{
    if (fifo_len + 8 > fifo_cap) {
        fifo_cap = fifo_cap ? fifo_cap * 2 : 1 << 20;
        fifo = realloc(fifo, fifo_cap);
    }
    for (int i = size - 1; i >= 0; i--)
        fifo[fifo_len++] = (uint8_t)(v >> (8 * i));
    if (fifo_len > (16u << 20)) /* don't let a game that never syncs grow this forever */
        gx_process();
}

/* Bytes as they come: words from memory in the game's byte order */
void gx_fifo_write_bytes(const uint8_t *p, size_t n)
{
    while (n) {
        size_t k = n < (1u << 20) ? n : 1u << 20;
        if (fifo_len + k + 8 > fifo_cap) {
            while (fifo_len + k + 8 > fifo_cap)
                fifo_cap = fifo_cap ? fifo_cap * 2 : 1 << 20;
            fifo = realloc(fifo, fifo_cap);
        }
        memcpy(fifo + fifo_len, p, k);
        fifo_len += k, p += k, n -= k;
        if (fifo_len > (16u << 20))
            gx_process();
    }
}

/* ------------------------------------------------------------ vertex loader */

typedef struct {
    int type;          /* 0 none, 1 direct, 2 index8, 3 index16 */
    int cnt, fmt, shift;
} Attr;

typedef struct {
    int  pnmtx, texmtx[8];
    Attr pos, nrm, col[2], tex[8];
    int  nrm_idx3;
    int  size;
    /* for load_vertex: inline matrix-index bytes, and per attribute its component
     * count, bytes a component and scale (1 / 2^shift) */
    int   nmtx;
    int   pos_n, pos_cb;
    float pos_scale;
    int   tex_n[8], tex_cb[8];
    float tex_scale[8];
    uint8_t tex_on;    /* texture coordinates present, a bit each */
    /* the indexed attributes: where in a vertex each index is, its array (the
     * attribute slot: 0 position, 1 normal, 2-3 colours, 4-11 texture coordinates)
     * and whether it is 16-bit */
    int     nidx;
    uint8_t idx_off[12], idx_arr[12], idx_wide[12];
    /* load_vertex_fast handles it: xyz float positions, float normals (one vector),
     * RGBA8 colours, float st texture coordinates; the only kinds races use */
    int   fast;
} VtxFmt;

static const int comp_bytes[8] = {1, 1, 2, 2, 4, 4, 4, 4};
static const int col_bytes[8] = {2, 3, 4, 2, 3, 4, 4, 4};

/* 1 / 2^shift, exact (a divide per component was a large part of vertex loading on
 * the Vita) */
static const float shift_scale[32] = {
    0x1p0f,   0x1p-1f,  0x1p-2f,  0x1p-3f,  0x1p-4f,  0x1p-5f,  0x1p-6f,  0x1p-7f,
    0x1p-8f,  0x1p-9f,  0x1p-10f, 0x1p-11f, 0x1p-12f, 0x1p-13f, 0x1p-14f, 0x1p-15f,
    0x1p-16f, 0x1p-17f, 0x1p-18f, 0x1p-19f, 0x1p-20f, 0x1p-21f, 0x1p-22f, 0x1p-23f,
    0x1p-24f, 0x1p-25f, 0x1p-26f, 0x1p-27f, 0x1p-28f, 0x1p-29f, 0x1p-30f, 0x1p-31f,
};

static void vtx_format(int vat, VtxFmt *f)
{
    uint32_t lo = gx.cp[0x50], hi = gx.cp[0x60];
    uint32_t a = gx.cp[0x70 + vat], b = gx.cp[0x80 + vat], c = gx.cp[0x90 + vat];
    memset(f, 0, sizeof *f);
    f->pnmtx = lo & 1;
    for (int i = 0; i < 8; i++)
        f->texmtx[i] = (lo >> (1 + i)) & 1;
    f->pos = (Attr){(lo >> 9) & 3, a & 1, (a >> 1) & 7, (a >> 4) & 31};
    f->nrm = (Attr){(lo >> 11) & 3, (a >> 9) & 1, (a >> 10) & 7, 0};
    f->col[0] = (Attr){(lo >> 13) & 3, (a >> 13) & 1, (a >> 14) & 7, 0};
    f->col[1] = (Attr){(lo >> 15) & 3, (a >> 17) & 1, (a >> 18) & 7, 0};
    f->nrm_idx3 = (a >> 31) & 1;
    int tc[8] = {(a >> 21) & 1, b & 1, (b >> 9) & 1, (b >> 18) & 1, (b >> 27) & 1, (c >> 5) & 1, (c >> 14) & 1, (c >> 23) & 1};
    int tf[8] = {(a >> 22) & 7, (b >> 1) & 7, (b >> 10) & 7, (b >> 19) & 7, (b >> 28) & 7, (c >> 6) & 7, (c >> 15) & 7, (c >> 24) & 7};
    int ts[8] = {(a >> 25) & 31, (b >> 4) & 31, (b >> 13) & 31, (b >> 22) & 31, c & 31, (c >> 9) & 31, (c >> 18) & 31, (c >> 27) & 31};
    for (int i = 0; i < 8; i++)
        f->tex[i] = (Attr){(hi >> (2 * i)) & 3, tc[i], tf[i], ts[i]};

    int s = f->pnmtx;
    for (int i = 0; i < 8; i++)
        s += f->texmtx[i];
    const Attr *list[12] = {&f->pos, &f->nrm, &f->col[0], &f->col[1]};
    for (int i = 0; i < 8; i++)
        list[4 + i] = &f->tex[i];
    f->nidx = 0;
    for (int i = 0; i < 12; i++) {
        const Attr *at = list[i];
        if (at->type >= 2) {
            f->idx_off[f->nidx] = (uint8_t)s;
            f->idx_arr[f->nidx] = (uint8_t)i;
            f->idx_wide[f->nidx++] = at->type == 3;
        }
        if (at->type == 2) {
            s += (i == 1 && f->nrm_idx3 && at->cnt) ? 3 : 1;
        } else if (at->type == 3) {
            s += (i == 1 && f->nrm_idx3 && at->cnt) ? 6 : 2;
        } else if (at->type == 1) {
            if (i == 0)
                s += (at->cnt ? 3 : 2) * comp_bytes[at->fmt];
            else if (i == 1)
                s += (at->cnt ? 9 : 3) * comp_bytes[at->fmt];
            else if (i < 4)
                s += col_bytes[at->fmt];
            else
                s += (at->cnt ? 2 : 1) * comp_bytes[at->fmt];
        }
    }
    f->size = s;

    f->nmtx = f->pnmtx;
    for (int i = 0; i < 8; i++)
        f->nmtx += f->texmtx[i];
    f->pos_n = f->pos.cnt ? 3 : 2, f->pos_cb = comp_bytes[f->pos.fmt];
    f->pos_scale = shift_scale[f->pos.shift & 31];
    f->tex_on = 0;
    for (int t = 0; t < 8; t++) {
        f->tex_n[t] = f->tex[t].cnt ? 2 : 1, f->tex_cb[t] = comp_bytes[f->tex[t].fmt];
        f->tex_scale[t] = shift_scale[f->tex[t].shift & 31];
        if (f->tex[t].type)
            f->tex_on |= (uint8_t)(1u << t);
    }

    f->fast = f->pos.type && f->pos.fmt == 4 && f->pos.cnt;
    f->fast &= !f->nrm.type || (f->nrm.fmt == 4 && !f->nrm.cnt);
    for (int c = 0; c < 2; c++)
        f->fast &= !f->col[c].type || f->col[c].fmt == 5;
    for (int t = 0; t < 8; t++)
        f->fast &= !f->tex[t].type || (f->tex[t].fmt == 4 && f->tex[t].cnt);
}

/* The decoded format of each of the 8 vertex attribute tables, while no CP register
 * changes (it was decoded twice per draw). */
static const VtxFmt *vtx_fmt(int vat)
{
    static VtxFmt fmts[8];
    static uint32_t gen[8];
    static uint8_t valid[8];
    if (!valid[vat] || gen[vat] != gx_cp_gen) {
        vtx_format(vat, &fmts[vat]);
        gen[vat] = gx_cp_gen;
        valid[vat] = 1;
    }
    return &fmts[vat];
}

static float read_comp(const uint8_t *p, int fmt, int shift)
{
    float scale = shift_scale[shift & 31];
    switch (fmt) {
    case 0: return (float)p[0] * scale;
    case 1: return (float)(int8_t)p[0] * scale;
    case 2: return (float)be16(p) * scale;
    case 3: return (float)(int16_t)be16(p) * scale;
    default: {
        uint32_t v = be32(p);
        float f;
        memcpy(&f, &v, 4);
        return f;
    }
    }
}

static void read_color(const uint8_t *p, int fmt, uint8_t o[4])
{
    switch (fmt) {
    case 0: { uint16_t v = be16(p);
        o[0] = (uint8_t)(((v >> 11) & 31) * 255 / 31); o[1] = (uint8_t)(((v >> 5) & 63) * 255 / 63);
        o[2] = (uint8_t)((v & 31) * 255 / 31); o[3] = 255; break; }
    case 1: case 2: o[0] = p[0]; o[1] = p[1]; o[2] = p[2]; o[3] = 255; break;
    case 3: { uint16_t v = be16(p);
        o[0] = (uint8_t)(((v >> 12) & 15) * 17); o[1] = (uint8_t)(((v >> 8) & 15) * 17);
        o[2] = (uint8_t)(((v >> 4) & 15) * 17); o[3] = (uint8_t)((v & 15) * 17); break; }
    case 4: { uint32_t v = (uint32_t)p[0] << 16 | p[1] << 8 | p[2];
        o[0] = (uint8_t)(((v >> 18) & 63) * 255 / 63); o[1] = (uint8_t)(((v >> 12) & 63) * 255 / 63);
        o[2] = (uint8_t)(((v >> 6) & 63) * 255 / 63); o[3] = (uint8_t)((v & 63) * 255 / 63); break; }
    default: o[0] = p[0]; o[1] = p[1]; o[2] = p[2]; o[3] = p[3]; break;
    }
}

/* Pointer to element `idx` of array `arr` (CP array base/stride). */
static const uint8_t *array_ptr(int arr, uint32_t idx)
{
    uint32_t base = gx.cp[0xA0 + arr] & 0x01FFFFFFu, stride = gx.cp[0xB0 + arr] & 0xFF;
    return PPC_PTR(0x80000000u | ((base + idx * stride) & 0x01FFFFFFu));
}

/* Where an attribute's data is: inline at *pp, or in its array via an index. */
static const uint8_t *attr_data(const Attr *at, int arr, const uint8_t **pp, int inline_size)
{
    const uint8_t *p = *pp;
    if (at->type == 1) {
        *pp += inline_size;
        return p;
    }
    uint32_t idx = at->type == 2 ? p[0] : be16(p);
    *pp += at->type == 2 ? 1 : 2;
    return array_ptr(arr, idx);
}

/* n components of format fmt (scale for the fixed-point ones), as read_comp */
static inline void read_comps(const uint8_t *d, int fmt, float scale, float *o, int n)
{
    switch (fmt) {
    case 0: for (int i = 0; i < n; i++) o[i] = (float)d[i] * scale; break;
    case 1: for (int i = 0; i < n; i++) o[i] = (float)(int8_t)d[i] * scale; break;
    case 2: for (int i = 0; i < n; i++) o[i] = (float)be16(d + 2 * i) * scale; break;
    case 3: for (int i = 0; i < n; i++) o[i] = (float)(int16_t)be16(d + 2 * i) * scale; break;
    default:
        for (int i = 0; i < n; i++) {
            uint32_t v = be32(d + 4 * i);
            memcpy(&o[i], &v, 4);
        }
    }
}

/*
 * One vertex into v: what the transform reads (pnmtx, texmtx, pos, has_nrm and
 * nrm, has_color and color, all eight tex), nothing else; mtx holds the matrix
 * indices from the XF registers (MatrixIndexA/B). Same values as load_vertex_ref,
 * which clears the whole vertex first and goes through every attribute slot
 * (RRE_XF_CHECK=1 compares the two).
 */
static inline void load_vertex(const VtxFmt *f, const uint8_t *p, GxRawVert *v, const int mtx[9])
{
    v->pnmtx = mtx[0];
    memcpy(v->texmtx, mtx + 1, sizeof v->texmtx);
    if (f->nmtx) {
        if (f->pnmtx)
            v->pnmtx = *p++ & 63;
        for (int i = 0; i < 8; i++)
            if (f->texmtx[i])
                v->texmtx[i] = *p++ & 63;
    }
    if (f->pos.type) {
        const uint8_t *d = attr_data(&f->pos, 0, &p, f->pos_n * f->pos_cb);
        read_comps(d, f->pos.fmt, f->pos_scale, v->pos, f->pos_n);
        if (f->pos_n == 2)
            v->pos[2] = 0;
    } else {
        v->pos[0] = v->pos[1] = v->pos[2] = 0;
    }
    v->has_nrm = 0;
    if (f->nrm.type) {
        int cb = comp_bytes[f->nrm.fmt], nv = f->nrm.cnt ? 3 : 1;
        float sc = shift_scale[cb == 1 ? 6 : 14];
        const uint8_t *first = NULL;
        for (int k = 0; k < nv; k++) {
            const uint8_t *d;
            if (f->nrm.type == 1) {
                d = p;
                p += 3 * cb;
            } else if (f->nrm_idx3 && nv == 3) {
                d = attr_data(&f->nrm, 1, &p, 0) + k * 3 * cb;
            } else {
                if (k == 0)
                    first = attr_data(&f->nrm, 1, &p, 0);
                d = first + k * 3 * cb;
            }
            read_comps(d, f->nrm.fmt, sc, v->nrm[k], 3);
        }
        v->has_nrm = 1;
    }
    for (int c = 0; c < 2; c++) {
        v->has_color[c] = 0;
        if (f->col[c].type) {
            const uint8_t *d = attr_data(&f->col[c], 2 + c, &p, col_bytes[f->col[c].fmt]);
            read_color(d, f->col[c].fmt, v->color[c]);
            v->has_color[c] = 1;
        }
    }
    for (int t = 0; t < 8; t++) {
        if (!(f->tex_on >> t & 1)) {
            v->tex[t][0] = v->tex[t][1] = 0;
            continue;
        }
        int n = f->tex_n[t];
        const uint8_t *d = attr_data(&f->tex[t], 4 + t, &p, n * f->tex_cb[t]);
        read_comps(d, f->tex[t].fmt, f->tex_scale[t], v->tex[t], n);
        if (n == 1)
            v->tex[t][1] = 0;
    }
}

/* The array bases and strides of a draw's indexed attributes, read once a draw */
typedef struct {
    uint32_t base[12], stride[12];
} DrawArrays;

static inline void draw_arrays(const VtxFmt *f, DrawArrays *a)
{
    for (int k = 0; k < f->nidx; k++) {
        int i = f->idx_arr[k];
        a->base[i] = gx.cp[0xA0 + i] & 0x01FFFFFFu, a->stride[i] = gx.cp[0xB0 + i] & 0xFF;
    }
}

/* array_ptr with the draw's bases */
static inline const uint8_t *draw_ptr(const DrawArrays *a, int arr, uint32_t idx)
{
    return PPC_PTR(0x80000000u | ((a->base[arr] + idx * a->stride[arr]) & 0x01FFFFFFu));
}

static inline uint32_t take_index(const uint8_t **pp, int type)
{
    const uint8_t *p = *pp;
    if (type == 2) {
        *pp = p + 1;
        return p[0];
    }
    *pp = p + 2;
    return (uint32_t)(p[0] << 8 | p[1]);
}

/* A big-endian float, as read_comps gives it (one unaligned load and a byte swap) */
static inline float be_float(const uint8_t *d)
{
    uint32_t v;
    memcpy(&v, d, 4);
    v = __builtin_bswap32(v);
    float x;
    memcpy(&x, &v, 4);
    return x;
}

/*
 * load_vertex for the formats with fast set: the same values, without going through
 * the general component decoding, and with the arrays' bases read once a draw. All
 * the vertices of races are of these formats (mostly 16-bit indices into float and
 * RGBA8 arrays).
 */
static inline void load_vertex_fast(const VtxFmt *f, const DrawArrays *a, const uint8_t *p, GxRawVert *v,
                                    const int mtx[9])
{
    v->pnmtx = mtx[0];
    memcpy(v->texmtx, mtx + 1, sizeof v->texmtx);
    if (f->nmtx) {
        if (f->pnmtx)
            v->pnmtx = *p++ & 63;
        for (int i = 0; i < 8; i++)
            if (f->texmtx[i])
                v->texmtx[i] = *p++ & 63;
    }
    const uint8_t *d;
    if (f->pos.type == 1)
        d = p, p += 12;
    else
        d = draw_ptr(a, 0, take_index(&p, f->pos.type));
    v->pos[0] = be_float(d), v->pos[1] = be_float(d + 4), v->pos[2] = be_float(d + 8);
    v->has_nrm = 0;
    if (f->nrm.type) {
        if (f->nrm.type == 1)
            d = p, p += 12;
        else
            d = draw_ptr(a, 1, take_index(&p, f->nrm.type));
        v->nrm[0][0] = be_float(d), v->nrm[0][1] = be_float(d + 4), v->nrm[0][2] = be_float(d + 8);
        v->has_nrm = 1;
    }
    for (int c = 0; c < 2; c++) {
        v->has_color[c] = 0;
        int type = f->col[c].type;
        if (type) {
            if (type == 1)
                d = p, p += 4;
            else
                d = draw_ptr(a, 2 + c, take_index(&p, type));
            memcpy(v->color[c], d, 4);
            v->has_color[c] = 1;
        }
    }
    for (int t = 0; t < 8; t++) {
        int type = f->tex[t].type;
        if (!type) {
            v->tex[t][0] = v->tex[t][1] = 0;
            continue;
        }
        if (type == 1)
            d = p, p += 8;
        else
            d = draw_ptr(a, 4 + t, take_index(&p, type));
        v->tex[t][0] = be_float(d), v->tex[t][1] = be_float(d + 4);
    }
}

static void load_vertex_ref(const VtxFmt *f, const uint8_t **pp, GxRawVert *v)
{
    const uint8_t *p = *pp;
    uint32_t mi_a = gx.xf[0x1018], mi_b = gx.xf[0x1019];
    v->pnmtx = (int)(mi_a & 63);
    for (int i = 0; i < 4; i++)
        v->texmtx[i] = (int)((mi_a >> (6 + 6 * i)) & 63);
    for (int i = 0; i < 4; i++)
        v->texmtx[4 + i] = (int)((mi_b >> (6 * i)) & 63);
    if (f->pnmtx)
        v->pnmtx = *p++ & 63;
    for (int i = 0; i < 8; i++)
        if (f->texmtx[i])
            v->texmtx[i] = *p++ & 63;

    if (f->pos.type) {
        int n = f->pos.cnt ? 3 : 2, cb = comp_bytes[f->pos.fmt];
        const uint8_t *d = attr_data(&f->pos, 0, &p, n * cb);
        for (int i = 0; i < n; i++)
            v->pos[i] = read_comp(d + i * cb, f->pos.fmt, f->pos.shift);
        if (n == 2)
            v->pos[2] = 0;
    }
    v->has_nrm = 0;
    if (f->nrm.type) {
        int cb = comp_bytes[f->nrm.fmt], nv = f->nrm.cnt ? 3 : 1;
        int frac = cb == 1 ? 6 : 14;
        const uint8_t *first = NULL;
        for (int k = 0; k < nv; k++) {
            const uint8_t *d;
            if (f->nrm.type == 1) {          /* inline */
                d = p;
                p += 3 * cb;
            } else if (f->nrm_idx3 && nv == 3) { /* one index per vector */
                d = attr_data(&f->nrm, 1, &p, 0) + k * 3 * cb;
            } else {                          /* one index, vectors back to back */
                if (k == 0)
                    first = attr_data(&f->nrm, 1, &p, 0);
                d = first + k * 3 * cb;
            }
            for (int i = 0; i < 3; i++)
                v->nrm[k][i] = read_comp(d + i * cb, f->nrm.fmt, f->nrm.fmt == 4 ? 0 : frac);
        }
        v->has_nrm = 1;
    }
    for (int c = 0; c < 2; c++) {
        v->has_color[c] = 0;
        if (f->col[c].type) {
            const uint8_t *d = attr_data(&f->col[c], 2 + c, &p, col_bytes[f->col[c].fmt]);
            read_color(d, f->col[c].fmt, v->color[c]);
            v->has_color[c] = 1;
        }
    }
    for (int t = 0; t < 8; t++) {
        if (!f->tex[t].type)
            continue;
        int n = f->tex[t].cnt ? 2 : 1, cb = comp_bytes[f->tex[t].fmt];
        const uint8_t *d = attr_data(&f->tex[t], 4 + t, &p, n * cb);
        v->tex[t][0] = read_comp(d, f->tex[t].fmt, f->tex[t].shift);
        v->tex[t][1] = n == 2 ? read_comp(d + cb, f->tex[t].fmt, f->tex[t].shift) : 0;
    }
    *pp = p;
}

static GxVert    *verts;
static int        verts_cap;
/* Loaded vertices go through raws in chunks of RAW_CHUNK, each transformed before
 * the next is loaded: a whole run's loaded vertices (up to 1024 of about 170
 * bytes) didn't fit the Vita's 32 KB data cache, so each was written out to memory
 * and read back by the transform. */
#define RAW_CHUNK 32
static GxRawVert raws[RAW_CHUNK];

/* Ask for a vertex's indexed data ahead of loading it: it is read from the game's
 * arrays, scattered in memory, and on the Vita most of the loading time was waiting
 * for those reads. Every indexed attribute (it used to be the position and colour 0
 * only, leaving the texture coordinates and normals of races to wait). No effect
 * on what is loaded. */
#define PREFETCH_AHEAD 6
static inline void prefetch_vertex(const VtxFmt *f, const DrawArrays *a, const uint8_t *p)
{
    for (int k = 0; k < f->nidx; k++) {
        const uint8_t *q = p + f->idx_off[k];
        __builtin_prefetch(draw_ptr(a, f->idx_arr[k], f->idx_wide[k] ? be16(q) : q[0]));
    }
}

/* RRE_XF_CHECK=1: every draw is also loaded and transformed by the previous
 * versions (load_vertex_ref, gx_transform_ref), and what the renderer reads
 * (position, the texture coordinates it uses, the colour bytes, and the float
 * colours where they are filled) must be the same bit for bit. */
static int xf_check = -1;
static uint64_t xf_checked, xf_differ;

static void xf_compare(const VtxFmt *f, const uint8_t *data, const GxVert *v, int n, int ntex, int fcol)
{
    for (int i = 0; i < n; i++) {
        GxRawVert raw;
        memset(&raw, 0, sizeof raw);
        const uint8_t *p = data + (size_t)i * (size_t)f->size;
        load_vertex_ref(f, &p, &raw);
        GxVert r;
        gx_transform_ref(&raw, &r);
        int bad = gx_xf_gpu_pos ? memcmp(raw.pos, v[i].opos, sizeof raw.pos) != 0 || raw.pnmtx != v[i].pnmtx
                                : memcmp(r.pos, v[i].pos, sizeof r.pos) != 0;
        for (int t = 0; t < ntex; t++)
            bad |= memcmp(r.tex[t], v[i].tex[t], sizeof r.tex[t]) != 0;
        for (int c = 0; c < 2; c++)
            for (int k = 0; k < 4; k++) {
                float x = r.color[c][k];
                uint8_t b = x > 0 ? (x < 255 ? (uint8_t)x : 255) : 0;
                bad |= b != v[i].cb[c][k];
                if (fcol)
                    bad |= memcmp(&x, &v[i].color[c][k], sizeof x) != 0;
            }
        if (bad && xf_differ++ < 10)
            rre_log("xf-check: vertex differs: pos %g %g %g %g / %g %g %g %g\n", r.pos[0], r.pos[1], r.pos[2], r.pos[3],
                    v[i].pos[0], v[i].pos[1], v[i].pos[2], v[i].pos[3]);
    }
    xf_checked += (uint64_t)n;
    if ((xf_checked >> 18) != ((xf_checked - (uint64_t)n) >> 18))
        rre_log("xf-check: %llu vertices checked, %llu differ\n", (unsigned long long)xf_checked,
                (unsigned long long)xf_differ);
}

/* RRE_XF_CHECK=1: what gx_vec_run packed against gx_transform_ref: positions the same,
 * colours within 1 (rounding), texture coordinates within a hundred-thousandth */
static void vec_compare(const VtxFmt *f, const uint8_t *const *vp, const uint8_t *d, int n, int ntex)
{
    static unsigned long long checked, differ, off1;
    static float worst;
    for (int i = 0; i < n; i++, d += 28 + 12 * ntex) {
        GxRawVert raw;
        memset(&raw, 0, sizeof raw);
        const uint8_t *p = vp[i];
        load_vertex_ref(f, &p, &raw);
        GxVert r;
        gx_transform_ref(&raw, &r);
        int bad = memcmp(raw.pos, d, sizeof raw.pos) != 0 || d[GX_PACKED_SLOT] != raw.pnmtx;
        for (int c = 0; c < 8; c++) {
            float x = r.color[c / 4][c % 4];
            int e = (x > 0 ? (x < 255 ? (int)x : 255) : 0) - d[16 + c];
            off1 += e != 0;
            bad |= e < -1 || e > 1;
        }
        for (int k = 0; k < 3 * ntex; k++) {
            float x = r.tex[k / 3][k % 3], y;
            memcpy(&y, d + 28 + 4 * k, 4);
            float e = fabsf(x - y) / (fabsf(x) > 1 ? fabsf(x) : 1);
            if (e > worst)
                worst = e;
            bad |= !(e <= 1e-5f);
        }
        if (bad && differ++ < 10)
            rre_log("vec-check: vertex differs (%d texture coordinates)\n", ntex);
    }
    if ((checked >> 18) != ((checked + (unsigned)n) >> 18))
        rre_log("vec-check: %llu vertices checked, %llu differ; %llu colour bytes one off, texture coordinates within %g\n",
                checked + (unsigned)n, differ, off1, worst);
    checked += (unsigned)n;
}

/* A run's description for gx_vec_run; 0 if its format isn't one it can do */
#define VEC_MIN 12
static int vec_format(const VtxFmt *f, const DrawArrays *da, const int mtx[9], int total, int ntex, GxVecIn *in)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("RRE_VEC");
        on = !(e && *e == '0');
    }
    if (!on || total < VEC_MIN || !f->fast || f->nmtx || f->pos.type < 2 || ntex > 8)
        return 0;
    memset(in, 0, sizeof *in);
    int indexed = 0;
    for (int k = 0; k < f->nidx; k++) {
        int a = f->idx_arr[k];
        in->a[a] = (GxVecArray){ppc_mem + da->base[a], da->stride[a], f->idx_off[k], f->idx_wide[k]};
        indexed += f->idx_wide[k] ? 2 : 1;
    }
    in->mtx = mtx, in->ntex = ntex;
    return indexed == f->size; /* nothing inline in the vertex */
}

/* A run through gx_vec_run; 0 if it isn't one it can do */
static GxVecState vec_now; /* for the runs done here */
static int draw_strips_vec(const VtxFmt *f, const DrawArrays *da, const int mtx[9], const uint8_t *const *vp,
                           const int *counts, int nseg, int total, int ntex)
{
    for (int s = 0; s < nseg; s++)
        if (counts[s] < 3)
            return 0;
    GxVecIn in;
    if (!vec_format(f, da, mtx, total, ntex, &in) || !gx_vec_setup(&in, &vec_now))
        return 0;
    uint32_t entry;
    GxpMark m = gxp_begin(GXP_DRAW);
    uint8_t *d = gx_gl_reserve_strips(counts, nseg, total, mtx[0], &entry);
    gxp_end(GXP_DRAW, m);
    gx_vec_run(&vec_now, vp, total, d, entry);
    if (xf_check > 0)
        vec_compare(f, vp, d, total, ntex);
    return 1;
}

/* A run of strip draws with the same format, back to back (parse): loaded and
 * transformed together, drawn with one call (gx_gl_draw_strips) */
#define RUN_MAX_SEGS  256
#define RUN_MAX_VERTS 1024
static void draw_strip_run(uint8_t cmd, const uint8_t *const *data, const int *counts, int nseg, int total)
{
    const VtxFmt *fp = vtx_fmt(cmd & 7);
    if (total > verts_cap) {
        verts_cap = total * 2;
        verts = realloc(verts, sizeof *verts * (size_t)verts_cap);
    }
    GxpMark m = gxp_begin(GXP_VERTS);
    uint32_t mi_a = gx.xf[0x1018], mi_b = gx.xf[0x1019];
    int mtx[9] = {(int)(mi_a & 63)};
    for (int i = 0; i < 4; i++) {
        mtx[1 + i] = (int)((mi_a >> (6 + 6 * i)) & 63);
        mtx[5 + i] = (int)((mi_b >> (6 * i)) & 63);
    }
    static const uint8_t *vp[RUN_MAX_VERTS];
    int k = 0;
    for (int s = 0; s < nseg; s++) {
        const uint8_t *p = data[s];
        for (int i = 0; i < counts[s]; i++, p += fp->size)
            vp[k++] = p;
    }
    DrawArrays da;
    draw_arrays(fp, &da);
    for (int i = 0; i < PREFETCH_AHEAD && i < total; i++)
        prefetch_vertex(fp, &da, vp[i]);
    int ntex = (int)(gx.bp[0x00] & 15);
    gx_xf_gpu_pos = gx_gl_gpu_positions(3);
    if (gx_xf_gpu_pos && draw_strips_vec(fp, &da, mtx, vp, counts, nseg, total, ntex)) {
        gxp_end(GXP_VERTS, m);
        gx_stats.draws += (uint64_t)nseg;
        gx_stats.verts += (uint64_t)total;
        gx_xf_gpu_pos = 0;
        return;
    }
    for (int b = 0; b < total; b += RAW_CHUNK) {
        int e = b + RAW_CHUNK < total ? b + RAW_CHUNK : total;
        GxpMark ml = gxp_begin(GXP_VLOAD);
        if (fp->fast) {
            for (int i = b; i < e; i++) {
                if (i + PREFETCH_AHEAD < total)
                    prefetch_vertex(fp, &da, vp[i + PREFETCH_AHEAD]);
                load_vertex_fast(fp, &da, vp[i], &raws[i - b], mtx);
            }
        } else {
            for (int i = b; i < e; i++) {
                if (i + PREFETCH_AHEAD < total)
                    prefetch_vertex(fp, &da, vp[i + PREFETCH_AHEAD]);
                load_vertex(fp, vp[i], &raws[i - b], mtx);
            }
        }
        gxp_end(GXP_VLOAD, ml);
        gx_transform_draw(raws, verts + b, e - b, ntex > 8 ? 8 : ntex, 0);
    }
    if (xf_check) {
        const GxVert *v = verts;
        for (int s = 0; s < nseg; v += counts[s], s++)
            xf_compare(fp, data[s], v, counts[s], ntex > 8 ? 8 : ntex, 0);
    }
    gxp_end(GXP_VERTS, m);
    gx_stats.draws += (uint64_t)nseg;
    gx_stats.verts += (uint64_t)total;
    m = gxp_begin(GXP_DRAW);
    gx_gl_draw_strips(verts, counts, nseg);
    gxp_end(GXP_DRAW, m);
    gx_xf_gpu_pos = 0;
}

static void draw(uint8_t cmd, const uint8_t *data, int count)
{
    const VtxFmt *fp = vtx_fmt(cmd & 7);
    if (count > verts_cap) {
        verts_cap = count * 2;
        verts = realloc(verts, sizeof *verts * (size_t)verts_cap);
    }
    GxpMark m = gxp_begin(GXP_VERTS);
    uint32_t mi_a = gx.xf[0x1018], mi_b = gx.xf[0x1019];
    int mtx[9] = {(int)(mi_a & 63)};
    for (int i = 0; i < 4; i++) {
        mtx[1 + i] = (int)((mi_a >> (6 + 6 * i)) & 63);
        mtx[5 + i] = (int)((mi_b >> (6 * i)) & 63);
    }
    const uint8_t *p = data;
    DrawArrays da;
    draw_arrays(fp, &da);
    for (int i = 0; i < PREFETCH_AHEAD && i < count; i++)
        prefetch_vertex(fp, &da, data + (size_t)i * (size_t)fp->size);
    /* the texture coordinates the renderer reads: the BP's count (gx_gl.c), or all
     * of them for the software renderer, which also takes the float colours */
    int sw = gx_renderer != GX_RENDERER_GL;
    int ntex = sw ? 8 : (int)(gx.bp[0x00] & 15);
    gx_xf_gpu_pos = !sw && gx_gl_gpu_positions((cmd >> 3) & 7);
    for (int b = 0; b < count; b += RAW_CHUNK) {
        int e = b + RAW_CHUNK < count ? b + RAW_CHUNK : count;
        GxpMark ml = gxp_begin(GXP_VLOAD);
        /* the format's size is authoritative */
        if (fp->fast) {
            for (int i = b; i < e; i++, p += fp->size) {
                if (i + PREFETCH_AHEAD < count)
                    prefetch_vertex(fp, &da, p + (size_t)PREFETCH_AHEAD * (size_t)fp->size);
                load_vertex_fast(fp, &da, p, &raws[i - b], mtx);
            }
        } else {
            for (int i = b; i < e; i++, p += fp->size) {
                if (i + PREFETCH_AHEAD < count)
                    prefetch_vertex(fp, &da, p + (size_t)PREFETCH_AHEAD * (size_t)fp->size);
                load_vertex(fp, p, &raws[i - b], mtx);
            }
        }
        gxp_end(GXP_VLOAD, ml);
        gx_transform_draw(raws, verts + b, e - b, ntex > 8 ? 8 : ntex, sw);
    }
    if (xf_check < 0) {
        const char *e = getenv("RRE_XF_CHECK");
        xf_check = e && *e == '1';
    }
    if (xf_check)
        xf_compare(fp, data, verts, count, ntex > 8 ? 8 : ntex, sw);
    gxp_end(GXP_VERTS, m);
    gx_stats.draws++;
    gx_stats.verts += (uint64_t)count;
    m = gxp_begin(GXP_DRAW);
    gx_draw((cmd >> 3) & 7, verts, count);
    gxp_end(GXP_DRAW, m); /* includes GXP_TEX; subtracted when shown */
    gx_xf_gpu_pos = 0;
}

/* ------------------------------------------------------------ vertex cache */

/*
 * Finished vertices kept from picture to picture. About three quarters of a race's
 * vertices are plain scenery (no lighting, no reflections) in display lists the
 * game made when the track loaded: 92% of them came out the same as in the picture
 * before, and loading, transforming and packing them was 43% of the Vita's GPU
 * thread. Positions are transformed by the vertex shader, so a camera or matrix
 * change doesn't touch them.
 *
 * An entry is a run of draws in a display list (what parse draws at once): its
 * packed vertices and indices (GxPacked), under the list address and a hash of
 * the state they depend on (vertex formats, array bases, colour and texture
 * coordinate setup with its matrices). It stands while none of the 4 KB pages it
 * was read from has been stamped since (ppc_dcb_page: the game must flush what it
 * writes for the GPU, and disc and ARAM transfers stamp too). As a safety net
 * every entry is built again after VC_REFRESH uses.
 *
 * The cars' vertices are lit and carry reflections, so they come out different every
 * picture, but from the same arrays. Of a run of those an entry keeps what the kernel
 * reads (gx_vec_keep), in order and in the Vita's byte order, and the kernel works on
 * that (kept).
 *
 * Either way a vertex that repeats in a run (a strip's edge is the next one's) is stored
 * once.
 *
 * A run is stored the second time it is seen, so what never repeats costs little.
 * RRE_VCACHE=0: off. RRE_VCACHE_CHECK=1: each use is also built afresh, drawn from
 * that, and compared.
 */
#define VC_SETS    4096
#define VC_WAYS    4
#define VC_PAGES   16
#define VC_POOL    (12u << 20)
#define VC_REFRESH 64
/* Entries this close to being written over aren't drawn from: a job (gx_jobs.c) may read
 * one a little later (vc_room) */
#define VC_MARGIN  (VC_POOL / 16)
typedef struct {
    const uint8_t *list; /* NULL: free */
    uint64_t state;
    uint64_t pos;        /* where in the pool, counting on forever (vc_head) */
    uint64_t slots;
    uint32_t clock, used; /* ppc_dcb_clock when built; when last looked up */
    uint32_t len;        /* bytes of the list: the whole run */
    uint16_t nv, nseg, total;
    uint16_t npages, pages[VC_PAGES];
    int      ni;
    uint8_t  stored, uses, stale, never;
} VcEntry;
static VcEntry *vc_tab;
static uint8_t *vc_pool;
static uint64_t vc_head;
static int vc_on = -1, vc_check;
static VcEntry *vc_pending; /* the run being drawn: store it, or check it */
static uint32_t vc_pending_clock;
static int vc_pending_check, vc_pending_kept;
static uint64_t vc_checked, vc_differ;

static void vc_init(void)
{
    const char *e = getenv("RRE_VCACHE"), *k = getenv("RRE_VCACHE_CHECK");
    vc_on = gx_renderer == GX_RENDERER_GL && !(e && *e == '0');
    vc_check = k && *k == '1';
    if (!vc_on)
        return;
    vc_tab = calloc(VC_SETS * VC_WAYS, sizeof *vc_tab);
    vc_pool = malloc(VC_POOL);
    if (!vc_tab || !vc_pool) {
        rre_log("gx: no memory for the vertex cache\n");
        free(vc_tab), free(vc_pool);
        vc_on = 0;
    }
}

/* What the packed vertices depend on besides the list and the arrays' contents */
static int vc_state(const VtxFmt *f, uint8_t cmd, int ntex, uint64_t *out)
{
    if (f->nmtx != f->pnmtx) /* texture matrices chosen per vertex */
        return 0;
    uint32_t mi_a = gx.xf[0x1018], mi_b = gx.xf[0x1019];
    int mtx[9] = {0};
    for (int i = 0; i < 4; i++) {
        mtx[1 + i] = (int)((mi_a >> (6 + 6 * i)) & 63);
        mtx[5 + i] = (int)((mi_b >> (6 * i)) & 63);
    }
    const int vat = cmd & 7;
    uint64_t h = gx_hash_word(1469598103934665603ull, cmd);
    h = gx_hash_word(h, gx.cp[0x50]), h = gx_hash_word(h, gx.cp[0x60]);
    h = gx_hash_word(h, gx.cp[0x70 + vat]), h = gx_hash_word(h, gx.cp[0x80 + vat]), h = gx_hash_word(h, gx.cp[0x90 + vat]);
    for (int k = 0; k < f->nidx; k++) {
        int a = f->idx_arr[k];
        h = gx_hash_word(h, gx.cp[0xA0 + a]), h = gx_hash_word(h, gx.cp[0xB0 + a]);
    }
    if (!gx_xform_static_hash(&h, mtx, ntex))
        return 0;
    *out = h;
    return 1;
}

static int vc_fresh(const VcEntry *e)
{
    for (int i = 0; i < e->npages; i++)
        if (ppc_dcb_page[e->pages[i]] >= e->clock)
            return 0;
    return 1;
}

/* The entry of the run at c with state h, if it can be drawn from. If not, vc_pending is
 * set if the run should be stored (vc_finish) once drawn. */
static VcEntry *vc_find(const uint8_t *c, uint64_t h, size_t left)
{
    static uint32_t tick;
    tick++;
    uint32_t set = ((uint32_t)((uintptr_t)c * 2654435761u) ^ (uint32_t)h) >> 7 & (VC_SETS - 1);
    VcEntry *w = &vc_tab[set * VC_WAYS], *e = NULL, *old = w;
    for (int i = 0; i < VC_WAYS && !e; i++) {
        if (w[i].list == c && w[i].state == h)
            e = &w[i];
        else if (old->list && (!w[i].list || tick - w[i].used > tick - old->used))
            old = &w[i];
    }
    if (!e) { /* first seen: only remembered */
        memset(old, 0, sizeof *old);
        old->list = c, old->state = h, old->used = tick;
        return NULL;
    }
    e->used = tick;
    e->uses++;
    if (e->never)
        return NULL;
    if (e->stored && vc_head - e->pos > VC_POOL - VC_MARGIN)
        e->stored = 0; /* its place in the pool was taken */
    if (e->stored && !vc_fresh(e)) {
        e->stored = 0;
        e->stale += e->stale < 255;
        gx_stats.vc_stale++;
    }
    vc_pending_clock = ppc_dcb_clock; /* before the run is read */
    if (!e->stored) {
        if (e->stale < 8 || e->uses % 16 == 0) /* what keeps changing isn't stored each time */
            vc_pending = e, vc_pending_check = 0;
        return NULL;
    }
    if (e->len > left)
        return NULL;
    if (vc_check) {
        vc_pending = e, vc_pending_check = 1;
        return NULL;
    }
    if (e->uses % VC_REFRESH == 0) {
        vc_pending = e, vc_pending_check = 0;
        return NULL;
    }
    if (e->stale && e->uses % 16 == 0)
        e->stale--;
    return e;
}

static size_t vc_drawn(const VcEntry *e)
{
    gx_stats.cmds += (uint64_t)(e->nseg - 1);
    gx_stats.draws += e->nseg, gx_stats.draws_gl += e->nseg;
    gx_stats.verts += e->total, gx_stats.vc_verts += e->total, gx_stats.vc_sent += e->nv;
    return e->len;
}

static void vc_matrices(int mtx[9])
{
    uint32_t mi_a = gx.xf[0x1018], mi_b = gx.xf[0x1019];
    mtx[0] = (int)(mi_a & 63);
    for (int i = 0; i < 4; i++) {
        mtx[1 + i] = (int)((mi_a >> (6 + 6 * i)) & 63);
        mtx[5 + i] = (int)((mi_b >> (6 * i)) & 63);
    }
}

#define JOB_MIN 8 /* vertices; fewer are done at once */
/* vc_draw for strips that have to be worked out each time: from kept arrays, which
 * depend on nothing but the format and where they are */
static size_t vc_draw_kept(const uint8_t *c, size_t left, const VtxFmt *f, int ntex)
{
    const int vat = c[0] & 7;
    DrawArrays da;
    draw_arrays(f, &da);
    int mtx[9];
    vc_matrices(mtx);
    GxVecIn in;
    if (!vec_format(f, &da, mtx, VEC_MIN, ntex, &in) || !gx_gl_gpu_positions(3))
        return 0;
    uint64_t h = gx_hash_word(0x9AE16A3B2F90404Full, c[0]);
    h = gx_hash_word(h, gx.cp[0x50]), h = gx_hash_word(h, gx.cp[0x60]);
    h = gx_hash_word(h, gx.cp[0x70 + vat]), h = gx_hash_word(h, gx.cp[0x80 + vat]), h = gx_hash_word(h, gx.cp[0x90 + vat]);
    for (int k = 0; k < f->nidx; k++) {
        int a = f->idx_arr[k];
        h = gx_hash_word(h, da.base[a]), h = gx_hash_word(h, da.stride[a]);
    }
    vc_pending_kept = 1;
    const VcEntry *e = vc_find(c, h, left);
    GxJob *j = e && e->nv >= JOB_MIN ? gx_job_new(GX_JOB_KEPT) : NULL;
    if (!e || !gx_vec_setup(&in, j ? &j->vec : &vec_now))
        return 0; /* (a job not added is given out again) */
    const uint8_t *data = vc_pool + e->pos % VC_POOL;
    GxpMark mv = gxp_begin(GXP_VERTS), m = gxp_begin(GXP_DRAW);
    uint32_t entry;
    const uint16_t *idx = (const uint16_t *)(data + gx_vec_keep_size(&in, e->nv));
    uint16_t *ix;
    int base;
    const uint32_t added = gx_jobs_added();
    uint8_t *d = gx_gl_reserve_indexed(e->ni, e->nv, mtx[0], &entry, &ix, &base);
    if (j && gx_jobs_added() != added) { /* a batch went out first and took the place: once more */
        j = gx_job_new(GX_JOB_KEPT);
        if (!gx_vec_setup(&in, &j->vec))
            abort(); /* it could a moment ago */
    }
    gxp_end(GXP_DRAW, m);
    if (j) {
        j->nv = e->nv, j->ni = e->ni, j->stride = 28 + 12 * ntex, j->base = base;
        j->src = data, j->idx = idx, j->d = d, j->ix = ix, j->entry = entry;
        gx_job_add(j);
    } else {
        gx_vec_run_kept(&vec_now, data, e->nv, d, entry);
        for (int i = 0; i < e->ni; i++)
            ix[i] = (uint16_t)(base + idx[i]);
    }
    gxp_end(GXP_VERTS, mv);
    gx_stats.vc_kept += e->total;
    return vc_drawn(e);
}

/* A run starting at c in a display list, left bytes to its end: draws it from the
 * cache and returns its length, or returns 0 with vc_pending set if the run should
 * be stored (vc_finish) once drawn. */
static size_t vc_draw(const uint8_t *c, size_t left)
{
    const uint8_t cmd = c[0];
    const int prim = (cmd >> 3) & 7;
    if (prim > 4)
        return 0;
    const VtxFmt *f = vtx_fmt(cmd & 7);
    int ntex = (int)(gx.bp[0x00] & 15);
    uint64_t h;
    if (ntex > 8)
        return 0;
    if (!vc_state(f, cmd, ntex, &h))
        return prim == 3 ? vc_draw_kept(c, left, f, ntex) : 0;
    if (!gx_gl_gpu_positions(prim))
        return 0;
    vc_pending_kept = 0;
    const VcEntry *e = vc_find(c, h, left);
    if (!e)
        return 0;
    const uint8_t *data = vc_pool + e->pos % VC_POOL;
    const size_t vbytes = (size_t)e->nv * (size_t)(28 + 12 * ntex);
    GxpMark m = gxp_begin(GXP_DRAW);
    gx_gl_draw_packed(data, e->nv, (const uint16_t *)(data + vbytes), e->ni, e->slots,
                      f->pnmtx ? -1 : (int)(gx.xf[0x1018] & 63));
    gxp_end(GXP_DRAW, m);
    return vc_drawn(e);
}

static int vc_add_page(VcEntry *e, uint32_t p)
{
    for (int i = e->npages - 1; i >= 0; i--)
        if (e->pages[i] == p)
            return 1;
    if (e->npages == VC_PAGES)
        return 0;
    e->pages[e->npages++] = (uint16_t)p;
    return 1;
}

/* Every page the run was read from: the list's own and those of the array
 * elements its indices name. 0 if there are too many. */
static int vc_pages(VcEntry *e, const VtxFmt *f, const uint8_t *c, size_t len)
{
    e->npages = 0;
    uint32_t a = (uint32_t)(c - ppc_mem);
    for (uint32_t p = a >> 12; p <= (a + (uint32_t)len - 1) >> 12; p++)
        if (!vc_add_page(e, p))
            return 0;
    uint32_t last[12];
    memset(last, 0xFF, sizeof last);
    for (const uint8_t *q = c, *end = c + len; q < end;) {
        int n = be16(q + 1);
        q += 3;
        for (int i = 0; i < n; i++, q += f->size)
            for (int k = 0; k < f->nidx; k++) {
                const int arr = f->idx_arr[k];
                uint32_t idx = f->idx_wide[k] ? be16(q + f->idx_off[k]) : q[f->idx_off[k]];
                uint32_t at = ((gx.cp[0xA0 + arr] & 0x01FFFFFFu) + idx * (gx.cp[0xB0 + arr] & 0xFF)) & 0x01FFFFFFu;
                /* an element is at most 9 floats (normal, binormal, tangent) */
                for (uint32_t p = at >> 12; p <= (at + 35) >> 12; p++)
                    if (p != last[k]) {
                        if (!vc_add_page(e, p & 0x1FFF))
                            return 0;
                        last[k] = p;
                    }
            }
    }
    return 1;
}

/* Which of n vertices (size bytes each, at v) are the first of their kind: map gives each
 * vertex's place among those, first the vertex each place is for. Returns how many. */
#define VC_UNIQUE_MAX 2048
static uint16_t vc_map[0x10000], vc_first[0x10000];
static int vc_unique(const uint8_t *const *v, int n, size_t size)
{
    static uint16_t tab[2 * VC_UNIQUE_MAX]; /* place + 1 */
    if (n > VC_UNIQUE_MAX) {
        for (int i = 0; i < n; i++)
            vc_map[i] = vc_first[i] = (uint16_t)i;
        return n;
    }
    memset(tab, 0, sizeof tab);
    int m = 0;
    for (int i = 0; i < n; i++) {
        uint32_t h = 2166136261u, w;
        size_t k = 0;
        for (; k + 4 <= size; k += 4)
            memcpy(&w, v[i] + k, 4), h = (h ^ w) * 16777619u, h ^= h >> 15;
        for (; k < size; k++)
            h = (h ^ v[i][k]) * 16777619u;
        h ^= h >> 13;
        for (;; h++) {
            uint16_t *t = &tab[h & (2 * VC_UNIQUE_MAX - 1)];
            if (!*t)
                vc_first[m] = (uint16_t)i, *t = (uint16_t)++m;
            else if (memcmp(v[vc_first[*t - 1]], v[i], size))
                continue;
            vc_map[i] = (uint16_t)(*t - 1);
            break;
        }
    }
    return m;
}

/* A place for size bytes in the pool */
static uint8_t *vc_room(VcEntry *e, size_t size)
{
    static uint64_t settled; /* jobs still to be done found their entries with vc_head here or later */
    size_t at = (size_t)(vc_head % VC_POOL);
    uint64_t pos = at + size > VC_POOL ? vc_head + VC_POOL - at : vc_head; /* in one piece */
    uint64_t end = pos + ((size + 31) & ~(size_t)31);
    if (end - settled > VC_MARGIN) {
        gx_jobs_settle();
        settled = end;
    }
    e->pos = pos;
    vc_head = end;
    return vc_pool + e->pos % VC_POOL;
}

static void vc_stored(VcEntry *e, size_t len, int nv, int ni, int nseg, int total)
{
    e->len = (uint32_t)len, e->nv = (uint16_t)nv, e->ni = ni;
    e->nseg = (uint16_t)nseg, e->total = (uint16_t)total;
    e->clock = vc_pending_clock;
    e->stored = 1;
    gx_stats.vc_builds++;
}

static void vc_report(const VcEntry *e, const uint8_t *c, int bad)
{
    if (bad && vc_differ++ < 20)
        rre_log("vcache-check: %srun at %06X differs (%d vertices, clock %u, now %u)\n", vc_pending_kept ? "kept " : "",
                (unsigned)(c - ppc_mem), e->nv, (unsigned)e->clock, (unsigned)ppc_dcb_clock);
    if ((++vc_checked & 0x3FFFF) == 0)
        rre_log("vcache-check: %llu runs checked, %llu differ\n", (unsigned long long)vc_checked,
                (unsigned long long)vc_differ);
}

/* vc_finish for a run whose arrays are kept (vc_draw_kept) */
static void vc_finish_kept(VcEntry *e, const uint8_t *c, size_t len, int nseg, int total)
{
    const VtxFmt *f = vtx_fmt(c[0] & 7);
    const GxPacked *g = &gx_gl_packed;
    const int ntex = (int)(gx.bp[0x00] & 15);
    DrawArrays da;
    draw_arrays(f, &da);
    int mtx[9];
    vc_matrices(mtx);
    GxVecIn in;
    const int can = vec_format(f, &da, mtx, total, ntex, &in);
    if (vc_pending_check) { /* the same triangles of the same vertices, byte for byte */
        static uint8_t *out;
        static uint32_t cap;
        const uint8_t *data = vc_pool + e->pos % VC_POOL;
        if (!can || !gx_vec_setup(&in, &vec_now))
            return;
        const uint32_t need = (uint32_t)e->nv * (uint32_t)g->stride;
        if (need > cap)
            out = realloc(out, cap = need * 2);
        const uint16_t *ix = (const uint16_t *)(data + gx_vec_keep_size(&in, e->nv));
        int bad = e->len != len || !g->nv || e->ni != g->ni || e->nseg != nseg || e->total != total;
        if (!bad) {
            uint32_t entry;
            memcpy(&entry, g->v + GX_PACKED_ENTRY, 4);
            gx_vec_run_kept(&vec_now, data, e->nv, out, entry);
        }
        for (int i = 0; i < g->ni && !bad; i++)
            bad = ix[i] >= e->nv || memcmp(out + (size_t)ix[i] * (size_t)g->stride,
                                           g->v + (size_t)(g->idx[i] - g->base) * (size_t)g->stride, (size_t)g->stride);
        vc_report(e, c, bad);
        if (bad)
            e->stored = 0;
        return;
    }
    e->stored = 0;
    static const uint8_t *vp[RUN_MAX_VERTS], *up[RUN_MAX_VERTS];
    int n = 0, ni = 0;
    for (const uint8_t *q = c, *end = c + len; q < end && can;) {
        const int k = be16(q + 1);
        q += 3;
        if (k < 3 || n + k > RUN_MAX_VERTS)
            break;
        ni += 3 * (k - 2);
        for (int i = 0; i < k; i++, q += f->size)
            vp[n++] = q;
    }
    if (!can || n != total || !vc_pages(e, f, c, len)) {
        e->never = 1;
        return;
    }
    const int nv = vc_unique(vp, n, (size_t)f->size);
    for (int i = 0; i < nv; i++)
        up[i] = vp[vc_first[i]];
    const size_t vbytes = gx_vec_keep_size(&in, nv);
    uint8_t *data = vc_room(e, vbytes + (size_t)ni * 2);
    gx_vec_keep(&in, up, nv, data);
    uint16_t *ix = (uint16_t *)(data + vbytes);
    const uint16_t *m = vc_map;
    for (const uint8_t *q = c, *end = c + len; q < end;) {
        const int k = be16(q + 1);
        for (int i = 0; i < k - 2; i++, ix += 3) /* as gx_gl_reserve_strips */
            ix[0] = m[i + (i & 1)], ix[1] = m[i + !(i & 1)], ix[2] = m[i + 2];
        m += k, q += 3 + (size_t)k * (size_t)f->size;
    }
    vc_stored(e, len, nv, ni, nseg, total);
}

/* The pending run was drawn the usual way (len bytes of the list at c): keep what
 * it packed, or compare it with the entry */
static void vc_finish(const uint8_t *c, size_t len, int nseg, int total)
{
    VcEntry *e = vc_pending;
    vc_pending = NULL;
    if (vc_pending_kept) {
        vc_finish_kept(e, c, len, nseg, total);
        return;
    }
    const GxPacked *g = &gx_gl_packed;
    const VtxFmt *f = vtx_fmt(c[0] & 7);
    const size_t st = (size_t)g->stride;
    if (vc_pending_check) {
        const uint8_t *data = vc_pool + e->pos % VC_POOL;
        const uint16_t *ix = (const uint16_t *)(data + (size_t)e->nv * st);
        int bad = e->len != len || !g->nv || e->ni != g->ni || e->nseg != nseg || e->total != total;
        for (int i = 0; i < g->ni && !bad; i++) {
            if ((bad = ix[i] >= e->nv))
                break;
            const uint8_t *x = data + (size_t)ix[i] * st, *y = g->v + (size_t)(g->idx[i] - g->base) * st;
            bad = memcmp(x, y, GX_PACKED_ENTRY) || memcmp(x + 28, y + 28, st - 28) ||
                  (f->pnmtx && (x[GX_PACKED_SLOT] != y[GX_PACKED_SLOT] || !(e->slots >> x[GX_PACKED_SLOT] & 1)));
        }
        vc_report(e, c, bad);
        if (bad)
            e->stored = 0;
        return;
    }
    e->stored = 0;
    if (!g->nv || g->nv > 0xFFFF || total > 0xFFFF || (size_t)g->nv * st + (size_t)g->ni * 2 > VC_POOL / 8 ||
        !vc_pages(e, f, c, len)) {
        e->never = 1;
        return;
    }
    /* a copy: on the Vita the batch is in memory that isn't cached */
    static uint8_t *near;
    static size_t near_cap;
    const size_t gv = (size_t)g->nv * st, gi = (size_t)g->ni * 2;
    if (gv + gi > near_cap) {
        free(near);
        near = malloc(near_cap = (gv + gi) * 2);
        if (!near) {
            near_cap = 0;
            return;
        }
    }
    memcpy(near, g->v, gv);
    memcpy(near + gv, g->idx, gi); /* st is a multiple of 4 */
    const uint16_t *gidx = (const uint16_t *)(const void *)(near + gv);
    static const uint8_t *vp[0x10000];
    for (int i = 0; i < g->nv; i++)
        vp[i] = near + (size_t)i * st;
    const int nv = vc_unique(vp, g->nv, st);
    uint8_t *data = vc_room(e, (size_t)nv * st + (size_t)g->ni * 2);
    e->slots = 0;
    for (int i = 0; i < nv; i++) {
        uint8_t *d = data + (size_t)i * st;
        memcpy(d, vp[vc_first[i]], st);
        if (f->pnmtx)
            e->slots |= 1ull << (d[GX_PACKED_SLOT] & 63);
    }
    uint16_t *ix = (uint16_t *)(data + (size_t)nv * st);
    for (int i = 0; i < g->ni; i++)
        ix[i] = vc_map[gidx[i] - g->base];
    vc_stored(e, len, nv, g->ni, nseg, total);
}

/* ------------------------------------------------------------ registers */

/*
 * gx_bp_sig: each register that a draw's state depends on (gx_gl.c: draw_state,
 * compute_state) adds a hash of its number and value, by exclusive or, so a write
 * replaces its part. 0xE0-0xE7 hold two registers each (bit 23). The game writes most
 * registers with the value they have, or back and forth between a few.
 */
uint64_t gx_bp_sig;
static uint64_t bp_part[256 + 8];
static int bp_in_state(uint32_t r)
{
    return r == 0 || r == 0x20 || r == 0x21 || (r >= 0x28 && r <= 0x43) || r == 0x59 || (r >= 0x80 && r < 0xE8) ||
           r == 0xF3 || (r >= 0xF6 && r <= 0xFD);
}
static inline void bp_sign(uint32_t i, uint32_t v)
{
    uint32_t a = (v ^ i << 23) * 0x9E3779B1u + i; /* i up to 263: the value's bit 23 is told apart below */
    a ^= a >> 15;
    uint32_t lo = a * 0x85EBCA77u, hi = (a ^ v ^ 0x5BD1E995u) * 0xC2B2AE3Du;
    lo ^= lo >> 13, hi ^= hi >> 16;
    uint64_t part = (uint64_t)(hi * 0x27D4EB2Fu + i) << 32 | lo * 0x165667B1u;
    gx_bp_sig ^= bp_part[i] ^ part;
    bp_part[i] = part;
}

static void bp_write(uint32_t v)
{
    uint32_t reg = v >> 24, val = v & 0xFFFFFF;
    if (reg == 0xFE) {
        bp_mask = val;
        return;
    }
    val = (gx.bp[reg] & ~bp_mask) | (val & bp_mask);
    bp_mask = 0xFFFFFF;
    if (gx.bp[reg] != val && bp_in_state(reg))
        bp_sign(reg >= 0xE0 && reg <= 0xE7 && (val >> 23 & 1) ? 256 + reg - 0xE0 : reg, val);
    gx.bp[reg] = val;
    if (reg >= 0xE0 && reg <= 0xE7) {
        int i = (int)(reg - 0xE0) >> 1, konst = (val >> 23) & 1;
        int16_t lo = (int16_t)((int32_t)(val << 21) >> 21), hi = (int16_t)((int32_t)((val >> 12) << 21) >> 21);
        int16_t *d = konst ? gx.konst[i] : gx.tevreg[i];
        if (!(reg & 1))
            d[0] = lo, d[3] = hi; /* RA */
        else
            d[2] = lo, d[1] = hi; /* BG */
        return;
    }
    switch (reg) {
    case 0x45: /* draw done */
        if (val & 2) {
#ifndef __vita__
            rre_race_draw_done(); /* RRE_RACE_SLOW */
#endif
            rre_raise_pi(0x400);
        }
        break;
    case 0x47: /* token */
    case 0x48: /* token + interrupt */
        WR16(0xCC00100Eu, (uint16_t)val);
        if (reg == 0x48)
            rre_raise_pi(0x200);
        break;
    case 0x52:
        gx_efb_copy(val);
        break;
    case 0x65: /* load TLUT: source in BP 0x64, TMEM address and size here */
        gx_tmem_load_tlut((gx.bp[0x64] & 0x1FFFFF) << 5, (val & 0x3FF) << 9, ((val >> 10) & 0x7FF) * 32);
        break;
    }
}

static void xf_write(uint32_t addr, uint32_t v)
{
    if (addr < 0x1058) {
        if (addr >= 0x1000 && gx.xf[addr] != v)
            gx_xf_reg_gen++;
        else if (addr - 0x600 < 0x80 && gx.xf[addr] != v)
            gx_xf_light_gen++;
        gx.xf[addr] = v;
    }
}

/* Load XF memory from an array (LOAD_INDX_A..D: arrays 12..15). */
static void xf_load_indexed(int n, uint32_t w)
{
    uint32_t idx = w >> 16, cnt = ((w >> 12) & 15) + 1, addr = w & 0xFFF;
    uint32_t base = gx.cp[0xAC + n] & 0x01FFFFFFu, stride = gx.cp[0xBC + n] & 0xFF;
    uint32_t src = 0x80000000u | (base + idx * stride);
    for (uint32_t i = 0; i < cnt; i++)
        xf_write(addr + i, RD32(src + 4 * i));
}

static int unknown_logged;

/* Decode commands from p[0..n). Returns bytes consumed (stops before an incomplete command). */
static size_t parse(const uint8_t *p, size_t n, int depth)
{
    size_t i = 0;
    while (i < n) {
        const uint8_t *c = p + i;
        size_t left = n - i, need;
        uint8_t cmd = c[0];
        gx_stats.cmds++;
        if (cmd == 0x00 || cmd == 0x44 || cmd == 0x48) {
            need = 1;
        } else if (cmd == 0x08) {
            need = 6;
            if (left < need)
                break;
            uint32_t cv = be32(c + 2);
            /* only the vertex formats (VCD 0x50/0x60, VAT 0x70-0x9F) are remembered
             * from these; array bases and strides are read at each use */
            if (gx.cp[c[1]] != cv && c[1] >= 0x50 && c[1] < 0xA0)
                gx_cp_gen++;
            gx.cp[c[1]] = cv;
        } else if (cmd == 0x10) {
            if (left < 5)
                break;
            uint32_t w = be32(c + 1), cnt = (w >> 16) + 1;
            need = 5 + 4 * cnt;
            if (left < need)
                break;
            for (uint32_t k = 0; k < cnt; k++)
                xf_write((w & 0xFFFF) + k, be32(c + 5 + 4 * k));
        } else if (cmd == 0x20 || cmd == 0x28 || cmd == 0x30 || cmd == 0x38) {
            need = 5;
            if (left < need)
                break;
            xf_load_indexed((cmd - 0x20) >> 3, be32(c + 1));
        } else if (cmd == 0x40) {
            need = 9;
            if (left < need)
                break;
            uint32_t addr = be32(c + 1) & 0x01FFFFFFu, size = be32(c + 5);
            if (depth < 4 && addr + size <= 0x01800000u)
                parse(PPC_PTR(0x80000000u | addr), size, depth + 1);
        } else if (cmd == 0x61) {
            need = 5;
            if (left < need)
                break;
            bp_write(be32(c + 1));
        } else if (cmd >= 0x80 && cmd < 0xC0) {
            if (left < 3)
                break;
            int count = be16(c + 1);
            size_t vsize = (size_t)vtx_fmt(cmd & 7)->size;
            need = 3 + vsize * (size_t)count;
            if (left < need)
                break;
            if (xf_check < 0) {
                const char *e = getenv("RRE_XF_CHECK");
                xf_check = e && *e == '1';
            }
            if (depth && count) { /* a display list: perhaps drawn before */
                if (vc_on < 0)
                    vc_init();
                if (vc_on) {
                    size_t len = vc_draw(c, left);
                    if (len) {
                        i += len;
                        continue;
                    }
                    gx_gl_packed.nv = 0;
                }
            }
            int run_segs = 1, run_total = count;
            /* strips with the same format back to back: one run (the GL renderer) */
            if (((cmd >> 3) & 7) == 3 && gx_renderer == GX_RENDERER_GL && count && count <= RUN_MAX_VERTS &&
                (count >= VEC_MIN || (i + need < n && p[i + need] == cmd))) {
                static const uint8_t *data[RUN_MAX_SEGS];
                static int counts[RUN_MAX_SEGS];
                int nseg = 0, total = 0;
                size_t j = i;
                for (;;) {
                    const uint8_t *q = p + j;
                    if (j + 3 > n || q[0] != cmd)
                        break;
                    int k = be16(q + 1);
                    size_t nd = 3 + vsize * (size_t)k;
                    if (j + nd > n || !k || total + k > RUN_MAX_VERTS || nseg == RUN_MAX_SEGS)
                        break;
                    data[nseg] = q + 3, counts[nseg++] = k, total += k;
                    j += nd;
                }
                gx_stats.cmds += (uint64_t)(nseg - 1);
                draw_strip_run(cmd, data, counts, nseg, total);
                need = j - i;
                run_segs = nseg, run_total = total;
            } else if (count) {
                draw(cmd, c + 3, count);
            }
            if (vc_pending)
                vc_finish(c, need, run_segs, run_total);
        } else {
            gx_stats.unknown_cmds++;
            if (unknown_logged < 8) {
                unknown_logged++;
                rre_log("gx: unknown command %02X (depth %d, offset %u); following bytes %02X %02X %02X %02X\n",
                        cmd, depth, (unsigned)i, left > 1 ? c[1] : 0, left > 2 ? c[2] : 0, left > 3 ? c[3] : 0,
                        left > 4 ? c[4] : 0);
            }
            need = 1;
        }
        i += need;
    }
    return i;
}

void gx_process(void)
{
    if (!fifo_len)
        return;
    GxpMark m = gxp_begin(GXP_PARSE);
    size_t used = parse(fifo, fifo_len, 0);
    gxp_end(GXP_PARSE, m);
    memmove(fifo, fifo + used, fifo_len - used);
    fifo_len -= used;
}
