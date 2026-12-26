/*
 * Native versions of the game's hottest maths routines.
 *
 * fn_801DFDAC multiplies two 4x4 float matrices (column-major: r = a * b, from
 * r3 = a, r4 = b, into r5). In races it took about a third of the Vita's game
 * core: most of its translated instructions are the save and restore of 18
 * paired-single registers, each one memory access after another. The native
 * multiply is in single precision (a first, bit-exact version in double still
 * took 7% of the Vita's game core in races). With RRE_HLE_CHECK=1 (PC) every
 * call also runs the original and compares, allowing last-bit differences.
 * fn_801E08C0 is the same multiply into a global matrix (menus, car select, races).
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif
#include "hle.h"

void o_801DFDAC(Cpu *c);
void o_801E08C0(Cpu *c);

/* Column-major r = a * b in single precision (NEON-friendly: one column of r is a
 * sum of a's columns scaled by four elements of b). The game's own code rounds
 * each multiply-add once (fmadds); this rounds the product and the sum apart, so
 * results can differ in the last bit. These matrices place what is drawn. */
static void mtx44_concat(const float *restrict a, const float *restrict b, float *restrict r)
{
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    /* the same products and sums in the same order (the compiler won't use the vector
     * unit for floats by itself) */
    const float32x4_t a0 = vld1q_f32(a), a1 = vld1q_f32(a + 4), a2 = vld1q_f32(a + 8), a3 = vld1q_f32(a + 12);
    for (int j = 0; j < 4; j++) {
        float32x4_t v = vmulq_n_f32(a0, b[4 * j]);
        v = vmlaq_n_f32(v, a1, b[4 * j + 1]);
        v = vmlaq_n_f32(v, a2, b[4 * j + 2]);
        v = vmlaq_n_f32(v, a3, b[4 * j + 3]);
        vst1q_f32(r + 4 * j, v);
    }
    return;
#endif
    for (int j = 0; j < 4; j++) {
        const float *bj = b + 4 * j;
        for (int i = 0; i < 4; i++)
            r[4 * j + i] = a[i] * bj[0] + a[4 + i] * bj[1] + a[8 + i] * bj[2] + a[12 + i] * bj[3];
    }
}

/* r = a * b for 4x4 matrices in guest memory (a and b may alias r). With
 * RRE_HLE_CHECK=1 on PC, `orig` runs as well and its result is compared. */
#ifndef __vita__
static int check = -1;
#endif

static int span_in_ram(uint32_t a, uint32_t len)
{
    return PPC_IS_RAM(a) && PPC_IS_RAM(a + len - 1u) && ((a + len - 1u) & PPC_RAM_MASK) >= (a & PPC_RAM_MASK);
}

static void concat_guest(Cpu *c, uint32_t pa, uint32_t pb, uint32_t pr, void (*orig)(Cpu *), const char *name,
                         unsigned long long *checked, unsigned long long *mismatches)
{
    float a[16], b[16], r[16];
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    if (span_in_ram(pa, 64u) && span_in_ram(pb, 64u) && span_in_ram(pr, 64u)) {
        const uint8_t *ga = ppc_mem + (pa & PPC_RAM_MASK), *gb = ppc_mem + (pb & PPC_RAM_MASK);
        uint8_t *gr = ppc_mem + (pr & PPC_RAM_MASK);
        for (int i = 0; i < 64; i += 16) {
            vst1q_f32(a + i / 4, vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(ga + i))));
            vst1q_f32(b + i / 4, vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(gb + i))));
        }
        mtx44_concat(a, b, r);
        for (int i = 0; i < 64; i += 16)
            vst1q_u8(gr + i, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(r + i / 4))));
        return;
    }
#endif
    for (int i = 0; i < 16; i++) {
        a[i] = (float)LDF32(pa + 4u * (uint32_t)i);
        b[i] = (float)LDF32(pb + 4u * (uint32_t)i);
    }
    mtx44_concat(a, b, r);
#ifndef __vita__
    if (check < 0) {
        const char *e = getenv("RRE_HLE_CHECK");
        check = e && *e == '1';
    }
    if (check) {
        orig(c); /* writes its own result */
        ++*checked;
        for (int i = 0; i < 16; i++) {
            float o;
            uint32_t w = RD32(pr + 4u * (uint32_t)i);
            memcpy(&o, &w, 4);
            /* allowed: a few units in the last place of the largest term */
            float big = 0;
            for (int k = 0; k < 4; k++) {
                float t = fabsf(a[4 * k + (i & 3)] * b[(i & ~3) + k]);
                big = t > big ? t : big;
            }
            if (!(fabsf(o - r[i]) <= big * 2e-6f)) {
                if ((*mismatches)++ < 8)
                    rre_log("hle-check: %s element %d: native %.9g, original %.9g\n", name, i, (double)r[i], (double)o);
                break;
            }
        }
        if ((*checked & (*checked - 1)) == 0 && *checked >= 1024)
            rre_log("hle-check: %s %llu calls checked, %llu mismatches\n", name, *checked, *mismatches);
        return;
    }
#else
    (void)c, (void)orig, (void)name, (void)checked, (void)mismatches;
#endif
    for (int i = 0; i < 16; i++)
        STF32(pr + 4u * (uint32_t)i, (double)r[i]);
}

/* fn_801DFDAC(a = r3, b = r4, r = r5): r = a * b */
void f_801DFDAC(Cpu *c)
{
    static unsigned long long n, bad;
    concat_guest(c, c->r[3], c->r[4], c->r[5], o_801DFDAC, "fn_801DFDAC", &n, &bad);
}

/* fn_801E08C0(m = r3): G = G * m, G being the matrix at 0x804B3290 (the same
 * multiply, inlined by the compiler: generated the same way, identical order). */
void f_801E08C0(Cpu *c)
{
    static unsigned long long n, bad;
    concat_guest(c, 0x804B3290u, c->r[3], 0x804B3290u, o_801E08C0, "fn_801E08C0", &n, &bad);
    c->r[4] = 0x804B3290u;
}

/*
 * memcpy (800055CC; dst = r3, src = r4, n = r5) copies one byte per loop, forward
 * when src >= dst and backward otherwise: a memmove. About 6% of the Vita's game
 * core during the intro movie. Done natively when both ranges are in main RAM
 * through the same mirror, leaving the registers as the loop does: r5 = 0 (CR0 eq,
 * XER[CA] set by the last decrement), r4 / r6 on the last byte copied, r0 that
 * byte. Anything else (locked cache, hardware, huge n) runs the original.
 */
void o_800055CC(Cpu *c);
void f_800055CC(Cpu *c)
{
    uint32_t dst = c->r[3], src = c->r[4], n = c->r[5];
    if (n - 1u >= 0x01000000u /* also n == 0 */ || ((dst ^ src) >> 30) || !PPC_IS_RAM(dst) || !PPC_IS_RAM(src) ||
        !PPC_IS_RAM(dst + n - 1u) || !PPC_IS_RAM(src + n - 1u) || ((dst + n - 1u) & PPC_RAM_MASK) < (dst & PPC_RAM_MASK) ||
        ((src + n - 1u) & PPC_RAM_MASK) < (src & PPC_RAM_MASK)) {
        o_800055CC(c);
        return;
    }
    uint8_t *d = ppc_mem + (dst & PPC_RAM_MASK), *s = ppc_mem + (src & PPC_RAM_MASK);
#ifndef __vita__
    if (check < 0) {
        const char *e = getenv("RRE_HLE_CHECK");
        check = e && *e == '1';
    }
    if (check) {
        static unsigned long long checked, bad;
        uint8_t *want = malloc(n);
        memcpy(want, s, n);
        uint32_t r0 = src >= dst ? want[n - 1] : want[0];
        uint32_t r4 = src >= dst ? src + n - 1u : src, r6 = src >= dst ? dst + n - 1u : dst;
        o_800055CC(c);
        checked++;
        if ((memcmp(d, want, n) || c->r[0] != r0 || c->r[4] != r4 || c->r[5] != 0 || c->r[6] != r6 ||
             c->xer_ca != 1) &&
            bad++ < 8)
            rre_log("hle-check: memcpy %08X <- %08X (%u bytes) differs\n", dst, src, n);
        if ((checked & (checked - 1)) == 0 && checked >= 1024)
            rre_log("hle-check: memcpy %llu calls checked, %llu mismatches\n", checked, bad);
        free(want);
        return;
    }
#endif
    memmove(d, s, n);
    if (src >= dst) {
        c->r[0] = d[n - 1];
        c->r[4] = src + n - 1u;
        c->r[6] = dst + n - 1u;
    } else {
        c->r[0] = d[0];
        c->r[4] = src;
        c->r[6] = dst;
    }
    c->r[5] = 0;
    c->xer_ca = 1;
    CR0(c, 0u);
}

/*
 * fn_801327A4, the loop at 80132860 (per-vertex reflection coordinates; about 12%
 * of the Vita's game core in races). For each source vertex v (r4, 12 bytes) it
 * writes to r24: p = M * v (M: the 4x4 column-major matrix at r1 + 0xB0), then
 * len = |p| when |p|^2 > f6 (else |p|^2 itself), p.z -= f2 * len, p *= f1.
 * Spliced in by the translator just before the loop starts (8013285C): this does
 * all vertices but the last in single precision and advances r3 / r4 / r24 to
 * match, so the translated loop runs the last one and leaves every register as
 * it would. Anything outside main RAM is left to the translated loop.
 */
static inline float ld_bef(const uint8_t *p)
{
    uint32_t w;
    memcpy(&w, p, 4);
    w = __builtin_bswap32(w);
    float f;
    memcpy(&f, &w, 4);
    return f;
}

static inline void st_bef(uint8_t *p, float f)
{
    uint32_t w;
    memcpy(&w, &f, 4);
    w = __builtin_bswap32(w);
    memcpy(p, &w, 4);
}

/*
 * fn_80190904: clips a polygon (r3 = vertices, 12 bytes each, r4 = count) against
 * the near plane z = -[r8 + 0x14], projects it, then clips the projected polygon
 * against x >= [r8+0x24], x <= [r8+0x28], y >= [r8+0x1C], y <= [r8+0x20]. The
 * stages go A -> B -> A -> B -> out (A = r5, B = r5 + (count + 5) * 12, out = r6);
 * the final count goes to [r7]; r3 = 1 when anything was clipped or fewer than two
 * vertices are left (count 0), else 0. About 17% of the Vita's game core in races:
 * for every vertex projected, the game saves the global matrix G (804B3290), sets
 * it to identity, makes G = P * identity (P at 804B3450, fn_801DFDAC), projects
 * with G (fn_801E1368) and restores G; G is identity at the start and the end.
 * Native: G = P * identity once, then the same operations in the same order on
 * the same memory, each rounded as the translated code rounds it (single
 * precision, the multiply-adds in double then single), so the results are the
 * same bits. RRE_HLE_CHECK=1 (PC) runs the original too and compares.
 */
static inline float fmadds(float a, float b, float cc) { return (float)((double)a * (double)b + (double)cc); }

static void project_801E1368(const float *m, uint32_t dst, uint32_t src)
{
    float x = (float)LDF32(src), y = (float)LDF32(src + 4u), z = (float)LDF32(src + 8u);
    float w = fmadds(m[11], z, fmadds(m[3], x, m[7] * y));
    float px = fmadds(m[8], z, fmadds(m[0], x, m[4] * y));
    float py = fmadds(m[9], z, fmadds(m[1], x, m[5] * y));
    float pz = fmadds(m[10], z, fmadds(m[2], x, m[6] * y));
    w = m[15] + w;
    px = m[12] + px;
    py = m[13] + py;
    pz = m[14] + pz;
    STF32(dst, (double)(px / w));
    STF32(dst + 4u, (double)(py / w));
    STF32(dst + 8u, (double)(pz / w));
}

/* One clip stage against axis `ax` (0 = x, 1 = y): a vertex is outside when
 * v[ax] < lim (below = 1) or v[ax] > lim (below = 0); crossings get v[ax] = lim
 * and the other two coordinates interpolated. Returns the output count. */
static int clip_stage(uint32_t in, int n, uint32_t out, int ax, uint32_t limp, int below, int *clipped)
{
    if (n <= 0)
        return 0;
    float lim = (float)LDF32(limp);
    float f = (float)LDF32(in + 4u * (uint32_t)ax);
    int out_cur = below ? f < lim : f > lim, k = 0;
    const int o1 = ax ? 0 : 1; /* the other coordinate stored first: x for the y stages, y for x */
    for (int j = 0; j < n; j++) {
        uint32_t cur = in + 12u * (uint32_t)j;
        if (!out_cur) {
            uint32_t d = out + 12u * (uint32_t)k++;
            STF32(d, LDF32(cur));
            STF32(d + 4u, LDF32(cur + 4u));
            STF32(d + 8u, LDF32(cur + 8u));
        }
        lim = (float)LDF32(limp);
        int nj = (j + 1) % n;
        uint32_t nx = in + 12u * (uint32_t)nj;
        float na = (float)LDF32(nx + 4u * (uint32_t)ax);
        int out_next = below ? na < lim : na > lim;
        if (out_next != out_cur) {
            uint32_t d = out + 12u * (uint32_t)k++;
            *clipped = 1;
            float ca = (float)LDF32(cur + 4u * (uint32_t)ax);
            float t = lim - ca;
            if (ax == 0)
                STF32(d, (double)lim);
            float den = na - ca;
            float c1 = (float)LDF32(cur + 4u * (uint32_t)o1);
            t = t / den;
            float v1 = fmadds(t, (float)LDF32(nx + 4u * (uint32_t)o1) - c1, c1);
            STF32(d + 4u * (uint32_t)o1, (double)v1);
            if (ax == 1)
                STF32(d + 4u, LDF32(limp));
            float c2 = (float)LDF32(cur + 8u);
            STF32(d + 8u, (double)fmadds(t, (float)LDF32(nx + 8u) - c2, c2));
        }
        out_cur = out_next;
    }
    return k;
}

static void clip_80190904(Cpu *c)
{
    uint32_t in = c->r[3], A = c->r[5], out = c->r[6], cntp = c->r[7], par = c->r[8];
    int n = (int32_t)c->r[4], clipped = 0;
    /* fn_801E0110: G = identity (the constants 1 and 0 from the small data area) */
    uint32_t G = 0x804B3290u;
    double one = LDF32(c->r[2] + 0xFFFFDD3Cu), zero = LDF32(c->r[2] + 0xFFFFDD38u);
    for (int i = 0; i < 16; i++)
        STF32(G + 4u * (uint32_t)i, (i % 5) ? zero : one);
    uint32_t B = A + (uint32_t)((n + 5) * 12);
    float m[16];
    int have_m = 0;
    int k = 0;
    if (n > 0) {
        float nz = -(float)LDF32(par + 0x14u);
        int in_cur = (float)LDF32(in + 8u) <= nz;
        for (int i = 0; i < n; i++) {
            uint32_t cur = in + 12u * (uint32_t)i;
            if (!have_m) {
                float p[16], id[16];
                for (int e = 0; e < 16; e++) {
                    p[e] = (float)LDF32(0x804B3450u + 4u * (uint32_t)e);
                    id[e] = (float)((e % 5) ? zero : one);
                }
                mtx44_concat(p, id, m);
                have_m = 1;
            }
            if (in_cur)
                project_801E1368(m, A + 12u * (uint32_t)k++, cur);
            nz = -(float)LDF32(par + 0x14u);
            uint32_t nx = in + 12u * (uint32_t)((i + 1) % n);
            float nzv = (float)LDF32(nx + 8u);
            int in_next = nzv <= nz;
            if (in_next != in_cur) {
                uint32_t d = A + 12u * (uint32_t)k;
                float cz = (float)LDF32(cur + 8u), cx = (float)LDF32(cur);
                float t = nz - cz, den = nzv - cz;
                t = t / den;
                STF32(d, (double)fmadds(t, (float)LDF32(nx) - cx, cx));
                float cy = (float)LDF32(cur + 4u);
                STF32(d + 4u, (double)fmadds(t, (float)LDF32(nx + 4u) - cy, cy));
                STF32(d + 8u, (double)-(float)LDF32(par + 0x14u));
                project_801E1368(m, d, d);
                clipped = 1;
                k++;
            }
            in_cur = in_next;
        }
    }
    int ok = k >= 2;
    if (ok)
        ok = (k = clip_stage(A, k, B, 0, par + 0x24u, 1, &clipped)) >= 2;
    if (ok)
        ok = (k = clip_stage(B, k, A, 0, par + 0x28u, 0, &clipped)) >= 2;
    if (ok)
        ok = (k = clip_stage(A, k, B, 1, par + 0x1Cu, 1, &clipped)) >= 2;
    if (ok)
        ok = (k = clip_stage(B, k, out, 1, par + 0x20u, 0, &clipped)) >= 2;
    WR32(cntp, ok ? (uint32_t)k : 0u);
    c->r[3] = ok ? (uint32_t)clipped : 1u;
}

void o_80190904(Cpu *c);
void f_80190904(Cpu *c)
{
#ifndef __vita__
    if (check < 0) {
        const char *e = getenv("RRE_HLE_CHECK");
        check = e && *e == '1';
    }
    if (check) {
        static unsigned long long checked, bad;
        int n = (int32_t)c->r[4];
        uint32_t A = c->r[5], out = c->r[6], cntp = c->r[7];
        uint32_t span = n > 0 && n < 4096 ? (uint32_t)(2 * n + 10) * 12u : 0;
        uint32_t osz = n > 0 && n < 4096 ? (uint32_t)(n + 6) * 12u : 0;
        Cpu save = *c;
        o_80190904(c);
        uint32_t r3 = c->r[3], cnt = RD32(cntp);
        uint8_t *bufs = malloc(span + osz + 64 + 1), *got = malloc(span + osz + 64 + 1);
        for (uint32_t i = 0; i < span; i++)
            bufs[i] = RD8(A + i);
        for (uint32_t i = 0; i < osz; i++)
            bufs[span + i] = RD8(out + i);
        for (uint32_t i = 0; i < 64; i++)
            bufs[span + osz + i] = RD8(0x804B3290u + i);
        Cpu n2 = save;
        clip_80190904(&n2);
        for (uint32_t i = 0; i < span; i++)
            got[i] = RD8(A + i);
        for (uint32_t i = 0; i < osz; i++)
            got[span + i] = RD8(out + i);
        for (uint32_t i = 0; i < 64; i++)
            got[span + osz + i] = RD8(0x804B3290u + i);
        checked++;
        static unsigned long long cut, gone;
        cut += r3 == 1 && cnt >= 2;
        gone += cnt == 0;
        /* the out buffer past the count and the scratch buffers past what was written
         * are the same memory, so they compare too */
        if ((n2.r[3] != r3 || RD32(cntp) != cnt || memcmp(bufs, got, span + osz + 64)) && bad++ < 8) {
            uint32_t at = 0;
            while (at < span + osz + 64 && bufs[at] == got[at])
                at++;
            rre_log("hle-check: fn_80190904 (%d vertices) differs: r3 %u/%u count %u/%u, first byte %u of %u\n", n,
                    n2.r[3], r3, RD32(cntp), cnt, at, span + osz + 64);
        }
        if ((checked & (checked - 1)) == 0 && checked >= 1024)
            rre_log("hle-check: fn_80190904 %llu calls checked (%llu clipped, %llu culled), %llu mismatches\n", checked,
                    cut, gone, bad);
        free(bufs);
        free(got);
        /* leave the original's state */
        WR32(cntp, cnt);
        return;
    }
#endif
    clip_80190904(c);
}

/*
 * fn_80190ED4 (object r3, buffers r4): the cars' shadow volumes, for one picture. For
 * each convex part of the car's shadow model it walks the outline seen from the light
 * (fn_801906D0), moves a copy of the outline along the light's direction, and emits
 * both outlines as fans and the sides between them as strips: 16-bit indices in the
 * display list ([r4+8]), corners in screen space in the vertex buffer ([r4+4]); the
 * sizes go to [r4+0x10] and [r4+0xC]. All of it was 5% of the Vita's game thread in
 * races, on top of the clipper's share: a side's four corners were projected for each
 * of the two sides they belong to, and went through all five clip stages even when
 * the car was well inside the picture, as it nearly always is.
 * Native: each corner is moved and projected once, with the sides of the screen it is
 * outside of; only polygons with a corner outside go through the clip stages. Every
 * value is computed with the same operations, rounded the same way, so the output is
 * the same bytes. Not written: the scratch buffer ([r4]) and the stack. Returns 0,
 * for the original to run instead, when something is not in main RAM or too large.
 * RRE_HLE_CHECK=1 (PC) runs the original too and compares.
 */
enum { SV_MAX = 128, SV_CLIP = 2048 };
typedef struct { float x, y, z; } SvVec;

static inline SvVec sv_ld(const uint8_t *p) { return (SvVec){ld_bef(p), ld_bef(p + 4), ld_bef(p + 8)}; }
static inline uint8_t *sv_st(uint8_t *p, SvVec v)
{
    st_bef(p, v.x), st_bef(p + 4, v.y), st_bef(p + 8, v.z);
    return p + 12;
}
static inline void sv_st16(uint8_t *p, uint32_t v) { p[0] = (uint8_t)(v >> 8), p[1] = (uint8_t)v; }
static inline uint32_t sv_ld32(const uint8_t *p)
{
    uint32_t w;
    memcpy(&w, p, 4);
    return __builtin_bswap32(w);
}

/* fn_801E1368: v * m, divided by w */
static inline SvVec sv_xform_exact(const float *m, SvVec v)
{
    float w = m[15] + fmadds(m[11], v.z, fmadds(m[3], v.x, m[7] * v.y));
    float x = m[12] + fmadds(m[8], v.z, fmadds(m[0], v.x, m[4] * v.y));
    float y = m[13] + fmadds(m[9], v.z, fmadds(m[1], v.x, m[5] * v.y));
    float z = m[14] + fmadds(m[10], v.z, fmadds(m[2], v.x, m[6] * v.y));
    return (SvVec){x / w, y / w, z / w};
}

/* The same in single precision, products and sums rounded apart, and one division: the
 * last bits differ from the game's. Only where a shadow's edge is on the screen depends
 * on it, and polygons that share a corner get it from the same call. With
 * RRE_HLE_CHECK=1 the exact one is used, and the two are compared. */
static inline SvVec sv_xform_fast(const float *m, SvVec v)
{
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    float32x4_t t = vmulq_n_f32(vld1q_f32(m + 4), v.y);
    t = vmlaq_n_f32(t, vld1q_f32(m), v.x);
    t = vmlaq_n_f32(t, vld1q_f32(m + 8), v.z);
    t = vaddq_f32(vld1q_f32(m + 12), t);
    const float x = vgetq_lane_f32(t, 0), y = vgetq_lane_f32(t, 1), z = vgetq_lane_f32(t, 2), w = vgetq_lane_f32(t, 3);
#else
    const float x = m[12] + (m[4] * v.y + m[0] * v.x + m[8] * v.z), y = m[13] + (m[5] * v.y + m[1] * v.x + m[9] * v.z);
    const float z = m[14] + (m[6] * v.y + m[2] * v.x + m[10] * v.z), w = m[15] + (m[7] * v.y + m[3] * v.x + m[11] * v.z);
#endif
    if (w == 1.0f)
        return (SvVec){x, y, z};
    const float i = 1.0f / w;
    return (SvVec){x * i, y * i, z * i};
}

static inline SvVec sv_xform(const float *m, SvVec v)
{
#ifndef __vita__
    if (check) {
        static unsigned long long n, far;
        static float worst;
        SvVec e = sv_xform_exact(m, v), f = sv_xform_fast(m, v);
        const float size = 1.0f + fabsf(e.x) + fabsf(e.y) + fabsf(e.z);
        const float d = (fabsf(e.x - f.x) + fabsf(e.y - f.y) + fabsf(e.z - f.z)) / size;
        worst = d > worst ? d : worst;
        far += !(d < 1e-4f);
        n++;
        if ((n & (n - 1)) == 0 && n >= 65536)
            rre_log("hle-check: shadow corners: %llu compared, %llu differ by more than 1/10000, at most %.2g\n", n, far, (double)worst);
        return e;
    }
#endif
    return sv_xform_fast(m, v);
}

/* the clip limits (see fn_80190904), P, and an outline: view space, screen space and
 * what each corner is outside of (bit 0 the near plane, 1-4 the stages in their order) */
typedef struct { float nz, x0, x1, y0, y1, p[16]; } SvClip;
typedef struct { SvVec v[SV_MAX], s[SV_MAX]; uint8_t out[SV_MAX]; } SvLine;

static inline void sv_corner(const SvClip *k, SvVec v, SvVec *s, uint8_t *out)
{
    *s = sv_xform(k->p, v);
    *out = (uint8_t)((v.z <= k->nz ? 0 : 1) | (s->x < k->x0) << 1 | (s->x > k->x1) << 2 | (s->y < k->y0) << 3 |
                     (s->y > k->y1) << 4);
}

/* fn_80190904 for a polygon with corners outside: returns the count (0: nothing left),
 * the corners in *res */
static int sv_clip(const SvClip *k, const SvVec *v, const SvVec *s, const uint8_t *out, int n, const SvVec **res)
{
    static SvVec buf[2][SV_CLIP];
    SvVec *d = buf[0];
    int c = 0;
    for (int i = 0; i < n; i++) {
        int j = i + 1 == n ? 0 : i + 1;
        if (!(out[i] & 1))
            d[c++] = s[i];
        if ((out[i] ^ out[j]) & 1) {
            float t = (k->nz - v[i].z) / (v[j].z - v[i].z);
            SvVec q = {fmadds(t, v[j].x - v[i].x, v[i].x), fmadds(t, v[j].y - v[i].y, v[i].y), k->nz};
            d[c++] = sv_xform(k->p, q);
        }
    }
    const float lim[4] = {k->x0, k->x1, k->y0, k->y1};
    for (int stage = 0, b = 0; stage < 4; stage++) {
        if (c < 2)
            return 0;
        const float *in = &buf[b][0].x, l = lim[stage];
        float *o = &buf[b ^ 1][0].x;
        const int ax = stage >> 1, o1 = ax ^ 1, above = stage & 1;
#define SV_OUT(q) (above ? (q)[ax] > l : (q)[ax] < l)
        int any = 0, m = 0;
        for (int i = 0; i < c && !any; i++)
            any = SV_OUT(in + 3 * i);
        if (!any)
            continue;
        if (c * 2 > SV_CLIP)
            return -1;
        int oc = SV_OUT(in);
        for (int i = 0; i < c; i++) {
            const float *q = in + 3 * i, *r = i + 1 == c ? in : q + 3;
            if (!oc) {
                memcpy(o + 3 * m, q, 12);
                m++;
            }
            int on = SV_OUT(r);
            if (on != oc) {
                float t = (l - q[ax]) / (r[ax] - q[ax]), *e = o + 3 * m++;
                e[ax] = l;
                e[o1] = fmadds(t, r[o1] - q[o1], q[o1]);
                e[2] = fmadds(t, r[2] - q[2], q[2]);
            }
            oc = on;
        }
#undef SV_OUT
        c = m, b ^= 1, d = buf[b];
    }
    *res = d;
    return c < 2 ? 0 : c;
}

/* fn_801906D0: the outline of a convex part seen along `dir`. An edge (0x40 bytes) has
 * the normals of the two faces it joins (0, 0x10), its two ends (0x20, 0x30) and the
 * edges that meet it at either end (7 bytes from 0xC / 0x1C and from 0x2C / 0x3C:
 * index in the low bits, bit 7 which way round). Returns the corner count, -1 for
 * data this doesn't handle. */
static inline float sv_dot(SvVec d, const uint8_t *n)
{
    return fmadds(d.z, ld_bef(n + 8), fmadds(d.x, ld_bef(n), d.y * ld_bef(n + 4)));
}

static int sv_outline(const uint8_t *edges, uint32_t count, SvVec dir, float zero, SvVec *v)
{
    uint32_t first = 0;
    int back = 0, n = 0;
    for (;; first++) {
        if (first == count)
            return 0;
        const uint8_t *e = edges + 64u * first;
        int a = sv_dot(dir, e) < zero;
        back = sv_dot(dir, e + 0x10) < zero;
        if (a != back) {
            v[n++] = sv_ld(e + (a ? 0x20 : 0x30));
            break;
        }
    }
    for (uint32_t cur = first;;) {
        const uint8_t *e = edges + 64u * cur;
        uint8_t near[8];
        if (n < SV_MAX)
            v[n] = sv_ld(e + (back ? 0x20 : 0x30));
        memcpy(near, e + (back ? 0x0C : 0x2C), 4);
        memcpy(near + 4, e + (back ? 0x1C : 0x3C), 4);
        int i = 0;
        for (; i < 7; i++) {
            if (near[i] == 0xFF)
                return n;
            cur = near[i] & 0x7Fu;
            if (cur == first)
                return n;
            if (cur >= count)
                return -1;
            const uint8_t *q = edges + 64u * cur;
            if (sv_dot(dir, q) * sv_dot(dir, q + 0x10) < zero) {
                back = near[i] & 0x80;
                break;
            }
        }
        if (i == 7 || (uint32_t)++n >= count)
            return n;
    }
}

static uint8_t *sv_fan(uint8_t *dl, uint32_t *index, int n)
{
    dl[0] = 0xA0;
    sv_st16(dl + 1, (uint32_t)n);
    dl += 3;
    for (int i = 0; i < n; i++, dl += 2)
        sv_st16(dl, (*index)++);
    return dl;
}

static int shadow_volumes(Cpu *c)
{
    static SvLine a, b;
    uint32_t buf = c->r[4], obj = RD32(c->r[3] + 0x7Cu);
    uint32_t vtx = RD32(buf + 4u), list = RD32(buf + 8u);
    int lod = (int32_t)RD32(obj + 0x50u);
    uint32_t model = RD32(RD32(obj) + 4u * (uint32_t)lod), part = model + 0x20u;
    if (!span_in_ram(vtx, 0x40000u) || !span_in_ram(list, 0x20000u))
        return 0;
    uint8_t *vp = ppc_mem + (vtx & PPC_RAM_MASK), *const vp0 = vp;
    uint8_t *dl = ppc_mem + (list & PPC_RAM_MASK), *const dl0 = dl;
    float zero = (float)LDF32(c->r[2] + 0xFFFFC870u);
    SvClip k = {-(float)LDF32(buf + 0x14u), (float)LDF32(buf + 0x24u), (float)LDF32(buf + 0x28u),
                (float)LDF32(buf + 0x1Cu),  (float)LDF32(buf + 0x20u), {0}};
    float view[16], proj[16], id[16];
    for (uint32_t i = 0; i < 16; i++) {
        view[i] = (float)LDF32(0x804B3490u + 4u * i);
        proj[i] = (float)LDF32(0x804B3450u + 4u * i);
        id[i] = (i % 5) ? 0.0f : 1.0f;
    }
    mtx44_concat(proj, id, k.p); /* as the clipper does */
    uint32_t index = 0, parts = RD8(model + 6u);
    for (uint32_t pn = 0; pn < parts; pn++) {
        uint32_t edges = RD32(part), epos = part + 0x10u;
        part = epos + 64u * edges;
        if (edges > SV_MAX - 1 || !span_in_ram(epos, 64u * edges + 1u))
            return 0;
        uint32_t dirp, movep, mtxp;
        if (lod > 1 || pn > 3)
            dirp = obj + 0x60u, movep = obj + 0x70u, mtxp = obj + 0x10u;
        else
            dirp = obj + 0x80u + 16u * pn, movep = obj + 0xC0u + 16u * pn, mtxp = RD32(obj + 8u) + 0x140u + 64u * (pn + 5u);
        if (!span_in_ram(dirp, 12) || !span_in_ram(movep, 12) || !span_in_ram(mtxp, 64))
            return 0;
        SvVec dir = sv_ld(ppc_mem + (dirp & PPC_RAM_MASK)), move = sv_ld(ppc_mem + (movep & PPC_RAM_MASK));
        int n = sv_outline(ppc_mem + (epos & PPC_RAM_MASK), edges, dir, zero, a.v);
        if (n < 0)
            return 0;
        if (n < 3)
            continue;
        float mm[16], g[16];
        for (uint32_t i = 0; i < 16; i++)
            mm[i] = ld_bef(ppc_mem + (mtxp & PPC_RAM_MASK) + 4u * i);
        mtx44_concat(view, mm, g);
#ifndef __vita__
        if (check) /* the original's matrix comes from the original multiply then (concat_guest) */
            for (int i = 0; i < 16; i++) {
                const float *q = mm + (i & ~3), *r = view + (i & 3);
                g[i] = fmadds(r[12], q[3], fmadds(r[8], q[2], fmadds(r[0], q[0], r[4] * q[1])));
            }
#endif
        uint8_t alla = 0, allb = 0;
        for (int i = 0; i < n; i++) { /* b runs the other way round */
            SvVec v = a.v[i], w = {v.x + move.x, v.y + move.y, v.z + move.z};
            int j = n - 1 - i;
            a.v[i] = sv_xform(g, v);
            b.v[j] = sv_xform(g, w);
            sv_corner(&k, a.v[i], &a.s[i], &a.out[i]);
            sv_corner(&k, b.v[j], &b.s[j], &b.out[j]);
            alla |= a.out[i], allb |= b.out[j];
        }
        if ((size_t)(vp - vp0) + 12u * 6u * (size_t)n * 5u > 0x40000u || (size_t)(dl - dl0) + 4096u * 4u > 0x20000u)
            return 0;
        for (int cap = 0; cap < 2; cap++) {
            const SvLine *l = cap ? &b : &a;
            const SvVec *r = l->s;
            int m = n;
            if (cap ? allb : alla)
                m = sv_clip(&k, l->v, l->s, l->out, n, &r);
            if (m < 0)
                return 0;
            if (m > 2) {
                dl = sv_fan(dl, &index, m);
                for (int i = 0; i < m; i++)
                    vp = sv_st(vp, r[i]);
            }
        }
        uint8_t *strip = NULL;
        uint32_t in_strip = 0;
        for (int i = 0; i < n; i++) {
            int j = i + 1 == n ? 0 : i + 1, bi = n - 1 - i, bj = n - 1 - j;
            if (a.out[i] | a.out[j] | b.out[bi] | b.out[bj]) {
                const SvVec v[4] = {a.v[i], b.v[bi], b.v[bj], a.v[j]}, s[4] = {a.s[i], b.s[bi], b.s[bj], a.s[j]};
                const uint8_t out[4] = {a.out[i], b.out[bi], b.out[bj], a.out[j]};
                const SvVec *r;
                int m = sv_clip(&k, v, s, out, 4, &r);
                if (m < 0)
                    return 0;
                if (strip) {
                    strip[0] = 0x98, sv_st16(strip + 1, in_strip);
                    strip = NULL, in_strip = 0;
                }
                if (m > 2) {
                    dl = sv_fan(dl, &index, m);
                    for (int q = 0; q < m; q++)
                        vp = sv_st(vp, r[q]);
                }
                continue;
            }
            if (!strip) {
                strip = dl, in_strip = 2;
                vp = sv_st(sv_st(vp, a.s[i]), b.s[bi]);
                sv_st16(dl + 3, index++);
                sv_st16(dl + 5, index++);
                dl += 7;
            }
            in_strip += 2;
            vp = sv_st(sv_st(vp, a.s[j]), b.s[bj]);
            sv_st16(dl, index++);
            sv_st16(dl + 2, index++);
            dl += 4;
        }
        if (strip)
            strip[0] = 0x98, sv_st16(strip + 1, in_strip);
    }
    WR32(buf + 0x10u, (uint32_t)(dl - dl0));
    WR32(buf + 0xCu, (uint32_t)(vp - vp0));
    c->r[3] = 1;
    return 1;
}

void o_80190ED4(Cpu *c);
void f_80190ED4(Cpu *c)
{
#ifndef __vita__
    if (check < 0) {
        const char *e = getenv("RRE_HLE_CHECK");
        check = e && *e == '1';
    }
    if (check) {
        static unsigned long long checked, bad, fell, bytes;
        Cpu n = *c;
        uint32_t buf = c->r[4], vtx = RD32(buf + 4u), list = RD32(buf + 8u);
        o_80190ED4(c);
        uint32_t vn = RD32(buf + 0xCu), ln = RD32(buf + 0x10u);
        uint8_t *want = malloc((size_t)vn + ln + 1), *pv = ppc_mem + (vtx & PPC_RAM_MASK), *pl = ppc_mem + (list & PPC_RAM_MASK);
        memcpy(want, pv, vn), memcpy(want + vn, pl, ln);
        memset(pv, 0xEE, vn), memset(pl, 0xEE, ln);
        int done = shadow_volumes(&n);
        checked++, fell += !done, bytes += vn + ln;
        if (done && (RD32(buf + 0xCu) != vn || RD32(buf + 0x10u) != ln || memcmp(pv, want, vn) || memcmp(pl, want + vn, ln)) &&
            bad++ < 8) {
            uint32_t at = 0;
            while (at < vn && pv[at] == want[at])
                at++;
            rre_log("hle-check: fn_80190ED4 differs: vertices %u/%u bytes (first at %u), list %u/%u\n", RD32(buf + 0xCu), vn,
                    at, RD32(buf + 0x10u), ln);
        }
        memcpy(pv, want, vn), memcpy(pl, want + vn, ln); /* leave the original's */
        WR32(buf + 0xCu, vn), WR32(buf + 0x10u, ln);
        if ((checked & (checked - 1)) == 0 && checked >= 256)
            rre_log("hle-check: fn_80190ED4 %llu calls checked (%llu bytes, %llu left to the original), %llu mismatches\n",
                    checked, bytes, fell, bad);
        free(want);
        return;
    }
#endif
    if (!shadow_volumes(c))
        o_80190ED4(c);
}

/*
 * fn_801327A4 (a model's parts), the top of its loop over the parts (80132E44): r30 the
 * part's number, r29 how many, r31 the part (0x80 bytes), r27 the mode. A race
 * picture goes through some 650 parts and most are outside the view: this steps over
 * them (hidden: flag 0x02000000 at 0x10; or, except in mode 2, the bounding sphere,
 * centre at 0 and radius at 0xC, beyond a plane) with the tests the loop makes, which
 * then finds the next part to draw or the end. View matrix at r1 + 0xB0, the four side
 * planes in the columns at r1 + 0x70, near and far limits at r13 - 0x6174 and - 0x6178.
 * RRE_HLE_CHECK=1 (PC): steps over nothing, and compares with what the loop does; a
 * part it draws leaves a size at r1 + 0x18.
 */
typedef struct { float m[16], lim0, lim1; } PartView; /* the planes (m[4e + 2]: depth's), near and far */

static void part_view(PartView *w, const Cpu *c, const uint8_t *pm)
{
    for (int e = 0; e < 16; e++)
        w->m[e] = ld_bef(pm + 4 * e);
    w->lim0 = (float)LDF32(c->r[13] + 0xFFFF9E8Cu), w->lim1 = (float)LDF32(c->r[13] + 0xFFFF9E88u);
}

/* the next part from i on that is to be drawn, or n (p0: part 0); z: depth's row, 0x48 on */
static uint32_t next_part(const PartView *w, const float z[4], const uint8_t *p, uint32_t i, uint32_t n)
{
    static const uint8_t order[4] = {0, 2, 1, 3};
    for (p += 0x80u * i; i < n; i++, p += 0x80) {
        if (sv_ld32(p + 0x10) & 0x2000000u)
            continue;
        __builtin_prefetch(p + 0x200); /* four parts on */
        const float px = ld_bef(p), py = ld_bef(p + 4), pz = ld_bef(p + 8), r = ld_bef(p + 0xC);
        const float d = z[3] + fmadds(z[2], pz, fmadds(z[0], px, z[1] * py));
        if (d - r >= w->lim0 || d + r <= w->lim1)
            continue;
        int e = 0;
        for (; e < 4; e++) {
            const float *q = w->m + order[e];
            if (q[12] + fmadds(q[8], pz, fmadds(q[0], px, q[4] * py)) >= r)
                break;
        }
        if (e == 4) { /* to be drawn: what is read next */
            uint32_t mat = sv_ld32(p + 0x20);
            __builtin_prefetch(p + 0x40);
            __builtin_prefetch(p + 0x60);
            if (span_in_ram(mat, 0x20u))
                __builtin_prefetch(ppc_mem + (mat & PPC_RAM_MASK));
            break;
        }
    }
    return i;
}

static void skip_hidden_parts(Cpu *c)
{
    uint32_t i = c->r[30], n = c->r[29], part = c->r[31], sp = c->r[1] + 0x70u;
    if (i >= n || n > 4096u || !span_in_ram(part, 0x80u * (n - i)) || !span_in_ram(sp, 0x80u))
        return;
    const uint8_t *p = ppc_mem + (part & PPC_RAM_MASK), *pm = ppc_mem + (sp & PPC_RAM_MASK);
    uint32_t k = 0;
    if (c->r[27] == 2u) {
        while (i + k < n && (sv_ld32(p + 0x80u * k + 0x10) & 0x2000000u))
            k++;
    } else {
        PartView w;
        part_view(&w, c, pm);
        const float z[4] = {ld_bef(pm + 0x48), ld_bef(pm + 0x58), ld_bef(pm + 0x68), ld_bef(pm + 0x78)};
        k = next_part(&w, z, p, 0, n - i);
    }
    c->r[31] = part + 0x80u * k;
    c->r[30] = i + k;
}

void rec_splice_80132E44(Cpu *c)
{
#ifndef __vita__
    if (check < 0) {
        const char *e = getenv("RRE_HLE_CHECK");
        check = e && *e == '1';
    }
    if (check) {
        static unsigned long long checked, drawn, bad;
        static uint32_t part;
        static int skipped;
        const uint32_t mark = 0xDEADBEEFu, at = c->r[1] + 0x18u;
        if (c->r[30] && c->r[31] == part + 0x80u) {
            int drew = RD32(at) != mark;
            checked++, drawn += (unsigned)drew;
            if (drew == skipped && bad++ < 8)
                rre_log("hle-check: fn_801327A4 part %08X (mode %u): native %s, original %s\n", part, c->r[27],
                        skipped ? "skips" : "draws", drew ? "draws" : "skips");
            if ((checked & (checked - 1)) == 0 && checked >= 1024)
                rre_log("hle-check: fn_801327A4 %llu parts checked (%llu drawn), %llu mismatches\n", checked, drawn, bad);
        }
        Cpu t = *c;
        skip_hidden_parts(&t);
        part = c->r[31], skipped = t.r[30] != c->r[30];
        WR32(at, mark);
        return;
    }
#endif
    skip_hidden_parts(c);
}

/*
 * Particles (smoke, dust, sparks, lights). fn_801EF108 (positions already on the
 * screen) and fn_801EFA1C (in the world) write a group's vertices into the display
 * list: 0x30 bytes each in the game (position; colour, 4 floats at 0x10; texture
 * coordinates at 0x20) become 24 in the list, and their depths are added up for the
 * sorting. The game moves the write pointer in memory for every value, and calls
 * fn_801EDB08 for the colour, which calls __cvt_fp2unsigned four times: 9% of the
 * Vita's game thread in a crowded race (run88), 4% elsewhere. Spliced in before the
 * jump to each loop's test, this writes all vertices but the last; the translated
 * loop writes that one and leaves every register as it would. The sums are made in
 * the game's order and rounding. RRE_HLE_CHECK=1 (PC): compares with what the loop
 * wrote, when the list is padded right after it (fn_801FB7E8).
 */
#define LIST_CURSOR(c) (RD32((c)->r[13] + 0xFFFFA038u) + 8u) /* where the list's write pointer is */
#define PART_IN  0x30u
#define PART_OUT 24u

static inline void colour_bytes(uint8_t *out, const uint8_t *in)
{
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    float32x4_t v = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(in)));
    uint16x4_t h = vqmovn_u32(vcvtq_u32_f32(vmulq_n_f32(v, 255.0f)));
    uint32_t w = vget_lane_u32(vreinterpret_u32_u8(vqmovn_u16(vcombine_u16(h, h))), 0);
    memcpy(out, &w, 4);
#else
    for (int i = 0; i < 4; i++) {
        float v = 255.0f * ld_bef(in + 4 * i);
        out[i] = v < 0.0f ? 0 : v < 255.0f ? (uint8_t)v : 255;
    }
#endif
}

static void particle_vertices(Cpu *c, int world, uint32_t count)
{
    uint32_t src = c->r[29], cur = LIST_CURSOR(c), dst = RD32(cur);
    if (c->r[28] != 0 || !count || count > 0xFFFFu || !span_in_ram(src, PART_IN * count) || !span_in_ram(dst, PART_OUT * count))
        return;
    const uint8_t *in = ppc_mem + (src & PPC_RAM_MASK);
    uint8_t *out = ppc_mem + (dst & PPC_RAM_MASK), plain[4];
    const uint32_t mat = 0x804B3290u; /* the current matrix, by columns */
    const float m2 = (float)LDF32(mat + 0x08u), m6 = (float)LDF32(mat + 0x18u), m10 = (float)LDF32(mat + 0x28u),
                m14 = (float)LDF32(mat + 0x38u);
    const float za = (float)LDF32(c->r[13] + 0xFFFF9F54u), zb = (float)LDF32(c->r[13] + 0xFFFF9F50u);
    const float su = (float)c->f[30].d, sv = (float)c->f[29].d;
    const int coloured = c->r[30] != 0;
    float sum = (float)c->f[31].d;
    memcpy(plain, ppc_mem + ((c->r[1] + 0x2Cu) & PPC_RAM_MASK), 4); /* without colours: what the stack holds */
    for (uint32_t i = 0; i < count; i++, in += PART_IN, out += PART_OUT) {
        const float z = ld_bef(in + 8);
        memcpy(out, in, 8);
        if (world) {
            memcpy(out + 8, in + 8, 4);
            sum += -(m14 + fmadds(m10, z, fmadds(m2, ld_bef(in), m6 * ld_bef(in + 4))));
        } else {
            st_bef(out + 8, z == 0.0f ? 0.0f : za - zb / z);
            sum += z;
        }
        if (coloured)
            colour_bytes(out + 12, in + 0x10);
        else
            memcpy(out + 12, plain, 4);
        st_bef(out + 16, ld_bef(in + 0x20) * su);
        st_bef(out + 20, ld_bef(in + 0x24) * sv);
    }
    c->f[31].d = sum;
    c->r[28] = count;
    c->r[29] = src + PART_IN * count;
    WR32(cur, dst + PART_OUT * count);
}

#ifndef __vita__
static struct {
    uint8_t *want;
    uint32_t at, len;
    double sum;
    int on, world;
} part_ck;

static int particles_check(Cpu *c, int world)
{
    if (check < 0) {
        const char *e = getenv("RRE_HLE_CHECK");
        check = e && *e == '1';
    }
    if (!check)
        return 0;
    uint32_t n = c->r[26], cur = LIST_CURSOR(c), at = RD32(cur), len = PART_OUT * n;
    if (!n || n > 0xFFFFu || !span_in_ram(at, len))
        return 1;
    uint8_t *p = ppc_mem + (at & PPC_RAM_MASK), *was = malloc(len);
    Cpu t = *c;
    memcpy(was, p, len);
    particle_vertices(&t, world, n);
    free(part_ck.want);
    memcpy(part_ck.want = malloc(len), p, len);
    memcpy(p, was, len);
    free(was);
    part_ck.at = at, part_ck.len = len, part_ck.sum = t.f[31].d, part_ck.world = world;
    part_ck.on = RD32(cur) == at + len && t.r[29] == c->r[29] + PART_IN * n;
    WR32(cur, at);
    return 1;
}
static void particles_verify(Cpu *c)
{
    static unsigned long long groups[2], verts[2], bad[2];
    int w = part_ck.world;
    part_ck.on = 0;
    groups[w]++, verts[w] += part_ck.len / PART_OUT;
    if (RD32(LIST_CURSOR(c)) != part_ck.at + part_ck.len || c->f[31].d != part_ck.sum ||
        memcmp(ppc_mem + (part_ck.at & PPC_RAM_MASK), part_ck.want, part_ck.len))
        bad[w]++;
    if ((groups[w] & (groups[w] - 1)) == 0 && groups[w] >= 256)
        rre_log("hle-check: particles %s %llu groups checked (%llu vertices), %llu mismatches\n", w ? "801EFA1C" : "801EF108",
                groups[w], verts[w], bad[w]);
}
#endif

void rec_splice_801EF2F4(Cpu *c)
{
#ifndef __vita__
    if (particles_check(c, 0))
        return;
#endif
    particle_vertices(c, 0, c->r[26] - 1u);
}
void rec_splice_801EFC2C(Cpu *c)
{
#ifndef __vita__
    if (particles_check(c, 1))
        return;
#endif
    particle_vertices(c, 1, c->r[26] - 1u);
}

/*
 * fn_801FB7E8: pads the display list being built (its write pointer at +8 of the
 * structure at r13 - 0x5FC8) with zeros to a multiple of 32 bytes. The game does it a
 * byte at a time, through the pointer in memory, three times for each part it draws.
 */
void f_801FB7E8(Cpu *c)
{
#ifndef __vita__
    if (part_ck.on)
        particles_verify(c);
#endif
    uint32_t wp = RD32(c->r[13] + 0xFFFFA038u) + 8u, at = RD32(wp), n = (0u - at) & 31u;
    if (!n)
        return;
    memset(PPC_PTR(at), 0, n); /* never crosses a page */
    WR32(wp, at + n);
}

void rec_splice_8013285C(Cpu *c)
{
    uint32_t count = RD16(c->r[31] + 0x64u);
    if (c->r[3] != 0 || count < 2)
        return;
    uint32_t n = count - 1u, src = c->r[4], dst = c->r[24], mat = c->r[1] + 0xB0u;
    if (!span_in_ram(src, 12u * n) || !span_in_ram(dst, 12u * n) || !span_in_ram(mat, 64u))
        return;
    float m[16];
    const uint8_t *pm = ppc_mem + (mat & PPC_RAM_MASK);
    for (int i = 0; i < 16; i++)
        m[i] = ld_bef(pm + 4 * i);
    const float thr = (float)c->f[6].d, k = (float)c->f[2].d, s = (float)c->f[1].d;
    const uint8_t *ps = ppc_mem + (src & PPC_RAM_MASK);
    uint8_t *pd = ppc_mem + (dst & PPC_RAM_MASK);
    for (uint32_t v = 0; v < n; v++, ps += 12, pd += 12) {
        float x = ld_bef(ps), y = ld_bef(ps + 4), z = ld_bef(ps + 8);
        float px = m[0] * x + m[4] * y + m[8] * z + m[12];
        float py = m[1] * x + m[5] * y + m[9] * z + m[13];
        float pz = m[2] * x + m[6] * y + m[10] * z + m[14];
        float len = pz * pz + (px * px + py * py);
        if (len > thr)
            len = sqrtf(len);
        pz -= k * len;
        st_bef(pd, px * s);
        st_bef(pd + 4, py * s);
        st_bef(pd + 8, pz * s);
    }
    c->r[3] = n;
    c->r[4] = src + 12u * n;
    c->r[24] = dst + 12u * n;
}

/*
 * __cvt_fp2unsigned (fn_802918CC): f1 (a double) to an unsigned int in r3, as the
 * compiler's runtime does it: 0 below its first constant, 0xFFFFFFFF from its
 * second (2^32) up, else fctiwz of f1, or of f1 - 2^31 plus 0x80000000. Called from
 * a dozen places in the game's maths, it was 2% of the Vita's game thread in races,
 * most of that the call and the profiler's bookkeeping around six instructions.
 * This does what the translated function does, step for step: the same constants
 * (read from the game's data), compares (cr6, cr7), registers (r3, r4, f0, f2-f4)
 * and the two words it leaves below the stack pointer. RRE_HLE_CHECK=1 (PC) runs
 * the original too and compares.
 */
void o_802918CC(Cpu *c);
static void cvt_fp2unsigned(Cpu *c)
{
    uint32_t sp = c->r[1] - 0x10u;
    WR32S(sp, c->r[1]);
    uint32_t r4 = 0x8030D030u, r3 = 0;
    double f1 = c->f[1].d, f2 = c->f[2].d;
    double f0 = U2F(RD64(r4)), f3 = U2F(RD64(r4 + 8u)), f4 = U2F(RD64(r4 + 16u));
    FCMP(c, 6, f1, f3);
    if (!(f1 < f0)) {
        r3 = 0xFFFFFFFFu;
        if (CRBIT(c, 24)) {
            FCMP(c, 7, f1, f4);
            int below = CRBIT(c, 28);
            f2 = below ? f1 : f1 - f4;
            f2 = U2F(0xFFF8000000000000ull | (uint32_t)FCTIW(f2, 1));
            WR64S(sp + 8u, F2U(f2));
            r3 = RD32S(sp + 0xCu);
            if (!below)
                r3 += 0x80000000u;
        }
    }
    c->r[3] = r3, c->r[4] = r4;
    c->f[0].d = f0, c->f[2].d = f2, c->f[3].d = f3, c->f[4].d = f4;
}
void f_802918CC(Cpu *c)
{
#ifndef __vita__
    if (check < 0) {
        const char *e = getenv("RRE_HLE_CHECK");
        check = e && *e == '1';
    }
    if (check) {
        static unsigned long long checked, bad;
        Cpu n = *c;
        uint32_t sp = c->r[1] - 0x10u;
        cvt_fp2unsigned(&n);
        uint32_t w0 = RD32(sp), w2 = RD32(sp + 8u), w3 = RD32(sp + 0xCu);
        o_802918CC(c);
        checked++;
        if ((n.r[3] != c->r[3] || n.r[4] != c->r[4] || F2U(n.f[0].d) != F2U(c->f[0].d) ||
             F2U(n.f[2].d) != F2U(c->f[2].d) || F2U(n.f[3].d) != F2U(c->f[3].d) || F2U(n.f[4].d) != F2U(c->f[4].d) ||
             memcmp(n.cr, c->cr, sizeof n.cr) || w0 != RD32(sp) || w2 != RD32(sp + 8u) || w3 != RD32(sp + 0xCu)) &&
            bad++ < 8)
            rre_log("hle-check: __cvt_fp2unsigned(%g) differs: r3 %08X/%08X\n", c->f[1].d, n.r[3], c->r[3]);
        if ((checked & (checked - 1)) == 0 && checked >= 1024)
            rre_log("hle-check: __cvt_fp2unsigned %llu calls checked, %llu mismatches\n", checked, bad);
        return;
    }
#endif
    cvt_fp2unsigned(c);
}

/*
 * Leaf routines the race's physics calls hundreds of times a pass. The physics must
 * stay exactly as it was (the demos replay recorded driving), so these do the same
 * operations with the same rounding: single precision, multiply-adds in double then
 * rounded once. What they save is the translated code's memory traffic. RRE_HLE_CHECK=1
 * (PC) runs the originals too and compares every bit written.
 *
 * fn_80194F60 / fn_80194DFC are the game's cosine and sine: polynomials in x^2, for an
 * angle folded into the half turn around 0.
 */
static struct { float half, a, b, c[6], s[6]; } sc; /* constants at r2 - 0x3658 ... */
static void sincos_init(Cpu *c)
{
    uint32_t r2 = c->r[2];
#define K(off) (float)LDF32(r2 + 0xFFFF0000u + (off))
    sc.a = K(0xC988u), sc.b = K(0xC98Cu);
    sc.c[0] = K(0xC9BCu), sc.c[1] = K(0xC9B8u), sc.c[2] = K(0xC9B4u);
    sc.c[3] = K(0xC9B0u), sc.c[4] = K(0xC9ACu), sc.c[5] = K(0xC984u);
    sc.s[0] = K(0xC9A4u), sc.s[1] = K(0xC9A0u), sc.s[2] = K(0xC99Cu);
    sc.s[3] = K(0xC998u), sc.s[4] = K(0xC994u), sc.s[5] = K(0xC990u); /* s[5] ends both */
    sc.half = K(0xC9A8u);
#undef K
}

/* both at once: they share the folding and x^2 */
static inline void game_sincos(float x, float *sn, float *cs)
{
    float a = x < 0.0f ? -x : x; /* the constant at r2 - 0x3690 is 0 */
    int far = a > sc.half;
    float t = far ? (sc.a - a) - sc.b : a;
    float q = t * t;
    float c = fmadds(sc.c[0], q, sc.c[1]), s = fmadds(sc.s[0], q, sc.s[1]);
    c = fmadds(c, q, sc.c[2]), s = fmadds(s, q, sc.s[2]);
    c = fmadds(q, c, sc.c[3]), s = fmadds(q, s, sc.s[3]);
    c = fmadds(q, c, sc.c[4]), s = fmadds(q, s, sc.s[4]);
    c = fmadds(q, c, sc.c[5]), s = fmadds(q, s, sc.s[5]);
    c = fmadds(q, c, sc.s[5]);
    s = t * s;
    *cs = far ? -c : c;
    *sn = x < 0.0f ? -s : s;
}

/* fn_8000C738(m = r3, a = r4): a rotation (three rows of a 4x4 matrix; its other
 * elements are left alone) from three angles at a and their order at a + 0xC. The
 * order's axes come from the table at 802C90C0, three signed bytes each; odd orders
 * negate the angles. Returns m. */
static int rotation_8000C738(Cpu *c)
{
    uint32_t mp = c->r[3], ap = c->r[4];
    if (!span_in_ram(mp, 0x40u) || !span_in_ram(ap, 0x10u))
        return 0;
    const uint8_t *a = ppc_mem + (ap & PPC_RAM_MASK);
    uint8_t *m = ppc_mem + (mp & PPC_RAM_MASK);
    uint32_t order = sv_ld32(a + 0xC);
    if (order > 11u)
        return 0;
    uint32_t tab = 0x802C90C0u + 3u * order;
    uint32_t i = RD8(tab), j = RD8(tab + 1u), k = RD8(tab + 2u);
    if (i > 2u || j > 2u || k > 2u)
        return 0;
    float x = ld_bef(a + 4 * i), y = ld_bef(a + 4 * j), z = ld_bef(a + 4 * k);
    if (order & 1u)
        x = -x, y = -y, z = -z;
    float sx, cx, sy, cy, sz, cz;
    game_sincos(x, &sx, &cx), game_sincos(y, &sy, &cy), game_sincos(z, &sz, &cz);
    float cs = cx * sz, sc_ = sx * cz, cc = cx * cz, ss = sx * sz;
#define EL(r, q) (m + 16 * (r) + 4 * (q))
    st_bef(EL(i, i), cy * cz);
    st_bef(EL(j, i), (float)((double)sy * (double)sc_ - (double)cs));
    st_bef(EL(k, i), fmadds(sy, cc, ss));
    st_bef(EL(i, j), cy * sz);
    st_bef(EL(j, j), fmadds(sy, ss, cc));
    st_bef(EL(k, j), (float)((double)sy * (double)cs - (double)sc_));
    st_bef(EL(i, k), -sy);
    st_bef(EL(j, k), cy * sx);
    st_bef(EL(k, k), cy * cx);
#undef EL
    return 1;
}

/* fn_80195CC4(angle *r3, x *r4, y *r5): turns (x, y) by the angle */
static int rotate_80195CC4(Cpu *c)
{
    uint32_t ap = c->r[3], xp = c->r[4], yp = c->r[5];
    if (!span_in_ram(ap, 4u) || !span_in_ram(xp, 4u) || !span_in_ram(yp, 4u))
        return 0;
    uint8_t *px = ppc_mem + (xp & PPC_RAM_MASK), *py = ppc_mem + (yp & PPC_RAM_MASK);
    float s, k;
    game_sincos(ld_bef(ppc_mem + (ap & PPC_RAM_MASK)), &s, &k);
    float y = ld_bef(py), x = ld_bef(px), ys = y * s, yk = y * k;
    st_bef(px, (float)((double)x * (double)k - (double)ys));
    st_bef(py, fmadds(x, s, yk));
    return 1;
}

/* fn_8000C348(r = r3, a = r4, b = r5): r = a * b for 4x4 matrices whose last row is
 * 0 0 0 1; r may be a or b. The original leaves the last row's elements of r as it finds
 * them on its stack, never written: it copies whatever was there. Nothing can depend
 * on those, but they are kept the same too. */
static int concat_8000C348(Cpu *c)
{
    uint32_t rp = c->r[3], ap = c->r[4], bp = c->r[5], sp = c->r[1] - 0x48u;
    if (!span_in_ram(rp, 64u) || !span_in_ram(ap, 64u) || !span_in_ram(bp, 64u) || !span_in_ram(sp, 64u))
        return 0;
    const uint8_t *pa = ppc_mem + (ap & PPC_RAM_MASK), *pb = ppc_mem + (bp & PPC_RAM_MASK);
    uint8_t *t = ppc_mem + (sp & PPC_RAM_MASK);
    float b[4][3];
    for (int j = 0; j < 4; j++)
        for (int k = 0; k < 3; k++)
            b[j][k] = ld_bef(pb + 16 * j + 4 * k);
    for (int i = 0; i < 3; i++) {
        float a0 = ld_bef(pa + 4 * i), a1 = ld_bef(pa + 16 + 4 * i), a2 = ld_bef(pa + 32 + 4 * i), a3 = ld_bef(pa + 48 + 4 * i);
        for (int j = 0; j < 4; j++) {
            float v = fmadds(a2, b[j][2], fmadds(a0, b[j][0], a1 * b[j][1]));
            st_bef(t + 16 * j + 4 * i, j == 3 ? a3 + v : v);
        }
    }
    memcpy(ppc_mem + (rp & PPC_RAM_MASK), t, 64);
    return 1;
}

/* fn_80202B60(id r3, first r4): the sound slot (of 256, 0x48 bytes each, at 804B9648)
 * from `first` on whose word at 0x2C is id (0: none), or 0x80000014. The slots spread over
 * 18 KB, more than half the data cache: reading ahead hides most of the misses. */
static void find_80202B60(Cpu *c)
{
    uint32_t id = c->r[3];
    int32_t i = (int32_t)c->r[4];
    const uint8_t *p = ppc_mem + ((0x804B9648u + 0x48u * (uint32_t)i + 0x2Cu) & PPC_RAM_MASK);
    uint32_t want = __builtin_bswap32(id);
    if (i < 256 && id != 0)
        for (; i < 256; i++, p += 0x48) {
            uint32_t w;
            __builtin_prefetch(p + 0x48 * 6);
            memcpy(&w, p, 4);
            if (w == want) {
                c->r[3] = (uint32_t)i;
                return;
            }
        }
    c->r[3] = 0x80000014u;
}

void o_8000C738(Cpu *c);
void o_80195CC4(Cpu *c);
void o_8000C348(Cpu *c);
void o_80202B60(Cpu *c);

#ifndef __vita__
/* Runs `orig`, then the native version from the same state, and compares the guest
 * memory at the `n` places (64 bytes each) and r3; leaves the original's results. */
static int leaf_check(Cpu *c, const char *name, void (*orig)(Cpu *), int (*native)(Cpu *), const uint32_t *at, int n, int r3,
                      unsigned long long *cnt)
{
    if (check < 0) {
        const char *e = getenv("RRE_HLE_CHECK");
        check = e && *e == '1';
    }
    if (!check)
        return 0;
    /* the translator puts the values of .sdata2 into the code (fold_constants in
     * ppc2c.py): nothing may write there */
    static uint8_t *consts;
    static unsigned calls;
    const uint8_t *sdata2 = ppc_mem + (0x8062BF40u & PPC_RAM_MASK);
    if (!consts)
        memcpy(consts = malloc(0x6940), sdata2, 0x6940);
    else if ((++calls & 0xFFFF) == 0)
        rre_log("hle-check: .sdata2 %s\n", memcmp(consts, sdata2, 0x6940) ? "HAS CHANGED: differs" : "unchanged");
    uint8_t was[3][64], want[3][64];
    Cpu t = *c;
    for (int i = 0; i < n; i++)
        if (!span_in_ram(at[i], 64u)) {
            orig(c);
            return 1;
        }
    for (int i = 0; i < n; i++)
        memcpy(was[i], ppc_mem + (at[i] & PPC_RAM_MASK), 64);
    orig(c);
    for (int i = 0; i < n; i++)
        memcpy(want[i], ppc_mem + (at[i] & PPC_RAM_MASK), 64);
    for (int i = 0; i < n; i++)
        memcpy(ppc_mem + (at[i] & PPC_RAM_MASK), was[i], 64);
    int done = native(&t), bad = 0;
    for (int i = 0; i < n && done; i++)
        bad |= memcmp(want[i], ppc_mem + (at[i] & PPC_RAM_MASK), 64);
    bad |= done && r3 && t.r[3] != c->r[3];
    for (int i = 0; i < n; i++)
        memcpy(ppc_mem + (at[i] & PPC_RAM_MASK), want[i], 64);
    cnt[0]++, cnt[1] += bad != 0, cnt[2] += !done;
    if (bad && cnt[1] < 8)
        rre_log("hle-check: %s differs (r3 %08X)\n", name, t.r[3]);
    if ((cnt[0] & (cnt[0] - 1)) == 0 && cnt[0] >= 1024)
        rre_log("hle-check: %s %llu calls checked (%llu left to the original), %llu mismatches\n", name, cnt[0], cnt[2], cnt[1]);
    return 1;
}
static int find_checked(Cpu *c) { find_80202B60(c); return 1; }
#define LEAF_CHECK(orig, native, n, r3, ...)                                        \
    do {                                                                            \
        static unsigned long long cnt[3];                                           \
        const uint32_t at[] = {__VA_ARGS__};                                        \
        if (leaf_check(c, #orig, orig, native, at, n, r3, cnt))                     \
            return;                                                                 \
    } while (0)
#else
#define LEAF_CHECK(orig, native, n, r3, ...) ((void)0)
#endif

void f_8000C738(Cpu *c)
{
    if (!sc.half)
        sincos_init(c);
    LEAF_CHECK(o_8000C738, rotation_8000C738, 1, 1, c->r[3]);
    if (!rotation_8000C738(c))
        o_8000C738(c);
}
void f_80195CC4(Cpu *c)
{
    if (!sc.half)
        sincos_init(c);
    LEAF_CHECK(o_80195CC4, rotate_80195CC4, 2, 0, c->r[4], c->r[5]);
    if (!rotate_80195CC4(c))
        o_80195CC4(c);
}
void f_8000C348(Cpu *c)
{
    LEAF_CHECK(o_8000C348, concat_8000C348, 1, 0, c->r[3]);
    if (!concat_8000C348(c))
        o_8000C348(c);
}
void f_80202B60(Cpu *c)
{
    LEAF_CHECK(o_80202B60, find_checked, 0, 1, 0);
    find_80202B60(c);
}

/*
 * fn_801951B0(y = f1, x = f2): the angle of (x, y), and fn_80195540: the same, but 0 for
 * (0, 0). A polynomial in the smaller side over the larger, then the octant's turn, added
 * in two parts. The translated code spends its time on compare results nobody reads and
 * on writing ten registers back.
 */
static struct { float pi, pi_lo, half, half_lo, k, p[9]; } at; /* constants at r2 - 0x3678 ... */
static void atan_init(Cpu *c)
{
    static const uint16_t off[9] = {0xCA04, 0xCA00, 0xC9FC, 0xC9F8, 0xC9F4, 0xC9F0, 0xC9EC, 0xC9E8, 0xC9E4};
#define K(o) (float)LDF32(c->r[2] + 0xFFFF0000u + (o))
    at.pi_lo = K(0xC98Cu), at.half = K(0xC9C8u), at.half_lo = K(0xC9C4u), at.k = K(0xC9E0u);
    for (int i = 0; i < 9; i++)
        at.p[i] = K(off[i]);
    at.pi = K(0xC988u);
#undef K
}
static inline float atan_poly(float q)
{
    double x = q;
    float v = at.p[0];
    for (int i = 1; i < 9; i++)
        v = (float)((double)v * x + (double)at.p[i]);
    return at.k + q * v;
}
static int atan2_native(Cpu *c, int zero_ok)
{
    float y = (float)c->f[1].d, x = (float)c->f[2].d, r;
    if ((double)y != c->f[1].d || (double)x != c->f[2].d) /* also NaN */
        return 0;
    if (x == 0.0f && y == 0.0f) {
        if (!zero_ok)
            return 0;
        c->f[1].d = 0.0;
        return 1;
    }
    if (y >= 0.0f) {
        if (x >= 0.0f)
            r = x >= y ? atan_poly(y / x) : at.half + (-atan_poly(x / y) - at.half_lo);
        else if (-x >= y)
            r = at.pi + (-atan_poly(y / -x) - at.pi_lo);
        else
            r = at.half + (atan_poly(-x / y) - at.half_lo);
    } else {
        float ny = -y;
        if (x >= 0.0f)
            r = x >= ny ? -atan_poly(ny / x) : (at.half_lo + atan_poly(x / ny)) - at.half;
        else if (-x >= ny)
            r = (at.pi_lo + atan_poly(ny / -x)) - at.pi;
        else
            r = (at.half_lo - atan_poly(-x / ny)) - at.half;
    }
    c->f[1].d = c->ps1[1] = r;
    return 1;
}

/*
 * fn_801145B8(track r3, point r4, face index r5): is the point inside this face of the
 * track, seen from above? A box first, then the distance to each edge: outside when
 * cross / length > 1. The game always works out the length (a square root) and divides;
 * here only when cross is above 0, which for a point inside is rare, and it compares
 * cross > length instead: the quotient of two floats rounds to more than 1 exactly then.
 */
static int inside_801145B8(Cpu *c)
{
    uint32_t tp = c->r[3], pp = c->r[4], ip = c->r[5];
    if (!span_in_ram(tp, 0x40u) || !span_in_ram(pp, 12u) || !span_in_ram(ip, 2u))
        return 0;
    uint32_t fp = RD32(tp + 0x34u) + 24u * RD16(ip), verts = RD32(tp + 0x3Cu);
    if (!span_in_ram(fp, 24u))
        return 0;
    const uint8_t *f = ppc_mem + (fp & PPC_RAM_MASK), *pt = ppc_mem + (pp & PPC_RAM_MASK);
    float x = ld_bef(pt), z = ld_bef(pt + 8);
    if (x > ld_bef(f + 0x10) || x < ld_bef(f + 8) || z > ld_bef(f + 0x14) || z < ld_bef(f + 0xC)) {
        c->r[3] = 0;
        return 1;
    }
    float vx[5], vz[5];
    int n = RD16(fp + 6u) == 0xFFFFu ? 3 : 4;
    for (int i = 0; i < n; i++) {
        uint32_t v = verts + 12u * RD16(fp + 2u * (uint32_t)i);
        if (!span_in_ram(v, 12u))
            return 0;
        vx[i] = ld_bef(ppc_mem + (v & PPC_RAM_MASK));
        vz[i] = ld_bef(ppc_mem + (v & PPC_RAM_MASK) + 8);
    }
    vx[n] = vx[0], vz[n] = vz[0];
    for (int i = 0; i < n; i++) {
        float ex = vx[i + 1] - vx[i], ez = vz[i + 1] - vz[i];
        float exz = ex * (z - vz[i]);
        float cross = (float)((double)ez * (double)(x - vx[i]) - (double)exz);
        if (cross > 0.0f) {
            float xx = ex * ex, zz = ez * ez;
            if (cross > sqrtf(zz + xx)) {
                c->r[3] = 0;
                return 1;
            }
        }
    }
    c->r[3] = 1;
    return 1;
}

/*
 * fn_8010D44C(car r3): which two points of the course's line the car is between. The
 * course has 24-byte points (at [804999A4]): x, z, and at 0xC the heading, 65536 for a
 * full turn. Starting from the car's last point it asks four times "is the car behind
 * this one?" and follows a tree of offsets to the next point to ask about: 30 words at
 * r13 - 0x738C, each point followed by the tree for "behind" then the one for "ahead",
 * a leaf being its point, the neighbour for "behind" and the one for "ahead". Offsets are
 * added on the first point's "behind" side and subtracted on the other.
 *
 * The time went to the sine and cosine of each heading. They depend on the 16 bits only,
 * and cars ask for the same points again and again, so the last ones are kept.
 */
static void heading_sincos(int16_t h, float *sn, float *cs)
{
    static struct { float s, c; int32_t key; } memo[512]; /* key: heading + 65536, 0 empty */
    static float k_turn, k_pi, k_lo, k_two_pi, k_inv, k_half;
    unsigned at_ = ((uint16_t)h ^ ((uint16_t)h >> 7)) & 511u;
    if (memo[at_].key == (int32_t)h + 65536) {
        *sn = memo[at_].s, *cs = memo[at_].c;
        return;
    }
    if (k_turn == 0.0f) {
#define K(o) (float)LDF32(0x80630000u + 0x3F40u + 0xFFFF0000u + (o)) /* r2 = 80633F40 */
        k_turn = K(0xA5A8u), k_pi = K(0xC950u), k_lo = K(0xC954u), k_two_pi = K(0xC958u);
        k_inv = K(0xC97Cu), k_half = K(0xC980u);
#undef K
    }
    float a = k_turn * (float)h;
    if (a > k_pi)
        do
            a = k_lo + (a - k_two_pi);
        while (a > k_pi);
    else
        while (a <= -k_pi)
            a = (k_two_pi + a) - k_lo;
    float t = a * k_inv + (a >= 0.0f ? k_half : -k_half);
    int n = (int)t;
    float nf = (float)n;
    float r = (float)(-((double)sc.a * (double)nf - (double)a));
    r = fmadds(sc.b, nf, r);
    float q = r * r;
    float s = fmadds(sc.s[0], q, sc.s[1]), k = fmadds(sc.c[0], q, sc.c[1]);
    for (int i = 2; i < 6; i++)
        s = fmadds(q, s, sc.s[i]), k = fmadds(q, k, sc.c[i]);
    k = fmadds(q, k, sc.s[5]);
    s = s * r;
    if (n & 1)
        s = -s, k = -k;
    memo[at_].s = s, memo[at_].c = k, memo[at_].key = (int32_t)h + 65536;
    *sn = s, *cs = k;
}

static inline uint32_t wrap_point(uint32_t i, uint32_t n)
{
    int32_t v = (int32_t)i, m = (int32_t)n;
    if (v < 0)
        do
            v += m;
        while (v < 0);
    else
        while (v >= m)
            v -= m;
    return (uint32_t)v;
}

static int course_8010D44C(Cpu *c)
{
    uint32_t car = c->r[3], tree = c->r[13] + 0xFFFF8C74u, pts = RD32(0x804999A4u);
    uint32_t last, n = RD32(c->r[13] + 0xFFFF9C40u), i;
    if (!span_in_ram(car, 0xACu) || (int32_t)n <= 0)
        return 0;
    last = i = RD32(car + 0xA8u);
    if (!span_in_ram(pts, 24u * n) || last >= n)
        return 0;
    float x = (float)LDF32(car + 0x88u), z = (float)LDF32(car + 0x8Cu);
    int behind = 0;
    uint32_t back = 0; /* all ones on the first point's "ahead" side: offsets are subtracted */
#define NEAR(at_) wrap_point(last + ((RD32(at_) ^ back) - back), n)
    for (int size = 15;; size /= 2) { /* words of each subtree below: 15, 7, 3 */
        const uint8_t *q = ppc_mem + ((pts + 24u * i) & PPC_RAM_MASK);
        uint16_t h;
        float s, k;
        memcpy(&h, q + 0xC, 2);
        heading_sincos((int16_t)__builtin_bswap16(h), &s, &k);
        float dx = x - ld_bef(q), dz = z - ld_bef(q + 4);
        behind = fmadds(dz, k, dx * s) < 0.0f;
        if (size == 1)
            break;
        if (!behind)
            tree += 4u * (uint32_t)size;
        if (size == 15 && !behind)
            back = 0xFFFFFFFFu;
        i = NEAR(tree);
        tree += 4u; /* to its "behind" subtree, or its two neighbours */
    }
    if (behind) {
        WR32(car + 0x90u, i);
        WR32(car + 0x94u, NEAR(tree));
    } else {
        WR32(car + 0x90u, NEAR(tree + 4u));
        WR32(car + 0x94u, i);
    }
#undef NEAR
    return 1;
}

/* fn_8020AE20(r3): in the list at [r13 - 0x5F60] (40-byte entries, their count after the
 * pointer), copies volume, pitch and pan of r3 to the entry in use with its id. Always
 * returns 0. Like the sound slots, a walk through memory that is rarely in the cache. */
static uint32_t fx_entry(Cpu *c)
{
    uint32_t list = RD32(c->r[13] + 0xFFFFA0A0u), e = RD32(list), id = RD32(c->r[3] + 8u);
    for (int32_t n = (int32_t)RD32(list + 4u); n > 0; n--, e += 0x28u) {
        __builtin_prefetch(ppc_mem + ((e + 0x28u * 8u) & PPC_RAM_MASK));
        if (RD32(e) == 0 && RD32(e + 0x24u) == id)
            return e;
    }
    return 0;
}
static int fx_8020AE20(Cpu *c)
{
    uint32_t e = fx_entry(c), r = c->r[3];
    if (e) {
        WR32(e + 0x10u, RD32(r + 0x10u));
        WR16(e + 0x14u, RD16(r + 0x14u));
        WR16(e + 0x1Cu, RD16(r + 0x1Cu));
    }
    c->r[3] = 0;
    return 1;
}

/*
 * fn_80022894(s = r3, budget = r4): unpacks the data the game streams in, for at most
 * `budget` ticks. s: [0] end of the input, [4] input, [0xC] output. Codes of 16 bits, low
 * byte first: FFxx is xx + 1 bytes as they are, anything else copies (code & 31) + 3
 * bytes from (code >> 5) + 1 back. Returns whether all of it is done. The game copies a
 * byte at a time, reads its pointers again for each and asks for the time after every
 * code; here the clock is read once in 32.
 */
static uint32_t unpack_80022894(Cpu *c, uint32_t s, int32_t budget, uint32_t stop)
{
    uint32_t end = stop ? stop : RD32(s), in = RD32(s + 4u), out = RD32(s + 0xCu), t0 = (uint32_t)ppc_timebase();
    for (unsigned k = 1; in < end; k++) {
        if (!stop && REC_POLL_DUE()) { /* interrupts may run here, and other threads */
            WR32(s + 4u, in), WR32(s + 0xCu, out);
            ppc_poll(c);
            in = RD32(s + 4u), out = RD32(s + 0xCu), end = RD32(s);
        }
        if (!stop && (k & 31) == 0 && (int32_t)((uint32_t)ppc_timebase() - t0) > budget)
            break;
        const uint8_t *i = ppc_mem + (in & PPC_RAM_MASK);
        uint8_t *o = ppc_mem + (out & PPC_RAM_MASK);
        unsigned code = i[0] | (unsigned)i[1] << 8, len, off;
        if (code >= 0xFF00u) {
            len = (code & 0xFFu) + 1u;
            memmove(o, i + 2, len);
            in += 2u + len;
        } else {
            len = (code & 31u) + 3u, off = (code >> 5) + 1u;
            const uint8_t *from = o - off;
            if (off >= len)
                memcpy(o, from, len);
            else if (off == 1)
                memset(o, *from, len);
            else
                for (unsigned j = 0; j < len; j++)
                    o[j] = from[j];
            in += 2u;
        }
        out += len;
    }
    WR32(s + 4u, in), WR32(s + 0xCu, out);
    return in == RD32(s);
}

void o_801951B0(Cpu *c);
void o_80195540(Cpu *c);
void o_801145B8(Cpu *c);
void o_8010D44C(Cpu *c);
void o_8020AE20(Cpu *c);
void o_80022894(Cpu *c);

#ifndef __vita__
static int atan_check(Cpu *c, void (*orig)(Cpu *), int zero_ok)
{
    static unsigned long long n, bad, left;
    if (check < 0) {
        const char *e = getenv("RRE_HLE_CHECK");
        check = e && *e == '1';
    }
    if (!check)
        return 0;
    Cpu t = *c;
    int done = atan2_native(&t, zero_ok);
    orig(c);
    n++, left += !done;
    if (done && memcmp(&t.f[1], &c->f[1], 8) && bad++ < 8)
        rre_log("hle-check: atan2 differs: %a, original %a\n", t.f[1].d, c->f[1].d);
    if ((n & (n - 1)) == 0 && n >= 1024)
        rre_log("hle-check: atan2 %llu calls checked (%llu left to the original), %llu mismatches\n", n, left, bad);
    return 1;
}

/* the original first, then the native one from the same memory, to the same input byte */
static int unpack_check(Cpu *c)
{
    static unsigned long long n, bad, bytes;
    static uint8_t *was, *want;
    if (check < 0) {
        const char *e = getenv("RRE_HLE_CHECK");
        check = e && *e == '1';
    }
    if (!check)
        return 0;
    uint32_t s = c->r[3], in0 = RD32(s + 4u), out0 = RD32(s + 0xCu), room = PPC_RAM_MASK + 1u - (out0 & PPC_RAM_MASK);
    if (room > 0x400000u)
        room = 0x400000u;
    if (!was)
        was = malloc(0x400000u), want = malloc(0x400000u);
    uint8_t *o = ppc_mem + (out0 & PPC_RAM_MASK);
    memcpy(was, o, room);
    o_80022894(c);
    uint32_t in1 = RD32(s + 4u), out1 = RD32(s + 0xCu), len = out1 - out0, r;
    if (len > room || in1 == in0)
        return 1;
    memcpy(want, o, len);
    memcpy(o, was, len);
    WR32(s + 4u, in0), WR32(s + 0xCu, out0);
    r = unpack_80022894(c, s, 0, in1);
    n++, bytes += len;
    if ((r != c->r[3] || RD32(s + 4u) != in1 || RD32(s + 0xCu) != out1 || memcmp(o, want, len)) && bad++ < 8)
        rre_log("hle-check: fn_80022894 differs (%u bytes)\n", (unsigned)len);
    memcpy(o, want, len);
    WR32(s + 4u, in1), WR32(s + 0xCu, out1);
    if ((n & (n - 1)) == 0)
        rre_log("hle-check: fn_80022894 %llu calls checked (%llu bytes), %llu mismatches\n", n, bytes, bad);
    return 1;
}
#endif

/* fn_801EDB08: a colour of 4 floats (r4) as 4 bytes (r3) */
void o_801EDB08(Cpu *c);
static int colour_801EDB08(Cpu *c)
{
    if (!span_in_ram(c->r[3], 4u) || !span_in_ram(c->r[4], 16u))
        return 0;
    colour_bytes(ppc_mem + (c->r[3] & PPC_RAM_MASK), ppc_mem + (c->r[4] & PPC_RAM_MASK));
    return 1;
}
void f_801EDB08(Cpu *c)
{
    LEAF_CHECK(o_801EDB08, colour_801EDB08, 1, 0, c->r[3]);
    if (!colour_801EDB08(c))
        o_801EDB08(c);
}

/* fn_801FE9FC: the 4x4 matrix at r3 (by columns) into the display list as position
 * matrix r4: an XF load of 12 values, by rows. About 130 a race picture. */
void o_801FE9FC(Cpu *c);
static int matrix_801FE9FC(Cpu *c)
{
    uint32_t cur = LIST_CURSOR(c), dst = RD32(cur), reg = (c->r[4] << 2) & 0xFFFCu;
    if (!span_in_ram(c->r[3], 64u) || !span_in_ram(dst, 53u))
        return 0;
    const uint8_t *m = ppc_mem + (c->r[3] & PPC_RAM_MASK);
    uint8_t *o = ppc_mem + (dst & PPC_RAM_MASK);
    o[0] = 0x10, o[1] = 0, o[2] = 11, o[3] = (uint8_t)(reg >> 8), o[4] = (uint8_t)reg;
    o += 5;
    for (int row = 0; row < 3; row++)
        for (int col = 0; col < 4; col++, o += 4)
            memcpy(o, m + 16 * col + 4 * row, 4);
    WR32(cur, dst + 53u);
    return 1;
}
void f_801FE9FC(Cpu *c)
{
    LEAF_CHECK(o_801FE9FC, matrix_801FE9FC, 2, 0, RD32(LIST_CURSOR(c)), LIST_CURSOR(c));
    if (!matrix_801FE9FC(c))
        o_801FE9FC(c);
}

/*
 * Drawing state into the display list. The game moves the list's write pointer in
 * memory for every byte or word; these write each command in one go.
 * fn_801FD454: the fog (type r3, colour r4, start, end, near and far f1-f4) as 5
 * registers. A race picture sets it about 370 times, nearly always to what it was, and
 * the bytes depend on nothing but the arguments: the last ones are kept.
 */
#define FOG_BYTES 25u
void o_801FD454(Cpu *c);
static unsigned long long fog_calls, fog_made;
static int fog_801FD454(Cpu *c)
{
    static struct {
        uint64_t f[4];
        uint32_t type;
        uint8_t rgb[3], full, bytes[FOG_BYTES];
    } last;
    uint32_t cur = LIST_CURSOR(c), dst = RD32(cur);
    if (!span_in_ram(c->r[4], 4u) || !span_in_ram(dst, FOG_BYTES))
        return 0;
    const uint8_t *rgb = ppc_mem + (c->r[4] & PPC_RAM_MASK);
    uint8_t *out = ppc_mem + (dst & PPC_RAM_MASK);
    fog_calls++;
    if (last.full && last.type == c->r[3] && !memcmp(last.rgb, rgb, 3) && last.f[0] == c->f[1].u && last.f[1] == c->f[2].u &&
        last.f[2] == c->f[3].u && last.f[3] == c->f[4].u) {
        memcpy(out, last.bytes, FOG_BYTES);
        WR32(cur, dst + FOG_BYTES);
        return 1;
    }
    fog_made++;
    last.type = c->r[3];
    memcpy(last.rgb, rgb, 3);
    for (int i = 0; i < 4; i++)
        last.f[i] = c->f[1 + i].u;
    o_801FD454(c);
    last.full = RD32(cur) == dst + FOG_BYTES;
    memcpy(last.bytes, out, FOG_BYTES);
    return 1;
}
void f_801FD454(Cpu *c)
{
#ifndef __vita__
    if (check == 1 && fog_calls >= 1024 && !(fog_calls & (fog_calls - 1)))
        rre_log("hle-check: fog set %llu times, %llu worked out\n", fog_calls, fog_made);
#endif
    LEAF_CHECK(o_801FD454, fog_801FD454, 2, 0, RD32(LIST_CURSOR(c)), LIST_CURSOR(c));
    if (!fog_801FD454(c))
        o_801FD454(c);
}

/* fn_801FFC40: the fog's correction towards the sides (on r3, centre r4, 10 values at r5),
 * which the game sets each time it sets the fog */
static inline uint8_t *bp_word(uint8_t *o, uint32_t v)
{
    o[0] = 0x61;
    v = __builtin_bswap32(v);
    memcpy(o + 1, &v, 4);
    return o + 5;
}
void o_801FFC40(Cpu *c);
static int fog_sides_801FFC40(Cpu *c)
{
    uint32_t cur = LIST_CURSOR(c), dst = RD32(cur), on = c->r[3] & 0xFFu;
    if (!span_in_ram(dst, 30u) || (on && !span_in_ram(c->r[5], 20u)))
        return 0;
    uint8_t *o0 = ppc_mem + (dst & PPC_RAM_MASK), *o = o0;
    for (uint32_t i = 0; on && i < 5u; i++)
        o = bp_word(o, ((0xE9u + i) << 24) | ((uint32_t)RD16(c->r[5] + 4u * i + 2u) << 12) | RD16(c->r[5] + 4u * i));
    o = bp_word(o, 0xE8000000u | ((c->r[4] & 0xFFFFu) + 0x156u) | (on << 10));
    WR32(cur, dst + (uint32_t)(o - o0));
    return 1;
}
void f_801FFC40(Cpu *c)
{
    LEAF_CHECK(o_801FFC40, fog_sides_801FFC40, 2, 0, RD32(LIST_CURSOR(c)), LIST_CURSOR(c));
    if (!fog_sides_801FFC40(c))
        o_801FFC40(c);
}

/* fn_801FD32C: a colour channel's lighting (channel r3; 4 and 5: colour and alpha both) */
static inline uint8_t *xf_word(uint8_t *o, uint32_t reg, uint32_t v)
{
    o[0] = 0x10, o[1] = 0, o[2] = 0, o[3] = (uint8_t)(reg >> 8), o[4] = (uint8_t)reg;
    v = __builtin_bswap32(v);
    memcpy(o + 5, &v, 4);
    return o + 9;
}
void o_801FD32C(Cpu *c);
static int channel_801FD32C(Cpu *c)
{
    uint32_t cur = LIST_CURSOR(c), dst = RD32(cur);
    const uint32_t ch = c->r[3], attn = c->r[9], mask = c->r[7];
    if (!span_in_ram(dst, 18u))
        return 0;
    uint32_t v = c->r[6] | ((c->r[4] << 1) & 0x1FEu) | ((mask << 2) & 0x3Cu) | (c->r[5] << 6) | ((mask << 7) & 0x7800u);
    if (attn)
        v |= (c->r[8] << 7) | 0x400u;
    if (attn != 2u)
        v |= 0x200u;
    uint8_t *o0 = ppc_mem + (dst & PPC_RAM_MASK), *o = xf_word(o0, (ch & 3u) + 0x100Eu, v);
    if (ch == 4u || ch == 5u)
        o = xf_word(o, ch + 0x100Cu, v);
    WR32(cur, dst + (uint32_t)(o - o0));
    return 1;
}
void f_801FD32C(Cpu *c)
{
    LEAF_CHECK(o_801FD32C, channel_801FD32C, 2, 0, RD32(LIST_CURSOR(c)), LIST_CURSOR(c));
    if (!channel_801FD32C(c))
        o_801FD32C(c);
}

/* fn_801FDC40: one texture stage's alpha (stage r3, 11 more arguments, 4 on the stack) */
void o_801FDC40(Cpu *c);
static int stage_801FDC40(Cpu *c)
{
    uint32_t cur = LIST_CURSOR(c), dst = RD32(cur), sp = c->r[1];
    const uint32_t op = c->r[8];
    if (!span_in_ram(dst, 5u) || !span_in_ram(sp, 0x18u))
        return 0;
    uint32_t v = RD32(sp + 0x10u) | (RD32(sp + 0x14u) << 2) | (c->r[7] << 4) | (c->r[6] << 7) | (c->r[5] << 10) | (c->r[4] << 13) |
                 ((op << 18) & 0x40000u) | ((uint32_t)RD8(sp + 0xBu) << 19) | (RD32(sp + 0xCu) << 22) |
                 (((c->r[3] << 1) + 0xC1u) << 24);
    v |= (int32_t)op <= 1 ? (c->r[9] << 16) | (c->r[10] << 20) : 0x30000u | ((op << 19) & 0x300000u);
    bp_word(ppc_mem + (dst & PPC_RAM_MASK), v);
    WR32(cur, dst + 5u);
    return 1;
}
void f_801FDC40(Cpu *c)
{
    LEAF_CHECK(o_801FDC40, stage_801FDC40, 2, 0, RD32(LIST_CURSOR(c)), LIST_CURSOR(c));
    if (!stage_801FDC40(c))
        o_801FDC40(c);
}

void f_801951B0(Cpu *c)
{
    if (at.pi == 0.0f)
        atan_init(c);
#ifndef __vita__
    if (atan_check(c, o_801951B0, 0))
        return;
#endif
    if (!atan2_native(c, 0))
        o_801951B0(c);
}
void f_80195540(Cpu *c)
{
    if (at.pi == 0.0f)
        atan_init(c);
#ifndef __vita__
    if (atan_check(c, o_80195540, 1))
        return;
#endif
    if (!atan2_native(c, 1))
        o_80195540(c);
}
void f_801145B8(Cpu *c)
{
    LEAF_CHECK(o_801145B8, inside_801145B8, 0, 1, 0);
    if (!inside_801145B8(c))
        o_801145B8(c);
}
void f_8010D44C(Cpu *c)
{
    if (!sc.half)
        sincos_init(c);
    LEAF_CHECK(o_8010D44C, course_8010D44C, 1, 0, c->r[3] + 0x90u);
    if (!course_8010D44C(c))
        o_8010D44C(c);
}
void f_8020AE20(Cpu *c)
{
#ifndef __vita__
    uint32_t e = fx_entry(c);
    LEAF_CHECK(o_8020AE20, fx_8020AE20, e != 0, 1, e);
#endif
    fx_8020AE20(c);
}
void f_80022894(Cpu *c)
{
#ifndef __vita__
    if (unpack_check(c))
        return;
#endif
    c->r[3] = unpack_80022894(c, c->r[3], (int32_t)c->r[4], 0);
}

/*
 * Comparing with all of the game's memory. RRE_HLE_CHECK=1 (PC): one call in `every`
 * runs the original, then the native version from the same state, and compares the 24 MB
 * the game uses, but for the stack below the caller's frame. The original's results stay.
 * Other threads (sound, loading) write meanwhile: the original runs a second time, and
 * only words that came out the same both times count.
 */
#ifndef __vita__
#define CK_RAM 0x01800000u
typedef struct { unsigned long long calls, checked, left, bad; } RamCheck;
static int ram_check(Cpu *c, const char *name, void (*orig)(Cpu *), int (*native)(Cpu *), int r3, unsigned every, RamCheck *k)
{
    static uint8_t *was, *want, *got;
    static int busy; /* natives inside natives */
    if (check < 0) {
        const char *e = getenv("RRE_HLE_CHECK");
        check = e && *e == '1';
    }
    if (!check || busy || k->calls++ % every)
        return 0;
    if (!was)
        was = malloc(CK_RAM), want = malloc(CK_RAM), got = malloc(CK_RAM);
    busy = 1;
    const uint32_t sp = c->r[1] & PPC_RAM_MASK;
    const uint32_t ee = c->msr & 0x8000u; /* no interrupts meanwhile */
    c->msr &= ~0x8000u;
    Cpu t = *c, u = *c;
    memcpy(was, ppc_mem, CK_RAM);
    orig(c);
    memcpy(want, ppc_mem, CK_RAM);
    memcpy(ppc_mem, was, CK_RAM);
    k->checked++;
    if (!native(&t))
        k->left++;
    else {
        uint32_t n = 0, at[6] = {0};
        memcpy(got, ppc_mem, CK_RAM);
        memcpy(ppc_mem, was, CK_RAM);
        orig(&u);
        for (uint32_t i = 0; i < CK_RAM; i += 4096)
            if (memcmp(got + i, want + i, 4096))
                for (uint32_t j = i; j < i + 4096; j += 4)
                    if (memcmp(got + j, want + j, 4) && !memcmp(ppc_mem + j, want + j, 4) && !(j < sp && j >= sp - 0x2000u)) {
                        if (n < 6)
                            at[n] = j;
                        n++;
                    }
        const int regs = (r3 && t.r[3] != c->r[3]) || t.r[1] != c->r[1] || t.lr != c->lr || memcmp(t.r + 13, c->r + 13, 19 * 4) ||
                         memcmp(t.f + 14, c->f + 14, 18 * sizeof t.f[0]);
        if ((n || regs) && k->bad++ < 8) {
            rre_log("hle-check: %s differs: %u words, registers %s, stack %08X\n", name, n, regs ? "differ" : "the same", c->r[1]);
            for (uint32_t i = 0; i < n && i < 6; i++)
                rre_log("  %08X: was %08X, original %08X, native %08X\n", 0x80000000u + at[i], sv_ld32(was + at[i]),
                        sv_ld32(want + at[i]), sv_ld32(got + at[i]));
        }
    }
    memcpy(ppc_mem, want, CK_RAM);
    c->msr |= ee;
    busy = 0;
    if ((k->checked & (k->checked - 1)) == 0 && k->checked >= 16)
        rre_log("hle-check: %s %llu calls checked with all of memory (%llu left to the original), %llu mismatches\n", name,
                k->checked, k->left, k->bad);
    return 1;
}
#define RAM_CHECK(orig, native, r3, every)                                          \
    do {                                                                            \
        static RamCheck k;                                                          \
        if (ram_check(c, #orig, orig, native, r3, every, &k))                       \
            return;                                                                 \
    } while (0)
#else
#define RAM_CHECK(orig, native, r3, every) ((void)0)
#endif

/*
 * fn_801327A4 (a model r3, mode r4, depth f1): draws the model's parts that are in view,
 * each with the state it needs in the display list being built, and puts them in the
 * list to be sorted. The biggest single item of the Vita's game thread in races (7%):
 * some 100 parts a picture. The tests, the material's scrolling texture and what goes to
 * the sorting are done here; what writes the display list is called as the game does.
 * Mode 2 (reflections, a model or two a picture) is left to the translated function.
 */
void f_801E4B18(Cpu *c);
void f_80131A7C(Cpu *c);
void f_801FE554(Cpu *c);
void f_80132594(Cpu *c);
void f_80132FC0(Cpu *c);
void f_80132E74(Cpu *c);
void f_801F28F4(Cpu *c);
void f_801F26A8(Cpu *c);
void f_801F2974(Cpu *c);
void o_801327A4(Cpu *c);

static inline void arg_f1(Cpu *c, double v) { c->f[1].d = v, c->ps1[1] = v; }

/* a texture's scrolling (material part of kind 1): one coordinate moves on by speed / 60 */
static float scrolled(uint32_t speed, uint32_t at)
{
    float v = (float)LDF32(at) + (float)LDF32(speed) / 60.0f;
    if (v >= 1.0f)
        v -= 1.0f;
    return v;
}

static int model_801327A4(Cpu *c)
{
    const uint32_t scene = c->r[3], mode = c->r[4], sp0 = c->r[1], lr = c->lr, sda = c->r[13];
    const uint32_t sp = sp0 - 0x120u - (sp0 & 15u);
    if (mode == 2u || !span_in_ram(sp, 0x128u) || !span_in_ram(scene, 0x10u))
        return 0;
    uint32_t list = RD32(scene + 0xCu);
    if (!list)
        list = scene;
    const uint32_t n = RD16(list + 0xAu), parts = list + 0x20u;
    if (n && !span_in_ram(parts, 0x80u * n))
        return 0;
    const double depth = -c->f[1].d;
    WR32(sp, sp0);
    WR32(sp0 + 4u, lr);
    c->r[1] = sp;
    c->r[3] = 0x804B3490u, c->r[4] = 0x804B3290u, c->r[5] = sp + 0xB0u;
    f_801DFDAC(c);
    c->r[3] = 0x804B32D0u, c->r[4] = sp + 0xB0u, c->r[5] = sp + 0x70u;
    f_801DFDAC(c);

    const uint8_t *const pm = ppc_mem + ((sp + 0x70u) & PPC_RAM_MASK), *const p0 = ppc_mem + (parts & PPC_RAM_MASK);
    PartView w;
    part_view(&w, c, pm);
    const float z[4] = {ld_bef(pm + 0x48), ld_bef(pm + 0x58), ld_bef(pm + 0x68), ld_bef(pm + 0x78)};
    const uint32_t cur = LIST_CURSOR(c), runs = sp + 0x14u; /* runs: address and size of each piece of list to call */
    for (uint32_t i = 0; (i = next_part(&w, z, p0, i, n)) < n; i++) {
        const uint32_t part = parts + 0x80u * i, mat = RD32(part + 0x20u);
        const int kind3 = (RD32(mat) & 0x0FFFFF00u) == 0x300u;
        if (kind3) { /* its texture coordinates are made here: room for them in the list */
            uint32_t a = RD32(part + 0x1Cu) + 8u * RD8(mat + 0x19u), at = RD32(cur), count = RD16(part + 0x64u);
            WR16(a + 4u, (uint16_t)count);
            WR32(a, at);
            uint32_t t = RD8(a + 6u) & 15u, size = t == 4u ? 4u : t > 4u ? 0u : t < 2u ? 1u : 2u;
            WR32(cur, at + RD8(a + 7u) * (count * size));
            f_801FB7E8(c);
        }
        const uint32_t start = RD32(cur);
        WR32(runs, start);
        if (mode == 0u) {
            c->r[3] = sp + 0xB0u, c->r[4] = 0;
            f_801FE9FC(c);
        }
        f_801E4B18(c);
        if (RD8(part + 0x19u) == 0u) {
            const uint32_t b = RD8(scene);
            WR8(sda + 0xFFFF9C90u, (uint8_t)(~b & 1u));
            WR8(sda + 0xFFFF9C91u, (uint8_t)(b >> 1 & 1u));
            WR8(sda + 0xFFFF9C92u, (uint8_t)(b >> 2 & 1u));
            WR8(sda + 0xFFFF9C93u, (uint8_t)(b >> 3 & 1u));
            WR8(sda + 0xFFFF9C94u, (uint8_t)(~b >> 4 & 1u));
            WR8(sda + 0xFFFF9C95u, (uint8_t)(~b >> 5 & 1u));
            WR8(sda + 0xFFFF9C96u, (uint8_t)(b >> 6 & 1u));
            WR8(sda + 0xFFFF9C97u, RD8(scene + 3u));
            c->r[3] = part;
            f_80131A7C(c);
        }
        /* fn_801E8D54: the material's part of kind 1, if it has one */
        uint32_t scroll = 0;
        if (RD32(mat + 0x10u) & 2u) {
            scroll = RD32(mat + 0x14u);
            for (uint32_t k; (k = RD32(scroll)) != 1u;) {
                if (k > 3u) { /* the game would never come back */
                    scroll = 0;
                    break;
                }
                scroll += k == 0u ? 0x18u : 8u;
            }
        }
        if (scroll) {
            const uint32_t frame = RD32(RD32(sda + 0xFFFF9900u) + 4u) & 0xFFu;
            if (RD32(sda + 0xFFFF94F4u) != 0u && RD32(scroll + 0x14u) != frame) {
                STF32(scroll + 0xCu, (double)scrolled(scroll + 4u, scroll + 0xCu));
                STF32(scroll + 0x10u, (double)scrolled(scroll + 8u, scroll + 0x10u));
            }
            for (uint32_t e = 0; e < 12u; e++) /* a 3x4 matrix that moves by the two */
                WR32(sp + 0x34u + 4u * e, e % 5u == 0u ? 0x3F800000u : 0u);
            WR32(sp + 0x40u, RD32(scroll + 0xCu));
            WR32(sp + 0x50u, RD32(scroll + 0x10u));
            c->r[3] = sp + 0x34u, c->r[4] = 0x1Eu, c->r[5] = 0;
            f_801FE554(c);
            WR32(scroll + 0x14u, frame);
        }
        const uint32_t flags = RD32(part + 0x10u);
        if (kind3) {
            c->r[3] = part;
            f_80132594(c);
            c->r[3] = 0xFFFFFFFFu;
            if (flags & 0x1000000u)
                f_80132FC0(c);
            else
                f_80132E74(c);
        }
        f_801FB7E8(c);
        WR32(runs + 4u, RD32(cur) - start);
        uint32_t k = 1;
        if (!kind3) {
            const uint32_t which = flags >> 26 & 3u, twice = flags & 0x1000000u;
            WR32(runs + 8u, twice ? 0x80494FE0u + 0x80u * which : 0x80494EE0u + 0x40u * which);
            WR32(runs + 12u, twice ? 0x80u : 0x40u);
            k = 2;
        }
        if (RD8(part + 0x19u) != 0u) {
            WR32(runs + 8u * k, RD32(part + 0x78u));
            WR32(runs + 8u * k + 4u, RD16(part + 0x7Cu));
            k++;
        }
        WR32(runs + 8u * k, RD32(part + 0x58u));
        WR32(runs + 8u * k + 4u, RD32(part + 0x5Cu));
        c->r[3] = runs, c->r[4] = k + 1u, c->r[5] = 1u;
        const double own = LDF32(part + 0x4Cu);
        if (own < 1.0 || RD8(mat + 0x1Eu) <= 15u) {
            arg_f1(c, own);
            f_801F28F4(c);
        } else {
            arg_f1(c, depth);
            f_801F26A8(c);
        }
    }
    arg_f1(c, depth);
    f_801F2974(c);
    c->lr = lr;
    c->r[1] = sp0;
    return 1;
}
void f_801327A4(Cpu *c)
{
    RAM_CHECK(o_801327A4, model_801327A4, 0, 61);
    if (!model_801327A4(c))
        o_801327A4(c);
}

/* fn_801F2EE0 (array r3, first r4, last r5): one step of the quicksort of what is to be
 * drawn: 8 bytes each, a depth and a pointer, larger depths first. Returns the pivot's
 * place. The order equal depths end up in is the game's: the same swaps. */
void o_801F2EE0(Cpu *c);
static int partition_801F2EE0(Cpu *c)
{
    const uint32_t base = c->r[3];
    const int32_t first = (int32_t)c->r[4];
    int32_t hi = (int32_t)c->r[5], lo = first + 1;
    if (first < 0 || hi < first || hi > 0xFFFF || !span_in_ram(base, 8u * (uint32_t)(hi + 1)))
        return 0;
    uint8_t *const p = ppc_mem + (base & PPC_RAM_MASK);
    const float pivot = ld_bef(p + 8 * first);
    uint64_t x, y;
    while (lo <= hi) {
        while (lo <= hi && ld_bef(p + 8 * lo) >= pivot)
            lo++;
        while (hi >= lo && ld_bef(p + 8 * hi) <= pivot)
            hi--;
        if (lo < hi) {
            memcpy(&x, p + 8 * lo, 8), memcpy(&y, p + 8 * hi, 8);
            memcpy(p + 8 * lo++, &y, 8), memcpy(p + 8 * hi--, &x, 8);
        }
    }
    memcpy(&x, p + 8 * first, 8), memcpy(&y, p + 8 * hi, 8);
    memcpy(p + 8 * first, &y, 8), memcpy(p + 8 * hi, &x, 8);
    c->r[3] = (uint32_t)hi;
    return 1;
}
void f_801F2EE0(Cpu *c)
{
    RAM_CHECK(o_801F2EE0, partition_801F2EE0, 1, 97);
    if (!partition_801F2EE0(c))
        o_801F2EE0(c);
}

/* fn_80202A1C (id r3): fn_80202B60 from the first slot */
void o_80202A1C(Cpu *c);
static int find_first_80202A1C(Cpu *c)
{
    c->r[4] = 0;
    find_80202B60(c);
    return 1;
}
void f_80202A1C(Cpu *c)
{
    RAM_CHECK(o_80202A1C, find_first_80202A1C, 1, 97);
    find_first_80202A1C(c);
}

/* fn_8019B668, its loop over some 2000 load states (test at 8019B85C: r29 the entry, r30
 * its offset, r31 how many): steps over those with nothing to do, 0 or below -2, which is
 * nearly all of them in a race. */
void rec_splice_8019B85C(Cpu *c)
{
    uint32_t i = c->r[29], n = c->r[31], tab = RD32(c->r[28] + 0x1A0u);
    if ((int32_t)n <= 0 || i >= n || c->r[30] != 4u * i || n > 0x10000u || !span_in_ram(tab, 4u * n))
        return;
    const uint8_t *p = ppc_mem + (tab & PPC_RAM_MASK);
    for (; i < n; i++) {
        int32_t v = (int32_t)sv_ld32(p + 4u * i);
        if (v > 0 || v == -1 || v == -2)
            break;
    }
    c->r[29] = i;
    c->r[30] = 4u * i;
}
