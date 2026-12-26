/*
 * Native versions of the intro movie decoder's hottest routines (about 70% of the
 * Vita's game core while the movie plays). Each computes exactly what the guest
 * code computes: the same single-precision operations in the same order, the same
 * quantised stores (truncate toward zero, clamp, NaN as 0), the same dcbz side
 * effects. They only skip the per-instruction costs of translated code (a range
 * check and byte swap per memory access, a call per quantised load or store).
 *
 *   802275D4  float IDCT (AAN) of the 6 blocks of a macroblock, or a DC-only fill
 *   802349DC  6 blocks of s16 -> u8 through GQR3 (intra blocks)
 *   80234398  6 blocks: copy the prediction, or prediction + residual (GQR3/GQR4)
 *   8025BCF0  YUV 4:2:0 -> GX RGBA8 texture tiles through three float tables
 *   80233FA0  6 blocks: average of two predictions, plus residual (GQR4/GQR5)
 *   8022C770  start-code search in the stream (no float maths; registers and
 *             stack frame as the guest leaves them)
 *
 * Each runs only when its inputs are in main RAM and the GQRs hold the formats it
 * was written for; otherwise the translated original runs. With RRE_HLE_CHECK=1 on
 * PC every call runs both and compares every byte written.
 *
 * On the Vita, IDCT pairs are NEON float32x2 vectors (one per paired single).
 * NEON flushes denormals to zero; IDCT inputs are dequantised integers, so none
 * occur (a denormal could only move a value by far less than the final rounding).
 */
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "hle.h"
#include "gx/gx.h"

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define MOVIE_NEON 1
#endif

void o_802275D4(Cpu *c);
void o_802349DC(Cpu *c);
void o_80234398(Cpu *c);
void o_8025BCF0(Cpu *c);
void o_80233FA0(Cpu *c);

/* ---- guest memory, main RAM only (callers check PPC_IS_RAM first) ---- */
static inline uint8_t *M(uint32_t a) { return ppc_mem + (a & PPC_RAM_MASK); }
static inline uint32_t rd32(uint32_t a) { uint32_t v; memcpy(&v, M(a), 4); return __builtin_bswap32(v); }
static inline uint16_t rd16(uint32_t a) { uint16_t v; memcpy(&v, M(a), 2); return __builtin_bswap16(v); }
static inline float ldf(uint32_t a) { uint32_t v = rd32(a); float f; memcpy(&f, &v, 4); return f; }
static inline void stf(uint32_t a, float f) { uint32_t v; memcpy(&v, &f, 4); v = __builtin_bswap32(v); memcpy(M(a), &v, 4); }
static inline void dcbz(uint32_t a) { memset(M(a & ~31u), 0, 32); }
#define RAM(a) PPC_IS_RAM(a)

/* Truncate toward zero, saturate to int32, NaN -> 0 (as vcvt.s32.f32 does) */
static inline int32_t trunc_sat(float q)
{
#if defined(__arm__) && defined(__VFP_FP__) && !defined(__SOFTFP__)
    int32_t i;
    __asm__("vcvt.s32.f32 %0, %0" : "+t"(q));
    memcpy(&i, &q, 4);
    return i;
#else
    if (q != q)
        return 0;
    if (q >= 2147483648.0f)
        return INT32_MAX;
    if (q <= -2147483648.0f)
        return INT32_MIN;
    return (int32_t)q;
#endif
}
static inline int32_t clampi(int32_t i, int32_t lo, int32_t hi) { return i < lo ? lo : i > hi ? hi : i; }

/* One quantised format of a GQR half: type, and the scale as a float multiplier */
typedef struct {
    uint32_t type;
    float mul;
    int32_t lo, hi;
} Q;
static Q q_load(uint32_t g) { return (Q){(g >> 16) & 7, (float)ppc_psq_pow2m[(g >> 24) & 63], 0, 0}; }
static Q q_store(uint32_t g)
{
    uint32_t t = g & 7;
    Q q = {t, (float)ppc_psq_pow2m[(64 - ((g >> 8) & 63)) & 63], 0, 0};
    q.lo = t == 4 ? 0 : t == 5 ? 0 : t == 6 ? -128 : -32768;
    q.hi = t == 4 ? 255 : t == 5 ? 65535 : t == 6 ? 127 : 32767;
    return q;
}
/* quantised element load: u8 / s8 / s16 (scaling a small integer is exact) */
static inline float ld_q(const Q *q, uint32_t a)
{
    switch (q->type) {
    case 4: return (float)*M(a) * q->mul;
    case 6: return (float)(int8_t)*M(a) * q->mul;
    case 5: return (float)rd16(a) * q->mul;
    default: return (float)(int16_t)rd16(a) * q->mul;
    }
}
static inline int q_size(uint32_t t) { return (t == 4 || t == 6) ? 1 : 2; }
static inline void st_q(const Q *q, uint32_t a, float v)
{
    int32_t i = clampi(trunc_sat(v * q->mul), q->lo, q->hi);
    if (q->type == 4 || q->type == 6) {
        *M(a) = (uint8_t)i;
    } else {
        uint8_t *p = M(a);
        p[0] = (uint8_t)(i >> 8), p[1] = (uint8_t)i;
    }
}
static inline int is_quant(uint32_t t) { return t >= 4; }

/* ======================================================================= */
/* RRE_HLE_CHECK: run native into a copy of the output regions, then the    */
/* original, and compare.                                                    */
/* ======================================================================= */
#ifndef __vita__
typedef struct { uint32_t a, n; } Region;
#define MAX_REGIONS 64
static int check = -1;
static int check_on(void)
{
    if (check < 0) {
        const char *e = getenv("RRE_HLE_CHECK");
        check = e && *e == '1';
    }
    return check;
}
/* Returns 1 if it handled the call (in check mode it always runs the original). */
static int run_checked(Cpu *c, int (*native)(Cpu *), void (*orig)(Cpu *), const Region *r, int nr,
                       const char *name)
{
    static struct { const char *name; unsigned long long n, bad, skipped; } st[8];
    int k = 0;
    while (st[k].name && st[k].name != name)
        k++;
    st[k].name = name;
    size_t total = 0;
    for (int i = 0; i < nr; i++)
        total += r[i].n;
    uint8_t *before = malloc(total), *mine = malloc(total);
    size_t o = 0;
    for (int i = 0; i < nr; i++, o += r[i - 1].n)
        memcpy(before + o, M(r[i].a), r[i].n);
    Cpu tmp = *c, in = *c;
    if (!native(&tmp)) {
        st[k].skipped++;
        free(before), free(mine);
        orig(c);
        return 1;
    }
    /* regions may overlap: take all of the native result before restoring any */
    o = 0;
    for (int i = 0; i < nr; i++, o += r[i - 1].n)
        memcpy(mine + o, M(r[i].a), r[i].n);
    o = 0;
    for (int i = 0; i < nr; i++, o += r[i - 1].n)
        memcpy(M(r[i].a), before + o, r[i].n);
    uint32_t gqr4 = tmp.gqr[4];
    orig(c);
    st[k].n++;
    o = 0;
    int bad = c->gqr[4] != gqr4;
    for (int i = 0; i < nr && !bad; i++, o += r[i - 1].n)
        if (memcmp(mine + o, M(r[i].a), r[i].n)) {
            bad = 1;
            if (st[k].bad < 8)
                for (uint32_t j = 0; j < r[i].n; j++)
                    if (mine[o + j] != *M(r[i].a + j)) {
                        rre_log("hle-check: %s byte %08X (region %d at %08X): native %02X, original %02X; "
                                "r3 %08X r4 %08X r5 %08X gqr3 %08X gqr4 %08X\n",
                                name, r[i].a + j, i, r[i].a, mine[o + j], *M(r[i].a + j), in.r[3], in.r[4],
                                in.r[5], in.gqr[3], in.gqr[4]);
                        for (int b = 0; b < 6 && RAM(in.r[4]); b++)
                            rre_log("   block %d: dst %08X stride %08X\n", b, rd32(in.r[4] + 4 + 8u * b),
                                    rd32(in.r[4] + 8 + 8u * b));
                        break;
                    }
        }
    st[k].bad += bad;
    unsigned long long n = st[k].n;
    if ((n & (n - 1)) == 0 && n >= 64)
        rre_log("hle-check: %s %llu calls checked, %llu mismatches, %llu not handled\n", name, n, st[k].bad,
                st[k].skipped);
    free(before), free(mine);
    return 1;
}
#define DISPATCH(c, native, orig, regions, nr, name)                                                       \
    do {                                                                                                    \
        if (check_on()) {                                                                                   \
            run_checked((c), native, orig, regions, nr, name);                                             \
            return;                                                                                         \
        }                                                                                                   \
    } while (0)
#endif

/* ======================================================================= */
/* 802349DC: r3 = s16 coefficients (6 blocks of 64), r4 + 4 = 6 x {dst, stride} */
/* ======================================================================= */
static int native_802349DC(Cpu *c)
{
    uint32_t src = c->r[3], tab = c->r[4] + 4;
    Q ld = q_load(c->gqr[3]), st = q_store(c->gqr[3]);
    if (!RAM(src) || !RAM(tab) || !is_quant(ld.type) || q_size(ld.type) != 2 || !is_quant(st.type) ||
        q_size(st.type) != 1)
        return 0;
    for (int b = 0; b < 6; b++)
        if (!RAM(rd32(tab + 8u * b)))
            return 0;
    uint32_t dst = 0, stride = 0;
    for (int b = 0; b < 6; b++) {
        dst = rd32(tab + 8u * b), stride = rd32(tab + 8u * b + 4);
        int aligned = (dst & 31) == 0;
        for (int row = 0; row < 8; row++, src += 16, dst += stride) {
            if (aligned)
                dcbz(dst);
            for (int e = 0; e < 8; e++)
                st_q(&st, dst + e, ld_q(&ld, src + 2u * e));
        }
    }
    c->r[0] = 2, c->r[3] = src, c->r[4] = tab + 48, c->r[5] = 0, c->r[6] = stride, c->r[7] = dst;
    c->ctr = 0, c->xer_ca = 1;
    CR0(c, 0u);
    return 1;
}

/* ======================================================================= */
/* 80234398: r3 -> {?, coefficients, prediction}, r4 + 4 = 6 x {dst, stride}, */
/* r5 = coded-block mask (bit 31 first): residual added, else plain copy.     */
/* ======================================================================= */
static int native_80234398(Cpu *c)
{
    uint32_t coef = rd32(c->r[3] + 4), pred = rd32(c->r[3] + 8), tab = c->r[4] + 4, mask = c->r[5];
    Q lc = q_load(c->gqr[3]), lp = q_load(c->gqr[4]), st = q_store(c->gqr[4]);
    if (!RAM(c->r[3]) || !RAM(coef) || !RAM(pred) || !RAM(tab) || !is_quant(lc.type) || !is_quant(lp.type) ||
        q_size(lp.type) != 1 || q_size(lc.type) != 2 || !is_quant(st.type) || q_size(st.type) != 1)
        return 0;
    for (int b = 0; b < 6; b++)
        if (!RAM(rd32(tab + 8u * b)))
            return 0;
    for (int b = 0; b < 6; b++, mask <<= 1) {
        uint32_t dst = rd32(tab + 8u * b), s = rd32(tab + 8u * b + 4);
        int aligned = (dst & 31) == 0;
        if ((int32_t)mask < 0) {
            for (int row = 0; row < 8; row++, coef += 16, pred += 8, dst += s) {
                if (aligned)
                    dcbz(dst);
                for (int e = 0; e < 8; e++)
                    st_q(&st, dst + e, ld_q(&lc, coef + 2u * e) + ld_q(&lp, pred + e));
            }
        } else {
            coef += 0x80;
            s &= ~7u;
            for (int row = 0; row < 8; row++, pred += 8, dst += s) {
                if (aligned)
                    dcbz(dst);
                memmove(M(dst), M(pred), 8);
            }
        }
    }
    c->r[5] = mask, c->r[9] = 6;
    return 1;
}

/* ======================================================================= */
/* 80233FA0: bidirectional blocks. r3 -> {?, coefficients, forward, backward}, */
/* r4 + 4 = 6 x {dst, stride}, r5 = coded-block mask (bit 31 first). Each     */
/* element: (fwd + bwd) + K, + residual when coded; preds through GQR4, the    */
/* residual and the store through GQR5, K = the float at 8030B1D0 (GQR0).      */
/* ======================================================================= */
static int native_80233FA0(Cpu *c)
{
    uint32_t r3 = c->r[3], tab = c->r[4] + 4, mask = c->r[5];
    if (!RAM(r3) || !RAM(tab) || c->gqr[0] != 0)
        return 0;
    uint32_t coef = rd32(r3 + 4), fwd = rd32(r3 + 8), bwd = rd32(r3 + 0xC);
    Q lp = q_load(c->gqr[4]), lr = q_load(c->gqr[5]), st = q_store(c->gqr[5]);
    if (!RAM(coef) || !RAM(fwd) || !RAM(bwd) || !is_quant(lp.type) || q_size(lp.type) != 1 ||
        !is_quant(lr.type) || q_size(lr.type) != 2 || !is_quant(st.type) || q_size(st.type) != 1)
        return 0;
    for (int b = 0; b < 6; b++)
        if (!RAM(rd32(tab + 8u * b)))
            return 0;
    const float K = ldf(0x8030B1D0u);
    uint32_t dst = 0, s = 0;
    for (int b = 0; b < 6; b++, mask <<= 1) {
        dst = rd32(tab + 8u * b), s = rd32(tab + 8u * b + 4);
        int aligned = (dst & 31) == 0, coded = (int32_t)mask < 0;
        for (int row = 0; row < 8; row++, fwd += 8, bwd += 8, dst += s) {
            if (aligned)
                dcbz(dst);
            for (int e = 0; e < 8; e++) {
                float v = ld_q(&lp, fwd + e) + ld_q(&lp, bwd + e);
                v = v + K;
                if (coded)
                    v = v + ld_q(&lr, coef + 2u * e);
                st_q(&st, dst + e, v);
            }
            if (coded)
                coef += 16;
        }
        if (!coded)
            coef += 0x80;
    }
    c->r[0] = 4, c->r[3] = bwd, c->r[4] = dst, c->r[5] = mask, c->r[6] = s, c->r[7] = fwd, c->r[8] = coef;
    c->r[9] = tab + 48, c->r[10] = 6, c->ctr = 0;
    CR0(c, 0u);
    return 1;
}

/* ======================================================================= */
/* 8022C770: r3 = stream, r4 = length, r5 = mask. Looks for MPEG start codes */
/* (00 00 01 xx); each found goes to 8022C95C (r3 = its first byte), and the */
/* first whose class (returned r3) has a bit of the mask is the result: its  */
/* address, or 0 at the end. The guest reads a byte per loop; this skips to  */
/* the next zero byte with memchr. Same stack frame, registers and calls.    */
/* ======================================================================= */
void o_8022C770(Cpu *c);
void f_8022C95C(Cpu *c);
static int native_8022C770(Cpu *c)
{
    uint32_t p = c->r[3], len = c->r[4], mask = c->r[5], end = p + len;
    uint32_t sp = c->r[1], fr = sp - 0x20u;
    if (len >= 0x01000000u || !RAM(fr) || !RAM(sp + 8u))
        return 0;
    if (len && (!RAM(p) || !RAM(end - 1u) || ((end - 1u) & PPC_RAM_MASK) < (p & PPC_RAM_MASK)))
        return 0;
    uint32_t lr = c->lr, r29 = c->r[29], r30 = c->r[30], r31 = c->r[31];
    WR32(fr, sp), WR32(fr + 0x24u, lr), WR32(fr + 0x1Cu, r31), WR32(fr + 0x18u, r30), WR32(fr + 0x14u, r29);
    c->r[1] = fr;
    uint32_t q = p, state = 0, result = 0;
    int found = 0;
    while (q < end) {
        if (state == 0) {
            const uint8_t *z = memchr(M(q), 0, end - q);
            if (!z) {
                q = end;
                break;
            }
            q += (uint32_t)(z - M(q)) + 1u;
            state = 1;
            continue;
        }
        uint8_t b = *M(q);
        q++;
        if (state == 1) {
            state = b == 0 ? 2 : 0;
        } else if (state == 2) {
            state = b == 1 ? 3 : b == 0 ? 2 : 0;
        } else { /* 3: b is the code */
            c->r[29] = q, c->r[30] = mask, c->r[31] = end, c->r[4] = 3;
            c->r[3] = q - 4u;
            f_8022C95C(c);
            c->r[0] = mask & c->r[3];
            if (c->r[0]) {
                CR0(c, c->r[0]);
                result = q - 4u;
                found = 1;
                break;
            }
            state = 0;
        }
    }
    if (!found) {
        cr_cmp_u(c, 0, q, end);
        c->r[4] = state;
    }
    c->r[3] = result;
    c->r[0] = lr, c->lr = lr;
    c->r[29] = r29, c->r[30] = r30, c->r[31] = r31;
    c->r[1] = sp;
    return 1;
}

/* ======================================================================= */
/* 802275D4: r3 = macroblock state, r4 = coded-block mask (bit 31 first)      */
/* ======================================================================= */
#ifdef MOVIE_NEON
typedef float32x2_t P;
#define padd vadd_f32
#define psub vsub_f32
#define pmul vmul_f32
static inline P psel(P x, P a, P b) { return vbsl_f32(vcge_f32(x, vdup_n_f32(0.0f)), a, b); }
static inline P pmk(float a, float b) { return (P){a, b}; }
static inline float pa(P x) { return vget_lane_f32(x, 0); }
static inline float pb(P x) { return vget_lane_f32(x, 1); }
static inline P pld(uint32_t a)
{
    uint8x8_t v = vld1_u8(M(a));
    return vreinterpret_f32_u8(vrev32_u8(v));
}
#else
typedef struct { float a, b; } P;
static inline P padd(P x, P y) { return (P){x.a + y.a, x.b + y.b}; }
static inline P psub(P x, P y) { return (P){x.a - y.a, x.b - y.b}; }
static inline P pmul(P x, P y) { return (P){x.a * y.a, x.b * y.b}; }
static inline P psel(P x, P a, P b) { return (P){x.a >= 0.0f ? a.a : b.a, x.b >= 0.0f ? a.b : b.b}; }
static inline P pmk(float a, float b) { return (P){a, b}; }
static inline float pa(P x) { return x.a; }
static inline float pb(P x) { return x.b; }
static inline P pld(uint32_t a) { return (P){ldf(a), ldf(a + 4)}; }
#endif

static int native_802275D4(Cpu *c)
{
    const uint32_t K = 0x8038D7B8u;
    uint32_t r3 = c->r[3], mask = c->r[4];
    uint32_t coef = rd32(r3 + 0x2C), outs = rd32(r3 + 0x30), tmpb = rd32(r3 + 0x48);
    Q st = q_store(c->gqr[7]);
    if (!RAM(r3) || !RAM(coef) || !RAM(outs) || !RAM(tmpb) || (c->gqr[0] & 0x00070007u) || st.type != 7)
        return 0;
    for (int b = 0; b < 6; b++)
        if (((int32_t)(mask << b) < 0) && !RAM(rd32(outs + 4u * b)))
            return 0;
    P K1 = pld(K), K2 = pld(K + 8), K3 = pld(K + 16), K4 = pld(K + 24), K5 = pld(K + 32), K6 = pld(K + 40);
    const double dc_cmp = U2F(RD64(0x8030AE40u));
    const float dc_half = ldf(0x8030AE38u);
    float tmp[64];
    int tmp_valid = 0;
    for (int b = 0; b < 6; b++, mask <<= 1, coef += 0x100) {
        if ((int32_t)mask >= 0)
            continue;
        uint32_t out = rd32(outs + 4u * b);
        if (*M(r3 + b) == 0) {
            /* DC only: round half away from zero, truncate, fill the block */
            float x = ldf(coef);
            float v = (double)x < dc_cmp ? x - dc_half : dc_half + x;
            int32_t i = FCTIW((double)v, 1);
            uint8_t hi = (uint8_t)(i >> 8), lo = (uint8_t)i, *p = M(out);
            for (int k = 0; k < 64; k++)
                p[2 * k] = hi, p[2 * k + 1] = lo;
            continue;
        }
        /* pass 1: four pairs of rows; output transposed into tmp */
        for (int j = 0; j < 4; j++) {
            uint32_t s = coef + 64u * j;
            P p0 = pld(s), p7 = pld(s + 8), p8 = pld(s + 16), p9 = pld(s + 24), p10 = pld(s + 32), p11 = pld(s + 40),
              p12 = pld(s + 48), p13 = pld(s + 56);
            P a31 = psub(p8, p12), a12 = padd(p8, p12), a8 = psub(p0, p10);
            a31 = pmul(a31, K1);
            P a10 = padd(p0, p10);
            a31 = psub(a31, a12);
            P a0 = psub(a10, a12);
            a12 = padd(a10, a12);
            a10 = psub(a8, a31);
            a31 = padd(a8, a31);
            P b8 = psub(p11, p9), b9 = padd(p11, p9), b11 = psub(p7, p13), b13 = padd(p7, p13);
            P b7 = psub(b13, b9);
            b9 = padd(b13, b9);
            b13 = psub(b8, b11);
            b11 = pmul(b11, K3);
            b8 = pmul(b8, K2);
            b13 = pmul(b13, K4);
            b7 = pmul(b7, K1);
            b11 = psub(b11, b13);
            b8 = psub(b8, b13);
            P c13 = psub(a12, b9);
            b11 = psub(b11, b9);
            P c9 = padd(a12, b9);
            b7 = psub(b7, b11);
            P c12 = psub(a31, b11), c11 = padd(a31, b11);
            b8 = psub(b8, b7);
            P c31 = psub(a0, b8), c8 = padd(a0, b8), c0 = psub(a10, b7), c7 = padd(a10, b7);
            float *t = tmp + 16 * j;
            t[0] = pa(c9), t[1] = pa(c11), t[2] = pa(c7), t[3] = pa(c8);
            t[4] = pa(c31), t[5] = pa(c0), t[6] = pa(c12), t[7] = pa(c13);
            t[8] = pb(c9), t[9] = pb(c11), t[10] = pb(c7), t[11] = pb(c8);
            t[12] = pb(c31), t[13] = pb(c0), t[14] = pb(c12), t[15] = pb(c13);
        }
        tmp_valid = 1;
        /* pass 2: four pairs of columns, rounded and stored as s16 through GQR7 */
        for (int j = 0; j < 4; j++) {
            const float *t = tmp + 2 * j;
#define TQ(k) pmk(t[8 * (k)], t[8 * (k) + 1])
            P q0 = TQ(0), q1 = TQ(1), q2 = TQ(2), q3 = TQ(3), q4 = TQ(4), q5 = TQ(5), q6 = TQ(6), q7 = TQ(7);
#undef TQ
            P f10 = psub(q2, q6), f13 = padd(q2, q6), f12 = psub(q0, q4);
            f10 = pmul(f10, K1);
            P f31 = padd(q0, q4);
            f10 = psub(f10, f13);
            P f0 = psub(f31, f13);
            f13 = padd(f31, f13);
            f31 = psub(f12, f10);
            f10 = padd(f12, f10);
            P g12 = psub(q5, q3), g9 = padd(q5, q3), g8 = psub(q1, q7), g7 = padd(q1, q7);
            P g11 = psub(g7, g9);
            g9 = padd(g7, g9);
            g7 = psub(g12, g8);
            g8 = pmul(g8, K3);
            g12 = pmul(g12, K2);
            g7 = pmul(g7, K4);
            g11 = pmul(g11, K1);
            g8 = psub(g8, g7);
            g12 = psub(g12, g7);
            P o7 = psub(f13, g9);
            g8 = psub(g8, g9);
            P o0 = padd(f13, g9);
            g11 = psub(g11, g8);
            P o6 = psub(f10, g8), o1 = padd(f10, g8);
            g12 = psub(g12, g11);
            P o4 = psub(f0, g12), o3 = padd(f0, g12), o5 = psub(f31, g11), o2 = padd(f31, g11);
            P o[8] = {o0, o1, o2, o3, o4, o5, o6, o7};
            for (int k = 0; k < 8; k++) {
                P r = padd(o[k], psel(o[k], K5, K6));
                uint32_t a = out + 4u * j + 16u * k;
                st_q(&st, a, pa(r));
                st_q(&st, a + 2, pb(r));
            }
        }
    }
    if (tmp_valid)
        for (int i = 0; i < 64; i++)
            stf(tmpb + 4u * i, tmp[i]);
    return 1;
}

/* ======================================================================= */
/* 8025BCF0: r3 = {Y, Cb, Cr, Y stride, C stride}, r4 = {dst, ?, height, width}, */
/* r5 = three tables of 256 x 4 floats (Y, then the two chroma tables).        */
/* ======================================================================= */
static inline uint8_t u8q(float v) { return (uint8_t)clampi(trunc_sat(v), 0, 255); }

/* One row of 4 pixels: ar = {a, r} x 4, gb = {g, b} x 4 */
static inline void yuv_row_scalar(float (*TY)[4], float (*TB)[4], float (*TA)[4], const uint8_t *Y,
                                  const uint8_t *B, const uint8_t *A, uint8_t *ar, uint8_t *gb)
{
    for (int x = 0; x < 4; x++) {
        const float *ty = TY[Y[x]], *ta = TA[A[x >> 1]], *tb = TB[B[x >> 1]];
        float ab = ta[2] + tb[2];
        ar[2 * x] = u8q(ty[0]);
        ar[2 * x + 1] = u8q(ty[1] + ta[1]);
        gb[2 * x] = u8q(ty[1] + ab);
        gb[2 * x + 1] = u8q(ty[1] + tb[3]);
    }
}
/* Three of the four outputs depend on one or two input bytes: alpha on Y, red on
 * (Cr, Y), blue on (Cb, Y). They come from byte tables computed with the same float
 * arithmetic as yuv_row_scalar, rebuilt whenever the game's float tables change
 * (they never do in practice). Green, ty1 + (ta2 + tb2), depends on all three and
 * stays a float add per pixel. */
static struct {
    float   src[3][256][4]; /* the float tables these were built from */
    float   ty1[256], ta2[256], tb2[256];
    uint8_t a[256];
    uint8_t r[256][256]; /* [Cr][Y] */
    uint8_t b[256][256]; /* [Cb][Y] */
    int     built;
} yt;

static void yuv_tables(float (*T)[256][4])
{
    if (yt.built && !memcmp(yt.src, T, sizeof yt.src))
        return;
    memcpy(yt.src, T, sizeof yt.src);
    float(*TY)[4] = T[0], (*TB)[4] = T[1], (*TA)[4] = T[2];
    for (int y = 0; y < 256; y++) {
        yt.ty1[y] = TY[y][1];
        yt.ta2[y] = TA[y][2];
        yt.tb2[y] = TB[y][2];
        yt.a[y] = u8q(TY[y][0]);
    }
    for (int k = 0; k < 256; k++)
        for (int y = 0; y < 256; y++) {
            yt.r[k][y] = u8q(TY[y][1] + TA[k][1]);
            yt.b[k][y] = u8q(TY[y][1] + TB[k][3]);
        }
    yt.built = 1;
}

/* One row of 4 pixels from the byte tables; green as in yuv_row_scalar (with NEON:
 * vcvt truncates and saturates, NaN -> 0, as trunc_sat does, and the saturating
 * narrows clamp to 0..255 as u8q does; NEON flushes denormals, which cannot change
 * a value truncated to an integer). The first 4096 rows are compared with the
 * scalar code and the result logged. */
static inline void yuv_row_fast(const uint8_t *Y, const uint8_t *B, const uint8_t *A, uint8_t *ar, uint8_t *gb)
{
    float ab0 = yt.ta2[A[0]] + yt.tb2[B[0]], ab1 = yt.ta2[A[1]] + yt.tb2[B[1]];
    const uint8_t *r0 = yt.r[A[0]], *r1 = yt.r[A[1]], *b0 = yt.b[B[0]], *b1 = yt.b[B[1]];
#ifdef MOVIE_NEON
    float32x4_t t = vdupq_n_f32(0.0f);
    t = vld1q_lane_f32(&yt.ty1[Y[0]], t, 0);
    t = vld1q_lane_f32(&yt.ty1[Y[1]], t, 1);
    t = vld1q_lane_f32(&yt.ty1[Y[2]], t, 2);
    t = vld1q_lane_f32(&yt.ty1[Y[3]], t, 3);
    float32x4_t ab = vcombine_f32(vdup_n_f32(ab0), vdup_n_f32(ab1));
    uint16x4_t n = vqmovun_s32(vcvtq_s32_f32(vaddq_f32(t, ab)));
    uint8x8_t g8 = vqmovn_u16(vcombine_u16(n, n));
    uint8_t g[8];
    vst1_u8(g, g8);
#else
    uint8_t g[4] = {u8q(yt.ty1[Y[0]] + ab0), u8q(yt.ty1[Y[1]] + ab0), u8q(yt.ty1[Y[2]] + ab1),
                    u8q(yt.ty1[Y[3]] + ab1)};
#endif
    ar[0] = yt.a[Y[0]], ar[1] = r0[Y[0]], ar[2] = yt.a[Y[1]], ar[3] = r0[Y[1]];
    ar[4] = yt.a[Y[2]], ar[5] = r1[Y[2]], ar[6] = yt.a[Y[3]], ar[7] = r1[Y[3]];
    gb[0] = g[0], gb[1] = b0[Y[0]], gb[2] = g[1], gb[3] = b0[Y[1]];
    gb[4] = g[2], gb[5] = b1[Y[2]], gb[6] = g[3], gb[7] = b1[Y[3]];
}

/* A band of 4-pixel rows [from, to) of one conversion */
typedef struct {
    float (*T)[256][4];
    uint32_t ys, cb, cr, d, yrow, cs1, cadv, dstep;
    int32_t  groups, from, to;
    uint32_t *lin; /* the same picture as plain RGBA rows of groups * 4 texels, or NULL */
    const uint8_t *yh, *cbh, *crh; /* copies of the planes (background conversion), or NULL: the game's */
} YuvJob;

static unsigned yuv_selfcheck, yuv_selfbad;

static void yuv_band(const YuvJob *j)
{
    uint32_t yrow = j->yrow;
    for (int32_t row = j->from; row < j->to; row++) {
        uint32_t yy = j->ys + (uint32_t)row * 4u * yrow, bb = j->cb + (uint32_t)row * j->cadv;
        uint32_t aa = j->cr + (uint32_t)row * j->cadv, dd = j->d + (uint32_t)row * j->dstep;
        for (int32_t g = 0; g < j->groups; g++, yy += 4, bb += 2, aa += 2, dd += 64) {
            uint8_t ar[32], gb[32];
            for (int r = 0; r < 4; r++) {
                uint32_t yrow_a = yy + (uint32_t)(r >> 1) * 2u * yrow + (uint32_t)(r & 1) * yrow;
                uint32_t crow = (r >> 1) ? j->cs1 : 0;
                const uint8_t *Y = j->yh ? j->yh + (yrow_a - j->ys) : M(yrow_a);
                const uint8_t *B = j->cbh ? j->cbh + (bb + crow - j->cb) : M(bb + crow);
                const uint8_t *A = j->crh ? j->crh + (aa + crow - j->cr) : M(aa + crow);
                yuv_row_fast(Y, B, A, ar + 8 * r, gb + 8 * r);
            }
            dcbz(dd);
            dcbz(dd + 0x20);
            memcpy(M(dd), ar, 32);
            memcpy(M(dd + 0x20), gb, 32);
            if (j->lin)
                gx_tile_rgba8_to_linear(ar, gb, j->lin + (size_t)row * 16u * (size_t)j->groups + 4u * (size_t)g,
                                        4 * j->groups);
        }
    }
}

/* The first 4096 rows (on the calling thread) are also converted by the scalar
 * code from the float tables, and the result logged */
static void yuv_selftest(const YuvJob *j)
{
    float(*TY)[4] = j->T[0], (*TB)[4] = j->T[1], (*TA)[4] = j->T[2];
    for (int32_t row = j->from; row < j->to && yuv_selfcheck < 4096; row++)
        for (int32_t g = 0; g < j->groups && yuv_selfcheck < 4096; g++)
            for (int r = 0; r < 4 && yuv_selfcheck < 4096; r++) {
                uint32_t yy = j->ys + (uint32_t)row * 4u * j->yrow + 4u * (uint32_t)g;
                uint32_t off = 2u * (uint32_t)g + (uint32_t)row * j->cadv + ((r >> 1) ? j->cs1 : 0);
                const uint8_t *Y = M(yy + (uint32_t)(r >> 1) * 2u * j->yrow + (uint32_t)(r & 1) * j->yrow);
                uint8_t sar[8], sgb[8], far[8], fgb[8];
                yuv_row_scalar(TY, TB, TA, Y, M(j->cb + off), M(j->cr + off), sar, sgb);
                yuv_row_fast(Y, M(j->cb + off), M(j->cr + off), far, fgb);
                yuv_selfbad += memcmp(sar, far, 8) || memcmp(sgb, fgb, 8);
                if (++yuv_selfcheck == 4096)
                    rre_log("movie: colour conversion self-check: 4096 rows, %u differ from the scalar code\n",
                            yuv_selfbad);
            }
}

/* Two helper threads (the Vita's other cores: core 2 otherwise only feeds the
 * audio, core 1 runs the GPU thread, light during the movie) share the bands of
 * each picture with the game's thread. A band is claimed by whoever gets to it
 * first, the game's thread included, so a helper that misses its wake-up (seen on
 * the Vita: a broadcast to two waiting threads did not reach one, and the game
 * waited for that band forever) costs nothing; waits are timed as well. */
#define YW_N     2
/* Small bands, so the thread that finishes first takes more of them: with one
 * band per thread the game's thread waited for the slower helpers (the cores they
 * share with the GPU and audio threads), and conversion took ~10 ms of its time a
 * picture on the Vita where its own third should take ~5 */
#define YW_BANDS 12
static pthread_mutex_t yw_mx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  yw_go = PTHREAD_COND_INITIALIZER, yw_done = PTHREAD_COND_INITIALIZER;
static YuvJob          yw_band[YW_BANDS];
static int             yw_state[YW_BANDS]; /* 0 waiting, 1 being converted, 2 done */
static int             yw_nbands;
static int             yw_started = -1; /* helpers running; -1: not started yet */

/* Wait on cv for at most ms milliseconds (mutex held) */
static void timed_wait(pthread_cond_t *cv, pthread_mutex_t *mx, int ms)
{
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    t.tv_nsec += ms * 1000000L;
    t.tv_sec += t.tv_nsec / 1000000000L;
    t.tv_nsec %= 1000000000L;
    pthread_cond_timedwait(cv, mx, &t);
}

/* Convert one waiting band, if any (mutex held; released while converting) */
volatile uint64_t rre_movie_bands[2];

/* Background conversion: the rewrite to note when its last band is done */
static struct {
    int on;
    uint32_t dst, bytes;
} yw_fin;
volatile int rre_movie_yuv_pending;
volatile uint64_t rre_movie_yuv_t0;

/* yw_mx held, a band just done: if it was the last of a background conversion,
 * hand the picture over and clear the bands */
static void yw_band_done(void)
{
    if (!yw_fin.on)
        return;
    for (int k = 0; k < yw_nbands; k++)
        if (yw_state[k] != 2)
            return;
    yw_fin.on = 0;
    yw_nbands = 0;
    gx_texture_note_rewrite(yw_fin.dst, yw_fin.bytes);
    __atomic_store_n(&rre_movie_yuv_pending, 0, __ATOMIC_RELEASE);
}

static int yw_take_one(int helper)
{
    for (int i = 0; i < yw_nbands; i++)
        if (yw_state[i] == 0) {
            yw_state[i] = 1;
            YuvJob j = yw_band[i];
            pthread_mutex_unlock(&yw_mx);
            yuv_band(&j);
            pthread_mutex_lock(&yw_mx);
            yw_state[i] = 2;
            rre_movie_bands[helper]++;
            yw_band_done();
            pthread_cond_broadcast(&yw_done);
            return 1;
        }
    return 0;
}

static void *yuv_worker(void *arg)
{
    int k = (int)(intptr_t)arg;
    rre_host_thread_start(k == 0 ? RRE_THREAD_HELPER_CORE2 : RRE_THREAD_HELPER_CORE1);
    pthread_mutex_lock(&yw_mx);
    for (;;)
        if (!yw_take_one(1))
            timed_wait(&yw_go, &yw_mx, 5);
    return NULL;
}

/* Returns 1 if the conversion goes on in the background (it notes the rewrite of
 * [fin_dst, fin_dst + fin_bytes) itself when done) */
static int yuv_run(YuvJob *j, int async, uint32_t fin_dst, uint32_t fin_bytes)
{
    if (yw_started < 0) {
        yw_started = 0;
        for (int k = 0; k < YW_N; k++) {
            pthread_t t;
            pthread_attr_t at;
            pthread_attr_init(&at);
            pthread_attr_setstacksize(&at, 64 * 1024);
            pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
            int ok = pthread_create(&t, &at, yuv_worker, (void *)(intptr_t)k) == 0;
            pthread_attr_destroy(&at);
            if (!ok)
                break;
            yw_started++;
        }
    }
    int32_t rows = j->to - j->from;
    int parts = rows < YW_BANDS ? (int)rows : YW_BANDS;
    if (yw_started < 1 || parts < 2) {
        yuv_band(j);
        return 0;
    }
    pthread_mutex_lock(&yw_mx);
    rre_host_wait = "colour conversion bands";
    yw_nbands = parts;
    for (int k = 0; k < parts; k++) {
        yw_band[k] = *j;
        yw_band[k].from = j->from + rows * k / parts;
        yw_band[k].to = j->from + rows * (k + 1) / parts;
        yw_state[k] = 0;
    }
    if (async) {
        yw_fin.on = 1, yw_fin.dst = fin_dst, yw_fin.bytes = fin_bytes;
        rre_movie_yuv_t0 = ppc_timebase();
        __atomic_store_n(&rre_movie_yuv_pending, 1, __ATOMIC_RELEASE);
        pthread_cond_broadcast(&yw_go);
        rre_host_wait = NULL;
        pthread_mutex_unlock(&yw_mx);
        return 1;
    }
    pthread_cond_broadcast(&yw_go);
    for (;;) {
        if (yw_take_one(0))
            continue;
        int busy = 0;
        for (int k = 0; k < yw_nbands; k++)
            busy |= yw_state[k] != 2;
        if (!busy)
            break;
        uint64_t w0 = ppc_timebase();
        timed_wait(&yw_done, &yw_mx, 1); /* a helper is converting a band */
        rre_movie_yuv_wait_tb += ppc_timebase() - w0;
    }
    yw_nbands = 0;
    rre_host_wait = NULL;
    pthread_mutex_unlock(&yw_mx);
    return 0;
}

/* Wait for a background conversion to finish, converting its remaining bands on
 * this thread meanwhile. Game thread. */
void rre_movie_yuv_quiesce(void)
{
    if (!__atomic_load_n(&rre_movie_yuv_pending, __ATOMIC_ACQUIRE))
        return;
    pthread_mutex_lock(&yw_mx);
    rre_host_wait = "background colour conversion";
    while (yw_fin.on) {
        if (yw_take_one(0))
            continue;
        uint64_t w0 = ppc_timebase();
        timed_wait(&yw_done, &yw_mx, 1);
        rre_movie_yuv_wait_tb += ppc_timebase() - w0;
    }
    rre_host_wait = NULL;
    pthread_mutex_unlock(&yw_mx);
}

/* Background conversion: on unless the results are being checked against the
 * game's code (RRE_HLE_CHECK) or RRE_YUV_SYNC=1 asks for it off */
static int yuv_async_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *a = getenv("RRE_HLE_CHECK"), *b = getenv("RRE_YUV_SYNC");
        on = !(a && *a == '1') && !(b && *b == '1');
    }
    return on;
}

/* Copies of the source planes: the game decodes the next picture into the very
 * buffer it just had converted, so a background conversion reads these */
static uint8_t *yuv_copy;
static size_t yuv_copy_cap;

static int native_8025BCF0(Cpu *c)
{
    rre_movie_yuv_quiesce(); /* the previous picture's conversion: its tables, copies and buffers */
    uint32_t r3 = c->r[3], r4 = c->r[4], r5 = c->r[5];
    if (!RAM(r3) || !RAM(r4) || !RAM(r5) || !RAM(r5 + 0x2FFF))
        return 0;
    uint32_t ys = rd32(r3 + 0), cb = rd32(r3 + 4), cr = rd32(r3 + 8);
    int32_t ystride = (int32_t)rd32(r3 + 0xC);
    uint32_t cstride = rd32(r3 + 0x10), dst = rd32(r4 + 0);
    int32_t height = (int32_t)rd32(r4 + 8), width = (int32_t)rd32(r4 + 0xC);
    if (!RAM(ys) || !RAM(cb) || !RAM(cr) || !RAM(dst))
        return 0;
    static float T[3][256][4];
    for (int t = 0; t < 3; t++)
        for (int i = 0; i < 256; i++)
            for (int k = 0; k < 4; k++)
                T[t][i][k] = ldf(r5 + 0x1000u * t + 16u * i + 4u * k);
    yuv_tables(T);
    int32_t groups = ystride / 4, rows4 = height / 4;
    uint32_t q = (uint32_t)ystride >> 2;
    uint32_t yrow = q << 2, cs1 = (cstride >> 1) << 1, cadv = (cstride >> 1) << 2;
    uint32_t dskip = ((((uint32_t)(width - ystride)) << 2) & ~15u) << 2;
    c->gqr[4] = 0x00040004u;
    /* the original advances Y by 3 rows + the groups' 4 bytes (= 4 rows) a band */
    YuvJob j = {T, ys, cb, cr, dst, yrow, cs1, cadv, (uint32_t)groups * 64u + dskip, groups, 0, rows4 > 0 ? rows4 : 0};
    uint32_t out_bytes = (uint32_t)(rows4 > 0 ? rows4 : 0) * j.dstep;
    /* the GPU thread may still be drawing an earlier frame from this buffer: it keeps
     * the last whole picture until the rewrite below (a half-written one showed as a
     * line across the movie) */
    if (out_bytes)
        gx_texture_note_rewrite_begin(dst, out_bytes);
    if (groups > 0 && 3u * yrow + (uint32_t)groups * 4u == 4u * yrow) {
        /* the picture also as plain RGBA for the texture cache (tiles back to back) */
        if (dskip == 0 && out_bytes)
            j.lin = gx_texture_snapshot_buffer(dst, out_bytes, 4 * groups, 4 * rows4);
        if (yuv_selfcheck < 4096)
            yuv_selftest(&j);
        /* In the background: the game decodes the next picture while the helpers
         * convert this one (about 9 ms of the game's thread a picture on the Vita) */
        int async = 0;
        uint32_t ny = (uint32_t)rows4 * 4u * yrow, nc = (uint32_t)rows4 * cadv;
        if (yuv_async_on() && rows4 > 0 && out_bytes && RAM(ys + ny - 1) && RAM(cb + nc - 1) &&
            RAM(cr + nc - 1)) {
            size_t need = (size_t)ny + 2u * (size_t)nc;
            if (need > yuv_copy_cap) {
                free(yuv_copy);
                yuv_copy = malloc(need);
                yuv_copy_cap = yuv_copy ? need : 0;
            }
            if (yuv_copy) {
                memcpy(yuv_copy, M(ys), ny);
                memcpy(yuv_copy + ny, M(cb), nc);
                memcpy(yuv_copy + ny + nc, M(cr), nc);
                j.yh = yuv_copy, j.cbh = yuv_copy + ny, j.crh = yuv_copy + ny + nc;
                async = 1;
                /* RRE_YUV_COPY_CHECK=1 (PC): convert from the copies and from the game's
                 * planes, here and now, and compare the outputs */
                static int cchk = -1;
                static unsigned cn, cbad;
                if (cchk < 0) {
                    const char *v = getenv("RRE_YUV_COPY_CHECK");
                    cchk = v && *v == '1';
                }
                if (cchk && cn < 256) {
                    uint8_t *a = malloc(out_bytes);
                    if (a) {
                        uint32_t *lin = j.lin;
                        j.lin = NULL;
                        yuv_run(&j, 0, 0, 0);
                        memcpy(a, M(dst), out_bytes);
                        YuvJob g = j;
                        g.yh = g.cbh = g.crh = NULL;
                        yuv_run(&g, 0, 0, 0);
                        cbad += memcmp(a, M(dst), out_bytes) != 0;
                        free(a);
                        j.lin = lin;
                    }
                    if (++cn % 64 == 0)
                        rre_log("yuv-copy-check: %u pictures, %u differ\n", cn, cbad);
                }
            }
        }
        if (yuv_run(&j, async, dst, out_bytes))
            return 1; /* the last band notes the rewrite */
    } else { /* a stride not a multiple of 4: bands start where the loop leaves them */
        for (int32_t row = 0; row < rows4; row++) {
            YuvJob one = j;
            one.ys = ys + (uint32_t)row * (3u * yrow + (uint32_t)groups * 4u);
            one.cb = cb + (uint32_t)row * cadv, one.cr = cr + (uint32_t)row * cadv;
            one.d = dst + (uint32_t)row * j.dstep;
            one.from = 0, one.to = groups > 0 ? 1 : 0;
            yuv_band(&one);
        }
    }
    uint32_t d = dst + (uint32_t)(rows4 > 0 ? rows4 : 0) * j.dstep;
    /* The game shows these tiles as a texture without flushing them: tell the
     * texture cache they changed (gx_texture.c, back-off) */
    if (rows4 > 0 && d > dst)
        gx_texture_note_rewrite(dst, d - dst);
    return 1;
}

/* ======================================================================= */
#ifdef __vita__
void f_802349DC(Cpu *c) { rre_movie_mbs++; if (!native_802349DC(c)) o_802349DC(c); }
void f_80234398(Cpu *c) { rre_movie_mbs++; if (!native_80234398(c)) o_80234398(c); }
void f_802275D4(Cpu *c) { if (!native_802275D4(c)) o_802275D4(c); }
void f_8025BCF0(Cpu *c)
{
    uint64_t t0 = ppc_timebase();
    if (!native_8025BCF0(c))
        o_8025BCF0(c);
    rre_movie_yuv_tb += ppc_timebase() - t0;
}
void f_80233FA0(Cpu *c) { rre_movie_mbs++; if (!native_80233FA0(c)) o_80233FA0(c); }
void f_8022C770(Cpu *c) { if (!native_8022C770(c)) o_8022C770(c); }
#else
static int block_regions(uint32_t tab, Region *r)
{
    int n = 0;
    for (int b = 0; b < 6; b++) {
        uint32_t dst = rd32(tab + 8u * b), s = rd32(tab + 8u * b + 4);
        for (int row = 0; row < 8; row++)
            r[n++] = (Region){(dst + row * s) & ~31u, 64};
    }
    return n;
}
void f_802349DC(Cpu *c)
{
    rre_movie_mbs++;
    if (check_on() && RAM(c->r[4])) {
        Region r[48];
        int n = block_regions(c->r[4] + 4, r);
        DISPATCH(c, native_802349DC, o_802349DC, r, n, "fn_802349DC");
    }
    if (!native_802349DC(c))
        o_802349DC(c);
}
void f_80234398(Cpu *c)
{
    rre_movie_mbs++;
    if (check_on() && RAM(c->r[4])) {
        Region r[48];
        int n = block_regions(c->r[4] + 4, r);
        DISPATCH(c, native_80234398, o_80234398, r, n, "fn_80234398");
    }
    if (!native_80234398(c))
        o_80234398(c);
}
void f_802275D4(Cpu *c)
{
    if (check_on() && RAM(c->r[3])) {
        Region r[7];
        int n = 0;
        uint32_t outs = rd32(c->r[3] + 0x30);
        for (int b = 0; b < 6; b++)
            if (RAM(outs) && ((int32_t)(c->r[4] << b) < 0))
                r[n++] = (Region){rd32(outs + 4u * b), 128};
        r[n++] = (Region){rd32(c->r[3] + 0x48), 256};
        DISPATCH(c, native_802275D4, o_802275D4, r, n, "fn_802275D4");
    }
    if (!native_802275D4(c))
        o_802275D4(c);
}
void f_8025BCF0(Cpu *c)
{
    if (check_on() && RAM(c->r[3]) && RAM(c->r[4])) {
        int32_t ystride = (int32_t)rd32(c->r[3] + 0xC), height = (int32_t)rd32(c->r[4] + 8);
        int32_t width = (int32_t)rd32(c->r[4] + 0xC);
        uint32_t dst = rd32(c->r[4]);
        uint32_t span = (uint32_t)(height / 4) * (uint32_t)(width > ystride ? width : ystride) * 16u;
        Region r[1] = {{dst & ~31u, span + 64}};
        if (height > 0 && ystride > 0 && span < 0x400000u)
            DISPATCH(c, native_8025BCF0, o_8025BCF0, r, 1, "fn_8025BCF0");
    }
    uint64_t t0 = ppc_timebase();
    if (!native_8025BCF0(c))
        o_8025BCF0(c);
    rre_movie_yuv_tb += ppc_timebase() - t0;
}
void f_80233FA0(Cpu *c)
{
    rre_movie_mbs++;
    if (check_on() && RAM(c->r[4])) {
        Region r[48];
        int n = block_regions(c->r[4] + 4, r);
        DISPATCH(c, native_80233FA0, o_80233FA0, r, n, "fn_80233FA0");
    }
    if (!native_80233FA0(c))
        o_80233FA0(c);
}
void f_8022C770(Cpu *c)
{
    if (check_on()) {
        static unsigned long long n, bad;
        Cpu tmp = *c;
        int handled = native_8022C770(&tmp);
        o_8022C770(c);
        if (handled) {
            n++;
            if ((tmp.r[3] != c->r[3] || tmp.r[4] != c->r[4] || tmp.r[0] != c->r[0] || tmp.r[1] != c->r[1] ||
                 memcmp(tmp.cr, c->cr, sizeof tmp.cr)) && bad++ < 8)
                rre_log("hle-check: fn_8022C770 native r3 %08X r4 %08X cr %08X, original r3 %08X r4 %08X cr %08X\n",
                        tmp.r[3], tmp.r[4], GETCR(&tmp), c->r[3], c->r[4], GETCR(c));
            if ((n & (n - 1)) == 0 && n >= 64)
                rre_log("hle-check: fn_8022C770 %llu calls checked, %llu mismatches\n", n, bad);
        }
        return;
    }
    if (!native_8022C770(c))
        o_8022C770(c);
}
#endif

/* SFX_CnvFrmArgb8888: one movie picture converted for display (counted only) */
volatile uint64_t rre_movie_pictures, rre_movie_mbs;
volatile uint64_t rre_movie_slice_tb, rre_movie_yuv_tb, rre_movie_yuv_wait_tb, rre_movie_mb_wait_tb;
void o_8022678C(Cpu *c);
void f_8022678C(Cpu *c)
{
    rre_movie_pictures++;
    o_8022678C(c);
}
