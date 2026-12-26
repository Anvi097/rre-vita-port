/*
 * Native MPEG-1 slice decoding for the movies (Sofdec: MOVIE.AFS, ENDING.SFD).
 *
 * The game's movie library decodes a picture slice by slice. The picture header
 * parser (8022DC40) picks the slice decoder by picture type and stores it at
 * state+0x298: 8022C3A0 for I pictures, 8022BDF4 for P, 8022B618 for B. Each one
 * parses macroblocks and, through per-macroblock callbacks, decodes coefficients
 * (8023D430 / 80234D68, about 4,000 unrolled instructions each), runs the float
 * IDCT (802275D4), builds predictions (80234614, 8023398C) and stores the blocks
 * (802349DC, 80234398, 80233FA0). This file replaces the three slice decoders with
 * one host routine that does all of that, producing the same bytes:
 *
 *  - coefficients: the game's integer dequantisation (intra (2|l|qW)>>4, non-intra
 *    ((2|l|+1)qW)>>4, then (x-1)|1 and the sign), times the game's per-position
 *    float prescale, placed through the game's scan table; the intra DC as
 *    (float)(predictor) times the float at 8030B1E8. These streams code the DC at
 *    11-bit precision (sizes up to 11, predictor reset 1024), so its sizes come
 *    from the game's DC tables. Tables, matrices and constants are read from
 *    guest memory, so they are the game's own; the other VLCs are MPEG-1's.
 *  - IDCT: the same single-precision AAN arithmetic as native_802275D4, in the
 *    same order, with the same rounding constants.
 *  - prediction: MPEG-1 half-pel averages (a+b+1)>>1 and (a+b+c+d+2)>>2; the
 *    blocks: clamp(res), clamp(pred + res), clamp((f + b + 1 + 2 res) / 2), which
 *    is what the GQR-scaled float stores compute for these value ranges.
 *  - stream: the same calls into the stream joint (get, unget, release) at the
 *    same points, the same final calls (80221E7C, 8022D7A8), and the same state
 *    fields left behind (macroblock address, quantiser, DC predictors, ...).
 *
 * It runs only for the configuration the movies use (checked on every call: GQRs,
 * decode mode fields, frames in RAM); otherwise the translated original runs.
 *
 * RRE_HLE_CHECK=1 (PC): each slice is first decoded natively into copies of the
 * output planes without touching the stream, then the original runs, and the two
 * pictures and stream positions are compared and mismatches logged (slices where
 * the stream ring wraps are skipped). RRE_MPEG_HASH (PC, below) logs a hash per
 * picture, to compare whole runs of the two decoders.
 */
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "hle.h"

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define MPEG_NEON 1
#endif

void o_8022C3A0(Cpu *c);
void o_8022BDF4(Cpu *c);
void o_8022B618(Cpu *c);
void f_80221E7C(Cpu *c);
void f_8022D7A8(Cpu *c);

/* ---- guest memory, main RAM only ---- */
static inline uint8_t *M(uint32_t a) { return ppc_mem + (a & PPC_RAM_MASK); }
static inline uint32_t rd32(uint32_t a) { uint32_t v; memcpy(&v, M(a), 4); return __builtin_bswap32(v); }
static inline void wr32(uint32_t a, uint32_t v) { v = __builtin_bswap32(v); memcpy(M(a), &v, 4); }
static inline float ldf(uint32_t a) { uint32_t v = rd32(a); float f; memcpy(&f, &v, 4); return f; }
static inline double ldd(uint32_t a)
{
    uint64_t v;
    memcpy(&v, M(a), 8);
    v = __builtin_bswap64(v);
    double d;
    memcpy(&d, &v, 8);
    return d;
}
#define RAM(a) PPC_IS_RAM(a)
/* a span [a, a + n) inside main RAM, with room for 8-byte reads past it */
static inline int ram_span(uint32_t a, uint32_t n)
{
    return RAM(a) && n < PPC_MEM_SIZE && (a & PPC_RAM_MASK) + (uint64_t)n + 64 <= PPC_MEM_SIZE;
}

/* Truncate toward zero, saturate to int32, NaN -> 0 (fctiwz, vcvt.s32.f32) */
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
static inline int clamp8(int v) { return v < 0 ? 0 : v > 255 ? 255 : v; }

/* ======================================================================= */
/* VLC tables (ISO/IEC 11172-2 annex B), built on first use                  */
/* ======================================================================= */
typedef struct {
    const char *code; /* bits, spaces ignored */
    int16_t v;
} Code;

enum { MBA_STUFF = 34, MBA_ESC = 35 };
static const Code mba_codes[] = {
    {"1", 1},              {"011", 2},            {"010", 3},            {"0011", 4},
    {"0010", 5},           {"0001 1", 6},         {"0001 0", 7},         {"0000 111", 8},
    {"0000 110", 9},       {"0000 1011", 10},     {"0000 1010", 11},     {"0000 1001", 12},
    {"0000 1000", 13},     {"0000 0111", 14},     {"0000 0110", 15},     {"0000 0101 11", 16},
    {"0000 0101 10", 17},  {"0000 0101 01", 18},  {"0000 0101 00", 19},  {"0000 0100 11", 20},
    {"0000 0100 10", 21},  {"0000 0100 011", 22}, {"0000 0100 010", 23}, {"0000 0100 001", 24},
    {"0000 0100 000", 25}, {"0000 0011 111", 26}, {"0000 0011 110", 27}, {"0000 0011 101", 28},
    {"0000 0011 100", 29}, {"0000 0011 011", 30}, {"0000 0011 010", 31}, {"0000 0011 001", 32},
    {"0000 0011 000", 33}, {"0000 0001 111", MBA_STUFF}, {"0000 0001 000", MBA_ESC},
};
/* macroblock_type as flags: quant 0x10, forward 0x08, backward 0x04, pattern 0x02, intra 0x01 */
static const Code mbt_i[] = {{"1", 0x01}, {"01", 0x11}};
static const Code mbt_p[] = {{"1", 0x0A},     {"01", 0x02},     {"001", 0x08},     {"0001 1", 0x01},
                             {"0001 0", 0x1A}, {"0000 1", 0x12}, {"0000 01", 0x11}};
static const Code mbt_b[] = {{"10", 0x0C},     {"11", 0x0E},      {"010", 0x04},     {"011", 0x06},
                             {"0010", 0x08},   {"0011", 0x0A},    {"0001 1", 0x01},  {"0001 0", 0x1E},
                             {"0000 11", 0x1A}, {"0000 10", 0x16}, {"0000 01", 0x11}};
static const Code cbp_codes[] = {
    {"111", 60},        {"1101", 4},        {"1100", 8},        {"1011", 16},       {"1010", 32},
    {"1001 1", 12},     {"1001 0", 48},     {"1000 1", 20},     {"1000 0", 40},     {"0111 1", 28},
    {"0111 0", 44},     {"0110 1", 52},     {"0110 0", 56},     {"0101 1", 1},      {"0101 0", 61},
    {"0100 1", 2},      {"0100 0", 62},     {"0011 11", 24},    {"0011 10", 36},    {"0011 01", 3},
    {"0011 00", 63},    {"0010 111", 5},    {"0010 110", 9},    {"0010 101", 17},   {"0010 100", 33},
    {"0010 011", 6},    {"0010 010", 10},   {"0010 001", 18},   {"0010 000", 34},   {"0001 1111", 7},
    {"0001 1110", 11},  {"0001 1101", 19},  {"0001 1100", 35},  {"0001 1011", 13},  {"0001 1010", 49},
    {"0001 1001", 21},  {"0001 1000", 41},  {"0001 0111", 14},  {"0001 0110", 50},  {"0001 0101", 22},
    {"0001 0100", 42},  {"0001 0011", 15},  {"0001 0010", 51},  {"0001 0001", 23},  {"0001 0000", 43},
    {"0000 1111", 25},  {"0000 1110", 37},  {"0000 1101", 26},  {"0000 1100", 38},  {"0000 1011", 29},
    {"0000 1010", 45},  {"0000 1001", 53},  {"0000 1000", 57},  {"0000 0111", 30},  {"0000 0110", 46},
    {"0000 0101", 54},  {"0000 0100", 58},  {"0000 0011 1", 31}, {"0000 0011 0", 47}, {"0000 0010 1", 55},
    {"0000 0010 0", 59}, {"0000 0001 1", 27}, {"0000 0001 0", 39},
};
/* motion_code magnitude; a sign bit follows every code but "1" (1 = negative) */
static const Code mv_codes[] = {
    {"1", 0},             {"01", 1},            {"001", 2},           {"0001", 3},          {"0000 11", 4},
    {"0000 101", 5},      {"0000 100", 6},      {"0000 011", 7},      {"0000 0101 1", 8},   {"0000 0101 0", 9},
    {"0000 0100 1", 10},  {"0000 0100 01", 11}, {"0000 0100 00", 12}, {"0000 0011 11", 13}, {"0000 0011 10", 14},
    {"0000 0011 01", 15}, {"0000 0011 00", 16},
};

/* dct_coeff_next: run, level (a sign bit follows); EOB "10", escape "0000 01" */
typedef struct {
    const char *code;
    uint8_t run, level;
} Rl;
static const Rl dct_codes[] = {
    {"11", 0, 1},
    {"011", 1, 1},
    {"0100", 0, 2},
    {"0101", 2, 1},
    {"0010 1", 0, 3},
    {"0011 1", 3, 1},
    {"0011 0", 4, 1},
    {"0001 10", 1, 2},
    {"0001 11", 5, 1},
    {"0001 01", 6, 1},
    {"0001 00", 7, 1},
    {"0000 110", 0, 4},
    {"0000 100", 2, 2},
    {"0000 111", 8, 1},
    {"0000 101", 9, 1},
    {"0010 0110", 0, 5},
    {"0010 0001", 0, 6},
    {"0010 0101", 1, 3},
    {"0010 0100", 3, 2},
    {"0010 0111", 10, 1},
    {"0010 0011", 11, 1},
    {"0010 0010", 12, 1},
    {"0010 0000", 13, 1},
    {"0000 0010 10", 0, 7},
    {"0000 0011 00", 1, 4},
    {"0000 0010 11", 2, 3},
    {"0000 0011 11", 4, 2},
    {"0000 0010 01", 5, 2},
    {"0000 0011 10", 14, 1},
    {"0000 0011 01", 15, 1},
    {"0000 0010 00", 16, 1},
    {"0000 0001 1101", 0, 8},
    {"0000 0001 1000", 0, 9},
    {"0000 0001 0011", 0, 10},
    {"0000 0001 0000", 0, 11},
    {"0000 0001 1011", 1, 5},
    {"0000 0001 0100", 2, 4},
    {"0000 0001 1100", 3, 3},
    {"0000 0001 0010", 4, 3},
    {"0000 0001 1110", 6, 2},
    {"0000 0001 0101", 7, 2},
    {"0000 0001 0001", 8, 2},
    {"0000 0001 1111", 17, 1},
    {"0000 0001 1010", 18, 1},
    {"0000 0001 1001", 19, 1},
    {"0000 0001 0111", 20, 1},
    {"0000 0001 0110", 21, 1},
    {"0000 0000 1101 0", 0, 12},
    {"0000 0000 1100 1", 0, 13},
    {"0000 0000 1100 0", 0, 14},
    {"0000 0000 1011 1", 0, 15},
    {"0000 0000 1011 0", 1, 6},
    {"0000 0000 1010 1", 1, 7},
    {"0000 0000 1010 0", 2, 5},
    {"0000 0000 1001 1", 3, 4},
    {"0000 0000 1001 0", 5, 3},
    {"0000 0000 1000 1", 9, 2},
    {"0000 0000 1000 0", 10, 2},
    {"0000 0000 1111 1", 22, 1},
    {"0000 0000 1111 0", 23, 1},
    {"0000 0000 1110 1", 24, 1},
    {"0000 0000 1110 0", 25, 1},
    {"0000 0000 1101 1", 26, 1},
    {"0000 0000 0111 11", 0, 16},
    {"0000 0000 0111 10", 0, 17},
    {"0000 0000 0111 01", 0, 18},
    {"0000 0000 0111 00", 0, 19},
    {"0000 0000 0110 11", 0, 20},
    {"0000 0000 0110 10", 0, 21},
    {"0000 0000 0110 01", 0, 22},
    {"0000 0000 0110 00", 0, 23},
    {"0000 0000 0101 11", 0, 24},
    {"0000 0000 0101 10", 0, 25},
    {"0000 0000 0101 01", 0, 26},
    {"0000 0000 0101 00", 0, 27},
    {"0000 0000 0100 11", 0, 28},
    {"0000 0000 0100 10", 0, 29},
    {"0000 0000 0100 01", 0, 30},
    {"0000 0000 0100 00", 0, 31},
    {"0000 0000 0011 000", 0, 32},
    {"0000 0000 0010 111", 0, 33},
    {"0000 0000 0010 110", 0, 34},
    {"0000 0000 0010 101", 0, 35},
    {"0000 0000 0010 100", 0, 36},
    {"0000 0000 0010 011", 0, 37},
    {"0000 0000 0010 010", 0, 38},
    {"0000 0000 0010 001", 0, 39},
    {"0000 0000 0010 000", 0, 40},
    {"0000 0000 0011 111", 1, 8},
    {"0000 0000 0011 110", 1, 9},
    {"0000 0000 0011 101", 1, 10},
    {"0000 0000 0011 100", 1, 11},
    {"0000 0000 0011 011", 1, 12},
    {"0000 0000 0011 010", 1, 13},
    {"0000 0000 0011 001", 1, 14},
    {"0000 0000 0001 0011", 1, 15},
    {"0000 0000 0001 0010", 1, 16},
    {"0000 0000 0001 0001", 1, 17},
    {"0000 0000 0001 0000", 1, 18},
    {"0000 0000 0001 0100", 6, 3},
    {"0000 0000 0001 1010", 11, 2},
    {"0000 0000 0001 1001", 12, 2},
    {"0000 0000 0001 1000", 13, 2},
    {"0000 0000 0001 0111", 14, 2},
    {"0000 0000 0001 0110", 15, 2},
    {"0000 0000 0001 0101", 16, 2},
    {"0000 0000 0001 1111", 27, 1},
    {"0000 0000 0001 1110", 28, 1},
    {"0000 0000 0001 1101", 29, 1},
    {"0000 0000 0001 1100", 30, 1},
    {"0000 0000 0001 1011", 31, 1},
};

/* Small tables: entry = value << 8 | length (0 = invalid) */
static uint16_t t_mba[2048], t_mbt[4][64], t_cbp[512], t_mv[1024];
/* Coefficient tables: entry = run << 11 | level << 5 | length (level 0: run 1 = EOB,
 * run 2 = escape). A: codes up to 10 bits, by the top 10 bits. B: codes starting
 * with seven zeros (12..16 bits), by the next 9 bits. */
enum { RL_EOB = 1, RL_ESC = 2 };
static uint16_t t_dct_a[1024], t_dct_b[512];
static int tables_ok = -1;

static int parse_code(const char *s, uint32_t *val)
{
    int n = 0;
    uint32_t v = 0;
    for (; *s; s++)
        if (*s == '0' || *s == '1')
            v = v << 1 | (uint32_t)(*s - '0'), n++;
    *val = v;
    return n;
}
/* Fill every index of a table of `bits` index bits that starts with the code, after
 * dropping `skip` leading bits (which must be zero). Returns 0 on a clash. */
static int fill(uint16_t *tab, int bits, int skip, const char *code, uint16_t entry, int len_field_bits)
{
    uint32_t v;
    int n = parse_code(code, &v);
    if (n - skip > bits || n <= skip || (v >> (n - skip)) != 0)
        return 0;
    int free_bits = bits - (n - skip);
    uint32_t base = (v & ((1u << (n - skip)) - 1u)) << free_bits;
    uint16_t lenmask = (uint16_t)((1u << len_field_bits) - 1u);
    for (uint32_t i = 0; i < (1u << free_bits); i++) {
        if (tab[base + i] & lenmask)
            return 0;
        tab[base + i] = entry;
    }
    return 1;
}
static int build_small(uint16_t *tab, int bits, const Code *codes, int n)
{
    for (int i = 0; i < n; i++) {
        uint32_t v;
        int len = parse_code(codes[i].code, &v);
        if (!fill(tab, bits, 0, codes[i].code, (uint16_t)(codes[i].v << 8 | len), 8))
            return 0;
    }
    return 1;
}
static int build_tables(void)
{
    int ok = build_small(t_mba, 11, mba_codes, sizeof mba_codes / sizeof *mba_codes);
    ok &= build_small(t_mbt[1], 6, mbt_i, 2);
    ok &= build_small(t_mbt[2], 6, mbt_p, 7);
    ok &= build_small(t_mbt[3], 6, mbt_b, 11);
    ok &= build_small(t_cbp, 9, cbp_codes, sizeof cbp_codes / sizeof *cbp_codes);
    ok &= build_small(t_mv, 10, mv_codes, sizeof mv_codes / sizeof *mv_codes);
    ok &= fill(t_dct_a, 10, 0, "10", (uint16_t)(RL_EOB << 11 | 2), 5);
    ok &= fill(t_dct_a, 10, 0, "0000 01", (uint16_t)(RL_ESC << 11 | 6), 5);
    for (size_t i = 0; i < sizeof dct_codes / sizeof *dct_codes; i++) {
        uint32_t v;
        int len = parse_code(dct_codes[i].code, &v);
        uint16_t e = (uint16_t)(dct_codes[i].run << 11 | dct_codes[i].level << 5 | len);
        ok &= len <= 10 ? fill(t_dct_a, 10, 0, dct_codes[i].code, e, 5) : fill(t_dct_b, 9, 7, dct_codes[i].code, e, 5);
    }
    return ok;
}

/* ======================================================================= */
/* Decoder state                                                             */
/* ======================================================================= */
typedef struct {
    float k[12];   /* IDCT pairs K1..K6 */
    double dc_cmp; /* DC-only rounding */
    float dc_half;
} IdctK;

typedef struct {
    Cpu *c;
    uint32_t st, obj;
    int dry; /* check mode: no guest calls or state writes */
    /* stream: bit position relative to the chunk start ptr */
    uint32_t ptr, bpos;
    /* picture */
    int type, mbw, mbh, maxmb;
    int rsize[2], fullpel[2];
    uint8_t *out[3];
    const uint8_t *ref[2][3];
    int stride[3];
    uint8_t scan[64], wi[64], wn[64];
    const uint8_t *dcl, *dcc; /* the game's DC size tables, 1024 bytes each */
    float pre[64], kdc;
    IdctK ik;
    /* slice */
    int q, mba, flags, err;
    int pmv[2][2], mv[2][2];
    int dcp[3];
    unsigned coded_mbs, mbs;
} Mpv;

/* ---- bit reader over guest memory (reads may run past the chunk, as the guest's do) ---- */
static inline uint32_t peek(const Mpv *d, int n)
{
    const uint8_t *p = M(d->ptr + (d->bpos >> 3));
    uint64_t v;
    memcpy(&v, p, 8);
    v = __builtin_bswap64(v) << (d->bpos & 7);
    return (uint32_t)(v >> (64 - n));
}
static inline void skip(Mpv *d, int n) { d->bpos += (uint32_t)n; }
static inline uint32_t getbits(Mpv *d, int n)
{
    uint32_t v = peek(d, n);
    skip(d, n);
    return v;
}
static inline int vlc(Mpv *d, const uint16_t *tab, int bits)
{
    uint16_t e = tab[peek(d, bits)];
    if (!(e & 0xFF)) {
        d->err = 1;
        return -1;
    }
    skip(d, e & 0xFF);
    return e >> 8;
}

/* ======================================================================= */
/* IDCT: native_802275D4's arithmetic on host floats                         */
/* ======================================================================= */
#ifdef MPEG_NEON
typedef float32x2_t P;
#define padd vadd_f32
#define psub vsub_f32
#define pmul vmul_f32
static inline P psel(P x, P a, P b) { return vbsl_f32(vcge_f32(x, vdup_n_f32(0.0f)), a, b); }
static inline P pmk(float a, float b) { return (P){a, b}; }
static inline float pa(P x) { return vget_lane_f32(x, 0); }
static inline float pb(P x) { return vget_lane_f32(x, 1); }
static inline P pl(const float *f) { return vld1_f32(f); }
#else
typedef struct { float a, b; } P;
static inline P padd(P x, P y) { return (P){x.a + y.a, x.b + y.b}; }
static inline P psub(P x, P y) { return (P){x.a - y.a, x.b - y.b}; }
static inline P pmul(P x, P y) { return (P){x.a * y.a, x.b * y.b}; }
static inline P psel(P x, P a, P b) { return (P){x.a >= 0.0f ? a.a : b.a, x.b >= 0.0f ? a.b : b.b}; }
static inline P pmk(float a, float b) { return (P){a, b}; }
static inline float pa(P x) { return x.a; }
static inline float pb(P x) { return x.b; }
static inline P pl(const float *f) { return (P){f[0], f[1]}; }
#endif
static inline int16_t s16(float v)
{
    int32_t i = trunc_sat(v);
    return (int16_t)(i < -32768 ? -32768 : i > 32767 ? 32767 : i);
}

static void idct_dc(const IdctK *k, float x, int16_t *out)
{
    float v = (double)x < k->dc_cmp ? x - k->dc_half : k->dc_half + x;
    int16_t s = (int16_t)trunc_sat(v);
    for (int i = 0; i < 64; i++)
        out[i] = s;
}
/* The same IDCT four values at a time. The paired-single code works on pairs
 * {even, odd} with constants K = {Ka, Kb}; here a vector holds two such pairs,
 * {even, odd, even, odd}, with constants {Ka, Kb, Ka, Kb}, so every value goes
 * through the same operations in the same order as in idct_pairs. Pass 1 takes two
 * rows of 16 inputs at once; pass 2 four adjacent columns of the transposed
 * intermediate. On the Vita the operations are NEON intrinsics (GCC does not use
 * NEON for plain float vectors, as NEON flushes denormals; the pair code used NEON
 * too); on PC, GCC vector types (SSE), which RRE_HLE_CHECK compares with the game. */
#ifdef MPEG_NEON
typedef float32x4_t v4f;
#define ADD vaddq_f32
#define SUB vsubq_f32
#define MUL vmulq_f32
static inline v4f v4ld(const float *p) { return vld1q_f32(p); }
static inline v4f v4pairs(const float *a, const float *b) { return vcombine_f32(vld1_f32(a), vld1_f32(b)); }
static inline v4f v4k(const float *k) { float32x2_t x = vld1_f32(k); return vcombine_f32(x, x); }
/* o + (o >= 0 ? K5 : K6), then s16 (truncate, saturate, NaN -> 0): vcvt does the
 * first two and NaN, the saturating narrow clamps to int16 */
static inline void v4out(v4f o, v4f K5, v4f K6, int16_t *out)
{
    v4f v = vaddq_f32(o, vbslq_f32(vcgeq_f32(o, vdupq_n_f32(0.0f)), K5, K6));
    vst1_s16(out, vqmovn_s32(vcvtq_s32_f32(v)));
}
#else
typedef float v4f __attribute__((vector_size(16)));
typedef int32_t v4i __attribute__((vector_size(16)));
#define ADD(a, b) ((a) + (b))
#define SUB(a, b) ((a) - (b))
#define MUL(a, b) ((a) * (b))
static inline v4f v4ld(const float *p) { v4f v; memcpy(&v, p, 16); return v; }
static inline v4f v4pairs(const float *a, const float *b) { return (v4f){a[0], a[1], b[0], b[1]}; }
static inline v4f v4k(const float *k) { return (v4f){k[0], k[1], k[0], k[1]}; }
static inline void v4out(v4f o, v4f K5, v4f K6, int16_t *out)
{
    v4i ge = o >= (v4f){0, 0, 0, 0}; /* psel: x >= 0 ? K5 : K6 (NaN: K6) */
    v4f v = o + (v4f)((ge & (v4i)K5) | (~ge & (v4i)K6));
    for (int i = 0; i < 4; i++)
        out[i] = s16(v[i]);
}
#endif

static void idct_full(const IdctK *k, const float *in, int16_t *out)
{
    v4f K1 = v4k(k->k), K2 = v4k(k->k + 2), K3 = v4k(k->k + 4), K4 = v4k(k->k + 6);
    v4f K5 = v4k(k->k + 8), K6 = v4k(k->k + 10);
    float tmp[64];
    for (int h = 0; h < 2; h++) { /* input rows j = 2h, 2h + 1: tmp rows 4h .. 4h + 3 */
        const float *s0 = in + 32 * h, *s1 = s0 + 16;
        v4f p0 = v4pairs(s0, s1), p7 = v4pairs(s0 + 2, s1 + 2), p8 = v4pairs(s0 + 4, s1 + 4);
        v4f p9 = v4pairs(s0 + 6, s1 + 6), p10 = v4pairs(s0 + 8, s1 + 8), p11 = v4pairs(s0 + 10, s1 + 10);
        v4f p12 = v4pairs(s0 + 12, s1 + 12), p13 = v4pairs(s0 + 14, s1 + 14);
        v4f a31 = SUB(p8, p12), a12 = ADD(p8, p12), a8 = SUB(p0, p10);
        a31 = MUL(a31, K1);
        v4f a10 = ADD(p0, p10);
        a31 = SUB(a31, a12);
        v4f a0 = SUB(a10, a12);
        a12 = ADD(a10, a12);
        a10 = SUB(a8, a31);
        a31 = ADD(a8, a31);
        v4f b8 = SUB(p11, p9), b9 = ADD(p11, p9), b11 = SUB(p7, p13), b13 = ADD(p7, p13);
        v4f b7 = SUB(b13, b9);
        b9 = ADD(b13, b9);
        b13 = SUB(b8, b11);
        b11 = MUL(b11, K3);
        b8 = MUL(b8, K2);
        b13 = MUL(b13, K4);
        b7 = MUL(b7, K1);
        b11 = SUB(b11, b13);
        b8 = SUB(b8, b13);
        v4f c13 = SUB(a12, b9);
        b11 = SUB(b11, b9);
        v4f c9 = ADD(a12, b9);
        b7 = SUB(b7, b11);
        v4f c12 = SUB(a31, b11), c11 = ADD(a31, b11);
        b8 = SUB(b8, b7);
        v4f c31 = SUB(a0, b8), c8 = ADD(a0, b8), c0 = SUB(a10, b7), c7 = ADD(a10, b7);
        v4f col[8] = {c9, c11, c7, c8, c31, c0, c12, c13}; /* column n, rows 4h .. 4h + 3 */
        float cm[8][4];
        memcpy(cm, col, sizeof cm);
        for (int i = 0; i < 4; i++)
            for (int n = 0; n < 8; n++)
                tmp[(4 * h + i) * 8 + n] = cm[n][i];
    }
    for (int j2 = 0; j2 < 8; j2 += 4) { /* columns j2 .. j2 + 3 */
        const float *t = tmp + j2;
        v4f q0 = v4ld(t), q1 = v4ld(t + 8), q2 = v4ld(t + 16), q3 = v4ld(t + 24);
        v4f q4 = v4ld(t + 32), q5 = v4ld(t + 40), q6 = v4ld(t + 48), q7 = v4ld(t + 56);
        v4f f10 = SUB(q2, q6), f13 = ADD(q2, q6), f12 = SUB(q0, q4);
        f10 = MUL(f10, K1);
        v4f f31 = ADD(q0, q4);
        f10 = SUB(f10, f13);
        v4f f0 = SUB(f31, f13);
        f13 = ADD(f31, f13);
        f31 = SUB(f12, f10);
        f10 = ADD(f12, f10);
        v4f g12 = SUB(q5, q3), g9 = ADD(q5, q3), g8 = SUB(q1, q7), g7 = ADD(q1, q7);
        v4f g11 = SUB(g7, g9);
        g9 = ADD(g7, g9);
        g7 = SUB(g12, g8);
        g8 = MUL(g8, K3);
        g12 = MUL(g12, K2);
        g7 = MUL(g7, K4);
        g11 = MUL(g11, K1);
        g8 = SUB(g8, g7);
        g12 = SUB(g12, g7);
        v4f o7 = SUB(f13, g9);
        g8 = SUB(g8, g9);
        v4f o0 = ADD(f13, g9);
        g11 = SUB(g11, g8);
        v4f o6 = SUB(f10, g8), o1 = ADD(f10, g8);
        g12 = SUB(g12, g11);
        v4f o4 = SUB(f0, g12), o3 = ADD(f0, g12), o5 = SUB(f31, g11), o2 = ADD(f31, g11);
        v4out(o0, K5, K6, out + j2);
        v4out(o1, K5, K6, out + 8 + j2);
        v4out(o2, K5, K6, out + 16 + j2);
        v4out(o3, K5, K6, out + 24 + j2);
        v4out(o4, K5, K6, out + 32 + j2);
        v4out(o5, K5, K6, out + 40 + j2);
        v4out(o6, K5, K6, out + 48 + j2);
        v4out(o7, K5, K6, out + 56 + j2);
    }
}
#undef ADD
#undef SUB
#undef MUL

/* The paired-single form (kept as the reference: RRE_HLE_CHECK runs both) */
static void __attribute__((unused)) idct_pairs(const IdctK *k, const float *in, int16_t *out)
{
    P K1 = pl(k->k), K2 = pl(k->k + 2), K3 = pl(k->k + 4), K4 = pl(k->k + 6), K5 = pl(k->k + 8), K6 = pl(k->k + 10);
    float tmp[64];
    for (int j = 0; j < 4; j++) {
        const float *s = in + 16 * j;
        P p0 = pl(s), p7 = pl(s + 2), p8 = pl(s + 4), p9 = pl(s + 6), p10 = pl(s + 8), p11 = pl(s + 10),
          p12 = pl(s + 12), p13 = pl(s + 14);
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
    for (int j = 0; j < 4; j++) {
        const float *t = tmp + 2 * j;
#define TQ(n) pmk(t[8 * (n)], t[8 * (n) + 1])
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
        for (int r = 0; r < 8; r++) {
            P v = padd(o[r], psel(o[r], K5, K6));
            out[8 * r + 2 * j] = s16(pa(v));
            out[8 * r + 2 * j + 1] = s16(pb(v));
        }
    }
}

/* ======================================================================= */
/* Blocks                                                                     */
/* ======================================================================= */
/* Coefficients of one block into coef (zeroed by the caller); returns 1 if any
 * coefficient other than position 0 was set, -1 on a bitstream error. */
static int read_block(Mpv *d, int b, int intra, float *coef)
{
    int i, ac = 0;
    if (intra) {
        /* the game's DC size tables (top 10 bits -> size << 4 | length): these
         * streams code the DC at 11-bit precision, sizes up to 11 */
        uint8_t e = (b < 4 ? d->dcl : d->dcc)[peek(d, 10)];
        int size = e >> 4;
        if (!(e & 15) || size > 11)
            return -1;
        skip(d, e & 15);
        int diff = 0;
        if (size) {
            uint32_t bits = getbits(d, size);
            diff = (bits >> (size - 1)) ? (int)bits : (int)bits - (1 << size) + 1;
        }
        int ci = b < 4 ? 0 : b - 3;
        d->dcp[ci] += diff;
        coef[0] = (float)d->dcp[ci] * d->kdc;
        i = 0;
    } else {
        i = -1;
        if (peek(d, 1)) { /* first coefficient: "1s" is run 0, level 1 */
            skip(d, 1);
            int neg = (int)getbits(d, 1);
            i = 0;
            int pos = d->scan[0];
            int x = (3 * d->q * d->wn[pos]) >> 4;
            int m = (x - 1) | 1;
            coef[pos] = (float)(neg ? -m : m) * d->pre[pos];
            ac |= pos != 0;
        }
    }
    const uint8_t *w = intra ? d->wi : d->wn;
    for (;;) {
        uint32_t p16 = peek(d, 16);
        uint16_t e = p16 >= 0x200 ? t_dct_a[p16 >> 6] : t_dct_b[p16 & 0x1FF];
        int len = e & 31, run = e >> 11, level = (e >> 5) & 63;
        if (!len)
            return -1;
        skip(d, len);
        if (level == 0) {
            if (run == RL_EOB)
                break;
            /* escape: 6-bit run, 8- or 16-bit level */
            run = (int)getbits(d, 6);
            int l8 = (int)getbits(d, 8);
            if (l8 == 0)
                level = (int)getbits(d, 8);
            else if (l8 == 128)
                level = (int)getbits(d, 8) - 256;
            else
                level = (int8_t)l8;
        } else if (getbits(d, 1)) {
            level = -level;
        }
        i += run + 1;
        if (i > 63)
            return -1;
        int pos = d->scan[i];
        int mag = level < 0 ? -level : level;
        int x = intra ? (2 * mag * d->q * w[pos]) >> 4 : ((2 * mag + 1) * d->q * w[pos]) >> 4;
        int m = (x - 1) | 1;
        coef[pos] = (float)(level < 0 ? -m : m) * d->pre[pos];
        ac |= pos != 0;
    }
    return ac;
}

/* Half-pel prediction of a w x h block into dst (stride ds) */
static void mc(uint8_t *dst, int ds, const uint8_t *ref, int rs, int x, int y, int hx, int hy, int w, int h)
{
    const uint8_t *s = ref + (ptrdiff_t)y * rs + x;
#ifdef MPEG_NEON
    /* rounding halving add = (a + b + 1) >> 1; four-way: widen, add, (sum + 2) >> 2 */
    if ((w == 16 || w == 8) && (hx || hy)) {
        for (int r = 0; r < h; r++, s += rs, dst += ds)
            for (int i = 0; i < w; i += 8) {
                uint8x8_t p = vld1_u8(s + i);
                uint8x8_t v;
                if (hx && !hy)
                    v = vrhadd_u8(p, vld1_u8(s + i + 1));
                else if (!hx)
                    v = vrhadd_u8(p, vld1_u8(s + i + rs));
                else {
                    uint16x8_t t = vaddl_u8(p, vld1_u8(s + i + 1));
                    t = vaddq_u16(t, vaddl_u8(vld1_u8(s + i + rs), vld1_u8(s + i + rs + 1)));
                    v = vrshrn_n_u16(t, 2);
                }
                vst1_u8(dst + i, v);
            }
        return;
    }
#endif
    if (!hx && !hy) {
        for (int r = 0; r < h; r++, s += rs, dst += ds)
            memcpy(dst, s, (size_t)w);
    } else if (hx && !hy) {
        for (int r = 0; r < h; r++, s += rs, dst += ds)
            for (int i = 0; i < w; i++)
                dst[i] = (uint8_t)((s[i] + s[i + 1] + 1) >> 1);
    } else if (!hx) {
        for (int r = 0; r < h; r++, s += rs, dst += ds)
            for (int i = 0; i < w; i++)
                dst[i] = (uint8_t)((s[i] + s[i + rs] + 1) >> 1);
    } else {
        for (int r = 0; r < h; r++, s += rs, dst += ds)
            for (int i = 0; i < w; i++)
                dst[i] = (uint8_t)((s[i] + s[i + 1] + s[i + rs] + s[i + rs + 1] + 2) >> 2);
    }
}
/* Prediction of the whole macroblock from reference dir: Y 16x16 at 0, Cb 8x8 at
 * 256, Cr 8x8 at 320 (strides 16 and 8) */
static void predict(const Mpv *d, int dir, const int *mv, int mbx, int mby, uint8_t *pred)
{
    int mx = mv[0], my = mv[1];
    mc(pred, 16, d->ref[dir][0], d->stride[0], mbx * 16 + (mx >> 1), mby * 16 + (my >> 1), mx & 1, my & 1, 16, 16);
    int cx = mx / 2, cy = my / 2;
    for (int p = 1; p < 3; p++)
        mc(pred + 256 + 64 * (p - 1), 8, d->ref[dir][p], d->stride[p], mbx * 8 + (cx >> 1), mby * 8 + (cy >> 1),
           cx & 1, cy & 1, 8, 8);
}

/* Destination of block b of the macroblock */
static inline uint8_t *blk_dst(const Mpv *d, int b, int mbx, int mby, int *stride)
{
    if (b < 4) {
        *stride = d->stride[0];
        return d->out[0] + (ptrdiff_t)(mby * 16 + (b >> 1) * 8) * d->stride[0] + mbx * 16 + (b & 1) * 8;
    }
    *stride = d->stride[b - 3];
    return d->out[b - 3] + (ptrdiff_t)(mby * 8) * d->stride[b - 3] + mbx * 8;
}
static inline const uint8_t *blk_pred(const uint8_t *pred, int b, int *ps)
{
    if (b < 4) {
        *ps = 16;
        return pred + (b >> 1) * 128 + (b & 1) * 8;
    }
    *ps = 8;
    return pred + 256 + 64 * (b - 4);
}

/* Block stores: clamp8(res), clamp8(pred + res), and the rounded average of two
 * predictions. NEON: saturating narrow (int16 -> 0..255), saturating int16 add
 * (pred + res outside int16 saturates, then clamps to the same 0 or 255), rounding
 * halving add ((a + b + 1) >> 1). */
static inline void store_res(uint8_t *dst, int ds, const int16_t *res)
{
    for (int r = 0; r < 8; r++, dst += ds)
#ifdef MPEG_NEON
        vst1_u8(dst, vqmovun_s16(vld1q_s16(res + 8 * r)));
#else
        for (int i = 0; i < 8; i++)
            dst[i] = (uint8_t)clamp8(res[8 * r + i]);
#endif
}
static inline void store_pred_res(uint8_t *dst, int ds, const uint8_t *a, int ps, const int16_t *res)
{
    for (int r = 0; r < 8; r++, dst += ds, a += ps)
#ifdef MPEG_NEON
        vst1_u8(dst, vqmovun_s16(vqaddq_s16(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(a))), vld1q_s16(res + 8 * r))));
#else
        for (int i = 0; i < 8; i++)
            dst[i] = (uint8_t)clamp8(a[i] + res[8 * r + i]);
#endif
}
static inline void avg8x8(uint8_t *out, const uint8_t *a, const uint8_t *b, int ps)
{
    for (int r = 0; r < 8; r++, out += 8, a += ps, b += ps)
#ifdef MPEG_NEON
        vst1_u8(out, vrhadd_u8(vld1_u8(a), vld1_u8(b)));
#else
        for (int i = 0; i < 8; i++)
            out[i] = (uint8_t)((a[i] + b[i] + 1) >> 1);
#endif
}

/* ---- macroblocks: parsed in stream order, rebuilt in parallel ----
 *
 * One call of the slice decoder decodes a whole picture. The game's thread reads
 * the bitstream (sequential by nature) into a record per macroblock: position,
 * prediction directions and vectors, and the dequantised coefficients of each
 * coded block. Helper threads (the Vita's other two cores) take the records and
 * rebuild the macroblocks: IDCT, prediction from the reference pictures, stores.
 * A macroblock writes only its own pixels of the output picture and reads only the
 * reference pictures, which this picture does not change, so the order does not
 * matter and the result is the same bytes. The game's own code (callbacks, stream
 * calls) runs only after every published macroblock is finished. */
typedef struct {
    float coef[6][64];
    int mv[2][2];
    int16_t mbx, mby;
    uint8_t intra, fwd, bwd, nb; /* nb: blocks to rebuild (fewer after a bitstream error) */
    uint8_t coded[6], ac[6];
} MbRec;

static void rebuild_mb(const Mpv *d, const MbRec *m)
{
    int16_t res[64];
    uint8_t pf[384], pbk[384];
    int mbx = m->mbx, mby = m->mby, intra = m->intra, fwd = m->fwd, bwd = m->bwd;
    if (fwd)
        predict(d, 0, m->mv[0], mbx, mby, pf);
    if (bwd)
        predict(d, 1, m->mv[1], mbx, mby, pbk);
    for (int b = 0; b < m->nb; b++) {
        int coded = m->coded[b];
        int ds, ps = 0;
        uint8_t *dst = blk_dst(d, b, mbx, mby, &ds);
        if (coded) {
            if (m->ac[b])
                idct_full(&d->ik, m->coef[b], res);
            else
                idct_dc(&d->ik, m->coef[b][0], res);
        }
        if (intra) {
            store_res(dst, ds, res);
            continue;
        }
        const uint8_t *a;
        uint8_t avg[64];
        if (fwd && bwd) {
            /* clamp8((a + b + 1 + 2 res) / 2) = clamp8(((a + b + 1) >> 1) + res): for
             * t >= 0, t / 2 = t >> 1 and (x + 2 res) >> 1 = (x >> 1) + res; for t < 0
             * both sides clamp to 0 */
            const uint8_t *pa_ = blk_pred(pf, b, &ps), *pb_ = blk_pred(pbk, b, &ps);
            avg8x8(avg, pa_, pb_, ps);
            a = avg, ps = 8;
        } else {
            a = blk_pred(fwd ? pf : pbk, b, &ps);
        }
        if (coded)
            store_pred_res(dst, ds, a, ps, res);
        else
            for (int r = 0; r < 8; r++, dst += ds, a += ps)
                memcpy(dst, a, 8);
    }
}

/* The ring of records and the helper threads. One mutex guards the counters:
 * published (pub), claimed (next) and finished (fin) macroblocks; slot i % MB_RING
 * holds macroblock i, free again once it is finished (busy[] clear). */
#define MB_RING    256 /* room for the game thread to read ahead while the helpers rebuild */
#define MB_HELPERS 2
#define MB_BATCH   8
static MbRec           mb_ring[MB_RING] __attribute__((aligned(16)));
static uint8_t         mb_busy[MB_RING];
static const Mpv      *mb_d; /* the picture being decoded; read-only for the helpers */
static unsigned        mb_pub, mb_next, mb_fin, mb_sleepers;
static int             mb_helpers = -1; /* started: -1 not yet */
static pthread_mutex_t mb_mx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  mb_work = PTHREAD_COND_INITIALIZER, mb_freed = PTHREAD_COND_INITIALIZER;

/* Condition waits are timed: on the Vita a wake-up can be missed (see the colour
 * conversion in hle_movie.c), and every wait here re-checks its condition */
static void mb_timed_wait(pthread_cond_t *cv, int ms)
{
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    t.tv_nsec += ms * 1000000L;
    t.tv_sec += t.tv_nsec / 1000000000L;
    t.tv_nsec %= 1000000000L;
    pthread_cond_timedwait(cv, &mb_mx, &t);
}

/* Claim up to max published macroblocks, rebuild them, mark them finished. Called
 * with mb_mx held; returns with it held. */
volatile uint64_t rre_movie_mb_rebuilt[2];

static int mb_run_some(unsigned max, int helper)
{
    unsigned first = mb_next, n = mb_pub - mb_next;
    if (n > max)
        n = max;
    if (!n)
        return 0;
    mb_next += n;
    const Mpv *d = mb_d;
    pthread_mutex_unlock(&mb_mx);
    for (unsigned i = 0; i < n; i++)
        rebuild_mb(d, &mb_ring[(first + i) % MB_RING]);
    pthread_mutex_lock(&mb_mx);
    for (unsigned i = 0; i < n; i++)
        mb_busy[(first + i) % MB_RING] = 0;
    mb_fin += n;
    rre_movie_mb_rebuilt[helper] += n;
    pthread_cond_broadcast(&mb_freed);
    return 1;
}

static void *mb_helper(void *arg)
{
    rre_host_thread_start((int)(intptr_t)arg); /* Vita: cores 1 and 2 */
    pthread_mutex_lock(&mb_mx);
    for (;;) {
        if (!mb_run_some(MB_BATCH, 1)) {
            mb_sleepers++;
            mb_timed_wait(&mb_work, 5);
            mb_sleepers--;
        }
    }
    return NULL;
}

static void mb_start_helpers(void)
{
    mb_helpers = 0;
    for (int i = 0; i < MB_HELPERS; i++) {
        pthread_t t;
        pthread_attr_t at;
        pthread_attr_init(&at);
        pthread_attr_setstacksize(&at, 64 * 1024);
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        intptr_t role = i == 0 ? RRE_THREAD_HELPER_CORE2 : RRE_THREAD_HELPER_CORE1;
        if (pthread_create(&t, &at, mb_helper, (void *)role) == 0)
            mb_helpers++;
        pthread_attr_destroy(&at);
    }
}

/* The record for the next macroblock: waits for its slot (rebuilding on this
 * thread meanwhile, so it also works with no helpers) */
static unsigned mb_filled; /* records filled but not yet published (game thread only) */
static MbRec *mb_slot(void)
{
    pthread_mutex_lock(&mb_mx);
    unsigned s = (mb_pub + mb_filled) % MB_RING;
    rre_host_wait = "macroblock ring slot";
    while (mb_busy[s])
        if (!mb_run_some(MB_BATCH, 0)) {
            uint64_t w0 = ppc_timebase();
            mb_timed_wait(&mb_freed, 1);
            rre_movie_mb_wait_tb += ppc_timebase() - w0;
        }
    rre_host_wait = NULL;
    pthread_mutex_unlock(&mb_mx);
    return &mb_ring[s];
}
/* Records are made visible to the helpers MB_BATCH at a time (fewer lock rounds
 * and wake-ups); mb_drain publishes the rest */
static void mb_flush(void)
{
    if (!mb_filled)
        return;
    pthread_mutex_lock(&mb_mx);
    for (unsigned i = 0; i < mb_filled; i++)
        mb_busy[(mb_pub + i) % MB_RING] = 1;
    mb_pub += mb_filled;
    mb_filled = 0;
    if (mb_sleepers)
        pthread_cond_broadcast(&mb_work);
    pthread_mutex_unlock(&mb_mx);
}
static void mb_publish(void)
{
    if (++mb_filled >= MB_BATCH)
        mb_flush();
}
/* Every published macroblock finished (before the game's code runs again) */
static void mb_drain(void)
{
    mb_flush();
    pthread_mutex_lock(&mb_mx);
    rre_host_wait = "macroblock helpers to finish";
    while (mb_fin != mb_pub)
        if (!mb_run_some(MB_BATCH, 0)) { /* a batch at a time: the helpers share the tail */
            uint64_t w0 = ppc_timebase();
            mb_timed_wait(&mb_freed, 1);
            rre_movie_mb_wait_tb += ppc_timebase() - w0;
        }
    rre_host_wait = NULL;
    pthread_mutex_unlock(&mb_mx);
}

/* One macroblock with flags d->flags and coded-block pattern cbp (after the
 * vectors are decoded): its coefficients are read now and it is rebuilt by a
 * helper. Returns 0 on a bitstream error (the blocks before it are still built,
 * as the game's decoder would have stored them). */
static int decode_mb(Mpv *d, int cbp)
{
    MbRec *m = mb_slot();
    m->mbx = (int16_t)(d->mba % d->mbw), m->mby = (int16_t)(d->mba / d->mbw);
    int intra = d->flags & 1;
    m->intra = (uint8_t)intra;
    m->fwd = !intra && ((d->flags & 8) || d->type == 2);
    m->bwd = !intra && (d->flags & 4) != 0;
    memcpy(m->mv, d->mv, sizeof m->mv);
    int ok = 1;
    m->nb = 6;
    for (int b = 0; b < 6; b++) {
        int coded = intra || (cbp & (32 >> b));
        m->coded[b] = (uint8_t)coded;
        if (coded) {
            memset(m->coef[b], 0, sizeof m->coef[b]);
            int ac = read_block(d, b, intra, m->coef[b]);
            if (ac < 0) {
                m->nb = (uint8_t)b;
                ok = 0;
                break;
            }
            m->ac[b] = (uint8_t)ac;
        }
    }
    mb_publish();
    return ok;
}

static void read_mv(Mpv *d, int dir)
{
    int r = d->rsize[dir], f = 1 << r;
    for (int k = 0; k < 2; k++) {
        int mc_ = vlc(d, t_mv, 10);
        if (mc_ < 0)
            return;
        if (mc_ && getbits(d, 1))
            mc_ = -mc_;
        int delta = mc_;
        if (f != 1 && mc_ != 0) {
            int rr = (int)getbits(d, r);
            delta = ((abs(mc_) - 1) << r) + rr + 1;
            if (mc_ < 0)
                delta = -delta;
        }
        int v = d->pmv[dir][k] + delta;
        if (v > 16 * f - 1)
            v -= 32 * f;
        else if (v < -16 * f)
            v += 32 * f;
        d->pmv[dir][k] = v;
        d->mv[dir][k] = v << d->fullpel[dir];
    }
}

/* ======================================================================= */
/* Stream joint calls (the guest's own get / unget / release)                */
/* ======================================================================= */
static void sj_call(Cpu *c, uint32_t obj, uint32_t slot, uint32_t r4, uint32_t r5, uint32_t r6)
{
    c->r[3] = obj, c->r[4] = r4, c->r[5] = r5, c->r[6] = r6;
    ppc_call(c, rd32(rd32(obj) + slot));
}
/* Split off the consumed bytes, put the rest back and release the consumed part
 * (8022C6DC..8022C748 / 8022C628..8022C66C) */
static void sj_release(Mpv *d, uint32_t tmp)
{
    Cpu *c = d->c;
    uint32_t chunk = d->st + 0x12C8;
    c->r[3] = chunk, c->r[4] = d->bpos >> 3, c->r[5] = chunk, c->r[6] = tmp;
    f_80221E7C(c);
    sj_call(c, d->obj, 0x20, 0, chunk, 0);
    sj_call(c, d->obj, 0x1C, 1, tmp, 0);
}
static void sj_get(Mpv *d)
{
    sj_call(d->c, d->obj, 0x18, 1, 0x7FFFFFFFu, d->st + 0x12C8);
}

/* ======================================================================= */
/* Setup and the slice loop                                                   */
/* ======================================================================= */
static int setup(Cpu *c, Mpv *d, int type)
{
    if (tables_ok < 0) {
        tables_ok = build_tables();
        if (!tables_ok)
            rre_log("mpeg: VLC tables failed to build; using the game's decoder\n");
    }
    if (!tables_ok)
        return 0;
    uint32_t st = c->r[3], obj = c->r[4];
    if (!ram_span(st, 0x1400) || !RAM(obj) || !RAM(rd32(obj)))
        return 0;
    if ((int)rd32(st + 0x1E8) != type || rd32(st + 0x19C) != 0 || rd32(st + 0x1A0) != 0 || rd32(st + 0x1A8) != 3)
        return 0;
    if (c->gqr[0] != 0 || c->gqr[3] != 0x00070004u || c->gqr[4] != 0x00040004u || c->gqr[5] != 0x3F073F04u ||
        c->gqr[7] != 0x00070007u)
        return 0;
    memset(d, 0, sizeof *d);
    d->c = c, d->st = st, d->obj = obj, d->type = type;
    d->mbw = (int)rd32(st + 0x1D8), d->mbh = (int)rd32(st + 0x1DC);
    d->maxmb = (int)rd32(st + 0x310);
    if (d->mbw <= 0 || d->mbw > 64 || d->mbh <= 0 || d->mbh > 64 || d->maxmb != d->mbw * d->mbh - 1)
        return 0;
    /* frames: {Cb, Cr, Y, C stride << 16 | Y stride}; output 0x268, forward 0x238, backward 0x248 */
    static const uint32_t slot[3] = {0x268, 0x238, 0x248};
    uint32_t fr[3][3];
    for (int s = 0; s < 3; s++) {
        uint32_t base = st + slot[s], strides = rd32(base + 12);
        int ys = (int)(strides & 0xFFFF), cs = (int)(strides >> 16);
        if (s == 0) {
            d->stride[0] = ys, d->stride[1] = d->stride[2] = cs;
            if (ys < d->mbw * 16 || cs < d->mbw * 8)
                return 0;
        } else if (ys != d->stride[0] || cs != d->stride[1]) {
            return 0;
        }
        fr[s][0] = rd32(base + 8), fr[s][1] = rd32(base), fr[s][2] = rd32(base + 4);
        for (int p = 0; p < 3; p++) {
            uint32_t n = (uint32_t)d->stride[p] * (uint32_t)(d->mbh * (p ? 8 : 16));
            /* references: a margin for vectors that reach a little outside */
            uint32_t a = s ? fr[s][p] - 2u * (uint32_t)d->stride[p] - 32u : fr[s][p];
            if (!ram_span(a, n + (s ? 4u * (uint32_t)d->stride[p] + 64u : 0u)))
                return 0;
        }
    }
    for (int p = 0; p < 3; p++) {
        d->out[p] = M(fr[0][p]);
        d->ref[0][p] = M(fr[1][p]);
        d->ref[1][p] = M(fr[2][p]);
    }
    d->rsize[0] = (int)rd32(st + 0x2C8), d->fullpel[0] = (int)rd32(st + 0x2C4) & 1;
    d->rsize[1] = (int)rd32(st + 0x2EC), d->fullpel[1] = (int)rd32(st + 0x2E8) & 1;
    if ((type >= 2 && (d->rsize[0] < 0 || d->rsize[0] > 6)) || (type == 3 && (d->rsize[1] < 0 || d->rsize[1] > 6)))
        return 0;
    /* the game's tables: scan order (state+0x2C), matrices, prescale (state+0x34) */
    uint32_t scan = rd32(st + 0x2C), pre = rd32(st + 0x34), dcl = rd32(st + 0x12F8), dcc = rd32(st + 0x12FC);
    if (!ram_span(scan, 64) || !ram_span(pre, 256) || !ram_span(dcl, 1024) || !ram_span(dcc, 1024))
        return 0;
    d->dcl = M(dcl), d->dcc = M(dcc);
    for (int i = 0; i < 64; i++) {
        d->scan[i] = *M(scan + (uint32_t)i);
        if (d->scan[i] > 63)
            return 0;
        d->wi[i] = *M(st + 0xC40 + (uint32_t)i);
        d->wn[i] = *M(st + 0xC80 + (uint32_t)i);
        d->pre[i] = ldf(pre + 4u * (uint32_t)i);
    }
    d->kdc = ldf(0x8030B1E8u);
    for (int i = 0; i < 12; i++)
        d->ik.k[i] = ldf(0x8038D7B8u + 4u * (uint32_t)i);
    d->ik.dc_cmp = ldd(0x8030AE40u);
    d->ik.dc_half = ldf(0x8030AE38u);
    /* slice state left by 8022D284 */
    d->q = (int)rd32(st + 0x2C0);
    d->mba = (int)rd32(st + 0x30C);
    for (int i = 0; i < 3; i++)
        d->dcp[i] = (int)rd32(st + 0x31C + 4u * (uint32_t)i);
    return 1;
}

/* Skipped macroblocks before d->mba + inc (P: zero vector forward; B: the previous
 * macroblock's prediction) */
static void skip_mbs(Mpv *d, int from, int to)
{
    int keep_mba = d->mba, keep_flags = d->flags;
    if (d->type == 2) {
        d->pmv[0][0] = d->pmv[0][1] = d->mv[0][0] = d->mv[0][1] = 0;
        d->flags = 0x08;
    } else {
        d->flags &= 0x0C;
    }
    for (int a = from; a < to; a++) {
        d->mba = a;
        decode_mb(d, 0);
        d->mbs++;
    }
    d->dcp[0] = d->dcp[1] = d->dcp[2] = 1024;
    d->mba = keep_mba, d->flags = keep_flags;
}

/* Event checks inside a picture: the decoder runs 15-20 ms a picture on the Vita
 * with no event check, and the game's music is streamed by its 5 ms audio
 * interrupts: after such a gap it mixed several frames back to back before its
 * stream could be refilled, and the music was cut. Every 8 macroblocks, if the
 * last check was over 2 ms ago, this checks (delivering interrupts, maybe
 * running other guest threads; the interrupt path saves and restores the whole
 * CPU state). Off when results are compared (RRE_HLE_CHECK) or with
 * RRE_SLICE_NOPOLL=1. */
static int slice_poll_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *a = getenv("RRE_HLE_CHECK"), *b = getenv("RRE_SLICE_NOPOLL");
        on = !(a && *a == '1') && !(b && *b == '1');
    }
    return on;
}
/* Set while a picture is being decoded: another call meanwhile (a guest thread
 * that ran at an event check) gets the game's own decoder, never this one's state */
static volatile int slice_active;
volatile uint64_t rre_movie_slice_polls;
volatile uint64_t rre_movie_slow_pictures, rre_movie_longest_tb;

static int decode_slice(Mpv *d)
{
    int poll_on = slice_poll_on() && !d->dry, since_poll = 0;
    Cpu *c = d->c;
    uint32_t st = d->st;
    int first = 1;
    if (mb_helpers < 0)
        mb_start_helpers();
    mb_d = d;
    for (;;) {
        if (peek(d, 23) == 0)
            break;
        int inc = 0, v;
        for (;;) {
            v = vlc(d, t_mba, 11);
            if (v == MBA_STUFF)
                continue;
            if (v == MBA_ESC) {
                inc += 33;
                continue;
            }
            break;
        }
        if (v < 0)
            break;
        inc += v;
        int addr = d->mba + inc;
        if (addr > d->maxmb) {
            d->mba = addr;
            break;
        }
        if (!first && inc > 1 && d->type != 1)
            skip_mbs(d, d->mba + 1, addr);
        first = 0;
        d->mba = addr;
        int fl = vlc(d, t_mbt[d->type], 6);
        if (fl < 0)
            break;
        d->flags = fl;
        if (fl & 0x10)
            d->q = (int)getbits(d, 5);
        if (fl & 0x08)
            read_mv(d, 0);
        if (fl & 0x04)
            read_mv(d, 1);
        int cbp = 0;
        if (fl & 0x02) {
            cbp = vlc(d, t_cbp, 9);
            if (cbp < 0)
                break;
        }
        if (d->err)
            break;
        if (fl & 1) {
            d->pmv[0][0] = d->pmv[0][1] = d->pmv[1][0] = d->pmv[1][1] = 0;
        } else {
            d->dcp[0] = d->dcp[1] = d->dcp[2] = 1024;
            if (d->type == 2 && !(fl & 0x08))
                d->pmv[0][0] = d->pmv[0][1] = d->mv[0][0] = d->mv[0][1] = 0;
        }
        if (!decode_mb(d, cbp))
            break;
        d->mbs++, d->coded_mbs++;
        if (d->dry)
            continue;
        /* the per-macroblock counter and callback (8022C5C0) */
        int32_t n = (int32_t)rd32(st + 0x12F4) - 1;
        wr32(st + 0x12F4, (uint32_t)n);
        if (n <= 0) {
            wr32(st + 0x12F4, rd32(st + 0x1AC));
            mb_drain();
            c->r[3] = rd32(st + 0x1B4);
            ppc_call(c, rd32(st + 0x1B0));
        }
        /* refill when 2 KB or less of the chunk is left (8022C5E8) */
        if ((int32_t)(rd32(st + 0x12CC) - (d->bpos >> 3)) <= 2048) {
            uint32_t keep = d->bpos & 7;
            mb_drain();
            sj_release(d, c->r[1] + 0x10);
            sj_get(d);
            d->ptr = rd32(st + 0x12C8);
            d->bpos = keep;
        }
        if (poll_on && ++since_poll >= 8) {
            since_poll = 0;
            if (rre_sched_poll_due()) {
                rre_movie_slice_polls++;
                ppc_poll(c);
                mb_d = d; /* the helpers' decoder, should anything have touched it */
            }
        }
    }
    mb_drain();
    mb_d = NULL;
    return 1;
}

/* The slice decoder entry: r3 = state, r4 = stream object. Returns 0 to let the
 * original run (nothing touched). */
static int mpeg_slice(Cpu *c, int type)
{
    Mpv d;
    if (slice_active)
        return 0; /* re-entered from an event check: the game's decoder */
    if (!setup(c, &d, type)) {
        static unsigned fallbacks;
        if (fallbacks++ < 4)
            rre_log("movie: a type %d picture is not in the form the native decoder handles; the game's decoder "
                    "runs\n", type);
        return 0;
    }
    uint32_t sp = c->r[1], st = d.st, lr = c->lr;
    uint32_t fr = sp - 0x30u;
    if (!ram_span(fr, 0x30))
        return 0;
    wr32(fr, sp);
    c->r[1] = fr;
    sj_get(&d);
    d.ptr = rd32(st + 0x12C8), d.bpos = rd32(st + 0x12D0) & 7;
    if (!ram_span(d.ptr, 0x10000)) {
        /* cannot happen with the game's buffers; finish as an empty slice */
        rre_log("mpeg: stream at %08X outside RAM\n", d.ptr);
    } else {
        slice_active = 1;
        uint64_t t0 = ppc_timebase();
        decode_slice(&d);
        uint64_t dt = ppc_timebase() - t0;
        if (dt > 40500000u / 30u)
            rre_movie_slow_pictures++; /* longer than a frame of the movie */
        if (dt > rre_movie_longest_tb)
            rre_movie_longest_tb = dt;
        slice_active = 0;
    }
    static unsigned slices, errs;
    if (slices++ == 0)
        rre_log("movie: native MPEG-1 slice decoder in use\n");
    if (d.err && errs++ < 8)
        rre_log("movie: bitstream error in a type %d picture at macroblock %d\n", type, d.mba);
    rre_movie_mbs += d.mbs;
    /* end of slice (8022C6DC): leave the bit offset, release, find the next code */
    wr32(st + 0x12D0, d.bpos & 7);
    sj_release(&d, c->r[1] + 0x8);
    wr32(st + 0x30C, (uint32_t)d.mba);
    wr32(st + 0x2C0, (uint32_t)d.q);
    wr32(st + 0x314, (uint32_t)d.flags);
    for (int i = 0; i < 3; i++)
        wr32(st + 0x31C + 4u * (uint32_t)i, (uint32_t)d.dcp[i]);
    for (int dir = 0; dir < 2; dir++)
        for (int k = 0; k < 2; k++) {
            wr32(st + (dir ? 0x2E8u : 0x2C4u) + 0x10u + 4u * (uint32_t)k, (uint32_t)d.pmv[dir][k]);
            wr32(st + (dir ? 0x2E8u : 0x2C4u) + 0x18u + 4u * (uint32_t)k, (uint32_t)d.mv[dir][k]);
        }
    c->r[3] = d.obj;
    f_8022D7A8(c);
    c->r[1] = sp;
    c->lr = lr;
    return 1;
}

/* ======================================================================= */
#ifdef __vita__
static void slice_timed(Cpu *c, int type, void (*orig)(Cpu *))
{
    uint64_t t0 = ppc_timebase();
    if (!mpeg_slice(c, type))
        orig(c);
    rre_movie_slice_tb += ppc_timebase() - t0;
}
void f_8022C3A0(Cpu *c) { slice_timed(c, 1, o_8022C3A0); }
void f_8022BDF4(Cpu *c) { slice_timed(c, 2, o_8022BDF4); }
void f_8022B618(Cpu *c) { slice_timed(c, 3, o_8022B618); }
#else
static int check = -1;
static int check_on(void)
{
    if (check < 0) {
        const char *e = getenv("RRE_HLE_CHECK");
        check = e && *e == '1';
    }
    return check;
}
/* Decode natively into copies of the output planes without touching the stream,
 * run the original, compare */
static void run_check(Cpu *c, int type, void (*orig)(Cpu *))
{
    static unsigned long long n, bad, skipped, pixels_bad;
    Mpv d;
    if (!setup(c, &d, type)) {
        skipped++;
        orig(c);
        return;
    }
    uint32_t st = d.st;
    size_t sz[3];
    uint8_t *copy[3], *real[3];
    for (int p = 0; p < 3; p++) {
        sz[p] = (size_t)d.stride[p] * (size_t)(d.mbh * (p ? 8 : 16));
        copy[p] = malloc(sz[p]);
        memcpy(copy[p], d.out[p], sz[p]);
        real[p] = d.out[p];
        d.out[p] = copy[p];
    }
    /* {12C8, 12CC} is the part already used (the slice header, released by
     * 8022D284); the slice data starts right after it, 12D0 bits in. The original
     * leaves the same at its end. */
    d.dry = 1;
    d.ptr = rd32(st + 0x12C8) + rd32(st + 0x12CC), d.bpos = rd32(st + 0x12D0) & 7;
    uint32_t start = d.ptr * 8u + d.bpos;
    decode_slice(&d);
    uint32_t my_end = d.ptr * 8u + d.bpos;
    orig(c);
    uint32_t end = (rd32(st + 0x12C8) + rd32(st + 0x12CC)) * 8u + (rd32(st + 0x12D0) & 7);
    /* The stream is a ring: when the original's refills wrapped it, the dry run
     * (which reads straight on) decoded other bytes. Not comparable. */
    static unsigned long long wrapped;
    if (end - start > 0x01000000u) {
        wrapped++;
        if ((wrapped & (wrapped - 1)) == 0)
            rre_log("mpeg-check: %llu slices not compared (stream ring wrapped)\n", wrapped);
        for (int p = 0; p < 3; p++)
            free(copy[p]);
        return;
    }
    n++;
    int diff_px = 0, first_p = -1, first_x = 0, first_y = 0;
    for (int p = 0; p < 3; p++)
        for (size_t i = 0; i < sz[p]; i++)
            if (copy[p][i] != real[p][i]) {
                if (first_p < 0)
                    first_p = p, first_x = (int)(i % (size_t)d.stride[p]), first_y = (int)(i / (size_t)d.stride[p]);
                diff_px++;
            }
    int bad_state = end != my_end || (int)rd32(st + 0x30C) != d.mba || (int)rd32(st + 0x2C0) != d.q;
    if (diff_px || bad_state) {
        bad++;
        pixels_bad += (unsigned long long)diff_px;
        if (bad <= 12) {
            int sh = first_p > 0 ? 3 : 4;
            rre_log("mpeg-check: picture type %d: %d bytes differ (first: plane %d x %d y %d, macroblock %d); "
                    "stream end native %u bits from start, original %u; mb %d/%d q %d/%d; %u mbs, %s\n",
                    type, diff_px, first_p, first_x, first_y,
                    first_p < 0 ? -1 : (first_y >> sh) * d.mbw + (first_x >> sh), my_end - start, end - start,
                    d.mba, (int)rd32(st + 0x30C), d.q, (int)rd32(st + 0x2C0), d.mbs, d.err ? "error" : "ok");
        }
    }
    if ((n & (n - 1)) == 0 && n >= 4)
        rre_log("mpeg-check: %llu slices checked, %llu differ (%llu bytes), %llu not handled\n", n, bad, pixels_bad,
                skipped);
    for (int p = 0; p < 3; p++)
        free(copy[p]);
}
/* RRE_MPEG_HASH=1 logs a hash of each decoded picture; =2 does the same with the
 * game's decoder. Two runs' sequences should match (the check above cannot
 * compare slices where the stream ring wraps; this covers those too). */
static void hash_pic(Cpu *c, uint32_t st, int type)
{
    static unsigned long long n;
    uint32_t base = st + 0x268, strides = rd32(base + 12);
    int mbh = (int)rd32(st + 0x1DC);
    uint64_t h = 1469598103934665603ull;
    uint32_t pl[3] = {rd32(base + 8), rd32(base), rd32(base + 4)};
    for (int p = 0; p < 3; p++) {
        uint32_t s = p ? strides >> 16 : strides & 0xFFFF, sz = s * (uint32_t)(mbh * (p ? 8 : 16));
        const uint8_t *q = M(pl[p]);
        for (uint32_t i = 0; i < sz; i++)
            h = (h ^ q[i]) * 1099511628211ull;
    }
    rre_log("mpeg-hash: %llu type %d tref %u out %08X fwd %08X bwd %08X r3 %X hash %016llX\n", n++, type,
            rd32(st + 0x1E4), pl[0], rd32(st + 0x240), rd32(st + 0x250), c->r[3], (unsigned long long)h);
}
static int hash_mode(void)
{
    static int m = -1;
    if (m < 0) {
        const char *e = getenv("RRE_MPEG_HASH");
        m = e ? atoi(e) : 0;
    }
    return m;
}
static void slice_entry(Cpu *c, int type, void (*orig)(Cpu *))
{
    uint32_t st = c->r[3];
    if (check_on())
        run_check(c, type, orig);
    else {
        uint64_t t0 = ppc_timebase();
        if (hash_mode() == 2 || !mpeg_slice(c, type))
            orig(c);
        rre_movie_slice_tb += ppc_timebase() - t0;
    }
    if (hash_mode())
        hash_pic(c, st, type);
}
void f_8022C3A0(Cpu *c) { slice_entry(c, 1, o_8022C3A0); }
void f_8022BDF4(Cpu *c) { slice_entry(c, 2, o_8022BDF4); }
void f_8022B618(Cpu *c) { slice_entry(c, 3, o_8022B618); }
#endif
