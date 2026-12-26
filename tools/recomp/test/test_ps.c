/*
 * Paired-single tests for ppc2c.
 *
 * 1. Runs the game's own paired-single MTX/VEC library functions (translated to C)
 *    on random inputs and compares them with straightforward float maths.
 * 2. Checks the GQR quantisation rules in PSQ_L/PSQ_ST against hand-worked cases.
 *
 * Usage: test_ps <path/to/main.dol>
 */
#include "harness.h"

#define F_IDENTITY  0x80268354u
#define F_CONCAT    0x80268380u
#define F_TRANS     0x8026844Cu
#define F_SCALE     0x80268480u
#define F_MULTVEC   0x80268574u
#define F_VECSUB    0x80268660u
#define F_VECNORM   0x80268684u
#define F_VECDOT    0x802686C8u

#define MA 0x81000000u /* matrices / vectors in emulated memory */
#define MB 0x81000100u
#define MC 0x81000200u
#define MD 0x81000300u

static void put_f(uint32_t a, float v) { uint32_t u; memcpy(&u, &v, 4); WR32(a, u); }
static float get_f(uint32_t a) { uint32_t u = RD32(a); float v; memcpy(&v, &u, 4); return v; }

static void put_mtx(uint32_t a, float m[3][4])
{
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 4; j++)
            put_f(a + 4 * (4 * i + j), m[i][j]);
}
static void rnd_mtx(float m[3][4])
{
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 4; j++)
            m[i][j] = rndf(-100, 100);
}

static int close_to(float got, float want)
{
    float tol = 1e-5f * (fabsf(want) > 1 ? fabsf(want) : 1);
    return fabsf(got - want) <= tol * 64; /* products of values up to 100 */
}

static int mtx_close(uint32_t a, float want[3][4], float *worst)
{
    int ok = 1;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 4; j++) {
            float g = get_f(a + 4 * (4 * i + j));
            if (!close_to(g, want[i][j]))
                ok = 0, *worst = g - want[i][j];
        }
    return ok;
}

static void test_identity(void)
{
    for (int it = 0; it < 100; it++) {
        float junk[3][4], want[3][4] = { { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 } }, w = 0;
        rnd_mtx(junk);
        put_mtx(MA, junk);
        call(F_IDENTITY, MA, 0, 0, 0);
        CHECK(mtx_close(MA, want, &w), "identity off by %g", w);
    }
}

static void test_concat(void)
{
    for (int it = 0; it < 5000; it++) {
        float a[3][4], b[3][4], want[3][4], w = 0;
        rnd_mtx(a);
        rnd_mtx(b);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 4; j++)
                want[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + (j == 3 ? a[i][3] : 0);
        put_mtx(MA, a);
        put_mtx(MB, b);
        int alias = it % 3; /* 0: separate output, 1: ab == a, 2: ab == b */
        uint32_t out = alias == 1 ? MA : alias == 2 ? MB : MC;
        call(F_CONCAT, MA, MB, out, 0);
        CHECK(mtx_close(out, want, &w), "concat alias %d off by %g", alias, w);
    }
}

static void test_trans_scale(void)
{
    for (int it = 0; it < 2000; it++) {
        float x = rndf(-500, 500), y = rndf(-500, 500), z = rndf(-500, 500), w = 0;
        float t[3][4] = { { 1, 0, 0, x }, { 0, 1, 0, y }, { 0, 0, 1, z } };
        float s[3][4] = { { x, 0, 0, 0 }, { 0, y, 0, 0 }, { 0, 0, z, 0 } };
        cpu_reset();
        cpu.r[3] = MA;
        cpu.f[1].d = x, cpu.f[2].d = y, cpu.f[3].d = z;
        ppc_call(&cpu, F_TRANS);
        CHECK(mtx_close(MA, t, &w), "trans off by %g", w);
        cpu_reset();
        cpu.r[3] = MA;
        cpu.f[1].d = x, cpu.f[2].d = y, cpu.f[3].d = z;
        ppc_call(&cpu, F_SCALE);
        CHECK(mtx_close(MA, s, &w), "scale off by %g", w);
    }
}

static void test_multvec(void)
{
    for (int it = 0; it < 5000; it++) {
        float m[3][4], v[3] = { rndf(-100, 100), rndf(-100, 100), rndf(-100, 100) };
        rnd_mtx(m);
        put_mtx(MA, m);
        for (int i = 0; i < 3; i++)
            put_f(MB + 4 * i, v[i]);
        call(F_MULTVEC, MA, MB, MC, 0);
        for (int i = 0; i < 3; i++) {
            float want = m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2] + m[i][3];
            float got = get_f(MC + 4 * i);
            CHECK(close_to(got, want), "multvec[%d] got %g want %g", i, got, want);
        }
    }
}

static void test_vec(void)
{
    for (int it = 0; it < 5000; it++) {
        float a[3], b[3];
        for (int i = 0; i < 3; i++)
            a[i] = rndf(-100, 100), b[i] = rndf(-100, 100);
        for (int i = 0; i < 3; i++)
            put_f(MA + 4 * i, a[i]), put_f(MB + 4 * i, b[i]);

        call(F_VECSUB, MA, MB, MC, 0);
        for (int i = 0; i < 3; i++)
            CHECK(close_to(get_f(MC + 4 * i), a[i] - b[i]), "sub[%d]", i);

        call(F_VECDOT, MA, MB, 0, 0);
        float dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        CHECK(close_to((float)cpu.f[1].d, dot), "dot got %g want %g", cpu.f[1].d, dot);

        call(F_VECNORM, MA, MC, 0, 0);
        float len = sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        for (int i = 0; i < 3; i++) {
            float got = get_f(MC + 4 * i), want = a[i] / len;
            CHECK(fabsf(got - want) < 1e-5f, "norm[%d] got %g want %g", i, got, want);
        }
    }
}

/* Quantised psq_l / psq_st, checked against values worked out from the rules.
 * Through the forms translated code uses (PSQ_L2 / PSQ_ST2: float formats inline,
 * the others in ppc_psq_lv_slow / ppc_psq_sv_slow). */
#undef PSQ_L
#undef PSQ_ST
#define PSQ_L(c, fd, ea, w, i)  PSQ_L2((c), (ea), (w), (i), (c)->f[fd].d, (c)->ps1[fd])
#define PSQ_ST(c, fs, ea, w, i) PSQ_ST2((c), (ea), (w), (i), (c)->f[fs].d, (c)->ps1[fs])
static void test_quant(void)
{
    Cpu *c = &cpu;
    cpu_reset();
    /* GQR1: store u8 scale 0; GQR2: load/store s16 scale 8; GQR3: u16 scale -2; GQR4: s8 */
    c->gqr[1] = (4u << 16) | 4u;
    c->gqr[2] = (8u << 24) | (7u << 16) | (8u << 8) | 7u;
    c->gqr[3] = ((uint32_t)(-2 & 0x3F) << 24) | (5u << 16) | ((uint32_t)(-2 & 0x3F) << 8) | 5u;
    c->gqr[4] = (6u << 16) | 6u;

    /* u8 store truncates toward zero and clamps */
    c->f[1].d = 1.7, c->ps1[1] = 300.0;
    PSQ_ST(c, 1, MA, 0, 1);
    CHECK(RD8(MA) == 1 && RD8(MA + 1) == 255, "u8 store %u %u", RD8(MA), RD8(MA + 1));
    c->f[1].d = -5.0;
    PSQ_ST(c, 1, MA, 1, 1);
    CHECK(RD8(MA) == 0 && RD8(MA + 1) == 255, "u8 clamp low / W=1 leaves ps1 slot alone");

    /* s16 with scale 8: memory 256 -> 1.0, -384 -> -1.5; store 2.25 -> 576 */
    WR16(MB, 256), WR16(MB + 2, (uint16_t)-384);
    PSQ_L(c, 2, MB, 0, 2);
    CHECK(c->f[2].d == 1.0 && c->ps1[2] == -1.5, "s16 load %g %g", c->f[2].d, c->ps1[2]);
    c->f[2].d = 2.25, c->ps1[2] = -200.0; /* -200*256 clamps to -32768 */
    PSQ_ST(c, 2, MB, 0, 2);
    CHECK((int16_t)RD16(MB) == 576 && (int16_t)RD16(MB + 2) == -32768, "s16 store %d %d",
          (int16_t)RD16(MB), (int16_t)RD16(MB + 2));

    /* u16 with scale -2: memory 3 -> 12.0; W=1 load sets ps1 = 1.0 */
    WR16(MC, 3);
    c->ps1[3] = 99;
    PSQ_L(c, 3, MC, 1, 3);
    CHECK(c->f[3].d == 12.0 && c->ps1[3] == 1.0, "u16 W=1 load %g %g", c->f[3].d, c->ps1[3]);

    /* s8 round trip of a pair */
    c->f[4].d = -100.9, c->ps1[4] = 77.2;
    PSQ_ST(c, 4, MC, 0, 4);
    PSQ_L(c, 5, MC, 0, 4);
    CHECK(c->f[5].d == -100.0 && c->ps1[5] == 77.0, "s8 round trip %g %g", c->f[5].d, c->ps1[5]);

    /* float GQR0 pair through the locked cache at 0xE0000000 */
    WR32(0x80000100u, 0);
    c->f[6].d = 0.5, c->ps1[6] = -3.25;
    PSQ_ST(c, 6, 0xE0000100u, 0, 0);
    PSQ_L(c, 7, 0xE0000100u, 0, 0);
    CHECK(c->f[7].d == 0.5 && c->ps1[7] == -3.25, "locked cache float pair");
    CHECK(RD32(0x80000100u) == 0, "locked cache must not alias MEM1");

    /* u8 / s8 stores (inline in translated code) against the reference PSQ_SVb, over
     * edge values and every scale */
    static const double vals[] = {0.0, -0.0, 0.4999, 0.5, 0.99, 1.0, 1.7, -0.7, -1.0, -1.5, 126.9, 127.0, 127.5,
                                  128.0, -127.9, -128.0, -128.9, -129.0, 254.99, 255.0, 255.5, 256.0, 1e9, -1e9,
                                  3e38, -3e38, 1e300, -1e300, 1e-30, -1e-30, 1e-45, 0.1, 33.333, -77.77,
                                  __builtin_inf(), -__builtin_inf(), __builtin_nan("")};
    int bad = 0;
    for (uint32_t type = 4; type <= 6; type += 2)
        for (uint32_t sc = 0; sc < 64; sc++)
            for (unsigned i = 0; i < sizeof vals / sizeof vals[0]; i++) {
                c->gqr[5] = (sc << 8) | type;
                c->f[8].d = vals[i], c->ps1[8] = -vals[i];
                WR16(MD, 0x5A5A), WR16(MD + 2, 0x5A5A);
                PSQ_ST(c, 8, MD, 0, 5);
                PSQ_SVb(ppc_mem, c->gqr[5], MD + 2, 0, vals[i], -vals[i]);
                if (RD16(MD) != RD16(MD + 2) && bad++ < 5)
                    printf("  type %u scale %u value %g: %04X, reference %04X\n", type, sc, vals[i], RD16(MD),
                           RD16(MD + 2));
            }
    CHECK(bad == 0, "u8/s8 store sweep: %d mismatches", bad);
}

int main(int argc, char **argv)
{
    harness_init(argc, argv);
    RUN("PSMTXIdentity", test_identity());
    RUN("PSMTXConcat", test_concat());
    RUN("PSMTXTrans/Scl", test_trans_scale());
    RUN("PSMTXMultVec", test_multvec());
    RUN("PSVEC sub/dot/norm", test_vec());
    RUN("psq quantise", test_quant());
    printf("total: %d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
