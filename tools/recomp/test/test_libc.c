/*
 * Differential test for ppc2c: run C runtime functions from main.dol, translated
 * to C, and compare their results with the host C library.
 *
 * Covers strlen, strchr, memchr, memmove, memcpy, memset (+ __fill_mem) and the
 * 64-bit helpers __div2u / __mod2u. Between them these use loads/stores of every
 * width, update forms, compares, conditional branches and CTR loops, rotates, the
 * carry chain (addc/adde/subfc/subfe) and cntlzw.
 *
 * Usage: test_libc <path/to/main.dol>
 */
#include "harness.h"

#define F_STRLEN  0x802991F8u
#define F_STRCHR  0x80298EECu
#define F_MEMCHR  0x80296914u
#define F_MEMMOVE 0x80296940u
#define F_MEMSET  0x800054E4u
#define F_MEMCPY  0x800055CCu
#define F_DIV2U   0x802919C0u
#define F_MOD2U   0x80291BE4u

static void fill_random(uint8_t *host, uint32_t addr, size_t n, int nonzero)
{
    for (size_t i = 0; i < n; i++) {
        uint8_t v = (uint8_t)rnd();
        if (nonzero && !v)
            v = 1;
        host[i] = v;
        WR8(addr + (uint32_t)i, v);
    }
}

static int same_as(const uint8_t *h, size_t n)
{
    for (uint32_t i = 0; i < n; i++)
        if (RD8(SCRATCH + i) != h[i])
            return 0;
    return 1;
}

static void test_strlen(void)
{
    uint8_t h[512];
    for (int it = 0; it < 3000; it++) {
        uint32_t off = rnd() % 16, len = rnd() % 400;
        fill_random(h, SCRATCH + off, len, 1);
        h[len] = 0;
        WR8(SCRATCH + off + len, 0);
        uint32_t r = call(F_STRLEN, SCRATCH + off, 0, 0, 0);
        CHECK(r == strlen((char *)h), "len %u off %u got %u", len, off, r);
    }
}

static void test_strchr(void)
{
    uint8_t h[512];
    for (int it = 0; it < 3000; it++) {
        uint32_t len = rnd() % 300;
        fill_random(h, SCRATCH, len, 1);
        h[len] = 0;
        WR8(SCRATCH + len, 0);
        int ch = (it % 7 == 0) ? 0 : (len && rnd() % 2 ? h[rnd() % len] : (int)(rnd() & 0xFF));
        char *e = strchr((char *)h, ch);
        uint32_t want = e ? SCRATCH + (uint32_t)(e - (char *)h) : 0;
        uint32_t r = call(F_STRCHR, SCRATCH, (uint32_t)ch, 0, 0);
        CHECK(r == want, "len %u ch %d got %08X want %08X", len, ch, r, want);
    }
}

static void test_memchr(void)
{
    uint8_t h[512];
    for (int it = 0; it < 3000; it++) {
        uint32_t n = rnd() % 500;
        fill_random(h, SCRATCH, 512, 0);
        int ch = rnd() & 0xFF;
        uint8_t *e = memchr(h, ch, n);
        uint32_t want = e ? SCRATCH + (uint32_t)(e - h) : 0;
        uint32_t r = call(F_MEMCHR, SCRATCH, (uint32_t)ch, n, 0);
        CHECK(r == want, "n %u ch %d got %08X want %08X", n, ch, r, want);
    }
}

static void test_copy(uint32_t fn, int overlap)
{
    uint8_t h[1024];
    for (int it = 0; it < 3000; it++) {
        fill_random(h, SCRATCH, sizeof h, 0);
        uint32_t n = rnd() % 400, src = rnd() % 600, dst;
        if (overlap)
            dst = (uint32_t)((int)src + (int)(rnd() % 64) - 32 + 600) % 600;
        else
            dst = rnd() % 600;
        if (!overlap && dst < src + n && src < dst + n)
            continue;
        memmove(h + dst, h + src, n);
        uint32_t r = call(fn, SCRATCH + dst, SCRATCH + src, n, 0);
        CHECK(same_as(h, sizeof h) && r == SCRATCH + dst, "fn %08X n %u src %u dst %u ret %08X", fn, n, src, dst, r);
    }
}

static void test_memset(void)
{
    uint8_t h[1024];
    for (int it = 0; it < 3000; it++) {
        fill_random(h, SCRATCH, sizeof h, 0);
        uint32_t n = rnd() % 700, dst = rnd() % 300;
        int v = rnd() & 0xFF;
        memset(h + dst, v, n);
        uint32_t r = call(F_MEMSET, SCRATCH + dst, (uint32_t)v, n, 0);
        CHECK(same_as(h, sizeof h) && r == SCRATCH + dst, "n %u dst %u v %d", n, dst, v);
    }
}

static void test_div_mod(void)
{
    for (int it = 0; it < 20000; it++) {
        uint64_t a = rnd64(), b = rnd64();
        if (!b)
            b = 1;
        call(F_DIV2U, (uint32_t)(a >> 32), (uint32_t)a, (uint32_t)(b >> 32), (uint32_t)b);
        uint64_t q = ((uint64_t)cpu.r[3] << 32) | cpu.r[4];
        CHECK(q == a / b, "div %llx / %llx = %llx", (unsigned long long)a, (unsigned long long)b,
              (unsigned long long)q);
        call(F_MOD2U, (uint32_t)(a >> 32), (uint32_t)a, (uint32_t)(b >> 32), (uint32_t)b);
        uint64_t m = ((uint64_t)cpu.r[3] << 32) | cpu.r[4];
        CHECK(m == a % b, "mod %llx %% %llx = %llx", (unsigned long long)a, (unsigned long long)b,
              (unsigned long long)m);
    }
}

int main(int argc, char **argv)
{
    harness_init(argc, argv);
    RUN("strlen", test_strlen());
    RUN("strchr", test_strchr());
    RUN("memchr", test_memchr());
    RUN("memset", test_memset());
    RUN("div2u/mod2u", test_div_mod());
    RUN("memmove", (test_copy(F_MEMMOVE, 1), test_copy(F_MEMMOVE, 0)));
    RUN("memcpy", test_copy(F_MEMCPY, 0));
    printf("total: %d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
