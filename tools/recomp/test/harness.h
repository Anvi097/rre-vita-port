/* Shared host-side harness for ppc2c differential tests. */
#ifndef PPC2C_TEST_HARNESS_H
#define PPC2C_TEST_HARNESS_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ppc_runtime.h"

#define SCRATCH   0x81000000u
#define SDA_BASE  0x80631900u
#define SDA2_BASE 0x80633F40u

void ppc_unimpl(Cpu *c, uint32_t pc, uint32_t insn)
{
    (void)c;
    fprintf(stderr, "unimplemented instruction %08X at %08X\n", insn, pc);
    exit(2);
}
void ppc_missing(Cpu *c, uint32_t addr)
{
    (void)c;
    fprintf(stderr, "call to untranslated address %08X\n", addr);
    exit(2);
}
uint64_t ppc_timebase(void) { return 0; }

static void load_dol(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *d = malloc((size_t)n);
    if (fread(d, 1, (size_t)n, f) != (size_t)n) {
        perror("read");
        exit(1);
    }
    fclose(f);
    for (int i = 0; i < 18; i++) {
        uint32_t off, addr, size;
        memcpy(&off, d + 4 * i, 4);
        memcpy(&addr, d + 0x48 + 4 * i, 4);
        memcpy(&size, d + 0x90 + 4 * i, 4);
        off = __builtin_bswap32(off);
        addr = __builtin_bswap32(addr);
        size = __builtin_bswap32(size);
        if (size)
            memcpy(PPC_PTR(addr), d + off, size);
    }
    free(d);
}

static void harness_init(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s main.dol\n", argv[0]);
        exit(1);
    }
    ppc_mem_init();
    load_dol(argv[1]);
}

static Cpu cpu;

/* Reset state for a call: stack, small-data bases, integer args in r3.. */
static void cpu_reset(void)
{
    memset(cpu.r, 0, sizeof cpu.r);
    cpu.r[1] = 0x817FF000u;
    cpu.r[2] = SDA2_BASE;
    cpu.r[13] = SDA_BASE;
    cpu.lr = 0xDEAD0000u;
    memset(cpu.gqr, 0, sizeof cpu.gqr); /* GQR0 = float, as after OSInit */
}

static uint32_t call(uint32_t fn, uint32_t a, uint32_t b, uint32_t c3, uint32_t d)
{
    cpu_reset();
    cpu.r[3] = a;
    cpu.r[4] = b;
    cpu.r[5] = c3;
    cpu.r[6] = d;
    ppc_call(&cpu, fn);
    return cpu.r[3];
}

static uint32_t rng_state = 12345;
static uint32_t rnd(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}
__attribute__((unused)) static uint64_t rnd64(void)
{
    uint64_t v = ((uint64_t)rnd() << 32) | rnd();
    return v >> (rnd() % 64); /* vary magnitude */
}
__attribute__((unused)) static float rndf(float lo, float hi) { return lo + (hi - lo) * (float)(rnd() & 0xFFFFFF) / (float)0xFFFFFF; }

static int fails, checks;
#define CHECK(cond, ...)                                     \
    do {                                                     \
        checks++;                                            \
        if (!(cond)) {                                       \
            if (fails++ < 10) {                              \
                fprintf(stderr, "FAIL %s: ", __func__);      \
                fprintf(stderr, __VA_ARGS__);                \
                fputc('\n', stderr);                         \
            }                                                \
        }                                                    \
    } while (0)

#define RUN(name, fn)                                                                   \
    do {                                                                                \
        int f0_ = fails, c0_ = checks;                                                  \
        fn;                                                                             \
        printf("%-14s %6d checks  %s\n", name, checks - c0_, fails == f0_ ? "ok" : "FAILED"); \
    } while (0)

#endif
