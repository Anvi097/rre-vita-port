/* Boot environment setup, shared by the PC and Vita hosts. */
#include "boot.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "disc.h"
#include "hle.h"

Cpu rre_cpu;

static uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3]; }

uint32_t rre_boot_load(const char *disc)
{
    size_t dol_n, boot_n, bi2_n, fst_n;
    uint8_t *dol = rre_disc_part(disc, "main.dol", &dol_n);
    uint8_t *boot = rre_disc_part(disc, "boot.bin", &boot_n);
    uint8_t *bi2 = rre_disc_part(disc, "bi2.bin", &bi2_n);
    uint8_t *fst = rre_disc_part(disc, "fst.bin", &fst_n);
    if (!dol || !boot || !bi2 || !fst || dol_n < 0x100 || boot_n < 0x440)
        return 0;

    ppc_mem_init();
    memset(ppc_mem, 0, PPC_MEM_SIZE);

    /* DOL sections: 7 text + 11 data */
    for (int i = 0; i < 18; i++) {
        uint32_t off = be32(dol + 4 * i), addr = be32(dol + 0x48 + 4 * i), size = be32(dol + 0x90 + 4 * i);
        if (size && off + size <= dol_n)
            memcpy(PPC_PTR(addr), dol + off, size);
    }
    uint32_t bss = be32(dol + 0xD8), bss_n = be32(dol + 0xDC), entry = be32(dol + 0xE0);
    (void)bss;
    (void)bss_n; /* already zero: MEM1 was cleared */

    /* Top of MEM1: FST, then bi2.bin below it; the arena ends below both. */
    uint32_t fst_addr = (0x81800000u - (uint32_t)fst_n - 0x20) & ~0x1Fu;
    uint32_t bi2_addr = (fst_addr - (uint32_t)bi2_n) & ~0x1Fu;
    memcpy(PPC_PTR(fst_addr), fst, fst_n);
    memcpy(PPC_PTR(bi2_addr), bi2, bi2_n);

    /* Low-memory boot info (as left by the IPL after loading a disc game). */
    memcpy(PPC_PTR(0x80000000u), boot, 0x20);     /* game ID, maker, disc no., version */
    WR32(0x80000020u, 0x0D15EA5Eu);                /* boot magic: booted from disc */
    WR32(0x80000024u, 1);                          /* boot info version */
    WR32(0x80000028u, 0x01800000u);                /* physical memory size: 24 MB */
    WR32(0x8000002Cu, 1);                          /* console type: retail */
    WR32(0x80000030u, 0);                          /* arena lo: 0 = use the DOL's __ArenaLo */
    WR32(0x80000034u, bi2_addr);                   /* arena hi */
    WR32(0x80000038u, fst_addr);                   /* FST address */
    WR32(0x8000003Cu, (uint32_t)fst_n);            /* FST max length */
    WR32(0x800000CCu, 0);                          /* TV mode: NTSC */
    WR32(0x800000F0u, 0x01800000u);                /* simulated memory size */
    WR32(0x800000F4u, bi2_addr);                   /* bi2.bin address */
    WR32(0x800000F8u, 162000000u);                 /* bus clock */
    WR32(0x800000FCu, 486000000u);                 /* CPU clock */

    memset(&rre_cpu, 0, sizeof rre_cpu);
    rre_log("boot: %.6s, entry %08X, FST %08X (%u bytes), arena hi %08X\n",
            (const char *)boot, entry, fst_addr, (unsigned)fst_n, bi2_addr); /* no %zu: Vita newlib lacks it */
    free(dol);
    free(boot);
    free(bi2);
    free(fst);
    return entry;
}
