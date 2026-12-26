/*
 * ARAM: the GameCube's 16 MB of auxiliary RAM (audio samples, streamed data),
 * reachable only by DMA. Here it is a host buffer; transfers complete at once and
 * raise the ARAM interrupt, so ARQ's queue and callbacks run unchanged.
 */
#include <stdlib.h>
#include <string.h>

#include "hle.h"
#include "gx/gx.h"

#define ARAM_SIZE   0x01000000u
#define DSP_CSR     0xCC00500Au /* __DSPRegs[5] */
#define DSP_ARINT   0x0020u
#define PI_DSP      0x00000040u

static uint8_t *aram;

uint8_t *rre_aram(void)
{
    if (!aram)
        aram = calloc(1, ARAM_SIZE);
    return aram;
}

/* ar.c's statics, as small-data offsets from r13. Taken from the stores in this DOL's
 * __ARChecksize: `stw rX, -0x5C48(r13)` sets __AR_InternalSize first, and the last
 * store, `stw r19, -0x5C4C(r13)`, sets __AR_Size. (ARGetSize was dead-stripped.) */
#define SDA_AR_SIZE          (-0x5C4C)
#define SDA_AR_INTERNAL_SIZE (-0x5C48)

/* static void __ARChecksize(void): probes ARAM size with test DMAs. Report 16 MB, no expansion. */
HLE(__ARChecksize)
{
    if (!aram)
        aram = calloc(1, ARAM_SIZE);
    WR32(c->r[13] + (uint32_t)SDA_AR_SIZE, ARAM_SIZE);
    WR32(c->r[13] + (uint32_t)SDA_AR_INTERNAL_SIZE, ARAM_SIZE);
    WR16(0xCC005016u, RD16(0xCC005016u) | 1); /* ARAM controller ready */
}

/* void ARStartDMA(u32 type, u32 mainmem_addr, u32 aram_addr, u32 length) */
HLE(ARStartDMA)
{
    uint32_t type = c->r[3], mm = c->r[4] & 0x01FFFFFFu, ar = c->r[5], len = c->r[6];
    HLE_ORIG(ARStartDMA)(c); /* keep the DMA registers as the SDK expects them */
    if (!aram)
        aram = calloc(1, ARAM_SIZE);
    if (ar < ARAM_SIZE && mm < 0x01800000u) {
        if (len > ARAM_SIZE - ar)
            len = ARAM_SIZE - ar;
        if (len > 0x01800000u - mm)
            len = 0x01800000u - mm;
        uint8_t *m = PPC_PTR(0x80000000u | mm);
        if (type == 0)
            memcpy(aram + ar, m, len); /* main memory -> ARAM */
        else
        {
            memcpy(m, aram + ar, len); /* ARAM -> main memory */
            gx_texture_note_flush(mm, len); /* DMA: written behind the CPU cache */
        }
    } else {
        rre_log("ar: DMA out of range: type %u mm %08X aram %08X len %X\n", type, mm, ar, len);
    }
    rre_mmio_store(DSP_CSR, RD16(DSP_CSR) | DSP_ARINT, 2); /* a guest store would clear it (write-1-to-clear) */
    rre_raise_pi(PI_DSP);
}
