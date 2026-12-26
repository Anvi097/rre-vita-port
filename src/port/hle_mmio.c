/*
 * Guest stores to hardware registers (0xCCxxxxxx) arrive here (see WR8/16/32 in
 * ppc_runtime.h) and go to the device that owns them. Everything not listed is
 * plain memory in ppc_mmio, which the SDK's register reads see.
 */
#include "hle.h"

void rre_gx_pipe_write(uint32_t v, int size);              /* hle_gx.c: 0xCC008000 */
void rre_dsp_reg_write(uint32_t a, uint32_t v, int size);  /* hle_audio.c: 0xCC005000 */

void rre_mmio_store(uint32_t a, uint32_t v, int size)
{
    uint8_t *p = ppc_mmio + (a & (sizeof ppc_mmio - 1));
    for (int i = size - 1; i >= 0; i--, v >>= 8)
        p[i] = (uint8_t)v;
}

void ppc_mmio_write(uint32_t a, uint32_t v, int size)
{
    if ((a & 0xFFFFF000u) == 0xCC008000u)
        rre_gx_pipe_write(v, size);
    else if ((a & 0xFFFFFF00u) == 0xCC005000u)
        rre_dsp_reg_write(a, v, size);
    else
        rre_mmio_store(a, v, size);
}
