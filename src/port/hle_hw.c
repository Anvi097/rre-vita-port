/*
 * HLE for SDK drivers that talk to GameCube hardware. Until the real Vita
 * versions exist, these make the hardware look present-but-idle so boot can
 * continue instead of polling registers forever.
 *
 * EXI (memory cards, SRAM/RTC, serial ports): nothing is attached. Every
 * transfer "succeeds" immediately and reads return zeros.
 */
#include <string.h>

#include "hle.h"
#include "gx/gx.h"

#define RET(v) (c->r[3] = (uint32_t)(v))

static void zero_guest(uint32_t addr, uint32_t len)
{
    for (uint32_t i = 0; i < len; i++)
        WR8(addr + i, 0);
}

/* ---- EXI ---- */
HLE(EXILock) { RET(1); }                          /* BOOL EXILock(chan, dev, cb) */
HLE(EXIUnlock) { RET(1); }                        /* BOOL EXIUnlock(chan) */
HLE(EXISelect) { RET(1); }                        /* BOOL EXISelect(chan, dev, freq) */
HLE(EXIDeselect) { RET(1); }                      /* BOOL EXIDeselect(chan) */
HLE(EXISync) { RET(1); }                          /* BOOL EXISync(chan) */
HLE(EXIImm)                                       /* BOOL EXIImm(chan, buf, len, type, cb) */
{
    if (c->r[6] == 0) /* EXI_READ */
        zero_guest(c->r[4], c->r[5] > 4 ? 4 : c->r[5]);
    RET(1);
}
HLE(EXIImmEx)                                     /* BOOL EXIImmEx(chan, buf, len, mode) */
{
    if (c->r[6] == 0)
        zero_guest(c->r[4], c->r[5]);
    RET(1);
}
HLE(EXIDma)                                       /* BOOL EXIDma(chan, buf, len, type, cb) */
{
    if (c->r[6] == 0)
        zero_guest(c->r[4], c->r[5]);
    RET(1);
}
HLE(EXIProbe) { RET(0); }                         /* BOOL EXIProbe(chan): nothing there */
HLE(EXIProbeEx) { RET(-1); }                      /* s32 EXIProbeEx(chan): -1 = no device (0 = still probing) */
HLE(__EXIProbe) { RET(0); }
HLE(EXIAttach) { RET(0); }                        /* BOOL EXIAttach(chan, cb) */
HLE(EXIDetach) { RET(1); }
HLE(EXIGetState) { RET(0); }
HLE(EXIGetID)                                     /* s32 EXIGetID(chan, dev, u32 *id) */
{
    if (c->r[5])
        WR32(c->r[5], 0);
    RET(0);
}

/* ---- PPCSync: a `sc` system call used only to serialise the pipeline ---- */
HLE(PPCSync) { (void)c; }

/* ---- Cache maintenance: no caches to keep coherent; these also end in `sc`.
 * On the GameCube the GPU sees CPU writes only after these, so they tell the
 * texture cache which memory may have changed. ---- */
HLE(DCFlushRange) { gx_texture_note_flush(c->r[3], c->r[4]); }
HLE(DCStoreRange) { gx_texture_note_flush(c->r[3], c->r[4]); }
HLE(DCFlushRangeNoSync) { gx_texture_note_flush(c->r[3], c->r[4]); }

/* ---- Memory protection: sets up the MI unit via real-mode code (rfi); no meaning here ---- */
HLE(__OSInitMemoryProtection) { (void)c; }

/* ---- Audio system / DSP: replaced by the Vita audio layer later ---- */
HLE(__OSInitAudioSystem) { (void)c; }
HLE(__AI_SRC_INIT) { (void)c; } /* times the AI sample counter in a polling loop */

/* AX (audio mixer): the DSP isn't emulated, so don't boot its task. The DSP's
 * per-frame work is done on the host instead (hle_audio.c). */
HLE(__AXOutInitDSP) { (void)c; }
HLE(__OSStopAudioSystem) { (void)c; }
