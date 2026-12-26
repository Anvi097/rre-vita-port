/*
 * Controllers (PAD library) from host input. The SDK's PAD driver polls the
 * serial interface (SI) in the background and decodes responses; here PADRead
 * fills the game's PADStatus array straight from rre_input_read(), and the
 * functions that drive SI hardware become no-ops that report success.
 */
#include "hle.h"
#include "input.h"

#define PAD_ERR_NONE          0
#define PAD_ERR_NO_CONTROLLER (-1)
#define PAD_CHAN0_BIT         0x80000000u

/* BOOL PADInit(void) */
HLE(PADInit) { c->r[3] = 1; }

/* BOOL PADReset(u32 mask) */
HLE(PADReset) { c->r[3] = 1; }

/* void PADControlMotor(s32 chan, u32 command): no rumble */
HLE(PADControlMotor) { (void)c; }

/* u32 PADRead(PADStatus status[4]): returns the channels that support rumble */
HLE(PADRead)
{
    uint32_t st = c->r[3], motor = 0;
    for (int ch = 0; ch < 4; ch++) {
        uint32_t p = st + 12u * (uint32_t)ch;
        RrePad pad = {0};
        rre_input_read(ch, &pad);
        for (uint32_t i = 0; i < 12; i++)
            WR8(p + i, 0);
        if (!pad.connected) {
            WR8(p + 10, (uint8_t)PAD_ERR_NO_CONTROLLER);
            continue;
        }
        uint16_t b = pad.buttons;
        /* a fully pulled trigger also clicks */
        if (pad.trigger_l >= 0xF0)
            b |= GC_L;
        if (pad.trigger_r >= 0xF0)
            b |= GC_R;
        WR16(p + 0, b);
        WR8(p + 2, (uint8_t)pad.stick_x);
        WR8(p + 3, (uint8_t)pad.stick_y);
        WR8(p + 4, (uint8_t)pad.cstick_x);
        WR8(p + 5, (uint8_t)pad.cstick_y);
        WR8(p + 6, pad.trigger_l);
        WR8(p + 7, pad.trigger_r);
        WR8(p + 8, (b & GC_A) ? 0xFF : 0); /* analog A / B */
        WR8(p + 9, (b & GC_B) ? 0xFF : 0);
        WR8(p + 10, PAD_ERR_NONE);
        motor |= PAD_CHAN0_BIT >> ch;
    }
    c->r[3] = motor;
}
