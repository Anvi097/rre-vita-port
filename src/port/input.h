/*
 * Host input, as GameCube controllers. Each host (PC, Vita) implements
 * rre_input_read(); the PAD HLE (hle_pad.c) turns it into PADStatus for the game.
 */
#ifndef RRE_INPUT_H
#define RRE_INPUT_H

#include <stdint.h>

/* GameCube button bits (PADStatus.button) */
#define GC_LEFT  0x0001
#define GC_RIGHT 0x0002
#define GC_DOWN  0x0004
#define GC_UP    0x0008
#define GC_Z     0x0010
#define GC_R     0x0020 /* digital click at the end of the R trigger */
#define GC_L     0x0040
#define GC_A     0x0100
#define GC_B     0x0200
#define GC_X     0x0400
#define GC_Y     0x0800
#define GC_START 0x1000

typedef struct {
    int      connected;
    uint16_t buttons;   /* GC_* bits */
    int8_t   stick_x, stick_y;  /* main stick, about -100..100, up = +y */
    int8_t   cstick_x, cstick_y;
    uint8_t  trigger_l, trigger_r; /* analog 0..255 */
} RrePad;

#define RRE_MAX_PADS 4

/* Fill pad state for channel 0..3 (called by the game's PADRead, once per poll). */
void rre_input_read(int chan, RrePad *out);

#endif
