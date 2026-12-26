/*
 * Vita controls -> GameCube controller 1 (link with SceCtrl_stub).
 *
 *   Cross    -> A          left stick  -> main stick
 *   Circle   -> B          right stick -> C-stick
 *   Square   -> Z          L / R       -> L / R triggers (fully pulled)
 *   Triangle -> Y          Start       -> START
 *   Select   -> X          D-pad       -> D-pad
 *
 * Circle goes back in the menus (B), as Vita games do; Square changes the view in
 * races (Z). Every GameCube button stays reachable.
 *
 * Select held + L: the screen filter on or off (crt, none; gx_gl.c),
 * remembered in filter.txt. Select held + R: the race's reflection scene in one
 * picture of four or in every picture (hle_race.c), for testing. While Select is
 * held, L and R aren't passed to the game, and neither is Select once one of them
 * was pressed with it.
 */
#include <psp2/kernel/processmgr.h>
#include <psp2/ctrl.h>

#include "../hle.h"
#include "../input.h"
#include "../gx/gx.h"

void rre_vita_filter_changed(int mode); /* main_vita.c: saves it */

#define DEADZONE 14

static int8_t axis(unsigned char v, int invert)
{
    int d = (int)v - 128;
    if (d > -DEADZONE && d < DEADZONE)
        return 0;
    d = d * 100 / 127;
    if (invert)
        d = -d;
    return (int8_t)(d > 100 ? 100 : d < -100 ? -100 : d);
}

void rre_input_read(int chan, RrePad *out)
{
    static int inited;
    if (chan != 0)
        return;
    if (!inited) {
        sceCtrlSetSamplingMode(SCE_CTRL_MODE_ANALOG_WIDE);
        inited = 1;
    }
    /* Keep the screen on and the Vita awake while the game runs: races and the
     * movies go on for minutes without a button press, and the system dimmed and
     * turned the screen off. The game reads the pad every frame; once a second is
     * plenty to reset the timers. */
    static unsigned polls;
    if (polls++ % 60 == 0)
        sceKernelPowerTick(SCE_KERNEL_POWER_TICK_DEFAULT);
    SceCtrlData pad;
    if (sceCtrlPeekBufferPositive(0, &pad, 1) < 0)
        return;

    static const struct { unsigned vita; uint16_t gc; } map[] = {
        {SCE_CTRL_CROSS, GC_A},    {SCE_CTRL_CIRCLE, GC_B}, {SCE_CTRL_SQUARE, GC_Z},
        {SCE_CTRL_TRIANGLE, GC_Y}, {SCE_CTRL_SELECT, GC_X}, {SCE_CTRL_START, GC_START},
        {SCE_CTRL_UP, GC_UP},      {SCE_CTRL_DOWN, GC_DOWN}, {SCE_CTRL_LEFT, GC_LEFT},
        {SCE_CTRL_RIGHT, GC_RIGHT},
    };
    /* Select + L: the next screen filter */
    static int combo, l_was, r_was;
    unsigned buttons = pad.buttons;
    int sel = (buttons & SCE_CTRL_SELECT) != 0, l = (buttons & SCE_CTRL_LTRIGGER) != 0;
    int r = (buttons & SCE_CTRL_RTRIGGER) != 0;
    if (sel && l && !l_was) {
        combo = 1;
        rre_vita_filter_changed(gx_gl_next_filter());
    }
    if (sel && r && !r_was) { /* Select + R: reflections every picture or one in four */
        combo = 1;
        rre_race_reflect_every = rre_race_reflect_every == 1 ? 4 : 1;
        rre_log("input: race reflection scene in %s\n",
                rre_race_reflect_every == 1 ? "every picture" : "one picture of four");
    }
    l_was = l, r_was = r;
    if (!sel)
        combo = 0;
    if (sel)
        buttons &= ~(unsigned)(SCE_CTRL_LTRIGGER | SCE_CTRL_RTRIGGER);
    if (combo)
        buttons &= ~(unsigned)SCE_CTRL_SELECT;
    out->connected = 1;
    for (unsigned i = 0; i < sizeof map / sizeof map[0]; i++)
        if (buttons & map[i].vita)
            out->buttons |= map[i].gc;
    out->trigger_l = (buttons & SCE_CTRL_LTRIGGER) ? 0xFF : 0;
    out->trigger_r = (buttons & SCE_CTRL_RTRIGGER) ? 0xFF : 0;
    out->stick_x = axis(pad.lx, 0);
    out->stick_y = axis(pad.ly, 1);
    out->cstick_x = axis(pad.rx, 0);
    out->cstick_y = axis(pad.ry, 1);
}
