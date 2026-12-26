/*
 * PC input for the headless harness (controller 1 only).
 *
 * Scripted presses, for repeatable runs:
 *   --press START@300          press START at frame 300 for 6 frames
 *   --press A|DOWN@420+30      A and d-pad down together, held 30 frames
 * Names: A B X Y Z L R START UP DOWN LEFT RIGHT, and SUP SDOWN SLEFT SRIGHT for
 * the main stick. Frames count VI retraces since boot.
 *
 * Terminal taps (--keys, when stdin is a terminal): each key press holds the
 * button for 8 frames, since terminals don't report key releases.
 * --keys also reads a named pipe (rre_pc --keys < fifo), so a script can walk the
 * menus while it watches latest.png; there, c saves the next 16 pictures.
 *   Enter=START  z=A  x=B  a=X  s=Y  q=L  w=R  e=Z  arrows=d-pad  i/j/k/l=stick
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <termios.h>
#include <unistd.h>
#undef CR0 /* termios' carriage-return delay flag; ppc_runtime.h defines a CR0 macro */

#include "../hle.h"
#include "../input.h"
#include "../sched.h"
#include "input_pc.h"

#define STICK_UP    0x10000
#define STICK_DOWN  0x20000
#define STICK_LEFT  0x40000
#define STICK_RIGHT 0x80000

typedef struct {
    uint32_t bits;
    uint64_t from, until; /* frames [from, until) */
} Press;

static Press  presses[256];
static int    n_presses;
static int    keys_on, keys_tio;
int rre_shot_burst;
static struct termios saved_tio;

static const struct { const char *name; uint32_t bits; } names[] = {
    {"A", GC_A},         {"B", GC_B},         {"X", GC_X},         {"Y", GC_Y},
    {"Z", GC_Z},         {"L", GC_L},         {"R", GC_R},         {"START", GC_START},
    {"UP", GC_UP},       {"DOWN", GC_DOWN},   {"LEFT", GC_LEFT},   {"RIGHT", GC_RIGHT},
    {"SUP", STICK_UP},   {"SDOWN", STICK_DOWN}, {"SLEFT", STICK_LEFT}, {"SRIGHT", STICK_RIGHT},
};

int rre_input_add_press(const char *spec)
{
    char buf[128];
    snprintf(buf, sizeof buf, "%s", spec);
    char *at = strchr(buf, '@');
    if (!at || n_presses >= 256)
        return 0;
    *at++ = 0;
    uint64_t frame = strtoull(at, &at, 10), len = 6;
    if (*at == '+')
        len = strtoull(at + 1, NULL, 10);
    uint32_t bits = 0;
    for (char *tok = strtok(buf, "|"); tok; tok = strtok(NULL, "|")) {
        int found = 0;
        for (size_t i = 0; i < sizeof names / sizeof names[0]; i++)
            if (!strcmp(tok, names[i].name))
                bits |= names[i].bits, found = 1;
        if (!found)
            return 0;
    }
    presses[n_presses++] = (Press){bits, frame, frame + len};
    return 1;
}

void rre_input_shutdown(void)
{
    if (keys_tio) {
        tcsetattr(0, TCSANOW, &saved_tio);
        keys_tio = 0;
    }
}

void rre_input_enable_keys(void)
{
    struct stat st;
    if (!isatty(0)) {
        if (fstat(0, &st) == 0 && S_ISFIFO(st.st_mode)) {
            fcntl(0, F_SETFL, fcntl(0, F_GETFL) | O_NONBLOCK);
            keys_on = 1;
        }
        return;
    }
    struct termios t;
    tcgetattr(0, &saved_tio);
    t = saved_tio;
    t.c_lflag &= ~(tcflag_t)(ICANON | ECHO);
    t.c_cc[VMIN] = 0;
    t.c_cc[VTIME] = 0;
    tcsetattr(0, TCSANOW, &t);
    fcntl(0, F_SETFL, fcntl(0, F_GETFL) | O_NONBLOCK);
    keys_on = keys_tio = 1;
    atexit(rre_input_shutdown);
    rre_log("input: keys on (Enter=START z=A x=B a=X s=Y q=L w=R e=Z arrows=d-pad ijkl=stick)\n");
}

static void poll_keys(uint64_t now)
{
    unsigned char ch[16];
    ssize_t n;
    while ((n = read(0, ch, sizeof ch)) > 0) {
        for (ssize_t i = 0; i < n; i++) {
            uint32_t bits = 0;
            if (ch[i] == 0x1B && i + 2 < n && ch[i + 1] == '[') { /* arrow keys: ESC [ A..D */
                char d = (char)ch[i + 2];
                bits = d == 'A' ? GC_UP : d == 'B' ? GC_DOWN : d == 'C' ? GC_RIGHT : d == 'D' ? GC_LEFT : 0;
                i += 2;
            } else {
                switch (ch[i]) {
                case '\n': case '\r': bits = GC_START; break;
                case 'z': bits = GC_A; break;
                case 'x': bits = GC_B; break;
                case 'a': bits = GC_X; break;
                case 's': bits = GC_Y; break;
                case 'q': bits = GC_L; break;
                case 'w': bits = GC_R; break;
                case 'e': bits = GC_Z; break;
                case 'c': rre_shot_burst = 16; break;
                case 'i': bits = STICK_UP; break;
                case 'k': bits = STICK_DOWN; break;
                case 'j': bits = STICK_LEFT; break;
                case 'l': bits = STICK_RIGHT; break;
                }
            }
            if (bits && n_presses < 256)
                presses[n_presses++] = (Press){bits, now, now + 8};
        }
    }
}

void rre_input_read(int chan, RrePad *out)
{
    if (chan != 0)
        return; /* only controller 1 is plugged in */
    uint64_t now = rre_sched_stats.vi_count;
    if (keys_on)
        poll_keys(now);
    out->connected = 1;
    uint32_t bits = 0;
    for (int i = 0; i < n_presses; i++)
        if (now >= presses[i].from && now < presses[i].until)
            bits |= presses[i].bits;
    static uint32_t last_logged;
    if (bits != last_logged) {
        rre_log("input: frame %llu buttons %05X\n", (unsigned long long)now, bits);
        last_logged = bits;
    }
    out->buttons = (uint16_t)(bits & 0xFFFF);
    out->stick_x = (bits & STICK_LEFT) ? -100 : (bits & STICK_RIGHT) ? 100 : 0;
    out->stick_y = (bits & STICK_DOWN) ? -100 : (bits & STICK_UP) ? 100 : 0;
    out->trigger_l = (bits & GC_L) ? 0xFF : 0;
    out->trigger_r = (bits & GC_R) ? 0xFF : 0;
}
