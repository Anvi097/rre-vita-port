/* HLE for the Dolphin SDK OS library: logging and halting. */
#include <stdio.h>
#include <string.h>

#include "hle.h"

void rre_stop(int code);

static void log_line(const char *prefix, const char *msg)
{
    size_t n = strlen(msg);
    rre_log("%s%s%s", prefix, msg, (n && msg[n - 1] == '\n') ? "" : "\n");
}

/* void OSReport(const char *fmt, ...) */
HLE(OSReport)
{
    char buf[1024];
    hle_format(c, c->r[3], 4, buf, sizeof buf);
    log_line("[OSReport] ", buf);
}

/* void OSPanic(const char *file, int line, const char *fmt, ...) */
HLE(OSPanic)
{
    char file[128], buf[1024];
    hle_read_str(c->r[3], file, sizeof file);
    hle_format(c, c->r[5], 6, buf, sizeof buf);
    rre_log("[OSPanic] %s:%u: ", file, c->r[4]);
    log_line("", buf);
    rre_stop(1);
}

/* PPCHalt: the SDK's "stop forever" loop, reached via exit() */
HLE(PPCHalt)
{
    (void)c;
    rre_log("[PPCHalt] game halted\n");
    rre_stop(0);
}
