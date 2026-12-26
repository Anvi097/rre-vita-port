#ifndef RRE_BOOT_H
#define RRE_BOOT_H

#include <stdint.h>

#include "ppc_runtime.h"

/*
 * Prepare GameCube memory for booting: load main.dol, copy the disc header into
 * low memory, place the FST and bi2.bin at the top of MEM1 and fill in the boot
 * info block the SDK reads in OSInit. disc is an image of your own disc, or the
 * sys/ folder of its extracted files (disc.h).
 *
 * Returns the DOL entry point, or 0 on error.
 */
uint32_t rre_boot_load(const char *disc);

/* The single CPU context the translated code runs on (threads come later). */
extern Cpu rre_cpu;

#endif
