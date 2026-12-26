#ifndef RRE_DISC_H
#define RRE_DISC_H

#include <stddef.h>
#include <stdint.h>

/*
 * The game's disc, given as either
 *   - a plain disc image (.iso / .gcm), or
 *   - the sys/ folder of an extracted disc, with files/ beside it.
 */

/* 1 if path is a file (an image), 0 if it is a folder or missing */
int rre_disc_is_image(const char *path);

/* A part of the system area (boot.bin, bi2.bin, main.dol, fst.bin), malloc'd; NULL on error */
uint8_t *rre_disc_part(const char *path, const char *name, size_t *size);

/* NULL if the game can run from it, else what is wrong with it, for the user */
const char *rre_disc_problem(const char *path);

#endif
