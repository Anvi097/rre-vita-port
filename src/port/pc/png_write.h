#ifndef RRE_PNG_WRITE_H
#define RRE_PNG_WRITE_H
#include <stdint.h>
/* Write w*h RGBA pixels (R in the low byte) as a PNG. Returns 0 on failure. */
int png_write_rgba(const char *path, const uint32_t *rgba, int w, int h);
#endif
