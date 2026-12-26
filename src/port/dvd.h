#ifndef RRE_DVD_H
#define RRE_DVD_H

#include <stdint.h>

/* Map the disc: sys_dir is a disc image (disc.h), or holds boot.bin, bi2.bin, apploader.img, main.dol and
 * fst.bin; the data files are in sys_dir/../files. Returns 0 on error. */
int rre_dvd_init(const char *sys_dir);

/* Carry out a DI command the SDK has started, if any (called at safe points). */
void rre_dvd_poll(void);

void rre_dvd_stats(uint32_t *n_reads, uint64_t *n_bytes);
/* Time from starting reads to their completion (timebase ticks): in all, and the
 * longest since the last call */
void rre_dvd_read_times(uint64_t *ticks, uint64_t *longest);
/* The reader: 0 idle, 1 reading, 2 finished, completion not yet delivered */
int rre_dvd_reading(void);

#endif
