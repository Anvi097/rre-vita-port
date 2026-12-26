/* The disc's system area, from an image or an extracted folder (disc.h). */
#include "disc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "hle.h"

/* The main.dol the translated code was made from (USA, GRJEAF): size and FNV-1a.
 * With any other, the code and the data it works on wouldn't belong together. */
#define DOL_SIZE 3783264u
#define DOL_FNV  0xEDF3298Au

static uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3]; }

int rre_disc_is_image(const char *path)
{
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

/* n bytes at off (n 0: all the rest) */
static uint8_t *read_at(const char *path, uint32_t off, size_t n, size_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    uint8_t *d = NULL;
    if (fseek(f, 0, SEEK_END) == 0) {
        long end = ftell(f);
        if (end >= 0 && off <= (unsigned long)end) {
            size_t left = (size_t)end - off;
            if (!n)
                n = left;
            if (n <= left && fseek(f, (long)off, SEEK_SET) == 0 && (d = malloc(n ? n : 1)) && fread(d, 1, n, f) != n) {
                free(d);
                d = NULL;
            }
        }
    }
    fclose(f);
    if (d)
        *size = n;
    return d;
}

uint8_t *rre_disc_part(const char *path, const char *name, size_t *size)
{
    if (!rre_disc_is_image(path)) {
        char p[1024];
        snprintf(p, sizeof p, "%s/%s", path, name);
        uint8_t *d = read_at(p, 0, 0, size);
        if (!d)
            rre_log("disc: cannot read %s\n", p);
        return d;
    }
    if (!strcmp(name, "boot.bin"))
        return read_at(path, 0, 0x440, size);
    if (!strcmp(name, "bi2.bin"))
        return read_at(path, 0x440, 0x2000, size);
    size_t n;
    uint8_t *boot = read_at(path, 0, 0x440, &n), *d = NULL;
    if (!boot)
        return NULL;
    uint32_t dol = be32(boot + 0x420), fst = be32(boot + 0x424), fst_n = be32(boot + 0x428);
    free(boot);
    if (!strcmp(name, "fst.bin"))
        return fst_n >= 12 && fst_n < 0x400000u ? read_at(path, fst, fst_n, size) : NULL;
    if (!strcmp(name, "main.dol")) {
        uint8_t *h = read_at(path, dol, 0x100, &n);
        if (!h)
            return NULL;
        uint32_t end = 0x100;
        for (int i = 0; i < 18; i++) { /* it ends where its last section does */
            uint32_t off = be32(h + 4 * i), len = be32(h + 0x90 + 4 * i);
            if (len && off < 0x1800000u && len < 0x1800000u && off + len > end)
                end = off + len;
        }
        free(h);
        d = read_at(path, dol, end, size);
    }
    return d;
}

static const char *image_problem(const char *path)
{
    size_t n;
    uint8_t *h = read_at(path, 0, 0x440, &n);
    if (!h)
        return "The disc image can't be read.";
    static const uint8_t gcz[4] = {0x01, 0xC0, 0x0B, 0xB1};
    int packed = !memcmp(h, "RVZ\1", 4) || !memcmp(h, "WIA\1", 4) || !memcmp(h, "CISO", 4) || !memcmp(h, gcz, 4) ||
                 !memcmp(h + 0x200, "NKIT", 4);
    int gc = be32(h + 0x1C) == 0xC2339F3Du;
    free(h);
    if (packed)
        return "The disc image is compressed.\n\nConvert it to a plain ISO first\n(Dolphin: right-click the game, Convert File).";
    if (!gc)
        return "This isn't a GameCube disc image.";
    return NULL;
}

const char *rre_disc_problem(const char *path)
{
    int image = rre_disc_is_image(path);
    const char *why = image ? image_problem(path) : NULL;
    if (why)
        return why;
    size_t boot_n, dol_n, fst_n;
    uint8_t *boot = rre_disc_part(path, "boot.bin", &boot_n);
    if (!boot || boot_n < 0x440) {
        free(boot);
        return "The disc's files are incomplete (boot.bin).";
    }
    int usa = !memcmp(boot, "GRJEAF", 6);
    free(boot);
    if (!usa)
        return "This is another game, or another region.\n\nThe North American version is needed.";
    uint8_t *dol = rre_disc_part(path, "main.dol", &dol_n);
    uint32_t fnv = 0x811C9DC5u;
    for (size_t i = 0; dol && i < dol_n; i++)
        fnv = (fnv ^ dol[i]) * 0x01000193u;
    int same = dol && dol_n == DOL_SIZE && fnv == DOL_FNV;
    if (!same)
        rre_log("disc: main.dol is %u bytes, FNV-1a %08X\n", dol ? (unsigned)dol_n : 0u, (unsigned)fnv);
    free(dol);
    if (!same)
        return "The game's program (main.dol) is damaged,\nor isn't the version this app was made from.";
    if (image) { /* every file inside it? */
        struct stat st;
        uint8_t *fst = rre_disc_part(path, "fst.bin", &fst_n);
        uint32_t n = fst ? be32(fst + 8) : 0;
        int whole = fst && n && 12u * (uint64_t)n <= fst_n && stat(path, &st) == 0;
        for (uint32_t i = 1; whole && i < n; i++)
            if (!fst[12 * i])
                whole = (uint64_t)be32(fst + 12 * i + 4) + be32(fst + 12 * i + 8) <= (uint64_t)st.st_size;
        free(fst);
        if (!whole)
            return "The disc image is cut short.\n\nCopy it to the card again.";
    }
    return NULL;
}
