/*
 * DVD drive emulation over a disc image or the extracted disc (sys/ + files/).
 *
 * The SDK's DVD driver talks to the drive interface (DI) registers: it fills in
 * the command buffer and DMA address, then sets DICR.TSTART. At each safe point
 * rre_dvd_poll() looks for a started command, carries it out at once and raises
 * the DI interrupt with "transfer complete", so the SDK's own state machine,
 * queue, callbacks and thread wake-ups all run unchanged.
 *
 * An image is one extent, the disc itself. With an extracted disc, offsets are
 * mapped back to files through the disc's FST, plus the
 * system area (boot.bin, bi2.bin, apploader, main.dol, fst.bin).
 */
#include <pthread.h>
#include <stdio.h>
#ifdef __vita__
#include <psp2/io/fcntl.h>
#endif
#include <stdlib.h>
#include <string.h>

#include "disc.h"
#include "dvd.h"
#include "hle.h"
#include "gx/gx.h"

#define DI_BASE   0xCC006000u
#define DISR      (DI_BASE + 0x00)
#define DICMDBUF0 (DI_BASE + 0x08)
#define DICMDBUF1 (DI_BASE + 0x0C)
#define DICMDBUF2 (DI_BASE + 0x10)
#define DIMAR     (DI_BASE + 0x14)
#define DILENGTH  (DI_BASE + 0x18)
#define DICR      (DI_BASE + 0x1C)
#define DIIMMBUF  (DI_BASE + 0x20)
#define DISR_TCINT 0x10u
#define PI_DI      0x00000004u

typedef struct {
    uint32_t off, len;
    char    *path;
    FILE    *f;  /* opened on first use (PC) */
    int      fd; /* the same on the Vita (kernel file calls); -1 until opened */
} Extent;

static Extent  *extents;
static int      n_extents;
static uint64_t bytes_read;
static uint32_t reads;

static uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3]; }

static void add_extent(uint32_t off, uint32_t len, const char *path)
{
    extents = realloc(extents, sizeof *extents * (size_t)(n_extents + 1));
    extents[n_extents++] = (Extent){off, len, strdup(path), NULL, -1};
}

static uint8_t *slurp(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *d = malloc(sz > 0 ? (size_t)sz : 1);
    if (d && fread(d, 1, (size_t)sz, f) != (size_t)sz) {
        free(d);
        d = NULL;
    }
    fclose(f);
    *n = (size_t)sz;
    return d;
}

static long file_size(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return n;
}

int rre_dvd_init(const char *sys_dir)
{
    char path[2048], files[1024];
    size_t boot_n, fst_n;
    if (rre_disc_is_image(sys_dir)) {
        long n = file_size(sys_dir);
        if (n <= 0)
            return 0;
        add_extent(0, (uint32_t)n, sys_dir);
        rre_log("dvd: reading the disc image %s (%ld MB)\n", sys_dir, n >> 20);
        return 1;
    }
    snprintf(path, sizeof path, "%s/boot.bin", sys_dir);
    uint8_t *boot = slurp(path, &boot_n);
    snprintf(path, sizeof path, "%s/fst.bin", sys_dir);
    uint8_t *fst = slurp(path, &fst_n);
    if (!boot || !fst || boot_n < 0x440 || fst_n < 12) {
        rre_log("dvd: missing boot.bin / fst.bin in %s\n", sys_dir);
        return 0;
    }

    /* system area */
    snprintf(path, sizeof path, "%s/boot.bin", sys_dir);
    add_extent(0, 0x440, path);
    snprintf(path, sizeof path, "%s/bi2.bin", sys_dir);
    add_extent(0x440, 0x2000, path);
    snprintf(path, sizeof path, "%s/apploader.img", sys_dir);
    long apl = file_size(path);
    if (apl > 0)
        add_extent(0x2440, (uint32_t)apl, path);
    snprintf(path, sizeof path, "%s/main.dol", sys_dir);
    long dol = file_size(path);
    if (dol > 0)
        add_extent(be32(boot + 0x420), (uint32_t)dol, path);
    snprintf(path, sizeof path, "%s/fst.bin", sys_dir);
    add_extent(be32(boot + 0x424), (uint32_t)fst_n, path);

    /* files, from the FST: 12-byte entries, then the name table */
    snprintf(files, sizeof files, "%s/../files", sys_dir);
    uint32_t n = be32(fst + 8);
    const char *names = (const char *)fst + 12 * n;
    struct { uint32_t end; size_t len; } stack[32];
    int depth = 0;
    char cur[1024];
    snprintf(cur, sizeof cur, "%s", files);
    stack[0].end = n;
    stack[0].len = strlen(cur);
    int missing = 0;
    for (uint32_t i = 1; i < n && 12 * (size_t)n <= fst_n; i++) {
        while (depth > 0 && i >= stack[depth].end)
            cur[stack[--depth].len] = 0;
        const uint8_t *e = fst + 12 * i;
        const char *name = names + (be32(e) & 0xFFFFFF);
        if (e[0]) { /* directory: entries up to be32(e+8) are inside it */
            if (depth + 1 >= 32)
                break;
            depth++;
            stack[depth].end = be32(e + 8);
            stack[depth].len = strlen(cur);
            snprintf(cur + strlen(cur), sizeof cur - strlen(cur), "/%s", name);
            stack[depth].len = strlen(cur) - strlen(name) - 1;
        } else {
            snprintf(path, sizeof path, "%s/%s", cur, name);
            if (file_size(path) < 0)
                missing++;
            add_extent(be32(e + 4), be32(e + 8), path);
        }
    }
    rre_log("dvd: %d disc extents (%u FST entries)%s\n", n_extents, n,
            missing ? "; some files are missing: run tools/extract.sh" : "");
    free(boot);
    free(fst);
    return 1;
}

/* Copy disc bytes [off, off+len) into guest memory at dst. Gaps read as zeros.
 * Runs on the reader thread: only it touches the extents' files. */
static void disc_read(uint8_t *dst, uint32_t addr, uint32_t off, uint32_t len)
{
    memset(dst, 0, len);
    for (int i = 0; i < n_extents; i++) {
        Extent *x = &extents[i];
        uint64_t lo = off > x->off ? off : x->off;
        uint64_t hi = (uint64_t)off + len < (uint64_t)x->off + x->len ? (uint64_t)off + len : (uint64_t)x->off + x->len;
        if (lo >= hi)
            continue;
#ifdef REC_TRACE /* PC debug builds: log every read */
        const char *base = strrchr(x->path, '/');
        rre_log("dvd: read %s +0x%llX, 0x%llX bytes -> %08X\n", base ? base + 1 : x->path,
                (unsigned long long)(lo - x->off), (unsigned long long)(hi - lo), addr);
#endif
        uint8_t *to = dst + (lo - off);
        uint32_t n = (uint32_t)(hi - lo), at = (uint32_t)(lo - x->off);
#ifdef __vita__
        /* The kernel's file calls, not the C library's buffered streams: those are
         * shared with the log and the other threads, and this is another thread */
        if (x->fd < 0 && (x->fd = sceIoOpen(x->path, SCE_O_RDONLY, 0)) < 0) {
            rre_log("dvd: cannot open %s (%08X)\n", x->path, (unsigned)x->fd);
            x->fd = -1;
            continue;
        }
        sceIoLseek(x->fd, (SceOff)at, SCE_SEEK_SET);
        while (n > 0) {
            int got = sceIoRead(x->fd, to, n);
            if (got <= 0)
                break;
            to += got, n -= (uint32_t)got;
        }
#else
        if (!x->f && !(x->f = fopen(x->path, "rb"))) {
            rre_log("dvd: cannot open %s\n", x->path);
            continue;
        }
        fseek(x->f, (long)at, SEEK_SET);
        size_t got = fread(to, 1, n, x->f);
        (void)got;
#endif
    }
}

/* Reads run on a reader thread, as the drive's DMA runs beside the CPU on the
 * console: the game keeps running (movies decode while the next chunk loads) and
 * the transfer-complete interrupt comes at the first event check after the read
 * has finished. A read from the memory card can take hundreds of milliseconds on
 * the Vita; done at the event check itself it stopped the game (and its audio)
 * for that long. The game does not touch a buffer before its read completes. */
static pthread_mutex_t rd_mx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  rd_cv = PTHREAD_COND_INITIALIZER;
static struct {
    uint8_t *dst;
    uint32_t addr, off, len;
} rd_job;
static volatile int rd_state; /* 0 idle, 1 reading, 2 done (atomic) */
static int          rd_thread = -1;
static uint64_t     rd_t0, rd_ticks, rd_max;

static void *reader(void *arg)
{
    (void)arg;
    pthread_mutex_lock(&rd_mx);
    for (;;) {
        while (__atomic_load_n(&rd_state, __ATOMIC_ACQUIRE) != 1)
            pthread_cond_wait(&rd_cv, &rd_mx);
        pthread_mutex_unlock(&rd_mx);
        disc_read(rd_job.dst, rd_job.addr, rd_job.off, rd_job.len);
        pthread_mutex_lock(&rd_mx);
        __atomic_store_n(&rd_state, 2, __ATOMIC_RELEASE);
        rre_raise_pi(0); /* wake an idle guest to take the completion */
    }
    return NULL;
}

static void complete(uint32_t dicr)
{
    WR32(DILENGTH, 0);
    WR32(DICR, dicr & ~1u);
    WR32(DISR, RD32(DISR) | DISR_TCINT);
    rre_raise_pi(PI_DI);
}

void rre_dvd_poll(void)
{
    uint32_t dicr = RD32(DICR);
    int st = __atomic_load_n(&rd_state, __ATOMIC_ACQUIRE);
    if (!(dicr & 1) && st != 2)
        return;
    if (st == 1)
        return; /* still reading */
    if (st == 2) {
        gx_texture_note_flush(rd_job.addr & 0x01FFFFFFu, rd_job.len); /* DMA: written behind the CPU cache */
        bytes_read += rd_job.len;
        reads++;
        uint64_t t = ppc_timebase() - rd_t0;
        rd_ticks += t;
        if (t > rd_max)
            rd_max = t;
        __atomic_store_n(&rd_state, 0, __ATOMIC_RELEASE);
        complete(dicr);
        return;
    }
    uint32_t cmd = RD32(DICMDBUF0), a1 = RD32(DICMDBUF1), a2 = RD32(DICMDBUF2);
    uint32_t mar = RD32(DIMAR), len = RD32(DILENGTH);
    switch (cmd >> 24) {
    case 0xA8: { /* read (sub-command 0x40 = disc ID, from offset 0) */
        rre_movie_yuv_quiesce(); /* never a disc read under a background colour conversion */
        uint32_t off = (cmd & 0xC0) == 0x40 ? 0 : a1 << 2, n = (dicr & 2) ? len : a2;
        uint32_t phys = mar & 0x01FFFFFFu;
        if (phys + (uint64_t)n > 0x01800000u) {
            rre_log("dvd: read %08X+%X outside MEM1\n", mar, n);
            break;
        }
        if (rd_thread < 0) {
            pthread_t t;
            pthread_attr_t at;
            pthread_attr_init(&at);
            pthread_attr_setstacksize(&at, 64 * 1024);
            pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
            rd_thread = pthread_create(&t, &at, reader, NULL) == 0;
            pthread_attr_destroy(&at);
        }
        rd_job.dst = PPC_PTR(0x80000000u | phys);
        rd_job.addr = mar, rd_job.off = off, rd_job.len = n;
        rd_t0 = ppc_timebase();
        if (!rd_thread) { /* no thread: read here */
            disc_read(rd_job.dst, mar, off, n);
            __atomic_store_n(&rd_state, 2, __ATOMIC_RELEASE);
            return;
        }
        pthread_mutex_lock(&rd_mx);
        __atomic_store_n(&rd_state, 1, __ATOMIC_RELEASE);
        pthread_cond_signal(&rd_cv);
        pthread_mutex_unlock(&rd_mx);
        return; /* completes at a later check */
    }
    case 0x12: /* inquiry: drive revision info */
        for (uint32_t i = 0; i < 0x20; i += 4)
            WR32(mar + i, 0);
        WR16(mar + 0, 0x0002);
        WR32(mar + 4, 0x20020402u);
        break;
    case 0xE0: /* request error: none */
    case 0xE2: /* audio status */
        WR32(DIIMMBUF, 0);
        break;
    default: /* seek (AB), stop motor (E3), audio stream (E1) / buffer config (E4): nothing to do */
        break;
    }
    complete(dicr);
}

void rre_dvd_stats(uint32_t *n_reads, uint64_t *n_bytes)
{
    *n_reads = reads;
    *n_bytes = bytes_read;
}

int rre_dvd_reading(void) { return __atomic_load_n(&rd_state, __ATOMIC_ACQUIRE); }

void rre_dvd_read_times(uint64_t *ticks, uint64_t *longest)
{
    *ticks = rd_ticks;
    *longest = rd_max;
    rd_max = 0;
}
