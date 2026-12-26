/*
 * Memory card: the SDK's CARD library answered at its public calls, with each
 * save kept as a host file.
 *
 * The real library talks to the card over EXI, and mounting it runs an unlock
 * handshake on the DSP; none of that hardware is here. The game only uses the
 * public calls (in its own wrapper, 8020D850..8020F2FC), so those are replaced:
 * slot A holds a 251-block card (2 MB) whose files live in rre_card_dir, one GCI
 * file each (the 64-byte directory entry, then the blocks: the layout Dolphin
 * imports and exports). Slot B is empty. With no rre_card_dir both slots are empty,
 * as before (the PC checks run that way, so a save can never change them).
 *
 * Every call does its work at once, but an async call's callback waits for the
 * game's next card call (it checks the slots every frame), as a real card's comes
 * a little later: the game sets up for the callback after the call returns, and a
 * load stuck on "Accessing..." when the callback came first. Until then
 * CARDGetResultCode says busy. Writes go to the host file right away (to a
 * temporary file, then renamed).
 */
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "hle.h"

const char *rre_card_dir; /* the slot A card's folder; NULL: no card */

enum {
    READY = 0, BUSY = -1, WRONGDEVICE = -2, NOCARD = -3, NOFILE = -4, IOERROR = -5, BROKEN = -6,
    EXIST = -7, NOENT = -8, INSSPACE = -9, NOPERM = -10, LIMIT = -11, NAMETOOLONG = -12,
    FATAL = -128
};
#define SECTOR 8192u
#define USER_BLOCKS 251u /* a 16 Mbit card: 256 blocks, 5 for the file system */
#define MAX_FILES 127
#define NAME_MAX_ 32

/* the directory entry (big-endian, as on the card and in a GCI file) */
enum {
    D_GAME = 0x00, D_COMPANY = 0x04, D_BANNER = 0x07, D_NAME = 0x08, D_TIME = 0x28, D_ICON_ADDR = 0x2C,
    D_ICON_FMT = 0x30, D_ICON_SPEED = 0x32, D_PERM = 0x34, D_COPIES = 0x35, D_BLOCK = 0x36, D_LENGTH = 0x38,
    D_COMMENT = 0x3C, D_SIZE = 0x40
};

typedef struct {
    int used;
    uint8_t dir[D_SIZE];
    uint8_t *data;
    char path[512];
} CardFile;

static CardFile files[MAX_FILES];
static int mounted;
static int32_t result = NOCARD;
static uint16_t next_block = 5;

static uint16_t be16(const uint8_t *p) { return (uint16_t)(p[0] << 8 | p[1]); }
static uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }
static void put16(uint8_t *p, uint32_t v) { p[0] = (uint8_t)(v >> 8), p[1] = (uint8_t)v; }
static void put32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)(v >> 24), p[1] = (uint8_t)(v >> 16), p[2] = (uint8_t)(v >> 8), p[3] = (uint8_t)v; }

static uint32_t file_bytes(const CardFile *f) { return be16(f->dir + D_LENGTH) * SECTOR; }

static void guest_read(void *dst, uint32_t a, uint32_t n)
{
    uint8_t *d = dst;
    for (uint32_t i = 0; i < n; i++)
        d[i] = RD8(a + i);
}
static void guest_write(uint32_t a, const void *src, uint32_t n)
{
    const uint8_t *s = src;
    for (uint32_t i = 0; i < n; i++)
        WR8(a + i, s[i]);
}

/* a guest file name, at most 32 characters (no terminator needed at 32) */
static int guest_name(uint32_t a, char out[NAME_MAX_ + 1])
{
    for (int i = 0; i <= NAME_MAX_; i++) {
        out[i] = (char)RD8(a + (uint32_t)i);
        if (!out[i])
            return 0;
    }
    out[NAME_MAX_] = 0;
    return NAMETOOLONG;
}

void rre_set_guest_date(int64_t seconds_since_2000)
{
    ppc_tb_offset = (uint64_t)seconds_since_2000 * 40500000ull - ppc_timebase();
}

/* seconds since 2000-01-01, as the card keeps them: the game's clock, when the host
 * set it (local time, as the console's), else UTC */
static uint32_t card_time(void)
{
    if (ppc_tb_offset)
        return (uint32_t)((ppc_timebase() + ppc_tb_offset) / 40500000ull);
    return (uint32_t)(time(NULL) - 946684800);
}

static int same_game(const CardFile *f)
{
    for (int i = 0; i < 4; i++)
        if (f->dir[D_GAME + i] != RD8(0x80000000u + (uint32_t)i))
            return 0;
    return f->dir[D_COMPANY] == RD8(0x80000004u) && f->dir[D_COMPANY + 1] == RD8(0x80000005u);
}

static int find(const char *name)
{
    for (int i = 0; i < MAX_FILES; i++)
        if (files[i].used && same_game(&files[i]) && !strncmp((const char *)files[i].dir + D_NAME, name, NAME_MAX_))
            return i;
    return -1;
}

static uint32_t used_blocks(void)
{
    uint32_t n = 0;
    for (int i = 0; i < MAX_FILES; i++)
        if (files[i].used)
            n += be16(files[i].dir + D_LENGTH);
    return n;
}

static int save(CardFile *f)
{
    char tmp[520];
    snprintf(tmp, sizeof tmp, "%s.tmp", f->path);
    FILE *o = fopen(tmp, "wb");
    if (!o) {
        rre_log("card: can't write %s\n", tmp);
        return IOERROR;
    }
    size_t n = fwrite(f->dir, 1, D_SIZE, o) + fwrite(f->data, 1, file_bytes(f), o);
    if (fclose(o) != 0 || n != D_SIZE + file_bytes(f)) {
        rre_log("card: writing %s failed\n", tmp);
        remove(tmp);
        return IOERROR;
    }
    remove(f->path); /* the Vita's rename doesn't replace */
    if (rename(tmp, f->path) != 0) {
        rre_log("card: can't rename %s\n", tmp);
        return IOERROR;
    }
    return READY;
}

static void make_path(CardFile *f)
{
    char name[NAME_MAX_ + 1];
    memcpy(name, f->dir + D_NAME, NAME_MAX_);
    name[NAME_MAX_] = 0;
    for (char *p = name; *p; p++)
        if (!((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') || (*p >= '0' && *p <= '9') || *p == '.' || *p == '-'))
            *p = '_';
    snprintf(f->path, sizeof f->path, "%s/%c%c%c%c%c%c-%s.gci", rre_card_dir, f->dir[0], f->dir[1], f->dir[2], f->dir[3],
             f->dir[4], f->dir[5], name);
}

static void load_all(void)
{
    for (int i = 0; i < MAX_FILES; i++) {
        free(files[i].data);
        memset(&files[i], 0, sizeof files[i]);
    }
    next_block = 5;
    mkdir(rre_card_dir, 0777);
    DIR *d = opendir(rre_card_dir);
    if (!d) {
        rre_log("card: can't open %s\n", rre_card_dir);
        return;
    }
    struct dirent *e;
    int n = 0;
    while ((e = readdir(d))) {
        size_t len = strlen(e->d_name);
        if (len < 5 || strcmp(e->d_name + len - 4, ".gci"))
            continue;
        int slot = 0;
        while (slot < MAX_FILES && files[slot].used)
            slot++;
        if (slot == MAX_FILES)
            break;
        CardFile *f = &files[slot];
        snprintf(f->path, sizeof f->path, "%s/%s", rre_card_dir, e->d_name);
        FILE *in = fopen(f->path, "rb");
        if (!in)
            continue;
        int ok = fread(f->dir, 1, D_SIZE, in) == D_SIZE;
        uint32_t bytes = file_bytes(f);
        if (ok && bytes && used_blocks() + be16(f->dir + D_LENGTH) <= USER_BLOCKS) {
            f->data = calloc(1, bytes);
            ok = f->data && fread(f->data, 1, bytes, in) == bytes;
        } else
            ok = 0;
        fclose(in);
        if (!ok) {
            rre_log("card: %s is not a whole GCI file; left out\n", f->path);
            free(f->data);
            memset(f, 0, sizeof *f);
            continue;
        }
        f->used = 1;
        put16(f->dir + D_BLOCK, next_block);
        next_block = (uint16_t)(next_block + be16(f->dir + D_LENGTH));
        n++;
    }
    closedir(d);
    rre_log("card: slot A mounted from %s: %d files, %u of %u blocks used\n", rre_card_dir, n, used_blocks(), USER_BLOCKS);
}

/* an async call's callback, void cb(s32 chan, s32 result), for the next card call */
static struct { uint32_t cb; int32_t chan, res; } due[8];
static int ndue;

static void callback(Cpu *c, uint32_t cb, int32_t chan, int32_t res)
{
    (void)c;
    if (ndue == 8) {
        rre_log("card: too many callbacks waiting; one is dropped\n");
        result = res;
        return;
    }
    due[ndue].cb = cb, due[ndue].chan = chan, due[ndue].res = res;
    ndue++;
    result = BUSY;
}

/* Run the callbacks that are due, at the start of a card call (whose arguments
 * are kept: a callback may make card calls of its own). */
static void deliver(Cpu *c)
{
    if (!ndue)
        return;
    uint32_t args[8], sp = c->r[1], lr = c->lr;
    memcpy(args, &c->r[3], sizeof args);
    while (ndue) {
        uint32_t cb = due[0].cb;
        int32_t chan = due[0].chan, res = due[0].res;
        memmove(due, due + 1, (size_t)--ndue * sizeof due[0]);
        result = res;
        if (!cb)
            continue;
        c->r[1] = sp - 32;
        WR32(c->r[1], sp);
        c->r[3] = (uint32_t)chan, c->r[4] = (uint32_t)res;
        c->ctr = c->r[12] = cb;
        ppc_call(c, cb);
        c->r[1] = sp, c->lr = lr;
    }
    memcpy(&c->r[3], args, sizeof args);
}

#define RET(v) (c->r[3] = (uint32_t)(int32_t)(v))

static int slot_ok(int32_t chan) { return chan == 0 && rre_card_dir; }

HLE(CARDInit) { (void)c; }

/* s32 CARDProbeEx(s32 chan, s32 *memSize, s32 *sectorSize) */
HLE(CARDProbeEx)
{
    deliver(c);
    if (!slot_ok((int32_t)c->r[3])) {
        RET(NOCARD);
        return;
    }
    if (c->r[4])
        WR32(c->r[4], 16); /* Mbit */
    if (c->r[5])
        WR32(c->r[5], SECTOR);
    RET(READY);
}

/* s32 CARDMountAsync(s32 chan, void *workArea, CARDCallback detach, CARDCallback attach) */
HLE(CARDMountAsync)
{
    deliver(c);
    int32_t chan = (int32_t)c->r[3];
    uint32_t cb = c->r[6];
    if (!slot_ok(chan)) {
        RET(NOCARD);
        return;
    }
    if (!mounted)
        load_all();
    mounted = 1;
    callback(c, cb, chan, READY);
    RET(READY);
}

HLE(CARDUnmount)
{
    deliver(c);
    if (slot_ok((int32_t)c->r[3])) {
        mounted = 0, ndue = 0;
        result = NOCARD;
        RET(READY);
    } else
        RET(NOCARD);
}

/* s32 CARDCheckExAsync(s32 chan, s32 *xferBytes, CARDCallback cb) */
HLE(CARDCheckExAsync)
{
    deliver(c);
    int32_t chan = (int32_t)c->r[3];
    if (!slot_ok(chan) || !mounted) {
        RET(NOCARD);
        return;
    }
    if (c->r[4])
        WR32(c->r[4], 0);
    callback(c, c->r[5], chan, READY);
    RET(READY);
}

/* s32 CARDFormatAsync(s32 chan, CARDCallback cb): every file goes */
HLE(CARDFormatAsync)
{
    deliver(c);
    int32_t chan = (int32_t)c->r[3];
    if (!slot_ok(chan) || !mounted) {
        RET(NOCARD);
        return;
    }
    rre_log("card: formatting slot A\n");
    for (int i = 0; i < MAX_FILES; i++)
        if (files[i].used) {
            remove(files[i].path);
            free(files[i].data);
            memset(&files[i], 0, sizeof files[i]);
        }
    callback(c, c->r[4], chan, READY);
    RET(READY);
}

HLE(CARDGetResultCode)
{
    deliver(c);
    RET(slot_ok((int32_t)c->r[3]) && mounted ? result : NOCARD);
}

/* s32 CARDFreeBlocks(s32 chan, s32 *bytesNotUsed, s32 *filesNotUsed) */
HLE(CARDFreeBlocks)
{
    deliver(c);
    if (!slot_ok((int32_t)c->r[3]) || !mounted) {
        RET(NOCARD);
        return;
    }
    int nfiles = 0;
    for (int i = 0; i < MAX_FILES; i++)
        nfiles += files[i].used;
    if (c->r[4])
        WR32(c->r[4], (USER_BLOCKS - used_blocks()) * SECTOR);
    if (c->r[5])
        WR32(c->r[5], (uint32_t)(MAX_FILES - nfiles));
    RET(READY);
}

/* CARDFileInfo: chan, fileNo, offset, length (s32), iBlock (u16) */
static void fill_info(uint32_t fi, int32_t chan, int no)
{
    WR32(fi + 0, (uint32_t)chan);
    WR32(fi + 4, (uint32_t)no);
    WR32(fi + 8, 0);
    WR32(fi + 12, file_bytes(&files[no]));
    WR16(fi + 16, be16(files[no].dir + D_BLOCK));
}

/* s32 CARDOpen(s32 chan, const char *fileName, CARDFileInfo *fileInfo) */
HLE(CARDOpen)
{
    deliver(c);
    int32_t chan = (int32_t)c->r[3];
    char name[NAME_MAX_ + 1];
    if (!slot_ok(chan) || !mounted) {
        RET(NOCARD);
        return;
    }
    if (guest_name(c->r[4], name)) {
        RET(NAMETOOLONG);
        return;
    }
    int no = find(name);
    if (no < 0) {
        RET(NOFILE);
        return;
    }
    fill_info(c->r[5], chan, no);
    RET(READY);
}

HLE(CARDClose)
{
    deliver(c);
    WR32(c->r[3], (uint32_t)-1);
    RET(READY);
}

/* s32 CARDCreateAsync(s32 chan, const char *fileName, u32 size, CARDFileInfo *fileInfo, CARDCallback cb) */
HLE(CARDCreateAsync)
{
    deliver(c);
    int32_t chan = (int32_t)c->r[3];
    uint32_t size = c->r[5], fi = c->r[6], cb = c->r[7];
    char name[NAME_MAX_ + 1];
    if (!slot_ok(chan) || !mounted) {
        RET(NOCARD);
        return;
    }
    if (guest_name(c->r[4], name) || !name[0]) {
        RET(NAMETOOLONG);
        return;
    }
    if (!size || size % SECTOR) {
        RET(FATAL);
        return;
    }
    if (find(name) >= 0) {
        RET(EXIST);
        return;
    }
    int no = 0;
    while (no < MAX_FILES && files[no].used)
        no++;
    if (no == MAX_FILES) {
        RET(NOENT);
        return;
    }
    if (used_blocks() + size / SECTOR > USER_BLOCKS) {
        RET(INSSPACE);
        return;
    }
    CardFile *f = &files[no];
    memset(f, 0, sizeof *f);
    memset(f->dir, 0xFF, D_SIZE);
    for (uint32_t i = 0; i < 6; i++)
        f->dir[D_GAME + i] = RD8(0x80000000u + i);
    f->dir[D_BANNER] = 0;
    memset(f->dir + D_NAME, 0, NAME_MAX_);
    memcpy(f->dir + D_NAME, name, strlen(name));
    put32(f->dir + D_TIME, card_time());
    put16(f->dir + D_ICON_FMT, 0);
    put16(f->dir + D_ICON_SPEED, 0);
    f->dir[D_PERM] = 0x04; /* public */
    f->dir[D_COPIES] = 0;
    put16(f->dir + D_BLOCK, next_block);
    put16(f->dir + D_LENGTH, size / SECTOR);
    next_block = (uint16_t)(next_block + size / SECTOR);
    f->data = calloc(1, size);
    if (!f->data) {
        RET(INSSPACE);
        return;
    }
    make_path(f);
    f->used = 1;
    int r = save(f);
    if (r) {
        free(f->data);
        memset(f, 0, sizeof *f);
        RET(r);
        return;
    }
    rre_log("card: created \"%s\", %u blocks\n", name, size / SECTOR);
    fill_info(fi, chan, no);
    callback(c, cb, chan, READY);
    RET(READY);
}

/* the file a CARDFileInfo names, or NULL */
static CardFile *info_file(uint32_t fi, int32_t *chan)
{
    *chan = (int32_t)RD32(fi);
    uint32_t no = RD32(fi + 4);
    if (!slot_ok(*chan) || !mounted || no >= MAX_FILES || !files[no].used)
        return NULL;
    return &files[no];
}

/* s32 CARDReadAsync(CARDFileInfo *fileInfo, void *buf, s32 length, s32 offset, CARDCallback cb) */
HLE(CARDReadAsync)
{
    deliver(c);
    int32_t chan;
    uint32_t buf = c->r[4], len = c->r[5], off = c->r[6], cb = c->r[7];
    CardFile *f = info_file(c->r[3], &chan);
    if (!f) {
        RET(NOFILE);
        return;
    }
    if (len % 512 || off % 512 || (uint64_t)off + len > file_bytes(f)) {
        RET(FATAL);
        return;
    }
    guest_write(buf, f->data + off, len);
    WR32(c->r[3] + 8, off + len);
    callback(c, cb, chan, READY);
    RET(READY);
}

/* s32 CARDWriteAsync(CARDFileInfo *fileInfo, const void *buf, s32 length, s32 offset, CARDCallback cb) */
HLE(CARDWriteAsync)
{
    deliver(c);
    int32_t chan;
    uint32_t buf = c->r[4], len = c->r[5], off = c->r[6], cb = c->r[7];
    CardFile *f = info_file(c->r[3], &chan);
    if (!f) {
        RET(NOFILE);
        return;
    }
    if (len % SECTOR || off % SECTOR || (uint64_t)off + len > file_bytes(f)) {
        RET(FATAL);
        return;
    }
    guest_read(f->data + off, buf, len);
    put32(f->dir + D_TIME, card_time());
    int r = save(f);
    if (r) {
        RET(r);
        return;
    }
    rre_log("card: wrote %u bytes of \"%.32s\" at %u\n", len, (const char *)f->dir + D_NAME, off);
    WR32(c->r[3] + 8, off + len);
    callback(c, cb, chan, READY);
    RET(READY);
}

/* s32 CARDDeleteAsync(s32 chan, const char *fileName, CARDCallback cb) */
HLE(CARDDeleteAsync)
{
    deliver(c);
    int32_t chan = (int32_t)c->r[3];
    char name[NAME_MAX_ + 1];
    if (!slot_ok(chan) || !mounted) {
        RET(NOCARD);
        return;
    }
    if (guest_name(c->r[4], name)) {
        RET(NAMETOOLONG);
        return;
    }
    int no = find(name);
    if (no < 0) {
        RET(NOFILE);
        return;
    }
    remove(files[no].path);
    free(files[no].data);
    memset(&files[no], 0, sizeof files[no]);
    rre_log("card: deleted \"%s\"\n", name);
    callback(c, c->r[5], chan, READY);
    RET(READY);
}

/*
 * CARDStat: fileName[32], length, time, gameName[4], company[2], bannerFormat,
 * pad, iconAddr, iconFormat (u16), iconSpeed (u16), commentAddr, then where the
 * banner, its palette, the eight icons, their palette and the data start (from
 * the formats: the library's own layout).
 */
enum {
    S_NAME = 0x00, S_LENGTH = 0x20, S_TIME = 0x24, S_GAME = 0x28, S_COMPANY = 0x2C, S_BANNER = 0x2E,
    S_ICON_ADDR = 0x30, S_ICON_FMT = 0x34, S_ICON_SPEED = 0x36, S_COMMENT = 0x38, S_OFF_BANNER = 0x3C,
    S_OFF_BANNER_TLUT = 0x40, S_OFF_ICON = 0x44, S_OFF_ICON_TLUT = 0x64, S_OFF_DATA = 0x68
};

static void icon_offsets(const uint8_t *dir, uint32_t st)
{
    uint32_t off = be32(dir + D_ICON_ADDR);
    uint8_t banner = dir[D_BANNER];
    uint16_t fmt = be16(dir + D_ICON_FMT);
    if (off == 0xFFFFFFFFu) {
        WR8(st + S_BANNER, 0);
        WR16(st + S_ICON_FMT, 0);
        WR16(st + S_ICON_SPEED, 0);
        off = 0, banner = 0, fmt = 0;
    }
    switch (banner & 3) {
    case 1: /* C8: 96x32 indices, then a 256-colour palette */
        WR32(st + S_OFF_BANNER, off);
        off += 96 * 32;
        WR32(st + S_OFF_BANNER_TLUT, off);
        off += 2 * 256;
        break;
    case 2: /* RGB5A3 */
        WR32(st + S_OFF_BANNER, off);
        off += 2 * 96 * 32;
        WR32(st + S_OFF_BANNER_TLUT, 0xFFFFFFFFu);
        break;
    default:
        WR32(st + S_OFF_BANNER, 0xFFFFFFFFu);
        WR32(st + S_OFF_BANNER_TLUT, 0xFFFFFFFFu);
        break;
    }
    int tlut = 0;
    for (uint32_t i = 0; i < 8; i++) {
        switch ((fmt >> (2 * i)) & 3) {
        case 1:
            WR32(st + S_OFF_ICON + 4 * i, off);
            off += 32 * 32;
            tlut = 1;
            break;
        case 2:
            WR32(st + S_OFF_ICON + 4 * i, off);
            off += 2 * 32 * 32;
            break;
        default:
            WR32(st + S_OFF_ICON + 4 * i, 0xFFFFFFFFu);
            break;
        }
    }
    if (tlut) {
        WR32(st + S_OFF_ICON_TLUT, off);
        off += 2 * 256;
    } else
        WR32(st + S_OFF_ICON_TLUT, 0xFFFFFFFFu);
    WR32(st + S_OFF_DATA, off);
}

/* s32 CARDGetStatus(s32 chan, s32 fileNo, CARDStat *stat) */
HLE(CARDGetStatus)
{
    deliver(c);
    int32_t chan = (int32_t)c->r[3];
    uint32_t no = c->r[4], st = c->r[5];
    if (!slot_ok(chan) || !mounted) {
        RET(NOCARD);
        return;
    }
    if (no >= MAX_FILES) {
        RET(FATAL);
        return;
    }
    if (!files[no].used) {
        RET(NOFILE);
        return;
    }
    const uint8_t *d = files[no].dir;
    guest_write(st + S_NAME, d + D_NAME, NAME_MAX_);
    WR32(st + S_LENGTH, file_bytes(&files[no]));
    WR32(st + S_TIME, be32(d + D_TIME));
    guest_write(st + S_GAME, d + D_GAME, 4);
    guest_write(st + S_COMPANY, d + D_COMPANY, 2);
    WR8(st + S_BANNER, d[D_BANNER]);
    WR32(st + S_ICON_ADDR, be32(d + D_ICON_ADDR));
    WR16(st + S_ICON_FMT, be16(d + D_ICON_FMT));
    WR16(st + S_ICON_SPEED, be16(d + D_ICON_SPEED));
    WR32(st + S_COMMENT, be32(d + D_COMMENT));
    icon_offsets(d, st);
    RET(READY);
}

/* s32 CARDSetStatusAsync(s32 chan, s32 fileNo, CARDStat *stat, CARDCallback cb) */
HLE(CARDSetStatusAsync)
{
    deliver(c);
    int32_t chan = (int32_t)c->r[3];
    uint32_t no = c->r[4], st = c->r[5], cb = c->r[6];
    if (!slot_ok(chan) || !mounted) {
        RET(NOCARD);
        return;
    }
    if (no >= MAX_FILES) {
        RET(FATAL);
        return;
    }
    if (!files[no].used) {
        RET(NOFILE);
        return;
    }
    uint32_t icon = RD32(st + S_ICON_ADDR), comment = RD32(st + S_COMMENT);
    if ((icon != 0xFFFFFFFFu && icon >= 512) || (comment != 0xFFFFFFFFu && comment % SECTOR > SECTOR - 64)) {
        RET(FATAL);
        return;
    }
    CardFile *f = &files[no];
    f->dir[D_BANNER] = RD8(st + S_BANNER);
    put32(f->dir + D_ICON_ADDR, icon);
    put16(f->dir + D_ICON_FMT, RD16(st + S_ICON_FMT));
    put16(f->dir + D_ICON_SPEED, RD16(st + S_ICON_SPEED));
    put32(f->dir + D_COMMENT, comment);
    put32(f->dir + D_TIME, card_time());
    int r = save(f);
    if (r) {
        RET(r);
        return;
    }
    icon_offsets(f->dir, st);
    callback(c, cb, chan, READY);
    RET(READY);
}

/* s32 CARDGetSerialNo(s32 chan, u64 *serialNo) */
HLE(CARDGetSerialNo)
{
    deliver(c);
    if (!slot_ok((int32_t)c->r[3]) || !mounted) {
        RET(NOCARD);
        return;
    }
    WR32(c->r[4], 0x52524556u); /* any fixed number */
    WR32(c->r[4] + 4, 0x49544131u);
    RET(READY);
}
