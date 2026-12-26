/*
 * Texture decoding: GameCube tiled formats in main memory -> RGBA8 (R in the
 * low byte), with a small cache. Entries are re-hashed to catch changes: every
 * frame at first, then less often while they stay the same (a sample every 8th
 * frame, all of it every 64th). A guest data-cache flush (dcbf / dcbst, DCFlushRange...) or an EFB copy
 * over an entry makes it checked at its next use; a TLUT load, all palette
 * textures. (The GPU sees CPU writes only after a flush, so a well-behaved game
 * always flushes texture data it changes.)
 * RRE_TEX_VERIFY=1 hashes every use anyway and counts changes that came with no
 * flush ("missed" in the frame stats), which the back-off could show late.
 *
 * BP registers per texture map m (maps 4-7 sit 0x20 higher):
 *   0x80 SETMODE0 (wrap s/t, filters)   0x88 SETIMAGE0 (size, format)
 *   0x94 SETIMAGE3 (address >> 5)       0x98 SETTLUT (TMEM offset >> 9, format)
 */
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include "../hle.h"
#include "gx.h"

static uint8_t tlut_mem[1 << 19]; /* TLUTs, addressed by (offset << 9) */
uint32_t gx_tlut_gen;
/* What each 512 bytes of tlut_mem were last loaded with: how many bytes and their hash
 * (as palette_hash gives it) */
static struct { uint32_t len, hash; } tlut_slot[1024];

void gx_tmem_load_tlut(uint32_t src, uint32_t tmem_addr, uint32_t bytes)
{
    /* A race loads a palette before most textures, some 270 a picture, usually the one
     * already there: that changes nothing. The others are copied and hashed at once. */
    tmem_addr &= sizeof tlut_mem - 1; /* a multiple of 512, bytes of 32 */
    if (tmem_addr + bytes > sizeof tlut_mem)
        bytes = (uint32_t)sizeof tlut_mem - tmem_addr;
    src &= 0x01FFFFFFu;
    if (src + bytes > 0x02000000u)
        return;
    const uint8_t *from = ppc_mem + src;
    uint8_t *to = tlut_mem + tmem_addr;
    if (!memcmp(to, from, bytes))
        return;
    gx_tlut_gen++;
    for (uint32_t s = tmem_addr >> 9; bytes; s++) {
        uint32_t n = bytes < 512 ? bytes : 512, h = 2166136261u;
        for (uint32_t k = 0; k < n; k += 4) {
            uint32_t w;
            memcpy(&w, from + k, 4);
            memcpy(to + k, &w, 4);
            h = (h ^ w) * 16777619u;
        }
        h ^= n;
        h += !h;
        tlut_slot[s].len = n, tlut_slot[s].hash = h;
        from += n, to += n, bytes -= n;
    }
}

static uint32_t rgba(unsigned r, unsigned g, unsigned b, unsigned a)
{
    return (uint32_t)r | (uint32_t)g << 8 | (uint32_t)b << 16 | (uint32_t)a << 24;
}

static uint32_t from565(uint16_t v)
{
    unsigned r = (v >> 11) & 31, g = (v >> 5) & 63, b = v & 31;
    return rgba(r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2, 255);
}

static uint32_t from5a3(uint16_t v)
{
    if (v & 0x8000) {
        unsigned r = (v >> 10) & 31, g = (v >> 5) & 31, b = v & 31;
        return rgba(r << 3 | r >> 2, g << 3 | g >> 2, b << 3 | b >> 2, 255);
    }
    unsigned a = (v >> 12) & 7, r = (v >> 8) & 15, g = (v >> 4) & 15, b = v & 15;
    return rgba(r * 17, g * 17, b * 17, a << 5 | a << 2 | a >> 1);
}

static uint32_t from_ia8(uint16_t v) { unsigned i = v & 255; return rgba(i, i, i, v >> 8); }

static uint32_t palette(int fmt, uint32_t tlut_off, unsigned idx)
{
    const uint8_t *p = tlut_mem + ((tlut_off + idx * 2) & (sizeof tlut_mem - 2));
    uint16_t v = (uint16_t)(p[0] << 8 | p[1]);
    return fmt == 0 ? from_ia8(v) : fmt == 1 ? from565(v) : from5a3(v);
}

/* Block (tile) dimensions and bits per texel of each format. */
static void tile_shape(int fmt, int *bw, int *bh, int *bpp)
{
    switch (fmt) {
    case 0: case 8: case 14: *bw = 8, *bh = 8, *bpp = 4; break;      /* I4 C4 CMPR */
    case 1: case 2: case 9: *bw = 8, *bh = 4, *bpp = 8; break;       /* I8 IA4 C8 */
    case 6: *bw = 4, *bh = 4, *bpp = 32; break;                      /* RGBA8 */
    default: *bw = 4, *bh = 4, *bpp = 16; break;                     /* IA8 565 5A3 C14X2 */
    }
}

uint32_t gx_texture_bytes(int fmt, int w, int h)
{
    int bw, bh, bpp;
    tile_shape(fmt, &bw, &bh, &bpp);
    uint32_t tw = (uint32_t)(w + bw - 1) / (uint32_t)bw, th = (uint32_t)(h + bh - 1) / (uint32_t)bh;
    return tw * th * (uint32_t)(bw * bh * bpp / 8);
}

static void decode_cmpr_block(const uint8_t *s, uint32_t *out, int stride)
{
    uint16_t c0 = (uint16_t)(s[0] << 8 | s[1]), c1 = (uint16_t)(s[2] << 8 | s[3]);
    uint32_t pal[4];
    pal[0] = from565(c0);
    pal[1] = from565(c1);
    unsigned r0 = pal[0] & 255, g0 = (pal[0] >> 8) & 255, b0 = (pal[0] >> 16) & 255;
    unsigned r1 = pal[1] & 255, g1 = (pal[1] >> 8) & 255, b1 = (pal[1] >> 16) & 255;
    if (c0 > c1) {
        pal[2] = rgba((2 * r0 + r1) / 3, (2 * g0 + g1) / 3, (2 * b0 + b1) / 3, 255);
        pal[3] = rgba((r0 + 2 * r1) / 3, (g0 + 2 * g1) / 3, (b0 + 2 * b1) / 3, 255);
    } else {
        pal[2] = rgba((r0 + r1) / 2, (g0 + g1) / 2, (b0 + b1) / 2, 255);
        pal[3] = rgba((r0 + r1) / 2, (g0 + g1) / 2, (b0 + b1) / 2, 0);
    }
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
            out[y * stride + x] = pal[(s[4 + y] >> (6 - 2 * x)) & 3];
}

/* Decode a whole texture into out (w*h). */
static void decode(const uint8_t *src, int fmt, int w, int h, int tlut_fmt, uint32_t tlut_off, uint32_t *out)
{
    int bw, bh, bpp;
    tile_shape(fmt, &bw, &bh, &bpp);
    int tiles_x = (w + bw - 1) / bw, tiles_y = (h + bh - 1) / bh;
    int tile_bytes = bw * bh * bpp / 8;
    uint32_t tmp[64];

    if (fmt == 6 && w % 4 == 0 && h % 4 == 0) {
        /* RGBA8 (the movie's frames, 512x448): straight into place, no per-texel
         * format switch or tile buffer. 4x4 tiles of 64 bytes: AR pairs, then GB. */
        for (int ty = 0; ty < tiles_y; ty++)
            for (int tx = 0; tx < tiles_x; tx++) {
                const uint8_t *s = src + (size_t)(ty * tiles_x + tx) * 64u;
#ifdef __ARM_NEON
                /* AR AR.. then GB GB..: split each into two planes, then interleave
                 * R G B A, 16 texels (four rows of four) at once */
                uint8x16x2_t ar = vld2q_u8(s), gb = vld2q_u8(s + 32);
                uint8x8x4_t lo = {{vget_low_u8(ar.val[1]), vget_low_u8(gb.val[0]), vget_low_u8(gb.val[1]),
                                   vget_low_u8(ar.val[0])}};
                uint8x8x4_t hi = {{vget_high_u8(ar.val[1]), vget_high_u8(gb.val[0]), vget_high_u8(gb.val[1]),
                                   vget_high_u8(ar.val[0])}};
                uint8_t t[64];
                vst4_u8(t, lo);
                vst4_u8(t + 32, hi);
                for (int y = 0; y < 4; y++)
                    vst1q_u8((uint8_t *)(out + (size_t)(ty * 4 + y) * (size_t)w + (size_t)tx * 4),
                             vld1q_u8(t + 16 * y));
                continue;
#endif
                for (int y = 0; y < 4; y++) {
                    uint32_t *o = out + (size_t)(ty * 4 + y) * (size_t)w + (size_t)tx * 4;
                    const uint8_t *ar = s + 8 * y, *gb = s + 32 + 8 * y;
                    for (int x = 0; x < 4; x++)
                        o[x] = rgba(ar[2 * x + 1], gb[2 * x], gb[2 * x + 1], ar[2 * x]);
                }
            }
        return;
    }

    for (int ty = 0; ty < tiles_y; ty++) {
        for (int tx = 0; tx < tiles_x; tx++) {
            const uint8_t *s = src + (size_t)(ty * tiles_x + tx) * (size_t)tile_bytes;
            for (int i = 0; i < bw * bh; i++) {
                uint32_t c = 0;
                switch (fmt) {
                case 0: { unsigned v = (s[i / 2] >> ((i & 1) ? 0 : 4)) & 15; c = rgba(v * 17, v * 17, v * 17, v * 17); break; }
                case 1: c = rgba(s[i], s[i], s[i], s[i]); break;
                case 2: { unsigned a = s[i] >> 4, l = s[i] & 15; c = rgba(l * 17, l * 17, l * 17, a * 17); break; }
                case 3: c = from_ia8((uint16_t)(s[2 * i] << 8 | s[2 * i + 1])); break;
                case 4: c = from565((uint16_t)(s[2 * i] << 8 | s[2 * i + 1])); break;
                case 5: c = from5a3((uint16_t)(s[2 * i] << 8 | s[2 * i + 1])); break;
                case 6: c = rgba(s[2 * i + 1], s[32 + 2 * i], s[32 + 2 * i + 1], s[2 * i]); break;
                case 8: c = palette(tlut_fmt, tlut_off, (s[i / 2] >> ((i & 1) ? 0 : 4)) & 15); break;
                case 9: c = palette(tlut_fmt, tlut_off, s[i]); break;
                case 10: c = palette(tlut_fmt, tlut_off, (unsigned)(s[2 * i] << 8 | s[2 * i + 1]) & 0x3FFF); break;
                case 14: break;
                }
                tmp[i] = c;
            }
            if (fmt == 14)
                for (int b = 0; b < 4; b++)
                    decode_cmpr_block(s + 8 * b, tmp + (b >> 1) * 32 + (b & 1) * 4, 8);
            for (int y = 0; y < bh; y++) {
                int py = ty * bh + y;
                if (py >= h)
                    break;
                for (int x = 0; x < bw; x++) {
                    int px = tx * bw + x;
                    if (px < w)
                        out[py * w + px] = tmp[y * bw + x];
                }
            }
        }
    }
}

/* ------------------------------------------------------------ EFB copy encoding */

/* One texel of an EFB copy, in the copy format's tiled layout. Formats (BP 0x52
 * bits 3-6, rearranged): 0 R4/I4, 1 and 8 R8/I8, 2 RA4/IA4, 3 RA8/IA8, 4 RGB565,
 * 5 RGB5A3, 6 RGBA8, 7 A8, 9 G8, 10 B8, 11 RG8, 12 GB8. */
static void put_texel(uint8_t *base, uint32_t stride, int fmt, int x, int y, const int c[4], int intensity)
{
    int lum = (66 * c[0] + 129 * c[1] + 25 * c[2] + 128) / 256 + 16;
    if (lum > 255)
        lum = 255;
    int r = intensity ? lum : c[0];
    uint8_t *tile;
    switch (fmt) {
    case 0: { /* 4 bpp: 8x8 */
        tile = base + (uint32_t)(y / 8) * stride + (uint32_t)(x / 8) * 32;
        uint8_t *p = tile + (y % 8) * 4 + (x % 8) / 2;
        int v = r >> 4;
        *p = (x & 1) ? (uint8_t)((*p & 0xF0) | v) : (uint8_t)((*p & 0x0F) | v << 4);
        return;
    }
    case 1: case 7: case 8: case 9: case 10: case 2: { /* 8 bpp: 8x4 */
        int v = fmt == 7 ? c[3] : fmt == 9 ? c[1] : fmt == 10 ? c[2] : r;
        if (fmt == 2)
            v = (c[3] & 0xF0) | (r >> 4);
        tile = base + (uint32_t)(y / 4) * stride + (uint32_t)(x / 8) * 32;
        tile[(y % 4) * 8 + x % 8] = (uint8_t)v;
        return;
    }
    case 6: { /* RGBA8: 4x4, AR block then GB block */
        tile = base + (uint32_t)(y / 4) * stride + (uint32_t)(x / 4) * 64;
        int i = (y % 4) * 4 + x % 4;
        tile[2 * i] = (uint8_t)c[3];
        tile[2 * i + 1] = (uint8_t)c[0];
        tile[32 + 2 * i] = (uint8_t)c[1];
        tile[32 + 2 * i + 1] = (uint8_t)c[2];
        return;
    }
    default: { /* 16 bpp: 4x4 */
        uint16_t v;
        if (fmt == 4)
            v = (uint16_t)((c[0] >> 3) << 11 | (c[1] >> 2) << 5 | (c[2] >> 3));
        else if (fmt == 5)
            v = c[3] >= 224 ? (uint16_t)(0x8000 | (c[0] >> 3) << 10 | (c[1] >> 3) << 5 | (c[2] >> 3))
                            : (uint16_t)((c[3] >> 5) << 12 | (c[0] >> 4) << 8 | (c[1] >> 4) << 4 | (c[2] >> 4));
        else if (fmt == 3)
            v = (uint16_t)(c[3] << 8 | r);
        else if (fmt == 11)
            v = (uint16_t)(c[0] << 8 | c[1]);
        else
            v = (uint16_t)(c[1] << 8 | c[2]);
        tile = base + (uint32_t)(y / 4) * stride + (uint32_t)(x / 4) * 32;
        int i = (y % 4) * 4 + x % 4;
        tile[2 * i] = (uint8_t)(v >> 8);
        tile[2 * i + 1] = (uint8_t)v;
        return;
    }
    }
}

void gx_encode_efb_copy(uint32_t cmd, int sx, int sy, int w, int h, GxEfbFetch fetch)
{
    int f = (int)((cmd >> 3) & 15);
    int fmt = (f >> 1) | ((f & 1) << 3);
    int intensity = (cmd >> 15) & 1, half = (cmd >> 9) & 1;
    int depth = (gx.bp[0x43] & 7) == 3;
    uint32_t dest = (gx.bp[0x4B] & 0xFFFFFF) << 5, stride = (gx.bp[0x4D] & 0x3FF) << 5;
    int ow = half ? w / 2 : w, oh = half ? h / 2 : h;
    if (dest >= 0x01800000u || ow <= 0 || oh <= 0)
        return;
    uint8_t *base = PPC_PTR(0x80000000u | dest);
    for (int y = 0; y < oh; y++)
        for (int x = 0; x < ow; x++) {
            int c[4];
            if (half) { /* box filter */
                int acc[4] = {0, 0, 0, 0}, t[4];
                for (int k = 0; k < 4; k++) {
                    fetch(sx + 2 * x + (k & 1), sy + 2 * y + (k >> 1), depth, t);
                    for (int i = 0; i < 4; i++)
                        acc[i] += t[i];
                }
                for (int i = 0; i < 4; i++)
                    c[i] = acc[i] / 4;
            } else {
                fetch(sx + x, sy + y, depth, c);
            }
            put_texel(base, stride, fmt, x, y, c, intensity && !depth);
        }
    int th = fmt == 0 ? 8 : 4;
    gx_texture_invalidate(dest, stride * (uint32_t)((oh + th - 1) / th));
}

/* ------------------------------------------------------------ cache */

typedef struct {
    uint32_t addr, size, img0, tlut, tlut_hash, hash;
    uint64_t checked;    /* frame it was last verified */
    uint64_t next_check; /* frame it is next due to be hashed */
    uint32_t backoff;    /* log2 of the interval between checks */
    uint32_t seen;       /* ppc_dcb_clock when last hashed */
    uint32_t *rgba;
    uint32_t shash;      /* fnv_sparse, for textures of SPARSE_MIN_BYTES or more */
    uint64_t next_full;  /* frame all of it is next due, not just the sample */
    int used;
    uint32_t version; /* bumped on every (re)decode, for GPU-side copies */
    uint32_t rw_seq;  /* the rewrite (gx_texture_note_rewrite) last decoded */
} Entry;

#define CACHE_SIZE GX_TEXTURE_SLOTS
#define WAYS 8 /* race demo evictions: 4-way 2,700, 8-way 20 */
static uint32_t next_version = 1;
static Entry cache[CACHE_SIZE];
static uint64_t frame_no = 1;

/* Change detection: one 32-bit word out of every 8 bytes (half the data; it was
 * every 4th byte, a quarter, read byte by byte, at twice the loop count). */
static uint32_t fnv(const uint8_t *p, uint32_t n)
{
    uint32_t h = 2166136261u;
    uint32_t i = 0;
    for (; i + 4 <= n; i += 8) {
        uint32_t w;
        if (!(i & 31))
            __builtin_prefetch(p + i + 256);
        memcpy(&w, p + i, 4);
        h = (h ^ w) * 16777619u;
    }
    for (; i < n; i++)
        h = (h ^ p[i]) * 16777619u;
    return h ^ n;
}

/* A sample. Frame-buffer sized textures are checked every frame they are drawn (never backed
 * off, below). When none of their pages was flushed since the last check, a word
 * every 256 bytes is enough to notice a new picture (the movie's converter rewrites
 * all of it); the full hash above still decides when pages were flushed, and
 * always with RRE_TEX_VERIFY. Smaller ones: see MAX_BACKOFF. */
static uint32_t fnv_sparse(const uint8_t *p, uint32_t n)
{
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i + 4 <= n; i += 256) {
        uint32_t w;
        __builtin_prefetch(p + i + 1024);
        memcpy(&w, p + i, 4);
        h = (h ^ w) * 16777619u;
    }
    return h ^ n;
}

void gx_texture_flush_cache(void) { ppc_dcb_clock = (uint32_t)++frame_no; gx_tex_gen++; }

/* Back-off: an unchanged texture is hashed again after 2, 4, then every 8 frames,
 * and at once when its pages were flushed or written by DMA. Hashing every
 * texture every frame was 13-26% of the Vita's GPU thread in races.
 * RRE_TEX_VERIFY first showed the movie's two 512x448 RGBA8 frame buffers
 * (009A4060, 00A84080) changing with no flush stamp: the movie's colour
 * converter (8025BCF0) writes them with no cache flush the port could see. It now
 * runs natively (hle_movie.c) and stamps what it writes. As a safety net,
 * textures of BACKOFF_MAX_BYTES or more (frame-buffer sized) are never backed off.
 *
 * A race draws with some 200 textures, 4 MB: every 8 frames still meant reading 300 to
 * 400 KB a picture, nearly all of it from main memory, and in a demo race that never
 * found a change (those come with a flush). So at the longest interval only the sample
 * is read, and all of the texture every FULL_EVERY frames. Textures first drawn in the
 * same picture came due in the same picture ever after: at the longest interval the
 * frames are now spread by cache slot. */
#define MAX_BACKOFF 3
#define FULL_EVERY 64u
#define SPARSE_MIN_BYTES 2048u
#define BACKOFF_MAX_BYTES (512u * 1024u)

/* the next frame after now that is slot's turn, one in every (a power of two) */
static uint64_t next_turn(uint64_t now, unsigned slot, uint32_t every)
{
    return now + every - ((uint32_t)now + slot * 5u) % every;
}

void gx_texture_invalidate(uint32_t addr, uint32_t size)
{
    gx_tex_gen++;
    for (int i = 0; i < CACHE_SIZE; i++)
        if (cache[i].used && cache[i].addr < addr + size && addr < cache[i].addr + cache[i].size)
            cache[i].checked = cache[i].next_check = cache[i].next_full = 0;
}

/* Guest cache flushes stamp their pages (DCB_MARK, ppc_runtime.h); the HLE'd
 * library calls do the same for their whole range. */
/* Writers of the rewrite, writing and hand-over records: the game's thread, and the
 * movie helper that finishes a background colour conversion. Readers (the GPU
 * thread) use the atomics. */
static pthread_mutex_t rec_mx = PTHREAD_MUTEX_INITIALIZER;

static void stamp(uint32_t addr, uint32_t size)
{
    uint32_t a = addr & 0x01FFFFFFu, end = a + size - 1;
    if (end > 0x01FFFFFFu)
        end = 0x01FFFFFFu;
    for (uint32_t p = a >> 12; p <= end >> 12; p++)
        ppc_dcb_page[p] = ppc_dcb_clock;
}

static void drop_rewrites(uint32_t addr, uint32_t size);
static void snap_drop(uint32_t addr, uint32_t size);
static void snap_publish(uint32_t addr, uint32_t size);

void gx_texture_note_flush(uint32_t addr, uint32_t size)
{
    if (!size)
        return;
    stamp(addr, size);
    pthread_mutex_lock(&rec_mx);
    drop_rewrites(addr & 0x01FFFFFFu, size); /* someone else wrote there: hash again */
    snap_drop(addr & 0x01FFFFFFu, size);
    pthread_mutex_unlock(&rec_mx);
}

/* Whole rewrites by native code (the movie's two frame buffers): the GPU thread
 * hashed all 900 KB of each new picture to find it changed, about a quarter of its
 * time in the movie on the Vita. A texture that covers a rewritten range exactly
 * takes a newer rewrite as changed; with no newer one, a sparse hash still guards
 * it (the same check frame-buffer sized textures had). Written by the game's
 * thread, read by the GPU thread: seq is published last. */
#define REWRITES 4
static struct {
    volatile uint32_t addr, size, seq;
} rewrites[REWRITES];
static uint32_t rewrite_seq;
static void end_writing(uint32_t addr, uint32_t size);

void gx_texture_note_rewrite(uint32_t addr, uint32_t size)
{
    if (!size)
        return;
    stamp(addr, size);
    addr &= 0x01FFFFFFu;
    pthread_mutex_lock(&rec_mx);
    int k = 0;
    for (int i = 0; i < REWRITES; i++) /* the same range, else the oldest */
        if (rewrites[i].addr == addr && rewrites[i].size == size) {
            k = i;
            break;
        } else if (rewrites[i].seq < rewrites[k].seq) {
            k = i;
        }
    __atomic_store_n(&rewrites[k].seq, 0, __ATOMIC_RELEASE); /* being changed */
    rewrites[k].addr = addr;
    rewrites[k].size = size;
    snap_publish(addr, size); /* before the record: a reader seeing it finds the picture */
    __atomic_store_n(&rewrites[k].seq, ++rewrite_seq, __ATOMIC_RELEASE);
    end_writing(addr, size);
    pthread_mutex_unlock(&rec_mx);
}

/* Ranges native code is rewriting now (note_rewrite_begin .. note_rewrite) */
static struct {
    volatile uint32_t addr, size, on;
    volatile uint32_t gen; /* bumped by every begin, before the first byte is written */
} writing[REWRITES];

static void rewrite_begin(uint32_t addr, uint32_t size);
void gx_texture_note_rewrite_begin(uint32_t addr, uint32_t size)
{
    pthread_mutex_lock(&rec_mx);
    rewrite_begin(addr, size);
    pthread_mutex_unlock(&rec_mx);
}

static void rewrite_begin(uint32_t addr, uint32_t size)
{
    addr &= 0x01FFFFFFu;
    int k = -1;
    for (int i = 0; i < REWRITES && k < 0; i++)
        if (writing[i].on && writing[i].addr == addr && writing[i].size == size)
            k = i;
    for (int i = 0; i < REWRITES && k < 0; i++)
        if (!writing[i].on)
            k = i;
    if (k < 0)
        return; /* all in use (not seen): no hold, as before */
    writing[k].addr = addr;
    writing[k].size = size;
    __atomic_store_n(&writing[k].on, 1, __ATOMIC_SEQ_CST);
    __atomic_fetch_add(&writing[k].gen, 1, __ATOMIC_SEQ_CST); /* a full barrier before the writes */
}

static void end_writing(uint32_t addr, uint32_t size)
{
    for (int i = 0; i < REWRITES; i++)
        if (writing[i].on && writing[i].addr == addr && writing[i].size == size)
            __atomic_store_n(&writing[i].on, 0, __ATOMIC_SEQ_CST);
}

static int being_written(uint32_t addr, uint32_t size)
{
    for (int i = 0; i < REWRITES; i++)
        if (__atomic_load_n(&writing[i].on, __ATOMIC_SEQ_CST) && writing[i].addr < addr + size &&
            addr < writing[i].addr + writing[i].size)
            return 1;
    return 0;
}

/* Hand-over of whole pictures: the movie's colour converter also writes each
 * picture as plain RGBA into a buffer of its own (gx_texture_snapshot_buffer) and
 * publishes it with its rewrite record. The GPU thread draws from a queue, so it
 * used to unpack the game's buffer while the converter was already writing the
 * next picture into it: lines across the movie, top and bottom from different
 * pictures. Throwing such decodes away (they were most of them) left the movie
 * blinking. Triple buffer per range: the writer fills `back`, publishing swaps it
 * with `mid` (marked fresh); the reader swaps a fresh `mid` with its `front`. */
#define SNAPS 4
#define SNAP_FRESH 4
typedef struct {
    volatile uint32_t addr, size; /* 0: slot unused or given up */
    int w, h;
    uint32_t *buf[3];
    int back, front; /* the writer's, the reader's */
    int mid;         /* index | SNAP_FRESH, swapped atomically */
    int pending;     /* writer: back filled, publish at the rewrite */
} Snap;
static Snap snaps[SNAPS];

static uint32_t *snapshot_buffer(uint32_t addr, uint32_t size, int w, int h);
uint32_t *gx_texture_snapshot_buffer(uint32_t addr, uint32_t size, int w, int h)
{
    pthread_mutex_lock(&rec_mx);
    uint32_t *b = snapshot_buffer(addr, size, w, h);
    pthread_mutex_unlock(&rec_mx);
    return b;
}

static uint32_t *snapshot_buffer(uint32_t addr, uint32_t size, int w, int h)
{
    addr &= 0x01FFFFFFu;
    Snap *f = NULL;
    for (int i = 0; i < SNAPS; i++) {
        Snap *sp = &snaps[i];
        if (sp->addr == addr && sp->size == size && sp->w == w && sp->h == h) {
            sp->pending = 1;
            return sp->buf[sp->back];
        }
        if (!sp->addr && !sp->buf[0] && !f)
            f = sp;
    }
    if (!f || (uint64_t)size != (uint64_t)w * (uint64_t)h * 4u)
        return NULL; /* every slot taken (two are used), or not RGBA8-sized: no hand-over */
    for (int k = 0; k < 3; k++)
        if (!(f->buf[k] = malloc(size))) {
            for (int q = 0; q < k; q++)
                free(f->buf[q]), f->buf[q] = NULL;
            return NULL;
        }
    f->w = w, f->h = h, f->size = size;
    f->back = 0, f->mid = 1, f->front = 2;
    f->pending = 1;
    __atomic_store_n(&f->addr, addr, __ATOMIC_RELEASE);
    return f->buf[f->back];
}

/* Writer: the picture in back is whole (called from gx_texture_note_rewrite) */
static void snap_publish(uint32_t addr, uint32_t size)
{
    for (int i = 0; i < SNAPS; i++) {
        Snap *sp = &snaps[i];
        if (sp->addr == addr && sp->size == size && sp->pending) {
            sp->pending = 0;
            /* RRE_SNAP_CHECK=1: compare with an unpack of the game's buffer, whole now */
            static int chk = -1;
            static unsigned checked, bad;
            if (chk < 0) {
                const char *v = getenv("RRE_SNAP_CHECK");
                chk = v && *v == '1';
            }
            if (chk) {
                uint32_t *t = malloc(size);
                if (t) {
                    decode(PPC_PTR(0x80000000u | addr), 6, sp->w, sp->h, 0, 0, t);
                    bad += memcmp(t, sp->buf[sp->back], size) != 0;
                    free(t);
                }
                if (++checked % 64 == 0)
                    rre_log("snap-check: %u pictures handed over, %u differ from the game's buffer\n", checked, bad);
            }
            int old = __atomic_exchange_n(&sp->mid, sp->back | SNAP_FRESH, __ATOMIC_ACQ_REL);
            sp->back = old & 3;
        }
    }
}

/* Someone else wrote over a range: give up its hand-over (the buffers stay, as the
 * reader may hold one; the slot is not reused) */
static void snap_drop(uint32_t addr, uint32_t size)
{
    for (int i = 0; i < SNAPS; i++)
        if (snaps[i].addr && snaps[i].addr < addr + size && addr < snaps[i].addr + snaps[i].size)
            __atomic_store_n(&snaps[i].addr, 0, __ATOMIC_RELEASE);
}

/* Reader: the hand-over for exactly this texture, if any */
static Snap *snap_of(uint32_t addr, uint32_t size, int w, int h)
{
    for (int i = 0; i < SNAPS; i++)
        if (__atomic_load_n(&snaps[i].addr, __ATOMIC_ACQUIRE) == addr && snaps[i].size == size &&
            snaps[i].w == w && snaps[i].h == h)
            return &snaps[i];
    return NULL;
}

/* One 4x4 RGBA8 tile (32 bytes of AR pairs, 32 of GB) into plain RGBA rows */
void gx_tile_rgba8_to_linear(const uint8_t *ar, const uint8_t *gb, uint32_t *out, int stride)
{
#ifdef __ARM_NEON
    uint8x16x2_t a = vld2q_u8(ar), g = vld2q_u8(gb);
    uint8x8x4_t lo = {{vget_low_u8(a.val[1]), vget_low_u8(g.val[0]), vget_low_u8(g.val[1]), vget_low_u8(a.val[0])}};
    uint8x8x4_t hi = {{vget_high_u8(a.val[1]), vget_high_u8(g.val[0]), vget_high_u8(g.val[1]),
                       vget_high_u8(a.val[0])}};
    uint8_t t[64];
    vst4_u8(t, lo);
    vst4_u8(t + 32, hi);
    for (int y = 0; y < 4; y++)
        vst1q_u8((uint8_t *)(out + (size_t)y * (size_t)stride), vld1q_u8(t + 16 * y));
#else
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
            out[(size_t)y * (size_t)stride + x] =
                rgba(ar[8 * y + 2 * x + 1], gb[8 * y + 2 * x], gb[8 * y + 2 * x + 1], ar[8 * y + 2 * x]);
#endif
}

static void drop_rewrites(uint32_t addr, uint32_t size)
{
    for (int i = 0; i < REWRITES; i++)
        if (__atomic_load_n(&rewrites[i].seq, __ATOMIC_ACQUIRE) && rewrites[i].addr < addr + size &&
            addr < rewrites[i].addr + rewrites[i].size)
            __atomic_store_n(&rewrites[i].seq, 0, __ATOMIC_RELEASE);
}

/* The newest rewrite of exactly [addr, addr + size), 0 if none */
static uint32_t rewrite_of(uint32_t addr, uint32_t size)
{
    for (int i = 0; i < REWRITES; i++) {
        uint32_t s = __atomic_load_n(&rewrites[i].seq, __ATOMIC_ACQUIRE);
        if (s && rewrites[i].addr == addr && rewrites[i].size == size)
            return s;
    }
    return 0;
}

/* Was any page of [addr, addr + size) flushed at or after `since`? */
static int flushed_since(uint32_t addr, uint32_t size, uint32_t since)
{
    for (uint32_t p = addr >> 12; p <= (addr + size - 1) >> 12; p++)
        if (ppc_dcb_page[p] >= since)
            return 1;
    return 0;
}
static int tex_verify = -1;

/* Hash of the palette at TMEM offset off, every byte (fnv() samples half, which
 * would skip palette entries). Remembered per offset until the next TLUT load. */
static uint32_t palette_hash(uint32_t off, uint32_t len)
{
    static uint32_t epoch[1024], hlen[1024], val[1024];
    unsigned i = (off >> 9) & 1023;
    if (tlut_slot[i].len == len && !(off & 511)) /* exactly what was loaded there */
        return tlut_slot[i].hash;
    if (len > sizeof tlut_mem - off)
        len = (uint32_t)sizeof tlut_mem - off;
    if (epoch[i] == gx_tlut_gen + 1 && hlen[i] == len)
        return val[i];
    uint32_t h = 2166136261u;
    const uint8_t *p = tlut_mem + off;
    for (uint32_t k = 0; k + 4 <= len; k += 4) {
        uint32_t w;
        memcpy(&w, p + k, 4);
        h = (h ^ w) * 16777619u;
    }
    h ^= len;
    h += !h; /* never 0, the key of non-CI textures */
    epoch[i] = gx_tlut_gen + 1, hlen[i] = len, val[i] = h;
    return h;
}

uint32_t gx_palette_of(int map)
{
    int r = map < 4 ? map : 0x20 + map - 4;
    uint32_t fmt = (gx.bp[0x88 + r] >> 20) & 15;
    if (fmt < 8 || fmt > 10)
        return 0;
    return palette_hash((gx.bp[0x98 + r] & 0x3FF) << 9, fmt == 8 ? 32 : fmt == 9 ? 512 : 4096);
}

int gx_texture_get(int map, GxTexture *out)
{
    out->movie = 0;
    int r = map < 4 ? map : 0x20 + map - 4;
    uint32_t mode0 = gx.bp[0x80 + r], img0 = gx.bp[0x88 + r], img3 = gx.bp[0x94 + r], tl = gx.bp[0x98 + r];
    int w = (int)(img0 & 0x3FF) + 1, h = (int)((img0 >> 10) & 0x3FF) + 1, fmt = (int)((img0 >> 20) & 15);
    uint32_t addr = (img3 & 0xFFFFFF) << 5;
    if (fmt == 7 || fmt == 11 || fmt == 12 || fmt == 13 || fmt == 15 || addr >= 0x01800000u)
        return 0;
    uint32_t size = gx_texture_bytes(fmt, w, h);
    if (addr + size > 0x01800000u)
        return 0;
    const uint8_t *src = PPC_PTR(0x80000000u | addr);
    int is_ci = fmt >= 8 && fmt <= 10;
    uint32_t tlut_off = (tl & 0x3FF) << 9, tlut_fmt = (tl >> 10) & 3;
    uint32_t key_tlut = is_ci ? tl : 0;
    /* The palette's contents are part of the key: races draw one CI texture with
     * several palettes in a frame (the old code showed the first one for all of
     * them, and rechecked every CI texture after every TLUT load). */
    uint32_t ph = is_ci ? palette_hash(tlut_off, fmt == 8 ? 32 : fmt == 9 ? 512 : 4096) : 0;

    /* WAYS-way set associative: a set of WAYS slots per hash, least recently checked evicted */
    if (tex_verify < 0) {
        const char *v = getenv("RRE_TEX_VERIFY");
        tex_verify = v && *v == '1';
    }

    /* Mixed so every key bit reaches the low bits: the old (addr >> 5) ^ img0 * K
     * kept only address bits 5-11 (mostly zero, textures are aligned) and the low
     * bits of img0, so textures piled into a few sets and evicted each other
     * (about five re-decodes a frame in a race). */
    uint32_t hk = (addr >> 5) * 0x9E3779B1u ^ img0 * 0x85EBCA77u ^ key_tlut * 0xC2B2AE3Du ^ ph * 0x27D4EB2Fu;
    hk ^= hk >> 15;
    hk *= 0x2C1B3C6Du;
    hk ^= hk >> 13;
    unsigned set = hk % (CACHE_SIZE / WAYS), slot = set * WAYS;
    Entry *e = NULL;
    for (unsigned i = set * WAYS; i < set * WAYS + WAYS && !e; i++)
        if (cache[i].used && cache[i].addr == addr && cache[i].img0 == img0 && cache[i].tlut == key_tlut &&
            cache[i].tlut_hash == ph)
            e = &cache[i], slot = i;
    if (!e) {
        for (unsigned i = set * WAYS; i < set * WAYS + WAYS; i++) { /* a free way, else the stalest */
            if (!cache[i].used) {
                slot = i;
                break;
            }
            if (cache[i].checked < cache[slot].checked)
                slot = i;
        }
        e = &cache[slot];
        if (e->used)
            gx_stats.tex_evictions++;
        gx_tex_gen++;
        e->used = 0;
    }
    int big = size >= BACKOFF_MAX_BYTES;
    uint32_t rw = big && !tex_verify ? rewrite_of(addr, size) : 0;
    Snap *sp = big && !tex_verify ? snap_of(addr, size, w, h) : NULL;
    out->movie = sp != NULL;
    if (e->used && sp) {
        /* the converter hands over each whole picture: never read the buffer it may
         * be writing the next one into */
        int m = __atomic_load_n(&sp->mid, __ATOMIC_ACQUIRE);
        if (m & SNAP_FRESH) {
            int old = __atomic_exchange_n(&sp->mid, sp->front, __ATOMIC_ACQ_REL);
            sp->front = old & 3;
            gx_stats.tex_checks++;
            gx_stats.tex_rewrites++;
            GxpMark mk = gxp_begin(GXP_TDECODE);
            memcpy(e->rgba, sp->buf[sp->front], sizeof(uint32_t) * (size_t)w * (size_t)h);
            gxp_end(GXP_TDECODE, mk);
            gx_tex_gen++;
            e->version = next_version++;
            e->hash = 0; /* not known: should the hand-over stop, a full hash finds it changed */
            e->shash = 0;
        }
        e->rw_seq = rw;
        e->checked = frame_no;
        e->next_check = frame_no + 1;
        e->seen = ppc_dcb_clock;
    } else if (e->used && big && !tex_verify && being_written(addr, size)) {
        /* half new, half old in memory: keep showing the last whole picture */
    } else if (e->used && rw && rw != e->rw_seq) {
        /* rewritten whole since it was decoded: new, no hash needed */
        gx_stats.tex_checks++;
        gx_stats.tex_rewrites++;
        GxpMark m = gxp_begin(GXP_TDECODE);
        decode(src, fmt, w, h, (int)tlut_fmt, tlut_off, e->rgba);
        gxp_end(GXP_TDECODE, m);
        gx_tex_gen++;
        e->version = next_version++;
        e->rw_seq = rw;
        e->hash = 0; /* not known: a full hash, if one is ever needed, finds it changed */
        e->shash = fnv_sparse(src, size);
        e->backoff = 0;
        e->next_check = frame_no + 1;
        e->seen = ppc_dcb_clock;
        e->checked = frame_no;
    } else if (e->used) {
        /* the rewrite record stands for the flushes it stamped; the sparse hash still checks */
        int flushed = e->checked != frame_no && !rw && flushed_since(addr, size, e->seen);
        int due = frame_no >= e->next_check || flushed;
        if (e->checked != frame_no && (due || tex_verify)) {
            gx_stats.tex_checks++;
            uint32_t hs;
            int changed, sampled = !flushed && !tex_verify && size >= SPARSE_MIN_BYTES &&
                                   (big || (e->backoff == MAX_BACKOFF && frame_no < e->next_full));
            if (sampled) {
                uint32_t ss = fnv_sparse(src, size);
                hs = ss == e->shash ? e->hash : fnv(src, size);
            } else {
                hs = fnv(src, size);
            }
            changed = hs != e->hash;
            if (changed) {
                gx_stats.tex_rewrites++;
                if (tex_verify && !flushed) {
                    gx_stats.tex_missed++;
                    uint32_t newest = 0;
                    for (uint32_t p = addr >> 12; p <= (addr + size - 1) >> 12; p++)
                        newest = ppc_dcb_page[p] > newest ? ppc_dcb_page[p] : newest;
                    rre_log("tex verify: %08X fmt %d %dx%d changed without a flush (frame %llu, interval %u, "
                            "last checked at clock %u, newest page stamp %u)\n",
                            (unsigned)addr, fmt, w, h, (unsigned long long)frame_no, 1u << e->backoff,
                            (unsigned)e->seen, (unsigned)newest);
                }
                GxpMark m = gxp_begin(GXP_TDECODE);
                decode(src, fmt, w, h, (int)tlut_fmt, tlut_off, e->rgba);
                gxp_end(GXP_TDECODE, m);
                gx_tex_gen++;
                e->hash = hs;
                e->version = next_version++;
                e->backoff = 0;
            } else if (due && e->backoff < MAX_BACKOFF && !big) {
                e->backoff++;
            }
            if (due || changed)
                e->next_check = e->backoff == MAX_BACKOFF ? next_turn(frame_no, slot, 1u << MAX_BACKOFF)
                                                          : frame_no + (1u << e->backoff);
            if (!sampled || changed) {
                e->next_full = next_turn(frame_no, slot, FULL_EVERY);
                if (size >= SPARSE_MIN_BYTES)
                    e->shash = fnv_sparse(src, size);
            }
            e->seen = ppc_dcb_clock;
            e->checked = frame_no;
        }
    } else {
        free(e->rgba);
        e->rgba = malloc(sizeof(uint32_t) * (size_t)w * (size_t)h);
        GxpMark m = gxp_begin(GXP_TDECODE);
        decode(src, fmt, w, h, (int)tlut_fmt, tlut_off, e->rgba);
        gxp_end(GXP_TDECODE, m);
        gx_tex_gen++;
        e->addr = addr;
        e->size = size;
        e->img0 = img0;
        e->tlut = key_tlut;
        e->hash = fnv(src, size);
        e->shash = size >= SPARSE_MIN_BYTES ? fnv_sparse(src, size) : 0;
        e->next_full = 0;
        e->tlut_hash = ph;
        e->checked = frame_no;
        e->next_check = frame_no + 1;
        e->backoff = 0;
        e->seen = ppc_dcb_clock;
        e->used = 1;
        e->version = next_version++;
        e->rw_seq = rw;
    }
    out->id = (int)slot;
    out->version = e->version;
    out->rgba = e->rgba;
    out->w = w;
    out->h = h;
    out->wrap_s = (int)(mode0 & 3);
    out->wrap_t = (int)((mode0 >> 2) & 3);
    out->linear = (int)((mode0 >> 4) & 1);
    /* SETMODE0 min filter (bits 5-7), the hardware's numbering: 0 near, 4 linear,
     * 1 near-mip-near, 5 lin-mip-near, 2 near-mip-lin, 6 lin-mip-lin; SETMODE1 (0x84)
     * bits 8-15: the largest LOD (1/16 steps), 0 = level 0 only */
    {
        static const uint8_t mip_of[8] = {0, 1, 3, 0, 0, 2, 4, 0}; /* GxTexture.mip */
        int minf = (int)((mode0 >> 5) & 7), maxlod = (int)((gx.bp[0x84 + r] >> 8) & 0xFF);
        out->mip = maxlod ? mip_of[minf] : 0;
    }
    return 1;
}
