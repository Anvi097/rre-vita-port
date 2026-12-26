/*
 * GX (GameCube GPU) emulation: command FIFO -> state -> transformed vertices ->
 * software rasterizer into an emulated embedded framebuffer (EFB).
 *
 *   gx_fifo.c     gather-pipe capture, command decoding, CP/XF/BP state, vertex loading
 *   gx_xform.c    vertex transform, lighting, texture coordinate generation
 *   gx_texture.c  GameCube texture formats -> RGBA8, TLUTs, texture cache
 *   gx_raster.c   clipping, triangle setup, TEV combiner, alpha/depth test, blending,
 *                 EFB copies (to the display and to textures)
 *
 * Register layouts follow the hardware (see docs/09-renderer.md); names are
 * from the Dolphin SDK and Dolphin emulator conventions.
 */
#ifndef RRE_GX_H
#define RRE_GX_H

#include <stdint.h>
#include <string.h>

#define EFB_W 640
#define EFB_H 528

/* A transformed vertex. The OpenGL renderer uses cb (the colours as it sends them)
 * and the texture coordinates it draws with; color (floats) is only filled when
 * gx_transform_draw's caller needs it (the software renderer). */
typedef struct {
    float   pos[4];      /* clip space; not filled while gx_xf_gpu_pos is set */
    float   color[2][4]; /* channels 0/1, RGBA 0..255 */
    float   tex[8][3];   /* s, t, q */
    uint8_t cb[2][4];    /* color as bytes: truncated, clamped to 0..255 */
    float   opos[3];     /* the position as loaded (object space) */
    int     pnmtx;       /* its position matrix (XF address / 4) */
} GxVert;

/* Set by the command parser for a draw whose positions the OpenGL renderer's
 * vertex shader transforms (gx_gl_gpu_positions): gx_transform_draw then leaves
 * pos alone and the renderer sends opos with a matrix of its own. */
extern int gx_xf_gpu_pos;
/* 1 if a draw of primitive prim (GX code) with the current state would have its
 * positions transformed on the GPU */
int gx_gl_gpu_positions(int prim);
/* Position matrix pnmtx, the projection and the GX-to-GL clip mapping (map: ax,
 * bx, ay, by, az, bz) as one 4x4 matrix, rows first: GL clip = out * (pos, 1) */
void gx_xform_clip_matrix(int pnmtx, const float map[6], float out[16]);
/* For the vertex cache (gx_fifo.c): adds to *h everything in XF memory that the
 * colours and first ntex texture coordinates of a draw depend on, mtx being its
 * default matrix indices. 0 if they depend on more than the vertex's own colours
 * and texture coordinates (lighting, reflections): not cached. */
int gx_xform_static_hash(uint64_t *h, const int mtx[9], int ntex);
static inline uint64_t gx_hash_word(uint64_t h, uint32_t w)
{
    h = (h ^ w) * 1099511628211ull;
    return h ^ h >> 32;
}

typedef struct {
    uint32_t cp[256];
    uint32_t bp[256];
    uint32_t xf[0x1058]; /* XF memory and registers, raw 32-bit words */
    /* BP 0xE0-0xE7 hold either a TEV color register or a konst color, by bit 23 */
    int16_t  tevreg[4][4]; /* PREV, C0, C1, C2 as RGBA, signed 11-bit */
    int16_t  konst[4][4];  /* K0-K3 as RGBA */
} GxState;

extern GxState gx;

/* Change counters, for per-draw work that only needs redoing when its inputs change:
 * gx_cp_gen counts CP register writes, gx_tex_gen
 * anything that can change what a texture register set resolves to (a new frame,
 * a decode, an eviction, an invalidation, a new GPU copy),
 * gx_xf_reg_gen changes to XF registers (0x1000 on; not matrix or light memory). */
extern uint32_t gx_cp_gen, gx_tex_gen, gx_xf_reg_gen;
/* A signature of the BP registers a draw's state is made from (gx_fifo.c): the same
 * values give the same signature, whatever was written in between. */
extern uint64_t gx_bp_sig;
/* Counts TLUT loads that changed something; a hash of the palette texture map map uses
 * (0 if its format has none), which such a load can change (gx_texture.c) */
extern uint32_t gx_tlut_gen;
uint32_t gx_palette_of(int map);
extern uint32_t gx_xf_light_gen; /* changes to light memory (XF 0x600-0x67F) */

/* Display output: the last frame copied to the external framebuffer. */
typedef struct {
    uint32_t *rgba; /* EFB_W x EFB_H, R in the low byte */
    int       w, h;
    uint64_t  count; /* copies so far */
} GxDisplay;
extern GxDisplay gx_display;

typedef struct {
    uint64_t cmds, draws, verts, tris, unknown_cmds, xfb_copies, tex_copies, pixels;
    uint64_t draws_gl, shaders, shader_failures, tex_uploads; /* GL renderer */
    uint64_t states;     /* draw states made (gx_gl.c: StateMemo) */
    uint64_t gl_batches; /* GL draw calls the draws were merged into */
    uint64_t vc_verts, vc_builds, vc_stale; /* vertex cache: vertices drawn from it, runs stored, found changed */
    uint64_t vc_kept, vc_sent; /* of vc_verts: worked out afresh from kept arrays; what all of them came to without repeats */
    uint64_t gpu_copies, gpu_copy_hits;                       /* EFB copies kept on the GPU, uses of them */
    /* lookups at an address that had a GPU copy which was not found there (marker
     * gone, or sampled in another format), and the last such address */
    uint64_t gpu_copies_unused; /* replaced before anything was drawn with them */
    uint64_t gpu_copy_missed;
    uint32_t gpu_copy_missed_addr;
    uint64_t tex_evictions, tex_rewrites; /* re-decodes: cache slot reused / texture memory changed */
    uint64_t tex_checks, tex_missed;      /* texture hashes; changes found only by RRE_TEX_VERIFY */
} GxStats;

/* What the GPU thread is doing right now, and since when (timebase), for the hang
 * watchdog: */
/* GPU-thread time by kind of work, in timebase ticks (for the Vita status line):
 * vertex loading + transform, texture lookup/decode/upload, the rest of a GL draw
 * (state, shader, uniforms, the draw call), EFB copies, presenting. */
/* TDECODE (tiled -> RGBA) and TUPLOAD (glTexImage2D) are within TEX, so TEX minus
 * both is lookup and change detection (hashing). VLOAD (reading vertices from
 * guest memory) is within VERTS, the rest of which is the transform; FLUSH (the GL
 * calls drawing a batch) and EMIT (packing vertices and indices into the batch)
 * are within DRAW, the rest of which is per-draw setup. PARSE is command decoding
 * outside all of these (on the PC it adds up the whole of gx_process, inclusive). */
enum { GXP_VERTS, GXP_TEX, GXP_DRAW, GXP_COPY, GXP_PRESENT, GXP_TDECODE, GXP_TUPLOAD, GXP_VLOAD, GXP_FLUSH,
       GXP_EMIT, GXP_PARSE, GXP_N };
extern uint64_t gx_prof[GXP_N];
/* The kind of work going on now (-1: none). On the Vita reading the clock is a
 * kernel call and there are thousands of draws a frame, so there gx_prof counts
 * samples of gx_phase taken by the profiler thread (prof_vita.c); elsewhere it
 * adds up timebase ticks. Phases nest: TEX within DRAW, PRESENT within COPY. */
extern volatile int8_t gx_phase;
uint64_t ppc_timebase(void);
typedef struct { uint64_t t; int8_t prev; } GxpMark;
static inline GxpMark gxp_begin(int p)
{
    GxpMark m;
    m.prev = gx_phase;
    gx_phase = (int8_t)p;
#ifdef __vita__
    m.t = 0;
#else
    m.t = ppc_timebase();
#endif
    return m;
}
static inline void gxp_end(int p, GxpMark m)
{
#ifdef __vita__
    (void)p;
#else
    gx_prof[p] += ppc_timebase() - m.t;
#endif
    gx_phase = m.prev;
}

enum { GX_STAGE_WAIT, GX_STAGE_DECODE, GX_STAGE_COMPILE, GX_STAGE_READBACK, GX_STAGE_PRESENT, GX_STAGE_UPLOAD };
extern volatile int gx_stage;
extern volatile uint64_t gx_stage_since;
void gx_set_stage(int stage); /* returns nothing; records the time */
extern GxStats gx_stats;

/* What is being drawn to: the EFB (which a picture's texture copies split into
 * parts), a texture copy, the kept picture, the screen */
enum { GX_SCENE_EFB, GX_SCENE_EFB_LAST = 4, GX_SCENE_COPY, GX_SCENE_KEEP, GX_SCENE_SCREEN, GX_SCENE_N };
extern int gx_scene;

/* gx_fifo.c */
void gx_init(void);
void gx_fifo_write(uint32_t v, int size);
void gx_fifo_write_bytes(const uint8_t *p, size_t n); /* bytes arriving at the gather pipe */
void gx_process(void);                    /* run every complete command buffered so far */
/* XF memory word as a float. Inline: the vertex transform reads 50-150 of these per
 * vertex, and as a call into another file it was a large share of the Vita's GPU
 * thread time. */
static inline float gx_xf_float(uint32_t addr)
{
    float f;
    uint32_t v = addr < 0x1058 ? gx.xf[addr] : 0;
    memcpy(&f, &v, 4);
    return f;
}

/* gx_xform.c: one loaded vertex (pre-transform) -> GxVert */
typedef struct {
    int   pnmtx;       /* position/normal matrix index */
    int   texmtx[8];
    float pos[3];
    float nrm[3][3];   /* normal, binormal, tangent */
    int   has_nrm;
    uint8_t color[2][4];
    int   has_color[2];
    float tex[8][2];
} GxRawVert;
/* Transform n vertices. Fills pos, cb and tex[0..ntex) (ntex: the texture
 * coordinates the renderer reads; at least the XF's own count is filled), and
 * color too when float_color is set or a texgen needs it. */
void gx_transform_draw(const GxRawVert *in, GxVert *out, int n, int ntex, int float_color);
/*
 * A run of vertices straight from the game's arrays into the batch (gx_xform.c), four
 * at a time: for formats of indexed floats, one matrix for the whole run, positions
 * transformed on the GPU.
 */
typedef struct {
    const uint8_t *base; /* the array, NULL if the vertex has no such attribute */
    uint32_t stride;
    uint8_t off, wide;   /* its index in the vertex, 16 bits if wide */
} GxVecArray;
typedef struct {
    GxVecArray a[12];             /* position, normal, 2 colours, 8 texture coordinates */
    const int *mtx;               /* matrix indices: position, then the 8 texture coordinates */
    int ntex;
} GxVecIn;
/* One light and one lit channel, worked out for a whole draw (gx_xform.c) */
typedef struct {
    float L[3], H[3], a[3], k[3], col[4], col_max; /* direction, half-angle, attenuation, colour */
} GxLight;
typedef struct {
    int fast, n, dif_fn, amb_vtx, mat_vtx;
    float amb[4], mat[4], amb_max;
    GxLight l[8];
} GxLitChan;
/* All that gx_vec_run and gx_vec_run_kept read besides the vertices: a copy, so that they
 * can run on another thread, later */
typedef struct {
    GxVecIn in; /* its mtx isn't read */
    struct {
        int normal, norm;       /* source: the raw normal, else tex; normalised in between */
        int attr;               /* 4..11, or -1: no such attribute, 0 0 */
        float m[12], post[12];  /* post: only with norm */
        int three;              /* m has a third row (else 1) */
        int one;                /* third source component is 1 */
    } tg[8];
    int lit[2], need_nrm, nchan, mode[2][2];
    uint32_t matw[2];
    float nm[9];
    GxLitChan lc[2]; /* where lit */
} GxVecState;
/* 1 if gx_vec_run can do vertices like these with the current XF state (which it copies
 * here) */
int gx_vec_setup(const GxVecIn *in, GxVecState *st);
/* n packed vertices (gx_gl.c: 28 bytes and 12 per texture coordinate) at d, from the
 * vertices at vp; entry: the word at GX_PACKED_ENTRY */
void gx_vec_run(const GxVecState *vs, const uint8_t *const *vp, int n, uint8_t *d, uint32_t entry);
/* The same from a copy of what it reads: gx_vec_keep writes it to o (gx_vec_keep_size
 * bytes), gx_vec_run_kept gives the bytes gx_vec_run would. in as for gx_vec_setup. */
size_t gx_vec_keep_size(const GxVecIn *in, int n);
void gx_vec_keep(const GxVecIn *in, const uint8_t *const *vp, int n, uint8_t *o);
void gx_vec_run_kept(const GxVecState *vs, const uint8_t *kept, int n, uint8_t *d, uint32_t entry);
/* Room in the batch for nv vertices and ni indices (idx, from 0), as gx_gl_reserve_strips */
uint8_t *gx_gl_reserve_indexed(int ni, int nv, int slot, uint32_t *entry, uint16_t **ix, int *base);

/* Vertices filled in by another core (gx_jobs.c) */
enum { GX_JOB_KEPT, GX_JOB_PACKED, GX_JOB_COPY };
typedef struct {
    int kind;
    int nv, ni, stride, base;
    const uint8_t *src;  /* kept or packed vertices; a batch's */
    const uint16_t *idx; /* indices from 0; a batch's */
    uint8_t *d;          /* where they go */
    uint16_t *ix;
    uint32_t entry;      /* KEPT: the word at GX_PACKED_ENTRY; PACKED with one_slot: the byte there */
    int one_slot;
    uint8_t entries[64]; /* PACKED otherwise: by matrix slot */
    uint32_t first;      /* COPY: the batch's first job; its others are finished first */
    size_t bytes;        /* COPY: of vertices */
    uint8_t *ref;        /* RRE_JOB_CHECK */
    GxVecState vec;      /* KEPT */
} GxJob;
typedef struct {
    uint64_t helped, own;           /* jobs by the helper; by the GPU thread, waiting */
    uint64_t own_ticks, wait_ticks; /* the GPU thread's time doing them; just waiting */
    uint64_t own_blocked;           /* of own_ticks: a copy waiting for the helper's jobs */
    uint64_t why[3];                /* own_ticks + wait_ticks by GX_WAIT_* */
    uint64_t jobs[3], ticks[3];     /* the helper's by GX_JOB_*, without the interrupted ones' time */
    uint64_t cut, cut_ticks;        /* the interrupted ones */
    uint64_t redone, leave_ticks;   /* the helper's done again by the GPU thread; its wait for the helper to leave one */
    uint64_t blocked, sleeps;       /* the helper's copies waiting for a job of the GPU thread's */
} GxJobStats;
enum { GX_WAIT_ALL, GX_WAIT_FULL, GX_WAIT_ROOM }; /* the scene's end or a draw by GL; the ring; the batches' pieces */
extern GxJobStats gx_job_stats;
extern int gx_jobs_on; /* the host may set 0 before rre_gx_init */
/* GPU thread only: a job to fill in (NULL: no helper), then to add; its sources must stay
 * as they are until it is finished */
GxJob *gx_job_new(int kind);
void gx_job_add(GxJob *j);
uint32_t gx_jobs_added(void);       /* so far */
void gx_jobs_wait(uint32_t until, int why); /* until that many are finished; GX_WAIT_* */
void gx_jobs_drain(void);           /* until all are */
void gx_jobs_settle(void);          /* ...and their memory can be reused */
void gx_jobs_verify(uint32_t first); /* RRE_JOB_CHECK */
/* Room for a run of strips (each of 3 vertices or more, all with matrix slot slot) in
 * the batch, its indices written: where the nv vertices go, and *entry for them */
uint8_t *gx_gl_reserve_strips(const int *counts, int nseg, int nv, int slot, uint32_t *entry);
/* The previous, general version (fills everything): RRE_XF_CHECK=1 compares. */
void gx_transform_ref(const GxRawVert *in, GxVert *out);

/* gx_texture.c */
typedef struct {
    const uint32_t *rgba; /* decoded level 0, R in the low byte */
    int w, h;
    int wrap_s, wrap_t, linear;
    int mip;              /* minification with mip levels: 0 none, else 1 + the filter
                           * (texel/level: 0 near/near, 1 lin/near, 2 near/lin, 3 lin/lin) */
    int id;               /* cache slot */
    uint32_t version;     /* changes whenever the slot's pixels change */
    int movie;            /* a picture of a movie (handed over whole by its colour converter) */
} GxTexture;
#define GX_TEXTURE_SLOTS 1024
int  gx_texture_get(int map, GxTexture *out); /* 0 if the texture can't be decoded */
void gx_texture_flush_cache(void);             /* new frame: re-verify cached textures */
void gx_texture_note_flush(uint32_t addr, uint32_t size); /* guest data-cache flush (any thread) */
/* Native code just rewrote all of [addr, addr + size) (the movie's colour
 * converter, a whole picture): a texture exactly there is new without hashing it.
 * Also stamps the pages as note_flush does. Any thread. */
void gx_texture_note_rewrite(uint32_t addr, uint32_t size);
/* ... and is about to: until note_rewrite, a texture there keeps its last decode */
void gx_texture_note_rewrite_begin(uint32_t addr, uint32_t size);
/* Writer of a whole RGBA8 picture at [addr, addr + size), w x h: a buffer to fill
 * with the same picture as plain RGBA (R in the low byte, rows of w), handed to
 * the texture cache by the next gx_texture_note_rewrite of that range. NULL: none
 * (then the cache unpacks the game's buffer as before). Game thread only. */
uint32_t *gx_texture_snapshot_buffer(uint32_t addr, uint32_t size, int w, int h);
/* One 4x4 RGBA8 tile (32 bytes of AR pairs, then 32 of GB) into rows of stride texels */
void gx_tile_rgba8_to_linear(const uint8_t *ar, const uint8_t *gb, uint32_t *out, int stride);
void gx_texture_invalidate(uint32_t addr, uint32_t size);
uint32_t gx_texture_bytes(int fmt, int w, int h);
void gx_tmem_load_tlut(uint32_t src, uint32_t tmem_addr, uint32_t bytes);
/* EFB copy to a texture in RAM (BP 0x49-0x4D, command bits from BP 0x52): encode
 * w x h EFB pixels from (sx, sy), read through fetch (RGBA or, for depth, z bytes). */
typedef void (*GxEfbFetch)(int x, int y, int depth, int out[4]);
void gx_encode_efb_copy(uint32_t cmd, int sx, int sy, int w, int h, GxEfbFetch fetch);

/* Renderers: the software reference (gx_raster.c) and OpenGL (gx_gl.c). */
enum { GX_RENDERER_SW, GX_RENDERER_GL };
extern int gx_renderer; /* set by the host before rre_gx_init */

void gx_sw_init(void);
void gx_sw_draw(int prim, GxVert *v, int n);
void gx_sw_efb_copy(uint32_t cmd);

/* File that remembers the shaders used, so the next start can prepare them all
 * (gx_gl.c). The host sets it before rre_gx_init; NULL: off. */
extern const char *gx_gl_shader_list;
/* Drawing resolution, 1-4 times the game's (gx_gl.c). The host sets it before rre_gx_init. */
extern const char *gx_gl_filter; /* screen filter: "crt" or none (gx_gl.c) */
extern volatile int gx_gl_filter_mode; /* 0 none, 1 smooth, 2 crt, 3 both; may change while running */
int gx_gl_draw_boot(int sw, int sh); /* the start-up picture on the display; 0 if none */
int gx_gl_next_filter(void);           /* the next mode, now in use; returns it */
const char *gx_gl_filter_name(int mode);
extern float gx_gl_scale; /* drawing resolution, 1 to 4 in quarter steps (gx_gl.c) */
/* Mip levels for textures the game samples with them (gx_gl.c): made from the
 * uploaded picture by the GL. The host sets it before rre_gx_init. */
extern int gx_gl_movie_smooth; /* movie pictures smoothed (gx_gl.c: movie_texture); set before rre_gx_init */
extern int gx_gl_mipmaps;
/* Batches drawn without vitaGL (vita/draw_vita.c; the Vita only) */
struct RreDirect;
typedef struct {
    const void *program; /* gx_gl.c's */
    int nstages;
    const unsigned int *tex; /* GL names by texture map */
    uint32_t blend;          /* blending and colour mask, what the pixel program is made for */
    const float *pal;        /* npal matrices of 16 */
    int npal;
    const uint8_t *verts;
    uint32_t stride;
    int nv;
    const uint16_t *idx;
    int ni;
    int in_place;       /* verts and idx are the chip's memory (rre_batch_memory) */
    uint32_t first_job; /* the batch's vertices are finished by jobs from this one on (gx_jobs.c) */
} RreDirectDraw;
/* vita/chip_vita.c: memory the chip can read, or NULL; the number of the scene being made;
 * whether the chip has read that scene's vertices: 1, 0 not yet, -1 it hasn't been given them */
void *rre_batch_memory(size_t bytes);
unsigned rre_batch_scene(void);
int rre_batch_read(unsigned scene);
extern int rre_direct_off; /* set before rre_gx_init: every draw through vitaGL */
void rre_direct_bound(unsigned name);
int rre_direct_knows(unsigned name);
void rre_direct_free(struct RreDirect *d);
void rre_direct_uniforms(struct RreDirect *d);
void rre_direct_see(void);
void rre_direct_learn(struct RreDirect **d, const RreDirectDraw *a);
int rre_direct_ready(const struct RreDirect *d, const RreDirectDraw *a);
void rre_direct_draw(struct RreDirect *d, const RreDirectDraw *a);
void rre_direct_status(void);
void gx_gl_direct_uniforms(const RreDirectDraw *a, float fr[8][4], float fk[16][4], float fa[4], float ts[8][4]);

extern int gx_gl_exact_tev; /* set before rre_gx_init: no short shaders (gx_gl.c) */
/* Picture dumps (gx_gl.c): a path prefix, or NULL. The host sets it before rre_gx_init. */
extern const char *gx_gl_dump_prefix;
int  gx_gl_init(void); /* needs a current GL context; 0 on failure */
void gx_gl_draw(int prim, GxVert *v, int n);
/* nseg triangle strips back to back in v (counts[i] vertices each), drawn with one
 * state: what nseg gx_gl_draw(3, ...) calls in a row would draw */
void gx_gl_draw_strips(GxVert *v, const int *counts, int nseg);
/* The vertices and indices the last draw packed into the batch (gx_fifo.c's vertex
 * cache keeps them). base: subtracted from an index, its vertex in v. Each vertex
 * has its matrix slot at GX_PACKED_SLOT; nv is 0 if the last draw packed nothing
 * that can be kept. Valid until the next draw. */
typedef struct {
    const uint8_t *v;
    const uint16_t *idx;
    int nv, ni, base, stride;
} GxPacked;
#define GX_PACKED_ENTRY 24
#define GX_PACKED_SLOT  25
extern GxPacked gx_gl_packed;
/* Draw nv packed vertices with the current state: ni indices from 0, slots the
 * matrix slots they use (a bit each), slot the one slot they all use or -1. */
void gx_gl_draw_packed(const uint8_t *v, int nv, const uint16_t *idx, int ni, uint64_t slots, int slot);
void gx_gl_efb_copy(uint32_t cmd);
/* Draw the last display copy into the default framebuffer (window / screen) of
 * w x h pixels, scaled to fit at 4:3 with black bars. */
void gx_gl_present(int w, int h);
/* show a display copy still waiting to be shown (GPU thread, when idle) */
void gx_gl_present_flush(void);
/* Ask for the next display copies to be read back into gx_display.rgba. */
extern volatile int gx_gl_readback;

/* dispatch (gx_fifo.c) */
void gx_draw(int prim, GxVert *v, int n);
void gx_efb_copy(uint32_t cmd);

/* Host hook, called on the GPU thread: a new frame reached the display. With the
 * software renderer gx_display holds it; with GL, call gx_gl_present to show it. */
void rre_gx_present(void);

#endif
