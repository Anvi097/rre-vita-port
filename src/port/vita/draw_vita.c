/*
 * Race batches handed straight to the graphics chip.
 *
 * For every draw vitaGL looks for the highest index, copies the vertices and the
 * indices, makes the vertex layout again to look it up, sets each texture's modes and
 * copies both shaders' whole uniform buffers, 2 KB of matrices of which 97% of a
 * race's batches use two (run95: 10 of the GPU thread's 42 ms a picture for 250 draws).
 * Here the batch's vertices, indices and used matrices are copied and the draw is made.
 *
 * vitaGL still makes the shaders, textures, surfaces and scenes, and keeps the state
 * that is set in the chip at once (depth, culling, scissor). What its own draws hand to
 * sceGxm is seen by the wrappers below (the linker's --wrap, CMakeLists.txt). The first
 * batch of each program and blending is drawn by vitaGL and everything it set compared
 * with what would be set here; only if all of it is the same are the next ones drawn
 * here. One batch in CHECK_EVERY goes through vitaGL and is compared again. Anything
 * unexpected leaves that program to vitaGL and is logged. ux0:data/rre/vitagl_draws.txt
 * (any contents) turns all this off.
 *
 * GPU thread only.
 */
#include <psp2/gxm.h>
#include <stdlib.h>
#include <string.h>
#include <vitaGL.h>

#include "../hle.h"
#include "../gx/gx.h"
#include "vita_host.h"

/* vitaGL's own (shared.h; not in its public header) */
extern SceGxmContext *gxm_context;
extern uint32_t vgl_framecount;
extern GLboolean dirty_shader_vert_unifs, dirty_shader_frag_unifs;
void scene_reset(void);
uint8_t *vgl_reserve_data_pool(uint32_t size);
void *vglReserveUniformCircularPoolBuffer(uint32_t size);
void vglSetUniformData(void *to, SceGxmParameterType to_type, unsigned offset, unsigned rows, unsigned columns,
                       const void *from, SceGxmParameterType from_type);
/* a texture's last frame in use is kept this many words before its SceGxmTexture; checked
 * in learn(). vitaGL frees or replaces a texture's memory only when no frame uses it. */
#define TEX_LAST_FRAME(t) (((uint32_t *)(t))[-3])

#define CHECK_EVERY 512
#define MAX_BLENDS 12
#define MAX_STREAMS 16
#define MAX_UNITS 16
#define TEX_NAMES 4096
#define IMAGE_SPARE 256 /* bytes: 16 rows of 4 floats */

int rre_direct_off;

struct RreDirect {
    int refused, nblend, nstreams, nunits;
    const SceGxmVertexProgram *vprog;
    struct {
        uint32_t key;
        const SceGxmFragmentProgram *fprog;
    } blend[MAX_BLENDS];
    struct {
        uint8_t unit, map;
    } units[8];
    const SceGxmProgramParameter *fr, *fk, *fa, *ts;
    uint32_t vsize, fsize;     /* the uniform buffers, bytes */
    uint32_t pal_at, pal_end;  /* u_pal in the vertex shader's, bytes */
    uint8_t *vimage, *fimage;  /* their contents but for u_pal */
    int images;                /* made since the uniforms last changed */
};

static const SceGxmTexture *tex_of[TEX_NAMES]; /* by GL name */

/* What vitaGL's draw set, while seeing */
static int seeing;
static struct {
    const SceGxmVertexProgram *vprog;
    const SceGxmFragmentProgram *fprog;
    const void *vuniforms, *funiforms, *stream[MAX_STREAMS];
    const SceGxmTexture *tex[MAX_UNITS];
    uint32_t streams, units;
} seen;

static struct {
    uint32_t direct, checked, differ, refused;
} count;

void __real_sceGxmSetVertexProgram(SceGxmContext *c, const SceGxmVertexProgram *p);
void __wrap_sceGxmSetVertexProgram(SceGxmContext *c, const SceGxmVertexProgram *p)
{
    if (seeing)
        seen.vprog = p;
    __real_sceGxmSetVertexProgram(c, p);
}

void __real_sceGxmSetFragmentProgram(SceGxmContext *c, const SceGxmFragmentProgram *p);
void __wrap_sceGxmSetFragmentProgram(SceGxmContext *c, const SceGxmFragmentProgram *p)
{
    if (seeing)
        seen.fprog = p;
    __real_sceGxmSetFragmentProgram(c, p);
}

int __real_sceGxmSetVertexDefaultUniformBuffer(SceGxmContext *c, const void *b);
int __wrap_sceGxmSetVertexDefaultUniformBuffer(SceGxmContext *c, const void *b)
{
    if (seeing)
        seen.vuniforms = b;
    return __real_sceGxmSetVertexDefaultUniformBuffer(c, b);
}

int __real_sceGxmSetFragmentDefaultUniformBuffer(SceGxmContext *c, const void *b);
int __wrap_sceGxmSetFragmentDefaultUniformBuffer(SceGxmContext *c, const void *b)
{
    if (seeing)
        seen.funiforms = b;
    return __real_sceGxmSetFragmentDefaultUniformBuffer(c, b);
}

int __real_sceGxmSetVertexStream(SceGxmContext *c, unsigned int i, const void *d);
int __wrap_sceGxmSetVertexStream(SceGxmContext *c, unsigned int i, const void *d)
{
    if (seeing && i < MAX_STREAMS)
        seen.stream[i] = d, seen.streams |= 1u << i;
    return __real_sceGxmSetVertexStream(c, i, d);
}

int __real_sceGxmSetFragmentTexture(SceGxmContext *c, unsigned int i, const SceGxmTexture *t);
int __wrap_sceGxmSetFragmentTexture(SceGxmContext *c, unsigned int i, const SceGxmTexture *t)
{
    if (seeing && i < MAX_UNITS)
        seen.tex[i] = t, seen.units |= 1u << i;
    return __real_sceGxmSetFragmentTexture(c, i, t);
}

int __real_sceGxmDraw(SceGxmContext *c, SceGxmPrimitiveType p, SceGxmIndexFormat t, const void *i, unsigned int n);

/* A GL texture was bound: where vitaGL keeps it (a name's place never changes) */
void rre_direct_bound(unsigned name)
{
    if (name < TEX_NAMES && !tex_of[name])
        tex_of[name] = vglGetGxmTexture(GL_TEXTURE_2D);
}

/* Whether the texture's place is known. Names too large to keep are never known. */
int rre_direct_knows(unsigned name)
{
    return name < TEX_NAMES && tex_of[name];
}

void rre_direct_free(struct RreDirect *d)
{
    if (d) {
        free(d->vimage);
        free(d->fimage);
        free(d);
    }
}

/* The program's uniforms changed */
void rre_direct_uniforms(struct RreDirect *d)
{
    if (d)
        d->images = 0;
}

static int refuse(struct RreDirect *d, const char *why)
{
    d->refused = 1;
    if (count.refused++ < 16)
        rre_log("gx-gl: a program's draws stay with vitaGL: %s\n", why);
    return 0;
}

/* a parameter in the default uniform buffer, or none; -1: something else */
static int uniform(const SceGxmProgram *p, const char *name, const SceGxmProgramParameter **out)
{
    const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(p, name);
    *out = q;
    if (!q)
        return 0;
    return sceGxmProgramParameterGetCategory(q) == SCE_GXM_PARAMETER_CATEGORY_UNIFORM &&
           sceGxmProgramParameterGetComponentCount(q) == 4 &&
           sceGxmProgramParameterGetContainerIndex(q) == 14 /* the default buffer */ ? 1 : -1;
}

/* The shaders' uniforms and samplers, once */
static int look_at_programs(struct RreDirect *d)
{
    const SceGxmProgram *v = sceGxmVertexProgramGetProgram(seen.vprog);
    const SceGxmProgram *f = sceGxmFragmentProgramGetProgram(seen.fprog);
    const SceGxmProgramParameter *pal;
    if (!v || !f)
        return refuse(d, "no program");
    if (uniform(v, "u_pal", &pal) != 1 || uniform(v, "u_ts", &d->ts) < 0 || uniform(f, "u_fr", &d->fr) < 0 ||
        uniform(f, "u_fk", &d->fk) < 0 || uniform(f, "u_fa", &d->fa) < 0)
        return refuse(d, "its uniforms");
    if (sceGxmProgramParameterGetType(pal) != SCE_GXM_PARAMETER_TYPE_F32)
        return refuse(d, "its matrices' type");
    d->vsize = sceGxmProgramGetDefaultUniformBufferSize(v);
    d->fsize = sceGxmProgramGetDefaultUniformBufferSize(f);
    d->pal_at = sceGxmProgramParameterGetResourceIndex(pal) * 4;
    d->pal_end = d->pal_at + sceGxmProgramParameterGetArraySize(pal) * 16;
    if (d->pal_end > d->vsize)
        return refuse(d, "its matrices' place");
    d->nunits = 0;
    for (int m = 0; m < 8; m++) {
        char name[8] = "u_tex0";
        name[5] = (char)('0' + m);
        const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(f, name);
        if (!q)
            continue;
        if (sceGxmProgramParameterGetCategory(q) != SCE_GXM_PARAMETER_CATEGORY_SAMPLER)
            return refuse(d, "its samplers");
        d->units[d->nunits].unit = (uint8_t)sceGxmProgramParameterGetResourceIndex(q);
        d->units[d->nunits++].map = (uint8_t)m;
    }
    d->vimage = calloc(1, d->vsize + IMAGE_SPARE);
    d->fimage = calloc(1, d->fsize + IMAGE_SPARE);
    if (!d->vimage || !d->fimage)
        return refuse(d, "no memory");
    d->vprog = seen.vprog;
    d->nstreams = __builtin_popcount(seen.streams);
    if (seen.streams != (1u << d->nstreams) - 1)
        return refuse(d, "its streams");
    return 1;
}

/* As glUniform4fv does it, conversion and all; like it, rows the compiler dropped from
 * the end of an array are written too (hence IMAGE_SPARE) */
static void set_uniform(uint8_t *image, const SceGxmProgramParameter *q, int rows, const float *x)
{
    if (q)
        vglSetUniformData(image + sceGxmProgramParameterGetResourceIndex(q) * 4, sceGxmProgramParameterGetType(q), 0,
                          (unsigned)rows, 4, x, SCE_GXM_PARAMETER_TYPE_F32);
}

static void make_images(struct RreDirect *d, const RreDirectDraw *a)
{
    if (d->images)
        return;
    float fr[8][4], fk[16][4], fa[4], ts[8][4];
    gx_gl_direct_uniforms(a, fr, fk, fa, ts);
    set_uniform(d->fimage, d->fr, 8, fr[0]);
    set_uniform(d->fimage, d->fk, a->nstages, fk[0]);
    set_uniform(d->fimage, d->fa, 1, fa);
    set_uniform(d->vimage, d->ts, 8, ts[0]);
    d->images = 1;
}

/* The draw's fragment program, if it was learned */
static const SceGxmFragmentProgram *blending(const struct RreDirect *d, uint32_t key)
{
    for (int i = 0; i < d->nblend; i++)
        if (d->blend[i].key == key)
            return d->blend[i].fprog;
    return NULL;
}

/* vitaGL drew this batch and the wrappers saw it: is it what would be done here? */
static const char *compare(struct RreDirect *d, const RreDirectDraw *a)
{
    if (seen.vprog != d->vprog)
        return "another vertex program";
    if (seen.streams != (1u << d->nstreams) - 1 || !d->nstreams)
        return "other streams";
    for (int i = 0; i < d->nstreams; i++)
        if (seen.stream[i] != seen.stream[0])
            return "the vertices are sent in parts";
    if (memcmp(seen.stream[0], a->verts, a->stride))
        return "the vertices start elsewhere";
    uint32_t units = 0;
    for (int i = 0; i < d->nunits; i++) {
        const unsigned u = d->units[i].unit, name = a->tex[d->units[i].map];
        const SceGxmTexture *t = name && name < TEX_NAMES ? tex_of[name] : NULL;
        if (!t || u >= MAX_UNITS || seen.tex[u] != t)
            return "another texture";
        if (TEX_LAST_FRAME(t) != vgl_framecount)
            return "a texture's frame number is elsewhere";
        units |= 1u << u;
    }
    if (units != seen.units)
        return "other textures";
    make_images(d, a);
    if (d->fsize && (!seen.funiforms || memcmp(seen.funiforms, d->fimage, d->fsize)))
        return "other values for the pixels";
    const uint8_t *v = seen.vuniforms;
    if (!v || memcmp(v, d->vimage, d->pal_at) ||
        memcmp(v + d->pal_end, d->vimage + d->pal_end, d->vsize - d->pal_end) ||
        memcmp(v + d->pal_at, a->pal, (size_t)a->npal * 64))
        return "other values for the vertices";
    return NULL;
}

/* Before vitaGL draws a batch of a short shader: see what it sets */
void rre_direct_see(void)
{
    if (rre_direct_off)
        return;
    memset(&seen, 0, sizeof seen);
    dirty_shader_vert_unifs = dirty_shader_frag_unifs = GL_TRUE; /* or it may leave the last buffers */
    seeing = 1;
}

/* After it */
void rre_direct_learn(struct RreDirect **pd, const RreDirectDraw *a)
{
    if (!seeing)
        return;
    seeing = 0;
    struct RreDirect *d = *pd;
    if (!d) {
        d = *pd = calloc(1, sizeof *d);
        if (!d)
            return;
        if (!seen.vprog || !seen.fprog) {
            refuse(d, "nothing seen");
            return;
        }
        if (!look_at_programs(d))
            return;
    }
    if (d->refused)
        return;
    count.checked++;
    const SceGxmFragmentProgram *f = blending(d, a->blend);
    const char *bad = compare(d, a);
    if (!bad && f && f != seen.fprog)
        bad = "another pixel program";
    if (bad) {
        count.differ++;
        refuse(d, bad);
        return;
    }
    if (!f && d->nblend < MAX_BLENDS) {
        d->blend[d->nblend].key = a->blend;
        d->blend[d->nblend++].fprog = seen.fprog;
    }
}

/* Whether the next batch of this program and blending can be drawn here (1, once its
 * textures are known), is vitaGL's (0), or vitaGL's and to be compared (-1) */
int rre_direct_ready(const struct RreDirect *d, const RreDirectDraw *a)
{
    static uint32_t n;
    if (rre_direct_off || (d && d->refused))
        return 0;
    if (!d || (++n % CHECK_EVERY) == 0)
        return -1;
    if (!blending(d, a->blend))
        return d->nblend < MAX_BLENDS ? -1 : 0;
    for (int i = 0; i < d->nunits; i++) {
        const unsigned name = a->tex[d->units[i].map];
        if (!name || name >= TEX_NAMES)
            return 0;
    }
    return 1;
}

/* rre_direct_ready said yes; depth, culling and scissor are set in GL */
void rre_direct_draw(struct RreDirect *d, const RreDirectDraw *a)
{
    scene_reset(); /* as before each of vitaGL's draws: starts the scene, sets the scissor */
    SceGxmContext *c = gxm_context;
    make_images(d, a);

    uint8_t *u = vglReserveUniformCircularPoolBuffer((d->vsize + 15) & ~15u);
    memcpy(u, d->vimage, d->pal_at);
    memcpy(u + d->pal_at, a->pal, (size_t)a->npal * 64); /* the rest of u_pal isn't read */
    memcpy(u + d->pal_end, d->vimage + d->pal_end, d->vsize - d->pal_end);
    __real_sceGxmSetVertexDefaultUniformBuffer(c, u);
    if (d->fsize) {
        u = vglReserveUniformCircularPoolBuffer((d->fsize + 15) & ~15u);
        memcpy(u, d->fimage, d->fsize);
        __real_sceGxmSetFragmentDefaultUniformBuffer(c, u);
    }
    __real_sceGxmSetVertexProgram(c, d->vprog);
    __real_sceGxmSetFragmentProgram(c, blending(d, a->blend));
    for (int i = 0; i < d->nunits; i++) {
        const SceGxmTexture *t = tex_of[a->tex[d->units[i].map]];
        TEX_LAST_FRAME(t) = vgl_framecount;
        __real_sceGxmSetFragmentTexture(c, d->units[i].unit, t);
    }
    const uint8_t *v = a->verts, *x = (const uint8_t *)a->idx;
    if (!a->in_place) {
        const uint32_t bytes = (uint32_t)a->nv * (uint32_t)a->stride;
        uint8_t *cv = vgl_reserve_data_pool((bytes + 15) & ~15u);
        uint8_t *cx = vgl_reserve_data_pool(((uint32_t)a->ni * 2 + 15) & ~15u);
        GxJob *j = gx_job_new(GX_JOB_COPY);
        if (j) {
            j->d = cv, j->ix = (uint16_t *)(void *)cx, j->src = a->verts, j->idx = a->idx;
            j->bytes = bytes, j->ni = a->ni, j->first = a->first_job;
            gx_job_add(j);
        } else {
            memcpy(cv, a->verts, bytes);
            memcpy(cx, a->idx, (size_t)a->ni * 2);
        }
        v = cv, x = cx;
    }
    /* the chip reads them once the scene has ended: chip_vita.c waits for the jobs there */
    for (int i = 0; i < d->nstreams; i++)
        __real_sceGxmSetVertexStream(c, (unsigned)i, v);
    __real_sceGxmDraw(c, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, x, (unsigned)a->ni);
    /* the uniform buffers set now are not vitaGL's */
    dirty_shader_vert_unifs = dirty_shader_frag_unifs = GL_TRUE;
    count.direct++;
}

/* With each status: draws since the last one */
void rre_direct_status(void)
{
    static uint32_t last;
    rre_log("status: %u batches handed straight to the chip; %u compared with vitaGL so far, %u differ, %u programs left "
            "to vitaGL%s\n",
            (unsigned)(count.direct - last), (unsigned)count.checked, (unsigned)count.differ, (unsigned)count.refused,
            rre_direct_off ? " (turned off)" : "");
    last = count.direct;
}
