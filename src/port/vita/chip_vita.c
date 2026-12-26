/*
 * What the graphics chip is doing, and how long the GPU thread waits for it.
 *
 * vitaGL's calls to sceGxm go through the wrappers below (the linker's --wrap, see
 * CMakeLists.txt). The chip works through scenes in order: a scene's vertices, then
 * its pixels, and it writes a number to memory after each. vitaGL already asks for
 * the pixels' number (query_fence in its gxm.c, one more for every scene); the
 * wrapper adds one for the vertices. The profiler thread compares both with the last
 * scene handed over every millisecond (rre_chip_sample), so the time each part of a
 * picture takes on the chip comes from counting samples.
 */
#include <psp2/gxm.h>
#include <psp2/kernel/processmgr.h>
#include <psp2/kernel/threadmgr.h>
#include <string.h>
#include <vitaGL.h>

#include "../hle.h"
#include "../gx/gx.h"
#include "vita_host.h"

#define RING 256        /* scenes remembered; far more than can be waiting */
#define VERTEX_WORD 500 /* of the 512 in the notification region; vitaGL uses word 0 */

static uint8_t ring[RING];       /* scene number -> GX_SCENE_* */
static volatile uint32_t handed; /* the last scene handed over */
static volatile unsigned int *volatile pixels_done, *volatile vertices_done;
static int open_scene; /* GX_SCENE_* of the scene being built */

/* GPU thread, microseconds spent in calls that can wait for the chip */
enum { W_BEGIN, W_END, W_DRAW, W_SHOW, W_FINISH, W_QUEUE, W_N };
static uint64_t waited[W_N];
static uint32_t longest[W_N];

static void took(int w, uint64_t t0)
{
    uint32_t us = (uint32_t)(sceKernelGetProcessTimeWide() - t0);
    waited[w] += us;
    if (us > longest[w])
        longest[w] = us;
}

int __real_sceGxmBeginScene(SceGxmContext *c, unsigned int flags, const SceGxmRenderTarget *rt,
                            const SceGxmValidRegion *vr, SceGxmSyncObject *vs, SceGxmSyncObject *fs,
                            const SceGxmColorSurface *cs, const SceGxmDepthStencilSurface *ds);
int __wrap_sceGxmBeginScene(SceGxmContext *c, unsigned int flags, const SceGxmRenderTarget *rt,
                            const SceGxmValidRegion *vr, SceGxmSyncObject *vs, SceGxmSyncObject *fs,
                            const SceGxmColorSurface *cs, const SceGxmDepthStencilSurface *ds)
{
    uint64_t t0 = sceKernelGetProcessTimeWide();
    open_scene = gx_scene;
    int r = __real_sceGxmBeginScene(c, flags, rt, vr, vs, fs, cs, ds);
    took(W_BEGIN, t0);
    static int logged;
    if (r < 0 && logged++ < 8)
        rre_log("gl: sceGxmBeginScene failed: %08X\n", (unsigned)r);
    return r;
}

int __real_sceGxmEndScene(SceGxmContext *c, const SceGxmNotification *v, const SceGxmNotification *f);
int __wrap_sceGxmEndScene(SceGxmContext *c, const SceGxmNotification *v, const SceGxmNotification *f)
{
    gx_jobs_drain(); /* the chip reads the scene's vertices from here on (gx_jobs.c) */
    __asm__ volatile("dsb" : : : "memory");
    uint64_t t0 = sceKernelGetProcessTimeWide();
    SceGxmNotification mine;
    int ours = f && !v;
    if (ours) {
        if (!vertices_done) {
            volatile unsigned int *w = sceGxmGetNotificationRegion() + VERTEX_WORD;
            *w = f->value - 1;
            vertices_done = w;
        }
        mine.address = vertices_done;
        mine.value = f->value;
        v = &mine;
        ring[f->value % RING] = (uint8_t)open_scene;
    }
    int r = __real_sceGxmEndScene(c, v, f);
    if (ours && r >= 0) {
        handed = f->value;
        __sync_synchronize();
        pixels_done = f->address;
    }
    took(W_END, t0);
    return r;
}

int __real_sceGxmDraw(SceGxmContext *c, SceGxmPrimitiveType p, SceGxmIndexFormat t, const void *i, unsigned int n);
int __wrap_sceGxmDraw(SceGxmContext *c, SceGxmPrimitiveType p, SceGxmIndexFormat t, const void *i, unsigned int n)
{
    uint64_t t0 = sceKernelGetProcessTimeWide();
    int r = __real_sceGxmDraw(c, p, t, i, n);
    took(W_DRAW, t0);
    return r;
}

int __real_sceGxmDisplayQueueAddEntry(SceGxmSyncObject *o, SceGxmSyncObject *n, const void *d);
int __wrap_sceGxmDisplayQueueAddEntry(SceGxmSyncObject *o, SceGxmSyncObject *n, const void *d)
{
    uint64_t t0 = sceKernelGetProcessTimeWide();
    int r = __real_sceGxmDisplayQueueAddEntry(o, n, d);
    took(W_SHOW, t0);
    return r;
}

/* For batches made in the chip's memory (gx_gl.c) */
void *rre_batch_memory(size_t bytes)
{
    const unsigned before = (unsigned)vglMemFree(VGL_MEM_RAM);
    void *p = vglAlloc((uint32_t)bytes, VGL_MEM_RAM);
    rre_log("gl: %u KB for batches: %s; vitaGL had %u KB of RAM free, now %u\n", (unsigned)(bytes >> 10), p ? "yes" : "no",
            before >> 10, (unsigned)vglMemFree(VGL_MEM_RAM) >> 10);
    return p;
}
unsigned rre_batch_scene(void) { return handed + 1; }
int rre_batch_read(unsigned scene)
{
    if (!vertices_done || (int32_t)(handed - scene) < 0)
        return -1;
    return (int32_t)(*vertices_done - scene) >= 0;
}

void __real_sceGxmFinish(SceGxmContext *c);
void __wrap_sceGxmFinish(SceGxmContext *c)
{
    uint64_t t0 = sceKernelGetProcessTimeWide();
    __real_sceGxmFinish(c);
    took(W_FINISH, t0);
}

/*
 * GPU thread, after each picture shown: wait until the chip is done with everything
 * handed over up to the picture before it, so that at most one picture is queued.
 * vitaGL's three buffers let two or more wait (19 scenes, run92): each more is another
 * 70 ms between the controls and the screen, and gives the chip nothing it needs,
 * as one picture keeps it busy while the next is made. The game learns that the GPU
 * is done with a picture only after this, and so builds the next one later, from newer
 * positions.
 */
void rre_chip_wait_queue(void)
{
    static uint32_t before; /* the last scene handed over by the previous call */
    volatile unsigned int *pd = pixels_done;
    if (!pd)
        return;
    uint64_t t0 = sceKernelGetProcessTimeWide();
    while ((int32_t)(before - *pd) > 0 && sceKernelGetProcessTimeWide() - t0 < 250000)
        sceKernelDelayThread(300);
    before = handed;
    took(W_QUEUE, t0);
}

/* ------------------------------------------------------------ profiler thread */

static uint32_t samples, on_vertices, on_pixels[GX_SCENE_N], behind;

void rre_chip_sample(void)
{
    samples++;
    volatile unsigned int *pd = pixels_done, *vd = vertices_done;
    if (!pd || !vd)
        return;
    /* the chip's numbers first: a scene handed over in between then only counts as waiting */
    uint32_t v = *vd, p = *pd, last = handed;
    int32_t left = (int32_t)(last - p);
    if (left <= 0)
        return; /* nothing to do: the chip waits for the GPU thread */
    behind += (uint32_t)left;
    uint32_t next = p + 1;
    if ((int32_t)(v - next) < 0) {
        on_vertices++;
        return;
    }
    int k = ring[next % RING];
    on_pixels[k < GX_SCENE_N ? k : 0]++;
}

/* ms: time since the last call; pictures: display copies in it */
void rre_chip_status(double ms, unsigned pictures)
{
    static uint64_t last_w[W_N];
    if (samples && ms > 0) {
        double n = pictures ? (double)pictures : 1.0, per = ms / (double)samples / n;
        uint32_t px = 0;
        for (int i = 0; i < GX_SCENE_N; i++)
            px += on_pixels[i];
        rre_log("status: chip: busy %.0f%% of time, %.1f scenes waiting on average; ms a picture: vertices alone %.1f, "
                "pixels %.1f (main view part 1 %.1f, 2 %.1f, 3 %.1f, 4 %.1f, 5+ %.1f; copies %.1f, keeping the picture "
                "%.1f, screen %.1f)\n",
                (double)(on_vertices + px) * 100.0 / (double)samples, (double)behind / (double)samples,
                on_vertices * per, px * per, on_pixels[0] * per, on_pixels[1] * per, on_pixels[2] * per,
                on_pixels[3] * per, on_pixels[4] * per, on_pixels[GX_SCENE_COPY] * per, on_pixels[GX_SCENE_KEEP] * per,
                on_pixels[GX_SCENE_SCREEN] * per);
        double w[W_N];
        for (int i = 0; i < W_N; i++) {
            uint64_t now = waited[i];
            w[i] = (double)(now - last_w[i]) / 1000.0 / n;
            last_w[i] = now;
        }
        rre_log("status: GPU thread in chip calls, ms a picture (longest): starting scenes %.1f (%.1f), ending them %.1f "
                "(%.1f), draws %.1f (%.1f), showing %.1f (%.1f), finishing %.1f (%.1f), for a short queue %.1f (%.1f); "
                "%u pictures\n",
                w[W_BEGIN], longest[W_BEGIN] / 1000.0, w[W_END], longest[W_END] / 1000.0, w[W_DRAW],
                longest[W_DRAW] / 1000.0, w[W_SHOW], longest[W_SHOW] / 1000.0, w[W_FINISH], longest[W_FINISH] / 1000.0,
                w[W_QUEUE], longest[W_QUEUE] / 1000.0, pictures);
    }
    samples = on_vertices = behind = 0;
    memset(on_pixels, 0, sizeof on_pixels);
    memset(longest, 0, sizeof longest);
}
