/*
 * vitaGL setup and presentation. vitaGL is initialised on the GPU thread, which
 * then makes every GL call (hle_gx.c).
 */
#include <psp2/kernel/threadmgr.h>
#include <psp2/kernel/processmgr.h>
#include <psp2/message_dialog.h>
#include <psp2/display.h>
#include <psp2/io/fcntl.h>
#include <psp2/io/stat.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vitaGL.h>

#include "../hle.h"
#include "../gx/gx.h"
#include "vita_host.h"

#define SCREEN_W 960
#define SCREEN_H 544

static int gl_ready;

static void gl_init_once(void)
{
    if (gl_ready)
        return;
    /* Compile shaders in glCompileShader, pairing each fragment shader with the vertex
     * shader compiled just before it (gx_gl.c always compiles them in that order).
     * The default (postponed to glLinkProgram) crashes inside vitaGL when the compile
     * fails, instead of reporting it; this way the error reaches the log. */
    vglSetSemanticBindingMode(VGL_MODE_SHADER_PAIR);
    /* Scenes a picture draws on one surface (GXM takes 8 at most). vitaGL expects one, but
     * a race picture's copies split the EFB's drawing into three to five, and starting
     * more than expected can wait for an earlier one to finish. */
    vglSetupRenderTargetScenesNum(1, 8);
    /* vitaGL takes all free main RAM but this threshold for its pool. Thread stacks
     * (guest threads: 1 MB each) and other kernel allocations come out of what's left. */
    vglInitExtended(0, SCREEN_W, SCREEN_H, 32 * 1024 * 1024, SCE_GXM_MULTISAMPLE_NONE);
    vglWaitVblankStart(GL_TRUE); /* show each frame from a screen refresh: no tear line */
    gl_ready = 1;
}

/* ------------------------------------------------------------ shader cache */
/*
 * Compiled shaders on the memory card (gx_gl.c: rre_gl_cache_*), two files per
 * program: ux0:data/rre/shaders/{v,f}-HASH.gxp, HASH a 64-bit FNV-1a of both
 * GLSL sources and a cache version (one key per pair: in VGL_MODE_SHADER_PAIR a
 * vertex shader is translated for the fragment shader it is compiled with). The
 * first time a program is needed it is compiled (0.3-2 s) and saved; afterwards
 * both binaries load in milliseconds.
 *
 * OFF unless ux0:data/rre/shader_cache_on exists (any file): on the Vita (log
 * run35) a program loaded this way drew its textures white (the title screen's
 * pictures; the menus black), though the same pair compiled from source drew
 * right. Not understood yet.
 */
#define SHADER_DIR "ux0:data/rre/shaders"
#define CACHE_VERSION 2 /* bump when the shader compiler or how shaders are built changes */

static int cache_state = -1; /* -1 not yet looked at, 0 off, 1 on */

static int cache_on(void)
{
    if (cache_state < 0) {
        SceIoStat st;
        cache_state = sceIoGetstat("ux0:data/rre/shader_cache_on", &st) >= 0;
        if (cache_state) {
            sceIoMkdir("ux0:data/rre", 0777);
            sceIoMkdir(SHADER_DIR, 0777);
        }
        rre_log("gx-gl: shader cache %s (%s)\n", cache_state ? "on" : "off", SHADER_DIR);
    }
    return cache_state;
}

static void shader_path(char *out, size_t n, char kind, const char *vs, const char *fs)
{
    uint64_t h = 1469598103934665603ull ^ CACHE_VERSION;
    for (const unsigned char *p = (const unsigned char *)vs; *p; p++)
        h = (h ^ *p) * 1099511628211ull;
    h = (h ^ 0xFF) * 1099511628211ull; /* a separator no source contains */
    for (const unsigned char *p = (const unsigned char *)fs; *p; p++)
        h = (h ^ *p) * 1099511628211ull;
    snprintf(out, n, SHADER_DIR "/%c-%016llX.gxp", kind, (unsigned long long)h);
}

/* the file at path, malloc'd; NULL if none */
static void *read_file(const char *path, int *len)
{
    SceUID fd = sceIoOpen(path, SCE_O_RDONLY, 0);
    if (fd < 0)
        return NULL;
    int n = (int)sceIoLseek(fd, 0, SCE_SEEK_END);
    sceIoLseek(fd, 0, SCE_SEEK_SET);
    void *buf = n > 0 && n < (1 << 20) ? malloc((size_t)n) : NULL;
    if (buf && sceIoRead(fd, buf, (SceSize)n) != n) {
        free(buf);
        buf = NULL;
    }
    sceIoClose(fd);
    *len = n;
    return buf;
}

int rre_gl_cache_load(GLuint v, const char *vs, GLuint f, const char *fs)
{
    if (!cache_on())
        return 0;
    char pv[96], pf[96];
    shader_path(pv, sizeof pv, 'v', vs, fs);
    shader_path(pf, sizeof pf, 'f', vs, fs);
    int nv = 0, nf = 0;
    void *bv = read_file(pv, &nv), *bf = bv ? read_file(pf, &nf) : NULL;
    int ok = bv && bf;
    if (ok) {
        vglShaderGxpBinary(1, &v, bv, nv);
        vglShaderGxpBinary(1, &f, bf, nf);
    }
    free(bv);
    free(bf);
    return ok;
}

static void write_shader(GLuint s, const char *path)
{
    static unsigned char buf[256 * 1024];
    GLsizei len = 0;
    vglGetShaderBinary(s, (GLsizei)sizeof buf, &len, buf);
    if (len <= 0 || len >= (GLsizei)sizeof buf)
        return;
    /* write to a temporary name, then rename: a cut-off write is never loaded */
    char tmp[104];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    SceUID fd = sceIoOpen(tmp, SCE_O_WRONLY | SCE_O_CREAT | SCE_O_TRUNC, 0777);
    if (fd < 0)
        return;
    int w = sceIoWrite(fd, buf, (SceSize)len);
    sceIoClose(fd);
    if (w == len) {
        sceIoRemove(path); /* sceIoRename does not replace */
        if (sceIoRename(tmp, path) >= 0)
            return;
    }
    sceIoRemove(tmp);
}

void rre_gl_cache_store(GLuint v, const char *vs, GLuint f, const char *fs)
{
    if (!cache_on())
        return;
    char pv[96], pf[96];
    shader_path(pv, sizeof pv, 'v', vs, fs);
    shader_path(pf, sizeof pf, 'f', vs, fs);
    write_shader(f, pf); /* the fragment shader first: a pair is only loaded when the vertex one is there too */
    write_shader(v, pv);
}

void rre_gl_cache_drop(const char *vs, const char *fs)
{
    char pv[96], pf[96];
    shader_path(pv, sizeof pv, 'v', vs, fs);
    shader_path(pf, sizeof pf, 'f', vs, fs);
    sceIoRemove(pv);
    sceIoRemove(pf);
}

/*
 * Keep the EFB's depth when a copy interrupts the frame. GXM renders in tiles and
 * vitaGL gives a framebuffer a depth surface that is neither stored at the end of a
 * scene nor loaded at the start of the next. So after each mid-frame screen copy the
 * depth restarted at "far": in races the shadow volumes, drawn after such copies,
 * darkened the wrong pixels, and things behind the scenery showed through it.
 *
 * vitaGL has no call for this, so it is set on the surface itself. The surface is
 * made when the framebuffer's first scene starts, and again if its size changes,
 * hence the check at each bind. The offsets are those of the installed vitaGL
 * (scene_reset in gxm.c); the test on them keeps another layout from being written.
 */
extern void *active_write_fb; /* vitaGL: the bound framebuffer, NULL = display */
#define VGL_FB_DEPTH     0x38 /* SceGxmDepthStencilSurface */
#define VGL_FB_DEPTH_PTR 0x4C /* what sceGxmBeginScene gets: NULL until the surface exists */

void rre_gl_efb_bound(void)
{
    static int logged;
    uint8_t *fb = active_write_fb;
    if (!fb)
        return;
    SceGxmDepthStencilSurface *ds = *(SceGxmDepthStencilSurface **)(fb + VGL_FB_DEPTH_PTR);
    if (!ds)
        return;
    if ((uint8_t *)ds != fb + VGL_FB_DEPTH) {
        if (!logged++)
            rre_log("gl: unexpected framebuffer layout; depth is lost at mid-frame copies\n");
        return;
    }
    if (sceGxmDepthStencilSurfaceGetForceLoadMode(ds) == SCE_GXM_DEPTH_STENCIL_FORCE_LOAD_ENABLED &&
        sceGxmDepthStencilSurfaceGetForceStoreMode(ds) == SCE_GXM_DEPTH_STENCIL_FORCE_STORE_ENABLED)
        return;
    sceGxmDepthStencilSurfaceSetForceLoadMode(ds, SCE_GXM_DEPTH_STENCIL_FORCE_LOAD_ENABLED);
    sceGxmDepthStencilSurfaceSetForceStoreMode(ds, SCE_GXM_DEPTH_STENCIL_FORCE_STORE_ENABLED);
    if (!logged++)
        rre_log("gl: the EFB keeps its depth across mid-frame copies\n");
}

int rre_gpu_thread_init(void)
{
    gl_init_once();
    return 1;
}

void rre_gpu_thread_idle(void) {}

static void fill(int x, int y, int w, int h, float grey)
{
    glScissor(x, y, w, h);
    glClearColor(grey, grey, grey, 1);
    glClear(GL_COLOR_BUFFER_BIT);
}

/* The picture shown while the game starts: app0:boot.rgba, 960x544 RGBA with the
 * top row first (packed from art/out/ when the build has the artwork) */
uint8_t *rre_gl_boot_picture(int *w, int *h)
{
    const int size = SCREEN_W * SCREEN_H * 4;
    SceUID fd = sceIoOpen("app0:boot.rgba", SCE_O_RDONLY, 0);
    if (fd < 0)
        return NULL;
    uint8_t *px = malloc((size_t)size);
    if (px && sceIoRead(fd, px, (SceSize)size) != size) {
        free(px);
        px = NULL;
    }
    sceIoClose(fd);
    if (px)
        *w = SCREEN_W, *h = SCREEN_H;
    return px;
}

/* The start-up screen: the picture (or black), and while remembered shaders are
 * prepared a bar along the bottom; no text. It stays on the display until the
 * game shows its first picture. */
void rre_gl_prepare_progress(int done, int total)
{
    enum { W = 480, H = 8, X = (SCREEN_W - W) / 2, Y = 20 };
    int pic = gx_gl_draw_boot(SCREEN_W, SCREEN_H);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, SCREEN_W, SCREEN_H);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glEnable(GL_SCISSOR_TEST);
    if (!pic)
        fill(0, 0, SCREEN_W, SCREEN_H, 0.0f);
    if (total > 0) {
        fill(X, Y, W, H, 0.25f);
        if (done > 0)
            fill(X, Y, W * done / total, H, 0.9f);
    }
    vglSwapBuffers(GL_FALSE);
}

void rre_vita_gl_present(void)
{
    gx_gl_present(SCREEN_W, SCREEN_H);
    vglSwapBuffers(GL_FALSE);
    rre_chip_wait_queue();
}

/* Show msg in a system message box until the user closes it, then exit. Only
 * used before the game starts (main thread, no GPU thread yet). */
void rre_vita_fatal(const char *msg)
{
    gl_init_once();
    SceMsgDialogUserMessageParam user;
    SceMsgDialogParam param;
    memset(&user, 0, sizeof user);
    user.buttonType = SCE_MSG_DIALOG_BUTTON_TYPE_OK;
    user.msg = (const SceChar8 *)msg;
    sceMsgDialogParamInit(&param);
    param.mode = SCE_MSG_DIALOG_MODE_USER_MSG;
    param.userMsgParam = &user;
    if (sceMsgDialogInit(&param) >= 0) {
        while (sceMsgDialogGetStatus() != SCE_COMMON_DIALOG_STATUS_FINISHED) {
            glClearColor(0, 0, 0, 1);
            glClear(GL_COLOR_BUFFER_BIT);
            vglSwapBuffers(GL_TRUE);
        }
        sceMsgDialogTerm();
    }
    rre_stop(1);
    __builtin_unreachable();
}
