/*
 * PC window and OpenGL context for the GL renderer (SDL2). Everything here runs
 * on the GPU thread (hle_gx.c), which owns the context.
 */
#include <SDL2/SDL.h>
#include <stdio.h>
#include <stdlib.h>

#include "../hle.h"
#include "../gx/gx.h"
#include "gl_pc.h"

int rre_pc_hidden;
static SDL_Window *win;
static SDL_GLContext ctx;

int rre_gpu_thread_init(void)
{
    if (gx_renderer != GX_RENDERER_GL)
        return 1;
    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        rre_log("gl: SDL_Init failed: %s\n", SDL_GetError());
        return 0;
    }
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 2);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 1);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    win = SDL_CreateWindow("R: Racing Evolution (rre-vita PC)", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, 640,
                           480, SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | (rre_pc_hidden ? SDL_WINDOW_HIDDEN : 0));
    if (!win) {
        rre_log("gl: can't open a window: %s\n", SDL_GetError());
        return 0;
    }
    ctx = SDL_GL_CreateContext(win);
    if (!ctx) {
        rre_log("gl: can't create an OpenGL context: %s\n", SDL_GetError());
        return 0;
    }
    SDL_GL_SetSwapInterval(0); /* the game paces itself on the VI clock */
    gx_gl_readback = 1;        /* keep gx_display filled for screenshots */
    return 1;
}

void rre_gpu_thread_idle(void)
{
    if (!win)
        return;
    SDL_Event e;
    while (SDL_PollEvent(&e))
        if (e.type == SDL_QUIT)
            rre_stop(0);
}

/*
 * RRE_FAKE_VSYNC=1: after each swap, wait for the next 59.94 Hz refresh of a
 * clock of its own, the way the Vita's present waits for the screen (vitaGL with
 * vglWaitVblankStart). The PC swaps without waiting; this reproduces the Vita's
 * frame pacing here.
 */
static void fake_vsync(void)
{
    static int on = -1;
    static uint64_t epoch;
    if (on < 0) {
        const char *e = getenv("RRE_FAKE_VSYNC");
        on = e && *e == '1';
        epoch = SDL_GetPerformanceCounter();
    }
    if (!on)
        return;
    uint64_t f = SDL_GetPerformanceFrequency(), now = SDL_GetPerformanceCounter() - epoch;
    uint64_t period = f * 1001 / 60000, next = (now / period + 1) * period;
    for (;;) {
        uint64_t t = SDL_GetPerformanceCounter() - epoch;
        if (t >= next)
            break;
        uint64_t left = next - t;
        if (left * 1000 / f > 1)
            SDL_Delay((Uint32)(left * 1000 / f - 1));
    }
}

void rre_pc_gl_present(void)
{
    if (!win)
        return;
    int w, h;
    SDL_GL_GetDrawableSize(win, &w, &h);
    gx_gl_present(w, h);
    SDL_GL_SwapWindow(win);
    fake_vsync();
    rre_gpu_thread_idle();
}
