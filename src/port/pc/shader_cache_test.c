/*
 * A stand-in for the Vita's compiled-shader cache (vita/gl_vita.c), to exercise
 * gx_gl.c's cache paths on the PC: RRE_FAKE_SHADER_CACHE=
 *   1  every pair is "in the cache": it is loaded by compiling the source into the
 *      handles given (so the program must link and draw as usual)
 *   2  every pair is "in the cache" but corrupt: garbage is loaded, the link fails,
 *      and gx_gl.c must drop it and compile from source
 * Unset: no cache (the default on the PC).
 */
#include <GL/glew.h>
#include <stdlib.h>

#include "../hle.h"

static int mode = -1;

static int fake_mode(void)
{
    if (mode < 0) {
        const char *e = getenv("RRE_FAKE_SHADER_CACHE");
        mode = e ? atoi(e) : 0;
        if (mode)
            rre_log("gx-gl: fake shader cache, mode %d\n", mode);
    }
    return mode;
}

static void load(GLuint s, const char *text)
{
    glShaderSource(s, 1, &text, NULL);
    glCompileShader(s);
}

int rre_gl_cache_load(GLuint v, const char *vs, GLuint f, const char *fs)
{
    int m = fake_mode();
    if (!m)
        return 0;
    if (m == 2)
        vs = fs = "this is not a shader";
    load(v, vs);
    load(f, fs);
    return 1;
}

static unsigned stores, drops;

void rre_gl_cache_store(GLuint v, const char *vs, GLuint f, const char *fs)
{
    (void)v, (void)vs, (void)f, (void)fs;
    if (fake_mode())
        rre_log("gx-gl: fake shader cache: %u stored\n", ++stores);
}

void rre_gl_cache_drop(const char *vs, const char *fs)
{
    (void)vs, (void)fs;
    rre_log("gx-gl: fake shader cache: %u dropped\n", ++drops);
}
