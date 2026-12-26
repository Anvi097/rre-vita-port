/*
 * OpenGL renderer for GX. Written against GL 2.1 / GLSL 1.20 (PC, via GLEW) so the
 * same code runs on the Vita through vitaGL.
 *
 * - Vertices are transformed on the CPU (gx_xform.c). Their GX clip-space positions
 *   are remapped here so a full-EFB GL viewport reproduces the GX viewport, scissor
 *   offset and depth range exactly (GX clips z to [-w, 0]; GL to [-w, w]).
 * - Each distinct TEV setup (stage count, color/alpha ops and inputs, orders, swap
 *   tables, alpha test functions) becomes a generated fragment shader that does
 *   the TEV's integer arithmetic in floats. Register colors, konst colors, texture
 *   coordinate scales and alpha references are uniforms, so programs are reused.
 * - The EFB is an offscreen framebuffer (640x528 RGBA8 + depth). Display copies are
 *   shown by the host through gx_gl_present; texture copies are read back and
 *   encoded into RAM like the software renderer does.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef __vita__
#include <vitaGL.h>
#define GLSL_HEADER ""
/*
 * The Vita blends in the fragment program and truncates the result to the EFB's
 * bytes, so an exact step can land one below: 8 - 4 came out as 3. The cars'
 * shadows add 4 to EFB alpha for each front face of their volumes and subtract 4
 * for each back face (picture dumps, run52-53: alpha 1, 2, 3, 6, 7 where the PC
 * has only 0, 4, 8, 12), so the sums drew stray streaks where they didn't cancel
 * and lost the shadow where they went below zero. The TEV shader's output is
 * nudged by a quarter of a step: up for draws that add or write (dst + src lands
 * just above), down for draws that subtract (dst - src lands just above too).
 */
#define OUT_BIAS_ADD "0.25"
#define OUT_BIAS_SUB "-0.25"
#define OUT_BIAS_ADD_VALUE 0.25f
/*
 * The TEV takes the rasterized colour as whole numbers (floor of the interpolated
 * value). The Vita interpolates varyings at half precision: a colour that is 4 at
 * every corner arrived as 3.99..., and floor made it 3. The shadow volumes' alpha
 * is such a colour, so every front face added 3, not 4 (picture dumps, run54:
 * alpha 3 and 6). Half precision is off by at most 1/16 below 256, so 1/8 on top
 * keeps whole numbers whole and moves real gradients by an eighth of a step.
 */
#define VARY_EPS " + 0.125"
#else
#define VARY_EPS ""
#define OUT_BIAS_ADD "0.0"
#define OUT_BIAS_SUB "0.0"
#define OUT_BIAS_ADD_VALUE 0.0f
#include <GL/glew.h>
#define GLSL_HEADER "#version 120\n"
#endif

#include "../hle.h"
#include "gx.h"

volatile int gx_gl_readback;

static GLuint fbo, efb_tex, efb_depth;
/* the picture waiting to be shown (deferred presents, see gx_gl_present_flush) */
static GLuint disp_fbo, disp_tex, present_src;
static int present_defer = -1, present_pending;
static GLuint present_prog, clear_prog;
static GLint present_rect_loc, clear_z_loc, clear_color_loc;
/*
 * Screen filters, applied only where the picture meets the screen (gx_gl_present),
 * so they cost one full-screen pass of a few texture reads a pixel. The host sets
 * gx_gl_filter before rre_gx_init: words "smooth" and/or "crt" (or "both").
 * smooth: where neighbouring pixels differ enough to be an edge, the picture is
 *   averaged along the edge (not across it), which softens the stair steps left
 *   by drawing at the game's resolution and stretching to the screen.
 * crt: alternate screen rows are darkened and the others brightened, like the
 *   lines of a television; the stretched pixels' blockiness shows less.
 * gx_gl_filter_mode (0 none, 1 smooth, 2 crt, 3 both) can be changed while the
 * game runs (gx_gl_next_filter, from the host's controls); each mode's program is
 * compiled the first time it is shown.
 */
const char *gx_gl_filter;
volatile int gx_gl_filter_mode = -1; /* -1: from gx_gl_filter at rre_gx_init */
static GLuint screen_progs[4];
static GLint screen_rect[4], screen_texel[4], screen_size[4];
static uint8_t screen_tried[4];
static int xfb_rect[4]; /* last display copy: x, y, w, h in EFB pixels (top-down) */
static int cull_flip;
/* Something was drawn into the EFB since the last display copy (gx_gl_present_flush). */
static int efb_drawn;
/*
 * Drawing resolution. The EFB is drawn at RS times its size in each direction (the
 * game's coordinates stay in EFB pixels and are scaled where they meet GL pixels):
 * races render 512x448, which the Vita stretches to 725x544, so edges and fine
 * detail looked jagged and broken up. The host sets gx_gl_scale (1 to 4, in
 * quarter steps: 1.25 draws 448 lines as 560, about the Vita's 544) before
 * rre_gx_init. Copies the game makes of the picture to use as textures are made
 * at the same scale; reading pixels back samples the middle of each EFB pixel.
 * An EFB pixel edge at e is GL pixel SC(e); a rectangle's GL size is the
 * difference of its edges, so neighbouring rectangles meet without gaps.
 */
float gx_gl_scale = 1.0f;
static int S4 = 4; /* the scale in quarters */
static inline int SC(int e) { return (e * S4 + 2) / 4; }
#define RW SC(EFB_W)
#define RH SC(EFB_H)

/* ------------------------------------------------------------ shaders */

typedef struct {
    uint8_t nstages, ntex, const_alpha, alpha_cmp[2], alpha_logic, sub_out; /* sub_out: blending subtracts */
    uint8_t swap[4][4];
    struct {
        uint32_t cenv, aenv;
        uint8_t texmap, texcoord, tex_on, chan;
    } st[16];
} ShaderKey;

/* Uniform values of a draw; a program remembers the last ones it was given. */
typedef struct {
    float reg[4][4], kon[16][4], tsc[16][2], aref[2], calpha;
} Uniforms;

#define FAST_VARY 8 /* coordinates passed to the fragment shader, with the two colours all there is room for */
/* The coordinates a short shader needs: one for each pair of texture coordinate and
 * map (the scale depends on both), then the ones no stage uses, so that the vertex
 * shader reads every attribute that is sent. */
typedef struct {
    int n, npairs;
    uint8_t tc[FAST_VARY + 8], map[FAST_VARY + 8], stage[FAST_VARY + 8]; /* stage: the first with the pair */
    uint8_t of[16]; /* stage -> pair */
} FastPlan;

typedef struct {
    ShaderKey key;
    uint32_t hash;
    GLuint prog;
    GLint u_reg, u_kon, u_tsc, u_aref, u_calpha, u_pal;
    int fast; /* a short shader (gen_fast), with plan and these uniforms */
    FastPlan plan;
    GLint u_fr, u_fk, u_fa, u_ts;
    Uniforms last;
    int last_valid;
#ifdef __vita__
    struct RreDirect *direct; /* vita/draw_vita.c: what its draws need without vitaGL */
    Uniforms direct_last;     /* the uniforms direct was given */
#endif
} Program;

static void batch_flush(void);
static void gl_state_unknown(void);
static void states_forget(void);
static GLuint cur_prog; /* program in use, as far as the batcher knows (0: unknown) */

#define MAX_PROGRAMS 1024
static Program programs[MAX_PROGRAMS];
static int nprograms;

static char src[65536];
static int src_len;
#define P(...) (src_len += snprintf(src + src_len, sizeof src - (size_t)src_len, __VA_ARGS__))

static GLuint compile(GLenum type, const char *text)
{
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &text, NULL);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[4096];
        glGetShaderInfoLog(s, sizeof log, NULL, log);
        rre_log("gx-gl: shader compile failed:\n%s\n--- source:\n%s\n", log, text);
        glDeleteShader(s);
        return 0;
    }
    return s;
}

/*
 * Compiled-shader cache, provided by the host (the Vita: vita/gl_vita.c; weak
 * no-ops here). Compiling a pair takes 0.3-2 s on the Vita, a freeze each time a
 * race first shows something new. Both shaders of a program are cached or
 * neither: vitaGL pairs each fragment shader with the vertex shader compiled
 * just before it, so a cached half and a compiled half must never meet.
 *   load:  put both binaries into v and f; 1 if it did
 *   store: after a pair compiled from source linked
 *   drop:  a cached pair did not link (it is compiled from source then)
 */
__attribute__((weak)) int rre_gl_cache_load(GLuint v, const char *vs, GLuint f, const char *fs)
{
    (void)v, (void)vs, (void)f, (void)fs;
    return 0;
}
__attribute__((weak)) void rre_gl_cache_store(GLuint v, const char *vs, GLuint f, const char *fs)
{
    (void)v, (void)vs, (void)f, (void)fs;
}
__attribute__((weak)) void rre_gl_cache_drop(const char *vs, const char *fs) { (void)vs, (void)fs; }

static int from_cache; /* the last program came from the cache */

static GLuint link_program_(const char *vs, const char *fs, int ntex, int use_cache);

static GLuint link_program(const char *vs, const char *fs, int ntex)
{
    int prev = gx_stage;
    gx_set_stage(GX_STAGE_COMPILE);
    uint64_t t0 = ppc_timebase();
    GLuint p = link_program_(vs, fs, ntex, 1);
    if (!p && from_cache) { /* a bad cached pair: forget it, compile */
        rre_gl_cache_drop(vs, fs);
        rre_log("gx-gl: cached shader pair did not link; compiling it\n");
        p = link_program_(vs, fs, ntex, 0);
    }
    rre_log("gx-gl: shader %llu (%d textures, %d bytes) %s in %.0f ms%s\n",
            (unsigned long long)gx_stats.shaders + 1, ntex, (int)strlen(fs), from_cache ? "loaded" : "compiled",
            (double)(ppc_timebase() - t0) / 40500.0, p ? "" : " - FAILED");
    gx_set_stage(prev);
    return p;
}

static GLuint link_program_(const char *vs, const char *fs, int ntex, int use_cache)
{
    GLuint v = 0, f = 0;
    from_cache = 0;
    if (use_cache) {
        v = glCreateShader(GL_VERTEX_SHADER), f = glCreateShader(GL_FRAGMENT_SHADER);
        if (rre_gl_cache_load(v, vs, f, fs)) {
            from_cache = 1;
        } else {
            glDeleteShader(v), glDeleteShader(f);
            v = f = 0;
        }
    }
    if (!from_cache) {
        v = compile(GL_VERTEX_SHADER, vs), f = compile(GL_FRAGMENT_SHADER, fs);
        if (!v || !f) {
            if (v)
                glDeleteShader(v);
            if (f)
                glDeleteShader(f);
            return 0;
        }
    }
    GLuint p = glCreateProgram();
    glAttachShader(p, v);
    glAttachShader(p, f);
    glBindAttribLocation(p, 0, "a_pos");
    glBindAttribLocation(p, 1, "a_c0");
    glBindAttribLocation(p, 2, "a_c1");
    glBindAttribLocation(p, 11, "a_idx");
    for (int t = 0; t < ntex; t++) {
        char name[16];
        snprintf(name, sizeof name, "a_t%d", t);
        glBindAttribLocation(p, (GLuint)(3 + t), name);
    }
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (ok && !from_cache)
        rre_gl_cache_store(v, vs, f, fs); /* before the shaders go */
    glDeleteShader(v);
    glDeleteShader(f);
    if (!ok) {
        char log[4096];
        glGetProgramInfoLog(p, sizeof log, NULL, log);
        rre_log("gx-gl: program link failed: %s\n", log);
        glDeleteProgram(p);
        return 0;
    }
    return p;
}

static const char *color_in(int sel)
{
    static const char *t[16] = {"prev.rgb", "prev.aaa", "c0.rgb", "c0.aaa", "c1.rgb", "c1.aaa", "c2.rgb", "c2.aaa",
                                "tex.rgb", "tex.aaa", "ras.rgb", "ras.aaa", "vec3(255.0, 255.0, 255.0)", "vec3(128.0, 128.0, 128.0)", "kon.rgb",
                                "vec3(0.0, 0.0, 0.0)"};
    return t[sel & 15];
}

static const char *alpha_in(int sel)
{
    static const char *t[8] = {"prev.a", "c0.a", "c1.a", "c2.a", "tex.a", "ras.a", "kon.a", "0.0"};
    return t[sel & 7];
}

static const char *reg_name(int d)
{
    static const char *t[4] = {"prev", "c0", "c1", "c2"};
    return t[d & 3];
}

static const char *cmp_expr(int f, const char *a, const char *b, char *buf, size_t n)
{
    static const char *op[8] = {NULL, "<", "==", "<=", ">", "!=", ">=", NULL};
    if (f == 0)
        return "false";
    if (f == 7)
        return "true";
    snprintf(buf, n, "(%s %s %s)", a, op[f], b);
    return buf;
}

/* Compare-mode value of an input vector (TEV compare modes R8, GR16, BGR24). */
static const char *packed(int mode, const char *v, char *buf, size_t n)
{
    if (mode == 0)
        snprintf(buf, n, "%s.r", v);
    else if (mode == 1)
        snprintf(buf, n, "(%s.g * 256.0 + %s.r)", v, v);
    else
        snprintf(buf, n, "(%s.b * 65536.0 + %s.g * 256.0 + %s.r)", v, v, v);
    return buf;
}

/* Matrices a batch can hold (4 rows each, in the vertex shader's u_pal). Entry 0
 * is the identity, for vertices whose position the CPU already worked out. */
#define PAL_MAX 32

static void gen_shaders(const ShaderKey *k, char *vs_out, size_t vs_n)
{
    /* vertex shader: the position through one of the batch's matrices (a_idx:
     * its first row in u_pal; see PAL_MAX), the rest passed through */
    int vl = snprintf(vs_out, vs_n, GLSL_HEADER "attribute vec4 a_pos;\nattribute vec4 a_c0;\nattribute vec4 a_c1;\n"
                                    "attribute vec4 a_idx;\nuniform vec4 u_pal[%d];\nvarying vec4 v_c0;\nvarying vec4 v_c1;\n", PAL_MAX * 4);
    for (int t = 0; t < k->ntex; t++)
        vl += snprintf(vs_out + vl, vs_n - (size_t)vl, "attribute vec3 a_t%d;\nvarying vec3 v_t%d;\n", t, t);
    /* colours arrive as normalized bytes; back to exact 0-255 integers */
    vl += snprintf(vs_out + vl, vs_n - (size_t)vl,
                   "void main() {\n  int i = int(a_idx.x);\n"
                   "  gl_Position = vec4(dot(u_pal[i], a_pos), dot(u_pal[i + 1], a_pos), dot(u_pal[i + 2], a_pos),\n"
                   "                     dot(u_pal[i + 3], a_pos));\n"
                   "  v_c0 = floor(a_c0 * 255.0 + 0.5);\n"
                   "  v_c1 = floor(a_c1 * 255.0 + 0.5);\n");
    for (int t = 0; t < k->ntex; t++)
        vl += snprintf(vs_out + vl, vs_n - (size_t)vl, "  v_t%d = a_t%d;\n", t, t);
    snprintf(vs_out + vl, vs_n - (size_t)vl, "}\n");

    /* fragment shader: the TEV */
    src_len = 0;
    P("%s", GLSL_HEADER);
    P("uniform vec4 u_reg[4];\nuniform vec4 u_kon[16];\nuniform vec2 u_tsc[16];\nuniform vec2 u_aref;\n"
      "uniform float u_calpha;\n");
    for (int m = 0; m < 8; m++)
        P("uniform sampler2D u_tex%d;\n", m);
    P("varying vec4 v_c0;\nvarying vec4 v_c1;\n");
    for (int t = 0; t < k->ntex; t++)
        P("varying vec3 v_t%d;\n", t);
    P("vec3 w8(vec3 x) { return x - 256.0 * floor(x / 256.0); }\n"
      "float w8f(float x) { return x - 256.0 * floor(x / 256.0); }\n"
      "vec3 tev_half3(vec3 v) { return sign(v) * floor(abs(v) / 2.0); }\n"
      "float tev_half1(float v) { return sign(v) * floor(abs(v) / 2.0); }\n"
      "void main() {\n"
      "  vec4 prev = u_reg[0], c0 = u_reg[1], c1 = u_reg[2], c2 = u_reg[3];\n"
      "  vec4 tex, ras, kon, t;\n  vec3 ca, cb, cc, cd, v;\n  float aa, ab, ac, ad, va;\n");
    static const char rgba[4] = {'r', 'g', 'b', 'a'};
    for (int s = 0; s < k->nstages; s++) {
        uint32_t ce = k->st[s].cenv, ae = k->st[s].aenv;
        P("  // stage %d\n", s);
        if (k->st[s].tex_on) {
            int tc = k->st[s].texcoord, sw = (int)((ae >> 2) & 3);
            P("  t = floor(texture2D(u_tex%d, v_t%d.xy / (v_t%d.z != 0.0 ? v_t%d.z : 1.0) * u_tsc[%d]) * 255.0 + 0.5);\n",
              k->st[s].texmap, tc, tc, tc, s);
            P("  tex = vec4(t.%c, t.%c, t.%c, t.%c);\n", rgba[k->swap[sw][0]], rgba[k->swap[sw][1]],
              rgba[k->swap[sw][2]], rgba[k->swap[sw][3]]);
        } else {
            P("  tex = vec4(255.0, 255.0, 255.0, 255.0);\n");
        }
        if (k->st[s].chan <= 1) {
            int sw = (int)(ae & 3);
            P("  t = clamp(floor(v_c%d" VARY_EPS "), 0.0, 255.0);\n", k->st[s].chan);
            P("  ras = vec4(t.%c, t.%c, t.%c, t.%c);\n", rgba[k->swap[sw][0]], rgba[k->swap[sw][1]],
              rgba[k->swap[sw][2]], rgba[k->swap[sw][3]]);
        } else {
            P("  ras = vec4(0.0, 0.0, 0.0, 0.0);\n");
        }
        P("  kon = u_kon[%d];\n", s);
        P("  ca = w8(%s); cb = w8(%s); cc = w8(%s); cd = %s;\n", color_in((int)(ce >> 12)), color_in((int)(ce >> 8)),
          color_in((int)(ce >> 4)), color_in((int)ce));
        P("  aa = w8f(%s); ab = w8f(%s); ac = w8f(%s); ad = %s;\n", alpha_in((int)(ae >> 13)), alpha_in((int)(ae >> 10)),
          alpha_in((int)(ae >> 7)), alpha_in((int)(ae >> 4)));

        int cbias = (int)((ce >> 16) & 3), csub = (int)((ce >> 18) & 1), cclamp = (int)((ce >> 19) & 1);
        int cscale = (int)((ce >> 20) & 3), cdest = (int)((ce >> 22) & 3);
        int abias = (int)((ae >> 16) & 3), asub = (int)((ae >> 18) & 1), aclamp = (int)((ae >> 19) & 1);
        int ascale = (int)((ae >> 20) & 3), adest = (int)((ae >> 22) & 3);
        const char *clo = cclamp ? "0.0" : "-1024.0", *chi = cclamp ? "255.0" : "1023.0";
        const char *alo = aclamp ? "0.0" : "-1024.0", *ahi = aclamp ? "255.0" : "1023.0";
        char b1[96], b2[96];

        if (cbias == 3) { /* compare */
            if (cscale == 3) {
                if (csub)
                    P("  v = cd + cc * (vec3(1.0, 1.0, 1.0) - step(vec3(0.5, 0.5, 0.5), abs(ca - cb)));\n");
                else
                    P("  v = cd + cc * step(cb + vec3(0.5, 0.5, 0.5), ca);\n");
            } else {
                packed(cscale, "ca", b1, sizeof b1);
                packed(cscale, "cb", b2, sizeof b2);
                P("  v = cd + ((%s %s %s) ? cc : vec3(0.0, 0.0, 0.0));\n", b1, csub ? "==" : ">", b2);
            }
        } else {
            P("  cc += floor(cc / 128.0);\n");
            P("  v = cd %c floor((ca * (256.0 - cc) + cb * cc + %s) / 256.0)%s;\n", csub ? '-' : '+',
              csub ? "127.0" : "128.0", cbias == 1 ? " + 128.0" : cbias == 2 ? " - 128.0" : "");
            if (cscale == 1)
                P("  v *= 2.0;\n");
            else if (cscale == 2)
                P("  v *= 4.0;\n");
            else if (cscale == 3)
                P("  v = tev_half3(v);\n");
        }
        P("  v = clamp(v, %s, %s);\n", clo, chi);

        if (abias == 3) {
            if (ascale == 3) {
                P("  va = ad + ((aa %s ab) ? ac : 0.0);\n", asub ? "==" : ">");
            } else { /* modes 0-2 compare the color inputs */
                packed(ascale, "ca", b1, sizeof b1);
                packed(ascale, "cb", b2, sizeof b2);
                P("  va = ad + ((%s %s %s) ? ac : 0.0);\n", b1, asub ? "==" : ">", b2);
            }
        } else {
            P("  ac += floor(ac / 128.0);\n");
            P("  va = ad %c floor((aa * (256.0 - ac) + ab * ac + %s) / 256.0)%s;\n", asub ? '-' : '+',
              asub ? "127.0" : "128.0", abias == 1 ? " + 128.0" : abias == 2 ? " - 128.0" : "");
            if (ascale == 1)
                P("  va *= 2.0;\n");
            else if (ascale == 2)
                P("  va *= 4.0;\n");
            else if (ascale == 3)
                P("  va = tev_half1(va);\n");
        }
        P("  va = clamp(va, %s, %s);\n", alo, ahi);
        P("  %s.rgb = v;\n  %s.a = va;\n", reg_name(cdest), reg_name(adest));
    }
    int last_c = (int)((k->st[k->nstages - 1].cenv >> 22) & 3), last_a = (int)((k->st[k->nstages - 1].aenv >> 22) & 3);
    P("  vec4 o = vec4(w8(%s.rgb), w8f(%s.a));\n", reg_name(last_c), reg_name(last_a));

    /* alpha test */
    char e0[64], e1[64];
    const char *p0 = cmp_expr(k->alpha_cmp[0], "o.a", "u_aref.x", e0, sizeof e0);
    const char *p1 = cmp_expr(k->alpha_cmp[1], "o.a", "u_aref.y", e1, sizeof e1);
    static const char *logic[4] = {"&&", "||", "!=", "=="};
    int trivial = (k->alpha_cmp[0] == 7 && k->alpha_cmp[1] == 7 && k->alpha_logic <= 1);
    if (!trivial)
        P("  if (!(%s %s %s)) discard;\n", p0, logic[k->alpha_logic & 3], p1);
    if (k->const_alpha)
        P("  o.a = u_calpha;\n");
    P("  gl_FragColor = (o + %s) / 255.0;\n}\n", k->sub_out ? OUT_BIAS_SUB : OUT_BIAS_ADD);
}

/*
 * Short shaders. The exact ones above do the TEV's integer steps one by one: every
 * input wrapped to 8 bits, every result floored, texture coordinates divided and
 * scaled for each pixel. On the Vita that is most of what the graphics chip does in a
 * race (run92: busy all the time, 72 of 73 ms a picture on pixels), though nearly all
 * those pixels are one texture times one colour. The short form computes with colours
 * from 0 to 1 and does only what the setup needs: no wrapping where a value is known to be in
 * range, terms that are zero left out, half precision on the Vita, and coordinates
 * scaled in the vertex shader and divided by the texture unit, so the chip can fetch
 * the texture before the shader runs. Results differ from the exact ones by rounding:
 * RRE_TEV_CHECK=1 (PC) draws both and counts the pixels that differ.
 *
 * Kept exact: draws that subtract (the shadow volumes' sums must cancel), compares of
 * packed colours, and setups where a value out of range is wrapped. Also a setup
 * whose short shader doesn't compile, and everything with gx_gl_exact_tev set.
 */
int gx_gl_exact_tev;

#ifdef __vita__
#define FAST_TYPES ""
#define FAST_TEX "tex2Dproj"
#else
#define FAST_TYPES "#define half4 vec4\n#define half3 vec3\n#define half float\n"
#define FAST_TEX "texture2DProj"
#endif
enum { REG_INIT, REG_CLAMPED, REG_WIDE }; /* a TEV register: as the draw set it, 0-255, or beyond */

/* Which coordinates go across; 0 if the setup needs the exact shader. */
static int fast_plan(const ShaderKey *k, FastPlan *f)
{
    memset(f, 0, sizeof *f);
    if (k->sub_out)
        return 0;
    uint8_t rc[4] = {0}, ra[4] = {0};
    unsigned used = 0;
    for (int s = 0; s < k->nstages; s++) {
        uint32_t ce = k->st[s].cenv, ae = k->st[s].aenv;
        if ((((ce >> 16) & 3) == 3 && ((ce >> 20) & 3) != 3) || (((ae >> 16) & 3) == 3 && ((ae >> 20) & 3) != 3))
            return 0;
        for (int i = 4; i <= 12; i += 4) {
            unsigned sel = (ce >> i) & 15;
            if (sel < 8 && (sel & 1 ? ra : rc)[sel >> 1] == REG_WIDE)
                return 0;
        }
        for (int i = 7; i <= 13; i += 3) {
            unsigned sel = (ae >> i) & 7;
            if (sel < 4 && ra[sel] == REG_WIDE)
                return 0;
        }
        rc[(ce >> 22) & 3] = (ce >> 19) & 1 ? REG_CLAMPED : REG_WIDE;
        ra[(ae >> 22) & 3] = (ae >> 19) & 1 ? REG_CLAMPED : REG_WIDE;
        if (k->st[s].tex_on) {
            int p = 0;
            while (p < f->n && (f->tc[p] != k->st[s].texcoord || f->map[p] != k->st[s].texmap))
                p++;
            if (p == f->n) {
                if (p == FAST_VARY)
                    return 0;
                f->tc[p] = k->st[s].texcoord, f->map[p] = k->st[s].texmap, f->stage[p] = (uint8_t)s;
                f->n++;
            }
            f->of[s] = (uint8_t)p;
            used |= 1u << k->st[s].texcoord;
        }
    }
    const int last = k->nstages - 1;
    if (rc[(k->st[last].cenv >> 22) & 3] == REG_WIDE || ra[(k->st[last].aenv >> 22) & 3] == REG_WIDE)
        return 0;
    f->npairs = f->n;
    for (int t = 0; t < k->ntex; t++)
        if (!(used >> t & 1))
            f->tc[f->n++] = (uint8_t)t;
    return f->n <= FAST_VARY;
}

/* A term of a short expression: its text, and whether it is just 0 or 1 */
typedef struct {
    char s[40];
    int zero, one;
} Term;

static Term fast_color_in(unsigned sel, int d, const uint8_t rc[4], const uint8_t ra[4])
{
    Term t = {"", 0, 0};
    sel &= 15;
    if (sel < 8) {
        int r = (int)(sel >> 1), a = (int)(sel & 1);
        snprintf(t.s, sizeof t.s, "%c%d.%s", !d && (a ? ra : rc)[r] == REG_INIT ? 'w' : 'r', r, a ? "aaa" : "rgb");
    } else {
        static const char *n[8] = {"tex.rgb", "tex.aaa", "ras.rgb", "ras.aaa", "", "", "kon.rgb", ""};
        snprintf(t.s, sizeof t.s, "%s", n[sel - 8]);
        t.zero = sel == 15, t.one = sel == 12;
        if (sel == 12)
            snprintf(t.s, sizeof t.s, "one3");
        if (sel == 13)
            snprintf(t.s, sizeof t.s, "half3(0.50196, 0.50196, 0.50196)");
    }
    return t;
}

static Term fast_alpha_in(unsigned sel, int d, const uint8_t ra[4])
{
    Term t = {"", 0, 0};
    sel &= 7;
    if (sel < 4)
        snprintf(t.s, sizeof t.s, "%c%u.a", !d && ra[sel] == REG_INIT ? 'w' : 'r', sel);
    else if (sel < 7)
        snprintf(t.s, sizeof t.s, "%s", sel == 4 ? "tex.a" : sel == 5 ? "ras.a" : "kon.a");
    else
        t.zero = 1;
    return t;
}

/* One combiner, colour or alpha: writes "  dest = ...;" */
static void fast_combine(const char *dest, uint32_t env, Term a, Term b, Term c, Term d, int color)
{
    const int bias = (int)((env >> 16) & 3), sub = (int)((env >> 18) & 1), clamped = (int)((env >> 19) & 1),
              scale = (int)((env >> 20) & 3);
    const char *one = color ? "one3" : "1.0", *zero = color ? "half3(0.0, 0.0, 0.0)" : "0.0";
    char m[240] = "", v[480];
    int in_range = 1; /* the result can't leave 0-1 */
    if (bias == 3) { /* compare, channel by channel: whole steps, so half a step decides */
        if (!c.zero) {
            const char *as = a.zero ? zero : a.s, *bs = b.zero ? zero : b.s;
            if (color && sub)
                snprintf(m, sizeof m, "%s * (one3 - step(half3(0.00196, 0.00196, 0.00196), abs(%s - %s)))", c.s, as, bs);
            else if (color)
                snprintf(m, sizeof m, "%s * step(half3(0.00196, 0.00196, 0.00196), %s - %s)", c.s, as, bs);
            else if (sub)
                snprintf(m, sizeof m, "((abs(%s - %s) < 0.00196) ? %s : 0.0)", as, bs, c.s);
            else
                snprintf(m, sizeof m, "((%s - %s > 0.00196) ? %s : 0.0)", as, bs, c.s);
        }
    } else if (c.zero || (a.zero && b.zero)) {
        snprintf(m, sizeof m, "%s", a.zero ? "" : a.s);
    } else if (c.one) {
        snprintf(m, sizeof m, "%s", b.zero ? "" : b.s);
    } else if (a.zero) {
        if (b.one)
            snprintf(m, sizeof m, "%s", c.s);
        else
            snprintf(m, sizeof m, "%s * %s", b.s, c.s);
    } else if (b.zero) {
        if (a.one)
            snprintf(m, sizeof m, "(%s - %s)", one, c.s);
        else
            snprintf(m, sizeof m, "%s * (%s - %s)", a.s, one, c.s);
    } else {
        snprintf(m, sizeof m, "(%s + (%s - %s) * %s)", a.s, b.s, a.s, c.s);
    }
    const int minus = sub && bias != 3;
    if (!m[0])
        snprintf(v, sizeof v, "%s", d.zero ? zero : d.s);
    else if (d.zero)
        snprintf(v, sizeof v, "%s%s", minus ? "-" : "", m);
    else
        snprintf(v, sizeof v, "%s %c %s", d.s, minus ? '-' : '+', m);
    if (!d.zero || (minus && m[0]))
        in_range = 0;
    if (bias == 1 || bias == 2) {
        size_t l = strlen(v);
        const char *h = bias == 1 ? "0.50196" : "-0.50196";
        if (color)
            snprintf(v + l, sizeof v - l, " + half3(%s, %s, %s)", h, h, h);
        else
            snprintf(v + l, sizeof v - l, " + %s", h);
        in_range = 0;
    }
    if (bias != 3 && scale) {
        char t[480];
        memcpy(t, v, sizeof t);
        snprintf(v, sizeof v, "(%.440s) * %s", t, scale == 1 ? "2.0" : scale == 2 ? "4.0" : "0.5");
        if (scale != 3)
            in_range = 0;
    }
    if (in_range)
        P("  %s = %s;\n", dest, v);
    else
        P("  %s = clamp(%s, %s, %s);\n", dest, v, clamped ? "0.0" : "-4.01569", clamped ? "1.0" : "4.01176");
}

/* The short TEV, as statements that leave the result in half4 o. fast_plan said yes. */
static void gen_fast_body(const ShaderKey *k, const FastPlan *f)
{
    static const char rgba[4] = {'r', 'g', 'b', 'a'};
    P("  half3 one3 = half3(1.0, 1.0, 1.0);\n");
    for (int r = 0; r < 4; r++)
        P("  half4 r%d = half4(u_fr[%d]), w%d = half4(u_fr[%d]);\n", r, r, r, r + 4);
    P("  half4 tex, ras, kon, t;\n  half3 v;\n  half va;\n");
    uint8_t rc[4] = {0}, ra[4] = {0};
    int fetched = -1;
    for (int s = 0; s < k->nstages; s++) {
        uint32_t ce = k->st[s].cenv, ae = k->st[s].aenv;
        P("  // stage %d\n", s);
        if (k->st[s].tex_on) {
            const uint8_t *w = k->swap[(ae >> 2) & 3];
            if (fetched != f->of[s])
                P("  half4 t%d = half4(" FAST_TEX "(u_tex%d, v_u%d));\n", s, k->st[s].texmap, f->of[s]);
            else
                P("  half4 t%d = t%d;\n", s, s - 1);
            fetched = f->of[s];
            P("  tex = t%d.%c%c%c%c;\n", s, rgba[w[0]], rgba[w[1]], rgba[w[2]], rgba[w[3]]);
        } else {
            fetched = -1;
            P("  tex = half4(1.0, 1.0, 1.0, 1.0);\n");
        }
        if (k->st[s].chan <= 1) {
            const uint8_t *w = k->swap[ae & 3];
            P("  t = half4(v_f%d);\n  ras = t.%c%c%c%c;\n", k->st[s].chan, rgba[w[0]], rgba[w[1]], rgba[w[2]], rgba[w[3]]);
        } else {
            P("  ras = half4(0.0, 0.0, 0.0, 0.0);\n");
        }
        P("  kon = half4(u_fk[%d]);\n", s);
        fast_combine("v", ce, fast_color_in(ce >> 12, 0, rc, ra), fast_color_in(ce >> 8, 0, rc, ra),
                     fast_color_in(ce >> 4, 0, rc, ra), fast_color_in(ce, 1, rc, ra), 1);
        fast_combine("va", ae, fast_alpha_in(ae >> 13, 0, ra), fast_alpha_in(ae >> 10, 0, ra),
                     fast_alpha_in(ae >> 7, 0, ra), fast_alpha_in(ae >> 4, 1, ra), 0);
        const unsigned cd = (ce >> 22) & 3, ad = (ae >> 22) & 3;
        P("  r%u.rgb = v;\n  r%u.a = va;\n", cd, ad);
        rc[cd] = (ce >> 19) & 1 ? REG_CLAMPED : REG_WIDE;
        ra[ad] = (ae >> 19) & 1 ? REG_CLAMPED : REG_WIDE;
    }
    const unsigned lc = (k->st[k->nstages - 1].cenv >> 22) & 3, la = (k->st[k->nstages - 1].aenv >> 22) & 3;
    P("  half4 o = half4(r%u.rgb, r%u.a);\n", lc, la);
}

/* Whether the alpha test passes, comparing whole steps */
static const char *fast_cmp(int f, const char *ref, char *buf, size_t n)
{
    switch (f) {
    case 0: return "false";
    case 1: snprintf(buf, n, "(o.a < %s - 0.00196)", ref); break;
    case 2: snprintf(buf, n, "(abs(o.a - %s) < 0.00196)", ref); break;
    case 3: snprintf(buf, n, "(o.a < %s + 0.00196)", ref); break;
    case 4: snprintf(buf, n, "(o.a > %s + 0.00196)", ref); break;
    case 5: snprintf(buf, n, "(abs(o.a - %s) > 0.00196)", ref); break;
    case 6: snprintf(buf, n, "(o.a > %s - 0.00196)", ref); break;
    default: return "true";
    }
    return buf;
}
static const char *fast_alpha_test(const ShaderKey *k, char *buf, size_t n)
{
    static const char *logic[4] = {"&&", "||", "!=", "=="};
    char e0[64], e1[64];
    snprintf(buf, n, "(%s %s %s)", fast_cmp(k->alpha_cmp[0], "u_fa.x", e0, sizeof e0), logic[k->alpha_logic & 3],
             fast_cmp(k->alpha_cmp[1], "u_fa.y", e1, sizeof e1));
    return buf;
}

/* Every varying is declared in both shaders, used or not: vitaGL pairs them by name */
static void gen_fast_uniforms(const FastPlan *f)
{
    P(FAST_TYPES "uniform vec4 u_fr[8];\nuniform vec4 u_fk[16];\nuniform vec4 u_fa;\n");
    P("varying vec4 v_f0;\nvarying vec4 v_f1;\n");
    for (int i = 0; i < f->n; i++)
        P("varying vec3 v_u%d;\n", i);
}

/* Both shaders of a short program: the vertex shader into vs_out, the other into src */
static void gen_fast(const ShaderKey *k, const FastPlan *f, char *vs_out, size_t vs_n)
{
    int vl = snprintf(vs_out, vs_n, GLSL_HEADER "attribute vec4 a_pos;\nattribute vec4 a_c0;\nattribute vec4 a_c1;\n"
                                    "attribute vec4 a_idx;\nuniform vec4 u_pal[%d];\nuniform vec4 u_ts[%d];\n"
                                    "varying vec4 v_f0;\nvarying vec4 v_f1;\n", PAL_MAX * 4, FAST_VARY);
#define V(...) (vl += snprintf(vs_out + vl, vs_n - (size_t)vl, __VA_ARGS__))
    for (int t = 0; t < k->ntex; t++)
        V("attribute vec3 a_t%d;\n", t);
    for (int i = 0; i < f->n; i++)
        V("varying vec3 v_u%d;\n", i);
    V("void main() {\n  int i = int(a_idx.x);\n"
      "  gl_Position = vec4(dot(u_pal[i], a_pos), dot(u_pal[i + 1], a_pos), dot(u_pal[i + 2], a_pos),\n"
      "                     dot(u_pal[i + 3], a_pos));\n  v_f0 = a_c0;\n  v_f1 = a_c1;\n");
    /* the texture unit divides by z; a z of 0 means no division, as in the exact shader */
    for (int i = 0; i < f->n; i++)
        V("  v_u%d = vec3(a_t%d.xy * u_ts[%d].xy, a_t%d.z != 0.0 ? a_t%d.z : 1.0);\n", i, f->tc[i], i, f->tc[i], f->tc[i]);
    V("}\n");
#undef V
    src_len = 0;
    P("%s", GLSL_HEADER);
    for (int m = 0; m < 8; m++)
        P("uniform sampler2D u_tex%d;\n", m);
    gen_fast_uniforms(f);
    P("void main() {\n");
    gen_fast_body(k, f);
    char test[160];
    if (!(k->alpha_cmp[0] == 7 && k->alpha_cmp[1] == 7 && k->alpha_logic <= 1))
        P("  if (!%s) discard;\n", fast_alpha_test(k, test, sizeof test));
    if (k->const_alpha)
        P("  o.a = half(u_fa.z);\n");
    P("  gl_FragColor = vec4(o) + vec4(u_fa.w, u_fa.w, u_fa.w, u_fa.w);\n}\n");
}

/* The short shaders' uniforms, from the exact ones': colours from 0 to 1, the
 * registers as they are and wrapped to 8 bits */
static void fast_uniforms(const FastPlan *f, const Uniforms *u, int ns, float fr[8][4], float fk[16][4], float fa[4],
                          float ts[FAST_VARY][4])
{
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) {
            float x = u->reg[r][c];
            fr[r][c] = x / 255.0f;
            fr[r + 4][c] = (x - 256.0f * floorf(x / 256.0f)) / 255.0f;
        }
    for (int s = 0; s < ns; s++)
        for (int c = 0; c < 4; c++)
            fk[s][c] = u->kon[s][c] / 255.0f;
    fa[0] = u->aref[0] / 255.0f, fa[1] = u->aref[1] / 255.0f, fa[2] = u->calpha / 255.0f, fa[3] = OUT_BIAS_ADD_VALUE / 255.0f;
    for (int i = 0; i < FAST_VARY; i++) {
        ts[i][0] = i < f->npairs ? u->tsc[f->stage[i]][0] : 1.0f;
        ts[i][1] = i < f->npairs ? u->tsc[f->stage[i]][1] : 1.0f;
        ts[i][2] = ts[i][3] = 0;
    }
}

static uint32_t key_hash(const ShaderKey *k)
{
    const uint8_t *p = (const uint8_t *)k;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < sizeof *k; i++)
        h = (h ^ p[i]) * 16777619u;
    return h;
}

/*
 * The shaders used so far, remembered between runs. Compiling one takes 0.3-2 s on
 * the Vita, and a race needs about 20 at once when it starts. So each new one's
 * settings (not the compiled program) are added to a file, and the next start
 * compiles them all before the game runs (prepare_shaders). The host gives the
 * file's path; without one nothing is remembered.
 */
const char *gx_gl_shader_list;

typedef struct {
    int32_t copy;  /* EFB copy program 0-10, or -1: a TEV program */
    ShaderKey key; /* for a TEV program */
} ShaderRecord;
typedef struct {
    char magic[4];
    uint32_t record_size;
} ShaderListHeader;
static const ShaderListHeader list_header = {{'R', 'R', 'S', '1'}, sizeof(ShaderRecord)};
#define MAX_RECORDS 256
static int nrecords, preparing;

static int write_records(const char *mode, const ShaderRecord *r, int n)
{
    FILE *f = fopen(gx_gl_shader_list, mode);
    if (!f)
        return 0;
    int ok = (*mode == 'a' || fwrite(&list_header, sizeof list_header, 1, f) == 1) &&
             (n == 0 || fwrite(r, sizeof *r, (size_t)n, f) == (size_t)n);
    return fclose(f) == 0 && ok;
}

static void remember_shader(int copy, const ShaderKey *k)
{
    if (!gx_gl_shader_list || preparing || nrecords >= MAX_RECORDS)
        return;
    ShaderRecord r;
    memset(&r, 0, sizeof r);
    r.copy = copy;
    if (k)
        memcpy(&r.key, k, sizeof r.key);
    if (!write_records(nrecords ? "ab" : "wb", &r, 1)) {
        rre_log("gx-gl: can't write %s; new shaders are not remembered\n", gx_gl_shader_list);
        gx_gl_shader_list = NULL;
        return;
    }
    nrecords++;
}

static Program *get_program(const ShaderKey *k)
{
    /* most draws use the same TEV setup as the one before: compare with it first */
    static Program *last;
    if (last && last->prog && !memcmp(&last->key, k, sizeof *k))
        return last;
    uint32_t h = key_hash(k);
    for (int i = 0; i < nprograms; i++)
        if (programs[i].hash == h && !memcmp(&programs[i].key, k, sizeof *k)) {
            last = &programs[i];
            return programs[i].prog ? &programs[i] : NULL; /* a failed compile is not retried */
        }
    if (nprograms == MAX_PROGRAMS) { /* full: start over (rare) */
        nprograms = 0;
        states_forget();
    }
    static char vs[4096];
    Program *p = &programs[nprograms];
    batch_flush(); /* the program deleted below may be the pending batch's; and glUseProgram below */
    if (p->prog)
        glDeleteProgram(p->prog);
#ifdef __vita__
    rre_direct_free(p->direct);
    p->direct = NULL;
#endif
    cur_prog = 0;
    last = p;
    p->key = *k;
    p->hash = h;
    p->last_valid = 0;
    p->prog = 0;
    p->fast = !gx_gl_exact_tev && fast_plan(k, &p->plan);
    if (p->fast) {
        gen_fast(k, &p->plan, vs, sizeof vs);
        p->prog = link_program(vs, src, k->ntex);
        if (!p->prog) {
            rre_log("gx-gl: using the exact shader instead\n");
            p->fast = 0;
        }
    }
    if (!p->prog) {
        gen_shaders(k, vs, sizeof vs);
        p->prog = link_program(vs, src, k->ntex);
    }
    if (p->prog)
        remember_shader(-1, k);
    nprograms++; /* kept even on failure, so the slow compile isn't attempted on every draw */
    if (!p->prog) {
        gx_stats.shader_failures++;
        return NULL;
    }
    glUseProgram(p->prog);
    p->u_reg = glGetUniformLocation(p->prog, "u_reg");
    p->u_kon = glGetUniformLocation(p->prog, "u_kon");
    p->u_tsc = glGetUniformLocation(p->prog, "u_tsc");
    p->u_aref = glGetUniformLocation(p->prog, "u_aref");
    p->u_calpha = glGetUniformLocation(p->prog, "u_calpha");
    p->u_pal = glGetUniformLocation(p->prog, "u_pal");
    if (p->fast) {
        p->u_fr = glGetUniformLocation(p->prog, "u_fr");
        p->u_fk = glGetUniformLocation(p->prog, "u_fk");
        p->u_fa = glGetUniformLocation(p->prog, "u_fa");
        p->u_ts = glGetUniformLocation(p->prog, "u_ts");
    }
    for (int m = 0; m < 8; m++) {
        char name[16];
        snprintf(name, sizeof name, "u_tex%d", m);
        GLint loc = glGetUniformLocation(p->prog, name);
        if (loc >= 0)
            glUniform1i(loc, m);
    }
    gx_stats.shaders++;
    return p;
}

/* ------------------------------------------------------------ textures */

/* Per GL texture name: the sampling mode it was given + 1, 0 unknown. The mode belongs
 * to the texture, so it stands whatever else GL does until the texture is made again.
 * (It used to be forgotten at every EFB copy, five times a race picture: half of the
 * batches then set modes again, and on the Vita went through vitaGL for it, run96.) */
#define TPARAM_NAMES 4096
static uint8_t tparam_cache[TPARAM_NAMES];
static void tparam_forget(GLuint t)
{
    if (t < TPARAM_NAMES)
        tparam_cache[t] = 0;
}

static GLuint gltex[GX_TEXTURE_SLOTS];
static uint32_t glver[GX_TEXTURE_SLOTS];
/*
 * Mip levels. Almost none of a race's textures have them (SETMODE1's largest LOD
 * is 0): drawn from their one picture, far away the GPU picks scattered texels
 * and the picture shimmers (a television's blur hid it). With gx_gl_mipmaps, the
 * GL makes the levels from the uploaded picture (powers of two only) and the
 * smoothly filtered textures are drawn with them, blending levels (trilinear);
 * those the game samples with its own levels keep its filter, and the nearest-
 * filtered ones (text, the HUD) stay as they are. Uploads are rare in a race;
 * drawing from smaller levels reads less memory.
 */
int gx_gl_mipmaps;
static uint8_t glmip[GX_TEXTURE_SLOTS]; /* the slot's GL texture has its levels */
static int pow2(int n) { return n > 0 && !(n & (n - 1)); }

/*
 * EFB copies to textures stay on the GPU. A copy renders the EFB rectangle into a
 * GL texture of its own (converted to what sampling the copy's format would give),
 * instead of reading the EFB back, encoding it into RAM and decoding it again. The
 * copy's RAM destination gets a 32-byte marker; while that marker is intact, a
 * texture at that address with the copy's format is the GPU copy. If the CPU writes
 * there (new texture data), the marker goes and the address is a normal texture
 * again. RRE_GX_COPY_RAM=1 goes back to the readback path.
 */
typedef struct {
    uint32_t addr, serial;
    int w, h, tex_fmt;
    GLuint tex, fbo;
    int used; /* looked up since it was made */
} GpuCopy;
#define GPU_COPIES 64
static GpuCopy gpu_copies[GPU_COPIES];
static uint32_t gpu_copy_serial;

static void copy_marker(uint8_t m[32], uint32_t addr, uint32_t serial)
{
    static const char tag[8] = {'R', 'R', 'E', 'G', 'P', 'U', 'C', 'P'};
    memcpy(m, tag, 8);
    for (int i = 0; i < 6; i++) {
        uint32_t v = (addr * 2654435761u) ^ (serial * 40503u) ^ (uint32_t)i * 0x9E3779B9u;
        memcpy(m + 8 + 4 * i, &v, 4);
    }
}

static GpuCopy *find_gpu_copy(uint32_t addr)
{
    for (int i = 0; i < GPU_COPIES; i++) {
        GpuCopy *g = &gpu_copies[i];
        if (g->tex && g->addr == addr) {
            uint8_t m[32];
            copy_marker(m, addr, g->serial);
            if (memcmp(PPC_PTR(0x80000000u | addr), m, 32) == 0)
                return g;
        }
    }
    return NULL;
}

static int bind_gpu_copy(int map, GxTexture *t, GLuint *name)
{
    int r = map < 4 ? map : 0x20 + map - 4;
    uint32_t mode0 = gx.bp[0x80 + r], img0 = gx.bp[0x88 + r], img3 = gx.bp[0x94 + r];
    uint32_t addr = (img3 & 0xFFFFFF) << 5;
    int fmt = (int)((img0 >> 20) & 15);
    GpuCopy *g = find_gpu_copy(addr);
    if (!g)
        return 0;
    if (g->tex_fmt != fmt) {
        static int warned;
        if (warned++ < 8)
            rre_log("gx-gl: GPU copy at %06X (format %d) sampled as format %d\n", (unsigned)addr, g->tex_fmt, fmt);
        return 0;
    }
    g->used = 1;
    *name = g->tex;
    t->id = -1;
    t->w = g->w, t->h = g->h; /* texel-space scale: copies are sampled in copy texels */
    t->wrap_s = (int)(mode0 & 3);
    t->wrap_t = (int)((mode0 >> 2) & 3);
    t->linear = (int)((mode0 >> 4) & 1);
    gx_stats.gpu_copy_hits++;
    return 1;
}

/*
 * Movie pictures. The game draws them with nearest sampling, one texel to an EFB
 * pixel; at any other drawing scale some texels came out wider than others. They are
 * also MPEG-1: colour at half size (each colour sample a 2x2 square after the game's
 * conversion) and steps at the edges of the 8x8 blocks. So each new picture goes once
 * through movie_fs, on the GPU (the Vita's cores have no time left during a movie),
 * and is drawn with linear sampling:
 *  - colour: each pixel's is blended with those of the three nearest 2x2 squares, 9:3:3:1.
 *    A pixel less its luma is its colour part, whatever its brightness.
 *  - block edges: the H.263 (annex J) filter on the luma of the two pixels each side of
 *    an edge. Steps of about 32 levels or more are left alone: those are the picture's.
 * The game's memory isn't touched. gx_gl_movie_smooth 0: as the game draws them.
 */
int gx_gl_movie_smooth = 1;
int gx_scene;
#define MOVIE_TEX 3
static struct { GLuint tex, fbo; int w, h, id; uint32_t version; } movie_out[MOVIE_TEX];
static GLuint movie_prog;
static GLint movie_size_loc;

static void movie_init(void)
{
    static const char *vs = GLSL_HEADER "attribute vec2 a_pos;\nvarying vec2 v_uv;\n"
                                        "void main() {\n  v_uv = a_pos * 0.5 + 0.5;\n"
                                        "  gl_Position = vec4(a_pos, 0.0, 1.0);\n}\n";
    static const char *fs = GLSL_HEADER
        "uniform sampler2D u_pic;\nuniform vec4 u_size;\nvarying vec2 v_uv;\n"
        "float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }\n"
        "vec3 at(vec2 p) { return texture2D(u_pic, p * u_size.zw).rgb; }\n"
        /* p: this pixel; d: one pixel towards the nearest block edge; beside: 1 next to it, 0 one further.
         * a b | c e are the four across the edge, this one a or b */
        "float edge(vec2 p, vec2 d, float beside, float use) {\n"
        "  vec2 o = p - d * beside;\n"
        "  float a = luma(at(o)), b = luma(at(o + d)), c = luma(at(o + d * 2.0)), e = luma(at(o + d * 3.0));\n"
        "  float t = (a - 4.0 * b + 4.0 * c - e) * 0.125, m = abs(t);\n"
        "  float r = max(0.0, m - max(0.0, 2.0 * (m - 0.0235)));\n"
        "  float inner = t < 0.0 ? -r : r;\n"
        "  float outer = clamp((e - a) * 0.25, -0.5 * r, 0.5 * r);\n"
        "  return use * mix(outer, inner, beside);\n}\n"
        "void main() {\n"
        "  vec2 i = floor(v_uv * u_size.xy), p = i + 0.5;\n"
        "  vec3 c = at(p);\n"
        "  vec2 s = (i - 2.0 * floor(i * 0.5)) * 2.0 - 1.0;\n" /* towards the nearest other 2x2 square */
        "  vec3 h = at(p + vec2(s.x, 0.0)), v = at(p + vec2(0.0, s.y)), g = at(p + s);\n"
        "  vec3 k = c - vec3(luma(c));\n"
        "  vec3 n = k * 0.5625 + (h - vec3(luma(h)) + v - vec3(luma(v))) * 0.1875 + (g - vec3(luma(g))) * 0.0625;\n"
        "  vec2 b = i - 8.0 * floor(i * 0.125), f = min(b, 7.0 - b);\n" /* f: pixels to the nearest block edge */
        "  vec2 d = vec2(b.x < 3.5 ? -1.0 : 1.0, b.y < 3.5 ? -1.0 : 1.0);\n"
        "  float l = edge(p, vec2(d.x, 0.0), f.x < 0.5 ? 1.0 : 0.0, f.x < 1.5 ? 1.0 : 0.0)\n"
        "          + edge(p, vec2(0.0, d.y), f.y < 0.5 ? 1.0 : 0.0, f.y < 1.5 ? 1.0 : 0.0);\n"
        "  gl_FragColor = vec4(clamp(c + n - k + vec3(l), 0.0, 1.0), 1.0);\n}\n";
    if (!gx_gl_movie_smooth)
        return;
    movie_prog = link_program(vs, fs, 0);
    if (!movie_prog) {
        rre_log("gx-gl: the movie shader failed to compile; movies only sampled smoothly\n");
        return;
    }
    movie_size_loc = glGetUniformLocation(movie_prog, "u_size");
    glUseProgram(movie_prog);
    glUniform1i(glGetUniformLocation(movie_prog, "u_pic"), 0);
}

static void bind_efb(void);

/* The smoothed copy of movie picture t (GL texture `from`), made if it is new; `from` if it
 * can't be. Each slot keeps one size, with its own framebuffer (see gpu_copy). */
static GLuint movie_texture(const GxTexture *t, GLuint from)
{
    if (!movie_prog)
        return from;
    int k = 0;
    while (k < MOVIE_TEX && movie_out[k].tex && (movie_out[k].id != t->id || movie_out[k].w != t->w || movie_out[k].h != t->h))
        k++;
    if (k == MOVIE_TEX)
        return from;
    if (movie_out[k].tex && movie_out[k].version == t->version)
        return movie_out[k].tex;
    batch_flush();
    glActiveTexture(GL_TEXTURE0);
    if (!movie_out[k].tex) {
        glGenTextures(1, &movie_out[k].tex);
        tparam_forget(movie_out[k].tex);
        glBindTexture(GL_TEXTURE_2D, movie_out[k].tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, t->w, t->h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        glGenFramebuffers(1, &movie_out[k].fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, movie_out[k].fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, movie_out[k].tex, 0);
        movie_out[k].id = t->id, movie_out[k].w = t->w, movie_out[k].h = t->h;
        rre_log("gx-gl: movie pictures %dx%d smoothed\n", t->w, t->h);
    }
    movie_out[k].version = t->version;
    int scene = gx_scene;
    gx_scene = GX_SCENE_COPY;
    glBindFramebuffer(GL_FRAMEBUFFER, movie_out[k].fbo);
    glViewport(0, 0, t->w, t->h);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
#ifndef __vita__
    glDisable(GL_COLOR_LOGIC_OP);
#endif
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glUseProgram(movie_prog);
    glUniform4f(movie_size_loc, (float)t->w, (float)t->h, 1.0f / (float)t->w, 1.0f / (float)t->h);
    glBindTexture(GL_TEXTURE_2D, from);
    /* its sampling mode is otherwise set when it is drawn with, which it no longer is */
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    tparam_forget(from);
    static const float quad[8] = {-1, -1, 1, -1, -1, 1, 1, 1};
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    for (GLuint i = 1; i < 12; i++)
        glDisableVertexAttribArray(i);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, quad);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    gx_scene = scene;
    bind_efb();
    gl_state_unknown();
    return movie_out[k].tex;
}

/* Find the GL texture for texture map `map` (uploading new contents if needed) and
 * its sampling mode, without binding it: the batcher binds when it draws. */
static int bind_texture(int map, GxTexture *t, GLuint *name)
{
    if (bind_gpu_copy(map, t, name)) {
        t->mip = 0;
        return 1;
    }
    {
        int r = map < 4 ? map : 0x20 + map - 4;
        uint32_t addr = (gx.bp[0x94 + r] & 0xFFFFFF) << 5;
        for (int i = 0; i < GPU_COPIES; i++)
            if (gpu_copies[i].tex && gpu_copies[i].addr == addr) {
                gx_stats.gpu_copy_missed++;
                gx_stats.gpu_copy_missed_addr = addr;
                break;
            }
    }
    if (!gx_texture_get(map, t))
        return 0;
    if (!gltex[t->id])
        glGenTextures(1, &gltex[t->id]);
    *name = gltex[t->id];
    if (glver[t->id] != t->version) {
        batch_flush(); /* draws queued before this upload must see the old contents */
        int prev = gx_stage;
        gx_set_stage(GX_STAGE_UPLOAD);
        glActiveTexture(GL_TEXTURE0 + (GLenum)map);
        glBindTexture(GL_TEXTURE_2D, gltex[t->id]);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        GxpMark m = gxp_begin(GXP_TUPLOAD);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, t->w, t->h, 0, GL_RGBA, GL_UNSIGNED_BYTE, t->rgba);
        glmip[t->id] = gx_gl_mipmaps && pow2(t->w) && pow2(t->h) && (t->w > 1 || t->h > 1);
        if (glmip[t->id])
            glGenerateMipmap(GL_TEXTURE_2D);
        gxp_end(GXP_TUPLOAD, m);
        tparam_forget(gltex[t->id]);
        glver[t->id] = t->version;
        gx_stats.tex_uploads++;
        gx_set_stage(prev);
        gl_state_unknown(); /* the unit's binding changed */
    }
    if (!glmip[t->id])
        t->mip = 0;
    else if (!t->mip && t->linear)
        t->mip = 4; /* linear, blending levels */
    if (t->movie && gx_gl_movie_smooth) {
        *name = movie_texture(t, *name);
        t->linear = 1;
    }
    return 1;
}

/* ------------------------------------------------------------ init */

/* Called each time the EFB is bound, for the host (the Vita: vita/gl_vita.c). */
__attribute__((weak)) void rre_gl_efb_bound(void) {}

static int efb_part; /* texture copies made since the last display copy */

static void bind_efb(void)
{
    gx_scene = efb_part < GX_SCENE_EFB_LAST ? efb_part : GX_SCENE_EFB_LAST;
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    rre_gl_efb_bound();
    glViewport(0, 0, RW, RH);
}

static int copy_program(int e);

static int record_ok(const ShaderRecord *r)
{
    const ShaderKey *k = &r->key;
    if (r->copy != -1)
        return r->copy >= 0 && r->copy < 11;
    if (k->nstages < 1 || k->nstages > 16 || k->ntex > 8 || k->alpha_cmp[0] > 7 || k->alpha_cmp[1] > 7)
        return 0;
    for (int i = 0; i < 16; i++)
        if (k->swap[i / 4][i % 4] > 3)
            return 0;
    for (int s = 0; s < k->nstages; s++)
        if (k->st[s].tex_on && (k->st[s].texmap > 7 || k->st[s].texcoord >= k->ntex))
            return 0;
    return 1;
}

/* Host hook: `done` of `total` shaders are ready (the Vita draws a bar). Called
 * with 0, 0 once before that when there is a start-up picture to show. */
__attribute__((weak)) void rre_gl_prepare_progress(int done, int total) { (void)done, (void)total; }

/* Host hook: a picture to show while the game starts (RGBA, top row first,
 * malloc'd, freed here once uploaded), or NULL for none. */
__attribute__((weak)) uint8_t *rre_gl_boot_picture(int *w, int *h) { (void)w, (void)h; return NULL; }

static GLuint boot_tex;

/* The start-up picture over the whole of the display (sw x sh); 0 if there is none */
int gx_gl_draw_boot(int sw, int sh)
{
    if (!boot_tex)
        return 0;
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, sw, sh);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glUseProgram(present_prog);
    glUniform4f(present_rect_loc, 0.0f, 1.0f, 1.0f, -1.0f); /* the picture's top row at the top */
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, boot_tex);
    static const float quad[8] = {-1, -1, 1, -1, -1, 1, 1, 1};
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    for (GLuint i = 1; i < 12; i++)
        glDisableVertexAttribArray(i);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, quad);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    gl_state_unknown();
    return 1;
}

static void boot_picture_load(void)
{
    int w = 0, h = 0;
    uint8_t *px = rre_gl_boot_picture(&w, &h);
    if (!px)
        return;
    glGenTextures(1, &boot_tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, boot_tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    free(px);
    rre_gl_prepare_progress(0, 0);
    glDisable(GL_SCISSOR_TEST);
    bind_efb();
    gl_state_unknown();
}

/* Compile every remembered shader, before the game starts. */
static void prepare_shaders(void)
{
    if (!gx_gl_shader_list)
        return;
    static ShaderRecord rec[MAX_RECORDS];
    int n = 0, damaged = 0;
    FILE *f = fopen(gx_gl_shader_list, "rb");
    if (f) {
        ShaderListHeader h;
        if (fread(&h, sizeof h, 1, f) == 1 && !memcmp(&h, &list_header, sizeof h)) {
            size_t got = fread(rec, 1, sizeof rec, f);
            damaged = got % sizeof rec[0] != 0; /* cut-off write */
            for (size_t i = 0; i < got / sizeof rec[0]; i++)
                if (record_ok(&rec[i]))
                    rec[n++] = rec[i];
                else
                    damaged = 1;
        }
        fclose(f);
    }
    nrecords = n; /* 0: the next new shader starts the file afresh */
    if (damaged && n && !write_records("wb", rec, n))
        gx_gl_shader_list = NULL;
    if (!n) {
        rre_log("gx-gl: no shaders remembered yet\n");
        return;
    }
    uint64_t t0 = ppc_timebase();
    preparing = 1;
    for (int i = 0; i < n; i++) {
        rre_gl_prepare_progress(i, n);
        if (rec[i].copy >= 0)
            copy_program(rec[i].copy);
        else
            get_program(&rec[i].key);
    }
    rre_gl_prepare_progress(n, n);
    preparing = 0;
    glDisable(GL_SCISSOR_TEST); /* the hook drew on the display */
    bind_efb();
    gl_state_unknown();
    rre_log("gx-gl: prepared %d remembered shaders in %.1f s\n", n, (double)(ppc_timebase() - t0) / 40.5e6);
}

/* The choices are none and crt (an older filter.txt's "both" is crt, "smooth" none);
 * the edge smoothing pass (mode bit 0) is kept but no longer offered. */
static int filter_mode_of(const char *f)
{
    if (!f)
        return 0;
    return strstr(f, "crt") || strstr(f, "both") ? 2 : 0;
}
const char *gx_gl_filter_name(int mode)
{
    static const char *names[4] = {"none", "smooth", "crt", "both"};
    return names[mode & 3];
}
int gx_gl_next_filter(void)
{
    int m = gx_gl_filter_mode == 2 ? 0 : 2; /* none <-> crt */
    gx_gl_filter_mode = m;
    return m;
}

/* The screen filter's program for a mode, compiled the first time (0: none or failed) */
static GLuint screen_get(int mode)
{
    mode &= 3;
    if (!mode || screen_tried[mode])
        return screen_progs[mode];
    screen_tried[mode] = 1;
    int smooth = mode & 1, crt = mode & 2;
    static const char *vs = GLSL_HEADER "attribute vec2 a_pos;\nuniform vec4 u_rect;\nuniform vec2 u_size;\n"
                                        "varying vec2 v_uv;\nvarying vec2 v_scr;\n"
                                        "void main() {\n  vec2 q = a_pos * 0.5 + 0.5;\n  v_uv = u_rect.xy + q * u_rect.zw;\n"
                                        "  v_scr = q * u_size;\n  gl_Position = vec4(a_pos, 0.0, 1.0);\n}\n";
    char fs[2600];
    snprintf(fs, sizeof fs,
             GLSL_HEADER "uniform sampler2D u_efb;\nuniform vec2 u_texel;\nvarying vec2 v_uv;\nvarying vec2 v_scr;\n"
             "float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }\n"
             "vec3 at(vec2 d) { return texture2D(u_efb, v_uv + d).rgb; }\n"
             "void main() {\n"
             "  vec3 c = at(vec2(0.0));\n"
             "%s%s"
             "  gl_FragColor = vec4(c, 1.0);\n}\n",
             smooth ?
             /* the four neighbours; their spread says whether this is an edge */
             "  float lc = luma(c);\n"
             "  float ln = luma(at(vec2(0.0, u_texel.y))), ls = luma(at(vec2(0.0, -u_texel.y)));\n"
             "  float le = luma(at(vec2(u_texel.x, 0.0))), lw = luma(at(vec2(-u_texel.x, 0.0)));\n"
             "  float lo = min(lc, min(min(ln, ls), min(le, lw))), hi = max(lc, max(max(ln, ls), max(le, lw)));\n"
             "  if (hi - lo > max(0.05, hi * 0.15)) {\n"
             /* along the edge: across the brightness gradient */
             "    vec2 g = vec2(le - lw, ln - ls);\n"
             "    vec2 d = vec2(-g.y, g.x) / max(max(abs(g.x), abs(g.y)), 0.0001) * u_texel;\n"
             "    vec3 a = 0.5 * (at(-0.5 * d) + at(0.5 * d));\n"
             "    vec3 b = 0.5 * a + 0.25 * (at(-1.5 * d) + at(1.5 * d));\n"
             "    float lb = luma(b);\n"
             "    c = (lb < lo || lb > hi) ? a : b;\n"
             "  }\n" : "",
             crt ?
             /* 1 on even screen rows, 0 on odd ones (rows are at k + 0.5) */
             "  float r = 0.5 + 0.5 * cos(3.14159265 * (v_scr.y - 0.5));\n"
             "  c = min(c * mix(0.78, 1.12, r), vec3(1.0));\n" : "");
    GLuint p = link_program(vs, fs, 0);
    if (!p) {
        rre_log("gx-gl: screen filter %s failed to compile; none\n", gx_gl_filter_name(mode));
        return 0;
    }
    screen_rect[mode] = glGetUniformLocation(p, "u_rect");
    screen_texel[mode] = glGetUniformLocation(p, "u_texel");
    screen_size[mode] = glGetUniformLocation(p, "u_size");
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "u_efb"), 0);
    screen_progs[mode] = p;
    rre_log("gx-gl: screen filter %s ready\n", gx_gl_filter_name(mode));
    return p;
}
static void screen_init(void)
{
    if (gx_gl_filter_mode < 0)
        gx_gl_filter_mode = filter_mode_of(gx_gl_filter);
    rre_log("gx-gl: screen filter: %s\n", gx_gl_filter_name(gx_gl_filter_mode));
    screen_get(gx_gl_filter_mode);
}

int gx_gl_init(void)
{
#ifndef __vita__
    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK) {
        rre_log("gx-gl: glewInit failed\n");
        return 0;
    }
    if (!GLEW_VERSION_2_1 || !(GLEW_ARB_framebuffer_object || GLEW_EXT_framebuffer_object || GLEW_VERSION_3_0)) {
        rre_log("gx-gl: need OpenGL 2.1 with framebuffer objects\n");
        return 0;
    }
    rre_log("gx-gl: %s / %s\n", (const char *)glGetString(GL_RENDERER), (const char *)glGetString(GL_VERSION));
#endif
    const char *e = getenv("RRE_GX_CULL_FLIP");
    cull_flip = e && *e == '1';
    e = getenv("RRE_TEV_EXACT");
    if (e && *e == '1')
        gx_gl_exact_tev = 1;
    rre_log("gx-gl: %s shaders\n", gx_gl_exact_tev ? "exact" : "short");

    S4 = (int)(gx_gl_scale * 4.0f + 0.5f);
    S4 = S4 < 4 ? 4 : S4 > 16 ? 16 : S4;
retry:
    glGenTextures(1, &efb_tex);
    glBindTexture(GL_TEXTURE_2D, efb_tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, RW, RH, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glGenRenderbuffers(1, &efb_depth);
    glBindRenderbuffer(GL_RENDERBUFFER, efb_depth);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, RW, RH);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, efb_tex, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, efb_depth);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        rre_log("gx-gl: EFB framebuffer incomplete at %dx%d\n", RW, RH);
        if (S4 == 4)
            return 0;
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &fbo);
        glDeleteRenderbuffers(1, &efb_depth);
        glDeleteTextures(1, &efb_tex);
        S4 = 4;
        goto retry;
    }
    rre_log("gx-gl: drawing at %gx scale (%dx%d); texture mip levels %s\n", S4 / 4.0, RW, RH,
            gx_gl_mipmaps ? "on" : "off");
    glGenTextures(1, &disp_tex);
    glBindTexture(GL_TEXTURE_2D, disp_tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, RW, RH, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glGenFramebuffers(1, &disp_fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, disp_fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, disp_tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        rre_log("gx-gl: display framebuffer incomplete; presenting at each copy\n");
        present_defer = 0;
    }
    present_src = efb_tex;
    bind_efb();
    glClearColor(0, 0, 0, 0);
    glClearDepth(1.0);
    glDepthMask(GL_TRUE);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glFrontFace(GL_CCW);

    static const char *pvs = GLSL_HEADER "attribute vec2 a_pos;\nuniform vec4 u_rect;\nvarying vec2 v_uv;\n"
                                         "void main() {\n  v_uv = u_rect.xy + (a_pos * 0.5 + 0.5) * u_rect.zw;\n"
                                         "  gl_Position = vec4(a_pos, 0.0, 1.0);\n}\n";
    static const char *pfs = GLSL_HEADER "uniform sampler2D u_efb;\nvarying vec2 v_uv;\n"
                                         "void main() { gl_FragColor = vec4(texture2D(u_efb, v_uv).rgb, 1.0); }\n";
    present_prog = link_program(pvs, pfs, 0);
    if (!present_prog)
        return 0;
    present_rect_loc = glGetUniformLocation(present_prog, "u_rect");
    glUseProgram(present_prog);
    glUniform1i(glGetUniformLocation(present_prog, "u_efb"), 0);
    screen_init();

    static const char *cvs = GLSL_HEADER "attribute vec2 a_pos;\nuniform float u_z;\n"
                                         "void main() { gl_Position = vec4(a_pos, u_z, 1.0); }\n";
    static const char *cfs = GLSL_HEADER "uniform vec4 u_color;\nvoid main() { gl_FragColor = u_color; }\n";
    clear_prog = link_program(cvs, cfs, 0);
    if (!clear_prog)
        return 0;
    clear_z_loc = glGetUniformLocation(clear_prog, "u_z");
    clear_color_loc = glGetUniformLocation(clear_prog, "u_color");
    boot_picture_load();
    movie_init();
    prepare_shaders();
    return 1;
}

/* Clear part of the EFB by drawing a quad, rather than glClear: vitaGL's glClear
 * uses a built-in shader that ignores glColorMask, so an alpha-only clear (which
 * the game does after its full-screen copies in races) wiped the colour too and the
 * 3D scene went black. A quad honours the masks the same way on every GL. */
static void clear_rect(int x, int y, int w, int h, int color, int alpha, int depth, const float rgba[4], float z)
{
    glEnable(GL_SCISSOR_TEST);
    int by = EFB_H - y - h;
    glScissor(SC(x), SC(by), SC(x + w) - SC(x), SC(by + h) - SC(by));
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
#ifndef __vita__
    glDisable(GL_COLOR_LOGIC_OP);
#endif
    glColorMask(color, color, color, alpha);
    if (depth) {
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_ALWAYS);
        glDepthMask(GL_TRUE);
    } else {
        glDisable(GL_DEPTH_TEST);
    }
    glUseProgram(clear_prog);
    glUniform1f(clear_z_loc, z * 2.0f - 1.0f);
    glUniform4f(clear_color_loc, rgba[0], rgba[1], rgba[2], rgba[3]);
    static const float quad[8] = {-1, -1, 1, -1, -1, 1, 1, 1};
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    for (GLuint i = 1; i < 12; i++)
        glDisableVertexAttribArray(i);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, quad);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
}

/* ------------------------------------------------------------ drawing */

typedef struct {
    float pos[4], c0[4], c1[4], t[8][3];
} GlVert;

static GlVert *gv;
static int gv_cap;

static GlVert *verts_reserve(int n)
{
    if (n > gv_cap) {
        gv_cap = n * 2;
        gv = realloc(gv, sizeof *gv * (size_t)gv_cap);
    }
    return gv;
}

/* GX clip space -> GL clip space (see the file comment). */
typedef struct {
    float ax, bx, ay, by, az, bz;
} ClipMap;

static ClipMap clip_map(void)
{
    float off_x = (float)((int)(gx.bp[0x59] & 0x3FF) * 2 - 342);
    float off_y = (float)((int)((gx.bp[0x59] >> 10) & 0x3FF) * 2 - 342);
    float wd = gx_xf_float(0x101A), ht = gx_xf_float(0x101B), zr = gx_xf_float(0x101C);
    float xo = gx_xf_float(0x101D) - 342.0f - off_x, yo = gx_xf_float(0x101E) - 342.0f - off_y;
    float fz = gx_xf_float(0x101F);
    ClipMap m;
    m.ax = 2.0f * xo / EFB_W - 1.0f, m.bx = 2.0f * wd / EFB_W;
    m.ay = 1.0f - 2.0f * yo / EFB_H, m.by = -2.0f * ht / EFB_H;
    m.az = 2.0f * fz / 16777215.0f - 1.0f, m.bz = 2.0f * zr / 16777215.0f;
    return m;
}

static void convert(const ClipMap *m, const GxVert *v, GlVert *o, int ntex)
{
    float w = v->pos[3];
    o->pos[0] = m->ax * w + m->bx * v->pos[0];
    o->pos[1] = m->ay * w + m->by * v->pos[1];
    o->pos[2] = m->az * w + m->bz * v->pos[2];
    o->pos[3] = w;
    for (int c = 0; c < 4; c++) /* pack() turns these back into the same bytes */
        o->c0[c] = v->cb[0][c], o->c1[c] = v->cb[1][c];
    memcpy(o->t, v->tex, sizeof(float) * 3 * (size_t)ntex);
}

/* A line or point as a screen-aligned quad (two triangles), in GL clip space. */
static int expand_quad(const GlVert *a, const GlVert *b, float half_px, int point, GlVert *out)
{
    if (a->pos[3] <= 0 || b->pos[3] <= 0)
        return 0;
    float ax = a->pos[0] / a->pos[3] * EFB_W, ay = a->pos[1] / a->pos[3] * EFB_H;
    float bx = b->pos[0] / b->pos[3] * EFB_W, by = b->pos[1] / b->pos[3] * EFB_H;
    float ox[4], oy[4]; /* pixel offsets for corners: a-, a+, b+, b- */
    if (point) {
        float h = half_px * 2; /* NDC spans 2 units per EFB size */
        float px[4] = {-h, -h, h, h}, py[4] = {-h, h, h, -h};
        memcpy(ox, px, sizeof ox), memcpy(oy, py, sizeof oy);
    } else if (fabsf(bx - ax) >= fabsf(by - ay)) {
        float h = half_px * 2;
        float px[4] = {0, 0, 0, 0}, py[4] = {-h, h, h, -h};
        memcpy(ox, px, sizeof ox), memcpy(oy, py, sizeof oy);
    } else {
        float h = half_px * 2;
        float px[4] = {-h, h, h, -h}, py[4] = {0, 0, 0, 0};
        memcpy(ox, px, sizeof ox), memcpy(oy, py, sizeof oy);
    }
    GlVert q[4] = {*a, *a, *b, *b};
    for (int i = 0; i < 4; i++) {
        q[i].pos[0] += ox[i] / EFB_W * q[i].pos[3];
        q[i].pos[1] += oy[i] / EFB_H * q[i].pos[3];
    }
    out[0] = q[0], out[1] = q[1], out[2] = q[2];
    out[3] = q[0], out[4] = q[2], out[5] = q[3];
    return 6;
}

/*
 * Batching. GX draws are small (a race frame has ~7000), and each GL draw call
 * costs a lot more on vitaGL than the drawing itself. Vertices are already
 * transformed on the CPU, so matrix changes don't matter to GL: consecutive draws
 * whose GL state is the same (program, uniforms, textures and their sampling,
 * cull, scissor, depth, colour mask, blending) go out as one triangle list. The
 * state is a plain struct, compared whole; everything that does other GL work
 * (EFB copies, clears, presenting, texture uploads, shader compiles) flushes the
 * queued batch first and marks the GL state unknown afterwards.
 */
typedef struct {
    Program *p;
    GLuint tex[8];
    uint8_t tparam[8];  /* wrap_s | wrap_t << 2 | linear << 4 | mip << 5 (GxTexture.mip) */
    uint8_t cull;       /* 0 off, 1 front, 2 back, 3 both */
    uint8_t depth_on, depth_func, depth_mask;
    uint8_t cmask;      /* bit 0 rgb, bit 1 alpha */
    uint8_t blend;      /* 0 off, 1 add, 2 reverse subtract */
    uint8_t logic;      /* 0 none, else GX logic op + 1 (not on the Vita) */
    uint8_t pad;
    uint32_t bsrc, bdst;
    int32_t sc[4];
    Uniforms u;
} DrawState;

static void compute_state(DrawState *s, int is_tri)
{
    /* cull */
    int cull = (int)((gx.bp[0x00] >> 14) & 3);
    if (is_tri && cull != 0) {
        /* The clip map keeps on-screen orientation, and GX mode 1 drops triangles that are
         * counter-clockwise on screen (y down), i.e. GL front faces (CCW, y up). */
        int front = cull == 1;
        if (cull_flip)
            front = !front;
        s->cull = cull == 3 ? 3 : front ? 1 : 2;
    }
    /* scissor */
    float off_x = (float)((int)(gx.bp[0x59] & 0x3FF) * 2 - 342);
    float off_y = (float)((int)((gx.bp[0x59] >> 10) & 0x3FF) * 2 - 342);
    uint32_t tl = gx.bp[0x20], br = gx.bp[0x21];
    int x0 = (int)((tl >> 12) & 0x7FF) - 342 - (int)off_x, y0 = (int)(tl & 0x7FF) - 342 - (int)off_y;
    int x1 = (int)((br >> 12) & 0x7FF) - 342 - (int)off_x, y1 = (int)(br & 0x7FF) - 342 - (int)off_y;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > EFB_W - 1) x1 = EFB_W - 1;
    if (y1 > EFB_H - 1) y1 = EFB_H - 1;
    if (!(x1 < x0 || y1 < y0)) {
        s->sc[0] = x0, s->sc[1] = EFB_H - 1 - y1, s->sc[2] = x1 - x0 + 1, s->sc[3] = y1 - y0 + 1;
    }
    /* depth */
    uint32_t zm = gx.bp[0x40];
    if (zm & 1) {
        s->depth_on = 1;
        s->depth_func = (uint8_t)((zm >> 1) & 7);
        s->depth_mask = (uint8_t)((zm >> 4) & 1);
    }
    /* blending */
    uint32_t b = gx.bp[0x41];
    int dst_alpha = (gx.bp[0x43] & 7) == 1;
    s->cmask = (uint8_t)(((b >> 3) & 1) | ((b >> 4) & 1) << 1);
    if (b & 1) {
        if (b & (1u << 11)) {
            s->blend = 2;
            s->bsrc = GL_ONE, s->bdst = GL_ONE;
        } else {
            static const GLenum sf[8] = {GL_ZERO, GL_ONE, GL_DST_COLOR, GL_ONE_MINUS_DST_COLOR, GL_SRC_ALPHA,
                                         GL_ONE_MINUS_SRC_ALPHA, GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA};
            static const GLenum df[8] = {GL_ZERO, GL_ONE, GL_SRC_COLOR, GL_ONE_MINUS_SRC_COLOR, GL_SRC_ALPHA,
                                         GL_ONE_MINUS_SRC_ALPHA, GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA};
            int sfi = (int)((b >> 8) & 7), dfi = (int)((b >> 5) & 7);
            GLenum gs = sf[sfi], gd = df[dfi];
            if (!dst_alpha) { /* no alpha in the EFB: destination alpha reads as 1 */
                if (sfi == 6) gs = GL_ONE;
                if (sfi == 7) gs = GL_ZERO;
                if (dfi == 6) gd = GL_ONE;
                if (dfi == 7) gd = GL_ZERO;
            }
            s->blend = 1;
            s->bsrc = gs, s->bdst = gd;
        }
    } else {
#ifndef __vita__
        int op = (int)((b >> 12) & 15);
        if ((b & 2) && op != 3)
            s->logic = (uint8_t)(op + 1);
#endif
    }
}

static DrawState cur;  /* GL state as last set by the batcher */
static int cur_valid;
static GLuint unit_tex[8];
static int attr_ntex = -1;

static void gl_state_unknown(void)
{
    cur_valid = 0;
    cur_prog = 0;
    attr_ntex = -1;
    memset(unit_tex, 0, sizeof unit_tex);
}

static void apply_fixed(const DrawState *s);
static void apply_textures(const DrawState *s);

static void apply_state(const DrawState *s)
{
    Program *p = s->p;
    if (p->prog != cur_prog) {
        glUseProgram(p->prog);
        cur_prog = p->prog;
    }
    if (!p->last_valid || memcmp(&p->last, &s->u, sizeof s->u)) {
        int ns = p->key.nstages;
        if (p->fast) {
            float fr[8][4], fk[16][4], fa[4], ts[FAST_VARY][4];
            fast_uniforms(&p->plan, &s->u, ns, fr, fk, fa, ts);
            if (p->u_fr >= 0)
                glUniform4fv(p->u_fr, 8, fr[0]);
            if (p->u_fk >= 0)
                glUniform4fv(p->u_fk, ns, fk[0]);
            if (p->u_fa >= 0)
                glUniform4fv(p->u_fa, 1, fa);
            if (p->u_ts >= 0)
                glUniform4fv(p->u_ts, FAST_VARY, ts[0]);
        } else {
            glUniform4fv(p->u_reg, 4, &s->u.reg[0][0]);
            glUniform4fv(p->u_kon, ns, &s->u.kon[0][0]);
            glUniform2fv(p->u_tsc, ns, &s->u.tsc[0][0]);
            glUniform2f(p->u_aref, s->u.aref[0], s->u.aref[1]);
            glUniform1f(p->u_calpha, s->u.calpha);
        }
        p->last = s->u;
        p->last_valid = 1;
    }
    apply_textures(s);
    apply_fixed(s);
}

/* Its textures bound, with their sampling modes */
static void apply_textures(const DrawState *s)
{
    for (int m = 0; m < 8; m++) {
        GLuint t = s->tex[m];
        if (!t)
            continue;
        int bind = unit_tex[m] != t;
        int param = t >= TPARAM_NAMES || tparam_cache[t] != s->tparam[m] + 1;
        if (!bind && !param)
            continue;
        glActiveTexture(GL_TEXTURE0 + (GLenum)m);
        if (bind) {
            glBindTexture(GL_TEXTURE_2D, t);
            unit_tex[m] = t;
#ifdef __vita__
            rre_direct_bound(t);
#endif
        }
        if (param) {
            static const GLint wrap[4] = {GL_CLAMP_TO_EDGE, GL_REPEAT, GL_MIRRORED_REPEAT, GL_CLAMP_TO_EDGE};
            int tp = s->tparam[m];
            static const GLint minmip[4] = {GL_NEAREST_MIPMAP_NEAREST, GL_LINEAR_MIPMAP_NEAREST,
                                            GL_NEAREST_MIPMAP_LINEAR, GL_LINEAR_MIPMAP_LINEAR};
            GLint filt = (tp >> 4) & 1 ? GL_LINEAR : GL_NEAREST;
            int mip = (tp >> 5) & 7;
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrap[tp & 3]);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrap[(tp >> 2) & 3]);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, mip ? minmip[(mip - 1) & 3] : filt);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filt);
            if (t < TPARAM_NAMES)
                tparam_cache[t] = (uint8_t)(tp + 1);
        }
    }
}

/* The state that isn't the program's or its textures' */
static void apply_fixed(const DrawState *s)
{
    int all = !cur_valid;
    if (all || s->cull != cur.cull) {
        if (!s->cull) {
            glDisable(GL_CULL_FACE);
        } else {
            glEnable(GL_CULL_FACE);
            glCullFace(s->cull == 3 ? GL_FRONT_AND_BACK : s->cull == 1 ? GL_FRONT : GL_BACK);
        }
    }
    if (all)
        glEnable(GL_SCISSOR_TEST);
    if (all || memcmp(s->sc, cur.sc, sizeof s->sc))
        glScissor(SC(s->sc[0]), SC(s->sc[1]), SC(s->sc[0] + s->sc[2]) - SC(s->sc[0]),
                  SC(s->sc[1] + s->sc[3]) - SC(s->sc[1]));
    if (all || s->depth_on != cur.depth_on || s->depth_func != cur.depth_func || s->depth_mask != cur.depth_mask) {
        static const GLenum zf[8] = {GL_NEVER, GL_LESS, GL_EQUAL, GL_LEQUAL, GL_GREATER, GL_NOTEQUAL, GL_GEQUAL, GL_ALWAYS};
        if (s->depth_on) {
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(zf[s->depth_func & 7]);
            glDepthMask(s->depth_mask ? GL_TRUE : GL_FALSE);
        } else {
            glDisable(GL_DEPTH_TEST);
        }
    }
    if (all || s->cmask != cur.cmask) {
        GLboolean c = (s->cmask & 1) ? GL_TRUE : GL_FALSE;
        glColorMask(c, c, c, (s->cmask & 2) ? GL_TRUE : GL_FALSE);
    }
    if (all || s->blend != cur.blend || s->bsrc != cur.bsrc || s->bdst != cur.bdst || s->logic != cur.logic) {
        if (s->blend) {
            glEnable(GL_BLEND);
            glBlendEquation(s->blend == 2 ? GL_FUNC_REVERSE_SUBTRACT : GL_FUNC_ADD);
            glBlendFunc(s->bsrc, s->bdst);
        } else {
            glDisable(GL_BLEND);
        }
#ifndef __vita__
        if (s->logic) {
            static const GLenum lo[16] = {GL_CLEAR, GL_AND, GL_AND_REVERSE, GL_COPY, GL_AND_INVERTED, GL_NOOP,
                                          GL_XOR, GL_OR, GL_NOR, GL_EQUIV, GL_INVERT, GL_OR_REVERSE,
                                          GL_COPY_INVERTED, GL_OR_INVERTED, GL_NAND, GL_SET};
            glEnable(GL_COLOR_LOGIC_OP);
            glLogicOp(lo[s->logic - 1]);
        } else {
            glDisable(GL_COLOR_LOGIC_OP);
        }
#endif
    }
    cur = *s;
    cur_valid = 1;
}

/* The queued batch: packed vertices (position 4 floats, two colours as 4 bytes
 * each, the matrix's first row in u_pal as a byte and 3 spare, then 3 floats per
 * texture coordinate), drawn as one triangle list. */
#define VTX_HDR 28
#define BATCH_MAX_VERTS 32768
static DrawState bstate;
/* Batches are indexed: each vertex is packed once and strips, fans and quads
 * become triangles through 16-bit indices (they used to copy the whole vertex
 * three times per triangle). */
static uint8_t *bbuf;
static uint16_t *bidx;
/* Where batches are put together: BSEGS pieces used in turn, each once the jobs
 * (gx_jobs.c) that were left when it was last full are finished. A batch is in one
 * piece; one too large for that has a buffer of its own (big). */
#define BSEGS 8
#define BSEGS_CHIP 32 /* 5 MB: some 4 of a race's pictures; the chip is at most 3 behind */
#define BSEG_BYTES (128 << 10)
#define BSEG_IDX (16 << 10)
static uint8_t *bseg_v;  /* bsegs * BSEG_BYTES */
static uint16_t *bseg_i; /* bsegs * BSEG_IDX */
static uint32_t bseg_jobs[BSEGS_CHIP];
/* On the Vita the pieces are memory the graphics chip reads (bchip), so a batch isn't
 * copied again to be drawn; each is used again once the chip has also read the scene
 * that was being made when it was last full. */
static int bsegs = BSEGS, bchip;
#ifdef __vita__
static unsigned bseg_scene[BSEGS_CHIP];
static uint8_t bseg_used[BSEGS_CHIP];
#endif
static int bseg, bseg_at, bseg_iat; /* the piece in use and how much of it is */
static int bbig;                    /* the batch is in the big buffer */
static uint32_t bfirst;             /* the batch's first job */
static int bcount, bicount, bstride, bntex;
static uint32_t bserial; /* state_serial of bstate (batch_reserve) */

/*
 * The batch's matrices (PAL_MAX). A vertex whose position the GPU transforms is
 * sent as it was loaded, with its matrix's first row in u_pal as the fourth
 * component; the matrix (gx_xform_clip_matrix) includes the projection and the
 * GL clip mapping. The game loads a matrix for nearly every draw, so each draw
 * adds an entry, kept while the matrix, the projection and the viewport stay the
 * same (pal_src: the 12 XF words it came from).
 */
static float pal[PAL_MAX][16] = {{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}};
static uint32_t pal_src[PAL_MAX][12];
static int pal_n = 1;
static int pal_slot[64];      /* entry last made for each matrix slot, valid while... */
static uint32_t pal_slot_ep[64], pal_ep = 1; /* ...its epoch is pal_ep */
static uint32_t pal_key_reg, pal_key_bp59;

static void pal_reset(void)
{
    pal_n = 1;
    pal_ep++;
}


/*
 * RRE_TEV_CHECK=1 (PC): in one race picture of 60, each batch is first drawn with a
 * program that computes a pixel both ways and keeps it only if a channel differs by
 * more than a limit (nothing is written; the pixels kept are counted). Limits: 1.5,
 * 2.5 and 4.5 steps of 255, and "the alpha test decides otherwise".
 */
#ifndef __vita__
extern volatile uint64_t rre_race_passes;
static int tev_check = -1;
static void tev_check_draw(const Program *p, int npal)
{
    static struct { const Program *p; ShaderKey k; GLuint prog; uint64_t n[5]; float aref[2]; } T[MAX_PROGRAMS];
    static int nt;
    static uint64_t last_picture, pictures;
    if (gx_stats.xfb_copies != last_picture) {
        last_picture = gx_stats.xfb_copies;
        if (++pictures % 4 == 0) {
            uint64_t t[5] = {0};
            for (int i = 0; i < nt; i++)
                for (int j = 0; j < 5; j++)
                    t[j] += T[i].n[j];
            rre_log("tev-check: %llu pictures, %.1f Mpx: more than 1 step off %.3f%%, 2 steps %.3f%%, 4 steps %.4f%%, alpha test %.4f%%\n",
                    (unsigned long long)pictures, (double)t[0] / 1e6, (double)t[1] * 100.0 / (double)t[0],
                    (double)t[2] * 100.0 / (double)t[0], (double)t[3] * 100.0 / (double)t[0], (double)t[4] * 100.0 / (double)t[0]);
            for (int i = 0; i < nt; i++)
                if (T[i].n[2] * 2000 > t[0] || T[i].n[3] * 10000 > t[0] || T[i].n[4] * 10000 > t[0]) {
                    char d[600] = "";
                    int l = 0;
                    for (int s = 0; s < T[i].k.nstages && l < 500; s++)
                        l += snprintf(d + l, sizeof d - (size_t)l, " %06X/%06X%s", (unsigned)T[i].k.st[s].cenv,
                                      (unsigned)T[i].k.st[s].aenv, T[i].k.st[s].tex_on ? "t" : "");
                    rre_log("tev-check:  %.2f Mpx: 1 step %llu, 2 %llu, 4 %llu, test %llu (alpha test %d%d%d, last %.0f %.0f):%s\n",
                            (double)T[i].n[0] / 1e6, (unsigned long long)T[i].n[1], (unsigned long long)T[i].n[2],
                            (unsigned long long)T[i].n[3], (unsigned long long)T[i].n[4], T[i].k.alpha_cmp[0],
                            T[i].k.alpha_logic, T[i].k.alpha_cmp[1], (double)T[i].aref[0], (double)T[i].aref[1], d);
                }
        }
    }
    int i = 0;
    while (i < nt && memcmp(&T[i].k, &p->key, sizeof p->key))
        i++;
    if (i == nt) {
        static char vs[8192], fast_vs[4096], exact[65536];
        const FastPlan *f = &p->plan;
        gen_fast(&p->key, f, fast_vs, sizeof fast_vs);
        gen_shaders(&p->key, vs, sizeof vs);
        char *end = strstr(src, "  vec4 o = vec4("), *m = strstr(src, "void main() {");
        end = strchr(end, '\n') + 1;
        snprintf(exact, sizeof exact, "%.*svec4 tev_exact() {%.*s  return o;\n}\n", (int)(m - src), src,
                 (int)(end - m) - 13, m + 13);
        char *vm = strstr(vs, "void main() {"), tail[4096];
        snprintf(tail, sizeof tail, "%s", vm);
        size_t l = (size_t)(vm - vs);
        l += (size_t)snprintf(vs + l, sizeof vs - l, "uniform vec4 u_ts[8];\nvarying vec4 v_f0;\nvarying vec4 v_f1;\n");
        for (int t = 0; t < f->n; t++)
            l += (size_t)snprintf(vs + l, sizeof vs - l, "varying vec3 v_u%d;\n", t);
        tail[strlen(tail) - 2] = 0; /* its closing brace */
        snprintf(vs + l, sizeof vs - l, "%s%s", tail, strstr(fast_vs, "  v_f0 = "));
        src_len = 0;
        P("%s", exact);
        gen_fast_uniforms(f);
        P("uniform float u_lim;\nvoid main() {\n  vec4 e = tev_exact();\n");
        gen_fast_body(&p->key, f);
        char e0[64], e1[64], test[160];
        static const char *logic[4] = {"&&", "||", "!=", "=="};
        P("  bool te = (%s %s %s);\n", cmp_expr(p->key.alpha_cmp[0], "e.a", "u_aref.x", e0, sizeof e0),
          logic[p->key.alpha_logic & 3], cmp_expr(p->key.alpha_cmp[1], "e.a", "u_aref.y", e1, sizeof e1));
        P("  bool tf = %s;\n  if (!te && !tf) discard;\n", fast_alpha_test(&p->key, test, sizeof test));
        P("  vec4 d = abs(e - o * 255.0);\n  float x = te != tf ? 1000.0 : max(max(d.r, d.g), max(d.b, d.a));\n"
          "  if (x <= u_lim) discard;\n  gl_FragColor = vec4(1.0);\n}\n");
        T[i].k = p->key, T[i].p = p;
        T[i].prog = link_program(vs, src, p->key.ntex);
        nt++;
    }
    if (!T[i].prog)
        return;
    GLuint g = T[i].prog;
    glUseProgram(g);
    float fr[8][4], fk[16][4], fa[4], ts[FAST_VARY][4];
    const Uniforms *u = &p->last;
    const int ns = p->key.nstages;
    fast_uniforms(&p->plan, u, ns, fr, fk, fa, ts);
    glUniform4fv(glGetUniformLocation(g, "u_fr"), 8, fr[0]);
    glUniform4fv(glGetUniformLocation(g, "u_fk"), ns, fk[0]);
    glUniform4fv(glGetUniformLocation(g, "u_fa"), 1, fa);
    glUniform4fv(glGetUniformLocation(g, "u_ts"), FAST_VARY, ts[0]);
    glUniform4fv(glGetUniformLocation(g, "u_reg"), 4, &u->reg[0][0]);
    glUniform4fv(glGetUniformLocation(g, "u_kon"), ns, &u->kon[0][0]);
    glUniform2fv(glGetUniformLocation(g, "u_tsc"), ns, &u->tsc[0][0]);
    glUniform2f(glGetUniformLocation(g, "u_aref"), u->aref[0], u->aref[1]);
    T[i].aref[0] = u->aref[0], T[i].aref[1] = u->aref[1];
    glUniform4fv(glGetUniformLocation(g, "u_pal"), npal * 4, pal[0]);
    for (int m = 0; m < 8; m++) {
        char name[16];
        snprintf(name, sizeof name, "u_tex%d", m);
        glUniform1i(glGetUniformLocation(g, name), m);
    }
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glDepthMask(GL_FALSE);
    static GLuint q;
    if (!q)
        glGenQueries(1, &q);
    static const float lim[5] = {-1.0f, 1.5f, 2.5f, 4.5f, 900.0f};
    for (int j = 0; j < 5; j++) {
        glUniform1f(glGetUniformLocation(g, "u_lim"), lim[j]);
        glBeginQuery(GL_SAMPLES_PASSED, q);
        glDrawElements(GL_TRIANGLES, bicount, GL_UNSIGNED_SHORT, bidx);
        glEndQuery(GL_SAMPLES_PASSED);
        GLuint r = 0;
        glGetQueryObjectuiv(q, GL_QUERY_RESULT, &r);
        T[i].n[j] += r;
    }
    cur_valid = 0, cur_prog = 0; /* put everything back */
    apply_state(&bstate);
    glUniform4fv(p->u_pal, npal * 4, pal[0]);
}
#endif

#ifdef __vita__
/* For vita/draw_vita.c: a batch's uniforms as its short shader takes them */
void gx_gl_direct_uniforms(const RreDirectDraw *a, float fr[8][4], float fk[16][4], float fa[4], float ts[8][4])
{
    const Program *p = a->program;
    fast_uniforms(&p->plan, &p->direct_last, p->key.nstages, fr, fk, fa, ts);
}

/* The batch as draw_vita.c wants it */
static RreDirectDraw direct_batch(Program *p)
{
    if (!p->direct || memcmp(&p->direct_last, &bstate.u, sizeof bstate.u)) {
        p->direct_last = bstate.u;
        rre_direct_uniforms(p->direct);
    }
    return (RreDirectDraw){.program = p, .nstages = p->key.nstages, .tex = bstate.tex,
                           .blend = !bstate.blend ? bstate.cmask : bstate.cmask | (uint32_t)bstate.blend << 2 |
                                    (bstate.bsrc & 0x3FFF) << 4 | (bstate.bdst & 0x3FFF) << 18,
                           .pal = pal[0], .npal = pal_n, .verts = bbuf, .stride = (uint32_t)bstride,
                           .nv = bcount, .idx = bidx, .ni = bicount, .in_place = bchip && !bbig,
                           .first_job = bfirst};
}

/* Draws the batch without vitaGL if it can (1). 0: vitaGL is to draw it; -1: and what it
 * sets compared */
static int batch_direct(const RreDirectDraw *a, Program *p)
{
    int r = rre_direct_ready(p->direct, a);
    if (r <= 0)
        return r;
    for (int m = 0; m < 8; m++) { /* a new texture or sampling mode is set through GL first */
        const GLuint t = bstate.tex[m];
        if (t && (t >= TPARAM_NAMES || tparam_cache[t] != bstate.tparam[m] + 1 || !rre_direct_knows(t))) {
            if (t < TPARAM_NAMES && !rre_direct_knows(t))
                unit_tex[m] = 0; /* bound again, to learn where vitaGL keeps it */
            apply_textures(&bstate);
            break;
        }
    }
    apply_fixed(&bstate);
    rre_direct_draw(p->direct, a);
    pal_reset();
    return 1;
}
#endif

/* The batch was drawn: the next one goes after it, as the helper may still be writing
 * this one or reading it for the chip (gx_jobs.c) */
static void batch_done(void)
{
    if ((gx_jobs_on || bchip) && !bbig) {
        bseg_at += (bcount * bstride + 15) & ~15;
        bseg_iat += (bicount + 7) & ~7;
    }
    bcount = bicount = 0;
}

static void batch_flush(void)
{
    if (!bicount)
        return;
    GxpMark pm = gxp_begin(GXP_FLUSH);
#ifdef __vita__
    RreDirectDraw direct;
    float direct_pal[PAL_MAX][16]; /* pal starts over below, before the draw */
    int see = 0;
    if (bstate.p->fast && !rre_direct_off) {
        direct = direct_batch(bstate.p);
        const int r = batch_direct(&direct, bstate.p);
        see = r < 0;
        if (r > 0) {
            gx_stats.gl_batches++;
            if (bbig)
                gx_jobs_drain();
            batch_done();
            gxp_end(GXP_FLUSH, pm);
            return;
        }
        if (see) {
            memcpy(direct_pal, pal, sizeof pal[0] * (size_t)pal_n);
            direct.pal = direct_pal[0];
        }
    }
#endif
    gx_jobs_drain(); /* the GL reads the vertices during the call */
#ifndef __vita__
    static int jcheck = -1;
    if (jcheck < 0)
        jcheck = getenv("RRE_JOB_CHECK") != NULL;
    if (jcheck && gx_jobs_on) { /* the Vita's last step, for the check */
        gx_jobs_verify(bfirst);
    }
    static uint32_t jn;
    if (jcheck && gx_jobs_on && ++jn % 8 == 0) { /* (not each time: this waits for the helper) */
        const size_t vb = (size_t)bcount * (size_t)bstride, ib = (size_t)bicount * 2;
        uint8_t *cv = malloc(vb), *ci = malloc(ib);
        GxJob *j = cv && ci ? gx_job_new(GX_JOB_COPY) : NULL;
        if (j) {
            j->d = cv, j->ix = (uint16_t *)(void *)ci, j->src = bbuf, j->idx = bidx, j->bytes = vb, j->ni = bicount;
            j->first = gx_jobs_added();
            gx_job_add(j);
            gx_jobs_settle();
            if (memcmp(cv, bbuf, vb) || memcmp(ci, bidx, ib))
                rre_log("job-check: a batch's copy differs\n");
        }
        free(cv), free(ci);
    }
#endif
    apply_state(&bstate);
    glUniform4fv(bstate.p->u_pal, pal_n * 4, pal[0]);
#ifndef __vita__
    const int npal = pal_n;
#endif
    pal_reset();
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    GLsizei stride = (GLsizei)bstride;
    if (attr_ntex < 0) {
        glEnableVertexAttribArray(0);
        glEnableVertexAttribArray(1);
        glEnableVertexAttribArray(2);
    }
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, stride, bbuf);
    glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, stride, bbuf + 16);
    glVertexAttribPointer(2, 4, GL_UNSIGNED_BYTE, GL_TRUE, stride, bbuf + 20);
    glEnableVertexAttribArray(11);
    glVertexAttribPointer(11, 4, GL_UNSIGNED_BYTE, GL_FALSE, stride, bbuf + 24);
    for (int t = 0; t < 8; t++) {
        if (t < bntex) {
            if (attr_ntex < 0 || t >= attr_ntex)
                glEnableVertexAttribArray((GLuint)(3 + t));
            glVertexAttribPointer((GLuint)(3 + t), 3, GL_FLOAT, GL_FALSE, stride, bbuf + VTX_HDR + 12 * t);
        } else if (attr_ntex < 0 || t < attr_ntex) {
            glDisableVertexAttribArray((GLuint)(3 + t));
        }
    }
    attr_ntex = bntex;
#ifndef __vita__
    if (tev_check < 0)
        tev_check = getenv("RRE_TEV_CHECK") != NULL;
    if (tev_check && bstate.p->fast && rre_race_passes > 60 && gx_stats.xfb_copies % 60 == 0)
        tev_check_draw(bstate.p, npal);
#endif
#ifdef __vita__
    if (see)
        rre_direct_see();
    /* the range spares vitaGL looking for the highest index */
    glDrawRangeElements(GL_TRIANGLES, 0, (GLuint)bcount - 1, bicount, GL_UNSIGNED_SHORT, bidx);
    if (see)
        rre_direct_learn(&bstate.p->direct, &direct);
#else
    glDrawElements(GL_TRIANGLES, bicount, GL_UNSIGNED_SHORT, bidx);
#endif
    gx_stats.gl_batches++;
    batch_done();
    gxp_end(GXP_FLUSH, pm);
}

/* Goes on to the next piece; 0 if it can't be used yet (this batch then goes through the
 * big buffer) */
static int next_piece(void)
{
    const int next = (bseg + 1) % bsegs;
#ifdef __vita__
    if (bchip && bseg_used[next]) {
        int r;
        while ((r = rre_batch_read(bseg_scene[next])) == 0)
            usleep(100);
        if (r < 0) /* the scene being made has filled them all */
            return 0;
    }
    bseg_scene[bseg] = rre_batch_scene();
    bseg_used[bseg] = 1;
#endif
    bseg_jobs[bseg] = gx_jobs_added();
    bseg = next;
    gx_jobs_wait(bseg_jobs[bseg], GX_WAIT_ROOM);
    bseg_at = bseg_iat = 0;
    return 1;
}

/* Room for nv more vertices and ni more indices in a batch with state s; flushes
 * first if the state differs or the batch is full. Equal serials (state_serial)
 * mean equal states, so the ~330-byte state is compared only when they differ.
 * *idx gets where the indices go, *base the batch index of the first new vertex.
 * nv <= 65536. */
static uint8_t *batch_reserve(const DrawState *s, uint32_t serial, int ntex, int nv, int ni, uint16_t **idx,
                              int *base)
{
    if (bcount && (bcount + nv > BATCH_MAX_VERTS || (serial != bserial && memcmp(s, &bstate, sizeof *s))))
        batch_flush();
    if (bcount && (bbig || bseg_at + (bcount + nv) * bstride > BSEG_BYTES || bseg_iat + bicount + ni > BSEG_IDX))
        batch_flush(); /* no more room here */
    bserial = serial;
    if (!bcount) {
        bstate = *s;
        bntex = ntex;
        bstride = VTX_HDR + 12 * ntex;
        if (!bseg_v) {
#ifdef __vita__
            if (gx_jobs_on && !rre_direct_off) {
                bseg_v = rre_batch_memory(BSEGS_CHIP * (BSEG_BYTES + BSEG_IDX * sizeof *bseg_i));
                if (bseg_v) {
                    bchip = 1, bsegs = BSEGS_CHIP;
                    bseg_i = (uint16_t *)(void *)(bseg_v + BSEGS_CHIP * BSEG_BYTES);
                }
                rre_log("gx: batches are made in %s memory\n", bchip ? "the graphics chip's" : "the CPU's");
            }
#endif
            if (!bseg_v) {
                bseg_v = malloc(BSEGS * BSEG_BYTES);
                bseg_i = malloc(BSEGS * BSEG_IDX * sizeof *bseg_i);
            }
        }
        const int need = nv * bstride;
        bbig = need > BSEG_BYTES || ni > BSEG_IDX;
        if (!bbig && (bseg_at + need > BSEG_BYTES || bseg_iat + ni > BSEG_IDX))
            bbig = !next_piece();
        if (bbig) {
            static uint8_t *big;
            static uint16_t *ibig;
            static int cap, icap;
            gx_jobs_settle();
            if (need > cap)
                big = realloc(big, (size_t)(cap = need + need / 2));
            if (ni > icap)
                ibig = realloc(ibig, sizeof *ibig * (size_t)(icap = ni + ni / 2));
            bbuf = big, bidx = ibig;
        } else {
            bbuf = bseg_v + bseg * BSEG_BYTES + bseg_at;
            bidx = bseg_i + bseg * BSEG_IDX + bseg_iat;
        }
        bfirst = gx_jobs_added();
    }
    uint8_t *d = bbuf + (size_t)bcount * (size_t)bstride;
    *base = bcount;
    *idx = bidx + bicount;
    bcount += nv;
    bicount += ni;
    return d;
}

static inline uint8_t cbyte(float x) { return x > 0 ? (x < 255 ? (uint8_t)x : 255) : 0; }

static void pack(const GlVert *g, uint8_t *d, int ntex)
{
    memcpy(d, g->pos, 16);
    memset(d + 24, 0, 4);
    for (int c = 0; c < 4; c++) {
        d[16 + c] = cbyte(g->c0[c]);
        d[20 + c] = cbyte(g->c1[c]);
    }
    memcpy(d + VTX_HDR, g->t, 12 * (size_t)ntex);
}

/* convert() and pack() in one, straight into the batch */
static inline void emit(const ClipMap *m, const GxVert *v, uint8_t *d, int ntex)
{
    float w = v->pos[3];
    float p[4] = {m->ax * w + m->bx * v->pos[0], m->ay * w + m->by * v->pos[1], m->az * w + m->bz * v->pos[2], w};
    memcpy(d, p, 16);
    memcpy(d + 16, v->cb, 8); /* the colours as bytes (gx_transform_draw) */
    memset(d + 24, 0, 4);     /* the identity matrix: a position the CPU worked out */
    memcpy(d + VTX_HDR, v->tex, 12 * (size_t)ntex);
}

/* The batch entry for matrix slot s (a new one if the slot, the projection or
 * the viewport changed); there must be room (pal_room) */
static int pal_entry(int s, const ClipMap *m)
{
    s &= 63;
    const uint32_t *src = &gx.xf[(uint32_t)s * 4];
    if (pal_slot_ep[s] == pal_ep && !memcmp(pal_src[pal_slot[s]], src, sizeof pal_src[0]))
        return pal_slot[s];
    int e = pal_n++;
    memcpy(pal_src[e], src, sizeof pal_src[0]);
    const float map[6] = {m->ax, m->bx, m->ay, m->by, m->az, m->bz};
    gx_xform_clip_matrix(s, map, pal[e]);
    pal_slot[s] = e, pal_slot_ep[s] = pal_ep;
    return e;
}

/* Before a draw of n vertices on the GPU path: a new projection or viewport
 * starts over the slots' entries, and a batch without room for the draw's
 * matrices is drawn first. Then batch_reserve. */
static void pal_room_for(int need)
{
    if (pal_key_reg != gx_xf_reg_gen || pal_key_bp59 != gx.bp[0x59]) {
        pal_key_reg = gx_xf_reg_gen, pal_key_bp59 = gx.bp[0x59];
        pal_ep++;
    }
    if (pal_n + need > PAL_MAX)
        batch_flush();
}
static void pal_room(const GxVert *v, int n)
{
    int need = 0, last = -1;
    uint64_t seen = 0;
    for (int i = 0; i < n; i++) {
        int s = v[i].pnmtx & 63;
        if (s == last)
            continue;
        last = s;
        if (!(seen >> s & 1)) {
            seen |= 1ull << s;
            need++;
        }
    }
    pal_room_for(need);
}

/* A vertex on the GPU path: the loaded position and its matrix's entry */
static inline void emit_gpu(const ClipMap *m, const GxVert *v, uint8_t *d, int ntex, int *slot, int *entry)
{
    if (v->pnmtx != *slot)
        *slot = v->pnmtx, *entry = pal_entry(v->pnmtx, m);
    float p[4] = {v->opos[0], v->opos[1], v->opos[2], 1.0f};
    memcpy(d, p, 16);
    memcpy(d + 16, v->cb, 8);
    const uint8_t ix[4] = {(uint8_t)(*entry * 4), (uint8_t)(*slot & 63), 0, 0}; /* the slot: for gx_gl_draw_packed */
    memcpy(d + 24, ix, 4);
    memcpy(d + VTX_HDR, v->tex, 12 * (size_t)ntex);
}

/*
 * Texture lookups and the whole per-draw state are remembered. A race frame has
 * ~8,000 draws of ~3 triangles, most of them between matrix loads only, and
 * rebuilding the shader key, looking up each texture (cache set search, GPU-copy
 * marker check) and the state struct for every one was most of the Vita's GPU
 * thread. A texture map's result stands while its seven BP registers, gx_tex_gen (gx.h
 * says what moves it) and its palette are unchanged; draw
 * states are kept by what they were made from (StateMemo).
 */
typedef struct {
    uint32_t regs[7], gen;
    uint32_t palette;
    int state; /* 0 none, 1 usable, -1 unusable */
    GxTexture t;
    GLuint name;
} TexMemo;
static TexMemo tex_memo[8];

static int lookup_texture(int map, GxTexture *t, GLuint *name)
{
    int r = map < 4 ? map : 0x20 + map - 4;
    uint32_t regs[7] = {gx.bp[0x80 + r], gx.bp[0x84 + r], gx.bp[0x88 + r], gx.bp[0x8C + r],
                        gx.bp[0x90 + r], gx.bp[0x94 + r], gx.bp[0x98 + r]};
    TexMemo *m = &tex_memo[map];
    const uint32_t palette = gx_palette_of(map);
    if (m->state && m->gen == gx_tex_gen && m->palette == palette && !memcmp(m->regs, regs, sizeof regs)) {
        *t = m->t;
        *name = m->name;
        return m->state > 0;
    }
    int ok = bind_texture(map, t, name);
    memcpy(m->regs, regs, sizeof regs);
    m->palette = palette;
    m->gen = gx_tex_gen; /* after the lookup, which may itself have moved it */
    m->state = ok ? 1 : -1;
    m->t = *t;
    m->name = *name;
    return ok;
}

/* The texture maps a draw state looked up: which, which could be used, and their sizes */
typedef struct {
    uint8_t used, ok;
    int w[8], h[8];
} TexUse;
static uint8_t tex_param(const GxTexture *t)
{
    return (uint8_t)((t->wrap_s & 3) | (t->wrap_t & 3) << 2 | (t->linear ? 16 : 0) | (t->mip & 7) << 5);
}

/*
 * The finished state of a draw, for lines and points [0] and triangles [1]
 * (compute_state differs only in culling), under the signature of the BP registers it
 * was made from (gx_bp_sig) and the palettes it uses. When gx_tex_gen has moved, which
 * it does at least once a picture, its textures are looked up again, and if they are
 * what they were the state still stands. A race picture changes state about 400 times,
 * mostly between those of the picture before, and making one is the larger part of a
 * draw's cost. Each distinct state gets a serial number: one made again
 * that comes out the same keeps it. Draws then hand the batch a pointer and a number
 * instead of copying and comparing the state.
 */
typedef struct {
    int valid, ntex;
    uint32_t tex_gen;
    uint64_t sig;
    TexUse tu;
    uint32_t serial[2];
    DrawState ds[2];
} StateMemo;
#define STATE_MEMOS 1024
static StateMemo state_memos[STATE_MEMOS];
static StateMemo *memo = &state_memos[0]; /* the current draw's, once draw_state_ready */
/* The signature of the current draw's state: the registers and the palettes of the
 * texture maps its stages use */
static uint64_t state_sig(void)
{
    uint64_t h = gx_bp_sig;
    const uint32_t gm = gx.bp[0x00], ntex = gm & 15, nst = ((gm >> 10) & 15) + 1;
    uint32_t seen = 0;
    for (uint32_t s = 0; s < nst; s++) {
        uint32_t tref = gx.bp[0x28 + s / 2] >> (12 * (s & 1)), map = tref & 7;
        if (!(tref >> 6 & 1) || ((tref >> 3) & 7) >= ntex || (seen >> map & 1))
            continue;
        seen |= 1u << map;
        uint32_t ph = gx_palette_of((int)map);
        if (ph)
            h ^= ((uint64_t)ph << 32 | (ph ^ (map + 1))) * 0x9E3779B97F4A7C15ull;
    }
    return h ^ h >> 29;
}

/* Whether the textures of a remembered state are still what they were */
static int same_textures(const StateMemo *m)
{
    for (int map = 0; map < 8; map++) {
        if (!(m->tu.used >> map & 1))
            continue;
        GxTexture t;
        GLuint name = 0;
        int ok = lookup_texture(map, &t, &name);
        if (ok != (m->tu.ok >> map & 1))
            return 0;
        if (ok && (name != m->ds[0].tex[map] || tex_param(&t) != m->ds[0].tparam[map] || t.w != m->tu.w[map] ||
                   t.h != m->tu.h[map]))
            return 0;
    }
    return 1;
}

static void states_forget(void)
{
    for (int i = 0; i < STATE_MEMOS; i++)
        state_memos[i].valid = 0;
}
static uint32_t state_serial = 1; /* the last serial given; 0 is never one */

/* The clip mapping, while the viewport (XF registers) and BP 0x59 are unchanged */
static struct {
    int valid;
    uint32_t xf_gen, bp59;
    ClipMap m;
} clip_memo;

static int draw_state(DrawState *out, int *ntex_out, TexUse *tu);
static void gx_draw_vertices(const DrawState *ds2, const uint32_t *serial2, int ntex, int prim, GxVert *v, int n);

/* The remembered draw state brought up to date (0: none to draw with) */
static int draw_state_ready(int prim)
{
    static uint64_t was_bp;
    static uint32_t was_tlut;
    int current = memo->valid && memo->tex_gen == gx_tex_gen;
    uint64_t sig = memo->sig;
    if (!current || was_bp != gx_bp_sig || was_tlut != gx_tlut_gen) {
        sig = state_sig();
        was_bp = gx_bp_sig, was_tlut = gx_tlut_gen;
        if (!current || memo->sig != sig)
            memo = &state_memos[(sig ^ sig >> 40) & (STATE_MEMOS - 1)];
        current = memo->valid && memo->sig == sig;
        if (current && memo->tex_gen != gx_tex_gen) {
            GxpMark m = gxp_begin(GXP_TEX);
            current = same_textures(memo);
            memo->tex_gen = gx_tex_gen; /* after the lookups, which may have moved it */
            gxp_end(GXP_TEX, m);
        }
    }
    if (!current) {
        TexUse tu;
        memo->valid = memo->valid && memo->sig == sig; /* else another state: nothing to compare with */
        DrawState ds;
        int ntex;
        if (!draw_state(&ds, &ntex, &tu))
            return 0; /* not remembered: tried again next draw, as before */
        for (int t = 0; t < 2; t++) {
            DrawState s = ds;
            compute_state(&s, t);
            if (!memo->valid || memo->ntex != ntex || memcmp(&s, &memo->ds[t], sizeof s)) {
                memo->ds[t] = s;
                memo->serial[t] = ++state_serial;
            }
        }
        memo->ntex = ntex;
        memo->tu = tu;
        memo->sig = sig, memo->tex_gen = gx_tex_gen;
        memo->valid = 1;
        gx_stats.states++;
    }
    static int check = -1;
    if (check < 0) {
        const char *e = getenv("RRE_XF_CHECK");
        check = e && *e == '1';
    }
    if (check) { /* the remembered state must be what rebuilding it gives */
        static uint64_t checked, differ;
        DrawState ds;
        int ntex;
        TexUse tu;
        if (draw_state(&ds, &ntex, &tu)) {
            int t = prim <= 4;
            compute_state(&ds, t);
            ClipMap cm = clip_map();
            int bad = ntex != memo->ntex || memcmp(&ds, &memo->ds[t], sizeof ds) ||
                      (clip_memo.valid && clip_memo.xf_gen == gx_xf_reg_gen && clip_memo.bp59 == gx.bp[0x59] &&
                       memcmp(&cm, &clip_memo.m, sizeof cm));
            if (bad && differ++ < 10)
                rre_log("state-check: remembered draw state differs (draw %llu)\n",
                        (unsigned long long)gx_stats.draws_gl);
        }
        if ((++checked & 0x3FFFF) == 0)
            rre_log("state-check: %llu draws checked, %llu differ\n", (unsigned long long)checked,
                    (unsigned long long)differ);
    }
    return 1;
}

/*
 * Triangles of any kind are transformed by the vertex shader (pal_entry), except
 * shadow volumes, which are cut on the CPU (draw_volume); lines and points are
 * widened on the CPU. RRE_GPU_XFORM=0: everything on the CPU, as before.
 */
static int is_volume(const DrawState *s);
int gx_gl_gpu_positions(int prim)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("RRE_GPU_XFORM");
        on = !(e && *e == '0');
    }
    if (!on || prim > 4 || !draw_state_ready(prim))
        return 0;
    return !is_volume(&memo->ds[1]);
}

GxPacked gx_gl_packed;

static const ClipMap *clip_ready(void)
{
    if (!clip_memo.valid || clip_memo.xf_gen != gx_xf_reg_gen || clip_memo.bp59 != gx.bp[0x59]) {
        clip_memo.m = clip_map();
        clip_memo.xf_gen = gx_xf_reg_gen, clip_memo.bp59 = gx.bp[0x59];
        clip_memo.valid = 1;
    }
    return &clip_memo.m;
}

/* Vertices already packed (gx_fifo.c's vertex cache), for a draw whose positions
 * the GPU transforms (gx_gl_gpu_positions was asked first, so the state is ready):
 * only each vertex's matrix entry is new. */
void gx_gl_draw_packed(const uint8_t *v, int nv, const uint16_t *idx, int ni, uint64_t slots, int slot)
{
    efb_drawn = 1;
    const ClipMap *m = clip_ready();
    pal_room_for(slot >= 0 ? 1 : __builtin_popcountll(slots));
    int ntex = memo->ntex, st = VTX_HDR + 12 * ntex, base;
    uint16_t *ix;
    uint8_t *d = batch_reserve(&memo->ds[1], memo->serial[1], ntex, nv, ni, &ix, &base);
    GxpMark pm = gxp_begin(GXP_EMIT);
    GxJob *j = nv >= 16 ? gx_job_new(GX_JOB_PACKED) : NULL;
    if (j) {
        j->nv = nv, j->ni = ni, j->stride = st, j->base = base;
        j->src = v, j->idx = idx, j->d = d, j->ix = ix;
        j->one_slot = slot >= 0;
        if (slot >= 0)
            j->entry = (uint32_t)(uint8_t)(pal_entry(slot, m) * 4);
        else
            for (int s = 0; s < 64; s++)
                if (slots >> s & 1)
                    j->entries[s] = (uint8_t)(pal_entry(s, m) * 4);
        gx_job_add(j);
        gxp_end(GXP_EMIT, pm);
        gx_stats.tris += (uint64_t)(ni / 3);
        return;
    }
    memcpy(d, v, (size_t)nv * (size_t)st);
    if (slot >= 0) {
        const uint8_t e = (uint8_t)(pal_entry(slot, m) * 4);
        for (int i = 0; i < nv; i++, d += st)
            d[GX_PACKED_ENTRY] = e;
    } else {
        uint8_t entry[64];
        for (int s = 0; s < 64; s++)
            if (slots >> s & 1)
                entry[s] = (uint8_t)(pal_entry(s, m) * 4);
        for (int i = 0; i < nv; i++, d += st)
            d[GX_PACKED_ENTRY] = entry[d[GX_PACKED_SLOT]];
    }
    const uint16_t b = (uint16_t)base;
    for (int i = 0; i < ni; i++)
        ix[i] = (uint16_t)(b + idx[i]);
    gxp_end(GXP_EMIT, pm);
    gx_stats.tris += (uint64_t)(ni / 3);
}

void gx_gl_draw(int prim, GxVert *v, int n)
{
    gx_stats.draws_gl++;
    if (draw_state_ready(prim))
        gx_draw_vertices(memo->ds, memo->serial, memo->ntex, prim, v, n);
}

/*
 * A run of triangle strips with one state (gx_fifo.c gathers strips drawn back to
 * back): the batch is reserved once and each strip's triangles indexed, instead of
 * a call per strip. The game draws most of a race in strips of 4 or 5 vertices.
 * Same vertices, triangles and order as drawing them one by one.
 */
static int is_volume(const DrawState *s);
void gx_gl_draw_strips(GxVert *v, const int *counts, int nseg)
{
    gx_stats.draws_gl += (uint64_t)nseg;
    if (!draw_state_ready(3))
        return;
    const DrawState *ds2 = memo->ds;
    const uint32_t *serial2 = memo->serial;
    int ntex = memo->ntex;
    if (is_volume(&ds2[1])) { /* shadow volumes: one by one (clipped on the CPU) */
        for (int s = 0; s < nseg; v += counts[s], s++)
            gx_draw_vertices(ds2, serial2, ntex, 3, v, counts[s]);
        return;
    }
    efb_drawn = 1;
    const ClipMap m = *clip_ready();
    int nv = 0, ntri = 0;
    for (int s = 0; s < nseg; s++)
        if (counts[s] >= 3)
            nv += counts[s], ntri += counts[s] - 2;
    if (!ntri)
        return;
    int st = VTX_HDR + 12 * ntex, base;
    uint16_t *ix;
    const int gpu = gx_xf_gpu_pos;
    if (gpu) {
        int all = 0;
        for (int s = 0; s < nseg; s++)
            all += counts[s];
        pal_room(v, all);
    }
    uint8_t *d = batch_reserve(&ds2[1], serial2[1], ntex, nv, ntri * 3, &ix, &base);
    if (gpu)
        gx_gl_packed = (GxPacked){d, ix, nv, ntri * 3, base, st};
    GxpMark pm = gxp_begin(GXP_EMIT);
    int slot = -1, entry = 0;
    for (int s = 0; s < nseg; v += counts[s], s++) {
        int n = counts[s];
        if (n < 3)
            continue;
        if (gpu)
            for (int i = 0; i < n; i++, d += st)
                emit_gpu(&m, &v[i], d, ntex, &slot, &entry);
        else
            for (int i = 0; i < n; i++, d += st)
                emit(&m, &v[i], d, ntex);
        for (int i = 0; i < n - 2; i++, ix += 3) {
            int a = i + (i & 1), b = i + !(i & 1); /* odd triangles swapped: same winding */
            ix[0] = (uint16_t)(base + a), ix[1] = (uint16_t)(base + b), ix[2] = (uint16_t)(base + i + 2);
        }
        base += n;
    }
    gxp_end(GXP_EMIT, pm);
    gx_stats.tris += (uint64_t)ntri;
}

/* For gx_vec_run: as gx_gl_draw_strips, leaving the vertices to the caller */
uint8_t *gx_gl_reserve_strips(const int *counts, int nseg, int nv, int slot, uint32_t *entry)
{
    gx_stats.draws_gl += (uint64_t)nseg;
    efb_drawn = 1;
    const ClipMap *m = clip_ready();
    const int ntri = nv - 2 * nseg, ntex = memo->ntex;
    int base;
    uint16_t *ix;
    pal_room_for(1);
    uint8_t *d = batch_reserve(&memo->ds[1], memo->serial[1], ntex, nv, ntri * 3, &ix, &base);
    gx_gl_packed = (GxPacked){d, ix, nv, ntri * 3, base, VTX_HDR + 12 * ntex};
    const uint8_t word[4] = {(uint8_t)(pal_entry(slot, m) * 4), (uint8_t)(slot & 63), 0, 0};
    memcpy(entry, word, 4);
    for (int s = 0; s < nseg; s++) {
        for (int i = 0; i < counts[s] - 2; i++, ix += 3) {
            int a = i + (i & 1), b = i + !(i & 1); /* odd triangles swapped: same winding */
            ix[0] = (uint16_t)(base + a), ix[1] = (uint16_t)(base + b), ix[2] = (uint16_t)(base + i + 2);
        }
        base += counts[s];
    }
    gx_stats.tris += (uint64_t)ntri;
    return d;
}

/* The same for vertices kept without repeats (gx_fifo.c); their indices, plus *base, go to *ix */
uint8_t *gx_gl_reserve_indexed(int ni, int nv, int slot, uint32_t *entry, uint16_t **ix, int *base)
{
    efb_drawn = 1;
    const ClipMap *m = clip_ready();
    pal_room_for(1);
    uint8_t *d = batch_reserve(&memo->ds[1], memo->serial[1], memo->ntex, nv, ni, ix, base);
    const uint8_t word[4] = {(uint8_t)(pal_entry(slot, m) * 4), (uint8_t)(slot & 63), 0, 0};
    memcpy(entry, word, 4);
    gx_stats.tris += (uint64_t)(ni / 3);
    return d;
}

/* The GL state of a draw from the BP registers: shader, textures, uniforms. 0 if
 * its shader can't be built. */
static int draw_state(DrawState *out, int *ntex_out, TexUse *tu)
{
    uint32_t gm = gx.bp[0x00];
    ShaderKey k;
    memset(&k, 0, sizeof k);
    k.ntex = (uint8_t)(gm & 15);
    if (k.ntex > 8)
        k.ntex = 8;
    k.nstages = (uint8_t)(((gm >> 10) & 15) + 1);
    for (int i = 0; i < 4; i++) {
        uint32_t a = gx.bp[0xF6 + 2 * i], bb = gx.bp[0xF7 + 2 * i];
        k.swap[i][0] = (uint8_t)(a & 3), k.swap[i][1] = (uint8_t)((a >> 2) & 3);
        k.swap[i][2] = (uint8_t)(bb & 3), k.swap[i][3] = (uint8_t)((bb >> 2) & 3);
    }
    uint32_t at = gx.bp[0xF3];
    k.alpha_cmp[0] = (uint8_t)((at >> 16) & 7);
    k.alpha_cmp[1] = (uint8_t)((at >> 19) & 7);
    k.alpha_logic = (uint8_t)((at >> 22) & 3);
    k.const_alpha = (gx.bp[0x42] & 0x100) && !(gx.bp[0x41] & 1);
#ifdef __vita__
    k.sub_out = (gx.bp[0x41] & 1) && (gx.bp[0x41] & 0x800);
#endif

    /* textures, konst values and coordinate scales per stage */
    DrawState ds;
    memset(&ds, 0, sizeof ds);
    GxTexture tex[8];
    int tex_state[8] = {0}; /* 0 unknown, 1 bound, -1 unusable */
    memset(tu, 0, sizeof *tu);
    float (*kon)[4] = ds.u.kon, (*tsc)[2] = ds.u.tsc;
    static const int frac[8] = {255, 223, 191, 159, 128, 96, 64, 32};
    for (int s = 0; s < k.nstages; s++) {
        uint32_t tref = gx.bp[0x28 + s / 2] >> (12 * (s & 1));
        int map = (int)(tref & 7), tc = (int)((tref >> 3) & 7), en = (int)((tref >> 6) & 1);
        k.st[s].cenv = gx.bp[0xC0 + 2 * s] & 0xFFFFFF;
        k.st[s].aenv = gx.bp[0xC1 + 2 * s] & 0xFFFFFF;
        k.st[s].chan = (uint8_t)((tref >> 7) & 7);
        if (en && tc < k.ntex) {
            if (!tex_state[map]) {
                GxpMark m = gxp_begin(GXP_TEX);
                GLuint name = 0;
                tex_state[map] = lookup_texture(map, &tex[map], &name) ? 1 : -1;
                tu->used |= (uint8_t)(1u << map);
                if (tex_state[map] == 1) {
                    ds.tex[map] = name;
                    ds.tparam[map] = tex_param(&tex[map]);
                    tu->ok |= (uint8_t)(1u << map), tu->w[map] = tex[map].w, tu->h[map] = tex[map].h;
                }
                gxp_end(GXP_TEX, m);
            }
            if (tex_state[map] == 1) {
                k.st[s].tex_on = 1;
                k.st[s].texmap = (uint8_t)map;
                k.st[s].texcoord = (uint8_t)tc;
                tsc[s][0] = (float)((gx.bp[0x30 + 2 * tc] & 0xFFFF) + 1) / (float)tex[map].w;
                tsc[s][1] = (float)((gx.bp[0x31 + 2 * tc] & 0xFFFF) + 1) / (float)tex[map].h;
            }
        }
        if (!k.st[s].tex_on)
            tsc[s][0] = tsc[s][1] = 1;
        uint32_t ks = gx.bp[0xF6 + s / 2];
        int kc = (int)((ks >> ((s & 1) ? 14 : 4)) & 31), ka = (int)((ks >> ((s & 1) ? 19 : 9)) & 31);
        for (int c = 0; c < 4; c++) {
            int sel = c < 3 ? kc : ka, val;
            if (sel < 8)
                val = frac[sel];
            else if (sel >= 12 && sel <= 15 && c < 3)
                val = gx.konst[sel - 12][c];
            else if (sel >= 16)
                val = gx.konst[(sel - 16) & 3][(sel - 16) >> 2];
            else
                val = 0;
            kon[s][c] = (float)val;
        }
    }

    Program *p = get_program(&k);
    if (!p)
        return 0;
    ds.p = p;
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++)
            ds.u.reg[r][c] = gx.tevreg[r][c];
    ds.u.aref[0] = (float)(at & 255), ds.u.aref[1] = (float)((at >> 8) & 255);
    ds.u.calpha = (float)(gx.bp[0x42] & 255);
    *out = ds;
    *ntex_out = k.ntex;
    return 1;
}

/* Convert one draw's vertices into the batch (ds2/serial2: the finished state and
 * its serial for lines and points [0], triangles [1]) */
/*
 * Shadow volumes, cut to the view before the GPU sees them. The cars' shadows are
 * drawn by the game as volumes stretching far away from each car, into EFB alpha
 * only (colour off, blending on, no depth writes): adding where front faces pass
 * the depth test and subtracting where back faces do. That only adds up if
 * neighbouring triangles meet exactly. Most of a volume lies far off screen, and
 * the Vita's GPU cuts such triangles itself, each one on its own: two triangles
 * sharing an edge no longer met exactly, and thin streaks of shadow ran from the
 * cars across the road (run48 screenshots; the PC never showed them). Here each
 * triangle of such a draw is cut against the far and near planes and a band four
 * screens wide, and a point where an edge is cut is computed from the edge's ends
 * in a fixed order, so the two triangles sharing the edge get the same point.
 * RRE_CLIP_VOLUMES=0: off.
 */
#define CLIP_GUARD 4.0f

static int clip_volumes = -1;

static int is_volume(const DrawState *s)
{
    if (clip_volumes < 0) {
        const char *e = getenv("RRE_CLIP_VOLUMES");
        clip_volumes = !(e && *e == '0');
    }
    return clip_volumes && s->cmask == 2 && s->blend && !s->depth_mask;
}

/* Distance of v inside clip plane p (>= 0: inside). */
static inline float plane_dist(const GlVert *v, int p)
{
    const float *q = v->pos;
    switch (p) {
    case 0: return q[3] - q[2];               /* far */
    case 1: return q[3] + q[2];               /* near */
    case 2: return CLIP_GUARD * q[3] - q[0];
    case 3: return CLIP_GUARD * q[3] + q[0];
    case 4: return CLIP_GUARD * q[3] - q[1];
    default: return CLIP_GUARD * q[3] + q[1];
    }
}

/* Where edge a-b crosses plane p, the same whichever way round the edge is given. */
static void cut_edge(const GlVert *a, const GlVert *b, int p, GlVert *out)
{
    if (memcmp(a, b, sizeof *a) > 0) {
        const GlVert *t = a;
        a = b, b = t;
    }
    float da = plane_dist(a, p), db = plane_dist(b, p);
    float t = da / (da - db);
    const float *fa = (const float *)a, *fb = (const float *)b;
    float *fo = (float *)out;
    for (size_t i = 0; i < sizeof *a / sizeof(float); i++)
        fo[i] = fa[i] + (fb[i] - fa[i]) * t;
}

/* Cut triangle a, b, c to the planes; out gets the polygon (up to 9 corners). */
static int clip_triangle(const GlVert *a, const GlVert *b, const GlVert *c, GlVert *out)
{
    GlVert buf[2][9];
    int n = 3;
    buf[0][0] = *a, buf[0][1] = *b, buf[0][2] = *c;
    int cur = 0;
    for (int p = 0; p < 6; p++) {
        GlVert *in = buf[cur], *o = buf[cur ^ 1];
        int m = 0, all_in = 1;
        for (int i = 0; i < n; i++)
            if (plane_dist(&in[i], p) < 0)
                all_in = 0;
        if (all_in)
            continue;
        for (int i = 0; i < n && m < 8; i++) {
            const GlVert *s = &in[i], *e = &in[(i + 1) % n];
            float ds = plane_dist(s, p), de = plane_dist(e, p);
            if (ds >= 0)
                o[m++] = *s;
            if ((ds >= 0) != (de >= 0))
                cut_edge(s, e, p, &o[m++]);
        }
        n = m;
        cur ^= 1;
        if (n < 3)
            return 0;
    }
    memcpy(out, buf[cur], sizeof *out * (size_t)n);
    return n;
}

/* A volume draw's triangles, cut (see above), into the batch. */
static void draw_volume(const ClipMap *m, const DrawState *ds, uint32_t serial, int ntex, int prim, GxVert *v, int n)
{
    int quads = prim <= 1;
    int ntri = quads ? n / 4 * 2 : prim == 2 ? n / 3 : n - 2;
    if (ntri <= 0)
        return;
    GlVert *g = verts_reserve(n + 12);
    for (int i = 0; i < n; i++)
        convert(m, &v[i], &g[i], ntex);
    GlVert *poly = g + n;
    int st = VTX_HDR + 12 * ntex;
    for (int i = 0; i < ntri; i++) {
        int a, b, c;
        if (quads)
            a = (i / 2) * 4, b = a + 1 + (i & 1), c = a + 2 + (i & 1);
        else if (prim == 2)
            a = i * 3, b = a + 1, c = a + 2;
        else if (prim == 4)
            a = 0, b = i + 1, c = i + 2;
        else if (i & 1)
            a = i + 1, b = i, c = i + 2;
        else
            a = i, b = i + 1, c = i + 2;
        int k = clip_triangle(&g[a], &g[b], &g[c], poly);
        if (k < 3)
            continue;
        uint16_t *ix;
        int base;
        uint8_t *d = batch_reserve(ds, serial, ntex, k, (k - 2) * 3, &ix, &base);
        for (int j = 0; j < k; j++)
            pack(&poly[j], d + (size_t)j * (size_t)st, ntex);
        for (int j = 1; j + 1 < k; j++, ix += 3)
            ix[0] = (uint16_t)base, ix[1] = (uint16_t)(base + j), ix[2] = (uint16_t)(base + j + 1);
        gx_stats.tris += (uint64_t)(k - 2);
    }
}

static void gx_draw_vertices(const DrawState *ds2, const uint32_t *serial2, int ntex, int prim, GxVert *v, int n)
{
    efb_drawn = 1;
    const ClipMap m = *clip_ready();
    int st = VTX_HDR + 12 * ntex, base;
    uint16_t *ix;
    if (prim <= 4 && is_volume(&ds2[1])) {
        draw_volume(&m, &ds2[1], serial2[1], ntex, prim, v, n);
        return;
    }
    if (prim <= 4) {
        /* quads (0, 1), triangles (2), strip (3), fan (4) */
        int quads = prim <= 1;
        int ntri = quads ? n / 4 * 2 : prim == 2 ? n / 3 : n - 2;
        if (ntri <= 0)
            return;
        int nv = quads ? n / 4 * 4 : prim == 2 ? ntri * 3 : n;
        const int gpu = gx_xf_gpu_pos;
        if (gpu)
            pal_room(v, nv);
        uint8_t *d = batch_reserve(&ds2[1], serial2[1], ntex, nv, ntri * 3, &ix, &base);
        if (gpu)
            gx_gl_packed = (GxPacked){d, ix, nv, ntri * 3, base, st};
        GxpMark pm = gxp_begin(GXP_EMIT);
        if (gpu) {
            int slot = -1, entry = 0;
            for (int i = 0; i < nv; i++)
                emit_gpu(&m, &v[i], d + (size_t)i * (size_t)st, ntex, &slot, &entry);
        } else {
            for (int i = 0; i < nv; i++)
                emit(&m, &v[i], d + (size_t)i * (size_t)st, ntex);
        }
        if (quads) {
            for (int q = 0; q < nv; q += 4) {
                uint16_t b = (uint16_t)(base + q);
                ix[0] = b, ix[1] = (uint16_t)(b + 1), ix[2] = (uint16_t)(b + 2);
                ix[3] = b, ix[4] = (uint16_t)(b + 2), ix[5] = (uint16_t)(b + 3);
                ix += 6;
            }
        } else if (prim == 2) {
            for (int i = 0; i < nv; i++)
                ix[i] = (uint16_t)(base + i);
        } else {
            /* strip or fan -> list, keeping each triangle's winding */
            for (int i = 0; i < ntri; i++, ix += 3) {
                int a, b, c;
                if (prim == 4)
                    a = 0, b = i + 1, c = i + 2;
                else if (i & 1)
                    a = i + 1, b = i, c = i + 2;
                else
                    a = i, b = i + 1, c = i + 2;
                ix[0] = (uint16_t)(base + a), ix[1] = (uint16_t)(base + b), ix[2] = (uint16_t)(base + c);
            }
        }
        gxp_end(GXP_EMIT, pm);
        gx_stats.tris += (uint64_t)ntri;
        return;
    }

    /* lines (5, 6) and points (7) become screen-aligned quads */
    GlVert *out = verts_reserve(n * 6 + 6);
    int count = 0;
    float lw = (float)(gx.bp[0x22] & 255) / 6.0f, ps = (float)((gx.bp[0x22] >> 8) & 255) / 6.0f;
    GlVert a, b;
    if (prim == 7) {
        for (int i = 0; i < n; i++) {
            convert(&m, &v[i], &a, ntex);
            count += expand_quad(&a, &a, (ps < 1 ? 1 : ps) * 0.5f, 1, out + count);
        }
    } else {
        int step = prim == 5 ? 2 : 1;
        for (int i = 0; i + 1 < n; i += step) {
            convert(&m, &v[i], &a, ntex);
            convert(&m, &v[i + 1], &b, ntex);
            count += expand_quad(&a, &b, (lw < 1 ? 1 : lw) * 0.5f, 0, out + count);
        }
    }
    count -= count % 3;
    if (count < 3)
        return;
    uint8_t *d = batch_reserve(&ds2[0], serial2[0], ntex, count, count, &ix, &base);
    for (int i = 0; i < count; i++) {
        pack(&out[i], d + (size_t)i * (size_t)st, ntex);
        ix[i] = (uint16_t)(base + i);
    }
    gx_stats.tris += (uint64_t)(count / 3);
}
/* ------------------------------------------------------------ EFB copies */

static uint8_t *rb;            /* readback buffer */
static int rb_x, rb_y, rb_w, rb_h, rb_depth;
static int rb_gx, rb_gy, rb_gw; /* the GL rectangle read: left, bottom, width */

/* The read-back pixel for EFB pixel x, row gy (bottom-up, both in the rectangle):
 * the middle of its block */
static inline uint8_t *rb_px(int x, int gy)
{
    int ax = rb_x + x, ay = EFB_H - rb_y - rb_h + gy;
    int px = SC(ax) + (SC(ax + 1) - SC(ax)) / 2 - rb_gx, py = SC(ay) + (SC(ay + 1) - SC(ay)) / 2 - rb_gy;
    return rb + ((size_t)py * (size_t)rb_gw + (size_t)px) * 4;
}

static void rb_fetch(int x, int y, int depth, int out[4])
{
    (void)depth;
    x -= rb_x, y -= rb_y;
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (x >= rb_w) x = rb_w - 1;
    if (y >= rb_h) y = rb_h - 1;
    int gy = rb_h - 1 - y; /* GL rows are bottom-up */
    if (rb_depth) {
        float z;
        memcpy(&z, rb_px(x, gy), 4);
        uint32_t zi = (uint32_t)(z * 16777215.0f + 0.5f);
        out[0] = (int)(zi >> 16), out[1] = (int)((zi >> 8) & 255), out[2] = (int)(zi & 255), out[3] = 255;
        return;
    }
    const uint8_t *p = rb_px(x, gy);
    out[0] = p[0], out[1] = p[1], out[2] = p[2];
    out[3] = (gx.bp[0x43] & 7) == 1 ? p[3] : 255;
}

static void read_rect(int x, int y, int w, int h, int depth)
{
    static size_t cap;
    int by = EFB_H - y - h;
    int gx0 = SC(x), gy0 = SC(by), gw = SC(x + w) - gx0, gh = SC(by + h) - gy0;
    size_t need = (size_t)gw * (size_t)gh * 4;
    if (need > cap) {
        cap = need;
        rb = realloc(rb, cap);
    }
    rb_x = x, rb_y = y, rb_w = w, rb_h = h, rb_depth = depth;
    rb_gx = gx0, rb_gy = gy0, rb_gw = gw;
    int prev = gx_stage;
    gx_set_stage(GX_STAGE_READBACK);
    static int logged;
    if (logged < 48) {
        logged++;
        rre_log("gx-gl: EFB %s copy %dx%d at %d,%d, format %u, scale %u\n", depth ? "depth" : "color", w, h, x, y,
                (unsigned)(gx.bp[0x43] & 7), (unsigned)((gx.bp[0x52] >> 9) & 1));
    }
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glReadPixels(gx0, gy0, gw, gh, depth ? GL_DEPTH_COMPONENT : GL_RGBA, depth ? GL_FLOAT : GL_UNSIGNED_BYTE, rb);
    gx_set_stage(prev);
}

/* What sampling each copy format gives (c = EFB colour, a = its alpha, l = intensity). */
static const char *copy_expr[11] = {
    "vec4(l, l, l, l)", "vec4(c.r, c.r, c.r, c.r)", "vec4(l, l, l, a)", "vec4(c.r, c.r, c.r, a)",
    "vec4(c.r, c.g, c.b, 1.0)", "vec4(c.r, c.g, c.b, a)", "vec4(a, a, a, a)", "vec4(c.g, c.g, c.g, c.g)",
    "vec4(c.b, c.b, c.b, c.b)", "vec4(c.g, c.g, c.g, c.r)", "vec4(c.b, c.b, c.b, c.g)"};
static GLuint copy_prog[11];
static GLint copy_rect_loc[11], copy_noalpha_loc[11];

static int copy_program(int e)
{
    if (copy_prog[e])
        return copy_prog[e] != (GLuint)-1;
    static const char *vs = GLSL_HEADER "attribute vec2 a_pos;\nuniform vec4 u_rect;\nvarying vec2 v_uv;\n"
                                        "void main() {\n  v_uv = u_rect.xy + (a_pos * 0.5 + 0.5) * u_rect.zw;\n"
                                        "  gl_Position = vec4(a_pos, 0.0, 1.0);\n}\n";
    char fs[1024];
    snprintf(fs, sizeof fs,
             "%suniform sampler2D u_efb;\nuniform float u_noalpha;\nvarying vec2 v_uv;\n"
             "void main() {\n  vec4 c = texture2D(u_efb, v_uv);\n  float a = mix(c.a, 1.0, u_noalpha);\n"
             "  float l = clamp(dot(c.rgb, vec3(0.2578125, 0.50390625, 0.09765625)) + 0.0627451, 0.0, 1.0);\n"
             "  gl_FragColor = %s;\n}\n",
             GLSL_HEADER, copy_expr[e]);
    GLuint p = link_program(vs, fs, 0);
    if (!p) {
        copy_prog[e] = (GLuint)-1;
        return 0;
    }
    copy_prog[e] = p;
    remember_shader(e, NULL);
    copy_rect_loc[e] = glGetUniformLocation(p, "u_rect");
    copy_noalpha_loc[e] = glGetUniformLocation(p, "u_noalpha");
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "u_efb"), 0);
    return 1;
}

/* Render an EFB copy into a GPU texture; 0 if it can't (then the RAM path runs). */
static int gpu_copy(uint32_t cmd, int sx, int sy, int w, int h)
{
    int f = (int)((cmd >> 3) & 15);
    int fmt = (f >> 1) | ((f & 1) << 3);
    int intensity = (cmd >> 15) & 1, half = (cmd >> 9) & 1;
    uint32_t dest = (gx.bp[0x4B] & 0xFFFFFF) << 5;
    int ow = half ? w / 2 : w, oh = half ? h / 2 : h;
    if (dest >= 0x01800000u || ow <= 0 || oh <= 0 || fmt > 12)
        return 0;
    static const int tex_fmt[13] = {0, 1, 2, 3, 4, 5, 6, 1, 1, 1, 1, 3, 3};
    int e;
    switch (fmt) {
    case 0: case 1: case 8: e = intensity ? 0 : 1; break;
    case 2: case 3: e = intensity ? 2 : 3; break;
    case 4: e = 4; break;
    case 5: case 6: e = 5; break;
    case 7: e = 6; break;
    case 9: e = 7; break;
    case 10: e = 8; break;
    case 11: e = 9; break;
    default: e = 10; break;
    }
    if (!copy_program(e))
        return 0;

    /*
     * The entry for this address and size, else a free one, else round robin.
     * Each entry keeps its texture at one size, with its own framebuffer. Races
     * copy two sizes to one address in every picture (the shadow mask: 512x256,
     * then 512x448), and resizing a texture, or attaching textures of other sizes
     * to one framebuffer, left vitaGL drawing the copy with the old size's render
     * target: on the Vita the cars' shadows came out wrong or not at all.
     */
    GpuCopy *g = NULL;
    static int next;
    for (int i = 0; i < GPU_COPIES && !g; i++)
        if (gpu_copies[i].tex && gpu_copies[i].addr == dest && gpu_copies[i].w == ow && gpu_copies[i].h == oh)
            g = &gpu_copies[i];
    for (int i = 0; i < GPU_COPIES && !g; i++)
        if (!gpu_copies[i].tex)
            g = &gpu_copies[i];
    if (!g) {
        g = &gpu_copies[next];
        next = (next + 1) % GPU_COPIES;
    }
    if (g->tex && (g->w != ow || g->h != oh)) {
        glDeleteFramebuffers(1, &g->fbo);
        glDeleteTextures(1, &g->tex);
        g->tex = g->fbo = 0;
    }
    if (!g->tex) {
        glGenTextures(1, &g->tex);
        tparam_forget(g->tex);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, g->tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, SC(ow), SC(oh), 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        g->w = ow, g->h = oh; /* in EFB pixels: texture coordinates are scaled by these */
        glGenFramebuffers(1, &g->fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, g->fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g->tex, 0);
    }
    /* an older copy of another size to this address is no longer the one */
    for (int i = 0; i < GPU_COPIES; i++)
        if (gpu_copies[i].tex && gpu_copies[i].addr == dest && gpu_copies[i].serial) {
            gx_stats.gpu_copies_unused += !gpu_copies[i].used;
            gpu_copies[i].serial = 0;
        }
    glActiveTexture(GL_TEXTURE0);
    g->addr = dest;
    g->tex_fmt = tex_fmt[fmt];
    g->serial = ++gpu_copy_serial;
    g->used = 0;
    gx_tex_gen++; /* texture lookups remembered by gx_gl_draw may now resolve to this copy */

    gx_scene = GX_SCENE_COPY;
    glBindFramebuffer(GL_FRAMEBUFFER, g->fbo);
    glViewport(0, 0, SC(ow), SC(oh));
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
#ifndef __vita__
    glDisable(GL_COLOR_LOGIC_OP);
#endif
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glUseProgram(copy_prog[e]);
    /* target row 0 = the copy's top row (as texture uploads have it); EFB rows are bottom-up */
    float cw = (float)(half ? ow * 2 : ow), ch = (float)(half ? oh * 2 : oh);
    glUniform4f(copy_rect_loc[e], (float)sx / EFB_W, (float)(EFB_H - sy) / EFB_H, cw / EFB_W, -ch / EFB_H);
    glUniform1f(copy_noalpha_loc[e], (gx.bp[0x43] & 7) == 1 ? 0.0f : 1.0f);
    glBindTexture(GL_TEXTURE_2D, efb_tex);
    static const float quad[8] = {-1, -1, 1, -1, -1, 1, 1, 1};
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    for (GLuint i = 1; i < 12; i++)
        glDisableVertexAttribArray(i);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, quad);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    bind_efb();

    /* mark the RAM destination, and drop decoded textures that overlap it */
    uint8_t m[32];
    copy_marker(m, dest, g->serial);
    memcpy(PPC_PTR(0x80000000u | dest), m, 32);
    gx_texture_invalidate(dest, 32);
    gx_stats.gpu_copies++;
    return 1;
}

static void efb_copy(uint32_t cmd);

void gx_gl_efb_copy(uint32_t cmd)
{
    GxpMark m = gxp_begin(GXP_DRAW);
    batch_flush(); /* the copy must see every draw before it */
    gxp_end(GXP_DRAW, m);
    m = gxp_begin(GXP_COPY);
    efb_copy(cmd);
    gl_state_unknown();
    gxp_end(GXP_COPY, m);
}

static void draw_efb_rect(GLuint tex);
static void draw_efb_rect_with(GLuint tex, GLuint prog, GLint rect_loc);

/*
 * Picture dumps, to see on the Vita what the PC can't show. With gx_gl_dump_prefix
 * set (the Vita: when ux0:data/rre/dump.txt exists; the PC: RRE_DUMP=prefix), one
 * race picture in 400, up to 6, has the EFB saved at each of its copies, and each
 * copy made on the GPU saved after it. Files: prefix-PP-NN-what-WxH.raw, rows
 * bottom-up, 4 bytes a pixel (RGBA). tools: see docs/11-gpu-renderer.md.
 */
const char *gx_gl_dump_prefix;
extern volatile uint64_t rre_race_passes;
static int dump_frame, dump_pictures, dump_step;
static unsigned dump_count;

static void dump_fb(GLuint fb, int w, int h, const char *what)
{
    uint8_t *p = malloc((size_t)w * (size_t)h * 4);
    if (!p)
        return;
    batch_flush();
    glBindFramebuffer(GL_FRAMEBUFFER, fb);
    glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, p);
    char name[256];
    snprintf(name, sizeof name, "%s-%02d-%02d-%s-%dx%d.raw", gx_gl_dump_prefix, dump_pictures, dump_step++, what, w, h);
    FILE *f = fopen(name, "wb");
    if (f) {
        fwrite(p, 4, (size_t)w * (size_t)h, f);
        fclose(f);
    }
    free(p);
    rre_log("gx-gl: dumped %s\n", name);
}
static void present_now(void);

static void efb_copy(uint32_t cmd)
{
    int sx = (int)(gx.bp[0x49] & 0x3FF), sy = (int)((gx.bp[0x49] >> 10) & 0x3FF);
    int w = (int)(gx.bp[0x4A] & 0x3FF) + 1, h = (int)((gx.bp[0x4A] >> 10) & 0x3FF) + 1;
    if (sx + w > EFB_W) w = EFB_W - sx;
    if (sy + h > EFB_H) h = EFB_H - sy;
    if (w <= 0 || h <= 0)
        return;
    {
        /* RRE_COPY_LOG=N (PC): the first N copies, each with what was drawn since the
         * last, to see which scenes a picture is made of */
        static long copy_log = -1;
        static uint64_t last_draws, last_verts;
        if (copy_log < 0) {
            const char *e = getenv("RRE_COPY_LOG");
            copy_log = e ? atol(e) : 0;
        }
        if (copy_log > 0 && rre_race_passes) {
            copy_log--;
            rre_log("gx-copy: %s %dx%d from %d,%d to %06X, format %u%s%s, pass %llu: %llu draws (%llu vertices) since the last copy\n",
                    (cmd >> 14) & 1 ? "display" : "texture", w, h, sx, sy, (unsigned)((gx.bp[0x4B] & 0xFFFFFF) << 5),
                    (unsigned)(((cmd >> 4) & 7) | ((cmd >> 3) & 1) << 3), (cmd >> 9) & 1 ? ", halved" : "",
                    (gx.bp[0x43] & 7) == 3 ? ", depth" : "", (unsigned long long)rre_race_passes,
                    (unsigned long long)(gx_stats.draws - last_draws), (unsigned long long)(gx_stats.verts - last_verts));
        }
        last_draws = gx_stats.draws, last_verts = gx_stats.verts;
    }
    if (dump_frame) {
        char what[48];
        snprintf(what, sizeof what, "efb-before-%s-%06X", (cmd >> 14) & 1 ? "display" : "copy", (unsigned)cmd);
        dump_fb(fbo, RW, RH, what);
    }
    bind_efb();
    if ((cmd >> 14) & 1) {
        present_now(); /* the last picture first (its readback is about to be replaced) */
        bind_efb();
        gx_stats.xfb_copies++;
        xfb_rect[0] = sx, xfb_rect[1] = sy, xfb_rect[2] = w, xfb_rect[3] = h;
        if (gx_gl_readback) {
            read_rect(sx, sy, w, h, 0);
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    unsigned c[3] = {0, 0, 0}, nb = 0; /* the average of the pixel's block */
                    int ax = sx + x, ay = EFB_H - (sy + y) - 1;
                    for (int j = SC(ay); j < SC(ay + 1); j++)
                        for (int i = SC(ax); i < SC(ax + 1); i++, nb++) {
                            const uint8_t *p = rb + ((size_t)(j - rb_gy) * (size_t)rb_gw + (size_t)(i - rb_gx)) * 4;
                            c[0] += p[0], c[1] += p[1], c[2] += p[2];
                        }
                    for (int k = 0; k < 3; k++)
                        c[k] /= nb;
                    gx_display.rgba[y * w + x] = c[0] | c[1] << 8 | c[2] << 16 | 0xFF000000u;
                }
        }
        gx_display.w = w;
        gx_display.h = h;
        gx_display.count++;
        gx_texture_flush_cache();
        if (present_defer < 0) {
            const char *e = getenv("RRE_PRESENT_NOW");
            present_defer = !(e && *e == '1');
        }
        if (present_defer) {
            /* keep the picture; the host shows it once the queue is empty */
            batch_flush();
            gx_scene = GX_SCENE_KEEP;
            glBindFramebuffer(GL_FRAMEBUFFER, disp_fbo);
            int by = EFB_H - sy - h;
            glViewport(SC(sx), SC(by), SC(sx + w) - SC(sx), SC(by + h) - SC(by));
            draw_efb_rect(efb_tex);
            present_pending = 1;
        } else {
            present_src = efb_tex;
            gx_set_stage(GX_STAGE_PRESENT);
            GxpMark mp = gxp_begin(GXP_PRESENT);
            rre_gx_present();
            gxp_end(GXP_PRESENT, mp); /* included in GXP_COPY; subtracted when shown */
            gx_set_stage(GX_STAGE_DECODE);
        }
        efb_part = 0; /* what follows, the clear too, is the next picture's */
        bind_efb();
    } else {
        gx_stats.tex_copies++;
        efb_part++;
        int depth = (gx.bp[0x43] & 7) == 3;
        static int ram_copies = -1;
        if (ram_copies < 0) {
            const char *e = getenv("RRE_GX_COPY_RAM");
            ram_copies = e && *e == '1';
        }
        if (depth || ram_copies || !gpu_copy(cmd, sx, sy, w, h)) {
            read_rect(sx, sy, w, h, depth);
            gx_encode_efb_copy(cmd, sx, sy, w, h, rb_fetch);
        } else if (dump_frame) {
            uint32_t dest = (gx.bp[0x4B] & 0xFFFFFF) << 5;
            GpuCopy *g = find_gpu_copy(dest);
            if (g) {
                char what[48];
                snprintf(what, sizeof what, "copy-%06X-to-%06X", (unsigned)cmd, (unsigned)dest);
                dump_fb(g->fbo, SC(g->w), SC(g->h), what);
            }
        }
        bind_efb();
    }

    if (cmd & (1u << 11)) { /* clear the source rectangle */
        uint32_t ar = gx.bp[0x4F], gb = gx.bp[0x50];
        int cupd = (gx.bp[0x41] >> 3) & 1, aupd = (gx.bp[0x41] >> 4) & 1, zupd = (gx.bp[0x40] >> 4) & 1;
        static int logged;
        if (logged < 16 && cupd != aupd) {
            logged++;
            rre_log("gx-gl: copy-clear with colour %d, alpha %d, depth %d\n", cupd, aupd, zupd);
        }
        const float rgba[4] = {(float)(ar & 255) / 255.0f, (float)((gb >> 8) & 255) / 255.0f, (float)(gb & 255) / 255.0f,
                               (float)((ar >> 8) & 255) / 255.0f};
        if (cupd || aupd || zupd)
            clear_rect(sx, sy, w, h, cupd, aupd, zupd, rgba, (float)(gx.bp[0x51] & 0xFFFFFF) / 16777215.0f);
    }
    if ((cmd >> 14) & 1) {
        efb_drawn = 0;
        if (dump_frame)
            dump_pictures++;
        dump_frame = 0, dump_step = 0;
        if (gx_gl_dump_prefix && dump_pictures < 6 && rre_race_passes > 200 && ++dump_count % 400 == 0)
            dump_frame = 1;
        bind_efb();
    }
}

/* Draw the last display copy's rectangle of tex (the EFB's layout) over the
 * whole viewport of the bound framebuffer. */
static void draw_efb_rect(GLuint tex)
{
    draw_efb_rect_with(tex, present_prog, present_rect_loc);
}
static void draw_efb_rect_with(GLuint tex, GLuint prog, GLint rect_loc)
{
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
#ifndef __vita__
    glDisable(GL_COLOR_LOGIC_OP);
#endif
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glUseProgram(prog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    /* EFB rows are stored bottom-up: the copy's top row is at v = 1 - y / H */
    float u0 = (float)xfb_rect[0] / EFB_W, uw = (float)xfb_rect[2] / EFB_W;
    float v0 = 1.0f - (float)(xfb_rect[1] + xfb_rect[3]) / EFB_H, vh = (float)xfb_rect[3] / EFB_H;
    glUniform4f(rect_loc, u0, v0, uw, vh);
    static const float quad[8] = {-1, -1, 1, -1, -1, 1, 1, 1};
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    for (GLuint i = 1; i < 12; i++)
        glDisableVertexAttribArray(i);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, quad);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    gl_state_unknown();
}

/*
 * Show the picture a display copy kept (deferred presents). The host's present
 * waits for the screen's refresh (the Vita: vglWaitVblankStart). Done at the copy,
 * that wait held up every command after it, the game's draw-done among them, and
 * the game only then started waiting for its own next VI: most frames took two
 * refreshes (menus at 20-40 fps on the Vita). So the copy only keeps the picture,
 * and the GPU thread shows it when it has nothing queued, while the game waits
 * for its VI; or at the next display copy, whichever comes first.
 * RRE_PRESENT_NOW=1: present at the copy, as before.
 *
 * But not while the next picture is half drawn. Showing a picture means drawing
 * into the screen's framebuffer, and on the Vita switching away from the EFB ends
 * its GXM scene: depth isn't kept across scenes, so whatever the game drew after
 * that was tested against a cleared depth buffer. The cars' shadows, drawn last
 * and made only where their volumes are behind the scenery, vanished in those
 * pictures and came back in the next: they blinked (run50). The PC's GL keeps
 * depth, which is why it never showed. So once the game has drawn into the EFB
 * after a display copy, the picture waits for the next copy.
 */
void gx_gl_present_flush(void)
{
    if (!efb_drawn)
        present_now();
}

static void present_now(void)
{
    if (!present_pending)
        return;
    present_pending = 0;
    present_src = disp_tex;
    int stage = gx_stage;
    gx_set_stage(GX_STAGE_PRESENT);
    GxpMark mc = gxp_begin(GXP_COPY), mp = gxp_begin(GXP_PRESENT);
    rre_gx_present();
    gxp_end(GXP_PRESENT, mp); /* shown as presenting, not copying */
    gxp_end(GXP_COPY, mc);
    gx_set_stage(stage);
    present_src = efb_tex;
    bind_efb();
}

void gx_gl_present(int win_w, int win_h)
{
    batch_flush();
    gx_scene = GX_SCENE_SCREEN;
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    /* keep the 4:3 picture's shape: letterbox / pillarbox */
    int w = win_w, h = win_h;
    if (w * 3 > h * 4)
        w = h * 4 / 3;
    else
        h = w * 3 / 4;
    glViewport((win_w - w) / 2, (win_h - h) / 2, w, h);
    gx_jobs_settle(); /* the chip's memory for vertices is used again some pictures on */
    int mode = gx_gl_filter_mode & 3;
    GLuint sp = screen_get(mode);
    if (sp) {
        glUseProgram(sp);
        glUniform2f(screen_texel[mode], 1.0f / (float)RW, 1.0f / (float)RH);
        glUniform2f(screen_size[mode], (float)w, (float)h);
        draw_efb_rect_with(present_src, sp, screen_rect[mode]);
    } else {
        draw_efb_rect(present_src);
    }
    bind_efb();
}
