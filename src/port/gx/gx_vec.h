/*
 * Four floats at a time, for the vertex kernel (gx_xform.c): NEON on the Vita, GCC's
 * vector types elsewhere, so that the same kernel is checked on the PC.
 * NEON has no divide or square root on the Cortex-A9: v4_recip and v4_rsqrt are its
 * estimates refined twice (good to a unit or two in the last place).
 */
#ifndef RRE_GX_VEC_H
#define RRE_GX_VEC_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
typedef float32x4_t v4;
typedef uint32x4_t v4u;
static inline v4 v4_set(float x) { return vdupq_n_f32(x); }
static inline v4u v4u_set(uint32_t x) { return vdupq_n_u32(x); }
static inline v4 v4_add(v4 a, v4 b) { return vaddq_f32(a, b); }
static inline v4 v4_mul(v4 a, v4 b) { return vmulq_f32(a, b); }
static inline v4 v4_muln(v4 a, float b) { return vmulq_n_f32(a, b); }
static inline v4 v4_madd(v4 a, v4 b, v4 c) { return vmlaq_f32(a, b, c); }         /* a + b c */
static inline v4 v4_maddn(v4 a, v4 b, float c) { return vmlaq_n_f32(a, b, c); }   /* a + b c */
static inline v4 v4_max0(v4 a) { return vmaxq_f32(a, vdupq_n_f32(0)); }
static inline v4 v4_min(v4 a, v4 b) { return vminq_f32(a, b); }
/* c where x >= 0 / where x != 0, else 0 */
static inline v4 v4_if_ge0(v4 x, v4 c) { return vreinterpretq_f32_u32(vandq_u32(vcgeq_f32(x, vdupq_n_f32(0)), vreinterpretq_u32_f32(c))); }
static inline v4 v4_if_not0(v4 x, v4 c) { return vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(c), vceqq_f32(x, vdupq_n_f32(0)))); }
static inline v4 v4_recip(v4 x)
{
    v4 e = vrecpeq_f32(x);
    e = vmulq_f32(e, vrecpsq_f32(x, e));
    return vmulq_f32(e, vrecpsq_f32(x, e));
}
static inline v4 v4_rsqrt(v4 x)
{
    v4 e = vrsqrteq_f32(x);
    e = vmulq_f32(e, vrsqrtsq_f32(vmulq_f32(x, e), e));
    return vmulq_f32(e, vrsqrtsq_f32(vmulq_f32(x, e), e));
}
static inline v4u v4_trunc(v4 x) { return vcvtq_u32_f32(x); } /* x >= 0 */
static inline v4 v4_byte(v4u w, int i) { return vcvtq_f32_u32(vandq_u32(vshlq_u32(w, vdupq_n_s32(-8 * i)), vdupq_n_u32(255))); }
static inline v4u v4u_rgb(v4u r, v4u g, v4u b) { return vorrq_u32(r, vorrq_u32(vshlq_n_u32(g, 8), vshlq_n_u32(b, 16))); }
static inline v4u v4u_mix(v4u rgb, v4u a) { return vbslq_u32(vdupq_n_u32(0x00FFFFFFu), rgb, a); } /* a's top byte */
static inline v4u v4u_load(const uint32_t p[4]) { return vld1q_u32(p); }
static inline void v4u_lanes(v4u a, uint8_t *const o[4])
{
    vst1q_lane_u32((uint32_t *)(void *)o[0], a, 0), vst1q_lane_u32((uint32_t *)(void *)o[1], a, 1);
    vst1q_lane_u32((uint32_t *)(void *)o[2], a, 2), vst1q_lane_u32((uint32_t *)(void *)o[3], a, 3);
}
static inline v4 v4_be(const uint8_t *p) { return vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(p))); }
static inline v4 v4_be_pair(const uint8_t *p, const uint8_t *q)
{
    return vreinterpretq_f32_u8(vrev32q_u8(vcombine_u8(vld1_u8(p), vld1_u8(q))));
}
/* three (two) big-endian floats at each pointer (16 (8) bytes are read) */
static inline void v4_load3(const uint8_t *const p[4], v4 o[3])
{
    float32x4x2_t a = vtrnq_f32(v4_be(p[0]), v4_be(p[1])), b = vtrnq_f32(v4_be(p[2]), v4_be(p[3]));
    o[0] = vcombine_f32(vget_low_f32(a.val[0]), vget_low_f32(b.val[0]));
    o[1] = vcombine_f32(vget_low_f32(a.val[1]), vget_low_f32(b.val[1]));
    o[2] = vcombine_f32(vget_high_f32(a.val[0]), vget_high_f32(b.val[0]));
}
static inline void v4_load2(const uint8_t *const p[4], v4 o[2])
{
    float32x4_t a = v4_be_pair(p[0], p[2]);
    float32x4_t b = v4_be_pair(p[1], p[3]);
    float32x4x2_t t = vtrnq_f32(a, b);
    o[0] = t.val[0], o[1] = t.val[1];
}
static inline void v4_store3(uint8_t *const o[4], int at, v4 x, v4 y, v4 z)
{
    float32x4x3_t v = {{x, y, z}};
    vst3q_lane_f32((float *)(void *)(o[0] + at), v, 0), vst3q_lane_f32((float *)(void *)(o[1] + at), v, 1);
    vst3q_lane_f32((float *)(void *)(o[2] + at), v, 2), vst3q_lane_f32((float *)(void *)(o[3] + at), v, 3);
}
static inline v4 v4_get(const uint8_t *p) { return vld1q_f32((const float *)(const void *)p); }
static inline v4u v4u_get(const uint8_t *p) { return vld1q_u32((const uint32_t *)(const void *)p); }
static inline void v4_put(uint8_t *o, v4 a) { vst1q_f32((float *)(void *)o, a); }
/* three big-endian floats and 1 */
static inline void v4_pos(uint8_t *o, const uint8_t *p) { vst1q_f32((float *)(void *)o, vsetq_lane_f32(1.0f, v4_be(p), 3)); }
#else
typedef float v4 __attribute__((vector_size(16)));
typedef uint32_t v4u __attribute__((vector_size(16)));
typedef int32_t v4i __attribute__((vector_size(16)));
static inline v4 v4_set(float x) { return (v4){x, x, x, x}; }
static inline v4u v4u_set(uint32_t x) { return (v4u){x, x, x, x}; }
static inline v4 v4_add(v4 a, v4 b) { return a + b; }
static inline v4 v4_mul(v4 a, v4 b) { return a * b; }
static inline v4 v4_muln(v4 a, float b) { return a * v4_set(b); }
static inline v4 v4_madd(v4 a, v4 b, v4 c) { return a + b * c; }
static inline v4 v4_maddn(v4 a, v4 b, float c) { return a + b * v4_set(c); }
static inline v4 v4_max0(v4 a) { return (v4)((v4i)a & (a > v4_set(0))); }
static inline v4 v4_min(v4 a, v4 b) { v4i m = a < b; return (v4)(((v4i)a & m) | ((v4i)b & ~m)); }
static inline v4 v4_if_ge0(v4 x, v4 c) { return (v4)((v4i)c & (x >= v4_set(0))); }
static inline v4 v4_if_not0(v4 x, v4 c) { return (v4)((v4i)c & (x != v4_set(0))); }
static inline v4 v4_recip(v4 x) { return v4_set(1) / x; }
static inline v4 v4_rsqrt(v4 x) { return (v4){1 / sqrtf(x[0]), 1 / sqrtf(x[1]), 1 / sqrtf(x[2]), 1 / sqrtf(x[3])}; }
static inline v4u v4_trunc(v4 x) { return (v4u)__builtin_convertvector(x, v4i); }
static inline v4 v4_byte(v4u w, int i) { return __builtin_convertvector((v4i)(w >> (uint32_t)(8 * i) & 255u), v4); }
static inline v4u v4u_rgb(v4u r, v4u g, v4u b) { return r | g << 8 | b << 16; }
static inline v4u v4u_mix(v4u rgb, v4u a) { return (rgb & 0x00FFFFFFu) | (a & 0xFF000000u); }
static inline v4u v4u_load(const uint32_t p[4]) { return (v4u){p[0], p[1], p[2], p[3]}; }
static inline void v4u_lanes(v4u a, uint8_t *const o[4])
{
    for (int i = 0; i < 4; i++) {
        uint32_t w = a[i];
        memcpy(o[i], &w, 4);
    }
}
static inline float v4_be1(const uint8_t *p)
{
    uint32_t w;
    float f;
    memcpy(&w, p, 4);
    w = __builtin_bswap32(w);
    memcpy(&f, &w, 4);
    return f;
}
static inline void v4_load3(const uint8_t *const p[4], v4 o[3])
{
    for (int c = 0; c < 3; c++)
        o[c] = (v4){v4_be1(p[0] + 4 * c), v4_be1(p[1] + 4 * c), v4_be1(p[2] + 4 * c), v4_be1(p[3] + 4 * c)};
}
static inline void v4_load2(const uint8_t *const p[4], v4 o[2])
{
    for (int c = 0; c < 2; c++)
        o[c] = (v4){v4_be1(p[0] + 4 * c), v4_be1(p[1] + 4 * c), v4_be1(p[2] + 4 * c), v4_be1(p[3] + 4 * c)};
}
static inline void v4_store3(uint8_t *const o[4], int at, v4 x, v4 y, v4 z)
{
    for (int i = 0; i < 4; i++) {
        float f[3] = {x[i], y[i], z[i]};
        memcpy(o[i] + at, f, 12);
    }
}
static inline v4 v4_get(const uint8_t *p) { v4 a; memcpy(&a, p, 16); return a; }
static inline v4u v4u_get(const uint8_t *p) { v4u a; memcpy(&a, p, 16); return a; }
static inline void v4_put(uint8_t *o, v4 a) { memcpy(o, &a, 16); }
static inline void v4_pos(uint8_t *o, const uint8_t *p)
{
    float f[4] = {v4_be1(p), v4_be1(p + 4), v4_be1(p + 8), 1.0f};
    memcpy(o, f, 16);
}
#endif

#endif