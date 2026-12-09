/* NEON elementwise helpers: fast exp (max rel. error ~2e-7 on the range used), SiLU, sigmoid. */
#ifndef FSTT_SIMD_H
#define FSTT_SIMD_H
#include <arm_neon.h>
#include <math.h>

static inline float32x4_t vexpq(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(88.3f));
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
    r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    const float32x4_t r2 = vmulq_f32(r, r);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.f)), p, r2);
    const int32x4_t e = vshlq_n_s32(vcvtq_s32_f32(n), 23);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), e));
}
static inline float32x4_t vsigmoidq(float32x4_t x) {
    return vdivq_f32(vdupq_n_f32(1.f), vaddq_f32(vdupq_n_f32(1.f), vexpq(vnegq_f32(x))));
}
static inline float32x4_t vsiluq(float32x4_t x) { return vmulq_f32(x, vsigmoidq(x)); }

static inline float sexp(float x) { return vgetq_lane_f32(vexpq(vdupq_n_f32(x)), 0); }

/* in place SiLU over n floats */
static inline void silu_vec(float *x, long n) {
    long i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, vsiluq(vld1q_f32(x + i)));
    for (; i < n; i++) x[i] = x[i] / (1.f + sexp(-x[i]));
}
/* o[i] = silu(g[i]) * u[i] */
static inline void swiglu_vec(const float *g, const float *u, float *o, long n) {
    long i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(o + i, vmulq_f32(vsiluq(vld1q_f32(g + i)), vld1q_f32(u + i)));
    for (; i < n; i++) o[i] = g[i] / (1.f + sexp(-g[i])) * u[i];
}
/* o[i] = a[i] * sigmoid(b[i]) */
static inline void glu_vec(const float *a, const float *b, float *o, long n) {
    long i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(o + i, vmulq_f32(vld1q_f32(a + i), vsigmoidq(vld1q_f32(b + i))));
    for (; i < n; i++) o[i] = a[i] / (1.f + sexp(-b[i]));
}
/* in place softmax */
static inline void softmax_vec(float *s, int n) {
    float32x4_t mx4 = vdupq_n_f32(-INFINITY);
    int i = 0;
    for (; i + 4 <= n; i += 4) mx4 = vmaxq_f32(mx4, vld1q_f32(s + i));
    float mx = vmaxvq_f32(mx4);
    for (; i < n; i++) mx = s[i] > mx ? s[i] : mx;
    const float32x4_t m4 = vdupq_n_f32(mx);
    float32x4_t sum4 = vdupq_n_f32(0.f);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t e = vexpq(vsubq_f32(vld1q_f32(s + i), m4));
        vst1q_f32(s + i, e);
        sum4 = vaddq_f32(sum4, e);
    }
    float sum = vaddvq_f32(sum4);
    for (; i < n; i++) { s[i] = sexp(s[i] - mx); sum += s[i]; }
    const float32x4_t inv = vdupq_n_f32(1.f / sum);
    i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(s + i, vmulq_f32(vld1q_f32(s + i), inv));
    for (; i < n; i++) s[i] *= 1.f / sum;
}
#endif
