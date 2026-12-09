/* Row operations shared by both models. */
#ifndef FSTT_OPS_H
#define FSTT_OPS_H
#include <arm_neon.h>
#include <math.h>
#include <time.h>

#include "pool.h"

static inline double now_ms(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6; }

/* D must be a multiple of 16. */
static inline void rmsnorm(const float *x, int D, const float *g, float eps, float *o) {
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0;
    for (int i = 0; i < D; i += 16) {
        const float32x4_t v0 = vld1q_f32(x + i), v1 = vld1q_f32(x + i + 4), v2 = vld1q_f32(x + i + 8),
                          v3 = vld1q_f32(x + i + 12);
        a0 = vfmaq_f32(a0, v0, v0); a1 = vfmaq_f32(a1, v1, v1); a2 = vfmaq_f32(a2, v2, v2); a3 = vfmaq_f32(a3, v3, v3);
    }
    const float ss = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    const float inv = 1.f / sqrtf(ss / (float)D + eps);
    for (int i = 0; i < D; i += 4) vst1q_f32(o + i, vmulq_f32(vmulq_n_f32(vld1q_f32(x + i), inv), vld1q_f32(g + i)));
}

/* LayerNorm with gain g and bias b (biased variance). D must be a multiple of 16. */
static inline void layernorm(const float *x, int D, const float *g, const float *b, float eps, float *o) {
    float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0, s2 = s0, s3 = s0;
    for (int i = 0; i < D; i += 16) {
        s0 = vaddq_f32(s0, vld1q_f32(x + i)); s1 = vaddq_f32(s1, vld1q_f32(x + i + 4));
        s2 = vaddq_f32(s2, vld1q_f32(x + i + 8)); s3 = vaddq_f32(s3, vld1q_f32(x + i + 12));
    }
    const float mean = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) / (float)D;
    const float32x4_t mu = vdupq_n_f32(mean);
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0;
    for (int i = 0; i < D; i += 16) {
        const float32x4_t v0 = vsubq_f32(vld1q_f32(x + i), mu), v1 = vsubq_f32(vld1q_f32(x + i + 4), mu),
                          v2 = vsubq_f32(vld1q_f32(x + i + 8), mu), v3 = vsubq_f32(vld1q_f32(x + i + 12), mu);
        a0 = vfmaq_f32(a0, v0, v0); a1 = vfmaq_f32(a1, v1, v1); a2 = vfmaq_f32(a2, v2, v2); a3 = vfmaq_f32(a3, v3, v3);
    }
    const float var = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) / (float)D;
    const float32x4_t inv = vdupq_n_f32(1.f / sqrtf(var + eps));
    for (int i = 0; i < D; i += 4) {
        const float32x4_t n = vmulq_f32(vsubq_f32(vld1q_f32(x + i), mu), inv);
        vst1q_f32(o + i, vaddq_f32(vmulq_f32(n, vld1q_f32(g + i)), vld1q_f32(b + i)));
    }
}

/* Rotary embedding on split halves: v[i] pairs with v[i + half]. */
static inline void rope(float *v, int half, const float *cs, const float *sn) {
    for (int i = 0; i < half; i++) {
        const float a = v[i], b = v[i + half];
        v[i] = a * cs[i] - b * sn[i];
        v[i + half] = b * cs[i] + a * sn[i];
    }
}

/* Run fn(ctx, row, thread) for every row in [0, M), a few contiguous chunks per thread. */
void par_rows(pool *p, int M, pool_fn fn, void *ctx);
void rmsnorm_rows(pool *p, const float *x, int M, int D, const float *g, float eps, float *o);
void layernorm_rows(pool *p, const float *x, int M, int D, const float *g, const float *b, float eps, float *o);
/* In-place SiLU over M rows of D. */
void silu_rows(pool *p, float *x, int M, int D);
/* Rows of g hold [gate | up], 2 * ff wide; o[r] = silu(gate) * up. */
void swiglu_rows(pool *p, const float *g, int M, int ff, float *o);

#endif
