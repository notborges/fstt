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
/* Rows of g hold [gate | up], 2 * ff wide; o[r] = silu(gate) * up. */
void swiglu_rows(pool *p, const float *g, int M, int ff, float *o);

#endif
