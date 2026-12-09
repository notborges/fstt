/* The middle of the Conformer convolution module, shared by every encoder. */
#pragma clang fp contract(off)
#include <string.h>

#include "ops.h"
#include "simd.h"
#include "stt.h"

typedef struct { const float *in; float *o; int d; } glujob;
static void glu_task(void *a, int t, int th) {
    (void)th;
    const glujob *j = a;
    const float *r = j->in + (long)t * 2 * j->d;
    glu_vec(r, r + j->d, j->o + (long)t * j->d, j->d);
}

typedef struct { const float *g; float *o; const float *w, *b; int T, d, K; } dwconvjob;
static void dwconv_task(void *a, int t, int th) {
    (void)th;
    const dwconvjob *j = a;
    const int pad = (j->K - 1) / 2, d = j->d;
    float *o = j->o + (long)t * d;
    memcpy(o, j->b, sizeof(float) * d);
    for (int k = 0; k < j->K; k++) {
        const int ti = t + k - pad;
        if (ti < 0 || ti >= j->T) continue;
        const float *x = j->g + (long)ti * d, *w = j->w + (long)k * d;
        for (int ch = 0; ch < d; ch++) o[ch] += w[ch] * x[ch];
    }
    silu_vec(o, d);
}

void glu_dwconv(pool *p, const float *in, int T, int d, const float *w, const float *b, int K, float *mid, float *out) {
    glujob gj = {in, mid, d};
    par_rows(p, T, glu_task, &gj);
    dwconvjob cj = {mid, out, w, b, T, d, K};
    par_rows(p, T, dwconv_task, &cj);
}
