/* Log-mel features and the convolutional 8x subsampling (three stride-2 stages, SiLU). The subsampling runs in
 * strips of SUB_STRIP output frames so its buffers stay small. */
#pragma clang fp contract(off)
#include <arm_neon.h>
#include <string.h>

#include "mel.h"
#include "simd.h"
#include "stt.h"

#define STRIP2 (2 * SUB_STRIP + 1) /* stage-2 rows one strip reads */
#define STRIP1 (2 * STRIP2 + 1)    /* stage-1 rows */

size_t subsample_floats(const fstt_cfg_t *c) {
    const size_t C = c->C, F1 = c->n_mel / 2, F2 = F1 / 2, F3 = F2 / 2;
    return STRIP1 * F1 * C + 2 * STRIP2 * F2 * C + 2 * SUB_STRIP * F3 * C + 5 * 16;
}

typedef struct { const fstt *m; const float *pcm; int n, Tm, chunk; float *mel; } meljob;
static void mel_task(void *a, int t, int th) {
    (void)th;
    const meljob *j = a;
    const int t0 = t * j->chunk, t1 = t0 + j->chunk < j->Tm ? t0 + j->chunk : j->Tm;
    mel_compute(j->m->window, j->m->fb, j->m->c.n_mel, j->pcm, j->n, t0, t1, j->mel);
}

/* First 3x3 stride-2 convolution (1 -> C channels) for output time row t1lo + r, then SiLU. */
typedef struct { const fstt *m; const float *mel; int Tm, t1lo; float *s1; } c0job;
static void conv0_task(void *a, int r, int th) {
    (void)th;
    const c0job *j = a;
    const fstt_cfg_t *c = &j->m->c;
    const int C = c->C, F0 = c->n_mel, F1 = F0 / 2, t1 = j->t1lo + r;
    float *o = j->s1 + (long)r * F1 * C;
    for (int f = 0; f < F1; f++) {
        float *of = o + (long)f * C;
        memcpy(of, j->m->c0b, sizeof(float) * C);
        for (int kh = 0; kh < 3; kh++) {
            const int ti = 2 * t1 + kh - 1;
            if (ti < 0 || ti >= j->Tm) continue;
            for (int kw = 0; kw < 3; kw++) {
                const int fi = 2 * f + kw - 1;
                if (fi < 0 || fi >= F0) continue;
                const float xv = j->mel[(long)ti * F0 + fi];
                const float *w = j->m->c0w + (kh * 3 + kw) * C;
                for (int ch = 0; ch < C; ch++) of[ch] += w[ch] * xv;
            }
        }
    }
    silu_vec(o, (long)F1 * C);
}

/* Depthwise 3x3 stride-2 convolution with padding 1. `in` holds input rows [lo, ...) of [Fi][C]; output row
 * tout0 + r reads input rows 2t-1 .. 2t+1 (zero outside [0, Tin)). */
typedef struct { const float *in, *w, *b; float *out; int lo, Tin, Fi, C, tout0; } dwjob;
static void dw_task(void *a, int r, int th) {
    (void)th;
    const dwjob *j = a;
    const int Fi = j->Fi, Fo = Fi / 2, C = j->C, t = j->tout0 + r, nv = C / 4;
    float *out = j->out + (long)r * Fo * C;
    for (int f = 0; f < Fo; f++) {
        float32x4_t acc[64];
        for (int v = 0; v < nv; v++) acc[v] = vld1q_f32(j->b + 4 * v);
        for (int kh = 0; kh < 3; kh++) {
            const int ti = 2 * t + kh - 1;
            if (ti < 0 || ti >= j->Tin) continue;
            for (int kw = 0; kw < 3; kw++) {
                const int fi = 2 * f + kw - 1;
                if (fi < 0 || fi >= Fi) continue;
                const float *x = j->in + ((long)(ti - j->lo) * Fi + fi) * C, *wk = j->w + (kh * 3 + kw) * C;
                for (int v = 0; v < nv; v++) acc[v] = vfmaq_f32(acc[v], vld1q_f32(x + 4 * v), vld1q_f32(wk + 4 * v));
            }
        }
        for (int v = 0; v < nv; v++) vst1q_f32(out + (long)f * C + 4 * v, acc[v]);
    }
}

typedef struct { float *x; long chunk, n; } siljob;
static void silu_task(void *a, int t, int th) {
    (void)th;
    const siljob *j = a;
    const long i0 = t * j->chunk, i1 = i0 + j->chunk < j->n ? i0 + j->chunk : j->n;
    silu_vec(j->x + i0, i1 - i0);
}
static void silu_par(fstt *m, float *x, long n) {
    siljob j = {x, 16384, n};
    pool_run(m->pool, (int)((n + j.chunk - 1) / j.chunk), silu_task, &j);
}

void subsample(fstt *m, const float *mel, int Tm, int T3, float *x, carver *cv) {
    const fstt_cfg_t *c = &m->c;
    const int C = c->C, F1 = c->n_mel / 2, F2 = F1 / 2, F3 = F2 / 2;
    const int T1 = (Tm - 1) / 2 + 1, T2 = (T1 - 1) / 2 + 1;
    float *s1 = carve(cv, (long)STRIP1 * F1 * C), *s2 = carve(cv, (long)STRIP2 * F2 * C);
    float *s3 = carve(cv, (long)STRIP2 * F2 * C), *s4 = carve(cv, (long)SUB_STRIP * F3 * C);
    float *feat = carve(cv, (long)SUB_STRIP * F3 * C);
    for (int t3a = 0; t3a < T3; t3a += SUB_STRIP) {
        const int n3 = T3 - t3a < SUB_STRIP ? T3 - t3a : SUB_STRIP;
        const int t2lo = 2 * t3a - 1 > 0 ? 2 * t3a - 1 : 0, t2hi = 2 * (t3a + n3) < T2 ? 2 * (t3a + n3) : T2;
        const int t1lo = 2 * t2lo - 1 > 0 ? 2 * t2lo - 1 : 0, t1hi = 2 * t2hi < T1 ? 2 * t2hi : T1;
        c0job cj = {m, mel, Tm, t1lo, s1};
        pool_run(m->pool, t1hi - t1lo, conv0_task, &cj);
        dwjob d1 = {s1, m->dw1w, m->dw1b, s2, t1lo, T1, F1, C, t2lo};
        pool_run(m->pool, t2hi - t2lo, dw_task, &d1);
        gemm_run(&m->g, &m->pw1, s2, (t2hi - t2lo) * F2, m->pw1b, s3, 0);
        silu_par(m, s3, (long)(t2hi - t2lo) * F2 * C);
        dwjob d2 = {s3, m->dw2w, m->dw2b, s4, t2lo, T2, F2, C, t3a};
        pool_run(m->pool, n3, dw_task, &d2);
        gemm_run(&m->g, &m->pw2, s4, n3 * F3, m->pw2b, feat, 0);
        silu_par(m, feat, (long)n3 * F3 * C);
        gemm_run(&m->g, &m->out, feat, n3, m->outb, x + (long)t3a * c->d_enc, 0);
    }
}

void mel_features(fstt *m, const float *pcm, int n, int Tm, float *mel) {
    meljob mj = {m, pcm, n, Tm, 32, mel};
    pool_run(m->pool, (Tm + mj.chunk - 1) / mj.chunk, mel_task, &mj);
    mel_normalize(mel, Tm, m->c.n_mel);
}
