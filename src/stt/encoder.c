/* Conformer encoder: macaron FFN, self-attention with QK-norm and RoPE, convolution module, FFN. */
#pragma clang fp contract(off)
#include <Accelerate/Accelerate.h>
#include <string.h>

#include "ops.h"
#include "simd.h"
#include "stt.h"

/* Three buffers are reused by phase. FFN and convolution: big holds the gate/up product, mid the activation.
 * Self-attention: mid holds the fused QKV projection, big the per-head Q/K/V copies and score matrices, and h the
 * attention output. */
static size_t big_floats(const fstt_cfg_t *c, int T, int nt) {
    const size_t a = (size_t)T * 2 * c->dff_enc, b = 3ull * T * c->d_enc + (size_t)nt * T * T;
    return a > b ? a : b;
}
static size_t mid_floats(const fstt_cfg_t *c, int T) {
    const size_t a = (size_t)T * c->dff_enc, b = 3ull * T * c->d_enc;
    return a > b ? a : b;
}
size_t encoder_floats(const fstt_cfg_t *c, int T, int nt) {
    return (size_t)T * c->d_enc + big_floats(c, T, nt) + mid_floats(c, T) + 3 * 16;
}

typedef struct {
    const fstt *m;
    const elayer *l;
    const float *qkv, *cs, *sn;
    float *hq, *hk, *hv, *S, *att;
    int T;
} attjob;

static void attention_head(void *a, int hd, int th) {
    const attjob *j = a;
    const fstt_cfg_t *c = &j->m->c;
    const int d = c->d_enc, dk = c->dk_enc, half = dk / 2, T = j->T;
    float *hq = j->hq + (long)hd * T * dk, *hk = j->hk + (long)hd * T * dk, *hv = j->hv + (long)hd * T * dk;
    for (int t = 0; t < T; t++) {
        const float *r = j->qkv + (long)t * 3 * d + hd * dk;
        rmsnorm(r, dk, j->l->qn, c->eps_enc, hq + (long)t * dk);
        rmsnorm(r + d, dk, j->l->kn, c->eps_enc, hk + (long)t * dk);
        rope(hq + (long)t * dk, half, j->cs + (long)t * half, j->sn + (long)t * half);
        rope(hk + (long)t * dk, half, j->cs + (long)t * half, j->sn + (long)t * half);
        memcpy(hv + (long)t * dk, r + 2 * d, sizeof(float) * dk);
    }
    float *S = j->S + (long)th * T * T;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, T, dk, 1.f, hq, dk, hk, dk, 0.f, S, T);
    for (int t = 0; t < T; t++) softmax_vec(S + (long)t * T, T);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, T, dk, T, 1.f, S, T, hv, dk, 0.f, j->att + hd * dk, d);
}

typedef struct { const float *in; float *o; int d; } glujob;
static void glu_task(void *a, int t, int th) {
    (void)th;
    const glujob *j = a;
    const float *r = j->in + (long)t * 2 * j->d;
    glu_vec(r, r + j->d, j->o + (long)t * j->d, j->d);
}

/* Depthwise convolution over time (kernel K, same padding) on the GLU output, then SiLU. */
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

static void ffn(fstt *m, float *x, int T, int k, const elayer *l, float *h, float *big, float *mid) {
    const fstt_cfg_t *c = &m->c;
    rmsnorm_rows(m->pool, x, T, c->d_enc, l->ff_ln[k], c->eps_enc, h);
    gemm_run(&m->g, &l->ff_gu[k], h, T, l->ff_gub[k], big, 0);
    swiglu_rows(m->pool, big, T, c->dff_enc, mid);
    gemm_run(&m->g, &l->ff_dn[k], mid, T, l->ff_dnb[k], x, 1);
}

void encoder(fstt *m, float *x, int T, carver cv) {
    const fstt_cfg_t *c = &m->c;
    const int d = c->d_enc;
    float *h = carve(&cv, (size_t)T * d), *big = carve(&cv, big_floats(c, T, m->nthreads)), *mid = carve(&cv, mid_floats(c, T));
    for (int i = 0; i < c->L_enc; i++) {
        const elayer *l = &m->enc[i];
        ffn(m, x, T, 0, l, h, big, mid);

        rmsnorm_rows(m->pool, x, T, d, l->at_ln, c->eps_enc, h);
        gemm_run(&m->g, &l->qkv, h, T, NULL, mid, 0);
        attjob aj = {m, l, mid, m->enc_cos, m->enc_sin, big, big + (long)T * d, big + 2L * T * d, big + 3L * T * d, h, T};
        pool_run(m->pool, c->H_enc, attention_head, &aj);
        gemm_run(&m->g, &l->ao, h, T, l->aob, x, 1);

        rmsnorm_rows(m->pool, x, T, d, l->cv_ln, c->eps_enc, h);
        gemm_run(&m->g, &l->pw1, h, T, l->pw1b, big, 0);
        glujob gj = {big, mid, d};
        par_rows(m->pool, T, glu_task, &gj);
        dwconvjob cj = {mid, h, l->dww, l->dwb, T, d, c->ksz};
        par_rows(m->pool, T, dwconv_task, &cj);
        gemm_run(&m->g, &l->pw2, h, T, l->pw2b, x, 1);

        ffn(m, x, T, 1, l, h, big, mid);
    }
    rmsnorm_rows(m->pool, x, T, d, m->e_fln, c->eps_enc, x);
}
