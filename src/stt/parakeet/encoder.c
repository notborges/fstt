/* FastConformer encoder: macaron FFN, self-attention with Transformer-XL relative positions, convolution module, FFN,
 * then a LayerNorm per block. */
#pragma clang fp contract(off)
#include <Accelerate/Accelerate.h>
#include <string.h>

#include "ops.h"
#include "parakeet.h"
#include "simd.h"

#define QB 32 /* query rows per attention task */

/* Per-thread attention scratch: content scores [QB][T], position scores [QB][T + QB - 1], q + u and q + v [QB][dk]. */
static size_t head_floats(const fstt_pk_cfg_t *c, int T) {
    return (size_t)QB * T + (size_t)QB * (T + QB - 1) + 2ull * QB * c->dk + 16;
}

/* h holds normalized rows, then the attention output. big holds the FFN hidden rows, the fused QKV or the conv
 * module's pointwise output. pos holds the projected positions, or the GLU output in the conv module. */
size_t pk_encoder_floats(const fstt *m, int T) {
    const fstt_pk_cfg_t *c = &m->pk->c;
    const size_t big = (size_t)T * (c->dff > 3 * c->d ? c->dff : 3 * c->d);
    return (size_t)T * c->d + big + (size_t)(2 * T - 1) * c->d + (size_t)m->nthreads * head_floats(c, T) + 4 * 16;
}

typedef struct {
    const fstt_pk_cfg_t *c;
    const pk_layer *l;
    const float *qkv, *P;
    float *scr, *att;
    int T, nb;
} attjob;

/* Query rows [i0, i1) of one head. score[i][j] = (q_i + u) . k_j + (q_i + v) . P[T - 1 - i + j], with 1/sqrt(dk)
 * folded into q, u and v. Those rows only reach positions P[T - i1 .. 2T - 2 - i0]. */
static void attention_block(void *a, int task, int th) {
    const attjob *j = a;
    const int d = j->c->d, dk = j->c->dk, T = j->T, hd = task / j->nb, i0 = task % j->nb * QB;
    const int n = T - i0 < QB ? T - i0 : QB, i1 = i0 + n, W = T + n - 1;
    float *S = j->scr + (size_t)th * head_floats(j->c, T), *B = S + (size_t)QB * T, *qu = B + (size_t)QB * (T + QB - 1),
          *qv = qu + (size_t)QB * dk;
    const float *u = j->l->u + hd * dk, *v = j->l->v + hd * dk;
    for (int r = 0; r < n; r++) {
        const float *q = j->qkv + (size_t)(i0 + r) * 3 * d + hd * dk;
        for (int i = 0; i < dk; i += 4) {
            const float32x4_t qi = vld1q_f32(q + i);
            vst1q_f32(qu + (size_t)r * dk + i, vaddq_f32(qi, vld1q_f32(u + i)));
            vst1q_f32(qv + (size_t)r * dk + i, vaddq_f32(qi, vld1q_f32(v + i)));
        }
    }
    const float *K = j->qkv + d + hd * dk, *V = j->qkv + 2 * d + hd * dk, *P = j->P + (size_t)(T - i1) * d + hd * dk;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, T, dk, 1.f, qu, dk, K, 3 * d, 0.f, S, T);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, W, dk, 1.f, qv, dk, P, d, 0.f, B, W);
    for (int r = 0; r < n; r++) {
        float *s = S + (size_t)r * T;
        const float *b = B + (size_t)r * W + (n - 1 - r);
        int i = 0;
        for (; i + 4 <= T; i += 4) vst1q_f32(s + i, vaddq_f32(vld1q_f32(s + i), vld1q_f32(b + i)));
        for (; i < T; i++) s[i] += b[i];
        softmax_vec(s, T);
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, dk, T, 1.f, S, T, V, 3 * d, 0.f,
                j->att + (size_t)i0 * d + hd * dk, d);
}

static void ffn(fstt *m, float *x, int T, int k, const pk_layer *l, float *h, float *big) {
    const fstt_pk_cfg_t *c = &m->pk->c;
    layernorm_rows(m->pool, x, T, c->d, l->ff_ln[k], l->ff_lnb[k], c->eps, h);
    gemm_run(&m->g, &l->ff_up[k], h, T, l->ff_upb[k], big, 0);
    silu_rows(m->pool, big, T, c->dff);
    gemm_run(&m->g, &l->ff_dn[k], big, T, l->ff_dnb[k], x, 1);
}

void pk_encoder(fstt *m, float *x, int T, carver cv) {
    const struct parakeet *pk = m->pk;
    const fstt_pk_cfg_t *c = &pk->c;
    const int d = c->d;
    float *h = carve(&cv, (size_t)T * d), *big = carve(&cv, (size_t)T * (c->dff > 3 * d ? c->dff : 3 * d));
    float *pos = carve(&cv, (size_t)(2 * T - 1) * d), *scr = carve(&cv, (size_t)m->nthreads * head_floats(c, T));
    const float *pe = pk->pe + (size_t)(pk->max_t - T) * d;
    for (int i = 0; i < c->L; i++) {
        const pk_layer *l = &pk->enc[i];
        ffn(m, x, T, 0, l, h, big);

        layernorm_rows(m->pool, x, T, d, l->at_ln, l->at_lnb, c->eps, h);
        gemm_run(&m->g, &l->qkv, h, T, l->qkvb, big, 0);
        gemm_run(&m->g, &l->pos, pe, 2 * T - 1, NULL, pos, 0);
        attjob aj = {c, l, big, pos, scr, h, T, (T + QB - 1) / QB};
        pool_run(m->pool, c->H * aj.nb, attention_block, &aj);
        gemm_run(&m->g, &l->ao, h, T, l->aob, x, 1);

        layernorm_rows(m->pool, x, T, d, l->cv_ln, l->cv_lnb, c->eps, h);
        gemm_run(&m->g, &l->pw1, h, T, l->pw1b, big, 0);
        glu_dwconv(m->pool, big, T, d, l->dww, l->dwb, c->ksz, pos, h);
        gemm_run(&m->g, &l->pw2, h, T, l->pw2b, x, 1);

        ffn(m, x, T, 1, l, h, big);
        layernorm_rows(m->pool, x, T, d, l->out_ln, l->out_lnb, c->eps, x);
    }
}
