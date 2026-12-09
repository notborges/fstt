#pragma clang fp contract(off)
#include <math.h>
#include <stdlib.h>

#include "ops.h"
#include "llm.h"

/* The vocabulary projection runs in this many column blocks with a running argmax, so only n x V / HEAD_BLOCKS
 * logits exist at once. 3 saves 8 MB at no cost; more blocks slow verification passes. */
#define HEAD_BLOCKS 3

static void ensure_rope(fstt_llm *l, int T) {
    const int half = l->c.dk / 2;
    for (; l->rope_n < T; l->rope_n++)
        for (int i = 0; i < half; i++) {
            const double f = pow((double)l->c.theta, -2.0 * i / l->c.dk), a = l->rope_n * f;
            l->cs[(size_t)l->rope_n * half + i] = (float)cos(a);
            l->sn[(size_t)l->rope_n * half + i] = (float)sin(a);
        }
}

/* Activation buffers for M rows and RoPE tables for the first `positions` positions. */
int ensure_rows(fstt_llm *l, int M, int positions) {
    if (!l->scr) return -1;
    ensure_rope(l, positions);
    if (M <= l->buf_rows) return 0;
    const fstt_llm_cfg_t *c = &l->c;
    const size_t d = c->d, qkvw = (size_t)(c->H + 2 * c->Hkv) * c->dk, qd = (size_t)c->H * c->dk, ff = c->dff;
    free(l->x);
    l->x = malloc((size_t)M * (d * 2 + qkvw + qd + 3 * ff) * sizeof(float));
    if (!l->x) {
        l->buf_rows = 0;
        return -1;
    }
    l->h = l->x + (size_t)M * d;
    l->qkv = l->h + (size_t)M * d;
    l->att = l->qkv + (size_t)M * qkvw;
    l->gbuf = l->att + (size_t)M * qd;
    l->mid = l->gbuf + (size_t)M * 2 * ff;
    l->buf_rows = M;
    return 0;
}

void forward(fstt_llm *l, const int *toks, int M, int pos0) {
    const fstt_llm_cfg_t *c = &l->c;
    const int d = c->d;
    for (int r = 0; r < M; r++) mat_row(&l->emb, toks[r], l->x + (size_t)r * d);
    for (int li = 0; li < c->L; li++) {
        const layer *y = &l->ly[li];
        rmsnorm_rows(l->pool, l->x, M, d, y->ln1, c->eps, l->h);
        gemm_run(&l->g, &y->qkv, l->h, M, NULL, l->qkv, 0);
        attention(l, li, pos0, M);
        gemm_run(&l->g, &y->o, l->att, M, NULL, l->x, 1);
        rmsnorm_rows(l->pool, l->x, M, d, y->ln2, c->eps, l->h);
        gemm_run(&l->g, &y->gu, l->h, M, NULL, l->gbuf, 0);
        swiglu_rows(l->pool, l->gbuf, M, c->dff, l->mid);
        gemm_run(&l->g, &y->dn, l->mid, M, NULL, l->x, 1);
    }
}

/* First index of the maximum, as a single pass over all logits would pick. */
static int argmax(const float *v, int n) {
    float32x4_t best = vdupq_n_f32(-INFINITY);
    int i = 0;
    for (; i + 4 <= n; i += 4) best = vmaxq_f32(best, vld1q_f32(v + i));
    float b = vmaxvq_f32(best);
    for (; i < n; i++) b = v[i] > b ? v[i] : b;
    for (i = 0; i < n; i++)
        if (v[i] == b) return i;
    return 0;
}

int head(fstt_llm *l, int r0, int n, int *out) {
    const fstt_llm_cfg_t *c = &l->c;
    const int np = c->V / 32, bp = (np + HEAD_BLOCKS - 1) / HEAD_BLOCKS, bw = bp * 32;
    if (n > MAX_DRAFT + 1) return -1;
    if (n > l->logit_rows) {
        free(l->logits);
        l->logits = malloc((size_t)n * bw * sizeof(float));
        if (!l->logits) {
            l->logit_rows = 0;
            return -1;
        }
        l->logit_rows = n;
    }
    for (int r = 0; r < n; r++) rmsnorm(l->x + (size_t)(r0 + r) * c->d, c->d, l->fln, c->eps, l->h + (size_t)r * c->d);
    float best[MAX_DRAFT + 1];
    for (int p0 = 0; p0 < np; p0 += bp) {
        const int nb = (np - p0 < bp ? np - p0 : bp) * 32, n0 = p0 * 32;
        mat W = l->emb;
        W.N = nb;
        W.q += (size_t)n0 * c->d;
        W.s += n0;
        gemm_run(&l->g, &W, l->h, n, NULL, l->logits, 0);
        for (int r = 0; r < n; r++) {
            const float *lg = l->logits + (size_t)r * nb;
            const int i = argmax(lg, nb);
            if (!p0 || lg[i] > best[r]) {
                best[r] = lg[i];
                out[r] = n0 + i;
            }
        }
    }
    return 0;
}
