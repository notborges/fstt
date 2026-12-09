/* Causal attention over the float16 KV cache.
 *
 * Every score is one fixed sequence of FMAs (a single accumulator over dk, then a horizontal add), and every output
 * element accumulates P[s] * V[s] in key order. A row's result therefore does not depend on how many rows are
 * processed together: prefill, verification and single-token passes agree bit for bit. Masked weights are exactly
 * zero. */
#pragma clang fp contract(off)
#include <arm_neon.h>

#include "ops.h"
#include "simd.h"
#include "llm.h"

#define QB 4 /* query rows per register tile */

static inline float32x4_t kv_ld(const kvt *p) { return vcvt_f32_f16(vld1_f16(p)); }

size_t attention_scratch(const fstt_llm_cfg_t *c) {
    return ((size_t)(c->H / c->Hkv) * CHUNK + QB) * MAX_T;
}

typedef struct { fstt_llm *l; int li, pos0, M, rb, prep; } attjob;

/* Q/K norm and RoPE for the query heads of KV head kh, and the cache write of its K/V, for rows [r0, r1). */
static void prep_rows(const attjob *j, int kh, int r0, int r1) {
    fstt_llm *l = j->l;
    const fstt_llm_cfg_t *c = &l->c;
    const int dk = c->dk, half = dk / 2, G = c->H / c->Hkv, pos0 = j->pos0, qd = c->H * dk, kvd = c->Hkv * dk;
    const size_t qkvw = (size_t)qd + 2 * kvd;
    const layer *y = &l->ly[j->li];
    const size_t ks = (size_t)c->Hkv * dk; /* position stride */
    kvt *Kh = l->K + (size_t)j->li * MAX_T * ks + (size_t)kh * dk;
    kvt *Vh = l->V + (size_t)j->li * MAX_T * ks + (size_t)kh * dk;
    for (int r = r0; r < r1; r++) {
        float *row = l->qkv + r * qkvw;
        const int pos = pos0 + r;
        const float *cs = l->cs + (size_t)pos * half, *sn = l->sn + (size_t)pos * half;
        for (int g = 0; g < G; g++) {
            float *q = row + (size_t)(kh * G + g) * dk;
            rmsnorm(q, dk, y->qn, c->eps, q);
            rope(q, half, cs, sn);
        }
        float kd[128];
        rmsnorm(row + qd + kh * dk, dk, y->kn, c->eps, kd);
        rope(kd, half, cs, sn);
        const float *vs = row + qd + kvd + kh * dk;
        kvt *ko = Kh + (size_t)pos * ks, *vo = Vh + (size_t)pos * ks;
        for (int i = 0; i < dk; i += 4) {
            vst1_f16(ko + i, vcvt_f16_f32(vld1q_f32(kd + i)));
            vst1_f16(vo + i, vcvt_f16_f32(vld1q_f32(vs + i)));
        }
    }
}
static void prep_task(void *a, int kh, int th) {
    (void)th;
    const attjob *j = a;
    prep_rows(j, kh, 0, j->M);
}

/* sc[j][s] = q[j] . K[s] for j < nq and s < n */
static void qk_block(const float *const q[QB], int nq, const kvt *K, size_t ks, int n, int dk, float *const sc[QB]) {
    int s = 0;
    for (; s + 4 <= n; s += 4) {
        float32x4_t acc[QB][4];
        for (int j = 0; j < QB; j++) for (int t = 0; t < 4; t++) acc[j][t] = vdupq_n_f32(0.f);
        const kvt *k0 = K + (size_t)s * ks;
        for (int i = 0; i < dk; i += 4) {
            const float32x4_t kv0 = kv_ld(k0 + i), kv1 = kv_ld(k0 + ks + i), kv2 = kv_ld(k0 + 2 * ks + i),
                              kv3 = kv_ld(k0 + 3 * ks + i);
            for (int j = 0; j < QB; j++) {
                const float32x4_t qv = vld1q_f32(q[j] + i);
                acc[j][0] = vfmaq_f32(acc[j][0], qv, kv0);
                acc[j][1] = vfmaq_f32(acc[j][1], qv, kv1);
                acc[j][2] = vfmaq_f32(acc[j][2], qv, kv2);
                acc[j][3] = vfmaq_f32(acc[j][3], qv, kv3);
            }
        }
        for (int j = 0; j < nq; j++)
            for (int t = 0; t < 4; t++) sc[j][s + t] = vaddvq_f32(acc[j][t]);
    }
    for (; s < n; s++) {
        float32x4_t acc[QB];
        for (int j = 0; j < QB; j++) acc[j] = vdupq_n_f32(0.f);
        const kvt *k0 = K + (size_t)s * ks;
        for (int i = 0; i < dk; i += 4) {
            const float32x4_t kv0 = kv_ld(k0 + i);
            for (int j = 0; j < QB; j++) acc[j] = vfmaq_f32(acc[j], vld1q_f32(q[j] + i), kv0);
        }
        for (int j = 0; j < nq; j++) sc[j][s] = vaddvq_f32(acc[j]);
    }
}
/* o[j] = sum over s < n of P[j][s] V[s]. P is zero past each row's causal limit. */
static void pv_block(float *const P[QB], int nq, const kvt *V, size_t ks, int n, int dk, float *const o[QB]) {
    for (int c = 0; c < dk; c += 16) {
        float32x4_t acc[QB][4];
        for (int j = 0; j < QB; j++) for (int t = 0; t < 4; t++) acc[j][t] = vdupq_n_f32(0.f);
        for (int s = 0; s < n; s++) {
            const kvt *v = V + (size_t)s * ks + c;
            const float32x4_t v0 = kv_ld(v), v1 = kv_ld(v + 4), v2 = kv_ld(v + 8), v3 = kv_ld(v + 12);
            const float32x4_t p = {P[0][s], P[1][s], P[2][s], P[3][s]};
#define PV(j) acc[j][0] = vfmaq_laneq_f32(acc[j][0], v0, p, j); acc[j][1] = vfmaq_laneq_f32(acc[j][1], v1, p, j); \
              acc[j][2] = vfmaq_laneq_f32(acc[j][2], v2, p, j); acc[j][3] = vfmaq_laneq_f32(acc[j][3], v3, p, j);
            PV(0) PV(1) PV(2) PV(3)
#undef PV
        }
        for (int j = 0; j < nq; j++)
            for (int t = 0; t < 4; t++) vst1q_f32(o[j] + c + 4 * t, acc[j][t]);
    }
}
/* One task per (KV head, block of rb rows): attends all G query heads of that KV head for the block, so each cached
 * K/V row is loaded once per tile. */
static void attn_task(void *a, int t, int th) {
    const attjob *j = a;
    fstt_llm *l = j->l;
    const fstt_llm_cfg_t *c = &l->c;
    const int kh = t % c->Hkv, b0 = t / c->Hkv * j->rb, b1 = b0 + j->rb < j->M ? b0 + j->rb : j->M;
    const int dk = c->dk, G = c->H / c->Hkv, M = j->M, pos0 = j->pos0, qd = c->H * dk, kvd = c->Hkv * dk;
    const size_t qkvw = (size_t)qd + 2 * kvd;
    const size_t ks = (size_t)c->Hkv * dk;
    const kvt *Kh = l->K + (size_t)j->li * MAX_T * ks + (size_t)kh * dk;
    const kvt *Vh = l->V + (size_t)j->li * MAX_T * ks + (size_t)kh * dk;
    if (j->prep) prep_rows(j, kh, 0, M);
    const int n = pos0 + b1;                                  /* keys any row of this block can see */
    float *scr = l->scr + (size_t)th * l->scr_stride;         /* [(b1 - b0) * G][n] */
    for (int q0 = b0 * G; q0 < b1 * G; q0 += QB) {            /* (row, head) pairs rg = r * G + g */
        const int nq = b1 * G - q0 < QB ? b1 * G - q0 : QB;
        const float *qp[QB];
        float *sp[QB], *op[QB];
        int nr[QB], nmax = 0;
        for (int i = 0; i < QB; i++) {
            const int rg = q0 + (i < nq ? i : nq - 1), r = rg / G, hd = kh * G + rg % G;
            qp[i] = l->qkv + (size_t)r * qkvw + (size_t)hd * dk;
            sp[i] = scr + (size_t)(i < nq ? rg - b0 * G : (b1 - b0) * G) * n; /* padding lanes: a spare zero row */
            op[i] = l->att + (size_t)r * qd + (size_t)hd * dk;
            nr[i] = pos0 + r + 1;
            if (nr[i] > nmax) nmax = nr[i];
        }
        qk_block(qp, nq, Kh, ks, nmax, dk, sp);
        for (int i = 0; i < nq; i++) {
            softmax_vec(sp[i], nr[i]);
            for (int s = nr[i]; s < nmax; s++) sp[i][s] = 0.f;
        }
        for (int i = nq; i < QB; i++) for (int s = 0; s < nmax; s++) sp[i][s] = 0.f;
        pv_block(sp, nq, Vh, ks, nmax, dk, op);
    }
}

void attention(fstt_llm *l, int li, int pos0, int M) {
    const int Hkv = l->c.Hkv;
    const int rb = M <= 2 || l->nthreads == 1 ? M : M <= 16 ? 2 : 4, nb = (M + rb - 1) / rb;
    attjob j = {l, li, pos0, M, rb, nb == 1}; /* with one block per head, each task does its own prep */
    if (nb > 1) pool_run(l->pool, Hkv, prep_task, &j);
    pool_run(l->pool, Hkv * nb, attn_task, &j);
}
