/* Transformer decoder: causal self-attention (GQA, QK-norm, RoPE), cross-attention (QK-norm), SwiGLU MLP.
 * Decoding is greedy. */
#pragma clang fp contract(off)
#include <arm_neon.h>
#include <stdlib.h>
#include <string.h>

#include "cohere.h"
#include "ops.h"
#include "simd.h"

#define XKV_ROWS 128 /* encoder frames per cross K/V projection chunk */
#define RUNAWAY 24   /* stop after this many identical tokens in a row, keeping one */

static int scr_len(const fstt_cfg_t *c, int T) { return T > c->max_len ? T : c->max_len; }

size_t decoder_floats(const fstt_cfg_t *c, int T, int nt) {
    const size_t dd = c->d_dec, cross = (size_t)c->L_dec * dd * T;
    const size_t self = (size_t)c->L_dec * c->H_kv_dec * c->max_len * c->dk_dec;
    const size_t xkv = (size_t)(T < XKV_ROWS ? T : XKV_ROWS) * 2 * dd;
    const size_t rows = NPROMPT * (3 * dd + dd + 2 * c->H_kv_dec * c->dk_dec + 3 * (size_t)c->dff_dec + c->V);
    return 2 * cross + 2 * self + (self >= xkv ? 0 : xkv) + rows + (size_t)nt * scr_len(c, T) + 13 * 16;
}

void decoder_init(fstt *m, decoder *ds, const float *x, int T, carver *cv) {
    const fstt_cfg_t *c = &m->co->c;
    const int dd = c->d_dec, dk = c->dk_dec, H = c->H_dec, de = c->d_enc;
    const size_t self = (size_t)c->L_dec * c->H_kv_dec * c->max_len * dk;
    ds->T = T;
    ds->ck = carve(cv, (size_t)c->L_dec * dd * T);
    ds->cv = carve(cv, (size_t)c->L_dec * dd * T);
    ds->sk = carve(cv, self);
    ds->sv = carve(cv, self);
    /* The projection borrows the self-attention cache, which is unused until decoding starts. */
    const size_t kvn = (size_t)(T < XKV_ROWS ? T : XKV_ROWS) * 2 * dd;
    float *kv = self >= kvn ? ds->sk : carve(cv, kvn);
    for (int li = 0; li < c->L_dec; li++) {
        const dlayer *l = &m->co->dec[li];
        float *ck = ds->ck + (long)li * H * T * dk, *cvv = ds->cv + (long)li * H * T * dk;
        for (int t0 = 0; t0 < T; t0 += XKV_ROWS) {
            const int nr = T - t0 < XKV_ROWS ? T - t0 : XKV_ROWS;
            gemm_run(&m->g, &l->x_kv, x + (long)t0 * de, nr, NULL, kv, 0);
            for (int t = t0; t < t0 + nr; t++)
                for (int hd = 0; hd < H; hd++) {
                    const float *r = kv + (long)(t - t0) * 2 * dd;
                    rmsnorm(r + hd * dk, dk, l->x_kn, c->eps_dec, ck + ((long)hd * T + t) * dk);
                    memcpy(cvv + ((long)hd * T + t) * dk, r + dd + hd * dk, sizeof(float) * dk);
                }
        }
    }
    ds->x = carve(cv, (size_t)NPROMPT * dd);
    ds->h = carve(cv, (size_t)NPROMPT * dd);
    ds->att = carve(cv, (size_t)NPROMPT * dd);
    ds->qkv = carve(cv, (size_t)NPROMPT * (dd + 2 * c->H_kv_dec * dk));
    ds->g = carve(cv, (size_t)NPROMPT * 2 * c->dff_dec);
    ds->mid = carve(cv, (size_t)NPROMPT * c->dff_dec);
    ds->scr = carve(cv, (size_t)m->nthreads * scr_len(c, T));
    ds->logits = carve(cv, (size_t)NPROMPT * c->V);
}

/* Attention of one query over n keys; dk <= 128. */
static void attend(const float *q, const float *K, const float *V, int n, int dk, float *scr, float *o) {
    for (int t = 0; t < n; t++) {
        const float *k = K + (long)t * dk;
        float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0;
        for (int i = 0; i < dk; i += 16) {
            a0 = vfmaq_f32(a0, vld1q_f32(q + i), vld1q_f32(k + i));
            a1 = vfmaq_f32(a1, vld1q_f32(q + i + 4), vld1q_f32(k + i + 4));
            a2 = vfmaq_f32(a2, vld1q_f32(q + i + 8), vld1q_f32(k + i + 8));
            a3 = vfmaq_f32(a3, vld1q_f32(q + i + 12), vld1q_f32(k + i + 12));
        }
        scr[t] = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    }
    softmax_vec(scr, n);
    float32x4_t acc[32];
    for (int i = 0; i < dk / 4; i++) acc[i] = vdupq_n_f32(0.f);
    for (int t = 0; t < n; t++) {
        const float32x4_t w = vdupq_n_f32(scr[t]);
        const float *v = V + (long)t * dk;
        for (int i = 0; i < dk / 4; i++) acc[i] = vfmaq_f32(acc[i], w, vld1q_f32(v + 4 * i));
    }
    for (int i = 0; i < dk / 4; i++) vst1q_f32(o + 4 * i, acc[i]);
}

/* q is one row of [H][dk]; head hd reads the K/V block of head hd / kv_groups, hstride floats apart. */
typedef struct {
    const float *q, *k, *v;
    float *o, *scr;
    int n, dk, kv_groups, scr_stride;
    long hstride;
} attjob;
static void attention_head(void *a, int hd, int th) {
    const attjob *j = a;
    const int kh = hd / j->kv_groups;
    attend(j->q + (long)hd * j->dk, j->k + kh * j->hstride, j->v + kh * j->hstride, j->n, j->dk,
           j->scr + (long)th * j->scr_stride, j->o + (long)hd * j->dk);
}

/* Run M tokens at positions pos0 .. pos0 + M - 1; the final hidden rows are left in ds->x. */
static void step(fstt *m, decoder *ds, const int *toks, int M, int pos0) {
    const fstt_cfg_t *c = &m->co->c;
    const int dd = c->d_dec, dk = c->dk_dec, H = c->H_dec, Hkv = c->H_kv_dec, kvd = Hkv * dk, half = dk / 2;
    const int qkvw = dd + 2 * kvd, L = c->max_len, T = ds->T, scr_stride = scr_len(c, T);
    for (int r = 0; r < M; r++) mat_row(&m->co->emb, toks[r], ds->x + (long)r * dd);
    for (int li = 0; li < c->L_dec; li++) {
        const dlayer *l = &m->co->dec[li];
        float *sk = ds->sk + (long)li * Hkv * L * dk, *sv = ds->sv + (long)li * Hkv * L * dk;

        for (int r = 0; r < M; r++) rmsnorm(ds->x + (long)r * dd, dd, l->s_ln, c->eps_dec, ds->h + (long)r * dd);
        gemm_run(&m->g, &l->s_qkv, ds->h, M, NULL, ds->qkv, 0);
        for (int r = 0; r < M; r++) {
            const int pos = pos0 + r;
            float *row = ds->qkv + (long)r * qkvw;
            const float *cs = m->co->dec_cos + (long)pos * half, *sn = m->co->dec_sin + (long)pos * half;
            for (int hd = 0; hd < H; hd++) {
                float *q = row + hd * dk;
                rmsnorm(q, dk, l->s_qn, c->eps_dec, q);
                rope(q, half, cs, sn);
            }
            for (int kh = 0; kh < Hkv; kh++) {
                float *kd = sk + ((long)kh * L + pos) * dk;
                rmsnorm(row + dd + kh * dk, dk, l->s_kn, c->eps_dec, kd);
                rope(kd, half, cs, sn);
                memcpy(sv + ((long)kh * L + pos) * dk, row + dd + kvd + kh * dk, sizeof(float) * dk);
            }
        }
        for (int r = 0; r < M; r++) {
            attjob j = {ds->qkv + (long)r * qkvw, sk, sv, ds->att + (long)r * dd, ds->scr, pos0 + r + 1, dk, H / Hkv,
                        scr_stride, (long)L * dk};
            for (int hd = 0; hd < H; hd++) attention_head(&j, hd, 0);
        }
        gemm_run(&m->g, &l->s_o, ds->att, M, NULL, ds->x, 1);

        for (int r = 0; r < M; r++) rmsnorm(ds->x + (long)r * dd, dd, l->x_ln, c->eps_dec, ds->h + (long)r * dd);
        gemm_run(&m->g, &l->x_q, ds->h, M, NULL, ds->qkv, 0);
        for (int r = 0; r < M; r++) {
            float *q = ds->qkv + (long)r * dd;
            for (int hd = 0; hd < H; hd++) rmsnorm(q + hd * dk, dk, l->x_qn, c->eps_dec, q + hd * dk);
            attjob j = {q, ds->ck + (long)li * H * T * dk, ds->cv + (long)li * H * T * dk, ds->att + (long)r * dd,
                        ds->scr, T, dk, 1, scr_stride, (long)T * dk};
            if (T >= 64 && m->nthreads > 1) pool_run(m->pool, H, attention_head, &j);
            else for (int hd = 0; hd < H; hd++) attention_head(&j, hd, 0);
        }
        gemm_run(&m->g, &l->x_o, ds->att, M, NULL, ds->x, 1);

        for (int r = 0; r < M; r++) rmsnorm(ds->x + (long)r * dd, dd, l->m_ln, c->eps_dec, ds->h + (long)r * dd);
        gemm_run(&m->g, &l->m_gu, ds->h, M, NULL, ds->g, 0);
        for (int r = 0; r < M; r++)
            swiglu_vec(ds->g + (long)r * 2 * c->dff_dec, ds->g + (long)r * 2 * c->dff_dec + c->dff_dec,
                       ds->mid + (long)r * c->dff_dec, c->dff_dec);
        gemm_run(&m->g, &l->m_dn, ds->mid, M, NULL, ds->x, 1);
    }
}

/* Greedy next token after hidden row r of ds->x. Uses the tied embedding as the output projection. */
static int next_token(fstt *m, decoder *ds, int r) {
    const fstt_cfg_t *c = &m->co->c;
    rmsnorm(ds->x + (long)r * c->d_dec, c->d_dec, m->co->d_fln, c->eps_dec, ds->h);
    gemm_run(&m->g, &m->co->emb, ds->h, 1, NULL, ds->logits, 0);
    const float *lg = ds->logits;
    float best = lg[0];
    int bi = 0;
    for (int i = 1; i < c->V; i++)
        if (lg[i] > best) { best = lg[i]; bi = i; }
    return bi;
}

static int runaway(const int *seq, int n) {
    if (n < RUNAWAY) return 0;
    for (int r = 1; r < RUNAWAY; r++)
        if (seq[n - 1 - r] != seq[n - 1]) return 0;
    return 1;
}

int decoder_run(fstt *m, decoder *ds, const int prompt[NPROMPT], int *seq) {
    const fstt_cfg_t *c = &m->co->c;
    step(m, ds, prompt, NPROMPT, 0);
    int tok = next_token(m, ds, NPROMPT - 1), n = 0;
    for (int pos = NPROMPT; tok != c->eos && pos < c->max_len; pos++) {
        seq[n++] = tok;
        if (runaway(seq, n)) return n - (RUNAWAY - 1);
        step(m, ds, &tok, 1, pos);
        tok = next_token(m, ds, 0);
    }
    return n;
}
