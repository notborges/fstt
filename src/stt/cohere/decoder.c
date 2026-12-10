/* Transformer decoder: causal self-attention (GQA, QK-norm, RoPE), cross-attention (QK-norm), SwiGLU MLP.
 * Decoding is greedy. With a draft (an earlier transcript of the same audio), each pass also feeds the draft tokens
 * expected next and keeps those the model would have produced itself, so the output is the same as without one. */
#pragma clang fp contract(off)
#include <arm_neon.h>
#include <stdlib.h>
#include <string.h>

#include "boost.h"
#include "cohere.h"
#include "ops.h"
#include "simd.h"

#define XKV_ROWS 128 /* encoder frames per cross K/V projection chunk */
#define LOOP 24      /* a loop: the last tokens repeat a block this long or longer, 4 times or more */
#define LOOP_BLOCK 64 /* longest block checked */
#define GUESS 16     /* draft tokens checked per pass */
#define ROWS (GUESS + 1 > NPROMPT ? GUESS + 1 : NPROMPT)

static int scr_len(const fstt_cfg_t *c, int T) { return T > c->max_len ? T : c->max_len; }

size_t decoder_floats(const fstt_cfg_t *c, int T, int nt) {
    const size_t dd = c->d_dec, cross = (size_t)c->L_dec * dd * T;
    const size_t self = (size_t)c->L_dec * c->H_kv_dec * c->max_len * c->dk_dec;
    const size_t xkv = (size_t)(T < XKV_ROWS ? T : XKV_ROWS) * 2 * dd;
    const size_t rows = ROWS * (3 * dd + dd + 2 * c->H_kv_dec * c->dk_dec + 3 * (size_t)c->dff_dec + c->V);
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
    ds->x = carve(cv, (size_t)ROWS * dd);
    ds->h = carve(cv, (size_t)ROWS * dd);
    ds->att = carve(cv, (size_t)ROWS * dd);
    ds->qkv = carve(cv, (size_t)ROWS * (dd + 2 * c->H_kv_dec * dk));
    ds->g = carve(cv, (size_t)ROWS * 2 * c->dff_dec);
    ds->mid = carve(cv, (size_t)ROWS * c->dff_dec);
    ds->scr = carve(cv, (size_t)m->nthreads * scr_len(c, T));
    ds->logits = carve(cv, (size_t)ROWS * c->V);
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

/* One task per (row, head). Query row r ([H][dk], q_stride apart) attends to n + r * n_step keys; head hd reads the
 * K/V block of head hd / kv_groups, hstride floats apart. */
typedef struct {
    const float *q, *k, *v;
    float *o, *scr;
    int n, n_step, H, dk, kv_groups, q_stride, o_stride, scr_stride;
    long hstride;
} attjob;
static void attention_task(void *a, int t, int th) {
    const attjob *j = a;
    const int r = t / j->H, hd = t % j->H, kh = hd / j->kv_groups;
    attend(j->q + (long)r * j->q_stride + hd * j->dk, j->k + kh * j->hstride, j->v + kh * j->hstride,
           j->n + r * j->n_step, j->dk, j->scr + (long)th * j->scr_stride, j->o + (long)r * j->o_stride + hd * j->dk);
}
static void attention(fstt *m, const attjob *j, int M) {
    if (m->nthreads > 1 && (M > 1 || j->n >= 64)) pool_run(m->pool, M * j->H, attention_task, (void *)j);
    else for (int t = 0; t < M * j->H; t++) attention_task((void *)j, t, 0);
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
        const attjob sj = {ds->qkv, sk, sv, ds->att, ds->scr, pos0 + 1, 1, H, dk, H / Hkv, qkvw, dd, scr_stride, (long)L * dk};
        attention(m, &sj, M);
        gemm_run(&m->g, &l->s_o, ds->att, M, NULL, ds->x, 1);

        for (int r = 0; r < M; r++) rmsnorm(ds->x + (long)r * dd, dd, l->x_ln, c->eps_dec, ds->h + (long)r * dd);
        gemm_run(&m->g, &l->x_q, ds->h, M, NULL, ds->qkv, 0);
        for (int i = 0; i < M * H; i++) rmsnorm(ds->qkv + (long)i * dk, dk, l->x_qn, c->eps_dec, ds->qkv + (long)i * dk);
        const attjob xj = {ds->qkv, ds->ck + (long)li * H * T * dk, ds->cv + (long)li * H * T * dk, ds->att, ds->scr, T, 0,
                           H, dk, 1, dd, dd, scr_stride, (long)T * dk};
        attention(m, &xj, M);
        gemm_run(&m->g, &l->x_o, ds->att, M, NULL, ds->x, 1);

        for (int r = 0; r < M; r++) rmsnorm(ds->x + (long)r * dd, dd, l->m_ln, c->eps_dec, ds->h + (long)r * dd);
        gemm_run(&m->g, &l->m_gu, ds->h, M, NULL, ds->g, 0);
        for (int r = 0; r < M; r++)
            swiglu_vec(ds->g + (long)r * 2 * c->dff_dec, ds->g + (long)r * 2 * c->dff_dec + c->dff_dec,
                       ds->mid + (long)r * c->dff_dec, c->dff_dec);
        gemm_run(&m->g, &l->m_dn, ds->mid, M, NULL, ds->x, 1);
    }
}

/* Greedy next tokens after hidden rows [r0, r0 + n) of ds->x into plain, and with the vocabulary boosts of states
 * bs[0, n) into out (bs NULL: no vocabulary, out = plain). Uses the tied embedding as the output projection. */
static void next_tokens(fstt *m, decoder *ds, int r0, int n, const boost_state *bs, int *plain, int *out) {
    const fstt_cfg_t *c = &m->co->c;
    for (int r = 0; r < n; r++) rmsnorm(ds->x + (long)(r0 + r) * c->d_dec, c->d_dec, m->co->d_fln, c->eps_dec, ds->h + (long)r * c->d_dec);
    gemm_run(&m->g, &m->co->emb, ds->h, n, NULL, ds->logits, 0);
    for (int r = 0; r < n; r++) {
        const float *lg = ds->logits + (long)r * c->V;
        float best = lg[0];
        int bi = 0;
        for (int i = 1; i < c->V; i++)
            if (lg[i] > best) { best = lg[i]; bi = i; }
        plain[r] = bi;
        out[r] = bs ? boost_pick(m, &bs[r], lg, bi) : bi;
    }
}

/* Tokens to drop so that a loop at the end of seq[0, n) is left with one copy of its block, or 0. */
static int loop_tail(const int *seq, int n) {
    for (int p = 1; p <= LOOP_BLOCK; p++) {
        const int need = 3 * p > LOOP ? 3 * p : LOOP;
        if (need + p > n) break;
        int r = 0;
        while (r < need && seq[n - 1 - r] == seq[n - 1 - r - p]) r++;
        if (r == need) return need / p * p;
    }
    return 0;
}

/* Position in the draft right after the emitted tokens: the next draft token if it matches, else the occurrence of
 * the last two emitted tokens nearest to the old position. -1 when the draft has lost track. */
static int realign(const int *draft, int nd, const int *seq, int n, int at) {
    if (at >= 0 && at < nd && draft[at] == seq[n - 1]) return at + 1;
    int best = -1;
    for (int i = 1; i <= nd; i++)
        if (draft[i - 1] == seq[n - 1] && (n < 2 || (i >= 2 && draft[i - 2] == seq[n - 2])))
            if (best < 0 || abs(i - at) < abs(best - at)) best = i;
    return best;
}

/* Where a speculative phrase started (see boost.h): the tokens emitted, draft position, position of the next token,
 * the token the model wanted there and the matches before it. */
typedef struct {
    int on, n, at, pos, tok;
    boost_state s;
} spec;

int decoder_run(fstt *m, decoder *ds, const int prompt[NPROMPT], const int *draft, int n_draft, int *seq) {
    const fstt_cfg_t *c = &m->co->c;
    const int boost = boost_on(m);
    int toks[ROWS], pred[ROWS], plain[ROWS], tok, n = 0, at = 0, pos = NPROMPT, drop = 0;
    boost_state cur = {0}, bs[ROWS]; /* cur: matches after seq; bs[r]: after toks[0, r] */
    spec sp = {0};
    ds->looped = 0;
    step(m, ds, prompt, NPROMPT, 0);
    bs[0] = cur;
    next_tokens(m, ds, NPROMPT - 1, 1, boost ? bs : NULL, plain, &tok);
    if (tok != plain[0]) sp = (spec){1, n, at, pos, plain[0], cur};
    for (;;) {
        if (tok == c->eos || pos >= c->max_len) {
            if (!sp.on) {
                ds->looped = tok != c->eos;
                return n;
            }
            n = sp.n, at = sp.at, pos = sp.pos, tok = sp.tok, cur = sp.s, sp.on = 0;
            continue;
        }
        seq[n++] = tok;
        drop = loop_tail(seq, n);
        if (boost && boost_next(m, &cur, tok)) sp.on = 0;
        if (drop && !sp.on) break;
        if (sp.on && (drop || !cur.n)) {
            n = sp.n, at = sp.at, pos = sp.pos, tok = sp.tok, cur = sp.s, sp.on = 0;
            continue;
        }
        at = n_draft ? realign(draft, n_draft, seq, n, at) : -1;
        int k = at < 0 ? 0 : n_draft - at < GUESS ? n_draft - at : GUESS;
        if (k > c->max_len - pos - 1) k = c->max_len - pos - 1;
        toks[0] = tok;
        if (k > 0) memcpy(toks + 1, draft + at, sizeof(int) * k);
        bs[0] = cur;
        for (int r = 1; boost && r <= k; r++) {
            bs[r] = bs[r - 1];
            boost_next(m, &bs[r], toks[r]);
        }
        step(m, ds, toks, k + 1, pos);
        next_tokens(m, ds, 0, k + 1, boost ? bs : NULL, plain, pred);
        int j = 0;
        while (j < k && pred[j] == toks[j + 1] && (sp.on || plain[j] == pred[j])) {
            seq[n++] = toks[j + 1];
            drop = loop_tail(seq, n);
            if (boost && boost_next(m, &cur, toks[j + 1])) sp.on = 0;
            if (drop || (sp.on && !cur.n)) break;
            at = realign(draft, n_draft, seq, n, at);
            j++;
        }
        if (drop && !sp.on) break;
        if (sp.on && (drop || !cur.n)) {
            n = sp.n, at = sp.at, pos = sp.pos, tok = sp.tok, cur = sp.s, sp.on = 0;
            continue;
        }
        tok = pred[j];
        pos += j + 1;
        if (!sp.on && tok != plain[j]) sp = (spec){1, n, at, pos, plain[j], cur};
    }
    ds->looped = 1;
    return n - drop;
}
