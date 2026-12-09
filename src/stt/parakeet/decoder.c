/* Token-and-duration transducer, greedy. At frame t the joint network scores every token (blank included) and every
 * duration; a token other than blank is emitted and fed to the prediction network, then t advances by the duration.
 * Blank never advances by zero, and max_symbols tokens in a row on one frame force a step. */
#pragma clang fp contract(off)
#include <math.h>
#include <string.h>

#include "ops.h"
#include "parakeet.h"
#include "simd.h"

typedef struct {
    float *enc;   /* joint encoder projection [T][d_joint] */
    float *in;    /* LSTM input [x | h], 2 d_pred */
    float *gates; /* 4 d_pred */
    float *h, *c; /* [L_pred][d_pred] */
    float *pred;  /* joint prediction projection, d_joint */
    float *z, *logits;
} tdt;

size_t pk_decoder_floats(const fstt *m, int T) {
    const fstt_pk_cfg_t *c = &m->pk->c;
    const size_t dp = c->d_pred, dj = c->d_joint;
    return (size_t)T * dj + 2 * dp + 4 * dp + 2 * (size_t)c->L_pred * dp + 2 * dj + c->n_out + 8 * 16;
}

/* Feed token tok through the LSTM stack and refresh the joint prediction projection. */
static void predict(fstt *m, tdt *s, int tok) {
    const struct parakeet *pk = m->pk;
    const fstt_pk_cfg_t *c = &pk->c;
    const int dp = c->d_pred;
    memcpy(s->in, pk->emb + (size_t)tok * dp, sizeof(float) * dp);
    for (int l = 0; l < c->L_pred; l++) {
        float *h = s->h + (size_t)l * dp, *cell = s->c + (size_t)l * dp;
        memcpy(s->in + dp, h, sizeof(float) * dp);
        gemm_run(&m->g, &pk->lstm[l], s->in, 1, pk->lstmb[l], s->gates, 0);
        const float *gi = s->gates, *gf = gi + dp, *gg = gf + dp, *go = gg + dp;
        for (int i = 0; i < dp; i += 4) {
            const float32x4_t ig = vsigmoidq(vld1q_f32(gi + i)), fg = vsigmoidq(vld1q_f32(gf + i)),
                              og = vsigmoidq(vld1q_f32(go + i));
            float g4[4], c4[4];
            for (int k = 0; k < 4; k++) g4[k] = tanhf(gg[i + k]);
            const float32x4_t cn = vaddq_f32(vmulq_f32(fg, vld1q_f32(cell + i)), vmulq_f32(ig, vld1q_f32(g4)));
            vst1q_f32(cell + i, cn);
            vst1q_f32(c4, cn);
            for (int k = 0; k < 4; k++) c4[k] = tanhf(c4[k]);
            vst1q_f32(h + i, vmulq_f32(og, vld1q_f32(c4)));
        }
        memcpy(s->in, h, sizeof(float) * dp);
    }
    gemm_run(&m->g, &pk->jpred, s->in, 1, pk->jpredb, s->pred, 0);
}

static int argmax(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best]) best = i;
    return best;
}

int pk_decode(fstt *m, const float *x, int T, int *seq, carver cv, double *proj_ms) {
    const struct parakeet *pk = m->pk;
    const fstt_pk_cfg_t *c = &pk->c;
    const int dp = c->d_pred, dj = c->d_joint, blank = c->V;
    tdt s;
    s.enc = carve(&cv, (size_t)T * dj);
    s.in = carve(&cv, 2 * (size_t)dp);
    s.gates = carve(&cv, 4 * (size_t)dp);
    s.h = carve(&cv, (size_t)c->L_pred * dp);
    s.c = carve(&cv, (size_t)c->L_pred * dp);
    s.pred = carve(&cv, dj);
    s.z = carve(&cv, dj);
    s.logits = carve(&cv, c->n_out);
    const double t0 = now_ms();
    gemm_run(&m->g, &pk->jenc, x, T, pk->jencb, s.enc, 0);
    *proj_ms = now_ms() - t0;

    memset(s.h, 0, sizeof(float) * c->L_pred * dp);
    memset(s.c, 0, sizeof(float) * c->L_pred * dp);
    predict(m, &s, blank);
    int n = 0, run = 0;
    for (int t = 0; t < T;) {
        const float *e = s.enc + (size_t)t * dj;
        for (int i = 0; i < dj; i += 4)
            vst1q_f32(s.z + i, vmaxq_f32(vaddq_f32(vld1q_f32(e + i), vld1q_f32(s.pred + i)), vdupq_n_f32(0.f)));
        gemm_run(&m->g, &pk->jout, s.z, 1, pk->joutb, s.logits, 0);
        const int tok = argmax(s.logits, c->V + 1);
        int dur = c->dur[argmax(s.logits + c->V + 1, c->n_dur)];
        if (tok == blank) {
            if (dur == 0) dur = 1;
        } else {
            seq[n++] = tok;
            predict(m, &s, tok);
            if (dur == 0 && ++run >= c->max_symbols) dur = 1;
        }
        if (dur > 0) run = 0;
        t += dur;
    }
    return n;
}
