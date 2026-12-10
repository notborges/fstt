#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "mel.h"
#include "parakeet.h"

static int supported(const fstt_pk_cfg_t *c) {
    return c->L > 0 && c->H * c->dk == c->d && c->d % 32 == 0 && c->dk % 4 == 0 && c->dff % 32 == 0 &&
           c->ksz % 2 == 1 && c->n_mel % 8 == 0 && c->n_mel <= 256 && c->C % 32 == 0 && c->V > 0 &&
           c->L_pred > 0 && c->L_pred <= PK_MAX_PRED && c->d_pred % 16 == 0 && c->d_joint % 32 == 0 &&
           c->n_dur > 0 && c->n_dur <= 8 && c->n_out >= c->V + 1 + c->n_dur && c->n_out % 32 == 0 &&
           c->max_symbols > 0;
}

static void load_layer(fstt *m, int i, pk_layer *l) {
    model_file *f = &m->f;
    const fstt_pk_cfg_t *c = &m->pk->c;
    const int d = c->d;
    char nm[48];
#define N(fmt, ...) (snprintf(nm, sizeof nm, "e%d." fmt, i, __VA_ARGS__), nm)
    for (int k = 0; k < 2; k++) {
        l->ff_ln[k] = mf_f32(f, N("ff%d.ln", k + 1), d);
        l->ff_lnb[k] = mf_f32(f, N("ff%d.lnb", k + 1), d);
        l->ff_up[k] = mf_mat(f, N("ff%d.up.w", k + 1), c->dff, d);
        l->ff_upb[k] = mf_f32(f, N("ff%d.up.b", k + 1), c->dff);
        l->ff_dn[k] = mf_mat(f, N("ff%d.dn.w", k + 1), d, c->dff);
        l->ff_dnb[k] = mf_f32(f, N("ff%d.dn.b", k + 1), d);
    }
    l->at_ln = mf_f32(f, N("%s", "at.ln"), d);
    l->at_lnb = mf_f32(f, N("%s", "at.lnb"), d);
    l->qkv = mf_mat(f, N("%s", "at.qkv.w"), 3 * d, d);
    l->qkvb = mf_f32(f, N("%s", "at.qkv.b"), 3 * d);
    l->pos = mf_mat(f, N("%s", "at.pos.w"), d, d);
    l->u = mf_f32(f, N("%s", "at.u"), d);
    l->v = mf_f32(f, N("%s", "at.v"), d);
    l->ao = mf_mat(f, N("%s", "at.o.w"), d, d);
    l->aob = mf_f32(f, N("%s", "at.o.b"), d);
    l->cv_ln = mf_f32(f, N("%s", "cv.ln"), d);
    l->cv_lnb = mf_f32(f, N("%s", "cv.lnb"), d);
    l->pw1 = mf_mat(f, N("%s", "cv.pw1.w"), 2 * d, d);
    l->pw1b = mf_f32(f, N("%s", "cv.pw1.b"), 2 * d);
    l->dww = mf_f32(f, N("%s", "cv.dw.w"), (long)c->ksz * d);
    l->dwb = mf_f32(f, N("%s", "cv.dw.b"), d);
    l->pw2 = mf_mat(f, N("%s", "cv.pw2.w"), d, d);
    l->pw2b = mf_f32(f, N("%s", "cv.pw2.b"), d);
    l->out_ln = mf_f32(f, N("%s", "out.ln"), d);
    l->out_lnb = mf_f32(f, N("%s", "out.lnb"), d);
#undef N
}

static void load_decoder(fstt *m) {
    model_file *f = &m->f;
    struct parakeet *pk = m->pk;
    const fstt_pk_cfg_t *c = &pk->c;
    const int dp = c->d_pred, dj = c->d_joint;
    char nm[48];
    pk->emb = mf_f32(f, "p.emb", (long)(c->V + 1) * dp);
    for (int l = 0; l < c->L_pred; l++) {
        snprintf(nm, sizeof nm, "p.lstm%d.w", l);
        pk->lstm[l] = mf_mat(f, nm, 4 * dp, 2 * dp);
        snprintf(nm, sizeof nm, "p.lstm%d.b", l);
        pk->lstmb[l] = mf_f32(f, nm, 4 * dp);
    }
    pk->jpred = mf_mat(f, "j.pred.w", dj, dp);
    pk->jpredb = mf_f32(f, "j.pred.b", dj);
    pk->jenc = mf_mat(f, "j.enc.w", dj, c->d);
    pk->jencb = mf_f32(f, "j.enc.b", dj);
    pk->jout = mf_mat(f, "j.out.w", c->n_out, dj);
    pk->joutb = mf_f32(f, "j.out.b", c->n_out);
}

/* Matches transformers' float32 computation: inv_freq = 1 / 10000^(2i / d), angle = position * inv_freq. */
static int build_positions(fstt *m) {
    struct parakeet *pk = m->pk;
    const int d = pk->c.d, n = 2 * pk->max_t - 1;
    pk->pe = malloc((size_t)n * d * sizeof(float));
    if (!pk->pe) return -1;
    for (int i = 0; i < d / 2; i++) {
        const float inv = 1.f / powf(10000.f, (float)(2 * i) / (float)d);
        for (int r = 0; r < n; r++) {
            const float ang = (float)(pk->max_t - 1 - r) * inv;
            pk->pe[(size_t)r * d + 2 * i] = (float)sin((double)ang);
            pk->pe[(size_t)r * d + 2 * i + 1] = (float)cos((double)ang);
        }
    }
    return 0;
}

int parakeet_load(fstt *m) {
    model_file *f = &m->f;
    struct parakeet *pk = m->pk = calloc(1, sizeof *pk);
    if (!pk) return mf_fail(f, "out of memory");
    pk->c = ((const fstt_pk_hdr_t *)f->map)->cfg;
    if (!supported(&pk->c)) return mf_fail(f, "unsupported Parakeet model shape");
    pk->enc = calloc((size_t)pk->c.L, sizeof *pk->enc);
    pk->max_t = subsampled_frames(mel_frames(MAX_CLIP_SAMPLES));
    if (!pk->enc || build_positions(m)) return mf_fail(f, "out of memory");
    load_frontend(m, pk->c.n_mel, pk->c.C, pk->c.d, 1);
    for (int i = 0; i < pk->c.L; i++) load_layer(m, i, &pk->enc[i]);
    load_decoder(m);
    load_vocab(m, pk->c.V);
    m->max_tokens = pk->max_t * pk->c.max_symbols;
    return f->err[0] ? -1 : 0;
}

void parakeet_free(fstt *m) {
    free(m->pk->enc);
    free(m->pk->pe);
    free(m->pk);
    m->pk = NULL;
}

void parakeet_describe(fstt *m) {
    const fstt_pk_cfg_t *c = &m->pk->c;
    const int q8 = m->sub.pw1.q != NULL;
    snprintf(m->info, sizeof m->info, "parakeet-tdt enc %dx%d pred %dx%d V=%d weights=%s kernels=%s", c->L, c->d,
             c->L_pred, c->d_pred, c->V, q8 ? "int8" : "f32", !q8 ? "accelerate" : m->sme ? "sme2+neon" : "neon-sdot");
}
