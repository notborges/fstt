#pragma clang fp contract(off)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cohere.h"
#include "mel.h"
#include "ops.h"

static void rope_table(int T, int dk, float theta, float *cs, float *sn) {
    const int half = dk / 2;
    for (int t = 0; t < T; t++)
        for (int i = 0; i < half; i++) {
            const double ang = t / pow((double)theta, 2.0 * i / dk);
            cs[(long)t * half + i] = (float)cos(ang);
            sn[(long)t * half + i] = (float)sin(ang);
        }
}

static int supported(const fstt_cfg_t *c) {
    return c->n_mel == 128 && c->dk_enc * c->H_enc == c->d_enc && c->dk_dec * c->H_dec == c->d_dec &&
           c->dk_enc % 2 == 0 && c->ksz % 2 == 1 && c->H_dec % c->H_kv_dec == 0 && c->V > 0 &&
           c->max_len > NPROMPT && c->L_enc > 0 && c->L_dec > 0 && c->n_langs <= 16;
}

static void load_weights(fstt *m) {
    model_file *f = &m->f;
    struct cohere *co = m->co;
    const fstt_cfg_t *c = &co->c;
    const int de = c->d_enc, dfe = c->dff_enc, dke = c->dk_enc, dd = c->d_dec, dfd = c->dff_dec;
    const int kvd = c->H_kv_dec * c->dk_dec;
    load_frontend(m, c->n_mel, c->C, de, 0);

    char nm[64];
#define N(fmt, ...) (snprintf(nm, sizeof nm, fmt, __VA_ARGS__), nm)
    for (int i = 0; i < c->L_enc; i++) {
        elayer *l = &co->enc[i];
        for (int k = 0; k < 2; k++) {
            l->ff_ln[k] = mf_f32(f, N("e%d.ff%d.ln", i, k + 1), de);
            l->ff_gu[k] = mf_mat(f, N("e%d.ff%d.gu.w", i, k + 1), 2 * dfe, de);
            l->ff_gub[k] = mf_f32(f, N("e%d.ff%d.gu.b", i, k + 1), 2 * dfe);
            l->ff_dn[k] = mf_mat(f, N("e%d.ff%d.dn.w", i, k + 1), de, dfe);
            l->ff_dnb[k] = mf_f32(f, N("e%d.ff%d.dn.b", i, k + 1), de);
        }
        l->at_ln = mf_f32(f, N("e%d.at.ln", i), de);
        l->qkv = mf_mat(f, N("e%d.at.qkv.w", i), 3 * de, de);
        l->qn = mf_f32(f, N("e%d.at.qn", i), dke);
        l->kn = mf_f32(f, N("e%d.at.kn", i), dke);
        l->ao = mf_mat(f, N("e%d.at.o.w", i), de, de);
        l->aob = mf_f32(f, N("e%d.at.o.b", i), de);
        l->cv_ln = mf_f32(f, N("e%d.cv.ln", i), de);
        l->pw1 = mf_mat(f, N("e%d.cv.pw1.w", i), 2 * de, de);
        l->pw1b = mf_f32(f, N("e%d.cv.pw1.b", i), 2 * de);
        l->dww = mf_f32(f, N("e%d.cv.dw.w", i), (long)c->ksz * de);
        l->dwb = mf_f32(f, N("e%d.cv.dw.b", i), de);
        l->pw2 = mf_mat(f, N("e%d.cv.pw2.w", i), de, de);
        l->pw2b = mf_f32(f, N("e%d.cv.pw2.b", i), de);
    }
    co->e_fln = mf_f32(f, "e.fln", de);
    for (int i = 0; i < c->L_dec; i++) {
        dlayer *l = &co->dec[i];
        l->s_ln = mf_f32(f, N("d%d.s.ln", i), dd);
        l->s_qkv = mf_mat(f, N("d%d.s.qkv.w", i), dd + 2 * kvd, dd);
        l->s_o = mf_mat(f, N("d%d.s.o.w", i), dd, dd);
        l->s_qn = mf_f32(f, N("d%d.s.qn", i), c->dk_dec);
        l->s_kn = mf_f32(f, N("d%d.s.kn", i), c->dk_dec);
        l->x_ln = mf_f32(f, N("d%d.x.ln", i), dd);
        l->x_q = mf_mat(f, N("d%d.x.q.w", i), dd, dd);
        l->x_kv = mf_mat(f, N("d%d.x.kv.w", i), 2 * dd, de);
        l->x_o = mf_mat(f, N("d%d.x.o.w", i), dd, dd);
        l->x_qn = mf_f32(f, N("d%d.x.qn", i), c->dk_dec);
        l->x_kn = mf_f32(f, N("d%d.x.kn", i), c->dk_dec);
        l->m_ln = mf_f32(f, N("d%d.m.ln", i), dd);
        l->m_gu = mf_mat(f, N("d%d.m.gu.w", i), 2 * dfd, dd);
        l->m_dn = mf_mat(f, N("d%d.m.dn.w", i), dd, dfd);
    }
#undef N
    co->d_fln = mf_f32(f, "d.fln", dd);
    co->emb = mf_mat(f, "d.emb", c->V, dd);
}

static void build_rope_tables(fstt *m) {
    struct cohere *co = m->co;
    const fstt_cfg_t *c = &co->c;
    const int max_t = subsampled_frames(mel_frames(MAX_CLIP_SAMPLES));
    const size_t enc_len = (size_t)max_t * (c->dk_enc / 2), dec_len = (size_t)c->max_len * (c->dk_dec / 2);
    co->enc_cos = malloc(2 * (enc_len + dec_len) * sizeof(float));
    if (!co->enc_cos) {
        mf_fail(&m->f, "out of memory");
        return;
    }
    co->enc_sin = co->enc_cos + enc_len;
    co->dec_cos = co->enc_sin + enc_len;
    co->dec_sin = co->dec_cos + dec_len;
    rope_table(max_t, c->dk_enc, c->theta_enc, co->enc_cos, co->enc_sin);
    rope_table(c->max_len, c->dk_dec, c->theta_dec, co->dec_cos, co->dec_sin);
}

int cohere_load(fstt *m) {
    model_file *f = &m->f;
    struct cohere *co = m->co = calloc(1, sizeof *co);
    if (!co) return mf_fail(f, "out of memory");
    co->c = ((const fstt_hdr_t *)f->map)->cfg;
    co->enc = calloc((size_t)co->c.L_enc, sizeof *co->enc);
    co->dec = calloc((size_t)co->c.L_dec, sizeof *co->dec);
    if (!supported(&co->c)) return mf_fail(f, "unsupported Cohere Transcribe model shape");
    if (!co->enc || !co->dec) return mf_fail(f, "out of memory");
    load_weights(m);
    load_vocab(m, co->c.V);
    m->max_tokens = co->c.max_len;
    build_rope_tables(m);
    return f->err[0] ? -1 : 0;
}

void cohere_free(fstt *m) {
    free(m->co->enc);
    free(m->co->dec);
    free(m->co->enc_cos);
    free(m->co);
    m->co = NULL;
}

void cohere_describe(fstt *m) {
    const fstt_cfg_t *c = &m->co->c;
    const int q8 = m->sub.pw1.q != NULL;
    snprintf(m->info, sizeof m->info, "cohere-transcribe enc %dx%d dec %dx%d V=%d weights=%s kernels=%s", c->L_enc,
             c->d_enc, c->L_dec, c->d_dec, c->V, q8 ? "int8" : "f32", !q8 ? "accelerate" : m->sme ? "sme2+neon" : "neon-sdot");
}
