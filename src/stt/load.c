#pragma clang fp contract(off)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mel.h"
#include "ops.h"
#include "stt.h"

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
    const fstt_cfg_t *c = &m->c;
    const int C = c->C, de = c->d_enc, dfe = c->dff_enc, dke = c->dk_enc, dd = c->d_dec, dfd = c->dff_dec;
    const int kvd = c->H_kv_dec * c->dk_dec;
    m->window = mf_f32(f, "fe.window", 400);
    m->fb = mf_f32(f, "fe.fb", (long)c->n_mel * 257);
    m->c0w = mf_f32(f, "sub.c0.w", 9L * C); m->c0b = mf_f32(f, "sub.c0.b", C);
    m->dw1w = mf_f32(f, "sub.dw1.w", 9L * C); m->dw1b = mf_f32(f, "sub.dw1.b", C);
    m->dw2w = mf_f32(f, "sub.dw2.w", 9L * C); m->dw2b = mf_f32(f, "sub.dw2.b", C);
    m->pw1 = mf_mat(f, "sub.pw1.w", C, C); m->pw1b = mf_f32(f, "sub.pw1.b", C);
    m->pw2 = mf_mat(f, "sub.pw2.w", C, C); m->pw2b = mf_f32(f, "sub.pw2.b", C);
    m->out = mf_mat(f, "sub.out.w", de, (c->n_mel / 8) * C); m->outb = mf_f32(f, "sub.out.b", de);

    char nm[64];
#define N(fmt, ...) (snprintf(nm, sizeof nm, fmt, __VA_ARGS__), nm)
    for (int i = 0; i < c->L_enc; i++) {
        elayer *l = &m->enc[i];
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
    m->e_fln = mf_f32(f, "e.fln", de);
    for (int i = 0; i < c->L_dec; i++) {
        dlayer *l = &m->dec[i];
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
    m->d_fln = mf_f32(f, "d.fln", dd);
    m->emb = mf_mat(f, "d.emb", c->V, dd);
}

static void load_vocab(fstt *m) {
    const fstt_cfg_t *c = &m->c;
    const fstt_ent_t *ve = mf_find(&m->f, "vocab");
    m->tokmeta = mf_bytes(&m->f, "tok.meta", 2ull * c->V);
    m->vocab = calloc((size_t)c->V, sizeof *m->vocab);
    if (!ve || !m->tokmeta || !m->vocab) {
        mf_fail(&m->f, "cannot load the vocabulary");
        return;
    }
    const char *s = (const char *)(m->f.map + ve->off), *e = s + ve->nbytes;
    for (int i = 0; i < c->V; i++) {
        const char *z = memchr(s, 0, (size_t)(e - s));
        if (!z) {
            mf_fail(&m->f, "vocabulary is truncated");
            return;
        }
        m->vocab[i] = s;
        s = z + 1;
    }
}

static void build_rope_tables(fstt *m) {
    const fstt_cfg_t *c = &m->c;
    const int max_t = (mel_frames(MAX_CLIP_SAMPLES) + 7) / 8;
    const size_t enc_len = (size_t)max_t * (c->dk_enc / 2), dec_len = (size_t)c->max_len * (c->dk_dec / 2);
    m->enc_cos = malloc(2 * (enc_len + dec_len) * sizeof(float));
    if (!m->enc_cos) {
        mf_fail(&m->f, "out of memory");
        return;
    }
    m->enc_sin = m->enc_cos + enc_len;
    m->dec_cos = m->enc_sin + enc_len;
    m->dec_sin = m->dec_cos + dec_len;
    rope_table(max_t, c->dk_enc, c->theta_enc, m->enc_cos, m->enc_sin);
    rope_table(c->max_len, c->dk_dec, c->theta_dec, m->dec_cos, m->dec_sin);
}

fstt *fstt_load(const char *path, char *err, size_t errcap) {
    fstt *m = calloc(1, sizeof *m);
    if (!m) {
        snprintf(err, errcap, "out of memory");
        return NULL;
    }
    model_file *f = &m->f;
    if (!mf_open(f, path, FSTT_MAGIC, sizeof(fstt_hdr_t))) {
        m->c = ((const fstt_hdr_t *)f->map)->cfg;
        m->enc = calloc((size_t)m->c.L_enc, sizeof *m->enc);
        m->dec = calloc((size_t)m->c.L_dec, sizeof *m->dec);
        if (!supported(&m->c)) mf_fail(f, "%s has an unsupported model shape", path);
        else if (!m->enc || !m->dec) mf_fail(f, "out of memory");
        else {
            load_weights(m);
            load_vocab(m);
            build_rope_tables(m);
        }
    }
    if (f->err[0]) {
        snprintf(err, errcap, "%s", f->err);
        fstt_free(m);
        return NULL;
    }
    fstt_set_threads(m, 1);
    fstt_set_sme(m, 1);
    return m;
}

void fstt_free(fstt *m) {
    if (!m) return;
    pool_free(m->pool);
    gemm_ctx_free(&m->g);
    free(m->enc);
    free(m->dec);
    free(m->vocab);
    free(m->arena);
    free(m->enc_cos);
    mf_close(&m->f);
    free(m);
}

void fstt_set_threads(fstt *m, int n) {
    if (n < 1) n = 1;
    if (m->pool && m->nthreads == n) return;
    pool_free(m->pool);
    m->pool = pool_new(n);
    m->nthreads = n;
    m->g.pool = m->pool;
    m->g.nthreads = n;
}

int fstt_set_sme(fstt *m, int on) {
    const fstt_cfg_t *c = &m->c;
    m->sme = m->g.sme = on && m->emb.q && sme2_available();
    snprintf(m->info, sizeof m->info, "cohere-transcribe enc %dx%d dec %dx%d V=%d weights=%s kernels=%s", c->L_enc,
             c->d_enc, c->L_dec, c->d_dec, c->V, m->emb.q ? "int8" : "f32",
             !m->emb.q ? "accelerate" : m->sme ? "sme2+neon" : "neon-sdot");
    return m->sme;
}

typedef struct { double until; } warmjob;
static void warm_task(void *a, int t, int th) {
    (void)t; (void)th;
    const warmjob *j = a;
    volatile float x = 1.f;
    while (now_ms() < j->until)
        for (int i = 0; i < 1000; i++) x = x * 1.0000001f + 1e-7f;
}

void fstt_warm(fstt *m, double ms) {
    warmjob j = {now_ms() + ms};
    pool_run(m->pool, m->nthreads, warm_task, &j);
}

const fstt_stats *fstt_last_stats(const fstt *m) { return &m->stats; }
const char *fstt_info(const fstt *m) { return m->info; }
