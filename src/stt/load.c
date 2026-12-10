#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "boost.h"
#include "ops.h"
#include "pages.h"
#include "stt.h"

void load_frontend(fstt *m, int n_mel, int C, int d, int relu) {
    model_file *f = &m->f;
    subsampler *s = &m->sub;
    s->C = C;
    s->n_mel = n_mel;
    s->d = d;
    s->relu = relu;
    m->window = mf_f32(f, "fe.window", 400);
    m->fb = mf_f32(f, "fe.fb", (long)n_mel * 257);
    s->c0w = mf_f32(f, "sub.c0.w", 9L * C); s->c0b = mf_f32(f, "sub.c0.b", C);
    s->dw1w = mf_f32(f, "sub.dw1.w", 9L * C); s->dw1b = mf_f32(f, "sub.dw1.b", C);
    s->dw2w = mf_f32(f, "sub.dw2.w", 9L * C); s->dw2b = mf_f32(f, "sub.dw2.b", C);
    s->pw1 = mf_mat(f, "sub.pw1.w", C, C); s->pw1b = mf_f32(f, "sub.pw1.b", C);
    s->pw2 = mf_mat(f, "sub.pw2.w", C, C); s->pw2b = mf_f32(f, "sub.pw2.b", C);
    s->out = mf_mat(f, "sub.out.w", d, (n_mel / 8) * C); s->outb = mf_f32(f, "sub.out.b", d);
}

void load_vocab(fstt *m, int V) {
    const fstt_ent_t *ve = mf_find(&m->f, "vocab");
    m->V = V;
    m->tokmeta = mf_bytes(&m->f, "tok.meta", 2ull * V);
    m->vocab = calloc((size_t)V, sizeof *m->vocab);
    if (!ve || !m->tokmeta || !m->vocab) {
        mf_fail(&m->f, "cannot load the vocabulary");
        return;
    }
    const char *s = (const char *)(m->f.map + ve->off), *e = s + ve->nbytes;
    for (int i = 0; i < V; i++) {
        const char *z = memchr(s, 0, (size_t)(e - s));
        if (!z) {
            mf_fail(&m->f, "vocabulary is truncated");
            return;
        }
        m->vocab[i] = s;
        if (z - s > m->max_piece) m->max_piece = (int)(z - s);
        s = z + 1;
    }
}

fstt *fstt_load(const char *path, char *err, size_t errcap) {
    fstt *m = calloc(1, sizeof *m);
    if (!m) {
        snprintf(err, errcap, "out of memory");
        return NULL;
    }
    model_file *f = &m->f;
    if (!mf_open(f, path, FSTT_MAGIC, sizeof(fstt_hdr_t))) cohere_load(m);
    else if (!mf_open(f, path, FSTT_PK_MAGIC, sizeof(fstt_pk_hdr_t))) parakeet_load(m);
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
    if (m->co) cohere_free(m);
    if (m->pk) parakeet_free(m);
    boost_free(m);
    pool_free(m->pool);
    gemm_ctx_free(&m->g);
    free(m->vocab);
    pages_unmap(m->arena, m->arena_cap);
    mf_close(&m->f);
    free(m);
}

void fstt_set_threads(fstt *m, int n) {
    if (n < 1) n = 1;
    m->threads = n;
    use_threads(m, n);
}

void use_threads(fstt *m, int n) {
    if (!m->pool || n > pool_capacity(m->pool)) {
        pool_free(m->pool);
        m->pool = pool_new(n);
        m->g.pool = m->pool;
    }
    pool_set_active(m->pool, n);
    m->nthreads = m->g.nthreads = pool_size(m->pool);
}

int fstt_set_sme(fstt *m, int on) {
    m->sme = m->g.sme = on && m->sub.pw1.q && sme2_available();
    if (m->co) cohere_describe(m);
    else parakeet_describe(m);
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
