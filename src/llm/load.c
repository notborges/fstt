#include <stdio.h>
#include <stdlib.h>

#include "llm.h"

static void load_weights(fstt_llm *l) {
    model_file *f = &l->f;
    const fstt_llm_cfg_t *c = &l->c;
    const int d = c->d, qd = c->H * c->dk, kvd = c->Hkv * c->dk;
    char nm[48];
    for (int i = 0; i < c->L; i++) {
        layer *y = &l->ly[i];
#define NM(s) (snprintf(nm, sizeof nm, "l%d.%s", i, s), nm)
        y->ln1 = mf_f32(f, NM("ln1"), d);
        y->ln2 = mf_f32(f, NM("ln2"), d);
        y->qn = mf_f32(f, NM("qn"), c->dk);
        y->kn = mf_f32(f, NM("kn"), c->dk);
        y->qkv = mf_mat(f, NM("qkv.w"), qd + 2 * kvd, d);
        y->o = mf_mat(f, NM("o.w"), d, qd);
        y->gu = mf_mat(f, NM("gu.w"), 2 * c->dff, d);
        y->dn = mf_mat(f, NM("dn.w"), d, c->dff);
#undef NM
    }
    l->fln = mf_f32(f, "fln", d);
    l->emb = mf_mat(f, "emb", c->V, d);
    if (!f->err[0] && !l->emb.q) mf_fail(f, "language model weights must be int8");
}

static void load_tokenizer(fstt_llm *l) {
    model_file *f = &l->f;
    const fstt_llm_cfg_t *c = &l->c;
    l->tok_off = mf_bytes(f, "tok.off", ((size_t)c->V + 1) * 4);
    l->tok_bytes = mf_bytes(f, "tok.bytes", 0);
    l->tok_special = mf_bytes(f, "tok.special", (size_t)c->V);
    l->merges = mf_bytes(f, "merges", (size_t)c->n_merges * sizeof(merge));
    if (f->err[0]) return;
    for (int b = 0; b < 256; b++) l->byte_tok[b] = -1;
    for (int i = 0; i < c->V; i++)
        if (!l->tok_special[i] && l->tok_off[i + 1] - l->tok_off[i] == 1) l->byte_tok[l->tok_bytes[l->tok_off[i]]] = i;
    for (int b = 0; b < 256; b++)
        if (l->byte_tok[b] < 0) {
            mf_fail(f, "vocabulary has no token for byte %d", b);
            return;
        }
}

fstt_llm *fstt_llm_load(const char *path, char *err, size_t errcap) {
    fstt_llm *l = calloc(1, sizeof *l);
    if (!l) {
        snprintf(err, errcap, "out of memory");
        return NULL;
    }
    model_file *f = &l->f;
    if (!mf_open(f, path, FSTT_LLM_MAGIC, sizeof(fstt_llm_hdr_t))) {
        l->c = ((const fstt_llm_hdr_t *)f->map)->cfg;
        const fstt_llm_cfg_t *c = &l->c;
        if (c->L < 1 || c->d % 32 || c->dk != 128 || c->H % c->Hkv || c->V % 32 || c->dff % 32)
            mf_fail(f, "%s has an unsupported model shape", path);
    }
    if (!f->err[0]) {
        const fstt_llm_cfg_t *c = &l->c;
        const size_t kv = (size_t)c->L * c->Hkv * MAX_T * c->dk;
        l->ly = calloc((size_t)c->L, sizeof *l->ly);
        /* Only the pages of positions actually used become resident. */
        l->K = malloc(kv * sizeof(kvt));
        l->V = malloc(kv * sizeof(kvt));
        l->kv_ids = malloc(MAX_T * sizeof(int));
        l->cs = malloc((size_t)MAX_T * c->dk * sizeof(float));
        if (!l->ly || !l->K || !l->V || !l->kv_ids || !l->cs) mf_fail(f, "out of memory");
        else {
            l->sn = l->cs + (size_t)MAX_T * c->dk / 2;
            load_weights(l);
            load_tokenizer(l);
        }
    }
    if (f->err[0]) {
        snprintf(err, errcap, "%s", f->err);
        fstt_llm_free(l);
        return NULL;
    }
    l->draft_k = 8;
    fstt_llm_set_threads(l, 1);
    fstt_llm_set_sme(l, 1);
    return l;
}

void fstt_llm_free(fstt_llm *l) {
    if (!l) return;
    pool_free(l->pool);
    gemm_ctx_free(&l->g);
    free(l->ly);
    free(l->K);
    free(l->V);
    free(l->kv_ids);
    free(l->cs);
    free(l->x);
    free(l->scr);
    free(l->logits);
    mf_close(&l->f);
    free(l);
}

void fstt_llm_set_threads(fstt_llm *l, int n) {
    if (n < 1) n = 1;
    if (l->pool && l->nthreads == n) return;
    pool_free(l->pool);
    l->pool = pool_new(n);
    l->nthreads = n;
    l->g.pool = l->pool;
    l->g.nthreads = n;
    free(l->scr);
    l->scr_stride = attention_scratch(&l->c);
    l->scr = malloc((size_t)n * l->scr_stride * sizeof(float));
}

int fstt_llm_set_sme(fstt_llm *l, int on) {
    const fstt_llm_cfg_t *c = &l->c;
    l->sme = l->g.sme = on && sme2_available();
    snprintf(l->info, sizeof l->info, "qwen3 %dx%d H=%d/%d ff=%d V=%d weights=int8 kernels=%s", c->L, c->d, c->H, c->Hkv,
             c->dff, c->V, l->sme ? "sme2+neon" : "neon-sdot");
    return l->sme;
}

void fstt_llm_set_draft(fstt_llm *l, int k) { l->draft_k = k < 0 ? 0 : k > MAX_DRAFT ? MAX_DRAFT : k; }
const fstt_llm_stats *fstt_llm_last_stats(const fstt_llm *l) { return &l->stats; }
const char *fstt_llm_info(const fstt_llm *l) { return l->info; }
