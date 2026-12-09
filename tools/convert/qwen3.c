/* Qwen3 language model (S1-mini): weights plus a byte-level BPE tokenizer. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "convert.h"

/* GPT-2 byte-level alphabet: unicode code point -> byte */
static int bl_byte[512];
static void bl_init(void) {
    for (int i = 0; i < 512; i++) bl_byte[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        const int keep = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        bl_byte[keep ? b : 256 + n++] = b;
    }
}
/* decode a byte-level piece (UTF-8 of mapped code points) into raw bytes; returns length or -1 */
static int bl_decode(const char *s, uint8_t *out) {
    int n = 0;
    for (const uint8_t *p = (const uint8_t *)s; *p;) {
        int cp;
        if (*p < 0x80) cp = *p++;
        else if ((*p & 0xE0) == 0xC0) { cp = (p[0] & 0x1F) << 6 | (p[1] & 0x3F); p += 2; }
        else return -1;
        if (cp >= 512 || bl_byte[cp] < 0) return -1;
        out[n++] = (uint8_t)bl_byte[cp];
    }
    return n;
}
static int cmp_mslot(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    const int32_t rx = ((const int32_t *)a)[2], ry = ((const int32_t *)b)[2];
    return x < y ? -1 : x > y ? 1 : (rx > ry) - (rx < ry);
}
int convert_qwen3(const char *dir, const char *outp, jval *cfg) {
    jval *tok = load_json(dir, "tokenizer.json");
    fstt_llm_hdr_t H;
    memset(&H, 0, sizeof H);
    H.magic = FSTT_LLM_MAGIC;
    H.version = FSTT_FORMAT_VERSION;
    fstt_llm_cfg_t *c = &H.cfg;
#define I(k) ((int32_t)json_num(json_get(cfg, k), -1))
    c->L = I("num_hidden_layers"); c->d = I("hidden_size"); c->H = I("num_attention_heads"); c->Hkv = I("num_key_value_heads");
    c->dk = I("head_dim"); c->dff = I("intermediate_size"); c->V = I("vocab_size");
    c->eps = (float)json_num(json_get(cfg, "rms_norm_eps"), 0); c->theta = (float)json_num(json_get(cfg, "rope_theta"), 0);
#undef I
    const jval *tie = json_get(cfg, "tie_word_embeddings");
    if (!tie || !tie->b || c->H % c->Hkv || c->dk != 128 || json_get(cfg, "attention_bias")->b) die("unsupported qwen3 variant%s", "");

    /* tokenizer */
    bl_init();
    const jval *vm = json_path(tok, "model.vocab"), *mg = json_path(tok, "model.merges"), *added = json_get(tok, "added_tokens");
    const int V = c->V;
    uint8_t **pb = calloc((size_t)V, sizeof *pb);
    int *pl = calloc((size_t)V, sizeof *pl);
    uint8_t *special = calloc((size_t)V, 1);
    uint8_t buf[1024];
    for (size_t i = 0; i < vm->n; i++) {
        const int id = (int)vm->items[i]->num, n = bl_decode(vm->keys[i], buf);
        if (id < 0 || id >= V || n < 0) die("bad vocab entry %s", vm->keys[i]);
        pb[id] = malloc((size_t)n); memcpy(pb[id], buf, (size_t)n); pl[id] = n;
    }
    for (size_t i = 0; added && i < added->n; i++) {
        const jval *t = added->items[i];
        const int id = (int)json_num(json_get(t, "id"), -1);
        const char *s = json_str(json_get(t, "content"));
        if (id < 0 || id >= V) die("bad added token%s", "");
        free(pb[id]);
        pl[id] = (int)strlen(s); pb[id] = (uint8_t *)strdup(s); special[id] = 1;
        if (!strcmp(s, "<|im_start|>")) c->im_start = id;
        if (!strcmp(s, "<|im_end|>")) c->im_end = id;
        if (!strcmp(s, "<|endoftext|>")) c->endoftext = id;
        if (!strcmp(s, "<think>")) c->think = id;
        if (!strcmp(s, "</think>")) c->think_end = id;
    }
    if (!c->im_start || !c->im_end || !c->think_end) die("missing chat tokens%s", "");
    uint32_t *off = malloc(((size_t)V + 1) * 4);
    size_t tot = 0;
    for (int i = 0; i < V; i++) { off[i] = (uint32_t)tot; tot += (size_t)pl[i]; } /* unused ids: empty */
    off[V] = (uint32_t)tot;
    uint8_t *bytes = malloc(tot + 1), *w = bytes;
    for (int i = 0; i < V; i++) { if (pl[i]) memcpy(w, pb[i], (size_t)pl[i]); w += pl[i]; }
    int32_t *mt = malloc(mg->n * 3 * sizeof(int32_t));
    for (size_t i = 0; i < mg->n; i++) {
        const char *a, *b;
        char tmp[1024];
        if (mg->items[i]->t == J_ARR) { a = json_str(mg->items[i]->items[0]); b = json_str(mg->items[i]->items[1]); }
        else {
            snprintf(tmp, sizeof tmp, "%s", json_str(mg->items[i]));
            char *sp = strchr(tmp, ' ');
            if (!sp) die("bad merge %s", tmp);
            *sp = 0; a = tmp; b = sp + 1;
        }
        char cat[2048];
        snprintf(cat, sizeof cat, "%s%s", a, b);
        const jval *ia = json_get(vm, a), *ib = json_get(vm, b), *ic = json_get(vm, cat);
        if (!ia || !ib || !ic) die("merge with unknown piece %s", cat);
        mt[i * 3] = (int32_t)ia->num; mt[i * 3 + 1] = (int32_t)ib->num; mt[i * 3 + 2] = (int32_t)ic->num;
    }
    c->n_merges = (int32_t)mg->n;

    st_open(dir);

    const int d = c->d, dk = c->dk, qd = c->H * dk, kvd = c->Hkv * dk, ff = c->dff;
    char nm[128], o[64];
    const double inv_sq = 1.0 / sqrt((double)dk);
    for (int i = 0; i < c->L; i++) {
#define G(name, n) (snprintf(nm, sizeof nm, "model.layers.%d.%s", i, name), st_get(nm, n))
#define N(name) (snprintf(o, sizeof o, "l%d.%s", i, name), o)
        float *t = G("input_layernorm.weight", (size_t)d); put_f32(N("ln1"), t, 1, d); free(t);
        float *q = G("self_attn.q_proj.weight", (size_t)qd * d), *k = G("self_attn.k_proj.weight", (size_t)kvd * d);
        float *v = G("self_attn.v_proj.weight", (size_t)kvd * d);
        float *qk = cat2(q, (size_t)qd * d, k, (size_t)kvd * d), *qkv = cat2(qk, (size_t)(qd + kvd) * d, v, (size_t)kvd * d);
        put_mat(N("qkv.w"), qkv, qd + 2 * kvd, d);
        free(q); free(k); free(v); free(qk); free(qkv);
        t = G("self_attn.q_norm.weight", (size_t)dk); scale(t, (size_t)dk, inv_sq); put_f32(N("qn"), t, 1, dk); free(t);
        t = G("self_attn.k_norm.weight", (size_t)dk); put_f32(N("kn"), t, 1, dk); free(t);
        t = G("self_attn.o_proj.weight", (size_t)d * qd); put_mat(N("o.w"), t, d, qd); free(t);
        t = G("post_attention_layernorm.weight", (size_t)d); put_f32(N("ln2"), t, 1, d); free(t);
        float *g = G("mlp.gate_proj.weight", (size_t)ff * d), *u = G("mlp.up_proj.weight", (size_t)ff * d);
        float *gu = cat2(g, (size_t)ff * d, u, (size_t)ff * d);
        put_mat(N("gu.w"), gu, 2 * ff, d);
        free(g); free(u); free(gu);
        t = G("mlp.down_proj.weight", (size_t)d * ff); put_mat(N("dn.w"), t, d, ff); free(t);
#undef G
#undef N
    }
    float *t = st_get("model.norm.weight", (size_t)d); put_f32("fln", t, 1, d); free(t);
    t = st_get("model.embed_tokens.weight", (size_t)V * d); put_mat("emb", t, V, d); free(t);
    put_bytes("tok.off", off, ((size_t)V + 1) * 4);
    put_bytes("tok.bytes", bytes, tot);
    put_bytes("tok.special", special, (size_t)V);
    /* merge index sorted by (left << 32 | right), lowest rank kept: the engine binary-searches it in place */
    typedef struct { uint64_t key; int32_t rank, merged; } mslot;
    mslot *ms = malloc(mg->n * sizeof *ms);
    for (size_t i = 0; i < mg->n; i++)
        ms[i] = (mslot){(uint64_t)(uint32_t)mt[i * 3] << 32 | (uint32_t)mt[i * 3 + 1], (int32_t)i, mt[i * 3 + 2]};
    qsort(ms, mg->n, sizeof *ms, cmp_mslot);
    size_t nu = 0;
    for (size_t i = 0; i < mg->n; i++)
        if (!nu || ms[nu - 1].key != ms[i].key) ms[nu++] = ms[i]; /* sorted by (key, rank): first wins */
    put_bytes("merges", ms, nu * sizeof *ms);
    c->n_merges = (int32_t)nu;
    free(ms);
    H.n_tensors = (uint32_t)n_tensors();
    write_file(outp, &H, sizeof H);
    st_close();
    return 0;
}
