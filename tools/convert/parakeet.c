/* NVIDIA Parakeet TDT (FastConformer encoder, LSTM prediction network, token-and-duration joint), read straight from
 * a .nemo checkpoint. Shapes come from the tensors; durations and max_symbols from model_config.yaml.
 * Folds done in double precision:
 *   - conv-module BatchNorm into the depthwise convolution
 *   - the 0.5 macaron residual scale into each FFN second linear
 *   - 1/sqrt(head_dim) into the query projection and both positional biases
 *   - q/k/v projections concatenated; LSTM input and hidden weights concatenated, their biases summed
 * Models without biases (use_bias: false) get zero biases so every layer has the same form. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "convert.h"

static float *get_or_zero(const char *name, size_t n) {
    return nemo_has(name) ? nemo_get(name, n) : calloc(n, sizeof(float));
}

/* Integers of the first YAML list under key, e.g. "durations:\n  - 0\n  - 1". */
static int yaml_list(const char *y, size_t len, const char *key, int *out, int cap) {
    const char *p = strstr(y, key), *end = y + len;
    if (!p) return 0;
    p = strchr(p, '\n');
    int n = 0;
    while (p && p + 1 < end && n < cap) {
        const char *q = p + 1;
        while (q < end && *q == ' ') q++;
        if (q + 1 >= end || q[0] != '-' || q[1] != ' ') break;
        out[n++] = atoi(q + 2);
        p = memchr(q, '\n', (size_t)(end - q));
    }
    return n;
}

static int yaml_int(const char *y, const char *key, int fallback) {
    const char *p = strstr(y, key);
    return p ? atoi(p + strlen(key)) : fallback;
}

static void put_vocab(int V) {
    size_t len;
    const char *t = nemo_text("_tokenizer.vocab", &len), *end = t + len;
    if (!t) die("%s", "the checkpoint has no SentencePiece vocabulary");
    char *vb = malloc(len + 1), *w = vb;
    uint16_t *meta = calloc((size_t)V, 2);
    int n = 0;
    for (const char *p = t; p < end && n < V; n++) {
        const char *tab = memchr(p, '\t', (size_t)(end - p)), *nl = memchr(p, '\n', (size_t)(end - p));
        if (!tab || (nl && nl < tab)) die("%s", "malformed tokenizer vocabulary");
        const size_t L = (size_t)(tab - p);
        if (L == 6 && !strncmp(p, "<0x", 3) && p[5] == '>') meta[n] = (uint16_t)(0x100 | strtol(p + 3, NULL, 16));
        else if (L > 2 && p[0] == '<' && p[L - 1] == '>') meta[n] = 0xFFFF;
        memcpy(w, p, L);
        w[L] = 0;
        w += L + 1;
        p = nl ? nl + 1 : end;
    }
    if (n != V) die("%s", "tokenizer vocabulary does not match the joint network");
    put_bytes("vocab", vb, (size_t)(w - vb));
    put_bytes("tok.meta", meta, (size_t)V * 2);
    free(vb);
    free(meta);
}

static void put_ffn(int i, int f, int d, int dff) {
    char nm[96], o[32];
#define G(fn, name, n) (snprintf(nm, sizeof nm, "encoder.layers.%d.%s", i, name), fn(nm, n))
#define N(name) (snprintf(o, sizeof o, "e%d.ff%d.%s", i, f, name), o)
    char a[64];
    snprintf(a, sizeof a, "norm_feed_forward%d.weight", f); float *g = G(nemo_get, a, (size_t)d);
    snprintf(a, sizeof a, "norm_feed_forward%d.bias", f); float *b = G(nemo_get, a, (size_t)d);
    put_f32(N("ln"), g, 1, d); put_f32(N("lnb"), b, 1, d); free(g); free(b);
    snprintf(a, sizeof a, "feed_forward%d.linear1.weight", f); float *w = G(nemo_get, a, (size_t)dff * d);
    snprintf(a, sizeof a, "feed_forward%d.linear1.bias", f); b = G(get_or_zero, a, (size_t)dff);
    put_mat(N("up.w"), w, dff, d); put_f32(N("up.b"), b, 1, dff); free(w); free(b);
    snprintf(a, sizeof a, "feed_forward%d.linear2.weight", f); w = G(nemo_get, a, (size_t)d * dff);
    snprintf(a, sizeof a, "feed_forward%d.linear2.bias", f); b = G(get_or_zero, a, (size_t)d);
    scale(w, (size_t)d * dff, 0.5);
    scale(b, (size_t)d, 0.5);
    put_mat(N("dn.w"), w, d, dff); put_f32(N("dn.b"), b, 1, d); free(w); free(b);
#undef G
#undef N
}

static void put_layer(int i, const fstt_pk_cfg_t *c) {
    const int d = c->d, dk = c->dk;
    char nm[96], o[32];
#define G(fn, name, n) (snprintf(nm, sizeof nm, "encoder.layers.%d.%s", i, name), fn(nm, n))
#define N(name) (snprintf(o, sizeof o, "e%d.%s", i, name), o)
#define LN(src, dst)                                                                                                 \
    do {                                                                                                             \
        float *g_ = G(nemo_get, src ".weight", (size_t)d), *b_ = G(nemo_get, src ".bias", (size_t)d);               \
        put_f32(N(dst ".ln"), g_, 1, d); put_f32(N(dst ".lnb"), b_, 1, d); free(g_); free(b_);                       \
    } while (0)
    put_ffn(i, 1, d, c->dff);

    LN("norm_self_att", "at");
    const double s = 1.0 / sqrt((double)dk);
    float *q = G(nemo_get, "self_attn.linear_q.weight", (size_t)d * d), *k = G(nemo_get, "self_attn.linear_k.weight", (size_t)d * d);
    float *v = G(nemo_get, "self_attn.linear_v.weight", (size_t)d * d);
    float *qb = G(get_or_zero, "self_attn.linear_q.bias", (size_t)d), *kb = G(get_or_zero, "self_attn.linear_k.bias", (size_t)d);
    float *vb = G(get_or_zero, "self_attn.linear_v.bias", (size_t)d);
    scale(q, (size_t)d * d, s);
    scale(qb, (size_t)d, s);
    float *qk = cat2(q, (size_t)d * d, k, (size_t)d * d), *qkv = cat2(qk, (size_t)2 * d * d, v, (size_t)d * d);
    float *qkb = cat2(qb, d, kb, d), *qkvb = cat2(qkb, (size_t)2 * d, vb, d);
    put_mat(N("at.qkv.w"), qkv, 3 * d, d);
    put_f32(N("at.qkv.b"), qkvb, 1, 3 * d);
    free(q); free(k); free(v); free(qb); free(kb); free(vb); free(qk); free(qkv); free(qkb); free(qkvb);
    float *pw = G(nemo_get, "self_attn.linear_pos.weight", (size_t)d * d); put_mat(N("at.pos.w"), pw, d, d); free(pw);
    float *u = G(nemo_get, "self_attn.pos_bias_u", (size_t)d), *pv = G(nemo_get, "self_attn.pos_bias_v", (size_t)d);
    scale(u, (size_t)d, s);
    scale(pv, (size_t)d, s);
    put_f32(N("at.u"), u, 1, d); put_f32(N("at.v"), pv, 1, d); free(u); free(pv);
    float *ow = G(nemo_get, "self_attn.linear_out.weight", (size_t)d * d); put_mat(N("at.o.w"), ow, d, d); free(ow);
    float *ob = G(get_or_zero, "self_attn.linear_out.bias", (size_t)d); put_f32(N("at.o.b"), ob, 1, d); free(ob);

    LN("norm_conv", "cv");
    float *p1 = G(nemo_get, "conv.pointwise_conv1.weight", (size_t)2 * d * d); put_mat(N("cv.pw1.w"), p1, 2 * d, d); free(p1);
    float *p1b = G(get_or_zero, "conv.pointwise_conv1.bias", (size_t)2 * d); put_f32(N("cv.pw1.b"), p1b, 1, 2 * d); free(p1b);
    snprintf(nm, sizeof nm, "encoder.layers.%d", i);
    put_conv_dw(nemo_get, get_or_zero, nm, N("cv.dw"), d, c->ksz);
    float *p2 = G(nemo_get, "conv.pointwise_conv2.weight", (size_t)d * d); put_mat(N("cv.pw2.w"), p2, d, d); free(p2);
    float *p2b = G(get_or_zero, "conv.pointwise_conv2.bias", (size_t)d); put_f32(N("cv.pw2.b"), p2b, 1, d); free(p2b);

    put_ffn(i, 2, d, c->dff);
    LN("norm_out", "out");
#undef LN
#undef G
#undef N
}

static void put_decoder(const fstt_pk_cfg_t *c) {
    const int dp = c->d_pred, dj = c->d_joint, V1 = c->V + 1, n_logits = V1 + c->n_dur;
    char nm[96], o[32];
    float *emb = nemo_get("decoder.prediction.embed.weight", (size_t)V1 * dp);
    put_f32("p.emb", emb, V1, dp);
    free(emb);
    for (int l = 0; l < c->L_pred; l++) {
#define G(name, n) (snprintf(nm, sizeof nm, "decoder.prediction.dec_rnn.lstm.%s_l%d", name, l), nemo_get(nm, n))
        float *wi = G("weight_ih", (size_t)4 * dp * dp), *wh = G("weight_hh", (size_t)4 * dp * dp);
        float *bi = G("bias_ih", (size_t)4 * dp), *bh = G("bias_hh", (size_t)4 * dp);
#undef G
        float *w = malloc((size_t)8 * dp * dp * sizeof(float));
        for (int r = 0; r < 4 * dp; r++) {
            memcpy(w + (size_t)r * 2 * dp, wi + (size_t)r * dp, (size_t)dp * sizeof(float));
            memcpy(w + (size_t)r * 2 * dp + dp, wh + (size_t)r * dp, (size_t)dp * sizeof(float));
            bi[r] = (float)((double)bi[r] + bh[r]);
        }
        snprintf(o, sizeof o, "p.lstm%d.w", l); put_mat(o, w, 4 * dp, 2 * dp);
        snprintf(o, sizeof o, "p.lstm%d.b", l); put_f32(o, bi, 1, 4 * dp);
        free(wi); free(wh); free(bi); free(bh); free(w);
    }
    float *w = nemo_get("joint.pred.weight", (size_t)dj * dp), *b = nemo_get("joint.pred.bias", (size_t)dj);
    put_mat("j.pred.w", w, dj, dp); put_f32("j.pred.b", b, 1, dj); free(w); free(b);
    w = nemo_get("joint.enc.weight", (size_t)dj * c->d); b = nemo_get("joint.enc.bias", (size_t)dj);
    put_mat("j.enc.w", w, dj, c->d); put_f32("j.enc.b", b, 1, dj); free(w); free(b);
    w = nemo_get("joint.joint_net.2.weight", (size_t)n_logits * dj); b = nemo_get("joint.joint_net.2.bias", (size_t)n_logits);
    float *wp = calloc((size_t)c->n_out * dj, sizeof(float)), *bp = calloc((size_t)c->n_out, sizeof(float));
    memcpy(wp, w, (size_t)n_logits * dj * sizeof(float));
    memcpy(bp, b, (size_t)n_logits * sizeof(float));
    put_mat("j.out.w", wp, c->n_out, dj); put_f32("j.out.b", bp, 1, c->n_out);
    free(w); free(b); free(wp); free(bp);
}

int convert_parakeet(const char *path, const char *outp) {
    nemo_open(path);
    fstt_pk_hdr_t H;
    memset(&H, 0, sizeof H);
    H.magic = FSTT_PK_MAGIC;
    H.version = FSTT_FORMAT_VERSION;
    fstt_pk_cfg_t *c = &H.cfg;

    size_t ylen;
    const char *yaml = nemo_text("model_config.yaml", &ylen);
    if (!yaml) die("%s has no model_config.yaml", path);
    char *y = strndup(yaml, ylen);
    const char *dec = strstr(y, "\ndecoding:");
    if (!dec) die("%s", "model_config.yaml has no decoding section");
    c->n_dur = yaml_list(dec, ylen - (size_t)(dec - y), "durations:", c->dur, 8);
    c->max_symbols = yaml_int(dec, "max_symbols:", 10);
    if (strstr(y, "subsampling: dw_striding") == NULL || strstr(y, "self_attention_model: rel_pos") == NULL ||
        strstr(y, "xscaling: true") || strstr(y, "subsampling_factor: 8") == NULL)
        die("%s", "only FastConformer encoders with rel_pos attention and 8x dw_striding subsampling are supported");
    free(y);

    c->n_mel = nemo_shape("preprocessor.featurizer.fb", 1);
    c->C = nemo_shape("encoder.pre_encode.conv.0.weight", 0);
    c->d = nemo_shape("encoder.pre_encode.out.weight", 0);
    while (1) {
        char nm[64];
        snprintf(nm, sizeof nm, "encoder.layers.%d.norm_out.weight", c->L);
        if (!nemo_has(nm)) break;
        c->L++;
    }
    c->H = nemo_shape("encoder.layers.0.self_attn.pos_bias_u", 0);
    c->dk = nemo_shape("encoder.layers.0.self_attn.pos_bias_u", 1);
    c->dff = nemo_shape("encoder.layers.0.feed_forward1.linear1.weight", 0);
    c->ksz = nemo_shape("encoder.layers.0.conv.depthwise_conv.weight", 2);
    c->d_pred = nemo_shape("decoder.prediction.embed.weight", 1);
    c->V = nemo_shape("decoder.prediction.embed.weight", 0) - 1;
    while (1) {
        char nm[64];
        snprintf(nm, sizeof nm, "decoder.prediction.dec_rnn.lstm.weight_ih_l%d", c->L_pred);
        if (!nemo_has(nm)) break;
        c->L_pred++;
    }
    c->d_joint = nemo_shape("joint.pred.weight", 0);
    const int n_logits = nemo_shape("joint.joint_net.2.weight", 0);
    c->n_out = (n_logits + 31) / 32 * 32;
    c->eps = 1e-5f;
    if (c->L == 0 || c->H * c->dk != c->d || c->n_mel % 8 || c->ksz % 2 == 0 || c->L_pred == 0 || c->n_dur < 1 ||
        n_logits != c->V + 1 + c->n_dur)
        die("%s", "unsupported Parakeet checkpoint shape");

    put_vocab(c->V);
    put_frontend(c->n_mel);
    put_subsampling(nemo_get, c->C, c->n_mel, c->d);
    for (int i = 0; i < c->L; i++) put_layer(i, c);
    put_decoder(c);
    H.n_tensors = (uint32_t)n_tensors();
    write_file(outp, &H, sizeof H);
    nemo_close();
    return 0;
}
