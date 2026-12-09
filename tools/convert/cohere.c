/* Cohere Transcribe 2 (cohere_asr_v2).
 * Folds done in double precision:
 *   - conv-module BatchNorm (eps 1e-5) into the depthwise convolution
 *   - feed_forward_residual_scale (0.5) into each FFN down projection
 *   - 1/sqrt(head_dim) into every q_norm weight
 *   - the decoder encoder_bridge into the cross-attention k/v projections ([d_dec, d_enc])
 *   - gate/up and q/k/v projections concatenated so each runs as one GEMM */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "convert.h"

int convert_cohere(const char *dir, const char *outp, jval *cfg) {
    jval *pcfg = load_json(dir, "processor_config.json");
    jval *gcfg = load_json(dir, "generation_config.json"), *tok = load_json(dir, "tokenizer.json");

    fstt_hdr_t H;
    memset(&H, 0, sizeof H);
    H.magic = FSTT_MAGIC;
    H.version = FSTT_FORMAT_VERSION;
    fstt_cfg_t *c = &H.cfg;
    const jval *ec = json_get(cfg, "encoder_config"), *dc = json_get(cfg, "decoder_config");
#define I(o, k) ((int32_t)json_num(json_get(o, k), -1))
    c->L_enc = I(ec, "num_hidden_layers"); c->d_enc = I(ec, "hidden_size"); c->H_enc = I(ec, "num_attention_heads");
    c->dk_enc = c->d_enc / c->H_enc; c->dff_enc = I(ec, "intermediate_size"); c->ksz = I(ec, "conv_kernel_size");
    c->C = I(ec, "subsampling_conv_channels"); c->n_mel = I(ec, "num_mel_bins");
    c->L_dec = I(dc, "num_hidden_layers"); c->d_dec = I(dc, "hidden_size"); c->H_dec = I(dc, "num_attention_heads");
    c->H_kv_dec = I(dc, "num_key_value_heads"); c->dk_dec = I(dc, "head_dim"); c->dff_dec = I(dc, "intermediate_size");
    c->V = I(dc, "vocab_size"); c->max_len = I(gcfg, "max_length");
    c->eos = I(cfg, "eos_token_id"); c->bos = I(cfg, "bos_token_id"); c->pad = I(cfg, "pad_token_id");
    c->start = I(cfg, "decoder_start_token_id");
    c->eps_enc = (float)json_num(json_get(ec, "rms_norm_eps"), 0); c->eps_dec = (float)json_num(json_get(dc, "rms_norm_eps"), 0);
    c->theta_enc = (float)json_num(json_path(ec, "rope_parameters.rope_theta"), 0);
    c->theta_dec = (float)json_num(json_path(dc, "rope_parameters.rope_theta"), 0);
#undef I
    const double ff_scale = json_num(json_get(ec, "feed_forward_residual_scale"), 0.5);
    if (json_num(json_get(ec, "subsampling_factor"), 0) != 8 || c->n_mel % 8 || c->dk_dec <= 0 || c->d_enc % c->H_enc)
        die("unsupported architecture%s", "");
    const jval *fe = json_get(pcfg, "feature_extractor");
    if (json_num(json_get(fe, "n_fft"), 0) != 512 || json_num(json_get(fe, "hop_length"), 0) != 160 ||
        json_num(json_get(fe, "win_length"), 0) != 400 || json_num(json_get(fe, "sampling_rate"), 0) != 16000)
        die("unsupported feature extractor%s", "");

    /* tokenizer: vocab pieces + per-token class */
    const jval *vm = json_path(tok, "model.vocab");
    if (!vm || (int)vm->n != c->V) die("vocab size mismatch%s", "");
    char **piece = calloc((size_t)c->V, sizeof *piece);
    for (size_t i = 0; i < vm->n; i++) {
        int id = (int)vm->items[i]->num;
        if (id < 0 || id >= c->V) die("bad vocab id%s", "");
        piece[id] = vm->keys[i];
    }
    uint16_t *meta = calloc((size_t)c->V, 2);
    const jval *added = json_get(tok, "added_tokens");
    for (size_t i = 0; added && i < added->n; i++) {
        const jval *t = added->items[i];
        const jval *sp = json_get(t, "special");
        int id = (int)json_num(json_get(t, "id"), -1);
        if (id >= 0 && id < c->V && sp && sp->b) meta[id] = 0xFFFF;
    }
    size_t vbytes = 0;
    for (int i = 0; i < c->V; i++) {
        if (!piece[i]) die("vocab hole%s", "");
        size_t L = strlen(piece[i]);
        vbytes += L + 1;
        if (meta[i] != 0xFFFF && L == 6 && !strncmp(piece[i], "<0x", 3) && piece[i][5] == '>')
            meta[i] = (uint16_t)(0x100 | strtol(piece[i] + 3, NULL, 16));
    }
    char *vb = malloc(vbytes), *w = vb;
    for (int i = 0; i < c->V; i++) { size_t L = strlen(piece[i]) + 1; memcpy(w, piece[i], L); w += L; }
#define TOKID(s) ({ const jval *_t = json_get(vm, s); if (!_t) die("missing token %s", s); (int32_t)_t->num; })
    c->ctx = TOKID("<|startofcontext|>"); c->pnc = TOKID("<|pnc|>");
    c->verbatim = TOKID("<|verbatim|>"); c->clean = TOKID("<|clean|>"); c->unklang = TOKID("<|unklang|>");
    const jval *langs = json_path(pcfg, "prompt_slots.language.values");
    if (!langs || langs->n > 16) die("bad language list%s", "");
    c->n_langs = (int32_t)langs->n;
    for (size_t i = 0; i < langs->n; i++) {
        const char *code = json_str(langs->items[i]);
        char t[32];
        snprintf(t, sizeof t, "<|%s|>", code);
        strncpy(c->lang_code[i], code, 4);
        c->lang_tok[i] = TOKID(t);
    }
#undef TOKID

    st_open(dir);

    const int C = c->C, de = c->d_enc, dfe = c->dff_enc, dke = c->dk_enc, K = c->ksz;
    const int dd = c->d_dec, dfd = c->dff_dec, dkd = c->dk_dec, kvd = c->H_kv_dec * dkd;
    char nm[128], o[64];

    put_frontend(c->n_mel);
    put_subsampling(st_get, C, c->n_mel, de);

    /* encoder layers */
    const double inv_sq_e = 1.0 / sqrt((double)dke), inv_sq_d = 1.0 / sqrt((double)dkd);
    for (int i = 0; i < c->L_enc; i++) {
#define G(name, n) (snprintf(nm, sizeof nm, "encoder.layers.%d.%s", i, name), st_get(nm, n))
#define N(name) (snprintf(o, sizeof o, "e%d.%s", i, name), o)
        for (int f = 1; f <= 2; f++) {
            char a[64];
            snprintf(a, sizeof a, "norm_feed_forward%d.weight", f);
            float *ln = G(a, (size_t)de);
            snprintf(a, sizeof a, "ff%d.ln", f); put_f32(N(a), ln, 1, de); free(ln);
            snprintf(a, sizeof a, "feed_forward%d.gate_proj.weight", f); float *gw = G(a, (size_t)dfe * de);
            snprintf(a, sizeof a, "feed_forward%d.up_proj.weight", f);   float *uw = G(a, (size_t)dfe * de);
            snprintf(a, sizeof a, "feed_forward%d.gate_proj.bias", f);   float *gb = G(a, (size_t)dfe);
            snprintf(a, sizeof a, "feed_forward%d.up_proj.bias", f);     float *ub = G(a, (size_t)dfe);
            float *guw = cat2(gw, (size_t)dfe * de, uw, (size_t)dfe * de), *gub = cat2(gb, dfe, ub, dfe);
            snprintf(a, sizeof a, "ff%d.gu.w", f); put_mat(N(a), guw, 2 * dfe, de);
            snprintf(a, sizeof a, "ff%d.gu.b", f); put_f32(N(a), gub, 1, 2 * dfe);
            free(gw); free(uw); free(gb); free(ub); free(guw); free(gub);
            snprintf(a, sizeof a, "feed_forward%d.down_proj.weight", f); float *dw = G(a, (size_t)de * dfe);
            snprintf(a, sizeof a, "feed_forward%d.down_proj.bias", f);   float *db = G(a, (size_t)de);
            scale(dw, (size_t)de * dfe, ff_scale);
            scale(db, (size_t)de, ff_scale);
            snprintf(a, sizeof a, "ff%d.dn.w", f); put_mat(N(a), dw, de, dfe);
            snprintf(a, sizeof a, "ff%d.dn.b", f); put_f32(N(a), db, 1, de);
            free(dw); free(db);
        }
        float *ln = G("norm_self_att.weight", (size_t)de); put_f32(N("at.ln"), ln, 1, de); free(ln);
        float *q = G("self_attn.linear_q.weight", (size_t)de * de), *k = G("self_attn.linear_k.weight", (size_t)de * de);
        float *v = G("self_attn.linear_v.weight", (size_t)de * de);
        float *qk = cat2(q, (size_t)de * de, k, (size_t)de * de), *qkv = cat2(qk, (size_t)2 * de * de, v, (size_t)de * de);
        put_mat(N("at.qkv.w"), qkv, 3 * de, de);
        free(q); free(k); free(v); free(qk); free(qkv);
        float *ow = G("self_attn.linear_out.weight", (size_t)de * de); put_mat(N("at.o.w"), ow, de, de); free(ow);
        float *ob = G("self_attn.linear_out.bias", (size_t)de); put_f32(N("at.o.b"), ob, 1, de); free(ob);
        float *qn = G("self_attn.q_norm.weight", (size_t)dke); scale(qn, dke, inv_sq_e); put_f32(N("at.qn"), qn, 1, dke); free(qn);
        float *kn = G("self_attn.k_norm.weight", (size_t)dke); put_f32(N("at.kn"), kn, 1, dke); free(kn);

        ln = G("norm_conv.weight", (size_t)de); put_f32(N("cv.ln"), ln, 1, de); free(ln);
        float *p1 = G("conv.pointwise_conv1.weight", (size_t)2 * de * de); put_mat(N("cv.pw1.w"), p1, 2 * de, de); free(p1);
        float *p1b = G("conv.pointwise_conv1.bias", (size_t)2 * de); put_f32(N("cv.pw1.b"), p1b, 1, 2 * de); free(p1b);
        snprintf(nm, sizeof nm, "encoder.layers.%d", i);
        put_conv_dw(st_get, st_get, nm, N("cv.dw"), de, K);
        float *p2 = G("conv.pointwise_conv2.weight", (size_t)de * de); put_mat(N("cv.pw2.w"), p2, de, de); free(p2);
        float *p2b = G("conv.pointwise_conv2.bias", (size_t)de); put_f32(N("cv.pw2.b"), p2b, 1, de); free(p2b);
#undef G
#undef N
    }
    float *efl = st_get("encoder.final_norm.weight", (size_t)de); put_f32("e.fln", efl, 1, de); free(efl);

    /* decoder layers */
    float *bridge = st_get("transf_decoder._decoder.encoder_bridge.weight", (size_t)dd * de); /* [dd][de] */
    for (int i = 0; i < c->L_dec; i++) {
#define G(name, n) (snprintf(nm, sizeof nm, "transf_decoder._decoder.layers.%d.%s", i, name), st_get(nm, n))
#define N(name) (snprintf(o, sizeof o, "d%d.%s", i, name), o)
        float *ln = G("self_norm.weight", (size_t)dd); put_f32(N("s.ln"), ln, 1, dd); free(ln);
        float *q = G("self_attention.q_proj.weight", (size_t)dd * dd), *k = G("self_attention.k_proj.weight", (size_t)kvd * dd);
        float *v = G("self_attention.v_proj.weight", (size_t)kvd * dd);
        float *qk = cat2(q, (size_t)dd * dd, k, (size_t)kvd * dd), *qkv = cat2(qk, (size_t)(dd + kvd) * dd, v, (size_t)kvd * dd);
        put_mat(N("s.qkv.w"), qkv, dd + 2 * kvd, dd);
        free(q); free(k); free(v); free(qk); free(qkv);
        float *ow = G("self_attention.o_proj.weight", (size_t)dd * dd); put_mat(N("s.o.w"), ow, dd, dd); free(ow);
        float *qn = G("self_attention.q_norm.weight", (size_t)dkd); scale(qn, dkd, inv_sq_d); put_f32(N("s.qn"), qn, 1, dkd); free(qn);
        float *kn = G("self_attention.k_norm.weight", (size_t)dkd); put_f32(N("s.kn"), kn, 1, dkd); free(kn);

        ln = G("cross_norm.weight", (size_t)dd); put_f32(N("x.ln"), ln, 1, dd); free(ln);
        float *xq = G("cross_attention.q_proj.weight", (size_t)dd * dd); put_mat(N("x.q.w"), xq, dd, dd); free(xq);
        float *xk = G("cross_attention.k_proj.weight", (size_t)dd * dd), *xv = G("cross_attention.v_proj.weight", (size_t)dd * dd);
        float *kv = malloc((size_t)2 * dd * de * 4);
        for (int half = 0; half < 2; half++) { /* fused = W[dd][dd] @ bridge[dd][de], in double */
            const float *W = half ? xv : xk;
            double *acc = malloc((size_t)de * sizeof(double));
            for (int r = 0; r < dd; r++) {
                for (int j = 0; j < de; j++) acc[j] = 0.0;
                for (int m = 0; m < dd; m++) {
                    const double a = W[(size_t)r * dd + m];
                    const float *br = bridge + (size_t)m * de;
                    for (int j = 0; j < de; j++) acc[j] += a * br[j];
                }
                for (int j = 0; j < de; j++) kv[((size_t)half * dd + r) * de + j] = (float)acc[j];
            }
            free(acc);
        }
        put_mat(N("x.kv.w"), kv, 2 * dd, de);
        free(xk); free(xv); free(kv);
        float *xo = G("cross_attention.o_proj.weight", (size_t)dd * dd); put_mat(N("x.o.w"), xo, dd, dd); free(xo);
        qn = G("cross_attention.q_norm.weight", (size_t)dkd); scale(qn, dkd, inv_sq_d); put_f32(N("x.qn"), qn, 1, dkd); free(qn);
        kn = G("cross_attention.k_norm.weight", (size_t)dkd); put_f32(N("x.kn"), kn, 1, dkd); free(kn);

        ln = G("ffn_norm.weight", (size_t)dd); put_f32(N("m.ln"), ln, 1, dd); free(ln);
        float *gw = G("ffn.gate_proj.weight", (size_t)dfd * dd), *uw = G("ffn.up_proj.weight", (size_t)dfd * dd);
        float *gu = cat2(gw, (size_t)dfd * dd, uw, (size_t)dfd * dd);
        put_mat(N("m.gu.w"), gu, 2 * dfd, dd);
        free(gw); free(uw); free(gu);
        float *dw = G("ffn.down_proj.weight", (size_t)dd * dfd); put_mat(N("m.dn.w"), dw, dd, dfd); free(dw);
#undef G
#undef N
    }
    free(bridge);
    float *dfl = st_get("transf_decoder._decoder.final_norm.weight", (size_t)dd); put_f32("d.fln", dfl, 1, dd); free(dfl);
    float *emb = st_get("transf_decoder._decoder.embedding.token_embedding.weight", (size_t)c->V * dd);
    put_mat("d.emb", emb, c->V, dd);
   
    free(emb);
    put_bytes("vocab", vb, vbytes);
    put_bytes("tok.meta", meta, (size_t)c->V * 2);

    H.n_tensors = (uint32_t)n_tensors();
    write_file(outp, &H, sizeof H);
    st_close();
    json_free(cfg); json_free(pcfg); json_free(gcfg); json_free(tok);
    return 0;
}
