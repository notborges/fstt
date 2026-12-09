#pragma clang fp contract(off)
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cohere.h"
#include "mel.h"
#include "ops.h"

static int language_token(const fstt_cfg_t *c, const char *lang) {
    if (lang && *lang && strcmp(lang, "auto"))
        for (int i = 0; i < c->n_langs; i++)
            if (!strncmp(c->lang_code[i], lang, 4)) return c->lang_tok[i];
    return c->unklang;
}

/* The decoder overlays everything after x, so the arena holds x plus the largest stage. */
static float *arena(fstt *m, int Tm, int T, carver *cv) {
    const fstt_cfg_t *c = &m->co->c;
    size_t stage = frontend_floats(m, Tm), enc = encoder_floats(c, T, m->nthreads), dec = decoder_floats(c, T, m->nthreads);
    if (enc > stage) stage = enc;
    if (dec > stage) stage = dec;
    if (arena_reserve(m, (size_t)T * c->d_enc + 16 + stage, cv)) return NULL;
    return carve(cv, (size_t)T * c->d_enc);
}

int cohere_transcribe(fstt *m, const float *pcm, int n, const char *lang, int clean, char *out, size_t cap) {
    const fstt_cfg_t *c = &m->co->c;
    const int Tm = mel_frames(n);
    if (Tm == 0) return 0;
    const int T = subsampled_frames(Tm);
    carver after_x;
    float *x = arena(m, Tm, T, &after_x);
    int *seq = malloc(sizeof(int) * (size_t)c->max_len);
    if (!x || !seq) {
        free(seq);
        return -1;
    }

    const double t0 = now_ms();
    carver cv = after_x;
    float *mel = carve(&cv, (size_t)Tm * c->n_mel);
    mel_features(m, pcm, n, Tm, mel);
    const double t1 = now_ms();
    subsample(m, mel, Tm, T, x, &cv);
    const double t2 = now_ms();
    encoder(m, x, T, after_x);
    const double t3 = now_ms();
    decoder ds;
    cv = after_x;
    decoder_init(m, &ds, x, T, &cv);
    const double t4 = now_ms();
    const int prompt[NPROMPT] = {c->start, c->ctx, c->bos, c->pnc, clean ? c->clean : c->verbatim, language_token(c, lang)};
    const int ng = decoder_run(m, &ds, prompt, seq);
    const double t5 = now_ms();

    const int len = (int)detokenize(m, seq, ng, out, cap);
    free(seq);
    m->stats.mel_ms = t1 - t0;
    m->stats.sub_ms = t2 - t1;
    m->stats.enc_ms = t3 - t2;
    m->stats.xkv_ms = t4 - t3;
    m->stats.dec_ms = t5 - t4;
    m->stats.total_ms = t5 - t0;
    m->stats.n_frames = T;
    m->stats.n_tokens = ng;
    return len;
}
