#pragma clang fp contract(off)
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "mel.h"
#include "ops.h"
#include "stt.h"

/* SentencePiece pieces mark a word start with U+2581; meta 0xFFFF marks a control token and 0x01XX a raw byte. */
static size_t detok(const fstt *m, const int *toks, int n, char *out, size_t cap) {
    size_t w = 0;
    if (!cap) return 0;
    for (int i = 0; i < n; i++) {
        const int id = toks[i];
        const uint16_t meta = m->tokmeta[id];
        if (meta == 0xFFFF) continue;
        if ((meta & 0xFF00) == 0x0100) {
            if (w + 1 < cap) out[w++] = (char)(meta & 0xFF);
            continue;
        }
        for (const char *p = m->vocab[id]; *p && w + 1 < cap;) {
            if ((unsigned char)p[0] == 0xE2 && (unsigned char)p[1] == 0x96 && (unsigned char)p[2] == 0x81) {
                out[w++] = ' ';
                p += 3;
            } else out[w++] = *p++;
        }
    }
    size_t lead = 0;
    while (lead < w && out[lead] == ' ') lead++;
    memmove(out, out + lead, w - lead);
    w -= lead;
    while (w > 0 && out[w - 1] == ' ') w--;
    out[w] = 0;
    return w;
}

static int language_token(const fstt_cfg_t *c, const char *lang) {
    if (lang && *lang && strcmp(lang, "auto"))
        for (int i = 0; i < c->n_langs; i++)
            if (!strncmp(c->lang_code[i], lang, 4)) return c->lang_tok[i];
    return c->unklang;
}

/* The decoder overlays everything after x, so the arena holds x plus the largest stage. */
static float *arena(fstt *m, int Tm, int T, carver *cv) {
    const fstt_cfg_t *c = &m->c;
    size_t front = (size_t)Tm * c->n_mel + 16 + subsample_floats(c), enc = encoder_floats(c, T, m->nthreads);
    size_t dec = decoder_floats(c, T, m->nthreads), stage = front > enc ? front : enc;
    if (dec > stage) stage = dec;
    const size_t bytes = ((size_t)T * c->d_enc + 16 + stage) * sizeof(float);
    if (bytes > m->arena_cap) {
        free(m->arena);
        m->arena = malloc(bytes + 64);
        m->arena_cap = m->arena ? bytes : 0;
        if (!m->arena) return NULL;
    }
    m->stats.arena_bytes = bytes;
    cv->p = (uint8_t *)(((uintptr_t)m->arena + 63) & ~(uintptr_t)63);
    return carve(cv, (size_t)T * c->d_enc);
}

int fstt_transcribe(fstt *m, const float *pcm, int n, const char *lang, int clean, char *out, size_t cap) {
    const fstt_cfg_t *c = &m->c;
    memset(&m->stats, 0, sizeof m->stats);
    if (cap) out[0] = 0;
    if (!pcm || n < 0 || n > MAX_CLIP_SAMPLES) return -1;
    const int Tm = mel_frames(n);
    if (Tm == 0) return 0;
    const int T1 = (Tm - 1) / 2 + 1, T2 = (T1 - 1) / 2 + 1, T = (T2 - 1) / 2 + 1;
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

    const int len = (int)detok(m, seq, ng, out, cap);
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
