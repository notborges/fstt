/* Cohere Transcribe 2 internals. Activations are float32. Weight GEMMs run W8A8: per-row int8 weights and
 * activations with exact int32 accumulation. */
#ifndef FSTT_STT_H
#define FSTT_STT_H
#include <stddef.h>
#include <stdint.h>

#include "fstt.h"
#include "format.h"
#include "gemm.h"
#include "model_file.h"
#include "pool.h"

#define MAX_CLIP_SAMPLES (FSTT_MAX_SECONDS * FSTT_SAMPLE_RATE)
#define NPROMPT 6    /* decoder prompt: start, context, BOS, punctuation, mode, language */
#define SUB_STRIP 16 /* subsampling output frames per strip */

typedef struct {
    const float *ff_ln[2], *ff_gub[2], *ff_dnb[2];
    mat ff_gu[2], ff_dn[2];
    const float *at_ln, *qn, *kn, *aob;
    mat qkv, ao;
    const float *cv_ln, *pw1b, *dww, *dwb, *pw2b;
    mat pw1, pw2;
} elayer;

typedef struct {
    const float *s_ln, *s_qn, *s_kn, *x_ln, *x_qn, *x_kn, *m_ln;
    mat s_qkv, s_o, x_q, x_kv, x_o, m_gu, m_dn;
} dlayer;

struct fstt {
    model_file f;
    fstt_cfg_t c;
    const float *window, *fb;
    const float *c0w, *c0b, *dw1w, *dw1b, *pw1b, *dw2w, *dw2b, *pw2b, *outb;
    mat pw1, pw2, out;
    elayer *enc;
    const float *e_fln;
    dlayer *dec;
    const float *d_fln;
    mat emb;
    const char **vocab;
    const uint16_t *tokmeta;

    pool *pool;
    int nthreads, sme;
    gemm_ctx g;
    uint8_t *arena;
    size_t arena_cap;
    float *enc_cos, *enc_sin, *dec_cos, *dec_sin;
    fstt_stats stats;
    char info[256];
};

/* Bump allocator over the working arena, 64-byte aligned. */
typedef struct { uint8_t *p; } carver;
static inline float *carve(carver *c, size_t n_floats) {
    float *r = (float *)c->p;
    c->p += (n_floats * sizeof(float) + 63) & ~(size_t)63;
    return r;
}

/* Arena sizes in floats, including alignment slack. */
size_t subsample_floats(const fstt_cfg_t *c);
size_t encoder_floats(const fstt_cfg_t *c, int T, int nthreads);
size_t decoder_floats(const fstt_cfg_t *c, int T, int nthreads);

void mel_features(fstt *m, const float *pcm, int n, int n_mel_frames, float *mel);
/* 8x subsampling of mel[n_mel_frames][n_mel] into x[T][d_enc]. */
void subsample(fstt *m, const float *mel, int n_mel_frames, int T, float *x, carver *cv);
void encoder(fstt *m, float *x, int T, carver cv);

typedef struct {
    int T;
    float *ck, *cv; /* cross-attention K/V [L][H][T][dk] */
    float *sk, *sv; /* self-attention K/V [L][Hkv][max_len][dk] */
    float *x, *h, *qkv, *att, *g, *mid, *scr, *logits;
} decoder;
/* Carve decoder state and project the cross-attention K/V of the encoder output x[T]. */
void decoder_init(fstt *m, decoder *ds, const float *x, int T, carver *cv);
/* Greedy decoding after the prompt. seq needs room for max_len tokens; returns the number generated. */
int decoder_run(fstt *m, decoder *ds, const int prompt[NPROMPT], int *seq);

#endif
