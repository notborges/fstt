/* Cohere Transcribe 2: Conformer encoder (RMSNorm, RoPE, QK-norm) and a Transformer decoder prompted with the
 * language and mode. */
#ifndef FSTT_COHERE_H
#define FSTT_COHERE_H
#include "stt.h"

#define NPROMPT 6 /* decoder prompt: start, context, BOS, punctuation, mode, language */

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

struct cohere {
    fstt_cfg_t c;
    elayer *enc;
    const float *e_fln;
    dlayer *dec;
    const float *d_fln;
    mat emb;
    float *enc_cos, *enc_sin, *dec_cos, *dec_sin;
};

/* Arena sizes in floats, including alignment slack. */
size_t encoder_floats(const fstt_cfg_t *c, int T, int nthreads);
size_t decoder_floats(const fstt_cfg_t *c, int T, int nthreads);

void encoder(fstt *m, float *x, int T, carver cv);

typedef struct {
    int T;
    float *ck, *cv; /* cross-attention K/V [L][H][T][dk] */
    float *sk, *sv; /* self-attention K/V [L][Hkv][max_len][dk] */
    float *x, *h, *qkv, *att, *g, *mid, *scr, *logits;
    int looped; /* the last run repeated itself and was cut, or ran out of room */
} decoder;
/* Carve decoder state and project the cross-attention K/V of the encoder output x[T]. */
void decoder_init(fstt *m, decoder *ds, const float *x, int T, carver *cv);
/* Greedy decoding after the prompt. draft (n_draft tokens, may be empty) is an earlier transcript to check ahead; it
 * changes the speed, never the output. seq needs room for max_len tokens; returns the number generated. A loop (the
 * same block of tokens over and over) ends the run with one copy of the block kept. */
int decoder_run(fstt *m, decoder *ds, const int prompt[NPROMPT], const int *draft, int n_draft, int *seq);

#endif
