/* NVIDIA Parakeet TDT: FastConformer encoder (LayerNorm, relative-position attention) and a token-and-duration
 * transducer: an LSTM prediction network and a joint network that picks a token and how many frames to skip. */
#ifndef FSTT_PARAKEET_H
#define FSTT_PARAKEET_H
#include "stt.h"

#define PK_MAX_PRED 4 /* prediction network layers */

typedef struct {
    const float *ff_ln[2], *ff_lnb[2], *ff_upb[2], *ff_dnb[2];
    mat ff_up[2], ff_dn[2];
    const float *at_ln, *at_lnb, *qkvb, *u, *v, *aob;
    mat qkv, pos, ao;
    const float *cv_ln, *cv_lnb, *pw1b, *dww, *dwb, *pw2b;
    mat pw1, pw2;
    const float *out_ln, *out_lnb;
} pk_layer;

struct parakeet {
    fstt_pk_cfg_t c;
    pk_layer *enc;
    const float *emb; /* [V + 1][d_pred], blank last */
    mat lstm[PK_MAX_PRED], jpred, jenc, jout;
    const float *lstmb[PK_MAX_PRED], *jpredb, *jencb, *joutb;
    float *pe; /* sinusoidal relative positions [2 max_t - 1][d], row r is position max_t - 1 - r */
    int max_t;
};

size_t pk_encoder_floats(const fstt *m, int T);
void pk_encoder(fstt *m, float *x, int T, carver cv);

size_t pk_decoder_floats(const fstt *m, int T);
/* Greedy TDT decoding of the encoder output x[T]; seq needs room for T * max_symbols tokens. Returns the token count
 * and the time spent projecting x for the joint network. */
int pk_decode(fstt *m, const float *x, int T, int *seq, carver cv, double *proj_ms);

#endif
