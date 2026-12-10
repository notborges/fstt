#include <stdlib.h>

#include "mel.h"
#include "ops.h"
#include "parakeet.h"

int parakeet_transcribe(fstt *m, const float *pcm, int n, int *ids) {
    const fstt_pk_cfg_t *c = &m->pk->c;
    const int Tm = mel_frames(n);
    if (Tm == 0) return 0;
    const int T = subsampled_frames(Tm);
    size_t stage = frontend_floats(m, Tm), enc = pk_encoder_floats(m, T), dec = pk_decoder_floats(m, T);
    if (enc > stage) stage = enc;
    if (dec > stage) stage = dec;
    carver cv;
    if (arena_reserve(m, (size_t)T * c->d + 16 + stage, &cv)) return -1;
    float *x = carve(&cv, (size_t)T * c->d);
    const carver after_x = cv;

    const double t0 = now_ms();
    float *mel = carve(&cv, (size_t)Tm * c->n_mel);
    mel_features(m, pcm, n, Tm, mel);
    const double t1 = now_ms();
    subsample(m, mel, Tm, T, x, &cv);
    const double t2 = now_ms();
    pk_encoder(m, x, T, after_x);
    const double t3 = now_ms();
    double proj_ms;
    const int ng = pk_decode(m, x, T, ids, after_x, &proj_ms);
    const double t4 = now_ms();

    m->stats.mel_ms = t1 - t0;
    m->stats.sub_ms = t2 - t1;
    m->stats.enc_ms = t3 - t2;
    m->stats.xkv_ms = proj_ms;
    m->stats.dec_ms = t4 - t3 - proj_ms;
    m->stats.total_ms = t4 - t0;
    m->stats.n_frames = T;
    m->stats.n_tokens = ng;
    return ng;
}
