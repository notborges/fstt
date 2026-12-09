/* Pieces shared by the Conformer speech encoders: the log-mel front end, the 8x convolutional subsampling and the
 * conv module's depthwise convolution with its BatchNorm folded in. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "convert.h"

static double hz_to_mel(double f) {
    const double f_sp = 200.0 / 3.0, min_log_hz = 1000.0, min_log_mel = min_log_hz / f_sp, logstep = log(6.4) / 27.0;
    return f >= min_log_hz ? min_log_mel + log(f / min_log_hz) / logstep : f / f_sp;
}
static double mel_to_hz(double m) {
    const double f_sp = 200.0 / 3.0, min_log_hz = 1000.0, min_log_mel = min_log_hz / f_sp, logstep = log(6.4) / 27.0;
    return m >= min_log_mel ? min_log_hz * exp(logstep * (m - min_log_mel)) : f_sp * m;
}

/* Hann(400, periodic=False) window and a Slaney-normalized, Slaney-scale mel filter bank [n_mel][257], as
 * transformers.audio_utils builds them. */
void put_frontend(int n_mel) {
    float win[400];
    for (int n = 0; n < 400; n++) win[n] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * n / 399.0));
    put_f32("fe.window", win, 1, 400);
    const int nb = 257;
    const double sr = 16000.0, m0 = hz_to_mel(0.0), m1 = hz_to_mel(sr / 2.0);
    double *hz = malloc((size_t)(n_mel + 2) * sizeof(double));
    float *fb = malloc((size_t)n_mel * nb * sizeof(float));
    for (int i = 0; i < n_mel + 2; i++) hz[i] = mel_to_hz(m0 + (m1 - m0) * i / (n_mel + 1));
    for (int i = 0; i < n_mel; i++) {
        const double enorm = 2.0 / (hz[i + 2] - hz[i]);
        for (int k = 0; k < nb; k++) {
            const double f = (sr / 2.0) * k / (nb - 1);
            const double lower = (f - hz[i]) / (hz[i + 1] - hz[i]), upper = (hz[i + 2] - f) / (hz[i + 2] - hz[i + 1]);
            fb[(size_t)i * nb + k] = (float)(fmax(0.0, fmin(lower, upper)) * enorm);
        }
    }
    put_f32("fe.fb", fb, n_mel, nb);
    free(hz);
    free(fb);
}

/* NeMo dw_striding: conv.0 (1 -> C, 3x3 stride 2), conv.2/3 and conv.5/6 (depthwise 3x3 stride 2, pointwise), out. */
void put_subsampling(tensor_fn get, int C, int n_mel, int d) {
    char nm[96], o[32];
    float *w = get("encoder.pre_encode.conv.0.weight", (size_t)C * 9), *t = malloc((size_t)C * 9 * 4);
    for (int ch = 0; ch < C; ch++) for (int k = 0; k < 9; k++) t[k * C + ch] = w[ch * 9 + k]; /* [k][C] */
    put_f32("sub.c0.w", t, 9, C);
    free(w);
    float *b = get("encoder.pre_encode.conv.0.bias", (size_t)C);
    put_f32("sub.c0.b", b, 1, C);
    free(b);
    const int dw[2] = {2, 5}, pw[2] = {3, 6};
    for (int s = 0; s < 2; s++) {
        snprintf(nm, sizeof nm, "encoder.pre_encode.conv.%d.weight", dw[s]);
        w = get(nm, (size_t)C * 9);
        for (int ch = 0; ch < C; ch++) for (int k = 0; k < 9; k++) t[k * C + ch] = w[ch * 9 + k];
        snprintf(o, sizeof o, "sub.dw%d.w", s + 1); put_f32(o, t, 9, C);
        free(w);
        snprintf(nm, sizeof nm, "encoder.pre_encode.conv.%d.bias", dw[s]);
        b = get(nm, (size_t)C); snprintf(o, sizeof o, "sub.dw%d.b", s + 1); put_f32(o, b, 1, C); free(b);
        snprintf(nm, sizeof nm, "encoder.pre_encode.conv.%d.weight", pw[s]);
        w = get(nm, (size_t)C * C); snprintf(o, sizeof o, "sub.pw%d.w", s + 1); put_mat(o, w, C, C); free(w);
        snprintf(nm, sizeof nm, "encoder.pre_encode.conv.%d.bias", pw[s]);
        b = get(nm, (size_t)C); snprintf(o, sizeof o, "sub.pw%d.b", s + 1); put_f32(o, b, 1, C); free(b);
    }
    free(t);
    const int F = n_mel / 8;
    w = get("encoder.pre_encode.out.weight", (size_t)d * C * F);
    float *p = malloc((size_t)d * C * F * 4); /* torch flattens [C][F]; the engine keeps [F][C] */
    for (int r = 0; r < d; r++)
        for (int ch = 0; ch < C; ch++)
            for (int f = 0; f < F; f++) p[(size_t)r * C * F + (size_t)f * C + ch] = w[(size_t)r * C * F + (size_t)ch * F + f];
    put_mat("sub.out.w", p, d, F * C);
    free(w);
    free(p);
    b = get("encoder.pre_encode.out.bias", (size_t)d);
    put_f32("sub.out.b", b, 1, d);
    free(b);
}

/* Depthwise convolution of layer prefix src (kernel K over d channels) with BatchNorm (eps 1e-5) folded in, written
 * as dst.w [K][d] and dst.b. */
void put_conv_dw(tensor_fn get, tensor_fn get_bias, const char *src, const char *dst, int d, int K) {
    char nm[128];
#define G(fn, name, n) (snprintf(nm, sizeof nm, "%s.%s", src, name), fn(nm, n))
    float *bw = G(get, "conv.batch_norm.weight", (size_t)d), *bb = G(get, "conv.batch_norm.bias", (size_t)d);
    float *bm = G(get, "conv.batch_norm.running_mean", (size_t)d), *bv = G(get, "conv.batch_norm.running_var", (size_t)d);
    float *dw = G(get, "conv.depthwise_conv.weight", (size_t)d * K), *db = G(get_bias, "conv.depthwise_conv.bias", (size_t)d);
#undef G
    float *fw = malloc((size_t)K * d * 4), *fb = malloc((size_t)d * 4);
    for (int ch = 0; ch < d; ch++) {
        const double s = (double)bw[ch] / sqrt((double)bv[ch] + 1e-5);
        for (int j = 0; j < K; j++) fw[(size_t)j * d + ch] = (float)((double)dw[(size_t)ch * K + j] * s);
        fb[ch] = (float)(((double)db[ch] - bm[ch]) * s + bb[ch]);
    }
    snprintf(nm, sizeof nm, "%s.w", dst); put_f32(nm, fw, K, d);
    snprintf(nm, sizeof nm, "%s.b", dst); put_f32(nm, fb, 1, d);
    free(bw); free(bb); free(bm); free(bv); free(dw); free(db); free(fw); free(fb);
}
