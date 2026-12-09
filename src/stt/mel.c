/* Cohere Transcribe 2 front end (CohereAsrFeatureExtractor, no dither):
 * pre-emphasis 0.97 -> STFT (n_fft 512, hop 160, Hann(400, periodic=False) centered in 512, center=True with zero
 * padding) -> power -> Slaney mel -> log(x + 2^-24) -> per-feature mean/std (std unbiased, + 1e-5) over T = L/160. */
#pragma clang fp contract(off)
#include "mel.h"

#include <math.h>
#include <string.h>

#define NFFT 512
#define NBIN 257
#define HOP 160
#define WIN 400

static float tw_re[NFFT / 2], tw_im[NFFT / 2];
static int bitrev[NFFT];
static int inited;

static void fft_init(void) {
    if (inited) return;
    for (int i = 0; i < NFFT / 2; i++) {
        tw_re[i] = (float)cos(-2.0 * M_PI * i / NFFT);
        tw_im[i] = (float)sin(-2.0 * M_PI * i / NFFT);
    }
    for (int i = 0; i < NFFT; i++) {
        int r = 0;
        for (int b = 0; b < 9; b++) r |= ((i >> b) & 1) << (8 - b);
        bitrev[i] = r;
    }
    inited = 1;
}

static void fft512(float *re, float *im) {
    for (int i = 0; i < NFFT; i++) {
        const int j = bitrev[i];
        if (j > i) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int len = 2; len <= NFFT; len <<= 1) {
        const int half = len >> 1, step = NFFT / len;
        for (int i = 0; i < NFFT; i += len)
            for (int k = 0; k < half; k++) {
                const float wr = tw_re[k * step], wi = tw_im[k * step];
                const int a = i + k, b = a + half;
                const float xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr; im[a] += xi;
            }
    }
}

int mel_frames(int n_samples) { return n_samples < 2 * HOP ? 0 : n_samples / HOP; }

void mel_compute(const float *window, const float *fb, int n_mel, const float *audio, int L, int t0, int t1, float *mel) {
    fft_init();
    const int pad = NFFT / 2, woff = (NFFT - WIN) / 2;
    float re[NFFT], im[NFFT], pw[NBIN];
    short lo[256], hi[256]; /* nonzero filter range per mel bin */
    for (int m = 0; m < n_mel && m < 256; m++) {
        lo[m] = NBIN; hi[m] = 0;
        for (int k = 0; k < NBIN; k++)
            if (fb[(long)m * NBIN + k] != 0.f) { if (k < lo[m]) lo[m] = (short)k; hi[m] = (short)(k + 1); }
    }
    for (int t = t0; t < t1; t++) {
        memset(re, 0, sizeof re);
        memset(im, 0, sizeof im);
        const int j0 = t * HOP + woff - pad;
        for (int n = 0; n < WIN; n++) {
            const int j = j0 + n;
            float v = 0.f;
            if (j == 0) v = audio[0];
            else if (j > 0 && j < L) v = audio[j] - 0.97f * audio[j - 1];
            re[woff + n] = v * window[n];
        }
        fft512(re, im);
        for (int k = 0; k < NBIN; k++) pw[k] = re[k] * re[k] + im[k] * im[k];
        float *o = mel + (long)t * n_mel;
        for (int m = 0; m < n_mel; m++) {
            const float *w = fb + (long)m * NBIN;
            float acc = 0.f;
            for (int k = lo[m]; k < hi[m]; k++) acc += w[k] * pw[k];
            o[m] = logf(acc + 5.9604644775390625e-08f);
        }
    }
}

void mel_normalize(float *mel, int T, int n_mel) {
    for (int m = 0; m < n_mel; m++) {
        double mean = 0, var = 0;
        for (int t = 0; t < T; t++) mean += mel[(long)t * n_mel + m];
        mean /= T;
        for (int t = 0; t < T; t++) {
            const double d = mel[(long)t * n_mel + m] - mean;
            var += d * d;
        }
        const double sd = sqrt(var / (T > 1 ? T - 1 : 1)) + 1e-5;
        for (int t = 0; t < T; t++) mel[(long)t * n_mel + m] = (float)((mel[(long)t * n_mel + m] - mean) / sd);
    }
}
