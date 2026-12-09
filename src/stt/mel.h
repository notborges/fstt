#ifndef FSTT_MEL_H
#define FSTT_MEL_H

int mel_frames(int n_samples);
/* Log-mel rows [t0, t1) into mel[T][n_mel] (unnormalized). Rows are independent, so this can run while recording. */
void mel_compute(const float *window, const float *fb, int n_mel, const float *audio, int L, int t0, int t1, float *mel);
void mel_normalize(float *mel, int T, int n_mel);

#endif
