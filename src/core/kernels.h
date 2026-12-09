#ifndef FSTT_KERNELS_H
#define FSTT_KERNELS_H
#include <stdint.h>

/* Weight matrix W[N][K], one row per output channel. Int8 weights sit in 32-row panels [N/32][K/4][32][4] with
 * per-row scales s[N]. Float32 weights (f) are plain row-major. */
typedef struct {
    int N, K;
    const int8_t *q;
    const float *s;
    const float *f;
} mat;

void mat_row(const mat *W, int n, float *out);

/* Symmetric per-row int8 quantization: xs[m] = max|x[m]| / 127, xq = round(x / xs). */
void quant_rows(const float *x, int M, int K, int8_t *xq, float *xs);

/* y[m][n] (+)= (xq[m] . W[n]) * xs[m] * W.s[n] + bias[n] for m < M and n in panels [p0, p1). */
void gemm_q8_neon(const mat *W, const int8_t *xq, const float *xs, int M, int p0, int p1, const float *bias, float *y,
                  int ldy, int accumulate);

/* Scale raw int32 products exactly as gemm_q8_neon does: rows [m0, m1), all columns. */
void gemm_epilogue(const mat *W, const int32_t *acc, const float *xs, int m0, int m1, const float *bias, float *y,
                   int ldy, int accumulate);
/* Same for rows [0, M) and columns [n0, n1), both multiples of 4. */
void gemm_epilogue_cols(const mat *W, const int32_t *acc, int ldacc, const float *xs, int M, int n0, int n1,
                        const float *bias, float *y, int ldy, int accumulate);

/* SME2 kernels write raw int32 products; finish them with an epilogue. gemm_q8_sme takes activations packed as
 * [ceil(M/32)][K/4][32][4], zero padded. Work unit u covers panel u / MB and 32-row block u % MB, MB = ceil(M / 32). */
int sme2_available(void);
void gemm_q8_sme(const mat *W, const int8_t *ap, int M, int u0, int u1, int32_t *acc, int ldo);
void gemv_q8_sme(const mat *W, const int8_t *x, int32_t *acc);

#endif
