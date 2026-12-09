/* Checks the NEON and SME2 int8 kernels against a scalar reference on random data, and against each other bit for
 * bit. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kernels.h"

static void pack_a32(const int8_t *xq, int M, int K, int8_t *ap) {
    for (int mb = 0; mb < (M + 31) / 32; mb++)
        for (int r = 0; r < 32 && mb * 32 + r < M; r++)
            for (int k4 = 0; k4 < K / 4; k4++) memcpy(ap + (long)mb * K * 32 + (long)k4 * 128 + r * 4, xq + (long)(mb * 32 + r) * K + k4 * 4, 4);
}
static void pack_w(const int8_t *q, int N, int K, int8_t *pk) {
    for (int nb = 0; nb < N / 32; nb++)
        for (int k4 = 0; k4 < K / 4; k4++)
            for (int r = 0; r < 32; r++) memcpy(pk + (((long)nb * (K / 4) + k4) * 32 + r) * 4, q + (long)(nb * 32 + r) * K + k4 * 4, 4);
}
int main(void) {
    int fails = 0;
    const int Ms[] = {1, 3, 5, 16, 17, 31, 32, 33, 70}, Ns[] = {32, 64, 96}, Ks[] = {16, 64, 768};
    srand(1);
    for (int a = 0; a < 9; a++) for (int b = 0; b < 3; b++) for (int c = 0; c < 3; c++) {
        const int M = Ms[a], N = Ns[b], K = Ks[c];
        int8_t *w = malloc((size_t)N * K), *wp = malloc((size_t)N * K), *xq = malloc((size_t)M * K);
        int8_t *ap = calloc((size_t)((M + 31) / 32) * 32 * K, 1);
        float *ws = malloc(N * 4), *xs = malloc(M * 4), *bias = malloc(N * 4);
        float *y0 = malloc((size_t)M * N * 4), *y1 = calloc((size_t)M * N, 4), *y2 = calloc((size_t)M * N, 4);
        for (int i = 0; i < N * K; i++) w[i] = (int8_t)(rand() % 255 - 127);
        for (int i = 0; i < M * K; i++) xq[i] = (int8_t)(rand() % 255 - 127);
        for (int i = 0; i < N; i++) { ws[i] = 0.001f * (1 + rand() % 100); bias[i] = (rand() % 100) * 0.01f; }
        for (int i = 0; i < M; i++) xs[i] = 0.01f * (1 + rand() % 100);
        pack_w(w, N, K, wp);
        for (int m = 0; m < M; m++) for (int n = 0; n < N; n++) {
            long acc = 0;
            for (int k = 0; k < K; k++) acc += w[(long)n * K + k] * xq[(long)m * K + k];
            y0[(long)m * N + n] = (float)acc * xs[m] * ws[n] + bias[n];
        }
        mat W = {N, K, wp, ws, NULL};
        gemm_q8_neon(&W, xq, xs, M, 0, N / 32, bias, y1, N, 0);
        double e1 = 0, e2 = 0;
        for (int i = 0; i < M * N; i++) e1 = fmax(e1, fabs(y1[i] - y0[i]) / (fabs(y0[i]) + 1e-3));
        if (sme2_available()) {
            pack_a32(xq, M, K, ap);
            int32_t *acc = malloc((size_t)M * N * 4);
            const int nu = N / 32 * ((M + 31) / 32), cut = nu / 2;
            gemm_q8_sme(&W, ap, M, 0, nu, acc, N);
            gemm_epilogue(&W, acc, xs, 0, M, bias, y2, N, 0);
            if (M == 1) {
                int32_t *dots = malloc(N * sizeof *dots);
                gemv_q8_sme(&W, xq, dots);
                if (memcmp(acc, dots, N * sizeof *dots)) {
                    printf("SME GEMV differs from GEMM N=%d K=%d\n", N, K);
                    fails++;
                }
                free(dots);
            }
            free(acc);
            for (int i = 0; i < M * N; i++) e2 = fmax(e2, fabs(y2[i] - y0[i]) / (fabs(y0[i]) + 1e-3));
            if (memcmp(y1, y2, (size_t)M * N * 4)) { printf("SME != NEON bitwise M=%d N=%d K=%d\n", M, N, K); fails++; }
            int32_t *acc2 = malloc((size_t)M * N * 4);
            float *y3 = calloc((size_t)M * N, 4);
            gemm_q8_sme(&W, ap, M, 0, cut, acc2, N);
            gemm_q8_sme(&W, ap, M, cut, nu, acc2, N);
            gemm_epilogue_cols(&W, acc2, N, xs, M, 0, N, bias, y3, N, 0);
            if (memcmp(y1, y3, (size_t)M * N * 4)) { printf("split SME != NEON bitwise M=%d N=%d K=%d\n", M, N, K); fails++; }
            free(acc2); free(y3);
        }
        if (e1 > 1e-5 || e2 > 1e-5) { printf("FAIL M=%d N=%d K=%d neon=%.2e sme=%.2e\n", M, N, K, e1, e2); fails++; }
        free(w); free(wp); free(xq); free(ap); free(ws); free(xs); free(bias); free(y0); free(y1); free(y2);
    }
    printf("%s (%d failures)\n", fails ? "FAILED" : "all GEMM tests passed", fails);
    return fails != 0;
}
