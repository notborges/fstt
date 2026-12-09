#ifndef FSTT_GEMM_H
#define FSTT_GEMM_H
#include <stddef.h>
#include <stdint.h>

#include "kernels.h"
#include "pool.h"

typedef struct {
    pool *pool;
    int nthreads, sme;
    int8_t *qbuf, *apbuf;
    float *qscale;
    size_t qcap;
    int32_t *acc32;
    size_t acc_cap;
} gemm_ctx;

/* y[M][N] (+)= x[M][K] W^T + bias. Returns -1 when scratch memory cannot be allocated. */
int gemm_run(gemm_ctx *g, const mat *W, const float *x, int M, const float *bias, float *y, int acc);
void gemm_ctx_free(gemm_ctx *g);

#endif
