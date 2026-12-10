/* W8A8 GEMM driver. Quantizes the activations, then splits the work between the thread pool and the SME2 units.
 * Every path produces bit-identical results. */
#pragma clang fp contract(off)
#include "gemm.h"
#include "pages.h"

#include <Accelerate/Accelerate.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#define SME_MIN_ROWS 16
#define SME_MIN_ROWS_1T 6 /* with one thread SME pays off sooner: the speech decoder prompt has 6 rows */

typedef struct {
    const mat *W;
    const int8_t *xq;
    const float *xs, *bias;
    float *y;
    int M, per, acc, np;
    int32_t *acc32;
    _Atomic uint64_t *range; /* unclaimed work units [lo, hi) packed as hi << 32 | lo */
    _Atomic int *owner;      /* per-cluster flag: SME unit taken */
    const int8_t *xrow;
} gjob;

static void neon_task(void *a, int t, int th) {
    (void)th;
    const gjob *j = a;
    const int p0 = t * j->per, p1 = p0 + j->per < j->np ? p0 + j->per : j->np;
    gemm_q8_neon(j->W, j->xq, j->xs, j->M, p0, p1, j->bias, j->y, j->W->N, j->acc);
}

/* CPU cluster of the calling thread. macOS keeps cluster << 12 | cpu in TPIDR_EL0; only used as a scheduling hint. */
static inline int cur_cluster(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, TPIDR_EL0" : "=r"(v));
    return (int)((v >> 12) & 7);
}

/* Claim up to n units from the front (SME) or the back (NEON) of the shared range. */
static int claim(_Atomic uint64_t *r, int n, int front, int *p0) {
    uint64_t v = atomic_load_explicit(r, memory_order_relaxed);
    for (;;) {
        const int lo = (int)(uint32_t)v, hi = (int)(v >> 32);
        if (lo >= hi) return 0;
        const int k = hi - lo < n ? hi - lo : n;
        const uint64_t nv = front ? ((uint64_t)hi << 32 | (uint32_t)(lo + k)) : ((uint64_t)(hi - k) << 32 | (uint32_t)lo);
        if (atomic_compare_exchange_weak_explicit(r, &v, nv, memory_order_relaxed, memory_order_relaxed)) {
            *p0 = front ? lo : hi - k;
            return k;
        }
    }
}

/* The first thread on each cluster drives that cluster's SME unit, taking chunks of units from the front. Every
 * other thread computes single 32x32 units with NEON from the back. */
static void sme_mixed_task(void *a, int t, int th) {
    (void)t; (void)th;
    const gjob *j = a;
    const int c = cur_cluster();
    int expect = 0, p0, k;
    if (atomic_compare_exchange_strong(&j->owner[c], &expect, 1)) {
        while ((k = claim(j->range, j->per, 1, &p0)) > 0) gemm_q8_sme(j->W, j->xq, j->M, p0, p0 + k, j->acc32, j->W->N);
        atomic_store(&j->owner[c], 0);
        return;
    }
    while ((k = claim(j->range, 1, 0, &p0)) > 0) {
        const int MB = (j->M + 31) / 32, p = p0 / MB, r0 = p0 % MB * 32, rows = j->M - r0 < 32 ? j->M - r0 : 32;
        const long N = j->W->N;
        gemm_q8_neon(j->W, j->xrow + r0 * (long)j->W->K, j->xs + r0, rows, p, p + 1, j->bias, j->y + r0 * N, (int)N,
                     j->acc);
    }
}

/* Scale the units SME computed, [0, np) in panel-major order, for one range of rows. */
static void epi_cols_task(void *a, int t, int th) {
    (void)th;
    const gjob *j = a;
    const int r0 = t * j->per, r1 = r0 + j->per < j->M ? r0 + j->per : j->M;
    const int MB = (j->M + 31) / 32, full = j->np / MB, part_rows = j->np % MB * 32;
    for (int r = r0; r < r1; r++) {
        const int n1 = (full + (r < part_rows)) * 32;
        if (n1) gemm_epilogue_cols(j->W, j->acc32 + (long)r * j->W->N, j->W->N, j->xs + r, 1, 0, n1, j->bias,
                                   j->y + (long)r * j->W->N, j->W->N, j->acc);
    }
}

/* Pack activations for SME. One task per (32-row block, 32 k4 lines), so tasks never share a cache line. */
typedef struct { const int8_t *xq; int8_t *ap; int K, M, kchunks; } pjob;
static void pack_task(void *a, int t, int th) {
    (void)th;
    const pjob *j = a;
    const int mb = t / j->kchunks, k40 = (t % j->kchunks) * 32, K4 = j->K / 4;
    const int k41 = k40 + 32 < K4 ? k40 + 32 : K4;
    int8_t *dst = j->ap + (long)mb * j->K * 32;
    for (int r = 0; r < 32; r++) {
        const int m = mb * 32 + r;
        if (m < j->M) {
            const int32_t *src = (const int32_t *)(j->xq + (long)m * j->K);
            for (int k4 = k40; k4 < k41; k4++) memcpy(dst + (long)k4 * 128 + r * 4, src + k4, 4);
        } else
            for (int k4 = k40; k4 < k41; k4++) memset(dst + (long)k4 * 128 + r * 4, 0, 4);
    }
}

typedef struct { const float *x; int8_t *xq; float *xs; int K, rows_per, M; } qjob;
static void quant_task(void *a, int t, int th) {
    (void)th;
    const qjob *j = a;
    const int r0 = t * j->rows_per, r1 = r0 + j->rows_per < j->M ? r0 + j->rows_per : j->M;
    quant_rows(j->x + (long)r0 * j->K, r1 - r0, j->K, j->xq + (long)r0 * j->K, j->xs + r0);
}

static void quant_par(gemm_ctx *g, const float *x, int M, int K) {
    const int nt = g->nthreads;
    qjob q = {x, g->qbuf, g->qscale, K, (M + nt * 2 - 1) / (nt * 2), M};
    pool_run(g->pool, (M + q.rows_per - 1) / q.rows_per, quant_task, &q);
}

static void release_q(gemm_ctx *g) {
    pages_unmap(g->qbuf, g->qcap);
    pages_unmap(g->apbuf, g->qcap);
    pages_unmap(g->qscale, g->qcap / 16 * sizeof(float));
    g->qbuf = g->apbuf = NULL;
    g->qscale = NULL;
    g->qcap = 0;
}

static int32_t *acc_buf(gemm_ctx *g, size_t n) {
    if (n > g->acc_cap) {
        pages_unmap(g->acc32, g->acc_cap * sizeof(int32_t));
        g->acc32 = pages_map(n * sizeof(int32_t));
        g->acc_cap = g->acc32 ? n : 0;
    }
    return g->acc32;
}

int gemm_run(gemm_ctx *g, const mat *W, const float *x, int M, const float *bias, float *y, int acc) {
    const int N = W->N, K = W->K;
    if (W->f) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.f, x, K, W->f, K, acc ? 1.f : 0.f, y, N);
        if (bias)
            for (int r = 0; r < M; r++) vDSP_vadd(y + (long)r * N, 1, bias, 1, y + (long)r * N, 1, (vDSP_Length)N);
        return 0;
    }
    const size_t need = (size_t)((M + 31) & ~31) * K;
    if (need > g->qcap) {
        release_q(g);
        g->qcap = need * 2;
        g->qbuf = pages_map(g->qcap);
        g->apbuf = pages_map(g->qcap);
        g->qscale = pages_map(g->qcap / 16 * sizeof(float));
        if (!g->qbuf || !g->apbuf || !g->qscale) { release_q(g); return -1; }
    }
    const int nt = g->nthreads, np = N / 32;
    /* Raw int32 results go straight into y (the epilogue scales them in place) unless the GEMM accumulates. */
    if (g->sme && M == 1 && nt == 1) {
        int32_t *a32 = acc ? acc_buf(g, (size_t)N) : (int32_t *)y;
        if (!a32) return -1;
        quant_rows(x, 1, K, g->qbuf, g->qscale);
        gemv_q8_sme(W, g->qbuf, a32);
        gemm_epilogue(W, a32, g->qscale, 0, 1, bias, y, N, acc);
        return 0;
    }
    if (g->sme && M >= (nt == 1 ? SME_MIN_ROWS_1T : SME_MIN_ROWS)) {
        quant_par(g, x, M, K);
        pjob pj = {g->qbuf, g->apbuf, K, M, (K / 4 + 31) / 32};
        pool_run(g->pool, (M + 31) / 32 * pj.kchunks, pack_task, &pj);
        int32_t *a32 = acc ? acc_buf(g, (size_t)M * N) : (int32_t *)y;
        if (!a32) return -1;
        const int nu = np * ((M + 31) / 32);
        _Atomic uint64_t range = (uint64_t)nu << 32;
        _Atomic int owner[8] = {0};
        gjob j = {W, g->apbuf, g->qscale, bias, y, M, nu / 32 > 1 ? nu / 32 : 1, acc, nu, a32, &range, owner, g->qbuf};
        pool_run(g->pool, nt, sme_mixed_task, &j);
        j.np = (int)(uint32_t)atomic_load(&range); /* SME finished units [0, lo) */
        if (j.np > 0) {
            j.per = (M + nt * 2 - 1) / (nt * 2);
            pool_run(g->pool, (M + j.per - 1) / j.per, epi_cols_task, &j);
        }
        return 0;
    }
    if (M >= 16 && nt > 1) quant_par(g, x, M, K);
    else quant_rows(x, M, K, g->qbuf, g->qscale);
    int per = nt == 1 ? np : M < 16 ? (np + nt - 1) / nt : np / (nt * 3);
    if (per < 1) per = 1;
    gjob j = {W, g->qbuf, g->qscale, bias, y, M, per, acc, np, NULL, NULL, NULL, NULL};
    pool_run(g->pool, (np + per - 1) / per, neon_task, &j);
    return 0;
}

void gemm_ctx_free(gemm_ctx *g) {
    release_q(g);
    pages_unmap(g->acc32, g->acc_cap * sizeof(int32_t));
    g->acc32 = NULL;
    g->acc_cap = 0;
}
