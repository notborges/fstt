#pragma clang fp contract(off)
#include "ops.h"

#include "simd.h"

typedef struct { pool_fn fn; void *ctx; int per, M; } chunkjob;
static void chunk_task(void *a, int t, int th) {
    const chunkjob *j = a;
    const int r1 = (t + 1) * j->per < j->M ? (t + 1) * j->per : j->M;
    for (int r = t * j->per; r < r1; r++) j->fn(j->ctx, r, th);
}

void par_rows(pool *p, int M, pool_fn fn, void *ctx) {
    const int nt = pool_size(p);
    if (nt == 1 || M < 8) {
        for (int r = 0; r < M; r++) fn(ctx, r, 0);
        return;
    }
    chunkjob j = {fn, ctx, (M + nt * 2 - 1) / (nt * 2), M};
    pool_run(p, (M + j.per - 1) / j.per, chunk_task, &j);
}

typedef struct { const float *x, *g; float *o; int D; float eps; } rmsjob;
static void rms_task(void *a, int r, int th) {
    (void)th;
    const rmsjob *j = a;
    rmsnorm(j->x + (long)r * j->D, j->D, j->g, j->eps, j->o + (long)r * j->D);
}

void rmsnorm_rows(pool *p, const float *x, int M, int D, const float *g, float eps, float *o) {
    rmsjob j = {x, g, o, D, eps};
    par_rows(p, M, rms_task, &j);
}

typedef struct { const float *x, *g, *b; float *o; int D; float eps; } lnjob;
static void ln_task(void *a, int r, int th) {
    (void)th;
    const lnjob *j = a;
    layernorm(j->x + (long)r * j->D, j->D, j->g, j->b, j->eps, j->o + (long)r * j->D);
}

void layernorm_rows(pool *p, const float *x, int M, int D, const float *g, const float *b, float eps, float *o) {
    lnjob j = {x, g, b, o, D, eps};
    par_rows(p, M, ln_task, &j);
}

typedef struct { float *x; int D; } silujob;
static void silu_task(void *a, int r, int th) {
    (void)th;
    const silujob *j = a;
    silu_vec(j->x + (long)r * j->D, j->D);
}

void silu_rows(pool *p, float *x, int M, int D) {
    silujob j = {x, D};
    par_rows(p, M, silu_task, &j);
}

typedef struct { const float *g; float *o; int ff; } swjob;
static void swiglu_task(void *a, int r, int th) {
    (void)th;
    const swjob *j = a;
    const float *g = j->g + (long)r * 2 * j->ff;
    swiglu_vec(g, g + j->ff, j->o + (long)r * j->ff, j->ff);
}

void swiglu_rows(pool *p, const float *g, int M, int ff, float *o) {
    swjob j = {g, o, ff};
    par_rows(p, M, swiglu_task, &j);
}
