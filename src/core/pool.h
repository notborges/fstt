/* Persistent worker pool. Workers spin briefly after a job, then sleep on a condition variable,
 * so an idle engine uses no CPU. */
#ifndef FSTT_POOL_H
#define FSTT_POOL_H

typedef void (*pool_fn)(void *ctx, int task, int thread);
typedef struct pool pool;

pool *pool_new(int nthreads); /* counts the calling thread: 1 means no workers */
void pool_free(pool *p);
int pool_size(const pool *p);
/* Run fn(ctx, task, thread) for every task in [0, n_tasks) and return when all are done. */
void pool_run(pool *p, int n_tasks, pool_fn fn, void *ctx);

#endif
