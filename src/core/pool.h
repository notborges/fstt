/* Persistent worker pool. Workers spin briefly after a job, then sleep on a condition variable,
 * so an idle engine uses no CPU. */
#ifndef FSTT_POOL_H
#define FSTT_POOL_H

typedef void (*pool_fn)(void *ctx, int task, int thread);
typedef struct pool pool;

pool *pool_new(int nthreads); /* counts the calling thread: 1 means no workers */
void pool_free(pool *p);
int pool_size(const pool *p);     /* threads taking work, counting the caller */
int pool_capacity(const pool *p); /* threads created */
/* Let only the first n threads (counting the caller) take work; the rest sleep. n is clamped to the capacity. */
void pool_set_active(pool *p, int n);
/* Run fn(ctx, task, thread) for every task in [0, n_tasks) and return when all are done. */
void pool_run(pool *p, int n_tasks, pool_fn fn, void *ctx);

#endif
