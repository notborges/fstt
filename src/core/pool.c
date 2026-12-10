/* Worker pool without per-job barriers. A job is published as a generation in the high 32 bits of `next`;
 * workers claim task indices with CAS on the same word, so a claim always belongs to the generation it read.
 * Only the tasks have to finish, not every worker, so a descheduled thread never stalls a job.
 * Job parameters live in a 2-slot ring indexed by generation parity: slot g&1 is rewritten only by job g+2,
 * which cannot start before every task of g+1 (and therefore of g) has finished. */
#include "pool.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>

#define SPIN_NS 300000 /* spin 0.3 ms after the last job, then sleep */

typedef struct {
    pool_fn fn;
    void *ctx;
    int n_tasks;
} job;

struct pool {
    int n;
    _Atomic int active; /* workers with tid >= active sleep until it is raised */
    pthread_t *th;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    _Atomic uint64_t next; /* gen << 32 | next task index */
    _Atomic int done;
    _Atomic int sleepers;
    _Atomic int quit;
    uint32_t gen;
    job jobs[2];
};

static inline unsigned long long now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

/* Claim and run tasks of the current generation. Returns 1 if it ran anything. */
static int try_work(pool *p, int tid) {
    int ran = 0;
    uint64_t v = atomic_load_explicit(&p->next, memory_order_acquire);
    for (;;) {
        const uint32_t g = (uint32_t)(v >> 32), idx = (uint32_t)v;
        const job *j = &p->jobs[g & 1];
        const int n = j->n_tasks;
        pool_fn fn = j->fn;
        void *ctx = j->ctx;
        if (g == 0 || (int)idx >= n) return ran;
        if (atomic_compare_exchange_weak_explicit(&p->next, &v, v + 1, memory_order_acq_rel, memory_order_acquire)) {
            fn(ctx, (int)idx, tid);
            atomic_fetch_add_explicit(&p->done, 1, memory_order_release);
            ran = 1;
            v = atomic_load_explicit(&p->next, memory_order_acquire);
        }
    }
}

typedef struct { pool *p; int tid; } warg;

static void *worker(void *a) {
    pool *p = ((warg *)a)->p;
    const int tid = ((warg *)a)->tid;
    free(a);
    unsigned long long last = now_ns();
    while (!atomic_load_explicit(&p->quit, memory_order_relaxed)) {
        if (tid >= atomic_load_explicit(&p->active, memory_order_relaxed)) {
            pthread_mutex_lock(&p->mu);
            while (tid >= atomic_load(&p->active) && !atomic_load(&p->quit)) pthread_cond_wait(&p->cv, &p->mu);
            pthread_mutex_unlock(&p->mu);
            last = now_ns();
            continue;
        }
        if (try_work(p, tid)) { last = now_ns(); continue; }
        if (now_ns() - last < SPIN_NS) continue;
        const uint64_t seen = atomic_load(&p->next) >> 32;
        pthread_mutex_lock(&p->mu);
        atomic_fetch_add(&p->sleepers, 1);
        while ((atomic_load(&p->next) >> 32) == seen && !atomic_load(&p->quit)) pthread_cond_wait(&p->cv, &p->mu);
        atomic_fetch_sub(&p->sleepers, 1);
        pthread_mutex_unlock(&p->mu);
        last = now_ns();
    }
    return NULL;
}

pool *pool_new(int n) {
    if (n < 1) n = 1;
    pool *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->n = n;
    p->active = n;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv, NULL);
    if (n > 1) {
        p->th = calloc((size_t)n - 1, sizeof *p->th);
        pthread_attr_t at;
        pthread_attr_init(&at);
        pthread_attr_set_qos_class_np(&at, QOS_CLASS_USER_INTERACTIVE, 0);
        for (int i = 1; i < n; i++) {
            warg *a = malloc(sizeof *a);
            a->p = p;
            a->tid = i;
            pthread_create(&p->th[i - 1], &at, worker, a);
        }
        pthread_attr_destroy(&at);
    }
    return p;
}

void pool_free(pool *p) {
    if (!p) return;
    atomic_store(&p->quit, 1);
    pthread_mutex_lock(&p->mu);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i + 1 < p->n; i++) pthread_join(p->th[i], NULL);
    free(p->th);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv);
    free(p);
}

int pool_size(const pool *p) { return p ? p->active : 1; }
int pool_capacity(const pool *p) { return p ? p->n : 1; }

void pool_set_active(pool *p, int n) {
    if (!p) return;
    n = n < 1 ? 1 : n > p->n ? p->n : n;
    pthread_mutex_lock(&p->mu);
    atomic_store(&p->active, n);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
}

void pool_run(pool *p, int n_tasks, pool_fn fn, void *ctx) {
    if (n_tasks <= 0) return;
    if (!p || p->active == 1 || n_tasks == 1) {
        for (int t = 0; t < n_tasks; t++) fn(ctx, t, 0);
        return;
    }
    const uint32_t g = ++p->gen ? p->gen : ++p->gen; /* generation 0 means "no job" */
    p->jobs[g & 1] = (job){fn, ctx, n_tasks};
    atomic_store_explicit(&p->done, 0, memory_order_relaxed);
    atomic_store_explicit(&p->next, (uint64_t)g << 32, memory_order_release);
    if (atomic_load(&p->sleepers)) {
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->mu);
    }
    try_work(p, 0);
    while (atomic_load_explicit(&p->done, memory_order_acquire) < n_tasks) { /* spin: tasks are short */ }
}
