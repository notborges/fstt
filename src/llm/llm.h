/* Qwen3-architecture decoder for transcript cleanup. Weight GEMMs run W8A8; everything else is float32 except the
 * float16 KV cache. The cache survives between calls, and any token prefix shared with the previous call is
 * reused. */
#ifndef FSTT_LLM_INTERNAL_H
#define FSTT_LLM_INTERNAL_H
#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

#include "fstt_llm.h"
#include "format.h"
#include "gemm.h"
#include "model_file.h"
#include "pool.h"

#define MAX_T 4096   /* context positions */
#define CHUNK 128    /* prefill rows per pass */
#define MAX_DRAFT 32

typedef struct {
    const float *ln1, *qn, *kn, *ln2;
    mat qkv, o, gu, dn;
} layer;

typedef struct { uint64_t key; int32_t rank, merged; } merge;

typedef __fp16 kvt;

struct fstt_llm {
    model_file f;
    fstt_llm_cfg_t c;
    layer *ly;
    const float *fln;
    mat emb;

    const uint32_t *tok_off;
    const uint8_t *tok_bytes, *tok_special;
    const merge *merges; /* sorted by key, read in place */
    int byte_tok[256];

    pool *pool;
    int nthreads, sme, draft_k;
    gemm_ctx g;
    kvt *K, *V;          /* [L][MAX_T][Hkv][dk]: a position's heads are adjacent, so few pages are touched */
    int *kv_ids, kv_n;   /* tokens whose K/V are valid at positions [0, kv_n) */
    float *cs, *sn;      /* RoPE tables [MAX_T][dk/2], filled up to rope_n */
    int rope_n;
    float *x, *h, *qkv, *att, *gbuf, *mid, *logits;
    int buf_rows, logit_rows;
    float *scr;          /* attention scores, scr_stride floats per thread */
    size_t scr_stride;
    fstt_llm_stats stats;
    char info[192];
};

size_t attention_scratch(const fstt_llm_cfg_t *c);
/* Q/K norm, RoPE, KV cache write and causal attention for M rows at pos0 in layer li: l->qkv -> l->att. */
void attention(fstt_llm *l, int li, int pos0, int M);

int ensure_rows(fstt_llm *l, int M, int positions);
/* Run M tokens at positions pos0 .. through every layer; hidden states land in l->x. */
void forward(fstt_llm *l, const int *toks, int M, int pos0);
/* Greedy next token after each hidden row [r0, r0 + n). */
int head(fstt_llm *l, int r0, int n, int *out);

typedef struct drafter drafter;
drafter *drafter_new(fstt_llm *l, const char *transcript);
void drafter_free(drafter *d);
/* Propose up to k tokens that follow the n output tokens so far. */
int drafter_next(drafter *d, const int *out, int n, int *draft, int k);

#endif
