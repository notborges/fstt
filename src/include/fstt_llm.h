/* fstt_llm: on-device transcript cleanup with S1-mini by Superwhisper, a Qwen3-architecture model.
 *
 *     char err[256], out[4096];
 *     fstt_llm *l = fstt_llm_load("models/s1-mini.q8.fstt", err, sizeof err);
 *     fstt_llm_set_threads(l, 8);
 *     fstt_llm_clean(l, "so um i need to send the report by friday", NULL, out, sizeof out);
 *     fstt_llm_free(l);
 *
 * Decoding is greedy. Output tokens are drafted from the transcript and verified in batches; the result is identical
 * to decoding one token at a time. A handle is not thread-safe. */
#ifndef FSTT_LLM_H
#define FSTT_LLM_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct fstt_llm fstt_llm;

fstt_llm *fstt_llm_load(const char *path, char *err, size_t errcap);
void fstt_llm_free(fstt_llm *l);
void fstt_llm_set_threads(fstt_llm *l, int n);
int fstt_llm_set_sme(fstt_llm *l, int on);
/* Longest draft per decoder pass. 0 decodes one token per pass. Default 8. */
void fstt_llm_set_draft(fstt_llm *l, int k);

/* Clean a raw transcript. control is the S1-mini control line, for example
 * "[Styling: semi-formal] [Structure: prose] [Context: general]", which NULL selects.
 * Returns the output length in bytes, or -1. */
int fstt_llm_clean(fstt_llm *l, const char *transcript, const char *control, char *out, size_t cap);

/* Compute the system prompt and control line ahead of time (about 70 tokens), so the first fstt_llm_clean with
 * that control line only processes the transcript. Optional. Returns 0 on success. */
int fstt_llm_prepare(fstt_llm *l, const char *control);

/* UTF-8 text to token ids, without special tokens, and back. */
int fstt_llm_tokenize(fstt_llm *l, const char *text, int *ids, int cap);
size_t fstt_llm_detok(const fstt_llm *l, const int *ids, int n, char *out, size_t cap);

typedef struct {
    double tok_ms, prefill_ms, decode_ms, total_ms;
    int n_prompt;  /* prompt tokens */
    int n_reused;  /* prompt tokens reused from the previous call's cache */
    int n_out;     /* generated tokens, including the end token */
    int n_forward; /* decoder passes after the prefill */
    int n_drafted, n_accepted;
} fstt_llm_stats;

/* Statistics of the last fstt_llm_clean call. */
const fstt_llm_stats *fstt_llm_last_stats(const fstt_llm *l);
const char *fstt_llm_info(const fstt_llm *l);

#ifdef __cplusplus
}
#endif
#endif
