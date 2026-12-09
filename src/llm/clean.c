/* S1-mini prompt, greedy generation with drafted tokens, and the public cleanup calls. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ops.h"
#include "llm.h"

#define DEFAULT_CONTROL "[Styling: semi-formal] [Structure: prose] [Context: general]"
#define MAX_TRANSCRIPT 8000

static const char *SYSTEM_PROMPT =
    "You are a text normalizer for speech-to-text transcripts. The input begins with a control line specifying the "
    "styling, structure, and context settings; clean the transcript to match those settings and output only the "
    "cleaned text.";

/* Chat-template prompt. With prefix_only, stops after the control line: that part is the same on every call with
 * the same control line. The newline after it is left out because it tokenizes together with the transcript.
 * *t0 and *t1 receive the token range of the user message. */
static int build_prompt(fstt_llm *l, const char *transcript, const char *control, int prefix_only, int *ids, int cap,
                        int *t0, int *t1) {
    const fstt_llm_cfg_t *c = &l->c;
    if (!control) control = DEFAULT_CONTROL;
    const size_t bcap = strlen(transcript) + strlen(control) + strlen(SYSTEM_PROMPT) + 64;
    char *buf = malloc(bcap);
    if (!buf) return -1;
    int n = 0;
    ids[n++] = c->im_start;
    snprintf(buf, bcap, "system\n%s", SYSTEM_PROMPT);
    n += fstt_llm_tokenize(l, buf, ids + n, cap - n);
    ids[n++] = c->im_end;
    n += fstt_llm_tokenize(l, "\n", ids + n, cap - n);
    ids[n++] = c->im_start;
    snprintf(buf, bcap, prefix_only ? "user\n%s" : "user\n%s\n%s", control, transcript);
    *t0 = n;
    n += fstt_llm_tokenize(l, buf, ids + n, cap - n);
    *t1 = n;
    if (!prefix_only) {
        ids[n++] = c->im_end;
        n += fstt_llm_tokenize(l, "\n", ids + n, cap - n);
        ids[n++] = c->im_start;
        n += fstt_llm_tokenize(l, "assistant\n", ids + n, cap - n);
        ids[n++] = c->think;
        n += fstt_llm_tokenize(l, "\n\n", ids + n, cap - n);
        ids[n++] = c->think_end;
        n += fstt_llm_tokenize(l, "\n\n", ids + n, cap - n);
    }
    free(buf);
    return n;
}

/* Bring the KV cache to ids[0, n), reusing the prefix it shares with the cached tokens. With next set, the last
 * token is always recomputed and *next receives the token that follows. Returns the number of reused tokens. */
static int prefill(fstt_llm *l, const int *ids, int n, int *next) {
    const int keep = next ? n - 1 : n;
    int p = 0;
    while (p < l->kv_n && p < keep && l->kv_ids[p] == ids[p]) p++;
    const int reused = p;
    while (p < n) {
        const int m = n - p < CHUNK ? n - p : CHUNK;
        forward(l, ids + p, m, p);
        memcpy(l->kv_ids + p, ids + p, (size_t)m * sizeof(int));
        p += m;
        l->kv_n = p;
        if (p == n && next && head(l, m - 1, 1, next)) return -1;
    }
    return reused;
}

static int is_end(const fstt_llm *l, int t) { return t == l->c.im_end || t == l->c.endoftext; }

/* Each pass feeds the pending token plus a draft and keeps the longest drafted prefix the model agrees with, so the
 * output is exactly greedy decoding. The draft length shrinks after a miss and doubles while drafts are accepted. */
static int generate(fstt_llm *l, const int *prompt, int n, drafter *df, int *out, int cap) {
    const double t0 = now_ms();
    if (n < 1 || n + cap + MAX_DRAFT + 1 > MAX_T) return -1;
    if (ensure_rows(l, CHUNK, n + cap + MAX_DRAFT + 1)) return -1;
    int next;
    const int reused = prefill(l, prompt, n, &next);
    if (reused < 0) return -1;
    l->stats.n_prompt = n;
    l->stats.n_reused = reused;
    const double t1 = now_ms();
    l->stats.prefill_ms = t1 - t0;

    int no = 0, pos = n, seq[MAX_DRAFT + 1], pred[MAX_DRAFT + 1];
    int kk = l->draft_k < 4 ? l->draft_k : 4;
    while (no < cap) {
        out[no++] = next;
        if (is_end(l, next) || no == cap) break;
        const int k = kk ? drafter_next(df, out, no, seq + 1, kk < cap - no ? kk : cap - no) : 0;
        seq[0] = next;
        forward(l, seq, k + 1, pos);
        l->stats.n_forward++;
        if (head(l, 0, k + 1, pred)) return -1;
        int a = 0;
        while (a < k && pred[a] == seq[a + 1]) a++;
        memcpy(l->kv_ids + pos, seq, (size_t)(a + 1) * sizeof(int));
        pos += a + 1;
        l->kv_n = pos;
        l->stats.n_drafted += k;
        l->stats.n_accepted += a;
        if (k) kk = a == k ? kk * 2 : a + 2;
        if (kk > l->draft_k) kk = l->draft_k;
        int stop = 0;
        for (int i = 0; i < a && no < cap && !stop; i++) {
            out[no++] = seq[i + 1];
            stop = is_end(l, seq[i + 1]);
        }
        if (stop) break;
        next = pred[a];
    }
    l->stats.decode_ms = now_ms() - t1;
    l->stats.n_out = no;
    return no;
}

int fstt_llm_prepare(fstt_llm *l, const char *control) {
    int ids[1024], t0, t1;
    const int n = build_prompt(l, "", control, 1, ids, 1024, &t0, &t1);
    if (n < 0 || ensure_rows(l, CHUNK, n + 1)) return -1;
    return prefill(l, ids, n, NULL) < 0 ? -1 : 0;
}

int fstt_llm_clean(fstt_llm *l, const char *transcript, const char *control, char *out, size_t cap) {
    const double t0 = now_ms();
    memset(&l->stats, 0, sizeof l->stats);
    if (cap) out[0] = 0;
    if (!transcript || strlen(transcript) > MAX_TRANSCRIPT) return -1;
    int *ids = malloc(MAX_T * sizeof(int)), *gen = malloc(MAX_T * sizeof(int)), u0, u1, r = -1;
    drafter *df = drafter_new(l, transcript);
    const int n = ids && gen ? build_prompt(l, transcript, control, 0, ids, MAX_T / 2, &u0, &u1) : -1;
    const double t1 = now_ms();
    if (n > 0 && df) {
        int max_out = (u1 - u0) * 2 + 32;
        if (n + max_out + MAX_DRAFT + 1 > MAX_T) max_out = MAX_T - n - MAX_DRAFT - 1;
        const int no = generate(l, ids, n, df, gen, max_out);
        if (no >= 0) r = (int)fstt_llm_detok(l, gen, no, out, cap);
    }
    drafter_free(df);
    free(ids);
    free(gen);
    l->stats.tok_ms = t1 - t0;
    l->stats.total_ms = now_ms() - t0;
    return r;
}
