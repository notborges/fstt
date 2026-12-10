/* A stream holds the audio not yet transcribed for good and the text of the pieces before it. Once more audio waits
 * than one model call takes, a transcription cuts off a piece exactly where fstt_transcribe would, and keeps its text. */
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "stt.h"

struct fstt_stream {
    fstt *m;
    char lang[8];
    int clean;
    float *pcm; /* audio after the last cut */
    int n, cap;
    char *done; /* text before the last cut */
    size_t done_len, done_cap;
    piece p;
    int *draft, n_draft;
    int fresh;           /* p.text is the text of all of pcm[0, n) */
    int vocab_gen;       /* of the handle when p.text was made */
    int preview_threads; /* 0: half of the handle's threads */
};

fstt_stream *fstt_stream_start(fstt *m, const char *lang, int clean) {
    fstt_stream *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->m = m;
    s->clean = clean;
    if (lang) snprintf(s->lang, sizeof s->lang, "%s", lang);
    s->draft = malloc(sizeof(int) * (size_t)m->max_tokens);
    s->done = calloc(1, 1);
    s->done_cap = 1;
    if (piece_init(m, &s->p) || !s->draft || !s->done) {
        fstt_stream_free(s);
        return NULL;
    }
    return s;
}

int fstt_stream_feed(fstt_stream *s, const float *pcm, int n) {
    if (n < 0 || n > INT_MAX / 2 - s->n) return -1;
    if (s->n + n > s->cap) {
        int cap = s->cap ? s->cap : 10 * FSTT_SAMPLE_RATE;
        while (cap < s->n + n) cap *= 2;
        float *p = realloc(s->pcm, sizeof(float) * (size_t)cap);
        if (!p) return -1;
        s->pcm = p;
        s->cap = cap;
    }
    memcpy(s->pcm + s->n, pcm, sizeof(float) * (size_t)n);
    s->n += n;
    if (n) s->fresh = 0;
    return 0;
}

/* Transcribe pcm[0, n) with the last result as the draft, then make this result the next draft. */
static int run(fstt_stream *s, int n) {
    if (piece_run(s->m, &s->p, s->pcm, n, s->lang[0] ? s->lang : NULL, s->clean, s->draft, s->n_draft)) return -1;
    memcpy(s->draft, s->p.ids, sizeof(int) * (size_t)s->p.n_ids);
    s->n_draft = s->p.n_ids;
    return 0;
}

static int transcribe(fstt_stream *s, char *out, size_t cap) {
    if (cap) out[0] = 0;
    if (s->fresh && s->vocab_gen == s->m->vocab_gen) {
        memset(&s->m->stats, 0, sizeof s->m->stats);
        const size_t len = text_join(out, cap, 0, s->done);
        return (int)text_join(out, cap, len, s->p.text);
    }
    memset(&s->p.sum, 0, sizeof s->p.sum);
    while (s->n > MAX_CLIP_SAMPLES) {
        const int c = next_cut(s->pcm, s->n);
        if (run(s, c)) return -1;
        const size_t need = s->done_len + strlen(s->p.text) + 2;
        if (need > s->done_cap) {
            char *d = realloc(s->done, need * 2);
            if (!d) return -1;
            s->done = d;
            s->done_cap = need * 2;
        }
        s->done_len = text_join(s->done, s->done_cap, s->done_len, s->p.text);
        memmove(s->pcm, s->pcm + c, sizeof(float) * (size_t)(s->n - c));
        s->n -= c;
    }
    if (run(s, s->n)) return -1;
    s->fresh = 1;
    s->vocab_gen = s->m->vocab_gen;
    s->m->stats = s->p.sum;
    const size_t len = text_join(out, cap, 0, s->done);
    return (int)text_join(out, cap, len, s->p.text);
}

int fstt_stream_transcribe(fstt_stream *s, char *out, size_t cap) { return transcribe(s, out, cap); }

int fstt_stream_preview(fstt_stream *s, char *out, size_t cap) {
    fstt *m = s->m;
    const int n = s->preview_threads ? s->preview_threads : (m->threads + 1) / 2;
    use_threads(m, n < m->threads ? n : m->threads);
    const int r = transcribe(s, out, cap);
    use_threads(m, m->threads);
    return r;
}

void fstt_stream_set_preview_threads(fstt_stream *s, int n) { s->preview_threads = n < 0 ? 0 : n; }

void fstt_stream_free(fstt_stream *s) {
    if (!s) return;
    piece_free(&s->p);
    free(s->pcm);
    free(s->done);
    free(s->draft);
    free(s);
}
