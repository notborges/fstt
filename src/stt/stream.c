#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "stt.h"

struct fstt_stream {
    fstt *m;
    char lang[8];
    int clean;
    float *pcm;
    int n, cap;
    int *ids, *draft, n_draft;
};

fstt_stream *fstt_stream_start(fstt *m, const char *lang, int clean) {
    fstt_stream *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->m = m;
    s->clean = clean;
    if (lang) snprintf(s->lang, sizeof s->lang, "%s", lang);
    s->ids = malloc(sizeof(int) * (size_t)m->max_tokens);
    s->draft = malloc(sizeof(int) * (size_t)m->max_tokens);
    if (!s->ids || !s->draft) {
        fstt_stream_free(s);
        return NULL;
    }
    return s;
}

int fstt_stream_feed(fstt_stream *s, const float *pcm, int n) {
    if (n < 0 || n > MAX_CLIP_SAMPLES - s->n) return -1;
    if (s->n + n > s->cap) {
        int cap = s->cap ? s->cap : 10 * FSTT_SAMPLE_RATE;
        while (cap < s->n + n) cap *= 2;
        if (cap > MAX_CLIP_SAMPLES) cap = MAX_CLIP_SAMPLES;
        float *p = realloc(s->pcm, sizeof(float) * (size_t)cap);
        if (!p) return -1;
        s->pcm = p;
        s->cap = cap;
    }
    memcpy(s->pcm + s->n, pcm, sizeof(float) * (size_t)n);
    s->n += n;
    return 0;
}

int fstt_stream_transcribe(fstt_stream *s, char *out, size_t cap) {
    if (cap) out[0] = 0;
    static const float none = 0.f;
    const int ng = transcribe_ids(s->m, s->pcm ? s->pcm : &none, s->n, s->lang[0] ? s->lang : NULL, s->clean, s->draft,
                                  s->n_draft, s->ids);
    if (ng < 0) return -1;
    memcpy(s->draft, s->ids, sizeof(int) * (size_t)ng);
    s->n_draft = ng;
    return (int)detokenize(s->m, s->ids, ng, out, cap);
}

void fstt_stream_free(fstt_stream *s) {
    if (!s) return;
    free(s->pcm);
    free(s->ids);
    free(s->draft);
    free(s);
}
