#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "boost.h"
#include "pages.h"
#include "stt.h"

int arena_reserve(fstt *m, size_t n_floats, carver *cv) {
    const size_t bytes = n_floats * sizeof(float);
    if (bytes > m->arena_cap) {
        pages_unmap(m->arena, m->arena_cap);
        const size_t cap = bytes + bytes / 4; /* room for a stream to grow a while before mapping again */
        m->arena = pages_map(cap);
        m->arena_cap = m->arena ? cap : 0;
        if (!m->arena) return -1;
    }
    m->stats.arena_bytes = bytes;
    cv->p = (uint8_t *)(((uintptr_t)m->arena + 63) & ~(uintptr_t)63);
    return 0;
}

/* SentencePiece pieces mark a word start with U+2581; meta 0xFFFF marks a control token and 0x01XX a raw byte. */
size_t detokenize(const fstt *m, const int *toks, int n, char *out, size_t cap) {
    size_t w = 0;
    if (!cap) return 0;
    for (int i = 0; i < n; i++) {
        const int id = toks[i];
        if (id < 0 || id >= m->V) continue;
        const uint16_t meta = m->tokmeta[id];
        if (meta == 0xFFFF) continue;
        if ((meta & 0xFF00) == 0x0100) {
            if (w + 1 < cap) out[w++] = (char)(meta & 0xFF);
            continue;
        }
        for (const char *p = m->vocab[id]; *p && w + 1 < cap;) {
            if ((unsigned char)p[0] == 0xE2 && (unsigned char)p[1] == 0x96 && (unsigned char)p[2] == 0x81) {
                out[w++] = ' ';
                p += 3;
            } else out[w++] = *p++;
        }
    }
    size_t lead = 0;
    while (lead < w && out[lead] == ' ') lead++;
    memmove(out, out + lead, w - lead);
    w -= lead;
    while (w > 0 && out[w - 1] == ' ') w--;
    out[w] = 0;
    return w;
}

#define SILENCE 1e-3f /* peak amplitude below -60 dBFS: nothing to transcribe */
#define SPLITS 2        /* times a looping piece is halved again */
#define MIN_SPLIT (2 * FSTT_SAMPLE_RATE)

int piece_init(fstt *m, piece *p) {
    memset(p, 0, sizeof *p);
    p->cap = (1 << SPLITS) * m->max_tokens;
    p->ids = malloc(sizeof(int) * (size_t)p->cap);
    p->text = malloc((size_t)p->cap * (size_t)(m->max_piece + 1) + 1);
    if (p->ids && p->text) return 0;
    piece_free(p);
    return -1;
}

void piece_free(piece *p) {
    free(p->ids);
    free(p->text);
    p->ids = NULL;
    p->text = NULL;
}

static void add_stats(fstt_stats *t, const fstt_stats *s) {
    t->mel_ms += s->mel_ms;
    t->sub_ms += s->sub_ms;
    t->enc_ms += s->enc_ms;
    t->xkv_ms += s->xkv_ms;
    t->dec_ms += s->dec_ms;
    t->total_ms += s->total_ms;
    t->n_frames += s->n_frames;
    if (s->arena_bytes > t->arena_bytes) t->arena_bytes = s->arena_bytes;
}

/* Append the ids of pcm[0, n) to p->ids. */
static int run(fstt *m, piece *p, const float *pcm, int n, const char *lang, int clean, const int *draft, int n_draft,
               int splits) {
    float peak = 0.f;
    for (int i = 0; i < n; i++) peak = fmaxf(peak, fabsf(pcm[i]));
    if (peak < SILENCE) return 0;
    memset(&m->stats, 0, sizeof m->stats);
    m->looped = 0;
    int *ids = p->ids + p->n_ids;
    const int ng = m->co ? cohere_transcribe(m, pcm, n, lang, clean, draft, n_draft, ids)
                         : parakeet_transcribe(m, pcm, n, ids);
    if (ng < 0) return -1;
    add_stats(&p->sum, &m->stats);
    if (m->looped && splits && n >= MIN_SPLIT) {
        const int c = middle_cut(pcm, n);
        return run(m, p, pcm, c, lang, clean, NULL, 0, splits - 1) ||
               run(m, p, pcm + c, n - c, lang, clean, NULL, 0, splits - 1) ? -1 : 0;
    }
    p->n_ids += ng;
    p->sum.n_tokens += ng;
    return 0;
}

int piece_run(fstt *m, piece *p, const float *pcm, int n, const char *lang, int clean, const int *draft, int n_draft) {
    if (boost_prepare(m)) return -1;
    p->n_ids = 0;
    if (run(m, p, pcm, n, lang, clean, draft, n_draft, SPLITS)) return -1;
    detokenize(m, p->ids, p->n_ids, p->text, (size_t)p->cap * (size_t)(m->max_piece + 1) + 1);
    m->stats = p->sum;
    return 0;
}

int fstt_transcribe(fstt *m, const float *pcm, int n, const char *lang, int clean, char *out, size_t cap) {
    if (cap) out[0] = 0;
    if (!pcm || n < 0) return -1;
    piece p;
    if (piece_init(m, &p)) return -1;
    size_t len = 0;
    int at = 0;
    while (at < n) {
        const int c = next_cut(pcm + at, n - at);
        if (piece_run(m, &p, pcm + at, c, lang, clean, NULL, 0)) break;
        len = text_join(out, cap, len, p.text);
        at += c;
    }
    m->stats = p.sum;
    piece_free(&p);
    return at < n ? -1 : (int)len;
}
