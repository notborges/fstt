#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "stt.h"

int arena_reserve(fstt *m, size_t n_floats, carver *cv) {
    const size_t bytes = n_floats * sizeof(float);
    if (bytes > m->arena_cap) {
        free(m->arena);
        m->arena = malloc(bytes + 64);
        m->arena_cap = m->arena ? bytes : 0;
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

int transcribe_ids(fstt *m, const float *pcm, int n, const char *lang, int clean, const int *draft, int n_draft,
                   int *ids) {
    memset(&m->stats, 0, sizeof m->stats);
    if (!pcm || n < 0 || n > MAX_CLIP_SAMPLES) return -1;
    return m->co ? cohere_transcribe(m, pcm, n, lang, clean, draft, n_draft, ids) : parakeet_transcribe(m, pcm, n, ids);
}

int fstt_transcribe(fstt *m, const float *pcm, int n, const char *lang, int clean, char *out, size_t cap) {
    if (cap) out[0] = 0;
    int *ids = malloc(sizeof(int) * (size_t)m->max_tokens);
    if (!ids) return -1;
    const int ng = transcribe_ids(m, pcm, n, lang, clean, NULL, 0, ids);
    const int len = ng < 0 ? -1 : (int)detokenize(m, ids, ng, out, cap);
    free(ids);
    return len;
}
