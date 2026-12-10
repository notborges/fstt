/* A phrase is stored with a space in front, as it appears after another word, and matched byte by byte against token
 * texts (a SentencePiece word marker reads as that space), so it is found whichever tokens the model spells it with.
 * For each byte offset of each phrase, the tables list the tokens whose text appears there. */
#include "boost.h"

#include <stdlib.h>
#include <string.h>

#define MAX_PHRASE 255 /* bytes */

typedef struct {
    char *text;
    int len;
    float boost;
    int at; /* this phrase's offset 0 in cand_at */
} phrase;

struct boost {
    phrase *ph;
    int n, cap, dirty;
    char *tbuf; /* token texts; special tokens are empty */
    int *toff, *tlen, *order; /* order: token ids sorted by text */
    int *cand_at, *cand;      /* tokens at (phrase, offset): cand[cand_at[i], cand_at[i + 1]) */
    float *bonus;
    int *touched;
};

static void free_tables(struct boost *b) {
    free(b->cand_at);
    free(b->cand);
    b->cand_at = b->cand = NULL;
}

void boost_free(fstt *m) {
    struct boost *b = m->boost;
    if (!b) return;
    fstt_vocab_clear(m);
    free_tables(b);
    free(b->ph);
    free(b->tbuf);
    free(b->toff);
    free(b->tlen);
    free(b->order);
    free(b->bonus);
    free(b->touched);
    free(b);
    m->boost = NULL;
}

void fstt_vocab_clear(fstt *m) {
    struct boost *b = m->boost;
    if (!b) return;
    for (int i = 0; i < b->n; i++) free(b->ph[i].text);
    b->n = m->boost_n = 0;
    b->dirty = 1;
    m->vocab_gen++;
}

static int add(struct boost *b, const char *text, int len, float boost) {
    if (b->n == b->cap) {
        const int cap = b->cap ? 2 * b->cap : 16;
        phrase *p = realloc(b->ph, sizeof *p * (size_t)cap);
        if (!p) return -1;
        b->ph = p;
        b->cap = cap;
    }
    char *t = malloc((size_t)len + 1);
    if (!t) return -1;
    memcpy(t, text, (size_t)len);
    t[len] = 0;
    b->ph[b->n++] = (phrase){t, len, boost, 0};
    return 0;
}

int fstt_vocab_add(fstt *m, const char *phrase_text, float boost) {
    if (!phrase_text) return -1;
    if (!m->boost && !(m->boost = calloc(1, sizeof *m->boost))) return -1;
    struct boost *b = m->boost;
    char t[MAX_PHRASE + 2];
    int len = 0;
    for (const char *s = phrase_text; *s; s++) {
        const int space = *s == ' ' || *s == '\t' || *s == '\n' || *s == '\r';
        if (space && (len == 0 || t[len - 1] == ' ')) continue;
        if (len == MAX_PHRASE + 1) return -1;
        t[len++] = space ? ' ' : *s;
    }
    if (len && t[len - 1] == ' ') len--;
    if (!len || len > MAX_PHRASE) return -1;
    memmove(t + 1, t, (size_t)len);
    t[0] = ' ';
    len++;
    if (boost <= 0) boost = FSTT_DEFAULT_BOOST;
    b->dirty = 1;
    m->vocab_gen++;
    int r = add(b, t, len, boost);
    const char c = t[1];
    if (!r && ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) {
        t[1] = c ^ 0x20; /* the other case, as at the start of a sentence */
        r = add(b, t, len, boost);
    }
    m->boost_n = b->n;
    return r;
}

static int cmp_text(const char *a, int la, const char *k, int lk) {
    const int c = memcmp(a, k, (size_t)(la < lk ? la : lk));
    return c ? c : la - lk;
}
static int cmp_tok(void *ctx, const void *x, const void *y) {
    const struct boost *b = ctx;
    const int a = *(const int *)x, c = *(const int *)y;
    return cmp_text(b->tbuf + b->toff[a], b->tlen[a], b->tbuf + b->toff[c], b->tlen[c]);
}

static int token_texts(fstt *m, struct boost *b) {
    const int V = m->V;
    size_t total = 0;
    for (int i = 0; i < V; i++) total += strlen(m->vocab[i]) + 1;
    b->tbuf = malloc(total);
    b->toff = malloc(sizeof(int) * (size_t)V);
    b->tlen = malloc(sizeof(int) * (size_t)V);
    b->order = malloc(sizeof(int) * (size_t)V);
    b->bonus = calloc((size_t)V, sizeof(float));
    b->touched = malloc(sizeof(int) * (size_t)V);
    if (!b->tbuf || !b->toff || !b->tlen || !b->order || !b->bonus || !b->touched) return -1;
    size_t w = 0;
    for (int i = 0; i < V; i++) {
        const uint16_t meta = m->tokmeta[i];
        b->toff[i] = (int)w;
        b->order[i] = i;
        if ((meta & 0xFF00) == 0x0100 && (meta & 0xFF)) b->tbuf[w++] = (char)(meta & 0xFF);
        else if (meta == 0)
            for (const char *p = m->vocab[i]; *p;) {
                if ((unsigned char)p[0] == 0xE2 && (unsigned char)p[1] == 0x96 && (unsigned char)p[2] == 0x81) {
                    b->tbuf[w++] = ' ';
                    p += 3;
                } else b->tbuf[w++] = *p++;
            }
        b->tlen[i] = (int)w - b->toff[i];
    }
    qsort_r(b->order, (size_t)V, sizeof(int), b, cmp_tok);
    return 0;
}

/* First index in order of a token whose text is >= key. */
static int lower_bound(const struct boost *b, int V, const char *k, int lk) {
    int lo = 0, hi = V;
    while (lo < hi) {
        const int mid = (lo + hi) / 2, t = b->order[mid];
        if (cmp_text(b->tbuf + b->toff[t], b->tlen[t], k, lk) < 0) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

int boost_prepare(fstt *m) {
    struct boost *b = m->boost;
    if (!b || !b->dirty) return 0;
    const int V = m->V;
    if (!b->tbuf && token_texts(m, b)) return -1;
    free_tables(b);
    int n_at = 0;
    for (int i = 0; i < b->n; i++) {
        b->ph[i].at = n_at;
        n_at += b->ph[i].len;
    }
    b->cand_at = malloc(sizeof(int) * ((size_t)n_at + 1));
    if (!b->cand_at) return -1;
    size_t n_cand = 0, cap = 0;
    for (int pass = 0; pass < 2; pass++) {
        n_cand = 0;
        for (int i = 0; i < b->n; i++) {
            const phrase *p = &b->ph[i];
            for (int o = 0; o < p->len; o++) {
                b->cand_at[p->at + o] = (int)n_cand;
                for (int k = 1; k <= p->len - o && k <= m->max_piece; k++) {
                    for (int j = lower_bound(b, V, p->text + o, k); j < V; j++) {
                        const int t = b->order[j];
                        if (cmp_text(b->tbuf + b->toff[t], b->tlen[t], p->text + o, k)) break;
                        if (pass) b->cand[n_cand] = t;
                        n_cand++;
                    }
                }
            }
        }
        b->cand_at[n_at] = (int)n_cand;
        if (!pass) {
            cap = n_cand ? n_cand : 1;
            if (!(b->cand = malloc(sizeof(int) * cap))) return -1;
        }
    }
    b->dirty = 0;
    return 0;
}

/* Give the tokens at offset o of phrase p its boost, keeping the largest per token; returns the new touched count. */
static int touch(struct boost *b, int nt, const phrase *p, int o) {
    const int *c = b->cand + b->cand_at[p->at + o], *e = b->cand + b->cand_at[p->at + o + 1];
    for (; c < e; c++) {
        if (b->bonus[*c] == 0.f) b->touched[nt++] = *c;
        if (p->boost > b->bonus[*c]) b->bonus[*c] = p->boost;
    }
    return nt;
}

int boost_pick(fstt *m, const boost_state *s, const float *logits, int plain) {
    struct boost *b = m->boost;
    int nt = 0, best = plain;
    for (int i = 0; i < b->n; i++) nt = touch(b, nt, &b->ph[i], 0);
    for (int i = 0; i < s->n; i++) nt = touch(b, nt, &b->ph[s->a[i].p], s->a[i].o);
    float top = logits[plain];
    for (int i = 0; i < nt; i++) {
        const int t = b->touched[i];
        const float v = logits[t] + b->bonus[t];
        if (v > top) {
            top = v;
            best = t;
        }
        b->bonus[t] = 0.f;
    }
    return best;
}

int boost_next(const fstt *m, boost_state *s, int tok) {
    const struct boost *b = m->boost;
    boost_state r = {0};
    int done = 0;
    const int L = tok >= 0 && tok < m->V ? b->tlen[tok] : 0;
    const char *t = L ? b->tbuf + b->toff[tok] : NULL;
    for (int i = 0; L && i < s->n + b->n; i++) {
        const int p = i < s->n ? s->a[i].p : i - s->n, o = i < s->n ? s->a[i].o : 0;
        const phrase *ph = &b->ph[p];
        if (o + L > ph->len || memcmp(ph->text + o, t, (size_t)L)) continue;
        if (o + L == ph->len) done = 1;
        else if (r.n < BOOST_ACTIVE) r.a[r.n++] = (boost_match){p, o + L};
    }
    *s = r;
    return done;
}
