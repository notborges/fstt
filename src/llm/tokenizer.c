/* Byte-level BPE with the Qwen2 pre-tokenizer. Input is assumed to be NFC. */
#include <stdlib.h>
#include <string.h>

#include "llm.h"

/* Pre-tokenizer classes: 'L' letter, 'N' number, 'S' whitespace, 'P' anything else. Exact for ASCII and Latin-1;
 * coarse ranges elsewhere, where unknown code points count as letters. */
static int ucls(uint32_t u) {
    if (u < 128) {
        if ((u | 32) >= 'a' && (u | 32) <= 'z') return 'L';
        if (u >= '0' && u <= '9') return 'N';
        if (u == ' ' || (u >= 9 && u <= 13)) return 'S';
        return 'P';
    }
    if (u < 0x100) {
        if (u == 0x85 || u == 0xA0) return 'S';
        if (u == 0xAA || u == 0xB5 || u == 0xBA || (u >= 0xC0 && u != 0xD7 && u != 0xF7)) return 'L';
        if (u == 0xB2 || u == 0xB3 || u == 0xB9 || (u >= 0xBC && u <= 0xBE)) return 'N';
        return 'P';
    }
    if (u == 0x1680 || (u >= 0x2000 && u <= 0x200A) || u == 0x2028 || u == 0x2029 || u == 0x202F || u == 0x205F || u == 0x3000) return 'S';
    if ((u >= 0x2010 && u <= 0x2BFF) || (u >= 0x3001 && u <= 0x303F) || (u >= 0xFE30 && u <= 0xFE4F) ||
        (u >= 0x1F000 && u <= 0x1FAFF) || (u >= 0xE000 && u <= 0xF8FF))
        return (u >= 0x2070 && u <= 0x2089 && u != 0x2071 && u != 0x207F) || (u >= 0x2150 && u <= 0x218B) ||
                       (u >= 0x2460 && u <= 0x249B) || (u >= 0x24EA && u <= 0x24FF) || (u >= 0x2776 && u <= 0x2793) ? 'N' : 'P';
    if (u >= 0xFF00 && u <= 0xFFEF) {
        if (u >= 0xFF10 && u <= 0xFF19) return 'N';
        if ((u >= 0xFF21 && u <= 0xFF3A) || (u >= 0xFF41 && u <= 0xFF5A) || u >= 0xFF66) return 'L';
        return 'P';
    }
    if ((u >= 0x0660 && u <= 0x0669) || (u >= 0x06F0 && u <= 0x06F9) || (u >= 0x0966 && u <= 0x096F)) return 'N';
    if (u >= 0x0300 && u <= 0x036F) return 'P'; /* combining marks (Mn) are not \p{L} */
    return 'L';
}
typedef struct { uint32_t u; int cls, len; } uchr;
static int utf8_dec(const uint8_t *s, int n, uchr *o) {
    int k = 1;
    uint32_t u = s[0];
    if (u >= 0xF0 && n >= 4) { u = (u & 7) << 18 | (s[1] & 63) << 12 | (s[2] & 63) << 6 | (s[3] & 63); k = 4; }
    else if (u >= 0xE0 && n >= 3) { u = (u & 15) << 12 | (s[1] & 63) << 6 | (s[2] & 63); k = 3; }
    else if (u >= 0xC0 && n >= 2) { u = (u & 31) << 6 | (s[1] & 63); k = 2; }
    o->u = u; o->len = k; o->cls = ucls(u);
    return k;
}
static int is_nl(uint32_t u) { return u == '\r' || u == '\n'; }
/* Length in code points of the pre-token starting at c[i]. The numbered cases follow the alternatives of the
 * Qwen2 pre-tokenizer regex. */
static int pretok(const uchr *c, int n, int i) {
    /* 1: contractions */
    if (c[i].u == '\'' && i + 1 < n) {
        const uint32_t a = c[i + 1].u | 32, b = i + 2 < n ? c[i + 2].u | 32 : 0;
        if (c[i + 1].u < 128 && (a == 's' || a == 't' || a == 'm' || a == 'd')) return 2;
        if (c[i + 1].u < 128 && c[i + 2].u < 128 && ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l'))) return 3;
    }
    /* 2: [^\r\n\p{L}\p{N}]?\p{L}+ */
    {
        int j = i;
        if (c[j].cls != 'L' && c[j].cls != 'N' && !is_nl(c[j].u) && j + 1 < n && c[j + 1].cls == 'L') j++;
        if (c[j].cls == 'L') {
            while (j < n && c[j].cls == 'L') j++;
            return j - i;
        }
    }
    /* 3: \p{N} */
    if (c[i].cls == 'N') return 1;
    /* 4: ' ?[^\s\p{L}\p{N}]+[\r\n]*' */
    {
        int j = i;
        if (c[j].u == ' ' && j + 1 < n && c[j + 1].cls == 'P') j++;
        if (c[j].cls == 'P') {
            while (j < n && c[j].cls == 'P') j++;
            while (j < n && is_nl(c[j].u)) j++;
            return j - i;
        }
    }
    int e = i;
    while (e < n && c[e].cls == 'S') e++;
    /* 5: \s*[\r\n]+ : up to the last newline of the run */
    for (int j = e - 1; j >= i; j--)
        if (is_nl(c[j].u)) return j + 1 - i;
    /* 6: \s+(?!\S) */
    if (e == n) return e - i;
    if (e - i >= 2) return e - i - 1;
    return 1; /* 7: \s+ */
}
static const merge *find_merge(const fstt_llm *l, int a, int b) {
    const uint64_t k = (uint64_t)(uint32_t)a << 32 | (uint32_t)b;
    int lo = 0, hi = l->c.n_merges;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (l->merges[mid].key < k) lo = mid + 1;
        else hi = mid;
    }
    return lo < l->c.n_merges && l->merges[lo].key == k ? &l->merges[lo] : NULL;
}

static int bpe(const fstt_llm *l, const uint8_t *s, int n, int *ids, int cap) {
    int sym[512], m = 0;
    if (n > 512) n = 512;
    for (int i = 0; i < n; i++) sym[m++] = l->byte_tok[s[i]];
    for (;;) {
        int best = -1, br = 0x7fffffff, bm = 0;
        for (int i = 0; i + 1 < m; i++) {
            const merge *e = find_merge(l, sym[i], sym[i + 1]);
            if (e && e->rank < br) { br = e->rank; best = i; bm = e->merged; }
        }
        if (best < 0) break;
        sym[best] = bm;
        memmove(sym + best + 1, sym + best + 2, (size_t)(m - best - 2) * sizeof(int));
        m--;
    }
    if (m > cap) m = cap;
    memcpy(ids, sym, (size_t)m * sizeof(int));
    return m;
}
int fstt_llm_tokenize(fstt_llm *l, const char *text, int *ids, int cap) {
    const uint8_t *s = (const uint8_t *)text;
    const int nb = (int)strlen(text);
    uchr *c = malloc(((size_t)nb + 1) * sizeof *c);
    if (!c) return -1;
    int n = 0;
    for (int i = 0; i < nb;) i += utf8_dec(s + i, nb - i, &c[n++]);
    int out = 0, b = 0;
    for (int i = 0; i < n && out < cap;) {
        const int k = pretok(c, n, i);
        int len = 0;
        for (int j = i; j < i + k; j++) len += c[j].len;
        out += bpe(l, s + b, len, ids + out, cap - out);
        b += len;
        i += k;
    }
    free(c);
    return out;
}
size_t fstt_llm_detok(const fstt_llm *l, const int *ids, int n, char *out, size_t cap) {
    size_t w = 0;
    if (!cap) return 0;
    for (int i = 0; i < n; i++) {
        const int t = ids[i];
        if (t < 0 || t >= l->c.V || l->tok_special[t]) continue;
        const size_t len = l->tok_off[t + 1] - l->tok_off[t];
        if (w + len >= cap) break;
        memcpy(out + w, l->tok_bytes + l->tok_off[t], len);
        w += len;
    }
    out[w] = 0;
    return w;
}
