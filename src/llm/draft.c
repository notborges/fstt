/* Draft tokens for speculative decoding, copied from the transcript.
 *
 * The cleaned text is mostly the transcript itself. The drafter tracks which transcript word the output has reached
 * and proposes the following words with the edits the model usually makes: fillers and doubled words dropped,
 * capitals after a sentence end, contractions restored, spoken numbers as digits, and a final period. The model
 * verifies every drafted token, so a wrong guess costs compute, never a different output. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llm.h"

#define TEXT_CAP 16384

struct drafter {
    fstt_llm *l;
    char *buf;       /* transcript copy, words NUL-separated */
    char **w, **wn;  /* raw and normalized words (lowercase letters and digits) */
    int nw, p, seen, tl, aligned, matched_at;
    char text[TEXT_CAP]; /* output so far */
};

static void normw(const char *s, char *o, int cap) {
    int n = 0;
    for (; *s && n < cap - 1; s++) {
        const unsigned char ch = (unsigned char)*s;
        if (ch >= 'A' && ch <= 'Z') o[n++] = (char)(ch + 32);
        else if ((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch >= 0x80) o[n++] = (char)ch;
    }
    o[n] = 0;
}
static int filler(const char *wn) {
    static const char *f[] = {"um", "uh", "uhm", "umm", "er", "erm", "uhh", "mm"};
    for (size_t i = 0; i < sizeof f / sizeof *f; i++)
        if (!strcmp(wn, f[i])) return 1;
    return 0;
}
static const char *respell(const char *wn) {
    static const char *t[][2] = {
        {"im", "I'm"}, {"ive", "I've"}, {"id", "I'd"}, {"dont", "don't"}, {"doesnt", "doesn't"}, {"didnt", "didn't"},
        {"cant", "can't"}, {"wont", "won't"}, {"isnt", "isn't"}, {"arent", "aren't"}, {"wasnt", "wasn't"},
        {"werent", "weren't"}, {"havent", "haven't"}, {"hasnt", "hasn't"}, {"hadnt", "hadn't"}, {"shouldnt", "shouldn't"},
        {"couldnt", "couldn't"}, {"wouldnt", "wouldn't"}, {"youre", "you're"}, {"youve", "you've"}, {"youll", "you'll"},
        {"theyre", "they're"}, {"theyve", "they've"}, {"thats", "that's"}, {"theres", "there's"}, {"whats", "what's"},
        {"heres", "here's"}, {"its", "it's"}, {"lets", "let's"}, {"hes", "he's"}, {"shes", "she's"}, {"weve", "we've"},
        {"gonna", "going to"}, {"wanna", "want to"}, {"gotta", "have to"}, {"kinda", "kind of"}, {"sorta", "sort of"},
        {"ok", "okay"}};
    for (size_t i = 0; i < sizeof t / sizeof *t; i++)
        if (!strcmp(wn, t[i][0])) return t[i][1];
    return NULL;
}
/* Value of a spoken English number word, or -1. kind: 1 unit, 2 teen, 3 tens, 4 hundred, 5 thousand, 6 million. */
static int numword(const char *w, int *kind) {
    static const char *u[] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                              "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"};
    static const char *t[] = {"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"};
    for (int i = 0; i < 20; i++) if (!strcmp(w, u[i])) { *kind = i < 10 ? 1 : 2; return i; }
    for (int i = 0; i < 8; i++) if (!strcmp(w, t[i])) { *kind = 3; return 20 + 10 * i; }
    if (!strcmp(w, "hundred")) { *kind = 4; return 100; }
    if (!strcmp(w, "thousand")) { *kind = 5; return 1000; }
    if (!strcmp(w, "million")) { *kind = 6; return 1000000; }
    return -1;
}
/* Parse a spoken number starting at word j. Returns the words consumed, 0 if none. */
static int parse_num(char **wn, int nw, int j, long *val) {
    long total = 0, cur = 0;
    int last = 0, n = 0;
    while (j + n < nw) {
        int k, v = numword(wn[j + n], &k);
        if (v < 0 && !strcmp(wn[j + n], "and") && (last == 4 || last == 5 || last == 6) && j + n + 1 < nw &&
            numword(wn[j + n + 1], &k) >= 0 && k <= 3) { n++; continue; }
        if (v < 0) break;
        if (k == 1 && !(last == 0 || last == 3 || last == 4 || last == 5 || last == 6)) break;
        if ((k == 2 || k == 3) && !(last == 0 || last == 4 || last == 5 || last == 6)) break;
        if (k == 4 && !(last == 1 || last == 2)) break;
        if ((k == 5 || k == 6) && !(last >= 1 && last <= 4)) break;
        if (v == 0 && last) break;
        if (k <= 3) cur += v;
        else if (k == 4) cur *= 100;
        else { total += cur * v; cur = 0; }
        last = k;
        n++;
        if (v == 0) break;
    }
    *val = total + cur;
    return n;
}
/* Digits for the number words at j, only where the model writes digits: 10 and up, or a clock time. */
static int num_text(char **wn, int nw, int j, char *out, int cap) {
    long v, m;
    const int n = parse_num(wn, nw, j, &v);
    if (!n) return 0;
    if (n <= 2 && v >= 1 && v <= 12 && j + n < nw) { /* "three thirty" -> 3:30 */
        int k;
        const int n2 = parse_num(wn, nw, j + n, &m);
        if (n2 && n2 <= 2 && m >= 10 && m <= 59 && numword(wn[j + n], &k) >= 0 && k == 3 + (m < 20 ? -1 : 0)) {
            snprintf(out, (size_t)cap, "%ld:%02ld", v, m);
            return n + n2;
        }
    }
    if (v < 10) return 0;
    snprintf(out, (size_t)cap, "%ld", v);
    return n;
}

drafter *drafter_new(fstt_llm *l, const char *t) {
    drafter *d = calloc(1, sizeof *d);
    if (!d) return NULL;
    d->l = l;
    d->matched_at = -1;
    const size_t n = strlen(t);
    d->buf = malloc(2 * n + 2);
    d->w = malloc((n / 2 + 2) * sizeof(char *));
    d->wn = malloc((n / 2 + 2) * sizeof(char *));
    if (!d->buf || !d->w || !d->wn) {
        drafter_free(d);
        return NULL;
    }
    char *nb = d->buf + n + 1;
    memcpy(d->buf, t, n + 1);
    for (char *s = d->buf; *s;) {
        while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') *s++ = 0;
        if (!*s) break;
        d->w[d->nw] = s;
        while (*s && *s != ' ' && *s != '\t' && *s != '\n' && *s != '\r') s++;
        if (*s) *s++ = 0;
        normw(d->w[d->nw], nb, (int)(d->buf + 2 * n + 2 - nb));
        d->wn[d->nw++] = nb;
        nb += strlen(nb) + 1;
    }
    return d;
}

void drafter_free(drafter *d) {
    if (!d) return;
    free(d->buf);
    free(d->w);
    free(d->wn);
    free(d);
}

int drafter_next(drafter *d, const int *out, int n, int *dt, int k) {
    fstt_llm *l = d->l;
    for (; d->seen < n; d->seen++)
        d->tl += (int)fstt_llm_detok(l, out + d->seen, 1, d->text + d->tl, (size_t)(TEXT_CAP - d->tl));
    if (n && (out[n - 1] == l->c.im_end || out[n - 1] == l->c.endoftext)) return 0;
    /* Align every output word written since the last call; the last one may still be growing. */
    for (int b = d->aligned; b < d->tl;) {
        while (b < d->tl && (d->text[b] == ' ' || d->text[b] == '\n')) b++;
        int e = b;
        while (e < d->tl && d->text[e] != ' ' && d->text[e] != '\n') e++;
        if (e == b) break;
        if (b != d->matched_at) {
            char word[256], lw[256];
            const int ln = e - b < 255 ? e - b : 255;
            memcpy(word, d->text + b, (size_t)ln);
            word[ln] = 0;
            normw(word, lw, sizeof lw);
            for (int j = d->p; lw[0] && j < d->nw && j < d->p + 5; j++) {
                const char *rs = respell(d->wn[j]);
                char rw[64] = "";
                if (rs) { /* a respelling matches on its last word */
                    const char *sp = strrchr(rs, ' ');
                    normw(sp ? sp + 1 : rs, rw, sizeof rw);
                }
                if (!strcmp(d->wn[j], lw) || (rw[0] && !strcmp(rw, lw))) { d->p = j + 1; d->matched_at = b; break; }
                char nt[32], nn[32];
                const int c = num_text(d->wn, d->nw, j, nt, sizeof nt);
                if (c) {
                    normw(nt, nn, sizeof nn);
                    if (!strcmp(nn, lw)) { d->p = j + c; d->matched_at = b; break; }
                }
            }
        }
        d->aligned = b;
        b = e;
    }
    /* Following words. If the output ends inside a word because a draft was cut mid-word, finish that word. */
    int ts = d->tl;
    while (ts > 0 && d->text[ts - 1] != ' ' && d->text[ts - 1] != '\n') ts--;
    const int tlen = d->matched_at == ts ? 0 : d->tl - ts; /* unmatched partial word at the end */
    char dtxt[1024];
    int dl = 0, words = 0, cont = tlen > 0;
    char prev = d->tl ? d->text[(cont ? ts : d->tl) - 1 >= 0 ? (cont ? ts : d->tl) - 1 : 0] : 0;
    if (cont && ts == 0) prev = 0;
    int j = d->p;
    for (; j < d->nw && words < k && dl < 900; j++) {
        if (filler(d->wn[j]) || (j > 0 && d->wn[j][0] && !strcmp(d->wn[j], d->wn[j - 1]))) continue;
        char nt[32], wb[128];
        const int nc = num_text(d->wn, d->nw, j, nt, sizeof nt);
        const char *rs = respell(d->wn[j]), *w = nc ? nt : rs ? rs : d->w[j];
        if (nc) j += nc - 1;
        int wl = (int)strlen(w);
        if (wl > 100) wl = 100;
        memcpy(wb, w, (size_t)wl);
        wb[wl] = 0;
        const int first_out = !d->tl && !dl && !cont;
        const int cap_it = first_out || (cont && ts == 0 && !dl) || prev == '.' || prev == '?' || prev == '!';
        if ((cap_it || ((wl == 1 || wb[1] == '\'') && wb[0] == 'i')) && wb[0] >= 'a' && wb[0] <= 'z') wb[0] -= 32;
        if (cont) {
            cont = 0;
            if (wl > tlen && !strncmp(wb, d->text + ts, (size_t)tlen)) {
                memcpy(dtxt + dl, wb + tlen, (size_t)(wl - tlen));
                dl += wl - tlen;
                prev = dtxt[dl - 1];
                words++;
                continue;
            }
        }
        if (d->tl || dl) dtxt[dl++] = ' ';
        memcpy(dtxt + dl, wb, (size_t)wl);
        dl += wl;
        prev = dtxt[dl - 1];
        words++;
    }
    const int at_end = j >= d->nw;
    if (at_end && prev != '.' && prev != '?' && prev != '!' && prev) dtxt[dl++] = '.';
    dtxt[dl] = 0;
    int m = dl ? fstt_llm_tokenize(l, dtxt, dt, k) : 0;
    if (at_end && m < k) dt[m++] = l->c.im_end;
    return m;
}
