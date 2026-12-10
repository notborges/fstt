/* Long audio is transcribed in pieces of at most MAX_CLIP_SAMPLES, cut at the quietest moment between CUT_FROM and
 * CUT_TO into the piece: the center of the 300 ms window with the least energy. A cut depends only on the audio up
 * to CUT_TO plus half the window, so a stream that sees the audio a little at a time cuts exactly where a single call
 * over the whole recording does. */
#include <string.h>

#include "stt.h"

#define FRAME 160 /* 10 ms energy frames */
#define SMOOTH 30 /* frames per moving window: 300 ms */
#define CUT_FROM (20 * FSTT_SAMPLE_RATE)
#define CUT_TO (33 * FSTT_SAMPLE_RATE)

static double energy(const float *pcm, int f) {
    double s = 0;
    for (int i = f * FRAME; i < (f + 1) * FRAME; i++) s += (double)pcm[i] * pcm[i];
    return s;
}

/* Center of the quietest window whose center lies in [from, to], the later one on a tie; pcm must reach half a
 * window past to. */
static int quietest(const float *pcm, int from, int to) {
    const int f0 = from / FRAME - SMOOTH / 2, f1 = to / FRAME + SMOOTH / 2;
    double ring[SMOOTH], win = 0, best = -1;
    int cut = to;
    for (int f = f0; f < f1; f++) {
        const double e = energy(pcm, f);
        win += e;
        if (f - f0 >= SMOOTH) win -= ring[(f - f0) % SMOOTH];
        ring[(f - f0) % SMOOTH] = e;
        if (f - f0 < SMOOTH - 1) continue;
        const int center = (f - SMOOTH / 2 + 1) * FRAME;
        if (best < 0 || win <= best) {
            best = win;
            cut = center;
        }
    }
    return cut;
}

int next_cut(const float *pcm, int n) { return n <= MAX_CLIP_SAMPLES ? n : quietest(pcm, CUT_FROM, CUT_TO); }

int middle_cut(const float *pcm, int n) {
    const int from = n / 4 > SMOOTH * FRAME ? n / 4 : SMOOTH * FRAME, to = n - from;
    return to - from < SMOOTH * FRAME ? n / 2 : quietest(pcm, from, to);
}

/* First or last code point of a UTF-8 string. */
static unsigned first_cp(const char *s) {
    const unsigned char *p = (const unsigned char *)s;
    if (p[0] < 0x80) return p[0];
    if ((p[0] & 0xE0) == 0xC0) return (p[0] & 0x1Fu) << 6 | (p[1] & 0x3Fu);
    if ((p[0] & 0xF0) == 0xE0) return (p[0] & 0x0Fu) << 12 | (p[1] & 0x3Fu) << 6 | (p[2] & 0x3Fu);
    return (p[0] & 0x07u) << 18 | (p[1] & 0x3Fu) << 12 | (p[2] & 0x3Fu) << 6 | (p[3] & 0x3Fu);
}
static unsigned last_cp(const char *s, size_t len) {
    size_t i = len - 1;
    while (i > 0 && ((unsigned char)s[i] & 0xC0) == 0x80) i--;
    return first_cp(s + i);
}
/* Scripts written without spaces between words: CJK punctuation, kana, ideographs, full-width forms. */
static int no_space(unsigned c) {
    return (c >= 0x3000 && c <= 0x30FF) || (c >= 0x3400 && c <= 0x9FFF) || (c >= 0xF900 && c <= 0xFAFF) ||
           (c >= 0xFF00 && c <= 0xFFEF);
}

size_t text_join(char *out, size_t cap, size_t len, const char *piece) {
    if (!cap || !*piece) return len;
    const size_t n = strlen(piece);
    if (len && !no_space(last_cp(out, len)) && !no_space(first_cp(piece)) && len + 1 < cap) out[len++] = ' ';
    const size_t k = len + n < cap ? n : cap - 1 - len;
    memcpy(out + len, piece, k);
    len += k;
    out[len] = 0;
    return len;
}
