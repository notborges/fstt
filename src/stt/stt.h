/* Speech-to-text internals shared by every model: the log-mel front end, the convolutional 8x subsampling, the
 * SentencePiece vocabulary and the runtime (thread pool, GEMM scratch, working arena). Activations are float32;
 * weight GEMMs run W8A8: per-row int8 weights and activations with exact int32 accumulation. */
#ifndef FSTT_STT_H
#define FSTT_STT_H
#include <stddef.h>
#include <stdint.h>

#include "fstt.h"
#include "format.h"
#include "gemm.h"
#include "model_file.h"
#include "pool.h"

#define MAX_CLIP_SAMPLES (35 * FSTT_SAMPLE_RATE) /* longest piece of audio one model call takes */
#define SUB_STRIP 16 /* subsampling output frames per strip */

/* conv 3x3 stride 2 (1 -> C), then twice depthwise 3x3 stride 2 + pointwise, each followed by SiLU or ReLU, then a
 * linear map of the flattened [n_mel / 8][C] features to d. */
typedef struct {
    int C, n_mel, d, relu;
    const float *c0w, *c0b, *dw1w, *dw1b, *pw1b, *dw2w, *dw2b, *pw2b, *outb;
    mat pw1, pw2, out;
} subsampler;

struct cohere;
struct parakeet;
struct boost;

struct fstt {
    model_file f;
    const float *window, *fb;
    subsampler sub;
    int V;
    const char **vocab;
    const uint16_t *tokmeta;
    int max_tokens; /* longest transcript of one piece, in tokens */
    int max_piece;  /* longest vocabulary entry, in bytes */
    struct cohere *co; /* exactly one model is set */
    struct parakeet *pk;
    struct boost *boost; /* custom vocabulary, see boost.h */
    int boost_n;         /* phrases in it */
    int vocab_gen;       /* bumped on every change */

    pool *pool;
    int threads;  /* set by fstt_set_threads */
    int nthreads; /* in use right now: threads, or fewer for a stream preview */
    int sme;
    gemm_ctx g;
    uint8_t *arena;
    size_t arena_cap;
    fstt_stats stats;
    int looped; /* the last model call stopped a decoder loop, see piece_run */
    char info[256];
};

/* Bump allocator over the working arena, 64-byte aligned. */
typedef struct { uint8_t *p; } carver;
static inline float *carve(carver *c, size_t n_floats) {
    float *r = (float *)c->p;
    c->p += (n_floats * sizeof(float) + 63) & ~(size_t)63;
    return r;
}
/* Grow the arena to hold n_floats (alignment slack included by the caller) and start carving at its beginning. */
int arena_reserve(fstt *m, size_t n_floats, carver *cv);

/* Run on n threads (counting the caller) until changed again, creating them if needed. */
void use_threads(fstt *m, int n);

/* Map the front-end and subsampling weights (fe.*, sub.*) and the vocabulary (vocab, tok.meta). */
void load_frontend(fstt *m, int n_mel, int C, int d, int relu);
void load_vocab(fstt *m, int V);
/* Token ids to UTF-8 text without leading or trailing spaces; returns the length. */
size_t detokenize(const fstt *m, const int *toks, int n, char *out, size_t cap);

/* Encoder frames for Tm mel frames: three stride-2 convolutions. */
static inline int subsampled_frames(int Tm) {
    const int T1 = (Tm - 1) / 2 + 1, T2 = (T1 - 1) / 2 + 1;
    return (T2 - 1) / 2 + 1;
}
/* Arena floats the front end needs for Tm mel frames, including alignment slack. */
size_t frontend_floats(const fstt *m, int Tm);
void mel_features(fstt *m, const float *pcm, int n, int n_mel_frames, float *mel);
/* 8x subsampling of mel[n_mel_frames][n_mel] into x[T][d]. */
void subsample(fstt *m, const float *mel, int n_mel_frames, int T, float *x, carver *cv);

/* Conformer convolution module between its pointwise convolutions: GLU of in[T][2d] into mid[T][d], then a
 * depthwise convolution over time (kernel K, same padding, BatchNorm folded into w [K][d] and b) and SiLU into out. */
void glu_dwconv(pool *p, const float *in, int T, int d, const float *w, const float *b, int K, float *mid, float *out);

/* Long audio: the length of the next piece of pcm[0, n), all of it when it fits in one model call. */
int next_cut(const float *pcm, int n);
/* The quietest moment of pcm[0, n) in its middle half. */
int middle_cut(const float *pcm, int n);
/* Append piece to the NUL-terminated text out[0, len), with a space between them except around scripts written
 * without spaces. Truncates to cap; returns the new length. */
size_t text_join(char *out, size_t cap, size_t len, const char *piece);

/* The token ids and text of the last piece transcribed, and the stage times summed over pieces. */
typedef struct {
    int *ids, n_ids, cap;
    char *text;
    fstt_stats sum;
} piece;
int piece_init(fstt *m, piece *p);
void piece_free(piece *p);
/* Transcribe pcm[0, n), n <= MAX_CLIP_SAMPLES. draft: an earlier transcript of the same audio, which can make
 * decoding faster but never changes the result (n_draft may be 0). Silent audio gives no text without running the
 * model. When the decoder loops, the audio is transcribed again as two halves cut at a quiet moment: a shorter piece
 * rarely loops in the same place, and speech that really repeats comes out the same. Returns -1 when out of memory. */
int piece_run(fstt *m, piece *p, const float *pcm, int n, const char *lang, int clean, const int *draft, int n_draft);

/* Model entry points: transcribe one piece into ids (room for m->max_tokens) and return the token count, or -1. */

int cohere_load(fstt *m);
void cohere_free(fstt *m);
void cohere_describe(fstt *m);
int cohere_transcribe(fstt *m, const float *pcm, int n, const char *lang, int clean, const int *draft, int n_draft,
                      int *ids);

int parakeet_load(fstt *m);
void parakeet_free(fstt *m);
void parakeet_describe(fstt *m);
int parakeet_transcribe(fstt *m, const float *pcm, int n, int *ids);

#endif
