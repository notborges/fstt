/* fstt: fast on-device speech-to-text for Apple Silicon Macs.
 * Runs a memory-mapped .fstt model: Cohere Transcribe 2 Nano (14 languages, clean and verbatim modes), NVIDIA
 * Parakeet TDT 110M (English) or NVIDIA Parakeet TDT 0.6B v3 (25 European languages, detected automatically).
 *
 *     char err[256], text[4096];
 *     fstt *m = fstt_load("models/cohere-nano.q8.fstt", err, sizeof err);
 *     fstt_set_threads(m, 8);
 *     fstt_transcribe(m, pcm, n_samples, "en", 1, text, sizeof text);
 *     fstt_free(m);
 *
 * Threads: a handle is not thread-safe, and calls on one handle must not overlap. Use one handle per thread; they
 * share the weights through the file mapping.
 * Memory: weights stay in the read-only file mapping, as clean pages the OS can evict. Each handle owns a working
 * arena of roughly 20-50 MB that grows to fit the longest clip seen. */
#ifndef FSTT_H
#define FSTT_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FSTT_VERSION "0.1.0"
#define FSTT_SAMPLE_RATE 16000 /* input is mono float PCM at 16 kHz */
#define FSTT_MAX_SECONDS 35    /* longest clip per call; split longer audio at pauses */

typedef struct fstt fstt;

/* Map a model file built by fstt-convert. Returns NULL and writes a message to err on failure. Loading takes a few
 * milliseconds: the OS reads weights on first use. */
fstt *fstt_load(const char *path, char *err, size_t errcap);
void fstt_free(fstt *m);

/* Threads for the following calls, counting the caller. Default 1. Workers sleep shortly after each call, so an
 * idle handle uses no CPU. 6-8 is fastest on an M4 Pro. */
void fstt_set_threads(fstt *m, int n);

/* Use the SME2 matrix units of Apple M4 and later chips. On by default when present. Output is bit-identical either
 * way. Returns 1 if SME2 is in use. */
int fstt_set_sme(fstt *m, int on);

/* Transcribe pcm: n_samples of 16 kHz mono float audio in [-1, 1], at most FSTT_MAX_SECONDS long.
 * lang:  ISO 639-1 code (en, pt, es, fr, de, it, nl, pl, el, ar, ja, ko, zh, vi), or NULL or "auto" to detect it.
 * clean: 1 drops fillers, false starts and repetitions; 0 keeps the speech verbatim.
 * Parakeet models ignore lang and clean.
 * Writes NUL-terminated UTF-8 to out, truncated to cap bytes. Returns the text length, or -1 for bad arguments, a
 * clip that is too long, or no memory. */
int fstt_transcribe(fstt *m, const float *pcm, int n_samples, const char *lang, int clean, char *out, size_t cap);

/* Keep every worker busy for about ms milliseconds so the CPU clocks ramp up. After a second of idle, Apple Silicon
 * needs about 40 ms of sustained load to reach full speed; a cold 10 s transcription at 8 threads runs about 15 ms
 * slower. Call it when a transcription is about to start. */
void fstt_warm(fstt *m, double ms);

typedef struct {
    double mel_ms, sub_ms, enc_ms, xkv_ms, dec_ms, total_ms; /* stage times; xkv projects the encoder output for
                                                                the decoder (Cohere: cross-attention K/V) */
    int n_frames, n_tokens;                                  /* encoder frames (12.5 per second), output tokens */
    size_t arena_bytes;                                      /* working memory */
} fstt_stats;

/* Timings of the last fstt_transcribe call. */
const fstt_stats *fstt_last_stats(const fstt *m);

/* One line describing the model shape, weight type and kernels in use. */
const char *fstt_info(const fstt *m);

#ifdef __cplusplus
}
#endif
#endif
