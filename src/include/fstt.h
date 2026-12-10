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

/* Transcribe pcm: n_samples of 16 kHz mono float audio in [-1, 1], of any length. Audio longer than 35 s is cut at
 * pauses into pieces of 20-35 s, transcribed one after another and joined. To split audio another way, pass pieces
 * of at most 35 s: those are never cut. A piece with no sound above -60 dBFS gives no text, and one the model starts
 * repeating itself on is transcribed again in two halves.
 * lang:  ISO 639-1 code (en, pt, es, fr, de, it, nl, pl, el, ar, ja, ko, zh, vi), or NULL or "auto" to detect it.
 * clean: 1 drops fillers, false starts and repetitions; 0 keeps the speech verbatim.
 * Parakeet models ignore lang and clean.
 * Writes NUL-terminated UTF-8 to out, truncated to cap bytes. Returns the text length, or -1 for bad arguments or
 * no memory. */
int fstt_transcribe(fstt *m, const float *pcm, int n_samples, const char *lang, int clean, char *out, size_t cap);

/* Custom vocabulary: names, terms and phrases to prefer when the audio is close to them, written as they should
 * appear ("Kubernetes", "Siobhan", "pg_dump"). While decoding, every token that starts or continues a listed phrase
 * gets boost added to its score, and a phrase started only because of its boost is kept only if it completes, so the
 * text changes by whole phrases. The default suits most lists; raise it for a word the model keeps missing, lower it
 * if a phrase shows up where it was not said. A lowercase or capitalized first letter also matches the other case.
 * Applies to every following transcription on the handle. Returns -1 for an empty phrase, one over 255 bytes, or no
 * memory. */
#define FSTT_DEFAULT_BOOST 5.0f
int fstt_vocab_add(fstt *m, const char *phrase, float boost); /* boost <= 0: FSTT_DEFAULT_BOOST */
void fstt_vocab_clear(fstt *m);

/* Live dictation: feed audio while it is recorded and transcribe whenever text is wanted, for a preview while the
 * user speaks and once more at the end. Every result is exactly what fstt_transcribe returns for all the audio fed
 * so far. Long dictations are cut where fstt_transcribe would cut them, and each finished piece is transcribed for
 * good by the next call, so at the end only the last piece (at most 35 s) is left. Each result also serves as a
 * draft for the next one, which makes the final Cohere Transcribe pass faster: its decoder checks the draft instead
 * of producing every token one at a time. Previews also keep the CPU clocks up (see fstt_warm). A stream runs on its
 * handle: no calls on that handle may overlap.
 *
 *     fstt_stream *s = fstt_stream_start(m, "en", 1);
 *     while (recording) {
 *         fstt_stream_feed(s, chunk, n_chunk);
 *         if (time_for_preview) fstt_stream_preview(s, text, sizeof text);
 *     }
 *     fstt_stream_transcribe(s, text, sizeof text);   // final text
 *     fstt_stream_free(s);
 *
 * Previews run on fewer threads: on an M4 Pro dictating at one preview per second, half of 8 threads makes previews
 * about 30% slower and uses about a third less CPU. The final text always uses every thread. */
typedef struct fstt_stream fstt_stream;
/* lang and clean as in fstt_transcribe. Returns NULL when out of memory. */
fstt_stream *fstt_stream_start(fstt *m, const char *lang, int clean);
/* Append n_samples of 16 kHz mono float audio. Only copies; transcription happens in fstt_stream_transcribe.
 * Returns -1 when out of memory; the audio fed before stays. */
int fstt_stream_feed(fstt_stream *s, const float *pcm, int n_samples);
/* Transcribe all the audio fed so far on every thread of the handle. Same output and return value as
 * fstt_transcribe. When no audio arrived since the last result, returns that text without transcribing again.
 * Timings in fstt_last_stats cover the work this call did. */
int fstt_stream_transcribe(fstt_stream *s, char *out, size_t cap);
/* The same text, computed on the preview threads. */
int fstt_stream_preview(fstt_stream *s, char *out, size_t cap);
/* Threads for previews, counting the caller, at most the handle's. 0 (the default) means half of the handle's,
 * rounded up. */
void fstt_stream_set_preview_threads(fstt_stream *s, int n);
void fstt_stream_free(fstt_stream *s);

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
