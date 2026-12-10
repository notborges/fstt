/* fstt: transcribe 16 kHz WAV files and report timings. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#include "fstt.h"

static float *read_wav(const char *path, int *n_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc((size_t)len);
    if (!b || fread(b, 1, (size_t)len, f) != (size_t)len) { fclose(f); free(b); return NULL; }
    fclose(f);
    if (len < 12 || memcmp(b, "RIFF", 4) || memcmp(b + 8, "WAVE", 4)) { free(b); return NULL; }
    int fmt = 0, ch = 0, rate = 0, bits = 0;
    const uint8_t *data = NULL;
    uint32_t dlen = 0;
    for (long p = 12; p + 8 <= len;) {
        uint32_t sz;
        memcpy(&sz, b + p + 4, 4);
        if (!memcmp(b + p, "fmt ", 4) && sz >= 16) {
            uint16_t u16;
            memcpy(&u16, b + p + 8, 2); fmt = u16;
            memcpy(&u16, b + p + 10, 2); ch = u16;
            memcpy(&rate, b + p + 12, 4);
            memcpy(&u16, b + p + 22, 2); bits = u16;
            if (fmt == 0xFFFE && sz >= 26) { memcpy(&u16, b + p + 32, 2); fmt = u16; }
        } else if (!memcmp(b + p, "data", 4)) {
            data = b + p + 8;
            dlen = sz;
            if ((long)(p + 8 + dlen) > len) dlen = (uint32_t)(len - p - 8);
            break;
        }
        p += 8 + sz + (sz & 1);
    }
    if (!data || rate != 16000 || ch < 1 || ch > 2 || !((fmt == 1 && bits == 16) || (fmt == 3 && bits == 32))) {
        fprintf(stderr, "%s: need 16 kHz mono/stereo PCM16 or float32 WAV\n", path);
        free(b);
        return NULL;
    }
    const int bps = bits / 8, n = (int)(dlen / (uint32_t)(bps * ch));
    float *o = malloc(sizeof(float) * (size_t)(n ? n : 1));
    for (int i = 0; i < n; i++) {
        float acc = 0.f;
        for (int c = 0; c < ch; c++) {
            const uint8_t *s = data + ((size_t)i * ch + c) * bps;
            if (fmt == 1) { int16_t v; memcpy(&v, s, 2); acc += v / 32768.f; }
            else { float v; memcpy(&v, s, 4); acc += v; }
        }
        o[i] = acc / ch;
    }
    free(b);
    *n_out = n;
    return o;
}

static double now_ms(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6; }
static double cpu_ms(void) {
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
    return (u.ru_utime.tv_sec + u.ru_stime.tv_sec) * 1e3 + (u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1e3;
}
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static void usage(const char *argv0) {
    fprintf(stderr,
            "fstt %s: on-device speech-to-text for Apple Silicon Macs\n"
            "usage: %s -m model.fstt [options] file.wav ...\n"
            "  --lang CODE   en, pt, es, fr, de, it, nl, pl, el, ar, ja, ko, zh, vi (default: auto-detect)\n"
            "  --clean       drop fillers, false starts and repetitions (the default)\n"
            "  --verbatim    transcribe exactly what was said\n"
            "                (--lang, --clean and --verbatim apply to Cohere Transcribe; Parakeet detects the language)\n"
            "  --vocab FILE  custom vocabulary: one phrase per line as it should be written, optionally followed by a\n"
            "                tab and its boost\n"
            "  --boost X     boost for phrases without their own (default: %.1f)\n"
            "  -t N          threads (default: performance cores, at most 8)\n"
            "  --no-sme      do not use the SME2 matrix units of M4 and later chips\n"
            "  --live MS     replay each file as a dictation: feed MS of audio at a time and print a preview after\n"
            "                each, then the final text and the time of the final pass\n"
            "  --preview-threads N  with --live: threads for previews (default: half of -t)\n"
            "  --bench N     transcribe each file N more times and print timing statistics\n"
            "  --idle MS     with --bench: sleep MS before each run, as between dictations\n"
            "  --warm MS     with --bench: ramp up the CPU clocks for MS before each run\n"
            "Input: 16 kHz mono or stereo WAV, PCM16 or float32, any length. Text goes to stdout, timings to stderr.\n",
            FSTT_VERSION, argv0, FSTT_DEFAULT_BOOST);
}

/* Lines of "phrase" or "phrase<TAB>boost". */
static int load_vocab(fstt *m, const char *path, float boost) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "fstt: cannot open %s\n", path); return -1; }
    char line[1024];
    int n = 0;
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\r\n")] = 0;
        char *tab = strchr(line, '\t');
        float b = boost;
        if (tab) { *tab = 0; b = (float)atof(tab + 1); }
        if (!line[strspn(line, " ")]) continue;
        if (fstt_vocab_add(m, line, b)) { fprintf(stderr, "fstt: bad vocabulary entry: %s\n", line); fclose(f); return -1; }
        n++;
    }
    fclose(f);
    return n;
}

static int default_threads(void) {
    int n = 0;
    size_t len = sizeof n;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &len, NULL, 0) || n < 1) n = 4;
    return n < 8 ? n : 8;
}

/* Feed pcm in step_ms chunks with a preview after each, as an app would while recording, then transcribe once more. */
static void live(fstt *m, const char *name, const float *pcm, int n, const char *lang, int clean, int step_ms,
                 int preview_threads, char *text, size_t cap) {
    fstt_stream *st = fstt_stream_start(m, lang, clean);
    if (!st) { fprintf(stderr, "fstt: out of memory\n"); return; }
    fstt_stream_set_preview_threads(st, preview_threads);
    const int step = step_ms * 16;
    for (int at = 0; at < n; at += step) {
        fstt_stream_feed(st, pcm + at, n - at < step ? n - at : step);
        if (at + step >= n) break;
        const double t0 = now_ms();
        fstt_stream_preview(st, text, cap);
        fprintf(stderr, "[fstt] %5.2f s, preview %.1f ms: %s\n", (at + step) / 16000.0, now_ms() - t0, text);
    }
    const double t0 = now_ms();
    if (fstt_stream_transcribe(st, text, cap) < 0) fprintf(stderr, "fstt: transcription failed for %s\n", name);
    else {
        const fstt_stats *s = fstt_last_stats(m);
        printf("%s\n", text);
        fprintf(stderr, "[fstt] %s: %.2f s audio, final pass %.1f ms (enc %.1f, dec %.1f / %d tok)\n", name, n / 16000.0,
                now_ms() - t0, s->enc_ms, s->dec_ms, s->n_tokens);
    }
    fstt_stream_free(st);
}

int main(int argc, char **argv) {
    const char *model = NULL, *lang = NULL, *vocab = NULL;
    float boost = 0;
    int clean = 1, threads = default_threads(), bench = 0, first = 0, idle_ms = 0, sme = 1, live_ms = 0, preview_threads = 0;
    double warm_ms = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--lang") && i + 1 < argc) lang = argv[++i];
        else if (!strcmp(argv[i], "--clean")) clean = 1;
        else if (!strcmp(argv[i], "--verbatim")) clean = 0;
        else if (!strcmp(argv[i], "--no-sme")) sme = 0;
        else if (!strcmp(argv[i], "--vocab") && i + 1 < argc) vocab = argv[++i];
        else if (!strcmp(argv[i], "--boost") && i + 1 < argc) boost = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--live") && i + 1 < argc) live_ms = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--preview-threads") && i + 1 < argc) preview_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bench") && i + 1 < argc) bench = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--idle") && i + 1 < argc) idle_ms = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warm") && i + 1 < argc) warm_ms = atof(argv[++i]);
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { usage(argv[0]); return 0; }
        else if (!strcmp(argv[i], "--version")) { printf("fstt %s\n", FSTT_VERSION); return 0; }
        else if (argv[i][0] == '-') { fprintf(stderr, "unknown option %s (try --help)\n", argv[i]); return 1; }
        else { first = i; break; }
    }
    if (!model || !first) {
        usage(argv[0]);
        return 1;
    }
    char err[256];
    double l0 = now_ms();
    fstt *m = fstt_load(model, err, sizeof err);
    if (!m) { fprintf(stderr, "fstt: %s\n", err); return 1; }
    double l1 = now_ms();
    fstt_set_threads(m, threads);
    fstt_set_sme(m, sme);
    if (vocab && load_vocab(m, vocab, boost) < 0) return 1;
    fprintf(stderr, "[fstt] %s, load %.1f ms, threads %d\n", fstt_info(m), l1 - l0, threads);
    for (int i = first; i < argc; i++) {
        int n = 0;
        float *pcm = read_wav(argv[i], &n);
        if (!pcm) { fprintf(stderr, "fstt: cannot read %s\n", argv[i]); continue; }
        const size_t cap = (size_t)n / 16000 * 64 + 4096; /* speech stays well under 64 bytes of text per second */
        char *text = malloc(cap);
        if (!text) { fprintf(stderr, "fstt: out of memory\n"); free(pcm); continue; }
        if (live_ms > 0) {
            live(m, argv[i], pcm, n, lang, clean, live_ms, preview_threads, text, cap);
            free(text);
            free(pcm);
            continue;
        }
        int r = fstt_transcribe(m, pcm, n, lang, clean, text, cap);
        if (r < 0) { fprintf(stderr, "fstt: transcription failed for %s\n", argv[i]); free(text); free(pcm); continue; }
        printf("%s\n", text);
        const fstt_stats *s = fstt_last_stats(m);
        fprintf(stderr, "[fstt] %s: %.2f s audio, %.1f ms (mel %.1f, sub %.1f, enc %.1f, xkv %.1f, dec %.1f / %d tok), "
                        "%.0fx realtime, arena %.1f MiB\n",
                argv[i], n / 16000.0, s->total_ms, s->mel_ms, s->sub_ms, s->enc_ms, s->xkv_ms, s->dec_ms, s->n_tokens,
                n / 16.0 / s->total_ms, s->arena_bytes / 1048576.0);
        if (bench > 0) {
            double *ts = malloc(sizeof(double) * bench), mn[5] = {1e30, 1e30, 1e30, 1e30, 1e30}, cpu = 0;
            for (int b = 0; b < bench; b++) {
                if (idle_ms) usleep((useconds_t)idle_ms * 1000);
                if (warm_ms) fstt_warm(m, warm_ms);
                const double c0 = cpu_ms(), t0 = now_ms();
                fstt_transcribe(m, pcm, n, lang, clean, text, cap);
                ts[b] = now_ms() - t0;
                cpu += cpu_ms() - c0;
                const double st[5] = {s->mel_ms, s->sub_ms, s->enc_ms, s->xkv_ms, s->dec_ms};
                for (int k = 0; k < 5; k++) if (st[k] < mn[k]) mn[k] = st[k];
            }
            qsort(ts, (size_t)bench, sizeof *ts, cmpd);
            const double med = ts[bench / 2], p90 = ts[(int)(bench * 0.9) < bench ? (int)(bench * 0.9) : bench - 1];
            fprintf(stderr, "[fstt] bench x%d%s: best %.1f ms, median %.1f ms, p90 %.1f ms, cpu %.1f ms/run "
                            "(stage minimums: mel %.1f, sub %.1f, enc %.1f, xkv %.1f, dec %.1f)\n",
                    bench, idle_ms ? " after idle" : "", ts[0], med, p90, cpu / bench, mn[0], mn[1], mn[2], mn[3], mn[4]);
            fprintf(stderr, "[fstt] benchjson {\"file\":\"%s\",\"audio_s\":%.3f,\"threads\":%d,\"runs\":%d,\"idle_ms\":%d,"
                            "\"best_ms\":%.2f,\"median_ms\":%.2f,\"p90_ms\":%.2f,\"cpu_ms\":%.2f,\"mel_ms\":%.2f,\"sub_ms\":%.2f,"
                            "\"enc_ms\":%.2f,\"xkv_ms\":%.2f,\"dec_ms\":%.2f,\"tokens\":%d,\"arena_mib\":%.1f}\n",
                    argv[i], n / 16000.0, threads, bench, idle_ms, ts[0], med, p90, cpu / bench, mn[0], mn[1], mn[2], mn[3], mn[4],
                    s->n_tokens, s->arena_bytes / 1048576.0);
            free(ts);
        }
        free(text);
        free(pcm);
    }
    fstt_free(m);
    return 0;
}
