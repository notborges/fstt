/* fstt-llm: clean up transcripts with S1-mini. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

#include "fstt_llm.h"

static int perf_cores(void) {
    int n = 0;
    size_t sz = sizeof n;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &sz, NULL, 0) || n < 1) n = 4;
    return n > 8 ? 8 : n;
}
static double now_ms(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6; }
static int cmp(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static void usage(const char *argv0) {
    fprintf(stderr,
            "fstt-llm: transcript cleanup with S1-mini by Superwhisper\n"
            "usage: %s [options] [transcript ...]\n"
            "Without transcripts on the command line, reads one per line from stdin.\n"
            "  -m PATH        model file (default: models/s1-mini.q8.fstt)\n"
            "  -t N           threads (default: performance cores, at most 8)\n"
            "  --control STR  control line (default: \"[Styling: semi-formal] [Structure: prose] [Context: general]\")\n"
            "  --draft K      longest draft per decoder pass, 0 to decode one token per pass (default: 8)\n"
            "  --no-sme       do not use the SME2 matrix units of M4 and later chips\n"
            "  --bench N      clean each transcript N times and print the best and median time\n"
            "  --tokenize     print token ids instead of cleaning\n"
            "Cleaned text goes to stdout, statistics to stderr.\n",
            argv0);
}

static void run(fstt_llm *l, const char *text, const char *control, int bench, int tokenize) {
    if (tokenize) {
        static int ids[8192];
        const int n = fstt_llm_tokenize(l, text, ids, 8192);
        for (int i = 0; i < n; i++) printf("%s%d", i ? " " : "", ids[i]);
        printf("\n");
        return;
    }
    char out[16384];
    double t[64];
    int runs = bench < 1 ? 1 : bench > 64 ? 64 : bench;
    for (int i = 0; i < runs; i++) {
        /* Clean another transcript first so only the prompt prefix is cached, as in real use. */
        fstt_llm_clean(l, "ok", control, out, sizeof out);
        if (fstt_llm_clean(l, text, control, out, sizeof out) < 0) { fprintf(stderr, "fstt-llm: cleanup failed\n"); exit(1); }
        t[i] = fstt_llm_last_stats(l)->total_ms;
    }
    const fstt_llm_stats *s = fstt_llm_last_stats(l);
    printf("%s\n", out);
    qsort(t, (size_t)runs, sizeof *t, cmp);
    fprintf(stderr, "[fstt-llm] %d prompt (%d cached) -> %d out tok, %d passes, drafted %d accepted %d | "
                    "prefill %.2f decode %.2f total %.2f ms (best %.2f median %.2f of %d)\n",
            s->n_prompt, s->n_reused, s->n_out, s->n_forward, s->n_drafted, s->n_accepted, s->prefill_ms,
            s->decode_ms, s->total_ms, t[0], t[runs / 2], runs);
}

int main(int argc, char **argv) {
    const char *model = "models/s1-mini.q8.fstt", *control = NULL;
    int threads = perf_cores(), sme = 1, draft = -1, bench = 1, tokenize = 0, first = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-sme")) sme = 0;
        else if (!strcmp(argv[i], "--draft") && i + 1 < argc) draft = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bench") && i + 1 < argc) bench = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--control") && i + 1 < argc) control = argv[++i];
        else if (!strcmp(argv[i], "--tokenize")) tokenize = 1;
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { usage(argv[0]); return 0; }
        else if (argv[i][0] == '-') { fprintf(stderr, "fstt-llm: unknown option %s (try --help)\n", argv[i]); return 1; }
        else { first = i; break; }
    }
    char err[256];
    fstt_llm *l = fstt_llm_load(model, err, sizeof err);
    if (!l) { fprintf(stderr, "fstt-llm: %s\n", err); return 1; }
    fstt_llm_set_threads(l, threads);
    fstt_llm_set_sme(l, sme);
    if (draft >= 0) fstt_llm_set_draft(l, draft);
    if (!tokenize) {
        const double t0 = now_ms();
        fstt_llm_prepare(l, control);
        fprintf(stderr, "[fstt-llm] %s, threads %d, prompt prefix prepared in %.1f ms\n", fstt_llm_info(l), threads,
                now_ms() - t0);
    }
    if (first) {
        for (int i = first; i < argc; i++) run(l, argv[i], control, bench, tokenize);
    } else {
        static char line[65536];
        while (fgets(line, sizeof line, stdin)) {
            size_t n = strlen(line);
            if (n && line[n - 1] == '\n') line[--n] = 0;
            if (tokenize || n) run(l, line, control, bench, tokenize);
        }
    }
    fstt_llm_free(l);
    return 0;
}
