/* Smallest complete use of the C API: transcribe a 16 kHz mono 16-bit PCM WAV file.
 *   make examples && build/minimal models/cohere-nano.q8.fstt clip.wav en
 * cli/fstt.c is the full version: stereo and float WAVs, benchmarking. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fstt.h"

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.fstt clip.wav [lang]\n", argv[0]); return 1; }

    /* read the WAV's "data" chunk (assumes 16 kHz mono PCM16) */
    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 1; }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    rewind(f);
    uint8_t *wav = malloc((size_t)len);
    if (fread(wav, 1, (size_t)len, f) != (size_t)len) { fclose(f); return 1; }
    fclose(f);
    long p = 12;
    uint32_t size = 0;
    while (p + 8 <= len) {
        memcpy(&size, wav + p + 4, 4);
        if (!memcmp(wav + p, "data", 4)) break;
        p += 8 + size + (size & 1);
    }
    if (p + 8 > len) { fprintf(stderr, "no data chunk\n"); return 1; }
    const int n = (int)(size / 2);
    float *pcm = malloc(sizeof(float) * (size_t)n);
    for (int i = 0; i < n; i++) {
        int16_t s;
        memcpy(&s, wav + p + 8 + 2 * i, 2);
        pcm[i] = s / 32768.f;
    }

    char err[256], text[8192];
    fstt *m = fstt_load(argv[1], err, sizeof err);
    if (!m) { fprintf(stderr, "%s\n", err); return 1; }
    fstt_set_threads(m, 8);
    if (fstt_transcribe(m, pcm, n, argc > 3 ? argv[3] : NULL, 1, text, sizeof text) < 0) {
        fprintf(stderr, "transcription failed\n");
        return 1;
    }
    printf("%s\n", text);
    fstt_free(m);
    free(pcm);
    free(wav);
    return 0;
}
