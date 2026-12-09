#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "convert.h"

_Noreturn void die(const char *fmt, const char *a) {
    fprintf(stderr, "fstt-convert: ");
    fprintf(stderr, fmt, a ? a : "");
    fprintf(stderr, "\n");
    exit(1);
}

static char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open %s", path);
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)n + 1);
    if (!b || fread(b, 1, (size_t)n, f) != (size_t)n) die("cannot read %s", path);
    fclose(f);
    b[n] = 0;
    *len = (size_t)n;
    return b;
}
jval *load_json(const char *dir, const char *name) {
    char path[4096], err[128];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    size_t n;
    char *s = read_file(path, &n);
    jval *v = json_parse(s, n, err, sizeof err);
    free(s);
    if (!v) die("bad json in %s", path);
    return v;
}

static const uint8_t *st_map, *st_base;
static size_t st_len;
static jval *st_hdr;

void st_open(const char *dir) {
    char path[4096], err[128];
    snprintf(path, sizeof path, "%s/model.safetensors", dir);
    const int fd = open(path, O_RDONLY);
    struct stat sb;
    if (fd < 0 || fstat(fd, &sb)) die("cannot open %s", path);
    st_len = (size_t)sb.st_size;
    st_map = mmap(NULL, st_len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (st_map == MAP_FAILED) die("cannot map %s", path);
    uint64_t hlen;
    memcpy(&hlen, st_map, 8);
    st_hdr = json_parse((const char *)st_map + 8, (size_t)hlen, err, sizeof err);
    if (!st_hdr) die("bad safetensors header in %s", path);
    st_base = st_map + 8 + hlen;
}

void st_close(void) {
    json_free(st_hdr);
    munmap((void *)st_map, st_len);
}

float *st_get(const char *name, size_t expect) {
    const jval *e = json_get(st_hdr, name);
    if (!e) die("missing tensor %s", name);
    const char *dt = json_str(json_get(e, "dtype"));
    const jval *offs = json_get(e, "data_offsets");
    size_t s = (size_t)offs->items[0]->num, t = (size_t)offs->items[1]->num;
    size_t n = 0;
    if (!strcmp(dt, "BF16")) n = (t - s) / 2;
    else if (!strcmp(dt, "F32")) n = (t - s) / 4;
    else die("unsupported dtype for %s", name);
    if (expect && n != expect) die("unexpected size for %s", name);
    float *o = malloc(n * sizeof(float));
    if (!strcmp(dt, "BF16")) {
        const uint16_t *h = (const uint16_t *)(st_base + s);
        for (size_t i = 0; i < n; i++) {
            uint32_t u = (uint32_t)h[i] << 16;
            memcpy(&o[i], &u, 4);
        }
    } else memcpy(o, st_base + s, n * 4);
    return o;
}

typedef struct {
    fstt_ent_t *ent;
    int n, cap;
    uint8_t *blob;
    size_t blen, bcap;
    size_t n_params_q8, n_params_f32;
} out_t;
static out_t O;
int as_f32;

static size_t blob_add(const void *p, size_t n) {
    size_t off = (O.blen + FSTT_ALIGN - 1) & ~(size_t)(FSTT_ALIGN - 1);
    if (off + n > O.bcap) {
        O.bcap = (off + n) * 2;
        O.blob = realloc(O.blob, O.bcap);
        if (!O.blob) die("out of memory%s", "");
    }
    memset(O.blob + O.blen, 0, off - O.blen);
    memcpy(O.blob + off, p, n);
    O.blen = off + n;
    return off;
}
static fstt_ent_t *ent_new(const char *name, uint32_t dtype, uint32_t rows, uint32_t cols) {
    if (O.n == O.cap) {
        O.cap = O.cap ? O.cap * 2 : 256;
        O.ent = realloc(O.ent, (size_t)O.cap * sizeof *O.ent);
    }
    fstt_ent_t *e = &O.ent[O.n++];
    memset(e, 0, sizeof *e);
    if (strlen(name) >= sizeof e->name) die("tensor name too long: %s", name);
    strcpy(e->name, name);
    e->dtype = dtype;
    e->rows = rows;
    e->cols = cols;
    return e;
}
/* Vectors and small tensors: always f32. */
void put_f32(const char *name, const float *a, int rows, int cols) {
    fstt_ent_t *e = ent_new(name, FSTT_F32, (uint32_t)rows, (uint32_t)cols);
    e->nbytes = (size_t)rows * cols * 4;
    e->off = blob_add(a, e->nbytes);
    O.n_params_f32 += (size_t)rows * cols;
}
/* Matrices [rows][cols]: int8 per-row (or f32 with --f32). */
void put_mat(const char *name, const float *a, int rows, int cols) {
    if (as_f32) { put_f32(name, a, rows, cols); return; }
    fstt_ent_t *e = ent_new(name, FSTT_Q8, (uint32_t)rows, (uint32_t)cols);
    int8_t *q = malloc((size_t)rows * cols);
    float *sc = malloc((size_t)rows * sizeof(float));
    for (int r = 0; r < rows; r++) {
        const float *w = a + (size_t)r * cols;
        float amax = 0.f;
        for (int c = 0; c < cols; c++) amax = fmaxf(amax, fabsf(w[c]));
        float s = amax > 0.f ? amax / 127.f : 1.f;
        sc[r] = s;
        for (int c = 0; c < cols; c++) {
            float v = roundf(w[c] / s);
            q[(size_t)r * cols + c] = (int8_t)(v > 127.f ? 127 : v < -127.f ? -127 : v);
        }
    }
    if (rows % 32 || cols % 16) die("matrix %s: rows must be a multiple of 32 and cols of 16", name);
    int8_t *pk = malloc((size_t)rows * cols); /* [rows/32][cols/4][32][4] */
    for (int nb = 0; nb < rows / 32; nb++)
        for (int k4 = 0; k4 < cols / 4; k4++)
            for (int r = 0; r < 32; r++)
                memcpy(pk + (((size_t)nb * (cols / 4) + k4) * 32 + r) * 4, q + (size_t)(nb * 32 + r) * cols + k4 * 4, 4);
    e->nbytes = (size_t)rows * cols;
    e->off = blob_add(pk, e->nbytes);
    free(pk);
    e->scale_off = blob_add(sc, (size_t)rows * 4);
    O.n_params_q8 += (size_t)rows * cols;
    free(q);
    free(sc);
}
void put_bytes(const char *name, const void *p, size_t n) {
    fstt_ent_t *e = ent_new(name, FSTT_BYTES, 1, (uint32_t)n);
    e->nbytes = n;
    e->off = blob_add(p, n);
}
float *cat2(const float *a, size_t na, const float *b, size_t nb) {
    float *o = malloc((na + nb) * sizeof(float));
    memcpy(o, a, na * sizeof(float));
    memcpy(o + na, b, nb * sizeof(float));
    return o;
}
void scale(float *a, size_t n, double s) { for (size_t i = 0; i < n; i++) a[i] = (float)(a[i] * s); }

int n_tensors(void) { return O.n; }

void write_file(const char *outp, const void *hdr, size_t hsize) {
    size_t base = hsize + (size_t)O.n * sizeof(fstt_ent_t);
    base = (base + 16383) & ~(size_t)16383;
    for (int i = 0; i < O.n; i++) {
        O.ent[i].off += base;
        if (O.ent[i].dtype == FSTT_Q8) O.ent[i].scale_off += base;
    }
    FILE *f = fopen(outp, "wb");
    if (!f) die("cannot write %s", outp);
    fwrite(hdr, hsize, 1, f);
    fwrite(O.ent, sizeof(fstt_ent_t), (size_t)O.n, f);
    for (long pos = ftell(f); pos < (long)base; pos++) fputc(0, f);
    fwrite(O.blob, 1, O.blen, f);
    fclose(f);
    printf("wrote %s: %d tensors, %.1f M int8 + %.1f M f32 params, %.1f MB\n", outp, O.n, O.n_params_q8 / 1e6,
           O.n_params_f32 / 1e6, (base + O.blen) / 1e6);
}
