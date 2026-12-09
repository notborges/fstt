#include "model_file.h"

#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int mf_open(model_file *f, const char *path, uint32_t magic, size_t hdr_size) {
    memset(f, 0, sizeof *f);
    const int fd = open(path, O_RDONLY);
    struct stat sb;
    if (fd < 0 || fstat(fd, &sb)) {
        if (fd >= 0) close(fd);
        return mf_fail(f, "cannot open %s", path);
    }
    const size_t len = (size_t)sb.st_size;
    const void *map = len ? mmap(NULL, len, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
    close(fd);
    if (map == MAP_FAILED) return mf_fail(f, "cannot map %s", path);
    f->map = map;
    f->len = len;
    const uint32_t *h = map;
    if (len < hdr_size || h[0] != magic || h[1] != FSTT_FORMAT_VERSION ||
        hdr_size + (size_t)h[2] * sizeof(fstt_ent_t) > len) {
        mf_close(f);
        return mf_fail(f, "%s is not a compatible model file (format version %d)", path, FSTT_FORMAT_VERSION);
    }
    f->dir = (const fstt_ent_t *)(f->map + hdr_size);
    f->n_ent = (int)h[2];
    return 0;
}

void mf_close(model_file *f) {
    if (f->map) munmap((void *)f->map, f->len);
    f->map = NULL;
    f->len = 0;
}

int mf_fail(model_file *f, const char *fmt, ...) {
    if (f->err[0]) return -1;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(f->err, sizeof f->err, fmt, ap);
    va_end(ap);
    return -1;
}

const fstt_ent_t *mf_find(model_file *f, const char *name) {
    for (int i = 0; i < f->n_ent; i++)
        if (!strncmp(f->dir[i].name, name, sizeof f->dir[i].name)) {
            const fstt_ent_t *e = &f->dir[i];
            if (e->off + e->nbytes > f->len) break;
            return e;
        }
    mf_fail(f, "tensor %s is missing or truncated", name);
    return NULL;
}

const void *mf_bytes(model_file *f, const char *name, size_t nbytes) {
    const fstt_ent_t *e = mf_find(f, name);
    if (!e) return NULL;
    if (nbytes && e->nbytes != nbytes) {
        mf_fail(f, "tensor %s has the wrong size", name);
        return NULL;
    }
    return f->map + e->off;
}

const float *mf_f32(model_file *f, const char *name, long n) {
    const fstt_ent_t *e = mf_find(f, name);
    if (!e) return NULL;
    if (e->dtype != FSTT_F32 || (long)e->rows * e->cols != n) {
        mf_fail(f, "tensor %s has the wrong type or shape", name);
        return NULL;
    }
    return (const float *)(f->map + e->off);
}

mat mf_mat(model_file *f, const char *name, int N, int K) {
    mat w = {N, K, NULL, NULL, NULL};
    const fstt_ent_t *e = mf_find(f, name);
    if (!e) return w;
    if ((int)e->rows != N || (int)e->cols != K || K % 16) {
        mf_fail(f, "matrix %s has the wrong shape", name);
        return w;
    }
    if (e->dtype == FSTT_F32) w.f = (const float *)(f->map + e->off);
    else if (e->dtype == FSTT_Q8 && N % 32 == 0 && e->scale_off + 4ull * N <= f->len) {
        w.q = (const int8_t *)(f->map + e->off);
        w.s = (const float *)(f->map + e->scale_off);
    } else mf_fail(f, "matrix %s has an unsupported layout", name);
    return w;
}
