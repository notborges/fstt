/* A memory-mapped .fstt file and typed access to its tensors. */
#ifndef FSTT_MODEL_FILE_H
#define FSTT_MODEL_FILE_H
#include <stddef.h>
#include <stdint.h>

#include "format.h"
#include "kernels.h"

typedef struct {
    const uint8_t *map;
    size_t len;
    const fstt_ent_t *dir;
    int n_ent;
    char err[256];
} model_file;

/* Map path and check its magic and version. The tensor table follows a header of hdr_size bytes.
 * On failure, returns -1 with the reason in f->err. */
int mf_open(model_file *f, const char *path, uint32_t magic, size_t hdr_size);
void mf_close(model_file *f);

/* Lookups record the first error in f->err and return NULL or an empty mat. */
int mf_fail(model_file *f, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
const fstt_ent_t *mf_find(model_file *f, const char *name);
const void *mf_bytes(model_file *f, const char *name, size_t nbytes); /* nbytes 0: any size */
const float *mf_f32(model_file *f, const char *name, long n);
mat mf_mat(model_file *f, const char *name, int N, int K);

#endif
