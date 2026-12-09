#ifndef FSTT_CONVERT_H
#define FSTT_CONVERT_H
#include <stddef.h>
#include <stdint.h>

#include "format.h"
#include "json.h"

_Noreturn void die(const char *fmt, const char *arg);
jval *load_json(const char *dir, const char *name);

/* model.safetensors of a checkpoint directory; tensors come back as float32 (from BF16 or F32). */
void st_open(const char *dir);
void st_close(void);
float *st_get(const char *name, size_t expect);

/* Output tensors. Matrices are stored as per-row int8 panels, or float32 when as_f32 is set. */
extern int as_f32;
void put_f32(const char *name, const float *a, int rows, int cols);
void put_mat(const char *name, const float *a, int rows, int cols);
void put_bytes(const char *name, const void *p, size_t n);
int n_tensors(void);
/* Write the header (its tensor count already set), the tensor table and the data. */
void write_file(const char *path, const void *hdr, size_t hsize);

/* A NeMo checkpoint (.nemo); tensors come back as float32. nemo_text returns an archive member by name suffix. */
void nemo_open(const char *path);
void nemo_close(void);
int nemo_has(const char *name);
int nemo_shape(const char *name, int dim);
float *nemo_get(const char *name, size_t expect);
const char *nemo_text(const char *suffix, size_t *len);

typedef float *(*tensor_fn)(const char *name, size_t expect);
void put_frontend(int n_mel);
void put_subsampling(tensor_fn get, int C, int n_mel, int d);
void put_conv_dw(tensor_fn get, tensor_fn get_bias, const char *src, const char *dst, int d, int K);

float *cat2(const float *a, size_t na, const float *b, size_t nb);
void scale(float *a, size_t n, double s);

int convert_cohere(const char *dir, const char *out, jval *cfg);
int convert_qwen3(const char *dir, const char *out, jval *cfg);
int convert_parakeet(const char *nemo, const char *out);

#endif
