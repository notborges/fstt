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

float *cat2(const float *a, size_t na, const float *b, size_t nb);
void scale(float *a, size_t n, double s);

int convert_cohere(const char *dir, const char *out, jval *cfg);
int convert_qwen3(const char *dir, const char *out, jval *cfg);

#endif
