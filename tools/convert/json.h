/* Minimal JSON DOM parser for the offline converter (safetensors header, config.json, tokenizer.json).
 * Not used by the engine at runtime. */
#ifndef FSTT_JSON_H
#define FSTT_JSON_H
#include <stddef.h>

typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } jtype;

typedef struct jval {
    jtype t;
    double num;
    int b;
    char *str;           /* J_STR: UTF-8, NUL-terminated */
    size_t n;            /* J_ARR / J_OBJ: number of children */
    char **keys;         /* J_OBJ: keys[n] */
    struct jval **items; /* children[n] */
} jval;

jval *json_parse(const char *s, size_t len, char *err, size_t errcap);
void json_free(jval *v);
const jval *json_get(const jval *obj, const char *key);           /* NULL if missing or not an object */
const jval *json_path(const jval *root, const char *dotted_path); /* "a.b.c" */
double json_num(const jval *v, double dflt);
const char *json_str(const jval *v);

#endif
