#include "json.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const char *s, *e; char *err; size_t errcap; } P;

static void ws(P *p) { while (p->s < p->e && (*p->s == ' ' || *p->s == '\n' || *p->s == '\r' || *p->s == '\t')) p->s++; }
static jval *fail(P *p, const char *msg) {
    if (p->err && p->errcap && !p->err[0]) snprintf(p->err, p->errcap, "%s", msg);
    return NULL;
}
static jval *mk(jtype t) {
    jval *v = calloc(1, sizeof *v);
    if (v) v->t = t;
    return v;
}
static int hex4(const char *s, unsigned *out) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        char c = s[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
        else return -1;
    }
    *out = v;
    return 0;
}
static size_t put_utf8(char *o, unsigned cp) {
    if (cp < 0x80) { o[0] = (char)cp; return 1; }
    if (cp < 0x800) { o[0] = (char)(0xC0 | (cp >> 6)); o[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000) {
        o[0] = (char)(0xE0 | (cp >> 12)); o[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); o[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    o[0] = (char)(0xF0 | (cp >> 18)); o[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    o[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); o[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}
static char *pstr(P *p) {
    if (p->s >= p->e || *p->s != '"') return NULL;
    p->s++;
    const char *q = p->s;
    size_t cap = 0;
    while (q < p->e && *q != '"') { if (*q == '\\') q++; q++; cap++; }
    char *o = malloc(cap * 4 + 1), *w = o;
    if (!o) return NULL;
    while (p->s < p->e && *p->s != '"') {
        char c = *p->s++;
        if (c != '\\') { *w++ = c; continue; }
        if (p->s >= p->e) break;
        c = *p->s++;
        switch (c) {
        case 'n': *w++ = '\n'; break;
        case 't': *w++ = '\t'; break;
        case 'r': *w++ = '\r'; break;
        case 'b': *w++ = '\b'; break;
        case 'f': *w++ = '\f'; break;
        case 'u': {
            unsigned cp;
            if (p->e - p->s < 4 || hex4(p->s, &cp)) { free(o); return NULL; }
            p->s += 4;
            if (cp >= 0xD800 && cp < 0xDC00 && p->e - p->s >= 6 && p->s[0] == '\\' && p->s[1] == 'u') {
                unsigned lo;
                if (!hex4(p->s + 2, &lo) && lo >= 0xDC00 && lo < 0xE000) {
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    p->s += 6;
                }
            }
            w += put_utf8(w, cp);
            break;
        }
        default: *w++ = c;
        }
    }
    if (p->s >= p->e) { free(o); return NULL; }
    p->s++;
    *w = 0;
    return o;
}
static jval *pval(P *p, int depth);
static int push(jval *v, char *key, jval *child) {
    if ((v->n & (v->n - 1)) == 0) { /* grow at powers of two */
        size_t nc = v->n ? v->n * 2 : 4;
        jval **ni = realloc(v->items, nc * sizeof *ni);
        if (!ni) return -1;
        v->items = ni;
        if (v->t == J_OBJ) {
            char **nk = realloc(v->keys, nc * sizeof *nk);
            if (!nk) return -1;
            v->keys = nk;
        }
    }
    if (v->t == J_OBJ) v->keys[v->n] = key;
    v->items[v->n++] = child;
    return 0;
}
static jval *pval(P *p, int depth) {
    if (depth > 128) return fail(p, "json: too deep");
    ws(p);
    if (p->s >= p->e) return fail(p, "json: unexpected end");
    char c = *p->s;
    if (c == '{' || c == '[') {
        jval *v = mk(c == '{' ? J_OBJ : J_ARR);
        if (!v) return NULL;
        p->s++;
        ws(p);
        if (p->s < p->e && *p->s == (c == '{' ? '}' : ']')) { p->s++; return v; }
        for (;;) {
            char *key = NULL;
            ws(p);
            if (v->t == J_OBJ) {
                key = pstr(p);
                ws(p);
                if (!key || p->s >= p->e || *p->s != ':') { free(key); json_free(v); return fail(p, "json: bad key"); }
                p->s++;
            }
            jval *ch = pval(p, depth + 1);
            if (!ch || push(v, key, ch)) { free(key); json_free(ch); json_free(v); return fail(p, "json: bad value"); }
            ws(p);
            if (p->s < p->e && *p->s == ',') { p->s++; continue; }
            if (p->s < p->e && *p->s == (v->t == J_OBJ ? '}' : ']')) { p->s++; return v; }
            json_free(v);
            return fail(p, "json: expected , or close");
        }
    }
    if (c == '"') {
        jval *v = mk(J_STR);
        if (!v) return NULL;
        v->str = pstr(p);
        if (!v->str) { free(v); return fail(p, "json: bad string"); }
        return v;
    }
    if (!strncmp(p->s, "true", 4)) { p->s += 4; jval *v = mk(J_BOOL); if (v) v->b = 1; return v; }
    if (!strncmp(p->s, "false", 5)) { p->s += 5; return mk(J_BOOL); }
    if (!strncmp(p->s, "null", 4)) { p->s += 4; return mk(J_NULL); }
    char *end;
    double d = strtod(p->s, &end);
    if (end == p->s) return fail(p, "json: bad token");
    p->s = end;
    jval *v = mk(J_NUM);
    if (v) v->num = d;
    return v;
}

jval *json_parse(const char *s, size_t len, char *err, size_t errcap) {
    if (err && errcap) err[0] = 0;
    P p = {s, s + len, err, errcap};
    return pval(&p, 0);
}
void json_free(jval *v) {
    if (!v) return;
    for (size_t i = 0; i < v->n; i++) {
        json_free(v->items[i]);
        if (v->keys) free(v->keys[i]);
    }
    free(v->items);
    free(v->keys);
    free(v->str);
    free(v);
}
const jval *json_get(const jval *o, const char *key) {
    if (!o || o->t != J_OBJ) return NULL;
    for (size_t i = 0; i < o->n; i++)
        if (!strcmp(o->keys[i], key)) return o->items[i];
    return NULL;
}
const jval *json_path(const jval *root, const char *path) {
    char buf[256];
    snprintf(buf, sizeof buf, "%s", path);
    const jval *v = root;
    for (char *tok = strtok(buf, "."); tok && v; tok = strtok(NULL, ".")) v = json_get(v, tok);
    return v;
}
double json_num(const jval *v, double d) { return v && v->t == J_NUM ? v->num : d; }
const char *json_str(const jval *v) { return v && v->t == J_STR ? v->str : NULL; }
