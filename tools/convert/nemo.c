/* Reads NVIDIA NeMo checkpoints (.nemo) without Python. A .nemo file is a tar archive; its model_weights.ckpt member
 * is a PyTorch zip archive whose data.pkl pickles a state dict of tensors stored in separate zip members. Only the
 * pickle opcodes torch.save emits for a state dict are supported. */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "convert.h"

static const uint8_t *nm_map;
static size_t nm_len;

typedef struct {
    char name[160];
    const uint8_t *data;
    size_t size;
} member;

static member *zip_ent;
static int zip_n;

typedef struct {
    char name[128];
    int dtype; /* 0 f32, 1 f16, 2 bf16, 3 i64 */
    int ndim;
    long shape[4], stride[4], offset;
    const uint8_t *data;
} tensor;

static tensor *tens;
static int n_tens, cap_tens;

static uint64_t rd(const uint8_t *p, int n) {
    uint64_t v = 0;
    for (int i = n - 1; i >= 0; i--) v = v << 8 | p[i];
    return v;
}

static size_t octal(const char *s, int n) {
    size_t v = 0;
    for (int i = 0; i < n && s[i]; i++)
        if (s[i] >= '0' && s[i] <= '7') v = v * 8 + (size_t)(s[i] - '0');
    return v;
}

/* Find a tar member whose name ends with suffix. */
static const uint8_t *tar_find(const char *suffix, size_t *size) {
    const size_t sl = strlen(suffix);
    for (size_t off = 0; off + 512 <= nm_len;) {
        const char *h = (const char *)nm_map + off;
        if (!h[0]) break;
        char name[256];
        snprintf(name, sizeof name, "%.155s%s%.100s", h + 345, h[345] ? "/" : "", h);
        const size_t sz = octal(h + 124, 12), nl = strlen(name);
        if (h[156] != '5' && nl >= sl && !strcmp(name + nl - sl, suffix)) {
            if (off + 512 + sz > nm_len) die("truncated archive member %s", name);
            *size = sz;
            return nm_map + off + 512;
        }
        off += 512 + ((sz + 511) & ~(size_t)511);
    }
    return NULL;
}

static void zip_open(const uint8_t *z, size_t len) {
    long e = (long)len - 22;
    while (e >= 0 && rd(z + e, 4) != 0x06054b50) e--;
    if (e < 0) die("%s", "model_weights.ckpt is not a zip archive");
    uint64_t n = rd(z + e + 10, 2), cd = rd(z + e + 16, 4);
    if (e >= 20 && rd(z + e - 20, 4) == 0x07064b50) {
        const uint64_t z64 = rd(z + e - 12, 8);
        n = rd(z + z64 + 32, 8);
        cd = rd(z + z64 + 48, 8);
    }
    zip_ent = calloc(n, sizeof *zip_ent);
    for (uint64_t i = 0, p = cd; i < n; i++) {
        if (rd(z + p, 4) != 0x02014b50) die("%s", "bad zip central directory");
        const int method = (int)rd(z + p + 10, 2), nl = (int)rd(z + p + 28, 2), xl = (int)rd(z + p + 30, 2),
                  cl = (int)rd(z + p + 32, 2);
        uint64_t csize = rd(z + p + 20, 4), usize = rd(z + p + 24, 4), loff = rd(z + p + 42, 4);
        for (const uint8_t *x = z + p + 46 + nl; x < z + p + 46 + nl + xl;) {
            const int id = (int)rd(x, 2), sz = (int)rd(x + 2, 2);
            if (id == 1) {
                const uint8_t *f = x + 4;
                if (usize == 0xFFFFFFFF) { usize = rd(f, 8); f += 8; }
                if (csize == 0xFFFFFFFF) { csize = rd(f, 8); f += 8; }
                if (loff == 0xFFFFFFFF) loff = rd(f, 8);
            }
            x += 4 + sz;
        }
        member *m = &zip_ent[zip_n++];
        snprintf(m->name, sizeof m->name, "%.*s", nl, (const char *)z + p + 46);
        if (method != 0) die("compressed zip member %s is not supported", m->name);
        m->data = z + loff + 30 + rd(z + loff + 26, 2) + rd(z + loff + 28, 2);
        m->size = usize;
        if (m->data + m->size > z + len) die("truncated zip member %s", m->name);
        p += 46 + (uint64_t)nl + (uint64_t)xl + (uint64_t)cl;
    }
}

static const member *zip_find(const char *suffix) {
    const size_t sl = strlen(suffix);
    for (int i = 0; i < zip_n; i++) {
        const size_t nl = strlen(zip_ent[i].name);
        if (nl >= sl && !strcmp(zip_ent[i].name + nl - sl, suffix)) return &zip_ent[i];
    }
    return NULL;
}

/* Pickle machine. Objects live in a pool and are never freed; a state dict needs a few thousand. */
enum { O_NONE, O_INT, O_STR, O_TUPLE, O_GLOBAL, O_DICT, O_STORAGE, O_TENSOR, O_MARK };
typedef struct obj {
    int t;
    long i;
    char *s;
    struct obj **v;
    int n;
} obj;

static obj *mk(int t) {
    obj *o = calloc(1, sizeof *o);
    o->t = t;
    return o;
}

static obj *tuple_from(obj **items, int n) {
    obj *o = mk(O_TUPLE);
    o->v = malloc((size_t)(n ? n : 1) * sizeof *o->v);
    memcpy(o->v, items, (size_t)n * sizeof *o->v);
    o->n = n;
    return o;
}

static void add_tensor(const char *name, const obj *t) {
    if (n_tens == cap_tens) {
        cap_tens = cap_tens ? cap_tens * 2 : 1024;
        tens = realloc(tens, (size_t)cap_tens * sizeof *tens);
    }
    tensor *x = &tens[n_tens++];
    memset(x, 0, sizeof *x);
    snprintf(x->name, sizeof x->name, "%s", name);
    const obj *args = t->v[0], *st = args->v[0], *size = args->v[2], *stride = args->v[3];
    const char *ty = st->v[1]->s, *key = st->v[2]->s;
    x->dtype = strstr(ty, "BFloat16") ? 2 : strstr(ty, "Half") ? 1 : strstr(ty, "Long") ? 3 : strstr(ty, "Float") ? 0 : -1;
    x->offset = args->v[1]->i;
    x->ndim = size->n;
    if (x->ndim > 4) die("tensor %s has more than 4 dimensions", name);
    for (int i = 0; i < x->ndim; i++) {
        x->shape[i] = size->v[i]->i;
        x->stride[i] = stride->v[i]->i;
    }
    char suffix[64];
    snprintf(suffix, sizeof suffix, "/data/%s", key);
    const member *m = zip_find(suffix);
    if (!m) die("missing storage for %s", name);
    x->data = m->data;
}

static void unpickle(const uint8_t *p, size_t len) {
    const uint8_t *end = p + len;
    int sp = 0, cap = 1 << 16, memo_n = 1 << 16;
    obj **stack = malloc((size_t)cap * sizeof *stack), **memo = calloc((size_t)memo_n, sizeof *memo);
    obj *root = NULL;
#define PUSH(o) do { if (sp == cap) die("%s", "pickle stack overflow"); stack[sp++] = (o); } while (0)
#define POP() (sp ? stack[--sp] : (die("%s", "pickle stack underflow"), (obj *)NULL))
    while (p < end) {
        const int op = *p++;
        switch (op) {
        case 0x80: p++; break;                          /* PROTO */
        case 0x95: p += 8; break;                       /* FRAME */
        case '(': PUSH(mk(O_MARK)); break;              /* MARK */
        case '}': PUSH(mk(O_DICT)); break;              /* EMPTY_DICT */
        case ']': case ')': PUSH(tuple_from(NULL, 0)); break; /* EMPTY_LIST, EMPTY_TUPLE */
        case 'N': PUSH(mk(O_NONE)); break;
        case 0x88: case 0x89: { obj *o = mk(O_INT); o->i = op == 0x88; PUSH(o); break; }
        case 'K': { obj *o = mk(O_INT); o->i = p[0]; p += 1; PUSH(o); break; }
        case 'M': { obj *o = mk(O_INT); o->i = (long)rd(p, 2); p += 2; PUSH(o); break; }
        case 'J': { obj *o = mk(O_INT); o->i = (int32_t)rd(p, 4); p += 4; PUSH(o); break; }
        case 0x8a: { /* LONG1 */
            const int n = *p++;
            obj *o = mk(O_INT);
            o->i = n ? (long)rd(p, n) : 0;
            if (n && n < 8 && (p[n - 1] & 0x80)) o->i -= 1L << (8 * n);
            p += n;
            PUSH(o);
            break;
        }
        case 'G': { obj *o = mk(O_INT); p += 8; PUSH(o); break; } /* BINFLOAT, value unused */
        case 'X': case 0x8c: { /* BINUNICODE, SHORT_BINUNICODE */
            const size_t n = op == 'X' ? (size_t)rd(p, 4) : p[0];
            p += op == 'X' ? 4 : 1;
            obj *o = mk(O_STR);
            o->s = strndup((const char *)p, n);
            p += n;
            PUSH(o);
            break;
        }
        case 'c': { /* GLOBAL module\nname\n */
            const char *a = (const char *)p, *nl1 = memchr(a, '\n', (size_t)(end - p));
            const char *nl2 = memchr(nl1 + 1, '\n', (size_t)(end - (const uint8_t *)nl1 - 1));
            obj *o = mk(O_GLOBAL);
            o->s = malloc((size_t)(nl2 - a) + 1);
            snprintf(o->s, (size_t)(nl2 - a) + 1, "%.*s.%.*s", (int)(nl1 - a), a, (int)(nl2 - nl1 - 1), nl1 + 1);
            p = (const uint8_t *)nl2 + 1;
            PUSH(o);
            break;
        }
        case 'q': memo[p[0]] = stack[sp - 1]; p += 1; break;            /* BINPUT */
        case 'r': {                                                      /* LONG_BINPUT */
            const uint64_t i = rd(p, 4);
            if (i >= (uint64_t)memo_n) die("%s", "pickle memo index out of range");
            memo[i] = stack[sp - 1];
            p += 4;
            break;
        }
        case 0x94: die("%s", "unsupported pickle opcode MEMOIZE"); break;
        case 'h': PUSH(memo[p[0]]); p += 1; break;                      /* BINGET */
        case 'j': PUSH(memo[rd(p, 4)]); p += 4; break;                  /* LONG_BINGET */
        case 0x85: case 0x86: case 0x87: {                               /* TUPLE1..3 */
            const int n = op - 0x84;
            obj *items[3];
            for (int i = n - 1; i >= 0; i--) items[i] = POP();
            PUSH(tuple_from(items, n));
            break;
        }
        case 't': case 'l': case 'e': case 'u': { /* TUPLE, LIST, APPENDS, SETITEMS: all take items down to MARK */
            int m = sp - 1;
            while (m >= 0 && stack[m]->t != O_MARK) m--;
            if (m < 0) die("%s", "pickle mark not found");
            obj **items = stack + m + 1;
            const int n = sp - m - 1;
            sp = m;
            if (op == 't' || op == 'l') PUSH(tuple_from(items, n));
            else if (op == 'u') {
                obj *d = stack[sp - 1];
                for (int i = 0; i + 1 < n; i += 2)
                    if (d == root && items[i]->t == O_STR && items[i + 1]->t == O_TENSOR) add_tensor(items[i]->s, items[i + 1]);
            }
            break;
        }
        case 'a': POP(); break;                                          /* APPEND */
        case 's': {                                                      /* SETITEM */
            obj *v = POP(), *k = POP();
            if (stack[sp - 1] == root && k->t == O_STR && v->t == O_TENSOR) add_tensor(k->s, v);
            break;
        }
        case 'b': POP(); break;                                          /* BUILD: attribute state, unused */
        case 'Q': { obj *pid = POP(), *o = mk(O_STORAGE); o->v = pid->v; o->n = pid->n; PUSH(o); break; } /* BINPERSID */
        case 'R': {                                                      /* REDUCE */
            obj *args = POP(), *fn = POP(), *o;
            if (fn->t == O_GLOBAL && !strcmp(fn->s, "torch._utils._rebuild_tensor_v2")) {
                o = mk(O_TENSOR);
                o->v = malloc(sizeof *o->v);
                o->v[0] = args;
                o->n = 1;
            } else if (fn->t == O_GLOBAL && !strcmp(fn->s, "torch._utils._rebuild_parameter")) o = args->v[0];
            else if (fn->t == O_GLOBAL && !strcmp(fn->s, "collections.OrderedDict")) {
                o = mk(O_DICT);
                if (!root) root = o;
            } else o = mk(O_NONE);
            PUSH(o);
            break;
        }
        case '.': free(stack); free(memo); return;                      /* STOP */
        default: die("unsupported pickle opcode in data.pkl%s", ""); break;
        }
    }
    die("%s", "data.pkl ended without STOP");
#undef PUSH
#undef POP
}

void nemo_open(const char *path) {
    const int fd = open(path, O_RDONLY);
    struct stat sb;
    if (fd < 0 || fstat(fd, &sb)) die("cannot open %s", path);
    nm_len = (size_t)sb.st_size;
    nm_map = mmap(NULL, nm_len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (nm_map == MAP_FAILED) die("cannot map %s", path);
    size_t n;
    const uint8_t *ck = tar_find("model_weights.ckpt", &n);
    if (!ck) die("%s has no model_weights.ckpt", path);
    zip_open(ck, n);
    const member *pk = zip_find("/data.pkl");
    if (!pk) die("%s", "model_weights.ckpt has no data.pkl");
    unpickle(pk->data, pk->size);
}

const char *nemo_text(const char *suffix, size_t *len) { return (const char *)tar_find(suffix, len); }

static const tensor *find_tensor(const char *name) {
    for (int i = 0; i < n_tens; i++)
        if (!strcmp(tens[i].name, name)) return &tens[i];
    return NULL;
}

int nemo_has(const char *name) { return find_tensor(name) != NULL; }

int nemo_shape(const char *name, int dim) {
    const tensor *t = find_tensor(name);
    if (!t) die("missing tensor %s", name);
    return dim < t->ndim ? (int)t->shape[dim] : 1;
}

float *nemo_get(const char *name, size_t expect) {
    const tensor *t = find_tensor(name);
    if (!t) die("missing tensor %s", name);
    size_t n = 1;
    long contiguous = 1;
    for (int i = t->ndim - 1; i >= 0; i--) {
        if (t->shape[i] > 1 && t->stride[i] != contiguous) die("tensor %s is not contiguous", name);
        contiguous *= t->shape[i];
        n *= (size_t)t->shape[i];
    }
    if (expect && n != expect) die("unexpected size for %s", name);
    float *o = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        const size_t j = (size_t)t->offset + i;
        if (t->dtype == 0) memcpy(&o[i], t->data + 4 * j, 4);
        else if (t->dtype == 1) { __fp16 h; memcpy(&h, t->data + 2 * j, 2); o[i] = (float)h; }
        else if (t->dtype == 2) { uint32_t u = (uint32_t)rd(t->data + 2 * j, 2) << 16; memcpy(&o[i], &u, 4); }
        else die("tensor %s has an unsupported dtype", name);
    }
    return o;
}

void nemo_close(void) { munmap((void *)nm_map, nm_len); }
