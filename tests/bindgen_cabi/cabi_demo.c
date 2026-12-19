#include "cabi_demo.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct cabi_engine {
    char name[64];
    uint32_t len;
};

static int64_t cb_square(int64_t x) {
    return x * x;
}

static int64_t cb_double_plus_one(int64_t x) {
    return x * 2 + 1;
}

static int64_t cb_negate(int64_t x) {
    return -x;
}

static int cmp_i64_asc(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a;
    int64_t y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

static int cmp_i64_desc(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a;
    int64_t y = *(const int64_t *)b;
    return (y > x) - (y < x);
}

int64_t my_c_counter = 1000;
const uint64_t my_c_magic = 0xDEADBEEFCAFE0001ULL;
int64_t my_c_scale = 7;
int64_t (*my_c_hook)(int64_t) = cb_negate;

int64_t my_sum_varargs(int count, ...) {
    va_list ap;
    va_start(ap, count);
    int64_t total = 0;
    for (int i = 0; i < count; i++) {
        total += va_arg(ap, int64_t);
    }
    va_end(ap);
    return total;
}

int my_fmt_buf(char *buf, size_t cap, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
    return n;
}

PairI32 pair_add(PairI32 p, int32_t da, int64_t db) {
    PairI32 r;
    r.a = p.a + da;
    r.b = p.b + db;
    return r;
}

BigRecord big_transform(BigRecord r, uint8_t dtag, int64_t dpayload) {
    BigRecord out;
    out.tag = (uint8_t)(r.tag + dtag);
    out.id = r.id * 3ULL + (uint64_t)r.flags;
    out.flags = (uint16_t)(r.flags + 5U);
    out.crc = r.crc ^ 0x00FF00FFU;
    out.payload = r.payload + dpayload;
    return out;
}

Vec3f vec3f_scale_add(Vec3f v, float s, Vec3f bias) {
    Vec3f out;
    out.x = v.x * s + bias.x;
    out.y = v.y * s + bias.y;
    out.z = v.z * s + bias.z;
    return out;
}

Complex64 complex_mul(Complex64 a, Complex64 b) {
    Complex64 out;
    out.re = a.re * b.re - a.im * b.im;
    out.im = a.re * b.im + a.im * b.re;
    return out;
}

TaggedPair tagged_pair_bump(TaggedPair tp, int32_t da) {
    TaggedPair out = tp;
    out.pair.a += da;
    out.pair.b += (int64_t)tp.flags;
    out.kind = CABI_KIND_VECTOR;
    out.flags |= CABI_FLAG_B;
    return out;
}

int64_t sum10_i64(int64_t a0, int64_t a1, int64_t a2, int64_t a3, int64_t a4,
                  int64_t a5, int64_t a6, int64_t a7, int64_t a8, int64_t a9) {
    return a0 * 1 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5
         + a5 * 6 + a6 * 7 + a7 * 8 + a8 * 9 + a9 * 10;
}

int64_t apply_cb(int64_t x, int64_t (*fn)(int64_t)) {
    return fn ? fn(x) : -1;
}

int64_t apply_typedef_cb(int64_t x, cabi_unary_fn fn) {
    return fn ? fn(x) : -1;
}

int64_t (*pick_unary_cb(int kind))(int64_t) {
    if (kind == 1) return cb_square;
    if (kind == 2) return cb_double_plus_one;
    return cb_negate;
}

cabi_unary_fn pick_typedef_cb(int kind) {
    return pick_unary_cb(kind);
}

void sort_i64_with_cmp(int64_t *arr, size_t n, int (*cmp)(const void *, const void *)) {
    if (arr && n > 1 && cmp) {
        qsort(arr, n, sizeof(int64_t), cmp);
    }
}

int (*get_i64_cmp(int descending))(const void *, const void *) {
    return descending ? cmp_i64_desc : cmp_i64_asc;
}

cabi_engine_t *engine_new(const char *name) {
    cabi_engine_t *e = (cabi_engine_t *)calloc(1, sizeof(cabi_engine_t));
    if (!e) return NULL;
    if (name) {
        size_t n = strlen(name);
        if (n >= sizeof(e->name)) n = sizeof(e->name) - 1;
        memcpy(e->name, name, n);
        e->name[n] = '\0';
        e->len = (uint32_t)n;
    }
    return e;
}

uint32_t engine_name_len(const cabi_engine_t *eng) {
    return eng ? eng->len : 0U;
}

void engine_free(cabi_engine_t *eng) {
    free(eng);
}

uint32_t checksum_fixed_arr(const uint8_t data[CABI_LABEL_LEN], size_t n) {
    uint32_t acc = 0;
    for (size_t i = 0; i < n; i++) {
        acc = acc * 31U + (uint32_t)data[i];
    }
    return acc;
}

int64_t counter_add(int64_t delta) {
    my_c_counter += delta * my_c_scale;
    return my_c_counter;
}

uint32_t wire_header_magic(const WireHeader *hdr) {
    return hdr ? hdr->magic : 0U;
}

union cabi_raw_u *ptr_to_union_ok(void) {
    static union cabi_raw_u slot = { .i = 0x11223344 };
    return &slot;
}
