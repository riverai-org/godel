#pragma once
#ifndef CABI_DEMO_H
#define CABI_DEMO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CABI_API __attribute__((visibility("default")))

#define CABI_MAGIC 0xCAFE1234U
#define CABI_LABEL_LEN 8
#define CABI_ERR_BAD (-7)
#define CABI_FLAG_A (1U << 0)
#define CABI_FLAG_B (1U << 2)
#define CABI_FLAG_ALL (CABI_FLAG_A | CABI_FLAG_B)

typedef int64_t cabi_id_t;
typedef uint32_t cabi_flags_t;
typedef int64_t (*cabi_unary_fn)(int64_t);
typedef struct cabi_engine cabi_engine_t;

typedef enum cabi_kind {
    CABI_KIND_NONE = 0,
    CABI_KIND_SCALAR = 1,
    CABI_KIND_VECTOR = 2,
    CABI_KIND_ERR = -1,
} cabi_kind_t;

// Small 16-byte integer struct (2 GP regs on AAPCS64 & SysV AMD64)
typedef struct {
    int32_t a;
    int64_t b;
} PairI32;

// Large 32-byte mixed-padding struct (indirect sret on AAPCS64 & SysV AMD64)
typedef struct {
    uint8_t tag;
    uint64_t id;
    uint16_t flags;
    uint32_t crc;
    int64_t payload;
} BigRecord;

// Homogeneous Floating-point Aggregate: 3 x f32 (s0..s2 on AAPCS64)
typedef struct {
    float x;
    float y;
    float z;
} Vec3f;

// Homogeneous Floating-point Aggregate: 2 x f64 (d0..d1 on AAPCS64, xmm0..xmm1 on SysV)
typedef struct {
    double re;
    double im;
} Complex64;

// Nested @[repr(C)] struct with typedef and enum fields
typedef struct {
    PairI32 pair;
    cabi_kind_t kind;
    cabi_flags_t flags;
} TaggedPair;

// Struct with fixed-size array (used via pointer; by-value skipped cleanly)
typedef struct {
    uint32_t magic;
    uint8_t label[CABI_LABEL_LEN];
} WireHeader;

// Unsupported C constructs (must be skipped cleanly without breaking check/fmt/lint)
union cabi_raw_u {
    int64_t i;
    double d;
};

struct cabi_bitfield_s {
    uint32_t low : 3;
    uint32_t high : 5;
};

// External C global variables
extern int64_t my_c_counter;
extern const uint64_t my_c_magic;
CABI_API extern int64_t my_c_scale;
extern int64_t (*my_c_hook)(int64_t);

// Variadic C functions
CABI_API int64_t my_sum_varargs(int count, ...);
CABI_API int my_fmt_buf(char *buf, size_t cap, const char *fmt, ...);

// By-value @[repr(C)] struct parameters and return values
CABI_API PairI32 pair_add(PairI32 p, int32_t da, int64_t db);
CABI_API BigRecord big_transform(BigRecord r, uint8_t dtag, int64_t dpayload);
CABI_API Vec3f vec3f_scale_add(Vec3f v, float s, Vec3f bias);
CABI_API Complex64 complex_mul(Complex64 a, Complex64 b);
CABI_API TaggedPair tagged_pair_bump(TaggedPair tp, int32_t da);

// >8 argument stack-overflow C function
CABI_API int64_t sum10_i64(int64_t a0, int64_t a1, int64_t a2, int64_t a3, int64_t a4,
                           int64_t a5, int64_t a6, int64_t a7, int64_t a8, int64_t a9);

// Function-pointer parameters and return types (inline, typedef, and qsort-style)
CABI_API int64_t apply_cb(int64_t x, int64_t (*fn)(int64_t));
CABI_API int64_t apply_typedef_cb(int64_t x, cabi_unary_fn fn);
CABI_API int64_t (*pick_unary_cb(int kind))(int64_t);
CABI_API cabi_unary_fn pick_typedef_cb(int kind);
CABI_API void sort_i64_with_cmp(int64_t *arr, size_t n, int (*cmp)(const void *, const void *));
CABI_API int (*get_i64_cmp(int descending))(const void *, const void *);

// Opaque pointers, const char* strings, fixed-array param decay, and global helper
CABI_API cabi_engine_t *engine_new(const char *name);
CABI_API uint32_t engine_name_len(const cabi_engine_t *eng);
CABI_API void engine_free(cabi_engine_t *eng);
CABI_API uint32_t checksum_fixed_arr(const uint8_t data[CABI_LABEL_LEN], size_t n);
CABI_API int64_t counter_add(int64_t delta);
CABI_API uint32_t wire_header_magic(const WireHeader *hdr);

// Pointer to union is still representable as u64; by-value union / long double / array-struct / f32-variadic skipped cleanly
CABI_API union cabi_raw_u *ptr_to_union_ok(void);
CABI_API union cabi_raw_u unsupported_union_ret(int x);
CABI_API long double unsupported_ldbl(long double x);
CABI_API WireHeader unsupported_arr_struct_byval(WireHeader h);
CABI_API int unsupported_var_f32(float prefix, ...);

#ifdef __cplusplus
}
#endif

#endif /* CABI_DEMO_H */
