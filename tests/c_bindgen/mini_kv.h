#pragma once
#ifndef MINI_KV_H
#define MINI_KV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Multi-line header comment:
   Realistic C key-value store & telemetry library header
   for end-to-end validation of `godel bindgen`. */

#ifdef __cplusplus
extern "C" {
#endif

// Visibility macro (must be skipped cleanly by declaration parser)
#define KV_API __attribute__((visibility("default")))

// Integer, hex, negative, and bitmask constants
#define KV_MAX_CAPACITY 256
#define KV_MAGIC 0x4B563031U
#define KV_ERR_NOMEM (-10)
#define KV_TAG_LEN 8
#define KV_FLAG_PERSIST (1U << 0)
#define KV_FLAG_CRC (1U << 1)
#define KV_FLAG_ALL (KV_FLAG_PERSIST | KV_FLAG_CRC)

// Function-like macro (must be ignored cleanly)
#define KV_MIN(a, b) ((a) < (b) ? (a) : (b))

// Typedef chains & opaque store handles
typedef uint64_t kv_key_t;
typedef kv_key_t kv_id_t;
typedef int64_t kv_val_t;
typedef struct kv_store kv_store_t;
typedef struct kv_store *kv_handle_t;

// Enum with explicit, sequential, and negative values (plus trailing comma)
typedef enum kv_status {
    KV_OK = 0,
    KV_CREATED,
    KV_ERR_NOT_FOUND = -1,
    KV_ERR_FULL = -2,
    KV_ERR_BAD_ARG = -3,
} kv_status_t;

// Struct with `#define`-bound fixed array
typedef struct kv_header {
    uint32_t magic;
    uint16_t version;
    uint16_t flags;
    uint8_t tag[KV_TAG_LEN];
} kv_header_t;

// Struct with Godel reserved keyword field names (`type`, `match`, `in`)
struct kv_entry {
    kv_id_t key;
    kv_val_t value;
    uint32_t type;
    uint32_t match;
    uint32_t in;
    bool active;
    const char *label;
};

// Packed wire struct
typedef struct __attribute__((packed)) kv_wire_tag {
    uint8_t kind;
    uint32_t crc;
} kv_wire_tag_t;

// Inline header helper (must NOT be emitted as @[extern_c])
static inline uint32_t kv_inline_helper(uint32_t x) {
    return x + 1U;
}

// Variadic function (must be skipped cleanly with a comment)
KV_API int kv_debug_log(const char *fmt, ...);

// External C API prototypes
KV_API kv_store_t *kv_open(uint32_t capacity, uint32_t flags);
KV_API void kv_close(kv_store_t *store);
KV_API kv_status_t kv_put(kv_handle_t store, kv_id_t key, kv_val_t val);
KV_API kv_status_t kv_get(const kv_store_t *restrict store, kv_id_t key, int64_t *out_val);
KV_API size_t kv_count(const kv_store_t *store);
KV_API uint32_t kv_version_magic(void);
KV_API double kv_load_factor(const kv_store_t *store, double weight);
KV_API float kv_mix_score(float a, float b, float bias);
KV_API uint32_t kv_crc32_buf(const uint8_t *buf, size_t len);
KV_API int64_t *kv_alloc_i64_buf(size_t count);
KV_API uint8_t *kv_alloc_u8_buf(size_t count);
KV_API void kv_free_buf(void *ptr);
KV_API int64_t kv_buf_read_i64(const int64_t *buf, size_t idx);
KV_API void kv_buf_write_u8(uint8_t *buf, size_t idx, uint8_t val);
KV_API int32_t kv_match(int32_t match, int32_t type, int32_t in);
KV_API int32_t kv_unnamed_add(int32_t, int32_t);
KV_API void kv_report_pass(uint64_t kv_cnt, uint32_t crc, uint32_t img_sum);

#ifdef __cplusplus
}
#endif

#endif /* MINI_KV_H */
