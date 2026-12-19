#include "mini_kv.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct kv_slot {
    kv_id_t key;
    kv_val_t val;
    bool occupied;
};

struct kv_store {
    uint32_t capacity;
    uint32_t flags;
    size_t count;
    struct kv_slot *slots;
};

kv_store_t *kv_open(uint32_t capacity, uint32_t flags) {
    if (capacity == 0 || capacity > KV_MAX_CAPACITY) {
        return NULL;
    }
    kv_store_t *s = (kv_store_t *)calloc(1, sizeof(kv_store_t));
    if (!s) {
        return NULL;
    }
    s->slots = (struct kv_slot *)calloc(capacity, sizeof(struct kv_slot));
    if (!s->slots) {
        free(s);
        return NULL;
    }
    s->capacity = capacity;
    s->flags = flags;
    s->count = 0;
    return s;
}

void kv_close(kv_store_t *store) {
    if (!store) {
        return;
    }
    free(store->slots);
    free(store);
}

kv_status_t kv_put(kv_handle_t store, kv_id_t key, kv_val_t val) {
    if (!store) {
        return KV_ERR_BAD_ARG;
    }
    for (uint32_t i = 0; i < store->capacity; i++) {
        if (store->slots[i].occupied && store->slots[i].key == key) {
            store->slots[i].val = val;
            return KV_OK;
        }
    }
    for (uint32_t i = 0; i < store->capacity; i++) {
        if (!store->slots[i].occupied) {
            store->slots[i].occupied = true;
            store->slots[i].key = key;
            store->slots[i].val = val;
            store->count++;
            return KV_CREATED;
        }
    }
    return KV_ERR_FULL;
}

kv_status_t kv_get(const kv_store_t *restrict store, kv_id_t key, int64_t *out_val) {
    if (!store || !out_val) {
        return KV_ERR_BAD_ARG;
    }
    for (uint32_t i = 0; i < store->capacity; i++) {
        if (store->slots[i].occupied && store->slots[i].key == key) {
            *out_val = store->slots[i].val;
            return KV_OK;
        }
    }
    return KV_ERR_NOT_FOUND;
}

size_t kv_count(const kv_store_t *store) {
    return store ? store->count : 0;
}

uint32_t kv_version_magic(void) {
    return KV_MAGIC;
}

double kv_load_factor(const kv_store_t *store, double weight) {
    if (!store || store->capacity == 0) {
        return 0.0;
    }
    return ((double)store->count / (double)store->capacity) * weight;
}

float kv_mix_score(float a, float b, float bias) {
    return a * b + bias;
}

uint32_t kv_crc32_buf(const uint8_t *buf, size_t len) {
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)buf[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = (crc & 1U) ? 0xEDB88320U : 0U;
            crc = (crc >> 1) ^ mask;
        }
    }
    return crc ^ 0xFFFFFFFFU;
}

int64_t *kv_alloc_i64_buf(size_t count) {
    return (int64_t *)calloc(count > 0 ? count : 1, sizeof(int64_t));
}

uint8_t *kv_alloc_u8_buf(size_t count) {
    return (uint8_t *)calloc(count > 0 ? count : 1, sizeof(uint8_t));
}

void kv_free_buf(void *ptr) {
    free(ptr);
}

int64_t kv_buf_read_i64(const int64_t *buf, size_t idx) {
    return buf ? buf[idx] : 0;
}

void kv_buf_write_u8(uint8_t *buf, size_t idx, uint8_t val) {
    if (buf) {
        buf[idx] = val;
    }
}

int32_t kv_match(int32_t match, int32_t type, int32_t in) {
    return match * 100 + type * 10 + in;
}

int32_t kv_unnamed_add(int32_t a, int32_t b) {
    return a + b;
}

void kv_report_pass(uint64_t kv_cnt, uint32_t crc, uint32_t img_sum) {
    printf("BINDGEN_E2E_PASS: kv_count=%llu crc=0x%08x img_sum=%u\n",
           (unsigned long long)kv_cnt, crc, img_sum);
}
