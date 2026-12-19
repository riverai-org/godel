#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { PAGE_CAP = 8, MAX_PRIMARY = 16384, MAX_PAGES = 32768, N_INS = 49152, N_GET = 131072 };
static const uint32_t NONE_PG = 0xffffffffU;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline size_t lh_hash(uint64_t k) {
  return (size_t)((k * 0x9e3779b97f4a7c15ULL) >> 24);
}

typedef struct {
  uint32_t *buckets;
  uint8_t *pg_cnt;
  uint32_t *pg_next;
  uint64_t *pg_keys;
  uint64_t *pg_vals;
  uint64_t tmp_k[256];
  uint64_t tmp_v[256];
  size_t num_pages, level, split_ptr, num_buckets, item_count;
} LinearHash;

static inline uint32_t lh_alloc_page(LinearHash *restrict lh) {
  size_t id = lh->num_pages++;
  lh->pg_cnt[id] = 0;
  lh->pg_next[id] = NONE_PG;
  return (uint32_t)id;
}

static void lh_reset(LinearHash *restrict lh) {
  lh->num_pages = 0;
  lh->level = 6;
  lh->split_ptr = 0;
  lh->num_buckets = 64;
  lh->item_count = 0;
  for (size_t b = 0; b < 64; b++) lh->buckets[b] = lh_alloc_page(lh);
}

static inline size_t lh_bucket_of(const LinearHash *restrict lh, uint64_t k) {
  size_t h = lh_hash(k);
  size_t b = h & (((size_t)1 << lh->level) - 1);
  if (b < lh->split_ptr) return h & (((size_t)1 << (lh->level + 1)) - 1);
  return b;
}

static bool lh_append(LinearHash *restrict lh, size_t b, uint64_t k, uint64_t v) {
  size_t pg = lh->buckets[b];
  for (;;) {
    size_t base = pg * PAGE_CAP;
    size_t cnt = lh->pg_cnt[pg];
    for (size_t i = 0; i < cnt; i++) {
      if (lh->pg_keys[base + i] == k) { lh->pg_vals[base + i] = v; return false; }
    }
    if (cnt < PAGE_CAP) {
      lh->pg_keys[base + cnt] = k;
      lh->pg_vals[base + cnt] = v;
      lh->pg_cnt[pg] = (uint8_t)(cnt + 1);
      return true;
    }
    uint32_t nxt = lh->pg_next[pg];
    if (nxt == NONE_PG) {
      uint32_t np = lh_alloc_page(lh);
      lh->pg_next[pg] = np;
      lh->pg_keys[(size_t)np * PAGE_CAP] = k;
      lh->pg_vals[(size_t)np * PAGE_CAP] = v;
      lh->pg_cnt[np] = 1;
      return true;
    }
    pg = nxt;
  }
}

static void lh_do_split(LinearHash *restrict lh) {
  size_t old_b = lh->split_ptr;
  size_t new_b = lh->num_buckets++;
  lh->buckets[new_b] = lh_alloc_page(lh);

  size_t total = 0;
  uint32_t pg = lh->buckets[old_b];
  while (pg != NONE_PG) {
    size_t base = (size_t)pg * PAGE_CAP;
    size_t cnt = lh->pg_cnt[pg];
    for (size_t i = 0; i < cnt && total < 256; i++) {
      lh->tmp_k[total] = lh->pg_keys[base + i];
      lh->tmp_v[total] = lh->pg_vals[base + i];
      total++;
    }
    pg = lh->pg_next[pg];
  }

  size_t head_p = lh->buckets[old_b];
  lh->pg_cnt[head_p] = 0;
  lh->pg_next[head_p] = NONE_PG;

  size_t mask_hi = ((size_t)1 << (lh->level + 1)) - 1;
  for (size_t i = 0; i < total; i++) {
    lh_append(lh, lh_hash(lh->tmp_k[i]) & mask_hi, lh->tmp_k[i], lh->tmp_v[i]);
  }
  lh->split_ptr++;
  if (lh->split_ptr == ((size_t)1 << lh->level)) {
    lh->level++;
    lh->split_ptr = 0;
  }
}

static void lh_insert(LinearHash *restrict lh, uint64_t k, uint64_t v) {
  if (lh_append(lh, lh_bucket_of(lh, k), k, v)) {
    lh->item_count++;
    if (lh->item_count > lh->num_buckets * 6 && lh->num_buckets < MAX_PRIMARY) lh_do_split(lh);
  }
}

static inline uint64_t lh_get(const LinearHash *restrict lh, uint64_t k) {
  uint32_t pg = lh->buckets[lh_bucket_of(lh, k)];
  while (pg != NONE_PG) {
    size_t base = (size_t)pg * PAGE_CAP;
    size_t cnt = lh->pg_cnt[pg];
    for (size_t i = 0; i < cnt; i++) if (lh->pg_keys[base + i] == k) return lh->pg_vals[base + i];
    pg = lh->pg_next[pg];
  }
  return 0ULL;
}

int main(void) {
  uint64_t *ins_k = (uint64_t *)malloc(N_INS * sizeof(uint64_t));
  uint64_t *ins_v = (uint64_t *)malloc(N_INS * sizeof(uint64_t));
  uint64_t *get_k = (uint64_t *)malloc(N_GET * sizeof(uint64_t));

  uint64_t rng = 0x6811a06811a00001ULL;
  for (size_t i = 0; i < N_INS; i++) {
    rng = splitmix64(rng); ins_k[i] = rng;
    rng = splitmix64(rng); ins_v[i] = rng;
  }
  for (size_t i = 0; i < N_GET; i++) {
    rng = splitmix64(rng);
    get_k[i] = ((i & 1) == 0) ? ins_k[(size_t)rng % N_INS] : rng;
  }

  LinearHash lh = {
    .buckets = (uint32_t *)malloc(MAX_PRIMARY * sizeof(uint32_t)),
    .pg_cnt = (uint8_t *)malloc(MAX_PAGES),
    .pg_next = (uint32_t *)malloc(MAX_PAGES * sizeof(uint32_t)),
    .pg_keys = (uint64_t *)malloc(MAX_PAGES * PAGE_CAP * sizeof(uint64_t)),
    .pg_vals = (uint64_t *)malloc(MAX_PAGES * PAGE_CAP * sizeof(uint64_t)),
  };

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 3; round++) {
    lh_reset(&lh);
    uint64_t delta = (uint64_t)round * 0x22334455ULL;
    for (size_t i = 0; i < N_INS; i++) lh_insert(&lh, ins_k[i] ^ delta, ins_v[i] + delta);
    uint64_t acc = 0;
    for (size_t i = 0; i < N_GET; i++) acc = (acc * 31ULL) ^ lh_get(&lh, get_k[i] ^ delta);
    checksum = (checksum ^ acc ^ (uint64_t)lh.num_buckets ^ ((uint64_t)lh.num_pages << 16)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0035_linear_hashing checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(lh.buckets); free(lh.pg_cnt); free(lh.pg_next); free(lh.pg_keys); free(lh.pg_vals);
  free(ins_k); free(ins_v); free(get_k);
  return 0;
}
