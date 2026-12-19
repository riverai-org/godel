#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  ROUNDS = 100,
  INIT_CAP = 4096,
  MAX_CAP = 65536,
  INSERTS_PER_ROUND = 36000
};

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

static inline size_t slot_index(uint64_t k, size_t mask) {
  return (size_t)((k * 0x9e3779b97f4a7c15ULL) >> 32) & mask;
}

static bool insert_kv(uint64_t *restrict tbl, size_t cap, uint64_t k, uint64_t v) {
  size_t mask = cap - 1;
  size_t idx = slot_index(k, mask);
  for (size_t probes = 0; probes < cap; probes++) {
    size_t off = idx * 2;
    uint64_t cur = tbl[off];
    if (cur == 0) {
      tbl[off] = k;
      tbl[off + 1] = v;
      return true;
    }
    if (cur == k) {
      tbl[off + 1] += v;
      return false;
    }
    idx = (idx + 1) & mask;
  }
  return false;
}

static uint64_t lookup_kv(const uint64_t *restrict tbl, size_t cap, uint64_t k) {
  size_t mask = cap - 1;
  size_t idx = slot_index(k, mask);
  for (size_t probes = 0; probes < 64; probes++) {
    size_t off = idx * 2;
    uint64_t cur = tbl[off];
    if (cur == 0) return 0;
    if (cur == k) return tbl[off + 1];
    idx = (idx + 1) & mask;
  }
  return 0;
}

static uint64_t *rehash_table(const uint64_t *restrict old_tbl, size_t old_cap, size_t new_cap) {
  uint64_t *nt = (uint64_t *)calloc(new_cap * 2, sizeof(uint64_t));
  if (!nt) abort();
  for (size_t i = 0; i < old_cap; i++) {
    uint64_t k = old_tbl[i * 2];
    if (k != 0) {
      insert_kv(nt, new_cap, k, old_tbl[i * 2 + 1]);
    }
  }
  return nt;
}

int main(void) {
  uint64_t *prev_tbl = (uint64_t *)calloc(MAX_CAP * 2, sizeof(uint64_t));
  if (!prev_tbl) abort();
  size_t prev_cap = MAX_CAP;
  uint64_t init_rng = 0x430a540012345678ULL;
  for (size_t i = 0; i < 8192; i++) {
    init_rng = splitmix64(init_rng ^ (uint64_t)i);
    uint64_t k = init_rng | 1ULL;
    insert_kv(prev_tbl, MAX_CAP, k, (uint64_t)i + 7ULL);
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    size_t cap = INIT_CAP;
    uint64_t *tbl = (uint64_t *)calloc(cap * 2, sizeof(uint64_t));
    if (!tbl) abort();
    size_t count = 0;
    uint64_t rng = splitmix64(h ^ (uint64_t)r);
    for (size_t i = 0; i < INSERTS_PER_ROUND; i++) {
      if (count * 10 >= cap * 7 && cap < MAX_CAP) {
        size_t next_cap = cap * 2;
        uint64_t *nt = rehash_table(tbl, cap, next_cap);
        free(tbl);
        tbl = nt;
        cap = next_cap;
      }
      rng = splitmix64(rng + (uint64_t)i);
      uint64_t k = (rng & 0xffffffffffffULL) | 1ULL;
      uint64_t pv = lookup_kv(prev_tbl, prev_cap, k);
      uint64_t v = ((rng >> 16) ^ pv) + 1ULL;
      if (insert_kv(tbl, cap, k, v)) {
        count++;
      }
    }
    uint64_t sum_v = 0, xor_v = 0;
    for (size_t i = 0; i < cap * 2; i++) {
      uint64_t x = tbl[i];
      sum_v += x;
      xor_v ^= (x >> 9);
    }
    h = (h ^ sum_v ^ (xor_v << 11) ^ (uint64_t)count ^ (uint64_t)cap) * 0x100000001b3ULL;
    free(prev_tbl);
    prev_tbl = tbl;
    prev_cap = cap;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d43_hashmap_rehash_storm checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(prev_tbl);
  return 0;
}
