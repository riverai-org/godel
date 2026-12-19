#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { BUCKET_CAP = 16, MAX_DIR = 32768, MAX_BUCKETS = 16384, N_INS = 49152, N_GET = 131072 };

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

static inline uint64_t eh_hash(uint64_t k) {
  return (k * 0x9e3779b97f4a7c15ULL) ^ (k >> 21);
}

typedef struct {
  uint32_t *dir;
  size_t global_depth;
  uint8_t *local_depth;
  uint8_t *count;
  uint64_t *keys;
  uint64_t *vals;
  size_t num_buckets;
} ExtHash;

static void eh_reset(ExtHash *restrict eh) {
  eh->global_depth = 1;
  eh->num_buckets = 2;
  eh->dir[0] = 0; eh->dir[1] = 1;
  eh->local_depth[0] = 1; eh->local_depth[1] = 1;
  eh->count[0] = 0; eh->count[1] = 0;
}

static void eh_split_bucket(ExtHash *restrict eh, size_t dir_idx, size_t b_id) {
  size_t old_ld = eh->local_depth[b_id];
  if (old_ld == eh->global_depth) {
    size_t old_sz = (size_t)1 << eh->global_depth;
    for (size_t i = 0; i < old_sz; i++) eh->dir[old_sz + i] = eh->dir[i];
    eh->global_depth++;
  }
  size_t new_ld = old_ld + 1;
  size_t nb = eh->num_buckets++;
  eh->local_depth[b_id] = (uint8_t)new_ld;
  eh->local_depth[nb] = (uint8_t)new_ld;
  eh->count[nb] = 0;

  size_t bit = (size_t)1 << old_ld;
  size_t base_pat = dir_idx & (bit - 1);
  size_t dir_sz = (size_t)1 << eh->global_depth;
  for (size_t d = base_pat | bit; d < dir_sz; d += (bit << 1)) eh->dir[d] = (uint32_t)nb;

  size_t bbase = b_id * BUCKET_CAP, nbase = nb * BUCKET_CAP;
  size_t old_cnt = eh->count[b_id];
  size_t keep = 0, moved = 0;
  for (size_t i = 0; i < old_cnt; i++) {
    uint64_t k = eh->keys[bbase + i], v = eh->vals[bbase + i];
    if ((eh_hash(k) & bit) != 0) {
      eh->keys[nbase + moved] = k; eh->vals[nbase + moved] = v; moved++;
    } else {
      eh->keys[bbase + keep] = k; eh->vals[bbase + keep] = v; keep++;
    }
  }
  eh->count[b_id] = (uint8_t)keep;
  eh->count[nb] = (uint8_t)moved;
}

static void eh_insert(ExtHash *restrict eh, uint64_t k, uint64_t v) {
  size_t h = (size_t)eh_hash(k);
  for (size_t retry = 0; retry < 16; retry++) {
    size_t di = h & (((size_t)1 << eh->global_depth) - 1);
    size_t b = eh->dir[di];
    size_t base = b * BUCKET_CAP;
    size_t cnt = eh->count[b];
    for (size_t i = 0; i < cnt; i++) {
      if (eh->keys[base + i] == k) { eh->vals[base + i] = v; return; }
    }
    if (cnt < BUCKET_CAP) {
      eh->keys[base + cnt] = k; eh->vals[base + cnt] = v; eh->count[b] = (uint8_t)(cnt + 1);
      return;
    }
    if (eh->global_depth >= 15 && eh->local_depth[b] >= 15) return;
    eh_split_bucket(eh, di, b);
  }
}

static inline uint64_t eh_get(const ExtHash *restrict eh, uint64_t k) {
  size_t b = eh->dir[(size_t)eh_hash(k) & (((size_t)1 << eh->global_depth) - 1)];
  size_t base = b * BUCKET_CAP;
  size_t cnt = eh->count[b];
  for (size_t i = 0; i < cnt; i++) if (eh->keys[base + i] == k) return eh->vals[base + i];
  return 0ULL;
}

int main(void) {
  uint64_t *ins_k = (uint64_t *)malloc(N_INS * sizeof(uint64_t));
  uint64_t *ins_v = (uint64_t *)malloc(N_INS * sizeof(uint64_t));
  uint64_t *get_k = (uint64_t *)malloc(N_GET * sizeof(uint64_t));

  uint64_t rng = 0x67e1d10067e1d101ULL;
  for (size_t i = 0; i < N_INS; i++) {
    rng = splitmix64(rng); ins_k[i] = rng;
    rng = splitmix64(rng); ins_v[i] = rng;
  }
  for (size_t i = 0; i < N_GET; i++) {
    rng = splitmix64(rng);
    get_k[i] = ((i & 1) == 0) ? ins_k[(size_t)rng % N_INS] : rng;
  }

  ExtHash eh = {
    .dir = (uint32_t *)calloc(MAX_DIR, sizeof(uint32_t)),
    .global_depth = 1,
    .local_depth = (uint8_t *)calloc(MAX_BUCKETS, 1),
    .count = (uint8_t *)calloc(MAX_BUCKETS, 1),
    .keys = (uint64_t *)malloc(MAX_BUCKETS * BUCKET_CAP * sizeof(uint64_t)),
    .vals = (uint64_t *)malloc(MAX_BUCKETS * BUCKET_CAP * sizeof(uint64_t)),
    .num_buckets = 2,
  };

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 4; round++) {
    eh_reset(&eh);
    uint64_t delta = (uint64_t)round * 0x11223344ULL;
    for (size_t i = 0; i < N_INS; i++) eh_insert(&eh, ins_k[i] ^ delta, ins_v[i] + delta);
    uint64_t acc = 0;
    for (size_t i = 0; i < N_GET; i++) acc = (acc * 31ULL) ^ eh_get(&eh, get_k[i] ^ delta);
    checksum = (checksum ^ acc ^ (uint64_t)eh.num_buckets ^ ((uint64_t)eh.global_depth << 20)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0034_extendible_hashing checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(eh.dir); free(eh.local_depth); free(eh.count); free(eh.keys); free(eh.vals);
  free(ins_k); free(ins_v); free(get_k);
  return 0;
}
