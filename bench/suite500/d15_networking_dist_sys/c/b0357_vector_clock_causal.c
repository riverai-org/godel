#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  N_REPLICAS = 16,
  N_KEYS = 256,
  MAX_SIBLINGS = 8,
  REL_EQ = 0,
  REL_BEFORE = 1,
  REL_AFTER = 2,
  REL_CONCURRENT = 3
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

typedef struct {
  uint32_t node_vc[N_REPLICAS * N_REPLICAS];
  uint32_t sib_vc[N_KEYS * MAX_SIBLINGS * N_REPLICAS];
  uint64_t sib_val[N_KEYS * MAX_SIBLINGS];
  uint8_t sib_len[N_KEYS];
  uint32_t tmp_vc[N_REPLICAS];
  uint64_t cmp_before;
  uint64_t cmp_after;
  uint64_t cmp_conc;
  uint64_t cmp_eq;
  uint64_t pruned;
} VersionStore;

static inline uint8_t compare_vc_with_tmp(const VersionStore *restrict st, size_t sib_base) {
  const uint32_t *restrict a = st->tmp_vc;
  const uint32_t *restrict b = st->sib_vc + sib_base;
  bool lt = false, gt = false;
  for (size_t i = 0; i < N_REPLICAS; i++) {
    if (a[i] < b[i]) lt = true;
    else if (a[i] > b[i]) gt = true;
  }
  if (lt && gt) return REL_CONCURRENT;
  if (lt) return REL_BEFORE;
  if (gt) return REL_AFTER;
  return REL_EQ;
}

static inline void gossip_merge_nodes(VersionStore *restrict st, size_t src, size_t dst) {
  const uint32_t *restrict s = st->node_vc + src * N_REPLICAS;
  uint32_t *restrict d = st->node_vc + dst * N_REPLICAS;
  for (size_t i = 0; i < N_REPLICAS; i++) {
    if (s[i] > d[i]) d[i] = s[i];
  }
  d[dst]++;
}

static uint64_t put_version(VersionStore *restrict st, size_t key, size_t writer, uint64_t val) {
  uint32_t *restrict w = st->node_vc + writer * N_REPLICAS;
  w[writer]++;
  for (size_t i = 0; i < N_REPLICAS; i++) st->tmp_vc[i] = w[i];

  size_t kbase_sib = key * MAX_SIBLINGS;
  size_t len = st->sib_len[key];
  size_t i = 0;
  while (i < len) {
    size_t sbase = (kbase_sib + i) * N_REPLICAS;
    uint8_t rel = compare_vc_with_tmp(st, sbase);
    if (rel == REL_BEFORE) {
      st->cmp_before++;
      return 0;
    } else if (rel == REL_EQ) {
      st->cmp_eq++;
      return 0;
    } else if (rel == REL_AFTER) {
      st->cmp_after++;
      len--;
      if (i < len) {
        size_t tbase = (kbase_sib + len) * N_REPLICAS;
        for (size_t c = 0; c < N_REPLICAS; c++) st->sib_vc[sbase + c] = st->sib_vc[tbase + c];
        st->sib_val[kbase_sib + i] = st->sib_val[kbase_sib + len];
      }
      st->pruned++;
    } else {
      st->cmp_conc++;
      i++;
    }
  }
  if (len == MAX_SIBLINGS) {
    uint64_t merged_val = val;
    for (size_t s = 0; s < MAX_SIBLINGS; s++) {
      const uint32_t *restrict sb = st->sib_vc + (kbase_sib + s) * N_REPLICAS;
      for (size_t c = 0; c < N_REPLICAS; c++) {
        if (sb[c] > st->tmp_vc[c]) st->tmp_vc[c] = sb[c];
      }
      merged_val = (merged_val * 31ULL) ^ st->sib_val[kbase_sib + s];
    }
    st->tmp_vc[writer]++;
    uint32_t *restrict dst0 = st->sib_vc + kbase_sib * N_REPLICAS;
    for (size_t c = 0; c < N_REPLICAS; c++) {
      dst0[c] = st->tmp_vc[c];
      w[c] = st->tmp_vc[c];
    }
    st->sib_val[kbase_sib] = merged_val;
    st->sib_len[key] = 1;
    return merged_val;
  }
  uint32_t *restrict dst = st->sib_vc + (kbase_sib + len) * N_REPLICAS;
  for (size_t c = 0; c < N_REPLICAS; c++) dst[c] = st->tmp_vc[c];
  st->sib_val[kbase_sib + len] = val;
  st->sib_len[key] = (uint8_t)(len + 1);
  return val;
}

int main(void) {
  VersionStore *store = (VersionStore *)calloc(1, sizeof(VersionStore));
  uint64_t rng = 0x71600716c0cc0716ULL;

  uint64_t t0 = clock_ns();
  const size_t n_ops = 300000;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t op = 0; op < n_ops; op++) {
    rng = splitmix64(rng);
    uint64_t action = rng & 7ULL;
    if (action < 3ULL) {
      size_t src = (size_t)(rng >> 8) & (N_REPLICAS - 1);
      size_t dst = (size_t)(rng >> 16) & (N_REPLICAS - 1);
      if (src != dst) gossip_merge_nodes(store, src, dst);
    } else {
      size_t key = (size_t)(rng >> 8) & (N_KEYS - 1);
      size_t writer = (size_t)(rng >> 16) & (N_REPLICAS - 1);
      uint64_t res = put_version(store, key, writer, rng ^ (uint64_t)op);
      checksum = (checksum ^ res ^ ((uint64_t)store->sib_len[key] << 12)) * 0x100000001b3ULL;
    }
  }
  checksum = (checksum ^ store->cmp_before ^ (store->cmp_after << 10) ^
              (store->cmp_conc << 20) ^ (store->pruned << 30)) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0357_vector_clock_causal checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(store);
  return 0;
}
