#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N = 1000000, CAP = 4096, ROUNDS = 5 };
static const uint64_t EMPTY_KEY = 0xffffffffffffffffULL;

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

static inline size_t hash_key(uint64_t k) {
  return (size_t)((k * 0x9e3779b97f4a7c15ULL) >> 52);
}

static inline void insert_group(uint64_t *restrict t_key,
                                uint64_t *restrict t_sum,
                                uint32_t *restrict t_cnt, size_t cap,
                                uint64_t k, uint64_t v) {
  size_t mask = cap - 1;
  size_t idx = hash_key(k) & mask;
  for (size_t probes = 0; probes < 64; probes++) {
    uint64_t cur = t_key[idx];
    if (cur == k) {
      t_sum[idx] += v;
      t_cnt[idx] += 1;
      return;
    }
    if (cur == EMPTY_KEY) {
      t_key[idx] = k;
      t_sum[idx] = v;
      t_cnt[idx] = 1;
      return;
    }
    idx = (idx + 1) & mask;
  }
}

static void group_by_agg(const uint64_t *restrict keys,
                         const uint64_t *restrict vals,
                         uint64_t *restrict t_key, uint64_t *restrict t_sum,
                         uint32_t *restrict t_cnt, size_t n, size_t cap,
                         uint64_t *restrict out_xr, uint64_t *restrict out_mx) {
  for (size_t i = 0; i < cap; i++) {
    t_key[i] = EMPTY_KEY;
    t_sum[i] = 0;
    t_cnt[i] = 0;
  }
  for (size_t i = 0; i < n; i++) {
    insert_group(t_key, t_sum, t_cnt, cap, keys[i], vals[i]);
  }
  uint64_t acc = 0, mx = 0;
  for (size_t b = 0; b < cap; b++) {
    if (t_cnt[b] > 0) {
      acc ^= (t_key[b] * 31ULL + t_sum[b]);
      if (t_sum[b] > mx) mx = t_sum[b];
    }
  }
  *out_xr = acc;
  *out_mx = mx;
}

int main(void) {
  uint64_t *keys = (uint64_t *)calloc(N, sizeof(uint64_t));
  uint64_t *vals = (uint64_t *)calloc(N, sizeof(uint64_t));
  uint64_t rng = 0x22abcdef12345678ULL;
  for (size_t i = 0; i < N; i++) {
    rng = splitmix64(rng);
    uint64_t k = ((rng & 3ULL) == 0ULL) ? ((rng >> 2) % 64ULL) : ((rng >> 2) % 1500ULL);
    keys[i] = k * 0x9e3779b9ULL;
    vals[i] = ((rng >> 20) & 4095ULL) + 1ULL;
  }
  uint64_t t_key[CAP], t_sum[CAP];
  uint32_t t_cnt[CAP];
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    vals[(r * 131) % N] += 7ULL;
    uint64_t xr = 0, mx = 0;
    group_by_agg(keys, vals, t_key, t_sum, t_cnt, N, CAP, &xr, &mx);
    h = (h ^ xr ^ (mx << 13)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0013_clickbench_group_by checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(keys);
  free(vals);
  return 0;
}
