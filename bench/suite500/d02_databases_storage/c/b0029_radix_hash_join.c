#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_R = 65536, N_S = 131072, PARTS = 64, PART_MASK = 63, HT_CAP = 2048 };
static const uint32_t NONE_IDX = 0xffffffffU;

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

static inline uint64_t key_hash(uint64_t k) {
  return (k * 0x9e3779b97f4a7c15ULL) ^ (k >> 16);
}

static void radix_partition(const uint64_t *restrict src_k, const uint64_t *restrict src_v,
                            size_t n, uint64_t *restrict dst_k, uint64_t *restrict dst_v,
                            size_t *restrict offsets) {
  size_t cursors[PARTS];
  memset(offsets, 0, (PARTS + 1) * sizeof(size_t));
  for (size_t i = 0; i < n; i++) offsets[(key_hash(src_k[i]) & PART_MASK) + 1]++;
  for (size_t p = 0; p < PARTS; p++) {
    offsets[p + 1] += offsets[p];
    cursors[p] = offsets[p];
  }
  for (size_t i = 0; i < n; i++) {
    uint64_t k = src_k[i];
    size_t p = (size_t)(key_hash(k) & PART_MASK);
    size_t pos = cursors[p]++;
    dst_k[pos] = k;
    dst_v[pos] = src_v[i];
  }
}

static void probe_partition(const uint64_t *restrict rk, const uint64_t *restrict rv,
                            size_t r_lo, size_t r_hi,
                            const uint64_t *restrict sk, const uint64_t *restrict sv,
                            size_t s_lo, size_t s_hi,
                            uint32_t *restrict heads, uint32_t *restrict nexts,
                            uint64_t *restrict out_m, uint64_t *restrict out_a) {
  size_t r_len = r_hi - r_lo;
  if (r_len == 0 || s_hi <= s_lo) { *out_m = 0; *out_a = 0; return; }
  const size_t mask = HT_CAP - 1;
  memset(heads, 0xff, HT_CAP * sizeof(uint32_t));
  const uint64_t *restrict rkp = rk + r_lo;
  const uint64_t *restrict rvp = rv + r_lo;
  for (size_t i = 0; i < r_len; i++) {
    size_t b = (size_t)((key_hash(rkp[i]) >> 6) & mask);
    nexts[i] = heads[b];
    heads[b] = (uint32_t)i;
  }
  uint64_t matches = 0, acc = 0;
  for (size_t j = s_lo; j < s_hi; j++) {
    uint64_t k = sk[j];
    uint64_t v = sv[j];
    size_t b = (size_t)((key_hash(k) >> 6) & mask);
    uint32_t cur = heads[b];
    while (cur != NONE_IDX) {
      if (rkp[cur] == k) {
        matches++;
        acc += (rvp[cur] ^ v) * 31ULL;
      }
      cur = nexts[cur];
    }
  }
  *out_m = matches;
  *out_a = acc;
}

int main(void) {
  uint64_t *r_k = (uint64_t *)malloc(N_R * sizeof(uint64_t));
  uint64_t *r_v = (uint64_t *)malloc(N_R * sizeof(uint64_t));
  uint64_t *s_k = (uint64_t *)malloc(N_S * sizeof(uint64_t));
  uint64_t *s_v = (uint64_t *)malloc(N_S * sizeof(uint64_t));

  uint64_t rng = 0x56abcdef01234567ULL;
  for (size_t i = 0; i < N_R; i++) {
    rng = splitmix64(rng); r_k[i] = rng & 0x0000ffffULL;
    rng = splitmix64(rng); r_v[i] = rng;
  }
  for (size_t i = 0; i < N_S; i++) {
    rng = splitmix64(rng); s_k[i] = rng & 0x0001ffffULL;
    rng = splitmix64(rng); s_v[i] = rng;
  }

  uint64_t *pr_k = (uint64_t *)malloc(N_R * sizeof(uint64_t));
  uint64_t *pr_v = (uint64_t *)malloc(N_R * sizeof(uint64_t));
  uint64_t *ps_k = (uint64_t *)malloc(N_S * sizeof(uint64_t));
  uint64_t *ps_v = (uint64_t *)malloc(N_S * sizeof(uint64_t));
  size_t r_off[PARTS + 1], s_off[PARTS + 1];
  uint32_t heads[HT_CAP];
  uint32_t *nexts = (uint32_t *)malloc(N_R * sizeof(uint32_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 10; round++) {
    uint64_t shift = (uint64_t)round * 13ULL;
    r_v[round * 97] += shift;
    radix_partition(r_k, r_v, N_R, pr_k, pr_v, r_off);
    radix_partition(s_k, s_v, N_S, ps_k, ps_v, s_off);
    uint64_t tot_m = 0, tot_a = 0;
    for (size_t p = 0; p < PARTS; p++) {
      uint64_t pm = 0, pa = 0;
      probe_partition(pr_k, pr_v, r_off[p], r_off[p + 1],
                      ps_k, ps_v, s_off[p], s_off[p + 1],
                      heads, nexts, &pm, &pa);
      tot_m += pm;
      tot_a += pa;
    }
    checksum = (checksum ^ tot_m ^ tot_a) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0029_radix_hash_join checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(r_k); free(r_v); free(s_k); free(s_v);
  free(pr_k); free(pr_v); free(ps_k); free(ps_v);
  free(nexts);
  return 0;
}
