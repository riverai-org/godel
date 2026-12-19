#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_R = 65536, N_S = 65536, RADIX_BINS = 2048, RADIX_MASK = 2047 };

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

static void radix_pass(const uint32_t *restrict src_k, const uint64_t *restrict src_v,
                       uint32_t *restrict dst_k, uint64_t *restrict dst_v,
                       size_t *restrict counts, size_t n, unsigned shift) {
  memset(counts, 0, RADIX_BINS * sizeof(size_t));
  for (size_t i = 0; i < n; i++) counts[(src_k[i] >> shift) & RADIX_MASK]++;
  size_t sum = 0;
  for (size_t b = 0; b < RADIX_BINS; b++) {
    size_t c = counts[b];
    counts[b] = sum;
    sum += c;
  }
  for (size_t i = 0; i < n; i++) {
    uint32_t k = src_k[i];
    size_t pos = counts[(k >> shift) & RADIX_MASK]++;
    dst_k[pos] = k;
    dst_v[pos] = src_v[i];
  }
}

static void merge_join_dups(const uint32_t *restrict rk, const uint64_t *restrict rv, size_t nr,
                            const uint32_t *restrict sk, const uint64_t *restrict sv, size_t ns,
                            uint64_t *restrict out_m, uint64_t *restrict out_a) {
  size_t i = 0, j = 0;
  uint64_t matches = 0, acc = 0;
  while (i < nr && j < ns) {
    uint32_t kr = rk[i], ks = sk[j];
    if (kr < ks) i++;
    else if (ks < kr) j++;
    else {
      size_t ie = i + 1;
      while (ie < nr && rk[ie] == kr) ie++;
      size_t je = j + 1;
      while (je < ns && sk[je] == ks) je++;
      uint64_t mult = (uint64_t)kr | 1ULL;
      for (size_t a = i; a < ie; a++) {
        uint64_t va = rv[a];
        for (size_t b = j; b < je; b++) acc += (va ^ sv[b]) * mult;
      }
      matches += (uint64_t)((ie - i) * (je - j));
      i = ie;
      j = je;
    }
  }
  *out_m = matches;
  *out_a = acc;
}

int main(void) {
  uint32_t *r_k = (uint32_t *)malloc(N_R * sizeof(uint32_t));
  uint64_t *r_v = (uint64_t *)malloc(N_R * sizeof(uint64_t));
  uint32_t *s_k = (uint32_t *)malloc(N_S * sizeof(uint32_t));
  uint64_t *s_v = (uint64_t *)malloc(N_S * sizeof(uint64_t));

  uint64_t rng = 0x570123456789abcdULL;
  for (size_t i = 0; i < N_R; i++) {
    rng = splitmix64(rng); r_k[i] = (uint32_t)(rng & 0x3fffULL);
    rng = splitmix64(rng); r_v[i] = rng;
  }
  for (size_t i = 0; i < N_S; i++) {
    rng = splitmix64(rng); s_k[i] = (uint32_t)(rng & 0x3fffULL);
    rng = splitmix64(rng); s_v[i] = rng;
  }

  uint32_t *rk_a = (uint32_t *)malloc(N_R * sizeof(uint32_t));
  uint64_t *rv_a = (uint64_t *)malloc(N_R * sizeof(uint64_t));
  uint32_t *rk_b = (uint32_t *)malloc(N_R * sizeof(uint32_t));
  uint64_t *rv_b = (uint64_t *)malloc(N_R * sizeof(uint64_t));
  uint32_t *sk_a = (uint32_t *)malloc(N_S * sizeof(uint32_t));
  uint64_t *sv_a = (uint64_t *)malloc(N_S * sizeof(uint64_t));
  uint32_t *sk_b = (uint32_t *)malloc(N_S * sizeof(uint32_t));
  uint64_t *sv_b = (uint64_t *)malloc(N_S * sizeof(uint64_t));
  size_t counts[RADIX_BINS];

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 12; round++) {
    uint32_t tweak = (uint32_t)round * 17U;
    for (size_t i = 0; i < N_R; i++) {
      rk_a[i] = (r_k[i] ^ tweak) & 0x3fffU;
      rv_a[i] = r_v[i] + (uint64_t)round;
    }
    for (size_t i = 0; i < N_S; i++) {
      sk_a[i] = (s_k[i] ^ tweak) & 0x3fffU;
      sv_a[i] = s_v[i];
    }
    radix_pass(rk_a, rv_a, rk_b, rv_b, counts, N_R, 0);
    radix_pass(rk_b, rv_b, rk_a, rv_a, counts, N_R, 11);
    radix_pass(sk_a, sv_a, sk_b, sv_b, counts, N_S, 0);
    radix_pass(sk_b, sv_b, sk_a, sv_a, counts, N_S, 11);
    uint64_t m = 0, a = 0;
    merge_join_dups(rk_a, rv_a, N_R, sk_a, sv_a, N_S, &m, &a);
    checksum = (checksum ^ m ^ a) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0030_sort_merge_join checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(r_k); free(r_v); free(s_k); free(s_v);
  free(rk_a); free(rv_a); free(rk_b); free(rv_b);
  free(sk_a); free(sv_a); free(sk_b); free(sv_b);
  return 0;
}
