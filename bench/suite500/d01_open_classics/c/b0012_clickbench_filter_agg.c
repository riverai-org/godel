#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N = 2000000, ROUNDS = 4 };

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

static void filter_dual_agg(const uint32_t *restrict flags,
                            const uint64_t *restrict bytes,
                            const uint32_t *restrict latency, size_t n,
                            uint32_t min_lat, uint64_t *restrict out_sb,
                            uint64_t *restrict out_ml) {
  uint64_t sb = 0, ml = 0;
  for (size_t i = 0; i < n; i++) {
    if ((flags[i] & 7U) == 2U && latency[i] >= min_lat) {
      sb += bytes[i];
      uint64_t lv = (uint64_t)latency[i];
      if (lv > ml) ml = lv;
    }
  }
  *out_sb = sb;
  *out_ml = ml;
}

static uint64_t weighted_revenue_sum(const uint64_t *restrict bytes,
                                     const uint64_t *restrict weights,
                                     size_t n) {
  uint64_t s = 0;
  for (size_t i = 0; i < n; i++) {
    s += bytes[i] * weights[i];
  }
  return s;
}

int main(void) {
  uint32_t *flags = (uint32_t *)calloc(N, sizeof(uint32_t));
  uint64_t *bytes = (uint64_t *)calloc(N, sizeof(uint64_t));
  uint32_t *latency = (uint32_t *)calloc(N, sizeof(uint32_t));
  uint64_t *weights = (uint64_t *)calloc(N, sizeof(uint64_t));
  uint64_t rng = 0x21c11cb300001234ULL;
  for (size_t i = 0; i < N; i++) {
    rng = splitmix64(rng);
    flags[i] = (uint32_t)(rng & 31ULL);
    bytes[i] = ((rng >> 5) & 65535ULL) + 64ULL;
    latency[i] = (uint32_t)((rng >> 21) & 4095ULL);
    weights[i] = ((rng >> 33) & 15ULL) + 1ULL;
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    uint32_t min_lat = (uint32_t)(500 + r * 200);
    uint64_t sb = 0, ml = 0;
    filter_dual_agg(flags, bytes, latency, N, min_lat, &sb, &ml);
    uint64_t rev = weighted_revenue_sum(bytes, weights, N);
    h = (h ^ sb ^ (ml << 20) ^ rev) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0012_clickbench_filter_agg checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(flags);
  free(bytes);
  free(latency);
  free(weights);
  return 0;
}
