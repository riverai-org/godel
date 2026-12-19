#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  ROUNDS = 200,
  QUERIES_PER_ROUND = 1000,
  STRIDE = 12,
  SCRATCH_WORDS = 12288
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

static uint64_t *build_scratch_96k(uint64_t seed, const uint64_t *restrict prev) {
  uint64_t *v = (uint64_t *)malloc(SCRATCH_WORDS * sizeof(uint64_t));
  if (!v) abort();
  uint64_t st = seed;
  for (size_t i = 0; i < SCRATCH_WORDS; i++) {
    st = (st * 0x517cc1b727220a95ULL + (uint64_t)i) ^ (prev[i] >> 9);
    v[i] = st;
  }
  return v;
}

int main(void) {
  uint64_t *prev = (uint64_t *)malloc(SCRATCH_WORDS * sizeof(uint64_t));
  if (!prev) abort();
  uint64_t rng = 0x48c10c4012345678ULL;
  for (size_t i = 0; i < SCRATCH_WORDS; i++) {
    rng = splitmix64(rng + (uint64_t)i);
    prev[i] = rng;
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t mono_ok = 0;
  uint64_t t0 = clock_ns();
  uint64_t last_t = t0;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t seed = splitmix64(h ^ (uint64_t)r);
    uint64_t *cur = build_scratch_96k(seed, prev);
    uint64_t round_acc = 0;
    for (size_t q = 0; q < QUERIES_PER_ROUND; q++) {
      size_t base = q * STRIDE;
      uint64_t csum = 0;
      for (size_t k = 0; k < STRIDE; k++) {
        uint64_t x = cur[base + k];
        csum += x ^ (x >> 11);
      }
      round_acc += csum;
      uint64_t t_now = clock_ns();
      if (t_now >= last_t) {
        mono_ok++;
      }
      last_t = t_now;
    }
    uint64_t tail_sum = 0;
    for (size_t i = QUERIES_PER_ROUND * STRIDE; i < SCRATCH_WORDS; i++) {
      tail_sum += cur[i];
    }
    h = (h ^ round_acc ^ (tail_sum << 5)) * 0x100000001b3ULL;
    free(prev);
    prev = cur;
  }
  uint64_t t1 = clock_ns();
  uint64_t final_h = (h ^ (mono_ok * 0x9e3779b97f4a7c15ULL)) * 0x100000001b3ULL;
  printf("RESULT d48_monotonic_clock_interleave checksum=%llu ns=%llu\n",
         (unsigned long long)final_h, (unsigned long long)(t1 - t0));
  free(prev);
  return 0;
}
