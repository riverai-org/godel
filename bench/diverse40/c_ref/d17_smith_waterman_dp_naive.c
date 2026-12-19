#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N = 1024, ROUNDS = 8 };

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

static uint64_t smith_waterman_naive(const uint8_t *restrict a,
                                     const uint8_t *restrict b,
                                     int32_t *restrict prev,
                                     int32_t *restrict curr, size_t n) {
  for (size_t j = 0; j <= n; j++) {
    prev[j] = 0;
    curr[j] = 0;
  }
  int32_t best = 0;
  uint64_t sum_max = 0;
  for (size_t i = 0; i < n; i++) {
    uint8_t ai = a[i];
    curr[0] = 0;
    int32_t row_max = 0;
    for (size_t j = 0; j < n; j++) {
      int32_t sc = (ai == b[j]) ? 3 : -3;
      int32_t diag = prev[j] + sc;
      int32_t up = prev[j + 1] - 2;
      int32_t left = curr[j] - 2;
      int32_t v = diag > 0 ? diag : 0;
      if (up > v) v = up;
      if (left > v) v = left;
      curr[j + 1] = v;
      if (v > row_max) row_max = v;
    }
    if (row_max > best) best = row_max;
    sum_max += (uint64_t)(int64_t)row_max;
    for (size_t j = 0; j <= n; j++) prev[j] = curr[j];
  }
  return ((uint64_t)(int64_t)best << 32) ^ sum_max;
}

int main(void) {
  uint8_t a[N], b[N];
  int32_t prev[N + 1], curr[N + 1];
  uint64_t rng = 0x17deadbeef987654ULL;
  for (size_t i = 0; i < N; i++) {
    rng = splitmix64(rng);
    a[i] = (uint8_t)(rng & 3ULL);
    b[i] = (uint8_t)((rng >> 2) & 3ULL);
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    a[(r * 97) % N] = (uint8_t)(r & 3U);
    b[(r * 131) % N] = (uint8_t)((r + 1U) & 3U);
    uint64_t res = smith_waterman_naive(a, b, prev, curr, N);
    h = (h ^ res) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d17_smith_waterman_dp_naive checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
