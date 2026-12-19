#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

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

static void init_graph(int32_t *restrict dist, size_t n, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < n; j++) {
      if (i == j) {
        dist[i * n + j] = 0;
      } else {
        rng = splitmix64(rng);
        int32_t w = ((rng & 7ULL) < 3ULL) ? (int32_t)((rng >> 3) % 50ULL) + 1 : 100000;
        dist[i * n + j] = w;
      }
    }
  }
}

static void floyd_warshall_naive(int32_t *restrict dist, size_t n) {
  for (size_t k = 0; k < n; k++) {
    size_t kn = k * n;
    for (size_t i = 0; i < n; i++) {
      size_t in_off = i * n;
      int32_t dik = dist[in_off + k];
      for (size_t j = 0; j < n; j++) {
        int32_t cand = dik + dist[kn + j];
        if (cand < dist[in_off + j]) {
          dist[in_off + j] = cand;
        }
      }
    }
  }
}

int main(void) {
  const size_t n = 256;
  const size_t rounds = 3;
  int32_t *dist = (int32_t *)calloc(n * n, sizeof(int32_t));
  uint64_t total_hash = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < rounds; r++) {
    init_graph(dist, n, 0x02deadbeef000001ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    floyd_warshall_naive(dist, n);
    for (size_t idx = 0; idx < n * n; idx++) {
      total_hash = (total_hash ^ (uint64_t)(int64_t)dist[idx]) * 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d02_floyd_warshall_naive checksum=%llu ns=%llu\n",
         (unsigned long long)total_hash, (unsigned long long)(t1 - t0));
  free(dist);
  return 0;
}
