#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N = 256, TILE = 16, NTILES = 16, ROUNDS = 3 };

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
      if (i == j) dist[i * n + j] = 0;
      else {
        rng = splitmix64(rng);
        dist[i * n + j] = ((rng & 7ULL) < 3ULL) ? (int32_t)((rng >> 3) % 50ULL) + 1 : 100000;
      }
    }
  }
}

static inline void fw_tile(int32_t *restrict dist, size_t bi, size_t bj, size_t bk) {
  size_t i0 = bi * TILE, j0 = bj * TILE, k0 = bk * TILE;
  for (size_t k = 0; k < TILE; k++) {
    size_t krow = (k0 + k) * N + j0;
    for (size_t i = 0; i < TILE; i++) {
      size_t irow = (i0 + i) * N;
      int32_t dik = dist[irow + k0 + k];
      size_t ij_base = irow + j0;
      for (size_t j = 0; j < TILE; j++) {
        int32_t cand = dik + dist[krow + j];
        if (cand < dist[ij_base + j]) dist[ij_base + j] = cand;
      }
    }
  }
}

static void floyd_warshall_tiled(int32_t *restrict dist) {
  for (size_t bk = 0; bk < NTILES; bk++) {
    fw_tile(dist, bk, bk, bk);
    for (size_t t = 0; t < NTILES; t++) {
      if (t != bk) {
        fw_tile(dist, bk, t, bk);
        fw_tile(dist, t, bk, bk);
      }
    }
    for (size_t bi = 0; bi < NTILES; bi++) {
      if (bi != bk) {
        for (size_t bj = 0; bj < NTILES; bj++) {
          if (bj != bk) fw_tile(dist, bi, bj, bk);
        }
      }
    }
  }
}

int main(void) {
  int32_t *dist = (int32_t *)calloc(N * N, sizeof(int32_t));
  uint64_t total_hash = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    init_graph(dist, N, 0x02deadbeef000001ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    floyd_warshall_tiled(dist);
    for (size_t idx = 0; idx < N * N; idx++) {
      total_hash = (total_hash ^ (uint64_t)(int64_t)dist[idx]) * 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0019_tiled_floyd_warshall checksum=%llu ns=%llu\n",
         (unsigned long long)total_hash, (unsigned long long)(t1 - t0));
  free(dist);
  return 0;
}
