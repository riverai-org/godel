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

static uint64_t bfs_topdown_naive(const size_t *restrict row_ptr,
                                  const uint32_t *restrict col_idx,
                                  int32_t *restrict depth,
                                  uint32_t *restrict queue,
                                  size_t n, size_t src) {
  for (size_t i = 0; i < n; i++) depth[i] = -1;
  depth[src] = 0;
  queue[0] = (uint32_t)src;
  size_t head = 0, tail = 1;
  while (head < tail && head < n) {
    size_t u = (size_t)queue[head++];
    if (u < n) {
      int32_t du = depth[u] + 1;
      size_t lo = row_ptr[u];
      size_t hi = row_ptr[u + 1];
      for (size_t e = lo; e < hi; e++) {
        size_t v = (size_t)col_idx[e];
        if (v < n && depth[v] < 0) {
          depth[v] = du;
          if (tail < n) {
            queue[tail++] = (uint32_t)v;
          }
        }
      }
    }
  }
  uint64_t acc = 0;
  for (size_t i = 0; i < n; i++) {
    acc += (uint64_t)(int64_t)(depth[i] + 2) * ((uint64_t)i + 1ULL);
  }
  return acc;
}

int main(void) {
  const size_t n = 65536;
  const size_t num_sources = 16;
  size_t *row_ptr = (size_t *)calloc(n + 1, sizeof(size_t));
  uint64_t rng = 0x08beef0011223344ULL;
  size_t total_edges = 0;
  for (size_t u = 0; u < n; u++) {
    row_ptr[u] = total_edges;
    rng = splitmix64(rng);
    total_edges += (u % 256 == 0) ? 48 : (size_t)(rng % 9ULL) + 6;
  }
  row_ptr[n] = total_edges;
  uint32_t *col_idx = (uint32_t *)calloc(total_edges, sizeof(uint32_t));
  for (size_t u = 0; u < n; u++) {
    size_t lo = row_ptr[u];
    size_t hi = row_ptr[u + 1];
    for (size_t e = lo; e < hi; e++) {
      rng = splitmix64(rng);
      uint32_t v;
      if (e == lo) v = (uint32_t)((u + 1) % n);
      else if ((rng & 3ULL) == 0ULL) v = (uint32_t)((rng >> 2) % 4096ULL);
      else v = (uint32_t)((rng >> 2) % (uint64_t)n);
      col_idx[e] = v;
    }
  }
  int32_t *depth = (int32_t *)calloc(n, sizeof(int32_t));
  uint32_t *queue = (uint32_t *)calloc(n, sizeof(uint32_t));
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t s = 0; s < num_sources; s++) {
    size_t src = (s * 4093) % n;
    uint64_t acc = bfs_topdown_naive(row_ptr, col_idx, depth, queue, n, src);
    h = (h ^ acc) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d08_bfs_frontier_naive checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(row_ptr);
  free(col_idx);
  free(depth);
  free(queue);
  return 0;
}
