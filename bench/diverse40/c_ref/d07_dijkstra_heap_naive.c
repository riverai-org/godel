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

static size_t heap_push(uint32_t *restrict h_dist, uint32_t *restrict h_node,
                        size_t h_len, uint32_t d, uint32_t u) {
  size_t pos = h_len;
  h_dist[pos] = d;
  h_node[pos] = u;
  while (pos > 0) {
    size_t parent = (pos - 1) >> 1;
    if (h_dist[parent] <= h_dist[pos]) break;
    uint32_t td = h_dist[parent], tn = h_node[parent];
    h_dist[parent] = h_dist[pos];
    h_node[parent] = h_node[pos];
    h_dist[pos] = td;
    h_node[pos] = tn;
    pos = parent;
  }
  return h_len + 1;
}

static size_t heap_pop(uint32_t *restrict h_dist, uint32_t *restrict h_node,
                       size_t h_len) {
  size_t new_len = h_len - 1;
  if (new_len == 0) return 0;
  h_dist[0] = h_dist[new_len];
  h_node[0] = h_node[new_len];
  size_t pos = 0;
  while (pos < new_len) {
    size_t left = pos * 2 + 1;
    if (left >= new_len) break;
    size_t right = left + 1;
    size_t best = left;
    if (right < new_len && h_dist[right] < h_dist[left]) best = right;
    if (h_dist[pos] <= h_dist[best]) break;
    uint32_t td = h_dist[pos], tn = h_node[pos];
    h_dist[pos] = h_dist[best];
    h_node[pos] = h_node[best];
    h_dist[best] = td;
    h_node[best] = tn;
    pos = best;
  }
  return new_len;
}

static uint64_t dijkstra_naive(const size_t *restrict row_ptr,
                               const uint32_t *restrict col_idx,
                               const uint32_t *restrict weights,
                               uint32_t *restrict dist,
                               uint32_t *restrict h_dist,
                               uint32_t *restrict h_node,
                               size_t n, size_t src) {
  const uint32_t INF_DIST = 0x3fffffffU;
  for (size_t i = 0; i < n; i++) dist[i] = INF_DIST;
  dist[src] = 0;
  size_t h_len = heap_push(h_dist, h_node, 0, 0, (uint32_t)src);
  size_t steps = 0;
  const size_t max_steps = 262144;
  while (h_len > 0 && steps < max_steps) {
    steps++;
    uint32_t du = h_dist[0];
    size_t u = (size_t)h_node[0];
    h_len = heap_pop(h_dist, h_node, h_len);
    if (u < n && du == dist[u]) {
      size_t lo = row_ptr[u];
      size_t hi = row_ptr[u + 1];
      for (size_t e = lo; e < hi; e++) {
        size_t v = (size_t)col_idx[e];
        uint32_t nd = du + weights[e];
        if (v < n && nd < dist[v]) {
          dist[v] = nd;
          if (h_len < 262144) {
            h_len = heap_push(h_dist, h_node, h_len, nd, (uint32_t)v);
          }
        }
      }
    }
  }
  uint64_t acc = 0;
  for (size_t i = 0; i < n; i++) {
    acc += (uint64_t)dist[i] * ((uint64_t)i + 1ULL);
  }
  return acc;
}

int main(void) {
  const size_t n = 32768;
  const size_t heap_cap = 262144;
  const size_t num_sources = 6;
  size_t *row_ptr = (size_t *)calloc(n + 1, sizeof(size_t));
  uint64_t rng = 0x07cafe0000123456ULL;
  size_t total_edges = 0;
  for (size_t u = 0; u < n; u++) {
    row_ptr[u] = total_edges;
    rng = splitmix64(rng);
    total_edges += (size_t)(rng % 5ULL) + 4;
  }
  row_ptr[n] = total_edges;
  uint32_t *col_idx = (uint32_t *)calloc(total_edges, sizeof(uint32_t));
  uint32_t *weights = (uint32_t *)calloc(total_edges, sizeof(uint32_t));
  for (size_t u = 0; u < n; u++) {
    size_t lo = row_ptr[u];
    size_t hi = row_ptr[u + 1];
    for (size_t e = lo; e < hi; e++) {
      rng = splitmix64(rng);
      uint32_t v = (e == lo) ? (uint32_t)((u + 1) % n) : (uint32_t)(rng % (uint64_t)n);
      uint32_t w = (uint32_t)((rng >> 20) % 200ULL) + 1U;
      col_idx[e] = v;
      weights[e] = w;
    }
  }
  uint32_t *dist = (uint32_t *)calloc(n, sizeof(uint32_t));
  uint32_t *h_dist = (uint32_t *)calloc(heap_cap, sizeof(uint32_t));
  uint32_t *h_node = (uint32_t *)calloc(heap_cap, sizeof(uint32_t));
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t s = 0; s < num_sources; s++) {
    size_t src = (s * 4999) % n;
    uint64_t acc = dijkstra_naive(row_ptr, col_idx, weights, dist, h_dist, h_node, n, src);
    h = (h ^ acc) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d07_dijkstra_heap_naive checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(row_ptr);
  free(col_idx);
  free(weights);
  free(dist);
  free(h_dist);
  free(h_node);
  return 0;
}
