#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { MAX_W = 64, RING_SZ = 65 };
static const uint32_t INF = 0x3fffffffU;
static const uint32_t NONE = 0xffffffffU;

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

typedef struct {
  size_t n;
  size_t m;
  uint32_t *row_ptr;
  uint32_t *col_idx;
  uint32_t *weights;
} CsrGraph;

static CsrGraph build_small_weight(size_t rows, size_t cols, size_t extra, uint64_t seed) {
  size_t n = rows * cols;
  size_t cap = n * (4 + extra);
  uint32_t *eu = (uint32_t *)malloc(cap * sizeof(uint32_t));
  uint32_t *ev = (uint32_t *)malloc(cap * sizeof(uint32_t));
  uint32_t *ew = (uint32_t *)malloc(cap * sizeof(uint32_t));
  uint32_t *deg = (uint32_t *)calloc(n, sizeof(uint32_t));
  size_t elen = 0;
  uint64_t rng = seed;
  for (size_t r = 0; r < rows; r++) {
    for (size_t c = 0; c < cols; c++) {
      size_t u = r * cols + c;
      if (c + 1 < cols) {
        rng = splitmix64(rng);
        uint32_t w = (uint32_t)((rng & 31ULL) + 1ULL);
        eu[elen] = (uint32_t)u;
        ev[elen] = (uint32_t)(u + 1);
        ew[elen++] = w;
        deg[u]++;
        eu[elen] = (uint32_t)(u + 1);
        ev[elen] = (uint32_t)u;
        ew[elen++] = (uint32_t)(((rng >> 6) & 31ULL) + 1ULL);
        deg[u + 1]++;
      }
      if (r + 1 < rows) {
        rng = splitmix64(rng);
        uint32_t w = (uint32_t)((rng & 31ULL) + 1ULL);
        eu[elen] = (uint32_t)u;
        ev[elen] = (uint32_t)(u + cols);
        ew[elen++] = w;
        deg[u]++;
        eu[elen] = (uint32_t)(u + cols);
        ev[elen] = (uint32_t)u;
        ew[elen++] = (uint32_t)(((rng >> 6) & 31ULL) + 1ULL);
        deg[u + cols]++;
      }
      for (size_t k = 0; k < extra; k++) {
        rng = splitmix64(rng);
        size_t v = (size_t)(rng % (uint64_t)n);
        uint32_t w = (uint32_t)(((rng >> 18) & 63ULL) + 1ULL);
        eu[elen] = (uint32_t)u;
        ev[elen] = (uint32_t)v;
        ew[elen++] = w;
        deg[u]++;
      }
    }
  }
  uint32_t *row_ptr = (uint32_t *)calloc(n + 1, sizeof(uint32_t));
  for (size_t i = 0; i < n; i++) row_ptr[i + 1] = row_ptr[i] + deg[i];
  size_t m = row_ptr[n];
  uint32_t *col_idx = (uint32_t *)malloc(m * sizeof(uint32_t));
  uint32_t *weights = (uint32_t *)malloc(m * sizeof(uint32_t));
  uint32_t *cur = (uint32_t *)malloc(n * sizeof(uint32_t));
  for (size_t i = 0; i < n; i++) cur[i] = row_ptr[i];
  for (size_t e = 0; e < elen; e++) {
    size_t u = eu[e];
    size_t pos = cur[u]++;
    col_idx[pos] = ev[e];
    weights[pos] = ew[e];
  }
  free(eu);
  free(ev);
  free(ew);
  free(deg);
  free(cur);
  CsrGraph g = {n, m, row_ptr, col_idx, weights};
  return g;
}

static inline void unlink_node(uint32_t *restrict head, uint32_t *restrict prev,
                               uint32_t *restrict next, uint8_t *restrict in_b, size_t v,
                               size_t b) {
  uint32_t p = prev[v];
  uint32_t nx = next[v];
  if (p != NONE) {
    next[p] = nx;
  } else {
    head[b] = nx;
  }
  if (nx != NONE) prev[nx] = p;
  prev[v] = NONE;
  next[v] = NONE;
  in_b[v] = 0;
}

static inline void link_front(uint32_t *restrict head, uint32_t *restrict prev,
                              uint32_t *restrict next, uint8_t *restrict in_b, size_t v, size_t b) {
  uint32_t h = head[b];
  prev[v] = NONE;
  next[v] = h;
  if (h != NONE) prev[h] = (uint32_t)v;
  head[b] = (uint32_t)v;
  in_b[v] = 1;
}

static uint64_t dial_sssp(const uint32_t *restrict row_ptr, const uint32_t *restrict col_idx,
                          const uint32_t *restrict weights, size_t n, size_t src,
                          uint32_t *restrict dist, uint32_t *restrict head, uint32_t *restrict prev,
                          uint32_t *restrict next, uint8_t *restrict in_b) {
  for (size_t i = 0; i < n; i++) {
    dist[i] = INF;
    prev[i] = NONE;
    next[i] = NONE;
    in_b[i] = 0;
  }
  for (size_t b = 0; b < RING_SZ; b++) head[b] = NONE;
  dist[src] = 0;
  link_front(head, prev, next, in_b, src, 0);
  size_t active = 1;
  size_t cur_b = 0;
  uint64_t settled = 0;
  while (active > 0) {
    while (head[cur_b] == NONE) {
      cur_b++;
      if (cur_b == RING_SZ) cur_b = 0;
    }
    size_t u = head[cur_b];
    unlink_node(head, prev, next, in_b, u, cur_b);
    active--;
    settled++;
    uint32_t du = dist[u];
    size_t lo = row_ptr[u], hi = row_ptr[u + 1];
    for (size_t e = lo; e < hi; e++) {
      size_t v = col_idx[e];
      uint32_t nd = du + weights[e];
      uint32_t old_d = dist[v];
      if (nd < old_d) {
        if (in_b[v]) {
          unlink_node(head, prev, next, in_b, v, (size_t)old_d % RING_SZ);
        } else {
          active++;
        }
        dist[v] = nd;
        link_front(head, prev, next, in_b, v, (size_t)nd % RING_SZ);
      }
    }
  }
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) acc = (acc ^ (uint64_t)dist[i]) * 0x100000001b3ULL;
  return acc ^ (settled * 0x9e3779b97f4a7c15ULL);
}

int main(void) {
  CsrGraph g = build_small_weight(200, 200, 4, 0x0302d1a10002ULL);
  uint32_t *dist = (uint32_t *)malloc(g.n * sizeof(uint32_t));
  uint32_t *head = (uint32_t *)malloc(RING_SZ * sizeof(uint32_t));
  uint32_t *prev = (uint32_t *)malloc(g.n * sizeof(uint32_t));
  uint32_t *next = (uint32_t *)malloc(g.n * sizeof(uint32_t));
  uint8_t *in_b = (uint8_t *)malloc(g.n * sizeof(uint8_t));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t s = 0; s < 8; s++) {
    size_t src = (s * 4937 + 19) % g.n;
    uint64_t r = dial_sssp(g.row_ptr, g.col_idx, g.weights, g.n, src, dist, head, prev, next, in_b);
    checksum = (checksum ^ r) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0150_dial_radix_sssp checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g.row_ptr);
  free(g.col_idx);
  free(g.weights);
  free(dist);
  free(head);
  free(prev);
  free(next);
  free(in_b);
  return 0;
}
