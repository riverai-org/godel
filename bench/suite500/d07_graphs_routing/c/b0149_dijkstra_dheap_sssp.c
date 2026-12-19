#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static const uint64_t INF = 0x3fffffffffffffffULL;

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

static CsrGraph build_road(size_t rows, size_t cols, size_t extra_per_node, uint64_t seed) {
  size_t n = rows * cols;
  size_t cap = n * (4 + extra_per_node);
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
        uint32_t w = (uint32_t)((rng & 255ULL) + 16ULL);
        eu[elen] = (uint32_t)u;
        ev[elen] = (uint32_t)(u + 1);
        ew[elen++] = w;
        deg[u]++;
        eu[elen] = (uint32_t)(u + 1);
        ev[elen] = (uint32_t)u;
        ew[elen++] = w + (uint32_t)((rng >> 8) & 15ULL);
        deg[u + 1]++;
      }
      if (r + 1 < rows) {
        rng = splitmix64(rng);
        uint32_t w = (uint32_t)((rng & 255ULL) + 16ULL);
        eu[elen] = (uint32_t)u;
        ev[elen] = (uint32_t)(u + cols);
        ew[elen++] = w;
        deg[u]++;
        eu[elen] = (uint32_t)(u + cols);
        ev[elen] = (uint32_t)u;
        ew[elen++] = w + (uint32_t)((rng >> 8) & 15ULL);
        deg[u + cols]++;
      }
      for (size_t k = 0; k < extra_per_node; k++) {
        rng = splitmix64(rng);
        size_t v = (size_t)(rng % (uint64_t)n);
        uint32_t w = (uint32_t)(((rng >> 20) & 1023ULL) + 64ULL);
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

typedef struct {
  uint64_t *keys;
  uint32_t *vals;
  size_t len;
} Heap;

static inline void h2_push(uint64_t *restrict keys, uint32_t *restrict vals, size_t *restrict len,
                           uint64_t k, uint32_t v) {
  size_t i = (*len)++;
  while (i > 0) {
    size_t p = (i - 1) >> 1;
    if (keys[p] <= k) break;
    keys[i] = keys[p];
    vals[i] = vals[p];
    i = p;
  }
  keys[i] = k;
  vals[i] = v;
}

static inline void h2_pop(uint64_t *restrict keys, uint32_t *restrict vals, size_t *restrict len,
                          uint64_t *restrict out_k, uint32_t *restrict out_v) {
  *out_k = keys[0];
  *out_v = vals[0];
  size_t last = --(*len);
  if (last > 0) {
    uint64_t lk = keys[last];
    uint32_t lv = vals[last];
    size_t i = 0;
    for (;;) {
      size_t l = (i << 1) + 1;
      if (l >= last) break;
      size_t r = l + 1;
      size_t best = (r < last && keys[r] < keys[l]) ? r : l;
      if (lk <= keys[best]) break;
      keys[i] = keys[best];
      vals[i] = vals[best];
      i = best;
    }
    keys[i] = lk;
    vals[i] = lv;
  }
}

static inline void h4_push(uint64_t *restrict keys, uint32_t *restrict vals, size_t *restrict len,
                           uint64_t k, uint32_t v) {
  size_t i = (*len)++;
  while (i > 0) {
    size_t p = (i - 1) >> 2;
    if (keys[p] <= k) break;
    keys[i] = keys[p];
    vals[i] = vals[p];
    i = p;
  }
  keys[i] = k;
  vals[i] = v;
}

static inline void h4_pop(uint64_t *restrict keys, uint32_t *restrict vals, size_t *restrict len,
                          uint64_t *restrict out_k, uint32_t *restrict out_v) {
  *out_k = keys[0];
  *out_v = vals[0];
  size_t last = --(*len);
  if (last > 0) {
    uint64_t lk = keys[last];
    uint32_t lv = vals[last];
    size_t i = 0;
    for (;;) {
      size_t c0 = (i << 2) + 1;
      if (c0 >= last) break;
      size_t best = c0;
      uint64_t bk = keys[c0];
      size_t c1 = c0 + 1;
      if (c1 < last && keys[c1] < bk) {
        best = c1;
        bk = keys[c1];
      }
      size_t c2 = c0 + 2;
      if (c2 < last && keys[c2] < bk) {
        best = c2;
        bk = keys[c2];
      }
      size_t c3 = c0 + 3;
      if (c3 < last && keys[c3] < bk) {
        best = c3;
        bk = keys[c3];
      }
      if (lk <= bk) break;
      keys[i] = bk;
      vals[i] = vals[best];
      i = best;
    }
    keys[i] = lk;
    vals[i] = lv;
  }
}

static uint64_t dijkstra_h2(const uint32_t *restrict row_ptr, const uint32_t *restrict col_idx,
                            const uint32_t *restrict weights, size_t n, size_t src,
                            uint64_t *restrict dist, Heap *restrict h) {
  for (size_t i = 0; i < n; i++) dist[i] = INF;
  h->len = 0;
  dist[src] = 0;
  h2_push(h->keys, h->vals, &h->len, 0, (uint32_t)src);
  uint64_t settled = 0;
  while (h->len > 0) {
    uint64_t d;
    uint32_t u32;
    h2_pop(h->keys, h->vals, &h->len, &d, &u32);
    size_t u = u32;
    if (d != dist[u]) continue;
    settled++;
    size_t lo = row_ptr[u], hi = row_ptr[u + 1];
    for (size_t e = lo; e < hi; e++) {
      size_t v = col_idx[e];
      uint64_t nd = d + (uint64_t)weights[e];
      if (nd < dist[v]) {
        dist[v] = nd;
        h2_push(h->keys, h->vals, &h->len, nd, (uint32_t)v);
      }
    }
  }
  return settled;
}

static uint64_t dijkstra_h4(const uint32_t *restrict row_ptr, const uint32_t *restrict col_idx,
                            const uint32_t *restrict weights, size_t n, size_t src,
                            uint64_t *restrict dist, Heap *restrict h) {
  for (size_t i = 0; i < n; i++) dist[i] = INF;
  h->len = 0;
  dist[src] = 0;
  h4_push(h->keys, h->vals, &h->len, 0, (uint32_t)src);
  uint64_t settled = 0;
  while (h->len > 0) {
    uint64_t d;
    uint32_t u32;
    h4_pop(h->keys, h->vals, &h->len, &d, &u32);
    size_t u = u32;
    if (d != dist[u]) continue;
    settled++;
    size_t lo = row_ptr[u], hi = row_ptr[u + 1];
    for (size_t e = lo; e < hi; e++) {
      size_t v = col_idx[e];
      uint64_t nd = d + (uint64_t)weights[e];
      if (nd < dist[v]) {
        dist[v] = nd;
        h4_push(h->keys, h->vals, &h->len, nd, (uint32_t)v);
      }
    }
  }
  return settled;
}

static uint64_t hash_dist(const uint64_t *restrict dist, size_t n) {
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) acc = (acc ^ dist[i]) * 0x100000001b3ULL;
  return acc;
}

int main(void) {
  CsrGraph g = build_road(160, 160, 4, 0x0301d11457aa0001ULL);
  size_t cap = g.m + g.n + 16;
  uint64_t *dist2 = (uint64_t *)malloc(g.n * sizeof(uint64_t));
  uint64_t *dist4 = (uint64_t *)malloc(g.n * sizeof(uint64_t));
  Heap h2 = {(uint64_t *)malloc(cap * sizeof(uint64_t)),
             (uint32_t *)malloc(cap * sizeof(uint32_t)), 0};
  Heap h4 = {(uint64_t *)malloc(cap * sizeof(uint64_t)),
             (uint32_t *)malloc(cap * sizeof(uint32_t)), 0};
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t s = 0; s < 4; s++) {
    size_t src = (s * 6151 + 37) % g.n;
    uint64_t s2 = dijkstra_h2(g.row_ptr, g.col_idx, g.weights, g.n, src, dist2, &h2);
    uint64_t s4 = dijkstra_h4(g.row_ptr, g.col_idx, g.weights, g.n, src, dist4, &h4);
    uint64_t c2 = hash_dist(dist2, g.n);
    uint64_t c4 = hash_dist(dist4, g.n);
    uint64_t mismatch = (c2 == c4 && s2 == s4) ? 0ULL : 0xdeadbeefULL;
    checksum = (checksum ^ c2 ^ c4 ^ s2 ^ mismatch) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0149_dijkstra_dheap_sssp checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g.row_ptr);
  free(g.col_idx);
  free(g.weights);
  free(dist2);
  free(dist4);
  free(h2.keys);
  free(h2.vals);
  free(h4.keys);
  free(h4.vals);
  return 0;
}
