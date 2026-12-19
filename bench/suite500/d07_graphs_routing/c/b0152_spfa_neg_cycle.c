#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static const int64_t INF = 0x1fffffffffffffffLL;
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
  uint32_t *row_ptr;
  uint32_t *col_idx;
  int32_t *weights;
} SignedCsr;

static SignedCsr build_potential_graph(size_t n, size_t out_deg, uint64_t seed) {
  int32_t *pot = (int32_t *)malloc(n * sizeof(int32_t));
  uint64_t rng = seed;
  for (size_t i = 0; i < n; i++) {
    rng = splitmix64(rng);
    pot[i] = (int32_t)(rng & 255ULL) - 128;
  }
  size_t m = n * out_deg;
  uint32_t *row_ptr = (uint32_t *)malloc((n + 1) * sizeof(uint32_t));
  uint32_t *col_idx = (uint32_t *)malloc(m * sizeof(uint32_t));
  int32_t *weights = (int32_t *)malloc(m * sizeof(int32_t));
  for (size_t u = 0; u < n; u++) {
    row_ptr[u] = (uint32_t)(u * out_deg);
    for (size_t k = 0; k < out_deg; k++) {
      rng = splitmix64(rng);
      size_t v = (k == 0) ? ((u + 1) % n) : (k == 1 ? ((u + 64) % n) : (size_t)(rng % (uint64_t)n));
      int32_t base_w = (int32_t)((rng >> 20) & 127ULL) + 4;
      size_t pos = u * out_deg + k;
      col_idx[pos] = (uint32_t)v;
      weights[pos] = base_w + pot[v] - pot[u];
    }
  }
  row_ptr[n] = (uint32_t)m;
  free(pot);
  SignedCsr g = {n, row_ptr, col_idx, weights};
  return g;
}

static bool spfa_run(const uint32_t *restrict row_ptr, const uint32_t *restrict col_idx,
                     const int32_t *restrict weights, size_t n, size_t src, int64_t *restrict dist,
                     uint32_t *restrict parent, uint8_t *restrict in_q,
                     uint32_t *restrict relax_cnt, uint32_t *restrict deque, size_t qcap,
                     uint64_t *restrict out_hash) {
  size_t mask = qcap - 1;
  for (size_t i = 0; i < n; i++) {
    dist[i] = INF;
    parent[i] = NONE;
    in_q[i] = 0;
    relax_cnt[i] = 0;
  }
  dist[src] = 0;
  size_t head = 0, tail = 1;
  deque[0] = (uint32_t)src;
  in_q[src] = 1;
  uint64_t pops = 0;
  size_t max_pops = n * 64 + 1024;
  uint32_t neg_node = NONE;
  for (size_t step = 0; step < max_pops && head != tail; step++) {
    size_t u = deque[head];
    head = (head + 1) & mask;
    in_q[u] = 0;
    pops++;
    int64_t du = dist[u];
    for (size_t e = row_ptr[u], hi = row_ptr[u + 1]; e < hi; e++) {
      size_t v = col_idx[e];
      int64_t nd = du + (int64_t)weights[e];
      if (nd < dist[v]) {
        dist[v] = nd;
        parent[v] = (uint32_t)u;
        relax_cnt[v]++;
        if ((size_t)relax_cnt[v] >= n) {
          neg_node = (uint32_t)v;
          break;
        }
        if (!in_q[v]) {
          in_q[v] = 1;
          if (head != tail && nd < dist[deque[head]]) {
            head = (head + mask) & mask;
            deque[head] = (uint32_t)v;
          } else {
            deque[tail] = (uint32_t)v;
            tail = (tail + 1) & mask;
          }
        }
      }
    }
    if (neg_node != NONE) break;
  }
  if (neg_node != NONE) {
    size_t cur = neg_node;
    for (size_t k = 0; k < n; k++) {
      uint32_t p = parent[cur];
      if (p == NONE) break;
      cur = p;
    }
    uint64_t ch = 0x55aa55aa55aa55aaULL ^ (uint64_t)cur;
    size_t start = cur;
    for (size_t k = 0; k < n; k++) {
      uint32_t p = parent[cur];
      if (p == NONE) break;
      cur = p;
      ch = (ch ^ (uint64_t)cur) * 0x100000001b3ULL;
      if (cur == start) break;
    }
    *out_hash = ch ^ pops;
    return true;
  }
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) acc = (acc ^ (uint64_t)dist[i]) * 0x100000001b3ULL;
  *out_hash = acc ^ (pops * 0x9e3779b97f4a7c15ULL);
  return false;
}

int main(void) {
  SignedCsr g = build_potential_graph(12288, 6, 0x03045bfa0004ULL);
  size_t qcap = 1;
  while (qcap < g.n * 2) qcap <<= 1;
  int64_t *dist = (int64_t *)malloc(g.n * sizeof(int64_t));
  uint32_t *parent = (uint32_t *)malloc(g.n * sizeof(uint32_t));
  uint8_t *in_q = (uint8_t *)malloc(g.n * sizeof(uint8_t));
  uint32_t *rcnt = (uint32_t *)malloc(g.n * sizeof(uint32_t));
  uint32_t *deque = (uint32_t *)malloc(qcap * sizeof(uint32_t));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 16; r++) {
    size_t src = (r * 1301 + 7) % g.n;
    uint64_t h = 0;
    bool neg = spfa_run(g.row_ptr, g.col_idx, g.weights, g.n, src, dist, parent, in_q, rcnt, deque,
                        qcap, &h);
    checksum = (checksum ^ h ^ ((neg ? 1ULL : 0ULL) << 63)) * 0x100000001b3ULL;
  }
  int32_t sw0 = g.weights[0], sw1 = g.weights[6], sw2 = g.weights[12];
  uint32_t sc2 = g.col_idx[12];
  g.weights[0] = -100;
  g.weights[6] = -100;
  g.col_idx[12] = 0;
  g.weights[12] = -100;
  uint64_t ch = 0;
  bool neg = spfa_run(g.row_ptr, g.col_idx, g.weights, g.n, 0, dist, parent, in_q, rcnt, deque,
                      qcap, &ch);
  g.weights[0] = sw0;
  g.weights[6] = sw1;
  g.weights[12] = sw2;
  g.col_idx[12] = sc2;
  checksum = (checksum ^ ch ^ (neg ? 0x1337ULL : 0ULL)) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();
  printf("RESULT b0152_spfa_neg_cycle checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g.row_ptr); free(g.col_idx); free(g.weights);
  free(dist); free(parent); free(in_q); free(rcnt); free(deque);
  return 0;
}
