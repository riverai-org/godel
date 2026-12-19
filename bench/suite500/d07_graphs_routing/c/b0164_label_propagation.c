#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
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

typedef struct { size_t n; uint32_t *row_ptr, *col_idx; } UndirCsr;

static UndirCsr build_sbm(size_t n, size_t blocks, uint64_t seed) {
  size_t bsz = n / blocks, cap = n * 8;
  uint32_t *eu = (uint32_t *)malloc(cap * 4), *ev = (uint32_t *)malloc(cap * 4);
  uint32_t *deg = (uint32_t *)calloc(n, 4);
  size_t elen = 0;
  uint64_t rng = seed;
  for (size_t u = 0; u < n; u++) {
    size_t base = (u / bsz) * bsz;
    for (size_t k = 0; k < 6; k++) {
      rng = splitmix64(rng);
      bool intra = (k < 5) || ((rng & 7ULL) != 0ULL);
      size_t v = intra ? (base + ((size_t)(rng >> 4) % bsz)) : ((size_t)(rng >> 4) % n);
      if (v != u) { eu[elen] = (uint32_t)u; ev[elen++] = (uint32_t)v; deg[u]++; deg[v]++; }
    }
  }
  uint32_t *rp = (uint32_t *)calloc(n + 1, 4);
  for (size_t i = 0; i < n; i++) rp[i + 1] = rp[i] + deg[i];
  uint32_t *ci = (uint32_t *)malloc(rp[n] * 4), *cur = (uint32_t *)malloc(n * 4);
  for (size_t i = 0; i < n; i++) cur[i] = rp[i];
  for (size_t e = 0; e < elen; e++) {
    size_t a = eu[e], b = ev[e];
    ci[cur[a]++] = (uint32_t)b; ci[cur[b]++] = (uint32_t)a;
  }
  free(eu); free(ev); free(deg); free(cur);
  UndirCsr g = {n, rp, ci};
  return g;
}

static uint64_t run_lpa(const UndirCsr *restrict g, size_t max_iters, size_t stride,
                        uint32_t *restrict label, uint32_t *restrict stamp,
                        uint32_t *restrict freq, const uint32_t *restrict order,
                        uint32_t *restrict ep_p, uint64_t *restrict out_h) {
  size_t n = g->n;
  const uint32_t *restrict rp = g->row_ptr, *restrict ci = g->col_idx;
  for (size_t i = 0; i < n; i++) label[i] = (uint32_t)i;
  uint64_t total_changes = 0;
  for (size_t iter = 0; iter < max_iters; iter++) {
    uint64_t changes = 0;
    size_t shift = (iter * stride) % n;
    for (size_t idx = 0; idx < n; idx++) {
      size_t u = (order[idx] + shift) % n;
      size_t lo = rp[u], hi = rp[u + 1];
      if (lo == hi) continue;
      uint32_t ep = ++(*ep_p);
      uint32_t best_lbl = label[u], best_cnt = 0;
      for (size_t e = lo; e < hi; e++) {
        uint32_t lbl = label[ci[e]];
        uint32_t c = (stamp[lbl] == ep) ? (freq[lbl] + 1) : (stamp[lbl] = ep, 1U);
        freq[lbl] = c;
        if (c > best_cnt || (c == best_cnt && lbl < best_lbl)) { best_cnt = c; best_lbl = lbl; }
      }
      if (best_lbl != label[u]) { label[u] = best_lbl; changes++; }
    }
    total_changes += changes;
    if (changes == 0) break;
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) h = (h ^ (uint64_t)label[i]) * 0x100000001b3ULL;
  *out_h = h;
  return total_changes;
}

int main(void) {
  size_t n = 32768;
  UndirCsr g0 = build_sbm(n, 128, 0x03271ba00027ULL);
  UndirCsr g1 = build_sbm(n, 256, 0x03271ba99927ULL);
  uint32_t *label = (uint32_t *)malloc(n * 4), *stamp = (uint32_t *)calloc(n, 4);
  uint32_t *freq = (uint32_t *)malloc(n * 4), *order = (uint32_t *)malloc(n * 4);
  for (size_t i = 0; i < n; i++) order[i] = (uint32_t)((i * 2654435761ULL) % n);
  uint32_t epoch = 0;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 2; r++) {
    uint64_t h = 0;
    uint64_t ch = run_lpa((r & 1) == 0 ? &g0 : &g1, 20, 1009 + r * 31, label, stamp, freq, order,
                          &epoch, &h);
    checksum = (checksum ^ ch ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0164_label_propagation checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g0.row_ptr); free(g0.col_idx); free(g1.row_ptr); free(g1.col_idx);
  free(label); free(stamp); free(freq); free(order);
  return 0;
}
