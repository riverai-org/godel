#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static const int64_t INF = 0x1fffffffffffffffLL;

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
  int32_t *weights;
} SignedCsr;

static SignedCsr build_signed(size_t n, size_t out_deg, uint64_t seed) {
  int32_t *pot = (int32_t *)malloc(n * sizeof(int32_t));
  uint64_t rng = seed;
  for (size_t i = 0; i < n; i++) {
    rng = splitmix64(rng);
    pot[i] = (int32_t)(rng & 127ULL) - 64;
  }
  size_t m = n * out_deg;
  uint32_t *row_ptr = (uint32_t *)malloc((n + 1) * sizeof(uint32_t));
  uint32_t *col_idx = (uint32_t *)malloc(m * sizeof(uint32_t));
  int32_t *weights = (int32_t *)malloc(m * sizeof(int32_t));
  for (size_t u = 0; u < n; u++) {
    row_ptr[u] = (uint32_t)(u * out_deg);
    for (size_t k = 0; k < out_deg; k++) {
      rng = splitmix64(rng);
      size_t v = (k == 0) ? ((u + 1) % n) : (size_t)(rng % (uint64_t)n);
      int32_t base_w = (int32_t)((rng >> 20) & 63ULL) + 2;
      size_t pos = u * out_deg + k;
      col_idx[pos] = (uint32_t)v;
      weights[pos] = base_w + pot[v] - pot[u];
    }
  }
  row_ptr[n] = (uint32_t)m;
  free(pot);
  SignedCsr g = {n, m, row_ptr, col_idx, weights};
  return g;
}

static inline void hpush(uint64_t *restrict keys, uint32_t *restrict vals, size_t *restrict len,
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

static inline void hpop(uint64_t *restrict keys, uint32_t *restrict vals, size_t *restrict len,
                        uint64_t *restrict ok, uint32_t *restrict ov) {
  *ok = keys[0];
  *ov = vals[0];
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

static uint64_t run_johnson(const uint32_t *restrict row_ptr, const uint32_t *restrict col_idx,
                            const int32_t *restrict weights, size_t n, size_t m,
                            int64_t *restrict h, uint32_t *restrict rw, uint64_t *restrict dist,
                            uint64_t *restrict hkeys, uint32_t *restrict hvals,
                            uint32_t *restrict q, uint8_t *restrict in_q, size_t qcap) {
  size_t mask = qcap - 1;
  for (size_t i = 0; i < n; i++) {
    h[i] = 0;
    q[i] = (uint32_t)i;
    in_q[i] = 1;
  }
  size_t head = 0, tail = n;
  size_t limit = n * n + n;
  bool ok = false;
  for (size_t step = 0; step < limit; step++) {
    if (head == tail) {
      ok = true;
      break;
    }
    size_t u = q[head];
    head = (head + 1) & mask;
    in_q[u] = 0;
    int64_t hu = h[u];
    for (size_t e = row_ptr[u], hi = row_ptr[u + 1]; e < hi; e++) {
      size_t v = col_idx[e];
      int64_t nh = hu + (int64_t)weights[e];
      if (nh < h[v]) {
        h[v] = nh;
        if (!in_q[v]) {
          in_q[v] = 1;
          q[tail] = (uint32_t)v;
          tail = (tail + 1) & mask;
        }
      }
    }
  }
  if (!ok) return 0xdeadbeefULL;
  for (size_t u = 0; u < n; u++) {
    int64_t hu = h[u];
    for (size_t e = row_ptr[u], hi = row_ptr[u + 1]; e < hi; e++) {
      size_t v = col_idx[e];
      rw[e] = (uint32_t)((int64_t)weights[e] + hu - h[v]);
    }
  }
  int64_t diameter = -INF;
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t s = 0; s < n; s++) {
    for (size_t i = 0; i < n; i++) dist[i] = (uint64_t)INF;
    size_t hlen = 0;
    dist[s] = 0;
    hpush(hkeys, hvals, &hlen, 0, (uint32_t)s);
    while (hlen > 0) {
      uint64_t d;
      uint32_t u32;
      hpop(hkeys, hvals, &hlen, &d, &u32);
      size_t u = u32;
      if (d != dist[u]) continue;
      for (size_t e = row_ptr[u], hi = row_ptr[u + 1]; e < hi; e++) {
        size_t v = col_idx[e];
        uint64_t nd = d + (uint64_t)rw[e];
        if (nd < dist[v]) {
          dist[v] = nd;
          hpush(hkeys, hvals, &hlen, nd, (uint32_t)v);
        }
      }
    }
    int64_t hs = h[s];
    uint64_t row_sum = 0;
    for (size_t t = 0; t < n; t++) {
      uint64_t dt = dist[t];
      if (dt < (uint64_t)INF) {
        int64_t true_d = (int64_t)dt - hs + h[t];
        if (true_d > diameter) diameter = true_d;
        row_sum += (uint64_t)true_d * (uint64_t)(t + 1);
      }
    }
    acc = (acc ^ row_sum) * 0x100000001b3ULL;
  }
  (void)m;
  return acc ^ (uint64_t)diameter;
}

int main(void) {
  SignedCsr g = build_signed(640, 8, 0x0305104a5005ULL);
  size_t qcap = 1;
  while (qcap < g.n * 2) qcap <<= 1;
  int64_t *h = (int64_t *)malloc(g.n * sizeof(int64_t));
  uint32_t *rw = (uint32_t *)malloc(g.m * sizeof(uint32_t));
  uint64_t *dist = (uint64_t *)malloc(g.n * sizeof(uint64_t));
  uint64_t *hkeys = (uint64_t *)malloc((g.m + g.n + 16) * sizeof(uint64_t));
  uint32_t *hvals = (uint32_t *)malloc((g.m + g.n + 16) * sizeof(uint32_t));
  uint32_t *q = (uint32_t *)malloc(qcap * sizeof(uint32_t));
  uint8_t *in_q = (uint8_t *)malloc(g.n * sizeof(uint8_t));
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_johnson(g.row_ptr, g.col_idx, g.weights, g.n, g.m, h, rw, dist, hkeys,
                                  hvals, q, in_q, qcap);
  uint64_t t1 = clock_ns();
  printf("RESULT b0153_johnson_sparse_apsp checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g.row_ptr); free(g.col_idx); free(g.weights);
  free(h); free(rw); free(dist); free(hkeys); free(hvals); free(q); free(in_q);
  return 0;
}
