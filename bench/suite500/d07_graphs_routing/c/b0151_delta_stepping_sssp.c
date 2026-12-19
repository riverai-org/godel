#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { DELTA = 32, NUM_BUCKETS = 512 };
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
  uint32_t *light_ptr;
  uint32_t *light_col;
  uint32_t *light_w;
  uint32_t *heavy_ptr;
  uint32_t *heavy_col;
  uint32_t *heavy_w;
} SplitCsr;

static SplitCsr build_split(size_t rows, size_t cols, size_t extra, uint64_t seed) {
  size_t n = rows * cols;
  size_t cap = n * (4 + extra);
  uint32_t *eu = (uint32_t *)malloc(cap * sizeof(uint32_t));
  uint32_t *ev = (uint32_t *)malloc(cap * sizeof(uint32_t));
  uint32_t *ew = (uint32_t *)malloc(cap * sizeof(uint32_t));
  uint32_t *ldeg = (uint32_t *)calloc(n, sizeof(uint32_t));
  uint32_t *hdeg = (uint32_t *)calloc(n, sizeof(uint32_t));
  size_t elen = 0;
  uint64_t rng = seed;
  for (size_t r = 0; r < rows; r++) {
    for (size_t c = 0; c < cols; c++) {
      size_t u = r * cols + c;
      if (c + 1 < cols) {
        rng = splitmix64(rng);
        uint32_t w1 = (uint32_t)((rng & 63ULL) + 1ULL);
        uint32_t w2 = (uint32_t)(((rng >> 8) & 63ULL) + 1ULL);
        eu[elen] = (uint32_t)u;
        ev[elen] = (uint32_t)(u + 1);
        ew[elen++] = w1;
        if (w1 <= DELTA) ldeg[u]++; else hdeg[u]++;
        eu[elen] = (uint32_t)(u + 1);
        ev[elen] = (uint32_t)u;
        ew[elen++] = w2;
        if (w2 <= DELTA) ldeg[u + 1]++; else hdeg[u + 1]++;
      }
      if (r + 1 < rows) {
        rng = splitmix64(rng);
        uint32_t w1 = (uint32_t)((rng & 63ULL) + 1ULL);
        uint32_t w2 = (uint32_t)(((rng >> 8) & 63ULL) + 1ULL);
        eu[elen] = (uint32_t)u;
        ev[elen] = (uint32_t)(u + cols);
        ew[elen++] = w1;
        if (w1 <= DELTA) ldeg[u]++; else hdeg[u]++;
        eu[elen] = (uint32_t)(u + cols);
        ev[elen] = (uint32_t)u;
        ew[elen++] = w2;
        if (w2 <= DELTA) ldeg[u + cols]++; else hdeg[u + cols]++;
      }
      for (size_t k = 0; k < extra; k++) {
        rng = splitmix64(rng);
        size_t v = (size_t)(rng % (uint64_t)n);
        uint32_t w = (uint32_t)(((rng >> 18) & 255ULL) + 1ULL);
        eu[elen] = (uint32_t)u;
        ev[elen] = (uint32_t)v;
        ew[elen++] = w;
        if (w <= DELTA) ldeg[u]++; else hdeg[u]++;
      }
    }
  }
  uint32_t *light_ptr = (uint32_t *)calloc(n + 1, sizeof(uint32_t));
  uint32_t *heavy_ptr = (uint32_t *)calloc(n + 1, sizeof(uint32_t));
  for (size_t i = 0; i < n; i++) {
    light_ptr[i + 1] = light_ptr[i] + ldeg[i];
    heavy_ptr[i + 1] = heavy_ptr[i] + hdeg[i];
  }
  uint32_t *light_col = (uint32_t *)malloc(light_ptr[n] * sizeof(uint32_t));
  uint32_t *light_w = (uint32_t *)malloc(light_ptr[n] * sizeof(uint32_t));
  uint32_t *heavy_col = (uint32_t *)malloc(heavy_ptr[n] * sizeof(uint32_t));
  uint32_t *heavy_w = (uint32_t *)malloc(heavy_ptr[n] * sizeof(uint32_t));
  uint32_t *lc = (uint32_t *)malloc(n * sizeof(uint32_t));
  uint32_t *hc = (uint32_t *)malloc(n * sizeof(uint32_t));
  for (size_t i = 0; i < n; i++) {
    lc[i] = light_ptr[i];
    hc[i] = heavy_ptr[i];
  }
  for (size_t e = 0; e < elen; e++) {
    size_t u = eu[e];
    uint32_t w = ew[e];
    if (w <= DELTA) {
      size_t p = lc[u]++;
      light_col[p] = ev[e];
      light_w[p] = w;
    } else {
      size_t p = hc[u]++;
      heavy_col[p] = ev[e];
      heavy_w[p] = w;
    }
  }
  free(eu); free(ev); free(ew); free(ldeg); free(hdeg); free(lc); free(hc);
  SplitCsr g = {n, light_ptr, light_col, light_w, heavy_ptr, heavy_col, heavy_w};
  return g;
}

static inline void ds_unlink(uint32_t *restrict bhead, uint32_t *restrict prev,
                             uint32_t *restrict next, uint32_t *restrict bidx, size_t v, size_t b) {
  uint32_t p = prev[v], nx = next[v];
  if (p != NONE) next[p] = nx; else bhead[b] = nx;
  if (nx != NONE) prev[nx] = p;
  prev[v] = NONE;
  next[v] = NONE;
  bidx[v] = NONE;
}

static inline void ds_link(uint32_t *restrict bhead, uint32_t *restrict prev,
                           uint32_t *restrict next, uint32_t *restrict bidx, size_t v, size_t b) {
  uint32_t h = bhead[b];
  prev[v] = NONE;
  next[v] = h;
  if (h != NONE) prev[h] = (uint32_t)v;
  bhead[b] = (uint32_t)v;
  bidx[v] = (uint32_t)b;
}

static inline size_t ds_relax(uint32_t *restrict dist, uint32_t *restrict bhead,
                              uint32_t *restrict prev, uint32_t *restrict next,
                              uint32_t *restrict bidx, size_t v, uint32_t nd, size_t active) {
  if (nd < dist[v]) {
    size_t nb = (size_t)(nd / DELTA) % NUM_BUCKETS;
    uint32_t ob = bidx[v];
    if (ob != NONE) {
      if ((size_t)ob != nb) {
        ds_unlink(bhead, prev, next, bidx, v, (size_t)ob);
        ds_link(bhead, prev, next, bidx, v, nb);
      }
    } else {
      ds_link(bhead, prev, next, bidx, v, nb);
      active++;
    }
    dist[v] = nd;
  }
  return active;
}

static uint64_t run_delta_step(const SplitCsr *restrict g, size_t src, uint32_t *restrict dist,
                               uint32_t *restrict bhead, uint32_t *restrict prev,
                               uint32_t *restrict next, uint32_t *restrict bidx,
                               uint32_t *restrict sbuf, uint32_t *restrict smark,
                               uint32_t *restrict epoch_p) {
  size_t n = g->n;
  for (size_t i = 0; i < n; i++) {
    dist[i] = INF;
    prev[i] = NONE;
    next[i] = NONE;
    bidx[i] = NONE;
  }
  for (size_t b = 0; b < NUM_BUCKETS; b++) bhead[b] = NONE;
  dist[src] = 0;
  ds_link(bhead, prev, next, bidx, src, 0);
  size_t active = 1, cur_b = 0;
  uint64_t phases = 0;
  const uint32_t *restrict lptr = g->light_ptr;
  const uint32_t *restrict lcol = g->light_col;
  const uint32_t *restrict lw = g->light_w;
  const uint32_t *restrict hptr = g->heavy_ptr;
  const uint32_t *restrict hcol = g->heavy_col;
  const uint32_t *restrict hw = g->heavy_w;
  while (active > 0) {
    while (bhead[cur_b] == NONE) {
      cur_b++;
      if (cur_b == NUM_BUCKETS) cur_b = 0;
    }
    uint32_t ep = ++(*epoch_p);
    size_t slen = 0;
    while (bhead[cur_b] != NONE) {
      size_t u = bhead[cur_b];
      ds_unlink(bhead, prev, next, bidx, u, cur_b);
      active--;
      if (smark[u] != ep) {
        smark[u] = ep;
        sbuf[slen++] = (uint32_t)u;
      }
      uint32_t du = dist[u];
      for (size_t e = lptr[u], hi = lptr[u + 1]; e < hi; e++) {
        active = ds_relax(dist, bhead, prev, next, bidx, lcol[e], du + lw[e], active);
      }
    }
    for (size_t si = 0; si < slen; si++) {
      size_t u = sbuf[si];
      uint32_t du = dist[u];
      for (size_t e = hptr[u], hi = hptr[u + 1]; e < hi; e++) {
        active = ds_relax(dist, bhead, prev, next, bidx, hcol[e], du + hw[e], active);
      }
    }
    phases++;
    cur_b++;
    if (cur_b == NUM_BUCKETS) cur_b = 0;
  }
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) acc = (acc ^ (uint64_t)dist[i]) * 0x100000001b3ULL;
  return acc ^ (phases * 0x9e3779b97f4a7c15ULL);
}

int main(void) {
  SplitCsr g = build_split(180, 180, 4, 0x0303de17a0003ULL);
  uint32_t *dist = (uint32_t *)malloc(g.n * sizeof(uint32_t));
  uint32_t *bhead = (uint32_t *)malloc(NUM_BUCKETS * sizeof(uint32_t));
  uint32_t *prev = (uint32_t *)malloc(g.n * sizeof(uint32_t));
  uint32_t *next = (uint32_t *)malloc(g.n * sizeof(uint32_t));
  uint32_t *bidx = (uint32_t *)malloc(g.n * sizeof(uint32_t));
  uint32_t *sbuf = (uint32_t *)malloc(g.n * sizeof(uint32_t));
  uint32_t *smark = (uint32_t *)calloc(g.n, sizeof(uint32_t));
  uint32_t epoch = 0;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t s = 0; s < 8; s++) {
    size_t src = (s * 4027 + 13) % g.n;
    uint64_t r = run_delta_step(&g, src, dist, bhead, prev, next, bidx, sbuf, smark, &epoch);
    checksum = (checksum ^ r) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0151_delta_stepping_sssp checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g.light_ptr); free(g.light_col); free(g.light_w);
  free(g.heavy_ptr); free(g.heavy_col); free(g.heavy_w);
  free(dist); free(bhead); free(prev); free(next); free(bidx); free(sbuf); free(smark);
  return 0;
}
