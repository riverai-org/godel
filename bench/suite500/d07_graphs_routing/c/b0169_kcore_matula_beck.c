#define _POSIX_C_SOURCE 200809L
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

typedef struct { size_t n, max_deg; uint32_t *row_ptr, *col_idx; } CoreCsr;

static CoreCsr build_tiered(size_t n, uint64_t seed) {
  size_t cap = n * 8;
  uint32_t *eu = (uint32_t *)malloc(cap * 4), *ev = (uint32_t *)malloc(cap * 4);
  uint32_t *deg = (uint32_t *)calloc(n, 4);
  size_t elen = 0;
  uint64_t rng = seed;
  for (size_t u = 0; u < n; u++) {
    size_t tier = u & 7;
    size_t kcnt = (tier == 0) ? 12 : (tier < 3 ? 6 : 2);
    size_t blk = u & ~(size_t)255;
    for (size_t k = 0; k < kcnt; k++) {
      rng = splitmix64(rng);
      size_t v = (k < 4 && tier == 0)
                     ? ((blk + (((size_t)rng & 31) * 8)) % n)
                     : (k < 3 ? ((blk + ((size_t)rng & 255)) % n) : ((size_t)rng % n));
      if (v != u) { eu[elen] = (uint32_t)u; ev[elen++] = (uint32_t)v; deg[u]++; deg[v]++; }
    }
  }
  uint32_t *rp = (uint32_t *)calloc(n + 1, 4);
  size_t md = 0;
  for (size_t i = 0; i < n; i++) {
    if (deg[i] > md) md = deg[i];
    rp[i + 1] = rp[i] + deg[i];
  }
  uint32_t *ci = (uint32_t *)malloc(rp[n] * 4), *cur = (uint32_t *)malloc(n * 4);
  for (size_t i = 0; i < n; i++) cur[i] = rp[i];
  for (size_t e = 0; e < elen; e++) {
    size_t a = eu[e], b = ev[e];
    ci[cur[a]++] = (uint32_t)b; ci[cur[b]++] = (uint32_t)a;
  }
  free(eu); free(ev); free(deg); free(cur);
  CoreCsr g = {n, md, rp, ci};
  return g;
}

static uint64_t run_kcore(const CoreCsr *restrict g, uint32_t *restrict deg, uint32_t *restrict pos,
                          uint32_t *restrict vert, uint32_t *restrict bin,
                          uint64_t *restrict out_h) {
  size_t n = g->n, md = g->max_deg;
  const uint32_t *restrict rp = g->row_ptr, *restrict ci = g->col_idx;
  for (size_t d = 0; d <= md; d++) bin[d] = 0;
  for (size_t u = 0; u < n; u++) { uint32_t d = rp[u + 1] - rp[u]; deg[u] = d; bin[d]++; }
  uint32_t start = 0;
  for (size_t d = 0; d <= md; d++) { uint32_t num = bin[d]; bin[d] = start; start += num; }
  for (size_t u = 0; u < n; u++) {
    uint32_t d = deg[u], p = bin[d]++;
    pos[u] = p; vert[p] = (uint32_t)u;
  }
  for (size_t d = md; d > 0; d--) bin[d] = bin[d - 1];
  bin[0] = 0;
  uint32_t mc = 0;
  for (size_t i = 0; i < n; i++) {
    size_t v = vert[i]; uint32_t dv = deg[v];
    if (dv > mc) mc = dv;
    for (size_t e = rp[v], hi = rp[v + 1]; e < hi; e++) {
      size_t u = ci[e]; uint32_t du = deg[u];
      if (du > dv) {
        size_t pu = pos[u], pw = bin[du], w = vert[pw];
        if (u != w) {
          pos[u] = (uint32_t)pw; vert[pu] = (uint32_t)w;
          pos[w] = (uint32_t)pu; vert[pw] = (uint32_t)u;
        }
        bin[du] = (uint32_t)(pw + 1);
        deg[u] = du - 1;
      }
    }
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) h = (h ^ (uint64_t)deg[i]) * 0x100000001b3ULL;
  *out_h = h;
  return (uint64_t)mc;
}

int main(void) {
  size_t n = 49152;
  CoreCsr g0 = build_tiered(n, 0x0333c04e0033ULL);
  CoreCsr g1 = build_tiered(n, 0x0333c04e9933ULL);
  size_t md = (g0.max_deg > g1.max_deg) ? g0.max_deg : g1.max_deg;
  uint32_t *deg = (uint32_t *)malloc(n * 4), *pos = (uint32_t *)malloc(n * 4);
  uint32_t *vert = (uint32_t *)malloc(n * 4), *bin = (uint32_t *)malloc((md + 2) * 4);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 4; r++) {
    uint64_t h = 0;
    uint64_t mc = run_kcore((r & 1) == 0 ? &g0 : &g1, deg, pos, vert, bin, &h);
    checksum = (checksum ^ mc ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0169_kcore_matula_beck checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g0.row_ptr); free(g0.col_idx); free(g1.row_ptr); free(g1.col_idx);
  free(deg); free(pos); free(vert); free(bin);
  return 0;
}
