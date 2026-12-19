#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { MAX_COLORS = 128 };
static const uint32_t UNCOLORED = 0xffffffffU;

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

typedef struct { size_t n, max_deg, m2; uint32_t *row_ptr, *col_idx, *deg; } ColorCsr;

static ColorCsr build_color(size_t n, size_t cl_sz, uint64_t seed) {
  size_t cap = n * 16;
  uint32_t *eu = (uint32_t *)malloc(cap * 4), *ev = (uint32_t *)malloc(cap * 4);
  uint32_t *deg = (uint32_t *)calloc(n, 4);
  size_t m = 0, ncl = n / cl_sz;
  uint64_t rng = seed;
  for (size_t cl = 0; cl < ncl; cl++) {
    size_t base = cl * cl_sz;
    for (size_t i = 0; i < cl_sz; i++) {
      for (size_t j = i + 1; j < cl_sz; j++) {
        rng = splitmix64(rng);
        if ((rng & 3ULL) != 0ULL) {
          eu[m] = (uint32_t)(base + i); ev[m++] = (uint32_t)(base + j);
          deg[base + i]++; deg[base + j]++;
        }
      }
    }
    for (size_t k = 0; k < 10; k++) {
      rng = splitmix64(rng);
      size_t a = base + ((size_t)rng % cl_sz);
      size_t b = (size_t)(rng >> 12) % n;
      if (a != b && deg[a] < 96 && deg[b] < 96) {
        eu[m] = (uint32_t)a; ev[m++] = (uint32_t)b; deg[a]++; deg[b]++;
      }
    }
  }
  uint32_t *rp = (uint32_t *)calloc(n + 1, 4);
  size_t md = 0;
  for (size_t i = 0; i < n; i++) { if (deg[i] > md) md = deg[i]; rp[i + 1] = rp[i] + deg[i]; }
  size_t m2 = rp[n];
  uint32_t *ci = (uint32_t *)malloc(m2 * 4), *cur = (uint32_t *)malloc(n * 4);
  for (size_t i = 0; i < n; i++) cur[i] = rp[i];
  for (size_t e = 0; e < m; e++) {
    size_t a = eu[e], b = ev[e];
    ci[cur[a]++] = (uint32_t)b; ci[cur[b]++] = (uint32_t)a;
  }
  free(eu); free(ev); free(cur);
  ColorCsr g = {n, md, m2, rp, ci, deg};
  return g;
}

static inline void max_hpush(uint64_t *restrict hk, uint32_t *restrict hv, size_t *restrict hlen,
                             uint64_t k, uint32_t v) {
  size_t i = (*hlen)++;
  while (i > 0) {
    size_t p = (i - 1) >> 1;
    if (hk[p] >= k) break;
    hk[i] = hk[p]; hv[i] = hv[p]; i = p;
  }
  hk[i] = k; hv[i] = v;
}

static inline uint32_t max_hpop(uint64_t *restrict hk, uint32_t *restrict hv, size_t *restrict hlen) {
  uint32_t rv = hv[0];
  size_t last = --(*hlen);
  if (last > 0) {
    uint64_t lk = hk[last]; uint32_t lv = hv[last];
    size_t i = 0;
    for (;;) {
      size_t l = (i << 1) + 1;
      if (l >= last) break;
      size_t r = l + 1;
      size_t best = (r < last && hk[r] > hk[l]) ? r : l;
      if (lk >= hk[best]) break;
      hk[i] = hk[best]; hv[i] = hv[best]; i = best;
    }
    hk[i] = lk; hv[i] = lv;
  }
  return rv;
}

static uint64_t welsh_powell(const ColorCsr *restrict g, uint32_t *restrict color,
                             uint32_t *restrict order, uint32_t *restrict bin,
                             uint32_t *restrict used_c, uint32_t *restrict ep_p,
                             uint64_t *restrict out_h) {
  size_t n = g->n, md = g->max_deg;
  const uint32_t *restrict rp = g->row_ptr, *restrict ci = g->col_idx, *restrict deg = g->deg;
  for (size_t d = 0; d <= md; d++) bin[d] = 0;
  for (size_t u = 0; u < n; u++) { color[u] = UNCOLORED; bin[deg[u]]++; }
  uint32_t st = 0;
  for (size_t d = md + 1; d > 0; ) { d--; uint32_t c = bin[d]; bin[d] = st; st += c; }
  for (size_t u = 0; u < n; u++) order[bin[deg[u]]++] = (uint32_t)u;
  uint32_t nc = 0;
  for (size_t i = 0; i < n; i++) {
    size_t u = order[i];
    uint32_t ep = ++(*ep_p);
    for (size_t e = rp[u], hi = rp[u + 1]; e < hi; e++) {
      uint32_t c = color[ci[e]];
      if (c != UNCOLORED && c < MAX_COLORS) used_c[c] = ep;
    }
    uint32_t pick = 0;
    for (uint32_t c = 0; c < MAX_COLORS; c++) { if (used_c[c] != ep) { pick = c; break; } }
    color[u] = pick;
    if (pick + 1 > nc) nc = pick + 1;
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) h = (h ^ (uint64_t)color[i]) * 0x100000001b3ULL;
  *out_h = h;
  return (uint64_t)nc;
}

static uint64_t run_dsatur(const ColorCsr *restrict g, uint32_t *restrict color,
                           uint32_t *restrict sat, uint64_t *restrict bm0, uint64_t *restrict bm1,
                           uint64_t *restrict hk, uint32_t *restrict hv, uint64_t *restrict out_h) {
  size_t n = g->n, hlen = 0;
  const uint32_t *restrict rp = g->row_ptr, *restrict ci = g->col_idx, *restrict deg = g->deg;
  for (size_t u = 0; u < n; u++) {
    color[u] = UNCOLORED; sat[u] = 0; bm0[u] = 0; bm1[u] = 0;
    max_hpush(hk, hv, &hlen, ((uint64_t)deg[u] << 20) | (uint64_t)(n - 1 - u), (uint32_t)u);
  }
  uint32_t nc = 0;
  while (hlen > 0) {
    size_t u = max_hpop(hk, hv, &hlen);
    if (color[u] != UNCOLORED) continue;
    uint32_t pick = (bm0[u] != ~0ULL) ? (uint32_t)__builtin_ctzll(~bm0[u])
                                      : (64U + (uint32_t)__builtin_ctzll(~bm1[u]));
    color[u] = pick;
    if (pick + 1 > nc) nc = pick + 1;
    for (size_t e = rp[u], hi = rp[u + 1]; e < hi; e++) {
      size_t v = ci[e];
      if (color[v] == UNCOLORED) {
        bool added = false;
        if (pick < 64) {
          uint64_t bit = 1ULL << pick;
          if ((bm0[v] & bit) == 0) { bm0[v] |= bit; added = true; }
        } else {
          uint64_t bit = 1ULL << (pick - 64);
          if ((bm1[v] & bit) == 0) { bm1[v] |= bit; added = true; }
        }
        if (added) {
          uint32_t ns = ++sat[v];
          uint64_t key = ((uint64_t)ns << 40) | ((uint64_t)deg[v] << 20) | (uint64_t)(n - 1 - v);
          max_hpush(hk, hv, &hlen, key, (uint32_t)v);
        }
      }
    }
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) h = (h ^ (uint64_t)color[i]) * 0x100000001b3ULL;
  *out_h = h;
  return (uint64_t)nc;
}

int main(void) {
  size_t n = 16384;
  ColorCsr g0 = build_color(n, 16, 0x0338c0100038ULL);
  ColorCsr g1 = build_color(n, 16, 0x0338c0109938ULL);
  size_t md = (g0.max_deg > g1.max_deg) ? g0.max_deg : g1.max_deg;
  size_t mm = (g0.m2 > g1.m2) ? g0.m2 : g1.m2;
  uint32_t *color = (uint32_t *)malloc(n * 4), *order = (uint32_t *)malloc(n * 4);
  uint32_t *bin = (uint32_t *)malloc((md + 4) * 4), *used_c = (uint32_t *)calloc(MAX_COLORS, 4);
  uint32_t *sat = (uint32_t *)malloc(n * 4), *hv = (uint32_t *)malloc((mm + n * 2 + 16) * 4);
  uint64_t *bm0 = (uint64_t *)malloc(n * 8), *bm1 = (uint64_t *)malloc(n * 8);
  uint64_t *hk = (uint64_t *)malloc((mm + n * 2 + 16) * 8);
  uint32_t epoch = 0;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 4; r++) {
    const ColorCsr *g = ((r & 1) == 0) ? &g0 : &g1;
    uint64_t hw = 0, hd = 0;
    uint64_t cw = welsh_powell(g, color, order, bin, used_c, &epoch, &hw);
    uint64_t cd = run_dsatur(g, color, sat, bm0, bm1, hk, hv, &hd);
    checksum = (checksum ^ cw ^ (cd << 16) ^ hw ^ hd) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0171_welsh_powell_dsatur_color checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g0.row_ptr); free(g0.col_idx); free(g0.deg);
  free(g1.row_ptr); free(g1.col_idx); free(g1.deg);
  free(color); free(order); free(bin); free(used_c); free(sat); free(bm0); free(bm1);
  free(hk); free(hv);
  return 0;
}
