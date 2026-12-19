#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

static inline uint64_t q_e6(double x) {
  double shifted = x * 1000000.0 + 6755399441055744.0;
  uint64_t bits;
  memcpy(&bits, &shifted, sizeof(bits));
  return bits - 0x4338000000000000ULL;
}

typedef struct { size_t n; uint32_t *f_ptr, *f_col, *r_ptr, *r_col; } HitsCsr;

static HitsCsr build_hits(size_t n, uint64_t seed) {
  size_t cap = n * 10;
  uint32_t *eu = (uint32_t *)malloc(cap * 4), *ev = (uint32_t *)malloc(cap * 4);
  uint32_t *fdeg = (uint32_t *)calloc(n, 4), *rdeg = (uint32_t *)calloc(n, 4);
  size_t elen = 0;
  uint64_t rng = seed;
  for (size_t u = 0; u < n; u++) {
    rng = splitmix64(rng);
    size_t d = ((u & 15) == 0) ? 16 : (4 + ((size_t)rng & 3));
    for (size_t k = 0; k < d; k++) {
      rng = splitmix64(rng);
      size_t v = (k < 2) ? (((size_t)rng & 511) % n) : ((size_t)rng % n);
      eu[elen] = (uint32_t)u; ev[elen++] = (uint32_t)v;
      fdeg[u]++; rdeg[v]++;
    }
  }
  uint32_t *fp = (uint32_t *)calloc(n + 1, 4), *rp = (uint32_t *)calloc(n + 1, 4);
  for (size_t i = 0; i < n; i++) { fp[i + 1] = fp[i] + fdeg[i]; rp[i + 1] = rp[i] + rdeg[i]; }
  uint32_t *fcol = (uint32_t *)malloc(fp[n] * 4), *rcol = (uint32_t *)malloc(rp[n] * 4);
  uint32_t *fc = (uint32_t *)malloc(n * 4), *rc = (uint32_t *)malloc(n * 4);
  for (size_t i = 0; i < n; i++) { fc[i] = fp[i]; rc[i] = rp[i]; }
  for (size_t e = 0; e < elen; e++) {
    fcol[fc[eu[e]]++] = ev[e];
    rcol[rc[ev[e]]++] = eu[e];
  }
  free(eu); free(ev); free(fdeg); free(rdeg); free(fc); free(rc);
  HitsCsr g = {n, fp, fcol, rp, rcol};
  return g;
}

static uint64_t hits_run(const HitsCsr *restrict g, size_t iters, double *restrict hub,
                         double *restrict auth, double *restrict out_d1) {
  size_t n = g->n;
  double inv_sn = 1.0 / sqrt((double)n);
  for (size_t i = 0; i < n; i++) { hub[i] = inv_sn; auth[i] = inv_sn; }
  const uint32_t *restrict fp = g->f_ptr, *restrict fc = g->f_col;
  const uint32_t *restrict rp = g->r_ptr, *restrict rc = g->r_col;
  double diff_l1 = 0.0;
  for (size_t it = 0; it < iters; it++) {
    double asq = 0.0;
    for (size_t v = 0; v < n; v++) {
      double s = 0.0;
      for (size_t e = rp[v], hi = rp[v + 1]; e < hi; e++) s += hub[rc[e]];
      auth[v] = s; asq += s * s;
    }
    double ia = (asq > 0.0) ? (1.0 / sqrt(asq)) : 0.0;
    for (size_t v = 0; v < n; v++) auth[v] *= ia;
    double hsq = 0.0;
    diff_l1 = 0.0;
    for (size_t u = 0; u < n; u++) {
      double oh = hub[u], s = 0.0;
      for (size_t e = fp[u], hi = fp[u + 1]; e < hi; e++) s += auth[fc[e]];
      hub[u] = s; hsq += s * s;
      double d = s - oh;
      diff_l1 += (d < 0.0) ? -d : d;
    }
    double ih = (hsq > 0.0) ? (1.0 / sqrt(hsq)) : 0.0;
    for (size_t u = 0; u < n; u++) hub[u] *= ih;
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i += 13) {
    h = (h ^ q_e6(hub[i] * 100.0) ^ (q_e6(auth[i] * 100.0) << 24)) * 0x100000001b3ULL;
  }
  *out_d1 = diff_l1;
  return h;
}

int main(void) {
  HitsCsr g = build_hits(32768, 0x033041750030ULL);
  double *hub = (double *)malloc(g.n * 8), *auth = (double *)malloc(g.n * 8);
  uint64_t t0 = clock_ns();
  double d1 = 0.0;
  uint64_t h1 = hits_run(&g, 24, hub, auth, &d1);
  uint64_t checksum = (h1 ^ q_e6(d1)) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();
  printf("RESULT b0167_hits_hub_authority checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g.f_ptr); free(g.f_col); free(g.r_ptr); free(g.r_col); free(hub); free(auth);
  return 0;
}
