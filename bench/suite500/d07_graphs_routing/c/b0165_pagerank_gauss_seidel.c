#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const double DAMP = 0.85;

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

typedef struct {
  size_t n;
  uint32_t *in_ptr, *in_col;
  double *inv_out;
  uint8_t *is_dangling;
} InCsr;

static InCsr build_web(size_t n, uint64_t seed) {
  size_t cap = n * 12;
  uint32_t *eu = (uint32_t *)malloc(cap * 4), *ev = (uint32_t *)malloc(cap * 4);
  uint32_t *odeg = (uint32_t *)calloc(n, 4), *ideg = (uint32_t *)calloc(n, 4);
  size_t elen = 0;
  uint64_t rng = seed;
  for (size_t u = 0; u < n; u++) {
    if ((u & 31) == 31) continue;
    rng = splitmix64(rng);
    size_t deg = 4 + (size_t)(rng & 7ULL);
    for (size_t k = 0; k < deg; k++) {
      rng = splitmix64(rng);
      size_t v = (k == 0) ? ((size_t)rng & 255)
                          : (k < 3 ? ((u + 1 + ((size_t)rng & 63)) % n) : ((size_t)rng % n));
      eu[elen] = (uint32_t)u; ev[elen++] = (uint32_t)v;
      odeg[u]++; ideg[v]++;
    }
  }
  uint32_t *in_ptr = (uint32_t *)calloc(n + 1, 4);
  for (size_t i = 0; i < n; i++) in_ptr[i + 1] = in_ptr[i] + ideg[i];
  uint32_t *in_col = (uint32_t *)malloc(in_ptr[n] * 4), *cur = (uint32_t *)malloc(n * 4);
  double *inv_out = (double *)calloc(n, sizeof(double));
  uint8_t *is_dang = (uint8_t *)calloc(n, 1);
  for (size_t i = 0; i < n; i++) {
    cur[i] = in_ptr[i];
    if (odeg[i] == 0) is_dang[i] = 1;
    else inv_out[i] = 1.0 / (double)odeg[i];
  }
  for (size_t e = 0; e < elen; e++) in_col[cur[ev[e]]++] = eu[e];
  free(eu); free(ev); free(odeg); free(ideg); free(cur);
  InCsr g = {n, in_ptr, in_col, inv_out, is_dang};
  return g;
}

static double pagerank_power(const InCsr *restrict g, size_t iters, double *restrict pr,
                             double *restrict nxt, double *restrict contrib) {
  size_t n = g->n;
  double inv_n = 1.0 / (double)n, l1 = 0.0;
  for (size_t i = 0; i < n; i++) pr[i] = inv_n;
  const uint32_t *restrict ip = g->in_ptr, *restrict ic = g->in_col;
  const double *restrict io = g->inv_out;
  const uint8_t *restrict dang_f = g->is_dangling;
  for (size_t it = 0; it < iters; it++) {
    double dang = 0.0;
    for (size_t i = 0; i < n; i++) {
      if (dang_f[i]) { dang += pr[i]; contrib[i] = 0.0; }
      else contrib[i] = pr[i] * io[i];
    }
    double base = (1.0 - DAMP + DAMP * dang) * inv_n;
    l1 = 0.0;
    for (size_t v = 0; v < n; v++) {
      double s = 0.0;
      for (size_t e = ip[v], hi = ip[v + 1]; e < hi; e++) s += contrib[ic[e]];
      double nv = base + DAMP * s;
      double diff = nv - pr[v];
      l1 += (diff < 0.0) ? -diff : diff;
      nxt[v] = nv;
    }
    for (size_t i = 0; i < n; i++) pr[i] = nxt[i];
  }
  return l1;
}

static double pagerank_gs(const InCsr *restrict g, size_t iters, double *restrict pr) {
  size_t n = g->n;
  double inv_n = 1.0 / (double)n, l1 = 0.0;
  for (size_t i = 0; i < n; i++) pr[i] = inv_n;
  const uint32_t *restrict ip = g->in_ptr, *restrict ic = g->in_col;
  const double *restrict io = g->inv_out;
  const uint8_t *restrict dang_f = g->is_dangling;
  for (size_t it = 0; it < iters; it++) {
    double dang = 0.0;
    for (size_t i = 0; i < n; i++) if (dang_f[i]) dang += pr[i];
    double base = (1.0 - DAMP + DAMP * dang) * inv_n;
    l1 = 0.0;
    for (size_t v = 0; v < n; v++) {
      double s = 0.0;
      for (size_t e = ip[v], hi = ip[v + 1]; e < hi; e++) {
        size_t u = ic[e];
        s += pr[u] * io[u];
      }
      double nv = base + DAMP * s;
      double diff = nv - pr[v];
      l1 += (diff < 0.0) ? -diff : diff;
      pr[v] = nv;
    }
  }
  return l1;
}

static uint64_t hash_ranks(const double *restrict pr, size_t n) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i += 17) h = (h ^ q_e6(pr[i] * (double)n)) * 0x100000001b3ULL;
  return h;
}

int main(void) {
  InCsr g = build_web(32768, 0x0328ba9e0028ULL);
  double *pr_p = (double *)malloc(g.n * 8), *pr_g = (double *)malloc(g.n * 8);
  double *nxt = (double *)malloc(g.n * 8), *contrib = (double *)malloc(g.n * 8);
  uint64_t t0 = clock_ns();
  double l1_p = pagerank_power(&g, 20, pr_p, nxt, contrib);
  double l1_g = pagerank_gs(&g, 20, pr_g);
  uint64_t hp = hash_ranks(pr_p, g.n), hg = hash_ranks(pr_g, g.n);
  uint64_t checksum = (hp ^ hg ^ q_e6(l1_p) ^ (q_e6(l1_g) << 20)) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();
  printf("RESULT b0165_pagerank_gauss_seidel checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g.in_ptr); free(g.in_col); free(g.inv_out); free(g.is_dangling);
  free(pr_p); free(pr_g); free(nxt); free(contrib);
  return 0;
}
