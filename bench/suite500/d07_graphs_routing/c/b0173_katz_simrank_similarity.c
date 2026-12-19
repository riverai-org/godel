#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const double KATZ_ALPHA = 0.04;
static const double SIM_C = 0.80;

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

typedef struct { size_t n; uint32_t *in_ptr, *in_col; double *inv_in; } InCsr;

static InCsr build_in(size_t n, size_t avg_in, uint64_t seed) {
  size_t m = n * avg_in;
  uint32_t *ip = (uint32_t *)malloc((n + 1) * 4), *ic = (uint32_t *)malloc(m * 4);
  double *inv = (double *)malloc(n * 8);
  uint64_t rng = seed;
  for (size_t v = 0; v < n; v++) {
    ip[v] = (uint32_t)(v * avg_in);
    inv[v] = 1.0 / (double)avg_in;
    for (size_t k = 0; k < avg_in; k++) {
      rng = splitmix64(rng);
      size_t u = (k == 0) ? ((v + n - 1) % n) : (k == 1 ? ((v + 7) % n) : ((size_t)rng % n));
      ic[v * avg_in + k] = (uint32_t)u;
    }
  }
  ip[n] = (uint32_t)m;
  InCsr g = {n, ip, ic, inv};
  return g;
}

static uint64_t run_katz(const InCsr *restrict g, size_t iters, double *restrict x,
                         double *restrict nxt) {
  size_t n = g->n;
  const uint32_t *restrict ip = g->in_ptr, *restrict ic = g->in_col;
  for (size_t i = 0; i < n; i++) x[i] = 1.0;
  for (size_t it = 0; it < iters; it++) {
    for (size_t v = 0; v < n; v++) {
      double s = 0.0;
      for (size_t e = ip[v], hi = ip[v + 1]; e < hi; e++) s += x[ic[e]];
      nxt[v] = 1.0 + KATZ_ALPHA * s;
    }
    for (size_t i = 0; i < n; i++) x[i] = nxt[i];
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) h = (h ^ q_e6(x[i])) * 0x100000001b3ULL;
  return h;
}

static uint64_t run_simrank(const InCsr *restrict g, size_t iters, double *restrict s,
                            double *restrict nxt) {
  size_t n = g->n;
  const uint32_t *restrict ip = g->in_ptr, *restrict ic = g->in_col;
  const double *restrict inv = g->inv_in;
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < n; j++) s[i * n + j] = (i == j) ? 1.0 : 0.0;
  }
  for (size_t it = 0; it < iters; it++) {
    for (size_t u = 0; u < n; u++) {
      size_t ulo = ip[u], uhi = ip[u + 1];
      double iu = inv[u];
      nxt[u * n + u] = 1.0;
      for (size_t v = u + 1; v < n; v++) {
        size_t vlo = ip[v], vhi = ip[v + 1];
        double acc = 0.0;
        for (size_t eu = ulo; eu < uhi; eu++) {
          const double *restrict arow = s + (size_t)ic[eu] * n;
          for (size_t ev = vlo; ev < vhi; ev++) acc += arow[ic[ev]];
        }
        double val = SIM_C * acc * iu * inv[v];
        nxt[u * n + v] = val;
        nxt[v * n + u] = val;
      }
    }
    for (size_t i = 0; i < n * n; i++) s[i] = nxt[i];
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) {
    for (size_t j = i + 1; j < n; j++) h = (h ^ q_e6(s[i * n + j])) * 0x100000001b3ULL;
  }
  return h;
}

int main(void) {
  InCsr gk = build_in(32768, 6, 0x03434a720043ULL);
  InCsr gs = build_in(144, 5, 0x034351aa0043ULL);
  double *kx = (double *)malloc(gk.n * 8), *kn = (double *)malloc(gk.n * 8);
  double *sm = (double *)malloc(gs.n * gs.n * 8), *sn = (double *)malloc(gs.n * gs.n * 8);
  uint64_t t0 = clock_ns();
  uint64_t hk = run_katz(&gk, 36, kx, kn);
  uint64_t hs = run_simrank(&gs, 24, sm, sn);
  uint64_t checksum = (hk ^ hs) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();
  printf("RESULT b0173_katz_simrank_similarity checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(gk.in_ptr); free(gk.in_col); free(gk.inv_in);
  free(gs.in_ptr); free(gs.in_col); free(gs.inv_in);
  free(kx); free(kn); free(sm); free(sn);
  return 0;
}
