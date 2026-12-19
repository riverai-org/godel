#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const double ALPHA = 0.20;
static const double EPS = 0.000002;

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
  uint32_t *row_ptr, *col_idx;
  double *inv_deg, *thresh;
} OutCsr;

static OutCsr build_out(size_t n, uint64_t seed) {
  size_t cap = n * 12;
  uint32_t *eu = (uint32_t *)malloc(cap * 4), *ev = (uint32_t *)malloc(cap * 4);
  uint32_t *deg = (uint32_t *)calloc(n, 4);
  size_t elen = 0;
  uint64_t rng = seed;
  for (size_t u = 0; u < n; u++) {
    rng = splitmix64(rng);
    size_t d = 4 + ((size_t)rng & 7);
    size_t blk = u & ~(size_t)127;
    for (size_t k = 0; k < d; k++) {
      rng = splitmix64(rng);
      size_t v = (k < 4) ? ((blk + ((size_t)rng & 127)) % n) : ((size_t)rng % n);
      eu[elen] = (uint32_t)u; ev[elen++] = (uint32_t)v; deg[u]++;
    }
  }
  uint32_t *rp = (uint32_t *)calloc(n + 1, 4);
  for (size_t i = 0; i < n; i++) rp[i + 1] = rp[i] + deg[i];
  uint32_t *ci = (uint32_t *)malloc(rp[n] * 4), *cur = (uint32_t *)malloc(n * 4);
  double *inv_deg = (double *)malloc(n * 8), *thresh = (double *)malloc(n * 8);
  for (size_t i = 0; i < n; i++) {
    cur[i] = rp[i];
    double df = (double)deg[i];
    inv_deg[i] = 1.0 / df;
    thresh[i] = EPS * df;
  }
  for (size_t e = 0; e < elen; e++) ci[cur[eu[e]]++] = ev[e];
  free(eu); free(ev); free(deg); free(cur);
  OutCsr g = {n, rp, ci, inv_deg, thresh};
  return g;
}

static uint64_t ppr_query(const OutCsr *restrict g, size_t seed, double *restrict p,
                          double *restrict r, uint32_t *restrict stamp, uint8_t *restrict in_q,
                          uint32_t *restrict touched, uint32_t *restrict q, size_t qcap,
                          uint32_t *restrict ep_p, uint64_t *restrict out_h) {
  uint32_t ep = ++(*ep_p);
  size_t mask = qcap - 1;
  stamp[seed] = ep; p[seed] = 0.0; r[seed] = 1.0;
  touched[0] = (uint32_t)seed; size_t tlen = 1;
  q[0] = (uint32_t)seed; in_q[seed] = 1;
  size_t qh = 0, qt = 1;
  uint64_t pushes = 0;
  double oma = 1.0 - ALPHA;
  const uint32_t *restrict rp = g->row_ptr, *restrict ci = g->col_idx;
  const double *restrict inv_deg = g->inv_deg, *restrict thresh = g->thresh;
  while (qh != qt) {
    size_t u = q[qh]; qh = (qh + 1) & mask;
    in_q[u] = 0;
    double ru = r[u];
    if (ru <= thresh[u]) continue;
    p[u] += ALPHA * ru;
    r[u] = 0.0;
    double pv = oma * ru * inv_deg[u];
    pushes++;
    for (size_t e = rp[u], hi = rp[u + 1]; e < hi; e++) {
      size_t v = ci[e];
      if (stamp[v] != ep) { stamp[v] = ep; p[v] = 0.0; r[v] = pv; touched[tlen++] = (uint32_t)v; }
      else r[v] += pv;
      if (!in_q[v] && r[v] > thresh[v]) { in_q[v] = 1; q[qt] = (uint32_t)v; qt = (qt + 1) & mask; }
    }
  }
  double sum_p = 0.0;
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < tlen; i++) {
    size_t u = touched[i];
    double pu = p[u];
    sum_p += pu;
    if (pu > 0.0001) h = (h ^ ((uint64_t)u * 31ULL + q_e6(pu))) * 0x100000001b3ULL;
  }
  *out_h = h ^ q_e6(sum_p) ^ ((uint64_t)tlen << 40);
  return pushes;
}

int main(void) {
  OutCsr g = build_out(32768, 0x0329bb000029ULL);
  size_t qcap = 1;
  while (qcap < g.n * 2) qcap <<= 1;
  double *p = (double *)malloc(g.n * 8), *r = (double *)malloc(g.n * 8);
  uint32_t *stamp = (uint32_t *)calloc(g.n, 4), *touched = (uint32_t *)malloc(g.n * 4);
  uint32_t *q = (uint32_t *)malloc(qcap * 4);
  uint8_t *in_q = (uint8_t *)calloc(g.n, 1);
  uint32_t epoch = 0;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t qi = 0; qi < 16; qi++) {
    uint64_t h = 0;
    uint64_t pushes = ppr_query(&g, (qi * 1997 + 11) % g.n, p, r, stamp, in_q, touched, q, qcap,
                                &epoch, &h);
    checksum = (checksum ^ pushes ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0166_personalized_pagerank checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g.row_ptr); free(g.col_idx); free(g.inv_deg); free(g.thresh);
  free(p); free(r); free(stamp); free(touched); free(q); free(in_q);
  return 0;
}
