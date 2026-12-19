#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_VERTS = 4096, WORDS = 64 };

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

typedef struct { size_t n; uint32_t *row_ptr, *col_idx, *init_indeg; } DagCsr;

static DagCsr build_dag(size_t n, size_t out_deg, uint64_t seed) {
  uint32_t *perm = (uint32_t *)malloc(n * 4);
  for (size_t i = 0; i < n; i++) perm[i] = (uint32_t)i;
  uint64_t rng = seed;
  for (size_t i = 0; i < n; i++) {
    rng = splitmix64(rng);
    size_t j = (size_t)rng % n;
    uint32_t t = perm[i]; perm[i] = perm[j]; perm[j] = t;
  }
  uint32_t *eu = (uint32_t *)malloc(n * out_deg * 4), *ev = (uint32_t *)malloc(n * out_deg * 4);
  uint32_t *odeg = (uint32_t *)calloc(n, 4), *indeg = (uint32_t *)calloc(n, 4);
  size_t m = 0;
  for (size_t pos = 0; pos < n; pos++) {
    size_t u = perm[pos], rem = n - 1 - pos;
    if (rem > 0) {
      size_t span = (rem < 256) ? rem : 256;
      for (size_t k = 0; k < out_deg; k++) {
        rng = splitmix64(rng);
        size_t v = perm[pos + 1 + ((size_t)rng % span)];
        eu[m] = (uint32_t)u; ev[m++] = (uint32_t)v; odeg[u]++; indeg[v]++;
      }
    }
  }
  uint32_t *rp = (uint32_t *)calloc(n + 1, 4);
  for (size_t i = 0; i < n; i++) rp[i + 1] = rp[i] + odeg[i];
  uint32_t *ci = (uint32_t *)malloc(rp[n] * 4), *cur = (uint32_t *)malloc(n * 4);
  for (size_t i = 0; i < n; i++) cur[i] = rp[i];
  for (size_t e = 0; e < m; e++) ci[cur[eu[e]]++] = ev[e];
  free(perm); free(eu); free(ev); free(odeg); free(cur);
  DagCsr g = {n, rp, ci, indeg};
  return g;
}

static uint64_t run_closure(const DagCsr *restrict g, const uint32_t *restrict qu,
                            const uint32_t *restrict qv, size_t nq, uint32_t *restrict indeg,
                            uint32_t *restrict order, uint64_t *restrict bits,
                            uint64_t *restrict out_qh) {
  size_t n = g->n, qh = 0, qt = 0;
  const uint32_t *restrict rp = g->row_ptr, *restrict ci = g->col_idx;
  for (size_t i = 0; i < n; i++) {
    indeg[i] = g->init_indeg[i];
    if (indeg[i] == 0) order[qt++] = (uint32_t)i;
  }
  while (qh < qt) {
    size_t u = order[qh++];
    for (size_t e = rp[u], hi = rp[u + 1]; e < hi; e++) {
      size_t v = ci[e];
      if (--indeg[v] == 0) order[qt++] = (uint32_t)v;
    }
  }
  for (size_t i = 0; i < n * WORDS; i++) bits[i] = 0;
  for (size_t ri = 0; ri < qt; ri++) {
    size_t u = order[qt - 1 - ri];
    uint64_t *restrict urow = bits + u * WORDS;
    urow[u >> 6] |= (1ULL << (u & 63));
    for (size_t e = rp[u], hi = rp[u + 1]; e < hi; e++) {
      const uint64_t *restrict vrow = bits + (size_t)ci[e] * WORDS;
      for (size_t w = 0; w < WORDS; w++) urow[w] |= vrow[w];
    }
  }
  uint64_t tp = 0;
  for (size_t i = 0; i < n * WORDS; i++) tp += (uint64_t)__builtin_popcountll(bits[i]);
  uint64_t hits = 0, qacc = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < nq; i++) {
    size_t u = qu[i], v = qv[i];
    uint64_t reach = (bits[u * WORDS + (v >> 6)] >> (v & 63)) & 1ULL;
    hits += reach;
    qacc = (qacc ^ (reach * (uint64_t)(i + 1))) * 0x100000001b3ULL;
  }
  *out_qh = qacc ^ (hits << 32);
  return tp;
}

int main(void) {
  DagCsr g0 = build_dag(N_VERTS, 4, 0x0347b1750047ULL);
  DagCsr g1 = build_dag(N_VERTS, 4, 0x0347b1759947ULL);
  uint32_t *qu = (uint32_t *)malloc(8192 * 4), *qv = (uint32_t *)malloc(8192 * 4);
  uint64_t rng = 0x13572468ace01234ULL;
  for (size_t i = 0; i < 8192; i++) {
    rng = splitmix64(rng); qu[i] = (uint32_t)((size_t)rng % N_VERTS);
    rng = splitmix64(rng); qv[i] = (uint32_t)((size_t)rng % N_VERTS);
  }
  uint32_t *indeg = (uint32_t *)malloc(N_VERTS * 4), *order = (uint32_t *)malloc(N_VERTS * 4);
  uint64_t *bits = (uint64_t *)malloc((size_t)N_VERTS * WORDS * 8);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 16; r++) {
    uint64_t qh = 0;
    uint64_t tp = run_closure((r & 1) == 0 ? &g0 : &g1, qu, qv, 8192, indeg, order, bits, &qh);
    checksum = (checksum ^ tp ^ qh) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0176_dag_bitset_reachability checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g0.row_ptr); free(g0.col_idx); free(g0.init_indeg);
  free(g1.row_ptr); free(g1.col_idx); free(g1.init_indeg);
  free(qu); free(qv); free(indeg); free(order); free(bits);
  return 0;
}
