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

typedef struct { size_t n, m; uint32_t *row_ptr, *col_idx; } EulerCsr;

static EulerCsr build_euler(size_t n, size_t cycles, size_t cyc_len, uint64_t seed) {
  size_t m = n + cycles * cyc_len;
  uint32_t *eu = (uint32_t *)malloc(m * 4), *ev = (uint32_t *)malloc(m * 4);
  uint32_t *deg = (uint32_t *)calloc(n, 4);
  size_t idx = 0;
  for (size_t i = 0; i < n; i++) {
    eu[idx] = (uint32_t)i; ev[idx++] = (uint32_t)((i + 1) % n); deg[i]++;
  }
  uint64_t rng = seed;
  for (size_t c = 0; c < cycles; c++) {
    rng = splitmix64(rng);
    size_t start = (size_t)rng % n, cur = start;
    for (size_t k = 0; k < cyc_len; k++) {
      size_t nxt = (k + 1 == cyc_len) ? start : (rng = splitmix64(rng), (size_t)rng % n);
      eu[idx] = (uint32_t)cur; ev[idx++] = (uint32_t)nxt; deg[cur]++;
      cur = nxt;
    }
  }
  uint32_t *rp = (uint32_t *)calloc(n + 1, 4);
  for (size_t i = 0; i < n; i++) rp[i + 1] = rp[i] + deg[i];
  uint32_t *ci = (uint32_t *)malloc(m * 4), *curp = (uint32_t *)malloc(n * 4);
  for (size_t i = 0; i < n; i++) curp[i] = rp[i];
  for (size_t e = 0; e < m; e++) ci[curp[eu[e]]++] = ev[e];
  free(eu); free(ev); free(deg); free(curp);
  EulerCsr g = {n, m, rp, ci};
  return g;
}

static uint64_t run_hierholzer(const EulerCsr *restrict g, size_t start, uint32_t *restrict it,
                               uint32_t *restrict st, uint32_t *restrict circuit,
                               uint64_t *restrict out_len) {
  const uint32_t *restrict rp = g->row_ptr, *restrict ci = g->col_idx;
  for (size_t i = 0; i < g->n; i++) it[i] = rp[i];
  size_t stop = 1, clen = 0;
  st[0] = (uint32_t)start;
  while (stop > 0) {
    size_t u = st[stop - 1];
    uint32_t ei = it[u], hi = rp[u + 1];
    if (ei < hi) { it[u] = ei + 1; st[stop++] = ci[ei]; }
    else { stop--; circuit[clen++] = (uint32_t)u; }
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < clen; i++) h = (h ^ (uint64_t)circuit[i]) * 0x100000001b3ULL;
  *out_len = (uint64_t)clen;
  return h;
}

int main(void) {
  EulerCsr g0 = build_euler(32768, 40960, 8, 0x0324e01e0024ULL);
  EulerCsr g1 = build_euler(32768, 40960, 8, 0x0324e01e9924ULL);
  uint32_t *it = (uint32_t *)malloc(g0.n * 4);
  uint32_t *st = (uint32_t *)malloc((g0.m + 4) * 4);
  uint32_t *circuit = (uint32_t *)malloc((g0.m + 4) * 4);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 8; r++) {
    const EulerCsr *g = ((r & 1) == 0) ? &g0 : &g1;
    uint64_t clen = 0;
    uint64_t h = run_hierholzer(g, (r * 997) % g->n, it, st, circuit, &clen);
    checksum = (checksum ^ clen ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0162_hierholzer_euler_circuit checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g0.row_ptr); free(g0.col_idx); free(g1.row_ptr); free(g1.col_idx);
  free(it); free(st); free(circuit);
  return 0;
}
