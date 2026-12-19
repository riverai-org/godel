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

typedef struct { size_t n, m; uint32_t *eu, *ev, *row_ptr, *col_idx, *edge_id; } SimpleCsr;

static SimpleCsr build_clustered(size_t n, size_t cl_sz, uint64_t seed) {
  size_t cap = n * 10;
  uint32_t *eu = (uint32_t *)malloc(cap * 4), *ev = (uint32_t *)malloc(cap * 4);
  size_t m = 0, ncl = n / cl_sz;
  uint64_t rng = seed;
  for (size_t cl = 0; cl < ncl; cl++) {
    size_t base = cl * cl_sz;
    for (size_t i = 0; i < cl_sz; i++) {
      for (size_t j = i + 1; j < cl_sz; j++) {
        rng = splitmix64(rng);
        uint64_t prob = (i < cl_sz / 2 && j < cl_sz / 2) ? 3ULL : 1ULL;
        if ((rng & 3ULL) < prob) { eu[m] = (uint32_t)(base + i); ev[m++] = (uint32_t)(base + j); }
      }
    }
    if (cl + 1 < ncl) {
      for (size_t k = 0; k < 4; k++) {
        rng = splitmix64(rng);
        eu[m] = (uint32_t)(base + (((size_t)rng + k) % cl_sz));
        ev[m++] = (uint32_t)((cl + 1) * cl_sz + ((size_t)(rng >> 8) % cl_sz));
      }
    }
  }
  uint32_t *deg = (uint32_t *)calloc(n, 4);
  for (size_t e = 0; e < m; e++) { deg[eu[e]]++; deg[ev[e]]++; }
  uint32_t *rp = (uint32_t *)calloc(n + 1, 4);
  for (size_t i = 0; i < n; i++) rp[i + 1] = rp[i] + deg[i];
  size_t m2 = rp[n];
  uint32_t *ci = (uint32_t *)malloc(m2 * 4), *eid = (uint32_t *)malloc(m2 * 4);
  uint32_t *cur = (uint32_t *)malloc(n * 4);
  for (size_t i = 0; i < n; i++) cur[i] = rp[i];
  for (size_t e = 0; e < m; e++) {
    size_t a = eu[e], b = ev[e];
    size_t pa = cur[a]++; ci[pa] = (uint32_t)b; eid[pa] = (uint32_t)e;
    size_t pb = cur[b]++; ci[pb] = (uint32_t)a; eid[pb] = (uint32_t)e;
  }
  for (size_t u = 0; u < n; u++) {
    size_t lo = rp[u], hi = rp[u + 1];
    for (size_t i = lo + 1; i < hi; i++) {
      uint32_t kc = ci[i], ke = eid[i];
      size_t j = i;
      while (j > lo && ci[j - 1] > kc) { ci[j] = ci[j - 1]; eid[j] = eid[j - 1]; j--; }
      ci[j] = kc; eid[j] = ke;
    }
  }
  free(deg); free(cur);
  SimpleCsr g = {n, m, eu, ev, rp, ci, eid};
  return g;
}

static inline void dec_edge(uint32_t *restrict sup, uint32_t *restrict pos,
                            uint32_t *restrict order, uint32_t *restrict bin, size_t e,
                            uint32_t cur_sup) {
  uint32_t se = sup[e];
  if (se > cur_sup) {
    size_t pe = pos[e], pw = bin[se], w = order[pw];
    if (e != w) {
      pos[e] = (uint32_t)pw; order[pe] = (uint32_t)w;
      pos[w] = (uint32_t)pe; order[pw] = (uint32_t)e;
    }
    bin[se] = (uint32_t)(pw + 1);
    sup[e] = se - 1;
  }
}

static uint64_t run_ktruss(const SimpleCsr *restrict g, uint32_t *restrict sup,
                           uint32_t *restrict pos, uint32_t *restrict order,
                           uint32_t *restrict bin, uint8_t *restrict removed,
                           uint64_t *restrict out_h) {
  size_t m = g->m, max_s = 0;
  const uint32_t *restrict eu = g->eu, *restrict ev = g->ev;
  const uint32_t *restrict rp = g->row_ptr, *restrict ci = g->col_idx, *restrict eid = g->edge_id;
  for (size_t e = 0; e < m; e++) {
    size_t u = eu[e], v = ev[e];
    size_t iu = rp[u], hu = rp[u + 1], iv = rp[v], hv = rp[v + 1];
    uint32_t cnt = 0;
    while (iu < hu && iv < hv) {
      uint32_t nu = ci[iu], nv = ci[iv];
      if (nu == nv) { cnt++; iu++; iv++; }
      else if (nu < nv) iu++; else iv++;
    }
    sup[e] = cnt; removed[e] = 0;
    if (cnt > max_s) max_s = cnt;
  }
  for (size_t s = 0; s <= max_s; s++) bin[s] = 0;
  for (size_t e = 0; e < m; e++) bin[sup[e]]++;
  uint32_t start = 0;
  for (size_t s = 0; s <= max_s; s++) { uint32_t num = bin[s]; bin[s] = start; start += num; }
  for (size_t e = 0; e < m; e++) {
    uint32_t s = sup[e], p = bin[s]++;
    pos[e] = p; order[p] = (uint32_t)e;
  }
  for (size_t s = max_s; s > 0; s--) bin[s] = bin[s - 1];
  bin[0] = 0;
  uint32_t max_truss = 2;
  for (size_t i = 0; i < m; i++) {
    size_t e = order[i]; uint32_t se = sup[e];
    if (se + 2 > max_truss) max_truss = se + 2;
    removed[e] = 1;
    size_t u = eu[e], v = ev[e];
    size_t iu = rp[u], hu = rp[u + 1], iv = rp[v], hv = rp[v + 1];
    while (iu < hu && iv < hv) {
      uint32_t nu = ci[iu], nv = ci[iv];
      if (nu == nv) {
        size_t e1 = eid[iu], e2 = eid[iv];
        if (!removed[e1] && !removed[e2]) {
          dec_edge(sup, pos, order, bin, e1, se);
          dec_edge(sup, pos, order, bin, e2, se);
        }
        iu++; iv++;
      } else if (nu < nv) iu++; else iv++;
    }
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t e = 0; e < m; e++) h = (h ^ (uint64_t)(sup[e] + 2)) * 0x100000001b3ULL;
  *out_h = h;
  return (uint64_t)max_truss;
}

int main(void) {
  SimpleCsr g0 = build_clustered(16384, 16, 0x033470550034ULL);
  SimpleCsr g1 = build_clustered(16384, 16, 0x033470559934ULL);
  size_t mm = (g0.m > g1.m) ? g0.m : g1.m;
  uint32_t *sup = (uint32_t *)malloc(mm * 4), *pos = (uint32_t *)malloc(mm * 4);
  uint32_t *order = (uint32_t *)malloc(mm * 4), *bin = (uint32_t *)malloc(68 * 4);
  uint8_t *removed = (uint8_t *)malloc(mm);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 4; r++) {
    uint64_t h = 0;
    uint64_t mt = run_ktruss((r & 1) == 0 ? &g0 : &g1, sup, pos, order, bin, removed, &h);
    checksum = (checksum ^ mt ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0170_ktruss_triangle_peeling checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g0.eu); free(g0.ev); free(g0.row_ptr); free(g0.col_idx); free(g0.edge_id);
  free(g1.eu); free(g1.ev); free(g1.row_ptr); free(g1.col_idx); free(g1.edge_id);
  free(sup); free(pos); free(order); free(bin); free(removed);
  return 0;
}
