#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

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
  size_t n, m;
  uint32_t *eu, *ev, *ew, *row_ptr, *col_idx, *csr_w;
} MstGraph;

static MstGraph build_mst(size_t n, size_t extra, uint64_t seed) {
  size_t m = n * (1 + extra);
  uint32_t *eu = (uint32_t *)malloc(m * 4), *ev = (uint32_t *)malloc(m * 4);
  uint32_t *ew = (uint32_t *)malloc(m * 4), *deg = (uint32_t *)calloc(n, 4);
  uint64_t rng = seed;
  size_t idx = 0;
  for (size_t u = 0; u < n; u++) {
    rng = splitmix64(rng);
    size_t v0 = (u + 1) % n;
    uint32_t w0 = (uint32_t)((rng & 16383ULL) + 1ULL);
    eu[idx] = (uint32_t)u; ev[idx] = (uint32_t)v0; ew[idx++] = w0;
    deg[u]++; deg[v0]++;
    for (size_t k = 0; k < extra; k++) {
      rng = splitmix64(rng);
      size_t v = (size_t)rng % n;
      if (v == u) v = (u + 7) % n;
      uint32_t w = (uint32_t)(((rng >> 20) & 65535ULL) + 1ULL);
      eu[idx] = (uint32_t)u; ev[idx] = (uint32_t)v; ew[idx++] = w;
      deg[u]++; deg[v]++;
    }
  }
  uint32_t *rp = (uint32_t *)calloc(n + 1, 4);
  for (size_t i = 0; i < n; i++) rp[i + 1] = rp[i] + deg[i];
  size_t m2 = rp[n];
  uint32_t *ci = (uint32_t *)malloc(m2 * 4), *cw = (uint32_t *)malloc(m2 * 4);
  uint32_t *cur = (uint32_t *)malloc(n * 4);
  for (size_t i = 0; i < n; i++) cur[i] = rp[i];
  for (size_t e = 0; e < m; e++) {
    size_t a = eu[e], b = ev[e]; uint32_t w = ew[e];
    size_t pa = cur[a]++; ci[pa] = (uint32_t)b; cw[pa] = w;
    size_t pb = cur[b]++; ci[pb] = (uint32_t)a; cw[pb] = w;
  }
  free(deg); free(cur);
  MstGraph g = {n, m, eu, ev, ew, rp, ci, cw};
  return g;
}

static inline size_t dsu_find(uint32_t *restrict par, size_t x) {
  while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; }
  return x;
}

static inline bool dsu_unite(uint32_t *restrict par, uint8_t *restrict rnk, size_t a, size_t b) {
  size_t ra = dsu_find(par, a), rb = dsu_find(par, b);
  if (ra == rb) return false;
  if (rnk[ra] < rnk[rb]) par[ra] = (uint32_t)rb;
  else { par[rb] = (uint32_t)ra; if (rnk[ra] == rnk[rb]) rnk[ra]++; }
  return true;
}

static uint64_t run_kruskal(const MstGraph *restrict g, uint32_t *restrict par, uint8_t *restrict rnk,
                            uint32_t *restrict ord0, uint32_t *restrict ord1) {
  size_t m = g->m;
  const uint32_t *restrict ew = g->ew, *restrict eu = g->eu, *restrict ev = g->ev;
  uint32_t cnt[256] = {0};
  for (size_t e = 0; e < m; e++) cnt[ew[e] & 255U]++;
  uint32_t sum = 0;
  for (size_t b = 0; b < 256; b++) { uint32_t c = cnt[b]; cnt[b] = sum; sum += c; }
  for (size_t e = 0; e < m; e++) ord0[cnt[ew[e] & 255U]++] = (uint32_t)e;
  for (size_t b = 0; b < 256; b++) cnt[b] = 0;
  for (size_t i = 0; i < m; i++) cnt[(ew[ord0[i]] >> 8) & 255U]++;
  sum = 0;
  for (size_t b = 0; b < 256; b++) { uint32_t c = cnt[b]; cnt[b] = sum; sum += c; }
  for (size_t i = 0; i < m; i++) { uint32_t e = ord0[i]; ord1[cnt[(ew[e] >> 8) & 255U]++] = e; }
  for (size_t i = 0; i < g->n; i++) { par[i] = (uint32_t)i; rnk[i] = 0; }
  uint64_t total = 0;
  size_t taken = 0;
  for (size_t i = 0; i < m; i++) {
    size_t e = ord1[i];
    if (dsu_unite(par, rnk, eu[e], ev[e])) {
      total += ew[e];
      if (++taken + 1 == g->n) break;
    }
  }
  return total;
}

static uint64_t run_boruvka(const MstGraph *restrict g, uint32_t *restrict par, uint8_t *restrict rnk,
                            uint32_t *restrict best_e, uint32_t *restrict best_w) {
  size_t n = g->n, comps = n;
  for (size_t i = 0; i < n; i++) { par[i] = (uint32_t)i; rnk[i] = 0; }
  uint64_t total = 0;
  const uint32_t *restrict eu = g->eu, *restrict ev = g->ev, *restrict ew = g->ew;
  while (comps > 1) {
    for (size_t i = 0; i < n; i++) { best_e[i] = NONE; best_w[i] = INF; }
    for (size_t e = 0; e < g->m; e++) {
      size_t ra = dsu_find(par, eu[e]), rb = dsu_find(par, ev[e]);
      if (ra != rb) {
        uint32_t w = ew[e];
        if (w < best_w[ra] || (w == best_w[ra] && (uint32_t)e < best_e[ra])) { best_w[ra] = w; best_e[ra] = (uint32_t)e; }
        if (w < best_w[rb] || (w == best_w[rb] && (uint32_t)e < best_e[rb])) { best_w[rb] = w; best_e[rb] = (uint32_t)e; }
      }
    }
    bool merged = false;
    for (size_t i = 0; i < n; i++) {
      uint32_t e = best_e[i];
      if (e != NONE && dsu_unite(par, rnk, eu[e], ev[e])) { total += ew[e]; comps--; merged = true; }
    }
    if (!merged) break;
  }
  return total;
}

static inline void hpush(uint32_t *restrict hk, uint32_t *restrict hv, size_t *restrict hlen,
                         uint32_t k, uint32_t v) {
  size_t i = (*hlen)++;
  while (i > 0) {
    size_t p = (i - 1) >> 1;
    if (hk[p] <= k) break;
    hk[i] = hk[p]; hv[i] = hv[p]; i = p;
  }
  hk[i] = k; hv[i] = v;
}

static inline void hpop(uint32_t *restrict hk, uint32_t *restrict hv, size_t *restrict hlen,
                        uint32_t *restrict ok, uint32_t *restrict ov) {
  *ok = hk[0]; *ov = hv[0];
  size_t last = --(*hlen);
  if (last > 0) {
    uint32_t lk = hk[last], lv = hv[last];
    size_t i = 0;
    for (;;) {
      size_t l = (i << 1) + 1;
      if (l >= last) break;
      size_t r = l + 1;
      size_t best = (r < last && hk[r] < hk[l]) ? r : l;
      if (lk <= hk[best]) break;
      hk[i] = hk[best]; hv[i] = hv[best]; i = best;
    }
    hk[i] = lk; hv[i] = lv;
  }
}

static uint64_t run_prim(const MstGraph *restrict g, uint32_t *restrict key, uint8_t *restrict in_mst,
                         uint32_t *restrict hk, uint32_t *restrict hv) {
  size_t n = g->n, hlen = 0;
  for (size_t i = 0; i < n; i++) { key[i] = INF; in_mst[i] = 0; }
  key[0] = 0; hpush(hk, hv, &hlen, 0, 0);
  uint64_t total = 0;
  const uint32_t *restrict rp = g->row_ptr, *restrict ci = g->col_idx, *restrict cw = g->csr_w;
  while (hlen > 0) {
    uint32_t w, u32; hpop(hk, hv, &hlen, &w, &u32);
    size_t u = u32;
    if (in_mst[u]) continue;
    in_mst[u] = 1; total += w;
    for (size_t e = rp[u], hi = rp[u + 1]; e < hi; e++) {
      size_t v = ci[e];
      if (!in_mst[v] && cw[e] < key[v]) { key[v] = cw[e]; hpush(hk, hv, &hlen, cw[e], (uint32_t)v); }
    }
  }
  return total;
}

int main(void) {
  size_t n = 16384;
  MstGraph g0 = build_mst(n, 5, 0x0321a5700021ULL);
  MstGraph g1 = build_mst(n, 5, 0x0321a5799921ULL);
  size_t m = g0.m;
  uint32_t *par = (uint32_t *)malloc(n * 4); uint8_t *rnk = (uint8_t *)malloc(n);
  uint32_t *ord0 = (uint32_t *)malloc(m * 4), *ord1 = (uint32_t *)malloc(m * 4);
  uint32_t *best_e = (uint32_t *)malloc(n * 4), *best_w = (uint32_t *)malloc(n * 4);
  uint32_t *key = (uint32_t *)malloc(n * 4); uint8_t *in_mst = (uint8_t *)malloc(n);
  uint32_t *hk = (uint32_t *)malloc((m * 2 + n + 16) * 4), *hv = (uint32_t *)malloc((m * 2 + n + 16) * 4);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 4; r++) {
    const MstGraph *g = ((r & 1) == 0) ? &g0 : &g1;
    uint64_t wk = run_kruskal(g, par, rnk, ord0, ord1);
    uint64_t wb = run_boruvka(g, par, rnk, best_e, best_w);
    uint64_t wp = run_prim(g, key, in_mst, hk, hv);
    uint64_t bad = (wk == wb && wb == wp) ? 0ULL : 0xdeadbeefULL;
    checksum = (checksum ^ wk ^ (wb << 1) ^ (wp << 2) ^ bad) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0161_mst_kruskal_boruvka_prim checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g0.eu); free(g0.ev); free(g0.ew); free(g0.row_ptr); free(g0.col_idx); free(g0.csr_w);
  free(g1.eu); free(g1.ev); free(g1.ew); free(g1.row_ptr); free(g1.col_idx); free(g1.csr_w);
  free(par); free(rnk); free(ord0); free(ord1); free(best_e); free(best_w);
  free(key); free(in_mst); free(hk); free(hv);
  return 0;
}
