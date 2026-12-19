#define _POSIX_C_SOURCE 200809L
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
  uint32_t *eu, *ev, *ew, *row_ptr, *col_idx, *csr_w, *csr_eid;
} RoadCsr;

static RoadCsr build_grid(size_t rows, size_t cols, uint64_t seed) {
  size_t n = rows * cols, cap = n * 3;
  uint32_t *eu = (uint32_t *)malloc(cap * 4), *ev = (uint32_t *)malloc(cap * 4);
  uint32_t *ew = (uint32_t *)malloc(cap * 4), *deg = (uint32_t *)calloc(n, 4);
  size_t m = 0;
  uint64_t rng = seed;
  for (size_t r = 0; r < rows; r++) {
    for (size_t c = 0; c < cols; c++) {
      size_t u = r * cols + c;
      if (c + 1 < cols) {
        rng = splitmix64(rng);
        eu[m] = (uint32_t)u; ev[m] = (uint32_t)(u + 1); ew[m++] = (uint32_t)((rng & 63ULL) + 10ULL);
        deg[u]++; deg[u + 1]++;
      }
      if (r + 1 < rows) {
        rng = splitmix64(rng);
        eu[m] = (uint32_t)u; ev[m] = (uint32_t)(u + cols); ew[m++] = (uint32_t)((rng & 63ULL) + 10ULL);
        deg[u]++; deg[u + cols]++;
      }
      if (r + 1 < rows && c + 1 < cols && ((r ^ c) & 1) == 0) {
        rng = splitmix64(rng);
        eu[m] = (uint32_t)u; ev[m] = (uint32_t)(u + cols + 1); ew[m++] = (uint32_t)((rng & 63ULL) + 14ULL);
        deg[u]++; deg[u + cols + 1]++;
      }
    }
  }
  uint32_t *rp = (uint32_t *)calloc(n + 1, 4);
  for (size_t i = 0; i < n; i++) rp[i + 1] = rp[i] + deg[i];
  size_t m2 = rp[n];
  uint32_t *ci = (uint32_t *)malloc(m2 * 4), *cw = (uint32_t *)malloc(m2 * 4);
  uint32_t *ce = (uint32_t *)malloc(m2 * 4), *cur = (uint32_t *)malloc(n * 4);
  for (size_t i = 0; i < n; i++) cur[i] = rp[i];
  for (size_t e = 0; e < m; e++) {
    size_t a = eu[e], b = ev[e]; uint32_t w = ew[e];
    size_t pa = cur[a]++; ci[pa] = (uint32_t)b; cw[pa] = w; ce[pa] = (uint32_t)e;
    size_t pb = cur[b]++; ci[pb] = (uint32_t)a; cw[pb] = w; ce[pb] = (uint32_t)e;
  }
  free(deg); free(cur);
  RoadCsr g = {n, m, eu, ev, ew, rp, ci, cw, ce};
  return g;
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

static void run_dijk(const RoadCsr *restrict g, size_t src, uint32_t *restrict dist,
                     uint32_t *restrict pv, uint32_t *restrict pe, uint32_t *restrict hk,
                     uint32_t *restrict hv) {
  size_t n = g->n, hlen = 0;
  for (size_t i = 0; i < n; i++) { dist[i] = INF; pv[i] = NONE; pe[i] = NONE; }
  dist[src] = 0; hpush(hk, hv, &hlen, 0, (uint32_t)src);
  const uint32_t *restrict rp = g->row_ptr, *restrict ci = g->col_idx;
  const uint32_t *restrict cw = g->csr_w, *restrict ce = g->csr_eid;
  while (hlen > 0) {
    uint32_t d, u32; hpop(hk, hv, &hlen, &d, &u32);
    size_t u = u32;
    if (d != dist[u]) continue;
    for (size_t e = rp[u], hi = rp[u + 1]; e < hi; e++) {
      size_t v = ci[e]; uint32_t nd = d + cw[e];
      if (nd < dist[v]) { dist[v] = nd; pv[v] = (uint32_t)u; pe[v] = ce[e]; hpush(hk, hv, &hlen, nd, (uint32_t)v); }
    }
  }
}

int main(void) {
  RoadCsr g = build_grid(64, 64, 0x034457e10044ULL);
  size_t n = g.n, m = g.m, k = 36;
  uint32_t *dist = (uint32_t *)malloc(n * 4), *pv = (uint32_t *)malloc(n * 4), *pe = (uint32_t *)malloc(n * 4);
  uint32_t *apv = (uint32_t *)malloc(k * n * 4), *ape = (uint32_t *)malloc(k * n * 4);
  uint32_t *clos = (uint32_t *)malloc(k * k * 4);
  uint32_t *hk = (uint32_t *)malloc((m * 2 + n + 16) * 4), *hv = (uint32_t *)malloc((m * 2 + n + 16) * 4);
  uint32_t *mkey = (uint32_t *)malloc(k * 4), *mpar = (uint32_t *)malloc(k * 4);
  uint8_t *min_f = (uint8_t *)malloc(k), *sub_e = (uint8_t *)malloc(m), *is_term = (uint8_t *)malloc(n);
  uint32_t *tdeg = (uint32_t *)malloc(n * 4), *q = (uint32_t *)malloc(n * 4);
  uint32_t terms[36];
  uint64_t rng = 0xabcdef0123456789ULL;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 3; r++) {
    for (size_t i = 0; i < k; i++) { rng = splitmix64(rng); terms[i] = (uint32_t)((size_t)rng % n); }
    for (size_t i = 0; i < n; i++) { is_term[i] = 0; tdeg[i] = 0; }
    for (size_t e = 0; e < m; e++) sub_e[e] = 0;
    for (size_t ti = 0; ti < k; ti++) {
      is_term[terms[ti]] = 1;
      run_dijk(&g, terms[ti], dist, pv, pe, hk, hv);
      for (size_t v = 0; v < n; v++) { apv[ti * n + v] = pv[v]; ape[ti * n + v] = pe[v]; }
      for (size_t tj = 0; tj < k; tj++) clos[ti * k + tj] = dist[terms[tj]];
    }
    for (size_t i = 0; i < k; i++) { mkey[i] = INF; mpar[i] = NONE; min_f[i] = 0; }
    mkey[0] = 0;
    for (size_t st = 0; st < k; st++) {
      size_t pick = k; uint32_t best = INF;
      for (size_t i = 0; i < k; i++) if (!min_f[i] && mkey[i] < best) { best = mkey[i]; pick = i; }
      if (pick == k) break;
      min_f[pick] = 1;
      for (size_t j = 0; j < k; j++) {
        if (!min_f[j] && clos[pick * k + j] < mkey[j]) { mkey[j] = clos[pick * k + j]; mpar[j] = (uint32_t)pick; }
      }
    }
    for (size_t ti = 1; ti < k; ti++) {
      size_t pi = mpar[ti], cur = terms[ti], dst = terms[pi];
      while (cur != dst) {
        uint32_t e = ape[pi * n + cur];
        if (e == NONE) break;
        sub_e[e] = 1;
        cur = apv[pi * n + cur];
      }
    }
    for (size_t i = 0; i < n; i++) { dist[i] = INF; pe[i] = NONE; pv[i] = 0; }
    size_t hlen = 0, root = terms[0];
    dist[root] = 0; hpush(hk, hv, &hlen, 0, (uint32_t)root);
    while (hlen > 0) {
      uint32_t d, u32; hpop(hk, hv, &hlen, &d, &u32);
      size_t u = u32;
      if (pv[u]) continue;
      pv[u] = 1;
      for (size_t e = g.row_ptr[u], hi = g.row_ptr[u + 1]; e < hi; e++) {
        size_t eid = g.csr_eid[e];
        if (sub_e[eid]) {
          size_t v = g.col_idx[e]; uint32_t w = g.csr_w[e];
          if (!pv[v] && w < dist[v]) { dist[v] = w; pe[v] = (uint32_t)eid; hpush(hk, hv, &hlen, w, (uint32_t)v); }
        }
      }
    }
    for (size_t e = 0; e < m; e++) sub_e[e] = 0;
    for (size_t v = 0; v < n; v++) {
      if (pe[v] != NONE) { size_t ei = pe[v]; sub_e[ei] = 1; tdeg[g.eu[ei]]++; tdeg[g.ev[ei]]++; }
    }
    size_t qh = 0, qt = 0;
    for (size_t v = 0; v < n; v++) if (!is_term[v] && tdeg[v] == 1) q[qt++] = (uint32_t)v;
    while (qh < qt) {
      size_t u = q[qh++];
      if (tdeg[u] != 1) continue;
      for (size_t e = g.row_ptr[u], hi = g.row_ptr[u + 1]; e < hi; e++) {
        size_t eid = g.csr_eid[e];
        if (sub_e[eid]) {
          sub_e[eid] = 0; tdeg[u] = 0;
          size_t v = g.col_idx[e];
          if (--tdeg[v] == 1 && !is_term[v]) q[qt++] = (uint32_t)v;
          break;
        }
      }
    }
    uint64_t sw = 0, se = 0;
    for (size_t e = 0; e < m; e++) if (sub_e[e]) { sw += g.ew[e]; se++; }
    checksum = (checksum ^ sw ^ (se << 32)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0174_steiner_tree_kmb checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g.eu); free(g.ev); free(g.ew); free(g.row_ptr); free(g.col_idx); free(g.csr_w); free(g.csr_eid);
  free(dist); free(pv); free(pe); free(apv); free(ape); free(clos); free(hk); free(hv);
  free(mkey); free(mpar); free(min_f); free(sub_e); free(is_term); free(tdeg); free(q);
  return 0;
}
