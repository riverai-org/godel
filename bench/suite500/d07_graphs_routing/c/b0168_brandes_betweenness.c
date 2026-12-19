#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

static inline uint64_t q_e5(double x) {
  double shifted = x * 100000.0 + 6755399441055744.0;
  uint64_t bits;
  memcpy(&bits, &shifted, sizeof(bits));
  return bits - 0x4338000000000000ULL;
}

typedef struct { size_t n, m; uint32_t *row_ptr, *col_idx, *weights; } WCsr;

static WCsr build_wcsr(size_t n, size_t extra, uint64_t seed) {
  size_t cap = n * (2 + extra);
  uint32_t *eu = (uint32_t *)malloc(cap * 4), *ev = (uint32_t *)malloc(cap * 4);
  uint32_t *ew = (uint32_t *)malloc(cap * 4), *deg = (uint32_t *)calloc(n, 4);
  size_t elen = 0;
  uint64_t rng = seed;
  for (size_t u = 0; u < n; u++) {
    size_t v0 = (u + 1) % n;
    rng = splitmix64(rng);
    uint32_t w0 = (uint32_t)((rng & 15ULL) + 1ULL);
    eu[elen] = (uint32_t)u; ev[elen] = (uint32_t)v0; ew[elen++] = w0;
    deg[u]++; deg[v0]++;
    for (size_t k = 0; k < extra; k++) {
      rng = splitmix64(rng);
      size_t v = (size_t)rng % n;
      if (v != u) {
        eu[elen] = (uint32_t)u; ev[elen] = (uint32_t)v;
        ew[elen++] = (uint32_t)(((rng >> 16) & 31ULL) + 1ULL);
        deg[u]++; deg[v]++;
      }
    }
  }
  uint32_t *rp = (uint32_t *)calloc(n + 1, 4);
  for (size_t i = 0; i < n; i++) rp[i + 1] = rp[i] + deg[i];
  size_t m2 = rp[n];
  uint32_t *ci = (uint32_t *)malloc(m2 * 4), *ws = (uint32_t *)malloc(m2 * 4);
  uint32_t *cur = (uint32_t *)malloc(n * 4);
  for (size_t i = 0; i < n; i++) cur[i] = rp[i];
  for (size_t e = 0; e < elen; e++) {
    size_t a = eu[e], b = ev[e]; uint32_t w = ew[e];
    size_t pa = cur[a]++; ci[pa] = (uint32_t)b; ws[pa] = w;
    size_t pb = cur[b]++; ci[pb] = (uint32_t)a; ws[pb] = w;
  }
  free(eu); free(ev); free(ew); free(deg); free(cur);
  WCsr g = {n, m2, rp, ci, ws};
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

static uint64_t brandes_unw(const WCsr *restrict g, size_t num_src, double *restrict cb,
                            double *restrict sigma, double *restrict delta, uint32_t *restrict dist,
                            uint32_t *restrict order, uint32_t *restrict phead,
                            uint32_t *restrict pto, uint32_t *restrict pnxt) {
  size_t n = g->n;
  const uint32_t *restrict rp = g->row_ptr, *restrict ci = g->col_idx;
  for (size_t i = 0; i < n; i++) cb[i] = 0.0;
  for (size_t s = 0; s < num_src; s++) {
    for (size_t i = 0; i < n; i++) { dist[i] = INF; sigma[i] = 0.0; delta[i] = 0.0; phead[i] = NONE; }
    size_t pcnt = 0, qh = 0, qt = 1;
    dist[s] = 0; sigma[s] = 1.0; order[0] = (uint32_t)s;
    while (qh < qt) {
      size_t u = order[qh++];
      uint32_t nd = dist[u] + 1;
      double su = sigma[u];
      for (size_t e = rp[u], hi = rp[u + 1]; e < hi; e++) {
        size_t v = ci[e];
        if (dist[v] == INF) { dist[v] = nd; order[qt++] = (uint32_t)v; }
        if (dist[v] == nd) {
          sigma[v] += su;
          pto[pcnt] = (uint32_t)u; pnxt[pcnt] = phead[v]; phead[v] = (uint32_t)(pcnt++);
        }
      }
    }
    for (size_t idx = qt; idx > 0; ) {
      size_t w = order[--idx];
      double coeff = (1.0 + delta[w]) / sigma[w];
      for (uint32_t pe = phead[w]; pe != NONE; pe = pnxt[pe]) {
        size_t v = pto[pe];
        delta[v] += sigma[v] * coeff;
      }
      if (w != s) cb[w] += delta[w];
    }
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) h = (h ^ q_e5(cb[i])) * 0x100000001b3ULL;
  return h;
}

static uint64_t brandes_w(const WCsr *restrict g, size_t num_src, double *restrict cb,
                          double *restrict sigma, double *restrict delta, uint32_t *restrict dist,
                          uint32_t *restrict order, uint32_t *restrict phead,
                          uint32_t *restrict pto, uint32_t *restrict pnxt,
                          uint32_t *restrict hk, uint32_t *restrict hv) {
  size_t n = g->n;
  const uint32_t *restrict rp = g->row_ptr, *restrict ci = g->col_idx, *restrict ws = g->weights;
  for (size_t i = 0; i < n; i++) cb[i] = 0.0;
  for (size_t s = 0; s < num_src; s++) {
    for (size_t i = 0; i < n; i++) { dist[i] = INF; sigma[i] = 0.0; delta[i] = 0.0; phead[i] = NONE; }
    size_t pcnt = 0, olen = 0, hlen = 0;
    dist[s] = 0; sigma[s] = 1.0; hpush(hk, hv, &hlen, 0, (uint32_t)s);
    while (hlen > 0) {
      uint32_t d, u32; hpop(hk, hv, &hlen, &d, &u32);
      size_t u = u32;
      if (d != dist[u]) continue;
      order[olen++] = (uint32_t)u;
      double su = sigma[u];
      for (size_t e = rp[u], hi = rp[u + 1]; e < hi; e++) {
        size_t v = ci[e]; uint32_t nd = d + ws[e];
        if (nd < dist[v]) {
          dist[v] = nd; sigma[v] = su;
          phead[v] = (uint32_t)pcnt; pto[pcnt] = (uint32_t)u; pnxt[pcnt++] = NONE;
          hpush(hk, hv, &hlen, nd, (uint32_t)v);
        } else if (nd == dist[v]) {
          sigma[v] += su;
          pto[pcnt] = (uint32_t)u; pnxt[pcnt] = phead[v]; phead[v] = (uint32_t)(pcnt++);
        }
      }
    }
    for (size_t idx = olen; idx > 0; ) {
      size_t w = order[--idx];
      double coeff = (1.0 + delta[w]) / sigma[w];
      for (uint32_t pe = phead[w]; pe != NONE; pe = pnxt[pe]) {
        size_t v = pto[pe];
        delta[v] += sigma[v] * coeff;
      }
      if (w != s) cb[w] += delta[w];
    }
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) h = (h ^ q_e5(cb[i])) * 0x100000001b3ULL;
  return h;
}

int main(void) {
  WCsr g = build_wcsr(1024, 3, 0x0331b0a40031ULL);
  double *cb = (double *)malloc(g.n * 8), *sigma = (double *)malloc(g.n * 8);
  double *delta = (double *)malloc(g.n * 8);
  uint32_t *dist = (uint32_t *)malloc(g.n * 4), *order = (uint32_t *)malloc(g.n * 4);
  uint32_t *phead = (uint32_t *)malloc(g.n * 4), *pto = (uint32_t *)malloc((g.m * 2 + 16) * 4);
  uint32_t *pnxt = (uint32_t *)malloc((g.m * 2 + 16) * 4);
  uint32_t *hk = (uint32_t *)malloc((g.m + g.n + 16) * 4), *hv = (uint32_t *)malloc((g.m + g.n + 16) * 4);
  uint64_t t0 = clock_ns();
  uint64_t hu = brandes_unw(&g, 256, cb, sigma, delta, dist, order, phead, pto, pnxt);
  uint64_t hw = brandes_w(&g, 192, cb, sigma, delta, dist, order, phead, pto, pnxt, hk, hv);
  uint64_t checksum = (hu ^ hw) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();
  printf("RESULT b0168_brandes_betweenness checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g.row_ptr); free(g.col_idx); free(g.weights);
  free(cb); free(sigma); free(delta); free(dist); free(order);
  free(phead); free(pto); free(pnxt); free(hk); free(hv);
  return 0;
}
