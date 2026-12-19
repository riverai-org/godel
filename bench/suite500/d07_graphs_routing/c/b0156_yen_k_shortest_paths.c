#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { K_PATHS = 10, MAX_PLEN = 128, MAX_CANDS = 256 };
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

typedef struct { size_t n, m; uint32_t *row_ptr, *col_idx, *weights; } CsrGraph;

static CsrGraph build_csr(size_t n, size_t out_deg, uint64_t seed) {
  size_t m = n * out_deg;
  uint32_t *row_ptr = (uint32_t *)malloc((n + 1) * sizeof(uint32_t));
  uint32_t *col_idx = (uint32_t *)malloc(m * sizeof(uint32_t));
  uint32_t *weights = (uint32_t *)malloc(m * sizeof(uint32_t));
  uint64_t rng = seed;
  for (size_t u = 0; u < n; u++) {
    row_ptr[u] = (uint32_t)(u * out_deg);
    for (size_t k = 0; k < out_deg; k++) {
      rng = splitmix64(rng);
      size_t v = (k == 0) ? ((u + 1) % n) : (k == 1 ? ((u + 7) % n) : (size_t)(rng % (uint64_t)n));
      col_idx[u * out_deg + k] = (uint32_t)v;
      weights[u * out_deg + k] = (uint32_t)(((rng >> 16) & 63ULL) + 4ULL);
    }
  }
  row_ptr[n] = (uint32_t)m;
  CsrGraph g = {n, m, row_ptr, col_idx, weights};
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

static uint32_t spur_dijkstra(const CsrGraph *restrict g, size_t s, size_t t, uint32_t ep,
                              uint32_t *restrict dist, uint32_t *restrict prev_v,
                              const uint32_t *restrict ban_v, const uint32_t *restrict ban_e,
                              uint32_t *restrict hk, uint32_t *restrict hv) {
  size_t n = g->n;
  for (size_t i = 0; i < n; i++) { dist[i] = INF; prev_v[i] = NONE; }
  size_t hlen = 0;
  dist[s] = 0;
  hpush(hk, hv, &hlen, 0, (uint32_t)s);
  const uint32_t *restrict rp = g->row_ptr, *restrict ci = g->col_idx, *restrict w = g->weights;
  while (hlen > 0) {
    uint32_t d, u32;
    hpop(hk, hv, &hlen, &d, &u32);
    size_t u = u32;
    if (d != dist[u]) continue;
    if (u == t) return d;
    for (size_t e = rp[u], hi = rp[u + 1]; e < hi; e++) {
      if (ban_e[e] == ep) continue;
      size_t v = ci[e];
      if (ban_v[v] == ep) continue;
      uint32_t nd = d + w[e];
      if (nd < dist[v]) {
        dist[v] = nd;
        prev_v[v] = (uint32_t)u;
        hpush(hk, hv, &hlen, nd, (uint32_t)v);
      }
    }
  }
  return INF;
}

typedef struct {
  uint32_t *dist, *prev_v, *ban_v, *ban_e, *hk, *hv;
  uint32_t a_nodes[K_PATHS * MAX_PLEN], a_len[K_PATHS], a_cost[K_PATHS];
  uint32_t b_nodes[MAX_CANDS * MAX_PLEN], b_len[MAX_CANDS], b_cost[MAX_CANDS];
  uint8_t b_used[MAX_CANDS];
  uint32_t tmp_path[MAX_PLEN], rev_spur[MAX_PLEN];
  uint32_t epoch;
} YenWork;

static size_t add_cand(YenWork *restrict y, size_t b_cnt, size_t plen, uint32_t cost) {
  if (b_cnt >= MAX_CANDS) return b_cnt;
  for (size_t ci = 0; ci < b_cnt; ci++) {
    if (y->b_cost[ci] == cost && y->b_len[ci] == plen) {
      bool same = true;
      const uint32_t *base = y->b_nodes + ci * MAX_PLEN;
      for (size_t j = 0; j < plen; j++) {
        if (base[j] != y->tmp_path[j]) { same = false; break; }
      }
      if (same) return b_cnt;
    }
  }
  uint32_t *dst = y->b_nodes + b_cnt * MAX_PLEN;
  for (size_t j = 0; j < plen; j++) dst[j] = y->tmp_path[j];
  y->b_len[b_cnt] = (uint32_t)plen;
  y->b_cost[b_cnt] = cost;
  y->b_used[b_cnt] = 0;
  return b_cnt + 1;
}

static uint64_t find_k_paths(const CsrGraph *restrict g, YenWork *restrict y, size_t s, size_t t) {
  uint32_t ep0 = ++y->epoch;
  uint32_t d0 = spur_dijkstra(g, s, t, ep0, y->dist, y->prev_v, y->ban_v, y->ban_e, y->hk, y->hv);
  if (d0 == INF) return 0;
  size_t rlen = 0, cur = t;
  while (rlen < MAX_PLEN) {
    y->rev_spur[rlen++] = (uint32_t)cur;
    if (cur == s) break;
    cur = y->prev_v[cur];
  }
  for (size_t i = 0; i < rlen; i++) y->a_nodes[i] = y->rev_spur[rlen - 1 - i];
  y->a_len[0] = (uint32_t)rlen;
  y->a_cost[0] = d0;
  size_t b_cnt = 0, found = 1;
  for (size_t k = 1; k < K_PATHS; k++) {
    size_t prev_idx = k - 1;
    const uint32_t *pbase = y->a_nodes + prev_idx * MAX_PLEN;
    size_t plen = y->a_len[prev_idx];
    uint32_t root_cost = 0;
    for (size_t si = 0; si + 1 < plen; si++) {
      size_t spur = pbase[si];
      uint32_t ep = ++y->epoch;
      for (size_t r = 0; r < si; r++) y->ban_v[pbase[r]] = ep;
      for (size_t ai = 0; ai < found; ai++) {
        size_t alen = y->a_len[ai];
        if (alen > si + 1) {
          const uint32_t *abase = y->a_nodes + ai * MAX_PLEN;
          bool match = true;
          for (size_t r = 0; r <= si; r++) {
            if (abase[r] != pbase[r]) { match = false; break; }
          }
          if (match) {
            uint32_t nxt_v = abase[si + 1];
            for (size_t e = g->row_ptr[spur], hi = g->row_ptr[spur + 1]; e < hi; e++) {
              if (g->col_idx[e] == nxt_v) y->ban_e[e] = ep;
            }
          }
        }
      }
      uint32_t sd = spur_dijkstra(g, spur, t, ep, y->dist, y->prev_v, y->ban_v, y->ban_e, y->hk, y->hv);
      if (sd < INF) {
        size_t slen = 0, cn = t;
        while (slen < MAX_PLEN) {
          y->rev_spur[slen++] = (uint32_t)cn;
          if (cn == spur) break;
          cn = y->prev_v[cn];
        }
        if (si + slen <= MAX_PLEN) {
          for (size_t r = 0; r < si; r++) y->tmp_path[r] = pbase[r];
          for (size_t r = 0; r < slen; r++) y->tmp_path[si + r] = y->rev_spur[slen - 1 - r];
          b_cnt = add_cand(y, b_cnt, si + slen, root_cost + sd);
        }
      }
      uint32_t nxt_u = pbase[si + 1], step_w = INF;
      for (size_t e = g->row_ptr[spur], hi = g->row_ptr[spur + 1]; e < hi; e++) {
        if (g->col_idx[e] == nxt_u && g->weights[e] < step_w) step_w = g->weights[e];
      }
      root_cost += step_w;
    }
    size_t best_i = MAX_CANDS;
    uint32_t best_c = INF;
    for (size_t ci = 0; ci < b_cnt; ci++) {
      if (!y->b_used[ci] && y->b_cost[ci] < best_c) { best_c = y->b_cost[ci]; best_i = ci; }
    }
    if (best_i == MAX_CANDS) break;
    y->b_used[best_i] = 1;
    uint32_t *dst = y->a_nodes + k * MAX_PLEN;
    const uint32_t *src = y->b_nodes + best_i * MAX_PLEN;
    size_t clen = y->b_len[best_i];
    for (size_t j = 0; j < clen; j++) dst[j] = src[j];
    y->a_len[k] = (uint32_t)clen;
    y->a_cost[k] = best_c;
    found++;
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t k = 0; k < found; k++) {
    h = (h ^ (uint64_t)y->a_cost[k] ^ ((uint64_t)y->a_len[k] << 32)) * 0x100000001b3ULL;
  }
  return h;
}

int main(void) {
  CsrGraph g = build_csr(384, 7, 0x03097e400009ULL);
  YenWork *y = (YenWork *)calloc(1, sizeof(YenWork));
  y->dist = (uint32_t *)malloc(g.n * sizeof(uint32_t));
  y->prev_v = (uint32_t *)malloc(g.n * sizeof(uint32_t));
  y->ban_v = (uint32_t *)calloc(g.n, sizeof(uint32_t));
  y->ban_e = (uint32_t *)calloc(g.m, sizeof(uint32_t));
  y->hk = (uint32_t *)malloc((g.m + g.n + 16) * sizeof(uint32_t));
  y->hv = (uint32_t *)malloc((g.m + g.n + 16) * sizeof(uint32_t));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t q = 0; q < 24; q++) {
    size_t s = (q * 17 + 3) % g.n;
    size_t t = (q * 53 + 191) % g.n;
    uint64_t r = find_k_paths(&g, y, s, t);
    checksum = (checksum ^ r) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0156_yen_k_shortest_paths checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g.row_ptr); free(g.col_idx); free(g.weights);
  free(y->dist); free(y->prev_v); free(y->ban_v); free(y->ban_e); free(y->hk); free(y->hv);
  free(y);
  return 0;
}
