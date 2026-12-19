#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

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

typedef struct { size_t n, m2; uint32_t *row_ptr, *col_idx; } UndirCsr;

static UndirCsr build_ktree(size_t n, size_t k, bool break_c, uint64_t seed) {
  size_t cap = n * (k + 2);
  uint32_t *eu = (uint32_t *)malloc(cap * 4), *ev = (uint32_t *)malloc(cap * 4);
  uint32_t *deg = (uint32_t *)calloc(n, 4), *cliques = (uint32_t *)malloc(n * k * 4);
  size_t m = 0, ncl = 1;
  for (size_t i = 0; i < k; i++) {
    cliques[i] = (uint32_t)i;
    for (size_t j = i + 1; j < k; j++) {
      eu[m] = (uint32_t)i; ev[m++] = (uint32_t)j; deg[i]++; deg[j]++;
    }
  }
  uint64_t rng = seed;
  for (size_t v = k; v < n; v++) {
    rng = splitmix64(rng);
    size_t cbase = ((size_t)rng % ncl) * k;
    for (size_t j = 0; j < k; j++) {
      size_t u = cliques[cbase + j];
      eu[m] = (uint32_t)u; ev[m++] = (uint32_t)v; deg[u]++; deg[v]++;
    }
    rng = splitmix64(rng);
    size_t drop = (size_t)rng % k, nbase = ncl * k;
    for (size_t j = 0; j < k; j++) cliques[nbase + j] = (j == drop) ? (uint32_t)v : cliques[cbase + j];
    ncl++;
  }
  if (break_c && n >= k + 4) {
    eu[m] = (uint32_t)k; ev[m++] = (uint32_t)(n - 1); deg[k]++; deg[n - 1]++;
  }
  uint32_t *rp = (uint32_t *)calloc(n + 1, 4);
  for (size_t i = 0; i < n; i++) rp[i + 1] = rp[i] + deg[i];
  size_t m2 = rp[n];
  uint32_t *ci = (uint32_t *)malloc(m2 * 4), *cur = (uint32_t *)malloc(n * 4);
  for (size_t i = 0; i < n; i++) cur[i] = rp[i];
  for (size_t e = 0; e < m; e++) {
    size_t a = eu[e], b = ev[e];
    ci[cur[a]++] = (uint32_t)b; ci[cur[b]++] = (uint32_t)a;
  }
  free(eu); free(ev); free(deg); free(cliques); free(cur);
  UndirCsr g = {n, m2, rp, ci};
  return g;
}

static inline void unlink_b(uint32_t *restrict bhead, uint32_t *restrict prev,
                            uint32_t *restrict next, size_t v, size_t b) {
  uint32_t p = prev[v], nx = next[v];
  if (p != NONE) next[p] = nx; else bhead[b] = nx;
  if (nx != NONE) prev[nx] = p;
  prev[v] = NONE; next[v] = NONE;
}

static inline void link_b(uint32_t *restrict bhead, uint32_t *restrict prev,
                          uint32_t *restrict next, size_t v, size_t b) {
  uint32_t h = bhead[b];
  prev[v] = NONE; next[v] = h;
  if (h != NONE) prev[h] = (uint32_t)v;
  bhead[b] = (uint32_t)v;
}

static uint64_t mcs_peo(const UndirCsr *restrict g, uint32_t *restrict wt, uint32_t *restrict bhead,
                        uint32_t *restrict prev, uint32_t *restrict next, uint8_t *restrict used,
                        uint32_t *restrict order, uint32_t *restrict pos, uint32_t *restrict f_head,
                        uint32_t *restrict f_to, uint32_t *restrict f_nxt, uint32_t *restrict mark,
                        uint32_t *restrict ep_p, bool *restrict out_ok) {
  size_t n = g->n;
  const uint32_t *restrict rp = g->row_ptr, *restrict ci = g->col_idx;
  for (size_t i = 0; i < n; i++) {
    wt[i] = 0; bhead[i] = NONE; prev[i] = NONE; next[i] = NONE; used[i] = 0; f_head[i] = NONE;
  }
  bhead[n] = NONE;
  for (size_t vi = n; vi > 0; ) { link_b(bhead, prev, next, --vi, 0); }
  size_t max_w = 0;
  uint32_t max_clq = 0;
  for (size_t oi = n; oi > 0; ) {
    oi--;
    while (bhead[max_w] == NONE) max_w--;
    size_t u = bhead[max_w];
    unlink_b(bhead, prev, next, u, max_w);
    used[u] = 1; order[oi] = (uint32_t)u; pos[u] = (uint32_t)oi;
    if ((uint32_t)max_w + 1 > max_clq) max_clq = (uint32_t)max_w + 1;
    for (size_t e = rp[u], hi = rp[u + 1]; e < hi; e++) {
      size_t v = ci[e];
      if (!used[v]) {
        size_t wv = wt[v], nw = wv + 1;
        unlink_b(bhead, prev, next, v, wv);
        wt[v] = (uint32_t)nw;
        link_b(bhead, prev, next, v, nw);
        if (nw > max_w) max_w = nw;
      }
    }
  }
  size_t fcnt = 0;
  for (size_t i = 0; i < n; i++) {
    size_t u = order[i]; uint32_t pu = pos[u], min_p = (uint32_t)n;
    size_t wn = n;
    for (size_t e = rp[u], hi = rp[u + 1]; e < hi; e++) {
      size_t v = ci[e]; uint32_t pv = pos[v];
      if (pv > pu && pv < min_p) { min_p = pv; wn = v; }
    }
    if (wn < n) {
      for (size_t e = rp[u], hi = rp[u + 1]; e < hi; e++) {
        size_t v = ci[e];
        if (pos[v] > pu && v != wn) {
          f_to[fcnt] = (uint32_t)v; f_nxt[fcnt] = f_head[wn]; f_head[wn] = (uint32_t)(fcnt++);
        }
      }
    }
  }
  bool ok = true;
  uint64_t checks = 0;
  for (size_t w = 0; w < n && ok; w++) {
    if (f_head[w] == NONE) continue;
    uint32_t ep = ++(*ep_p);
    for (size_t e = rp[w], hi = rp[w + 1]; e < hi; e++) mark[ci[e]] = ep;
    for (uint32_t fe = f_head[w]; fe != NONE; fe = f_nxt[fe]) {
      checks++;
      if (mark[f_to[fe]] != ep) { ok = false; break; }
    }
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) h = (h ^ (uint64_t)order[i]) * 0x100000001b3ULL;
  *out_ok = ok;
  return h ^ checks ^ ((uint64_t)max_clq << 32) ^ ((ok ? 1ULL : 0ULL) << 63);
}

int main(void) {
  size_t n = 32768;
  UndirCsr g0 = build_ktree(n, 6, false, 0x0339c40d0039ULL);
  UndirCsr g1 = build_ktree(n, 6, true, 0x0339c40d9939ULL);
  size_t mm = (g0.m2 > g1.m2) ? g0.m2 : g1.m2;
  uint32_t *wt = (uint32_t *)malloc(n * 4), *bhead = (uint32_t *)malloc((n + 2) * 4);
  uint32_t *prev = (uint32_t *)malloc(n * 4), *next = (uint32_t *)malloc(n * 4);
  uint8_t *used = (uint8_t *)malloc(n);
  uint32_t *order = (uint32_t *)malloc(n * 4), *pos = (uint32_t *)malloc(n * 4);
  uint32_t *f_head = (uint32_t *)malloc(n * 4), *f_to = (uint32_t *)malloc((mm + 4) * 4);
  uint32_t *f_nxt = (uint32_t *)malloc((mm + 4) * 4), *mark = (uint32_t *)calloc(n, 4);
  uint32_t epoch = 0;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 6; r++) {
    bool ok = false;
    uint64_t h = mcs_peo((r & 1) == 0 ? &g0 : &g1, wt, bhead, prev, next, used, order, pos,
                         f_head, f_to, f_nxt, mark, &epoch, &ok);
    checksum = (checksum ^ h ^ (ok ? 0x1111ULL : 0x2222ULL)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0172_lexbfs_chordal_peo checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g0.row_ptr); free(g0.col_idx); free(g1.row_ptr); free(g1.col_idx);
  free(wt); free(bhead); free(prev); free(next); free(used); free(order); free(pos);
  free(f_head); free(f_to); free(f_nxt); free(mark);
  return 0;
}
