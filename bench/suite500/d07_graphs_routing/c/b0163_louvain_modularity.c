#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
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

typedef struct {
  size_t n, m2;
  uint32_t *row_ptr, *col_idx, *weights;
  uint64_t *deg;
  uint64_t two_m;
} WCsr;

static WCsr build_sbm(size_t n, size_t blocks, uint64_t seed) {
  size_t bsz = n / blocks, cap = n * 8;
  uint32_t *eu = (uint32_t *)malloc(cap * 4), *ev = (uint32_t *)malloc(cap * 4);
  uint32_t *ew = (uint32_t *)malloc(cap * 4), *dcnt = (uint32_t *)calloc(n, 4);
  size_t elen = 0;
  uint64_t rng = seed;
  for (size_t u = 0; u < n; u++) {
    size_t base = (u / bsz) * bsz;
    for (size_t k = 0; k < 6; k++) {
      rng = splitmix64(rng);
      bool intra = (k < 5) || ((rng & 3ULL) != 0ULL);
      size_t v = intra ? (base + ((size_t)(rng >> 4) % bsz)) : ((size_t)(rng >> 4) % n);
      if (v != u) {
        uint32_t w = intra ? (uint32_t)(((rng >> 20) & 7ULL) + 3ULL)
                           : (uint32_t)(((rng >> 20) & 3ULL) + 1ULL);
        eu[elen] = (uint32_t)u; ev[elen] = (uint32_t)v; ew[elen++] = w;
        dcnt[u]++; dcnt[v]++;
      }
    }
  }
  uint32_t *rp = (uint32_t *)calloc(n + 1, 4);
  for (size_t i = 0; i < n; i++) rp[i + 1] = rp[i] + dcnt[i];
  size_t m2 = rp[n];
  uint32_t *ci = (uint32_t *)malloc(m2 * 4), *ws = (uint32_t *)malloc(m2 * 4);
  uint32_t *cur = (uint32_t *)malloc(n * 4);
  uint64_t *deg = (uint64_t *)calloc(n, 8);
  for (size_t i = 0; i < n; i++) cur[i] = rp[i];
  uint64_t two_m = 0;
  for (size_t e = 0; e < elen; e++) {
    size_t a = eu[e], b = ev[e]; uint32_t w = ew[e];
    size_t pa = cur[a]++; ci[pa] = (uint32_t)b; ws[pa] = w;
    size_t pb = cur[b]++; ci[pb] = (uint32_t)a; ws[pb] = w;
    deg[a] += w; deg[b] += w; two_m += (uint64_t)w * 2ULL;
  }
  free(eu); free(ev); free(ew); free(dcnt); free(cur);
  WCsr g = {n, m2, rp, ci, ws, deg, two_m};
  return g;
}

typedef struct {
  uint32_t *comm, *stamp, *touched, *remap, *c_ptr, *c_col, *c_w, *m_ptr, *members, *m_cur, *orig;
  uint64_t *tot_w, *acc_w, *c_deg;
  uint32_t epoch;
} LouvainWork;

static uint64_t local_move(LouvainWork *restrict w, size_t n, const uint32_t *restrict rp,
                           const uint32_t *restrict ci, const uint32_t *restrict ws,
                           const uint64_t *restrict deg, uint64_t two_m, size_t max_passes) {
  uint32_t *restrict comm = w->comm, *restrict stamp = w->stamp, *restrict touched = w->touched;
  uint64_t *restrict tot_w = w->tot_w, *restrict acc_w = w->acc_w;
  for (size_t i = 0; i < n; i++) { comm[i] = (uint32_t)i; tot_w[i] = deg[i]; }
  uint64_t total_moves = 0;
  int64_t m2_i = (int64_t)two_m;
  for (size_t pass = 0; pass < max_passes; pass++) {
    uint64_t moves = 0;
    for (size_t u = 0; u < n; u++) {
      size_t cu = comm[u];
      uint64_t ku = deg[u];
      tot_w[cu] -= ku;
      uint32_t ep = ++w->epoch;
      stamp[cu] = ep; acc_w[cu] = 0; touched[0] = (uint32_t)cu;
      size_t tlen = 1;
      for (size_t e = rp[u], hi = rp[u + 1]; e < hi; e++) {
        size_t v = ci[e];
        if (v == u) continue;
        size_t cv = comm[v];
        if (stamp[cv] != ep) { stamp[cv] = ep; acc_w[cv] = ws[e]; touched[tlen++] = (uint32_t)cv; }
        else acc_w[cv] += ws[e];
      }
      int64_t ku_i = (int64_t)ku;
      size_t best_c = cu;
      int64_t best_sc = (int64_t)acc_w[cu] * m2_i - ku_i * (int64_t)tot_w[cu];
      for (size_t ti = 1; ti < tlen; ti++) {
        size_t c = touched[ti];
        int64_t sc = (int64_t)acc_w[c] * m2_i - ku_i * (int64_t)tot_w[c];
        if (sc > best_sc || (sc == best_sc && c < best_c)) { best_sc = sc; best_c = c; }
      }
      comm[u] = (uint32_t)best_c;
      tot_w[best_c] += ku;
      if (best_c != cu) moves++;
    }
    total_moves += moves;
    if (moves == 0) break;
  }
  return total_moves;
}

static size_t coarsen(LouvainWork *restrict w, size_t n, const uint32_t *restrict rp,
                      const uint32_t *restrict ci, const uint32_t *restrict ws) {
  for (size_t i = 0; i < n; i++) w->remap[i] = 0xffffffffU;
  size_t n_new = 0;
  for (size_t i = 0; i < n; i++) {
    size_t c = w->comm[i];
    if (w->remap[c] == 0xffffffffU) w->remap[c] = (uint32_t)(n_new++);
  }
  for (size_t i = 0; i < n; i++) w->comm[i] = w->remap[w->comm[i]];
  for (size_t c = 0; c <= n_new; c++) w->m_ptr[c] = 0;
  for (size_t i = 0; i < n; i++) w->m_ptr[w->comm[i] + 1]++;
  for (size_t c = 0; c < n_new; c++) {
    w->m_ptr[c + 1] += w->m_ptr[c];
    w->m_cur[c] = w->m_ptr[c];
  }
  for (size_t i = 0; i < n; i++) w->members[w->m_cur[w->comm[i]]++] = (uint32_t)i;
  size_t pos = 0;
  w->c_ptr[0] = 0;
  for (size_t c = 0; c < n_new; c++) {
    uint32_t ep = ++w->epoch;
    size_t tlen = 0;
    uint64_t dsum = 0;
    for (size_t mi = w->m_ptr[c], mhi = w->m_ptr[c + 1]; mi < mhi; mi++) {
      size_t u = w->members[mi];
      for (size_t e = rp[u], hi = rp[u + 1]; e < hi; e++) {
        size_t vc = w->comm[ci[e]];
        uint64_t wt = ws[e];
        dsum += wt;
        if (w->stamp[vc] != ep) { w->stamp[vc] = ep; w->acc_w[vc] = wt; w->touched[tlen++] = (uint32_t)vc; }
        else w->acc_w[vc] += wt;
      }
    }
    w->c_deg[c] = dsum;
    for (size_t ti = 0; ti < tlen; ti++) {
      size_t vc = w->touched[ti];
      w->c_col[pos] = (uint32_t)vc;
      w->c_w[pos++] = (uint32_t)w->acc_w[vc];
    }
    w->c_ptr[c + 1] = (uint32_t)pos;
  }
  return n_new;
}

static uint64_t run_louvain(const WCsr *restrict g, LouvainWork *restrict w) {
  uint64_t m1 = local_move(w, g->n, g->row_ptr, g->col_idx, g->weights, g->deg, g->two_m, 12);
  size_t n2 = coarsen(w, g->n, g->row_ptr, g->col_idx, g->weights);
  for (size_t i = 0; i < g->n; i++) w->orig[i] = w->comm[i];
  uint64_t m2 = local_move(w, n2, w->c_ptr, w->c_col, w->c_w, w->c_deg, g->two_m, 8);
  uint64_t fh = 0xcbf29ce484222325ULL, iw = 0;
  for (size_t u = 0; u < g->n; u++) {
    uint32_t fc = w->comm[w->orig[u]];
    fh = (fh ^ (uint64_t)fc) * 0x100000001b3ULL;
    for (size_t e = g->row_ptr[u], hi = g->row_ptr[u + 1]; e < hi; e++) {
      if (w->comm[w->orig[g->col_idx[e]]] == fc) iw += g->weights[e];
    }
  }
  return iw ^ fh ^ ((m1 + m2) << 32) ^ (uint64_t)n2;
}

int main(void) {
  size_t n = 16384;
  WCsr g0 = build_sbm(n, 64, 0x032610070026ULL);
  WCsr g1 = build_sbm(n, 128, 0x032610079926ULL);
  size_t mm2 = (g0.m2 > g1.m2) ? g0.m2 : g1.m2;
  LouvainWork w = {
      (uint32_t *)malloc(n * 4), (uint32_t *)calloc(n, 4), (uint32_t *)malloc(n * 4),
      (uint32_t *)malloc(n * 4), (uint32_t *)malloc((n + 1) * 4), (uint32_t *)malloc((mm2 + n) * 4),
      (uint32_t *)malloc((mm2 + n) * 4), (uint32_t *)malloc((n + 1) * 4), (uint32_t *)malloc(n * 4),
      (uint32_t *)malloc(n * 4), (uint32_t *)malloc(n * 4), (uint64_t *)malloc(n * 8),
      (uint64_t *)malloc(n * 8), (uint64_t *)malloc(n * 8), 0};
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 4; r++) {
    uint64_t v = run_louvain((r & 1) == 0 ? &g0 : &g1, &w);
    checksum = (checksum ^ v) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0163_louvain_modularity checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g0.row_ptr); free(g0.col_idx); free(g0.weights); free(g0.deg);
  free(g1.row_ptr); free(g1.col_idx); free(g1.weights); free(g1.deg);
  free(w.comm); free(w.stamp); free(w.touched); free(w.remap); free(w.c_ptr); free(w.c_col);
  free(w.c_w); free(w.m_ptr); free(w.members); free(w.m_cur); free(w.orig);
  free(w.tot_w); free(w.acc_w); free(w.c_deg);
  return 0;
}
