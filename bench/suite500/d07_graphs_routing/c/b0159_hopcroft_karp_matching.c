#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static const uint32_t NONE = 0xffffffffU;
static const uint32_t INF = 0x3fffffffU;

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

typedef struct { size_t nl, nr; uint32_t *row_ptr, *col_idx; } BipCsr;

static BipCsr build_bip(size_t nl, size_t nr, size_t deg, uint64_t seed) {
  size_t m = nl * deg;
  uint32_t *rp = (uint32_t *)malloc((nl + 1) * sizeof(uint32_t));
  uint32_t *ci = (uint32_t *)malloc(m * sizeof(uint32_t));
  uint64_t rng = seed;
  for (size_t u = 0; u < nl; u++) {
    rp[u] = (uint32_t)(u * deg);
    size_t band = (u * nr) / nl;
    for (size_t k = 0; k < deg; k++) {
      rng = splitmix64(rng);
      size_t v = (k < 3) ? ((band + (size_t)(rng & 31ULL)) % nr) : ((size_t)rng % nr);
      ci[u * deg + k] = (uint32_t)v;
    }
  }
  rp[nl] = (uint32_t)m;
  BipCsr g = {nl, nr, rp, ci};
  return g;
}

static bool bfs_layers(const BipCsr *restrict g, const uint32_t *restrict pair_u,
                       const uint32_t *restrict pair_v, uint32_t *restrict dist,
                       uint32_t *restrict q) {
  size_t qh = 0, qt = 0;
  for (size_t u = 0; u < g->nl; u++) {
    if (pair_u[u] == NONE) { dist[u] = 0; q[qt++] = (uint32_t)u; }
    else dist[u] = INF;
  }
  bool found = false;
  const uint32_t *restrict rp = g->row_ptr, *restrict ci = g->col_idx;
  while (qh < qt) {
    size_t u = q[qh++];
    uint32_t du = dist[u];
    for (size_t e = rp[u], hi = rp[u + 1]; e < hi; e++) {
      size_t v = ci[e];
      uint32_t pu = pair_v[v];
      if (pu == NONE) found = true;
      else if (dist[pu] == INF) { dist[pu] = du + 1; q[qt++] = pu; }
    }
  }
  return found;
}

static bool dfs_augment(const BipCsr *restrict g, size_t start_u, uint32_t *restrict pair_u,
                        uint32_t *restrict pair_v, uint32_t *restrict dist, uint32_t *restrict it,
                        uint32_t *restrict st_u, uint32_t *restrict st_v) {
  const uint32_t *restrict rp = g->row_ptr, *restrict ci = g->col_idx;
  size_t top = 0;
  st_u[0] = (uint32_t)start_u;
  for (;;) {
    size_t u = st_u[top];
    size_t hi = rp[u + 1];
    size_t ei = it[u];
    bool pushed = false;
    while (ei < hi) {
      size_t v = ci[ei++];
      uint32_t pu = pair_v[v];
      if (pu == NONE) {
        it[u] = (uint32_t)ei;
        st_v[top] = (uint32_t)v;
        for (size_t k = 0; k <= top; k++) {
          size_t ku = st_u[k], kv = st_v[k];
          pair_u[ku] = (uint32_t)kv;
          pair_v[kv] = (uint32_t)ku;
        }
        return true;
      }
      if (dist[pu] == dist[u] + 1) {
        it[u] = (uint32_t)ei;
        st_v[top] = (uint32_t)v;
        top++;
        st_u[top] = pu;
        pushed = true;
        break;
      }
    }
    if (!pushed) {
      it[u] = (uint32_t)hi;
      dist[u] = INF;
      if (top == 0) return false;
      top--;
    }
  }
}

static uint64_t hk_solve(const BipCsr *restrict g, uint32_t *restrict pair_u,
                         uint32_t *restrict pair_v, uint32_t *restrict dist, uint32_t *restrict it,
                         uint32_t *restrict q, uint32_t *restrict st_u, uint32_t *restrict st_v,
                         uint64_t *restrict out_h) {
  for (size_t u = 0; u < g->nl; u++) pair_u[u] = NONE;
  for (size_t v = 0; v < g->nr; v++) pair_v[v] = NONE;
  uint64_t matched = 0, phases = 0;
  while (bfs_layers(g, pair_u, pair_v, dist, q)) {
    phases++;
    for (size_t u = 0; u < g->nl; u++) it[u] = g->row_ptr[u];
    for (size_t u = 0; u < g->nl; u++) {
      if (pair_u[u] == NONE && dfs_augment(g, u, pair_u, pair_v, dist, it, st_u, st_v)) {
        matched++;
      }
    }
  }
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t u = 0; u < g->nl; u++) acc = (acc ^ (uint64_t)pair_u[u]) * 0x100000001b3ULL;
  *out_h = acc ^ (phases << 48);
  return matched;
}

int main(void) {
  BipCsr g0 = build_bip(16384, 16384, 6, 0x031540bc0015ULL);
  BipCsr g1 = build_bip(16384, 16384, 6, 0x031540bc9915ULL);
  uint32_t *pair_u = (uint32_t *)malloc(16384 * sizeof(uint32_t));
  uint32_t *pair_v = (uint32_t *)malloc(16384 * sizeof(uint32_t));
  uint32_t *dist = (uint32_t *)malloc(16384 * sizeof(uint32_t));
  uint32_t *it = (uint32_t *)malloc(16384 * sizeof(uint32_t));
  uint32_t *q = (uint32_t *)malloc(16384 * sizeof(uint32_t));
  uint32_t *st_u = (uint32_t *)malloc(16386 * sizeof(uint32_t));
  uint32_t *st_v = (uint32_t *)malloc(16386 * sizeof(uint32_t));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 4; r++) {
    uint64_t h = 0;
    uint64_t m = hk_solve((r & 1) == 0 ? &g0 : &g1, pair_u, pair_v, dist, it, q, st_u, st_v, &h);
    checksum = (checksum ^ m ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0159_hopcroft_karp_matching checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g0.row_ptr); free(g0.col_idx); free(g1.row_ptr); free(g1.col_idx);
  free(pair_u); free(pair_v); free(dist); free(it); free(q); free(st_u); free(st_v);
  return 0;
}
