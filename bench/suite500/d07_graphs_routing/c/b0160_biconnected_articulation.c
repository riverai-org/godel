#define _POSIX_C_SOURCE 200809L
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

typedef struct { size_t n, num_edges; uint32_t *row_ptr, *col_idx, *edge_id; } UndirEdgeCsr;

static UndirEdgeCsr build_clusters(size_t n, size_t cl_sz, uint64_t seed) {
  size_t cap = n * 4;
  uint32_t *eu = (uint32_t *)malloc(cap * 4), *ev = (uint32_t *)malloc(cap * 4);
  uint32_t *deg = (uint32_t *)calloc(n, 4);
  size_t elen = 0, ncl = n / cl_sz;
  uint64_t rng = seed;
  for (size_t cl = 0; cl < ncl; cl++) {
    size_t base = cl * cl_sz;
    for (size_t i = 0; i < cl_sz; i++) {
      size_t a = base + i, b = base + ((i + 1) % cl_sz);
      eu[elen] = (uint32_t)a; ev[elen++] = (uint32_t)b; deg[a]++; deg[b]++;
      for (size_t k = 0; k < 2; k++) {
        rng = splitmix64(rng);
        size_t c = base + ((size_t)rng % cl_sz);
        if (c != a) { eu[elen] = (uint32_t)a; ev[elen++] = (uint32_t)c; deg[a]++; deg[c]++; }
      }
    }
    if (cl + 1 < ncl) {
      rng = splitmix64(rng);
      size_t a = base + ((size_t)rng % cl_sz);
      size_t b = (cl + 1) * cl_sz + ((size_t)(rng >> 8) % cl_sz);
      eu[elen] = (uint32_t)a; ev[elen++] = (uint32_t)b; deg[a]++; deg[b]++;
    }
  }
  uint32_t *rp = (uint32_t *)calloc(n + 1, 4);
  for (size_t i = 0; i < n; i++) rp[i + 1] = rp[i] + deg[i];
  size_t m2 = rp[n];
  uint32_t *ci = (uint32_t *)malloc(m2 * 4), *eid = (uint32_t *)malloc(m2 * 4);
  uint32_t *cur = (uint32_t *)malloc(n * 4);
  for (size_t i = 0; i < n; i++) cur[i] = rp[i];
  for (size_t e = 0; e < elen; e++) {
    size_t a = eu[e], b = ev[e];
    size_t pa = cur[a]++; ci[pa] = (uint32_t)b; eid[pa] = (uint32_t)e;
    size_t pb = cur[b]++; ci[pb] = (uint32_t)a; eid[pb] = (uint32_t)e;
  }
  free(eu); free(ev); free(deg); free(cur);
  UndirEdgeCsr g = {n, elen, rp, ci, eid};
  return g;
}

static uint64_t run_bcc(const UndirEdgeCsr *restrict g, uint32_t *restrict tin,
                        uint32_t *restrict low, uint8_t *restrict is_art,
                        uint32_t *restrict par_e, uint32_t *restrict children,
                        uint32_t *restrict dfs_u, uint32_t *restrict dfs_e,
                        uint32_t *restrict est) {
  size_t n = g->n;
  const uint32_t *restrict rp = g->row_ptr, *restrict ci = g->col_idx, *restrict eid_a = g->edge_id;
  for (size_t i = 0; i < n; i++) { tin[i] = NONE; is_art[i] = 0; par_e[i] = NONE; children[i] = 0; }
  uint32_t timer = 0;
  uint64_t bridges = 0, bcc_cnt = 0, bcc_hash = 0xcbf29ce484222325ULL;
  size_t etop = 0;
  for (size_t root = 0; root < n; root++) {
    if (tin[root] != NONE) continue;
    size_t dtop = 0;
    tin[root] = low[root] = timer++;
    dfs_u[0] = (uint32_t)root; dfs_e[0] = rp[root];
    for (;;) {
      size_t u = dfs_u[dtop], ei = dfs_e[dtop], hi = rp[u + 1];
      if (ei < hi) {
        dfs_e[dtop] = (uint32_t)(ei + 1);
        uint32_t eid = eid_a[ei];
        if (eid == par_e[u]) continue;
        size_t v = ci[ei];
        if (tin[v] == NONE) {
          par_e[v] = eid; children[u]++; est[etop++] = eid;
          tin[v] = low[v] = timer++;
          dtop++; dfs_u[dtop] = (uint32_t)v; dfs_e[dtop] = rp[v];
        } else if (tin[v] < tin[u]) {
          est[etop++] = eid;
          if (tin[v] < low[u]) low[u] = tin[v];
        }
      } else {
        if (dtop == 0) {
          if (children[root] >= 2) is_art[root] = 1;
          break;
        }
        uint32_t pe = par_e[u];
        dtop--;
        size_t p = dfs_u[dtop];
        if (low[u] < low[p]) low[p] = low[u];
        if (low[u] > tin[p]) bridges++;
        if (low[u] >= tin[p]) {
          if (p != root) is_art[p] = 1;
          uint64_t csz = 0, cxor = 0;
          while (etop > 0) {
            uint32_t x = est[--etop];
            csz++; cxor ^= (uint64_t)x;
            if (x == pe) break;
          }
          bcc_cnt++;
          bcc_hash = (bcc_hash ^ csz ^ (cxor << 16)) * 0x100000001b3ULL;
        }
      }
    }
  }
  uint64_t arts = 0;
  for (size_t i = 0; i < n; i++) arts += is_art[i];
  return arts ^ (bridges << 16) ^ (bcc_cnt << 32) ^ bcc_hash;
}

int main(void) {
  size_t n = 24576;
  UndirEdgeCsr g0 = build_clusters(n, 32, 0x0319bcc00019ULL);
  UndirEdgeCsr g1 = build_clusters(n, 24, 0x0319bcc99919ULL);
  size_t max_e = (g0.num_edges > g1.num_edges) ? g0.num_edges : g1.num_edges;
  uint32_t *tin = (uint32_t *)malloc(n * 4), *low = (uint32_t *)malloc(n * 4);
  uint8_t *is_art = (uint8_t *)malloc(n);
  uint32_t *par_e = (uint32_t *)malloc(n * 4), *children = (uint32_t *)malloc(n * 4);
  uint32_t *dfs_u = (uint32_t *)malloc((n + 2) * 4), *dfs_e = (uint32_t *)malloc((n + 2) * 4);
  uint32_t *est = (uint32_t *)malloc((max_e + 4) * 4);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 12; r++) {
    uint64_t v = run_bcc((r & 1) == 0 ? &g0 : &g1, tin, low, is_art, par_e, children, dfs_u, dfs_e, est);
    checksum = (checksum ^ v) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0160_biconnected_articulation checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g0.row_ptr); free(g0.col_idx); free(g0.edge_id);
  free(g1.row_ptr); free(g1.col_idx); free(g1.edge_id);
  free(tin); free(low); free(is_art); free(par_e); free(children); free(dfs_u); free(dfs_e); free(est);
  return 0;
}
