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

typedef struct { size_t n; uint32_t *par, *child_ptr, *child_col, *weights; } RootedTree;
typedef struct { size_t n; uint32_t *row_ptr, *col_idx, *weights; } WeightedDag;

static RootedTree build_tree(size_t n, uint64_t seed) {
  uint32_t *par = (uint32_t *)calloc(n, 4), *deg = (uint32_t *)calloc(n, 4);
  uint32_t *ws = (uint32_t *)malloc(n * 4);
  uint64_t rng = seed;
  rng = splitmix64(rng); ws[0] = (uint32_t)((rng & 1023ULL) + 10ULL);
  for (size_t u = 1; u < n; u++) {
    rng = splitmix64(rng);
    size_t p = ((rng & 3ULL) != 0ULL) ? (u - 1 - ((size_t)(rng >> 4) % (u < 16 ? u : 16)))
                                      : ((size_t)(rng >> 4) % u);
    par[u] = (uint32_t)p; deg[p]++;
    ws[u] = (uint32_t)(((rng >> 20) & 1023ULL) + 10ULL);
  }
  uint32_t *cp = (uint32_t *)calloc(n + 1, 4);
  for (size_t i = 0; i < n; i++) cp[i + 1] = cp[i] + deg[i];
  uint32_t *cc = (uint32_t *)malloc(cp[n] * 4), *cur = (uint32_t *)malloc(n * 4);
  for (size_t i = 0; i < n; i++) cur[i] = cp[i];
  for (size_t u = 1; u < n; u++) cc[cur[par[u]]++] = (uint32_t)u;
  free(deg); free(cur);
  RootedTree t = {n, par, cp, cc, ws};
  return t;
}

static WeightedDag build_dag(size_t n, size_t out_deg, uint64_t seed) {
  uint32_t *eu = (uint32_t *)malloc(n * out_deg * 4), *ev = (uint32_t *)malloc(n * out_deg * 4);
  uint32_t *deg = (uint32_t *)calloc(n, 4), *ws = (uint32_t *)malloc(n * 4);
  size_t m = 0;
  uint64_t rng = seed;
  for (size_t u = 0; u < n; u++) {
    rng = splitmix64(rng); ws[u] = (uint32_t)((rng & 511ULL) + 8ULL);
    size_t rem = n - 1 - u;
    if (rem > 0) {
      size_t span = (rem < 64) ? rem : 64;
      for (size_t k = 0; k < out_deg; k++) {
        rng = splitmix64(rng);
        eu[m] = (uint32_t)u; ev[m++] = (uint32_t)(u + 1 + ((size_t)rng % span)); deg[u]++;
      }
    }
  }
  uint32_t *rp = (uint32_t *)calloc(n + 1, 4);
  for (size_t i = 0; i < n; i++) rp[i + 1] = rp[i] + deg[i];
  uint32_t *ci = (uint32_t *)malloc(rp[n] * 4), *cur = (uint32_t *)malloc(n * 4);
  for (size_t i = 0; i < n; i++) cur[i] = rp[i];
  for (size_t e = 0; e < m; e++) ci[cur[eu[e]]++] = ev[e];
  free(eu); free(ev); free(deg); free(cur);
  WeightedDag d = {n, rp, ci, ws};
  return d;
}

static uint64_t solve_tree(const RootedTree *restrict t, uint32_t bump, uint64_t *restrict dp_in,
                           uint64_t *restrict dp_out, uint8_t *restrict chosen,
                           uint64_t *restrict out_cnt) {
  size_t n = t->n;
  const uint32_t *restrict cp = t->child_ptr, *restrict cc = t->child_col, *restrict ws = t->weights;
  for (size_t ri = 0; ri < n; ri++) {
    size_t u = n - 1 - ri;
    uint64_t si = (uint64_t)(ws[u] + (((uint32_t)u & 7U) * bump)), so = 0;
    for (size_t e = cp[u], hi = cp[u + 1]; e < hi; e++) {
      size_t c = cc[e];
      si += dp_out[c];
      so += (dp_in[c] > dp_out[c]) ? dp_in[c] : dp_out[c];
    }
    dp_in[u] = si; dp_out[u] = so;
  }
  chosen[0] = (dp_in[0] >= dp_out[0]) ? 1 : 0;
  uint64_t cnt = chosen[0];
  for (size_t u = 1; u < n; u++) {
    chosen[u] = (!chosen[t->par[u]] && dp_in[u] >= dp_out[u]) ? 1 : 0;
    cnt += chosen[u];
  }
  *out_cnt = cnt;
  return (dp_in[0] > dp_out[0]) ? dp_in[0] : dp_out[0];
}

static uint64_t solve_dag(const WeightedDag *restrict d, uint32_t bump, uint64_t *restrict take,
                          uint64_t *restrict skip) {
  size_t n = d->n;
  const uint32_t *restrict rp = d->row_ptr, *restrict ci = d->col_idx, *restrict ws = d->weights;
  uint64_t best_all = 0;
  for (size_t ri = 0; ri < n; ri++) {
    size_t u = n - 1 - ri;
    uint64_t wu = (uint64_t)(ws[u] + (((uint32_t)u & 7U) * bump));
    uint64_t bs = 0, ba = 0;
    for (size_t e = rp[u], hi = rp[u + 1]; e < hi; e++) {
      size_t v = ci[e];
      if (skip[v] > bs) bs = skip[v];
      uint64_t bv = (take[v] > skip[v]) ? take[v] : skip[v];
      if (bv > ba) ba = bv;
    }
    take[u] = wu + bs; skip[u] = ba;
    if (take[u] > best_all) best_all = take[u];
    if (ba > best_all) best_all = ba;
  }
  return best_all;
}

int main(void) {
  size_t n = 65536;
  RootedTree tree = build_tree(n, 0x0346a1150046ULL);
  WeightedDag dag = build_dag(n, 6, 0x0346da900046ULL);
  uint64_t *dp_in = (uint64_t *)malloc(n * 8), *dp_out = (uint64_t *)malloc(n * 8);
  uint8_t *chosen = (uint8_t *)malloc(n);
  uint64_t *dt = (uint64_t *)malloc(n * 8), *ds = (uint64_t *)malloc(n * 8);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 10; r++) {
    uint64_t cnt = 0;
    uint64_t tw = solve_tree(&tree, (uint32_t)r, dp_in, dp_out, chosen, &cnt);
    uint64_t dw = solve_dag(&dag, (uint32_t)r, dt, ds);
    checksum = (checksum ^ tw ^ (cnt << 32) ^ dw) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0175_mwis_tree_dag_dp checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(tree.par); free(tree.child_ptr); free(tree.child_col); free(tree.weights);
  free(dag.row_ptr); free(dag.col_idx); free(dag.weights);
  free(dp_in); free(dp_out); free(chosen); free(dt); free(ds);
  return 0;
}
