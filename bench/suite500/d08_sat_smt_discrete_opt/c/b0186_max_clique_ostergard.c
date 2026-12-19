#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 Domain 08 (`b0186_max_clique_ostergard`): Exact maximum clique solver using
   Östergård's bottom-up branch-and-bound (`c[i]` pruning table) combined with greedy
   sequential coloring upper bounds on 64-bit bitset graphs. */

enum {
  NV = 64,
  INSTANCES = 400
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static void gen_reordered_graph(uint64_t seed, uint64_t *restrict raw_adj, uint64_t *restrict adj,
                                size_t *restrict order, uint32_t *restrict deg) {
  uint64_t rng = seed;
  for (size_t u = 0; u < NV; u++) raw_adj[u] = 0;
  for (size_t u = 0; u < NV; u++) {
    for (size_t v = u + 1; v < NV; v++) {
      rng = splitmix64(rng);
      if ((rng % 100ULL) < 68ULL) {
        raw_adj[u] |= 1ULL << v;
        raw_adj[v] |= 1ULL << u;
      }
    }
  }
  for (size_t u = 0; u < NV; u++) {
    order[u] = u;
    deg[u] = (uint32_t)__builtin_popcountll(raw_adj[u]);
  }
  for (size_t i = 1; i < NV; i++) {
    size_t key_u = order[i];
    uint32_t key_d = deg[key_u];
    size_t j = i;
    while (j > 0 && deg[order[j - 1]] < key_d) {
      order[j] = order[j - 1];
      j--;
    }
    order[j] = key_u;
  }
  for (size_t i = 0; i < NV; i++) {
    uint64_t mask = 0;
    size_t ui = order[i];
    for (size_t j = 0; j < NV; j++) {
      if ((raw_adj[ui] & (1ULL << order[j])) != 0ULL) mask |= 1ULL << j;
    }
    adj[i] = mask;
  }
}

static size_t color_sort(uint64_t cand, const uint64_t *restrict adj, size_t *restrict v_ord,
                         uint32_t *restrict v_col, size_t base) {
  uint64_t rem = cand;
  size_t pos = base;
  uint32_t c = 0;
  while (rem != 0ULL) {
    c++;
    uint64_t q = rem;
    while (q != 0ULL) {
      size_t v = (size_t)__builtin_ctzll(q);
      v_ord[pos] = v;
      v_col[pos] = c;
      pos++;
      uint64_t vbit = 1ULL << v;
      rem &= ~vbit;
      q &= ~(adj[v] | vbit);
    }
  }
  return pos - base;
}

static bool clique_expand(size_t depth, uint64_t cand, uint64_t cur_mask,
                          uint32_t *restrict best_sz, uint64_t *restrict best_mask,
                          const uint64_t *restrict adj, const uint32_t *restrict c_tbl,
                          size_t *restrict v_ord, uint32_t *restrict v_col,
                          uint64_t *restrict out_nodes) {
  size_t base = depth * NV;
  size_t cnt = color_sort(cand, adj, v_ord, v_col, base);
  uint64_t nodes = 1ULL;
  uint64_t rem = cand;

  for (size_t idx = cnt; idx > 0; idx--) {
    size_t v = v_ord[base + idx - 1];
    uint32_t col_ub = v_col[base + idx - 1];
    if ((uint32_t)depth + col_ub <= *best_sz) {
      *out_nodes = nodes;
      return false;
    }
    if ((uint32_t)depth + c_tbl[v] <= *best_sz) {
      *out_nodes = nodes;
      return false;
    }
    uint64_t next_mask = cur_mask | (1ULL << v);
    uint64_t next_cand = rem & adj[v];
    if (next_cand == 0ULL) {
      if ((uint32_t)depth + 1U > *best_sz) {
        *best_sz = (uint32_t)depth + 1U;
        *best_mask = next_mask;
        *out_nodes = nodes;
        return true;
      }
    } else if (depth + 1 < NV) {
      uint64_t sub = 0;
      bool imp = clique_expand(depth + 1, next_cand, next_mask, best_sz, best_mask, adj, c_tbl,
                               v_ord, v_col, &sub);
      nodes += sub;
      if (imp) {
        *out_nodes = nodes;
        return true;
      }
    }
    rem &= ~(1ULL << v);
  }
  *out_nodes = nodes;
  return false;
}

int main(void) {
  uint64_t *raw_adj = (uint64_t *)calloc(NV, sizeof(uint64_t));
  uint64_t *adj = (uint64_t *)calloc(NV, sizeof(uint64_t));
  size_t *order = (size_t *)calloc(NV, sizeof(size_t));
  uint32_t *deg = (uint32_t *)calloc(NV, sizeof(uint32_t));
  uint32_t *c_tbl = (uint32_t *)calloc(NV, sizeof(uint32_t));
  size_t *v_ord = (size_t *)calloc(NV * NV, sizeof(size_t));
  uint32_t *v_col = (uint32_t *)calloc(NV * NV, sizeof(uint32_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t inst = 0; inst < INSTANCES; inst++) {
    uint64_t seed = splitmix64(0x3650991122334455ULL + (uint64_t)inst * 0x9e3779b97f4a7c15ULL);
    gen_reordered_graph(seed, raw_adj, adj, order, deg);
    for (size_t i = 0; i < NV; i++) c_tbl[i] = 0;
    uint32_t best_sz = 0;
    uint64_t best_mask = 0, nodes = 0, suf_mask = 0;
    for (size_t ii = NV; ii > 0; ii--) {
      size_t i = ii - 1;
      uint64_t cand = adj[i] & suf_mask;
      uint64_t sub = 0;
      (void)clique_expand(1, cand, 1ULL << i, &best_sz, &best_mask, adj, c_tbl, v_ord, v_col, &sub);
      nodes += sub;
      if (best_sz == 0U) {
        best_sz = 1U;
        best_mask = 1ULL << i;
      }
      c_tbl[i] = best_sz;
      suf_mask |= 1ULL << i;
    }
    checksum = fnv_mix(fnv_mix(fnv_mix(checksum, best_sz), best_mask), nodes);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0186_max_clique_ostergard checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(raw_adj);
  free(adj);
  free(order);
  free(deg);
  free(c_tbl);
  free(v_ord);
  free(v_col);
  return 0;
}
