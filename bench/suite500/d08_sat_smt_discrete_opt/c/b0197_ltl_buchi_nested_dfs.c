#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 08 (`b0197_ltl_buchi_nested_dfs`): LTL Büchi automaton synchronous product
   and CVWY iterative Nested-DFS accepting-cycle model checker. */

enum {
  KS_STATES = 2048,
  NBA_STATES = 3,
  PROD_STATES = 6144,
  MAX_EDGES = 32768,
  INSTANCES = 240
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

static void build_buchi_product(uint64_t seed, bool inject_lasso, uint8_t *restrict props,
                                size_t *restrict ks_off, uint16_t *restrict ks_to,
                                size_t *restrict prod_off, uint16_t *restrict prod_to,
                                uint8_t *restrict accepting) {
  uint64_t rng = seed;
  for (size_t s = 0; s < KS_STATES; s++) {
    rng = splitmix64(rng);
    uint8_t req = ((rng & 7ULL) == 0ULL) ? 1U : 0U;
    uint8_t grant = (inject_lasso && s >= 1980) ? 0U : ((((rng >> 4) % 5ULL) == 0ULL) ? 1U : 0U);
    props[s] = (uint8_t)(req | (grant << 1));
  }
  if (inject_lasso) props[1980] = 1U;

  size_t epos = 0;
  for (size_t s = 0; s < KS_STATES; s++) {
    ks_off[s] = epos;
    for (size_t k = 0; k < 3; k++) {
      rng = splitmix64(rng);
      size_t nxt;
      if (inject_lasso && s >= 1980 && k == 0) {
        nxt = (s + 1 < KS_STATES) ? (s + 1) : 1980;
      } else {
        size_t base = (s + 1 < KS_STATES) ? (s + 1) : 0;
        nxt = (k == 0) ? base : (size_t)(rng % KS_STATES);
      }
      ks_to[epos++] = (uint16_t)nxt;
    }
  }
  ks_off[KS_STATES] = epos;

  size_t ppos = 0;
  for (size_t s = 0; s < KS_STATES; s++) {
    bool has_req = (props[s] & 1U) != 0U;
    bool has_grant = (props[s] & 2U) != 0U;
    for (size_t q = 0; q < NBA_STATES; q++) {
      size_t u = s * NBA_STATES + q;
      accepting[u] = (q == 1) ? 1U : 0U;
      prod_off[u] = ppos;
      for (size_t ei = ks_off[s]; ei < ks_off[s + 1]; ei++) {
        size_t ns = ks_to[ei];
        if (q == 0) {
          prod_to[ppos++] = (uint16_t)(ns * NBA_STATES + 0);
          if (has_req && !has_grant) prod_to[ppos++] = (uint16_t)(ns * NBA_STATES + 1);
        } else if (q == 1) {
          if (!has_grant) prod_to[ppos++] = (uint16_t)(ns * NBA_STATES + 1);
        }
      }
    }
  }
  prod_off[PROD_STATES] = ppos;
}

static void nested_dfs_check(const size_t *restrict prod_off, const uint16_t *restrict prod_to,
                             const uint8_t *restrict accepting, uint8_t *restrict vis1,
                             uint8_t *restrict on_stk1, uint8_t *restrict vis2,
                             uint16_t *restrict stk1_n, size_t *restrict stk1_e,
                             uint16_t *restrict stk2_n, size_t *restrict stk2_e,
                             uint64_t *restrict out_cex, uint64_t *restrict out_ov,
                             uint64_t *restrict out_iv) {
  memset(vis1, 0, PROD_STATES);
  memset(on_stk1, 0, PROD_STATES);
  memset(vis2, 0, PROD_STATES);
  vis1[0] = 1;
  on_stk1[0] = 1;
  stk1_n[0] = 0;
  stk1_e[0] = prod_off[0];
  size_t top1 = 1;
  uint64_t outer_vis = 1, inner_vis = 0;

  while (top1 > 0) {
    size_t u = stk1_n[top1 - 1];
    size_t ei = stk1_e[top1 - 1];
    if (ei < prod_off[u + 1]) {
      stk1_e[top1 - 1] = ei + 1;
      size_t v = prod_to[ei];
      if (!vis1[v]) {
        vis1[v] = 1;
        on_stk1[v] = 1;
        outer_vis++;
        stk1_n[top1] = (uint16_t)v;
        stk1_e[top1] = prod_off[v];
        top1++;
      }
    } else {
      if (accepting[u] && !vis2[u]) {
        vis2[u] = 1;
        inner_vis++;
        stk2_n[0] = (uint16_t)u;
        stk2_e[0] = prod_off[u];
        size_t top2 = 1;
        while (top2 > 0) {
          size_t x = stk2_n[top2 - 1];
          size_t ej = stk2_e[top2 - 1];
          if (ej < prod_off[x + 1]) {
            stk2_e[top2 - 1] = ej + 1;
            size_t y = prod_to[ej];
            if (on_stk1[y]) {
              *out_cex = 1ULL;
              *out_ov = outer_vis;
              *out_iv = inner_vis;
              return;
            }
            if (!vis2[y]) {
              vis2[y] = 1;
              inner_vis++;
              stk2_n[top2] = (uint16_t)y;
              stk2_e[top2] = prod_off[y];
              top2++;
            }
          } else {
            top2--;
          }
        }
      }
      on_stk1[u] = 0;
      top1--;
    }
  }
  *out_cex = 0ULL;
  *out_ov = outer_vis;
  *out_iv = inner_vis;
}

int main(void) {
  uint8_t *props = (uint8_t *)calloc(KS_STATES, sizeof(uint8_t));
  size_t *ks_off = (size_t *)calloc(KS_STATES + 1, sizeof(size_t));
  uint16_t *ks_to = (uint16_t *)calloc(KS_STATES * 4, sizeof(uint16_t));
  size_t *prod_off = (size_t *)calloc(PROD_STATES + 1, sizeof(size_t));
  uint16_t *prod_to = (uint16_t *)calloc(MAX_EDGES, sizeof(uint16_t));
  uint8_t *accepting = (uint8_t *)calloc(PROD_STATES, sizeof(uint8_t));
  uint8_t *vis1 = (uint8_t *)calloc(PROD_STATES, sizeof(uint8_t));
  uint8_t *on_stk1 = (uint8_t *)calloc(PROD_STATES, sizeof(uint8_t));
  uint8_t *vis2 = (uint8_t *)calloc(PROD_STATES, sizeof(uint8_t));
  uint16_t *stk1_n = (uint16_t *)calloc(PROD_STATES, sizeof(uint16_t));
  size_t *stk1_e = (size_t *)calloc(PROD_STATES, sizeof(size_t));
  uint16_t *stk2_n = (uint16_t *)calloc(PROD_STATES, sizeof(uint16_t));
  size_t *stk2_e = (size_t *)calloc(PROD_STATES, sizeof(size_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t inst = 0; inst < INSTANCES; inst++) {
    uint64_t seed = splitmix64(0x39401234abcd5678ULL + (uint64_t)inst * 0x9e3779b97f4a7c15ULL);
    build_buchi_product(seed, (inst & 1U) == 1U, props, ks_off, ks_to, prod_off, prod_to, accepting);
    uint64_t cex = 0, ov = 0, iv = 0;
    nested_dfs_check(prod_off, prod_to, accepting, vis1, on_stk1, vis2, stk1_n, stk1_e, stk2_n,
                     stk2_e, &cex, &ov, &iv);
    checksum = fnv_mix(fnv_mix(fnv_mix(checksum, cex), ov), iv);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0197_ltl_buchi_nested_dfs checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(props);
  free(ks_off);
  free(ks_to);
  free(prod_off);
  free(prod_to);
  free(accepting);
  free(vis1);
  free(on_stk1);
  free(vis2);
  free(stk1_n);
  free(stk1_e);
  free(stk2_n);
  free(stk2_e);
  return 0;
}
