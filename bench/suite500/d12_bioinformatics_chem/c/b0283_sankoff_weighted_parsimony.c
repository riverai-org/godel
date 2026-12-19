#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_LEAVES = 96, N_NODES = 191, N_SITES = 1024, INF_C = 10000000 };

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
  uint16_t left, right;
} Branch;

static const int32_t COST_MAT[16] = {
    0, 5, 2, 6,
    6, 0, 5, 2,
    3, 6, 0, 5,
    5, 3, 6, 0,
};

static void build_tree(uint64_t seed, Branch *restrict tree) {
  uint16_t active[N_LEAVES];
  for (size_t i = 0; i < N_LEAVES; i++) {
    tree[i] = (Branch){0, 0};
    active[i] = (uint16_t)i;
  }
  uint64_t rng = seed;
  size_t rem = N_LEAVES, nlen = N_LEAVES;
  for (size_t step = 0; step < N_LEAVES - 1; step++) {
    rng = splitmix64(rng);
    size_t i1 = (size_t)(rng % (uint64_t)rem);
    rng = splitmix64(rng);
    size_t i2 = (size_t)(rng % (uint64_t)(rem - 1));
    if (i2 >= i1) i2++;
    uint16_t nid = (uint16_t)nlen;
    tree[nlen++] = (Branch){active[i1], active[i2]};
    active[i1] = nid;
    active[i2] = active[rem - 1];
    rem--;
  }
}

static uint8_t *gen_leaves(const Branch *restrict tree, uint64_t seed) {
  uint8_t *all = (uint8_t *)malloc(N_NODES * N_SITES);
  uint64_t rng = seed;
  size_t root = N_NODES - 1;
  for (size_t s = 0; s < N_SITES; s++) {
    rng = splitmix64(rng);
    all[root * N_SITES + s] = (uint8_t)(rng & 3ULL);
  }
  for (size_t idx = 0; idx < N_LEAVES - 1; idx++) {
    size_t u = N_NODES - 1 - idx;
    Branch br = tree[u];
    const uint8_t *up = all + u * N_SITES;
    uint8_t *lp = all + (size_t)br.left * N_SITES;
    uint8_t *rp = all + (size_t)br.right * N_SITES;
    for (size_t s = 0; s < N_SITES; s++) {
      uint8_t pb = up[s];
      rng = splitmix64(rng);
      lp[s] = (rng & 15ULL) == 0 ? (uint8_t)((rng >> 8) & 3ULL) : pb;
      rp[s] = ((rng >> 16) & 15ULL) == 0 ? (uint8_t)((rng >> 24) & 3ULL) : pb;
    }
  }
  uint8_t *leaves = (uint8_t *)malloc(N_LEAVES * N_SITES);
  memcpy(leaves, all, N_LEAVES * N_SITES);
  free(all);
  return leaves;
}

static void solve_alignment(const Branch *restrict tree, const uint8_t *restrict leaves,
                            int32_t *restrict dp, uint8_t *restrict anc,
                            int64_t *out_cost, uint64_t *out_hash) {
  int64_t total_cost = 0;
  uint64_t h = 0xcbf29ce484222325ULL;
  const size_t root = N_NODES - 1;

  for (size_t s = 0; s < N_SITES; s++) {
    for (size_t l = 0; l < N_LEAVES; l++) {
      size_t sym = leaves[l * N_SITES + s];
      for (size_t a = 0; a < 4; a++) dp[l * 4 + a] = (a == sym) ? 0 : INF_C;
    }
    for (size_t u = N_LEAVES; u < N_NODES; u++) {
      Branch br = tree[u];
      const int32_t *ld = dp + (size_t)br.left * 4;
      const int32_t *rd = dp + (size_t)br.right * 4;
      int32_t *ud = dp + u * 4;
      for (size_t a = 0; a < 4; a++) {
        const int32_t *crow = COST_MAT + a * 4;
        int32_t min_l = INF_C, min_r = INF_C;
        for (size_t b = 0; b < 4; b++) {
          int32_t vl = crow[b] + ld[b];
          if (vl < min_l) min_l = vl;
          int32_t vr = crow[b] + rd[b];
          if (vr < min_r) min_r = vr;
        }
        ud[a] = min_l + min_r;
      }
    }
    int32_t best_c = dp[root * 4];
    uint8_t best_a = 0;
    for (size_t a = 1; a < 4; a++) {
      if (dp[root * 4 + a] < best_c) { best_c = dp[root * 4 + a]; best_a = (uint8_t)a; }
    }
    total_cost += (int64_t)best_c;
    anc[root] = best_a;

    for (size_t idx = 0; idx < N_LEAVES - 1; idx++) {
      size_t u = N_NODES - 1 - idx;
      Branch br = tree[u];
      const int32_t *crow = COST_MAT + (size_t)anc[u] * 4;
      size_t l = br.left, r = br.right;
      int32_t bl_sc = INF_C, br_sc = INF_C;
      uint8_t bl_a = 0, br_a = 0;
      for (size_t b = 0; b < 4; b++) {
        int32_t cl = crow[b] + dp[l * 4 + b];
        if (cl < bl_sc) { bl_sc = cl; bl_a = (uint8_t)b; }
        int32_t cr = crow[b] + dp[r * 4 + b];
        if (cr < br_sc) { br_sc = cr; br_a = (uint8_t)b; }
      }
      anc[l] = bl_a;
      anc[r] = br_a;
    }
    uint64_t site_h = (uint64_t)(int64_t)best_c;
    for (size_t u = N_LEAVES; u < N_NODES; u++) {
      site_h = (site_h ^ (uint64_t)anc[u]) * 0x100000001b3ULL;
    }
    h = (h ^ site_h) * 0x100000001b3ULL;
  }
  *out_cost = total_cost;
  *out_hash = h;
}

int main(void) {
  const size_t num_models = 4;
  Branch trees[4][N_NODES];
  uint8_t *alns[4];
  for (size_t m = 0; m < num_models; m++) {
    build_tree(0x0581a000ULL + (uint64_t)m * 0x9e3779b9ULL, trees[m]);
    alns[m] = gen_leaves(trees[m], 0x0581b000ULL + (uint64_t)m * 0xbf58476dULL);
  }
  int32_t dp[N_NODES * 4];
  uint8_t anc[N_NODES];

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 2; rep++) {
    for (size_t m = 0; m < num_models; m++) {
      int64_t tc = 0;
      uint64_t sh = 0;
      solve_alignment(trees[m], alns[m], dp, anc, &tc, &sh);
      checksum = (checksum ^ (uint64_t)tc ^ sh) * 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0283_sankoff_weighted_parsimony checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  for (size_t m = 0; m < num_models; m++) free(alns[m]);
  return 0;
}
