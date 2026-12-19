#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 08 (`b0187_multidim_knapsack_dp`): Unbounded and Bounded 2D
   multi-dimensional knapsack dynamic programming with binary item splitting. */

enum {
  MAX_W = 96,
  MAX_V = 96,
  STRIDE = 97,
  CELLS = 9409,
  N_ITEMS = 64,
  ROUNDS = 24
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

typedef struct {
  size_t w;
  size_t vol;
  uint64_t val;
  size_t cnt;
} Item2D;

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

static void gen_items(uint64_t seed, Item2D *restrict items) {
  uint64_t rng = seed;
  for (size_t i = 0; i < N_ITEMS; i++) {
    rng = splitmix64(rng);
    size_t w = 3 + (size_t)(rng % 22ULL);
    rng = splitmix64(rng);
    size_t vol = 3 + (size_t)(rng % 22ULL);
    rng = splitmix64(rng);
    uint64_t val = 10ULL + (rng % 250ULL);
    rng = splitmix64(rng);
    size_t cnt = 1 + (size_t)(rng % 6ULL);
    items[i] = (Item2D){w, vol, val, cnt};
  }
}

static inline void relax_01_2d(size_t bw, size_t bv, uint64_t bval, uint64_t *restrict dp) {
  for (size_t w = MAX_W; w >= bw; w--) {
    uint64_t *restrict row = dp + w * STRIDE;
    const uint64_t *restrict prev_row = dp + (w - bw) * STRIDE;
    for (size_t v = MAX_V; v >= bv; v--) {
      uint64_t cand = prev_row[v - bv] + bval;
      if (cand > row[v]) row[v] = cand;
      if (v == 0) break;
    }
    if (w == 0) break;
  }
}

static void solve_bounded_2d(const Item2D *restrict items, uint64_t *restrict dp,
                             uint64_t *restrict out_opt, uint64_t *restrict out_h) {
  memset(dp, 0, CELLS * sizeof(uint64_t));
  for (size_t i = 0; i < N_ITEMS; i++) {
    Item2D it = items[i];
    size_t rem = it.cnt, k = 1;
    while (rem > 0) {
      size_t take = k < rem ? k : rem;
      size_t bw = it.w * take, bv = it.vol * take;
      if (bw <= MAX_W && bv <= MAX_V) relax_01_2d(bw, bv, it.val * (uint64_t)take, dp);
      rem -= take;
      k <<= 1;
    }
  }
  uint64_t h = FNV_OFFSET;
  for (size_t w = 0; w <= MAX_W; w += 8) h = fnv_mix(h, dp[w * STRIDE + w]);
  *out_opt = dp[MAX_W * STRIDE + MAX_V];
  *out_h = h;
}

static uint64_t solve_unbounded_2d(const Item2D *restrict items, uint64_t *restrict dp) {
  memset(dp, 0, CELLS * sizeof(uint64_t));
  for (size_t i = 0; i < N_ITEMS; i++) {
    size_t iw = items[i].w, iv = items[i].vol;
    uint64_t ival = items[i].val;
    for (size_t w = iw; w <= MAX_W; w++) {
      uint64_t *restrict row = dp + w * STRIDE;
      const uint64_t *restrict prev_row = dp + (w - iw) * STRIDE;
      for (size_t v = iv; v <= MAX_V; v++) {
        uint64_t cand = prev_row[v - iv] + ival;
        if (cand > row[v]) row[v] = cand;
      }
    }
  }
  return dp[MAX_W * STRIDE + MAX_V];
}

int main(void) {
  Item2D *items = (Item2D *)calloc(N_ITEMS, sizeof(Item2D));
  uint64_t *dp = (uint64_t *)calloc(CELLS, sizeof(uint64_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t rd = 0; rd < ROUNDS; rd++) {
    uint64_t seed = splitmix64(0x36905566778899aaULL + (uint64_t)rd * 0x9e3779b97f4a7c15ULL);
    gen_items(seed, items);
    uint64_t opt_b = 0, bh = 0;
    solve_bounded_2d(items, dp, &opt_b, &bh);
    uint64_t opt_u = solve_unbounded_2d(items, dp);
    uint64_t dom_ok = (opt_u >= opt_b) ? 1ULL : 0ULL;
    checksum = fnv_mix(fnv_mix(fnv_mix(fnv_mix(checksum, opt_b), opt_u), dom_ok), bh);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0187_multidim_knapsack_dp checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(items);
  free(dp);
  return 0;
}
