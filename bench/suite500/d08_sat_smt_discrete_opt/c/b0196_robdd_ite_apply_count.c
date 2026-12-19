#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 Domain 08 (`b0196_robdd_ite_apply_count`): Reduced Ordered Binary Decision Diagram
   (ROBDD) engine with unique-table hash-consing, ITE memoization, and N-queens SAT counting. */

enum {
  MAX_NODES = 65536,
  UNIQ_CAP = 131072,
  UNIQ_MASK = 131071,
  CACHE_CAP = 131072,
  CACHE_MASK = 131071
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

typedef struct {
  uint16_t var_id;
  uint32_t lo;
  uint32_t hi;
} BddNode;

typedef struct {
  uint32_t f, g, h, res;
} IteEntry;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline size_t uniq_hash(uint16_t v, uint32_t lo, uint32_t hi) {
  uint64_t k = ((uint64_t)v * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)lo * 0xbf58476d1ce4e5b9ULL) ^
               ((uint64_t)hi * 0x94d049bb133111ebULL);
  return (size_t)(k ^ (k >> 17)) & UNIQ_MASK;
}

static inline size_t ite_hash(uint32_t f, uint32_t g, uint32_t h) {
  uint64_t k = ((uint64_t)f * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)g * 0xbf58476d1ce4e5b9ULL) ^
               ((uint64_t)h * 0x94d049bb133111ebULL);
  return (size_t)(k ^ (k >> 17)) & CACHE_MASK;
}

static uint32_t bdd_mk(uint16_t v, uint32_t lo, uint32_t hi, BddNode *restrict nodes,
                       int32_t *restrict uniq, size_t *restrict io_nn) {
  if (lo == hi) return lo;
  size_t idx = uniq_hash(v, lo, hi);
  for (size_t probe = 0; probe < UNIQ_CAP; probe++) {
    int32_t cur = uniq[idx];
    if (cur < 0) {
      if (*io_nn < MAX_NODES) {
        size_t id = (*io_nn)++;
        nodes[id] = (BddNode){v, lo, hi};
        uniq[idx] = (int32_t)id;
        return (uint32_t)id;
      }
      return 0U;
    }
    BddNode nd = nodes[cur];
    if (nd.var_id == v && nd.lo == lo && nd.hi == hi) return (uint32_t)cur;
    idx = (idx + 1) & UNIQ_MASK;
  }
  return 0U;
}

static uint32_t bdd_ite(size_t depth, uint32_t f, uint32_t g, uint32_t h, BddNode *restrict nodes,
                        int32_t *restrict uniq, IteEntry *restrict cache, size_t *restrict io_nn) {
  if (f == 1U) return g;
  if (f == 0U) return h;
  if (g == h) return g;
  if (g == 1U && h == 0U) return f;
  size_t slot = ite_hash(f, g, h);
  IteEntry ce = cache[slot];
  if (ce.f == f && ce.g == g && ce.h == h && ce.res != 0xffffffffU) return ce.res;
  if (depth >= 127) return 0U;

  BddNode nf = nodes[f], ng = nodes[g], nh = nodes[h];
  uint16_t top = nf.var_id;
  if (ng.var_id < top) top = ng.var_id;
  if (nh.var_id < top) top = nh.var_id;
  uint32_t f0 = nf.var_id == top ? nf.lo : f, f1 = nf.var_id == top ? nf.hi : f;
  uint32_t g0 = ng.var_id == top ? ng.lo : g, g1 = ng.var_id == top ? ng.hi : g;
  uint32_t h0 = nh.var_id == top ? nh.lo : h, h1 = nh.var_id == top ? nh.hi : h;

  uint32_t r0 = bdd_ite(depth + 1, f0, g0, h0, nodes, uniq, cache, io_nn);
  uint32_t r1 = bdd_ite(depth + 1, f1, g1, h1, nodes, uniq, cache, io_nn);
  uint32_t res = bdd_mk(top, r0, r1, nodes, uniq, io_nn);
  cache[slot] = (IteEntry){f, g, h, res};
  return res;
}

static uint64_t bdd_sat_count(uint32_t root, size_t nvars, size_t nnodes,
                              const BddNode *restrict nodes, uint64_t *restrict memo) {
  memo[0] = 0ULL;
  memo[1] = 1ULL;
  for (size_t id = 2; id < nnodes; id++) {
    BddNode nd = nodes[id];
    size_t v = nd.var_id;
    size_t lo_v = nd.lo < 2U ? nvars : nodes[nd.lo].var_id;
    size_t hi_v = nd.hi < 2U ? nvars : nodes[nd.hi].var_id;
    size_t sl = lo_v - v - 1, sh = hi_v - v - 1;
    uint64_t c_lo = sl < 64 ? (memo[nd.lo] << sl) : 0ULL;
    uint64_t c_hi = sh < 64 ? (memo[nd.hi] << sh) : 0ULL;
    memo[id] = c_lo + c_hi;
  }
  if (root < 2U) return (root == 1U && nvars < 64) ? (1ULL << nvars) : 0ULL;
  size_t rv = nodes[root].var_id;
  return rv < 64 ? (memo[root] << rv) : 0ULL;
}

static void solve_nqueens_bdd(size_t n, BddNode *restrict nodes, int32_t *restrict uniq,
                              IteEntry *restrict cache, uint64_t *restrict memo,
                              uint32_t *restrict vars, uint64_t *restrict out_sols,
                              uint64_t *restrict out_nn) {
  size_t nvars = n * n;
  for (size_t i = 0; i < UNIQ_CAP; i++) uniq[i] = -1;
  for (size_t i = 0; i < CACHE_CAP; i++) cache[i] = (IteEntry){0, 0, 0, 0xffffffffU};
  nodes[0] = (BddNode){65535U, 0, 0};
  nodes[1] = (BddNode){65535U, 1, 1};
  size_t nn = 2;
  for (size_t v = 0; v < nvars; v++) vars[v] = bdd_mk((uint16_t)v, 0, 1, nodes, uniq, &nn);

  uint32_t board = 1U;
  for (size_t r = 0; r < n; r++) {
    uint32_t row_any = 0U;
    for (size_t c = 0; c < n; c++) {
      row_any = bdd_ite(0, vars[r * n + c], 1, row_any, nodes, uniq, cache, &nn);
    }
    board = bdd_ite(0, board, row_any, 0, nodes, uniq, cache, &nn);
    for (size_t c = 0; c < n; c++) {
      uint32_t nx = bdd_ite(0, vars[r * n + c], 0, 1, nodes, uniq, cache, &nn);
      for (size_t c2 = c + 1; c2 < n; c2++) {
        uint32_t ny = bdd_ite(0, vars[r * n + c2], 0, 1, nodes, uniq, cache, &nn);
        uint32_t cl = bdd_ite(0, nx, 1, ny, nodes, uniq, cache, &nn);
        board = bdd_ite(0, board, cl, 0, nodes, uniq, cache, &nn);
      }
      for (size_t pr = 0; pr < r; pr++) {
        size_t dr = r - pr;
        for (size_t pc = 0; pc < n; pc++) {
          size_t dc = c >= pc ? (c - pc) : (pc - c);
          if (pc == c || dc == dr) {
            uint32_t ny = bdd_ite(0, vars[pr * n + pc], 0, 1, nodes, uniq, cache, &nn);
            uint32_t cl = bdd_ite(0, nx, 1, ny, nodes, uniq, cache, &nn);
            board = bdd_ite(0, board, cl, 0, nodes, uniq, cache, &nn);
          }
        }
      }
    }
  }
  *out_sols = bdd_sat_count(board, nvars, nn, nodes, memo);
  *out_nn = nn;
}

int main(void) {
  BddNode *nodes = (BddNode *)calloc(MAX_NODES, sizeof(BddNode));
  int32_t *uniq = (int32_t *)calloc(UNIQ_CAP, sizeof(int32_t));
  IteEntry *cache = (IteEntry *)calloc(CACHE_CAP, sizeof(IteEntry));
  uint64_t *memo = (uint64_t *)calloc(MAX_NODES, sizeof(uint64_t));
  uint32_t *vars = (uint32_t *)calloc(100, sizeof(uint32_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t n = 6; n < 10; n++) {
    uint64_t sols = 0, nn = 0;
    solve_nqueens_bdd(n, nodes, uniq, cache, memo, vars, &sols, &nn);
    checksum = fnv_mix(fnv_mix(checksum, sols), nn);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0196_robdd_ite_apply_count checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(nodes);
  free(uniq);
  free(cache);
  free(memo);
  free(vars);
  return 0;
}
