#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 Domain 08 (`b0192_auction_bertsekas_assign`): Bertsekas epsilon-scaling Auction
   algorithm for maximum-weight linear assignment (`N = 160`) with exact optimality scaling. */

enum {
  N = 160,
  SCALE = 161,
  Q_MASK = 255,
  INSTANCES = 24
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

static int64_t gen_benefits(uint64_t seed, int64_t *restrict val) {
  uint64_t rng = seed;
  int64_t max_v = 0;
  for (size_t i = 0; i < N; i++) {
    int64_t *restrict row = val + i * N;
    for (size_t j = 0; j < N; j++) {
      rng = splitmix64(rng);
      int64_t v = (int64_t)(rng % 2000ULL) * SCALE;
      row[j] = v;
      if (v > max_v) max_v = v;
    }
  }
  return max_v;
}

static void solve_auction(const int64_t *restrict val, int64_t max_v, int64_t *restrict price,
                          int32_t *restrict row_to_col, int32_t *restrict col_to_row,
                          uint16_t *restrict queue, int64_t *restrict out_opt,
                          uint64_t *restrict out_bids, uint64_t *restrict out_ah) {
  for (size_t j = 0; j < N; j++) price[j] = 0;
  int64_t eps = max_v / 4;
  if (eps < 1) eps = 1;
  uint64_t total_bids = 0;

  for (size_t phase = 0; phase < 32; phase++) {
    for (size_t i = 0; i < N; i++) {
      row_to_col[i] = -1;
      col_to_row[i] = -1;
      queue[i] = (uint16_t)i;
    }
    size_t qh = 0, qt = N, unassigned = N;
    for (size_t bid = 0; bid < 400000 && unassigned > 0; bid++) {
      size_t i = queue[qh++ & Q_MASK];
      unassigned--;
      const int64_t *restrict row = val + i * N;
      size_t j_best = 0;
      int64_t v1 = -1000000000000LL, v2 = -1000000000000LL;
      for (size_t j = 0; j < N; j++) {
        int64_t net = row[j] - price[j];
        if (net > v1) {
          v2 = v1;
          v1 = net;
          j_best = j;
        } else if (net > v2) {
          v2 = net;
        }
      }
      price[j_best] += (v1 - v2) + eps;
      int32_t prev_owner = col_to_row[j_best];
      if (prev_owner >= 0) {
        row_to_col[prev_owner] = -1;
        queue[qt++ & Q_MASK] = (uint16_t)prev_owner;
        unassigned++;
      }
      col_to_row[j_best] = (int32_t)i;
      row_to_col[i] = (int32_t)j_best;
      total_bids++;
    }
    if (eps == 1) break;
    eps /= 5;
    if (eps < 1) eps = 1;
  }

  int64_t total_val = 0;
  uint64_t ah = FNV_OFFSET;
  for (size_t i = 0; i < N; i++) {
    total_val += val[i * N + (size_t)row_to_col[i]] / SCALE;
    ah = fnv_mix(ah, (uint64_t)row_to_col[i]);
  }
  *out_opt = total_val;
  *out_bids = total_bids;
  *out_ah = ah;
}

int main(void) {
  int64_t *val = (int64_t *)calloc(N * N, sizeof(int64_t));
  int64_t *price = (int64_t *)calloc(N, sizeof(int64_t));
  int32_t *row_to_col = (int32_t *)calloc(N, sizeof(int32_t));
  int32_t *col_to_row = (int32_t *)calloc(N, sizeof(int32_t));
  uint16_t *queue = (uint16_t *)calloc(Q_MASK + 1, sizeof(uint16_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t inst = 0; inst < INSTANCES; inst++) {
    uint64_t seed = splitmix64(0x3800abcd98765432ULL + (uint64_t)inst * 0x9e3779b97f4a7c15ULL);
    int64_t max_v = gen_benefits(seed, val);
    int64_t opt = 0;
    uint64_t bids = 0, ah = 0;
    solve_auction(val, max_v, price, row_to_col, col_to_row, queue, &opt, &bids, &ah);
    checksum = fnv_mix(fnv_mix(fnv_mix(checksum, (uint64_t)opt), bids), ah);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0192_auction_bertsekas_assign checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(val);
  free(price);
  free(row_to_col);
  free(col_to_row);
  free(queue);
  return 0;
}
