#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_ROWS = 524288, HT_CAP = 8192, HT_MASK = 8191 };
static const uint64_t EMPTY_KEY = 0xffffffffffffffffULL;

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

static inline size_t hash_slot(uint64_t k) {
  return (size_t)((k * 0x9e3779b97f4a7c15ULL) >> 51);
}

typedef struct {
  uint64_t key;
  int64_t sum_v;
  int64_t min_v;
  int64_t max_v;
  uint32_t cnt;
} GroupAgg;

static void run_groupby(const uint64_t *restrict keys, const int64_t *restrict vals,
                        GroupAgg *restrict table, int64_t bias,
                        uint64_t *restrict out_g, uint64_t *restrict out_a) {
  for (size_t b = 0; b < HT_CAP; b++) {
    table[b].key = EMPTY_KEY;
    table[b].cnt = 0;
  }
  for (size_t i = 0; i < N_ROWS; i++) {
    uint64_t k = keys[i];
    int64_t v = vals[i] + bias;
    size_t idx = hash_slot(k) & HT_MASK;
    for (;;) {
      uint64_t ck = table[idx].key;
      if (ck == k) {
        table[idx].sum_v = (int64_t)((uint64_t)table[idx].sum_v + (uint64_t)v);
        if (v < table[idx].min_v) table[idx].min_v = v;
        if (v > table[idx].max_v) table[idx].max_v = v;
        table[idx].cnt++;
        break;
      }
      if (ck == EMPTY_KEY) {
        table[idx] = (GroupAgg){k, v, v, v, 1};
        break;
      }
      idx = (idx + 1) & HT_MASK;
    }
  }
  uint64_t groups = 0, acc = 0;
  for (size_t b = 0; b < HT_CAP; b++) {
    if (table[b].cnt > 0) {
      groups++;
      uint64_t mix = (table[b].key * 31ULL) ^ (uint64_t)table[b].sum_v ^
                     ((uint64_t)table[b].min_v << 7) ^ ((uint64_t)table[b].max_v << 13) ^
                     (uint64_t)table[b].cnt;
      acc += mix;
    }
  }
  *out_g = groups;
  *out_a = acc;
}

int main(void) {
  uint64_t *keys = (uint64_t *)malloc(N_ROWS * sizeof(uint64_t));
  int64_t *vals = (int64_t *)malloc(N_ROWS * sizeof(int64_t));
  GroupAgg *table = (GroupAgg *)malloc(HT_CAP * sizeof(GroupAgg));

  uint64_t rng = 0x590a1b2c3d4e5f09ULL;
  for (size_t i = 0; i < N_ROWS; i++) {
    rng = splitmix64(rng);
    uint64_t raw_k = ((rng & 3ULL) == 0ULL) ? ((rng >> 2) % 64ULL) : ((rng >> 2) % 3500ULL);
    keys[i] = raw_k * 0x9e3779b9ULL;
    vals[i] = (int64_t)((rng >> 20) & 65535ULL) - 32768LL;
  }

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 8; round++) {
    int64_t bias = (int64_t)round * 19LL - 30LL;
    uint64_t grps = 0, acc = 0;
    run_groupby(keys, vals, table, bias, &grps, &acc);
    checksum = (checksum ^ grps ^ acc) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0031_hash_groupby_multi_agg checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(keys); free(vals); free(table);
  return 0;
}
