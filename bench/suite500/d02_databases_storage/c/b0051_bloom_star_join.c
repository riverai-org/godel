#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  N_FACT = 524288, N_STORES = 2048, N_ITEMS = 8192, N_DATES = 1024,
  BF_WORDS = 256, BF_BITS_MASK = 16383, N_GROUPS = 64
};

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

static inline void bf_set(uint64_t *restrict bf, uint32_t key) {
  uint64_t h = (uint64_t)key * 0x9e3779b97f4a7c15ULL;
  size_t b1 = (size_t)(h >> 48) & BF_BITS_MASK;
  size_t b2 = (size_t)(h >> 32) & BF_BITS_MASK;
  bf[b1 >> 6] |= 1ULL << (b1 & 63);
  bf[b2 >> 6] |= 1ULL << (b2 & 63);
}

static inline bool bf_test(const uint64_t *restrict bf, uint32_t key) {
  uint64_t h = (uint64_t)key * 0x9e3779b97f4a7c15ULL;
  size_t b1 = (size_t)(h >> 48) & BF_BITS_MASK;
  size_t b2 = (size_t)(h >> 32) & BF_BITS_MASK;
  return (((bf[b1 >> 6] >> (b1 & 63)) & (bf[b2 >> 6] >> (b2 & 63))) & 1ULL) != 0ULL;
}

static void build_dim(const uint16_t *restrict raw_attr, size_t n, uint16_t mod, uint16_t rem,
                      uint64_t *restrict bf, uint8_t *restrict active, uint16_t *restrict attr) {
  memset(bf, 0, BF_WORDS * sizeof(uint64_t));
  for (size_t i = 0; i < n; i++) {
    uint16_t a = raw_attr[i];
    if ((a % mod) == rem) { active[i] = 1; attr[i] = a; bf_set(bf, (uint32_t)i); }
    else active[i] = 0;
  }
}

int main(void) {
  uint16_t *f_store = (uint16_t *)malloc(N_FACT * sizeof(uint16_t));
  uint16_t *f_item = (uint16_t *)malloc(N_FACT * sizeof(uint16_t));
  uint16_t *f_date = (uint16_t *)malloc(N_FACT * sizeof(uint16_t));
  uint64_t *f_rev = (uint64_t *)malloc(N_FACT * sizeof(uint64_t));

  uint16_t store_region[N_STORES], item_dept[N_ITEMS], date_quarter[N_DATES];
  uint64_t rng = 0x9757a1009757a101ULL;
  for (size_t i = 0; i < N_STORES; i++) { rng = splitmix64(rng); store_region[i] = (uint16_t)(rng & 31ULL); }
  for (size_t i = 0; i < N_ITEMS; i++) { rng = splitmix64(rng); item_dept[i] = (uint16_t)(rng & 63ULL); }
  for (size_t i = 0; i < N_DATES; i++) { rng = splitmix64(rng); date_quarter[i] = (uint16_t)(rng & 15ULL); }
  for (size_t i = 0; i < N_FACT; i++) {
    rng = splitmix64(rng);
    f_store[i] = (uint16_t)(rng & (N_STORES - 1));
    f_item[i] = (uint16_t)((rng >> 12) & (N_ITEMS - 1));
    f_date[i] = (uint16_t)((rng >> 26) & (N_DATES - 1));
    f_rev[i] = ((rng >> 36) & 65535ULL) + 1ULL;
  }

  uint64_t bf_s[BF_WORDS], bf_i[BF_WORDS], bf_d[BF_WORDS];
  uint8_t act_s[N_STORES], act_i[N_ITEMS], act_d[N_DATES];
  uint16_t attr_s[N_STORES], attr_i[N_ITEMS], attr_d[N_DATES];
  uint64_t group_sum[N_GROUPS];

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 6; round++) {
    build_dim(store_region, N_STORES, 5, (uint16_t)(round % 5), bf_s, act_s, attr_s);
    build_dim(item_dept, N_ITEMS, 7, (uint16_t)(round % 7), bf_i, act_i, attr_i);
    build_dim(date_quarter, N_DATES, 4, (uint16_t)(round & 3), bf_d, act_d, attr_d);
    memset(group_sum, 0, sizeof(group_sum));
    uint64_t joined = 0;
    for (size_t i = 0; i < N_FACT; i++) {
      uint16_t sk = f_store[i];
      if (!bf_test(bf_s, sk)) continue;
      uint16_t ik = f_item[i];
      if (!bf_test(bf_i, ik)) continue;
      uint16_t dk = f_date[i];
      if (!bf_test(bf_d, dk)) continue;
      if (act_s[sk] && act_i[ik] && act_d[dk]) {
        size_t g = (attr_s[sk] ^ attr_i[ik] ^ attr_d[dk]) & (N_GROUPS - 1);
        group_sum[g] += f_rev[i];
        joined++;
      }
    }
    uint64_t ghash = 0;
    for (size_t g = 0; g < N_GROUPS; g++) ghash = (ghash * 31ULL) ^ group_sum[g];
    checksum = (checksum ^ joined ^ ghash) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0051_bloom_star_join checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(f_store); free(f_item); free(f_date); free(f_rev);
  return 0;
}
