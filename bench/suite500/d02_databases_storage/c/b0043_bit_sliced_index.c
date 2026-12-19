#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_ROWS = 65536, N_WORDS = 1024, BITS = 16, N_QUERIES = 128 };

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

static inline uint64_t popcnt64(uint64_t x) {
  return (uint64_t)__builtin_popcountll(x);
}

static void bsi_build(const uint16_t *restrict vals, uint64_t *restrict planes) {
  memset(planes, 0, BITS * N_WORDS * sizeof(uint64_t));
  for (size_t w = 0; w < N_WORDS; w++) {
    const uint16_t *restrict vp = vals + w * 64;
    for (size_t b = 0; b < BITS; b++) {
      uint64_t word = 0;
      for (size_t k = 0; k < 64; k++) word |= (uint64_t)((vp[k] >> b) & 1U) << k;
      planes[b * N_WORDS + w] = word;
    }
  }
}

static void bsi_range_sum(const uint64_t *restrict planes, uint16_t lo, uint16_t hi,
                          uint64_t *restrict mask, uint64_t *restrict out_c, uint64_t *restrict out_s) {
  const uint64_t all1 = ~0ULL;
  uint64_t cnt = 0;
  for (size_t w = 0; w < N_WORDS; w++) {
    uint64_t gt_lo = 0, eq_lo = all1, lt_hi = 0, eq_hi = all1;
    for (size_t bb = BITS; bb > 0; bb--) {
      size_t b = bb - 1;
      uint64_t p = planes[b * N_WORDS + w];
      if ((lo >> b) & 1U) eq_lo &= p;
      else { gt_lo |= eq_lo & p; eq_lo &= ~p; }
      if ((hi >> b) & 1U) { lt_hi |= eq_hi & ~p; eq_hi &= p; }
      else eq_hi &= ~p;
    }
    uint64_t m = (gt_lo | eq_lo) & (lt_hi | eq_hi);
    mask[w] = m;
    cnt += popcnt64(m);
  }
  uint64_t sum = 0;
  for (size_t b = 0; b < BITS; b++) {
    const uint64_t *restrict pl = planes + b * N_WORDS;
    uint64_t bcnt = 0;
    for (size_t w = 0; w < N_WORDS; w++) bcnt += popcnt64(pl[w] & mask[w]);
    sum += bcnt << b;
  }
  *out_c = cnt;
  *out_s = sum;
}

int main(void) {
  uint16_t *vals = (uint16_t *)malloc(N_ROWS * sizeof(uint16_t));
  uint16_t q_lo[N_QUERIES], q_hi[N_QUERIES];

  uint64_t rng = 0x79b5100079b51001ULL;
  for (size_t i = 0; i < N_ROWS; i++) { rng = splitmix64(rng); vals[i] = (uint16_t)rng; }
  for (size_t q = 0; q < N_QUERIES; q++) {
    rng = splitmix64(rng);
    uint16_t a = (uint16_t)rng, b = (uint16_t)(rng >> 16);
    q_lo[q] = a < b ? a : b;
    q_hi[q] = a < b ? b : a;
  }

  uint64_t *planes = (uint64_t *)malloc(BITS * N_WORDS * sizeof(uint64_t));
  uint64_t mask[N_WORDS];

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 4; round++) {
    vals[round * 97] = (uint16_t)(vals[round * 97] + 13U);
    bsi_build(vals, planes);
    uint64_t c_acc = 0, s_acc = 0;
    for (size_t q = 0; q < N_QUERIES; q++) {
      uint64_t c = 0, s = 0;
      bsi_range_sum(planes, q_lo[q], q_hi[q], mask, &c, &s);
      c_acc += c; s_acc += s;
    }
    checksum = (checksum ^ c_acc ^ s_acc) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0043_bit_sliced_index checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(vals); free(planes);
  return 0;
}
