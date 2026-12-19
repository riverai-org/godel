#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  MROWS = 1024,
  KCOLS = 1024,
  KPACK = 512,
  GSIZE = 32,
  GPACK = 16,
  NGROUPS = 32,
  BATCH = 12,
  ROUNDS = 2
};
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline double f64_of_bits(uint64_t b) {
  double d;
  memcpy(&d, &b, sizeof(d));
  return d;
}

static inline uint64_t f64_to_bits(double d) {
  uint64_t b;
  memcpy(&b, &d, sizeof(b));
  return b;
}

static inline uint64_t quantize_e4(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  const double magic = f64_of_bits(magic_bits);
  double sh = v * 10000.0 + magic;
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline uint8_t pack_nibbles(int32_t lo, int32_t hi) {
  return (uint8_t)(((lo + 8) & 15) | (((hi + 8) & 15) << 4));
}

static void init_q4(uint8_t *restrict wpack, double *restrict wscale, double *restrict x,
                    uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < MROWS * KPACK; i++) {
    rng = splitmix64(rng);
    int32_t lo = (int32_t)(rng & 15ULL) - 8;
    int32_t hi = (int32_t)((rng >> 4) & 15ULL) - 8;
    wpack[i] = pack_nibbles(lo, hi);
  }
  for (size_t i = 0; i < MROWS * NGROUPS; i++) {
    rng = splitmix64(rng);
    wscale[i] = 0.004 + (double)(int64_t)(rng & 255ULL) * 0.0001;
  }
  for (size_t i = 0; i < BATCH * KCOLS; i++) {
    rng = splitmix64(rng);
    x[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.0025;
  }
}

static void int4_g32_matvec(const uint8_t *restrict wpack, const double *restrict wscale,
                            const double *restrict x, double *restrict y) {
  for (size_t m = 0; m < MROWS; m++) {
    const uint8_t *wp_row = wpack + m * KPACK;
    const double *ws_row = wscale + m * NGROUPS;
    double acc = 0.0;
    for (size_t g = 0; g < NGROUPS; g++) {
      const uint8_t *gp = wp_row + g * GPACK;
      const double *xg = x + g * GSIZE;
      double gsum = 0.0;
      for (size_t p = 0; p < GPACK; p += 2) {
        int32_t b0 = (int32_t)gp[p], b1 = (int32_t)gp[p + 1];
        int32_t q0 = (b0 & 15) - 8, q1 = (b0 >> 4) - 8;
        int32_t q2 = (b1 & 15) - 8, q3 = (b1 >> 4) - 8;
        size_t k = p * 2;
        gsum += (double)q0 * xg[k] + (double)q1 * xg[k + 1] +
                (double)q2 * xg[k + 2] + (double)q3 * xg[k + 3];
      }
      acc += gsum * ws_row[g];
    }
    y[m] = acc;
  }
}

int main(void) {
  uint8_t *wpack = (uint8_t *)calloc(MROWS * KPACK, sizeof(uint8_t));
  double *wscale = (double *)calloc(MROWS * NGROUPS, sizeof(double));
  double *x = (double *)calloc(BATCH * KCOLS, sizeof(double));
  double *y = (double *)calloc(BATCH * MROWS, sizeof(double));
  if (!wpack || !wscale || !x || !y) return 1;

  init_q4(wpack, wscale, x, 0x6750004000005678ULL);
  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    for (size_t b = 0; b < BATCH; b++) {
      int4_g32_matvec(wpack, wscale, x + b * KCOLS, y + b * MROWS);
    }
    double sum = 0.0, sq = 0.0;
    for (size_t i = 0; i < BATCH * MROWS; i++) {
      double v = y[i];
      sum += v;
      sq += v * v;
      if (i % 41 == 0) checksum = fnv_u64(checksum, quantize_e4(v));
    }
    checksum = fnv_u64(checksum, quantize_e4(sum));
    checksum = fnv_u64(checksum, quantize_e4(sq));
    double delta = (double)(r + 1) * 0.01;
    for (size_t b = 0; b < BATCH; b++) x[b * KCOLS + r] += delta;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0333_int4_nibble_group32_matvec checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(wpack); free(wscale); free(x); free(y);
  return 0;
}
