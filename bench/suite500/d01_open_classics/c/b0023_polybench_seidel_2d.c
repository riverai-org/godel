#define _POSIX_C_SOURCE 200809L
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 01 (`b0023_polybench_seidel_2d`): PolyBench/C 2D 9-Point Gauss-Seidel Stencil. */

enum {
  N = 256,
  HALF = N / 2,
  CELLS = N * N,
  TSTEPS = 80
};

static const double INV_9 = 1.0 / 9.0;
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

static inline uint64_t quantize_e5(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  const double magic_f64 = f64_of_bits(magic_bits);
  double shifted = v * 100000.0 + magic_f64;
  return f64_to_bits(shifted) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) {
  return (h ^ v) * FNV_PRIME;
}

static void init_seidel(double *restrict a) {
  const double inv_n = 1.0 / (double)N;
  for (size_t i = 0; i < N; i++) {
    const double fi = (double)i;
    double *restrict row = a + i * N;
    for (size_t j = 0; j < N; j++) {
      const double fj = (double)j;
      row[j] = (fi * (fj + 2.0) + 2.0) * inv_n * 0.1;
    }
  }
}

static void seidel_step(double *restrict a) {
  const size_t nm1 = N - 1;
  for (size_t i = 1; i < nm1; i++) {
    const double *restrict up = a + (i - 1) * N;
    double *restrict mid = a + i * N;
    const double *restrict dn = a + (i + 1) * N;
    for (size_t j = 1; j < nm1; j++) {
      double s = up[j - 1] + up[j] + up[j + 1] + mid[j - 1] + mid[j] + mid[j + 1] + dn[j - 1] +
                 dn[j] + dn[j + 1];
      mid[j] = s * INV_9;
    }
  }
}

typedef struct {
  double energy;
  double q0;
  double q1;
  double q2;
  double q3;
} QuadStats;

static QuadStats quadrant_stats(const double *restrict a) {
  double energy = 0.0;
  for (size_t i = 0; i < CELLS; i++) {
    double v = a[i];
    energy += v * v;
  }
  double q0 = 0.0, q1 = 0.0, q2 = 0.0, q3 = 0.0;
  for (size_t i = 0; i < HALF; i++) {
    const double *restrict top = a + i * N;
    const double *restrict bot = a + (i + HALF) * N;
    for (size_t j = 0; j < HALF; j++) {
      q0 += top[j];
      q1 += top[j + HALF];
      q2 += bot[j];
      q3 += bot[j + HALF];
    }
  }
  QuadStats qs = {energy, q0, q1, q2, q3};
  return qs;
}

static uint64_t run_seidel_2d(double *restrict a) {
  init_seidel(a);
  uint64_t h = FNV_OFFSET;
  for (size_t t = 0; t < TSTEPS; t++) {
    seidel_step(a);
    if ((t & 15U) == 15U) {
      QuadStats qs = quadrant_stats(a);
      h = fnv_u64(h, quantize_e5(qs.energy * 0.0001));
      h = fnv_u64(h, quantize_e5(qs.q0 * 0.001));
      h = fnv_u64(h, quantize_e5(qs.q1 * 0.001));
      h = fnv_u64(h, quantize_e5(qs.q2 * 0.001));
      h = fnv_u64(h, quantize_e5(qs.q3 * 0.001));
    }
  }
  QuadStats qs = quadrant_stats(a);
  h = fnv_u64(h, quantize_e5(qs.energy * 0.0001));
  h = fnv_u64(h, quantize_e5(qs.q0 * 0.001));
  h = fnv_u64(h, quantize_e5(qs.q1 * 0.001));
  h = fnv_u64(h, quantize_e5(qs.q2 * 0.001));
  h = fnv_u64(h, quantize_e5(qs.q3 * 0.001));
  for (size_t idx = 0; idx < CELLS; idx += 17) {
    h = fnv_u64(h, quantize_e5(a[idx]));
  }
  return h;
}

int main(void) {
  double *a = (double *)calloc(CELLS, sizeof(double));
  if (!a) {
    return 1;
  }
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_seidel_2d(a);
  uint64_t t1 = clock_ns();
  printf("RESULT b0023_polybench_seidel_2d checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));
  free(a);
  return 0;
}
