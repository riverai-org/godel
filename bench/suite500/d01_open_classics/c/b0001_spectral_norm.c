#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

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

static inline int64_t quantize_1e9(double x) {
  const double MAGIC_ROUND = f64_of_bits(0x4338000000000000ULL);
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double sh = x * 1000000000.0 + MAGIC_ROUND;
  return (int64_t)(f64_to_bits(sh) - MAGIC_BITS);
}

static inline double eval_a(size_t i, size_t j) {
  size_t s = i + j;
  size_t d = ((s * (s + 1)) >> 1) + i + 1;
  return 1.0 / (double)d;
}

static void eval_a_times_u(const double *restrict u, double *restrict au, size_t n) {
  for (size_t i = 0; i < n; i++) {
    double sum = 0.0;
    for (size_t j = 0; j < n; j++) {
      sum += eval_a(i, j) * u[j];
    }
    au[i] = sum;
  }
}

static void eval_at_times_u(const double *restrict u, double *restrict atu, size_t n) {
  for (size_t i = 0; i < n; i++) {
    double sum = 0.0;
    for (size_t j = 0; j < n; j++) {
      sum += eval_a(j, i) * u[j];
    }
    atu[i] = sum;
  }
}

static void eval_ata_times_u(const double *restrict u, double *restrict atau,
                             double *restrict tmp, size_t n) {
  eval_a_times_u(u, tmp, n);
  eval_at_times_u(tmp, atau, n);
}

int main(void) {
  const size_t n = 500;
  double u[500], v[500], tmp[500];
  for (size_t i = 0; i < n; i++) {
    u[i] = 1.0;
    v[i] = 0.0;
    tmp[i] = 0.0;
  }
  uint64_t t0 = clock_ns();
  for (size_t i = 0; i < n; i++) {
    u[i] = 1.0;
    v[i] = 0.0;
  }
  for (int it = 0; it < 10; it++) {
    eval_ata_times_u(u, v, tmp, n);
    eval_ata_times_u(v, u, tmp, n);
  }
  double vbv = 0.0, vv = 0.0;
  for (size_t i = 0; i < n; i++) {
    vbv += u[i] * v[i];
    vv += v[i] * v[i];
  }
  double norm = sqrt(vbv / vv);
  uint64_t checksum = (uint64_t)quantize_1e9(norm);
  uint64_t t1 = clock_ns();
  printf("RESULT b0001_spectral_norm checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
