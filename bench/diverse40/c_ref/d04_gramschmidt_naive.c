#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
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

static inline uint64_t quantize_e4(double v) {
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  const double MAGIC_F64 = f64_of_bits(MAGIC_BITS);
  double shifted = v * 10000.0 + MAGIC_F64;
  return f64_to_bits(shifted) - MAGIC_BITS;
}

static void init_a(double *restrict a, size_t m, size_t n, int64_t seed_shift) {
  for (size_t i = 0; i < m; i++) {
    for (size_t j = 0; j < n; j++) {
      double base = (double)(((int64_t)i * 3 + (int64_t)j * 5 + seed_shift) % 19 - 9) * 0.05;
      double diag = (i == j) ? 4.0 : 0.0;
      a[i * n + j] = base + diag;
    }
  }
}

static void gramschmidt_naive(double *restrict a, double *restrict r,
                              double *restrict q, size_t m, size_t n) {
  for (size_t k = 0; k < n; k++) {
    double nrm = 0.0;
    for (size_t i = 0; i < m; i++) {
      double v = a[i * n + k];
      nrm += v * v;
    }
    double rk = sqrt(nrm);
    r[k * n + k] = rk;
    double inv_rk = (rk > 0.0) ? (1.0 / rk) : 0.0;
    for (size_t i = 0; i < m; i++) {
      q[i * n + k] = a[i * n + k] * inv_rk;
    }
    for (size_t j = k + 1; j < n; j++) {
      double dot = 0.0;
      for (size_t i = 0; i < m; i++) {
        dot += q[i * n + k] * a[i * n + j];
      }
      r[k * n + j] = dot;
      for (size_t i = 0; i < m; i++) {
        a[i * n + j] -= q[i * n + k] * dot;
      }
    }
  }
}

int main(void) {
  const size_t m = 256;
  const size_t n = 192;
  const size_t rounds = 2;
  double *a = (double *)calloc(m * n, sizeof(double));
  double *r = (double *)calloc(n * n, sizeof(double));
  double *q = (double *)calloc(m * n, sizeof(double));
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t round = 0; round < rounds; round++) {
    init_a(a, m, n, (int64_t)round);
    gramschmidt_naive(a, r, q, m, n);
    for (size_t idx = 0; idx < n * n; idx += 13) {
      h = (h ^ quantize_e4(r[idx])) * 0x100000001b3ULL;
    }
    for (size_t qidx = 0; qidx < m * n; qidx += 29) {
      h = (h ^ quantize_e4(q[qidx])) * 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d04_gramschmidt_naive checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(a);
  free(r);
  free(q);
  return 0;
}
