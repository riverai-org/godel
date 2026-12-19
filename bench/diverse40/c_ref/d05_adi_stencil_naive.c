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

static void adi_naive(double *restrict u, double *restrict v,
                      double *restrict p, double *restrict q,
                      size_t n, size_t tsteps) {
  const double dx = 1.0 / 256.0;
  const double dy = 1.0 / 256.0;
  const double dt = 1.0 / 25.0;
  const double b1 = 2.0;
  const double b2 = 1.0;
  const double mul1 = b1 * dt / (dx * dx);
  const double mul2 = b2 * dt / (dy * dy);
  const double a = -mul1 / 2.0;
  const double b = 1.0 + mul1;
  const double c = a;
  const double d = -mul2 / 2.0;
  const double e = 1.0 + mul2;
  const double f = d;

  for (size_t t = 0; t < tsteps; t++) {
    for (size_t i = 1; i < n - 1; i++) {
      v[0 * n + i] = 1.0;
      p[i * n + 0] = 0.0;
      q[i * n + 0] = v[0 * n + i];
      for (size_t j = 1; j < n - 1; j++) {
        double denom = a * p[i * n + j - 1] + b;
        p[i * n + j] = -c / denom;
        double rhs = -d * u[j * n + i - 1] + (1.0 + 2.0 * d) * u[j * n + i] -
                     f * u[j * n + i + 1] - a * q[i * n + j - 1];
        q[i * n + j] = rhs / denom;
      }
      v[(n - 1) * n + i] = 1.0;
      for (size_t jb = n - 2; jb >= 1; jb--) {
        v[jb * n + i] = p[i * n + jb] * v[(jb + 1) * n + i] + q[i * n + jb];
      }
    }
    for (size_t i2 = 1; i2 < n - 1; i2++) {
      u[i2 * n + 0] = 1.0;
      p[i2 * n + 0] = 0.0;
      q[i2 * n + 0] = u[i2 * n + 0];
      for (size_t j = 1; j < n - 1; j++) {
        double denom = d * p[i2 * n + j - 1] + e;
        p[i2 * n + j] = -f / denom;
        double rhs = -a * v[(i2 - 1) * n + j] + (1.0 + 2.0 * a) * v[i2 * n + j] -
                     c * v[(i2 + 1) * n + j] - d * q[i2 * n + j - 1];
        q[i2 * n + j] = rhs / denom;
      }
      u[i2 * n + n - 1] = 1.0;
      for (size_t jb = n - 2; jb >= 1; jb--) {
        u[i2 * n + jb] = p[i2 * n + jb] * u[i2 * n + jb + 1] + q[i2 * n + jb];
      }
    }
  }
}

int main(void) {
  const size_t n = 256;
  const size_t tsteps = 25;
  double *u = (double *)calloc(n * n, sizeof(double));
  double *v = (double *)calloc(n * n, sizeof(double));
  double *p = (double *)calloc(n * n, sizeof(double));
  double *q = (double *)calloc(n * n, sizeof(double));
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < n; j++) {
      u[i * n + j] = (double)((int64_t)i + 256 - (int64_t)j) / 256.0;
    }
  }
  uint64_t t0 = clock_ns();
  adi_naive(u, v, p, q, n, tsteps);
  uint64_t t1 = clock_ns();
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t idx = 0; idx < n * n; idx += 17) {
    h = (h ^ quantize_e4(u[idx])) * 0x100000001b3ULL;
  }
  printf("RESULT d05_adi_stencil_naive checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(u);
  free(v);
  free(p);
  free(q);
  return 0;
}
