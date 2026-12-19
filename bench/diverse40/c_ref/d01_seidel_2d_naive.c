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

static void seidel_2d_naive(double *restrict a, size_t n, size_t tsteps) {
  const double inv9 = 1.0 / 9.0;
  for (size_t t = 0; t < tsteps; t++) {
    for (size_t i = 1; i < n - 1; i++) {
      for (size_t j = 1; j < n - 1; j++) {
        size_t up = (i - 1) * n;
        size_t mid = i * n;
        size_t dn = (i + 1) * n;
        double s = a[up + j - 1] + a[up + j] + a[up + j + 1] +
                   a[mid + j - 1] + a[mid + j] + a[mid + j + 1] +
                   a[dn + j - 1] + a[dn + j] + a[dn + j + 1];
        a[mid + j] = s * inv9;
      }
    }
  }
}

int main(void) {
  const size_t n = 256;
  const size_t tsteps = 80;
  double *a = (double *)calloc(n * n, sizeof(double));
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < n; j++) {
      a[i * n + j] = (double)((int64_t)i * ((int64_t)j + 2) + 2) / 256.0;
    }
  }
  uint64_t t0 = clock_ns();
  seidel_2d_naive(a, n, tsteps);
  uint64_t t1 = clock_ns();
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n * n; i += 17) {
    uint64_t q = quantize_e4(a[i]);
    h = (h ^ q) * 0x100000001b3ULL;
  }
  printf("RESULT d01_seidel_2d_naive checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(a);
  return 0;
}
