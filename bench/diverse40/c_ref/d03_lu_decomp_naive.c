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

static void init_matrix(double *restrict a, size_t n, int64_t shift) {
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < n; j++) {
      if (i == j) {
        a[i * n + j] = 20.0 + (double)(((int64_t)i + shift) % 7) * 0.25;
      } else {
        int64_t diff = (i > j) ? (int64_t)(i - j) : (int64_t)(j - i);
        double sgn = (((i + j) & 1U) == 0U) ? 1.0 : -1.0;
        a[i * n + j] = sgn * 0.05 / (1.0 + (double)diff);
      }
    }
  }
}

static void lu_decomp_naive(double *restrict a, size_t n) {
  for (size_t i = 0; i < n; i++) {
    size_t in_off = i * n;
    for (size_t j = 0; j < i; j++) {
      double sum = a[in_off + j];
      for (size_t k = 0; k < j; k++) {
        sum -= a[in_off + k] * a[k * n + j];
      }
      a[in_off + j] = sum / a[j * n + j];
    }
    for (size_t j2 = i; j2 < n; j2++) {
      double sum = a[in_off + j2];
      for (size_t k = 0; k < i; k++) {
        sum -= a[in_off + k] * a[k * n + j2];
      }
      a[in_off + j2] = sum;
    }
  }
}

int main(void) {
  const size_t n = 256;
  const size_t rounds = 6;
  double *a = (double *)calloc(n * n, sizeof(double));
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < rounds; r++) {
    init_matrix(a, n, (int64_t)r);
    lu_decomp_naive(a, n);
    for (size_t idx = 0; idx < n * n; idx += 19) {
      h = (h ^ quantize_e4(a[idx])) * 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d03_lu_decomp_naive checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(a);
  return 0;
}
