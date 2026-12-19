#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 1024, KL = 6, KU = 6, STRIDE = 19, ROUNDS = 80 };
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
  const double magic = f64_of_bits(magic_bits);
  double sh = v * 100000.0 + magic;
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline void givens_cs(double a, double b, double *c, double *s) {
  double aa = fabs(a), ab = fabs(b);
  if (ab == 0.0) {
    *c = 1.0; *s = 0.0;
  } else if (ab > aa) {
    double t = -a / b;
    *s = 1.0 / sqrt(1.0 + t * t);
    *c = (*s) * t;
  } else {
    double t = -b / a;
    *c = 1.0 / sqrt(1.0 + t * t);
    *s = (*c) * t;
  }
}

static void init_banded(double *restrict a0, double *restrict a, double *restrict b0,
                        double *restrict b, size_t n, uint64_t seed) {
  memset(a0, 0, n * STRIDE * sizeof(double));
  memset(a, 0, n * STRIDE * sizeof(double));
  uint64_t rng = seed;
  for (size_t i = 0; i < n; i++) {
    size_t row = i * STRIDE;
    size_t j_lo = (i >= KL) ? (i - KL) : 0;
    size_t j_hi = (i + KU + 1 < n) ? (i + KU + 1) : n;
    for (size_t j = j_lo; j < j_hi; j++) {
      rng = splitmix64(rng);
      size_t off = j + KL - i;
      double base = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.0025;
      double v = (j == i) ? (9.5 + base) : base;
      a0[row + off] = v;
      a[row + off] = v;
    }
    rng = splitmix64(rng);
    double bv = ((double)(int64_t)(rng & 4095ULL) - 2048.0) * 0.002;
    b0[i] = bv;
    b[i] = bv;
  }
}

static void givens_banded_qr(double *restrict a, double *restrict b, size_t n) {
  const size_t upper_span = KL + KU;
  for (size_t k = 0; k < n; k++) {
    size_t i_end = (k + KL + 1 < n) ? (k + KL + 1) : n;
    size_t j_end = (k + upper_span + 1 < n) ? (k + upper_span + 1) : n;
    double *rk = a + k * STRIDE;
    for (size_t i = k + 1; i < i_end; i++) {
      double *ri = a + i * STRIDE;
      size_t off_ik = k + KL - i;
      double aik = ri[off_ik];
      if (aik != 0.0) {
        double c, s;
        givens_cs(rk[KL], aik, &c, &s);
        for (size_t j = k; j < j_end; j++) {
          size_t ok = j + KL - k;
          size_t oi = j + KL - i;
          double x = rk[ok], y = ri[oi];
          rk[ok] = c * x - s * y;
          ri[oi] = s * x + c * y;
        }
        double bk = b[k], bi = b[i];
        b[k] = c * bk - s * bi;
        b[i] = s * bk + c * bi;
      }
    }
  }
}

static void solve_upper_banded(const double *restrict a, const double *restrict rhs,
                               double *restrict x, size_t n) {
  const size_t upper_span = KL + KU;
  for (size_t ii = n; ii > 0; ii--) {
    size_t i = ii - 1;
    const double *ri = a + i * STRIDE;
    size_t j_end = (i + upper_span + 1 < n) ? (i + upper_span + 1) : n;
    double s = rhs[i];
    for (size_t j = i + 1; j < j_end; j++) {
      s -= ri[j + KL - i] * x[j];
    }
    x[i] = s / ri[KL];
  }
}

static double banded_residual(const double *restrict a0, const double *restrict x,
                              const double *restrict b0, size_t n) {
  double max_r = 0.0;
  for (size_t i = 0; i < n; i++) {
    const double *row = a0 + i * STRIDE;
    size_t j_lo = (i >= KL) ? (i - KL) : 0;
    size_t j_hi = (i + KU + 1 < n) ? (i + KU + 1) : n;
    double ax = 0.0;
    for (size_t j = j_lo; j < j_hi; j++) ax += row[j + KL - i] * x[j];
    double r = fabs(ax - b0[i]);
    if (r > max_r) max_r = r;
  }
  return max_r;
}

int main(void) {
  double *a0 = (double *)calloc(N * STRIDE, sizeof(double));
  double *a = (double *)calloc(N * STRIDE, sizeof(double));
  double *b0 = (double *)calloc(N, sizeof(double));
  double *b = (double *)calloc(N, sizeof(double));
  double *x = (double *)calloc(N, sizeof(double));
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t rd = 0; rd < ROUNDS; rd++) {
    init_banded(a0, a, b0, b, N, 0x4069170000000001ULL + (uint64_t)rd * 0x9e3779b97f4a7c15ULL);
    givens_banded_qr(a, b, N);
    solve_upper_banded(a, b, x, N);
    double res = banded_residual(a0, x, b0, N);
    h = fnv_u64(h, quantize_e5(res * 1000.0));
    for (size_t i = 0; i < N; i += 17) h = fnv_u64(h, quantize_e5(x[i]));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0200_givens_banded_qr checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(a0); free(a); free(b0); free(b); free(x);
  return 0;
}
