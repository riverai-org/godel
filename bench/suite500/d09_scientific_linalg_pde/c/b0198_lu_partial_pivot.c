#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 224, NN = 50176, NRHS = 4, ROUNDS = 10 };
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

static void init_system(double *restrict a0, double *restrict a, double *restrict b,
                        size_t n, size_t nrhs, size_t round) {
  uint64_t rng = 0x40410fac00000001ULL + (uint64_t)round * 0x9e3779b97f4a7c15ULL;
  for (size_t i = 0; i < n; i++) {
    size_t row = i * n;
    size_t pcol = (i * 17 + round * 11 + 3) % n;
    for (size_t j = 0; j < n; j++) {
      rng = splitmix64(rng);
      double base = ((double)(int64_t)(rng & 2047ULL) - 1024.0) * 0.00045;
      double v = (j == pcol) ? (16.0 + base) : base;
      a0[row + j] = v;
      a[row + j] = v;
    }
  }
  for (size_t k = 0; k < nrhs; k++) {
    for (size_t i = 0; i < n; i++) {
      rng = splitmix64(rng);
      b[k * n + i] = ((double)(int64_t)(rng & 4095ULL) - 2048.0) * 0.002;
    }
  }
}

static uint64_t lu_factor(double *restrict a, size_t *restrict piv, size_t n) {
  uint64_t swaps = 0;
  for (size_t k = 0; k < n; k++) {
    size_t pk = k;
    double max_v = fabs(a[k * n + k]);
    for (size_t i = k + 1; i < n; i++) {
      double ab = fabs(a[i * n + k]);
      if (ab > max_v) { max_v = ab; pk = i; }
    }
    piv[k] = pk;
    if (pk != k) {
      swaps++;
      double *rk = a + k * n;
      double *rpk = a + pk * n;
      for (size_t j = 0; j < n; j++) {
        double t = rk[j]; rk[j] = rpk[j]; rpk[j] = t;
      }
    }
    double *rk = a + k * n;
    double inv_diag = (rk[k] != 0.0) ? (1.0 / rk[k]) : 0.0;
    for (size_t i = k + 1; i < n; i++) {
      double *ri = a + i * n;
      double mult = ri[k] * inv_diag;
      ri[k] = mult;
      for (size_t j = k + 1; j < n; j++) {
        ri[j] -= mult * rk[j];
      }
    }
  }
  return swaps;
}

static void lu_solve_vec(const double *restrict a, const size_t *restrict piv,
                         const double *restrict b, double *restrict x, size_t n) {
  for (size_t i = 0; i < n; i++) x[i] = b[i];
  for (size_t k = 0; k < n; k++) {
    size_t pk = piv[k];
    if (pk != k) { double t = x[k]; x[k] = x[pk]; x[pk] = t; }
  }
  for (size_t i = 0; i < n; i++) {
    const double *ri = a + i * n;
    double s = 0.0;
    for (size_t j = 0; j < i; j++) s += ri[j] * x[j];
    x[i] -= s;
  }
  for (size_t ii = n; ii > 0; ii--) {
    size_t i = ii - 1;
    const double *ri = a + i * n;
    double s = x[i];
    for (size_t j = i + 1; j < n; j++) s -= ri[j] * x[j];
    x[i] = s / ri[i];
  }
}

static double residual_inf_vec(const double *restrict a0, const double *restrict x,
                               const double *restrict b, size_t n) {
  double max_r = 0.0;
  for (size_t i = 0; i < n; i++) {
    const double *ri = a0 + i * n;
    double ax = 0.0;
    for (size_t j = 0; j < n; j++) ax += ri[j] * x[j];
    double r = fabs(ax - b[i]);
    if (r > max_r) max_r = r;
  }
  return max_r;
}

int main(void) {
  double *a0 = (double *)calloc(NN, sizeof(double));
  double *a = (double *)calloc(NN, sizeof(double));
  double *b = (double *)calloc(N * NRHS, sizeof(double));
  double *x = (double *)calloc(N, sizeof(double));
  size_t *piv = (size_t *)calloc(N, sizeof(size_t));
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    init_system(a0, a, b, N, NRHS, r);
    uint64_t swaps = lu_factor(a, piv, N);
    h = fnv_u64(h, swaps);
    for (size_t k = 0; k < NRHS; k++) {
      const double *bk = b + k * N;
      lu_solve_vec(a, piv, bk, x, N);
      double res = residual_inf_vec(a0, x, bk, N);
      h = fnv_u64(h, quantize_e5(res * 1000.0));
      for (size_t i = 0; i < N; i++) h = fnv_u64(h, quantize_e5(x[i]));
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0198_lu_partial_pivot checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(a0); free(a); free(b); free(x); free(piv);
  return 0;
}
