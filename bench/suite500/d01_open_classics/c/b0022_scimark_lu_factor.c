#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 01 (`b0022_scimark_lu_factor`): SciMark 2.0 Dense LU Factorization & Solve. */

enum {
  N = 192,
  NN = N * N,
  ROUNDS = 20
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

static inline uint64_t quantize_e5(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  const double magic_f64 = f64_of_bits(magic_bits);
  double shifted = v * 100000.0 + magic_f64;
  return f64_to_bits(shifted) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) {
  return (h ^ v) * FNV_PRIME;
}

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static void init_linear_system(double *restrict a0, double *restrict a, double *restrict b,
                               size_t round) {
  uint64_t rng = 0x4110fac700000001ULL + (uint64_t)round * 0x9e3779b97f4a7c15ULL;
  for (size_t i = 0; i < N; i++) {
    const size_t row = i * N;
    const size_t perm_col = (i * 13 + round * 7 + 5) % N;
    for (size_t j = 0; j < N; j++) {
      rng = splitmix64(rng);
      double base = ((double)(int64_t)(rng & 2047ULL) - 1024.0) * 0.0005;
      double v = (j == perm_col) ? (14.0 + base) : base;
      a0[row + j] = v;
      a[row + j] = v;
    }
    rng = splitmix64(rng);
    b[i] = ((double)(int64_t)(rng & 4095ULL) - 2048.0) * 0.002;
  }
}

static uint64_t lu_factor(double *restrict a, size_t *restrict pivot) {
  uint64_t swaps = 0;
  for (size_t j = 0; j < N; j++) {
    size_t jp = j;
    double max_val = fabs(a[j * N + j]);
    for (size_t i = j + 1; i < N; i++) {
      double ab = fabs(a[i * N + j]);
      if (ab > max_val) {
        jp = i;
        max_val = ab;
      }
    }
    pivot[j] = jp;
    if (jp != j) {
      swaps++;
      double *restrict rj = a + j * N;
      double *restrict rjp = a + jp * N;
      for (size_t k = 0; k < N; k++) {
        double tmp = rj[k];
        rj[k] = rjp[k];
        rjp[k] = tmp;
      }
    }
    const double *restrict rj = a + j * N;
    double diag = rj[j];
    if (j + 1 < N && diag != 0.0) {
      double inv_diag = 1.0 / diag;
      for (size_t ii = j + 1; ii < N; ii++) {
        a[ii * N + j] *= inv_diag;
      }
    }
    for (size_t ii = j + 1; ii < N; ii++) {
      double *restrict rii = a + ii * N;
      const double a_iij = rii[j];
      for (size_t jj = j + 1; jj < N; jj++) {
        rii[jj] -= a_iij * rj[jj];
      }
    }
  }
  return swaps;
}

static void lu_solve(const double *restrict a, const size_t *restrict pivot,
                     const double *restrict b, double *restrict x) {
  memcpy(x, b, N * sizeof(double));
  for (size_t j = 0; j < N; j++) {
    size_t jp = pivot[j];
    if (jp != j) {
      double tmp = x[j];
      x[j] = x[jp];
      x[jp] = tmp;
    }
  }
  for (size_t i = 1; i < N; i++) {
    const double *restrict row = a + i * N;
    double sum = x[i];
    for (size_t j = 0; j < i; j++) {
      sum -= row[j] * x[j];
    }
    x[i] = sum;
  }
  for (size_t step = 0; step < N; step++) {
    size_t i = N - 1 - step;
    const double *restrict row = a + i * N;
    double sum = x[i];
    for (size_t j = i + 1; j < N; j++) {
      sum -= row[j] * x[j];
    }
    x[i] = (row[i] != 0.0) ? (sum / row[i]) : 0.0;
  }
}

static double residual_linf(const double *restrict a0, const double *restrict x,
                            const double *restrict b) {
  double max_r = 0.0;
  for (size_t i = 0; i < N; i++) {
    const double *restrict row = a0 + i * N;
    double ax = 0.0;
    for (size_t j = 0; j < N; j++) {
      ax += row[j] * x[j];
    }
    double r = fabs(ax - b[i]);
    if (r > max_r) {
      max_r = r;
    }
  }
  return max_r;
}

int main(void) {
  double *a0 = (double *)calloc(NN, sizeof(double));
  double *a = (double *)calloc(NN, sizeof(double));
  double *b = (double *)calloc(N, sizeof(double));
  double *x = (double *)calloc(N, sizeof(double));
  size_t *pivot = (size_t *)calloc(N, sizeof(size_t));
  if (!a0 || !a || !b || !x || !pivot) {
    free(a0);
    free(a);
    free(b);
    free(x);
    free(pivot);
    return 1;
  }
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    init_linear_system(a0, a, b, r);
    uint64_t swaps = lu_factor(a, pivot);
    lu_solve(a, pivot, b, x);
    double res = residual_linf(a0, x, b);
    h = fnv_u64(h, swaps);
    h = fnv_u64(h, quantize_e5(res * 1000.0));
    for (size_t i = 0; i < N; i++) {
      h = fnv_u64(h, quantize_e5(x[i]));
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0022_scimark_lu_factor checksum=%llu ns=%llu\n", (unsigned long long)h,
         (unsigned long long)(t1 - t0));
  free(a0);
  free(a);
  free(b);
  free(x);
  free(pivot);
  return 0;
}
