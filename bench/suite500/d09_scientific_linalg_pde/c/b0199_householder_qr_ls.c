#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { M = 256, N = 160, MN = 40960, ROUNDS = 6 };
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

static void init_ls(double *restrict a0, double *restrict a, double *restrict b0,
                    double *restrict b, size_t m, size_t n, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t j = 0; j < n; j++) {
    size_t col = j * m;
    for (size_t i = 0; i < m; i++) {
      rng = splitmix64(rng);
      double base = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.002;
      double v = (i == j) ? (7.5 + base) : base;
      a0[col + i] = v;
      a[col + i] = v;
    }
  }
  for (size_t i = 0; i < m; i++) {
    rng = splitmix64(rng);
    double bv = ((double)(int64_t)(rng & 4095ULL) - 2048.0) * 0.002;
    b0[i] = bv;
    b[i] = bv;
  }
}

static void householder_qr(double *restrict a, double *restrict b, double *restrict v,
                           size_t m, size_t n) {
  for (size_t k = 0; k < n; k++) {
    double *colk = a + k * m;
    double norm2 = 0.0;
    for (size_t i = k; i < m; i++) norm2 += colk[i] * colk[i];
    double nrm = sqrt(norm2);
    if (nrm > 0.0) {
      double x0 = colk[k];
      double alpha = (x0 >= 0.0) ? -nrm : nrm;
      double v0 = x0 - alpha;
      v[k] = 1.0;
      double inv_v0 = (v0 != 0.0) ? (1.0 / v0) : 0.0;
      for (size_t i = k + 1; i < m; i++) v[i] = colk[i] * inv_v0;
      double vnorm2 = 0.0;
      for (size_t i = k; i < m; i++) vnorm2 += v[i] * v[i];
      double beta = (vnorm2 != 0.0) ? (2.0 / vnorm2) : 0.0;
      colk[k] = alpha;
      for (size_t i = k + 1; i < m; i++) colk[i] = 0.0;
      for (size_t j = k + 1; j < n; j++) {
        double *colj = a + j * m;
        double dot = 0.0;
        for (size_t r = k; r < m; r++) dot += v[r] * colj[r];
        double tau = beta * dot;
        for (size_t r = k; r < m; r++) colj[r] -= tau * v[r];
      }
      double bdot = 0.0;
      for (size_t r = k; r < m; r++) bdot += v[r] * b[r];
      double tb = beta * bdot;
      for (size_t r = k; r < m; r++) b[r] -= tb * v[r];
    }
  }
}

static void solve_upper(const double *restrict a, const double *restrict qt_b,
                        double *restrict x, size_t m, size_t n) {
  for (size_t ii = n; ii > 0; ii--) {
    size_t i = ii - 1;
    double s = qt_b[i];
    for (size_t j = i + 1; j < n; j++) s -= a[j * m + i] * x[j];
    x[i] = s / a[i * m + i];
  }
}

static void ls_metrics(const double *restrict a0, const double *restrict b0,
                       const double *restrict x, double *restrict r,
                       size_t m, size_t n, double *out_rnorm, double *out_gnorm) {
  for (size_t i = 0; i < m; i++) r[i] = -b0[i];
  for (size_t j = 0; j < n; j++) {
    const double *cj = a0 + j * m;
    double xj = x[j];
    for (size_t i = 0; i < m; i++) r[i] += cj[i] * xj;
  }
  double sq = 0.0;
  for (size_t i = 0; i < m; i++) sq += r[i] * r[i];
  double max_g = 0.0;
  for (size_t j = 0; j < n; j++) {
    const double *cj = a0 + j * m;
    double dot = 0.0;
    for (size_t i = 0; i < m; i++) dot += cj[i] * r[i];
    double g = fabs(dot);
    if (g > max_g) max_g = g;
  }
  *out_rnorm = sqrt(sq);
  *out_gnorm = max_g;
}

int main(void) {
  double *a0 = (double *)calloc(MN, sizeof(double));
  double *a = (double *)calloc(MN, sizeof(double));
  double *b0 = (double *)calloc(M, sizeof(double));
  double *b = (double *)calloc(M, sizeof(double));
  double *v = (double *)calloc(M, sizeof(double));
  double *x = (double *)calloc(N, sizeof(double));
  double *res_vec = (double *)calloc(M, sizeof(double));
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t rd = 0; rd < ROUNDS; rd++) {
    init_ls(a0, a, b0, b, M, N, 0x4054000000000001ULL + (uint64_t)rd * 0x9e3779b97f4a7c15ULL);
    householder_qr(a, b, v, M, N);
    solve_upper(a, b, x, M, N);
    double rnorm = 0.0, gnorm = 0.0;
    ls_metrics(a0, b0, x, res_vec, M, N, &rnorm, &gnorm);
    h = fnv_u64(h, quantize_e5(rnorm));
    h = fnv_u64(h, quantize_e5(gnorm * 1000.0));
    for (size_t j = 0; j < N; j++) h = fnv_u64(h, quantize_e5(x[j]));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0199_householder_qr_ls checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(a0); free(a); free(b0); free(b); free(v); free(x); free(res_vec);
  return 0;
}
