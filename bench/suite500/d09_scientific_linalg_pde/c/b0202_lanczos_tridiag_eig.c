#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 256, NN = 65536, M_KRYLOV = 48, ROUNDS = 10 };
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

static inline uint64_t quantize_e4(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  const double magic = f64_of_bits(magic_bits);
  double sh = v * 10000.0 + magic;
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static void init_sym_matrix(double *restrict a, size_t n, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < i; j++) {
      rng = splitmix64(rng);
      double x = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.002;
      a[i * n + j] = x; a[j * n + i] = x;
    }
    rng = splitmix64(rng);
    a[i * n + i] = 10.0 + (double)i * 0.05 + (double)(int64_t)(rng & 255ULL) * 0.002;
  }
}

static void sym_matvec(const double *restrict a, const double *restrict x,
                       double *restrict y, size_t n) {
  for (size_t i = 0; i < n; i++) {
    const double *ri = a + i * n;
    double s = 0.0;
    for (size_t j = 0; j < n; j++) s += ri[j] * x[j];
    y[i] = s;
  }
}

static double power_iteration(const double *restrict a, double *restrict v,
                              double *restrict w, size_t n, size_t iters) {
  double inv_s = 1.0 / sqrt((double)n);
  for (size_t i = 0; i < n; i++) v[i] = inv_s;
  double lam = 0.0;
  for (size_t it = 0; it < iters; it++) {
    sym_matvec(a, v, w, n);
    double d = 0.0, n2 = 0.0;
    for (size_t i = 0; i < n; i++) { d += v[i] * w[i]; n2 += w[i] * w[i]; }
    lam = d;
    double inv = 1.0 / sqrt(n2);
    for (size_t i = 0; i < n; i++) v[i] = w[i] * inv;
  }
  return lam;
}

static void lanczos_tridiag(const double *restrict a, double *restrict q,
                            double *restrict w, double *restrict alpha,
                            double *restrict beta, size_t n, size_t m) {
  double nrm0 = 0.0;
  for (size_t i = 0; i < n; i++) {
    double val = (double)((int64_t)((i * 11 + 5) % 97) - 48);
    q[i] = val;
    nrm0 += val * val;
  }
  double inv0 = 1.0 / sqrt(nrm0);
  for (size_t i = 0; i < n; i++) q[i] *= inv0;
  beta[0] = 0.0;
  for (size_t k = 0; k < m; k++) {
    double *qk = q + k * n;
    sym_matvec(a, qk, w, n);
    if (k > 0) {
      double bk = beta[k - 1];
      const double *prev = q + (k - 1) * n;
      for (size_t i = 0; i < n; i++) w[i] -= bk * prev[i];
    }
    double ak = 0.0;
    for (size_t i = 0; i < n; i++) ak += qk[i] * w[i];
    alpha[k] = ak;
    for (size_t i = 0; i < n; i++) w[i] -= ak * qk[i];
    for (size_t j = 0; j <= k; j++) {
      const double *qj = q + j * n;
      double c = 0.0;
      for (size_t i = 0; i < n; i++) c += qj[i] * w[i];
      for (size_t i = 0; i < n; i++) w[i] -= c * qj[i];
    }
    double n2 = 0.0;
    for (size_t i = 0; i < n; i++) n2 += w[i] * w[i];
    double bnext = sqrt(n2);
    beta[k] = bnext;
    if (k + 1 < m && bnext > 1.0e-12) {
      double inv_b = 1.0 / bnext;
      double *next = q + (k + 1) * n;
      for (size_t i = 0; i < n; i++) next[i] = w[i] * inv_b;
    }
  }
}

static size_t sturm_count(const double *restrict alpha, const double *restrict beta,
                          size_t m, double x) {
  size_t count = 0;
  double d = alpha[0] - x;
  if (d < 0.0) count++;
  for (size_t k = 1; k < m; k++) {
    double bk = beta[k - 1];
    double denom = (fabs(d) < 1.0e-30) ? 1.0e-30 : d;
    d = alpha[k] - x - (bk * bk) / denom;
    if (d < 0.0) count++;
  }
  return count;
}

static double tridiag_eig_k(const double *restrict alpha, const double *restrict beta,
                            size_t m, size_t k_target, double lo0, double hi0,
                            double *restrict z, double *restrict c_tmp) {
  double lo = lo0, hi = hi0;
  for (int it = 0; it < 52; it++) {
    double mid = 0.5 * (lo + hi);
    if (sturm_count(alpha, beta, m, mid) <= k_target) lo = mid;
    else hi = mid;
  }
  double shift = 0.5 * (lo + hi) + 1.0e-7;
  for (size_t i = 0; i < m; i++) z[i] = 1.0;
  double ray = shift;
  for (int it = 0; it < 4; it++) {
    double d0 = alpha[0] - shift;
    if (fabs(d0) < 1.0e-14) d0 = 1.0e-14;
    c_tmp[0] = beta[0] / d0;
    z[0] = z[0] / d0;
    for (size_t i = 1; i < m; i++) {
      double bi = beta[i - 1];
      double denom = (alpha[i] - shift) - bi * c_tmp[i - 1];
      if (fabs(denom) < 1.0e-14) denom = 1.0e-14;
      if (i + 1 < m) c_tmp[i] = beta[i] / denom;
      z[i] = (z[i] - bi * z[i - 1]) / denom;
    }
    for (size_t ii = m - 1; ii > 0; ii--) {
      size_t i = ii - 1;
      z[i] -= c_tmp[i] * z[i + 1];
    }
    double n2 = 0.0;
    for (size_t i = 0; i < m; i++) n2 += z[i] * z[i];
    double inv_n = 1.0 / sqrt(n2);
    for (size_t i = 0; i < m; i++) z[i] *= inv_n;
    double num = 0.0;
    for (size_t i = 0; i < m; i++) {
      double ti = alpha[i] * z[i];
      if (i > 0) ti += beta[i - 1] * z[i - 1];
      if (i + 1 < m) ti += beta[i] * z[i + 1];
      num += z[i] * ti;
    }
    ray = num;
  }
  return ray;
}

int main(void) {
  double *a = (double *)calloc(NN, sizeof(double));
  double *v = (double *)calloc(N, sizeof(double));
  double *w = (double *)calloc(N, sizeof(double));
  double *q = (double *)calloc(M_KRYLOV * N, sizeof(double));
  double *alpha = (double *)calloc(M_KRYLOV, sizeof(double));
  double *beta = (double *)calloc(M_KRYLOV, sizeof(double));
  double *z = (double *)calloc(M_KRYLOV, sizeof(double));
  double *c_tmp = (double *)calloc(M_KRYLOV, sizeof(double));
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t rd = 0; rd < ROUNDS; rd++) {
    init_sym_matrix(a, N, 0x4081a0c000000001ULL + (uint64_t)rd * 0x9e3779b97f4a7c15ULL);
    double lam_dom = power_iteration(a, v, w, N, 24);
    lanczos_tridiag(a, q, w, alpha, beta, N, M_KRYLOV);
    double lo = alpha[0] - fabs(beta[0]), hi = alpha[0] + fabs(beta[0]);
    for (size_t i = 0; i < M_KRYLOV; i++) {
      double rp = (i > 0) ? fabs(beta[i - 1]) : 0.0;
      double rn = (i + 1 < M_KRYLOV) ? fabs(beta[i]) : 0.0;
      double rad = rp + rn;
      if (alpha[i] - rad < lo) lo = alpha[i] - rad;
      if (alpha[i] + rad > hi) hi = alpha[i] + rad;
    }
    h = fnv_u64(h, quantize_e4(lam_dom));
    for (size_t p = 0; p < 8; p++) {
      size_t kt = p * (M_KRYLOV / 8);
      double ritz = tridiag_eig_k(alpha, beta, M_KRYLOV, kt, lo - 1.0, hi + 1.0, z, c_tmp);
      h = fnv_u64(h, quantize_e4(ritz));
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0202_lanczos_tridiag_eig checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(a); free(v); free(w); free(q); free(alpha); free(beta); free(z); free(c_tmp);
  return 0;
}
