#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { GX = 96, GY = 96, N = 9216, ROUNDS = 2 };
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

static void build_convdiff(size_t gx, size_t gy, size_t *restrict row_ptr,
                           size_t *restrict col_idx, double *restrict vals,
                           double *restrict inv_diag) {
  size_t nnz = 0;
  row_ptr[0] = 0;
  for (size_t y = 0; y < gy; y++) {
    for (size_t x = 0; x < gx; x++) {
      size_t r = y * gx + x;
      double vx = 1.6 + 0.05 * (double)((x + y) % 9);
      double vy = 0.9 + 0.04 * (double)((x * 2 + y) % 7);
      double diag = 4.0 + vx + vy + 0.12;
      if (y > 0) { col_idx[nnz] = r - gx; vals[nnz++] = -1.0 - vy; }
      if (x > 0) { col_idx[nnz] = r - 1; vals[nnz++] = -1.0 - vx; }
      col_idx[nnz] = r; vals[nnz++] = diag;
      inv_diag[r] = 1.0 / diag;
      if (x + 1 < gx) { col_idx[nnz] = r + 1; vals[nnz++] = -1.0; }
      if (y + 1 < gy) { col_idx[nnz] = r + gx; vals[nnz++] = -1.0; }
      row_ptr[r + 1] = nnz;
    }
  }
}

static void csr_matvec(const size_t *restrict row_ptr, const size_t *restrict col_idx,
                       const double *restrict vals, const double *restrict x,
                       double *restrict y, size_t n) {
  for (size_t r = 0; r < n; r++) {
    size_t lo = row_ptr[r], hi = row_ptr[r + 1];
    double s = 0.0;
    for (size_t p = lo; p < hi; p++) s += vals[p] * x[col_idx[p]];
    y[r] = s;
  }
}

static double dot_vec(const double *restrict a, const double *restrict b, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

static size_t bicgstab_solve(const size_t *restrict row_ptr, const size_t *restrict col_idx,
                             const double *restrict vals, const double *restrict inv_d,
                             const double *restrict b, double *restrict x,
                             double *restrict r, double *restrict r0, double *restrict p,
                             double *restrict phat, double *restrict v, double *restrict s,
                             double *restrict shat, double *restrict t,
                             size_t n, size_t max_iter, double *out_rel) {
  for (size_t i = 0; i < n; i++) {
    x[i] = 0.0; r[i] = b[i]; r0[i] = b[i]; p[i] = 0.0; v[i] = 0.0;
  }
  double bnorm = sqrt(dot_vec(b, b, n));
  double rho = 1.0, alpha = 1.0, omega = 1.0, rel = 1.0;
  size_t iters = 0;
  while (iters < max_iter && rel > 1.0e-8) {
    double rho_new = dot_vec(r0, r, n);
    if (fabs(rho_new) < 1.0e-30) { iters = max_iter; break; }
    double beta = (rho_new / rho) * (alpha / omega);
    for (size_t i = 0; i < n; i++) {
      p[i] = r[i] + beta * (p[i] - omega * v[i]);
      phat[i] = inv_d[i] * p[i];
    }
    csr_matvec(row_ptr, col_idx, vals, phat, v, n);
    double r0v = dot_vec(r0, v, n);
    alpha = (r0v != 0.0) ? (rho_new / r0v) : 0.0;
    for (size_t i = 0; i < n; i++) s[i] = r[i] - alpha * v[i];
    double snorm = sqrt(dot_vec(s, s, n));
    if (snorm / bnorm <= 1.0e-8) {
      for (size_t i = 0; i < n; i++) x[i] += alpha * phat[i];
      rel = snorm / bnorm;
      iters++;
    } else {
      for (size_t i = 0; i < n; i++) shat[i] = inv_d[i] * s[i];
      csr_matvec(row_ptr, col_idx, vals, shat, t, n);
      double tt = dot_vec(t, t, n);
      omega = (tt != 0.0) ? (dot_vec(t, s, n) / tt) : 0.0;
      for (size_t i = 0; i < n; i++) {
        x[i] += alpha * phat[i] + omega * shat[i];
        r[i] = s[i] - omega * t[i];
      }
      rel = sqrt(dot_vec(r, r, n)) / bnorm;
      rho = rho_new;
      iters++;
    }
  }
  *out_rel = rel;
  return iters;
}

int main(void) {
  size_t *row_ptr = (size_t *)calloc(N + 1, sizeof(size_t));
  size_t *col_idx = (size_t *)calloc(N * 5, sizeof(size_t));
  double *vals = (double *)calloc(N * 5, sizeof(double));
  double *inv_d = (double *)calloc(N, sizeof(double));
  build_convdiff(GX, GY, row_ptr, col_idx, vals, inv_d);
  double *b = (double *)calloc(N, sizeof(double));
  double *x = (double *)calloc(N, sizeof(double));
  double *r = (double *)calloc(N, sizeof(double));
  double *r0 = (double *)calloc(N, sizeof(double));
  double *p = (double *)calloc(N, sizeof(double));
  double *phat = (double *)calloc(N, sizeof(double));
  double *v = (double *)calloc(N, sizeof(double));
  double *s = (double *)calloc(N, sizeof(double));
  double *shat = (double *)calloc(N, sizeof(double));
  double *t = (double *)calloc(N, sizeof(double));
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t rd = 0; rd < ROUNDS; rd++) {
    for (size_t i = 0; i < N; i++) {
      b[i] = (double)((int64_t)((i * 23 + rd * 17 + 9) % 101) - 50) * 0.02;
    }
    double rel = 0.0;
    size_t iters = bicgstab_solve(row_ptr, col_idx, vals, inv_d, b, x, r, r0, p, phat, v, s, shat, t, N, 200, &rel);
    h = fnv_u64(h, (uint64_t)iters);
    h = fnv_u64(h, quantize_e5(rel * 1000.0));
    for (size_t i = 0; i < N; i += 113) h = fnv_u64(h, quantize_e5(x[i]));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0204_bicgstab_sparse checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(row_ptr); free(col_idx); free(vals); free(inv_d);
  free(b); free(x); free(r); free(r0); free(p);
  free(phat); free(v); free(s); free(shat); free(t);
  return 0;
}
