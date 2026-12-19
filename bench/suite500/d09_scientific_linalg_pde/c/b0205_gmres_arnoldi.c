#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { GX = 80, GY = 80, N = 6400, RESTART = 24, ROUNDS = 2 };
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

static void build_sparse(size_t gx, size_t gy, size_t *restrict row_ptr,
                         size_t *restrict col_idx, double *restrict vals,
                         double *restrict inv_diag) {
  size_t nnz = 0;
  row_ptr[0] = 0;
  for (size_t y = 0; y < gy; y++) {
    for (size_t x = 0; x < gx; x++) {
      size_t r = y * gx + x;
      double ax = 1.8 + 0.05 * (double)((x * 3 + y) % 11);
      double ay = 0.7 + 0.04 * (double)((x + y * 2) % 7);
      double diag = 4.2 + ax + ay;
      if (y > 0) { col_idx[nnz] = r - gx; vals[nnz++] = -1.0 - ay; }
      if (x > 0) { col_idx[nnz] = r - 1; vals[nnz++] = -1.0 - ax; }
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

static size_t gmres_solve(const size_t *restrict row_ptr, const size_t *restrict col_idx,
                          const double *restrict vals, const double *restrict inv_d,
                          const double *restrict b, double *restrict x,
                          double *restrict v, double *restrict w, double *restrict hmat,
                          double *restrict cs, double *restrict sn, double *restrict g,
                          double *restrict ysol, size_t n, size_t m, size_t max_restarts,
                          double *out_rel) {
  for (size_t i = 0; i < n; i++) { x[i] = 0.0; w[i] = inv_d[i] * b[i]; }
  double bnorm = sqrt(dot_vec(w, w, n));
  size_t total_steps = 0;
  double rel = 1.0;
  for (size_t cyc = 0; cyc < max_restarts && rel > 1.0e-8; cyc++) {
    csr_matvec(row_ptr, col_idx, vals, x, w, n);
    for (size_t i = 0; i < n; i++) w[i] = inv_d[i] * (b[i] - w[i]);
    double beta = sqrt(dot_vec(w, w, n));
    rel = beta / bnorm;
    if (rel <= 1.0e-8) break;
    double inv_b = 1.0 / beta;
    for (size_t i = 0; i < n; i++) v[i] = w[i] * inv_b;
    g[0] = beta;
    for (size_t i = 1; i <= m; i++) g[i] = 0.0;
    size_t k_used = 0;
    for (size_t j = 0; j < m && rel > 1.0e-8; j++) {
      csr_matvec(row_ptr, col_idx, vals, v + j * n, w, n);
      for (size_t i = 0; i < n; i++) w[i] *= inv_d[i];
      for (size_t i = 0; i <= j; i++) {
        const double *vi = v + i * n;
        double hij = dot_vec(vi, w, n);
        hmat[i * m + j] = hij;
        for (size_t r = 0; r < n; r++) w[r] -= hij * vi[r];
      }
      double hj1 = sqrt(dot_vec(w, w, n));
      hmat[(j + 1) * m + j] = hj1;
      if (hj1 > 1.0e-14) {
        double inv_h = 1.0 / hj1;
        double *vn = v + (j + 1) * n;
        for (size_t r = 0; r < n; r++) vn[r] = w[r] * inv_h;
      }
      for (size_t i = 0; i < j; i++) {
        double a = hmat[i * m + j], bb = hmat[(i + 1) * m + j];
        hmat[i * m + j] = cs[i] * a + sn[i] * bb;
        hmat[(i + 1) * m + j] = -sn[i] * a + cs[i] * bb;
      }
      double hjj = hmat[j * m + j];
      double r_hyp = sqrt(hjj * hjj + hj1 * hj1);
      double cj = hjj / r_hyp, sj = hj1 / r_hyp;
      cs[j] = cj; sn[j] = sj;
      hmat[j * m + j] = r_hyp;
      hmat[(j + 1) * m + j] = 0.0;
      double gj = g[j];
      g[j] = cj * gj;
      g[j + 1] = -sj * gj;
      rel = fabs(g[j + 1]) / bnorm;
      k_used = j + 1;
      total_steps++;
    }
    for (size_t ii = k_used; ii > 0; ii--) {
      size_t i = ii - 1;
      double s = g[i];
      for (size_t col = i + 1; col < k_used; col++) s -= hmat[i * m + col] * ysol[col];
      ysol[i] = s / hmat[i * m + i];
    }
    for (size_t k = 0; k < k_used; k++) {
      double yk = ysol[k];
      const double *vk = v + k * n;
      for (size_t r = 0; r < n; r++) x[r] += yk * vk[r];
    }
  }
  *out_rel = rel;
  return total_steps;
}

int main(void) {
  size_t *row_ptr = (size_t *)calloc(N + 1, sizeof(size_t));
  size_t *col_idx = (size_t *)calloc(N * 5, sizeof(size_t));
  double *vals = (double *)calloc(N * 5, sizeof(double));
  double *inv_d = (double *)calloc(N, sizeof(double));
  build_sparse(GX, GY, row_ptr, col_idx, vals, inv_d);
  double *b = (double *)calloc(N, sizeof(double));
  double *x = (double *)calloc(N, sizeof(double));
  double *v = (double *)calloc((RESTART + 1) * N, sizeof(double));
  double *w = (double *)calloc(N, sizeof(double));
  double *hmat = (double *)calloc((RESTART + 1) * RESTART, sizeof(double));
  double *cs = (double *)calloc(RESTART, sizeof(double));
  double *sn = (double *)calloc(RESTART, sizeof(double));
  double *g = (double *)calloc(RESTART + 1, sizeof(double));
  double *ysol = (double *)calloc(RESTART, sizeof(double));
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t rd = 0; rd < ROUNDS; rd++) {
    for (size_t i = 0; i < N; i++) {
      b[i] = (double)((int64_t)((i * 19 + rd * 23 + 7) % 97) - 48) * 0.02;
    }
    double rel = 0.0;
    size_t steps = gmres_solve(row_ptr, col_idx, vals, inv_d, b, x, v, w, hmat, cs, sn, g, ysol, N, RESTART, 12, &rel);
    h = fnv_u64(h, (uint64_t)steps);
    h = fnv_u64(h, quantize_e5(rel * 1000.0));
    for (size_t i = 0; i < N; i += 97) h = fnv_u64(h, quantize_e5(x[i]));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0205_gmres_arnoldi checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(row_ptr); free(col_idx); free(vals); free(inv_d);
  free(b); free(x); free(v); free(w); free(hmat);
  free(cs); free(sn); free(g); free(ysol);
  return 0;
}
