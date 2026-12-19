#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { G = 48, NN = 2304, KRYLOV_M = 20, ROUNDS = 3 };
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
  double sh = v * 100000.0 + f64_of_bits(magic_bits);
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static double dot_vec(const double *restrict a, const double *restrict b, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

static void bratu_residual(const double *restrict u, double *restrict f, size_t g, double lam) {
  memset(f, 0, g * g * sizeof(double));
  double h = 1.0 / (double)(g - 1), inv_h2 = 1.0 / (h * h);
  for (size_t y = 1; y < g - 1; y++) {
    size_t row = y * g;
    for (size_t x = 1; x < g - 1; x++) {
      size_t i = row + x;
      double lap = (4.0 * u[i] - u[i - 1] - u[i + 1] - u[i - g] - u[i + g]) * inv_h2;
      f[i] = lap - lam * exp(u[i]);
    }
  }
}

static void jfnk_matvec(const double *restrict u, const double *restrict fu,
                        const double *restrict v, double *restrict up,
                        double *restrict fp, double *restrict out,
                        size_t g, double lam, double inv_d) {
  size_t nn = g * g;
  const double eps = 1.0e-7, inv_eps = 1.0e7;
  for (size_t i = 0; i < nn; i++) up[i] = u[i] + eps * v[i];
  bratu_residual(up, fp, g, lam);
  for (size_t i = 0; i < nn; i++) out[i] = inv_d * (fp[i] - fu[i]) * inv_eps;
}

static void gmres_step(const double *restrict u, const double *restrict fu,
                       double *restrict up, double *restrict fp, double *restrict du,
                       double *restrict v, double *restrict w, double *restrict hmat,
                       double *restrict cs, double *restrict sn, double *restrict grhs,
                       double *restrict ysol, size_t g, size_t m, double lam, double inv_d) {
  size_t nn = g * g;
  for (size_t i = 0; i < nn; i++) { du[i] = 0.0; w[i] = -inv_d * fu[i]; }
  double beta = sqrt(dot_vec(w, w, nn));
  if (beta <= 1.0e-12) return;
  double inv_b = 1.0 / beta;
  for (size_t i = 0; i < nn; i++) v[i] = w[i] * inv_b;
  grhs[0] = beta;
  for (size_t i = 1; i <= m; i++) grhs[i] = 0.0;
  size_t k_used = 0;
  for (size_t j = 0; j < m; j++) {
    if (fabs(grhs[j]) > 1.0e-4 * beta) {
      jfnk_matvec(u, fu, v + j * nn, up, fp, w, g, lam, inv_d);
      for (size_t i = 0; i <= j; i++) {
        const double *vi = v + i * nn;
        double hij = dot_vec(vi, w, nn);
        hmat[i * m + j] = hij;
        for (size_t r = 0; r < nn; r++) w[r] -= hij * vi[r];
      }
      double hj1 = sqrt(dot_vec(w, w, nn));
      hmat[(j + 1) * m + j] = hj1;
      if (hj1 > 1.0e-14) {
        double inv_h = 1.0 / hj1;
        double *vn = v + (j + 1) * nn;
        for (size_t r = 0; r < nn; r++) vn[r] = w[r] * inv_h;
      }
      for (size_t i = 0; i < j; i++) {
        double a = hmat[i * m + j], b = hmat[(i + 1) * m + j];
        hmat[i * m + j] = cs[i] * a + sn[i] * b;
        hmat[(i + 1) * m + j] = -sn[i] * a + cs[i] * b;
      }
      double hjj = hmat[j * m + j], hyp = sqrt(hjj * hjj + hj1 * hj1);
      double cj = hjj / hyp, sj = hj1 / hyp;
      cs[j] = cj; sn[j] = sj;
      hmat[j * m + j] = hyp; hmat[(j + 1) * m + j] = 0.0;
      double gj = grhs[j];
      grhs[j] = cj * gj; grhs[j + 1] = -sj * gj;
      k_used = j + 1;
    }
  }
  for (size_t rev = 0; rev < k_used; rev++) {
    size_t i = k_used - 1 - rev;
    double s = grhs[i];
    for (size_t col = i + 1; col < k_used; col++) s -= hmat[i * m + col] * ysol[col];
    ysol[i] = s / hmat[i * m + i];
  }
  for (size_t k = 0; k < k_used; k++) {
    double yk = ysol[k];
    const double *vk = v + k * nn;
    for (size_t r = 0; r < nn; r++) du[r] += yk * vk[r];
  }
}

int main(void) {
  double *u = (double *)calloc(NN, sizeof(double));
  double *fu = (double *)calloc(NN, sizeof(double));
  double *up = (double *)calloc(NN, sizeof(double));
  double *fp = (double *)calloc(NN, sizeof(double));
  double *du = (double *)calloc(NN, sizeof(double));
  double *v = (double *)calloc((KRYLOV_M + 1) * NN, sizeof(double));
  double *w = (double *)calloc(NN, sizeof(double));
  double *hmat = (double *)calloc((KRYLOV_M + 1) * KRYLOV_M, sizeof(double));
  double cs[KRYLOV_M], sn[KRYLOV_M], grhs[KRYLOV_M + 1], ysol[KRYLOV_M];
  double hh = 1.0 / (double)(G - 1), inv_d = (hh * hh) / 4.0;
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t rd = 0; rd < ROUNDS; rd++) {
    double lam = 1.2 + 0.65 * (double)rd;
    memset(u, 0, NN * sizeof(double));
    for (int it = 0; it < 6; it++) {
      bratu_residual(u, fu, G, lam);
      gmres_step(u, fu, up, fp, du, v, w, hmat, cs, sn, grhs, ysol, G, KRYLOV_M, lam, inv_d);
      for (size_t i = 0; i < NN; i++) u[i] += du[i];
    }
    bratu_residual(u, fu, G, lam);
    double res = sqrt(dot_vec(fu, fu, NN));
    double u_mid = u[(G / 2) * G + (G / 2)];
    double u_l2 = sqrt(dot_vec(u, u, NN));
    h = fnv_u64(h, quantize_e5(res));
    h = fnv_u64(h, quantize_e5(u_mid));
    h = fnv_u64(h, quantize_e5(u_l2));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0217_newton_krylov_bratu checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(u); free(fu); free(up); free(fp); free(du); free(v); free(w); free(hmat);
  return 0;
}
