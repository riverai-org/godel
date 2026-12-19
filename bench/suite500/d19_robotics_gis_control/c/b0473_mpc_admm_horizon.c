#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { HOR = 20, NX = 4, H2 = 400 };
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

static inline int64_t round_nearest_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = x + f64_of_bits(mb);
  return (int64_t)(f64_to_bits(sh) - mb);
}

static inline uint64_t quantize(double v, double scale) {
  return (uint64_t)round_nearest_i64(v * scale);
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }
static inline double fclamp(double x, double lo, double hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

static void cholesky_factor(double *restrict l, size_t n) {
  for (size_t i = 0; i < n; i++) {
    size_t ri = i * n;
    for (size_t j = 0; j < i; j++) {
      size_t rj = j * n;
      double dot = 0.0;
      for (size_t k = 0; k < j; k++) dot += l[ri + k] * l[rj + k];
      l[ri + j] = (l[ri + j] - dot) / l[rj + j];
    }
    double dsum = 0.0;
    for (size_t k = 0; k < i; k++) dsum += l[ri + k] * l[ri + k];
    double rem = l[ri + i] - dsum;
    l[ri + i] = rem > 1.0e-12 ? sqrt(rem) : 1.0e-6;
  }
}

static inline void cholesky_backsolve(const double *restrict l, const double *restrict rhs,
                                      double *restrict y, double *restrict x, size_t n) {
  for (size_t i = 0; i < n; i++) {
    size_t ri = i * n;
    double s = 0.0;
    for (size_t k = 0; k < i; k++) s += l[ri + k] * y[k];
    y[i] = (rhs[i] - s) / l[ri + i];
  }
  for (size_t step = 0; step < n; step++) {
    size_t i = n - 1 - step;
    double s = y[i];
    for (size_t k = i + 1; k < n; k++) s -= l[k * n + i] * x[k];
    x[i] = s / l[i * n + i];
  }
}

static void build_condensed_mpc(const double *restrict a, const double *restrict b,
                                const double *restrict q_diag, double r_w, double rho,
                                double *restrict sx, double *restrict su, double *restrict h_chol,
                                double *restrict g_mat) {
  memset(sx, 0, HOR * NX * NX * sizeof(double));
  memset(su, 0, HOR * NX * HOR * sizeof(double));
  double ap[16] = {1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                   0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0};
  double ap_next[16], ab_cols[HOR * NX];
  for (size_t k = 0; k < HOR; k++) {
    for (size_t r = 0; r < NX; r++) {
      double s = 0.0;
      for (size_t c = 0; c < NX; c++) s += ap[r * NX + c] * b[c];
      ab_cols[k * NX + r] = s;
    }
    for (size_t r = 0; r < NX; r++)
      for (size_t c = 0; c < NX; c++) {
        double s = 0.0;
        for (size_t m = 0; m < NX; m++) s += a[r * NX + m] * ap[m * NX + c];
        ap_next[r * NX + c] = s;
      }
    memcpy(ap, ap_next, sizeof(ap));
    memcpy(sx + k * 16, ap, sizeof(ap));
    for (size_t j = 0; j <= k; j++) {
      size_t lag = k - j;
      for (size_t r = 0; r < NX; r++) su[(k * NX + r) * HOR + j] = ab_cols[lag * NX + r];
    }
  }
  for (size_t i = 0; i < HOR; i++) {
    for (size_t j = 0; j < HOR; j++) {
      double s = (i == j) ? r_w + rho : 0.0;
      for (size_t k = 0; k < HOR; k++)
        for (size_t r = 0; r < NX; r++) {
          size_t row = k * NX + r;
          s += su[row * HOR + i] * q_diag[r] * su[row * HOR + j];
        }
      h_chol[i * HOR + j] = s;
    }
    for (size_t c = 0; c < NX; c++) {
      double s = 0.0;
      for (size_t k = 0; k < HOR; k++)
        for (size_t r = 0; r < NX; r++) {
          size_t row = k * NX + r;
          s += su[row * HOR + i] * q_diag[r] * sx[k * 16 + r * NX + c];
        }
      g_mat[i * NX + c] = s;
    }
  }
  cholesky_factor(h_chol, HOR);
}

static double admm_solve_step(const double *restrict h_chol, const double *restrict q_vec,
                              double rho, double u_max, double *restrict u, double *restrict z,
                              double *restrict w, double *restrict rhs, double *restrict tmp,
                              size_t iters) {
  for (size_t it = 0; it < iters; it++) {
    for (size_t i = 0; i < HOR; i++) rhs[i] = rho * (z[i] - w[i]) - q_vec[i];
    cholesky_backsolve(h_chol, rhs, tmp, u, HOR);
    for (size_t i = 0; i < HOR; i++) {
      double zi = fclamp(u[i] + w[i], -u_max, u_max);
      w[i] += u[i] - zi;
      z[i] = zi;
    }
  }
  return z[0];
}

static uint64_t run_mpc_bench(size_t episodes, size_t sim_steps) {
  const double dt = 0.05, rho = 1.5;
  double a[16] = {1.0, dt, 0.0, 0.0, -0.5 * dt, 1.0 - 0.1 * dt, 0.5 * dt, 0.0,
                  0.0, 0.0, 1.0, dt, 0.5 * dt, 0.0, -0.5 * dt, 1.0 - 0.1 * dt};
  double b[4] = {0.0, dt, 0.0, 0.0};
  double q_diag[4] = {10.0, 1.0, 18.0, 2.0};
  double sx[HOR * NX * NX], su[HOR * NX * HOR], h_chol[H2], g_mat[HOR * NX];
  build_condensed_mpc(a, b, q_diag, 0.25, rho, sx, su, h_chol, g_mat);
  double q_vec[HOR], u[HOR], z[HOR], w[HOR], rhs[HOR], tmp[HOR], x[NX], xn[NX];
  uint64_t h = FNV_OFFSET;
  for (size_t ep = 0; ep < episodes; ep++) {
    double fep = (double)(int64_t)ep;
    x[0] = 2.5 * sin(fep * 0.7 + 0.3); x[1] = 0.4;
    x[2] = -2.2 + 0.3 * sin(fep); x[3] = -0.3;
    memset(u, 0, sizeof(u)); memset(z, 0, sizeof(z)); memset(w, 0, sizeof(w));
    double u_energy = 0.0;
    for (size_t s = 0; s < sim_steps; s++) {
      for (size_t i = 0; i < HOR; i++) {
        double acc = 0.0;
        for (size_t c = 0; c < NX; c++) acc += g_mat[i * NX + c] * x[c];
        q_vec[i] = acc;
      }
      double u0 = admm_solve_step(h_chol, q_vec, rho, 3.0, u, z, w, rhs, tmp, 28);
      u_energy += u0 * u0;
      for (size_t r = 0; r < NX; r++) {
        double acc = b[r] * u0;
        for (size_t c = 0; c < NX; c++) acc += a[r * NX + c] * x[c];
        xn[r] = acc;
      }
      memcpy(x, xn, sizeof(x));
    }
    h = fnv_u64(h, quantize(x[2], 1000.0) ^ quantize(u_energy, 100.0));
  }
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_mpc_bench(16, 90);
  uint64_t t1 = clock_ns();
  printf("RESULT b0473_mpc_admm_horizon checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
