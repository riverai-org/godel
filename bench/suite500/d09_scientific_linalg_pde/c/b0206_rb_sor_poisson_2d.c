#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NX = 160, NY = 160, NN = 25600, GS_SWEEPS = 60, SOR_SWEEPS = 320 };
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

static void init_poisson_2d(double *restrict u, double *restrict rhs, size_t nx, size_t ny) {
  double h = 1.0 / (double)(nx - 1);
  double h2 = h * h;
  for (size_t y = 0; y < ny; y++) {
    double yf = (double)y * h;
    for (size_t x = 0; x < nx; x++) {
      double xf = (double)x * h;
      size_t idx = y * nx + x;
      if (x == 0 || y == 0 || x + 1 == nx || y + 1 == ny) {
        u[idx] = 0.25 * (xf * xf + yf * yf);
        rhs[idx] = 0.0;
      } else {
        u[idx] = 0.0;
        double sx = xf * (1.0 - xf);
        double sy = yf * (1.0 - yf);
        rhs[idx] = h2 * (12.0 * sx * sy + 4.0 * (xf - 0.5) * (yf - 0.5));
      }
    }
  }
}

static void gauss_seidel_sweep(double *restrict u, const double *restrict rhs,
                               size_t nx, size_t ny) {
  for (size_t y = 1; y < ny - 1; y++) {
    size_t row = y * nx;
    for (size_t x = 1; x < nx - 1; x++) {
      size_t idx = row + x;
      u[idx] = 0.25 * (u[idx - 1] + u[idx + 1] + u[idx - nx] + u[idx + nx] + rhs[idx]);
    }
  }
}

static void rb_sor_sweep(double *restrict u, const double *restrict rhs,
                         size_t nx, size_t ny, double omega) {
  double one_m = 1.0 - omega;
  double q_omega = 0.25 * omega;
  for (size_t color = 0; color < 2; color++) {
    for (size_t y = 1; y < ny - 1; y++) {
      size_t row = y * nx;
      for (size_t x = 1 + ((y + color) & 1); x < nx - 1; x += 2) {
        size_t idx = row + x;
        double nb = u[idx - 1] + u[idx + 1] + u[idx - nx] + u[idx + nx] + rhs[idx];
        u[idx] = one_m * u[idx] + q_omega * nb;
      }
    }
  }
}

static void poisson_residual(const double *restrict u, const double *restrict rhs,
                             size_t nx, size_t ny, double *out_l2, double *out_max) {
  double s2 = 0.0, max_r = 0.0;
  for (size_t y = 1; y < ny - 1; y++) {
    size_t row = y * nx;
    for (size_t x = 1; x < nx - 1; x++) {
      size_t idx = row + x;
      double r = fabs(4.0 * u[idx] - u[idx - 1] - u[idx + 1] - u[idx - nx] - u[idx + nx] - rhs[idx]);
      s2 += r * r;
      if (r > max_r) max_r = r;
    }
  }
  *out_l2 = sqrt(s2);
  *out_max = max_r;
}

int main(void) {
  double *u = (double *)calloc(NN, sizeof(double));
  double *rhs = (double *)calloc(NN, sizeof(double));
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  init_poisson_2d(u, rhs, NX, NY);
  for (size_t s = 0; s < GS_SWEEPS; s++) gauss_seidel_sweep(u, rhs, NX, NY);
  double r_gs = 0.0, m_gs = 0.0;
  poisson_residual(u, rhs, NX, NY, &r_gs, &m_gs);
  h = fnv_u64(h, quantize_e5(r_gs));
  h = fnv_u64(h, quantize_e5(m_gs * 100.0));
  for (size_t s = 0; s < SOR_SWEEPS; s++) rb_sor_sweep(u, rhs, NX, NY, 1.88);
  double r_sor = 0.0, m_sor = 0.0;
  poisson_residual(u, rhs, NX, NY, &r_sor, &m_sor);
  h = fnv_u64(h, quantize_e5(r_sor * 100.0));
  h = fnv_u64(h, quantize_e5(m_sor * 100.0));
  for (size_t idx = 0; idx < NN; idx += 101) h = fnv_u64(h, quantize_e5(u[idx]));
  uint64_t t1 = clock_ns();
  printf("RESULT b0206_rb_sor_poisson_2d checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(u); free(rhs);
  return 0;
}
