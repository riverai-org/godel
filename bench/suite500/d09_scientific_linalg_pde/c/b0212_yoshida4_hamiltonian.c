#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_TRAJ = 512, STEPS = 800 };
static const double Y_C1 = 0.6756035959798288;
static const double Y_C2 = -0.1756035959798288;
static const double Y_D1 = 1.3512071919596576;
static const double Y_D2 = -1.7024143839193153;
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

static inline double hh_energy(double x, double y, double px, double py) {
  return 0.5 * (px * px + py * py + x * x + y * y) + x * x * y - (1.0 / 3.0) * y * y * y;
}

static void yoshida4_henon_heiles(double *restrict x, double *restrict y,
                                  double *restrict px, double *restrict py,
                                  size_t n, size_t steps, double dt) {
  double c1 = Y_C1 * dt, c2 = Y_C2 * dt, d1 = Y_D1 * dt, d2 = Y_D2 * dt;
  for (size_t i = 0; i < n; i++) {
    double xi = x[i], yi = y[i], pxi = px[i], pyi = py[i];
    for (size_t s = 0; s < steps; s++) {
      xi += c1 * pxi; yi += c1 * pyi;
      pxi -= d1 * (xi + 2.0 * xi * yi); pyi -= d1 * (yi + xi * xi - yi * yi);
      xi += c2 * pxi; yi += c2 * pyi;
      pxi -= d2 * (xi + 2.0 * xi * yi); pyi -= d2 * (yi + xi * xi - yi * yi);
      xi += c2 * pxi; yi += c2 * pyi;
      pxi -= d1 * (xi + 2.0 * xi * yi); pyi -= d1 * (yi + xi * xi - yi * yi);
      xi += c1 * pxi; yi += c1 * pyi;
    }
    x[i] = xi; y[i] = yi; px[i] = pxi; py[i] = pyi;
  }
}

static void yoshida4_kepler(double *restrict x, double *restrict y,
                            double *restrict px, double *restrict py,
                            size_t n, size_t steps, double dt) {
  double c1 = Y_C1 * dt, c2 = Y_C2 * dt, d1 = Y_D1 * dt, d2 = Y_D2 * dt;
  for (size_t i = 0; i < n; i++) {
    double xi = x[i], yi = y[i], pxi = px[i], pyi = py[i];
    for (size_t s = 0; s < steps; s++) {
      xi += c1 * pxi; yi += c1 * pyi;
      double r1 = xi * xi + yi * yi, f1 = d1 / (r1 * sqrt(r1));
      pxi -= f1 * xi; pyi -= f1 * yi;
      xi += c2 * pxi; yi += c2 * pyi;
      double r2 = xi * xi + yi * yi, f2 = d2 / (r2 * sqrt(r2));
      pxi -= f2 * xi; pyi -= f2 * yi;
      xi += c2 * pxi; yi += c2 * pyi;
      double r3 = xi * xi + yi * yi, f3 = d1 / (r3 * sqrt(r3));
      pxi -= f3 * xi; pyi -= f3 * yi;
      xi += c1 * pxi; yi += c1 * pyi;
    }
    x[i] = xi; y[i] = yi; px[i] = pxi; py[i] = pyi;
  }
}

int main(void) {
  double *x = (double *)calloc(N_TRAJ, sizeof(double));
  double *y = (double *)calloc(N_TRAJ, sizeof(double));
  double *px = (double *)calloc(N_TRAJ, sizeof(double));
  double *py = (double *)calloc(N_TRAJ, sizeof(double));
  double *kx = (double *)calloc(N_TRAJ, sizeof(double));
  double *ky = (double *)calloc(N_TRAJ, sizeof(double));
  double *kpx = (double *)calloc(N_TRAJ, sizeof(double));
  double *kpy = (double *)calloc(N_TRAJ, sizeof(double));
  double *e0 = (double *)calloc(N_TRAJ, sizeof(double));
  uint64_t t0 = clock_ns();
  for (size_t i = 0; i < N_TRAJ; i++) {
    double f = (double)i / (double)N_TRAJ;
    x[i] = 0.05 + 0.22 * f; y[i] = -0.10 + 0.20 * f;
    px[i] = 0.12 - 0.15 * f; py[i] = 0.18 + 0.05 * f;
    e0[i] = hh_energy(x[i], y[i], px[i], py[i]);
    double ecc = 0.25 + 0.45 * f;
    kx[i] = 1.0 - ecc; ky[i] = 0.0; kpx[i] = 0.0;
    kpy[i] = sqrt((1.0 + ecc) / (1.0 - ecc));
  }
  yoshida4_henon_heiles(x, y, px, py, N_TRAJ, STEPS, 0.025);
  yoshida4_kepler(kx, ky, kpx, kpy, N_TRAJ, STEPS, 0.015);
  double max_drift = 0.0;
  uint64_t h = FNV_OFFSET;
  for (size_t i = 0; i < N_TRAJ; i++) {
    double dr = fabs(hh_energy(x[i], y[i], px[i], py[i]) - e0[i]);
    if (dr > max_drift) max_drift = dr;
    if (i % 7 == 0) {
      h = fnv_u64(h, quantize_e5(x[i]));
      h = fnv_u64(h, quantize_e5(y[i]));
      h = fnv_u64(h, quantize_e5(kx[i]));
      h = fnv_u64(h, quantize_e5(ky[i]));
    }
  }
  h = fnv_u64(h, quantize_e5(max_drift * 100000.0));
  uint64_t t1 = clock_ns();
  printf("RESULT b0212_yoshida4_hamiltonian checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(x); free(y); free(px); free(py);
  free(kx); free(ky); free(kpx); free(kpy); free(e0);
  return 0;
}
