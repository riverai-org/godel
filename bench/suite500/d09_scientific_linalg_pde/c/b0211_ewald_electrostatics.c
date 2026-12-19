#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 128, ROUNDS = 8, KMAX = 5 };
static const double BOX_L = 10.0, ALPHA = 0.38;
static const double PI_VAL = 3.14159265358979323846;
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

static inline double erfc_approx(double x) {
  double t = 1.0 / (1.0 + 0.3275911 * x);
  double poly = t * (0.254829592 +
      t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  return poly * exp(-x * x);
}

static void init_ions(double *restrict x, double *restrict y, double *restrict z,
                      double *restrict q, size_t n, double box_l, size_t rd) {
  double sp = box_l / 4.0;
  for (size_t i = 0; i < n; i++) {
    size_t ix = i % 4, iy = (i / 4) % 4, iz = (i / 16) % 4, sub = i / 64;
    double sh = (sub == 0) ? 0.0 : (0.5 * sp);
    double jx = (double)((int64_t)((i * 19 + rd * 7 + 3) % 23) - 11) * 0.015;
    double jy = (double)((int64_t)((i * 31 + rd * 11 + 5) % 23) - 11) * 0.015;
    double jz = (double)((int64_t)((i * 43 + rd * 13 + 7) % 23) - 11) * 0.015;
    x[i] = (double)ix * sp + sh + jx + 0.3;
    y[i] = (double)iy * sp + sh + jy + 0.3;
    z[i] = (double)iz * sp + jz + 0.3;
    q[i] = (((ix + iy + iz + sub) & 1) == 0) ? 1.0 : -1.0;
  }
}

static double ewald_real(const double *restrict x, const double *restrict y,
                         const double *restrict z, const double *restrict q,
                         double *restrict fx, double *restrict fy, double *restrict fz,
                         size_t n, double box_l, double alpha, double rcut2) {
  double two_a_sp = 2.0 * alpha / sqrt(PI_VAL);
  double e_real = 0.0;
  for (size_t i = 0; i < n; i++) {
    double xi = x[i], yi = y[i], zi = z[i], qi = q[i];
    for (size_t j = i + 1; j < n; j++) {
      double qij = qi * q[j];
      double dx0 = xi - x[j], dy0 = yi - y[j], dz0 = zi - z[j];
      for (int iz = -1; iz <= 1; iz++) {
        double dz = dz0 + (double)iz * box_l;
        for (int iy = -1; iy <= 1; iy++) {
          double dy = dy0 + (double)iy * box_l;
          for (int ix = -1; ix <= 1; ix++) {
            double dx = dx0 + (double)ix * box_l;
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < rcut2 && r2 > 1.0e-10) {
              double r = sqrt(r2), ar = alpha * r, er = erfc_approx(ar);
              e_real += qij * er / r;
              double ffac = qij * (er / r + two_a_sp * exp(-ar * ar)) / r2;
              fx[i] += ffac * dx; fy[i] += ffac * dy; fz[i] += ffac * dz;
              fx[j] -= ffac * dx; fy[j] -= ffac * dy; fz[j] -= ffac * dz;
            }
          }
        }
      }
    }
  }
  return e_real;
}

static double ewald_recip(const double *restrict x, const double *restrict y,
                          const double *restrict z, const double *restrict q,
                          double *restrict fx, double *restrict fy, double *restrict fz,
                          double *restrict cos_kr, double *restrict sin_kr,
                          size_t n, double box_l, double alpha, int kmax) {
  double two_pi_l = 2.0 * PI_VAL / box_l;
  double vol = box_l * box_l * box_l;
  double inv_4a2 = 1.0 / (4.0 * alpha * alpha);
  int k2_lim = kmax * kmax;
  double e_recip = 0.0;
  for (int kz = -kmax; kz <= kmax; kz++) {
    for (int ky = -kmax; ky <= kmax; ky++) {
      for (int kx = -kmax; kx <= kmax; kx++) {
        int m2 = kx * kx + ky * ky + kz * kz;
        if (m2 > 0 && m2 <= k2_lim) {
          double rkx = (double)kx * two_pi_l;
          double rky = (double)ky * two_pi_l;
          double rkz = (double)kz * two_pi_l;
          double k2 = rkx * rkx + rky * rky + rkz * rkz;
          double coeff = (2.0 * PI_VAL / vol) * exp(-k2 * inv_4a2) / k2;
          double sr = 0.0, si = 0.0;
          for (size_t i = 0; i < n; i++) {
            double phase = rkx * x[i] + rky * y[i] + rkz * z[i];
            double c = cos(phase), s = sin(phase);
            cos_kr[i] = c; sin_kr[i] = s;
            sr += q[i] * c; si += q[i] * s;
          }
          e_recip += coeff * (sr * sr + si * si);
          double fcoef = 2.0 * coeff;
          for (size_t i = 0; i < n; i++) {
            double im = q[i] * (sin_kr[i] * sr - cos_kr[i] * si) * fcoef;
            fx[i] += im * rkx; fy[i] += im * rky; fz[i] += im * rkz;
          }
        }
      }
    }
  }
  return e_recip;
}

int main(void) {
  double *x = (double *)calloc(N, sizeof(double));
  double *y = (double *)calloc(N, sizeof(double));
  double *z = (double *)calloc(N, sizeof(double));
  double *q = (double *)calloc(N, sizeof(double));
  double *fx = (double *)calloc(N, sizeof(double));
  double *fy = (double *)calloc(N, sizeof(double));
  double *fz = (double *)calloc(N, sizeof(double));
  double *cos_kr = (double *)calloc(N, sizeof(double));
  double *sin_kr = (double *)calloc(N, sizeof(double));
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t rd = 0; rd < ROUNDS; rd++) {
    init_ions(x, y, z, q, N, BOX_L, rd);
    memset(fx, 0, N * sizeof(double));
    memset(fy, 0, N * sizeof(double));
    memset(fz, 0, N * sizeof(double));
    double e_real = ewald_real(x, y, z, q, fx, fy, fz, N, BOX_L, ALPHA, 36.0);
    double e_rec = ewald_recip(x, y, z, q, fx, fy, fz, cos_kr, sin_kr, N, BOX_L, ALPHA, KMAX);
    double q2 = 0.0;
    for (size_t i = 0; i < N; i++) q2 += q[i] * q[i];
    double e_tot = e_real + e_rec - (ALPHA / sqrt(PI_VAL)) * q2;
    h = fnv_u64(h, quantize_e5(e_tot));
    for (size_t i = 0; i < N; i += 9) {
      h = fnv_u64(h, quantize_e5(fx[i]));
      h = fnv_u64(h, quantize_e5(fy[i]));
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0211_ewald_electrostatics checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(x); free(y); free(z); free(q); free(fx); free(fy); free(fz);
  free(cos_kr); free(sin_kr);
  return 0;
}
