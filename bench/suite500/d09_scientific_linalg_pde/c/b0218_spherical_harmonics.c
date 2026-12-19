#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { L_MAX = 40, STRIDE = 41, N_THETA = 96, N_PHI = 192 };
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

int main(void) {
  double *a_c = (double *)calloc(STRIDE * STRIDE, sizeof(double));
  double *b_c = (double *)calloc(STRIDE * STRIDE, sizeof(double));
  double diag_c[STRIDE], sub_c[STRIDE];
  double *c_lm = (double *)calloc(STRIDE * STRIDE, sizeof(double));
  for (size_t m = 1; m < STRIDE; m++) diag_c[m] = sqrt(1.0 + 0.5 / (double)m);
  for (size_t m = 0; m < STRIDE; m++) {
    double mf = (double)m;
    sub_c[m] = sqrt(2.0 * mf + 3.0);
    for (size_t l = m + 2; l < STRIDE; l++) {
      double lf = (double)l, den = lf * lf - mf * mf;
      a_c[l * STRIDE + m] = sqrt((4.0 * lf * lf - 1.0) / den);
      b_c[l * STRIDE + m] = sqrt(((2.0 * lf + 1.0) * ((lf - 1.0) * (lf - 1.0) - mf * mf)) /
                                 ((2.0 * lf - 3.0) * den));
    }
  }
  for (size_t l = 0; l < STRIDE; l++) {
    double lf = (double)l, decay = 1.0 / (1.0 + 0.12 * lf * lf);
    for (size_t idx = 0; idx < 2 * l + 1; idx++) {
      double s = (double)((int64_t)((l * 17 + idx * 13 + 5) % 29) - 14) * 0.08;
      c_lm[l * l + idx] = s * decay;
    }
  }
  double *field = (double *)calloc(N_THETA * N_PHI, sizeof(double));
  double *plm = (double *)calloc(STRIDE * STRIDE, sizeof(double));
  double cos_m[STRIDE], sin_m[STRIDE];
  const double p00 = sqrt(1.0 / (4.0 * PI_VAL)), sqrt2 = sqrt(2.0);
  const double dtheta = PI_VAL / (double)N_THETA, dphi = (2.0 * PI_VAL) / (double)N_PHI;
  uint64_t t0 = clock_ns();
  double sphere_l2 = 0.0;
  for (size_t it = 0; it < N_THETA; it++) {
    double theta = ((double)it + 0.5) * dtheta;
    double ct = cos(theta), st = sin(theta);
    double sin_t = sqrt((1.0 - ct * ct > 0.0) ? (1.0 - ct * ct) : 0.0);
    plm[0] = p00;
    for (size_t m = 1; m < STRIDE; m++)
      plm[m * STRIDE + m] = -diag_c[m] * sin_t * plm[(m - 1) * STRIDE + m - 1];
    for (size_t m = 0; m < L_MAX; m++) {
      plm[(m + 1) * STRIDE + m] = sub_c[m] * ct * plm[m * STRIDE + m];
      for (size_t l = m + 2; l < STRIDE; l++)
        plm[l * STRIDE + m] = a_c[l * STRIDE + m] * ct * plm[(l - 1) * STRIDE + m] -
                              b_c[l * STRIDE + m] * plm[(l - 2) * STRIDE + m];
    }
    size_t row = it * N_PHI;
    for (size_t ip = 0; ip < N_PHI; ip++) {
      double phi = (double)ip * dphi, cp = cos(phi), sp = sin(phi);
      cos_m[0] = 1.0; sin_m[0] = 0.0;
      for (size_t m = 1; m < STRIDE; m++) {
        cos_m[m] = cos_m[m - 1] * cp - sin_m[m - 1] * sp;
        sin_m[m] = sin_m[m - 1] * cp + cos_m[m - 1] * sp;
      }
      double val = 0.0;
      for (size_t l = 0; l < STRIDE; l++) {
        size_t base = l * l + l;
        val += c_lm[base] * plm[l * STRIDE];
        for (size_t m = 1; m <= l; m++) {
          double p = sqrt2 * plm[l * STRIDE + m];
          val += p * (c_lm[base + m] * cos_m[m] + c_lm[base - m] * sin_m[m]);
        }
      }
      field[row + ip] = val;
      sphere_l2 += val * val * st * dtheta * dphi;
    }
  }
  double l2_spec = 0.0;
  for (size_t i = 0; i < STRIDE * STRIDE; i++) l2_spec += c_lm[i] * c_lm[i];
  uint64_t h = fnv_u64(FNV_OFFSET, quantize_e5(sphere_l2));
  h = fnv_u64(h, quantize_e5(l2_spec));
  for (size_t k = 0; k < 96; k++) h = fnv_u64(h, quantize_e5(field[k * 47]));
  uint64_t t1 = clock_ns();
  printf("RESULT b0218_spherical_harmonics checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(a_c); free(b_c); free(c_lm); free(field); free(plm);
  return 0;
}
