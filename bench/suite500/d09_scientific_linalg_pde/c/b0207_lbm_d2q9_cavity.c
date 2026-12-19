#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 80, NN = 6400, STEPS = 120 };
static const double OMEGA = 1.65;
static const double U_LID = 0.08;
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

static void init_lbm(double *restrict f, size_t n) {
  const double w0 = 4.0 / 9.0, w1 = 1.0 / 9.0, w2 = 1.0 / 36.0;
  size_t nn = n * n;
  for (size_t i = 0; i < nn; i++) {
    double *p = f + i * 9;
    p[0] = w0; p[1] = w1; p[2] = w1; p[3] = w1; p[4] = w1;
    p[5] = w2; p[6] = w2; p[7] = w2; p[8] = w2;
  }
}

static void lbm_step(const double *restrict src, double *restrict dst,
                     size_t n, double omega, double u_lid) {
  const double w0 = 4.0 / 9.0, w1 = 1.0 / 9.0, w2 = 1.0 / 36.0;
  const double om = 1.0 - omega;
  for (size_t y = 0; y < n; y++) {
    for (size_t x = 0; x < n; x++) {
      size_t b = (y * n + x) * 9;
      double f0 = src[b], f1 = src[b + 1], f2 = src[b + 2], f3 = src[b + 3], f4 = src[b + 4];
      double f5 = src[b + 5], f6 = src[b + 6], f7 = src[b + 7], f8 = src[b + 8];
      double rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
      double inv_r = 1.0 / rho;
      double ux = (f1 - f3 + f5 - f6 - f7 + f8) * inv_r;
      double uy = (f2 - f4 + f5 + f6 - f7 - f8) * inv_r;
      double u2 = 1.5 * (ux * ux + uy * uy);

      double e0 = w0 * rho * (1.0 - u2);
      double e1 = w1 * rho * (1.0 + 3.0 * ux + 4.5 * ux * ux - u2);
      double e2 = w1 * rho * (1.0 + 3.0 * uy + 4.5 * uy * uy - u2);
      double e3 = w1 * rho * (1.0 - 3.0 * ux + 4.5 * ux * ux - u2);
      double e4 = w1 * rho * (1.0 - 3.0 * uy + 4.5 * uy * uy - u2);
      double u5 = ux + uy, u6 = uy - ux;
      double e5 = w2 * rho * (1.0 + 3.0 * u5 + 4.5 * u5 * u5 - u2);
      double e6 = w2 * rho * (1.0 + 3.0 * u6 + 4.5 * u6 * u6 - u2);
      double e7 = w2 * rho * (1.0 - 3.0 * u5 + 4.5 * u5 * u5 - u2);
      double e8 = w2 * rho * (1.0 - 3.0 * u6 + 4.5 * u6 * u6 - u2);

      double c0 = om * f0 + omega * e0, c1 = om * f1 + omega * e1, c2 = om * f2 + omega * e2;
      double c3 = om * f3 + omega * e3, c4 = om * f4 + omega * e4, c5 = om * f5 + omega * e5;
      double c6 = om * f6 + omega * e6, c7 = om * f7 + omega * e7, c8 = om * f8 + omega * e8;

      dst[b] = c0;
      if (x + 1 < n) dst[(y * n + x + 1) * 9 + 1] = c1; else dst[b + 3] = c1;
      if (y + 1 < n) dst[((y + 1) * n + x) * 9 + 2] = c2; else dst[b + 4] = c2;
      if (x > 0) dst[(y * n + x - 1) * 9 + 3] = c3; else dst[b + 1] = c3;
      if (y > 0) dst[((y - 1) * n + x) * 9 + 4] = c4; else dst[b + 2] = c4;
      if (x + 1 < n && y + 1 < n) dst[((y + 1) * n + x + 1) * 9 + 5] = c5; else dst[b + 7] = c5;
      if (x > 0 && y + 1 < n) dst[((y + 1) * n + x - 1) * 9 + 6] = c6; else dst[b + 8] = c6;
      if (x > 0 && y > 0) dst[((y - 1) * n + x - 1) * 9 + 7] = c7; else dst[b + 5] = c7;
      if (x + 1 < n && y > 0) dst[((y - 1) * n + x + 1) * 9 + 8] = c8; else dst[b + 6] = c8;
    }
  }
  size_t ytop = (n - 1) * n;
  for (size_t x = 1; x < n - 1; x++) {
    size_t b = (ytop + x) * 9;
    double rho_w = dst[b] + dst[b + 1] + dst[b + 3] + 2.0 * (dst[b + 2] + dst[b + 5] + dst[b + 6]);
    dst[b + 4] = dst[b + 2];
    dst[b + 7] = dst[b + 5] + 0.5 * (dst[b + 1] - dst[b + 3]) - 0.5 * rho_w * u_lid;
    dst[b + 8] = dst[b + 6] - 0.5 * (dst[b + 1] - dst[b + 3]) + 0.5 * rho_w * u_lid;
  }
}

int main(void) {
  double *f0 = (double *)calloc(NN * 9, sizeof(double));
  double *f1 = (double *)calloc(NN * 9, sizeof(double));
  uint64_t t0 = clock_ns();
  init_lbm(f0, N);
  for (size_t s = 0; s < STEPS; s += 2) {
    lbm_step(f0, f1, N, OMEGA, U_LID);
    lbm_step(f1, f0, N, OMEGA, U_LID);
  }
  double mass = 0.0, ke = 0.0;
  for (size_t i = 0; i < NN; i++) {
    const double *p = f0 + i * 9;
    double rho = p[0] + p[1] + p[2] + p[3] + p[4] + p[5] + p[6] + p[7] + p[8];
    double ux = (p[1] - p[3] + p[5] - p[6] - p[7] + p[8]) / rho;
    double uy = (p[2] - p[4] + p[5] + p[6] - p[7] - p[8]) / rho;
    mass += rho;
    ke += 0.5 * rho * (ux * ux + uy * uy);
  }
  uint64_t h = fnv_u64(FNV_OFFSET, quantize_e5(mass * 0.01));
  h = fnv_u64(h, quantize_e5(ke * 100.0));
  for (size_t i = 0; i < NN; i += 43) {
    const double *p = f0 + i * 9;
    double ux = p[1] - p[3] + p[5] - p[6] - p[7] + p[8];
    h = fnv_u64(h, quantize_e5(ux * 100.0));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0207_lbm_d2q9_cavity checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(f0); free(f1);
  return 0;
}
