#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 64, NN = 4096, STEPS = 80, P_SWEEPS = 40 };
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

static void apply_vel_bc(double *restrict u, double *restrict v, size_t n) {
  size_t top = (n - 1) * n;
  for (size_t x = 0; x < n; x++) {
    u[x] = 0.0; v[x] = 0.0;
    u[top + x] = 1.0; v[top + x] = 0.0;
  }
  for (size_t y = 0; y < n; y++) {
    size_t row = y * n;
    u[row] = 0.0; v[row] = 0.0;
    u[row + n - 1] = 0.0; v[row + n - 1] = 0.0;
  }
}

static void chorin_predict(const double *restrict u, const double *restrict v,
                           double *restrict us, double *restrict vs,
                           size_t n, double dt, double dx, double nu) {
  double inv_dx = 1.0 / dx, inv_dx2 = inv_dx * inv_dx;
  for (size_t y = 1; y < n - 1; y++) {
    size_t row = y * n;
    for (size_t x = 1; x < n - 1; x++) {
      size_t i = row + x;
      double ui = u[i], vi = v[i];
      double dudx = (ui >= 0.0) ? ((ui - u[i - 1]) * inv_dx) : ((u[i + 1] - ui) * inv_dx);
      double dudy = (vi >= 0.0) ? ((ui - u[i - n]) * inv_dx) : ((u[i + n] - ui) * inv_dx);
      double dvdx = (ui >= 0.0) ? ((vi - v[i - 1]) * inv_dx) : ((v[i + 1] - vi) * inv_dx);
      double dvdy = (vi >= 0.0) ? ((vi - v[i - n]) * inv_dx) : ((v[i + n] - vi) * inv_dx);
      double lap_u = (u[i - 1] + u[i + 1] + u[i - n] + u[i + n] - 4.0 * ui) * inv_dx2;
      double lap_v = (v[i - 1] + v[i + 1] + v[i - n] + v[i + n] - 4.0 * vi) * inv_dx2;
      us[i] = ui + dt * (nu * lap_u - ui * dudx - vi * dudy);
      vs[i] = vi + dt * (nu * lap_v - ui * dvdx - vi * dvdy);
    }
  }
  apply_vel_bc(us, vs, n);
}

static void solve_pressure_poisson(const double *restrict us, const double *restrict vs,
                                   double *restrict p, double *restrict rhs,
                                   size_t n, double dt, double dx, size_t sweeps) {
  double coef = dx / (2.0 * dt);
  for (size_t y = 1; y < n - 1; y++) {
    size_t row = y * n;
    for (size_t x = 1; x < n - 1; x++) {
      size_t i = row + x;
      rhs[i] = coef * ((us[i + 1] - us[i - 1]) + (vs[i + n] - vs[i - n]));
    }
  }
  const double omega = 1.72, one_m = 1.0 - omega, q_om = 0.25 * omega;
  for (size_t s = 0; s < sweeps; s++) {
    for (size_t color = 0; color < 2; color++) {
      for (size_t y = 1; y < n - 1; y++) {
        size_t row = y * n;
        for (size_t x = 1 + ((y + color) & 1); x < n - 1; x += 2) {
          size_t i = row + x;
          double nb = p[i - 1] + p[i + 1] + p[i - n] + p[i + n] - rhs[i];
          p[i] = one_m * p[i] + q_om * nb;
        }
      }
    }
    size_t top = (n - 1) * n, tin = (n - 2) * n;
    for (size_t x = 0; x < n; x++) { p[x] = p[n + x]; p[top + x] = p[tin + x]; }
    for (size_t y = 0; y < n; y++) {
      size_t row = y * n;
      p[row] = p[row + 1]; p[row + n - 1] = p[row + n - 2];
    }
    p[n + 1] = 0.0;
  }
}

static void chorin_project(const double *restrict us, const double *restrict vs,
                           const double *restrict p, double *restrict u,
                           double *restrict v, size_t n, double dt, double dx) {
  double scale = dt / (2.0 * dx);
  for (size_t y = 1; y < n - 1; y++) {
    size_t row = y * n;
    for (size_t x = 1; x < n - 1; x++) {
      size_t i = row + x;
      u[i] = us[i] - scale * (p[i + 1] - p[i - 1]);
      v[i] = vs[i] - scale * (p[i + n] - p[i - n]);
    }
  }
  apply_vel_bc(u, v, n);
}

int main(void) {
  double *u = (double *)calloc(NN, sizeof(double));
  double *v = (double *)calloc(NN, sizeof(double));
  double *us = (double *)calloc(NN, sizeof(double));
  double *vs = (double *)calloc(NN, sizeof(double));
  double *p = (double *)calloc(NN, sizeof(double));
  double *rhs = (double *)calloc(NN, sizeof(double));
  const double dx = 1.0 / (double)(N - 1), dt = 0.0025, nu = 0.02;
  uint64_t t0 = clock_ns();
  apply_vel_bc(u, v, N);
  for (size_t s = 0; s < STEPS; s++) {
    chorin_predict(u, v, us, vs, N, dt, dx, nu);
    solve_pressure_poisson(us, vs, p, rhs, N, dt, dx, P_SWEEPS);
    chorin_project(us, vs, p, u, v, N, dt, dx);
  }
  double inv2 = 1.0 / (2.0 * dx), ke = 0.0, div2 = 0.0;
  for (size_t y = 1; y < N - 1; y++) {
    size_t row = y * N;
    for (size_t x = 1; x < N - 1; x++) {
      size_t i = row + x;
      ke += 0.5 * (u[i] * u[i] + v[i] * v[i]);
      double d = ((u[i + 1] - u[i - 1]) + (v[i + N] - v[i - N])) * inv2;
      div2 += d * d;
    }
  }
  uint64_t h = fnv_u64(FNV_OFFSET, quantize_e5(ke * dx * dx * 100.0));
  h = fnv_u64(h, quantize_e5(sqrt(div2 * dx * dx)));
  for (size_t idx = 0; idx < NN; idx += 59) {
    h = fnv_u64(h, quantize_e5(u[idx]));
    h = fnv_u64(h, quantize_e5(v[idx]));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0208_navier_stokes_chorin checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(u); free(v); free(us); free(vs); free(p); free(rhs);
  return 0;
}
