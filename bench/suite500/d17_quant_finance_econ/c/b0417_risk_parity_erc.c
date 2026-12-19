#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { ASSETS = 48, PORTFOLIOS = 300, CCD_SWEEPS = 24 };
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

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
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = v * 100000.0 + f64_of_bits(mb);
  return f64_to_bits(sh) - mb;
}

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline double u01(uint64_t r) {
  return (double)(int64_t)((r >> 16) & 0x3fffffffULL) * 9.313225746154785e-10;
}

typedef struct {
  double port_vol, rc_dispersion, herfindahl, w0;
} ErcOut;

static void build_cov(double *restrict cov, size_t n, uint64_t seed) {
  uint64_t rng = seed;
  double vols[ASSETS], beta0[ASSETS], beta1[ASSETS];
  for (size_t i = 0; i < n; i++) {
    rng = splitmix64(rng);
    vols[i] = 0.05 + u01(rng) * 0.35;
    rng = splitmix64(rng);
    beta0[i] = 0.30 + u01(rng) * 0.50;
    rng = splitmix64(rng);
    beta1[i] = (u01(rng) - 0.5) * 0.45;
  }
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < n; j++) {
      double corr = (i == j) ? 1.0 : (0.45 * beta0[i] * beta0[j] + 0.30 * beta1[i] * beta1[j]);
      cov[i * n + j] = vols[i] * vols[j] * corr;
    }
  }
}

static ErcOut solve_erc(const double *restrict cov, size_t n, size_t sweeps) {
  double y[ASSETS], sig_y[ASSETS], w[ASSETS];
  double budget = 1.0 / (double)n;
  for (size_t i = 0; i < n; i++) {
    double diag = cov[i * n + i];
    y[i] = 1.0 / ((diag > 1e-12) ? sqrt(diag) : 1.0);
  }
  for (size_t i = 0; i < n; i++) {
    double s = 0.0;
    for (size_t j = 0; j < n; j++) s += cov[i * n + j] * y[j];
    sig_y[i] = s;
  }
  for (size_t sw = 0; sw < sweeps; sw++) {
    for (size_t i = 0; i < n; i++) {
      double diag = cov[i * n + i];
      double old_yi = y[i];
      double off = sig_y[i] - diag * old_yi;
      double disc = off * off + 4.0 * diag * budget;
      double new_yi = (-off + sqrt(disc)) / (2.0 * diag);
      double delta = new_yi - old_yi;
      y[i] = new_yi;
      const double *row = cov + i * n;
      for (size_t j = 0; j < n; j++) sig_y[j] += row[j] * delta;
    }
  }
  double y_sum = 0.0;
  for (size_t i = 0; i < n; i++) y_sum += y[i];
  double inv_y = 1.0 / y_sum;
  double y_sy = 0.0, hhi = 0.0;
  for (size_t i = 0; i < n; i++) {
    w[i] = y[i] * inv_y;
    y_sy += y[i] * sig_y[i];
    hhi += w[i] * w[i];
  }
  double total_var = y_sy * inv_y * inv_y;
  double max_rc_err = 0.0;
  for (size_t i = 0; i < n; i++) {
    double rc_frac = (w[i] * sig_y[i] * inv_y) / total_var;
    double err = fabs(rc_frac - budget);
    if (err > max_rc_err) max_rc_err = err;
  }
  return (ErcOut){sqrt(total_var), max_rc_err, hhi, w[0]};
}

int main(void) {
  double cov[ASSETS * ASSETS];
  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  for (size_t p = 0; p < PORTFOLIOS; p++) {
    build_cov(cov, ASSETS, 0x830e7c0000000001ULL + (uint64_t)p * 0x9e3779b97f4a7c15ULL);
    ErcOut out = solve_erc(cov, ASSETS, CCD_SWEEPS);
    h = fnv_u64(h, quantize_e5(out.port_vol * 100.0));
    h = fnv_u64(h, quantize_e5(out.rc_dispersion * 1e4));
    h = fnv_u64(h, quantize_e5(out.herfindahl * 100.0));
    h = fnv_u64(h, quantize_e5(out.w0 * 100.0));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0417_risk_parity_erc checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
