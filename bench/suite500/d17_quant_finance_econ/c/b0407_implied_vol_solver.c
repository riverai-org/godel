#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { QUOTES = 28000 };
static const double INV_SQRT_2PI = 0.3989422804014327;
static const double INV_SQRT_2 = 0.7071067811865475;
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

static inline double norm_pdf(double x) { return INV_SQRT_2PI * exp(-0.5 * x * x); }

static inline double norm_cdf(double x) {
  double ax = fabs(x) * INV_SQRT_2;
  double t = 1.0 / (1.0 + 0.3275911 * ax);
  double poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  double erfc_ax = poly * exp(-(ax * ax));
  return (x >= 0.0) ? (1.0 - 0.5 * erfc_ax) : (0.5 * erfc_ax);
}

static inline void black76_call_pv(double fwd, double strike, double sigma, double t, double df,
                                   double *px, double *vega, double *vomma) {
  double sqrt_t = sqrt(t);
  double st = sigma * sqrt_t;
  double d1 = (log(fwd / strike) + 0.5 * st * st) / st;
  double d2 = d1 - st;
  *px = df * (fwd * norm_cdf(d1) - strike * norm_cdf(d2));
  double pdf1 = norm_pdf(d1);
  double v = df * fwd * pdf1 * sqrt_t;
  *vega = v;
  *vomma = v * ((d1 * d2) / sigma);
}

static double solve_implied_vol(double target_px, double fwd, double strike, double t, double df,
                                uint64_t *iters_out) {
  double x = fabs(log(fwd / strike));
  double sqrt_t = sqrt(t);
  double mk = sqrt(2.0 * x) / sqrt_t;
  double bs_atm = target_px / (df * fwd * 0.3989422804014327 * sqrt_t);
  double sigma = (mk > bs_atm) ? mk : bs_atm;
  if (sigma < 0.02) sigma = 0.02;
  if (sigma > 3.5) sigma = 3.5;
  double lo = 1e-4, hi = 5.0;
  uint64_t iters = 0;
  for (int it = 0; it < 16; it++) {
    iters = (uint64_t)(it + 1);
    double px, vega, vomma;
    black76_call_pv(fwd, strike, sigma, t, df, &px, &vega, &vomma);
    double diff = px - target_px;
    if (diff < 0.0) {
      if (sigma > lo) lo = sigma;
    } else if (sigma < hi) {
      hi = sigma;
    }
    if (fabs(diff) < 1e-8 * df * fwd) break;
    double next_s = 0.5 * (lo + hi);
    if (vega > 1e-12) {
      double denom = vega - 0.5 * diff * (vomma / vega);
      double step = (fabs(denom) > 1e-12) ? (diff / denom) : (diff / vega);
      double cand = sigma - step;
      if (cand > lo && cand < hi) next_s = cand;
    }
    sigma = next_s;
  }
  *iters_out = iters;
  return sigma;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t rng = 0x8081400000000001ULL;
  double sum_err = 0.0, sum_iv = 0.0;
  uint64_t total_iters = 0;
  uint64_t h = FNV_OFFSET;
  for (size_t i = 0; i < QUOTES; i++) {
    rng = splitmix64(rng);
    double u0 = u01(rng);
    rng = splitmix64(rng);
    double u1 = u01(rng);
    double fwd = 80.0 + u0 * 140.0;
    double strike = fwd * (0.72 + u1 * 0.56);
    double t = 0.10 + u0 * 2.4;
    double df = exp(-(0.01 + u1 * 0.05) * t);
    double true_vol = 0.08 + (u0 * 0.5 + u1 * 0.5) * 0.92;
    double mkt_px, v0, vm0;
    black76_call_pv(fwd, strike, true_vol, t, df, &mkt_px, &v0, &vm0);
    uint64_t iters = 0;
    double iv = solve_implied_vol(mkt_px, fwd, strike, t, df, &iters);
    sum_iv += iv;
    sum_err += fabs(iv - true_vol);
    total_iters += iters;
    if ((i & 255) == 255) h = fnv_u64(h, quantize_e5(iv));
  }
  h = fnv_u64(h, quantize_e5(sum_iv * 1e-3));
  h = fnv_u64(h, quantize_e5(sum_err));
  (void)total_iters;
  uint64_t t1 = clock_ns();
  printf("RESULT b0407_implied_vol_solver checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
