#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { CONTRACTS = 120000 };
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

static inline double round_near_f64(double x) {
  const double magic = f64_of_bits(0x4338000000000000ULL);
  return (x + magic) - magic;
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

typedef struct {
  double price, delta, gamma, vega, theta, rho;
} BsmOut;

static inline BsmOut bsm_greeks(double spot, double strike, double r, double q, double vol,
                                double t, bool is_call) {
  double sqrt_t = (t > 0.0) ? sqrt(t) : 1e-9;
  double vol_st = vol * sqrt_t;
  double d1 = (log(spot / strike) + (r - q + 0.5 * vol * vol) * t) / vol_st;
  double d2 = d1 - vol_st;
  double df_r = exp(-r * t);
  double df_q = exp(-q * t);
  double nd1 = norm_cdf(d1);
  double nd2 = norm_cdf(d2);
  double pdf1 = norm_pdf(d1);
  double gamma = (df_q * pdf1) / (spot * vol_st);
  double vega = spot * df_q * pdf1 * sqrt_t;
  double common_theta = -(spot * df_q * pdf1 * vol) / (2.0 * sqrt_t);
  if (is_call) {
    double price = spot * df_q * nd1 - strike * df_r * nd2;
    double delta = df_q * nd1;
    double theta = common_theta - r * strike * df_r * nd2 + q * spot * df_q * nd1;
    double rho = strike * t * df_r * nd2;
    return (BsmOut){price, delta, gamma, vega, theta, rho};
  } else {
    double nmd1 = 1.0 - nd1;
    double nmd2 = 1.0 - nd2;
    double price = strike * df_r * nmd2 - spot * df_q * nmd1;
    double delta = -df_q * nmd1;
    double theta = common_theta + r * strike * df_r * nmd2 - q * spot * df_q * nmd1;
    double rho = -strike * t * df_r * nmd2;
    return (BsmOut){price, delta, gamma, vega, theta, rho};
  }
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t rng = 0x807b530000000001ULL;
  double sum_px = 0.0, sum_delta = 0.0, sum_gamma = 0.0;
  double sum_vega = 0.0, sum_theta = 0.0, sum_rho = 0.0;
  uint64_t h = FNV_OFFSET;
  for (size_t i = 0; i < CONTRACTS; i++) {
    rng = splitmix64(rng);
    double u0 = u01(rng);
    rng = splitmix64(rng);
    double u1 = u01(rng);
    double spot = 50.0 + u0 * 200.0;
    double strike = spot * (0.70 + u1 * 0.60);
    double r = 0.01 + ((u0 * 7.0) - round_near_f64(u0 * 7.0) + 0.5) * 0.04;
    double q = 0.005 + u1 * 0.03;
    double vol = 0.12 + u0 * 0.55;
    double t = 0.08 + u1 * 2.5;
    BsmOut g = bsm_greeks(spot, strike, r, q, vol, t, (i & 1) == 0);
    sum_px += g.price;
    sum_delta += g.delta;
    sum_gamma += g.gamma;
    sum_vega += g.vega;
    sum_theta += g.theta;
    sum_rho += g.rho;
    if ((i & 1023) == 1023) {
      h = fnv_u64(h, quantize_e5(g.price));
      h = fnv_u64(h, quantize_e5(g.delta * 100.0));
      h = fnv_u64(h, quantize_e5(g.vega));
    }
  }
  h = fnv_u64(h, quantize_e5(sum_px * 1e-4));
  h = fnv_u64(h, quantize_e5(sum_delta * 1e-3));
  h = fnv_u64(h, quantize_e5(sum_gamma * 1e-1));
  h = fnv_u64(h, quantize_e5(sum_vega * 1e-4));
  h = fnv_u64(h, quantize_e5(sum_theta * 1e-4));
  h = fnv_u64(h, quantize_e5(sum_rho * 1e-4));
  uint64_t t1 = clock_ns();
  printf("RESULT b0406_black_scholes_greeks checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
