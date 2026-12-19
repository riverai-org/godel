#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { BARS = 1024, PAIRS = 220 };
static const double TWO_PI = 6.283185307179586;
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

static inline uint64_t quantize_e4(double v) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = v * 10000.0 + f64_of_bits(mb);
  return f64_to_bits(sh) - mb;
}

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline double u01(uint64_t r) {
  return ((double)(int64_t)((r >> 16) & 0x3fffffffULL) + 0.5) * 9.313225746154785e-10;
}

typedef struct {
  double hedge_beta, adf_tstat, half_life, pnl;
  uint64_t trades;
} PairResult;

static void simulate_pair(double *restrict px_a, double *restrict px_b, size_t n, double true_beta,
                          double theta_ou, double noise_sig, uint64_t seed) {
  uint64_t rng = seed;
  double x_b = 100.0, ou_s = 0.0;
  for (size_t t = 0; t < n; t++) {
    rng = splitmix64(rng);
    double u1 = u01(rng);
    rng = splitmix64(rng);
    double u2 = u01(rng);
    double rad = sqrt(-2.0 * log(u1));
    double ang = TWO_PI * u2;
    x_b += 0.02 + 0.75 * rad * cos(ang);
    ou_s = ou_s * (1.0 - theta_ou) + noise_sig * rad * sin(ang);
    px_b[t] = x_b;
    px_a[t] = 5.0 + true_beta * x_b + ou_s;
  }
}

static PairResult analyze_and_trade(const double *restrict px_a, const double *restrict px_b,
                                    double *restrict spread, size_t n) {
  size_t train = n / 2;
  double tf = (double)train;
  double sum_a = 0.0, sum_b = 0.0;
  for (size_t t = 0; t < train; t++) {
    sum_a += px_a[t];
    sum_b += px_b[t];
  }
  double mean_a = sum_a / tf, mean_b = sum_b / tf;
  double cov_ab = 0.0, var_b = 0.0;
  for (size_t t = 0; t < train; t++) {
    double da = px_a[t] - mean_a, db = px_b[t] - mean_b;
    cov_ab += da * db;
    var_b += db * db;
  }
  double beta = cov_ab / ((var_b > 1e-12) ? var_b : 1e-12);
  double alpha = mean_a - beta * mean_b;
  for (size_t t = 0; t < n; t++) spread[t] = px_a[t] - (alpha + beta * px_b[t]);

  double s_xx = 0.0, s_xy = 0.0;
  for (size_t t = 1; t < train; t++) {
    double lag = spread[t - 1];
    s_xx += lag * lag;
    s_xy += lag * (spread[t] - lag);
  }
  double gamma = s_xy / ((s_xx > 1e-12) ? s_xx : 1e-12);
  double rss = 0.0;
  for (size_t t = 1; t < train; t++) {
    double lag = spread[t - 1];
    double e = (spread[t] - lag) - gamma * lag;
    rss += e * e;
  }
  double sigma2 = rss / (double)(train - 2);
  double se_gamma = sqrt(sigma2 / ((s_xx > 1e-12) ? s_xx : 1e-12));
  double adf_t = gamma / ((se_gamma > 1e-12) ? se_gamma : 1e-12);
  double half_life = (gamma < -1e-4) ? (-log(2.0) / gamma) : 500.0;

  double ew_m = spread[train - 1], ew_v = 1.0, pnl = 0.0;
  int64_t pos = 0;
  uint64_t trades = 0;
  const double lam = 0.06;
  for (size_t t = train; t < n; t++) {
    double s_cur = spread[t], s_prev = spread[t - 1];
    pnl += (double)pos * (s_cur - s_prev);
    double diff = s_cur - ew_m;
    ew_m += lam * diff;
    ew_v = (1.0 - lam) * ew_v + lam * diff * diff;
    double sd = (ew_v > 1e-8) ? sqrt(ew_v) : 1e-4;
    double z = (s_cur - ew_m) / sd;
    int64_t new_pos = pos;
    if (pos == 0) {
      if (z > 1.75) new_pos = -1;
      else if (z < -1.75) new_pos = 1;
    } else if ((pos == 1 && z > -0.25) || (pos == -1 && z < 0.25)) {
      new_pos = 0;
    }
    if (new_pos != pos) {
      pnl -= 0.015 * fabs((double)(new_pos - pos));
      trades++;
      pos = new_pos;
    }
  }
  return (PairResult){beta, adf_t, half_life, pnl, trades};
}

int main(void) {
  double *px_a = (double *)malloc(sizeof(double) * BARS);
  double *px_b = (double *)malloc(sizeof(double) * BARS);
  double *spread = (double *)malloc(sizeof(double) * BARS);

  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  for (size_t p = 0; p < PAIRS; p++) {
    double beta = 0.65 + (double)(p & 15) * 0.08;
    double theta = 0.04 + (double)((p >> 4) & 7) * 0.025;
    double sig = 0.60 + (double)(p & 7) * 0.15;
    simulate_pair(px_a, px_b, BARS, beta, theta, sig,
                  0x834c014000000001ULL + (uint64_t)p * 0x9e3779b97f4a7c15ULL);
    PairResult res = analyze_and_trade(px_a, px_b, spread, BARS);
    h = fnv_u64(h, quantize_e4(res.hedge_beta * 100.0));
    h = fnv_u64(h, quantize_e4(res.adf_tstat * 10.0));
    h = fnv_u64(h, quantize_e4(res.half_life));
    h = fnv_u64(h, quantize_e4(res.pnl));
    h = fnv_u64(h, res.trades);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0418_cointegration_pairs_ou checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(px_a);
  free(px_b);
  free(spread);
  return 0;
}
