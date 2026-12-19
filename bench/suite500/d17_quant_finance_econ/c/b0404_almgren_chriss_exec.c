#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { STEPS = 64, SCENARIOS = 5000 };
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

static inline double uniform_f64(uint64_t r) {
  return (double)(int64_t)((r >> 16) & 0x3fffffffULL) * 9.313225746154785e-10;
}

static inline double fsinh(double x) { return 0.5 * (exp(x) - exp(-x)); }

static inline double facosh(double x) {
  double y = (x < 1.0) ? 1.0 : x;
  double disc = y * y - 1.0;
  return log(y + ((disc > 0.0) ? sqrt(disc) : 0.0));
}

typedef struct {
  double x0, horizon, sigma, eta, gamma, eps, lambda;
} ExecParams;

typedef struct {
  double exp_cost, variance, utility, dp_cost, mid_inv;
} ExecResult;

static ExecResult solve_almgren_chriss(ExecParams p, double *restrict holdings,
                                       double *restrict trades, double *restrict liq_mult,
                                       double *restrict riccati) {
  const double n_f = (double)STEPS;
  const double tau = p.horizon / n_f;
  const double eta_tilde = p.eta - 0.5 * p.gamma * tau;
  const double eta_safe = (eta_tilde > 1e-9) ? eta_tilde : 1e-9;
  const double kappa_tilde_sq = (p.lambda * p.sigma * p.sigma) / eta_safe;
  const double arg = 1.0 + 0.5 * kappa_tilde_sq * tau * tau;
  const double kappa = facosh(arg) / tau;
  const double kt = kappa * p.horizon;
  const double denom = fsinh(kt);

  for (size_t j = 0; j <= STEPS; j++) {
    double tj = (double)j * tau;
    holdings[j] = (denom > 1e-12) ? (p.x0 * fsinh(kappa * (p.horizon - tj)) / denom)
                                  : (p.x0 * (1.0 - tj / p.horizon));
  }
  holdings[STEPS] = 0.0;

  double exp_cost = 0.0, variance = 0.0;
  for (size_t k = 0; k < STEPS; k++) {
    double nk = holdings[k] - holdings[k + 1];
    trades[k] = nk;
    double perm = 0.5 * p.gamma * nk * nk + p.gamma * holdings[k + 1] * nk;
    double temp = p.eps * fabs(nk) + (eta_safe / tau) * nk * nk;
    exp_cost += perm + temp;
    variance += p.sigma * p.sigma * tau * holdings[k + 1] * holdings[k + 1];
  }
  double utility = exp_cost + p.lambda * variance;

  for (size_t k = 0; k < STEPS; k++) {
    double u = (double)k / n_f - 0.5;
    liq_mult[k] = 1.0 + 1.8 * u * u;
  }
  riccati[STEPS] = 1e6;
  for (size_t rev = 0; rev < STEPS; rev++) {
    size_t k = STEPS - 1 - rev;
    double c_temp = (p.eta * liq_mult[k]) / tau;
    double q_var = p.lambda * p.sigma * p.sigma * tau;
    double p_next = riccati[k + 1];
    riccati[k] = (c_temp * (p_next + q_var)) / (c_temp + p_next + q_var) + 0.5 * p.gamma;
  }
  double inv = p.x0;
  double dp_cost = 0.0;
  for (size_t k = 0; k < STEPS; k++) {
    double c_temp = (p.eta * liq_mult[k]) / tau;
    double q_var = p.lambda * p.sigma * p.sigma * tau;
    double p_next = riccati[k + 1];
    double trade = (k + 1 == STEPS) ? inv : (inv * (p_next + q_var) / (c_temp + p_next + q_var));
    double next_inv = inv - trade;
    dp_cost += c_temp * trade * trade + p.eps * fabs(trade) +
               p.lambda * p.sigma * p.sigma * tau * next_inv * next_inv;
    inv = next_inv;
  }
  return (ExecResult){exp_cost, variance, utility, dp_cost, holdings[STEPS / 2]};
}

int main(void) {
  double holdings[STEPS + 1];
  double trades[STEPS];
  double liq_mult[STEPS];
  double riccati[STEPS + 1];

  uint64_t t0 = clock_ns();
  uint64_t rng = 0x805ac00000000001ULL;
  uint64_t h = FNV_OFFSET;
  for (size_t s = 0; s < SCENARIOS; s++) {
    rng = splitmix64(rng);
    double u0 = uniform_f64(rng);
    rng = splitmix64(rng);
    double u1 = uniform_f64(rng);
    rng = splitmix64(rng);
    double u2 = uniform_f64(rng);
    ExecParams p = {
        50000.0 + u0 * 250000.0,
        1.0 + u1 * 4.0,
        0.15 + u2 * 0.45,
        1e-6 * (1.5 + u0 * 3.0),
        2e-7 * (1.0 + u1 * 2.5),
        0.02 + u2 * 0.05,
        1e-6 * (0.2 + u0 * u1 * 8.0),
    };
    ExecResult res = solve_almgren_chriss(p, holdings, trades, liq_mult, riccati);
    h = fnv_u64(h, quantize_e4(res.exp_cost * 1e-2));
    h = fnv_u64(h, quantize_e4(res.variance * 1e-5));
    h = fnv_u64(h, quantize_e4(res.utility * 1e-2));
    h = fnv_u64(h, quantize_e4(res.dp_cost * 1e-2));
    h = fnv_u64(h, quantize_e4(res.mid_inv * 1e-2));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0404_almgren_chriss_exec checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
