#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { SESSIONS = 160, TICKS = 2000 };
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
  return (double)(int64_t)((r >> 16) & 0x3fffffffULL) * 9.313225746154785e-10;
}

typedef struct {
  double s0, sigma, gamma, kappa, intensity_a;
  int64_t max_inv;
} MMConfig;

typedef struct {
  double terminal_pnl, inv_rms, avg_spread;
  uint64_t fills;
} SessionOut;

static SessionOut simulate_session(MMConfig cfg, uint64_t seed) {
  const double n_f = (double)TICKS;
  const double dt = 1.0 / n_f;
  const double step_vol = cfg.sigma * sqrt(dt);
  const double log_term = (2.0 / cfg.gamma) * log(1.0 + cfg.gamma / cfg.kappa);
  const double sig2 = cfg.sigma * cfg.sigma;
  double mid = cfg.s0;
  double cash = 0.0;
  int64_t inv = 0;
  double inv_sq_sum = 0.0;
  double spread_sum = 0.0;
  uint64_t fills = 0;
  uint64_t rng = seed;
  for (size_t t = 0; t < TICKS; t++) {
    double rem = 1.0 - (double)t * dt;
    double q_f = (double)inv;
    double r_px = mid - q_f * cfg.gamma * sig2 * rem;
    double total_spread = cfg.gamma * sig2 * rem + log_term;
    double half = 0.5 * total_spread;
    double bid = r_px - half;
    double ask = r_px + half;
    if (bid > mid - 0.005) bid = mid - 0.005;
    if (ask < mid + 0.005) ask = mid + 0.005;
    double db = mid - bid;
    double da = ask - mid;
    spread_sum += (ask - bid);
    double lam_b = cfg.intensity_a * exp(-cfg.kappa * db) * dt;
    double lam_a = cfg.intensity_a * exp(-cfg.kappa * da) * dt;
    rng = splitmix64(rng);
    double ub = u01(rng);
    rng = splitmix64(rng);
    double ua = u01(rng);
    if (ub < lam_b && inv < cfg.max_inv) {
      inv++;
      cash -= bid;
      fills++;
    }
    if (ua < lam_a && inv > -cfg.max_inv) {
      inv--;
      cash += ask;
      fills++;
    }
    rng = splitmix64(rng);
    double dir = ((rng & 1ULL) == 0) ? 1.0 : -1.0;
    mid += dir * step_vol;
    if (mid < 10.0) mid = 10.0;
    double q2 = (double)inv;
    inv_sq_sum += q2 * q2;
  }
  double pnl = cash + (double)inv * mid;
  double rms = sqrt(inv_sq_sum / n_f);
  return (SessionOut){pnl, rms, spread_sum / n_f, fills};
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  for (size_t s = 0; s < SESSIONS; s++) {
    MMConfig cfg = {
        100.0 + (double)s * 0.25,
        1.4 + (double)(s & 7) * 0.25,
        0.05 + (double)((s >> 3) & 7) * 0.04,
        1.2 + (double)(s & 3) * 0.35,
        120.0 + (double)(s & 15) * 8.0,
        25,
    };
    SessionOut out = simulate_session(cfg, 0x806a500000000001ULL + (uint64_t)s * 0x9e3779b97f4a7c15ULL);
    h = fnv_u64(h, quantize_e4(out.terminal_pnl));
    h = fnv_u64(h, quantize_e4(out.inv_rms));
    h = fnv_u64(h, quantize_e4(out.avg_spread));
    h = fnv_u64(h, out.fills);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0405_avellaneda_stoikov_mm checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
