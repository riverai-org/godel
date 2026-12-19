#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { PATHS = 3000, STEPS = 36, REGIMES = 6 };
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
  double s0, strike, r, t, v0, kappa, theta, xi, rho;
} HestonParams;

typedef struct {
  double call_px, put_px, avg_var;
} HestonOut;

static HestonOut price_heston_qe(HestonParams hp, size_t n_paths, size_t n_steps, uint64_t seed) {
  double dt = hp.t / (double)n_steps;
  double emk = exp(-hp.kappa * dt);
  double one_m_emk = 1.0 - emk;
  double xi2 = hp.xi * hp.xi;
  double c1 = (xi2 * emk * one_m_emk) / hp.kappa;
  double c2 = (hp.theta * xi2 * one_m_emk * one_m_emk) / (2.0 * hp.kappa);
  double k0 = -((hp.rho * hp.kappa * hp.theta) / hp.xi) * dt;
  double k1 = 0.5 * dt * ((hp.kappa * hp.rho) / hp.xi - 0.5) - hp.rho / hp.xi;
  double k2 = 0.5 * dt * ((hp.kappa * hp.rho) / hp.xi - 0.5) + hp.rho / hp.xi;
  double k3 = 0.5 * dt * (1.0 - hp.rho * hp.rho);
  double ln_s0 = log(hp.s0);
  double disc = exp(-hp.r * hp.t);
  double r_dt = hp.r * dt;
  uint64_t rng = seed;
  double call_sum = 0.0, put_sum = 0.0, var_sum = 0.0;
  for (size_t p = 0; p < n_paths; p++) {
    double v = hp.v0, x = ln_s0, path_v = 0.0;
    for (size_t s = 0; s < n_steps; s++) {
      rng = splitmix64(rng);
      double u1 = u01(rng);
      rng = splitmix64(rng);
      double u2 = u01(rng);
      double rad = sqrt(-2.0 * log(u1));
      double ang = TWO_PI * u2;
      double zv = rad * cos(ang);
      double zx = rad * sin(ang);
      double m = hp.theta + (v - hp.theta) * emk;
      double s2 = v * c1 + c2;
      double psi = s2 / (m * m + 1e-18);
      double v_next;
      if (psi <= 1.5) {
        double inv_psi = 2.0 / psi;
        double inner = fmax(inv_psi * (inv_psi - 1.0), 0.0);
        double b2 = fmax(inv_psi - 1.0 + sqrt(inner), 0.0);
        double a = m / (1.0 + b2);
        double tmp = sqrt(b2) + zv;
        v_next = a * tmp * tmp;
      } else {
        double pr = (psi - 1.0) / (psi + 1.0);
        double beta = (1.0 - pr) / (m + 1e-18);
        rng = splitmix64(rng);
        double uv = u01(rng);
        v_next = (uv <= pr) ? 0.0 : (log((1.0 - pr) / (1.0 - uv + 1e-15)) / beta);
      }
      double v_pos = fmax(v + v_next, 0.0);
      x += r_dt + k0 + k1 * v + k2 * v_next + sqrt(k3 * v_pos) * zx;
      v = v_next;
      path_v += v_next;
    }
    double st = exp(x);
    call_sum += fmax(st - hp.strike, 0.0);
    put_sum += fmax(hp.strike - st, 0.0);
    var_sum += path_v / (double)n_steps;
  }
  double nf = (double)n_paths;
  return (HestonOut){disc * (call_sum / nf), disc * (put_sum / nf), var_sum / nf};
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  for (size_t i = 0; i < REGIMES; i++) {
    double fi = (double)i;
    HestonParams hp = {100.0, 90.0 + fi * 5.0, 0.03 + fi * 0.005, 1.0 + fi * 0.25,
                       0.04 + fi * 0.008, 1.5 + fi * 0.35, 0.04 + fi * 0.006,
                       0.35 + fi * 0.08, -0.75 + fi * 0.08};
    HestonOut out = price_heston_qe(hp, PATHS, STEPS,
                                    0x8134e57000000001ULL + (uint64_t)i * 0x9e3779b97f4a7c15ULL);
    h = fnv_u64(h, quantize_e4(out.call_px));
    h = fnv_u64(h, quantize_e4(out.put_px));
    h = fnv_u64(h, quantize_e4(out.avg_var * 100.0));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0409_heston_stoch_vol_mc checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
