#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { PATHS = 3000, FIXINGS = 32, CASES = 8 };
static const double TWO_PI = 6.283185307179586;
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

static inline double norm_cdf(double x) {
  double ax = fabs(x) * INV_SQRT_2;
  double t = 1.0 / (1.0 + 0.3275911 * ax);
  double poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  double erfc_ax = poly * exp(-(ax * ax));
  return (x >= 0.0) ? (1.0 - 0.5 * erfc_ax) : (0.5 * erfc_ax);
}

static double exact_geom_asian_call(double spot, double strike, double r, double vol, double t,
                                    size_t m) {
  double mf = (double)m;
  double sig_g = vol * sqrt(((mf + 1.0) * (2.0 * mf + 1.0)) / (6.0 * mf * mf));
  double mu_g = (r - 0.5 * vol * vol) * ((mf + 1.0) / (2.0 * mf)) + 0.5 * sig_g * sig_g;
  double st = sig_g * sqrt(t);
  double d1 = (log(spot / strike) + (mu_g + 0.5 * sig_g * sig_g) * t) / st;
  double d2 = d1 - st;
  return exp(-r * t) * (spot * exp(mu_g * t) * norm_cdf(d1) - strike * norm_cdf(d2));
}

typedef struct {
  double raw_mc, cv_price, beta, geom_exact;
} AsianOut;

static AsianOut price_asian_cv(double spot, double strike, double r, double vol, double t,
                               size_t n_paths, size_t m, uint64_t seed) {
  double mf = (double)m;
  double dt = t / mf;
  double drift = (r - 0.5 * vol * vol) * dt;
  double sig_dt = vol * sqrt(dt);
  double disc = exp(-r * t);
  double inv_m = 1.0 / mf;
  size_t half = n_paths / 2;
  uint64_t rng = seed;
  double sum_x = 0.0, sum_y = 0.0, sum_xy = 0.0, sum_yy = 0.0;
  for (size_t p = 0; p < half; p++) {
    double sp = spot, sn = spot;
    double arith_p = 0.0, arith_n = 0.0, log_p = 0.0, log_n = 0.0;
    size_t k = 0;
    while (k < m) {
      rng = splitmix64(rng);
      double u1 = u01(rng);
      rng = splitmix64(rng);
      double u2 = u01(rng);
      double rad = sqrt(-2.0 * log(u1));
      double ang = TWO_PI * u2;
      double z0 = rad * cos(ang);
      double z1 = rad * sin(ang);
      sp *= exp(drift + sig_dt * z0);
      sn *= exp(drift - sig_dt * z0);
      arith_p += sp;
      arith_n += sn;
      log_p += log(sp);
      log_n += log(sn);
      k++;
      if (k < m) {
        sp *= exp(drift + sig_dt * z1);
        sn *= exp(drift - sig_dt * z1);
        arith_p += sp;
        arith_n += sn;
        log_p += log(sp);
        log_n += log(sn);
        k++;
      }
    }
    double xp = disc * fmax(arith_p * inv_m - strike, 0.0);
    double yp = disc * fmax(exp(log_p * inv_m) - strike, 0.0);
    double xn = disc * fmax(arith_n * inv_m - strike, 0.0);
    double yn = disc * fmax(exp(log_n * inv_m) - strike, 0.0);
    double x = 0.5 * (xp + xn), y = 0.5 * (yp + yn);
    sum_x += x;
    sum_y += y;
    sum_xy += x * y;
    sum_yy += y * y;
  }
  double hf = (double)half;
  double mx = sum_x / hf, my = sum_y / hf;
  double cov = sum_xy / hf - mx * my;
  double vary = sum_yy / hf - my * my;
  double beta = (vary > 1e-12) ? (cov / vary) : 1.0;
  double g_exact = exact_geom_asian_call(spot, strike, r, vol, t, m);
  return (AsianOut){mx, mx + beta * (g_exact - my), beta, g_exact};
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  for (size_t c = 0; c < CASES; c++) {
    double fc = (double)c;
    AsianOut out = price_asian_cv(100.0, 90.0 + fc * 4.0, 0.03 + fc * 0.005, 0.18 + fc * 0.035,
                                  1.0 + fc * 0.20, PATHS, FIXINGS,
                                  0x817a51a000000001ULL + (uint64_t)c * 0x9e3779b97f4a7c15ULL);
    h = fnv_u64(h, quantize_e4(out.raw_mc));
    h = fnv_u64(h, quantize_e4(out.cv_price));
    h = fnv_u64(h, quantize_e4(out.beta * 100.0));
    h = fnv_u64(h, quantize_e4(out.geom_exact));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0410_asian_cv_mc checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
