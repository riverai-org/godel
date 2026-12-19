#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static const double PI = 3.141592653589793;
static const double TWO_PI = 6.283185307179586;
static const double INF_LEN = 1.0e18;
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

static inline int64_t round_nearest_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = x + f64_of_bits(mb);
  return (int64_t)(f64_to_bits(sh) - mb);
}

static inline uint64_t quantize(double v, double scale) {
  return (uint64_t)round_nearest_i64(v * scale);
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline double rand_u01(uint64_t rng) {
  return (double)(int64_t)((rng >> 11) & 1048575ULL) * 0.00000095367431640625;
}

static inline double facos_safe(double x) {
  double c = x > 1.0 ? 1.0 : (x < -1.0 ? -1.0 : x);
  return atan2(sqrt(1.0 - c * c), c);
}

static inline double mod2pi(double a) {
  int64_t k = round_nearest_i64(a / TWO_PI - 0.5);
  double r = a - (double)k * TWO_PI;
  if (r < 0.0) r += TWO_PI;
  else if (r >= TWO_PI) r -= TWO_PI;
  return r;
}

static inline double mod_pi(double a) { return mod2pi(a + PI) - PI; }
static inline double dmin(double a, double b) { return a < b ? a : b; }

static double dubins_shortest(double dx, double dy, double th0, double th1, double radius) {
  double d = sqrt(dx * dx + dy * dy) / radius;
  double phi = atan2(dy, dx);
  double a = mod2pi(th0 - phi), b = mod2pi(th1 - phi);
  double sa = sin(a), ca = cos(a), sb = sin(b), cb = cos(b), cab = cos(a - b);
  double best = INF_LEN;
  double p2_lsl = 2.0 + d * d - 2.0 * cab + 2.0 * d * (sa - sb);
  if (p2_lsl >= 0.0) {
    double tmp = atan2(cb - ca, d + sa - sb);
    best = dmin(best, mod2pi(-a + tmp) + sqrt(p2_lsl) + mod2pi(b - tmp));
  }
  double p2_rsr = 2.0 + d * d - 2.0 * cab + 2.0 * d * (sb - sa);
  if (p2_rsr >= 0.0) {
    double tmp = atan2(ca - cb, d - sa + sb);
    best = dmin(best, mod2pi(a - tmp) + sqrt(p2_rsr) + mod2pi(-b + tmp));
  }
  double p2_lsr = -2.0 + d * d + 2.0 * cab + 2.0 * d * (sa + sb);
  if (p2_lsr >= 0.0) {
    double p = sqrt(p2_lsr);
    double tmp = atan2(-ca - cb, d + sa + sb) - atan2(-2.0, p);
    best = dmin(best, mod2pi(-a + tmp) + p + mod2pi(-mod2pi(b) + tmp));
  }
  double p2_rsl = -2.0 + d * d + 2.0 * cab - 2.0 * d * (sa + sb);
  if (p2_rsl >= 0.0) {
    double p = sqrt(p2_rsl);
    double tmp = atan2(ca + cb, d - sa - sb) - atan2(2.0, p);
    best = dmin(best, mod2pi(a - tmp) + p + mod2pi(b - tmp));
  }
  double tmp_rlr = 0.125 * (6.0 - d * d + 2.0 * cab + 2.0 * d * (sa - sb));
  if (fabs(tmp_rlr) <= 1.0) {
    double p = mod2pi(TWO_PI - facos_safe(tmp_rlr));
    double t = mod2pi(a - atan2(ca - cb, d - sa + sb) + 0.5 * p);
    double q = mod2pi(a - b - t + p);
    best = dmin(best, t + p + q);
  }
  double tmp_lrl = 0.125 * (6.0 - d * d + 2.0 * cab + 2.0 * d * (sb - sa));
  if (fabs(tmp_lrl) <= 1.0) {
    double p = mod2pi(TWO_PI - facos_safe(tmp_lrl));
    double t = mod2pi(-a - atan2(ca - cb, d + sa - sb) + 0.5 * p);
    double q = mod2pi(mod2pi(b) - a - t + p);
    best = dmin(best, t + p + q);
  }
  return best * radius;
}

static inline double rs_core(double x, double y, double phi) {
  double best = INF_LEN;
  double sp = sin(phi), cp = cos(phi);
  double ux = x - sp, uy = y - 1.0 + cp;
  double u1 = sqrt(ux * ux + uy * uy);
  double t1 = mod_pi(atan2(uy, ux)), v1 = mod_pi(phi - t1);
  best = dmin(best, fabs(t1) + fabs(u1) + fabs(v1));
  double rx = x + sp, ry = y - 1.0 - cp, r2 = rx * rx + ry * ry;
  if (r2 >= 4.0) {
    double u2 = sqrt(r2 - 4.0);
    double t2 = mod_pi(atan2(ry, rx) + atan2(2.0, u2));
    double v2 = mod_pi(t2 - phi);
    best = dmin(best, fabs(t2) + fabs(u2) + fabs(v2));
  }
  double xi = x - sp, eta = y - 1.0 + cp, rho = sqrt(xi * xi + eta * eta);
  if (rho <= 4.0) {
    double a = facos_safe(0.25 * rho);
    double t3 = mod_pi(0.5 * PI - atan2(xi, eta) + a);
    double u3 = mod_pi(PI - 2.0 * a);
    double v3 = mod_pi(phi - t3 - u3);
    best = dmin(best, fabs(t3) + fabs(u3) + fabs(v3));
    double u4 = -2.0 * atan2(rho, sqrt(16.0 - rho * rho));
    double t4 = mod_pi(atan2(eta, xi) - 0.5 * u4);
    double v4 = mod_pi(phi - t4 - u4);
    best = dmin(best, fabs(t4) + fabs(u4) + fabs(v4));
  }
  return best;
}

static double reeds_shepp_shortest(double dx, double dy, double th0, double th1, double radius) {
  double c = cos(th0), s = sin(th0);
  double x = (c * dx + s * dy) / radius;
  double y = (-s * dx + c * dy) / radius;
  double phi = mod_pi(th1 - th0);
  return dmin(dmin(rs_core(x, y, phi), rs_core(-x, y, -phi)),
              dmin(rs_core(x, -y, -phi), rs_core(-x, -y, phi))) *
         radius;
}

static uint64_t run_curves_bench(size_t queries) {
  uint64_t rng = 0x9330d0b150000033ULL;
  double d_sum = 0.0, r_sum = 0.0;
  for (size_t i = 0; i < queries; i++) {
    rng = splitmix64(rng); double dx = (rand_u01(rng) - 0.5) * 40.0;
    rng = splitmix64(rng); double dy = (rand_u01(rng) - 0.5) * 40.0;
    rng = splitmix64(rng); double th0 = rand_u01(rng) * TWO_PI;
    rng = splitmix64(rng); double th1 = rand_u01(rng) * TWO_PI;
    d_sum += dubins_shortest(dx, dy, th0, th1, 3.5);
    r_sum += reeds_shepp_shortest(dx, dy, th0, th1, 3.5);
  }
  return fnv_u64(fnv_u64(FNV_OFFSET, quantize(d_sum, 10.0)), quantize(r_sum, 10.0));
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_curves_bench(18000);
  uint64_t t1 = clock_ns();
  printf("RESULT b0469_dubins_reeds_shepp checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
