#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static const double MU_EARTH = 398600.4418;
static const double R_EARTH = 6378.137;
static const double J2_EARTH = 0.00108262668;
static const double TWO_PI = 6.283185307179586;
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

typedef struct {
  double rx, ry, rz;
  double vx, vy, vz;
} State6;

static inline State6 state_add_scaled(State6 s, State6 d, double h) {
  State6 out = {s.rx + d.rx * h, s.ry + d.ry * h, s.rz + d.rz * h,
                s.vx + d.vx * h, s.vy + d.vy * h, s.vz + d.vz * h};
  return out;
}

static inline double state_energy(State6 s) {
  double v2 = s.vx * s.vx + s.vy * s.vy + s.vz * s.vz;
  double r = sqrt(s.rx * s.rx + s.ry * s.ry + s.rz * s.rz);
  return 0.5 * v2 - MU_EARTH / r;
}

static double solve_kepler_halley(double m_in, double ecc) {
  int64_t k = round_nearest_i64(m_in / TWO_PI);
  double m = m_in - (double)k * TWO_PI;
  double e = m + ecc * sin(m) + 0.5 * ecc * ecc * sin(2.0 * m);
  for (size_t it = 0; it < 8; it++) {
    double se = sin(e);
    double ce = cos(e);
    double f = e - ecc * se - m;
    double fp = 1.0 - ecc * ce;
    double fpp = ecc * se;
    double de = (2.0 * f * fp) / (2.0 * fp * fp - f * fpp);
    e -= de;
    if (fabs(de) < 1.0e-13) break;
  }
  return e;
}

static State6 coe_to_eci(double a, double ecc, double inc, double raan, double argp,
                         double mean_anom) {
  double ea = solve_kepler_halley(mean_anom, ecc);
  double ce = cos(ea);
  double se = sin(ea);
  double fac = sqrt(1.0 - ecc * ecc);
  double nu = atan2(fac * se, ce - ecc);
  double r = a * (1.0 - ecc * ce);
  double p = a * (1.0 - ecc * ecc);
  double cnu = cos(nu);
  double snu = sin(nu);
  double vfac = sqrt(MU_EARTH / p);
  double rx_p = r * cnu;
  double ry_p = r * snu;
  double vx_p = -vfac * snu;
  double vy_p = vfac * (ecc + cnu);
  double co = cos(raan), so = sin(raan);
  double cw = cos(argp), sw = sin(argp);
  double ci = cos(inc), si = sin(inc);
  double r11 = co * cw - so * sw * ci;
  double r12 = -co * sw - so * cw * ci;
  double r21 = so * cw + co * sw * ci;
  double r22 = -so * sw + co * cw * ci;
  double r31 = sw * si;
  double r32 = cw * si;
  State6 out = {r11 * rx_p + r12 * ry_p, r21 * rx_p + r22 * ry_p, r31 * rx_p + r32 * ry_p,
                r11 * vx_p + r12 * vy_p, r21 * vx_p + r22 * vy_p, r31 * vx_p + r32 * vy_p};
  return out;
}

static inline State6 accel_j2(State6 s) {
  double r2 = s.rx * s.rx + s.ry * s.ry + s.rz * s.rz;
  double r = sqrt(r2);
  double inv_r3 = 1.0 / (r2 * r);
  double mu_r3 = -MU_EARTH * inv_r3;
  double z2_r2 = (s.rz * s.rz) / r2;
  double j2_c = 1.5 * J2_EARTH * MU_EARTH * R_EARTH * R_EARTH / (r2 * r2 * r);
  double xy_fac = mu_r3 + j2_c * (5.0 * z2_r2 - 1.0);
  double z_fac = mu_r3 + j2_c * (5.0 * z2_r2 - 3.0);
  State6 d = {s.vx, s.vy, s.vz, s.rx * xy_fac, s.ry * xy_fac, s.rz * z_fac};
  return d;
}

static State6 propagate_rk4(State6 s, double dt, size_t steps) {
  double h2 = 0.5 * dt;
  double h6 = dt * 0.16666666666666666;
  for (size_t i = 0; i < steps; i++) {
    State6 k1 = accel_j2(s);
    State6 k2 = accel_j2(state_add_scaled(s, k1, h2));
    State6 k3 = accel_j2(state_add_scaled(s, k2, h2));
    State6 k4 = accel_j2(state_add_scaled(s, k3, dt));
    s.rx += h6 * (k1.rx + 2.0 * k2.rx + 2.0 * k3.rx + k4.rx);
    s.ry += h6 * (k1.ry + 2.0 * k2.ry + 2.0 * k3.ry + k4.ry);
    s.rz += h6 * (k1.rz + 2.0 * k2.rz + 2.0 * k3.rz + k4.rz);
    s.vx += h6 * (k1.vx + 2.0 * k2.vx + 2.0 * k3.vx + k4.vx);
    s.vy += h6 * (k1.vy + 2.0 * k2.vy + 2.0 * k3.vy + k4.vy);
    s.vz += h6 * (k1.vz + 2.0 * k2.vz + 2.0 * k3.vz + k4.vz);
  }
  return s;
}

static uint64_t run_workload(size_t orbits, size_t steps) {
  uint64_t rng = 0x9010a57a10b17001ULL;
  uint64_t h = FNV_OFFSET;
  for (size_t i = 0; i < orbits; i++) {
    rng = splitmix64(rng);
    double a = 6900.0 + rand_u01(rng) * 35000.0;
    rng = splitmix64(rng);
    double ecc = 0.002 + rand_u01(rng) * 0.65;
    rng = splitmix64(rng);
    double inc = 0.05 + rand_u01(rng) * 1.9;
    rng = splitmix64(rng);
    double raan = rand_u01(rng) * TWO_PI;
    rng = splitmix64(rng);
    double argp = rand_u01(rng) * TWO_PI;
    rng = splitmix64(rng);
    double ma = rand_u01(rng) * TWO_PI;
    State6 s0 = coe_to_eci(a, ecc, inc, raan, argp, ma);
    State6 sf = propagate_rk4(s0, 15.0, steps);
    double de = state_energy(sf) - state_energy(s0);
    h = fnv_u64(h, quantize(sf.rx, 100.0));
    h = fnv_u64(h, quantize(sf.ry, 100.0));
    h = fnv_u64(h, quantize(sf.rz, 100.0));
    h = fnv_u64(h, quantize(de, 100000.0));
  }
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_workload(960, 240);
  uint64_t t1 = clock_ns();
  printf("RESULT b0451_kepler_j2_propagator checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
