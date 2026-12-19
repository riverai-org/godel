#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { CASES = 240, GRID_STEPS = 128 };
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

static inline uint64_t quantize_e5(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  double sh = v * 100000.0 + f64_of_bits(magic_bits);
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static void shoot_rk4(double lam, double ya, double slope, size_t nsteps,
                      double *oy1, double *oz1, double *oym) {
  double h = 1.0 / (double)nsteps, h6 = h / 6.0;
  double y = ya, p = slope, z = 0.0, q = 1.0, y_mid = ya;
  size_t mid = nsteps / 2;
  for (size_t s = 0; s < nsteps; s++) {
    double e1 = exp(y);
    double k1y = p, k1p = -lam * e1, k1z = q, k1q = -lam * e1 * z;
    double y2 = y + 0.5 * h * k1y, p2 = p + 0.5 * h * k1p;
    double z2 = z + 0.5 * h * k1z, q2 = q + 0.5 * h * k1q;
    double e2 = exp(y2);
    double k2y = p2, k2p = -lam * e2, k2z = q2, k2q = -lam * e2 * z2;
    double y3 = y + 0.5 * h * k2y, p3 = p + 0.5 * h * k2p;
    double z3 = z + 0.5 * h * k2z, q3 = q + 0.5 * h * k2q;
    double e3 = exp(y3);
    double k3y = p3, k3p = -lam * e3, k3z = q3, k3q = -lam * e3 * z3;
    double y4 = y + h * k3y, p4 = p + h * k3p;
    double z4 = z + h * k3z, q4 = q + h * k3q;
    double e4 = exp(y4);
    double k4y = p4, k4p = -lam * e4, k4z = q4, k4q = -lam * e4 * z4;
    y += h6 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y);
    p += h6 * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
    z += h6 * (k1z + 2.0 * k2z + 2.0 * k3z + k4z);
    q += h6 * (k1q + 2.0 * k2q + 2.0 * k3q + k4q);
    if (s + 1 == mid) y_mid = y;
  }
  *oy1 = y; *oz1 = z; *oym = y_mid;
}

int main(void) {
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t c = 0; c < CASES; c++) {
    double f = (double)c / (double)CASES;
    double lam = 0.4 + 2.2 * f, ya = 0.05 * f, yb = 0.1 * (1.0 - f);
    double slope = (yb - ya) + 0.5 * lam, y_mid = 0.0, err = 1.0;
    for (int it = 0; it < 10 && err > 1.0e-12; it++) {
      double y1, z1, ym;
      shoot_rk4(lam, ya, slope, GRID_STEPS, &y1, &z1, &ym);
      double res = y1 - yb;
      err = fabs(res);
      y_mid = ym;
      if (err > 1.0e-12) slope -= res / z1;
    }
    h = fnv_u64(h, quantize_e5(slope));
    h = fnv_u64(h, quantize_e5(y_mid));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0213_bvp_shooting_solver checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
