#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { BONDS = 5000 };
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

static inline void bond_pv_derivs(double face, double cpn_rate, size_t periods, double y,
                                  double *pv_out, double *dpv_out, double *d2pv_out) {
  double cpn = face * cpn_rate * 0.5;
  double inv_r = 1.0 / (1.0 + 0.5 * y);
  double df = inv_r;
  double pv = 0.0, dpv = 0.0, d2pv = 0.0;
  for (size_t k = 1; k <= periods; k++) {
    double cf = (k == periods) ? (cpn + face) : cpn;
    double tk = (double)k * 0.5;
    double pvk = cf * df;
    pv += pvk;
    dpv -= tk * pvk * inv_r;
    d2pv += tk * (tk + 0.5) * pvk * inv_r * inv_r;
    df *= inv_r;
  }
  *pv_out = pv;
  *dpv_out = dpv;
  *d2pv_out = d2pv;
}

typedef struct {
  double ytm, mac_dur, mod_dur, convexity, krd_sum;
} BondAnalytics;

static BondAnalytics analyze_bond(double face, double cpn_rate, size_t periods, double mkt_price,
                                  double base_z) {
  double y = cpn_rate;
  for (int it = 0; it < 14; it++) {
    double pv, dpv, d2pv;
    bond_pv_derivs(face, cpn_rate, periods, y, &pv, &dpv, &d2pv);
    double diff = pv - mkt_price;
    if (fabs(diff) < 1e-9) break;
    y -= diff / dpv;
    if (y < -0.04) y = -0.04;
    if (y > 0.40) y = 0.40;
  }
  double pv, dpv, d2pv;
  bond_pv_derivs(face, cpn_rate, periods, y, &pv, &dpv, &d2pv);
  double mod_dur = -dpv / pv;
  double mac_dur = mod_dur * (1.0 + 0.5 * y);
  double convexity = d2pv / pv;

  const double knots[5] = {1.0, 3.0, 5.0, 10.0, 20.0};
  double cpn = face * cpn_rate * 0.5;
  const double bump = 1e-4;
  double base_pv = 0.0;
  for (size_t k = 1; k <= periods; k++) {
    double tk = (double)k * 0.5;
    double cf = (k == periods) ? (cpn + face) : cpn;
    double z = base_z + 0.008 * (1.0 - exp(-0.2 * tk));
    base_pv += cf * exp(-z * tk);
  }
  double krd_sum = 0.0;
  for (size_t j = 0; j < 5; j++) {
    double kj = knots[j];
    double k_lo = (j == 0) ? 0.0 : knots[j - 1];
    double k_hi = (j == 4) ? 40.0 : knots[j + 1];
    double bumped_pv = 0.0;
    for (size_t k = 1; k <= periods; k++) {
      double tk = (double)k * 0.5;
      double cf = (k == periods) ? (cpn + face) : cpn;
      double z = base_z + 0.008 * (1.0 - exp(-0.2 * tk));
      double w = 0.0;
      if (tk > k_lo && tk < k_hi) {
        w = (tk <= kj) ? ((tk - k_lo) / (kj - k_lo)) : ((k_hi - tk) / (k_hi - kj));
      }
      bumped_pv += cf * exp(-(z + w * bump) * tk);
    }
    krd_sum += (base_pv - bumped_pv);
  }
  return (BondAnalytics){y, mac_dur, mod_dur, convexity, krd_sum};
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t rng = 0x823b04d000000001ULL;
  uint64_t h = FNV_OFFSET;
  for (size_t i = 0; i < BONDS; i++) {
    rng = splitmix64(rng);
    double u0 = u01(rng);
    rng = splitmix64(rng);
    double u1 = u01(rng);
    size_t periods = 4 + ((i * 7) % 36);
    double cpn_rate = 0.015 + u0 * 0.075;
    double true_y = 0.012 + u1 * 0.085;
    double mkt_px, d1, d2;
    bond_pv_derivs(100.0, cpn_rate, periods, true_y, &mkt_px, &d1, &d2);
    BondAnalytics an = analyze_bond(100.0, cpn_rate, periods, mkt_px, true_y);
    h = fnv_u64(h, quantize_e5(an.ytm * 100.0));
    h = fnv_u64(h, quantize_e5(an.mac_dur));
    h = fnv_u64(h, quantize_e5(an.mod_dur));
    h = fnv_u64(h, quantize_e5(an.convexity));
    h = fnv_u64(h, quantize_e5(an.krd_sum * 100.0));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0413_bond_ytm_duration checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
