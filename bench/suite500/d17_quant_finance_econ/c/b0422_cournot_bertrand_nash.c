#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { FIRMS = 32, MARKETS = 400 };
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
  double cournot_px, cournot_hhi, bertrand_avg_px, bertrand_profit, consumer_surplus;
} OligopolyEq;

static OligopolyEq solve_market(uint64_t seed, double demand_a, double demand_b) {
  double mc[FIRMS], quad_c[FIRMS], qual[FIRMS], q[FIRMS], p[FIRMS], cross[FIRMS * FIRMS];
  uint64_t rng = seed;
  for (size_t i = 0; i < FIRMS; i++) {
    rng = splitmix64(rng);
    mc[i] = 12.0 + u01(rng) * 18.0;
    rng = splitmix64(rng);
    quad_c[i] = 0.08 + u01(rng) * 0.25;
    rng = splitmix64(rng);
    qual[i] = 75.0 + u01(rng) * 35.0;
  }
  double inv_n = 1.0 / (double)FIRMS;
  for (size_t i = 0; i < FIRMS; i++) {
    for (size_t j = 0; j < FIRMS; j++) {
      if (i == j) cross[i * FIRMS + j] = 2.2 + 0.02 * (double)i;
      else {
        rng = splitmix64(rng);
        cross[i * FIRMS + j] = (0.65 + u01(rng) * 0.55) * inv_n;
      }
    }
  }
  double total_q = 0.0;
  for (size_t i = 0; i < FIRMS; i++) {
    q[i] = 2.0;
    total_q += 2.0;
  }
  for (int it = 0; it < 64; it++) {
    double max_d = 0.0;
    for (size_t i = 0; i < FIRMS; i++) {
      double q_other = total_q - q[i];
      double br = fmax((demand_a - demand_b * q_other - mc[i]) / (2.0 * demand_b + quad_c[i]), 0.0);
      double upd = 0.65 * br + 0.35 * q[i];
      double d = fabs(upd - q[i]);
      if (d > max_d) max_d = d;
      total_q = q_other + upd;
      q[i] = upd;
    }
    if (max_d < 1e-8) break;
  }
  double cournot_px = fmax(demand_a - demand_b * total_q, 0.0);
  double hhi = 0.0;
  if (total_q > 1e-9) {
    for (size_t i = 0; i < FIRMS; i++) {
      double sh = q[i] / total_q;
      hhi += sh * sh;
    }
  }
  double cs = 0.5 * demand_b * total_q * total_q;

  for (size_t i = 0; i < FIRMS; i++) p[i] = mc[i] + 8.0;
  for (int it = 0; it < 64; it++) {
    double max_d = 0.0;
    for (size_t i = 0; i < FIRMS; i++) {
      const double *row = cross + i * FIRMS;
      double own = row[i], dot = 0.0;
      for (size_t j = 0; j < FIRMS; j++) dot += row[j] * p[j];
      double intercept = qual[i] + (dot - own * p[i]);
      double br_p = fmax((intercept + own * mc[i]) / (2.0 * own), mc[i]);
      double upd = 0.70 * br_p + 0.30 * p[i];
      double d = fabs(upd - p[i]);
      if (d > max_d) max_d = d;
      p[i] = upd;
    }
    if (max_d < 1e-8) break;
  }
  double sum_p = 0.0, tot_prof = 0.0;
  for (size_t i = 0; i < FIRMS; i++) {
    sum_p += p[i];
    const double *row = cross + i * FIRMS;
    double own = row[i], dot = 0.0;
    for (size_t j = 0; j < FIRMS; j++) dot += row[j] * p[j];
    double qi = fmax(qual[i] - own * p[i] + (dot - own * p[i]), 0.0);
    tot_prof += (p[i] - mc[i]) * qi;
  }
  return (OligopolyEq){cournot_px, hhi, sum_p / (double)FIRMS, tot_prof, cs};
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  for (size_t m = 0; m < MARKETS; m++) {
    double da = 120.0 + (double)(m & 15) * 5.0;
    double db = 0.60 + (double)((m >> 4) & 7) * 0.12;
    OligopolyEq eq = solve_market(0x8440116000000001ULL + (uint64_t)m * 0x9e3779b97f4a7c15ULL, da, db);
    h = fnv_u64(h, quantize_e4(eq.cournot_px));
    h = fnv_u64(h, quantize_e4(eq.cournot_hhi * 1000.0));
    h = fnv_u64(h, quantize_e4(eq.bertrand_avg_px));
    h = fnv_u64(h, quantize_e4(eq.bertrand_profit * 1e-2));
    h = fnv_u64(h, quantize_e4(eq.consumer_surplus * 1e-2));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0422_cournot_bertrand_nash checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
