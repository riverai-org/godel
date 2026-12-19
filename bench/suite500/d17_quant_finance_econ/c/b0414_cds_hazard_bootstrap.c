#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { N_PILLARS = 5, ISSUERS = 450 };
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

static inline double survival_prob(const double *restrict pillars, const double *restrict haz,
                                   size_t n_pil, double t) {
  double integ = 0.0, prev = 0.0;
  for (size_t i = 0; i < n_pil; i++) {
    double hi = pillars[i];
    if (t <= hi) {
      integ += haz[i] * (t - prev);
      return exp(-integ);
    }
    integ += haz[i] * (hi - prev);
    prev = hi;
  }
  if (n_pil > 0) integ += haz[n_pil - 1] * (t - prev);
  return exp(-integ);
}

static void cds_legs(const double *restrict pillars, const double *restrict haz, size_t n_pil,
                     size_t mat_y, double r_rate, double rec, double *prot_out,
                     double *rpv01_out) {
  size_t quarters = mat_y * 4;
  const double dt = 0.25;
  double lgd = 1.0 - rec;
  double prot = 0.0, rpv01 = 0.0, q_prev = 1.0;
  for (size_t q = 1; q <= quarters; q++) {
    double t_end = (double)q * dt;
    double t_mid = t_end - 0.5 * dt;
    double q_end = survival_prob(pillars, haz, n_pil, t_end);
    double df_end = exp(-r_rate * t_end);
    double df_mid = exp(-r_rate * t_mid);
    double d_prob = q_prev - q_end;
    prot += lgd * df_mid * d_prob;
    rpv01 += dt * df_end * q_end + 0.5 * dt * df_mid * d_prob;
    q_prev = q_end;
  }
  *prot_out = prot;
  *rpv01_out = rpv01;
}

typedef struct {
  double fair_6y_bps, mtm_100bps, surv_10y, rpv01_5y;
} CdsOut;

static CdsOut bootstrap_cds(const double *restrict spreads, double r_rate, double rec) {
  const size_t mats[N_PILLARS] = {1, 3, 5, 7, 10};
  double pillars[N_PILLARS], haz[N_PILLARS];
  for (size_t i = 0; i < N_PILLARS; i++) {
    pillars[i] = (double)mats[i];
    haz[i] = 0.01;
  }
  for (size_t i = 0; i < N_PILLARS; i++) {
    double target = spreads[i];
    double lo = 1e-5, hi = 0.80;
    double lam = target / (1.0 - rec);
    if (lam < lo) lam = lo;
    if (lam > hi) lam = hi;
    for (int it = 0; it < 16; it++) {
      haz[i] = lam;
      double prot, rpv;
      cds_legs(pillars, haz, i + 1, mats[i], r_rate, rec, &prot, &rpv);
      double diff = prot - target * rpv;
      if (fabs(diff) < 1e-10) break;
      if (diff < 0.0) lo = lam;
      else hi = lam;
      lam = 0.5 * (lo + hi);
    }
    haz[i] = lam;
  }
  double p6, a6, p5, a5;
  cds_legs(pillars, haz, N_PILLARS, 6, r_rate, rec, &p6, &a6);
  cds_legs(pillars, haz, N_PILLARS, 5, r_rate, rec, &p5, &a5);
  return (CdsOut){(p6 / a6) * 10000.0, (p5 - 0.01 * a5) * 10000.0,
                  survival_prob(pillars, haz, N_PILLARS, 10.0), a5};
}

int main(void) {
  double spreads[N_PILLARS];
  uint64_t t0 = clock_ns();
  uint64_t rng = 0x824cd50000000001ULL;
  uint64_t h = FNV_OFFSET;
  for (size_t c = 0; c < ISSUERS; c++) {
    rng = splitmix64(rng);
    double u0 = u01(rng);
    rng = splitmix64(rng);
    double u1 = u01(rng);
    double base_s = 0.0030 + u0 * 0.0450;
    double slope_s = -0.0010 + u1 * 0.0120;
    for (size_t i = 0; i < N_PILLARS; i++) {
      double s = base_s + slope_s * (double)i * 0.25;
      spreads[i] = (s > 0.0005) ? s : 0.0005;
    }
    double r_rate = 0.02 + u0 * 0.04;
    double rec = 0.30 + u1 * 0.20;
    CdsOut out = bootstrap_cds(spreads, r_rate, rec);
    h = fnv_u64(h, quantize_e5(out.fair_6y_bps));
    h = fnv_u64(h, quantize_e5(out.mtm_100bps));
    h = fnv_u64(h, quantize_e5(out.surv_10y));
    h = fnv_u64(h, quantize_e5(out.rpv01_5y));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0414_cds_hazard_bootstrap checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
