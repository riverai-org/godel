#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { MAX_AGE = 120, TABLES = 2000 };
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

typedef struct {
  double whole_life_prem, endow_20_prem, reserve_sum, annuity_65, e0_life_exp;
} ReservePortfolio;

static ReservePortfolio eval_life_table(double gm_a, double gm_b, double gm_c, double rate_i) {
  double lx[MAX_AGE + 1], dx[MAX_AGE + 1];
  double big_d[MAX_AGE + 1], big_n[MAX_AGE + 1], big_c[MAX_AGE + 1], big_m[MAX_AGE + 1];
  double v = 1.0 / (1.0 + rate_i);
  double k_gm = gm_b / log(gm_c);
  double v_pow = 1.0, c_pow = 1.0;
  lx[0] = 100000.0;
  for (size_t x = 0; x < MAX_AGE; x++) {
    double c_next = c_pow * gm_c;
    double p_x = exp(-gm_a - k_gm * (c_next - c_pow));
    double l_next = lx[x] * p_x;
    lx[x + 1] = l_next;
    dx[x] = lx[x] - l_next;
    big_d[x] = lx[x] * v_pow;
    double v_next = v_pow * v;
    big_c[x] = dx[x] * v_next;
    v_pow = v_next;
    c_pow = c_next;
  }
  dx[MAX_AGE] = lx[MAX_AGE];
  big_d[MAX_AGE] = lx[MAX_AGE] * v_pow;
  big_c[MAX_AGE] = dx[MAX_AGE] * v_pow * v;

  double run_n = 0.0, run_m = 0.0;
  for (size_t rev = 0; rev <= MAX_AGE; rev++) {
    size_t x = MAX_AGE - rev;
    run_n += big_d[x];
    run_m += big_c[x];
    big_n[x] = run_n;
    big_m[x] = run_m;
  }
  double p35 = big_m[35] / big_n[35];
  double p_endow = (big_m[40] - big_m[60] + big_d[60]) / (big_n[40] - big_n[60]);
  double a65 = big_n[65] / big_d[65];
  double res_sum = 0.0;
  for (size_t age = 25; age < 65; age++) {
    double px = big_m[age] / big_n[age];
    for (size_t dur = 1; dur <= 20; dur++) {
      size_t att = age + dur;
      res_sum += (big_m[att] / big_d[att]) - px * (big_n[att] / big_d[att]);
    }
  }
  double lsum = 0.0;
  for (size_t x = 1; x <= MAX_AGE; x++) lsum += lx[x];
  return (ReservePortfolio){p35, p_endow, res_sum, a65, lsum / lx[0] + 0.5};
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  for (size_t t = 0; t < TABLES; t++) {
    double gm_a = 0.0002 + (double)(t & 7) * 0.0001;
    double gm_b = 0.00003 + (double)((t >> 3) & 7) * 0.000008;
    double gm_c = 1.082 + (double)((t >> 6) & 7) * 0.003;
    double rate_i = 0.02 + (double)(t & 15) * 0.004;
    ReservePortfolio res = eval_life_table(gm_a, gm_b, gm_c, rate_i);
    h = fnv_u64(h, quantize_e5(res.whole_life_prem * 1000.0));
    h = fnv_u64(h, quantize_e5(res.endow_20_prem * 1000.0));
    h = fnv_u64(h, quantize_e5(res.reserve_sum));
    h = fnv_u64(h, quantize_e5(res.annuity_65));
    h = fnv_u64(h, quantize_e5(res.e0_life_exp));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0425_actuarial_life_reserves checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
