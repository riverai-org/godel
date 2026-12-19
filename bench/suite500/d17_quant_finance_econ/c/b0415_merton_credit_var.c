#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { OBLIGORS = 96, SCENARIOS = 2048 };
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

static inline int64_t round_near_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = x + f64_of_bits(mb);
  return (int64_t)(f64_to_bits(sh) - mb);
}

static inline uint64_t quantize_e4(double v) { return (uint64_t)round_near_i64(v * 10000.0); }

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

static void solve_merton_dd(double equity, double eq_vol, double debt, double r, double t,
                            double *va_out, double *dd_out, double *pd_out) {
  double df = exp(-r * t);
  double sqrt_t = sqrt(t);
  double va = equity + debt * df;
  double sa = eq_vol * (equity / va);
  for (int it = 0; it < 16; it++) {
    double st = sa * sqrt_t;
    double d1 = (log(va / debt) + (r + 0.5 * sa * sa) * t) / st;
    double d2 = d1 - st;
    double nd1 = norm_cdf(d1);
    double nd2 = norm_cdf(d2);
    double nd1_s = (nd1 > 1e-4) ? nd1 : 1e-4;
    double va_new = (equity + debt * df * nd2) / nd1_s;
    double sa_new = (eq_vol * equity) / (va_new * nd1_s);
    va = 0.5 * va + 0.5 * va_new;
    sa = 0.5 * sa + 0.5 * ((sa_new < 0.02) ? 0.02 : (sa_new > 1.5) ? 1.5 : sa_new);
  }
  double dd = (log(va / debt) + (r - 0.5 * sa * sa) * t) / (sa * sqrt_t);
  *va_out = va;
  *dd_out = dd;
  *pd_out = norm_cdf(-dd);
}

typedef struct {
  double exposure, lgd, beta_sys, thr_def, thr_down, thr_up, val_up, val_stay, val_down;
} Obligor;

static inline void sort_u64(uint64_t *restrict xs, uint64_t *restrict tmp, size_t n) {
  if (n <= 48) {
    for (size_t i = 1; i < n; i++) {
      uint64_t key = xs[i];
      size_t j = i;
      while (j > 0 && xs[j - 1] > key) {
        xs[j] = xs[j - 1];
        j--;
      }
      xs[j] = key;
    }
    return;
  }
  size_t hist[8][256];
  memset(hist, 0, sizeof(hist));
  for (size_t i = 0; i < n; i++) {
    uint64_t v = xs[i];
    hist[0][(v >> 0) & 0xffU]++;
    hist[1][(v >> 8) & 0xffU]++;
    hist[2][(v >> 16) & 0xffU]++;
    hist[3][(v >> 24) & 0xffU]++;
    hist[4][(v >> 32) & 0xffU]++;
    hist[5][(v >> 40) & 0xffU]++;
    hist[6][(v >> 48) & 0xffU]++;
    hist[7][(v >> 56) & 0xffU]++;
  }
  uint64_t *src = xs;
  uint64_t *dst = tmp;
  for (unsigned p = 0; p < 8; p++) {
    size_t *h = hist[p];
    size_t sum = 0;
    int skip = 0;
    for (size_t b = 0; b < 256; b++) {
      size_t c = h[b];
      if (c == n) {
        skip = 1;
        break;
      }
      h[b] = sum;
      sum += c;
    }
    if (skip) continue;
    unsigned shift = p * 8U;
    for (size_t i = 0; i < n; i++) {
      uint64_t v = src[i];
      dst[h[(v >> shift) & 0xffU]++] = v;
    }
    uint64_t *sw = src;
    src = dst;
    dst = sw;
  }
  if (src != xs) {
    memcpy(xs, src, n * sizeof(uint64_t));
  }
}

static void run_credit_var(const Obligor *restrict obls, uint64_t *restrict losses_q,
                           uint64_t *restrict tmp_q, uint64_t seed, double *el_out,
                           double *var_out, double *cvar_out) {
  uint64_t rng = seed;
  double base_val = 0.0;
  for (size_t i = 0; i < OBLIGORS; i++) base_val += obls[i].val_stay;
  double sum_loss = 0.0;
  for (size_t s = 0; s < SCENARIOS; s++) {
    rng = splitmix64(rng);
    double u1 = u01(rng);
    rng = splitmix64(rng);
    double u2 = u01(rng);
    double z_sys = sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2);
    double port_val = 0.0;
    for (size_t i = 0; i < OBLIGORS; i += 2) {
      rng = splitmix64(rng);
      double a1 = u01(rng);
      rng = splitmix64(rng);
      double a2 = u01(rng);
      double rad = sqrt(-2.0 * log(a1));
      double ang = TWO_PI * a2;
      double e0 = rad * cos(ang), e1 = rad * sin(ang);
      Obligor o0 = obls[i];
      double r0 = o0.beta_sys * z_sys + sqrt(1.0 - o0.beta_sys * o0.beta_sys) * e0;
      port_val += (r0 < o0.thr_def) ? (o0.exposure * (1.0 - o0.lgd))
                  : (r0 < o0.thr_down) ? o0.val_down
                  : (r0 > o0.thr_up)   ? o0.val_up
                                       : o0.val_stay;
      if (i + 1 < OBLIGORS) {
        Obligor o1 = obls[i + 1];
        double r1 = o1.beta_sys * z_sys + sqrt(1.0 - o1.beta_sys * o1.beta_sys) * e1;
        port_val += (r1 < o1.thr_def) ? (o1.exposure * (1.0 - o1.lgd))
                    : (r1 < o1.thr_down) ? o1.val_down
                    : (r1 > o1.thr_up)   ? o1.val_up
                                         : o1.val_stay;
      }
    }
    double loss = base_val - port_val;
    sum_loss += loss;
    losses_q[s] = (uint64_t)(round_near_i64(loss * 100.0) + 1000000000LL);
  }
  sort_u64(losses_q, tmp_q, SCENARIOS);
  size_t idx99 = (SCENARIOS * 99) / 100;
  double var99 = (double)((int64_t)losses_q[idx99] - 1000000000LL) * 0.01;
  double tail_sum = 0.0;
  for (size_t s = idx99; s < SCENARIOS; s++) {
    tail_sum += (double)((int64_t)losses_q[s] - 1000000000LL) * 0.01;
  }
  *el_out = sum_loss / (double)SCENARIOS;
  *var_out = var99;
  *cvar_out = tail_sum / (double)(SCENARIOS - idx99);
}

int main(void) {
  Obligor obls[OBLIGORS];
  uint64_t losses_q[SCENARIOS];
  uint64_t tmp_q[SCENARIOS];

  uint64_t t0 = clock_ns();
  uint64_t rng = 0x825c7ed000000001ULL;
  uint64_t h = FNV_OFFSET;
  for (size_t round = 0; round < 4; round++) {
    for (size_t i = 0; i < OBLIGORS; i++) {
      rng = splitmix64(rng);
      double u0 = u01(rng);
      rng = splitmix64(rng);
      double u1 = u01(rng);
      double eq = 40.0 + u0 * 140.0;
      double debt = 60.0 + u1 * 120.0;
      double eq_vol = 0.22 + u0 * 0.35;
      double va, dd, pd;
      solve_merton_dd(eq, eq_vol, debt, 0.04, 1.0, &va, &dd, &pd);
      double exp_amt = 10.0 + u1 * 40.0;
      double thr_def = -dd;
      obls[i] = (Obligor){exp_amt, 0.45 + u0 * 0.25, 0.35 + u1 * 0.30, thr_def, thr_def + 0.9,
                          1.15,    exp_amt * 1.018,  exp_amt,          exp_amt * 0.945};
      if ((i & 15) == 0) {
        h = fnv_u64(h, quantize_e4(dd));
        h = fnv_u64(h, quantize_e4(pd * 1000.0));
      }
    }
    double el, var99, cvar99;
    run_credit_var(obls, losses_q, tmp_q,
                   0x8255ce0000000001ULL + (uint64_t)round * 0x9e3779b97f4a7c15ULL, &el, &var99,
                   &cvar99);
    h = fnv_u64(h, quantize_e4(el));
    h = fnv_u64(h, quantize_e4(var99));
    h = fnv_u64(h, quantize_e4(cvar99));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0415_merton_credit_var checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
