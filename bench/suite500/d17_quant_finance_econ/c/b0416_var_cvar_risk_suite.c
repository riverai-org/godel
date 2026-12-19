#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { OBS = 2048, PORTFOLIOS = 160 };
static const double Z99 = 2.3263478740408408;
static const double PDF99 = 0.02665214220345808;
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

static inline int64_t round_near_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = x + f64_of_bits(mb);
  return (int64_t)(f64_to_bits(sh) - mb);
}

static inline uint64_t quantize_e5(double v) { return (uint64_t)round_near_i64(v * 100000.0); }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline double u01(uint64_t r) {
  return ((double)(int64_t)((r >> 16) & 0x3fffffffULL) + 0.5) * 9.313225746154785e-10;
}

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

typedef struct {
  double hist_var99, hist_cvar99, param_var99, param_cvar99, cf_var99;
} RiskMetrics;

static void generate_returns(double *restrict ret, size_t n, double mu, double sigma,
                             double jump_prob, double jump_sz, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t p = 0; p < n / 2; p++) {
    rng = splitmix64(rng);
    double u1 = u01(rng);
    rng = splitmix64(rng);
    double u2 = u01(rng);
    double rad = sqrt(-2.0 * log(u1));
    double ang = TWO_PI * u2;
    double z0 = rad * cos(ang), z1 = rad * sin(ang);
    rng = splitmix64(rng);
    double j0 = (u01(rng) < jump_prob) ? jump_sz : 0.0;
    rng = splitmix64(rng);
    double j1 = (u01(rng) < jump_prob) ? jump_sz : 0.0;
    ret[2 * p] = mu + sigma * z0 + j0;
    ret[2 * p + 1] = mu + sigma * z1 + j1;
  }
}

static RiskMetrics compute_risk(const double *restrict ret, uint64_t *restrict sorted_q,
                                uint64_t *restrict scratch, size_t n) {
  double nf = (double)n;
  double sum = 0.0;
  for (size_t i = 0; i < n; i++) sum += ret[i];
  double mean = sum / nf;
  double m2 = 0.0, m3 = 0.0, m4 = 0.0;
  for (size_t i = 0; i < n; i++) {
    double d = ret[i] - mean;
    double d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  double var_r = m2 / nf;
  double sd = (var_r > 1e-18) ? sqrt(var_r) : 1e-9;
  double skew = (m3 / nf) / (sd * sd * sd);
  double kurt_ex = (m4 / nf) / (var_r * var_r) - 3.0;
  double p_var99 = -(mean - Z99 * sd);
  double p_cvar99 = -(mean - sd * (PDF99 / 0.01));
  double z = -Z99;
  double z2 = z * z, z3 = z2 * z;
  double z_cf = z + (z2 - 1.0) * skew / 6.0 + (z3 - 3.0 * z) * kurt_ex / 24.0 -
                (2.0 * z3 - 5.0 * z) * skew * skew / 36.0;
  double cf_var99 = -(mean + z_cf * sd);

  const int64_t offset = 1000000000LL;
  for (size_t i = 0; i < n; i++) {
    sorted_q[i] = (uint64_t)(round_near_i64(-ret[i] * 1000000.0) + offset);
  }
  sort_u64(sorted_q, scratch, n);
  size_t idx99 = (n * 99) / 100;
  double h_var99 = (double)((int64_t)sorted_q[idx99] - offset) * 1e-6;
  double tail_sum = 0.0;
  for (size_t i = idx99; i < n; i++) tail_sum += (double)((int64_t)sorted_q[i] - offset) * 1e-6;
  double h_cvar99 = tail_sum / (double)(n - idx99);
  return (RiskMetrics){h_var99, h_cvar99, p_var99, p_cvar99, cf_var99};
}

int main(void) {
  double *returns = (double *)malloc(sizeof(double) * OBS);
  uint64_t *sorted_q = (uint64_t *)malloc(sizeof(uint64_t) * OBS);
  uint64_t *scratch = (uint64_t *)malloc(sizeof(uint64_t) * OBS);

  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  for (size_t p = 0; p < PORTFOLIOS; p++) {
    double mu = 0.0002 + (double)(p & 7) * 0.0001;
    double sig = 0.008 + (double)((p >> 3) & 7) * 0.003;
    double jp = 0.005 + (double)(p & 3) * 0.006;
    double jsz = -0.025 - (double)(p & 5) * 0.010;
    generate_returns(returns, OBS, mu, sig, jp, jsz,
                     0x8270a70000000001ULL + (uint64_t)p * 0x9e3779b97f4a7c15ULL);
    RiskMetrics m = compute_risk(returns, sorted_q, scratch, OBS);
    h = fnv_u64(h, quantize_e5(m.hist_var99 * 100.0));
    h = fnv_u64(h, quantize_e5(m.hist_cvar99 * 100.0));
    h = fnv_u64(h, quantize_e5(m.param_var99 * 100.0));
    h = fnv_u64(h, quantize_e5(m.param_cvar99 * 100.0));
    h = fnv_u64(h, quantize_e5(m.cf_var99 * 100.0));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0416_var_cvar_risk_suite checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(returns);
  free(sorted_q);
  free(scratch);
  return 0;
}
