#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { ASSETS = 8, PATHS = 16000, BASKETS = 8 };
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

static void cholesky_corr(double *restrict l, size_t n) {
  for (size_t i = 0; i < n; i++) {
    size_t ri = i * n;
    for (size_t j = 0; j < i; j++) {
      size_t rj = j * n;
      double dot = 0.0;
      for (size_t k = 0; k < j; k++) dot += l[ri + k] * l[rj + k];
      l[ri + j] = (l[ri + j] - dot) / l[rj + j];
    }
    double dsum = 0.0;
    for (size_t k = 0; k < i; k++) dsum += l[ri + k] * l[ri + k];
    double rem = l[ri + i] - dsum;
    l[ri + i] = (rem > 0.0) ? sqrt(rem) : 1e-6;
    for (size_t j = i + 1; j < n; j++) l[ri + j] = 0.0;
  }
}

typedef struct {
  double basket_call, best_of_call, worst_of_put;
} RainbowOut;

static RainbowOut price_rainbow(const double *restrict spots, const double *restrict vols,
                                const double *restrict weights, const double *restrict chol,
                                double strike, double r, double t, size_t n_paths, uint64_t seed) {
  double z[ASSETS], drifts[ASSETS], scales[ASSETS];
  double sqrt_t = sqrt(t);
  for (size_t i = 0; i < ASSETS; i++) {
    drifts[i] = (r - 0.5 * vols[i] * vols[i]) * t;
    scales[i] = vols[i] * sqrt_t;
  }
  size_t half = n_paths / 2;
  double disc = exp(-r * t);
  uint64_t rng = seed;
  double sum_bsk = 0.0, sum_best = 0.0, sum_worst = 0.0;
  for (size_t p = 0; p < half; p++) {
    for (size_t k = 0; k < ASSETS; k += 2) {
      rng = splitmix64(rng);
      double u1 = u01(rng);
      rng = splitmix64(rng);
      double u2 = u01(rng);
      double rad = sqrt(-2.0 * log(u1));
      double ang = TWO_PI * u2;
      z[k] = rad * cos(ang);
      if (k + 1 < ASSETS) z[k + 1] = rad * sin(ang);
    }
    double bsk_p = 0.0, bsk_n = 0.0;
    double max_p = 0.0, max_n = 0.0;
    double min_p = 1e18, min_n = 1e18;
    for (size_t i = 0; i < ASSETS; i++) {
      const double *row = chol + i * ASSETS;
      double cz = 0.0;
      for (size_t j = 0; j <= i; j++) cz += row[j] * z[j];
      double sp = spots[i] * exp(drifts[i] + scales[i] * cz);
      double sn = spots[i] * exp(drifts[i] - scales[i] * cz);
      bsk_p += weights[i] * sp;
      bsk_n += weights[i] * sn;
      if (sp > max_p) max_p = sp;
      if (sn > max_n) max_n = sn;
      if (sp < min_p) min_p = sp;
      if (sn < min_n) min_n = sn;
    }
    sum_bsk += 0.5 * (fmax(bsk_p - strike, 0.0) + fmax(bsk_n - strike, 0.0));
    sum_best += 0.5 * (fmax(max_p - strike, 0.0) + fmax(max_n - strike, 0.0));
    sum_worst += 0.5 * (fmax(strike - min_p, 0.0) + fmax(strike - min_n, 0.0));
  }
  double hf = (double)half;
  return (RainbowOut){disc * (sum_bsk / hf), disc * (sum_best / hf), disc * (sum_worst / hf)};
}

int main(void) {
  double spots[ASSETS], vols[ASSETS], weights[ASSETS], chol[ASSETS * ASSETS];
  for (size_t i = 0; i < ASSETS; i++) weights[i] = 0.125;

  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  for (size_t b = 0; b < BASKETS; b++) {
    double fb = (double)b;
    double base_rho = 0.15 + fb * 0.08;
    for (size_t i = 0; i < ASSETS; i++) {
      double fi = (double)i;
      spots[i] = 95.0 + fi * 2.0 + fb;
      vols[i] = 0.18 + fi * 0.025 + fb * 0.01;
      for (size_t j = 0; j < ASSETS; j++) {
        size_t diff = (i >= j) ? (i - j) : (j - i);
        chol[i * ASSETS + j] = (i == j) ? 1.0 : exp(-(1.0 - base_rho) * (double)diff * 0.35);
      }
    }
    cholesky_corr(chol, ASSETS);
    RainbowOut out = price_rainbow(spots, vols, weights, chol, 100.0 + fb * 2.0, 0.04,
                                   1.0 + fb * 0.15, PATHS,
                                   0x818ba50000000001ULL + (uint64_t)b * 0x9e3779b97f4a7c15ULL);
    h = fnv_u64(h, quantize_e4(out.basket_call));
    h = fnv_u64(h, quantize_e4(out.best_of_call));
    h = fnv_u64(h, quantize_e4(out.worst_of_put));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0411_rainbow_basket_mc checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
