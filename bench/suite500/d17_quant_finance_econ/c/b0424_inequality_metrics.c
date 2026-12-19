#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { HOUSEHOLDS = 8192, ECONOMIES = 60 };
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
  double gini, atk_half, atk_one, theil_t, theil_l, palma, lorenz_mid;
} InequalityReport;

static InequalityReport run_economy(uint64_t *restrict inc_q, uint64_t *restrict scratch,
                                    double *restrict sorted_y, size_t n, double mu, double sigma,
                                    double alpha, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < n; i++) {
    rng = splitmix64(rng);
    double u = u01(rng);
    rng = splitmix64(rng);
    double v = u01(rng);
    double inc;
    if (v < 0.88) {
      double z = (u + u01(splitmix64(rng + 5ULL)) + u01(splitmix64(rng + 11ULL)) - 1.5) * 2.0;
      inc = exp(mu + sigma * z);
    } else {
      double tail = exp(-log(u) / alpha);
      inc = exp(mu + sigma) * ((tail > 25.0) ? 25.0 : tail);
    }
    inc_q[i] = (uint64_t)round_near_i64(inc * 100.0);
  }
  sort_u64(inc_q, scratch, n);
  double nf = (double)n, total = 0.0;
  for (size_t i = 0; i < n; i++) {
    double y = (double)(int64_t)inc_q[i] * 0.01;
    double yp = (y > 0.01) ? y : 0.01;
    sorted_y[i] = yp;
    total += yp;
  }
  double mean = total / nf, inv_mean = 1.0 / mean;
  double gini_num = 0.0, sum_sqrt = 0.0, sum_ln = 0.0, sum_y_lny = 0.0;
  for (size_t i = 0; i < n; i++) {
    double y = sorted_y[i];
    gini_num += (2.0 * (double)(i + 1) - nf - 1.0) * y;
    double r = y * inv_mean;
    sum_sqrt += sqrt(r);
    double lr = log(r);
    sum_ln += lr;
    sum_y_lny += r * lr;
  }
  double avg_sqrt = sum_sqrt / nf;
  size_t i40 = (n * 4) / 10, i50 = n / 2, i90 = (n * 9) / 10;
  double bot40 = 0.0, bot50 = 0.0, top10 = 0.0;
  for (size_t i = 0; i < i40; i++) bot40 += sorted_y[i];
  bot50 = bot40;
  for (size_t i = i40; i < i50; i++) bot50 += sorted_y[i];
  for (size_t i = i90; i < n; i++) top10 += sorted_y[i];
  return (InequalityReport){
      gini_num / (nf * total),
      1.0 - avg_sqrt * avg_sqrt,
      1.0 - exp(sum_ln / nf),
      sum_y_lny / nf,
      -(sum_ln / nf),
      top10 / ((bot40 > 1e-9) ? bot40 : 1e-9),
      bot50 / total,
  };
}

int main(void) {
  uint64_t *inc_q = (uint64_t *)malloc(sizeof(uint64_t) * HOUSEHOLDS);
  uint64_t *scratch = (uint64_t *)malloc(sizeof(uint64_t) * HOUSEHOLDS);
  double *sorted_y = (double *)malloc(sizeof(double) * HOUSEHOLDS);

  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  for (size_t e = 0; e < ECONOMIES; e++) {
    double mu = 9.5 + (double)(e & 7) * 0.15;
    double sig = 0.35 + (double)((e >> 3) & 7) * 0.08;
    double alpha = 1.6 + (double)(e & 3) * 0.45;
    InequalityReport rep = run_economy(
        inc_q, scratch, sorted_y, HOUSEHOLDS, mu, sig, alpha,
        0x8476141000000001ULL + (uint64_t)e * 0x9e3779b97f4a7c15ULL);
    h = fnv_u64(h, quantize_e5(rep.gini));
    h = fnv_u64(h, quantize_e5(rep.atk_half));
    h = fnv_u64(h, quantize_e5(rep.atk_one));
    h = fnv_u64(h, quantize_e5(rep.theil_t));
    h = fnv_u64(h, quantize_e5(rep.theil_l));
    h = fnv_u64(h, quantize_e5(rep.palma));
    h = fnv_u64(h, quantize_e5(rep.lorenz_mid));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0424_inequality_metrics checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(inc_q);
  free(scratch);
  free(sorted_y);
  return 0;
}
