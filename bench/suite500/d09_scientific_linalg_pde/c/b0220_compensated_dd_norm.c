#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 65536, ROUNDS = 20 };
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

static inline uint64_t quantize_e6(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  double sh = v * 1000000.0 + f64_of_bits(magic_bits);
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

#pragma STDC FP_CONTRACT OFF
static inline void two_sum(double a, double b, double *s, double *e) {
  double ss = a + b, v = ss - a;
  *s = ss;
  *e = (a - (ss - v)) + (b - v);
}

static inline void two_prod(double a, double b, double *p, double *e) {
  double pp = a * b;
  double a_hi = f64_of_bits(f64_to_bits(a) & 0xfffffffff8000000ULL);
  double a_lo = a - a_hi;
  double b_hi = f64_of_bits(f64_to_bits(b) & 0xfffffffff8000000ULL);
  double b_lo = b - b_hi;
  *p = pp;
  *e = ((a_hi * b_hi - pp) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
}

static double neumaier_sum(const double *restrict xs, size_t n) {
  double s = 0.0, c = 0.0;
  for (size_t i = 0; i < n; i++) {
    double x = xs[i], t = s + x;
    c += (fabs(s) >= fabs(x)) ? ((s - t) + x) : ((x - t) + s);
    s = t;
  }
  return s + c;
}

static double dot2_compensated(const double *restrict a, const double *restrict b, size_t n) {
  double hi = 0.0, lo = 0.0;
  for (size_t i = 0; i < n; i++) {
    double p, q, s, e, h2, l2;
    two_prod(a[i], b[i], &p, &q);
    two_sum(hi, p, &s, &e);
    two_sum(s, lo + (e + q), &h2, &l2);
    hi = h2; lo = l2;
  }
  return hi + lo;
}

static double norm2_compensated(const double *restrict a, size_t n) {
  double hi = 0.0, lo = 0.0;
  for (size_t i = 0; i < n; i++) {
    double x = a[i], p, q, s, e, h2, l2;
    two_prod(x, x, &p, &q);
    two_sum(hi, p, &s, &e);
    two_sum(s, lo + (e + q), &h2, &l2);
    hi = h2; lo = l2;
  }
  double v = hi + lo;
  return (v > 0.0) ? sqrt(v) : 0.0;
}

int main(void) {
  double *a = (double *)calloc(N, sizeof(double));
  double *b = (double *)calloc(N, sizeof(double));
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t rd = 0; rd < ROUNDS; rd++) {
    uint64_t rng = 0x449dd00000000001ULL + (uint64_t)rd * 0x9e3779b97f4a7c15ULL;
    for (size_t k = 0; k < N / 2; k++) {
      rng = splitmix64(rng);
      double big = 1.0e5 + (double)(int64_t)(rng & 4095ULL) * 0.25;
      rng = splitmix64(rng);
      double tiny = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 1.0e-7;
      rng = splitmix64(rng);
      double bv = 1.0 + (double)(int64_t)(rng & 255ULL) * 0.01;
      a[2 * k] = big + tiny; a[2 * k + 1] = -big + tiny;
      b[2 * k] = bv; b[2 * k + 1] = bv;
    }
    h = fnv_u64(h, quantize_e6(neumaier_sum(a, N)));
    h = fnv_u64(h, quantize_e6(dot2_compensated(a, b, N)));
    h = fnv_u64(h, quantize_e6(norm2_compensated(a, N) * 0.0001));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0220_compensated_dd_norm checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(a); free(b);
  return 0;
}
