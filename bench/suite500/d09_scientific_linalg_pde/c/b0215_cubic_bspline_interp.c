#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_KNOTS = 2048, N_QUERIES = 131072, ROUNDS = 4 };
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

static inline int64_t round_nearest_i64(double x) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  double sh = x + f64_of_bits(magic_bits);
  return (int64_t)(f64_to_bits(sh) - magic_bits);
}

static inline uint64_t quantize_e5(double v) { return (uint64_t)round_nearest_i64(v * 100000.0); }
static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static void fit_spline(const double *restrict xs, const double *restrict ys,
                       double *restrict a, double *restrict b, double *restrict c,
                       double *restrict d, size_t n) {
  double h[N_KNOTS], alpha[N_KNOTS], l[N_KNOTS], mu[N_KNOTS], z[N_KNOTS];
  memcpy(a, ys, n * sizeof(double));
  for (size_t i = 0; i < n - 1; i++) h[i] = xs[i + 1] - xs[i];
  alpha[0] = 0.0; alpha[n - 1] = 0.0;
  for (size_t i = 1; i < n - 1; i++)
    alpha[i] = 3.0 * (a[i + 1] - a[i]) / h[i] - 3.0 * (a[i] - a[i - 1]) / h[i - 1];
  l[0] = 1.0; mu[0] = 0.0; z[0] = 0.0;
  for (size_t i = 1; i < n - 1; i++) {
    l[i] = 2.0 * (xs[i + 1] - xs[i - 1]) - h[i - 1] * mu[i - 1];
    mu[i] = h[i] / l[i];
    z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
  }
  c[n - 1] = 0.0; b[n - 1] = 0.0; d[n - 1] = 0.0;
  for (size_t rev = 0; rev < n - 1; rev++) {
    size_t j = n - 2 - rev;
    c[j] = z[j] - mu[j] * c[j + 1];
    b[j] = (a[j + 1] - a[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0;
    d[j] = (c[j + 1] - c[j]) / (3.0 * h[j]);
  }
}

static inline void eval_spline(const double *restrict xs, const double *restrict a,
                               const double *restrict b, const double *restrict c,
                               const double *restrict d, size_t n, double x,
                               double *ov, double *od) {
  size_t lo = 0, hi = n - 2;
  for (int it = 0; it < 16 && lo < hi; it++) {
    size_t mid = (lo + hi + 1) / 2;
    if (xs[mid] <= x) lo = mid; else hi = mid - 1;
  }
  double dx = x - xs[lo];
  *ov = a[lo] + dx * (b[lo] + dx * (c[lo] + dx * d[lo]));
  *od = b[lo] + dx * (2.0 * c[lo] + 3.0 * dx * d[lo]);
}

static inline double eval_bspline(const double *restrict ctrl, double t, size_t n) {
  int64_t ki = round_nearest_i64(t - 0.5);
  size_t seg = (ki < 0) ? 0 : (((size_t)ki + 3 >= n) ? (n - 4) : (size_t)ki);
  double u = t - (double)seg, u2 = u * u, u3 = u2 * u, om = 1.0 - u;
  double w0 = (om * om * om) / 6.0;
  double w1 = (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0;
  double w2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0;
  double w3 = u3 / 6.0;
  return w0 * ctrl[seg] + w1 * ctrl[seg + 1] + w2 * ctrl[seg + 2] + w3 * ctrl[seg + 3];
}

int main(void) {
  double *xs = (double *)calloc(N_KNOTS, sizeof(double));
  double *ys = (double *)calloc(N_KNOTS, sizeof(double));
  double *a = (double *)calloc(N_KNOTS, sizeof(double));
  double *b = (double *)calloc(N_KNOTS, sizeof(double));
  double *c = (double *)calloc(N_KNOTS, sizeof(double));
  double *d = (double *)calloc(N_KNOTS, sizeof(double));
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t rd = 0; rd < ROUNDS; rd++) {
    double phase = (double)rd * 0.35, pos = 0.0;
    for (size_t i = 0; i < N_KNOTS; i++) {
      xs[i] = pos;
      ys[i] = sin(0.8 * pos + phase) + 0.35 * cos(2.3 * pos - phase);
      pos += 0.008 + 0.002 * (double)((i * 7 + 3) % 5) * 0.25;
    }
    fit_spline(xs, ys, a, b, c, d, N_KNOTS);
    double q_scale = xs[N_KNOTS - 1] / (double)N_QUERIES;
    double b_scale = (double)(N_KNOTS - 4) / (double)N_QUERIES;
    double sv = 0.0, sd = 0.0, sb = 0.0;
    for (size_t q = 0; q < N_QUERIES; q++) {
      double qf = (double)q, v, dv;
      eval_spline(xs, a, b, c, d, N_KNOTS, qf * q_scale, &v, &dv);
      sv += v; sd += dv; sb += eval_bspline(ys, qf * b_scale, N_KNOTS);
    }
    h = fnv_u64(h, quantize_e5(sv * 0.001));
    h = fnv_u64(h, quantize_e5(sd * 0.001));
    h = fnv_u64(h, quantize_e5(sb * 0.001));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0215_cubic_bspline_interp checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(xs); free(ys); free(a); free(b); free(c); free(d);
  return 0;
}
