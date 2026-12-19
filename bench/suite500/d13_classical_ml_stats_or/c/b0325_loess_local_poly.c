#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N 6144
#define SPAN_K 128
#define ROBUST_PASSES 3

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline double u_sym(uint64_t r) {
  int64_t s = (int64_t)((r >> 16) & 0x7fffffffULL) - 1073741824LL;
  return (double)s * (1.0 / 1073741824.0);
}

static inline uint64_t quantize_1e4(double x) {
  const double MAGIC_ROUND = 6755399441055744.0;
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double sh = x * 10000.0 + MAGIC_ROUND;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  return bits - MAGIC_BITS;
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

static inline double solve_3x3_c0(double a00, double a01, double a02, double a11, double a12,
                                  double a22, double b0, double b1, double b2) {
  double c00 = a11 * a22 - a12 * a12, c01 = a12 * a02 - a01 * a22, c02 = a01 * a12 - a11 * a02;
  double det = a00 * c00 + a01 * c01 + a02 * c02;
  if (fabs(det) < 1e-18) return b0 / (a00 + 1e-12);
  return (b0 * c00 + b1 * c01 + b2 * c02) / det;
}

static void heap_sort_f64(double *restrict a, size_t n) {
  for (size_t rev = 0; rev < (n >> 1); rev++) {
    size_t root = (n >> 1) - 1 - rev;
    for (;;) {
      size_t l = (root << 1) + 1;
      if (l >= n) break;
      size_t r = l + 1;
      size_t best = (r < n && a[r] > a[l]) ? r : l;
      if (a[root] >= a[best]) break;
      double t = a[root]; a[root] = a[best]; a[best] = t;
      root = best;
    }
  }
  for (size_t rev = 0; rev + 1 < n; rev++) {
    size_t end = n - 1 - rev;
    double t = a[0]; a[0] = a[end]; a[end] = t;
    size_t root = 0;
    for (;;) {
      size_t l = (root << 1) + 1;
      if (l >= end) break;
      size_t r = l + 1;
      size_t best = (r < end && a[r] > a[l]) ? r : l;
      if (a[root] >= a[best]) break;
      double v = a[root]; a[root] = a[best]; a[best] = v;
      root = best;
    }
  }
}

static void loess_pass(const double *restrict x, const double *restrict y,
                       const double *restrict rw, double *restrict yhat) {
  size_t left = 0, right = SPAN_K - 1;
  for (size_t i = 0; i < N; i++) {
    double xi = x[i];
    while (right + 1 < N && x[right + 1] - xi < xi - x[left]) { left++; right++; }
    double dl = xi - x[left], dr = x[right] - xi;
    double inv_d = 1.0 / ((dl > dr ? dl : dr) + 1e-12);
    double s0 = 1e-12, s1 = 0.0, s2 = 1e-12, s3 = 0.0, s4 = 1e-12;
    double t0 = 0.0, t1 = 0.0, t2 = 0.0;
    for (size_t j = left; j <= right; j++) {
      double dx = x[j] - xi, u = fabs(dx) * inv_d, om = 1.0 - u * u * u;
      double wt = om * om * om * rw[j], wx = wt * dx, wx2 = wx * dx, yj = y[j];
      s0 += wt; s1 += wx; s2 += wx2; s3 += wx2 * dx; s4 += wx2 * dx * dx;
      t0 += wt * yj; t1 += wx * yj; t2 += wx2 * yj;
    }
    yhat[i] = solve_3x3_c0(s0, s1, s2, s2, s3, s4, t0, t1, t2);
  }
}

int main(void) {
  double *x = (double *)malloc(N * sizeof(double));
  double *y = (double *)malloc(N * sizeof(double));
  double *truth = (double *)malloc(N * sizeof(double));
  double *rw = (double *)malloc(N * sizeof(double));
  double *yhat = (double *)malloc(N * sizeof(double));
  double *abs_r = (double *)malloc(N * sizeof(double));
  uint64_t rng = 0x064910e500112233ULL;
  for (size_t i = 0; i < N; i++) {
    double xi = (double)i * (12.0 / (double)N);
    double clean = sin(xi) + 0.4 * sin(2.5 * xi) + 0.05 * xi * xi;
    rng = splitmix64(rng);
    double noise = (i % 17 == 0) ? u_sym(rng) * 8.0 : u_sym(rng) * 0.35;
    x[i] = xi; truth[i] = clean; y[i] = clean + noise; rw[i] = 1.0;
  }

  uint64_t t0 = clock_ns();
  for (size_t pass = 0; pass <= ROBUST_PASSES; pass++) {
    loess_pass(x, y, rw, yhat);
    if (pass < ROBUST_PASSES) {
      for (size_t i = 0; i < N; i++) abs_r[i] = fabs(y[i] - yhat[i]);
      heap_sort_f64(abs_r, N);
      double inv_s = 1.0 / (6.0 * abs_r[N >> 1] + 1e-12);
      for (size_t i = 0; i < N; i++) {
        double u = fabs(y[i] - yhat[i]) * inv_s;
        if (u >= 1.0) rw[i] = 0.0;
        else { double t = 1.0 - u * u; rw[i] = t * t; }
      }
    }
  }
  double mse = 0.0, sum_y = 0.0;
  for (size_t i = 0; i < N; i++) { double d = yhat[i] - truth[i]; mse += d * d; sum_y += yhat[i]; }
  mse /= (double)N;
  uint64_t t1 = clock_ns();

  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = fnv_mix(checksum, quantize_1e4(mse * 1000.0));
  checksum = fnv_mix(checksum, quantize_1e4(sum_y));
  printf("RESULT b0325_loess_local_poly checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(x); free(y); free(truth); free(rw); free(yhat); free(abs_r);
  return 0;
}
