#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { M = 192, N = 144, MN = 27648, ROUNDS = 4 };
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

static inline uint64_t quantize_e4(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  const double magic = f64_of_bits(magic_bits);
  double sh = v * 10000.0 + magic;
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline void givens_cs(double a, double b, double *c, double *s) {
  double aa = fabs(a), ab = fabs(b);
  if (ab == 0.0) {
    *c = 1.0; *s = 0.0;
  } else if (ab > aa) {
    double t = a / b;
    *s = 1.0 / sqrt(1.0 + t * t);
    *c = (*s) * t;
  } else {
    double t = b / a;
    *c = 1.0 / sqrt(1.0 + t * t);
    *s = (*c) * t;
  }
}

static void init_rect(double *restrict a, size_t m, size_t n, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < m; i++) {
    for (size_t j = 0; j < n; j++) {
      rng = splitmix64(rng);
      double base = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.0025;
      a[i * n + j] = (i == j) ? (4.0 + (double)j * 0.02 + base) : base;
    }
  }
}

static void golub_kahan_bidiag(double *restrict a, double *restrict d, double *restrict e,
                               double *restrict v, size_t m, size_t n) {
  for (size_t k = 0; k < n; k++) {
    double s2 = 0.0;
    for (size_t i = k; i < m; i++) {
      double x = a[i * n + k];
      s2 += x * x;
    }
    double nrm = sqrt(s2);
    if (nrm > 0.0) {
      double x0 = a[k * n + k];
      double alpha = (x0 >= 0.0) ? -nrm : nrm;
      double v0 = x0 - alpha;
      v[k] = 1.0;
      double inv_v0 = (v0 != 0.0) ? (1.0 / v0) : 0.0;
      for (size_t r = k + 1; r < m; r++) v[r] = a[r * n + k] * inv_v0;
      double vn2 = 0.0;
      for (size_t r = k; r < m; r++) vn2 += v[r] * v[r];
      double beta = (vn2 != 0.0) ? (2.0 / vn2) : 0.0;
      d[k] = alpha;
      a[k * n + k] = alpha;
      for (size_t r = k + 1; r < m; r++) a[r * n + k] = 0.0;
      for (size_t j = k + 1; j < n; j++) {
        double dot = 0.0;
        for (size_t r = k; r < m; r++) dot += v[r] * a[r * n + j];
        double tau = beta * dot;
        for (size_t r = k; r < m; r++) a[r * n + j] -= tau * v[r];
      }
    } else {
      d[k] = 0.0;
    }
    if (k + 1 < n) {
      double *rk = a + k * n;
      double r2 = 0.0;
      for (size_t c = k + 1; c < n; c++) r2 += rk[c] * rk[c];
      double rnrm = sqrt(r2);
      if (rnrm > 0.0) {
        double y0 = rk[k + 1];
        double ralpha = (y0 >= 0.0) ? -rnrm : rnrm;
        double u0 = y0 - ralpha;
        v[k + 1] = 1.0;
        double inv_u0 = (u0 != 0.0) ? (1.0 / u0) : 0.0;
        for (size_t c = k + 2; c < n; c++) v[c] = rk[c] * inv_u0;
        double un2 = 0.0;
        for (size_t c = k + 1; c < n; c++) un2 += v[c] * v[c];
        double rbeta = (un2 != 0.0) ? (2.0 / un2) : 0.0;
        e[k] = ralpha;
        rk[k + 1] = ralpha;
        for (size_t c = k + 2; c < n; c++) rk[c] = 0.0;
        for (size_t ii = k + 1; ii < m; ii++) {
          double *rii = a + ii * n;
          double dot = 0.0;
          for (size_t c = k + 1; c < n; c++) dot += rii[c] * v[c];
          double tau = rbeta * dot;
          for (size_t c = k + 1; c < n; c++) rii[c] -= tau * v[c];
        }
      } else {
        e[k] = 0.0;
      }
    } else {
      e[k] = 0.0;
    }
  }
}

static void bidiag_svd_sweeps(double *restrict d, double *restrict e, size_t n) {
  for (int sw = 0; sw < 40; sw++) {
    double dm1 = d[n - 2], dm = d[n - 1], em1 = e[n - 2];
    double t11 = dm1 * dm1 + ((n >= 3) ? e[n - 3] * e[n - 3] : 0.0);
    double t22 = dm * dm + em1 * em1;
    double t12 = dm1 * em1;
    double delta = 0.5 * (t11 - t22);
    double sign_d = (delta >= 0.0) ? 1.0 : -1.0;
    double denom = delta + sign_d * sqrt(delta * delta + t12 * t12);
    double mu = t22 - ((denom != 0.0) ? (t12 * t12) / denom : 0.0);
    double y = d[0] * d[0] - mu;
    double z = d[0] * e[0];
    for (size_t k = 0; k < n - 1; k++) {
      double cr, sr;
      givens_cs(y, z, &cr, &sr);
      if (k > 0) e[k - 1] = cr * y + sr * z;
      double dk = d[k], ek = e[k], dk1 = d[k + 1];
      d[k] = cr * dk + sr * ek;
      e[k] = -sr * dk + cr * ek;
      double bulge = sr * dk1;
      d[k + 1] = cr * dk1;
      double cl, sl;
      givens_cs(d[k], bulge, &cl, &sl);
      d[k] = cl * d[k] + sl * bulge;
      double ek_new = cl * e[k] + sl * d[k + 1];
      d[k + 1] = -sl * e[k] + cl * d[k + 1];
      e[k] = ek_new;
      if (k + 1 < n - 1) {
        double ek1 = e[k + 1];
        y = e[k];
        z = sl * ek1;
        e[k + 1] = cl * ek1;
      }
    }
  }
  for (size_t i = 0; i < n; i++) d[i] = fabs(d[i]);
  for (size_t i = 1; i < n; i++) {
    double key = d[i];
    size_t j = i;
    while (j > 0 && d[j - 1] > key) { d[j] = d[j - 1]; j--; }
    d[j] = key;
  }
}

int main(void) {
  double *a = (double *)calloc(MN, sizeof(double));
  double *d = (double *)calloc(N, sizeof(double));
  double *e = (double *)calloc(N, sizeof(double));
  double *v = (double *)calloc(M, sizeof(double));
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t rd = 0; rd < ROUNDS; rd++) {
    init_rect(a, M, N, 0x409b1d1000000001ULL + (uint64_t)rd * 0x9e3779b97f4a7c15ULL);
    double sq_a = 0.0;
    for (size_t i = 0; i < MN; i++) sq_a += a[i] * a[i];
    double frob_a = sqrt(sq_a);
    golub_kahan_bidiag(a, d, e, v, M, N);
    double sq_b = 0.0;
    for (size_t i = 0; i < N; i++) sq_b += d[i] * d[i];
    for (size_t i = 0; i < N - 1; i++) sq_b += e[i] * e[i];
    double frob_b = sqrt(sq_b);
    bidiag_svd_sweeps(d, e, N);
    h = fnv_u64(h, quantize_e4(fabs(frob_a - frob_b) * 1000.0));
    h = fnv_u64(h, quantize_e4(frob_b));
    for (size_t i = 0; i < N; i++) h = fnv_u64(h, quantize_e4(d[i]));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0203_golub_kahan_bidiag checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(a); free(d); free(e); free(v);
  return 0;
}
