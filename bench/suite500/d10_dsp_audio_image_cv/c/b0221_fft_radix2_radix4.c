#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 4096, LOG2_N = 12, FRAMES = 24 };
static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;
static const double PI = 3.14159265358979323846;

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

static inline uint64_t q_i64(double v, double scale) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = v * scale + f64_of_bits(mb);
  return (uint64_t)(int64_t)(f64_to_bits(sh) - mb);
}

typedef struct {
  size_t n;
  size_t log2_n;
  size_t *bitrev2;
  size_t *bitrev4;
  double *tw_re;
  double *tw_im;
} ComplexPlan;

static void plan_init(ComplexPlan *p, size_t n, size_t log2_n) {
  p->n = n;
  p->log2_n = log2_n;
  p->bitrev2 = (size_t *)malloc(n * sizeof(size_t));
  p->bitrev4 = (size_t *)malloc(n * sizeof(size_t));
  p->tw_re = (double *)malloc(n * sizeof(double));
  p->tw_im = (double *)malloc(n * sizeof(double));
  for (size_t i = 0; i < n; i++) {
    size_t x = i, r = 0;
    for (size_t b = 0; b < log2_n; b++) {
      r = (r << 1) | (x & 1U);
      x >>= 1;
    }
    p->bitrev2[i] = r;
  }
  size_t stages4 = log2_n >> 1;
  for (size_t i = 0; i < n; i++) {
    size_t x = i, r = 0;
    for (size_t b = 0; b < stages4; b++) {
      r = (r << 2) | (x & 3U);
      x >>= 2;
    }
    p->bitrev4[i] = r;
  }
  double inv_n = 1.0 / (double)n;
  double two_pi = 2.0 * PI;
  for (size_t k = 0; k < n; k++) {
    double ang = -two_pi * (double)k * inv_n;
    p->tw_re[k] = cos(ang);
    p->tw_im[k] = sin(ang);
  }
}

static void plan_free(ComplexPlan *p) {
  free(p->bitrev2);
  free(p->bitrev4);
  free(p->tw_re);
  free(p->tw_im);
}

static void permute(const size_t *restrict rev, size_t n, double *restrict re,
                    double *restrict im) {
  for (size_t i = 0; i < n; i++) {
    size_t j = rev[i];
    if (i < j) {
      double tr = re[i], ti = im[i];
      re[i] = re[j];
      im[i] = im[j];
      re[j] = tr;
      im[j] = ti;
    }
  }
}

static void fft_radix2(const ComplexPlan *restrict p, double *restrict re,
                       double *restrict im, bool inverse) {
  size_t n = p->n;
  permute(p->bitrev2, n, re, im);
  const double *restrict tw_re = p->tw_re;
  const double *restrict tw_im = p->tw_im;
  double sign = inverse ? -1.0 : 1.0;
  for (size_t half = 1; half < n; half <<= 1) {
    size_t step = half << 1;
    size_t tw_stride = n / step;
    for (size_t base = 0; base < n; base += step) {
      for (size_t j = 0; j < half; j++) {
        size_t tidx = j * tw_stride;
        double wr = tw_re[tidx];
        double wi = tw_im[tidx] * sign;
        size_t i0 = base + j, i1 = i0 + half;
        double xr = re[i1], xi = im[i1];
        double tr = xr * wr - xi * wi;
        double ti = xr * wi + xi * wr;
        double ur = re[i0], ui = im[i0];
        re[i0] = ur + tr;
        im[i0] = ui + ti;
        re[i1] = ur - tr;
        im[i1] = ui - ti;
      }
    }
  }
  if (inverse) {
    double inv_n = 1.0 / (double)n;
    for (size_t i = 0; i < n; i++) {
      re[i] *= inv_n;
      im[i] *= inv_n;
    }
  }
}

static void fft_radix4(const ComplexPlan *restrict p, double *restrict re,
                       double *restrict im, bool inverse) {
  size_t n = p->n;
  permute(p->bitrev4, n, re, im);
  const double *restrict tw_re = p->tw_re;
  const double *restrict tw_im = p->tw_im;
  double sign = inverse ? -1.0 : 1.0;
  for (size_t m = 1; m < n; m <<= 2) {
    size_t step = m << 2;
    size_t tw_stride = n / step;
    for (size_t base = 0; base < n; base += step) {
      for (size_t j = 0; j < m; j++) {
        size_t k1 = j * tw_stride;
        size_t k2 = k1 << 1;
        size_t k3 = k2 + k1;
        double w1r = tw_re[k1], w1i = tw_im[k1] * sign;
        double w2r = tw_re[k2], w2i = tw_im[k2] * sign;
        double w3r = tw_re[k3], w3i = tw_im[k3] * sign;
        size_t i0 = base + j, i1 = i0 + m, i2 = i1 + m, i3 = i2 + m;
        double a0r = re[i0], a0i = im[i0];
        double a1r = re[i1] * w1r - im[i1] * w1i;
        double a1i = re[i1] * w1i + im[i1] * w1r;
        double a2r = re[i2] * w2r - im[i2] * w2i;
        double a2i = re[i2] * w2i + im[i2] * w2r;
        double a3r = re[i3] * w3r - im[i3] * w3i;
        double a3i = re[i3] * w3i + im[i3] * w3r;
        double t0r = a0r + a2r, t0i = a0i + a2i;
        double t1r = a0r - a2r, t1i = a0i - a2i;
        double t2r = a1r + a3r, t2i = a1i + a3i;
        double t3r = (a1r - a3r) * sign, t3i = (a1i - a3i) * sign;
        re[i0] = t0r + t2r;
        im[i0] = t0i + t2i;
        re[i2] = t0r - t2r;
        im[i2] = t0i - t2i;
        re[i1] = t1r + t3i;
        im[i1] = t1i - t3r;
        re[i3] = t1r - t3i;
        im[i3] = t1i + t3r;
      }
    }
  }
  if (inverse) {
    double inv_n = 1.0 / (double)n;
    for (size_t i = 0; i < n; i++) {
      re[i] *= inv_n;
      im[i] *= inv_n;
    }
  }
}

static void fill_signal(size_t frame, size_t n, double *restrict re, double *restrict im) {
  double phase = (double)(frame * 7U + 1U) * 0.13;
  for (size_t i = 0; i < n; i++) {
    double t = (double)i * 0.015625;
    re[i] = cos(t * 3.0 + phase) + 0.5 * sin(t * 11.0 - phase);
    im[i] = 0.25 * sin(t * 5.0 + phase * 0.5) - 0.125 * cos(t * 17.0);
  }
}

static double spectrum_energy(const double *restrict re, const double *restrict im, size_t n) {
  double acc = 0.0;
  for (size_t i = 0; i < n; i++) acc += re[i] * re[i] + im[i] * im[i];
  return acc;
}

int main(void) {
  uint64_t t0 = clock_ns();
  ComplexPlan plan;
  plan_init(&plan, N, LOG2_N);
  double *r2_re = (double *)malloc(N * sizeof(double));
  double *r2_im = (double *)malloc(N * sizeof(double));
  double *r4_re = (double *)malloc(N * sizeof(double));
  double *r4_im = (double *)malloc(N * sizeof(double));
  double *src_re = (double *)malloc(N * sizeof(double));
  double *src_im = (double *)malloc(N * sizeof(double));
  uint64_t h = FNV_OFFSET;
  for (size_t f = 0; f < FRAMES; f++) {
    fill_signal(f, N, src_re, src_im);
    memcpy(r2_re, src_re, N * sizeof(double));
    memcpy(r2_im, src_im, N * sizeof(double));
    memcpy(r4_re, src_re, N * sizeof(double));
    memcpy(r4_im, src_im, N * sizeof(double));
    fft_radix2(&plan, r2_re, r2_im, false);
    fft_radix4(&plan, r4_re, r4_im, false);
    double e2 = spectrum_energy(r2_re, r2_im, N);
    double e4 = spectrum_energy(r4_re, r4_im, N);
    double max_spec_diff = 0.0;
    for (size_t i = 0; i < N; i++) {
      double d = fabs(r2_re[i] - r4_re[i]) + fabs(r2_im[i] - r4_im[i]);
      if (d > max_spec_diff) max_spec_diff = d;
    }
    fft_radix2(&plan, r2_re, r2_im, true);
    fft_radix4(&plan, r4_re, r4_im, true);
    double max_rt = 0.0;
    for (size_t i = 0; i < N; i++) {
      double d = fabs(r2_re[i] - src_re[i]) + fabs(r4_im[i] - src_im[i]);
      if (d > max_rt) max_rt = d;
    }
    uint64_t ok = (max_spec_diff < 1e-8 && max_rt < 1e-9) ? 1ULL : 0ULL;
    uint64_t q2 = q_i64(e2, 100.0);
    uint64_t q4 = q_i64(e4, 100.0);
    uint64_t qbin = q_i64(r2_re[(f * 37U) % N] + r4_im[(f * 53U) % N], 10000.0);
    h = (h ^ q2 ^ q4 ^ qbin ^ ok) * FNV_PRIME;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0221_fft_radix2_radix4 checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(r2_re);
  free(r2_im);
  free(r4_re);
  free(r4_im);
  free(src_re);
  free(src_im);
  plan_free(&plan);
  return 0;
}
