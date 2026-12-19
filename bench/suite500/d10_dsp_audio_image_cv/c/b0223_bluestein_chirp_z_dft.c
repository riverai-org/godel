#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static void fft_pow2(size_t m, const size_t *restrict bitrev, const double *restrict tw_re,
                     const double *restrict tw_im, double *restrict re, double *restrict im,
                     bool inverse) {
  for (size_t i = 0; i < m; i++) {
    size_t j = bitrev[i];
    if (i < j) {
      double tr = re[i], ti = im[i];
      re[i] = re[j];
      im[i] = im[j];
      re[j] = tr;
      im[j] = ti;
    }
  }
  double sign = inverse ? -1.0 : 1.0;
  for (size_t half = 1; half < m; half <<= 1) {
    size_t step = half << 1;
    size_t stride = m / step;
    for (size_t base = 0; base < m; base += step) {
      for (size_t j = 0; j < half; j++) {
        size_t tidx = j * stride;
        double wr = tw_re[tidx], wi = tw_im[tidx] * sign;
        size_t i0 = base + j, i1 = i0 + half;
        double tr = re[i1] * wr - im[i1] * wi;
        double ti = re[i1] * wi + im[i1] * wr;
        re[i1] = re[i0] - tr;
        im[i1] = im[i0] - ti;
        re[i0] += tr;
        im[i0] += ti;
      }
    }
  }
  if (inverse) {
    double inv_m = 1.0 / (double)m;
    for (size_t i = 0; i < m; i++) {
      re[i] *= inv_m;
      im[i] *= inv_m;
    }
  }
}

typedef struct {
  size_t n;
  size_t m;
  size_t *bitrev;
  double *tw_re;
  double *tw_im;
  double *chirp_re;
  double *chirp_im;
  double *bfft_re;
  double *bfft_im;
} BluesteinPlan;

static void bplan_init(BluesteinPlan *p, size_t n) {
  size_t m = 1, log2_m = 0;
  while (m < 2U * n - 1U) {
    m <<= 1;
    log2_m++;
  }
  p->n = n;
  p->m = m;
  p->bitrev = (size_t *)malloc(m * sizeof(size_t));
  p->tw_re = (double *)malloc(m * sizeof(double));
  p->tw_im = (double *)malloc(m * sizeof(double));
  p->chirp_re = (double *)malloc(n * sizeof(double));
  p->chirp_im = (double *)malloc(n * sizeof(double));
  p->bfft_re = (double *)calloc(m, sizeof(double));
  p->bfft_im = (double *)calloc(m, sizeof(double));
  for (size_t i = 0; i < m; i++) {
    size_t x = i, r = 0;
    for (size_t b = 0; b < log2_m; b++) {
      r = (r << 1) | (x & 1U);
      x >>= 1;
    }
    p->bitrev[i] = r;
  }
  double inv_m = 1.0 / (double)m;
  for (size_t k = 0; k < m; k++) {
    double ang = -2.0 * PI * (double)k * inv_m;
    p->tw_re[k] = cos(ang);
    p->tw_im[k] = sin(ang);
  }
  size_t two_n = 2U * n;
  double inv_n = 1.0 / (double)n;
  for (size_t k = 0; k < n; k++) {
    size_t sq = (k * k) % two_n;
    double ang = PI * (double)sq * inv_n;
    p->chirp_re[k] = cos(ang);
    p->chirp_im[k] = -sin(ang);
  }
  p->bfft_re[0] = p->chirp_re[0];
  p->bfft_im[0] = -p->chirp_im[0];
  for (size_t k = 1; k < n; k++) {
    p->bfft_re[k] = p->chirp_re[k];
    p->bfft_im[k] = -p->chirp_im[k];
    p->bfft_re[m - k] = p->chirp_re[k];
    p->bfft_im[m - k] = -p->chirp_im[k];
  }
  fft_pow2(m, p->bitrev, p->tw_re, p->tw_im, p->bfft_re, p->bfft_im, false);
}

static void bplan_free(BluesteinPlan *p) {
  free(p->bitrev);
  free(p->tw_re);
  free(p->tw_im);
  free(p->chirp_re);
  free(p->chirp_im);
  free(p->bfft_re);
  free(p->bfft_im);
}

static void bplan_dft(const BluesteinPlan *restrict p, const double *restrict in_re,
                      const double *restrict in_im, double *restrict out_re,
                      double *restrict out_im, double *restrict a_re, double *restrict a_im,
                      bool inverse) {
  size_t n = p->n, m = p->m;
  memset(a_re, 0, m * sizeof(double));
  memset(a_im, 0, m * sizeof(double));
  double sign = inverse ? -1.0 : 1.0;
  for (size_t k = 0; k < n; k++) {
    double xr = in_re[k], xi = in_im[k] * sign;
    double cr = p->chirp_re[k], ci = p->chirp_im[k];
    a_re[k] = xr * cr - xi * ci;
    a_im[k] = xr * ci + xi * cr;
  }
  fft_pow2(m, p->bitrev, p->tw_re, p->tw_im, a_re, a_im, false);
  for (size_t k = 0; k < m; k++) {
    double ar = a_re[k], ai = a_im[k];
    double br = p->bfft_re[k], bi = p->bfft_im[k];
    a_re[k] = ar * br - ai * bi;
    a_im[k] = ar * bi + ai * br;
  }
  fft_pow2(m, p->bitrev, p->tw_re, p->tw_im, a_re, a_im, true);
  double scale = inverse ? (1.0 / (double)n) : 1.0;
  for (size_t k = 0; k < n; k++) {
    double ar = a_re[k], ai = a_im[k];
    double cr = p->chirp_re[k], ci = p->chirp_im[k];
    out_re[k] = (ar * cr - ai * ci) * scale;
    out_im[k] = (ar * ci + ai * cr) * scale * sign;
  }
}

static uint64_t run_prime_batch(size_t n, size_t reps, uint64_t h) {
  BluesteinPlan plan;
  bplan_init(&plan, n);
  double *src_re = (double *)malloc(n * sizeof(double));
  double *src_im = (double *)malloc(n * sizeof(double));
  double *spec_re = (double *)malloc(n * sizeof(double));
  double *spec_im = (double *)malloc(n * sizeof(double));
  double *rec_re = (double *)malloc(n * sizeof(double));
  double *rec_im = (double *)malloc(n * sizeof(double));
  double *ws_re = (double *)malloc(plan.m * sizeof(double));
  double *ws_im = (double *)malloc(plan.m * sizeof(double));
  for (size_t r = 0; r < reps; r++) {
    double ph = (double)(r * 13U + 5U) * 0.11;
    for (size_t i = 0; i < n; i++) {
      double t = (double)i * 0.03125;
      src_re[i] = cos(t * 5.0 + ph) + 0.4 * sin(t * 19.0);
      src_im[i] = 0.3 * sin(t * 7.0 - ph);
    }
    bplan_dft(&plan, src_re, src_im, spec_re, spec_im, ws_re, ws_im, false);
    double energy = 0.0;
    for (size_t i = 0; i < n; i++) energy += spec_re[i] * spec_re[i] + spec_im[i] * spec_im[i];
    bplan_dft(&plan, spec_re, spec_im, rec_re, rec_im, ws_re, ws_im, true);
    double max_err = 0.0;
    for (size_t i = 0; i < n; i++) {
      double d = fabs(rec_re[i] - src_re[i]) + fabs(rec_im[i] - src_im[i]);
      if (d > max_err) max_err = d;
    }
    uint64_t ok = (max_err < 1e-8) ? 1ULL : 0ULL;
    double peak = spec_re[(r * 29U) % n] + spec_im[(r * 41U) % n];
    h = (h ^ q_i64(energy, 100.0) ^ q_i64(peak, 1000.0) ^ ok) * FNV_PRIME;
  }
  free(src_re);
  free(src_im);
  free(spec_re);
  free(spec_im);
  free(rec_re);
  free(rec_im);
  free(ws_re);
  free(ws_im);
  bplan_free(&plan);
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  h = run_prime_batch(1009U, 14U, h);
  h = run_prime_batch(1511U, 12U, h);
  h = run_prime_batch(2003U, 10U, h);
  uint64_t t1 = clock_ns();
  printf("RESULT b0223_bluestein_chirp_z_dft checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
