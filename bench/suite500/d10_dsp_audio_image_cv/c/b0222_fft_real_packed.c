#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 8192, HALF_N = 4096, LOG2_HALF = 12, FRAMES = 40 };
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
  size_t half;
  size_t *bitrev;
  double *tw_re;
  double *tw_im;
  double *pack_re;
  double *pack_im;
} RealFftPlan;

static void rplan_init(RealFftPlan *p, size_t n, size_t log2_half) {
  size_t half = n >> 1;
  p->n = n;
  p->half = half;
  p->bitrev = (size_t *)malloc(half * sizeof(size_t));
  p->tw_re = (double *)malloc(half * sizeof(double));
  p->tw_im = (double *)malloc(half * sizeof(double));
  p->pack_re = (double *)malloc(half * sizeof(double));
  p->pack_im = (double *)malloc(half * sizeof(double));
  for (size_t i = 0; i < half; i++) {
    size_t x = i, r = 0;
    for (size_t b = 0; b < log2_half; b++) {
      r = (r << 1) | (x & 1U);
      x >>= 1;
    }
    p->bitrev[i] = r;
  }
  double inv_h = 1.0 / (double)half;
  double inv_n = 1.0 / (double)n;
  for (size_t k = 0; k < half; k++) {
    double a1 = -2.0 * PI * (double)k * inv_h;
    p->tw_re[k] = cos(a1);
    p->tw_im[k] = sin(a1);
    double a2 = -2.0 * PI * (double)k * inv_n;
    p->pack_re[k] = cos(a2);
    p->pack_im[k] = sin(a2);
  }
}

static void rplan_free(RealFftPlan *p) {
  free(p->bitrev);
  free(p->tw_re);
  free(p->tw_im);
  free(p->pack_re);
  free(p->pack_im);
}

static void cfft(const RealFftPlan *restrict p, double *restrict re, double *restrict im,
                 bool inverse) {
  size_t half = p->half;
  const size_t *restrict bitrev = p->bitrev;
  for (size_t i = 0; i < half; i++) {
    size_t j = bitrev[i];
    if (i < j) {
      double tr = re[i], ti = im[i];
      re[i] = re[j];
      im[i] = im[j];
      re[j] = tr;
      im[j] = ti;
    }
  }
  const double *restrict tw_re = p->tw_re;
  const double *restrict tw_im = p->tw_im;
  double sign = inverse ? -1.0 : 1.0;
  for (size_t m = 1; m < half; m <<= 1) {
    size_t step = m << 1;
    size_t tw_stride = half / step;
    for (size_t base = 0; base < half; base += step) {
      for (size_t j = 0; j < m; j++) {
        size_t tidx = j * tw_stride;
        double wr = tw_re[tidx], wi = tw_im[tidx] * sign;
        size_t i0 = base + j, i1 = i0 + m;
        double xr = re[i1], xi = im[i1];
        double tr = xr * wr - xi * wi;
        double ti = xr * wi + xi * wr;
        re[i1] = re[i0] - tr;
        im[i1] = im[i0] - ti;
        re[i0] += tr;
        im[i0] += ti;
      }
    }
  }
  if (inverse) {
    double inv_h = 1.0 / (double)half;
    for (size_t i = 0; i < half; i++) {
      re[i] *= inv_h;
      im[i] *= inv_h;
    }
  }
}

static void rfft(const RealFftPlan *restrict p, const double *restrict src, double *restrict c_re,
                 double *restrict c_im, double *restrict out_re, double *restrict out_im) {
  size_t half = p->half;
  for (size_t i = 0; i < half; i++) {
    c_re[i] = src[i << 1];
    c_im[i] = src[(i << 1) + 1U];
  }
  cfft(p, c_re, c_im, false);
  out_re[0] = c_re[0] + c_im[0];
  out_im[0] = 0.0;
  out_re[half] = c_re[0] - c_im[0];
  out_im[half] = 0.0;
  size_t qtr = half >> 1;
  const double *restrict pack_re = p->pack_re;
  const double *restrict pack_im = p->pack_im;
  for (size_t k = 1; k < qtr; k++) {
    size_t nk = half - k;
    double zr = c_re[k], zi = c_im[k];
    double czr = c_re[nk], czi = -c_im[nk];
    double er = 0.5 * (zr + czr), ei = 0.5 * (zi + czi);
    double or_ = 0.5 * (zi - czi), oi = 0.5 * (czr - zr);
    double wr = pack_re[k], wi = pack_im[k];
    double tr = or_ * wr - oi * wi;
    double ti = or_ * wi + oi * wr;
    out_re[k] = er + tr;
    out_im[k] = ei + ti;
    out_re[nk] = er - tr;
    out_im[nk] = ti - ei;
  }
  out_re[qtr] = c_re[qtr];
  out_im[qtr] = -c_im[qtr];
}

static void irfft(const RealFftPlan *restrict p, const double *restrict in_re,
                  const double *restrict in_im, double *restrict c_re, double *restrict c_im,
                  double *restrict dst) {
  size_t half = p->half;
  c_re[0] = 0.5 * (in_re[0] + in_re[half]);
  c_im[0] = 0.5 * (in_re[0] - in_re[half]);
  size_t qtr = half >> 1;
  const double *restrict pack_re = p->pack_re;
  const double *restrict pack_im = p->pack_im;
  for (size_t k = 1; k < qtr; k++) {
    size_t nk = half - k;
    double xr = in_re[k], xi = in_im[k];
    double ycr = in_re[nk], yci = -in_im[nk];
    double er = 0.5 * (xr + ycr), ei = 0.5 * (xi + yci);
    double dr = 0.5 * (xr - ycr), di = 0.5 * (xi - yci);
    double wr = pack_re[k], wi = -pack_im[k];
    double or_ = dr * wr - di * wi;
    double oi = dr * wi + di * wr;
    c_re[k] = er - oi;
    c_im[k] = ei + or_;
    c_re[nk] = er + oi;
    c_im[nk] = or_ - ei;
  }
  c_re[qtr] = in_re[qtr];
  c_im[qtr] = -in_im[qtr];
  cfft(p, c_re, c_im, true);
  for (size_t i = 0; i < half; i++) {
    dst[i << 1] = c_re[i];
    dst[(i << 1) + 1U] = c_im[i];
  }
}

static void fill_real_audio(size_t frame, size_t n, double *restrict buf) {
  double p = (double)(frame * 5U + 3U) * 0.17;
  for (size_t i = 0; i < n; i++) {
    double t = (double)i * 0.0078125;
    buf[i] = sin(t * 7.0 + p) + 0.6 * cos(t * 23.0 - p * 0.5) + 0.25 * sin(t * 61.0);
  }
}

int main(void) {
  uint64_t t0 = clock_ns();
  RealFftPlan plan;
  rplan_init(&plan, N, LOG2_HALF);
  double *src = (double *)malloc(N * sizeof(double));
  double *dst = (double *)malloc(N * sizeof(double));
  double *c_re = (double *)malloc(HALF_N * sizeof(double));
  double *c_im = (double *)malloc(HALF_N * sizeof(double));
  double *spec_re = (double *)malloc((HALF_N + 1U) * sizeof(double));
  double *spec_im = (double *)malloc((HALF_N + 1U) * sizeof(double));
  uint64_t h = FNV_OFFSET;
  for (size_t f = 0; f < FRAMES; f++) {
    fill_real_audio(f, N, src);
    rfft(&plan, src, c_re, c_im, spec_re, spec_im);
    size_t band_lo = 1U;
    for (size_t b = 0; b < 8U; b++) {
      size_t band_hi = band_lo << 1;
      double e = 0.0;
      for (size_t k = band_lo; k < band_hi; k++) {
        e += spec_re[k] * spec_re[k] + spec_im[k] * spec_im[k];
      }
      h = (h ^ q_i64(e, 10.0)) * FNV_PRIME;
      band_lo = band_hi;
    }
    irfft(&plan, spec_re, spec_im, c_re, c_im, dst);
    double max_err = 0.0;
    for (size_t i = 0; i < N; i++) {
      double e = fabs(dst[i] - src[i]);
      if (e > max_err) max_err = e;
    }
    uint64_t ok = (max_err < 1e-9) ? 1ULL : 0ULL;
    h = (h ^ ok ^ q_i64(dst[(f * 131U) % N], 10000.0)) * FNV_PRIME;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0222_fft_real_packed checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(src);
  free(dst);
  free(c_re);
  free(c_im);
  free(spec_re);
  free(spec_im);
  rplan_free(&plan);
  return 0;
}
