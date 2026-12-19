#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { FFT_N = 512, LOG2_N = 9, BINS = 257, HOP_A = 128, HOP_S = 192, NUM_FRAMES = 300 };
static const double PI = 3.14159265358979323846;
static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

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

static inline double wrap_pi(double x) {
  const double two_pi = 2.0 * PI;
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = x / two_pi + f64_of_bits(mb);
  double kf = sh - f64_of_bits(mb);
  return x - kf * two_pi;
}

static void fft_512(const size_t *restrict bitrev, const double *restrict tw_re,
                    const double *restrict tw_im, double *restrict re, double *restrict im,
                    bool inverse) {
  for (size_t i = 0; i < FFT_N; i++) {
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
  for (size_t stage = 0; stage < LOG2_N; stage++) {
    size_t half = 1U << stage, step = half << 1, stride = FFT_N >> (stage + 1U);
    for (size_t blk = 0; blk < stride; blk++) {
      size_t base = blk * step;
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
    double inv_n = 1.0 / (double)FFT_N;
    for (size_t i = 0; i < FFT_N; i++) {
      re[i] *= inv_n;
      im[i] *= inv_n;
    }
  }
}

int main(void) {
  uint64_t t0 = clock_ns();
  size_t bitrev[FFT_N];
  double tw_re[FFT_N], tw_im[FFT_N], win[FFT_N], omega[BINS];
  double inv_n = 1.0 / (double)FFT_N;
  for (size_t i = 0; i < FFT_N; i++) {
    size_t x = i, r = 0;
    for (size_t b = 0; b < LOG2_N; b++) {
      r = (r << 1) | (x & 1U);
      x >>= 1;
    }
    bitrev[i] = r;
    double ang = -2.0 * PI * (double)i * inv_n;
    tw_re[i] = cos(ang);
    tw_im[i] = sin(ang);
    win[i] = sqrt(0.5 - 0.5 * cos(2.0 * PI * (double)i * inv_n));
  }
  for (size_t k = 0; k < BINS; k++) omega[k] = 2.0 * PI * (double)k * inv_n;
  size_t in_len = NUM_FRAMES * HOP_A + FFT_N;
  size_t out_len = NUM_FRAMES * HOP_S + FFT_N;
  double *src = (double *)malloc(in_len * sizeof(double));
  double *dst = (double *)calloc(out_len, sizeof(double));
  for (size_t i = 0; i < in_len; i++) {
    double t = (double)i / 22050.0;
    src[i] = 0.5 * sin(2.0 * PI * 440.0 * t) + 0.3 * sin(2.0 * PI * 660.0 * t) +
             0.2 * cos(2.0 * PI * 1320.0 * t);
  }
  double prev_phase[BINS] = {0}, sum_phase[BINS] = {0};
  double re[FFT_N], im[FFT_N];
  const double ha = (double)HOP_A, hs = (double)HOP_S;
  for (size_t f = 0; f < NUM_FRAMES; f++) {
    size_t in_off = f * HOP_A, out_off = f * HOP_S;
    for (size_t i = 0; i < FFT_N; i++) {
      re[i] = src[in_off + i] * win[i];
      im[i] = 0.0;
    }
    fft_512(bitrev, tw_re, tw_im, re, im, false);
    for (size_t k = 0; k < BINS; k++) {
      double mag = sqrt(re[k] * re[k] + im[k] * im[k]);
      double ph = atan2(im[k], re[k]);
      double sp = ph;
      if (f > 0) {
        double expected = omega[k] * ha;
        double dp = wrap_pi(ph - prev_phase[k] - expected);
        double true_freq = omega[k] + dp / ha;
        sp = wrap_pi(sum_phase[k] + true_freq * hs);
      }
      prev_phase[k] = ph;
      sum_phase[k] = sp;
      double sr = mag * cos(sp), si = mag * sin(sp);
      re[k] = sr;
      im[k] = si;
      if (k > 0 && k < BINS - 1U) {
        re[FFT_N - k] = sr;
        im[FFT_N - k] = -si;
      }
    }
    fft_512(bitrev, tw_re, tw_im, re, im, true);
    for (size_t i = 0; i < FFT_N; i++) dst[out_off + i] += re[i] * win[i];
  }
  double e_out = 0.0;
  for (size_t i = 0; i < out_len; i++) e_out += dst[i] * dst[i];
  uint64_t h = FNV_OFFSET ^ q_i64(e_out, 10.0);
  for (size_t k = 0; k < 96; k++) {
    size_t idx = (k * 599U + 256U) % out_len;
    h = (h ^ q_i64(dst[idx], 1000.0)) * FNV_PRIME;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0231_phase_vocoder_stretch checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(src);
  free(dst);
  return 0;
}
