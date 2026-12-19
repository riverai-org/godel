#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { FFT_N = 2048, LOG2_N = 11, TAP_M = 513, BLOCK_L = 1536, SIG_LEN = 196608 };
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

static void fft_inplace(size_t n, size_t log2_n, const size_t *restrict bitrev,
                        const double *restrict tw_re, const double *restrict tw_im,
                        double *restrict re, double *restrict im, bool inverse) {
  for (size_t i = 0; i < n; i++) {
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
  for (size_t stage = 0; stage < log2_n; stage++) {
    size_t half = 1U << stage;
    size_t step = half << 1;
    size_t stride = n >> (stage + 1U);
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
    double inv_n = 1.0 / (double)n;
    for (size_t i = 0; i < n; i++) {
      re[i] *= inv_n;
      im[i] *= inv_n;
    }
  }
}

int main(void) {
  uint64_t t0 = clock_ns();
  double ir[TAP_M];
  double mid = (double)(TAP_M >> 1);
  double inv_m1 = 1.0 / (double)(TAP_M - 1U);
  for (size_t i = 0; i < TAP_M; i++) {
    double k = (double)i - mid;
    double w = 0.54 - 0.46 * cos(2.0 * PI * (double)i * inv_m1);
    double v = (fabs(k) < 1e-12)
                   ? 2.0 * (0.22 - 0.05)
                   : (sin(2.0 * PI * 0.22 * k) - sin(2.0 * PI * 0.05 * k)) / (PI * k);
    ir[i] = v * w;
  }
  size_t bitrev[FFT_N];
  double tw_re[FFT_N], tw_im[FFT_N], h_re[FFT_N], h_im[FFT_N];
  for (size_t i = 0; i < FFT_N; i++) {
    size_t x = i, r = 0;
    for (size_t b = 0; b < LOG2_N; b++) {
      r = (r << 1) | (x & 1U);
      x >>= 1;
    }
    bitrev[i] = r;
    double ang = -2.0 * PI * (double)i / (double)FFT_N;
    tw_re[i] = cos(ang);
    tw_im[i] = sin(ang);
    h_re[i] = (i < TAP_M) ? ir[i] : 0.0;
    h_im[i] = 0.0;
  }
  fft_inplace(FFT_N, LOG2_N, bitrev, tw_re, tw_im, h_re, h_im, false);
  double *sig = (double *)malloc(SIG_LEN * sizeof(double));
  for (size_t i = 0; i < SIG_LEN; i++) {
    double t = (double)i;
    sig[i] = sin(2.0 * PI * 0.02 * t) + 0.8 * sin(2.0 * PI * 0.12 * t) +
             0.6 * cos(2.0 * PI * 0.35 * t);
  }
  size_t out_len = SIG_LEN + TAP_M - 1U;
  double *out = (double *)calloc(out_len, sizeof(double));
  double b_re[FFT_N], b_im[FFT_N];
  size_t blocks = (SIG_LEN + BLOCK_L - 1U) / BLOCK_L;
  for (size_t blk = 0; blk < blocks; blk++) {
    size_t off = blk * BLOCK_L;
    size_t chunk = (off + BLOCK_L <= SIG_LEN) ? BLOCK_L : (SIG_LEN - off);
    for (size_t i = 0; i < chunk; i++) {
      b_re[i] = sig[off + i];
      b_im[i] = 0.0;
    }
    for (size_t i = chunk; i < FFT_N; i++) {
      b_re[i] = 0.0;
      b_im[i] = 0.0;
    }
    fft_inplace(FFT_N, LOG2_N, bitrev, tw_re, tw_im, b_re, b_im, false);
    for (size_t k = 0; k < FFT_N; k++) {
      double xr = b_re[k], xi = b_im[k], hr = h_re[k], hi = h_im[k];
      b_re[k] = xr * hr - xi * hi;
      b_im[k] = xr * hi + xi * hr;
    }
    fft_inplace(FFT_N, LOG2_N, bitrev, tw_re, tw_im, b_re, b_im, true);
    size_t write_len = (off + FFT_N <= out_len) ? FFT_N : (out_len - off);
    for (size_t i = 0; i < write_len; i++) out[off + i] += b_re[i];
  }
  double energy = 0.0;
  for (size_t i = 0; i < out_len; i++) energy += out[i] * out[i];
  uint64_t h = FNV_OFFSET ^ q_i64(energy, 10.0);
  for (size_t k = 0; k < 128; k++) {
    size_t idx = (k * 1531U) % out_len;
    h = (h ^ q_i64(out[idx], 10000.0)) * FNV_PRIME;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0226_overlap_add_fft_fir checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(sig);
  free(out);
  return 0;
}
