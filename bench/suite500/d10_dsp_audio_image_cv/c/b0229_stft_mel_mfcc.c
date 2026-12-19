#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { FFT_N = 512, LOG2_N = 9, BINS = 257, HOP = 128, NUM_FRAMES = 420, N_MEL = 26, N_MFCC = 13 };
static const double FS = 16000.0;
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

static inline int64_t round_i64(double v) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = v + f64_of_bits(mb);
  return (int64_t)(f64_to_bits(sh) - mb);
}

static inline double hz_to_mel(double hz) { return 1127.0 * log(1.0 + hz / 700.0); }
static inline double mel_to_hz(double mel) { return 700.0 * (exp(mel / 1127.0) - 1.0); }

int main(void) {
  uint64_t t0 = clock_ns();
  size_t bitrev[FFT_N];
  double tw_re[FFT_N], tw_im[FFT_N], hann[FFT_N];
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
    hann[i] = 0.5 - 0.5 * cos(2.0 * PI * (double)i * inv_n);
  }
  double mel_lo = hz_to_mel(80.0), mel_hi = hz_to_mel(7600.0);
  size_t pts[N_MEL + 2];
  for (size_t m = 0; m < N_MEL + 2; m++) {
    double mel = mel_lo + (mel_hi - mel_lo) * (double)m / (double)(N_MEL + 1U);
    int64_t bi = round_i64(mel_to_hz(mel) * (double)FFT_N / FS);
    if (bi < 0) bi = 0;
    if (bi >= BINS) bi = BINS - 1;
    pts[m] = (size_t)bi;
  }
  double *mel_w = (double *)calloc(N_MEL * BINS, sizeof(double));
  for (size_t m = 0; m < N_MEL; m++) {
    size_t f0 = pts[m], f1 = pts[m + 1], f2 = pts[m + 2];
    if (f1 > f0) {
      double den = (double)(f1 - f0);
      for (size_t k = f0; k < f1; k++) mel_w[m * BINS + k] = (double)(k - f0) / den;
    }
    if (f2 > f1) {
      double den = (double)(f2 - f1);
      for (size_t k = f1; k < f2; k++) mel_w[m * BINS + k] = (double)(f2 - k) / den;
    }
  }
  double dct[N_MFCC * N_MEL], lifter[N_MFCC];
  double scale = sqrt(2.0 / (double)N_MEL);
  for (size_t c = 0; c < N_MFCC; c++) {
    lifter[c] = 1.0 + 11.0 * sin(PI * (double)c / 22.0);
    for (size_t m = 0; m < N_MEL; m++) {
      dct[c * N_MEL + m] = scale * cos(PI * (double)c * ((double)m + 0.5) / (double)N_MEL);
    }
  }
  size_t total_samples = NUM_FRAMES * HOP + FFT_N;
  double *audio = (double *)malloc(total_samples * sizeof(double));
  double prev = 0.0;
  for (size_t i = 0; i < total_samples; i++) {
    double t = (double)i / FS;
    double f0 = 140.0 + 30.0 * sin(2.0 * PI * 2.5 * t);
    double raw = 0.5 * sin(2.0 * PI * f0 * t) + 0.35 * sin(2.0 * PI * 3.0 * f0 * t) +
                 0.25 * cos(2.0 * PI * 1200.0 * t) + 0.15 * sin(2.0 * PI * 2800.0 * t);
    audio[i] = raw - 0.97 * prev;
    prev = raw;
  }
  double re[FFT_N], im[FFT_N], log_mel[N_MEL], mfcc[N_MFCC], prev_mfcc[N_MFCC] = {0};
  uint64_t h = FNV_OFFSET;
  for (size_t f = 0; f < NUM_FRAMES; f++) {
    size_t off = f * HOP;
    for (size_t i = 0; i < FFT_N; i++) {
      re[i] = audio[off + i] * hann[i];
      im[i] = 0.0;
    }
    for (size_t i = 0; i < FFT_N; i++) {
      size_t j = bitrev[i];
      if (i < j) {
        double tr = re[i];
        re[i] = re[j];
        re[j] = tr;
      }
    }
    for (size_t stage = 0; stage < LOG2_N; stage++) {
      size_t half = 1U << stage, step = half << 1, stride = FFT_N >> (stage + 1U);
      for (size_t blk = 0; blk < stride; blk++) {
        size_t base = blk * step;
        for (size_t j = 0; j < half; j++) {
          size_t tidx = j * stride;
          double wr = tw_re[tidx], wi = tw_im[tidx];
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
    for (size_t m = 0; m < N_MEL; m++) {
      double e = 1e-10;
      const double *restrict row = &mel_w[m * BINS];
      for (size_t k = 0; k < BINS; k++) {
        if (row[k] > 0.0) e += row[k] * (re[k] * re[k] + im[k] * im[k]);
      }
      log_mel[m] = log(e);
    }
    for (size_t c = 0; c < N_MFCC; c++) {
      double s = 0.0;
      const double *restrict row = &dct[c * N_MEL];
      for (size_t m = 0; m < N_MEL; m++) s += row[m] * log_mel[m];
      mfcc[c] = s * lifter[c];
      double delta = mfcc[c] - prev_mfcc[c];
      prev_mfcc[c] = mfcc[c];
      h = (h ^ q_i64(mfcc[c], 100.0) ^ q_i64(delta, 100.0)) * FNV_PRIME;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0229_stft_mel_mfcc checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(mel_w);
  free(audio);
  return 0;
}
