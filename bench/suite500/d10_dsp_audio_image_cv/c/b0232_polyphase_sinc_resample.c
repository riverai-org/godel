#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { L_UP = 160, M_DOWN = 147, TAPS = 32, IN_SAMPLES = 147000, OUT_SAMPLES = 160000 };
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

static double bessel_i0(double x) {
  double sum = 1.0, term = 1.0;
  double hx = 0.5 * x, hx2 = hx * hx;
  for (size_t k = 1; k < 20; k++) {
    double kf = (double)k;
    term = term * hx2 / (kf * kf);
    sum += term;
  }
  return sum;
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t total_taps = L_UP * TAPS;
  double *coeffs = (double *)malloc(total_taps * sizeof(double));
  const double beta = 6.5;
  const double fc = 0.45 / (double)L_UP;
  const double half_tot = 0.5 * (double)(total_taps - 1U);
  const double inv_i0 = 1.0 / bessel_i0(beta);
  const double l_f = (double)L_UP;
  for (size_t ph = 0; ph < L_UP; ph++) {
    double ph_sum = 0.0;
    for (size_t k = 0; k < TAPS; k++) {
      double n = (double)(k * L_UP + ph) - half_tot;
      double r = n / half_tot;
      double rad = 1.0 - r * r;
      double w = (rad > 0.0) ? (bessel_i0(beta * sqrt(rad)) * inv_i0) : 0.0;
      double s = (fabs(n) < 1e-12) ? (2.0 * fc) : (sin(2.0 * PI * fc * n) / (PI * n));
      double c = l_f * s * w;
      coeffs[ph * TAPS + k] = c;
      ph_sum += c;
    }
    if (fabs(ph_sum) > 1e-12) {
      double inv_s = 1.0 / ph_sum;
      for (size_t k = 0; k < TAPS; k++) coeffs[ph * TAPS + k] *= inv_s;
    }
  }
  double *src = (double *)malloc(IN_SAMPLES * sizeof(double));
  double *dst = (double *)malloc(OUT_SAMPLES * sizeof(double));
  for (size_t i = 0; i < IN_SAMPLES; i++) {
    double t = (double)i / 44100.0;
    src[i] = 0.5 * sin(2.0 * PI * 1000.0 * t) + 0.3 * cos(2.0 * PI * 3700.0 * t) +
             0.2 * sin(2.0 * PI * 9500.0 * t);
  }
  size_t half_t = TAPS >> 1, acc_num = 0;
  for (size_t o = 0; o < OUT_SAMPLES; o++) {
    size_t in_idx = acc_num / L_UP;
    size_t ph = acc_num % L_UP;
    const double *restrict cp = &coeffs[ph * TAPS];
    double s = 0.0;
    if (in_idx >= half_t && in_idx + TAPS - half_t <= IN_SAMPLES) {
      const double *restrict sp = &src[in_idx - half_t];
      for (size_t k = 0; k < TAPS; k++) s += cp[k] * sp[k];
    } else {
      for (size_t k = 0; k < TAPS; k++) {
        if (in_idx + k >= half_t) {
          size_t idx = in_idx + k - half_t;
          if (idx < IN_SAMPLES) s += cp[k] * src[idx];
        }
      }
    }
    dst[o] = s;
    acc_num += M_DOWN;
  }
  double energy = 0.0;
  for (size_t i = 0; i < OUT_SAMPLES; i++) energy += dst[i] * dst[i];
  uint64_t h = FNV_OFFSET ^ q_i64(energy, 10.0);
  for (size_t k = 0; k < 128; k++) {
    size_t idx = (k * 1249U + 100U) % OUT_SAMPLES;
    h = (h ^ q_i64(dst[idx], 10000.0)) * FNV_PRIME;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0232_polyphase_sinc_resample checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(coeffs);
  free(src);
  free(dst);
  return 0;
}
