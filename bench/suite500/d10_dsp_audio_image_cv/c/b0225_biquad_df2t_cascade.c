#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { SAMPLES = 262144 };
static const double FS = 48000.0;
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

typedef struct {
  double b0, b1, b2, a1, a2, z1, z2;
} Biquad;

static Biquad bq_lowpass(double fc, double q) {
  double w0 = 2.0 * PI * fc / FS;
  double cw = cos(w0), sw = sin(w0);
  double alpha = sw / (2.0 * q);
  double inv_a0 = 1.0 / (1.0 + alpha);
  double b1 = (1.0 - cw) * inv_a0;
  double b0 = 0.5 * b1;
  Biquad b = {b0, b1, b0, (-2.0 * cw) * inv_a0, (1.0 - alpha) * inv_a0, 0.0, 0.0};
  return b;
}

static Biquad bq_highpass(double fc, double q) {
  double w0 = 2.0 * PI * fc / FS;
  double cw = cos(w0), sw = sin(w0);
  double alpha = sw / (2.0 * q);
  double inv_a0 = 1.0 / (1.0 + alpha);
  double b0 = 0.5 * (1.0 + cw) * inv_a0;
  double b1 = -(1.0 + cw) * inv_a0;
  Biquad b = {b0, b1, b0, (-2.0 * cw) * inv_a0, (1.0 - alpha) * inv_a0, 0.0, 0.0};
  return b;
}

static Biquad bq_peaking(double fc, double q, double amp) {
  double w0 = 2.0 * PI * fc / FS;
  double cw = cos(w0), sw = sin(w0);
  double alpha = sw / (2.0 * q);
  double inv_a0 = 1.0 / (1.0 + alpha / amp);
  double b1 = (-2.0 * cw) * inv_a0;
  Biquad b = {(1.0 + alpha * amp) * inv_a0, b1, (1.0 - alpha * amp) * inv_a0, b1,
              (1.0 - alpha / amp) * inv_a0, 0.0, 0.0};
  return b;
}

static void bq_process(Biquad *restrict st, double *restrict buf, size_t n) {
  double b0 = st->b0, b1 = st->b1, b2 = st->b2, a1 = st->a1, a2 = st->a2;
  double z1 = st->z1, z2 = st->z2;
  for (size_t i = 0; i < n; i++) {
    double x = buf[i];
    double y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    buf[i] = y;
  }
  st->z1 = z1;
  st->z2 = z2;
}

int main(void) {
  uint64_t t0 = clock_ns();
  Biquad eq[6] = {
      bq_highpass(60.0, 0.7071067811865476),
      bq_peaking(250.0, 1.4, 1.25),
      bq_peaking(1000.0, 1.8, 0.8),
      bq_peaking(3500.0, 1.2, 1.35),
      bq_peaking(8000.0, 1.0, 0.9),
      bq_lowpass(12000.0, 0.7071067811865476),
  };
  Biquad lr_lo1 = bq_lowpass(1800.0, 0.7071067811865476);
  Biquad lr_lo2 = bq_lowpass(1800.0, 0.7071067811865476);
  Biquad lr_hi1 = bq_highpass(1800.0, 0.7071067811865476);
  Biquad lr_hi2 = bq_highpass(1800.0, 0.7071067811865476);
  double *main_buf = (double *)malloc(SAMPLES * sizeof(double));
  double *hi_buf = (double *)malloc(SAMPLES * sizeof(double));
  for (size_t i = 0; i < SAMPLES; i++) {
    double t = (double)i / FS;
    main_buf[i] = 0.5 * sin(2.0 * PI * 120.0 * t) + 0.35 * sin(2.0 * PI * 1000.0 * t) +
                  0.25 * cos(2.0 * PI * 6500.0 * t) + 0.15 * sin(2.0 * PI * 14000.0 * t);
  }
  for (size_t s = 0; s < 6; s++) bq_process(&eq[s], main_buf, SAMPLES);
  memcpy(hi_buf, main_buf, SAMPLES * sizeof(double));
  bq_process(&lr_lo1, main_buf, SAMPLES);
  bq_process(&lr_lo2, main_buf, SAMPLES);
  bq_process(&lr_hi1, hi_buf, SAMPLES);
  bq_process(&lr_hi2, hi_buf, SAMPLES);
  double e_lo = 0.0, e_hi = 0.0;
  for (size_t i = 0; i < SAMPLES; i++) {
    e_lo += main_buf[i] * main_buf[i];
    e_hi += hi_buf[i] * hi_buf[i];
  }
  uint64_t h = FNV_OFFSET;
  h = (h ^ q_i64(e_lo, 100.0) ^ q_i64(e_hi, 100.0)) * FNV_PRIME;
  for (size_t k = 0; k < 64; k++) {
    size_t idx = (k * 4093U) % SAMPLES;
    h = (h ^ q_i64(main_buf[idx] + hi_buf[idx], 10000.0)) * FNV_PRIME;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0225_biquad_df2t_cascade checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(main_buf);
  free(hi_buf);
  return 0;
}
