#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { FRAME_N = 205, NUM_FRAMES = 2400 };
static const double FS = 8000.0;
static const double PI = 3.14159265358979323846;
static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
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

static double goertzel_power(const double *restrict samples, size_t n, double c) {
  double s1 = 0.0, s2 = 0.0;
  for (size_t i = 0; i < n; i++) {
    double s0 = samples[i] + c * s1 - s2;
    s2 = s1;
    s1 = s0;
  }
  return s1 * s1 + s2 * s2 - c * s1 * s2;
}

int main(void) {
  uint64_t t0 = clock_ns();
  const double freqs[8] = {697.0, 770.0, 852.0, 941.0, 1209.0, 1336.0, 1477.0, 1633.0};
  double coeff[8], coeff_2h[8];
  double fn_f = (double)FRAME_N;
  for (size_t i = 0; i < 8; i++) {
    int64_t k1 = round_i64(fn_f * freqs[i] / FS);
    int64_t k2 = round_i64(fn_f * (2.0 * freqs[i]) / FS);
    coeff[i] = 2.0 * cos(2.0 * PI * (double)k1 / fn_f);
    coeff_2h[i] = 2.0 * cos(2.0 * PI * (double)k2 / fn_f);
  }
  double buf[FRAME_N], pow[8];
  uint64_t rng = 0xabcdef0123456789ULL;
  uint64_t h = FNV_OFFSET, hits = 0;
  for (size_t f = 0; f < NUM_FRAMES; f++) {
    int32_t expected = ((f % 5U) == 4U) ? -1 : (int32_t)((f * 7U + 3U) & 15U);
    bool valid = (expected >= 0 && expected < 16);
    size_t r_in = valid ? (size_t)(expected >> 2) : 0U;
    size_t c_in = valid ? (size_t)(expected & 3) : 0U;
    double fr = freqs[r_in], fc = freqs[4U + c_in];
    double total_e = 0.0;
    for (size_t i = 0; i < FRAME_N; i++) {
      rng = splitmix64(rng);
      double noise = (double)((int64_t)(rng & 255ULL) - 128) * 0.0012;
      double t = (double)i / FS;
      double tone = valid ? (0.55 * sin(2.0 * PI * fr * t) + 0.45 * sin(2.0 * PI * fc * t))
                          : (0.3 * sin(2.0 * PI * 1050.0 * t));
      double v = tone + noise;
      buf[i] = v;
      total_e += v * v;
    }
    for (size_t k = 0; k < 8; k++) pow[k] = goertzel_power(buf, FRAME_N, coeff[k]);
    size_t best_r = 0, best_c = 0;
    double max_r = pow[0], sec_r = 0.0;
    for (size_t r = 1; r < 4; r++) {
      if (pow[r] > max_r) {
        sec_r = max_r;
        max_r = pow[r];
        best_r = r;
      } else if (pow[r] > sec_r) {
        sec_r = pow[r];
      }
    }
    double max_c = pow[4], sec_c = 0.0;
    for (size_t c = 1; c < 4; c++) {
      double p = pow[4U + c];
      if (p > max_c) {
        sec_c = max_c;
        max_c = p;
        best_c = c;
      } else if (p > sec_c) {
        sec_c = p;
      }
    }
    double h2_r = goertzel_power(buf, FRAME_N, coeff_2h[best_r]);
    double h2_c = goertzel_power(buf, FRAME_N, coeff_2h[4U + best_c]);
    double min_t = (max_r < max_c) ? max_r : max_c;
    double max_t = (max_r > max_c) ? max_r : max_c;
    bool ok = (max_t <= min_t * 6.0) && (max_r > sec_r * 4.0 && max_c > sec_c * 4.0) &&
              (h2_r < max_r * 0.25 && h2_c < max_c * 0.25) &&
              ((max_r + max_c) > total_e * 20.0);
    int32_t got = ok ? (int32_t)((best_r << 2) | best_c) : -1;
    if (got == expected) hits++;
    h = (h ^ (uint64_t)(int64_t)(got + 2) ^ q_i64(max_r + max_c, 1.0)) * FNV_PRIME;
  }
  h = (h ^ hits) * FNV_PRIME;
  uint64_t t1 = clock_ns();
  printf("RESULT b0228_goertzel_dtmf_detector checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
