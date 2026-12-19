#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { WIN_W = 512, MAX_TAU = 256, HOP = 160, NUM_FRAMES = 180 };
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

static void yin_estimate(const double *restrict sig, size_t off, size_t w, size_t mt,
                         double thresh, double *restrict diff, double *restrict cmnd,
                         double *f0_out, double *conf_out) {
  diff[0] = 0.0;
  cmnd[0] = 1.0;
  double run_sum = 0.0;
  const double *restrict base = &sig[off];
  for (size_t tau = 1; tau < mt; tau++) {
    double s = 0.0;
    for (size_t j = 0; j < w; j++) {
      double d = base[j] - base[j + tau];
      s += d * d;
    }
    diff[tau] = s;
    run_sum += s;
    cmnd[tau] = (run_sum > 1e-12) ? (s * (double)tau / run_sum) : 1.0;
  }
  size_t tau_est = 0;
  bool found = false;
  for (size_t tau = 2; tau + 1U < mt; tau++) {
    if (!found && cmnd[tau] < thresh && cmnd[tau] <= cmnd[tau + 1U]) {
      tau_est = tau;
      found = true;
    }
  }
  if (!found) {
    double best_v = cmnd[2];
    tau_est = 2;
    for (size_t tau = 3; tau + 1U < mt; tau++) {
      if (cmnd[tau] < best_v) {
        best_v = cmnd[tau];
        tau_est = tau;
      }
    }
  }
  double y0 = cmnd[tau_est - 1U], y1 = cmnd[tau_est], y2 = cmnd[tau_est + 1U];
  double denom = 2.0 * (y0 - 2.0 * y1 + y2);
  double delta = 0.0;
  if (fabs(denom) > 1e-12) {
    double d = (y0 - y2) / denom;
    if (d > 0.5)
      delta = 0.5;
    else if (d < -0.5)
      delta = -0.5;
    else
      delta = d;
  }
  *f0_out = FS / ((double)tau_est + delta);
  *conf_out = y1;
}

int main(void) {
  uint64_t t0 = clock_ns();
  size_t total = NUM_FRAMES * HOP + WIN_W + MAX_TAU;
  double *sig = (double *)malloc(total * sizeof(double));
  double phase = 0.0;
  for (size_t i = 0; i < total; i++) {
    double t = (double)i / FS;
    double f0 = 110.0 + 160.0 * (0.5 + 0.5 * sin(2.0 * PI * 0.7 * t));
    phase += 2.0 * PI * f0 / FS;
    sig[i] = 0.55 * sin(phase) + 0.30 * sin(2.0 * phase + 0.4) + 0.15 * sin(3.0 * phase - 0.2);
  }
  double diff[MAX_TAU], cmnd[MAX_TAU];
  uint64_t h = FNV_OFFSET;
  for (size_t f = 0; f < NUM_FRAMES; f++) {
    double f0 = 0.0, conf = 0.0;
    yin_estimate(sig, f * HOP, WIN_W, MAX_TAU, 0.12, diff, cmnd, &f0, &conf);
    h = (h ^ q_i64(f0, 10.0) ^ q_i64(conf, 1000.0)) * FNV_PRIME;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0230_yin_pitch_tracker checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(sig);
  return 0;
}
