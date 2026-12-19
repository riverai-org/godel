#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { TAPS = 128, SAMPLES = 48000 };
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

static void run_lms(size_t m, double *restrict w, double *restrict xbuf,
                    const double *restrict far, const double *restrict mic, size_t n, double mu,
                    double *err_out, double *mic_out) {
  size_t pos = m - 1U, tail_start = n >> 1;
  double err_tail = 0.0, mic_tail = 0.0;
  for (size_t i = 0; i < n; i++) {
    pos = (pos == 0) ? (m - 1U) : (pos - 1U);
    double x = far[i];
    xbuf[pos] = x;
    xbuf[pos + m] = x;
    double y = 0.0;
    const double *restrict xp = &xbuf[pos];
    for (size_t k = 0; k < m; k++) y += w[k] * xp[k];
    double d = mic[i], e = d - y;
    double step = mu * e;
    for (size_t k = 0; k < m; k++) w[k] += step * xp[k];
    if (i >= tail_start) {
      err_tail += e * e;
      mic_tail += d * d;
    }
  }
  *err_out = err_tail;
  *mic_out = mic_tail;
}

static void run_nlms(size_t m, double *restrict w, double *restrict xbuf,
                     const double *restrict far, const double *restrict mic, size_t n, double mu,
                     double eps, double *err_out, double *mic_out) {
  size_t pos = m - 1U, tail_start = n >> 1;
  double err_tail = 0.0, mic_tail = 0.0, x_energy = 0.0;
  for (size_t i = 0; i < n; i++) {
    pos = (pos == 0) ? (m - 1U) : (pos - 1U);
    double old_x = xbuf[pos], x = far[i];
    x_energy += x * x - old_x * old_x;
    if (x_energy < 0.0) x_energy = 0.0;
    xbuf[pos] = x;
    xbuf[pos + m] = x;
    double y = 0.0;
    const double *restrict xp = &xbuf[pos];
    for (size_t k = 0; k < m; k++) y += w[k] * xp[k];
    double d = mic[i], e = d - y;
    double step = mu * e / (x_energy + eps);
    for (size_t k = 0; k < m; k++) w[k] += step * xp[k];
    if (i >= tail_start) {
      err_tail += e * e;
      mic_tail += d * d;
    }
  }
  *err_out = err_tail;
  *mic_out = mic_tail;
}

int main(void) {
  uint64_t t0 = clock_ns();
  double ir[TAPS];
  for (size_t k = 0; k < TAPS; k++) {
    double kf = (double)k;
    ir[k] = exp(-kf * 0.045) * cos(kf * 0.41 + 0.3) * 0.45;
  }
  double *far = (double *)malloc(SAMPLES * sizeof(double));
  double *mic = (double *)malloc(SAMPLES * sizeof(double));
  uint64_t rng = 0x123456789abcdef0ULL;
  double lp = 0.0;
  for (size_t i = 0; i < SAMPLES; i++) {
    rng = splitmix64(rng);
    double u = (double)((int64_t)(rng & 65535ULL) - 32768) * 0.000030517578125;
    lp = 0.65 * lp + 0.35 * u;
    far[i] = lp;
  }
  for (size_t i = 0; i < SAMPLES; i++) {
    double echo = 0.0;
    size_t kmax = (i + 1U < TAPS) ? (i + 1U) : TAPS;
    for (size_t k = 0; k < kmax; k++) echo += ir[k] * far[i - k];
    rng = splitmix64(rng);
    double near = (double)((int64_t)(rng & 255ULL) - 128) * 0.00002;
    mic[i] = echo + near;
  }
  double w_lms[TAPS] = {0}, xb_lms[TAPS * 2] = {0};
  double w_nlms[TAPS] = {0}, xb_nlms[TAPS * 2] = {0};
  double e_lms = 0.0, m_lms = 0.0, e_nlms = 0.0, m_nlms = 0.0;
  run_lms(TAPS, w_lms, xb_lms, far, mic, SAMPLES, 0.04, &e_lms, &m_lms);
  run_nlms(TAPS, w_nlms, xb_nlms, far, mic, SAMPLES, 0.45, 0.001, &e_nlms, &m_nlms);
  double mis_lms = 0.0, mis_nlms = 0.0;
  for (size_t k = 0; k < TAPS; k++) {
    double dl = w_lms[k] - ir[k], dn = w_nlms[k] - ir[k];
    mis_lms += dl * dl;
    mis_nlms += dn * dn;
  }
  uint64_t ok = (e_nlms < m_nlms * 0.01 && e_lms < m_lms * 0.05) ? 1ULL : 0ULL;
  uint64_t h = FNV_OFFSET;
  h = (h ^ q_i64(e_lms, 10000.0) ^ q_i64(e_nlms, 10000.0)) * FNV_PRIME;
  h = (h ^ q_i64(mis_lms, 100000.0) ^ q_i64(mis_nlms, 100000.0) ^ ok) * FNV_PRIME;
  uint64_t t1 = clock_ns();
  printf("RESULT b0227_lms_nlms_echo_cancel checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(far);
  free(mic);
  return 0;
}
