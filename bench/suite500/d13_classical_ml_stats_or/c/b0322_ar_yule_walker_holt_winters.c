#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_SERIES 32
#define T_LEN 4096
#define P_ORDER 24
#define SEASON 24

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline double u_sym(uint64_t r) {
  int64_t s = (int64_t)((r >> 16) & 0x7fffffffULL) - 1073741824LL;
  return (double)s * (1.0 / 1073741824.0);
}

static inline uint64_t quantize_1e4(double x) {
  const double MAGIC_ROUND = 6755399441055744.0;
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double sh = x * 10000.0 + MAGIC_ROUND;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  return bits - MAGIC_BITS;
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

static double fit_ar_yule_walker(const double *restrict y) {
  double acf[P_ORDER + 1], phi[P_ORDER] = {0}, phi_prev[P_ORDER];
  double mean = 0.0;
  for (size_t t = 0; t < T_LEN; t++) mean += y[t];
  mean /= (double)T_LEN;
  for (size_t lag = 0; lag <= P_ORDER; lag++) {
    double s = 0.0;
    for (size_t t = lag; t < T_LEN; t++) s += (y[t] - mean) * (y[t - lag] - mean);
    acf[lag] = s;
  }
  double r0 = acf[0] + 1e-12;
  for (size_t lag = 0; lag <= P_ORDER; lag++) acf[lag] /= r0;
  double err = 1.0;
  for (size_t k = 0; k < P_ORDER; k++) {
    double num = acf[k + 1];
    for (size_t j = 0; j < k; j++) num -= phi[j] * acf[k - j];
    double lam = num / (err + 1e-12);
    memcpy(phi_prev, phi, k * sizeof(double));
    for (size_t j = 0; j < k; j++) phi[j] = phi_prev[j] - lam * phi_prev[k - 1 - j];
    phi[k] = lam;
    err *= (1.0 - lam * lam);
  }
  double mse = 0.0;
  for (size_t t = P_ORDER; t < T_LEN; t++) {
    double pred = mean;
    for (size_t k = 0; k < P_ORDER; k++) pred += phi[k] * (y[t - 1 - k] - mean);
    double diff = y[t] - pred;
    mse += diff * diff;
  }
  return mse / (double)(T_LEN - P_ORDER);
}

static double run_holt_winters(const double *restrict y, double *restrict out_fc) {
  const double alpha = 0.25, beta = 0.05, gamma = 0.2;
  double seasonal[SEASON], level0 = 0.0, trend = 0.0;
  for (size_t i = 0; i < SEASON; i++) level0 += y[i];
  level0 /= (double)SEASON;
  for (size_t i = 0; i < SEASON; i++) {
    trend += y[SEASON + i] - y[i];
    seasonal[i] = y[i] - level0;
  }
  trend /= (double)(SEASON * SEASON);
  double level = level0, sse = 0.0;
  for (size_t t = SEASON; t < T_LEN; t++) {
    size_t s_idx = t % SEASON;
    double s_old = seasonal[s_idx];
    double diff = y[t] - (level + trend + s_old);
    sse += diff * diff;
    double nl = alpha * (y[t] - s_old) + (1.0 - alpha) * (level + trend);
    double nt = beta * (nl - level) + (1.0 - beta) * trend;
    seasonal[s_idx] = gamma * (y[t] - nl) + (1.0 - gamma) * s_old;
    level = nl; trend = nt;
  }
  *out_fc = level + trend + seasonal[T_LEN % SEASON];
  return sse / (double)(T_LEN - SEASON);
}

int main(void) {
  double *data = (double *)malloc(N_SERIES * T_LEN * sizeof(double));
  uint64_t rng = 0x0645a40000112233ULL;
  for (size_t s = 0; s < N_SERIES; s++) {
    double *ys = data + s * T_LEN;
    double amp = 1.5 + 0.08 * (double)s, y1 = 0.0, y2 = 0.0;
    for (size_t t = 0; t < T_LEN; t++) {
      rng = splitmix64(rng);
      double phase = (double)t * (6.283185307179586 / 24.0);
      double cur = 0.65 * y1 - 0.22 * y2 + amp * sin(phase) + 0.002 * (double)t + u_sym(rng) * 0.4;
      ys[t] = cur; y2 = y1; y1 = cur;
    }
  }
  uint64_t t0 = clock_ns();
  double ar_mse_sum = 0.0, hw_mse_sum = 0.0, fc_sum = 0.0;
  for (size_t s = 0; s < N_SERIES; s++) {
    double fc = 0.0;
    ar_mse_sum += fit_ar_yule_walker(data + s * T_LEN);
    hw_mse_sum += run_holt_winters(data + s * T_LEN, &fc);
    fc_sum += fc;
  }
  uint64_t t1 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = fnv_mix(checksum, quantize_1e4(ar_mse_sum));
  checksum = fnv_mix(checksum, quantize_1e4(hw_mse_sum));
  checksum = fnv_mix(checksum, quantize_1e4(fc_sum));
  printf("RESULT b0322_ar_yule_walker_holt_winters checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(data);
  return 0;
}
