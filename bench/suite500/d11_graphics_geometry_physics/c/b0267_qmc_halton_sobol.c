#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define SCALE32 2.3283064365386963e-10

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline int64_t round_nearest_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double mf;
  memcpy(&mf, &mb, sizeof(mf));
  double sh = x + mf;
  uint64_t sb;
  memcpy(&sb, &sh, sizeof(sb));
  return (int64_t)(sb - mb);
}

static inline double radical_inv(uint64_t idx, uint64_t base) {
  double inv_b = 1.0 / (double)base, f = inv_b, acc = 0.0;
  while (idx > 0) {
    uint64_t q = idx / base;
    acc += (double)(idx - q * base) * f;
    f *= inv_b;
    idx = q;
  }
  return acc;
}

static inline double integrand_4d(double u0, double u1, double u2, double u3) {
  double brdf = (0.35 + 0.65 * cos(u0 * 1.5707963267948966)) * (0.4 + 0.6 * sin(u1 * 3.141592653589793));
  return brdf / (1.0 + u2 * u2 + u3 * u3);
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint32_t v0[32], v1[32], v2[32], v3[32];
  for (size_t i = 0; i < 32; i++) v0[i] = 1U << (31 - i);
  v1[0] = 1U << 31;
  for (size_t i = 1; i < 32; i++) v1[i] = v1[i - 1] ^ (v1[i - 1] >> 1);
  v2[0] = 1U << 31; v2[1] = 3U << 30;
  for (size_t i = 2; i < 32; i++) v2[i] = v2[i - 1] ^ v2[i - 2] ^ (v2[i - 2] >> 2);
  v3[0] = 1U << 31; v3[1] = 1U << 30; v3[2] = 5U << 29;
  for (size_t i = 3; i < 32; i++) v3[i] = v3[i - 1] ^ v3[i - 3] ^ (v3[i - 3] >> 3);

  const size_t n_samples = 262144;
  double h_sum = 0.0, s_sum = 0.0;
  uint32_t x0 = 0, x1 = 0, x2 = 0, x3 = 0;
  for (size_t i = 1; i <= n_samples; i++) {
    double h0 = radical_inv(i, 2), h1 = radical_inv(i, 3), h2 = radical_inv(i, 5), h3 = radical_inv(i, 7);
    h_sum += integrand_4d(h0, h1, h2, h3);
    int c = __builtin_ctz((unsigned)i);
    x0 ^= v0[c]; x1 ^= v1[c]; x2 ^= v2[c]; x3 ^= v3[c];
    s_sum += integrand_4d((double)x0 * SCALE32, (double)x1 * SCALE32, (double)x2 * SCALE32, (double)x3 * SCALE32);
  }
  double inv = 1.0 / (double)n_samples;
  uint64_t qh = (uint64_t)round_nearest_i64(h_sum * inv * 1000000.0);
  uint64_t qs = (uint64_t)round_nearest_i64(s_sum * inv * 1000000.0);
  uint64_t checksum = (qh * 0x9e3779b97f4a7c15ULL) ^ qs;
  uint64_t t1 = clock_ns();
  printf("RESULT b0267_qmc_halton_sobol checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
