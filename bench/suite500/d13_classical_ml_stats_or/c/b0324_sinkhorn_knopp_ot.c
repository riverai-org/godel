#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N 160
#define M 160
#define SINK_ITERS 45
#define EPS 0.08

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

static inline double u01(uint64_t r) {
  return (double)((r >> 16) & 0x7fffffffULL) * (1.0 / 2147483648.0);
}

static inline uint64_t quantize_1e5(double x) {
  const double MAGIC_ROUND = 6755399441055744.0;
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double sh = x * 100000.0 + MAGIC_ROUND;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  return bits - MAGIC_BITS;
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

int main(void) {
  double sx[N], sy[N], tx[M], ty[M], a[N], b[M], log_a[N], log_b[M];
  double f[N] = {0}, g[M] = {0};
  double *cost = (double *)malloc(N * M * sizeof(double));
  uint64_t rng = 0x064851ac00112233ULL;
  double sa = 0.0, sb = 0.0;
  for (size_t i = 0; i < N; i++) {
    rng = splitmix64(rng); sx[i] = u01(rng) * 3.0;
    rng = splitmix64(rng); sy[i] = u01(rng) * 3.0;
    rng = splitmix64(rng); a[i] = 0.2 + u01(rng); sa += a[i];
  }
  for (size_t j = 0; j < M; j++) {
    rng = splitmix64(rng); tx[j] = u01(rng) * 3.0 + 0.6;
    rng = splitmix64(rng); ty[j] = u01(rng) * 3.0 - 0.4;
    rng = splitmix64(rng); b[j] = 0.2 + u01(rng); sb += b[j];
  }
  for (size_t i = 0; i < N; i++) { a[i] /= sa; log_a[i] = log(a[i]); }
  for (size_t j = 0; j < M; j++) { b[j] /= sb; log_b[j] = log(b[j]); }
  for (size_t i = 0; i < N; i++)
    for (size_t j = 0; j < M; j++) {
      double dx = sx[i] - tx[j], dy = sy[i] - ty[j];
      cost[i * M + j] = dx * dx + dy * dy;
    }

  uint64_t t0 = clock_ns();
  const double inv_eps = 1.0 / EPS;
  for (size_t it = 0; it < SINK_ITERS; it++) {
    for (size_t i = 0; i < N; i++) {
      const double *restrict cr = cost + i * M;
      double mx = -1e30;
      for (size_t j = 0; j < M; j++) { double v = (g[j] - cr[j]) * inv_eps; if (v > mx) mx = v; }
      double se = 0.0;
      for (size_t j = 0; j < M; j++) se += exp((g[j] - cr[j]) * inv_eps - mx);
      f[i] = EPS * (log_a[i] - (mx + log(se)));
    }
    for (size_t j = 0; j < M; j++) {
      double mx = -1e30;
      for (size_t i = 0; i < N; i++) { double v = (f[i] - cost[i * M + j]) * inv_eps; if (v > mx) mx = v; }
      double se = 0.0;
      for (size_t i = 0; i < N; i++) se += exp((f[i] - cost[i * M + j]) * inv_eps - mx);
      g[j] = EPS * (log_b[j] - (mx + log(se)));
    }
  }
  double ot_cost = 0.0, marg_err = 0.0, f_sum = 0.0;
  for (size_t i = 0; i < N; i++) {
    f_sum += f[i];
    const double *restrict cr = cost + i * M;
    double fi = f[i], row_s = 0.0;
    for (size_t j = 0; j < M; j++) {
      double pij = exp((fi + g[j] - cr[j]) * inv_eps);
      row_s += pij;
      ot_cost += pij * cr[j];
    }
    marg_err += fabs(row_s - a[i]);
  }
  uint64_t t1 = clock_ns();

  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = fnv_mix(checksum, quantize_1e5(ot_cost));
  checksum = fnv_mix(checksum, quantize_1e5(marg_err * 1000.0));
  checksum = fnv_mix(checksum, quantize_1e5(f_sum));
  printf("RESULT b0324_sinkhorn_knopp_ot checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(cost);
  return 0;
}
