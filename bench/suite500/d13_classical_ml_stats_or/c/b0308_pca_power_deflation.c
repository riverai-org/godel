#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_SAMPLES 4096
#define DIM 64
#define TOP_K 16
#define POWER_ITERS 60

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

static double center_and_cov(double *restrict x, double *restrict mean, double *restrict cov) {
  const double inv_n = 1.0 / (double)N_SAMPLES;
  memset(mean, 0, DIM * sizeof(double));
  for (size_t i = 0; i < N_SAMPLES; i++) {
    const double *restrict xi = x + i * DIM;
    for (size_t d = 0; d < DIM; d++) mean[d] += xi[d];
  }
  for (size_t d = 0; d < DIM; d++) mean[d] *= inv_n;
  for (size_t i = 0; i < N_SAMPLES; i++) {
    double *restrict xi = x + i * DIM;
    for (size_t d = 0; d < DIM; d++) xi[d] -= mean[d];
  }
  memset(cov, 0, DIM * DIM * sizeof(double));
  for (size_t i = 0; i < N_SAMPLES; i++) {
    const double *restrict xi = x + i * DIM;
    for (size_t r = 0; r < DIM; r++) {
      double xr = xi[r];
      double *restrict cr = cov + r * DIM;
      for (size_t c = 0; c <= r; c++) cr[c] += xr * xi[c];
    }
  }
  const double inv_nm1 = 1.0 / (double)(N_SAMPLES - 1);
  double trace = 0.0;
  for (size_t r = 0; r < DIM; r++) {
    for (size_t c = 0; c <= r; c++) {
      double v = cov[r * DIM + c] * inv_nm1;
      cov[r * DIM + c] = v;
      cov[c * DIM + r] = v;
    }
    trace += cov[r * DIM + r];
  }
  return trace;
}

static double power_deflate_pca(double *restrict cov, double *restrict comps,
                                double *restrict evals) {
  double v[DIM], w[DIM];
  double eig_sum = 0.0;
  for (size_t k = 0; k < TOP_K; k++) {
    for (size_t d = 0; d < DIM; d++) {
      v[d] = (double)((int64_t)((d + k * 7 + 3) % 13) - 6) + 0.35;
    }
    for (size_t it = 0; it < POWER_ITERS; it++) {
      for (size_t r = 0; r < DIM; r++) {
        const double *restrict cr = cov + r * DIM;
        double s = 0.0;
        for (size_t c = 0; c < DIM; c++) s += cr[c] * v[c];
        w[r] = s;
      }
      for (size_t prev = 0; prev < k; prev++) {
        const double *restrict cp = comps + prev * DIM;
        double proj = 0.0;
        for (size_t d = 0; d < DIM; d++) proj += cp[d] * w[d];
        for (size_t d = 0; d < DIM; d++) w[d] -= proj * cp[d];
      }
      double n2 = 0.0;
      for (size_t d = 0; d < DIM; d++) n2 += w[d] * w[d];
      double inv_n = 1.0 / (sqrt(n2) + 1e-15);
      for (size_t d = 0; d < DIM; d++) v[d] = w[d] * inv_n;
    }
    double lam = 0.0;
    for (size_t r = 0; r < DIM; r++) {
      const double *restrict cr = cov + r * DIM;
      double s = 0.0;
      for (size_t c = 0; c < DIM; c++) s += cr[c] * v[c];
      lam += v[r] * s;
    }
    evals[k] = lam;
    eig_sum += lam;
    memcpy(comps + k * DIM, v, DIM * sizeof(double));
    for (size_t r = 0; r < DIM; r++) {
      double lvr = lam * v[r];
      double *restrict cr = cov + r * DIM;
      for (size_t c = 0; c < DIM; c++) cr[c] -= lvr * v[c];
    }
  }
  return eig_sum;
}

int main(void) {
  double *x = (double *)malloc(N_SAMPLES * DIM * sizeof(double));
  double load[12 * DIM], lat[12], mean[DIM], cov[DIM * DIM], comps[TOP_K * DIM], evals[TOP_K];
  uint64_t rng = 0x06210ca000112233ULL;
  for (size_t k = 0; k < 12; k++) {
    double amp = 4.0 / (double)(k + 1);
    for (size_t d = 0; d < DIM; d++) { rng = splitmix64(rng); load[k * DIM + d] = u_sym(rng) * amp; }
  }
  for (size_t i = 0; i < N_SAMPLES; i++) {
    for (size_t k = 0; k < 12; k++) { rng = splitmix64(rng); lat[k] = u_sym(rng); }
    double *xi = x + i * DIM;
    for (size_t d = 0; d < DIM; d++) {
      double s = 0.0;
      for (size_t k = 0; k < 12; k++) s += lat[k] * load[k * DIM + d];
      rng = splitmix64(rng);
      xi[d] = s + u_sym(rng) * 0.25;
    }
  }

  uint64_t t0 = clock_ns();
  double trace = center_and_cov(x, mean, cov);
  double eig_sum = power_deflate_pca(cov, comps, evals);
  double proj_energy = 0.0;
  for (size_t i = 0; i < N_SAMPLES; i++) {
    const double *restrict xi = x + i * DIM;
    for (size_t k = 0; k < TOP_K; k++) {
      const double *restrict ck = comps + k * DIM;
      double p = 0.0;
      for (size_t d = 0; d < DIM; d++) p += xi[d] * ck[d];
      proj_energy += p * p;
    }
  }
  uint64_t t1 = clock_ns();

  double expl_ratio = eig_sum / trace;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = fnv_mix(checksum, quantize_1e4(trace));
  checksum = fnv_mix(checksum, quantize_1e4(expl_ratio * 1000.0));
  checksum = fnv_mix(checksum, quantize_1e4(proj_energy / (double)N_SAMPLES));
  for (size_t k = 0; k < 8; k++) checksum = fnv_mix(checksum, quantize_1e4(evals[k]));
  printf("RESULT b0308_pca_power_deflation checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(x);
  return 0;
}
