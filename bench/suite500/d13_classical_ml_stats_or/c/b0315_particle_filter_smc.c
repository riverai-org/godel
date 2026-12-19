#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_PART 2048
#define T_STEPS 320
#define DT 0.05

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

int main(void) {
  double zr0[T_STEPS], zr1[T_STEPS];
  double tx = 10.0, ty = 5.0, tvx = 2.0, tvy = 1.0;
  uint64_t rng = 0x063450c000112233ULL;
  for (size_t t = 0; t < T_STEPS; t++) {
    rng = splitmix64(rng); tvx += (u01(rng) - 0.5) * 0.1;
    rng = splitmix64(rng); tvy += (u01(rng) - 0.5) * 0.1;
    tx += tvx * DT; ty += tvy * DT;
    rng = splitmix64(rng); zr0[t] = sqrt(tx * tx + ty * ty) + (u01(rng) - 0.5) * 0.5;
    rng = splitmix64(rng);
    double dx1 = tx - 40.0, dy1 = ty - 10.0;
    zr1[t] = sqrt(dx1 * dx1 + dy1 * dy1) + (u01(rng) - 0.5) * 0.5;
  }

  double *px = (double *)malloc(N_PART * sizeof(double));
  double *py = (double *)malloc(N_PART * sizeof(double));
  double *vx = (double *)malloc(N_PART * sizeof(double));
  double *vy = (double *)malloc(N_PART * sizeof(double));
  double *w = (double *)malloc(N_PART * sizeof(double));
  double *log_w = (double *)malloc(N_PART * sizeof(double));
  double *nx = (double *)malloc(N_PART * sizeof(double));
  double *ny = (double *)malloc(N_PART * sizeof(double));
  double *nvx = (double *)malloc(N_PART * sizeof(double));
  double *nvy = (double *)malloc(N_PART * sizeof(double));

  rng = 0x0634aa55bb66cc77ULL;
  const double inv_n = 1.0 / (double)N_PART;
  for (size_t i = 0; i < N_PART; i++) {
    rng = splitmix64(rng); px[i] = 10.0 + (u01(rng) - 0.5) * 2.0;
    rng = splitmix64(rng); py[i] = 5.0 + (u01(rng) - 0.5) * 2.0;
    rng = splitmix64(rng); vx[i] = 2.0 + (u01(rng) - 0.5) * 0.8;
    rng = splitmix64(rng); vy[i] = 1.0 + (u01(rng) - 0.5) * 0.8;
    w[i] = inv_n;
  }

  uint64_t t0 = clock_ns();
  double est_sum = 0.0;
  uint64_t resamp_cnt = 0;
  for (size_t t = 0; t < T_STEPS; t++) {
    double r0 = zr0[t], r1 = zr1[t], max_lw = -1e30;
    for (size_t i = 0; i < N_PART; i++) {
      rng = splitmix64(rng); double ax = (u01(rng) - 0.5) * 1.4;
      rng = splitmix64(rng); double ay = (u01(rng) - 0.5) * 1.4;
      double vxi = vx[i] + ax * DT, vyi = vy[i] + ay * DT;
      double pxi = px[i] + vxi * DT, pyi = py[i] + vyi * DT;
      vx[i] = vxi; vy[i] = vyi; px[i] = pxi; py[i] = pyi;
      double d0 = sqrt(pxi * pxi + pyi * pyi) - r0;
      double dx1 = pxi - 40.0, dy1 = pyi - 10.0;
      double d1 = sqrt(dx1 * dx1 + dy1 * dy1) - r1;
      double lw = -0.5 * (d0 * d0 + d1 * d1) * 2.0;
      log_w[i] = lw;
      if (lw > max_lw) max_lw = lw;
    }
    double w_sum = 0.0;
    for (size_t i = 0; i < N_PART; i++) { w[i] *= exp(log_w[i] - max_lw); w_sum += w[i]; }
    double inv_s = 1.0 / (w_sum + 1e-30), mx = 0.0, my = 0.0, w2_sum = 0.0;
    for (size_t i = 0; i < N_PART; i++) {
      double wi = w[i] * inv_s; w[i] = wi; w2_sum += wi * wi;
      mx += wi * px[i]; my += wi * py[i];
    }
    est_sum += mx + my;
    double ess = 1.0 / (w2_sum + 1e-30);
    if (ess < 0.5 * (double)N_PART) {
      resamp_cnt++;
      rng = splitmix64(rng);
      double u0 = u01(rng) * inv_n, cdf = w[0];
      size_t j = 0;
      for (size_t i = 0; i < N_PART; i++) {
        double u = u0 + (double)i * inv_n;
        while (u > cdf && j + 1 < N_PART) { j++; cdf += w[j]; }
        nx[i] = px[j]; ny[i] = py[j]; nvx[i] = vx[j]; nvy[i] = vy[j];
      }
      memcpy(px, nx, N_PART * sizeof(double));
      memcpy(py, ny, N_PART * sizeof(double));
      memcpy(vx, nvx, N_PART * sizeof(double));
      memcpy(vy, nvy, N_PART * sizeof(double));
      for (size_t i = 0; i < N_PART; i++) w[i] = inv_n;
    }
  }
  uint64_t t1 = clock_ns();

  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = fnv_mix(checksum, resamp_cnt);
  checksum = fnv_mix(checksum, quantize_1e4(est_sum * 0.01));
  printf("RESULT b0315_particle_filter_smc checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(px); free(py); free(vx); free(vy); free(w); free(log_w);
  free(nx); free(ny); free(nvx); free(nvy);
  return 0;
}
