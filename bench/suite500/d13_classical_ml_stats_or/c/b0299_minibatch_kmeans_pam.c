#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_STREAM 8192
#define DIM 12
#define K_MB 16
#define BATCH 128
#define N_BATCHES 160
#define M_PAM 256
#define K_PAM 8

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

static inline double sq_dist_dim(const double *restrict a, const double *restrict b) {
  double s = 0.0;
  for (size_t d = 0; d < DIM; d++) {
    double diff = a[d] - b[d];
    s += diff * diff;
  }
  return s;
}

static double run_minibatch_kmeans(const double *restrict x, uint64_t seed) {
  double cent[K_MB * DIM];
  uint32_t counts[K_MB] = {0};
  size_t batch_idx[BATCH], batch_c[BATCH];
  for (size_t c = 0; c < K_MB; c++) {
    size_t src = (c * 37) % N_STREAM;
    memcpy(cent + c * DIM, x + src * DIM, DIM * sizeof(double));
  }
  uint64_t rng = seed;
  for (size_t b = 0; b < N_BATCHES; b++) {
    for (size_t j = 0; j < BATCH; j++) {
      rng = splitmix64(rng);
      size_t i = (size_t)(rng % N_STREAM);
      batch_idx[j] = i;
      size_t best_c = 0;
      double best_d = 1e30;
      for (size_t c = 0; c < K_MB; c++) {
        double d2 = sq_dist_dim(x + i * DIM, cent + c * DIM);
        if (d2 + 1e-12 < best_d) { best_d = d2; best_c = c; }
      }
      batch_c[j] = best_c;
    }
    for (size_t j = 0; j < BATCH; j++) {
      size_t i = batch_idx[j], c = batch_c[j];
      counts[c]++;
      double eta = 1.0 / (double)counts[c];
      double *restrict cc = cent + c * DIM;
      const double *restrict xi = x + i * DIM;
      for (size_t d = 0; d < DIM; d++) cc[d] += eta * (xi[d] - cc[d]);
    }
  }
  double inertia = 0.0;
  for (size_t i = 0; i < N_STREAM; i++) {
    double best_d = 1e30;
    for (size_t c = 0; c < K_MB; c++) {
      double d2 = sq_dist_dim(x + i * DIM, cent + c * DIM);
      if (d2 < best_d) best_d = d2;
    }
    inertia += best_d;
  }
  return inertia;
}

static uint64_t run_pam_medoids(const double *restrict x, double *restrict out_cost) {
  double *dmat = (double *)calloc(M_PAM * M_PAM, sizeof(double));
  for (size_t i = 0; i < M_PAM; i++) {
    for (size_t j = i + 1; j < M_PAM; j++) {
      double d = sqrt(sq_dist_dim(x + i * DIM, x + j * DIM));
      dmat[i * M_PAM + j] = d;
      dmat[j * M_PAM + i] = d;
    }
  }
  uint8_t is_med[M_PAM] = {0};
  size_t meds[K_PAM] = {0};
  double near_d[M_PAM], sec_d[M_PAM];
  size_t near_m[M_PAM];
  size_t best0 = 0;
  double best0_cost = 1e30;
  for (size_t i = 0; i < M_PAM; i++) {
    double s = 0.0;
    for (size_t j = 0; j < M_PAM; j++) s += dmat[i * M_PAM + j];
    if (s + 1e-10 < best0_cost) { best0_cost = s; best0 = i; }
  }
  meds[0] = best0;
  is_med[best0] = 1;
  for (size_t i = 0; i < M_PAM; i++) { near_d[i] = dmat[i * M_PAM + best0]; near_m[i] = 0; }
  for (size_t k = 1; k < K_PAM; k++) {
    size_t best_cand = 0;
    double best_gain = -1.0;
    for (size_t h = 0; h < M_PAM; h++) {
      if (is_med[h]) continue;
      double gain = 0.0;
      for (size_t j = 0; j < M_PAM; j++) {
        double diff = near_d[j] - dmat[j * M_PAM + h];
        if (diff > 0.0) gain += diff;
      }
      if (gain > best_gain + 1e-10) { best_gain = gain; best_cand = h; }
    }
    meds[k] = best_cand;
    is_med[best_cand] = 1;
    for (size_t j = 0; j < M_PAM; j++) {
      double d = dmat[j * M_PAM + best_cand];
      if (d < near_d[j]) near_d[j] = d;
    }
  }
  uint64_t swaps = 0;
  for (size_t iter = 0; iter < 16; iter++) {
    for (size_t j = 0; j < M_PAM; j++) {
      double d1 = 1e30, d2 = 1e30;
      size_t m1 = 0;
      for (size_t k = 0; k < K_PAM; k++) {
        double d = dmat[j * M_PAM + meds[k]];
        if (d < d1) { d2 = d1; d1 = d; m1 = k; }
        else if (d < d2) { d2 = d; }
      }
      near_d[j] = d1; sec_d[j] = d2; near_m[j] = m1;
    }
    double best_delta = -1e-7;
    size_t best_mk = 0, best_h = 0;
    bool found = false;
    for (size_t mk = 0; mk < K_PAM; mk++) {
      for (size_t h = 0; h < M_PAM; h++) {
        if (is_med[h]) continue;
        double delta = 0.0;
        for (size_t j = 0; j < M_PAM; j++) {
          double dh = dmat[j * M_PAM + h];
          if (near_m[j] == mk) {
            double nd = dh < sec_d[j] ? dh : sec_d[j];
            delta += nd - near_d[j];
          } else if (dh < near_d[j]) {
            delta += dh - near_d[j];
          }
        }
        if (delta + 1e-10 < best_delta) {
          best_delta = delta; best_mk = mk; best_h = h; found = true;
        }
      }
    }
    if (!found) break;
    is_med[meds[best_mk]] = 0;
    meds[best_mk] = best_h;
    is_med[best_h] = 1;
    swaps++;
  }
  double pam_cost = 0.0;
  for (size_t j = 0; j < M_PAM; j++) {
    double d1 = 1e30;
    for (size_t k = 0; k < K_PAM; k++) {
      double d = dmat[j * M_PAM + meds[k]];
      if (d < d1) d1 = d;
    }
    pam_cost += d1;
  }
  *out_cost = pam_cost;
  uint64_t sig = swaps;
  for (size_t k = 0; k < K_PAM; k++) sig = fnv_mix(sig, (uint64_t)meds[k]);
  free(dmat);
  return sig;
}

int main(void) {
  double *x = (double *)malloc(N_STREAM * DIM * sizeof(double));
  uint64_t rng = 0x06079a0011223344ULL;
  for (size_t i = 0; i < N_STREAM; i++) {
    size_t cl = i % 8;
    double cx = (double)((cl & 3) * 4);
    double cy = (double)((cl >> 2) * 4);
    for (size_t d = 0; d < DIM; d++) {
      rng = splitmix64(rng);
      double shift = (d == 0) ? cx : ((d == 1) ? cy : 0.0);
      x[i * DIM + d] = shift + (u01(rng) - 0.5) * 2.2;
    }
  }
  uint64_t t0 = clock_ns();
  double mb_inertia = run_minibatch_kmeans(x, 0x0607bbaa55667788ULL);
  double pam_cost = 0.0;
  uint64_t pam_sig = run_pam_medoids(x, &pam_cost);
  uint64_t t1 = clock_ns();

  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = fnv_mix(checksum, quantize_1e4(mb_inertia));
  checksum = fnv_mix(checksum, pam_sig);
  checksum = fnv_mix(checksum, quantize_1e4(pam_cost));
  printf("RESULT b0299_minibatch_kmeans_pam checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(x);
  return 0;
}
