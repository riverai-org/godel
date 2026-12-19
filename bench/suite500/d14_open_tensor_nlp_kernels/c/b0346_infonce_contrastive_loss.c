#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NITEMS = 256, DIM = 256, ROUNDS = 3 };
static const double INV_TAU = 1.0 / 0.07;
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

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

static inline uint64_t quantize_e4(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  const double magic = f64_of_bits(magic_bits);
  double sh = v * 10000.0 + magic;
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static void normalize_rows(double *restrict q, double *restrict k) {
  for (size_t i = 0; i < NITEMS; i++) {
    double *qr = q + i * DIM, *kr = k + i * DIM;
    double q2 = 0.0, k2 = 0.0;
    for (size_t d = 0; d < DIM; d++) { q2 += qr[d] * qr[d]; k2 += kr[d] * kr[d]; }
    double iq = 1.0 / sqrt(q2 + 1.0e-12), ik = 1.0 / sqrt(k2 + 1.0e-12);
    for (size_t d = 0; d < DIM; d++) { qr[d] *= iq; kr[d] *= ik; }
  }
}

static void build_similarity(const double *restrict q, const double *restrict k,
                             double *restrict sim) {
  for (size_t i = 0; i < NITEMS; i++) {
    const double *qr = q + i * DIM;
    double *sr = sim + i * NITEMS;
    for (size_t j = 0; j < NITEMS; j++) {
      const double *kr = k + j * DIM;
      double dot = 0.0;
      for (size_t d = 0; d < DIM; d++) dot += qr[d] * kr[d];
      sr[j] = dot * INV_TAU;
    }
  }
}

static double symmetric_loss_grad(const double *restrict sim, double *restrict dsim,
                                  size_t *out_top1) {
  memset(dsim, 0, NITEMS * NITEMS * sizeof(double));
  const double half_inv_n = 0.5 / (double)NITEMS;
  double loss_row = 0.0;
  size_t top1_ok = 0;
  for (size_t i = 0; i < NITEMS; i++) {
    const double *sr = sim + i * NITEMS;
    double *dr = dsim + i * NITEMS;
    double max_s = -1.0e30;
    size_t best_j = 0;
    for (size_t j = 0; j < NITEMS; j++) {
      if (sr[j] > max_s) { max_s = sr[j]; best_j = j; }
    }
    if (best_j == i) top1_ok++;
    double sum_e = 0.0;
    for (size_t j = 0; j < NITEMS; j++) sum_e += exp(sr[j] - max_s);
    double lse = max_s + log(sum_e);
    loss_row += lse - sr[i];
    double inv_s = 1.0 / sum_e;
    for (size_t j = 0; j < NITEMS; j++) {
      double p = exp(sr[j] - max_s) * inv_s;
      dr[j] += (p - ((j == i) ? 1.0 : 0.0)) * half_inv_n;
    }
  }
  double loss_col = 0.0;
  for (size_t j = 0; j < NITEMS; j++) {
    double max_s = -1.0e30;
    for (size_t i = 0; i < NITEMS; i++) if (sim[i * NITEMS + j] > max_s) max_s = sim[i * NITEMS + j];
    double sum_e = 0.0;
    for (size_t i = 0; i < NITEMS; i++) sum_e += exp(sim[i * NITEMS + j] - max_s);
    double lse = max_s + log(sum_e);
    loss_col += lse - sim[j * NITEMS + j];
    double inv_s = 1.0 / sum_e;
    for (size_t i = 0; i < NITEMS; i++) {
      double p = exp(sim[i * NITEMS + j] - max_s) * inv_s;
      dsim[i * NITEMS + j] += (p - ((i == j) ? 1.0 : 0.0)) * half_inv_n;
    }
  }
  *out_top1 = top1_ok;
  return (loss_row + loss_col) * half_inv_n;
}

int main(void) {
  double *q = (double *)calloc(NITEMS * DIM, sizeof(double));
  double *k = (double *)calloc(NITEMS * DIM, sizeof(double));
  double *sim = (double *)calloc(NITEMS * NITEMS, sizeof(double));
  double *dsim = (double *)calloc(NITEMS * NITEMS, sizeof(double));
  if (!q || !k || !sim || !dsim) return 1;

  uint64_t rng = 0x69201af000001234ULL;
  for (size_t i = 0; i < NITEMS * DIM; i++) {
    rng = splitmix64(rng);
    double base = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.003;
    rng = splitmix64(rng);
    double noise = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.0025;
    q[i] = base;
    k[i] = base + noise;
  }
  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    normalize_rows(q, k);
    build_similarity(q, k, sim);
    size_t top1 = 0;
    double loss = symmetric_loss_grad(sim, dsim, &top1);
    double g2 = 0.0;
    for (size_t i = 0; i < NITEMS * NITEMS; i++) g2 += dsim[i] * dsim[i];
    checksum = fnv_u64(checksum, quantize_e4(loss));
    checksum = fnv_u64(checksum, (uint64_t)top1);
    checksum = fnv_u64(checksum, quantize_e4(g2 * 1000.0));
    for (size_t i = 0; i < (NITEMS * NITEMS) / 199; i++) {
      checksum = fnv_u64(checksum, quantize_e4(sim[i * 199]));
    }
    for (size_t i = 0; i < NITEMS; i++) q[i * DIM + r] += 0.02;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0346_infonce_contrastive_loss checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(q); free(k); free(sim); free(dsim);
  return 0;
}
