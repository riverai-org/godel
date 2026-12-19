#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_UNI 262144
#define N_BLOCKS 8
#define N_MV 65536
#define DIM 16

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

typedef struct { uint64_t n; double mean, m2, m3, m4; } Moments4;

static inline void m4_push(Moments4 *restrict s, double x) {
  double n1 = (double)s->n;
  s->n++;
  double nf = (double)s->n;
  double delta = x - s->mean, delta_n = delta / nf, delta_n2 = delta_n * delta_n;
  double term1 = delta * delta_n * n1;
  s->mean += delta_n;
  s->m4 += term1 * delta_n2 * (nf * nf - 3.0 * nf + 3.0) + 6.0 * delta_n2 * s->m2 - 4.0 * delta_n * s->m3;
  s->m3 += term1 * delta_n * (nf - 2.0) - 3.0 * delta_n * s->m2;
  s->m2 += term1;
}

static Moments4 m4_merge(Moments4 a, Moments4 b) {
  if (a.n == 0) return b;
  if (b.n == 0) return a;
  double na = (double)a.n, nb = (double)b.n, nc = na + nb;
  double d = b.mean - a.mean, d2 = d * d, d3 = d2 * d, d4 = d2 * d2;
  double inv_n = 1.0 / nc, inv_n2 = inv_n * inv_n, inv_n3 = inv_n2 * inv_n;
  Moments4 out;
  out.n = a.n + b.n;
  out.mean = a.mean + d * nb * inv_n;
  out.m2 = a.m2 + b.m2 + d2 * na * nb * inv_n;
  out.m3 = a.m3 + b.m3 + d3 * na * nb * (na - nb) * inv_n2 + 3.0 * d * (na * b.m2 - nb * a.m2) * inv_n;
  out.m4 = a.m4 + b.m4 + d4 * na * nb * (na * na - na * nb + nb * nb) * inv_n3 +
           6.0 * d2 * (na * na * b.m2 + nb * nb * a.m2) * inv_n2 +
           4.0 * d * (na * b.m3 - nb * a.m3) * inv_n;
  return out;
}

int main(void) {
  double *uni = (double *)malloc(N_UNI * sizeof(double));
  double *mv = (double *)malloc(N_MV * DIM * sizeof(double));
  uint64_t rng = 0x06384e1f00112233ULL;
  for (size_t i = 0; i < N_UNI; i++) { rng = splitmix64(rng); double u = u01(rng); uni[i] = u * u * 5.0 - 1.2; }
  for (size_t i = 0; i < N_MV; i++) {
    rng = splitmix64(rng); double common = (u01(rng) - 0.5) * 2.0;
    for (size_t d = 0; d < DIM; d++) { rng = splitmix64(rng); mv[i * DIM + d] = 0.6 * common + (u01(rng) - 0.5) * 1.5; }
  }

  uint64_t t0 = clock_ns();
  size_t blk_sz = N_UNI / N_BLOCKS;
  Moments4 merged = {0, 0.0, 0.0, 0.0, 0.0};
  for (size_t b = 0; b < N_BLOCKS; b++) {
    Moments4 acc = {0, 0.0, 0.0, 0.0, 0.0};
    for (size_t i = b * blk_sz; i < (b + 1) * blk_sz; i++) m4_push(&acc, uni[i]);
    merged = m4_merge(merged, acc);
  }
  double nf = (double)merged.n;
  double variance = merged.m2 / (nf - 1.0);
  double skew = (sqrt(nf) * merged.m3) / (merged.m2 * sqrt(merged.m2));
  double kurt = (nf * merged.m4) / (merged.m2 * merged.m2) - 3.0;

  double mean[DIM] = {0}, delta[DIM], c_mat[DIM * DIM] = {0};
  for (size_t i = 0; i < N_MV; i++) {
    double inv_n = 1.0 / (double)(i + 1);
    const double *restrict row = mv + i * DIM;
    for (size_t d = 0; d < DIM; d++) { delta[d] = row[d] - mean[d]; mean[d] += delta[d] * inv_n; }
    for (size_t r = 0; r < DIM; r++) {
      double dr = row[r] - mean[r];
      double *restrict cr = c_mat + r * DIM;
      for (size_t c = 0; c <= r; c++) cr[c] += dr * delta[c];
    }
  }
  double inv_nm1 = 1.0 / (double)(N_MV - 1);
  double cov_tr = 0.0, off_diag = 0.0;
  for (size_t r = 0; r < DIM; r++) {
    cov_tr += c_mat[r * DIM + r] * inv_nm1;
    for (size_t c = 0; c < r; c++) off_diag += c_mat[r * DIM + c] * inv_nm1;
  }
  uint64_t t1 = clock_ns();

  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = fnv_mix(checksum, quantize_1e5(merged.mean));
  checksum = fnv_mix(checksum, quantize_1e5(variance));
  checksum = fnv_mix(checksum, quantize_1e5(skew));
  checksum = fnv_mix(checksum, quantize_1e5(kurt));
  checksum = fnv_mix(checksum, quantize_1e5(cov_tr));
  checksum = fnv_mix(checksum, quantize_1e5(off_diag));
  printf("RESULT b0317_welford_moments_cov checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(uni); free(mv);
  return 0;
}
