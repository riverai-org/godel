#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 01 (`b0024_polybench_gramschmidt`): PolyBench/C Modified Gram-Schmidt QR. */

enum {
  M = 256,
  N = 192,
  MN = M * N,
  NN = N * N,
  ROUNDS = 3
};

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

static inline uint64_t quantize_e5(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  const double magic_f64 = f64_of_bits(magic_bits);
  double shifted = v * 100000.0 + magic_f64;
  return f64_to_bits(shifted) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) {
  return (h ^ v) * FNV_PRIME;
}

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static void init_gramschmidt(double *restrict a, double *restrict q, double *restrict r,
                             size_t round) {
  uint64_t rng = 0x469a35c000000001ULL + (uint64_t)round * 0x9e3779b97f4a7c15ULL;
  for (size_t j = 0; j < N; j++) {
    double *restrict acol = a + j * M;
    double *restrict qcol = q + j * M;
    for (size_t i = 0; i < M; i++) {
      rng = splitmix64(rng);
      double base = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.002;
      acol[i] = (i == j) ? (6.0 + base) : base;
      qcol[i] = 0.0;
    }
  }
  memset(r, 0, NN * sizeof(double));
}

static void gramschmidt_qr(double *restrict a, double *restrict q, double *restrict r) {
  for (size_t k = 0; k < N; k++) {
    const double *restrict ak = a + k * M;
    double *restrict qk = q + k * M;
    double nrm = 0.0;
    for (size_t i = 0; i < M; i++) {
      nrm += ak[i] * ak[i];
    }
    double rk = sqrt(nrm);
    r[k * N + k] = rk;
    double inv_rk = (rk != 0.0) ? (1.0 / rk) : 0.0;
    for (size_t i = 0; i < M; i++) {
      qk[i] = ak[i] * inv_rk;
    }
    for (size_t j = k + 1; j < N; j++) {
      double *restrict aj = a + j * M;
      double rkj = 0.0;
      for (size_t i = 0; i < M; i++) {
        rkj += qk[i] * aj[i];
      }
      r[k * N + j] = rkj;
      for (size_t i = 0; i < M; i++) {
        aj[i] -= qk[i] * rkj;
      }
    }
  }
}

static double ortho_error(const double *restrict q) {
  double max_err = 0.0;
  for (size_t a = 0; a < N; a += 12) {
    const double *restrict qa = q + a * M;
    for (size_t b = a; b < N; b += 12) {
      const double *restrict qb = q + b * M;
      double dp = 0.0;
      for (size_t i = 0; i < M; i++) {
        dp += qa[i] * qb[i];
      }
      double target = (a == b) ? 1.0 : 0.0;
      double err = fabs(dp - target);
      if (err > max_err) {
        max_err = err;
      }
    }
  }
  return max_err;
}

static uint64_t hash_qr(const double *restrict q, const double *restrict r, double err,
                        uint64_t seed_h) {
  uint64_t h = fnv_u64(seed_h, quantize_e5(err * 1000.0));
  for (size_t k = 0; k < N; k++) {
    h = fnv_u64(h, quantize_e5(r[k * N + k]));
  }
  for (size_t idx = 0; idx < MN; idx += 37) {
    h = fnv_u64(h, quantize_e5(q[idx]));
  }
  for (size_t ridx = 0; ridx < NN; ridx += 41) {
    h = fnv_u64(h, quantize_e5(r[ridx]));
  }
  return h;
}

int main(void) {
  double *a = (double *)calloc(MN, sizeof(double));
  double *q = (double *)calloc(MN, sizeof(double));
  double *r = (double *)calloc(NN, sizeof(double));
  if (!a || !q || !r) {
    free(a);
    free(q);
    free(r);
    return 1;
  }
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t round = 0; round < ROUNDS; round++) {
    init_gramschmidt(a, q, r, round);
    gramschmidt_qr(a, q, r);
    double err = ortho_error(q);
    h = hash_qr(q, r, err, h);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0024_polybench_gramschmidt checksum=%llu ns=%llu\n", (unsigned long long)h,
         (unsigned long long)(t1 - t0));
  free(a);
  free(q);
  free(r);
  return 0;
}
