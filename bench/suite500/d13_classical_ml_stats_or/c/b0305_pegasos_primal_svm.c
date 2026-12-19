#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_SAMPLES 4096
#define DIM 32
#define BATCH 64
#define N_STEPS 1200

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

static inline double dot_d(const double *restrict a, const double *restrict b) {
  double s = 0.0;
  for (size_t d = 0; d < DIM; d++) s += a[d] * b[d];
  return s;
}

static double train_pegasos(const double *restrict x, const double *restrict y, double lambda,
                            uint64_t seed, double *restrict w, double *restrict g_acc,
                            uint64_t *restrict out_c, uint64_t *restrict out_sv) {
  memset(w, 0, DIM * sizeof(double));
  double bias = 0.0;
  uint64_t rng = seed;
  const double inv_b = 1.0 / (double)BATCH;
  const double max_norm = 1.0 / sqrt(lambda);
  for (size_t step = 1; step <= N_STEPS; step++) {
    double eta = 1.0 / (lambda * (double)step);
    memset(g_acc, 0, DIM * sizeof(double));
    double bg = 0.0;
    for (size_t k = 0; k < BATCH; k++) {
      rng = splitmix64(rng);
      size_t i = (size_t)(rng % N_SAMPLES);
      double yi = y[i];
      const double *restrict xi = x + i * DIM;
      if (yi * (dot_d(w, xi) + bias) < 1.0) {
        for (size_t d = 0; d < DIM; d++) g_acc[d] += yi * xi[d];
        bg += yi;
      }
    }
    double shrink = 1.0 - eta * lambda, scale = eta * inv_b;
    double w2 = 0.0;
    for (size_t d = 0; d < DIM; d++) {
      double nw = shrink * w[d] + scale * g_acc[d];
      w[d] = nw;
      w2 += nw * nw;
    }
    bias += scale * bg;
    double wn = sqrt(w2);
    if (wn > max_norm) {
      double proj = max_norm / wn;
      for (size_t d = 0; d < DIM; d++) w[d] *= proj;
    }
  }
  double hinge_sum = 0.0;
  uint64_t correct = 0, sv_cnt = 0;
  for (size_t i = 0; i < N_SAMPLES; i++) {
    double m = y[i] * (dot_d(w, x + i * DIM) + bias);
    if (m > 0.0) correct++;
    if (m < 1.0) { hinge_sum += (1.0 - m); sv_cnt++; }
  }
  *out_c = correct;
  *out_sv = sv_cnt;
  return 0.5 * lambda * dot_d(w, w) + hinge_sum / (double)N_SAMPLES;
}

int main(void) {
  double *x = (double *)malloc(N_SAMPLES * DIM * sizeof(double));
  double *y = (double *)malloc(N_SAMPLES * sizeof(double));
  double true_w[DIM], w[DIM], g_acc[DIM];
  uint64_t rng = 0x0616570011223344ULL;
  for (size_t d = 0; d < DIM; d++) { rng = splitmix64(rng); true_w[d] = u_sym(rng); }
  for (size_t i = 0; i < N_SAMPLES; i++) {
    double *xi = x + i * DIM;
    for (size_t d = 0; d < DIM; d++) { rng = splitmix64(rng); xi[d] = u_sym(rng); }
    rng = splitmix64(rng);
    double s = dot_d(true_w, xi) + 0.1 + u_sym(rng) * 0.15;
    y[i] = s >= 0.0 ? 1.0 : -1.0;
  }
  uint64_t t0 = clock_ns();
  uint64_t c0, s0, c1, s1, c2, s2;
  double o0 = train_pegasos(x, y, 0.01, 0x0616a1ULL, w, g_acc, &c0, &s0);
  double o1 = train_pegasos(x, y, 0.003, 0x0616b2ULL, w, g_acc, &c1, &s1);
  double o2 = train_pegasos(x, y, 0.001, 0x0616c3ULL, w, g_acc, &c2, &s2);
  uint64_t t1 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = fnv_mix(checksum, quantize_1e5(o0 + o1 + o2));
  checksum = fnv_mix(checksum, c0 + c1 + c2);
  checksum = fnv_mix(checksum, s0 + s1 + s2);
  printf("RESULT b0305_pegasos_primal_svm checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(x); free(y);
  return 0;
}
