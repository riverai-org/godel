#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_PTS 4096
#define DIM 12
#define K 8
#define ITERS 25
#define LOG_2PI 1.8378770664093453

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
  double *x = (double *)malloc(N_PTS * DIM * sizeof(double));
  double true_mu[K * DIM];
  double pi[K], mu[K * DIM], var_d[K * DIM], inv_var[K * DIM], log_norm[K];
  double nk[K], mu_acc[K * DIM], sq_acc[K * DIM], log_p[K];

  uint64_t rng = 0x0610900011223344ULL;
  for (size_t k = 0; k < K; k++) {
    for (size_t d = 0; d < DIM; d++) {
      rng = splitmix64(rng);
      true_mu[k * DIM + d] = (u01(rng) - 0.5) * 10.0;
    }
  }
  for (size_t i = 0; i < N_PTS; i++) {
    size_t k = i % K;
    double spread = 0.6 + 0.15 * (double)k;
    for (size_t d = 0; d < DIM; d++) {
      double s = 0.0;
      for (size_t u = 0; u < 3; u++) { rng = splitmix64(rng); s += u01(rng); }
      x[i * DIM + d] = true_mu[k * DIM + d] + (s - 1.5) * spread;
    }
  }
  for (size_t k = 0; k < K; k++) {
    pi[k] = 1.0 / (double)K;
    size_t src = (k * 113 + 7) % N_PTS;
    memcpy(mu + k * DIM, x + src * DIM, DIM * sizeof(double));
    for (size_t d = 0; d < DIM; d++) var_d[k * DIM + d] = 1.5;
  }

  uint64_t t0 = clock_ns();
  double total_ll = 0.0;
  const double inv_n = 1.0 / (double)N_PTS;
  const double dim_c = (double)DIM * LOG_2PI;
  for (size_t it = 0; it < ITERS; it++) {
    for (size_t k = 0; k < K; k++) {
      double log_det = 0.0;
      size_t kb = k * DIM;
      for (size_t d = 0; d < DIM; d++) {
        double v = var_d[kb + d];
        inv_var[kb + d] = 1.0 / v;
        log_det += log(v);
      }
      log_norm[k] = log(pi[k]) - 0.5 * (dim_c + log_det);
      nk[k] = 0.0;
    }
    memset(mu_acc, 0, sizeof(mu_acc));
    memset(sq_acc, 0, sizeof(sq_acc));
    total_ll = 0.0;
    for (size_t i = 0; i < N_PTS; i++) {
      const double *restrict xi = x + i * DIM;
      double max_lp = -1e30;
      for (size_t k = 0; k < K; k++) {
        const double *restrict mk = mu + k * DIM;
        const double *restrict ivk = inv_var + k * DIM;
        double q = 0.0;
        for (size_t d = 0; d < DIM; d++) {
          double diff = xi[d] - mk[d];
          q += diff * diff * ivk[d];
        }
        double lp = log_norm[k] - 0.5 * q;
        log_p[k] = lp;
        if (lp > max_lp) max_lp = lp;
      }
      double sum_exp = 0.0;
      for (size_t k = 0; k < K; k++) {
        double w = exp(log_p[k] - max_lp);
        log_p[k] = w;
        sum_exp += w;
      }
      total_ll += max_lp + log(sum_exp);
      double inv_s = 1.0 / sum_exp;
      for (size_t k = 0; k < K; k++) {
        double r = log_p[k] * inv_s;
        nk[k] += r;
        double *restrict ma = mu_acc + k * DIM;
        double *restrict sa = sq_acc + k * DIM;
        for (size_t d = 0; d < DIM; d++) {
          double xv = xi[d];
          ma[d] += r * xv;
          sa[d] += r * xv * xv;
        }
      }
    }
    for (size_t k = 0; k < K; k++) {
      double n_k = nk[k] > 1e-6 ? nk[k] : 1e-6;
      double p = n_k * inv_n;
      pi[k] = p > 1e-4 ? p : 1e-4;
      double inv_nk = 1.0 / n_k;
      size_t kb = k * DIM;
      for (size_t d = 0; d < DIM; d++) {
        double m = mu_acc[kb + d] * inv_nk;
        mu[kb + d] = m;
        double v = sq_acc[kb + d] * inv_nk - m * m;
        var_d[kb + d] = v > 1e-3 ? v : 1e-3;
      }
    }
  }
  double trace_var = 0.0;
  for (size_t k = 0; k < K * DIM; k++) trace_var += var_d[k];
  uint64_t t1 = clock_ns();

  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = fnv_mix(checksum, quantize_1e4(total_ll));
  checksum = fnv_mix(checksum, quantize_1e4(trace_var));
  for (size_t k = 0; k < K; k++) checksum = fnv_mix(checksum, quantize_1e4(pi[k]));
  printf("RESULT b0301_gmm_em_diagonal checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(x);
  return 0;
}
