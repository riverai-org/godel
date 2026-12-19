#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_SAMPLES 1024
#define N_FEAT 96
#define N_SWEEPS 35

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

static inline double soft_thresh(double z, double gamma) {
  if (z > gamma) return z - gamma;
  if (z < -gamma) return z + gamma;
  return 0.0;
}

static double solve_elastic_net(const double *restrict x_col, const double *restrict col_norm2,
                                double alpha, double l1_ratio, double *restrict w,
                                double *restrict resid, uint64_t *restrict out_nnz) {
  const double nf = (double)N_SAMPLES;
  const double l1_pen = nf * alpha * l1_ratio;
  const double l2_pen = nf * alpha * (1.0 - l1_ratio);
  for (size_t sw = 0; sw < N_SWEEPS; sw++) {
    for (size_t j = 0; j < N_FEAT; j++) {
      const double *restrict xj = x_col + j * N_SAMPLES;
      double w_old = w[j];
      double rho = 0.0;
      for (size_t i = 0; i < N_SAMPLES; i++) rho += xj[i] * resid[i];
      rho += col_norm2[j] * w_old;
      double w_new = soft_thresh(rho, l1_pen) / (col_norm2[j] + l2_pen);
      double delta = w_new - w_old;
      if (fabs(delta) > 1e-12) {
        w[j] = w_new;
        for (size_t i = 0; i < N_SAMPLES; i++) resid[i] -= delta * xj[i];
      }
    }
  }
  double rss = 0.0;
  for (size_t i = 0; i < N_SAMPLES; i++) rss += resid[i] * resid[i];
  double l1_sum = 0.0, l2_sum = 0.0;
  uint64_t nnz = 0;
  for (size_t j = 0; j < N_FEAT; j++) {
    double aw = fabs(w[j]);
    if (aw > 1e-6) nnz++;
    l1_sum += aw;
    l2_sum += w[j] * w[j];
  }
  *out_nnz = nnz;
  return 0.5 * rss / nf + alpha * l1_ratio * l1_sum + 0.5 * alpha * (1.0 - l1_ratio) * l2_sum;
}

int main(void) {
  double *x_col = (double *)malloc(N_FEAT * N_SAMPLES * sizeof(double));
  double col_norm2[N_FEAT], w[N_FEAT] = {0};
  double *y = (double *)malloc(N_SAMPLES * sizeof(double));
  double *resid = (double *)malloc(N_SAMPLES * sizeof(double));

  uint64_t rng = 0x06171a5500112233ULL;
  for (size_t j = 0; j < N_FEAT; j++) {
    double *xj = x_col + j * N_SAMPLES;
    double n2 = 0.0;
    for (size_t i = 0; i < N_SAMPLES; i++) {
      rng = splitmix64(rng);
      double v = u_sym(rng);
      xj[i] = v;
      n2 += v * v;
    }
    col_norm2[j] = n2;
  }
  for (size_t i = 0; i < N_SAMPLES; i++) {
    double yi = 0.0;
    for (size_t j = 0; j < 12; j++) {
      double sign = (j & 1) == 0 ? 1.5 : -1.25;
      yi += sign * x_col[j * 7 * N_SAMPLES + i];
    }
    rng = splitmix64(rng);
    y[i] = yi + u_sym(rng) * 0.25;
    resid[i] = y[i];
  }

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  double obj_sum = 0.0, alpha = 0.32;
  for (size_t p = 0; p < 5; p++) {
    uint64_t nnz = 0;
    obj_sum += solve_elastic_net(x_col, col_norm2, alpha, 0.75, w, resid, &nnz);
    checksum = fnv_mix(checksum, nnz);
    alpha *= 0.5;
  }
  uint64_t t1 = clock_ns();
  checksum = fnv_mix(checksum, quantize_1e5(obj_sum));
  printf("RESULT b0306_coord_descent_elastic_net checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(x_col); free(y); free(resid);
  return 0;
}
