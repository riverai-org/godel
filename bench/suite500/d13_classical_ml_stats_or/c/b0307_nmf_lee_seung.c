#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define M 192
#define N 160
#define R 16
#define FROB_ITERS 50
#define KL_ITERS 20
#define EPS 1e-9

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

static void nmf_frob_step(const double *restrict v, double *restrict w, double *restrict h,
                          double *restrict wt_v, double *restrict wt_w,
                          double *restrict num_w, double *restrict h_ht) {
  memset(wt_v, 0, R * N * sizeof(double));
  for (size_t i = 0; i < M; i++) {
    const double *restrict wi = w + i * R;
    const double *restrict vi = v + i * N;
    for (size_t r = 0; r < R; r++) {
      double wir = wi[r];
      double *restrict tr = wt_v + r * N;
      for (size_t j = 0; j < N; j++) tr[j] += wir * vi[j];
    }
  }
  memset(wt_w, 0, R * R * sizeof(double));
  for (size_t i = 0; i < M; i++) {
    const double *restrict wi = w + i * R;
    for (size_t r1 = 0; r1 < R; r1++) {
      double wr1 = wi[r1];
      for (size_t r2 = 0; r2 < R; r2++) wt_w[r1 * R + r2] += wr1 * wi[r2];
    }
  }
  for (size_t r = 0; r < R; r++) {
    double *restrict hr = h + r * N;
    const double *restrict wvr = wt_v + r * N;
    const double *restrict gr = wt_w + r * R;
    for (size_t j = 0; j < N; j++) {
      double den = EPS;
      for (size_t k = 0; k < R; k++) den += gr[k] * h[k * N + j];
      hr[j] *= wvr[j] / den;
    }
  }
  for (size_t i = 0; i < M; i++) {
    const double *restrict vi = v + i * N;
    double *restrict ni = num_w + i * R;
    for (size_t r = 0; r < R; r++) {
      const double *restrict hr = h + r * N;
      double s = 0.0;
      for (size_t j = 0; j < N; j++) s += vi[j] * hr[j];
      ni[r] = s;
    }
  }
  for (size_t r1 = 0; r1 < R; r1++) {
    const double *restrict h1 = h + r1 * N;
    for (size_t r2 = 0; r2 < R; r2++) {
      const double *restrict h2 = h + r2 * N;
      double s = 0.0;
      for (size_t j = 0; j < N; j++) s += h1[j] * h2[j];
      h_ht[r1 * R + r2] = s;
    }
  }
  for (size_t i = 0; i < M; i++) {
    double *restrict wi = w + i * R;
    const double *restrict ni = num_w + i * R;
    for (size_t r = 0; r < R; r++) {
      double den = EPS;
      for (size_t k = 0; k < R; k++) den += wi[k] * h_ht[k * R + r];
      wi[r] *= ni[r] / den;
    }
  }
}

static void nmf_kl_step(const double *restrict v, double *restrict w, double *restrict h,
                        double *restrict wh) {
  double col_sum[R], row_sum[R];
  for (size_t i = 0; i < M; i++) {
    const double *restrict wi = w + i * R;
    const double *restrict vi = v + i * N;
    double *restrict whi = wh + i * N;
    for (size_t j = 0; j < N; j++) {
      double s = EPS;
      for (size_t r = 0; r < R; r++) s += wi[r] * h[r * N + j];
      whi[j] = vi[j] / s;
    }
  }
  for (size_t r = 0; r < R; r++) {
    double cs = EPS;
    for (size_t i = 0; i < M; i++) cs += w[i * R + r];
    col_sum[r] = 1.0 / cs;
  }
  for (size_t r = 0; r < R; r++) {
    double *restrict hr = h + r * N;
    double inv_cs = col_sum[r];
    for (size_t j = 0; j < N; j++) {
      double acc = 0.0;
      for (size_t i = 0; i < M; i++) acc += w[i * R + r] * wh[i * N + j];
      hr[j] *= acc * inv_cs;
    }
  }
  for (size_t r = 0; r < R; r++) {
    const double *restrict hr = h + r * N;
    double rs = EPS;
    for (size_t j = 0; j < N; j++) rs += hr[j];
    row_sum[r] = 1.0 / rs;
  }
  for (size_t i = 0; i < M; i++) {
    const double *restrict wi = w + i * R;
    const double *restrict vi = v + i * N;
    double *restrict whi = wh + i * N;
    for (size_t j = 0; j < N; j++) {
      double s = EPS;
      for (size_t r = 0; r < R; r++) s += wi[r] * h[r * N + j];
      whi[j] = vi[j] / s;
    }
  }
  for (size_t i = 0; i < M; i++) {
    double *restrict wi = w + i * R;
    const double *restrict whi = wh + i * N;
    for (size_t r = 0; r < R; r++) {
      const double *restrict hr = h + r * N;
      double acc = 0.0;
      for (size_t j = 0; j < N; j++) acc += whi[j] * hr[j];
      wi[r] *= acc * row_sum[r];
    }
  }
}

int main(void) {
  double *v = (double *)malloc(M * N * sizeof(double));
  double *w = (double *)malloc(M * R * sizeof(double));
  double *h = (double *)malloc(R * N * sizeof(double));
  double *wt_v = (double *)malloc(R * N * sizeof(double));
  double *wt_w = (double *)malloc(R * R * sizeof(double));
  double *num_w = (double *)malloc(M * R * sizeof(double));
  double *h_ht = (double *)malloc(R * R * sizeof(double));
  double *wh = (double *)malloc(M * N * sizeof(double));

  uint64_t rng = 0x0620aa1100112233ULL;
  for (size_t i = 0; i < M * R; i++) { rng = splitmix64(rng); w[i] = 0.1 + u01(rng); }
  for (size_t i = 0; i < R * N; i++) { rng = splitmix64(rng); h[i] = 0.1 + u01(rng); }
  for (size_t i = 0; i < M; i++) {
    for (size_t j = 0; j < N; j++) {
      double s = 0.0;
      for (size_t r = 0; r < R; r++) s += w[i * R + r] * h[r * N + j];
      rng = splitmix64(rng);
      v[i * N + j] = s + u01(rng) * 0.25 + 0.05;
    }
  }
  for (size_t i = 0; i < M * R; i++) { rng = splitmix64(rng); w[i] = 0.2 + u01(rng); }
  for (size_t i = 0; i < R * N; i++) { rng = splitmix64(rng); h[i] = 0.2 + u01(rng); }

  uint64_t t0 = clock_ns();
  for (size_t it = 0; it < FROB_ITERS; it++) nmf_frob_step(v, w, h, wt_v, wt_w, num_w, h_ht);
  double frob_err = 0.0;
  for (size_t i = 0; i < M; i++) {
    for (size_t j = 0; j < N; j++) {
      double s = 0.0;
      for (size_t r = 0; r < R; r++) s += w[i * R + r] * h[r * N + j];
      double d = v[i * N + j] - s;
      frob_err += d * d;
    }
  }
  for (size_t it = 0; it < KL_ITERS; it++) nmf_kl_step(v, w, h, wh);
  double kl_err = 0.0;
  for (size_t i = 0; i < M; i++) {
    for (size_t j = 0; j < N; j++) {
      double s = EPS;
      for (size_t r = 0; r < R; r++) s += w[i * R + r] * h[r * N + j];
      double vij = v[i * N + j];
      kl_err += vij * log(vij / s) - vij + s;
    }
  }
  uint64_t t1 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = fnv_mix(checksum, quantize_1e4(sqrt(frob_err)));
  checksum = fnv_mix(checksum, quantize_1e4(kl_err));
  printf("RESULT b0307_nmf_lee_seung checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(v); free(w); free(h); free(wt_v); free(wt_w); free(num_w); free(h_ht); free(wh);
  return 0;
}
