#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 80, NN = 6400, ROUNDS = 4, MAX_SWEEPS = 12 };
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

static void init_sym(double *restrict a0, double *restrict a, double *restrict v,
                     size_t n, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < n; j++) v[i * n + j] = (i == j) ? 1.0 : 0.0;
    for (size_t j = 0; j < i; j++) {
      rng = splitmix64(rng);
      double x = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.0025;
      a0[i * n + j] = x; a0[j * n + i] = x;
      a[i * n + j] = x; a[j * n + i] = x;
    }
    rng = splitmix64(rng);
    double d = (double)((int64_t)i * 3 - (int64_t)n) * 0.15 +
               ((double)(int64_t)(rng & 255ULL) - 128.0) * 0.001;
    a0[i * n + i] = d;
    a[i * n + i] = d;
  }
}

static inline void jacobi_rotate(double *restrict a, double *restrict v,
                                 size_t n, size_t p, size_t q) {
  double apq = a[p * n + q];
  if (fabs(apq) > 1.0e-13) {
    double app = a[p * n + p];
    double aqq = a[q * n + q];
    double tau = (aqq - app) / (2.0 * apq);
    double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                            : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
    double c = 1.0 / sqrt(1.0 + t * t);
    double s = t * c;
    a[p * n + p] = app - t * apq;
    a[q * n + q] = aqq + t * apq;
    a[p * n + q] = 0.0;
    a[q * n + p] = 0.0;
    for (size_t r = 0; r < n; r++) {
      if (r != p && r != q) {
        double arp = a[r * n + p], arq = a[r * n + q];
        double nrp = c * arp - s * arq;
        double nrq = s * arp + c * arq;
        a[r * n + p] = nrp; a[p * n + r] = nrp;
        a[r * n + q] = nrq; a[q * n + r] = nrq;
      }
      double vrp = v[r * n + p], vrq = v[r * n + q];
      v[r * n + p] = c * vrp - s * vrq;
      v[r * n + q] = s * vrp + c * vrq;
    }
  }
}

static void jacobi_sym_eig(double *restrict a, double *restrict v,
                           double *restrict eig, size_t n) {
  for (size_t sweep = 0; sweep < MAX_SWEEPS; sweep++) {
    double off2 = 0.0;
    for (size_t p = 0; p < n; p++) {
      for (size_t q = p + 1; q < n; q++) {
        double apq = a[p * n + q];
        off2 += apq * apq;
        jacobi_rotate(a, v, n, p, q);
      }
    }
    if (off2 < 1.0e-22) break;
  }
  for (size_t i = 0; i < n; i++) eig[i] = a[i * n + i];
  for (size_t i = 1; i < n; i++) {
    double key = eig[i];
    size_t j = i;
    while (j > 0 && eig[j - 1] > key) { eig[j] = eig[j - 1]; j--; }
    eig[j] = key;
  }
}

static double verify_eig(const double *restrict a0, const double *restrict a,
                         const double *restrict v, size_t n) {
  double max_err = 0.0;
  for (size_t k = 0; k < n; k += 8) {
    double dk = a[k * n + k];
    for (size_t i = 0; i < n; i++) {
      const double *ri = a0 + i * n;
      double av = 0.0;
      for (size_t j = 0; j < n; j++) av += ri[j] * v[j * n + k];
      double err = fabs(av - dk * v[i * n + k]);
      if (err > max_err) max_err = err;
    }
  }
  return max_err;
}

int main(void) {
  double *a0 = (double *)calloc(NN, sizeof(double));
  double *a = (double *)calloc(NN, sizeof(double));
  double *v = (double *)calloc(NN, sizeof(double));
  double *eig = (double *)calloc(N, sizeof(double));
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t rd = 0; rd < ROUNDS; rd++) {
    init_sym(a0, a, v, N, 0x407eac0000000001ULL + (uint64_t)rd * 0x9e3779b97f4a7c15ULL);
    jacobi_sym_eig(a, v, eig, N);
    double err = verify_eig(a0, a, v, N);
    h = fnv_u64(h, quantize_e4(err * 1000.0));
    for (size_t i = 0; i < N; i++) h = fnv_u64(h, quantize_e4(eig[i]));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0201_jacobi_sym_eig checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(a0); free(a); free(v); free(eig);
  return 0;
}
