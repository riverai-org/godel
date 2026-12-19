#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 256, NN = 65536, ROUNDS = 5 };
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
  double sh = v * 10000.0 + f64_of_bits(magic_bits);
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static void gemm_base(const double *restrict a, const double *restrict b,
                      double *restrict c, size_t n) {
  memset(c, 0, n * n * sizeof(double));
  for (size_t i = 0; i < n; i++) {
    double *ci = c + i * n;
    for (size_t k = 0; k < n; k++) {
      double aik = a[i * n + k];
      const double *bk = b + k * n;
      for (size_t j = 0; j < n; j++) ci[j] += aik * bk[j];
    }
  }
}

static void extract_quad(const double *restrict src, double *restrict dst,
                         size_t h, size_t qr, size_t qc) {
  size_t n = 2 * h, r0 = qr * h, c0 = qc * h;
  for (size_t i = 0; i < h; i++)
    memcpy(dst + i * h, src + (r0 + i) * n + c0, h * sizeof(double));
}

static void mat_add(const double *restrict a, const double *restrict b, double *restrict o, size_t len) {
  for (size_t i = 0; i < len; i++) o[i] = a[i] + b[i];
}
static void mat_sub(const double *restrict a, const double *restrict b, double *restrict o, size_t len) {
  for (size_t i = 0; i < len; i++) o[i] = a[i] - b[i];
}

static void strassen_mul(const double *restrict a, const double *restrict b,
                         double *restrict c, size_t n, size_t depth) {
  if (depth == 0 || (n & 1) == 1 || n <= 64) { gemm_base(a, b, c, n); return; }
  size_t h = n / 2, hh = h * h;
  double *buf = (double *)malloc(17 * hh * sizeof(double));
  double *a11 = buf, *a12 = a11 + hh, *a21 = a12 + hh, *a22 = a21 + hh;
  double *b11 = a22 + hh, *b12 = b11 + hh, *b21 = b12 + hh, *b22 = b21 + hh;
  double *s1 = b22 + hh, *s2 = s1 + hh;
  double *m1 = s2 + hh, *m2 = m1 + hh, *m3 = m2 + hh, *m4 = m3 + hh;
  double *m5 = m4 + hh, *m6 = m5 + hh, *m7 = m6 + hh;
  extract_quad(a, a11, h, 0, 0); extract_quad(a, a12, h, 0, 1);
  extract_quad(a, a21, h, 1, 0); extract_quad(a, a22, h, 1, 1);
  extract_quad(b, b11, h, 0, 0); extract_quad(b, b12, h, 0, 1);
  extract_quad(b, b21, h, 1, 0); extract_quad(b, b22, h, 1, 1);

  mat_add(a11, a22, s1, hh); mat_add(b11, b22, s2, hh); strassen_mul(s1, s2, m1, h, depth - 1);
  mat_add(a21, a22, s1, hh); strassen_mul(s1, b11, m2, h, depth - 1);
  mat_sub(b12, b22, s2, hh); strassen_mul(a11, s2, m3, h, depth - 1);
  mat_sub(b21, b11, s2, hh); strassen_mul(a22, s2, m4, h, depth - 1);
  mat_add(a11, a12, s1, hh); strassen_mul(s1, b22, m5, h, depth - 1);
  mat_sub(a21, a11, s1, hh); mat_add(b11, b12, s2, hh); strassen_mul(s1, s2, m6, h, depth - 1);
  mat_sub(a12, a22, s1, hh); mat_add(b21, b22, s2, hh); strassen_mul(s1, s2, m7, h, depth - 1);

  for (size_t i = 0; i < h; i++) {
    size_t r_top = i * n, r_bot = (i + h) * n, r_sub = i * h;
    for (size_t j = 0; j < h; j++) {
      size_t k = r_sub + j;
      c[r_top + j] = m1[k] + m4[k] - m5[k] + m7[k];
      c[r_top + h + j] = m3[k] + m5[k];
      c[r_bot + j] = m2[k] + m4[k];
      c[r_bot + h + j] = m1[k] - m2[k] + m3[k] + m6[k];
    }
  }
  free(buf);
}

int main(void) {
  double *a = (double *)calloc(NN, sizeof(double));
  double *b = (double *)calloc(NN, sizeof(double));
  double *c = (double *)calloc(NN, sizeof(double));
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t rd = 0; rd < ROUNDS; rd++) {
    uint64_t rng = 0x44857a5500000001ULL + (uint64_t)rd * 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < NN; i++) {
      rng = splitmix64(rng); a[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.002;
      rng = splitmix64(rng); b[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.002;
    }
    strassen_mul(a, b, c, N, 2);
    double tr = 0.0, s2 = 0.0;
    for (size_t i = 0; i < N; i++) tr += c[i * N + i];
    for (size_t i = 0; i < NN; i++) s2 += c[i] * c[i];
    h = fnv_u64(h, quantize_e4(tr));
    h = fnv_u64(h, quantize_e4(sqrt(s2)));
    for (size_t k = 0; k < 128; k++) h = fnv_u64(h, quantize_e4(c[k * 509]));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0219_strassen_matmul checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(a); free(b); free(c);
  return 0;
}
