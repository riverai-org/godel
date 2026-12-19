#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { CIN = 32, COUT = 64, HEIGHT = 32, WIDTH = 32, HW = 1024, KDIM = 288, ROUNDS = 3 };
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

static inline uint64_t quantize_e3(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  const double magic = f64_of_bits(magic_bits);
  double sh = v * 1000.0 + magic;
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static void init_conv(double *restrict x, double *restrict w, double *restrict bias,
                      uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < CIN * HW; i++) {
    rng = splitmix64(rng);
    x[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.0025;
  }
  for (size_t i = 0; i < COUT * KDIM; i++) {
    rng = splitmix64(rng);
    w[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.0012;
  }
  for (size_t c = 0; c < COUT; c++) {
    rng = splitmix64(rng);
    bias[c] = ((double)(int64_t)(rng & 255ULL) - 128.0) * 0.001;
  }
}

static void im2col_3x3(const double *restrict x, double *restrict col) {
  for (size_t c = 0; c < CIN; c++) {
    const double *xc = x + c * HW;
    for (size_t kh = 0; kh < 3; kh++) {
      for (size_t kw = 0; kw < 3; kw++) {
        double *row = col + (c * 9 + kh * 3 + kw) * HW;
        for (size_t oh = 0; oh < HEIGHT; oh++) {
          size_t ih_plus = oh + kh;
          double *col_row = row + oh * WIDTH;
          if (ih_plus >= 1 && ih_plus <= HEIGHT) {
            const double *x_row = xc + (ih_plus - 1) * WIDTH;
            for (size_t ow = 0; ow < WIDTH; ow++) {
              size_t iw_plus = ow + kw;
              col_row[ow] = (iw_plus >= 1 && iw_plus <= WIDTH) ? x_row[iw_plus - 1] : 0.0;
            }
          } else {
            for (size_t ow = 0; ow < WIDTH; ow++) col_row[ow] = 0.0;
          }
        }
      }
    }
  }
}

static inline double relu(double v) { return (v > 0.0) ? v : 0.0; }

static void gemm_bias_relu(const double *restrict w, const double *restrict col,
                           const double *restrict bias, double *restrict out) {
  for (size_t m = 0; m < COUT; m += 4) {
    const double *w0 = w + m * KDIM;
    const double *w1 = w + (m + 1) * KDIM;
    const double *w2 = w + (m + 2) * KDIM;
    const double *w3 = w + (m + 3) * KDIM;
    double b0 = bias[m], b1 = bias[m + 1], b2 = bias[m + 2], b3 = bias[m + 3];
    double *o0 = out + m * HW;
    double *o1 = out + (m + 1) * HW;
    double *o2 = out + (m + 2) * HW;
    double *o3 = out + (m + 3) * HW;
    for (size_t j = 0; j < HW; j += 4) {
      double c00 = b0, c01 = b0, c02 = b0, c03 = b0;
      double c10 = b1, c11 = b1, c12 = b1, c13 = b1;
      double c20 = b2, c21 = b2, c22 = b2, c23 = b2;
      double c30 = b3, c31 = b3, c32 = b3, c33 = b3;
      for (size_t k = 0; k < KDIM; k++) {
        const double *cr = col + k * HW + j;
        double x0 = cr[0], x1 = cr[1], x2 = cr[2], x3 = cr[3];
        double a0 = w0[k], a1 = w1[k], a2 = w2[k], a3 = w3[k];
        c00 += a0 * x0; c01 += a0 * x1; c02 += a0 * x2; c03 += a0 * x3;
        c10 += a1 * x0; c11 += a1 * x1; c12 += a1 * x2; c13 += a1 * x3;
        c20 += a2 * x0; c21 += a2 * x1; c22 += a2 * x2; c23 += a2 * x3;
        c30 += a3 * x0; c31 += a3 * x1; c32 += a3 * x2; c33 += a3 * x3;
      }
      o0[j] = relu(c00); o0[j + 1] = relu(c01); o0[j + 2] = relu(c02); o0[j + 3] = relu(c03);
      o1[j] = relu(c10); o1[j + 1] = relu(c11); o1[j + 2] = relu(c12); o1[j + 3] = relu(c13);
      o2[j] = relu(c20); o2[j + 1] = relu(c21); o2[j + 2] = relu(c22); o2[j + 3] = relu(c23);
      o3[j] = relu(c30); o3[j + 1] = relu(c31); o3[j + 2] = relu(c32); o3[j + 3] = relu(c33);
    }
  }
}

static uint64_t hash_conv(const double *restrict out, uint64_t seed) {
  uint64_t h = seed;
  double sum = 0.0, sq = 0.0;
  for (size_t i = 0; i < COUT * HW; i++) {
    double v = out[i];
    sum += v;
    sq += v * v;
  }
  for (size_t c = 0; c < COUT; c++) {
    double csum = 0.0;
    const double *row = out + c * HW;
    for (size_t i = 0; i < HW; i++) csum += row[i];
    h = fnv_u64(h, quantize_e3(csum));
  }
  h = fnv_u64(h, quantize_e3(sum));
  return fnv_u64(h, quantize_e3(sq));
}

int main(void) {
  double *x = (double *)calloc(CIN * HW, sizeof(double));
  double *w = (double *)calloc(COUT * KDIM, sizeof(double));
  double *bias = (double *)calloc(COUT, sizeof(double));
  double *col = (double *)calloc(KDIM * HW, sizeof(double));
  double *out = (double *)calloc(COUT * HW, sizeof(double));
  if (!x || !w || !bias || !col || !out) return 1;

  init_conv(x, w, bias, 0x6640c0a200001357ULL);
  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    im2col_3x3(x, col);
    gemm_bias_relu(w, col, bias, out);
    checksum = hash_conv(out, checksum);
    double delta = (double)(r + 1) * 0.002;
    for (size_t c = 0; c < CIN; c++) x[c * HW + r] += delta;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0327_conv2d_im2col_gemm checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(x); free(w); free(bias); free(col); free(out);
  return 0;
}
