#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { BLOCKS = 131072 };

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

static inline int32_t round_f64_i32(double v) {
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  const double MAGIC_F64 = f64_of_bits(MAGIC_BITS);
  double shifted = v + MAGIC_F64;
  return (int32_t)(f64_to_bits(shifted) - MAGIC_BITS);
}

static void aan_dct_8x8(const double *restrict pix, size_t off,
                        const double *restrict inv_q, double *restrict ws,
                        int32_t *restrict out) {
  const double c1 = 0.7071067811865476, c2 = 0.5411961001461970;
  const double c3 = 0.7071067811865476, c4 = 1.3065629648763766;
  const double c5 = 0.3826834323650898;
  for (size_t r = 0; r < 8; r++) {
    size_t b = off + r * 8;
    double t0 = pix[b + 0] + pix[b + 7], t7 = pix[b + 0] - pix[b + 7];
    double t1 = pix[b + 1] + pix[b + 6], t6 = pix[b + 1] - pix[b + 6];
    double t2 = pix[b + 2] + pix[b + 5], t5 = pix[b + 2] - pix[b + 5];
    double t3 = pix[b + 3] + pix[b + 4], t4 = pix[b + 3] - pix[b + 4];
    double t10 = t0 + t3, t13 = t0 - t3, t11 = t1 + t2, t12 = t1 - t2;
    size_t wb = r * 8;
    ws[wb + 0] = t10 + t11;
    ws[wb + 4] = t10 - t11;
    double z1 = (t12 + t13) * c1;
    ws[wb + 2] = t13 + z1;
    ws[wb + 6] = t13 - z1;
    double d10 = t4 + t5, d11 = t5 + t6, d12 = t6 + t7;
    double z5 = (d10 - d12) * c5;
    double z2 = c2 * d10 + z5, z4 = c4 * d12 + z5, z3 = d11 * c3;
    double z11 = t7 + z3, z13 = t7 - z3;
    ws[wb + 5] = z13 + z2;
    ws[wb + 3] = z13 - z2;
    ws[wb + 1] = z11 + z4;
    ws[wb + 7] = z11 - z4;
  }
  for (size_t c = 0; c < 8; c++) {
    double t0 = ws[0 + c] + ws[56 + c], t7 = ws[0 + c] - ws[56 + c];
    double t1 = ws[8 + c] + ws[48 + c], t6 = ws[8 + c] - ws[48 + c];
    double t2 = ws[16 + c] + ws[40 + c], t5 = ws[16 + c] - ws[40 + c];
    double t3 = ws[24 + c] + ws[32 + c], t4 = ws[24 + c] - ws[32 + c];
    double t10 = t0 + t3, t13 = t0 - t3, t11 = t1 + t2, t12 = t1 - t2;
    out[0 + c] = round_f64_i32((t10 + t11) * inv_q[0 + c]);
    out[32 + c] = round_f64_i32((t10 - t11) * inv_q[32 + c]);
    double z1 = (t12 + t13) * c1;
    out[16 + c] = round_f64_i32((t13 + z1) * inv_q[16 + c]);
    out[48 + c] = round_f64_i32((t13 - z1) * inv_q[48 + c]);
    double d10 = t4 + t5, d11 = t5 + t6, d12 = t6 + t7;
    double z5 = (d10 - d12) * c5;
    double z2 = c2 * d10 + z5, z4 = c4 * d12 + z5, z3 = d11 * c3;
    double z11 = t7 + z3, z13 = t7 - z3;
    out[40 + c] = round_f64_i32((z13 + z2) * inv_q[40 + c]);
    out[24 + c] = round_f64_i32((z13 - z2) * inv_q[24 + c]);
    out[8 + c] = round_f64_i32((z11 + z4) * inv_q[8 + c]);
    out[56 + c] = round_f64_i32((z11 - z4) * inv_q[56 + c]);
  }
}

int main(void) {
  const int32_t q_ints[64] = {
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99
  };
  const double aan_scale[8] = {
    1.0, 1.3870398453221475, 1.3065629648763766, 1.1758756024193588,
    1.0, 0.7856949583871022, 0.5411961001461970, 0.2758993792829431
  };
  double inv_q[64];
  for (size_t v = 0; v < 8; v++) {
    for (size_t u = 0; u < 8; u++) {
      inv_q[v * 8 + u] = 1.0 / (8.0 * aan_scale[v] * aan_scale[u] * (double)q_ints[v * 8 + u]);
    }
  }
  double *pix = (double *)calloc(BLOCKS * 64, sizeof(double));
  for (size_t b = 0; b < BLOCKS; b++) {
    for (size_t k = 0; k < 64; k++) {
      int64_t val = (int64_t)((b * 31 + k * 17 + (b ^ k)) % 256) - 128;
      pix[b * 64 + k] = (double)val + 0.13;
    }
  }
  double ws[64];
  int32_t out[64];
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t b = 0; b < BLOCKS; b++) {
    aan_dct_8x8(pix, b * 64, inv_q, ws, out);
    uint64_t bsum = 0;
    for (size_t k = 0; k < 64; k++) bsum += (uint64_t)(int64_t)out[k];
    h = (h ^ bsum ^ (uint64_t)(int64_t)out[0]) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d36_separable_dct8x8_aan checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(pix);
  return 0;
}
