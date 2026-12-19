#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { BLOCKS = 8192 };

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

static void dct8x8_block_naive(const double *restrict pix, size_t off,
                               const double *restrict cos_tbl,
                               const double *restrict inv_q,
                               int32_t *restrict out) {
  for (size_t v = 0; v < 8; v++) {
    for (size_t u = 0; u < 8; u++) {
      double sum = 0.0;
      for (size_t y = 0; y < 8; y++) {
        double cy = cos_tbl[v * 8 + y];
        for (size_t x = 0; x < 8; x++) {
          sum += pix[off + y * 8 + x] * cos_tbl[u * 8 + x] * cy;
        }
      }
      out[v * 8 + u] = round_f64_i32(sum * inv_q[v * 8 + u]);
    }
  }
}

int main(void) {
  const double c0 = 0.3535533905932738, c1 = 0.4903926402016152;
  const double c2 = 0.4619397662556434, c3 = 0.4157348061512726;
  const double c4 = 0.3535533905932738, c5 = 0.2777851165098011;
  const double c6 = 0.1913417161825449, c7 = 0.0975451610080641;
  const double cos_tbl[64] = {
    c0, c0, c0, c0, c0, c0, c0, c0,
    c1, c3, c5, c7, -c7, -c5, -c3, -c1,
    c2, c6, -c6, -c2, -c2, -c6, c6, c2,
    c3, -c7, -c1, -c5, c5, c1, c7, -c3,
    c4, -c4, -c4, c4, c4, -c4, -c4, c4,
    c5, -c1, c7, c3, -c3, -c7, c1, -c5,
    c6, -c2, c2, -c6, -c6, c2, -c2, c6,
    c7, -c5, c3, -c1, c1, -c3, c5, -c7
  };
  const int32_t q_ints[64] = {
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99
  };
  double inv_q[64];
  for (size_t i = 0; i < 64; i++) inv_q[i] = 1.0 / (double)q_ints[i];
  double *pix = (double *)calloc(BLOCKS * 64, sizeof(double));
  for (size_t b = 0; b < BLOCKS; b++) {
    for (size_t k = 0; k < 64; k++) {
      int64_t val = (int64_t)((b * 31 + k * 17 + (b ^ k)) % 256) - 128;
      pix[b * 64 + k] = (double)val + 0.13;
    }
  }
  int32_t out[64];
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t b = 0; b < BLOCKS; b++) {
    dct8x8_block_naive(pix, b * 64, cos_tbl, inv_q, out);
    for (size_t k = 0; k < 64; k++) {
      h = (h ^ (uint64_t)(int64_t)out[k]) * 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d14_dct8x8_jpeg_naive checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(pix);
  return 0;
}
