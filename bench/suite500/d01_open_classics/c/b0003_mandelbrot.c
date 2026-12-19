#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t mandelbrot_1600(uint8_t *restrict out) {
  const double inv_n = 2.0 / 1600.0;
  size_t out_idx = 0;
  for (size_t y = 0; y < 1600; y++) {
    double ci = (double)y * inv_n - 1.0;
    uint8_t byte_acc = 0;
    size_t bit_num = 0;
    for (size_t x = 0; x < 1600; x++) {
      double cr = (double)x * inv_n - 1.5;
      double zr = 0.0, zi = 0.0, tr = 0.0, ti = 0.0;
      for (size_t iter = 0; iter < 50 && (tr + ti <= 4.0); iter++) {
        zi = 2.0 * zr * zi + ci;
        zr = tr - ti + cr;
        tr = zr * zr;
        ti = zi * zi;
      }
      byte_acc = (uint8_t)(byte_acc << 1);
      if (tr + ti <= 4.0) byte_acc |= 1;
      bit_num++;
      if (bit_num == 8) {
        out[out_idx++] = byte_acc;
        byte_acc = 0;
        bit_num = 0;
      }
    }
  }
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < 320000; i++) {
    h = (h ^ (uint64_t)out[i]) * 1099511628211ULL;
  }
  return h;
}

int main(void) {
  uint8_t *out = (uint8_t *)calloc(320000, 1);
  uint64_t t0 = clock_ns();
  uint64_t checksum = mandelbrot_1600(out);
  uint64_t t1 = clock_ns();
  printf("RESULT b0003_mandelbrot checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(out);
  return 0;
}
