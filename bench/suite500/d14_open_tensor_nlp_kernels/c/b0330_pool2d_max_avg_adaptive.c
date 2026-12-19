#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  PLANES = 256,
  HEIGHT = 32,
  WIDTH = 32,
  HW = 1024,
  OH = 16,
  OW = 16,
  OHW = 256,
  AH = 7,
  AW = 7,
  AHW = 49,
  ROUNDS = 12
};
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

static void init_pool(double *restrict x, double *restrict dy_pool, double *restrict dy_adap,
                      uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < PLANES * HW; i++) {
    rng = splitmix64(rng);
    x[i] = ((double)(int64_t)(rng & 2047ULL) - 1024.0) * 0.002;
  }
  for (size_t i = 0; i < PLANES * OHW; i++) {
    rng = splitmix64(rng);
    dy_pool[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.0015;
  }
  for (size_t i = 0; i < PLANES * AHW; i++) {
    rng = splitmix64(rng);
    dy_adap[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.002;
  }
}

static void maxpool2d_fwd_bwd(const double *restrict x, const double *restrict dy,
                              double *restrict y, size_t *restrict argmax, double *restrict dx) {
  for (size_t i = 0; i < PLANES * HW; i++) dx[i] = 0.0;
  for (size_t p = 0; p < PLANES; p++) {
    const size_t xb = p * HW, yb = p * OHW;
    for (size_t oy = 0; oy < OH; oy++) {
      const size_t r0 = xb + oy * 2 * WIDTH;
      const size_t r1 = xb + (oy * 2 + 1) * WIDTH;
      for (size_t ox = 0; ox < OW; ox++) {
        const size_t ix = ox * 2;
        double best_v = x[r0 + ix];
        size_t best_i = r0 + ix;
        if (x[r0 + ix + 1] > best_v) { best_v = x[r0 + ix + 1]; best_i = r0 + ix + 1; }
        if (x[r1 + ix] > best_v) { best_v = x[r1 + ix]; best_i = r1 + ix; }
        if (x[r1 + ix + 1] > best_v) { best_v = x[r1 + ix + 1]; best_i = r1 + ix + 1; }
        const size_t oi = yb + oy * OW + ox;
        y[oi] = best_v;
        argmax[oi] = best_i;
        dx[best_i] += dy[oi];
      }
    }
  }
}

static void avgpool2d_fwd_bwd(const double *restrict x, const double *restrict dy,
                              double *restrict y, double *restrict dx) {
  for (size_t p = 0; p < PLANES; p++) {
    const size_t xb = p * HW, yb = p * OHW;
    for (size_t oy = 0; oy < OH; oy++) {
      const size_t y_lo = (oy * 2 > 0) ? (oy * 2 - 1) : 0;
      const size_t y_hi = (oy * 2 + 2 < HEIGHT) ? (oy * 2 + 2) : HEIGHT;
      for (size_t ox = 0; ox < OW; ox++) {
        const size_t x_lo = (ox * 2 > 0) ? (ox * 2 - 1) : 0;
        const size_t x_hi = (ox * 2 + 2 < WIDTH) ? (ox * 2 + 2) : WIDTH;
        const double inv_a = 1.0 / (double)((y_hi - y_lo) * (x_hi - x_lo));
        double s = 0.0;
        for (size_t iy = y_lo; iy < y_hi; iy++) {
          const double *row = x + xb + iy * WIDTH;
          for (size_t ix = x_lo; ix < x_hi; ix++) s += row[ix];
        }
        const size_t oi = yb + oy * OW + ox;
        y[oi] = s * inv_a;
        const double g = dy[oi] * inv_a;
        for (size_t iy = y_lo; iy < y_hi; iy++) {
          double *row = dx + xb + iy * WIDTH;
          for (size_t ix = x_lo; ix < x_hi; ix++) row[ix] += g;
        }
      }
    }
  }
}

static void adaptive_pool2d_fwd_bwd(const double *restrict x, const double *restrict dy,
                                    double *restrict y, double *restrict dx) {
  for (size_t p = 0; p < PLANES; p++) {
    const size_t xb = p * HW, yb = p * AHW;
    for (size_t oy = 0; oy < AH; oy++) {
      const size_t y0 = oy * HEIGHT / AH;
      const size_t y1 = ((oy + 1) * HEIGHT + AH - 1) / AH;
      for (size_t ox = 0; ox < AW; ox++) {
        const size_t x0 = ox * WIDTH / AW;
        const size_t x1 = ((ox + 1) * WIDTH + AW - 1) / AW;
        const double inv_a = 1.0 / (double)((y1 - y0) * (x1 - x0));
        double s = 0.0;
        for (size_t iy = y0; iy < y1; iy++) {
          const double *row = x + xb + iy * WIDTH;
          for (size_t ix = x0; ix < x1; ix++) s += row[ix];
        }
        const size_t oi = yb + oy * AW + ox;
        y[oi] = s * inv_a;
        const double g = dy[oi] * inv_a;
        for (size_t iy = y0; iy < y1; iy++) {
          double *row = dx + xb + iy * WIDTH;
          for (size_t ix = x0; ix < x1; ix++) row[ix] += g;
        }
      }
    }
  }
}

int main(void) {
  double *x = (double *)calloc(PLANES * HW, sizeof(double));
  double *dx = (double *)calloc(PLANES * HW, sizeof(double));
  double *dy_pool = (double *)calloc(PLANES * OHW, sizeof(double));
  double *y_max = (double *)calloc(PLANES * OHW, sizeof(double));
  double *y_avg = (double *)calloc(PLANES * OHW, sizeof(double));
  size_t *argmax = (size_t *)calloc(PLANES * OHW, sizeof(size_t));
  double *dy_adap = (double *)calloc(PLANES * AHW, sizeof(double));
  double *y_adap = (double *)calloc(PLANES * AHW, sizeof(double));
  if (!x || !dx || !dy_pool || !y_max || !y_avg || !argmax || !dy_adap || !y_adap) return 1;

  init_pool(x, dy_pool, dy_adap, 0x6690900100008888ULL);
  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    maxpool2d_fwd_bwd(x, dy_pool, y_max, argmax, dx);
    avgpool2d_fwd_bwd(x, dy_pool, y_avg, dx);
    adaptive_pool2d_fwd_bwd(x, dy_adap, y_adap, dx);
    double s_fwd = 0.0, s_bwd = 0.0;
    for (size_t i = 0; i < PLANES * OHW; i++) {
      s_fwd += y_max[i] + y_avg[i];
      if (i % 97 == 0) checksum = fnv_u64(checksum, quantize_e4(y_max[i] - y_avg[i]));
    }
    for (size_t i = 0; i < PLANES * AHW; i++) s_fwd += y_adap[i];
    for (size_t i = 0; i < PLANES * HW; i++) {
      s_bwd += dx[i] * dx[i];
      x[i] -= 0.01 * dx[i];
    }
    checksum = fnv_u64(checksum, quantize_e4(s_fwd));
    checksum = fnv_u64(checksum, quantize_e4(s_bwd));
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0330_pool2d_max_avg_adaptive checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(x); free(dx); free(dy_pool); free(y_max); free(y_avg);
  free(argmax); free(dy_adap); free(y_adap);
  return 0;
}
