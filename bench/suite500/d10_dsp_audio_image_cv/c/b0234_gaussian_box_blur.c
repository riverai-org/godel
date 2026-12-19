#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { W = 512, H = 512, FRAMES = 8, G_RAD = 5, B_RAD = 4 };
static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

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

static inline uint64_t q_i64(double v, double scale) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = v * scale + f64_of_bits(mb);
  return (uint64_t)(int64_t)(f64_to_bits(sh) - mb);
}

static inline size_t clamp_idx(int64_t i, size_t max_v) {
  if (i < 0) return 0;
  if (i >= (int64_t)max_v) return max_v - 1U;
  return (size_t)i;
}

static void gaussian_blur_sep(const double *restrict src, double *restrict tmp,
                              double *restrict dst, size_t w, size_t h,
                              const double *restrict kern, size_t rad) {
  size_t klen = 2U * rad + 1U;
  for (size_t y = 0; y < h; y++) {
    size_t row = y * w;
    for (size_t x = 0; x < w; x++) {
      double s = 0.0;
      if (x >= rad && x + rad < w) {
        const double *restrict sp = &src[row + x - rad];
        for (size_t k = 0; k < klen; k++) s += sp[k] * kern[k];
      } else {
        for (size_t k = 0; k < klen; k++) {
          s += src[row + clamp_idx((int64_t)x + (int64_t)k - (int64_t)rad, w)] * kern[k];
        }
      }
      tmp[row + x] = s;
    }
  }
  for (size_t y = 0; y < h; y++) {
    size_t dst_row = y * w;
    if (y >= rad && y + rad < h) {
      for (size_t x = 0; x < w; x++) {
        double s = 0.0;
        for (size_t k = 0; k < klen; k++) s += tmp[(y + k - rad) * w + x] * kern[k];
        dst[dst_row + x] = s;
      }
    } else {
      for (size_t x = 0; x < w; x++) {
        double s = 0.0;
        for (size_t k = 0; k < klen; k++) {
          s += tmp[clamp_idx((int64_t)y + (int64_t)k - (int64_t)rad, h) * w + x] * kern[k];
        }
        dst[dst_row + x] = s;
      }
    }
  }
}

static void box_blur_o1(const double *restrict src, double *restrict tmp, double *restrict dst,
                        size_t w, size_t h, size_t rad) {
  double inv_d = 1.0 / (double)(2U * rad + 1U);
  for (size_t y = 0; y < h; y++) {
    size_t row = y * w;
    double acc = src[row] * (double)(rad + 1U);
    for (size_t k = 1; k <= rad; k++) acc += src[row + clamp_idx((int64_t)k, w)];
    tmp[row] = acc * inv_d;
    for (size_t x = 1; x < w; x++) {
      acc += src[row + clamp_idx((int64_t)(x + rad), w)] -
             src[row + clamp_idx((int64_t)x - (int64_t)rad - 1, w)];
      tmp[row + x] = acc * inv_d;
    }
  }
  for (size_t x = 0; x < w; x++) {
    double acc = tmp[x] * (double)(rad + 1U);
    for (size_t k = 1; k <= rad; k++) acc += tmp[clamp_idx((int64_t)k, h) * w + x];
    dst[x] = acc * inv_d;
    for (size_t y = 1; y < h; y++) {
      acc += tmp[clamp_idx((int64_t)(y + rad), h) * w + x] -
             tmp[clamp_idx((int64_t)y - (int64_t)rad - 1, h) * w + x];
      dst[y * w + x] = acc * inv_d;
    }
  }
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t klen = 2U * G_RAD + 1U;
  double kern[2U * G_RAD + 1U];
  double ksum = 0.0, inv2s2 = 1.0 / (2.0 * 2.2 * 2.2);
  for (size_t i = 0; i < klen; i++) {
    double d = (double)((int64_t)i - (int64_t)G_RAD);
    kern[i] = exp(-d * d * inv2s2);
    ksum += kern[i];
  }
  for (size_t i = 0; i < klen; i++) kern[i] /= ksum;
  double *img = (double *)malloc(W * H * sizeof(double));
  double *tmp = (double *)malloc(W * H * sizeof(double));
  double *g_out = (double *)malloc(W * H * sizeof(double));
  double *b_a = (double *)malloc(W * H * sizeof(double));
  double *b_b = (double *)malloc(W * H * sizeof(double));
  uint64_t h = FNV_OFFSET;
  for (size_t f = 0; f < FRAMES; f++) {
    for (size_t y = 0; y < H; y++) {
      for (size_t x = 0; x < W; x++) {
        img[y * W + x] =
            (double)(((x * 3U + y * 5U + f * 19U) ^ ((x >> 3) * (y >> 3))) & 255U);
      }
    }
    gaussian_blur_sep(img, tmp, g_out, W, H, kern, G_RAD);
    box_blur_o1(img, tmp, b_a, W, H, B_RAD);
    box_blur_o1(b_a, tmp, b_b, W, H, B_RAD);
    box_blur_o1(b_b, tmp, b_a, W, H, B_RAD);
    double diff_sum = 0.0, g_sum = 0.0;
    for (size_t i = 0; i < W * H; i++) {
      g_sum += g_out[i];
      diff_sum += fabs(g_out[i] - b_a[i]);
    }
    h = (h ^ q_i64(g_sum, 1.0) ^ q_i64(diff_sum, 1.0)) * FNV_PRIME;
    double sample = g_out[(f * 13107U + 777U) % (W * H)] + b_a[(f * 8191U + 333U) % (W * H)];
    h = (h ^ q_i64(sample, 100.0)) * FNV_PRIME;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0234_gaussian_box_blur checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(img);
  free(tmp);
  free(g_out);
  free(b_a);
  free(b_b);
  return 0;
}
