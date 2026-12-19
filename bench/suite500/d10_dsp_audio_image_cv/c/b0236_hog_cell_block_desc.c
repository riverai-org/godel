#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { W = 384, H = 384, CELL = 8, NBINS = 9, FRAMES = 10 };
static const double PI = 3.14159265358979323846;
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

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t cx = W / CELL, cy = H / CELL;
  const size_t n_blocks = (cx - 1U) * (cy - 1U);
  const size_t desc_len = n_blocks * 4U * NBINS;
  uint8_t *img = (uint8_t *)malloc(W * H);
  double *cells = (double *)malloc(cx * cy * NBINS * sizeof(double));
  double *desc = (double *)malloc(desc_len * sizeof(double));
  const double bin_scale = (double)NBINS / PI;
  uint64_t h = FNV_OFFSET;
  for (size_t f = 0; f < FRAMES; f++) {
    size_t sx = f * 5U;
    for (size_t y = 0; y < H; y++) {
      for (size_t x = 0; x < W; x++) {
        uint8_t v1 = (uint8_t)(((x + sx) * 7U + y * 3U) & 255U);
        int64_t dx = (int64_t)x - (int64_t)(W >> 1), dy = (int64_t)y - (int64_t)(H >> 1);
        size_t ring = (size_t)((dx * dx + dy * dy) >> 5);
        img[y * W + x] = (uint8_t)(((size_t)v1 + (ring & 63U)) & 255U);
      }
    }
    memset(cells, 0, cx * cy * NBINS * sizeof(double));
    for (size_t y = 0; y < H; y++) {
      size_t ym1 = (y > 0) ? (y - 1U) : 0U, yp1 = (y + 1U < H) ? (y + 1U) : (H - 1U);
      size_t row_c = (y / CELL) * cx;
      for (size_t x = 0; x < W; x++) {
        size_t xm1 = (x > 0) ? (x - 1U) : 0U, xp1 = (x + 1U < W) ? (x + 1U) : (W - 1U);
        double gx = (double)((int64_t)img[y * W + xp1] - (int64_t)img[y * W + xm1]);
        double gy = (double)((int64_t)img[yp1 * W + x] - (int64_t)img[ym1 * W + x]);
        double mag = sqrt(gx * gx + gy * gy);
        if (mag > 1e-6) {
          double ang = atan2(gy, gx);
          if (ang < 0.0) ang += PI;
          if (ang >= PI) ang -= PI;
          double fbin = ang * bin_scale;
          int64_t b0_i = (int64_t)fbin;
          size_t b0 = (b0_i < 0) ? 0U : (b0_i >= NBINS ? (NBINS - 1U) : (size_t)b0_i);
          double frac = fbin - (double)b0;
          size_t b1 = (b0 + 1U < NBINS) ? (b0 + 1U) : 0U;
          size_t base = (row_c + x / CELL) * NBINS;
          cells[base + b0] += mag * (1.0 - frac);
          cells[base + b1] += mag * frac;
        }
      }
    }
    size_t out_idx = 0;
    for (size_t by = 0; by + 1U < cy; by++) {
      for (size_t bx = 0; bx + 1U < cx; bx++) {
        const double *restrict p00 = &cells[(by * cx + bx) * NBINS];
        const double *restrict p01 = p00 + NBINS;
        const double *restrict p10 = &cells[((by + 1U) * cx + bx) * NBINS];
        const double *restrict p11 = p10 + NBINS;
        double n2 = 1e-5;
        for (size_t k = 0; k < NBINS; k++) {
          n2 += p00[k] * p00[k] + p01[k] * p01[k] + p10[k] * p10[k] + p11[k] * p11[k];
        }
        double inv1 = 1.0 / sqrt(n2), n2_clip = 1e-5;
        double *restrict dp = &desc[out_idx];
        for (size_t k = 0; k < NBINS; k++) {
          double w0 = p00[k] * inv1;
          if (w0 > 0.2) w0 = 0.2;
          double w1 = p01[k] * inv1;
          if (w1 > 0.2) w1 = 0.2;
          double w2 = p10[k] * inv1;
          if (w2 > 0.2) w2 = 0.2;
          double w3 = p11[k] * inv1;
          if (w3 > 0.2) w3 = 0.2;
          dp[k] = w0;
          dp[NBINS + k] = w1;
          dp[2U * NBINS + k] = w2;
          dp[3U * NBINS + k] = w3;
          n2_clip += w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3;
        }
        double inv2 = 1.0 / sqrt(n2_clip);
        for (size_t k = 0; k < 4U * NBINS; k++) dp[k] *= inv2;
        out_idx += 4U * NBINS;
      }
    }
    double l1 = 0.0;
    for (size_t i = 0; i < desc_len; i++) l1 += desc[i];
    uint64_t dh = FNV_OFFSET;
    for (size_t k = 0; k < 64; k++) {
      dh = (dh ^ q_i64(desc[(k * 997U) % desc_len], 1000.0)) * FNV_PRIME;
    }
    h = (h ^ q_i64(l1, 10.0) ^ dh) * FNV_PRIME;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0236_hog_cell_block_desc checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(img);
  free(cells);
  free(desc);
  return 0;
}
