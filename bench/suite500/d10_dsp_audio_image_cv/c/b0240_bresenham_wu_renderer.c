#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { W = 512, H = 512, N_LINES = 16000, N_CIRCLES = 4000 };
static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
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

static inline int64_t round_i64(double v) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = v + f64_of_bits(mb);
  return (int64_t)(f64_to_bits(sh) - mb);
}

static inline int32_t abs_i32(int32_t x) { return x < 0 ? -x : x; }

static inline void blend(uint8_t *restrict pix, int32_t x, int32_t y, uint8_t color, uint32_t a) {
  if (x >= 0 && x < W && y >= 0 && y < H) {
    size_t idx = (size_t)y * W + (size_t)x;
    uint32_t out = ((uint32_t)color * a + (uint32_t)pix[idx] * (256U - a) + 128U) >> 8;
    pix[idx] = (out > 255U) ? 255 : (uint8_t)out;
  }
}

static void bresenham(uint8_t *restrict pix, int32_t x0, int32_t y0, int32_t x1, int32_t y1,
                      uint8_t col) {
  int32_t dx = abs_i32(x1 - x0), sx = x0 < x1 ? 1 : -1;
  int32_t dy = -abs_i32(y1 - y0), sy = y0 < y1 ? 1 : -1;
  int32_t err = dx + dy;
  for (;;) {
    if (x0 >= 0 && x0 < W && y0 >= 0 && y0 < H) pix[(size_t)y0 * W + (size_t)x0] = col;
    if (x0 == x1 && y0 == y1) break;
    int32_t e2 = 2 * err;
    if (e2 >= dy) {
      err += dy;
      x0 += sx;
    }
    if (e2 <= dx) {
      err += dx;
      y0 += sy;
    }
  }
}

static void wu_line(uint8_t *restrict pix, int32_t ax0, int32_t ay0, int32_t ax1, int32_t ay1,
                    uint8_t col) {
  bool steep = abs_i32(ay1 - ay0) > abs_i32(ax1 - ax0);
  int32_t x0 = steep ? ay0 : ax0, y0 = steep ? ax0 : ay0;
  int32_t x1 = steep ? ay1 : ax1, y1 = steep ? ax1 : ay1;
  if (x0 > x1) {
    int32_t t = x0; x0 = x1; x1 = t;
    t = y0; y0 = y1; y1 = t;
  }
  int32_t dx = x1 - x0, dy = y1 - y0;
  if (dx == 0) {
    if (steep) blend(pix, y0, x0, col, 256U); else blend(pix, x0, y0, col, 256U);
    return;
  }
  int64_t grad = ((int64_t)dy * 65536LL) / (int64_t)dx;
  int64_t yq = (int64_t)y0 * 65536LL;
  for (int32_t s = 0; s <= dx; s++) {
    int32_t x = x0 + s, yi = (int32_t)(yq >> 16);
    uint32_t fq = (uint32_t)((yq >> 8) & 255LL);
    uint32_t a0 = 256U - fq, a1 = fq;
    if (steep) {
      blend(pix, yi, x, col, a0);
      blend(pix, yi + 1, x, col, a1);
    } else {
      blend(pix, x, yi, col, a0);
      blend(pix, x, yi + 1, col, a1);
    }
    yq += grad;
  }
}

static void midpoint_circle(uint8_t *restrict pix, int32_t cx, int32_t cy, int32_t r, uint8_t col) {
  int32_t x = r, y = 0, err = 1 - x;
  while (x >= y) {
    blend(pix, cx + x, cy + y, col, 256U); blend(pix, cx + y, cy + x, col, 256U);
    blend(pix, cx - y, cy + x, col, 256U); blend(pix, cx - x, cy + y, col, 256U);
    blend(pix, cx - x, cy - y, col, 256U); blend(pix, cx - y, cy - x, col, 256U);
    blend(pix, cx + y, cy - x, col, 256U); blend(pix, cx + x, cy - y, col, 256U);
    y++;
    if (err < 0) err += 2 * y + 1;
    else { x--; err += 2 * (y - x) + 1; }
  }
}

static void wu_circle(uint8_t *restrict pix, int32_t cx, int32_t cy, int32_t r, uint8_t col) {
  double r2 = (double)r * (double)r;
  for (int32_t y = 0; y <= r; y++) {
    double rem = r2 - (double)y * (double)y;
    if (rem < 0.0) break;
    double xf = sqrt(rem);
    if (xf < (double)y) break;
    int64_t xr = round_i64(xf);
    int32_t xi = (int32_t)((double)xr > xf ? (xr - 1) : xr);
    uint32_t a1 = (uint32_t)round_i64((xf - (double)xi) * 256.0), a0 = 256U - a1;
    blend(pix, cx + xi, cy + y, col, a0); blend(pix, cx + xi + 1, cy + y, col, a1);
    blend(pix, cx - xi, cy + y, col, a0); blend(pix, cx - xi - 1, cy + y, col, a1);
    blend(pix, cx + xi, cy - y, col, a0); blend(pix, cx + xi + 1, cy - y, col, a1);
    blend(pix, cx - xi, cy - y, col, a0); blend(pix, cx - xi - 1, cy - y, col, a1);
    blend(pix, cx + y, cy + xi, col, a0); blend(pix, cx + y, cy + xi + 1, col, a1);
    blend(pix, cx - y, cy + xi, col, a0); blend(pix, cx - y, cy + xi + 1, col, a1);
    blend(pix, cx + y, cy - xi, col, a0); blend(pix, cx + y, cy - xi - 1, col, a1);
    blend(pix, cx - y, cy - xi, col, a0); blend(pix, cx - y, cy - xi - 1, col, a1);
  }
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint8_t *pix = (uint8_t *)calloc(W * H, 1);
  uint64_t rng = 0x243f6a8885a308d3ULL;
  for (size_t i = 0; i < N_LINES; i++) {
    rng = splitmix64(rng);
    int32_t x0 = (int32_t)(rng & 511ULL), y0 = (int32_t)((rng >> 9) & 511ULL);
    int32_t x1 = (int32_t)((rng >> 18) & 511ULL), y1 = (int32_t)((rng >> 27) & 511ULL);
    uint8_t col = (uint8_t)(((rng >> 36) & 191ULL) + 64ULL);
    if ((i & 1U) == 0U) bresenham(pix, x0, y0, x1, y1, col);
    else wu_line(pix, x0, y0, x1, y1, col);
  }
  for (size_t i = 0; i < N_CIRCLES; i++) {
    rng = splitmix64(rng);
    int32_t cx = (int32_t)(rng & 511ULL), cy = (int32_t)((rng >> 9) & 511ULL);
    int32_t r = (int32_t)(((rng >> 18) & 63ULL) + 6ULL);
    uint8_t col = (uint8_t)(((rng >> 26) & 191ULL) + 64ULL);
    if ((i & 1U) == 0U) midpoint_circle(pix, cx, cy, r, col);
    else wu_circle(pix, cx, cy, r, col);
  }
  uint64_t sum = 0, h = FNV_OFFSET;
  for (size_t i = 0; i < W * H; i++) {
    sum += pix[i];
    h = (h ^ (uint64_t)pix[i]) * FNV_PRIME;
  }
  h = (h ^ sum) * FNV_PRIME;
  uint64_t t1 = clock_ns();
  printf("RESULT b0240_bresenham_wu_renderer checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(pix);
  return 0;
}
