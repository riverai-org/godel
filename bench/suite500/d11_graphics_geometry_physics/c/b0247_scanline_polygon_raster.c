#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CANVAS_W 512
#define CANVAS_H 512

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline int64_t round_nearest_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double mf;
  memcpy(&mf, &mb, sizeof(mf));
  double sh = x + mf;
  uint64_t sb;
  memcpy(&sb, &sh, sizeof(sb));
  return (int64_t)(sb - mb);
}

static inline double fdiv_d(double a, double b) { return b != 0.0 ? a / b : 0.0; }

typedef struct { double x, y; } Pt2;
typedef struct { size_t ymax; double x, inv_m; } Edge;

static size_t clamp_y(double v, size_t hi) {
  int64_t iv = round_nearest_i64(v - 0.5);
  if (iv < 0) return 0;
  return (size_t)iv >= hi ? hi - 1 : (size_t)iv;
}

static uint64_t scanline_fill(const Pt2 *restrict poly, size_t n,
                              uint32_t *restrict fb, uint32_t color, size_t h, size_t w) {
  uint32_t bucket_cnt[CANVAS_H] = {0};
  size_t raw_y0[64];
  Edge raw_e[64];
  size_t nr = 0;
  for (size_t i = 0; i < n; i++) {
    Pt2 a = poly[i], b = poly[(i + 1 < n) ? (i + 1) : 0];
    Pt2 lo = a.y < b.y ? a : b, hi_p = a.y < b.y ? b : a;
    size_t y0 = clamp_y(lo.y + 0.5, h), y1 = clamp_y(hi_p.y + 0.5, h);
    if (y1 > y0 && hi_p.y - lo.y > 1.0e-6) {
      double inv_m = fdiv_d(hi_p.x - lo.x, hi_p.y - lo.y);
      double x0 = lo.x + ((double)y0 + 0.5 - lo.y) * inv_m;
      bucket_cnt[y0]++;
      raw_y0[nr] = y0;
      raw_e[nr++] = (Edge){y1, x0, inv_m};
    }
  }
  uint32_t offsets[CANVAS_H + 1], cur[CANVAS_H];
  uint32_t tot = 0;
  for (size_t y = 0; y < h; y++) { offsets[y] = tot; cur[y] = tot; tot += bucket_cnt[y]; }
  offsets[h] = tot;
  Edge et[64];
  for (size_t i = 0; i < nr; i++) et[cur[raw_y0[i]]++] = raw_e[i];

  Edge aet[64];
  size_t m = 0;
  uint64_t pixels = 0;
  for (size_t y = 0; y < h; y++) {
    for (size_t bi = offsets[y]; bi < offsets[y + 1]; bi++) aet[m++] = et[bi];
    size_t write = 0;
    for (size_t i = 0; i < m; i++) if (aet[i].ymax > y) aet[write++] = aet[i];
    m = write;
    for (size_t i = 1; i < m; i++) {
      Edge key = aet[i];
      size_t j = i;
      while (j > 0 && aet[j - 1].x > key.x) { aet[j] = aet[j - 1]; j--; }
      aet[j] = key;
    }
    for (size_t k = 0; k + 1 < m; k += 2) {
      size_t x0 = clamp_y(aet[k].x + 0.5, w), x1 = clamp_y(aet[k + 1].x + 0.5, w);
      size_t row = y * w;
      if (x1 > x0) {
        for (size_t x = x0; x < x1; x++) {
          fb[row + x] ^= color;
          pixels++;
        }
      }
    }
    for (size_t i = 0; i < m; i++) aet[i].x += aet[i].inv_m;
  }
  return pixels;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint32_t *fb = (uint32_t *)calloc(CANVAS_W * CANVAS_H, sizeof(uint32_t));
  Pt2 poly[64];
  uint64_t total_px = 0;
  for (size_t k = 0; k < 48; k++) {
    double cx = 140.0 + (double)((k * 37) % 230);
    double cy = 140.0 + (double)((k * 53) % 230);
    size_t spikes = 9 + (k % 5);
    size_t n = spikes * 2;
    double step = 6.283185307179586 / (double)n;
    double phase = (double)k * 0.19;
    for (size_t i = 0; i < n; i++) {
      double ang = phase + (double)i * step;
      double r = (i & 1U) == 0 ? 118.0 : 44.0;
      poly[i] = (Pt2){cx + r * cos(ang), cy + r * sin(ang)};
    }
    total_px += scanline_fill(poly, n, fb, (uint32_t)(k + 1) * 0x9e3779b1U, CANVAS_H, CANVAS_W);
  }
  uint64_t checksum = total_px * 0x9e3779b97f4a7c15ULL;
  for (size_t i = 0; i < CANVAS_W * CANVAS_H; i++) {
    if (fb[i] != 0) checksum = (checksum ^ ((uint64_t)fb[i] + (uint64_t)i)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0247_scanline_polygon_raster checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(fb);
  return 0;
}
