#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define BANDS 64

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

static inline int64_t round_nearest_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double mf;
  memcpy(&mf, &mb, sizeof(mf));
  double sh = x + mf;
  uint64_t sb;
  memcpy(&sb, &sh, sizeof(sb));
  return (int64_t)(sb - mb);
}

static inline double rand_sym(uint64_t rng) {
  return (double)((rng >> 11) & 65535ULL) * 0.000030517578125 - 1.0;
}
static inline double fmin_d(double a, double b) { return a < b ? a : b; }
static inline double fmax_d(double a, double b) { return a > b ? a : b; }

typedef struct { double x0, y0, x1, y1; } Edge;

static inline double is_left(double x0, double y0, double x1, double y1, double px, double py) {
  return (x1 - x0) * (py - y0) - (px - x0) * (y1 - y0);
}

static inline size_t clamp_band(double y, double ymin, double inv_dy) {
  int64_t bi = round_nearest_i64((y - ymin) * inv_dy - 0.5);
  if (bi < 0) return 0;
  return (size_t)bi >= BANDS ? BANDS - 1 : (size_t)bi;
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t nv = 256;
  Edge edges[256];
  double step = 6.283185307179586 / (double)nv;
  double ymin = 1.0e20, ymax = -1.0e20;
  for (size_t i = 0; i < nv; i++) {
    double a0 = (double)i * step, a1 = (double)((i + 1) % nv) * step;
    double r0 = 10.0 + 4.5 * sin(a0 * 7.0) + 2.2 * cos(a0 * 17.0);
    double r1 = 10.0 + 4.5 * sin(a1 * 7.0) + 2.2 * cos(a1 * 17.0);
    double x0 = r0 * cos(a0), y0 = r0 * sin(a0), x1 = r1 * cos(a1), y1 = r1 * sin(a1);
    ymin = fmin_d(ymin, fmin_d(y0, y1)); ymax = fmax_d(ymax, fmax_d(y0, y1));
    edges[i] = (Edge){x0, y0, x1, y1};
  }
  double inv_dy = (double)BANDS / (ymax - ymin + 1.0e-6);
  uint32_t cnt[BANDS] = {0}, offsets[BANDS + 1], cur[BANDS];
  for (size_t i = 0; i < nv; i++) {
    size_t b0 = clamp_band(fmin_d(edges[i].y0, edges[i].y1), ymin, inv_dy);
    size_t b1 = clamp_band(fmax_d(edges[i].y0, edges[i].y1), ymin, inv_dy);
    for (size_t b = b0; b <= b1; b++) cnt[b]++;
  }
  uint32_t tot = 0;
  for (size_t b = 0; b < BANDS; b++) { offsets[b] = tot; cur[b] = tot; tot += cnt[b]; }
  offsets[BANDS] = tot;
  uint32_t *bucket = (uint32_t *)malloc(tot * sizeof(uint32_t));
  for (size_t i = 0; i < nv; i++) {
    size_t b0 = clamp_band(fmin_d(edges[i].y0, edges[i].y1), ymin, inv_dy);
    size_t b1 = clamp_band(fmax_d(edges[i].y0, edges[i].y1), ymin, inv_dy);
    for (size_t b = b0; b <= b1; b++) bucket[cur[b]++] = (uint32_t)i;
  }
  uint64_t rng = 0xb0544919ULL, inside = 0, acc = 0xcbf29ce484222325ULL;
  for (size_t q = 0; q < 400000; q++) {
    rng = splitmix64(rng); double px = rand_sym(rng) * 18.0;
    rng = splitmix64(rng); double py = rand_sym(rng) * 18.0;
    if (py >= ymin) {
      int64_t bi = round_nearest_i64((py - ymin) * inv_dy - 0.5);
      if (bi >= 0 && bi < BANDS) {
        size_t b = (size_t)bi;
        int32_t wn = 0;
        for (size_t k = offsets[b]; k < offsets[b + 1]; k++) {
          Edge e = edges[bucket[k]];
          if (e.y0 <= py) {
            if (e.y1 > py && is_left(e.x0, e.y0, e.x1, e.y1, px, py) > 0.0) wn++;
          } else if (e.y1 <= py && is_left(e.x0, e.y0, e.x1, e.y1, px, py) < 0.0) wn--;
        }
        if (wn != 0) { inside++; acc = (acc ^ (uint64_t)q) * 0x100000001b3ULL; }
      }
    }
  }
  uint64_t checksum = (inside * 0x9e3779b97f4a7c15ULL) ^ acc;
  uint64_t t1 = clock_ns();
  printf("RESULT b0271_point_in_polygon_grid checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(bucket);
  return 0;
}
