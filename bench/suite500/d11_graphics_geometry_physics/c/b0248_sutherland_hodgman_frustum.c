#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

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
static inline double fdiv_d(double a, double b) { return b != 0.0 ? a / b : 0.0; }

typedef struct { double x, y, z, w; } Vec4;
static inline Vec4 v4_lerp(Vec4 a, Vec4 b, double t) {
  return (Vec4){a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t};
}

static inline double plane_dist(Vec4 v, size_t plane) {
  switch (plane) {
    case 0: return v.w + v.x;
    case 1: return v.w - v.x;
    case 2: return v.w + v.y;
    case 3: return v.w - v.y;
    case 4: return v.w + v.z;
    default: return v.w - v.z;
  }
}

static size_t clip_plane(const Vec4 *restrict src, size_t n, size_t plane, Vec4 *restrict dst) {
  if (n == 0) return 0;
  size_t out_n = 0;
  Vec4 prev = src[n - 1];
  double dp = plane_dist(prev, plane);
  for (size_t i = 0; i < n; i++) {
    Vec4 cur = src[i];
    double dc = plane_dist(cur, plane);
    if (dc >= 0.0) {
      if (dp < 0.0) {
        double t = fdiv_d(dp, dp - dc);
        if (out_n < 16) dst[out_n++] = v4_lerp(prev, cur, t);
      }
      if (out_n < 16) dst[out_n++] = cur;
    } else if (dp >= 0.0) {
      double t = fdiv_d(dp, dp - dc);
      if (out_n < 16) dst[out_n++] = v4_lerp(prev, cur, t);
    }
    prev = cur;
    dp = dc;
  }
  return out_n;
}

static size_t clip_frustum(Vec4 *restrict a, Vec4 *restrict b, size_t n) {
  n = clip_plane(a, n, 0, b);
  n = clip_plane(b, n, 1, a);
  n = clip_plane(a, n, 2, b);
  n = clip_plane(b, n, 3, a);
  n = clip_plane(a, n, 4, b);
  return clip_plane(b, n, 5, a);
}

int main(void) {
  uint64_t t0 = clock_ns();
  Vec4 a[16], b[16];
  uint64_t rng = 0xb0507f457ULL;
  uint64_t total_verts = 0;
  double area_sum = 0.0;
  for (size_t p = 0; p < 140000; p++) {
    rng = splitmix64(rng); double cx = rand_sym(rng) * 1.6;
    rng = splitmix64(rng); double cy = rand_sym(rng) * 1.6;
    rng = splitmix64(rng); double cz = rand_sym(rng) * 1.6;
    rng = splitmix64(rng); double cw = 1.2 + rand_sym(rng) * 0.45;
    rng = splitmix64(rng); double sx = 0.65 + rand_sym(rng) * 0.35;
    rng = splitmix64(rng); double sy = 0.65 + rand_sym(rng) * 0.35;
    a[0] = (Vec4){cx - sx, cy - sy, cz - 0.3, cw + 0.1};
    a[1] = (Vec4){cx + sx, cy - 0.8 * sy, cz + 0.2, cw - 0.05};
    a[2] = (Vec4){cx + 0.9 * sx, cy + sy, cz + 0.35, cw + 0.15};
    a[3] = (Vec4){cx - 0.7 * sx, cy + 0.9 * sy, cz - 0.15, cw};
    size_t out_n = clip_frustum(a, b, 4);
    total_verts += (uint64_t)out_n;
    if (out_n >= 3) {
      double p0x = fdiv_d(a[0].x, a[0].w), p0y = fdiv_d(a[0].y, a[0].w);
      for (size_t k = 1; k + 1 < out_n; k++) {
        double p1x = fdiv_d(a[k].x, a[k].w) - p0x;
        double p1y = fdiv_d(a[k].y, a[k].w) - p0y;
        double p2x = fdiv_d(a[k + 1].x, a[k + 1].w) - p0x;
        double p2y = fdiv_d(a[k + 1].y, a[k + 1].w) - p0y;
        double tri = p1x * p2y - p1y * p2x;
        area_sum += (tri < 0.0 ? -tri : tri) * 0.5;
      }
    }
  }
  uint64_t qa = (uint64_t)round_nearest_i64(area_sum * 100.0);
  uint64_t checksum = (total_verts * 0x9e3779b97f4a7c15ULL) ^ qa;
  uint64_t t1 = clock_ns();
  printf("RESULT b0248_sutherland_hodgman_frustum checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
