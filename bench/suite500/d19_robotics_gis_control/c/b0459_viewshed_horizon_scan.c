#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { DEM_W = 256, DEM_H = 256, DEM_N = 65536 };
static const double CELL_M = 30.0;
static const double CURV_FACTOR = 6.75e-8;
static const double TWO_PI = 6.283185307179586;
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

static inline int64_t round_nearest_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = x + f64_of_bits(mb);
  return (int64_t)(f64_to_bits(sh) - mb);
}

static inline uint64_t quantize(double v, double scale) {
  return (uint64_t)round_nearest_i64(v * scale);
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static void build_terrain(double *restrict dem, size_t w, size_t h) {
  for (size_t y = 0; y < h; y++) {
    double fy = (double)(int64_t)y * 0.042;
    size_t row = y * w;
    for (size_t x = 0; x < w; x++) {
      double fx = (double)(int64_t)x * 0.042;
      double m1 = 280.0 * sin(fx) * cos(fy);
      double m2 = 140.0 * sin(fx * 2.1 + fy * 1.4) + 75.0 * cos(fx * 3.3 - fy * 2.7);
      double m3 = 32.0 * sin(fx * 5.7) * sin(fy * 5.1);
      dem[row + x] = 600.0 + m1 + m2 + m3;
    }
  }
}

static inline double sample_dem(const double *restrict dem, size_t w, size_t h, double gx,
                                double gy) {
  int64_t kx = round_nearest_i64(gx), ky = round_nearest_i64(gy);
  int64_t ix0 = (double)kx > gx ? kx - 1 : kx;
  int64_t iy0 = (double)ky > gy ? ky - 1 : ky;
  size_t x0 = ix0 < 0 ? 0 : (ix0 >= (int64_t)w - 1 ? w - 2 : (size_t)ix0);
  size_t y0 = iy0 < 0 ? 0 : (iy0 >= (int64_t)h - 1 ? h - 2 : (size_t)iy0);
  double tx = gx - (double)(int64_t)x0;
  double ty = gy - (double)(int64_t)y0;
  size_t r0 = y0 * w + x0, r1 = (y0 + 1) * w + x0;
  double z0 = dem[r0] + tx * (dem[r0 + 1] - dem[r0]);
  double z1 = dem[r1] + tx * (dem[r1 + 1] - dem[r1]);
  return z0 + ty * (z1 - z0);
}

static void scan_viewshed(const double *restrict dem, size_t w, size_t h, size_t ox, size_t oy,
                          double obs_h, size_t n_rays, size_t max_steps, uint8_t *restrict vis,
                          uint64_t *restrict vc_out, double *restrict hs_out) {
  size_t n = w * h;
  memset(vis, 0, n);
  double z_obs = dem[oy * w + ox] + obs_h;
  vis[oy * w + ox] = 1;
  double fox = (double)(int64_t)ox, foy = (double)(int64_t)oy;
  double fw_lim = (double)(int64_t)(w - 1), fh_lim = (double)(int64_t)(h - 1);
  double d_ang = TWO_PI / (double)(int64_t)n_rays;
  double horizon_sum = 0.0;
  for (size_t r = 0; r < n_rays; r++) {
    double ang = (double)(int64_t)r * d_ang;
    double dx = cos(ang) * 0.75, dy = sin(ang) * 0.75;
    double max_slope = -1.0e9;
    double px = fox, py = foy;
    for (size_t s = 1; s <= max_steps; s++) {
      px += dx;
      py += dy;
      if (px < 0.0 || px >= fw_lim || py < 0.0 || py >= fh_lim) break;
      double dist_m = (double)(int64_t)s * 0.75 * CELL_M;
      double z_t = sample_dem(dem, w, h, px, py) - CURV_FACTOR * dist_m * dist_m;
      double slope = (z_t - z_obs) / dist_m;
      if (slope >= max_slope) {
        max_slope = slope;
        size_t gx = (size_t)round_nearest_i64(px);
        size_t gy = (size_t)round_nearest_i64(py);
        if (gx < w && gy < h) vis[gy * w + gx] = 1;
      }
    }
    horizon_sum += max_slope;
  }
  uint64_t vc = 0;
  for (size_t i = 0; i < n; i++) vc += vis[i];
  *vc_out = vc;
  *hs_out = horizon_sum;
}

static uint64_t run_viewshed_bench(size_t n_obs) {
  double *restrict dem = (double *)malloc(DEM_N * sizeof(double));
  uint8_t *restrict vis = (uint8_t *)malloc(DEM_N);
  build_terrain(dem, DEM_W, DEM_H);
  uint64_t h = FNV_OFFSET;
  for (size_t k = 0; k < n_obs; k++) {
    size_t ox = 24 + (k * 43) % (DEM_W - 48);
    size_t oy = 24 + (k * 67) % (DEM_H - 48);
    double obs_h = 12.0 + (double)(int64_t)(k % 5) * 8.0;
    uint64_t vc = 0;
    double hs = 0.0;
    scan_viewshed(dem, DEM_W, DEM_H, ox, oy, obs_h, 360, 140, vis, &vc, &hs);
    h = fnv_u64(h, vc);
    h = fnv_u64(h, quantize(hs, 1000.0));
  }
  free(dem);
  free(vis);
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_viewshed_bench(18);
  uint64_t t1 = clock_ns();
  printf("RESULT b0459_viewshed_horizon_scan checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
