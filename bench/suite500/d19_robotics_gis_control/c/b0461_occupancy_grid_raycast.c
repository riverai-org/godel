#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAP_W = 256, MAP_H = 256, MAP_N = 65536 };
static const int32_t L_FREE = -40;
static const int32_t L_OCC = 85;
static const int32_t L_MIN = -500;
static const int32_t L_MAX = 500;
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

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline int32_t clamp_log_odds(int32_t v) {
  return v < L_MIN ? L_MIN : (v > L_MAX ? L_MAX : v);
}

static inline int64_t i64_abs(int64_t v) { return v < 0 ? -v : v; }

static void bresenham_update(int32_t *restrict grid, size_t w, size_t h, int64_t x0, int64_t y0,
                             int64_t x1, int64_t y1) {
  int64_t dx = i64_abs(x1 - x0);
  int64_t dy = -i64_abs(y1 - y0);
  int64_t sx = x0 < x1 ? 1 : -1;
  int64_t sy = y0 < y1 ? 1 : -1;
  int64_t err = dx + dy;
  int64_t cx = x0, cy = y0;
  for (size_t step = 0; step < 512; step++) {
    if (cx >= 0 && cx < (int64_t)w && cy >= 0 && cy < (int64_t)h) {
      size_t idx = (size_t)cy * w + (size_t)cx;
      if (cx == x1 && cy == y1) {
        grid[idx] = clamp_log_odds(grid[idx] + L_OCC);
        break;
      }
      grid[idx] = clamp_log_odds(grid[idx] + L_FREE);
    } else {
      break;
    }
    int64_t e2 = 2 * err;
    if (e2 >= dy) { err += dy; cx += sx; }
    if (e2 <= dx) { err += dx; cy += sy; }
  }
}

static double dda_raycast(const int32_t *restrict grid, size_t w, size_t h, double ox, double oy,
                          double ang, double max_range) {
  double dx = cos(ang), dy = sin(ang);
  int64_t kx = round_nearest_i64(ox), ky = round_nearest_i64(oy);
  int64_t ix = (double)kx > ox ? kx - 1 : kx;
  int64_t iy = (double)ky > oy ? ky - 1 : ky;
  int64_t step_x = dx >= 0.0 ? 1 : -1;
  int64_t step_y = dy >= 0.0 ? 1 : -1;
  double adx = fabs(dx), ady = fabs(dy);
  double t_delta_x = adx > 1.0e-9 ? 1.0 / adx : 1.0e9;
  double t_delta_y = ady > 1.0e-9 ? 1.0 / ady : 1.0e9;
  double next_x = (double)(step_x > 0 ? ix + 1 : ix);
  double next_y = (double)(step_y > 0 ? iy + 1 : iy);
  double t_max_x = adx > 1.0e-9 ? fabs(next_x - ox) / adx : 1.0e9;
  double t_max_y = ady > 1.0e-9 ? fabs(next_y - oy) / ady : 1.0e9;
  double t_cur = 0.0;
  for (size_t step = 0; step < 384; step++) {
    if (t_cur >= max_range || ix < 0 || ix >= (int64_t)w || iy < 0 || iy >= (int64_t)h) break;
    if (grid[(size_t)iy * w + (size_t)ix] > 120) return t_cur;
    if (t_max_x < t_max_y) {
      t_cur = t_max_x;
      t_max_x += t_delta_x;
      ix += step_x;
    } else {
      t_cur = t_max_y;
      t_max_y += t_delta_y;
      iy += step_y;
    }
  }
  return max_range;
}

static uint64_t run_occupancy_bench(size_t n_poses, size_t n_beams) {
  int32_t *restrict grid = (int32_t *)calloc(MAP_N, sizeof(int32_t));
  int32_t *restrict truth = (int32_t *)calloc(MAP_N, sizeof(int32_t));
  for (size_t i = 0; i < MAP_W; i++) {
    truth[16 * MAP_W + i] = 300;
    truth[239 * MAP_W + i] = 300;
    truth[i * MAP_W + 16] = 300;
    truth[i * MAP_W + 239] = 300;
  }
  for (size_t p = 0; p < 12; p++) {
    size_t cx = 48 + (p % 4) * 52, cy = 56 + (p / 4) * 64;
    for (size_t dy = 0; dy < 14; dy++)
      for (size_t dx = 0; dx < 14; dx++) truth[(cy + dy) * MAP_W + (cx + dx)] = 300;
  }
  double range_acc = 0.0;
  double d_ang = 6.283185307179586 / (double)(int64_t)n_beams;
  for (size_t p = 0; p < n_poses; p++) {
    double theta = (double)(int64_t)p * 0.14;
    double rx = 128.0 + 62.0 * cos(theta);
    double ry = 128.0 + 48.0 * sin(1.5 * theta);
    int64_t ix0 = round_nearest_i64(rx), iy0 = round_nearest_i64(ry);
    for (size_t b = 0; b < n_beams; b++) {
      double ang = theta + (double)(int64_t)b * d_ang;
      double dist = dda_raycast(truth, MAP_W, MAP_H, rx, ry, ang, 160.0);
      range_acc += dist;
      int64_t ex = round_nearest_i64(rx + dist * cos(ang));
      int64_t ey = round_nearest_i64(ry + dist * sin(ang));
      bresenham_update(grid, MAP_W, MAP_H, ix0, iy0, ex, ey);
    }
  }
  uint64_t occ_cells = 0, free_cells = 0;
  for (size_t i = 0; i < MAP_N; i++) {
    if (grid[i] > 120) occ_cells++;
    if (grid[i] < -120) free_cells++;
  }
  uint64_t h = fnv_u64(FNV_OFFSET, occ_cells ^ (free_cells << 20));
  h = fnv_u64(h, (uint64_t)round_nearest_i64(range_acc * 10.0));
  for (size_t i = 0; i < MAP_N; i += 32) h = fnv_u64(h, (uint64_t)(int64_t)(grid[i] + 1000));
  free(grid);
  free(truth);
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_occupancy_bench(120, 180);
  uint64_t t1 = clock_ns();
  printf("RESULT b0461_occupancy_grid_raycast checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
