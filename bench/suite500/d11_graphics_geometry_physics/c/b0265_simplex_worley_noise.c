#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define F3 0.3333333333333333
#define G3 0.16666666666666666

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

static inline int64_t floor_i64(double x) {
  int64_t r = round_nearest_i64(x);
  return (double)r > x ? r - 1 : r;
}

static inline uint64_t hash3(int64_t x, int64_t y, int64_t z) {
  uint64_t h = ((uint64_t)x * 374761393ULL) ^ ((uint64_t)y * 668265263ULL) ^ ((uint64_t)z * 2147483647ULL);
  h = (h ^ (h >> 13)) * 1274126177ULL;
  return h ^ (h >> 16);
}

static inline double grad3(uint64_t h, double x, double y, double z) {
  size_t g = (size_t)(h & 15ULL);
  double u = g < 8 ? x : y;
  double v = g < 4 ? y : ((g == 12 || g == 14) ? x : z);
  return ((g & 1U) == 0 ? u : -u) + ((g & 2U) == 0 ? v : -v);
}

static inline double contrib(int64_t ix, int64_t iy, int64_t iz, double x, double y, double z) {
  double t = 0.6 - x * x - y * y - z * z;
  if (t <= 0.0) return 0.0;
  double t2 = t * t;
  return t2 * t2 * grad3(hash3(ix, iy, iz), x, y, z);
}

static double simplex3d(double xin, double yin, double zin) {
  double s = (xin + yin + zin) * F3;
  int64_t i = floor_i64(xin + s), j = floor_i64(yin + s), k = floor_i64(zin + s);
  double t = (double)(i + j + k) * G3;
  double x0 = xin - ((double)i - t), y0 = yin - ((double)j - t), z0 = zin - ((double)k - t);
  int64_t i1 = 0, j1 = 0, k1 = 0, i2 = 0, j2 = 0, k2 = 0;
  if (x0 >= y0) {
    if (y0 >= z0) { i1 = 1; i2 = 1; j2 = 1; }
    else if (x0 >= z0) { i1 = 1; i2 = 1; k2 = 1; }
    else { k1 = 1; i2 = 1; k2 = 1; }
  } else {
    if (y0 < z0) { k1 = 1; j2 = 1; k2 = 1; }
    else if (x0 < z0) { j1 = 1; j2 = 1; k2 = 1; }
    else { j1 = 1; i2 = 1; j2 = 1; }
  }
  return 32.0 * (
      contrib(i, j, k, x0, y0, z0) +
      contrib(i + i1, j + j1, k + k1, x0 - (double)i1 + G3, y0 - (double)j1 + G3, z0 - (double)k1 + G3) +
      contrib(i + i2, j + j2, k + k2, x0 - (double)i2 + 2.0 * G3, y0 - (double)j2 + 2.0 * G3, z0 - (double)k2 + 2.0 * G3) +
      contrib(i + 1, j + 1, k + 1, x0 - 1.0 + 3.0 * G3, y0 - 1.0 + 3.0 * G3, z0 - 1.0 + 3.0 * G3));
}

static inline double worley_diff(double x, double y, double z) {
  int64_t ix = floor_i64(x), iy = floor_i64(y), iz = floor_i64(z);
  double f1 = 1.0e9, f2 = 1.0e9;
  for (int64_t dz = -1; dz <= 1; dz++) {
    int64_t cz = iz + dz;
    for (int64_t dy = -1; dy <= 1; dy++) {
      int64_t cy = iy + dy;
      for (int64_t dx = -1; dx <= 1; dx++) {
        int64_t cx = ix + dx;
        uint64_t h = hash3(cx, cy, cz);
        double fx = (double)cx + (double)(h & 1023ULL) * 0.0009765625;
        double fy = (double)cy + (double)((h >> 10) & 1023ULL) * 0.0009765625;
        double fz = (double)cz + (double)((h >> 20) & 1023ULL) * 0.0009765625;
        double ddx = fx - x, ddy = fy - y, ddz = fz - z;
        double d2 = ddx * ddx + ddy * ddy + ddz * ddz;
        if (d2 < f1) { f2 = f1; f1 = d2; }
        else if (d2 < f2) f2 = d2;
      }
    }
  }
  return sqrt(f2) - sqrt(f1);
}

int main(void) {
  uint64_t t0 = clock_ns();
  double s_sum = 0.0, w_sum = 0.0;
  for (size_t py = 0; py < 224; py++) {
    double y = (double)py * 0.0625;
    for (size_t px = 0; px < 224; px++) {
      double x = (double)px * 0.0625;
      s_sum += simplex3d(x, y, 0.42) + 0.5 * simplex3d(x * 2.1, y * 2.1, 1.3);
      w_sum += worley_diff(x * 0.85, y * 0.85, 0.5);
    }
  }
  uint64_t qs = (uint64_t)round_nearest_i64(s_sum * 10.0);
  uint64_t qw = (uint64_t)round_nearest_i64(w_sum * 100.0);
  uint64_t checksum = (qs * 0x9e3779b97f4a7c15ULL) ^ qw;
  uint64_t t1 = clock_ns();
  printf("RESULT b0265_simplex_worley_noise checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
