#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define SM_SIZE 256
#define VIEW_SIZE 256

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

typedef struct { double cx, cy, cz, r; } Caster;

static inline void world_to_light(double x, double y, double z, double *lx, double *ly, double *lz) {
  *lx = x * 0.8 + y * 0.6;
  *ly = z * 0.85 - y * 0.25;
  *lz = 12.0 - (y * 0.8 - x * 0.6);
}

int main(void) {
  uint64_t t0 = clock_ns();
  Caster cs[18];
  for (size_t i = 0; i < 18; i++) {
    double gx = (double)(i % 6) - 2.5, gz = (double)(i / 6) - 1.0;
    cs[i] = (Caster){gx * 1.45, 1.2 + 0.35 * (double)(i % 3), gz * 1.85 + 0.1 * (double)i, 0.55 + 0.08 * (double)(i % 4)};
  }
  double *sm = (double *)malloc(SM_SIZE * SM_SIZE * sizeof(double));
  double inv = 1.0 / (double)SM_SIZE, sm_sum = 0.0;
  for (size_t py = 0; py < SM_SIZE; py++) {
    double ly = ((double)py + 0.5) * inv * 12.0 - 6.0;
    size_t row = py * SM_SIZE;
    for (size_t px = 0; px < SM_SIZE; px++) {
      double lx = ((double)px + 0.5) * inv * 12.0 - 6.0;
      double best_z = 12.0;
      for (size_t ci = 0; ci < 18; ci++) {
        double cx, cy, cz;
        world_to_light(cs[ci].cx, cs[ci].cy, cs[ci].cz, &cx, &cy, &cz);
        double dx = lx - cx, dy = ly - cy, d2 = dx * dx + dy * dy;
        if (d2 < cs[ci].r * cs[ci].r) {
          double z = cz - sqrt(cs[ci].r * cs[ci].r - d2);
          if (z < best_z) best_z = z;
        }
      }
      sm[row + px] = best_z;
      sm_sum += best_z;
    }
  }
  double inv_v = 1.0 / (double)VIEW_SIZE, vis_sum = 0.0;
  const double bias = 0.035;
  for (size_t py = 0; py < VIEW_SIZE; py++) {
    double wz = ((double)py + 0.5) * inv_v * 10.0 - 5.0;
    for (size_t px = 0; px < VIEW_SIZE; px++) {
      double wx = ((double)px + 0.5) * inv_v * 10.0 - 5.0;
      double lx, ly, lz;
      world_to_light(wx, 0.15 * (wx * 0.25), wz, &lx, &ly, &lz);
      int64_t iu = round_nearest_i64((lx + 6.0) * 0.08333333333333333 * (double)SM_SIZE - 0.5);
      int64_t iv = round_nearest_i64((ly + 6.0) * 0.08333333333333333 * (double)SM_SIZE - 0.5);
      size_t lit = 0;
      for (int64_t oy = -2; oy <= 2; oy++) {
        int64_t sy = iv + oy;
        size_t csy = sy < 0 ? 0 : (sy >= SM_SIZE ? SM_SIZE - 1 : (size_t)sy);
        size_t srow = csy * SM_SIZE;
        for (int64_t ox = -2; ox <= 2; ox++) {
          int64_t sx = iu + ox;
          size_t csx = sx < 0 ? 0 : (sx >= SM_SIZE ? SM_SIZE - 1 : (size_t)sx);
          if (lz - bias <= sm[srow + csx]) lit++;
        }
      }
      vis_sum += (double)lit * 0.04;
    }
  }
  uint64_t qv = (uint64_t)round_nearest_i64(vis_sum * 100.0);
  uint64_t qs = (uint64_t)round_nearest_i64(sm_sum * 10.0);
  uint64_t checksum = (qv * 0x9e3779b97f4a7c15ULL) ^ qs;
  uint64_t t1 = clock_ns();
  printf("RESULT b0270_shadow_map_pcf checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(sm);
  return 0;
}
