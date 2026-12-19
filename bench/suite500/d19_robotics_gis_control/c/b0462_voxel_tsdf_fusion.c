#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { HASH_CAP = 65536, HASH_MASK = 65535 };
static const double VOXEL_SIZE = 0.0625;
static const double TRUNC_M = 0.1875;
static const double MAX_WEIGHT = 64.0;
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

static inline uint64_t pack_voxel_key(int64_t vx, int64_t vy, int64_t vz) {
  uint64_t ux = ((uint64_t)(vx + 32768)) & 0xfffffULL;
  uint64_t uy = ((uint64_t)(vy + 32768)) & 0xfffffULL;
  uint64_t uz = ((uint64_t)(vz + 32768)) & 0xfffffULL;
  return (ux << 40) | (uy << 20) | uz | 0x8000000000000000ULL;
}

static inline size_t voxel_slot(uint64_t key) {
  uint64_t h = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
  return (size_t)(h ^ (h >> 27)) & HASH_MASK;
}

typedef struct {
  uint64_t key;
  double tsdf;
  double weight;
} TsdfVoxel;

static inline void tsdf_integrate_voxel(TsdfVoxel *restrict table, int64_t vx, int64_t vy,
                                        int64_t vz, double sdf) {
  uint64_t key = pack_voxel_key(vx, vy, vz);
  size_t slot = voxel_slot(key);
  double tsdf_obs = sdf > TRUNC_M ? 1.0 : (sdf < -TRUNC_M ? -1.0 : sdf / TRUNC_M);
  for (size_t p = 0; p < 32; p++) {
    TsdfVoxel cur = table[slot];
    if (cur.key == 0ULL) {
      table[slot] = (TsdfVoxel){key, tsdf_obs, 1.0};
      return;
    }
    if (cur.key == key) {
      double w_old = cur.weight;
      double w_new = w_old + 1.0 > MAX_WEIGHT ? MAX_WEIGHT : w_old + 1.0;
      double t_new = (cur.tsdf * w_old + tsdf_obs) / (w_old + 1.0);
      table[slot] = (TsdfVoxel){key, t_new, w_new};
      return;
    }
    slot = (slot + 1) & HASH_MASK;
  }
}

static inline bool tsdf_lookup(const TsdfVoxel *restrict table, int64_t vx, int64_t vy, int64_t vz,
                               double *restrict out) {
  uint64_t key = pack_voxel_key(vx, vy, vz);
  size_t slot = voxel_slot(key);
  for (size_t p = 0; p < 32; p++) {
    TsdfVoxel cur = table[slot];
    if (cur.key == 0ULL) return false;
    if (cur.key == key) {
      *out = cur.tsdf;
      return true;
    }
    slot = (slot + 1) & HASH_MASK;
  }
  return false;
}

static void fuse_depth_frame(TsdfVoxel *restrict table, double cam_yaw, size_t img_w,
                             size_t img_h) {
  double cy = cos(cam_yaw), sy = sin(cam_yaw);
  double cam_x = -2.2 * cy, cam_y = -2.2 * sy, cam_z = 0.25 * sin(2.0 * cam_yaw);
  double inv_v = 1.0 / VOXEL_SIZE;
  for (size_t py = 0; py < img_h; py++) {
    double ny = ((double)(int64_t)py - (double)(int64_t)(img_h / 2)) * 0.018;
    for (size_t px = 0; px < img_w; px++) {
      double nx = ((double)(int64_t)px - (double)(int64_t)(img_w / 2)) * 0.018;
      double inv_r = 1.0 / sqrt(1.0 + nx * nx + ny * ny);
      double dcx = inv_r, dcy = nx * inv_r, dcz = ny * inv_r;
      double dx = cy * dcx - sy * dcy;
      double dy = sy * dcx + cy * dcy;
      double dz = dcz;
      double b = cam_x * dx + cam_y * dy + cam_z * dz;
      double c = cam_x * cam_x + cam_y * cam_y + cam_z * cam_z - 0.7225;
      double disc = b * b - c;
      if (disc > 0.0) {
        double depth = -b - sqrt(disc);
        if (depth > 0.3 && depth < 4.5) {
          for (size_t step_i = 0; step_i < 7; step_i++) {
            double offset = ((double)(int64_t)step_i - 3.0) * VOXEL_SIZE;
            double t = depth + offset;
            int64_t vx = round_nearest_i64((cam_x + t * dx) * inv_v);
            int64_t vy = round_nearest_i64((cam_y + t * dy) * inv_v);
            int64_t vz = round_nearest_i64((cam_z + t * dz) * inv_v);
            tsdf_integrate_voxel(table, vx, vy, vz, -offset);
          }
        }
      }
    }
  }
}

static uint64_t run_tsdf_bench(size_t frames) {
  TsdfVoxel *restrict table = (TsdfVoxel *)calloc(HASH_CAP, sizeof(TsdfVoxel));
  for (size_t f = 0; f < frames; f++)
    fuse_depth_frame(table, 0.13 + (double)(int64_t)f * 0.28, 64, 48);
  uint64_t active = 0, zero_cross = 0;
  double tsdf_sum = 0.0;
  for (size_t slot = 0; slot < HASH_CAP; slot++) {
    TsdfVoxel v = table[slot];
    if (v.key != 0ULL) {
      active++;
      tsdf_sum += v.tsdf;
      int64_t vx = (int64_t)((v.key >> 40) & 0xfffffULL) - 32768;
      int64_t vy = (int64_t)((v.key >> 20) & 0xfffffULL) - 32768;
      int64_t vz = (int64_t)(v.key & 0xfffffULL) - 32768;
      double nt = 0.0;
      if (tsdf_lookup(table, vx + 1, vy, vz, &nt) &&
          ((v.tsdf >= 0.0 && nt < 0.0) || (v.tsdf < 0.0 && nt >= 0.0))) {
        zero_cross++;
      }
    }
  }
  uint64_t h = fnv_u64(FNV_OFFSET, active ^ (zero_cross << 24));
  h = fnv_u64(h, quantize(tsdf_sum, 10.0));
  free(table);
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_tsdf_bench(72);
  uint64_t t1 = clock_ns();
  printf("RESULT b0462_voxel_tsdf_fusion checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
