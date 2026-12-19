#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

typedef struct { double x, y, z; } Vec3;
typedef struct { size_t a, b; double rest, stiff; } DistC;

static inline Vec3 v3_add(Vec3 a, Vec3 b) { return (Vec3){a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Vec3 v3_sub(Vec3 a, Vec3 b) { return (Vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec3 v3_scale(Vec3 a, double s) { return (Vec3){a.x * s, a.y * s, a.z * s}; }
static inline double v3_len(Vec3 a) { return sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t nx = 36, ny = 36, n = nx * ny, steps = 40;
  Vec3 *pos = (Vec3 *)malloc(n * sizeof(Vec3));
  Vec3 *vel = (Vec3 *)calloc(n, sizeof(Vec3));
  Vec3 *pred = (Vec3 *)malloc(n * sizeof(Vec3));
  double *inv_m = (double *)malloc(n * sizeof(double));
  const double spacing = 0.25, diag = spacing * 1.4142135623730951;
  for (size_t j = 0; j < ny; j++) {
    for (size_t i = 0; i < nx; i++) {
      pos[j * nx + i] = (Vec3){((double)i - (double)nx * 0.5) * spacing, 3.5, ((double)j - (double)ny * 0.5) * spacing};
      inv_m[j * nx + i] = 1.0;
    }
  }
  inv_m[0] = 0.0; inv_m[nx - 1] = 0.0;
  DistC *cons = (DistC *)malloc(n * 6 * sizeof(DistC));
  size_t nc = 0;
  for (size_t j = 0; j < ny; j++) {
    for (size_t i = 0; i < nx; i++) {
      size_t idx = j * nx + i;
      if (i + 1 < nx) cons[nc++] = (DistC){idx, idx + 1, spacing, 0.85};
      if (j + 1 < ny) cons[nc++] = (DistC){idx, idx + nx, spacing, 0.85};
      if (i + 1 < nx && j + 1 < ny) {
        cons[nc++] = (DistC){idx, idx + nx + 1, diag, 0.55};
        cons[nc++] = (DistC){idx + 1, idx + nx, diag, 0.55};
      }
      if (i + 2 < nx) cons[nc++] = (DistC){idx, idx + 2, spacing * 2.0, 0.25};
      if (j + 2 < ny) cons[nc++] = (DistC){idx, idx + nx * 2, spacing * 2.0, 0.25};
    }
  }
  const double dt = 0.012, inv_dt = 1.0 / dt, sphere_r = 1.35;
  const Vec3 sphere_c = {0.0, 1.5, 0.2};
  uint64_t sphere_hits = 0;
  for (size_t st = 0; st < steps; st++) {
    for (size_t i = 0; i < n; i++) {
      if (inv_m[i] > 0.0) {
        vel[i] = (Vec3){vel[i].x * 0.992 + 0.15 * dt, vel[i].y * 0.992 - 9.81 * dt, vel[i].z * 0.992};
        pred[i] = v3_add(pos[i], v3_scale(vel[i], dt));
      } else pred[i] = pos[i];
    }
    for (int it = 0; it < 6; it++) {
      for (size_t ci = 0; ci < nc; ci++) {
        DistC c = cons[ci];
        double wa = inv_m[c.a], wb = inv_m[c.b], wsum = wa + wb;
        if (wsum > 0.0) {
          Vec3 d = v3_sub(pred[c.b], pred[c.a]);
          double l = v3_len(d);
          if (l > 1.0e-8) {
            Vec3 corr = v3_scale(d, fdiv_d((l - c.rest) * c.stiff, l * wsum));
            if (wa > 0.0) pred[c.a] = v3_add(pred[c.a], v3_scale(corr, wa));
            if (wb > 0.0) pred[c.b] = v3_sub(pred[c.b], v3_scale(corr, wb));
          }
        }
      }
      for (size_t i = 0; i < n; i++) {
        if (inv_m[i] > 0.0) {
          Vec3 d = v3_sub(pred[i], sphere_c);
          double l = v3_len(d);
          if (l < sphere_r && l > 1.0e-8) { pred[i] = v3_add(sphere_c, v3_scale(d, sphere_r / l)); sphere_hits++; }
        }
      }
    }
    for (size_t i = 0; i < n; i++) {
      if (inv_m[i] > 0.0) { vel[i] = v3_scale(v3_sub(pred[i], pos[i]), inv_dt); pos[i] = pred[i]; }
    }
  }
  double ysum = 0.0;
  for (size_t i = 0; i < n; i++) ysum += pos[i].x * 0.5 + pos[i].y + pos[i].z * 0.25;
  uint64_t qy = (uint64_t)round_nearest_i64(ysum * 100.0);
  uint64_t checksum = (sphere_hits * 0x9e3779b97f4a7c15ULL) ^ qy;
  uint64_t t1 = clock_ns();
  printf("RESULT b0260_pbd_cloth_solver checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(pos); free(vel); free(pred); free(inv_m); free(cons);
  return 0;
}
