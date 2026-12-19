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

static inline double fabs_d(double a) { return a < 0.0 ? -a : a; }
static inline double fdiv_d(double a, double b) { return b != 0.0 ? a / b : 0.0; }

typedef struct { double x, y, z; } Vec3;
static inline Vec3 v3_sub(Vec3 a, Vec3 b) { return (Vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec3 v3_cross(Vec3 a, Vec3 b) {
  return (Vec3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline double v3_len(Vec3 a) { return sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }

static inline Vec3 interp_v3(Vec3 a, Vec3 b, double va, double vb, double iso) {
  double d = vb - va;
  double t = fabs_d(d) > 1.0e-9 ? (iso - va) / d : 0.5;
  return (Vec3){a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
}

static inline double field_3d(double x, double y, double z) {
  double d0 = (x - 0.55) * (x - 0.55) + (y - 0.25) * (y - 0.25) + (z + 0.15) * (z + 0.15) + 0.08;
  double d1 = (x + 0.52) * (x + 0.52) + (y + 0.30) * (y + 0.30) + (z - 0.25) * (z - 0.25) + 0.08;
  double d2 = x * x + (y - 0.58) * (y - 0.58) + (z - 0.35) * (z - 0.35) + 0.08;
  double d3 = (x + 0.10) * (x + 0.10) + (y + 0.45) * (y + 0.45) + (z + 0.55) * (z + 0.55) + 0.08;
  return 0.42 / d0 + 0.38 / d1 + 0.34 / d2 + 0.30 / d3;
}

static void marching_squares(size_t n, double iso, uint64_t *restrict out_s, double *restrict out_p) {
  size_t stride = n + 1;
  double *grid = (double *)malloc(stride * stride * sizeof(double));
  double step = 3.0 / (double)n;
  for (size_t j = 0; j < stride; j++) {
    double y = -1.5 + (double)j * step;
    for (size_t i = 0; i < stride; i++) {
      double x = -1.5 + (double)i * step;
      grid[j * stride + i] = field_3d(x, y, 0.0);
    }
  }
  uint64_t segs = 0;
  double perim = 0.0;
  for (size_t j = 0; j < n; j++) {
    double y0 = -1.5 + (double)j * step, y1 = y0 + step;
    for (size_t i = 0; i < n; i++) {
      double x0 = -1.5 + (double)i * step, x1 = x0 + step;
      double v00 = grid[j * stride + i], v10 = grid[j * stride + i + 1];
      double v11 = grid[(j + 1) * stride + i + 1], v01 = grid[(j + 1) * stride + i];
      uint32_t mask = (v00 >= iso ? 1U : 0U) | (v10 >= iso ? 2U : 0U) |
                      (v11 >= iso ? 4U : 0U) | (v01 >= iso ? 8U : 0U);
      if (mask != 0 && mask != 15) {
        double px[4], py[4];
        size_t cnt = 0;
        if (((mask & 1U) != 0) != ((mask & 2U) != 0)) { px[cnt] = x0 + fdiv_d(iso - v00, v10 - v00) * step; py[cnt++] = y0; }
        if (((mask & 2U) != 0) != ((mask & 4U) != 0)) { px[cnt] = x1; py[cnt++] = y0 + fdiv_d(iso - v10, v11 - v10) * step; }
        if (((mask & 4U) != 0) != ((mask & 8U) != 0)) { px[cnt] = x0 + fdiv_d(iso - v01, v11 - v01) * step; py[cnt++] = y1; }
        if (((mask & 8U) != 0) != ((mask & 1U) != 0)) { px[cnt] = x0; py[cnt++] = y0 + fdiv_d(iso - v00, v01 - v00) * step; }
        if (cnt >= 2) { double dx = px[1] - px[0], dy = py[1] - py[0]; perim += sqrt(dx * dx + dy * dy); segs++; }
        if (cnt == 4) { double dx = px[3] - px[2], dy = py[3] - py[2]; perim += sqrt(dx * dx + dy * dy); segs++; }
      }
    }
  }
  free(grid);
  *out_s = segs; *out_p = perim;
}

static void eval_tet(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3,
                     double v0, double v1, double v2, double v3, double iso,
                     uint64_t *restrict tris, double *restrict area) {
  Vec3 pts[4] = {p0, p1, p2, p3};
  double vals[4] = {v0, v1, v2, v3};
  size_t ins[4], out[4], ni = 0, no = 0;
  for (size_t k = 0; k < 4; k++) {
    if (vals[k] >= iso) ins[ni++] = k; else out[no++] = k;
  }
  if (ni == 0 || ni == 4) return;
  if (ni == 1) {
    size_t i0 = ins[0];
    Vec3 a = interp_v3(pts[i0], pts[out[0]], vals[i0], vals[out[0]], iso);
    Vec3 b = interp_v3(pts[i0], pts[out[1]], vals[i0], vals[out[1]], iso);
    Vec3 c = interp_v3(pts[i0], pts[out[2]], vals[i0], vals[out[2]], iso);
    (*tris)++; *area += v3_len(v3_cross(v3_sub(b, a), v3_sub(c, a))) * 0.5;
    return;
  }
  if (ni == 3) {
    size_t o0 = out[0];
    Vec3 a = interp_v3(pts[o0], pts[ins[0]], vals[o0], vals[ins[0]], iso);
    Vec3 b = interp_v3(pts[o0], pts[ins[1]], vals[o0], vals[ins[1]], iso);
    Vec3 c = interp_v3(pts[o0], pts[ins[2]], vals[o0], vals[ins[2]], iso);
    (*tris)++; *area += v3_len(v3_cross(v3_sub(b, a), v3_sub(c, a))) * 0.5;
    return;
  }
  Vec3 a = interp_v3(pts[ins[0]], pts[out[0]], vals[ins[0]], vals[out[0]], iso);
  Vec3 b = interp_v3(pts[ins[0]], pts[out[1]], vals[ins[0]], vals[out[1]], iso);
  Vec3 c = interp_v3(pts[ins[1]], pts[out[0]], vals[ins[1]], vals[out[0]], iso);
  Vec3 d = interp_v3(pts[ins[1]], pts[out[1]], vals[ins[1]], vals[out[1]], iso);
  *tris += 2;
  *area += v3_len(v3_cross(v3_sub(b, a), v3_sub(c, a))) * 0.5 +
           v3_len(v3_cross(v3_sub(c, b), v3_sub(d, b))) * 0.5;
}

static void marching_cubes(size_t n, double iso, uint64_t *restrict out_t, double *restrict out_a) {
  size_t s = n + 1;
  double *vol = (double *)malloc(s * s * s * sizeof(double));
  double step = 3.0 / (double)n;
  for (size_t k = 0; k < s; k++) {
    double z = -1.5 + (double)k * step;
    for (size_t j = 0; j < s; j++) {
      double y = -1.5 + (double)j * step;
      size_t base = (k * s + j) * s;
      for (size_t i = 0; i < s; i++) {
        double x = -1.5 + (double)i * step;
        vol[base + i] = field_3d(x, y, z);
      }
    }
  }
  uint64_t tris = 0;
  double area = 0.0;
  for (size_t k = 0; k < n; k++) {
    double z0 = -1.5 + (double)k * step, z1 = z0 + step;
    for (size_t j = 0; j < n; j++) {
      double y0 = -1.5 + (double)j * step, y1 = y0 + step;
      for (size_t i = 0; i < n; i++) {
        double x0 = -1.5 + (double)i * step, x1 = x0 + step;
        size_t b0 = (k * s + j) * s + i, b1 = ((k + 1) * s + j) * s + i;
        double v0 = vol[b0], v1 = vol[b0 + 1], v2 = vol[b0 + s + 1], v3 = vol[b0 + s];
        double v4 = vol[b1], v5 = vol[b1 + 1], v6 = vol[b1 + s + 1], v7 = vol[b1 + s];
        int all_in = v0 >= iso && v1 >= iso && v2 >= iso && v3 >= iso && v4 >= iso && v5 >= iso && v6 >= iso && v7 >= iso;
        int all_out = v0 < iso && v1 < iso && v2 < iso && v3 < iso && v4 < iso && v5 < iso && v6 < iso && v7 < iso;
        if (!all_in && !all_out) {
          Vec3 p0={x0,y0,z0}, p1={x1,y0,z0}, p2={x1,y1,z0}, p3={x0,y1,z0};
          Vec3 p4={x0,y0,z1}, p5={x1,y0,z1}, p6={x1,y1,z1}, p7={x0,y1,z1};
          eval_tet(p0, p5, p1, p6, v0, v5, v1, v6, iso, &tris, &area);
          eval_tet(p0, p1, p2, p6, v0, v1, v2, v6, iso, &tris, &area);
          eval_tet(p0, p2, p3, p6, v0, v2, v3, v6, iso, &tris, &area);
          eval_tet(p0, p3, p7, p6, v0, v3, v7, v6, iso, &tris, &area);
          eval_tet(p0, p7, p4, p6, v0, v7, v4, v6, iso, &tris, &area);
          eval_tet(p0, p4, p5, p6, v0, v4, v5, v6, iso, &tris, &area);
        }
      }
    }
  }
  free(vol);
  *out_t = tris; *out_a = area;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t segs, tris;
  double perim, area;
  marching_squares(256, 1.35, &segs, &perim);
  marching_cubes(64, 1.35, &tris, &area);
  uint64_t qp = (uint64_t)round_nearest_i64(perim * 1000.0);
  uint64_t qa = (uint64_t)round_nearest_i64(area * 1000.0);
  uint64_t checksum = ((segs * 131ULL + tris) * 0x9e3779b97f4a7c15ULL) ^ qp ^ (qa << 16);
  uint64_t t1 = clock_ns();
  printf("RESULT b0253_marching_squares_cubes checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
