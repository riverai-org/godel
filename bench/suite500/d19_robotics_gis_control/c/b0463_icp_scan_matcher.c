#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

typedef struct {
  double x, y, nx, ny;
} ScanPt;

typedef struct {
  double tx, ty, th;
} Pose2D;

static inline void solve_3x3(double a00, double a01, double a02, double a11, double a12, double a22,
                             double b0, double b1, double b2, double *restrict x0,
                             double *restrict x1, double *restrict x2) {
  double d00 = a00 + 1.0e-6, d11 = a11 + 1.0e-6, d22 = a22 + 1.0e-6;
  double c00 = d11 * d22 - a12 * a12;
  double c01 = a02 * a12 - a01 * d22;
  double c02 = a01 * a12 - a02 * d11;
  double c11 = d00 * d22 - a02 * a02;
  double c12 = a01 * a02 - d00 * a12;
  double c22 = d00 * d11 - a01 * a01;
  double det = d00 * c00 + a01 * c01 + a02 * c02;
  if (fabs(det) < 1.0e-12) {
    *x0 = 0.0; *x1 = 0.0; *x2 = 0.0;
    return;
  }
  double inv = 1.0 / det;
  *x0 = (c00 * b0 + c01 * b1 + c02 * b2) * inv;
  *x1 = (c01 * b0 + c11 * b1 + c12 * b2) * inv;
  *x2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv;
}

static Pose2D icp_point_to_point(const ScanPt *restrict src, size_t ns, const ScanPt *restrict dst,
                                 size_t nd, Pose2D pose, size_t iters) {
  for (size_t it = 0; it < iters; it++) {
    double c = cos(pose.th), s = sin(pose.th);
    double sx = 0.0, sy = 0.0, dx_sum = 0.0, dy_sum = 0.0, count = 0.0;
    double s_xx = 0.0, s_xy = 0.0, s_yx = 0.0, s_yy = 0.0;
    for (size_t i = 0; i < ns; i++) {
      double px = c * src[i].x - s * src[i].y + pose.tx;
      double py = s * src[i].x + c * src[i].y + pose.ty;
      double best_d2 = 1.0e30;
      size_t best_j = 0;
      for (size_t j = 0; j < nd; j++) {
        double ex = px - dst[j].x, ey = py - dst[j].y;
        double d2 = ex * ex + ey * ey;
        if (d2 < best_d2) { best_d2 = d2; best_j = j; }
      }
      if (best_d2 < 4.0) {
        ScanPt q = dst[best_j];
        sx += px; sy += py; dx_sum += q.x; dy_sum += q.y;
        s_xx += px * q.x; s_xy += px * q.y; s_yx += py * q.x; s_yy += py * q.y;
        count += 1.0;
      }
    }
    if (count < 3.0) break;
    double inv = 1.0 / count;
    double mx = sx * inv, my = sy * inv, qx = dx_sum * inv, qy = dy_sum * inv;
    double num = (s_xy - count * mx * qy) - (s_yx - count * my * qx);
    double den = (s_xx - count * mx * qx) + (s_yy - count * my * qy);
    double dth = atan2(num, den);
    double cd = cos(dth), sd = sin(dth);
    double dtx = qx - (cd * mx - sd * my);
    double dty = qy - (sd * mx + cd * my);
    double ntx = cd * pose.tx - sd * pose.ty + dtx;
    double nty = sd * pose.tx + cd * pose.ty + dty;
    pose = (Pose2D){ntx, nty, pose.th + dth};
    if (fabs(dtx) + fabs(dty) + fabs(dth) < 1.0e-7) break;
  }
  return pose;
}

static Pose2D icp_point_to_plane(const ScanPt *restrict src, size_t ns, const ScanPt *restrict dst,
                                 size_t nd, Pose2D pose, size_t iters) {
  for (size_t it = 0; it < iters; it++) {
    double c = cos(pose.th), s = sin(pose.th);
    double h00 = 0.0, h01 = 0.0, h02 = 0.0, h11 = 0.0, h12 = 0.0, h22 = 0.0;
    double b0 = 0.0, b1 = 0.0, b2 = 0.0;
    for (size_t i = 0; i < ns; i++) {
      double px = c * src[i].x - s * src[i].y + pose.tx;
      double py = s * src[i].x + c * src[i].y + pose.ty;
      double best_d2 = 1.0e30;
      size_t best_j = 0;
      for (size_t j = 0; j < nd; j++) {
        double ex = px - dst[j].x, ey = py - dst[j].y;
        double d2 = ex * ex + ey * ey;
        if (d2 < best_d2) { best_d2 = d2; best_j = j; }
      }
      if (best_d2 < 4.0) {
        ScanPt q = dst[best_j];
        double r = (px - q.x) * q.nx + (py - q.y) * q.ny;
        double j0 = q.nx, j1 = q.ny, j2 = px * q.ny - py * q.nx;
        h00 += j0 * j0; h01 += j0 * j1; h02 += j0 * j2;
        h11 += j1 * j1; h12 += j1 * j2; h22 += j2 * j2;
        b0 -= j0 * r; b1 -= j1 * r; b2 -= j2 * r;
      }
    }
    double dtx = 0.0, dty = 0.0, dth = 0.0;
    solve_3x3(h00, h01, h02, h11, h12, h22, b0, b1, b2, &dtx, &dty, &dth);
    pose.tx += dtx; pose.ty += dty; pose.th += dth;
    if (fabs(dtx) + fabs(dty) + fabs(dth) < 1.0e-7) break;
  }
  return pose;
}

static void build_room_scan(ScanPt *restrict pts, size_t n, Pose2D pose) {
  double d_ang = 6.283185307179586 / (double)(int64_t)n;
  double c = cos(pose.th), s = sin(pose.th);
  for (size_t i = 0; i < n; i++) {
    double a = (double)(int64_t)i * d_ang;
    double r = 6.0 + 1.8 * cos(3.0 * a) + 0.9 * sin(5.0 * a);
    double dr = -5.4 * sin(3.0 * a) + 4.5 * cos(5.0 * a);
    double wx = r * cos(a), wy = r * sin(a);
    double tx = dr * cos(a) - r * sin(a), ty = dr * sin(a) + r * cos(a);
    double ninv = 1.0 / sqrt(tx * tx + ty * ty);
    double nx0 = ty * ninv, ny0 = -tx * ninv;
    pts[i] = (ScanPt){c * wx - s * wy + pose.tx, s * wx + c * wy + pose.ty,
                      c * nx0 - s * ny0, s * nx0 + c * ny0};
  }
}

static uint64_t run_icp_bench(size_t trials) {
  const size_t n = 180;
  ScanPt src[180], dst[180];
  build_room_scan(src, n, (Pose2D){0.0, 0.0, 0.0});
  uint64_t h = FNV_OFFSET;
  for (size_t k = 0; k < trials; k++) {
    double fk = (double)(int64_t)k;
    Pose2D true_pose = {0.35 * sin(fk * 0.7), 0.32 * cos(fk * 0.5), 0.14 * sin(fk * 0.3)};
    build_room_scan(dst, n, true_pose);
    Pose2D p2p = icp_point_to_point(src, n, dst, n, (Pose2D){0.0, 0.0, 0.0}, 16);
    Pose2D p2l = icp_point_to_plane(src, n, dst, n, p2p, 10);
    h = fnv_u64(h, quantize(p2l.tx, 10000.0) ^ quantize(p2l.ty, 10000.0));
    h = fnv_u64(h, quantize(p2l.th, 10000.0));
  }
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_icp_bench(24);
  uint64_t t1 = clock_ns();
  printf("RESULT b0463_icp_scan_matcher checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
