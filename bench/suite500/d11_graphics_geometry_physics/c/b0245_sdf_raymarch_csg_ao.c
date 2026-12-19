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

static inline int64_t round_nearest_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double mf;
  memcpy(&mf, &mb, sizeof(mf));
  double sh = x + mf;
  uint64_t sb;
  memcpy(&sb, &sh, sizeof(sb));
  return (int64_t)(sb - mb);
}

static inline double fmin_d(double a, double b) { return a < b ? a : b; }
static inline double fmax_d(double a, double b) { return a > b ? a : b; }
static inline double fabs_d(double a) { return a < 0.0 ? -a : a; }
static inline double fclamp_d(double x, double lo, double hi) { return fmin_d(hi, fmax_d(lo, x)); }
static inline double fdiv_d(double a, double b) { return b != 0.0 ? a / b : 0.0; }

typedef struct { double x, y, z; } Vec3;
static inline Vec3 v3_add(Vec3 a, Vec3 b) { return (Vec3){a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Vec3 v3_sub(Vec3 a, Vec3 b) { return (Vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec3 v3_scale(Vec3 a, double s) { return (Vec3){a.x * s, a.y * s, a.z * s}; }
static inline double v3_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline double v3_len(Vec3 a) { return sqrt(v3_dot(a, a)); }
static inline Vec3 v3_norm(Vec3 a) { return v3_scale(a, fdiv_d(1.0, v3_len(a))); }

static inline double smin(double a, double b, double k) {
  double h = fclamp_d(0.5 + 0.5 * fdiv_d(b - a, k), 0.0, 1.0);
  return b * (1.0 - h) + a * h - k * h * (1.0 - h);
}

static inline double sd_sphere(Vec3 p, Vec3 c, double r) { return v3_len(v3_sub(p, c)) - r; }

static inline double sd_box(Vec3 p, Vec3 c, Vec3 b) {
  double qx = fabs_d(p.x - c.x) - b.x;
  double qy = fabs_d(p.y - c.y) - b.y;
  double qz = fabs_d(p.z - c.z) - b.z;
  double ox = fmax_d(qx, 0.0), oy = fmax_d(qy, 0.0), oz = fmax_d(qz, 0.0);
  return sqrt(ox * ox + oy * oy + oz * oz) + fmin_d(fmax_d(qx, fmax_d(qy, qz)), 0.0);
}

static inline double sd_torus(Vec3 p, Vec3 c, double rmaj, double rmin) {
  Vec3 d = v3_sub(p, c);
  double qx = sqrt(d.x * d.x + d.z * d.z) - rmaj;
  return sqrt(qx * qx + d.y * d.y) - rmin;
}

static double map_scene(Vec3 p) {
  double plane = p.y + 1.15;
  double s1 = sd_sphere(p, (Vec3){-0.75, 0.05, 0.1}, 0.72);
  double s2 = sd_sphere(p, (Vec3){0.75, -0.15, -0.15}, 0.64);
  double bx = sd_box(p, (Vec3){0.0, -0.15, 0.45}, (Vec3){0.55, 0.65, 0.45}) - 0.06;
  double tor = sd_torus(p, (Vec3){0.0, -0.45, -0.35}, 0.92, 0.22);
  double hole = sd_sphere(p, (Vec3){0.0, 0.05, 0.15}, 0.46);
  double u1 = smin(s1, s2, 0.35);
  double u2 = smin(u1, bx, 0.28);
  double u3 = smin(u2, tor, 0.22);
  double carved = fmax_d(u3, -hole);
  return fmin_d(plane, carved);
}

static Vec3 calc_normal(Vec3 p) {
  const double e = 0.0015;
  double nx = map_scene((Vec3){p.x + e, p.y, p.z}) - map_scene((Vec3){p.x - e, p.y, p.z});
  double ny = map_scene((Vec3){p.x, p.y + e, p.z}) - map_scene((Vec3){p.x, p.y - e, p.z});
  double nz = map_scene((Vec3){p.x, p.y, p.z + e}) - map_scene((Vec3){p.x, p.y, p.z - e});
  return v3_norm((Vec3){nx, ny, nz});
}

static double calc_ao(Vec3 p, Vec3 n) {
  double occ = 0.0, sca = 1.0;
  for (size_t i = 0; i < 5; i++) {
    double h = 0.04 + 0.14 * (double)i;
    double d = map_scene(v3_add(p, v3_scale(n, h)));
    occ += (h - d) * sca;
    sca *= 0.72;
  }
  return fclamp_d(1.0 - 2.2 * occ, 0.0, 1.0);
}

static double soft_shadow(Vec3 ro, Vec3 rd) {
  double res = 1.0, t = 0.03;
  for (size_t i = 0; i < 24; i++) {
    double h = map_scene(v3_add(ro, v3_scale(rd, t)));
    if (h < 0.001) return 0.0;
    res = fmin_d(res, fdiv_d(8.0 * h, t));
    t += fclamp_d(h, 0.02, 0.35);
    if (t > 8.0) break;
  }
  return fclamp_d(res, 0.0, 1.0);
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t width = 96, height = 96;
  Vec3 ro = {0.0, 0.85, -3.45};
  Vec3 light = v3_norm((Vec3){0.65, 0.9, -0.55});
  double inv_w = 1.0 / (double)width, inv_h = 1.0 / (double)height;
  double sum_lum = 0.0;
  uint64_t hit_count = 0;
  for (size_t py = 0; py < height; py++) {
    double v = 1.0 - ((double)py + 0.5) * inv_h * 2.0;
    for (size_t px = 0; px < width; px++) {
      double u = ((double)px + 0.5) * inv_w * 2.0 - 1.0;
      Vec3 rd = v3_norm((Vec3){u * 0.85, v * 0.85 - 0.18, 1.35});
      double t = 0.0;
      int hit = 0;
      for (size_t s = 0; s < 64; s++) {
        double d = map_scene(v3_add(ro, v3_scale(rd, t)));
        if (d < 0.0015) { hit = 1; break; }
        t += d;
        if (t > 18.0) break;
      }
      if (hit) {
        hit_count++;
        Vec3 p = v3_add(ro, v3_scale(rd, t));
        Vec3 n = calc_normal(p);
        double ao = calc_ao(p, n);
        double sh = soft_shadow(v3_add(p, v3_scale(n, 0.01)), light);
        double diff = fmax_d(0.0, v3_dot(n, light)) * sh;
        double lum = (0.18 * ao + 0.82 * diff * ao) * fdiv_d(1.0, 1.0 + 0.02 * t * t);
        sum_lum += lum;
      }
    }
  }
  uint64_t ql = (uint64_t)round_nearest_i64(sum_lum * 1000.0);
  uint64_t checksum = (ql * 0x9e3779b97f4a7c15ULL) ^ (hit_count * 0x100000001b3ULL);
  uint64_t t1 = clock_ns();
  printf("RESULT b0245_sdf_raymarch_csg_ao checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
