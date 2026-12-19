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

static inline double fabs_d(double a) { return a < 0.0 ? -a : a; }
static inline double fdiv_d(double a, double b) { return b != 0.0 ? a / b : 0.0; }

typedef struct { double x, y, z; } Vec3;
typedef struct { Vec3 c; double r2; } Ball;

static inline Vec3 v3_add(Vec3 a, Vec3 b) { return (Vec3){a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Vec3 v3_sub(Vec3 a, Vec3 b) { return (Vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec3 v3_scale(Vec3 a, double s) { return (Vec3){a.x * s, a.y * s, a.z * s}; }
static inline double v3_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 v3_cross(Vec3 a, Vec3 b) {
  return (Vec3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline double v3_dist2(Vec3 a, Vec3 b) { Vec3 d = v3_sub(a, b); return v3_dot(d, d); }
static inline int in_ball(Ball b, Vec3 p) { return v3_dist2(b.c, p) <= b.r2 + 1.0e-7; }

static inline Ball ball_from2(Vec3 a, Vec3 b) {
  Vec3 c = v3_scale(v3_add(a, b), 0.5);
  return (Ball){c, v3_dist2(c, a)};
}

static Ball ball_from3(Vec3 a, Vec3 b, Vec3 c) {
  Vec3 ab = v3_sub(b, a), ac = v3_sub(c, a), cr = v3_cross(ab, ac);
  double den = 2.0 * v3_dot(cr, cr);
  if (den < 1.0e-12) {
    Ball b0 = ball_from2(a, b), b1 = ball_from2(b, c), b2 = ball_from2(c, a);
    if (b0.r2 >= b1.r2 && b0.r2 >= b2.r2) return b0;
    return b1.r2 >= b2.r2 ? b1 : b2;
  }
  double ab2 = v3_dot(ab, ab), ac2 = v3_dot(ac, ac);
  Vec3 num = v3_add(v3_scale(v3_cross(cr, ab), ac2), v3_scale(v3_cross(ac, cr), ab2));
  Vec3 center = v3_add(a, v3_scale(num, 1.0 / den));
  return (Ball){center, v3_dist2(center, a)};
}

static Ball ball_from4(Vec3 a, Vec3 b, Vec3 c, Vec3 d) {
  Vec3 u = v3_sub(b, a), v = v3_sub(c, a), w = v3_sub(d, a);
  double det = v3_dot(u, v3_cross(v, w));
  if (fabs_d(det) < 1.0e-11) {
    Ball b0 = ball_from3(a, b, c); if (in_ball(b0, d)) return b0;
    Ball b1 = ball_from3(a, b, d); if (in_ball(b1, c)) return b1;
    Ball b2 = ball_from3(a, c, d); if (in_ball(b2, b)) return b2;
    return ball_from3(b, c, d);
  }
  double u2 = v3_dot(u, u), v2 = v3_dot(v, v), w2 = v3_dot(w, w);
  Vec3 num = v3_add(v3_add(v3_scale(v3_cross(v, w), u2), v3_scale(v3_cross(w, u), v2)),
                    v3_scale(v3_cross(u, v), w2));
  Vec3 center = v3_add(a, v3_scale(num, fdiv_d(0.5, det)));
  return (Ball){center, v3_dist2(center, a)};
}

static Ball welzl_3d(const Vec3 *restrict pts, size_t n) {
  Ball b = {pts[0], 0.0};
  for (size_t i = 1; i < n; i++) {
    if (!in_ball(b, pts[i])) {
      b = (Ball){pts[i], 0.0};
      for (size_t j = 0; j < i; j++) {
        if (!in_ball(b, pts[j])) {
          b = ball_from2(pts[i], pts[j]);
          for (size_t k = 0; k < j; k++) {
            if (!in_ball(b, pts[k])) {
              b = ball_from3(pts[i], pts[j], pts[k]);
              for (size_t l = 0; l < k; l++) {
                if (!in_ball(b, pts[l])) b = ball_from4(pts[i], pts[j], pts[k], pts[l]);
              }
            }
          }
        }
      }
    }
  }
  return b;
}

static void run_batch(size_t n_clouds, size_t n_pts, int is_3d, uint64_t seed,
                      double *restrict out_r, uint64_t *restrict out_v) {
  Vec3 *pts = (Vec3 *)malloc(n_pts * sizeof(Vec3));
  uint64_t rng = seed, viol = 0;
  double rad_sum = 0.0;
  for (size_t c = 0; c < n_clouds; c++) {
    for (size_t i = 0; i < n_pts; i++) {
      rng = splitmix64(rng); double x = (double)((rng >> 11) & 65535ULL) * 0.00030517578125 - 10.0;
      rng = splitmix64(rng); double y = (double)((rng >> 11) & 65535ULL) * 0.00030517578125 - 10.0;
      double z = 0.0;
      if (is_3d) { rng = splitmix64(rng); z = (double)((rng >> 11) & 65535ULL) * 0.00030517578125 - 10.0; }
      pts[i] = (Vec3){x, y, z};
    }
    Ball ball = welzl_3d(pts, n_pts);
    rad_sum += sqrt(ball.r2);
    for (size_t i = 0; i < n_pts; i++) if (v3_dist2(ball.c, pts[i]) > ball.r2 + 1.0e-5) viol++;
  }
  free(pts);
  *out_r = rad_sum; *out_v = viol;
}

int main(void) {
  uint64_t t0 = clock_ns();
  double r2d, r3d; uint64_t v2d, v3d;
  run_batch(600, 512, 0, 0xb05222d0ULL, &r2d, &v2d);
  run_batch(600, 512, 1, 0xb05223d0ULL, &r3d, &v3d);
  uint64_t q2 = (uint64_t)round_nearest_i64(r2d * 1000.0);
  uint64_t q3 = (uint64_t)round_nearest_i64(r3d * 1000.0);
  uint64_t checksum = (q2 * 0x9e3779b97f4a7c15ULL) ^ q3 ^ ((v2d + v3d) * 0xdeadbeefULL);
  uint64_t t1 = clock_ns();
  printf("RESULT b0257_welzl_enclosing_ball checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
