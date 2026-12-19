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

static inline double rand_sym(uint64_t rng) {
  return (double)((rng >> 11) & 65535ULL) * 0.000030517578125 - 1.0;
}
static inline double fmax_d(double a, double b) { return a > b ? a : b; }

typedef struct { double x, y, z; } Vec3;
typedef struct { Vec3 p0, p1, p2, p3; } Cubic;

static inline Vec3 v3_mid(Vec3 a, Vec3 b) { return (Vec3){(a.x + b.x) * 0.5, (a.y + b.y) * 0.5, (a.z + b.z) * 0.5}; }

static void tessellate(Cubic c, double tol16_sq, size_t depth, uint64_t *restrict segs, double *restrict len) {
  double ux = 3.0 * c.p1.x - 2.0 * c.p0.x - c.p3.x;
  double uy = 3.0 * c.p1.y - 2.0 * c.p0.y - c.p3.y;
  double uz = 3.0 * c.p1.z - 2.0 * c.p0.z - c.p3.z;
  double vx = 3.0 * c.p2.x - 2.0 * c.p3.x - c.p0.x;
  double vy = 3.0 * c.p2.y - 2.0 * c.p3.y - c.p0.y;
  double vz = 3.0 * c.p2.z - 2.0 * c.p3.z - c.p0.z;
  if (depth == 0 || fmax_d(ux * ux + uy * uy + uz * uz, vx * vx + vy * vy + vz * vz) <= tol16_sq) {
    double dx = c.p3.x - c.p0.x, dy = c.p3.y - c.p0.y, dz = c.p3.z - c.p0.z;
    (*segs)++;
    *len += sqrt(dx * dx + dy * dy + dz * dz);
    return;
  }
  Vec3 m01 = v3_mid(c.p0, c.p1), m12 = v3_mid(c.p1, c.p2), m23 = v3_mid(c.p2, c.p3);
  Vec3 m012 = v3_mid(m01, m12), m123 = v3_mid(m12, m23), mid = v3_mid(m012, m123);
  tessellate((Cubic){c.p0, m01, m012, mid}, tol16_sq, depth - 1, segs, len);
  tessellate((Cubic){mid, m123, m23, c.p3}, tol16_sq, depth - 1, segs, len);
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t n = 16000;
  Cubic *curves = (Cubic *)malloc(n * sizeof(Cubic));
  uint64_t rng = 0xb0533be2ULL;
  for (size_t i = 0; i < n; i++) {
    rng = splitmix64(rng); double x0 = rand_sym(rng) * 5.0;
    rng = splitmix64(rng); double y0 = rand_sym(rng) * 5.0;
    rng = splitmix64(rng); double z0 = rand_sym(rng) * 5.0;
    rng = splitmix64(rng); double x1 = x0 + rand_sym(rng) * 6.0;
    rng = splitmix64(rng); double y1 = y0 + rand_sym(rng) * 6.0;
    rng = splitmix64(rng); double z1 = z0 + rand_sym(rng) * 6.0;
    rng = splitmix64(rng); double x2 = x1 + rand_sym(rng) * 6.0;
    rng = splitmix64(rng); double y2 = y1 + rand_sym(rng) * 6.0;
    rng = splitmix64(rng); double z2 = z1 + rand_sym(rng) * 6.0;
    rng = splitmix64(rng); double x3 = x2 + rand_sym(rng) * 5.0;
    rng = splitmix64(rng); double y3 = y2 + rand_sym(rng) * 5.0;
    rng = splitmix64(rng); double z3 = z2 + rand_sym(rng) * 5.0;
    curves[i] = (Cubic){{x0,y0,z0}, {x1,y1,z1}, {x2,y2,z2}, {x3,y3,z3}};
  }
  const double tol16_sq = 16.0 * 0.0025 * 0.0025;
  uint64_t segs = 0;
  double tot_len = 0.0;
  for (size_t i = 0; i < n; i++) tessellate(curves[i], tol16_sq, 10, &segs, &tot_len);
  uint64_t ql = (uint64_t)round_nearest_i64(tot_len * 100.0);
  uint64_t checksum = (segs * 0x9e3779b97f4a7c15ULL) ^ ql;
  uint64_t t1 = clock_ns();
  printf("RESULT b0263_bezier_de_casteljau checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(curves);
  return 0;
}
