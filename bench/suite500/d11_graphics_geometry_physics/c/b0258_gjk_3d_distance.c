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
static inline double fdiv_d(double a, double b) { return b != 0.0 ? a / b : 0.0; }

typedef struct { double x, y, z; } Vec3;
typedef struct { size_t offset, count; Vec3 center; } Polytope;

static inline Vec3 v3_add(Vec3 a, Vec3 b) { return (Vec3){a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Vec3 v3_sub(Vec3 a, Vec3 b) { return (Vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec3 v3_neg(Vec3 a) { return (Vec3){-a.x, -a.y, -a.z}; }
static inline Vec3 v3_scale(Vec3 a, double s) { return (Vec3){a.x * s, a.y * s, a.z * s}; }
static inline double v3_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 v3_cross(Vec3 a, Vec3 b) {
  return (Vec3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

static Vec3 support_poly(const Vec3 *restrict verts, Polytope p, Vec3 d) {
  Vec3 best = verts[p.offset];
  double best_d = v3_dot(best, d);
  for (size_t i = 1; i < p.count; i++) {
    Vec3 v = verts[p.offset + i];
    double dd = v3_dot(v, d);
    if (dd > best_d) { best_d = dd; best = v; }
  }
  return best;
}

static inline Vec3 support_mink(const Vec3 *restrict verts, Polytope a, Polytope b, Vec3 d) {
  return v3_sub(support_poly(verts, a, d), support_poly(verts, b, v3_neg(d)));
}

static Vec3 closest_seg(Vec3 a, Vec3 b, size_t *restrict nn, Vec3 *restrict o0, Vec3 *restrict o1) {
  Vec3 ab = v3_sub(b, a);
  double t = fdiv_d(-v3_dot(a, ab), v3_dot(ab, ab));
  if (t <= 0.0) { *nn = 1; *o0 = a; *o1 = b; return a; }
  if (t >= 1.0) { *nn = 1; *o0 = b; *o1 = a; return b; }
  *nn = 2; *o0 = a; *o1 = b;
  return v3_add(a, v3_scale(ab, t));
}

static Vec3 closest_tri(Vec3 a, Vec3 b, Vec3 c, size_t *restrict nn,
                        Vec3 *restrict o0, Vec3 *restrict o1, Vec3 *restrict o2) {
  Vec3 ab = v3_sub(b, a), ac = v3_sub(c, a), ap = v3_neg(a);
  double d1 = v3_dot(ab, ap), d2 = v3_dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) { *nn = 1; *o0 = a; *o1 = b; *o2 = c; return a; }
  Vec3 bp = v3_neg(b);
  double d3 = v3_dot(ab, bp), d4 = v3_dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) { *nn = 1; *o0 = b; *o1 = a; *o2 = c; return b; }
  double vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    *nn = 2; *o0 = a; *o1 = b; *o2 = c;
    return v3_add(a, v3_scale(ab, fdiv_d(d1, d1 - d3)));
  }
  Vec3 cp = v3_neg(c);
  double d5 = v3_dot(ab, cp), d6 = v3_dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) { *nn = 1; *o0 = c; *o1 = a; *o2 = b; return c; }
  double vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    *nn = 2; *o0 = a; *o1 = c; *o2 = b;
    return v3_add(a, v3_scale(ac, fdiv_d(d2, d2 - d6)));
  }
  double va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    *nn = 2; *o0 = b; *o1 = c; *o2 = a;
    return v3_add(b, v3_scale(v3_sub(c, b), fdiv_d(d4 - d3, (d4 - d3) + (d5 - d6))));
  }
  double denom = fdiv_d(1.0, va + vb + vc);
  *nn = 3; *o0 = a; *o1 = b; *o2 = c;
  return v3_add(v3_add(a, v3_scale(ab, vb * denom)), v3_scale(ac, vc * denom));
}

static int gjk_distance(const Vec3 *restrict verts, Polytope a, Polytope b, double *restrict out_d) {
  Vec3 dir = v3_sub(b.center, a.center);
  if (v3_dot(dir, dir) < 1.0e-12) dir = (Vec3){1.0, 0.0, 0.0};
  Vec3 s0 = support_mink(verts, a, b, dir), s1 = s0, s2 = s0, s3 = s0;
  size_t n = 1;
  Vec3 v = s0;
  for (int iter = 0; iter < 24; iter++) {
    double d2 = v3_dot(v, v);
    if (d2 < 1.0e-10) { *out_d = 0.0; return 1; }
    Vec3 w = support_mink(verts, a, b, v3_neg(v));
    if (v3_dot(v, v) - v3_dot(v, w) <= 1.0e-7 * (1.0 + d2)) { *out_d = sqrt(d2); return 0; }
    if (n == 1) {
      v = closest_seg(s0, w, &n, &s0, &s1);
    } else if (n == 2) {
      v = closest_tri(s0, s1, w, &n, &s0, &s1, &s2);
    } else {
      s3 = w;
      Vec3 n0 = v3_cross(v3_sub(s1, s0), v3_sub(s2, s0));
      double f0 = v3_dot(v3_scale(n0, v3_dot(n0, v3_sub(s3, s0)) > 0.0 ? -1.0 : 1.0), v3_neg(s0));
      Vec3 n1 = v3_cross(v3_sub(s0, s3), v3_sub(s1, s3));
      double f1 = v3_dot(v3_scale(n1, v3_dot(n1, v3_sub(s2, s3)) > 0.0 ? -1.0 : 1.0), v3_neg(s3));
      Vec3 n2 = v3_cross(v3_sub(s1, s3), v3_sub(s2, s3));
      double f2 = v3_dot(v3_scale(n2, v3_dot(n2, v3_sub(s0, s3)) > 0.0 ? -1.0 : 1.0), v3_neg(s3));
      Vec3 n3 = v3_cross(v3_sub(s2, s3), v3_sub(s0, s3));
      double f3 = v3_dot(v3_scale(n3, v3_dot(n3, v3_sub(s1, s3)) > 0.0 ? -1.0 : 1.0), v3_neg(s3));
      if (f0 <= 0.0 && f1 <= 0.0 && f2 <= 0.0 && f3 <= 0.0) { *out_d = 0.0; return 1; }
      Vec3 best_v = {1.0e15, 0.0, 0.0}, b0 = s0, b1 = s1, b2 = s2;
      double best_d2 = 1.0e30;
      size_t bn = 3;
      if (f1 > 0.0) {
        size_t tn; Vec3 t0, t1, t2;
        Vec3 tv = closest_tri(s3, s0, s1, &tn, &t0, &t1, &t2);
        double td2 = v3_dot(tv, tv);
        if (td2 < best_d2) { best_d2 = td2; best_v = tv; bn = tn; b0 = t0; b1 = t1; b2 = t2; }
      }
      if (f2 > 0.0) {
        size_t tn; Vec3 t0, t1, t2;
        Vec3 tv = closest_tri(s3, s1, s2, &tn, &t0, &t1, &t2);
        double td2 = v3_dot(tv, tv);
        if (td2 < best_d2) { best_d2 = td2; best_v = tv; bn = tn; b0 = t0; b1 = t1; b2 = t2; }
      }
      if (f3 > 0.0) {
        size_t tn; Vec3 t0, t1, t2;
        Vec3 tv = closest_tri(s3, s2, s0, &tn, &t0, &t1, &t2);
        double td2 = v3_dot(tv, tv);
        if (td2 < best_d2) { best_d2 = td2; best_v = tv; bn = tn; b0 = t0; b1 = t1; b2 = t2; }
      }
      v = best_v; n = bn; s0 = b0; s1 = b1; s2 = b2;
    }
  }
  *out_d = sqrt(v3_dot(v, v));
  return 0;
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t n_poly = 200, v_per = 16;
  Vec3 *verts = (Vec3 *)malloc(n_poly * v_per * sizeof(Vec3));
  Polytope *polys = (Polytope *)malloc(n_poly * sizeof(Polytope));
  uint64_t rng = 0xb0523914ULL;
  for (size_t p = 0; p < n_poly; p++) {
    rng = splitmix64(rng); double cx = rand_sym(rng) * 8.0;
    rng = splitmix64(rng); double cy = rand_sym(rng) * 8.0;
    rng = splitmix64(rng); double cz = rand_sym(rng) * 8.0;
    polys[p] = (Polytope){p * v_per, v_per, {cx, cy, cz}};
    for (size_t v = 0; v < v_per; v++) {
      rng = splitmix64(rng); double rx = rand_sym(rng) * 1.4;
      rng = splitmix64(rng); double ry = rand_sym(rng) * 1.4;
      rng = splitmix64(rng); double rz = rand_sym(rng) * 1.4;
      verts[p * v_per + v] = (Vec3){cx + rx, cy + ry, cz + rz};
    }
  }
  uint64_t hits = 0;
  double dist_sum = 0.0;
  for (size_t i = 0; i < n_poly; i++) {
    for (size_t j = i + 1; j < n_poly; j++) {
      double d;
      if (gjk_distance(verts, polys[i], polys[j], &d)) hits++;
      else dist_sum += d;
    }
  }
  uint64_t qd = (uint64_t)round_nearest_i64(dist_sum * 100.0);
  uint64_t checksum = (hits * 0x9e3779b97f4a7c15ULL) ^ qd;
  uint64_t t1 = clock_ns();
  printf("RESULT b0258_gjk_3d_distance checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(verts); free(polys);
  return 0;
}
