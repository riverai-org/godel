#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define INF 1.0e20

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
static inline double fdiv_d(double a, double b) { return b != 0.0 ? a / b : 0.0; }

typedef struct { double x, y, z; } Vec3;
static inline Vec3 v3_add(Vec3 a, Vec3 b) { return (Vec3){a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Vec3 v3_sub(Vec3 a, Vec3 b) { return (Vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec3 v3_scale(Vec3 a, double s) { return (Vec3){a.x * s, a.y * s, a.z * s}; }
static inline double v3_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 v3_norm(Vec3 a) { return v3_scale(a, fdiv_d(1.0, sqrt(v3_dot(a, a)))); }

typedef struct { Vec3 c; double r; Vec3 col; double refl, shin; } Sphere;
typedef struct { Vec3 pos, col; } Light;
typedef struct { double t; Vec3 p, n, col; double refl, shin; int ok; } Hit;

static double pow_int(double base, size_t exp) {
  double acc = 1.0, b = base;
  while (exp > 0) {
    if (exp & 1U) acc *= b;
    b *= b;
    exp >>= 1;
  }
  return acc;
}

static Hit intersect_scene(const Sphere *restrict sp, size_t ns, Vec3 ro, Vec3 rd) {
  Hit best = {INF, {0, 0, 0}, {0, 1, 0}, {0, 0, 0}, 0.0, 16.0, 0};
  if (rd.y < -1.0e-5) {
    double tp = fdiv_d(-1.5 - ro.y, rd.y);
    if (tp > 1.0e-4 && tp < best.t) {
      Vec3 p = v3_add(ro, v3_scale(rd, tp));
      int64_t ix = round_nearest_i64(p.x * 0.6);
      int64_t iz = round_nearest_i64(p.z * 0.6);
      int chk = ((ix + iz) & 1LL) == 0;
      Vec3 col = chk ? (Vec3){0.85, 0.82, 0.78} : (Vec3){0.18, 0.22, 0.28};
      best = (Hit){tp, p, {0.0, 1.0, 0.0}, col, 0.22, 16.0, 1};
    }
  }
  for (size_t i = 0; i < ns; i++) {
    Sphere s = sp[i];
    Vec3 oc = v3_sub(ro, s.c);
    double b = v3_dot(oc, rd);
    double c = v3_dot(oc, oc) - s.r * s.r;
    double disc = b * b - c;
    if (disc > 0.0) {
      double sq = sqrt(disc);
      double t = -b - sq;
      if (t <= 1.0e-4) t = -b + sq;
      if (t > 1.0e-4 && t < best.t) {
        Vec3 p = v3_add(ro, v3_scale(rd, t));
        Vec3 n = v3_scale(v3_sub(p, s.c), fdiv_d(1.0, s.r));
        best = (Hit){t, p, n, s.col, s.refl, s.shin, 1};
      }
    }
  }
  return best;
}

static int in_shadow(const Sphere *restrict sp, size_t ns, Vec3 ro, Vec3 rd, double max_t) {
  for (size_t i = 0; i < ns; i++) {
    Sphere s = sp[i];
    Vec3 oc = v3_sub(ro, s.c);
    double b = v3_dot(oc, rd);
    double c = v3_dot(oc, oc) - s.r * s.r;
    double disc = b * b - c;
    if (disc > 0.0) {
      double sq = sqrt(disc);
      double t0 = -b - sq;
      if (t0 > 1.0e-4 && t0 < max_t) return 1;
      double t1 = -b + sq;
      if (t1 > 1.0e-4 && t1 < max_t) return 1;
    }
  }
  return 0;
}

static Vec3 trace_whitted(const Sphere *restrict sp, size_t ns,
                          const Light *restrict ls, size_t nl,
                          Vec3 ro, Vec3 rd, size_t depth) {
  Hit h = intersect_scene(sp, ns, ro, rd);
  if (!h.ok) {
    double t = fmax_d(0.0, fmin_d(1.0, 0.5 * (rd.y + 1.0)));
    return (Vec3){0.12 + 0.18 * t, 0.18 + 0.30 * t, 0.28 + 0.52 * t};
  }
  Vec3 color = v3_scale(h.col, 0.12);
  Vec3 view = v3_scale(rd, -1.0);
  for (size_t li = 0; li < nl; li++) {
    Light l = ls[li];
    Vec3 to_l = v3_sub(l.pos, h.p);
    double dist = sqrt(v3_dot(to_l, to_l));
    Vec3 ldir = v3_scale(to_l, fdiv_d(1.0, dist));
    if (!in_shadow(sp, ns, v3_add(h.p, v3_scale(h.n, 1.0e-3)), ldir, dist)) {
      double ndl = fmax_d(0.0, v3_dot(h.n, ldir));
      Vec3 hv = v3_norm(v3_add(ldir, view));
      double ndh = fmax_d(0.0, v3_dot(h.n, hv));
      double spec = pow_int(ndh, h.shin > 24.0 ? 32 : 16);
      color = v3_add(color, (Vec3){
          h.col.x * l.col.x * ndl + l.col.x * 0.45 * spec,
          h.col.y * l.col.y * ndl + l.col.y * 0.45 * spec,
          h.col.z * l.col.z * ndl + l.col.z * 0.45 * spec,
      });
    }
  }
  if (depth > 0 && h.refl > 0.01) {
    Vec3 rdir = v3_norm(v3_sub(rd, v3_scale(h.n, 2.0 * v3_dot(rd, h.n))));
    Vec3 rcol = trace_whitted(sp, ns, ls, nl, v3_add(h.p, v3_scale(h.n, 1.0e-3)), rdir, depth - 1);
    color = v3_add(v3_scale(color, 1.0 - h.refl), v3_scale(rcol, h.refl));
  }
  return color;
}

int main(void) {
  uint64_t t0 = clock_ns();
  Sphere spheres[12];
  for (size_t i = 0; i < 12; i++) {
    double fi = (double)i;
    double row = (double)(i / 4);
    double coli = (double)(i % 4);
    double cx = (coli - 1.5) * 1.55 + (row - 1.0) * 0.35;
    double cy = -0.65 + 0.35 * (double)(i % 3);
    double cz = 3.2 + row * 1.65;
    double r = 0.48 + 0.08 * (double)(i % 3);
    double cr = 0.25 + 0.65 * ((double)((i * 5) % 7) / 6.0);
    double cg = 0.25 + 0.65 * ((double)((i * 3 + 2) % 7) / 6.0);
    double cb = 0.25 + 0.65 * ((double)((i * 2 + 4) % 7) / 6.0);
    spheres[i] = (Sphere){{cx, cy + fi * 0.01, cz}, r, {cr, cg, cb}, (i % 2 == 0) ? 0.42 : 0.18, (i % 3 == 0) ? 32.0 : 16.0};
  }
  const Light lights[3] = {
      {{-4.5, 6.0, -1.5}, {0.85, 0.80, 0.72}},
      {{5.0, 4.5, 1.0}, {0.45, 0.55, 0.75}},
      {{0.0, 8.0, 6.0}, {0.35, 0.40, 0.35}},
  };
  const size_t w = 160, h = 160;
  Vec3 cam = {0.0, 1.1, -3.2};
  double inv_w = 1.0 / (double)w, inv_h = 1.0 / (double)h;
  double sr = 0.0, sg = 0.0, sb = 0.0;
  for (size_t py = 0; py < h; py++) {
    double v = 1.0 - ((double)py + 0.5) * inv_h * 2.0;
    for (size_t px = 0; px < w; px++) {
      double u = ((double)px + 0.5) * inv_w * 2.0 - 1.0;
      Vec3 rd = v3_norm((Vec3){u * 0.85, v * 0.85 - 0.16, 1.25});
      Vec3 c = trace_whitted(spheres, 12, lights, 3, cam, rd, 3);
      sr += fmin_d(1.0, c.x);
      sg += fmin_d(1.0, c.y);
      sb += fmin_d(1.0, c.z);
    }
  }
  uint64_t qr = (uint64_t)round_nearest_i64(sr * 100.0);
  uint64_t qg = (uint64_t)round_nearest_i64(sg * 100.0);
  uint64_t qb = (uint64_t)round_nearest_i64(sb * 100.0);
  uint64_t checksum = (qr * 0x9e3779b97f4a7c15ULL) ^ (qg * 0xbf58476d1ce4e5b9ULL) ^ qb;
  uint64_t t1 = clock_ns();
  printf("RESULT b0246_whitted_raytracer checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
