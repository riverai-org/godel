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

typedef struct { double x, y, z; } Vec3;
typedef struct { size_t i0, i1, i2, i3; double rest_vol; } Tet;
typedef struct { size_t a, b; double rest; } Spring;

static inline Vec3 v3_add(Vec3 a, Vec3 b) { return (Vec3){a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Vec3 v3_sub(Vec3 a, Vec3 b) { return (Vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec3 v3_scale(Vec3 a, double s) { return (Vec3){a.x * s, a.y * s, a.z * s}; }
static inline double v3_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 v3_cross(Vec3 a, Vec3 b) {
  return (Vec3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline double v3_len(Vec3 a) { return sqrt(v3_dot(a, a)); }
static inline double tet_vol(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3) {
  return v3_dot(v3_sub(p1, p0), v3_cross(v3_sub(p2, p0), v3_sub(p3, p0))) * 0.16666666666666666;
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t g = 8, n = g * g * g, steps = 180;
  Vec3 *pos = (Vec3 *)malloc(n * sizeof(Vec3));
  Vec3 *prev = (Vec3 *)malloc(n * sizeof(Vec3));
  Vec3 *force = (Vec3 *)malloc(n * sizeof(Vec3));
  const double h = 0.45;
  for (size_t k = 0; k < g; k++)
    for (size_t j = 0; j < g; j++)
      for (size_t i = 0; i < g; i++) {
        size_t idx = (k * g + j) * g + i;
        pos[idx] = (Vec3){(double)i * h, 1.8 + (double)j * h + 0.08 * (double)i, (double)k * h};
        prev[idx] = pos[idx];
      }
  size_t cells = (g - 1) * (g - 1) * (g - 1);
  Tet *tets = (Tet *)malloc(cells * 5 * sizeof(Tet));
  Spring *springs = (Spring *)malloc(cells * 4 * sizeof(Spring));
  size_t nt = 0, ns = 0;
  for (size_t k = 0; k < g - 1; k++)
    for (size_t j = 0; j < g - 1; j++)
      for (size_t i = 0; i < g - 1; i++) {
        size_t v0 = (k * g + j) * g + i, v1 = v0 + 1, v2 = v0 + g, v3 = v0 + g + 1;
        size_t v4 = v0 + g * g, v5 = v4 + 1, v6 = v4 + g, v7 = v4 + g + 1;
        size_t q[5][4] = {{v0,v1,v3,v5},{v0,v3,v2,v6},{v0,v5,v6,v4},{v3,v5,v6,v7},{v0,v3,v6,v5}};
        for (size_t t = 0; t < 5; t++) {
          size_t a=q[t][0], b=q[t][1], c=q[t][2], d=q[t][3];
          tets[nt++] = (Tet){a, b, c, d, tet_vol(pos[a], pos[b], pos[c], pos[d])};
        }
        springs[ns++] = (Spring){v0, v1, v3_len(v3_sub(pos[v1], pos[v0]))};
        springs[ns++] = (Spring){v0, v2, v3_len(v3_sub(pos[v2], pos[v0]))};
        springs[ns++] = (Spring){v0, v4, v3_len(v3_sub(pos[v4], pos[v0]))};
        springs[ns++] = (Spring){v0, v7, v3_len(v3_sub(pos[v7], pos[v0]))};
      }
  const double dt = 0.004, dt2 = dt * dt, ks = 420.0, kv = 180.0;
  for (size_t st = 0; st < steps; st++) {
    for (size_t i = 0; i < n; i++) force[i] = (Vec3){0.0, -9.81, 0.0};
    for (size_t si = 0; si < ns; si++) {
      Spring s = springs[si];
      Vec3 d = v3_sub(pos[s.b], pos[s.a]);
      double l = v3_len(d);
      if (l > 1.0e-8) {
        Vec3 f = v3_scale(d, ks * (l - s.rest) / l);
        force[s.a] = v3_add(force[s.a], f);
        force[s.b] = v3_sub(force[s.b], f);
      }
    }
    for (size_t ti = 0; ti < nt; ti++) {
      Tet t = tets[ti];
      Vec3 p0 = pos[t.i0], p1 = pos[t.i1], p2 = pos[t.i2], p3 = pos[t.i3];
      double dv = t.rest_vol - tet_vol(p0, p1, p2, p3);
      Vec3 g1 = v3_scale(v3_cross(v3_sub(p2, p0), v3_sub(p3, p0)), kv * dv);
      Vec3 g2 = v3_scale(v3_cross(v3_sub(p3, p0), v3_sub(p1, p0)), kv * dv);
      Vec3 g3 = v3_scale(v3_cross(v3_sub(p1, p0), v3_sub(p2, p0)), kv * dv);
      Vec3 g0 = v3_scale(v3_add(v3_add(g1, g2), g3), -1.0);
      force[t.i0] = v3_add(force[t.i0], g0); force[t.i1] = v3_add(force[t.i1], g1);
      force[t.i2] = v3_add(force[t.i2], g2); force[t.i3] = v3_add(force[t.i3], g3);
    }
    for (size_t i = 0; i < n; i++) {
      Vec3 cur = pos[i];
      Vec3 v = v3_scale(v3_sub(cur, prev[i]), 0.996);
      Vec3 nxt = v3_add(v3_add(cur, v), v3_scale(force[i], dt2));
      if (nxt.y < 0.0) nxt.y = 0.0;
      prev[i] = cur; pos[i] = nxt;
    }
  }
  double ysum = 0.0, vsum = 0.0;
  for (size_t i = 0; i < n; i++) ysum += pos[i].x * 0.25 + pos[i].y + pos[i].z * 0.25;
  for (size_t ti = 0; ti < nt; ti++) vsum += tet_vol(pos[tets[ti].i0], pos[tets[ti].i1], pos[tets[ti].i2], pos[tets[ti].i3]);
  uint64_t qy = (uint64_t)round_nearest_i64(ysum * 100.0);
  uint64_t qv = (uint64_t)round_nearest_i64(vsum * 1000.0);
  uint64_t checksum = (qy * 0x9e3779b97f4a7c15ULL) ^ qv;
  uint64_t t1 = clock_ns();
  printf("RESULT b0261_verlet_softbody_tet checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(pos); free(prev); free(force); free(tets); free(springs);
  return 0;
}
