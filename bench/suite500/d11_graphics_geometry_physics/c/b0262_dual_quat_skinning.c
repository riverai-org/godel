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

static inline double rand_u01(uint64_t rng) {
  return (double)((rng >> 11) & 65535ULL) * 0.0000152587890625;
}
static inline double fdiv_d(double a, double b) { return b != 0.0 ? a / b : 0.0; }

typedef struct { double x, y, z; } Vec3;
typedef struct { double w, x, y, z; } Quat;
typedef struct { Quat r, d; } DualQuat;
typedef struct { Vec3 p, n; size_t b0, b1, b2, b3; double w0, w1, w2, w3; } SkinnedVert;

static inline double q_dot(Quat a, Quat b) { return a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 q_rot(Quat q, Vec3 v) {
  double tx = 2.0 * (q.y * v.z - q.z * v.y);
  double ty = 2.0 * (q.z * v.x - q.x * v.z);
  double tz = 2.0 * (q.x * v.y - q.y * v.x);
  return (Vec3){v.x + q.w * tx + (q.y * tz - q.z * ty),
                v.y + q.w * ty + (q.z * tx - q.x * tz),
                v.z + q.w * tz + (q.x * ty - q.y * tx)};
}

static DualQuat dq_from_rt(Vec3 axis, double angle, Vec3 t) {
  double half = angle * 0.5, s = sin(half);
  double inv = fdiv_d(1.0, sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z));
  Quat r = {cos(half), axis.x * inv * s, axis.y * inv * s, axis.z * inv * s};
  Quat d = {
      -0.5 * (t.x * r.x + t.y * r.y + t.z * r.z),
      0.5 * (t.x * r.w + t.y * r.z - t.z * r.y),
      0.5 * (-t.x * r.z + t.y * r.w + t.z * r.x),
      0.5 * (t.x * r.y - t.y * r.x + t.z * r.w),
  };
  return (DualQuat){r, d};
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t n_verts = 65536, n_bones = 32;
  SkinnedVert *verts = (SkinnedVert *)malloc(n_verts * sizeof(SkinnedVert));
  DualQuat bones[32];
  uint64_t rng = 0xb0532d95ULL;
  for (size_t i = 0; i < n_verts; i++) {
    rng = splitmix64(rng); double px = (rand_u01(rng) - 0.5) * 4.0;
    rng = splitmix64(rng); double py = rand_u01(rng) * 6.0;
    rng = splitmix64(rng); double pz = (rand_u01(rng) - 0.5) * 4.0;
    double nl = sqrt(px * px + py * py + pz * pz + 1.0e-6);
    size_t b0 = i % n_bones;
    rng = splitmix64(rng); double a = rand_u01(rng) + 0.1;
    rng = splitmix64(rng); double b = rand_u01(rng) + 0.1;
    rng = splitmix64(rng); double c = rand_u01(rng) + 0.1;
    rng = splitmix64(rng); double d = rand_u01(rng) + 0.1;
    double inv = 1.0 / (a + b + c + d);
    verts[i] = (SkinnedVert){{px, py, pz}, {px / nl, py / nl, pz / nl},
                             b0, (b0 + 1) % n_bones, (b0 + 2) % n_bones, (b0 + 3) % n_bones,
                             a * inv, b * inv, c * inv, d * inv};
  }
  double tot_p = 0.0, tot_n = 0.0;
  for (size_t frame = 0; frame < 8; frame++) {
    double tf = (double)frame * 0.35;
    for (size_t b = 0; b < n_bones; b++) {
      double fb = (double)b;
      bones[b] = dq_from_rt((Vec3){0.3 + sin(fb), 1.0, 0.4 * cos(fb)},
                            0.45 * sin(tf + fb * 0.25),
                            (Vec3){0.2 * sin(tf + fb), 0.1 * fb, 0.2 * cos(tf - fb)});
    }
    for (size_t i = 0; i < n_verts; i++) {
      SkinnedVert v = verts[i];
      DualQuat dq0 = bones[v.b0], dq1 = bones[v.b1], dq2 = bones[v.b2], dq3 = bones[v.b3];
      double s1 = q_dot(dq0.r, dq1.r) < 0.0 ? -v.w1 : v.w1;
      double s2 = q_dot(dq0.r, dq2.r) < 0.0 ? -v.w2 : v.w2;
      double s3 = q_dot(dq0.r, dq3.r) < 0.0 ? -v.w3 : v.w3;
      Quat br = {dq0.r.w*v.w0 + dq1.r.w*s1 + dq2.r.w*s2 + dq3.r.w*s3,
                 dq0.r.x*v.w0 + dq1.r.x*s1 + dq2.r.x*s2 + dq3.r.x*s3,
                 dq0.r.y*v.w0 + dq1.r.y*s1 + dq2.r.y*s2 + dq3.r.y*s3,
                 dq0.r.z*v.w0 + dq1.r.z*s1 + dq2.r.z*s2 + dq3.r.z*s3};
      Quat bd = {dq0.d.w*v.w0 + dq1.d.w*s1 + dq2.d.w*s2 + dq3.d.w*s3,
                 dq0.d.x*v.w0 + dq1.d.x*s1 + dq2.d.x*s2 + dq3.d.x*s3,
                 dq0.d.y*v.w0 + dq1.d.y*s1 + dq2.d.y*s2 + dq3.d.y*s3,
                 dq0.d.z*v.w0 + dq1.d.z*s1 + dq2.d.z*s2 + dq3.d.z*s3};
      double inv = fdiv_d(1.0, sqrt(q_dot(br, br)));
      Quat ur = {br.w * inv, br.x * inv, br.y * inv, br.z * inv};
      Quat ud = {bd.w * inv, bd.x * inv, bd.y * inv, bd.z * inv};
      Vec3 tn = q_rot(ur, v.n), rp = q_rot(ur, v.p);
      double tx = 2.0 * (-ud.w * ur.x + ud.x * ur.w - ud.y * ur.z + ud.z * ur.y);
      double ty = 2.0 * (-ud.w * ur.y + ud.x * ur.z + ud.y * ur.w - ud.z * ur.x);
      double tz = 2.0 * (-ud.w * ur.z - ud.x * ur.y + ud.y * ur.x + ud.z * ur.w);
      tot_p += (rp.x + tx) + (rp.y + ty) + (rp.z + tz);
      tot_n += tn.x * tn.x + tn.y * tn.y + tn.z * tn.z;
    }
  }
  uint64_t qp = (uint64_t)round_nearest_i64(tot_p * 10.0);
  uint64_t qn = (uint64_t)round_nearest_i64(tot_n * 10.0);
  uint64_t checksum = (qp * 0x9e3779b97f4a7c15ULL) ^ qn;
  uint64_t t1 = clock_ns();
  printf("RESULT b0262_dual_quat_skinning checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(verts);
  return 0;
}
