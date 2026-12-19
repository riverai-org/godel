#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { DOF = 6 };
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

typedef struct { double x, y, z; } Vec3;
typedef struct { double mass, len, com_x, ixx, iyy, izz; } BodyParam;

static inline Vec3 v_add(Vec3 a, Vec3 b) { return (Vec3){a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Vec3 v_scale(Vec3 a, double s) { return (Vec3){a.x * s, a.y * s, a.z * s}; }
static inline Vec3 v_cross(Vec3 a, Vec3 b) {
  return (Vec3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline Vec3 rot_z_t(Vec3 v, double ct, double st) {
  return (Vec3){ct * v.x + st * v.y, -st * v.x + ct * v.y, v.z};
}
static inline Vec3 rot_z(Vec3 v, double ct, double st) {
  return (Vec3){ct * v.x - st * v.y, st * v.x + ct * v.y, v.z};
}

static void rnea_inverse_dynamics(const BodyParam *restrict bodies, const double *restrict q,
                                  const double *restrict qd, const double *restrict qdd,
                                  double *restrict tau) {
  Vec3 f_in[DOF], n_in[DOF];
  double cts[DOF], sts[DOF];
  Vec3 w_prev = {0, 0, 0}, wd_prev = {0, 0, 0}, a_prev = {0.0, 9.81, 0.0};
  for (size_t i = 0; i < DOF; i++) {
    double ct = cos(q[i]), st = sin(q[i]);
    cts[i] = ct; sts[i] = st;
    Vec3 p_prev = i == 0 ? (Vec3){0, 0, 0} : (Vec3){bodies[i - 1].len, 0.0, 0.0};
    Vec3 w_rot = rot_z_t(w_prev, ct, st);
    Vec3 wi = v_add(w_rot, (Vec3){0.0, 0.0, qd[i]});
    Vec3 wdi = v_add(v_add(rot_z_t(wd_prev, ct, st), v_cross(w_rot, (Vec3){0.0, 0.0, qd[i]})),
                     (Vec3){0.0, 0.0, qdd[i]});
    Vec3 a_lin_p = v_add(v_add(a_prev, v_cross(wd_prev, p_prev)),
                         v_cross(w_prev, v_cross(w_prev, p_prev)));
    Vec3 ai = rot_z_t(a_lin_p, ct, st);
    BodyParam b = bodies[i];
    Vec3 pc = {b.com_x, 0.0, 0.0};
    Vec3 ac = v_add(v_add(ai, v_cross(wdi, pc)), v_cross(wi, v_cross(wi, pc)));
    f_in[i] = v_scale(ac, b.mass);
    Vec3 iw = {b.ixx * wi.x, b.iyy * wi.y, b.izz * wi.z};
    Vec3 iwd = {b.ixx * wdi.x, b.iyy * wdi.y, b.izz * wdi.z};
    n_in[i] = v_add(iwd, v_cross(wi, iw));
    w_prev = wi; wd_prev = wdi; a_prev = ai;
  }
  Vec3 f_next = {0, 0, 0}, n_next = {0, 0, 0};
  for (size_t step = 0; step < DOF; step++) {
    size_t i = DOF - 1 - step;
    BodyParam b = bodies[i];
    Vec3 pc = {b.com_x, 0.0, 0.0};
    Vec3 fi = f_in[i];
    Vec3 ni = v_add(n_in[i], v_cross(pc, f_in[i]));
    if (i + 1 < DOF) {
      Vec3 f_rot = rot_z(f_next, cts[i + 1], sts[i + 1]);
      Vec3 n_rot = rot_z(n_next, cts[i + 1], sts[i + 1]);
      fi = v_add(fi, f_rot);
      ni = v_add(v_add(ni, n_rot), v_cross((Vec3){b.len, 0.0, 0.0}, f_rot));
    }
    tau[i] = ni.z;
    f_next = fi; n_next = ni;
  }
}

static uint64_t run_rnea_bench(size_t evals) {
  const BodyParam bodies[DOF] = {
      {3.2, 0.45, 0.22, 0.02, 0.06, 0.06},  {2.6, 0.40, 0.20, 0.018, 0.045, 0.045},
      {2.0, 0.35, 0.17, 0.012, 0.032, 0.032}, {1.4, 0.28, 0.14, 0.008, 0.020, 0.020},
      {1.0, 0.22, 0.11, 0.005, 0.012, 0.012}, {0.7, 0.16, 0.08, 0.003, 0.007, 0.007},
  };
  double q[DOF], qd[DOF], qdd[DOF], tau[DOF], acc[DOF] = {0};
  for (size_t k = 0; k < evals; k++) {
    double t = (double)(int64_t)k * 0.003;
    for (size_t i = 0; i < DOF; i++) {
      double fi = (double)(int64_t)(i + 1);
      q[i] = 0.8 * sin(t * (0.5 + 0.2 * fi) + fi);
      qd[i] = 1.2 * cos(t * (0.7 + 0.15 * fi) - fi);
      qdd[i] = -0.9 * sin(t * (0.9 + 0.1 * fi));
    }
    rnea_inverse_dynamics(bodies, q, qd, qdd, tau);
    for (size_t i = 0; i < DOF; i++) acc[i] += tau[i];
  }
  uint64_t h = FNV_OFFSET;
  for (size_t i = 0; i < DOF; i++) h = fnv_u64(h, quantize(acc[i], 10.0));
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_rnea_bench(60000);
  uint64_t t1 = clock_ns();
  printf("RESULT b0474_rnea_inverse_dynamics checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
