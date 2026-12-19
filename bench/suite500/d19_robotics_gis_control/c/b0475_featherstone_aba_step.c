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

typedef struct { double w, x, y; } Sp3;
typedef struct { double m00, m01, m02, m10, m11, m12, m20, m21, m22; } Mat3;
typedef struct { double mass, len, com, izz_joint; } Link;

static inline Sp3 m3_mul(Mat3 m, Sp3 v) {
  return (Sp3){m.m00 * v.w + m.m01 * v.x + m.m02 * v.y,
               m.m10 * v.w + m.m11 * v.x + m.m12 * v.y,
               m.m20 * v.w + m.m21 * v.x + m.m22 * v.y};
}
static inline Sp3 xform_motion(Sp3 v, double len, double ct, double st) {
  double vx_t = v.x, vy_t = v.y + v.w * len;
  return (Sp3){v.w, ct * vx_t + st * vy_t, -st * vx_t + ct * vy_t};
}
static inline Sp3 xform_force_t(Sp3 f, double len, double ct, double st) {
  double fx = ct * f.x - st * f.y, fy = st * f.x + ct * f.y;
  return (Sp3){f.w + len * fy, fx, fy};
}
static inline Sp3 cross_m(Sp3 v, Sp3 m) {
  return (Sp3){0.0, v.w * m.y - m.w * v.y, m.w * v.x - v.w * m.x};
}
static inline Sp3 cross_f(Sp3 v, Sp3 f) {
  return (Sp3){v.x * f.y - v.y * f.x, -v.w * f.y, v.w * f.x};
}

static void featherstone_aba(const Link *restrict links, const double *restrict q,
                             const double *restrict qd, const double *restrict tau,
                             double *restrict qdd) {
  Sp3 v[DOF], c_bias[DOF], pa[DOF], u_vec[DOF];
  Mat3 ia[DOF];
  double d_inv[DOF], u_res[DOF], cts[DOF], sts[DOF];
  for (size_t i = 0; i < DOF; i++) {
    double ct = cos(q[i]), st = sin(q[i]);
    cts[i] = ct; sts[i] = st;
    Link lk = links[i];
    Sp3 vj = {qd[i], 0.0, 0.0};
    if (i == 0) {
      v[0] = vj; c_bias[0] = (Sp3){0, 0, 0};
    } else {
      Sp3 vp = xform_motion(v[i - 1], links[i - 1].len, ct, st);
      v[i] = (Sp3){vp.w + vj.w, vp.x, vp.y};
      c_bias[i] = cross_m(v[i], vj);
    }
    double mc = lk.mass * lk.com;
    Mat3 ii = {lk.izz_joint, 0.0, mc, 0.0, lk.mass, 0.0, mc, 0.0, lk.mass};
    ia[i] = ii;
    pa[i] = cross_f(v[i], m3_mul(ii, v[i]));
  }
  for (size_t step = 0; step < DOF; step++) {
    size_t i = DOF - 1 - step;
    Mat3 ii = ia[i];
    Sp3 ui = {ii.m00, ii.m10, ii.m20};
    double di_inv = 1.0 / (ii.m00 > 1.0e-9 ? ii.m00 : 1.0e-9);
    double ui_res = tau[i] - pa[i].w;
    u_vec[i] = ui; d_inv[i] = di_inv; u_res[i] = ui_res;
    if (i > 0) {
      double ct = cts[i], st = sts[i], plen = links[i - 1].len;
      Mat3 ia_r = {ii.m00 - ui.w * ui.w * di_inv, ii.m01 - ui.w * ui.x * di_inv,
                   ii.m02 - ui.w * ui.y * di_inv, ii.m10 - ui.x * ui.w * di_inv,
                   ii.m11 - ui.x * ui.x * di_inv, ii.m12 - ui.x * ui.y * di_inv,
                   ii.m20 - ui.y * ui.w * di_inv, ii.m21 - ui.y * ui.x * di_inv,
                   ii.m22 - ui.y * ui.y * di_inv};
      Sp3 p_t = m3_mul(ia_r, c_bias[i]);
      Sp3 p_a = {pa[i].w + p_t.w + ui.w * di_inv * ui_res,
                 pa[i].x + p_t.x + ui.x * di_inv * ui_res,
                 pa[i].y + p_t.y + ui.y * di_inv * ui_res};
      Sp3 p_par = xform_force_t(p_a, plen, ct, st);
      pa[i - 1].w += p_par.w; pa[i - 1].x += p_par.x; pa[i - 1].y += p_par.y;
      Sp3 c0 = xform_force_t(m3_mul(ia_r, xform_motion((Sp3){1, 0, 0}, plen, ct, st)), plen, ct, st);
      Sp3 c1 = xform_force_t(m3_mul(ia_r, xform_motion((Sp3){0, 1, 0}, plen, ct, st)), plen, ct, st);
      Sp3 c2 = xform_force_t(m3_mul(ia_r, xform_motion((Sp3){0, 0, 1}, plen, ct, st)), plen, ct, st);
      ia[i - 1].m00 += c0.w; ia[i - 1].m01 += c1.w; ia[i - 1].m02 += c2.w;
      ia[i - 1].m10 += c0.x; ia[i - 1].m11 += c1.x; ia[i - 1].m12 += c2.x;
      ia[i - 1].m20 += c0.y; ia[i - 1].m21 += c1.y; ia[i - 1].m22 += c2.y;
    }
  }
  Sp3 a_parent = {0.0, 0.0, 9.81};
  for (size_t i = 0; i < DOF; i++) {
    Sp3 ap_i = xform_motion(a_parent, i == 0 ? 0.0 : links[i - 1].len, cts[i], sts[i]);
    Sp3 a_prime = {ap_i.w + c_bias[i].w, ap_i.x + c_bias[i].x, ap_i.y + c_bias[i].y};
    Sp3 ui = u_vec[i];
    double qi_dd = d_inv[i] * (u_res[i] - (ui.w * a_prime.w + ui.x * a_prime.x + ui.y * a_prime.y));
    qdd[i] = qi_dd;
    a_parent = (Sp3){a_prime.w + qi_dd, a_prime.x, a_prime.y};
  }
}

static uint64_t run_aba_bench(size_t steps) {
  const Link links[DOF] = {{2.5, 0.45, 0.225, 0.17}, {2.0, 0.40, 0.20, 0.11},
                           {1.6, 0.35, 0.175, 0.068}, {1.2, 0.30, 0.15, 0.038},
                           {0.9, 0.25, 0.125, 0.020}, {0.6, 0.20, 0.10, 0.009}};
  double q[DOF] = {0.4, -0.3, 0.5, -0.4, 0.3, -0.2};
  double qd[DOF] = {0}, tau[DOF], qdd[DOF];
  const double dt = 0.001;
  uint64_t h = FNV_OFFSET;
  for (size_t k = 0; k < steps; k++) {
    double t = (double)(int64_t)k * dt;
    for (size_t i = 0; i < DOF; i++) tau[i] = 2.0 * sin(1.5 * t + (double)(int64_t)i) - 0.8 * qd[i];
    featherstone_aba(links, q, qd, tau, qdd);
    for (size_t i = 0; i < DOF; i++) { qd[i] += qdd[i] * dt; q[i] += qd[i] * dt; }
    if ((k & 255U) == 255U)
      h = fnv_u64(h, quantize(q[0] + q[2] + q[4], 1000.0) ^ quantize(qd[1] + qd[3] + qd[5], 1000.0));
  }
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_aba_bench(42000);
  uint64_t t1 = clock_ns();
  printf("RESULT b0475_featherstone_aba_step checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
