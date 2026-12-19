#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 20 (`b0487_taylor_jet_ode12`): Order-12 automatic
   Taylor-series jet propagation (`+, -, *, /, sqrt`) solving coupled nonlinear
   Lorenz and Van der Pol ODEs via exact high-order Taylor time-stepping. */

#pragma STDC FP_CONTRACT OFF

enum { ORDER = 12, LEN = 13, STEPS = 12000 };

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline int64_t quantize_1e6(double x) {
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double mr;
  memcpy(&mr, &MAGIC_BITS, sizeof(mr));
  double sh = x * 1000000.0 + mr;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  return (int64_t)(bits - MAGIC_BITS);
}

typedef struct {
  double c[LEN];
} Jet12;

static inline Jet12 jet_const(double v) {
  Jet12 j;
  memset(&j, 0, sizeof(j));
  j.c[0] = v;
  return j;
}

static inline double mul_coeff(const Jet12 *restrict a, const Jet12 *restrict b, size_t k) {
  double s = 0.0;
  for (size_t i = 0; i <= k; i++) s += a->c[i] * b->c[k - i];
  return s;
}

static Jet12 jet_div(const Jet12 *restrict a, const Jet12 *restrict b) {
  Jet12 q;
  double inv0 = 1.0 / b->c[0];
  for (size_t k = 0; k < LEN; k++) {
    double s = a->c[k];
    for (size_t i = 0; i < k; i++) s -= q.c[i] * b->c[k - i];
    q.c[k] = s * inv0;
  }
  return q;
}

static Jet12 jet_sqrt(const Jet12 *restrict a) {
  Jet12 r;
  r.c[0] = sqrt(a->c[0]);
  double inv2 = 0.5 / r.c[0];
  for (size_t k = 1; k < LEN; k++) {
    double s = a->c[k];
    for (size_t i = 1; i < k; i++) s -= r.c[i] * r.c[k - i];
    r.c[k] = s * inv2;
  }
  return r;
}

static inline double jet_eval(const Jet12 *restrict j, double h) {
  double acc = j->c[ORDER];
  for (size_t k = ORDER; k > 0;) {
    k--;
    acc = acc * h + j->c[k];
  }
  return acc;
}

static void integrate_lorenz(size_t steps, double dt, double *ox, double *oy, double *oz) {
  const double sigma = 10.0, rho = 28.0, beta = 8.0 / 3.0;
  size_t n_traj = steps / 60;
  double sum_x = 0.0, sum_y = 0.0, sum_z = 0.0;
  for (size_t tr = 0; tr < n_traj; tr++) {
    double off = (double)tr * 0.01;
    double x = 1.0 + off, y = 1.0 - off * 0.5, z = 1.0 + off * 0.25;
    for (size_t s = 0; s < 60; s++) {
      Jet12 jx = jet_const(x), jy = jet_const(y), jz = jet_const(z);
      for (size_t k = 0; k < ORDER; k++) {
        double inv_k1 = 1.0 / (double)(k + 1);
        double dx = sigma * (jy.c[k] - jx.c[k]);
        double dy = jx.c[k] * rho - mul_coeff(&jx, &jz, k) - jy.c[k];
        double dz = mul_coeff(&jx, &jy, k) - beta * jz.c[k];
        jx.c[k + 1] = dx * inv_k1;
        jy.c[k + 1] = dy * inv_k1;
        jz.c[k + 1] = dz * inv_k1;
      }
      x = jet_eval(&jx, dt);
      y = jet_eval(&jy, dt);
      z = jet_eval(&jz, dt);
    }
    sum_x += x;
    sum_y += y;
    sum_z += z;
  }
  *ox = sum_x;
  *oy = sum_y;
  *oz = sum_z;
}

static void integrate_vdp(size_t steps, double dt, double *ox, double *ov, double *oe) {
  const double mu = 1.5;
  double x = 0.5, v = 0.0, energy_acc = 0.0;
  for (size_t step = 0; step < steps; step++) {
    Jet12 jx = jet_const(x), jv = jet_const(v), jx2 = jet_const(x * x);
    for (size_t k = 0; k < ORDER; k++) {
      double inv_k1 = 1.0 / (double)(k + 1);
      double dx = jv.c[k];
      double x2v = mul_coeff(&jx2, &jv, k);
      double dv = mu * (jv.c[k] - x2v) - jx.c[k];
      jx.c[k + 1] = dx * inv_k1;
      jv.c[k + 1] = dv * inv_k1;
      jx2.c[k + 1] = mul_coeff(&jx, &jx, k + 1);
    }
    if ((step & 255) == 0) {
      Jet12 denom = jet_const(2.0);
      for (size_t k = 0; k < LEN; k++) denom.c[k] += jx2.c[k];
      Jet12 q = jet_div(&jv, &denom);
      Jet12 sq = jet_sqrt(&denom);
      energy_acc += jet_eval(&q, dt) + jet_eval(&sq, dt) * 0.01;
    }
    x = jet_eval(&jx, dt);
    v = jet_eval(&jv, dt);
  }
  *ox = x;
  *ov = v;
  *oe = energy_acc;
}

int main(void) {
  uint64_t t0 = clock_ns();
  double lx, ly, lz, vx, vv, ve;
  integrate_lorenz(STEPS, 0.004, &lx, &ly, &lz);
  integrate_vdp(STEPS, 0.005, &vx, &vv, &ve);
  double vals[6] = {lx, ly, lz, vx, vv, ve};
  uint64_t checksum = FNV_OFFSET;
  for (int i = 0; i < 6; i++) checksum = fnv_mix(checksum, (uint64_t)quantize_1e6(vals[i]));

  uint64_t t1 = clock_ns();
  printf("RESULT b0487_taylor_jet_ode12 checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
