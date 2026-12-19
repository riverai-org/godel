#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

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
static inline double fclamp(double x, double lo, double hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

typedef struct {
  double kp, ki, kd, kb, tau_d, u_max;
  double integ, d_filt, prev_meas;
} Pid;

static inline double pid_step(Pid *restrict p, double sp, double meas, double dt) {
  double err = sp - meas;
  double alpha = dt / (p->tau_d + dt);
  double raw_d = -(meas - p->prev_meas) / dt;
  double nd = p->d_filt + alpha * (raw_d - p->d_filt);
  double u_unsat = p->kp * err + p->integ + p->kd * nd;
  double u = fclamp(u_unsat, -p->u_max, p->u_max);
  p->integ += (p->ki * err + p->kb * (u - u_unsat)) * dt;
  p->d_filt = nd;
  p->prev_meas = meas;
  return u;
}

static uint64_t run_servo_bench(size_t axes, size_t steps) {
  const double dt = 0.0005, r_ohm = 1.2, l_hen = 0.004, k_t = 0.18, k_e = 0.18, j_mom = 0.0025,
               b_visc = 0.004;
  uint64_t h = FNV_OFFSET;
  for (size_t ax = 0; ax < axes; ax++) {
    double fax = (double)(int64_t)ax;
    Pid pos_pid = {18.0 + 0.3 * fax, 2.5, 0.35, 4.0, 0.015, 25.0, 0.0, 0.0, 0.0};
    Pid vel_pid = {1.6, 18.0, 0.008, 12.0, 0.006, 14.0, 0.0, 0.0, 0.0};
    Pid cur_pid = {8.5, 160.0, 0.0, 40.0, 0.002, 48.0, 0.0, 0.0, 0.0};
    double theta = 0.0, omega = 0.0, curr = 0.0;
    double iae = 0.0, energy = 0.0;
    for (size_t k = 0; k < steps; k++) {
      double t = (double)(int64_t)k * dt;
      double sp = 1.8 * sin(1.4 * t + 0.3 * fax) + 0.6 * cos(3.7 * t);
      double load_tq = 0.25 * sin(2.5 * t + fax) + 0.08 * sin(11.0 * t);
      double vel_sp = pid_step(&pos_pid, sp, theta, dt);
      double cur_sp = pid_step(&vel_pid, vel_sp, omega, dt);
      double volt = pid_step(&cur_pid, cur_sp, curr, dt);
      double di1 = (volt - r_ohm * curr - k_e * omega) / l_hen;
      double dw1 = (k_t * curr - b_visc * omega - load_tq) / j_mom;
      double c_mid = curr + 0.5 * dt * di1;
      double w_mid = omega + 0.5 * dt * dw1;
      double di2 = (volt - r_ohm * c_mid - k_e * w_mid) / l_hen;
      double dw2 = (k_t * c_mid - b_visc * w_mid - load_tq) / j_mom;
      theta += w_mid * dt;
      omega += dw2 * dt;
      curr += di2 * dt;
      iae += fabs(sp - theta) * dt;
      energy += fabs(volt * curr) * dt;
    }
    h = fnv_u64(h, quantize(theta, 10000.0) ^ quantize(iae, 10000.0));
    h = fnv_u64(h, quantize(energy, 1000.0));
  }
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_servo_bench(24, 18000);
  uint64_t t1 = clock_ns();
  printf("RESULT b0472_pid_cascade_servo checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
