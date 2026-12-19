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
static inline double dmin(double a, double b) { return a < b ? a : b; }
static inline double dmax(double a, double b) { return a > b ? a : b; }

typedef struct { double x, y, r; } Obst;
typedef struct { double x, y, th, v, w; } Robot;

static inline void apf_force(double x, double y, double gx, double gy, const Obst *restrict obs,
                             size_t n_obs, double *restrict fx_out, double *restrict fy_out) {
  double dx = gx - x, dy = gy - y, gd = sqrt(dx * dx + dy * dy);
  double fx = gd > 1.0e-6 ? (dx / gd) * 1.8 : 0.0;
  double fy = gd > 1.0e-6 ? (dy / gd) * 1.8 : 0.0;
  const double rho0 = 3.2;
  for (size_t i = 0; i < n_obs; i++) {
    double ox = x - obs[i].x, oy = y - obs[i].y;
    double d = sqrt(ox * ox + oy * oy) - obs[i].r;
    if (d > 0.05 && d < rho0) {
      double rep = 1.4 * (1.0 / d - 1.0 / rho0) / (d * d);
      double inv = 1.0 / (d + obs[i].r);
      fx += rep * ox * inv;
      fy += rep * oy * inv;
    }
  }
  *fx_out = fx;
  *fy_out = fy;
}

static double score_rollout(Robot r0, double v, double w, double gx, double gy,
                            const Obst *restrict obs, size_t n_obs, double dt, size_t horizon) {
  double x = r0.x, y = r0.y, th = r0.th, min_clr = 10.0;
  for (size_t s = 0; s < horizon; s++) {
    th += w * dt;
    x += v * cos(th) * dt;
    y += v * sin(th) * dt;
    for (size_t i = 0; i < n_obs; i++) {
      double dx = x - obs[i].x, dy = y - obs[i].y;
      double clr = sqrt(dx * dx + dy * dy) - obs[i].r - 0.35;
      if (clr < min_clr) min_clr = clr;
    }
    if (min_clr <= 0.0) return -1.0e9;
  }
  double fx = 0.0, fy = 0.0;
  apf_force(x, y, gx, gy, obs, n_obs, &fx, &fy);
  double dth = atan2(fy, fx) - th;
  if (dth > 3.141592653589793) dth -= 6.283185307179586;
  else if (dth < -3.141592653589793) dth += 6.283185307179586;
  double heading_score = 3.141592653589793 - fabs(dth);
  double clr_score = dmin(min_clr, 3.0);
  double goal_dist = sqrt((gx - x) * (gx - x) + (gy - y) * (gy - y));
  return 1.6 * heading_score + 1.2 * clr_score + 0.9 * v - 0.25 * goal_dist;
}

static Robot dwa_step(Robot r, double gx, double gy, const Obst *restrict obs, size_t n_obs,
                      double dt) {
  double v_lo = dmax(0.0, r.v - 1.5 * dt), v_hi = dmin(2.2, r.v + 1.5 * dt);
  double w_lo = dmax(-1.6, r.w - 2.8 * dt), w_hi = dmin(1.6, r.w + 2.8 * dt);
  double best_sc = -1.0e12, best_v = v_lo, best_w = 0.0;
  for (size_t iv = 0; iv < 5; iv++) {
    double v = v_lo + (v_hi - v_lo) * (double)(int64_t)iv * 0.25;
    for (size_t iw = 0; iw < 9; iw++) {
      double w = w_lo + (w_hi - w_lo) * (double)(int64_t)iw * 0.125;
      double sc = score_rollout(r, v, w, gx, gy, obs, n_obs, dt, 10);
      if (sc > best_sc) { best_sc = sc; best_v = v; best_w = w; }
    }
  }
  double nth = r.th + best_w * dt;
  return (Robot){r.x + best_v * cos(nth) * dt, r.y + best_v * sin(nth) * dt, nth, best_v, best_w};
}

static uint64_t run_dwa_bench(size_t episodes, size_t steps) {
  Obst obs[14];
  uint64_t h = FNV_OFFSET;
  for (size_t ep = 0; ep < episodes; ep++) {
    double fep = (double)(int64_t)ep;
    for (size_t i = 0; i < 14; i++) {
      double fi = (double)(int64_t)i;
      obs[i] = (Obst){4.5 + (double)(int64_t)(i % 5) * 4.2 + 0.6 * sin(fep + fi),
                      3.5 + (double)(int64_t)(i / 5) * 6.5 + 0.8 * cos(fep * 0.7 + fi),
                      0.9 + 0.25 * sin(fi * 1.3)};
    }
    Robot r = {1.0, 2.0 + 0.5 * sin(fep), 0.3, 0.4, 0.0};
    double gx = 24.0, gy = 20.0 + 1.2 * cos(fep);
    for (size_t s = 0; s < steps; s++) {
      if ((gx - r.x) * (gx - r.x) + (gy - r.y) * (gy - r.y) < 0.8) break;
      r = dwa_step(r, gx, gy, obs, 14, 0.1);
    }
    h = fnv_u64(h, quantize(r.x, 100.0) ^ quantize(r.y, 100.0));
    h = fnv_u64(h, quantize(r.v, 1000.0));
  }
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_dwa_bench(8, 140);
  uint64_t t1 = clock_ns();
  printf("RESULT b0470_apf_dwa_local_planner checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
