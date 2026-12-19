#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { N_WPS = 256 };
static const double WHEELBASE = 2.7;
static const double MAX_STEER = 0.62;
static const double TWO_PI = 6.283185307179586;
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

static inline double wrap_pi(double a) {
  int64_t k = round_nearest_i64(a / TWO_PI);
  return a - (double)k * TWO_PI;
}

static inline double clamp_steer(double d) {
  return d > MAX_STEER ? MAX_STEER : (d < -MAX_STEER ? -MAX_STEER : d);
}

typedef struct { double x, y, yaw; } PathPt;
typedef struct { double x, y, yaw, v; } CarState;

static inline CarState step_bicycle(CarState c, double delta, double v_cmd, double dt) {
  double d = clamp_steer(delta);
  double nv = c.v + (v_cmd - c.v) * 0.2;
  double tan_d = sin(d) / cos(d);
  return (CarState){c.x + nv * cos(c.yaw) * dt, c.y + nv * sin(c.yaw) * dt,
                    wrap_pi(c.yaw + (nv * tan_d / WHEELBASE) * dt), nv};
}

static void build_racetrack(PathPt *restrict path, double scale) {
  double d_t = TWO_PI / (double)N_WPS;
  for (size_t i = 0; i < N_WPS; i++) {
    double t = (double)(int64_t)i * d_t;
    path[i] = (PathPt){scale * (50.0 * cos(t) + 14.0 * cos(3.0 * t)),
                       scale * (36.0 * sin(t) + 10.0 * sin(2.0 * t)), 0.0};
  }
  for (size_t i = 0; i < N_WPS; i++) {
    size_t nxt = (i + 1) % N_WPS;
    path[i].yaw = atan2(path[nxt].y - path[i].y, path[nxt].x - path[i].x);
  }
}

static inline size_t nearest_wp(const PathPt *restrict path, double x, double y) {
  size_t best_i = 0;
  double best_d2 = 1.0e30;
  for (size_t i = 0; i < N_WPS; i++) {
    double dx = path[i].x - x, dy = path[i].y - y;
    double d2 = dx * dx + dy * dy;
    if (d2 < best_d2) { best_d2 = d2; best_i = i; }
  }
  return best_i;
}

static inline void pure_pursuit_steer(CarState car, const PathPt *restrict path,
                                      double *restrict d_out, double *restrict e_out) {
  size_t idx0 = nearest_wp(path, car.x, car.y);
  double ld = 2.5 + 0.45 * car.v, ld2 = ld * ld;
  size_t target = idx0;
  for (size_t step = 1; step < 40; step++) {
    size_t j = (idx0 + step) % N_WPS;
    double dx = path[j].x - car.x, dy = path[j].y - car.y;
    if (dx * dx + dy * dy >= ld2) { target = j; break; }
  }
  double alpha = wrap_pi(atan2(path[target].y - car.y, path[target].x - car.x) - car.yaw);
  *d_out = clamp_steer(atan((2.0 * WHEELBASE * sin(alpha)) / ld));
  double dx0 = path[idx0].x - car.x, dy0 = path[idx0].y - car.y;
  *e_out = sqrt(dx0 * dx0 + dy0 * dy0);
}

static inline void stanley_steer(CarState car, const PathPt *restrict path,
                                 double *restrict d_out, double *restrict e_out) {
  double fx = car.x + WHEELBASE * cos(car.yaw), fy = car.y + WHEELBASE * sin(car.yaw);
  size_t idx = nearest_wp(path, fx, fy);
  PathPt wp = path[idx];
  double err_x = wp.x - fx, err_y = wp.y - fy;
  double cte = -sin(wp.yaw) * err_x + cos(wp.yaw) * err_y;
  double h_err = wrap_pi(wp.yaw - car.yaw);
  *d_out = clamp_steer(h_err + atan((2.4 * cte) / (car.v + 0.8)));
  *e_out = fabs(cte);
}

static uint64_t run_tracking_bench(size_t laps, size_t steps) {
  PathPt path[N_WPS];
  uint64_t h = FNV_OFFSET;
  const double dt = 0.02;
  for (size_t lp = 0; lp < laps; lp++) {
    build_racetrack(path, 0.85 + (double)(int64_t)lp * 0.12);
    CarState c_pp = {path[0].x + 0.6, path[0].y - 0.5, path[0].yaw + 0.1, 9.0};
    CarState c_st = c_pp;
    double pp_err = 0.0, st_err = 0.0;
    for (size_t s = 0; s < steps; s++) {
      double d_pp = 0.0, e_pp = 0.0, d_st = 0.0, e_st = 0.0;
      pure_pursuit_steer(c_pp, path, &d_pp, &e_pp);
      c_pp = step_bicycle(c_pp, d_pp, 11.5, dt);
      pp_err += e_pp;
      stanley_steer(c_st, path, &d_st, &e_st);
      c_st = step_bicycle(c_st, d_st, 11.5, dt);
      st_err += e_st;
    }
    h = fnv_u64(h, quantize(pp_err, 100.0) ^ quantize(st_err, 100.0));
    h = fnv_u64(h, quantize(c_pp.x + c_st.x, 100.0));
  }
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_tracking_bench(10, 1800);
  uint64_t t1 = clock_ns();
  printf("RESULT b0471_pure_pursuit_stanley checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
