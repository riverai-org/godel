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

typedef struct {
  double x, y, z;
} Vec3;

typedef struct {
  double qw, qx, qy, qz;
  double bx, by, bz;
} MahonyState;

static inline Vec3 v3_unit(Vec3 v) {
  double n = sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
  if (n > 1.0e-12) {
    double inv = 1.0 / n;
    return (Vec3){v.x * inv, v.y * inv, v.z * inv};
  }
  return (Vec3){0.0, 0.0, 0.0};
}

static inline Vec3 v3_cross(Vec3 a, Vec3 b) {
  return (Vec3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

static inline MahonyState mahony_step(MahonyState st, Vec3 gyro, Vec3 acc, Vec3 mag, double dt,
                                      double kp, double ki) {
  double q0 = st.qw, q1 = st.qx, q2 = st.qy, q3 = st.qz;
  Vec3 a = v3_unit(acc);
  Vec3 m = v3_unit(mag);
  double vx = 2.0 * (q1 * q3 - q0 * q2);
  double vy = 2.0 * (q0 * q1 + q2 * q3);
  double vz = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3;
  double hx = 2.0 * (m.x * (0.5 - q2 * q2 - q3 * q3) + m.y * (q1 * q2 - q0 * q3) +
                     m.z * (q1 * q3 + q0 * q2));
  double hy = 2.0 * (m.x * (q1 * q2 + q0 * q3) + m.y * (0.5 - q1 * q1 - q3 * q3) +
                     m.z * (q2 * q3 - q0 * q1));
  double b_horiz = sqrt(hx * hx + hy * hy);
  double b_vert = 2.0 * (m.x * (q1 * q3 - q0 * q2) + m.y * (q2 * q3 + q0 * q1) +
                         m.z * (0.5 - q1 * q1 - q2 * q2));
  double wx = 2.0 * b_horiz * (0.5 - q2 * q2 - q3 * q3) + 2.0 * b_vert * (q1 * q3 - q0 * q2);
  double wy = 2.0 * b_horiz * (q1 * q2 - q0 * q3) + 2.0 * b_vert * (q0 * q1 + q2 * q3);
  double wz = 2.0 * b_horiz * (q0 * q2 + q1 * q3) + 2.0 * b_vert * (0.5 - q1 * q1 - q2 * q2);
  Vec3 ea = v3_cross(a, (Vec3){vx, vy, vz});
  Vec3 em = v3_cross(m, (Vec3){wx, wy, wz});
  double ex = ea.x + em.x, ey = ea.y + em.y, ez = ea.z + em.z;
  double nbx = st.bx + ki * ex * dt;
  double nby = st.by + ki * ey * dt;
  double nbz = st.bz + ki * ez * dt;
  double ox = gyro.x + kp * ex + nbx;
  double oy = gyro.y + kp * ey + nby;
  double oz = gyro.z + kp * ez + nbz;
  double theta = sqrt(ox * ox + oy * oy + oz * oz) * dt;
  double half = 0.5 * theta;
  double cw = cos(half);
  double sfac = theta > 1.0e-12 ? (sin(half) / theta) * dt : 0.5 * dt;
  double dw = cw, dx = ox * sfac, dy = oy * sfac, dz = oz * sfac;
  double nw = q0 * dw - q1 * dx - q2 * dy - q3 * dz;
  double nx = q0 * dx + q1 * dw + q2 * dz - q3 * dy;
  double ny = q0 * dy - q1 * dz + q2 * dw + q3 * dx;
  double nz = q0 * dz + q1 * dy - q2 * dx + q3 * dw;
  double inv = 1.0 / sqrt(nw * nw + nx * nx + ny * ny + nz * nz);
  return (MahonyState){nw * inv, nx * inv, ny * inv, nz * inv, nbx, nby, nbz};
}

static uint64_t run_mahony_bench(size_t steps) {
  MahonyState st = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  const double dt = 0.0025;
  uint64_t h = FNV_OFFSET;
  for (size_t k = 0; k < steps; k++) {
    double t = (double)(int64_t)k * dt;
    Vec3 gyro = {0.52 * sin(1.4 * t) + 0.015, -0.44 * cos(1.1 * t) - 0.012,
                 0.31 * sin(0.8 * t) + 0.018};
    Vec3 acc = {-0.45 * sin(1.1 * t) + 0.03 * sin(13.0 * t),
                0.38 * cos(1.4 * t) - 0.02 * cos(10.0 * t), 9.81 - 0.12 * cos(2.3 * t)};
    Vec3 mag = {0.45 * cos(0.8 * t) + 0.04 * sin(1.4 * t),
                -0.41 * sin(0.8 * t) + 0.03 * cos(1.1 * t), 0.58 + 0.05 * sin(0.9 * t)};
    st = mahony_step(st, gyro, acc, mag, dt, 1.8, 0.12);
    if ((k & 63U) == 63U) {
      h = fnv_u64(h, quantize(st.qw, 10000.0));
      h = fnv_u64(h, quantize(st.qx + st.qy + st.qz, 10000.0));
      h = fnv_u64(h, quantize(st.bx + st.by + st.bz, 100000.0));
    }
  }
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_mahony_bench(120000);
  uint64_t t1 = clock_ns();
  printf("RESULT b0460_mahony_so3_filter checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
