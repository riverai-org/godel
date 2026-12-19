#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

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

static inline int64_t quantize_1e9(double x) {
  const double MAGIC_ROUND = f64_of_bits(0x4338000000000000ULL);
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double sh = x * 1000000000.0 + MAGIC_ROUND;
  return (int64_t)(f64_to_bits(sh) - MAGIC_BITS);
}

static const double PI = 3.141592653589793;
static const double DAYS_PER_YEAR = 365.24;

static void offset_momentum(double *restrict vx, double *restrict vy,
                            double *restrict vz, const double *restrict mass) {
  double px = 0.0, py = 0.0, pz = 0.0;
  for (size_t i = 0; i < 5; i++) {
    double m = mass[i];
    px += vx[i] * m;
    py += vy[i] * m;
    pz += vz[i] * m;
  }
  double solar = 4.0 * PI * PI;
  vx[0] = -px / solar;
  vy[0] = -py / solar;
  vz[0] = -pz / solar;
}

static double energy(const double *restrict x, const double *restrict y,
                     const double *restrict z, const double *restrict vx,
                     const double *restrict vy, const double *restrict vz,
                     const double *restrict mass) {
  double e = 0.0;
  for (size_t i = 0; i < 5; i++) {
    double v2 = vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i];
    e += 0.5 * mass[i] * v2;
    double xi = x[i], yi = y[i], zi = z[i], mi = mass[i];
    for (size_t j = i + 1; j < 5; j++) {
      double dx = xi - x[j];
      double dy = yi - y[j];
      double dz = zi - z[j];
      double dist = sqrt(dx * dx + dy * dy + dz * dz);
      e -= (mi * mass[j]) / dist;
    }
  }
  return e;
}

static void advance_steps(double *restrict x, double *restrict y, double *restrict z,
                          double *restrict vx, double *restrict vy, double *restrict vz,
                          const double *restrict mass, size_t steps, double dt) {
  for (size_t s = 0; s < steps; s++) {
    for (size_t i = 0; i < 5; i++) {
      double xi = x[i], yi = y[i], zi = z[i], mi = mass[i];
      double vxi = vx[i], vyi = vy[i], vzi = vz[i];
      for (size_t j = i + 1; j < 5; j++) {
        double dx = xi - x[j];
        double dy = yi - y[j];
        double dz = zi - z[j];
        double d2 = dx * dx + dy * dy + dz * dz;
        double mag = dt / (d2 * sqrt(d2));
        double mj_mag = mass[j] * mag;
        vxi -= dx * mj_mag;
        vyi -= dy * mj_mag;
        vzi -= dz * mj_mag;
        double mi_mag = mi * mag;
        vx[j] += dx * mi_mag;
        vy[j] += dy * mi_mag;
        vz[j] += dz * mi_mag;
      }
      vx[i] = vxi;
      vy[i] = vyi;
      vz[i] = vzi;
    }
    for (size_t i = 0; i < 5; i++) {
      x[i] += dt * vx[i];
      y[i] += dt * vy[i];
      z[i] += dt * vz[i];
    }
  }
}

int main(void) {
  const double solar = 4.0 * PI * PI;
  double x[5] = {
      0.0,
      4.84143144246472090e+00,
      8.34336671824457987e+00,
      1.28943695621391310e+01,
      1.53796971148509165e+01,
  };
  double y[5] = {
      0.0,
      -1.16032004402742839e+00,
      4.12479856412430479e+00,
      -1.51111514016986312e+01,
      -2.59193146099879641e+01,
  };
  double z[5] = {
      0.0,
      -1.03622044471123109e-01,
      -4.03523417114321381e-01,
      -2.23307578892655734e-01,
      1.79258772950371181e-01,
  };
  double vx[5] = {
      0.0,
      1.66007664274403694e-03 * DAYS_PER_YEAR,
      -2.76742510726862411e-03 * DAYS_PER_YEAR,
      2.96460137564761618e-03 * DAYS_PER_YEAR,
      2.68067772490389322e-03 * DAYS_PER_YEAR,
  };
  double vy[5] = {
      0.0,
      7.69901118419740425e-03 * DAYS_PER_YEAR,
      4.99852801234917238e-03 * DAYS_PER_YEAR,
      2.37847173959480950e-03 * DAYS_PER_YEAR,
      1.62824170038242295e-03 * DAYS_PER_YEAR,
  };
  double vz[5] = {
      0.0,
      -6.90460016972063023e-05 * DAYS_PER_YEAR,
      2.30417297573763929e-05 * DAYS_PER_YEAR,
      -2.96589568540237556e-05 * DAYS_PER_YEAR,
      -9.51592254519715870e-05 * DAYS_PER_YEAR,
  };
  double mass[5] = {
      solar,
      9.54791938424326609e-04 * solar,
      2.85885980666130812e-04 * solar,
      4.36624404335156298e-05 * solar,
      5.15138902046611451e-05 * solar,
  };

  uint64_t t0 = clock_ns();
  offset_momentum(vx, vy, vz, mass);
  double e0 = energy(x, y, z, vx, vy, vz, mass);
  advance_steps(x, y, z, vx, vy, vz, mass, 500000, 0.01);
  double e1 = energy(x, y, z, vx, vy, vz, mass);
  uint64_t t1 = clock_ns();

  uint64_t q0 = (uint64_t)quantize_1e9(e0);
  uint64_t q1 = (uint64_t)quantize_1e9(e1);
  uint64_t checksum = (q0 * 0x9e3779b97f4a7c15ULL) ^ q1;
  printf("RESULT clbg01_nbody checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
