#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_MOLS = 512, N_ATOMS = 1536, N_STEPS = 30 };
static const double DT = 0.002, TOL = 1.0e-10;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline uint64_t quantize(double x, double scale) {
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double magic_round;
  memcpy(&magic_round, &MAGIC_BITS, sizeof(magic_round));
  double sh = x * scale + magic_round;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  return bits - MAGIC_BITS;
}

typedef struct { double x, y, z, vx, vy, vz, inv_m; } AtomState;
typedef struct { size_t a, b; double d2; } BondConstr;

static void build_sys(uint64_t seed, AtomState *restrict atoms, BondConstr *restrict bonds) {
  const double d2_oh = 1.0, d2_hh = 1.632993161855452 * 1.632993161855452;
  const double ox[3] = {0.0, 0.816496580927726, -0.816496580927726};
  const double oy[3] = {0.0, 0.577350269189626, 0.577350269189626};
  const double im[3] = {1.0 / 15.9994, 1.0 / 1.008, 1.0 / 1.008};
  uint64_t rng = seed;
  for (size_t m = 0; m < N_MOLS; m++) {
    double cx = (double)(m & 7) * 3.2, cy = (double)((m >> 3) & 7) * 3.2, cz = (double)(m >> 6) * 3.2;
    size_t base = m * 3;
    for (size_t k = 0; k < 3; k++) {
      rng = splitmix64(rng);
      double vx = (double)((int64_t)(rng & 255ULL) - 128LL) * 0.04;
      double vy = (double)((int64_t)((rng >> 8) & 255ULL) - 128LL) * 0.04;
      double vz = (double)((int64_t)((rng >> 16) & 255ULL) - 128LL) * 0.04;
      atoms[base + k] = (AtomState){cx + ox[k], cy + oy[k], cz, vx, vy, vz, im[k]};
    }
    bonds[base + 0] = (BondConstr){base, base + 1, d2_oh};
    bonds[base + 1] = (BondConstr){base, base + 2, d2_oh};
    bonds[base + 2] = (BondConstr){base + 1, base + 2, d2_hh};
  }
}

int main(void) {
  AtomState atoms[N_ATOMS];
  BondConstr bonds[N_MOLS * 3];
  double old_x[N_ATOMS], old_y[N_ATOMS], old_z[N_ATOMS];
  build_sys(0x0592a001ULL, atoms, bonds);

  uint64_t t0 = clock_ns();
  uint64_t total_iters = 0;
  for (size_t step = 0; step < N_STEPS; step++) {
    for (size_t i = 0; i < N_ATOMS; i++) {
      old_x[i] = atoms[i].x; old_y[i] = atoms[i].y; old_z[i] = atoms[i].z;
      double vx_h = atoms[i].vx - 0.5 * DT * 0.15 * (atoms[i].x - 11.2) * atoms[i].inv_m;
      double vy_h = atoms[i].vy - 0.5 * DT * 0.15 * (atoms[i].y - 11.2) * atoms[i].inv_m;
      double vz_h = atoms[i].vz - 0.5 * DT * 0.15 * (atoms[i].z - 11.2) * atoms[i].inv_m;
      atoms[i].vx = vx_h; atoms[i].vy = vy_h; atoms[i].vz = vz_h;
      atoms[i].x += DT * vx_h; atoms[i].y += DT * vy_h; atoms[i].z += DT * vz_h;
    }
    for (size_t it = 0; it < 40; it++) {
      double max_err = 0.0;
      for (size_t b = 0; b < N_MOLS * 3; b++) {
        size_t ia = bonds[b].a, ib = bonds[b].b;
        double rx = atoms[ia].x - atoms[ib].x, ry = atoms[ia].y - atoms[ib].y, rz = atoms[ia].z - atoms[ib].z;
        double diff = bonds[b].d2 - (rx * rx + ry * ry + rz * rz);
        double err = fabs(diff);
        if (err > max_err) max_err = err;
        if (err > TOL) {
          double ox = old_x[ia] - old_x[ib], oy = old_y[ia] - old_y[ib], oz = old_z[ia] - old_z[ib];
          double dot = rx * ox + ry * oy + rz * oz;
          double im_a = atoms[ia].inv_m, im_b = atoms[ib].inv_m;
          double g = diff / (2.0 * (im_a + im_b) * dot);
          atoms[ia].x += g * im_a * ox; atoms[ia].y += g * im_a * oy; atoms[ia].z += g * im_a * oz;
          atoms[ib].x -= g * im_b * ox; atoms[ib].y -= g * im_b * oy; atoms[ib].z -= g * im_b * oz;
          double dvs = g / DT;
          atoms[ia].vx += dvs * im_a * ox; atoms[ia].vy += dvs * im_a * oy; atoms[ia].vz += dvs * im_a * oz;
          atoms[ib].vx -= dvs * im_b * ox; atoms[ib].vy -= dvs * im_b * oy; atoms[ib].vz -= dvs * im_b * oz;
        }
      }
      total_iters++;
      if (max_err <= TOL) break;
    }
    for (size_t i = 0; i < N_ATOMS; i++) {
      atoms[i].vx -= 0.5 * DT * 0.15 * (atoms[i].x - 11.2) * atoms[i].inv_m;
      atoms[i].vy -= 0.5 * DT * 0.15 * (atoms[i].y - 11.2) * atoms[i].inv_m;
      atoms[i].vz -= 0.5 * DT * 0.15 * (atoms[i].z - 11.2) * atoms[i].inv_m;
    }
    for (size_t it = 0; it < 40; it++) {
      double max_verr = 0.0;
      for (size_t b = 0; b < N_MOLS * 3; b++) {
        size_t ia = bonds[b].a, ib = bonds[b].b;
        double rx = atoms[ia].x - atoms[ib].x, ry = atoms[ia].y - atoms[ib].y, rz = atoms[ia].z - atoms[ib].z;
        double rv = rx * (atoms[ia].vx - atoms[ib].vx) + ry * (atoms[ia].vy - atoms[ib].vy) +
                    rz * (atoms[ia].vz - atoms[ib].vz);
        double verr = fabs(rv);
        if (verr > max_verr) max_verr = verr;
        if (verr > TOL) {
          double im_a = atoms[ia].inv_m, im_b = atoms[ib].inv_m;
          double k = -rv / ((im_a + im_b) * bonds[b].d2);
          atoms[ia].vx += k * im_a * rx; atoms[ia].vy += k * im_a * ry; atoms[ia].vz += k * im_a * rz;
          atoms[ib].vx -= k * im_b * rx; atoms[ib].vy -= k * im_b * ry; atoms[ib].vz -= k * im_b * rz;
        }
      }
      total_iters++;
      if (max_verr <= TOL) break;
    }
  }
  double ke = 0.0, psum = 0.0;
  for (size_t i = 0; i < N_ATOMS; i++) {
    ke += 0.5 * (atoms[i].vx * atoms[i].vx + atoms[i].vy * atoms[i].vy + atoms[i].vz * atoms[i].vz) / atoms[i].inv_m;
    psum += atoms[i].x + atoms[i].y + atoms[i].z;
  }
  uint64_t t1 = clock_ns();
  uint64_t checksum = (0xcbf29ce484222325ULL ^ quantize(ke, 1000.0) ^ (quantize(psum, 100.0) << 16) ^
                       (total_iters << 32)) * 0x100000001b3ULL;
  printf("RESULT b0292_shake_rattle_constraints checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
