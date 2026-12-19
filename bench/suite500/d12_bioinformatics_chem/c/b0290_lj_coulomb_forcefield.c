#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_ATOMS = 1024 };
static const double BOX_L = 57.6, HALF_BOX = 28.8, RCUT = 9.0, RCUT2 = 81.0;
static const double INV_RCUT = 1.0 / 9.0, INV_RCUT2 = 1.0 / 81.0, KE_COULOMB = 332.0637;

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

static inline double min_image(double d) {
  if (d > HALF_BOX) return d - BOX_L;
  if (d < -HALF_BOX) return d + BOX_L;
  return d;
}

typedef struct { double x, y, z, q, sigma, eps; } Particle;
typedef struct { double fx, fy, fz; } Force3;

static void build_box(uint64_t seed, Particle *restrict atoms) {
  const double sig_tbl[4] = {3.40, 3.25, 2.96, 3.55};
  const double eps_tbl[4] = {0.109, 0.170, 0.210, 0.250};
  const double q_tbl[4] = {0.35, -0.45, -0.25, 0.35};
  uint64_t rng = seed;
  for (size_t i = 0; i < N_ATOMS; i++) {
    size_t ix = i & 7, iy = (i >> 3) & 7, iz = i >> 6;
    rng = splitmix64(rng);
    double jx = (double)((int64_t)(rng & 255ULL) - 128LL) * 0.0025;
    double jy = (double)((int64_t)((rng >> 8) & 255ULL) - 128LL) * 0.0025;
    double jz = (double)((int64_t)((rng >> 16) & 255ULL) - 128LL) * 0.0025;
    size_t ty = i & 3;
    atoms[i] = (Particle){
        ((double)ix + 0.5) * 3.6 + jx,
        ((double)iy + 0.5) * 3.6 + jy,
        ((double)iz + 0.5) * 3.6 + jz,
        q_tbl[ty], sig_tbl[ty], eps_tbl[ty],
    };
  }
}

static void eval_nonbonded(const Particle *restrict atoms, Force3 *restrict forces,
                           double *out_lj, double *out_coul, double *out_fnrm) {
  memset(forces, 0, N_ATOMS * sizeof(Force3));
  double e_lj = 0.0, e_coul = 0.0;
  for (size_t i = 0; i < N_ATOMS; i++) {
    Particle ai = atoms[i];
    double fxi = forces[i].fx, fyi = forces[i].fy, fzi = forces[i].fz;
    for (size_t j = i + 1; j < N_ATOMS; j++) {
      Particle aj = atoms[j];
      double dx = min_image(ai.x - aj.x);
      double dy = min_image(ai.y - aj.y);
      double dz = min_image(ai.z - aj.z);
      double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 < RCUT2 && r2 > 0.25) {
        double inv_r2 = 1.0 / r2;
        double r = sqrt(r2), inv_r = 1.0 / r;
        double sig = 0.5 * (ai.sigma + aj.sigma);
        double eps = sqrt(ai.eps * aj.eps);
        double sr2 = sig * sig * inv_r2;
        double sr6 = sr2 * sr2 * sr2;
        double sr12 = sr6 * sr6;
        e_lj += 4.0 * eps * (sr12 - sr6);
        double f_lj = 24.0 * eps * (2.0 * sr12 - sr6) * inv_r2;

        double qq = KE_COULOMB * ai.q * aj.q;
        e_coul += qq * (inv_r - INV_RCUT + (r - RCUT) * INV_RCUT2);
        double f_coul = qq * (inv_r * inv_r2 - INV_RCUT2 * inv_r);

        double f_mag = f_lj + f_coul;
        double fx = f_mag * dx, fy = f_mag * dy, fz = f_mag * dz;
        fxi += fx; fyi += fy; fzi += fz;
        forces[j].fx -= fx; forces[j].fy -= fy; forces[j].fz -= fz;
      }
    }
    forces[i] = (Force3){fxi, fyi, fzi};
  }
  double f_norm_sq = 0.0;
  for (size_t i = 0; i < N_ATOMS; i++) {
    f_norm_sq += forces[i].fx * forces[i].fx + forces[i].fy * forces[i].fy + forces[i].fz * forces[i].fz;
  }
  *out_lj = e_lj;
  *out_coul = e_coul;
  *out_fnrm = sqrt(f_norm_sq);
}

int main(void) {
  Particle atoms[N_ATOMS];
  Force3 forces[N_ATOMS];
  build_box(0x0590a001ULL, atoms);

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t step = 0; step < 8; step++) {
    double elj = 0.0, ec = 0.0, fnrm = 0.0;
    eval_nonbonded(atoms, forces, &elj, &ec, &fnrm);
    for (size_t i = 0; i < N_ATOMS; i++) {
      atoms[i].x += forces[i].fx * 1.0e-5;
      atoms[i].y += forces[i].fy * 1.0e-5;
      atoms[i].z += forces[i].fz * 1.0e-5;
    }
    checksum = (checksum ^ quantize(elj, 100.0) ^ (quantize(ec, 100.0) << 12) ^
                (quantize(fnrm, 100.0) << 24) ^ (uint64_t)step) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0290_lj_coulomb_forcefield checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
