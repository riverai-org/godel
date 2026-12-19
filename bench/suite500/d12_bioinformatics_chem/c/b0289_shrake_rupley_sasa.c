#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_ATOMS = 640, N_SPHERE = 128 };
static const double PROBE_R = 1.4;
static const double PI_VAL = 3.14159265358979323846;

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

typedef struct { double x, y, z, r_eff; } Atom;
typedef struct { double x, y, z; } UnitPt;

static void build_scene(uint64_t seed, Atom *restrict atoms, UnitPt *restrict sphere) {
  double golden_angle = PI_VAL * (3.0 - sqrt(5.0));
  double inv_n = 1.0 / (double)N_SPHERE;
  for (size_t k = 0; k < N_SPHERE; k++) {
    double y = 1.0 - (2.0 * (double)k + 1.0) * inv_n;
    double r_xy = sqrt(1.0 - y * y);
    double theta = golden_angle * (double)k;
    sphere[k] = (UnitPt){cos(theta) * r_xy, y, sin(theta) * r_xy};
  }
  const double vdw[4] = {1.70, 1.55, 1.52, 1.80};
  uint64_t rng = seed;
  for (size_t i = 0; i < N_ATOMS; i++) {
    rng = splitmix64(rng);
    double t = (double)i * 0.21;
    double shell = 3.0 + (double)(i % 16) * 0.72;
    double jx = (double)((int64_t)(rng & 255ULL) - 128LL) * 0.015;
    double jy = (double)((int64_t)((rng >> 8) & 255ULL) - 128LL) * 0.015;
    double jz = (double)((int64_t)((rng >> 16) & 255ULL) - 128LL) * 0.015;
    atoms[i] = (Atom){
        shell * cos(t) * cos(t * 0.17) + jx,
        shell * sin(t) * cos(t * 0.17) + jy,
        shell * sin(t * 0.17) + jz,
        vdw[i & 3] + PROBE_R,
    };
  }
}

static void compute_sasa(const Atom *restrict atoms, const UnitPt *restrict sphere,
                         size_t *restrict nbrs, double *out_sasa, uint64_t *out_h) {
  const double area_factor = (4.0 * PI_VAL) / (double)N_SPHERE;
  double total_sasa = 0.0;
  uint64_t exposed_pts = 0, h = 0xcbf29ce484222325ULL;

  for (size_t i = 0; i < N_ATOMS; i++) {
    Atom ai = atoms[i];
    size_t n_nbr = 0;
    for (size_t j = 0; j < N_ATOMS; j++) {
      if (j == i) continue;
      Atom aj = atoms[j];
      double dx = ai.x - aj.x, dy = ai.y - aj.y, dz = ai.z - aj.z;
      double rsum = ai.r_eff + aj.r_eff;
      if (dx * dx + dy * dy + dz * dz < rsum * rsum) nbrs[n_nbr++] = j;
    }
    size_t acc = 0;
    for (size_t s = 0; s < N_SPHERE; s++) {
      double px = ai.x + ai.r_eff * sphere[s].x;
      double py = ai.y + ai.r_eff * sphere[s].y;
      double pz = ai.z + ai.r_eff * sphere[s].z;
      int buried = 0;
      for (size_t k = 0; k < n_nbr; k++) {
        Atom aj = atoms[nbrs[k]];
        double dx = px - aj.x, dy = py - aj.y, dz = pz - aj.z;
        if (dx * dx + dy * dy + dz * dz < aj.r_eff * aj.r_eff) { buried = 1; break; }
      }
      if (!buried) acc++;
    }
    exposed_pts += acc;
    double atom_area = area_factor * ai.r_eff * ai.r_eff * (double)acc;
    total_sasa += atom_area;
    h = (h ^ (uint64_t)acc ^ (quantize(atom_area, 100.0) << 10)) * 0x100000001b3ULL;
  }
  *out_sasa = total_sasa;
  *out_h = (h ^ exposed_pts) * 0x100000001b3ULL;
}

int main(void) {
  Atom atoms[N_ATOMS];
  UnitPt sphere[N_SPHERE];
  build_scene(0x0589a001ULL, atoms, sphere);
  size_t nbrs[N_ATOMS];
  uint64_t sphere_check = 0;
  for (size_t k = 0; k < N_SPHERE; k++) if (sphere[k].y >= 0.0) sphere_check++;

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL ^ sphere_check;
  for (size_t rep = 0; rep < 4; rep++) {
    double sasa = 0.0;
    uint64_t h = 0;
    compute_sasa(atoms, sphere, nbrs, &sasa, &h);
    checksum = (checksum ^ quantize(sasa, 100.0) ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0289_shrake_rupley_sasa checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
