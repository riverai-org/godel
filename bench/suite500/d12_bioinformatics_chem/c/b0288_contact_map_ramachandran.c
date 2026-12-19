#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_RES = 512, N_BINS = 36 };
static const double CONTACT_CUTOFF_SQ = 64.0;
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

typedef struct {
  double x, y, z;
} Vec3;

static inline Vec3 vsub(Vec3 a, Vec3 b) { return (Vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline double vdot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 vcross(Vec3 a, Vec3 b) {
  return (Vec3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

static inline double dihedral(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3) {
  Vec3 b0 = vsub(p0, p1), b1 = vsub(p2, p1), b2 = vsub(p3, p2);
  double b1_len = sqrt(vdot(b1, b1));
  double inv = b1_len > 1e-12 ? (1.0 / b1_len) : 1.0;
  Vec3 b1u = {b1.x * inv, b1.y * inv, b1.z * inv};
  double b0d = vdot(b0, b1u), b2d = vdot(b2, b1u);
  Vec3 v = {b0.x - b0d * b1u.x, b0.y - b0d * b1u.y, b0.z - b0d * b1u.z};
  Vec3 w = {b2.x - b2d * b1u.x, b2.y - b2d * b1u.y, b2.z - b2d * b1u.z};
  return atan2(vdot(vcross(b1u, v), w), vdot(v, w));
}

typedef struct {
  Vec3 n, ca, c;
} Residue;

static void generate_chain(uint64_t seed, Residue *restrict res) {
  uint64_t rng = seed;
  for (size_t i = 0; i < N_RES; i++) {
    rng = splitmix64(rng);
    double t = (double)i * 0.28, fold = (double)i * 0.045;
    double jx = (double)((int64_t)(rng & 255ULL) - 128LL) * 0.008;
    double jy = (double)((int64_t)((rng >> 8) & 255ULL) - 128LL) * 0.008;
    double jz = (double)((int64_t)((rng >> 16) & 255ULL) - 128LL) * 0.008;
    double cx = 10.0 * cos(fold) + 2.3 * cos(t) + jx;
    double cy = 10.0 * sin(fold) + 2.3 * sin(t) + jy;
    double cz = 8.0 * sin(fold * 0.7) + 1.5 * cos(t * 0.5) + jz;
    res[i].n = (Vec3){cx - 1.15 * sin(t), cy + 0.85 * cos(t), cz - 0.35};
    res[i].ca = (Vec3){cx, cy, cz};
    res[i].c = (Vec3){cx + 1.22 * cos(t + 0.4), cy + 0.91 * sin(t + 0.4), cz + 0.42};
  }
}

static void contact_and_rama(const Residue *restrict res, uint32_t *restrict hist,
                             uint64_t *out_cnt, double *out_idsum, uint64_t *out_hh) {
  uint64_t long_contacts = 0;
  double inv_dist_sum = 0.0;
  for (size_t i = 0; i < N_RES; i++) {
    Vec3 ci = res[i].ca;
    for (size_t j = i + 4; j < N_RES; j++) {
      Vec3 cj = res[j].ca;
      double dx = ci.x - cj.x, dy = ci.y - cj.y, dz = ci.z - cj.z;
      double d2 = dx * dx + dy * dy + dz * dz;
      if (d2 <= CONTACT_CUTOFF_SQ) {
        long_contacts++;
        inv_dist_sum += 1.0 / (sqrt(d2) + 0.1);
      }
    }
  }
  memset(hist, 0, N_BINS * N_BINS * sizeof(uint32_t));
  double scale = (double)N_BINS / (2.0 * PI_VAL);
  for (size_t i = 1; i < N_RES - 1; i++) {
    double phi = dihedral(res[i - 1].c, res[i].n, res[i].ca, res[i].c);
    double psi = dihedral(res[i].n, res[i].ca, res[i].c, res[i + 1].n);
    int64_t bx_raw = (int64_t)quantize((phi + PI_VAL) * scale - 0.5, 1.0);
    int64_t by_raw = (int64_t)quantize((psi + PI_VAL) * scale - 0.5, 1.0);
    size_t bx = bx_raw < 0 ? 0 : (bx_raw >= N_BINS ? N_BINS - 1 : (size_t)bx_raw);
    size_t by = by_raw < 0 ? 0 : (by_raw >= N_BINS ? N_BINS - 1 : (size_t)by_raw);
    hist[bx * N_BINS + by]++;
  }
  uint64_t hh = 0xcbf29ce484222325ULL;
  for (size_t k = 0; k < N_BINS * N_BINS; k++) hh = (hh ^ (uint64_t)hist[k]) * 0x100000001b3ULL;
  *out_cnt = long_contacts;
  *out_idsum = inv_dist_sum;
  *out_hh = hh;
}

int main(void) {
  const size_t num_chains = 8;
  Residue *chains[8];
  for (size_t c = 0; c < num_chains; c++) {
    chains[c] = (Residue *)malloc(N_RES * sizeof(Residue));
    generate_chain(0x0587a000ULL + (uint64_t)c * 0x9e3779b9ULL, chains[c]);
  }
  uint32_t hist[N_BINS * N_BINS];

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 6; rep++) {
    for (size_t c = 0; c < num_chains; c++) {
      uint64_t cnt = 0, hh = 0;
      double idsum = 0.0;
      contact_and_rama(chains[c], hist, &cnt, &idsum, &hh);
      checksum = (checksum ^ cnt ^ (quantize(idsum, 100.0) << 12) ^ hh) * 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0288_contact_map_ramachandran checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  for (size_t c = 0; c < num_chains; c++) free(chains[c]);
  return 0;
}
