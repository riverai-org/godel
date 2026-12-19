#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_ATOMS = 4096 };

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

typedef struct { double x, y, z; } Vec3;
static inline Vec3 vsub(Vec3 a, Vec3 b) { return (Vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec3 vadd(Vec3 a, Vec3 b) { return (Vec3){a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Vec3 vscale(Vec3 a, double s) { return (Vec3){a.x * s, a.y * s, a.z * s}; }
static inline double vdot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 vcross(Vec3 a, Vec3 b) {
  return (Vec3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

static void build_polymer(uint64_t seed, Vec3 *restrict pos) {
  uint64_t rng = seed;
  for (size_t i = 0; i < N_ATOMS; i++) {
    rng = splitmix64(rng);
    double jx = (double)((int64_t)(rng & 255ULL) - 128LL) * 0.0012;
    double jy = (double)((int64_t)((rng >> 8) & 255ULL) - 128LL) * 0.0012;
    double jz = (double)((int64_t)((rng >> 16) & 255ULL) - 128LL) * 0.0012;
    double t = (double)i;
    double zig = (i & 1) == 0 ? 0.44 : -0.44;
    pos[i] = (Vec3){t * 1.26 + jx, zig + 0.35 * sin(t * 0.19) + jy, 0.45 * cos(t * 0.27) + jz};
  }
}

static void eval_bonded(const Vec3 *restrict pos, Vec3 *restrict frc,
                        double *out_eb, double *out_ea, double *out_ed, double *out_fnrm) {
  memset(frc, 0, N_ATOMS * sizeof(Vec3));
  const double kb = 310.0, r0 = 1.529;
  double e_bond = 0.0;
  for (size_t i = 0; i < N_ATOMS - 1; i++) {
    Vec3 d = vsub(pos[i + 1], pos[i]);
    double r = sqrt(vdot(d, d)), dr = r - r0;
    e_bond += 0.5 * kb * dr * dr;
    Vec3 f = vscale(d, kb * dr / r);
    frc[i] = vadd(frc[i], f);
    frc[i + 1] = vsub(frc[i + 1], f);
  }

  const double k_th = 58.35, th0 = 1.967;
  double e_ang = 0.0;
  for (size_t i = 0; i < N_ATOMS - 2; i++) {
    Vec3 ba = vsub(pos[i], pos[i + 1]), bc = vsub(pos[i + 2], pos[i + 1]);
    double inv_r1 = 1.0 / sqrt(vdot(ba, ba)), inv_r2 = 1.0 / sqrt(vdot(bc, bc));
    Vec3 u1 = vscale(ba, inv_r1), u2 = vscale(bc, inv_r2);
    double cos_t = vdot(u1, u2);
    if (cos_t > 0.999999) cos_t = 0.999999;
    if (cos_t < -0.999999) cos_t = -0.999999;
    double sin_t = sqrt(1.0 - cos_t * cos_t);
    double theta = atan2(sin_t, cos_t), dt = theta - th0;
    e_ang += 0.5 * k_th * dt * dt;
    double pre = -k_th * dt / sin_t;
    Vec3 fa = vscale(vsub(u2, vscale(u1, cos_t)), pre * inv_r1);
    Vec3 fc = vscale(vsub(u1, vscale(u2, cos_t)), pre * inv_r2);
    frc[i] = vadd(frc[i], fa);
    frc[i + 2] = vadd(frc[i + 2], fc);
    frc[i + 1] = vsub(frc[i + 1], vadd(fa, fc));
  }

  const double c0 = 9.2789, c1 = 12.1557, c2 = -13.1201, c3 = -3.0597, c4 = 26.2403, c5 = -31.4950;
  double e_dih = 0.0;
  for (size_t i = 0; i < N_ATOMS - 3; i++) {
    Vec3 b1 = vsub(pos[i + 1], pos[i]), b2 = vsub(pos[i + 2], pos[i + 1]), b3 = vsub(pos[i + 3], pos[i + 2]);
    Vec3 m = vcross(b1, b2), n_vec = vcross(b2, b3);
    double m2 = vdot(m, m), n2 = vdot(n_vec, n_vec), b2_len = sqrt(vdot(b2, b2));
    if (m2 > 1e-12 && n2 > 1e-12 && b2_len > 1e-12) {
      double cos_phi = vdot(m, n_vec) / (sqrt(m2) * sqrt(n2));
      double x = -cos_phi;
      e_dih += c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * c5))));
      double dv_dx = c1 + x * (2.0 * c2 + x * (3.0 * c3 + x * (4.0 * c4 + x * 5.0 * c5)));
      double sin_sign = vdot(b1, n_vec) >= 0.0 ? 1.0 : -1.0;
      double s2 = 1.0 - cos_phi * cos_phi;
      double sin_phi = sin_sign * (s2 > 1e-12 ? sqrt(s2) : 1e-6);
      double d_v_dphi = dv_dx * sin_phi;
      Vec3 f_i = vscale(m, -d_v_dphi * b2_len / m2);
      Vec3 f_l = vscale(n_vec, d_v_dphi * b2_len / n2);
      double b2_sq = b2_len * b2_len;
      double p_j = vdot(b1, b2) / b2_sq, p_k = vdot(b3, b2) / b2_sq;
      Vec3 f_j = vsub(vscale(f_i, p_j - 1.0), vscale(f_l, p_k));
      Vec3 f_k = vsub(vscale(f_l, p_k - 1.0), vscale(f_i, p_j));
      frc[i] = vadd(frc[i], f_i);
      frc[i + 1] = vadd(frc[i + 1], f_j);
      frc[i + 2] = vadd(frc[i + 2], f_k);
      frc[i + 3] = vadd(frc[i + 3], f_l);
    }
  }

  double f_sq = 0.0;
  for (size_t i = 0; i < N_ATOMS; i++) f_sq += vdot(frc[i], frc[i]);
  *out_eb = e_bond;
  *out_ea = e_ang;
  *out_ed = e_dih;
  *out_fnrm = sqrt(f_sq);
}

int main(void) {
  Vec3 *pos = (Vec3 *)malloc(N_ATOMS * sizeof(Vec3));
  Vec3 *frc = (Vec3 *)malloc(N_ATOMS * sizeof(Vec3));
  build_polymer(0x0591a001ULL, pos);

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t step = 0; step < 80; step++) {
    double eb = 0, ea = 0, ed = 0, fnrm = 0;
    eval_bonded(pos, frc, &eb, &ea, &ed, &fnrm);
    for (size_t i = 0; i < N_ATOMS; i++) pos[i] = vadd(pos[i], vscale(frc[i], 1.0e-5));
    checksum = (checksum ^ quantize(eb, 100.0) ^ (quantize(ea, 100.0) << 10) ^
                (quantize(ed, 100.0) << 20) ^ (quantize(fnrm, 100.0) << 30) ^ (uint64_t)step) *
               0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0291_bonded_torsion_forcefield checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(pos);
  free(frc);
  return 0;
}
