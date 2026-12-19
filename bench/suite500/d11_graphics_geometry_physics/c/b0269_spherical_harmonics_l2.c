#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define PI 3.141592653589793
#define TWO_PI 6.283185307179586
#define Y0 0.28209479177387814
#define Y1 0.4886025119029199
#define Y2A 1.0925484305920792
#define Y2B 0.31539156525252005
#define Y2C 0.5462742152960396

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline int64_t round_nearest_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double mf;
  memcpy(&mf, &mb, sizeof(mf));
  double sh = x + mf;
  uint64_t sb;
  memcpy(&sb, &sh, sizeof(sb));
  return (int64_t)(sb - mb);
}

static inline double fmax_d(double a, double b) { return a > b ? a : b; }

int main(void) {
  uint64_t t0 = clock_ns();
  double cr[9] = {0}, cg[9] = {0}, cb[9] = {0};
  const size_t w = 512, h = 256;
  double dtheta = PI / (double)h, dphi = TWO_PI / (double)w;
  for (size_t j = 0; j < h; j++) {
    double theta = ((double)j + 0.5) * dtheta;
    double st = sin(theta), ct = cos(theta), dw = st * dtheta * dphi;
    for (size_t i = 0; i < w; i++) {
      double phi = ((double)i + 0.5) * dphi;
      double dx = st * cos(phi), dy = ct, dz = st * sin(phi);
      double sd = fmax_d(0.0, (dx + dy + dz) * 0.5773502691896257);
      double s2 = sd * sd, sun = s2 * s2 * s2 * s2 * 8.0;
      double sky = fmax_d(0.0, dy), gnd = fmax_d(0.0, -dy);
      double r = 0.25 * sky + 0.18 * gnd + sun * 1.1;
      double g = 0.42 * sky + 0.14 * gnd + sun * 0.95;
      double b = 0.78 * sky + 0.10 * gnd + sun * 0.65;
      double sh[9] = {Y0, Y1*dy, Y1*dz, Y1*dx, Y2A*dx*dy, Y2A*dy*dz, Y2B*(3.0*dz*dz-1.0), Y2A*dz*dx, Y2C*(dx*dx-dy*dy)};
      for (size_t k = 0; k < 9; k++) {
        double wsh = sh[k] * dw;
        cr[k] += r * wsh; cg[k] += g * wsh; cb[k] += b * wsh;
      }
    }
  }
  const double conv[9] = {PI, 2.0943951023931953, 2.0943951023931953, 2.0943951023931953,
                          0.7853981633974483, 0.7853981633974483, 0.7853981633974483, 0.7853981633974483, 0.7853981633974483};
  for (size_t k = 0; k < 9; k++) { cr[k] *= conv[k]; cg[k] *= conv[k]; cb[k] *= conv[k]; }

  const size_t ns = 131072;
  double sr = 0.0, sg = 0.0, sb = 0.0, inv = 1.0 / (double)ns;
  for (size_t i = 0; i < ns; i++) {
    double fi = (double)i;
    double dy = 1.0 - 2.0 * (fi + 0.5) * inv;
    double rad = sqrt(fmax_d(0.0, 1.0 - dy * dy));
    double phi = fi * 2.399963229728653;
    double dx = rad * cos(phi), dz = rad * sin(phi);
    double b0=Y0, b1=Y1*dy, b2=Y1*dz, b3=Y1*dx, b4=Y2A*dx*dy, b5=Y2A*dy*dz, b6=Y2B*(3.0*dz*dz-1.0), b7=Y2A*dz*dx, b8=Y2C*(dx*dx-dy*dy);
    sr += fmax_d(0.0, cr[0]*b0+cr[1]*b1+cr[2]*b2+cr[3]*b3+cr[4]*b4+cr[5]*b5+cr[6]*b6+cr[7]*b7+cr[8]*b8);
    sg += fmax_d(0.0, cg[0]*b0+cg[1]*b1+cg[2]*b2+cg[3]*b3+cg[4]*b4+cg[5]*b5+cg[6]*b6+cg[7]*b7+cg[8]*b8);
    sb += fmax_d(0.0, cb[0]*b0+cb[1]*b1+cb[2]*b2+cb[3]*b3+cb[4]*b4+cb[5]*b5+cb[6]*b6+cb[7]*b7+cb[8]*b8);
  }
  uint64_t qr = (uint64_t)round_nearest_i64(sr * inv * 100000.0);
  uint64_t qg = (uint64_t)round_nearest_i64(sg * inv * 100000.0);
  uint64_t qb = (uint64_t)round_nearest_i64(sb * inv * 100000.0);
  uint64_t checksum = (qr * 0x9e3779b97f4a7c15ULL) ^ (qg * 131ULL) ^ qb;
  uint64_t t1 = clock_ns();
  printf("RESULT b0269_spherical_harmonics_l2 checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
