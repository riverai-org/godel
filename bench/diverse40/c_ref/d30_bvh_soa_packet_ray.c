#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NTRIS = 256, NNODES = 511, WIDTH = 128, HEIGHT = 128, STACK_CAP = 64 };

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

static inline uint64_t quantize_e3(double v) {
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  const double MAGIC_F64 = f64_of_bits(MAGIC_BITS);
  double shifted = v * 1000.0 + MAGIC_F64;
  return f64_to_bits(shifted) - MAGIC_BITS;
}

static inline double fmin2(double a, double b) { return a < b ? a : b; }
static inline double fmax2(double a, double b) { return a > b ? a : b; }

static inline double rand_unit(uint64_t rng) {
  return (double)((int64_t)((rng >> 11) & 65535ULL)) * 0.0000152587890625;
}

static void build_soa_bvh(
    const double *restrict ax, const double *restrict ay, const double *restrict az,
    const double *restrict e1x, const double *restrict e1y, const double *restrict e1z,
    const double *restrict e2x, const double *restrict e2y, const double *restrict e2z,
    double *restrict minx, double *restrict miny, double *restrict minz,
    double *restrict maxx, double *restrict maxy, double *restrict maxz) {
  for (size_t i = 0; i < NTRIS; i++) {
    double bx = ax[i] + e1x[i], by = ay[i] + e1y[i], bz = az[i] + e1z[i];
    double cx = ax[i] + e2x[i], cy = ay[i] + e2y[i], cz = az[i] + e2z[i];
    minx[255 + i] = fmin2(ax[i], fmin2(bx, cx));
    miny[255 + i] = fmin2(ay[i], fmin2(by, cy));
    minz[255 + i] = fmin2(az[i], fmin2(bz, cz));
    maxx[255 + i] = fmax2(ax[i], fmax2(bx, cx));
    maxy[255 + i] = fmax2(ay[i], fmax2(by, cy));
    maxz[255 + i] = fmax2(az[i], fmax2(bz, cz));
  }
  for (size_t idx = 255; idx > 0; ) {
    idx--;
    size_t lc = idx * 2 + 1, rc = idx * 2 + 2;
    minx[idx] = fmin2(minx[lc], minx[rc]);
    miny[idx] = fmin2(miny[lc], miny[rc]);
    minz[idx] = fmin2(minz[lc], minz[rc]);
    maxx[idx] = fmax2(maxx[lc], maxx[rc]);
    maxy[idx] = fmax2(maxy[lc], maxy[rc]);
    maxz[idx] = fmax2(maxz[lc], maxz[rc]);
  }
}

static inline bool slab_hit(double nx0, double ny0, double nz0,
                            double nx1, double ny1, double nz1,
                            double invx, double invy, double invz, double tmax) {
  double tx1 = nx0 * invx, tx2 = nx1 * invx;
  double tmin_x = fmin2(tx1, tx2), tmax_x = fmax2(tx1, tx2);
  double ty1 = ny0 * invy, ty2 = ny1 * invy;
  double tmin_y = fmax2(tmin_x, fmin2(ty1, ty2));
  double tmax_y = fmin2(tmax_x, fmax2(ty1, ty2));
  double tz1 = nz0 * invz, tz2 = nz1 * invz;
  double tmin_z = fmax2(tmin_y, fmin2(tz1, tz2));
  double tmax_z = fmin2(tmax_y, fmax2(tz1, tz2));
  return tmax_z >= fmax2(0.0001, tmin_z) && tmin_z < tmax;
}

static inline double hit_tri_soa(double tax, double tay, double taz,
                                 double te1x, double te1y, double te1z,
                                 double te2x, double te2y, double te2z,
                                 double dx, double dy, double dz, double best_t) {
  double px = dy * te2z - dz * te2y;
  double py = dz * te2x - dx * te2z;
  double pz = dx * te2y - dy * te2x;
  double det = te1x * px + te1y * py + te1z * pz;
  if (det > -0.0000001 && det < 0.0000001) return best_t;
  double inv_det = 1.0 / det;
  double tx = -tax, ty = -tay, tz = -taz;
  double u = (tx * px + ty * py + tz * pz) * inv_det;
  if (u < 0.0 || u > 1.0) return best_t;
  double qx = ty * te1z - tz * te1y;
  double qy = tz * te1x - tx * te1z;
  double qz = tx * te1y - ty * te1x;
  double v = (dx * qx + dy * qy + dz * qz) * inv_det;
  if (v < 0.0 || u + v > 1.0) return best_t;
  double dist = (te2x * qx + te2y * qy + te2z * qz) * inv_det;
  return (dist > 0.0001 && dist < best_t) ? dist : best_t;
}

static void trace_packet4(
    const double *restrict ax, const double *restrict ay, const double *restrict az,
    const double *restrict e1x, const double *restrict e1y, const double *restrict e1z,
    const double *restrict e2x, const double *restrict e2y, const double *restrict e2z,
    const double *restrict minx, const double *restrict miny, const double *restrict minz,
    const double *restrict maxx, const double *restrict maxy, const double *restrict maxz,
    const double *restrict rdx, const double *restrict rdy, const double *restrict rdz,
    const double *restrict rix, const double *restrict riy, const double *restrict riz,
    double *restrict best_t, int32_t *restrict best_id, size_t *restrict stack) {
  for (size_t k = 0; k < 4; k++) { best_t[k] = 1000000.0; best_id[k] = -1; }
  stack[0] = 0;
  size_t sp = 1, steps = 0;
  while (sp > 0 && steps < 1024) {
    steps++;
    size_t ni = stack[--sp];
    double nx0 = minx[ni], ny0 = miny[ni], nz0 = minz[ni];
    double nx1 = maxx[ni], ny1 = maxy[ni], nz1 = maxz[ni];
    bool any_hit = slab_hit(nx0, ny0, nz0, nx1, ny1, nz1, rix[0], riy[0], riz[0], best_t[0]) ||
                   slab_hit(nx0, ny0, nz0, nx1, ny1, nz1, rix[1], riy[1], riz[1], best_t[1]) ||
                   slab_hit(nx0, ny0, nz0, nx1, ny1, nz1, rix[2], riy[2], riz[2], best_t[2]) ||
                   slab_hit(nx0, ny0, nz0, nx1, ny1, nz1, rix[3], riy[3], riz[3], best_t[3]);
    if (any_hit) {
      if (ni >= 255) {
        size_t tid = ni - 255;
        double tax = ax[tid], tay = ay[tid], taz = az[tid];
        double te1x = e1x[tid], te1y = e1y[tid], te1z = e1z[tid];
        double te2x = e2x[tid], te2y = e2y[tid], te2z = e2z[tid];
        for (size_t k = 0; k < 4; k++) {
          double nt = hit_tri_soa(tax, tay, taz, te1x, te1y, te1z, te2x, te2y, te2z,
                                  rdx[k], rdy[k], rdz[k], best_t[k]);
          if (nt < best_t[k]) { best_t[k] = nt; best_id[k] = (int32_t)tid; }
        }
      } else if (sp + 2 <= STACK_CAP) {
        stack[sp] = ni * 2 + 2;
        stack[sp + 1] = ni * 2 + 1;
        sp += 2;
      }
    }
  }
}

int main(void) {
  double ax[NTRIS], ay[NTRIS], az[NTRIS];
  double e1x[NTRIS], e1y[NTRIS], e1z[NTRIS];
  double e2x[NTRIS], e2y[NTRIS], e2z[NTRIS];
  uint64_t rng = 0x16aabbcc11223344ULL;
  for (size_t i = 0; i < NTRIS; i++) {
    double gx = (double)((int64_t)(i % 16) - 8) * 0.25;
    double gy = (double)((int64_t)(i / 16) - 8) * 0.25;
    rng = splitmix64(rng);
    double gz = 2.5 + rand_unit(rng) * 3.0;
    rng = splitmix64(rng);
    double jx = rand_unit(rng) * 0.15;
    rng = splitmix64(rng);
    double jy = rand_unit(rng) * 0.15;
    ax[i] = gx + jx; ay[i] = gy + jy; az[i] = gz;
    e1x[i] = 0.28; e1y[i] = 0.05; e1z[i] = 0.12;
    e2x[i] = 0.08; e2y[i] = 0.28; e2z[i] = -0.10;
  }
  double minx[NNODES], miny[NNODES], minz[NNODES], maxx[NNODES], maxy[NNODES], maxz[NNODES];
  build_soa_bvh(ax, ay, az, e1x, e1y, e1z, e2x, e2y, e2z, minx, miny, minz, maxx, maxy, maxz);
  double rdx[4], rdy[4], rdz[4], rix[4], riy[4], riz[4], best_t[4];
  int32_t best_id[4];
  size_t stack[STACK_CAP];
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t spp = 0; spp < 4; spp++) {
    double joff = (double)spp * 0.00390625;
    for (size_t py = 0; py < HEIGHT; py += 2) {
      for (size_t px = 0; px < WIDTH; px += 2) {
        for (size_t k = 0; k < 4; k++) {
          size_t kx = px + (k & 1U), ky = py + (k >> 1);
          double rx = (double)kx * 0.015625 + joff - 1.0;
          double ry = (double)ky * 0.015625 + joff - 1.0;
          double rz = 1.5;
          double inv_len = 1.0 / sqrt(rx * rx + ry * ry + rz * rz);
          double dx = rx * inv_len, dy = ry * inv_len, dz = rz * inv_len;
          rdx[k] = dx; rdy[k] = dy; rdz[k] = dz;
          rix[k] = dx != 0.0 ? 1.0 / dx : 1000000000.0;
          riy[k] = dy != 0.0 ? 1.0 / dy : 1000000000.0;
          riz[k] = dz != 0.0 ? 1.0 / dz : 1000000000.0;
        }
        trace_packet4(ax, ay, az, e1x, e1y, e1z, e2x, e2y, e2z,
                      minx, miny, minz, maxx, maxy, maxz,
                      rdx, rdy, rdz, rix, riy, riz, best_t, best_id, stack);
        for (size_t k = 0; k < 4; k++) {
          uint64_t tag = (best_id[k] >= 0) ? (((uint64_t)best_id[k] + 1ULL) ^ (quantize_e3(best_t[k]) << 12)) : 0ULL;
          h = (h ^ tag) * 0x100000001b3ULL;
        }
      }
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d30_bvh_soa_packet_ray checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
