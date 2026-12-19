#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NTRIS = 256, NNODES = 511, WIDTH = 128, HEIGHT = 128, STACK_CAP = 64 };

typedef struct {
  double ax, ay, az, bx, by, bz, cx, cy, cz;
} Tri;

typedef struct {
  double minx, miny, minz, maxx, maxy, maxz;
  int32_t left, right, tri_idx;
} BvhNode;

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

static void build_bvh(const Tri *restrict tris, BvhNode *restrict nodes) {
  for (size_t i = 0; i < NTRIS; i++) {
    Tri t = tris[i];
    nodes[255 + i] = (BvhNode){
      fmin2(t.ax, fmin2(t.bx, t.cx)),
      fmin2(t.ay, fmin2(t.by, t.cy)),
      fmin2(t.az, fmin2(t.bz, t.cz)),
      fmax2(t.ax, fmax2(t.bx, t.cx)),
      fmax2(t.ay, fmax2(t.by, t.cy)),
      fmax2(t.az, fmax2(t.bz, t.cz)),
      -1, -1, (int32_t)i
    };
  }
  for (size_t idx = 255; idx > 0; ) {
    idx--;
    size_t lc = idx * 2 + 1, rc = idx * 2 + 2;
    BvhNode ln = nodes[lc], rn = nodes[rc];
    nodes[idx] = (BvhNode){
      fmin2(ln.minx, rn.minx), fmin2(ln.miny, rn.miny), fmin2(ln.minz, rn.minz),
      fmax2(ln.maxx, rn.maxx), fmax2(ln.maxy, rn.maxy), fmax2(ln.maxz, rn.maxz),
      (int32_t)lc, (int32_t)rc, -1
    };
  }
}

static inline bool hit_aabb(BvhNode nd, double ox, double oy, double oz,
                            double invx, double invy, double invz, double tmax) {
  double tx1 = (nd.minx - ox) * invx, tx2 = (nd.maxx - ox) * invx;
  double tmin_x = fmin2(tx1, tx2), tmax_x = fmax2(tx1, tx2);
  double ty1 = (nd.miny - oy) * invy, ty2 = (nd.maxy - oy) * invy;
  double tmin_y = fmax2(tmin_x, fmin2(ty1, ty2));
  double tmax_y = fmin2(tmax_x, fmax2(ty1, ty2));
  double tz1 = (nd.minz - oz) * invz, tz2 = (nd.maxz - oz) * invz;
  double tmin_z = fmax2(tmin_y, fmin2(tz1, tz2));
  double tmax_z = fmin2(tmax_y, fmax2(tz1, tz2));
  return tmax_z >= fmax2(0.0001, tmin_z) && tmin_z < tmax;
}

static inline double hit_tri(Tri t, double ox, double oy, double oz,
                             double dx, double dy, double dz, double best_t) {
  double e1x = t.bx - t.ax, e1y = t.by - t.ay, e1z = t.bz - t.az;
  double e2x = t.cx - t.ax, e2y = t.cy - t.ay, e2z = t.cz - t.az;
  double px = dy * e2z - dz * e2y;
  double py = dz * e2x - dx * e2z;
  double pz = dx * e2y - dy * e2x;
  double det = e1x * px + e1y * py + e1z * pz;
  if (det > -0.0000001 && det < 0.0000001) return best_t;
  double inv_det = 1.0 / det;
  double tx = ox - t.ax, ty = oy - t.ay, tz = oz - t.az;
  double u = (tx * px + ty * py + tz * pz) * inv_det;
  if (u < 0.0 || u > 1.0) return best_t;
  double qx = ty * e1z - tz * e1y;
  double qy = tz * e1x - tx * e1z;
  double qz = tx * e1y - ty * e1x;
  double v = (dx * qx + dy * qy + dz * qz) * inv_det;
  if (v < 0.0 || u + v > 1.0) return best_t;
  double dist = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
  return (dist > 0.0001 && dist < best_t) ? dist : best_t;
}

static double trace_ray(const Tri *restrict tris, const BvhNode *restrict nodes,
                        size_t *restrict stack, double ox, double oy, double oz,
                        double dx, double dy, double dz, int32_t *restrict out_id) {
  double invx = dx != 0.0 ? 1.0 / dx : 1000000000.0;
  double invy = dy != 0.0 ? 1.0 / dy : 1000000000.0;
  double invz = dz != 0.0 ? 1.0 / dz : 1000000000.0;
  double best_t = 1000000.0;
  int32_t best_id = -1;
  stack[0] = 0;
  size_t sp = 1, steps = 0;
  while (sp > 0 && steps < 1024) {
    steps++;
    size_t ni = stack[--sp];
    BvhNode nd = nodes[ni];
    if (hit_aabb(nd, ox, oy, oz, invx, invy, invz, best_t)) {
      if (nd.tri_idx >= 0) {
        double nt = hit_tri(tris[nd.tri_idx], ox, oy, oz, dx, dy, dz, best_t);
        if (nt < best_t) {
          best_t = nt;
          best_id = nd.tri_idx;
        }
      } else {
        if (nd.right >= 0 && sp < STACK_CAP) stack[sp++] = (size_t)nd.right;
        if (nd.left >= 0 && sp < STACK_CAP) stack[sp++] = (size_t)nd.left;
      }
    }
  }
  *out_id = best_id;
  return best_t;
}

int main(void) {
  Tri tris[NTRIS];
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
    tris[i] = (Tri){gx + jx, gy + jy, gz,
                    gx + 0.28 + jx, gy + 0.05 + jy, gz + 0.12,
                    gx + 0.08 + jx, gy + 0.28 + jy, gz - 0.10};
  }
  BvhNode nodes[NNODES];
  build_bvh(tris, nodes);
  size_t stack[STACK_CAP];
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t spp = 0; spp < 4; spp++) {
    double joff = (double)spp * 0.00390625;
    for (size_t py = 0; py < HEIGHT; py++) {
      double ry = (double)py * 0.015625 + joff - 1.0;
      for (size_t px = 0; px < WIDTH; px++) {
        double rx = (double)px * 0.015625 + joff - 1.0;
        double rz = 1.5;
        double inv_len = 1.0 / sqrt(rx * rx + ry * ry + rz * rz);
        int32_t hit_id = -1;
        double dist = trace_ray(tris, nodes, stack, 0.0, 0.0, 0.0,
                                rx * inv_len, ry * inv_len, rz * inv_len, &hit_id);
        uint64_t tag = (hit_id >= 0) ? (((uint64_t)hit_id + 1ULL) ^ (quantize_e3(dist) << 12)) : 0ULL;
        h = (h ^ tag) * 0x100000001b3ULL;
      }
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d16_bvh_raytrace_naive checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
