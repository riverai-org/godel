#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TWO_PI 6.283185307179586

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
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

static inline double rand_u01(uint64_t rng) {
  return (double)((rng >> 11) & 65535ULL) * 0.0000152587890625;
}

static inline size_t floor_usize(double x, size_t limit) {
  int64_t r = round_nearest_i64(x);
  int64_t f = (double)r > x ? r - 1 : r;
  if (f < 0) return 0;
  return (size_t)f >= limit ? limit - 1 : (size_t)f;
}

typedef struct { double x, y; } Pt2;
typedef struct { double x, y, z; } Pt3;

static void bridson_2d(double dom, double radius, size_t k_try, uint64_t seed,
                       uint64_t *restrict out_n, double *restrict out_s) {
  double cell = radius * 0.7071067811865475;
  size_t gn = (size_t)round_nearest_i64(dom / cell + 1.0);
  int32_t *grid = (int32_t *)malloc(gn * gn * sizeof(int32_t));
  for (size_t i = 0; i < gn * gn; i++) grid[i] = -1;
  Pt2 *pts = (Pt2 *)malloc(gn * gn * sizeof(Pt2));
  size_t *active = (size_t *)malloc(gn * gn * sizeof(size_t));
  double r2 = radius * radius;
  uint64_t rng = splitmix64(seed);
  Pt2 p0 = {rand_u01(rng) * dom, rand_u01(splitmix64(rng)) * dom};
  rng = splitmix64(rng);
  size_t npts = 1, nact = 1;
  pts[0] = p0; active[0] = 0;
  grid[floor_usize(p0.y / cell, gn) * gn + floor_usize(p0.x / cell, gn)] = 0;
  while (nact > 0) {
    rng = splitmix64(rng);
    size_t ai = (size_t)(rng % (uint64_t)nact);
    Pt2 base = pts[active[ai]];
    int found = 0;
    for (size_t t = 0; t < k_try; t++) {
      rng = splitmix64(rng); double ang = rand_u01(rng) * TWO_PI;
      rng = splitmix64(rng); double rad = radius * (1.0 + rand_u01(rng));
      double cx = base.x + rad * cos(ang), cy = base.y + rad * sin(ang);
      if (cx < 0.0 || cx >= dom || cy < 0.0 || cy >= dom) continue;
      size_t gx = floor_usize(cx / cell, gn), gy = floor_usize(cy / cell, gn);
      size_t y0 = gy >= 2 ? gy - 2 : 0, y1 = gy + 2 < gn ? gy + 2 : gn - 1;
      size_t x0 = gx >= 2 ? gx - 2 : 0, x1 = gx + 2 < gn ? gx + 2 : gn - 1;
      int ok = 1;
      for (size_t ny = y0; ny <= y1 && ok; ny++) {
        size_t row = ny * gn;
        for (size_t nx = x0; nx <= x1; nx++) {
          int32_t id = grid[row + nx];
          if (id >= 0) {
            double dx = pts[id].x - cx, dy = pts[id].y - cy;
            if (dx * dx + dy * dy < r2) { ok = 0; break; }
          }
        }
      }
      if (ok) {
        size_t nid = npts++;
        pts[nid] = (Pt2){cx, cy};
        active[nact++] = nid;
        grid[gy * gn + gx] = (int32_t)nid;
        found = 1; break;
      }
    }
    if (!found) active[ai] = active[--nact];
  }
  double s = 0.0;
  for (size_t i = 0; i < npts; i++) s += pts[i].x + pts[i].y;
  free(grid); free(pts); free(active);
  *out_n = (uint64_t)npts; *out_s = s;
}

static void bridson_3d(double dom, double radius, size_t k_try, uint64_t seed,
                       uint64_t *restrict out_n, double *restrict out_s) {
  double cell = radius * 0.5773502691896257;
  size_t gn = (size_t)round_nearest_i64(dom / cell + 1.0);
  size_t g3 = gn * gn * gn;
  int32_t *grid = (int32_t *)malloc(g3 * sizeof(int32_t));
  for (size_t i = 0; i < g3; i++) grid[i] = -1;
  Pt3 *pts = (Pt3 *)malloc(g3 * sizeof(Pt3));
  size_t *active = (size_t *)malloc(g3 * sizeof(size_t));
  double r2 = radius * radius;
  uint64_t rng = splitmix64(seed);
  Pt3 p0 = {rand_u01(rng) * dom, rand_u01(splitmix64(rng)) * dom, rand_u01(splitmix64(rng + 1)) * dom};
  size_t npts = 1, nact = 1;
  pts[0] = p0; active[0] = 0;
  grid[(floor_usize(p0.z / cell, gn) * gn + floor_usize(p0.y / cell, gn)) * gn + floor_usize(p0.x / cell, gn)] = 0;
  while (nact > 0) {
    rng = splitmix64(rng);
    size_t ai = (size_t)(rng % (uint64_t)nact);
    Pt3 base = pts[active[ai]];
    int found = 0;
    for (size_t t = 0; t < k_try; t++) {
      rng = splitmix64(rng); double u = rand_u01(rng) * 2.0 - 1.0;
      rng = splitmix64(rng); double phi = rand_u01(rng) * TWO_PI;
      rng = splitmix64(rng); double rad = radius * (1.0 + rand_u01(rng));
      double s = sqrt(1.0 - u * u);
      double cx = base.x + rad * s * cos(phi), cy = base.y + rad * s * sin(phi), cz = base.z + rad * u;
      if (cx < 0.0 || cx >= dom || cy < 0.0 || cy >= dom || cz < 0.0 || cz >= dom) continue;
      size_t gx = floor_usize(cx / cell, gn), gy = floor_usize(cy / cell, gn), gz = floor_usize(cz / cell, gn);
      size_t z0 = gz >= 2 ? gz - 2 : 0, z1 = gz + 2 < gn ? gz + 2 : gn - 1;
      size_t y0 = gy >= 2 ? gy - 2 : 0, y1 = gy + 2 < gn ? gy + 2 : gn - 1;
      size_t x0 = gx >= 2 ? gx - 2 : 0, x1 = gx + 2 < gn ? gx + 2 : gn - 1;
      int ok = 1;
      for (size_t nz = z0; nz <= z1 && ok; nz++)
        for (size_t ny = y0; ny <= y1 && ok; ny++) {
          size_t row = (nz * gn + ny) * gn;
          for (size_t nx = x0; nx <= x1; nx++) {
            int32_t id = grid[row + nx];
            if (id >= 0) {
              double dx = pts[id].x - cx, dy = pts[id].y - cy, dz = pts[id].z - cz;
              if (dx * dx + dy * dy + dz * dz < r2) { ok = 0; break; }
            }
          }
        }
      if (ok) {
        size_t nid = npts++;
        pts[nid] = (Pt3){cx, cy, cz};
        active[nact++] = nid;
        grid[(gz * gn + gy) * gn + gx] = (int32_t)nid;
        found = 1; break;
      }
    }
    if (!found) active[ai] = active[--nact];
  }
  double s = 0.0;
  for (size_t i = 0; i < npts; i++) s += pts[i].x + pts[i].y + pts[i].z;
  free(grid); free(pts); free(active);
  *out_n = (uint64_t)npts; *out_s = s;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t n2, n3; double s2, s3;
  bridson_2d(100.0, 0.72, 24, 0xb05372d0ULL, &n2, &s2);
  bridson_3d(24.0, 1.35, 24, 0xb05373d0ULL, &n3, &s3);
  uint64_t q2 = (uint64_t)round_nearest_i64(s2 * 10.0);
  uint64_t q3 = (uint64_t)round_nearest_i64(s3 * 10.0);
  uint64_t checksum = ((n2 * 131ULL + n3) * 0x9e3779b97f4a7c15ULL) ^ q2 ^ (q3 << 12);
  uint64_t t1 = clock_ns();
  printf("RESULT b0266_bridson_poisson_disk checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
