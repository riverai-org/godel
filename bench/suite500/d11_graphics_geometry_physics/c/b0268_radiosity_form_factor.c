#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PI 3.141592653589793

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

typedef struct { double x, y, z; } Vec3;
typedef struct {
  Vec3 pos, nrm;
  double area, rho_r, rho_g, rho_b;
  double rad_r, rad_g, rad_b, unshot_r, unshot_g, unshot_b;
} Patch;

static inline Vec3 v3_sub(Vec3 a, Vec3 b) { return (Vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline double v3_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

static void add_wall(Patch *restrict patches, size_t *restrict np, size_t grid,
                     Vec3 o, Vec3 u_ax, Vec3 v_ax, Vec3 nrm,
                     double rr, double rg, double rb, int is_ceil) {
  double step = 2.0 / (double)grid, area = step * step;
  for (size_t j = 0; j < grid; j++) {
    double v = ((double)j + 0.5) * step;
    for (size_t i = 0; i < grid; i++) {
      double u = ((double)i + 0.5) * step;
      Vec3 p = {o.x + u_ax.x * u + v_ax.x * v, o.y + u_ax.y * u + v_ax.y * v, o.z + u_ax.z * u + v_ax.z * v};
      int emit = is_ceil && i >= grid / 3 && i < (grid * 2) / 3 && j >= grid / 3 && j < (grid * 2) / 3;
      double er = emit ? 12.0 : 0.0, eg = emit ? 10.5 : 0.0, eb = emit ? 8.5 : 0.0;
      patches[(*np)++] = (Patch){p, nrm, area, rr, rg, rb, er, eg, eb, er, eg, eb};
    }
  }
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t grid = 16, cap = grid * grid * 6;
  Patch *patches = (Patch *)malloc(cap * sizeof(Patch));
  size_t n = 0;
  add_wall(patches, &n, grid, (Vec3){-1,-1,-1}, (Vec3){1,0,0}, (Vec3){0,0,1}, (Vec3){0,1,0}, 0.72, 0.70, 0.66, 0);
  add_wall(patches, &n, grid, (Vec3){-1,1,-1},  (Vec3){1,0,0}, (Vec3){0,0,1}, (Vec3){0,-1,0}, 0.75, 0.75, 0.75, 1);
  add_wall(patches, &n, grid, (Vec3){-1,-1,-1}, (Vec3){0,1,0}, (Vec3){0,0,1}, (Vec3){1,0,0}, 0.76, 0.22, 0.20, 0);
  add_wall(patches, &n, grid, (Vec3){1,-1,-1},  (Vec3){0,1,0}, (Vec3){0,0,1}, (Vec3){-1,0,0}, 0.22, 0.68, 0.28, 0);
  add_wall(patches, &n, grid, (Vec3){-1,-1,1},  (Vec3){1,0,0}, (Vec3){0,1,0}, (Vec3){0,0,-1}, 0.72, 0.72, 0.74, 0);
  add_wall(patches, &n, grid, (Vec3){-1,-1,-1}, (Vec3){1,0,0}, (Vec3){0,1,0}, (Vec3){0,0,1}, 0.65, 0.68, 0.76, 0);
  for (size_t b = 0; b < 600; b++) {
    size_t best_i = 0;
    double best_e = -1.0;
    for (size_t i = 0; i < n; i++) {
      double e = (patches[i].unshot_r + patches[i].unshot_g + patches[i].unshot_b) * patches[i].area;
      if (e > best_e) { best_e = e; best_i = i; }
    }
    if (best_e < 1.0e-6) break;
    Patch src = patches[best_i];
    patches[best_i].unshot_r = 0.0; patches[best_i].unshot_g = 0.0; patches[best_i].unshot_b = 0.0;
    for (size_t j = 0; j < n; j++) {
      if (j == best_i) continue;
      Patch *dst = &patches[j];
      Vec3 d = v3_sub(dst->pos, src.pos);
      double r2 = v3_dot(d, d);
      if (r2 < 1.0e-6) continue;
      double inv_r = 1.0 / sqrt(r2);
      double cs = v3_dot(src.nrm, d) * inv_r, cd = -v3_dot(dst->nrm, d) * inv_r;
      if (cs > 0.0 && cd > 0.0) {
        double ff = (cs * cd * src.area) / (PI * r2 + src.area);
        double dr = dst->rho_r * src.unshot_r * ff;
        double dg = dst->rho_g * src.unshot_g * ff;
        double db = dst->rho_b * src.unshot_b * ff;
        dst->rad_r += dr; dst->rad_g += dg; dst->rad_b += db;
        dst->unshot_r += dr; dst->unshot_g += dg; dst->unshot_b += db;
      }
    }
  }
  double rr = 0.0, rg = 0.0, rb = 0.0;
  for (size_t i = 0; i < n; i++) {
    rr += patches[i].rad_r * patches[i].area;
    rg += patches[i].rad_g * patches[i].area;
    rb += patches[i].rad_b * patches[i].area;
  }
  uint64_t qr = (uint64_t)round_nearest_i64(rr * 1000.0);
  uint64_t qg = (uint64_t)round_nearest_i64(rg * 1000.0);
  uint64_t qb = (uint64_t)round_nearest_i64(rb * 1000.0);
  uint64_t checksum = (qr * 0x9e3779b97f4a7c15ULL) ^ (qg * 131ULL) ^ qb;
  uint64_t t1 = clock_ns();
  printf("RESULT b0268_radiosity_form_factor checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(patches);
  return 0;
}
