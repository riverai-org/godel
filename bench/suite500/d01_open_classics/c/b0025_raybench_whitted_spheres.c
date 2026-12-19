#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 01 (`b0025_raybench_whitted_spheres`): Whitted Reflective Sphere Ray Tracer. */

enum {
  WIDTH = 480,
  HEIGHT = 360,
  NUM_SPHERES = 10,
  MAX_BOUNCES = 3
};

static const double T_INF = 1000000.0;
static const double EPS = 0.0005;
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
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

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) {
  return (h ^ v) * FNV_PRIME;
}

static inline double clamp01(double x) {
  if (x < 0.0) return 0.0;
  if (x > 1.0) return 1.0;
  return x;
}

static inline uint64_t to_byte(double x) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  const double magic_f64 = f64_of_bits(magic_bits);
  double shifted = clamp01(x) * 255.0 + magic_f64;
  return (f64_to_bits(shifted) - magic_bits) & 255ULL;
}

static inline uint64_t floor_parity(double x) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  const double magic_f64 = f64_of_bits(magic_bits);
  double shifted = (x + 1024.0) + magic_f64;
  return (f64_to_bits(shifted) - magic_bits) & 1ULL;
}

typedef struct {
  double sx[NUM_SPHERES];
  double sy[NUM_SPHERES];
  double sz[NUM_SPHERES];
  double sr[NUM_SPHERES];
  double cr[NUM_SPHERES];
  double cg[NUM_SPHERES];
  double cb[NUM_SPHERES];
  double refl[NUM_SPHERES];
} Scene;

static void init_scene(Scene *restrict sc) {
  static const double xs[NUM_SPHERES] = {0.0, -1.75, 1.85, -0.75, 0.95, -2.6, 2.75, 0.1, -1.4, 1.5};
  static const double ys[NUM_SPHERES] = {0.15, -0.25, -0.15, -0.55, -0.6, 0.35, 0.45, 1.25, 0.95, 1.05};
  static const double zs[NUM_SPHERES] = {4.5, 5.2, 5.4, 3.3, 3.6, 7.2, 7.5, 6.2, 6.8, 6.6};
  static const double rs[NUM_SPHERES] = {1.15, 0.75, 0.85, 0.45, 0.40, 0.95, 0.90, 0.65, 0.55, 0.58};
  static const double rr[NUM_SPHERES] = {0.90, 0.25, 0.20, 0.95, 0.85, 0.65, 0.35, 0.90, 0.40, 0.80};
  static const double rg[NUM_SPHERES] = {0.25, 0.80, 0.45, 0.75, 0.30, 0.40, 0.85, 0.90, 0.65, 0.55};
  static const double rb[NUM_SPHERES] = {0.20, 0.35, 0.92, 0.25, 0.85, 0.90, 0.80, 0.30, 0.95, 0.25};
  static const double rf[NUM_SPHERES] = {0.45, 0.35, 0.40, 0.25, 0.30, 0.50, 0.45, 0.55, 0.30, 0.35};
  for (size_t i = 0; i < NUM_SPHERES; i++) {
    sc->sx[i] = xs[i];
    sc->sy[i] = ys[i];
    sc->sz[i] = zs[i];
    sc->sr[i] = rs[i];
    sc->cr[i] = rr[i];
    sc->cg[i] = rg[i];
    sc->cb[i] = rb[i];
    sc->refl[i] = rf[i];
  }
}

static size_t intersect_scene(double ox, double oy, double oz, double dx, double dy, double dz,
                              const Scene *restrict sc, double *restrict out_t) {
  double best_t = T_INF;
  size_t best_id = 11;
  for (size_t i = 0; i < NUM_SPHERES; i++) {
    double lx = ox - sc->sx[i];
    double ly = oy - sc->sy[i];
    double lz = oz - sc->sz[i];
    double b = lx * dx + ly * dy + lz * dz;
    double c = lx * lx + ly * ly + lz * lz - sc->sr[i] * sc->sr[i];
    double disc = b * b - c;
    if (disc > 0.0) {
      double sq = sqrt(disc);
      double t = -b - sq;
      if (t < EPS) {
        t = -b + sq;
      }
      if (t >= EPS && t < best_t) {
        best_t = t;
        best_id = i;
      }
    }
  }
  if (dy < -0.0001) {
    double tp = (-1.0 - oy) / dy;
    if (tp >= EPS && tp < best_t) {
      best_t = tp;
      best_id = 10;
    }
  }
  *out_t = best_t;
  return best_id;
}

static void shade_light(double px, double py, double pz, double nx, double ny, double nz,
                        double vx, double vy, double vz, double lx, double ly, double lz,
                        double lint, const Scene *restrict sc, double *restrict out_diff,
                        double *restrict out_spec) {
  double tx = lx - px;
  double ty = ly - py;
  double tz = lz - pz;
  double dist = sqrt(tx * tx + ty * ty + tz * tz);
  double inv_d = (dist != 0.0) ? (1.0 / dist) : 0.0;
  double ldx = tx * inv_d;
  double ldy = ty * inv_d;
  double ldz = tz * inv_d;
  double ndotl = nx * ldx + ny * ldy + nz * ldz;
  if (ndotl <= 0.0) {
    *out_diff = 0.0;
    *out_spec = 0.0;
    return;
  }
  double sh_t = T_INF;
  size_t sh_id = intersect_scene(px + nx * EPS, py + ny * EPS, pz + nz * EPS, ldx, ldy, ldz, sc,
                                 &sh_t);
  if (sh_id < 11 && sh_t < dist) {
    *out_diff = 0.0;
    *out_spec = 0.0;
    return;
  }
  double hx = ldx + vx;
  double hy = ldy + vy;
  double hz = ldz + vz;
  double hlen = sqrt(hx * hx + hy * hy + hz * hz);
  double hinv = (hlen != 0.0) ? (1.0 / hlen) : 0.0;
  double ndoth = nx * hx * hinv + ny * hy * hinv + nz * hz * hinv;
  double spec = 0.0;
  if (ndoth > 0.0) {
    double s2 = ndoth * ndoth;
    double s4 = s2 * s2;
    double s8 = s4 * s4;
    spec = s8 * s8 * 0.45 * lint;
  }
  *out_diff = ndotl * lint;
  *out_spec = spec;
}

static uint64_t trace_pixel(double dx, double dy, double dz, const Scene *restrict sc) {
  double ox = 0.0, oy = 0.45, oz = 0.0;
  double ar = 0.0, ag = 0.0, ab = 0.0;
  double atten = 1.0;
  for (size_t bounce = 0; bounce < MAX_BOUNCES; bounce++) {
    double ht = T_INF;
    size_t hid = intersect_scene(ox, oy, oz, dx, dy, dz, sc, &ht);
    if (hid == 11) {
      double sky = clamp01(dy * 0.5 + 0.5);
      ar += atten * (0.15 + 0.35 * (1.0 - sky));
      ag += atten * (0.25 + 0.45 * (1.0 - sky));
      ab += atten * (0.45 + 0.50 * sky);
      break;
    }
    double px = ox + dx * ht;
    double py = oy + dy * ht;
    double pz = oz + dz * ht;
    double nx = 0.0, ny = 1.0, nz = 0.0;
    double mr = 0.75, mg = 0.75, mb = 0.72, kr = 0.25;
    if (hid < NUM_SPHERES) {
      double inv_r = 1.0 / sc->sr[hid];
      nx = (px - sc->sx[hid]) * inv_r;
      ny = (py - sc->sy[hid]) * inv_r;
      nz = (pz - sc->sz[hid]) * inv_r;
      mr = sc->cr[hid];
      mg = sc->cg[hid];
      mb = sc->cb[hid];
      kr = sc->refl[hid];
    } else {
      if ((floor_parity(px) ^ floor_parity(pz)) == 0ULL) {
        mr = 0.85;
        mg = 0.82;
        mb = 0.78;
      } else {
        mr = 0.18;
        mg = 0.22;
        mb = 0.28;
      }
    }
    double d1 = 0.0, sp1 = 0.0, d2 = 0.0, sp2 = 0.0;
    shade_light(px, py, pz, nx, ny, nz, -dx, -dy, -dz, -4.5, 6.0, 1.5, 0.85, sc, &d1, &sp1);
    shade_light(px, py, pz, nx, ny, nz, -dx, -dy, -dz, 5.0, 4.5, 2.5, 0.55, sc, &d2, &sp2);
    double diff = 0.14 + d1 + d2;
    double spec = sp1 + sp2;
    double local_w = atten * (1.0 - kr);
    ar += local_w * (mr * diff + spec);
    ag += local_w * (mg * diff + spec);
    ab += local_w * (mb * diff + spec);
    atten *= kr;
    double ddotn = dx * nx + dy * ny + dz * nz;
    dx -= 2.0 * ddotn * nx;
    dy -= 2.0 * ddotn * ny;
    dz -= 2.0 * ddotn * nz;
    ox = px + nx * EPS;
    oy = py + ny * EPS;
    oz = pz + nz * EPS;
  }
  return (to_byte(ar) << 16) | (to_byte(ag) << 8) | to_byte(ab);
}

int main(void) {
  Scene sc;
  init_scene(&sc);
  const double aspect = (double)WIDTH / (double)HEIGHT;
  const double inv_w = 2.0 / (double)WIDTH;
  const double inv_h = 2.0 / (double)HEIGHT;
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t py = 0; py < HEIGHT; py++) {
    double ndc_y = 1.0 - ((double)py + 0.5) * inv_h;
    for (size_t px = 0; px < WIDTH; px++) {
      double ndc_x = (((double)px + 0.5) * inv_w - 1.0) * aspect;
      const double rz = 1.65;
      double inv_len = 1.0 / sqrt(ndc_x * ndc_x + ndc_y * ndc_y + rz * rz);
      uint64_t rgb = trace_pixel(ndc_x * inv_len, ndc_y * inv_len, rz * inv_len, &sc);
      h = fnv_u64(h, rgb);
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0025_raybench_whitted_spheres checksum=%llu ns=%llu\n", (unsigned long long)h,
         (unsigned long long)(t1 - t0));
  return 0;
}
