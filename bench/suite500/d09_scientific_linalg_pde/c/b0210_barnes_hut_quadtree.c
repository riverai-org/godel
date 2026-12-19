#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NB = 1024, MAX_NODES = 12288, STEPS = 20, NONE = 1000000 };
static const double THETA2 = 0.3025, SOFT2 = 0.0025;
static const double PI_VAL = 3.14159265358979323846;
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

static inline uint64_t quantize_e4(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  double sh = v * 10000.0 + f64_of_bits(magic_bits);
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static void init_galaxy(double *restrict bx, double *restrict by,
                        double *restrict vx, double *restrict vy,
                        double *restrict bm, size_t nb) {
  uint64_t rng = 0x427ba00e00000001ULL;
  for (size_t i = 0; i < nb; i++) {
    rng = splitmix64(rng);
    double u = (double)(rng & 65535ULL) / 65536.0;
    rng = splitmix64(rng);
    double ang = ((double)(rng & 65535ULL) / 65536.0) * 2.0 * PI_VAL;
    double r = 0.08 + 0.95 * sqrt(u);
    bx[i] = r * cos(ang);
    by[i] = r * sin(ang);
    double v_tan = 0.55 / sqrt(r + 0.15);
    vx[i] = -v_tan * sin(ang);
    vy[i] = v_tan * cos(ang);
    rng = splitmix64(rng);
    bm[i] = 0.0008 + (double)(rng & 255ULL) * 0.000004;
  }
}

static inline void reset_node(double *restrict cx, double *restrict cy, double *restrict half,
                              double *restrict mass, double *restrict com_x, double *restrict com_y,
                              size_t *restrict child, size_t *restrict body, uint8_t *restrict is_leaf,
                              size_t idx, double x0, double y0, double h0) {
  cx[idx] = x0; cy[idx] = y0; half[idx] = h0;
  mass[idx] = 0.0; com_x[idx] = 0.0; com_y[idx] = 0.0;
  size_t c4 = idx * 4;
  child[c4] = NONE; child[c4 + 1] = NONE; child[c4 + 2] = NONE; child[c4 + 3] = NONE;
  body[idx] = NONE;
  is_leaf[idx] = 1;
}

static size_t insert_body(const double *restrict bx, const double *restrict by,
                          const double *restrict bm, double *restrict cx, double *restrict cy,
                          double *restrict half, double *restrict mass, double *restrict com_x,
                          double *restrict com_y, size_t *restrict child, size_t *restrict body,
                          uint8_t *restrict is_leaf, size_t bi, size_t nc, size_t max_nodes) {
  size_t cur = 0;
  double px = bx[bi], py = by[bi], pm = bm[bi];
  for (size_t depth = 0; depth < 24 && cur < max_nodes; depth++) {
    double old_m = mass[cur], new_m = old_m + pm;
    com_x[cur] = (com_x[cur] * old_m + px * pm) / new_m;
    com_y[cur] = (com_y[cur] * old_m + py * pm) / new_m;
    mass[cur] = new_m;
    if (is_leaf[cur]) {
      size_t existing = body[cur];
      if (existing == NONE) {
        body[cur] = bi;
        break;
      } else if (nc + 4 <= max_nodes && half[cur] > 1.0e-5) {
        is_leaf[cur] = 0;
        body[cur] = NONE;
        double hh = 0.5 * half[cur], x0 = cx[cur], y0 = cy[cur];
        for (size_t q = 0; q < 4; q++) {
          size_t ni = nc + q;
          double qx = ((q & 1) == 0) ? (x0 - hh) : (x0 + hh);
          double qy = ((q & 2) == 0) ? (y0 - hh) : (y0 + hh);
          reset_node(cx, cy, half, mass, com_x, com_y, child, body, is_leaf, ni, qx, qy, hh);
          child[cur * 4 + q] = ni;
        }
        nc += 4;
        double ex = bx[existing], ey = by[existing], em = bm[existing];
        size_t eq = (ex >= x0 ? 1 : 0) + (ey >= y0 ? 2 : 0);
        size_t ec = child[cur * 4 + eq];
        body[ec] = existing; mass[ec] = em; com_x[ec] = ex; com_y[ec] = ey;
        size_t nq = (px >= x0 ? 1 : 0) + (py >= y0 ? 2 : 0);
        cur = child[cur * 4 + nq];
      } else {
        break;
      }
    } else {
      size_t q = (px >= cx[cur] ? 1 : 0) + (py >= cy[cur] ? 2 : 0);
      cur = child[cur * 4 + q];
    }
  }
  return nc;
}

static void bh_force_body(const double *restrict bx, const double *restrict by,
                          const double *restrict half, const double *restrict mass,
                          const double *restrict com_x, const double *restrict com_y,
                          const size_t *restrict child, const size_t *restrict body,
                          const uint8_t *restrict is_leaf, size_t *restrict stack,
                          size_t bi, size_t nc, double *out_ax, double *out_ay) {
  double px = bx[bi], py = by[bi], ax = 0.0, ay = 0.0;
  stack[0] = 0;
  size_t sp = 1;
  for (size_t steps = 0; sp > 0 && steps < 2048; steps++) {
    size_t nd = stack[--sp];
    if (nd < nc && mass[nd] > 0.0) {
      if (is_leaf[nd]) {
        if (body[nd] != bi) {
          double dx = com_x[nd] - px, dy = com_y[nd] - py;
          double r2 = dx * dx + dy * dy + SOFT2;
          double inv_r3 = mass[nd] / (r2 * sqrt(r2));
          ax += dx * inv_r3; ay += dy * inv_r3;
        }
      } else {
        double dx = com_x[nd] - px, dy = com_y[nd] - py;
        double d2 = dx * dx + dy * dy + SOFT2;
        double side = 2.0 * half[nd];
        if (side * side < THETA2 * d2) {
          double inv_r3 = mass[nd] / (d2 * sqrt(d2));
          ax += dx * inv_r3; ay += dy * inv_r3;
        } else {
          size_t c4 = nd * 4;
          for (size_t q = 0; q < 4; q++) {
            size_t ch = child[c4 + q];
            if (ch < nc && mass[ch] > 0.0 && sp < 64) stack[sp++] = ch;
          }
        }
      }
    }
  }
  *out_ax = ax; *out_ay = ay;
}

int main(void) {
  double *bx = (double *)calloc(NB, sizeof(double));
  double *by = (double *)calloc(NB, sizeof(double));
  double *vx = (double *)calloc(NB, sizeof(double));
  double *vy = (double *)calloc(NB, sizeof(double));
  double *bm = (double *)calloc(NB, sizeof(double));
  double *ax_v = (double *)calloc(NB, sizeof(double));
  double *ay_v = (double *)calloc(NB, sizeof(double));
  double *cx = (double *)calloc(MAX_NODES, sizeof(double));
  double *cy = (double *)calloc(MAX_NODES, sizeof(double));
  double *half = (double *)calloc(MAX_NODES, sizeof(double));
  double *mass = (double *)calloc(MAX_NODES, sizeof(double));
  double *com_x = (double *)calloc(MAX_NODES, sizeof(double));
  double *com_y = (double *)calloc(MAX_NODES, sizeof(double));
  size_t *child = (size_t *)calloc(MAX_NODES * 4, sizeof(size_t));
  size_t *body = (size_t *)calloc(MAX_NODES, sizeof(size_t));
  uint8_t *is_leaf = (uint8_t *)calloc(MAX_NODES, sizeof(uint8_t));
  size_t stack[64];
  const double dt = 0.02;
  uint64_t t0 = clock_ns();
  init_galaxy(bx, by, vx, vy, bm, NB);
  for (size_t s = 0; s < STEPS; s++) {
    double bmax = 0.5;
    for (size_t i = 0; i < NB; i++) {
      double ax = fabs(bx[i]), ay = fabs(by[i]);
      if (ax > bmax) bmax = ax;
      if (ay > bmax) bmax = ay;
    }
    reset_node(cx, cy, half, mass, com_x, com_y, child, body, is_leaf, 0, 0.0, 0.0, bmax * 1.05);
    size_t nc = 1;
    for (size_t i = 0; i < NB; i++) {
      nc = insert_body(bx, by, bm, cx, cy, half, mass, com_x, com_y, child, body, is_leaf, i, nc, MAX_NODES);
    }
    for (size_t i = 0; i < NB; i++) {
      bh_force_body(bx, by, half, mass, com_x, com_y, child, body, is_leaf, stack, i, nc, &ax_v[i], &ay_v[i]);
    }
    for (size_t i = 0; i < NB; i++) {
      vx[i] += dt * ax_v[i]; vy[i] += dt * ay_v[i];
      bx[i] += dt * vx[i]; by[i] += dt * vy[i];
    }
  }
  double ke = 0.0;
  for (size_t i = 0; i < NB; i++) ke += 0.5 * bm[i] * (vx[i] * vx[i] + vy[i] * vy[i]);
  uint64_t h = fnv_u64(FNV_OFFSET, quantize_e4(ke * 100.0));
  for (size_t i = 0; i < NB; i += 17) {
    h = fnv_u64(h, quantize_e4(bx[i]));
    h = fnv_u64(h, quantize_e4(by[i]));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0210_barnes_hut_quadtree checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(bx); free(by); free(vx); free(vy); free(bm); free(ax_v); free(ay_v);
  free(cx); free(cy); free(half); free(mass); free(com_x); free(com_y);
  free(child); free(body); free(is_leaf);
  return 0;
}
