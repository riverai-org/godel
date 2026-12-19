#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_NODES = 900 };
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

static inline int64_t round_nearest_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = x + f64_of_bits(mb);
  return (int64_t)(f64_to_bits(sh) - mb);
}

static inline uint64_t quantize(double v, double scale) {
  return (uint64_t)round_nearest_i64(v * scale);
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline double rand_u01(uint64_t rng) {
  return (double)(int64_t)((rng >> 11) & 1048575ULL) * 0.00000095367431640625;
}

typedef struct { double x, y, r2; } Circle;
typedef struct { double x, y; size_t parent; double cost; } RrtNode;

static inline bool segment_free(double ax, double ay, double bx, double by,
                                const Circle *restrict obs, size_t n_obs) {
  double vx = bx - ax, vy = by - ay;
  double len2 = vx * vx + vy * vy;
  double inv = len2 > 1.0e-12 ? 1.0 / len2 : 0.0;
  for (size_t i = 0; i < n_obs; i++) {
    Circle c = obs[i];
    double t = ((c.x - ax) * vx + (c.y - ay) * vy) * inv;
    if (t < 0.0) t = 0.0;
    else if (t > 1.0) t = 1.0;
    double dx = ax + t * vx - c.x, dy = ay + t * vy - c.y;
    if (dx * dx + dy * dy <= c.r2) return false;
  }
  return true;
}

static double run_rrt_star(const Circle *restrict obs, size_t n_obs, RrtNode *restrict nodes,
                           size_t *restrict near_idx, size_t max_iters, uint64_t seed,
                           size_t *restrict nn_out, uint64_t *restrict rw_out) {
  nodes[0] = (RrtNode){4.0, 4.0, 0, 0.0};
  size_t n_nodes = 1;
  uint64_t rng = seed, rewires = 0;
  const double step_len = 5.5, near_r2 = 121.0;
  double best_goal = 1.0e9;
  for (size_t it = 0; it < max_iters && n_nodes < MAX_NODES; it++) {
    double sx = 96.0, sy = 96.0;
    if ((it % 10) != 9) {
      rng = splitmix64(rng); sx = 2.0 + rand_u01(rng) * 96.0;
      rng = splitmix64(rng); sy = 2.0 + rand_u01(rng) * 96.0;
    }
    size_t best_i = 0;
    double best_d2 = 1.0e30;
    for (size_t i = 0; i < n_nodes; i++) {
      double dx = nodes[i].x - sx, dy = nodes[i].y - sy;
      double d2 = dx * dx + dy * dy;
      if (d2 < best_d2) { best_d2 = d2; best_i = i; }
    }
    double dist = sqrt(best_d2);
    if (dist < 1.0e-6) continue;
    double scale = dist > step_len ? step_len / dist : 1.0;
    double nx = nodes[best_i].x + (sx - nodes[best_i].x) * scale;
    double ny = nodes[best_i].y + (sy - nodes[best_i].y) * scale;
    if (!segment_free(nodes[best_i].x, nodes[best_i].y, nx, ny, obs, n_obs)) continue;
    size_t n_near = 0, best_par = best_i;
    double best_cost = nodes[best_i].cost + (dist > step_len ? step_len : dist);
    for (size_t i = 0; i < n_nodes; i++) {
      double dx = nodes[i].x - nx, dy = nodes[i].y - ny;
      double d2 = dx * dx + dy * dy;
      if (d2 <= near_r2) {
        near_idx[n_near++] = i;
        double cand_c = nodes[i].cost + sqrt(d2);
        if (cand_c < best_cost - 1.0e-9 && segment_free(nodes[i].x, nodes[i].y, nx, ny, obs, n_obs)) {
          best_cost = cand_c;
          best_par = i;
        }
      }
    }
    size_t new_id = n_nodes++;
    nodes[new_id] = (RrtNode){nx, ny, best_par, best_cost};
    for (size_t k = 0; k < n_near; k++) {
      size_t ni = near_idx[k];
      if (ni == best_par) continue;
      double dx = nodes[ni].x - nx, dy = nodes[ni].y - ny;
      double cand_c = best_cost + sqrt(dx * dx + dy * dy);
      if (cand_c < nodes[ni].cost - 1.0e-9 && segment_free(nx, ny, nodes[ni].x, nodes[ni].y, obs, n_obs)) {
        nodes[ni].parent = new_id;
        nodes[ni].cost = cand_c;
        rewires++;
      }
    }
    double gdx = nx - 96.0, gdy = ny - 96.0, gd = sqrt(gdx * gdx + gdy * gdy);
    if (gd <= 8.0 && segment_free(nx, ny, 96.0, 96.0, obs, n_obs) && best_cost + gd < best_goal)
      best_goal = best_cost + gd;
  }
  *nn_out = n_nodes;
  *rw_out = rewires;
  return best_goal;
}

static uint64_t run_rrt_bench(size_t trials) {
  Circle obs[18];
  RrtNode nodes[MAX_NODES];
  size_t near_idx[MAX_NODES];
  uint64_t rng = 0x930077757a000030ULL, h = FNV_OFFSET;
  for (size_t t = 0; t < trials; t++) {
    for (size_t i = 0; i < 18; i++) {
      rng = splitmix64(rng); double cx = 18.0 + rand_u01(rng) * 64.0;
      rng = splitmix64(rng); double cy = 18.0 + rand_u01(rng) * 64.0;
      rng = splitmix64(rng); double rad = 3.5 + rand_u01(rng) * 5.0;
      obs[i] = (Circle){cx, cy, rad * rad};
    }
    size_t nn = 0;
    uint64_t rw = 0;
    double cost = run_rrt_star(obs, 18, nodes, near_idx, 900,
                               0x930a0001ULL + (uint64_t)t * 0x9e3779b97f4a7c15ULL, &nn, &rw);
    h = fnv_u64(h, quantize(cost, 100.0));
    h = fnv_u64(h, (((uint64_t)nn) << 24) ^ rw);
  }
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_rrt_bench(10);
  uint64_t t1 = clock_ns();
  printf("RESULT b0467_rrt_star_cspace checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
