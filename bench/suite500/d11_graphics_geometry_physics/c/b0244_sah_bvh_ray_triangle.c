#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define INF 1.0e30
#define BINS 8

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

static inline double fmin_d(double a, double b) { return a < b ? a : b; }
static inline double fmax_d(double a, double b) { return a > b ? a : b; }
static inline double fabs_d(double a) { return a < 0.0 ? -a : a; }
static inline double fdiv_d(double a, double b) { return b != 0.0 ? a / b : 0.0; }

typedef struct { double x, y, z; } Vec3;
typedef struct { Vec3 lo, hi; } Aabb;
typedef struct { Vec3 v0, e1, e2, centroid; Aabb bbox; } Tri;
typedef struct { Aabb bbox; uint32_t left, first, count; } BvhNode;

static inline Vec3 v3_sub(Vec3 a, Vec3 b) { return (Vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec3 v3_scale(Vec3 a, double s) { return (Vec3){a.x * s, a.y * s, a.z * s}; }
static inline double v3_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 v3_cross(Vec3 a, Vec3 b) {
  return (Vec3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline Vec3 v3_min(Vec3 a, Vec3 b) { return (Vec3){fmin_d(a.x, b.x), fmin_d(a.y, b.y), fmin_d(a.z, b.z)}; }
static inline Vec3 v3_max(Vec3 a, Vec3 b) { return (Vec3){fmax_d(a.x, b.x), fmax_d(a.y, b.y), fmax_d(a.z, b.z)}; }
static inline double v3_axis(Vec3 a, size_t ax) { return ax == 0 ? a.x : (ax == 1 ? a.y : a.z); }
static inline Vec3 v3_norm(Vec3 a) { return v3_scale(a, fdiv_d(1.0, sqrt(v3_dot(a, a)))); }

static inline Aabb aabb_empty(void) { return (Aabb){{INF, INF, INF}, {-INF, -INF, -INF}}; }
static inline Aabb aabb_grow(Aabb b, Vec3 p) { return (Aabb){v3_min(b.lo, p), v3_max(b.hi, p)}; }
static inline Aabb aabb_merge(Aabb a, Aabb b) { return (Aabb){v3_min(a.lo, b.lo), v3_max(a.hi, b.hi)}; }
static inline double aabb_area(Aabb b) {
  Vec3 d = v3_sub(b.hi, b.lo);
  if (d.x < 0.0 || d.y < 0.0 || d.z < 0.0) return 0.0;
  return 2.0 * (d.x * d.y + d.y * d.z + d.z * d.x);
}
static inline int aabb_hit(Aabb b, Vec3 orig, Vec3 inv_d, double tmax) {
  double tx0 = (b.lo.x - orig.x) * inv_d.x, tx1 = (b.hi.x - orig.x) * inv_d.x;
  double tmin = fmax_d(0.0, fmin_d(tx0, tx1)), tmax0 = fmin_d(tmax, fmax_d(tx0, tx1));
  double ty0 = (b.lo.y - orig.y) * inv_d.y, ty1 = (b.hi.y - orig.y) * inv_d.y;
  tmin = fmax_d(tmin, fmin_d(ty0, ty1)); tmax0 = fmin_d(tmax0, fmax_d(ty0, ty1));
  double tz0 = (b.lo.z - orig.z) * inv_d.z, tz1 = (b.hi.z - orig.z) * inv_d.z;
  tmin = fmax_d(tmin, fmin_d(tz0, tz1)); tmax0 = fmin_d(tmax0, fmax_d(tz0, tz1));
  return tmax0 >= tmin;
}

typedef struct {
  Tri *tris;
  uint32_t *order;
  BvhNode *nodes;
  size_t n_tris;
  size_t n_nodes;
} Bvh;

static void bvh_update_bounds(Bvh *restrict bvh, size_t idx) {
  BvhNode *nd = &bvh->nodes[idx];
  Aabb bb = aabb_empty();
  for (size_t i = 0; i < nd->count; i++) {
    bb = aabb_merge(bb, bvh->tris[bvh->order[nd->first + i]].bbox);
  }
  nd->bbox = bb;
}

static void bvh_subdivide(Bvh *restrict bvh, size_t idx) {
  BvhNode nd = bvh->nodes[idx];
  size_t count = nd.count;
  if (count <= 4) return;
  size_t first = nd.first;
  size_t best_axis = 0;
  double best_pos = 0.0, best_cost = INF;
  Vec3 c_lo = {INF, INF, INF}, c_hi = {-INF, -INF, -INF};
  for (size_t i = 0; i < count; i++) {
    Vec3 c = bvh->tris[bvh->order[first + i]].centroid;
    c_lo = v3_min(c_lo, c);
    c_hi = v3_max(c_hi, c);
  }
  Aabb bin_bb[BINS];
  uint32_t bin_cnt[BINS];
  double left_area[BINS];
  uint32_t left_cnt[BINS];
  for (size_t ax = 0; ax < 3; ax++) {
    double bmin = v3_axis(c_lo, ax), bmax = v3_axis(c_hi, ax);
    double span = bmax - bmin;
    if (span <= 1.0e-7) continue;
    for (size_t b = 0; b < BINS; b++) { bin_bb[b] = aabb_empty(); bin_cnt[b] = 0; }
    double scale = fdiv_d((double)BINS, span);
    for (size_t i = 0; i < count; i++) {
      Tri t = bvh->tris[bvh->order[first + i]];
      int64_t bi_raw = round_nearest_i64((v3_axis(t.centroid, ax) - bmin) * scale - 0.5);
      size_t bi = bi_raw < 0 ? 0 : (bi_raw >= BINS ? BINS - 1 : (size_t)bi_raw);
      bin_cnt[bi]++;
      bin_bb[bi] = aabb_merge(bin_bb[bi], t.bbox);
    }
    Aabb lbox = aabb_empty();
    uint32_t lsum = 0;
    for (size_t b = 0; b < BINS - 1; b++) {
      lsum += bin_cnt[b];
      lbox = aabb_merge(lbox, bin_bb[b]);
      left_cnt[b] = lsum;
      left_area[b] = aabb_area(lbox);
    }
    Aabb rbox = aabb_empty();
    uint32_t rsum = 0;
    for (size_t b = BINS - 1; b > 0; b--) {
      rsum += bin_cnt[b];
      rbox = aabb_merge(rbox, bin_bb[b]);
      size_t split = b - 1;
      uint32_t lc = left_cnt[split];
      if (lc > 0 && rsum > 0) {
        double cost = (double)lc * left_area[split] + (double)rsum * aabb_area(rbox);
        if (cost < best_cost) {
          best_cost = cost;
          best_axis = ax;
          best_pos = bmin + (double)(split + 1) * fdiv_d(span, (double)BINS);
        }
      }
    }
  }
  double parent_cost = (double)count * aabb_area(nd.bbox);
  if (best_cost >= parent_cost) return;
  size_t i = first, j = first + count - 1;
  while (i <= j) {
    if (v3_axis(bvh->tris[bvh->order[i]].centroid, best_axis) < best_pos) {
      i++;
    } else {
      uint32_t tmp = bvh->order[i];
      bvh->order[i] = bvh->order[j];
      bvh->order[j] = tmp;
      if (j == 0) break;
      j--;
    }
  }
  size_t left_count = i - first;
  if (left_count == 0 || left_count == count) return;
  size_t left_idx = bvh->n_nodes;
  bvh->nodes[left_idx] = (BvhNode){aabb_empty(), 0, (uint32_t)first, (uint32_t)left_count};
  bvh->nodes[left_idx + 1] = (BvhNode){aabb_empty(), 0, (uint32_t)i, (uint32_t)(count - left_count)};
  bvh->n_nodes += 2;
  bvh->nodes[idx].left = (uint32_t)left_idx;
  bvh->nodes[idx].count = 0;
  bvh_update_bounds(bvh, left_idx);
  bvh_update_bounds(bvh, left_idx + 1);
  bvh_subdivide(bvh, left_idx);
  bvh_subdivide(bvh, left_idx + 1);
}

static void bvh_intersect(const Bvh *restrict bvh, Vec3 orig, Vec3 dir,
                          uint32_t *restrict stack, double *restrict out_t,
                          uint32_t *restrict out_id) {
  Vec3 inv_d = {
      fdiv_d(1.0, fabs_d(dir.x) > 1.0e-12 ? dir.x : 1.0e-12),
      fdiv_d(1.0, fabs_d(dir.y) > 1.0e-12 ? dir.y : 1.0e-12),
      fdiv_d(1.0, fabs_d(dir.z) > 1.0e-12 ? dir.z : 1.0e-12),
  };
  double best_t = INF;
  uint32_t best_id = 0xffffffffU;
  size_t sp = 0;
  if (aabb_hit(bvh->nodes[0].bbox, orig, inv_d, best_t)) stack[sp++] = 0;
  while (sp > 0) {
    BvhNode nd = bvh->nodes[stack[--sp]];
    if (nd.count > 0) {
      for (size_t k = 0; k < nd.count; k++) {
        uint32_t tid = bvh->order[nd.first + k];
        Tri t = bvh->tris[tid];
        Vec3 pvec = v3_cross(dir, t.e2);
        double det = v3_dot(t.e1, pvec);
        if (fabs_d(det) > 1.0e-9) {
          double inv_det = 1.0 / det;
          Vec3 tvec = v3_sub(orig, t.v0);
          double u = v3_dot(tvec, pvec) * inv_det;
          if (u >= 0.0 && u <= 1.0) {
            Vec3 qvec = v3_cross(tvec, t.e1);
            double v = v3_dot(dir, qvec) * inv_det;
            if (v >= 0.0 && u + v <= 1.0) {
              double dist = v3_dot(t.e2, qvec) * inv_det;
              if (dist > 1.0e-5 && dist < best_t) {
                best_t = dist;
                best_id = tid;
              }
            }
          }
        }
      }
    } else {
      size_t l = nd.left, r = l + 1;
      if (sp + 2 <= 64) {
        if (aabb_hit(bvh->nodes[l].bbox, orig, inv_d, best_t)) stack[sp++] = (uint32_t)l;
        if (aabb_hit(bvh->nodes[r].bbox, orig, inv_d, best_t)) stack[sp++] = (uint32_t)r;
      }
    }
  }
  *out_t = best_t;
  *out_id = best_id;
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t n_tris = 768;
  Tri *tris = (Tri *)malloc(n_tris * sizeof(Tri));
  uint32_t *order = (uint32_t *)malloc(n_tris * sizeof(uint32_t));
  BvhNode *nodes = (BvhNode *)malloc((n_tris * 2 + 2) * sizeof(BvhNode));
  uint64_t rng = 0x51a7b0501ULL;
  for (size_t i = 0; i < n_tris; i++) {
    rng = splitmix64(rng); double cx = rand_u01(rng) * 16.0 - 8.0;
    rng = splitmix64(rng); double cy = rand_u01(rng) * 16.0 - 8.0;
    rng = splitmix64(rng); double cz = rand_u01(rng) * 12.0 + 4.0;
    rng = splitmix64(rng); double s1 = rand_u01(rng) * 0.9 + 0.35;
    rng = splitmix64(rng); double s2 = rand_u01(rng) * 0.9 + 0.35;
    rng = splitmix64(rng); double t1 = rand_u01(rng) * 0.8 - 0.4;
    Vec3 v0 = {cx, cy, cz};
    Vec3 v1 = {cx + s1, cy + t1, cz + 0.25 * s2};
    Vec3 v2 = {cx - 0.3 * s1, cy + s2, cz - 0.2 * s1};
    Vec3 cent = {(v0.x + v1.x + v2.x) * 0.3333333333333333,
                 (v0.y + v1.y + v2.y) * 0.3333333333333333,
                 (v0.z + v1.z + v2.z) * 0.3333333333333333};
    Aabb bb = aabb_grow(aabb_grow(aabb_grow(aabb_empty(), v0), v1), v2);
    tris[i] = (Tri){v0, v3_sub(v1, v0), v3_sub(v2, v0), cent, bb};
    order[i] = (uint32_t)i;
  }
  Bvh bvh = {tris, order, nodes, n_tris, 1};
  nodes[0] = (BvhNode){aabb_empty(), 0, 0, (uint32_t)n_tris};
  bvh_update_bounds(&bvh, 0);
  bvh_subdivide(&bvh, 0);

  uint32_t stack[64];
  uint64_t acc = 0xcbf29ce484222325ULL;
  const size_t width = 128, height = 128;
  double inv_w = 1.0 / (double)width, inv_h = 1.0 / (double)height;
  Vec3 orig = {0.0, 0.0, -6.0};
  for (size_t py = 0; py < height; py++) {
    double ny = ((double)py + 0.5) * inv_h * 2.0 - 1.0;
    for (size_t px = 0; px < width; px++) {
      double nx = ((double)px + 0.5) * inv_w * 2.0 - 1.0;
      Vec3 dir = v3_norm((Vec3){nx * 0.9, ny * 0.9, 1.0});
      double t; uint32_t id;
      bvh_intersect(&bvh, orig, dir, stack, &t, &id);
      if (id != 0xffffffffU) {
        uint64_t qt = (uint64_t)round_nearest_i64(t * 1000.0);
        acc = (acc ^ (qt + (uint64_t)id * 131ULL)) * 0x100000001b3ULL;
      }
    }
  }
  uint64_t checksum = (acc ^ (uint64_t)bvh.n_nodes) * 0x9e3779b97f4a7c15ULL;
  uint64_t t1 = clock_ns();
  printf("RESULT b0244_sah_bvh_ray_triangle checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(tris); free(order); free(nodes);
  return 0;
}
