#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { FANOUT = 8 };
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

typedef struct {
  double x0, y0, x1, y1;
  uint32_t id;
} Box2;

typedef struct {
  Box2 mbr;
  size_t start, count;
  bool is_leaf;
} RNode;

static inline bool box_intersects(Box2 a, Box2 b) {
  return a.x0 <= b.x1 && a.x1 >= b.x0 && a.y0 <= b.y1 && a.y1 >= b.y0;
}

static inline Box2 box_merge(Box2 a, Box2 b) {
  Box2 out = {a.x0 < b.x0 ? a.x0 : b.x0, a.y0 < b.y0 ? a.y0 : b.y0,
              a.x1 > b.x1 ? a.x1 : b.x1, a.y1 > b.y1 ? a.y1 : b.y1, 0};
  return out;
}

static inline double box_mindist2(Box2 b, double qx, double qy) {
  double dx = qx < b.x0 ? b.x0 - qx : (qx > b.x1 ? qx - b.x1 : 0.0);
  double dy = qy < b.y0 ? b.y0 - qy : (qy > b.y1 ? qy - b.y1 : 0.0);
  return dx * dx + dy * dy;
}

static inline bool box_less(Box2 a, Box2 b, bool by_x) {
  double ka = by_x ? 0.5 * (a.x0 + a.x1) : 0.5 * (a.y0 + a.y1);
  double kb = by_x ? 0.5 * (b.x0 + b.x1) : 0.5 * (b.y0 + b.y1);
  return ka != kb ? ka < kb : a.id < b.id;
}

static void sort_boxes(Box2 *restrict items, Box2 *restrict tmp, size_t lo, size_t hi, bool by_x) {
  size_t n = hi - lo;
  if (n <= 1) return;
  for (size_t width = 1; width < n; width *= 2) {
    size_t left = lo;
    while (left < hi) {
      size_t mid = left + width < hi ? left + width : hi;
      size_t right = mid + width < hi ? mid + width : hi;
      size_t i = left, j = mid, k = left;
      while (i < mid && j < right) {
        if (box_less(items[i], items[j], by_x)) tmp[k++] = items[i++];
        else tmp[k++] = items[j++];
      }
      while (i < mid) tmp[k++] = items[i++];
      while (j < right) tmp[k++] = items[j++];
      memcpy(items + left, tmp + left, (right - left) * sizeof(Box2));
      left = right;
    }
  }
}

static size_t build_str(Box2 *restrict items, Box2 *restrict tmp, size_t n,
                        RNode *restrict nodes, size_t *restrict n_nodes) {
  size_t num_leaves = (n + FANOUT - 1) / FANOUT;
  size_t strips = 1;
  while (strips * strips < num_leaves) strips++;
  sort_boxes(items, tmp, 0, n, true);
  size_t strip_cap = strips * FANOUT;
  for (size_t lo = 0; lo < n; lo += strip_cap) {
    size_t hi = lo + strip_cap < n ? lo + strip_cap : n;
    sort_boxes(items, tmp, lo, hi, false);
  }
  size_t cnt = 0;
  for (size_t pos = 0; pos < n; pos += FANOUT) {
    size_t end = pos + FANOUT < n ? pos + FANOUT : n;
    Box2 mbr = items[pos];
    for (size_t i = pos + 1; i < end; i++) mbr = box_merge(mbr, items[i]);
    nodes[cnt++] = (RNode){mbr, pos, end - pos, true};
  }
  size_t lvl_start = 0, lvl_end = cnt;
  while (lvl_end - lvl_start > 1) {
    size_t next_start = cnt;
    for (size_t cur = lvl_start; cur < lvl_end; cur += FANOUT) {
      size_t cend = cur + FANOUT < lvl_end ? cur + FANOUT : lvl_end;
      Box2 mbr = nodes[cur].mbr;
      for (size_t i = cur + 1; i < cend; i++) mbr = box_merge(mbr, nodes[i].mbr);
      nodes[cnt++] = (RNode){mbr, cur, cend - cur, false};
    }
    lvl_start = next_start;
    lvl_end = cnt;
  }
  *n_nodes = cnt;
  return lvl_start;
}

static void query_window(const RNode *restrict nodes, size_t n_nodes, const Box2 *restrict items,
                         size_t n_items, size_t root, Box2 q, size_t *restrict stack,
                         uint64_t *restrict hits_out, uint64_t *restrict xor_out) {
  size_t sp = 0;
  uint64_t hits = 0, id_xor = 0;
  if (box_intersects(nodes[root].mbr, q)) stack[sp++] = root;
  while (sp > 0) {
    RNode nd = nodes[stack[--sp]];
    if (nd.is_leaf) {
      for (size_t i = nd.start; i < nd.start + nd.count && i < n_items; i++) {
        if (box_intersects(items[i], q)) {
          hits++;
          id_xor ^= (uint64_t)items[i].id;
        }
      }
    } else {
      for (size_t c = nd.start; c < nd.start + nd.count && c < n_nodes; c++) {
        if (box_intersects(nodes[c].mbr, q) && sp < 128) stack[sp++] = c;
      }
    }
  }
  *hits_out = hits;
  *xor_out = id_xor;
}

static double query_knn(const RNode *restrict nodes, size_t n_nodes, const Box2 *restrict items,
                        size_t n_items, size_t root, double qx, double qy, size_t k,
                        double *restrict best_d, size_t *restrict stack) {
  for (size_t i = 0; i < k; i++) best_d[i] = 1.0e30;
  size_t sp = 1;
  stack[0] = root;
  while (sp > 0) {
    RNode nd = nodes[stack[--sp]];
    if (box_mindist2(nd.mbr, qx, qy) >= best_d[k - 1]) continue;
    if (nd.is_leaf) {
      for (size_t i = nd.start; i < nd.start + nd.count && i < n_items; i++) {
        double d2 = box_mindist2(items[i], qx, qy);
        if (d2 < best_d[k - 1]) {
          size_t pos = k - 1;
          while (pos > 0 && d2 < best_d[pos - 1]) {
            best_d[pos] = best_d[pos - 1];
            pos--;
          }
          best_d[pos] = d2;
        }
      }
    } else {
      for (size_t c = nd.start; c < nd.start + nd.count && c < n_nodes; c++) {
        if (box_mindist2(nodes[c].mbr, qx, qy) < best_d[k - 1] && sp < 128) stack[sp++] = c;
      }
    }
  }
  double sum = 0.0;
  for (size_t i = 0; i < k; i++) sum += sqrt(best_d[i]);
  return sum;
}

static uint64_t run_rtree_bench(size_t n_items, size_t n_queries, size_t rounds) {
  Box2 *restrict items = (Box2 *)malloc(n_items * sizeof(Box2));
  Box2 *restrict tmp = (Box2 *)malloc(n_items * sizeof(Box2));
  RNode *restrict nodes = (RNode *)malloc((n_items / 2 + 64) * sizeof(RNode));
  size_t stack[128];
  double best_d[8];
  uint64_t rng = 0x907057a17ee00007ULL;
  uint64_t h = FNV_OFFSET;
  for (size_t r = 0; r < rounds; r++) {
    for (size_t i = 0; i < n_items; i++) {
      rng = splitmix64(rng);
      double x = rand_u01(rng) * 1000.0;
      rng = splitmix64(rng);
      double y = rand_u01(rng) * 1000.0;
      rng = splitmix64(rng);
      double w = 0.5 + rand_u01(rng) * 6.0;
      rng = splitmix64(rng);
      double ht = 0.5 + rand_u01(rng) * 6.0;
      items[i] = (Box2){x, y, x + w, y + ht, (uint32_t)(i + 1)};
    }
    size_t n_nodes = 0;
    size_t root = build_str(items, tmp, n_items, nodes, &n_nodes);
    uint64_t total_hits = 0, xor_acc = 0;
    double knn_sum = 0.0;
    for (size_t q = 0; q < n_queries; q++) {
      rng = splitmix64(rng);
      double qx = rand_u01(rng) * 960.0;
      rng = splitmix64(rng);
      double qy = rand_u01(rng) * 960.0;
      Box2 qb = {qx, qy, qx + 35.0, qy + 35.0, 0};
      uint64_t hits = 0, xr = 0;
      query_window(nodes, n_nodes, items, n_items, root, qb, stack, &hits, &xr);
      total_hits += hits;
      xor_acc ^= xr;
      knn_sum += query_knn(nodes, n_nodes, items, n_items, root, qx + 17.5, qy + 17.5, 5, best_d,
                           stack);
    }
    h = fnv_u64(h, total_hits);
    h = fnv_u64(h, xor_acc);
    h = fnv_u64(h, quantize(knn_sum, 100.0));
  }
  free(items);
  free(tmp);
  free(nodes);
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_rtree_bench(12000, 1200, 3);
  uint64_t t1 = clock_ns();
  printf("RESULT b0455_rtree_str_query checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
