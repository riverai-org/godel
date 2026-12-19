#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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
  double x, y;
} Pt2;

static inline double seg_dist2(Pt2 p, Pt2 a, Pt2 b) {
  double vx = b.x - a.x, vy = b.y - a.y;
  double wx = p.x - a.x, wy = p.y - a.y;
  double len2 = vx * vx + vy * vy;
  if (len2 <= 1.0e-18) return wx * wx + wy * wy;
  double t = (wx * vx + wy * vy) / len2;
  if (t < 0.0) t = 0.0;
  else if (t > 1.0) t = 1.0;
  double dx = wx - t * vx, dy = wy - t * vy;
  return dx * dx + dy * dy;
}

static inline double tri_area(Pt2 a, Pt2 b, Pt2 c) {
  return 0.5 * fabs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y));
}

static size_t douglas_peucker(const Pt2 *restrict pts, size_t n, double eps,
                              uint8_t *restrict keep, size_t *restrict st_lo,
                              size_t *restrict st_hi) {
  memset(keep, 0, n);
  keep[0] = 1;
  keep[n - 1] = 1;
  double eps2 = eps * eps;
  st_lo[0] = 0;
  st_hi[0] = n - 1;
  size_t sp = 1;
  while (sp > 0) {
    sp--;
    size_t lo = st_lo[sp], hi = st_hi[sp];
    if (hi <= lo + 1) continue;
    Pt2 a = pts[lo], b = pts[hi];
    double best_d2 = -1.0;
    size_t best_i = lo;
    for (size_t i = lo + 1; i < hi; i++) {
      double d2 = seg_dist2(pts[i], a, b);
      if (d2 > best_d2) {
        best_d2 = d2;
        best_i = i;
      }
    }
    if (best_d2 > eps2) {
      keep[best_i] = 1;
      st_lo[sp] = lo; st_hi[sp] = best_i; sp++;
      st_lo[sp] = best_i; st_hi[sp] = hi; sp++;
    }
  }
  size_t cnt = 0;
  for (size_t i = 0; i < n; i++) cnt += keep[i];
  return cnt;
}

static inline void heap_swap(size_t *restrict heap, size_t *restrict pos, size_t a, size_t b) {
  size_t va = heap[a], vb = heap[b];
  heap[a] = vb; heap[b] = va;
  pos[va] = b; pos[vb] = a;
}

static inline void sift_up(size_t *restrict heap, size_t *restrict pos,
                           const double *restrict area, size_t idx) {
  while (idx > 0) {
    size_t par = (idx - 1) / 2;
    size_t vi = heap[idx], vp = heap[par];
    if (area[vi] < area[vp] || (area[vi] == area[vp] && vi < vp)) {
      heap_swap(heap, pos, idx, par);
      idx = par;
    } else {
      break;
    }
  }
}

static inline void sift_down(size_t *restrict heap, size_t *restrict pos,
                             const double *restrict area, size_t hlen, size_t idx) {
  for (;;) {
    size_t l = idx * 2 + 1, r = l + 1, sm = idx;
    if (l < hlen) {
      size_t vl = heap[l], vs = heap[sm];
      if (area[vl] < area[vs] || (area[vl] == area[vs] && vl < vs)) sm = l;
    }
    if (r < hlen) {
      size_t vr = heap[r], vs = heap[sm];
      if (area[vr] < area[vs] || (area[vr] == area[vs] && vr < vs)) sm = r;
    }
    if (sm == idx) break;
    heap_swap(heap, pos, idx, sm);
    idx = sm;
  }
}

static void visvalingam_whyatt(const Pt2 *restrict pts, size_t n, double min_area,
                               double *restrict area, size_t *restrict prev, size_t *restrict next,
                               size_t *restrict heap, size_t *restrict pos,
                               size_t *restrict kept_out, double *restrict len_out) {
  const size_t none = n;
  for (size_t i = 0; i < n; i++) {
    prev[i] = i > 0 ? i - 1 : none;
    next[i] = i + 1 < n ? i + 1 : none;
    pos[i] = none;
    area[i] = 1.0e30;
  }
  size_t hlen = 0;
  for (size_t i = 1; i + 1 < n; i++) {
    area[i] = tri_area(pts[i - 1], pts[i], pts[i + 1]);
    heap[hlen] = i;
    pos[i] = hlen++;
    sift_up(heap, pos, area, hlen - 1);
  }
  double max_seen = 0.0;
  while (hlen > 0) {
    size_t v = heap[0];
    double av = area[v];
    if (av >= min_area) break;
    double eff = av < max_seen ? max_seen : av;
    max_seen = eff;
    area[v] = eff;
    hlen--;
    if (hlen > 0) {
      heap_swap(heap, pos, 0, hlen);
      pos[v] = none;
      sift_down(heap, pos, area, hlen, 0);
    } else {
      pos[v] = none;
    }
    size_t p = prev[v], nx = next[v];
    if (p != none) next[p] = nx;
    if (nx != none) prev[nx] = p;
    if (p != none && prev[p] != none && next[p] != none && pos[p] < hlen) {
      double na = tri_area(pts[prev[p]], pts[p], pts[next[p]]);
      area[p] = na < max_seen ? max_seen : na;
      sift_up(heap, pos, area, pos[p]);
      sift_down(heap, pos, area, hlen, pos[p]);
    }
    if (nx != none && prev[nx] != none && next[nx] != none && pos[nx] < hlen) {
      double na = tri_area(pts[prev[nx]], pts[nx], pts[next[nx]]);
      area[nx] = na < max_seen ? max_seen : na;
      sift_up(heap, pos, area, pos[nx]);
      sift_down(heap, pos, area, hlen, pos[nx]);
    }
  }
  size_t kept = 0;
  double length = 0.0;
  for (size_t cur = 0; cur != none; cur = next[cur]) {
    kept++;
    size_t nx = next[cur];
    if (nx != none) {
      double dx = pts[nx].x - pts[cur].x, dy = pts[nx].y - pts[cur].y;
      length += sqrt(dx * dx + dy * dy);
    }
  }
  *kept_out = kept;
  *len_out = length;
}

static uint64_t run_simplifier_bench(size_t n_pts, size_t tracks) {
  Pt2 *restrict pts = (Pt2 *)malloc(n_pts * sizeof(Pt2));
  uint8_t *restrict keep = (uint8_t *)malloc(n_pts);
  size_t *restrict st_lo = (size_t *)malloc(n_pts * sizeof(size_t));
  size_t *restrict st_hi = (size_t *)malloc(n_pts * sizeof(size_t));
  double *restrict area = (double *)malloc(n_pts * sizeof(double));
  size_t *restrict prev = (size_t *)malloc(n_pts * sizeof(size_t));
  size_t *restrict next = (size_t *)malloc(n_pts * sizeof(size_t));
  size_t *restrict heap = (size_t *)malloc(n_pts * sizeof(size_t));
  size_t *restrict pos = (size_t *)malloc(n_pts * sizeof(size_t));
  uint64_t rng = 0x9130d051a0000013ULL;
  uint64_t h = FNV_OFFSET;
  for (size_t t = 0; t < tracks; t++) {
    rng = splitmix64(rng);
    double freq = 0.015 + rand_u01(rng) * 0.03;
    for (size_t i = 0; i < n_pts; i++) {
      rng = splitmix64(rng);
      double fi = (double)(int64_t)i;
      double noise = (rand_u01(rng) - 0.5) * 0.45;
      pts[i] = (Pt2){fi * 0.4 + cos(fi * freq * 0.5) * 8.0, sin(fi * freq) * 18.0 + noise};
    }
    size_t dp_cnt = douglas_peucker(pts, n_pts, 0.35, keep, st_lo, st_hi);
    size_t vw_cnt = 0;
    double vw_len = 0.0;
    visvalingam_whyatt(pts, n_pts, 0.18, area, prev, next, heap, pos, &vw_cnt, &vw_len);
    h = fnv_u64(h, (uint64_t)dp_cnt * 1000003ULL + (uint64_t)vw_cnt);
    h = fnv_u64(h, quantize(vw_len, 100.0));
  }
  free(pts); free(keep); free(st_lo); free(st_hi);
  free(area); free(prev); free(next); free(heap); free(pos);
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_simplifier_bench(4096, 45);
  uint64_t t1 = clock_ns();
  printf("RESULT b0457_polyline_simplifier checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
